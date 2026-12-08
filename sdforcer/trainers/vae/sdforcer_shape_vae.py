from typing import *
import os
import copy
import functools
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import utils3d
from easydict import EasyDict as edict

from ..basic import BasicTrainer
from ...modules import sparse as sp
from ...renderers import MeshRenderer
from ...representations import Mesh
from ...utils.data_utils import recursive_to_device, cycle, BalancedResumableSampler
from ...utils.loss_utils import l1_loss, ssim, lpips
from ...models.sc_vaes.sdforcer_vae import CORNER_OFFSETS


# Start corner of the three edges owned by a voxel (the x/y/z edges ending at corner (1, 1, 1)).
OWNED_EDGE_STARTS = ((0, 1, 1), (1, 0, 1), (1, 1, 0))


def focal_loss(logits: torch.Tensor, targets: torch.Tensor, alpha: float = 0.25, gamma: float = 2.0) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
    pt = torch.exp(-bce)
    return (alpha * (1 - pt) ** gamma * bce).mean()


def trilinear_corner_sdf(corner_sdf: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
    """Trilinearly interpolate corner SDF [N, 8] at one point per voxel, points [N, 3] in [0, 1]^3."""
    corners = torch.tensor(CORNER_OFFSETS, dtype=corner_sdf.dtype, device=corner_sdf.device).view(1, 1, 8, 3)
    points = points[:, None, :].to(corner_sdf.dtype).clamp(0.0, 1.0)
    basis = torch.where(corners > 0.5, points.unsqueeze(2), 1.0 - points.unsqueeze(2))
    return (corner_sdf[:, None, :] * basis.prod(dim=-1)).sum(dim=-1).squeeze(1)


def smooth_l1_to_zero(x: torch.Tensor, valid: torch.Tensor, beta: float) -> torch.Tensor:
    if valid.any():
        return F.smooth_l1_loss(x[valid], torch.zeros_like(x[valid]), beta=beta)
    return x.sum() * 0.0


def edge_query_points(intersected: sp.SparseTensor, edge_t: sp.SparseTensor, edge_count: sp.SparseTensor):
    """
    Ground-truth surface crossings on the three owned edges of each voxel.

    An edge is used only if it is flagged as intersected and crossed exactly once.

    Returns:
        points: [N, 3, 3] local coordinates in [-0.5, 0.5]^3 (edges in x/y/z order).
        valid: [N, 3] mask.
    """
    t = edge_t.feats.float()
    valid = intersected.feats.bool() & torch.isfinite(t) & (t >= 0) & (t <= 1) & (edge_count.feats == 1)
    points = torch.tensor(OWNED_EDGE_STARTS, dtype=torch.float32, device=t.device)[None].repeat(t.shape[0], 1, 1)
    axis = torch.arange(3, device=t.device)
    points[:, axis, axis] = torch.where(valid, t, torch.zeros_like(t))
    return points - 0.5, valid


class SDForcerShapeVaeTrainer(BasicTrainer):
    """
    Trainer for the SDForcer shape VAE
    
    Args:
        models (dict[str, nn.Module]): Models to train.
        dataset (torch.utils.data.Dataset): Dataset.
        output_dir (str): Output directory.
        load_dir (str): Load directory.
        step (int): Step to load.
        batch_size (int): Batch size.
        batch_size_per_gpu (int): Batch size per GPU. If specified, batch_size will be ignored.
        batch_split (int): Split batch with gradient accumulation.
        max_steps (int): Max steps.
        optimizer (dict): Optimizer config.
        lr_scheduler (dict): Learning rate scheduler config.
        elastic (dict): Elastic memory management config.
        grad_clip (float or dict): Gradient clip config.
        ema_rate (float or list): Exponential moving average rates.
        fp16_mode (str): FP16 mode.
            - None: No FP16.
            - 'inflat_all': Hold a inflated fp32 master param for all params.
            - 'amp': Automatic mixed precision.
        fp16_scale_growth (float): Scale growth for FP16 gradient backpropagation.
        finetune_ckpt (dict): Finetune checkpoint.
        log_param_stats (bool): Log parameter stats.
        i_print (int): Print interval.
        i_log (int): Log interval.
        i_sample (int): Sample interval.
        i_save (int): Save interval.
        i_ddpcheck (int): DDP check interval.
        
        lambda_subdiv (float): Subdivision loss weight.
        lambda_intersected (float): Intersected loss weight.
        lambda_vertice (float): Vertice loss weight.
        lambda_kl (float): KL loss weight.
        lambda_ssim (float): SSIM loss weight.
        lambda_lpips (float): LPIPS loss weight.
        lambda_udf (float): Weight of the L1 loss between |predicted corner SDF| and the ground-truth unsigned distance.
        lambda_edge_sdf (float): Weight of the L1 loss driving the SDF field to zero at ground-truth edge crossings.
        lambda_vertex_sdf_band (float): Weight of the loss matching the field value at the predicted dual vertex to its value
            at the ground-truth dual vertex (gradient to the vertex only).
        lambda_gt_vertex_sdf_band (float): Weight of the loss keeping the field near zero at the ground-truth dual vertex
            (gradient to the field only).
        sdf_band_margin (float): Tolerance of the two band losses.
        sdf_band_beta (float): Smooth-L1 beta of the two band losses.
        subdiv_focal_threshold (float): Use focal loss for a subdivision level whose positive ratio is below this threshold.
        subdiv_focal_alpha (float): Focal loss alpha.
        subdiv_focal_gamma (float): Focal loss gamma.
        num_workers (int): Dataloader workers per GPU. Defaults to cpu_count / num_gpus.
    """
    
    def __init__(
        self,
        *args,
        lambda_subdiv: float = 0.2,
        lambda_intersected: float = 0.1,
        lambda_vertice: float = 1e-2,
        lambda_mask: float = 1,
        lambda_depth: float = 10,
        lambda_normal: float = 1,
        lambda_kl: float = 1e-6,
        lambda_ssim: float = 0.2,
        lambda_lpips: float = 0.2,
        lambda_udf: float = 0.1,
        lambda_edge_sdf: float = 0.02,
        lambda_vertex_sdf_band: float = 1e-3,
        lambda_gt_vertex_sdf_band: float = 1e-3,
        sdf_band_margin: float = 0.005,
        sdf_band_beta: float = 0.01,
        subdiv_focal_threshold: float = 0.2,
        subdiv_focal_alpha: float = 0.25,
        subdiv_focal_gamma: float = 2.0,
        num_workers: Optional[int] = None,
        render_resolution: float = 1024,
        camera_randomization_config: dict = {
            'radius_range': [2, 100],
        },
        **kwargs
    ):
        self.num_workers = num_workers          # read by prepare_dataloader inside BasicTrainer.__init__
        super().__init__(*args, **kwargs)
        self.lambda_subdiv = lambda_subdiv
        self.lambda_intersected = lambda_intersected
        self.lambda_mask = lambda_mask
        self.lambda_vertice = lambda_vertice
        self.lambda_depth = lambda_depth
        self.lambda_normal = lambda_normal
        self.lambda_kl = lambda_kl
        self.lambda_ssim = lambda_ssim
        self.lambda_lpips = lambda_lpips
        self.lambda_udf = lambda_udf
        self.lambda_edge_sdf = lambda_edge_sdf
        self.lambda_vertex_sdf_band = lambda_vertex_sdf_band
        self.lambda_gt_vertex_sdf_band = lambda_gt_vertex_sdf_band
        self.sdf_band_margin = sdf_band_margin
        self.sdf_band_beta = sdf_band_beta
        self.subdiv_focal_threshold = subdiv_focal_threshold
        self.subdiv_focal_alpha = subdiv_focal_alpha
        self.subdiv_focal_gamma = subdiv_focal_gamma
        self.camera_randomization_config = camera_randomization_config
        
        self.renderer = MeshRenderer({'near': 1, 'far': 3, 'resolution': render_resolution}, device=self.device)
        
    def prepare_dataloader(self, **kwargs):
        """
        Prepare dataloader.
        """
        self.data_sampler = BalancedResumableSampler(
            self.dataset,
            shuffle=True,
            batch_size=self.batch_size_per_gpu,
        )
        self.dataloader = DataLoader(
            self.dataset,
            batch_size=self.batch_size_per_gpu,
            num_workers=self.num_workers if self.num_workers is not None else int(np.ceil(os.cpu_count() / torch.cuda.device_count())),
            pin_memory=True,
            drop_last=True,
            persistent_workers=True,
            collate_fn=functools.partial(self.dataset.collate_fn, split_size=self.batch_split),
            sampler=self.data_sampler,
        )
        self.data_iterator = cycle(self.dataloader)
        
    def _randomize_camera(self, num_samples: int):
        # sample radius and fov
        r_min, r_max = self.camera_randomization_config['radius_range']
        k_min = 1 / r_max**2
        k_max = 1 / r_min**2
        ks = torch.rand(num_samples, device=self.device) * (k_max - k_min) + k_min
        radius = 1 / torch.sqrt(ks)
        fov = 2 * torch.arcsin(0.5 / radius)
        origin = radius.unsqueeze(-1) * F.normalize(torch.randn(num_samples, 3, device=self.device), dim=-1)
        
        # build camera
        extrinsics = utils3d.torch.extrinsics_look_at(origin, torch.zeros_like(origin), torch.tensor([0, 0, 1], dtype=torch.float32, device=self.device))
        intrinsics = utils3d.torch.intrinsics_from_fov_xy(fov, fov)
        near = [np.random.uniform(r - 1, r) for r in radius.tolist()]
        
        return {
            'extrinsics': extrinsics,
            'intrinsics': intrinsics,
            'near': near,
        }
        
    def _render_batch(self, reps: List[Mesh], extrinsics: torch.Tensor, intrinsics: torch.Tensor, near: List,
                      return_types=['mask', 'normal', 'depth']) -> Dict[str, torch.Tensor]:
        """
        Render a batch of representations.

        Args:
            reps: The dictionary of lists of representations.
            extrinsics: The [N x 4 x 4] tensor of extrinsics.
            intrinsics: The [N x 3 x 3] tensor of intrinsics.
            return_types: vary in ['mask', 'normal', 'depth', 'normal_map', 'color']
            
        Returns: 
            a dict with
                mask : [N x 1 x H x W] tensor of rendered masks
                normal : [N x 3 x H x W] tensor of rendered normals
                depth : [N x 1 x H x W] tensor of rendered depths
        """
        ret = {k : [] for k in return_types}
        for i, rep in enumerate(reps):
            self.renderer.rendering_options['near'] = near[i]
            self.renderer.rendering_options['far'] = near[i] + 2
            out_dict = self.renderer.render(rep, extrinsics[i], intrinsics[i], return_types=return_types)
            for k in out_dict:
                ret[k].append(out_dict[k][None] if k in ['mask', 'depth'] else out_dict[k])
        for k in ret:
            ret[k] = torch.stack(ret[k])
        return ret
    
    def _vertex_sdf_band_loss(self, corner_sdf, pred_vertices, gt_vertices, valid):
        """Field value at the predicted dual vertex vs. at the GT dual vertex; gradient to the vertex only."""
        corner_sdf = corner_sdf.detach().float()
        gt_vertices = gt_vertices.detach().float()
        inside = lambda p: torch.isfinite(p).all(dim=-1) & (p >= 0.0).all(dim=-1) & (p <= 1.0).all(dim=-1)
        valid = valid & inside(pred_vertices) & inside(gt_vertices) & torch.isfinite(corner_sdf).all(dim=-1)
        # Mask before interpolation so that excluded non-finite values cannot reach the vertex gradients.
        corner_sdf = torch.where(valid[:, None], corner_sdf, 0.0)
        pred_vertices = torch.where(valid[:, None], pred_vertices.float(), 0.0)
        gt_vertices = torch.where(valid[:, None], gt_vertices, 0.0)
        error = trilinear_corner_sdf(corner_sdf, pred_vertices) - trilinear_corner_sdf(corner_sdf, gt_vertices)
        valid = valid & torch.isfinite(error)
        error = torch.where(valid, error, 0.0)
        excess = (error.abs() - self.sdf_band_margin).clamp_min(0.0)
        return smooth_l1_to_zero(excess, valid, self.sdf_band_beta)

    def _gt_vertex_sdf_band_loss(self, corner_sdf, gt_vertices, valid):
        """Keep the field within the band at the GT dual vertex; gradient to the field only."""
        corner_sdf = corner_sdf.float()
        gt_vertices = gt_vertices.detach().float()
        inside = torch.isfinite(gt_vertices).all(dim=-1) & (gt_vertices >= 0.0).all(dim=-1) & (gt_vertices <= 1.0).all(dim=-1)
        value = trilinear_corner_sdf(corner_sdf, gt_vertices)
        valid = valid & inside & torch.isfinite(value)
        excess = (value.abs() - self.sdf_band_margin).clamp_min(0.0)
        return smooth_l1_to_zero(excess, valid, self.sdf_band_beta)

    def training_losses(
        self,
        vertices: sp.SparseTensor,
        intersected: sp.SparseTensor,
        edge_t: sp.SparseTensor,
        edge_count: sp.SparseTensor,
        corner_sdf: sp.SparseTensor,
        mesh: List[Mesh],
    ) -> Tuple[Dict, Dict]:
        """
        Compute training losses.

        Args:
            vertices (SparseTensor): dual vertex of each active voxel
            intersected (SparseTensor): intersected flags of the three owned edges of each active voxel
            edge_t (SparseTensor): position of the surface crossing on each owned edge
            edge_count (SparseTensor): number of surface crossings on each owned edge
            corner_sdf (SparseTensor): truncated signed distance at the 8 voxel corners
            mesh (List[Mesh]): the list of meshes to render

        Returns:
            a dict with the key "loss" containing a scalar tensor.
            may also contain other keys for different terms.
        """
        z, mean, logvar = self.training_models['encoder'](vertices, intersected, corner_sdf, sample_posterior=True, return_raw=True)
        edge_points, edge_valid = edge_query_points(intersected, edge_t, edge_count)
        out = self.training_models['decoder'](z, intersected, edge_points, edge_valid)
        
        terms = edict(loss = 0.0)
        
        # direct regression
        if self.lambda_intersected > 0:
            terms["direct/intersected"] = F.binary_cross_entropy_with_logits(out['intersected_logits'].feats.flatten(), intersected.feats.flatten().float())
            terms["loss"] = terms["loss"] + self.lambda_intersected * terms["direct/intersected"]
        if self.lambda_vertice > 0:
            terms["direct/vertice"] = F.mse_loss(out['vertices'].feats, vertices.feats)
            terms["loss"] = terms["loss"] + self.lambda_vertice * terms["direct/vertice"]
            
        # subdivision prediction loss (focal loss for sparse levels)
        for i, (sub_gt, sub) in enumerate(zip(out['subs_gt'], out['subs'])):
            if sub_gt.float().mean().item() < self.subdiv_focal_threshold:
                terms[f"bce_sub{i}"] = focal_loss(sub.feats, sub_gt.float(), self.subdiv_focal_alpha, self.subdiv_focal_gamma)
            else:
                terms[f"bce_sub{i}"] = F.binary_cross_entropy_with_logits(sub.feats, sub_gt.float())
            terms["loss"] = terms["loss"] + self.lambda_subdiv * terms[f"bce_sub{i}"]

        # SDF field supervision
        pred_corner_sdf = out['corner_sdf'].feats
        if self.lambda_udf > 0:
            terms["sdf/udf"] = F.l1_loss(pred_corner_sdf.float().abs(), corner_sdf.feats.float().abs())
            terms["loss"] = terms["loss"] + self.lambda_udf * terms["sdf/udf"]
        if self.lambda_edge_sdf > 0:
            edge_sdf = out['edge_sdf'].float()[edge_valid]
            terms["sdf/edge"] = edge_sdf.abs().mean() if edge_sdf.numel() > 0 else out['edge_sdf'].sum() * 0.0
            terms["loss"] = terms["loss"] + self.lambda_edge_sdf * terms["sdf/edge"]
        band_valid = (intersected.feats.bool() & (edge_count.feats > 0)).any(dim=-1)
        if self.lambda_vertex_sdf_band > 0:
            terms["sdf/vertex_band"] = self._vertex_sdf_band_loss(pred_corner_sdf, out['vertices'].feats, vertices.feats, band_valid)
            terms["loss"] = terms["loss"] + self.lambda_vertex_sdf_band * terms["sdf/vertex_band"]
        if self.lambda_gt_vertex_sdf_band > 0:
            terms["sdf/gt_vertex_band"] = self._gt_vertex_sdf_band_loss(pred_corner_sdf, vertices.feats, band_valid)
            terms["loss"] = terms["loss"] + self.lambda_gt_vertex_sdf_band * terms["sdf/gt_vertex_band"]
            
        # rendering loss
        cameras = self._randomize_camera(len(mesh))
        gt_renders = self._render_batch(mesh, **cameras, return_types=['mask', 'normal', 'depth'])
        pred_renders = self._render_batch(out['meshes'], **cameras, return_types=['mask', 'normal', 'depth'])
        terms['render/mask'] = l1_loss(pred_renders['mask'], gt_renders['mask'])
        terms['render/depth'] = l1_loss(pred_renders['depth'], gt_renders['depth'])
        terms['render/normal/l1'] = l1_loss(pred_renders['normal'], gt_renders['normal'])
        terms['render/normal/ssim'] = 1 - ssim(pred_renders['normal'], gt_renders['normal'])
        terms['render/normal/lpips'] = lpips(pred_renders['normal'], gt_renders['normal'])
        terms['loss'] = terms['loss'] + \
                        self.lambda_mask * terms['render/mask'] + \
                        self.lambda_depth * terms['render/depth'] + \
                        self.lambda_normal * (terms['render/normal/l1'] + self.lambda_ssim * terms['render/normal/ssim'] + self.lambda_lpips * terms['render/normal/lpips'])
       
        # KL regularization     
        terms["kl"] = 0.5 * torch.mean(mean.pow(2) + logvar.exp() - logvar - 1)
        terms["loss"] = terms["loss"] + self.lambda_kl * terms["kl"]
            
        return terms, {}
    
    @torch.no_grad()
    def run_snapshot(
        self,
        num_samples: int,
        batch_size: int,
        verbose: bool = False,
    ) -> Dict:
        dataloader = DataLoader(
            copy.deepcopy(self.dataset),
            batch_size=batch_size,
            shuffle=True,
            num_workers=1,
            collate_fn=self.dataset.collate_fn if hasattr(self.dataset, 'collate_fn') else None,
        )

        # inference
        gts = []
        recons = []
        recons2 = []
        self.models['encoder'].eval()
        for i in range(0, num_samples, batch_size):
            batch = min(batch_size, num_samples - i)
            data = next(iter(dataloader))
            args = {k: v[:batch] for k, v in data.items()}
            args = recursive_to_device(args, self.device)
            z = self.models['encoder'](args['vertices'], args['intersected'], args['corner_sdf'])
            self.models['decoder'].train()
            y = self.models['decoder'](z, args['intersected'])['meshes']
            z.clear_spatial_cache()
            self.models['decoder'].eval()
            y2 = self.models['decoder'](z)
            gts.extend(args['mesh'])
            recons.extend(y)
            recons2.extend(y2)
        self.models['encoder'].train()
        self.models['decoder'].train()
        
        cameras = self._randomize_camera(num_samples)
        gt_renders = self._render_batch(gts, **cameras, return_types=['normal'])
        recons_renders = self._render_batch(recons, **cameras, return_types=['normal'])
        recons2_renders = self._render_batch(recons2, **cameras, return_types=['normal'])
        
        sample_dict = {
            'gt': {'value': gt_renders['normal'], 'type': 'image'},
            'rec': {'value': recons_renders['normal'], 'type': 'image'},
            'rec2': {'value': recons2_renders['normal'], 'type': 'image'},
        }
            
        return sample_dict
