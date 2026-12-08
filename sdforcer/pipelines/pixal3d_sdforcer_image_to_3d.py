"""
Pixal3D-SDForcer image-to-3D pipeline: the Pixal3D cascade (sparse structure -> shape 512 -> shape 1024 / 1536 ->
texture, view-aligned projection conditioning) with
  - the SDForcer shape VAE (shape latents, cascade upsampling, mesh extraction with intersection parity repair and
    small-loop filling);
  - multi-layer DINOv3 projection features for the shape and texture stages, and cascade visibility channels for the
    shape 512 stage;
  - texture observations: albedo / metallic / roughness predicted for the input view are projected onto the visible
    part of the generated shape, encoded with the texture VAE and given to the texture flow model as extra input
    channels (optionally also injected during sampling).
"""
from typing import *
import os
import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from .base import Pipeline
from . import samplers, rembg
from .pixal3d_image_to_3d import Pixal3DImageTo3DPipeline
from ..modules import proj_feature_extractor
from ..modules.sparse import SparseTensor
from ..representations import MeshWithVoxel
from .pixal3d_sdforcer.observation import visible_voxels, encode_observation, sample_image_attrs, trusted_mask_from_alpha
from .pixal3d_sdforcer.visibility import cascade_visibility
from .pixal3d_sdforcer.mesh import extract_mesh, remove_far_components

OBSERVATION_CHANNELS = 32 + 2   # observed texture latent + (rho, dist)


class Pixal3DSDForcerImageTo3DPipeline(Pixal3DImageTo3DPipeline):
    """
    Loaded from a model folder with `pipeline.json` (see `from_pretrained`). Besides the Pixal3D arguments the
    folder provides the texture encoder (`tex_slat_encoder`), the image-conditioning model of every stage
    (`image_cond_models`), the visibility settings (`visibility`), and the auxiliary models of the full inference:
    `camera_model` (MoGe-2), `material_model` (Qwen-Image + SUPRA-Tex material adapter) and `face_detector`.
    """
    model_names_to_load = Pixal3DImageTo3DPipeline.model_names_to_load + ['tex_slat_encoder']

    IMAGE_COND_ATTRS = {
        'ss': 'image_cond_model_ss',
        'shape_512': 'image_cond_model_shape_512',
        'shape_1024': 'image_cond_model_shape_1024',
        'tex_1024': 'image_cond_model_tex_1024',
    }

    @classmethod
    def from_pretrained(cls, path: str, config_file: str = "pipeline.json") -> "Pixal3DSDForcerImageTo3DPipeline":
        """
        Load the pipeline from a local model folder or a Hugging Face repository (downloaded first). Relative paths
        in `pipeline.json` are relative to the folder.
        """
        if not os.path.isdir(path):
            from huggingface_hub import snapshot_download
            path = snapshot_download(path)
        path = os.path.abspath(path)
        resolve = lambda p: p if os.path.isabs(p) else os.path.join(path, p)

        pipeline = Pipeline.from_pretrained.__func__(cls, path, config_file)
        args = pipeline._pretrained_args

        for stage in ('sparse_structure', 'shape_slat', 'tex_slat'):
            sampler = args[f'{stage}_sampler']
            setattr(pipeline, f'{stage}_sampler', getattr(samplers, sampler['name'])(**sampler['args']))
            setattr(pipeline, f'{stage}_sampler_params', sampler['params'])
        pipeline.shape_slat_normalization = args['shape_slat_normalization']
        pipeline.tex_slat_normalization = args['tex_slat_normalization']

        for stage, attr in cls.IMAGE_COND_ATTRS.items():
            cfg = args['image_cond_models'][stage]
            cond_args = dict(cfg['args'])
            for key in ('model_name', 'naf_path'):
                if key in cond_args:
                    cond_args[key] = resolve(cond_args[key])
            setattr(pipeline, attr, getattr(proj_feature_extractor, cfg['name'])(**cond_args).eval())
        pipeline.stage_visibility = args.get('visibility', {})
        pipeline.observation_dist_norm = args.get('observation', {}).get('dist_norm', 8.0)

        rembg_args = dict(args['rembg_model']['args'])
        rembg_args['model_name'] = resolve(rembg_args['model_name'])
        pipeline.rembg_model = getattr(rembg, args['rembg_model']['name'])(**rembg_args)

        pipeline.camera_model_path = resolve(args['camera_model']) if 'camera_model' in args else None
        pipeline.material_model_paths = {k: resolve(v) for k, v in args.get('material_model', {}).items()}
        pipeline.face_detector_path = resolve(args['face_detector']) if 'face_detector' in args else None

        pipeline.low_vram = args.get('low_vram', False)
        pipeline.default_pipeline_type = args.get('default_pipeline_type', '1536_cascade')
        # cascade: logit threshold of the last subdivision when upsampling the 512 latent to the HR token coordinates
        # (-0.85 keeps ~4 % more 512 voxels, +~1 % HR tokens)
        pipeline.lr_upsample_subdiv_threshold = args.get('lr_upsample_subdiv_threshold', -0.85)
        # final decode: logit threshold of the last subdivision of the shape decoder (the texture voxels follow the same
        # subdivision); -0.1 keeps ~1 % more voxels than the decoder's own threshold 0
        pipeline.decode_subdiv_threshold = args.get('decode_subdiv_threshold', -0.1)
        pipeline.pbr_attr_layout = {
            'base_color': slice(0, 3),
            'metallic': slice(3, 4),
            'roughness': slice(4, 5),
            'alpha': slice(5, 6),
        }
        pipeline._device = 'cpu'
        pipeline._observation_context = None
        return pipeline

    def to(self, device: torch.device) -> None:
        super().to(device)
        for attr in self.IMAGE_COND_ATTRS.values():
            model = getattr(self, attr)
            if not self.low_vram:
                model.to(device)
            if getattr(model, 'use_naf_upsample', False):
                model._load_naf()

    @property
    def uses_observation(self) -> bool:
        m = self.models['tex_slat_flow_model_1024']
        return m.in_channels - m.out_channels > 32

    # ------------------------------------------------------------------ input
    def remove_background(self, image: Image.Image) -> Image.Image:
        if self.low_vram:
            self.rembg_model.to(self.device)
        output = self.rembg_model(image.convert('RGB'))
        if self.low_vram:
            self.rembg_model.cpu()
        return output

    def preprocess_image_rgba(self, input: Image.Image) -> Tuple[Image.Image, Image.Image, dict]:
        """
        Returns (Pixal3D's preprocess_image output, the straight-RGBA square crop, the crop geometry
        {'scale', 'bbox', 'has_alpha'}). The RGBA crop is the input of the material prediction and of the trusted-pixel
        mask; the crop geometry maps detail views of the original input to the crop. Background removal runs once.
        """
        has_alpha = input.mode == 'RGBA' and not np.all(np.array(input)[:, :, 3] == 255)
        scale = min(1, 1024 / max(input.size))
        if scale < 1:
            input = input.resize((int(input.width * scale), int(input.height * scale)), Image.Resampling.LANCZOS)
        output = input if has_alpha else self.remove_background(input)
        rgb = self.preprocess_image(output)
        # same crop as preprocess_image
        alpha = np.array(output)[:, :, 3]
        bbox = np.argwhere(alpha > 0.8 * 255)
        bbox = np.min(bbox[:, 1]), np.min(bbox[:, 0]), np.max(bbox[:, 1]), np.max(bbox[:, 0])
        center = (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2
        size = int(max(bbox[2] - bbox[0], bbox[3] - bbox[1]) * 1.1)
        bbox = center[0] - size // 2, center[1] - size // 2, center[0] + size // 2, center[1] + size // 2
        crop = {'scale': scale, 'bbox': bbox, 'has_alpha': has_alpha}
        return rgb, output.convert('RGBA').crop(bbox), crop

    # ------------------------------------------------------------------ conditioning
    def _stage_of(self, image_cond_model) -> Optional[str]:
        for stage, attr in self.IMAGE_COND_ATTRS.items():
            if getattr(self, attr, None) is image_cond_model:
                return stage
        return None

    @torch.no_grad()
    def get_proj_cond_shape(self, image_cond_model, image, coords, camera_angle_x=0.8575560450553894,
                            distance=2.0, mesh_scale=1.0, grid_resolution_override=None):
        """
        Pixal3D's projection conditioning plus the stage's extra inputs: cascade visibility appended to `proj`,
        multi-layer DINOv3 features as `proj_ml` (zeros in the negative condition).
        """
        out = super().get_proj_cond_shape(image_cond_model, image, coords, camera_angle_x=camera_angle_x,
                                          distance=distance, mesh_scale=mesh_scale,
                                          grid_resolution_override=grid_resolution_override)
        stage = self._stage_of(image_cond_model)
        if stage == 'tex_1024':
            # resolution of the texture stage (1024, or 1536 / its fallbacks); used by build_observation
            self._tex_resolution = (grid_resolution_override or image_cond_model.grid_resolution) * 16
        vis_cfg = self.stage_visibility.get(stage)
        has_ml = hasattr(image_cond_model, 'ml_features')
        if not vis_cfg and not has_ml:
            return out
        R = grid_resolution_override or image_cond_model.grid_resolution
        device = coords.device
        cam = (torch.tensor([camera_angle_x], device=device), torch.tensor([distance], device=device),
               torch.tensor([mesh_scale], device=device))
        if vis_cfg:
            vis = cascade_visibility(coords, R, *cam, **vis_cfg)
            for key, v in (('cond', vis), ('neg_cond', torch.zeros_like(vis))):
                proj = out[key]['proj']
                out[key]['proj'] = proj.replace(torch.cat([proj.feats, v.to(proj.feats.dtype)], dim=-1))
        if has_ml:
            # layer maps cached by the forward pass of super().get_proj_cond_shape
            ml = image_cond_model.ml_features(coords, R, *cam)
            out['cond']['proj_ml'] = ml
            out['neg_cond']['proj_ml'] = torch.zeros_like(ml)
        return out

    # ------------------------------------------------------------------ texture observations
    @torch.no_grad()
    def build_observation(self, shape_slat: SparseTensor, camera_params: dict, material: dict, resolution: int,
                          far_component: Optional[dict] = None) -> torch.Tensor:
        """
        [N, 34] observation channels for the texture tokens of `shape_slat` (unnormalized shape latent).
        The decoded mesh is voxelized as a dual grid; voxels visible from the trusted pixels of the input alpha take
        the predicted albedo / MRA of their projection, and the visible set is encoded with the texture encoder.
        """
        import o_voxel
        meshes, _ = self.decode_shape_slat(shape_slat, resolution)
        mesh = meshes[0]
        faces = mesh.faces
        if far_component:
            # pieces far from the main body would hide the surface behind them
            faces, n_far = remove_far_components(mesh.vertices, faces, resolution, **far_component)
            print(f'[Observation] removed {n_far} components far from the body')
        indices, _, _ = o_voxel.convert.mesh_to_flexible_dual_grid(
            vertices=mesh.vertices.float().cpu().contiguous(), faces=faces.long().cpu().contiguous(),
            grid_size=resolution, aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
            face_weight=1.0, boundary_weight=0.2, regularization_weight=1e-2, timing=False)
        del meshes, mesh
        vox = indices.int()
        camera = {'camera_angle_x': camera_params['camera_angle_x'], 'distance': camera_params['distance'],
                  'mesh_scale': camera_params.get('mesh_scale', 1.0)}
        trusted = trusted_mask_from_alpha(material['alpha'])
        head = material.get('head')
        attrs = sample_image_attrs(vox, camera, material['albedo'], material['mra'], voxel_resolution=resolution,
                                   head=head if head is not None and head.get('use_colors', True) else None,
                                   tiles=material.get('tiles'))
        visible = visible_voxels(vox, camera, trusted, voxel_resolution=resolution)
        for name, view in [('head', head)] + [(f'tile {i}', t) for i, t in enumerate(material.get('tiles') or [])]:
            if view is None or not view.get('use_dda', name == 'head'):
                continue
            # one more visibility pass at the detail view's pixel pitch, from its own alpha
            v = visible_voxels(vox, camera, trusted_mask_from_alpha(view['alpha']), voxel_resolution=resolution,
                               box=view['box'], layer={k: view[k] for k in ('layer_step_voxels', 'layer_band') if k in view})
            print(f'[Observation] {name}: {int(v.sum())} visible voxels, {int((v & ~visible).sum())} new')
            visible = visible | v
        latent_res = resolution // 16
        encoder = self.models['tex_slat_encoder']
        if self.low_vram:
            encoder.to(self.device)
        enc = encode_observation(encoder, vox, attrs, visible, latent_res, resolution)
        if self.low_vram:
            encoder.cpu()
        coords = shape_slat.coords
        observed = torch.zeros(coords.shape[0], OBSERVATION_CHANNELS, device=coords.device)
        if enc is None:
            return observed
        mean = torch.tensor(self.tex_slat_normalization['mean'], device=coords.device)[None]
        std = torch.tensor(self.tex_slat_normalization['std'], device=coords.device)[None]
        tok = coords[:, 1:].long()
        tok_keys = (tok[:, 0] * latent_res + tok[:, 1]) * latent_res + tok[:, 2]
        oc = torch.from_numpy(enc['coords'].astype(np.int64)).to(coords.device)
        o_keys = (oc[:, 0] * latent_res + oc[:, 1]) * latent_res + oc[:, 2]
        order = torch.argsort(tok_keys)
        pos = torch.searchsorted(tok_keys[order], o_keys).clamp(max=len(order) - 1)
        match = tok_keys[order][pos] == o_keys
        rows = order[pos[match]]
        observed[rows, :32] = (torch.from_numpy(enc['feats']).float().to(coords.device)[match] - mean) / std
        observed[rows, 32] = torch.from_numpy(enc['rho'].astype(np.float32)).to(coords.device)[match]
        observed[rows, 33] = (torch.from_numpy(enc['dist'].astype(np.float32)).to(coords.device)[match] / self.observation_dist_norm).clamp(max=1.0)
        print(f"[Observation] {int(visible.sum())} visible voxels -> {int(match.sum())} observed texture tokens of {coords.shape[0]}")
        return observed

    def sample_tex_slat(
        self,
        cond: dict,
        flow_model,
        shape_slat: SparseTensor,
        sampler_params: dict = {},
    ) -> SparseTensor:
        """
        Pixal3D's texture sampling with concat_cond = [normalized shape latent | observation] (zeros without a
        material). With `injection` = {'rho_lo', 'rho_hi', 't_stop'}, after every Euler step down to t_prev >= t_stop
        the observed tokens are pulled towards the noised observation (1 - t) x_observed + sigma(t) eps (eps = the token's
        initial noise) with a weight ramping from 0 to 1 for rho in [rho_lo, rho_hi].
        """
        in_channels = flow_model.in_channels if isinstance(flow_model, nn.Module) else flow_model[0].in_channels
        out_channels = flow_model.out_channels if isinstance(flow_model, nn.Module) else flow_model[0].out_channels
        if in_channels - out_channels == shape_slat.feats.shape[1]:
            return super().sample_tex_slat(cond, flow_model, shape_slat, sampler_params)

        ctx = self._observation_context
        if ctx is not None:
            observation = self.build_observation(shape_slat, ctx['camera_params'], ctx['material'],
                                                 getattr(self, '_tex_resolution', 1024), ctx['far_component'])
        else:
            observation = torch.zeros(shape_slat.feats.shape[0], OBSERVATION_CHANNELS, device=shape_slat.device)

        std = torch.tensor(self.shape_slat_normalization['std'])[None].to(shape_slat.device)
        mean = torch.tensor(self.shape_slat_normalization['mean'])[None].to(shape_slat.device)
        shape_slat = (shape_slat - mean) / std
        concat = shape_slat.replace(torch.cat([shape_slat.feats, observation.to(shape_slat.feats.dtype)], dim=-1))

        noise = shape_slat.replace(feats=torch.randn(shape_slat.coords.shape[0], in_channels - concat.feats.shape[1]).to(self.device))
        sampler_params = {**self.tex_slat_sampler_params, **sampler_params}
        if self.low_vram:
            flow_model.to(self.device)
        sampler = self.tex_slat_sampler
        injection = ctx['injection'] if ctx is not None else None
        if injection is not None:
            lo, hi, t_stop = injection.get('rho_lo', 0.1), injection.get('rho_hi', 0.3), injection.get('t_stop', 0.0)
            rho = observation[:, 32].to(noise.feats.device)
            w = ((rho - lo) / max(hi - lo, 1e-6)).clamp(0, 1)[:, None].to(noise.feats.dtype)
            x_observed, eps0 = observation[:, :32].to(noise.feats), noise.feats.clone()
            sample_once = sampler.sample_once

            def sample_once_with_injection(model, x_t, t, t_prev, cond=None, **kw):
                out = sample_once(model, x_t, t, t_prev, cond, **kw)
                if t_prev >= t_stop:
                    target = (1 - t_prev) * x_observed + (sampler.sigma_min + (1 - sampler.sigma_min) * t_prev) * eps0
                    f = out.pred_x_prev.feats
                    out.pred_x_prev = out.pred_x_prev.replace(f * (1 - w) + target.to(f.dtype) * w)
                return out
            sampler.sample_once = sample_once_with_injection
            print(f'[Observation] injection: rho [{lo}, {hi}], t_stop {t_stop}: {int((w > 0).sum())} tokens, '
                  f'{int((w >= 1).sum())} at full weight')
        try:
            slat = sampler.sample(
                flow_model,
                noise,
                concat_cond=concat,
                **cond,
                **sampler_params,
                verbose=True,
                tqdm_desc="Sampling texture SLat (proj, observation)",
            ).samples
        finally:
            sampler.__dict__.pop('sample_once', None)
        if self.low_vram:
            flow_model.cpu()

        std = torch.tensor(self.tex_slat_normalization['std'])[None].to(slat.device)
        mean = torch.tensor(self.tex_slat_normalization['mean'])[None].to(slat.device)
        return slat * std + mean

    # ------------------------------------------------------------------ decoding
    @torch.no_grad()
    def decode_latent(self, shape_slat: SparseTensor, tex_slat: SparseTensor, resolution: int) -> List[MeshWithVoxel]:
        """Meshes with intersection parity repair and small-loop filling (`pixal3d_sdforcer.mesh.extract_mesh`)."""
        decoder = self.models['shape_slat_decoder']
        decoder.set_resolution(resolution)
        if self.low_vram:
            decoder.to(self.device)
            decoder.low_vram = True
        thr = getattr(self, 'decode_subdiv_threshold', 0.0)
        hook = None
        if thr:   # shift the logits of the last subdivision head: logit > thr keeps a child voxel
            head = [m for n, m in decoder.named_modules() if n.endswith('to_subdiv')][-1]
            hook = head.register_forward_hook(lambda m, i, o: o.replace(o.feats - thr))
        try:
            vertices, logits, split_weight, subs = decoder.predict_dual_grid(shape_slat)
        finally:
            if hook is not None:
                hook.remove()
        if self.low_vram:
            decoder.cpu()
            decoder.low_vram = False
        tex_voxels = self.decode_tex_slat(tex_slat, subs)
        out_mesh = []
        for v, l, q, t in zip(vertices, logits, split_weight, tex_voxels):
            verts, faces, stats = extract_mesh(v.coords[:, 1:], v.feats, l.feats, q.feats, resolution)
            print(f'[Mesh] {stats}')
            out_mesh.append(MeshWithVoxel(
                verts, faces,
                origin=[-0.5, -0.5, -0.5],
                voxel_size=1 / resolution,
                coords=t.coords[:, 1:],
                attrs=t.feats,
                voxel_shape=torch.Size([*t.shape, *t.spatial_shape]),
                layout=self.pbr_attr_layout,
            ))
        return out_mesh

    @torch.no_grad()
    def run(self, image: Image.Image, camera_params: dict, *args, material: Optional[dict] = None,
            injection: Optional[dict] = None, far_component: Optional[dict] = None, **kwargs):
        """
        Pixal3DImageTo3DPipeline.run with texture observations.

        Args:
            material: albedo / MRA of the input view (`pixal3d_sdforcer.material`); None runs the texture stage
                without observations.
            injection: {'rho_lo', 'rho_hi', 't_stop'} of the observation injection during texture sampling, or None.
            far_component: {'max_area', 'min_gap_voxels'}: components far from the main body are removed before the
                visibility of the observations, or None.
        """
        if material is None or not self.uses_observation:
            return super().run(image, camera_params, *args, **kwargs)
        pipeline_type = kwargs.get('pipeline_type') or self.default_pipeline_type
        if pipeline_type not in ('1024_cascade', '1536_cascade'):
            raise ValueError(f"observations need pipeline_type '1024_cascade' or '1536_cascade', got {pipeline_type!r}")
        self._observation_context = {'material': material, 'camera_params': camera_params,
                                     'injection': injection, 'far_component': far_component}
        try:
            return super().run(image, camera_params, *args, **kwargs)
        finally:
            self._observation_context = None
