from typing import *
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint
from ...modules import sparse as sp
from .sparse_unet_vae import (
    SparseResBlock3d,
    SparseConvNeXtBlock3d,

    SparseResBlockDownsample3d,
    SparseResBlockUpsample3d,
    SparseResBlockS2C3d,
    SparseResBlockC2S3d,
)
from .sparse_unet_vae import (
    SparseUnetVaeEncoder,
    SparseUnetVaeDecoder,
)
from ...representations import Mesh
from o_voxel.convert import flexible_dual_grid_to_mesh


# Voxel corner offsets in marching-cubes order. Corner SDF tensors ([N, 8]) follow this order.
CORNER_OFFSETS = (
    (0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
    (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1),
)


def _run_chunked(fn: Callable, *tensors: torch.Tensor, chunk_size: int, use_checkpoint: bool):
    """Apply `fn` to row chunks of `tensors` (optionally with activation checkpointing) and concatenate."""
    def run(*chunk):
        if use_checkpoint:
            return torch.utils.checkpoint.checkpoint(fn, *chunk, use_reentrant=False)
        return fn(*chunk)

    num_rows = tensors[0].shape[0]
    if num_rows <= chunk_size:
        return run(*tensors)
    outputs = [run(*[t[start:start + chunk_size] for t in tensors]) for start in range(0, num_rows, chunk_size)]
    if isinstance(outputs[0], tuple):
        return tuple(torch.cat(parts, dim=0) for parts in zip(*outputs))
    return torch.cat(outputs, dim=0)


class FourierEncoding(nn.Module):
    """sin/cos encoding of 3D coordinates with frequencies pi * 2^k, k = 0..num_freqs-1."""
    def __init__(self, num_freqs: int = 6):
        super().__init__()
        self.out_channels = 3 * num_freqs * 2
        self.register_buffer('freq_bands', torch.pi * 2.0 ** torch.arange(num_freqs, dtype=torch.float32), persistent=False)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        scaled = coords.unsqueeze(-1) * self.freq_bands
        return torch.cat([torch.sin(scaled), torch.cos(scaled)], dim=-1).reshape(*coords.shape[:-1], self.out_channels)


class LocalSdfField(nn.Module):
    """
    Per-voxel implicit SDF field.

    Each voxel feature is expanded into one feature vector per voxel corner. A point inside the voxel
    (local coordinates in [-0.5, 0.5]^3) is encoded by trilinearly interpolating the corner features and
    concatenating a Fourier encoding of its position; a shared MLP then produces a field feature, and a
    linear layer maps it to a signed distance.
    """
    def __init__(self, in_channels: int, hidden_channels: int = 128, num_freqs: int = 6):
        super().__init__()
        self.feature_channels = min(hidden_channels // 2, 64)
        self.pos_encoding = FourierEncoding(num_freqs)
        self.corner_proj = nn.Linear(in_channels, 8 * self.feature_channels)
        self.pos_proj = nn.Sequential(
            nn.Linear(self.pos_encoding.out_channels, self.feature_channels),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.shared_mlp = nn.Sequential(
            nn.Linear(2 * self.feature_channels, hidden_channels),
            nn.SiLU(),
            nn.Linear(hidden_channels, self.feature_channels),
            nn.SiLU(),
        )
        self.sdf_out = nn.Linear(self.feature_channels, 1)
        self.register_buffer('corner_coords', torch.tensor(CORNER_OFFSETS, dtype=torch.float32) - 0.5, persistent=False)
        self.initialize_weights()

    def initialize_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.constant_(module.bias, 0.0 if module.out_features == 1 else 0.01)

    def _corner_feats(self, feats: torch.Tensor) -> torch.Tensor:
        return self.corner_proj(feats).reshape(feats.shape[0], 8, self.feature_channels)

    def corner_features(self, feats: torch.Tensor) -> torch.Tensor:
        """Field features at the 8 voxel corners: [N, C] -> [N, 8, feature_channels]."""
        corner_feats = self._corner_feats(feats)
        coords = self.corner_coords.expand(feats.shape[0], -1, -1).reshape(-1, 3)
        pos = self.pos_proj(self.pos_encoding(coords)).reshape(feats.shape[0], 8, self.feature_channels)
        return self.shared_mlp(torch.cat([corner_feats, pos], dim=-1))

    def point_features(self, feats: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
        """Field features at local points: feats [N, C], points [N, K, 3] -> [N, K, feature_channels]."""
        corner_feats = self._corner_feats(feats)
        t = points + 0.5
        tx, ty, tz = t[..., 0:1], t[..., 1:2], t[..., 2:3]
        c = [corner_feats[:, i:i + 1] for i in range(8)]
        c00 = c[0] * (1 - tx) + c[1] * tx
        c10 = c[3] * (1 - tx) + c[2] * tx
        c01 = c[4] * (1 - tx) + c[5] * tx
        c11 = c[7] * (1 - tx) + c[6] * tx
        interp = (c00 * (1 - ty) + c10 * ty) * (1 - tz) + (c01 * (1 - ty) + c11 * ty) * tz
        pos = self.pos_proj(self.pos_encoding(points.reshape(-1, 3))).reshape(*points.shape[:-1], self.feature_channels)
        return self.shared_mlp(torch.cat([interp, pos], dim=-1))

    def sdf(self, field_feats: torch.Tensor) -> torch.Tensor:
        """Signed distance from field features: [..., feature_channels] -> [...]."""
        return self.sdf_out(field_feats).squeeze(-1)


class SDForcerShapeEncoder(SparseUnetVaeEncoder):
    """
    Shape encoder. Per active voxel the input is the dual vertex, the three edge-intersection flags and
    the unsigned distance (|corner SDF|) at the 8 voxel corners: 3 + 3 + 8 = 14 channels.
    """
    def __init__(
        self,
        model_channels: List[int],
        latent_channels: int,
        num_blocks: List[int],
        block_type: List[str],
        down_block_type: List[str],
        block_args: List[Dict[str, Any]],
        use_fp16: bool = False,
    ):
        super().__init__(
            14,
            model_channels,
            latent_channels,
            num_blocks,
            block_type,
            down_block_type,
            block_args,
            use_fp16,
        )

    def forward(
        self,
        vertices: sp.SparseTensor,
        intersected: sp.SparseTensor,
        corner_sdf: sp.SparseTensor,
        sample_posterior=False,
        return_raw=False,
    ):
        x = vertices.replace(torch.cat([
            vertices.feats - 0.5,
            intersected.feats.float() - 0.5,
            corner_sdf.feats.abs(),
        ], dim=1))
        return super().forward(x, sample_posterior, return_raw)


class SDForcerShapeDecoder(SparseUnetVaeDecoder):
    """
    Shape decoder. The sparse trunk is followed by a local SDF field: the corner field features of each
    voxel (plus a 3x3x3 sparse-conv context) predict the dual vertex and the quad split weight, a separate
    linear head on the trunk features predicts the edge-intersection flags, and the field itself predicts
    signed distances that are supervised during training.
    """
    def __init__(
        self,
        resolution: int,
        model_channels: List[int],
        latent_channels: int,
        num_blocks: List[int],
        block_type: List[str],
        up_block_type: List[str],
        block_args: List[Dict[str, Any]],
        voxel_margin: float = 0.5,
        field_hidden_channels: int = 128,
        field_num_freqs: int = 6,
        field_chunk_size: int = 50000,
        field_use_checkpoint: bool = True,
        use_fp16: bool = False,
    ):
        self.resolution = resolution
        self.voxel_margin = voxel_margin
        self.field_chunk_size = field_chunk_size
        self.field_use_checkpoint = field_use_checkpoint

        super().__init__(
            None,
            model_channels,
            latent_channels,
            num_blocks,
            block_type,
            up_block_type,
            block_args,
            use_fp16,
        )

        channels = model_channels[-1]
        self.sdf_field = LocalSdfField(channels, field_hidden_channels, field_num_freqs)
        field_dim = 8 * self.sdf_field.feature_channels
        self.context_conv = sp.SparseConv3d(channels, channels, 3, bias=True)
        self.context_proj = nn.Linear(channels, field_dim, bias=False)
        self.ovoxel_head = nn.Linear(field_dim, 4)                  # dual vertex (3) + quad split weight (1)
        self.intersected_head = sp.SparseLinear(channels, 3)

        # The context path starts as a no-op.
        nn.init.zeros_(self.context_conv.bias)
        nn.init.zeros_(self.context_proj.weight)
        for head in (self.ovoxel_head, self.intersected_head):
            nn.init.xavier_uniform_(head.weight)
            nn.init.zeros_(head.bias)

    def set_resolution(self, resolution: int) -> None:
        self.resolution = resolution

    def _corner_outputs(self, feats: torch.Tensor, context: torch.Tensor):
        field_feats = self.sdf_field.corner_features(feats)                       # [n, 8, C]
        corner_sdf = self.sdf_field.sdf(field_feats)                                # [n, 8]
        ovoxel_input = field_feats.reshape(feats.shape[0], -1) + self.context_proj(F.silu(context))
        return self.ovoxel_head(ovoxel_input), corner_sdf

    def _point_sdf(self, feats: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
        return self.sdf_field.sdf(self.sdf_field.point_features(feats, points))

    def query_sdf(self, hidden: sp.SparseTensor, points: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """
        Query the SDF field at local points of each voxel.

        Args:
            hidden: trunk features [N, C].
            points: local coordinates in [-0.5, 0.5]^3, [N, K, 3].
            valid: [N, K] mask; only voxels with at least one valid point are evaluated.

        Returns:
            [N, K] signed distances (0 for skipped voxels).
        """
        out = points.new_zeros(valid.shape)
        rows = valid.any(dim=-1).nonzero(as_tuple=True)[0]
        if rows.numel() == 0:
            return out
        sdf = _run_chunked(
            self._point_sdf, hidden.feats[rows], points[rows],
            chunk_size=self.field_chunk_size, use_checkpoint=self.training and self.field_use_checkpoint,
        )
        return out.index_copy(0, rows, sdf)

    def _predict(self, x: sp.SparseTensor):
        hidden, subs_gt, subs = self.forward_trunk(x)
        context = self.context_conv(hidden).feats
        ovoxel, corner_sdf = _run_chunked(
            self._corner_outputs, hidden.feats, context,
            chunk_size=self.field_chunk_size, use_checkpoint=self.training and self.field_use_checkpoint,
        )
        margin = self.voxel_margin
        vertices = hidden.replace((1 + 2 * margin) * torch.sigmoid(ovoxel[:, 0:3]) - margin)
        split_weight = hidden.replace(F.softplus(ovoxel[:, 3:4]))
        intersected_logits = self.intersected_head(hidden)
        return hidden, subs_gt, subs, vertices, intersected_logits, split_weight, corner_sdf

    @torch.no_grad()
    def predict_dual_grid(self, x: sp.SparseTensor) -> Tuple[sp.SparseTensor, sp.SparseTensor, sp.SparseTensor, List[sp.SparseTensor]]:
        """
        Inference outputs before mesh extraction: (dual vertices, intersection logits, split weights, subdivisions).
        The default extraction is `flexible_dual_grid_to_mesh(coords, vertices, logits > 0, split_weight)`.
        """
        _, _, subs, vertices, intersected_logits, split_weight, _ = self._predict(x)
        return vertices, intersected_logits, split_weight, subs

    def forward(
        self,
        x: sp.SparseTensor,
        gt_intersected: Optional[sp.SparseTensor] = None,
        edge_points: Optional[torch.Tensor] = None,
        edge_valid: Optional[torch.Tensor] = None,
        return_subs: bool = False,
    ):
        """
        Training: returns a dict with the reconstructed meshes (built with the ground-truth intersection
        flags), predicted dual vertices, intersection logits, corner SDF, SDF at the ground-truth edge
        intersection points (if `edge_points` is given) and the subdivision targets / logits.

        Inference: returns the list of meshes, or (meshes, subs) if `return_subs`.
        """
        hidden, subs_gt, subs, vertices, intersected_logits, split_weight, corner_sdf = self._predict(x)

        if self.training:
            assert gt_intersected is not None, "gt_intersected is required in training"
            meshes = [Mesh(*flexible_dual_grid_to_mesh(
                v.coords[:, 1:], v.feats, i.feats, q.feats,
                aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
                grid_size=self.resolution,
                train=True,
            )) for v, i, q in zip(vertices, gt_intersected, split_weight)]
            edge_sdf = None
            if edge_points is not None:
                assert torch.equal(hidden.coords, gt_intersected.coords), "edge queries require GT-aligned voxels"
                edge_sdf = self.query_sdf(hidden, edge_points, edge_valid)
            return {
                'meshes': meshes,
                'vertices': vertices,
                'intersected_logits': intersected_logits,
                'corner_sdf': hidden.replace(corner_sdf),
                'edge_sdf': edge_sdf,
                'subs_gt': subs_gt,
                'subs': subs,
            }

        intersected = intersected_logits.replace(intersected_logits.feats > 0)
        meshes = [Mesh(*flexible_dual_grid_to_mesh(
            v.coords[:, 1:], v.feats, i.feats, q.feats,
            aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
            grid_size=self.resolution,
            train=False,
        )) for v, i, q in zip(vertices, intersected, split_weight)]
        if return_subs:
            return meshes, subs
        return meshes
