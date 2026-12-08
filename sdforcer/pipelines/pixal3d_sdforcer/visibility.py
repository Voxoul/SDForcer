"""
Cascade visibility for view-aligned sparse latents.

Every cascade stage already knows which latent cells are occupied (SS -> shape512,
shape512 -> shape1024, final shape -> texture). A z-buffer over those cells tells each
token whether the projected image feature it receives describes itself or a surface in
front of it. Two channels per token:

  rho:  fraction of the cell's sub-points that are front-most in their pixel bin.
  rank: number of occupied cells in front of the cell centre along its ray,
        divided by `max_rank` and clipped to 1.

The shape 512 flow model takes these channels after its projection features.
"""
from typing import *
import torch

from .projection import grid_points, subpoint_offsets, project_points

VISIBILITY_CHANNELS = 2


def _bin_keys(pixels: torch.Tensor, batch_idx: torch.Tensor, image_resolution: int, bins: int) -> torch.Tensor:
    """Pixel coords -> flat (batch, row, col) bin key; -1 outside the image."""
    ij = torch.floor(pixels / image_resolution * bins).long()
    inside = (ij >= 0).all(-1) & (ij < bins).all(-1)
    b = batch_idx.long()
    if pixels.dim() == 3:
        b = b[:, None].expand(-1, pixels.shape[1])
    key = (b * bins + ij[..., 1].clamp(0, bins - 1)) * bins + ij[..., 0].clamp(0, bins - 1)
    return torch.where(inside, key, torch.full_like(key, -1))


@torch.no_grad()
def cascade_visibility(
    coords: torch.Tensor,
    resolution: int,
    camera_angle_x: torch.Tensor,
    distance: torch.Tensor,
    mesh_scale: torch.Tensor,
    occluder_coords: Optional[torch.Tensor] = None,
    image_resolution: int = 1024,
    bin_scale: float = 2.0,
    per_axis: int = 2,
    eps_cells: float = 2.0,
    max_rank: int = 4,
    rank_bin_scale: float = 1.0,
) -> torch.Tensor:
    """
    Args:
        coords: [N, 4] int (batch, x, y, z) tokens to evaluate.
        resolution: latent grid resolution of `coords`.
        camera_angle_x, distance, mesh_scale: [B] camera parameters.
        occluder_coords: [M, 4] cells that can occlude; defaults to `coords`.
        image_resolution: virtual image size used for projection.
        bin_scale: pixel bins per latent cell across the image (bins = resolution * bin_scale).
        per_axis: sub-points per axis for the coverage estimate (per_axis ** 3 per cell).
        eps_cells: depth tolerance in cell sizes for "front-most".
        max_rank: rank normalisation.
        rank_bin_scale: bins per cell for the rank count; kept at cell scale so an occluder
            centre and the occluded centre share a bin despite perspective.

    Returns:
        [N, 2] float tensor (rho, rank).
    """
    device = coords.device
    occ = coords if occluder_coords is None else occluder_coords
    bins = max(1, int(round(resolution * bin_scale)))
    B = int(max(coords[:, 0].max().item(), occ[:, 0].max().item())) + 1 if coords.shape[0] else 1
    # One cell is 2 / (R - 1) latent units = 1 / ((R - 1) * mesh_scale) world units.
    eps = eps_cells / ((resolution - 1) * mesh_scale.float().to(device))

    offs = subpoint_offsets(resolution, per_axis, device)
    camera = (camera_angle_x, distance, mesh_scale)

    # z-buffer from occluder sub-points
    occ_pts = grid_points(occ[:, 1:], resolution)[:, None, :] + offs[None]
    occ_pix, occ_depth = project_points(occ_pts, occ[:, 0], *camera, image_resolution)
    occ_key = _bin_keys(occ_pix, occ[:, 0], image_resolution, bins)
    zbuf = torch.full((B * bins * bins,), float('inf'), device=device)
    valid = occ_key >= 0
    zbuf.scatter_reduce_(0, occ_key[valid], occ_depth[valid].float(), reduce='amin')

    # coverage of each token
    tok_pts = grid_points(coords[:, 1:], resolution)[:, None, :] + offs[None]
    tok_pix, tok_depth = project_points(tok_pts, coords[:, 0], *camera, image_resolution)
    tok_key = _bin_keys(tok_pix, coords[:, 0], image_resolution, bins)
    tok_eps = eps[coords[:, 0].long()][:, None]
    front = (tok_key >= 0) & (tok_depth <= zbuf[tok_key.clamp_min(0)] + tok_eps)
    rho = front.float().mean(dim=1)

    # rank of each token centre among occluder centres in the same (cell-sized) bin
    rbins = max(1, int(round(resolution * rank_bin_scale)))
    occ_c_pix, occ_c_depth = project_points(grid_points(occ[:, 1:], resolution), occ[:, 0], *camera, image_resolution)
    occ_c_key = _bin_keys(occ_c_pix, occ[:, 0], image_resolution, rbins)
    ok = occ_c_key >= 0
    span = float(distance.max().item() * 4 + 16)  # depth values are well below this
    comb = occ_c_key[ok].double() * span + occ_c_depth[ok].double()
    comb, _ = torch.sort(comb)
    c_pix, c_depth = project_points(grid_points(coords[:, 1:], resolution), coords[:, 0], *camera, image_resolution)
    c_key = _bin_keys(c_pix, coords[:, 0], image_resolution, rbins)
    lo = torch.searchsorted(comb, c_key.double() * span)
    hi = torch.searchsorted(comb, c_key.double() * span + (c_depth.double() - eps[coords[:, 0].long()].double()))
    rank = (hi - lo).clamp_min(0).float()
    rank = torch.where(c_key >= 0, rank, torch.zeros_like(rank))
    rank = (rank / max_rank).clamp(max=1.0)

    return torch.stack([rho, rank], dim=-1)
