"""
Texture observations: the visible part of the generated surface with the predicted materials, encoded with the
frozen texture VAE into the latent space the texture flow model generates.

    voxels (PBR attributes) --visibility--> visible voxels --texture encoder--> partial latent
    + rho  (observed voxels / all voxels of each latent cell)
    + dist (six-neighbour steps from an observed cell to the nearest unobserved surface cell)

Visibility is the pixel-first DDA of `dda.py` on the trusted pixels of the input alpha. Grids coarser than 1024^3
are expanded to their 1024^3 children for the DDA (a voxel is visible when any child is); finer grids are traced
directly. Voxel space is [-0.5, 0.5]^3 with the front camera at (0, 0, distance * mesh_scale) looking at -z, +y up.
"""
from typing import *
import math
import numpy as np
import torch
import torch.nn.functional as F

from ...modules import sparse as sp

IMAGE_RESOLUTION = 1024   # trusted masks / material maps / DDA image
DDA_RESOLUTION = 1024     # base voxel grid of the DDA


def trusted_mask_from_alpha(alpha: np.ndarray, threshold: int = 254, erode: int = 5) -> torch.Tensor:
    """Trusted pixels: alpha >= 254, then a 5x5 erosion. alpha: [H, W] uint8."""
    from PIL import Image, ImageFilter
    mask = Image.fromarray(np.where(alpha >= threshold, 255, 0).astype(np.uint8))
    mask = mask.resize((IMAGE_RESOLUTION, IMAGE_RESOLUTION), Image.Resampling.NEAREST)
    if erode > 1:
        mask = mask.filter(ImageFilter.MinFilter(erode))
    return torch.from_numpy(np.asarray(mask).copy() == 255)


def _voxel_pixels(coords: torch.Tensor, camera: dict, voxel_resolution: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Voxel centres -> continuous pixel coords (pixel i covers [i, i+1)) and view depth."""
    R, W = voxel_resolution, IMAGE_RESOLUTION
    v = (coords.float() + 0.5) / R - 0.5
    f = 16.0 / math.tan(float(camera['camera_angle_x']) / 2.0) * W / 32.0
    depth = float(camera['distance']) * float(camera.get('mesh_scale', 1.0)) - v[:, 2]
    x = f * v[:, 0] / depth + W / 2
    y = W / 2 - f * v[:, 1] / depth
    return torch.stack([x, y], dim=-1), depth


def visible_voxels(coords: torch.Tensor, camera: dict, trusted: torch.Tensor, voxel_resolution: int = 1024,
                   box=None, layer: Optional[dict] = None) -> torch.Tensor:
    """
    Args:
        coords: [V, 3] int voxel coords at `voxel_resolution`^3 (view-aligned).
        camera: {'camera_angle_x', 'distance', 'mesh_scale'}.
        trusted: [1024, 1024] bool mask of reliable pixels.
        box: optional (x0, y0, x1, y1); `trusted` is then a 1024^2 close-up of that box of the view.
        layer: optional {'layer_step_voxels', 'layer_band'} of a close-up (dda.pixel_first_occupied).

    Returns:
        [V] bool, True for voxels owned by a trusted first-hit pixel.
    """
    from . import dda
    if voxel_resolution > DDA_RESOLUTION:
        # finer grids (1536 cascade and its fallbacks): DDA directly on the voxel grid, the image stays 1024^2
        bits, ordered, order = dda.build_occupancy_index(coords.cpu().long(), grid=voxel_resolution)
        owners = dda.pixel_first_occupied(dict(camera), bits, trusted.cpu(), grid=voxel_resolution, box=box, **(layer or {}))
        return dda.owner_rows(coords.cpu(), owners, ordered, order, grid=voxel_resolution).to(coords.device)
    k = DDA_RESOLUTION // voxel_resolution
    assert k * voxel_resolution == DDA_RESOLUTION, 'voxel resolution must divide 1024'
    fine = coords.cpu().long()
    if k > 1:
        offs = torch.stack(torch.meshgrid(*[torch.arange(k)] * 3, indexing='ij'), -1).reshape(-1, 3)
        fine = (fine[:, None, :] * k + offs[None]).reshape(-1, 3)
    bits, ordered, order = dda.build_occupancy_index(fine)
    owners = dda.pixel_first_occupied(dict(camera), bits, trusted.cpu(), box=box, **(layer or {}))
    visible = dda.owner_rows(fine, owners, ordered, order)
    if k > 1:
        visible = visible.reshape(-1, k ** 3).any(dim=1)
    return visible.to(coords.device)


def sample_image_attrs(coords: torch.Tensor, camera: dict, albedo: np.ndarray, mra: np.ndarray,
                       voxel_resolution: int = 1024, head: Optional[dict] = None, head_feather: float = 0.1,
                       tiles: Optional[list] = None) -> torch.Tensor:
    """
    Read predicted materials at each voxel's projection (inference / Qwen source).
    albedo, mra: [H, W, 3] uint8 images (MRA = metallic, roughness, coverage).
    head (optional): a close-up prediction of a sub-box of the same image, {'albedo', 'mra': [h, w, 3] uint8,
    'alpha': [h, w] uint8, 'box': (x0, y0, x1, y1) in IMAGE_RESOLUTION pixels}. Voxels projecting into the box take its
    values, colour-aligned to the full prediction on the voxels inside the box (albedo: per-channel gain, metallic /
    roughness: shift), blended with a weight ramping 0 -> 1 over `head_feather` of the box at its edges and times
    the close-up's alpha.
    tiles (optional): close-ups of the same form covering the whole body (e.g. top / middle / bottom), applied
    before `head`: each aligned to the full prediction like the head, overlaps averaged by weight, then blended over the
    full prediction with the largest tile weight.
    Returns [V, 6] attrs in [0, 1] (base_color 3, metallic, roughness, alpha).
    """
    pix, _ = _voxel_pixels(coords, camera, voxel_resolution)
    def read(img, g, size=IMAGE_RESOLUTION):
        a = np.asarray(img, dtype=np.float32) / 255.0
        t = torch.from_numpy(a if a.ndim == 3 else a[..., None]).permute(2, 0, 1)[None].to(coords.device)
        t = F.interpolate(t, size=(size, size), mode='bilinear', align_corners=False) if t.shape[-1] != size else t
        return F.grid_sample(t, g, mode='bilinear', align_corners=False, padding_mode='border')[0, :, :, 0].T
    grid = (pix / IMAGE_RESOLUTION * 2 - 1)[None, :, None, :]
    a, m = read(albedo, grid), read(mra, grid)
    a0, m0 = a.clone(), m.clone()                       # full prediction = colour reference of every close-up

    def closeup(src):
        """Per-voxel weight [V] and aligned (albedo, mra) [V, 3] of one close-up (zero weight outside its box)."""
        x0, y0, x1, y1 = [float(v) for v in src['box']]
        hp = (pix - pix.new_tensor([x0, y0])) / pix.new_tensor([x1 - x0, y1 - y0])        # [0, 1] inside the box
        inside = ((hp >= 0) & (hp <= 1)).all(dim=-1)
        w = torch.zeros(len(pix), device=pix.device); ha = torch.zeros_like(a0); hm = torch.zeros_like(m0)
        if bool(inside.any()):
            hg = (hp[inside] * 2 - 1)[None, :, None, :]
            ca, cm, cal = read(src['albedo'], hg), read(src['mra'], hg), read(src['alpha'], hg)[:, 0]
            edge = torch.minimum(hp[inside], 1 - hp[inside]).min(dim=-1).values
            wi = (edge / head_feather).clamp(0, 1) * cal
            core = wi > 0.5
            if bool(core.any()):
                ca = ca * (a0[inside][core].mean(0) / ca[core].mean(0).clamp_min(1e-3))
                cm = cm + (m0[inside][core].mean(0) - cm[core].mean(0))
            w[inside], ha[inside], hm[inside] = wi, ca.clamp(0, 1), cm.clamp(0, 1)
        return w, ha, hm, int(inside.sum())

    if tiles:
        wsum = torch.zeros(len(pix), device=pix.device); wmax = torch.zeros_like(wsum)
        asum, msum = torch.zeros_like(a0), torch.zeros_like(m0)
        for t in tiles:
            w, ta, tm, n = closeup(t)
            wsum += w; wmax = torch.maximum(wmax, w); asum += ta * w[:, None]; msum += tm * w[:, None]
        sel = wsum > 1e-6
        a[sel] = a[sel] * (1 - wmax[sel, None]) + (asum[sel] / wsum[sel, None]) * wmax[sel, None]
        m[sel] = m[sel] * (1 - wmax[sel, None]) + (msum[sel] / wsum[sel, None]) * wmax[sel, None]
        print(f'[Observation] {len(tiles)} tiles: {int(sel.sum())} voxels covered, {int((wmax > 0.5).sum())} with weight > 0.5')
    if head is not None:
        w, ha, hm, n = closeup(head)
        if n:
            a = a * (1 - w[:, None]) + ha * w[:, None]
            m = m * (1 - w[:, None]) + hm * w[:, None]
            print(f'[Observation] head close-up: {n} voxels in box, {int((w > 0.5).sum())} with weight > 0.5')
    return torch.cat([a, m[:, :2], torch.ones_like(m[:, 2:3])], dim=-1).clamp(0, 1)


def boundary_distance(all_counts: torch.Tensor, observed_counts: torch.Tensor, resolution: int) -> torch.Tensor:
    """Six-neighbour steps from each surface cell to the nearest unobserved surface cell."""
    active = (all_counts > 0).reshape(resolution, resolution, resolution)
    observed = (observed_counts > 0).reshape_as(active)
    distance = torch.full(active.shape, -1, dtype=torch.int16, device=active.device)
    frontier = active & ~observed
    distance[frontier] = 0
    step = 0
    while bool(frontier.any()):
        grown = torch.zeros_like(frontier)
        grown[1:] |= frontier[:-1]; grown[:-1] |= frontier[1:]
        grown[:, 1:] |= frontier[:, :-1]; grown[:, :-1] |= frontier[:, 1:]
        grown[:, :, 1:] |= frontier[:, :, :-1]; grown[:, :, :-1] |= frontier[:, :, 1:]
        frontier = grown & active & (distance < 0)
        step += 1
        distance[frontier] = step
    # fully observed connected components never meet an unobserved cell
    distance[active & (distance < 0)] = 127
    return distance.reshape(-1)


@torch.no_grad()
def encode_observation(encoder, coords: torch.Tensor, attrs: torch.Tensor, visible: torch.Tensor,
                       latent_resolution: int = 64, voxel_resolution: int = 1024) -> Optional[Dict[str, np.ndarray]]:
    """
    Encode visible voxels into a partial texture latent.

    Args:
        encoder: frozen TRELLIS.2 texture encoder (`tex_enc_next_dc_f16c32_fp16`).
        coords: [V, 3] voxel coords at `voxel_resolution`^3; attrs: [V, 6] in [0, 1]; visible: [V] bool.

    Returns:
        {'coords': [M, 3] uint8, 'feats': [M, 32] float32 (raw latent), 'rho': [M], 'dist': [M]}
        sorted by linear key, or None when nothing is visible.
    """
    if not bool(visible.any()):
        return None
    device = next(encoder.parameters()).device
    sel = coords[visible].to(device).int()
    x = sp.SparseTensor(
        feats=(attrs[visible].to(device).float() * 2 - 1),
        coords=torch.cat([torch.zeros_like(sel[:, :1]), sel], dim=-1),
    )
    z = encoder(x)
    R = latent_resolution
    ratio = voxel_resolution // R
    blocks = coords.to(device).long() // ratio
    keys = (blocks[:, 0] * R + blocks[:, 1]) * R + blocks[:, 2]
    all_counts = torch.bincount(keys, minlength=R ** 3)
    obs_counts = torch.bincount(keys[visible.to(device)], minlength=R ** 3)
    zc = z.coords[:, 1:].long()
    zkeys = (zc[:, 0] * R + zc[:, 1]) * R + zc[:, 2]
    order = torch.argsort(zkeys)
    zkeys, zc, feats = zkeys[order], zc[order], z.feats[order].float()
    rho = obs_counts[zkeys].float() / all_counts[zkeys].clamp_min(1).float()
    dist = boundary_distance(all_counts, obs_counts, R)[zkeys]
    return {
        'coords': zc.cpu().numpy().astype(np.uint8),
        'feats': feats.cpu().numpy().astype(np.float32),
        'rho': rho.cpu().numpy().astype(np.float16),
        'dist': dist.cpu().numpy().astype(np.int16),
    }
