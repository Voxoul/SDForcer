# Adapted from SUPRA-Tex (https://github.com/Supra-3D/SUPRA-Tex, supratex/inference/native_observation.py),
# MIT License, Copyright (c) the SUPRA-Tex authors. Changes: voxel grids other than 1024^3, close-up views of a
# box of the image, rejection of depth-layer boundaries in close-up views.
"""
Pixel-first DDA visibility: every trusted pixel of the input view owns the first occupied voxel along its ray.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

RESOLUTION = 1024
LATENT_RESOLUTION = 64


def build_occupancy_index(coords: torch.Tensor, grid: int = RESOLUTION) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return an exact packed occupancy bitset and sorted row map (`grid`^3 voxel grid; the image stays 1024^2)."""
    values = coords.detach().cpu().numpy().astype(np.int64, copy=False)
    if values.ndim != 2 or values.shape[1] != 3:
        raise ValueError("surface coordinates must have shape [N,3]")
    if values.size and (values.min() < 0 or values.max() >= grid):
        raise ValueError("surface coordinates are outside the material volume")
    keys = (values[:, 0] * grid + values[:, 1]) * grid + values[:, 2]
    order = np.argsort(keys)
    ordered = keys[order]
    if ordered.size > 1 and np.any(ordered[1:] == ordered[:-1]):
        raise ValueError("surface coordinates contain duplicate cells")
    bits = np.zeros((grid ** 3 + 7) // 8, dtype=np.uint8)
    if keys.size:
        np.bitwise_or.at(bits, keys >> 3, np.left_shift(np.uint8(1), (keys & 7).astype(np.uint8)))
    return bits, ordered, order.astype(np.int64, copy=False)


_DDA_BATCH_KERNEL: Any | None = None

def _dda_batch_kernel() -> Any:
    """Lazily compile the CPU DDA kernel so mesh-depth mode needs no Numba."""
    global _DDA_BATCH_KERNEL
    if _DDA_BATCH_KERNEL is not None:
        return _DDA_BATCH_KERNEL
    try:
        import numba
    except ImportError as error:
        raise RuntimeError("pixel_dda visibility requires numba") from error

    @numba.njit(parallel=True, cache=True)
    def kernel(
        ray_origin: np.ndarray,
        ray_directions: np.ndarray,
        occupancy_bits: np.ndarray,
        grid_min: float,
        grid_max: float,
        resolution: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        ray_count = ray_directions.shape[0]
        owners = np.full((ray_count, 3), -1, dtype=np.int32)
        reasons = np.full(ray_count, 3, dtype=np.uint8)
        # Per-ray count of multi-axis (diagonal) steps.  Written only at
        # ray_index, so prange stays race-free; summed by the caller.
        ties = np.zeros(ray_count, dtype=np.int64)
        cell_size = (grid_max - grid_min) / resolution
        slab_epsilon = 1e-14
        tie_epsilon = 1e-12

        for ray_index in numba.prange(ray_count):
            direction = ray_directions[ray_index]
            valid_ray = True
            for axis in range(3):
                if not np.isfinite(ray_origin[axis]) or not np.isfinite(direction[axis]):
                    valid_ray = False
            if not valid_ray:
                continue
            if (
                abs(direction[0]) < slab_epsilon
                and abs(direction[1]) < slab_epsilon
                and abs(direction[2]) < slab_epsilon
            ):
                continue

            t_entry = -np.inf
            t_exit = np.inf
            intersects = True
            for axis in range(3):
                component = direction[axis]
                if abs(component) < slab_epsilon:
                    if ray_origin[axis] < grid_min or ray_origin[axis] > grid_max:
                        intersects = False
                        break
                else:
                    t1 = (grid_min - ray_origin[axis]) / component
                    t2 = (grid_max - ray_origin[axis]) / component
                    if t1 > t2:
                        temporary = t1
                        t1 = t2
                        t2 = temporary
                    if t1 > t_entry:
                        t_entry = t1
                    if t2 < t_exit:
                        t_exit = t2
            if not intersects or t_entry > t_exit or t_exit < 0.0:
                reasons[ray_index] = 2
                continue

            t_start = max(t_entry, 0.0)
            # Enter the half-open grid interior deterministically.  This avoids
            # floor(1024) for a ray entering exactly through the +AABB face.
            entry_epsilon = max(1e-12, abs(t_start) * 1e-12)
            point = ray_origin + (t_start + entry_epsilon) * direction
            current = np.empty(3, dtype=np.int32)
            step = np.zeros(3, dtype=np.int32)
            t_delta = np.full(3, np.inf, dtype=np.float64)
            t_max = np.full(3, np.inf, dtype=np.float64)
            for axis in range(3):
                cell = int(math.floor((point[axis] - grid_min) / cell_size))
                if cell < 0:
                    cell = 0
                elif cell >= resolution:
                    cell = resolution - 1
                current[axis] = cell
                component = direction[axis]
                if component > slab_epsilon:
                    step[axis] = 1
                    boundary = grid_min + (cell + 1) * cell_size
                    t_max[axis] = (boundary - ray_origin[axis]) / component
                    t_delta[axis] = cell_size / component
                elif component < -slab_epsilon:
                    step[axis] = -1
                    boundary = grid_min + cell * cell_size
                    t_max[axis] = (boundary - ray_origin[axis]) / component
                    t_delta[axis] = -cell_size / component

            max_steps = 3 * resolution + 3
            for _ in range(max_steps):
                key = (
                    (np.int64(current[0]) * resolution + current[1]) * resolution
                    + current[2]
                )
                byte_value = occupancy_bits[key >> 3]
                if byte_value & (1 << (key & 7)):
                    owners[ray_index, 0] = current[0]
                    owners[ray_index, 1] = current[1]
                    owners[ray_index, 2] = current[2]
                    reasons[ray_index] = 0
                    break

                next_t = min(t_max[0], t_max[1], t_max[2])
                if not np.isfinite(next_t) or next_t > t_exit + tie_epsilon:
                    reasons[ray_index] = 1
                    break
                tolerance = tie_epsilon * max(1.0, abs(next_t))
                in_bounds = True
                # Step all axes crossed at the same ray parameter.  This is the
                # half-open tie rule for edge/corner hits and is deterministic.
                crossed = 0
                for axis in range(3):
                    if abs(t_max[axis] - next_t) <= tolerance:
                        crossed += 1
                        current[axis] += step[axis]
                        t_max[axis] += t_delta[axis]
                        if current[axis] < 0 or current[axis] >= resolution:
                            in_bounds = False
                # A multi-axis step is a diagonal move, so it can skip cells that
                # share only an edge or corner.  The rule is frozen and fixture
                # verified; count the events so the magnitude is known over a
                # full corpus (~2e12 rays) instead of assumed negligible.
                if crossed > 1:
                    ties[ray_index] += 1
                if not in_bounds:
                    reasons[ray_index] = 1
                    break

        return owners, reasons, ties

    _DDA_BATCH_KERNEL = kernel
    return _DDA_BATCH_KERNEL


# Optional admission rules, off by default. On well-aligned demo inputs they
# removed 3-10% of trusted pixels without a visible change, so the released
# behavior keeps only the depth-discontinuity rule.
SILHOUETTE_MARGIN = 0
GRAZING_COS = 0.0


def _admitted_pixels(depth: np.ndarray, missed: np.ndarray, focal: tuple[float, float], depth_edge_rtol: float,
                     silhouette_margin: int = SILHOUETTE_MARGIN, grazing_cos: float = GRAZING_COS,
                     stats: dict | None = None, window: int = 3, abs_step: float | None = None,
                     step_dilate: int = 0) -> np.ndarray:
    """Return pixels whose first-hit depth is a reliable observation.

    ``depth`` is the first-hit view depth (NaN without a trusted hit) and
    ``missed`` marks trusted rays that left the volume, i.e. the image
    foreground outside the geometry silhouette. A local depth discontinuity
    always rejects a pixel. Two optional rules can also reject pixels near the
    geometry silhouette (``silhouette_margin`` pixels), where image/geometry
    misalignment lands colors on the wrong surface, and at grazing incidence
    (cosine below ``grazing_cos``, from the screen-space depth slope), where one
    pixel stretches over a large surface area.
    """
    import torch.nn.functional as F

    masked = torch.from_numpy(depth)
    # window: depth-discontinuity neighbourhood in pixels (3; a denser close-up uses the same physical width)
    local_max = F.max_pool2d(masked.nan_to_num(-torch.inf)[None, None], window, 1, window // 2)[0, 0]
    local_min = -F.max_pool2d((-masked).nan_to_num(-torch.inf)[None, None], window, 1, window // 2)[0, 0]
    relative = ((local_max - local_min) / masked).nan_to_num(nan=0., posinf=0., neginf=0.)
    edge = relative.numpy() > depth_edge_rtol
    if abs_step is not None:
        # layer boundaries (close-up views): a depth step larger than abs_step between neighbouring
        # pixels (e.g. hair lying a few voxels in front of the cheek) is far below the relative test; reject a band of
        # step_dilate pixels around it, where small image / geometry misalignment puts colours on the wrong layer
        mx = F.max_pool2d(masked.nan_to_num(-torch.inf)[None, None], 3, 1, 1)[0, 0]
        mn = -F.max_pool2d((-masked).nan_to_num(-torch.inf)[None, None], 3, 1, 1)[0, 0]
        step = ((mx - mn).nan_to_num(nan=0., posinf=0., neginf=0.) > abs_step).float()
        if step_dilate > 0:
            step = F.max_pool2d(step[None, None], 2 * step_dilate + 1, 1, step_dilate)[0, 0]
        layer = step.numpy() > 0
        if stats is not None:
            stats['rejected_layer_step'] = int((~np.isnan(depth) & layer & ~edge).sum())
        edge = edge | layer
    near_silhouette = np.zeros_like(edge)
    if silhouette_margin > 0 and missed.any():
        size = 2 * silhouette_margin + 1
        near_silhouette = F.max_pool2d(torch.from_numpy(missed).float()[None, None], size, 1, silhouette_margin)[0, 0].numpy() > 0
    grazing = np.zeros_like(edge)
    if grazing_cos > 0:
        # Central differences in pixels; a missing neighbour leaves NaN and is
        # not rejected here. Dividing by the pixel footprint (depth / focal)
        # turns the depth change into the surface slope along each image axis.
        dz_dx = np.full_like(depth, np.nan)
        dz_dy = np.full_like(depth, np.nan)
        dz_dx[:, 1:-1] = (depth[:, 2:] - depth[:, :-2]) * .5
        dz_dy[1:-1, :] = (depth[2:, :] - depth[:-2, :]) * .5
        with np.errstate(invalid="ignore", divide="ignore"):
            slope2 = (dz_dx * np.float32(focal[0]) / depth) ** 2 + (dz_dy * np.float32(focal[1]) / depth) ** 2
            grazing = slope2 > np.float32(1 / grazing_cos ** 2 - 1)
    hit = ~np.isnan(depth)
    admitted = hit & ~edge & ~near_silhouette & ~grazing
    if stats is not None:
        stats.update(trusted_rays=int(hit.sum() + missed.sum()), first_hits=int(hit.sum()),
                     rejected_depth_edge=int((hit & edge).sum()),
                     rejected_silhouette=int((hit & ~edge & near_silhouette).sum()),
                     rejected_grazing=int((hit & ~edge & ~near_silhouette & grazing).sum()),
                     admitted=int(admitted.sum()))
    return admitted


def pixel_first_occupied(camera: dict[str, Any], occupancy: np.ndarray, trusted: torch.Tensor, depth_edge_rtol: float = 0.04,
                         stats: dict | None = None, grid: int = RESOLUTION, box=None,
                         layer_step_voxels: float = 3.5, layer_band: int = 4) -> torch.Tensor:
    """Map trusted camera pixels to their first occupied volume cell.

    grid: voxel grid resolution (the image stays RESOLUTION^2).
    box (x0, y0, x1, y1), optional: `trusted` is then a RESOLUTION^2 close-up covering that box of the RESOLUTION^2
    view (a crop of the same camera), i.e. rays at the close-up's denser pixel pitch; admission uses the close-up's
    focal length, and depth-layer boundaries (steps above `layer_step_voxels`, dilated by `layer_band` pixels) are
    rejected.
    """
    if trusted.shape != (RESOLUTION, RESOLUTION):
        raise ValueError("trusted alpha mask must be 1024 by 1024")
    if "camera_angle_x" not in camera or "distance" not in camera:
        raise ValueError("camera must supply camera_angle_x and distance")
    ys, xs = torch.nonzero(trusted, as_tuple=True)
    x, y = xs.cpu().numpy(), ys.cpu().numpy()
    focal = 16.0 / math.tan(float(camera["camera_angle_x"]) / 2.0) * RESOLUTION / 32.0
    if box is None:
        directions = np.column_stack(((x + .5 - RESOLUTION / 2) / focal, -(y + .5 - RESOLUTION / 2) / focal, -np.ones_like(x))).astype(np.float64)
        adm_focal, window, layer_kw = (focal, focal), 3, {}
    else:
        bx0, by0, bx1, by1 = [float(v) for v in box]
        sx, sy = (bx1 - bx0) / RESOLUTION, (by1 - by0) / RESOLUTION
        xf, yf = bx0 + (x + .5) * sx, by0 + (y + .5) * sy
        directions = np.column_stack(((xf - RESOLUTION / 2) / focal, -(yf - RESOLUTION / 2) / focal, -np.ones_like(x))).astype(np.float64)
        adm_focal = (focal / sx, focal / sy)
        # same physical width as the full view's 3-pixel depth-edge window: 3 / s close-up pixels
        window = 2 * int(round((3 / min(sx, sy) - 1) / 2)) + 1
        layer_kw = dict(abs_step=layer_step_voxels / grid, step_dilate=layer_band)
    origin = np.array([0.0, 0.0, float(camera["distance"]) * float(camera.get("mesh_scale", 1.0))], dtype=np.float64)
    owners, reasons, _ties = _dda_batch_kernel()(origin, directions, occupancy, -0.5, 0.5, grid)
    hit_mask = reasons == 0
    hit = owners[hit_mask]
    if not hit.size:
        raise RuntimeError("no trusted pixels intersect the material volume")
    # Admission runs per pixel, before owner cells are deduplicated; applying
    # it after unique-owner reduction would be wrong.
    depth = np.full((RESOLUTION, RESOLUTION), np.nan, dtype=np.float32)
    hit_depth = origin[2] - ((hit[:, 2].astype(np.float64) + .5) / grid - .5)
    depth[y[hit_mask], x[hit_mask]] = hit_depth.astype(np.float32)
    missed = np.zeros((RESOLUTION, RESOLUTION), dtype=bool)
    missed[y[~hit_mask], x[~hit_mask]] = True
    admitted = _admitted_pixels(depth, missed, adm_focal, depth_edge_rtol, stats=stats, window=window, **layer_kw)
    retained = hit_mask.copy()
    retained[hit_mask] &= admitted[y[hit_mask], x[hit_mask]]
    hit = owners[retained]
    if not hit.size:
        raise RuntimeError("observation admission removed every first-hit observation")
    keys = np.unique((hit[:, 0].astype(np.int64) * grid + hit[:, 1]) * grid + hit[:, 2])
    return torch.from_numpy(np.stack((keys // (grid * grid), (keys // grid) % grid, keys % grid), axis=1).astype(np.int32))


def owner_rows(coords: torch.Tensor, owners: torch.Tensor, ordered: np.ndarray, order: np.ndarray, grid: int = RESOLUTION) -> torch.Tensor:
    values = owners.cpu().numpy().astype(np.int64, copy=False)
    keys = (values[:, 0] * grid + values[:, 1]) * grid + values[:, 2]
    positions = np.searchsorted(ordered, keys)
    if positions.size and (np.any(positions >= ordered.size) or np.any(ordered[positions] != keys)):
        raise RuntimeError("visible owner is absent from the surface support")
    result = torch.zeros(coords.shape[0], dtype=torch.bool, device=coords.device)
    if positions.size:
        result[torch.as_tensor(order[positions], device=coords.device)] = True
    return result
