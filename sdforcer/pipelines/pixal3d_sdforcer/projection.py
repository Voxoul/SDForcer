"""
Camera projection of view-aligned latents.

Conventions follow Pixal3D:
  - latent grid index i at resolution R maps to linspace(-1, 1, R)[i];
  - points are rotated into Blender axes (x, -z, y) and scaled by 1 / (2 * mesh_scale);
  - the camera sits at (0, -distance, 0) looking along +Y with +Z up
    (Pixal3D `ProjGrid.front_view_transform_matrix`);
  - focal length in pixels is 16 / tan(fov / 2) * res / 32 (Blender 32 mm sensor).

In latent coordinates this is a camera on the +z axis looking towards -z with +y up, the frame of the texture
observations.
"""
from typing import *
import torch


def grid_points(coords: torch.Tensor, resolution: int) -> torch.Tensor:
    """
    Integer latent coords [N, 3] -> points in [-1, 1].
    Values are taken from torch.linspace(-1, 1, R) built on CPU, exactly as Pixal3D's ProjGrid buffer;
    the closed form -1 + 2i / (R - 1) differs in the last bit and flips thresholded SS voxels.
    """
    ticks = torch.linspace(-1, 1, resolution).to(coords.device)
    return ticks[coords.long()]


def subpoint_offsets(resolution: int, per_axis: int, device=None) -> torch.Tensor:
    """Regular sub-cell offsets [K, 3] (K = per_axis ** 3) in the same [-1, 1] units."""
    if per_axis <= 1:
        return torch.zeros(1, 3, device=device)
    spacing = 2.0 / (resolution - 1)
    ticks = (torch.arange(per_axis, device=device).float() + 0.5) / per_axis - 0.5
    ox, oy, oz = torch.meshgrid(ticks, ticks, ticks, indexing='ij')
    return torch.stack([ox, oy, oz], dim=-1).reshape(-1, 3) * spacing


def focal_pixels(camera_angle_x: torch.Tensor, image_resolution: int) -> torch.Tensor:
    return 16.0 / torch.tan(camera_angle_x / 2.0) * image_resolution / 32.0


def project_points(
    points: torch.Tensor,
    batch_idx: torch.Tensor,
    camera_angle_x: torch.Tensor,
    distance: torch.Tensor,
    mesh_scale: torch.Tensor,
    image_resolution: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Project latent-space points into the front-view camera.

    Args:
        points: [N, 3] or [N, K, 3] points in [-1, 1] latent units.
        batch_idx: [N] batch index of every point row.
        camera_angle_x, distance, mesh_scale: [B] camera parameters.
        image_resolution: square image size in pixels.

    Returns:
        pixels: [..., 2] pixel coordinates (x right, y down), same convention as Pixal3D.
        depth: [...] distance along the viewing axis (positive in front of the camera).
    """
    b = batch_idx.long()
    fov, dist, scale = camera_angle_x[b].float(), distance[b].float(), mesh_scale[b].float()
    if points.dim() == 3:
        fov, dist, scale = fov[:, None], dist[:, None], scale[:, None]
    px, py, pz = points.float().unbind(-1)
    # Blender world: (px, -pz, py) / (2 * scale); camera at (0, -dist, 0) looking +Y.
    wx, wy, wz = px / (2 * scale), -pz / (2 * scale), py / (2 * scale)
    depth = wy + dist
    f = focal_pixels(fov, image_resolution)
    # `depth + 1e-8` as in Pixal3D project_points_to_image_batch (bit-exact pixels)
    x = f * wx / (depth + 1e-8) + image_resolution / 2.0
    y = -(f * wz / (depth + 1e-8)) + image_resolution / 2.0
    return torch.stack([x, y], dim=-1), depth


def pixels_to_grid(pixels: torch.Tensor, image_resolution: int) -> torch.Tensor:
    """Pixel coords -> grid_sample coords in [-1, 1] (Pixal3D: (p + 0.5) / res * 2 - 1)."""
    return (pixels + 0.5) / image_resolution * 2 - 1
