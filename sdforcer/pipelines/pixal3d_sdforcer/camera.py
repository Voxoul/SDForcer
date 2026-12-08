"""
Camera of the input view: field of view estimated with MoGe-2, camera distance such that the unit cube fills the
image width (Pixal3D convention).

MoGe 2.0 needs the `utils3d` version bundled with the SUPRA-Tex runtime, which differs from the one used by
o_voxel, so it runs in a subprocess with the SUPRA-Tex runtime on its PYTHONPATH.
"""
from typing import *
import os
import sys
import json
import math
import tempfile
import subprocess
import numpy as np
import torch
from PIL import Image


def compute_f_pixels(camera_angle_x: float, resolution: int) -> float:
    focal_length = 16.0 / torch.tan(torch.tensor(camera_angle_x / 2.0))
    f_pixels = focal_length * resolution / 32.0
    return float(f_pixels.item())


def distance_from_fov(camera_angle_x, grid_point, target_point, mesh_scale, image_resolution):
    rotation_matrix = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
    gp = grid_point.to(torch.float32) @ rotation_matrix.T
    gp = gp / mesh_scale / 2
    xw, yw, zw = gp[0].item(), gp[1].item(), gp[2].item()
    xt, yt = float(target_point[0].item()), float(target_point[1].item())
    f_pixels = compute_f_pixels(camera_angle_x, image_resolution)
    x_ndc = xt - image_resolution / 2.0
    y_ndc = -(yt - image_resolution / 2.0)
    distance_x = f_pixels * xw / x_ndc - yw
    return {"distance_from_x": float(distance_x), "f_pixels": float(f_pixels)}


def camera_from_fov(camera_angle_x: float, mesh_scale: float = 1.0, extend_pixel: int = 0,
                    image_resolution: int = 512) -> dict:
    """{'camera_angle_x', 'distance', 'mesh_scale'} for a horizontal field of view in radians."""
    distance = distance_from_fov(
        camera_angle_x, torch.tensor([-1.0, 0.0, 0.0]),
        torch.tensor([0 - extend_pixel, image_resolution - 1 + extend_pixel]), mesh_scale, image_resolution,
    )["distance_from_x"]
    return {'camera_angle_x': float(camera_angle_x), 'distance': distance, 'mesh_scale': mesh_scale}


class MoGeCameraEstimator:
    """
    Args:
        model_path: MoGe-2 checkpoint (model.pt of Ruicheng/moge-2-vitl).
        supra_tex_root: SUPRA-Tex repository (its runtime provides `moge` and `utils3d`).
    """
    def __init__(self, model_path: str, supra_tex_root: str):
        self.model_path = os.path.abspath(model_path)
        self.runtime = os.path.join(os.path.abspath(supra_tex_root), 'deployment', 'runtime')

    def intrinsics(self, image: Image.Image) -> np.ndarray:
        """Normalized 3x3 intrinsics of an image (MoGeModel.infer)."""
        image_np = np.array(image.convert('RGB')).astype(np.float32) / 255.0
        with tempfile.TemporaryDirectory() as tmp:
            np.save(os.path.join(tmp, 'image.npy'), image_np.transpose(2, 0, 1))
            code = (
                "import json, numpy as np, torch\n"
                "from moge.model.v2 import MoGeModel\n"
                f"m = MoGeModel.from_pretrained({self.model_path!r}).to('cuda').eval()\n"
                f"x = torch.from_numpy(np.load({os.path.join(tmp, 'image.npy')!r})).cuda()\n"
                "with torch.no_grad(): out = m.infer(x)\n"
                "print('MOGE_INTRINSICS=' + json.dumps(out['intrinsics'].squeeze().cpu().tolist()))\n")
            env = dict(os.environ, PYTHONPATH=os.pathsep.join([os.path.join(self.runtime, 'moge'),
                                                                os.path.join(self.runtime, 'utils3d')]))
            res = subprocess.run([sys.executable, '-c', code], env=env, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f'MoGe failed:\n{res.stdout[-3000:]}\n{res.stderr[-3000:]}')
        line = [l for l in res.stdout.splitlines() if l.startswith('MOGE_INTRINSICS=')][-1]
        return np.array(json.loads(line.split('=', 1)[1]), dtype=np.float32)

    def __call__(self, image: Image.Image, mesh_scale: float = 1.0, extend_pixel: int = 0,
                 image_resolution: int = 512) -> dict:
        """Camera of the preprocessed (square) input image."""
        width = image.size[0]
        fx = self.intrinsics(image)[0, 0] * width
        camera_angle_x = 2 * math.atan(width / (2 * fx))
        return camera_from_fov(camera_angle_x, mesh_scale, extend_pixel, image_resolution)
