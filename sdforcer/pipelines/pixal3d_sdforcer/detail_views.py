"""
Detail views for the material prediction: full-body tiles and a head box, cropped from the original input (the
full-body view is downsized to 1024) and predicted separately.

Boxes are in the pixels of the 1024 square crop of the full-body view (`preprocess_image_rgba`: input downsized to
max side 1024, square crop of 1.1 x the foreground bounding box).
"""
from typing import *
import os
import json
import numpy as np
from PIL import Image


def crop_mapping(scale: float, bbox) -> Callable:
    """Full-crop pixel (x, y) -> original-image pixel, for preprocess_image_rgba's `scale` and square `bbox`."""
    k = (bbox[2] - bbox[0]) / 1024
    return lambda x, y: ((bbox[0] + x * k) / scale, (bbox[1] + y * k) / scale)


def _fg_box(alpha: np.ndarray):
    ys, xs = np.nonzero(alpha > 0.8 * 255)
    return xs.min(), xs.max(), ys.min(), ys.max()


def auto_tiles(alpha: np.ndarray, n: int) -> List[List[float]]:
    """n overlapping squares along the foreground's long axis, each spanning its short axis."""
    x0, x1, y0, y1 = _fg_box(alpha)
    w, h = x1 - x0, y1 - y0
    vertical = h >= w
    long_, short = (h, w) if vertical else (w, h)
    side = max(short * 1.03, long_ / n * 1.15) + 1
    c = (x0 + x1) / 2 if vertical else (y0 + y1) / 2
    lo, hi = (y0, y1) if vertical else (x0, x1)
    starts = np.linspace(lo - 8, hi + 8 - side, n) if n > 1 else [(lo + hi - side) / 2]
    return [[c - side / 2, float(t), c + side / 2, float(t) + side] if vertical else
            [float(t), c - side / 2, float(t) + side, c + side / 2] for t in starts]


def auto_head_box(alpha: np.ndarray) -> List[float]:
    """Head box of an upright character: side 0.32 x foreground height, top 4 % above it, centred on the foreground of
    its top 15 % rows (meaningful only for upright humanoids)."""
    x0, x1, y0, y1 = _fg_box(alpha)
    h = y1 - y0
    top = alpha[y0:int(y0 + 0.15 * h)] > 0.8 * 255
    cx = np.nonzero(top)[1].mean()
    side = 0.32 * h
    t = y0 - 0.04 * h
    return [cx - side / 2, t, cx + side / 2, t + side]


def detect_faces(image: Image.Image, weights: str, conf_threshold: float = 0.307, iou_threshold: float = 0.7,
                 size: int = 640) -> List[Tuple[List[float], float]]:
    """
    Faces of an RGB image with the deepghs anime face detector (YOLOv8, `face_detect_v1.4_s/model.onnx` of
    https://huggingface.co/deepghs/anime_face_detection, MIT; also detects realistic faces), run with onnxruntime.
    Pre- / post-processing as `imgutils.detect.detect_faces` (dghs-imgutils, MIT): resize to size x size, RGB / 255,
    confidence threshold (0.307: the model's F1-optimal threshold), NMS. Returns [(x0, y0, x1, y1), score] in image px.
    """
    import onnxruntime as ort
    sess = ort.InferenceSession(weights, providers=['CPUExecutionProvider'])
    x = (np.asarray(image.convert('RGB').resize((size, size)), dtype=np.float32) / 255.0).transpose(2, 0, 1)[None]
    out = sess.run(['output0'], {'images': x})[0][0]                      # [4 + 1, anchors]: cx, cy, w, h, score
    keep = out[4] > conf_threshold
    cx, cy, w, h = out[:4, keep]
    scores = out[4, keep]
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
    area = (boxes[:, 2] - boxes[:, 0] + 1) * (boxes[:, 3] - boxes[:, 1] + 1)
    order, kept = scores.argsort()[::-1], []
    while order.size:
        i, rest = order[0], order[1:]
        kept.append(i)
        iw = np.maximum(0, np.minimum(boxes[i, 2], boxes[rest, 2]) - np.maximum(boxes[i, 0], boxes[rest, 0]) + 1)
        ih = np.maximum(0, np.minimum(boxes[i, 3], boxes[rest, 3]) - np.maximum(boxes[i, 1], boxes[rest, 1]) + 1)
        order = rest[iw * ih / (area[i] + area[rest] - iw * ih) <= iou_threshold]
    scale = np.array([image.width / size, image.height / size] * 2)
    return [((boxes[i] * scale).tolist(), float(scores[i])) for i in kept]


def detect_head_box(rgba_1024: Image.Image, weights: str, k: float = 2.1, up: float = 0.27):
    """
    Head box from the face detector (`detect_faces`) on the 1024 square crop composited on white: the largest face;
    square of side k x face size centred on the face centre moved up by up x face size (forehead / hair).
    Returns (box in 1024 crop px, face score) or (None, None).
    """
    white = Image.alpha_composite(Image.new('RGBA', rgba_1024.size, (255, 255, 255, 255)), rgba_1024.convert('RGBA')).convert('RGB')
    faces = detect_faces(white, weights)
    if len(faces) == 0:
        return None, None
    f, score = max(faces, key=lambda r: (r[0][2] - r[0][0]) * (r[0][3] - r[0][1]))
    s = max(f[2] - f[0], f[3] - f[1]); cx, cy = (f[0] + f[2]) / 2, (f[1] + f[3]) / 2 - up * s
    return [float(cx - k * s / 2), float(cy - k * s / 2), float(cx + k * s / 2), float(cy + k * s / 2)], score


def crop_detail_view(orig_rgba: Image.Image, box, to_orig: Callable, full_orig_px: float) -> Tuple[Image.Image, list, float]:
    """(1024 RGBA close-up from the original, exact full-crop box of the rounded original crop, real detail gain over
    the full-body path). Out-of-image parts are transparent."""
    ox0, oy0 = to_orig(box[0], box[1]); ox1, oy1 = to_orig(box[2], box[3])
    ob = [int(round(v)) for v in (ox0, oy0, ox1, oy1)]
    # inverse of to_orig on the rounded box
    fx = (box[2] - box[0]) / (ox1 - ox0); fy = (box[3] - box[1]) / (oy1 - oy0)
    exact = [box[0] + (ob[0] - ox0) * fx, box[1] + (ob[1] - oy0) * fy, box[2] + (ob[2] - ox1) * fx, box[3] + (ob[3] - oy1) * fy]
    side = ob[2] - ob[0]
    # pixels Qwen sees for this region: close-up min(side, 1024) vs full path side * min(1, 1024 / full_orig_px)
    gain = min(side, 1024) / (side * min(1.0, 1024 / full_orig_px))
    return orig_rgba.crop(tuple(ob)).resize((1024, 1024), Image.Resampling.LANCZOS), exact, gain


def save_detail_view(mdir: str, prefix: str, material: dict, rgba: Image.Image):
    Image.fromarray(material['albedo']).save(os.path.join(mdir, f'{prefix}_albedo.png'))
    Image.fromarray(material['mra']).save(os.path.join(mdir, f'{prefix}_mra.png'))
    rgba.getchannel('A').save(os.path.join(mdir, f'{prefix}_alpha.png'))
    rgba.save(os.path.join(mdir, f'{prefix}_input_rgba.png'))


def write_index(mdir: str, tiles: list, tile_dda: bool, head: Optional[list]):
    """tiles.json / head.json of a material directory (boxes of the detail views)."""
    if tiles:
        with open(os.path.join(mdir, 'tiles.json'), 'w') as f:
            json.dump({'tiles': [{'box': b} for b in tiles], 'use_dda': bool(tile_dda)}, f, indent=1)
    if head is not None:
        with open(os.path.join(mdir, 'head.json'), 'w') as f:
            json.dump({'box': head}, f, indent=1)
