"""
Material prediction for the texture observations: albedo and metallic / roughness maps of the input view, predicted
with the SUPRA-Tex Qwen-Image material adapter (optionally also for full-body tiles and a head box cropped from the
original input, see `detail_views.py`).

A material is a dict
    {'albedo', 'mra': [1024, 1024, 3] uint8, 'alpha': [1024, 1024] uint8,
     'tiles': [{'albedo', 'mra', 'alpha', 'box', 'use_dda'}, ...] (optional),
     'head': {'albedo', 'mra', 'alpha', 'box', 'use_colors', 'use_dda'} (optional)}
with MRA = metallic, roughness, coverage and boxes in the pixels of the 1024 square crop of the input view.
It can be saved to and loaded from a directory (albedo.png, mra.png, tile{i}_*.png + tiles.json, head_*.png +
head.json), so that another 2D material model only needs to produce these images.
"""
from typing import *
import os
import sys
import json
import tempfile
import subprocess
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image

from . import detail_views

SIZE = (1024, 1024)


def normalize_input_alpha(img: Image.Image) -> Tuple[Image.Image, Optional[float]]:
    """
    Scale the alpha of an RGBA input whose opaque body is below 255 (e.g. exporters that write 253 / 254) so that the
    median over the foreground (alpha > 0.8 * 255) becomes 255; otherwise the trusted-pixel rule of the observations
    (alpha >= 254) keeps almost no pixel. Images without alpha or with a 255 foreground are returned unchanged.
    Returns (image, scale or None).
    """
    if img.mode != 'RGBA':
        return img, None
    a = np.asarray(img.getchannel('A')).astype(np.float32)
    fg = a[a > 0.8 * 255]
    if a.min() == 255 or fg.size == 0:
        return img, None
    ref = float(np.median(fg))
    if ref >= 255:
        return img, None
    out = img.copy()
    out.putalpha(Image.fromarray(np.clip(np.round(a * (255.0 / ref)), 0, 255).astype(np.uint8)))
    return out, 255.0 / ref


class MaterialPredictor:
    """
    SUPRA-Tex Qwen-Image material adapter, run in subprocesses of the SUPRA-Tex runtime (`material_worker.py`).

    Args:
        base_model: Qwen-Image-2.1 directory.
        adapter: directory of the material adapter (adapter_model.safetensors + adapter_config.json).
        supra_tex_root: SUPRA-Tex repository.
        runtime_deps: directory with the Python packages of the runtime (`setup.sh --material`).
    """
    def __init__(self, base_model: str, adapter: str, supra_tex_root: str, runtime_deps: Optional[str] = None):
        self.base_model = os.path.abspath(base_model)
        self.checkpoint = os.path.join(os.path.abspath(adapter), 'adapter_model.safetensors')
        self.runtime = os.path.join(os.path.abspath(supra_tex_root), 'deployment', 'runtime', 'qwen')
        self.runtime_deps = os.path.abspath(runtime_deps) if runtime_deps else None
        for path in (self.base_model, self.checkpoint, os.path.join(self.runtime, 'diffsynth')):
            if not os.path.exists(path):
                raise FileNotFoundError(path)

    def _run(self, rgbas: List[Image.Image], gpu: Optional[str]) -> List[dict]:
        with tempfile.TemporaryDirectory() as tmp:
            ins, outs = [], []
            for i, rgba in enumerate(rgbas):
                ins.append(os.path.join(tmp, f'in{i}.png'))
                outs.append(os.path.join(tmp, f'out{i}'))
                rgba.resize(SIZE, Image.Resampling.LANCZOS).save(ins[-1])
            env = os.environ.copy()
            env.update(PYTHONPATH=os.pathsep.join(p for p in (self.runtime, self.runtime_deps) if p),
                       PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1',
                       HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
            if gpu is not None:
                env['CUDA_VISIBLE_DEVICES'] = str(gpu)
            cmd = [sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'material_worker.py'),
                   '--runtime', self.runtime, '--checkpoint', self.checkpoint, '--model-root', self.base_model,
                   '--inputs', *ins, '--outputs', *outs]
            res = subprocess.run(cmd, env=env, cwd=self.runtime, capture_output=True, text=True)
            if res.returncode != 0:
                raise RuntimeError(f'material prediction failed (gpu {gpu}):\n{res.stdout[-3000:]}\n{res.stderr[-3000:]}')
            out = []
            for rgba, o in zip(rgbas, outs):
                out.append({
                    'albedo': np.array(Image.open(os.path.join(o, 'albedo.png')).convert('RGB').resize(SIZE, Image.Resampling.LANCZOS)),
                    'mra': np.array(Image.open(os.path.join(o, 'mra.png')).convert('RGB').resize(SIZE, Image.Resampling.LANCZOS)),
                    'alpha': np.array(Image.fromarray(np.array(rgba.getchannel('A'))).resize(SIZE, Image.Resampling.LANCZOS)),
                })
            return out

    def predict(self, rgbas: List[Image.Image], gpus: Optional[Sequence[str]] = None) -> List[dict]:
        """
        {'albedo', 'mra', 'alpha'} of each RGBA image. With several `gpus` (CUDA_VISIBLE_DEVICES values) the images
        are split into that many batches predicted in parallel; None runs one batch on the visible devices.
        """
        gpus = list(gpus)[:len(rgbas)] if gpus else [None]
        chunks = [list(range(len(rgbas)))[i::len(gpus)] for i in range(len(gpus))]
        with ThreadPoolExecutor(max_workers=len(gpus)) as ex:
            results = list(ex.map(lambda c: self._run([rgbas[i] for i in c[1]], gpus[c[0]]), enumerate(chunks)))
        preds = [None] * len(rgbas)
        for c, r in zip(chunks, results):
            for i, m in zip(c, r):
                preds[i] = m
        return preds


def predict_material(
    predictor: MaterialPredictor,
    image_rgba: Image.Image,
    source: Optional[Image.Image] = None,
    crop: Optional[dict] = None,
    rembg_model: Optional[Callable] = None,
    tiles: int = 0,
    tile_dda: bool = False,
    head_box: Optional[Union[str, Sequence[float]]] = None,
    face_detector: Optional[str] = None,
    min_detail_gain: float = 1.2,
    gpus: Optional[Sequence[str]] = None,
) -> dict:
    """
    Material of the input view, optionally with detail views.

    Args:
        predictor: material model.
        image_rgba: square RGBA crop of the input view (`preprocess_image_rgba`).
        source: original input image and `crop`: its crop geometry (`pipeline.input_crop`); needed for detail views.
        rembg_model: background removal for detail views of an input without alpha.
        tiles: number of full-body tiles (0: none); tiles whose crop has less than `min_detail_gain` times the
            resolution of the full view are skipped.
        tile_dda: one more visibility pass per tile at the tile's pixel pitch.
        head_box: 'auto' (face detector, then a box from the foreground of upright characters), a box
            (x0, y0, x1, y1) in pixels of the 1024 crop, or None.
        face_detector: face detector (deepghs anime face detection ONNX) for head_box='auto'.
        gpus: CUDA_VISIBLE_DEVICES values of the parallel prediction batches.
    """
    jobs = [('full', image_rgba)]
    tile_boxes, head_exact = [], None
    if tiles or head_box:
        assert source is not None and crop is not None, 'detail views need the original input and its crop geometry'
        if crop['has_alpha']:
            orig_rgba = source.convert('RGBA')
        else:
            orig_rgba = rembg_model(source.convert('RGB')).convert('RGBA')
        to_orig = detail_views.crop_mapping(crop['scale'], crop['bbox'])
        full_orig_px = (crop['bbox'][2] - crop['bbox'][0]) / crop['scale']
        rgba_1024 = image_rgba.resize(SIZE, Image.Resampling.LANCZOS)
        alpha = np.array(rgba_1024.getchannel('A'))
        wanted = [(f'tile{i}', b) for i, b in enumerate(detail_views.auto_tiles(alpha, tiles))] if tiles else []
        if head_box:
            if head_box == 'auto':
                box, score = detail_views.detect_head_box(rgba_1024, face_detector) if face_detector else (None, None)
                if box is None:
                    box = detail_views.auto_head_box(alpha)
                    print('[Material] head: no face detected, box from the foreground')
                else:
                    print(f'[Material] head: face detected (score {score:.2f})')
            else:
                box = [float(v) for v in head_box]
            wanted.append(('head', box))
        for name, box in wanted:
            rgba_c, exact, gain = detail_views.crop_detail_view(orig_rgba, box, to_orig, full_orig_px)
            # tiles need extra resolution in the original input; the head view is always used
            if gain < min_detail_gain and name != 'head':
                print(f'[Material] {name}: skipped ({gain:.2f}x the resolution of the full view)')
                continue
            print(f'[Material] {name}: box {[round(v, 1) for v in exact]}, {gain:.2f}x the resolution of the full view')
            jobs.append((name, rgba_c))
            if name == 'head':
                head_exact = exact
            else:
                tile_boxes.append(exact)

    preds = predictor.predict([rgba for _, rgba in jobs], gpus=gpus)
    material = dict(preds[0])
    material['inputs'] = dict(jobs)
    for (name, _), pred in zip(jobs[1:], preds[1:]):
        if name == 'head':
            material['head'] = {**pred, 'box': head_exact, 'use_colors': True, 'use_dda': True}
        else:
            material.setdefault('tiles', []).append({**pred, 'box': tile_boxes[len(material.get('tiles', []))],
                                                     'use_dda': bool(tile_dda)})
    return material


def save_material(material: dict, directory: str) -> None:
    """Write a material to a directory (readable with `load_material`)."""
    os.makedirs(directory, exist_ok=True)
    for stale in ('tiles.json', 'head.json'):
        if os.path.exists(os.path.join(directory, stale)):
            os.remove(os.path.join(directory, stale))
    Image.fromarray(material['albedo']).save(os.path.join(directory, 'albedo.png'))
    Image.fromarray(material['mra']).save(os.path.join(directory, 'mra.png'))
    inputs = material.get('inputs', {})
    for i, t in enumerate(material.get('tiles') or []):
        detail_views.save_detail_view(directory, f'tile{i}', t, inputs[f'tile{i}'])
    if 'head' in material:
        detail_views.save_detail_view(directory, 'head', material['head'], inputs['head'])
    tiles = material.get('tiles') or []
    detail_views.write_index(directory, [t['box'] for t in tiles], bool(tiles and tiles[0]['use_dda']),
                             material['head']['box'] if 'head' in material else None)


def load_material(image_rgba: Image.Image, directory: str) -> dict:
    """Material from a directory with albedo.png / mra.png (and optional detail views); alpha from `image_rgba`."""
    def img(name, mode):
        return Image.open(os.path.join(directory, name)).convert(mode)
    material = {
        'albedo': np.array(img('albedo.png', 'RGB').resize(SIZE, Image.Resampling.LANCZOS)),
        'mra': np.array(img('mra.png', 'RGB').resize(SIZE, Image.Resampling.LANCZOS)),
        'alpha': np.array(Image.fromarray(np.array(image_rgba.getchannel('A'))).resize(SIZE, Image.Resampling.LANCZOS)),
    }
    if os.path.isfile(os.path.join(directory, 'head.json')):
        with open(os.path.join(directory, 'head.json')) as f:
            index = json.load(f)
        material['head'] = {'albedo': np.array(img('head_albedo.png', 'RGB')), 'mra': np.array(img('head_mra.png', 'RGB')),
                            'alpha': np.array(img('head_alpha.png', 'L')), 'box': index['box'],
                            'use_colors': index.get('use_colors', True), 'use_dda': index.get('use_dda', True),
                            **{k: index[k] for k in ('layer_step_voxels', 'layer_band') if k in index}}
    if os.path.isfile(os.path.join(directory, 'tiles.json')):
        with open(os.path.join(directory, 'tiles.json')) as f:
            index = json.load(f)
        material['tiles'] = [{'albedo': np.array(img(f'tile{i}_albedo.png', 'RGB')), 'mra': np.array(img(f'tile{i}_mra.png', 'RGB')),
                              'alpha': np.array(img(f'tile{i}_alpha.png', 'L')), 'box': t['box'],
                              'use_dda': index.get('use_dda', False),
                              **{k: index[k] for k in ('layer_step_voxels', 'layer_band') if k in index}}
                             for i, t in enumerate(index['tiles'])]
    return material
