"""
Image to textured GLB with the Pixal3D-SDForcer pipeline.

Steps: background removal and crop -> camera (MoGe-2) -> material of the input view (Qwen-Image + SUPRA-Tex material
adapter; full view, full-body tiles and a head box) -> sparse structure -> shape 512 -> shape 1024 / 1536 ->
texture with observations -> mesh extraction (intersection parity repair, small-loop filling) ->
remeshing, cleanup, simplification -> UV unwrapping, texture baking -> GLB with lossless textures.

    python inference.py --image assets/example_image/T.png --output outputs/T.glb
    python inference.py --image in.png --output out.glb --resolution 1024 --material_gpus 1
    python inference.py --image in.png --output out2.glb --material_dir out_material     # reuse a material

The material of the input view is written to `<output>_material/` and can be reused with --material_dir.
"""
import os
os.environ['OPENCV_IO_ENABLE_OPENEXR'] = '1'
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import time
import argparse
import numpy as np
import torch
from PIL import Image

from sdforcer.pipelines import Pixal3DSDForcerImageTo3DPipeline
from sdforcer.pipelines.pixal3d_sdforcer.camera import MoGeCameraEstimator, camera_from_fov
from sdforcer.pipelines.pixal3d_sdforcer.material import (
    MaterialPredictor, normalize_input_alpha, predict_material, save_material, load_material)
from sdforcer.pipelines.pixal3d_sdforcer.mesh import to_glb
from sdforcer.pipelines.pixal3d_sdforcer.export import export_glb

ROOT = os.path.dirname(os.path.abspath(__file__))
FAR_COMPONENT = {'max_area': 1e-3, 'min_gap_voxels': 15.0}


def parse_box(value):
    if value in (None, 'none'):
        return None
    if value == 'auto':
        return 'auto'
    return [float(v) for v in value.split(',')]


def main():
    parser = argparse.ArgumentParser(description='Pixal3D-SDForcer: image to textured GLB')
    parser.add_argument('--image', type=str, required=True)
    parser.add_argument('--output', type=str, default='output.glb')
    parser.add_argument('--model', type=str, default=os.path.join(ROOT, 'checkpoints', 'SDForcer'),
                        help='model folder (pipeline.json) or Hugging Face repository')
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--resolution', type=int, default=1536, choices=[1024, 1536])
    parser.add_argument('--fov', type=float, default=None, help='horizontal field of view in radians (default: MoGe-2)')
    parser.add_argument('--low_vram', action='store_true', help='keep models on the CPU and move them per stage')
    # material / observations
    parser.add_argument('--material_dir', type=str, default=None, help='reuse a saved material (skips the material model)')
    parser.add_argument('--no_observation', action='store_true', help='texture stage without observations')
    parser.add_argument('--tiles', type=int, default=3, help='full-body tiles of the material prediction (0: none)')
    parser.add_argument('--tile_dda', action=argparse.BooleanOptionalAction, default=True,
                        help='one more visibility pass per tile')
    parser.add_argument('--head_box', type=str, default='auto', help="'auto', 'none' or x0,y0,x1,y1 (pixels of the 1024 crop)")
    parser.add_argument('--injection', type=str, default='0.1,0.3,0.0',
                        help="rho_lo,rho_hi,t_stop of the observation injection, or 'none'")
    parser.add_argument('--material_gpus', type=str, default=None,
                        help='CUDA_VISIBLE_DEVICES of the material prediction; a comma list predicts the views in parallel')
    parser.add_argument('--supra_tex_root', type=str, default=os.path.join(ROOT, 'third_party', 'SUPRA-Tex'))
    parser.add_argument('--material_deps', type=str, default=os.path.join(ROOT, 'third_party', 'material_deps'))
    # export
    parser.add_argument('--remesh', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--remesh_project', type=float, default=0.85,
                        help='fraction of the remeshed vertex displacement projected back to the extracted surface')
    parser.add_argument('--decimation_target', type=int, default=1000000, help='face count of the simplification (0: none)')
    parser.add_argument('--texture_size', type=int, default=4096)
    parser.add_argument('--texture_format', type=str, default='webp', choices=['webp', 'png', 'webp_lossy'])
    args = parser.parse_args()

    timing, t_last = [], time.time()
    def mark(name):
        nonlocal t_last
        now = time.time(); timing.append((name, now - t_last)); t_last = now

    pipeline = Pixal3DSDForcerImageTo3DPipeline.from_pretrained(args.model)
    pipeline.low_vram = args.low_vram
    pipeline.cuda()
    mark('load')

    source, alpha_scale = normalize_input_alpha(Image.open(args.image))
    if alpha_scale:
        print(f'[Input] foreground alpha below 255, scaled by {alpha_scale:.4f}')
    image, image_rgba, crop = pipeline.preprocess_image_rgba(source)
    mark('preprocess')

    if args.fov is not None:
        camera = camera_from_fov(args.fov)
    else:
        camera = MoGeCameraEstimator(pipeline.camera_model_path, args.supra_tex_root)(image)
    print(f"[Camera] camera_angle_x={camera['camera_angle_x']:.4f}, distance={camera['distance']:.4f}")
    mark('camera')

    material = None
    if pipeline.uses_observation and not args.no_observation:
        if args.material_dir is not None:
            material = load_material(image_rgba, args.material_dir)
        else:
            predictor = MaterialPredictor(pipeline.material_model_paths['base_model'], pipeline.material_model_paths['adapter'],
                                          args.supra_tex_root, args.material_deps if os.path.isdir(args.material_deps) else None)
            material = predict_material(
                predictor, image_rgba, source=source, crop=crop, rembg_model=pipeline.remove_background,
                tiles=args.tiles, tile_dda=args.tile_dda, head_box=parse_box(args.head_box),
                face_detector=pipeline.face_detector_path,
                gpus=args.material_gpus.split(',') if args.material_gpus else None)
            material_dir = os.path.splitext(os.path.abspath(args.output))[0] + '_material'
            save_material(material, material_dir)
            print(f'[Material] saved to {material_dir}')
    mark('material')

    injection = None if args.injection == 'none' else dict(zip(('rho_lo', 'rho_hi', 't_stop'), map(float, args.injection.split(','))))
    meshes = pipeline.run(
        image, camera, seed=args.seed, preprocess_image=False, pipeline_type=f'{args.resolution}_cascade',
        material=material, injection=injection, far_component=FAR_COMPONENT, return_latent=True,
    )
    mesh, (_, _, resolution) = meshes[0][0], meshes[1]
    mark('generation')

    glb = to_glb(mesh, pipeline.pbr_attr_layout, resolution, decimation_target=args.decimation_target or None,
                 texture_size=args.texture_size, remesh=args.remesh, remesh_project=args.remesh_project,
                 far_component=FAR_COMPONENT)
    glb.apply_transform(np.array([[-1, 0, 0, 0], [0, 0, -1, 0], [0, -1, 0, 0], [0, 0, 0, 1]], dtype=np.float64))
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    export_glb(glb, args.output, args.texture_format)
    mark('export')
    print(f'[Done] {args.output}')
    print('[Timing] ' + ', '.join(f'{n} {t:.1f}s' for n, t in timing) + f'; total {sum(t for _, t in timing):.1f}s')


if __name__ == '__main__':
    main()
