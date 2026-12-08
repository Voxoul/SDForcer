"""
Nodes: Load Image, Load Pipeline -> Preprocess Image -> Estimate Camera -> Predict Material -> Generate -> Export GLB.
"""
import os
import numpy as np
import torch
from PIL import Image

import folder_paths
from comfy import model_management

from sdforcer.pipelines import Pixal3DSDForcerImageTo3DPipeline
from sdforcer.pipelines.pixal3d_sdforcer.camera import MoGeCameraEstimator, camera_from_fov
from sdforcer.pipelines.pixal3d_sdforcer.material import (
    MaterialPredictor, normalize_input_alpha, predict_material)
from sdforcer.pipelines.pixal3d_sdforcer.mesh import to_glb
from sdforcer.pipelines.pixal3d_sdforcer.export import export_glb

try:
    from comfy_api.latest import Types
except ImportError:          # ComfyUI without the 3D file type
    Types = None

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
CATEGORY = 'Pixal3D-SDForcer'

PIPELINE = 'PIXAL3D_SDFORCER_PIPELINE'
INPUT = 'PIXAL3D_SDFORCER_INPUT'
CAMERA = 'PIXAL3D_SDFORCER_CAMERA'
MATERIAL = 'PIXAL3D_SDFORCER_MATERIAL'
MESH = 'PIXAL3D_SDFORCER_MESH'

_PIPELINES = {}


def _resolve(path: str) -> str:
    """Paths relative to the repository root."""
    return path if os.path.isabs(path) else os.path.join(ROOT, path)


def _to_pil(image: torch.Tensor, mask: torch.Tensor = None) -> Image.Image:
    """ComfyUI IMAGE [1, H, W, 3] (+ MASK [1, H, W], 1 = transparent) -> PIL RGB / RGBA."""
    pixels = image[0].detach().cpu().float().clamp(0, 1).mul(255).round().byte().numpy()
    pil = Image.fromarray(pixels[..., :3])
    if mask is not None:
        mask = mask[0] if mask.ndim == 3 else mask
        mask = mask.detach().cpu().float()
        # LoadImage returns an empty 64x64 mask for images without alpha
        if mask.any() and tuple(mask.shape) == (pil.height, pil.width):
            pil.putalpha(Image.fromarray((1 - mask.clamp(0, 1)).mul(255).round().byte().numpy()))
    return pil


def _to_image(pil: Image.Image) -> torch.Tensor:
    return torch.from_numpy(np.asarray(pil.convert('RGB')).astype(np.float32) / 255.0)[None]


def _array_image(array: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(array.astype(np.float32) / 255.0)[None]


class LoadPipeline:
    CATEGORY = CATEGORY
    FUNCTION = 'load'
    RETURN_TYPES = (PIPELINE,)
    RETURN_NAMES = ('pipeline',)
    DESCRIPTION = 'Load the Pixal3D-SDForcer models (kept in memory between runs).'

    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {
            'model': ('STRING', {'default': 'checkpoints/SDForcer', 'tooltip': 'model folder with pipeline.json (relative to the repository)'}),
            'low_vram': ('BOOLEAN', {'default': False, 'tooltip': 'keep models on the CPU and move them per stage'}),
        }}

    def load(self, model, low_vram):
        model = _resolve(model)
        key = (model, low_vram)
        if key not in _PIPELINES:
            _PIPELINES.clear()
            model_management.unload_all_models()
            model_management.soft_empty_cache()
            pipeline = Pixal3DSDForcerImageTo3DPipeline.from_pretrained(model)
            pipeline.low_vram = low_vram
            pipeline.cuda()
            _PIPELINES[key] = pipeline
        return (_PIPELINES[key],)


class LoadImage:
    CATEGORY = CATEGORY
    FUNCTION = 'load'
    RETURN_TYPES = ('IMAGE', 'MASK')
    RETURN_NAMES = ('image', 'mask')
    DESCRIPTION = ('Load an image of the input folder with PIL, as inference.py does. ComfyUI LoadImage decodes '
                   'with PyAV, whose JPEG / PNG pixels can differ from PIL and change the result.')

    @classmethod
    def INPUT_TYPES(cls):
        input_dir = folder_paths.get_input_directory()
        files = [f for f in os.listdir(input_dir) if os.path.isfile(os.path.join(input_dir, f))]
        files = folder_paths.filter_files_content_types(files, ['image'])
        return {'required': {'image': (sorted(files), {'image_upload': True})}}

    def load(self, image):
        pil = Image.open(folder_paths.get_annotated_filepath(image))
        pil = pil.convert('RGBA') if 'A' in pil.getbands() else pil.convert('RGB')
        pixels = np.asarray(pil.convert('RGB')).astype(np.float32) / 255.0
        if pil.mode == 'RGBA':
            mask = 1.0 - np.asarray(pil.getchannel('A')).astype(np.float32) / 255.0
        else:
            mask = np.zeros((64, 64), dtype=np.float32)
        return torch.from_numpy(pixels)[None], torch.from_numpy(mask)[None]

    @classmethod
    def IS_CHANGED(cls, image):
        import hashlib
        with open(folder_paths.get_annotated_filepath(image), 'rb') as f:
            return hashlib.sha256(f.read()).hexdigest()

    @classmethod
    def VALIDATE_INPUTS(cls, image):
        if not folder_paths.exists_annotated_filepath(image):
            return f'Invalid image file: {image}'
        return True


class PreprocessImage:
    CATEGORY = CATEGORY
    FUNCTION = 'preprocess'
    RETURN_TYPES = (INPUT, 'IMAGE', 'IMAGE')
    RETURN_NAMES = ('input', 'image', 'rgba_crop')
    DESCRIPTION = 'Background removal (when the image has no alpha) and the square crop of the input view.'

    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {'pipeline': (PIPELINE,), 'image': ('IMAGE',)},
                'optional': {'mask': ('MASK', {'tooltip': 'LoadImage mask (1 = transparent)'})}}

    def preprocess(self, pipeline, image, mask=None):
        source, alpha_scale = normalize_input_alpha(_to_pil(image, mask))
        if alpha_scale:
            print(f'[Input] foreground alpha below 255, scaled by {alpha_scale:.4f}')
        rgb, rgba, crop = pipeline.preprocess_image_rgba(source)
        data = {'source': source, 'image': rgb, 'rgba': rgba, 'crop': crop}
        return (data, _to_image(rgb), _to_image(rgba))


class EstimateCamera:
    CATEGORY = CATEGORY
    FUNCTION = 'estimate'
    RETURN_TYPES = (CAMERA, 'FLOAT')
    RETURN_NAMES = ('camera', 'camera_angle_x')
    DESCRIPTION = 'Field of view of the input view (MoGe-2), or a given one.'

    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {
            'pipeline': (PIPELINE,), 'input': (INPUT,),
            'fov': ('FLOAT', {'default': -1.0, 'min': -1.0, 'max': 3.0, 'step': 0.001,
                              'tooltip': 'horizontal field of view in radians; -1 = MoGe-2'}),
            'supra_tex_root': ('STRING', {'default': 'third_party/SUPRA-Tex'}),
        }}

    def estimate(self, pipeline, input, fov, supra_tex_root):
        if fov > 0:
            camera = camera_from_fov(fov)
        else:
            camera = MoGeCameraEstimator(pipeline.camera_model_path, _resolve(supra_tex_root))(input['image'])
        print(f"[Camera] camera_angle_x={camera['camera_angle_x']:.4f}, distance={camera['distance']:.4f}")
        return (camera, float(camera['camera_angle_x']))


class PredictMaterial:
    CATEGORY = CATEGORY
    FUNCTION = 'predict'
    RETURN_TYPES = (MATERIAL, 'IMAGE', 'IMAGE')
    RETURN_NAMES = ('material', 'albedo', 'mra')
    DESCRIPTION = ('Albedo and metallic / roughness of the input view (Qwen-Image + SUPRA-Tex material adapter), '
                   'with full-body tiles and a head view cropped from the original input.')

    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {
            'pipeline': (PIPELINE,), 'input': (INPUT,),
            'tiles': ('INT', {'default': 3, 'min': 0, 'max': 8, 'tooltip': 'full-body tiles (0: none)'}),
            'tile_dda': ('BOOLEAN', {'default': True, 'tooltip': 'one more visibility pass per tile'}),
            'head_box': ('STRING', {'default': 'auto', 'tooltip': "'auto', 'none' or x0,y0,x1,y1 in pixels of the 1024 crop"}),
            'material_gpus': ('STRING', {'default': '', 'tooltip': 'CUDA_VISIBLE_DEVICES of the material model; a comma '
                                                                    'list predicts the views in parallel; empty = current GPU'}),
            'supra_tex_root': ('STRING', {'default': 'third_party/SUPRA-Tex'}),
            'material_deps': ('STRING', {'default': 'third_party/material_deps'}),
        }}

    def predict(self, pipeline, input, tiles, tile_dda, head_box, material_gpus, supra_tex_root, material_deps):
        paths = pipeline.material_model_paths
        material_deps = _resolve(material_deps)
        predictor = MaterialPredictor(paths['base_model'], paths['adapter'], _resolve(supra_tex_root),
                                      material_deps if os.path.isdir(material_deps) else None)
        if head_box in ('', 'none'):
            box = None
        elif head_box == 'auto':
            box = 'auto'
        else:
            box = [float(v) for v in head_box.split(',')]
        if material_gpus:
            gpus = material_gpus.split(',')
        else:
            device = model_management.get_torch_device()
            index = device.index if device.index is not None else torch.cuda.current_device()
            visible = os.environ.get('CUDA_VISIBLE_DEVICES')
            gpus = [visible.split(',')[index].strip() if visible else str(index)]
        material = predict_material(
            predictor, input['rgba'], source=input['source'], crop=input['crop'], rembg_model=pipeline.remove_background,
            tiles=tiles, tile_dda=tile_dda, head_box=box, face_detector=pipeline.face_detector_path, gpus=gpus)
        return (material, _array_image(material['albedo']), _array_image(material['mra']))


class MaterialFromImages:
    CATEGORY = CATEGORY
    FUNCTION = 'build'
    RETURN_TYPES = (MATERIAL,)
    RETURN_NAMES = ('material',)
    DESCRIPTION = 'Material from given albedo and MRA images (aligned to the square crop of the input view).'

    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {'input': (INPUT,), 'albedo': ('IMAGE',),
                             'mra': ('IMAGE', {'tooltip': 'R metallic, G roughness'})}}

    def build(self, input, albedo, mra):
        size = (1024, 1024)
        resize = lambda t: np.array(_to_pil(t).resize(size, Image.Resampling.LANCZOS))
        alpha = np.array(Image.fromarray(np.array(input['rgba'].getchannel('A'))).resize(size, Image.Resampling.LANCZOS))
        return ({'albedo': resize(albedo), 'mra': resize(mra), 'alpha': alpha},)


class Generate:
    CATEGORY = CATEGORY
    FUNCTION = 'generate'
    RETURN_TYPES = (MESH,)
    RETURN_NAMES = ('mesh',)
    DESCRIPTION = 'Sparse structure -> shape 512 -> shape 1024 / 1536 -> texture with observations.'

    @classmethod
    def INPUT_TYPES(cls):
        steps = lambda d: ('INT', {'default': d, 'min': 1, 'max': 100})
        return {
            'required': {
                'pipeline': (PIPELINE,), 'input': (INPUT,), 'camera': (CAMERA,),
                'seed': ('INT', {'default': 2026, 'min': 0, 'max': 0xffffffffffffffff, 'control_after_generate': True}),
                'resolution': (['1536', '1024'], {'default': '1536'}),
                'ss_steps': steps(12), 'shape_steps': steps(20), 'tex_steps': steps(20),
                'max_num_tokens': ('INT', {'default': 49152, 'min': 1024, 'max': 1048576,
                                           'tooltip': 'token budget of the high-resolution stage'}),
                'injection': ('BOOLEAN', {'default': True, 'tooltip': 'observation injection during texture sampling'}),
                'rho_lo': ('FLOAT', {'default': 0.1, 'min': 0.0, 'max': 1.0, 'step': 0.01}),
                'rho_hi': ('FLOAT', {'default': 0.3, 'min': 0.0, 'max': 1.0, 'step': 0.01}),
                't_stop': ('FLOAT', {'default': 0.0, 'min': 0.0, 'max': 1.0, 'step': 0.01}),
                'far_component_gap': ('FLOAT', {'default': 15.0, 'min': 0.0, 'max': 256.0, 'step': 0.5,
                                                'tooltip': 'components farther than this many voxels from the body '
                                                           '(and smaller than far_component_area) are removed; 0 = off'}),
                'far_component_area': ('FLOAT', {'default': 1e-3, 'min': 0.0, 'max': 1.0, 'step': 1e-4}),
            },
            'optional': {'material': (MATERIAL,)},
        }

    def generate(self, pipeline, input, camera, seed, resolution, ss_steps, shape_steps, tex_steps, max_num_tokens,
                 injection, rho_lo, rho_hi, t_stop, far_component_gap, far_component_area, material=None):
        far_component = ({'max_area': far_component_area, 'min_gap_voxels': far_component_gap}
                         if far_component_gap > 0 else None)
        meshes, (_, _, res) = pipeline.run(
            input['image'], camera, seed=seed, preprocess_image=False, pipeline_type=f'{resolution}_cascade',
            sparse_structure_sampler_params={'steps': ss_steps},
            shape_slat_sampler_params={'steps': shape_steps},
            tex_slat_sampler_params={'steps': tex_steps},
            max_num_tokens=max_num_tokens, material=material,
            injection={'rho_lo': rho_lo, 'rho_hi': rho_hi, 't_stop': t_stop} if injection else None,
            far_component=far_component, return_latent=True,
        )
        return ({'mesh': meshes[0], 'resolution': res, 'far_component': far_component},)


class ExportGLB:
    CATEGORY = CATEGORY
    FUNCTION = 'export'
    OUTPUT_NODE = True
    RETURN_TYPES = ('FILE_3D_GLB', 'STRING')
    RETURN_NAMES = ('glb', 'path')
    DESCRIPTION = ('Remeshing, cleanup, simplification, UV unwrapping and texture baking; '
                   'saves the GLB to the ComfyUI output folder.')

    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {
            'pipeline': (PIPELINE,), 'mesh': (MESH,),
            'remesh': ('BOOLEAN', {'default': True}),
            'remesh_project': ('FLOAT', {'default': 0.85, 'min': 0.0, 'max': 1.0, 'step': 0.05}),
            'decimation_target': ('INT', {'default': 1000000, 'min': 0, 'max': 16000000, 'step': 10000,
                                          'tooltip': 'face count of the simplification (0: none)'}),
            'texture_size': ('INT', {'default': 4096, 'min': 512, 'max': 8192, 'step': 512}),
            'texture_format': (['webp', 'png', 'webp_lossy'], {'default': 'webp'}),
            'filename_prefix': ('STRING', {'default': '3d/pixal3d_sdforcer'}),
        }}

    def export(self, pipeline, mesh, remesh, remesh_project, decimation_target, texture_size, texture_format,
               filename_prefix):
        glb = to_glb(mesh['mesh'], pipeline.pbr_attr_layout, mesh['resolution'],
                     decimation_target=decimation_target or None, texture_size=texture_size, remesh=remesh,
                     remesh_project=remesh_project, far_component=mesh['far_component'])
        glb.apply_transform(np.array([[-1, 0, 0, 0], [0, 0, -1, 0], [0, -1, 0, 0], [0, 0, 0, 1]], dtype=np.float64))
        output = folder_paths.get_output_directory()
        folder, name, counter, subfolder, _ = folder_paths.get_save_image_path(filename_prefix, output)
        path = os.path.join(folder, f'{name}_{counter:05}_.glb')
        export_glb(glb, path, texture_format)
        result = (Types.File3D(path) if Types is not None else path, path)
        return {'ui': {'3d': [{'filename': os.path.basename(path), 'subfolder': subfolder, 'type': 'output'}]},
                'result': result}


NODE_CLASS_MAPPINGS = {
    'Pixal3DSDForcerLoadImage': LoadImage,
    'Pixal3DSDForcerLoadPipeline': LoadPipeline,
    'Pixal3DSDForcerPreprocessImage': PreprocessImage,
    'Pixal3DSDForcerEstimateCamera': EstimateCamera,
    'Pixal3DSDForcerPredictMaterial': PredictMaterial,
    'Pixal3DSDForcerMaterialFromImages': MaterialFromImages,
    'Pixal3DSDForcerGenerate': Generate,
    'Pixal3DSDForcerExportGLB': ExportGLB,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    'Pixal3DSDForcerLoadImage': 'Pixal3D-SDForcer: Load Image',
    'Pixal3DSDForcerLoadPipeline': 'Pixal3D-SDForcer: Load Pipeline',
    'Pixal3DSDForcerPreprocessImage': 'Pixal3D-SDForcer: Preprocess Image',
    'Pixal3DSDForcerEstimateCamera': 'Pixal3D-SDForcer: Estimate Camera',
    'Pixal3DSDForcerPredictMaterial': 'Pixal3D-SDForcer: Predict Material',
    'Pixal3DSDForcerMaterialFromImages': 'Pixal3D-SDForcer: Material from Images',
    'Pixal3DSDForcerGenerate': 'Pixal3D-SDForcer: Generate',
    'Pixal3DSDForcerExportGLB': 'Pixal3D-SDForcer: Export GLB',
}
