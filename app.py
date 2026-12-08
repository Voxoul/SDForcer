"""
Gradio demo of the Pixal3D-SDForcer image-to-3D pipeline (the full chain of inference.py): background removal and
crop -> camera (MoGe-2, or a given field of view) -> material of the input view (texture observations) -> sparse
structure -> shape 512 -> shape 1024 / 1536 -> texture -> preview -> GLB export with the full post-processing.

    python app.py                                  # models from checkpoints/SDForcer
    python app.py --model /path/to/SDForcer --material_gpus 1
"""
import os
os.environ['OPENCV_IO_ENABLE_OPENEXR'] = '1'
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import copy
import json
import math
import shutil
import argparse
from datetime import datetime
from typing import *

import cv2
import gradio as gr
import numpy as np
import torch
from PIL import Image
import base64
import io

from sdforcer.pipelines import Pixal3DSDForcerImageTo3DPipeline
from sdforcer.pipelines.pixal3d_sdforcer.camera import MoGeCameraEstimator, camera_from_fov
from sdforcer.pipelines.pixal3d_sdforcer.material import MaterialPredictor, normalize_input_alpha, predict_material
from sdforcer.pipelines.pixal3d_sdforcer.mesh import to_glb
from sdforcer.pipelines.pixal3d_sdforcer.export import export_glb
from sdforcer.renderers import EnvMap
from sdforcer.utils import render_utils

ROOT = os.path.dirname(os.path.abspath(__file__))
TMP_DIR = os.path.join(ROOT, 'tmp')
MAX_SEED = np.iinfo(np.int32).max
FAR_COMPONENT = {'max_area': 1e-3, 'min_gap_voxels': 15.0}       # as in inference.py
GLB_AXES = np.array([[-1, 0, 0, 0], [0, 0, -1, 0], [0, -1, 0, 0], [0, 0, 0, 1]], dtype=np.float64)

parser = argparse.ArgumentParser(description='Pixal3D-SDForcer demo')
parser.add_argument('--model', type=str, default=os.path.join(ROOT, 'checkpoints', 'SDForcer'),
                    help='model folder (pipeline.json) or Hugging Face repository')
parser.add_argument('--material_gpus', type=str, default=None,
                    help='CUDA_VISIBLE_DEVICES of the material prediction (default: the current GPU)')
parser.add_argument('--supra_tex_root', type=str, default=os.path.join(ROOT, 'third_party', 'SUPRA-Tex'))
parser.add_argument('--material_deps', type=str, default=os.path.join(ROOT, 'third_party', 'material_deps'))
parser.add_argument('--share', action='store_true')
ARGS, _ = parser.parse_known_args()


def default_sampler_params(model: str) -> dict:
    """Sampler defaults of pipeline.json (the defaults of inference.py)."""
    path = os.path.join(model, 'pipeline.json')
    args = json.load(open(path))['args'] if os.path.exists(path) else {}
    fallback = {'sparse_structure_sampler': (12, 7.5, 0.7, 5.0), 'shape_slat_sampler': (20, 7.5, 0.5, 3.0),
                'tex_slat_sampler': (20, 1.0, 0.0, 3.0)}
    out = {}
    for key, (steps, gs, gr_, rt) in fallback.items():
        p = args.get(key, {}).get('params', {})
        out[key] = dict(steps=p.get('steps', steps), guidance_strength=p.get('guidance_strength', gs),
                        guidance_rescale=p.get('guidance_rescale', gr_), rescale_t=p.get('rescale_t', rt))
    return out


SAMPLER_DEFAULTS = default_sampler_params(ARGS.model)

MODES = [
    {"name": "Normal", "icon": "assets/app/normal.png", "render_key": "normal"},
    {"name": "Clay render", "icon": "assets/app/clay.png", "render_key": "clay"},
    {"name": "Base color", "icon": "assets/app/basecolor.png", "render_key": "base_color"},
    {"name": "HDRI forest", "icon": "assets/app/hdri_forest.png", "render_key": "shaded_forest"},
    {"name": "HDRI sunset", "icon": "assets/app/hdri_sunset.png", "render_key": "shaded_sunset"},
    {"name": "HDRI courtyard", "icon": "assets/app/hdri_courtyard.png", "render_key": "shaded_courtyard"},
]
STEPS = 8
DEFAULT_MODE = 3
DEFAULT_STEP = 3


css = """
/* Overwrite Gradio Default Style */
.stepper-wrapper {
    padding: 0;
}

.stepper-container {
    padding: 0;
    align-items: center;
}

.step-button {
    flex-direction: row;
}

.step-connector {
    transform: none;
}

.step-number {
    width: 16px;
    height: 16px;
}

.step-label {
    position: relative;
    bottom: 0;
}

.wrap.center.full {
    inset: 0;
    height: 100%;
}

.wrap.center.full.translucent {
    background: var(--block-background-fill);
}

.meta-text-center {
    display: block !important;
    position: absolute !important;
    top: unset !important;
    bottom: 0 !important;
    right: 0 !important;
    transform: unset !important;
}

/* Previewer */
.previewer-container {
    position: relative;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    width: 100%;
    height: 722px;
    margin: 0 auto;
    padding: 20px;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
}

.previewer-container .tips-icon {
    position: absolute;
    right: 10px;
    top: 10px;
    z-index: 10;
    border-radius: 10px;
    color: #fff;
    background-color: var(--color-accent);
    padding: 3px 6px;
    user-select: none;
}

.previewer-container .tips-text {
    position: absolute;
    right: 10px;
    top: 50px;
    color: #fff;
    background-color: var(--color-accent);
    border-radius: 10px;
    padding: 6px;
    text-align: left;
    max-width: 300px;
    z-index: 10;
    transition: all 0.3s;
    opacity: 0%;
    user-select: none;
}

.previewer-container .tips-text p {
    font-size: 14px;
    line-height: 1.2;
}

.tips-icon:hover + .tips-text { 
    display: block;
    opacity: 100%;
}

/* Row 1: Display Modes */
.previewer-container .mode-row {
    width: 100%;
    display: flex;
    gap: 8px;
    justify-content: center;
    margin-bottom: 20px;
    flex-wrap: wrap;
}
.previewer-container .mode-btn {
    width: 24px;
    height: 24px;
    border-radius: 50%;
    cursor: pointer;
    opacity: 0.5;
    transition: all 0.2s;
    border: 2px solid #ddd;
    object-fit: cover;
}
.previewer-container .mode-btn:hover { opacity: 0.9; transform: scale(1.1); }
.previewer-container .mode-btn.active {
    opacity: 1;
    border-color: var(--color-accent);
    transform: scale(1.1);
}

/* Row 2: Display Image */
.previewer-container .display-row {
    margin-bottom: 20px;
    min-height: 400px;
    width: 100%;
    flex-grow: 1;
    display: flex;
    justify-content: center;
    align-items: center;
}
.previewer-container .previewer-main-image {
    max-width: 100%;
    max-height: 100%;
    flex-grow: 1;
    object-fit: contain;
    display: none;
}
.previewer-container .previewer-main-image.visible {
    display: block;
}

/* Row 3: Custom HTML Slider */
.previewer-container .slider-row {
    width: 100%;
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 10px;
    padding: 0 10px;
}

.previewer-container input[type=range] {
    -webkit-appearance: none;
    width: 100%;
    max-width: 400px;
    background: transparent;
}
.previewer-container input[type=range]::-webkit-slider-runnable-track {
    width: 100%;
    height: 8px;
    cursor: pointer;
    background: #ddd;
    border-radius: 5px;
}
.previewer-container input[type=range]::-webkit-slider-thumb {
    height: 20px;
    width: 20px;
    border-radius: 50%;
    background: var(--color-accent);
    cursor: pointer;
    -webkit-appearance: none;
    margin-top: -6px;
    box-shadow: 0 2px 5px rgba(0,0,0,0.2);
    transition: transform 0.1s;
}
.previewer-container input[type=range]::-webkit-slider-thumb:hover {
    transform: scale(1.2);
}

/* Overwrite Previewer Block Style */
.gradio-container .padded:has(.previewer-container) {
    padding: 0 !important;
}

.gradio-container:has(.previewer-container) [data-testid="block-label"] {
    position: absolute;
    top: 0;
    left: 0;
}
"""


head = """
<script>
    function refreshView(mode, step) {
        // 1. Find current mode and step
        const allImgs = document.querySelectorAll('.previewer-main-image');
        for (let i = 0; i < allImgs.length; i++) {
            const img = allImgs[i];
            if (img.classList.contains('visible')) {
                const id = img.id;
                const [_, m, s] = id.split('-');
                if (mode === -1) mode = parseInt(m.slice(1));
                if (step === -1) step = parseInt(s.slice(1));
                break;
            }
        }
        
        // 2. Hide ALL images
        // We select all elements with class 'previewer-main-image'
        allImgs.forEach(img => img.classList.remove('visible'));

        // 3. Construct the specific ID for the current state
        // Format: view-m{mode}-s{step}
        const targetId = 'view-m' + mode + '-s' + step;
        const targetImg = document.getElementById(targetId);

        // 4. Show ONLY the target
        if (targetImg) {
            targetImg.classList.add('visible');
        }

        // 5. Update Button Highlights
        const allBtns = document.querySelectorAll('.mode-btn');
        allBtns.forEach((btn, idx) => {
            if (idx === mode) btn.classList.add('active');
            else btn.classList.remove('active');
        });
    }
    
    // --- Action: Switch Mode ---
    function selectMode(mode) {
        refreshView(mode, -1);
    }
    
    // --- Action: Slider Change ---
    function onSliderChange(val) {
        refreshView(-1, parseInt(val));
    }
</script>
"""


empty_html = f"""
<div class="previewer-container">
    <svg style=" opacity: .5; height: var(--size-5); color: var(--body-text-color);"
    xmlns="http://www.w3.org/2000/svg" width="100%" height="100%" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" class="feather feather-image"><rect x="3" y="3" width="18" height="18" rx="2" ry="2"></rect><circle cx="8.5" cy="8.5" r="1.5"></circle><polyline points="21 15 16 10 5 21"></polyline></svg>
</div>
"""


def image_to_base64(image):
    buffered = io.BytesIO()
    image = image.convert("RGB")
    image.save(buffered, format="jpeg", quality=85)
    img_str = base64.b64encode(buffered.getvalue()).decode()
    return f"data:image/jpeg;base64,{img_str}"


def start_session(req: gr.Request):
    os.makedirs(os.path.join(TMP_DIR, str(req.session_hash)), exist_ok=True)


def end_session(req: gr.Request):
    shutil.rmtree(os.path.join(TMP_DIR, str(req.session_hash)), ignore_errors=True)
    SESSION_MESH.pop(str(req.session_hash), None)


def get_seed(randomize_seed: bool, seed: int) -> int:
    return np.random.randint(0, MAX_SEED) if randomize_seed else seed


def preview_html(mesh) -> str:
    """Previewer HTML: render modes x views of the generated asset."""
    preview = copy.copy(mesh)           # simplify() replaces the tensors, the exported mesh stays untouched
    preview.simplify(16777216)          # nvdiffrast limit
    images = render_utils.render_snapshot(preview, resolution=1024, r=2, fov=36, nviews=STEPS, envmap=envmap)
    del preview
    images_html = ""
    for m_idx, mode in enumerate(MODES):
        for s_idx in range(STEPS):
            vis_class = "visible" if (m_idx == DEFAULT_MODE and s_idx == DEFAULT_STEP) else ""
            img_base64 = image_to_base64(Image.fromarray(images[mode['render_key']][s_idx]))
            images_html += f'<img id="view-m{m_idx}-s{s_idx}" class="previewer-main-image {vis_class}" src="{img_base64}" loading="eager">'
    btns_html = ""
    for idx, mode in enumerate(MODES):
        active_class = "active" if idx == DEFAULT_MODE else ""
        btns_html += f'<img src="{mode["icon_base64"]}" class="mode-btn {active_class}" onclick="selectMode({idx})" title="{mode["name"]}">'
    return f"""
    <div class="previewer-container">
        <div class="tips-wrapper">
            <div class="tips-icon">💡Tips</div>
            <div class="tips-text">
                <p>● <b>Render Mode</b> - Click on the circular buttons to switch between different render modes.</p>
                <p>● <b>View Angle</b> - Drag the slider to change the view angle.</p>
            </div>
        </div>
        <div class="display-row">{images_html}</div>
        <div class="mode-row" id="btn-group">{btns_html}</div>
        <div class="slider-row">
            <input type="range" id="custom-slider" min="0" max="{STEPS - 1}" value="{DEFAULT_STEP}" step="1" oninput="onSliderChange(this.value)">
        </div>
    </div>
    """


def image_to_3d(
    image: Image.Image, seed: int, resolution: str, fov_deg: float,
    use_observation: bool, tiles: int, head_view: bool, injection: bool,
    ss_guidance_strength: float, ss_guidance_rescale: float, ss_sampling_steps: int, ss_rescale_t: float,
    shape_slat_guidance_strength: float, shape_slat_guidance_rescale: float, shape_slat_sampling_steps: int, shape_slat_rescale_t: float,
    tex_slat_guidance_strength: float, tex_slat_guidance_rescale: float, tex_slat_sampling_steps: int, tex_slat_rescale_t: float,
    req: gr.Request,
    progress=gr.Progress(track_tqdm=True),
):
    if image is None:
        raise gr.Error('Upload an image first.')
    # --- preprocessing and camera ---
    source, _ = normalize_input_alpha(image)
    rgb, rgba, crop = pipeline.preprocess_image_rgba(source)
    if fov_deg and fov_deg > 0:
        camera = camera_from_fov(math.radians(fov_deg))
    else:
        camera = camera_estimator(rgb)
    camera_info = (f"camera_angle_x = {math.degrees(camera['camera_angle_x']):.2f}° "
                   f"({'given' if fov_deg and fov_deg > 0 else 'MoGe-2'}), distance = {camera['distance']:.3f}")
    print(f'[Camera] {camera_info}')

    # --- material of the input view (texture observations) ---
    material, material_images = None, []
    if use_observation and pipeline.uses_observation:
        material = predict_material(
            material_predictor, rgba, source=source, crop=crop, rembg_model=pipeline.remove_background,
            tiles=int(tiles), tile_dda=True, head_box='auto' if head_view else None,
            face_detector=pipeline.face_detector_path,
            gpus=ARGS.material_gpus.split(',') if ARGS.material_gpus else None)
        material_images = [(Image.fromarray(material['albedo']), 'base color'), (Image.fromarray(material['mra']), 'metallic / roughness / AO')]

    # --- generation ---
    def sampler(steps, gs, gr_, rt):
        return {"steps": int(steps), "guidance_strength": gs, "guidance_rescale": gr_, "rescale_t": rt}
    meshes, (_, _, res) = pipeline.run(
        rgb, camera, seed=seed, preprocess_image=False, pipeline_type=f'{resolution}_cascade',
        sparse_structure_sampler_params=sampler(ss_sampling_steps, ss_guidance_strength, ss_guidance_rescale, ss_rescale_t),
        shape_slat_sampler_params=sampler(shape_slat_sampling_steps, shape_slat_guidance_strength, shape_slat_guidance_rescale, shape_slat_rescale_t),
        tex_slat_sampler_params=sampler(tex_slat_sampling_steps, tex_slat_guidance_strength, tex_slat_guidance_rescale, tex_slat_rescale_t),
        material=material, injection={'rho_lo': 0.1, 'rho_hi': 0.3, 't_stop': 0.0} if injection else None,
        far_component=FAR_COMPONENT, return_latent=True,
    )
    mesh = meshes[0]
    SESSION_MESH[str(req.session_hash)] = (mesh, res)
    html = preview_html(mesh)
    torch.cuda.empty_cache()
    return html, camera_info, material_images


def extract_glb(decimation_target: int, texture_size: int, remesh_project: float, req: gr.Request,
                progress=gr.Progress(track_tqdm=True)):
    entry = SESSION_MESH.get(str(req.session_hash))
    if entry is None:
        raise gr.Error('Generate an asset first.')
    mesh, res = entry
    glb = to_glb(mesh, pipeline.pbr_attr_layout, res, decimation_target=int(decimation_target),
                 texture_size=int(texture_size), remesh=True, remesh_project=remesh_project, far_component=FAR_COMPONENT)
    glb.apply_transform(GLB_AXES)
    now = datetime.now()
    user_dir = os.path.join(TMP_DIR, str(req.session_hash))
    os.makedirs(user_dir, exist_ok=True)
    glb_path = os.path.join(user_dir, f'sample_{now.strftime("%Y-%m-%dT%H%M%S")}.{now.microsecond // 1000:03d}.glb')
    export_glb(glb, glb_path, 'webp')
    torch.cuda.empty_cache()
    return glb_path, glb_path


SESSION_MESH = {}

with gr.Blocks(delete_cache=(600, 600)) as demo:
    gr.Markdown("""
    ## Image to 3D Asset with Pixal3D-SDForcer
    * Upload an image (an alpha-masked foreground object, or an image whose background is removed automatically) and click Generate.
    * The camera is estimated with MoGe-2 unless a field of view is given; the material of the input view is predicted and used as texture observations.
    * Click Extract GLB to export the asset with the full post-processing (remeshing, cleanup, simplification, UV unwrapping, texture baking).
    """)
    with gr.Row():
        with gr.Column(scale=1, min_width=360):
            image_prompt = gr.Image(label="Image Prompt", format="png", image_mode="RGBA", type="pil", height=400)
            resolution = gr.Radio(["1024", "1536"], label="Resolution (cascade)", value="1536")
            seed = gr.Slider(0, MAX_SEED, label="Seed", value=2026, step=1)
            randomize_seed = gr.Checkbox(label="Randomize Seed", value=False)
            fov_deg = gr.Number(label="Horizontal FOV in degrees (0: MoGe-2)", value=0, minimum=0, maximum=170)
            generate_btn = gr.Button("Generate", variant="primary")
            with gr.Accordion(label="Texture Observations", open=False):
                use_observation = gr.Checkbox(label="Use the material of the input view", value=True)
                tiles = gr.Slider(0, 4, label="Full-body tiles", value=3, step=1)
                head_view = gr.Checkbox(label="Head view (face detection)", value=True)
                injection = gr.Checkbox(label="Inject observed tokens during sampling", value=True)
            with gr.Accordion(label="Export Settings", open=False):
                decimation_target = gr.Slider(100000, 2000000, label="Decimation Target", value=1000000, step=10000)
                texture_size = gr.Slider(1024, 4096, label="Texture Size", value=4096, step=1024)
                remesh_project = gr.Slider(0.0, 1.0, label="Remesh Projection", value=0.85, step=0.05)
            with gr.Accordion(label="Sampler Settings", open=False):
                d = SAMPLER_DEFAULTS
                gr.Markdown("Stage 1: Sparse Structure")
                with gr.Row():
                    ss_guidance_strength = gr.Slider(1.0, 10.0, label="Guidance Strength", value=d['sparse_structure_sampler']['guidance_strength'], step=0.1)
                    ss_guidance_rescale = gr.Slider(0.0, 1.0, label="Guidance Rescale", value=d['sparse_structure_sampler']['guidance_rescale'], step=0.01)
                    ss_sampling_steps = gr.Slider(1, 50, label="Sampling Steps", value=d['sparse_structure_sampler']['steps'], step=1)
                    ss_rescale_t = gr.Slider(1.0, 6.0, label="Rescale T", value=d['sparse_structure_sampler']['rescale_t'], step=0.1)
                gr.Markdown("Stage 2: Shape")
                with gr.Row():
                    shape_slat_guidance_strength = gr.Slider(1.0, 10.0, label="Guidance Strength", value=d['shape_slat_sampler']['guidance_strength'], step=0.1)
                    shape_slat_guidance_rescale = gr.Slider(0.0, 1.0, label="Guidance Rescale", value=d['shape_slat_sampler']['guidance_rescale'], step=0.01)
                    shape_slat_sampling_steps = gr.Slider(1, 50, label="Sampling Steps", value=d['shape_slat_sampler']['steps'], step=1)
                    shape_slat_rescale_t = gr.Slider(1.0, 6.0, label="Rescale T", value=d['shape_slat_sampler']['rescale_t'], step=0.1)
                gr.Markdown("Stage 3: Texture")
                with gr.Row():
                    tex_slat_guidance_strength = gr.Slider(1.0, 10.0, label="Guidance Strength", value=d['tex_slat_sampler']['guidance_strength'], step=0.1)
                    tex_slat_guidance_rescale = gr.Slider(0.0, 1.0, label="Guidance Rescale", value=d['tex_slat_sampler']['guidance_rescale'], step=0.01)
                    tex_slat_sampling_steps = gr.Slider(1, 50, label="Sampling Steps", value=d['tex_slat_sampler']['steps'], step=1)
                    tex_slat_rescale_t = gr.Slider(1.0, 6.0, label="Rescale T", value=d['tex_slat_sampler']['rescale_t'], step=0.1)

        with gr.Column(scale=10):
            with gr.Walkthrough(selected=0) as walkthrough:
                with gr.Step("Preview", id=0):
                    preview_output = gr.HTML(empty_html, label="3D Asset Preview", show_label=True, container=True)
                    camera_output = gr.Textbox(label="Camera", interactive=False)
                    material_output = gr.Gallery(label="Material of the input view", columns=2, height=260)
                    extract_btn = gr.Button("Extract GLB")
                with gr.Step("Extract", id=1):
                    glb_output = gr.Model3D(label="Extracted GLB", height=724, show_label=True, display_mode="solid", clear_color=(0.25, 0.25, 0.25, 1.0))
                    download_btn = gr.DownloadButton(label="Download GLB")

        with gr.Column(scale=1, min_width=172):
            gr.Examples(
                examples=[os.path.join(ROOT, 'assets', 'example_image', f) for f in sorted(os.listdir(os.path.join(ROOT, 'assets', 'example_image')))],
                inputs=[image_prompt],
                examples_per_page=18,
            )

    demo.load(start_session)
    demo.unload(end_session)

    generate_btn.click(
        get_seed, inputs=[randomize_seed, seed], outputs=[seed],
    ).then(
        lambda: gr.Walkthrough(selected=0), outputs=walkthrough
    ).then(
        image_to_3d,
        inputs=[
            image_prompt, seed, resolution, fov_deg, use_observation, tiles, head_view, injection,
            ss_guidance_strength, ss_guidance_rescale, ss_sampling_steps, ss_rescale_t,
            shape_slat_guidance_strength, shape_slat_guidance_rescale, shape_slat_sampling_steps, shape_slat_rescale_t,
            tex_slat_guidance_strength, tex_slat_guidance_rescale, tex_slat_sampling_steps, tex_slat_rescale_t,
        ],
        outputs=[preview_output, camera_output, material_output],
    )
    extract_btn.click(
        lambda: gr.Walkthrough(selected=1), outputs=walkthrough
    ).then(
        extract_glb, inputs=[decimation_target, texture_size, remesh_project], outputs=[glb_output, download_btn],
    )


if __name__ == "__main__":
    os.makedirs(TMP_DIR, exist_ok=True)
    for mode in MODES:
        mode['icon_base64'] = image_to_base64(Image.open(os.path.join(ROOT, mode['icon'])))

    pipeline = Pixal3DSDForcerImageTo3DPipeline.from_pretrained(ARGS.model)
    pipeline.cuda()
    camera_estimator = MoGeCameraEstimator(pipeline.camera_model_path, ARGS.supra_tex_root)
    material_predictor = MaterialPredictor(
        pipeline.material_model_paths['base_model'], pipeline.material_model_paths['adapter'], ARGS.supra_tex_root,
        ARGS.material_deps if os.path.isdir(ARGS.material_deps) else None)
    envmap = {
        name: EnvMap(torch.tensor(
            cv2.cvtColor(cv2.imread(os.path.join(ROOT, 'assets', 'hdri', f'{name}.exr'), cv2.IMREAD_UNCHANGED), cv2.COLOR_BGR2RGB),
            dtype=torch.float32, device='cuda'))
        for name in ('forest', 'sunset', 'courtyard')
    }
    demo.launch(css=css, head=head, share=ARGS.share)
