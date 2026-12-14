<div align="center">

# ✨ SDForcer ✨

<h3>SDForcer: Cell-Local Surface-Distance Forcing for O-Voxel Shape Autoencoding</h3>

</div>

<div align="center">
  <a href="https://Voxoul.github.io/projects/sdforcer/"><img src="https://img.shields.io/badge/%F0%9F%8C%90%20Page-2ea44f.svg" height="22px"></a>
  <a href="#demo"><img src="https://img.shields.io/badge/%F0%9F%8E%AE%20Demo-276cb4.svg" height="22px"></a>
  <a href="#comfyui"><img src="https://img.shields.io/badge/%F0%9F%A7%B8%20ComfyUI-7c3aed.svg" height="22px"></a>
  <a href="https://huggingface.co/Voxoul/SDForcer"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Models-d96902.svg" height="22px"></a>
  <a href="https://arxiv.org/abs/2612.12775"><img src="https://img.shields.io/badge/arXiv-2612.12775-b5212f.svg?logo=arxiv" height="22px"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" height="22px"></a>
</div>

<div align="center">
    <img src="assets/gallery.png" alt="Gallery of SDForcer shapes"/>
</div>

---

## 🌸 News

- [x] **Dec 2026**: Model weights released on [Hugging Face](https://huggingface.co/Voxoul/SDForcer). 🤗
- [x] **Dec 2026**: SDForcer shape VAE released: data preparation, training, encoding and reconstruction. 🧠
- [x] **Dec 2026**: Pixal3D-SDForcer image-to-3D inference code and Gradio demo released. 🎨
- [x] **Dec 2026**: ComfyUI workflow released: full image-to-3D generation (shape + texture). 🧸
- [x] **Dec 2026**: arXiv paper released ([2612.12775](https://arxiv.org/abs/2612.12775)). 📄

## 🧩 Overview

SDForcer is an O-Voxel shape VAE with a local signed-distance field, built on [TRELLIS.2](https://github.com/microsoft/TRELLIS.2). It keeps the TRELLIS.2 sparse VAE (16× spatial downsampling, 32-channel latent) and the field-free O-Voxel mesh extraction, and adds a per-voxel implicit SDF field to the decoder that is supervised with distance information during training.

This repository contains the shape VAE (data preparation, training, encoding, reconstruction), the Pixal3D-SDForcer image-to-3D pipeline (inference script, Gradio demo and ComfyUI nodes), and the TRELLIS.2 inference pipelines, with the shape VAE replaced by SDForcer.

Models: [Voxoul/SDForcer](https://huggingface.co/Voxoul/SDForcer) on Hugging Face (shape VAE and image-to-3D models; the third-party models are downloaded separately, see [Third-party models](#third-party-models)).

<div align="center">
  <video src="https://github.com/user-attachments/assets/58348ee7-40de-4fcd-9db1-7c51f95c1fca" width="100%" controls autoplay loop muted playsinline></video>
</div>

## 🧠 Model

**Encoder** (`SDForcerShapeEncoder`). Per active voxel, the input is the dual vertex (3), the intersection flags of the three owned edges (3) and the unsigned distance at the 8 voxel corners (8). The network is the TRELLIS.2 sparse encoder.

**Decoder** (`SDForcerShapeDecoder`). The TRELLIS.2 sparse decoder trunk is followed by:
- a local SDF field (`LocalSdfField`): each voxel feature is expanded into 8 corner features; a point inside the voxel is encoded by trilinear interpolation of the corner features plus a Fourier encoding of its position, and a shared MLP and a linear layer give its signed distance;
- an O-Voxel head: the field features at the 8 corners, plus a 3×3×3 sparse-conv context of the trunk features, predict the dual vertex and the quad split weight;
- an intersection head on the trunk features.

The mesh is extracted from the predicted dual vertices, intersection flags and split weights with `o_voxel.convert.flexible_dual_grid_to_mesh`, as in TRELLIS.2. The field is only used for supervision.

<details>
<summary><strong>Training losses</strong> (<code>SDForcerShapeVaeTrainer</code>, weights from <code>configs/scvae/sdforcer_shape_vae_f16c32_512.json</code>)</summary>

| Term | Weight | Description |
|---|---|---|
| intersection | 0.1 | BCE on the edge-intersection flags |
| vertex | 0.01 | MSE on the dual vertices |
| subdivision | 0.2 | BCE on the subdivision logits of each level (focal loss for levels with < 20% positives) |
| udf | 0.1 | L1 between \|predicted corner SDF\| and the ground-truth unsigned distance |
| edge sdf | 0.02 | L1 driving the field to zero at the ground-truth surface crossings on the owned edges |
| vertex band | 0.001 | field value at the predicted dual vertex vs. at the ground-truth dual vertex (gradient to the vertex) |
| gt vertex band | 0.001 | field value near zero at the ground-truth dual vertex (gradient to the field) |
| rendering | 1 / 10 / 1 | mask L1 / depth L1 / normal L1 + 0.2 SSIM + 0.2 LPIPS |
| KL | 1e-6 | latent KL |

</details>

## 🛠️ Installation

The environment is the same as TRELLIS.2 (NVIDIA GPU with ≥ 24GB memory, CUDA Toolkit 12.4 recommended).

### Prerequisites
- **System**: The code is currently tested only on **Linux**.
- **Hardware**: An NVIDIA GPU with at least 24GB of memory is necessary. The code has been verified on NVIDIA A100 and H100 GPUs.
- **Software**:
  - The [CUDA Toolkit](https://developer.nvidia.com/cuda-toolkit-archive) is needed to compile certain packages. Recommended version is 12.4.
  - [Conda](https://docs.anaconda.com/miniconda/install/#quick-command-line-install) is recommended for managing dependencies.
  - Python 3.10 is recommended (3.9+ required; `setup.sh --new-env` creates a Python 3.10 environment).

### Installation Steps

**1. Clone the repo:**
```sh
git clone --recursive https://github.com/Voxoul/SDForcer.git
cd SDForcer
```

**2. Base environment** (Shape VAE: data preparation, training, shape reconstruction):
```sh
. ./setup.sh --new-env --basic --flash-attn --nvdiffrast --nvdiffrec --cumesh --o-voxel --flexgemm
```

**3. Image-to-3D dependencies** (optional; required for `inference.py`, `app.py` and ComfyUI):
```sh
. ./setup.sh --image-to-3d --material
```
These flags can also be appended directly to the base setup command in step 2, or run later from a new shell.

### Setup Options

Options for `setup.sh` (run `. ./setup.sh --help` for usage):

- `--new-env`: Creates a conda environment named `sdforcer` (`python=3.10`) and installs `torch==2.6.0` and `torchvision==0.21.0` (`cu124` on CUDA GPUs, `rocm6.2.4` on ROCm GPUs). Without `--new-env`, `setup.sh` activates the existing `sdforcer` environment before installing (and exits if it does not exist).
- `--basic`: Installs core Python dependencies (`imageio`, `imageio-ffmpeg`, `tqdm`, `easydict`, `opencv-python-headless`, `ninja`, `trimesh`, `transformers==4.57.3`, `gradio==6.0.1`, `tensorboard`, `pandas`, `lpips`, `zstandard`, pinned `utils3d`, `libjpeg-dev` + `pillow-simd`, `kornia`, `timm`). `transformers` is pinned to `4.57.3` because the DINOv3 image conditioning iterates `model.layer` (the transformers 4.x layout; 5.x moved layers to `model.model.layer`).
- `--flash-attn`: Installs `psutil` and builds/installs `flash-attn==2.7.3` (`--no-build-isolation`; on ROCm, builds from `ROCm/flash-attention` tag `v2.7.3-cktile`).
- `--nvdiffrast`: Clones and builds [nvdiffrast](https://github.com/NVlabs/nvdiffrast) (`v0.4.0`, CUDA only) for differentiable rasterization and texture baking.
- `--nvdiffrec`: Clones and builds [nvdiffrec](https://github.com/JeffreyXiang/nvdiffrec) (`renderutils` branch, CUDA only) for differentiable rendering utilities.
- `--cumesh`: Builds and installs [CuMesh](https://github.com/JeffreyXiang/CuMesh) at pinned commit `12289e1`, whose `cubvh` closest-point query uses a 64-entry traversal stack. Builds with the older 32-entry stack work but print `WARNING TOO BIG (stack overflow)` and make remeshing and texture baking of large meshes several times slower; reinstall with `--cumesh` if you see this warning.
- `--o-voxel`: Builds and installs the bundled modified `o-voxel` package from this repository (`o-voxel/`): `o_voxel.convert.mesh_to_flexible_dual_grid(..., return_edge_t=True)` also returns the surface-crossing position and number of crossings on each owned edge, which data preparation needs.
- `--flexgemm`: Clones and builds [FlexGEMM](https://github.com/JeffreyXiang/FlexGEMM) from source for sparse 3D convolution / GEMM kernels.
- `--image-to-3d`: Installs Pixal3D-SDForcer pipeline dependencies (`numba` for DDA visibility, `scipy`, `onnxruntime` for face detection, `cmake`), builds `natten==0.21.0` (`--no-build-isolation`, with `NATTEN_CUDA_ARCH` detected from the current GPU) for NAF feature upsampling, and initializes the `third_party/SUPRA-Tex` submodule (whose runtime runs MoGe-2 and the material model in subprocesses).
- `--material`: Installs the material model runtime packages (`accelerate==1.13.0`, `diffusers==0.37.1`, `modelscope==1.34.0`, `peft==0.19.1`, `requests` with its HTTP dependencies, `ftfy==6.3.1`, `wcwidth`) into `third_party/material_deps` with `--no-deps` so pip does not pull another `torch` / `transformers` into it. The material model subprocess prepends this folder to `PYTHONPATH` and shares `torch` and `transformers` from the main environment.

**Notes**
- `--flash-attn`, `--nvdiffrast`, `--nvdiffrec`, `--cumesh`, `--o-voxel`, `--flexgemm` and `natten` (`--image-to-3d`) compile CUDA extensions from source. Set `MAX_JOBS` (e.g. `export MAX_JOBS=32`) to parallelize the builds, and `TORCH_CUDA_ARCH_LIST` (e.g. `9.0` for H100 / H800) to skip the architectures the build guesses from the GPU.
- `setup.sh` installs the environment only; models are downloaded separately (see [Models](#-models)).

## 🤗 Pretrained Weights

Model weights are loaded from a single folder (default `checkpoints/SDForcer`):
- **Shape reconstruction** (`example_recon.py`): only requires `Voxoul/SDForcer` (`ckpts/shape_enc_sdforcer_f16c32_fp16` and `ckpts/shape_dec_sdforcer_f16c32_fp16`); third-party models are not needed.
- **Image-to-3D** (`inference.py`, `app.py`, ComfyUI): requires `Voxoul/SDForcer` and the [Third-party models](#third-party-models) below (`Qwen-Image-2.1` and `supra-tex/material` can be skipped when running with `--no_observation`).
- **Shape VAE training** (`train.py`): initializes from the official TRELLIS.2-4B shape VAE (see [Training](#-training)).

### Download

**1. SDForcer checkpoints** (required for both shape reconstruction and Image-to-3D):

```sh
hf download Voxoul/SDForcer --local-dir checkpoints/SDForcer
```

**2. Third-party models** (required for Image-to-3D; see [Third-party models](#third-party-models) for sources and licenses):

```sh
hf download facebook/dinov3-vitl16-pretrain-lvd1689m --local-dir checkpoints/SDForcer/third_party/dinov3-vitl16-pretrain-lvd1689m
git clone https://github.com/valeoai/NAF checkpoints/SDForcer/third_party/NAF/valeoai_NAF_main
wget -P checkpoints/SDForcer/third_party/NAF/checkpoints https://github.com/valeoai/NAF/releases/download/model/naf_release.pth
hf download briaai/RMBG-2.0 --local-dir checkpoints/SDForcer/third_party/RMBG-2.0
hf download Ruicheng/moge-2-vitl model.pt --local-dir checkpoints/SDForcer/third_party/moge-2-vitl
hf download Qwen/Qwen-Image-2.1 --local-dir checkpoints/SDForcer/third_party/Qwen-Image-2.1
hf download supra3d/supra-tex --include "material/*" --local-dir checkpoints/SDForcer/third_party/supra-tex
hf download deepghs/anime_face_detection face_detect_v1.4_s/model.onnx --local-dir checkpoints/SDForcer/third_party/anime_face_detection
```

The gated models need their license accepted on Hugging Face and `hf auth login`. RMBG-2.0 (non-commercial), Qwen-Image-2.1 and the SUPRA-Tex material adapter (research only) restrict commercial use; the material model is only needed for texture observations (`--no_observation` runs without it).

**Directory structure:**

```
SDForcer/
├── pipeline.json                       # models, samplers, latent normalization, image conditioning, auxiliary models
├── ckpts/                              # <name>.json (class and arguments) + <name>.safetensors
│   ├── shape_enc_sdforcer_f16c32_fp16                                # SDForcer shape encoder
│   ├── shape_dec_sdforcer_f16c32_fp16                                # SDForcer shape decoder
│   ├── ss_flow_img_dit_1_3B_64_bf16                                  # sparse structure flow (Pixal3D)
│   ├── ss_dec_conv3d_16l8_fp16                                       # sparse structure decoder (Pixal3D)
│   ├── slat_flow_img2shape_pixal3d_sdforcer_dit_1_3B_512_bf16        # shape flow, 512
│   ├── slat_flow_img2shape_pixal3d_sdforcer_dit_1_3B_1024_bf16       # shape flow, 1024 / 1536
│   ├── slat_flow_imgshape2tex_pixal3d_sdforcer_dit_1_3B_1024_bf16    # texture flow with observations
│   ├── tex_enc_next_dc_f16c32_fp16                                   # texture encoder (TRELLIS.2)
│   └── tex_dec_next_dc_f16c32_fp16                                   # texture decoder (Pixal3D)
├── third_party/
│   ├── dinov3-vitl16-pretrain-lvd1689m/   # image conditioning
│   ├── NAF/                               # feature upsampling (repository + checkpoints/naf_release.pth)
│   ├── RMBG-2.0/                          # background removal
│   ├── moge-2-vitl/model.pt               # field of view
│   ├── Qwen-Image-2.1/                    # material model (base)
│   ├── supra-tex/material/                # material model (adapter)
│   └── anime_face_detection/face_detect_v1.4_s/model.onnx   # head view (face detection)
└── licenses/
```

### Third-party models

<details>
<summary>Click to view third-party model sources & licenses (8 models)</summary>

| Folder in `third_party/` | Use | Download | License |
|---|---|---|---|
| `dinov3-vitl16-pretrain-lvd1689m/` | image conditioning | [facebook/dinov3-vitl16-pretrain-lvd1689m](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m) (gated) | [DINOv3 License](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m/blob/main/LICENSE.md) |
| `NAF/valeoai_NAF_main/` | feature upsampling (code) | [valeoai/NAF](https://github.com/valeoai/NAF) | Apache-2.0 |
| `NAF/checkpoints/naf_release.pth` | feature upsampling (weights) | [naf_release.pth](https://github.com/valeoai/NAF/releases/download/model/naf_release.pth) | Apache-2.0 |
| `RMBG-2.0/` | background removal | [briaai/RMBG-2.0](https://huggingface.co/briaai/RMBG-2.0) (gated) | CC BY-NC 4.0 (non-commercial) |
| `moge-2-vitl/model.pt` | field of view | [Ruicheng/moge-2-vitl](https://huggingface.co/Ruicheng/moge-2-vitl) | MIT |
| `Qwen-Image-2.1/` | material model (base) | [Qwen/Qwen-Image-2.1](https://huggingface.co/Qwen/Qwen-Image-2.1) | Qwen Research License (research only) |
| `supra-tex/material/` | material model (adapter) | [supra3d/supra-tex](https://huggingface.co/supra3d/supra-tex/tree/main/material) | Qwen Research License (research only) |
| `anime_face_detection/face_detect_v1.4_s/model.onnx` | face detection (head view; anime and realistic faces) | [deepghs/anime_face_detection](https://huggingface.co/deepghs/anime_face_detection/tree/main/face_detect_v1.4_s) | MIT |

> A personal note on the face detector: its author, [narugo1992](https://github.com/narugo1992) of [DeepGHS](https://huggingface.co/deepghs), is someone we have followed ever since we started working on anime models. Long-time silent followers, here is our public thumbs-up. 👍

</details>

## 📦 Data Preparation

See [data_toolkit/README.md](data_toolkit/README.md). For each subset, the steps are: metadata → download → mesh dump and asset statistics → dual grids at 512 (`dual_grid.py`) → corner SDFs at 512 (`dual_sdf.py`), updating the metadata after each step.

## 🔥 Training

> **Note:** the code in this repository is a reorganized version of our research code and may still have minor issues. Feel free to open an issue.

**1. Build the initialization checkpoint** from the official TRELLIS.2-4B shape VAE (downloaded from Hugging Face, or pass local `.safetensors` files with `--source_encoder` / `--source_decoder`):
```sh
python scripts/build_init_checkpoint.py \
    --config configs/scvae/sdforcer_shape_vae_f16c32_512.json \
    --output_dir results/pretrained/sdforcer_shape_vae_init
```
Trunk weights and the intersection head are copied from TRELLIS.2; the corner-UDF input columns, the SDF field and the O-Voxel head are randomly initialized.

**2. Train:**
```sh
python train.py \
  --config configs/scvae/sdforcer_shape_vae_f16c32_512.json \
  --output_dir results/sdforcer_shape_vae_f16c32_512 \
  --data_dir "{\"ObjaverseXL_sketchfab\": {\"base\": \"datasets/ObjaverseXL_sketchfab\", \"mesh_dump\": \"datasets/ObjaverseXL_sketchfab/mesh_dumps\", \"dual_grid\": \"datasets/ObjaverseXL_sketchfab/dual_grid_512\", \"dual_sdf\": \"datasets/ObjaverseXL_sketchfab/dual_sdf_512\", \"asset_stats\": \"datasets/ObjaverseXL_sketchfab/asset_stats\"}}"
```
`--data_dir` accepts several subsets; each needs the keys `base`, `mesh_dump`, `dual_grid`, `dual_sdf` and `asset_stats`. Multi-node training uses `--num_nodes`, `--node_rank`, `--num_gpus`, `--master_addr` and `--master_port`. Run `python train.py --help` for all options.

**3. Encode shape latents** (inputs of the flow models):
```sh
python data_toolkit/encode_shape_latent.py --root datasets/ObjaverseXL_sketchfab \
    --model_root results --enc_model sdforcer_shape_vae_f16c32_512 --ckpt <CKPT>
```
`<CKPT>` is the checkpoint name in `results/sdforcer_shape_vae_f16c32_512/ckpts`, without the `encoder_` prefix and the `.pt` suffix (e.g. `ema0.9999_step<STEP>`).

Decoder checkpoints saved with the legacy module layout can be converted to the current layout:
```sh
python scripts/convert_legacy_checkpoint.py --src <legacy_decoder>.pt --dst decoder.pt
```
Encoder checkpoints need no conversion.

## 🔁 Shape Reconstruction

`example_recon.py` encodes a mesh with the SDForcer VAE and decodes it back (O-Voxel dual grid and corner distances computed on the fly, mesh extraction with intersection parity repair and small-loop filling), then applies the geometry post-processing of the image-to-3D export: narrow-band remeshing, Taubin smoothing, removal of small floating components and simplification.

```sh
python example_recon.py --input mesh.glb --output recon.glb --resolution 1024 --raw
```

`--raw` also saves the mesh before post-processing; `--no-remesh`, `--remesh_project`, `--smooth_iters` and `--decimation_target` control the post-processing. The model folder (`--model`, default `checkpoints/SDForcer`, see [Models](#-models)) must contain `ckpts/shape_enc_sdforcer_f16c32_fp16` and `ckpts/shape_dec_sdforcer_f16c32_fp16`.

> **Note:** the default output of `example_recon.py` includes post-processing (remeshing, smoothing, component removal, simplification), which changes the geometry. For evaluating the VAE, discard all post-processing: use the `<output>_raw` mesh saved with `--raw`, which is the extracted mesh of the decoder without any post-processing.

## 🎨 Image-to-3D: Pixal3D-SDForcer

The image-to-3D pipeline (`Pixal3DSDForcerImageTo3DPipeline`) is the [Pixal3D](https://github.com/TencentARC/Pixal3D) cascade (sparse structure → shape 512 → shape 1024 / 1536 → texture, with view-aligned projection conditioning) trained on SDForcer shape latents, with:
- multi-layer DINOv3 projection features for the shape and texture stages and cascade visibility channels for the shape 512 stage;
- texture observations: albedo / metallic / roughness of the input view are predicted with the [SUPRA-Tex](https://github.com/Supra-3D/SUPRA-Tex) Qwen-Image material adapter (full view, full-body tiles and a head view cropped from the original input), projected onto the visible part of the generated shape, encoded with the texture VAE and given to the texture flow model; observed tokens are also injected during sampling;
- mesh extraction with intersection parity repair and small-loop filling;
- export: narrow-band remeshing with partial projection back to the extracted surface, Taubin smoothing, removal of floating and distant small components, simplification to 1M faces, UV unwrapping, 4096 texture baking, lossless WebP textures.

> Requires the Image-to-3D dependencies (`--image-to-3d --material`, see [Installation](#-installation)) and both `Voxoul/SDForcer` and `third_party/` weights (see [Models](#-models)).

### Inference

```sh
python inference.py --image assets/example_image/T.png --output outputs/T.glb                     # 1536 cascade
python inference.py --image in.png --output out.glb --resolution 1024 --material_gpus 1          # material model on GPU 1
python inference.py --image in.png --output out2.glb --material_dir out_material                 # reuse a material
```
The material of the input view is saved to `<output>_material/`. `--no_observation` runs the texture stage without observations, `--tiles 0` / `--head_box none` disable the detail views, `--no-remesh` exports the extracted mesh without remeshing. Run `python inference.py --help` for all options.

**Notes**
1. The shape flow models (512 and 1024 / 1536) are improved over Pixal3D: multi-layer DINOv3 features (layers 6 / 12 / 18, upsampled with [NAF](https://github.com/valeoai/NAF) to 512) are embedded into the projection conditioning.
2. The texture flow model is improved as well: besides the multi-layer DINOv3 features (upsampled with NAF to 1024), it is trained with texture observations as an additional condition: the materials of the input view, projected onto the visible part of the shape and encoded with the texture VAE, together with the observed fraction of each token and its distance to the observation boundary.
3. At inference, the full-body tiles and the head view (each with its own visibility (DDA) pass) and the injection of the observed tokens during sampling are training-free test-time strategies on top of the observation condition; none of them is used in training.
4. The results of this pipeline therefore do not match those reported in the Pixal3D paper; they are expected to be better.
5. **Both the shape and the texture flow models are trained only on a small amount of open-source data**, and due to limited compute neither is fully trained. Feel free to finetune them.
6. This repository does not include the training code of the flow models. They follow the training setup of [Pixal3D](https://github.com/TencentARC/Pixal3D): to finetune them, use the Pixal3D training code with the model classes in `sdforcer/models/structured_latent_flow_pixal3d_sdforcer.py` and shape latents encoded with the SDForcer encoder (`data_toolkit/encode_shape_latent.py`).

<a id="demo"></a>

### 🎮 Demo

```sh
python app.py                      # http://127.0.0.1:7860, models from checkpoints/SDForcer
python app.py --model /path/to/SDForcer --material_gpus 1 --share
```
`app.py` is a Gradio demo of the full chain of `inference.py`: background removal → camera (MoGe-2, or a given field of view) → material of the input view → cascade generation (1024 / 1536) → multi-view preview (normal, clay, base color, HDRI) → GLB export with the full post-processing. Texture observations (tiles, head view, injection), export settings and sampler settings are in the collapsible panels; the defaults are those of `inference.py`. Requires `gradio==6.0.1` (installed by `--basic`).

<a id="comfyui"></a>

### 🧸 ComfyUI

The nodes (`Load Image` → `Load Pipeline` → `Preprocess Image` → `Estimate Camera` → `Predict Material` → `Generate` → `Export GLB`) call the same code as `inference.py` (`Load Image` reads the image with PIL as `inference.py` does; ComfyUI's own `LoadImage` decodes some JPEG / PNG files to different pixels); `comfyui/workflows/pixal3d_sdforcer_1536_api.json` is the API workflow with the default settings of `inference.py` (switch `resolution` in the Generate node between `1536` and `1024`).

Tested with ComfyUI v0.41.0 (frontend 1.55.17), Python 3.10, PyTorch 2.6.0 + CUDA 12.4, in the environment of this repository.

**1. Install ComfyUI** into the environment of this repository (after the installation and model download above):
```sh
git clone https://github.com/Comfy-Org/ComfyUI
cd ComfyUI && git checkout v0.41.0
pip install -r requirements.txt
```

**2. Add the nodes** by linking the node folder into `custom_nodes/`:
```sh
ln -s /path/to/SDForcer/comfyui/pixal3d_sdforcer custom_nodes/pixal3d_sdforcer
```
Relative paths in the nodes are resolved against this repository (the target of the link). `prestartup_script.py` makes ComfyUI's `comfy-kitchen` importable with PyTorch 2.6; nothing to configure.

**3. Start ComfyUI** (the flags of our tests):
```sh
python main.py --use-pytorch-cross-attention --disable-cuda-malloc --disable-dynamic-vram
```

**4. Run a workflow.** Copy the input image into `ComfyUI/input/`, then open `comfyui/workflows/pixal3d_sdforcer_1536_api.json` by dragging it onto the canvas or with Workflow → Open, select the image in `Pixal3D-SDForcer: Load Image` (for the 1024 cascade, set `resolution` to 1024 in the Generate node) and queue the prompt. The GLB is saved to `ComfyUI/output/3d/` and shown in the 3D preview. The same file can be submitted to the HTTP API (set the image name in node `1` first):
```sh
jq '{prompt: .}' comfyui/workflows/pixal3d_sdforcer_1536_api.json | curl -X POST -H 'Content-Type: application/json' -d @- http://127.0.0.1:8188/prompt
```

**Model paths** (node inputs; relative to this repository, absolute paths also work):

| Node | Input | Default |
|---|---|---|
| `Load Pipeline` | `model`: model folder with `pipeline.json` (see [Models](#-models)) | `checkpoints/SDForcer` |
| `Estimate Camera` | `supra_tex_root`: SUPRA-Tex submodule (MoGe-2 runtime) | `third_party/SUPRA-Tex` |
| `Predict Material` | `supra_tex_root`, `material_deps`: material model runtime and its packages (`setup.sh --material`) | `third_party/SUPRA-Tex`, `third_party/material_deps` |

`Load Pipeline` keeps the models in memory between runs; `low_vram` keeps them on the CPU and moves them per stage. `Predict Material` → `material_gpus` (e.g. `1` or `1,2`) runs the material model on other GPUs.

## 📜 License

This project is released under the [MIT License](LICENSE). The third-party components included in this project remain licensed under their respective original terms; see [NOTICE](NOTICE) for the full list.

## 🙏 Acknowledgements

This work is built upon [TRELLIS.2](https://github.com/microsoft/TRELLIS.2) and [Pixal3D](https://github.com/TencentARC/Pixal3D). We sincerely thank the authors of both projects for open-sourcing their excellent work.

## 📖 Citation

If this repository helps with your research or projects, consider giving it a star ⭐ and citing our paper:

```bibtex
@article{cao2026sdforcer,
  title   = {SDForcer: Cell-Local Surface-Distance Forcing for O-Voxel Shape Autoencoding},
  author  = {Cao, Shengming and Zhang, Jiaming and Wang, Zhenkai and Ma, Yuchi and Hou, Xinglin},
  journal = {arXiv preprint arXiv:2612.12775},
  year    = {2026}
}
```
