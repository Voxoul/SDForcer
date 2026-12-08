# Dataset Preparation Toolkit

This toolkit prepares 3D datasets for training the SDForcer shape VAE: downloading, mesh processing, O-Voxel (dual grid) conversion, corner SDF extraction and latent encoding.

### Step 1: Install Dependencies

Initialize the environment and install necessary dependencies:

```bash
. ./data_toolkit/setup.sh
```

### Step 2: Initialize Metadata

Before processing, load the dataset metadata.

```bash
python data_toolkit/build_metadata.py <SUBSET> --root <ROOT> [--source <SOURCE>]
```

**Arguments:**
- `SUBSET`: Target dataset subset. Options: `ObjaverseXL`, `ABO`, `HSSD`.
- `ROOT`: Root directory to save the data.
- `SOURCE`: Data source (Required if `SUBSET` is `ObjaverseXL`). Options: `sketchfab`, `github`.

**Example:**
Load metadata for `ObjaverseXL` (sketchfab) and save to `datasets/ObjaverseXL_sketchfab`:
```bash
python data_toolkit/build_metadata.py ObjaverseXL --source sketchfab --root datasets/ObjaverseXL_sketchfab
```

### Step 3: Download Data

Download the 3D assets to the local storage.

```bash
python data_toolkit/download.py <SUBSET> --root <ROOT> [--rank <RANK> --world_size <WORLD_SIZE>]
```

**Arguments:**
- `RANK` / `WORLD_SIZE`: Parameters for multi-node distributed downloading.

**Example:**
```bash
python data_toolkit/download.py ObjaverseXL --root datasets/ObjaverseXL_sketchfab
```

*Attention: Some datasets may require an interactive Hugging Face login or manual steps. Please follow any on-screen instructions.*

**Update Metadata:**
```bash
python data_toolkit/build_metadata.py ObjaverseXL --root datasets/ObjaverseXL_sketchfab
```

### Step 4: Process Meshes

Standardize 3D assets by dumping meshes, and collect asset statistics.
*Note: This process utilizes the CPU. `dump_mesh.py` runs Blender 4.5: set `BLENDER_PATH` to an existing `blender` executable, otherwise Blender is downloaded to `/tmp` (with `sudo apt-get` for its system libraries).*

```bash
python data_toolkit/dump_mesh.py <SUBSET> --root <ROOT> [--rank <RANK> --world_size <WORLD_SIZE>]
python data_toolkit/asset_stats.py --root <ROOT> [--rank <RANK> --world_size <WORLD_SIZE>]
```

**Update Metadata:**
```bash
python data_toolkit/build_metadata.py ObjaverseXL --root datasets/ObjaverseXL_sketchfab
```

### Step 5: Convert to O-Voxels

Convert the processed meshes into O-Voxels (dual grids). Besides the dual vertices and edge-intersection flags, each voxel stores the crossing position (`edge_t`) and number of crossings (`edge_count`) on its three owned edges.
*Note: This process utilizes the CPU.*

```bash
python data_toolkit/dual_grid.py <SUBSET> --root <ROOT> [--rank <RANK> --world_size <WORLD_SIZE>] [--resolution <RESOLUTION>]
```

**Arguments:**
- `RESOLUTION`: Target resolutions for O-Voxels, comma-separated (e.g., `256,512`). Default is `256`. The SDForcer shape VAE is trained at `512`.

**Example:**
```bash
python data_toolkit/dual_grid.py ObjaverseXL --root datasets/ObjaverseXL_sketchfab --resolution 512
python data_toolkit/build_metadata.py ObjaverseXL --root datasets/ObjaverseXL_sketchfab
```

### Step 6: Extract Corner SDFs

Compute the truncated signed distance at the 8 corners of every active voxel of the dual grid (truncation distance: 4 voxels; sign from a flood fill of the empty space).
*Note: This process utilizes the GPU.*

```bash
python data_toolkit/dual_sdf.py <SUBSET> --root <ROOT> [--rank <RANK> --world_size <WORLD_SIZE>] [--resolution <RESOLUTION>]
```

**Example:**
```bash
python data_toolkit/dual_sdf.py ObjaverseXL --root datasets/ObjaverseXL_sketchfab --resolution 512
python data_toolkit/build_metadata.py ObjaverseXL --root datasets/ObjaverseXL_sketchfab
```

### At this point, the dataset is ready for shape VAE training

### Step 7: Encode Shape Latents

Encode the dual grids (and corner SDFs) into shape latents with a trained SDForcer encoder, e.g. to train a generator.

```bash
python data_toolkit/encode_shape_latent.py --root <ROOT> --model_root <MODEL_ROOT> --enc_model <EXPERIMENT> --ckpt <CKPT> [--resolution <RESOLUTION>] [--rank <RANK> --world_size <WORLD_SIZE>]
```

**Arguments:**
- `MODEL_ROOT` / `EXPERIMENT`: training output directory `<MODEL_ROOT>/<EXPERIMENT>` (containing `config.json` and `ckpts/`).
- `CKPT`: checkpoint name in `<MODEL_ROOT>/<EXPERIMENT>/ckpts`, without the `encoder_` prefix and the `.pt` suffix (e.g. `ema0.9999_step<STEP>`).
- `RESOLUTION`: Input O-Voxel resolution. Default is `512`.

**Example:**
```bash
python data_toolkit/encode_shape_latent.py --root datasets/ObjaverseXL_sketchfab --model_root results --enc_model sdforcer_shape_vae_f16c32_512 --ckpt <CKPT>
python data_toolkit/build_metadata.py ObjaverseXL --root datasets/ObjaverseXL_sketchfab
```
