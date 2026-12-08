# Read Arguments
TEMP=`getopt -o h --long help,new-env,basic,flash-attn,cumesh,o-voxel,flexgemm,nvdiffrast,nvdiffrec,image-to-3d,material -n 'setup.sh' -- "$@"`

eval set -- "$TEMP"

HELP=false
NEW_ENV=false
BASIC=false
FLASHATTN=false
CUMESH=false
OVOXEL=false
FLEXGEMM=false
NVDIFFRAST=false
NVDIFFREC=false
IMAGE_TO_3D=false
MATERIAL=false
ERROR=false


if [ "$#" -eq 1 ] ; then
    HELP=true
fi

while true ; do
    case "$1" in
        -h|--help) HELP=true ; shift ;;
        --new-env) NEW_ENV=true ; shift ;;
        --basic) BASIC=true ; shift ;;
        --flash-attn) FLASHATTN=true ; shift ;;
        --cumesh) CUMESH=true ; shift ;;
        --o-voxel) OVOXEL=true ; shift ;;
        --flexgemm) FLEXGEMM=true ; shift ;;
        --nvdiffrast) NVDIFFRAST=true ; shift ;;
        --nvdiffrec) NVDIFFREC=true ; shift ;;
        --image-to-3d) IMAGE_TO_3D=true ; shift ;;
        --material) MATERIAL=true ; shift ;;
        --) shift ; break ;;
        *) ERROR=true ; break ;;
    esac
done

if [ "$ERROR" = true ] ; then
    echo "Error: Invalid argument"
    HELP=true
fi

if [ "$HELP" = true ] ; then
    echo "Usage: setup.sh [OPTIONS]"
    echo "Options:"
    echo "  -h, --help              Display this help message"
    echo "  --new-env               Create a new conda environment"
    echo "  --basic                 Install basic dependencies"
    echo "  --flash-attn            Install flash-attention"
    echo "  --cumesh                Install cumesh"
    echo "  --o-voxel               Install o-voxel"
    echo "  --flexgemm              Install flexgemm"
    echo "  --nvdiffrast            Install nvdiffrast"
    echo "  --nvdiffrec             Install nvdiffrec"
    echo "  --image-to-3d           Install the dependencies of the Pixal3D-SDForcer pipeline (NAF, DDA, face detection)"
    echo "  --material              Install the material model runtime into third_party/material_deps"
    return
fi

# Get system information
WORKDIR=$(pwd)
if command -v nvidia-smi > /dev/null; then
    PLATFORM="cuda"
elif command -v rocminfo > /dev/null; then
    PLATFORM="hip"
else
    echo "Error: No supported GPU found"
    exit 1
fi

if [ "$NEW_ENV" = true ] ; then
    conda create -n sdforcer python=3.10 -y
    conda activate sdforcer
    if [ "$PLATFORM" = "cuda" ] ; then
        pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
    elif [ "$PLATFORM" = "hip" ] ; then
        pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/rocm6.2.4
    fi
elif [ "$CONDA_DEFAULT_ENV" != "sdforcer" ] ; then
    # without --new-env (e.g. a later `--image-to-3d --material` in a new shell), install into the sdforcer environment
    if conda env list | awk '{print $1}' | grep -qx sdforcer ; then
        echo "[ENV] Activating the sdforcer conda environment"
        conda activate sdforcer
    else
        echo "Error: conda environment sdforcer not found, create it with --new-env first"
        return 1
    fi
fi

if [ "$BASIC" = true ] ; then
    pip install imageio imageio-ffmpeg tqdm easydict opencv-python-headless ninja trimesh transformers==4.57.3 gradio==6.0.1 tensorboard pandas lpips zstandard
    pip install git+https://github.com/EasternJournalist/utils3d.git@9a4eb15e4021b67b12c460c7057d642626897ec8
    sudo apt install -y libjpeg-dev
    pip install pillow-simd
    pip install kornia timm
fi

if [ "$FLASHATTN" = true ] ; then
    if [ "$PLATFORM" = "cuda" ] ; then
        pip install psutil
        pip install flash-attn==2.7.3 --no-build-isolation
    elif [ "$PLATFORM" = "hip" ] ; then
        echo "[FLASHATTN] Prebuilt binaries not found. Building from source..."
        mkdir -p /tmp/extensions
        git clone --recursive https://github.com/ROCm/flash-attention.git /tmp/extensions/flash-attention
        cd /tmp/extensions/flash-attention
        git checkout tags/v2.7.3-cktile
        GPU_ARCHS=gfx942 python setup.py install #MI300 series
        cd $WORKDIR
    else
        echo "[FLASHATTN] Unsupported platform: $PLATFORM"
    fi
fi

if [ "$NVDIFFRAST" = true ] ; then
    if [ "$PLATFORM" = "cuda" ] ; then
        mkdir -p /tmp/extensions
        git clone -b v0.4.0 https://github.com/NVlabs/nvdiffrast.git /tmp/extensions/nvdiffrast
        pip install /tmp/extensions/nvdiffrast --no-build-isolation
    else
        echo "[NVDIFFRAST] Unsupported platform: $PLATFORM"
    fi
fi

if [ "$NVDIFFREC" = true ] ; then
    if [ "$PLATFORM" = "cuda" ] ; then
        mkdir -p /tmp/extensions
        git clone -b renderutils https://github.com/JeffreyXiang/nvdiffrec.git /tmp/extensions/nvdiffrec
        pip install /tmp/extensions/nvdiffrec --no-build-isolation
    else
        echo "[NVDIFFREC] Unsupported platform: $PLATFORM"
    fi
fi

if [ "$CUMESH" = true ] ; then
    # pinned: its cubvh closest-point query uses a 64-entry traversal stack (32 overflows on large meshes and falls
    # back to a much slower stackless traversal, printing "WARNING TOO BIG (stack overflow)")
    CUMESH_COMMIT=12289e1062f0603f2f0d0771b02e1395d247f26f
    mkdir -p /tmp/extensions
    [ -d /tmp/extensions/CuMesh ] || git clone https://github.com/JeffreyXiang/CuMesh.git /tmp/extensions/CuMesh
    git -C /tmp/extensions/CuMesh fetch origin
    git -C /tmp/extensions/CuMesh checkout $CUMESH_COMMIT
    git -C /tmp/extensions/CuMesh submodule update --init --recursive
    pip install /tmp/extensions/CuMesh --no-build-isolation
fi

if [ "$FLEXGEMM" = true ] ; then
    mkdir -p /tmp/extensions
    git clone https://github.com/JeffreyXiang/FlexGEMM.git /tmp/extensions/FlexGEMM --recursive
    pip install /tmp/extensions/FlexGEMM --no-build-isolation
fi

if [ "$OVOXEL" = true ] ; then
    mkdir -p /tmp/extensions
    cp -r o-voxel /tmp/extensions/o-voxel
    pip install /tmp/extensions/o-voxel --no-build-isolation
fi

if [ "$IMAGE_TO_3D" = true ] ; then
    pip install numba scipy onnxruntime cmake
    NATTEN_CUDA_ARCH="$(python -c 'import torch; print(".".join(map(str, torch.cuda.get_device_capability())))')" \
        pip install natten==0.21.0 --no-build-isolation
    git submodule update --init third_party/SUPRA-Tex
fi

if [ "$MATERIAL" = true ] ; then
    # --no-deps keeps pip from pulling torch / transformers into the runtime, so the packages its code imports
    # (requests for modelscope / diffusers, ftfy for diffsynth) and their dependencies are listed explicitly
    pip install --no-deps --target third_party/material_deps \
        accelerate==1.13.0 diffusers==0.37.1 modelscope==1.34.0 peft==0.19.1 \
        requests urllib3 idna charset-normalizer certifi ftfy==6.3.1 wcwidth
fi
