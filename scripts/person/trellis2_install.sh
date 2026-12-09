#!/usr/bin/env bash
# Install TRELLIS.2 (microsoft, MIT) on the lab server ml104 (RTX PRO 6000 Blackwell, sm_120) into its own conda env,
# inside the project folder only (no system changes). The README's default (CUDA 12.4, torch 2.6, flash-attn) does not
# fit Blackwell: CUDA 12.8 toolkit inside the env, torch 2.7.1+cu128, xformers instead of flash-attn (ATTN_BACKEND).
#
#   bash trellis2_install.sh <work dir>      # e.g. ~/projects/racing-isaac-sim/trellis2 ; run in tmux, ~30-60 min
#
# Compiles need no GPU (TORCH_CUDA_ARCH_LIST=12.0). Wrap in: systemd-run --user --scope -p MemoryMax=12G -p MemorySwapMax=0
set -eo pipefail          # no -u: conda's cuda activation scripts read unset variables
W=${1:?work dir}
ENV=racing-isaac-sim-trellis2
mkdir -p "$W" && cd "$W"
source ~/miniforge3/etc/profile.d/conda.sh
[ -d TRELLIS.2 ] || git clone -b main --recursive https://github.com/microsoft/TRELLIS.2.git
conda env list | grep -q "^$ENV " || conda create -y -n "$ENV" python=3.10
conda activate "$ENV"
conda install -y -c "nvidia/label/cuda-12.8.1" cuda-toolkit
export CUDA_HOME=$CONDA_PREFIX
export TORCH_CUDA_ARCH_LIST="12.0" MAX_JOBS=${MAX_JOBS:-3}      # 8 jobs went over 12 GB on CuMesh (OOM)
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
pip install xformers==0.0.31.post1 --index-url https://download.pytorch.org/whl/cu128
pip install imageio imageio-ffmpeg tqdm easydict opencv-python-headless ninja trimesh "transformers>=4.56" "timm>=1.0.20" \
    kornia pandas zstandard huggingface_hub safetensors einops   # einops: BiRefNet's remote code
pip install git+https://github.com/EasternJournalist/utils3d.git@9a4eb15e4021b67b12c460c7057d642626897ec8
mkdir -p ext && cd ext
[ -d nvdiffrast ] || git clone -b v0.4.0 https://github.com/NVlabs/nvdiffrast.git
pip install ./nvdiffrast --no-build-isolation
[ -d nvdiffrec ] || git clone -b renderutils https://github.com/JeffreyXiang/nvdiffrec.git
pip install ./nvdiffrec --no-build-isolation
[ -d CuMesh ] || git clone --recursive https://github.com/JeffreyXiang/CuMesh.git
pip install ./CuMesh --no-build-isolation
[ -d FlexGEMM ] || git clone --recursive https://github.com/JeffreyXiang/FlexGEMM.git
pip install ./FlexGEMM --no-build-isolation
cd ..
pip install ./TRELLIS.2/o-voxel --no-build-isolation
python -c "import torch, xformers, nvdiffrast.torch, cumesh, flex_gemm, o_voxel; print('OK', torch.__version__, torch.version.cuda)"
echo INSTALL_DONE
