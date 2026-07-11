#!/bin/bash
# Environment setup for fine-tuning on an AMD GPU instance (MI300X-class, ROCm 7+).
# Adapted from github.com/noob-master-jpb/ROCm-bridge/setup_venv.sh — a working
# Unsloth-on-ROCm recipe. Run once, then: source venv/bin/activate
set -e

echo "Configuring ROCm environment..."
export PATH=$PATH:/opt/rocm/bin:/opt/rocm/llvm/bin
export ROCM_PATH=/opt/rocm
export HIP_VISIBLE_DEVICES=0
if ! grep -q "ROCM_PATH" ~/.bashrc; then
    echo 'export PATH=$PATH:/opt/rocm/bin:/opt/rocm/llvm/bin' >> ~/.bashrc
    echo 'export ROCM_PATH=/opt/rocm' >> ~/.bashrc
    echo 'export HIP_VISIBLE_DEVICES=0' >> ~/.bashrc
fi

echo "Creating venv..."
PYTHON_CMD=$(command -v python3.12 || command -v python3)
$PYTHON_CMD -m venv venv
source venv/bin/activate
pip install -q --upgrade pip

echo "Installing unsloth + deps..."
pip install unsloth
pip install --no-deps bitsandbytes   # present for imports; we do NOT use 4-bit on ROCm (buggy)
pip install pandas datasets timm     # timm: Gemma 4 vision tower imports

echo "Force-installing ROCm PyTorch (LAST, so it replaces the CUDA torch pulled by unsloth)..."
pip install torch torchvision torchaudio \
    --index-url https://download.pytorch.org/whl/rocm7.2 --upgrade --force-reinstall

echo "Verifying GPU visibility..."
python -c "import torch; print('torch', torch.__version__, '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NOT VISIBLE')"
echo "Done. Activate with: source venv/bin/activate"
