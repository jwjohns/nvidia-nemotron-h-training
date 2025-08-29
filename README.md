# NVIDIA Nemotron-H Training Pipeline

LoRA/QLoRA fine-tuning pipeline for NVIDIA Nemotron-H hybrid Mamba2+Transformer models with llama.cpp integration.

## Quick Start

```bash
# Create Python 3.11 environment (required for mamba-ssm compatibility)
uv venv .venv311 --python 3.11
source .venv311/bin/activate

# Install dependencies  
uv pip install -r requirements.txt

# Run training
python finetune_lora.py \
  --model-id nvidia/NVIDIA-Nemotron-Nano-9B-v2 \
  --output-dir ./outputs/my-finetune \
  --preset attn_mlp \
  --rank 8 --alpha 16 --dropout 0.05 \
  --load-in-4bit --bf16 \
  --dataset imdb --text-key text \
  --seq-len 4096 --epochs 1 --lr 2e-4 \
  --batch-size 1 --grad-accum 16
```

## Features

- ✅ Production-ready LoRA/QLoRA training pipeline
- ✅ Python 3.11 environment with mamba-ssm compatibility
- ✅ 50 MLP target modules for Nemotron-H architecture
- ✅ 4-bit quantization support (QLoRA)
- ✅ llama.cpp integration via GGUF conversion
- ✅ Tested smoke test pipeline included

## System Requirements

- **Python**: 3.11 (required for mamba-ssm wheels)
- **VRAM**: 16GB minimum, 24GB recommended  
- **CUDA**: 12.1+ for mamba-ssm compatibility

## Files

- `finetune_lora.py` - Main training script
- `targets.py` - LoRA target module presets
- `merge_and_save.py` - Adapter merging utility
- `smoke_test.sh` - Quick validation script
- `.venv311/` - Python 3.11 virtual environment

## License

MIT License
