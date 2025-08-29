#!/usr/bin/env bash
set -euo pipefail

# Tiny end-to-end QLoRA smoke test for Nemotron-H.
# - Generates a tiny JSONL dataset
# - Runs a very short QLoRA finetune
# - Saves adapter to outputs/smoke

detect_py() {
  if [ -n "${PYTHON:-}" ]; then echo "$PYTHON"; return; fi
  if [ -n "${VIRTUAL_ENV:-}" ] && [ -x "$VIRTUAL_ENV/bin/python" ]; then echo "$VIRTUAL_ENV/bin/python"; return; fi
  if [ -x "/home/weatherman/Development/Nemotron/.venv/bin/python" ]; then echo "/home/weatherman/Development/Nemotron/.venv/bin/python"; return; fi
  if [ -x "nemotron/training/.venv/bin/python" ]; then echo "nemotron/training/.venv/bin/python"; return; fi
  command -v python >/dev/null 2>&1 && { command -v python; return; }
  echo "python"
}

PY=$(detect_py)
echo "Using Python: $PY"

# Ensure local writable caches/temp so we don't depend on system dirs
echo "[1/3] Creating tiny synthetic dataset"
DS="nemotron/training/data/synth.jsonl"
mkdir -p "nemotron/training/data" "nemotron/training/outputs/smoke"
$PY nemotron/training/create_synth_ds.py --out "$DS" --n 48

echo "[2/3] Running QLoRA smoke finetune (this is very short)"
# Ensure mamba-ssm is present and compatible with local CUDA
if ! $PY -c 'import pkgutil, sys; sys.exit(0 if pkgutil.find_loader("mamba_ssm") else 1)'; then
  echo "mamba-ssm not found; attempting install for local CUDA"
  CUDA_VER=$($PY - <<'PY'
import torch
print((torch.version.cuda or '').strip())
PY
)
  echo "Detected torch CUDA: ${CUDA_VER:-none}"
  PKG="mamba-ssm"
  case "$CUDA_VER" in
    11.8*|11.7*) PKG="mamba-ssm-cu118" ;;
    12.1*|12.2*) PKG="mamba-ssm-cu121" ;;
    12.4*|12.5*|12.6*|12.7*|12.8*|12.9*) PKG="mamba-ssm-cu124" ;;
  esac
  echo "Installing package: $PKG"
  # best-effort install; ignore failure so downstream may still work if CPU path exists
  $PY -m pip install -q "$PKG" || true
fi

# Prefer module form to avoid relative import issues
$PY -m nemotron.training.finetune_lora \
  --model-id nvidia/NVIDIA-Nemotron-Nano-9B-v2 \
  --output-dir "nemotron/training/outputs/smoke" \
  --preset attn_mlp_ssm \
  --rank 4 --alpha 8 --dropout 0.1 \
  --load-in-4bit --bf16 \
  --data-jsonl "$DS" --text-key text \
  --seq-len 512 --epochs 1 --lr 2e-4 --batch-size 1 --grad-accum 8 \
  --grad-checkpoint

echo "[3/3] Listing adapter files"
ls -la "nemotron/training/outputs/smoke" || true
echo "Done. Adapter saved under nemotron/training/outputs/smoke"
