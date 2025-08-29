# Unsloth: Nemotron-H Integration Notes

This note sketches the minimal changes to add Nemotron‑H support into Unsloth (PEFT + bitsandbytes training wrapper).

## Detection

- Recognize models with `config.model_type == "nemotron_h"` (or `"NemotronHForCausalLM"` in `architectures`).
- Fallback: allow a manual override via CLI flag `--model-type nemotron_h`.

## Target modules

Start conservative (attention+MLP), then add SSM projections when stable.

```python
NEMOTRON_H_TARGETS = {
    "attn_mlp": [
        "attn.q_proj", "attn.k_proj", "attn.v_proj", "attn.o_proj",
        "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
    ],
    "attn_mlp_ssm": [
        "attn.q_proj", "attn.k_proj", "attn.v_proj", "attn.o_proj",
        "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
        "ssm.in_proj", "ssm.out_proj", "ssm.x_proj", "ssm.dt_proj", "ssm.conv1d",
    ],
}
```

Hook into Unsloth’s preset registry:

```python
if cfg.model_type == "nemotron_h":
    target_modules = NEMOTRON_H_TARGETS[preset]
```

## Training defaults (recommended)

- QLoRA (4-bit base, bf16 compute) when VRAM-limited, else 8-bit or fp16/bf16
- LoRA rank: 8 (start), 16 (capacity)
- Sequence length: 4k–8k (raise as needed)
- Gradient checkpointing: enabled
- Flash-Attn on attention only; use official Mamba2 kernels for SSM

## Export

- Save adapter as usual (`.save_pretrained`) and/or `merge_and_unload()` for full weights
- Convert merged model to GGUF with llama.cpp’s `convert_hf_to_gguf.py` (nemotron_h already supported here)

## Open items

- Confirm final module names in the Transformers Nemotron‑H class (attention/MLP/SSM)
- Consider exposing presets in CLI: `--preset attn_mlp | attn_mlp_ssm`
- Add a smoke test (short SFT step + forward pass + merge + gguf load)

