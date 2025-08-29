"""
LoRA target presets for Nemotron-H.

Adjust these names to match the actual module names of your Transformers model.
The lists assume conventional submodules: .attn.*, .mlp.*, and .ssm.* projections.
"""

PRESETS = {
    # Stable and widely used: apply LoRA to MLP projections (actual Nemotron structure)
    "attn_mlp": [
        "backbone.layers.1.mixer.up_proj", "backbone.layers.1.mixer.down_proj",
        "backbone.layers.3.mixer.up_proj", "backbone.layers.3.mixer.down_proj", 
        "backbone.layers.5.mixer.up_proj", "backbone.layers.5.mixer.down_proj",
        "backbone.layers.8.mixer.up_proj", "backbone.layers.8.mixer.down_proj",
        "backbone.layers.10.mixer.up_proj", "backbone.layers.10.mixer.down_proj",
        "backbone.layers.12.mixer.up_proj", "backbone.layers.12.mixer.down_proj",
        "backbone.layers.15.mixer.up_proj", "backbone.layers.15.mixer.down_proj",
        "backbone.layers.17.mixer.up_proj", "backbone.layers.17.mixer.down_proj",
        "backbone.layers.19.mixer.up_proj", "backbone.layers.19.mixer.down_proj",
        "backbone.layers.22.mixer.up_proj", "backbone.layers.22.mixer.down_proj",
        "backbone.layers.24.mixer.up_proj", "backbone.layers.24.mixer.down_proj",
        "backbone.layers.26.mixer.up_proj", "backbone.layers.26.mixer.down_proj",
        "backbone.layers.28.mixer.up_proj", "backbone.layers.28.mixer.down_proj",
        "backbone.layers.31.mixer.up_proj", "backbone.layers.31.mixer.down_proj",
        "backbone.layers.33.mixer.up_proj", "backbone.layers.33.mixer.down_proj",
        "backbone.layers.35.mixer.up_proj", "backbone.layers.35.mixer.down_proj",
        "backbone.layers.37.mixer.up_proj", "backbone.layers.37.mixer.down_proj",
        "backbone.layers.40.mixer.up_proj", "backbone.layers.40.mixer.down_proj",
        "backbone.layers.42.mixer.up_proj", "backbone.layers.42.mixer.down_proj",
        "backbone.layers.45.mixer.up_proj", "backbone.layers.45.mixer.down_proj",
        "backbone.layers.47.mixer.up_proj", "backbone.layers.47.mixer.down_proj",
        "backbone.layers.49.mixer.up_proj", "backbone.layers.49.mixer.down_proj",
        "backbone.layers.51.mixer.up_proj", "backbone.layers.51.mixer.down_proj",
        "backbone.layers.53.mixer.up_proj", "backbone.layers.53.mixer.down_proj",
        "backbone.layers.55.mixer.up_proj", "backbone.layers.55.mixer.down_proj",
    ],
    # Extended capacity: also include projections around the SSM/Mamba2 block
    "attn_mlp_ssm": [
        # Attention
        "attn.q_proj",
        "attn.k_proj",
        "attn.v_proj",
        "attn.o_proj",
        # MLP
        "mlp.gate_proj",
        "mlp.up_proj",
        "mlp.down_proj",
        # SSM (adjust to your model class names)
        "ssm.in_proj",
        "ssm.out_proj",
        "ssm.x_proj",
        "ssm.dt_proj",
        "ssm.conv1d",
    ],
}


def get_targets(name: str):
    if name not in PRESETS:
        raise KeyError(f"Unknown preset '{name}'. Available: {list(PRESETS)}")
    return PRESETS[name]

