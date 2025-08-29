import argparse
import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True, help="Base HF model id or path")
    p.add_argument("--adapter", required=True, help="LoRA adapter folder path")
    p.add_argument("--out", required=True, help="Output folder for merged model")
    p.add_argument("--bf16", action="store_true", help="Use bfloat16 for merge")
    return p.parse_args()


def main():
    a = parse_args()
    os.makedirs(a.out, exist_ok=True)
    dtype = torch.bfloat16 if (a.bf16 and torch.cuda.is_available()) else None
    base = AutoModelForCausalLM.from_pretrained(a.base, torch_dtype=dtype, trust_remote_code=True)
    tok = AutoTokenizer.from_pretrained(a.base, use_fast=True)

    model = PeftModel.from_pretrained(base, a.adapter)
    merged = model.merge_and_unload()

    merged.save_pretrained(a.out)
    tok.save_pretrained(a.out)
    print(f"Merged model saved to: {a.out}")


if __name__ == "__main__":
    main()

