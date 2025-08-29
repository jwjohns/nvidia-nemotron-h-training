import argparse
import os
from dataclasses import dataclass
from typing import Optional

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
)

from datasets import load_dataset
from peft import LoraConfig, get_peft_model

from targets import get_targets


@dataclass
class ScriptArgs:
    model_id: str
    output_dir: str
    dataset: Optional[str] = None  # HF dataset id or script name
    data_jsonl: Optional[str] = None  # local jsonl with {"text": ...}
    text_key: str = "text"
    preset: str = "attn_mlp_ssm"
    rank: int = 8
    alpha: int = 16
    dropout: float = 0.05
    load_in_4bit: bool = False
    bf16: bool = False
    seq_len: int = 4096
    batch_size: int = 1
    grad_accum: int = 16
    grad_checkpoint: bool = False
    epochs: int = 1
    lr: float = 2e-4


def parse_args() -> ScriptArgs:
    p = argparse.ArgumentParser()
    p.add_argument("--model-id", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--dataset", default=None)
    p.add_argument("--data-jsonl", default=None)
    p.add_argument("--text-key", default="text")
    p.add_argument("--preset", default="attn_mlp_ssm")
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--alpha", type=int, default=16)
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--load-in-4bit", action="store_true")
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--seq-len", type=int, default=4096)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=16)
    p.add_argument("--grad-checkpoint", action="store_true")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--lr", type=float, default=2e-4)
    a = p.parse_args()
    return ScriptArgs(
        model_id=a.model_id,
        output_dir=a.output_dir,
        dataset=a.dataset,
        data_jsonl=a.data_jsonl,
        text_key=a.text_key,
        preset=a.preset,
        rank=a.rank,
        alpha=a.alpha,
        dropout=a.dropout,
        load_in_4bit=a.load_in_4bit,
        bf16=a.bf16,
        seq_len=a.seq_len,
        batch_size=a.batch_size,
        grad_accum=a.grad_accum,
        grad_checkpoint=a.grad_checkpoint,
        epochs=a.epochs,
        lr=a.lr,
    )


def load_data(args: ScriptArgs):
    if args.dataset:
        ds = load_dataset(args.dataset)
        ds = ds["train"] if "train" in ds else ds[list(ds.keys())[0]]
        ds = ds.map(lambda ex: {"text": ex.get(args.text_key, "")})
        return ds
    if args.data_jsonl:
        ds = load_dataset("json", data_files=args.data_jsonl)["train"]
        ds = ds.map(lambda ex: {"text": ex.get(args.text_key, "")})
        return ds
    raise ValueError("Provide --dataset <hf_id> or --data-jsonl <path>")


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Model load (QLoRA optional)
    load_kwargs = {}
    if args.load_in_4bit:
        load_kwargs.update(dict(load_in_4bit=True))
        # bitsandbytes compute dtype
        if args.bf16 and torch.cuda.is_available():
            load_kwargs.update(dict(bnb_4bit_compute_dtype=torch.bfloat16))
    elif args.bf16:
        load_kwargs.update(dict(torch_dtype=torch.bfloat16))

    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        device_map="auto" if torch.cuda.is_available() else None,
        trust_remote_code=True,
        **load_kwargs,
    )

    if args.grad_checkpoint:
        model.gradient_checkpointing_enable()

    # PEFT / LoRA
    target_modules = get_targets(args.preset)
    lconf = LoraConfig(
        r=args.rank,
        lora_alpha=args.alpha,
        lora_dropout=args.dropout,
        target_modules=target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lconf)

    # Data
    ds = load_data(args)

    def tokenize_fn(ex):
        return tokenizer(
            ex["text"],
            truncation=True,
            max_length=args.seq_len,
            padding=False,
        )

    ds_tok = ds.map(tokenize_fn, batched=True, remove_columns=list(ds.features))
    collator = DataCollatorForLanguageModeling(tokenizer, mlm=False)

    targs = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        bf16=args.bf16 and torch.cuda.is_available(),
        logging_steps=10,
        save_strategy="epoch",
        optim="adamw_torch",
        report_to=[],
    )

    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=ds_tok,
        data_collator=collator,
    )
    trainer.train()
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)


if __name__ == "__main__":
    main()

