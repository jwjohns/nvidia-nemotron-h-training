import json
import random
import argparse
from pathlib import Path

def make_sample(i: int) -> str:
    topics = [
        "mamba2 improves efficiency",
        "transformers capture long context",
        "hybrid models mix strengths",
        "python reverse string one-liner",
        "capital of france is paris",
        "gpu offload speeds up inference",
    ]
    t = random.choice(topics)
    return f"Example {i}: {t}."

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="nemotron/training/data/synth.jsonl")
    ap.add_argument("--n", type=int, default=32)
    args = ap.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for i in range(args.n):
            rec = {"text": make_sample(i)}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"Wrote {args.n} samples to {out}")

if __name__ == "__main__":
    main()

