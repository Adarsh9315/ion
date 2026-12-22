"""Local PyTorch CLI text generation for ION."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ion.inference import GenerationConfig, IONGenerator


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate text locally using ION checkpoint")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--tokenizer", type=str, required=True)
    parser.add_argument("--prompt", type=str, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--greedy", action="store_true")
    args = parser.parse_args()

    gen = IONGenerator.from_checkpoint(args.checkpoint, args.tokenizer)
    cfg = GenerationConfig(
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        do_sample=not args.greedy,
    )
    output = gen.generate(args.prompt, config=cfg)
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
