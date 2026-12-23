"""Verify HF Hub dataset licenses, gating status, and streaming sample schemas for Task 3."""

from __future__ import annotations

import os
from huggingface_hub import HfApi

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


def main() -> int:
    api = HfApi()
    repos = [
        "Nan-Do/code-search-net-python",
        "m-a-p/CodeFeedback-Filtered-Instruction",
        "sahil2801/CodeAlpaca-20k",
        "TokenBender/code_instructions_122k_alpaca_style",
        "nickrosh/Evol-Instruct-Code-80k-v1",
        "ise-uiuc/Magicoder-OSS-Instruct-75K",
        "nampdn-ai/tiny-codes",
        "HuggingFaceFW/fineweb-edu",
        "HuggingFaceTB/smollm-corpus",
        "open-web-math/open-web-math",
        "wikimedia/wikipedia",
    ]
    for r in repos:
        try:
            info = api.dataset_info(r)
            lic = info.card_data.license if info.card_data else None
            ltags = [t for t in (info.tags or []) if t.startswith("license:")]
            print(f"{r}: license={lic} | gated={info.gated} | tags={ltags}")
        except Exception as exc:
            print(f"{r}: ERR {exc}")

    print("\n--- Searching open C / C++ / Rust / Python datasets ---")
    for q in ["rust code", "c++ code", "codeparrot", "stack-smol-xs"]:
        hits = list(api.list_datasets(search=q, limit=6))
        for h in hits:
            ltags = [t for t in (h.tags or []) if t.startswith("license:")]
            if not h.gated:
                print(f"  [{q}] {h.id} | tags={ltags}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
