"""denoiser_ablation.py — with-vs-without-denoiser PSNR comparison (stub).

A real ablation requires a `--no-denoiser` flag in the `pathtrace` CLI. The
current main.cu always runs the denoiser pass, so this script reports its
status as 'pending_cli_support' and emits a placeholder row. To enable real
ablation: add a flag and a branch in main.cu, then re-run.

Vault citations:
- E:/Workspace.Dev.Notes/OBSIDIAN/Claude/Karpathy.Dev.Graphics/knowledge/patterns/Ping-pong between two textures to chain GPU image-processing passes.md
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path(__file__).resolve().parent / "results.md")
    args = parser.parse_args()

    placeholder = {
        "status": "pending_cli_support",
        "note": "Add --no-denoiser flag to main.cu to enable real ablation.",
        "with_denoiser_psnr_db": None,
        "without_denoiser_psnr_db": None,
    }
    print(json.dumps(placeholder, indent=2))

    with args.results.open("a", encoding="utf-8") as f:
        f.write("\n## Denoiser ablation (pending)\n\n")
        f.write("| status | with PSNR dB | without PSNR dB |\n")
        f.write("|--------|-------------:|----------------:|\n")
        f.write("| pending_cli_support | n/a | n/a |\n\n")
        f.write("> Requires `pathtrace --no-denoiser` flag. Not implemented yet.\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
