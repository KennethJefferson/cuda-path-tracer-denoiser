"""quality_vs_spp.py — PSNR vs samples-per-pixel for the path tracer.

Calls the `pathtrace` CLI in --bench-quality mode at multiple spp values
against a high-spp reference (default 1024). Parses JSON output and prints a
markdown table; also appends to results.md.

Vault citations:
- E:/Workspace.Dev.Notes/OBSIDIAN/Claude/Karpathy.Dev.Graphics/knowledge/frameworks/Software raytracer.md
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def default_binary() -> Path:
    env = os.environ.get("PATHTRACE_BIN")
    if env:
        return Path(env)
    for c in (
        PROJECT_ROOT / "worker-host" / "build" / "Release" / "pathtrace.exe",
        PROJECT_ROOT / "worker-host" / "build" / "pathtrace.exe",
        PROJECT_ROOT / "worker-host" / "build" / "pathtrace",
    ):
        if c.exists():
            return c
    return PROJECT_ROOT / "worker-host" / "build" / "pathtrace.exe"


def run_one(binary: Path, width: int, height: int, spp: int, ref_spp: int) -> dict:
    args = [
        str(binary), "--bench-quality",
        "--width", str(width),
        "--height", str(height),
        "--spp", str(spp),
        "--ref-spp", str(ref_spp),
    ]
    proc = subprocess.run(args, check=True, capture_output=True, text=True)
    return json.loads(proc.stdout.strip().splitlines()[-1])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=default_binary())
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--spp", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32])
    parser.add_argument("--ref-spp", type=int, default=1024)
    parser.add_argument("--results", type=Path, default=Path(__file__).resolve().parent / "results.md")
    args = parser.parse_args()

    if not args.binary.exists():
        print(f"ERROR: pathtrace binary not found at {args.binary}.", file=sys.stderr)
        return 2

    rows = [run_one(args.binary, args.width, args.height, spp, args.ref_spp) for spp in args.spp]

    print(f"\n## PSNR vs SPP (ref={args.ref_spp})\n")
    print("| spp | MSE | PSNR dB |")
    print("|----:|----:|--------:|")
    for r in rows:
        print(f"| {r['spp']} | {r['mse']:.4e} | {r['psnr_db']:.3f} |")

    with args.results.open("a", encoding="utf-8") as f:
        f.write(f"\n## PSNR vs SPP (ref={args.ref_spp})\n\n")
        f.write("| spp | MSE | PSNR dB |\n")
        f.write("|----:|----:|--------:|\n")
        for r in rows:
            f.write(f"| {r['spp']} | {r['mse']:.4e} | {r['psnr_db']:.3f} |\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
