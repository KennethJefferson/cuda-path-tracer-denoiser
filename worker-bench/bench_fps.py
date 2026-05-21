"""bench_fps.py — frame-rate benchmark for the wavefront path tracer.

Invokes the `pathtrace` CLI binary in --bench-fps mode and parses the JSON
output. Earlier versions tried to `from src.renderer import Renderer` which
cannot work — the renderer is C++/CUDA in worker-host/src/renderer.cu.

Usage:
    python bench_fps.py --spp 1 2 4 8 --width 1280 --height 720

Outputs a markdown table to stdout and appends a row to results.md.

Vault citations:
- E:/Workspace.Dev.Notes/OBSIDIAN/Claude/Karpathy.Dev.Graphics/knowledge/skills/How to chain GPU image-processing passes with ping-pong textures.md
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
    """Locate the built `pathtrace` binary. Override via $PATHTRACE_BIN."""
    env = os.environ.get("PATHTRACE_BIN")
    if env:
        return Path(env)
    candidates = [
        PROJECT_ROOT / "worker-host" / "build" / "Release" / "pathtrace.exe",
        PROJECT_ROOT / "worker-host" / "build" / "pathtrace.exe",
        PROJECT_ROOT / "worker-host" / "build" / "pathtrace",
    ]
    for c in candidates:
        if c.exists():
            return c
    return candidates[0]


def run_one(binary: Path, width: int, height: int, spp: int, warmup: int, iters: int) -> dict:
    args = [
        str(binary), "--bench-fps",
        "--width", str(width),
        "--height", str(height),
        "--spp", str(spp),
        "--warmup", str(warmup),
        "--iters", str(iters),
    ]
    proc = subprocess.run(args, check=True, capture_output=True, text=True)
    return json.loads(proc.stdout.strip().splitlines()[-1])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=default_binary())
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--spp", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--results", type=Path, default=Path(__file__).resolve().parent / "results.md")
    args = parser.parse_args()

    if not args.binary.exists():
        print(f"ERROR: pathtrace binary not found at {args.binary}. "
              f"Build worker-host/ first or set PATHTRACE_BIN.", file=sys.stderr)
        return 2

    rows = [run_one(args.binary, args.width, args.height, spp, args.warmup, args.iters) for spp in args.spp]

    print(f"\n## FPS bench @ {args.width}x{args.height}\n")
    print("| spp | median ms | p95 ms | fps |")
    print("|----:|----------:|-------:|----:|")
    for r in rows:
        print(f"| {r['spp']} | {r['median_ms']:.3f} | {r['p95_ms']:.3f} | {r['fps_median']:.3f} |")

    with args.results.open("a", encoding="utf-8") as f:
        f.write(f"\n## FPS bench @ {args.width}x{args.height}\n\n")
        f.write("| spp | median ms | p95 ms | fps |\n")
        f.write("|----:|----------:|-------:|----:|\n")
        for r in rows:
            f.write(f"| {r['spp']} | {r['median_ms']:.3f} | {r['p95_ms']:.3f} | {r['fps_median']:.3f} |\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
