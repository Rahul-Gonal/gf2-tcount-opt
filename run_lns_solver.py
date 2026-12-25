#!/usr/bin/env python3
"""Thin driver to compile (C++23 -O3) and run ./lns_block_solver.cpp."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path


def main() -> int:
    root = Path(__file__).resolve().parent
    src = root / "lns_block_solver.cpp"
    exe = root / "lns_block_solver"
    blocks_dir = root / "results" / "blocks_zx"
    out_json = root / "results" / "lns_improvements.json"
    timeout_s = sys.argv[1] if len(sys.argv) >= 2 else "15.0"

    compiler = shutil.which("clang++") or shutil.which("g++")
    if compiler is None:
        print("ERROR: No C++ compiler (clang++/g++) found in PATH.", file=sys.stderr)
        return 1

    if not exe.exists() or src.stat().st_mtime > exe.stat().st_mtime:
        cmd = [compiler, "-std=c++23", "-O3", "-Wall", "-Wextra", str(src), "-o", str(exe)]
        print(f"Compiling: {' '.join(cmd)}")
        subprocess.run(cmd, check=True)

    run_cmd = [str(exe), str(blocks_dir), str(out_json), timeout_s]
    proc = subprocess.run(run_cmd, check=False)
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
