#!/usr/bin/env python3
"""Thin driver to compile (C++23 -O3) and execute ./block_solver.cpp."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path


def main() -> int:
    root = Path(__file__).resolve().parent
    src = root / "block_solver.cpp"
    exe = root / "block_solver"
    blocks_dir = root / "results" / "blocks"
    out_json = root / "results" / "block_improvements.json"

    compiler = shutil.which("clang++") or shutil.which("g++")
    if compiler is None:
        print("ERROR: No C++ compiler (clang++/g++) found in PATH.", file=sys.stderr)
        return 1

    if not exe.exists() or src.stat().st_mtime > exe.stat().st_mtime:
        cmd = [compiler, "-std=c++23", "-O3", "-Wall", "-Wextra", str(src), "-o", str(exe)]
        print(f"Compiling: {' '.join(cmd)}")
        subprocess.run(cmd, check=True)

    run_cmd = [str(exe), str(blocks_dir), str(out_json), "10.0"]
    proc = subprocess.run(run_cmd, check=False)
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
