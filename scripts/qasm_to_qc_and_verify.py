#!/usr/bin/env python3
"""Convert OpenQASM pairs to Feynman .qc format and run formal equivalence checks via `feynver`.

Converts each circuit pair from:
  - circuits/qasm/<name>.qasm
  - results/final_qasm/<name>_*T.qasm
into:
  - _import_tmp/feynver/<name>_orig.qc
  - _import_tmp/feynver/<name>_opt.qc
using PyZX (`to_basic_gates()`) with uniform qubit labels (`q0`, `q1`, ..., `q{n-1}`).

Runs `feynver` on each pair with per-circuit timeouts (120s for gf2^4..8_mult, 300s for qcla_mod_7),
saves stdout/stderr/runtime/status to results/logs/feynver_report.json, and prints a summary table.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path
from typing import Any

import pyzx as zx

ROOT = Path(__file__).resolve().parent.parent
ORIG_DIR = ROOT / "circuits" / "qasm"
FINAL_DIR = ROOT / "results" / "final_qasm"
QC_OUT_DIR = ROOT / "_import_tmp" / "feynver"
REPORT_PATH = ROOT / "results" / "logs" / "feynver_report.json"

FILENAME_RE = re.compile(r"^(?P<name>.+)_(?P<tcount>\d+)T\.qasm$")


def _zphase_to_qc(phase: Fraction, target: str) -> list[str]:
    """Map an exact Clifford+T ZPhase (phase * pi) to Feynman .qc gate lines."""
    frac = Fraction(phase)
    quarter_turns = frac * 4
    if quarter_turns.denominator != 1:
        raise ValueError(f"Non-Clifford+T ZPhase encountered: {frac}*pi on {target}")
    k = int(quarter_turns) % 8
    if k == 0:
        return []
    if k == 1:
        return [f"T {target}"]
    if k == 2:
        return [f"S {target}"]
    if k == 3:
        return [f"S {target}", f"T {target}"]
    if k == 4:
        return [f"Z {target}"]
    if k == 5:
        return [f"Z {target}", f"T {target}"]
    if k == 6:
        return [f"S* {target}"]
    if k == 7:
        return [f"T* {target}"]
    raise ValueError(f"Unexpected ZPhase bucket k={k} for {frac}*pi")


def circuit_to_qc(circ: zx.Circuit) -> str:
    """Convert a PyZX Clifford+T circuit to Feynman .qc format with labels q0..q{n-1}."""
    basic = circ.to_basic_gates()
    n = basic.qubits
    qnames = [f"q{i}" for i in range(n)]

    lines = [
        f".v {' '.join(qnames)}",
        f".i {' '.join(qnames)}",
        f".o {' '.join(qnames)}",
        "BEGIN",
    ]

    for gt in basic.gates:
        name = gt.name
        if isinstance(gt, zx.circuit.gates.ZPhase):
            lines.extend(_zphase_to_qc(gt.phase, f"q{gt.target}"))
        elif name == "HAD":
            lines.append(f"H q{gt.target}")
        elif name == "NOT":
            lines.append(f"X q{gt.target}")
        elif name == "Z":
            lines.append(f"Z q{gt.target}")
        elif name == "S":
            op = "S*" if getattr(gt, "adjoint", False) else "S"
            lines.append(f"{op} q{gt.target}")
        elif name == "T":
            op = "T*" if getattr(gt, "adjoint", False) else "T"
            lines.append(f"{op} q{gt.target}")
        elif name == "CNOT":
            lines.append(f"cnot q{gt.control} q{gt.target}")
        elif name == "CZ":
            lines.append(f"cz q{gt.control} q{gt.target}")
        elif name == "SWAP":
            lines.append(f"swap q{gt.control} q{gt.target}")
        elif name in ("TOF", "Tof", "CCX"):
            lines.append(f"tof q{gt.ctrl1} q{gt.ctrl2} q{gt.target}")
        elif name == "CCZ":
            lines.append(f"ccz q{gt.ctrl1} q{gt.ctrl2} q{gt.target}")
        else:
            raise ValueError(f"Unsupported gate for .qc export: {gt!r} (type={type(gt).__name__})")

    lines.append("END")
    return "\n".join(lines) + "\n"


def locate_feynver(explicit: str | None) -> Path | None:
    """Locate feynver binary via explicit path, PATH, or _tools/feynman build outputs."""
    if explicit:
        p = Path(explicit).expanduser()
        return p if p.is_file() else None
    found = shutil.which("feynver")
    if found:
        return Path(found)
    build_root = ROOT / "_tools" / "feynman"
    if build_root.is_dir():
        for cand in sorted(build_root.rglob("feynver")):
            if cand.is_file() and cand.stat().st_mode & 0o111:
                return cand
    return None


def classify_feynver_output(returncode: int, stdout: str, stderr: str) -> str:
    combined = (stdout + "\n" + stderr).lower()
    if "not equal" in combined or "not identity" in combined or "different" in combined:
        return "FAIL"
    if "equal" in combined and returncode == 0:
        return "PASS"
    if returncode != 0:
        return "FAIL"
    return "INCONCLUSIVE"


def run_feynver_pair(
    feynver_bin: Path,
    name: str,
    orig_qasm: Path,
    opt_qasm: Path,
    expected_t: int,
    timeout_s: float,
) -> dict[str, Any]:
    c_orig = zx.Circuit.load(str(orig_qasm)).to_basic_gates()
    c_opt = zx.Circuit.load(str(opt_qasm)).to_basic_gates()

    if c_orig.qubits != c_opt.qubits:
        raise ValueError(f"Qubit count mismatch for {name}: {c_orig.qubits} != {c_opt.qubits}")
    if c_opt.tcount() != expected_t:
        raise ValueError(f"T-count mismatch for {name}: {c_opt.tcount()} != {expected_t}")

    orig_qc = QC_OUT_DIR / f"{name}_orig.qc"
    opt_qc = QC_OUT_DIR / f"{name}_opt.qc"
    orig_qc.write_text(circuit_to_qc(c_orig), encoding="utf-8")
    opt_qc.write_text(circuit_to_qc(c_opt), encoding="utf-8")

    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            [str(feynver_bin), str(orig_qc), str(opt_qc)],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        elapsed = time.monotonic() - t0
        status = classify_feynver_output(proc.returncode, proc.stdout, proc.stderr)
        return {
            "circuit": name,
            "qubits": c_orig.qubits,
            "orig_t": c_orig.tcount(),
            "final_t": c_opt.tcount(),
            "orig_qc": str(orig_qc.relative_to(ROOT)),
            "opt_qc": str(opt_qc.relative_to(ROOT)),
            "timeout_s": timeout_s,
            "returncode": proc.returncode,
            "runtime_s": round(elapsed, 3),
            "status": status,
            "stdout": proc.stdout.strip(),
            "stderr": proc.stderr.strip(),
        }
    except subprocess.TimeoutExpired as exc:
        elapsed = time.monotonic() - t0
        out = exc.stdout.decode() if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        err = exc.stderr.decode() if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        return {
            "circuit": name,
            "qubits": c_orig.qubits,
            "orig_t": c_orig.tcount(),
            "final_t": c_opt.tcount(),
            "orig_qc": str(orig_qc.relative_to(ROOT)),
            "opt_qc": str(opt_qc.relative_to(ROOT)),
            "timeout_s": timeout_s,
            "returncode": None,
            "runtime_s": round(elapsed, 3),
            "status": "TIMEOUT",
            "stdout": out.strip(),
            "stderr": err.strip(),
        }


def main() -> int:
    parser = argparse.ArgumentParser(description="Export QASM pairs to .qc and formally verify via feynver.")
    parser.add_argument("--feynver", default=None, help="Explicit path to feynver binary.")
    parser.add_argument("--gf-timeout", type=float, default=120.0, help="Per-circuit timeout for gf2^4..8_mult (s).")
    parser.add_argument("--qcla-timeout", type=float, default=300.0, help="Timeout for qcla_mod_7 (s).")
    parser.add_argument("--export-only", action="store_true", help="Convert QASM pairs to .qc without running feynver.")
    args = parser.parse_args()

    files = sorted(FINAL_DIR.glob("*.qasm"))
    if not files:
        print(f"ERROR: No .qasm files found in {FINAL_DIR}", file=sys.stderr, flush=True)
        return 1

    QC_OUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    feynver_bin = None if args.export_only else locate_feynver(args.feynver)
    if not args.export_only and feynver_bin is None:
        print(
            "ERROR: `feynver` binary not found on PATH or under _tools/feynman/.\n"
            "Build it first or pass --feynver /path/to/feynver (or --export-only).",
            file=sys.stderr,
            flush=True,
        )
        return 2

    if feynver_bin is not None:
        print(f"Using feynver: {feynver_bin}", flush=True)

    results: list[dict[str, Any]] = []
    any_fail = False

    for fpath in files:
        m = FILENAME_RE.match(fpath.name)
        if not m:
            print(f"ERROR: Unexpected filename format: {fpath.name}", file=sys.stderr, flush=True)
            return 1
        name = m.group("name")
        expected_t = int(m.group("tcount"))
        orig_path = ORIG_DIR / f"{name}.qasm"
        if not orig_path.is_file():
            print(f"ERROR: Missing reference circuit {orig_path}", file=sys.stderr, flush=True)
            return 1

        if args.export_only:
            c_orig = zx.Circuit.load(str(orig_path)).to_basic_gates()
            c_opt = zx.Circuit.load(str(fpath)).to_basic_gates()
            (QC_OUT_DIR / f"{name}_orig.qc").write_text(circuit_to_qc(c_orig), encoding="utf-8")
            (QC_OUT_DIR / f"{name}_opt.qc").write_text(circuit_to_qc(c_opt), encoding="utf-8")
            print(f"  [EXPORTED] {name}: q={c_orig.qubits}, orig={c_orig.tcount()}T, opt={c_opt.tcount()}T", flush=True)
            continue

        timeout_s = args.qcla_timeout if name == "qcla_mod_7" else args.gf_timeout
        print(f"  [RUN] {name} (timeout={timeout_s:.0f}s)...", flush=True)
        assert feynver_bin is not None
        rec = run_feynver_pair(feynver_bin, name, orig_path, fpath, expected_t, timeout_s)
        results.append(rec)
        summary_msg = rec["stdout"].splitlines()[0] if rec["stdout"] else rec["stderr"].splitlines()[0] if rec["stderr"] else ""
        print(
            f"    -> {rec['status']} ({rec['runtime_s']:.3f}s) {summary_msg}",
            flush=True,
        )
        if rec["status"] == "FAIL":
            any_fail = True

    if args.export_only:
        return 0

    payload = {
        "feynver_bin": str(feynver_bin),
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "results": results,
    }
    REPORT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    headers = ["Circuit", "Q", "Orig_T", "Final_T", "Status", "Runtime_s", "Output"]
    body = [
        [
            r["circuit"],
            str(r["qubits"]),
            str(r["orig_t"]),
            str(r["final_t"]),
            r["status"],
            f"{r['runtime_s']:.3f}",
            (r["stdout"] or r["stderr"]).replace("\n", " | ")[:80],
        ]
        for r in results
    ]
    widths = [len(h) for h in headers]
    for cells in body:
        for i, c in enumerate(cells):
            widths[i] = max(widths[i], len(c))
    left_cols = {0, 4, 6}

    def _fmt(cells: list[str]) -> str:
        return " | ".join(
            c.ljust(widths[i]) if i in left_cols else c.rjust(widths[i])
            for i, c in enumerate(cells)
        )

    print("\n" + _fmt(headers), flush=True)
    print("-+-".join("-" * w for w in widths), flush=True)
    for cells in body:
        print(_fmt(cells), flush=True)
    print(f"\nSaved report -> {REPORT_PATH.relative_to(ROOT)}", flush=True)

    return 1 if any_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
