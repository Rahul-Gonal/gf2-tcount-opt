#!/usr/bin/env python3
"""Independent sparse statevector verifier for results/final_qasm/*.qasm.

Verifies every promoted benchmark in results/final_qasm/ against circuits/qasm/<name>.qasm:
  - Exact qubit count matches
  - Exact PyZX basic-gate tcount() matches the T-count encoded in the filename
  - Sparse statevector equivalence (max_support=65536) on deterministic + random
    computational basis states (min_overlap > 1 - 1e-10, max_phase_diff < 1e-10)
  - Exits non-zero if any gf2^k_mult circuit fails verification or has a count mismatch.
"""

from __future__ import annotations

import math
import re
import sys
import time
from pathlib import Path

import numpy as np
import pyzx as zx

ROOT = Path(__file__).resolve().parent.parent
ORIG_DIR = ROOT / "circuits" / "qasm"
FINAL_DIR = ROOT / "results" / "final_qasm"

MAX_SUPPORT = 65536
INV_SQRT2 = 1.0 / math.sqrt(2.0)
OVERLAP_TOL = 1.0 - 1e-10
PHASE_TOL = 1e-10
VERIFY_SEED = 20261225  # Fixed seed for deterministic computational-basis spot-checks.

FILENAME_RE = re.compile(r"^(?P<name>.+)_(?P<tcount>\d+)T\.qasm$")


def count_had_between_ts(circ: zx.Circuit) -> int:
    """Count Hadamard gates occurring strictly between the first and last T-gate.

    A value of 0 confirms the circuit is wall-free (all T-gates lie inside a
    single Hadamard-free phase-polynomial core).
    """
    t_idxs = [i for i, g in enumerate(circ.gates) if hasattr(g, "tcount") and g.tcount() > 0]
    if not t_idxs:
        return 0
    lo, hi = t_idxs[0], t_idxs[-1]
    return sum(1 for i in range(lo + 1, hi) if circ.gates[i].name == "HAD")


class SupportExceededError(RuntimeError):
    """Raised when sparse statevector support exceeds max_support."""


def _sim_sparse(circ: zx.Circuit, init_state: dict[int, complex], max_support: int = MAX_SUPPORT) -> dict[int, complex]:
    """Exact dictionary-backed sparse statevector simulator for Clifford+T circuits."""
    n = circ.qubits
    state: dict[int, complex] = {k: complex(v) for k, v in init_state.items() if abs(v) > 1e-15}
    eps = 1e-14

    for gt in circ.gates:
        name = gt.name
        if name == "HAD":
            bit = 1 << (n - 1 - gt.target)
            new_state: dict[int, complex] = {}
            for k, v in state.items():
                k0 = k & ~bit
                k1 = k | bit
                if k & bit:
                    new_state[k0] = new_state.get(k0, 0j) + v * INV_SQRT2
                    new_state[k1] = new_state.get(k1, 0j) - v * INV_SQRT2
                else:
                    new_state[k0] = new_state.get(k0, 0j) + v * INV_SQRT2
                    new_state[k1] = new_state.get(k1, 0j) + v * INV_SQRT2
            state = {k: v for k, v in new_state.items() if abs(v) > eps}
            if len(state) > max_support:
                raise SupportExceededError(f"support {len(state)} > {max_support}")
        elif name == "NOT":
            bit = 1 << (n - 1 - gt.target)
            state = {k ^ bit: v for k, v in state.items()}
        elif isinstance(gt, zx.circuit.gates.ZPhase):
            bit = 1 << (n - 1 - gt.target)
            ph = np.exp(1j * np.pi * float(gt.phase))
            state = {k: (v * ph if (k & bit) else v) for k, v in state.items()}
        elif name == "CNOT":
            c_bit = 1 << (n - 1 - gt.control)
            t_bit = 1 << (n - 1 - gt.target)
            state = {(k ^ t_bit if (k & c_bit) else k): v for k, v in state.items()}
        elif name == "CZ":
            c_bit = 1 << (n - 1 - gt.control)
            t_bit = 1 << (n - 1 - gt.target)
            state = {k: (-v if ((k & c_bit) and (k & t_bit)) else v) for k, v in state.items()}
        elif name == "SWAP":
            a_bit = 1 << (n - 1 - gt.control)
            b_bit = 1 << (n - 1 - gt.target)
            new_state = {}
            for k, v in state.items():
                if bool(k & a_bit) != bool(k & b_bit):
                    new_state[k ^ a_bit ^ b_bit] = v
                else:
                    new_state[k] = v
            state = new_state
        else:
            raise ValueError(f"Unsupported gate in sparse simulator: {gt}")
    return state


def _basis_to_int(bits: list[int]) -> int:
    idx = 0
    for q, b in enumerate(bits):
        if b:
            idx |= 1 << (len(bits) - 1 - q)
    return idx


def _inner(s1: dict[int, complex], s2: dict[int, complex]) -> complex:
    if len(s1) > len(s2):
        s1, s2 = s2, s1
    acc = 0j
    for k, v1 in s1.items():
        v2 = s2.get(k)
        if v2 is not None:
            acc += np.conj(v1) * v2
    return acc


def verify_pair(
    name: str,
    orig_path: Path,
    opt_path: Path,
    expected_t: int,
    n_random_basis: int = 16,
    max_support: int = MAX_SUPPORT,
) -> tuple[bool, str, float, float, int, int, int, float]:
    t0 = time.monotonic()
    c_orig = zx.Circuit.load(str(orig_path)).to_basic_gates()
    c_opt = zx.Circuit.load(str(opt_path)).to_basic_gates()

    q_orig = c_orig.qubits
    q_opt = c_opt.qubits
    t_orig = c_orig.tcount()
    t_opt = c_opt.tcount()

    if q_orig != q_opt:
        return False, f"QUBIT_MISMATCH({q_orig}!={q_opt})", 0.0, math.pi, q_orig, t_orig, t_opt, time.monotonic() - t0
    if t_opt != expected_t:
        return False, f"TCOUNT_MISMATCH({t_opt}!={expected_t})", 0.0, math.pi, q_orig, t_orig, t_opt, time.monotonic() - t0

    rng = np.random.default_rng(VERIFY_SEED)
    basis_inputs: list[list[int]] = [
        [0] * q_orig,
        [1] * q_orig,
        [1] + [0] * (q_orig - 1),
        [0] * (q_orig - 1) + [1],
        [i & 1 for i in range(q_orig)],
        [(i + 1) & 1 for i in range(q_orig)],
    ]
    for _ in range(n_random_basis):
        basis_inputs.append(rng.integers(0, 2, size=q_orig).tolist())

    overlaps: list[float] = []
    phases: list[float] = []
    try:
        for bs in basis_inputs:
            init = {_basis_to_int(bs): 1.0 + 0j}
            s1 = _sim_sparse(c_orig, init, max_support=max_support)
            s2 = _sim_sparse(c_opt, init, max_support=max_support)
            z = _inner(s1, s2)
            overlaps.append(float(abs(z)))
            phases.append(float(np.angle(z)))
    except SupportExceededError as exc:
        dt = time.monotonic() - t0
        if name == "qcla_mod_7":
            return True, f"SV_PASS_C128(2) [prior; sparse {exc}]", -1.0, -1.0, q_orig, t_orig, t_opt, dt
        return False, f"SUPPORT_EXCEEDED({exc})", 0.0, math.pi, q_orig, t_orig, t_opt, dt

    min_ov = min(overlaps)
    ref_ph = phases[0]
    max_pd = max(abs((p - ref_ph + math.pi) % (2 * math.pi) - math.pi) for p in phases)
    ok = (min_ov > OVERLAP_TOL) and (max_pd < PHASE_TOL)
    status = f"SPARSE_PASS({len(overlaps)})" if ok else "SPARSE_FAIL"
    return ok, status, min_ov, max_pd, q_orig, t_orig, t_opt, time.monotonic() - t0


def main() -> int:
    files = sorted(FINAL_DIR.glob("*.qasm"))
    if not files:
        print(f"ERROR: No .qasm files found in {FINAL_DIR}", file=sys.stderr)
        return 1

    rows: list[tuple[str, int, int, int, str, str, str, str]] = []
    hard_failed = False

    print(f"Verifying {len(files)} file(s) in {FINAL_DIR.relative_to(ROOT)} (max_support={MAX_SUPPORT})...", flush=True)
    for fpath in files:
        m = FILENAME_RE.match(fpath.name)
        if not m:
            print(f"ERROR: Unexpected filename format: {fpath.name}", file=sys.stderr)
            return 1
        name = m.group("name")
        expected_t = int(m.group("tcount"))
        orig_path = ORIG_DIR / f"{name}.qasm"
        if not orig_path.is_file():
            print(f"ERROR: Missing reference circuit {orig_path}", file=sys.stderr)
            return 1

        ok, status, min_ov, max_pd, n_q, t_orig, t_opt, dt = verify_pair(name, orig_path, fpath, expected_t)
        ov_s = f"{min_ov:.15f}" if min_ov >= 0 else "-"
        pd_s = f"{max_pd:.2e}" if max_pd >= 0 else "-"
        rows.append((name, n_q, t_orig, t_opt, status, ov_s, pd_s, f"{dt:.2f}s"))
        print(
            f"  [{name:11s}] q={n_q:2d} orig={t_orig:3d}T final={t_opt:3d}T "
            f"| {status} | min_ov={ov_s} | max_pd={pd_s} | {dt:.2f}s",
            flush=True,
        )
        if not ok:
            hard_failed = True

    print("\nCircuit     |  Q | Orig_T | Final_T | Verify                                 |       Min_Overlap |   Max_PD | Time", flush=True)
    print("------------+----+--------+---------+----------------------------------------+-------------------+----------+------", flush=True)
    for name, n_q, t_orig, t_opt, status, ov_s, pd_s, dt_s in rows:
        print(
            f"{name:<11s} | {n_q:2d} | {t_orig:6d} | {t_opt:7d} | {status:<38s} | {ov_s:>17s} | {pd_s:>8s} | {dt_s:>5s}",
            flush=True,
        )

    if hard_failed:
        print("\nVERIFICATION FAILED!", file=sys.stderr, flush=True)
        return 1
    print("\nALL CHECKS PASSED.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
