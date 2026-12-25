#!/usr/bin/env python3
"""Push qcla_mod_7 (214T) and qcla_adder_10 (141T) to convergence, and run 21q SV verification
on gf2^7_mult_scale.qasm (8 basis + 2 random complex superpositions).
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pyzx as zx

from scale_batch import (
    move_a_qz_pbo,
    move_b_adj_qz_pbo_adj,
    sim_statevector_fast,
    verify_result,
)

ROOT = Path(__file__).resolve().parent
ORIG_DIR = ROOT / "circuits" / "qasm"
VERIFIED_DIR = ROOT / "results" / "verified_zx_qasm"
OUT_JSON = ROOT / "results" / "push_qcla.json"

PBO_TIMEOUT_S = 60.0
MAX_ROUNDS = 12
PATIENCE = 2


@dataclass
class QclaRow:
    task: str
    target: str
    q: int
    start_t: int
    best_t: int
    delta: int
    trajectory: str
    verify: str
    min_overlap: str
    max_phase_diff: str
    elapsed_s: float
    saved_path: str


def push_circuit(
    name: str,
    orig_path: Path,
    start_path: Path,
    out_path: Path,
    max_rounds: int = MAX_ROUNDS,
    patience: int = PATIENCE,
    pbo_timeout_s: float = PBO_TIMEOUT_S,
) -> QclaRow:
    t0 = time.monotonic()
    c_orig = zx.Circuit.load(str(orig_path)).to_basic_gates()
    c_best = zx.Circuit.load(str(start_path)).to_basic_gates()
    start_t = c_best.tcount()
    best_t = start_t
    trajectory: list[int] = [start_t]
    no_imp_streak = 0

    print(
        f"\n======================================================================\n"
        f"[Push] {name}: q={c_orig.qubits}, orig_T={c_orig.tcount()}, start={start_t}T "
        f"(max_rounds={max_rounds}, patience={patience}, pbo_timeout={pbo_timeout_s:.0f}s)\n"
        f"======================================================================",
        flush=True,
    )

    for rnd in range(1, max_rounds + 1):
        print(f"  [Round {rnd}/{max_rounds}] current={best_t}T", flush=True)
        round_improved = False

        c_a = move_a_qz_pbo(c_best, pbo_timeout_s=pbo_timeout_s)
        if c_a is not None:
            print(f"    (a) QZ -> PBO: {c_a.tcount()}T", flush=True)
            if c_a.tcount() < best_t:
                c_best = c_a
                best_t = c_a.tcount()
                trajectory.append(best_t)
                round_improved = True
                print(f"    *** IMPROVED via (a): {best_t}T ***", flush=True)
        else:
            print("    (a) QZ -> PBO: NONE", flush=True)

        c_b = move_b_adj_qz_pbo_adj(c_best, pbo_timeout_s=pbo_timeout_s)
        if c_b is not None:
            print(f"    (b) adj -> QZ -> PBO -> adj: {c_b.tcount()}T", flush=True)
            if c_b.tcount() < best_t:
                c_best = c_b
                best_t = c_b.tcount()
                trajectory.append(best_t)
                round_improved = True
                print(f"    *** IMPROVED via (b): {best_t}T ***", flush=True)
        else:
            print("    (b) adj -> QZ -> PBO -> adj: NONE", flush=True)

        if round_improved:
            no_imp_streak = 0
        else:
            no_imp_streak += 1
            print(f"    (no improvement in round {rnd}; streak={no_imp_streak}/{patience})", flush=True)
            if no_imp_streak >= patience:
                print(f"  Stopping early after {patience} consecutive non-improving rounds.", flush=True)
                break

    verify_str = "NO_IMPROVEMENT"
    saved_path = "-"
    if best_t < start_t:
        verify_str, _ok = verify_result(c_orig, c_best)
        if verify_str != "SV_FAIL":
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(c_best.to_qasm(), encoding="utf-8")
            saved_path = str(out_path.relative_to(ROOT))
            print(f"  [SAVED] {saved_path} ({best_t}T, delta={best_t - start_t:+d}, {verify_str})", flush=True)
        else:
            print(f"  [NOT SAVED] Verification failed for {name}", flush=True)

    elapsed = time.monotonic() - t0
    traj_str = " -> ".join(map(str, trajectory))
    print(f"  [DONE] {name}: {traj_str} | delta={best_t - start_t:+d} | {verify_str} | {elapsed:.2f}s", flush=True)

    return QclaRow(
        task="QCLA_DEEP",
        target=name,
        q=c_orig.qubits,
        start_t=start_t,
        best_t=best_t,
        delta=best_t - start_t,
        trajectory=traj_str,
        verify=verify_str,
        min_overlap="-",
        max_phase_diff="-",
        elapsed_s=elapsed,
        saved_path=saved_path,
    )


def verify_gf2_7_sv21() -> QclaRow:
    """Verify gf2^7_mult_scale.qasm (21q) on 8 basis states + 2 random complex superpositions."""
    orig_path = ORIG_DIR / "gf2^7_mult.qasm"
    opt_path = VERIFIED_DIR / "gf2^7_mult_scale.qasm"
    t0 = time.monotonic()

    c_orig = zx.Circuit.load(str(orig_path)).to_basic_gates()
    c_opt = zx.Circuit.load(str(opt_path)).to_basic_gates()
    n = c_orig.qubits

    print(
        f"\n======================================================================\n"
        f"[SV Verify 21q] {opt_path.name} ({c_opt.tcount()}T) vs {orig_path.name} ({c_orig.tcount()}T)\n"
        f"  8 computational basis states + 2 random complex superpositions (~32 MB/state)\n"
        f"======================================================================",
        flush=True,
    )

    rng = np.random.default_rng(20261222)
    basis_inputs: list[list[int]] = [
        [0] * n,
        [1] * n,
        [1] + [0] * (n - 1),
        [0] * (n - 1) + [1],
        [0] * (n // 2) + [1] + [0] * (n - n // 2 - 1),
    ]
    while len(basis_inputs) < 8:
        basis_inputs.append(rng.integers(0, 2, size=n).tolist())

    overlaps: list[float] = []
    phases: list[float] = []

    for i, bs in enumerate(basis_inputs, start=1):
        ts = time.monotonic()
        sv = np.zeros(1 << n, dtype=np.complex128)
        idx = 0
        for q, b in enumerate(bs):
            if b:
                idx |= 1 << (n - 1 - q)
        sv[idx] = 1.0
        s1 = sim_statevector_fast(c_orig, sv)
        s2 = sim_statevector_fast(c_opt, sv)
        z = complex(np.vdot(s1, s2))
        ov = abs(z)
        ph = float(np.angle(z))
        overlaps.append(ov)
        phases.append(ph)
        del sv, s1, s2
        print(f"  [Basis {i}/8] overlap={ov:.15f}, phase={ph:+.6f} rad ({time.monotonic() - ts:.2f}s)", flush=True)

    for i in range(1, 3):
        ts = time.monotonic()
        psi = rng.normal(size=1 << n) + 1j * rng.normal(size=1 << n)
        psi /= np.linalg.norm(psi)
        s1 = sim_statevector_fast(c_orig, psi)
        s2 = sim_statevector_fast(c_opt, psi)
        z = complex(np.vdot(s1, s2))
        ov = abs(z)
        ph = float(np.angle(z))
        overlaps.append(ov)
        phases.append(ph)
        del psi, s1, s2
        print(f"  [Random {i}/2] overlap={ov:.15f}, phase={ph:+.6f} rad ({time.monotonic() - ts:.2f}s)", flush=True)

    min_ov = min(overlaps)
    ref_phase = phases[-1]
    max_phase_diff = max(
        abs((p - ref_phase + np.pi) % (2 * np.pi) - np.pi) for p in phases
    )
    ok = min_ov > (1.0 - 1e-10) and max_phase_diff < 1e-8
    ver_str = "SV_PASS(10)" if ok else "SV_FAIL"
    elapsed = time.monotonic() - t0
    print(
        f"  -> {ver_str}: min_ov={min_ov:.15f}, max_phase_diff={max_phase_diff:.2e} ({elapsed:.2f}s)",
        flush=True,
    )

    return QclaRow(
        task="SV_21Q",
        target="gf2^7_mult_scale.qasm",
        q=n,
        start_t=c_orig.tcount(),
        best_t=c_opt.tcount(),
        delta=c_opt.tcount() - c_orig.tcount(),
        trajectory=f"{c_orig.tcount()} -> {c_opt.tcount()}",
        verify=ver_str,
        min_overlap=f"{min_ov:.15f}",
        max_phase_diff=f"{max_phase_diff:.2e}",
        elapsed_s=elapsed,
        saved_path=str(opt_path.relative_to(ROOT)),
    )


def print_table(rows: list[QclaRow]) -> None:
    headers = [
        "Task",
        "Target",
        "Q",
        "Start_T",
        "Best_T",
        "Delta",
        "Trajectory",
        "Verify",
        "Min_Overlap",
        "Elapsed_s",
        "Saved_Path",
    ]
    body = [
        [
            r.task,
            r.target,
            str(r.q),
            str(r.start_t),
            str(r.best_t),
            f"{r.delta:+d}",
            r.trajectory,
            r.verify,
            r.min_overlap,
            f"{r.elapsed_s:.2f}",
            r.saved_path,
        ]
        for r in rows
    ]
    widths = [len(h) for h in headers]
    for cells in body:
        for i, cell in enumerate(cells):
            widths[i] = max(widths[i], len(cell))
    left_cols = {0, 1, 6, 7, 10}

    def _fmt(cells: list[str]) -> str:
        return " | ".join(
            cell.ljust(widths[i]) if i in left_cols else cell.rjust(widths[i])
            for i, cell in enumerate(cells)
        )

    print("\n" + _fmt(headers), flush=True)
    print("-+-".join("-" * w for w in widths), flush=True)
    for cells in body:
        print(_fmt(cells), flush=True)
    print(flush=True)


def main() -> int:
    t_all = time.monotonic()
    rows: list[QclaRow] = []

    # First run 21q SV verification on gf2^7_mult_scale.qasm (fast concrete feedback!)
    rows.append(verify_gf2_7_sv21())

    rows.append(
        push_circuit(
            name="qcla_mod_7.qasm",
            orig_path=ORIG_DIR / "qcla_mod_7.qasm",
            start_path=VERIFIED_DIR / "qcla_mod_7_scale.qasm",
            out_path=VERIFIED_DIR / "qcla_mod_7_deep.qasm",
        )
    )

    rows.append(
        push_circuit(
            name="qcla_adder_10.qasm",
            orig_path=ORIG_DIR / "qcla_adder_10.qasm",
            start_path=VERIFIED_DIR / "qcla_adder_10_scale.qasm",
            out_path=VERIFIED_DIR / "qcla_adder_10_deep.qasm",
        )
    )

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps([asdict(r) for r in rows], indent=2), encoding="utf-8")
    print_table(rows)
    print(f"Saved JSON -> {OUT_JSON.relative_to(ROOT)} | Total elapsed: {time.monotonic() - t_all:.2f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
