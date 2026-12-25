#!/usr/bin/env python3
"""Verify V3 gf2^4_mult (52T), perturb/LNS-attack 56T gf2^4_mult, and audit gf2^5_mult blocks."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyzx as zx
from pyzx import todd
from pyzx.linalg import Mat2
import quizx  # type: ignore[import-not-found]

from apply_lns_gf2_4 import (
    OpTimeoutError,
    cleanup_portfolio,
    decompose_greedy_segments,
    run_with_alarm,
    synthesize_replacement_block,
    verify_full_12q,
)
from extract_zx_blocks import extract_greedy_circuit_blocks
from opt_v3 import optimize_fixpoint


def _dummy_block(block_index: int) -> dict[str, Any]:
    return {
        "block_index": block_index,
        "source": "dummy",
        "qubits_used": [0],
        "n_qubits": 1,
        "num_t_gates": 1,
        "num_parity_cols": 1,
        "rank": 1,
        "parity_matrix_rows": [[1]],
        "parity_matrix_cols": [[1]],
    }


def run_lns_on_single_block(
    solver_exe: Path,
    qubits_used: list[int],
    cols: list[list[int]],
    source: str,
    timeout_s: float = 3.0,
) -> dict[str, Any] | None:
    """Invoke unmodified ./lns_block_solver on a single block using a temp slot directory."""
    n = len(qubits_used)
    m = len(cols)
    if m < 6 or m > 62 or n == 0:
        return None
    rows = [[cols[j][i] for j in range(m)] for i in range(n)]
    r = Mat2([row[:] for row in rows]).rank()
    if r == 0 or r > 13 or m <= r:
        return None

    target_blk = {
        "block_index": 2,
        "source": source,
        "qubits_used": qubits_used,
        "n_qubits": n,
        "num_t_gates": m,
        "num_parity_cols": m,
        "rank": r,
        "parity_matrix_rows": rows,
        "parity_matrix_cols": cols,
    }

    with tempfile.TemporaryDirectory() as tmpdir:
        td = Path(tmpdir)
        (td / "gf2^4_mult.json").write_text(
            json.dumps({"circuit": "__dummy_a", "blocks": [_dummy_block(0), _dummy_block(1)]}),
            encoding="utf-8",
        )
        (td / "gf2^4_mult_orig.json").write_text(
            json.dumps({"circuit": "target", "blocks": [target_blk, _dummy_block(5)]}),
            encoding="utf-8",
        )
        (td / "csum_mux_9.json").write_text(
            json.dumps({"circuit": "__dummy_b", "blocks": [_dummy_block(0), _dummy_block(3)]}),
            encoding="utf-8",
        )
        out_json = td / "out.json"
        proc = subprocess.run(
            [str(solver_exe), str(td), str(out_json), f"{timeout_s:.1f}"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            print(proc.stderr, file=sys.stderr)
            return None
        data = json.loads(out_json.read_text(encoding="utf-8"))
        for imp in data.get("improvements", []):
            if imp["circuit"] == "target" and imp["block_index"] == 2 and imp.get("sig_verified"):
                return imp
    return None


def quizx_simp_extract(circ: zx.Circuit) -> zx.Circuit | None:
    try:
        g = circ.to_basic_gates().to_graph(backend="quizx-vec")
        quizx.full_simp(g)
        return quizx.extract_circuit(g).to_basic_gates()
    except Exception:
        return None


def run_2a_adjoint_pipeline(c_start: zx.Circuit, pbo_timeout_s: float = 20.0) -> list[tuple[str, zx.Circuit]]:
    """(a) c.adjoint() -> basic_opt -> QuiZX full_simp -> extract -> phase_block_optimize -> adjoint()."""
    cands: list[tuple[str, zx.Circuit]] = []
    c_adj = zx.optimize.basic_optimization(c_start.adjoint().to_basic_gates()).to_basic_gates()
    c_qz = quizx_simp_extract(c_adj)
    if c_qz is None:
        return cands
    cands.append(("2a_adj_qz", c_qz.adjoint().to_basic_gates()))

    try:
        c_pbo = run_with_alarm(
            pbo_timeout_s, zx.optimize.phase_block_optimize, c_qz.to_basic_gates()
        ).to_basic_gates()
        c_out = c_pbo.adjoint().to_basic_gates()
        cands.append(("2a_adj_qz_pbo_adj", c_out))
        c_clean = cleanup_portfolio(c_out)
        cands.append(("2a_adj_qz_pbo_adj_clean", c_clean))
    except (OpTimeoutError, Exception) as exc:
        print(f"  [2a] phase_block_optimize stopped: {type(exc).__name__}: {exc}")

    return cands


def run_2b_teleport_lns(
    c_start: zx.Circuit,
    solver_exe: Path,
    timeout_s: float = 3.0,
) -> list[tuple[str, zx.Circuit]]:
    """(b) QuiZX full_simp -> extract -> teleport_reduce -> greedy_had_commute -> LNS (r<=13, m>r, m>=6)."""
    cands: list[tuple[str, zx.Circuit]] = []
    c_qz = quizx_simp_extract(c_start)
    if c_qz is None:
        return cands
    cands.append(("2b_qz", c_qz))

    try:
        g_tr = zx.simplify.teleport_reduce(
            zx.optimize.basic_optimization(c_qz.to_basic_gates()).to_graph()
        )
        c_tr = zx.Circuit.from_graph(g_tr).to_basic_gates()
    except Exception as exc:
        print(f"  [2b] teleport_reduce failed: {type(exc).__name__}: {exc}")
        return cands
    cands.append(("2b_qz_tr", c_tr))

    n_qubits, segments, corr = decompose_greedy_segments(c_tr)
    improved_any = False
    new_all_gates: list[zx.circuit.gates.Gate] = []

    for s_idx, (blk, hads) in enumerate(segments):
        if blk:
            raw_t = sum(g.tcount() for g in blk if hasattr(g, "tcount"))
            if raw_t >= 4:
                pp, _ = todd.phase_gates_to_poly(blk, n_qubits)
                mt = pp.to_par_matrix().transpose()
                todd.remove_trivial_cols(mt)
                P = mt.transpose()
                active = [i for i in range(n_qubits) if any(P.data[i])]
                cols = [[P.data[i][j] for i in active] for j in range(P.cols())]
                r = Mat2([row[:] for row in P.data]).rank() if cols else 0
                print(f"  [2b] seg {s_idx}: raw_T={raw_t}, m={len(cols)}, r={r}")
                if len(cols) <= r or len(cols) < 6:
                    print(f"    -> skip (trivial/small: m={len(cols)}, r={r})")
                elif solver_exe.exists() and 1 <= r <= 13 and len(cols) <= 62:
                    imp = run_lns_on_single_block(
                        solver_exe, active, cols, "2b_qz_tr_greedy", timeout_s=timeout_s
                    )
                    if imp is not None and imp["saved"] > 0:
                        rep_gates, mod8_ok, _n_cliff = synthesize_replacement_block(
                            blk, n_qubits, active, imp["new_parity_cols"]
                        )
                        if mod8_ok:
                            print(
                                f"    -> LNS improved seg {s_idx}: {imp['orig_m']} -> {imp['best_m']} "
                                f"(saved {imp['saved']})"
                            )
                            new_all_gates.extend(rep_gates)
                            new_all_gates.extend(hads)
                            improved_any = True
                            continue
        new_all_gates.extend(blk)
        new_all_gates.extend(hads)

    if improved_any:
        new_all_gates.extend(corr)
        c_lns = zx.Circuit(n_qubits)
        c_lns.gates = new_all_gates
        cands.append(("2b_qz_tr_lns_raw", c_lns))
        cands.append(("2b_qz_tr_lns_clean", cleanup_portfolio(c_lns)))

    return cands


@dataclass
class SummaryRow:
    method: str
    t_count: int
    delta_vs_56: int
    sv_verify: str
    min_overlap: str
    saved_path: str
    circ: zx.Circuit
    verified: bool


def audit_gf2_5_blocks() -> None:
    print("\n=== Task 3: gf2^5_mult.qasm Hadamard-Commuted Block Audit ===")
    sources = [
        ("best_qasm(115T)", Path("results/best_qasm/gf2^5_mult.qasm")),
        ("orig(175T)", Path("circuits/qasm/gf2^5_mult.qasm")),
    ]
    for label, path in sources:
        if not path.is_file():
            print(f"  [SKIP] Missing {path}")
            continue
        c = zx.Circuit.load(str(path)).to_basic_gates()
        print(f"  {label} — {path} (q={c.qubits}, T={c.tcount()}):")

        all_blocks: list[tuple[int, int, int, str]] = []
        bidx = 0
        for tgts, cols, src, _raw_t in extract_greedy_circuit_blocks(c, "greedy_had_commute"):
            m = len(cols)
            r = Mat2([[cols[j][i] for j in range(m)] for i in range(len(tgts))]).rank()
            all_blocks.append((bidx, r, m, src))
            bidx += 1

        try:
            c_tr = zx.Circuit.from_graph(
                zx.simplify.teleport_reduce(
                    zx.optimize.basic_optimization(c).to_graph()
                )
            ).to_basic_gates()
            for tgts, cols, src, _raw_t in extract_greedy_circuit_blocks(
                c_tr, "teleport_greedy_had_commute"
            ):
                m = len(cols)
                r = Mat2([[cols[j][i] for j in range(m)] for i in range(len(tgts))]).rank()
                all_blocks.append((bidx, r, m, src))
                bidx += 1
        except Exception as exc:
            print(f"    [teleport_reduce err] {type(exc).__name__}: {exc}")

        if not all_blocks:
            print("    (no blocks with >= 4 T-gates)")
        for bidx, r, m, src in all_blocks:
            fit_r = "r<=13" if r <= 13 else "r>13"
            fit_m = "m<=62" if m <= 62 else "m>62"
            print(f"    (block_index={bidx}, r={r}, m={m}, source='{src}') [{fit_r}, {fit_m}]")


def main() -> int:
    orig_path = Path("circuits/qasm/gf2^4_mult.qasm")
    lns56_path = Path("results/verified_zx_qasm/gf2^4_mult.qasm")
    best_out_path = Path("results/verified_zx_qasm/gf2^4_mult_best.qasm")
    solver_exe = Path("lns_block_solver").resolve()

    c_orig = zx.Circuit.load(str(orig_path)).to_basic_gates()
    print(f"Loaded original {orig_path}: q={c_orig.qubits}, T={c_orig.tcount()}")
    print(f"lns_block_solver available: {solver_exe.exists()} ({solver_exe})")

    if lns56_path.is_file():
        c_56 = zx.Circuit.load(str(lns56_path)).to_basic_gates()
        print(f"Loaded LNS baseline {lns56_path}: T={c_56.tcount()}")
    else:
        print(f"[WARN] {lns56_path} not found; falling back to results/best_qasm/gf2^4_mult.qasm")
        c_56 = zx.Circuit.load("results/best_qasm/gf2^4_mult.qasm").to_basic_gates()
    base_t = c_56.tcount()

    rows: list[SummaryRow] = []

    def _record(method: str, circ: zx.Circuit) -> None:
        t = circ.tcount()
        if t <= base_t:
            ok, min_ov, max_pd = verify_full_12q(c_orig, circ)
            sv_str = "SV_PASS(21)" if ok else "SV_FAIL"
            ov_str = f"{min_ov:.15f}"
            print(f"  [{method}] T={t} (delta={t-base_t:+d}), {sv_str}, min_ov={ov_str}, max_pd={max_pd:.2e}")
        else:
            ok, sv_str, ov_str = False, "SKIP(>base)", "-"
        rows.append(
            SummaryRow(
                method=method,
                t_count=t,
                delta_vs_56=t - base_t,
                sv_verify=sv_str,
                min_overlap=ov_str,
                saved_path="-",
                circ=circ,
                verified=ok,
            )
        )

    # Record baseline 56T
    _record("LNS_56T_base", c_56)

    # Task 1: Reproduce and verify V3 best gf2^4_mult (52T)
    print("\n=== Task 1: Reproduce & Verify V3 gf2^4_mult (target 52T) ===")
    c_v3, traj, v3_s = optimize_fixpoint(c_orig, max_rounds=4, circuit_timeout_s=60.0)
    print(f"  V3 trajectory: {' -> '.join(map(str, traj))} ({v3_s:.2f}s)")
    _record("V3_fixpoint", c_v3)

    # Task 2a: Adjoint + QuiZX + PBO + Adjoint starting from 56T
    print(f"\n=== Task 2a: Adjoint Perturbation from {base_t}T ===")
    for label, cand in run_2a_adjoint_pipeline(c_56, pbo_timeout_s=20.0):
        _record(label, cand)

    # Task 2b: QuiZX -> teleport_reduce -> greedy_had_commute -> LNS (r <= 13)
    print(f"\n=== Task 2b: Teleport + Greedy + LNS from {base_t}T ===")
    for label, cand in run_2b_teleport_lns(c_56, solver_exe=solver_exe, timeout_s=3.0):
        _record(label, cand)

    # Save verified winner strictly < base_t (56T) to results/verified_zx_qasm/gf2^4_mult_best.qasm
    verified_better = [r for r in rows if r.verified and r.t_count < base_t]
    if verified_better:
        winner = min(verified_better, key=lambda r: r.t_count)
        best_out_path.parent.mkdir(parents=True, exist_ok=True)
        best_out_path.write_text(winner.circ.to_qasm(), encoding="utf-8")
        winner.saved_path = str(best_out_path)
        print(f"\nSaved verified best gf2^4_mult ({winner.t_count}T, {winner.method}) -> {best_out_path}")

    # Summary table
    rows.sort(key=lambda r: (r.t_count, 0 if r.verified else 1))
    headers = ["Method", "T_Count", "Delta_vs_56T", "SV_Verify", "Min_Overlap", "Saved_Path"]
    body = [
        [
            r.method,
            str(r.t_count),
            f"{r.delta_vs_56:+d}",
            r.sv_verify,
            r.min_overlap,
            r.saved_path,
        ]
        for r in rows
    ]
    widths = [len(h) for h in headers]
    for cells in body:
        for i, cell in enumerate(cells):
            widths[i] = max(widths[i], len(cell))

    def _fmt(cells: list[str]) -> str:
        return " | ".join(
            cell.ljust(widths[i]) if i in (0, 3, 5) else cell.rjust(widths[i])
            for i, cell in enumerate(cells)
        )

    print()
    print(_fmt(headers))
    print("-+-".join("-" * w for w in widths))
    for cells in body:
        print(_fmt(cells))

    # Task 3: gf2^5_mult block audit
    audit_gf2_5_blocks()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
