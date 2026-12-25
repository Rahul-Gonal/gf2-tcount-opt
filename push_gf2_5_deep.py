#!/usr/bin/env python3
"""Iterative deepening push for gf2^5_mult (89T) and gf2^4_mult (50T)."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyzx as zx
from pyzx.linalg import Mat2

from apply_lns_gf2_4 import (
    OpTimeoutError,
    block_parity_cols,
    decompose_greedy_segments,
    run_with_alarm,
    synthesize_replacement_block,
    verify_full_12q,
)
from push_gf2_mult import _dummy_block, quizx_simp_extract

ROOT = Path(__file__).resolve().parent


def safe_pbo(circ: zx.Circuit, timeout_s: float) -> zx.Circuit | None:
    try:
        return run_with_alarm(
            timeout_s, zx.optimize.phase_block_optimize, circ.to_basic_gates()
        ).to_basic_gates()
    except (OpTimeoutError, Exception) as exc:
        print(f"    [PBO stopped] {type(exc).__name__}: {exc}", flush=True)
        return None


def move_a_qz_pbo(circ: zx.Circuit, pbo_timeout_s: float) -> zx.Circuit | None:
    """(a) QuiZX full_simp -> extract -> phase_block_optimize."""
    c_qz = quizx_simp_extract(circ)
    if c_qz is None:
        return None
    c_pbo = safe_pbo(c_qz, timeout_s=pbo_timeout_s)
    if c_pbo is not None and c_pbo.tcount() < c_qz.tcount():
        return c_pbo
    return c_qz


def move_b_adj_qz_pbo_adj(circ: zx.Circuit, pbo_timeout_s: float) -> zx.Circuit | None:
    """(b) c.adjoint() -> QuiZX full_simp -> extract -> phase_block_optimize -> adjoint()."""
    c_adj = circ.adjoint().to_basic_gates()
    c_qz = quizx_simp_extract(c_adj)
    if c_qz is None:
        return None
    c_pbo = safe_pbo(c_qz, timeout_s=pbo_timeout_s)
    c_mid = c_pbo if (c_pbo is not None and c_pbo.tcount() < c_qz.tcount()) else c_qz
    return c_mid.adjoint().to_basic_gates()


def run_lns_block(
    solver_exe: Path,
    qubits_used: list[int],
    cols: list[list[int]],
    source: str,
    budget_s: float = 20.0,
    hard_timeout_s: float = 28.0,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Run ./lns_block_solver on one block via temporary slot directory."""
    n = len(qubits_used)
    m = len(cols)
    if n == 0 or m < 12 or m > 62:
        return None, None
    rows = [[cols[j][i] for j in range(m)] for i in range(n)]
    r = Mat2([row[:] for row in rows]).rank()
    if r == 0 or r > 13 or m <= r:
        return None, None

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
        try:
            proc = subprocess.run(
                [str(solver_exe), str(td), str(out_json), f"{budget_s:.1f}"],
                capture_output=True,
                text=True,
                timeout=hard_timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired:
            print(
                f"      [HARD_TIMEOUT] lns_block_solver exceeded {hard_timeout_s:.1f}s "
                f"(r={r}, m={m}); keeping original block.",
                flush=True,
            )
            return None, None

        if proc.returncode != 0:
            print(
                f"      [LNS ERR] exit={proc.returncode}: {proc.stderr.strip()}",
                file=sys.stderr,
                flush=True,
            )
            return None, None

        data = json.loads(out_json.read_text(encoding="utf-8"))
        imp = next(
            (x for x in data.get("improvements", []) if x["circuit"] == "target" and x["block_index"] == 2),
            None,
        )
        summ = next(
            (x for x in data.get("summary", []) if x["circuit"] == "target" and x["block_index"] == 2),
            None,
        )
        return imp, summ


def move_c_teleport_lns_qz(
    circ: zx.Circuit,
    solver_exe: Path,
    lns_cache: dict[
        tuple[int, int, tuple[tuple[int, ...], ...]],
        tuple[dict[str, Any] | None, dict[str, Any] | None],
    ],
    budget_s: float = 20.0,
    hard_timeout_s: float = 28.0,
) -> zx.Circuit | None:
    """(c) teleport_reduce -> greedy_had_commute -> LNS (r<=13, m>r, m>=12) -> splice -> QuiZX."""
    if not solver_exe.exists():
        print("    [move c] lns_block_solver missing; skipping.", flush=True)
        return None
    try:
        g_tr = zx.simplify.teleport_reduce(
            zx.optimize.basic_optimization(circ.to_basic_gates()).to_graph()
        )
        c_tr = zx.Circuit.from_graph(g_tr).to_basic_gates()
    except Exception as exc:
        print(f"    [move c] teleport_reduce err: {type(exc).__name__}: {exc}", flush=True)
        return None

    n_qubits, segments, corr = decompose_greedy_segments(c_tr)
    out_gates: list[zx.circuit.gates.Gate] = []
    improved_any = False

    for s_idx, (blk, hads) in enumerate(segments):
        replaced = False
        if blk:
            raw_t = sum(g.tcount() for g in blk if hasattr(g, "tcount"))
            if raw_t >= 4:
                active, cols = block_parity_cols(blk, n_qubits)
                m = len(cols)
                if m > 0:
                    rows = [[cols[j][i] for j in range(m)] for i in range(len(active))]
                    r = Mat2([row[:] for row in rows]).rank()
                    if r <= 13 and m > r and 12 <= m <= 62:
                        sig_key = (r, m, tuple(sorted(tuple(c) for c in cols)))
                        if sig_key in lns_cache:
                            imp, summ = lns_cache[sig_key]
                            print(f"    [move c] seg {s_idx} (r={r}, m={m}) CACHE HIT", flush=True)
                        else:
                            print(
                                f"    [move c] seg {s_idx} (r={r}, m={m}) running LNS ({budget_s:.0f}s)...",
                                flush=True,
                            )
                            imp, summ = run_lns_block(
                                solver_exe,
                                active,
                                cols,
                                "deep_teleport_greedy",
                                budget_s=budget_s,
                                hard_timeout_s=hard_timeout_s,
                            )
                            lns_cache[sig_key] = (imp, summ)
                        if summ is not None:
                            print(
                                f"      -> {summ['orig_m']} -> {summ['best_m']} "
                                f"(saved={summ['saved']}, verified={summ['sig_verified']}, "
                                f"{summ['runtime_s']:.2f}s)",
                                flush=True,
                            )
                        if imp is not None and imp.get("sig_verified") and imp["saved"] > 0:
                            rep_gates, mod8_ok, n_cliff = synthesize_replacement_block(
                                blk, n_qubits, active, imp["new_parity_cols"]
                            )
                            if mod8_ok:
                                print(
                                    f"      -> spliced seg {s_idx} ({n_cliff} diagonal Cliffords)",
                                    flush=True,
                                )
                                out_gates.extend(rep_gates)
                                out_gates.extend(hads)
                                improved_any = True
                                replaced = True
        if not replaced:
            out_gates.extend(blk)
            out_gates.extend(hads)

    if not improved_any:
        return None

    out_gates.extend(corr)
    c_spliced = zx.Circuit(n_qubits)
    c_spliced.gates = out_gates
    c_qz = quizx_simp_extract(c_spliced)
    if c_qz is not None and c_qz.tcount() <= c_spliced.tcount():
        return c_qz
    return c_spliced.to_basic_gates()


@dataclass
class DeepRow:
    circuit: str
    start_t: int
    best_t: int
    delta: int
    trajectory: str
    sv_verify: str
    min_overlap: str
    elapsed_s: float
    saved_path: str


def run_deepening(
    label: str,
    orig_path: Path,
    start_path: Path,
    out_path: Path,
    pbo_timeout_s: float,
    use_lns: bool,
    solver_exe: Path,
    max_rounds: int = 6,
    patience: int = 2,
) -> DeepRow:
    t0 = time.monotonic()
    c_orig = zx.Circuit.load(str(orig_path)).to_basic_gates()
    c_best = zx.Circuit.load(str(start_path)).to_basic_gates()
    start_t = c_best.tcount()
    best_t = start_t
    trajectory: list[int] = [start_t]
    no_imp_streak = 0
    lns_cache: dict[
        tuple[int, int, tuple[tuple[int, ...], ...]],
        tuple[dict[str, Any] | None, dict[str, Any] | None],
    ] = {}

    print(
        f"\n=== Iterative Deepening: {label} (start={start_t}T from {start_path.name}, "
        f"pbo_timeout={pbo_timeout_s:.0f}s, lns={use_lns}) ===",
        flush=True,
    )

    for rnd in range(1, max_rounds + 1):
        print(f"  [Round {rnd}/{max_rounds}] current best = {best_t}T", flush=True)
        round_cands: list[tuple[str, zx.Circuit]] = []

        c_a = move_a_qz_pbo(c_best, pbo_timeout_s=pbo_timeout_s)
        if c_a is not None:
            print(f"    (a) QZ -> PBO: {c_a.tcount()}T", flush=True)
            round_cands.append(("a", c_a))

        c_b = move_b_adj_qz_pbo_adj(c_best, pbo_timeout_s=pbo_timeout_s)
        if c_b is not None:
            print(f"    (b) adj -> QZ -> PBO -> adj: {c_b.tcount()}T", flush=True)
            round_cands.append(("b", c_b))

        if use_lns:
            c_c = move_c_teleport_lns_qz(
                c_best, solver_exe=solver_exe, lns_cache=lns_cache, budget_s=20.0, hard_timeout_s=28.0
            )
            if c_c is not None:
                print(f"    (c) teleport -> LNS -> QZ: {c_c.tcount()}T", flush=True)
                round_cands.append(("c", c_c))

        if not round_cands:
            print("    (no valid candidates produced)", flush=True)
            no_imp_streak += 1
        else:
            win_name, c_win = min(round_cands, key=lambda x: x[1].tcount())
            if c_win.tcount() < best_t:
                c_best = c_win
                best_t = c_win.tcount()
                trajectory.append(best_t)
                no_imp_streak = 0
                print(f"    *** IMPROVED via ({win_name}): {best_t}T ***", flush=True)
            else:
                no_imp_streak += 1
                print(f"    (no strict improvement; streak={no_imp_streak}/{patience})", flush=True)

        if no_imp_streak >= patience:
            print(f"  Stopping early after {patience} consecutive non-improving rounds.", flush=True)
            break

    sv_verify = "NO_IMPROVEMENT"
    min_ov_str = "-"
    saved_path = "-"

    if best_t < start_t:
        print(f"  Verifying {label} ({best_t}T) vs {orig_path.name} (21-state SV)...", flush=True)
        ok, min_ov, max_pd = verify_full_12q(c_orig, c_best)
        sv_verify = "SV_PASS(21)" if ok else "SV_FAIL"
        min_ov_str = f"{min_ov:.15f}"
        print(
            f"  -> {sv_verify} (min_ov={min_ov_str}, max_phase_diff={max_pd:.2e})",
            flush=True,
        )
        if ok:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(c_best.to_qasm(), encoding="utf-8")
            saved_path = str(out_path.relative_to(ROOT))
    else:
        print(f"  No improvement over start ({start_t}T); verifying start circuit not required.", flush=True)

    elapsed = time.monotonic() - t0
    return DeepRow(
        circuit=label,
        start_t=start_t,
        best_t=best_t,
        delta=best_t - start_t,
        trajectory=" -> ".join(map(str, trajectory)),
        sv_verify=sv_verify,
        min_overlap=min_ov_str,
        elapsed_s=elapsed,
        saved_path=saved_path,
    )


def main() -> int:
    solver_exe = ROOT / "lns_block_solver"
    verified_dir = ROOT / "results" / "verified_zx_qasm"

    gf5_start = verified_dir / "gf2^5_mult_best.qasm"
    if not gf5_start.is_file():
        print(f"ERROR: Missing {gf5_start}", file=sys.stderr, flush=True)
        return 1

    gf4_start = verified_dir / "gf2^4_mult_best.qasm"
    if not gf4_start.is_file():
        gf4_fallback = verified_dir / "gf2^4_mult.qasm"
        print(f"[WARN] {gf4_start.name} missing; falling back to {gf4_fallback.name}", flush=True)
        gf4_start = gf4_fallback

    rows: list[DeepRow] = []

    rows.append(
        run_deepening(
            label="gf2^5_mult",
            orig_path=ROOT / "circuits" / "qasm" / "gf2^5_mult.qasm",
            start_path=gf5_start,
            out_path=verified_dir / "gf2^5_mult_deep.qasm",
            pbo_timeout_s=60.0,
            use_lns=True,
            solver_exe=solver_exe,
            max_rounds=6,
            patience=2,
        )
    )

    rows.append(
        run_deepening(
            label="gf2^4_mult",
            orig_path=ROOT / "circuits" / "qasm" / "gf2^4_mult.qasm",
            start_path=gf4_start,
            out_path=verified_dir / "gf2^4_mult_deep.qasm",
            pbo_timeout_s=45.0,
            use_lns=False,
            solver_exe=solver_exe,
            max_rounds=6,
            patience=2,
        )
    )

    headers = [
        "Circuit",
        "Start_T",
        "Best_T",
        "Delta",
        "Trajectory",
        "SV_Verify",
        "Min_Overlap",
        "Elapsed_s",
        "Saved_Path",
    ]
    body = [
        [
            r.circuit,
            str(r.start_t),
            str(r.best_t),
            f"{r.delta:+d}",
            r.trajectory,
            r.sv_verify,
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

    def _fmt(cells: list[str]) -> str:
        return " | ".join(
            cell.ljust(widths[i]) if i in (0, 4, 5, 8) else cell.rjust(widths[i])
            for i, cell in enumerate(cells)
        )

    print()
    print(_fmt(headers), flush=True)
    print("-+-".join("-" * w for w in widths), flush=True)
    for cells in body:
        print(_fmt(cells), flush=True)
    print(flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
