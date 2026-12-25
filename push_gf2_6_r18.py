#!/usr/bin/env python3
"""Second-round push on gf2^6_mult_r18.qasm (124T):
1. Iterative ZX + PBO cleanup (max_rounds=4, patience=2, pbo_timeout=45s)
2. Parallel Sig1024 (r<=18, m<=126) LNS on all eligible blocks (120s core, 30s smaller)
3. Exact mod-8 MultiLinearPoly splicing + compensating Cliffords + F_2 output CNOTs + final (a)/(b) round
4. Exact 18-qubit 21-state NumPy SV verification against circuits/qasm/gf2^6_mult.qasm
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pyzx as zx
from pyzx.linalg import Mat2

from apply_lns_gf2_4 import (
    block_parity_cols,
    decompose_greedy_segments,
    synthesize_replacement_block,
)
from attack_gf2_6_lns import _dedup_cols
from attack_gf2_6_r18 import run_lns_block
from scale_batch import (
    move_a_qz_pbo,
    move_b_adj_qz_pbo_adj,
    safe_teleport_reduce,
    verify_statevector_21,
)

ROOT = Path(__file__).resolve().parent
SOLVER_EXE = ROOT / "lns_block_solver"
ORIG_PATH = ROOT / "circuits" / "qasm" / "gf2^6_mult.qasm"
START_PATH = ROOT / "results" / "verified_zx_qasm" / "gf2^6_mult_r18.qasm"
OUT_QASM = ROOT / "results" / "verified_zx_qasm" / "gf2^6_mult_r18_iter2.qasm"
OUT_JSON = ROOT / "results" / "push_gf2_6_r18.json"

PBO_TIMEOUT_S = 45.0
MAX_ROUNDS = 4
PATIENCE = 2
CORE_BUDGET_S = 120.0
CORE_HARD_TIMEOUT_S = 135.0
SMALL_BUDGET_S = 30.0
SMALL_HARD_TIMEOUT_S = 40.0


@dataclass
class StageRow:
    stage: str
    start_t: int
    best_t: int
    delta: int
    trajectory: str
    restarts_iters: str
    sv_verify: str
    min_overlap: str
    saved_path: str


def run_cleanup_rounds(
    label: str,
    c_start: zx.Circuit,
    max_rounds: int,
    patience: int,
    pbo_timeout_s: float,
) -> tuple[zx.Circuit, list[int]]:
    c_best = c_start.to_basic_gates()
    best_t = c_best.tcount()
    traj = [best_t]
    streak = 0

    print(
        f"\n=== {label} (start={best_t}T, max_rounds={max_rounds}, patience={patience}, "
        f"pbo_timeout={pbo_timeout_s:.0f}s) ===",
        flush=True,
    )
    for rnd in range(1, max_rounds + 1):
        print(f"  [Round {rnd}/{max_rounds}] current={best_t}T", flush=True)
        improved = False

        c_a = move_a_qz_pbo(c_best, pbo_timeout_s=pbo_timeout_s)
        if c_a is not None:
            print(f"    (a) QZ -> PBO: {c_a.tcount()}T", flush=True)
            if c_a.tcount() < best_t:
                c_best = c_a
                best_t = c_a.tcount()
                traj.append(best_t)
                improved = True
                print(f"    *** IMPROVED via (a): {best_t}T ***", flush=True)
        else:
            print("    (a) QZ -> PBO: NONE", flush=True)

        c_b = move_b_adj_qz_pbo_adj(c_best, pbo_timeout_s=pbo_timeout_s)
        if c_b is not None:
            print(f"    (b) adj -> QZ -> PBO -> adj: {c_b.tcount()}T", flush=True)
            if c_b.tcount() < best_t:
                c_best = c_b
                best_t = c_b.tcount()
                traj.append(best_t)
                improved = True
                print(f"    *** IMPROVED via (b): {best_t}T ***", flush=True)
        else:
            print("    (b) adj -> QZ -> PBO -> adj: NONE", flush=True)

        if improved:
            streak = 0
        else:
            streak += 1
            print(f"    (no improvement in round {rnd}; streak={streak}/{patience})", flush=True)
            if streak >= patience:
                print(f"  Stopping early after {patience} consecutive non-improving rounds.", flush=True)
                break

    return c_best, traj


def main() -> int:
    t_all = time.monotonic()
    if not SOLVER_EXE.exists():
        print(f"ERROR: Missing {SOLVER_EXE}", file=sys.stderr, flush=True)
        return 1
    if not START_PATH.is_file():
        print(f"ERROR: Missing {START_PATH}", file=sys.stderr, flush=True)
        return 1

    c_orig = zx.Circuit.load(str(ORIG_PATH)).to_basic_gates()
    c_start = zx.Circuit.load(str(START_PATH)).to_basic_gates()
    start_t = c_start.tcount()

    print(
        f"Loaded start {START_PATH.relative_to(ROOT)}: q={c_start.qubits}, T={start_t} "
        f"(orig {ORIG_PATH.name}: T={c_orig.tcount()})",
        flush=True,
    )

    rows: list[StageRow] = []
    global_traj: list[int] = [start_t]

    # Step 1: Iterative ZX + PBO cleanup
    c_s1, traj_s1 = run_cleanup_rounds(
        "Step 1: Iterative ZX+PBO Cleanup",
        c_start,
        max_rounds=MAX_ROUNDS,
        patience=PATIENCE,
        pbo_timeout_s=PBO_TIMEOUT_S,
    )
    for t in traj_s1[1:]:
        global_traj.append(t)
    rows.append(
        StageRow(
            stage="1_zx_pbo_cleanup",
            start_t=start_t,
            best_t=c_s1.tcount(),
            delta=c_s1.tcount() - start_t,
            trajectory=" -> ".join(map(str, traj_s1)),
            restarts_iters="-",
            sv_verify="-",
            min_overlap="-",
            saved_path="-",
        )
    )

    c_best = c_s1
    best_t = c_best.tcount()
    s2_start_t = best_t

    # Step 2: Extract all eligible blocks from both views and run parallel LNS
    print("\n=== Step 2: Extract Eligible Blocks & Run Parallel Sig1024 LNS ===", flush=True)
    views: list[tuple[str, zx.Circuit]] = []
    c_tp = safe_teleport_reduce(c_best, timeout_s=30.0)
    if c_tp is not None:
        views.append(("teleport_greedy_had_commute", c_tp))
    views.append(("greedy_had_commute", c_best))

    view_decomps: list[tuple[str, int, list[tuple[list[Any], list[Any]]], list[Any]]] = []
    eligible_blocks: list[dict[str, Any]] = []
    bidx = 0

    for view_name, view_circ in views:
        n_qubits, segments, corr = decompose_greedy_segments(view_circ)
        view_decomps.append((view_name, n_qubits, segments, corr))
        for s_idx, (blk, _hads) in enumerate(segments):
            if not blk:
                continue
            raw_t = sum(g.tcount() for g in blk if hasattr(g, "tcount"))
            if raw_t < 4:
                continue
            active, cols = block_parity_cols(blk, n_qubits)
            m = len(cols)
            if m == 0:
                continue
            rows_m = [[cols[j][i] for j in range(m)] for i in range(len(active))]
            r = Mat2([row[:] for row in rows_m]).rank()
            dedup_m = len(_dedup_cols(cols))
            eligible = (1 <= r <= 18) and (r < m <= 126) and (m >= 12) and (dedup_m <= 126)
            print(
                f"  [Audit] bidx={bidx} source='{view_name}' seg={s_idx}: r={r}, m={m}, "
                f"dedup_m={dedup_m}, raw_T={raw_t}, eligible={eligible}",
                flush=True,
            )
            if eligible:
                eligible_blocks.append(
                    {
                        "bidx": bidx,
                        "source": view_name,
                        "seg_idx": s_idx,
                        "r": r,
                        "m": m,
                        "dedup_m": dedup_m,
                        "raw_T": raw_t,
                        "active": active,
                        "cols": cols,
                    }
                )
            bidx += 1

    # Identify largest core block (max m, tie-break by max r)
    core_bidx = (
        max(eligible_blocks, key=lambda b: (b["m"], b["r"]))["bidx"] if eligible_blocks else -1
    )
    core_sig_key = None
    if core_bidx >= 0:
        cb = next(b for b in eligible_blocks if b["bidx"] == core_bidx)
        core_sig_key = (cb["r"], cb["m"], tuple(sorted(tuple(c) for c in cb["cols"])))
        print(
            f"  -> Largest core block: bidx={cb['bidx']} '{cb['source']}' seg={cb['seg_idx']} "
            f"(r={cb['r']}, m={cb['m']}) -> budget={CORE_BUDGET_S:.0f}s (other eligible: {SMALL_BUDGET_S:.0f}s)",
            flush=True,
        )

    lns_cache: dict[
        tuple[int, int, tuple[tuple[int, ...], ...]],
        tuple[dict[str, Any] | None, dict[str, Any] | None, str],
    ] = {}
    lns_logs: list[dict[str, Any]] = []
    total_restarts = 0
    total_iters = 0
    spliced_views: list[tuple[str, zx.Circuit]] = []

    for view_name, n_qubits, segments, corr in view_decomps:
        v_map = {b["seg_idx"]: b for b in eligible_blocks if b["source"] == view_name}
        if not v_map:
            continue
        out_gates: list[zx.circuit.gates.Gate] = []
        view_improved = 0

        for s_idx, (blk, hads) in enumerate(segments):
            replaced = False
            if s_idx in v_map:
                b = v_map[s_idx]
                sig_key = (b["r"], b["m"], tuple(sorted(tuple(c) for c in b["cols"])))
                is_core = sig_key == core_sig_key
                budget = CORE_BUDGET_S if is_core else SMALL_BUDGET_S
                hard_to = CORE_HARD_TIMEOUT_S if is_core else SMALL_HARD_TIMEOUT_S

                if sig_key in lns_cache:
                    print(
                        f"  [LNS] bidx={b['bidx']} '{view_name}' seg={s_idx} (r={b['r']}, m={b['m']}) CACHE HIT",
                        flush=True,
                    )
                    imp, summ, log_line = lns_cache[sig_key]
                    cache_hit = True
                else:
                    lbl = f"gf2^6_i2_b{b['bidx']}_r{b['r']}_m{b['m']}"
                    print(
                        f"  [LNS] bidx={b['bidx']} '{view_name}' seg={s_idx} "
                        f"(r={b['r']}, m={b['m']}, raw_T={b['raw_T']}, budget={budget:.0f}s) ...",
                        flush=True,
                    )
                    imp, summ, log_line = run_lns_block(
                        b["active"], b["cols"], view_name, lbl, budget_s=budget, hard_timeout_s=hard_to
                    )
                    lns_cache[sig_key] = (imp, summ, log_line)
                    cache_hit = False
                    if summ is not None:
                        total_restarts += summ.get("restarts", 0)
                        total_iters += summ.get("total_iters", 0)
                    if log_line:
                        print(f"    {log_line}", flush=True)

                if summ is not None:
                    entry: dict[str, Any] = {
                        "bidx": b["bidx"],
                        "source": view_name,
                        "seg_idx": s_idx,
                        "is_core": is_core,
                        "r": summ["rank"],
                        "orig_m": summ["orig_m"],
                        "best_m": summ["best_m"],
                        "saved": summ["saved"],
                        "restarts": summ.get("restarts", 0),
                        "total_iters": summ.get("total_iters", 0),
                        "threads": summ.get("threads", 1),
                        "runtime_s": summ["runtime_s"],
                        "sig_verified": summ["sig_verified"],
                        "cache_hit": cache_hit,
                    }
                    print(
                        f"    -> {summ['orig_m']} -> {summ['best_m']} | Saved={summ['saved']} "
                        f"| Sig_Verified={summ['sig_verified']} ({summ['runtime_s']:.2f}s)",
                        flush=True,
                    )
                    if imp is not None and imp.get("sig_verified") and imp["saved"] > 0:
                        rep_gates, mod8_ok, n_cliff = synthesize_replacement_block(
                            blk, n_qubits, b["active"], imp["new_parity_cols"]
                        )
                        entry["mod8_valid"] = mod8_ok
                        entry["n_diag_cliffords"] = n_cliff
                        if mod8_ok:
                            out_gates.extend(rep_gates)
                            out_gates.extend(hads)
                            view_improved += 1
                            replaced = True
                            print(
                                f"    -> Spliced seg {s_idx} (mod-8 valid, {n_cliff} diagonal Cliffords)",
                                flush=True,
                            )
                        else:
                            print(
                                f"    -> [SKIP SPLICE] seg {s_idx} mod-8 difference not Clifford",
                                flush=True,
                            )
                    lns_logs.append(entry)
            if not replaced:
                out_gates.extend(blk)
                out_gates.extend(hads)

        if view_improved > 0:
            out_gates.extend(corr)
            c_spliced = zx.Circuit(n_qubits)
            c_spliced.gates = out_gates
            c_spliced = c_spliced.to_basic_gates()
            print(
                f"  -> View '{view_name}' spliced: {view_improved} block(s) improved, "
                f"T={c_spliced.tcount()}",
                flush=True,
            )
            spliced_views.append((view_name, c_spliced))

    s2_ri = f"{total_restarts}/{total_iters} (8t)" if total_iters > 0 else "-"
    s2_best_t = best_t
    if spliced_views:
        best_sv_name, best_sv_circ = min(spliced_views, key=lambda x: x[1].tcount())
        s2_best_t = best_sv_circ.tcount()
        print(f"  -> Best spliced view: '{best_sv_name}' T={s2_best_t}", flush=True)
        if s2_best_t < best_t:
            c_best = best_sv_circ
            best_t = s2_best_t
            global_traj.append(best_t)

    rows.append(
        StageRow(
            stage="2_lns_r18_round2",
            start_t=s2_start_t,
            best_t=s2_best_t,
            delta=s2_best_t - s2_start_t,
            trajectory=f"{s2_start_t} -> {s2_best_t}" if s2_best_t != s2_start_t else f"{s2_start_t}",
            restarts_iters=s2_ri,
            sv_verify="-",
            min_overlap="-",
            saved_path="-",
        )
    )

    # Step 2b: One final (a)/(b) cleanup round on every spliced view (keep overall best)
    cleanup_logs: list[dict[str, Any]] = []
    if spliced_views:
        s3_start_t = best_t
        best_c3: zx.Circuit | None = None
        best_c3_traj: list[int] = [s3_start_t]
        for v_name, c_sp in spliced_views:
            c_cl, traj_cl = run_cleanup_rounds(
                f"Step 2b: Final (a)/(b) Cleanup [{v_name}]",
                c_sp,
                max_rounds=1,
                patience=1,
                pbo_timeout_s=PBO_TIMEOUT_S,
            )
            cleanup_logs.append({"view": v_name, "start_t": c_sp.tcount(), "best_t": c_cl.tcount(), "trajectory": traj_cl})
            if best_c3 is None or c_cl.tcount() < best_c3.tcount():
                best_c3 = c_cl
                best_c3_traj = traj_cl
        if best_c3 is not None:
            if best_c3.tcount() < best_t:
                c_best = best_c3
                best_t = best_c3.tcount()
                global_traj.append(best_t)
            rows.append(
                StageRow(
                    stage="2b_final_cleanup",
                    start_t=s3_start_t,
                    best_t=best_c3.tcount(),
                    delta=best_c3.tcount() - s3_start_t,
                    trajectory=" -> ".join(map(str, best_c3_traj)),
                    restarts_iters="-",
                    sv_verify="-",
                    min_overlap="-",
                    saved_path="-",
                )
            )

    # Step 3: Exact 18-qubit NumPy SV verification if best_t < 124T
    sv_str = "NO_IMPROVEMENT"
    min_ov_str = "-"
    max_pd_str = "-"
    saved_path = "-"

    if best_t < start_t:
        print(
            f"\n=== Step 3: 18-Qubit Statevector Verification ({best_t}T vs orig {c_orig.tcount()}T) ===",
            flush=True,
        )
        t_v = time.monotonic()
        ok, min_ov, max_pd = verify_statevector_21(c_orig, c_best)
        sv_str = "SV_PASS(21)" if ok else "SV_FAIL"
        min_ov_str = f"{min_ov:.15f}"
        max_pd_str = f"{max_pd:.2e}"
        print(
            f"  -> {sv_str}: min_ov={min_ov_str}, max_phase_diff={max_pd_str} ({time.monotonic() - t_v:.2f}s)",
            flush=True,
        )
        if ok:
            OUT_QASM.parent.mkdir(parents=True, exist_ok=True)
            OUT_QASM.write_text(c_best.to_qasm(), encoding="utf-8")
            saved_path = str(OUT_QASM.relative_to(ROOT))
            print(f"  [SAVED] {saved_path} ({best_t}T, delta={best_t - start_t:+d})", flush=True)
    else:
        print(f"\n=== Step 3: No improvement below {start_t}T (skipping save) ===", flush=True)

    rows.append(
        StageRow(
            stage="TOTAL",
            start_t=start_t,
            best_t=best_t,
            delta=best_t - start_t,
            trajectory=" -> ".join(map(str, global_traj)),
            restarts_iters=s2_ri,
            sv_verify=sv_str,
            min_overlap=min_ov_str,
            saved_path=saved_path,
        )
    )

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(
        json.dumps(
            {
                "circuit": "gf2^6_mult.qasm",
                "orig_t": c_orig.tcount(),
                "start_t": start_t,
                "best_t": best_t,
                "delta": best_t - start_t,
                "trajectory": global_traj,
                "sv_verify": sv_str,
                "min_overlap": min_ov_str,
                "max_phase_diff": max_pd_str,
                "saved_path": saved_path,
                "elapsed_s": round(time.monotonic() - t_all, 2),
                "lns_runs": lns_logs,
                "cleanup_after_splice": cleanup_logs,
                "stages": [asdict(r) for r in rows],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    headers = [
        "Stage",
        "Start_T",
        "Best_T",
        "Delta",
        "Trajectory",
        "Restarts/Iters",
        "SV_Verify",
        "Min_Overlap",
        "Saved_Path",
    ]
    body = [
        [
            r.stage,
            str(r.start_t),
            str(r.best_t),
            f"{r.delta:+d}",
            r.trajectory,
            r.restarts_iters,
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
    left_cols = {0, 4, 5, 6, 8}

    def _fmt(cells: list[str]) -> str:
        return " | ".join(
            cell.ljust(widths[i]) if i in left_cols else cell.rjust(widths[i])
            for i, cell in enumerate(cells)
        )

    print("\n" + _fmt(headers), flush=True)
    print("-+-".join("-" * w for w in widths), flush=True)
    for cells in body:
        print(_fmt(cells), flush=True)
    print(f"\nSaved JSON -> {OUT_JSON.relative_to(ROOT)} | Total elapsed: {time.monotonic() - t_all:.2f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
