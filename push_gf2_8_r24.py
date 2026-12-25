#!/usr/bin/env python3
"""Second-round push on gf2^8_mult_r24.qasm (244T, orig=448T):
1. Quick QuiZX + adjoint cleanup pass
2. Extract all maximal Hadamard-commuted blocks (greedy_had_commute & teleport_greedy_had_commute)
   with r<=24, m<=126, m>r, m>=16 and run parallel 8-thread Sig2368 LNS (signature-cached):
   - 300s (hard 320s) on r=24 core block
   - 60s (hard 75s) on medium blocks (m>=30, r<24)
   - 30s (hard 40s) on smaller blocks (16<=m<30)
3. Splice ALL improved blocks per view via exact mod-8 MultiLinearPoly + compensating Cliffords
   + F_2 output CNOTs, then run QuiZX + adjoint cleanup
4. Verify any candidate < 244T with exact 24q NumPy SV (4 basis + 1 random, min_overlap > 1 - 1e-10)
   and save verified winner to results/verified_zx_qasm/gf2^8_mult_r24_iter2.qasm.
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass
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
from attack_gf2_8_r24 import cleanup_quizx_adj, run_lns_block, verify_24q
from scale_batch import safe_teleport_reduce

ROOT = Path(__file__).resolve().parent
SOLVER_EXE = ROOT / "lns_block_solver"
ORIG_PATH = ROOT / "circuits" / "qasm" / "gf2^8_mult.qasm"
START_PATH = ROOT / "results" / "verified_zx_qasm" / "gf2^8_mult_r24.qasm"
OUT_QASM = ROOT / "results" / "verified_zx_qasm" / "gf2^8_mult_r24_iter2.qasm"
OUT_JSON = ROOT / "results" / "push_gf2_8_r24.json"


@dataclass
class BlockRow:
    block: str
    source: str
    r: int
    orig_m: int
    best_m: int
    saved: int
    restarts_iters: str
    runtime_s: float
    sig_verified: str
    final_circuit_t: str
    verify: str
    saved_path: str


def _budgets(r: int, m: int) -> tuple[float, float]:
    if r == 24 and m >= 60:
        return 300.0, 320.0
    if m >= 30 and r < 24:
        return 60.0, 75.0
    return 30.0, 40.0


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

    # Step 1: Quick QuiZX + adjoint cleanup pass
    print("\n=== Step 1: Quick QuiZX + Adjoint Cleanup ===", flush=True)
    c_best, init_traj = cleanup_quizx_adj(c_start, "gf2^8_r24_init")
    best_t = c_best.tcount()
    print(f"  After Step 1: T={best_t} (delta={best_t - start_t:+d})", flush=True)

    # Step 2: Audit maximal Hadamard-commuted blocks across both views
    print("\n=== Step 2: Block Audit (m >= 8) & Parallel Sig2368 LNS ===", flush=True)
    views: list[tuple[str, zx.Circuit]] = [("greedy_had_commute", c_best)]
    c_tp = safe_teleport_reduce(c_best, timeout_s=30.0)
    if c_tp is not None:
        views.append(("teleport_greedy_had_commute", c_tp))

    view_decomps: dict[str, tuple[int, list[tuple[list[Any], list[Any]]], list[Any]]] = {}
    audit_records: list[dict[str, Any]] = []
    eligible: list[dict[str, Any]] = []
    bidx = 0

    for view_name, view_circ in views:
        n_q, segs, corr = decompose_greedy_segments(view_circ)
        view_decomps[view_name] = (n_q, segs, corr)
        for s_idx, (blk, _hads) in enumerate(segs):
            if not blk:
                continue
            raw_t = sum(g.tcount() for g in blk if hasattr(g, "tcount"))
            if raw_t < 4:
                continue
            active, cols = block_parity_cols(blk, n_q)
            m = len(cols)
            if m < 8:
                continue
            rows_m = [[cols[j][i] for j in range(m)] for i in range(len(active))]
            r = Mat2([row[:] for row in rows_m]).rank()
            dedup_m = len(_dedup_cols(cols))
            is_elig = (1 <= r <= 24) and (16 <= m <= 126) and (r < m) and (dedup_m <= 126)
            print(
                f"  (block_index={bidx}, source='{view_name}', seg={s_idx}, r={r}, m={m}, "
                f"dedup_m={dedup_m}, raw_T={raw_t}, eligible={is_elig})",
                flush=True,
            )
            audit_records.append(
                {
                    "block_index": bidx,
                    "source": view_name,
                    "seg_idx": s_idx,
                    "r": r,
                    "m": m,
                    "dedup_m": dedup_m,
                    "raw_T": raw_t,
                    "eligible": is_elig,
                }
            )
            if is_elig:
                eligible.append(
                    {
                        "bidx": bidx,
                        "source": view_name,
                        "seg_idx": s_idx,
                        "n_qubits": n_q,
                        "active": active,
                        "cols": cols,
                        "blk": blk,
                        "r": r,
                        "m": m,
                        "raw_T": raw_t,
                    }
                )
            bidx += 1

    print(
        f"  Audit summary: {len(audit_records)} blocks with m>=8, {len(eligible)} eligible for LNS.",
        flush=True,
    )

    # Order largest r, then largest m first
    eligible.sort(key=lambda b: (-b["r"], -b["m"]))

    lns_cache: dict[
        tuple[int, int, tuple[tuple[int, ...], ...]],
        tuple[dict[str, Any] | None, dict[str, Any] | None, str],
    ] = {}
    rows: list[BlockRow] = []
    meta_runs: list[dict[str, Any]] = []
    view_imps: dict[str, dict[int, tuple[dict[str, Any], dict[str, Any]]]] = {}

    for b in eligible:
        sig_key = (b["r"], b["m"], tuple(sorted(tuple(c) for c in b["cols"])))
        budget, hard_to = _budgets(b["r"], b["m"])
        lbl = f"gf2^8_i2_b{b['bidx']}_r{b['r']}_m{b['m']}"

        if sig_key in lns_cache:
            print(
                f"\n[{lbl}] source='{b['source']}' seg={b['seg_idx']} (r={b['r']}, m={b['m']}) CACHE HIT",
                flush=True,
            )
            imp, summ, log_line = lns_cache[sig_key]
            cache_hit = True
        else:
            print(
                f"\n[{lbl}] source='{b['source']}' seg={b['seg_idx']} "
                f"(r={b['r']}, m={b['m']}, budget={budget:.0f}s, hard_timeout={hard_to:.0f}s) ...",
                flush=True,
            )
            imp, summ, log_line = run_lns_block(
                b["active"], b["cols"], b["source"], lbl, budget_s=budget, hard_timeout_s=hard_to
            )
            lns_cache[sig_key] = (imp, summ, log_line)
            cache_hit = False
            if log_line:
                print(f"  {log_line}", flush=True)

        rec: dict[str, Any] = {
            "block": lbl,
            "source": b["source"],
            "seg_idx": b["seg_idx"],
            "r": b["r"],
            "orig_m": b["m"],
            "best_m": b["m"],
            "saved": 0,
            "restarts": 0,
            "total_iters": 0,
            "threads": 0,
            "runtime_s": 0.0,
            "sig_verified": False,
            "cache_hit": cache_hit,
        }
        if summ is None:
            print(f"  -> FAILED/SKIP: {log_line}", flush=True)
            rows.append(BlockRow(lbl, b["source"], b["r"], b["m"], b["m"], 0, log_line, 0.0, "FALSE", "-", "-", "-"))
            meta_runs.append(rec)
            continue

        ri_str = f"{summ.get('restarts', 0)}/{summ.get('total_iters', 0)} ({summ.get('threads', 1)}t)"
        if cache_hit:
            ri_str += " [cache]"
        rec.update(
            {
                "best_m": summ["best_m"],
                "saved": summ["saved"],
                "restarts": summ.get("restarts", 0),
                "total_iters": summ.get("total_iters", 0),
                "threads": summ.get("threads", 1),
                "runtime_s": summ["runtime_s"],
                "sig_verified": summ["sig_verified"],
            }
        )
        print(
            f"  -> Orig_m={summ['orig_m']} -> Best_m={summ['best_m']} | Saved={summ['saved']} "
            f"| {ri_str} | Sig_Verified={summ['sig_verified']} ({summ['runtime_s']:.2f}s)",
            flush=True,
        )
        if imp is not None and imp.get("sig_verified") and imp["saved"] > 0:
            rec["qubits_used"] = imp["qubits_used"]
            rec["new_parity_cols"] = imp["new_parity_cols"]
            view_imps.setdefault(b["source"], {})[b["seg_idx"]] = (b, imp)

        rows.append(
            BlockRow(
                lbl,
                b["source"],
                b["r"],
                summ["orig_m"],
                summ["best_m"],
                summ["saved"],
                ri_str,
                summ["runtime_s"],
                "TRUE" if summ["sig_verified"] else "FALSE",
                "-",
                "-",
                "-",
            )
        )
        meta_runs.append(rec)

    # Step 3: Splice ALL improved blocks back per view, clean up, and keep best candidate
    best_cand: zx.Circuit | None = c_best if best_t < start_t else None
    best_cand_t = best_t
    best_cand_row_idx = -1
    cleanup_logs: list[dict[str, Any]] = []

    if view_imps:
        print("\n=== Step 3: Combined Multi-Block Splicing & QuiZX/Adjoint Cleanup ===", flush=True)
        for v_name, seg_imps in view_imps.items():
            n_q, segs, corr = view_decomps[v_name]
            rep_map: dict[int, list[zx.circuit.gates.Gate]] = {}
            total_saved = 0
            total_cliff = 0
            for s_idx, (b, imp) in seg_imps.items():
                rep_gates, mod8_ok, n_cliff = synthesize_replacement_block(
                    b["blk"], n_q, b["active"], imp["new_parity_cols"]
                )
                if mod8_ok:
                    rep_map[s_idx] = rep_gates
                    total_saved += imp["saved"]
                    total_cliff += n_cliff
                    print(
                        f"  -> [{v_name}] prepared seg={s_idx} (r={b['r']}, "
                        f"{imp['orig_m']}->{imp['best_m']}, {n_cliff} diagonal Cliffords)",
                        flush=True,
                    )
                else:
                    print(f"  -> [{v_name}] SKIP seg={s_idx} mod-8 difference not Clifford", flush=True)

            if not rep_map:
                continue

            out_gates: list[zx.circuit.gates.Gate] = []
            for s_idx, (blk, hads) in enumerate(segs):
                out_gates.extend(rep_map[s_idx] if s_idx in rep_map else blk)
                out_gates.extend(hads)
            out_gates.extend(corr)
            c_sp = zx.Circuit(n_q)
            c_sp.gates = out_gates
            c_sp = c_sp.to_basic_gates()
            print(
                f"  -> [{v_name}] combined spliced T={c_sp.tcount()} "
                f"(blocks={len(rep_map)}, saved={total_saved}, cliff={total_cliff})",
                flush=True,
            )

            c_cl, traj = cleanup_quizx_adj(c_sp, f"comb_{v_name}")
            final_t = c_cl.tcount()
            cleanup_logs.append({"view": v_name, "start_t": c_sp.tcount(), "final_t": final_t, "trajectory": traj})

            r_idx = len(rows)
            rows.append(
                BlockRow(
                    f"COMBINED({len(rep_map)})",
                    v_name,
                    max(b["r"] for s, (b, _) in seg_imps.items() if s in rep_map),
                    sum(imp["orig_m"] for s, (_, imp) in seg_imps.items() if s in rep_map),
                    sum(imp["best_m"] for s, (_, imp) in seg_imps.items() if s in rep_map),
                    total_saved,
                    "-",
                    0.0,
                    "TRUE",
                    str(final_t),
                    "PENDING",
                    "-",
                )
            )
            if final_t < best_cand_t:
                best_cand = c_cl
                best_cand_t = final_t
                best_cand_row_idx = r_idx
    else:
        print("\n=== Step 3: No blocks improved; skipping splice ===", flush=True)

    # Step 4: Verify best candidate strictly beating 244T and save
    verify_str = "NO_IMPROVEMENT"
    min_ov_str = "-"
    max_pd_str = "-"
    saved_path = "-"

    if best_cand is not None and best_cand_t < start_t:
        print(
            f"\n=== Step 4: Verify Candidate ({best_cand_t}T < {start_t}T) vs orig {c_orig.tcount()}T ===",
            flush=True,
        )
        verify_str, v_ok, min_ov_str, max_pd_str = verify_24q(c_orig, best_cand)
        if 0 <= best_cand_row_idx < len(rows):
            rows[best_cand_row_idx].verify = verify_str
        if v_ok:
            OUT_QASM.parent.mkdir(parents=True, exist_ok=True)
            OUT_QASM.write_text(best_cand.to_qasm(), encoding="utf-8")
            saved_path = str(OUT_QASM.relative_to(ROOT))
            if 0 <= best_cand_row_idx < len(rows):
                rows[best_cand_row_idx].saved_path = saved_path
            print(
                f"  [SAVED WINNER] {saved_path} ({best_cand_t}T, delta={best_cand_t - start_t:+d}, {verify_str})",
                flush=True,
            )
        else:
            print(f"  [NOT SAVED] Verification status={verify_str}", flush=True)
    else:
        print(f"\n=== Step 4: No strict improvement below {start_t}T ===", flush=True)

    # Mark any unverified combined rows cleanly
    for r in rows:
        if r.verify == "PENDING":
            r.verify = f"NOT_<{best_cand_t}T"

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(
        json.dumps(
            {
                "circuit": "gf2^8_mult.qasm",
                "orig_t": c_orig.tcount(),
                "start_t": start_t,
                "init_cleanup_trajectory": init_traj,
                "best_t": best_cand_t,
                "delta": best_cand_t - start_t,
                "verify": verify_str,
                "min_overlap": min_ov_str,
                "max_phase_diff": max_pd_str,
                "saved_path": saved_path,
                "elapsed_s": round(time.monotonic() - t_all, 2),
                "audit_blocks_m_ge_8": audit_records,
                "lns_runs": meta_runs,
                "cleanup_after_splice": cleanup_logs,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    headers = [
        "Block",
        "Source",
        "r",
        "Orig_m",
        "Best_m",
        "Saved",
        "Restarts/Iters",
        "Runtime_s",
        "Sig_Verified",
        "Final_Circuit_T",
        "Verify",
        "Saved_Path",
    ]
    body = [
        [
            x.block,
            x.source,
            str(x.r),
            str(x.orig_m),
            str(x.best_m),
            str(x.saved),
            x.restarts_iters,
            f"{x.runtime_s:.2f}",
            x.sig_verified,
            x.final_circuit_t,
            x.verify,
            x.saved_path,
        ]
        for x in rows
    ]
    widths = [len(h) for h in headers]
    for cells in body:
        for i, cell in enumerate(cells):
            widths[i] = max(widths[i], len(cell))
    left_cols = {0, 1, 6, 8, 10, 11}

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
