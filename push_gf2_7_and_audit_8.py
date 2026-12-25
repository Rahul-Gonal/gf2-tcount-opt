#!/usr/bin/env python3
"""Second LNS round on gf2^7_mult_r21.qasm (172T) + block audit of gf2^8_mult (24q, orig=448T, best=264T)."""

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
from attack_gf2_7_r21 import cleanup_quizx_adj, run_lns_block, verify_sv_21q_10
from scale_batch import quizx_simp_extract, safe_teleport_reduce

ROOT = Path(__file__).resolve().parent
SOLVER_EXE = ROOT / "lns_block_solver"
GF7_ORIG = ROOT / "circuits" / "qasm" / "gf2^7_mult.qasm"
GF7_START = ROOT / "results" / "verified_zx_qasm" / "gf2^7_mult_r21.qasm"
GF7_OUT_QASM = ROOT / "results" / "verified_zx_qasm" / "gf2^7_mult_r21_iter2.qasm"
GF7_OUT_JSON = ROOT / "results" / "push_gf2_7_r21.json"

GF8_ORIG = ROOT / "circuits" / "qasm" / "gf2^8_mult.qasm"
GF8_BEST = ROOT / "results" / "best_qasm" / "gf2^8_mult.qasm"

START_T_GF7 = 172


def audit_gf2_8() -> dict[str, Any]:
    print("\n=== Task 2: gf2^8_mult (24q, orig=448T, best=264T) Block Audit (m >= 8) ===", flush=True)
    sources: list[tuple[str, zx.Circuit]] = []

    if GF8_ORIG.is_file():
        c_o = zx.Circuit.load(str(GF8_ORIG)).to_basic_gates()
        print(f"  Loaded {GF8_ORIG.relative_to(ROOT)}: q={c_o.qubits}, T={c_o.tcount()}", flush=True)
        sources.append(("orig", c_o))
    else:
        print(f"  [SKIP] Missing {GF8_ORIG.relative_to(ROOT)}", flush=True)

    if GF8_BEST.is_file():
        c_b = zx.Circuit.load(str(GF8_BEST)).to_basic_gates()
        print(f"  Loaded {GF8_BEST.relative_to(ROOT)}: q={c_b.qubits}, T={c_b.tcount()}", flush=True)
        sources.append(("best_qasm", c_b))
    else:
        print(
            f"  [NOTE] Missing {GF8_BEST.relative_to(ROOT)}; auditing QuiZX(orig) as 264T reference instead.",
            flush=True,
        )
        if sources:
            c_qz = quizx_simp_extract(sources[0][1])
            if c_qz is not None:
                print(f"  Built QuiZX(orig): q={c_qz.qubits}, T={c_qz.tcount()}", flush=True)
                sources.append(("quizx_264", c_qz))

    records: list[dict[str, Any]] = []
    max_r = 0
    max_m = 0
    max_dedup_m = 0

    for sc_name, sc_circ in sources:
        views: list[tuple[str, zx.Circuit]] = [(f"{sc_name}:greedy_had_commute", sc_circ)]
        c_tp = safe_teleport_reduce(sc_circ, timeout_s=30.0)
        if c_tp is not None:
            views.append((f"{sc_name}:teleport_greedy_had_commute", c_tp))

        for view_name, view_circ in views:
            n_qubits, segments, _corr = decompose_greedy_segments(view_circ)
            bidx = 0
            for _s_idx, (blk, _hads) in enumerate(segments):
                if not blk:
                    continue
                raw_t = sum(g.tcount() for g in blk if hasattr(g, "tcount"))
                if raw_t < 4:
                    continue
                active, cols = block_parity_cols(blk, n_qubits)
                m = len(cols)
                if m < 8:
                    continue
                rows_m = [[cols[j][i] for j in range(m)] for i in range(len(active))]
                r = Mat2([row[:] for row in rows_m]).rank()
                dedup_m = len(_dedup_cols(cols))
                fits_u128 = dedup_m <= 126
                max_r = max(max_r, r)
                max_m = max(max_m, m)
                max_dedup_m = max(max_dedup_m, dedup_m)
                print(
                    f"  (source='{view_name}', block_index={bidx}, r={r}, m={m}, "
                    f"raw_T={raw_t}, fits_u128={fits_u128})",
                    flush=True,
                )
                records.append(
                    {
                        "source": view_name,
                        "block_index": bidx,
                        "r": r,
                        "m": m,
                        "dedup_m": dedup_m,
                        "raw_T": raw_t,
                        "fits_u128": fits_u128,
                    }
                )
                bidx += 1

    need_sig = max_r > 21
    need_u256 = max_dedup_m > 126
    sig_bits = max_r + max_r * (max_r - 1) // 2 + max_r * (max_r - 1) * (max_r - 2) // 6
    print(
        f"  Audit summary: blocks(m>=8)={len(records)} | max_r={max_r} (C<=3 bits={sig_bits}) "
        f"| max_m={max_m} (max_dedup_m={max_dedup_m})",
        flush=True,
    )
    print(
        f"  Solver requirements: need_Sig2368={need_sig} (max_r={max_r} <= 24 -> 2324<=2368), "
        f"need_u256={need_u256} (max_dedup_m={max_dedup_m} vs 126)",
        flush=True,
    )
    return {
        "max_r": max_r,
        "max_m": max_m,
        "max_dedup_m": max_dedup_m,
        "sig_bits_needed": sig_bits,
        "need_sig2368": need_sig,
        "need_u256": need_u256,
        "blocks": records,
    }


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
    sv_verify: str
    saved_path: str


def run_gf7_round2() -> tuple[list[BlockRow], dict[str, Any]]:
    t0 = time.monotonic()
    c_orig = zx.Circuit.load(str(GF7_ORIG)).to_basic_gates()
    c_start = zx.Circuit.load(str(GF7_START)).to_basic_gates()
    start_t = c_start.tcount()

    print(
        f"\n=== Task 1: gf2^7_mult Round 2 LNS (start={start_t}T from {GF7_START.name}, orig={c_orig.tcount()}T) ===",
        flush=True,
    )

    views: list[tuple[str, zx.Circuit]] = [("greedy_had_commute", c_start)]
    c_tp = safe_teleport_reduce(c_start, timeout_s=30.0)
    if c_tp is not None:
        views.append(("teleport_greedy_had_commute", c_tp))

    eligible: list[dict[str, Any]] = []
    bidx = 0
    for view_name, view_circ in views:
        n_qubits, segments, corr = decompose_greedy_segments(view_circ)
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
            is_elig = (1 <= r <= 21) and (r < m <= 126) and (m >= 12) and (dedup_m <= 126)
            print(
                f"  [Audit] bidx={bidx} source='{view_name}' seg={s_idx}: r={r}, m={m}, "
                f"dedup_m={dedup_m}, raw_T={raw_t}, eligible={is_elig}",
                flush=True,
            )
            if is_elig:
                eligible.append(
                    {
                        "bidx": bidx,
                        "source": view_name,
                        "seg_idx": s_idx,
                        "n_qubits": n_qubits,
                        "segments": segments,
                        "corr": corr,
                        "blk": blk,
                        "active": active,
                        "cols": cols,
                        "r": r,
                        "m": m,
                        "raw_T": raw_t,
                    }
                )
            bidx += 1

    # Order largest m first
    eligible.sort(key=lambda b: (-b["r"], -b["m"]))

    def _budgets(r: int, m: int) -> tuple[float, float]:
        if r == 21 and m >= 60:
            return 180.0, 195.0
        if r >= 14 and m >= 28:
            return 60.0, 75.0
        return 30.0, 40.0

    lns_cache: dict[
        tuple[int, int, tuple[tuple[int, ...], ...]],
        tuple[dict[str, Any] | None, dict[str, Any] | None, str],
    ] = {}
    rows: list[BlockRow] = []
    meta_runs: list[dict[str, Any]] = []
    view_imps: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = {}

    best_verified_t = start_t
    best_verified_circ: zx.Circuit | None = None
    best_verified_row_idx = -1

    for b in eligible:
        sig_key = (b["r"], b["m"], tuple(sorted(tuple(c) for c in b["cols"])))
        budget, hard_to = _budgets(b["r"], b["m"])
        lbl = f"gf2^7_i2_b{b['bidx']}_r{b['r']}_m{b['m']}"

        if sig_key in lns_cache:
            print(
                f"\n  [{lbl}] source='{b['source']}' seg={b['seg_idx']} (r={b['r']}, m={b['m']}) CACHE HIT",
                flush=True,
            )
            imp, summ, log_line = lns_cache[sig_key]
            cache_hit = True
        else:
            print(
                f"\n  [{lbl}] source='{b['source']}' seg={b['seg_idx']} "
                f"(r={b['r']}, m={b['m']}, budget={budget:.0f}s, hard_timeout={hard_to:.0f}s) ...",
                flush=True,
            )
            imp, summ, log_line = run_lns_block(
                b["active"], b["cols"], b["source"], lbl, budget_s=budget, hard_timeout_s=hard_to
            )
            lns_cache[sig_key] = (imp, summ, log_line)
            cache_hit = False
            if log_line:
                print(f"    {log_line}", flush=True)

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
            "final_circuit_t": None,
            "sv_verify": "-",
            "min_overlap": "-",
            "saved_path": "-",
        }

        if summ is None:
            print(f"    -> FAILED/SKIP: {log_line}", flush=True)
            rows.append(
                BlockRow(
                    block=lbl,
                    source=b["source"],
                    r=b["r"],
                    orig_m=b["m"],
                    best_m=b["m"],
                    saved=0,
                    restarts_iters=log_line,
                    runtime_s=0.0,
                    sig_verified="FALSE",
                    final_circuit_t="-",
                    sv_verify="-",
                    saved_path="-",
                )
            )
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
            f"    -> Orig_m={summ['orig_m']} -> Best_m={summ['best_m']} | Saved={summ['saved']} "
            f"| {ri_str} | Sig_Verified={summ['sig_verified']} ({summ['runtime_s']:.2f}s)",
            flush=True,
        )

        final_t_str = "-"
        sv_str = "-"
        if imp is not None and imp.get("sig_verified") and imp["saved"] > 0:
            rec["qubits_used"] = imp["qubits_used"]
            rec["new_parity_cols"] = imp["new_parity_cols"]
            rep_gates, mod8_ok, n_cliff = synthesize_replacement_block(
                b["blk"], b["n_qubits"], b["active"], imp["new_parity_cols"]
            )
            rec["mod8_valid"] = mod8_ok
            rec["n_diag_cliffords"] = n_cliff
            if mod8_ok:
                view_imps.setdefault(b["source"], []).append((b, imp))
                out_gates: list[zx.circuit.gates.Gate] = []
                for s2_idx, (b2, h2) in enumerate(b["segments"]):
                    out_gates.extend(rep_gates if s2_idx == b["seg_idx"] else b2)
                    out_gates.extend(h2)
                out_gates.extend(b["corr"])
                c_spliced = zx.Circuit(b["n_qubits"])
                c_spliced.gates = out_gates
                c_spliced = c_spliced.to_basic_gates()
                print(
                    f"    -> Spliced {lbl} (mod-8 valid, {n_cliff} diagonal Cliffords): T={c_spliced.tcount()}",
                    flush=True,
                )
                c_clean, traj = cleanup_quizx_adj(c_spliced, lbl)
                final_t = c_clean.tcount()
                final_t_str = str(final_t)
                rec["cleanup_trajectory"] = traj
                rec["final_circuit_t"] = final_t

                if final_t < best_verified_t:
                    print(f"    -> Candidate {final_t}T < {best_verified_t}T! Running 21q SV verify...", flush=True)
                    t_v = time.monotonic()
                    ok, min_ov, max_pd = verify_sv_21q_10(c_orig, c_clean)
                    sv_str = "SV_PASS(10)" if ok else "SV_FAIL"
                    rec["sv_verify"] = sv_str
                    rec["min_overlap"] = f"{min_ov:.15f}"
                    rec["max_phase_diff"] = f"{max_pd:.2e}"
                    print(
                        f"    -> [Verify 21q] {sv_str}: min_ov={min_ov:.15f}, max_pd={max_pd:.2e} "
                        f"({time.monotonic() - t_v:.2f}s)",
                        flush=True,
                    )
                    if ok:
                        best_verified_t = final_t
                        best_verified_circ = c_clean
                        best_verified_row_idx = len(rows)
                else:
                    sv_str = f"NOT_<{best_verified_t}T"
                    rec["sv_verify"] = sv_str

        rows.append(
            BlockRow(
                block=lbl,
                source=b["source"],
                r=b["r"],
                orig_m=summ["orig_m"],
                best_m=summ["best_m"],
                saved=summ["saved"],
                restarts_iters=ri_str,
                runtime_s=summ["runtime_s"],
                sig_verified="TRUE" if summ["sig_verified"] else "FALSE",
                final_circuit_t=final_t_str,
                sv_verify=sv_str,
                saved_path="-",
            )
        )
        meta_runs.append(rec)

    # Combined multi-block splice per view if >= 2 blocks improved
    for view_name, imps in view_imps.items():
        if len(imps) < 2:
            continue
        b0 = imps[0][0]
        seg_map: dict[int, list[zx.circuit.gates.Gate]] = {}
        for blk_info, imp in imps:
            rep_gates, mod8_ok, _n_cliff = synthesize_replacement_block(
                blk_info["blk"], blk_info["n_qubits"], blk_info["active"], imp["new_parity_cols"]
            )
            if mod8_ok:
                seg_map[blk_info["seg_idx"]] = rep_gates
        if len(seg_map) < 2:
            continue
        out_gates = []
        for s2_idx, (b2, h2) in enumerate(b0["segments"]):
            out_gates.extend(seg_map[s2_idx] if s2_idx in seg_map else b2)
            out_gates.extend(h2)
        out_gates.extend(b0["corr"])
        c_comb = zx.Circuit(b0["n_qubits"])
        c_comb.gates = out_gates
        c_comb = c_comb.to_basic_gates()
        c_clean, traj = cleanup_quizx_adj(c_comb, f"comb_{view_name}")
        final_t = c_clean.tcount()
        sv_str = f"NOT_<{best_verified_t}T"
        min_ov_str = "-"
        if final_t < best_verified_t:
            ok, min_ov, max_pd = verify_sv_21q_10(c_orig, c_clean)
            sv_str = "SV_PASS(10)" if ok else "SV_FAIL"
            min_ov_str = f"{min_ov:.15f}"
            print(f"    -> [Verify 21q combined] {sv_str}: min_ov={min_ov_str}, max_pd={max_pd:.2e}", flush=True)
            if ok:
                best_verified_t = final_t
                best_verified_circ = c_clean
                best_verified_row_idx = len(rows)
        rows.append(
            BlockRow(
                block=f"COMBINED({len(seg_map)})",
                source=view_name,
                r=max(x[0]["r"] for x in imps),
                orig_m=sum(x[0]["m"] for x in imps),
                best_m=sum(x[1]["best_m"] for x in imps),
                saved=sum(x[1]["saved"] for x in imps),
                restarts_iters="-",
                runtime_s=0.0,
                sig_verified="TRUE",
                final_circuit_t=str(final_t),
                sv_verify=sv_str,
                saved_path="-",
            )
        )
        meta_runs.append(
            {
                "block": f"COMBINED({len(seg_map)})",
                "source": view_name,
                "cleanup_trajectory": traj,
                "final_circuit_t": final_t,
                "sv_verify": sv_str,
                "min_overlap": min_ov_str,
            }
        )

    saved_path = "-"
    if best_verified_circ is not None and best_verified_t < start_t:
        GF7_OUT_QASM.parent.mkdir(parents=True, exist_ok=True)
        GF7_OUT_QASM.write_text(best_verified_circ.to_qasm(), encoding="utf-8")
        saved_path = str(GF7_OUT_QASM.relative_to(ROOT))
        if 0 <= best_verified_row_idx < len(rows):
            rows[best_verified_row_idx].saved_path = saved_path
        print(f"\n  [SAVED WINNER] {saved_path} ({best_verified_t}T, delta={best_verified_t - start_t:+d})", flush=True)
    else:
        print(f"\n  [NO IMPROVEMENT] Stayed at {start_t}T.", flush=True)

    return rows, {
        "circuit": "gf2^7_mult.qasm",
        "orig_t": c_orig.tcount(),
        "start_t": start_t,
        "best_verified_t": best_verified_t,
        "delta": best_verified_t - start_t,
        "saved_path": saved_path,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "runs": meta_runs,
    }


def main() -> int:
    t_all = time.monotonic()
    if not SOLVER_EXE.exists():
        print(f"ERROR: Missing {SOLVER_EXE}", file=sys.stderr, flush=True)
        return 1

    # Run Task 2 (gf2^8_mult audit) first for immediate feedback
    gf8_audit = audit_gf2_8()

    # Run Task 1 (gf2^7_mult round 2 LNS)
    rows, gf7_meta = run_gf7_round2()

    GF7_OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    GF7_OUT_JSON.write_text(
        json.dumps(
            {
                "gf2_7_round2": gf7_meta,
                "gf2_8_audit": gf8_audit,
                "total_elapsed_s": round(time.monotonic() - t_all, 2),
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
        "SV_Verify",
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
            x.sv_verify,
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

    print("\n=== gf2^7_mult Round 2 Summary ===", flush=True)
    print(_fmt(headers), flush=True)
    print("-+-".join("-" * w for w in widths), flush=True)
    for cells in body:
        print(_fmt(cells), flush=True)
    print(
        f"\nSaved JSON -> {GF7_OUT_JSON.relative_to(ROOT)} | Total elapsed: {time.monotonic() - t_all:.2f}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
