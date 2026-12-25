#!/usr/bin/env python3
"""Attack gf2^7_mult (21q, orig=343T, verified best=214T) with upgraded Sig1600 (r<=21, m<=126)
parallel C++23 LNS solver + mod-8 splicer + QuiZX/adjoint cleanup + 21q SV verification.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyzx as zx
from pyzx.linalg import Mat2

from apply_lns_gf2_4 import (
    block_parity_cols,
    decompose_greedy_segments,
    synthesize_replacement_block,
)
from attack_gf2_6_lns import _dedup_cols
from push_gf2_mult import _dummy_block
from scale_batch import (
    quizx_simp_extract,
    safe_teleport_reduce,
    sim_statevector_fast,
)

ROOT = Path(__file__).resolve().parent
SOLVER_EXE = ROOT / "lns_block_solver"
ORIG_PATH = ROOT / "circuits" / "qasm" / "gf2^7_mult.qasm"
SCALE_PATH = ROOT / "results" / "verified_zx_qasm" / "gf2^7_mult_scale.qasm"
OUT_QASM = ROOT / "results" / "verified_zx_qasm" / "gf2^7_mult_r21.qasm"
OUT_JSON = ROOT / "results" / "attack_gf2_7_r21.json"

PREV_BEST_T = 214
CORE_BUDGET_S = 120.0
CORE_HARD_TIMEOUT_S = 135.0
SMALL_BUDGET_S = 30.0
SMALL_HARD_TIMEOUT_S = 40.0


def run_lns_block(
    qubits_used: list[int],
    cols: list[list[int]],
    source: str,
    label: str,
    budget_s: float,
    hard_timeout_s: float,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, str]:
    n = len(qubits_used)
    m = len(cols)
    dedup = _dedup_cols(cols)
    if len(dedup) > 126:
        return None, None, f"SKIP dedup_m={len(dedup)}>126"
    rows = [[cols[j][i] for j in range(m)] for i in range(n)]
    r = Mat2([row[:] for row in rows]).rank()
    if r == 0 or r > 21 or m <= r or m > 126:
        return None, None, f"SKIP (r={r}, m={m}, dedup_m={len(dedup)})"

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
            json.dumps({"circuit": label, "blocks": [target_blk, _dummy_block(5)]}),
            encoding="utf-8",
        )
        (td / "csum_mux_9.json").write_text(
            json.dumps({"circuit": "__dummy_b", "blocks": [_dummy_block(0), _dummy_block(3)]}),
            encoding="utf-8",
        )
        out_json = td / "out.json"
        try:
            proc = subprocess.run(
                [str(SOLVER_EXE), str(td), str(out_json), f"{budget_s:.1f}"],
                capture_output=True,
                text=True,
                timeout=hard_timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return None, None, f"HARD_TIMEOUT>{hard_timeout_s:.0f}s"

        if proc.returncode != 0:
            return None, None, f"ERR exit={proc.returncode}: {proc.stderr.strip()}"

        log_line = ""
        for ln in proc.stdout.splitlines():
            if label in ln and ln.startswith("[LNS]"):
                log_line = ln.strip()
                break

        data = json.loads(out_json.read_text(encoding="utf-8"))
        imp = next((x for x in data.get("improvements", []) if x["block_index"] == 2), None)
        summ = next((x for x in data.get("summary", []) if x["block_index"] == 2), None)
        return imp, summ, log_line


def cleanup_quizx_adj(c_spliced: zx.Circuit, label: str) -> tuple[zx.Circuit, list[int]]:
    """Run QuiZX full_simp -> extract and adj -> QuiZX -> adj cleanup."""
    c_best = c_spliced.to_basic_gates()
    traj = [c_best.tcount()]
    print(f"    [Cleanup {label}] raw spliced T={c_best.tcount()}", flush=True)

    c_qz = quizx_simp_extract(c_best)
    if c_qz is not None:
        print(f"      QZ: {c_qz.tcount()}T", flush=True)
        if c_qz.tcount() < c_best.tcount():
            c_best = c_qz
            traj.append(c_best.tcount())

    c_aqz = quizx_simp_extract(c_best.adjoint().to_basic_gates())
    if c_aqz is not None:
        c_aout = c_aqz.adjoint().to_basic_gates()
        print(f"      adj -> QZ -> adj: {c_aout.tcount()}T", flush=True)
        if c_aout.tcount() < c_best.tcount():
            c_best = c_aout
            traj.append(c_best.tcount())

    c_qz2 = quizx_simp_extract(c_best)
    if c_qz2 is not None:
        print(f"      QZ(final): {c_qz2.tcount()}T", flush=True)
        if c_qz2.tcount() < c_best.tcount():
            c_best = c_qz2
            traj.append(c_best.tcount())

    print(f"      -> trajectory: {' -> '.join(map(str, traj))}", flush=True)
    return c_best, traj


def verify_sv_21q_10(c_orig: zx.Circuit, c_opt: zx.Circuit) -> tuple[bool, float, float]:
    """Exact 21q NumPy SV check: 8 computational basis states + 2 random complex superpositions."""
    n = c_orig.qubits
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
        print(f"    [SV Basis {i}/8] ov={ov:.15f} phase={ph:+.6f} ({time.monotonic() - ts:.2f}s)", flush=True)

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
        print(f"    [SV Random {i}/2] ov={ov:.15f} phase={ph:+.6f} ({time.monotonic() - ts:.2f}s)", flush=True)

    min_ov = min(overlaps)
    ref_phase = phases[-1]
    max_phase_diff = max(
        abs((p - ref_phase + np.pi) % (2 * np.pi) - np.pi) for p in phases
    )
    ok = min_ov > (1.0 - 1e-10) and max_phase_diff < 1e-8
    return ok, min_ov, max_phase_diff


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


def main() -> int:
    t_all = time.monotonic()
    if not SOLVER_EXE.exists():
        print(f"ERROR: Missing {SOLVER_EXE}", file=sys.stderr, flush=True)
        return 1

    c_orig = zx.Circuit.load(str(ORIG_PATH)).to_basic_gates()
    print(f"Loaded orig {ORIG_PATH.relative_to(ROOT)}: q={c_orig.qubits}, orig_T={c_orig.tcount()}, prev_best={PREV_BEST_T}T", flush=True)

    source_circuits: list[tuple[str, zx.Circuit]] = [("orig", c_orig)]
    if SCALE_PATH.is_file():
        c_scale = zx.Circuit.load(str(SCALE_PATH)).to_basic_gates()
        print(f"Loaded scale {SCALE_PATH.relative_to(ROOT)}: q={c_scale.qubits}, T={c_scale.tcount()}", flush=True)
        source_circuits.append(("scale", c_scale))

    # Step 1: Audit maximal Hadamard-commuted blocks (m >= 8) across both source circuits & both views
    print("\n=== Step 1: Block Audit (m >= 8) ===", flush=True)
    all_blocks: list[dict[str, Any]] = []
    bidx = 0

    for sc_name, sc_circ in source_circuits:
        views: list[tuple[str, zx.Circuit]] = [(f"{sc_name}:greedy_had_commute", sc_circ)]
        c_tp = safe_teleport_reduce(sc_circ, timeout_s=30.0)
        if c_tp is not None:
            views.append((f"{sc_name}:teleport_greedy_had_commute", c_tp))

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
                if m < 8:
                    continue
                rows_m = [[cols[j][i] for j in range(m)] for i in range(len(active))]
                r = Mat2([row[:] for row in rows_m]).rank()
                dedup_m = len(_dedup_cols(cols))
                eligible_core = (r == 21) and (r < m <= 126) and (dedup_m <= 126)
                eligible_small = (1 <= r < 21) and (16 <= m <= 126) and (r < m) and (dedup_m <= 126)
                eligible = eligible_core or eligible_small
                print(
                    f"  (block_index={bidx}, r={r}, m={m}, raw_T={raw_t}, "
                    f"source='{view_name}', eligible_for_lns={eligible})",
                    flush=True,
                )
                all_blocks.append(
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
                        "dedup_m": dedup_m,
                        "raw_T": raw_t,
                        "eligible": eligible,
                        "is_core": eligible_core,
                    }
                )
                bidx += 1

    eligible_blocks = [b for b in all_blocks if b["eligible"]]
    # Prioritize core r=21 blocks first (tightest m first), then smaller blocks (largest m first)
    eligible_blocks.sort(key=lambda b: (0 if b["is_core"] else 1, b["m"] if b["is_core"] else -b["m"]))
    print(f"Audit summary: {len(all_blocks)} blocks with m>=8, {len(eligible_blocks)} eligible for LNS.", flush=True)

    # Step 2: Run parallel Sig1600 LNS (signature-cached), splice & clean up improvements
    print("\n=== Step 2: Parallel Sig1600 LNS + Mod-8 Splicing + Cleanup ===", flush=True)
    lns_cache: dict[
        tuple[int, int, tuple[tuple[int, ...], ...]],
        tuple[dict[str, Any] | None, dict[str, Any] | None, str],
    ] = {}
    rows: list[BlockRow] = []
    meta_runs: list[dict[str, Any]] = []
    best_verified_t = PREV_BEST_T
    best_verified_circ: zx.Circuit | None = None
    best_verified_row_idx = -1

    # Also track per-view best spliced improvements for combined view splicing
    view_improvements: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = {}

    for b in eligible_blocks:
        sig_key = (b["r"], b["m"], tuple(sorted(tuple(c) for c in b["cols"])))
        budget = CORE_BUDGET_S if b["is_core"] else SMALL_BUDGET_S
        hard_to = CORE_HARD_TIMEOUT_S if b["is_core"] else SMALL_HARD_TIMEOUT_S
        lbl = f"gf2^7_b{b['bidx']}_r{b['r']}_m{b['m']}"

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
                f"(r={b['r']}, m={b['m']}, raw_T={b['raw_T']}, budget={budget:.0f}s) ...",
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
            "is_core": b["is_core"],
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
            print(f"  -> FAILED/SKIP: {log_line}", flush=True)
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
            f"  -> Orig_m={summ['orig_m']} -> Best_m={summ['best_m']} | Saved={summ['saved']} "
            f"| {ri_str} | Sig_Verified={summ['sig_verified']} ({summ['runtime_s']:.2f}s)",
            flush=True,
        )

        final_t_str = "-"
        sv_str = "-"
        saved_path = "-"

        if imp is not None and imp.get("sig_verified") and imp["saved"] > 0:
            rec["qubits_used"] = imp["qubits_used"]
            rec["new_parity_cols"] = imp["new_parity_cols"]
            rep_gates, mod8_ok, n_cliff = synthesize_replacement_block(
                b["blk"], b["n_qubits"], b["active"], imp["new_parity_cols"]
            )
            rec["mod8_valid"] = mod8_ok
            rec["n_diag_cliffords"] = n_cliff
            if mod8_ok:
                view_improvements.setdefault(b["source"], []).append((b, imp))
                out_gates: list[zx.circuit.gates.Gate] = []
                for s2_idx, (b2, h2) in enumerate(b["segments"]):
                    if s2_idx == b["seg_idx"]:
                        out_gates.extend(rep_gates)
                    else:
                        out_gates.extend(b2)
                    out_gates.extend(h2)
                out_gates.extend(b["corr"])
                c_spliced = zx.Circuit(b["n_qubits"])
                c_spliced.gates = out_gates
                c_spliced = c_spliced.to_basic_gates()
                print(
                    f"  -> Spliced {lbl} (mod-8 valid, {n_cliff} diagonal Cliffords): T={c_spliced.tcount()}",
                    flush=True,
                )
                c_clean, traj = cleanup_quizx_adj(c_spliced, lbl)
                final_t = c_clean.tcount()
                final_t_str = str(final_t)
                rec["cleanup_trajectory"] = traj
                rec["final_circuit_t"] = final_t

                if final_t < best_verified_t:
                    print(f"  -> New candidate {final_t}T < {best_verified_t}T! Running 21q SV verification...", flush=True)
                    t_v = time.monotonic()
                    ok, min_ov, max_pd = verify_sv_21q_10(c_orig, c_clean)
                    sv_str = "SV_PASS(10)" if ok else "SV_FAIL"
                    rec["sv_verify"] = sv_str
                    rec["min_overlap"] = f"{min_ov:.15f}"
                    rec["max_phase_diff"] = f"{max_pd:.2e}"
                    print(
                        f"  -> [Verify 21q] {sv_str}: min_ov={min_ov:.15f}, max_pd={max_pd:.2e} "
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
            else:
                print("  -> [SKIP SPLICE] mod-8 difference not Clifford", flush=True)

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
                saved_path=saved_path,
            )
        )
        meta_runs.append(rec)

    # Also test combined splice per view if >=2 blocks improved in the same view!
    for view_name, imps in view_improvements.items():
        if len(imps) < 2:
            continue
        print(f"\n[Combined Splice] view='{view_name}' ({len(imps)} blocks improved)...", flush=True)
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
            print(f"  -> [Verify 21q combined] {sv_str}: min_ov={min_ov_str}, max_pd={max_pd:.2e}", flush=True)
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

    if best_verified_circ is not None and best_verified_t < PREV_BEST_T:
        OUT_QASM.parent.mkdir(parents=True, exist_ok=True)
        OUT_QASM.write_text(best_verified_circ.to_qasm(), encoding="utf-8")
        rel_path = str(OUT_QASM.relative_to(ROOT))
        if 0 <= best_verified_row_idx < len(rows):
            rows[best_verified_row_idx].saved_path = rel_path
        print(f"\n[SAVED WINNER] {rel_path} ({best_verified_t}T, delta={best_verified_t - PREV_BEST_T:+d} vs 214T)", flush=True)
    else:
        print(f"\n[NO WINNER] Did not strictly beat {PREV_BEST_T}T (verified).", flush=True)

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(
        json.dumps(
            {
                "circuit": "gf2^7_mult.qasm",
                "orig_t": c_orig.tcount(),
                "prev_best_t": PREV_BEST_T,
                "best_verified_t": best_verified_t,
                "saved_path": str(OUT_QASM.relative_to(ROOT)) if best_verified_circ is not None else "-",
                "elapsed_s": round(time.monotonic() - t_all, 2),
                "audit_blocks_m_ge_8": [
                    {k: v for k, v in b.items() if k not in ("segments", "corr", "blk", "active", "cols")}
                    for b in all_blocks
                ],
                "runs": meta_runs,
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

    print("\n" + _fmt(headers), flush=True)
    print("-+-".join("-" * w for w in widths), flush=True)
    for cells in body:
        print(_fmt(cells), flush=True)
    print(f"\nSaved JSON -> {OUT_JSON.relative_to(ROOT)} | Total elapsed: {time.monotonic() - t_all:.2f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
