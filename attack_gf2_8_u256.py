#!/usr/bin/env python3
"""Attack the two untouched r=24 cores of gf2^8_mult.qasm (24q, orig=448T, best=244T)
using upgraded Bits256 (m<=254) + Sig2368 (r<=24) parallel 8-thread C++23 LNS solver:
  (A) orig:greedy_had_commute: r=24, m=130 (240s) + r=17 m=44, r=15 m=36, r=7 m=16 (30s each)
  (B) quizx_264: r=24, m=242 (240s)
Splice improved blocks with exact mod-8 MultiLinearPoly + compensating Cliffords + F_2 CNOTs,
clean with QuiZX/adjoint, verify winner < 244T with 24q NumPy SV (4 basis + 1 random), and save.
"""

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
    block_parity_cols,
    decompose_greedy_segments,
    synthesize_replacement_block,
)
from attack_gf2_6_lns import _dedup_cols
from attack_gf2_8_r24 import cleanup_quizx_adj, verify_24q
from push_gf2_mult import _dummy_block
from scale_batch import quizx_simp_extract

ROOT = Path(__file__).resolve().parent
SOLVER_EXE = ROOT / "lns_block_solver"
ORIG_PATH = ROOT / "circuits" / "qasm" / "gf2^8_mult.qasm"
OUT_QASM = ROOT / "results" / "verified_zx_qasm" / "gf2^8_mult_u256.qasm"
OUT_JSON = ROOT / "results" / "attack_gf2_8_u256.json"

PREV_BEST_T = 244
CORE_BUDGET_S = 240.0
CORE_HARD_TIMEOUT_S = 260.0
SMALL_BUDGET_S = 30.0
SMALL_HARD_TIMEOUT_S = 40.0


def run_lns_block_u256(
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
    if len(dedup) > 254:
        return None, None, f"SKIP dedup_m={len(dedup)}>254"
    rows = [[cols[j][i] for j in range(m)] for i in range(n)]
    r = Mat2([row[:] for row in rows]).rank()
    if r == 0 or r > 24 or m <= r or m > 254:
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


def main() -> int:
    t_all = time.monotonic()
    if not SOLVER_EXE.exists():
        print(f"ERROR: Missing {SOLVER_EXE}", file=sys.stderr, flush=True)
        return 1

    c_orig = zx.Circuit.load(str(ORIG_PATH)).to_basic_gates()
    print(
        f"Loaded {ORIG_PATH.relative_to(ROOT)}: q={c_orig.qubits}, orig_T={c_orig.tcount()}, "
        f"prev_best={PREV_BEST_T}T",
        flush=True,
    )

    c_qz = quizx_simp_extract(c_orig)
    if c_qz is None:
        print("ERROR: QuiZX extraction failed on gf2^8_mult.qasm", file=sys.stderr, flush=True)
        return 1
    print(f"Built quizx_264: q={c_qz.qubits}, T={c_qz.tcount()}", flush=True)

    rows: list[BlockRow] = []
    meta_runs: list[dict[str, Any]] = []
    candidates: list[tuple[int, int, str, zx.Circuit]] = []  # (final_t, row_idx, label, circ)

    # ------------------------------------------------------------------
    # (A) orig:greedy_had_commute (r=24,m=130 + r=17,m=44 + r=15,m=36 + r=7,m=16)
    # ------------------------------------------------------------------
    print("\n=== (A) orig:greedy_had_commute ===", flush=True)
    n_g, segs_g, corr_g = decompose_greedy_segments(c_orig)
    target_g = {(24, 130), (17, 44), (15, 36), (7, 16)}
    g_imps: dict[int, tuple[dict[str, Any], dict[str, Any]]] = {}

    for s_idx, (blk, _hads) in enumerate(segs_g):
        if not blk:
            continue
        raw_t = sum(g.tcount() for g in blk if hasattr(g, "tcount"))
        if raw_t < 4:
            continue
        active, cols = block_parity_cols(blk, n_g)
        m = len(cols)
        if m == 0:
            continue
        rows_m = [[cols[j][i] for j in range(m)] for i in range(len(active))]
        r = Mat2([row[:] for row in rows_m]).rank()
        if (r, m) not in target_g:
            continue

        is_core = (r == 24)
        budget = CORE_BUDGET_S if is_core else SMALL_BUDGET_S
        hard_to = CORE_HARD_TIMEOUT_S if is_core else SMALL_HARD_TIMEOUT_S
        lbl = f"gf2^8_g_r{r}_m{m}"
        print(
            f"\n[{lbl}] seg={s_idx} (r={r}, m={m}, raw_T={raw_t}, budget={budget:.0f}s, "
            f"hard_timeout={hard_to:.0f}s) ...",
            flush=True,
        )
        imp, summ, log_line = run_lns_block_u256(
            active, cols, "orig:greedy_had_commute", lbl, budget_s=budget, hard_timeout_s=hard_to
        )
        if log_line:
            print(f"  {log_line}", flush=True)

        rec: dict[str, Any] = {
            "block": lbl,
            "source": "orig:greedy_had_commute",
            "seg_idx": s_idx,
            "r": r,
            "orig_m": m,
            "best_m": m,
            "saved": 0,
            "restarts": 0,
            "total_iters": 0,
            "threads": 0,
            "runtime_s": 0.0,
            "sig_verified": False,
        }
        if summ is None:
            print(f"  -> FAILED/SKIP: {log_line}", flush=True)
            rows.append(BlockRow(lbl, "orig:greedy_had_commute", r, m, m, 0, log_line, 0.0, "FALSE", "-", "-", "-"))
            meta_runs.append(rec)
            continue

        ri_str = f"{summ.get('restarts', 0)}/{summ.get('total_iters', 0)} ({summ.get('threads', 1)}t)"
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
            g_imps[s_idx] = (
                {"blk": blk, "active": active, "r": r, "m": m},
                imp,
            )

        rows.append(
            BlockRow(
                lbl,
                "orig:greedy_had_commute",
                r,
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

    if g_imps:
        print(f"\n  [Splice (A)] Combining {len(g_imps)} improved block(s) in orig:greedy_had_commute...", flush=True)
        rep_map: dict[int, list[zx.circuit.gates.Gate]] = {}
        tot_saved = 0
        tot_cliff = 0
        for s_idx, (binfo, imp) in g_imps.items():
            rep_gates, mod8_ok, n_cliff = synthesize_replacement_block(
                binfo["blk"], n_g, binfo["active"], imp["new_parity_cols"]
            )
            if mod8_ok:
                rep_map[s_idx] = rep_gates
                tot_saved += imp["saved"]
                tot_cliff += n_cliff
                print(
                    f"    -> seg={s_idx} (r={binfo['r']}, {imp['orig_m']}->{imp['best_m']}, "
                    f"{n_cliff} diagonal Cliffords)",
                    flush=True,
                )
            else:
                print(f"    -> [SKIP SPLICE] seg={s_idx} mod-8 difference not Clifford", flush=True)

        if rep_map:
            out_gates: list[zx.circuit.gates.Gate] = []
            for s_idx, (blk, hads) in enumerate(segs_g):
                out_gates.extend(rep_map[s_idx] if s_idx in rep_map else blk)
                out_gates.extend(hads)
            out_gates.extend(corr_g)
            c_sp = zx.Circuit(n_g)
            c_sp.gates = out_gates
            c_sp = c_sp.to_basic_gates()
            print(f"    -> Spliced (A) raw T={c_sp.tcount()} (saved={tot_saved}, cliff={tot_cliff})", flush=True)
            c_cl, traj = cleanup_quizx_adj(c_sp, "gf2^8_g_combined")
            final_t = c_cl.tcount()
            r_idx = len(rows)
            rows.append(
                BlockRow(
                    f"COMBINED_G({len(rep_map)})",
                    "orig:greedy_had_commute",
                    max(binfo["r"] for s, (binfo, _) in g_imps.items() if s in rep_map),
                    sum(imp["orig_m"] for s, (_, imp) in g_imps.items() if s in rep_map),
                    sum(imp["best_m"] for s, (_, imp) in g_imps.items() if s in rep_map),
                    tot_saved,
                    "-",
                    0.0,
                    "TRUE",
                    str(final_t),
                    "PENDING",
                    "-",
                )
            )
            meta_runs.append(
                {
                    "block": f"COMBINED_G({len(rep_map)})",
                    "source": "orig:greedy_had_commute",
                    "raw_spliced_t": c_sp.tcount(),
                    "cleanup_trajectory": traj,
                    "final_circuit_t": final_t,
                }
            )
            candidates.append((final_t, r_idx, "orig:greedy_had_commute", c_cl))

    # ------------------------------------------------------------------
    # (B) quizx_264 (r=24, m=242)
    # ------------------------------------------------------------------
    print("\n=== (B) quizx_264:greedy_had_commute ===", flush=True)
    n_q, segs_q, corr_q = decompose_greedy_segments(c_qz)
    for s_idx, (blk, _hads) in enumerate(segs_q):
        if not blk:
            continue
        raw_t = sum(g.tcount() for g in blk if hasattr(g, "tcount"))
        if raw_t < 4:
            continue
        active, cols = block_parity_cols(blk, n_q)
        m = len(cols)
        if m < 100:
            continue
        rows_m = [[cols[j][i] for j in range(m)] for i in range(len(active))]
        r = Mat2([row[:] for row in rows_m]).rank()
        lbl = f"gf2^8_qz_r{r}_m{m}"
        print(
            f"\n[{lbl}] seg={s_idx} (r={r}, m={m}, raw_T={raw_t}, budget={CORE_BUDGET_S:.0f}s, "
            f"hard_timeout={CORE_HARD_TIMEOUT_S:.0f}s) ...",
            flush=True,
        )
        imp, summ, log_line = run_lns_block_u256(
            active, cols, "quizx_264", lbl, budget_s=CORE_BUDGET_S, hard_timeout_s=CORE_HARD_TIMEOUT_S
        )
        if log_line:
            print(f"  {log_line}", flush=True)

        rec = {
            "block": lbl,
            "source": "quizx_264",
            "seg_idx": s_idx,
            "r": r,
            "orig_m": m,
            "best_m": m,
            "saved": 0,
            "restarts": 0,
            "total_iters": 0,
            "threads": 0,
            "runtime_s": 0.0,
            "sig_verified": False,
        }
        if summ is None:
            print(f"  -> FAILED/SKIP: {log_line}", flush=True)
            rows.append(BlockRow(lbl, "quizx_264", r, m, m, 0, log_line, 0.0, "FALSE", "-", "-", "-"))
            meta_runs.append(rec)
            continue

        ri_str = f"{summ.get('restarts', 0)}/{summ.get('total_iters', 0)} ({summ.get('threads', 1)}t)"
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
        ver_str = "-"
        if imp is not None and imp.get("sig_verified") and imp["saved"] > 0:
            rec["qubits_used"] = imp["qubits_used"]
            rec["new_parity_cols"] = imp["new_parity_cols"]
            rep_gates, mod8_ok, n_cliff = synthesize_replacement_block(
                blk, n_q, active, imp["new_parity_cols"]
            )
            rec["mod8_valid"] = mod8_ok
            rec["n_diag_cliffords"] = n_cliff
            if mod8_ok:
                out_gates = []
                for s2_idx, (b2, h2) in enumerate(segs_q):
                    out_gates.extend(rep_gates if s2_idx == s_idx else b2)
                    out_gates.extend(h2)
                out_gates.extend(corr_q)
                c_sp = zx.Circuit(n_q)
                c_sp.gates = out_gates
                c_sp = c_sp.to_basic_gates()
                print(
                    f"  -> Spliced (B) raw T={c_sp.tcount()} (mod-8 valid, {n_cliff} diagonal Cliffords)",
                    flush=True,
                )
                c_cl, traj = cleanup_quizx_adj(c_sp, lbl)
                final_t = c_cl.tcount()
                final_t_str = str(final_t)
                ver_str = "PENDING"
                rec["cleanup_trajectory"] = traj
                rec["final_circuit_t"] = final_t
                candidates.append((final_t, len(rows), "quizx_264", c_cl))
            else:
                print("  -> [SKIP SPLICE] mod-8 difference not Clifford", flush=True)

        rows.append(
            BlockRow(
                lbl,
                "quizx_264",
                r,
                summ["orig_m"],
                summ["best_m"],
                summ["saved"],
                ri_str,
                summ["runtime_s"],
                "TRUE" if summ["sig_verified"] else "FALSE",
                final_t_str,
                ver_str,
                "-",
            )
        )
        meta_runs.append(rec)

    # ------------------------------------------------------------------
    # Verify best candidate strictly < 244T and save
    # ------------------------------------------------------------------
    best_t = PREV_BEST_T
    best_verify = "NO_IMPROVEMENT"
    min_ov_str = "-"
    max_pd_str = "-"
    saved_path = "-"

    candidates.sort(key=lambda x: x[0])
    if candidates and candidates[0][0] < PREV_BEST_T:
        for cand_t, r_idx, c_lbl, c_circ in candidates:
            if cand_t >= PREV_BEST_T:
                rows[r_idx].verify = f"NOT_<{PREV_BEST_T}T"
                continue
            print(
                f"\n=== Verifying Best Candidate [{c_lbl}] ({cand_t}T < {PREV_BEST_T}T) vs orig {c_orig.tcount()}T ===",
                flush=True,
            )
            v_str, v_ok, ov_s, pd_s = verify_24q(c_orig, c_circ)
            rows[r_idx].verify = v_str
            if v_ok:
                best_t = cand_t
                best_verify = v_str
                min_ov_str = ov_s
                max_pd_str = pd_s
                OUT_QASM.parent.mkdir(parents=True, exist_ok=True)
                OUT_QASM.write_text(c_circ.to_qasm(), encoding="utf-8")
                saved_path = str(OUT_QASM.relative_to(ROOT))
                rows[r_idx].saved_path = saved_path
                print(
                    f"  [SAVED WINNER] {saved_path} ({best_t}T, delta={best_t - PREV_BEST_T:+d}, {v_str})",
                    flush=True,
                )
                break
            print(f"  [NOT SAVED] {c_lbl} verify={v_str}", flush=True)
    else:
        print(f"\n=== No candidate strictly beat {PREV_BEST_T}T ===", flush=True)

    for r in rows:
        if r.verify == "PENDING":
            r.verify = f"NOT_<{best_t}T"

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(
        json.dumps(
            {
                "circuit": "gf2^8_mult.qasm",
                "orig_t": c_orig.tcount(),
                "prev_best_t": PREV_BEST_T,
                "best_t": best_t,
                "delta": best_t - PREV_BEST_T,
                "verify": best_verify,
                "min_overlap": min_ov_str,
                "max_phase_diff": max_pd_str,
                "saved_path": saved_path,
                "elapsed_s": round(time.monotonic() - t_all, 2),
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
