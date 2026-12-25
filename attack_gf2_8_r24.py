#!/usr/bin/env python3
"""Attack gf2^8_mult (24q, orig=448T, QuiZX=264T) using upgraded Sig2368 (r<=24, m<=126)
parallel C++23 LNS solver on orig:teleport_greedy_had_commute (+ extra unique greedy blocks),
splice all improved blocks with exact mod-8 MultiLinearPoly + compensating Cliffords + F_2 CNOTs,
clean with QuiZX/adjoint, and verify via QuiZX identity check + lightweight 24q NumPy SV check.
"""

from __future__ import annotations

import gc
import json
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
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
    _quizx_verify_worker,
    quizx_simp_extract,
    run_in_fork,
    safe_teleport_reduce,
    sim_statevector_fast,
)

ROOT = Path(__file__).resolve().parent
SOLVER_EXE = ROOT / "lns_block_solver"
ORIG_PATH = ROOT / "circuits" / "qasm" / "gf2^8_mult.qasm"
OUT_QASM = ROOT / "results" / "verified_zx_qasm" / "gf2^8_mult_r24.qasm"
OUT_JSON = ROOT / "results" / "attack_gf2_8_r24.json"

PREV_BEST_T = 264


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
    if r == 0 or r > 24 or m <= r or m > 126:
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


def verify_24q(c_orig: zx.Circuit, c_new: zx.Circuit) -> tuple[str, bool, str, str]:
    """Verify 24q circuit:
    1) QuiZX full_simp(c_orig + c_new.adjoint()) identity check
    2) Lightweight 24q NumPy SV check on 4 basis states + 1 random superposition (if RAM permits)
    """
    n = c_orig.qubits
    t0 = time.monotonic()

    # 1. QuiZX exact identity check
    qz_ok = False
    res = run_in_fork(_quizx_verify_worker, (c_orig, c_new), timeout_s=30.0)
    if res is not None:
        st, is_id, err = res
        if st == "OK" and is_id:
            qz_ok = True
            print(f"    [Verify 24q] QuiZX identity EXACT_PASS ({time.monotonic() - t0:.2f}s)", flush=True)
        else:
            print(f"    [Verify 24q] QuiZX identity inconclusive (st={st}, is_id={is_id}, err={err})", flush=True)
    else:
        print("    [Verify 24q] QuiZX identity timed out (>30s)", flush=True)

    # 2. Lightweight 24q NumPy SV check (256 MB/state)
    total_ram_gb = 0.0
    try:
        out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip()
        total_ram_gb = int(out) / (1024**3)
    except Exception:
        total_ram_gb = 8.0

    sv_ok = False
    min_ov_str = "-"
    max_pd_str = "-"
    n_states_tested = 0
    if total_ram_gb >= 6.0:
        print(
            f"    [Verify 24q] Running NumPy SV check (total RAM={total_ram_gb:.1f} GB, ~256 MB/state)...",
            flush=True,
        )
        rng = np.random.default_rng(20261222)
        basis_inputs = [
            [0] * n,
            [1] * n,
            rng.integers(0, 2, size=n).tolist(),
            rng.integers(0, 2, size=n).tolist(),
        ]
        overlaps: list[float] = []
        phases: list[float] = []
        try:
            for i, bs in enumerate(basis_inputs, start=1):
                ts = time.monotonic()
                sv = np.zeros(1 << n, dtype=np.complex128)
                idx = 0
                for q, b in enumerate(bs):
                    if b:
                        idx |= 1 << (n - 1 - q)
                sv[idx] = 1.0
                s1 = sim_statevector_fast(c_orig, sv)
                s2 = sim_statevector_fast(c_new, sv)
                del sv
                z = complex(np.vdot(s1, s2))
                del s1, s2
                gc.collect()
                ov = abs(z)
                ph = float(np.angle(z))
                overlaps.append(ov)
                phases.append(ph)
                n_states_tested += 1
                print(
                    f"      [SV Basis {i}/4] ov={ov:.15f} phase={ph:+.6f} ({time.monotonic() - ts:.2f}s)",
                    flush=True,
                )

            if total_ram_gb >= 12.0:
                ts = time.monotonic()
                psi = rng.normal(size=1 << n) + 1j * rng.normal(size=1 << n)
                psi /= np.linalg.norm(psi)
                s1 = sim_statevector_fast(c_orig, psi)
                s2 = sim_statevector_fast(c_new, psi)
                del psi
                z = complex(np.vdot(s1, s2))
                del s1, s2
                gc.collect()
                ov = abs(z)
                ph = float(np.angle(z))
                overlaps.append(ov)
                phases.append(ph)
                n_states_tested += 1
                print(
                    f"      [SV Random 1/1] ov={ov:.15f} phase={ph:+.6f} ({time.monotonic() - ts:.2f}s)",
                    flush=True,
                )

            min_ov = min(overlaps)
            ref_ph = phases[-1]
            max_pd = max(abs((p - ref_ph + np.pi) % (2 * np.pi) - np.pi) for p in phases)
            min_ov_str = f"{min_ov:.15f}"
            max_pd_str = f"{max_pd:.2e}"
            sv_ok = min_ov > (1.0 - 1e-10) and max_pd < 1e-8
            print(
                f"    [Verify 24q] SV({n_states_tested}): {'PASS' if sv_ok else 'FAIL'} "
                f"min_ov={min_ov_str} max_pd={max_pd_str}",
                flush=True,
            )
        except MemoryError:
            print("    [Verify 24q] NumPy SV hit MemoryError; skipping remaining SV checks.", flush=True)
        except Exception as exc:
            print(f"    [Verify 24q] NumPy SV error: {type(exc).__name__}: {exc}", flush=True)

    if qz_ok and sv_ok:
        return f"EXACT+SV_PASS({n_states_tested})", True, min_ov_str, max_pd_str
    if qz_ok:
        return "EXACT_PASS", True, min_ov_str, max_pd_str
    if sv_ok:
        return f"SV_PASS({n_states_tested})", True, min_ov_str, max_pd_str
    if n_states_tested > 0 and not sv_ok:
        return "SV_FAIL", False, min_ov_str, max_pd_str
    return "UNVERIFIED", False, min_ov_str, max_pd_str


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


def _tp_budgets(r: int, m: int) -> tuple[float, float]:
    if r == 24 and m >= 100:
        return 180.0, 195.0
    if r >= 15 and m >= 28:
        return 60.0, 75.0
    return 30.0, 40.0


def main() -> int:
    t_all = time.monotonic()
    if not SOLVER_EXE.exists():
        print(f"ERROR: Missing {SOLVER_EXE}", file=sys.stderr, flush=True)
        return 1

    c_orig = zx.Circuit.load(str(ORIG_PATH)).to_basic_gates()
    print(
        f"Loaded {ORIG_PATH.relative_to(ROOT)}: q={c_orig.qubits}, orig_T={c_orig.tcount()}, "
        f"prev_best(QuiZX)={PREV_BEST_T}T",
        flush=True,
    )

    c_tp = safe_teleport_reduce(c_orig, timeout_s=30.0)
    if c_tp is None:
        print("ERROR: teleport_reduce failed on gf2^8_mult.qasm", file=sys.stderr, flush=True)
        return 1

    n_tp, segs_tp, corr_tp = decompose_greedy_segments(c_tp)
    n_g, segs_g, corr_g = decompose_greedy_segments(c_orig)

    # Collect eligible blocks from orig:teleport_greedy_had_commute (m>=16, r<=24, m<=126, m>r)
    tp_eligible: list[dict[str, Any]] = []
    for s_idx, (blk, _hads) in enumerate(segs_tp):
        if not blk:
            continue
        raw_t = sum(g.tcount() for g in blk if hasattr(g, "tcount"))
        if raw_t < 4:
            continue
        active, cols = block_parity_cols(blk, n_tp)
        m = len(cols)
        if m < 16 or m > 126:
            continue
        rows_m = [[cols[j][i] for j in range(m)] for i in range(len(active))]
        r = Mat2([row[:] for row in rows_m]).rank()
        dedup_m = len(_dedup_cols(cols))
        if 1 <= r <= 24 and r < m and dedup_m <= 126:
            tp_eligible.append(
                {
                    "source": "orig:teleport_greedy_had_commute",
                    "seg_idx": s_idx,
                    "r": r,
                    "m": m,
                    "dedup_m": dedup_m,
                    "raw_T": raw_t,
                    "active": active,
                    "cols": cols,
                    "blk": blk,
                }
            )
            print(f"  [TP eligible] seg={s_idx}: r={r}, m={m}, raw_T={raw_t}", flush=True)

    # Sort largest r/m first
    tp_eligible.sort(key=lambda b: (-b["r"], -b["m"]))

    rows: list[BlockRow] = []
    meta_runs: list[dict[str, Any]] = []
    lns_cache: dict[
        tuple[int, int, tuple[tuple[int, ...], ...]],
        tuple[dict[str, Any] | None, dict[str, Any] | None, str],
    ] = {}
    tp_improvements: dict[int, tuple[dict[str, Any], dict[str, Any]]] = {}

    # 1. Run parallel Sig2368 LNS on all eligible blocks in orig:teleport_greedy_had_commute
    print("\n=== Step 1: Parallel Sig2368 LNS on orig:teleport_greedy_had_commute ===", flush=True)
    for b in tp_eligible:
        budget, hard_to = _tp_budgets(b["r"], b["m"])
        lbl = f"gf2^8_tp_r{b['r']}_m{b['m']}"
        sig_key = (b["r"], b["m"], tuple(sorted(tuple(c) for c in b["cols"])))
        print(
            f"\n[{lbl}] seg={b['seg_idx']} (r={b['r']}, m={b['m']}, budget={budget:.0f}s, "
            f"hard_timeout={hard_to:.0f}s) ...",
            flush=True,
        )
        imp, summ, log_line = run_lns_block(
            b["active"], b["cols"], b["source"], lbl, budget_s=budget, hard_timeout_s=hard_to
        )
        lns_cache[sig_key] = (imp, summ, log_line)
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
        }
        if summ is None:
            print(f"  -> FAILED/SKIP: {log_line}", flush=True)
            rows.append(
                BlockRow(lbl, b["source"], b["r"], b["m"], b["m"], 0, log_line, 0.0, "FALSE", "-", "-", "-")
            )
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
            tp_improvements[b["seg_idx"]] = (b, imp)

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

    # 2. Optional 30s checks on selected unique orig:greedy_had_commute blocks (r=17,m=44; r=15,m=36; r=7,m=16)
    extra_targets = {(17, 44), (15, 36), (7, 16)}
    print("\n=== Step 2: Extra 30s Checks on Unique orig:greedy_had_commute Blocks ===", flush=True)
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
        if (r, m) not in extra_targets:
            continue
        sig_key = (r, m, tuple(sorted(tuple(c) for c in cols)))
        if sig_key in lns_cache:
            continue
        lbl = f"gf2^8_g_r{r}_m{m}"
        print(f"\n[{lbl}] seg={s_idx} (r={r}, m={m}, raw_T={raw_t}, budget=30s) ...", flush=True)
        imp, summ, log_line = run_lns_block(
            active, cols, "orig:greedy_had_commute", lbl, budget_s=30.0, hard_timeout_s=40.0
        )
        if log_line:
            print(f"  {log_line}", flush=True)
        if summ is not None:
            ri_str = f"{summ.get('restarts', 0)}/{summ.get('total_iters', 0)} ({summ.get('threads', 1)}t)"
            print(
                f"  -> Orig_m={summ['orig_m']} -> Best_m={summ['best_m']} | Saved={summ['saved']} "
                f"| {ri_str} | Sig_Verified={summ['sig_verified']} ({summ['runtime_s']:.2f}s)",
                flush=True,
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
            meta_runs.append(
                {
                    "block": lbl,
                    "source": "orig:greedy_had_commute",
                    "seg_idx": s_idx,
                    "r": r,
                    "orig_m": summ["orig_m"],
                    "best_m": summ["best_m"],
                    "saved": summ["saved"],
                    "restarts": summ.get("restarts", 0),
                    "total_iters": summ.get("total_iters", 0),
                    "threads": summ.get("threads", 1),
                    "runtime_s": summ["runtime_s"],
                    "sig_verified": summ["sig_verified"],
                }
            )

    # 3. Splice ALL improved blocks in orig:teleport_greedy_had_commute back, clean, verify, save
    final_t = PREV_BEST_T
    verify_str = "NO_IMPROVEMENT"
    min_ov_str = "-"
    max_pd_str = "-"
    saved_path = "-"
    cleanup_traj: list[int] = []

    if tp_improvements:
        print(
            f"\n=== Step 3: Combined Splice of {len(tp_improvements)} Improved TP Block(s) + Cleanup ===",
            flush=True,
        )
        rep_map: dict[int, list[zx.circuit.gates.Gate]] = {}
        total_cliff = 0
        total_saved = 0
        for s_idx, (b, imp) in tp_improvements.items():
            rep_gates, mod8_ok, n_cliff = synthesize_replacement_block(
                b["blk"], n_tp, b["active"], imp["new_parity_cols"]
            )
            if mod8_ok:
                rep_map[s_idx] = rep_gates
                total_cliff += n_cliff
                total_saved += imp["saved"]
                print(
                    f"  -> Prepared seg={s_idx} (r={b['r']}, {imp['orig_m']}->{imp['best_m']}, "
                    f"{n_cliff} diagonal Cliffords)",
                    flush=True,
                )
            else:
                print(f"  -> [SKIP SPLICE] seg={s_idx} mod-8 difference not Clifford", flush=True)

        if rep_map:
            out_gates: list[zx.circuit.gates.Gate] = []
            for s_idx, (blk, hads) in enumerate(segs_tp):
                out_gates.extend(rep_map[s_idx] if s_idx in rep_map else blk)
                out_gates.extend(hads)
            out_gates.extend(corr_tp)
            c_spliced = zx.Circuit(n_tp)
            c_spliced.gates = out_gates
            c_spliced = c_spliced.to_basic_gates()
            print(
                f"  -> Combined spliced circuit T={c_spliced.tcount()} "
                f"(total_saved={total_saved}, total_cliff={total_cliff})",
                flush=True,
            )

            c_clean, cleanup_traj = cleanup_quizx_adj(c_spliced, "gf2^8_tp_combined")
            final_t = c_clean.tcount()

            if final_t < PREV_BEST_T:
                verify_str, v_ok, min_ov_str, max_pd_str = verify_24q(c_orig, c_clean)
                if v_ok:
                    OUT_QASM.parent.mkdir(parents=True, exist_ok=True)
                    OUT_QASM.write_text(c_clean.to_qasm(), encoding="utf-8")
                    saved_path = str(OUT_QASM.relative_to(ROOT))
                    print(
                        f"\n  [SAVED WINNER] {saved_path} ({final_t}T, delta={final_t - PREV_BEST_T:+d}, {verify_str})",
                        flush=True,
                    )
                else:
                    print(f"\n  [NOT SAVED] {final_t}T verify={verify_str}", flush=True)
            else:
                verify_str = f"NOT_<{PREV_BEST_T}T"

            rows.append(
                BlockRow(
                    f"COMBINED({len(rep_map)})",
                    "orig:teleport_greedy_had_commute",
                    max(b["r"] for s, (b, _) in tp_improvements.items() if s in rep_map),
                    sum(imp["orig_m"] for s, (_, imp) in tp_improvements.items() if s in rep_map),
                    sum(imp["best_m"] for s, (_, imp) in tp_improvements.items() if s in rep_map),
                    total_saved,
                    "-",
                    0.0,
                    "TRUE",
                    str(final_t),
                    verify_str,
                    saved_path,
                )
            )

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(
        json.dumps(
            {
                "circuit": "gf2^8_mult.qasm",
                "orig_t": c_orig.tcount(),
                "prev_best_t": PREV_BEST_T,
                "final_t": final_t,
                "delta": final_t - PREV_BEST_T,
                "verify": verify_str,
                "min_overlap": min_ov_str,
                "max_phase_diff": max_pd_str,
                "cleanup_trajectory": cleanup_traj,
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
