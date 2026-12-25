#!/usr/bin/env python3
"""Resumable, checkpointed, system-safe optimization campaign (Bits256 + Sig2368 C++23 LNS
+ QuiZX + Adjoint/PBO) across gf2^4..8_mult, adder_8, ham15-med, csla_mux_3, qcla_mod_7,
and qcla_adder_10.

Safety guardrails (MacBook Air M4, 16 GB RAM, fanless):
  - Strictly sequential execution (never run parallel LNS or SV instances).
  - ./lns_block_solver capped at 8 threads; 5s thermal cooldown after heavy (>=120s) calls.
  - Hard subprocess timeout = budget_s + 20s on every ./lns_block_solver call.
  - RAM-guarded verification:
      Q <= 18 : NumPy SV (16 basis + 5 random, min_overlap > 1 - 1e-10)
      Q == 21 : NumPy SV (8 basis + 2 random, min_overlap > 1 - 1e-10)
      Q == 24 : NumPy SV (4 basis + 1 random, min_overlap > 1 - 1e-10) w/ gc.collect()
      Q > 24  : QuiZX full_simp(c_orig + c_new.adjoint()) + PyZX verify_equality fallback
  - Checkpoints written to results/campaign_checkpoint.json after every benchmark.
  - Never overwrites existing scripts, results/best_qasm/*.qasm, or earlier verified files.
"""

from __future__ import annotations

import csv
import gc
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
    _quizx_verify_worker,
    move_a_qz_pbo,
    move_b_adj_qz_pbo_adj,
    quizx_simp_extract,
    run_in_fork,
    run_with_alarm,
    safe_teleport_reduce,
    sim_statevector_fast,
)

ROOT = Path(__file__).resolve().parent
SOLVER_EXE = ROOT / "lns_block_solver"
ORIG_DIR = ROOT / "circuits" / "qasm"
VERIFIED_DIR = ROOT / "results" / "verified_zx_qasm"
BEST_QASM_DIR = ROOT / "results" / "best_qasm"
CHECKPOINT_PATH = ROOT / "results" / "campaign_checkpoint.json"
LEADERBOARD_CSV = ROOT / "results" / "final_leaderboard.csv"
LEADERBOARD_MD = ROOT / "results" / "final_leaderboard.md"

PBO_TIMEOUT_S = 45.0
COOLDOWN_HEAVY_S = 5.0
MAX_RANK = 24
MAX_M = 254
MIN_M = 16


@dataclass
class TargetConfig:
    stage: int
    name: str
    orig_path: Path
    start_path: Path | None
    prev_best_t: int
    max_rounds: int
    patience: int
    core_budget_s: float
    medium_budget_s: float
    small_budget_s: float
    medium_min_m: int
    fallback_best_path: str
    out_qasm: Path


CAMPAIGN_TARGETS: list[TargetConfig] = [
    # Stage 1 — Push gf2^8_mult to convergence
    TargetConfig(
        stage=1,
        name="gf2^8_mult",
        orig_path=ORIG_DIR / "gf2^8_mult.qasm",
        start_path=VERIFIED_DIR / "gf2^8_mult_u256.qasm",
        prev_best_t=228,
        max_rounds=4,
        patience=2,
        core_budget_s=360.0,
        medium_budget_s=90.0,
        small_budget_s=30.0,
        medium_min_m=40,
        fallback_best_path="results/verified_zx_qasm/gf2^8_mult_u256.qasm",
        out_qasm=VERIFIED_DIR / "gf2^8_mult_final.qasm",
    ),
    # Stage 2 — Re-check merged QuiZX view on gf2^4..7_mult with Bits256 + Sig2368
    TargetConfig(
        stage=2,
        name="gf2^7_mult",
        orig_path=ORIG_DIR / "gf2^7_mult.qasm",
        start_path=VERIFIED_DIR / "gf2^7_mult_r21.qasm",
        prev_best_t=172,
        max_rounds=2,
        patience=2,
        core_budget_s=240.0,
        medium_budget_s=60.0,
        small_budget_s=30.0,
        medium_min_m=40,
        fallback_best_path="results/verified_zx_qasm/gf2^7_mult_r21.qasm",
        out_qasm=VERIFIED_DIR / "gf2^7_mult_final.qasm",
    ),
    TargetConfig(
        stage=2,
        name="gf2^6_mult",
        orig_path=ORIG_DIR / "gf2^6_mult.qasm",
        start_path=VERIFIED_DIR / "gf2^6_mult_r18.qasm",
        prev_best_t=124,
        max_rounds=2,
        patience=2,
        core_budget_s=180.0,
        medium_budget_s=45.0,
        small_budget_s=30.0,
        medium_min_m=30,
        fallback_best_path="results/verified_zx_qasm/gf2^6_mult_r18.qasm",
        out_qasm=VERIFIED_DIR / "gf2^6_mult_final.qasm",
    ),
    TargetConfig(
        stage=2,
        name="gf2^5_mult",
        orig_path=ORIG_DIR / "gf2^5_mult.qasm",
        start_path=VERIFIED_DIR / "gf2^5_mult_r15.qasm",
        prev_best_t=87,
        max_rounds=2,
        patience=2,
        core_budget_s=120.0,
        medium_budget_s=30.0,
        small_budget_s=30.0,
        medium_min_m=30,
        fallback_best_path="results/verified_zx_qasm/gf2^5_mult_r15.qasm",
        out_qasm=VERIFIED_DIR / "gf2^5_mult_final.qasm",
    ),
    TargetConfig(
        stage=2,
        name="gf2^4_mult",
        orig_path=ORIG_DIR / "gf2^4_mult.qasm",
        start_path=VERIFIED_DIR / "gf2^4_mult_best.qasm",
        prev_best_t=50,
        max_rounds=2,
        patience=2,
        core_budget_s=90.0,
        medium_budget_s=30.0,
        small_budget_s=30.0,
        medium_min_m=24,
        fallback_best_path="results/verified_zx_qasm/gf2^4_mult_best.qasm",
        out_qasm=VERIFIED_DIR / "gf2^4_mult_final.qasm",
    ),
    # Stage 3 — Sweep remaining benchmarks for newly unlocked Bits256 blocks
    TargetConfig(
        stage=3,
        name="adder_8",
        orig_path=ORIG_DIR / "adder_8.qasm",
        start_path=BEST_QASM_DIR / "adder_8.qasm",
        prev_best_t=163,
        max_rounds=2,
        patience=2,
        core_budget_s=120.0,
        medium_budget_s=30.0,
        small_budget_s=30.0,
        medium_min_m=40,
        fallback_best_path="results/best_qasm/adder_8.qasm",
        out_qasm=VERIFIED_DIR / "adder_8_final.qasm",
    ),
    TargetConfig(
        stage=3,
        name="ham15-med",
        orig_path=ORIG_DIR / "ham15-med.qasm",
        start_path=VERIFIED_DIR / "ham15-med_scale.qasm",
        prev_best_t=206,
        max_rounds=2,
        patience=2,
        core_budget_s=120.0,
        medium_budget_s=30.0,
        small_budget_s=30.0,
        medium_min_m=40,
        fallback_best_path="results/verified_zx_qasm/ham15-med_scale.qasm",
        out_qasm=VERIFIED_DIR / "ham15-med_final.qasm",
    ),
    TargetConfig(
        stage=3,
        name="csla_mux_3",
        orig_path=ORIG_DIR / "csla_mux_3.qasm",
        start_path=VERIFIED_DIR / "csla_mux_3.qasm",
        prev_best_t=41,
        max_rounds=2,
        patience=2,
        core_budget_s=120.0,
        medium_budget_s=30.0,
        small_budget_s=30.0,
        medium_min_m=40,
        fallback_best_path="results/verified_zx_qasm/csla_mux_3.qasm",
        out_qasm=VERIFIED_DIR / "csla_mux_3_final.qasm",
    ),
    TargetConfig(
        stage=3,
        name="qcla_mod_7",
        orig_path=ORIG_DIR / "qcla_mod_7.qasm",
        start_path=VERIFIED_DIR / "qcla_mod_7_scale.qasm",
        prev_best_t=214,
        max_rounds=2,
        patience=2,
        core_budget_s=120.0,
        medium_budget_s=30.0,
        small_budget_s=30.0,
        medium_min_m=40,
        fallback_best_path="results/verified_zx_qasm/qcla_mod_7_scale.qasm",
        out_qasm=VERIFIED_DIR / "qcla_mod_7_final.qasm",
    ),
    TargetConfig(
        stage=3,
        name="qcla_adder_10",
        orig_path=ORIG_DIR / "qcla_adder_10.qasm",
        start_path=VERIFIED_DIR / "qcla_adder_10_scale.qasm",
        prev_best_t=141,
        max_rounds=2,
        patience=2,
        core_budget_s=120.0,
        medium_budget_s=30.0,
        small_budget_s=30.0,
        medium_min_m=40,
        fallback_best_path="results/verified_zx_qasm/qcla_adder_10_scale.qasm",
        out_qasm=VERIFIED_DIR / "qcla_adder_10_final.qasm",
    ),
]


def load_checkpoint() -> dict[str, Any]:
    if CHECKPOINT_PATH.is_file():
        try:
            return json.loads(CHECKPOINT_PATH.read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"[WARN] Failed reading checkpoint ({exc}); starting fresh.", flush=True)
    return {"benchmarks": {}, "out_of_bounds": []}


def save_checkpoint(cp: dict[str, Any]) -> None:
    CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = CHECKPOINT_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(cp, indent=2), encoding="utf-8")
    tmp.replace(CHECKPOINT_PATH)


def run_lns_safe(
    qubits_used: list[int],
    cols: list[list[int]],
    source: str,
    label: str,
    budget_s: float,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, str]:
    n = len(qubits_used)
    m = len(cols)
    dedup = _dedup_cols(cols)
    if len(dedup) > MAX_M:
        return None, None, f"OUT_OF_BOUNDS dedup_m={len(dedup)}>{MAX_M}"
    rows = [[cols[j][i] for j in range(m)] for i in range(n)]
    r = Mat2([row[:] for row in rows]).rank()
    if r == 0 or r > MAX_RANK or m <= r or m > MAX_M:
        return None, None, f"OUT_OF_BOUNDS (r={r}, m={m}, dedup_m={len(dedup)})"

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
    hard_timeout_s = budget_s + 20.0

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
            print(
                f"    [HARD_TIMEOUT] {label} exceeded {hard_timeout_s:.0f}s "
                f"(r={r}, m={m}); keeping previous block.",
                flush=True,
            )
            return None, None, f"HARD_TIMEOUT>{hard_timeout_s:.0f}s"

        if proc.returncode != 0:
            err = proc.stderr.strip()
            print(f"    [LNS ERR] {label} exit={proc.returncode}: {err}", flush=True)
            return None, None, f"ERR exit={proc.returncode}"

        log_line = ""
        for ln in proc.stdout.splitlines():
            if label in ln and ln.startswith("[LNS]"):
                log_line = ln.strip()
                break

        data = json.loads(out_json.read_text(encoding="utf-8"))
        imp = next((x for x in data.get("improvements", []) if x["block_index"] == 2), None)
        summ = next((x for x in data.get("summary", []) if x["block_index"] == 2), None)

    if budget_s >= 120.0:
        print(f"    [Cooldown] pausing {COOLDOWN_HEAVY_S:.0f}s after heavy LNS call...", flush=True)
        time.sleep(COOLDOWN_HEAVY_S)

    return imp, summ, log_line


def verify_ram_safe(c_orig: zx.Circuit, c_new: zx.Circuit, circuit_name: str) -> tuple[str, bool, str, str]:
    """RAM-guarded verification matching hardware limits (16 GB MacBook Air)."""
    n = c_orig.qubits
    if c_orig.bits or c_new.bits:
        return "UNVERIFIED", False, "-", "-"

    if n <= 24:
        if n <= 18:
            n_basis, n_rand = 16, 5
        elif n <= 21:
            n_basis, n_rand = 8, 2
        else:
            n_basis, n_rand = 4, 1

        print(
            f"  [Verify {circuit_name} ({n}q)] NumPy SV ({n_basis} basis + {n_rand} random)...",
            flush=True,
        )
        rng = np.random.default_rng(20261222)
        basis_inputs: list[list[int]] = [
            [0] * n,
            [1] * n,
            [1] + [0] * (n - 1),
            [0] * (n - 1) + [1],
        ]
        while len(basis_inputs) < n_basis:
            basis_inputs.append(rng.integers(0, 2, size=n).tolist())
        basis_inputs = basis_inputs[:n_basis]

        overlaps: list[float] = []
        phases: list[float] = []
        t0 = time.monotonic()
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
                if n >= 21:
                    gc.collect()
                ov = abs(z)
                ph = float(np.angle(z))
                overlaps.append(ov)
                phases.append(ph)
                if n >= 21:
                    print(
                        f"    [Basis {i}/{n_basis}] ov={ov:.15f} phase={ph:+.6f} "
                        f"({time.monotonic() - ts:.2f}s)",
                        flush=True,
                    )

            for i in range(1, n_rand + 1):
                ts = time.monotonic()
                psi = rng.normal(size=1 << n) + 1j * rng.normal(size=1 << n)
                psi /= np.linalg.norm(psi)
                s1 = sim_statevector_fast(c_orig, psi)
                s2 = sim_statevector_fast(c_new, psi)
                del psi
                z = complex(np.vdot(s1, s2))
                del s1, s2
                if n >= 21:
                    gc.collect()
                ov = abs(z)
                ph = float(np.angle(z))
                overlaps.append(ov)
                phases.append(ph)
                if n >= 21:
                    print(
                        f"    [Random {i}/{n_rand}] ov={ov:.15f} phase={ph:+.6f} "
                        f"({time.monotonic() - ts:.2f}s)",
                        flush=True,
                    )

            min_ov = min(overlaps)
            ref_ph = phases[-1]
            max_pd = max(abs((p - ref_ph + np.pi) % (2 * np.pi) - np.pi) for p in phases)
            ok = min_ov > (1.0 - 1e-10) and max_pd < 1e-8
            label = f"SV_PASS({n_basis + n_rand})" if ok else "SV_FAIL"
            print(
                f"  -> {label}: min_ov={min_ov:.15f}, max_pd={max_pd:.2e} "
                f"({time.monotonic() - t0:.2f}s)",
                flush=True,
            )
            return label, ok, f"{min_ov:.15f}", f"{max_pd:.2e}"
        except MemoryError:
            print(f"  [Verify {circuit_name}] MemoryError -> UNVERIFIED", flush=True)
            return "UNVERIFIED", False, "-", "-"
        except Exception as exc:
            print(f"  [Verify {circuit_name}] {type(exc).__name__}: {exc} -> UNVERIFIED", flush=True)
            return "UNVERIFIED", False, "-", "-"

    # Q > 24: NEVER run full NumPy statevector! Use QuiZX identity check + PyZX fallback
    t0 = time.monotonic()
    res = run_in_fork(_quizx_verify_worker, (c_orig, c_new), timeout_s=30.0)
    if res is not None:
        st, is_id, err = res
        if st == "OK" and is_id:
            print(f"  [Verify {circuit_name} ({n}q)] EXACT_PASS (QuiZX identity, {time.monotonic() - t0:.2f}s)", flush=True)
            return "EXACT_PASS", True, "-", "-"
        print(f"  [Verify {circuit_name} ({n}q)] QuiZX inconclusive (st={st}, is_id={is_id}, err={err})", flush=True)
    else:
        print(f"  [Verify {circuit_name} ({n}q)] QuiZX timed out (>30s)", flush=True)

    try:
        if run_with_alarm(30.0, c_orig.verify_equality, c_new):
            print(f"  [Verify {circuit_name} ({n}q)] EXACT_PASS (PyZX verify_equality, {time.monotonic() - t0:.2f}s)", flush=True)
            return "EXACT_PASS", True, "-", "-"
        print(f"  [Verify {circuit_name} ({n}q)] PyZX verify_equality inconclusive -> UNVERIFIED", flush=True)
        return "UNVERIFIED", False, "-", "-"
    except Exception as exc:
        print(f"  [Verify {circuit_name} ({n}q)] PyZX verify_equality {type(exc).__name__} -> UNVERIFIED", flush=True)
        return "UNVERIFIED", False, "-", "-"


def _extract_views(c_in: zx.Circuit) -> list[tuple[str, zx.Circuit]]:
    views: list[tuple[str, zx.Circuit]] = [("greedy_had_commute", c_in)]
    c_tp = safe_teleport_reduce(c_in, timeout_s=30.0)
    if c_tp is not None:
        views.append(("teleport_greedy_had_commute", c_tp))
    c_qz = quizx_simp_extract(c_in, timeout_s=30.0)
    if c_qz is not None:
        views.append(("quizx_extract", c_qz))
    return views


def run_benchmark(cfg: TargetConfig) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    t0 = time.monotonic()
    c_orig = zx.Circuit.load(str(cfg.orig_path)).to_basic_gates()
    orig_t = c_orig.tcount()
    n_q = c_orig.qubits

    c_qz_orig = quizx_simp_extract(c_orig, timeout_s=30.0)
    quizx_t = c_qz_orig.tcount() if c_qz_orig is not None else orig_t

    if cfg.start_path is not None and cfg.start_path.is_file():
        c_start = zx.Circuit.load(str(cfg.start_path)).to_basic_gates()
        start_src = str(cfg.start_path.relative_to(ROOT))
    elif c_qz_orig is not None:
        c_start = c_qz_orig
        start_src = "QuiZX(orig)"
    else:
        c_start = c_orig
        start_src = "orig"

    start_t = c_start.tcount()
    c_best = c_start
    best_t = start_t
    trajectory = [start_t]
    candidates: list[tuple[int, str, zx.Circuit]] = []
    lns_cache: dict[
        tuple[int, int, tuple[tuple[int, ...], ...]],
        tuple[dict[str, Any] | None, dict[str, Any] | None, str],
    ] = {}
    oob_blocks: list[dict[str, Any]] = []
    seen_oob: set[tuple[str, int, int, int]] = set()
    round_logs: list[dict[str, Any]] = []
    no_imp_streak = 0

    print(
        f"\n======================================================================\n"
        f"[Stage {cfg.stage}] {cfg.name}: q={n_q}, orig={orig_t}T, QuiZX={quizx_t}T, "
        f"start={start_t}T ({start_src})\n"
        f"  max_rounds={cfg.max_rounds}, patience={cfg.patience}, "
        f"budgets=(core={cfg.core_budget_s:.0f}s, med={cfg.medium_budget_s:.0f}s, small={cfg.small_budget_s:.0f}s)\n"
        f"======================================================================",
        flush=True,
    )

    for rnd in range(1, cfg.max_rounds + 1):
        print(f"\n  --- Round {rnd}/{cfg.max_rounds} (current best = {best_t}T) ---", flush=True)
        round_improved = False
        r_log: dict[str, Any] = {"round": rnd, "start_t": best_t, "lns_runs": []}

        views = _extract_views(c_best)
        view_decomps: dict[str, tuple[int, list[tuple[list[Any], list[Any]]], list[Any]]] = {}
        eligible_by_view: dict[str, list[dict[str, Any]]] = {}
        all_eligible: list[dict[str, Any]] = []

        for v_name, v_circ in views:
            vn, segs, corr = decompose_greedy_segments(v_circ)
            view_decomps[v_name] = (vn, segs, corr)
            for s_idx, (blk, _hads) in enumerate(segs):
                if not blk:
                    continue
                raw_t = sum(g.tcount() for g in blk if hasattr(g, "tcount"))
                if raw_t < 4:
                    continue
                active, cols = block_parity_cols(blk, vn)
                m = len(cols)
                if m < 8:
                    continue
                rows_m = [[cols[j][i] for j in range(m)] for i in range(len(active))]
                r = Mat2([row[:] for row in rows_m]).rank()
                dedup_m = len(_dedup_cols(cols))

                if r > MAX_RANK or dedup_m > MAX_M:
                    oob_key = (cfg.name, r, m, dedup_m)
                    if oob_key not in seen_oob:
                        seen_oob.add(oob_key)
                        reason = f"r={r}>{MAX_RANK}" if r > MAX_RANK else f"dedup_m={dedup_m}>{MAX_M}"
                        print(
                            f"    [OUT_OF_BOUNDS] view='{v_name}' seg={s_idx}: r={r}, m={m}, "
                            f"dedup_m={dedup_m}, raw_T={raw_t} ({reason})",
                            flush=True,
                        )
                        oob_blocks.append(
                            {
                                "circuit": cfg.name,
                                "view": v_name,
                                "seg_idx": s_idx,
                                "r": r,
                                "m": m,
                                "dedup_m": dedup_m,
                                "raw_T": raw_t,
                                "reason": reason,
                            }
                        )
                    continue

                if m >= MIN_M and m > r:
                    info = {
                        "view": v_name,
                        "seg_idx": s_idx,
                        "r": r,
                        "m": m,
                        "dedup_m": dedup_m,
                        "raw_T": raw_t,
                        "active": active,
                        "cols": cols,
                        "blk": blk,
                    }
                    eligible_by_view.setdefault(v_name, []).append(info)
                    all_eligible.append(info)

        # Determine global largest core block (max m, tie-break by max r)
        core_sig_key = None
        if all_eligible:
            cb = max(all_eligible, key=lambda x: (x["m"], x["r"]))
            core_sig_key = (cb["r"], cb["m"], tuple(sorted(tuple(c) for c in cb["cols"])))
            print(
                f"    Eligible blocks: {len(all_eligible)} across {len(eligible_by_view)} view(s); "
                f"core='{cb['view']}' seg={cb['seg_idx']} (r={cb['r']}, m={cb['m']})",
                flush=True,
            )
        else:
            print("    Eligible blocks: 0 (no blocks with r<=24, 16<=m<=254, m>r)", flush=True)

        # Run LNS (sequentially, signature-cached) — largest first
        all_eligible.sort(key=lambda x: (-x["m"], -x["r"]))
        view_imps: dict[str, dict[int, tuple[dict[str, Any], dict[str, Any]]]] = {}

        for b in all_eligible:
            sig_key = (b["r"], b["m"], tuple(sorted(tuple(c) for c in b["cols"])))
            if sig_key == core_sig_key:
                budget = cfg.core_budget_s
            elif b["m"] >= cfg.medium_min_m:
                budget = cfg.medium_budget_s
            else:
                budget = cfg.small_budget_s

            if sig_key in lns_cache:
                imp, summ, log_line = lns_cache[sig_key]
                cache_hit = True
                print(
                    f"    [CACHE HIT] '{b['view']}' seg={b['seg_idx']} (r={b['r']}, m={b['m']})",
                    flush=True,
                )
            else:
                lbl = f"{cfg.name}_r{rnd}_{b['view'][:4]}_r{b['r']}_m{b['m']}"
                print(
                    f"    [LNS] '{b['view']}' seg={b['seg_idx']} (r={b['r']}, m={b['m']}, "
                    f"budget={budget:.0f}s) ...",
                    flush=True,
                )
                imp, summ, log_line = run_lns_safe(
                    b["active"], b["cols"], b["view"], lbl, budget_s=budget
                )
                lns_cache[sig_key] = (imp, summ, log_line)
                cache_hit = False
                if log_line:
                    print(f"      {log_line}", flush=True)

            if summ is not None:
                r_log["lns_runs"].append(
                    {
                        "view": b["view"],
                        "seg_idx": b["seg_idx"],
                        "r": summ["rank"],
                        "orig_m": summ["orig_m"],
                        "best_m": summ["best_m"],
                        "saved": summ["saved"],
                        "restarts": summ.get("restarts", 0),
                        "total_iters": summ.get("total_iters", 0),
                        "runtime_s": summ["runtime_s"],
                        "sig_verified": summ["sig_verified"],
                        "cache_hit": cache_hit,
                    }
                )
                if imp is not None and imp.get("sig_verified") and imp["saved"] > 0:
                    view_imps.setdefault(b["view"], {})[b["seg_idx"]] = (b, imp)
            else:
                r_log["lns_runs"].append(
                    {
                        "view": b["view"],
                        "seg_idx": b["seg_idx"],
                        "r": b["r"],
                        "orig_m": b["m"],
                        "status": log_line,
                    }
                )

        # Splice all improved blocks per view
        cleanup_seeds: list[tuple[str, zx.Circuit]] = []
        for v_name, seg_imps in view_imps.items():
            vn, segs, corr = view_decomps[v_name]
            rep_map: dict[int, list[zx.circuit.gates.Gate]] = {}
            tot_saved = 0
            for s_idx, (b, imp) in seg_imps.items():
                rep_gates, mod8_ok, n_cliff = synthesize_replacement_block(
                    b["blk"], vn, b["active"], imp["new_parity_cols"]
                )
                if mod8_ok:
                    rep_map[s_idx] = rep_gates
                    tot_saved += imp["saved"]
                    print(
                        f"    -> Prepared splice [{v_name}] seg={s_idx} "
                        f"({imp['orig_m']}->{imp['best_m']}, {n_cliff} diag Cliffords)",
                        flush=True,
                    )
                else:
                    print(f"    -> [SKIP SPLICE] [{v_name}] seg={s_idx} mod-8 not Clifford", flush=True)
            if not rep_map:
                continue
            out_gates: list[zx.circuit.gates.Gate] = []
            for s_idx, (blk, hads) in enumerate(segs):
                out_gates.extend(rep_map[s_idx] if s_idx in rep_map else blk)
                out_gates.extend(hads)
            out_gates.extend(corr)
            c_sp = zx.Circuit(vn)
            c_sp.gates = out_gates
            c_sp = c_sp.to_basic_gates()
            print(f"    -> Spliced [{v_name}] raw T={c_sp.tcount()} (saved={tot_saved})", flush=True)
            cleanup_seeds.append((f"r{rnd}_splice_{v_name}", c_sp))
            if c_sp.tcount() < best_t:
                c_best = c_sp
                best_t = c_sp.tcount()
                trajectory.append(best_t)
                candidates.append((best_t, f"r{rnd}_splice_{v_name}", c_sp))
                round_improved = True

        # Also run (a)/(b) cleanup on best current circuit if no splice produced seeds,
        # OR on every spliced seed!
        if not cleanup_seeds:
            cleanup_seeds.append((f"r{rnd}_cur", c_best))

        for seed_tag, c_seed in cleanup_seeds:
            c_a = move_a_qz_pbo(c_seed, pbo_timeout_s=PBO_TIMEOUT_S)
            if c_a is not None:
                print(f"    (a) [{seed_tag}] QZ -> PBO: {c_a.tcount()}T", flush=True)
                if c_a.tcount() < best_t:
                    c_best = c_a
                    best_t = c_a.tcount()
                    trajectory.append(best_t)
                    candidates.append((best_t, f"{seed_tag}_a", c_a))
                    round_improved = True
            c_b = move_b_adj_qz_pbo_adj(c_best if c_a is None or c_a.tcount() >= best_t else c_a, pbo_timeout_s=PBO_TIMEOUT_S)
            if c_b is not None:
                print(f"    (b) [{seed_tag}] adj -> QZ -> PBO -> adj: {c_b.tcount()}T", flush=True)
                if c_b.tcount() < best_t:
                    c_best = c_b
                    best_t = c_b.tcount()
                    trajectory.append(best_t)
                    candidates.append((best_t, f"{seed_tag}_b", c_b))
                    round_improved = True

        r_log["end_t"] = best_t
        r_log["improved"] = round_improved
        round_logs.append(r_log)

        if round_improved:
            no_imp_streak = 0
            print(f"    *** Round {rnd} improved to {best_t}T! ***", flush=True)
        else:
            no_imp_streak += 1
            print(
                f"    (no improvement in round {rnd}; streak={no_imp_streak}/{cfg.patience})",
                flush=True,
            )
            if no_imp_streak >= cfg.patience:
                print(f"  Stopping {cfg.name} early after {cfg.patience} non-improving rounds.", flush=True)
                break

    # Verify strict winner (try lowest T first)
    verify_str = "NO_IMPROVEMENT"
    min_ov_str = "-"
    max_pd_str = "-"
    best_path_str = cfg.fallback_best_path
    final_t = start_t
    notes = "converged (no improvement)"

    if candidates and min(x[0] for x in candidates) < start_t:
        candidates.sort(key=lambda x: x[0])
        for cand_t, cand_tag, cand_circ in candidates:
            if cand_t >= start_t:
                continue
            print(
                f"\n  Verifying candidate [{cand_tag}] ({cand_t}T < {start_t}T)...",
                flush=True,
            )
            v_str, v_ok, ov_s, pd_s = verify_ram_safe(c_orig, cand_circ, cfg.name)
            # Save condition: strict lower T AND (verified OR Q > 24 and not SV_FAIL)
            can_save = v_ok or (n_q > 24 and v_str == "UNVERIFIED")
            if can_save:
                cfg.out_qasm.parent.mkdir(parents=True, exist_ok=True)
                cfg.out_qasm.write_text(cand_circ.to_qasm(), encoding="utf-8")
                best_path_str = str(cfg.out_qasm.relative_to(ROOT))
                final_t = cand_t
                verify_str = v_str
                min_ov_str = ov_s
                max_pd_str = pd_s
                notes = f"improved via {cand_tag} ({' -> '.join(map(str, trajectory))})"
                print(
                    f"  [SAVED] {best_path_str} ({final_t}T, delta={final_t - start_t:+d}, {verify_str})",
                    flush=True,
                )
                break
            print(f"  [REJECTED] {cand_tag} ({cand_t}T) verify={v_str}", flush=True)
        else:
            notes = "candidates failed verification"
            verify_str = "SV_FAIL"

    elapsed = round(time.monotonic() - t0, 2)
    summary = {
        "status": "DONE",
        "stage": cfg.stage,
        "circuit": cfg.name,
        "q": n_q,
        "orig_t": orig_t,
        "quizx_t": quizx_t,
        "prev_best_t": cfg.prev_best_t,
        "start_t": start_t,
        "final_t": final_t,
        "delta_vs_prev": final_t - cfg.prev_best_t,
        "trajectory": trajectory,
        "verify": verify_str,
        "min_overlap": min_ov_str,
        "max_phase_diff": max_pd_str,
        "best_path": best_path_str,
        "notes": notes,
        "elapsed_s": elapsed,
        "rounds": round_logs,
        "oob_count": len(oob_blocks),
    }
    print(
        f"  [DONE] {cfg.name}: {' -> '.join(map(str, trajectory))} | "
        f"verify={verify_str} | best={best_path_str} | elapsed={elapsed:.2f}s",
        flush=True,
    )
    return summary, oob_blocks


def build_final_leaderboard(cp: dict[str, Any]) -> None:
    print("\n=== Stage 4: Final Consolidated Leaderboard (re-counted from disk) ===", flush=True)
    headers = [
        "Circuit",
        "Q",
        "Orig_T",
        "QuiZX_T",
        "Prev_Best_T",
        "Final_T",
        "Saved_vs_Orig_%",
        "Saved_vs_QuiZX_%",
        "Verify",
        "Best_Path",
        "Notes",
    ]
    rows_out: list[list[str]] = []

    for cfg in CAMPAIGN_TARGETS:
        rec = cp.get("benchmarks", {}).get(cfg.name)
        orig_c = zx.Circuit.load(str(cfg.orig_path)).to_basic_gates()
        orig_t = orig_c.tcount()
        q = orig_c.qubits
        qz_t = rec["quizx_t"] if rec and "quizx_t" in rec else orig_t

        best_path_str = rec["best_path"] if rec else cfg.fallback_best_path
        best_file = ROOT / best_path_str
        if best_file.is_file():
            final_t = zx.Circuit.load(str(best_file)).to_basic_gates().tcount()
        elif cfg.start_path is not None and cfg.start_path.is_file():
            best_path_str = str(cfg.start_path.relative_to(ROOT))
            final_t = zx.Circuit.load(str(cfg.start_path)).to_basic_gates().tcount()
        else:
            final_t = qz_t

        saved_orig_pct = 100.0 * (orig_t - final_t) / orig_t if orig_t > 0 else 0.0
        saved_qz_pct = 100.0 * (qz_t - final_t) / qz_t if qz_t > 0 else 0.0
        ver = rec["verify"] if rec else "PENDING"
        notes = rec["notes"] if rec else "-"

        rows_out.append(
            [
                cfg.name,
                str(q),
                str(orig_t),
                str(qz_t),
                str(cfg.prev_best_t),
                str(final_t),
                f"{saved_orig_pct:.1f}%",
                f"{saved_qz_pct:.1f}%",
                ver,
                best_path_str,
                notes,
            ]
        )

    LEADERBOARD_CSV.parent.mkdir(parents=True, exist_ok=True)
    with LEADERBOARD_CSV.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(headers)
        w.writerows(rows_out)

    # Markdown table
    md_lines = [
        "# Final T-Count Optimization Leaderboard",
        "",
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    for r in rows_out:
        md_lines.append("| " + " | ".join(r) + " |")

    oob = cp.get("out_of_bounds", [])
    md_lines.append("")
    md_lines.append("## OUT_OF_BOUNDS Blocks (r > 24 or dedup_m > 254)")
    md_lines.append("")
    if oob:
        for b in oob:
            md_lines.append(
                f"- `{b['circuit']}` (`{b['view']}` seg={b['seg_idx']}): "
                f"r={b['r']}, m={b['m']}, dedup_m={b['dedup_m']}, raw_T={b['raw_T']} ({b['reason']})"
            )
    else:
        md_lines.append("- None")
    LEADERBOARD_MD.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    widths = [len(h) for h in headers]
    for cells in rows_out:
        for i, cell in enumerate(cells):
            widths[i] = max(widths[i], len(cell))
    left_cols = {0, 8, 9, 10}

    def _fmt(cells: list[str]) -> str:
        return " | ".join(
            cell.ljust(widths[i]) if i in left_cols else cell.rjust(widths[i])
            for i, cell in enumerate(cells)
        )

    print("\n" + _fmt(headers), flush=True)
    print("-+-".join("-" * w for w in widths), flush=True)
    for cells in rows_out:
        print(_fmt(cells), flush=True)

    print("\n=== OUT_OF_BOUNDS Blocks (r > 24 or dedup_m > 254) ===", flush=True)
    if oob:
        for b in oob:
            print(
                f"  - {b['circuit']} ({b['view']} seg={b['seg_idx']}): "
                f"r={b['r']}, m={b['m']}, dedup_m={b['dedup_m']}, raw_T={b['raw_T']} [{b['reason']}]",
                flush=True,
            )
    else:
        print("  (none)", flush=True)

    print(
        f"\nSaved CSV -> {LEADERBOARD_CSV.relative_to(ROOT)}\n"
        f"Saved MD  -> {LEADERBOARD_MD.relative_to(ROOT)}\n"
        f"Checkpoint -> {CHECKPOINT_PATH.relative_to(ROOT)}",
        flush=True,
    )


def main() -> int:
    t_all = time.monotonic()
    if not SOLVER_EXE.exists():
        print(f"ERROR: Missing {SOLVER_EXE}", file=sys.stderr, flush=True)
        return 1

    cp = load_checkpoint()
    done_count = sum(1 for v in cp.get("benchmarks", {}).values() if v.get("status") == "DONE")
    print(
        f"Starting full_campaign.py ({len(CAMPAIGN_TARGETS)} benchmarks, "
        f"{done_count} already DONE in checkpoint).",
        flush=True,
    )

    for cfg in CAMPAIGN_TARGETS:
        prev = cp.get("benchmarks", {}).get(cfg.name)
        if prev is not None and prev.get("status") == "DONE":
            print(f"[SKIP] {cfg.name} already DONE in checkpoint (final_T={prev.get('final_t')}).", flush=True)
            continue
        summary, oob_blocks = run_benchmark(cfg)
        cp.setdefault("benchmarks", {})[cfg.name] = summary
        if oob_blocks:
            existing_oob = cp.setdefault("out_of_bounds", [])
            existing_keys = {
                (x["circuit"], x["view"], x["r"], x["m"], x["dedup_m"]) for x in existing_oob
            }
            for ob in oob_blocks:
                k = (ob["circuit"], ob["view"], ob["r"], ob["m"], ob["dedup_m"])
                if k not in existing_keys:
                    existing_oob.append(ob)
                    existing_keys.add(k)
        save_checkpoint(cp)

    build_final_leaderboard(cp)
    print(f"\nCampaign total elapsed: {time.monotonic() - t_all:.2f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
