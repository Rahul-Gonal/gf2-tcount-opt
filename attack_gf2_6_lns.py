#!/usr/bin/env python3
"""Apply parallel C++23 LNS solver (Sig576, r<=15, m<=128) + mod-8 splicer + iterative
ZX/PBO/adjoint cleanup to gf2^6_mult (orig 252T, best 150T) and ham15-med_scale (206T).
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

import pyzx as zx
from pyzx.linalg import Mat2

from apply_lns_gf2_4 import (
    block_parity_cols,
    decompose_greedy_segments,
    synthesize_replacement_block,
)
from push_gf2_mult import _dummy_block
from scale_batch import (
    move_a_qz_pbo,
    move_b_adj_qz_pbo_adj,
    safe_teleport_reduce,
    verify_statevector_21,
)

ROOT = Path(__file__).resolve().parent
SOLVER_EXE = ROOT / "lns_block_solver"
OUT_JSON = ROOT / "results" / "attack_gf2_6_lns.json"

LNS_BUDGET_S = 60.0
LNS_HARD_TIMEOUT_S = 75.0
PBO_TIMEOUT_S = 60.0
MAX_ROUNDS = 4
PATIENCE = 2


@dataclass
class TargetSpec:
    name: str
    start_path: Path
    orig_path: Path
    prev_best_t: int
    out_qasm: Path


TARGETS: list[TargetSpec] = [
    TargetSpec(
        name="gf2^6_mult",
        start_path=ROOT / "circuits" / "qasm" / "gf2^6_mult.qasm",
        orig_path=ROOT / "circuits" / "qasm" / "gf2^6_mult.qasm",
        prev_best_t=150,
        out_qasm=ROOT / "results" / "verified_zx_qasm" / "gf2^6_mult_lns.qasm",
    ),
    TargetSpec(
        name="ham15-med",
        start_path=ROOT / "results" / "verified_zx_qasm" / "ham15-med_scale.qasm",
        orig_path=ROOT / "circuits" / "qasm" / "ham15-med.qasm",
        prev_best_t=206,
        out_qasm=ROOT / "results" / "verified_zx_qasm" / "ham15-med_lns.qasm",
    ),
]


def _dedup_cols(cols: list[list[int]]) -> list[list[int]]:
    counts: dict[tuple[int, ...], int] = {}
    for c in cols:
        if any(c):
            t = tuple(c)
            counts[t] = counts.get(t, 0) ^ 1
    return [list(t) for t, par in counts.items() if par == 1]


def run_lns_block(
    qubits_used: list[int],
    cols: list[list[int]],
    source: str,
    label: str,
    budget_s: float = LNS_BUDGET_S,
    hard_timeout_s: float = LNS_HARD_TIMEOUT_S,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, str]:
    n = len(qubits_used)
    m = len(cols)
    dedup = _dedup_cols(cols)
    if len(dedup) > 126:
        return None, None, f"SKIP dedup_m={len(dedup)}>126"
    rows = [[cols[j][i] for j in range(m)] for i in range(n)]
    r = Mat2([row[:] for row in rows]).rank()
    if r == 0 or r > 15 or m <= r or m < 12 or m > 128:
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


def run_cleanup_rounds(
    label: str,
    c_start: zx.Circuit,
    max_rounds: int = MAX_ROUNDS,
    patience: int = PATIENCE,
    pbo_timeout_s: float = PBO_TIMEOUT_S,
) -> tuple[zx.Circuit, list[int]]:
    c_best = c_start.to_basic_gates()
    best_t = c_best.tcount()
    traj = [best_t]
    streak = 0

    print(
        f"  === Cleanup [{label}] start={best_t}T (max_rounds={max_rounds}, "
        f"patience={patience}, pbo_timeout={pbo_timeout_s:.0f}s) ===",
        flush=True,
    )
    for rnd in range(1, max_rounds + 1):
        print(f"    [Round {rnd}/{max_rounds}] current={best_t}T", flush=True)
        improved = False

        c_a = move_a_qz_pbo(c_best, pbo_timeout_s=pbo_timeout_s)
        if c_a is not None:
            print(f"      (a) QZ -> PBO: {c_a.tcount()}T", flush=True)
            if c_a.tcount() < best_t:
                c_best = c_a
                best_t = c_a.tcount()
                traj.append(best_t)
                improved = True
                print(f"      *** IMPROVED via (a): {best_t}T ***", flush=True)
        else:
            print("      (a) QZ -> PBO: NONE", flush=True)

        c_b = move_b_adj_qz_pbo_adj(c_best, pbo_timeout_s=pbo_timeout_s)
        if c_b is not None:
            print(f"      (b) adj -> QZ -> PBO -> adj: {c_b.tcount()}T", flush=True)
            if c_b.tcount() < best_t:
                c_best = c_b
                best_t = c_b.tcount()
                traj.append(best_t)
                improved = True
                print(f"      *** IMPROVED via (b): {best_t}T ***", flush=True)
        else:
            print("      (b) adj -> QZ -> PBO -> adj: NONE", flush=True)

        if improved:
            streak = 0
        else:
            streak += 1
            print(f"      (no improvement in round {rnd}; streak={streak}/{patience})", flush=True)
            if streak >= patience:
                print(f"    Stopping early after {patience} consecutive non-improving rounds.", flush=True)
                break

    return c_best, traj


@dataclass
class CircuitRow:
    circuit: str
    start_t: int
    prev_best_t: int
    best_t: int
    delta: int
    eligible_blocks: int
    improved_blocks: int
    restarts_iters: str
    sv_verify: str
    min_overlap: str
    saved_path: str


def attack_target(spec: TargetSpec) -> tuple[CircuitRow, dict[str, Any]]:
    t0 = time.monotonic()
    c_orig = zx.Circuit.load(str(spec.orig_path)).to_basic_gates()
    c_start = zx.Circuit.load(str(spec.start_path)).to_basic_gates()
    start_t = c_start.tcount()

    print(
        f"\n======================================================================\n"
        f"[{spec.name}] q={c_orig.qubits}, orig_T={c_orig.tcount()}, "
        f"start_T={start_t} ({spec.start_path.relative_to(ROOT)}), prev_best={spec.prev_best_t}T\n"
        f"======================================================================",
        flush=True,
    )

    views: list[tuple[str, zx.Circuit]] = [("greedy_had_commute", c_start)]
    c_tp = safe_teleport_reduce(c_start, timeout_s=30.0)
    if c_tp is not None:
        views.append(("teleport_greedy_had_commute", c_tp))

    # Step 1: Audit all maximal Hadamard-commuted blocks with m >= 8
    print("  --- Step 1: Block Audit (m >= 8) ---", flush=True)
    view_decomps: list[tuple[str, int, list[tuple[list[Any], list[Any]]], list[Any]]] = []
    block_records: list[dict[str, Any]] = []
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
            if m < 8:
                continue
            rows = [[cols[j][i] for j in range(m)] for i in range(len(active))]
            r = Mat2([row[:] for row in rows]).rank()
            dedup_m = len(_dedup_cols(cols))
            eligible = (1 <= r <= 15) and (r < m <= 128) and (m >= 12) and (dedup_m <= 126)
            print(
                f"    (block_index={bidx}, r={r}, m={m}, raw_T={raw_t}, "
                f"source='{view_name}', eligible_for_lns={eligible})",
                flush=True,
            )
            block_records.append(
                {
                    "block_index": bidx,
                    "view_name": view_name,
                    "seg_idx": s_idx,
                    "n_qubits": n_qubits,
                    "active": active,
                    "cols": cols,
                    "r": r,
                    "m": m,
                    "dedup_m": dedup_m,
                    "raw_T": raw_t,
                    "eligible": eligible,
                }
            )
            bidx += 1

    eligible_list = [b for b in block_records if b["eligible"]]
    print(f"  Audit summary: {len(block_records)} blocks with m>=8, {len(eligible_list)} eligible for LNS.", flush=True)

    # Step 2: Run parallel LNS on every eligible block (cached by exact parity signature)
    print("\n  --- Step 2: Parallel LNS (60s/block, 8 threads) + Mod-8 Splicing ---", flush=True)
    lns_cache: dict[
        tuple[int, int, tuple[tuple[int, ...], ...]],
        tuple[dict[str, Any] | None, dict[str, Any] | None, str],
    ] = {}
    total_restarts = 0
    total_iters = 0
    improved_blocks = 0
    lns_logs: list[dict[str, Any]] = []
    spliced_views: list[tuple[str, zx.Circuit]] = []

    for v_idx, (view_name, n_qubits, segments, corr) in enumerate(view_decomps):
        v_blocks = {b["seg_idx"]: b for b in eligible_list if b["view_name"] == view_name}
        if not v_blocks:
            continue
        out_gates: list[zx.circuit.gates.Gate] = []
        view_improved = 0

        for s_idx, (blk, hads) in enumerate(segments):
            replaced = False
            if s_idx in v_blocks:
                brec = v_blocks[s_idx]
                sig_key = (brec["r"], brec["m"], tuple(sorted(tuple(c) for c in brec["cols"])))
                if sig_key in lns_cache:
                    print(
                        f"    [Block {brec['block_index']}] source='{view_name}' seg={s_idx} "
                        f"(r={brec['r']}, m={brec['m']}) CACHE HIT",
                        flush=True,
                    )
                    imp, summ, log_line = lns_cache[sig_key]
                else:
                    print(
                        f"    [Block {brec['block_index']}] source='{view_name}' seg={s_idx} "
                        f"(r={brec['r']}, m={brec['m']}, raw_T={brec['raw_T']}) running LNS (60s)...",
                        flush=True,
                    )
                    imp, summ, log_line = run_lns_block(
                        brec["active"],
                        brec["cols"],
                        view_name,
                        label=f"{spec.name}_blk{brec['block_index']}",
                        budget_s=LNS_BUDGET_S,
                        hard_timeout_s=LNS_HARD_TIMEOUT_S,
                    )
                    lns_cache[sig_key] = (imp, summ, log_line)
                    if summ is not None:
                        total_restarts += summ.get("restarts", 0)
                        total_iters += summ.get("total_iters", 0)
                if log_line:
                    print(f"      {log_line}", flush=True)
                if summ is not None:
                    lns_entry = {
                        "block_index": brec["block_index"],
                        "source": view_name,
                        "seg_idx": s_idx,
                        "r": summ["rank"],
                        "orig_m": summ["orig_m"],
                        "best_m": summ["best_m"],
                        "saved": summ["saved"],
                        "restarts": summ.get("restarts", 0),
                        "total_iters": summ.get("total_iters", 0),
                        "threads": summ.get("threads", 1),
                        "runtime_s": summ["runtime_s"],
                        "sig_verified": summ["sig_verified"],
                        "cache_hit": sig_key in lns_cache and log_line == "",
                    }
                    print(
                        f"      -> {summ['orig_m']} -> {summ['best_m']} | Saved={summ['saved']} "
                        f"| Sig_Verified={summ['sig_verified']} ({summ['runtime_s']:.2f}s)",
                        flush=True,
                    )
                    if imp is not None and imp.get("sig_verified") and imp["saved"] > 0:
                        rep_gates, mod8_ok, n_cliff = synthesize_replacement_block(
                            blk, n_qubits, brec["active"], imp["new_parity_cols"]
                        )
                        lns_entry["mod8_valid"] = mod8_ok
                        lns_entry["n_diag_cliffords"] = n_cliff
                        if mod8_ok:
                            out_gates.extend(rep_gates)
                            out_gates.extend(hads)
                            view_improved += 1
                            improved_blocks += 1
                            replaced = True
                            print(
                                f"      -> Spliced seg {s_idx} (mod-8 valid, {n_cliff} diagonal Cliffords)",
                                flush=True,
                            )
                        else:
                            print(
                                f"      -> [SKIP SPLICE] seg {s_idx} mod-8 difference not Clifford",
                                flush=True,
                            )
                    lns_logs.append(lns_entry)
            if not replaced:
                out_gates.extend(blk)
                out_gates.extend(hads)

        if view_improved > 0:
            out_gates.extend(corr)
            c_spliced = zx.Circuit(n_qubits)
            c_spliced.gates = out_gates
            c_spliced = c_spliced.to_basic_gates()
            print(
                f"    -> View '{view_name}' spliced: {view_improved} block(s) improved, "
                f"T={c_spliced.tcount()}",
                flush=True,
            )
            spliced_views.append((view_name, c_spliced))

    # Step 3: Run iterative ZX+PBO+adjoint cleanup on every spliced circuit
    best_cand: zx.Circuit | None = None
    best_cand_tag = "-"
    cleanup_logs: list[dict[str, Any]] = []

    if spliced_views:
        print("\n  --- Step 3: Iterative ZX+PBO+Adjoint Cleanup on Spliced Circuit(s) ---", flush=True)
        for v_name, c_sp in spliced_views:
            c_cl, traj = run_cleanup_rounds(v_name, c_sp)
            cleanup_logs.append({"view": v_name, "start_t": c_sp.tcount(), "best_t": c_cl.tcount(), "trajectory": traj})
            print(f"    -> [{v_name}] cleanup: {' -> '.join(map(str, traj))}", flush=True)
            if best_cand is None or c_cl.tcount() < best_cand.tcount():
                best_cand = c_cl
                best_cand_tag = v_name
    else:
        print("\n  --- Step 3: No spliced circuits improved; skipping cleanup ---", flush=True)

    # Step 4: Verify best candidate strictly beating prev_best_t
    sv_str = "NO_IMPROVEMENT"
    min_ov_str = "-"
    max_pd_str = "-"
    saved_path = "-"
    final_best_t = spec.prev_best_t

    if best_cand is not None and best_cand.tcount() < spec.prev_best_t:
        print(
            f"\n  --- Step 4: Statevector Verification ({spec.name}: {best_cand.tcount()}T vs orig {c_orig.tcount()}T) ---",
            flush=True,
        )
        t_v = time.monotonic()
        ok, min_ov, max_pd = verify_statevector_21(c_orig, best_cand)
        sv_str = "SV_PASS(21)" if ok else "SV_FAIL"
        min_ov_str = f"{min_ov:.15f}"
        max_pd_str = f"{max_pd:.2e}"
        print(
            f"    -> {sv_str}: min_ov={min_ov_str}, max_phase_diff={max_pd_str} ({time.monotonic() - t_v:.2f}s)",
            flush=True,
        )
        if ok:
            final_best_t = best_cand.tcount()
            spec.out_qasm.parent.mkdir(parents=True, exist_ok=True)
            spec.out_qasm.write_text(best_cand.to_qasm(), encoding="utf-8")
            saved_path = str(spec.out_qasm.relative_to(ROOT))
            print(f"    [SAVED] {saved_path} ({final_best_t}T, delta={final_best_t - spec.prev_best_t:+d})", flush=True)
    elif best_cand is not None:
        print(
            f"\n  --- Step 4: Best spliced+cleaned candidate is {best_cand.tcount()}T "
            f"(not < prev_best={spec.prev_best_t}T) ---",
            flush=True,
        )

    ri_str = f"{total_restarts}/{total_iters}" if total_iters > 0 else "-"
    row = CircuitRow(
        circuit=spec.name,
        start_t=start_t,
        prev_best_t=spec.prev_best_t,
        best_t=final_best_t,
        delta=final_best_t - spec.prev_best_t,
        eligible_blocks=len(eligible_list),
        improved_blocks=improved_blocks,
        restarts_iters=ri_str,
        sv_verify=sv_str,
        min_overlap=min_ov_str,
        saved_path=saved_path,
    )
    meta = {
        "row": asdict(row),
        "best_view": best_cand_tag,
        "max_phase_diff": max_pd_str,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "audit_blocks_m_ge_8": [
            {k: v for k, v in b.items() if k not in ("active", "cols")}
            for b in block_records
        ],
        "lns_runs": lns_logs,
        "cleanup": cleanup_logs,
    }
    return row, meta


def main() -> int:
    t_all = time.monotonic()
    if not SOLVER_EXE.exists():
        print(f"ERROR: Missing {SOLVER_EXE}", file=sys.stderr, flush=True)
        return 1

    rows: list[CircuitRow] = []
    all_meta: dict[str, Any] = {}

    for spec in TARGETS:
        row, meta = attack_target(spec)
        rows.append(row)
        all_meta[spec.name] = meta
        OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        OUT_JSON.write_text(json.dumps(all_meta, indent=2), encoding="utf-8")

    headers = [
        "Circuit",
        "Start_T",
        "Best_T",
        "Delta",
        "Eligible_Blocks",
        "Improved_Blocks",
        "Restarts/Iters",
        "SV_Verify",
        "Min_Overlap",
        "Saved_Path",
    ]
    body = [
        [
            r.circuit,
            str(r.start_t),
            str(r.best_t),
            f"{r.delta:+d}",
            str(r.eligible_blocks),
            str(r.improved_blocks),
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
    left_cols = {0, 6, 7, 9}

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
