#!/usr/bin/env python3
"""Push gf2^5_mult below 87T: iterative ZX+PBO cleanup -> 120s parallel r<=15 LNS -> splice -> final cleanup."""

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
ORIG_PATH = ROOT / "circuits" / "qasm" / "gf2^5_mult.qasm"
START_PATH = ROOT / "results" / "verified_zx_qasm" / "gf2^5_mult_r15.qasm"
OUT_QASM = ROOT / "results" / "verified_zx_qasm" / "gf2^5_mult_r15_iter2.qasm"
OUT_JSON = ROOT / "results" / "push_gf2_5_r15.json"

PBO_TIMEOUT_S = 60.0
MAX_ROUNDS = 4
PATIENCE = 2
LNS_BUDGET_S = 120.0
LNS_HARD_TIMEOUT_S = 135.0


def run_lns_block_budget(
    qubits_used: list[int],
    cols: list[list[int]],
    source: str,
    budget_s: float = LNS_BUDGET_S,
    hard_timeout_s: float = LNS_HARD_TIMEOUT_S,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, str]:
    n = len(qubits_used)
    m = len(cols)
    rows = [[cols[j][i] for j in range(m)] for i in range(n)]
    r = Mat2([row[:] for row in rows]).rank()
    if r == 0 or r > 15 or m > 126 or m <= r:
        return None, None, f"skip (r={r}, m={m})"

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
            json.dumps({"circuit": "gf2^5_r15_core", "blocks": [target_blk, _dummy_block(5)]}),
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
            if "gf2^5_r15_core" in ln and ln.startswith("[LNS]"):
                log_line = ln.strip()
                break

        data = json.loads(out_json.read_text(encoding="utf-8"))
        imp = next(
            (x for x in data.get("improvements", []) if x["block_index"] == 2),
            None,
        )
        summ = next(
            (x for x in data.get("summary", []) if x["block_index"] == 2),
            None,
        )
        return imp, summ, log_line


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
    trajectory = [best_t]
    no_imp_streak = 0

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
                trajectory.append(best_t)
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
                trajectory.append(best_t)
                improved = True
                print(f"    *** IMPROVED via (b): {best_t}T ***", flush=True)
        else:
            print("    (b) adj -> QZ -> PBO -> adj: NONE", flush=True)

        if improved:
            no_imp_streak = 0
        else:
            no_imp_streak += 1
            print(f"    (no improvement in round {rnd}; streak={no_imp_streak}/{patience})", flush=True)
            if no_imp_streak >= patience:
                print(f"  Stopping early after {patience} consecutive non-improving rounds.", flush=True)
                break

    return c_best, trajectory


def extract_eligible_blocks(
    c_in: zx.Circuit,
) -> list[dict[str, Any]]:
    views: list[tuple[str, zx.Circuit]] = [("greedy_had_commute", c_in)]
    c_tp = safe_teleport_reduce(c_in, timeout_s=30.0)
    if c_tp is not None:
        views.append(("teleport_greedy_had_commute", c_tp))

    candidates: list[dict[str, Any]] = []
    for view_name, view_circ in views:
        n_qubits, segments, corr = decompose_greedy_segments(view_circ)
        for s_idx, (blk, hads) in enumerate(segments):
            if not blk:
                continue
            raw_t = sum(g.tcount() for g in blk if hasattr(g, "tcount"))
            if raw_t < 4:
                continue
            active, cols = block_parity_cols(blk, n_qubits)
            m = len(cols)
            if m == 0:
                continue
            rows = [[cols[j][i] for j in range(m)] for i in range(len(active))]
            r = Mat2([row[:] for row in rows]).rank()
            print(
                f"  [Audit] source='{view_name}' seg={s_idx}: r={r}, m={m}, raw_T={raw_t}",
                flush=True,
            )
            if 1 <= r <= 15 and r < m <= 126:
                candidates.append(
                    {
                        "source": view_name,
                        "seg_idx": s_idx,
                        "n_qubits": n_qubits,
                        "segments": segments,
                        "corr": corr,
                        "blk": blk,
                        "hads": hads,
                        "active": active,
                        "cols": cols,
                        "r": r,
                        "m": m,
                    }
                )
    return candidates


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

    # Step 2: Extract maximal Hadamard-commuted blocks (r<=15, m>r) and run 120s parallel LNS on largest
    print("\n=== Step 2: Extract Core Block(s) & Run 120s Parallel LNS (r<=15) ===", flush=True)
    candidates = extract_eligible_blocks(c_best)
    lns_meta: dict[str, Any] = {}
    spliced_improved = False
    c_s2 = c_best
    s2_ri = "-"
    s2_start_t = best_t

    if not candidates:
        print("  (no eligible blocks with r<=15 and r<m<=126 found)", flush=True)
    else:
        # Largest core block: max m, then max r, then prefer greedy_had_commute
        target = max(
            candidates,
            key=lambda x: (x["m"], x["r"], 1 if x["source"] == "greedy_had_commute" else 0),
        )
        print(
            f"  -> Selected largest core block: source='{target['source']}' seg={target['seg_idx']} "
            f"(r={target['r']}, m={target['m']}, budget={LNS_BUDGET_S:.0f}s, hard_timeout={LNS_HARD_TIMEOUT_S:.0f}s)",
            flush=True,
        )
        imp, summ, log_line = run_lns_block_budget(
            target["active"],
            target["cols"],
            target["source"],
            budget_s=LNS_BUDGET_S,
            hard_timeout_s=LNS_HARD_TIMEOUT_S,
        )
        if log_line:
            print(f"  {log_line}", flush=True)

        if summ is not None:
            restarts = summ.get("restarts", 0)
            total_iters = summ.get("total_iters", 0)
            threads = summ.get("threads", 1)
            s2_ri = f"{restarts}/{total_iters} ({threads}t)"
            lns_meta = {
                "source": target["source"],
                "seg_idx": target["seg_idx"],
                "r": summ["rank"],
                "orig_m": summ["orig_m"],
                "best_m": summ["best_m"],
                "saved": summ["saved"],
                "restarts": restarts,
                "total_iters": total_iters,
                "threads": threads,
                "runtime_s": summ["runtime_s"],
                "sig_verified": summ["sig_verified"],
            }
            print(
                f"  -> Orig_m={summ['orig_m']} -> Best_m={summ['best_m']} | Saved={summ['saved']} "
                f"| {s2_ri} | Sig_Verified={summ['sig_verified']} ({summ['runtime_s']:.2f}s)",
                flush=True,
            )

            if imp is not None and imp.get("sig_verified") and imp["saved"] > 0:
                lns_meta["qubits_used"] = imp["qubits_used"]
                lns_meta["new_parity_cols"] = imp["new_parity_cols"]
                rep_gates, mod8_ok, n_cliff = synthesize_replacement_block(
                    target["blk"], target["n_qubits"], target["active"], imp["new_parity_cols"]
                )
                if mod8_ok:
                    out_gates: list[zx.circuit.gates.Gate] = []
                    for s2_idx, (b2, h2) in enumerate(target["segments"]):
                        if s2_idx == target["seg_idx"]:
                            out_gates.extend(rep_gates)
                        else:
                            out_gates.extend(b2)
                        out_gates.extend(h2)
                    out_gates.extend(target["corr"])
                    c_spliced = zx.Circuit(target["n_qubits"])
                    c_spliced.gates = out_gates
                    c_spliced = c_spliced.to_basic_gates()
                    print(
                        f"  -> Spliced (mod-8 valid, {n_cliff} diagonal Cliffords): total T={c_spliced.tcount()}",
                        flush=True,
                    )
                    lns_meta["mod8_valid"] = True
                    lns_meta["n_diag_cliffords"] = n_cliff
                    lns_meta["spliced_t"] = c_spliced.tcount()
                    if c_spliced.tcount() < best_t:
                        c_s2 = c_spliced
                        c_best = c_spliced
                        best_t = c_spliced.tcount()
                        global_traj.append(best_t)
                        spliced_improved = True
                else:
                    print("  -> [SKIP SPLICE] mod-8 difference not Clifford", flush=True)
                    lns_meta["mod8_valid"] = False
        else:
            s2_ri = log_line

    rows.append(
        StageRow(
            stage="2_lns_r15_120s",
            start_t=s2_start_t,
            best_t=c_s2.tcount(),
            delta=c_s2.tcount() - s2_start_t,
            trajectory=f"{s2_start_t} -> {c_s2.tcount()}" if c_s2.tcount() != s2_start_t else f"{s2_start_t}",
            restarts_iters=s2_ri,
            sv_verify="-",
            min_overlap="-",
            saved_path="-",
        )
    )

    # Optional final (a)/(b) cleanup round after a strict LNS splice improvement
    if spliced_improved:
        s3_start_t = c_best.tcount()
        c_s3, traj_s3 = run_cleanup_rounds(
            "Step 2b: Final (a)/(b) Cleanup Round",
            c_best,
            max_rounds=1,
            patience=1,
            pbo_timeout_s=PBO_TIMEOUT_S,
        )
        for t in traj_s3[1:]:
            global_traj.append(t)
        if c_s3.tcount() < best_t:
            c_best = c_s3
            best_t = c_s3.tcount()
        rows.append(
            StageRow(
                stage="2b_final_cleanup",
                start_t=s3_start_t,
                best_t=c_s3.tcount(),
                delta=c_s3.tcount() - s3_start_t,
                trajectory=" -> ".join(map(str, traj_s3)),
                restarts_iters="-",
                sv_verify="-",
                min_overlap="-",
                saved_path="-",
            )
        )

    # Step 3: Exact 15-qubit NumPy SV verification if best_t < 87T
    sv_str = "NO_IMPROVEMENT"
    min_ov_str = "-"
    max_pd_str = "-"
    saved_path = "-"

    if best_t < start_t:
        print(f"\n=== Step 3: 15-Qubit Statevector Verification ({best_t}T vs orig {c_orig.tcount()}T) ===", flush=True)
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
            print(f"  [SAVED] {saved_path} ({best_t}T)", flush=True)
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
    payload = {
        "start_t": start_t,
        "best_t": best_t,
        "delta": best_t - start_t,
        "trajectory": global_traj,
        "sv_verify": sv_str,
        "min_overlap": min_ov_str,
        "max_phase_diff": max_pd_str,
        "saved_path": saved_path,
        "elapsed_s": round(time.monotonic() - t_all, 2),
        "lns_core": lns_meta,
        "stages": [asdict(r) for r in rows],
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")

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
