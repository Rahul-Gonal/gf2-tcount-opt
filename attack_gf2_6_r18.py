#!/usr/bin/env python3
"""Attack gf2^6_mult.qasm (18q, orig=252T, best=150T) with upgraded Sig1024 (r<=18, m<=126)
parallel C++23 LNS solver + mod-8 splicer + QuiZX/adjoint cleanup.
Also verifies the r<=8 local_subset_repair fix on the r=7 blocks (m=16, 13).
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
    quizx_simp_extract,
    safe_pbo,
    safe_teleport_reduce,
    verify_statevector_21,
)

ROOT = Path(__file__).resolve().parent
SOLVER_EXE = ROOT / "lns_block_solver"
ORIG_PATH = ROOT / "circuits" / "qasm" / "gf2^6_mult.qasm"
OUT_QASM = ROOT / "results" / "verified_zx_qasm" / "gf2^6_mult_r18.qasm"
OUT_JSON = ROOT / "results" / "attack_gf2_6_r18.json"

PREV_BEST_T = 150
R18_BUDGET_S = 120.0
R18_HARD_TIMEOUT_S = 135.0
R7_BUDGET_S = 15.0
R7_HARD_TIMEOUT_S = 30.0
PBO_TIMEOUT_S = 30.0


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
    rows = [[cols[j][i] for j in range(m)] for i in range(n)]
    r = Mat2([row[:] for row in rows]).rank()
    if r == 0 or r > 18 or m <= r or m > 126:
        return None, None, f"SKIP (r={r}, m={m})"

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
    """Run QuiZX full_simp -> extract, adj -> QuiZX -> adj, and optional 30s PBO."""
    c_best = c_spliced.to_basic_gates()
    traj = [c_best.tcount()]
    print(f"  [Cleanup {label}] raw spliced T={c_best.tcount()}", flush=True)

    # 1. QuiZX full_simp -> extract
    c_qz = quizx_simp_extract(c_best)
    if c_qz is not None:
        print(f"    QZ: {c_qz.tcount()}T", flush=True)
        if c_qz.tcount() < c_best.tcount():
            c_best = c_qz
            traj.append(c_best.tcount())
        # Optional 30s PBO on QZ output
        c_pbo = safe_pbo(c_qz, timeout_s=PBO_TIMEOUT_S)
        if c_pbo is not None:
            print(f"    QZ -> PBO(30s): {c_pbo.tcount()}T", flush=True)
            if c_pbo.tcount() < c_best.tcount():
                c_best = c_pbo
                traj.append(c_best.tcount())

    # 2. adj -> QuiZX -> adj (plus optional 30s PBO)
    c_adj = c_best.adjoint().to_basic_gates()
    c_aqz = quizx_simp_extract(c_adj)
    if c_aqz is not None:
        c_aout = c_aqz.adjoint().to_basic_gates()
        print(f"    adj -> QZ -> adj: {c_aout.tcount()}T", flush=True)
        if c_aout.tcount() < c_best.tcount():
            c_best = c_aout
            traj.append(c_best.tcount())
        c_apbo = safe_pbo(c_aqz, timeout_s=PBO_TIMEOUT_S)
        if c_apbo is not None:
            c_apout = c_apbo.adjoint().to_basic_gates()
            print(f"    adj -> QZ -> PBO(30s) -> adj: {c_apout.tcount()}T", flush=True)
            if c_apout.tcount() < c_best.tcount():
                c_best = c_apout
                traj.append(c_best.tcount())

    # One more QZ pass if adjoint changed the circuit
    c_qz2 = quizx_simp_extract(c_best)
    if c_qz2 is not None:
        print(f"    QZ(final): {c_qz2.tcount()}T", flush=True)
        if c_qz2.tcount() < c_best.tcount():
            c_best = c_qz2
            traj.append(c_best.tcount())

    print(f"    -> trajectory: {' -> '.join(map(str, traj))}", flush=True)
    return c_best, traj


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
    print(
        f"Loaded {ORIG_PATH.relative_to(ROOT)}: q={c_orig.qubits}, orig_T={c_orig.tcount()}, "
        f"prev_best={PREV_BEST_T}T",
        flush=True,
    )

    # Extract both views (teleport_greedy_had_commute first for the tighter r=18, m=92 core)
    views: list[tuple[str, zx.Circuit]] = []
    c_tp = safe_teleport_reduce(c_orig, timeout_s=30.0)
    if c_tp is not None:
        views.append(("teleport_greedy_had_commute", c_tp))
    views.append(("greedy_had_commute", c_orig))

    target_blocks: list[dict[str, Any]] = []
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
            rows = [[cols[j][i] for j in range(m)] for i in range(len(active))]
            r = Mat2([row[:] for row in rows]).rank()
            if r == 18 or r == 7:
                kind = "r18_core" if r == 18 else "r7_check"
                target_blocks.append(
                    {
                        "kind": kind,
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
                print(
                    f"  [Found {kind}] source='{view_name}' seg={s_idx}: r={r}, m={m}, raw_T={raw_t}",
                    flush=True,
                )

    # Order: r=18 cores first (m=92 then m=96), then r=7 bug-fix checks (m=16, m=13)
    target_blocks.sort(key=lambda b: (0 if b["kind"] == "r18_core" else 1, b["m"]))

    rows: list[BlockRow] = []
    meta_runs: list[dict[str, Any]] = []
    saved_winner = False
    best_verified_t = PREV_BEST_T

    for idx, b in enumerate(target_blocks):
        is_r18 = b["kind"] == "r18_core"
        budget = R18_BUDGET_S if is_r18 else R7_BUDGET_S
        hard_to = R18_HARD_TIMEOUT_S if is_r18 else R7_HARD_TIMEOUT_S
        lbl = f"gf2^6_{b['kind']}_m{b['m']}"

        print(
            f"\n[{idx}] Running {lbl}: source='{b['source']}' seg={b['seg_idx']} "
            f"(r={b['r']}, m={b['m']}, budget={budget:.0f}s, hard_timeout={hard_to:.0f}s) ...",
            flush=True,
        )
        imp, summ, log_line = run_lns_block(
            b["active"], b["cols"], b["source"], lbl, budget_s=budget, hard_timeout_s=hard_to
        )
        if log_line:
            print(f"  {log_line}", flush=True)

        final_t_str = "-"
        sv_str = "-"
        saved_path = "-"
        rec: dict[str, Any] = {
            "block": lbl,
            "kind": b["kind"],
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

        # Splice & clean up if an r=18 core improved
        if is_r18 and imp is not None and imp.get("sig_verified") and imp["saved"] > 0:
            rec["qubits_used"] = imp["qubits_used"]
            rec["new_parity_cols"] = imp["new_parity_cols"]
            rep_gates, mod8_ok, n_cliff = synthesize_replacement_block(
                b["blk"], b["n_qubits"], b["active"], imp["new_parity_cols"]
            )
            rec["mod8_valid"] = mod8_ok
            rec["n_diag_cliffords"] = n_cliff
            if mod8_ok:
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

                if final_t < PREV_BEST_T:
                    t_v = time.monotonic()
                    ok, min_ov, max_pd = verify_statevector_21(c_orig, c_clean)
                    sv_str = "SV_PASS(21)" if ok else "SV_FAIL"
                    rec["sv_verify"] = sv_str
                    rec["min_overlap"] = f"{min_ov:.15f}"
                    rec["max_phase_diff"] = f"{max_pd:.2e}"
                    print(
                        f"  -> [Verify 18q] {sv_str}: min_ov={min_ov:.15f}, max_pd={max_pd:.2e} "
                        f"({time.monotonic() - t_v:.2f}s)",
                        flush=True,
                    )
                    if ok and (final_t < best_verified_t or not saved_winner):
                        best_verified_t = final_t
                        saved_winner = True
                        OUT_QASM.parent.mkdir(parents=True, exist_ok=True)
                        OUT_QASM.write_text(c_clean.to_qasm(), encoding="utf-8")
                        saved_path = str(OUT_QASM.relative_to(ROOT))
                        rec["saved_path"] = saved_path
                        print(f"  -> [SAVED] {saved_path} ({final_t}T)", flush=True)
                else:
                    sv_str = "NOT_<150T"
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

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(
        json.dumps(
            {
                "circuit": "gf2^6_mult.qasm",
                "orig_t": c_orig.tcount(),
                "prev_best_t": PREV_BEST_T,
                "best_verified_t": best_verified_t,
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
