#!/usr/bin/env python3
"""Run upgraded lns_block_solver (r<=15, m<=128) on the two r=15, m=86 blocks of
results/verified_zx_qasm/gf2^5_mult_best.qasm (89T) with a 30s per-block budget.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import pyzx as zx
from pyzx.linalg import Mat2

from apply_lns_gf2_4 import (
    block_parity_cols,
    decompose_greedy_segments,
    synthesize_replacement_block,
    verify_full_12q,
)
from push_gf2_mult import _dummy_block
from scale_batch import safe_teleport_reduce

ROOT = Path(__file__).resolve().parent
SOLVER_EXE = ROOT / "lns_block_solver"
GF2_5_BEST = ROOT / "results" / "verified_zx_qasm" / "gf2^5_mult_best.qasm"
GF2_5_ORIG = ROOT / "circuits" / "qasm" / "gf2^5_mult.qasm"
OUT_JSON = ROOT / "results" / "lns_gf2_5_core.json"
OUT_QASM = ROOT / "results" / "verified_zx_qasm" / "gf2^5_mult_r15.qasm"
BUDGET_S = 60.0
HARD_TIMEOUT_S = BUDGET_S + 10.0


def run_lns_r15_block(
    qubits_used: list[int],
    cols: list[list[int]],
    source: str,
    block_index: int,
    budget_s: float = BUDGET_S,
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
            json.dumps({"circuit": f"gf2^5_best_blk{block_index}", "blocks": [target_blk, _dummy_block(5)]}),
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
                timeout=HARD_TIMEOUT_S,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return None, None, f"HARD_TIMEOUT>{HARD_TIMEOUT_S:.0f}s"

        if proc.returncode != 0:
            return None, None, f"ERR exit={proc.returncode}: {proc.stderr.strip()}"

        target_line = ""
        for ln in proc.stdout.splitlines():
            if f"gf2^5_best_blk{block_index}" in ln and ln.startswith("[LNS]"):
                target_line = ln.strip()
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
        return imp, summ, target_line


def main() -> int:
    if not SOLVER_EXE.exists():
        print(f"ERROR: Missing {SOLVER_EXE}", file=sys.stderr, flush=True)
        return 1

    c_best = zx.Circuit.load(str(GF2_5_BEST)).to_basic_gates()
    c_orig = zx.Circuit.load(str(GF2_5_ORIG)).to_basic_gates()
    print(
        f"Loaded {GF2_5_BEST.relative_to(ROOT)}: q={c_best.qubits}, T={c_best.tcount()}",
        flush=True,
    )

    views: list[tuple[str, zx.Circuit]] = [("greedy_had_commute", c_best)]
    c_tp = safe_teleport_reduce(c_best, timeout_s=30.0)
    if c_tp is not None:
        views.append(("teleport_greedy_had_commute", c_tp))

    results: list[dict[str, Any]] = []
    bidx = 0
    saved_qasm_path = "-"
    best_spliced_t = c_best.tcount()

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
                f"\n[Block {bidx}] source='{view_name}' seg={s_idx} (r={r}, m={m}, raw_T={raw_t}, "
                f"budget={BUDGET_S:.0f}s) ...",
                flush=True,
            )
            imp, summ, log_line = run_lns_r15_block(
                active, cols, view_name, block_index=bidx, budget_s=BUDGET_S
            )
            if log_line:
                print(f"  {log_line}", flush=True)

            if summ is not None:
                rec = {
                    "block_index": bidx,
                    "source": view_name,
                    "r": summ["rank"],
                    "orig_m": summ["orig_m"],
                    "best_m": summ["best_m"],
                    "saved": summ["saved"],
                    "restarts": summ.get("restarts", 0),
                    "total_iters": summ.get("total_iters", 0),
                    "threads": summ.get("threads", 1),
                    "runtime_s": summ["runtime_s"],
                    "sig_verified": summ["sig_verified"],
                    "sv_verify": "-",
                    "saved_path": "-",
                }
                if imp is not None and imp.get("sig_verified") and imp["saved"] > 0:
                    rec["qubits_used"] = imp["qubits_used"]
                    rec["new_parity_cols"] = imp["new_parity_cols"]
                print(
                    f"  -> restarts={rec['restarts']} | total_iters={rec['total_iters']} (threads={rec['threads']}) "
                    f"| Orig_m={rec['orig_m']} -> Best_m={rec['best_m']} | Saved={rec['saved']} "
                    f"| Runtime_s={rec['runtime_s']:.2f} | Sig_Verified={rec['sig_verified']}",
                    flush=True,
                )

                if imp is not None and imp.get("sig_verified") and imp["saved"] > 0:
                    rep_gates, mod8_ok, n_cliff = synthesize_replacement_block(
                        blk, n_qubits, active, imp["new_parity_cols"]
                    )
                    if mod8_ok:
                        out_gates: list[zx.circuit.gates.Gate] = []
                        for s2_idx, (b2, h2) in enumerate(segments):
                            if s2_idx == s_idx:
                                out_gates.extend(rep_gates)
                            else:
                                out_gates.extend(b2)
                            out_gates.extend(h2)
                        out_gates.extend(corr)
                        c_new = zx.Circuit(n_qubits)
                        c_new.gates = out_gates
                        c_new = c_new.to_basic_gates()
                        new_t = c_new.tcount()
                        ok, min_ov, max_pd = verify_full_12q(c_orig, c_new)
                        sv_str = "SV_PASS(21)" if ok else "SV_FAIL"
                        rec["sv_verify"] = sv_str
                        print(
                            f"  -> Spliced ({n_cliff} diagonal Cliffords): total T={new_t} "
                            f"| {sv_str} min_ov={min_ov:.15f} max_pd={max_pd:.2e}",
                            flush=True,
                        )
                        if ok and new_t < best_spliced_t:
                            best_spliced_t = new_t
                            OUT_QASM.write_text(c_new.to_qasm(), encoding="utf-8")
                            saved_qasm_path = str(OUT_QASM.relative_to(ROOT))
                            rec["saved_path"] = saved_qasm_path
                            print(f"  -> [SAVED] {saved_qasm_path} ({new_t}T)", flush=True)
                    else:
                        print("  -> [SKIP SPLICE] mod-8 difference not Clifford", flush=True)
                results.append(rec)
            else:
                results.append(
                    {
                        "block_index": bidx,
                        "source": view_name,
                        "r": r,
                        "orig_m": m,
                        "best_m": m,
                        "saved": 0,
                        "runtime_s": 0.0,
                        "sig_verified": False,
                        "sv_verify": "-",
                        "saved_path": "-",
                    }
                )
            bidx += 1

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    headers = [
        "Block",
        "Source",
        "r",
        "Orig_m",
        "Best_m",
        "Saved",
        "Restarts",
        "Total_Iters",
        "Runtime_s",
        "Sig_Verified",
        "SV_Verify",
        "Saved_Path",
    ]
    body = [
        [
            str(x["block_index"]),
            x["source"],
            str(x["r"]),
            str(x["orig_m"]),
            str(x["best_m"]),
            str(x["saved"]),
            str(x.get("restarts", 0)),
            str(x.get("total_iters", 0)),
            f"{x['runtime_s']:.2f}",
            str(x["sig_verified"]).upper(),
            x["sv_verify"],
            x["saved_path"],
        ]
        for x in results
    ]
    widths = [len(h) for h in headers]
    for cells in body:
        for i, cell in enumerate(cells):
            widths[i] = max(widths[i], len(cell))
    left_cols = {1, 9, 10, 11}

    def _fmt(cells: list[str]) -> str:
        return " | ".join(
            cell.ljust(widths[i]) if i in left_cols else cell.rjust(widths[i])
            for i, cell in enumerate(cells)
        )

    print("\n" + _fmt(headers), flush=True)
    print("-+-".join("-" * w for w in widths), flush=True)
    for cells in body:
        print(_fmt(cells), flush=True)
    print(flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
