#!/usr/bin/env python3
"""Apply the winning gf2^4_mult recipe (C++23 LNS splice + adjoint/QuiZX/PBO) to gf2^5_mult."""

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
    OpTimeoutError,
    block_parity_cols,
    decompose_greedy_segments,
    run_with_alarm,
    synthesize_replacement_block,
    verify_full_12q,
)
from push_gf2_mult import _dummy_block, quizx_simp_extract

ROOT = Path(__file__).resolve().parent
V3_REF_T = 102


def run_lns_block_with_summary(
    solver_exe: Path,
    qubits_used: list[int],
    cols: list[list[int]],
    source: str,
    timeout_s: float = 8.0,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Run unmodified ./lns_block_solver on one block via temp slot dir.
    Returns (improvement_or_None, summary_or_None).
    """
    n = len(qubits_used)
    m = len(cols)
    if m < 12 or m > 62 or n == 0:
        return None, None
    rows = [[cols[j][i] for j in range(m)] for i in range(n)]
    r = Mat2([row[:] for row in rows]).rank()
    if r == 0 or r > 13 or m <= r:
        return None, None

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
            json.dumps({"circuit": "target", "blocks": [target_blk, _dummy_block(5)]}),
            encoding="utf-8",
        )
        (td / "csum_mux_9.json").write_text(
            json.dumps({"circuit": "__dummy_b", "blocks": [_dummy_block(0), _dummy_block(3)]}),
            encoding="utf-8",
        )
        out_json = td / "out.json"
        try:
            proc = subprocess.run(
                [str(solver_exe), str(td), str(out_json), f"{timeout_s:.1f}"],
                capture_output=True,
                text=True,
                timeout=timeout_s + 5.0,
                check=False,
            )
        except subprocess.TimeoutExpired:
            print(
                f"    [HARD_TIMEOUT] lns_block_solver exceeded {timeout_s + 5.0:.1f}s "
                f"(r={r}, m={m}); keeping original block.",
                flush=True,
            )
            return None, None
        if proc.returncode != 0:
            print(
                f"    [LNS ERR] exit={proc.returncode}: {proc.stderr.strip()}",
                file=sys.stderr,
                flush=True,
            )
            return None, None

        data = json.loads(out_json.read_text(encoding="utf-8"))
        imp = next(
            (
                item
                for item in data.get("improvements", [])
                if item["circuit"] == "target" and item["block_index"] == 2
            ),
            None,
        )
        summ = next(
            (
                item
                for item in data.get("summary", [])
                if item["circuit"] == "target" and item["block_index"] == 2
            ),
            None,
        )
        return imp, summ


def lns_splice_view(
    view_name: str,
    seed_circ: zx.Circuit,
    solver_exe: Path,
    timeout_s: float = 8.0,
    cache: dict[tuple[int, int, tuple[tuple[int, ...], ...]], tuple[dict[str, Any] | None, dict[str, Any] | None]] | None = None,
) -> tuple[zx.Circuit, int]:
    """Decompose view into greedy segments, run LNS on all (r<=13, 12<=m<=62, m>r) blocks,
    and splice all verified improvements back with exact mod-8 Cliffords + output CNOTs.
    """
    t0 = time.monotonic()
    n_qubits, segments, corr = decompose_greedy_segments(seed_circ)
    out_gates: list[zx.circuit.gates.Gate] = []
    num_improved = 0
    seen_rm: dict[tuple[int, int], tuple[dict[str, Any] | None, dict[str, Any] | None]] = {}

    print(f"\n=== LNS View: {view_name} ({len(segments)} segments) ===", flush=True)
    for s_idx, (blk, hads) in enumerate(segments):
        replaced = False
        if blk:
            raw_t = sum(g.tcount() for g in blk if hasattr(g, "tcount"))
            if raw_t >= 4:
                active, cols = block_parity_cols(blk, n_qubits)
                m = len(cols)
                if m > 0:
                    rows = [[cols[j][i] for j in range(m)] for i in range(len(active))]
                    r = Mat2([row[:] for row in rows]).rank()
                    if m <= r or m < 12:
                        if m >= 4:
                            print(
                                f"  [seg {s_idx}] SKIP (r={r}, m={m}, raw_T={raw_t}: "
                                f"{'m<=r' if m <= r else 'm<12'})",
                                flush=True,
                            )
                    elif r <= 13 and 12 <= m <= 62:
                        sig_key = (r, m, tuple(sorted(tuple(c) for c in cols)))
                        if cache is not None and sig_key in cache:
                            print(
                                f"  [seg {s_idx}] CACHE HIT (r={r}, m={m}) — skipping duplicate LNS call",
                                flush=True,
                            )
                            imp, summ = cache[sig_key]
                        elif (r, m) in seen_rm and cache is None:
                            print(
                                f"  [seg {s_idx}] SKIP duplicate (r={r}, m={m}) signature",
                                flush=True,
                            )
                            imp, summ = None, None
                        else:
                            print(
                                f"  [seg {s_idx}] Running LNS (r={r}, m={m}, raw_T={raw_t}, "
                                f"budget={timeout_s:.1f}s) ...",
                                flush=True,
                            )
                            imp, summ = run_lns_block_with_summary(
                                solver_exe, active, cols, view_name, timeout_s=timeout_s
                            )
                            seen_rm[(r, m)] = (imp, summ)
                            if cache is not None:
                                cache[sig_key] = (imp, summ)
                        if summ is not None:
                            print(
                                f"    -> Orig_m={summ['orig_m']} -> Best_m={summ['best_m']} "
                                f"| Saved={summ['saved']} | Sig_Verified={summ['sig_verified']} "
                                f"({summ['runtime_s']:.2f}s)",
                                flush=True,
                            )
                        if imp is not None and imp.get("sig_verified") and imp["saved"] > 0:
                            rep_gates, mod8_ok, n_cliff = synthesize_replacement_block(
                                blk, n_qubits, active, imp["new_parity_cols"]
                            )
                            if mod8_ok:
                                print(
                                    f"    -> Spliced seg {s_idx} (mod-8 valid, {n_cliff} diagonal Cliffords)",
                                    flush=True,
                                )
                                out_gates.extend(rep_gates)
                                out_gates.extend(hads)
                                num_improved += 1
                                replaced = True
                            else:
                                print(
                                    f"    -> [SKIP SPLICE] seg {s_idx} mod-8 difference not Clifford",
                                    flush=True,
                                )
        if not replaced:
            out_gates.extend(blk)
            out_gates.extend(hads)

    out_gates.extend(corr)
    spliced = zx.Circuit(n_qubits)
    spliced.gates = out_gates
    print(f"  [Stage elapsed] {view_name}: {time.monotonic() - t0:.2f}s", flush=True)
    return spliced.to_basic_gates(), num_improved


def _safe_pbo(circ: zx.Circuit, timeout_s: float = 35.0) -> zx.Circuit | None:
    try:
        return run_with_alarm(
            timeout_s, zx.optimize.phase_block_optimize, circ.to_basic_gates()
        ).to_basic_gates()
    except (OpTimeoutError, Exception) as exc:
        print(f"    [PBO stopped] {type(exc).__name__}: {exc}", flush=True)
        return None


def _round_a(circ: zx.Circuit, pbo_timeout_s: float = 35.0) -> zx.Circuit | None:
    """(a) QuiZX full_simp -> extract -> phase_block_optimize."""
    c_qz = quizx_simp_extract(circ)
    if c_qz is None:
        return None
    c_pbo = _safe_pbo(c_qz, timeout_s=pbo_timeout_s)
    return c_pbo if (c_pbo is not None and c_pbo.tcount() <= c_qz.tcount()) else c_qz


def _round_b(circ: zx.Circuit, pbo_timeout_s: float = 35.0) -> zx.Circuit | None:
    """(b) c.adjoint() -> QuiZX full_simp -> extract -> phase_block_optimize -> adjoint()."""
    c_adj = circ.adjoint().to_basic_gates()
    c_qz = quizx_simp_extract(c_adj)
    if c_qz is None:
        return None
    c_pbo = _safe_pbo(c_qz, timeout_s=pbo_timeout_s)
    c_mid = c_pbo if (c_pbo is not None and c_pbo.tcount() <= c_qz.tcount()) else c_qz
    return c_mid.adjoint().to_basic_gates()


def run_cleanup_portfolio(
    label: str,
    c_start: zx.Circuit,
    pbo_timeout_s: float = 35.0,
) -> tuple[str, int, zx.Circuit]:
    """Run (a), (b), and (c) (repeat (b) once more if T-count dropped)."""
    t0 = time.monotonic()
    raw_t = c_start.tcount()
    best = c_start.to_basic_gates()
    best_tag = f"{label}_raw"

    print(f"\n=== Cleanup Portfolio: {label} (raw_T={raw_t}) ===", flush=True)

    # (a) QuiZX -> extract -> PBO
    c_a = _round_a(c_start, pbo_timeout_s=pbo_timeout_s)
    if c_a is not None:
        print(f"  (a) QZ -> PBO: T={c_a.tcount()}", flush=True)
        if c_a.tcount() < best.tcount():
            best = c_a
            best_tag = f"{label}_(a)"
    else:
        print("  (a) QZ -> PBO: FAILED", flush=True)

    # (b) adjoint -> QuiZX -> extract -> PBO -> adjoint
    seed_b = c_a if (c_a is not None and c_a.tcount() <= c_start.tcount()) else c_start
    c_b1 = _round_b(seed_b, pbo_timeout_s=pbo_timeout_s)
    if c_b1 is not None:
        print(f"  (b) adj -> QZ -> PBO -> adj: T={c_b1.tcount()}", flush=True)
        dropped = c_b1.tcount() < best.tcount()
        if dropped:
            best = c_b1
            best_tag = f"{label}_(b)"
        # (c) repeat (b) one more round if T-count dropped
        if dropped:
            c_c = _round_b(best, pbo_timeout_s=pbo_timeout_s)
            if c_c is not None:
                print(f"  (c) repeat (b): T={c_c.tcount()}", flush=True)
                if c_c.tcount() < best.tcount():
                    best = c_c
                    best_tag = f"{label}_(c)"
            else:
                print("  (c) repeat (b): FAILED", flush=True)
    else:
        print("  (b) adj -> QZ -> PBO -> adj: FAILED", flush=True)

    print(f"  [Stage elapsed] cleanup({label}): {time.monotonic() - t0:.2f}s", flush=True)
    return best_tag, raw_t, best


@dataclass
class Row:
    pipeline: str
    raw_t: int
    final_t: int
    delta_vs_102: int
    sv_verify: str
    min_overlap: str
    saved_path: str
    circ: zx.Circuit
    verified: bool = False


def main() -> int:
    orig_path = ROOT / "circuits" / "qasm" / "gf2^5_mult.qasm"
    out_dir = ROOT / "results" / "verified_zx_qasm"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_qasm = out_dir / "gf2^5_mult_best.qasm"
    solver_exe = ROOT / "lns_block_solver"

    if not solver_exe.exists():
        print(f"ERROR: Missing {solver_exe}. Compile it first via run_lns_solver.py.", file=sys.stderr)
        return 1

    t_all = time.monotonic()
    c_orig = zx.Circuit.load(str(orig_path)).to_basic_gates()
    print(f"Loaded {orig_path.name}: q={c_orig.qubits}, orig_T={c_orig.tcount()}", flush=True)

    # 1-3. Reconstruct both Hadamard-commuted views, run LNS (8s/block), splice improvements
    lns_cache: dict[
        tuple[int, int, tuple[tuple[int, ...], ...]],
        tuple[dict[str, Any] | None, dict[str, Any] | None],
    ] = {}
    c_greedy_spliced, n_imp_g = lns_splice_view(
        "greedy_had_commute", c_orig, solver_exe, timeout_s=8.0, cache=lns_cache
    )
    print(
        f"  -> greedy_had_commute spliced T={c_greedy_spliced.tcount()} "
        f"({n_imp_g} blocks improved) | total_elapsed={time.monotonic() - t_all:.2f}s",
        flush=True,
    )

    c_tp_seed = zx.Circuit.from_graph(
        zx.simplify.teleport_reduce(
            zx.optimize.basic_optimization(c_orig.to_basic_gates()).to_graph()
        )
    ).to_basic_gates()
    c_tp_spliced, n_imp_tp = lns_splice_view(
        "teleport_greedy_had_commute", c_tp_seed, solver_exe, timeout_s=8.0, cache=lns_cache
    )
    print(
        f"  -> teleport_greedy_had_commute spliced T={c_tp_spliced.tcount()} "
        f"({n_imp_tp} blocks improved) | total_elapsed={time.monotonic() - t_all:.2f}s",
        flush=True,
    )

    # 4. Run cleanup portfolio on each spliced circuit + original 175T baseline
    rows: list[Row] = []
    for base_label, seed_c in [
        ("orig_175T", c_orig),
        ("lns_greedy", c_greedy_spliced),
        ("lns_teleport", c_tp_spliced),
    ]:
        win_tag, raw_t, win_circ = run_cleanup_portfolio(base_label, seed_c, pbo_timeout_s=35.0)
        print(
            f"  -> {base_label} done: best={win_tag} (T={win_circ.tcount()}) "
            f"| total_elapsed={time.monotonic() - t_all:.2f}s",
            flush=True,
        )
        rows.append(
            Row(
                pipeline=win_tag,
                raw_t=raw_t,
                final_t=win_circ.tcount(),
                delta_vs_102=win_circ.tcount() - V3_REF_T,
                sv_verify="PENDING",
                min_overlap="-",
                saved_path="-",
                circ=win_circ,
            )
        )

    # 5-6. Verify lowest T-count candidate on 15 qubits (32768-dim SV: 16 basis + 5 random)
    t_ver = time.monotonic()
    rows.sort(key=lambda r: r.final_t)
    print("\n=== 15-Qubit Statevector Verification (16 basis + 5 random superpositions) ===", flush=True)
    saved_any = False
    for r in rows:
        ok, min_ov, max_pd = verify_full_12q(c_orig, r.circ)
        r.verified = ok
        r.sv_verify = "SV_PASS(21)" if ok else "SV_FAIL"
        r.min_overlap = f"{min_ov:.15f}"
        print(
            f"  [{r.pipeline}] T={r.final_t} -> {r.sv_verify} "
            f"(min_ov={min_ov:.15f}, max_phase_diff={max_pd:.2e})",
            flush=True,
        )
        if ok and not saved_any:
            out_qasm.write_text(r.circ.to_qasm(), encoding="utf-8")
            r.saved_path = str(out_qasm.relative_to(ROOT))
            saved_any = True
            break
    print(
        f"  [Stage elapsed] verification: {time.monotonic() - t_ver:.2f}s "
        f"| total_elapsed={time.monotonic() - t_all:.2f}s",
        flush=True,
    )

    # Print summary table
    headers = [
        "Pipeline",
        "Raw_T",
        "Final_T",
        "Delta_vs_102T",
        "SV_Verify",
        "Min_Overlap",
        "Saved_Path",
    ]
    body = [
        [
            r.pipeline,
            str(r.raw_t),
            str(r.final_t),
            f"{r.delta_vs_102:+d}",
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

    def _fmt(cells: list[str]) -> str:
        return " | ".join(
            cell.ljust(widths[i]) if i in (0, 4, 6) else cell.rjust(widths[i])
            for i, cell in enumerate(cells)
        )

    print()
    print(_fmt(headers))
    print("-+-".join("-" * w for w in widths))
    for cells in body:
        print(_fmt(cells))
    print()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
