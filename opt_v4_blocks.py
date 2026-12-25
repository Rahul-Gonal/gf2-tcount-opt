#!/usr/bin/env python3
"""Unified best optimizer + verification (Part A) and phase-poly block extractor (Part B)."""

from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
import multiprocessing as mp
import queue
import signal
import sys
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import pyzx as zx
from pyzx import todd
from pyzx.optimize import Optimizer
import quizx  # type: ignore[import-not-found]

PART_A_TARGETS = [
    "mod_mult_55.qasm",
    "hwb6.qasm",
    "grover_5.qasm",
    "ham15-low.qasm",
    "qft_4.qasm",
    "csla_mux_3.qasm",
    "gf2^4_mult.qasm",
    "csum_mux_9.qasm",
    "adder_8.qasm",
    "gf2^5_mult.qasm",
    "qcla_adder_10.qasm",
]

PART_B_TARGETS = {
    "mod_mult_55.qasm",
    "hwb6.qasm",
    "grover_5.qasm",
    "ham15-low.qasm",
}


class OpTimeoutError(Exception):
    """Raised when a timed operation exceeds its budget."""


def _alarm_handler(_signum: int, _frame: Any) -> None:
    raise OpTimeoutError("operation timed out")


def run_with_alarm(timeout_s: float, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Execute a pure-Python callable under a SIGALRM wall-clock timeout."""
    if timeout_s <= 0:
        raise OpTimeoutError("non-positive timeout budget")
    old_handler = signal.getsignal(signal.SIGALRM)
    signal.signal(signal.SIGALRM, _alarm_handler)
    signal.setitimer(signal.ITIMER_REAL, timeout_s)
    try:
        return fn(*args, **kwargs)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old_handler)


def _quizx_opt_worker(
    circuit: zx.Circuit,
    out_q: mp.Queue[tuple[str, str | None, str]],
) -> None:
    try:
        g = circuit.to_basic_gates().to_graph(backend="quizx-vec")
        quizx.full_simp(g)
        c_opt = quizx.extract_circuit(g)
        out_q.put(("OK", c_opt.to_qasm(), ""))
    except Exception as exc:
        out_q.put(("ERR", None, f"{type(exc).__name__}: {exc}"))


def _quizx_verify_worker(
    c_orig: zx.Circuit,
    c_opt: zx.Circuit,
    out_q: mp.Queue[tuple[str, bool, str]],
) -> None:
    try:
        comp = c_orig.to_basic_gates()
        comp.add_circuit(c_opt.to_basic_gates().adjoint())
        gq = comp.to_graph(backend="quizx-vec")
        quizx.full_simp(gq)
        is_id = (
            gq.num_vertices() == 2 * c_orig.qubits
            and all(gq.edge_type(e) == zx.EdgeType.SIMPLE for e in gq.edges())
            and all(gq.connected(v, w) for v, w in zip(gq.inputs(), gq.outputs()))
        )
        out_q.put(("OK", is_id, ""))
    except Exception as exc:
        out_q.put(("ERR", False, f"{type(exc).__name__}: {exc}"))


def run_in_fork(target: Callable[..., Any], args: tuple[Any, ...], timeout_s: float) -> Any:
    """Run target(*args, out_q) in a forked process with a hard timeout."""
    if timeout_s <= 0:
        return None
    ctx = mp.get_context("fork")
    out_q: mp.Queue[Any] = ctx.Queue()
    proc = ctx.Process(target=target, args=(*args, out_q))
    proc.start()

    deadline = time.monotonic() + timeout_s
    result = None
    while time.monotonic() < deadline:
        try:
            result = out_q.get(timeout=0.05)
            break
        except queue.Empty:
            if not proc.is_alive():
                try:
                    result = out_q.get(timeout=0.2)
                except queue.Empty:
                    pass
                break

    if result is None:
        if proc.is_alive():
            proc.terminate()
            proc.join(timeout=2.0)
            if proc.is_alive():
                proc.kill()
                proc.join(timeout=1.0)
        else:
            proc.join(timeout=1.0)
        return None

    proc.join(timeout=2.0)
    return result


def run_quizx_extract(circuit: zx.Circuit, timeout_s: float) -> zx.Circuit | None:
    res = run_in_fork(_quizx_opt_worker, (circuit,), timeout_s=timeout_s)
    if res is None:
        return None
    st, qasm_str, _ = res
    if st != "OK" or qasm_str is None:
        return None
    return zx.Circuit.from_qasm(qasm_str)


def run_teleport_reduce(circuit: zx.Circuit, timeout_s: float) -> zx.Circuit | None:
    def _run() -> zx.Circuit:
        g = circuit.to_basic_gates().to_graph()
        g = zx.simplify.teleport_reduce(g)
        try:
            return zx.Circuit.from_graph(g)
        except Exception:
            return zx.extract_circuit(g)

    try:
        return run_with_alarm(timeout_s, _run)
    except (OpTimeoutError, Exception):
        return None


def verify_circuit(c_orig: zx.Circuit, c_opt: zx.Circuit) -> str:
    """Verify c_orig vs c_opt using exact compare_tensors (<=10q) or ZX identity (>10q)."""
    if c_orig.bits or c_opt.bits:
        return "UNVERIFIED"

    if c_orig.qubits <= 10:
        try:
            ok = run_with_alarm(30.0, zx.compare_tensors, c_orig, c_opt, False, "naive")
            return "EXACT_PASS" if ok else "EXACT_FAIL"
        except OpTimeoutError:
            return "TIMEOUT"
        except Exception:
            return "UNVERIFIED"

    res = run_in_fork(_quizx_verify_worker, (c_orig, c_opt), timeout_s=15.0)
    if res is not None:
        st, is_id, _ = res
        if st == "OK" and is_id:
            return "EXACT_PASS"

    try:
        if run_with_alarm(15.0, c_orig.verify_equality, c_opt):
            return "EXACT_PASS"
        return "UNVERIFIED"
    except (OpTimeoutError, NotImplementedError, Exception):
        return "UNVERIFIED"


def is_had_free_clifford_t(gate: zx.circuit.gates.Gate) -> bool:
    """True for Hadamard-free Clifford+T gates (CNOT/CZ/S/Sdg/T/Tdg/Z/X)."""
    if gate.name in ("CNOT", "CZ", "NOT"):
        return True
    if isinstance(gate, zx.circuit.gates.ZPhase):
        return gate.phase.denominator in (1, 2, 4)
    return False


def slice_had_free_blocks(
    circuit: zx.Circuit,
) -> list[tuple[bool, list[zx.circuit.gates.Gate]]]:
    """Decompose circuit into maximal Hadamard-free blocks and separator gates via DAG wave."""
    c = zx.optimize.basic_optimization(circuit.to_basic_gates()).to_basic_gates()
    queues: list[deque[tuple[int, zx.circuit.gates.Gate]]] = [
        deque() for _ in range(c.qubits)
    ]
    for idx, gate in enumerate(c.gates):
        if hasattr(gate, "control"):
            queues[gate.control].append((idx, gate))
            queues[gate.target].append((idx, gate))
        else:
            queues[gate.target].append((idx, gate))

    def front_ready(q: int) -> tuple[int, zx.circuit.gates.Gate] | None:
        if not queues[q]:
            return None
        idx, gate = queues[q][0]
        if hasattr(gate, "control"):
            other = gate.target if q == gate.control else gate.control
            if queues[other] and queues[other][0][0] == idx:
                return (idx, gate)
            return None
        return (idx, gate)

    segments: list[tuple[bool, list[zx.circuit.gates.Gate]]] = []

    while any(queues):
        block: list[zx.circuit.gates.Gate] = []
        while True:
            progressed = False
            for q in range(c.qubits):
                item = front_ready(q)
                if item is not None and is_had_free_clifford_t(item[1]):
                    _, gate = item
                    if hasattr(gate, "control"):
                        queues[gate.control].popleft()
                        queues[gate.target].popleft()
                    else:
                        queues[gate.target].popleft()
                    block.append(gate)
                    progressed = True
            if not progressed:
                break
        if block:
            segments.append((True, block))

        non_hf: list[zx.circuit.gates.Gate] = []
        for q in range(c.qubits):
            item = front_ready(q)
            if item is not None and not is_had_free_clifford_t(item[1]):
                _, gate = item
                if hasattr(gate, "control"):
                    queues[gate.control].popleft()
                    queues[gate.target].popleft()
                else:
                    queues[gate.target].popleft()
                non_hf.append(gate)
        if non_hf:
            segments.append((False, non_hf))

    return segments


def compact_block(
    block: list[zx.circuit.gates.Gate],
) -> tuple[zx.Circuit, list[int], dict[int, int]]:
    """Remap block gates onto contiguous qubits [0..k-1]."""
    active = sorted(
        {
            q
            for g in block
            for q in ([g.control, g.target] if hasattr(g, "control") else [g.target])
        }
    )
    qmap = {q: i for i, q in enumerate(active)}
    inv = {i: q for q, i in qmap.items()}
    sub = zx.Circuit(len(active))
    for g in block:
        g2 = g.copy()
        if hasattr(g2, "control"):
            g2.control = qmap[g2.control]
        g2.target = qmap[g2.target]
        sub.add_gate(g2)
    return sub, active, inv


def optimize_had_free_blocks(
    circuit: zx.Circuit,
    deadline: float,
    per_block_timeout_s: float = 8.0,
) -> zx.Circuit:
    """Optimize all maximal Hadamard-free blocks with >=4 T-gates."""
    segments = slice_had_free_blocks(circuit)
    out_gates: list[zx.circuit.gates.Gate] = []

    for is_hf, seg_gates in segments:
        if not is_hf:
            out_gates.extend(seg_gates)
            continue

        t_in_block = sum(g.tcount() for g in seg_gates if hasattr(g, "tcount"))
        remaining = deadline - time.monotonic()
        if t_in_block < 4 or remaining <= 0.5:
            out_gates.extend(seg_gates)
            continue

        sub, _active, inv = compact_block(seg_gates)
        budget = min(per_block_timeout_s, max(0.5, remaining))
        try:
            sub_opt = run_with_alarm(
                budget, zx.optimize.phase_block_optimize, sub.copy()
            ).to_basic_gates()
            if sub_opt.tcount() < sub.tcount():
                for g in sub_opt.gates:
                    g2 = g.copy()
                    if hasattr(g2, "control"):
                        g2.control = inv[g2.control]
                    g2.target = inv[g2.target]
                    out_gates.append(g2)
            else:
                out_gates.extend(seg_gates)
        except (OpTimeoutError, Exception):
            out_gates.extend(seg_gates)

    res = zx.Circuit(circuit.qubits)
    res.gates = out_gates
    return zx.optimize.basic_optimization(res.to_basic_gates()).to_basic_gates()


def strategy_v2_global(
    c_orig: zx.Circuit,
    deadline: float,
) -> tuple[str, zx.Circuit] | None:
    """V2-style global: QZ -> full_optimize -> QZ -> phase_block_optimize -> QZ."""
    best: zx.Circuit | None = None

    def _keep(cand: zx.Circuit | None) -> None:
        nonlocal best
        if cand is not None and (best is None or cand.tcount() < best.tcount()):
            best = cand

    c_qz1 = run_quizx_extract(c_orig, timeout_s=min(10.0, deadline - time.monotonic()))
    _keep(c_qz1)
    if c_qz1 is None or deadline - time.monotonic() <= 1.0:
        return ("V2_global", best) if best is not None else None

    try:
        c_fo = run_with_alarm(
            min(10.0, deadline - time.monotonic()),
            zx.optimize.full_optimize,
            c_qz1.to_basic_gates(),
        )
        _keep(c_fo)
    except (OpTimeoutError, Exception):
        c_fo = None

    seed2 = c_fo if c_fo is not None else c_qz1
    if deadline - time.monotonic() > 1.0:
        c_qz2 = run_quizx_extract(seed2, timeout_s=min(8.0, deadline - time.monotonic()))
        _keep(c_qz2)
    else:
        c_qz2 = None

    seed3 = c_qz2 if c_qz2 is not None else seed2
    if deadline - time.monotonic() > 1.0:
        try:
            c_pbo = run_with_alarm(
                min(10.0, deadline - time.monotonic()),
                zx.optimize.phase_block_optimize,
                seed3.to_basic_gates(),
            )
            _keep(c_pbo)
        except (OpTimeoutError, Exception):
            c_pbo = None

        if c_pbo is not None and deadline - time.monotonic() > 1.0:
            c_qz3 = run_quizx_extract(c_pbo, timeout_s=min(8.0, deadline - time.monotonic()))
            _keep(c_qz3)

    return ("V2_global", best) if best is not None else None


def strategy_v3_blocks(
    c_orig: zx.Circuit,
    deadline: float,
) -> tuple[str, zx.Circuit] | None:
    """V3-style block-slice: QZ -> maximal Hadamard-free block PBO, up to 3 rounds."""
    best = c_orig.copy()
    improved_any = False

    for _ in range(3):
        remaining = deadline - time.monotonic()
        if remaining <= 1.0:
            break
        c_qz = run_quizx_extract(best, timeout_s=min(8.0, remaining))
        if c_qz is not None and c_qz.tcount() < best.tcount():
            best = c_qz
            improved_any = True

        seed = c_qz if c_qz is not None else best
        remaining = deadline - time.monotonic()
        if remaining <= 1.0:
            break
        c_sl = optimize_had_free_blocks(seed, deadline=deadline, per_block_timeout_s=6.0)
        if c_sl.tcount() < best.tcount():
            best = c_sl
            improved_any = True
        elif c_qz is None or c_sl.tcount() == seed.tcount():
            if c_qz is not None and c_qz.tcount() <= best.tcount():
                break

    return ("V3_blocks", best) if improved_any else None


def strategy_multi_perturb(
    c_seed: zx.Circuit,
    deadline: float,
) -> tuple[str, zx.Circuit] | None:
    """Multi-order perturbation: basic_opt + PBO on adjoint/teleport variants."""
    best: zx.Circuit | None = None

    def _keep(cand: zx.Circuit | None) -> None:
        nonlocal best
        if cand is not None and (best is None or cand.tcount() < best.tcount()):
            best = cand

    def _pbo_round(circ: zx.Circuit, budget: float) -> zx.Circuit | None:
        c_b = zx.optimize.basic_optimization(circ.to_basic_gates()).to_basic_gates()
        try:
            return run_with_alarm(budget, zx.optimize.phase_block_optimize, c_b)
        except (OpTimeoutError, Exception):
            return None

    # Variant 1: adjoint -> basic_opt -> PBO -> adjoint -> QZ
    rem = deadline - time.monotonic()
    if rem > 1.0:
        c_adj = _pbo_round(c_seed.adjoint(), min(6.0, rem))
        if c_adj is not None:
            c_v1 = c_adj.adjoint()
            _keep(c_v1)
            if deadline - time.monotonic() > 1.0:
                _keep(run_quizx_extract(c_v1, timeout_s=min(5.0, deadline - time.monotonic())))

    # Variant 2: adjoint -> QZ -> basic_opt -> PBO -> adjoint -> QZ
    rem = deadline - time.monotonic()
    if rem > 1.0:
        c_aqz = run_quizx_extract(c_seed.adjoint(), timeout_s=min(5.0, rem))
        if c_aqz is not None:
            _keep(c_aqz.adjoint())
            rem2 = deadline - time.monotonic()
            if rem2 > 1.0:
                c_apbo = _pbo_round(c_aqz, min(6.0, rem2))
                if c_apbo is not None:
                    c_v2 = c_apbo.adjoint()
                    _keep(c_v2)
                    if deadline - time.monotonic() > 1.0:
                        _keep(run_quizx_extract(c_v2, timeout_s=min(5.0, deadline - time.monotonic())))

    # Variant 3: teleport_reduce -> basic_opt -> PBO -> QZ
    rem = deadline - time.monotonic()
    if rem > 1.0:
        c_tr = run_teleport_reduce(c_seed, timeout_s=min(5.0, rem))
        if c_tr is not None:
            _keep(c_tr)
            rem2 = deadline - time.monotonic()
            if rem2 > 1.0:
                c_tpbo = _pbo_round(c_tr, min(6.0, rem2))
                _keep(c_tpbo)
                if c_tpbo is not None and deadline - time.monotonic() > 1.0:
                    _keep(run_quizx_extract(c_tpbo, timeout_s=min(5.0, deadline - time.monotonic())))

    return ("Multi_perturb", best) if best is not None else None


def run_portfolio(
    c_orig: zx.Circuit,
    total_budget_s: float = 45.0,
) -> tuple[zx.Circuit, str]:
    """Run all 3 portfolio strategies within total_budget_s and return winner."""
    start = time.monotonic()
    hard_deadline = start + total_budget_s

    best_circ = c_orig.copy()
    best_strategy = "Orig"

    def _update(label: str, res: tuple[str, zx.Circuit] | None) -> None:
        nonlocal best_circ, best_strategy
        if res is None:
            return
        strat_name, cand = res
        if cand.tcount() < best_circ.tcount():
            best_circ = cand
            best_strategy = strat_name

    # Allocate ~15s per strategy cleanly within the 45s total budget
    s1_deadline = min(hard_deadline, start + 18.0)
    _update("V2_global", strategy_v2_global(c_orig, s1_deadline))

    s2_deadline = min(hard_deadline, time.monotonic() + 14.0)
    if s2_deadline - time.monotonic() > 1.0:
        _update("V3_blocks", strategy_v3_blocks(c_orig, s2_deadline))

    # Seed Multi_perturb from the best circuit found so far (and c_orig if time allows)
    s3_deadline = hard_deadline
    if s3_deadline - time.monotonic() > 1.0:
        _update("Multi_perturb", strategy_multi_perturb(best_circ, s3_deadline))

    return best_circ, best_strategy


def extract_parity_blocks(
    circuit: zx.Circuit,
    min_t_gates: int = 4,
) -> list[dict[str, Any]]:
    """Part B: extract maximal Hadamard-free blocks (>=4 T-gates) and F_2 parity matrices."""
    segments = slice_had_free_blocks(circuit)
    extracted: list[dict[str, Any]] = []

    for is_hf, seg_gates in segments:
        if not is_hf:
            continue
        t_in_block = sum(g.tcount() for g in seg_gates if hasattr(g, "tcount"))
        if t_in_block < min_t_gates:
            continue

        sub, active_qubits, _inv = compact_block(seg_gates)
        clean_sub, _corr = Optimizer(sub).parse_circuit(separate_correction=True)
        phase_poly, _ = todd.phase_gates_to_poly(clean_sub.gates, clean_sub.qubits)
        mt = phase_poly.to_par_matrix().transpose()
        todd.remove_trivial_cols(mt)
        P = mt.transpose()

        extracted.append(
            {
                "block_index": len(extracted),
                "qubits_used": active_qubits,
                "n_qubits": len(active_qubits),
                "num_t_gates": t_in_block,
                "num_parity_cols": P.cols(),
                "rank": P.rank(),
                "parity_matrix_rows": P.data,
                "parity_matrix_cols": P.transpose().data,
            }
        )

    return extracted


def load_v3_baselines(csv_path: Path) -> dict[str, int]:
    baselines: dict[str, int] = {}
    if not csv_path.is_file():
        return baselines
    with csv_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("v3_best", "").isdigit():
                baselines[row["circuit"]] = int(row["v3_best"])
    return baselines


@dataclass
class RowV4:
    circuit: str
    qubits: int
    orig_t: int
    v3_best: int | None
    v4_best: int
    winning_strategy: str
    verify: str
    num_blocks_extracted: str


def print_summary_table(rows: list[RowV4]) -> None:
    headers = [
        "Circuit",
        "Q",
        "OrigT",
        "V3_Best",
        "V4_Best",
        "Winning_Strategy",
        "Verify",
        "Num_Blocks_Extracted",
    ]
    body = [
        [
            r.circuit,
            str(r.qubits),
            str(r.orig_t),
            str(r.v3_best) if r.v3_best is not None else "-",
            str(r.v4_best),
            r.winning_strategy,
            r.verify,
            r.num_blocks_extracted,
        ]
        for r in rows
    ]

    widths = [len(h) for h in headers]
    for cells in body:
        for i, cell in enumerate(cells):
            widths[i] = max(widths[i], len(cell))

    def _fmt(cells: list[str]) -> str:
        parts = []
        for i, cell in enumerate(cells):
            if i in (0, 5, 6):
                parts.append(cell.ljust(widths[i]))
            else:
                parts.append(cell.rjust(widths[i]))
        return " | ".join(parts)

    sep = "-+-".join("-" * w for w in widths)
    print()
    print(_fmt(headers))
    print(sep)
    for cells in body:
        print(_fmt(cells))
    print()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Unified portfolio optimizer + block extractor (v4).")
    parser.add_argument("--circuits-dir", type=Path, default=Path("circuits/qasm"))
    parser.add_argument("--v3-csv", type=Path, default=Path("results/opt_v3.csv"))
    parser.add_argument("--output-csv", type=Path, default=Path("results/opt_v4.csv"))
    parser.add_argument("--qasm-dir", type=Path, default=Path("results/best_qasm"))
    parser.add_argument("--blocks-dir", type=Path, default=Path("results/blocks"))
    parser.add_argument("--budget", type=float, default=45.0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    print(f"pyzx version : {importlib.metadata.version('pyzx')}")
    print(f"quizx version: {importlib.metadata.version('quizx')}")

    v3_baselines = load_v3_baselines(args.v3_csv)
    args.qasm_dir.mkdir(parents=True, exist_ok=True)
    args.blocks_dir.mkdir(parents=True, exist_ok=True)
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)

    rows: list[RowV4] = []
    part_b_details: list[tuple[str, list[dict[str, Any]]]] = []

    for idx, name in enumerate(PART_A_TARGETS, start=1):
        path = args.circuits_dir / name
        if not path.is_file():
            print(f"[SKIP] Missing {path}", file=sys.stderr)
            continue

        c_orig = zx.Circuit.load(str(path)).to_basic_gates()
        orig_t = c_orig.tcount()
        qubits = c_orig.qubits
        print(f"[{idx}/{len(PART_A_TARGETS)}] {name} (q={qubits}, orig_t={orig_t})", flush=True)

        c_best, winning_strategy = run_portfolio(c_orig, total_budget_s=args.budget)
        v4_best = c_best.tcount()
        verify_status = verify_circuit(c_orig, c_best)

        stem = Path(name).stem
        out_qasm_path = args.qasm_dir / f"{stem}.qasm"
        out_qasm_path.write_text(c_best.to_qasm(), encoding="utf-8")

        num_blocks_str = "-"
        if name in PART_B_TARGETS:
            c_win_loaded = zx.Circuit.load(str(out_qasm_path)).to_basic_gates()
            blocks = extract_parity_blocks(c_win_loaded, min_t_gates=4)
            blocks_path = args.blocks_dir / f"{stem}.json"
            blocks_payload = {
                "circuit": name,
                "qubits": qubits,
                "orig_t": orig_t,
                "v4_best": v4_best,
                "num_blocks": len(blocks),
                "blocks": blocks,
            }
            blocks_path.write_text(json.dumps(blocks_payload, indent=2), encoding="utf-8")
            num_blocks_str = str(len(blocks))
            part_b_details.append((name, blocks))

        rows.append(
            RowV4(
                circuit=name,
                qubits=qubits,
                orig_t=orig_t,
                v3_best=v3_baselines.get(name),
                v4_best=v4_best,
                winning_strategy=winning_strategy,
                verify=verify_status,
                num_blocks_extracted=num_blocks_str,
            )
        )

    fieldnames = [
        "circuit",
        "qubits",
        "orig_t",
        "v3_best",
        "v4_best",
        "winning_strategy",
        "verify",
        "num_blocks_extracted",
    ]
    with args.output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            d = r.__dict__.copy()
            d["v3_best"] = "" if r.v3_best is None else str(r.v3_best)
            writer.writerow(d)

    print_summary_table(rows)
    print(f"Saved summary ({len(rows)} rows) to {args.output_csv}")
    print(f"Saved winning .qasm circuits to {args.qasm_dir}")
    print(f"Saved extracted blocks JSON to {args.blocks_dir}")

    print("\nPart B — Extracted Phase-Polynomial Blocks (>= 4 T-gates):")
    for cname, blocks in part_b_details:
        print(f"  {cname} ({len(blocks)} blocks):")
        if not blocks:
            print("    (no blocks with >= 4 T-gates)")
        for b in blocks:
            print(
                f"    block {b['block_index']}: n_qubits={b['n_qubits']}, "
                f"n_T_gates={b['num_t_gates']} (parity_cols={b['num_parity_cols']}), "
                f"rank={b['rank']}"
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
