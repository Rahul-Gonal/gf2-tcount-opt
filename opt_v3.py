#!/usr/bin/env python3
"""Iterative fixpoint T-count optimizer (opt_v3) with reliable verification."""

from __future__ import annotations

import argparse
import csv
import importlib.metadata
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
import quizx  # type: ignore[import-not-found]

TARGET_CIRCUITS = [
    "csla_mux_3.qasm",
    "gf2^4_mult.qasm",
    "csum_mux_9.qasm",
    "mod_mult_55.qasm",
    "adder_8.qasm",
    "ham15-med.qasm",
    "ham15-low.qasm",
    "grover_5.qasm",
    "qcla_mod_7.qasm",
    "hwb6.qasm",
    "qcla_com_7.qasm",
    "qft_4.qasm",
    "mod_red_21.qasm",
    "gf2^5_mult.qasm",
    "gf2^6_mult.qasm",
    "gf2^7_mult.qasm",
    "gf2^8_mult.qasm",
    "qcla_adder_10.qasm",
]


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


def run_in_fork(
    target: Callable[..., Any],
    args: tuple[Any, ...],
    timeout_s: float,
) -> Any:
    """Run a target function in a forked process with a hard timeout."""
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


def verify_circuit(c_orig: zx.Circuit, c_opt: zx.Circuit) -> str:
    """Verify mathematical equivalence between c_orig and c_opt."""
    if c_orig.bits or c_opt.bits:
        return "UNVERIFIED"

    if c_orig.qubits <= 10:
        try:
            ok = run_with_alarm(
                30.0, zx.compare_tensors, c_orig, c_opt, False, "naive"
            )
            return "EXACT_PASS" if ok else "EXACT_FAIL"
        except OpTimeoutError:
            return "TIMEOUT"
        except Exception:
            return "UNVERIFIED"

    # >10 qubits: (a) QuiZX full_simp identity check
    res = run_in_fork(_quizx_verify_worker, (c_orig, c_opt), timeout_s=15.0)
    if res is not None:
        st, is_id, _ = res
        if st == "OK" and is_id:
            return "EXACT_PASS"

    # (b) Fallback to PyZX verify_equality; inconclusive False -> UNVERIFIED
    try:
        if run_with_alarm(15.0, c_orig.verify_equality, c_opt):
            return "EXACT_PASS"
        return "UNVERIFIED"
    except (OpTimeoutError, NotImplementedError, Exception):
        return "UNVERIFIED"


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


def is_had_free_clifford_t(gate: zx.circuit.gates.Gate) -> bool:
    """True for Hadamard-free Clifford+T gates supported by phase_block_optimize."""
    if gate.name in ("CNOT", "CZ", "NOT"):
        return True
    if isinstance(gate, zx.circuit.gates.ZPhase):
        return gate.phase.denominator in (1, 2, 4)
    return False


def optimize_had_free_blocks(
    circuit: zx.Circuit,
    deadline: float,
    per_block_timeout_s: float = 10.0,
) -> zx.Circuit:
    """Slice circuit into maximal Hadamard-free subcircuits and TODD-optimize >=4T blocks."""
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

    out_gates: list[zx.circuit.gates.Gate] = []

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
            t_in_block = sum(g.tcount() for g in block if hasattr(g, "tcount"))
            remaining = deadline - time.monotonic()
            if t_in_block >= 4 and remaining > 0.5:
                active = sorted(
                    {
                        q
                        for g in block
                        for q in (
                            [g.control, g.target]
                            if hasattr(g, "control")
                            else [g.target]
                        )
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

                block_budget = min(per_block_timeout_s, max(0.5, remaining))
                try:
                    sub_opt = run_with_alarm(
                        block_budget, zx.optimize.phase_block_optimize, sub.copy()
                    ).to_basic_gates()
                    if sub_opt.tcount() < sub.tcount():
                        for g in sub_opt.gates:
                            g2 = g.copy()
                            if hasattr(g2, "control"):
                                g2.control = inv[g2.control]
                            g2.target = inv[g2.target]
                            out_gates.append(g2)
                    else:
                        out_gates.extend(block)
                except (OpTimeoutError, Exception):
                    out_gates.extend(block)
            else:
                out_gates.extend(block)

        # Emit ready non-Hadamard-free gates (e.g. HAD)
        for q in range(c.qubits):
            item = front_ready(q)
            if item is not None and not is_had_free_clifford_t(item[1]):
                _, gate = item
                if hasattr(gate, "control"):
                    queues[gate.control].popleft()
                    queues[gate.target].popleft()
                else:
                    queues[gate.target].popleft()
                out_gates.append(gate)

    res = zx.Circuit(c.qubits)
    res.gates = out_gates
    return zx.optimize.basic_optimization(res.to_basic_gates()).to_basic_gates()


def run_direct_pbo(circuit: zx.Circuit, timeout_s: float) -> zx.Circuit | None:
    """Run direct phase_block_optimize (and full_optimize) when T-count <= 150."""
    if circuit.tcount() > 150 or timeout_s <= 0.5:
        return None
    best: zx.Circuit | None = None
    for fn in (zx.optimize.phase_block_optimize, zx.optimize.full_optimize):
        try:
            cand = run_with_alarm(timeout_s, fn, circuit.to_basic_gates())
            if best is None or cand.tcount() < best.tcount():
                best = cand
        except (OpTimeoutError, Exception):
            continue
    return best


def optimize_fixpoint(
    c_orig: zx.Circuit,
    max_rounds: int = 4,
    circuit_timeout_s: float = 60.0,
) -> tuple[zx.Circuit, list[int], float]:
    """Run iterative fixpoint optimization up to max_rounds within circuit_timeout_s."""
    t_start = time.monotonic()
    deadline = t_start + circuit_timeout_s

    c_best = c_orig.copy()
    best_t = c_best.tcount()
    trajectory: list[int] = [best_t]

    for _round_idx in range(1, max_rounds + 1):
        remaining = deadline - time.monotonic()
        if remaining <= 1.0:
            break

        candidates: list[zx.Circuit] = []

        # 1. QuiZX full_simp -> extract_circuit & teleport_reduce
        c_qz = run_quizx_extract(c_best, timeout_s=min(15.0, remaining))
        if c_qz is not None:
            candidates.append(c_qz)

        remaining = deadline - time.monotonic()
        if remaining > 1.0:
            c_tr = run_teleport_reduce(c_best, timeout_s=min(10.0, remaining))
            if c_tr is not None:
                candidates.append(c_tr)

        # Pick best ZX graph-simplified candidate to also feed block-slicer / direct PBO
        zx_best = min(candidates, key=lambda c: c.tcount()) if candidates else None

        # 2. Maximal Hadamard-free block slicing + phase_block_optimize (>=4T, 10s/block)
        for seed in [c_best, zx_best]:
            if seed is None:
                continue
            remaining = deadline - time.monotonic()
            if remaining <= 1.0:
                break
            c_sl = optimize_had_free_blocks(seed, deadline=deadline, per_block_timeout_s=10.0)
            candidates.append(c_sl)

        # 3. Direct phase_block_optimize / full_optimize if total T-count <= 150
        for seed in [c_best, zx_best]:
            if seed is None or seed.tcount() > 150:
                continue
            remaining = deadline - time.monotonic()
            if remaining <= 1.0:
                break
            c_pbo = run_direct_pbo(seed, timeout_s=min(12.0, remaining))
            if c_pbo is not None:
                candidates.append(c_pbo)

        if not candidates:
            break

        c_round_best = min(candidates, key=lambda c: c.tcount())
        if c_round_best.tcount() < best_t:
            c_best = c_round_best
            best_t = c_best.tcount()
            trajectory.append(best_t)
        else:
            break

    elapsed_s = time.monotonic() - t_start
    return c_best, trajectory, elapsed_s


@dataclass
class RowV3:
    circuit: str
    qubits: int
    orig_t: int
    qz_t: int | None
    v2_best: int | None
    v3_best: int
    trajectory: str
    delta_vs_v2: int | None
    verify: str
    runtime_s: float


def load_v2_baselines(csv_path: Path) -> dict[str, tuple[int | None, int | None]]:
    """Return {circuit_name: (qz_t, best_t)} from benchmark_v2.csv if present."""
    baselines: dict[str, tuple[int | None, int | None]] = {}
    if not csv_path.is_file():
        return baselines
    with csv_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            qz = int(row["qz_t"]) if row["qz_t"].isdigit() else None
            best = int(row["best_t"]) if row["best_t"].isdigit() else None
            baselines[row["circuit"]] = (qz, best)
    return baselines


def print_table(rows: list[RowV3]) -> None:
    headers = [
        "Circuit",
        "Q",
        "OrigT",
        "QZ_T",
        "V2_Best",
        "V3_Best",
        "Trajectory",
        "Delta_vs_V2",
        "Verify",
        "Runtime_s",
    ]
    body: list[list[str]] = []
    for r in rows:
        qz_str = str(r.qz_t) if r.qz_t is not None else "-"
        v2_str = str(r.v2_best) if r.v2_best is not None else "-"
        delta_str = f"{r.delta_vs_v2:+d}" if r.delta_vs_v2 is not None else "-"
        body.append(
            [
                r.circuit,
                str(r.qubits),
                str(r.orig_t),
                qz_str,
                v2_str,
                str(r.v3_best),
                r.trajectory,
                delta_str,
                r.verify,
                f"{r.runtime_s:.2f}",
            ]
        )

    widths = [len(h) for h in headers]
    for cells in body:
        for i, cell in enumerate(cells):
            widths[i] = max(widths[i], len(cell))

    def _fmt(cells: list[str]) -> str:
        parts = []
        for i, cell in enumerate(cells):
            if i in (0, 6, 8):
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
    parser = argparse.ArgumentParser(description="Iterative fixpoint T-count optimizer v3.")
    parser.add_argument("--circuits-dir", type=Path, default=Path("circuits/qasm"))
    parser.add_argument("--v2-csv", type=Path, default=Path("results/benchmark_v2.csv"))
    parser.add_argument("--output", type=Path, default=Path("results/opt_v3.csv"))
    parser.add_argument("--max-rounds", type=int, default=4)
    parser.add_argument("--circuit-timeout", type=float, default=60.0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    print(f"pyzx version : {importlib.metadata.version('pyzx')}")
    print(f"quizx version: {importlib.metadata.version('quizx')}")

    v2_baselines = load_v2_baselines(args.v2_csv)
    rows: list[RowV3] = []

    for idx, name in enumerate(TARGET_CIRCUITS, start=1):
        path = args.circuits_dir / name
        if not path.is_file():
            print(f"[SKIP] Missing {path}", file=sys.stderr)
            continue

        c_orig = zx.Circuit.load(str(path)).to_basic_gates()
        orig_t = c_orig.tcount()
        qubits = c_orig.qubits

        print(
            f"[{idx}/{len(TARGET_CIRCUITS)}] {name} (q={qubits}, orig_t={orig_t})",
            flush=True,
        )

        qz_t, v2_best = v2_baselines.get(name, (None, None))
        if qz_t is None:
            c_qz = run_quizx_extract(c_orig, timeout_s=15.0)
            qz_t = c_qz.tcount() if c_qz is not None else None
        if v2_best is None:
            v2_best = qz_t

        c_best, trajectory, runtime_s = optimize_fixpoint(
            c_orig, max_rounds=args.max_rounds, circuit_timeout_s=args.circuit_timeout
        )
        v3_best = c_best.tcount()
        delta_vs_v2 = (v3_best - v2_best) if v2_best is not None else None
        verify_status = verify_circuit(c_orig, c_best)

        rows.append(
            RowV3(
                circuit=name,
                qubits=qubits,
                orig_t=orig_t,
                qz_t=qz_t,
                v2_best=v2_best,
                v3_best=v3_best,
                trajectory=" -> ".join(str(t) for t in trajectory),
                delta_vs_v2=delta_vs_v2,
                verify=verify_status,
                runtime_s=runtime_s,
            )
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "circuit",
        "qubits",
        "orig_t",
        "qz_t",
        "v2_best",
        "v3_best",
        "trajectory",
        "delta_vs_v2",
        "verify",
        "runtime_s",
    ]
    with args.output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            d = r.__dict__.copy()
            d["qz_t"] = "" if r.qz_t is None else str(r.qz_t)
            d["v2_best"] = "" if r.v2_best is None else str(r.v2_best)
            d["delta_vs_v2"] = "" if r.delta_vs_v2 is None else str(r.delta_vs_v2)
            d["runtime_s"] = f"{r.runtime_s:.2f}"
            writer.writerow(d)

    print_table(rows)
    print(f"Saved results ({len(rows)} rows) to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
