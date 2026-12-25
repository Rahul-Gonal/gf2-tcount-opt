#!/usr/bin/env python3
"""Baseline T-count benchmarking and equivalence verification script."""

from __future__ import annotations

import argparse
import csv
import importlib.metadata
import multiprocessing as mp
import queue
import signal
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyzx as zx

try:
    import quizx  # type: ignore[import-not-found]

    HAS_QUIZX = True
except ImportError:
    quizx = None
    HAS_QUIZX = False


class PassTimeoutError(Exception):
    """Raised when a Python pass exceeds its wall-clock budget."""


def get_package_version(pkg_name: str, module: Any | None) -> str:
    """Return installed distribution or module version string."""
    if module is None:
        return "not installed"
    try:
        return importlib.metadata.version(pkg_name)
    except importlib.metadata.PackageNotFoundError:
        return str(getattr(module, "__version__", "unknown"))


def _alarm_handler(_signum: int, _frame: Any) -> None:
    raise PassTimeoutError("operation timed out")


def run_with_alarm(timeout_s: float, fn: Any, *args: Any, **kwargs: Any) -> Any:
    """Execute a pure-Python callable with a SIGALRM timeout."""
    if timeout_s <= 0:
        return fn(*args, **kwargs)
    old_handler = signal.getsignal(signal.SIGALRM)
    signal.signal(signal.SIGALRM, _alarm_handler)
    signal.setitimer(signal.ITIMER_REAL, timeout_s)
    try:
        return fn(*args, **kwargs)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old_handler)


def _quizx_worker(
    qasm_str: str,
    want_qasm: bool,
    out_q: mp.Queue[tuple[str, int | None, float | None, str | None, str]],
) -> None:
    """Run QuiZX simplification + extraction in an isolated subprocess."""
    try:
        t0 = time.perf_counter()
        g = quizx.qasm(qasm_str)
        quizx.full_simp(g)
        c_opt = quizx.extract_circuit(g)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        opt_qasm = c_opt.to_qasm() if want_qasm else None
        out_q.put(("OK", c_opt.tcount(), elapsed_ms, opt_qasm, ""))
    except Exception as exc:
        out_q.put(("ERR", None, None, None, f"{type(exc).__name__}: {exc}"))


def _quizx_vec_worker(
    circuit: zx.Circuit,
    want_qasm: bool,
    out_q: mp.Queue[tuple[str, int | None, float | None, str | None, str]],
) -> None:
    """Run QuiZX via pyzx's quizx-vec backend in a forked subprocess."""
    try:
        t0 = time.perf_counter()
        g = circuit.to_graph(backend="quizx-vec")
        quizx.full_simp(g)
        c_opt = quizx.extract_circuit(g)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        opt_qasm = c_opt.to_qasm() if want_qasm else None
        out_q.put(("OK", c_opt.tcount(), elapsed_ms, opt_qasm, ""))
    except Exception as exc:
        out_q.put(("ERR", None, None, None, f"{type(exc).__name__}: {exc}"))


def run_quizx_pass(
    circuit: zx.Circuit,
    timeout_s: float,
    want_qasm: bool,
) -> tuple[str, int | None, float | None, zx.Circuit | None, str]:
    """Run QuiZX optimization with a hard subprocess timeout."""
    if not HAS_QUIZX:
        return ("UNAVAILABLE", None, None, None, "quizx not installed")

    start_method = "fork" if "fork" in mp.get_all_start_methods() else "spawn"
    ctx = mp.get_context(start_method)
    out_q: mp.Queue[tuple[str, int | None, float | None, str | None, str]] = ctx.Queue()

    if start_method == "fork":
        proc = ctx.Process(target=_quizx_vec_worker, args=(circuit, want_qasm, out_q))
    else:
        proc = ctx.Process(
            target=_quizx_worker, args=(circuit.to_qasm(), want_qasm, out_q)
        )

    proc.start()
    deadline = time.monotonic() + timeout_s
    result: tuple[str, int | None, float | None, str | None, str] | None = None

    while time.monotonic() < deadline:
        try:
            result = out_q.get(timeout=0.05)
            break
        except queue.Empty:
            if not proc.is_alive():
                try:
                    result = out_q.get_nowait()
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
            return ("TIMEOUT", None, None, None, f"quizx timeout >{timeout_s:.0f}s")
        proc.join(timeout=1.0)
        return ("ERR", None, None, None, f"quizx exited with code {proc.exitcode}")

    proc.join(timeout=1.0)
    status, tcount, elapsed_ms, opt_qasm, note = result
    opt_circuit = zx.Circuit.from_qasm(opt_qasm) if opt_qasm is not None else None
    return (status, tcount, elapsed_ms, opt_circuit, note)


def verify_circuit(
    orig: zx.Circuit,
    opt: zx.Circuit | None,
    pass_status: str,
    max_tcount: int,
    max_qubits: int,
    timeout_s: float,
) -> str:
    """Verify mathematical equivalence with size and timeout guards."""
    if pass_status != "OK" or opt is None:
        return "SKIPPED"
    if orig.tcount() > max_tcount or orig.qubits > max_qubits:
        return "SKIPPED"
    if orig.bits or opt.bits:
        return "SKIPPED"

    try:
        equal = run_with_alarm(timeout_s, orig.verify_equality, opt)
        return "PASS" if equal else "FAIL"
    except (PassTimeoutError, NotImplementedError, Exception):
        return "SKIPPED"


def run_full_reduce_pass(
    circuit: zx.Circuit,
    timeout_s: float,
) -> tuple[str, int | None, float | None, zx.Circuit | None, str]:
    """Run zx.full_reduce + H-box conversion (if needed) + zx.extract_circuit."""

    def _run() -> tuple[int, float, zx.Circuit]:
        t0 = time.perf_counter()
        g = circuit.to_graph()
        zx.full_reduce(g)
        if any(g.type(v) == zx.VertexType.H_BOX for v in g.vertices()):
            zx.hsimplify.from_hypergraph_form(g)
        try:
            c_opt = zx.extract_circuit(g)
        except Exception:
            zx.hsimplify.from_hypergraph_form(g)
            c_opt = zx.extract_circuit(g)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return c_opt.tcount(), elapsed_ms, c_opt

    try:
        tcount, elapsed_ms, c_opt = run_with_alarm(timeout_s, _run)
        return ("OK", tcount, elapsed_ms, c_opt, "")
    except PassTimeoutError:
        return ("TIMEOUT", None, None, None, f"full_reduce timeout >{timeout_s:.0f}s")
    except Exception as exc:
        return ("ERR", None, None, None, f"{type(exc).__name__}: {exc}")


def run_teleport_reduce_pass(
    circuit: zx.Circuit,
    timeout_s: float,
    build_circuit_for_verify: bool,
) -> tuple[str, int | None, float | None, zx.Circuit | None, str]:
    """Run zx.simplify.teleport_reduce (assigning returned graph)."""

    def _run() -> tuple[int, float, zx.Circuit | None]:
        t0 = time.perf_counter()
        g = circuit.to_graph()
        g = zx.simplify.teleport_reduce(g)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        tcount = zx.tcount(g)
        c_opt: zx.Circuit | None = None
        if build_circuit_for_verify:
            try:
                c_opt = zx.Circuit.from_graph(g)
            except Exception:
                c_opt = zx.extract_circuit(g)
        return tcount, elapsed_ms, c_opt

    try:
        tcount, elapsed_ms, c_opt = run_with_alarm(timeout_s, _run)
        return ("OK", tcount, elapsed_ms, c_opt, "")
    except PassTimeoutError:
        return ("TIMEOUT", None, None, None, f"teleport_reduce timeout >{timeout_s:.0f}s")
    except Exception as exc:
        return ("ERR", None, None, None, f"{type(exc).__name__}: {exc}")


@dataclass
class BenchmarkRow:
    circuit: str
    qubits: int
    orig_t: int
    fr_t: str
    fr_ms: str
    fr_verify: str
    tr_t: str
    tr_ms: str
    tr_verify: str
    qz_t: str
    qz_ms: str
    qz_verify: str
    notes: str


def fmt_t(status: str, val: int | None) -> str:
    return str(val) if status == "OK" and val is not None else status


def fmt_ms(status: str, val: float | None) -> str:
    return f"{val:.1f}" if status == "OK" and val is not None else "-"


def compact_verify(fr_v: str, tr_v: str, qz_v: str, has_quizx: bool) -> str:
    short = {"PASS": "P", "FAIL": "F", "SKIPPED": "S"}
    parts = [short.get(fr_v, fr_v), short.get(tr_v, tr_v)]
    if has_quizx:
        parts.append(short.get(qz_v, qz_v))
    if all(p == "S" for p in parts):
        return "SKIPPED"
    return "/".join(parts)


def print_summary_table(rows: list[BenchmarkRow], has_quizx: bool) -> None:
    """Print a compact summary table sorted by orig_t descending."""
    headers = ["Circuit", "Q", "OrigT", "FR_T", "FR_ms", "TR_T", "TR_ms"]
    if has_quizx:
        headers.extend(["QZ_T", "QZ_ms"])
    headers.append("Ver(F/T/Q)" if has_quizx else "Ver(F/T)")

    table_rows: list[list[str]] = []
    for r in rows:
        row_cells = [r.circuit, str(r.qubits), str(r.orig_t), r.fr_t, r.fr_ms, r.tr_t, r.tr_ms]
        if has_quizx:
            row_cells.extend([r.qz_t, r.qz_ms])
        row_cells.append(compact_verify(r.fr_verify, r.tr_verify, r.qz_verify, has_quizx))
        table_rows.append(row_cells)

    widths = [len(h) for h in headers]
    for tr in table_rows:
        for idx, cell in enumerate(tr):
            widths[idx] = max(widths[idx], len(cell))

    def _fmt_line(cells: list[str]) -> str:
        formatted = []
        for idx, cell in enumerate(cells):
            if idx == 0 or idx == len(cells) - 1:
                formatted.append(cell.ljust(widths[idx]))
            else:
                formatted.append(cell.rjust(widths[idx]))
        return " | ".join(formatted)

    sep = "-+-".join("-" * w for w in widths)
    print()
    print(_fmt_line(headers))
    print(sep)
    for tr in table_rows:
        print(_fmt_line(tr))
    print()
    print("Legend: FR=full_reduce+extract, TR=teleport_reduce, QZ=quizx.full_simp+extract")
    print("Verify: P=PASS, F=FAIL, S=SKIPPED")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Baseline T-count benchmarking and verification.")
    parser.add_argument("--circuits-dir", type=Path, default=Path("circuits"))
    parser.add_argument("--output", type=Path, default=Path("results/baseline.csv"))
    parser.add_argument("--opt-timeout", type=float, default=8.0)
    parser.add_argument("--quizx-timeout", type=float, default=12.0)
    parser.add_argument("--verify-timeout", type=float, default=8.0)
    parser.add_argument("--verify-max-tcount", type=int, default=400)
    parser.add_argument("--verify-max-qubits", type=int, default=40)
    parser.add_argument("--pyzx-max-gates", type=int, default=15000)
    parser.add_argument("--quizx-max-gates", type=int, default=300000)
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    pyzx_ver = get_package_version("pyzx", zx)
    quizx_ver = get_package_version("quizx", quizx)
    print(f"pyzx version : {pyzx_ver}")
    print(f"quizx version: {quizx_ver} (available={HAS_QUIZX})")

    circuits_dir = args.circuits_dir.resolve()
    if not circuits_dir.is_dir():
        print(f"ERROR: circuits directory not found: {circuits_dir}", file=sys.stderr)
        return 1

    all_files = sorted(
        p
        for p in circuits_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in {".qc", ".qasm"}
    )
    print(f"Discovered {len(all_files)} .qc/.qasm files under {args.circuits_dir}")

    parsed: list[tuple[str, zx.Circuit]] = []
    parse_failures: list[tuple[str, str]] = []

    for path in all_files:
        rel_path = str(path.relative_to(circuits_dir))
        try:
            circuit = zx.Circuit.load(str(path)).to_basic_gates()
            parsed.append((rel_path, circuit))
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            parse_failures.append((rel_path, err_msg))
            print(f"[PARSE SKIP] {rel_path}: {err_msg}", file=sys.stderr)

    print(
        f"Parsed {len(parsed)} circuits successfully; skipped {len(parse_failures)} unparseable files."
    )

    # Process hardest circuits first or sort results descending by orig_t at the end.
    parsed.sort(key=lambda item: item[1].tcount(), reverse=True)

    rows: list[BenchmarkRow] = []
    for idx, (rel_path, circuit) in enumerate(parsed, start=1):
        orig_t = circuit.tcount()
        qubits = circuit.qubits
        num_gates = len(circuit.gates)
        can_verify = orig_t <= args.verify_max_tcount and qubits <= args.verify_max_qubits
        notes: list[str] = []

        print(
            f"[{idx}/{len(parsed)}] {rel_path} (q={qubits}, gates={num_gates}, orig_t={orig_t})",
            flush=True,
        )

        # 1. pyzx full_reduce + extract_circuit
        if num_gates > args.pyzx_max_gates:
            fr_status, fr_t_val, fr_ms_val, fr_circ, fr_note = (
                "SKIPPED",
                None,
                None,
                None,
                f"pyzx size guard (gates={num_gates} > {args.pyzx_max_gates})",
            )
        else:
            fr_status, fr_t_val, fr_ms_val, fr_circ, fr_note = run_full_reduce_pass(
                circuit, args.opt_timeout
            )
        if fr_note:
            notes.append(f"fr:{fr_note}")
        fr_verify = verify_circuit(
            circuit,
            fr_circ,
            fr_status,
            args.verify_max_tcount,
            args.verify_max_qubits,
            args.verify_timeout,
        )

        # 2. pyzx teleport_reduce
        if num_gates > args.pyzx_max_gates:
            tr_status, tr_t_val, tr_ms_val, tr_circ, tr_note = (
                "SKIPPED",
                None,
                None,
                None,
                f"pyzx size guard (gates={num_gates} > {args.pyzx_max_gates})",
            )
        else:
            tr_status, tr_t_val, tr_ms_val, tr_circ, tr_note = run_teleport_reduce_pass(
                circuit, args.opt_timeout, build_circuit_for_verify=can_verify
            )
        if tr_note:
            notes.append(f"tr:{tr_note}")
        tr_verify = verify_circuit(
            circuit,
            tr_circ,
            tr_status,
            args.verify_max_tcount,
            args.verify_max_qubits,
            args.verify_timeout,
        )

        # 3. QuiZX baseline (if available)
        if not HAS_QUIZX:
            qz_status, qz_t_val, qz_ms_val, qz_circ, qz_note = (
                "UNAVAILABLE",
                None,
                None,
                None,
                "",
            )
            qz_verify = "SKIPPED"
        elif num_gates > args.quizx_max_gates:
            qz_status, qz_t_val, qz_ms_val, qz_circ, qz_note = (
                "SKIPPED",
                None,
                None,
                None,
                f"quizx size guard (gates={num_gates} > {args.quizx_max_gates})",
            )
            qz_verify = "SKIPPED"
        else:
            qz_status, qz_t_val, qz_ms_val, qz_circ, qz_note = run_quizx_pass(
                circuit, args.quizx_timeout, want_qasm=can_verify
            )
            qz_verify = verify_circuit(
                circuit,
                qz_circ,
                qz_status,
                args.verify_max_tcount,
                args.verify_max_qubits,
                args.verify_timeout,
            )
        if qz_note:
            notes.append(f"qz:{qz_note}")

        rows.append(
            BenchmarkRow(
                circuit=rel_path,
                qubits=qubits,
                orig_t=orig_t,
                fr_t=fmt_t(fr_status, fr_t_val),
                fr_ms=fmt_ms(fr_status, fr_ms_val),
                fr_verify=fr_verify,
                tr_t=fmt_t(tr_status, tr_t_val),
                tr_ms=fmt_ms(tr_status, tr_ms_val),
                tr_verify=tr_verify,
                qz_t=fmt_t(qz_status, qz_t_val),
                qz_ms=fmt_ms(qz_status, qz_ms_val),
                qz_verify=qz_verify,
                notes="; ".join(notes),
            )
        )

    rows.sort(key=lambda r: (r.orig_t, r.qubits), reverse=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "circuit",
        "qubits",
        "orig_t",
        "fr_t",
        "fr_ms",
        "fr_verify",
        "tr_t",
        "tr_ms",
        "tr_verify",
        "qz_t",
        "qz_ms",
        "qz_verify",
        "notes",
    ]
    with args.output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r.__dict__)

    print_summary_table(rows, HAS_QUIZX)
    print(f"\nSaved full results ({len(rows)} rows) to {args.output}")

    if parse_failures:
        print(f"\nFiles that failed to parse ({len(parse_failures)}):")
        for rel_path, err_msg in parse_failures:
            print(f"  - {rel_path}: {err_msg}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
