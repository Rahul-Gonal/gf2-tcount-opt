#!/usr/bin/env python3
"""Hybrid ZX + TODD T-count benchmarking and verification (benchmark_v2)."""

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
from typing import Any, Callable

import pyzx as zx
import quizx  # type: ignore[import-not-found]


class VerifyTimeoutError(Exception):
    """Raised when verification exceeds its timeout."""


def _alarm_handler(_signum: int, _frame: Any) -> None:
    raise VerifyTimeoutError("verification timed out")


def run_with_alarm(timeout_s: float, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Run a pure-Python function under a SIGALRM timeout."""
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


def _quizx_pass(circuit: zx.Circuit) -> tuple[int, str, str]:
    g = circuit.to_graph(backend="quizx-vec")
    quizx.full_simp(g)
    c_opt = quizx.extract_circuit(g)
    return c_opt.tcount(), c_opt.to_qasm(), ""


def _pb_pass(circuit: zx.Circuit) -> tuple[int, str, str]:
    c_opt = zx.optimize.phase_block_optimize(circuit.copy())
    return c_opt.tcount(), c_opt.to_qasm(), ""


def _fo_pass(circuit: zx.Circuit) -> tuple[int, str, str]:
    c_opt = zx.optimize.full_optimize(circuit.copy())
    return c_opt.tcount(), c_opt.to_qasm(), ""


def _hyb1_pass(c_qz: zx.Circuit) -> tuple[int, str, str]:
    c_mid = zx.optimize.full_optimize(c_qz.to_basic_gates())
    g = c_mid.to_basic_gates().to_graph(backend="quizx-vec")
    quizx.full_simp(g)
    c_opt = quizx.extract_circuit(g)
    return c_opt.tcount(), c_opt.to_qasm(), ""


def _hyb2_pass(c_hyb1: zx.Circuit) -> tuple[int, str, str]:
    c_pb2 = zx.optimize.phase_block_optimize(c_hyb1.to_basic_gates())
    pb2_basic = c_pb2.to_basic_gates()
    pb2_t = pb2_basic.tcount()

    candidates: list[tuple[str, zx.Circuit]] = []
    notes: list[str] = []

    c_ext: zx.Circuit | None = None
    try:
        g = pb2_basic.to_graph(backend="quizx-vec")
        quizx.full_simp(g)
        c_ext = quizx.extract_circuit(g)
        candidates.append(("extract", c_ext))
    except Exception as exc:
        notes.append(f"extract failed ({type(exc).__name__})")

    if c_ext is None or c_ext.tcount() > pb2_t:
        try:
            g_tr = pb2_basic.to_graph()
            g_tr = zx.simplify.teleport_reduce(g_tr)
            try:
                c_tr = zx.Circuit.from_graph(g_tr)
            except Exception:
                c_tr = zx.extract_circuit(g_tr)
            candidates.append(("teleport_reduce", c_tr))
            notes.append(f"tried teleport_reduce->{c_tr.tcount()}")
        except Exception as exc:
            notes.append(f"teleport_reduce failed ({type(exc).__name__})")

    if not candidates:
        raise RuntimeError("; ".join(notes) or "HYB2 produced no valid circuit")

    winner_name, c_best = min(candidates, key=lambda item: item[1].tcount())
    if winner_name == "teleport_reduce":
        notes.append("used teleport_reduce")
    return c_best.tcount(), c_best.to_qasm(), "; ".join(notes)


def _worker_wrapper(
    fn: Callable[[zx.Circuit], tuple[int, str, str]],
    circuit: zx.Circuit,
    out_q: mp.Queue[tuple[str, int | None, float | None, str | None, str]],
) -> None:
    try:
        t0 = time.perf_counter()
        tcount, qasm_str, note = fn(circuit)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        out_q.put(("OK", tcount, elapsed_ms, qasm_str, note))
    except Exception as exc:
        out_q.put(("ERR", None, None, None, f"{type(exc).__name__}: {exc}"))


def run_pass_subprocess(
    fn: Callable[[zx.Circuit], tuple[int, str, str]],
    circuit: zx.Circuit,
    timeout_s: float,
    pass_label: str,
) -> tuple[str, int | None, float | None, zx.Circuit | None, str]:
    """Execute an optimization pass in a forked subprocess with a hard timeout."""
    ctx = mp.get_context("fork")
    out_q: mp.Queue[tuple[str, int | None, float | None, str | None, str]] = ctx.Queue()
    proc = ctx.Process(target=_worker_wrapper, args=(fn, circuit, out_q))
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
            return ("TIMEOUT", None, None, None, f"{pass_label} timeout >{timeout_s:.0f}s")
        proc.join(timeout=1.0)
        return ("ERR", None, None, None, f"{pass_label} exited with code {proc.exitcode}")

    proc.join(timeout=2.0)
    status, tcount, elapsed_ms, qasm_str, note = result
    opt_circuit = zx.Circuit.from_qasm(qasm_str) if qasm_str is not None else None
    return (status, tcount, elapsed_ms, opt_circuit, note)


def verify_best_circuit(
    c_orig: zx.Circuit,
    c_best: zx.Circuit | None,
    timeout_s: float,
) -> tuple[str, str]:
    """Verify c_orig vs c_best using compare_tensors (<=10q) or verify_equality (>10q)."""
    if c_best is None:
        return "SKIPPED", "no completed pass"
    if c_orig.bits or c_best.bits:
        return "SKIPPED", "hybrid classical bits"

    if c_orig.qubits <= 10:
        try:
            ok = run_with_alarm(timeout_s, zx.compare_tensors, c_orig, c_best)
            return ("PASS" if ok else "FAIL"), "compare_tensors"
        except VerifyTimeoutError:
            return "TIMEOUT", f"compare_tensors timeout >{timeout_s:.0f}s"
        except Exception as exc:
            return "SKIPPED", f"compare_tensors err: {type(exc).__name__}"

    try:
        ok = run_with_alarm(timeout_s, c_orig.verify_equality, c_best)
        return ("PASS" if ok else "FAIL"), "verify_equality"
    except VerifyTimeoutError:
        return "TIMEOUT", f"verify_equality timeout >{timeout_s:.0f}s"
    except NotImplementedError:
        return "SKIPPED", "verify_equality NotImplemented"
    except Exception as exc:
        return "SKIPPED", f"verify_equality err: {type(exc).__name__}"


@dataclass
class RowV2:
    circuit: str
    qubits: int
    gates: int
    orig_t: int
    qz_t: str
    qz_ms: str
    pb_t: str
    pb_ms: str
    fo_t: str
    fo_ms: str
    hyb1_t: str
    hyb1_ms: str
    hyb2_t: str
    hyb2_ms: str
    best_t: str
    best_method: str
    gain_vs_qz: int | None
    verify: str
    notes: str


def fmt_val(status: str, val: int | None) -> str:
    return str(val) if status == "OK" and val is not None else status


def fmt_ms(status: str, val: float | None) -> str:
    return f"{val:.1f}" if status == "OK" and val is not None else "-"


def print_summary_table(rows: list[RowV2]) -> None:
    headers = [
        "Circuit",
        "Q",
        "OrigT",
        "QZ_T",
        "QZ_ms",
        "PB_T",
        "FO_T",
        "HYB1_T",
        "HYB2_T",
        "Best_T",
        "Winner",
        "Gain",
        "Verify",
    ]
    body: list[list[str]] = []
    for r in rows:
        gain_str = f"{r.gain_vs_qz:+d}" if r.gain_vs_qz is not None else "-"
        body.append(
            [
                r.circuit,
                str(r.qubits),
                str(r.orig_t),
                r.qz_t,
                r.qz_ms,
                r.pb_t,
                r.fo_t,
                r.hyb1_t,
                r.hyb2_t,
                r.best_t,
                r.best_method,
                gain_str,
                r.verify,
            ]
        )

    widths = [len(h) for h in headers]
    for row_cells in body:
        for i, cell in enumerate(row_cells):
            widths[i] = max(widths[i], len(cell))

    def _fmt(cells: list[str]) -> str:
        out = []
        for i, cell in enumerate(cells):
            if i in (0, 10, 12):
                out.append(cell.ljust(widths[i]))
            else:
                out.append(cell.rjust(widths[i]))
        return " | ".join(out)

    sep = "-+-".join("-" * w for w in widths)
    print()
    print(_fmt(headers))
    print(sep)
    for row_cells in body:
        print(_fmt(row_cells))
    print()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Hybrid ZX + TODD benchmark_v2.")
    parser.add_argument("--circuits-dir", type=Path, default=Path("circuits/qasm"))
    parser.add_argument("--output", type=Path, default=Path("results/benchmark_v2.csv"))
    parser.add_argument("--timeout", type=float, default=15.0)
    parser.add_argument("--max-qubits", type=int, default=40)
    parser.add_argument("--max-gates", type=int, default=100000)
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    print(f"pyzx version : {importlib.metadata.version('pyzx')}")
    print(f"quizx version: {importlib.metadata.version('quizx')}")

    qasm_files = sorted(args.circuits_dir.glob("*.qasm"))
    print(f"Found {len(qasm_files)} .qasm files in {args.circuits_dir}")

    circuits: list[tuple[str, zx.Circuit]] = []
    skipped_large: list[tuple[str, int, int, int]] = []
    parse_errors: list[tuple[str, str]] = []

    for path in qasm_files:
        try:
            c = zx.Circuit.load(str(path)).to_basic_gates()
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            parse_errors.append((path.name, err_msg))
            print(f"[PARSE ERR] {path.name}: {err_msg}", file=sys.stderr)
            continue

        if c.qubits > args.max_qubits or len(c.gates) > args.max_gates:
            skipped_large.append((path.name, c.qubits, len(c.gates), c.tcount()))
            continue
        circuits.append((path.name, c))

    print(
        f"Benchmarking {len(circuits)} circuits; skipped {len(skipped_large)} "
        f"(qubits > {args.max_qubits} or gates > {args.max_gates})."
    )
    for name, q, g, t in skipped_large:
        print(f"  [SKIP SIZE] {name}: q={q}, gates={g}, orig_t={t}")

    rows: list[RowV2] = []
    pass_errors: list[tuple[str, str, str]] = []

    for idx, (name, c_orig) in enumerate(circuits, start=1):
        orig_t = c_orig.tcount()
        qubits = c_orig.qubits
        num_gates = len(c_orig.gates)
        notes: list[str] = []

        print(
            f"[{idx}/{len(circuits)}] {name} (q={qubits}, gates={num_gates}, orig_t={orig_t})",
            flush=True,
        )

        # 2. QZ_T
        qz_st, qz_t, qz_ms, c_qz, qz_note = run_pass_subprocess(
            _quizx_pass, c_orig, args.timeout, "QZ"
        )
        if qz_note:
            notes.append(f"QZ:{qz_note}")
        if qz_st == "ERR":
            pass_errors.append((name, "QZ", qz_note))

        # 3. PB_T
        pb_st, pb_t, pb_ms, c_pb, pb_note = run_pass_subprocess(
            _pb_pass, c_orig, args.timeout, "PB"
        )
        if pb_note:
            notes.append(f"PB:{pb_note}")
        if pb_st == "ERR":
            pass_errors.append((name, "PB", pb_note))

        # 4. FO_T
        fo_st, fo_t, fo_ms, c_fo, fo_note = run_pass_subprocess(
            _fo_pass, c_orig, args.timeout, "FO"
        )
        if fo_note:
            notes.append(f"FO:{fo_note}")
        if fo_st == "ERR":
            pass_errors.append((name, "FO", fo_note))

        # 5. HYB1_T
        if qz_st != "OK" or c_qz is None or qz_ms is None:
            h1_st, h1_t, h1_ms, c_h1, h1_note = (
                "SKIPPED",
                None,
                None,
                None,
                "QZ did not complete",
            )
        else:
            h1_st, h1_t, h1_step_ms, c_h1, h1_note = run_pass_subprocess(
                _hyb1_pass, c_qz, args.timeout, "HYB1"
            )
            h1_ms = (qz_ms + h1_step_ms) if h1_step_ms is not None else None
            if h1_st == "ERR":
                pass_errors.append((name, "HYB1", h1_note))
        if h1_note:
            notes.append(f"HYB1:{h1_note}")

        # 6. HYB2_T
        if h1_st != "OK" or c_h1 is None or h1_ms is None:
            h2_st, h2_t, h2_ms, c_h2, h2_note = (
                "SKIPPED",
                None,
                None,
                None,
                "HYB1 did not complete",
            )
        else:
            h2_st, h2_t, h2_step_ms, c_h2, h2_note = run_pass_subprocess(
                _hyb2_pass, c_h1, args.timeout, "HYB2"
            )
            h2_ms = (h1_ms + h2_step_ms) if h2_step_ms is not None else None
            if h2_st == "ERR":
                pass_errors.append((name, "HYB2", h2_note))
        if h2_note:
            notes.append(f"HYB2:{h2_note}")

        # 7. Best_T & Winner
        candidates: list[tuple[str, int, zx.Circuit]] = []
        for label, st, t_val, circ in [
            ("QZ", qz_st, qz_t, c_qz),
            ("PB", pb_st, pb_t, c_pb),
            ("FO", fo_st, fo_t, c_fo),
            ("HYB1", h1_st, h1_t, c_h1),
            ("HYB2", h2_st, h2_t, c_h2),
        ]:
            if st == "OK" and t_val is not None and circ is not None:
                candidates.append((label, t_val, circ))

        if candidates:
            best_method, best_t_val, c_best = min(candidates, key=lambda x: x[1])
            best_t_str = str(best_t_val)
            gain_vs_qz = (qz_t - best_t_val) if (qz_st == "OK" and qz_t is not None) else None
        else:
            best_method = "NONE"
            best_t_str = "NONE"
            c_best = None
            gain_vs_qz = None

        verify_status, verify_note = verify_best_circuit(c_orig, c_best, args.timeout)
        notes.append(f"verify:{verify_note}")

        rows.append(
            RowV2(
                circuit=name,
                qubits=qubits,
                gates=num_gates,
                orig_t=orig_t,
                qz_t=fmt_val(qz_st, qz_t),
                qz_ms=fmt_ms(qz_st, qz_ms),
                pb_t=fmt_val(pb_st, pb_t),
                pb_ms=fmt_ms(pb_st, pb_ms),
                fo_t=fmt_val(fo_st, fo_t),
                fo_ms=fmt_ms(fo_st, fo_ms),
                hyb1_t=fmt_val(h1_st, h1_t),
                hyb1_ms=fmt_ms(h1_st, h1_ms),
                hyb2_t=fmt_val(h2_st, h2_t),
                hyb2_ms=fmt_ms(h2_st, h2_ms),
                best_t=best_t_str,
                best_method=best_method,
                gain_vs_qz=gain_vs_qz,
                verify=verify_status,
                notes="; ".join(notes),
            )
        )

    rows.sort(
        key=lambda r: (
            r.gain_vs_qz if r.gain_vs_qz is not None else -10**9,
            r.orig_t,
        ),
        reverse=True,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "circuit",
        "qubits",
        "gates",
        "orig_t",
        "qz_t",
        "qz_ms",
        "pb_t",
        "pb_ms",
        "fo_t",
        "fo_ms",
        "hyb1_t",
        "hyb1_ms",
        "hyb2_t",
        "hyb2_ms",
        "best_t",
        "best_method",
        "gain_vs_qz",
        "verify",
        "notes",
    ]
    with args.output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            d = r.__dict__.copy()
            d["gain_vs_qz"] = "" if r.gain_vs_qz is None else str(r.gain_vs_qz)
            writer.writerow(d)

    print_summary_table(rows)
    print(f"Saved full results ({len(rows)} rows) to {args.output}")

    hyb_wins = [
        r
        for r in rows
        if r.qz_t.isdigit()
        and (
            (r.hyb1_t.isdigit() and int(r.hyb1_t) < int(r.qz_t))
            or (r.hyb2_t.isdigit() and int(r.hyb2_t) < int(r.qz_t))
        )
    ]
    print(f"\nCircuits where HYB1/HYB2 beat QZ_T ({len(hyb_wins)}):")
    for r in hyb_wins:
        print(
            f"  - {r.circuit}: OrigT={r.orig_t}, QZ_T={r.qz_t}, "
            f"HYB1_T={r.hyb1_t}, HYB2_T={r.hyb2_t}, Best_T={r.best_t} "
            f"(gain={r.gain_vs_qz:+d}, verify={r.verify})"
        )

    if parse_errors or pass_errors:
        print("\nErrors:")
        for cname, msg in parse_errors:
            print(f"  - [PARSE] {cname}: {msg}")
        for cname, pass_name, msg in pass_errors:
            print(f"  - [{pass_name}] {cname}: {msg}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
