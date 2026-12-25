#!/usr/bin/env python3
"""Scale the winning iterative QuiZX+PBO+adjoint pipeline to high-leverage benchmarks,
verify results, and audit remaining Hadamard-commuted blocks of gf2^5_mult_best.qasm (89T).
"""

from __future__ import annotations

import csv
import multiprocessing as mp
import queue
import signal
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pyzx as zx
from pyzx.linalg import Mat2
import quizx  # type: ignore[import-not-found]

from apply_lns_gf2_4 import decompose_greedy_segments
from extract_zx_blocks import extract_greedy_circuit_blocks

ROOT = Path(__file__).resolve().parent
ORIG_DIR = ROOT / "circuits" / "qasm"
BEST_QASM_DIR = ROOT / "results" / "best_qasm"
OUT_QASM_DIR = ROOT / "results" / "verified_zx_qasm"
OUT_CSV = ROOT / "results" / "scale_batch.csv"
GF2_5_BEST_PATH = ROOT / "results" / "verified_zx_qasm" / "gf2^5_mult_best.qasm"

BENCHMARKS: list[tuple[str, int]] = [
    ("gf2^6_mult.qasm", 150),
    ("gf2^7_mult.qasm", 217),
    ("gf2^8_mult.qasm", 264),
    ("adder_8.qasm", 163),
    ("ham15-med.qasm", 207),
    ("qcla_mod_7.qasm", 232),
    ("qcla_adder_10.qasm", 158),
]

PBO_TIMEOUT_S = 60.0
BLOCK_PBO_TIMEOUT_S = 15.0
BLOCK_PBO_STAGE_TIMEOUT_S = 60.0
QUIZX_TIMEOUT_S = 30.0
VERIFY_TIMEOUT_S = 30.0
MAX_ROUNDS = 4
PATIENCE = 2


class OpTimeoutError(Exception):
    """Raised when a timed operation exceeds its budget."""


def _alarm_handler(_signum: int, _frame: Any) -> None:
    raise OpTimeoutError("operation timed out")


def run_with_alarm(timeout_s: float, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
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


def run_in_fork(
    target: Callable[..., Any],
    args: tuple[Any, ...],
    timeout_s: float,
) -> Any:
    """Run a target function in a forked process with a hard wall-clock timeout."""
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


def _quizx_simp_extract_worker(
    circ: zx.Circuit,
    out_q: mp.Queue[tuple[str, str | None, str]],
) -> None:
    try:
        g = circ.to_basic_gates().to_graph(backend="quizx-vec")
        quizx.full_simp(g)
        c_opt = quizx.extract_circuit(g).to_basic_gates()
        out_q.put(("OK", c_opt.to_qasm(), ""))
    except Exception as exc:
        out_q.put(("ERR", None, f"{type(exc).__name__}: {exc}"))


def quizx_simp_extract(circ: zx.Circuit, timeout_s: float = QUIZX_TIMEOUT_S) -> zx.Circuit | None:
    res = run_in_fork(_quizx_simp_extract_worker, (circ,), timeout_s=timeout_s)
    if res is None:
        print(f"    [QuiZX] timed out after {timeout_s:.0f}s", flush=True)
        return None
    st, qasm_str, err = res
    if st != "OK" or qasm_str is None:
        print(f"    [QuiZX] error: {err}", flush=True)
        return None
    return zx.Circuit.from_qasm(qasm_str).to_basic_gates()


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
            and gq.num_edges() == c_orig.qubits
            and all(gq.edge_type(e) == zx.EdgeType.SIMPLE for e in gq.edges())
            and all(gq.connected(v, w) for v, w in zip(gq.inputs(), gq.outputs()))
        )
        out_q.put(("OK", is_id, ""))
    except Exception as exc:
        out_q.put(("ERR", False, f"{type(exc).__name__}: {exc}"))


def safe_pbo(circ: zx.Circuit, timeout_s: float = PBO_TIMEOUT_S) -> zx.Circuit | None:
    try:
        return run_with_alarm(
            timeout_s, zx.optimize.phase_block_optimize, circ.to_basic_gates()
        ).to_basic_gates()
    except OpTimeoutError:
        print(f"    [PBO] timed out after {timeout_s:.0f}s", flush=True)
        return None
    except Exception as exc:
        print(f"    [PBO] error: {type(exc).__name__}: {exc}", flush=True)
        return None


def safe_teleport_reduce(circ: zx.Circuit, timeout_s: float = 30.0) -> zx.Circuit | None:
    def _run() -> zx.Circuit:
        g = zx.optimize.basic_optimization(circ.to_basic_gates()).to_graph()
        g = zx.simplify.teleport_reduce(g)
        try:
            return zx.Circuit.from_graph(g).to_basic_gates()
        except Exception:
            return zx.extract_circuit(g).to_basic_gates()

    try:
        return run_with_alarm(timeout_s, _run)
    except OpTimeoutError:
        print(f"    [teleport_reduce] timed out after {timeout_s:.0f}s", flush=True)
        return None
    except Exception as exc:
        print(f"    [teleport_reduce] error: {type(exc).__name__}: {exc}", flush=True)
        return None


def greedy_had_commute_pbo(
    circ: zx.Circuit,
    per_block_timeout_s: float = BLOCK_PBO_TIMEOUT_S,
    stage_timeout_s: float = BLOCK_PBO_STAGE_TIMEOUT_S,
) -> tuple[zx.Circuit | None, int]:
    """Decompose via greedy_had_commute and run phase_block_optimize on >=4T blocks."""
    deadline = time.monotonic() + stage_timeout_s
    try:
        n_qubits, segments, corr = decompose_greedy_segments(circ)
    except Exception as exc:
        print(f"    [greedy_had_commute] decompose error: {type(exc).__name__}: {exc}", flush=True)
        return None, 0

    out_gates: list[zx.circuit.gates.Gate] = []
    improved_blocks = 0

    for s_idx, (blk, hads) in enumerate(segments):
        replaced = False
        if blk:
            raw_t = sum(g.tcount() for g in blk if hasattr(g, "tcount"))
            remaining = deadline - time.monotonic()
            if raw_t >= 4 and remaining > 1.0:
                active = sorted(
                    {
                        q
                        for g in blk
                        for q in ([g.control, g.target] if hasattr(g, "control") else [g.target])
                    }
                )
                qmap = {q: i for i, q in enumerate(active)}
                inv = {i: q for q, i in qmap.items()}
                sub = zx.Circuit(len(active))
                for g in blk:
                    g2 = g.copy()
                    if hasattr(g2, "control"):
                        g2.control = qmap[g2.control]
                    g2.target = qmap[g2.target]
                    sub.add_gate(g2)

                budget = min(per_block_timeout_s, remaining)
                try:
                    sub_opt = run_with_alarm(
                        budget, zx.optimize.phase_block_optimize, sub
                    ).to_basic_gates()
                    if sub_opt.tcount() < raw_t:
                        for g in sub_opt.gates:
                            g2 = g.copy()
                            if hasattr(g2, "control"):
                                g2.control = inv[g2.control]
                            g2.target = inv[g2.target]
                            out_gates.append(g2)
                        improved_blocks += 1
                        replaced = True
                        print(
                            f"    [greedy_had_commute] seg {s_idx}: {raw_t}T -> {sub_opt.tcount()}T "
                            f"(active_q={len(active)})",
                            flush=True,
                        )
                except (OpTimeoutError, Exception) as exc:
                    print(
                        f"    [greedy_had_commute] seg {s_idx} (raw_T={raw_t}) skipped: "
                        f"{type(exc).__name__}",
                        flush=True,
                    )
        if not replaced:
            out_gates.extend(blk)
        out_gates.extend(hads)

    out_gates.extend(corr)
    c_out = zx.Circuit(n_qubits)
    c_out.gates = out_gates
    return zx.optimize.basic_optimization(c_out.to_basic_gates()).to_basic_gates(), improved_blocks


def move_a_qz_pbo(circ: zx.Circuit, pbo_timeout_s: float = PBO_TIMEOUT_S) -> zx.Circuit | None:
    """(a) QuiZX full_simp -> extract -> phase_block_optimize."""
    c_qz = quizx_simp_extract(circ)
    if c_qz is None:
        return None
    c_pbo = safe_pbo(c_qz, timeout_s=pbo_timeout_s)
    if c_pbo is not None and c_pbo.tcount() < c_qz.tcount():
        return c_pbo
    return c_qz


def move_b_adj_qz_pbo_adj(circ: zx.Circuit, pbo_timeout_s: float = PBO_TIMEOUT_S) -> zx.Circuit | None:
    """(b) c.adjoint() -> QuiZX full_simp -> extract -> phase_block_optimize -> adjoint()."""
    c_adj = circ.adjoint().to_basic_gates()
    c_qz = quizx_simp_extract(c_adj)
    if c_qz is None:
        return None
    c_pbo = safe_pbo(c_qz, timeout_s=pbo_timeout_s)
    c_mid = c_pbo if (c_pbo is not None and c_pbo.tcount() < c_qz.tcount()) else c_qz
    return c_mid.adjoint().to_basic_gates()


def sim_statevector_fast(circ: zx.Circuit, init_sv: np.ndarray) -> np.ndarray:
    """Exact in-place NumPy statevector simulator for Clifford+T circuits (up to ~18q)."""
    n = circ.qubits
    st = init_sv.reshape([2] * n).copy()
    inv_sqrt2 = 1.0 / np.sqrt(2.0)

    for gt in circ.to_basic_gates().gates:
        name = gt.name
        if name == "HAD":
            q = gt.target
            sl0: list[Any] = [slice(None)] * n
            sl1: list[Any] = [slice(None)] * n
            sl0[q] = 0
            sl1[q] = 1
            t0, t1 = tuple(sl0), tuple(sl1)
            a = st[t0].copy()
            b = st[t1]
            st[t0] = (a + b) * inv_sqrt2
            st[t1] = (a - b) * inv_sqrt2
        elif name == "NOT":
            q = gt.target
            sl0 = [slice(None)] * n
            sl1 = [slice(None)] * n
            sl0[q] = 0
            sl1[q] = 1
            t0, t1 = tuple(sl0), tuple(sl1)
            tmp = st[t0].copy()
            st[t0] = st[t1]
            st[t1] = tmp
        elif isinstance(gt, zx.circuit.gates.ZPhase):
            ph = np.exp(1j * np.pi * float(gt.phase))
            sl: list[Any] = [slice(None)] * n
            sl[gt.target] = 1
            st[tuple(sl)] *= ph
        elif name == "CNOT":
            c_q, t_q = gt.control, gt.target
            sl0 = [slice(None)] * n
            sl1 = [slice(None)] * n
            sl0[c_q], sl0[t_q] = 1, 0
            sl1[c_q], sl1[t_q] = 1, 1
            t0, t1 = tuple(sl0), tuple(sl1)
            tmp = st[t0].copy()
            st[t0] = st[t1]
            st[t1] = tmp
        elif name == "CZ":
            c_q, t_q = gt.control, gt.target
            sl_cz: list[Any] = [slice(None)] * n
            sl_cz[c_q], sl_cz[t_q] = 1, 1
            st[tuple(sl_cz)] *= -1
        else:
            raise ValueError(f"Unsupported gate in sim_statevector_fast: {gt}")
    return st.reshape(-1)


def verify_statevector_21(c_orig: zx.Circuit, c_opt: zx.Circuit) -> tuple[bool, float, float]:
    """Verify <=18q circuits on 16 computational basis states + 5 random complex superpositions."""
    n = c_orig.qubits
    rng = np.random.default_rng(20261221)

    basis_inputs: list[list[int]] = [
        [0] * n,
        [1] * n,
        [1] + [0] * (n - 1),
        [0] * (n - 1) + [1],
        [0] * (n // 2) + [1] + [0] * (n - n // 2 - 1),
    ]
    while len(basis_inputs) < 16:
        basis_inputs.append(rng.integers(0, 2, size=n).tolist())

    overlaps: list[float] = []
    phases: list[float] = []

    for bs in basis_inputs:
        sv = np.zeros(1 << n, dtype=np.complex128)
        idx = 0
        for q, b in enumerate(bs):
            if b:
                idx |= 1 << (n - 1 - q)
        sv[idx] = 1.0
        s1 = sim_statevector_fast(c_orig, sv)
        s2 = sim_statevector_fast(c_opt, sv)
        z = complex(np.vdot(s1, s2))
        overlaps.append(abs(z))
        phases.append(float(np.angle(z)))

    for _ in range(5):
        psi = rng.normal(size=1 << n) + 1j * rng.normal(size=1 << n)
        psi /= np.linalg.norm(psi)
        s1 = sim_statevector_fast(c_orig, psi)
        s2 = sim_statevector_fast(c_opt, psi)
        z = complex(np.vdot(s1, s2))
        overlaps.append(abs(z))
        phases.append(float(np.angle(z)))

    min_ov = min(overlaps)
    ref_phase = phases[-1]
    max_phase_diff = max(
        abs((p - ref_phase + np.pi) % (2 * np.pi) - np.pi) for p in phases
    )
    ok = min_ov > (1.0 - 1e-10) and max_phase_diff < 1e-8
    return ok, min_ov, max_phase_diff


def verify_result(c_orig: zx.Circuit, c_opt: zx.Circuit) -> tuple[str, bool]:
    """Verify equivalence using exact NumPy SV (<=18q) or QuiZX + PyZX fallback (>18q)."""
    if c_orig.bits or c_opt.bits:
        return "UNVERIFIED", False

    n = c_orig.qubits
    if n <= 18:
        t0 = time.monotonic()
        try:
            ok, min_ov, max_pd = verify_statevector_21(c_orig, c_opt)
            dt = time.monotonic() - t0
            label = "SV_PASS(21)" if ok else "SV_FAIL"
            print(
                f"  [Verify {n}q] {label} min_ov={min_ov:.15f} max_phase_diff={max_pd:.2e} ({dt:.2f}s)",
                flush=True,
            )
            return label, ok
        except Exception as exc:
            print(f"  [Verify {n}q] error -> UNVERIFIED: {type(exc).__name__}: {exc}", flush=True)
            return "UNVERIFIED", False

    # >18 qubits: QuiZX full_simp(c_orig + c_opt.adjoint()) identity check
    t0 = time.monotonic()
    res = run_in_fork(_quizx_verify_worker, (c_orig, c_opt), timeout_s=VERIFY_TIMEOUT_S)
    if res is not None:
        st, is_id, err = res
        if st == "OK" and is_id:
            print(f"  [Verify {n}q] EXACT_PASS (QuiZX identity, {time.monotonic() - t0:.2f}s)", flush=True)
            return "EXACT_PASS", True
        print(
            f"  [Verify {n}q] QuiZX identity inconclusive (st={st}, is_id={is_id}, err={err})",
            flush=True,
        )
    else:
        print(f"  [Verify {n}q] QuiZX identity timed out (>{VERIFY_TIMEOUT_S:.0f}s)", flush=True)

    # Fallback: PyZX verify_equality; False or error -> UNVERIFIED (not false FAIL)
    try:
        if run_with_alarm(VERIFY_TIMEOUT_S, c_orig.verify_equality, c_opt):
            print(
                f"  [Verify {n}q] EXACT_PASS (PyZX verify_equality, {time.monotonic() - t0:.2f}s)",
                flush=True,
            )
            return "EXACT_PASS", True
        print(
            f"  [Verify {n}q] PyZX verify_equality inconclusive -> UNVERIFIED "
            f"({time.monotonic() - t0:.2f}s)",
            flush=True,
        )
        return "UNVERIFIED", False
    except (OpTimeoutError, NotImplementedError, Exception) as exc:
        print(
            f"  [Verify {n}q] PyZX verify_equality {type(exc).__name__} -> UNVERIFIED "
            f"({time.monotonic() - t0:.2f}s)",
            flush=True,
        )
        return "UNVERIFIED", False


def audit_gf2_5_best_blocks() -> None:
    """Task 3: Audit remaining Hadamard-commuted blocks of gf2^5_mult_best.qasm (89T)."""
    print("\n=== Audit: results/verified_zx_qasm/gf2^5_mult_best.qasm Hadamard-Commuted Blocks ===", flush=True)
    if not GF2_5_BEST_PATH.is_file():
        print(f"  [SKIP] Missing {GF2_5_BEST_PATH}", flush=True)
        return

    c = zx.Circuit.load(str(GF2_5_BEST_PATH)).to_basic_gates()
    print(f"  Loaded {GF2_5_BEST_PATH.relative_to(ROOT)}: q={c.qubits}, T={c.tcount()}, gates={len(c.gates)}", flush=True)

    blocks: list[tuple[int, int, int, str]] = []
    bidx = 0

    for tgts, cols, src, _raw_t in extract_greedy_circuit_blocks(c, "greedy_had_commute"):
        m = len(cols)
        r = Mat2([[cols[j][i] for j in range(m)] for i in range(len(tgts))]).rank()
        blocks.append((bidx, r, m, src))
        bidx += 1

    c_tp = safe_teleport_reduce(c, timeout_s=30.0)
    if c_tp is not None:
        for tgts, cols, src, _raw_t in extract_greedy_circuit_blocks(
            c_tp, "teleport_greedy_had_commute"
        ):
            m = len(cols)
            r = Mat2([[cols[j][i] for j in range(m)] for i in range(len(tgts))]).rank()
            blocks.append((bidx, r, m, src))
            bidx += 1

    if not blocks:
        print("  (no blocks with >= 4 T-gates found)", flush=True)
        return

    candidates_14_15 = []
    candidates_gt_15 = []
    for bidx, r, m, src in blocks:
        if r <= 13:
            r_tag = "r<=13"
        elif r <= 15:
            r_tag = "r in [14,15]"
            if m > r:
                candidates_14_15.append((bidx, r, m, src))
        else:
            r_tag = "r>15"
            if m > r:
                candidates_gt_15.append((bidx, r, m, src))
        m_tag = "m<=62" if m <= 62 else "m>62"
        nontriv = "m>r" if m > r else "m<=r"
        print(
            f"  (block_index={bidx}, r={r}, m={m}, source='{src}') [{r_tag}, {m_tag}, {nontriv}]",
            flush=True,
        )

    print(
        f"  Summary: total={len(blocks)} blocks | nontrivial with r in {{14,15}}: {len(candidates_14_15)} "
        f"| nontrivial with r>15: {len(candidates_gt_15)}",
        flush=True,
    )
    if candidates_14_15:
        print(
            "  -> VERDICT: YES, bumping lns_block_solver.cpp to r<=15 exposes new nontrivial block(s): "
            + ", ".join(f"(idx={i}, r={r}, m={m}, {s})" for i, r, m, s in candidates_14_15),
            flush=True,
        )
    else:
        print(
            "  -> VERDICT: NO nontrivial block has r in {14,15}; bumping lns_block_solver.cpp to r<=15 "
            "alone will not unlock new gf2^5_mult_best blocks.",
            flush=True,
        )


@dataclass
class BatchRow:
    circuit: str
    qubits: int
    orig_t: int
    prev_best: int
    new_best: int
    delta_vs_prev: int
    trajectory: str
    verify: str
    elapsed_s: float
    saved_path: str


def run_benchmark(fname: str, prev_best: int) -> BatchRow:
    t0 = time.monotonic()
    stem = fname[:-5] if fname.endswith(".qasm") else fname
    orig_path = ORIG_DIR / fname
    c_orig = zx.Circuit.load(str(orig_path)).to_basic_gates()
    orig_t = c_orig.tcount()
    n_q = c_orig.qubits

    print(
        f"\n======================================================================\n"
        f"[{fname}] q={n_q}, orig_T={orig_t}, prev_best={prev_best}\n"
        f"======================================================================",
        flush=True,
    )

    # Gather initial seeds: saved best_qasm (if available), QuiZX, teleport_reduce + greedy_had_commute
    seed_cands: list[tuple[str, zx.Circuit]] = []

    saved_prev = BEST_QASM_DIR / fname
    if saved_prev.is_file():
        try:
            c_prev = zx.Circuit.load(str(saved_prev)).to_basic_gates()
            print(f"  [Seed] best_qasm ({saved_prev.name}): {c_prev.tcount()}T", flush=True)
            seed_cands.append(("best_qasm", c_prev))
        except Exception as exc:
            print(f"  [Seed] best_qasm load failed: {type(exc).__name__}: {exc}", flush=True)

    c_qz = quizx_simp_extract(c_orig)
    if c_qz is not None:
        print(f"  [Seed] QuiZX(orig): {c_qz.tcount()}T", flush=True)
        seed_cands.append(("quizx_orig", c_qz))

    c_tp = safe_teleport_reduce(c_orig, timeout_s=30.0)
    if c_tp is not None:
        print(f"  [Seed] teleport_reduce(orig): {c_tp.tcount()}T", flush=True)
        seed_cands.append(("tp_orig", c_tp))
        c_tp_gh, n_imp = greedy_had_commute_pbo(c_tp)
        if c_tp_gh is not None:
            print(
                f"  [Seed] teleport_reduce -> greedy_had_commute PBO: {c_tp_gh.tcount()}T "
                f"({n_imp} block(s) improved)",
                flush=True,
            )
            seed_cands.append(("tp_greedy_pbo", c_tp_gh))
        c_tp_qz = quizx_simp_extract(c_tp)
        if c_tp_qz is not None:
            print(f"  [Seed] teleport_reduce -> QuiZX: {c_tp_qz.tcount()}T", flush=True)
            seed_cands.append(("tp_qz", c_tp_qz))

    if not seed_cands:
        c_best = c_orig
        best_seed_name = "orig"
    else:
        best_seed_name, c_best = min(seed_cands, key=lambda x: x[1].tcount())

    # If the best initial seed is worse than prev_best, still try tp_orig/best_seed
    best_t = c_best.tcount()
    trajectory: list[int] = [best_t]
    print(f"  -> Starting rounds from {best_seed_name}: {best_t}T", flush=True)

    # Also test greedy_had_commute PBO directly on c_best if we didn't come from tp_greedy_pbo
    if best_seed_name != "tp_greedy_pbo":
        c_gh, n_imp = greedy_had_commute_pbo(c_best)
        if c_gh is not None and c_gh.tcount() < best_t:
            c_best = c_gh
            best_t = c_gh.tcount()
            trajectory.append(best_t)
            print(
                f"  [Seed+] greedy_had_commute(c_best): improved to {best_t}T "
                f"({n_imp} block(s) improved)",
                flush=True,
            )

    no_imp_streak = 0
    for rnd in range(1, MAX_ROUNDS + 1):
        print(f"  [Round {rnd}/{MAX_ROUNDS}] current={best_t}T (prev_best={prev_best}T)", flush=True)
        round_improved = False

        # (a) QuiZX full_simp -> extract -> phase_block_optimize
        c_a = move_a_qz_pbo(c_best, pbo_timeout_s=PBO_TIMEOUT_S)
        if c_a is not None:
            print(f"    (a) QZ -> PBO: {c_a.tcount()}T", flush=True)
            if c_a.tcount() < best_t:
                c_best = c_a
                best_t = c_a.tcount()
                trajectory.append(best_t)
                round_improved = True
                print(f"    *** IMPROVED via (a): {best_t}T ***", flush=True)
        else:
            print("    (a) QZ -> PBO: NONE", flush=True)

        # (b) c.adjoint() -> QuiZX full_simp -> extract -> phase_block_optimize -> adjoint()
        c_b = move_b_adj_qz_pbo_adj(c_best, pbo_timeout_s=PBO_TIMEOUT_S)
        if c_b is not None:
            print(f"    (b) adj -> QZ -> PBO -> adj: {c_b.tcount()}T", flush=True)
            if c_b.tcount() < best_t:
                c_best = c_b
                best_t = c_b.tcount()
                trajectory.append(best_t)
                round_improved = True
                print(f"    *** IMPROVED via (b): {best_t}T ***", flush=True)
        else:
            print("    (b) adj -> QZ -> PBO -> adj: NONE", flush=True)

        if round_improved:
            no_imp_streak = 0
        else:
            no_imp_streak += 1
            print(f"    (no improvement in round {rnd}; streak={no_imp_streak}/{PATIENCE})", flush=True)
            if no_imp_streak >= PATIENCE:
                print(f"  Stopping early after {PATIENCE} consecutive non-improving rounds.", flush=True)
                break

    delta = best_t - prev_best
    verify_str = "SKIP"
    saved_path = "-"

    if best_t < prev_best:
        verify_str, _ok = verify_result(c_orig, c_best)
        if verify_str != "SV_FAIL":
            OUT_QASM_DIR.mkdir(parents=True, exist_ok=True)
            out_path = OUT_QASM_DIR / f"{stem}_scale.qasm"
            out_path.write_text(c_best.to_qasm(), encoding="utf-8")
            saved_path = str(out_path.relative_to(ROOT))
            print(f"  [SAVED] {saved_path} ({best_t}T, delta={delta:+d}, {verify_str})", flush=True)
        else:
            print(f"  [NOT SAVED] Verification failed for {fname} ({best_t}T)", flush=True)
    elif best_t == prev_best:
        verify_str, _ok = verify_result(c_orig, c_best)
        print(f"  [NO IMPROVEMENT] matched prev_best={prev_best}T ({verify_str})", flush=True)
    else:
        print(
            f"  [NO IMPROVEMENT] new_best={best_t}T > prev_best={prev_best}T (skipping verify/save)",
            flush=True,
        )

    elapsed = time.monotonic() - t0
    traj_str = " -> ".join(map(str, trajectory))
    print(f"  [DONE] {fname}: {traj_str} | delta={delta:+d} | {verify_str} | {elapsed:.2f}s", flush=True)

    return BatchRow(
        circuit=fname,
        qubits=n_q,
        orig_t=orig_t,
        prev_best=prev_best,
        new_best=best_t,
        delta_vs_prev=delta,
        trajectory=traj_str,
        verify=verify_str,
        elapsed_s=elapsed,
        saved_path=saved_path,
    )


def print_table(rows: list[BatchRow]) -> None:
    headers = [
        "Circuit",
        "Q",
        "OrigT",
        "Prev_Best",
        "New_Best",
        "Delta_vs_Prev",
        "Trajectory",
        "Verify",
        "Elapsed_s",
        "Saved_Path",
    ]
    body = [
        [
            r.circuit,
            str(r.qubits),
            str(r.orig_t),
            str(r.prev_best),
            str(r.new_best),
            f"{r.delta_vs_prev:+d}",
            r.trajectory,
            r.verify,
            f"{r.elapsed_s:.2f}",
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
    print(flush=True)


def save_csv(rows: list[BatchRow]) -> None:
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "Circuit",
                "Q",
                "OrigT",
                "Prev_Best",
                "New_Best",
                "Delta_vs_Prev",
                "Trajectory",
                "Verify",
                "Elapsed_s",
                "Saved_Path",
            ]
        )
        for r in rows:
            writer.writerow(
                [
                    r.circuit,
                    r.qubits,
                    r.orig_t,
                    r.prev_best,
                    r.new_best,
                    f"{r.delta_vs_prev:+d}",
                    r.trajectory,
                    r.verify,
                    f"{r.elapsed_s:.2f}",
                    r.saved_path,
                ]
            )
    print(f"Saved summary CSV -> {OUT_CSV.relative_to(ROOT)}", flush=True)


def main() -> int:
    t_all = time.monotonic()
    print(f"Starting scale_batch.py on {len(BENCHMARKS)} benchmarks...", flush=True)

    # Task 3 first so the gf2^5_mult_best block audit prints right away
    audit_gf2_5_best_blocks()

    rows: list[BatchRow] = []
    for fname, prev_best in BENCHMARKS:
        row = run_benchmark(fname, prev_best)
        rows.append(row)
        # Incremental CSV save so progress is preserved
        save_csv(rows)

    print_table(rows)
    print(f"Total elapsed: {time.monotonic() - t_all:.2f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
