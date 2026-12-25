#!/usr/bin/env python3
"""Splice C++23 LNS r=12, m=35 solutions back into gf2^4_mult, optimize, and verify."""

from __future__ import annotations

import json
import signal
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pyzx as zx
from pyzx import todd
from pyzx.linalg import Mat2
from pyzx.optimize import Optimizer, greedy_consume_gates
import quizx  # type: ignore[import-not-found]


class OpTimeoutError(Exception):
    """Raised when a timed operation exceeds its budget."""


def _alarm_handler(_signum: int, _frame: Any) -> None:
    raise OpTimeoutError("operation timed out")


def run_with_alarm(timeout_s: float, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    old_handler = signal.getsignal(signal.SIGALRM)
    signal.signal(signal.SIGALRM, _alarm_handler)
    signal.setitimer(signal.ITIMER_REAL, timeout_s)
    try:
        return fn(*args, **kwargs)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old_handler)


def sim_statevector(circ: zx.Circuit, init_sv: np.ndarray) -> np.ndarray:
    """Exact NumPy statevector simulator for 12-qubit Clifford+T circuits."""
    n = circ.qubits
    st = init_sv.reshape([2] * n).copy()
    h_mat = np.array([[1, 1], [1, -1]], dtype=np.complex128) / np.sqrt(2)
    x_mat = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    for gt in circ.to_basic_gates().gates:
        if gt.name == "HAD":
            st = np.moveaxis(np.tensordot(h_mat, st, axes=([1], [gt.target])), 0, gt.target)
        elif gt.name == "NOT":
            st = np.moveaxis(np.tensordot(x_mat, st, axes=([1], [gt.target])), 0, gt.target)
        elif isinstance(gt, zx.circuit.gates.ZPhase):
            ph = np.exp(1j * np.pi * float(gt.phase))
            sl: list[Any] = [slice(None)] * n
            sl[gt.target] = 1
            st[tuple(sl)] *= ph
        elif gt.name == "CNOT":
            c_q, t_q = gt.control, gt.target
            sl0: list[Any] = [slice(None)] * n
            sl0[c_q], sl0[t_q] = 1, 0
            sl1: list[Any] = [slice(None)] * n
            sl1[c_q], sl1[t_q] = 1, 1
            tmp = st[tuple(sl0)].copy()
            st[tuple(sl0)] = st[tuple(sl1)]
            st[tuple(sl1)] = tmp
        elif gt.name == "CZ":
            c_q, t_q = gt.control, gt.target
            sl_cz: list[Any] = [slice(None)] * n
            sl_cz[c_q], sl_cz[t_q] = 1, 1
            st[tuple(sl_cz)] *= -1
        else:
            raise ValueError(f"Unsupported gate in sim_statevector: {gt}")
    return st.reshape(-1)


def verify_full_12q(c_orig: zx.Circuit, c_new: zx.Circuit) -> tuple[bool, float, float]:
    """Verify 12-qubit circuits on 16 computational basis states + 5 random superpositions."""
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
        s1 = sim_statevector(c_orig, sv)
        s2 = sim_statevector(c_new, sv)
        z = complex(np.vdot(s1, s2))
        overlaps.append(abs(z))
        phases.append(float(np.angle(z)))

    for _ in range(5):
        psi = rng.normal(size=1 << n) + 1j * rng.normal(size=1 << n)
        psi /= np.linalg.norm(psi)
        s1 = sim_statevector(c_orig, psi)
        s2 = sim_statevector(c_new, psi)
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


def decompose_greedy_segments(
    circ: zx.Circuit,
) -> tuple[int, list[tuple[list[zx.circuit.gates.Gate], list[zx.circuit.gates.Gate]]], list[zx.circuit.gates.Gate]]:
    """Run the exact same basic_optimization + parse_circuit + greedy_consume_gates
    pipeline as extract_zx_blocks.py, preserving all segments and trailing corrections.
    """
    c_opt = zx.optimize.basic_optimization(circ.to_basic_gates()).to_basic_gates()
    c_clean, corr = Optimizer(c_opt).parse_circuit(separate_correction=True)
    gates: dict[int, list[zx.circuit.gates.Gate]] = {i: [] for i in range(c_clean.qubits)}
    for idx, g in enumerate(c_clean.gates):
        g2 = g.copy()
        g2.index = idx
        gates[g2.target].append(g2)
        if g2.name in ("CNOT", "CZ"):
            gates[g2.control].append(g2)

    segments: list[tuple[list[zx.circuit.gates.Gate], list[zx.circuit.gates.Gate]]] = []
    while any(gates.values()):
        blk, hads = greedy_consume_gates(gates, c_clean.qubits)
        segments.append((blk, hads))
        if not blk and not hads:
            break
    return c_clean.qubits, segments, corr


def block_parity_cols(blk: list[zx.circuit.gates.Gate], n_qubits: int) -> tuple[list[int], list[list[int]]]:
    pp, _ = todd.phase_gates_to_poly(blk, n_qubits)
    mt = pp.to_par_matrix().transpose()
    todd.remove_trivial_cols(mt)
    P = mt.transpose()
    active = [i for i in range(n_qubits) if any(P.data[i])]
    cols = [[P.data[i][j] for i in active] for j in range(P.cols())]
    return active, cols


def synthesize_replacement_block(
    orig_blk: list[zx.circuit.gates.Gate],
    n_qubits: int,
    qubits_used: list[int],
    new_parity_cols: list[list[int]],
) -> tuple[list[zx.circuit.gates.Gate], bool, int]:
    """Synthesize pure-circuit CNOT-ladder + T + CNOT-ladder replacement for P',
    verify exact mod-8 MultiLinearPoly difference is Clifford, append compensating
    diagonal Cliffords, and restore the exact output CNOT linear transformation.
    """
    pp, expression_polys = todd.phase_gates_to_poly(orig_blk, n_qubits)
    m_orig_par = pp.to_par_matrix()

    # Map compact parity columns back to full n_qubits coordinates
    full_new_cols: list[list[int]] = []
    for col in new_parity_cols:
        full_col = [0] * n_qubits
        for pos, bit in enumerate(col):
            if bit:
                full_col[qubits_used[pos]] = 1
        full_new_cols.append(full_col)

    # Exact integer mod-8 MultiLinearPoly verification
    mlp = todd.MultiLinearPoly()
    mlp.add_par_matrix(m_orig_par, subtract=False)
    for fcol in full_new_cols:
        mlp.add_parity(fcol, subtract=True)

    try:
        cliff_gates = mlp.to_clifford()
    except ValueError:
        return [], False, 0

    new_gates: list[zx.circuit.gates.Gate] = []

    # 1. Pure diagonal phase polynomial P' via in-place CNOT-ladder -> T -> CNOT-ladder
    for fcol in full_new_cols:
        active = [q for q, bit in enumerate(fcol) if bit]
        if not active:
            continue
        tgt = active[0]
        for q in active[1:]:
            new_gates.append(zx.circuit.gates.CNOT(q, tgt))
        new_gates.append(zx.circuit.gates.T(tgt))
        for q in reversed(active[1:]):
            new_gates.append(zx.circuit.gates.CNOT(q, tgt))

    # 2. Compensating diagonal Cliffords (Z, S, Sdg, CZ)
    new_gates.extend(cliff_gates)

    # 3. Restore exact output CNOT linear transformation via Mat2 Gaussian elimination
    lin_rows = [[int(i in q.par) for i in range(n_qubits)] for q in expression_polys]
    target_mat = Mat2(lin_rows)
    cnot_raw = target_mat.to_cnots(optimize=True)
    out_cnots = [zx.circuit.gates.CNOT(g.target, g.control) for g in reversed(cnot_raw)]

    # Self-check output linear map equals target_mat
    sim_mat = Mat2.id(n_qubits)
    for cg in out_cnots:
        sim_mat.row_add(cg.control, cg.target)
    if sim_mat.data != target_mat.data:
        raise RuntimeError("Output CNOT synthesis mismatch against expression_polys!")

    new_gates.extend(out_cnots)
    return new_gates, True, len(cliff_gates)


def optimize_small_had_free_blocks(circ: zx.Circuit, max_block_t: int = 12) -> zx.Circuit:
    """Quick phase_block_optimize pass on small (4 <= T <= max_block_t) Hadamard-free blocks."""
    c = zx.optimize.basic_optimization(circ.to_basic_gates()).to_basic_gates()
    queues: list[deque[tuple[int, zx.circuit.gates.Gate]]] = [deque() for _ in range(c.qubits)]
    for idx, g in enumerate(c.gates):
        if hasattr(g, "control"):
            queues[g.control].append((idx, g))
            queues[g.target].append((idx, g))
        else:
            queues[g.target].append((idx, g))

    def _is_hf(g: zx.circuit.gates.Gate) -> bool:
        if g.name in ("CNOT", "CZ", "NOT"):
            return True
        if isinstance(g, zx.circuit.gates.ZPhase):
            return g.phase.denominator in (1, 2, 4)
        return False

    def _front_ready(q: int) -> tuple[int, zx.circuit.gates.Gate] | None:
        if not queues[q]:
            return None
        idx, g = queues[q][0]
        if hasattr(g, "control"):
            other = g.target if q == g.control else g.control
            if queues[other] and queues[other][0][0] == idx:
                return (idx, g)
            return None
        return (idx, g)

    out_gates: list[zx.circuit.gates.Gate] = []
    while any(queues):
        block: list[zx.circuit.gates.Gate] = []
        while True:
            progressed = False
            for q in range(c.qubits):
                item = _front_ready(q)
                if item is not None and _is_hf(item[1]):
                    _, g = item
                    if hasattr(g, "control"):
                        queues[g.control].popleft()
                        queues[g.target].popleft()
                    else:
                        queues[g.target].popleft()
                    block.append(g)
                    progressed = True
            if not progressed:
                break
        if block:
            t_cnt = sum(g.tcount() for g in block if hasattr(g, "tcount"))
            if 4 <= t_cnt <= max_block_t:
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
                try:
                    sub_opt = run_with_alarm(
                        5.0, zx.optimize.phase_block_optimize, sub.copy()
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
        for q in range(c.qubits):
            item = _front_ready(q)
            if item is not None and not _is_hf(item[1]):
                _, g = item
                if hasattr(g, "control"):
                    queues[g.control].popleft()
                    queues[g.target].popleft()
                else:
                    queues[g.target].popleft()
                out_gates.append(g)

    res = zx.Circuit(c.qubits)
    res.gates = out_gates
    return zx.optimize.basic_optimization(res.to_basic_gates()).to_basic_gates()


def run_quizx_cleanup(circ: zx.Circuit) -> zx.Circuit | None:
    try:
        g = circ.to_basic_gates().to_graph(backend="quizx-vec")
        quizx.full_simp(g)
        c_opt = quizx.extract_circuit(g).to_basic_gates()
        return zx.optimize.basic_optimization(c_opt).to_basic_gates()
    except Exception:
        return None


def cleanup_portfolio(c_raw: zx.Circuit) -> zx.Circuit:
    """Keep lowest T-count across basic_opt, QuiZX full_simp+extract, and small-block PBO."""
    best = c_raw.to_basic_gates()

    def _keep(cand: zx.Circuit | None) -> None:
        nonlocal best
        if cand is not None and cand.tcount() < best.tcount():
            best = cand

    c_bo = zx.optimize.basic_optimization(c_raw.to_basic_gates()).to_basic_gates()
    _keep(c_bo)

    c_qz1 = run_quizx_cleanup(c_bo)
    _keep(c_qz1)

    c_sb1 = optimize_small_had_free_blocks(c_bo, max_block_t=12)
    _keep(c_sb1)
    _keep(run_quizx_cleanup(c_sb1))

    if c_qz1 is not None:
        c_sb2 = optimize_small_had_free_blocks(c_qz1, max_block_t=12)
        _keep(c_sb2)
        _keep(run_quizx_cleanup(c_sb2))

    # One final QuiZX pass on the best circuit
    _keep(run_quizx_cleanup(best))
    return best


@dataclass
class ResultRow:
    source_block: str
    orig_block_t: int
    new_block_t: int
    raw_circuit_t: str
    final_circuit_t: str
    mod8_valid: str
    sv_verify: str
    min_overlap: str
    saved_path: str
    final_circ: zx.Circuit | None
    final_t_int: int | None
    verified_ok: bool


def main() -> int:
    orig_path = Path("circuits/qasm/gf2^4_mult.qasm")
    lns_path = Path("results/lns_improvements.json")
    blocks_path = Path("results/blocks_zx/gf2^4_mult_orig.json")
    out_dir = Path("results/verified_zx_qasm")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_qasm = out_dir / "gf2^4_mult.qasm"

    c_orig = zx.Circuit.load(str(orig_path)).to_basic_gates()
    lns_data = json.loads(lns_path.read_text(encoding="utf-8"))
    blocks_data = json.loads(blocks_path.read_text(encoding="utf-8"))
    blocks_by_idx = {b["block_index"]: b for b in blocks_data["blocks"]}

    target_imps = [
        imp
        for imp in lns_data["improvements"]
        if imp["circuit"] == "gf2^4_mult_orig" and imp["block_index"] in (2, 5)
    ]

    rows: list[ResultRow] = []

    for imp in target_imps:
        bidx = imp["block_index"]
        src = imp["source"]
        label = f"blk{bidx}({src})"
        expected_blk = blocks_by_idx[bidx]
        expected_cols = expected_blk["parity_matrix_cols"]
        expected_qubits = imp["qubits_used"]
        orig_m = imp["orig_m"]
        new_m = imp["best_m"]

        if src == "greedy_had_commute":
            seed = c_orig
        elif src == "teleport_greedy_had_commute":
            seed = zx.Circuit.from_graph(
                zx.simplify.teleport_reduce(
                    zx.optimize.basic_optimization(c_orig.to_basic_gates()).to_graph()
                )
            ).to_basic_gates()
        else:
            raise ValueError(f"Unsupported source: {src}")

        n_qubits, segments, corr = decompose_greedy_segments(seed)

        # Locate exact matching segment index
        matched_seg_idx = -1
        for s_idx, (blk, _hads) in enumerate(segments):
            if not blk:
                continue
            raw_t = sum(g.tcount() for g in blk if hasattr(g, "tcount"))
            if raw_t < 4:
                continue
            active, cols = block_parity_cols(blk, n_qubits)
            if active == expected_qubits and len(cols) == orig_m and cols == expected_cols:
                matched_seg_idx = s_idx
                break

        if matched_seg_idx == -1:
            print(f"[ERR] Could not locate matching segment for {label}")
            rows.append(
                ResultRow(label, orig_m, new_m, "-", "-", "NO_MATCH", "SKIPPED", "-", "-", None, None, False)
            )
            continue

        orig_blk = segments[matched_seg_idx][0]
        # Track approximate gate index range in the flattened pre-splice circuit
        gate_start = sum(len(b) + len(h) for b, h in segments[:matched_seg_idx])
        gate_end = gate_start + len(orig_blk)
        print(
            f"[{label}] Matched segment {matched_seg_idx} "
            f"(flattened gate range [{gate_start}, {gate_end}), raw_blk_gates={len(orig_blk)})"
        )

        new_blk_gates, mod8_ok, n_cliff = synthesize_replacement_block(
            orig_blk, n_qubits, expected_qubits, imp["new_parity_cols"]
        )
        if not mod8_ok:
            rows.append(
                ResultRow(label, orig_m, new_m, "-", "-", "FALSE", "SKIPPED", "-", "-", None, None, False)
            )
            continue

        # Reassemble full 12-qubit circuit with replaced block
        all_gates: list[zx.circuit.gates.Gate] = []
        for s_idx, (blk, hads) in enumerate(segments):
            if s_idx == matched_seg_idx:
                all_gates.extend(new_blk_gates)
            else:
                all_gates.extend(blk)
            all_gates.extend(hads)
        all_gates.extend(corr)

        c_raw = zx.Circuit(n_qubits)
        c_raw.gates = all_gates
        raw_t = c_raw.tcount()

        # Verify raw spliced circuit first, then optimize surrounding gates
        raw_ok, raw_ov, raw_pd = verify_full_12q(c_orig, c_raw)
        print(
            f"  mod-8 valid=TRUE ({n_cliff} diagonal Cliffords); "
            f"raw_T={raw_t}; raw_SV={'PASS' if raw_ok else 'FAIL'} "
            f"(min_ov={raw_ov:.15f}, max_phase_diff={raw_pd:.2e})"
        )

        c_final = cleanup_portfolio(c_raw)
        final_t = c_final.tcount()
        fin_ok, fin_ov, fin_pd = verify_full_12q(c_orig, c_final)
        print(
            f"  final_T={final_t}; final_SV={'PASS' if fin_ok else 'FAIL'} "
            f"(min_ov={fin_ov:.15f}, max_phase_diff={fin_pd:.2e})"
        )

        rows.append(
            ResultRow(
                source_block=label,
                orig_block_t=orig_m,
                new_block_t=new_m,
                raw_circuit_t=str(raw_t),
                final_circuit_t=str(final_t),
                mod8_valid="TRUE",
                sv_verify="SV_PASS(21)" if fin_ok else "SV_FAIL",
                min_overlap=f"{fin_ov:.15f}",
                saved_path="-",
                final_circ=c_final,
                final_t_int=final_t,
                verified_ok=fin_ok,
            )
        )

    # Save lowest verified T-count circuit (highlighting whether it beats V3 best = 52T)
    verified_rows = [r for r in rows if r.verified_ok and r.final_circ is not None and r.final_t_int is not None]
    if verified_rows:
        winner = min(verified_rows, key=lambda r: r.final_t_int)  # type: ignore[arg-type, return-value]
        out_qasm.write_text(winner.final_circ.to_qasm(), encoding="utf-8")
        winner.saved_path = str(out_qasm)
        beat_note = "beats V3 best (52T)!" if (winner.final_t_int or 999) < 52 else "vs V3 best (52T)"
        print(f"\nSaved best verified circuit ({winner.final_t_int}T, {beat_note}) -> {out_qasm}")

    # Print summary table
    headers = [
        "Source_Block",
        "Orig_Block_T",
        "New_Block_T",
        "Raw_Circuit_T",
        "Final_Circuit_T",
        "Mod8_Valid",
        "SV_Verify",
        "Min_Overlap",
        "Saved_Path",
    ]
    body = [
        [
            r.source_block,
            str(r.orig_block_t),
            str(r.new_block_t),
            r.raw_circuit_t,
            r.final_circuit_t,
            r.mod8_valid,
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
            cell.ljust(widths[i]) if i in (0, 5, 6, 8) else cell.rjust(widths[i])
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
