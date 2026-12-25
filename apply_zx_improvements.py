#!/usr/bin/env python3
"""Splice block_solver ZX phase-gadget improvements back into ZX graphs and verify."""

from __future__ import annotations

import json
import signal
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pyzx as zx
from pyzx import todd
from pyzx.graph.base import upair
from pyzx.utils import EdgeType, VertexType
import quizx  # type: ignore[import-not-found]


class OpTimeoutError(Exception):
    """Raised on timeout."""


def _alarm_handler(_signum: int, _frame: Any) -> None:
    raise OpTimeoutError("timed out")


def run_with_alarm(timeout_s: float, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    old_handler = signal.getsignal(signal.SIGALRM)
    signal.signal(signal.SIGALRM, _alarm_handler)
    signal.setitimer(signal.ITIMER_REAL, timeout_s)
    try:
        return fn(*args, **kwargs)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old_handler)


def graph_to_quizx(g: zx.graph.base.BaseGraph[Any, Any]) -> quizx.VecGraph:
    gq = quizx.VecGraph()
    vmap: dict[int, int] = {}
    for v in g.vertices():
        nv = gq.add_vertex(
            g.type(v),
            qubit=int(g.qubit(v)),
            row=int(round(g.row(v))),
            phase=g.phase(v),
        )
        vmap[v] = nv
    for e in g.edges():
        s, t = g.edge_st(e)
        gq.add_edge((vmap[s], vmap[t]), g.edge_type(e))
    gq.set_inputs(tuple(vmap[v] for v in g.inputs()))
    gq.set_outputs(tuple(vmap[v] for v in g.outputs()))
    return gq


def verify_equiv(c_orig: zx.Circuit, c_new: zx.Circuit) -> str:
    """Verify c_orig vs c_new per Step 4 rules."""
    if c_orig.qubits <= 10:
        try:
            ok = run_with_alarm(30.0, zx.compare_tensors, c_orig, c_new, False, "naive")
            return "EXACT_PASS" if ok else "EXACT_FAIL"
        except OpTimeoutError:
            return "TIMEOUT"
        except Exception:
            return "UNVERIFIED"

    # >10 qubits: (a) QuiZX full_simp identity check, else (b) PyZX verify_equality
    try:
        comp = c_orig.to_basic_gates()
        comp.add_circuit(c_new.to_basic_gates().adjoint())
        gq = comp.to_graph(backend="quizx-vec")
        quizx.full_simp(gq)
        is_id = (
            gq.num_vertices() == 2 * c_orig.qubits
            and all(gq.edge_type(e) == zx.EdgeType.SIMPLE for e in gq.edges())
            and all(gq.connected(v, w) for v, w in zip(gq.inputs(), gq.outputs()))
        )
        if is_id:
            return "PASS"
    except Exception:
        pass

    try:
        if run_with_alarm(15.0, c_orig.verify_equality, c_new):
            return "PASS"
        return "UNVERIFIED"
    except (OpTimeoutError, NotImplementedError, Exception):
        return "UNVERIFIED"


def sim_basis_state(circ: zx.Circuit, bitstring: list[int]) -> np.ndarray:
    """Exact statevector simulation of a Clifford+T circuit on a computational basis input."""
    n = circ.qubits
    st = np.zeros([2] * n, dtype=np.complex128)
    st[tuple(bitstring)] = 1.0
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
            raise ValueError(f"Unsupported gate in sim_basis_state: {gt}")
    return st.reshape(-1)


def check_basis_overlaps(c1: zx.Circuit, c2: zx.Circuit) -> float:
    """Return min |<c1|x, c2|x>| across 4 basis states for <=17q sanity checking."""
    n = c1.qubits
    rng = np.random.default_rng(42)
    basis_inputs = [
        [0] * n,
        [1] * n,
        rng.integers(0, 2, size=n).tolist(),
        rng.integers(0, 2, size=n).tolist(),
    ]
    min_ov = 1.0
    for bs in basis_inputs:
        s1 = sim_basis_state(c1, bs)
        s2 = sim_basis_state(c2, bs)
        ov = float(abs(np.vdot(s1, s2)))
        min_ov = min(min_ov, ov)
    return min_ov


@dataclass
class SpliceRow:
    circuit: str
    orig_best_t: int
    new_t: str
    delta: str
    mod8_valid: str
    verify: str
    notes: str


def apply_improvement(
    imp: dict[str, Any],
    block_meta: dict[str, Any],
    verified_dir: Path,
) -> SpliceRow:
    cname = imp["circuit"]
    qasm_path = Path(block_meta["source_qasm"])
    c_orig = zx.Circuit.load(str(qasm_path)).to_basic_gates()
    orig_best_t = c_orig.tcount()

    g = c_orig.to_graph()
    zx.full_reduce(g)

    tgts: list[int] = imp["qubits_used"]
    tgt_set = set(tgts)
    inputs, outputs = set(g.inputs()), set(g.outputs())

    # 1. Locate exact matching phase gadgets and T-nodes in g
    matched_gadgets: list[tuple[frozenset[int], int, int, Fraction]] = []
    matched_tnodes: dict[int, Fraction] = {}
    for v in list(g.vertices()):
        if v in inputs or v in outputs:
            continue
        ph = g.phase(v)
        if ph != 0 and getattr(ph, "denominator", 1) == 4:
            nbrs = list(g.neighbors(v))
            if len(nbrs) == 1:
                n = nbrs[0]
                tg = frozenset(set(g.neighbors(n)) - {v})
                if tg.issubset(tgt_set):
                    matched_gadgets.append((tg, n, v, ph))
            elif v in tgt_set:
                matched_tnodes[v] = ph

    # 2. Verify parity matrix P matches block JSON mod 2 and compute exact mod-8 diff
    cols_mod2_map: dict[tuple[int, ...], int] = {}
    for tg, _, _, ph in matched_gadgets:
        key = tuple(1 if t in tg else 0 for t in tgts)
        cols_mod2_map[key] = (cols_mod2_map.get(key, 0) + int(ph.numerator)) % 8
    for v, ph in matched_tnodes.items():
        key = tuple(1 if t == v else 0 for t in tgts)
        cols_mod2_map[key] = (cols_mod2_map.get(key, 0) + int(ph.numerator)) % 8
    reconstructed_cols = sorted(list(k) for k, v in cols_mod2_map.items() if (v % 2) == 1 and any(k))
    expected_cols = sorted(block_meta["blocks"][imp["block_index"]]["parity_matrix_cols"])
    if reconstructed_cols != expected_cols:
        return SpliceRow(
            circuit=cname,
            orig_best_t=orig_best_t,
            new_t="-",
            delta="-",
            mod8_valid="FALSE",
            verify="SKIPPED",
            notes="Reconstructed P did not match blocks_zx JSON",
        )

    mlp = todd.MultiLinearPoly()
    for tg, _, _, ph in matched_gadgets:
        par = [1 if t in tg else 0 for t in tgts]
        for _ in range(ph.numerator % 8):
            mlp.add_parity(par, subtract=False)
    for v, ph in matched_tnodes.items():
        par = [1 if t == v else 0 for t in tgts]
        for _ in range(ph.numerator % 8):
            mlp.add_parity(par, subtract=False)
    for col in imp["new_parity_cols"]:
        mlp.add_parity(col, subtract=True)

    try:
        cliff = mlp.to_clifford()
    except ValueError as exc:
        return SpliceRow(
            circuit=cname,
            orig_best_t=orig_best_t,
            new_t="-",
            delta="-",
            mod8_valid="FALSE",
            verify="SKIPPED",
            notes=f"Non-Clifford mod-8 remainder: {exc}",
        )

    # 3. Splice P' gadgets and compensating Cliffords into g
    phases: dict[int, Fraction] = {v: Fraction(0) for v in matched_tnodes}
    for v in tgts:
        if v not in phases:
            phases[v] = g.phase(v)

    new_gadgets: list[list[int]] = []
    for col in imp["new_parity_cols"]:
        par = [tgts[i] for i, bit in enumerate(col) if bit]
        if len(par) == 1:
            phases[par[0]] = phases[par[0]] + Fraction(1, 4)
        else:
            new_gadgets.append(par)

    add_czs: dict[tuple[int, int], list[int]] = {}
    for clif in cliff:
        if isinstance(clif, zx.circuit.gates.ZPhase):
            v = tgts[clif.target]
            phases[v] = phases[v] + clif.phase
        elif clif.name == "CZ":
            e = upair(tgts[clif.control], tgts[clif.target])
            add_czs[e] = [0, add_czs.get(e, [0, 0])[1] ^ 1]
        else:
            raise ValueError(f"Unexpected Clifford gate: {clif}")
    add_czs = {e: val for e, val in add_czs.items() if val[1] == 1}

    for v, ph in phases.items():
        g.set_phase(v, ph)
    if add_czs:
        g.add_edge_table(add_czs)
    for _, n, v, _ in matched_gadgets:
        g.remove_vertices((n, v))

    rs = g.rows()
    positions = set(rs.values())
    edges: list[tuple[int, int]] = []
    for par in new_gadgets:
        pos = sum(rs[t] for t in par) / len(par) + 0.5
        while pos in positions:
            pos += 0.5
        positions.add(pos)
        n = g.add_vertex(VertexType.Z, -1, pos)
        v = g.add_vertex(VertexType.Z, -2, pos, phase=Fraction(1, 4))
        edges.append((n, v))
        for t in par:
            edges.append((n, t))
    if edges:
        g.add_edges(edges, EdgeType.HADAMARD)

    # Try PyZX full_reduce + extract_circuit, and QuiZX full_simp + extract_circuit
    c_new: zx.Circuit | None = None
    extract_err = ""

    g_pyzx = g.copy()
    zx.full_reduce(g_pyzx)
    spliced_graph_t = zx.tcount(g_pyzx)
    try:
        c_new = zx.extract_circuit(g_pyzx)
    except Exception as exc:
        extract_err = f"pyzx extract failed ({exc})"

    if c_new is None:
        try:
            gq = graph_to_quizx(g)
            quizx.full_simp(gq)
            c_new = quizx.extract_circuit(gq)
        except Exception as exc:
            extract_err = f"{extract_err}; quizx extract failed ({exc})"

    if c_new is None:
        return SpliceRow(
            circuit=cname,
            orig_best_t=orig_best_t,
            new_t=f"ERR(graph={spliced_graph_t}T)",
            delta=f"{spliced_graph_t - orig_best_t:+d}(graph)",
            mod8_valid="TRUE",
            verify="SKIPPED",
            notes="gflow broken after splice (needs ancillas for extraction)",
        )

    new_t = c_new.tcount()
    delta = new_t - orig_best_t
    verify_status = verify_equiv(c_orig, c_new)
    notes = f"{len(cliff)} clifford corrections"

    if verify_status == "UNVERIFIED" and c_orig.qubits <= 17:
        min_ov = check_basis_overlaps(c_orig, c_new)
        notes += f"; 4-basis statevec min_overlap={min_ov:.6f}"

    if verify_status in ("PASS", "EXACT_PASS") and new_t < orig_best_t:
        out_qasm = verified_dir / f"{cname}.qasm"
        out_qasm.write_text(c_new.to_qasm(), encoding="utf-8")
        notes += f"; saved {out_qasm.name}"

    return SpliceRow(
        circuit=cname,
        orig_best_t=orig_best_t,
        new_t=str(new_t),
        delta=f"{delta:+d}",
        mod8_valid="TRUE",
        verify=verify_status,
        notes=notes,
    )


def print_table(rows: list[SpliceRow]) -> None:
    headers = [
        "Circuit",
        "Orig_Best_T",
        "New_T",
        "Delta",
        "Mod8_Clifford_Diff_Valid",
        "Verify",
        "Notes",
    ]
    body = [
        [
            r.circuit,
            str(r.orig_best_t),
            r.new_t,
            r.delta,
            r.mod8_valid,
            r.verify,
            r.notes,
        ]
        for r in rows
    ]
    widths = [len(h) for h in headers]
    for cells in body:
        for i, cell in enumerate(cells):
            widths[i] = max(widths[i], len(cell))

    def _fmt(cells: list[str]) -> str:
        return " | ".join(
            cell.ljust(widths[i]) if i in (0, 4, 5, 6) else cell.rjust(widths[i])
            for i, cell in enumerate(cells)
        )

    print()
    print(_fmt(headers))
    print("-+-".join("-" * w for w in widths))
    for cells in body:
        print(_fmt(cells))
    print()


def main() -> int:
    imp_path = Path("results/blocks_zx_improvements.json")
    blocks_dir = Path("results/blocks_zx")
    verified_dir = Path("results/verified_zx_qasm")
    verified_dir.mkdir(parents=True, exist_ok=True)

    imps = json.loads(imp_path.read_text(encoding="utf-8"))["improvements"]
    rows: list[SpliceRow] = []

    for imp in imps:
        cname = imp["circuit"]
        block_meta = json.loads((blocks_dir / f"{cname}.json").read_text(encoding="utf-8"))
        rows.append(apply_improvement(imp, block_meta, verified_dir))

    print_table(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
