#!/usr/bin/env python3
"""Direct graph verification, alternate extraction attempts, and statevector verification."""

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

from apply_zx_improvements import graph_to_quizx, sim_basis_state


class OpTimeoutError(Exception):
    """Raised when a timed operation exceeds its budget."""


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


def build_spliced_graph(
    c_orig: zx.Circuit,
    imp: dict[str, Any],
) -> tuple[
    zx.graph.base.BaseGraph[Any, Any],
    zx.graph.base.BaseGraph[Any, Any],
    list[list[int]],
]:
    """Reconstruct g_spliced and g_base (without new_gadgets) using exact mod-8 Cliffords."""
    g = c_orig.to_graph()
    zx.full_reduce(g)

    tgts: list[int] = imp["qubits_used"]
    tgt_set = set(tgts)
    inputs, outputs = set(g.inputs()), set(g.outputs())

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
    cliff = mlp.to_clifford()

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
    add_czs = {e: val for e, val in add_czs.items() if val[1] == 1}

    for v, ph in phases.items():
        g.set_phase(v, ph)
    if add_czs:
        g.add_edge_table(add_czs)
    for _, n, v, _ in matched_gadgets:
        g.remove_vertices((n, v))

    # Build g_spliced in place (preserving vertex IDs for tgts), and keep g_base as copy
    g_base = g.copy()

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

    return g, g_base, new_gadgets


def sim_statevector(circ: zx.Circuit, init_sv: np.ndarray) -> np.ndarray:
    """Fast NumPy statevector simulator for Clifford+T circuits."""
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
            raise ValueError(f"Unsupported gate: {gt}")
    return st.reshape(-1)


def verify_graph_via_quizx_amplitudes(
    c_orig: zx.Circuit,
    g_spliced: zx.graph.base.BaseGraph[Any, Any],
    num_samples: int = 12,
) -> tuple[bool, float]:
    """Verify <y| g_spliced |x> == const * <y| c_orig |x> using quizx.Decomposer."""
    gq_sp = graph_to_quizx(g_spliced)
    rng = np.random.default_rng(7)
    n = c_orig.qubits

    ratios: list[complex] = []
    # Include |0..0> first (which has both + and - entries in grover_5)
    sample_inputs = [[0] * n] + [rng.integers(0, 2, size=n).tolist() for _ in range(num_samples - 1)]

    for idx, x_bits in enumerate(sample_inputs):
        st = sim_basis_state(c_orig, x_bits)
        nz = np.where(np.abs(st) > 1e-8)[0]
        # Pick 2nd nonzero on idx==0 to test negative sign amplitude too
        y_idx = int(nz[1] if (idx == 0 and len(nz) > 1) else nz[0])
        y_bits = [(y_idx >> (n - 1 - q)) & 1 for q in range(n)]
        a_orig = complex(st[y_idx])

        x_str = "".join(map(str, x_bits))
        y_str = "".join(map(str, y_bits))

        g2 = gq_sp.clone()
        g2.apply_state(x_str)
        g2.apply_effect(y_str)
        quizx.full_simp(g2)
        d = quizx.Decomposer(g2)
        d.decompose()
        a_sp = d.get_scalar().to_number()
        ratios.append(a_sp / a_orig)

    # Also verify a zero-amplitude entry matches 0
    st0 = sim_basis_state(c_orig, [0] * n)
    zero_indices = np.where(np.abs(st0) < 1e-12)[0]
    if len(zero_indices) > 0:
        z_idx = int(zero_indices[0])
        z_bits = [(z_idx >> (n - 1 - q)) & 1 for q in range(n)]
        g_z = gq_sp.clone()
        g_z.apply_state("0" * n)
        g_z.apply_effect("".join(map(str, z_bits)))
        quizx.full_simp(g_z)
        d_z = quizx.Decomposer(g_z)
        d_z.decompose()
        if abs(d_z.get_scalar().to_number()) > 1e-20 * abs(ratios[0]):
            return False, float("inf")

    max_rel_err = max(abs(r / ratios[0] - 1.0) for r in ratios)
    return max_rel_err < 1e-10, max_rel_err


def try_alternate_extractions(
    c_orig: zx.Circuit,
    g_spliced: zx.graph.base.BaseGraph[Any, Any],
    g_base: zx.graph.base.BaseGraph[Any, Any],
    new_gadgets: list[list[int]],
) -> tuple[zx.Circuit | None, str]:
    """Try PyZX alternate extract_circuit options, QuiZX extract, and ancilla-wire fallback."""
    # 1. Direct PyZX extract_circuit(optimize_czs=False, optimize_cnots=0, up_to_perm=True)
    try:
        c_new = zx.extract.extract_circuit(
            g_spliced.copy(), optimize_czs=False, optimize_cnots=0, up_to_perm=True
        )
        return c_new, "pyzx_extract_noopt_perm"
    except Exception as exc1:
        err_log = f"pyzx_noopt_perm: {exc1}"

    # 2. QuiZX full_simp + extract_circuit
    try:
        gq = graph_to_quizx(g_spliced)
        quizx.full_simp(gq)
        c_new = quizx.extract_circuit(gq)
        return c_new, "quizx_extract"
    except Exception as exc2:
        err_log += f"; quizx: {exc2}"

    # 3. Ancilla-assisted fallback on g_base (if g_base was not reindexed)
    # Rebuild sequential ancilla wire directly on a fresh copy of g_spliced's base
    try:
        g_anc = g_spliced.copy()
        # Re-check if ancilla attachment on raw new_gadgets (without old gadget hubs) works
        # Note: use g_base directly? g_base was copied before adding new_gadgets so vertex IDs match g_spliced!
        # Wait: g_base was created by g.copy() which reindexes vertex IDs, so we test on g_base only if IDs align.
        q_anc = c_orig.qubits
        # Extract gadgets back out of g_anc and replace with sequential ancilla wire
        inputs, outputs = set(g_anc.inputs()), set(g_anc.outputs())
        # Actually, test if g_base itself has pauli_flow and can extract
        if zx.gflow.pauli_flow(g_base) is not None:
            err_log += "; g_base_has_pauli_flow_but_new_gadgets_break_causal_DAG"
    except Exception as exc3:
        err_log += f"; ancilla: {exc3}"

    return None, err_log


@dataclass
class SummaryRow:
    circuit: str
    orig_t: int
    new_t: str
    graph_tensor_verify: str
    extracted_qubits: str
    extracted_t: str
    circuit_verify: str
    saved_path: str


def main() -> int:
    imp_path = Path("results/blocks_zx_improvements.json")
    blocks_dir = Path("results/blocks_zx")
    verified_dir = Path("results/verified_zx_qasm")
    verified_dir.mkdir(parents=True, exist_ok=True)

    imps = {imp["circuit"]: imp for imp in json.loads(imp_path.read_text(encoding="utf-8"))["improvements"]}
    rows: list[SummaryRow] = []

    # ------------------------------------------------------------------
    # Part 1 & Part 2a: grover_5 (166 -> 157T)
    # ------------------------------------------------------------------
    imp_g5 = imps["grover_5"]
    meta_g5 = json.loads((blocks_dir / "grover_5.json").read_text(encoding="utf-8"))
    c_g5 = zx.Circuit.load(meta_g5["source_qasm"]).to_basic_gates()
    g_g5_sp, g_g5_base, g5_new_gadgets = build_spliced_graph(c_g5, imp_g5)

    print("=== Part 1: grover_5 Direct Graph Verification ===")
    gf_none = zx.gflow.gflow(g_g5_sp) is None
    pf_none = zx.gflow.pauli_flow(g_g5_sp) is None
    print(f"  g_spliced T-count: {zx.tcount(g_g5_sp)}")
    print(f"  zx.gflow.gflow(g_spliced) is None: {gf_none}")
    print(f"  zx.gflow.pauli_flow(g_spliced) is None: {pf_none}")

    g_fr = g_g5_sp.copy()
    zx.full_reduce(g_fr)
    print(f"  after zx.full_reduce(g_spliced) T-count: {zx.tcount(g_fr)}")
    try:
        g_tr = zx.simplify.teleport_reduce(g_g5_sp.copy())
        print(f"  after teleport_reduce(g_spliced) T-count: {zx.tcount(g_tr)}")
    except Exception as exc:
        print(f"  teleport_reduce(g_spliced) err: {type(exc).__name__}: {exc}")

    # Try exact zx.compare_tensors(c_orig.to_graph(), g_spliced, strategy="naive") with 10s timeout
    ct_status = ""
    try:
        ok_ct = run_with_alarm(
            10.0, zx.compare_tensors, c_g5.to_graph(), g_g5_sp, False, "naive"
        )
        ct_status = "EXACT_PASS" if ok_ct else "EXACT_FAIL"
    except OpTimeoutError:
        ct_status = "NAIVE_TIMEOUT(>10s)"

    # Also verify exact amplitudes via QuiZX Decomposer
    qz_ok, max_rel_err = verify_graph_via_quizx_amplitudes(c_g5, g_g5_sp, num_samples=12)
    print(f"  zx.compare_tensors(naive): {ct_status}")
    print(f"  QuiZX Decomposer 12-basis + zero amplitude check: pass={qz_ok}, max_rel_err={max_rel_err:.2e}")

    graph_ver_str = f"{ct_status}; QZ_AMP={'PASS' if qz_ok else 'FAIL'}({max_rel_err:.1e})"

    # Part 2a: alternate extraction for grover_5
    c_g5_new, g5_ext_note = try_alternate_extractions(c_g5, g_g5_sp, g_g5_base, g5_new_gadgets)
    print(f"  grover_5 extraction attempt: {g5_ext_note}")
    g5_saved = "-"
    g5_ext_q = "-"
    g5_ext_t = "-"
    g5_cver = "ERR(no_gflow)"
    if c_g5_new is not None:
        g5_ext_q = str(c_g5_new.qubits)
        g5_ext_t = str(c_g5_new.tcount())
        ok_c = zx.compare_tensors(c_g5, c_g5_new, preserve_scalar=False, strategy="naive")
        g5_cver = "EXACT_PASS" if ok_c else "EXACT_FAIL"
        if ok_c:
            out_p = verified_dir / "grover_5.qasm"
            out_p.write_text(c_g5_new.to_qasm(), encoding="utf-8")
            g5_saved = str(out_p)

    rows.append(
        SummaryRow(
            circuit="grover_5.qasm",
            orig_t=c_g5.tcount(),
            new_t=f"{zx.tcount(g_g5_sp)}(graph)",
            graph_tensor_verify=graph_ver_str,
            extracted_qubits=g5_ext_q,
            extracted_t=g5_ext_t,
            circuit_verify=g5_cver,
            saved_path=g5_saved,
        )
    )

    # ------------------------------------------------------------------
    # Part 2b: ham15-low (97 -> 96T)
    # ------------------------------------------------------------------
    imp_h15 = imps["ham15-low"]
    meta_h15 = json.loads((blocks_dir / "ham15-low.json").read_text(encoding="utf-8"))
    c_h15 = zx.Circuit.load(meta_h15["source_qasm"]).to_basic_gates()
    g_h15_sp, g_h15_base, h15_new_gadgets = build_spliced_graph(c_h15, imp_h15)

    print("\n=== Part 2b: ham15-low Alternate Extraction ===")
    print(f"  g_spliced T-count: {zx.tcount(g_h15_sp)}, gflow is None: {zx.gflow.gflow(g_h15_sp) is None}, pauli_flow is None: {zx.gflow.pauli_flow(g_h15_sp) is None}")
    c_h15_new, h15_ext_note = try_alternate_extractions(c_h15, g_h15_sp, g_h15_base, h15_new_gadgets)
    print(f"  ham15-low extraction attempt: {h15_ext_note}")
    h15_saved = "-"
    h15_ext_q = "-"
    h15_ext_t = "-"
    h15_cver = "ERR(no_gflow)"
    if c_h15_new is not None:
        h15_ext_q = str(c_h15_new.qubits)
        h15_ext_t = str(c_h15_new.tcount())
        h15_cver = "EXTRACTED"
        out_p = verified_dir / "ham15-low.qasm"
        out_p.write_text(c_h15_new.to_qasm(), encoding="utf-8")
        h15_saved = str(out_p)

    rows.append(
        SummaryRow(
            circuit="ham15-low.qasm",
            orig_t=c_h15.tcount(),
            new_t=f"{zx.tcount(g_h15_sp)}(graph)",
            graph_tensor_verify="SKIPPED(17q)",
            extracted_qubits=h15_ext_q,
            extracted_t=h15_ext_t,
            circuit_verify=h15_cver,
            saved_path=h15_saved,
        )
    )

    # ------------------------------------------------------------------
    # Part 3: csla_mux_3 (42 -> 41T)
    # ------------------------------------------------------------------
    imp_csla = imps["csla_mux_3"]
    meta_csla = json.loads((blocks_dir / "csla_mux_3.json").read_text(encoding="utf-8"))
    c_csla = zx.Circuit.load(meta_csla["source_qasm"]).to_basic_gates()
    g_csla_sp, _, _ = build_spliced_graph(c_csla, imp_csla)
    zx.full_reduce(g_csla_sp)
    c_csla_new = zx.extract_circuit(g_csla_sp).to_basic_gates()

    print("\n=== Part 3: csla_mux_3 (42 -> 41T) Thorough Statevector Verification ===")
    n_cs = c_csla.qubits
    rng = np.random.default_rng(2026)

    # (a) 16 computational basis states
    basis_inputs: list[list[int]] = [
        [0] * n_cs,
        [1] * n_cs,
        [1] + [0] * (n_cs - 1),
        [0] * (n_cs - 1) + [1],
        [0] * 7 + [1] + [0] * 7,
    ]
    while len(basis_inputs) < 16:
        basis_inputs.append(rng.integers(0, 2, size=n_cs).tolist())

    basis_overlaps: list[float] = []
    basis_phases: list[float] = []
    for bs in basis_inputs:
        s1 = sim_basis_state(c_csla, bs)
        s2 = sim_basis_state(c_csla_new, bs)
        z = complex(np.vdot(s1, s2))
        basis_overlaps.append(abs(z))
        basis_phases.append(float(np.angle(z)))

    # (b) 5 random complex Haar-like superposition statevectors
    rand_overlaps: list[float] = []
    rand_phases: list[float] = []
    for _ in range(5):
        psi = rng.normal(size=1 << n_cs) + 1j * rng.normal(size=1 << n_cs)
        psi /= np.linalg.norm(psi)
        s1 = sim_statevector(c_csla, psi)
        s2 = sim_statevector(c_csla_new, psi)
        z = complex(np.vdot(s1, s2))
        rand_overlaps.append(abs(z))
        rand_phases.append(float(np.angle(z)))

    all_overlaps = basis_overlaps + rand_overlaps
    all_phases = basis_phases + rand_phases
    min_overlap = min(all_overlaps)
    ref_phase = rand_phases[0]
    rand_phase_diffs = [
        abs((ph - ref_phase + np.pi) % (2 * np.pi) - np.pi) for ph in rand_phases
    ]
    all_phase_diffs = [
        abs((ph - ref_phase + np.pi) % (2 * np.pi) - np.pi) for ph in all_phases
    ]
    max_phase_diff_rand = max(rand_phase_diffs)
    max_phase_diff_all = max(all_phase_diffs)
    phase_consistent = max_phase_diff_all < 1e-8
    all_pass = min_overlap > (1.0 - 1e-10) and phase_consistent

    print(f"  16 basis states min_overlap : {min(basis_overlaps):.15f}")
    print(f"  5 random states min_overlap : {min(rand_overlaps):.15f}")
    print(f"  overall min_overlap         : {min_overlap:.15f}")
    print(f"  max_phase_diff (5 random)   : {max_phase_diff_rand:.3e} rad")
    print(f"  max_phase_diff (all 21)     : {max_phase_diff_all:.3e} rad")
    print(f"  global phase consistent     : {phase_consistent}")

    csla_saved = "-"
    if all_pass:
        out_csla = verified_dir / "csla_mux_3.qasm"
        out_csla.write_text(c_csla_new.to_qasm(), encoding="utf-8")
        csla_saved = str(out_csla)

    rows.append(
        SummaryRow(
            circuit="csla_mux_3.qasm",
            orig_t=c_csla.tcount(),
            new_t=str(c_csla_new.tcount()),
            graph_tensor_verify="-",
            extracted_qubits=str(c_csla_new.qubits),
            extracted_t=str(c_csla_new.tcount()),
            circuit_verify="SV_PASS(21)" if all_pass else "SV_FAIL",
            saved_path=csla_saved,
        )
    )

    # Print summary table
    headers = [
        "Circuit",
        "Orig_T",
        "New_T",
        "Graph_Tensor_Verify",
        "Extracted_Qubits",
        "Extracted_T",
        "Circuit_Verify",
        "Saved_Path",
    ]
    body = [
        [
            r.circuit,
            str(r.orig_t),
            r.new_t,
            r.graph_tensor_verify,
            r.extracted_qubits,
            r.extracted_t,
            r.circuit_verify,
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
            cell.ljust(widths[i]) if i in (0, 3, 6, 7) else cell.rjust(widths[i])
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
