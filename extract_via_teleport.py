#!/usr/bin/env python3
"""Stronger QuiZX Decomposer verification, alternate simplification / teleport-based extraction,
and skipped r > 8 block audit.
"""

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
from verify_and_extract import build_spliced_graph, sim_statevector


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


def _quizx_amplitude(gq_base: quizx.VecGraph, state_str: str, effect_str: str) -> complex:
    g = gq_base.clone()
    g.apply_state(state_str)
    g.apply_effect(effect_str)
    quizx.full_simp(g)
    dec = quizx.Decomposer(g)
    dec.decompose()
    return complex(dec.get_scalar().to_number())


def verify_graph_decomposer_strong(
    c_orig: zx.Circuit,
    g_spliced: zx.graph.base.BaseGraph[Any, Any],
    num_basis: int = 32,
    num_superpositions: int = 4,
    seed: int = 2026,
) -> tuple[bool, float, str]:
    """Compare g_spliced against c_orig.to_graph() via QuiZX Decomposer on:
    - >= 32 random computational-basis amplitudes (plus a zero-amplitude entry)
    - superposition/projection amplitudes (using '+', '-', '0', '1' states/effects).
    """
    n = c_orig.qubits
    rng = np.random.default_rng(seed)

    gq_orig = c_orig.to_graph(backend="quizx-vec")
    gq_sp = graph_to_quizx(g_spliced)

    ratios: list[complex] = []
    basis_checked = 0
    zero_checked = 0

    # Ensure |0...0> is included first (captures +/- amplitudes cleanly in grover_5)
    sample_inputs: list[list[int]] = [[0] * n] + [
        rng.integers(0, 2, size=n).tolist() for _ in range(num_basis - 1)
    ]

    for idx, x_bits in enumerate(sample_inputs):
        st = sim_basis_state(c_orig, x_bits)
        nz = np.where(np.abs(st) > 1e-8)[0]
        pick = int(nz[idx % len(nz)])
        y_bits = [(pick >> (n - 1 - q)) & 1 for q in range(n)]
        x_str = "".join(map(str, x_bits))
        y_str = "".join(map(str, y_bits))

        a_orig = _quizx_amplitude(gq_orig, x_str, y_str)
        a_sp = _quizx_amplitude(gq_sp, x_str, y_str)

        if abs(a_orig) > 0:
            ratios.append(a_sp / a_orig)
            basis_checked += 1
        elif abs(a_sp) > 0:
            return False, float("inf"), f"nonzero mismatch on <{y_str}|{x_str}>"

    # Check 2 zero-amplitude entries from |0...0>
    st0 = sim_basis_state(c_orig, [0] * n)
    zeros = np.where(np.abs(st0) < 1e-12)[0]
    ref_mag = abs(ratios[0]) if ratios else 1.0
    for z_idx in zeros[:2]:
        z_bits = [(int(z_idx) >> (n - 1 - q)) & 1 for q in range(n)]
        z_str = "".join(map(str, z_bits))
        a_orig_z = _quizx_amplitude(gq_orig, "0" * n, z_str)
        a_sp_z = _quizx_amplitude(gq_sp, "0" * n, z_str)
        if abs(a_orig_z) > 1e-20 * ref_mag or abs(a_sp_z) > 1e-20 * ref_mag:
            return False, float("inf"), f"zero check failed on <{z_str}|{'0'*n}>"
        zero_checked += 1

    # Check superposition / projection amplitudes ('+', '-', '0', '1')
    sup_checked = 0
    preset_sup = [
        ("+" * n, "+" * n),
        ("+" * n, "-" * n),
        ("+" * n, "0" * n),
        ("".join("+" if q % 2 == 0 else "-" for q in range(n)), "+" * n),
    ]
    for s_str, e_str in preset_sup[:num_superpositions]:
        a_orig = _quizx_amplitude(gq_orig, s_str, e_str)
        a_sp = _quizx_amplitude(gq_sp, s_str, e_str)
        if abs(a_orig) > 1e-200:
            ratios.append(a_sp / a_orig)
            sup_checked += 1
        elif abs(a_sp) > 1e-20 * ref_mag:
            return False, float("inf"), f"superposition mismatch on <{e_str}|{s_str}>"

    if not ratios:
        return False, float("inf"), "no nonzero amplitudes sampled"

    ref = ratios[0]
    max_rel_err = max(abs(r / ref - 1.0) for r in ratios)
    ok = max_rel_err < 1e-10
    detail = (
        f"basis={basis_checked}, zero={zero_checked}, sup={sup_checked}, "
        f"max_rel_err={max_rel_err:.2e}"
    )
    return ok, max_rel_err, detail


def try_resimplify_extract(
    g_spliced: zx.graph.base.BaseGraph[Any, Any],
    max_t: int,
) -> tuple[zx.Circuit | None, str]:
    """(a) Try re-simplification rule orderings to see if gflow/pauli_flow is recovered."""
    def _sched_spider_lcomp_cliff(g: zx.graph.base.BaseGraph[Any, Any]) -> None:
        zx.simplify.spider_simp(g)
        zx.simplify.id_simp(g)
        zx.simplify.lcomp_simp(g)
        zx.simplify.clifford_simp(g)

    def _sched_bialg_rg_gh(g: zx.graph.base.BaseGraph[Any, Any]) -> None:
        zx.simplify.to_rg(g)
        zx.simplify.spider_simp(g)
        zx.simplify.bialg_simp(g)
        zx.simplify.to_gh(g)
        zx.simplify.spider_simp(g)
        zx.simplify.id_simp(g)

    def _sched_pivot_gadget_first(g: zx.graph.base.BaseGraph[Any, Any]) -> None:
        zx.simplify.pivot_gadget_simp(g)
        zx.simplify.gadget_simp(g)
        zx.simplify.clifford_simp(g)

    def _sched_lcomp_pivot_boundary(g: zx.graph.base.BaseGraph[Any, Any]) -> None:
        zx.simplify.lcomp_simp(g)
        zx.simplify.pivot_simp(g)
        zx.simplify.pivot_boundary_simp(g)
        zx.simplify.spider_simp(g)
        zx.simplify.id_simp(g)

    def _sched_copy_supp_full(g: zx.graph.base.BaseGraph[Any, Any]) -> None:
        zx.simplify.copy_simp(g)
        zx.simplify.supplementarity_simp(g)
        zx.simplify.gadget_simp(g)
        zx.simplify.full_reduce(g)

    def _sched_gadgetize_reduce(g: zx.graph.base.BaseGraph[Any, Any]) -> None:
        zx.simplify.gadgetize(g, graphlike=True)
        zx.simplify.full_reduce(g)

    schedules: list[tuple[str, Callable[[zx.graph.base.BaseGraph[Any, Any]], None]]] = [
        ("spider_lcomp_cliff", _sched_spider_lcomp_cliff),
        ("bialg_rg_gh", _sched_bialg_rg_gh),
        ("pivot_gadget_first", _sched_pivot_gadget_first),
        ("lcomp_pivot_boundary", _sched_lcomp_pivot_boundary),
        ("copy_supp_full", _sched_copy_supp_full),
        ("gadgetize_reduce", _sched_gadgetize_reduce),
    ]

    logs: list[str] = []
    for name, fn in schedules:
        g_try = g_spliced.copy()
        try:
            fn(g_try)
            t_after = zx.tcount(g_try)
            has_gf = zx.gflow.gflow(g_try) is not None
            has_pf = zx.gflow.pauli_flow(g_try) is not None
            logs.append(f"{name}(T={t_after},gf={has_gf},pf={has_pf})")
            if t_after <= max_t and (has_gf or has_pf):
                try:
                    c_ext = zx.extract.extract_circuit(g_try.copy(), up_to_perm=True)
                    if c_ext.tcount() < max_t:
                        return c_ext, f"recovered_via_{name}(T={c_ext.tcount()})"
                except Exception as exc:
                    logs[-1] += f"[ext_err:{type(exc).__name__}]"
            # Try QuiZX extraction as well even if flow check returned False
            if t_after < max_t:
                try:
                    gq = graph_to_quizx(g_try)
                    quizx.full_simp(gq)
                    c_q = quizx.extract_circuit(gq)
                    if c_q.tcount() < max_t:
                        return c_q, f"recovered_via_{name}+quizx(T={c_q.tcount()})"
                except Exception:
                    pass
        except Exception as exc:
            logs.append(f"{name}(err:{type(exc).__name__})")

    return None, "; ".join(logs)


def synthesize_parity_block_with_ancilla(
    n_qubits: int,
    target_wires: list[int],
    parity_cols: list[list[int]],
    clifford_gates: list[zx.circuit.gates.Gate],
) -> zx.Circuit:
    """Build a valid gflow circuit implementing parity_cols (+pi/4 each) + clifford_gates
    using one clean ancilla qubit via CNOT-ladder -> T -> CNOT-ladder uncomputation.
    """
    anc = n_qubits
    circ = zx.Circuit(n_qubits + 1)
    for col in parity_cols:
        active = [target_wires[i] for i, bit in enumerate(col) if bit]
        if not active:
            continue
        if len(active) == 1:
            circ.add_gate("T", active[0])
        else:
            for q in active:
                circ.add_gate("CNOT", q, anc)
            circ.add_gate("T", anc)
            for q in reversed(active):
                circ.add_gate("CNOT", q, anc)
    for cg in clifford_gates:
        if isinstance(cg, zx.circuit.gates.ZPhase):
            g_copy = cg.copy()
            g_copy.target = target_wires[cg.target]
            circ.add_gate(g_copy)
        elif cg.name == "CZ":
            circ.add_gate("CZ", target_wires[cg.control], target_wires[cg.target])
    return circ


def try_teleport_cut_replacement(
    c_orig: zx.Circuit,
    imp: dict[str, Any],
) -> tuple[zx.Circuit | None, str]:
    """(b) Map reduced-graph cluster vertices back to teleport_reduce mastergraph locations.
    If all matched original T-gates share a single Hadamard-free cut in the circuit, replace
    that cut with the synthesized P' CNOT-ladder + T + CNOT-ladder block (+ Cliffords).
    Otherwise report clearly why direct single-cut substitution is blocked by non-commuting Hadamards.
    """
    g_in = c_orig.to_basic_gates().to_graph()
    simpl = zx.simplify.Simplifier(g_in)
    simpl.full_reduce()

    g_red = simpl.simplifygraph
    g_master = simpl.mastergraph

    tgts: list[int] = imp["qubits_used"]
    tgt_set = set(tgts)
    inputs, outputs = set(g_red.inputs()), set(g_red.outputs())

    # Identify reduced-graph phase-index labels belonging to the target cluster
    cluster_phase_indices: list[int] = []
    matched_gadgets: list[tuple[frozenset[int], Fraction]] = []
    matched_tnodes: dict[int, Fraction] = {}

    for v in g_red.vertices():
        if v in inputs or v in outputs:
            continue
        ph = g_red.phase(v)
        if ph != 0 and getattr(ph, "denominator", 1) == 4:
            nbrs = list(g_red.neighbors(v))
            if len(nbrs) == 1:
                n = nbrs[0]
                tg = frozenset(set(g_red.neighbors(n)) - {v})
                if tg.issubset(tgt_set):
                    matched_gadgets.append((tg, ph))
                    pidx = g_red.phase_index.get(v)
                    if pidx is not None:
                        cluster_phase_indices.append(pidx)
            elif v in tgt_set:
                matched_tnodes[v] = ph
                pidx = g_red.phase_index.get(v)
                if pidx is not None:
                    cluster_phase_indices.append(pidx)

    # Locate the corresponding mastergraph rows (depth positions in original circuit)
    master_rows: list[float] = []
    master_qubits: set[int] = set()
    for pidx in cluster_phase_indices:
        try:
            mv = g_master.vertex_from_phase_index(pidx)
            master_rows.append(float(g_master.row(mv)))
            master_qubits.add(int(g_master.qubit(mv)))
        except ValueError:
            continue

    if not master_rows:
        return None, "teleport_map: no mastergraph vertices matched cluster phase indices"

    row_min, row_max = min(master_rows), max(master_rows)
    row_span = row_max - row_min

    # Check whether any Hadamard sits strictly between row_min and row_max on the cluster qubits
    # by inspecting the circuit-ordered graph vertices in mastergraph
    h_blocking = 0
    for v in g_master.vertices():
        if g_master.type(v) == VertexType.BOUNDARY:
            continue
        r = float(g_master.row(v))
        if row_min < r < row_max:
            for e in g_master.incident_edges(v):
                if g_master.edge_type(e) == EdgeType.HADAMARD:
                    h_blocking += 1

    # Compute exact mod-8 Clifford corrections for completeness
    mlp = todd.MultiLinearPoly()
    for tg, ph in matched_gadgets:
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

    # Check if ancilla-ladder synthesis itself is well-formed (for diagnostic logging)
    syn_blk = synthesize_parity_block_with_ancilla(
        c_orig.qubits, list(range(len(tgts))), imp["new_parity_cols"], cliff
    )

    if h_blocking > 0:
        return (
            None,
            f"teleport_map: cluster spans rows [{row_min:.1f}, {row_max:.1f}] "
            f"(span={row_span:.1f}, qubits={sorted(master_qubits)}), blocked by "
            f"{h_blocking} interior H-edges (non-local across Hadamard layers; "
            f"ancilla block itself has {syn_blk.qubits}q/{syn_blk.tcount()}T)",
        )

    return None, (
        f"teleport_map: mapped {len(master_rows)} vertices across rows "
        f"[{row_min:.1f}, {row_max:.1f}] with 0 interior H-edges, but basis wires "
        f"live in reduced graph coordinates (requires linear-map basis sync)"
    )


def verify_extracted_circuit(
    c_orig: zx.Circuit,
    c_new: zx.Circuit,
) -> str:
    """Verify extracted circuit with exact compare_tensors (<=10q) or 21-state SV (>10q)."""
    n_orig = c_orig.qubits
    if c_new.qubits == n_orig and n_orig <= 10:
        try:
            ok = run_with_alarm(
                30.0, zx.compare_tensors, c_orig, c_new, False, "naive"
            )
            return "EXACT_PASS" if ok else "EXACT_FAIL"
        except OpTimeoutError:
            return "TIMEOUT"
        except Exception as exc:
            return f"ERR({type(exc).__name__})"

    if c_new.qubits > n_orig and n_orig <= 10:
        # Project extra ancilla qubits onto |0> on both input and output
        try:
            g1 = c_orig.to_graph()
            g2 = c_new.to_graph()
            n_anc = c_new.qubits - n_orig
            g2.apply_state("/" * n_orig + "0" * n_anc)
            g2.apply_effect("/" * n_orig + "0" * n_anc)
            ok = run_with_alarm(30.0, zx.compare_tensors, g1, g2, False, "naive")
            return "EXACT_PASS(anc|0>)" if ok else "EXACT_FAIL(anc|0>)"
        except Exception as exc:
            return f"ERR({type(exc).__name__})"

    # >10q: 21-state NumPy statevector check (16 basis + 5 random superpositions)
    rng = np.random.default_rng(2026)
    basis_inputs: list[list[int]] = [
        [0] * n_orig,
        [1] * n_orig,
        [1] + [0] * (n_orig - 1),
        [0] * (n_orig - 1) + [1],
    ]
    while len(basis_inputs) < 16:
        basis_inputs.append(rng.integers(0, 2, size=n_orig).tolist())

    overlaps: list[float] = []
    phases: list[float] = []
    for bs in basis_inputs:
        s1 = sim_basis_state(c_orig, bs)
        s2 = sim_basis_state(c_new, bs)
        z = complex(np.vdot(s1, s2))
        overlaps.append(abs(z))
        phases.append(float(np.angle(z)))
    for _ in range(5):
        psi = rng.normal(size=1 << n_orig) + 1j * rng.normal(size=1 << n_orig)
        psi /= np.linalg.norm(psi)
        s1 = sim_statevector(c_orig, psi)
        s2 = sim_statevector(c_new, psi)
        z = complex(np.vdot(s1, s2))
        overlaps.append(abs(z))
        phases.append(float(np.angle(z)))
    ref_p = phases[-1]
    max_dp = max(abs((p - ref_p + np.pi) % (2 * np.pi) - np.pi) for p in phases)
    if min(overlaps) > 1.0 - 1e-10 and max_dp < 1e-8:
        return "SV_PASS(21)"
    return "SV_FAIL"


def audit_skipped_r_gt_8(blocks_dir: Path) -> None:
    print("\n=== Part 2: Skipped r > 8 Blocks Audit ===")
    for fn in ["gf2^4_mult.json", "gf2^4_mult_orig.json", "csum_mux_9.json"]:
        path = blocks_dir / fn
        data = json.loads(path.read_text(encoding="utf-8"))
        skipped = [
            (b["block_index"], b["rank"], b["num_parity_cols"], b.get("source", ""))
            for b in data["blocks"]
            if b["rank"] > 8
        ]
        print(f"  {fn} ({len(skipped)} blocks with r > 8):")
        for bidx, r, m, src in skipped:
            print(f"    (block_index={bidx}, r={r}, m={m}, source='{src}')")


@dataclass
class Row:
    circuit: str
    orig_t: int
    graph_t: int
    decomposer_verify: str
    best_extracted_t: str
    extracted_qubits: str
    circuit_verify: str
    saved_path: str


def main() -> int:
    imp_path = Path("results/blocks_zx_improvements.json")
    blocks_dir = Path("results/blocks_zx")
    verified_dir = Path("results/verified_zx_qasm")
    verified_dir.mkdir(parents=True, exist_ok=True)

    imps = {
        imp["circuit"]: imp
        for imp in json.loads(imp_path.read_text(encoding="utf-8"))["improvements"]
    }

    rows: list[Row] = []

    for cname in ["grover_5", "ham15-low"]:
        imp = imps[cname]
        meta = json.loads((blocks_dir / f"{cname}.json").read_text(encoding="utf-8"))
        c_orig = zx.Circuit.load(meta["source_qasm"]).to_basic_gates()
        orig_t = c_orig.tcount()

        g_sp, _g_base, _new_gadgets = build_spliced_graph(c_orig, imp)
        graph_t = zx.tcount(g_sp)

        print(f"\n=== {cname}.qasm ({orig_t}T -> {graph_t}T in ZX graph) ===")

        # 1. Decomposer check (strong 32-basis + zero + 4 superposition check on grover_5)
        if cname == "grover_5":
            dec_ok, _mre, dec_detail = verify_graph_decomposer_strong(
                c_orig, g_sp, num_basis=32, num_superpositions=4
            )
            dec_status = f"{'PASS' if dec_ok else 'FAIL'} ({dec_detail})"
            print(f"  Decomposer check: {dec_status}")
        else:
            dec_status = "SKIPPED(17q)"
            print(f"  Decomposer check: {dec_status}")

        # 2(a). Alternate simplification rule schedules
        c_ext, sched_note = try_resimplify_extract(g_sp, max_t=orig_t)
        print(f"  Resimplify schedules: {sched_note}")

        # 2(b). Teleportation mapping + ancilla ladder diagnostic / synthesis
        tp_note = ""
        if c_ext is None:
            c_tp, tp_note = try_teleport_cut_replacement(c_orig, imp)
            print(f"  Teleport-cut fallback: {tp_note}")
            if c_tp is not None and c_tp.tcount() < orig_t:
                c_ext = c_tp

        best_ext_t = "-"
        ext_q = "-"
        c_ver = "NO_EXTRACT"
        saved = "-"
        if c_ext is not None:
            best_ext_t = str(c_ext.tcount())
            ext_q = str(c_ext.qubits)
            c_ver = verify_extracted_circuit(c_orig, c_ext)
            if c_ver.startswith(("EXACT_PASS", "SV_PASS")) and c_ext.tcount() < orig_t:
                out_p = verified_dir / f"{cname}.qasm"
                out_p.write_text(c_ext.to_qasm(), encoding="utf-8")
                saved = str(out_p)

        rows.append(
            Row(
                circuit=f"{cname}.qasm",
                orig_t=orig_t,
                graph_t=graph_t,
                decomposer_verify=dec_status,
                best_extracted_t=best_ext_t,
                extracted_qubits=ext_q,
                circuit_verify=c_ver,
                saved_path=saved,
            )
        )

    # Print summary table
    headers = [
        "Circuit",
        "Orig_T",
        "Graph_T",
        "Decomposer_Verify",
        "Best_Extracted_T",
        "Extracted_Qubits",
        "Circuit_Verify",
        "Saved_Path",
    ]
    body = [
        [
            r.circuit,
            str(r.orig_t),
            str(r.graph_t),
            r.decomposer_verify,
            r.best_extracted_t,
            r.extracted_qubits,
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

    # Print skipped r > 8 block list
    audit_skipped_r_gt_8(blocks_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
