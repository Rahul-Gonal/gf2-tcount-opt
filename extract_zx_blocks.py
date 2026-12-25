#!/usr/bin/env python3
"""Extract larger Hadamard-commuted and ZX full_reduce phase-poly blocks and run block_solver."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import pyzx as zx
from pyzx import todd
from pyzx.linalg import Mat2
from pyzx.optimize import Optimizer, greedy_consume_gates

TARGETS = [
    ("mod_mult_55", Path("results/best_qasm/mod_mult_55.qasm")),
    ("hwb6", Path("results/best_qasm/hwb6.qasm")),
    ("grover_5", Path("results/best_qasm/grover_5.qasm")),
    ("ham15-low", Path("results/best_qasm/ham15-low.qasm")),
    ("gf2^4_mult", Path("results/best_qasm/gf2^4_mult.qasm")),
    ("gf2^4_mult_orig", Path("circuits/qasm/gf2^4_mult.qasm")),
    ("csla_mux_3", Path("results/best_qasm/csla_mux_3.qasm")),
    ("csum_mux_9", Path("results/best_qasm/csum_mux_9.qasm")),
]

SOLVER_SLOT_NAMES = [
    "mod_mult_55.json",
    "hwb6.json",
    "grover_5.json",
    "ham15-low.json",
]


def cols_to_block_dict(
    block_index: int,
    qubits_used: list[int],
    cols: list[list[int]],
    source: str,
    raw_t_count: int,
) -> dict[str, Any]:
    """Build a block JSON dictionary matching ./results/blocks/*.json schema."""
    n = len(qubits_used)
    m = len(cols)
    rows = [[cols[j][i] for j in range(m)] for i in range(n)]
    mat = Mat2([r[:] for r in rows])
    rank = mat.rank()
    return {
        "block_index": block_index,
        "source": source,
        "qubits_used": qubits_used,
        "n_qubits": n,
        "num_t_gates": raw_t_count,
        "num_parity_cols": m,
        "rank": rank,
        "parity_matrix_rows": rows,
        "parity_matrix_cols": cols,
    }


def extract_greedy_circuit_blocks(
    circ: zx.Circuit,
    source_label: str,
) -> list[tuple[list[int], list[list[int]], str, int]]:
    """Extract maximal Hadamard-commuted blocks using basic_optimization + greedy_consume_gates."""
    c_opt = zx.optimize.basic_optimization(circ.to_basic_gates()).to_basic_gates()
    c_clean, _corr = Optimizer(c_opt).parse_circuit(separate_correction=True)
    gates: dict[int, list[zx.circuit.gates.Gate]] = {i: [] for i in range(c_clean.qubits)}
    for idx, g in enumerate(c_clean.gates):
        g2 = g.copy()
        g2.index = idx
        gates[g2.target].append(g2)
        if g2.name in ("CNOT", "CZ"):
            gates[g2.control].append(g2)

    extracted: list[tuple[list[int], list[list[int]], str, int]] = []
    while any(gates.values()):
        blk, hads = greedy_consume_gates(gates, c_clean.qubits)
        if blk:
            raw_t = sum(g.tcount() for g in blk if hasattr(g, "tcount"))
            if raw_t >= 4:
                pp, _ = todd.phase_gates_to_poly(blk, c_clean.qubits)
                mt = pp.to_par_matrix().transpose()
                todd.remove_trivial_cols(mt)
                P = mt.transpose()
                if P.cols() > 0:
                    # Compact to active rows
                    active = [i for i in range(c_clean.qubits) if any(P.data[i])]
                    if active:
                        cols = [
                            [P.data[i][j] for i in active]
                            for j in range(P.cols())
                        ]
                        extracted.append((active, cols, source_label, raw_t))
        if not blk and not hads:
            break
    return extracted


def extract_zx_gadget_blocks(
    circ: zx.Circuit,
    max_cluster_tgts: int = 7,
) -> tuple[list[tuple[list[int], list[list[int]], str, int]], list[tuple[int, int, int]]]:
    """Inspect zx.full_reduce(g) phase gadgets & T-nodes; extract components + bounded clusters."""
    g = circ.to_basic_gates().to_graph()
    zx.full_reduce(g)

    inputs, outputs = set(g.inputs()), set(g.outputs())
    gadgets: list[tuple[frozenset[int], Any]] = []
    t_nodes: set[int] = set()

    for v in g.vertices():
        if v in inputs or v in outputs:
            continue
        ph = g.phase(v)
        if ph != 0 and getattr(ph, "denominator", 1) == 4:
            nbrs = list(g.neighbors(v))
            if len(nbrs) == 1:
                n = nbrs[0]
                tgts = frozenset(set(g.neighbors(n)) - {v})
                gadgets.append((tgts, ph))
            else:
                t_nodes.add(v)

    all_tgts: set[int] = set().union(*(tg for tg, _ in gadgets)) if gadgets else set()
    entries = list(gadgets)
    for v in sorted(t_nodes):
        if v in all_tgts:
            entries.append((frozenset({v}), g.phase(v)))

    # Connected components of gadget-target bipartite graph
    adj: dict[int, set[int]] = {i: set() for i in range(len(entries))}
    by_t: dict[int, list[int]] = {}
    for i, (tg, _) in enumerate(entries):
        for t in tg:
            by_t.setdefault(t, []).append(i)
    for idxs in by_t.values():
        for a in idxs:
            for b in idxs:
                if a != b:
                    adj[a].add(b)

    seen: set[int] = set()
    comps: list[list[tuple[frozenset[int], Any]]] = []
    for i in range(len(entries)):
        if i in seen:
            continue
        stack = [i]
        comp = []
        seen.add(i)
        while stack:
            u = stack.pop()
            comp.append(entries[u])
            for w in adj[u]:
                if w not in seen:
                    seen.add(w)
                    stack.append(w)
        comps.append(comp)

    def _entries_to_cols(comp_entries: list[tuple[frozenset[int], Any]]) -> tuple[list[int], list[list[int]], int]:
        tgts_list = sorted(set().union(*(tg for tg, _ in comp_entries)))
        raw_t = len(comp_entries)
        # Convert to ParityPolynomial-like mod 2 parity cols (odd numerator => 1 T-gate)
        cols_map: dict[tuple[int, ...], int] = {}
        for tg, ph in comp_entries:
            key = tuple(1 if t in tg else 0 for t in tgts_list)
            cols_map[key] = (cols_map.get(key, 0) + int(ph.numerator)) % 8
        cols = [list(k) for k, v in cols_map.items() if (v % 2) == 1 and any(k)]
        return tgts_list, cols, raw_t

    comp_summaries: list[tuple[int, int, int]] = []
    extracted: list[tuple[list[int], list[list[int]], str, int]] = []

    for ci, comp in enumerate(comps):
        tgts_list, cols, raw_t = _entries_to_cols(comp)
        if not cols:
            continue
        mat = Mat2([[cols[j][i] for j in range(len(cols))] for i in range(len(tgts_list))])
        rank = mat.rank()
        comp_summaries.append((len(tgts_list), len(cols), rank))

        if rank <= 8:
            extracted.append((tgts_list, cols, f"zx_comp_{ci}", raw_t))
        else:
            # Partition large component into bounded-support (<= max_cluster_tgts) gadget clusters
            rem = list(range(len(comp)))
            cidx = 0
            while rem:
                cands = [i for i in rem if len(comp[i][0]) <= max_cluster_tgts]
                if not cands:
                    break
                deg: dict[int, int] = {}
                for i in rem:
                    for t in comp[i][0]:
                        deg[t] = deg.get(t, 0) + 1
                seed = max(cands, key=lambda i: (sum(deg[t] for t in comp[i][0]), -len(comp[i][0])))
                S = set(comp[seed][0])
                while len(S) < max_cluster_tgts:
                    best_diff = None
                    best_gain = 0
                    for i in rem:
                        diff = comp[i][0] - S
                        if 1 <= len(diff) <= max_cluster_tgts - len(S):
                            S2 = S | diff
                            gain = sum(1 for j in rem if comp[j][0].issubset(S2))
                            if gain > best_gain:
                                best_gain = gain
                                best_diff = diff
                    if best_diff is None:
                        break
                    S |= best_diff
                covered = [i for i in rem if comp[i][0].issubset(S)]
                sub_entries = [comp[i] for i in covered]
                sub_tgts, sub_cols, sub_raw_t = _entries_to_cols(sub_entries)
                if sub_cols:
                    extracted.append((sub_tgts, sub_cols, f"zx_comp_{ci}_cluster_{cidx}", sub_raw_t))
                    cidx += 1
                cov_set = set(covered)
                rem = [i for i in rem if i not in cov_set]

    return extracted, comp_summaries


def run_solver_on_jsons(
    solver_exe: Path,
    json_paths: list[Path],
    timeout_s: float = 8.0,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Invoke ./block_solver in batches of <=4 using temporary slot filenames."""
    all_improvements: list[dict[str, Any]] = []
    summary_by_circuit: dict[str, dict[str, Any]] = {}

    for i in range(0, len(json_paths), 4):
        batch = json_paths[i : i + 4]
        with tempfile.TemporaryDirectory() as tmpdir:
            td = Path(tmpdir)
            for slot_idx, slot_name in enumerate(SOLVER_SLOT_NAMES):
                slot_path = td / slot_name
                if slot_idx < len(batch):
                    slot_path.write_text(batch[slot_idx].read_text(encoding="utf-8"), encoding="utf-8")
                else:
                    slot_path.write_text(
                        json.dumps({"circuit": f"__dummy_{slot_idx}", "blocks": []}),
                        encoding="utf-8",
                    )

            out_json = td / "out.json"
            proc = subprocess.run(
                [str(solver_exe), str(td), str(out_json), f"{timeout_s:.1f}"],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                print(proc.stdout)
                print(proc.stderr, file=sys.stderr)
                raise RuntimeError(f"block_solver exited with code {proc.returncode}")

            data = json.loads(out_json.read_text(encoding="utf-8"))
            all_improvements.extend(data.get("improvements", []))
            for st in data.get("summary", []):
                cname = st["circuit"]
                if not cname.startswith("__dummy_"):
                    summary_by_circuit[cname] = st

    return all_improvements, summary_by_circuit


def main() -> int:
    out_dir = Path("results/blocks_zx")
    out_dir.mkdir(parents=True, exist_ok=True)
    solver_exe = Path("block_solver").resolve()
    if not solver_exe.exists():
        subprocess.run([sys.executable, "run_block_solver.py"], check=True)

    json_paths: list[Path] = []
    circuit_meta: dict[str, dict[str, Any]] = {}

    print("Inspecting circuits and extracting enlarged phase-polynomial blocks...")
    for cname, path in TARGETS:
        if not path.is_file():
            print(f"[SKIP] Missing {path}", file=sys.stderr)
            continue

        c = zx.Circuit.load(str(path)).to_basic_gates()
        c_tr = zx.Circuit.from_graph(
            zx.simplify.teleport_reduce(zx.optimize.basic_optimization(c).to_graph())
        ).to_basic_gates()

        raw_candidates: list[tuple[list[int], list[list[int]], str, int]] = []
        raw_candidates.extend(extract_greedy_circuit_blocks(c, "greedy_had_commute"))
        raw_candidates.extend(extract_greedy_circuit_blocks(c_tr, "teleport_greedy_had_commute"))
        zx_blocks, zx_comp_summaries = extract_zx_gadget_blocks(c, max_cluster_tgts=7)
        raw_candidates.extend(zx_blocks)

        # Keep blocks with m >= 7 or r >= 5, deduplicated by parity matrix columns
        kept_blocks: list[dict[str, Any]] = []
        seen_sigs: set[tuple[tuple[int, ...], ...]] = set()
        for tgts, cols, src, raw_t in raw_candidates:
            blk_dict = cols_to_block_dict(len(kept_blocks), tgts, cols, src, raw_t)
            m = blk_dict["num_parity_cols"]
            r = blk_dict["rank"]
            if m < 7 and r < 5:
                continue
            mat_key = tuple(tuple(col) for col in sorted(cols))
            if mat_key in seen_sigs:
                continue
            seen_sigs.add(mat_key)
            kept_blocks.append(blk_dict)

        m_ge_7_count = sum(1 for b in kept_blocks if b["num_parity_cols"] >= 7)
        max_r = max((b["rank"] for b in kept_blocks), default=0)
        max_m = max((b["num_parity_cols"] for b in kept_blocks), default=0)

        print(
            f"  {cname:16s} (T={c.tcount():3d}): zx_comps(tgts,m,r)={zx_comp_summaries} "
            f"-> saved={len(kept_blocks)} (m>=7: {m_ge_7_count}, max_r={max_r}, max_m={max_m})"
        )

        json_path = out_dir / f"{cname}.json"
        payload = {
            "circuit": cname,
            "source_qasm": str(path),
            "qubits": c.qubits,
            "t_count": c.tcount(),
            "num_blocks": len(kept_blocks),
            "blocks": kept_blocks,
        }
        json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        json_paths.append(json_path)
        circuit_meta[cname] = {
            "m_ge_7": m_ge_7_count,
            "max_r": max_r,
            "max_m": max_m,
            "blocks": kept_blocks,
        }

    print("\nRunning ./block_solver on ./results/blocks_zx/*.json ...")
    improvements, summary_by_circuit = run_solver_on_jsons(solver_exe, json_paths, timeout_s=8.0)

    combined_out = Path("results/blocks_zx_improvements.json")
    combined_out.write_text(
        json.dumps(
            {
                "improvements": improvements,
                "summary": list(summary_by_circuit.values()),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    headers = [
        "Circuit",
        "Num_Blocks_m>=7",
        "Max_r",
        "Max_m",
        "Improvable_Blocks",
        "Total_T_Saved",
        "Timeout_Count",
    ]
    rows: list[list[str]] = []
    for cname, _ in TARGETS:
        if cname not in circuit_meta:
            continue
        meta = circuit_meta[cname]
        st = summary_by_circuit.get(cname, {})
        rows.append(
            [
                cname,
                str(meta["m_ge_7"]),
                str(meta["max_r"]),
                str(meta["max_m"]),
                str(st.get("improvable_blocks", 0)),
                str(st.get("total_t_saved", 0)),
                str(st.get("timeout_count", 0)),
            ]
        )

    widths = [len(h) for h in headers]
    for rcells in rows:
        for i, cell in enumerate(rcells):
            widths[i] = max(widths[i], len(cell))

    def _fmt(cells: list[str]) -> str:
        return " | ".join(
            cell.ljust(widths[i]) if i == 0 else cell.rjust(widths[i])
            for i, cell in enumerate(cells)
        )

    print()
    print(_fmt(headers))
    print("-+-".join("-" * w for w in widths))
    for rcells in rows:
        print(_fmt(rcells))

    print(f"\nBlocks where m' < m was found ({len(improvements)}):")
    if not improvements:
        print("  (none)")
    for imp in improvements:
        cname = imp["circuit"]
        bidx = imp["block_index"]
        blk_src = circuit_meta[cname]["blocks"][bidx].get("source", "")
        print(
            f"  - {cname} block {bidx} [{blk_src}]: r={imp['rank']}, "
            f"m: {imp['old_m']} -> {imp['new_m']} (saved {imp['t_saved']}), "
            f"qubits_used={imp['qubits_used']}"
        )
        print(f"    P' cols: {imp['new_parity_cols']}")

    print(f"\nSaved extracted blocks to {out_dir}/ and solver results to {combined_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
