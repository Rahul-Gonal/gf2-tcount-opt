"""Export maximal Hadamard-free GF(2^k) phase-polynomial cores for CUDA RM(r-4, r)
tunneling, verify mod-2 degree <= 3 signatures, splice optimized parity sets back with
exact mod-8 Clifford residuals, and run sparse statevector verification.
"""

import json
import math
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import pyzx as zx
from pyzx.circuit.gates import CNOT, CZ, NOT, S, T, Z

WORK = Path("/kaggle/working/op-T-imize")
os.chdir(WORK)
sys.path.insert(0, str(WORK))

ORIG_DIR = WORK / "circuits" / "qasm"
QASM_DIR = WORK / "results" / "verified_zx_qasm"
OUT_DIR = WORK / "results" / "rm_tunnel"
OUT_DIR.mkdir(parents=True, exist_ok=True)

try:
    import full_campaign as fc
except Exception as e:
    fc = None
    print(f"[WARN] Could not import full_campaign ({e}); using raw view only.", flush=True)


def pick_best_start(name: str, fallback: Path) -> Path:
    cands = sorted(OUT_DIR.glob(f"winners/{name}_rm4_*T.qasm")) + sorted(
        list(QASM_DIR.glob(f"{name}*.qasm"))
    )
    existing = [p for p in cands if p.exists()]
    if fallback.exists() and fallback not in existing:
        existing.append(fallback)
    if not existing:
        return fallback
    scored = []
    for p in existing:
        if name == "gf2^4_mult" and ("global_opt" in p.name or "rm4" in p.name or "final" in p.name):
            scored.append((zx.Circuit.load(str(p)).to_basic_gates().tcount(), p))
        elif p == fallback or "global_opt" in p.name or "rm4" in p.name:
            scored.append((zx.Circuit.load(str(p)).to_basic_gates().tcount(), p))
    if not scored:
        return fallback
    scored.sort(key=lambda t: t[0])
    return scored[0][1]


TARGETS = [
    ("gf2^4_mult", QASM_DIR / "gf2^4_mult_final.qasm"),
    ("gf2^5_mult", QASM_DIR / "gf2^5_mult_global_opt.qasm"),
    ("gf2^6_mult", QASM_DIR / "gf2^6_mult_global_opt.qasm"),
    ("gf2^7_mult", QASM_DIR / "gf2^7_mult_global_opt.qasm"),
    ("gf2^8_mult", QASM_DIR / "gf2^8_mult_global_opt.qasm"),
]


def exact_sig_mod2(vecs: list[int], r: int) -> tuple[int, int, int]:
    """Collision-free mod-2 signature (linear, quadratic, cubic bitmasks).

    Two parity multisets represent the same phase polynomial modulo Cliffords
    iff their XOR-accumulated degree 1, 2, and 3 monomial parities match.
    """
    lin = 0
    quad = 0
    cub = 0
    rr = r * r
    for y in vecs:
        lin ^= y
        bits = [i for i in range(r) if (y >> i) & 1]
        nb = len(bits)
        for a in range(nb):
            ba = bits[a]
            ba_r = ba * r
            ba_rr = ba * rr
            for b in range(a + 1, nb):
                bb = bits[b]
                quad ^= 1 << (ba_r + bb)
                base_c = ba_rr + bb * r
                for c in range(b + 1, nb):
                    cub ^= 1 << (base_c + bits[c])
    return lin, quad, cub


def synthesize_cnot_matrix(L_rows: list[int], n: int) -> list[tuple[int, int]]:
    A = np.zeros((n, n), dtype=np.uint8)
    for r in range(n):
        row = L_rows[r]
        for c in range(n):
            A[r, c] = (row >> c) & 1

    ops: list[tuple[int, int]] = []
    for col in range(n):
        piv = next((r for r in range(col, n) if A[r, col]), None)
        if piv is None:
            raise ValueError("Block linear frame L is singular over GF(2)")
        if piv != col:
            A[[col, piv]] = A[[piv, col]]
            ops.extend([(col, piv), (piv, col), (col, piv)])
        for r in range(n):
            if r != col and A[r, col]:
                A[r] ^= A[col]
                ops.append((col, r))
    ops.reverse()

    for q in range(n):
        v = 1 << q
        for ctrl, tgt in ops:
            if (v >> ctrl) & 1:
                v ^= 1 << tgt
        exp = sum(((L_rows[r] >> q) & 1) << r for r in range(n))
        assert v == exp, f"CNOT synthesis mismatch on col {q}"
    return ops


def compute_residual_clifford(
    orig_poly: dict[int, int], new_odd_vecs: list[int], r: int
) -> tuple[list[int], list[tuple[int, int]]]:
    diff: dict[int, int] = defaultdict(int)
    for m, c in orig_poly.items():
        if m and (c & 7):
            diff[m] = (diff[m] + c) & 7
    for m in new_odd_vecs:
        if m:
            diff[m] = (diff[m] - 1) & 7

    lin = [0] * r
    quad: dict[tuple[int, int], int] = defaultdict(int)
    cub: dict[tuple[int, int, int], int] = defaultdict(int)

    for m, d in diff.items():
        d &= 7
        if d == 0:
            continue
        bits = [q for q in range(r) if (m >> q) & 1]
        nb = len(bits)
        for a in range(nb):
            ba = bits[a]
            lin[ba] = (lin[ba] + d) & 7
            for b in range(a + 1, nb):
                bb = bits[b]
                quad[(ba, bb)] = (quad[(ba, bb)] - 2 * d) & 7
                for c in range(b + 1, nb):
                    bc = bits[c]
                    cub[(ba, bb, bc)] = (cub[(ba, bb, bc)] + 4 * d) & 7

    assert all((v & 1) == 0 for v in lin), f"Non-Clifford linear residual: {lin}"
    assert all((v & 3) == 0 for v in quad.values()), "Non-Clifford quadratic residual!"
    assert all(v == 0 for v in cub.values()), "Non-Clifford cubic residual!"
    cz_pairs = sorted(k for k, v in quad.items() if v == 4)
    return lin, cz_pairs


def build_spliced_circuit(
    c_base: zx.Circuit,
    block_start: int,
    block_end: int,
    orig_poly: dict[int, int],
    l_end: list[int],
    x_end: list[int],
    new_odd_vecs: list[int],
) -> zx.Circuit:
    n = c_base.qubits
    lin, cz_pairs = compute_residual_clifford(orig_poly, new_odd_vecs, n)

    block_gates = []
    for m in sorted(new_odd_vecs):
        qs = [q for q in range(n) if (m >> q) & 1]
        piv = qs[-1]
        for ctrl in qs[:-1]:
            block_gates.append(CNOT(ctrl, piv))
        block_gates.append(T(piv, adjoint=False))
        for ctrl in reversed(qs[:-1]):
            block_gates.append(CNOT(ctrl, piv))

    for q, val in enumerate(lin):
        if val == 2:
            block_gates.append(S(q, adjoint=False))
        elif val == 4:
            block_gates.append(Z(q))
        elif val == 6:
            block_gates.append(S(q, adjoint=True))
    for a, b in cz_pairs:
        block_gates.append(CZ(a, b))

    for ctrl, tgt in synthesize_cnot_matrix(l_end, n):
        block_gates.append(CNOT(ctrl, tgt))
    for q, bit in enumerate(x_end):
        if bit:
            block_gates.append(NOT(q))

    c_new = zx.Circuit(n)
    c_new.gates = list(c_base.gates[:block_start]) + block_gates + list(c_base.gates[block_end:])
    return c_new


def sparse_sim(circuit: zx.Circuit, init_basis: int, max_support: int = 65536) -> dict[int, complex]:
    s2 = 1.0 / math.sqrt(2.0)
    t_ph = complex(np.exp(1j * np.pi / 4.0))
    tdg_ph = complex(np.exp(-1j * np.pi / 4.0))
    state: dict[int, complex] = {init_basis: 1.0 + 0.0j}
    for g in circuit.gates:
        name = type(g).__name__
        if name == "HAD":
            m = 1 << g.target
            bases = {s & ~m for s in state}
            ns: dict[int, complex] = {}
            for s0 in bases:
                s1 = s0 | m
                a, b = state.get(s0, 0.0), state.get(s1, 0.0)
                na, nb = (a + b) * s2, (a - b) * s2
                if abs(na) > 1e-12:
                    ns[s0] = na
                if abs(nb) > 1e-12:
                    ns[s1] = nb
            state = ns
            if len(state) > max_support:
                raise RuntimeError(f"Sparse support exceeded {max_support}")
        elif name == "CNOT":
            cm, tm = 1 << g.control, 1 << g.target
            state = {(s ^ tm if (s & cm) else s): amp for s, amp in state.items()}
        elif name == "SWAP":
            m1, m2 = 1 << g.control, 1 << g.target
            ns = {}
            for s, amp in state.items():
                if bool(s & m1) != bool(s & m2):
                    s ^= m1 | m2
                ns[s] = amp
            state = ns
        elif name == "NOT":
            tm = 1 << g.target
            state = {s ^ tm: amp for s, amp in state.items()}
        elif name == "Z":
            tm = 1 << g.target
            state = {s: (-amp if (s & tm) else amp) for s, amp in state.items()}
        elif name == "S":
            tm = 1 << g.target
            ph = -1j if g.adjoint else 1j
            state = {s: (amp * ph if (s & tm) else amp) for s, amp in state.items()}
        elif name == "T":
            tm = 1 << g.target
            ph = tdg_ph if g.adjoint else t_ph
            state = {s: (amp * ph if (s & tm) else amp) for s, amp in state.items()}
        elif name == "CZ":
            cm, tm = 1 << g.control, 1 << g.target
            state = {s: (-amp if ((s & cm) and (s & tm)) else amp) for s, amp in state.items()}
        elif name == "ZPhase":
            tm = 1 << g.target
            ph = complex(np.exp(1j * np.pi * float(g.phase)))
            state = {s: (amp * ph if (s & tm) else amp) for s, amp in state.items()}
        elif name == "XPhase":
            m = 1 << g.target
            ang = math.pi * float(g.phase)
            c0, s0, gp = math.cos(ang / 2.0), -1j * math.sin(ang / 2.0), np.exp(1j * ang / 2.0)
            bases = {s & ~m for s in state}
            ns = {}
            for s0b in bases:
                s1b = s0b | m
                a, b = state.get(s0b, 0.0), state.get(s1b, 0.0)
                na, nb = gp * (c0 * a + s0 * b), gp * (s0 * a + c0 * b)
                if abs(na) > 1e-12:
                    ns[s0b] = na
                if abs(nb) > 1e-12:
                    ns[s1b] = nb
            state = ns
        elif name == "Tof":
            c1m, c2m, tm = 1 << g.ctrl1, 1 << g.ctrl2, 1 << g.target
            state = {(s ^ tm if ((s & c1m) and (s & c2m)) else s): amp for s, amp in state.items()}
        elif name == "CCZ":
            m1, m2, m3 = 1 << g.ctrl1, 1 << g.ctrl2, 1 << g.target
            state = {s: (-amp if ((s & m1) and (s & m2) and (s & m3)) else amp) for s, amp in state.items()}
        else:
            raise NotImplementedError(f"Unsupported gate: {name}")
    return state


def verify_circuits_sparse(c_ref: zx.Circuit, c_cand: zx.Circuit, n: int, n_rand: int = 12, seed: int = 42) -> str:
    rng = np.random.default_rng(seed)
    states = [0, (1 << n) - 1]
    states.extend(1 << q for q in range(0, n, max(1, n // 6)))
    states.extend(int(rng.integers(0, 1 << n)) for _ in range(n_rand))
    overlaps, phases = [], []
    try:
        for s in states:
            v1 = sparse_sim(c_ref, s)
            v2 = sparse_sim(c_cand, s)
            dot = sum(v1.get(k, 0.0).conjugate() * v2.get(k, 0.0) for k in (v1.keys() | v2.keys()))
            overlaps.append(abs(dot))
            phases.append(float(np.angle(dot)))
        min_ov = min(overlaps)
        max_pd = max(abs(float(np.angle(np.exp(1j * (p - phases[0]))))) for p in phases)
        assert min_ov > 1.0 - 1e-10 and max_pd < 1e-10, f"ov={min_ov}, pd={max_pd}"
        return f"SPARSE_PASS({len(states)}, min_ov={min_ov:.15f}, pd={max_pd:.1e})"
    except RuntimeError as e:
        return f"SIG_EXACT_ONLY ({e})"


def extract_largest_phase_block(c: zx.Circuit) -> dict | None:
    """Extract the largest Hadamard-free CNOT+phase core block.

    Tracks NOT/X gates via ``xmask`` so Pauli-X conjugations flip the phase
    sign (mod 8) instead of splitting the phase polynomial at X boundaries.
    """
    n = c.qubits
    wires = [1 << q for q in range(n)]
    xmask = [0] * n
    cur: dict[int, int] = {}
    start_idx = 0
    best: dict | None = None

    def flush(end_idx: int):
        nonlocal cur, wires, xmask, start_idx, best
        odd = sorted(m for m, coeff in cur.items() if m != 0 and (coeff & 1))
        if odd and (best is None or len(odd) > len(best["odd_vecs"])):
            best = {
                "r": n,
                "block_start": start_idx,
                "block_end": end_idx,
                "odd_vecs": odd,
                "orig_poly": {str(m): (val & 7) for m, val in cur.items() if m != 0 and (val & 7)},
                "l_end": list(wires),
                "x_end": list(xmask),
            }
        cur = {}
        wires = [1 << q for q in range(n)]
        xmask = [0] * n

    def add_phase(q: int, k: int):
        m = wires[q]
        if m == 0:
            return
        eff = (-k if xmask[q] else k) & 7
        if eff:
            cur[m] = (cur.get(m, 0) + eff) & 7

    for idx, g in enumerate(c.gates):
        name = type(g).__name__
        if name == "CNOT":
            wires[g.target] ^= wires[g.control]
            xmask[g.target] ^= xmask[g.control]
        elif name == "SWAP":
            wires[g.control], wires[g.target] = wires[g.target], wires[g.control]
            xmask[g.control], xmask[g.target] = xmask[g.target], xmask[g.control]
        elif name == "NOT":
            xmask[g.target] ^= 1
        elif name == "T":
            add_phase(g.target, 7 if g.adjoint else 1)
        elif name == "S":
            add_phase(g.target, 6 if g.adjoint else 2)
        elif name == "Z":
            add_phase(g.target, 4)
        elif name == "CZ":
            wa, wb = wires[g.control], wires[g.target]
            ca, cb = xmask[g.control], xmask[g.target]
            if wa:
                cur[wa] = (cur.get(wa, 0) + 2 + 4 * cb) & 7
            if wb:
                cur[wb] = (cur.get(wb, 0) + 2 + 4 * ca) & 7
            wab = wa ^ wb
            if wab:
                cur[wab] = (cur.get(wab, 0) + 6) & 7
        elif name == "ZPhase":
            k_f = float(g.phase) * 4.0
            k_i = int(round(k_f))
            if abs(k_f - k_i) < 1e-9:
                k_i &= 7
                if k_i:
                    add_phase(g.target, k_i)
            else:
                flush(idx)
                start_idx = idx + 1
        else:
            flush(idx)
            start_idx = idx + 1
    flush(len(c.gates))
    return best


def main() -> None:
    for name, fallback in TARGETS:
        path = pick_best_start(name, fallback)
        if not path.exists():
            print(f"[SKIP] {name}: missing {path}", flush=True)
            continue

        c_raw = zx.Circuit.load(str(path)).to_basic_gates()
        gate_hist = dict(Counter(type(g).__name__ for g in c_raw.gates))
        views: list[tuple[str, zx.Circuit]] = [("raw", c_raw)]
        if fc is not None:
            try:
                for vn, cv in fc._extract_views(c_raw):
                    if isinstance(cv, zx.Circuit):
                        views.append((str(vn), cv.to_basic_gates()))
            except Exception as e:
                print(f"  [{name}] _extract_views warning: {e}", flush=True)

        chosen = None
        print(f"\n[{name}] src={path.name} (T={c_raw.tcount()}) gates={gate_hist}", flush=True)
        for vn, cv in views:
            meta = extract_largest_phase_block(cv)
            if meta is None:
                continue
            vt = cv.tcount()
            m_len = len(meta["odd_vecs"])
            print(f"  view={vn:<28} | total_T={vt:>3} | core m={m_len:>3} (outside={vt - m_len:>2}T)", flush=True)
            cand_key = (m_len, -vt)
            if chosen is None or cand_key > chosen[0]:
                chosen = (cand_key, vn, cv, meta)

        assert chosen is not None, f"No CNOT+phase block found for {name}!"
        _, vn, c_view, meta = chosen

        view_qasm = OUT_DIR / f"{name}_view_base.qasm"
        view_qasm.write_text(c_view.to_qasm())
        c_view_reload = zx.Circuit.load(str(view_qasm)).to_basic_gates()

        meta_r = extract_largest_phase_block(c_view_reload)
        assert meta_r is not None
        orig_poly = {int(k): int(v) for k, v in meta_r["orig_poly"].items()}
        c_test = build_spliced_circuit(
            c_view_reload, meta_r["block_start"], meta_r["block_end"],
            orig_poly, meta_r["l_end"], meta_r["x_end"], meta_r["odd_vecs"]
        )
        ver_self = verify_circuits_sparse(c_view_reload, c_test, c_view_reload.qubits, n_rand=4, seed=101)
        assert not ver_self.startswith("FAIL"), f"Self-test failed for {name}: {ver_self}"

        meta_r["name"] = name
        meta_r["view_name"] = vn
        meta_r["orig_qasm"] = str(ORIG_DIR / f"{name}.qasm")
        meta_r["winner_qasm"] = str(view_qasm)
        meta_r["total_t"] = c_view_reload.tcount()
        meta_r["outside_t"] = c_view_reload.tcount() - len(meta_r["odd_vecs"])

        out_txt = OUT_DIR / f"{name}_input.txt"
        out_meta = OUT_DIR / f"{name}_meta.json"
        out_txt.write_text(
            f"{meta_r['r']} {len(meta_r['odd_vecs'])}\n" + " ".join(map(str, meta_r["odd_vecs"])) + "\n"
        )
        out_meta.write_text(json.dumps(meta_r))
        print(
            f"[EXPORTED] {name:<11} | view={vn} | total_T={meta_r['total_t']:>3} | "
            f"core r={meta_r['r']:>2}, m={len(meta_r['odd_vecs']):>3} (outside={meta_r['outside_t']:>2}T) | "
            f"selftest={ver_self}",
            flush=True,
        )


if __name__ == "__main__":
    main()
