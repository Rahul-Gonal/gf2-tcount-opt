"""Build global algebraic bilinear GF(2^k) multiplication seeds (k = 4..8) using
Karatsuba, Tower-Karatsuba, and P^1(F_4) decompositions to escape schoolbook local minima.
"""

import json
import math
import time
from collections import defaultdict
from pathlib import Path
import numpy as np
import pyzx as zx

WORK = Path("/kaggle/working/op-T-imize")
ORIG_DIR = WORK / "circuits" / "qasm"
SEED_DIR = WORK / "results" / "global_seeds"
SEED_DIR.mkdir(parents=True, exist_ok=True)

OLD_BEST = {
    "gf2^4_mult": 43,
    "gf2^5_mult": 87,
    "gf2^6_mult": 115,
    "gf2^7_mult": 163,
    "gf2^8_mult": 218,
}

# ---------------------------------------------------------------------------
# Sparse computational-basis simulator (exact, support <= 2^k <= 256)
# ---------------------------------------------------------------------------
def sparse_sim(circuit: zx.Circuit, init_basis: int, max_support: int = 8192) -> dict[int, complex]:
    s2 = 1.0 / math.sqrt(2.0)
    t_ph = complex(np.exp(1j * np.pi / 4.0))
    tdg_ph = complex(np.exp(-1j * np.pi / 4.0))
    state: dict[int, complex] = {init_basis: 1.0 + 0.0j}
    peak = 1

    for g in circuit.gates:
        name = type(g).__name__
        if name == "HAD":
            m = 1 << g.target
            bases = {s & ~m for s in state}
            new_state: dict[int, complex] = {}
            for s0 in bases:
                s1 = s0 | m
                a = state.get(s0, 0.0)
                b = state.get(s1, 0.0)
                na = (a + b) * s2
                nb = (a - b) * s2
                if abs(na) > 1e-12:
                    new_state[s0] = na
                if abs(nb) > 1e-12:
                    new_state[s1] = nb
            state = new_state
            if len(state) > peak:
                peak = len(state)
                if peak > max_support:
                    raise RuntimeError(f"Sparse support exceeded {max_support}: {peak}")
        elif name == "CNOT":
            cm = 1 << g.control
            tm = 1 << g.target
            state = {(s ^ tm if (s & cm) else s): amp for s, amp in state.items()}
        elif name == "NOT":
            tm = 1 << g.target
            state = {(s ^ tm): amp for s, amp in state.items()}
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
            cm = 1 << g.control
            tm = 1 << g.target
            state = {s: (-amp if ((s & cm) and (s & tm)) else amp) for s, amp in state.items()}
        elif name == "SWAP":
            m1, m2 = 1 << g.control, 1 << g.target
            new_state = {}
            for s, amp in state.items():
                b1 = 1 if (s & m1) else 0
                b2 = 1 if (s & m2) else 0
                if b1 != b2:
                    s ^= (m1 | m2)
                new_state[s] = amp
            state = new_state
        elif name == "ZPhase":
            tm = 1 << g.target
            ph = complex(np.exp(1j * np.pi * float(g.phase)))
            state = {s: (amp * ph if (s & tm) else amp) for s, amp in state.items()}
        elif name == "XPhase":
            m = 1 << g.target
            ang = math.pi * float(g.phase)
            c0 = math.cos(ang / 2.0)
            s0 = -1j * math.sin(ang / 2.0)
            gp = np.exp(1j * ang / 2.0)
            bases = {s & ~m for s in state}
            new_state = {}
            for s0_b in bases:
                s1_b = s0_b | m
                a = state.get(s0_b, 0.0)
                b = state.get(s1_b, 0.0)
                na = gp * (c0 * a + s0 * b)
                nb = gp * (s0 * a + c0 * b)
                if abs(na) > 1e-12:
                    new_state[s0_b] = na
                if abs(nb) > 1e-12:
                    new_state[s1_b] = nb
            state = new_state
        elif name == "Tof":
            c1m, c2m, tm = 1 << g.ctrl1, 1 << g.ctrl2, 1 << g.target
            state = {(s ^ tm if ((s & c1m) and (s & c2m)) else s): amp for s, amp in state.items()}
        elif name == "CCZ":
            m1, m2, m3 = 1 << g.ctrl1, 1 << g.ctrl2, 1 << g.target
            state = {s: (-amp if ((s & m1) and (s & m2) and (s & m3)) else amp) for s, amp in state.items()}
        else:
            raise NotImplementedError(f"Unsupported gate in sparse_sim: {name} ({g})")
    return state


def single_basis_out(c: zx.Circuit, inp: int) -> tuple[int, complex]:
    st = sparse_sim(c, inp)
    best_s, best_amp = max(st.items(), key=lambda kv: abs(kv[1]))
    assert abs(best_amp) > 1.0 - 1e-9, f"Input {inp} did not map to a single basis state: {st}"
    return best_s, best_amp


# ---------------------------------------------------------------------------
# GF(2) linear algebra helpers
# ---------------------------------------------------------------------------
def bits_of(x: int) -> list[int]:
    out = []
    q = 0
    while x:
        if x & 1:
            out.append(q)
        x >>= 1
        q += 1
    return out


def mat_vec_gf2(M: np.ndarray, v: int) -> int:
    rows, cols = M.shape
    out = 0
    for r in range(rows):
        acc = 0
        for c in range(cols):
            if M[r, c] and ((v >> c) & 1):
                acc ^= 1
        if acc:
            out |= (1 << r)
    return out


def mat_mul_gf2(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    return (A @ B) & 1


def mat_inv_gf2(M: np.ndarray) -> np.ndarray:
    n = M.shape[0]
    A = np.concatenate([M.copy().astype(np.uint8) & 1, np.eye(n, dtype=np.uint8)], axis=1)
    for col in range(n):
        piv = None
        for r in range(col, n):
            if A[r, col]:
                piv = r
                break
        if piv is None:
            raise ValueError("Singular matrix over GF(2)")
        if piv != col:
            A[[col, piv]] = A[[piv, col]]
        for r in range(n):
            if r != col and A[r, col]:
                A[r] ^= A[col]
    return A[:, n:]


def rank_gf2(cols: list[int]) -> int:
    basis: list[int] = []
    for x in cols:
        for b in basis:
            if x ^ b < x:
                x ^= b
        if x:
            basis.append(x)
            basis.sort(reverse=True)
    return len(basis)


def synthesize_cnot_matrix(L: np.ndarray) -> list[tuple[int, int]]:
    """Synthesize CNOT (ctrl, tgt) gates implementing |x> -> |L x> over GF(2)."""
    n = L.shape[0]
    A = L.copy().astype(np.uint8) & 1
    ops: list[tuple[int, int]] = []
    for col in range(n):
        piv = None
        for r in range(col, n):
            if A[r, col]:
                piv = r
                break
        if piv is None:
            raise ValueError("Linear part L is singular over GF(2)")
        if piv != col:
            A[[col, piv]] = A[[piv, col]]
            ops.append((col, piv))
            ops.append((piv, col))
            ops.append((col, piv))
        for r in range(n):
            if r != col and A[r, col]:
                A[r] ^= A[col]
                ops.append((col, r))
    ops.reverse()
    for q in range(n):
        v = 1 << q
        for ctrl, tgt in ops:
            if (v >> ctrl) & 1:
                v ^= (1 << tgt)
        exp = sum((int(L[r, q]) << r) for r in range(n))
        assert v == exp, f"CNOT synthesis mismatch at col {q}: got {v}, exp {exp}"
    return ops


# ---------------------------------------------------------------------------
# Extract exact tensor & qubit partition (A, B, C) from QASM
# Factors out any affine/linear part: raw(x) = out0 ^ L x ^ Q(x)
# ---------------------------------------------------------------------------
def extract_gf2_mult(c: zx.Circuit, k: int, label: str = ""):
    n = c.qubits
    assert n == 3 * k, f"Expected 3*{k} qubits, got {n}"

    out0, ph0 = single_basis_out(c, 0)
    L = np.zeros((n, n), dtype=np.uint8)
    non_id = {}
    for q in range(n):
        oq, _ = single_basis_out(c, 1 << q)
        col = oq ^ out0
        for r in range(n):
            L[r, q] = (col >> r) & 1
        if col != (1 << q):
            non_id[q] = bits_of(col)

    if out0 != 0 or non_id:
        print(f"  [{label}] affine/linear part detected: out0_bits={bits_of(out0)}, non_id_L={non_id}", flush=True)
    L_inv = mat_inv_gf2(L)

    edges: dict[int, set[int]] = defaultdict(set)
    out_bits = set()
    raw_delta: dict[tuple[int, int], int] = {}
    for p in range(n):
        for q in range(p + 1, n):
            inp = (1 << p) | (1 << q)
            out, _ = single_basis_out(c, inp)
            clean_out = mat_vec_gf2(L_inv, out ^ out0)
            delta = clean_out ^ inp
            if delta:
                edges[p].add(q)
                edges[q].add(p)
                raw_delta[(p, q)] = delta
                raw_delta[(q, p)] = delta
                for b in range(n):
                    if (delta >> b) & 1:
                        out_bits.add(b)

    active = sorted(edges.keys())
    if len(active) != 2 * k or len(out_bits) != k or not set(out_bits).isdisjoint(active):
        print(f"  [{label}] DIAGNOSTIC active={active} (len={len(active)}), out_bits={sorted(out_bits)} (len={len(out_bits)})", flush=True)
        for p in active[:8]:
            print(f"    neighbors({p}) = {sorted(edges[p])}", flush=True)
        raise AssertionError(
            f"{label}: L^(-1) U_orig did not decompose into disjoint (k, k, k) bilinear registers "
            f"(active={len(active)}, out_bits={len(out_bits)})"
        )

    C = sorted(out_bits)
    seed_a = active[0]
    B = sorted(edges[seed_a])
    A = sorted(q for q in active if q not in B)
    assert len(A) == k and len(B) == k and set(A).isdisjoint(B) and set(C).isdisjoint(active), (
        f"{label}: bipartite split failed: A={A}, B={B}, C={C}"
    )

    c_pos = {q: i for i, q in enumerate(C)}
    T = np.zeros((k, k), dtype=np.int64)
    for i, qa in enumerate(A):
        for j, qb in enumerate(B):
            d = raw_delta.get((qa, qb), 0)
            val = 0
            for b in C:
                if (d >> b) & 1:
                    val |= (1 << c_pos[b])
            T[i, j] = val

    Sb = np.zeros((k, k), dtype=np.uint8)
    Sa = np.zeros((k, k), dtype=np.uint8)
    for i in range(k):
        for r in range(k):
            Sb[r, i] = (int(T[i, 0]) >> r) & 1
            Sa[r, i] = (int(T[0, i]) >> r) & 1
    Sb_inv = mat_inv_gf2(Sb)
    Sa_inv = mat_inv_gf2(Sa)
    one_A = int(T[0, 0])

    def mul_A(x: int, y: int) -> int:
        res = 0
        for i in range(k):
            if (x >> i) & 1:
                for j in range(k):
                    if (y >> j) & 1:
                        res ^= int(T[i, j])
        return res

    def mul_norm(u: int, v: int) -> int:
        return mul_A(mat_vec_gf2(Sb_inv, u), mat_vec_gf2(Sa_inv, v))

    for j in range(k):
        ej = 1 << j
        assert mul_norm(one_A, ej) == ej and mul_norm(ej, one_A) == ej, f"Normalization identity check failed at bit {j}"

    return A, B, C, T, Sb, Sa, mul_A, mul_norm, one_A, L, out0, ph0


# ---------------------------------------------------------------------------
# Field isomorphism: find ALL Frobenius-related P mapping norm -> alt
# ---------------------------------------------------------------------------
def poly_eval(coeffs: int, deg: int, g: int, mul_fn, one: int) -> int:
    acc = 0
    cur = one
    for j in range(deg):
        if (coeffs >> j) & 1:
            acc ^= cur
        cur = mul_fn(cur, g)
    return acc ^ cur


def assert_is_field(k: int, mul_fn, one: int) -> None:
    basis = [1 << i for i in range(k)]
    for i, a in enumerate(basis):
        assert mul_fn(one, a) == a and mul_fn(a, one) == a
        for b in basis[i:]:
            assert mul_fn(a, b) == mul_fn(b, a)
    for a in basis:
        for b in basis:
            ab = mul_fn(a, b)
            for c in basis:
                assert mul_fn(ab, c) == mul_fn(a, mul_fn(b, c))
    for x in range(1, 1 << k):
        assert mul_fn(x, x) != 0


def find_all_isomorphisms(k: int, mul_norm, one_A: int, mul_alt, one_B: int) -> list[np.ndarray]:
    g_B = None
    minpoly = 0
    G_B = None
    for cand in range(1, 1 << k):
        seq = [one_B]
        for _ in range(k):
            seq.append(mul_alt(seq[-1], cand))
        if rank_gf2(seq[:k]) == k:
            mat = np.zeros((k, k), dtype=np.uint8)
            for j in range(k):
                for r in range(k):
                    mat[r, j] = (seq[j] >> r) & 1
            minv = mat_inv_gf2(mat)
            minpoly = mat_vec_gf2(minv, seq[k])
            g_B = cand
            G_B = mat
            break
    assert g_B is not None and G_B is not None

    Ps: list[np.ndarray] = []
    for g_A in range(1, 1 << k):
        if poly_eval(minpoly, k, g_A, mul_norm, one_A) != 0:
            continue
        seq = [one_A]
        for _ in range(k - 1):
            seq.append(mul_norm(seq[-1], g_A))
        if rank_gf2(seq) != k:
            continue
        G_A = np.zeros((k, k), dtype=np.uint8)
        for j in range(k):
            for r in range(k):
                G_A[r, j] = (seq[j] >> r) & 1
        P = mat_mul_gf2(G_B, mat_inv_gf2(G_A))
        ok = True
        for i in range(k):
            for j in range(k):
                lhs = mat_vec_gf2(P, mul_norm(1 << i, 1 << j))
                rhs = mul_alt(mat_vec_gf2(P, 1 << i), mat_vec_gf2(P, 1 << j))
                if lhs != rhs:
                    ok = False
                    break
            if not ok:
                break
        if ok:
            Ps.append(P)
    assert Ps, f"No field isomorphism found for k={k}"
    return Ps


# ---------------------------------------------------------------------------
# Bilinear triple builders (u, v, w) over GF(2)^k
# ---------------------------------------------------------------------------
def verify_triples(triples: list[tuple[int, int, int]], k: int, mul_fn) -> None:
    for i in range(k):
        for j in range(k):
            ei, ej = 1 << i, 1 << j
            got = 0
            for u, v, w in triples:
                if (u & ei) and (v & ej):
                    got ^= w
            exp = mul_fn(ei, ej)
            assert got == exp, f"Triple mismatch at ({i},{j}): got={got}, exp={exp}"


def make_subfield_mul_from_triples(triples: list[tuple[int, int, int]]):
    def mul(x: int, y: int) -> int:
        res = 0
        for u, v, w in triples:
            if (bin(u & x).count("1") & 1) and (bin(v & y).count("1") & 1):
                res ^= w
        return res
    return mul


def find_one_from_mul(k: int, mul_fn) -> int:
    for x in range(1, 1 << k):
        if all(mul_fn(x, 1 << j) == (1 << j) for j in range(k)):
            return x
    raise ValueError("Identity not found")


def karatsuba_double_extensions(sub_triples: list[tuple[int, int, int]], sub_k: int):
    """Yield (gamma, triples, mul_fn, one) for every irreducible y^2 + y + gamma."""
    mul_sub = make_subfield_mul_from_triples(sub_triples)
    one_sub = find_one_from_mul(sub_k, mul_sub)
    for gamma in range(1, 1 << sub_k):
        if any((mul_sub(x, x) ^ x ^ gamma) == 0 for x in range(1 << sub_k)):
            continue
        gmat = np.zeros((sub_k, sub_k), dtype=np.uint8)
        for j in range(sub_k):
            col = mul_sub(gamma, 1 << j)
            for r in range(sub_k):
                gmat[r, j] = (col >> r) & 1
        triples = []
        for u, v, w in sub_triples:
            triples.append((u, v, w | (w << sub_k)))
            triples.append((u << sub_k, v << sub_k, mat_vec_gf2(gmat, w)))
            triples.append((u | (u << sub_k), v | (v << sub_k), w << sub_k))
        mul_ext = make_subfield_mul_from_triples(triples)
        verify_triples(triples, 2 * sub_k, mul_ext)
        assert_is_field(2 * sub_k, mul_ext, one_sub)
        yield gamma, triples, mul_ext, one_sub


F4_MUL = [
    [0, 0, 0, 0],
    [0, 1, 2, 3],
    [0, 2, 3, 1],
    [0, 3, 1, 2],
]
F4_INV = {1: 1, 2: 3, 3: 2}
F4_TRIPLES = [(1, 1, 3), (2, 2, 1), (3, 3, 2)]


def f4_mat_inv(M: list[list[int]]) -> list[list[int]]:
    n = len(M)
    A = [row[:] + [1 if i == j else 0 for j in range(n)] for i, row in enumerate(M)]
    for col in range(n):
        piv = next(r for r in range(col, n) if A[r][col] != 0)
        A[col], A[piv] = A[piv], A[col]
        inv_p = F4_INV[A[col][col]]
        A[col] = [F4_MUL[x][inv_p] for x in A[col]]
        for r in range(n):
            if r != col and A[r][col] != 0:
                fac = A[r][col]
                A[r] = [A[r][j] ^ F4_MUL[fac][A[col][j]] for j in range(2 * n)]
    return [row[n:] for row in A]


def build_p1_f4_candidates():
    """F_{2^6} = F_4[x] / (x^3 + alpha) via 5 points of P^1(F_4): 15 CCZs (105T raw)."""
    E_f4 = [
        [1, 0, 0],
        [1, 1, 1],
        [1, 2, 3],
        [1, 3, 2],
        [0, 0, 1],
    ]
    V_f4 = [
        [1, 0, 0, 0, 0],
        [1, 1, 1, 1, 1],
        [1, 2, 3, 1, 2],
        [1, 3, 2, 1, 3],
        [0, 0, 0, 0, 1],
    ]
    V_inv = f4_mat_inv(V_f4)

    def f4_scalar_to_f2(s: int) -> np.ndarray:
        c0, c1 = F4_MUL[s][1], F4_MUL[s][2]
        return np.array([[c0 & 1, c1 & 1], [(c0 >> 1) & 1, (c1 >> 1) & 1]], dtype=np.uint8)

    E_f2 = np.zeros((10, 6), dtype=np.uint8)
    for r in range(5):
        for c in range(3):
            E_f2[2 * r:2 * r + 2, 2 * c:2 * c + 2] = f4_scalar_to_f2(E_f4[r][c])

    for alpha_const in (2, 3):
        R_f4 = [
            [1, 0, 0, alpha_const, 0],
            [0, 1, 0, 0, alpha_const],
            [0, 0, 1, 0, 0],
        ]
        W_f4 = [[0] * 5 for _ in range(3)]
        for r in range(3):
            for c in range(5):
                acc = 0
                for t in range(5):
                    acc ^= F4_MUL[R_f4[r][t]][V_inv[t][c]]
                W_f4[r][c] = acc

        W_f2 = np.zeros((6, 10), dtype=np.uint8)
        for r in range(3):
            for c in range(5):
                W_f2[2 * r:2 * r + 2, 2 * c:2 * c + 2] = f4_scalar_to_f2(W_f4[r][c])

        triples = []
        for p in range(5):
            Ep = E_f2[2 * p:2 * p + 2, :]
            Wp = W_f2[:, 2 * p:2 * p + 2]
            for u, v, w in F4_TRIPLES:
                triples.append((mat_vec_gf2(Ep.T, u), mat_vec_gf2(Ep.T, v), mat_vec_gf2(Wp, w)))

        mul_fn = make_subfield_mul_from_triples(triples)
        verify_triples(triples, 6, mul_fn)
        assert_is_field(6, mul_fn, 1)
        yield f"P1_F4(x^3+{alpha_const})", triples, mul_fn, 1


def poly_karatsuba(n: int) -> list[tuple[int, int, int]]:
    if n == 1:
        return [(1, 1, 1)]
    if n == 2:
        return [(1, 1, 0b011), (2, 2, 0b110), (3, 3, 0b010)]
    if n == 3:
        return [
            (1, 1, 0b00111),
            (2, 2, 0b01110),
            (4, 4, 0b11100),
            (3, 3, 0b00010),
            (5, 5, 0b00100),
            (6, 6, 0b01000),
        ]
    lo = n // 2
    hi = n - lo
    p0 = poly_karatsuba(lo)
    p1 = poly_karatsuba(hi)
    p2 = poly_karatsuba(hi)
    mask_lo = (1 << lo) - 1
    out = []
    for u, v, w in p0:
        out.append((u, v, w ^ (w << lo)))
    for u, v, w in p1:
        out.append((u << lo, v << lo, (w << (2 * lo)) ^ (w << lo)))
    for u, v, w in p2:
        uf = (u & mask_lo) ^ (u << lo)
        vf = (v & mask_lo) ^ (v << lo)
        out.append((uf, vf, w << lo))
    return out


def poly_mod_gf2(a: int, b: int) -> int:
    db = b.bit_length() - 1
    while a.bit_length() - 1 >= db:
        a ^= b << (a.bit_length() - 1 - db)
    return a


def is_irred_gf2(f: int, k: int) -> bool:
    if (f & 1) == 0:
        return False
    for d in range(1, k // 2 + 1):
        for g in range((1 << d) + 1, 1 << (d + 1), 2):
            if poly_mod_gf2(f, g) == 0:
                return False
    return True


def build_poly_karatsuba_candidates(k: int):
    base = poly_karatsuba(k)
    for mid in range(1, 1 << (k - 1)):
        f = (1 << k) | (mid << 1) | 1
        if not is_irred_gf2(f, k):
            continue
        R = np.zeros((k, 2 * k - 1), dtype=np.uint8)
        for deg in range(2 * k - 1):
            rem = poly_mod_gf2(1 << deg, f)
            for r in range(k):
                R[r, deg] = (rem >> r) & 1
        triples = [(u, v, mat_vec_gf2(R, w)) for u, v, w in base]
        mul_fn = make_subfield_mul_from_triples(triples)
        verify_triples(triples, k, mul_fn)
        assert_is_field(k, mul_fn, 1)
        yield f"Karatsuba_{len(base)}(poly={bin(f)})", triples, mul_fn, 1


def generate_alt_candidates(k: int):
    if k == 4:
        for g2, t4, m4, o4 in karatsuba_double_extensions(F4_TRIPLES, 2):
            yield f"TowerKaratsuba_9(g={g2})", t4, m4, o4
    elif k == 6:
        yield from build_p1_f4_candidates()
    elif k == 8:
        for g2, t4, m4, o4 in karatsuba_double_extensions(F4_TRIPLES, 2):
            for g4, t8, m8, o8 in karatsuba_double_extensions(t4, 4):
                yield f"TowerKaratsuba_27(g2={g2},g4={g4})", t8, m8, o8
            break
    else:
        yield from build_poly_karatsuba_candidates(k)


# ---------------------------------------------------------------------------
# Phase polynomial builder & QASM emitter
# ---------------------------------------------------------------------------
def triples_to_phase_poly(triples, A, B, C, M_a, M_b, M_c, n: int) -> dict[int, int]:
    poly: dict[int, int] = defaultdict(int)
    for u, v, w in triples:
        up = mat_vec_gf2(M_a.T, u)
        vp = mat_vec_gf2(M_b.T, v)
        wp = mat_vec_gf2(M_c.T, w)

        x = y = z = 0
        for i, q in enumerate(A):
            if (up >> i) & 1:
                x |= (1 << q)
        for i, q in enumerate(B):
            if (vp >> i) & 1:
                y |= (1 << q)
        for i, q in enumerate(C):
            if (wp >> i) & 1:
                z |= (1 << q)

        poly[x] = (poly[x] + 1) & 7
        poly[y] = (poly[y] + 1) & 7
        poly[z] = (poly[z] + 1) & 7
        poly[x ^ y] = (poly[x ^ y] + 7) & 7
        poly[x ^ z] = (poly[x ^ z] + 7) & 7
        poly[y ^ z] = (poly[y ^ z] + 7) & 7
        poly[x ^ y ^ z] = (poly[x ^ y ^ z] + 1) & 7

    return {mask: coeff for mask, coeff in poly.items() if mask != 0 and coeff != 0}


def emit_global_seed_qasm(
    poly: dict[int, int],
    C: list[int],
    n: int,
    out_path: Path,
    L: np.ndarray,
    out0: int,
) -> int:
    phase_gates = {
        1: ["t"],
        2: ["s"],
        3: ["s", "t"],
        4: ["z"],
        5: ["z", "t"],
        6: ["sdg"],
        7: ["tdg"],
    }
    lines = ["OPENQASM 2.0;", 'include "qelib1.inc";', f"qreg q[{n}];"]
    for qc in C:
        lines.append(f"h q[{qc}];")

    t_count = 0
    items = sorted(poly.items(), key=lambda kv: (kv[1] & 1, kv[0].bit_count(), kv[0]))
    for mask, coeff in items:
        if coeff & 1:
            t_count += 1
        qs = [q for q in range(n) if (mask >> q) & 1]
        piv = qs[-1]
        for ctrl in qs[:-1]:
            lines.append(f"cx q[{ctrl}],q[{piv}];")
        for gname in phase_gates[coeff]:
            lines.append(f"{gname} q[{piv}];")
        for ctrl in reversed(qs[:-1]):
            lines.append(f"cx q[{ctrl}],q[{piv}];")

    for qc in C:
        lines.append(f"h q[{qc}];")

    cnot_ops = synthesize_cnot_matrix(L)
    for ctrl, tgt in cnot_ops:
        lines.append(f"cx q[{ctrl}],q[{tgt}];")
    for b in bits_of(out0):
        lines.append(f"x q[{b}];")

    out_path.write_text("\n".join(lines) + "\n")
    return t_count


def verify_seed_vs_orig(c_orig: zx.Circuit, c_seed: zx.Circuit, k: int, A, B, C, n: int) -> tuple[float, float]:
    rng = np.random.default_rng(12345 + k)
    test_states = [0, (1 << n) - 1]
    for q in range(n):
        test_states.append(1 << q)
    for i in range(k):
        test_states.append((1 << A[i]) | (1 << B[(i + 1) % k]))
        test_states.append((1 << A[i]) | (1 << C[i]))
    for _ in range(32):
        test_states.append(int(rng.integers(0, 1 << n)))

    overlaps = []
    phases = []
    for s in test_states:
        v1 = sparse_sim(c_orig, s)
        v2 = sparse_sim(c_seed, s)
        keys = set(v1.keys()) | set(v2.keys())
        dot = sum(v1.get(m, 0.0).conjugate() * v2.get(m, 0.0) for m in keys)
        overlaps.append(abs(dot))
        phases.append(float(np.angle(dot)))

    min_ov = min(overlaps)
    max_pd = max(abs(float(np.angle(np.exp(1j * (p - phases[0]))))) for p in phases)
    assert min_ov > 1.0 - 1e-10 and max_pd < 1e-10, f"VERIFY FAIL: min_ov={min_ov}, max_pd={max_pd}"
    return min_ov, max_pd


def main() -> None:
    manifest = {}
    print(f"{'Circuit':<12} | {'Orig':>4} | {'OldBest':>7} | {'RawCCZ':>11} | {'SeedT':>5} | {'DeltaOld':>8} | {'Method':<34} | Verify", flush=True)
    print("-" * 116, flush=True)

    for k in (4, 5, 6, 7, 8):
        t0 = time.time()
        name = f"gf2^{k}_mult"
        orig_path = ORIG_DIR / f"{name}.qasm"
        c_orig = zx.Circuit.load(str(orig_path)).to_basic_gates()
        n = c_orig.qubits
        orig_t = c_orig.tcount()

        A, B, C, T, Sb, Sa, mul_A, mul_norm, one_A, L, out0, _ = extract_gf2_mult(c_orig, k, label=name)

        best_entry = None
        for method, triples, mul_alt, one_B in generate_alt_candidates(k):
            Ps = find_all_isomorphisms(k, mul_norm, one_A, mul_alt, one_B)
            for p_idx, P in enumerate(Ps):
                M_a = mat_mul_gf2(P, Sb)
                M_b = mat_mul_gf2(P, Sa)
                M_c = mat_inv_gf2(P).T.copy()
                poly = triples_to_phase_poly(triples, A, B, C, M_a, M_b, M_c, n)
                seed_t = sum(1 for c in poly.values() if c & 1)
                if best_entry is None or seed_t < best_entry[0]:
                    best_entry = (seed_t, len(triples), f"{method}[p{p_idx}]", poly)

        assert best_entry is not None
        seed_t, raw_ccz, method, poly = best_entry
        out_path = SEED_DIR / f"{name}_seed.qasm"
        emitted_t = emit_global_seed_qasm(poly, C, n, out_path, L, out0)
        assert emitted_t == seed_t

        c_seed = zx.Circuit.load(str(out_path)).to_basic_gates()
        assert c_seed.tcount() == seed_t
        min_ov, max_pd = verify_seed_vs_orig(c_orig, c_seed, k, A, B, C, n)
        elapsed = time.time() - t0
        delta = seed_t - OLD_BEST[name]
        manifest[name] = {
            "k": k,
            "q": n,
            "orig_t": orig_t,
            "old_best_t": OLD_BEST[name],
            "raw_ccz": raw_ccz,
            "raw_t": 7 * raw_ccz,
            "seed_t": seed_t,
            "delta_vs_old_best": delta,
            "method": method,
            "seed_path": str(out_path),
            "fits_bits256": seed_t <= 254,
            "verify": f"EXACT_SPARSE({min_ov:.15f}, pd={max_pd:.1e})",
            "elapsed_s": round(elapsed, 2),
        }
        print(
            f"{name:<12} | {orig_t:>4} | {OLD_BEST[name]:>7} | {raw_ccz:>3}({7*raw_ccz:>3}T) | "
            f"{seed_t:>5} | {delta:>+8} | {method:<34} | PASS ({elapsed:.1f}s)",
            flush=True,
        )

    (SEED_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print("\nSaved manifest to results/global_seeds/manifest.json", flush=True)


if __name__ == "__main__":
    main()
