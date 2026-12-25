"""CryptoMiniSat exact subspace-LNS driver for GF(2^k) phase-polynomial cores.

Mines dense d-dimensional affine/linear subspaces (d <= 8) and checks whether
an XOR + Sinz cardinality SAT encoding admits a strictly smaller parity subset
with identical degree <= 3 mod-2 signature.
"""

import argparse, json, math, os, random, shutil, subprocess, sys, tempfile, time
from collections import defaultdict
from pathlib import Path
import numpy as np
import pyzx as zx
from pyzx.circuit.gates import CNOT, CZ, NOT, S, T, Z

WORK = Path("/kaggle/working/op-T-imize")
os.chdir(WORK)
sys.path.insert(0, str(WORK))

ORIG_DIR = WORK / "circuits" / "qasm"
QASM_DIR = WORK / "results" / "verified_zx_qasm"
OUT_DIR = WORK / "results" / "phase3_cms"
WIN_DIR = OUT_DIR / "winners"
WIN_DIR.mkdir(parents=True, exist_ok=True)
ZIP_BASE = Path("/kaggle/working/op-T-imize_phase3_cms_results")

try:
    import pycryptosat
    HAS_PYCMS = True
except Exception:
    HAS_PYCMS = False

try:
    import full_campaign as fc
except Exception:
    fc = None


def exact_sig_mod2(vecs: list[int], r: int) -> tuple[int, int, int]:
    lin = quad = cub = 0
    rr = r * r
    for y in vecs:
        lin ^= y
        bits = [i for i in range(r) if (y >> i) & 1]
        nb = len(bits)
        for a in range(nb):
            ba, ba_r, ba_rr = bits[a], bits[a] * r, bits[a] * rr
            for b in range(a + 1, nb):
                bb = bits[b]
                quad ^= 1 << (ba_r + bb)
                bc0 = ba_rr + bb * r
                for c in range(b + 1, nb):
                    cub ^= 1 << (bc0 + bits[c])
    return lin, quad, cub


def build_echelon_basis(vecs: list[int], max_dim: int) -> list[int]:
    basis: list[int] = []
    for x in vecs:
        for b in basis:
            if (x ^ b) < x:
                x ^= b
        if x:
            basis.append(x)
            basis.sort(reverse=True)
            if len(basis) == max_dim:
                break
    return basis


def project_to_basis(y: int, basis: list[int]) -> int | None:
    c = 0
    rem = y
    for a, b in enumerate(basis):
        piv = b.bit_length() - 1
        if (rem >> piv) & 1:
            rem ^= b
            c |= 1 << a
    return c if rem == 0 else None


def lift_from_basis(c: int, basis: list[int]) -> int:
    y = 0
    for a, b in enumerate(basis):
        if (c >> a) & 1:
            y ^= b
    return y


def sinz_at_most_k_clauses(n_vars: int, k: int, next_var: int) -> tuple[list[list[int]], int]:
    """Sinz sequential counter encoding sum(x_1..x_n) <= k using O(n*k) CNF clauses."""
    clauses: list[list[int]] = []
    if k <= 0:
        for i in range(1, n_vars + 1):
            clauses.append([-i])
        return clauses, next_var
    if k >= n_vars:
        return clauses, next_var

    def s(i: int, j: int) -> int:
        return next_var + (i - 1) * k + (j - 1)

    end_var = next_var + (n_vars - 1) * k
    clauses.append([-1, s(1, 1)])
    for j in range(2, k + 1):
        clauses.append([-s(1, j)])

    for i in range(2, n_vars):
        clauses.append([-i, s(i, 1)])
        clauses.append([-s(i - 1, 1), s(i, 1)])
        for j in range(2, k + 1):
            clauses.append([-i, -s(i - 1, j - 1), s(i, j)])
            clauses.append([-s(i - 1, j), s(i, j)])
        clauses.append([-i, -s(i - 1, k)])

    clauses.append([-n_vars, -s(n_vars - 1, k)])
    return clauses, end_var


def solve_subspace_cms(coords_sub: list[int], d: int, target_k: int, timeout_s: float = 4.0) -> list[int] | None:
    n_cands = (1 << d) - 1
    xor_rows: list[tuple[list[int], int]] = []
    for a in range(d):
        rhs = 0
        for c in coords_sub:
            rhs ^= (c >> a) & 1
        lits = [c for c in range(1, n_cands + 1) if (c >> a) & 1]
        xor_rows.append((lits, rhs))
    for a in range(d):
        for b in range(a + 1, d):
            mask = (1 << a) | (1 << b)
            rhs = 0
            for c in coords_sub:
                if (c & mask) == mask:
                    rhs ^= 1
            lits = [c for c in range(1, n_cands + 1) if (c & mask) == mask]
            xor_rows.append((lits, rhs))
    for a in range(d):
        for b in range(a + 1, d):
            for e in range(b + 1, d):
                mask = (1 << a) | (1 << b) | (1 << e)
                rhs = 0
                for c in coords_sub:
                    if (c & mask) == mask:
                        rhs ^= 1
                lits = [c for c in range(1, n_cands + 1) if (c & mask) == mask]
                xor_rows.append((lits, rhs))

    clauses, end_var = sinz_at_most_k_clauses(n_cands, target_k, n_cands + 1)

    if HAS_PYCMS:
        solver = pycryptosat.Solver(threads=2, time_limit=timeout_s)
        for lits, rhs in xor_rows:
            solver.add_xor_clause(lits, bool(rhs))
        for cl in clauses:
            solver.add_clause(cl)
        sat, sol = solver.solve()
        if sat is True and sol is not None:
            return [c for c in range(1, n_cands + 1) if sol[c]]
        return None

    lines = [f"p cnf {end_var - 1} {len(clauses) + len(xor_rows)}"]
    for lits, rhs in xor_rows:
        if not lits:
            if rhs:
                return None
            continue
        first = lits[0] if rhs else -lits[0]
        rest = " ".join(map(str, lits[1:]))
        lines.append(f"x {first} {rest} 0" if rest else f"x {first} 0")
    for cl in clauses:
        lines.append(" ".join(map(str, cl)) + " 0")

    with tempfile.NamedTemporaryFile("w", suffix=".cnf", delete=False) as tf:
        tf.write("\n".join(lines) + "\n")
        cnf_path = tf.name
    try:
        proc = subprocess.run(
            ["cryptominisat5", "--verb=0", f"--maxtime={timeout_s}", cnf_path],
            capture_output=True, text=True, timeout=timeout_s + 5.0
        )
        if "s SATISFIABLE" not in proc.stdout:
            return None
        chosen = []
        for line in proc.stdout.splitlines():
            if line.startswith("v "):
                for tok in line.split()[1:]:
                    v = int(tok)
                    if 1 <= v <= n_cands:
                        chosen.append(v)
        return chosen
    except subprocess.TimeoutExpired:
        return None
    finally:
        try:
            os.unlink(cnf_path)
        except OSError:
            pass


def synthesize_cnot_matrix(L_rows: list[int], n: int) -> list[tuple[int, int]]:
    A = np.zeros((n, n), dtype=np.uint8)
    for r in range(n):
        for c in range(n):
            A[r, c] = (L_rows[r] >> c) & 1
    ops = []
    for col in range(n):
        piv = next(r for r in range(col, n) if A[r, col])
        if piv != col:
            A[[col, piv]] = A[[piv, col]]
            ops.extend([(col, piv), (piv, col), (col, piv)])
        for r in range(n):
            if r != col and A[r, col]:
                A[r] ^= A[col]
                ops.append((col, r))
    ops.reverse()
    return ops


def compute_residual_clifford(orig_poly: dict[int, int], new_odd_vecs: list[int], r: int):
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
        if not d:
            continue
        bits = [q for q in range(r) if (m >> q) & 1]
        for a in range(len(bits)):
            ba = bits[a]
            lin[ba] = (lin[ba] + d) & 7
            for b in range(a + 1, len(bits)):
                bb = bits[b]
                quad[(ba, bb)] = (quad[(ba, bb)] - 2 * d) & 7
                for c in range(b + 1, len(bits)):
                    cub[(ba, bb, bits[c])] = (cub[(ba, bb, bits[c])] + 4 * d) & 7
    assert all((v & 1) == 0 for v in lin) and all((v & 3) == 0 for v in quad.values()) and all(v == 0 for v in cub.values())
    return lin, sorted(k for k, v in quad.items() if v == 4)


def build_spliced(c_base: zx.Circuit, meta: dict, new_odd: list[int]) -> zx.Circuit:
    n = c_base.qubits
    orig_poly = {int(k): int(v) for k, v in meta["orig_poly"].items()}
    lin, cz_pairs = compute_residual_clifford(orig_poly, new_odd, n)
    gates = []
    for m in sorted(new_odd):
        qs = [q for q in range(n) if (m >> q) & 1]
        piv = qs[-1]
        for ctrl in qs[:-1]:
            gates.append(CNOT(ctrl, piv))
        gates.append(T(piv, adjoint=False))
        for ctrl in reversed(qs[:-1]):
            gates.append(CNOT(ctrl, piv))
    for q, val in enumerate(lin):
        if val == 2: gates.append(S(q, adjoint=False))
        elif val == 4: gates.append(Z(q))
        elif val == 6: gates.append(S(q, adjoint=True))
    for a, b in cz_pairs:
        gates.append(CZ(a, b))
    for ctrl, tgt in synthesize_cnot_matrix(meta["l_end"], n):
        gates.append(CNOT(ctrl, tgt))
    for q, bit in enumerate(meta["x_end"]):
        if bit:
            gates.append(NOT(q))
    c_new = zx.Circuit(n)
    c_new.gates = list(c_base.gates[:meta["block_start"]]) + gates + list(c_base.gates[meta["block_end"]:])
    return c_new


def extract_largest_block(c: zx.Circuit) -> dict:
    n = c.qubits
    wires = [1 << q for q in range(n)]
    xmask = [0] * n
    cur: dict[int, int] = {}
    start_idx = 0
    best = None

    def flush(end_idx: int):
        nonlocal cur, wires, xmask, best
        odd = sorted(m for m, coeff in cur.items() if m != 0 and (coeff & 1))
        if odd and (best is None or len(odd) > len(best["odd_vecs"])):
            best = {
                "r": n, "block_start": start_idx, "block_end": end_idx, "odd_vecs": odd,
                "orig_poly": {str(m): (v & 7) for m, v in cur.items() if m != 0 and (v & 7)},
                "l_end": list(wires), "x_end": list(xmask),
            }
        cur = {}
        wires = [1 << q for q in range(n)]
        xmask = [0] * n

    def add_ph(q: int, k: int):
        m = wires[q]
        if m:
            eff = (-k if xmask[q] else k) & 7
            if eff:
                cur[m] = (cur.get(m, 0) + eff) & 7

    for idx, g in enumerate(c.gates):
        nm = type(g).__name__
        if nm == "CNOT":
            wires[g.target] ^= wires[g.control]
            xmask[g.target] ^= xmask[g.control]
        elif nm == "SWAP":
            wires[g.control], wires[g.target] = wires[g.target], wires[g.control]
            xmask[g.control], xmask[g.target] = xmask[g.target], xmask[g.control]
        elif nm == "NOT":
            xmask[g.target] ^= 1
        elif nm == "T": add_ph(g.target, 7 if g.adjoint else 1)
        elif nm == "S": add_ph(g.target, 6 if g.adjoint else 2)
        elif nm == "Z": add_ph(g.target, 4)
        elif nm == "CZ":
            wa, wb, ca, cb = wires[g.control], wires[g.target], xmask[g.control], xmask[g.target]
            if wa: cur[wa] = (cur.get(wa, 0) + 2 + 4 * cb) & 7
            if wb: cur[wb] = (cur.get(wb, 0) + 2 + 4 * ca) & 7
            if wa ^ wb: cur[wa ^ wb] = (cur.get(wa ^ wb, 0) + 6) & 7
        elif nm == "ZPhase":
            kf = float(g.phase) * 4.0
            ki = int(round(kf))
            if abs(kf - ki) < 1e-9:
                if ki & 7: add_ph(g.target, ki & 7)
            else:
                flush(idx); start_idx = idx + 1
        else:
            flush(idx); start_idx = idx + 1
    flush(len(c.gates))
    assert best is not None
    return best


def mine_dense_subspace(Y: list[int], d: int, rng: random.Random) -> tuple[list[int], list[int], list[int]]:
    Y_set = set(Y)
    m = len(Y)
    best_cand = None

    for _ in range(18):
        if rng.random() < 0.7:
            a, b = rng.sample(Y, 2)
            u1 = a ^ b
            pairs = [y for y in Y if (y ^ u1) in Y_set and y < (y ^ u1)]
            seeds = [u1]
            rng.shuffle(pairs)
            for p in pairs[:d]:
                seeds.append(p)
            if len(seeds) < d:
                seeds.extend(rng.sample(Y, min(m, d)))
        else:
            seeds = rng.sample(Y, min(m, d))
        basis = build_echelon_basis(seeds, d)
        if len(basis) != d:
            continue
        in_w = []
        coords = []
        for y in Y:
            c = project_to_basis(y, basis)
            if c is not None:
                in_w.append(y)
                coords.append(c)
        if best_cand is None or len(in_w) > len(best_cand[1]):
            best_cand = (basis, in_w, coords)

    assert best_cand is not None
    return best_cand


def run_cms_lns(name: str, qasm_path: Path, budget_s: float, base_seed: int = 20261225) -> dict:
    c_raw = zx.Circuit.load(str(qasm_path)).to_basic_gates()
    views = [("raw", c_raw)]
    if fc is not None:
        try:
            for vn, cv in fc._extract_views(c_raw):
                if isinstance(cv, zx.Circuit):
                    views.append((str(vn), cv.to_basic_gates()))
        except Exception:
            pass
    best_view = max(((len(extract_largest_block(cv)["odd_vecs"]), -cv.tcount(), vn, cv) for vn, cv in views), key=lambda x: (x[0], x[1]))
    _, _, vn, c_view = best_view
    meta = extract_largest_block(c_view)
    r = meta["r"]
    Y = list(meta["odd_vecs"])
    init_m = len(Y)
    outside_t = c_view.tcount() - init_m
    sig_ref = exact_sig_mod2(Y, r)

    rng = random.Random(base_seed + r)
    t0 = time.time()
    queries = 0
    hits = 0
    seen_bases: set[tuple[int, ...]] = set()
    print(f"\n=== Phase 3 CryptoMiniSat Subspace-LNS: {name} (src={qasm_path.name}, view={vn}, total={c_view.tcount()}T, core={init_m}, out={outside_t}T) ===", flush=True)

    dim_schedule = [(6, 9, 2.0), (7, 11, 4.0), (8, 13, 8.0)]
    while time.time() - t0 < budget_s:
        d, min_s, to_s = dim_schedule[queries % len(dim_schedule)]
        if d >= r:
            d = r - 1
        basis, in_w, coords = mine_dense_subspace(Y, d, rng)
        bkey = tuple(basis)
        if bkey in seen_bases or len(in_w) < min_s:
            queries += 1
            continue
        seen_bases.add(bkey)
        queries += 1

        sol_coords = solve_subspace_cms(coords, d, len(in_w) - 1, timeout_s=to_s)
        if sol_coords is not None and len(sol_coords) < len(in_w):
            new_sub = [lift_from_basis(c, basis) for c in sol_coords]
            in_w_set = set(in_w)
            Y_cand = [y for y in Y if y not in in_w_set] + new_sub
            cnt: dict[int, int] = defaultdict(int)
            for y in Y_cand:
                if y:
                    cnt[y] ^= 1
            Y_clean = sorted(y for y, p in cnt.items() if p)
            assert exact_sig_mod2(Y_clean, r) == sig_ref, "Signature mismatch after CMS splice!"
            if len(Y_clean) < len(Y):
                old_m = len(Y)
                Y = Y_clean
                hits += 1
                seen_bases.clear()
                c_new = build_spliced(c_view, meta, Y)
                tot = c_new.tcount()
                out_q = WIN_DIR / f"{name}_cms_{tot}T.qasm"
                out_q.write_text(c_new.to_qasm())
                print(f"  *** CMS HIT #{hits} (d={d}, sub {len(in_w)}->{len(sol_coords)}): core {old_m}->{len(Y)} (total {tot}T, q={queries}, {time.time()-t0:.1f}s) ***", flush=True)

    return {
        "name": name, "src": qasm_path.name, "init_total": c_view.tcount(),
        "final_total": len(Y) + outside_t, "core_init": init_m, "core_best": len(Y),
        "saved_t": init_m - len(Y), "queries": queries, "hits": hits,
        "elapsed_s": round(time.time() - t0, 1),
    }


def main():
    parser = argparse.ArgumentParser(description="CryptoMiniSat subspace-LNS driver.")
    parser.add_argument(
        "--seed",
        type=int,
        default=int(os.environ.get("CMS_BASE_SEED", "20261225")),
        help="Base RNG seed (or set CMS_BASE_SEED; default: 20261225).",
    )
    args = parser.parse_args()
    budgets = {
        "gf2^4_mult": 600.0,
        "gf2^5_mult": 900.0,
        "gf2^6_mult": 1200.0,
        "gf2^7_mult": 1200.0,
        "gf2^8_mult": 1200.0,
    }
    summary = {}
    try:
        for name, b_s in budgets.items():
            cands = [p for p in QASM_DIR.glob(f"{name}*.qasm") if not p.name.endswith("_seed.qasm")]
            if not cands:
                print(f"[SKIP] {name}: no qasm in {QASM_DIR}")
                continue
            best_p = min(cands, key=lambda p: zx.Circuit.load(str(p)).to_basic_gates().tcount())
            summary[name] = run_cms_lns(name, best_p, b_s, base_seed=args.seed)
            (OUT_DIR / "cms_summary.json").write_text(json.dumps(summary, indent=2))
            shutil.make_archive(str(ZIP_BASE), "zip", OUT_DIR)

        print("\n=== Phase 3 CryptoMiniSat Summary ===", flush=True)
        for name, s in summary.items():
            print(f"{name:<11} | {s['init_total']:>3}T -> {s['final_total']:>3}T (saved {s['saved_t']:>2}T) | hits={s['hits']} queries={s['queries']} | {s['elapsed_s']:.1f}s", flush=True)
    finally:
        shutil.make_archive(str(ZIP_BASE), "zip", OUT_DIR)


if __name__ == "__main__":
    main()
