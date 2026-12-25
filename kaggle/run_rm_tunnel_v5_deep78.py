import argparse
import concurrent.futures
import glob
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path
import pyzx as zx

WORK = Path("/kaggle/working/op-T-imize")
os.chdir(WORK)
sys.path.insert(0, str(WORK))
import export_rm_tunnel_inputs as exp

ORIG_DIR = WORK / "circuits" / "qasm"
V4_WIN_DIR = WORK / "results" / "rm_tunnel_v4" / "winners"
OUT_DIR = WORK / "results" / "rm_tunnel_v5_deep78"
WIN_DIR = OUT_DIR / "winners"
WIN_DIR.mkdir(parents=True, exist_ok=True)
ZIP_BASE = Path("/kaggle/working/op-T-imize_rm_v5_deep78_results")

if not list(V4_WIN_DIR.glob("*__wallfree_*.qasm")):
    for zp in glob.glob("/kaggle/input/**/*v4*.zip", recursive=True) + glob.glob("/kaggle/input/**/*.zip", recursive=True):
        tmp = WORK / "results" / "_tmp_v5_ext"
        shutil.rmtree(tmp, ignore_errors=True)
        with zipfile.ZipFile(zp, "r") as zf:
            zf.extractall(tmp)
        for qf in tmp.rglob("*__wallfree_*.qasm"):
            V4_WIN_DIR.mkdir(parents=True, exist_ok=True)
            shutil.copy2(qf, V4_WIN_DIR / qf.name)
        shutil.rmtree(tmp, ignore_errors=True)

WAVES = [
    (8192, 150000, 0.0, 0.00, 85, 0,  0),
    (8192, 150000, 1.4, 0.02, 75, 2, 10),
    (8192, 180000, 2.2, 0.03, 65, 4, 14),
    (8192, 180000, 3.2, 0.04, 55, 6, 18),
    (8192, 200000, 4.5, 0.04, 50, 6, 22),
    (8192, 200000, 5.8, 0.05, 45, 8, 26),
    (8192, 200000, 6.5, 0.05, 40, 8, 28),
    (8192, 220000, 3.0, 0.03, 65, 4, 16),
    (8192, 220000, 1.8, 0.02, 75, 2, 10),
    (8192, 220000, 0.0, 0.00, 90, 0,  0),
    (8192, 250000, 4.0, 0.03, 55, 6, 20),
    (8192, 250000, 5.2, 0.04, 45, 8, 24),
    (8192, 250000, 2.6, 0.02, 65, 4, 14),
    (8192, 250000, 1.2, 0.01, 80, 2,  8),
    (8192, 250000, 6.0, 0.04, 40, 8, 28),
    (8192, 250000, 3.6, 0.03, 55, 6, 18),
    (8192, 280000, 2.0, 0.02, 70, 4, 12),
    (8192, 280000, 0.0, 0.00, 85, 0,  0),
    (8192, 300000, 4.8, 0.03, 50, 8, 24),
    (8192, 300000, 2.4, 0.02, 65, 4, 14),
    (8192, 300000, 1.5, 0.01, 75, 2, 10),
    (8192, 300000, 5.5, 0.03, 45, 8, 26),
    (8192, 300000, 1.8, 0.01, 75, 2,  8),
    (8192, 300000, 0.0, 0.00, 90, 0,  0),
]

TARGETS = ("gf2^8_mult", "gf2^7_mult")
MAX_S_PER_CIRCUIT = 2700.0


def find_best_wallfree(name: str) -> Path:
    cands = [
        p for p in (
            list(WIN_DIR.glob(f"{name}_*.qasm"))
            + list(V4_WIN_DIR.glob(f"{name}__wallfree_*.qasm"))
            + glob.glob(f"/kaggle/input/**/{name}__wallfree_*.qasm", recursive=True)
            + [WORK / "results" / "global_seeds" / f"{name}_seed.qasm"]
        )
    ]
    cands = [Path(p) for p in cands if Path(p).exists()]
    if not cands:
        raise FileNotFoundError(f"Could not find {name}__wallfree_*.qasm or {name}_seed.qasm")
    return min(cands, key=lambda p: zx.Circuit.load(str(p)).to_basic_gates().tcount())


def run_wave(name: str, w_idx: int, in_txt: Path, params: tuple, sig_ref: tuple, r: int, base_seed: int = 42):
    nt, st, ts, te, bp, max_up, slack = params
    out0 = OUT_DIR / f"{name}_w{w_idx}_g0.txt"
    out1 = OUT_DIR / f"{name}_w{w_idx}_g1.txt"
    sb = base_seed + w_idx * 100003

    def launch(gid: int, outp: Path, off: int):
        cmd = [
            str(WORK / "cuda_rm_tunnel"),
            str(in_txt), str(outp), str(gid),
            str(nt), str(st), str(sb + off),
            str(ts), str(te), str(bp), str(max_up), str(slack),
        ]
        return subprocess.run(cmd, capture_output=True, text=True, check=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        f0 = ex.submit(launch, 0, out0, 1009)
        f1 = ex.submit(launch, 1, out1, 7919)
        r0, r1 = f0.result(), f1.result()
    print("  " + r0.stdout.strip(), flush=True)
    print("  " + r1.stdout.strip(), flush=True)

    best_m, best_vecs = None, None
    for cand in (out0, out1):
        vals = list(map(int, cand.read_text().split()))
        cr, cm, cv = vals[0], vals[1], vals[2:]
        assert cr == r and 0 not in cv and len(cv) == len(set(cv))
        assert exp.exact_sig_mod2(cv, r) == sig_ref, f"SIG MISMATCH in {cand}"
        if best_m is None or cm < best_m:
            best_m, best_vecs = cm, cv
    return best_m, best_vecs


def main() -> None:
    parser = argparse.ArgumentParser(description="Dual-T4 RM(r-4, r) v5 deep runner (gf2^7/8).")
    parser.add_argument(
        "--seed",
        type=int,
        default=int(os.environ.get("RM_TUNNEL_BASE_SEED", "42")),
        help="Base RNG seed (or set RM_TUNNEL_BASE_SEED; default: 42).",
    )
    args = parser.parse_args()
    summary = {}
    try:
        for name in TARGETS:
            start_qasm = find_best_wallfree(name)
            c_base = zx.Circuit.load(str(start_qasm)).to_basic_gates()
            c_orig = zx.Circuit.load(str(ORIG_DIR / f"{name}.qasm")).to_basic_gates()
            meta = exp.extract_largest_phase_block(c_base)
            assert meta is not None, f"No phase block found in {start_qasm}"

            r = int(meta["r"])
            init_vecs = list(meta["odd_vecs"])
            best_m, best_vecs = len(init_vecs), list(init_vecs)
            outside_t = c_base.tcount() - best_m
            orig_poly = {int(k): int(v) for k, v in meta["orig_poly"].items()}
            sig_ref = exp.exact_sig_mod2(init_vecs, r)

            cur_in = OUT_DIR / f"{name}_cur.txt"
            cur_in.write_text(f"{r} {best_m}\n" + " ".join(map(str, best_vecs)) + "\n")
            ver = "UNCHANGED"

            print(
                f"\n=== Phase 2 v5 Deep78: {name} | src={start_qasm.name} "
                f"| total={c_base.tcount()}T | core={best_m} (out={outside_t}T) ===",
                flush=True,
            )
            t0 = time.time()
            for wi, p in enumerate(WAVES, 1):
                if time.time() - t0 > MAX_S_PER_CIRCUIT:
                    print(f"  [TIME CAP] {name} hit {MAX_S_PER_CIRCUIT:.0f}s", flush=True)
                    break
                wt0 = time.time()
                print(
                    f"  Wave {wi}/{len(WAVES)} (cur_m={best_m}, n={p[0]}x2, steps={p[1]}, "
                    f"T={p[2]}->{p[3]}, bias={p[4]}%, up<={p[5]}, slack={p[6]}):",
                    flush=True,
                )
                cm, cv = run_wave(name, wi, cur_in, p, sig_ref, r, base_seed=args.seed)
                dt = time.time() - wt0
                if cm < best_m:
                    old_m, best_m, best_vecs = best_m, cm, cv
                    cur_in.write_text(f"{r} {best_m}\n" + " ".join(map(str, best_vecs)) + "\n")
                    c_new = exp.build_spliced_circuit(
                        c_base, meta["block_start"], meta["block_end"],
                        orig_poly, meta["l_end"], meta["x_end"], best_vecs
                    )
                    tot = c_new.tcount()
                    ver = exp.verify_circuits_sparse(c_orig, c_new, r, n_rand=6 if r <= 21 else 4, seed=42 + wi)
                    (WIN_DIR / f"{name}_v5_{tot}T.qasm").write_text(c_new.to_qasm())
                    (WIN_DIR / f"{name}_v5_best.qasm").write_text(c_new.to_qasm())
                    shutil.make_archive(str(ZIP_BASE), "zip", OUT_DIR)
                    print(
                        f"  *** NEW BEST {name}: core {old_m} -> {best_m} "
                        f"(total {tot}T, saved {len(init_vecs)-best_m}T) | {ver} ({dt:.1f}s) ***",
                        flush=True,
                    )
                else:
                    print(f"  [hold] core={best_m} ({dt:.1f}s)", flush=True)

            summary[name] = {
                "src": start_qasm.name,
                "init_total": c_base.tcount(),
                "final_total": best_m + outside_t,
                "core_init": len(init_vecs),
                "core_best": best_m,
                "outside_t": outside_t,
                "saved_t": len(init_vecs) - best_m,
                "verify": ver,
                "elapsed_s": round(time.time() - t0, 1),
            }
            (OUT_DIR / "v5_deep78_summary.json").write_text(json.dumps(summary, indent=2))
            shutil.make_archive(str(ZIP_BASE), "zip", OUT_DIR)

        print("\n=== Phase 2 v5 Deep78 Summary ===", flush=True)
        for name, s in summary.items():
            print(
                f"{name:<11} | {s['init_total']:>3}T -> {s['final_total']:>3}T "
                f"(saved {s['saved_t']:>2}T) | core {s['core_init']:>3}->{s['core_best']:>3} "
                f"(out={s['outside_t']:>2}T) | {s['verify']} | {s['elapsed_s']:.1f}s",
                flush=True,
            )
    finally:
        shutil.make_archive(str(ZIP_BASE), "zip", OUT_DIR)


if __name__ == "__main__":
    main()
