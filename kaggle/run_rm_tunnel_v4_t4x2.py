import argparse, concurrent.futures, json, os, shutil, subprocess, sys, time
from pathlib import Path
import pyzx as zx

WORK = Path("/kaggle/working/op-T-imize")
sys.path.insert(0, str(WORK))
import export_rm_tunnel_inputs as exp

OUT_DIR = WORK / "results" / "rm_tunnel_v4"
WIN_DIR = OUT_DIR / "winners"
WIN_DIR.mkdir(parents=True, exist_ok=True)
ZIP_BASE = Path("/kaggle/working/op-T-imize_rm_v4_results")

WAVES_WALLFREE = [
    (4096,  60000, 0.0, 0.00, 80, 0,  0),
    (4096,  80000, 1.5, 0.03, 75, 2, 10),
    (4096, 100000, 2.5, 0.04, 65, 4, 16),
    (4096, 100000, 3.8, 0.04, 55, 6, 20),
    (4096, 120000, 5.0, 0.05, 45, 8, 24),
    (4096, 120000, 2.2, 0.03, 70, 4, 14),
    (4096, 140000, 4.2, 0.04, 50, 6, 20),
    (4096, 140000, 1.6, 0.02, 75, 2, 10),
    (4096, 160000, 3.5, 0.04, 60, 6, 18),
    (4096, 160000, 0.0, 0.00, 85, 0,  0),
]

WAVES_CONT = [
    (4096,  80000, 2.4, 0.04, 65, 4, 14),
    (4096, 100000, 3.8, 0.04, 55, 6, 20),
    (4096, 120000, 5.0, 0.05, 45, 8, 24),
    (4096, 120000, 2.0, 0.03, 70, 4, 12),
    (4096, 140000, 4.5, 0.04, 50, 6, 22),
    (4096, 140000, 1.4, 0.02, 75, 2,  8),
    (4096, 160000, 3.2, 0.03, 60, 6, 18),
    (4096, 160000, 0.0, 0.00, 85, 0,  0),
]

TAGS = [
    "gf2^8_mult__wallfree", "gf2^8_mult__bestcont",
    "gf2^7_mult__wallfree", "gf2^7_mult__bestcont",
    "gf2^6_mult__wallfree", "gf2^6_mult__bestcont",
    "gf2^5_mult__wallfree", "gf2^5_mult__bestcont",
    "gf2^4_mult__wallfree", "gf2^4_mult__bestcont",
]

def run_wave(tag, w_idx, in_txt, params, sig_ref, r, base_seed=42):
    nt, st, ts, te, bp, max_up, slack = params
    out0 = OUT_DIR / f"{tag}_w{w_idx}_g0.txt"
    out1 = OUT_DIR / f"{tag}_w{w_idx}_g1.txt"
    sb = base_seed + w_idx * 100003
    def launch(gid, outp, off):
        cmd = [str(WORK / "cuda_rm_tunnel"), str(in_txt), str(outp), str(gid),
               str(nt), str(st), str(sb + off), str(ts), str(te), str(bp), str(max_up), str(slack)]
        return subprocess.run(cmd, capture_output=True, text=True, check=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        f0, f1 = ex.submit(launch, 0, out0, 1009), ex.submit(launch, 1, out1, 7919)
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

def main():
    parser = argparse.ArgumentParser(description="Dual-T4 RM(r-4, r) v4 tunneling runner.")
    parser.add_argument(
        "--seed",
        type=int,
        default=int(os.environ.get("RM_TUNNEL_BASE_SEED", "42")),
        help="Base RNG seed (or set RM_TUNNEL_BASE_SEED; default: 42).",
    )
    args = parser.parse_args()
    summary = {}
    try:
        for tag in TAGS:
            mp = OUT_DIR / f"{tag}_meta.json"
            if not mp.exists():
                continue
            meta = json.loads(mp.read_text())
            name, r = meta["name"], int(meta["r"])
            init_vecs = list(meta["odd_vecs"])
            best_m, best_vecs = len(init_vecs), list(init_vecs)
            outside_t = int(meta["outside_t"])
            orig_poly = {int(k): int(v) for k, v in meta["orig_poly"].items()}
            sig_ref = exp.exact_sig_mod2(init_vecs, r)
            c_base = zx.Circuit.load(meta["winner_qasm"]).to_basic_gates()
            c_orig = zx.Circuit.load(meta["orig_qasm"]).to_basic_gates()

            cur_in = OUT_DIR / f"{tag}_cur.txt"
            cur_in.write_text(f"{r} {best_m}\n" + " ".join(map(str, best_vecs)) + "\n")
            waves = WAVES_WALLFREE if tag.endswith("__wallfree") else WAVES_CONT
            ver = "UNCHANGED"
            print(f"\n=== {tag} (total={meta['total_t']}T, core={best_m}, outside={outside_t}T) ===", flush=True)
            t0 = time.time()
            for wi, p in enumerate(waves, 1):
                cm, cv = run_wave(tag, wi, cur_in, p, sig_ref, r, base_seed=args.seed)
                if cm < best_m:
                    old_m, best_m, best_vecs = best_m, cm, cv
                    cur_in.write_text(f"{r} {best_m}\n" + " ".join(map(str, best_vecs)) + "\n")
                    c_new = exp.build_spliced_circuit(
                        c_base, meta["block_start"], meta["block_end"],
                        orig_poly, meta["l_end"], meta["x_end"], best_vecs
                    )
                    tot = c_new.tcount()
                    ver = exp.verify_circuits_sparse(c_orig, c_new, r, n_rand=8 if r <= 18 else 4, seed=42 + wi)
                    out_q = WIN_DIR / f"{tag}_{tot}T.qasm"
                    out_q.write_text(c_new.to_qasm())
                    print(f"  *** NEW BEST {tag}: {old_m}->{best_m} (total {tot}T) | {ver} ***", flush=True)
            summary[tag] = {
                "name": name, "init_total": meta["total_t"], "final_total": best_m + outside_t,
                "core_init": len(init_vecs), "core_best": best_m, "outside_t": outside_t,
                "verify": ver, "elapsed_s": round(time.time() - t0, 1),
            }
            (OUT_DIR / "v4_summary.json").write_text(json.dumps(summary, indent=2))
            shutil.make_archive(str(ZIP_BASE), "zip", OUT_DIR)

        print("\n=== Phase 2 v4 Summary ===", flush=True)
        for tag, s in summary.items():
            print(f"{tag:<22} | {s['init_total']:>3}T -> {s['final_total']:>3}T | core {s['core_init']:>3}->{s['core_best']:>3} (out={s['outside_t']:>2}T) | {s['verify']}", flush=True)
    finally:
        shutil.make_archive(str(ZIP_BASE), "zip", OUT_DIR)

if __name__ == "__main__":
    main()
