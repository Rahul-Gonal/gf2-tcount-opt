import argparse
import concurrent.futures
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
import pyzx as zx

WORK = Path("/kaggle/working/op-T-imize")
sys.path.insert(0, str(WORK))
import export_rm_tunnel_inputs as exp

OUT_DIR = WORK / "results" / "rm_tunnel"
WIN_DIR = OUT_DIR / "winners"
WIN_DIR.mkdir(parents=True, exist_ok=True)
ZIP_BASE = Path("/kaggle/working/op-T-imize_rm_tunnel_results")

WAVES = [
    (4096, 50000,  0.0, 0.00, 80, 0,  0),
    (4096, 50000,  1.2, 0.04, 70, 2,  8),
    (4096, 60000,  1.8, 0.04, 60, 2, 10),
    (4096, 60000,  2.5, 0.05, 50, 4, 12),
    (4096, 80000,  3.2, 0.05, 45, 4, 14),
    (4096, 80000,  1.5, 0.03, 75, 2,  8),
    (4096, 80000,  4.0, 0.06, 40, 6, 16),
    (4096, 90000,  0.0, 0.00, 85, 0,  0),
    (4096, 80000,  2.2, 0.04, 65, 4, 12),
    (4096, 100000, 1.4, 0.02, 70, 2,  8),
    (4096, 100000, 3.0, 0.05, 50, 4, 14),
    (4096, 100000, 0.0, 0.00, 80, 0,  0),
    (4096, 100000, 2.0, 0.03, 60, 4, 12),
    (4096, 100000, 3.6, 0.05, 40, 6, 16),
    (4096, 120000, 1.2, 0.02, 75, 2,  8),
    (4096, 120000, 0.0, 0.00, 85, 0,  0),
]

ORDER = ("gf2^4_mult", "gf2^5_mult", "gf2^6_mult", "gf2^7_mult", "gf2^8_mult")
MAX_S_PER_CIRCUIT = 900.0


def bundle_results() -> None:
    shutil.make_archive(str(ZIP_BASE), "zip", OUT_DIR)
    print(f"Bundled -> {ZIP_BASE}.zip", flush=True)


def run_wave_dual_gpu(
    name: str, wave_idx: int, in_txt: Path,
    nt: int, st: int, ts: float, te: float, bp: int, max_up: int, slack: int,
    sig_ref: tuple[int, int, int], r: int, base_seed: int = 42
) -> tuple[int, list[int]]:
    out0 = OUT_DIR / f"{name}_w{wave_idx}_gpu0.txt"
    out1 = OUT_DIR / f"{name}_w{wave_idx}_gpu1.txt"
    seed_base = base_seed + wave_idx * 100003

    def launch(gpu_id: int, out_path: Path, seed_off: int):
        cmd = [
            str(WORK / "cuda_rm_tunnel"),
            str(in_txt),
            str(out_path),
            str(gpu_id),
            str(nt),
            str(st),
            str(seed_base + seed_off),
            str(ts),
            str(te),
            str(bp),
            str(max_up),
            str(slack),
        ]
        return subprocess.run(cmd, capture_output=True, text=True, check=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        f0 = ex.submit(launch, 0, out0, 1009)
        f1 = ex.submit(launch, 1, out1, 7919)
        r0, r1 = f0.result(), f1.result()
    print("  " + r0.stdout.strip(), flush=True)
    print("  " + r1.stdout.strip(), flush=True)

    best_m = None
    best_vecs = None
    for cand in (out0, out1):
        vals = list(map(int, cand.read_text().split()))
        cr, cm, cvecs = vals[0], vals[1], vals[2:]
        assert cr == r, f"r mismatch in {cand}"
        assert 0 not in cvecs, f"Zero vector leaked into {cand}!"
        assert len(cvecs) == len(set(cvecs)), f"Duplicate vector leaked into {cand}!"
        assert exp.exact_sig_mod2(cvecs, r) == sig_ref, f"SIGNATURE MISMATCH in {cand}!"
        if best_m is None or cm < best_m:
            best_m = cm
            best_vecs = cvecs
    assert best_m is not None and best_vecs is not None
    return best_m, best_vecs


def main() -> None:
    parser = argparse.ArgumentParser(description="Dual-T4 RM(r-4, r) v3 tunneling runner.")
    parser.add_argument(
        "--seed",
        type=int,
        default=int(os.environ.get("RM_TUNNEL_BASE_SEED", "42")),
        help="Base RNG seed (or set RM_TUNNEL_BASE_SEED; default: 42).",
    )
    args = parser.parse_args()
    summary: dict[str, dict] = {}
    try:
        for name in ORDER:
            meta_path = OUT_DIR / f"{name}_meta.json"
            in_txt = OUT_DIR / f"{name}_input.txt"
            if not meta_path.exists() or not in_txt.exists():
                print(f"[SKIP] {name}: missing exported input/meta", flush=True)
                continue

            meta = json.loads(meta_path.read_text())
            r = int(meta["r"])
            init_vecs = list(meta["odd_vecs"])
            init_m = len(init_vecs)
            outside_t = int(meta["outside_t"])
            orig_poly = {int(k): int(v) for k, v in meta["orig_poly"].items()}
            sig_ref = exp.exact_sig_mod2(init_vecs, r)

            c_base = zx.Circuit.load(meta["winner_qasm"]).to_basic_gates()
            c_orig = zx.Circuit.load(meta["orig_qasm"]).to_basic_gates()

            best_m = init_m
            best_vecs = list(init_vecs)
            cur_in = OUT_DIR / f"{name}_cur.txt"
            cur_in.write_text(f"{r} {best_m}\n" + " ".join(map(str, best_vecs)) + "\n")
            best_qasm_path = meta["winner_qasm"]
            verify_status = "UNCHANGED"

            print(
                f"\n=== RM(r-4, r) v3 Dual-T4 Tunneling: {name} "
                f"(view={meta.get('view_name', '?')}, total={meta['total_t']}T, "
                f"core r={r}, m={init_m}, outside={outside_t}T) ===",
                flush=True,
            )
            t0 = time.time()
            for w_idx, (nt, st, ts, te, bp, max_up, slack) in enumerate(WAVES, start=1):
                if time.time() - t0 > MAX_S_PER_CIRCUIT:
                    print(f"  [TIME CAP] {name} hit {MAX_S_PER_CIRCUIT:.0f}s", flush=True)
                    break
                wt0 = time.time()
                print(
                    f"  Wave {w_idx}/{len(WAVES)} (cur_m={best_m}, n={nt}x2, steps={st}, "
                    f"T={ts}->{te}, bias={bp}%, up<={max_up}, slack={slack}):",
                    flush=True,
                )
                cm, cvecs = run_wave_dual_gpu(
                    name, w_idx, cur_in, nt, st, ts, te, bp, max_up, slack, sig_ref, r,
                    base_seed=args.seed,
                )
                dt = time.time() - wt0
                if cm < best_m:
                    old_m = best_m
                    best_m = cm
                    best_vecs = cvecs
                    cur_in.write_text(f"{r} {best_m}\n" + " ".join(map(str, best_vecs)) + "\n")

                    c_new = exp.build_spliced_circuit(
                        c_base, meta["block_start"], meta["block_end"],
                        orig_poly, meta["l_end"], meta["x_end"], best_vecs
                    )
                    new_total_t = c_new.tcount()
                    assert new_total_t == best_m + outside_t
                    n_rand = 12 if r <= 18 else (6 if r <= 21 else 4)
                    ver = exp.verify_circuits_sparse(c_orig, c_new, r, n_rand=n_rand, seed=42 + w_idx)
                    out_qasm = WIN_DIR / f"{name}_rm4_{new_total_t}T.qasm"
                    best_link = WIN_DIR / f"{name}_rm4_best.qasm"
                    out_qasm.write_text(c_new.to_qasm())
                    best_link.write_text(c_new.to_qasm())
                    best_qasm_path = str(best_link)
                    verify_status = ver
                    print(
                        f"  *** NEW BEST {name}: core {old_m} -> {best_m} "
                        f"(total {new_total_t}T, saved {init_m - best_m}T) | {ver} ({dt:.1f}s) ***",
                        flush=True,
                    )
                else:
                    print(f"  [hold] core={best_m} ({dt:.1f}s)", flush=True)

            summary[name] = {
                "r": r,
                "view": meta.get("view_name", "?"),
                "orig_total_t": meta["total_t"],
                "outside_t": outside_t,
                "init_m": init_m,
                "best_m": best_m,
                "new_total_t": best_m + outside_t,
                "saved_t": init_m - best_m,
                "verify": verify_status,
                "best_qasm": best_qasm_path,
                "elapsed_s": round(time.time() - t0, 1),
            }
            (OUT_DIR / "rm_tunnel_summary.json").write_text(json.dumps(summary, indent=2))
            bundle_results()

        print("\n=== RM(r-4, r) v3 Dual-T4 Tunneling Summary ===", flush=True)
        for name in ORDER:
            if name in summary:
                s = summary[name]
                print(
                    f"{name:<11} | view={s['view']:<20} | {s['orig_total_t']:>3}T -> {s['new_total_t']:>3}T "
                    f"(saved {s['saved_t']:>2}T) | core {s['init_m']:>3}->{s['best_m']:>3} | "
                    f"{s['verify']} | {s['elapsed_s']:.1f}s",
                    flush=True,
                )
    finally:
        bundle_results()


if __name__ == "__main__":
    main()
