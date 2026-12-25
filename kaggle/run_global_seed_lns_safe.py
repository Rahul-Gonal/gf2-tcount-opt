import json
import os
import shutil
import sys
import time
from pathlib import Path

WORK = Path("/kaggle/working/op-T-imize")
os.chdir(WORK)
sys.path.insert(0, str(WORK))

import full_campaign as fc

ORIG_DIR = WORK / "circuits" / "qasm"
SEED_DIR = WORK / "results" / "global_seeds"
OUT_DIR = WORK / "results" / "kaggle_seed_winners"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CKPT_PATH = WORK / "results" / "kaggle_seed_checkpoint.json"
ZIP_BASE = Path("/kaggle/working/op-T-imize_seed_results")

MAX_WALL_S = 10.5 * 3600.0
ORDER = ("gf2^8_mult", "gf2^7_mult", "gf2^6_mult", "gf2^5_mult")

BUDGETS = {
    "gf2^8_mult": (1200.0, 240.0, 60.0, 6),
    "gf2^7_mult": (900.0,  180.0, 45.0, 5),
    "gf2^6_mult": (600.0,  120.0, 45.0, 4),
    "gf2^5_mult": (300.0,   90.0, 30.0, 4),
}


def save_ckpt(ckpt: dict) -> None:
    CKPT_PATH.write_text(json.dumps(ckpt, indent=2))


def bundle_outputs() -> None:
    staging = Path("/kaggle/working/_seed_export")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=True)
    for rel in ("results/global_seeds", "results/kaggle_seed_winners"):
        src = WORK / rel
        if src.exists():
            shutil.copytree(src, staging / Path(rel).name)
    if CKPT_PATH.exists():
        shutil.copy2(CKPT_PATH, staging / CKPT_PATH.name)
    shutil.make_archive(str(ZIP_BASE), "zip", staging)
    shutil.rmtree(staging)
    print(f"Bundled results to {ZIP_BASE}.zip", flush=True)


def main() -> None:
    run_start = time.time()
    manifest_path = SEED_DIR / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing {manifest_path} — run build_global_seeds.py first.")
    manifest = json.loads(manifest_path.read_text())
    ckpt = json.loads(CKPT_PATH.read_text()) if CKPT_PATH.exists() else {}

    try:
        for name in ORDER:
            m = manifest[name]
            best_file = OUT_DIR / f"{name}_global_opt.qasm"
            existing = ckpt.get(name, {})

            if existing.get("status") == "DONE" and Path(existing.get("best_path", best_file)).exists():
                print(f"[SKIP] {name} already DONE at {existing.get('final_t')}T", flush=True)
                continue

            if not m["fits_bits256"]:
                print(f"[SKIP] {name} seed_t={m['seed_t']} > 254 (OUT_OF_BOUNDS)", flush=True)
                continue

            core_s, med_s, small_s, max_outer = BUDGETS[name]
            orig_path = ORIG_DIR / f"{name}.qasm"

            if existing.get("status") == "IN_PROGRESS" and Path(existing.get("best_path", "")).exists():
                cur_path = Path(existing["best_path"])
                cur_t = int(existing["final_t"])
                start_round = int(existing.get("last_round", 0)) + 1
                traj = list(existing.get("trajectory", [cur_t]))
            else:
                cur_path = Path(m["seed_path"])
                cur_t = int(m["seed_t"])
                start_round = 1
                traj = [cur_t]

            print(
                f"\n=== Per-Round Global Seed LNS: {name} "
                f"(old={m['old_best_t']}T, cur={cur_t}T, start_r={start_round}, core={core_s:.0f}s) ===",
                flush=True,
            )
            t_start = time.time()
            last_verify = existing.get("verify", "SEED_EXACT_SPARSE")
            last_entry = existing.get("entry", {})
            time_stopped = False

            for rnd in range(start_round, max_outer + 1):
                elapsed_total = time.time() - run_start
                if elapsed_total + core_s + 900.0 > MAX_WALL_S:
                    print(
                        f"  [TIME CAP] {elapsed_total/3600:.2f}h elapsed; stopping before next round "
                        f"to commit outputs cleanly.",
                        flush=True,
                    )
                    time_stopped = True
                    break

                round_out = OUT_DIR / f"{name}_r{rnd}.qasm"
                cfg = fc.TargetConfig(
                    stage=1,
                    name=name,
                    orig_path=orig_path,
                    start_path=cur_path,
                    prev_best_t=cur_t,
                    max_rounds=1,
                    patience=1,
                    core_budget_s=core_s,
                    medium_budget_s=med_s,
                    small_budget_s=small_s,
                    medium_min_m=24,
                    fallback_best_path=str(cur_path),
                    out_qasm=round_out,
                )
                rt0 = time.time()
                print(f"\n  >>> {name} Outer Round {rnd}/{max_outer} (start={cur_t}T) <<<", flush=True)
                entry, oob = fc.run_benchmark(cfg)
                r_elapsed = round(time.time() - rt0, 1)

                new_t = int(entry.get("final_t", cur_t))
                verify_str = str(entry.get("verify", ""))
                new_path = Path(entry.get("best_path", str(cur_path)))

                improved = (
                    new_t < cur_t
                    and new_path.exists()
                    and (verify_str.startswith("SV_PASS") or verify_str.startswith("EXACT"))
                )

                if improved:
                    if new_path.resolve() != best_file.resolve():
                        shutil.copy2(new_path, best_file)
                    cur_t = new_t
                    cur_path = best_file
                    traj.append(cur_t)
                    last_verify = verify_str
                    last_entry = entry
                    ckpt[name] = {
                        "status": "IN_PROGRESS",
                        "old_best_t": m["old_best_t"],
                        "seed_t": m["seed_t"],
                        "final_t": cur_t,
                        "delta_vs_old_best": cur_t - m["old_best_t"],
                        "delta_vs_seed": cur_t - m["seed_t"],
                        "best_path": str(best_file),
                        "last_round": rnd,
                        "trajectory": traj,
                        "verify": last_verify,
                        "entry": last_entry,
                        "oob_count": len(oob),
                    }
                    save_ckpt(ckpt)
                    bundle_outputs()
                    print(
                        f"  [ROUND SAVED] {name} r{rnd}: {cur_t}T ({verify_str}, {r_elapsed:.1f}s) -> {best_file}",
                        flush=True,
                    )
                else:
                    print(
                        f"  [CONVERGED] {name} r{rnd}: held at {cur_t}T "
                        f"(verify={verify_str}, {r_elapsed:.1f}s); stopping.",
                        flush=True,
                    )
                    break

            ckpt[name] = {
                "status": "IN_PROGRESS" if time_stopped else "DONE",
                "old_best_t": m["old_best_t"],
                "seed_t": m["seed_t"],
                "final_t": cur_t,
                "delta_vs_old_best": cur_t - m["old_best_t"],
                "delta_vs_seed": cur_t - m["seed_t"],
                "best_path": str(cur_path),
                "last_round": len(traj) - 1,
                "trajectory": traj,
                "verify": last_verify,
                "elapsed_s": round(time.time() - t_start, 1),
                "entry": last_entry,
            }
            save_ckpt(ckpt)
            print(
                f"[{'PAUSED' if time_stopped else 'DONE'}] {name}: traj={' -> '.join(map(str, traj))} "
                f"(vs seed: {cur_t - m['seed_t']:+d}T, vs old: {cur_t - m['old_best_t']:+d}T)",
                flush=True,
            )
            if time_stopped:
                break

        print("\n=== Global Seed LNS Safe Summary ===", flush=True)
        for name in ("gf2^5_mult", "gf2^6_mult", "gf2^7_mult", "gf2^8_mult"):
            if name in ckpt:
                r = ckpt[name]
                print(
                    f"{name:<12} | status={r['status']:<11} | old={r['old_best_t']:>3}T | "
                    f"seed={r['seed_t']:>3}T | final={r['final_t']:>3}T "
                    f"(vs old: {r['delta_vs_old_best']:+d}T) | verify={r['verify']} | path={r['best_path']}",
                    flush=True,
                )
    finally:
        bundle_outputs()


if __name__ == "__main__":
    main()
