# gf2-tcount-opt

T-gate count optimization for reversible quantum arithmetic circuits — specifically `GF(2^k)` finite-field multipliers (`k = 4..8`) — combining global algebraic bilinear seeding, wall-free Reed–Muller `RM(r-4, r)` 4-flat dual-GPU CUDA tunneling, exact subspace SAT checks, independent sparse statevector verification, and formal path-sum equivalence verification via `feynver` (`meamy/feynman`).

Repository: [`https://github.com/Rahul-Gonal/gf2-tcount-opt`](https://github.com/Rahul-Gonal/gf2-tcount-opt)

## Headline Results

All promoted circuits live in [`results/final_qasm/`](results/final_qasm/) and are re-verified from disk via [`scripts/verify_final.py`](scripts/verify_final.py) and formally checked for exact path-sum equivalence via [`scripts/qasm_to_qc_and_verify.py`](scripts/qasm_to_qc_and_verify.py) (`feynver` from `meamy/feynman`).

| Circuit | Qubits | Orig T | QuiZX T | Pre-Seed LNS T | Final T | Cut vs Orig | Cut vs QuiZX | Verify Status | QASM |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| `gf2^4_mult` | 12 | 112 | 68 | 43 | **39** | -65.2% | -42.6% | `SPARSE_PASS(22)` + `FEYNVER_PASS` | `results/final_qasm/gf2^4_mult_39T.qasm` |
| `gf2^5_mult` | 15 | 175 | 115 | 87 | **57** | -67.4% | -50.4% | `SPARSE_PASS(22)` + `FEYNVER_PASS` | `results/final_qasm/gf2^5_mult_57T.qasm` |
| `gf2^6_mult` | 18 | 252 | 150 | 115 | **71** | -71.8% | -52.7% | `SPARSE_PASS(22)` + `FEYNVER_PASS` | `results/final_qasm/gf2^6_mult_71T.qasm` |
| `gf2^7_mult` | 21 | 343 | 217 | 163 | **100** | -70.8% | -53.9% | `SPARSE_PASS(22)` + `FEYNVER_PASS` | `results/final_qasm/gf2^7_mult_100T.qasm` |
| `gf2^8_mult` | 24 | 448 | 264 | 218 | **114** | -74.6% | -56.8% | `SPARSE_PASS(22)` + `FEYNVER_PASS` | `results/final_qasm/gf2^8_mult_114T.qasm` |
| **Total (`gf2^4..8_mult`)** | — | **1,330** | **814** | **626** | **381** | **-71.4%** | **-53.2%** | `ALL SPARSE_PASS(22) + FEYNVER_PASS` | **-39.1% vs pre-seed LNS** |
| `qcla_mod_7` | 26 | 413 | 237 | — | **214** | -48.2% | -9.7% | `SV_PASS_C128(2)` + `FEYNVER_TIMEOUT(300s)`* | `results/final_qasm/qcla_mod_7_214T.qasm` |

*\* All five `gf2^4..8_mult` circuits pass strict exact formal path-sum equivalence via `feynver` (`0.028s`–`0.762s`, exact equality including global phase; report in [`results/logs/feynver_report.json`](results/logs/feynver_report.json)). `qcla_mod_7` (26q) exceeds the sparse statevector cap (`support 131072 > 65536`) and times out in `feynver` at `300s`; it preserves the prior `SV_PASS_C128(2)` verification result. All `gf2^4..8_mult` circuits are wall-free (`0T` stranded outside the single Hadamard-free core phase block; `0` Hadamard gates between the first and last T-gate).*

![T-Count Comparison Across Benchmarks](docs/t_count_comparison.png)

Full machine-readable leaderboard: [`results/final_leaderboard.csv`](results/final_leaderboard.csv) · [`results/final_leaderboard.md`](results/final_leaderboard.md).

## Interactive Demo Notebook

Open or re-run [`demo.ipynb`](demo.ipynb) (offline-safe, CPU-only, runs in <10 seconds) for the results table, comparison chart (`docs/t_count_comparison.png`), live wall-free + sparse statevector verification, and an optional PennyLane `op-T-mize` dataset snippet.

## Why This Matters

In fault-tolerant quantum computers, Clifford gates (`H`, `S`, `CNOT`, `CZ`, `X`, `Z`) are relatively inexpensive to protect, while **T-gates** dominate magic-state distillation overhead. Reducing T-counts in reversible arithmetic subroutines directly lowers end-to-end fault-tolerant resource costs.

## Optimization Pipeline

1. **Global Algebraic Bilinear Seeding** (`kaggle/build_global_seeds.py`) — replaces schoolbook Toffoli decompositions with lower-rank bilinear constructions over `GF(2^k)` (`TowerKaratsuba_27`, `P1_F4`, `Karatsuba`) to escape schoolbook local minima (`results/logs/manifest.json`).
2. **Wall-Free `RM(r-4, r)` 4-Flat Dual-T4 CUDA Tunneling** (`kaggle/cuda_rm_tunnel.cu`, `kaggle/export_rm_tunnel_inputs.py`, `kaggle/run_rm_tunnel_*.py`) — warp-parallel 32-candidate evaluation, `u1`-pair mining, `0 ∈ V` linear 4-flats, and simulated annealing tunneling keeping `0T` outside Hadamard walls (`results/logs/rm_tunnel_summary.json`, `v4_summary.json`, `v5_deep78_summary.json`).
3. **CryptoMiniSat Exact Subspace-LNS** (`kaggle/phase3_cms_subspace_lns.py`) — mines dense `d <= 8` subspaces and encodes exact degree `<= 3` mod-2 parity preservation + Sinz cardinality constraints to probe for higher-weight reductions (`gf2^4_mult` held at `39T`).
4. **CPU Parallel LNS & Sparse Statevector Verification** — `lns_block_solver.cpp` (`Sig2368` supporting `r <= 24`, `Bits256` supporting `m <= 254`, 8-thread parallel restarts with exact mod-8 `MultiLinearPoly` splicing) plus `scripts/verify_final.py` checking exact overlap (`min_overlap > 1 - 1e-10`) and global phase consistency (`max_phase_diff < 1e-10`).

## Reproducibility & Random Seeds

- **`scripts/verify_final.py` and `demo.ipynb` are strictly deterministic** (fixed seed `VERIFY_SEED = 20261225`, checking 6 deterministic + 16 random computational basis states).
- The archived winning `.qasm` files (`39T / 57T / 71T / 100T / 114T`) were discovered during **wall-clock-seeded exploratory Kaggle GPU runs**.
- All Kaggle runner scripts (`kaggle/run_rm_tunnel_t4x2.py`, `kaggle/run_rm_tunnel_v4_t4x2.py`, `kaggle/run_rm_tunnel_v5_deep78.py`, `kaggle/phase3_cms_subspace_lns.py`) now accept `--seed` (or `RM_TUNNEL_BASE_SEED` / `CMS_BASE_SEED`) and **default to a fixed base seed** (`42` for RM tunneling, `20261225` for CMS) for reproducible re-runs.

## Build & Reproduce

### Setup Python Environment
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# For the exact full environment snapshot:
# pip install -r requirements-freeze.txt
```

### Run Independent Final Verification & Demo Notebook
```bash
python scripts/verify_final.py
# Formal path-sum equivalence verification (requires feynver from meamy/feynman):
python scripts/qasm_to_qc_and_verify.py
jupyter nbconvert --to notebook --execute --inplace demo.ipynb
```

### Build CPU Parallel LNS Solver (`r <= 24`, `m <= 254`)
```bash
g++ -std=c++23 -O3 -Wall -Wextra -pthread lns_block_solver.cpp -o lns_block_solver
# On macOS with Apple Clang:
clang++ -std=c++23 -O3 -Wall -Wextra -pthread lns_block_solver.cpp -o lns_block_solver
```

### Build GPU CUDA `RM(r-4, r)` Solver (on NVIDIA T4 / `sm_75`)
```bash
nvcc -O3 -arch=sm_75 kaggle/cuda_rm_tunnel.cu -o cuda_rm_tunnel
```

### Run Local CPU LNS Campaign (Resumable)
```bash
python full_campaign.py
```

## Repository Guide

### Core Pipeline & Verification

| Path | Purpose |
|---|---|
| `scripts/verify_final.py` | Independent deterministic sparse statevector verifier (`max_support=65536`) and wall-free `HAD_between_Ts` helper. |
| `scripts/qasm_to_qc_and_verify.py` | Exports QASM pairs to `.qc` with uniform labels (`q0..q{n-1}`) and runs formal path-sum equivalence via `feynver` (`meamy/feynman`). |
| `demo.ipynb` | Executed PennyLane Community Demo notebook (table, comparison chart, live verification, caveats). |
| `lns_block_solver.cpp` | Parallel C++23 LNS + TODD phase-polynomial optimizer (`Sig2368`, `Bits256`, up to 8 threads). |
| `full_campaign.py` | Resumable, checkpointed, RAM-guarded CPU campaign driver across all benchmarks. |
| `apply_lns_gf2_4.py` | Greedy Hadamard-commuted block decomposition, mod-8 `MultiLinearPoly` splicing, and CNOT restoration helpers. |
| `scale_batch.py` | Iterative QuiZX, adjoint, and `phase_block_optimize` helpers plus NumPy statevector routines. |
| `extract_zx_blocks.py` | Extracts maximal Hadamard-commuted and ZX phase-gadget blocks for solver input. |
| `attack_gf2_6_lns.py` | Block parity deduplication helper (`_dedup_cols`) and earlier `r <= 15` LNS driver. |
| `push_gf2_mult.py` | Temporary slot-directory wrapper helpers (`_dummy_block`, `quizx_simp_extract`) for `lns_block_solver`. |
| `opt_v3.py` | Iterative fixpoint QuiZX / `teleport_reduce` / `phase_block_optimize` pass. |
| `requirements.txt` | Exact pinned runtime, plotting, and notebook dependencies (plus optional tool comments). |
| `requirements-freeze.txt` | Full `.venv` `pip freeze` snapshot for exact reproducibility. |
| `.gitignore` | Excludes `.venv/`, compiled binaries, archives, `results/archive/`, `datasets/`, and wave dumps. |
| `LICENSE` | MIT License covering original code and optimized outputs in this repository. |

### Kaggle GPU / SAT Drivers (`kaggle/`)

| Path | Purpose |
|---|---|
| `kaggle/build_global_seeds.py` | Builds algebraic bilinear `GF(2^k)` seeds (`Karatsuba`, `TowerKaratsuba_27`, `P1_F4`). |
| `kaggle/export_rm_tunnel_inputs.py` | Extracts core phase blocks (`xmask`-aware), checks mod-2 deg ≤ 3 signatures, splices, and sparse-verifies. |
| `kaggle/export_v4_inputs.py` | Exports wall-free and continuation inputs for the v4 dual-T4 CUDA tunneling sweep. |
| `kaggle/cuda_rm_tunnel.cu` | Warp-parallel CUDA `RM(r-4, r)` 4-flat SA tunneling kernel (`u1`-pair mining, `0 ∈ V`, 3-phase hash update). |
| `kaggle/run_rm_tunnel_t4x2.py` | Dual-T4 runner for v3 `RM(r-4, r)` tunneling waves (`--seed` / `RM_TUNNEL_BASE_SEED`). |
| `kaggle/run_rm_tunnel_v4_t4x2.py` | Dual-T4 runner for v4 wall-free vs. continuation sweeps (`--seed` / `RM_TUNNEL_BASE_SEED`). |
| `kaggle/run_rm_tunnel_v5_deep78.py` | Extended 24-wave dual-T4 deep sweep targeting `gf2^7_mult` and `gf2^8_mult` (`--seed` / `RM_TUNNEL_BASE_SEED`). |
| `kaggle/run_global_seed_lns_safe.py` | Checkpointed Kaggle CPU LNS campaign starting from algebraic global seeds. |
| `kaggle/phase3_cms_subspace_lns.py` | CryptoMiniSat exact subspace-LNS driver (`d <= 8`, Sinz cardinality encoding, `--seed` / `CMS_BASE_SEED`). |

### Results, Benchmarks & Documentation

| Path | Purpose |
|---|---|
| `circuits/qasm/`, `circuits/qasm3/`, `circuits/qc/` | Reference benchmark circuits (baseline `.qasm` arithmetic circuits from PennyLane's `op-T-mize` dataset). |
| `results/final_qasm/` | Promoted canonical best verified `.qasm` files (`39T`, `57T`, `71T`, `100T`, `114T`, `214T`). |
| `results/logs/` | Preserved JSON summaries (`manifest.json`, `kaggle_seed_checkpoint.json`, `rm_tunnel_summary.json`, `v4_summary.json`, `v5_deep78_summary.json`, `feynver_report.json`). |
| `results/final_leaderboard.csv`, `results/final_leaderboard.md` | Regenerated final benchmark leaderboard in CSV and Markdown. |
| `results/*.csv` | Historical local run tables (`baseline.csv`, `benchmark_v2.csv`, `opt_v3.csv`, `opt_v4.csv`, `scale_batch.csv`). |
| `docs/t_count_comparison.png` | Publication-clean grouped bar chart generated by `demo.ipynb`. |

### Legacy / Intermediate Experiment Scripts

| Script(s) | Purpose |
|---|---|
| `baseline.py`, `benchmark_v2.py`, `opt_v4_blocks.py` | Early PyZX/QuiZX benchmarking passes and block-sliced optimization experiments. |
| `apply_zx_improvements.py`, `extract_via_teleport.py`, `verify_and_extract.py` | Earlier ZX graph-block extraction, teleportation, and splicing prototypes. |
| `block_solver.cpp`, `run_block_solver.py`, `run_lns_solver.py` | Earlier single-threaded C++ block solver and Python build/run wrappers. |
| `attack_gf2_5.py`, `attack_gf2_6_r18.py`, `attack_gf2_7_r21.py`, `attack_gf2_8_r24.py`, `attack_gf2_8_u256.py` | Incremental rank/width scaling drivers (`r <= 13 -> 18 -> 21 -> 24`, `u128 -> Bits256`). |
| `push_gf2_5_deep.py`, `push_gf2_5_r15.py`, `push_gf2_6_r18.py`, `push_gf2_7_and_audit_8.py`, `push_gf2_8_r24.py`, `push_qcla.py`, `run_lns_gf2_5_core.py` | Single-benchmark iterative deepening, block auditing, and Round-2 LNS scripts. |

## Citation

If you use the baseline benchmark circuits from PennyLane Datasets, please cite **`op-T-mize`**:

```bibtex
@misc{Kottmann2024_op-T-mize,
  author       = {Kottmann, Korbinian},
  title        = {T-gate optimization (op-T-mize)},
  year         = {2024},
  howpublished = {PennyLane Datasets},
  url          = {https://pennylane.ai/datasets/op-t-mize},
  note         = {Updated 2026-04-22; CC BY-SA 4.0}
}
```

## License & Attribution

- **Original code, notebooks, scripts, and optimized `.qasm` outputs** in `gf2-tcount-opt` are released under the **MIT License** ([`LICENSE`](LICENSE)).
- **Baseline benchmark `.qasm` circuits** under `circuits/qasm/` originate from PennyLane's **`op-T-mize`** dataset ([`https://pennylane.ai/datasets/op-t-mize`](https://pennylane.ai/datasets/op-t-mize), updated 2026-04-22, citation key `Kottmann2024_op-T-mize`), licensed under **CC BY-SA 4.0**.
