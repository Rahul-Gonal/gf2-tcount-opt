# op-T-imize

T-gate count optimization for reversible quantum arithmetic circuits — specifically `GF(2^k)` finite-field multipliers (`k = 4..8`) — combining global algebraic bilinear seeding, wall-free Reed–Muller `RM(r-4, r)` 4-flat CUDA tunneling, exact subspace LNS, and sparse statevector verification.

## Headline Results

All promoted circuits live in [`results/final_qasm/`](results/final_qasm/) and are re-verified from disk via [`scripts/verify_final.py`](scripts/verify_final.py).

| Circuit | Qubits | Orig T | QuiZX T | Pre-Seed LNS T | Final T | Cut vs Orig | Cut vs QuiZX | Verify Status | QASM |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| `gf2^4_mult` | 12 | 112 | 68 | 43 | **39** | -65.2% | -42.6% | `SPARSE_PASS(22)` | `results/final_qasm/gf2^4_mult_39T.qasm` |
| `gf2^5_mult` | 15 | 175 | 115 | 87 | **57** | -67.4% | -50.4% | `SPARSE_PASS(22)` | `results/final_qasm/gf2^5_mult_57T.qasm` |
| `gf2^6_mult` | 18 | 252 | 150 | 115 | **71** | -71.8% | -52.7% | `SPARSE_PASS(22)` | `results/final_qasm/gf2^6_mult_71T.qasm` |
| `gf2^7_mult` | 21 | 343 | 217 | 163 | **100** | -70.8% | -53.9% | `SPARSE_PASS(22)` | `results/final_qasm/gf2^7_mult_100T.qasm` |
| `gf2^8_mult` | 24 | 448 | 264 | 218 | **114** | -74.6% | -56.8% | `SPARSE_PASS(22)` | `results/final_qasm/gf2^8_mult_114T.qasm` |
| **Total (`gf2^4..8_mult`)** | — | **1,330** | **814** | **626** | **381** | **-71.4%** | **-53.2%** | — | **-39.1% vs pre-seed LNS** |
| `qcla_mod_7` | 26 | 413 | 237 | — | **214** | -48.2% | -9.7% | `SV_PASS_C128(2)`* | `results/final_qasm/qcla_mod_7_214T.qasm` |

*\* `qcla_mod_7` (26q) exceeds the sparse statevector cap (`support 131072 > 65536`) and preserves the prior `SV_PASS_C128(2)` verification result. All `gf2^4..8_mult` circuits are wall-free (`0T` stranded outside the single Hadamard-free core phase block; `0` Hadamard gates between the first and last T-gate).*

Full machine-readable leaderboard: [`results/final_leaderboard.csv`](results/final_leaderboard.csv) · [`results/final_leaderboard.md`](results/final_leaderboard.md).


## Simplified review

Cutting **T-gate counts** in $\operatorname{GF}(2^k)$ quantum multiplication circuits (`k = 4` to `8`) using algebraic seeding, dual-GPU Reed–Muller tunneling, and exact verification.

## Why This Matters
In fault-tolerant quantum computers, Clifford gates (`H`, `S`, `CNOT`, `CZ`, `X`, `Z`) are relatively inexpensive to protect, while **T-gates** dominate hardware overhead. Shaving T-gates directly shrinks the cost of running arithmetic subroutines.

## Headline Results

| Circuit | Qubits | Original T | QuiZX T | **Final T** | Cut vs QuiZX | Cut vs Original | Verification |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `gf2^4_mult` | 12 | 112 | 68 | **39** | −42.6% | −65.2% | `SPARSE_PASS(22)` (`pd=1.33e-15`) |
| `gf2^5_mult` | 15 | 175 | 115 | **57** | −50.4% | −67.4% | `SPARSE_PASS(22)` (`pd=3.55e-15`) |
| `gf2^6_mult` | 18 | 252 | 150 | **71** | −52.7% | −71.8% | `SPARSE_PASS(22)` (`pd=4.88e-15`) |
| `gf2^7_mult` | 21 | 343 | 217 | **100** | −53.9% | −70.8% | `SPARSE_PASS(22)` (`pd=6.66e-15`) |
| `gf2^8_mult` | 24 | 448 | 264 | **114** | −56.8% | −74.6% | `SPARSE_PASS(22)` (`pd=8.88e-15`) |
| **Total (`gf2^4..8`)** | — | **1,330** | **814** | **381** | **−53.2%** | **−71.4%** | All wall-free (`0` Hadamards between Ts) |

Also included: `qcla_mod_7` (26q) reduced from `413T` (`237T` QuiZX) to **`214T`** (`SV_PASS_C128(2)`).

## How It Works (in 4 Steps)
1. **Algebraic Seeding:** Rewrites the multiplication tensor into lower-rank field representations (Karatsuba, Tower-Karatsuba, and $\mathbb{P}^1(\mathbb{F}_4)$) instead of optimizing schoolbook circuits from scratch (`1,330T → 437T` after CPU LNS).
2. **Wall-Free GPU Tunneling:** Runs warp-parallel simulated annealing on Kaggle dual Tesla T4 GPUs, flipping 4-dimensional affine subspaces (4-flats) in $\operatorname{RM}(r-4, r)$ while keeping `0` T-gates stranded outside Hadamard walls (`437T → 381T`).
3. **Subspace SAT Check:** Probes dense subspaces with CryptoMiniSat XOR+cardinality constraints to check for higher-weight reductions (`gf2^4_mult` held firm at `39T` across 1,022 queries for $d \le 8$).
4. **Independent Verification:** Checks every winning `.qasm` file against the original circuit using sparse statevector simulation (`max_support=65536`, overlap $> 1 - 10^{-10}$, phase drift $< 10^{-14}$).

## Quick Verification
```bash
pip install -r requirements.txt
python3 scripts/verify_final.py
```

Final verified circuits live in `results/final_qasm/` and summary tables live in `results/final_leaderboard.md` and `results/final_leaderboard.csv`.

---

## Optimization Pipeline

1. **Global Algebraic Bilinear Seeding** (`TowerKaratsuba_27`, `P1_F4`, `Karatsuba`) — replaces schoolbook Toffoli decompositions with low-multiplicative-complexity bilinear constructions over `GF(2^k)` to escape schoolbook local minima (`results/logs/manifest.json`).
2. **Wall-Free `RM(r-4, r)` 4-Flat Dual-T4 CUDA Tunneling** (`cuda_rm_tunnel.cu`, run on Kaggle dual-T4 GPUs; summaries in `results/logs/rm_tunnel_summary.json`, `v4_summary.json`, `v5_deep78_summary.json`) — warp-parallel 32-candidate evaluation, `u1`-pair mining, `0 ∈ V` linear 4-flats, and simulated annealing tunneling keeping `0T` outside Hadamard walls.
3. **CryptoMiniSat Exact Subspace-LNS** (`phase3_cms_subspace_lns.py`, run externally) — confirms the tight `39T` floor on `gf2^4_mult` within `d <= 8` subspaces.
4. **CPU Parallel LNS & Sparse Statevector Verification** — `lns_block_solver.cpp` (`Sig2368` supporting `r <= 24`, `Bits256` supporting `m <= 254`, 8-thread parallel restarts with exact mod-8 `MultiLinearPoly` splicing) plus `scripts/verify_final.py` verifying exact overlap (`min_overlap > 1 - 1e-10`) and global phase consistency (`max_phase_diff < 1e-10`).

*Note: The local CPU campaign (`full_campaign.py`, `lns_block_solver.cpp`, `scripts/verify_final.py`), reference circuits, promoted winners, and Kaggle summary JSONs are included in this repository. External Kaggle GPU/SAT driver files (`cuda_rm_tunnel.cu`, `build_global_seeds.py`, `export_rm_tunnel_inputs.py`, `phase3_cms_subspace_lns.py`) are not stored in this working tree.*

## Build & Reproduce

### Setup Python Environment
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Build CPU Parallel LNS Solver (`r <= 24`, `m <= 254`)
```bash
g++ -std=c++23 -O3 -Wall -Wextra -pthread lns_block_solver.cpp -o lns_block_solver
# On macOS with Apple Clang:
clang++ -std=c++23 -O3 -Wall -Wextra -pthread lns_block_solver.cpp -o lns_block_solver
```

### Build GPU CUDA `RM(r-4, r)` Solver (on NVIDIA T4 / `sm_75`)
```bash
nvcc -O3 -arch=sm_75 cuda_rm_tunnel.cu -o cuda_rm_tunnel
```

### Run Independent Final Verification
```bash
python scripts/verify_final.py
```

### Run Local CPU LNS Campaign (Resumable)
```bash
python full_campaign.py
```

## Repository Layout

```text
op-T-imize/
├── circuits/
│   ├── qasm/                  # Reference benchmark OpenQASM circuits
│   ├── qasm3/                 # OpenQASM 3 variants
│   └── qc/                    # .qc reference benchmarks
├── results/
│   ├── final_qasm/            # Promoted canonical best circuits (39T..114T, 214T)
│   ├── logs/                  # Summary JSON logs from Kaggle seed/RM/v4/v5 runs
│   ├── final_leaderboard.csv  # Regenerated leaderboard (CSV)
│   ├── final_leaderboard.md   # Regenerated leaderboard (Markdown)
│   └── *.csv                  # Historical local baseline/benchmark tables
├── scripts/
│   └── verify_final.py        # Independent sparse statevector verifier
├── lns_block_solver.cpp       # Parallel C++23 LNS solver (Sig2368, Bits256)
├── block_solver.cpp           # Earlier single-threaded block solver
├── full_campaign.py           # Checkpointed, RAM-safe CPU campaign driver
├── apply_lns_gf2_4.py         # Mod-8 MultiLinearPoly splicing & synthesis helpers
├── scale_batch.py             # QuiZX / PBO / adjoint iterative pipeline helpers
├── attack_gf2_6_lns.py        # Block deduplication & LNS helpers
├── push_gf2_mult.py           # Block solver slot helpers
├── extract_zx_blocks.py       # Hadamard-commuted block extractor
├── opt_v3.py                  # Fixpoint QuiZX/teleport optimizer
├── requirements.txt           # Core Python dependencies
├── .gitignore
└── README.md
```
