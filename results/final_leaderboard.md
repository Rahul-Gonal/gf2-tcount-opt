# Final T-Count Optimization Leaderboard

| circuit | qubits | orig_t | quizx_t | pre_seed_lns_t | final_t | cut_vs_orig_pct | cut_vs_quizx_pct | verify_status | qasm_path |
|---|---|---|---|---|---|---|---|---|---|
| gf2^4_mult | 12 | 112 | 68 | 43 | 39 | -65.2 | -42.6 | SPARSE_PASS(22) + FEYNVER_PASS | results/final_qasm/gf2^4_mult_39T.qasm |
| gf2^5_mult | 15 | 175 | 115 | 87 | 57 | -67.4 | -50.4 | SPARSE_PASS(22) + FEYNVER_PASS | results/final_qasm/gf2^5_mult_57T.qasm |
| gf2^6_mult | 18 | 252 | 150 | 115 | 71 | -71.8 | -52.7 | SPARSE_PASS(22) + FEYNVER_PASS | results/final_qasm/gf2^6_mult_71T.qasm |
| gf2^7_mult | 21 | 343 | 217 | 163 | 100 | -70.8 | -53.9 | SPARSE_PASS(22) + FEYNVER_PASS | results/final_qasm/gf2^7_mult_100T.qasm |
| gf2^8_mult | 24 | 448 | 264 | 218 | 114 | -74.6 | -56.8 | SPARSE_PASS(22) + FEYNVER_PASS | results/final_qasm/gf2^8_mult_114T.qasm |
| qcla_mod_7 | 26 | 413 | 237 |  | 214 | -48.2 | -9.7 | SV_PASS_C128(2) + FEYNVER_TIMEOUT(300s) | results/final_qasm/qcla_mod_7_214T.qasm |
| **TOTAL (gf2^4..8_mult)** | — | **1330** | **814** | **626** | **381** | **-71.4** | **-53.2** | **ALL SPARSE_PASS(22) + FEYNVER_PASS** | — |

*Formal path-sum equivalence verification was run with `feynver` (`meamy/feynman`, exact equality without `-ignore-global-phase`) via `scripts/qasm_to_qc_and_verify.py` (full report: `results/logs/feynver_report.json`). All five `gf2^4..8_mult` circuits passed in 0.028s–0.762s; `qcla_mod_7` timed out at 300s and retains its prior `SV_PASS_C128(2)` verification status.*
