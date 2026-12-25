// Warp-parallel RM(r-4, r) 4-flat simulated annealing tunneling solver (NVIDIA T4 / sm_75).
// Each warp runs one independent trajectory on a GF(2)^r parity-vector set in shared memory:
//   - s_mode 0: linear 4-flats containing 0 (gains an extra -1 discount because 0 is omitted)
//   - s_mode 1: u1-pair mining via warp ballot compaction to propose high-overlap 4-flats
//   - s_mode 2: general affine 4-flats with optional 2-flat collision bias
//   - Accepts updates using 3-phase mark / compact / append to keep the open-addressed hash safe.

#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <vector>

#define MAX_M 256
#define HASH_BITS 10
#define HASH_SIZE (1 << HASH_BITS)

__device__ __forceinline__ uint32_t xorshift32(uint32_t &s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

__device__ __forceinline__ uint32_t hash_key(uint32_t x) {
    return ((x * 2654435761u) >> (32 - HASH_BITS)) & (HASH_SIZE - 1);
}

__device__ __forceinline__ int ht_find(const int *ht, const uint32_t *y, uint32_t key) {
    uint32_t idx = hash_key(key);
    while (true) {
        int slot = ht[idx];
        if (slot < 0) return -1;
        if (y[slot] == key) return slot;
        idx = (idx + 1) & (HASH_SIZE - 1);
    }
}

__device__ __forceinline__ void ht_insert(int *ht, uint32_t key, int pos) {
    uint32_t idx = hash_key(key);
    while (true) {
        if (ht[idx] < 0) {
            ht[idx] = pos;
            return;
        }
        idx = (idx + 1) & (HASH_SIZE - 1);
    }
}

__device__ __forceinline__ bool is_rank3(uint32_t u1, uint32_t u2, uint32_t u3) {
    uint32_t raw[3] = {u1, u2, u3};
    uint32_t b[3];
    int rank = 0;
    for (int a = 0; a < 3; ++a) {
        uint32_t x = raw[a];
        for (int j = 0; j < rank; ++j) {
            if ((x ^ b[j]) < x) x ^= b[j];
        }
        if (x == 0) return false;
        int k = rank++;
        while (k > 0 && x > b[k - 1]) {
            b[k] = b[k - 1];
            --k;
        }
        b[k] = x;
    }
    return true;
}

__device__ __forceinline__ bool is_rank4(uint32_t u1, uint32_t u2, uint32_t u3, uint32_t u4) {
    uint32_t raw[4] = {u1, u2, u3, u4};
    uint32_t b[4];
    int rank = 0;
    for (int a = 0; a < 4; ++a) {
        uint32_t x = raw[a];
        for (int j = 0; j < rank; ++j) {
            if ((x ^ b[j]) < x) x ^= b[j];
        }
        if (x == 0) return false;
        int k = rank++;
        while (k > 0 && x > b[k - 1]) {
            b[k] = b[k - 1];
            --k;
        }
        b[k] = x;
    }
    return true;
}

__global__ void rm4_tunnel_kernel(
    const uint32_t *d_init,
    int init_m,
    int r,
    int steps,
    uint64_t base_seed,
    float T_start,
    float T_end,
    int bias_2flat_pct,
    int max_uphill,
    int max_slack,
    uint32_t *d_best_all,
    int *d_best_m_all,
    uint32_t *d_stats
) {
    __shared__ uint32_t y[MAX_M];
    __shared__ uint32_t best_y[MAX_M];
    __shared__ int ht[HASH_SIZE];
    __shared__ int pair_a[MAX_M];

    __shared__ int m;
    __shared__ int best_m;
    __shared__ int s_mode;
    __shared__ int s_npairs;
    __shared__ uint32_t s_v0, s_u1, s_u2, s_u3;
    __shared__ int s_hit1, s_zero1;
    __shared__ int s_valid, s_accepted, s_stop;
    __shared__ uint32_t s_desc, s_neut, s_uph;

    const int bid = blockIdx.x;
    const int lane = threadIdx.x;
    const uint32_t mask_r = (r >= 32) ? 0xFFFFFFFFu : ((1u << r) - 1u);

    uint32_t rng = (uint32_t)(
        base_seed
        ^ ((uint64_t)(bid + 1) * 0x9E3779B97F4A7C15ULL)
        ^ ((uint64_t)(lane + 1) * 0xBF58476D1CE4E5B9ULL)
    );
    if (rng == 0) rng = 0xA3C59AC3u + (uint32_t)lane;

    for (int i = lane; i < init_m; i += 32) {
        y[i] = d_init[i];
        best_y[i] = d_init[i];
    }
    for (int i = lane; i < HASH_SIZE; i += 32) ht[i] = -1;
    __syncthreads();

    if (lane == 0) {
        m = init_m;
        best_m = init_m;
        s_desc = 0;
        s_neut = 0;
        s_uph = 0;
        s_stop = 0;
        for (int i = 0; i < m; ++i) ht_insert(ht, y[i], i);
    }
    __syncthreads();

    for (int step = 0; step < steps; ++step) {
        if (lane == 0) {
            if (m < 5 || m > MAX_M - 16) {
                s_stop = 1;
            } else {
                s_valid = 0;
                s_npairs = 0;
                int roll = (int)(xorshift32(rng) % 100u);
                if (roll < 20) {
                    s_mode = 0;
                } else if (roll < 70) {
                    s_mode = 1;
                    if (xorshift32(rng) & 1u) {
                        s_u1 = y[xorshift32(rng) % (uint32_t)m];
                    } else {
                        int i0 = (int)(xorshift32(rng) % (uint32_t)m);
                        int i1 = (int)(xorshift32(rng) % (uint32_t)m);
                        s_u1 = y[i0] ^ y[i1];
                    }
                    if (s_u1 == 0) s_mode = 2;
                } else {
                    s_mode = 2;
                }
            }
        }
        __syncthreads();
        if (s_stop) break;

        // Mode 1: warp-parallel u1-pair mining finds pairs (y_i, y_i ^ u1) in y via __ballot_sync
        // and compacts matching indices into shared memory pair_a[] for high-overlap 4-flat proposals.
        if (s_mode == 1) {
            uint32_t u1 = s_u1;
            int np = 0;
            for (int base = 0; base < m; base += 32) {
                int i = base + lane;
                bool match = false;
                if (i < m) {
                    uint32_t yi = y[i];
                    uint32_t mate = yi ^ u1;
                    if (yi < mate && ht_find(ht, y, mate) >= 0) {
                        match = true;
                    }
                }
                uint32_t ballot = __ballot_sync(0xFFFFFFFFu, match);
                uint32_t lane_mask = (lane == 0) ? 0u : ((1u << lane) - 1u);
                int lane_off = __popc(ballot & lane_mask);
                int total = __popc(ballot);
                if (match && (np + lane_off) < MAX_M) {
                    pair_a[np + lane_off] = i;
                }
                np += total;
            }
            if (lane == 0) s_npairs = np;
            __syncthreads();
        }

        if (lane == 0) {
            uint32_t v0 = 0, u1 = 0, u2 = 0, u3 = 0;
            bool ok = false;

            if (s_mode == 0) {
                int i0 = (int)(xorshift32(rng) % (uint32_t)m);
                int i1 = (int)(xorshift32(rng) % (uint32_t)m);
                int i2 = (int)(xorshift32(rng) % (uint32_t)m);
                if (i1 != i0 && i2 != i0 && i2 != i1) {
                    v0 = 0u;
                    u1 = y[i0];
                    u2 = y[i1];
                    u3 = y[i2];
                    ok = is_rank3(u1, u2, u3);
                }
            } else if (s_mode == 1 && s_npairs >= 2) {
                u1 = s_u1;
                if (s_npairs >= 3) {
                    int p0 = (int)(xorshift32(rng) % (uint32_t)s_npairs);
                    int p1 = (int)(xorshift32(rng) % (uint32_t)s_npairs);
                    int p2 = (int)(xorshift32(rng) % (uint32_t)s_npairs);
                    if (p1 != p0 && p2 != p0 && p2 != p1) {
                        v0 = y[pair_a[p0]];
                        u2 = y[pair_a[p1]] ^ v0;
                        u3 = y[pair_a[p2]] ^ v0;
                        ok = is_rank3(u1, u2, u3);
                    }
                } else {
                    int p0 = (int)(xorshift32(rng) & 1u);
                    int p1 = 1 - p0;
                    v0 = y[pair_a[p0]];
                    u2 = y[pair_a[p1]] ^ v0;
                    u3 = y[xorshift32(rng) % (uint32_t)m] ^ v0;
                    ok = is_rank3(u1, u2, u3);
                }
            } else {
                int i0 = (int)(xorshift32(rng) % (uint32_t)m);
                int i1 = (int)(xorshift32(rng) % (uint32_t)m);
                int i2 = (int)(xorshift32(rng) % (uint32_t)m);
                int i3 = (int)(xorshift32(rng) % (uint32_t)m);

                if ((int)(xorshift32(rng) % 100u) < bias_2flat_pct && i1 != i0) {
                    uint32_t v01 = y[i0] ^ y[i1];
                    for (int tries = 0; tries < 8; ++tries) {
                        int cand = (int)(xorshift32(rng) % (uint32_t)m);
                        if (cand == i0 || cand == i1) continue;
                        uint32_t fourth = v01 ^ y[cand];
                        if (fourth != 0 && ht_find(ht, y, fourth) >= 0) {
                            i2 = cand;
                            break;
                        }
                    }
                }
                if (i1 != i0 && i2 != i0 && i2 != i1 &&
                    i3 != i0 && i3 != i1 && i3 != i2) {
                    v0 = y[i0];
                    u1 = y[i1] ^ v0;
                    u2 = y[i2] ^ v0;
                    u3 = y[i3] ^ v0;
                    ok = is_rank3(u1, u2, u3);
                }
            }

            if (ok) {
                int hit1 = 0, zero1 = 0;
                for (int mk = 0; mk < 8; ++mk) {
                    uint32_t p = v0;
                    if (mk & 1) p ^= u1;
                    if (mk & 2) p ^= u2;
                    if (mk & 4) p ^= u3;
                    if (p == 0) zero1 = 1;
                    else if (ht_find(ht, y, p) >= 0) ++hit1;
                }
                s_v0 = v0; s_u1 = u1; s_u2 = u2; s_u3 = u3;
                s_hit1 = hit1; s_zero1 = zero1;
                s_valid = 1;
            }
        }
        __syncthreads();

        if (!s_valid) continue;

        uint32_t v0 = s_v0, u1 = s_u1, u2 = s_u2, u3 = s_u3;
        uint32_t u4;
        if (s_mode == 0) {
            u4 = (lane < 28) ? y[xorshift32(rng) % (uint32_t)m] : (xorshift32(rng) & mask_r);
        } else if (lane == 0) {
            u4 = v0 ^ u1 ^ u2 ^ u3;
        } else if (s_mode == 1 && s_npairs >= 4 && lane < 16) {
            u4 = y[pair_a[xorshift32(rng) % (uint32_t)s_npairs]] ^ v0;
        } else if (lane < 24) {
            u4 = y[xorshift32(rng) % (uint32_t)m] ^ v0;
        } else if (lane < 28) {
            u4 = v0 ^ u2 ^ u3 ^ y[xorshift32(rng) % (uint32_t)m];
        } else {
            u4 = xorshift32(rng) & mask_r;
        }

        uint32_t my_score = 0xFFFFFFFFu;
        int my_delta = 999;
        if (is_rank4(u1, u2, u3, u4)) {
            int hit2 = 0, zero2 = 0;
            uint32_t base2 = v0 ^ u4;
            for (int mk = 0; mk < 8; ++mk) {
                uint32_t p = base2;
                if (mk & 1) p ^= u1;
                if (mk & 2) p ^= u2;
                if (mk & 4) p ^= u3;
                if (p == 0) zero2 = 1;
                else if (ht_find(ht, y, p) >= 0) ++hit2;
            }
            // 0 in V discount: flipping a 4-flat containing 0 only touches 15 nonzero vectors instead of 16.
            int has_zero = s_zero1 | zero2;
            my_delta = 16 - 2 * (s_hit1 + hit2) - has_zero;
            my_score = (((uint32_t)(my_delta + 32)) << 8) | (xorshift32(rng) & 0xFFu);
        }

        for (int offset = 16; offset > 0; offset >>= 1) {
            uint32_t o_score = __shfl_down_sync(0xFFFFFFFFu, my_score, offset);
            int      o_delta = __shfl_down_sync(0xFFFFFFFFu, my_delta, offset);
            uint32_t o_u4    = __shfl_down_sync(0xFFFFFFFFu, u4,       offset);
            if (o_score < my_score) {
                my_score = o_score;
                my_delta = o_delta;
                u4 = o_u4;
            }
        }

        if (lane == 0) {
            s_accepted = 0;
            if (my_score != 0xFFFFFFFFu) {
                int delta = my_delta;
                int nm_est = m + delta;
                if (nm_est >= 1 && nm_est <= MAX_M - 16) {
                    bool accept = false;
                    if (delta <= 0) {
                        accept = true;
                    } else if (delta <= max_uphill && T_start > 0.0f && nm_est <= best_m + max_slack) {
                        float frac = (float)step / (float)(steps > 1 ? steps - 1 : 1);
                        float temp = T_start * __powf(T_end / T_start, frac);
                        float prob = __expf(-(float)delta / temp);
                        float u = (float)(xorshift32(rng) & 0xFFFFFFu) / (float)0x1000000u;
                        accept = (u < prob);
                    }
                    if (accept) {
                        if (delta < 0) ++s_desc;
                        else if (delta == 0) ++s_neut;
                        else ++s_uph;

                        // 3-phase update (collect additions -> mark removals as 0 -> compact & append)
                        // so hash lookups stay consistent before rebuilding ht[] on the full warp.
                        uint32_t to_add[16];
                        int n_add = 0;
                        int hit_pos[16];
                        for (int mk = 0; mk < 16; ++mk) {
                            uint32_t p = v0;
                            if (mk & 1) p ^= u1;
                            if (mk & 2) p ^= u2;
                            if (mk & 4) p ^= u3;
                            if (mk & 8) p ^= u4;
                            if (p == 0) {
                                hit_pos[mk] = -1;
                            } else {
                                int pos = ht_find(ht, y, p);
                                hit_pos[mk] = pos;
                                if (pos < 0) to_add[n_add++] = p;
                            }
                        }
                        for (int mk = 0; mk < 16; ++mk) {
                            if (hit_pos[mk] >= 0) y[hit_pos[mk]] = 0;
                        }
                        int nm = 0;
                        for (int i = 0; i < m; ++i) {
                            if (y[i] != 0) y[nm++] = y[i];
                        }
                        for (int i = 0; i < n_add; ++i) y[nm++] = to_add[i];
                        m = nm;

                        if (m < best_m) {
                            best_m = m;
                            for (int i = 0; i < m; ++i) best_y[i] = y[i];
                        }
                        s_accepted = 1;
                    }
                }
            }
        }
        __syncthreads();

        if (s_accepted) {
            for (int i = lane; i < HASH_SIZE; i += 32) ht[i] = -1;
            __syncthreads();
            if (lane == 0) {
                for (int i = 0; i < m; ++i) ht_insert(ht, y[i], i);
            }
            __syncthreads();
        }
    }

    if (lane == 0) {
        d_best_m_all[bid] = best_m;
        d_stats[bid * 3 + 0] = s_desc;
        d_stats[bid * 3 + 1] = s_neut;
        d_stats[bid * 3 + 2] = s_uph;
    }
    uint32_t *out_row = d_best_all + (size_t)bid * MAX_M;
    for (int i = lane; i < best_m; i += 32) {
        out_row[i] = best_y[i];
    }
}

int main(int argc, char **argv) {
    if (argc < 7) {
        std::cerr << "Usage: " << argv[0]
                  << " <in.txt> <out.txt> <gpu_id> <n_trajs> <steps> <seed>"
                  << " [T_start=1.6] [T_end=0.05] [bias_2flat_pct=60]"
                  << " [max_uphill=2] [max_slack=12]\n";
        return 1;
    }
    const char *in_path  = argv[1];
    const char *out_path = argv[2];
    int gpu_id     = std::atoi(argv[3]);
    int n_trajs    = std::atoi(argv[4]);
    int steps      = std::atoi(argv[5]);
    uint64_t seed  = std::strtoull(argv[6], nullptr, 10);
    float T_start  = (argc > 7) ? (float)std::atof(argv[7]) : 1.6f;
    float T_end    = (argc > 8) ? (float)std::atof(argv[8]) : 0.05f;
    int bias_pct   = (argc > 9) ? std::atoi(argv[9]) : 60;
    int max_uphill = (argc > 10) ? std::atoi(argv[10]) : 2;
    int max_slack  = (argc > 11) ? std::atoi(argv[11]) : 12;

    cudaSetDevice(gpu_id);

    std::ifstream fin(in_path);
    int r = 0, init_m = 0;
    if (!(fin >> r >> init_m) || init_m <= 0 || init_m > MAX_M) {
        std::cerr << "Invalid input file: " << in_path << "\n";
        return 1;
    }
    std::vector<uint32_t> h_init(init_m);
    for (int i = 0; i < init_m; ++i) fin >> h_init[i];

    uint32_t *d_init = nullptr, *d_best_all = nullptr, *d_stats = nullptr;
    int *d_best_m_all = nullptr;
    cudaMalloc(&d_init, sizeof(uint32_t) * init_m);
    cudaMalloc(&d_best_all, sizeof(uint32_t) * (size_t)n_trajs * MAX_M);
    cudaMalloc(&d_best_m_all, sizeof(int) * n_trajs);
    cudaMalloc(&d_stats, sizeof(uint32_t) * (size_t)n_trajs * 3);
    cudaMemcpy(d_init, h_init.data(), sizeof(uint32_t) * init_m, cudaMemcpyHostToDevice);

    rm4_tunnel_kernel<<<n_trajs, 32>>>(
        d_init, init_m, r, steps, seed, T_start, T_end, bias_pct, max_uphill, max_slack,
        d_best_all, d_best_m_all, d_stats
    );
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        std::cerr << "CUDA error: " << cudaGetErrorString(err) << "\n";
        return 1;
    }

    std::vector<int> h_best_m(n_trajs);
    std::vector<uint32_t> h_stats((size_t)n_trajs * 3);
    cudaMemcpy(h_best_m.data(), d_best_m_all, sizeof(int) * n_trajs, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_stats.data(), d_stats, sizeof(uint32_t) * (size_t)n_trajs * 3, cudaMemcpyDeviceToHost);

    int best_idx = 0, improved_trajs = 0;
    uint64_t sum_desc = 0, sum_neut = 0, sum_uph = 0;
    for (int i = 0; i < n_trajs; ++i) {
        if (h_best_m[i] < h_best_m[best_idx]) best_idx = i;
        if (h_best_m[i] < init_m) ++improved_trajs;
        sum_desc += h_stats[i * 3 + 0];
        sum_neut += h_stats[i * 3 + 1];
        sum_uph  += h_stats[i * 3 + 2];
    }
    int best_m = h_best_m[best_idx];
    std::vector<uint32_t> h_best(best_m);
    cudaMemcpy(
        h_best.data(),
        d_best_all + (size_t)best_idx * MAX_M,
        sizeof(uint32_t) * best_m,
        cudaMemcpyDeviceToHost
    );

    std::ofstream fout(out_path);
    fout << r << " " << best_m << "\n";
    for (int i = 0; i < best_m; ++i) {
        fout << h_best[i] << (i + 1 == best_m ? "\n" : " ");
    }

    std::printf(
        "[GPU %d] r=%d %d->%d (saved %d, beat=%d/%d) T=(%.2f->%.2f) up<=%d slack=%d "
        "moves(desc=%llu, neut=%llu, uph=%llu)\n",
        gpu_id, r, init_m, best_m, init_m - best_m, improved_trajs, n_trajs,
        T_start, T_end, max_uphill, max_slack,
        (unsigned long long)sum_desc,
        (unsigned long long)sum_neut,
        (unsigned long long)sum_uph
    );

    cudaFree(d_init);
    cudaFree(d_best_all);
    cudaFree(d_best_m_all);
    cudaFree(d_stats);
    return 0;
}
