#include <algorithm>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace std;

// ---------------------------------------------------------------------------
// Minimal self-contained JSON parser for ./results/blocks/*.json
// ---------------------------------------------------------------------------
struct JsonValue {
    enum Type { Null, Bool, Int, Str, Arr, Obj } type = Null;
    bool bval = false;
    int64_t ival = 0;
    string sval;
    vector<JsonValue> arr;
    vector<pair<string, JsonValue>> obj;

    const JsonValue* get(const string& key) const {
        for (const auto& [k, v] : obj) {
            if (k == key) return &v;
        }
        return nullptr;
    }
};

class JsonParser {
    const string& s;
    size_t pos = 0;

    void skip_ws() {
        while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\n' || s[pos] == '\r')) {
            ++pos;
        }
    }

    char peek() {
        skip_ws();
        if (pos >= s.size()) throw runtime_error("Unexpected EOF in JSON");
        return s[pos];
    }

    string parse_str() {
        skip_ws();
        if (pos >= s.size() || s[pos] != '"') throw runtime_error("Expected '\"'");
        ++pos;
        string out;
        while (pos < s.size() && s[pos] != '"') {
            if (s[pos] == '\\') {
                ++pos;
                if (pos >= s.size()) throw runtime_error("Bad escape");
                char c = s[pos++];
                if (c == 'n') out.push_back('\n');
                else if (c == 't') out.push_back('\t');
                else if (c == 'r') out.push_back('\r');
                else out.push_back(c);
            } else {
                out.push_back(s[pos++]);
            }
        }
        if (pos >= s.size()) throw runtime_error("Unterminated string");
        ++pos;
        return out;
    }

public:
    explicit JsonParser(const string& src) : s(src) {}

    JsonValue parse() {
        char c = peek();
        if (c == '"') {
            JsonValue v;
            v.type = JsonValue::Str;
            v.sval = parse_str();
            return v;
        }
        if (c == '{') {
            ++pos;
            JsonValue v;
            v.type = JsonValue::Obj;
            if (peek() == '}') {
                ++pos;
                return v;
            }
            while (true) {
                string key = parse_str();
                if (peek() != ':') throw runtime_error("Expected ':'");
                ++pos;
                JsonValue val = parse();
                v.obj.emplace_back(std::move(key), std::move(val));
                char next = peek();
                if (next == '}') {
                    ++pos;
                    break;
                }
                if (next != ',') throw runtime_error("Expected ',' or '}'");
                ++pos;
            }
            return v;
        }
        if (c == '[') {
            ++pos;
            JsonValue v;
            v.type = JsonValue::Arr;
            if (peek() == ']') {
                ++pos;
                return v;
            }
            while (true) {
                v.arr.push_back(parse());
                char next = peek();
                if (next == ']') {
                    ++pos;
                    break;
                }
                if (next != ',') throw runtime_error("Expected ',' or ']'");
                ++pos;
            }
            return v;
        }
        if (c == 't' && s.compare(pos, 4, "true") == 0) {
            pos += 4;
            JsonValue v;
            v.type = JsonValue::Bool;
            v.bval = true;
            return v;
        }
        if (c == 'f' && s.compare(pos, 5, "false") == 0) {
            pos += 5;
            JsonValue v;
            v.type = JsonValue::Bool;
            v.bval = false;
            return v;
        }
        if (c == 'n' && s.compare(pos, 4, "null") == 0) {
            pos += 4;
            return JsonValue{};
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            size_t start = pos;
            if (s[pos] == '-') ++pos;
            while (pos < s.size() && ((s[pos] >= '0' && s[pos] <= '9') || s[pos] == '.')) ++pos;
            JsonValue v;
            v.type = JsonValue::Int;
            v.ival = stoll(s.substr(start, pos - start));
            return v;
        }
        throw runtime_error("Unexpected character in JSON");
    }
};

// ---------------------------------------------------------------------------
// F_2 Signature & Linear Algebra
// ---------------------------------------------------------------------------
using u128 = unsigned __int128;

static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static inline uint64_t hash_sig(u128 sig) {
    uint64_t lo = static_cast<uint64_t>(sig);
    uint64_t hi = static_cast<uint64_t>(sig >> 64);
    return splitmix64(lo ^ splitmix64(hi + 0x517cc1b727220a95ULL));
}

// Compute exact F_2 signature of an r-bit integer v in [1, 2^r - 1].
// If cubic_only is true, include only degree-3 bits; otherwise include degree 1, 2, and 3.
static u128 vec_signature(uint32_t v, int r, bool cubic_only) {
    u128 sig = 0;
    int bit_idx = 0;
    if (!cubic_only) {
        for (int i = 0; i < r; ++i) {
            if ((v >> i) & 1U) sig |= (u128(1) << bit_idx);
            ++bit_idx;
        }
        for (int i = 0; i < r; ++i) {
            if (!((v >> i) & 1U)) {
                bit_idx += (r - 1 - i);
                continue;
            }
            for (int j = i + 1; j < r; ++j) {
                if ((v >> j) & 1U) sig |= (u128(1) << bit_idx);
                ++bit_idx;
            }
        }
    }
    for (int i = 0; i < r; ++i) {
        if (!((v >> i) & 1U)) {
            int rem = r - 1 - i;
            bit_idx += rem * (rem - 1) / 2;
            continue;
        }
        for (int j = i + 1; j < r; ++j) {
            if (!((v >> j) & 1U)) {
                bit_idx += (r - 1 - j);
                continue;
            }
            for (int k = j + 1; k < r; ++k) {
                if ((v >> k) & 1U) sig |= (u128(1) << bit_idx);
                ++bit_idx;
            }
        }
    }
    return sig;
}

// Compute n-qubit signature directly on column vectors of P (for self-verification).
static vector<uint8_t> full_n_signature(const vector<vector<uint8_t>>& cols, int n) {
    int l_bits = n;
    int q_bits = n * (n - 1) / 2;
    int c_bits = n * (n - 1) * (n - 2) / 6;
    vector<uint8_t> sig(l_bits + q_bits + c_bits, 0);
    for (const auto& col : cols) {
        int idx = 0;
        for (int i = 0; i < n; ++i) {
            sig[idx++] ^= col[i];
        }
        for (int i = 0; i < n; ++i) {
            for (int j = i + 1; j < n; ++j) {
                sig[idx++] ^= (col[i] & col[j]);
            }
        }
        for (int i = 0; i < n; ++i) {
            for (int j = i + 1; j < n; ++j) {
                uint8_t ij = col[i] & col[j];
                for (int k = j + 1; k < n; ++k) {
                    sig[idx++] ^= (ij & col[k]);
                }
            }
        }
    }
    return sig;
}

// Deduplicate columns mod 2 (pairs cancel, zero columns removed).
static vector<vector<uint8_t>> deduplicate_cols(const vector<vector<uint8_t>>& cols, int n) {
    vector<vector<uint8_t>> out;
    for (const auto& col : cols) {
        bool nonzero = false;
        for (int i = 0; i < n; ++i) {
            if (col[i]) {
                nonzero = true;
                break;
            }
        }
        if (!nonzero) continue;
        auto it = find(out.begin(), out.end(), col);
        if (it != out.end()) {
            out.erase(it);
        } else {
            out.push_back(col);
        }
    }
    return out;
}

struct ReducedSystem {
    int n = 0;
    int m = 0;
    int rank = 0;
    vector<uint32_t> reduced_cols;      // size m, each in [1, 2^r - 1]
    vector<vector<uint8_t>> basis_cols; // size r, each of length n (first r cols of B)
};

// Row-reduce n x m matrix P over F_2 tracking P = B * R.
static ReducedSystem row_reduce_f2(const vector<vector<uint8_t>>& cols, int n) {
    int m = static_cast<int>(cols.size());
    vector<vector<uint8_t>> R(n, vector<uint8_t>(m, 0));
    for (int j = 0; j < m; ++j) {
        for (int i = 0; i < n; ++i) R[i][j] = cols[j][i];
    }
    vector<vector<uint8_t>> B(n, vector<uint8_t>(n, 0));
    for (int i = 0; i < n; ++i) B[i][i] = 1;

    int row = 0;
    for (int col = 0; col < m && row < n; ++col) {
        int piv = -1;
        for (int i = row; i < n; ++i) {
            if (R[i][col]) {
                piv = i;
                break;
            }
        }
        if (piv == -1) continue;
        if (piv != row) {
            swap(R[piv], R[row]);
            for (int i = 0; i < n; ++i) swap(B[i][piv], B[i][row]);
        }
        for (int i = 0; i < n; ++i) {
            if (i != row && R[i][col]) {
                for (int j = col; j < m; ++j) R[i][j] ^= R[row][j];
                // R[i] ^= R[row] => B[:, row] ^= B[:, i]
                for (int k = 0; k < n; ++k) B[k][row] ^= B[k][i];
            }
        }
        ++row;
    }

    ReducedSystem sys;
    sys.n = n;
    sys.m = m;
    sys.rank = row;
    sys.reduced_cols.resize(m, 0);
    for (int j = 0; j < m; ++j) {
        uint32_t v = 0;
        for (int i = 0; i < row; ++i) {
            if (R[i][j]) v |= (1U << i);
        }
        sys.reduced_cols[j] = v;
    }
    sys.basis_cols.assign(row, vector<uint8_t>(n, 0));
    for (int i = 0; i < row; ++i) {
        for (int k = 0; k < n; ++k) sys.basis_cols[i][k] = B[k][i];
    }
    return sys;
}

// ---------------------------------------------------------------------------
// Open-Addressed Hash Table for Exact MITM (stores min max_vec for each sig)
// ---------------------------------------------------------------------------
class MitmTable {
    vector<u128> keys;
    vector<uint32_t> vals; // packed up to 4 bytes (nonzero vectors 1..255); 0 == empty
    size_t mask = 0;

public:
    explicit MitmTable(size_t expected_entries) {
        size_t cap = 1024;
        while (cap < expected_entries * 2 + 16) cap <<= 1;
        keys.assign(cap, 0);
        vals.assign(cap, 0);
        mask = cap - 1;
    }

    // Store packed (where highest byte / vector is max_vec), preferring smallest max_vec.
    inline void insert_min_max(u128 sig, uint32_t packed) {
        size_t idx = static_cast<size_t>(hash_sig(sig)) & mask;
        while (true) {
            uint32_t cur = vals[idx];
            if (cur == 0) {
                keys[idx] = sig;
                vals[idx] = packed;
                return;
            }
            if (keys[idx] == sig) {
                // packed encodes v0 | (v1<<8) | (v2<<16) | (v3<<24) with v0 < v1 < v2 < v3,
                // so integer value directly orders max_vec (most significant non-zero byte)!
                if (packed < cur) vals[idx] = packed;
                return;
            }
            idx = (idx + 1) & mask;
        }
    }

    inline uint32_t find_packed(u128 sig) const {
        size_t idx = static_cast<size_t>(hash_sig(sig)) & mask;
        while (true) {
            uint32_t cur = vals[idx];
            if (cur == 0) return 0;
            if (keys[idx] == sig) return cur;
            idx = (idx + 1) & mask;
        }
    }
};

struct SearchResult {
    bool found = false;
    bool timed_out = false;
    int new_m = 0;
    vector<uint32_t> vecs; // sorted nonzero r-bit vectors
};

static uint64_t nCr(int n, int r) {
    if (r < 0 || r > n) return 0;
    if (r == 0 || r == n) return 1;
    if (r > n / 2) r = n - r;
    uint64_t res = 1;
    for (int i = 1; i <= r; ++i) {
        res = res * (n - r + i) / i;
    }
    return res;
}

static inline uint32_t max_vec_of_packed(uint32_t packed) {
    if (packed >> 24) return packed >> 24;
    if (packed >> 16) return (packed >> 16) & 0xFFU;
    if (packed >> 8) return (packed >> 8) & 0xFFU;
    return packed & 0xFFU;
}

static void unpack_vecs(uint32_t packed, int count, vector<uint32_t>& out) {
    for (int i = 0; i < count; ++i) {
        out.push_back((packed >> (8 * i)) & 0xFFU);
    }
}

// Search for strictly fewer than m_limit vectors matching target_sig via MITM.
static SearchResult search_min_vectors(
    int r,
    int m_limit,
    u128 target_sig,
    const vector<u128>& vsig,
    double timeout_s
) {
    int max_v = (1 << r) - 1;
    auto t_start = chrono::steady_clock::now();
    auto is_timed_out = [&]() {
        double elapsed = chrono::duration<double>(chrono::steady_clock::now() - t_start).count();
        return elapsed >= timeout_s;
    };

    if (target_sig == 0) {
        return {true, false, 0, {}};
    }

    for (int target_m = 1; target_m < m_limit; ++target_m) {
        if (is_timed_out()) {
            return {false, true, m_limit, {}};
        }

        if (target_m == 1) {
            for (int v = 1; v <= max_v; ++v) {
                if (vsig[v] == target_sig) {
                    return {true, false, 1, {static_cast<uint32_t>(v)}};
                }
            }
            continue;
        }

        int left_k = target_m / 2;   // <= 4 for m <= 9 (and for m=10, target_m <= 9 => left_k <= 4)
        int right_k = target_m - left_k;

        if (left_k > 4) {
            // Fallback recursive DFS if target_m >= 10
            vector<uint32_t> cur;
            bool timed_out = false;
            uint64_t ticks = 0;
            auto dfs = [&](auto& self, int start_v, int rem, u128 acc) -> bool {
                if ((++ticks & 0xFFFFULL) == 0 && is_timed_out()) {
                    timed_out = true;
                    return false;
                }
                if (rem == 0) return acc == target_sig;
                for (int v = start_v; v <= max_v - rem + 1; ++v) {
                    cur.push_back(v);
                    if (self(self, v + 1, rem - 1, acc ^ vsig[v])) return true;
                    cur.pop_back();
                    if (timed_out) return false;
                }
                return false;
            };
            if (dfs(dfs, 1, target_m, 0)) {
                return {true, false, target_m, cur};
            }
            if (timed_out) return {false, true, m_limit, {}};
            continue;
        }

        uint64_t est = nCr(max_v, left_k);
        MitmTable table(static_cast<size_t>(est));

        // Populate left_k combinations
        bool timed_out = false;
        uint64_t ticks = 0;
        auto gen_left = [&](auto& self, int start_v, int depth, u128 acc, uint32_t packed) -> void {
            if ((++ticks & 0xFFFFULL) == 0 && is_timed_out()) {
                timed_out = true;
                return;
            }
            if (depth == left_k) {
                table.insert_min_max(acc, packed);
                return;
            }
            int rem = left_k - depth;
            for (int v = start_v; v <= max_v - rem + 1; ++v) {
                self(self, v + 1, depth + 1, acc ^ vsig[v], packed | (static_cast<uint32_t>(v) << (8 * depth)));
                if (timed_out) return;
            }
        };
        gen_left(gen_left, 1, 0, 0, 0);
        if (timed_out) return {false, true, m_limit, {}};

        // Probe right_k combinations (with min_right > max_left)
        vector<uint32_t> right_vecs(right_k);
        vector<uint32_t> found_vecs;
        bool found = false;

        auto gen_right = [&](auto& self, int start_v, int depth, u128 acc) -> void {
            if ((++ticks & 0xFFFFULL) == 0 && is_timed_out()) {
                timed_out = true;
                return;
            }
            if (depth == right_k) {
                u128 need = target_sig ^ acc;
                uint32_t packed = table.find_packed(need);
                if (packed != 0 && max_vec_of_packed(packed) < right_vecs[0]) {
                    unpack_vecs(packed, left_k, found_vecs);
                    for (uint32_t rv : right_vecs) found_vecs.push_back(rv);
                    found = true;
                }
                return;
            }
            int rem = right_k - depth;
            for (int v = start_v; v <= max_v - rem + 1; ++v) {
                right_vecs[depth] = static_cast<uint32_t>(v);
                self(self, v + 1, depth + 1, acc ^ vsig[v]);
                if (found || timed_out) return;
            }
        };
        gen_right(gen_right, left_k + 1, 0, 0);

        if (found) {
            return {true, false, target_m, found_vecs};
        }
        if (timed_out) {
            return {false, true, m_limit, {}};
        }
    }

    return {false, false, m_limit, {}};
}

static vector<vector<uint8_t>> reconstruct_n_cols(
    const ReducedSystem& sys,
    const vector<uint32_t>& vecs
) {
    vector<vector<uint8_t>> out;
    out.reserve(vecs.size());
    for (uint32_t v : vecs) {
        vector<uint8_t> col(sys.n, 0);
        for (int i = 0; i < sys.rank; ++i) {
            if ((v >> i) & 1U) {
                for (int k = 0; k < sys.n; ++k) {
                    col[k] ^= sys.basis_cols[i][k];
                }
            }
        }
        out.push_back(std::move(col));
    }
    return out;
}

static string json_escape(const string& s) {
    string out;
    for (char c : s) {
        if (c == '"' || c == '\\') out.push_back('\\');
        out.push_back(c);
    }
    return out;
}

int main(int argc, char** argv) {
    double timeout_s = 10.0;
    string blocks_dir = "results/blocks";
    string out_json = "results/block_improvements.json";
    if (argc >= 2) blocks_dir = argv[1];
    if (argc >= 3) out_json = argv[2];
    if (argc >= 4) timeout_s = stod(argv[3]);

    vector<string> files = {
        "mod_mult_55.json",
        "hwb6.json",
        "grover_5.json",
        "ham15-low.json",
    };

    struct CircuitStats {
        string circuit;
        int total_blocks = 0;
        int improvable_blocks = 0;
        int total_t_saved = 0;
        int optimal_checked = 0;
        int timeout_count = 0;
    };

    struct Improvement {
        string circuit;
        int block_index = 0;
        int n_qubits = 0;
        int rank = 0;
        int orig_m = 0;
        int dedup_m = 0;
        int new_m = 0;
        int t_saved = 0;
        vector<int> qubits_used;
        vector<uint32_t> new_r_vecs;
        vector<vector<uint8_t>> new_p_cols;
        int cubic_only_m = 0;
        bool cubic_gap = false;
    };

    vector<CircuitStats> all_stats;
    vector<Improvement> improvements;

    for (const auto& fname : files) {
        filesystem::path fpath = filesystem::path(blocks_dir) / fname;
        ifstream ifs(fpath);
        if (!ifs) {
            cerr << "Failed to open " << fpath << "\n";
            return 1;
        }
        stringstream buf;
        buf << ifs.rdbuf();
        JsonValue root = JsonParser(buf.str()).parse();

        string cname = root.get("circuit")->sval;
        const auto& blocks = root.get("blocks")->arr;

        CircuitStats st;
        st.circuit = cname;
        st.total_blocks = static_cast<int>(blocks.size());

        for (const auto& b : blocks) {
            int bidx = static_cast<int>(b.get("block_index")->ival);
            int n = static_cast<int>(b.get("n_qubits")->ival);
            const auto& q_arr = b.get("qubits_used")->arr;
            vector<int> qubits_used;
            for (const auto& qv : q_arr) qubits_used.push_back(static_cast<int>(qv.ival));

            const auto& rows_arr = b.get("parity_matrix_rows")->arr;
            int orig_m = rows_arr.empty() ? 0 : static_cast<int>(rows_arr[0].arr.size());
            vector<vector<uint8_t>> cols(orig_m, vector<uint8_t>(n, 0));
            for (int i = 0; i < n; ++i) {
                for (int j = 0; j < orig_m; ++j) {
                    cols[j][i] = static_cast<uint8_t>(rows_arr[i].arr[j].ival & 1);
                }
            }

            auto dedup_cols = deduplicate_cols(cols, n);
            int dedup_m = static_cast<int>(dedup_cols.size());
            ReducedSystem sys = row_reduce_f2(dedup_cols, n);
            int r = sys.rank;

            if (r > 8) {
                cerr << "[SKIP] " << cname << " block " << bidx << " rank=" << r << " > 8\n";
                continue;
            }

            int max_v = (1 << r) - 1;
            vector<u128> vsig_full(max_v + 1, 0);
            vector<u128> vsig_cubic(max_v + 1, 0);
            for (int v = 1; v <= max_v; ++v) {
                vsig_full[v] = vec_signature(static_cast<uint32_t>(v), r, false);
                vsig_cubic[v] = vec_signature(static_cast<uint32_t>(v), r, true);
            }

            u128 target_full = 0;
            u128 target_cubic = 0;
            for (uint32_t v : sys.reduced_cols) {
                target_full ^= vsig_full[v];
                target_cubic ^= vsig_cubic[v];
            }

            SearchResult res_full = search_min_vectors(r, dedup_m, target_full, vsig_full, timeout_s);

            if (res_full.timed_out) {
                ++st.timeout_count;
            } else {
                ++st.optimal_checked;
            }

            int best_m = res_full.found ? res_full.new_m : dedup_m;

            // Check pure Reed-Muller / cubic-only signature condition
            int cubic_m = best_m;
            if (r <= 5 || !res_full.found) {
                SearchResult res_cub = search_min_vectors(r, best_m, target_cubic, vsig_cubic, timeout_s);
                if (res_cub.found && res_cub.new_m < best_m) {
                    cubic_m = res_cub.new_m;
                }
            }
            bool cubic_gap = (cubic_m < best_m);

            if (best_m < orig_m) {
                ++st.improvable_blocks;
                st.total_t_saved += (orig_m - best_m);

                vector<uint32_t> sol_r_vecs = res_full.found ? res_full.vecs : sys.reduced_cols;
                vector<vector<uint8_t>> new_cols = reconstruct_n_cols(sys, sol_r_vecs);

                // Verify reconstructed n-qubit signature exactly matches original P
                if (full_n_signature(new_cols, n) != full_n_signature(cols, n)) {
                    throw runtime_error("Signature verification mismatch on reconstructed P'!");
                }

                Improvement imp;
                imp.circuit = cname;
                imp.block_index = bidx;
                imp.n_qubits = n;
                imp.rank = r;
                imp.orig_m = orig_m;
                imp.dedup_m = dedup_m;
                imp.new_m = best_m;
                imp.t_saved = orig_m - best_m;
                imp.qubits_used = qubits_used;
                imp.new_r_vecs = sol_r_vecs;
                imp.new_p_cols = std::move(new_cols);
                imp.cubic_only_m = cubic_m;
                imp.cubic_gap = cubic_gap;
                improvements.push_back(std::move(imp));
            } else if (cubic_gap) {
                cout << "[GAP] " << cname << " block " << bidx
                     << " (r=" << r << ", m=" << orig_m
                     << "): exact_lin_quad_cubic=" << best_m
                     << ", cubic_only=" << cubic_m << "\n";
            }
        }

        all_stats.push_back(std::move(st));
    }

    // Print detailed improvements
    cout << "\nExact Phase-Polynomial Block Improvements (" << improvements.size() << "):\n";
    if (improvements.empty()) {
        cout << "  (none — all checked blocks are already at their exact linear+quad+cubic optimum)\n";
    } else {
        for (const auto& imp : improvements) {
            cout << "  - " << imp.circuit << " block " << imp.block_index
                 << " | r=" << imp.rank
                 << " | m: " << imp.orig_m << " -> " << imp.new_m
                 << " (saved " << imp.t_saved << ")";
            if (imp.cubic_gap) {
                cout << " [cubic_only=" << imp.cubic_only_m << "]";
            }
            cout << "\n      P' cols (n=" << imp.n_qubits << "): [";
            for (size_t j = 0; j < imp.new_p_cols.size(); ++j) {
                if (j > 0) cout << ", ";
                for (int i = 0; i < imp.n_qubits; ++i) cout << static_cast<int>(imp.new_p_cols[j][i]);
            }
            cout << "]\n";
        }
    }

    // Print compact summary table
    cout << "\nCircuit          | Total_Blocks | Improvable_Blocks | Total_T_Saved | Optimal_Checked_Count | Timeout_Count\n";
    cout << "-----------------+--------------+-------------------+---------------+-----------------------+--------------\n";
    for (const auto& st : all_stats) {
        cout << left << setw(16) << st.circuit << " | "
             << right << setw(12) << st.total_blocks << " | "
             << setw(17) << st.improvable_blocks << " | "
             << setw(13) << st.total_t_saved << " | "
             << setw(21) << st.optimal_checked << " | "
             << setw(13) << st.timeout_count << "\n";
    }
    cout << "\n";

    // Write ./results/block_improvements.json
    ofstream ofs(out_json);
    ofs << "{\n  \"improvements\": [\n";
    for (size_t i = 0; i < improvements.size(); ++i) {
        const auto& imp = improvements[i];
        ofs << "    {\n";
        ofs << "      \"circuit\": \"" << json_escape(imp.circuit) << "\",\n";
        ofs << "      \"block_index\": " << imp.block_index << ",\n";
        ofs << "      \"n_qubits\": " << imp.n_qubits << ",\n";
        ofs << "      \"rank\": " << imp.rank << ",\n";
        ofs << "      \"old_m\": " << imp.orig_m << ",\n";
        ofs << "      \"new_m\": " << imp.new_m << ",\n";
        ofs << "      \"t_saved\": " << imp.t_saved << ",\n";
        ofs << "      \"cubic_only_m\": " << imp.cubic_only_m << ",\n";
        ofs << "      \"cubic_gap\": " << (imp.cubic_gap ? "true" : "false") << ",\n";
        ofs << "      \"qubits_used\": [";
        for (size_t k = 0; k < imp.qubits_used.size(); ++k) {
            if (k > 0) ofs << ", ";
            ofs << imp.qubits_used[k];
        }
        ofs << "],\n";
        ofs << "      \"new_parity_cols\": [\n";
        for (size_t j = 0; j < imp.new_p_cols.size(); ++j) {
            ofs << "        [";
            for (int r = 0; r < imp.n_qubits; ++r) {
                if (r > 0) ofs << ", ";
                ofs << static_cast<int>(imp.new_p_cols[j][r]);
            }
            ofs << "]" << (j + 1 < imp.new_p_cols.size() ? "," : "") << "\n";
        }
        ofs << "      ]\n";
        ofs << "    }" << (i + 1 < improvements.size() ? "," : "") << "\n";
    }
    ofs << "  ],\n  \"summary\": [\n";
    for (size_t i = 0; i < all_stats.size(); ++i) {
        const auto& st = all_stats[i];
        ofs << "    {\n";
        ofs << "      \"circuit\": \"" << json_escape(st.circuit) << "\",\n";
        ofs << "      \"total_blocks\": " << st.total_blocks << ",\n";
        ofs << "      \"improvable_blocks\": " << st.improvable_blocks << ",\n";
        ofs << "      \"total_t_saved\": " << st.total_t_saved << ",\n";
        ofs << "      \"optimal_checked_count\": " << st.optimal_checked << ",\n";
        ofs << "      \"timeout_count\": " << st.timeout_count << "\n";
        ofs << "    }" << (i + 1 < all_stats.size() ? "," : "") << "\n";
    }
    ofs << "  ]\n}\n";

    return 0;
}
