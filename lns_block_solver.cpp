// Parallel C++23 Large Neighborhood Search (LNS) + TODD phase-polynomial optimizer.
// Supports rank r <= 24 via Sig2368 (C(24,1)+C(24,2)+C(24,3) = 2324 <= 2368 mod-2 signature bits)
// and deduplicated column count m <= 254 via Bits256, using up to 8 std::thread workers.

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using namespace std;

// ---------------------------------------------------------------------------
// Minimal self-contained JSON parser for ./results/blocks_zx/*.json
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

struct Bits256 {
    array<uint64_t, 4> w{};

    inline bool is_zero() const {
        return (w[0] | w[1] | w[2] | w[3]) == 0ULL;
    }

    inline bool operator==(const Bits256& o) const {
        return w == o.w;
    }

    inline bool operator!=(const Bits256& o) const {
        return w != o.w;
    }

    inline Bits256 operator^(const Bits256& o) const {
        return Bits256{{w[0] ^ o.w[0], w[1] ^ o.w[1], w[2] ^ o.w[2], w[3] ^ o.w[3]}};
    }

    inline Bits256& operator^=(const Bits256& o) {
        w[0] ^= o.w[0];
        w[1] ^= o.w[1];
        w[2] ^= o.w[2];
        w[3] ^= o.w[3];
        return *this;
    }

    inline Bits256 operator&(const Bits256& o) const {
        return Bits256{{w[0] & o.w[0], w[1] & o.w[1], w[2] & o.w[2], w[3] & o.w[3]}};
    }

    inline Bits256 operator|(const Bits256& o) const {
        return Bits256{{w[0] | o.w[0], w[1] | o.w[1], w[2] | o.w[2], w[3] | o.w[3]}};
    }

    inline Bits256& operator|=(const Bits256& o) {
        w[0] |= o.w[0];
        w[1] |= o.w[1];
        w[2] |= o.w[2];
        w[3] |= o.w[3];
        return *this;
    }

    inline bool has_overlap(const Bits256& o) const {
        return ((w[0] & o.w[0]) | (w[1] & o.w[1]) | (w[2] & o.w[2]) | (w[3] & o.w[3])) != 0ULL;
    }

    inline int popcnt() const {
        return popcount(w[0]) + popcount(w[1]) + popcount(w[2]) + popcount(w[3]);
    }

    inline void bit_set(int idx) {
        w[static_cast<size_t>(idx >> 6)] |= (1ULL << (idx & 63));
    }

    inline bool bit_test(int idx) const {
        return ((w[static_cast<size_t>(idx >> 6)] >> (idx & 63)) & 1ULL) != 0ULL;
    }

    inline int ctz() const {
        for (int i = 0; i < 4; ++i) {
            if (w[static_cast<size_t>(i)] != 0ULL) {
                return (i << 6) + countr_zero(w[static_cast<size_t>(i)]);
            }
        }
        return 256;
    }

    static inline Bits256 single(int idx) {
        Bits256 b;
        b.bit_set(idx);
        return b;
    }
};

// ---------------------------------------------------------------------------
// 2368-bit Exact F_2 Signature (supports r <= 24: C(24,1)+C(24,2)+C(24,3) = 2324)
// ---------------------------------------------------------------------------
struct Sig2368 {
    array<uint64_t, 37> w{};

    inline void xor_with(const Sig2368& o) {
        for (size_t i = 0; i < 37; ++i) w[i] ^= o.w[i];
    }

    inline Sig2368 operator^(const Sig2368& o) const {
        Sig2368 res;
        for (size_t i = 0; i < 37; ++i) res.w[i] = w[i] ^ o.w[i];
        return res;
    }

    inline bool operator==(const Sig2368& o) const {
        return w == o.w;
    }

    inline bool operator!=(const Sig2368& o) const {
        return w != o.w;
    }

    inline bool is_zero() const {
        uint64_t acc = 0ULL;
        for (size_t i = 0; i < 37; ++i) acc |= w[i];
        return acc == 0ULL;
    }

    inline int popcnt() const {
        int s = 0;
        for (size_t i = 0; i < 37; ++i) s += popcount(w[i]);
        return s;
    }

    inline void set_bit(int idx) {
        w[static_cast<size_t>(idx >> 6)] |= (1ULL << (idx & 63));
    }

    inline uint64_t hash() const {
        uint64_t h = 0x9e3779b97f4a7c15ULL;
        for (size_t i = 0; i < 37; ++i) {
            uint64_t x = w[i] + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
            x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
            x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
            h ^= (x ^ (x >> 31));
        }
        return h;
    }
};

static Sig2368 compute_vec_sig(uint32_t v, int r) {
    Sig2368 sig;
    int bit_idx = 0;
    for (int i = 0; i < r; ++i) {
        if ((v >> i) & 1U) sig.set_bit(bit_idx);
        ++bit_idx;
    }
    for (int i = 0; i < r; ++i) {
        if (!((v >> i) & 1U)) {
            bit_idx += (r - 1 - i);
            continue;
        }
        for (int j = i + 1; j < r; ++j) {
            if ((v >> j) & 1U) sig.set_bit(bit_idx);
            ++bit_idx;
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
                if ((v >> k) & 1U) sig.set_bit(bit_idx);
                ++bit_idx;
            }
        }
    }
    return sig;
}

static Sig2368 compute_set_sig(const vector<uint32_t>& cols, int r) {
    Sig2368 acc;
    for (uint32_t v : cols) acc.xor_with(compute_vec_sig(v, r));
    return acc;
}

// Full n-qubit signature check (linear + quad + cubic mod 2) directly on P columns
static vector<uint8_t> full_n_signature(const vector<vector<uint8_t>>& cols, int n) {
    int l_bits = n;
    int q_bits = n * (n - 1) / 2;
    int c_bits = n * (n - 1) * (n - 2) / 6;
    vector<uint8_t> sig(static_cast<size_t>(l_bits + q_bits + c_bits), 0);
    for (const auto& col : cols) {
        size_t idx = 0;
        for (int i = 0; i < n; ++i) sig[idx++] ^= col[static_cast<size_t>(i)];
        for (int i = 0; i < n; ++i) {
            for (int j = i + 1; j < n; ++j) {
                sig[idx++] ^= (col[static_cast<size_t>(i)] & col[static_cast<size_t>(j)]);
            }
        }
        for (int i = 0; i < n; ++i) {
            for (int j = i + 1; j < n; ++j) {
                uint8_t ij = col[static_cast<size_t>(i)] & col[static_cast<size_t>(j)];
                for (int k = j + 1; k < n; ++k) {
                    sig[idx++] ^= (ij & col[static_cast<size_t>(k)]);
                }
            }
        }
    }
    return sig;
}

// ---------------------------------------------------------------------------
// F_2 Deduplication, Row Reduction (P = B * R), and Reconstruction
// ---------------------------------------------------------------------------
static vector<vector<uint8_t>> deduplicate_n_cols(const vector<vector<uint8_t>>& cols, int n) {
    vector<vector<uint8_t>> out;
    for (const auto& col : cols) {
        bool nonzero = false;
        for (int i = 0; i < n; ++i) {
            if (col[static_cast<size_t>(i)]) {
                nonzero = true;
                break;
            }
        }
        if (!nonzero) continue;
        auto it = find(out.begin(), out.end(), col);
        if (it != out.end()) out.erase(it);
        else out.push_back(col);
    }
    return out;
}

static void dedup_r_cols(vector<uint32_t>& cols) {
    sort(cols.begin(), cols.end());
    size_t write_idx = 0;
    size_t i = 0;
    while (i < cols.size()) {
        if (cols[i] == 0) {
            ++i;
            continue;
        }
        size_t j = i + 1;
        while (j < cols.size() && cols[j] == cols[i]) ++j;
        if (((j - i) & 1U) == 1U) {
            cols[write_idx++] = cols[i];
        }
        i = j;
    }
    cols.resize(write_idx);
}

struct ReducedSystem {
    int n = 0;
    int orig_m = 0;
    int dedup_m = 0;
    int rank = 0;
    vector<uint32_t> reduced_cols;
    vector<vector<uint8_t>> basis_cols; // rank vectors of length n
};

static ReducedSystem row_reduce_f2(const vector<vector<uint8_t>>& dedup_cols, int n, int orig_m) {
    int m = static_cast<int>(dedup_cols.size());
    vector<vector<uint8_t>> R(static_cast<size_t>(n), vector<uint8_t>(static_cast<size_t>(m), 0));
    for (int j = 0; j < m; ++j) {
        for (int i = 0; i < n; ++i) {
            R[static_cast<size_t>(i)][static_cast<size_t>(j)] = dedup_cols[static_cast<size_t>(j)][static_cast<size_t>(i)];
        }
    }
    vector<vector<uint8_t>> B(static_cast<size_t>(n), vector<uint8_t>(static_cast<size_t>(n), 0));
    for (int i = 0; i < n; ++i) B[static_cast<size_t>(i)][static_cast<size_t>(i)] = 1;

    int row = 0;
    for (int col = 0; col < m && row < n; ++col) {
        int piv = -1;
        for (int i = row; i < n; ++i) {
            if (R[static_cast<size_t>(i)][static_cast<size_t>(col)]) {
                piv = i;
                break;
            }
        }
        if (piv == -1) continue;
        if (piv != row) {
            swap(R[static_cast<size_t>(piv)], R[static_cast<size_t>(row)]);
            for (int k = 0; k < n; ++k) {
                swap(B[static_cast<size_t>(k)][static_cast<size_t>(piv)],
                     B[static_cast<size_t>(k)][static_cast<size_t>(row)]);
            }
        }
        for (int i = 0; i < n; ++i) {
            if (i != row && R[static_cast<size_t>(i)][static_cast<size_t>(col)]) {
                for (int j = col; j < m; ++j) {
                    R[static_cast<size_t>(i)][static_cast<size_t>(j)] ^=
                        R[static_cast<size_t>(row)][static_cast<size_t>(j)];
                }
                for (int k = 0; k < n; ++k) {
                    B[static_cast<size_t>(k)][static_cast<size_t>(row)] ^=
                        B[static_cast<size_t>(k)][static_cast<size_t>(i)];
                }
            }
        }
        ++row;
    }

    ReducedSystem sys;
    sys.n = n;
    sys.orig_m = orig_m;
    sys.dedup_m = m;
    sys.rank = row;
    sys.reduced_cols.resize(static_cast<size_t>(m), 0);
    for (int j = 0; j < m; ++j) {
        uint32_t v = 0;
        for (int i = 0; i < row; ++i) {
            if (R[static_cast<size_t>(i)][static_cast<size_t>(j)]) v |= (1U << i);
        }
        sys.reduced_cols[static_cast<size_t>(j)] = v;
    }
    sys.basis_cols.assign(static_cast<size_t>(row), vector<uint8_t>(static_cast<size_t>(n), 0));
    for (int i = 0; i < row; ++i) {
        for (int k = 0; k < n; ++k) {
            sys.basis_cols[static_cast<size_t>(i)][static_cast<size_t>(k)] =
                B[static_cast<size_t>(k)][static_cast<size_t>(i)];
        }
    }
    return sys;
}

static vector<vector<uint8_t>> reconstruct_n_cols(const ReducedSystem& sys, const vector<uint32_t>& vecs) {
    vector<vector<uint8_t>> out;
    out.reserve(vecs.size());
    for (uint32_t v : vecs) {
        vector<uint8_t> col(static_cast<size_t>(sys.n), 0);
        for (int i = 0; i < sys.rank; ++i) {
            if ((v >> i) & 1U) {
                for (int k = 0; k < sys.n; ++k) {
                    col[static_cast<size_t>(k)] ^= sys.basis_cols[static_cast<size_t>(i)][static_cast<size_t>(k)];
                }
            }
        }
        out.push_back(std::move(col));
    }
    return out;
}

// ---------------------------------------------------------------------------
// Bit-packed TODD xi(P, z) Nullspace Solver (requires m <= 256)
// ---------------------------------------------------------------------------
static vector<Bits256> compute_xi_nullspace(const vector<uint32_t>& cols, int r, uint32_t z) {
    int m = static_cast<int>(cols.size());
    array<Bits256, 28> prow{};
    for (int a = 0; a < r; ++a) {
        Bits256 mask;
        for (int j = 0; j < m; ++j) {
            if ((cols[static_cast<size_t>(j)] >> a) & 1U) mask.bit_set(j);
        }
        prow[static_cast<size_t>(a)] = mask;
    }

    // Build rows of xi(P, z) (each row fits in one Bits256 since m <= 256)
    vector<Bits256> mat;
    mat.reserve(static_cast<size_t>(r * (r - 1) * (r - 2) / 6 + r));

    for (int a = 0; a < r; ++a) {
        bool za = ((z >> a) & 1U) != 0U;
        const Bits256& ra = prow[static_cast<size_t>(a)];
        for (int b = a + 1; b < r; ++b) {
            bool zb = ((z >> b) & 1U) != 0U;
            const Bits256& rb = prow[static_cast<size_t>(b)];
            Bits256 rab = ra & rb;
            for (int c = b + 1; c < r; ++c) {
                bool zc = ((z >> c) & 1U) != 0U;
                Bits256 row;
                if (za) {
                    Bits256 rbg = rb & prow[static_cast<size_t>(c)];
                    if (!zb) {
                        row = zc ? (rbg ^ rab) : rbg;
                    } else if (!zc) {
                        row = rbg ^ (ra & prow[static_cast<size_t>(c)]);
                    } else {
                        row = rab ^ (ra & prow[static_cast<size_t>(c)]) ^ rbg;
                    }
                } else if (zb) {
                    Bits256 rag = ra & prow[static_cast<size_t>(c)];
                    row = zc ? (rab ^ rag) : rag;
                } else if (zc) {
                    row = rab;
                } else {
                    continue;
                }
                if (!row.is_zero()) mat.push_back(row);
            }
        }
    }
    for (int a = 0; a < r; ++a) {
        if (!prow[static_cast<size_t>(a)].is_zero()) mat.push_back(prow[static_cast<size_t>(a)]);
    }

    // Gaussian elimination over F_2 into RREF
    vector<int> piv_col;
    piv_col.reserve(static_cast<size_t>(m));
    Bits256 is_piv;
    size_t r_idx = 0;

    for (int col = 0; col < m && r_idx < mat.size(); ++col) {
        size_t piv = mat.size();
        for (size_t i = r_idx; i < mat.size(); ++i) {
            if (mat[i].bit_test(col)) {
                piv = i;
                break;
            }
        }
        if (piv == mat.size()) continue;
        swap(mat[r_idx], mat[piv]);
        Bits256 piv_row = mat[r_idx];
        for (size_t i = 0; i < mat.size(); ++i) {
            if (i != r_idx && mat[i].bit_test(col)) {
                mat[i] ^= piv_row;
            }
        }
        piv_col.push_back(col);
        is_piv.bit_set(col);
        ++r_idx;
    }

    vector<Bits256> basis;
    basis.reserve(static_cast<size_t>(m - static_cast<int>(piv_col.size())));
    for (int col = 0; col < m; ++col) {
        if (is_piv.bit_test(col)) continue;
        Bits256 y = Bits256::single(col);
        for (size_t i = 0; i < piv_col.size(); ++i) {
            if (mat[i].bit_test(col)) {
                y.bit_set(piv_col[i]);
            }
        }
        basis.push_back(y);
    }
    return basis;
}

static bool apply_todd_y(vector<uint32_t>& cols, uint32_t z, const Bits256& y) {
    if (z == 0 || y.is_zero()) return false;
    int m = static_cast<int>(cols.size());
    bool odd_y = (y.popcnt() & 1) == 1;
    if (odd_y && m >= 255) return false;
    for (int j = 0; j < m; ++j) {
        if (y.bit_test(j)) cols[static_cast<size_t>(j)] ^= z;
    }
    if (odd_y) cols.push_back(z);
    dedup_r_cols(cols);
    return true;
}

// Find an element y in span(basis) satisfying linear predicate `(y & pred_mask)` parity == want_parity.
// Prefer even y.popcnt() (which yields -2 on pair TODD or -1 on single-col TODD).
static bool pick_todd_y(
    const vector<Bits256>& basis,
    const Bits256& pred_mask,
    mt19937_64& rng,
    bool randomize,
    Bits256& out_y,
    bool& out_even
) {
    int piv_idx = -1;
    for (size_t i = 0; i < basis.size(); ++i) {
        if (((basis[i] & pred_mask).popcnt() & 1) == 1) {
            piv_idx = static_cast<int>(i);
            break;
        }
    }
    if (piv_idx == -1) return false;

    Bits256 y = basis[static_cast<size_t>(piv_idx)];
    // Collect kernel of pred_mask (vectors preserving parity of y & pred_mask)
    vector<Bits256> ker;
    ker.reserve(basis.size());
    for (size_t i = 0; i < basis.size(); ++i) {
        if (static_cast<int>(i) == piv_idx) continue;
        Bits256 b = basis[i];
        if (((b & pred_mask).popcnt() & 1) == 1) b ^= basis[static_cast<size_t>(piv_idx)];
        ker.push_back(b);
    }

    if (randomize && !ker.empty()) {
        for (const Bits256& k : ker) {
            if (rng() & 1ULL) y ^= k;
        }
    }

    // Try to force even y.popcnt() if possible
    if ((y.popcnt() & 1) == 1) {
        for (const Bits256& k : ker) {
            if ((k.popcnt() & 1) == 1) {
                y ^= k;
                break;
            }
        }
    }

    out_y = y;
    out_even = (y.popcnt() & 1) == 0;
    return true;
}

// Greedy proper-TODD minimization (both pair z = p_a ^ p_b and single z = p_a with even |y|).
// When max_pairs == 0, runs an exhaustive scan of all pairs and single columns.
// When max_pairs > 0, samples up to max_pairs random pairs (and up to 48 single columns) per pass.
static void todd_minimize(
    vector<uint32_t>& cols,
    int r,
    mt19937_64& rng,
    bool randomize,
    chrono::steady_clock::time_point deadline,
    size_t max_pairs = 0
) {
    dedup_r_cols(cols);
    while (cols.size() >= 2 && cols.size() <= 254) {
        if (chrono::steady_clock::now() >= deadline) return;
        int m = static_cast<int>(cols.size());
        bool improved = false;
        size_t total_pairs = static_cast<size_t>(m) * static_cast<size_t>(m - 1) / 2;

        if (max_pairs > 0 && total_pairs > max_pairs) {
            for (size_t s = 0; s < max_pairs; ++s) {
                if (chrono::steady_clock::now() >= deadline) return;
                int a = static_cast<int>(rng() % static_cast<uint64_t>(m));
                int b = static_cast<int>(rng() % static_cast<uint64_t>(m - 1));
                if (b >= a) ++b;
                if (a > b) swap(a, b);
                uint32_t z = cols[static_cast<size_t>(a)] ^ cols[static_cast<size_t>(b)];
                auto basis = compute_xi_nullspace(cols, r, z);
                if (basis.empty()) continue;
                Bits256 pred = Bits256::single(a) | Bits256::single(b);
                Bits256 y;
                bool is_even = false;
                if (pick_todd_y(basis, pred, rng, randomize, y, is_even)) {
                    size_t old_sz = cols.size();
                    vector<uint32_t> cand = cols;
                    if (apply_todd_y(cand, z, y) && cand.size() < old_sz) {
                        cols = std::move(cand);
                        improved = true;
                        break;
                    }
                }
            }
        } else {
            // Build exhaustive list of pairs (a, b)
            vector<pair<int, int>> pairs;
            pairs.reserve(total_pairs);
            for (int a = 0; a < m; ++a) {
                for (int b = a + 1; b < m; ++b) pairs.emplace_back(a, b);
            }
            if (randomize) shuffle(pairs.begin(), pairs.end(), rng);

            for (const auto& [a, b] : pairs) {
                if (chrono::steady_clock::now() >= deadline) return;
                uint32_t z = cols[static_cast<size_t>(a)] ^ cols[static_cast<size_t>(b)];
                auto basis = compute_xi_nullspace(cols, r, z);
                if (basis.empty()) continue;
                Bits256 pred = Bits256::single(a) | Bits256::single(b);
                Bits256 y;
                bool is_even = false;
                if (pick_todd_y(basis, pred, rng, randomize, y, is_even)) {
                    size_t old_sz = cols.size();
                    vector<uint32_t> cand = cols;
                    if (apply_todd_y(cand, z, y) && cand.size() < old_sz) {
                        cols = std::move(cand);
                        improved = true;
                        break;
                    }
                }
            }
        }
        if (improved) continue;

        // Extended single-column TODD: z = p_a with even |y| and y[a] == 1 eliminates p_a (-1)!
        vector<int> idxs(static_cast<size_t>(m));
        iota(idxs.begin(), idxs.end(), 0);
        if (randomize) shuffle(idxs.begin(), idxs.end(), rng);
        size_t single_limit = (max_pairs > 0 && idxs.size() > 48) ? 48 : idxs.size();

        for (size_t s = 0; s < single_limit; ++s) {
            if (chrono::steady_clock::now() >= deadline) return;
            int a = idxs[s];
            uint32_t z = cols[static_cast<size_t>(a)];
            auto basis = compute_xi_nullspace(cols, r, z);
            if (basis.empty()) continue;
            Bits256 pred = Bits256::single(a);
            Bits256 y;
            bool is_even = false;
            if (pick_todd_y(basis, pred, rng, randomize, y, is_even) && is_even) {
                size_t old_sz = cols.size();
                vector<uint32_t> cand = cols;
                if (apply_todd_y(cand, z, y) && cand.size() < old_sz) {
                    cols = std::move(cand);
                    improved = true;
                    break;
                }
            }
        }

        if (!improved) break;
    }
}

// ---------------------------------------------------------------------------
// Hash-table Local Subset Repair (3->0, 3->1, 3->2, 2->1)
// ---------------------------------------------------------------------------
struct PairTable {
    vector<Sig2368> keys;
    vector<uint32_t> vals; // (u+1) | ((v+1)<<16); v==0 means single vector u; 0 means empty
    vector<uint8_t> used;
    size_t mask = 0;

    explicit PairTable(size_t expected) {
        size_t cap = 1024;
        while (cap < expected * 2 + 16) cap <<= 1;
        keys.resize(cap);
        vals.assign(cap, 0);
        used.assign(cap, 0);
        mask = cap - 1;
    }

    inline void insert(const Sig2368& sig, uint32_t u_idx, uint32_t v_idx_plus1) {
        size_t idx = static_cast<size_t>(sig.hash()) & mask;
        uint32_t enc = (u_idx + 1U) | (v_idx_plus1 << 16);
        while (used[idx]) {
            if (keys[idx] == sig) {
                // Prefer single-vector entry (upper 16 bits == 0) over pair entry
                if (v_idx_plus1 == 0 && (vals[idx] >> 16) != 0) vals[idx] = enc;
                return;
            }
            idx = (idx + 1) & mask;
        }
        used[idx] = 1;
        keys[idx] = sig;
        vals[idx] = enc;
    }

    inline uint32_t find(const Sig2368& sig) const {
        size_t idx = static_cast<size_t>(sig.hash()) & mask;
        while (used[idx]) {
            if (keys[idx] == sig) return vals[idx];
            idx = (idx + 1) & mask;
        }
        return 0;
    }
};

static bool local_subset_repair(
    vector<uint32_t>& cols,
    int r,
    mt19937_64& rng,
    chrono::steady_clock::time_point deadline
) {
    constexpr size_t MAX_CAND = 320;
    bool any_improved = false;

    while (cols.size() >= 2 && chrono::steady_clock::now() < deadline) {
        dedup_r_cols(cols);
        int m = static_cast<int>(cols.size());
        if (m < 2) break;

        // Build compact candidate pool C around current columns (capped by 2^r - 1 for small r)
        uint32_t max_v = (r >= 31) ? 0xFFFFFFFFU : ((1U << r) - 1U);
        const size_t target_cand = min<size_t>(MAX_CAND, max_v);
        vector<uint32_t> pool;
        pool.reserve(target_cand);
        auto add_cand = [&](uint32_t v) {
            if (v == 0 || pool.size() >= target_cand) return;
            if (find(pool.begin(), pool.end(), v) == pool.end()) pool.push_back(v);
        };
        for (uint32_t v : cols) add_cand(v);
        for (int i = 0; i < r; ++i) add_cand(1U << i);
        for (int a = 0; a < m && pool.size() < target_cand; ++a) {
            for (int b = a + 1; b < m && pool.size() < target_cand; ++b) {
                add_cand(cols[static_cast<size_t>(a)] ^ cols[static_cast<size_t>(b)]);
            }
        }
        while (pool.size() < target_cand && chrono::steady_clock::now() < deadline) {
            uint32_t v = static_cast<uint32_t>((rng() % max_v) + 1U);
            add_cand(v);
        }

        vector<Sig2368> csig(static_cast<size_t>(m));
        for (int i = 0; i < m; ++i) csig[static_cast<size_t>(i)] = compute_vec_sig(cols[static_cast<size_t>(i)], r);

        size_t p_sz = pool.size();
        vector<Sig2368> psig(p_sz);
        for (size_t i = 0; i < p_sz; ++i) psig[i] = compute_vec_sig(pool[i], r);

        // Build single + pair signature table
        PairTable table(p_sz + p_sz * (p_sz - 1) / 2);
        for (size_t i = 0; i < p_sz; ++i) {
            if (chrono::steady_clock::now() >= deadline) return any_improved;
            table.insert(psig[i], static_cast<uint32_t>(i), 0U);
        }
        for (size_t i = 0; i < p_sz; ++i) {
            if (chrono::steady_clock::now() >= deadline) return any_improved;
            for (size_t j = i + 1; j < p_sz; ++j) {
                table.insert(psig[i] ^ psig[j], static_cast<uint32_t>(i), static_cast<uint32_t>(j + 1));
            }
        }

        bool round_improved = false;

        // 1. Check 2 -> 1
        for (int a = 0; a < m && !round_improved; ++a) {
            if (chrono::steady_clock::now() >= deadline) return any_improved;
            for (int b = a + 1; b < m; ++b) {
                Sig2368 s2 = csig[static_cast<size_t>(a)] ^ csig[static_cast<size_t>(b)];
                uint32_t hit = table.find(s2);
                if (hit != 0 && (hit >> 16) == 0) {
                    uint32_t u = pool[(hit & 0xFFFFU) - 1U];
                    cols[static_cast<size_t>(a)] = u;
                    cols.erase(cols.begin() + b);
                    dedup_r_cols(cols);
                    round_improved = true;
                    break;
                }
            }
        }
        if (round_improved) {
            any_improved = true;
            continue;
        }

        // 2. Check 3 -> 0, 3 -> 1, 3 -> 2
        for (int a = 0; a < m && !round_improved; ++a) {
            if (chrono::steady_clock::now() >= deadline) return any_improved;
            for (int b = a + 1; b < m && !round_improved; ++b) {
                if (chrono::steady_clock::now() >= deadline) return any_improved;
                Sig2368 sab = csig[static_cast<size_t>(a)] ^ csig[static_cast<size_t>(b)];
                for (int c = b + 1; c < m; ++c) {
                    Sig2368 s3 = sab ^ csig[static_cast<size_t>(c)];
                    if (s3.is_zero()) {
                        cols.erase(cols.begin() + c);
                        cols.erase(cols.begin() + b);
                        cols.erase(cols.begin() + a);
                        dedup_r_cols(cols);
                        round_improved = true;
                        break;
                    }
                    uint32_t hit = table.find(s3);
                    if (hit != 0) {
                        uint32_t u = pool[(hit & 0xFFFFU) - 1U];
                        uint32_t vp1 = (hit >> 16);
                        cols[static_cast<size_t>(a)] = u;
                        if (vp1 != 0) {
                            cols[static_cast<size_t>(b)] = pool[vp1 - 1U];
                            cols.erase(cols.begin() + c);
                        } else {
                            cols.erase(cols.begin() + c);
                            cols.erase(cols.begin() + b);
                        }
                        dedup_r_cols(cols);
                        round_improved = true;
                        break;
                    }
                }
            }
        }
        if (round_improved) {
            any_improved = true;
            continue;
        }
        break;
    }
    return any_improved;
}

// Apply a signature-preserving perturbation (neutral/slight-growth TODD move)
static bool perturb_signature_preserving(
    vector<uint32_t>& cols,
    int r,
    mt19937_64& rng,
    chrono::steady_clock::time_point deadline
) {
    int m = static_cast<int>(cols.size());
    if (m < 2 || m > 252) return false;

    for (int tries = 0; tries < 8; ++tries) {
        if (chrono::steady_clock::now() >= deadline) return false;
        int a = static_cast<int>(rng() % static_cast<uint64_t>(m));
        int b = static_cast<int>(rng() % static_cast<uint64_t>(m));
        if (a == b) continue;
        uint32_t z = cols[static_cast<size_t>(a)] ^ cols[static_cast<size_t>(b)];
        if ((rng() & 3ULL) == 0ULL && m >= 3) {
            // Occasionally perturb along a 3-column XOR
            int c = static_cast<int>(rng() % static_cast<uint64_t>(m));
            if (c != a && c != b) z ^= cols[static_cast<size_t>(c)];
        }
        if (z == 0) continue;

        auto basis = compute_xi_nullspace(cols, r, z);
        if (basis.empty()) continue;

        Bits256 y;
        for (const Bits256& bv : basis) {
            if (rng() & 1ULL) y ^= bv;
        }
        if (y.is_zero()) y = basis[rng() % basis.size()];
        // Avoid growing past 252 columns
        if ((y.popcnt() & 1) == 1 && m >= 252) continue;

        vector<uint32_t> cand = cols;
        if (apply_todd_y(cand, z, y)) {
            cols = std::move(cand);
            return true;
        }
    }
    return false;
}

// ---------------------------------------------------------------------------
// Main Multi-Start LNS / Simulated Annealing + TODD Driver for One Block
// ---------------------------------------------------------------------------
struct SolveResult {
    vector<uint32_t> best_cols;
    int best_m = 0;
    double runtime_s = 0.0;
    bool sig_verified = false;
    int restarts = 0;
    int iters = 0;
    int threads = 1;
};

static SolveResult solve_block_lns(
    const ReducedSystem& sys,
    const vector<vector<uint8_t>>& orig_n_cols,
    double timeout_s,
    uint64_t seed
) {
    auto t_start = chrono::steady_clock::now();
    auto deadline = t_start + chrono::duration_cast<chrono::steady_clock::duration>(chrono::duration<double>(timeout_s));
    mt19937_64 init_rng(seed);

    int r = sys.rank;
    vector<uint32_t> start_cols = sys.reduced_cols;
    dedup_r_cols(start_cols);
    Sig2368 target_sig = compute_set_sig(start_cols, r);

    vector<uint32_t> best_cols = start_cols;
    vector<uint32_t> cur_cols = start_cols;

    // 1. Exact deterministic exhaustive algebraic reduction first
    todd_minimize(cur_cols, r, init_rng, false, deadline, 0);
    local_subset_repair(cur_cols, r, init_rng, deadline);
    todd_minimize(cur_cols, r, init_rng, false, deadline, 0);
    if (cur_cols.size() < best_cols.size() && compute_set_sig(cur_cols, r) == target_sig) {
        best_cols = cur_cols;
    }

    // 2. Parallel multi-start LNS / Simulated Annealing loop (skip trivial m<=r / dummy blocks)
    unsigned n_hw = thread::hardware_concurrency();
    unsigned n_workers = min(max(1U, n_hw), 8U);
    atomic<int> shared_best_m{static_cast<int>(best_cols.size())};
    atomic<int> total_restarts{0};
    atomic<int> total_iters{0};
    mutex best_mtx;

    if (start_cols.size() >= 2 && start_cols.size() > static_cast<size_t>(r) && chrono::steady_clock::now() < deadline) {
        constexpr size_t SAMPLE_PAIRS = 256;
        auto worker_fn = [&](unsigned tid) {
            mt19937_64 rng(seed ^ (static_cast<uint64_t>(tid + 1U) * 0x9e3779b97f4a7c15ULL));
            int local_restarts = 0;
            int local_iters = 0;

            while (chrono::steady_clock::now() < deadline) {
                int r_id = ++local_restarts;
                vector<uint32_t> w_cur;
                if ((r_id + static_cast<int>(tid)) % 3 == 0) {
                    w_cur = start_cols;
                } else {
                    lock_guard<mutex> lk(best_mtx);
                    w_cur = best_cols;
                }
                double temp = 1.6;
                constexpr double cool = 0.96;

                for (int step = 0; step < 30 && chrono::steady_clock::now() < deadline; ++step) {
                    ++local_iters;
                    vector<uint32_t> next_cols = w_cur;

                    // Destroy / Perturb: 1..3 signature-preserving TODD moves
                    int k_moves = 1 + static_cast<int>(rng() % 3ULL);
                    bool moved = false;
                    for (int k = 0; k < k_moves; ++k) {
                        if (chrono::steady_clock::now() >= deadline) break;
                        moved |= perturb_signature_preserving(next_cols, r, rng, deadline);
                    }
                    if (!moved || chrono::steady_clock::now() >= deadline) continue;

                    // Repair / Minimize: fast sampled pair TODD + conditional subset repair
                    todd_minimize(next_cols, r, rng, true, deadline, SAMPLE_PAIRS);
                    int gbest = shared_best_m.load(memory_order_relaxed);
                    if (chrono::steady_clock::now() < deadline && static_cast<int>(next_cols.size()) <= gbest + 3) {
                        local_subset_repair(next_cols, r, rng, deadline);
                        if (chrono::steady_clock::now() < deadline) {
                            todd_minimize(next_cols, r, rng, true, deadline, SAMPLE_PAIRS);
                        }
                    }

                    if (compute_set_sig(next_cols, r) != target_sig) {
                        continue; // safety guard
                    }

                    // Strict global improvement: run one full exhaustive polish pass before committing
                    if (static_cast<int>(next_cols.size()) < shared_best_m.load(memory_order_relaxed)) {
                        vector<uint32_t> polished = next_cols;
                        todd_minimize(polished, r, rng, true, deadline, 0);
                        if (chrono::steady_clock::now() < deadline) {
                            local_subset_repair(polished, r, rng, deadline);
                        }
                        if (chrono::steady_clock::now() < deadline) {
                            todd_minimize(polished, r, rng, true, deadline, 0);
                        }
                        if (compute_set_sig(polished, r) == target_sig && polished.size() <= next_cols.size()) {
                            next_cols = std::move(polished);
                        }
                        lock_guard<mutex> lk(best_mtx);
                        if (static_cast<int>(next_cols.size()) < shared_best_m.load(memory_order_relaxed)) {
                            best_cols = next_cols;
                            shared_best_m.store(static_cast<int>(best_cols.size()), memory_order_relaxed);
                        }
                    }

                    int delta = static_cast<int>(next_cols.size()) - static_cast<int>(w_cur.size());
                    bool accept = (delta <= 0);
                    if (!accept) {
                        double u = static_cast<double>(rng() >> 11) * (1.0 / 9007199254740992.0);
                        accept = (u < exp(-static_cast<double>(delta) / max(0.05, temp)));
                    }
                    if (accept) {
                        w_cur = std::move(next_cols);
                    }
                    temp *= cool;
                }
            }

            total_restarts.fetch_add(local_restarts, memory_order_relaxed);
            total_iters.fetch_add(local_iters, memory_order_relaxed);
        };

        vector<thread> workers;
        workers.reserve(n_workers);
        for (unsigned tid = 0; tid < n_workers; ++tid) {
            workers.emplace_back(worker_fn, tid);
        }
        for (auto& th : workers) th.join();
    } else {
        n_workers = 1;
    }

    // Strict end-to-end verification on both r-bit and full n-qubit signatures
    bool r_ok = (compute_set_sig(best_cols, r) == target_sig);
    auto best_n_cols = reconstruct_n_cols(sys, best_cols);
    bool n_ok = (full_n_signature(best_n_cols, sys.n) == full_n_signature(orig_n_cols, sys.n));

    SolveResult res;
    res.best_cols = std::move(best_cols);
    res.best_m = static_cast<int>(res.best_cols.size());
    res.runtime_s = chrono::duration<double>(chrono::steady_clock::now() - t_start).count();
    res.sig_verified = (r_ok && n_ok);
    res.restarts = total_restarts.load(memory_order_relaxed);
    res.iters = total_iters.load(memory_order_relaxed);
    res.threads = static_cast<int>(n_workers);
    return res;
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
    string blocks_dir = "results/blocks_zx";
    string out_json = "results/lns_improvements.json";
    double timeout_s = 15.0;
    if (argc >= 2) blocks_dir = argv[1];
    if (argc >= 3) out_json = argv[2];
    if (argc >= 4) timeout_s = stod(argv[3]);

    struct TargetSpec {
        string file;
        int block_index;
    };

    vector<TargetSpec> targets = {
        {"gf2^4_mult.json", 0},
        {"gf2^4_mult.json", 1},
        {"gf2^4_mult_orig.json", 2},
        {"gf2^4_mult_orig.json", 5},
        {"csum_mux_9.json", 0},
        {"csum_mux_9.json", 3},
    };

    struct SummaryEntry {
        string circuit;
        int block_index = 0;
        string source;
        int rank = 0;
        int orig_m = 0;
        int best_m = 0;
        int saved = 0;
        int restarts = 0;
        int total_iters = 0;
        int threads = 1;
        double runtime_s = 0.0;
        bool sig_verified = false;
        vector<int> qubits_used;
        vector<vector<uint8_t>> new_p_cols;
    };

    vector<SummaryEntry> entries;
    uint64_t base_seed = 0xC0FFEE20261221ULL;

    for (size_t tidx = 0; tidx < targets.size(); ++tidx) {
        const auto& spec = targets[tidx];
        filesystem::path fpath = filesystem::path(blocks_dir) / spec.file;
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

        const JsonValue* blk = nullptr;
        for (const auto& b : blocks) {
            if (static_cast<int>(b.get("block_index")->ival) == spec.block_index) {
                blk = &b;
                break;
            }
        }
        if (blk == nullptr) {
            cerr << "Missing block_index " << spec.block_index << " in " << fpath << "\n";
            return 1;
        }

        int n = static_cast<int>(blk->get("n_qubits")->ival);
        string src = blk->get("source") ? blk->get("source")->sval : "";
        vector<int> qubits_used;
        for (const auto& qv : blk->get("qubits_used")->arr) {
            qubits_used.push_back(static_cast<int>(qv.ival));
        }

        const auto& rows_arr = blk->get("parity_matrix_rows")->arr;
        int orig_m = rows_arr.empty() ? 0 : static_cast<int>(rows_arr[0].arr.size());
        vector<vector<uint8_t>> cols(static_cast<size_t>(orig_m), vector<uint8_t>(static_cast<size_t>(n), 0));
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < orig_m; ++j) {
                cols[static_cast<size_t>(j)][static_cast<size_t>(i)] =
                    static_cast<uint8_t>(rows_arr[static_cast<size_t>(i)].arr[static_cast<size_t>(j)].ival & 1);
            }
        }

        auto dedup_cols = deduplicate_n_cols(cols, n);
        ReducedSystem sys = row_reduce_f2(dedup_cols, n, orig_m);

        if (sys.rank > 24) {
            cerr << "Rank " << sys.rank << " > 24 exceeds Sig2368 capacity\n";
            return 1;
        }
        if (sys.dedup_m > 254) {
            cerr << "dedup_m " << sys.dedup_m << " > 254 exceeds Bits256 bitset capacity\n";
            return 1;
        }

        cout << "[LNS] " << cname << " block " << spec.block_index
             << " (r=" << sys.rank << ", orig_m=" << orig_m
             << ", dedup_m=" << sys.dedup_m << ", source=" << src << ") ..." << flush;

        SolveResult sres = solve_block_lns(sys, cols, timeout_s, base_seed + tidx * 1337ULL);
        auto new_p_cols = reconstruct_n_cols(sys, sres.best_cols);

        cout << " best_m=" << sres.best_m
             << " (saved " << (orig_m - sres.best_m) << ")"
             << " threads=" << sres.threads
             << " restarts=" << sres.restarts
             << " total_iters=" << sres.iters
             << " verified=" << (sres.sig_verified ? "YES" : "NO")
             << " (" << fixed << setprecision(2) << sres.runtime_s << "s)\n";

        SummaryEntry ent;
        ent.circuit = cname;
        ent.block_index = spec.block_index;
        ent.source = src;
        ent.rank = sys.rank;
        ent.orig_m = orig_m;
        ent.best_m = sres.best_m;
        ent.saved = orig_m - sres.best_m;
        ent.restarts = sres.restarts;
        ent.total_iters = sres.iters;
        ent.threads = sres.threads;
        ent.runtime_s = sres.runtime_s;
        ent.sig_verified = sres.sig_verified;
        ent.qubits_used = std::move(qubits_used);
        ent.new_p_cols = std::move(new_p_cols);
        entries.push_back(std::move(ent));
    }

    // Print compact summary table
    cout << "\nCircuit         | Block |  r | Orig_m | Best_m | Saved | Runtime_s | Sig_Verified\n";
    cout << "----------------+-------+----+--------+--------+-------+-----------+-------------\n";
    for (const auto& e : entries) {
        cout << left << setw(15) << e.circuit << " | "
             << right << setw(5) << e.block_index << " | "
             << setw(2) << e.rank << " | "
             << setw(6) << e.orig_m << " | "
             << setw(6) << e.best_m << " | "
             << setw(5) << e.saved << " | "
             << fixed << setprecision(2) << setw(9) << e.runtime_s << " | "
             << left << setw(12) << (e.sig_verified ? "TRUE" : "FALSE") << "\n";
    }
    cout << "\n";

    // Write ./results/lns_improvements.json
    ofstream ofs(out_json);
    ofs << "{\n  \"improvements\": [\n";
    bool first_imp = true;
    for (const auto& e : entries) {
        if (e.saved <= 0 || !e.sig_verified) continue;
        if (!first_imp) ofs << ",\n";
        first_imp = false;
        ofs << "    {\n";
        ofs << "      \"circuit\": \"" << json_escape(e.circuit) << "\",\n";
        ofs << "      \"block_index\": " << e.block_index << ",\n";
        ofs << "      \"source\": \"" << json_escape(e.source) << "\",\n";
        ofs << "      \"rank\": " << e.rank << ",\n";
        ofs << "      \"orig_m\": " << e.orig_m << ",\n";
        ofs << "      \"best_m\": " << e.best_m << ",\n";
        ofs << "      \"saved\": " << e.saved << ",\n";
        ofs << "      \"runtime_s\": " << fixed << setprecision(2) << e.runtime_s << ",\n";
        ofs << "      \"sig_verified\": true,\n";
        ofs << "      \"qubits_used\": [";
        for (size_t k = 0; k < e.qubits_used.size(); ++k) {
            if (k > 0) ofs << ", ";
            ofs << e.qubits_used[k];
        }
        ofs << "],\n";
        ofs << "      \"new_parity_cols\": [\n";
        for (size_t j = 0; j < e.new_p_cols.size(); ++j) {
            ofs << "        [";
            for (size_t i = 0; i < e.new_p_cols[j].size(); ++i) {
                if (i > 0) ofs << ", ";
                ofs << static_cast<int>(e.new_p_cols[j][i]);
            }
            ofs << "]" << (j + 1 < e.new_p_cols.size() ? "," : "") << "\n";
        }
        ofs << "      ]\n";
        ofs << "    }";
    }
    ofs << "\n  ],\n  \"summary\": [\n";
    for (size_t i = 0; i < entries.size(); ++i) {
        const auto& e = entries[i];
        ofs << "    {\n";
        ofs << "      \"circuit\": \"" << json_escape(e.circuit) << "\",\n";
        ofs << "      \"block_index\": " << e.block_index << ",\n";
        ofs << "      \"source\": \"" << json_escape(e.source) << "\",\n";
        ofs << "      \"rank\": " << e.rank << ",\n";
        ofs << "      \"orig_m\": " << e.orig_m << ",\n";
        ofs << "      \"best_m\": " << e.best_m << ",\n";
        ofs << "      \"saved\": " << e.saved << ",\n";
        ofs << "      \"restarts\": " << e.restarts << ",\n";
        ofs << "      \"total_iters\": " << e.total_iters << ",\n";
        ofs << "      \"threads\": " << e.threads << ",\n";
        ofs << "      \"runtime_s\": " << fixed << setprecision(2) << e.runtime_s << ",\n";
        ofs << "      \"sig_verified\": " << (e.sig_verified ? "true" : "false") << "\n";
        ofs << "    }" << (i + 1 < entries.size() ? "," : "") << "\n";
    }
    ofs << "  ]\n}\n";

    return 0;
}
