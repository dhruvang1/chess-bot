#pragma once
#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#ifdef __ARM_NEON
#include <arm_neon.h>
#elif defined(__AVX2__)
#include <immintrin.h>
#endif

// ---------------------------------------------------------------------------
// Architecture: HalfKAv2-HM with horizontally-mirrored king buckets
//   Input  : 768 × 16 king buckets = 12,288 features per perspective
//   Hidden : 1280 neurons (SCReLU activation)
//   Output : 8 material-count buckets (one selected per position)
//
// Mirroring rule (mirrors bullet's ChessBucketsMirrored):
//   When the king is on files e–h (kingside), all piece squares are
//   horizontally flipped so the king always lands on files a–d.
//   Kings on files a–d are left as-is. This halves the king-square
//   dimension from 64 to 32 post-mirror squares.
//
// King bucket layout (32 post-mirror squares → 16 buckets):
//   Back ranks get full file granularity;
//   middle ranks use file pairs; advanced ranks share bucket pairs
//   across 2 ranks. Halving 32→16 doubles training examples per L0
//   row with equal parameter count to a 32-bucket/512-hidden net.
//     rank 1: 4 individual buckets (castled king)
//     rank 2: 4 individual buckets (luft positions)
//     rank 3–4: file pairs (2 buckets each rank)
//     rank 5–6: file pairs, rank-paired (share buckets)
//     rank 7–8: file pairs, rank-paired (share buckets)
//
// Output bucket formula (mirrors bullet's MaterialCount<8>):
//   bucket = (popcount(occupied) - 2) / 4
//   Pass occupied = allWhite | allBlack to nnueForward().
// ---------------------------------------------------------------------------

static constexpr int NNUE_INPUT          = 12288; // 768 * 16
static constexpr int NNUE_HIDDEN         = 1280;
static constexpr int NNUE_OUTPUT_BUCKETS = 8;
static constexpr int NNUE_QA             = 255;
static constexpr int NNUE_QB             = 64;
static constexpr int NNUE_SCALE          = 400;

struct alignas(64) NNUEWeights {
    int16_t l0w[NNUE_INPUT][NNUE_HIDDEN];          // 12288 × 1280 feature weights
    int16_t l0b[NNUE_HIDDEN];                       // hidden bias
    int16_t l1w[NNUE_OUTPUT_BUCKETS][2 * NNUE_HIDDEN];  // 8 × 2560, saved as [buckets][neurons]
    int16_t l1b[NNUE_OUTPUT_BUCKETS];               // 8 output biases
};

// A network file is these four arrays back to back (bullet's quantised.bin), zero-padded by
// the trainer to a multiple of 64 bytes. NNUE_PAYLOAD_BYTES is the smallest valid file.
static constexpr size_t NNUE_PAYLOAD_BYTES =
    sizeof(NNUEWeights::l0w) + sizeof(NNUEWeights::l0b) +
    sizeof(NNUEWeights::l1w) + sizeof(NNUEWeights::l1b);
static_assert(offsetof(NNUEWeights, l0b) == sizeof(NNUEWeights::l0w) &&
              offsetof(NNUEWeights, l1w) == offsetof(NNUEWeights, l0b) + sizeof(NNUEWeights::l0b) &&
              offsetof(NNUEWeights, l1b) == offsetof(NNUEWeights, l1w) + sizeof(NNUEWeights::l1w),
              "NNUEWeights must have no padding between members: it is overlaid on the file bytes");

// ---------------------------------------------------------------------------
// Network storage
//
// The default net is compiled into the executable (incbin, as Stockfish and Berserk do), so
// the binary runs standalone. It can be replaced at runtime with `--nnue <path>` or
// `setoption name NNUEPath value <path>`; both go through loadNNUE() below.
//
// Build-time: -DEVALFILE=\"/abs/path/net.bin\" picks the embedded file (CMake: -DEVALFILE=...,
// default nnue/quantised.bin). -DNNUE_EMBEDDING_OFF builds without one (tests, MSVC).
// The embed emits global asm symbols, so this header must be compiled into one TU only.
// ---------------------------------------------------------------------------
#if defined(_MSC_VER) && !defined(NNUE_EMBEDDING_OFF)
#define NNUE_EMBEDDING_OFF
#endif

#ifndef NNUE_EMBEDDING_OFF
#ifndef EVALFILE
#define EVALFILE "nnue/quantised.bin"   // resolved against the assembler's cwd: build from the repo root
#endif
#define INCBIN_SILENCE_BITCODE_WARNING
#define INCBIN_ALIGNMENT_INDEX 6        // 64 bytes: every 2560-byte weight row starts on a cache line
#include "incbin.h"
INCBIN(EmbeddedNNUE, EVALFILE);         // -> gEmbeddedNNUEData[], gEmbeddedNNUEEnd, gEmbeddedNNUESize
#endif

// The active net. Points into the embedded blob (read-only, zero-copy) or into nnueOwned.
// Only valid while nnueLoaded is true; every hot path already checks that flag.
static const NNUEWeights* nnueWeights = nullptr;
static bool nnueLoaded = false;
static std::unique_ptr<NNUEWeights> nnueOwned;   // backing store when the net isn't the embedded blob
static std::string nnueSource;                   // "embedded" or the file path, for `info string`
static std::string nnueIdCache;                 // lazily computed nnueId() of the active net

// Raw network output per position, shared by all search threads. Slot = (upper 32 hash bits << 32) | output,
// so key and value are read and written as one word and a racing thread can never see a torn pair.
constexpr int      EVAL_CACHE_BITS = 18;   // 2 MB: stays in L2, a bigger table measured no faster
constexpr uint64_t EVAL_CACHE_MASK = (1ull << EVAL_CACHE_BITS) - 1;
static std::atomic<uint64_t> gEvalCache[1ull << EVAL_CACHE_BITS];

// Outputs belong to one net: drop them whenever the active net changes.
inline void clearEvalCache() {
    for (auto& e : gEvalCache) e.store(0, std::memory_order_relaxed);
}

inline bool nnueFail(std::string* err, const std::string& msg) {
    if (err) *err = msg;
    return false;
}

inline bool nnueSizeOk(size_t bytes) {
    return bytes >= NNUE_PAYLOAD_BYTES && bytes < NNUE_PAYLOAD_BYTES + 64;
}

inline std::string nnueSizeMismatch(size_t bytes) {
    return "size is " + std::to_string(bytes) + " bytes, expected " + std::to_string(NNUE_PAYLOAD_BYTES) +
           " (+ up to 63 padding) for " + std::to_string(NNUE_HIDDEN) + " hidden / " +
           std::to_string(NNUE_OUTPUT_BUCKETS) + " output buckets: wrong architecture?";
}

inline bool hasEmbeddedNNUE() {
#ifdef NNUE_EMBEDDING_OFF
    return false;
#else
    return true;
#endif
}

// Switch to the network compiled into the binary.
inline bool useEmbeddedNNUE(std::string* err = nullptr) {
#ifdef NNUE_EMBEDDING_OFF
    return nnueFail(err, "this build has no embedded network (NNUE_EMBEDDING_OFF)");
#else
    const size_t size = gEmbeddedNNUESize;
    if (!nnueSizeOk(size)) return nnueFail(err, "embedded network " + nnueSizeMismatch(size));
    if (reinterpret_cast<uintptr_t>(gEmbeddedNNUEData) % alignof(NNUEWeights) == 0) {
        nnueWeights = reinterpret_cast<const NNUEWeights*>(gEmbeddedNNUEData);
        nnueOwned.reset();
    } else {
        // Defensive: the linker honoured INCBIN_ALIGNMENT_INDEX on every target seen so far.
        std::unique_ptr<NNUEWeights> copy(new NNUEWeights);
        std::memcpy(copy.get(), gEmbeddedNNUEData, NNUE_PAYLOAD_BYTES);
        nnueWeights = copy.get();
        nnueOwned = std::move(copy);
    }
    nnueSource = "embedded";
    nnueIdCache.clear();
    clearEvalCache();
    nnueLoaded = true;
    return true;
#endif
}

// Load a network file, replacing the active net. All-or-nothing: on failure (missing file,
// wrong size, short read) the previously active net stays in place and `err` says why.
inline bool loadNNUE(const std::string& path, std::string* err = nullptr) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return nnueFail(err, "cannot open " + path);
    const std::streamoff size = f.tellg();
    if (size < 0 || !nnueSizeOk((size_t)size)) return nnueFail(err, path + ": " + nnueSizeMismatch((size_t)size));
    f.seekg(0);
    std::unique_ptr<NNUEWeights> buf(new NNUEWeights);   // over-aligned new: 64-byte aligned, not zeroed
    if (!f.read(reinterpret_cast<char*>(buf.get()), NNUE_PAYLOAD_BYTES))
        return nnueFail(err, "read error: " + path);
    nnueWeights = buf.get();
    nnueOwned = std::move(buf);    // frees the previous heap net, if there was one
    nnueSource = path;
    nnueIdCache.clear();
    clearEvalCache();
    nnueLoaded = true;
    return true;
}

// Short content hash naming a net, in the spirit of Stockfish's nn-<hash>.nnue: our files are
// all called quantised.bin, so the name says nothing, but the same weights always get the same id
// (embedded, loaded from any path, with or without trainer padding). Not cryptographic and not
// comparable with sha256sum: it exists to tell nets apart in logs and `uci` output.
inline std::string nnueIdOf(const NNUEWeights* w) {
    const unsigned char* p = reinterpret_cast<const unsigned char*>(w);
    constexpr uint64_t K = 0x9E3779B97F4A7C15ULL;
    uint64_t h[4] = {K, K * 3, K * 5, K * 7};
    auto rotl = [](uint64_t x, int r) { return (x << r) | (x >> (64 - r)); };
    size_t i = 0;
    for (; i + 32 <= NNUE_PAYLOAD_BYTES; i += 32) {
        for (int k = 0; k < 4; k++) {
            uint64_t x;
            std::memcpy(&x, p + i + 8 * k, 8);
            h[k] = rotl((h[k] ^ x) * K, 31);
        }
    }
    for (; i < NNUE_PAYLOAD_BYTES; i++) h[0] = rotl((h[0] ^ p[i]) * K, 31);
    uint64_t f = h[0] ^ rotl(h[1], 13) ^ rotl(h[2], 27) ^ rotl(h[3], 41);
    f ^= f >> 33;  f *= 0xFF51AFD7ED558CCDULL;  f ^= f >> 33;
    char buf[32];
    std::snprintf(buf, sizeof buf, "nn-%012llx", (unsigned long long)(f & 0xFFFFFFFFFFFFULL));
    return buf;
}

// Id of the active net (empty if none). Computed on first use: hashing touches all 31 MB.
inline const std::string& nnueId() {
    if (nnueIdCache.empty() && nnueLoaded) nnueIdCache = nnueIdOf(nnueWeights);
    return nnueIdCache;
}

// Id of the net compiled into the binary, independent of what is currently active
// (the advertised default of the NNUEPath option). Empty if the build has none.
inline const std::string& nnueEmbeddedId() {
    static const std::string id = []() -> std::string {
#ifdef NNUE_EMBEDDING_OFF
        return "";
#else
        if (!nnueSizeOk(gEmbeddedNNUESize)) return "";
        return nnueIdOf(reinterpret_cast<const NNUEWeights*>(gEmbeddedNNUEData));
#endif
    }();
    return id;
}

// One line for `info string`, e.g. "nn-5c1f0a9e3b7d (30MiB, (12288, 1280, 8)) from embedded".
inline std::string nnueDescription() {
    return nnueId() + " (" + std::to_string(NNUE_PAYLOAD_BYTES >> 20) + "MiB, (" + std::to_string(NNUE_INPUT) +
           ", " + std::to_string(NNUE_HIDDEN) + ", " + std::to_string(NNUE_OUTPUT_BUCKETS) + ")) from " + nnueSource;
}

// ---------------------------------------------------------------------------
// King bucket helpers
//
// FILE_MIRROR maps each file (0-7) to its mirrored index (0-3):
//   file 0(a)→0, 1(b)→1, 2(c)→2, 3(d)→3, 4(e)→3, 5(f)→2, 6(g)→1, 7(h)→0
//
// BUCKET_LAYOUT maps 32 post-mirror squares (rank*4 + mirrored_file) to
//   16 buckets. Mirrors bullet's BUCKET_LAYOUT in halfkav2-1024.rs exactly.
//
// kingBucket(sq): maps the king's actual board square to bucket index 0-15.
//   Step 1: post-mirror square = rank * 4 + FILE_MIRROR[file]  (0-31)
//   Step 2: BUCKET_LAYOUT[post-mirror square]                   (0-15)
//
// kingFlip(sq): XOR mask applied to the low 3 bits of a feature index,
//   which flips the piece square's file.
//   flip = 7 when king is on files e-h (kingside) → mirror piece squares
//   flip = 0 when king is on files a-d (queenside) → no mirror
// ---------------------------------------------------------------------------
static constexpr int FILE_MIRROR[8] = {0, 1, 2, 3, 3, 2, 1, 0};

// clang-format off
static constexpr int BUCKET_LAYOUT[32] = {
     0,  1,  2,  3,  // rank 1: 4 individual (castled king, file critical)
     4,  5,  6,  7,  // rank 2: 4 individual (luft positions, still file-sensitive)
     8,  8,  9,  9,  // rank 3: file pairs
    10, 10, 11, 11,  // rank 4: file pairs
    12, 12, 13, 13,  // rank 5: file pairs } rank pair (ranks 5-6 share)
    12, 12, 13, 13,  // rank 6:           }
    14, 14, 15, 15,  // rank 7: file pairs } rank pair (ranks 7-8 share)
    14, 14, 15, 15,  // rank 8:           }
};
// clang-format on

inline int kingBucket(int kingSq) {
    int postMirrorSq = (kingSq / 8) * 4 + FILE_MIRROR[kingSq % 8];
    return BUCKET_LAYOUT[postMirrorSq];
}

inline int kingFlip(int kingSq) {
    return (kingSq % 8 > 3) ? 7 : 0;
}

inline int pieceTypeIndex(char c) {
    switch (c | 32) {
        case 'p': return 0;
        case 'n': return 1;
        case 'b': return 2;
        case 'r': return 3;
        case 'q': return 4;
        case 'k': return 5;
        default:  return -1;
    }
}

// ---------------------------------------------------------------------------
// Feature indices — king-aware HalfKAv2
//
// White accumulator (white's perspective) uses wKingSq.
// Black accumulator (black's perspective) uses bKingSq.
//
// Base feature (Chess768):
//   own piece  → offset 0,   opponent piece → offset 384   (white perspective)
//   own piece  → offset 0,   opponent piece → offset 384   (black perspective,
//       using sq^56 to flip rank so black's rank-1 maps to white's rank-1)
//
// Final index = 768 * kingBucket(kingSq) + (base ^ kingFlip(kingSq))
//   The XOR flips the file bits of the piece square when the king is on kingside.
// ---------------------------------------------------------------------------
inline void getFeatureIndices(char piece, int sq, int wKingSq, int bKingSq,
                              int& whiteIdx, int& blackIdx) {
    int pt = pieceTypeIndex(piece);
    bool isWhite = (piece >= 'A' && piece <= 'Z');

    int wBase = (isWhite ? 0 : 384) + pt * 64 + sq;
    int bBase = (isWhite ? 384 : 0) + pt * 64 + (sq ^ 56);

    whiteIdx = 768 * kingBucket(wKingSq) + (wBase ^ kingFlip(wKingSq));
    // Black perspective: flip bKingSq into black's coordinate system (back rank = rank 0)
    int bkFlipped = bKingSq ^ 56;
    blackIdx = 768 * kingBucket(bkFlipped) + (bBase ^ kingFlip(bkFlipped));
}

inline void accAdd(int16_t* acc, int featureIdx) {
    const int16_t* row = nnueWeights->l0w[featureIdx];
    for (int i = 0; i < NNUE_HIDDEN; i++)
        acc[i] += row[i];
}

inline void accSub(int16_t* acc, int featureIdx) {
    const int16_t* row = nnueWeights->l0w[featureIdx];
    for (int i = 0; i < NNUE_HIDDEN; i++)
        acc[i] -= row[i];
}

// Fused quiet update: acc += w[add1] - w[sub1]  (one combined pass, half the bandwidth)
inline void accFusedQuiet(int16_t* acc, int sub1, int add1) {
    const int16_t* rowSub = nnueWeights->l0w[sub1];
    const int16_t* rowAdd = nnueWeights->l0w[add1];
    for (int i = 0; i < NNUE_HIDDEN; i++)
        acc[i] += static_cast<int16_t>(rowAdd[i] - rowSub[i]);
}

// Fused capture update: acc += w[add1] - w[sub1] - w[sub2]  (one pass, two-thirds the bandwidth)
inline void accFusedCapture(int16_t* acc, int sub1, int sub2, int add1) {
    const int16_t* rowSub1 = nnueWeights->l0w[sub1];
    const int16_t* rowSub2 = nnueWeights->l0w[sub2];
    const int16_t* rowAdd  = nnueWeights->l0w[add1];
    for (int i = 0; i < NNUE_HIDDEN; i++)
        acc[i] += static_cast<int16_t>(rowAdd[i] - rowSub1[i] - rowSub2[i]);
}

// Seeded fused update: dst = src + w[add1] - w[sub1]  (capture form takes a second
// sub). One pass over the whole accumulator, reading the previous state from src,
// so the lazy stack applies its first delta straight off the last valid ply
// without a separate copy. Weight delta is truncated to int16 before the add.
inline void accFusedQuietFrom(int16_t* __restrict__ dst, const int16_t* __restrict__ src,
                              int sub1, int add1) {
    const int16_t* rowSub = nnueWeights->l0w[sub1];
    const int16_t* rowAdd = nnueWeights->l0w[add1];
    for (int i = 0; i < NNUE_HIDDEN; i++)
        dst[i] = static_cast<int16_t>(src[i] + static_cast<int16_t>(rowAdd[i] - rowSub[i]));
}

inline void accFusedCaptureFrom(int16_t* __restrict__ dst, const int16_t* __restrict__ src,
                                int sub1, int sub2, int add1) {
    const int16_t* rowSub1 = nnueWeights->l0w[sub1];
    const int16_t* rowSub2 = nnueWeights->l0w[sub2];
    const int16_t* rowAdd  = nnueWeights->l0w[add1];
    for (int i = 0; i < NNUE_HIDDEN; i++)
        dst[i] = static_cast<int16_t>(src[i] + static_cast<int16_t>(rowAdd[i] - rowSub1[i] - rowSub2[i]));
}

// Applies n pending fused deltas (D has sub1, sub2 (-1 = none), add1) to dst = src in
// register tiles: each tile of the accumulator is loaded once, takes every delta, and is
// stored once, instead of one load/store pass over the whole accumulator per delta.
// int16 arithmetic wraps, so the result is bit-identical to applying the deltas in turn.
#ifdef __ARM_NEON
template <class D>
inline void accApplyMany(int16_t* __restrict__ dst, const int16_t* __restrict__ src,
                         const D* d, int n) {
    constexpr int REGS = 16, TILE = REGS * 8;
    static_assert(NNUE_HIDDEN % TILE == 0, "hidden size must be a multiple of the tile");
    for (int t = 0; t < NNUE_HIDDEN; t += TILE) {
        int16x8_t r[REGS];
        for (int j = 0; j < REGS; j++) r[j] = vld1q_s16(src + t + j * 8);
        for (int k = 0; k < n; k++) {
            const int16_t* add = nnueWeights->l0w[d[k].add1] + t;
            const int16_t* sb1 = nnueWeights->l0w[d[k].sub1] + t;
            for (int j = 0; j < REGS; j++)
                r[j] = vaddq_s16(r[j], vsubq_s16(vld1q_s16(add + j * 8), vld1q_s16(sb1 + j * 8)));
            if (d[k].sub2 != -1) {
                const int16_t* sb2 = nnueWeights->l0w[d[k].sub2] + t;
                for (int j = 0; j < REGS; j++) r[j] = vsubq_s16(r[j], vld1q_s16(sb2 + j * 8));
            }
        }
        for (int j = 0; j < REGS; j++) vst1q_s16(dst + t + j * 8, r[j]);
    }
}
#endif

// Runs the output layer. bucket = (popcount(occupied) - 2) / 4.
#ifdef __ARM_NEON
// Lizard SCReLU: reorder (v*v)*w → (v*w)*v so the first multiply stays in
// int16. Safe because all l1w weights satisfy |w| ≤ 127, giving a max
// product of 255 × 127 = 32,385 < 32,767.
// Four separate int32 accumulators (lo/hi × stm/ntm) keep each lane under
// INT32_MAX during accumulation; vpaddlq_s32 widens to int64 before the
// final horizontal reduction.
inline int nnueForward(const int16_t* __restrict__ stm_acc,
                       const int16_t* __restrict__ ntm_acc,
                       int bucket) {
    const int16_t* stm_w = nnueWeights->l1w[bucket];
    const int16_t* ntm_w = stm_w + NNUE_HIDDEN;

    const int16x8_t vec_zero = vdupq_n_s16(0);
    const int16x8_t vec_qa   = vdupq_n_s16(NNUE_QA);

    int32x4_t sum_s_lo = vdupq_n_s32(0), sum_s_hi = vdupq_n_s32(0);
    int32x4_t sum_n_lo = vdupq_n_s32(0), sum_n_hi = vdupq_n_s32(0);

    for (int i = 0; i < NNUE_HIDDEN; i += 8) {
        const int16x8_t vs = vminq_s16(vmaxq_s16(vld1q_s16(stm_acc + i), vec_zero), vec_qa);
        const int16x8_t ws = vld1q_s16(stm_w + i);
        const int16x8_t vn = vminq_s16(vmaxq_s16(vld1q_s16(ntm_acc + i), vec_zero), vec_qa);
        const int16x8_t wn = vld1q_s16(ntm_w + i);

        const int16x8_t vws = vmulq_s16(vs, ws);   // (v*w) in int16
        const int16x8_t vwn = vmulq_s16(vn, wn);

        // Widen (v*w)*v to int32 using low/high halves (vmull_high_s16 = ARM64)
        sum_s_lo = vaddq_s32(sum_s_lo, vmull_s16    (vget_low_s16(vws), vget_low_s16(vs)));
        sum_s_hi = vaddq_s32(sum_s_hi, vmull_high_s16(vws, vs));
        sum_n_lo = vaddq_s32(sum_n_lo, vmull_s16    (vget_low_s16(vwn), vget_low_s16(vn)));
        sum_n_hi = vaddq_s32(sum_n_hi, vmull_high_s16(vwn, vn));
    }

    // Merge lo+hi: each lane now holds up to 256 products (~2.1B < INT32_MAX).
    // vpaddlq_s32 pairwise-widens 4×int32 → 2×int64 before horizontal sum.
    const int64x2_t s64 = vpaddlq_s32(vaddq_s32(sum_s_lo, sum_s_hi));
    const int64x2_t n64 = vpaddlq_s32(vaddq_s32(sum_n_lo, sum_n_hi));

    const int64_t stm_total = vgetq_lane_s64(s64, 0) + vgetq_lane_s64(s64, 1);
    const int64_t ntm_total = vgetq_lane_s64(n64, 0) + vgetq_lane_s64(n64, 1);

    int32_t output = (int32_t)(stm_total / NNUE_QA) + (int32_t)(ntm_total / NNUE_QA);
    output += nnueWeights->l1b[bucket];
    return (int)(output * NNUE_SCALE / (NNUE_QA * NNUE_QB));
}

#elif defined(__AVX2__)
// TODO: AVX2 port for Linux x86-64.
// Same (v*w)*v logic: _mm256_mullo_epi16(w, v_clamped) then
// _mm256_madd_epi16(vw, v_clamped) to accumulate into int32 lanes.
inline int nnueForward(const int16_t* __restrict__ stm_acc,
                       const int16_t* __restrict__ ntm_acc,
                       int bucket) {
    int64_t output1 = 0, output2 = 0;
    const int16_t* stm_w = nnueWeights->l1w[bucket];
    const int16_t* ntm_w = stm_w + NNUE_HIDDEN;
    for (int i = 0; i < NNUE_HIDDEN; i += 64) {
        int32_t sb = 0, nb = 0;
        for (int j = i; j < i + 64; j++) {
            int32_t vs = std::clamp((int32_t)stm_acc[j], 0, (int32_t)NNUE_QA);
            int32_t vn = std::clamp((int32_t)ntm_acc[j], 0, (int32_t)NNUE_QA);
            sb += vs * vs * stm_w[j];
            nb += vn * vn * ntm_w[j];
        }
        output1 += sb;
        output2 += nb;
    }
    int32_t output = (int32_t)(output1 / NNUE_QA) + (int32_t)(output2 / NNUE_QA);
    output += nnueWeights->l1b[bucket];
    return (int)(output * NNUE_SCALE / (NNUE_QA * NNUE_QB));
}

#else
// Scalar fallback: 64-element int32 blocks widen to int64 to avoid overflow.
inline int nnueForward(const int16_t* __restrict__ stm_acc,
                       const int16_t* __restrict__ ntm_acc,
                       int bucket) {
    int64_t output1 = 0, output2 = 0;
    const int16_t* stm_w = nnueWeights->l1w[bucket];
    const int16_t* ntm_w = stm_w + NNUE_HIDDEN;
    for (int i = 0; i < NNUE_HIDDEN; i += 64) {
        int32_t sb = 0, nb = 0;
        for (int j = i; j < i + 64; j++) {
            int32_t vs = std::clamp((int32_t)stm_acc[j], 0, (int32_t)NNUE_QA);
            int32_t vn = std::clamp((int32_t)ntm_acc[j], 0, (int32_t)NNUE_QA);
            sb += vs * vs * stm_w[j];
            nb += vn * vn * ntm_w[j];
        }
        output1 += sb;
        output2 += nb;
    }
    int32_t output = (int32_t)(output1 / NNUE_QA) + (int32_t)(output2 / NNUE_QA);
    output += nnueWeights->l1b[bucket];
    return (int)(output * NNUE_SCALE / (NNUE_QA * NNUE_QB));
}
#endif
