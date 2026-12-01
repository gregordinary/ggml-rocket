// SPDX-License-Identifier: MIT
// Copyright (C) 2026 The ggml-rocket authors
/*
 * ggml-rocket.cpp — RK3588 NPU (rocket) ggml backend. ACCEL device modeled on
 * ggml's BLAS backend: host/CPU buffers, graph_compute offloads GGML_OP_MUL_MAT,
 * GGML_OP_MUL_MAT_ID (MoE routed experts), and GGML_OP_FLASH_ATTN_EXT (prefill
 * attention) to the NPU (fp16) via librocketnpu, CPU fallback for the rest.
 *
 * mul_mat mapping (ggml -> rocket C[M,N]=A[M,K]*B[N,K]^T):
 *   src0 = weights = B :  N = src0->ne[1], K = src0->ne[0]
 *   src1 = input   = A :  M = src1->ne[1], K = src1->ne[0]
 *   dst  = C[M,N] row-major (dst->ne[0]=N contiguous, dst->ne[1]=M)
 */
#include "ggml-rocket.h"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"
#include "ggml-cpu.h"
#include "rocket_raii.h"

// block_mxfp4 (the 17-byte { E8M0 exponent, 16 nibble-packed codes } block), for the
// native-quant MoE expert ingest, which reads MXFP4 blocks directly instead of going
// through ggml's dequantizer. DECL only -- we want the struct layout, not ggml-common's
// (large, mostly-unused) codebook tables; the 16-entry MXFP4 codebook is mirrored
// locally next to the ingest. Taking the struct from the real header means a future
// layout change breaks the BUILD rather than silently miscomputing.
#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"

#include <vector>
#include <string>
#include <memory>
#include <cstring>
#include <cctype>
#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <ctime>
#include <cstdint>
#include <cstdarg>      // rk_f16_stop formats its reason where the numbers are
#include <thread>
#include <atomic>
#include <mutex>
#include <condition_variable>
#include <functional>
#include <unordered_map>
#include <unordered_set>
#include <sys/mman.h>   // madvise(MADV_DONTNEED) on the GGUF source pages
#include <unistd.h>     // sysconf(_SC_PAGESIZE)
#include <fcntl.h>      // openat(O_EXCL|O_NOFOLLOW) for the FA dump
#include <cerrno>
#include <climits>

// NEON vectorization of the backend convert kernels. The A76 does the f32<->f16
// conversion and the abs/max scan 4 lanes/instr; the scalar kernels were measured
// instruction-bound (~8.8 ns/elem pack, ~1 GB/s -- far under LPDDR5), so this is real
// headroom, not a memory wall. These kernels compute in f32 and only CONVERT to and from
// f16 (FCVTN / FCVTL), which is base AArch64, so they need no ARMv8.2 fp16 arithmetic and
// run on the RK3576's A72s as they do on the RK3588's A76s. Keep it that way: a vmulq_f16
// or vaddq_f16 here would put the baseline back.
// Scalar fallback below keeps non-ARM dev-box builds correct and compilable.
// -DROCKET_NO_NEON_CONVERT forces the scalar path, for an A/B. Default build leaves it
// undefined.
#if defined(__aarch64__) && defined(__ARM_NEON) && !defined(ROCKET_NO_NEON_CONVERT)
#include <arm_neon.h>
#define ROCKET_NEON_FP16 1
#pragma message("rocket: NEON FP16 convert kernels ENABLED")
#else
#pragma message("rocket: scalar convert kernels (NEON disabled or unavailable)")
#endif

// fp32 NEON for the Hadamard rotation (FWHT + the H_60 Paley block). The scalar
// rotation (act_rotate + wt_rotate) dominates the W8A8 CPU cost -- several times
// the NPU wait and the quant, so it is the first thing to vectorize. This is plain
// fp32 SIMD (float32x4), so it needs only __ARM_NEON, not the fp16-vector feature
// above. -DROCKET_NO_NEON_HADAMARD forces scalar (for the A/B).
#if defined(__ARM_NEON) && !defined(ROCKET_NO_NEON_HADAMARD)
#ifndef ROCKET_NEON_FP16
#include <arm_neon.h>
#endif
#define ROCKET_NEON_F32 1
#pragma message("rocket: NEON fp32 Hadamard rotation ENABLED")
#else
#pragma message("rocket: scalar Hadamard rotation")
#endif

// ===========================================================================
// Includes, weight-cache structs, and the backend context
// ===========================================================================
extern "C" {
#include "rocket_matmul.h"   // rocket_matmul_fp16_mt + pack-once (ctx/weights) API
#include "rocket_hw_profile.h" // rocket_hw_current()->max_tile (canonical resident-pack M)
#include "rocket_npu.h"      // rocket_open/close for the int8 one-shot path
#include "rocket_attn.h"     // rocket_flash_attn_fp16 (FLASH_ATTN_EXT handler)
#include "rocket_log.h"      // rocket_log_set_callback — bridge the driver's log channel into ggml's
}

// One packed-weights handle per static weight tensor, keyed by the STABLE logical
// weight name (rocket_weight_key) — NOT src0->data, which sched reuses across distinct
// weights (keying on the address would serve a stale weight for the wrong tensor; see the
// wcache member and rocket_weight_key).
//
// `pow2` is the power-of-two pre-scale the resident fp16 copy was packed under: it holds the
// weight times 2^-pow2, and the unpack multiplies 2^pow2 back in. `prescaled` says the copy was
// built under rocket_weight_to_fp16_pow2, which an op declaring an accumulator below F16 needs;
// a copy built without it is 0 and false, and such an op re-packs it.
struct rocket_weight_entry {
    rocket_weights * w; int M, K, N; size_t bytes;
    int pow2 = 0; bool prescaled = false;
};

// One resident rotated-int8 weight: the per-channel-quantized (and, when
// Hadamard is on, pre-rotated) int8 weight + its per-channel scales. Built once
// per static weight and reused every forward pass — the weight prep is the
// dominant int8 cost, and weights are constant for the process lifetime.
struct rocket_int8_weight {
    std::vector<int8_t> qB;        // [N*K] int8, NPU-row-major (rotated if hadamard)
    std::vector<float>  b_scale;   // [N] per-output-channel dequant scale
    int N, K; bool hadamard; size_t bytes;
};

// One RK3576 W8A8 weight: the same per-output-channel rotated int8 weight as
// rocket_int8_weight, plus the two things that part's entry needs and the RK3588's does
// not. rocket_matmul_int8_rk3576_perc() writes int8 through a per-output-COLUMN requant,
// so the caller must hand it a per-column output scale — and the scale a column wants is
// set by that column's accumulator, which is what the call produces. `colmax` is the
// frozen estimate of that accumulator's per-column magnitude, accumulated over the first
// `cal_calls` forward passes and then read-only.
//
// WHAT THE FROZEN SCALE COSTS AND WHY THE SAFETY FACTOR IS HERE. Simulated on two real
// models' own prefill activations, freezing the colmax exactly costs Qwen2.5-1.5B 1.047x
// wikitext-2 perplexity and SmolLM2-1.7B 1.133x against fp32, where an oracle per-column
// scale costs 1.0025x / 1.008x. One global multiplier on the frozen colmax before it is
// inverted recovers 87% of that on both models (1.008x / 1.020x), and its floor is FLAT
// over 1.5-3.0 — so this is one constant, not a per-model tuning job. A larger
// calibration set buys the same thing more slowly (four times the windows recovers 71% /
// 66%), which is why `cal_done` stops at 2 and the factor carries the weight.
//
// AND THE FACTOR IS WHAT ABSORBS THE BOOTSTRAP'S OWN ERROR, which is why the default sits
// at the TOP of that flat floor rather than in the middle. `colmax` here is estimated from
// the part's int8 output, not read off an accumulator, and its 0.3% per-column error costs
// SmolLM2 0.018 of ratio at safety 2.0 and 0.0021 at 3.0 — while the exactly-frozen arm
// moves 0.0017 between the same two points. A dial that is flat for an exact scale is not
// flat for an estimated one. [host arithmetic over two models, 2026-08-11]
//
// AND THE WEIGHT IS HELD IN K-CHUNKS, one per device call, because the entry refuses
// K >= 6176 and every FFN down-projection is past it. A chunk is a whole independent W8A8
// GEMM — its own rotation, its own per-output-channel weight scale, its own frozen output
// scale — and the host sums the dequantized f32 partials. Two facts make that exact and
// nearly free rather than a compromise:
//
//   * the rotation is block-diagonal per chunk and each block is orthonormal, so
//     sum_c (A_c H_c)(B_c H_c)^T = sum_c A_c B_c^T = A B^T with no error at all;
//   * the entry's cost is 1.94 + 0.00983*K ms at M=512 N=1536 and its K-proportional part
//     is SPLIT-INVARIANT (sumabs, the cube memset, packB and packA are each O(N*K) or
//     O(M*K) per call and sum to the same total however K is cut), so the chunk COUNT
//     costs 1.94 ms apiece and Ktot is the whole of the rest.
//     [twelve cells 1536..2304, warm, first rep discarded, residuals under 0.6 ms, 2026-08-11]
//
// Summing partials that were each requantized to int8 INDEPENDENTLY does not compound:
// four chunks of a K=8960 contraction compose to 2.2385% RMS against the exact int32
// product where the single-chunk control is 2.2448% — a ratio of 0.997.
// [host arithmetic over the route's own arithmetic, 2026-08-11]
struct rocket_rk3576_chunk {
    std::vector<int8_t> qB;        // [N*Kc] int8, NPU-row-major, ALWAYS rotated
    std::vector<float>  b_scale;   // [N] per-output-channel weight dequant scale
    std::vector<float>  cbound;    // [N] 127/(128*sum_k|qB[n][k]|+1): the no-saturate scale
    // [N] sum_k|qB[n][k]| itself. cbound is derived from it, and the library's C-ramp
    // planner needs the same integer on every call — an O(N*K) pass over a weight that
    // does not change. Held here so the entry can be handed it instead
    // (rocket_matmul_int8_rk3576_perc_sa). N*8 bytes, 6.4 MB over this model's 197 sites.
    std::vector<int64_t> sumabs;
    std::vector<double> colmax;    // [N] frozen |accumulator| max, running over calibration
    std::vector<float>  scale_n;   // [N] what the entry is handed once frozen
    // The weight packed once into a DEVICE BO (rocket_rk3576_wbo_create), created at
    // this chunk's first CONVERGED call — calibration still reads qB — after which qB
    // is dropped: the cube is the same N*Kc bytes, so the swap is memory-neutral and
    // the entry's per-call cube memset + copy + cache maintenance and the weight BO's
    // per-tile allocate/free go away (rocket_matmul_int8_rk3576_perc_wbo). Freed with
    // ctx->rk76_fd wherever this chunk dies. ROCKET_RK3576_WDEV=0 keeps the qB path.
    struct rocket_rk3576_wbo * wbo = nullptr;
    int K0, Kc;                    // this chunk's offset into K, and its depth
};
struct rocket_rk3576_weight {
    std::vector<rocket_rk3576_chunk> ch;   // one entry for K < the library's refusal
    int cal_done;                  // calibration forwards recorded so far
    int N, K; size_t bytes;
    // The saturation the frozen scale did NOT anticipate, over every frozen call. A
    // nonzero rate is the calibration set failing to cover the scored activations, which
    // is the failure this route's tail arm measured; it is REPORTED rather than acted on,
    // because re-freezing mid-run makes a model's output depend on how many tokens
    // preceded it.
    uint64_t sat_elems, tot_elems;
    bool sat_warned;
};

// One resident rotated-int4 weight: per-channel-quantized (and, when Hadamard is
// on, pre-rotated) int4 weight stored one value-per-int8_t in [-7,7], + its scales.
// The int4 sibling of rocket_int8_weight. group==0 is per-channel (b_scale is [N]);
// group>0 reserves the group-wise layout (b_scale is [N*nG], nG=ceil(K/group)) for
// the W4A4 quality path -- group-wise scales are int4's main lever over per-channel.
struct rocket_int4_weight {
    std::vector<int8_t> qB;        // [N*K] int4 in [-7,7], one value per byte
    std::vector<float>  b_scale;   // [N] (group 0) or [N*nG] (group>0) dequant scale
    int N, K, group; bool hadamard; size_t bytes;
};

// One RESIDENT rotated-int8 weight: the int8 weight scattered into NPU
// tile BOs (rocket_i8_weights, held by the rocket_i8_ctx) + its per-channel
// scales. The host int8 vector is dropped after packing -- only the resident BOs
// persist. Keyed on weight NAME (the resident int8 tile plan is M-INDEPENDENT —
// canonical-tileM, so warmup-M serves prefill-M with no re-pack; Mp informational).
struct rocket_i8_resident {
    rocket_i8_weights * w;         // resident per-worker int8 tile BOs
    std::vector<float>  b_scale;   // [N] per-output-channel dequant scale
    int Mp, N, K; bool hadamard; size_t bytes;   // Mp = pack-time padded M (informational)
};

// One RESIDENT rotated-int4 weight: the group-wise-quantized (and, when Hadamard is
// on, pre-rotated) int4 weight SCATTERED into resident NPU nibble BOs (rocket_i4_weights,
// held by the rocket_i4_ctx) + its per-(channel,group) scales. The host int4 vector is
// dropped after packing -- only the resident BOs (~1/4 the fp16 footprint) persist. The
// int4 sibling of rocket_i8_resident; group-wise only (group>0, the saturation-safe Kt),
// so b_scale is [N*nG]. Keyed on weight NAME (the resident int4 tile plan is M-INDEPENDENT
// — canonical-tileM, so warmup-M serves prefill-M with no re-pack; Mp is informational only).
struct rocket_i4_resident {
    rocket_i4_weights * w;         // resident per-worker int4 nibble BOs
    std::vector<float>  b_scale;   // [N*nG] per-(output-channel,K-group) dequant scale
    int Mp, N, K, group; bool hadamard; size_t bytes;   // Mp = pack-time padded M (informational)
};

// One host-cached fp32 weight for the bf16 datapath. The bf16 matmul entry takes fp32 and
// truncates to bf16 on the scatter, so this is the form the route re-derives from the
// BF16/F16 source on every micro-batch unless it is held. See bf16_wcache for why holding
// it is opt-in where the other caches are not.
struct rocket_bf16_weight {
    std::vector<float> Bf;         // [N*K] fp32
    int N, K; size_t bytes;
};

// One host-cached DEQUANTIZED fp16 weight for the streaming quant path
// (ROCKET_DEQUANT_CACHE_MB). This is the -ub lever's MECHANISM CONTROL, not a production
// lever: it removes ONLY the per-micro-batch dequant (the weight is decoded once and the
// fp16 form re-served), while the per-call pack, the submit and the placement stay exactly
// the shipped streaming path. An A/B of the same arm with and without it therefore prices
// the dequant term alone. As a user knob it is dominated by ROCKET_QUANT_RESIDENT, which
// holds the same fp16 footprint AND removes the per-call pack and upload as well.
struct rocket_dq_weight {
    std::vector<ggml_fp16_t> B16;  // [N*K] dequantized fp16, times 2^-pow2
    int N, K; size_t bytes;
    int pow2 = 0; bool prescaled = false;   // as in rocket_weight_entry
};

// One RESIDENT natively-quantized MoE expert weight: the expert's [N,K] GGUF-quant
// payload ingested ONCE into int8 codes + per-(output-channel, K-group) fp32 scales,
// scattered into resident NPU int8 tile BOs, and the host int8 copy dropped. Keyed on
// (weight name, expert index) -- the whole [K,N,n_expert] stack shares ONE tensor name,
// so a name-only key would alias every expert onto one entry.
//
// This is what removes the per-micro-batch host dequant that makes a quantized MoE
// offload a net loss today: the expert's codes never leave the NPU, and each forward
// pass quantizes only the activation. The layout is M-INDEPENDENT (canonical-tile
// planning), so one ingest serves every micro-batch's ragged per-expert row count.
struct rocket_moe_i8_expert {
    rocket_i8_weights * w;         // resident per-worker int8 tile BOs
    std::vector<float>  b_scale;   // [N*nG] per-(output-channel, K-group) dequant scale
    int K, N, group;
    size_t bytes;                  // resident NPU-BO bytes
    size_t charged;                // bytes + the GGUF source that must stay mapped (budget)
};

// A device route's circuit breaker. Every route here degrades a failed NPU job to the next
// valid path, so the results stay correct -- which is also what hides a PERSISTENT failure: a
// fence that keeps timing out, a context that will not reset, makes every later op pay a
// failed device attempt and its log line before the fallback that works, on every layer.
//
// So each route counts its consecutive device failures. Three in a row OPEN the breaker: the
// route is bypassed (its fallback runs directly) for the next 64 calls, then one call probes
// it again. A probe that succeeds closes the breaker; one that fails reopens it for twice as
// long, up to 4096 calls. A single transient failure therefore costs one retry and nothing
// else, and a dead route costs one failed attempt per open interval. The probe is what makes
// a wrong verdict cheap: the library's return codes do not always separate a device failure
// from a structural decline (rk_device_failure says which codes count), and a route opened by
// mistake is lost for one interval, not for the life of the backend. Context creation
// failures are a different case and still latch (the *_failed flags), because a context that
// would not open is not retried per op.
struct rk_breaker {
    int  fails    = 0;   // consecutive device failures
    long skip     = 0;   // calls left to bypass the route while open
    long open_len = 0;   // the current open interval; doubles on each failed probe
};
// A return code that counts against a breaker: any failure except the declines a caller is
// told to route around (a shape the path does not tile, a feature it does not have, a value
// its fp16 surface cannot hold), which say nothing about the device.
static inline bool rk_device_failure(int rc) {
    return rc < 0 && rc != ROCKET_E_TILING && rc != ROCKET_E_UNSUPPORTED && rc != ROCKET_E_RANGE;
}
// True if the route should be attempted on this call; false while the breaker is open.
static inline bool rk_breaker_allow(rk_breaker & b) {
    if (b.skip > 0) { b.skip--; return false; }
    return true;
}
// Record an attempted call's outcome.
static inline void rk_breaker_note(rk_breaker & b, int rc, const char * route) {
    if (!rk_device_failure(rc)) {
        if (rc == 0) { b.fails = 0; b.open_len = 0; }
        return;
    }
    if (++b.fails < 3) return;
    const long OPEN0 = 64, OPEN_MAX = 4096;
    b.open_len = b.open_len ? (b.open_len * 2 > OPEN_MAX ? OPEN_MAX : b.open_len * 2) : OPEN0;
    b.skip = b.open_len;
    ROCKET_LOGW("[rocket] %s: %d consecutive NPU failures (last rc=%d) -- its fallback runs "
                "directly for the next %ld calls, then the route is retried once\n",
                route, b.fails, rc, b.skip);
}

// A route's last converted activation: its codes and scales, and the key they are valid for.
// rk_int_act (RK3588 int8 and int4) and rk76_act (RK3576) fill and read act_memo; rk_fp16_act
// fills and reads a16_memo, whose converted rows are scratch_A16 rather than `q`.
// src == nullptr means empty. The integer routes are separate opt-ins, and `form` keeps their
// keys apart all the same.
enum rk_act_form { RK_ACT_INT8, RK_ACT_INT4, RK_ACT_RK3576_TENSOR, RK_ACT_RK3576_ROW, RK_ACT_FP16 };
struct rk_act_memo {
    const ggml_tensor * src   = nullptr;   // the activation tensor the codes were made from
    const void *        data  = nullptr;   // its data pointer then
    uint64_t            epoch = 0;         // the graph_compute call they belong to
    rk_act_form         form  = RK_ACT_INT8;
    int64_t             M = 0, K = 0;
    int64_t             K0 = 0;            // first column (the RK3576 K-split; 0 elsewhere)
    int                 Mp = 0;
    int                 group = 0;         // K-group of the group-wise int4 form; 0 = per row
    bool                had = false;       // rotated
    std::vector<int8_t> q;                 // [Mp,K]; pad rows zero
    std::vector<float>  s;                 // [Mp] or [Mp*nG]; pad entries 1

    bool holds(const rk_act_memo & k) const {
        return src && src == k.src && data == k.data && epoch == k.epoch && form == k.form
            && M == k.M && K == k.K && K0 == k.K0 && Mp == k.Mp && group == k.group && had == k.had;
    }
};

// The fixed int8 weight budget ROCKET_INT8_CACHE_MB had before its auto default, and the floor
// the auto budget never goes below: 4096 MB.
#define RK_INT8_BUDGET_BASE ((size_t)4096 << 20)

struct ggml_backend_rocket_context {
    // One breaker per device route (see rk_breaker).
    rk_breaker brk_stream;    // rocket_matmul_fp16_stream / _stream_fused
    rk_breaker brk_mt;        // rocket_matmul_fp16_mt, the per-call fp16 path
    rk_breaker brk_f16res;    // rocket_matmul_fp16_prepacked, single and fused-resident
    rk_breaker brk_i8;        // resident int8: dense W8A8 and the MoE experts
    rk_breaker brk_i8_once;   // one-shot int8
    rk_breaker brk_i4;        // resident int4
    rk_breaker brk_i4_once;   // one-shot int4
    rk_breaker brk_rk76;      // the RK3576 W8A8 route
    rk_breaker brk_bf16;      // the bf16 datapath
    rk_breaker brk_fa;        // FLASH_ATTN_EXT on the NPU

    int n_threads = 5;       // NPU worker fds. T-sweep (pp1024/ub=1024):
                             // T=3 7.15 / T=4 8.06 / T=5 8.24 / T=6 8.27 t/s — hard
                             // knee at 5 (3 cores + 2 to fill pack/read idle bubbles);
                             // 6+ is noise. ROCKET_N_THREADS overrides (1..8).
                             // Six later measured better on both residency routes:
                             // 1.022x at pp2048 on gpt-oss-20b's experts, and the most
                             // f16 weights placed on a 12 B F16 at -p 512 (293 against
                             // 286 at 5). The default stays 5 because the published
                             // figures were measured at 5.

    // Pack-weights-once cache: a persistent device context (worker fds) +
    // one resident weight handle per static F16 weight tensor. Created lazily on
    // the first offloaded matmul; weights are static across forward passes, so we
    // pack each once and only re-pack A per call. Freed in the backend's free().
    rocket_ctx * dev = nullptr;
    bool dev_failed = false;   // ctx create failed once -> stop retrying, use fallback
    bool dev_resident_full = false;   // NPU 32-bit IOVA window full -> stop making new
                                      // weights resident; stream them instead.

    // Streaming context for the LLM (non-prepacked) path: persistent worker
    // fds + per-shape resident scratch/weight BOs, but B re-packed per call. Removes
    // the mt path's per-call fd open/close + BO alloc/free without holding weights
    // resident. Created lazily; ROCKET_NO_STREAM=1 forces the per-call mt path.
    rocket_stream * stream = nullptr;
    bool stream_failed = false;

    // Reusable per-call host scratch. See rk_scratch for why these live here and what the
    // reuse does and does not zero; the buffers below are grouped by ROLE, and each is shared
    // by every route that plays that role, because no two of those routes run at once.
    //
    // The fp16 dense family -- prepacked, streaming, streaming-fused, resident-fused:
    std::vector<ggml_fp16_t> scratch_B16;    // [N,K] transient weight dequant (streaming)
    std::vector<ggml_fp16_t> scratch_C16;    // [Mp, N or sum N] fp16 output
    std::vector<ggml_fp16_t> scratch_A16;    // [Mp,K] packed activation; PAD ROWS must be cleared.
                                             // Written only through rk_fp16_act, whose memo names
                                             // the activation it holds (a16_memo)
    std::vector<float>       scratch_scales; // [M] per-row activation scale
    // The integer family -- one-shot and resident int8, one-shot and resident int4, RK3576.
    // Their codes and scales are act_memo's, below:
    std::vector<float>       scratch_rot;    // [chunks,K] or [M,K] rotation workspace (Hadamard)
    std::vector<int32_t>     scratch_C32;    // [Mp,N] int32 accumulator readback (RK3588)
    std::vector<float>       scratch_Cf;     // [Mp,N] f32 readback (int4 group-wise)
    std::vector<int8_t>      scratch_C8;     // [M,N] int8 readback (RK3576)
    std::vector<float>       scratch_dqf;    // [N] per-column dequant factors (RK3576)
    std::vector<ggml_fp16_t> rk76_prof_h16;  // [M,Kc] ROCKET_RK3576_PROF_CVT16's conversion target
    // An integer route's activation, held for the rest of one graph_compute call so the
    // projections that share an input convert it once (rk_int_act, rk76_act). graph_epoch counts
    // the calls; graph_compute bumps it on entry, which retires the memo of the previous one.
    // a16_memo is the fp16 family's: its key, and the rows' unfolded scales in `s`.
    rk_act_memo act_memo;
    rk_act_memo a16_memo;
    uint64_t    graph_epoch = 0;
    // Keyed on the STABLE logical weight name, NOT src0->data. ggml-backend-sched
    // copies our weights into a small POOLED buffer (the model's mmapped weights
    // live in a buffer our supports_buft rejects), and it REUSES those slots across
    // the graph -- so src0->data is shared by many different logical weights (the
    // trace shows ~12 copy addresses covering the whole model). Keying on the
    // address would make the cache serve a stale resident weight for the wrong tensor =>
    // gibberish, even though each matmul's math is correct. The weight name (e.g.
    // "blk.0.attn_q.weight") is unique and stable per pass, and the weights are
    // constant, so packing once per name is correct regardless of copy churn.
    std::unordered_map<std::string, rocket_weight_entry> wcache;
    // The individual names held INSIDE a live composite (fused-group) wcache entry, whose key
    // is those names joined by '|'. A weight can reach the per-node prepacked path even after
    // its group went resident -- a scheduler split that presents fewer than two fusable members
    // falls through to the single-node route -- and it would then be packed a SECOND time under
    // its own name. Nothing evicts either copy, so the duplicate would be permanent and the
    // full weight's footprint. The per-node path consults this and streams instead.
    std::unordered_set<std::string> wcache_fused_members;

    // Resident-weight budget. The prepacked cache holds each packed weight in NPU
    // BOs for the life of the backend; for a 12B model that is ~20GB of NPU BOs on
    // top of the 24GB model -> real memory pressure (the rare cold-start fence-wait
    // timeout was seen under it). Cap total resident weight bytes; once exceeded,
    // weights fall back to the per-call mt path (which frees per call). NOTE: this
    // cap is NOT a correctness mechanism -- whole-model coherence comes from the
    // name-keyed wcache above, not from this budget. Default 2GB; ROCKET_CACHE_MB
    // overrides (0 = unlimited).
    size_t resident_bytes = 0;
    size_t cache_budget   = (size_t)2048 << 20;
    // Runtime OOM floor for the resident-weight admission (0 = disabled). Set to the
    // swap-safe reserve by the auto / N-MB budget modes: before committing a resident pack,
    // build_resident latches if MemAvailable has fallen below this, so residency stops
    // BEFORE an OOM even when the static byte budget was optimistic. Load-bearing for the F16
    // knob, whose resident tiles DUPLICATE the still-mapped GGUF (the init MemAvailable counts
    // the not-yet-faulted GGUF pages as free); the byte budget alone can over-commit a model
    // that does not fit ~2x. The board has no swap, so an over-commit is a hard kill.
    size_t resident_floor_bytes = 0;
    // Set under ROCKET_QUANT_RESIDENT=auto: the floor also holds the model's mapped GGUF
    // (rk_resident_floor). The buffers counted so far and their bytes follow.
    bool   resident_holds_source = false;
    std::unordered_set<const void *> resident_src_bufs;
    size_t resident_src_bytes = 0;

    // Outcome of the fp16 residency admission above, reported at teardown. The BUDGET is
    // visible from the init line; the OUTCOME is not, and without it a run whose cache filled
    // (over cache_budget, the MemAvailable floor latch, or an exhausted IOVA window) streams
    // the remainder and reads EXACTLY like a run that placed everything and gained nothing --
    // both are a 1.00x row. Counted by weight, and a fused group's members count individually
    // so the number means the same thing with fusion on and off. f16_streamed_keys holds the
    // names that reached the residency route and did NOT end up resident; a name is erased
    // from it when the weight later goes resident (a weight streams at a small one-shot M and
    // becomes resident on its first M >= max_tile), so at teardown the set is the outcome and
    // not a history. A weight resident INSIDE a composite is not streamed -- it is placed, and
    // only its per-node second pack was declined -- so that route touches neither counter.
    long   f16_n_resident      = 0;
    std::unordered_set<std::string> f16_streamed_keys;
    long   f16_nokey_calls     = 0;    // offloaded calls whose weight has no stable identity
    // Why residency stopped, latched at the first decline that was not per-call, formatted
    // with its numbers where it happened. Named rather than inferred: over-budget, the RAM
    // floor and a full IOVA window take three different fixes, and the line that says only
    // "partly resident" sends the reader to guess between them.
    std::string f16_stop_why;
    size_t      f16_stop_resident = 0;   // resident bytes at that moment

    // Total source bytes reclaimed by ROCKET_PREPACK_MADVISE (the prefill-only
    // resident-weight reclaim; see rocket_prepack_madvise_on).
    size_t madvised_bytes = 0;

    // int8 W8A8 one-shot path, opt-in via ROCKET_INT8=1. A persistent
    // rocket fd drives rocket_matmul_int8 (which allocs/frees its own BOs per call).
    // Weights are re-quantized to int8 every call and it bypasses the fp16
    // streaming/prepacked machinery. -1 = unqueried; 0/1 = off/on.
    int  int8_mode     = -1;
    int  int8_hadamard = -1;   // ROCKET_INT8_HADAMARD: rotate A/B by H along K before quant
    int  int8_fd       = -1;
    bool int8_failed   = false;
    // Resident rotated-int8 weight cache (keyed on stable weight name, like wcache).
    // Budget ROCKET_INT8_CACHE_MB (default auto, never below RK_INT8_BUDGET_BASE; 0 =
    // unlimited; see ggml_backend_rocket_init). Over budget -> that weight runs on the fp16
    // path. Host vectors, freed with the context.
    std::unordered_map<std::string, rocket_int8_weight> int8_wcache;
    size_t int8_resident_bytes = 0;
    size_t int8_cache_budget   = RK_INT8_BUDGET_BASE;
    // The auto budget's runtime guard: past RK_INT8_BUDGET_BASE, a new int8 weight is admitted
    // only while MemAvailable stays above this reserve (0 = no guard: a fixed budget, or auto
    // that did not grow). int8_floor_hit latches the first refusal, so the rest stream.
    size_t int8_floor_bytes    = 0;
    bool   int8_floor_hit      = false;

    // RK3576 W8A8 path, selected by the DETECTED PART (rocket_hw_current()) rather than
    // by an env knob, because the RK3588 int8 entry writes int32 with no output requant
    // and this one writes int8 through a per-column one — different arithmetic, different
    // cached record, different failure modes. It reuses ROCKET_INT8 as its opt-in and
    // rocket_weight_key() / rk_build_H60() / the budgeted-cache discipline as-is.
    // The rotation is NOT optional here (ROCKET_INT8_HADAMARD does not gate it): without
    // it one per-column output requant still costs 1.54x / 1.06x perplexity on the two
    // models measured, and the unrotated route is additionally CHAOTIC — a 2% per-column
    // divisor change moved one model's perplexity nine orders of magnitude.
    std::unordered_map<std::string, rocket_rk3576_weight> rk76_wcache;
    // DRAM charged to this cache, wherever it sits. The NPU has no private memory, so a
    // weight held as a device cube costs the same bytes as the host qB it replaced -- which
    // is why the WDEV swap below leaves this counter alone rather than uncharging the host
    // copy. Read it as total residency, not host residency; the budget it gates is a RAM
    // budget and a device BO spends that RAM too.
    size_t rk76_resident_bytes = 0;
    int    rk76_ncal   = -1;   // ROCKET_RK3576_NCAL:   calibration forwards (default 2)
    float  rk76_calsafe = 0.0f; // ROCKET_RK3576_CALSAFE: colmax safety factor (default 3.0)
    float  rk76_bootmargin = 0.0f; // ROCKET_RK3576_BOOTMARGIN (default 1.5)
    int    rk76_arow   = -1;   // ROCKET_RK3576_AROW: per-ROW activation scale (default 0;
                               // 1 = every offloaded GEMM, 2 = only K-split ones)
    int    rk76_fd     = -1;
    bool   rk76_failed = false;
    // One device-weight-cache create failed (device memory, most likely): stop trying
    // for later weights too — on a board small enough to refuse one cube, growing the
    // resident set further is the wrong direction. The weights already resident stay.
    bool   rk76_wdev_off = false;

    // int4 W4A4 path, opt-in via ROCKET_INT4=1 (the int4 sibling of the int8 one-shot
    // path above). Native int4xint4->int16 NPU matmul; per-row activation + per-channel
    // weight symmetric quant to [-7,7]; the host applies the scales (rocket_dequant_int8
    // is reused verbatim -- int32 C * a_scale[m] * b_scale[n]). int4 is a RAM/bandwidth
    // play (1/4 fp16), NOT a speed play (the matmul is dispatch/readback-bound); the
    // host int4 cache is the same size as int8's (one value per byte) -- the 1/4 win is
    // on the NPU side (resident path). W4A4 is a far harder quality regime than W8A8, so
    // ROCKET_INT4_HADAMARD=1 (the outlier rotation) and group-wise scales are its levers.
    // ROCKET_INT4_GROUP=g sets the per-K-group scale granularity (0/unset = per-channel).
    int  int4_mode     = -1;
    int  int4_hadamard = -1;   // ROCKET_INT4_HADAMARD
    int  int4_group    = -1;   // ROCKET_INT4_GROUP (0 = per-channel; >0 = group size)
    int  int4_fd       = -1;
    bool int4_failed   = false;
    std::unordered_map<std::string, rocket_int4_weight> int4_wcache;
    size_t int4_resident_bytes = 0;
    size_t int4_cache_budget   = (size_t)4096 << 20;

    // RESIDENT int8 (W8A8) path, opt-in via ROCKET_INT8_RESIDENT=1 (on top of
    // ROCKET_INT8=1). The int8 weight is quantized+rotated to host int8 ONCE, then
    // SCATTERED INTO RESIDENT NPU int8 tile BOs (rocket_i8_ctx, the int8 sibling of
    // the fp16 dev ctx) and the host copy dropped -- so unlike the one-shot path
    // above it pays NO per-call weight scatter ("packB"). Fans N across worker fds.
    // Resident weights cached by stable name (re-packed on Mp/shape change); shares
    // int8_cache_budget. Over budget / IOVA full -> that weight streams on the fp16
    // path (safe: its F16 source is only madvise-dropped AFTER it goes resident).
    int  int8_resident = -1;        // ROCKET_INT8_RESIDENT (-1 = unqueried)
    rocket_i8_ctx * i8_dev = nullptr;
    bool i8_dev_failed = false;
    bool i8_resident_full = false;  // IOVA window full -> stream the rest on fp16
    std::unordered_map<std::string, rocket_i8_resident> i8_rwcache;
    size_t i8_resident_bytes = 0;

    // RESIDENT int4 (W4A4) path, opt-in via ROCKET_INT4_RESIDENT=1 (on top of
    // ROCKET_INT4=1). The int4 sibling of the resident int8 block above: the int4
    // weight is group-wise-quantized (+rotated by Hadamard) to host int4 ONCE, then
    // SCATTERED INTO RESIDENT NPU int4 nibble BOs (rocket_i4_ctx) and the host copy
    // dropped -- so the resident weight is ~1/4 the fp16 NPU-BO footprint (the int4
    // RAM win) AND it pays NO per-call weight scatter. Fans N across worker fds, like
    // the resident int8 path. Group-wise ONLY (group>0 = the saturation-safe Kt and
    // the W4 quality lever); per-channel (group==0) and over-budget / IOVA-full
    // weights fall back to the one-shot int4 path (safe). Cached by stable name;
    // shares int4_cache_budget. i4_resident_bytes is the resident NPU-BO total (NOT
    // int4_resident_bytes, which is the one-shot path's HOST int4 cache).
    int  int4_resident = -1;        // ROCKET_INT4_RESIDENT (-1 = unqueried)
    rocket_i4_ctx * i4_dev = nullptr;
    bool i4_dev_failed = false;
    bool i4_resident_full = false;  // IOVA window full -> one-shot int4 for the rest
    std::unordered_map<std::string, rocket_i4_resident> i4_rwcache;
    size_t i4_resident_bytes = 0;

    // Dedicated bf16 fp32-output datapath, selected by ROCKET_BF16=1. bf16 carries
    // fp32's 8-bit exponent, so activations need NO per-row amax-scan/scale (the
    // fp16-exponent hack rocket_pack_activations exists for): this packs A as bf16
    // UNSCALED and reads fp32 out directly -- no scale, no unscale -- staying
    // token-identical to the reference at fp32 accumulate range. The matmul runs
    // through the streaming context below (persistent fds + resident scratch +
    // multicore); weights convert to fp32 per call into a reused scratch and truncate
    // to bf16 on the scatter. With ROCKET_BF16 unset, bf16 weights instead decode to
    // fp16 and take the shared fp16 streaming route (fp16-faithful; similar speed).
    int  bf16_mode   = -1;          // ROCKET_BF16 (-1 = unqueried)
    int  bf16_fd     = -1;
    bool bf16_failed = false;
    std::vector<float> bf16_bscratch;   // reused ->fp32 weight scratch (the uncached route)
    std::vector<float> bf16_apad;       // reused [Mp,K] padded activation
    std::vector<float> bf16_cpad;       // reused [Mp,N] padded output
    // OPTIONAL fp32 weight cache, keyed on the stable weight name like every other cache
    // here, and OFF by default -- which is the one place this route differs from its
    // siblings on purpose. Every other cache stores a form no larger than its source (int8
    // is half of fp16, int4 a quarter, the fp16 resident tiles the same); this one stores
    // fp32, which is TWICE the bf16 weight it came from, so a blanket cache of a 24 GB bf16
    // model asks for 48 GB. The per-call conversion it replaces is nonetheless this route's
    // dominant host term -- ROCKET_MM_PROFILE's dequant bucket now says by how much -- so
    // ROCKET_BF16_CACHE_MB is the lever, and the profiler is how to size it. Over-budget
    // weights fall back to converting into bf16_bscratch per call, correctly.
    std::unordered_map<std::string, rocket_bf16_weight> bf16_wcache;
    size_t bf16_resident_bytes = 0;
    size_t bf16_cache_budget   = 0;   // 0 = cache off (ROCKET_BF16_CACHE_MB)
    // Streaming bf16 matmul context: persistent worker fds + per-shape resident scratch
    // BOs, re-packed A/B per call (rocket_matmul_bf16_stream). Created lazily on the first
    // offloaded bf16 op; turns the prior slow single-fd path into a multicore/resident one
    // (~3x on a prefill shape). Falls back to the single-fd bf16_fd if create fails.
    rocket_bf16_stream * bf16_stream = nullptr;
    bool bf16_stream_failed = false;

    // Host fp16 dequant cache for the streaming quant path (ROCKET_DEQUANT_CACHE_MB, default
    // off = the shipped per-micro-batch dequant). The mechanism control; see rocket_dq_weight.
    // The three counters split every dequant-path call by what it paid -- served from the
    // cache, a one-time fill, or a per-call dequant the budget/key could not remove -- so the
    // teardown line can say whether an arm actually isolated the dequant term.
    std::unordered_map<std::string, rocket_dq_weight> dq_wcache;
    size_t dq_resident_bytes = 0;
    size_t dq_cache_budget   = 0;   // bytes; 0 = off (ROCKET_DEQUANT_CACHE_MB)
    long   dq_hit_calls      = 0;   // dequants skipped (served from the cache)
    long   dq_fill_calls     = 0;   // one-time fills (dequant into the cache)
    long   dq_stream_calls   = 0;   // per-call dequants the cache could not remove

    // FLASH_ATTN_EXT (LLM prefill attention) path, ON by default, context-gated
    // (ROCKET_FLASH_ATTN=0 disables). The
    // handler fans the heads across n_threads worker fds (rocket_flash_attn_fp16_mt: per-head
    // QK -> mask -> softmax -> P*V on the NPU, the cores running head ranges in parallel); the
    // per-call gather/scatter of Q/K/V/mask/out are host glue. fa_fd is the availability probe
    // (and drives the nthreads==1 / host-reference paths); the mt workers open their own fds.
    // -1 = unqueried for the knob.
    int  fa_mode   = -1;
    int  fa_fd     = -1;
    bool fa_failed = false;
    // Persistent FA context: worker fds held open + per-worker score scratch kept resident
    // (grown to the largest shape seen), so a per-layer FA call pays neither the fd open/close
    // nor the per-call mmap of the 8-16 MB sc/P score matrices that bites at long context.
    // Created lazily on the first offloaded FA op; the _mt path is the fallback if create fails.
    rocket_fa_ctx * fa_ctx = nullptr;
    bool fa_ctx_failed = false;
    // The handler's own gather/scatter tiles, held here for the same reason rocket_fa_ctx
    // holds the score matrices: Kd and Vd are each n_kv_heads*n_kv*head_dim fp16, which at
    // long context is the same 8-16 MB range that crosses glibc's mmap threshold and would
    // otherwise mmap + fault + munmap every call, one layer above the buffers the FA context
    // was introduced to stop doing exactly that. All five are fully written by the gather
    // before anything reads them.
    std::vector<ggml_fp16_t> fa_Qd, fa_Kd, fa_Vd, fa_Md, fa_Od;

    // MUL_MAT_ID (MoE routed-expert FFN) path. Claimed by default where the pre-flight can
    // reserve the expert stack resident; ROCKET_MOE=1 claims every op the handler can
    // compute and ROCKET_MOE=0 none (see rocket_moe_mode). llama.cpp
    // routes every expert gate/up/down GEMM through GGML_OP_MUL_MAT_ID; the handler
    // buckets (slot,token) rows by expert id, runs each expert's [M_e,K]x[N,K]^T on the
    // NPU (resident int8 codes on the native-quant route; a streamed expert is dequantized
    // to fp16 like the dense path and fanned across the streaming context's worker fds),
    // and scatters the rows back. All buffers grow-only (rk_scratch),
    // fully overwritten before read, so reuse is bit-identical to a fresh
    // allocation. Only touched by graph_compute (serial per backend).
    std::vector<float>       moe_Af32;    // gathered [M_e,K] f32 activations (per expert)
    std::vector<ggml_fp16_t> moe_A16;     // packed [Mp_e,K] fp16 activations
    std::vector<ggml_fp16_t> moe_B16;     // dequantized [N,K] fp16 expert weight
    std::vector<ggml_fp16_t> moe_C16;     // [Mp_e,N] fp16 expert output
    std::vector<float>       moe_scales;  // per-row activation scale [M_e]
    std::vector<float>       moe_Cf32;    // [M_e,N] f32 CPU-fallback output
    // Row buckets: for each expert, the (slot,token) pairs routed to it. Flattened
    // as moe_rows[expert_off[e] .. expert_off[e+1]) so one pass over ids fills them.
    std::vector<int32_t> moe_row_slot;    // id (0..n_expert_used) per bucketed row
    std::vector<int32_t> moe_row_tok;     // token (0..n_tokens)  per bucketed row
    std::vector<int32_t> moe_expert_off;  // [n_expert+1] prefix offsets into the buckets

    // NATIVE-QUANT MoE experts (the resident int8 group-wise path). A GGUF-quantized
    // expert weight (gpt-oss MXFP4, DeepSeek Q4_K/Q8_0) is ingested ONCE into int8 codes
    // + per-(channel, K-group) scales and left resident in NPU BOs, so the per-micro-batch
    // host dequant->fp16 and weight scatter both disappear -- the only source of speed on
    // this path (the int8 GEMM itself moves MORE bytes than the fp16 one). Shares the
    // resident int8 device context (i8_dev) and its worker fds with the dense W8A8 path.
    //
    // Keyed on (weight name, expert index): rocket_weight_key returns ONE name for the
    // whole [K,N,n_expert] stack, so a name-only key would alias all n_expert experts.
    // Admission-only, no eviction -- prefill touches every expert every micro-batch, so
    // there is no hotness to exploit; what does not fit streams on the fp16 dequant path.
    int moe_native = -1;                  // ROCKET_MOE_NATIVE (-1 = unqueried)
    std::unordered_map<std::string, rocket_moe_i8_expert> moe_i8_cache;
    size_t moe_i8_resident_bytes = 0;     // the resident NPU-BO bytes (what is on the NPU)
    size_t moe_charged_bytes     = 0;     // what the budget governs: BOs + the GGUF source
                                          // that has to stay mapped alongside them
    size_t moe_cache_budget      = 0;     // bytes; 0 = unlimited. Set in _init (default auto)
    bool   moe_i8_full           = false; // IOVA window full / budget hit -> stream the rest
    long   moe_n_resident        = 0;     // experts ingested (for the resident/streaming split)
    // What computed each MUL_MAT, for a gate to assert: the ops each route finished (the
    // label rocket_mul_mat_post names) and the slices or MoE experts that fell back to the
    // CPU. A CPU fallback computes in fp64, as every gate's golden answer does, so a gate
    // reading only the numbers passes on a device that computed nothing.
    std::unordered_map<std::string, long> route_ops;
    long   n_cpu_fallbacks       = 0;
    // What the residency COSTS: every resident expert is decoded from its GGUF blocks,
    // requantized to int8, and scattered into NPU BOs -- once. On a real MoE that is
    // thousands of experts and tens of GB, i.e. minutes, and because the ingest is lazy it
    // all lands inside the FIRST prefill. Timed unconditionally rather than behind
    // ROCKET_MM_PROFILE: a multi-minute startup stall is a cost the user pays and must be
    // told about, not a number only a developer wants. Two timers because the two halves
    // have different fixes -- the decode is CPU work that threads, the pack is a BO scatter
    // that does not.
    double moe_ingest_ms         = 0;     // GGUF quant blocks -> int8 codes + group scales
    double moe_pack_ms           = 0;     // int8 codes -> the tiled scatter into resident BOs
    // The DISTINCT experts that fell back to fp16 streaming. A per-call counter would count
    // the same expert once per micro-batch and read as a much worse split than it is; the
    // number that matters is how many of the model's experts never went resident.
    std::unordered_set<std::string> moe_streamed_keys;
    // Stack key -> this backend's claim on the residency ledger (rk_moe_claim_e), taken before
    // the stack's first expert is ingested and released when the backend is freed.
    std::unordered_map<std::string, int> moe_claims;
    // Per-expert M bucketing (see rocket_moe_bucket_m): the router hands every expert a
    // different row count, and the driver's resident scratch is cached per (M,K,N,group) in a
    // fixed-size table that does NOT evict -- so the raw M_e values would exhaust it mid-prefill.
    // M_e is rounded up onto a fixed 2-rungs-per-octave ladder whose rung count is bounded by
    // construction; moe_slots then only *observes* how many slots that costs, so a shape mix we
    // did not anticipate can warn instead of silently degrading to the fp16 route.
    int moe_m_granule = 0;                // 0 = unqueried; the ladder's floor (ROCKET_MOE_M_BUCKET)
    std::unordered_set<uint64_t> moe_slots;   // diagnostic: distinct (M,K,N) slots asked for
    // Host scratch for the native-quant route (grow-only; fully written before read).
    std::vector<int8_t> moe_qA;           // [Mb,K] int8 activations
    std::vector<float>  moe_a_scale;      // [Mb*nG] per-(row, K-group) activation scale
    std::vector<float>  moe_Cgw;          // [Mb,N] fp32 group-wise matmul output
    // Ingest scratch, held on the context rather than allocated per expert. A fresh
    // [N*K] vector per expert would value-initialize (memset) a buffer we then overwrite
    // in full, and malloc hands back a fresh mmap at that size -- so a 2300-expert model
    // would memset and page-fault ~19 GB purely to throw it away. The ingest writes every
    // byte of both buffers before anything reads them, so reuse is identical to a fresh
    // allocation.
    std::vector<int8_t> moe_ingest_codes;  // [N*K] int8 codes for the expert being ingested
    std::vector<float>  moe_ingest_scales; // [N*nG] its per-(channel, K-group) scales
};

// ===========================================================================
// Configuration, environment knobs, and profiling counters
// ===========================================================================

// The set-but-empty rule, implemented once.
//
// getenv returns a non-NULL "" for a set-but-empty var -- ROCKET_MIN_M=, or =$VAR with VAR
// unset, which is the shape a benchmark wrapper produces when it forwards a knob it was not
// given. atoi("") is 0, so a knob read as `e ? atoi(e) : dflt` silently takes 0 instead of its
// default. For a knob whose default is non-zero that changes what the model computes, not just
// how fast: NCAL=0 skips the RK3576 calibration and then divides by an all-zero scale vector,
// and INT4_HADAMARD=0 drops the rotation that carries cosine from ~0.79 to ~0.98. Every knob
// below goes through these, so the rule is stated once here rather than re-derived at ~40 read
// sites -- and a knob that wants "0" says so explicitly.
//
// Presence-only diagnostics (ROCKET_DEBUG, ROCKET_MM_PROFILE, ROCKET_AB, ROCKET_DUMP,
// ROCKET_FA_TIMING) deliberately do NOT use these: they are documented as "set to anything to
// arm", so an empty value arms them, and nothing they do changes a result.
static inline int rocket_knob_int(const char * name, int dflt) {
    const char * e = getenv(name);
    return (e && *e) ? atoi(e) : dflt;
}
static inline float rocket_knob_float(const char * name, float dflt) {
    const char * e = getenv(name);
    return (e && *e) ? (float)atof(e) : dflt;
}
// For a knob whose only question is on/off. `>0` rather than `!=0` so a negative reads as off.
static inline bool rocket_knob_on(const char * name, bool dflt) {
    const char * e = getenv(name);
    return (e && *e) ? (atoi(e) > 0) : dflt;
}

// Per-call host scratch, held on the context.
//
// A fresh std::vector per op mmaps, page-faults and value-initialises the whole buffer before
// anything is computed -- ~17-60 ms for the big quantized [N,K] weight buffer on the A76
// [HW measured], and the fused paths' [Mp, sum N] output is the largest buffer this backend
// touches (9.4 MB for a QKV group at Mp=512). Held on the context as a grow-only high-water
// mark, the pages stay resident and a steady prefill reuses them with no re-fault.
//
// resize() is the reuse AND, on growth, the zeroing: it value-initialises only the new tail,
// so the memset is paid once per shape rather than once per call. What it does NOT do is
// re-zero what was already there -- so a buffer whose bytes are not all written before they
// are read needs its own explicit clear. The one class of those here is a PAD-ROW buffer
// (A16, qA): the packer writes rows 0..M-1 and rows M..Mp-1 must be zero. See
// rocket_pack_activations_scratch, and the explicit memsets beside the integer quantizers.
//
// Only graph_compute touches these, it is not re-entrant per backend, and each backend
// instance has its own context -- so there is no cross-thread sharing. Routes that could
// share one buffer do not run concurrently (one node's matmul at a time, and a route that
// declines has released its pointers before it returns), which is what lets the fp16 family
// share one output buffer and the integer family share one quantized-activation buffer.
template <typename T>
static inline T * rk_scratch(std::vector<T> & v, size_t n) {
    if (v.size() < n) v.resize(n);
    return v.data();
}

// Drop a weight-cache entry that is about to be replaced or discarded, uncharging its
// bytes from the cache's budget counter first.
//
// Every weight cache in this file -- eight of them, over four precisions and two parts --
// pairs "the key is present at a shape this call cannot use" with "subtract its bytes
// before erasing it". That pairing was a convention each copy had to remember, and two of
// them once did not: the counter then only ever climbed, and the budget started refusing
// weights that would have fit. Here it is one call, so there is nothing left to forget.
//
// `release` frees whatever the entry owns beyond its own members -- an NPU BO, a device
// cube -- and is a no-op lambda for a cache whose entry is only host vectors. It runs
// BEFORE the erase, while the entry is still alive.
template <typename Map, typename Release>
static inline void rk_cache_evict(Map & cache, typename Map::iterator it,
                                  size_t & charged, Release && release) {
    if (it == cache.end()) return;
    charged -= it->second.bytes;
    release(it->second);
    cache.erase(it);
}

// The fp16 residency ledger (see f16_streamed_keys). Every route that can place or decline an
// fp16 resident weight goes through these three, so the two counters cannot drift apart and a
// decline reason cannot be recorded in one place and read in another.
static inline void rk_f16_mark_streamed(ggml_backend_rocket_context * ctx, const std::string & key) {
    ctx->f16_streamed_keys.insert(key);
}
static inline void rk_f16_mark_resident(ggml_backend_rocket_context * ctx, const std::string & key) {
    ctx->f16_n_resident++;
    ctx->f16_streamed_keys.erase(key);   // it may have streamed at an earlier, smaller M
}
static inline void rk_f16_mark_evicted(ggml_backend_rocket_context * ctx, long n) {
    ctx->f16_n_resident -= n;            // a shape drift re-packs; without this it counts twice
}
// The MemAvailable floor at which a residency admission stops, for a weight about to be made
// resident. MemAvailable reports page cache as free, and the GGUF is mapped, so a floor of the
// reserve alone lets the resident copies evict it. CPU decode reads the whole file on every token,
// and a file that no longer fits the cache is read from storage each time: after an `auto` prefill
// of Gemma-4-12B Q8_0 (a 12 GiB file on a 31 GiB board, 94% of its weights resident) decode pulled
// 156 MB/s off the NVMe and 24 tokens had not finished in 48 minutes, against 1.76 t/s streamed and
// 1.68 t/s at this floor. Prefill starves too once the part of the file that still streams no longer
// fits: Qwen3.6-27B Q4_K_M ran at 0.45x the streamed default on the reserve alone (42% resident) and
// at 1.07x here (23%) [HW sweep 2026-11-30, RK1]. So under ROCKET_QUANT_RESIDENT=auto the floor is
// at least the mapped weight buffers seen so far and RK_RESIDENT_SRC_HEADROOM, which covers what the
// process still allocates after the admission stops (1.3 GB measured). A buffer that is not a
// mapping is already out of MemAvailable.
#define RK_RESIDENT_SRC_HEADROOM ((size_t)2 << 30)
static size_t rk_resident_floor(ggml_backend_rocket_context * ctx, const ggml_tensor * src0) {
    if (!ctx->resident_holds_source || !src0 || !ggml_is_quantized(src0->type))
        return ctx->resident_floor_bytes;
    ggml_backend_buffer_t buf = src0->view_src ? src0->view_src->buffer : src0->buffer;
    if (buf && strcmp(ggml_backend_buffer_name(buf), "CPU_Mapped") == 0
            && ctx->resident_src_bufs.insert(buf).second)
        ctx->resident_src_bytes += ggml_backend_buffer_get_size(buf);
    const size_t held = ctx->resident_src_bytes ? ctx->resident_src_bytes + RK_RESIDENT_SRC_HEADROOM : 0;
    return held > ctx->resident_floor_bytes ? held : ctx->resident_floor_bytes;
}

// First non-per-call decline wins: the later ones are its consequences (the latch makes every
// subsequent weight decline for the same reason), so the first is the one that names the fix.
static inline void rk_f16_stop(ggml_backend_rocket_context * ctx, const char * fmt, ...) {
    if (!ctx->f16_stop_why.empty()) return;
    char buf[256];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    ctx->f16_stop_why.append(buf);       // empty here; not operator=, see glibc_compat.c
    ctx->f16_stop_resident = ctx->resident_bytes;
}

static size_t rocket_meminfo_bytes(const char * field);   // defined below (init); read here and in build_resident
// Whether an int8 cache already holding `held` bytes may take a new weight of `est` bytes: the
// one admission rule of the three int8 caches (the RK3588 one-shot and resident routes, the
// RK3576 route), each of which charges its own bytes against int8_cache_budget. Past
// RK_INT8_BUDGET_BASE an auto budget also needs MemAvailable above int8_floor_bytes, read only
// while a weight is being admitted and latched on the first refusal, because the budget was
// sized from MemAvailable at init and the KV cache, the activations and any other route's
// resident weights are allocated after it.
static bool rk_int8_budget_admits(ggml_backend_rocket_context * ctx, size_t held, size_t est) {
    if (ctx->int8_cache_budget != 0 && held + est > ctx->int8_cache_budget) return false;
    if (ctx->int8_floor_bytes && held + est > RK_INT8_BUDGET_BASE) {
        if (ctx->int8_floor_hit) return false;
        const size_t avail = rocket_meminfo_bytes("MemAvailable");
        if (avail && avail < ctx->int8_floor_bytes) {
            ctx->int8_floor_hit = true;
            ROCKET_LOGI("[rocket] int8 weight budget: MemAvailable %zuMB fell below the %zuMB "
                        "reserve at %zuMB held; the remaining weights run on the fp16 path\n",
                        avail >> 20, ctx->int8_floor_bytes >> 20, held >> 20);
            return false;
        }
    }
    return true;
}

// The three knobs each integer route reads from BOTH its one-shot and its resident entry.
// Cached on the context rather than in a function static because they are per-backend, and
// read through one accessor so the default cannot drift between the two spellings of the
// same route. The rotation defaults differ by width on purpose: int8 is usable without it
// and int4 is not (cos ~0.79 -> ~0.98), so int8 opts in and int4 opts out.
static inline bool rocket_int8_hadamard(ggml_backend_rocket_context * ctx) {
    if (ctx->int8_hadamard < 0) ctx->int8_hadamard = rocket_knob_int("ROCKET_INT8_HADAMARD", 0);
    return ctx->int8_hadamard != 0;
}
static inline bool rocket_int4_hadamard(ggml_backend_rocket_context * ctx) {
    if (ctx->int4_hadamard < 0) ctx->int4_hadamard = rocket_knob_int("ROCKET_INT4_HADAMARD", 1);
    return ctx->int4_hadamard != 0;
}
// The CONFIGURED group, not a validated one: what makes a group usable differs between the
// two int4 routes (the one-shot degrades an invalid group to per-channel, the resident one
// declines), so each validates the value it gets.
static inline int rocket_int4_group(ggml_backend_rocket_context * ctx) {
    if (ctx->int4_group < 0) ctx->int4_group = rocket_knob_int("ROCKET_INT4_GROUP", 128);
    return ctx->int4_group;
}

// ---------------------------------------------------------------------------
// mul_mat
// ---------------------------------------------------------------------------

// Round M (rows) up to a multiple of 4. The driver's tiled matmul requires the
// total M be a multiple of 4 (rocket_matmul_plan rejects otherwise), but LLM
// prefill ubatches are arbitrary token counts. We pad A with zero rows up to
// Mp; the extra output rows are computed and discarded. Matmul rows are
// independent, so the first M rows are bit-identical to an unpadded run.
static inline int rocket_pad_m(int M) { return (M + 3) & ~3; }

// Minimum rows (M) worth offloading. Below it the offload LOSES to the CPU: the
// per-call fixed cost (dispatch, plus the full packB -- a weight only goes resident
// at M >= max_tile, so below that it is re-packed on EVERY call) outweighs the NPU's
// per-row throughput advantage.
//
// The crossover is where the NPU's cost meets the CPU's, per op:
//     NPU = dispatch + p*(K*N) + w*(M*K*N)      CPU = g*(M*K*N)
//     =>  M* = ( p + dispatch/(K*N) ) / (g - w)
// The K*N cancels out of the leading term, so M* is nearly MODEL-INDEPENDENT -- the
// packB you pay scales with the same K*N as the compute you gain. What remains is the
// dispatch term, which does NOT scale with K*N and so weighs more when the weights are
// small: a small model crosses LATER, though today the drift is a few rows. Measured [HW sweep
// 2026-11-21, RK1 at 927.5 MHz (the 900 MHz request), boot loader programs SPLL, F16, warm t/s
// NPU/CPU, governor performance, llama.cpp b11539, llama-bench -r 3, two passes within 1%; the NPU
// arm pinned to the A76s at -t 4, the CPU arm the faster of that and 8 threads on all cores]:
//
//              pp12   pp16   pp20   pp24   pp32   pp64   pp128     M*
//     0.8B     0.75   0.89   1.05   1.15   1.35   1.87   2.34      ~19
//     3B       0.84   1.00   1.25   1.44   1.79   2.64   3.77      ~16
//     8B       0.77   0.98   1.07   1.28   1.63   2.91   4.24      ~17
//
// Most of the move from the June crossovers (21-25 rows) is the backend build, not the clock or
// the boot loader: the June build on the same board crosses at ~19 on the 3B.
//
// Default 24: above every measured crossover by at least 5 rows, so NO model regresses below the
// CPU, and the 24..127 wins (1.15-4.2x) are taken. The boot-loader fix and the 816 -> 927.5 MHz
// clock together moved the June build 1.04-1.08x at these rows, so a board behind a boot loader
// that leaves SPLL unprogrammed keeps a margin at 24 [expected; measured on the 3B only].
// whisper.cpp is unchanged by it: whisper-small F16 on a 176 s clip ran 0.995-1.006x the older
// floor of 128 over three passes, transcript byte-identical (its beam-5 decode steps sit at 5
// rows; its prompt passes of 64-127 rows offload and tie). A CTC or transducer encoder's
// 2.6-10 s utterance offloads too: uncontended it gains, and beside another process on the same
// cores it wants OMP_WAIT_POLICY=PASSIVE. Quantized weights and MoE experts have their own
// (higher) floors, so this governs the F16/BF16 dense path alone.
//
// A floor of 4 (the old default) is a TRAP for hosts whose *decode* is batched:
// whisper.cpp defaults to beam search with beam_size=5 and batches all active decoders
// into ONE decode call, so every decode step arrives as M=5. It cleared a floor of 4,
// landed on the NPU, and ran 2.3x SLOWER than the CPU -- making end-to-end whisper a
// 1.40x NET LOSS. M=1 GEMV decode (llama.cpp) was never the only small-M case.
//
// Do NOT set this to max_tile (256) on the theory that the residency pivot is the right
// floor: llama streams its weights below 256 too and still wins big there (8B pp128 =
// 3.90x). Tunable via ROCKET_MIN_M.
static int rocket_min_m(void) {
    static const int m = [] {
        // Set-empty is UNSET (rocket_knob_int): atoi("")==0 would clamp to the floor 4 and
        // silently re-arm the beam/small-M offload trap the default exists to prevent.
        const int x = rocket_knob_int("ROCKET_MIN_M", 24);
        return x < 4 ? 4 : x;
    }();
    return m;
}

// Quantized (GGUF) weights take the per-call dequant->fp16 path unless they are resident
// (ROCKET_QUANT_RESIDENT), and the dequant is a fixed cost a micro-batch, so they cross later
// than F16. What the floor weighs is this process's two choices for one op, and the CPU's half
// depends on where the weight lives:
//
//   in a host buffer (llama.cpp with its repack off, which the offload needs): the CPU kernel is
//   the un-repacked one. The offload crosses it at 24-28 rows on every model measured and runs
//   1.42-1.82x it at 48, the default.
//   in a CPU_REPACK buffer whose original bytes the host registered: the CPU kernel is the
//   repacked one. The crossover is 45-81 rows, and at 96, the default, the offload runs
//   1.13-1.79x it.
//
// The models: Qwen3.5-0.8B, Llama-3.2-3B, Phi-4-mini, Ministral-3-8B, Qwen3.5-9B and (repacked
// only) Qwen3.6-27B Q4_K_M, and Llama-3.2-3B Q8_0; streamed, one micro-batch of M rows, 4 pinned
// threads, the repacked baseline the faster of 4 pinned and 8 unpinned [HW sweep 2026-11-29, RK1,
// SPLL programmed, llama.cpp b11539]. What the floor costs a prompt is its last micro-batch: 700
// tokens of Llama-3.2-3B Q4_K_M (512 rows and a tail of 188) prefill at 77.4 t/s, where the former
// default of 256 ran the tail on the CPU for 37.3. ROCKET_MIN_M_QUANT sets both floors; neither
// goes below rocket_min_m(). Native int4/int8 modes re-quantize F16 weights, not ggml_is_quantized
// ones, so this gate covers the dequant path alone.
static int rocket_min_m_quant(bool repacked) {
    static const int set = rocket_knob_int("ROCKET_MIN_M_QUANT", -1);
    const int x = set >= 0 ? set : repacked ? 96 : 48;
    const int base = rocket_min_m();
    return x < base ? base : x;
}

// MUL_MAT_ID (MoE routed-expert FFN) offload. THREE states, because the route's two
// regimes have opposite signs and one flag has to distinguish them:
//
//   ROCKET_MOE unset  -> AUTO (the default). Claim a MoE expert op only where the offload
//                        is measured to WIN and can be guaranteed to stay in that regime:
//                        a GGUF-quantized expert stack, on the RK3588, whose whole
//                        [K,N,n_expert] stack the residency pre-flight can reserve before
//                        the first ingest. That route runs the expert GEMMs as resident
//                        int8 with no host dequant, and on gpt-oss-20b it is 1.71x the CPU
//                        at pp512 and 2.11x at pp2048 [HW sweep 2026-08-27, 600 MHz, two
//                        passes]. A quantized stack the budget cannot hold streams where its
//                        experts receive rocket_moe_stream_rows() rows. Any other stack that does
//                        not qualify is left on the CPU.
//   ROCKET_MOE=1      -> FORCED. Claim every MUL_MAT_ID the handler can compute, including
//                        the ones AUTO declines: an F16/F32/BF16 expert stack (no host
//                        dequant to delete, so nothing to gain) and a stack too large for
//                        the resident budget, which half-ingests and streams the rest. On a
//                        board that nearly fits, that streaming is CHEAPER than AUTO's
//                        CPU placement and this is the faster setting (+6-13% at pp512 and
//                        +18-21% at pp2048 on gpt-oss, measured twice); on a board that does
//                        not, it is the loss the
//                        pre-flight exists to avoid (0.97x the experts-on-CPU baseline at
//                        pp512 and 52% resident). It is the A/B arm and the configuration
//                        every archived MoE measurement was taken under. Faster where it
//                        fits, unsafe where it does not -- which is exactly why it is not
//                        what an unset knob selects.
//   ROCKET_MOE=0      -> OFF. Experts stay on the CPU whatever the shape.
//
// The fp16 streaming route is what made this opt-in in the first place: each expert weight is
// dequantized to fp16 on the host EVERY micro-batch, and MoE has ~n_expert times more distinct
// weights per layer than a dense model, each amortized over only M_e ~= n_tokens*n_expert_used/
// n_expert rows. It ran at 0.25-0.82x the CPU until the conversion moved to NEON lanes and the
// GEMMs onto the persistent streaming context; today it wins from the row count above, so AUTO
// takes it for what the native-quant route below cannot hold.
enum rocket_moe_mode_e { ROCKET_MOE_OFF = 0, ROCKET_MOE_AUTO = 1, ROCKET_MOE_FORCED = 2 };
static int rocket_moe_mode(void) {
    static const int v = [] {
        const char * e = getenv("ROCKET_MOE");
        if (!e || !*e)          return (int)ROCKET_MOE_AUTO;     // unset -> the safe default
        else if (atoi(e) > 0)   return (int)ROCKET_MOE_FORCED;   // explicit opt-in to every route
        else                    return (int)ROCKET_MOE_OFF;
    }();
    return v;
}

// Minimum n_tokens (the micro-batch's token count) for a MUL_MAT_ID op to offload at all,
// in every ROCKET_MOE state. A MoE op's per-expert row count is M_e ~= n_tokens * n_expert_used /
// n_expert, so n_tokens is a handle on the per-expert GEMM size, but not the one AUTO places on:
// the row and work floors in supports_op do that per architecture. What this floor decides is
// WHEN THE ONE-TIME EXPERT INGEST IS PAID, because the first micro-batch the gate admits is the one
// that ingests. The default, 128, lets a 128-511 token prompt use the NPU and so charges that
// prompt the ingest: 14-26 s on DeepSeek-V2-Lite, gpt-oss-20b and Qwen3-30B-A3B [HW sweep
// 2026-11-24, RK1, SPLL programmed]. ROCKET_MOE_MIN_TOKENS=512 keeps the ingest off short first
// prompts, at the cost of running them, and every -ub under 512, with the experts on the CPU.
// Decode (n_tokens 1) stays on the CPU either way. Never below rocket_min_m().
static int rocket_moe_min_tokens(void) {
    static const int m = [] {
        const int x = rocket_knob_int("ROCKET_MOE_MIN_TOKENS", 128);
        const int base = rocket_min_m();
        return x < base ? base : x;
    }();
    return m;
}

// NATIVE-QUANT MoE experts: route a GGUF-QUANTIZED expert weight through the resident int8
// group-wise path (ingest once -> int8 codes resident on the NPU) instead of dequantizing it
// to fp16 on the host every micro-batch. ON by default -- it is the reason the MoE offload
// can win at all on the models that ship quantized, and under AUTO placement it is the only
// MoE route claimed. ROCKET_MOE_NATIVE=0 forces the fp16 dequant route, which is the A/B
// baseline for the native path (and the only route for an F16 expert, which has no dequant
// to delete); AUTO then claims no MoE op at all, since the route it would fall to is the
// one that loses.
static bool rocket_moe_native_on(void) {
    static const int v = rocket_knob_on("ROCKET_MOE_NATIVE", true);
    return v > 0;
}

// ROCKET_MOE_GROUP=g pins the K-group the native-quant path quantizes on (0/unset = auto,
// see rocket_moe_pick_group). The group is the accuracy/speed dial: readback scales as
// K/group and these integer paths are readback-bound, so a fine group is more faithful
// and proportionally slower. Exists for the A/B; auto picks the readback floor.
static int rocket_moe_group_env(void) {
    static const int g = [] { const int x = rocket_knob_int("ROCKET_MOE_GROUP", 0); return x < 0 ? 0 : x; }();
    return g;
}

// ROCKET_MOE_M_BUCKET: the FLOOR of the bucket ladder the ragged per-expert row count is rounded
// up onto (default 16 rows). See rocket_moe_bucket_m for why bucketing is mandatory rather than a
// tuning knob, and for the ladder itself. Rounded up to a power of two: the ladder puts its
// intermediate rung at 1.5x each power, so a power-of-two floor is what keeps every rung on the
// M%4 rule of librocketnpu's resident int8 planner (a library rule; the silicon computes any M).
// Cached like every other knob here, and now it matters: the placement gate reads this per
// MoE node per graph split (the per-expert row floor), not just once per context at bucket
// time, so an uncached getenv would sit on a path the scheduler walks every micro-batch.
static int rocket_moe_m_bucket_env(void) {
    static const int p = [] () -> int {
        int g = rocket_knob_int("ROCKET_MOE_M_BUCKET", 16);
        if (g < 4) g = 4;
        int q = 4;
        while (q < g && q < (1 << 20)) q <<= 1;
        return q;
    }();
    return p;
}

// ROCKET_MOE_STREAM_ROWS: the fewest rows an expert must receive (M_e) before AUTO claims a stack
// the residency budget cannot hold and streams it -- dequantizes each expert to fp16 once a
// micro-batch and runs the GEMM on the NPU. 0 leaves such a stack on the CPU at any row count.
// What a streamed expert pays is its dequant and its weight pack, both proportional to K*N and
// independent of the rows, so the floor is a row count, where a resident expert's floor is the
// work its dispatch carries (ROCKET_MOE_MIN_WORK). Against the CPU, every expert streamed and
// none resident [HW sweep 2026-11-29, RK1, SPLL programmed, llama.cpp b11539, repack off]:
//
//     M_e     DeepSeek-V2-Lite   gpt-oss-20b   Qwen3-30B-A3B
//      12          0.63x
//      16                           0.96x
//      24          0.97x
//      32                           1.64x          1.20x
//      48          1.45x
//      64                           2.48x
//     128                                          1.55x
//     192/256      1.42x            3.71x
//
// The crossing is between 16 and 24 rows on gpt-oss, between 24 and 32 on DeepSeek and under 32 on
// Qwen3, where it is not bracketed, so 32 is above all three. With about a third of the experts
// resident, streaming the rest over leaving it on the CPU reads, under the default placement, 1.62x
// at 32 rows and 2.13x at 64 on gpt-oss and 1.13x at 32 and 1.37x at 48 on DeepSeek; on
// Qwen3-30B-A3B, whose 80 of 144 stacks are what the RAM holds, 1.14x at 32 and 1.28x at 128.
static int rocket_moe_stream_rows(void) {
    static const int v = [] { const int x = rocket_knob_int("ROCKET_MOE_STREAM_ROWS", 32); return x < 0 ? 0 : x; }();
    return v;
}

// ROCKET_MOE_MIN_WORK: the least work ONE expert dispatch must carry, in mega-MACs
// (M_e * K * N / 1e6), for the offload to pay for its fixed cost. This is the placement gate's
// SECOND floor, and it is the one that separates the architectures; the row floor above is a
// tile-geometry requirement and cannot do this job. See the gate in supports_op for the
// derivation and the map it is fitted to.
//
// Cached like the rest -- the gate reads it per MoE node per graph split.
static int rocket_moe_min_work_mmac(void) {
    static const int w = [] () -> int {
        int v = rocket_knob_int("ROCKET_MOE_MIN_WORK", 30);
        if (v < 0) v = 0;                    // 0 disables the floor
        return v;
    }();
    return w;
}

// ROCKET_QUANT_RESIDENT=1: hold a quantized GGUF weight's DEQUANTIZED fp16 form
// RESIDENT in NPU BOs (dequant once, then the F16 prepacked path) instead of
// re-dequantizing AND re-packing it every micro-batch (the streaming tax).
// Lifts quant prefill from ~0.64x toward F16 parity and fixes the -ub 512 /
// short-follow-up cases the -ub 2048 amortization can't, at the cost of the full
// fp16 resident footprint (negating the quant RAM saving) -- so it is opt-in, for
// the "quantized-for-download-size, RAM-to-spare" case. Cached like rocket_min_m so
// the no-ctx device supports_op path can read it without a context handle.
// On when ROCKET_QUANT_RESIDENT is a positive MB budget, "1" (blanket), or "auto"
// (budget sized from free RAM at init); off for "0" / unset. The budget VALUE is applied
// to ctx->cache_budget in ggml_backend_rocket_init (this no-ctx gate only reports on/off,
// so the device supports_op path can read it without a context handle).
// ROCKET_INT8, read without a context handle. The RK3576 branch of supports_op needs it:
// on that part the W8A8 route is the only matmul route, so whether the op can be claimed
// at all depends on whether int8 mode is on. ctx->int8_mode is the same knob and stays
// the one the dispatch reads.
static bool rocket_int8_mode_on(void) {
    static const int v = rocket_knob_on("ROCKET_INT8", false);
    return v > 0;
}
// ROCKET_INT4, read without a context handle, for the same reason: the precision gate in
// supports_op must know whether an F16/F32 weight's activation can be quantized to 4 bits.
// ctx->int4_mode is the same knob and stays the one the dispatch reads.
static bool rocket_int4_mode_on(void) {
    static const int v = rocket_knob_on("ROCKET_INT4", false);
    return v > 0;
}

static bool rocket_quant_resident_on(void) {
    static const int v = [] {
        const char * e = getenv("ROCKET_QUANT_RESIDENT");
        return (e && (strcmp(e, "auto") == 0 || atoi(e) > 0)) ? 1 : 0;
    }();
    return v > 0;
}

// ROCKET_F16_RESIDENT: the F16 sibling of ROCKET_QUANT_RESIDENT. Holds a static F16
// weight's scattered tiles RESIDENT in NPU BOs for ALL K -- not just the K<=2048 whisper
// default -- so the big LLM weights (attn/FFN, K in {3072,8192,...}) pay their weight
// scatter (packB) ONCE and reuse it across every later micro-batch / prefill instead of
// re-scattering per call (the streaming tax). Measured net win over the fused-streaming
// default [HW sweep 2026-08-29, pp2048 at the default -ub, 600 MHz, three rotated passes:
// 1.078-1.084x on Llama-3.2-3B, Ministral-3-3B and Phi-4-mini F16]. QKV/gate-up fusion is KEPT
// (see rocket_fuse_on): a fusable group routes through ggml_backend_rocket_mul_mat_group_resident
// (one resident combined-N weight), stacking the packB-once win with fusion's shared packA +
// single submit -- both levers, not a trade.
//
// Decode-safe by design: it does NOT madvise the F16 source (that stays behind the separate,
// prefill-only ROCKET_PREPACK_MADVISE), so the GGUF stays mapped for CPU decode. The resident
// tiles DUPLICATE the still-mapped GGUF, so this is the "F16-for-quality, RAM-to-spare" case
// (roughly, models that fit ~2x in RAM); the auto budget below caps residency and a runtime
// MemAvailable floor (build_resident) latches before an OOM, streaming the overflow.
//
// On for "auto" (budget sized from free RAM at init), a positive MB budget, or "1"; off for
// "0"/unset. Cached like rocket_quant_resident_on so the no-ctx supports_op path can read it.
static bool rocket_f16_resident_on(void) {
    static const int v = [] {
        const char * e = getenv("ROCKET_F16_RESIDENT");
        return (e && (strcmp(e, "auto") == 0 || atoi(e) > 0)) ? 1 : 0;
    }();
    return v > 0;
}

// FLASH_ATTN_EXT offload is ON by default, context-gated; ROCKET_FLASH_ATTN=0 disables it.
// It is numerically faithful (FA-NPU perplexity == FA-CPU, primitive cos=1.000000). The
// handler is multicored (heads fanned across worker fds), host-softmax, and submit-chained
// through a persistent batched context (rocket-userspace ROCKET_FA_CHAIN), so with the n_kv
// gate below it is parity-or-win across prefill depths: [HW sweep, F16, 600 MHz, -r3]
// 1.50x @8K, 1.25x @16K, with short prompts (n_kv < gate) and single-token decode kept on
// the CPU. Gating: the per-op n_kv gate (ROCKET_FLASH_ATTN_MIN_KV, default 1024) keeps short
// context on the CPU, and ROCKET_FLASH_ATTN_MIN_T (default 16) keeps decode on the CPU.
static bool rocket_flash_attn_on(void) {
    static const int v = rocket_knob_int("ROCKET_FLASH_ATTN", 1);
    return v > 0;
}
static int rocket_flash_attn_min_t(void) {
    static const int t = [] { const int x = rocket_knob_int("ROCKET_FLASH_ATTN_MIN_T", 16); return x < 1 ? 1 : x; }();
    return t;
}
// ROCKET_FLASH_ATTN_MIN_KV (default 1024): an FA op offloads only when n_kv >= this. With the
// per-worker QK/AV submit chaining default-on (rocket-userspace ROCKET_FA_CHAIN, persistent
// batched context), the FA-NPU-vs-CPU prefill crossover is ~2K: chained
// FA-NPU is parity at <=1K (1.00x @512, 0.97x @1024) and a growing win above (1.02x @2048,
// 1.07x @4096, 1.45x @8K). The gate sits at 1024 — the Gemma-4 sliding-window length — so the
// 40 windowed LOCAL layers (n_kv capped at 1024, where chaining helps most) offload at long
// context (the multi-rep win is 1.50x @8K / 1.25x @16K WITH them, vs 1.15x global-layers-only),
// while shorter prompts and decode stay on the CPU. [HW sweep 2026-06-28,
// F16, 600 MHz, -r3] Gate on n_kv (KV/context length), NOT n_tokens: under llama.cpp's
// 512-token ubatching every FLASH_ATTN_EXT op has n_tokens~512 regardless of total context,
// so only n_kv tells a short prompt from a deep ubatch in a long one; each ubatch
// independently picks the faster backend (both are correct).
static int rocket_flash_attn_min_kv(void) {
    static const int kv = [] { const int x = rocket_knob_int("ROCKET_FLASH_ATTN_MIN_KV", 1024); return x < 1 ? 1 : x; }();
    return kv;
}
// ROCKET_FLASH_ATTN_UNMASKED (default 1) admits FLASH_ATTN_EXT ops that carry no mask (encoder
// self-attention, and a decoder's cross-attention); 0 declines them. See the gate in supports_op.
static bool rocket_flash_attn_unmasked(void) {
    static const int v = rocket_knob_int("ROCKET_FLASH_ATTN_UNMASKED", 1);
    return v > 0;
}
// ROCKET_FA_THREADS: worker count for the FLASH_ATTN_EXT handler's HOST gather and scatter, default
// 4, clamped to the shared dequant pool's worker count (the pool runs the chunks, so a request above
// its size buys nothing). The walks -- the Q convert, the K copy, the V transpose, the mask copy and
// the output scatter -- run on the dispatch thread while the ggml scheduler waits, so what they take
// is wall. Four workers against one is 1.015-1.032x of an F16 prefill on Llama-3.2-3B at pp4096 (five
// rotated pairs) and 1.003-1.029x on Gemma-4-12B at pp2048 (five pairs), above 1 in all ten, and
// halves the walks (1.74 -> 0.87 s a Gemma prefill) [HW sweep 2026-11-29, RK1, SPLL programmed]. A
// chunk writes a disjoint range of rows and computes what the serial walk computes: the test suite
// holds the row converters bit-identical at every chunk count on the host. 1 is the serial walk,
// byte for byte, with no pool touched.
static int rocket_fa_threads(void) {
    static const int v = [] { const int x = rocket_knob_int("ROCKET_FA_THREADS", 4); return x < 1 ? 1 : x; }();
    return v;
}
// ROCKET_FA_QSCALE (default 1): fold the op's scale into Q as the handler converts Q to fp16,
// and hand the driver a scale of 1. The QK contraction accumulates in fp32 on the NPU but
// writes an fp16 score surface, so a RAW q.k past 65504 overflows there, where llama.cpp's F32
// declaration says it must not; folded, the surface carries scale*q.k and overflows only past
// 65504/scale (8x at head_dim 64, 16x at 256). The score is the same function either way,
// softcap*tanh(scale*q.k/softcap) + mask, and Q takes one fp16 rounding either way.
// test-rocket-fa carries a case whose raw q.k runs 60000-135000. =0 restores the unscaled
// surface.
static bool rocket_fa_qscale_on(void) {
    static const int v = rocket_knob_int("ROCKET_FA_QSCALE", 1) != 0;
    return v != 0;
}
// ROCKET_FLASH_ATTN_NO_CTX=1 forces the per-call mt path (fresh worker fds + per-call score
// scratch every call) instead of the persistent FA context. The persistent context is the
// default (it removes the per-layer fd open/close + the 8-16 MB sc/P mmap churn that bites at
// long context); this knob exists to A/B the two paths under identical thermal conditions, the
// FA analogue of ROCKET_NO_STREAM for the matmul path.
static bool rocket_flash_attn_no_ctx(void) {
    static const int v = rocket_knob_int("ROCKET_FLASH_ATTN_NO_CTX", 0);
    return v > 0;
}

// The backend-side host kernels below
// (rocket_pack_activations f32->fp16, rocket_unpack_output fp16->f32*scale, and the
// streaming weight_dequant bf16/quant->fp16) are NOT covered by the driver's
// ROCKET_MM_PROFILE (which times only the driver: packA/packB/wait/read). This sizes those
// host costs separately. The weight_dequant bucket matters most: the per-microbatch
// bf16/quant->fp16 decode is the dominant host cost of a quantized-GGUF prefill, so leaving
// it unattributed would understate host-bound work and flatter the driver's "wait" share --
// the exact host-vs-dispatch axis these probes exist to decide. Gated by the SAME
// ROCKET_MM_PROFILE knob so the breakdown prints alongside the driver's profile at exit.
// These run on the backend's graph_compute dispatch thread (the driver's worker threads are
// downstream), and an armed probe serializes graph_compute across backend instances
// (rocket_diag_serialize), so the accumulators need no lock of their own.
static int rocket_convprof_on(void) {
    static const int v = getenv("ROCKET_MM_PROFILE") ? 1 : 0;
    return v;
}
// ROCKET_DEBUG / ROCKET_DEBUG_GRAPH gate per-split/per-matmul stderr in the hot
// graph_compute path; cache them once (presence-check, any value truthy) so the loop
// doesn't re-scan environ per node -- the same lazy-cache idiom as the knobs above,
// and always compiled (unlike the ROCKET_DIAGNOSTICS helpers). The cache is a function-local
// static const, whose initialization C++ makes thread-safe, as every knob cache here is.
static bool rocket_debug_on(void) {
    static const int v = getenv("ROCKET_DEBUG") ? 1 : 0;
    return v > 0;
}
static bool rocket_debug_graph_on(void) {
    static const int v = getenv("ROCKET_DEBUG_GRAPH") ? 1 : 0;
    return v > 0;
}
static double rocket_now_ms(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}
static struct { double pack_ms, unpack_ms, dequant_ms, pack_elems, unpack_elems, dequant_elems;
                long pack_calls, unpack_calls, dequant_calls, pack_reused; } g_convprof;
static int g_convprof_armed = 0;
// The profiler dumps below (this one, i8prof, moeprof, moecos) go out on the rocket_log
// channel, NOT GGML_LOG_*. They are measurement lines, and the tool they have to survive is
// llama-bench -- which installs a no-op ggml log callback and swallows everything sent
// through ggml. ROCKET_LOG_STDERR=1 tees the rocket channel to stderr past that. A profiler
// whose output is silenced by the profiling harness is worse than no profiler: it reads as
// "nothing to report".
static void rocket_convprof_dump(void) {
    ROCKET_LOGI(
        "ROCKET convert total(ms): pack_act=%.0f (%ld calls, %ld reused, %.0fM elems) "
        "weight_dequant=%.0f (%ld calls, %.0fM elems) "
        "unpack_out=%.0f (%ld calls, %.0fM elems)\n",
        g_convprof.pack_ms,    g_convprof.pack_calls,    g_convprof.pack_reused, g_convprof.pack_elems / 1e6,
        g_convprof.dequant_ms, g_convprof.dequant_calls, g_convprof.dequant_elems / 1e6,
        g_convprof.unpack_ms,  g_convprof.unpack_calls,  g_convprof.unpack_elems  / 1e6);
}
static void rocket_convprof_add(double ms, double elems, bool is_unpack) {
    if (!g_convprof_armed) { atexit(rocket_convprof_dump); g_convprof_armed = 1; }
    if (is_unpack) { g_convprof.unpack_ms += ms; g_convprof.unpack_elems += elems; g_convprof.unpack_calls++; }
    else           { g_convprof.pack_ms   += ms; g_convprof.pack_elems   += elems; g_convprof.pack_calls++;   }
}
// The per-microbatch streaming weight dequant (bf16 / Q8_0 / Q4_K / MXFP4 / ... -> fp16) runs
// in the backend BEFORE the driver is entered, so neither ROCKET_MM_PROFILE nor the pack/unpack
// brackets above see it -- yet it is the dominant host cost of a quantized-GGUF prefill. Its own
// bucket keeps the breakdown honest (the MoE handler already times its equivalent in g_moeprof).
static void rocket_convprof_add_dequant(double ms, double elems) {
    if (!g_convprof_armed) { atexit(rocket_convprof_dump); g_convprof_armed = 1; }
    g_convprof.dequant_ms += ms; g_convprof.dequant_elems += elems; g_convprof.dequant_calls++;
}

// FLASH_ATTN_EXT handler timing probe (ROCKET_FA_TIMING=1, off by default; separate from
// ROCKET_MM_PROFILE so both can run together). The handler's outer strided-ggml -> dense-fp16
// gather (Q F32->F16, the strided K/V cache views, the mask) and the F32 scatter are single-
// threaded host loops the driver's ROCKET_MM_PROFILE does NOT see; this isolates them from the
// on-NPU compute so "is the gather worth threading?" is a measurement, not a guess. The gather
// is O(n_kv) per op, so its share is expected to grow with context. Near-zero when off (one
// cached env check + a branch; no clock reads). Armed, it serializes graph_compute across
// backend instances (rocket_diag_serialize), which is what lets g_fatiming go unlocked.
static bool rocket_fatiming_on(void) {
    static const int v = getenv("ROCKET_FA_TIMING") ? 1 : 0;
    return v > 0;
}
static struct { double gather_ms, compute_ms, scatter_ms; long calls; int min_kv, max_kv; } g_fatiming
    = { 0, 0, 0, 0, 1 << 30, 0 };
static int g_fatiming_armed = 0;
static void rocket_fatiming_dump(void) {
    double tot = g_fatiming.gather_ms + g_fatiming.compute_ms + g_fatiming.scatter_ms;
    if (tot <= 0) return;
    ROCKET_LOGI(   // the rocket channel, as the other profiler dumps: llama-bench silences ggml's
        "ROCKET FA total(ms): gather=%.0f (%.0f%%) compute=%.0f (%.0f%%) scatter=%.0f (%.0f%%) "
        "over %ld ops, n_kv [%d..%d]\n",
        g_fatiming.gather_ms,  100.0 * g_fatiming.gather_ms  / tot,
        g_fatiming.compute_ms, 100.0 * g_fatiming.compute_ms / tot,
        g_fatiming.scatter_ms, 100.0 * g_fatiming.scatter_ms / tot,
        g_fatiming.calls, g_fatiming.min_kv, g_fatiming.max_kv);
}
// FLASH_ATTN_EXT handler output checksum (ROCKET_FA_CHECKSUM=1, off by default). The handler's
// five host walks answer to ROCKET_FA_THREADS, and the claim that splitting them is bit-identical
// at every chunk count is an argument about disjoint index ranges rather than a measurement. This
// makes it a measurement: an FNV-1a over every byte the handler writes to dst, accumulated across
// every offloaded op and printed at exit, so two runs that differ in nothing but the chunk count
// can be compared by one number.
//
// WHY IT LIVES HERE AND NOT IN A GATE. A wrong split computes a full, correctly sized, entirely
// plausible surface, and the end-to-end instruments cannot see it: a greedy continuation absorbs
// a small difference and prints the same text, and llama-perplexity, which does reach this
// handler (Ministral-3-3B F16 at -c 2048 -fa on [HW sweep 2026-09-07]), shows a split error only
// as a perplexity change it cannot attribute to an op. llama-bench reaches it too and reports no
// number that depends on the arithmetic -- so without this knob neither tool has an observable
// that names the handler.
//
// READ IT UNDER llama-bench -v. The checksum prints from an atexit handler, and a tool built on
// llama.cpp's common_init, llama-perplexity among them, installs an asynchronous log that
// discards messages once its worker has paused, so the line never appears there.
//
// The hash is over the RAW dst bytes, which is what bit-identical means. dst is contiguous by the
// supports_op gate, so ggml_nbytes covers exactly the surface written. Off by default and read
// once: one cached env check and a branch, no hashing, on every arm that is being timed.
//
// WHAT THIS KNOB CANNOT DECIDE ON ITS OWN. It compares one run against one run, so it gates the
// chunk count only if the handler is reproducible at a FIXED chunk count -- and on gemma4-12b F16
// at pp2048 it is not: two runs differing in nothing disagreed twice in seven on one build, same
// graph, same 288 ops and 2818572288 bytes [HW 2026-09-07, RK1]. Six runs under level 2 were then
// identical in all 288 op lines. A replay of the dumped op named the cause: the RK3588's three
// cores do not compute fp16 identically on output lane 0 of each 16-channel group (n%16==0), and
// the rocket driver places each job on a core by load. The replay gave the odd value in 7-91% of
// trials at 5 workers and in none of 200 at 1 [HW sweep 2026-09-26/27, RK1]. So an equality
// across k measures the split PLUS the core each job ran on. Run the null arm against itself
// first, the way a paired A/B does for time, or compare the hashes at ROCKET_N_THREADS=1.
//
// ROCKET_FA_CHECKSUM=2 ADDS PER-OP LINES, AND THAT IS WHAT LOCALIZES A MOVING HASH. One
// aggregate hash says a run differed; it cannot say where, and the two candidates -- one op
// wrong every time on some shape, or any op wrong occasionally -- look identical from it.
// Level 2 records a hash per op with the shape beside it, so two runs diff to the op index.
// Level 1 is unchanged and stays the cheap gate.
//
// ROCKET_FA_CHECKSUM=3 ALSO HASHES WHAT THE OP READ. Once two runs disagree at one op, the next
// question is whether that op's inputs already differed -- an upstream op wrote a different Q, K,
// V or mask -- or the handler turned the same inputs into a different output. Level 3 adds the
// FNV-1a of the four dense fp16 tiles the driver is handed (Qd, Kd, Vd, Md), after the gather and
// hashed after the scatter so the timing buckets never see it. Equal input hashes with a different
// output hash put the difference inside the handler and the device; a different input hash puts
// it upstream. The level-2 line gains four fields, so a level-2 parser still reads its prefix.
//
// ROCKET_FA_DUMP_OP=N (with ROCKET_FA_DUMP_DIR, default /tmp) writes op N's dense tiles and its
// fp16 output to five raw files, so two runs that disagree at N can be compared value by value.
// Op N counts offloaded ops from 0, as the level-2 lines do.
static int rocket_facheck_level(void) {
    static const int v = [] { const char * e = getenv("ROCKET_FA_CHECKSUM"); const int x = e ? atoi(e) : 0; return x < 0 ? 0 : x; }();
    return v;
}
static bool rocket_facheck_on(void) {
    return rocket_facheck_level() > 0;
}
/* 0xcbf29ce484222325 and 0x100000001b3 are FNV-1a's standard 64-bit offset basis and prime,
 * written in hex because the decimal basis is 20 digits and a dropped one still compiles, still
 * hashes, and still compares equal across runs -- so the mistake is invisible to every use here
 * and visible only to someone checking the number with a standard implementation. Which is the
 * point of using a standard hash: the value is reproducible outside this file. */
static struct { uint64_t h; long calls; size_t bytes; } g_facheck = { 0xcbf29ce484222325ULL, 0, 0 };
static int g_facheck_armed = 0;
// One entry per offloaded op at level 2. A graph's ops are computed one at a time, and an
// armed checksum serializes graph_compute across backend instances (rocket_diag_serialize),
// so this and the running hash above need no lock.
struct rocket_facheck_op { uint64_t h; int n_tokens, n_head, n_kv; size_t bytes; uint64_t hq, hk, hv, hm; };
static std::vector<rocket_facheck_op> g_facheck_ops;
static void rocket_facheck_dump(void) {
    if (!g_facheck.calls) return;
    GGML_LOG_INFO("ROCKET FA checksum: %016llx over %ld ops, %zu bytes\n",
                  (unsigned long long)g_facheck.h, g_facheck.calls, g_facheck.bytes);
    for (size_t i = 0; i < g_facheck_ops.size(); i++) {
        const rocket_facheck_op & o = g_facheck_ops[i];
        if (rocket_facheck_level() >= 3)
            GGML_LOG_INFO("ROCKET FA op %04zu: %016llx n_tokens=%d n_head=%d n_kv=%d bytes=%zu "
                          "q=%016llx k=%016llx v=%016llx m=%016llx\n",
                          i, (unsigned long long)o.h, o.n_tokens, o.n_head, o.n_kv, o.bytes,
                          (unsigned long long)o.hq, (unsigned long long)o.hk,
                          (unsigned long long)o.hv, (unsigned long long)o.hm);
        else
            GGML_LOG_INFO("ROCKET FA op %04zu: %016llx n_tokens=%d n_head=%d n_kv=%d bytes=%zu\n",
                          i, (unsigned long long)o.h, o.n_tokens, o.n_head, o.n_kv, o.bytes);
    }
}
static uint64_t rocket_fnv1a(const void * data, size_t nbytes) {
    const unsigned char * p = (const unsigned char *)data;
    uint64_t h = 0xcbf29ce484222325ULL;
    for (size_t i = 0; i < nbytes; i++) { h ^= p[i]; h *= 0x100000001b3ULL; }
    return h;
}
// Inputs of the op being checked, set by the handler just before rocket_facheck_add at level 3.
static uint64_t g_facheck_in[4];
// One raw dump file, created new: O_CREAT|O_EXCL|O_NOFOLLOW, mode 0600, relative to a
// directory fd the caller opened once. The name is predictable on purpose (the diff script
// globs it), and the documented launch is `sudo -E`, so a plain fopen into the default /tmp
// would let any local user plant a symlink at the next name and have the root process
// truncate its target. O_EXCL refuses any existing name, a symlink included, and the file is
// readable only by the process's user, since it holds model intermediates. A collision or a
// name too long for the buffer is reported and that tile is skipped; nothing is replaced.
// Returns true iff the whole tile was written.
static bool rocket_fadump_write(int dirfd, const char * dir, long op, const char * tag,
                                const void * data, size_t n) {
    char name[128];
    const int len = snprintf(name, sizeof name, "fa_op%04ld_pid%d_%s.f16", op, (int)getpid(), tag);
    if (len < 0 || (size_t)len >= sizeof name) {
        GGML_LOG_WARN("rocket FA dump: file name for op %ld tag %s does not fit -- skipped\n", op, tag);
        return false;
    }
    const int fd = openat(dirfd, name, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (fd < 0) {
        GGML_LOG_WARN("rocket FA dump: cannot create %s/%s (%s) -- an existing file is never "
                      "replaced; skipped\n", dir, name, strerror(errno));
        return false;
    }
    const char * p = (const char *)data;
    size_t left = n;
    while (left) {
        const ssize_t w = write(fd, p, left);
        if (w < 0 && errno == EINTR) continue;
        if (w <= 0) break;
        p += w; left -= (size_t)w;
    }
    close(fd);
    if (left) GGML_LOG_WARN("rocket FA dump: short write %s/%s\n", dir, name);
    return left == 0;
}
// The directory the five tiles go to, opened once: O_DIRECTORY so a path that is not one is
// refused, O_NOFOLLOW so the final component cannot be a planted link. Returns -1 (and says
// why) when it cannot be opened, and the dump is skipped.
static int rocket_fadump_open_dir(const char * dir) {
    const int fd = open(dir, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0)
        GGML_LOG_WARN("rocket FA dump: cannot open directory %s (%s) -- dump skipped\n",
                      dir, strerror(errno));
    return fd;
}
// ROCKET_FA_DUMP_OP: the offloaded-op index to dump, or -1.
static long rocket_fadump_op(void) {
    static const long v = [] {
        const char * e = getenv("ROCKET_FA_DUMP_OP");
        return (e && *e) ? atol(e) : -1L;         // an empty value is unset, not op 0
    }();
    return v;
}
static void rocket_facheck_add(const void * data, size_t nbytes, int n_tokens, int n_head, int n_kv) {
    if (!g_facheck_armed) { atexit(rocket_facheck_dump); g_facheck_armed = 1; }
    const unsigned char * p = (const unsigned char *)data;
    uint64_t h = g_facheck.h;
    // The per-op hash is over this op's bytes alone, from the standard basis, so it is
    // comparable across runs on its own; the running hash stays a chain over every op.
    uint64_t ho = 0xcbf29ce484222325ULL;
    for (size_t i = 0; i < nbytes; i++) {
        h  ^= p[i]; h  *= 0x100000001b3ULL;
        ho ^= p[i]; ho *= 0x100000001b3ULL;
    }
    g_facheck.h = h; g_facheck.calls++; g_facheck.bytes += nbytes;
    if (rocket_facheck_level() >= 2)
        g_facheck_ops.push_back({ ho, n_tokens, n_head, n_kv, nbytes,
                                  g_facheck_in[0], g_facheck_in[1], g_facheck_in[2], g_facheck_in[3] });
}
static void rocket_fatiming_add(double gather_ms, double compute_ms, double scatter_ms, int n_kv) {
    if (!g_fatiming_armed) { atexit(rocket_fatiming_dump); g_fatiming_armed = 1; }
    g_fatiming.gather_ms += gather_ms; g_fatiming.compute_ms += compute_ms;
    g_fatiming.scatter_ms += scatter_ms; g_fatiming.calls++;
    if (n_kv < g_fatiming.min_kv) g_fatiming.min_kv = n_kv;
    if (n_kv > g_fatiming.max_kv) g_fatiming.max_kv = n_kv;
}

// Row fan-out for the per-call host converts: the fp16 route's activation scaling and output
// unscaling (below), and the integer routes' activation quant, its rotation, the int32 dequant
// and the group-wise int4 quant. Each of them computes a row from that row alone, so splitting
// the rows over threads is bit-identical to the serial loop at any chunk count. They run on
// the graph_compute thread before or after a device call, with the NPU idle and the big cores
// free, so a serial loop here is prefill wall one for one.
//
// rk_rows_chunks(rows) is the chunk count to use: 1 (inline, on the calling thread) below
// RK_ROWS_FANOUT_MIN rows, under ROCKET_CONVERT_THREADS=1, or with a one-worker pool;
// otherwise the persistent big-core pool's width (rocket_dequant_pool, defined below with the
// dequant that first needed it), or ROCKET_CONVERT_THREADS if that is smaller. rk_rows_fanout(nc, rows,
// job) runs job(chunk, r0, r1) once per non-empty chunk and returns after all of them; chunk
// is in [0, nc), so a caller can index per-chunk state with it. No caller of these runs
// inside a pool job, so run() cannot nest.
static constexpr int64_t RK_ROWS_FANOUT_MIN = 64;
static int  rk_rows_chunks(int64_t rows);
static void rk_rows_fanout(int nc, int64_t rows,
                           const std::function<void(int, int64_t, int64_t)> & job);

// ===========================================================================
// Activation packing, fp16 scaling, and output unpacking
// ===========================================================================
// "Sandwich Domain Shift": the NPU is fp16-only, but Gemma activations routinely
// exceed fp16's ~65504 (embedding scale ~sqrt(d), residual growth, outliers) ->
// a naive F32->fp16 cast yields Inf -> NaN -> garbage tokens. We convert A to
// fp16 DIVIDED by a scale so the scaled A lands in [-1,1] (also maximizing
// mantissa use), run the matmul, then multiply the fp16 result back by the same
// scale. Exact up to fp16 rounding: C = A*B = s*((A/s)*B).
//
// ROW-WISE scaling: each output row m is an independent dot product of input
// row A[m,:] with the weights, so we use ONE scale per row (max-abs of that row)
// instead of one global max-abs over all M*K. A single outlier token therefore no
// longer crushes the fp16 mantissa of every other token in the ubatch -- which
// matters more as prefill length grows. scales[] must hold M floats; the caller
// leaves any pad rows beyond M zero (value-initialized). Weights are left as is
// (bounded; the outlier problem is activations, per the quant findings).
//
// Row converters between f32 and the two 16-bit float types, lanes where the part has them
// (FCVTN / FCVTL, base AArch64) and ggml's own scalar converters in the tails and elsewhere.
// Bit-identical to ggml's per-element functions on every value that is not a NaN: both round
// to nearest even, overflow to inf past 65519 and keep fp16 subnormals. A NaN stays a NaN,
// whose payload the two need not share.
static inline void rk_f16_to_f32_row(const ggml_fp16_t * s, float * d, int64_t n) {
    int64_t k = 0;
#ifdef ROCKET_NEON_FP16
    const __fp16 * sh = (const __fp16 *)s;
    for (; k + 8 <= n; k += 8) {
        const float16x8_t v = vld1q_f16(sh + k);
        vst1q_f32(d + k,     vcvt_f32_f16(vget_low_f16(v)));
        vst1q_f32(d + k + 4, vcvt_high_f32_f16(v));
    }
#endif
    for (; k < n; k++) d[k] = ggml_fp16_to_fp32(s[k]);
}
static inline void rk_f32_to_f16_row(const float * s, ggml_fp16_t * d, int64_t n) {
    int64_t k = 0;
#ifdef ROCKET_NEON_FP16
    __fp16 * dh = (__fp16 *)d;
    for (; k + 8 <= n; k += 8)
        vst1q_f16(dh + k, vcvt_high_f16_f32(vcvt_f16_f32(vld1q_f32(s + k)), vld1q_f32(s + k + 4)));
#endif
    for (; k < n; k++) d[k] = ggml_fp32_to_fp16(s[k]);
}
static inline void rk_bf16_to_f16_row(const ggml_bf16_t * s, ggml_fp16_t * d, int64_t n) {
    int64_t k = 0;
#ifdef ROCKET_NEON_FP16
    const uint16_t * su = (const uint16_t *)s;      // bf16 is the top half of the f32 it stands for
    __fp16 * dh = (__fp16 *)d;
    for (; k + 8 <= n; k += 8) {
        const uint16x8_t v = vld1q_u16(su + k);
        const float32x4_t lo = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(v), 16));
        const float32x4_t hi = vreinterpretq_f32_u32(vshll_high_n_u16(v, 16));
        vst1q_f16(dh + k, vcvt_high_f16_f32(vcvt_f16_f32(lo), hi));
    }
#endif
    for (; k < n; k++) d[k] = ggml_fp32_to_fp16(ggml_bf16_to_fp32(s[k]));
}
// K values of an F32, F16 or BF16 row as f32: the source itself when it already is, else
// decoded into `tmp`. The three types the integer routes quantize weights from.
static inline const float * rk_float_row(const void * src, ggml_type t, int64_t off, int64_t K, float * tmp) {
    switch (t) {
        case GGML_TYPE_F16:  rk_f16_to_f32_row((const ggml_fp16_t *)src + off, tmp, K);      return tmp;
        case GGML_TYPE_BF16: ggml_bf16_to_fp32_row((const ggml_bf16_t *)src + off, tmp, K);  return tmp;
        default:             return (const float *)src + off;
    }
}

// One row: returns the row's scale and writes its K fp16 values.
static inline float rk_pack_act_row(const float * row, ggml_fp16_t * d, int64_t K) {
    int64_t k = 0;
    float amax = 0.0f;
#ifdef ROCKET_NEON_FP16
    // Pass 1: row max-abs, 4 lanes/instr.
    float32x4_t vmax = vdupq_n_f32(0.0f);
    for (; k + 4 <= K; k += 4) vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(row + k)));
    amax = vmaxvq_f32(vmax);
#endif
    for (; k < K; k++) { const float v = fabsf(row[k]); if (v > amax) amax = v; }
    const float s   = (amax > 0.0f) ? amax : 1.0f;
    const float inv = 1.0f / s;
    k = 0;
#ifdef ROCKET_NEON_FP16
    // Pass 2: scale by 1/s and convert f32->f16, 4 lanes/instr. ggml_fp16_t is a
    // 16-bit IEEE half; __fp16 store writes the same bit pattern (RNE, matching
    // ggml_fp32_to_fp16's hardware path).
    const float32x4_t vinv = vdupq_n_f32(inv);
    __fp16 * dh = (__fp16 *)d;
    for (; k + 4 <= K; k += 4)
        vst1_f16(dh + k, vcvt_f16_f32(vmulq_f32(vld1q_f32(row + k), vinv)));
#endif
    for (; k < K; k++) d[k] = ggml_fp32_to_fp16(row[k] * inv);
    return s;
}
// The whole [M,K] activation, its rows fanned out over the big-core pool (rk_rows_fanout).
// Row m is read at row(m), so rows the caller has not gathered are packed from where they are.
template <typename Row>
static void rocket_pack_activations_rows(const Row & row, ggml_fp16_t * dst, int64_t M, int64_t K,
                                         float * scales, int chunks) {
    const bool prof = rocket_convprof_on();
    const double t0 = prof ? rocket_now_ms() : 0.0;
    rk_rows_fanout(chunks, M, [&](int, int64_t m0, int64_t m1) {
        for (int64_t m = m0; m < m1; m++)
            scales[m] = rk_pack_act_row(row(m), dst + m * K, K);
    });
    if (prof) rocket_convprof_add(rocket_now_ms() - t0, (double)M * K, false);
}
static void rocket_pack_activations(const float * src, ggml_fp16_t * dst,
                                    int64_t M, int64_t K, float * scales) {
    rocket_pack_activations_rows([&](int64_t m) { return src + m * K; }, dst, M, K, scales,
                                 rk_rows_chunks(M));
}

// rocket_pack_activations into REUSED [Mp,K] scratch, with the pad rows cleared.
//
// The packer writes rows 0..M-1 only; the driver computes all Mp rows and the first M of
// its output are bit-identical to an unpadded run ONLY if rows M..Mp-1 are zero. A fresh
// vector gave that for free, a reused one does not -- and the failure is silent and
// data-dependent, since a stale pad row still produces a full, plausible surface. Mp-M is
// at most 3 rows, so the clear is not a cost worth avoiding.
static ggml_fp16_t * rocket_pack_activations_scratch(std::vector<ggml_fp16_t> & scratch,
                                                     const float * src, int64_t M, int64_t Mp,
                                                     int64_t K, float * scales) {
    ggml_fp16_t * A16 = rk_scratch(scratch, (size_t)Mp * K);
    if (Mp > M) memset(A16 + (size_t)M * K, 0, (size_t)(Mp - M) * K * sizeof(ggml_fp16_t));
    rocket_pack_activations(src, A16, M, K, scales);
    return A16;
}

// Inverse of the per-row scale, one row: fp16 -> F32 multiplied back by the row's scale.
// Every unpack in this file is this loop -- the per-call mt path's whole tile and the MoE
// handler's scatter into permuted destination rows. The other fp16 routes have the driver write
// the scaled f32 itself (rocket_f32_dst), by the same expression.
static inline void rk_unpack_row(const ggml_fp16_t * src, float * dst, int64_t N, float s) {
    int64_t n = 0;
#ifdef ROCKET_NEON_FP16
    const float32x4_t vs = vdupq_n_f32(s);
    const __fp16 * sh = (const __fp16 *)src;
    for (; n + 4 <= N; n += 4)
        vst1q_f32(dst + n, vmulq_f32(vcvt_f32_f16(vld1_f16(sh + n)), vs));
#endif
    for (; n < N; n++) dst[n] = ggml_fp16_to_fp32(src[n]) * s;
}

// The whole [M,N] tile: src/dst each hold M*N (N contiguous). Rows fan out like the pack's.
static void rocket_unpack_output(const ggml_fp16_t * src, float * dst,
                                 int64_t M, int64_t N, const float * scales) {
    const bool prof = rocket_convprof_on();
    const double t0 = prof ? rocket_now_ms() : 0.0;
    rk_rows_fanout(rk_rows_chunks(M), M, [&](int, int64_t m0, int64_t m1) {
        for (int64_t m = m0; m < m1; m++)
            rk_unpack_row(src + m * N, dst + m * N, N, scales[m]);
    });
    if (prof) rocket_convprof_add(rocket_now_ms() - t0, (double)M * N, true);
}

// Integer convert profiler: split the int8 AND int4 paths' CPU-side cost into
// Hadamard ROTATE vs QUANT vs DEQUANT, for activations (every call) and weights
// (once, cached). The fp16 g_convprof above does NOT cover the rotated kernels,
// so the suspected-dominant per-call rotate+requant was invisible. One counter for both
// widths: they are separate opt-in routes and never run in the same process. Same
// ROCKET_MM_PROFILE knob, so graph_compute is serialized while it accumulates
// (rocket_diag_serialize); own exit line.
//
// The activation rows fan out over the big-core pool (rk_rows_fanout), so act_rotate and
// act_quant SUM the chunks' intervals: core time, equal to the caller's time only when a
// call runs serially. act_wall is the calling thread's elapsed time over the whole
// activation convert, which is the part of it on the prefill's critical path. dequant is
// also the calling thread's elapsed time. wt_rotate and wt_quant sum their chunks like the
// activation's pair. act_reused counts the calls served by the
// activation memo (rk_int8_act), which convert nothing and are not in `act` calls.
static struct { double act_rot, act_q, act_wall, wt_rot, wt_q, dq;
                long act_calls, act_reused, wt_calls, dq_calls; } g_i8prof;
static int g_i8prof_armed = 0;
static void rocket_i8prof_dump(void) {
    ROCKET_LOGI(
        "ROCKET integer convert total(ms): act_rotate=%.0f act_quant=%.0f "
        "wt_rotate=%.0f wt_quant=%.0f dequant=%.0f  (act %ld, wt %ld, dq %ld calls)  "
        "act_wall=%.0f act_reused=%ld\n",
        g_i8prof.act_rot, g_i8prof.act_q, g_i8prof.wt_rot, g_i8prof.wt_q, g_i8prof.dq,
        g_i8prof.act_calls, g_i8prof.wt_calls, g_i8prof.dq_calls,
        g_i8prof.act_wall, g_i8prof.act_reused);
}
static inline void rocket_i8prof_arm(void) {
    if (!g_i8prof_armed) { atexit(rocket_i8prof_dump); g_i8prof_armed = 1; }
}

// MoE handler profiler: the PER-MICRO-BATCH decomposition of the native-quant expert route
// (gather -> activation quant -> resident int8 GEMM -> scatter), plus whatever still falls
// through to the fp16 streaming route. This is the line that says where a MoE prefill's time
// actually goes, and it is what settles whether the route is GEMM-bound (nothing left to win
// on the host) or host-bound (the activation quant is the remaining lever).
//
// Disjoint from g_i8prof above, not overlapping it: the grouped activation quant is reached
// ONLY from this handler, so it is counted here and nowhere else. g_i8prof stays the DENSE
// W8A8 path's line.
//
// rows_used vs rows_computed prices the M-bucket padding directly (see rocket_moe_bucket_m):
// the router hands every expert a ragged row count, we round it up to a granule, and the pad
// rows are computed and thrown away. The ratio is the waste, measured rather than assumed.
//
// native_gemms vs fp16_gemms is the residency split as the COST is actually paid -- per
// (op, expert-with-rows), per micro-batch. The teardown line counts DISTINCT experts, which
// answers a different question (how much of the model went resident) and cannot be converted
// into this one without assuming every expert is hit equally often. This counter needs no
// such assumption.
//
// Same ROCKET_MM_PROFILE knob as the other two; own exit line. The one-time ingest is NOT
// here -- it is timed unconditionally on the context (moe_ingest_ms), because it is a cost
// the user pays and must be told about, not one only a developer wants.
static struct { double gather, quant, gemm, scatter, fp16;
                long   calls, gemms, fp16_gemms, rows_used, rows_computed; } g_moeprof;
static int g_moeprof_armed = 0;
static void rocket_moeprof_dump(void) {
    const double npu   = g_moeprof.gather + g_moeprof.quant + g_moeprof.gemm + g_moeprof.scatter;
    const long   total = g_moeprof.gemms + g_moeprof.fp16_gemms;
    ROCKET_LOGI(
        "ROCKET MoE native total(ms): gather=%.0f act_quant=%.0f gemm=%.0f scatter=%.0f "
        "| fp16_streamed=%.0f  (%ld ops; %ld/%ld expert GEMMs native = %.0f%%; %.1f%% padded "
        "rows; gemm=%.0f%% of the native route)\n",
        g_moeprof.gather, g_moeprof.quant, g_moeprof.gemm, g_moeprof.scatter, g_moeprof.fp16,
        g_moeprof.calls, g_moeprof.gemms, total,
        total ? 100.0 * (double)g_moeprof.gemms / (double)total : 0.0,
        g_moeprof.rows_computed ? 100.0 * (double)(g_moeprof.rows_computed - g_moeprof.rows_used)
                                        / (double)g_moeprof.rows_computed : 0.0,
        npu > 0 ? 100.0 * g_moeprof.gemm / npu : 0.0);
}
static inline void rocket_moeprof_arm(void) {
    if (!g_moeprof_armed) { atexit(rocket_moeprof_dump); g_moeprof_armed = 1; }
}

// ROCKET_MOE_COSINE=1: the per-matmul faithfulness probe for the native-quant expert route,
// on REAL weights and REAL activations.
//
// For ONE expert per MUL_MAT_ID op -- rotating, so the probe sweeps every layer, every
// projection and the whole expert set rather than camping on layer 0 -- recompute that exact
// GEMM on the CPU from the raw f32 activations and the UNDECODED GGUF weight (ggml's own
// dequantizer, fp64 accumulate: rocket_cpu_matmul_slice) and take the cosine against what the
// NPU's int8 route returned.
//
// This is the gate the synthetic test cannot be. test-rocket-moe pins the ROUTE (that the
// native path ran, and that its arithmetic is right on inputs we invented), but only a live
// forward pass carries the activation distribution -- outlier channels and all -- that decides
// whether int8 ACTIVATIONS survive without a Hadamard rotation. That was risk R3, and this is
// what retires it on real data instead of a synthetic proxy.
//
// Diagnostic only: the reference is a scalar fp64 triple loop, seconds per probe.
static int rocket_moe_cosine_on(void) {
    static const int v = rocket_knob_on("ROCKET_MOE_COSINE", false);
    return v;
}
static struct { double sum, min; long n; } g_moecos = { 0.0, 2.0, 0 };
static int g_moecos_armed = 0;
static void rocket_moecos_dump(void) {
    if (!g_moecos.n) return;
    ROCKET_LOGI("ROCKET MoE native-quant cosine vs CPU fp64 reference (real weights, real "
                "activations): mean=%.6f min=%.6f over %ld expert GEMMs\n",
                g_moecos.sum / (double)g_moecos.n, g_moecos.min, g_moecos.n);
}
// cos(a,b) in double. Both vectors are a full [M_e,N] expert output, so a single cosine over
// the flattened tile is the right summary: it weights each output element equally, which is
// what a downstream layer sees.
static double rocket_cosine_f32(const float * a, const float * b, size_t n) {
    double dot = 0, na = 0, nb = 0;
    for (size_t i = 0; i < n; i++) {
        dot += (double)a[i] * (double)b[i];
        na  += (double)a[i] * (double)a[i];
        nb  += (double)b[i] * (double)b[i];
    }
    if (na <= 0 || nb <= 0) return 1.0;   // an all-zero tile carries no angle
    return dot / (sqrt(na) * sqrt(nb));
}

// ===========================================================================
// int8 W8A8 quant/dequant. The int8 NPU path computes int8 x int8
// -> int32; the host applies scales. SYMMETRIC int8: q = round(x/s) clamped to
// [-127,127] (NOT -128, so +/- are symmetric and the scale is exact both ways),
// s = amax/127. Activations are scaled PER ROW (per token), matching the fp16
// path's row-wise scale -- this tames a row's magnitude but NOT per-CHANNEL
// activation outliers; that residual is the gibberish risk the Hadamard rotation
// addresses. Weights are scaled PER OUTPUT CHANNEL (per row of B[N,K]); weights
// are bounded so this is the easy half. Both widths run through the same lane kernels
// (rk_amax_row / rk_q_row); see rk_q_scalar for why the rail is a template parameter.
// ===========================================================================
// The rail is the ONLY thing that differs between the two widths (127 for int8, 7 for
// int4), so it is a template parameter rather than a second copy of every kernel below.
template <int QMAX>
static inline int8_t rk_q_scalar(float x, float inv) {
    long q = lrintf(x * inv);
    if (q >  QMAX) q =  QMAX;
    if (q < -QMAX) q = -QMAX;
    return (int8_t)q;   // int4 is stored one value per int8_t (the rocket_matmul_int4 contract)
}
static inline int8_t rocket_q8(float x, float inv) { return rk_q_scalar<127>(x, inv); }
static inline int8_t rocket_q4(float x, float inv) { return rk_q_scalar<7>(x, inv); }

// NEON row kernels for the symmetric-int8 quant loops on the RK3576 route. The scalar
// loops pay one lrintf@plt CALL per element, and the L1d set-conflict class measured on
// this route rides on exactly that call's per-element stack traffic (the q8 phase moved
// 9.9 -> 21.9 s across binary epochs with the loop's instructions identical); a lane
// loop with no per-element call gives that congruence nothing to form on. The lane
// forms are rk_quant_act_i8_group's (the MoE path's, further down): amax by vabs/vmax
// -- max is exact, no rounding -- and quantize by fmul then vcvtnq_s32_f32, which
// rounds to nearest ties-to-even exactly as lrintf does under the default rounding
// mode. The float pre-clamp to +/-127 makes the saturating narrows exact and matches
// the scalar's integer clamp on every value including the +/-127.5 ties (both sides
// land on 127/-127). Bit-identical to the scalar tail by construction; the RK3576
// `--chunks 4` equality cell gates it on real data.
static inline float rk_amax_row(const float * src, int64_t n) {
    float amax = 0.0f;
    int64_t k = 0;
#ifdef ROCKET_NEON_F32
    float32x4_t vm = vdupq_n_f32(0.0f);
    for (; k + 4 <= n; k += 4) vm = vmaxq_f32(vm, vabsq_f32(vld1q_f32(src + k)));
    amax = vmaxvq_f32(vm);
#endif
    for (; k < n; k++) { const float v = fabsf(src[k]); if (v > amax) amax = v; }
    return amax;
}
template <int QMAX>
static inline void rk_q_row(const float * src, int8_t * dst, int64_t n, float inv) {
    int64_t k = 0;
#ifdef ROCKET_NEON_F32
    const float32x4_t vinv = vdupq_n_f32(inv);
    const float32x4_t vhi  = vdupq_n_f32((float)QMAX), vlo = vdupq_n_f32(-(float)QMAX);
    auto qv = [&](const float * p) {
        return vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(p), vinv), vlo), vhi));
    };
    for (; k + 16 <= n; k += 16) {
        const int16x8_t s0 = vcombine_s16(vqmovn_s32(qv(src + k     )), vqmovn_s32(qv(src + k +  4)));
        const int16x8_t s1 = vcombine_s16(vqmovn_s32(qv(src + k +  8)), vqmovn_s32(qv(src + k + 12)));
        vst1q_s8(dst + k, vcombine_s8(vqmovn_s16(s0), vqmovn_s16(s1)));
    }
#endif
    for (; k < n; k++) dst[k] = rk_q_scalar<QMAX>(src[k], inv);
}
static inline void rk_q8_row(const float * src, int8_t * dst, int64_t n, float inv) {
    rk_q_row<127>(src, dst, n, inv);
}

// One row, symmetric, either width: max-abs -> scale -> quantize. Returns the row's
// dequant scale. `src` is already f32 (a caller with an f16 source decodes into scratch).
template <int QMAX>
static inline float rk_quant_row(const float * src, int8_t * dst, int64_t K) {
    const float amax = rk_amax_row(src, K);
    const float s = (amax > 0.0f) ? amax / (float)QMAX : 1.0f;
    rk_q_row<QMAX>(src, dst, K, 1.0f / s);
    return s;
}

// A[M,K] f32 -> int [M,K] + per-row scale a_scale[m] (= amax_row/QMAX).
//
// Through the lane kernels above, which the ACTIVATION path wants more than the weight path
// does: a weight is quantized once and cached, this runs on every micro-batch.
template <int QMAX>
static void rk_quant_act(const float * src, int8_t * dst,
                         int64_t M, int64_t K, float * a_scale) {
    const bool prof = rocket_convprof_on();
    const double w0 = prof ? rocket_now_ms() : 0.0;
    const int nc = rk_rows_chunks(M);
    std::vector<double> qt(prof ? (size_t)nc : 0, 0.0);
    rk_rows_fanout(nc, M, [&](int c, int64_t m0, int64_t m1) {
        const double t0 = prof ? rocket_now_ms() : 0.0;
        for (int64_t m = m0; m < m1; m++)
            a_scale[m] = rk_quant_row<QMAX>(src + m * K, dst + m * K, K);
        if (prof) qt[c] = rocket_now_ms() - t0;
    });
    if (prof) {
        rocket_i8prof_arm();
        for (double t : qt) g_i8prof.act_q += t;
        g_i8prof.act_wall += rocket_now_ms() - w0;
        g_i8prof.act_calls++;
    }
}

// B[N,K] (F32, F16 or BF16) -> int [N,K] + per-channel scale b_scale[n] (= amax_row/QMAX).
//
// A weight is quantized once and cached, so this is first-prefill latency: rows fan out over
// the big-core pool (rk_rows_fanout) like the activation's, each decoded once into its chunk's
// K floats unless it already is f32. Bit-identical to a serial row loop.
template <int QMAX>
static void rk_quant_wt(const void * src, ggml_type t, int8_t * dst,
                        int64_t N, int64_t K, float * b_scale) {
    const bool prof = rocket_convprof_on();
    const int nc = rk_rows_chunks(N);
    std::vector<float>  tmp(t == GGML_TYPE_F32 ? 0 : (size_t)nc * K);
    std::vector<double> qt(prof ? (size_t)nc : 0, 0.0);
    rk_rows_fanout(nc, N, [&](int c, int64_t n0, int64_t n1) {
        const double t0 = prof ? rocket_now_ms() : 0.0;
        for (int64_t n = n0; n < n1; n++)
            b_scale[n] = rk_quant_row<QMAX>(
                rk_float_row(src, t, n * K, K, tmp.data() + (size_t)c * K), dst + n * K, K);
        if (prof) qt[c] = rocket_now_ms() - t0;
    });
    if (prof) {
        rocket_i8prof_arm();
        for (double v : qt) g_i8prof.wt_q += v;
        g_i8prof.wt_calls++;
    }
}

static inline void rocket_quant_act_int8(const float * src, int8_t * dst,
                                         int64_t M, int64_t K, float * a_scale) {
    rk_quant_act<127>(src, dst, M, K, a_scale);
}
static inline void rocket_quant_wt_int8(const void * src, ggml_type t, int8_t * dst,
                                        int64_t N, int64_t K, float * b_scale) {
    rk_quant_wt<127>(src, t, dst, N, K, b_scale);
}

// int32 C[M,N] -> f32 dst, applying both scales: dst[m,n] = C[m,n]*a_scale[m]*b_scale[n].
//
// The lane form keeps the scalar's association -- ((float)v * as) * b_scale[n], two separate
// multiplies in that order -- so it is bit-identical, not merely close. There is no add for
// -ffp-contract to fold either side into, which is what makes that claim hold.
// Rows fan out like the activation quant's (rk_rows_fanout): each output row reads its own
// accumulator row and scale, so any split is bit-identical to the serial loop.
static void rocket_dequant_int8(const int32_t * src, float * dst,
                                int64_t M, int64_t N,
                                const float * a_scale, const float * b_scale) {
    const bool prof = rocket_convprof_on();
    const double t0 = prof ? rocket_now_ms() : 0.0;
    rk_rows_fanout(rk_rows_chunks(M), M, [&](int, int64_t m0, int64_t m1) {
        for (int64_t m = m0; m < m1; m++) {
            const float as = a_scale[m];
            const int32_t * srow = src + m * N;
            float * drow = dst + m * N;
            int64_t n = 0;
#ifdef ROCKET_NEON_F32
            const float32x4_t vas = vdupq_n_f32(as);
            for (; n + 4 <= N; n += 4)
                vst1q_f32(drow + n, vmulq_f32(vmulq_f32(vcvtq_f32_s32(vld1q_s32(srow + n)), vas),
                                              vld1q_f32(b_scale + n)));
#endif
            for (; n < N; n++) drow[n] = (float)srow[n] * as * b_scale[n];
        }
    });
    if (prof) { rocket_i8prof_arm(); g_i8prof.dq += rocket_now_ms() - t0; g_i8prof.dq_calls++; }
}

// ===========================================================================
// Hadamard rotation for W8A8. Rotating A and B by an orthonormal
// Hadamard H along K BEFORE int8 quant spreads per-channel activation outliers
// across all channels, so the per-row scale is not pinned by one fat
// channel. Since H is orthonormal, (A H)(B H)^T = A B^T exactly -> the int32
// result and the host dequant are UNCHANGED; only the quantized values differ.
// Validated standalone in test-hadamard-quant.cpp (H60 orthogonality + the
// rotation preserving A*B^T to ~1e-15, incl. Gemma's 3840/15360).
//
// Gemma's K are 2^k (512/2048/4096/8192) or 60*2^k (3840=64*60, 15360=256*60),
// so H_K is a plain FWHT or the Kronecker H_{2^k} (x) H_60. H_60 is built once via
// Paley I (59 prime, =3 mod 4). Opt-in via ROCKET_INT8_HADAMARD=1 (needs ROCKET_INT8).
// ===========================================================================
static int  rk_modpow(long a, long e, long p) { long r = 1; a %= p; while (e) { if (e&1) r = r*a%p; a = a*a%p; e >>= 1; } return (int)r; }
static int  rk_legendre(int a, int p) { a %= p; if (a < 0) a += p; if (a == 0) return 0; return rk_modpow(a, (p-1)/2, p) == 1 ? 1 : -1; }
static float g_H60[60][60];
static std::once_flag g_H60_once;
// Builds the 60x60 Paley-Hadamard block once into g_H60. Two backend instances can reach
// their first rotation at the same time, and writing the same values from two threads is
// still a data race that can hand the second a half-built table, so the build runs under
// call_once: every caller returns after the table is complete and published.
static void rk_build_H60(void) {
    std::call_once(g_H60_once, [] {
        const int q = 59;
        for (int i = 0; i < 60; i++)
            for (int j = 0; j < 60; j++) {
                if      (i == 0) g_H60[i][j] =  1;
                else if (j == 0) g_H60[i][j] = -1;
                else if (i == j) g_H60[i][j] =  1;
                else             g_H60[i][j] = (float)rk_legendre((i-1)-(j-1), q);
            }
    });
}
static bool rk_ispow2(int x) { return x > 0 && (x & (x-1)) == 0; }
// The non-pow2 path stages B2=K/60 lanes in a fixed 4096-float stack buffer (see
// rk_hadamard_rotate), so cap K/60 at 4096 (K<=245760). Gemma's max K=15360 -> B2=256,
// far under. The pow2(K) path rotates in place with no such buffer.
static bool rk_hadamard_ok(int K) {
    return rk_ispow2(K) || (K % 60 == 0 && rk_ispow2(K/60) && K/60 <= 4096);
}
static void rk_fwht(float *v, int n) {
    int len0 = 1;
#ifdef ROCKET_NEON_F32
    // The first two stages pair neighbours and neighbours-but-one, so both run inside one
    // register: each output is the same one addition or subtraction as the scalar stage's.
    if (n >= 4) {
        for (int i = 0; i < n; i += 4) {
            const float32x4_t x = vld1q_f32(v + i);                             // a b c d
            const float32x4_t e = vtrn1q_f32(x, x), o = vtrn2q_f32(x, x);       // a a c c / b b d d
            const float32x4_t y = vtrn1q_f32(vaddq_f32(e, o), vsubq_f32(e, o)); // a+b a-b c+d c-d
            const float32x4_t lo = vcombine_f32(vget_low_f32(y),  vget_low_f32(y));
            const float32x4_t hi = vcombine_f32(vget_high_f32(y), vget_high_f32(y));
            vst1q_f32(v + i, vcombine_f32(vget_low_f32(vaddq_f32(lo, hi)),
                                          vget_low_f32(vsubq_f32(lo, hi))));
        }
        len0 = 4;
    }
#endif
    for (int len = len0; len < n; len <<= 1)
        for (int i = 0; i < n; i += len << 1) {
            int j = i;
#ifdef ROCKET_NEON_F32
            // len is a power of 2; for len>=4 the whole [i,i+len) range is 4-aligned
            // contiguous, so the scalar tail below runs 0 iterations.
            if (len >= 4)
                for (; j + 4 <= i + len; j += 4) {
                    float32x4_t a = vld1q_f32(v + j), b = vld1q_f32(v + j + len);
                    vst1q_f32(v + j,       vaddq_f32(a, b));
                    vst1q_f32(v + j + len, vsubq_f32(a, b));
                }
#endif
            for (; j < i + len; j++) { float a = v[j], b = v[j+len]; v[j] = a + b; v[j+len] = a - b; }
        }
}
#ifdef ROCKET_NEON_F32
// The H_60 matvec of one 60-float block, in place. Eight outputs (then four) at a time, each
// accumulated over k = 0..56 in steps of 4 and reduced by vaddvq exactly as a one-output loop
// would, so the result is bit-identical to it; the interleave only gives the core eight
// independent FMA chains where one output at a time leaves it waiting on one.
static inline void rk_h60_block(float *blk) {
    float32x4_t b[15];
    for (int k = 0; k < 15; k++) b[k] = vld1q_f32(blk + 4 * k);
    float out[60];
    int o = 0;
    for (; o + 8 <= 60; o += 8) {
        float32x4_t a0 = vdupq_n_f32(0.0f), a1 = a0, a2 = a0, a3 = a0, a4 = a0, a5 = a0, a6 = a0, a7 = a0;
        for (int k = 0; k < 15; k++) {
            a0 = vfmaq_f32(a0, vld1q_f32(g_H60[o + 0] + 4 * k), b[k]);
            a1 = vfmaq_f32(a1, vld1q_f32(g_H60[o + 1] + 4 * k), b[k]);
            a2 = vfmaq_f32(a2, vld1q_f32(g_H60[o + 2] + 4 * k), b[k]);
            a3 = vfmaq_f32(a3, vld1q_f32(g_H60[o + 3] + 4 * k), b[k]);
            a4 = vfmaq_f32(a4, vld1q_f32(g_H60[o + 4] + 4 * k), b[k]);
            a5 = vfmaq_f32(a5, vld1q_f32(g_H60[o + 5] + 4 * k), b[k]);
            a6 = vfmaq_f32(a6, vld1q_f32(g_H60[o + 6] + 4 * k), b[k]);
            a7 = vfmaq_f32(a7, vld1q_f32(g_H60[o + 7] + 4 * k), b[k]);
        }
        out[o + 0] = vaddvq_f32(a0); out[o + 1] = vaddvq_f32(a1);
        out[o + 2] = vaddvq_f32(a2); out[o + 3] = vaddvq_f32(a3);
        out[o + 4] = vaddvq_f32(a4); out[o + 5] = vaddvq_f32(a5);
        out[o + 6] = vaddvq_f32(a6); out[o + 7] = vaddvq_f32(a7);
    }
    for (; o < 60; o += 4) {                          // 60 = 7*8 + 4
        float32x4_t a0 = vdupq_n_f32(0.0f), a1 = a0, a2 = a0, a3 = a0;
        for (int k = 0; k < 15; k++) {
            a0 = vfmaq_f32(a0, vld1q_f32(g_H60[o + 0] + 4 * k), b[k]);
            a1 = vfmaq_f32(a1, vld1q_f32(g_H60[o + 1] + 4 * k), b[k]);
            a2 = vfmaq_f32(a2, vld1q_f32(g_H60[o + 2] + 4 * k), b[k]);
            a3 = vfmaq_f32(a3, vld1q_f32(g_H60[o + 3] + 4 * k), b[k]);
        }
        out[o + 0] = vaddvq_f32(a0); out[o + 1] = vaddvq_f32(a1);
        out[o + 2] = vaddvq_f32(a2); out[o + 3] = vaddvq_f32(a3);
    }
    memcpy(blk, out, sizeof out);
}
// The FWHT across the B2 blocks, every lane at once: each butterfly adds and subtracts two
// whole 60-float blocks. Per lane it is the same additions in the same order as a gathered
// per-lane FWHT, so it is bit-identical to one, without the strided gather and scatter.
static inline void rk_fwht_blocks60(float *row, int B2) {
    for (int len = 1; len < B2; len <<= 1)
        for (int i = 0; i < B2; i += len << 1)
            for (int j = i; j < i + len; j++) {
                float *x = row + j * 60, *y = row + (j + len) * 60;
                for (int l = 0; l < 60; l += 4) {
                    const float32x4_t a = vld1q_f32(x + l), c = vld1q_f32(y + l);
                    vst1q_f32(x + l, vaddq_f32(a, c));
                    vst1q_f32(y + l, vsubq_f32(a, c));
                }
            }
}
#endif
// Rotate row[0..K) in place by H_K/sqrt(K). Caller guarantees rk_hadamard_ok(K).
// The FWHT, the H_60 blocks, the FWHT across blocks and the final scale are NEON-vectorized
// (fp32) under ROCKET_NEON_F32; the scalar fallback is bit-for-bit the original. The H_60
// entries are +/-1 floats, so each output is a plain fmla-reduction over 60 (=15*4) lanes.
// Returns 0, or <0 if K exceeds the col[] bound (rk_hadamard_ok guarantees it does
// not on the offload path; the check degrades to the caller's CPU fallback instead
// of GGML_ASSERT-aborting the host process from inside a loadable .so).
static int rk_hadamard_rotate(float *row, int K) {
    const float inv = 1.0f / sqrtf((float)K);
    if (rk_ispow2(K)) {
        rk_fwht(row, K);
    } else {
        const int B2 = K / 60;                       // power of 2, <= 256 for Gemma
        if (B2 > 4096) return -1;                     // col[] bound; rk_hadamard_ok guarantees it
#ifdef ROCKET_NEON_F32
        for (int b = 0; b < B2; b++) rk_h60_block(row + b * 60);
        rk_fwht_blocks60(row, B2);
#else
        float col[4096];                             // B2 lanes; ample for K up to 245760
        for (int b = 0; b < B2; b++) {               // H_60 within each 60-block
            float *blk = row + b*60, out[60];
            for (int o = 0; o < 60; o++) {
                const float *h = g_H60[o];
                float s = 0; for (int k = 0; k < 60; k++) s += h[k]*blk[k]; out[o] = s;
            }
            for (int o = 0; o < 60; o++) blk[o] = out[o];
        }
        for (int lane = 0; lane < 60; lane++) {       // FWHT across blocks, per lane
            for (int b = 0; b < B2; b++) col[b] = row[b*60 + lane];
            rk_fwht(col, B2);
            for (int b = 0; b < B2; b++) row[b*60 + lane] = col[b];
        }
#endif
    }
    int k = 0;
#ifdef ROCKET_NEON_F32
    const float32x4_t vinv = vdupq_n_f32(inv);
    for (; k + 4 <= K; k += 4) vst1q_f32(row + k, vmulq_f32(vld1q_f32(row + k), vinv));
#endif
    for (; k < K; k++) row[k] *= inv;
    return 0;
}
// BLOCK-DIAGONAL rotation, for a K that is neither a power of two nor 60*2^k.
//
// rk_hadamard_ok() covers exactly the two constructions above, and they do not cover a K
// like Qwen2.5-1.5B's 1536 (= 3*2^9): not a power of two, and 1536 % 60 != 0. That matters
// more than a missing shape, because 1536 is the contraction depth of EVERY projection in
// one of the two models the W8A8 accuracy numbers were measured on — so without this the
// RK3576 entry refuses that whole model and the port cannot run the arithmetic it was
// budgeted from.
//
// This is the construction those numbers were computed in: H_b applied to each aligned
// block of b = the largest power of two dividing K, which is still orthonormal (so
// (A H)(B H)^T = A B^T exactly) and smears an outlier over its block rather than over the
// whole contraction. That makes it the WEAKER of the two — it is the fallback, not a
// replacement — but it is always available and it is what the accuracy corpus used
// wherever K was not a power of two. A K whose largest power-of-two divisor is under 32
// is refused rather than rotated: at that block size the rotation stops smearing outliers
// and the route's whole premise goes with it.
static int rk_hadamard_rotate_blocks(float *row, int K) {
    const int b = K & -K;                     // largest power of two dividing K
    if (b < 32) return -1;
    const float inv = 1.0f / sqrtf((float)b);
    for (int i = 0; i < K; i += b) {
        rk_fwht(row + i, b);
        int k = 0;
#ifdef ROCKET_NEON_F32
        const float32x4_t vinv = vdupq_n_f32(inv);
        for (; k + 4 <= b; k += 4)
            vst1q_f32(row + i + k, vmulq_f32(vld1q_f32(row + i + k), vinv));
#endif
        for (; k < b; k++) row[i + k] *= inv;
    }
    return 0;
}

// Hadamard variants of the quant kernels: rotate each row in a K-float scratch, then
// quantize. Same per-row / per-channel symmetric quant.
// Return 0, or <0 if a row's K exceeds the rotation bound (caller -> CPU fallback).
//
// The activation form runs on every call, so its rows fan out over the big-core pool
// (rk_rows_fanout). Chunk c rotates in its own K floats of `rot`, the caller's grow-only
// scratch, so a steady prefill allocates nothing here. The H_60 table is built before the
// fan-out, so no worker waits on its once-flag. Each row's rotation and quantization read that
// row alone, so the codes and scales are bit-identical to the serial loop's.
template <int QMAX>
static int rk_quant_act_had(const float * src, int8_t * dst, int64_t M, int64_t K,
                            float * a_scale, std::vector<float> & rot_scratch) {
    const bool prof = rocket_convprof_on();
    const double w0 = prof ? rocket_now_ms() : 0.0;
    if (!rk_ispow2((int)K)) rk_build_H60();
    const int nc = rk_rows_chunks(M);
    float * tmp = rk_scratch(rot_scratch, (size_t)nc * K);
    std::vector<double> rot(prof ? (size_t)nc : 0, 0.0), qt(prof ? (size_t)nc : 0, 0.0);
    std::atomic<bool> failed(false);
    rk_rows_fanout(nc, M, [&](int c, int64_t m0, int64_t m1) {
        float * t = tmp + (size_t)c * K;
        double t0 = 0;
        for (int64_t m = m0; m < m1 && !failed.load(std::memory_order_relaxed); m++) {
            const float * row = src + m * K;
            if (prof) t0 = rocket_now_ms();
            for (int64_t k = 0; k < K; k++) t[k] = row[k];
            if (rk_hadamard_rotate(t, (int)K) < 0) { failed.store(true, std::memory_order_relaxed); return; }
            if (prof) { rot[c] += rocket_now_ms() - t0; t0 = rocket_now_ms(); }
            a_scale[m] = rk_quant_row<QMAX>(t, dst + m * K, K);
            if (prof) qt[c] += rocket_now_ms() - t0;
        }
    });
    if (failed.load()) return -1;
    if (prof) {
        rocket_i8prof_arm();
        for (int c = 0; c < nc; c++) { g_i8prof.act_rot += rot[c]; g_i8prof.act_q += qt[c]; }
        g_i8prof.act_wall += rocket_now_ms() - w0;
        g_i8prof.act_calls++;
    }
    return 0;
}
// `blocks` selects the block-diagonal construction for a K the two exact ones do not
// cover (rk_hadamard_rotate_blocks); the RK3576 entry is the only caller that passes it.
// `src_stride` is the source row pitch in ELEMENTS and defaults to K. It is > K for
// exactly one caller: the RK3576 K-split, whose chunk c reads columns [K0, K0+Kc) out of a
// [N][Ktot] weight, so the sub-block is strided rather than contiguous and materializing it
// would cost a second N*Kc buffer per chunk for nothing.
// Rows fan out like the unrotated weight quant's.
template <int QMAX>
static int rk_quant_wt_had(const void * src, ggml_type ty, int8_t * dst,
                           int64_t N, int64_t K, float * b_scale,
                           bool blocks = false, int64_t src_stride = 0) {
    const bool prof = rocket_convprof_on();
    if (src_stride <= 0) src_stride = K;
    if (!blocks && !rk_ispow2((int)K)) rk_build_H60();
    const int nc = rk_rows_chunks(N);
    std::vector<float>  tmp((size_t)nc * K);
    std::vector<double> rot(prof ? (size_t)nc : 0, 0.0), qt(prof ? (size_t)nc : 0, 0.0);
    std::atomic<bool> failed(false);
    rk_rows_fanout(nc, N, [&](int c, int64_t n0, int64_t n1) {
        float * t = tmp.data() + (size_t)c * K;
        double t0 = 0;
        for (int64_t n = n0; n < n1 && !failed.load(std::memory_order_relaxed); n++) {
            if (prof) t0 = rocket_now_ms();
            const float * row = rk_float_row(src, ty, n * src_stride, K, t);
            if (row != t) memcpy(t, row, (size_t)K * sizeof(float));   // rotated in place
            if ((blocks ? rk_hadamard_rotate_blocks(t, (int)K)
                        : rk_hadamard_rotate(t, (int)K)) < 0) {
                failed.store(true, std::memory_order_relaxed);
                return;
            }
            if (prof) { rot[c] += rocket_now_ms() - t0; t0 = rocket_now_ms(); }
            b_scale[n] = rk_quant_row<QMAX>(t, dst + n * K, K);
            if (prof) qt[c] += rocket_now_ms() - t0;
        }
    });
    if (failed.load()) return -1;
    if (prof) {
        rocket_i8prof_arm();
        for (int c = 0; c < nc; c++) { g_i8prof.wt_rot += rot[c]; g_i8prof.wt_q += qt[c]; }
        g_i8prof.wt_calls++;
    }
    return 0;
}

static inline int rocket_quant_act_int8_had(const float * src, int8_t * dst, int64_t M, int64_t K,
                                            float * a_scale, std::vector<float> & rot_scratch) {
    return rk_quant_act_had<127>(src, dst, M, K, a_scale, rot_scratch);
}
static inline int rocket_quant_wt_int8_had(const void * src, ggml_type t, int8_t * dst,
                                           int64_t N, int64_t K, float * b_scale,
                                           bool blocks = false, int64_t src_stride = 0) {
    return rk_quant_wt_had<127>(src, t, dst, N, K, b_scale, blocks, src_stride);
}

// ===========================================================================
// int4 W4A4 quant. SYMMETRIC int4, q = round(x/s) clamped to [-7,7] (NOT -8, so +/- are
// symmetric and the scale is exact both ways), s = amax/7. Activations PER ROW, weights
// PER OUTPUT CHANNEL. The structure is int8's and the only difference is the rail, so the
// four entries below are the same four templates instantiated at 7 -- there is no second
// copy of the loop to keep in step. The dequant (rocket_dequant_int8: int32 C * scales)
// and the Hadamard rotation (rk_hadamard_rotate) are dtype-independent and reused as-is.
// Each int4 value is stored one-per-int8_t (the rocket_matmul_int4 contract;
// the driver nibble-packs into the NPU BOs). NOTE the [-7,7] range bounds the
// int16-partial saturation in the matmul: |q*q| <= 49, so a K-tile of <=668 cannot
// overflow int16 -- the in-model caller caps Kt accordingly (see mul_mat_int4).
// ===========================================================================
// The int4 entries are the int8 kernels at the other rail -- same lane code, same profiler
// buckets, same per-row / per-channel placement. int4 and int8 are separate opt-in routes
// that never run in one process, so they share g_i8prof rather than needing a second one.
static inline void rocket_quant_act_int4(const float * src, int8_t * dst,
                                         int64_t M, int64_t K, float * a_scale) {
    rk_quant_act<7>(src, dst, M, K, a_scale);
}
static inline void rocket_quant_wt_int4(const void * src, ggml_type t, int8_t * dst,
                                        int64_t N, int64_t K, float * b_scale) {
    rk_quant_wt<7>(src, t, dst, N, K, b_scale);
}
static inline int rocket_quant_act_int4_had(const float * src, int8_t * dst, int64_t M, int64_t K,
                                            float * a_scale, std::vector<float> & rot_scratch) {
    return rk_quant_act_had<7>(src, dst, M, K, a_scale, rot_scratch);
}
static inline int rocket_quant_wt_int4_had(const void * src, ggml_type t, int8_t * dst,
                                           int64_t N, int64_t K, float * b_scale) {
    return rk_quant_wt_had<7>(src, t, dst, N, K, b_scale);
}

// GROUP-WISE int4 quant: rotate the full K row (Hadamard) then quantize each K-group
// of `group` to int4 with its OWN scale -- the W4 quality lever (a separate dequant
// scale per K-slice bounds the int4 error, the GPTQ/AWQ regime). dst is [rows*K] int4;
// scale is [rows*nG] (nG=K/group). Hadamard rotates
// the FULL row BEFORE the per-group quant (H is orthogonal, so the rotated per-group
// scales reconstruct the original dot product exactly via rocket_matmul_int4_groupwise).
// Returns 0, or <0 if K exceeds the rotation bound (caller -> fp16 fallback).
// One row of the group-wise int4 quant: load -> (optional) Hadamard-rotate into the
// caller's per-row scratch `tmp` -> per-group amax/scale -> int4. Rows are independent.
// Returns 0, or <0 if the rotation rejects K (caller -> fp16 fallback).
static inline int rk_quant_int4_grouped_row(const void * src, ggml_type ty,
        int8_t * dst, int64_t r, int64_t K, int group, int nG, bool had,
        float * scale, float * tmp) {
    const float * row = rk_float_row(src, ty, r * K, K, tmp);
    if (row != tmp) memcpy(tmp, row, (size_t)K * sizeof(float));   // rotated in place
    if (had && rk_hadamard_rotate(tmp, (int)K) < 0) return -1;
    // A group is a contiguous run of `group` floats, so it is the same max-abs -> scale ->
    // quantize as a whole row: one lane kernel, per group.
    for (int g = 0; g < nG; g++)
        scale[(size_t)r * nG + g] =
            rk_quant_row<7>(tmp + (size_t)g * group, dst + r * K + (size_t)g * group, group);
    return 0;
}

// GROUP-WISE int4 quant of `rows` weight/activation rows. The per-row Hadamard rotation
// + group-quant of a 12B model's weights is the dominant resident-build cost, and the
// activation form runs on every call; rows are independent, so they fan out over the
// big-core pool (rk_rows_fanout) like the int8 activation quant, each chunk rotating in its
// own K floats of `rot_scratch`. The result is bit-identical to the serial path
// (no cross-row state). rk_hadamard_rotate is thread-safe (in-place on its `row`, local
// stack buffers, read-only g_H60, built here before the fan-out). `src` is [rows,K] of `ty`:
// an F32 activation, or an F32 / F16 / BF16 weight.
static int rocket_quant_int4_grouped(const void * src, ggml_type ty, int8_t * dst,
                                     int64_t rows, int64_t K, int group, bool had,
                                     float * scale, std::vector<float> & rot_scratch) {
    const int nG = (int)(K / group);
    if (had && !rk_ispow2((int)K)) rk_build_H60();
    const int nc = rk_rows_chunks(rows);
    float * tmp = rk_scratch(rot_scratch, (size_t)nc * K);
    std::atomic<bool> failed(false);
    rk_rows_fanout(nc, rows, [&](int c, int64_t r0, int64_t r1) {
        for (int64_t r = r0; r < r1 && !failed.load(std::memory_order_relaxed); r++)
            if (rk_quant_int4_grouped_row(src, ty, dst, r, K, group, nG, had, scale,
                                          tmp + (size_t)c * K) < 0)
                failed.store(true, std::memory_order_relaxed);
    });
    return failed.load() ? -1 : 0;
}

// ===========================================================================
// One-shot int8 / int4 / bf16 matmul generators
// ===========================================================================
static std::string rocket_weight_key(const ggml_tensor * t);   // defined below (fp16 wcache)
static void   rocket_meminfo_read(const char * const * fields, size_t * out, int n);
static bool   rocket_parse_mb_budget(const char * name, const char * e, size_t * out_bytes);   // defined below (init)
static size_t rocket_auto_budget_reserve(void);                            // defined below (init)
static void   rk_moe_preflight_close(const std::unordered_map<std::string, int> & claims);   // defined below (MoE pre-flight)
static bool   rk_moe_preflight_dense_admits(size_t bytes);
static void   rk_moe_preflight_dense_charge(size_t bytes);
static void   rk_moe_preflight_dense_release(size_t bytes);

// ROCKET_NO_ACT_REUSE=1 converts the activation on every call (rk_int_act, rk_fp16_act, rk76_act),
// the A/B baseline for the memo. Read once.
static bool rocket_act_reuse_on(void) {
    static const int v = rocket_knob_int("ROCKET_NO_ACT_REUSE", 0);
    return v == 0;
}

// Is the activation `want` names the one the memo holds? Serves it if so. On a miss the memo is
// emptied and re-keyed to `want`, its src still null: the caller converts into mm.q / mm.s and
// sets mm.src = want.src once the conversion succeeded, so a refused fill leaves nothing behind.
static bool rk_act_memo_lookup(rk_act_memo & mm, const rk_act_memo & want) {
    if (rocket_act_reuse_on() && mm.holds(want)) {
        if (rocket_convprof_on()) {
            if (want.form == RK_ACT_FP16) g_convprof.pack_reused++;
            else { rocket_i8prof_arm(); g_i8prof.act_reused++; }
        }
        return true;
    }
    mm.src = nullptr;    mm.data = want.data; mm.epoch = want.epoch; mm.form  = want.form;
    mm.M   = want.M;     mm.K    = want.K;    mm.K0    = want.K0;    mm.Mp    = want.Mp;
    mm.group = want.group; mm.had = want.had;
    return false;
}
static rk_act_memo rk_act_key(ggml_backend_rocket_context * ctx, const ggml_tensor * src1,
                              rk_act_form form, int64_t M, int Mp, int64_t K) {
    rk_act_memo k;
    k.src = src1; k.data = src1->data; k.epoch = ctx->graph_epoch; k.form = form;
    k.M = M; k.Mp = Mp; k.K = K;
    return k;
}

// src1's fp16 activation: A[M,K] f32 -> per-row-scaled fp16 [Mp,K] in scratch_A16, pad rows
// zero, and the M row scales in `scales`, which the caller may fold a weight's pre-scale into.
// One graph_compute call's projections that read one activation and are not fused -- Q/K/V and
// gate/up with a streamed quantized weight -- convert it once. Why the rows cannot be stale is
// rk_int_act's argument below; scratch_A16 has no other writer, so the memo's key always names
// what it holds.
static ggml_fp16_t * rk_fp16_act(ggml_backend_rocket_context * ctx, const ggml_tensor * src1,
                                 int64_t M, int Mp, int64_t K, float * scales) {
    rk_act_memo & mm = ctx->a16_memo;
    const rk_act_memo want = rk_act_key(ctx, src1, RK_ACT_FP16, M, Mp, K);
    if (rk_act_memo_lookup(mm, want)) {
        memcpy(scales, mm.s.data(), (size_t)M * sizeof(float));
        return ctx->scratch_A16.data();
    }
    ggml_fp16_t * A16 = rocket_pack_activations_scratch(ctx->scratch_A16,
                            (const float *)src1->data, M, Mp, K, scales);
    memcpy(rk_scratch(mm.s, (size_t)M), scales, (size_t)M * sizeof(float));
    mm.src = src1;
    return A16;
}
// One slice of a batched src1 (ne[2] or ne[3] > 1): the same conversion, held by no key, so it
// empties the memo.
static ggml_fp16_t * rk_fp16_act_slice(ggml_backend_rocket_context * ctx, const float * A_src,
                                       int64_t M, int64_t Mp, int64_t K, float * scales) {
    ctx->a16_memo.src = nullptr;
    return rocket_pack_activations_scratch(ctx->scratch_A16, A_src, M, Mp, K, scales);
}

// An RK3588 integer route's activation, for its one-shot and its resident handler alike:
// A[M,K] f32 -> codes [Mp,K] (pad rows zero) + per-row scales [Mp], or [Mp*(K/group)] for the
// group-wise int4 form (pad entries 1: the group-wise matmul reads them), rotated when `had`.
// Returns 0 with *qA and *a_scale set, or <0 if the rotation refused K (the caller falls back).
//
// The projections that read one activation -- Q/K/V off the attention norm, gate/up off the
// FFN norm -- would each convert (and rotate) it again; the fp16 route avoids that by fusing
// them, and int8 does not fuse (rocket_fuse_on). So the codes are kept in ctx->act_memo and
// served to every later MUL_MAT of the same graph_compute call that reads the same src1
// tensor at the same data pointer, M, Mp, K and rotation. They cannot be stale there: a
// call computes one scheduler split, whose nodes (matmuls, attention, no-op views) each write
// only their own dst, and ggml-alloc does not hand src1's memory to another tensor while a
// consumer of src1 is still to run -- the invariant the fused group runner already reads
// src1 under. The call's epoch is part of the key, so the next call's input cannot match,
// even in a reused graph whose tensors keep their addresses.
static int rk_int_act(ggml_backend_rocket_context * ctx, const ggml_tensor * src1, rk_act_form form,
                      int64_t M, int Mp, int64_t K, bool had, int group,
                      const int8_t ** qA, const float ** a_scale) {
    rk_act_memo & mm = ctx->act_memo;
    rk_act_memo want = rk_act_key(ctx, src1, form, M, Mp, K);
    want.had = had; want.group = group;
    if (!rk_act_memo_lookup(mm, want)) {
        const int64_t nG = group > 0 ? K / group : 1;
        int8_t * q = rk_scratch(mm.q, (size_t)Mp * K);
        float  * s = rk_scratch(mm.s, (size_t)Mp * nG);
        if (Mp > M) memset(q + (size_t)M * K, 0, (size_t)(Mp - M) * K);
        for (int64_t i = M * nG; i < (int64_t)Mp * nG; i++) s[i] = 1.0f;
        const float * a = (const float *)src1->data;
        std::vector<float> & rot = ctx->scratch_rot;
        int rc = 0;
        if (form == RK_ACT_INT8) {
            if (had) rc = rocket_quant_act_int8_had(a, q, M, K, s, rot);
            else     rocket_quant_act_int8(a, q, M, K, s);
        } else if (group > 0) {
            rc = rocket_quant_int4_grouped(a, GGML_TYPE_F32, q, M, K, group, had, s, rot);
        } else {
            if (had) rc = rocket_quant_act_int4_had(a, q, M, K, s, rot);
            else     rocket_quant_act_int4(a, q, M, K, s);
        }
        if (rc < 0) return -1;
        mm.src = src1;
    }
    *qA = mm.q.data(); *a_scale = mm.s.data();
    return 0;
}
static int rk_int8_act(ggml_backend_rocket_context * ctx, const ggml_tensor * src1,
                       int64_t M, int Mp, int64_t K, bool had,
                       const int8_t ** qA, const float ** a_scale) {
    return rk_int_act(ctx, src1, RK_ACT_INT8, M, Mp, K, had, 0, qA, a_scale);
}

// W8A8 int8 matmul for one plain 2D static-weight GEMM, via the one-shot tiled
// int8 driver. Returns 0 (dst written) or <0 to fall through to the fp16 path.
// Requires N%32==0 (int8 weight k-group); the caller checks that + 2D-ness.
static int ggml_backend_rocket_mul_mat_int8(
        ggml_backend_rocket_context * ctx, ggml_tensor * dst,
        int M, int K, int N) {
    const ggml_tensor * src0 = dst->src[0];   // weights -> B[N,K]
    const ggml_tensor * src1 = dst->src[1];   // input   -> A[M,K]

    if (ctx->int8_failed || !rk_breaker_allow(ctx->brk_i8_once)) return -1;
    if (ctx->int8_fd < 0) {
        ctx->int8_fd = rocket_open();
        if (ctx->int8_fd < 0) { ctx->int8_failed = true; return -1; }
    }

    const int Mp = rocket_pad_m(M);   // driver needs M%4; pad rows quantize to 0

    const bool had = rocket_int8_hadamard(ctx) && rk_hadamard_ok(K);
    if (had) rk_build_H60();

    // ---- weights: reuse the resident rotated-int8 weight if cached, else build it
    // ONCE (per-channel quant, pre-rotated when hadamard) and cache. Weight prep is
    // the dominant int8 cost and weights are constant for the process lifetime, so
    // every forward pass after the first skips it. Keyed on the stable weight NAME.
    const int8_t * qB = nullptr;
    const float  * b_scale = nullptr;
    const std::string key = rocket_weight_key(src0);

    auto it = key.empty() ? ctx->int8_wcache.end() : ctx->int8_wcache.find(key);
    if (it != ctx->int8_wcache.end()
        && it->second.N == N && it->second.K == K && it->second.hadamard == had) {
        qB = it->second.qB.data();
        b_scale = it->second.b_scale.data();
    } else {
        // Build+cache ONLY if it fits the budget. If not (cache full, or the weight
        // has no stable name), DON'T re-quantize per call -- that thrashes a memory-
        // tight box (full int8 model ~10GB can't coexist with the 22GB F16 weights).
        // Return -1 so this weight runs on the fp16 path: int8-mode degrades to "int8
        // for what fits the budget, fp16 for the rest", usable and thrash-free.
        const size_t est = (size_t)N * K + (size_t)N * sizeof(float);
        if (key.empty() || !rk_int8_budget_admits(ctx, ctx->int8_resident_bytes, est))
            return -1;
        // A live iterator here means the key is present at a shape/rotation this call
        // cannot use; the insert below replaces that entry, so drop it first.
        rk_cache_evict(ctx->int8_wcache, it, ctx->int8_resident_bytes, [](rocket_int8_weight &){});
        it = ctx->int8_wcache.end();

        std::vector<int8_t> bq((size_t)N * K);
        std::vector<float>  bs((size_t)N);
        if (had) { if (rocket_quant_wt_int8_had(src0->data, src0->type, bq.data(), N, K, bs.data()) < 0) return -1; }
        else     { rocket_quant_wt_int8(src0->data, src0->type, bq.data(), N, K, bs.data()); }

        rocket_int8_weight e;
        e.qB = std::move(bq); e.b_scale = std::move(bs);
        e.N = N; e.K = K; e.hadamard = had; e.bytes = est;
        auto & slot = (ctx->int8_wcache[key] = std::move(e));
        ctx->int8_resident_bytes += est;
        qB = slot.qB.data(); b_scale = slot.b_scale.data();
        if (rocket_debug_on())
            GGML_LOG_DEBUG("[int8-cache] +%-22s N=%6d K=%6d had=%d  resident=%zuMB\n",
                    key.c_str(), N, K, (int)had, ctx->int8_resident_bytes >> 20);
    }

    // ---- activations: converted per call, or served from this graph_compute call's memo
    // when another projection already converted the same src1 (rk_int8_act). The quantizer
    // writes rows 0..M-1 and rk_int8_act clears the pad rows of the codes -- on a reused
    // buffer they otherwise carry the previous call's codes into the computed surface.
    // a_scale's pad entries need no such clear: the matmul does not read them and the
    // dequant below reads only rows 0..M-1.
    const int8_t * qA      = nullptr;
    const float  * a_scale = nullptr;
    if (rk_int8_act(ctx, src1, M, Mp, K, had, &qA, &a_scale) < 0) return -1;

    int32_t * C32 = rk_scratch(ctx->scratch_C32, (size_t)Mp * N);
    int rc = rocket_matmul_int8(ctx->int8_fd, Mp, K, N, qA, qB, C32);
    rk_breaker_note(ctx->brk_i8_once, rc, "one-shot int8");
    if (rc != 0) return -1;

    rocket_dequant_int8(C32, (float *)dst->data, M, N, a_scale, b_scale);
    return 0;
}

// ===========================================================================
// RK3576 W8A8. A DIFFERENT ROUTE, not a parameterization of the one above.
//
// The RK3588 int8 entry hands back a raw int32 accumulator and the host applies both
// scales. The RK3576's writes int8, with a per-output-COLUMN requant in the DPU epilogue,
// and the whole port hangs off supplying its scale. It was built that way because the
// int32 sibling's older writers corrupted the part's NEXT submit across processes. The
// dense writer, now that entry's default, leaves the next submit
// unaffected [HW sweep, H96 MAX M9, rocket 1.6.0, 2026-09-30]; this handler still does not
// call it.
//
// THE ROUTE, and every piece of it is load-bearing on the two models measured:
//
//   1. rotate A and B by an orthonormal Hadamard along K. MANDATORY, not a knob.
//   2. quantize A PER TENSOR and B PER OUTPUT CHANNEL. Per-axis INPUT scales are free at
//      this interface and better on every per-GEMM norm, and end to end they are 38x
//      WORSE on one model of two and 1.08x better on the other — so the per-tensor
//      activation scale is the measured choice, not the lazy one.
//   3. per-column output requant, whose scale is frozen from a calibration pass and
//      divided by a safety factor, ROCKET_RK3576_CALSAFE, 3.0 by default (see where
//      ggml_backend_rocket_mul_mat_rk3576 reads it, and rocket_rk3576_weight).
//   4. host dequantize by the scale the entry was ASKED for, not the gain its integer
//      ramp delivered. The two differ by `worst_rel_err` (0.5-0.9% median on a real
//      model's shapes); de-quantizing by the achieved gain instead is a measured WASH and
//      is deliberately not done.
//
// Composed, that route measures 1.008x / 1.020x wikitext-2 perplexity against fp32 on
// Qwen2.5-1.5B and SmolLM2-1.7B, with the frozen scale and the safety factor (SmolLM2's
// figure at 2.0, the factor's earlier default) — against
// 1.11x / 2.26x for the per-tensor output scale this replaces.
// [host arithmetic over two models, 2026-08-10; the DEVICE composition of the route is
//  gated separately — nothing here was measured on the part]
//
// M carries NO constraint on this part (M=1 computes). The RK3588 route pads M to 4s
// because librocketnpu's planners take rows in fours (a library rule; its generators compute
// any M). So there is deliberately no rocket_pad_m() here.
//
// WHERE THIS CODE AND THAT INSTRUMENT KNOWINGLY DIFFER, so a device-vs-host comparison is
// read against the right reference: rocket_q8() clamps to [-127, 127] and the simulator
// clips to [-128, 127], which can differ by one code on the single most negative element
// of a tensor; and for a K of the form 60*2^k this code takes the stronger Kronecker
// H_64 (x) H_60 where the simulator would take the block-diagonal fallback. Neither model
// behind the accuracy numbers has such a K, so that second one is unscored either way.

static bool rocket_rk3576_selected(void) {
    const struct rocket_hw_profile * hw = rocket_hw_current();
    return hw && hw->name && strcmp(hw->name, "rk3576") == 0;
}

// ---------------------------------------------------------------------------------
// RK3576 W8A8 frontend phase profiling — ROCKET_MM_PROFILE, the same knob the library's
// three accumulators use, and its own exit line beside theirs.
//
// The library's buckets stop at the entry, and on this route the terms OUTSIDE it are not
// a rounding error: the activation rotation is O(M*K log K) every call, the dequantize is
// O(M*N) every call, and the three scratch vectors are value-initialized, so each call
// memsets M*K*4 + M*K + M*N bytes before it computes anything. None of those has a bucket
// in rocket_matmul.c, and a term with no bucket is charged to whichever neighbour spans it.
//
// WHAT IT CANNOT SEE: the rest of the model. Attention, the norms, rope, the scheduler and
// every CPU-placed matmul are outside this handler, so these buckets and the library's sum
// to the OFFLOADED path's time and not to the prefill wall. Reading a share of the wall off
// them is the error the caps here have made five times running.
static int rk76_prof_on(void) {
    static const int v = getenv("ROCKET_MM_PROFILE") != NULL;
    return v;
}
static struct {
    double valloc, quant, cal, entry, dequant;
    double calscan;   // SUBSET of `cal`: the bootstrap's per-column maximum scan alone
    long calls, cal_calls;
} g_rk76_fe;
static int g_rk76_fe_armed = 0;

// The same buckets split by GEMM shape, converged calls only. A per-process total mixes
// every shape the model offloads, and a term that is O(M*K) (the rotation and quantize) or
// O(M*N) (the dequantize) has to be read against the shape it runs at: an fp16 route is
// priced against this route one GEMM shape at a time. One row per (M, Kc, N), a chunk of a
// split K being its own row.
//
// `reuse` counts the calls whose activation is the previous call's (the same src1 tensor
// and data): q, k and v read one activation and gate and up another. The activation memo
// serves such a call without converting (rk76_act) when both are in one graph_compute call, so
// `quant+rot` holds the conversions that were made; ROCKET_NO_ACT_REUSE=1 makes every one.
//
// `cvt16` is an ARM, not a term this route pays: with ROCKET_RK3576_PROF_CVT16=1 each
// converged call also narrows its activation to fp16 (rk76_cvt16), the one host pass an
// fp16 route would make in place of rk76_quant_act, after the dequantize so it cannot warm
// the activation for the quantize it is compared with. It is timed only into its own
// column, but it lengthens the arm process's wall.
struct rk76_shape_row {
    int M, K, N;
    long calls, reuse;
    double quant, entry, dequant, cvt16;
};
static rk76_shape_row g_rk76_sh[32];
static int  g_rk76_nsh = 0;
static long g_rk76_sh_over = 0;   // converged calls at a shape past the table's end
static rk76_shape_row * rk76_shape_row_for(int M, int K, int N) {
    for (int i = 0; i < g_rk76_nsh; i++)
        if (g_rk76_sh[i].M == M && g_rk76_sh[i].K == K && g_rk76_sh[i].N == N)
            return &g_rk76_sh[i];
    if (g_rk76_nsh == (int)(sizeof(g_rk76_sh) / sizeof(g_rk76_sh[0]))) {
        g_rk76_sh_over++;
        return nullptr;
    }
    rk76_shape_row * r = &g_rk76_sh[g_rk76_nsh++];
    memset(r, 0, sizeof(*r));
    r->M = M; r->K = K; r->N = N;
    return r;
}
static bool rk76_prof_cvt16(void) {
    static const int on = rocket_knob_on("ROCKET_RK3576_PROF_CVT16", false);
    return on != 0;
}

// ROCKET_LOGI and NOT GGML_LOG_*, for the reason the convert/i8/moe dumps above give: the
// tool this has to survive is llama-bench, which installs a no-op ggml log callback and
// swallows everything sent through ggml. ROCKET_LOG_STDERR=1 tees the rocket channel past
// it. A profiler silenced by the profiling harness reads as "nothing to report".
static void rk76_fe_dump(void) {
    ROCKET_LOGI("ROCKET rk3576 frontend profile total(ms): valloc=%.0f quant+rot=%.0f "
                "calibrate=%.0f entry=%.0f dequant=%.0f calscan=%.0f  over %ld calls "
                "(%ld of them calibration forwards)\n",
                g_rk76_fe.valloc, g_rk76_fe.quant, g_rk76_fe.cal, g_rk76_fe.entry,
                g_rk76_fe.dequant, g_rk76_fe.calscan, g_rk76_fe.calls, g_rk76_fe.cal_calls);
    for (int i = 0; i < g_rk76_nsh; i++) {
        const rk76_shape_row & r = g_rk76_sh[i];
        const double c = r.calls > 0 ? (double)r.calls : 1.0;
        ROCKET_LOGI("ROCKET rk3576 frontend shape M=%d K=%d N=%d, ms per converged call "
                    "over %ld (%ld reusing the previous call's activation): quant+rot=%.3f "
                    "entry=%.3f dequant=%.3f cvt16=%.3f\n",
                    r.M, r.K, r.N, r.calls, r.reuse, r.quant / c, r.entry / c,
                    r.dequant / c, r.cvt16 / c);
    }
    if (g_rk76_sh_over)
        ROCKET_LOGI("ROCKET rk3576 frontend shape table full: %ld converged calls not split "
                    "by shape\n", g_rk76_sh_over);
}
static double rk76_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}
// The handler runs on graph_compute's dispatch thread, and ROCKET_MM_PROFILE serializes
// graph_compute across backend instances (rocket_diag_serialize), so the accumulator needs
// no lock; arm the dump on first use, as the library's do.
#define RK76_FE_T0()       (fe_prof ? rk76_now_ms() : 0.0)
#define RK76_FE_ADD(f, t0) do { if (fe_prof) {                                   \
        if (!g_rk76_fe_armed) { atexit(rk76_fe_dump); g_rk76_fe_armed = 1; }     \
        g_rk76_fe.f += rk76_now_ms() - (t0); } } while (0)
// The same, also charged to the call's shape row `sh` when there is one.
#define RK76_FE_ADDS(f, t0, sh) do { if (fe_prof) {                              \
        const double d_ = rk76_now_ms() - (t0);                                  \
        if (!g_rk76_fe_armed) { atexit(rk76_fe_dump); g_rk76_fe_armed = 1; }     \
        g_rk76_fe.f += d_;                                                       \
        if (sh) (sh)->f += d_; } } while (0)

// The one host pass an fp16 route would make in place of rk76_quant_act: the activation
// narrowed to fp16, eight lanes at a time. FCVTN is base AArch64, so this needs none of
// the fp16-arithmetic extension the RK3576's A72s lack, and it is the conversion such a
// route would ship rather than the scalar fallback the RK3588 kernels take on this part.
// `stride` is the source row pitch in floats, as for rk76_quant_act.
static void rk76_cvt16(const float * src, ggml_fp16_t * dst, int64_t M, int64_t K,
                       int64_t stride) {
    for (int64_t m = 0; m < M; m++) {
        const float * r = src + m * stride;
        ggml_fp16_t * d = dst + m * K;
        int64_t k = 0;
#if defined(ROCKET_NEON_F32) && defined(__aarch64__)
        for (; k + 8 <= K; k += 8) {
            const float16x8_t v = vcvt_high_f16_f32(vcvt_f16_f32(vld1q_f32(r + k)),
                                                    vld1q_f32(r + k + 4));
            vst1q_u16((uint16_t *)(d + k), vreinterpretq_u16_f16(v));
        }
#endif
        for (; k < K; k++) d[k] = ggml_fp32_to_fp16(r[k]);
    }
}

// Which rotation this K takes. The two exact constructions where they exist, the
// block-diagonal fallback otherwise — and the fallback is what carries a K like Qwen's
// 1536. `blocks` is the same choice made once for the weight and every activation, since a
// weight rotated by one H and activations by another does not reconstruct the product.
static bool rk76_rot_blocks(int K)   { return !rk_hadamard_ok(K); }
static bool rk76_rot_ok(int K) {
    return rk_hadamard_ok(K) || (K & -K) >= 32;
}
static int rk76_rotate(float * row, int K) {
    return rk76_rot_blocks(K) ? rk_hadamard_rotate_blocks(row, K)
                              : rk_hadamard_rotate(row, K);
}

// ---------------------------------------------------------------------------------
// THE K SPLIT. Which contraction depths go to the part in one piece, and how the rest are
// cut.
//
// One thing puts a K out of reach of one device call: the library refuses K >= 6176 —
// past there its single-task planner cannot fit an output tile. Its int32 K-split entry
// (rocket_matmul_int8_rk3576_i32) wedged the part until a reboot on the older narrow writer,
// once, at M=512 K=8192 N=2048 under rocket 1.5.0. The dense writer, that entry's default,
// runs the same shape in 345.7 ms with no redo [HW sweep, H96 MAX M9, rocket 1.6.0,
// 2026-09-30]. This handler does not call it: it splits K on the host instead, off by
// default (rk76_ksplit).
//
// The K at which an int8 matmul job used to stall at a fixed output channel (320 at
// K=2240) are NOT a frontend concern. Where a job stops is a rule on the weight slice and
// the CBUF allowance the task's rows select, and the library plans every tile and row
// window clear of it (rocket_rk3576_weight_phase_groups()), so the entry computes those K
// at the clean neighbour's cost: 23-30 ms at M=512 N=1536 for K 2144-2528 against K=2304's
// 24-27, with no retirement. A frontend list of them was a copy of a planner rule, and an
// incomplete one (it lacked 2144, 2336-2400, 2464-2528, 4192, 4384 and 4576).
// [HW sweep, H96 MAX M9, rocket 1.6.0, rocket-userspace tests/rk3576_retire_probe,
// 2026-09-27]
static bool rk76_k_single_ok(int K) {
    return K > 0 && K % 32 == 0 && K < 6176 && rk76_rot_ok(K);
}

// The chunk-size preference, largest first. Every entry satisfies rk76_k_single_ok(), and
// 32 is on the list so the greedy walk always terminates EXACTLY: K%32==0 is a claim-time
// gate, so every remainder is a multiple of 32 and the last entry covers it.
//
// Greedy returns 3*2304 + 2048 for the shape this exists for — Qwen2.5-1.5B's ffn_down at
// K=8960 — and 2304 and 2048 were measured clean there, 48 submits and 0 redos; 1536 is a
// real model's own K, clean on the same run. The rest are the tail of a general K and were
// not timed as chunks. ROCKET_RK3576_KCHUNK moves the head of this list so a candidate can
// be validated without a rebuild.
static const int RK76_KCHUNK_PREF[] = { 2304, 2048, 1536, 1024, 512, 256, 128, 64, 32 };
static const size_t RK76_KCHUNK_MAX = 16;   // a runaway guard; K=8960 takes 4

// Chunk Ktot into depths the entry will take. Returns false if no chunking exists, which
// is what the claim gate asks. A K the part takes whole is one chunk, so the single-call
// path and the split path are the same code and the shipping behaviour at K < 6176 is
// unchanged.
// `out` may be NULL, which is how the claim gate asks the question without allocating —
// supports_op runs per node per graph and the answer is the same either way.
//
// THE SPLIT IS OFF BY DEFAULT AND ROCKET_RK3576_KSPLIT=1 TURNS IT ON, because on the one
// model measured it costs the OUTPUT 1.60x wikitext-2 perplexity — 15.84 against the same
// build's 9.90 with the down-projections on the CPU, and the CPU F16 arm's 9.79. The
// mechanism is fast and it is exact; what it puts on the W8A8 route is an activation the
// route's per-tensor input scale does not carry.
// [8 windows, Qwen2.5-1.5B, H96 MAX M9, 2026-08-11]
//
// The split machinery itself is NOT the cost, and that is a separate measurement rather
// than an assumption: forcing a K=1536 projection to run as 512+512+512, with ffn_down
// left on the CPU so the offloaded set is identical, scores 9.82 against the unsplit
// 9.90 — slightly BETTER, since each chunk gets its own activation scale.
//
// And more chunks is WORSE, not better: the same ffn_down cut ten ways (ROCKET_RK3576_
// KCHUNK=1024) scores 18.22 against four ways' 15.84, so each additional independently
// requantized partial in the sum costs something even though a synthetic four-chunk
// composition measured 0.997x of its single-chunk control. Neither the entry's saturation
// report nor its worst_rel_err fires here — the frozen per-column OUTPUT scale is not the
// term.
//
// With it off, an FFN down-projection is declined and goes to the CPU exactly as the port
// shipped, so =0 is also the control arm for every number the split is quoted from.
//
// ROCKET_RK3576_FORCESPLIT=1 cuts a K the part WOULD take whole, which is the arm that
// separates a defect in this code from a property of the route: split a K=1536 projection
// into 512+512+512 and its rotation is bit-identical (the block-diagonal fallback at
// K=1536 is H_512 over three aligned blocks, which is what three 512-chunks each take), so
// anything the model's output does under it is this code's doing. Use it with
// ROCKET_RK3576_KCHUNK, or the preference list simply returns the whole K again.
static bool rk76_ksplit(int Ktot, std::vector<int> * out) {
    if (out) out->clear();
    if (Ktot <= 0 || Ktot % 32 != 0) return false;

    static const int split_on = rocket_knob_on("ROCKET_RK3576_KSPLIT", false);
    static const int force    = rocket_knob_on("ROCKET_RK3576_FORCESPLIT", false);
    if (!force && rk76_k_single_ok(Ktot)) { if (out) out->push_back(Ktot); return true; }
    if (!split_on && !rk76_k_single_ok(Ktot)) return false;

    static const int pref0 = [] {
        const int v = rocket_knob_int("ROCKET_RK3576_KCHUNK", 0);
        return rk76_k_single_ok(v) ? v : 0;
    }();
    int rem = Ktot;
    for (size_t n = 0; rem > 0; n++) {
        int pick = 0;
        if (pref0 && pref0 <= rem) pick = pref0;
        for (size_t i = 0; !pick && i < sizeof(RK76_KCHUNK_PREF)/sizeof(int); i++)
            if (RK76_KCHUNK_PREF[i] <= rem) pick = RK76_KCHUNK_PREF[i];
        if (!pick || n >= RK76_KCHUNK_MAX) { if (out) out->clear(); return false; }
        if (out) out->push_back(pick);
        rem -= pick;
    }
    return true;
}

// A[M,K] f32 -> rotated int8 [M,K] + ONE per-tensor scale. The per-tensor scale is the
// measured choice (see above), and it is why this cannot call
// rocket_quant_act_int8_had(): that one writes a scale per row. `rot` is caller-owned
// [M*K] scratch — the rotation is the expensive half (~2 ms at M=512 K=2048) and is done
// once, not once per pass.
//
// `src_stride` is the source row pitch in floats and defaults to K; the K-split passes the
// full Ktot so chunk c can read columns [K0, K0+Kc) straight out of the activation. Each
// chunk gets its OWN per-tensor scale, which is strictly better than one shared over Ktot:
// a chunk whose activations are small no longer spends its codes on another chunk's range.
// `a_scale` is written M entries long. In the shipping per-TENSOR mode every entry holds
// the same value, so the dequantize below indexes it unconditionally and costs nothing.
// ROCKET_RK3576_AROW=1 gives each ROW its own scale instead, which is free at this
// interface — the entry takes A already quantized and its `scale` parameter is the
// OUTPUT's, so the row scale never crosses the ioctl and is applied in the dequantize.
// ROCKET_RK3576_AROW=2 asks for it only on the weights the K-split cut; the caller resolves
// that per weight and passes the resulting `per_row` here, so this function is unaware of it.
// It is OFF by default: per-axis input scales at this entry are a coin flip, better on
// every per-GEMM norm and 38x worse end to end on one model of two, and that measurement
// was taken on K=1536 projections rather than on `ffn_down`.
//
// Rows fan out over the big-core pool (rk_rows_fanout) in two passes, because the per-tensor
// scale is a maximum over every row: rotate and take each chunk's maximum, reduce, quantize.
// A maximum does not depend on the order it is taken in and the quantize is per element, so
// the codes and the scale are bit-identical to the serial loop's at any chunk count
// (ROCKET_CONVERT_THREADS=1 runs that loop).
static int rk76_quant_act(const float * src, int8_t * dst, int64_t M, int64_t K,
                          float * a_scale, float * rot, int64_t src_stride = 0,
                          bool per_row = false) {
    if (src_stride <= 0) src_stride = K;
    const int nc = rk_rows_chunks(M);
    std::vector<float> camax((size_t)nc, 0.0f);
    std::atomic<bool>  failed(false);
    rk_rows_fanout(nc, M, [&](int c, int64_t m0, int64_t m1) {
        for (int64_t m = m0; m < m1 && !failed.load(std::memory_order_relaxed); m++) {
            float * r = rot + m * K;
            memcpy(r, src + m * src_stride, (size_t)K * sizeof(float));
            if (rk76_rotate(r, (int)K) < 0) { failed.store(true, std::memory_order_relaxed); return; }
            const float rmax = rk_amax_row(r, K);
            if (rmax > camax[c]) camax[c] = rmax;
            if (per_row) {
                const float s = (rmax > 0.0f) ? rmax / 127.0f : 1.0f, inv = 1.0f / s;
                rk_q8_row(r, dst + m * K, K, inv);
                a_scale[m] = s;
            }
        }
    });
    if (failed.load()) return -1;
    if (per_row) return 0;
    float amax = 0.0f;
    for (float v : camax) if (v > amax) amax = v;
    const float s = (amax > 0.0f) ? amax / 127.0f : 1.0f, inv = 1.0f / s;
    rk_rows_fanout(nc, M, [&](int, int64_t m0, int64_t m1) {
        rk_q8_row(rot + m0 * K, dst + m0 * K, (m1 - m0) * K, inv);
    });
    for (int64_t m = 0; m < M; m++) a_scale[m] = s;
    return 0;
}

// Chunk [K0, K0+Kc) of src1 as the RK3576 route's codes [M,Kc] and scales [M], converted or
// served from this graph_compute call's memo: q, k and v read one activation and gate and up
// another, and each would rotate and quantize it again. The memo holds one conversion, so it
// serves an unsplit K; a split one's chunks displace each other and convert as before. Why it
// cannot be stale is rk_int_act's argument. `rot` is the caller's [M,Kc] workspace.
static int rk76_act(ggml_backend_rocket_context * ctx, const ggml_tensor * src1, int64_t M,
                    int64_t Ktot, int64_t K0, int64_t Kc, bool per_row, float * rot,
                    const int8_t ** qA, const float ** a_scale) {
    rk_act_memo & mm = ctx->act_memo;
    rk_act_memo want = rk_act_key(ctx, src1, per_row ? RK_ACT_RK3576_ROW : RK_ACT_RK3576_TENSOR,
                                  M, (int)M, Kc);
    want.K0 = K0; want.had = true;
    if (!rk_act_memo_lookup(mm, want)) {
        if (rk76_quant_act((const float *)src1->data + K0, rk_scratch(mm.q, (size_t)M * Kc), M, Kc,
                           rk_scratch(mm.s, (size_t)M), rot, Ktot, per_row) < 0) return -1;
        mm.src = src1;
    }
    *qA = mm.q.data(); *a_scale = mm.s.data();
    return 0;
}

// int8 C[M,N] -> f32 dst: dst[m,n] = C[m,n]/scale_n[n] * a_scale * b_scale[n].
// scale_n is what the entry was ASKED for; see (4) above for why not the achieved gain.
//
// `acc` adds into dst instead of writing it, which is how the K-split's chunks compose:
// the first chunk writes and the rest accumulate, so dst is never separately zeroed and
// the f32 sum of the partials is the same pass as the dequantize. The sum is in f32 and
// the partials are the part's own int8 output, so nothing here can overflow.
// `f` is caller-owned [N] scratch. It is a parameter rather than a local because the K-split
// calls this once per chunk, so a local would be one allocation per chunk per matmul.
//
// The per-element expressions below are deliberately not rewritten into lanes by hand: this
// function's reproducibility is the property every accuracy arm on this route is read
// against, and the constraint is on the expression ORDER. Rows fan out over the big-core pool
// (rk_rows_fanout), which changes no expression -- a row reads its own codes and scale -- so
// the output is bit-identical to the serial loop's, and the saturation count is a sum of
// integers.
static void rk76_dequant(const int8_t * src, float * dst, int64_t M, int64_t N,
                         const float * a_scale, const float * b_scale, const float * scale_n,
                         uint64_t * sat_elems, bool acc, bool per_row_scale, float * f) {
    // The per-TENSOR case folds `a_scale` into `f[]` and multiplies once, exactly as the
    // path shipped. Do NOT "simplify" this into the per-row form with a[m]==a: fp32 is not
    // associative, and re-associating this one product moved the split arm's perplexity
    // 15.8395 -> 15.9894 with the arithmetic otherwise untouched. That is 0.4 of a paired
    // standard error and so not a real accuracy change, but it is a gratuitous one, and it
    // costs the shipped path its bit-for-bit reproducibility across builds — which is the
    // property every arm on this route is read against.
    std::atomic<uint64_t> sat_total(0);
    const int nc = rk_rows_chunks(M);
    if (!per_row_scale) {
        // The shipped path, expression-for-expression. Do NOT fold this into the per-row
        // loop below with a[m] == a_scale[0]: fp32 is not associative and `-ffp-contract`
        // turns `d += v*f[n]` into one FMA where `d += v*f[n]*a` cannot be, so the two
        // differ in the last bits. Re-associating it moved the split arm's perplexity
        // 15.8395 -> 15.9894 and then 15.7996 across two attempts to "simplify" it. That is
        // under half a paired standard error and so not an accuracy change, but it costs
        // the shipped path its bit-for-bit reproducibility across builds, which is the
        // property every arm on this route is read against.
        for (int64_t n = 0; n < N; n++) f[n] = a_scale[0] * b_scale[n] / scale_n[n];
        rk_rows_fanout(nc, M, [&](int, int64_t m0, int64_t m1) {
            uint64_t sat = 0;
            for (int64_t m = m0; m < m1; m++) {
                const int8_t * srow = src + m * N;
                float * drow = dst + m * N;
                if (acc) {
                    for (int64_t n = 0; n < N; n++) {
                        const int v = srow[n];
                        if (v >= 127 || v <= -127) sat++;
                        drow[n] += (float)v * f[n];
                    }
                } else {
                    for (int64_t n = 0; n < N; n++) {
                        const int v = srow[n];
                        if (v >= 127 || v <= -127) sat++;
                        drow[n] = (float)v * f[n];
                    }
                }
            }
            sat_total.fetch_add(sat, std::memory_order_relaxed);
        });
        if (sat_elems) *sat_elems += sat_total.load();
        return;
    }
    for (int64_t n = 0; n < N; n++) f[n] = b_scale[n] / scale_n[n];
    rk_rows_fanout(nc, M, [&](int, int64_t m0, int64_t m1) {
        uint64_t sat = 0;
        for (int64_t m = m0; m < m1; m++) {
            const int8_t * srow = src + m * N;
            float * drow = dst + m * N;
            const float a = a_scale[m];
            if (acc) {
                for (int64_t n = 0; n < N; n++) {
                    const int v = srow[n];
                    if (v >= 127 || v <= -127) sat++;
                    drow[n] += (float)v * a * f[n];
                }
            } else {
                for (int64_t n = 0; n < N; n++) {
                    const int v = srow[n];
                    if (v >= 127 || v <= -127) sat++;
                    drow[n] = (float)v * a * f[n];
                }
            }
        }
        sat_total.fetch_add(sat, std::memory_order_relaxed);
    });
    if (sat_elems) *sat_elems += sat_total.load();
}

// One bootstrap pass: run the entry at `scale_n` and read each column's largest |C8| back
// as an estimate of that column's accumulator magnitude. Returns the entry's own status, so
// the caller's breaker can tell a device failure from a decline.
//
// This is how a caller gets the frozen colmax WITHOUT a host int32 GEMM. The accumulator
// never leaves the part, so the estimate comes from the part's own int8 output: pass one
// runs at 127/(128*sum_k|B[n][k]|), the analytic accumulator bound, which overshoots a
// real column by ~60x and therefore cannot saturate, and pass two runs at the first
// pass's readback times a margin so the codes are actually spent. A column that saturates
// in pass two keeps pass one's margined value, which over-estimates — the safe direction,
// since a frozen scale that is too TIGHT is what the tail measurement says costs a model.
//
// THE SCAN IS OVER A ROW-MAJOR SURFACE, AND THAT IS WHAT IT COSTS. `C8` is `[M][N]`, so
// taking a column's maximum with the column OUTERMOST reads `M` bytes a stride of `N`
// apart, across the whole surface: at `M`=2048 / `N`=8960 one column touches 2048 lines
// spanning 18.3 MB = 4480 pages, past any level of this part's TLB, so the loop pays a
// table walk an element. Taking `m` outermost against an `N`-wide running max reads the
// surface once, sequentially, and vectorizes. The arithmetic is identical — a column
// saturates exactly when its largest |code| reaches 127, so the flag falls out of the
// maximum.
//
// THE RUNNING MAX IS A BYTE, AND THAT IS THE OTHER HALF. `if (v > mx[n]) mx[n] = v;` is a
// conditional store and does not vectorize at all — it measures ~1.3-1.7 ns an element,
// a scalar rate. Written unconditionally it vectorizes and reaches 0.35-0.43; held in a
// `uint8_t` rather than an `int` it reaches 0.11-0.14, because a byte lane processes 16
// elements where an `int` lane processes 4. That last step is exact rather than an
// approximation: |code| over an int8 surface is 0-128 and fits a byte, the -128 rail
// included, and 128 >= 127 saturates just as it did. The win is flat in `N` — 3.67x at
// `N`=256 against 3.27x at 8960 — which is what a lane-count argument predicts and what
// an accumulator-residency one does not. [HW sweep, standalone, both -O2 and -O3]
//
// ROCKET_RK3576_CALSCAN selects the form and exists to price it: 0 column-outer, 1
// row-major with an `int` accumulator, 2 (default) row-major with a byte one.
// ROCKET_RK3576_WSA: hand the entry this weight's cached per-column sum of |qB| instead
// of letting it recompute one (default 1; 0 restores the recomputing entry, for pricing
// the pass). The two are bit-identical by construction — the frontend's integer IS what
// the library would sum — so this is a cost knob, not an accuracy one.
static int rk76_wsa(void) {
    static const int on = rocket_knob_on("ROCKET_RK3576_WSA", true);
    return on;
}

// ROCKET_RK3576_WDEV: once a weight's calibration converges, pack it into a device BO
// and hand the entry that object (rocket_matmul_int8_rk3576_perc_wbo) instead of the
// row-major qB, then DROP qB — the cube is the same N*Kc bytes, so device memory goes
// up by what host memory comes down. =0 restores the per-call pack for pricing. Created
// lazily at the first converged call rather than at cache build, because calibration
// still reads qB (the bootstrap operand and the calmap instrument) and an early create
// would double-hold every weight through calibration instead of one at a time.
static int rk76_wdev(void) {
    static const int on = rocket_knob_on("ROCKET_RK3576_WDEV", true);
    return on;
}

static int rk76_bootstrap_pass(int fd, int M, int K, int N, const int8_t * qA,
                               const int8_t * qB, const float * scale_n,
                               const int64_t * sumabs,
                               int8_t * C8, double * est, char * satcol) {
    static const int form = [] {
        const int x = rocket_knob_int("ROCKET_RK3576_CALSCAN", 2);
        return (x < 0 || x > 2) ? 2 : x;
    }();
    const int fe_prof = rk76_prof_on();
    double werr = 0.0;
    const int rc = rocket_matmul_int8_rk3576_perc_sa(fd, M, K, N, qA, qB, NULL, scale_n,
                                                     rk76_wsa() ? sumabs : NULL, C8, &werr);
    if (rc != 0) return rc;
    double fet0 = RK76_FE_T0();
    if (form == 2) {
        std::vector<unsigned char> mx((size_t)N, 0);
        unsigned char * __restrict mxp = mx.data();
        for (int m = 0; m < M; m++) {
            const int8_t * __restrict row = C8 + (size_t)m * N;
            for (int n = 0; n < N; n++) {
                int v = row[n];
                v = v < 0 ? -v : v;
                unsigned char u = (unsigned char)v;
                mxp[n] = u > mxp[n] ? u : mxp[n];
            }
        }
        for (int n = 0; n < N; n++) {
            if (satcol) satcol[n] = mxp[n] >= 127 ? 1 : 0;
            // A column reading back all-zero is one whose accumulator is under half a code
            // at THIS scale; credit it the code it would have taken, so no column is later
            // handed a zero scale and pass two still has something to refine.
            est[n] = (double)(mxp[n] < 1 ? 1 : mxp[n]) / (double)scale_n[n];
        }
    } else if (form == 1) {
        std::vector<int> mx((size_t)N, 0);
        for (int m = 0; m < M; m++) {
            const int8_t * row = C8 + (size_t)m * N;
            for (int n = 0; n < N; n++) {
                int v = row[n];
                if (v < 0) v = -v;
                if (v > mx[n]) mx[n] = v;
            }
        }
        for (int n = 0; n < N; n++) {
            if (satcol) satcol[n] = mx[n] >= 127 ? 1 : 0;
            est[n] = (double)(mx[n] < 1 ? 1 : mx[n]) / (double)scale_n[n];
        }
    } else {
        for (int n = 0; n < N; n++) {
            int mx = 0; bool sat = false;
            for (int m = 0; m < M; m++) {
                int v = C8[(size_t)m * N + n];
                if (v < 0) v = -v;
                if (v > mx) mx = v;
                if (v >= 127) sat = true;
            }
            if (mx < 1) mx = 1;
            est[n] = (double)mx / (double)scale_n[n];
            if (satcol) satcol[n] = sat ? 1 : 0;
        }
    }
    RK76_FE_ADD(calscan, fet0);
    return 0;
}

// A per-column readout of what the two bootstrap passes actually learn, off unless
// ROCKET_RK3576_CALMAP names a file. One row per column per calibration forward: the
// analytic accumulator bound pass one is scaled by, pass one's estimate, pass two's
// refined one, the saturation flag, and the two operands' second moments. That is enough
// to score any HOST-side predictor of the column maximum offline — the question being
// whether pass one, a whole W8A8 GEMM, can be replaced by one — and enough to say what the
// second calibration forward adds over the first. It is an instrument, not a path: it
// costs an O(M*Kc + N*Kc) sweep a forward and belongs nowhere near a timed arm.
static int rk76_calrows(void) {
    static const int v = rocket_knob_int("ROCKET_RK3576_CALROWS", 0);
    return v;
}

// Opened the way the FA dump's files are (rocket_fadump_write), because the documented launch
// is sudo -E: a new file only, never through a symlink, readable by its owner. A path that
// exists is refused, so a rerun needs a fresh name. Every forward flushes what it wrote, and
// the stream stays open for the life of the process.
static FILE * rk76_calmap_open(const char * p) {
    const int fd = open(p, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
    FILE * h = fd >= 0 ? fdopen(fd, "w") : NULL;
    if (!h) {
        GGML_LOG_WARN("rocket: cannot create ROCKET_RK3576_CALMAP=%s (%s) -- no calibration "
                      "map is written\n", p, strerror(errno));
        if (fd >= 0) close(fd);
        return NULL;
    }
    fprintf(h, "key,chunk,fwd,M,Kc,N,n,abound,est1,est2,sat,rmsA,rmsB\n");
    return h;
}
static FILE * rk76_calmap_file(void) {
    static FILE * const f = [] () -> FILE * {
        const char * p = getenv("ROCKET_RK3576_CALMAP");
        return (p && *p) ? rk76_calmap_open(p) : NULL;
    }();
    return f;
}

// W8A8 matmul for one plain 2D static-weight GEMM on the RK3576. Returns 0 (dst written)
// or <0 to fall through to the fp16 path. Caller checks K%32, N%32, 2D-ness and that a
// chunking exists (rk76_ksplit). A K past the library's own K >= 6176 refusal is cut into
// chunks on the HOST and the dequantized f32 partials are summed — see rocket_rk3576_chunk
// for why that is exact and what the cut costs.
static int ggml_backend_rocket_mul_mat_rk3576(
        ggml_backend_rocket_context * ctx, ggml_tensor * dst,
        int M, int K, int N) {
    const ggml_tensor * src0 = dst->src[0];   // weights -> B[N,K]
    const ggml_tensor * src1 = dst->src[1];   // input   -> A[M,K]

    if (ctx->rk76_failed || !rk_breaker_allow(ctx->brk_rk76)) return -1;
    if (ctx->rk76_fd < 0) {
        ctx->rk76_fd = rocket_open();
        if (ctx->rk76_fd < 0) { ctx->rk76_failed = true; return -1; }
    }
    if (ctx->rk76_ncal < 0) {
        // Clamped like calsafe/bootmargin below, and for a harder reason than tidiness: a
        // ncal <= 0 makes `w.cal_done < ncal` false on the FIRST call, so the calibration
        // block never runs, scale_n stays the all-zero vector resize() gave it, and the
        // dequant's `b_scale[n] / scale_n[n]` divides by zero -- every offloaded matmul then
        // writes inf/NaN into the model. There is no "skip calibration" mode to express here.
        ctx->rk76_ncal = rocket_knob_int("ROCKET_RK3576_NCAL", 2);
        if (ctx->rk76_ncal < 1) ctx->rk76_ncal = 2;
        // 3.0, not 2.0: the frozen colmax here is BOOTSTRAPPED, and a bootstrap's 0.3%
        // per-column error costs SmolLM2-1.7B 0.018 of ratio at safety 2.0 against 0.0021
        // at 3.0 — an 88% reduction — while the exactly-frozen arm moves only 0.0017
        // between the two, so 3.0 is inside that model's floor. Qwen2.5-1.5B's exact arm
        // is 1.008x at both. [host arithmetic; Qwen's BOOTSTRAPPED arm at 3.0 is
        // [expected] from its 0.000055 gap at 2.0, not measured]
        // 2 keeps the per-row scale only where the K-split cut the weight; see the use site.
        ctx->rk76_arow = rocket_knob_int("ROCKET_RK3576_AROW", 0);
        if (ctx->rk76_arow < 0 || ctx->rk76_arow > 2) ctx->rk76_arow = 1;
        ctx->rk76_calsafe    = rocket_knob_float("ROCKET_RK3576_CALSAFE", 3.0f);
        ctx->rk76_bootmargin = rocket_knob_float("ROCKET_RK3576_BOOTMARGIN", 1.5f);
        if (ctx->rk76_calsafe <= 0.0f)    ctx->rk76_calsafe = 3.0f;
        if (ctx->rk76_bootmargin < 1.0f)  ctx->rk76_bootmargin = 1.5f;
    }
    // The rotation is the route, so a K no construction can express is a decline, not a
    // fallback to an unrotated run — that route is chaotic, not merely less accurate.
    // With the split that condition is per CHUNK, and rk76_ksplit enforces it.
    std::vector<int> kc;
    if (!rk76_ksplit(K, &kc)) return -1;
    rk_build_H60();

    // ---- weights: quantize+rotate ONCE per stable name, and hold the calibration state
    // beside them. Keyed on the weight NAME, as every other cache here is: src0->data is
    // reused by the scheduler across distinct weights.
    const std::string key = rocket_weight_key(src0);
    auto it = key.empty() ? ctx->rk76_wcache.end() : ctx->rk76_wcache.find(key);
    if (it != ctx->rk76_wcache.end() && (it->second.N != N || it->second.K != K)) {
        // Same name, different shape: the record's calibration belongs to the old shape.
        const int fd = ctx->rk76_fd;
        rk_cache_evict(ctx->rk76_wcache, it, ctx->rk76_resident_bytes,
                       [fd](rocket_rk3576_weight & e) {
                           for (auto & q : e.ch)
                               if (q.wbo) { rocket_rk3576_wbo_free(fd, q.wbo); q.wbo = nullptr; }
                       });
        it = ctx->rk76_wcache.end();
    }
    if (it == ctx->rk76_wcache.end()) {
        // The int8 weight is N*Ktot however it is cut; only the per-column vectors are
        // paid per chunk.
        const size_t est = (size_t)N * K
                         + kc.size() * (size_t)N * (3 * sizeof(float) + sizeof(double)
                                                    + sizeof(int64_t));
        if (key.empty() || !rk_int8_budget_admits(ctx, ctx->rk76_resident_bytes, est))
            return -1;   // don't re-quantize per call; this weight runs on the fp16 path
        rocket_rk3576_weight e;
        e.ch.resize(kc.size());
        {
            int k0 = 0;
            for (size_t c = 0; c < kc.size(); c++) {
                rocket_rk3576_chunk & q = e.ch[c];
                q.K0 = k0; q.Kc = kc[c];
                q.qB.resize((size_t)N * q.Kc);
                q.b_scale.resize((size_t)N);
                // Chunk c is columns [K0, K0+Kc) of a [N][Ktot] weight, so the source row
                // pitch is Ktot and the base is offset by K0 ELEMENTS of the source type.
                const void * base = (const char *)src0->data
                                  + (size_t)q.K0 * ggml_type_size(src0->type);
                if (rocket_quant_wt_int8_had(base, src0->type, q.qB.data(), N, q.Kc,
                                             q.b_scale.data(), rk76_rot_blocks(q.Kc), K) < 0) return -1;
                q.cbound.resize((size_t)N);
                q.sumabs.resize((size_t)N);
                q.colmax.assign((size_t)N, 0.0);
                q.scale_n.resize((size_t)N);
                for (int n = 0; n < N; n++) {
                    // |acc| <= 128 * sum_k |B[n][k]| for int8 A, and this is the same term
                    // the library's own C-ramp planner uses to cap the per-column
                    // multiplier. Held as a SCALE so the bootstrap can hand it straight
                    // over. It is a per-CHUNK bound, and tighter than the whole-K one by
                    // exactly the contraction it no longer covers.
                    // Accumulated as the INTEGER the library's ramp planner wants, then
                    // widened for cbound. |qB| is 0-128 and Kc <= 8960, so the sum is
                    // under 2^21 and the double conversion is exact — cbound is the same
                    // float either way.
                    int64_t s = 0;
                    const int8_t * row = q.qB.data() + (size_t)n * q.Kc;
                    for (int k = 0; k < q.Kc; k++) s += row[k] < 0 ? -(int64_t)row[k] : (int64_t)row[k];
                    q.sumabs[n] = s;
                    q.cbound[n] = (float)(127.0 / (128.0 * (double)s + 1.0));
                }
                k0 += q.Kc;
            }
        }
        e.cal_done = 0; e.N = N; e.K = K; e.bytes = est;
        e.sat_elems = 0; e.tot_elems = 0; e.sat_warned = false;
        it = ctx->rk76_wcache.emplace(key, std::move(e)).first;
        ctx->rk76_resident_bytes += est;
        if (rocket_debug_on()) {
            std::string cuts;
            for (size_t c = 0; c < kc.size(); c++) {   // appended, not prepended: glibc_compat.c
                if (c) cuts += '+';
                cuts += std::to_string(kc[c]);
            }
            GGML_LOG_DEBUG("[rk3576-cache] +%-22s N=%6d K=%6d (%zu chunk(s): %s)  "
                           "resident=%zuMB\n", key.c_str(), N, K, kc.size(), cuts.c_str(),
                           ctx->rk76_resident_bytes >> 20);
        }
    }
    rocket_rk3576_weight & w = it->second;

    // ROCKET_RK3576_AROW=2 scopes the per-row activation scale to the weights the K-split
    // actually cut. At =1 the dial is GLOBAL: it reaches every offloaded GEMM, and the split
    // only decides which GEMMs are offloaded at all. On Qwen2.5-1.5B 169 of the 197 offloaded
    // sites are taken whole [readout, 2026-08-13], and on those a per-row scale is a measured
    // net LOSS — +0.571% perplexity over 29 windows with the split off, against +0.026% for
    // the split the dial exists to protect. With the split ON it is mandatory (per-tensor
    // gives 15.84 against 9.93), so the sign is regime-dependent and =2 is the dial that
    // follows the regime.
    //
    // The decision is a property of the WEIGHT, not of a chunk — every chunk in one call
    // belongs to one weight — so this needs no second activation quantization: the loop
    // below already quantizes each chunk's slab separately with its own scale, and the
    // calibration forwards take the same flag, so the frozen scales match the mode.
    const bool arow = (ctx->rk76_arow == 2) ? (w.ch.size() > 1) : (ctx->rk76_arow != 0);

    // ---- scratch, sized for the WIDEST chunk and reused by all of them, and held on the
    // CONTEXT across calls (see rk_scratch). One sizing a call however K is cut, and after
    // the first call at a given shape the `valloc` bucket below is the resize's no-op rather
    // than an mmap + fault + memset of M*Kmax + M*N bytes. The codes and scales live in the
    // activation memo (rk76_act), whose buffers are grow-only in the same way.
    //
    // There is no pad-row question on this part: M carries no constraint here, and
    // rk76_quant_act writes all M rows of `rot`, the codes and the scales on both the
    // per-tensor and the per-row branch.
    const int fe_prof = rk76_prof_on();
    int kmax = 0;
    for (size_t c = 0; c < w.ch.size(); c++) if (w.ch[c].Kc > kmax) kmax = w.ch[c].Kc;
    double fet0 = RK76_FE_T0();
    float  * rot     = rk_scratch(ctx->scratch_rot, (size_t)M * kmax);
    int8_t * C8      = rk_scratch(ctx->scratch_C8, (size_t)M * N);
    float  * dqf     = rk_scratch(ctx->scratch_dqf, (size_t)N);  // rk76_dequant's [N] scratch
    RK76_FE_ADD(valloc, fet0);
    if (fe_prof) g_rk76_fe.calls++;

    const bool calibrating = w.cal_done < ctx->rk76_ncal;
    if (calibrating && fe_prof) g_rk76_fe.cal_calls++;
    std::vector<double> est1, est2;
    std::vector<char>   sat;
    std::vector<float>  sc2;
    if (calibrating) {
        est1.resize((size_t)N); est2.resize((size_t)N);
        sat.assign((size_t)N, 0);   // char, not bool: &v[0] must be writable
        sc2.resize((size_t)N);
    }

    // Whether this call's activation is the previous call's, for the shape rows' `reuse`.
    // Profiling only, and ROCKET_MM_PROFILE serializes graph_compute across backend instances
    // (rocket_diag_serialize), so the last call's identity needs no lock.
    bool same_act = false;
    if (fe_prof) {
        static const void * last_t = nullptr;
        static const void * last_d = nullptr;
        static int          last_M = -1;
        same_act = (src1 == last_t && src1->data == last_d && M == last_M);
        last_t = src1; last_d = src1->data; last_M = M;
    }

    // ---- one whole W8A8 GEMM per chunk, summed on the host. For an unsplit K this loop
    // runs once and is the path that shipped.
    for (size_t c = 0; c < w.ch.size(); c++) {
        rocket_rk3576_chunk & q = w.ch[c];
        rk76_shape_row * sh = (fe_prof && !calibrating) ? rk76_shape_row_for(M, q.Kc, N)
                                                        : nullptr;

        // activations: chunk c's columns, rotated and quantized, or this call's memo
        fet0 = RK76_FE_T0();
        const int8_t * qA      = nullptr;
        const float  * a_scale = nullptr;
        if (rk76_act(ctx, src1, M, K, q.K0, q.Kc, arow, rot, &qA, &a_scale) < 0) return -1;
        RK76_FE_ADDS(quant, fet0, sh);

        if (calibrating) {
            // ---- calibration forward: two device passes to estimate this window's
            // per-column accumulator maxima, then accumulate the running max. The SECOND
            // pass's surface is the one handed back — it is a correct output at a scale
            // ~BOOTMARGIN loose, which costs resolution and nothing else. Each chunk
            // bootstraps its OWN columns: its accumulator is over its own contraction, so
            // a colmax frozen from another chunk's would be the wrong quantity.
            fet0 = RK76_FE_T0();
            // ROCKET_RK3576_CALROWS caps pass ONE's row count. It is an instrument, not a
            // shipped policy: pass one's estimate is a maximum over `M` accumulator rows,
            // so cutting the rows cuts the device work and undershoots the maximum, and
            // the arm is whether the undershoot composes with the readback quantum past
            // BOOTMARGIN. Pass two always runs at full `M` -- it is the accurate one and
            // its surface is what the call returns.
            int M1 = M;
            if (rk76_calrows() > 0 && rk76_calrows() < M) M1 = rk76_calrows();
            // Both passes are device calls, so they answer to the route's breaker as the
            // converged call below does: a board whose NPU fails every job is bypassed during
            // calibration too, rather than paying a failed attempt per op until it converges.
            int brc = rk76_bootstrap_pass(ctx->rk76_fd, M1, q.Kc, N, qA, q.qB.data(),
                                          q.cbound.data(), q.sumabs.data(),
                                          C8, est1.data(), NULL);
            if (brc == 0) {
                for (int n = 0; n < N; n++)
                    sc2[n] = (float)(127.0 / (est1[n] * (double)ctx->rk76_bootmargin));
                brc = rk76_bootstrap_pass(ctx->rk76_fd, M, q.Kc, N, qA, q.qB.data(),
                                          sc2.data(), q.sumabs.data(),
                                          C8, est2.data(), sat.data());
            }
            rk_breaker_note(ctx->brk_rk76, brc, "RK3576 W8A8");
            if (brc != 0) return -1;
            for (int n = 0; n < N; n++) {
                const double v = sat[n] ? est1[n] * (double)ctx->rk76_bootmargin : est2[n];
                if (v > q.colmax[n]) q.colmax[n] = v;
            }
            RK76_FE_ADD(cal, fet0);
            if (FILE * cf = rk76_calmap_file()) {
                double sa = 0.0;
                const size_t na = (size_t)M * (size_t)q.Kc;
                for (size_t i = 0; i < na; i++) { const double v = qA[i]; sa += v * v; }
                const double rmsA = sqrt(sa / (double)na);
                for (int n = 0; n < N; n++) {
                    double sb = 0.0;
                    const int8_t * row = q.qB.data() + (size_t)n * q.Kc;
                    for (int k = 0; k < q.Kc; k++) { const double v = row[k]; sb += v * v; }
                    fprintf(cf, "%s,%zu,%d,%d,%d,%d,%d,%.7g,%.7g,%.7g,%d,%.6g,%.6g\n",
                            key.c_str(), c, w.cal_done, M, q.Kc, N, n,
                            127.0 / (double)q.cbound[n], est1[n], est2[n], (int)sat[n],
                            rmsA, sqrt(sb / (double)q.Kc));
                }
                fflush(cf);
            }
            fet0 = RK76_FE_T0();
            rk76_dequant(C8, (float *)dst->data, M, N, a_scale,
                         q.b_scale.data(), sc2.data(), NULL, c != 0, arow, dqf);
            RK76_FE_ADD(dequant, fet0);
            continue;
        }

        // The device weight cache: create at the first converged call, then drop qB.
        // On failure, latch off for the whole context — a board that refused one cube
        // should not be asked to hold more — and stay on the per-call path, which is
        // still there because qB was not dropped.
        if (rk76_wdev() && !ctx->rk76_wdev_off && !q.wbo) {
            if (rocket_rk3576_wbo_create(ctx->rk76_fd, q.Kc, N, q.qB.data(),
                                         &q.wbo) == 0) {
                // rk76_resident_bytes deliberately does not move: the cube is the same
                // N*Kc bytes of the same DRAM, so the entry's charge is unchanged.
                q.qB.clear();
                q.qB.shrink_to_fit();
            } else {
                ctx->rk76_wdev_off = true;
                ROCKET_LOGW("[rk3576] device weight cache create failed at N=%d Kc=%d "
                            "(device memory, most likely) -- staying on the per-call "
                            "weight pack from here on\n", N, q.Kc);
            }
        }

        double werr = 0.0;
        fet0 = RK76_FE_T0();
        int mmrc = q.wbo
            ? rocket_matmul_int8_rk3576_perc_wbo(ctx->rk76_fd, M, q.Kc, N, qA,
                                                 q.wbo, NULL, q.scale_n.data(),
                                                 q.sumabs.data(), C8, &werr)
            : rocket_matmul_int8_rk3576_perc_sa(ctx->rk76_fd, M, q.Kc, N, qA,
                                                q.qB.data(), NULL, q.scale_n.data(),
                                                rk76_wsa() ? q.sumabs.data() : NULL,
                                                C8, &werr);
        rk_breaker_note(ctx->brk_rk76, mmrc, "RK3576 W8A8");
        if (mmrc != 0)
            return -1;
        RK76_FE_ADDS(entry, fet0, sh);
        fet0 = RK76_FE_T0();
        rk76_dequant(C8, (float *)dst->data, M, N, a_scale,
                     q.b_scale.data(), q.scale_n.data(), &w.sat_elems, c != 0, arow, dqf);
        RK76_FE_ADDS(dequant, fet0, sh);
        w.tot_elems += (uint64_t)M * N;
        if (sh) {
            sh->calls++;
            if (same_act) sh->reuse++;
            if (rk76_prof_cvt16()) {
                ggml_fp16_t * h = rk_scratch(ctx->rk76_prof_h16, (size_t)M * q.Kc);
                const double t = rk76_now_ms();
                rk76_cvt16((const float *)src1->data + q.K0, h, M, q.Kc, K);
                sh->cvt16 += rk76_now_ms() - t;
            }
        }
    }

    if (calibrating) {
        w.cal_done++;
        if (w.cal_done == ctx->rk76_ncal) {
            for (size_t c = 0; c < w.ch.size(); c++) {
                rocket_rk3576_chunk & q = w.ch[c];
                for (int n = 0; n < N; n++) {
                    const double cm = q.colmax[n] > 0.0 ? q.colmax[n] : 1.0;
                    q.scale_n[n] = (float)(127.0 / (cm * (double)ctx->rk76_calsafe));
                }
            }
            if (rocket_debug_on())
                GGML_LOG_DEBUG("[rk3576-cal] %-22s frozen over %d forward(s), "
                               "safety %.2f\n", key.c_str(), w.cal_done,
                               (double)ctx->rk76_calsafe);
        }
        return 0;
    }
    // The policy for a call whose accumulator exceeds the frozen scale: COUNT it and say
    // so once. Re-freezing here would make the model's output depend on how many tokens
    // preceded it, and widening only the offending columns re-runs the call. The
    // measurement behind the threshold: at safety 2.0 the saturating fraction of the
    // surface is 0.000-0.004% on both models, against 0.180% at safety 1.0 — so a rate
    // this side of a tenth of a percent means the calibration set did not cover the
    // activations it is being asked about, and the lever is a larger safety factor.
    if (!w.sat_warned && w.tot_elems >= (uint64_t)1 << 20
        && w.sat_elems * 1000 > w.tot_elems) {
        w.sat_warned = true;
        ROCKET_LOGI("[rocket] %s: %.3f%% of the RK3576 W8A8 output saturates against a "
                    "scale frozen over %d forward(s); raise ROCKET_RK3576_CALSAFE "
                    "(now %.2f) or ROCKET_RK3576_NCAL (now %d)\n",
                    key.c_str(), 100.0 * (double)w.sat_elems / (double)w.tot_elems,
                    ctx->rk76_ncal, (double)ctx->rk76_calsafe, ctx->rk76_ncal);
    }
    return 0;
}

// W4A4 int4 matmul for one plain 2D static-weight GEMM, via the native int4 driver.
// The int4 sibling of mul_mat_int8: per-channel-quantized (cached, rotated when
// hadamard) int4 weight + per-row int4 activations -> int4xint4->int16 NPU matmul
// (host-accumulated to int32) -> dequant. Returns 0 (dst written) or <0 to fall
// through to the fp16 path. Caller checks N%64 (int4 weight k-group) + K%32 + 2D-ness.
//
// SATURATION: the NPU int4 output is read back as int16 per K-tile; [-7,7] inputs make
// |partial| grow at <=49/elem, so an uncapped K-tile (the plan can pick K, single-pass)
// overflows int16 for large K. The driver entry rocket_matmul_int4_ex caps Kt to its
// kt_cap argument (rounded to %32); the call below passes 480 (49*480 < 32767), making the
// int16 partial saturation-safe for any K. This does NOT use ROCKET_MM_KT (that env knob
// can only lower Kt further, never raise it past this baked-in cap).
static int ggml_backend_rocket_mul_mat_int4(
        ggml_backend_rocket_context * ctx, ggml_tensor * dst,
        int M, int K, int N) {
    const ggml_tensor * src0 = dst->src[0];   // weights -> B[N,K]
    const ggml_tensor * src1 = dst->src[1];   // input   -> A[M,K]

    if (ctx->int4_failed || !rk_breaker_allow(ctx->brk_i4_once)) return -1;
    if (ctx->int4_fd < 0) {
        ctx->int4_fd = rocket_open();
        if (ctx->int4_fd < 0) { ctx->int4_failed = true; return -1; }
    }

    const int Mp = rocket_pad_m(M);   // driver needs M%4; pad rows quantize to 0

    const bool had = rocket_int4_hadamard(ctx) && rk_hadamard_ok(K);
    if (had) rk_build_H60();

    // ROCKET_INT4_GROUP=g: per-K-group dequant scales (the W4 quality lever). g must
    // divide K, be %32, and keep the int16 partial unsaturated (49*g < 32767). An
    // invalid g silently degrades to per-channel (group 0). nG scale slots per row.
    // Default 128 = group-wise (best W4 quality + the group forces a saturation-safe
    // Kt). ROCKET_INT4_GROUP=0 selects per-channel; an invalid g (doesn't divide K,
    // not %32, or would saturate int16) silently degrades to per-channel.
    int group = rocket_int4_group(ctx);
    if (group > 0 && (group % 32 || K % group || 49 * group >= 32767)) group = 0;
    const int nG = group > 0 ? (int)(K / group) : 1;

    // ---- weights: reuse the resident rotated-int4 weight if cached, else build it
    // ONCE (per-channel OR per-group quant, pre-rotated when hadamard) and cache.
    // Keyed on the stable weight NAME (the wcache-aliasing reasoning applies here too).
    const int8_t * qB = nullptr;
    const float  * b_scale = nullptr;
    const std::string key = rocket_weight_key(src0);

    auto it = key.empty() ? ctx->int4_wcache.end() : ctx->int4_wcache.find(key);
    if (it != ctx->int4_wcache.end()
        && it->second.N == N && it->second.K == K && it->second.group == group
        && it->second.hadamard == had) {
        qB = it->second.qB.data();
        b_scale = it->second.b_scale.data();
    } else {
        // Build+cache only within budget; else this weight runs on the fp16 path
        // (don't re-quantize per call -- thrashes a memory-tight box). int4 mode then
        // degrades to "int4 for what fits, fp16 for the rest", usable and thrash-free.
        const size_t est = (size_t)N * K + (size_t)N * nG * sizeof(float);
        if (key.empty() || (ctx->int4_cache_budget != 0
                            && ctx->int4_resident_bytes + est > ctx->int4_cache_budget))
            return -1;
        // A live iterator here means the key is present at a shape/group/rotation this call
        // cannot use; the insert below replaces that entry, so drop it first.
        rk_cache_evict(ctx->int4_wcache, it, ctx->int4_resident_bytes, [](rocket_int4_weight &){});
        it = ctx->int4_wcache.end();

        std::vector<int8_t> bq((size_t)N * K);
        std::vector<float>  bs((size_t)N * nG);
        if (group > 0) { if (rocket_quant_int4_grouped(src0->data, src0->type, bq.data(), N, K, group, had, bs.data(), ctx->scratch_rot) < 0) return -1; }
        else if (had)  { if (rocket_quant_wt_int4_had(src0->data, src0->type, bq.data(), N, K, bs.data()) < 0) return -1; }
        else           { rocket_quant_wt_int4(src0->data, src0->type, bq.data(), N, K, bs.data()); }

        rocket_int4_weight e;
        e.qB = std::move(bq); e.b_scale = std::move(bs);
        e.N = N; e.K = K; e.group = group; e.hadamard = had; e.bytes = est;
        auto & slot = (ctx->int4_wcache[key] = std::move(e));
        ctx->int4_resident_bytes += est;
        qB = slot.qB.data(); b_scale = slot.b_scale.data();
        if (rocket_debug_on())
            GGML_LOG_DEBUG("[int4-cache] +%-22s N=%6d K=%6d had=%d grp=%d  resident=%zuMB\n",
                    key.c_str(), N, K, (int)had, group, ctx->int4_resident_bytes >> 20);
    }

    // ---- activations: int4 [Mp,K], converted per call or served from this graph_compute
    // call's memo (rk_int_act). The pad rows' codes are 0 and their scales 1.
    const int8_t * qA      = nullptr;
    const float  * a_scale = nullptr;
    if (rk_int_act(ctx, src1, RK_ACT_INT4, M, Mp, K, had, group, &qA, &a_scale) < 0) return -1;
    if (group > 0) {
        // group-wise: per-(row,group) scales, fp32-accumulating matmul applies them.
        float * Cf = rk_scratch(ctx->scratch_Cf, (size_t)Mp * N);
        int rc = rocket_matmul_int4_groupwise(ctx->int4_fd, Mp, K, N, qA, qB,
                                              a_scale, b_scale, Cf, group);
        rk_breaker_note(ctx->brk_i4_once, rc, "one-shot int4");
        if (rc != 0) return -1;
        memcpy((float *)dst->data, Cf, (size_t)M * N * sizeof(float));  // first M rows
        return 0;
    }

    int32_t * C32 = rk_scratch(ctx->scratch_C32, (size_t)Mp * N);
    // kt_cap=480: [-7,7] int4 -> |K-tile partial| <= 49*480 < 32767, so the int16
    // output cannot saturate regardless of K (safe without ROCKET_MM_KT).
    int rc = rocket_matmul_int4_ex(ctx->int4_fd, Mp, K, N, qA, qB, C32, 480);
    rk_breaker_note(ctx->brk_i4_once, rc, "one-shot int4");
    if (rc != 0) return -1;

    rocket_dequant_int8(C32, (float *)dst->data, M, N, a_scale, b_scale);
    return 0;
}

// Convert a BF16 / F16 / F32 [N,K] weight to fp32, rows fanned across the persistent
// dequant pool. Defined with rocket_weight_to_fp16 (the fp16 sibling), below.
static void rk_weight_to_fp32(const void * B_src, ggml_type t,
                              int64_t N, int64_t K, float * Bf);

// bf16 x bf16 -> fp32 path. The PAYOFF of the bf16 datatype: because
// bf16 carries fp32's exponent range (HW-proven: matmul_bf16_rocket passes at
// |values|>fp16's 65504), activations need NO per-row amax-scan/scale -- the hack
// rocket_pack_activations does only because fp16's 5-bit exponent overflows on
// Gemma activations. So this path hands the F32 activations straight to the bf16
// matmul (truncated to bf16 inside, UNSCALED) and writes the fp32 result directly
// to dst -- no scale, no unscale. Weights (F16) are converted to fp32 per call into
// a reused scratch (the bf16 matmul truncates them to bf16). The matmul runs on the
// streaming context (persistent worker fds + per-shape resident scratch BOs, multicore
// N-split), so a bf16 prefill is a multicore/resident path, not a single-fd one.
// Returns 0 (dst written) or <0 to fall through to fp16.
static int ggml_backend_rocket_mul_mat_bf16(
        ggml_backend_rocket_context * ctx, ggml_tensor * dst,
        int M, int K, int N) {
    const ggml_tensor * src0 = dst->src[0];   // weights -> B[N,K] (BF16 / F16 / F32)
    const ggml_tensor * src1 = dst->src[1];   // input   -> A[M,K] (F32)

    if (ctx->bf16_failed || !rk_breaker_allow(ctx->brk_bf16)) return -1;
    const int  Mp    = rocket_pad_m(M);         // driver needs M%4; pad rows = 0
    if (rocket_matmul_plan_bf16(Mp, K, N, nullptr, nullptr, nullptr) < 0)
        return -1;                              // unsupported shape (K%32/N%16) -> fp16 path
    // Prefer the streaming context (persistent fds + resident scratch + multicore); created
    // once on the first bf16 op. Fall back to the single-fd path if create fails.
    if (!ctx->bf16_stream && !ctx->bf16_stream_failed) {
        ctx->bf16_stream = rocket_bf16_stream_create(ctx->n_threads);
        if (!ctx->bf16_stream) ctx->bf16_stream_failed = true;
    }
    if (!ctx->bf16_stream && ctx->bf16_fd < 0) {
        ctx->bf16_fd = rocket_open();
        if (ctx->bf16_fd < 0) { ctx->bf16_failed = true; return -1; }
    }

    // ---- weights -> fp32; the bf16 matmul truncates fp32->bf16 on the scatter. The source
    // may be native BF16 (the model's own weights -> exact bf16->fp32), F16 (a fp16 GGUF,
    // re-truncated to bf16), or F32 -- and an F32 source needs no conversion at all, so it
    // is handed over in place rather than copied into a scratch of the same values.
    const float * Bf = nullptr;
    if (src0->type == GGML_TYPE_F32) {
        Bf = (const float *)src0->data;
    } else {
        // Held fp32 form if this weight is cached (ROCKET_BF16_CACHE_MB); otherwise the
        // conversion runs per call into the reused scratch. Either way it is TIMED into the
        // streaming-dequant bucket -- without that, the route's dominant host term appears
        // nowhere in a ROCKET_MM_PROFILE run and is charged to whichever neighbour spans it.
        const std::string key = ctx->bf16_cache_budget ? rocket_weight_key(src0) : std::string();
        auto it = key.empty() ? ctx->bf16_wcache.end() : ctx->bf16_wcache.find(key);
        if (it != ctx->bf16_wcache.end() && it->second.N == N && it->second.K == K) {
            Bf = it->second.Bf.data();
        } else {
            const bool wprof = rocket_convprof_on();
            const double wt0 = wprof ? rocket_now_ms() : 0.0;
            const size_t est = (size_t)N * K * sizeof(float);
            const bool cacheable = !key.empty()
                && ctx->bf16_resident_bytes + est <= ctx->bf16_cache_budget;
            float * dstf;
            if (cacheable) {
                rk_cache_evict(ctx->bf16_wcache, it, ctx->bf16_resident_bytes,
                               [](rocket_bf16_weight &){});
                rocket_bf16_weight e;
                e.Bf.resize((size_t)N * K); e.N = N; e.K = K; e.bytes = est;
                auto & slot = (ctx->bf16_wcache[key] = std::move(e));
                ctx->bf16_resident_bytes += est;
                dstf = slot.Bf.data();
                if (rocket_debug_on())
                    GGML_LOG_DEBUG("[bf16-cache] +%-22s N=%6d K=%6d  resident=%zuMB\n",
                                   key.c_str(), N, K, ctx->bf16_resident_bytes >> 20);
            } else {
                dstf = rk_scratch(ctx->bf16_bscratch, (size_t)N * K);
            }
            rk_weight_to_fp32(src0->data, src0->type, N, K, dstf);
            if (wprof) rocket_convprof_add_dequant(rocket_now_ms() - wt0, (double)N * K);
            Bf = dstf;
        }
    }

    // activations: F32 straight through, NO scaling. Pad rows M..Mp-1 with zeros -- on a
    // reused buffer that clear is per call, since the packer only fills 0..M-1.
    const float * Af;
    if (Mp == M) {
        Af = (const float *)src1->data;
    } else {
        float * Apad = rk_scratch(ctx->bf16_apad, (size_t)Mp * K);
        memcpy(Apad, src1->data, (size_t)M * K * sizeof(float));
        memset(Apad + (size_t)M * K, 0, (size_t)(Mp - M) * K * sizeof(float));
        Af = Apad;
    }

    // output fp32: write straight to dst when unpadded (dst is [M,N] contiguous F32,
    // guaranteed by the supports_op contiguity check); else via a padded buffer.
    float * Cf = (Mp == M) ? (float *)dst->data
                           : rk_scratch(ctx->bf16_cpad, (size_t)Mp * N);

    int rc = ctx->bf16_stream
        ? rocket_matmul_bf16_stream(ctx->bf16_stream, Mp, K, N, Af, Bf, Cf)
        : rocket_matmul_bf16(ctx->bf16_fd, Mp, K, N, Af, Bf, Cf);
    rk_breaker_note(ctx->brk_bf16, rc, "bf16");
    if (rc != 0) return -1;

    if (Mp != M) memcpy(dst->data, Cf, (size_t)M * N * sizeof(float));
    return 0;
}

// ===========================================================================
// Resident int8 / int4 matmul paths (weight held in NPU tile BOs)
// ===========================================================================
// One fp16 GEMM, C[Mp,N] = A[Mp,K] * B[N,K]^T, for the dense streaming route and the MoE fp16
// route. Prefer the streaming context (persistent fds + per-shape resident scratch BOs, B
// re-packed per call). It also shares the A-pack across workers. On a miss (disabled, a driver
// error, an open breaker) drop to the per-call mt path, which opens its own fds. Returns the
// last attempt's status, <0 with nothing attempted when both breakers are open; *tried_mt says
// whether the per-call path ran, which is what the caller's error line reports on.
static int rk_fp16_gemm(ggml_backend_rocket_context * ctx, int Mp, int K, int N,
                        const ggml_fp16_t * A16, const ggml_fp16_t * Bp, ggml_fp16_t * C16,
                        bool * tried_mt) {
    static const int no_stream = rocket_knob_int("ROCKET_NO_STREAM", 0);
    int rc = -1;
    *tried_mt = false;
    if (!no_stream && !ctx->stream_failed && rk_breaker_allow(ctx->brk_stream)) {
        if (!ctx->stream) {
            ctx->stream = rocket_stream_create(ctx->n_threads);
            if (!ctx->stream) ctx->stream_failed = true;
        }
        if (ctx->stream) {
            rc = rocket_matmul_fp16_stream(ctx->stream, Mp, K, N,
                    reinterpret_cast<const _Float16 *>(A16),
                    reinterpret_cast<const _Float16 *>(Bp),
                    reinterpret_cast<_Float16 *>(C16));
            rk_breaker_note(ctx->brk_stream, rc, "fp16 stream");
        }
    }
    if (rc != 0 && rk_breaker_allow(ctx->brk_mt)) {
        *tried_mt = true;
        rc = rocket_matmul_fp16_mt(Mp, K, N,
                reinterpret_cast<const _Float16 *>(A16),
                reinterpret_cast<const _Float16 *>(Bp),
                reinterpret_cast<_Float16 *>(C16),
                ctx->n_threads);
        rk_breaker_note(ctx->brk_mt, rc, "fp16 per-call");
    }
    return rc;
}

// rk_fp16_gemm with C as fp32 in dst [M,N], row m scaled by scales[m]. The streaming context
// writes dst itself; the per-call mt path goes through fp16 scratch.
static int rk_fp16_gemm_f32(ggml_backend_rocket_context * ctx, int Mp, int K, int N,
                            const ggml_fp16_t * A16, const ggml_fp16_t * Bp, float * dst,
                            int64_t M, const float * scales, bool * tried_mt) {
    static const int no_stream = rocket_knob_int("ROCKET_NO_STREAM", 0);
    *tried_mt = false;
    if (!no_stream && !ctx->stream_failed && rk_breaker_allow(ctx->brk_stream)) {
        if (!ctx->stream) {
            ctx->stream = rocket_stream_create(ctx->n_threads);
            if (!ctx->stream) ctx->stream_failed = true;
        }
        if (ctx->stream) {
            const _Float16 * Bs[1] = { reinterpret_cast<const _Float16 *>(Bp) };
            const rocket_f32_dst out = { dst, N, (size_t)N };
            const int rc = rocket_matmul_fp16_stream_f32(ctx->stream, Mp, K, Bs, &N, 1,
                    reinterpret_cast<const _Float16 *>(A16), &out, 1, (int)M, scales);
            rk_breaker_note(ctx->brk_stream, rc, "fp16 stream");
            if (rc == 0) return 0;
        }
    }
    if (!rk_breaker_allow(ctx->brk_mt)) return -1;
    *tried_mt = true;
    ggml_fp16_t * C16 = rk_scratch(ctx->scratch_C16, (size_t)Mp * N);
    const int rc = rocket_matmul_fp16_mt(Mp, K, N,
            reinterpret_cast<const _Float16 *>(A16),
            reinterpret_cast<const _Float16 *>(Bp),
            reinterpret_cast<_Float16 *>(C16), ctx->n_threads);
    rk_breaker_note(ctx->brk_mt, rc, "fp16 mt");
    if (rc == 0) rocket_unpack_output(C16, dst, M, N, scales);
    return rc;
}

// RESIDENT int8 path. Defined later (the madvise reclaim, reused here to drop
// the F16 source once the int8 tiles are resident).
static bool   rocket_prepack_madvise_on(void);
static size_t rocket_madvise_dontneed(const void * ptr, size_t len);

// W8A8 int8 matmul with the weight held RESIDENT in NPU int8 tile BOs,
// the int8 sibling of ggml_backend_rocket_mul_mat_prepacked. The weight is
// quantized+rotated to host int8 ONCE, scattered into the resident rocket_i8_ctx
// BOs, and the host copy dropped; every later pass reuses the resident tiles and
// only quantizes A. Returns 0 (dst written) or <0 to fall through to the fp16
// path (over budget / IOVA full / uncacheable -- all SAFE: the F16 source of a
// weight that did NOT go resident is never madvise-dropped).
static int ggml_backend_rocket_mul_mat_int8_resident(
        ggml_backend_rocket_context * ctx, ggml_tensor * dst,
        int M, int K, int N) {
    const ggml_tensor * src0 = dst->src[0];   // weights -> B[N,K]
    const ggml_tensor * src1 = dst->src[1];   // input   -> A[M,K]

    if (ctx->i8_dev_failed || !rk_breaker_allow(ctx->brk_i8)) return -1;
    if (!ctx->i8_dev) {
        ctx->i8_dev = rocket_i8_ctx_create(ctx->n_threads);
        if (!ctx->i8_dev) { ctx->i8_dev_failed = true; return -1; }
    }

    const int  Mp  = rocket_pad_m(M);
    const bool had = rocket_int8_hadamard(ctx) && rk_hadamard_ok(K);
    if (had) rk_build_H60();

    const std::string key = rocket_weight_key(src0);
    if (key.empty()) return -1;               // no stable identity -> fp16 path

    // ---- weights: reuse the resident rotated-int8 weight if cached, else build
    // it ONCE (quant + rotate -> host int8 -> scatter into resident NPU tiles ->
    // drop host copy). Keyed on NAME + hadamard. The resident int8 tile layout is
    // M-INDEPENDENT (canonical-tileM), so a weight packed at the warmup M is reused at
    // any prefill M with NO re-pack — killing the short-prompt re-pack stall.
    rocket_i8_weights * w = nullptr;
    const float * b_scale = nullptr;
    auto it = ctx->i8_rwcache.find(key);
    if (it != ctx->i8_rwcache.end()) {
        if (it->second.N == N && it->second.K == K
            && it->second.hadamard == had) {
            w = it->second.w; b_scale = it->second.b_scale.data();   // reuse across M
        } else {                              // genuine shape/hadamard change: re-pack
            rocket_i8_ctx * dev = ctx->i8_dev;
            rk_moe_preflight_dense_release(it->second.bytes);
            rk_cache_evict(ctx->i8_rwcache, it, ctx->i8_resident_bytes,
                           [dev](rocket_i8_resident & e) { rocket_i8_weights_free(dev, e.w); });
        }
    }
    if (!w && ctx->i8_resident_full) return -1;
    if (!w) {
        // Pre-check the budget against an ESTIMATE of the resident tile footprint
        // (~N*K int8 tiles + per-N scales). The real resident BO bytes are queried
        // from the packed weight after the fact (rocket_i8_weights_bytes) and used
        // for the running total, so the cap tracks the true NPU-BO footprint.
        const size_t est = (size_t)N * K + (size_t)N * sizeof(float);
        if (!rk_int8_budget_admits(ctx, ctx->i8_resident_bytes, est)
            || !rk_moe_preflight_dense_admits(est))
            return -1;                        // over budget -> fp16 streams this weight

        // quantize (+rotate) the weight to host int8 ONCE; the resident pack
        // scatters it into NPU tiles, after which the host vectors are dropped.
        std::vector<int8_t> bq((size_t)N * K);
        std::vector<float>  bs((size_t)N);
        if (had) { if (rocket_quant_wt_int8_had(src0->data, src0->type, bq.data(), N, K, bs.data()) < 0) return -1; }
        else     { rocket_quant_wt_int8(src0->data, src0->type, bq.data(), N, K, bs.data()); }

        rocket_i8_weights * rw = rocket_i8_weights_pack(ctx->i8_dev, Mp, K, N, bq.data());
        if (!rw) {                            // IOVA/alloc exhausted: latch + stream the rest
            ctx->i8_resident_full = true;
            if (rocket_debug_on())
                GGML_LOG_DEBUG("[int8-resident] IOVA window full at resident=%zuMB -> fp16 remainder\n",
                        ctx->i8_resident_bytes >> 20);
            return -1;
        }

        const size_t resident_bytes = rocket_i8_weights_bytes(rw);
        rocket_i8_resident e;
        e.w = rw; e.b_scale = std::move(bs);
        e.Mp = Mp; e.N = N; e.K = K; e.hadamard = had; e.bytes = resident_bytes;
        // rw holds resident NPU BOs (rocket_i8_resident stores it as a raw pointer with
        // no destructor); free it if the cache insert throws before the map owns it.
        rocketraii::scope_guard rw_guard([&] { rocket_i8_weights_free(ctx->i8_dev, rw); });
        auto & slot = (ctx->i8_rwcache[key] = std::move(e));
        rw_guard.dismiss();
        ctx->i8_resident_bytes += resident_bytes;
        rk_moe_preflight_dense_charge(resident_bytes);
        w = slot.w; b_scale = slot.b_scale.data();
        if (rocket_debug_on())
            GGML_LOG_DEBUG("[int8-resident] +%-22s N=%6d K=%6d had=%d  resident=%zuMB\n",
                    key.c_str(), N, K, (int)had, ctx->i8_resident_bytes >> 20);

        // madvise reclaim (PREFILL-ONLY): the int8 tiles are now resident, so
        // reclaim the row-major F16 source. Done ONLY on the build path (a weight
        // that went resident), so a weight that fell back to fp16 keeps its source.
        if (rocket_prepack_madvise_on()) {
            const size_t dropped = rocket_madvise_dontneed(src0->data, ggml_nbytes(src0));
            ctx->madvised_bytes += dropped;
            if (rocket_debug_on())
                GGML_LOG_DEBUG("[madvise] -%-24s %4zuMB dropped (reclaimed %zuMB, resident %zuMB)\n",
                        key.c_str(), dropped >> 20, ctx->madvised_bytes >> 20,
                        ctx->i8_resident_bytes >> 20);
        }
    }

    // ---- activations: per call (rotated when hadamard), int8 [Mp,K], or this graph_compute
    // call's memo when a projection sharing src1 already converted it (rk_int8_act). The pad
    // rows' codes are zero; a_scale's are not read -- see the one-shot int8 path for why.
    const int8_t * qA      = nullptr;
    const float  * a_scale = nullptr;
    if (rk_int8_act(ctx, src1, M, Mp, K, had, &qA, &a_scale) < 0) return -1;

    int32_t * C32 = rk_scratch(ctx->scratch_C32, (size_t)Mp * N);
    int rc = rocket_matmul_int8_prepacked(ctx->i8_dev, Mp, K, N, qA, C32, w);
    rk_breaker_note(ctx->brk_i8, rc, "resident int8");
    if (rc != 0) return -1;

    rocket_dequant_int8(C32, (float *)dst->data, M, N, a_scale, b_scale);
    return 0;
}

// W4A4 int4 matmul with the weight held RESIDENT in NPU int4 nibble BOs, the int4
// sibling of ggml_backend_rocket_mul_mat_int8_resident. The weight is group-wise
// quantized (+Hadamard-rotated) to host int4 ONCE, scattered into the resident
// rocket_i4_ctx BOs (~1/4 the fp16 footprint), and the host copy dropped; every later
// pass reuses the resident nibble tiles and only quantizes A. Group-wise ONLY (the
// K-tile is forced to `group`, which is both the W4 quality lever and the int16-
// saturation-safe tile size). Returns 0 (dst written) or <0 to fall through to the
// one-shot int4 path (per-channel / over budget / IOVA full / uncacheable -- all SAFE).
static int ggml_backend_rocket_mul_mat_int4_resident(
        ggml_backend_rocket_context * ctx, ggml_tensor * dst,
        int M, int K, int N) {
    const ggml_tensor * src0 = dst->src[0];   // weights -> B[N,K]
    const ggml_tensor * src1 = dst->src[1];   // input   -> A[M,K]

    if (ctx->i4_dev_failed || !rk_breaker_allow(ctx->brk_i4)) return -1;
    if (!ctx->i4_dev) {
        ctx->i4_dev = rocket_i4_ctx_create(ctx->n_threads);
        if (!ctx->i4_dev) { ctx->i4_dev_failed = true; return -1; }
    }

    const int  Mp  = rocket_pad_m(M);

    const bool had = rocket_int4_hadamard(ctx) && rk_hadamard_ok(K);
    if (had) rk_build_H60();

    // Group-wise only: the resident path forces Kt=group (one tile == one quant group,
    // saturation-safe). group==0 / invalid -> one-shot int4 path (its kt_cap handles
    // per-channel). 49*group<32767 keeps the int16 partial unsaturated.
    const int group = rocket_int4_group(ctx);
    if (group <= 0 || group % 32 || K % group || 49 * group >= 32767) return -1;
    const int nG = (int)(K / group);

    const std::string key = rocket_weight_key(src0);
    if (key.empty()) return -1;               // no stable identity -> one-shot path

    // ---- weights: reuse the resident rotated-int4 weight if cached, else build it
    // ONCE (group-wise quant + rotate -> host int4 -> scatter into resident nibble
    // BOs -> drop host copy). Keyed on NAME + group + hadamard. The resident int4 tile
    // layout is M-INDEPENDENT (canonical-tileM), so a weight packed at the warmup M is
    // reused at any prefill M with NO re-pack — this kills the short-prompt re-pack stall
    // (warmup M=512 then a small-M prefill no longer re-builds the whole int4 model).
    rocket_i4_weights * w = nullptr;
    const float * b_scale = nullptr;
    auto it = ctx->i4_rwcache.find(key);
    if (it != ctx->i4_rwcache.end()) {
        if (it->second.N == N && it->second.K == K
            && it->second.group == group && it->second.hadamard == had) {
            w = it->second.w; b_scale = it->second.b_scale.data();   // reuse across M
        } else {                              // genuine shape/group/hadamard change: re-pack
            rocket_i4_ctx * dev = ctx->i4_dev;
            rk_cache_evict(ctx->i4_rwcache, it, ctx->i4_resident_bytes,
                           [dev](rocket_i4_resident & e) { rocket_i4_weights_free(dev, e.w); });
        }
    }
    if (!w && ctx->i4_resident_full) return -1;
    if (!w) {
        // Budget pre-check (nibble-packed ~ N*K/2 + per-group scales). The true
        // resident BO bytes come from rocket_i4_weights_bytes after packing.
        const size_t est = (size_t)N * K / 2 + (size_t)N * nG * sizeof(float);
        if (ctx->int4_cache_budget != 0 && ctx->i4_resident_bytes + est > ctx->int4_cache_budget)
            return -1;                        // over budget -> one-shot int4 for this weight

        std::vector<int8_t> bq((size_t)N * K);
        std::vector<float>  bs((size_t)N * nG);
        if (rocket_quant_int4_grouped(src0->data, src0->type, bq.data(), N, K, group, had,
                                      bs.data(), ctx->scratch_rot) < 0) return -1;

        rocket_i4_weights * rw = rocket_i4_weights_pack_gw(ctx->i4_dev, Mp, K, N, bq.data(), group);
        if (!rw) {                            // IOVA/alloc exhausted: latch + one-shot the rest
            ctx->i4_resident_full = true;
            if (rocket_debug_on())
                GGML_LOG_DEBUG("[int4-resident] IOVA window full at resident=%zuMB -> one-shot remainder\n",
                        ctx->i4_resident_bytes >> 20);
            return -1;
        }

        const size_t resident_bytes = rocket_i4_weights_bytes(rw);
        rocket_i4_resident e;
        e.w = rw; e.b_scale = std::move(bs);
        e.Mp = Mp; e.N = N; e.K = K; e.group = group; e.hadamard = had; e.bytes = resident_bytes;
        // rw holds resident NPU nibble BOs (stored as a raw pointer, no destructor);
        // free it if the cache insert throws before the map takes ownership.
        rocketraii::scope_guard rw_guard([&] { rocket_i4_weights_free(ctx->i4_dev, rw); });
        auto & slot = (ctx->i4_rwcache[key] = std::move(e));
        rw_guard.dismiss();
        ctx->i4_resident_bytes += resident_bytes;
        w = slot.w; b_scale = slot.b_scale.data();
        if (rocket_debug_on())
            GGML_LOG_DEBUG("[int4-resident] +%-22s N=%6d K=%6d had=%d grp=%d  resident=%zuMB\n",
                    key.c_str(), N, K, (int)had, group, ctx->i4_resident_bytes >> 20);

        // madvise reclaim (PREFILL-ONLY, opt-in): the int4 tiles are resident, so the
        // row-major F16 source can be dropped -- but that breaks CPU decode (which reads
        // F16), so it stays behind ROCKET_PREPACK_MADVISE like the int8 path.
        if (rocket_prepack_madvise_on()) {
            const size_t dropped = rocket_madvise_dontneed(src0->data, ggml_nbytes(src0));
            ctx->madvised_bytes += dropped;
        }
    }

    // ---- activations: group-wise int4 [Mp,K], rotated when hadamard, converted per call or
    // served from this graph_compute call's memo (rk_int_act). a_scale is [Mp*nG]; the matmul
    // applies a_scale*b_scale per group in fp32. The pad rows' codes are 0 and scales 1.
    const int8_t * qA      = nullptr;
    const float  * a_scale = nullptr;
    if (rk_int_act(ctx, src1, RK_ACT_INT4, M, Mp, K, had, group, &qA, &a_scale) < 0) return -1;

    // At an aligned M the library's row-major fp32 [Mp,N] output has dst's shape, so it is
    // written into dst directly; a padded M goes through scratch and copies its first M rows.
    // A failed call can leave dst partly written, and every route the caller falls back to
    // (the one-shot int4, the fp16 route, the CPU) rewrites all of it.
    float * Cf = (Mp == M) ? (float *)dst->data : rk_scratch(ctx->scratch_Cf, (size_t)Mp * N);
    int rc = rocket_matmul_int4_prepacked_gw(ctx->i4_dev, Mp, K, N, qA,
                                             a_scale, b_scale, Cf, w);
    rk_breaker_note(ctx->brk_i4, rc, "resident int4");
    if (rc != 0) return -1;
    if (Cf != (float *)dst->data)
        memcpy((float *)dst->data, Cf, (size_t)M * N * sizeof(float));  // first M rows
    return 0;
}

// ===========================================================================
// Diagnostics, the dequant thread pool, and weight->fp16 dequantization
// ===========================================================================
// ROCKET_VERIFY=1: recompute row 0 of an offloaded matmul on the CPU in fp32 and
// compare to what the NPU produced (already in dst). Logs the shape, weight
// type, max abs/rel error, and how many outputs are non-finite. Diagnostic only.
// The heavy per-op recompute/trace diagnostics below compile out unless built with
// -DGGML_ROCKET_DIAGNOSTICS=ON (defines ROCKET_DIAGNOSTICS); the production .so omits them.
#ifdef ROCKET_DIAGNOSTICS
static bool rocket_verify_on(void) {
    static const int v = rocket_knob_int("ROCKET_VERIFY", 0);
    return v > 0;
}
#endif // ROCKET_DIAGNOSTICS
// Dequantize weight element k of a [N,K] row to f32, honouring the weight tensor's
// type. The CPU reference/fallback paths share this so a BF16 weight is never
// reinterpreted as F16 or F32 -- a 2-byte bf16 element read as a 4-byte f32 both
// over-reads the buffer and decodes the wrong bits.
static inline float rocket_weight_elem_f32(const void * Brow, int64_t k, ggml_type t) {
    switch (t) {
        case GGML_TYPE_F16:  return ggml_fp16_to_fp32(((const ggml_fp16_t *)Brow)[k]);
        case GGML_TYPE_BF16: return ggml_bf16_to_fp32(((const ggml_bf16_t *)Brow)[k]);
        default:             return ((const float *)Brow)[k];
    }
}

// Worker count for the quantized-weight dequant fan-out below. ROCKET_DEQUANT_THREADS
// overrides it (set 1 to force the serial decode -- the A/B baseline; set N to pin the
// count). Unset/0 => auto: the BIG-core count. NOT hardware_concurrency: on RK3588 the A55
// little cores are a ~7x-slower straggler on this fp16 dequant, so an 8-thread equal-chunk
// fan-out that lands 4 workers on the A55s runs ~3.4x slower than a 4-thread big-core-only
// one (the A76 workers finish and idle-wait at the join) [HW measured]. The pool
// workers are pinned to the big cluster (rocket_dequant_pool::worker). Fallback to hw if no
// big cluster is detected. Cached once in a thread-safe static (per-micro-batch hot path).
static int rocket_dequant_threads(void) {
    static const int v = [] {
        const char * e = getenv("ROCKET_DEQUANT_THREADS");
        const int req = e ? atoi(e) : 0;
        if (req > 0) return req;
        const int nb = rocket_num_big_cores();   // A76 count, or 0 if no big cluster
        if (nb >= 1) return nb;
        const unsigned hw = std::thread::hardware_concurrency();
        const int n = (int)(hw ? hw : 1);
        return n > 8 ? 8 : n;
    }();
    return v;
}

// Persistent CPU worker pool for the streaming dequant fan-out. rocket_weight_to_fp16
// runs per quantized matmul per micro-batch; spawning fresh std::threads each call cost
// ~35-55% of the dequant wall time on the A76 [HW measured] versus reusing pooled
// workers. One process-wide pool (sized to rocket_dequant_threads()), shared across
// backend instances -- preferable to N pools oversubscribing the big cores. Each call
// hands the pool one closure run as size() independent chunk-jobs (worker i computes
// chunk i) and blocks until all finish, so the closure's captured buffers are safe to
// reuse on return (no async work outlives run()). run() is serialized, so concurrent
// callers (an in-process multi-instance pool) take turns -- each turn already uses every
// worker, so this is correct core usage, not contention. Intentionally never destroyed
// (workers reclaimed at process exit) to avoid static-destruction-order hazards; the DL module
// is linked -z nodelete, so a host's dlclose does not unmap the text the workers run in.
class rocket_dequant_pool {
public:
    explicit rocket_dequant_pool(int nthreads) : n_(nthreads < 1 ? 1 : nthreads) {
        for (int i = 0; i < n_; i++) workers_.emplace_back([this, i] { worker(i); });
    }
    int size() const { return n_; }
    void run(const std::function<void(int)> & job) {
        std::lock_guard<std::mutex> run_lk(run_mutex_);   // one parallel_for at a time
        {
            std::unique_lock<std::mutex> lk(m_);
            job_ = &job; done_ = 0; gen_++;
        }
        cv_.notify_all();
        std::unique_lock<std::mutex> lk(m_);
        cv_done_.wait(lk, [&] { return done_ == n_; });
        job_ = nullptr;
    }
private:
    void worker(int i) {
        rocket_pin_worker(i);   // keep this persistent dequant worker on an A76, never an A55
        long mygen = 0;
        for (;;) {
            const std::function<void(int)> * job;
            {
                std::unique_lock<std::mutex> lk(m_);
                cv_.wait(lk, [&] { return gen_ > mygen; });
                mygen = gen_;
                job = job_;
            }
            (*job)(i);
            {
                std::unique_lock<std::mutex> lk(m_);
                if (++done_ == n_) cv_done_.notify_one();
            }
        }
    }
    const int n_;
    std::vector<std::thread> workers_;
    const std::function<void(int)> * job_ = nullptr;
    std::mutex m_, run_mutex_;
    std::condition_variable cv_, cv_done_;
    long gen_ = 0;
    int done_ = 0;
};

// Lazily-created, leaked-at-exit process-wide dequant pool (see rocket_dequant_pool).
// First touched by the first host convert or quantized matmul that fans out (an fp16 matmul of
// 64 or more rows is enough). Its idle workers block on a condition variable.
static rocket_dequant_pool & rocket_get_dequant_pool(void) {
    static rocket_dequant_pool * pool = new rocket_dequant_pool(rocket_dequant_threads());
    return *pool;
}

// The host converts' row fan-out (declared before the fp16 activation pack). ROCKET_CONVERT_THREADS
// caps its width: 1 runs every convert serially on the calling thread (the A/B baseline), unset
// or 0 takes the pool's width. Read once.
static int rocket_convert_threads(void) {
    static const int v = rocket_knob_int("ROCKET_CONVERT_THREADS", 0);
    return v;
}
static int rk_rows_chunks(int64_t rows) {
    const int want = rocket_convert_threads();
    if (want == 1 || rows < RK_ROWS_FANOUT_MIN) return 1;
    const int have = rocket_get_dequant_pool().size();
    return (want > 1 && want < have) ? want : have;
}
static void rk_rows_fanout(int nc, int64_t rows,
                           const std::function<void(int, int64_t, int64_t)> & job) {
    if (nc <= 1 || rows <= 0) { job(0, 0, rows); return; }
    const int64_t per = (rows + nc - 1) / nc;
    rocket_get_dequant_pool().run([&](int i) {
        if (i >= nc) return;                     // pool wider than nc
        const int64_t r0 = (int64_t)i * per;
        if (r0 >= rows) return;
        const int64_t r1 = r0 + per > rows ? rows : r0 + per;
        job(i, r0, r1);
    });
}

// Convert a static weight tensor's row-major [N,K] payload (any ggml type other than
// F16, which the caller takes zero-copy) into a row-major fp16 B buffer the NPU packer
// consumes. This is the streaming dequant path: a quantized GGUF (Q8_0 / Q4_K / Q6_K / ...) is
// dequantized straight to fp16 here -- per weight and transiently, never a whole-model
// F16 copy in RAM. So the model stays compact (fast quantized CPU decode, no 22 GB-F16
// pressure) while prefill runs on the NPU's fp16 matmul. Quantized rows are decoded with
// the type's own dequantizer (bit-identical to ggml's CPU backend) one [K] row at a time,
// so the K-float scratch is the only extra allocation. Returns false for an undecodable
// type (caller then leaves the op on the CPU). Requires K % ggml_blck_size(t) == 0 for
// quantized types (supports_op enforces it).
static bool rocket_weight_to_fp16(const void * B_src, ggml_type t,
                                  int64_t N, int64_t K, ggml_fp16_t * B16) {
    if (t == GGML_TYPE_F32) {
        // Fanned like the BF16 and quantized branches below, and for the same reason: this
        // runs per micro-batch on the prefill critical path, and rows are independent.
        const float * b = (const float *)B_src;
        auto cvt_rows = [&](int64_t n0, int64_t n1) {
            rk_f32_to_f16_row(b + n0 * K, B16 + n0 * K, (n1 - n0) * K);
        };
        const int nthr = rocket_dequant_threads();
        if (N < 64 || nthr <= 1) { cvt_rows(0, N); return true; }
        rocket_dequant_pool & pool = rocket_get_dequant_pool();
        const int64_t per = (N + pool.size() - 1) / pool.size();
        pool.run([&](int i) {
            int64_t n0 = (int64_t)i * per, n1 = n0 + per > N ? N : n0 + per;
            if (n0 < n1) cvt_rows(n0, n1);
        });
        return true;
    }
    if (t == GGML_TYPE_BF16) {
        const ggml_bf16_t * b = (const ggml_bf16_t *)B_src;
        // Each [N] row is independent. A bf16 weight is re-decoded to fp16 every
        // micro-batch on the prefill critical path (bf16 cannot be zero-copied like
        // F16), so on a large model the serial decode dominates; fan the rows across
        // the persistent dequant pool. Bit-identical to the serial loop -- disjoint
        // output rows, no cross-row state -- and mirrors the quantized fan-out below.
        auto cvt_rows = [&](int64_t n0, int64_t n1) {
            rk_bf16_to_f16_row(b + n0 * K, B16 + n0 * K, (n1 - n0) * K);
        };
        const int nthr = rocket_dequant_threads();
        if (N < 64 || nthr <= 1) { cvt_rows(0, N); return true; }
        rocket_dequant_pool & pool = rocket_get_dequant_pool();
        const int64_t per = (N + pool.size() - 1) / pool.size();
        pool.run([&](int i) {
            int64_t n0 = (int64_t)i * per, n1 = n0 + per > N ? N : n0 + per;
            if (n0 < n1) cvt_rows(n0, n1);
        });
        return true;
    }
    if (ggml_is_quantized(t)) {
        const ggml_type_traits * tr = ggml_get_type_traits(t);
        if (!tr || !tr->to_float) return false;
        const size_t rbytes = ggml_row_size(t, K);   // bytes for one [K] quant row
        // Each [N] row is independent -- a private K-float scratch in, a disjoint B16
        // slice out -- so fan the rows across CPU workers. For a streaming quantized
        // GGUF this dequant runs on the host every micro-batch and sits on the prefill
        // critical path; splitting the rows is bit-identical to the serial decode (no
        // cross-row state). Mirrors rocket_quant_int4_grouped's fan-out. Per-row decode
        // is the same scalar ggml dequantizer either way.
        auto dq_rows = [&](int64_t n0, int64_t n1) {
            std::vector<float> frow((size_t)K);
            for (int64_t n = n0; n < n1; n++) {
                tr->to_float((const char *)B_src + (size_t)n * rbytes, frow.data(), K);
                rk_f32_to_f16_row(frow.data(), B16 + n * K, K);
            }
        };
        const int nthr = rocket_dequant_threads();
        if (N < 64 || nthr <= 1) {                    // small / disabled: serial
            dq_rows(0, N);
            return true;
        }
        // Fan the rows across the PERSISTENT dequant pool (worker i decodes chunk i).
        // Reusing pooled workers instead of spawning std::threads per call saves the
        // ~35-55% of the dequant wall time that per-call create/join cost [HW measured].
        // run() blocks until every chunk finishes, so B16 is fully written on return.
        // Bit-identical to the serial decode (same rows, disjoint output slices, no
        // cross-row state). The pool's worker count is rocket_dequant_threads(), so the
        // chunking matches a per-call fan-out exactly.
        rocket_dequant_pool & pool = rocket_get_dequant_pool();
        const int64_t per = (N + pool.size() - 1) / pool.size();
        pool.run([&](int i) {
            int64_t n0 = (int64_t)i * per, n1 = n0 + per > N ? N : n0 + per;
            if (n0 < n1) dq_rows(n0, n1);
        });
        return true;
    }
    return false;
}

// ---------------------------------------------------------------------------
// The power-of-two weight pre-scale, for an op that declares an accumulator below F16.
//
// An fp16 route holds three kinds of fp16 intermediate: the packed activation, the weight,
// and the GEMM's output, including each K-partial the DPU adds under ROCKET_KACC. The
// activation pack divides every row by its own largest magnitude, so |a| <= 1. If the weight
// is also held below 1 in magnitude, every partial sum the GEMM forms is bounded by K:
//
//     |c[m,n]| = |sum_k a[m,k] * b[n,k]| <= sum_k |b[n,k]| < K
//
// and fp16 represents that for K <= RK_PRESCALE_MAX_K, whatever the weight's own range. So
// the slice is written as B * 2^-e, with e chosen to put its largest magnitude in [0.5, 1),
// and 2^e goes back into the fp32 per-row factor the unpack already multiplies by. Scaling by
// a power of two moves only the exponent, so neither step rounds a value that stays in fp16's
// normal range (2^-14 and up after the scale): the pre-scale adds no error of its own there
// [host-computed]. The device GEMM is expected to commute with it the same way, since every
// product of a slice moves by the same power of two [expected; gated by test-rocket-matmul and
// test-rocket-moe on the board].
//
// NVFP4 is the type this exists for. Its raw decode is an E2M1 code (up to 6) times a UE4M3
// sub-block scale (up to 448), so values reach 2688 [host-computed], and the per-tensor global
// scale that brings them into a model's range is a separate F32 tensor multiplied in after the
// matmul. llama.cpp declares a BF16 accumulator on every MUL_MAT and MUL_MAT_ID whose weight is
// NVFP4. Raw, a product sum over K of a few thousand passes fp16's 65504.
//
// One decode pass. Each row is scaled by its own power of two as it is converted, and only the
// rows whose own exponent sits below the slice's are then rescaled in fp16 by the difference.
// That rescale is another power of two, exact on the same terms, and costs one pass over the
// fp16 rows rather than a second decode.
static const int64_t RK_PRESCALE_MAX_K = 65504;   // fp16's largest finite value

// Does this op declare an accumulator below F16, so its fp16 routes take the pre-scale?
// Defined with rocket_prec_declines, which decides which such ops are claimed at all.
static bool rocket_op_prescale(const ggml_tensor * op);

// Does rk_weight_row_f32 have a decoder for this type?
static bool rk_weight_decodable(ggml_type t) {
    if (t == GGML_TYPE_F32 || t == GGML_TYPE_F16 || t == GGML_TYPE_BF16) return true;
    if (!ggml_is_quantized(t)) return false;
    const ggml_type_traits * tr = ggml_get_type_traits(t);
    return tr && tr->to_float;
}

// Row n of a row-major [N,K] weight of type t, decoded to f32 with ggml's own converters (the
// values the CPU backend reads). The caller has checked rk_weight_decodable.
static inline void rk_weight_row_f32(const void * B_src, ggml_type t, int64_t n, int64_t K,
                                     float * frow) {
    if (t == GGML_TYPE_F32) {
        memcpy(frow, (const float *)B_src + n * K, (size_t)K * sizeof(float));
    } else if (t == GGML_TYPE_F16) {
        rk_f16_to_f32_row((const ggml_fp16_t *)B_src + n * K, frow, K);
    } else if (t == GGML_TYPE_BF16) {
        ggml_bf16_to_fp32_row((const ggml_bf16_t *)B_src + n * K, frow, K);
    } else {
        ggml_get_type_traits(t)->to_float((const char *)B_src + (size_t)n * ggml_row_size(t, K),
                                          frow, K);
    }
}

// Multiply K fp16 values by f in place, through fp32. Exact when f is a power of two and the
// result stays in fp16's normal range; below it the result rounds as any fp16 subnormal does.
static inline void rk_fp16_row_scale(ggml_fp16_t * d, int64_t K, float f) {
    int64_t k = 0;
#ifdef ROCKET_NEON_FP16
    const float32x4_t vf = vdupq_n_f32(f);
    __fp16 * dh = (__fp16 *)d;
    for (; k + 4 <= K; k += 4)
        vst1_f16(dh + k, vcvt_f16_f32(vmulq_f32(vcvt_f32_f16(vld1_f16(dh + k)), vf)));
#endif
    for (; k < K; k++) d[k] = ggml_fp32_to_fp16(ggml_fp16_to_fp32(d[k]) * f);
}

// Convert a row-major [N,K] weight of any decodable type, F16 included, to fp16 as
// B16 = B * 2^-pow2, with *pow2 chosen so the slice's largest finite magnitude lands in
// [0.5, 1). Returns false for a type with no decoder. Rows fan across the persistent dequant
// pool like rocket_weight_to_fp16's, and each pass is bit-identical to a serial one (disjoint
// rows, no cross-row state). An all-zero slice comes back with *pow2 = 0.
//
// A non-finite element is not counted toward the maximum: an inf or NaN stays what it is under
// any power of two, and the row's finite values still take the slice's scale.
static bool rocket_weight_to_fp16_pow2(const void * B_src, ggml_type t, int64_t N, int64_t K,
                                       ggml_fp16_t * B16, int * pow2) {
    if (!rk_weight_decodable(t)) return false;
    // A row's own exponent e: its largest finite magnitude is in [0.5, 1) * 2^e. INT_MIN marks
    // a row with no finite nonzero value, which no scale changes.
    std::vector<int> rexp((size_t)N, INT_MIN);
    auto cvt_rows = [&](int64_t n0, int64_t n1) {
        std::vector<float> frow((size_t)K);
        for (int64_t n = n0; n < n1; n++) {
            rk_weight_row_f32(B_src, t, n, K, frow.data());
            float amax = 0.0f;
            for (int64_t k = 0; k < K; k++) {
                const float v = fabsf(frow[k]);
                if (v > amax && v < INFINITY) amax = v;      // a NaN compares false too
            }
            int e = 0;
            if (amax > 0.0f) {
                frexpf(amax, &e);
                // An f32-subnormal maximum would ask for 2^-e past f32's range, so the scale
                // stops at 2^126; such a row then sits below 1 without reaching 0.5.
                if (e < -126) e = -126;
                const float f = ldexpf(1.0f, -e);
                for (int64_t k = 0; k < K; k++) frow[k] *= f;
                rexp[(size_t)n] = e;
            }
            rk_f32_to_f16_row(frow.data(), B16 + n * K, K);
        }
    };
    const int nthr = rocket_dequant_threads();
    const bool serial = N < 64 || nthr <= 1;
    auto fan = [&](const std::function<void(int64_t, int64_t)> & job) {
        if (serial) { job(0, N); return; }
        rocket_dequant_pool & pool = rocket_get_dequant_pool();
        const int64_t per = (N + pool.size() - 1) / pool.size();
        pool.run([&](int i) {
            const int64_t n0 = (int64_t)i * per, n1 = n0 + per > N ? N : n0 + per;
            if (n0 < n1) job(n0, n1);
        });
    };
    fan(cvt_rows);

    int emax = INT_MIN;
    for (int64_t n = 0; n < N; n++) if (rexp[(size_t)n] > emax) emax = rexp[(size_t)n];
    if (emax == INT_MIN) { *pow2 = 0; return true; }      // nothing finite and nonzero
    fan([&](int64_t n0, int64_t n1) {
        for (int64_t n = n0; n < n1; n++) {
            const int e = rexp[(size_t)n];
            if (e != INT_MIN && e < emax) rk_fp16_row_scale(B16 + n * K, K, ldexpf(1.0f, e - emax));
        }
    });
    *pow2 = emax;
    return true;
}

// Multiply a slice's 2^pow2 back into the per-row factors its unpack applies. Exact: a power of
// two, on fp32 factors far inside fp32's range.
static inline void rk_fold_pow2(float * scales, int64_t M, int pow2) {
    if (pow2 == 0) return;
    for (int64_t m = 0; m < M; m++) scales[m] = ldexpf(scales[m], pow2);
}

// The fp32 sibling, for the bf16 datapath: its matmul entry takes fp32 and truncates to
// bf16 on the scatter, so this is the form that route needs. Same fan-out and the same
// bit-identical-to-serial argument (disjoint output rows, no cross-row state). Only the
// three unquantized types reach here -- supports_op does not claim a quantized weight for
// the bf16 route, and a caller that got one would have to decode it to fp32 itself.
static void rk_weight_to_fp32(const void * B_src, ggml_type t,
                              int64_t N, int64_t K, float * Bf) {
    auto cvt_rows = [&](int64_t n0, int64_t n1) {
        const size_t o = (size_t)n0 * K, n = (size_t)(n1 - n0) * K;
        if      (t == GGML_TYPE_BF16) ggml_bf16_to_fp32_row((const ggml_bf16_t *)B_src + o, Bf + o, n);
        else if (t == GGML_TYPE_F16)  rk_f16_to_f32_row((const ggml_fp16_t *)B_src + o, Bf + o, n);
        else                          memcpy(Bf + o, (const float *)B_src + o, n * sizeof(float));
    };
    const int nthr = rocket_dequant_threads();
    if (N < 64 || nthr <= 1) { cvt_rows(0, N); return; }
    rocket_dequant_pool & pool = rocket_get_dequant_pool();
    const int64_t per = (N + pool.size() - 1) / pool.size();
    pool.run([&](int i) {
        const int64_t n0 = (int64_t)i * per, n1 = n0 + per > N ? N : n0 + per;
        if (n0 < n1) cvt_rows(n0, n1);
    });
}

// The runtime CPU fallback's fp64 reference dot (defined below); the two diagnostics here
// share it rather than each keeping a copy.
static void rocket_cpu_matmul_slice(const float * A, const void * B, ggml_type wt,
                                    float * C, int64_t M, int64_t N, int64_t K);

#ifdef ROCKET_DIAGNOSTICS
static void rocket_verify(const ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];   // weights B[N,K]
    const ggml_tensor * src1 = dst->src[1];   // input   A[M,K]
    const int64_t K = src0->ne[0], N = src0->ne[1], M = src1->ne[1];
    const ggml_type wt = src0->type;
    const float * A = (const float *)src1->data;   // row 0
    const float * C = (const float *)dst->data;    // row 0 (NPU result)
    double maxabs = 0, maxrel = 0; int nonfinite = 0; double amax = 0;
    for (int64_t k = 0; k < K; k++) { double a = fabs((double)A[k]); if (a > amax) amax = a; }
    // ONE row through the shared fp64 reference (the same one the runtime fallback uses),
    // rather than a third hand-written copy of the dot. It also handles a quantized weight
    // correctly, which a per-element stride over a block layout does not.
    std::vector<float> ref((size_t)N);
    rocket_cpu_matmul_slice(A, src0->data, wt, ref.data(), 1, N, K);
    for (int64_t n = 0; n < N; n++) {
        const double got = C[n];
        if (!std::isfinite(got)) nonfinite++;
        const double ad = fabs(got - (double)ref[n]);
        const double rd = ad / (fabs((double)ref[n]) + 1e-6);
        if (ad > maxabs) maxabs = ad;
        if (rd > maxrel) maxrel = rd;
    }
    GGML_LOG_DEBUG("[VERIFY] M=%lld K=%lld N=%lld wtype=%d amaxA=%.1f row0 max_abs=%.4f max_rel=%.4f nonfinite=%d/%lld\n",
            (long long)M, (long long)K, (long long)N, (int)wt, amax,
            maxabs, maxrel, nonfinite, (long long)N);
}
#endif // ROCKET_DIAGNOSTICS

// ---------------------------------------------------------------------------
// Per-op diagnostics for the prepacked path (env-gated; default path untouched).
// These diagnose a class of resident-weight corruption rooted in CACHE ALIASING:
// keying the cache on src0->data is unsafe because ggml-backend-sched copies weights
// into a pooled, address-reused buffer, so one address backs many logical weights
// and the cache would serve the wrong one (avoided by keying on weight name +
// supports_buft=is_host; see wcache / rocket_weight_key). General-purpose tools.
//
//  ROCKET_TRACE=1  -> one line per offloaded matmul: seq, weight name + data ptr
//    (`grep wptr | uniq -d` reveals one ptr shared across many
//    distinct weight names; such sharing is invisible to ROCKET_AB, which recomputes
//    mt from the SAME src0->data), dst contiguity/ne/nb (supports_op never checks
//    dst contiguity; a strided/viewed dst + our M*N contiguous write would smear a
//    neighbour tensor), and amax/nonfinite/mean of the INPUT activation and OUTPUT.
//    With a coherent baseline (NO_PREPACK) and a suspect run (FORCE_PREPACK) on the
//    same fixed prompt + greedy decode, the op-set/order is identical so traces
//    align 1:1; the first op whose INPUT amax/nonfinite diverges qualitatively
//    (orders of magnitude / NaN, not fp16-rounding ulps) localizes corruption to a
//    layer.
//
//  ROCKET_CPU_FORWARD=1 -> compute on the NPU (so every NPU/driver side effect
//    still happens), then OVERWRITE dst with a CPU fp32 reference. Splits "wrong dst
//    content/stride" (output turns coherent) from "side effect on other memory"
//    (output stays wrong). O(M*N*K); use a short prompt (-n 16) so it's cheap.
// ---------------------------------------------------------------------------
// Lazy getenv cache. The function-local `static int v = -1` callers below share this
// idiom. The first-use read is NOT synchronized, so concurrent first calls can race;
// it is benign because the cached value is idempotent (every racer computes the same
// getenv result and writes the same int — no torn value, no policy divergence). If a
// knob ever becomes non-idempotent or load-bearing for first-call ordering, switch to
// std::call_once / a ctx-time read instead.
#ifdef ROCKET_DIAGNOSTICS
static int rocket_env_int(const char * name) {
    const char * e = getenv(name);
    return e ? atoi(e) : 0;
}

// CPU fp32 reference matmul: dst[M,N] = src1[M,K] * src0[N,K]^T, written as M*N
// contiguous F32 -- bit-for-bit the same destination region rocket_unpack_output
// writes, so swapping it in isolates NPU side effects from the dst content.
//
// The whole-tensor spelling of rocket_cpu_matmul_slice: supports_op requires a contiguous
// weight, so src0->nb[1] IS K*ggml_type_size(wt) and the two are the same traversal. One
// implementation rather than two, which also gives the diagnostic the slice's correct
// handling of a quantized weight (the per-element stride a second copy used reads a block
// payload as raw floats).
static void rocket_cpu_matmul(ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];   // weights B[N,K]
    const ggml_tensor * src1 = dst->src[1];   // input   A[M,K]
    const int64_t K = src0->ne[0], N = src0->ne[1], M = src1->ne[1];
    rocket_cpu_matmul_slice((const float *)src1->data, src0->data, src0->type,
                            (float *)dst->data, M, N, K);
}
static bool rocket_cpu_forward_on(void) {
    static const int v = rocket_env_int("ROCKET_CPU_FORWARD"); return v > 0;
}
#endif // ROCKET_DIAGNOSTICS

// CPU fp32 fallback for a single matmul slice, computed from the ORIGINAL inputs
// (no activation scaling, no fp16 rounding of A). Used when an NPU job fails at
// runtime so the graph still produces a correct result instead of aborting the
// host process. A = src1 [M,K] f32 contiguous; B = src0 [N,K] (f16/bf16/
// f32, per `wt`) contiguous; C = dst [M,N] f32 contiguous.
static void rocket_cpu_matmul_slice(const float * A, const void * B, ggml_type wt,
                                    float * C, int64_t M, int64_t N, int64_t K) {
    if (ggml_is_quantized(wt)) {
        // Quantized weight: per-element striding is invalid (block layout), so
        // decode each [K] row with the type's dequantizer -- the same values ggml's CPU
        // backend uses -- then the plain f32 dot. Rare safety-net path (the NPU matmul
        // declined), so clarity over speed.
        const ggml_type_traits * tr = ggml_get_type_traits(wt);
        const size_t rbytes = ggml_row_size(wt, K);
        std::vector<float> Brow((size_t)K);
        for (int64_t n = 0; n < N; n++) {
            tr->to_float((const char *)B + (size_t)n * rbytes, Brow.data(), K);
            for (int64_t m = 0; m < M; m++) {
                const float * Arow = A + m * K;
                double acc = 0;
                for (int64_t k = 0; k < K; k++) acc += (double)Arow[k] * (double)Brow[k];
                C[m * N + n] = (float)acc;
            }
        }
        return;
    }
    const size_t bstride = ggml_type_size(wt);   // bytes per weight element
    for (int64_t m = 0; m < M; m++) {
        const float * Arow = A + m * K;
        for (int64_t n = 0; n < N; n++) {
            const char * Brow = (const char *)B + (size_t)n * K * bstride;
            double acc = 0;
            for (int64_t k = 0; k < K; k++) acc += (double)Arow[k] * (double)rocket_weight_elem_f32(Brow, k, wt);
            C[m * N + n] = (float)acc;
        }
    }
}

#ifdef ROCKET_DIAGNOSTICS
static bool rocket_trace_on(void) {
    static const int v = rocket_env_int("ROCKET_TRACE"); return v > 0;
}
static void rocket_tensor_stats(const ggml_tensor * t, double * amax, double * mean, int64_t * nonfin) {
    const int64_t n = ggml_nelements(t);
    const float * p = (const float *)t->data;
    double am = 0, sum = 0; int64_t nf = 0;
    for (int64_t i = 0; i < n; i++) {
        const float v = p[i];
        if (!std::isfinite(v)) { nf++; continue; }
        const double a = fabs((double)v);
        if (a > am) am = a;
        sum += a;
    }
    *amax = am; *mean = n ? sum / (double)n : 0; *nonfin = nf;
}
static void rocket_trace(const ggml_tensor * dst, const char * path) {
    static int seq = 0;
    const ggml_tensor * src0 = dst->src[0];   // weights
    const ggml_tensor * src1 = dst->src[1];   // input
    double in_amax, in_mean, out_amax, out_mean; int64_t in_nf, out_nf;
    rocket_tensor_stats(src1, &in_amax, &in_mean, &in_nf);
    rocket_tensor_stats(dst,  &out_amax, &out_mean, &out_nf);
    GGML_LOG_DEBUG(
        "[TRACE] #%04d %-8s w=%-24s wptr=%p wop=%d dst=%s contig=%d "
        "ne=[%lld,%lld] nb=[%zu,%zu] vsrc=%p | "
        "in amax=%.3g mean=%.3g nan=%lld | out amax=%.3g mean=%.3g nan=%lld\n",
        seq++, path,
        src0->name[0] ? src0->name : "(noname)", src0->data, (int)src0->op,
        dst->name[0] ? dst->name : "(noname)", ggml_is_contiguous(dst),
        (long long)dst->ne[0], (long long)dst->ne[1], dst->nb[0], dst->nb[1],
        (void *)dst->view_src,
        in_amax, in_mean, (long long)in_nf,
        out_amax, out_mean, (long long)out_nf);
}
#endif // ROCKET_DIAGNOSTICS

// A content fingerprint for rocket_weight_key: sixteen 64-byte windows spread evenly over the
// tensor (the whole tensor when it is smaller than that), mixed with its byte size and type.
// Sixteen cache lines per call, so it is cheap enough for the per-op key, and it changes when
// a weight is replaced; a weight changed only between the windows keeps its fingerprint.
//
// A weight ggml-cpu repacked is sampled from its registered original bytes (see the
// repacked-weight sources), never from t->data: supports_op sees data at the repacked copy and
// graph_compute sees it pointed at the original, and the MoE pre-flight takes the key in the
// first and claims it in the second. Sampling data would make those two keys, and the stack
// reserved in supports_op would never be claimed. test-rocket-internals checks they are one.
static bool rocket_tensor_needs_source(const ggml_tensor * t);
static const void * rocket_tensor_source(const ggml_tensor * t);
static uint64_t rocket_weight_fingerprint(const ggml_tensor * t) {
    const size_t n = ggml_nbytes(t);
    const void * src = rocket_tensor_needs_source(t) ? rocket_tensor_source(t) : nullptr;
    const unsigned char * p = (const unsigned char *)(src ? src : t->data);
    uint64_t h = 0x9E3779B97F4A7C15ULL ^ (uint64_t)n ^ ((uint64_t)t->type << 56);
    auto mix = [&h](uint64_t x) { h ^= x; h *= 0xff51afd7ed558ccdULL; h ^= h >> 33; };
    auto span = [&](size_t off, size_t len) {
        size_t i = 0;
        for (; i + 8 <= len; i += 8) { uint64_t x; memcpy(&x, p + off + i, 8); mix(x); }
        for (; i < len; i++) mix((uint64_t)p[off + i] | 0x100);
    };
    const int    NW = 16;
    const size_t W  = 64;
    if (n <= (size_t)NW * W) span(0, n);
    else for (int w = 0; w < NW; w++) span((n - W) / (NW - 1) * (size_t)w, W);
    return h;
}

// Stable cache key for a weight tensor: its logical NAME plus its SOURCE IDENTITY. Every
// resident cache (fp16, bf16, int8, int4, RK3576, dequant, fused groups, MoE experts) and the
// MoE pre-flight ledger key on this, so what identifies a weight is decided here, once.
//
// THE NAME. ggml-backend-sched names an input copy "<backend>#<original_name>#<copy_idx>"
// (e.g. "ROCKET#blk.0.attn_q.weight#0"), and the copy maps to its original's name. Only a
// name in that grammar for THIS backend is stripped: the "ROCKET#" prefix, and a trailing
// "#<digits>" when one survived GGML_MAX_NAME's truncation. Any other name containing '#' is
// the model's own and is kept whole, so "a#shared#0" and "b#shared#1" stay two weights.
//
// THE IDENTITY. A name is not a weight: a model reloaded through a reused backend, a second
// model with the same layer names, or a leaf whose contents change would otherwise hit the
// old packed data and compute a full, plausible surface from the wrong weight. So the key
// also carries rocket_weight_fingerprint, a sample of the weight's BYTES, and not its
// address. Content is what a packed weight is a function of (each cache still checks the
// shape and route beside the key), so two tensors holding the same bytes may share one entry,
// and a host that re-allocates an unchanged weight -- a fresh buffer per graph -- keeps its
// cache and its RK3576 calibration state. An address would split that weight, and for a
// scheduler copy it is a POOLED slot sched reuses across weights, which identifies nothing.
// The fingerprint samples, so it is a guard and not a proof: two same-name weights that agree
// on every sampled window and differ only between them would still share an entry.
// A tensor with no data yet (a no_alloc graph asking supports_op) keys on its name alone.
//
// A changed weight gets a NEW key and is packed again. The stale entry stays until the
// backend is freed, charged to its budget like any other, so a weight that changes on every
// graph degrades to streaming once the budget fills: slower, never wrong.
//
// Empty string => uncacheable (caller falls back to the per-call mt path).
static std::string rocket_weight_key(const ggml_tensor * t) {
    const char * n = t->name;
    if (!n || !n[0]) return std::string();
    static const char COPY_PREFIX[] = "ROCKET#";   // ggml_backend_rocket_get_name() + '#'
    const size_t plen = sizeof(COPY_PREFIX) - 1;
    const bool is_copy = strncmp(n, COPY_PREFIX, plen) == 0 && n[plen];
    std::string key(is_copy ? n + plen : n);
    if (is_copy) {
        const size_t h = key.rfind('#');
        if (h != std::string::npos && h > 0 && h + 1 < key.size()
            && key.find_first_not_of("0123456789", h + 1) == std::string::npos)
            key.resize(h);
    }
    // ggml auto-names any UNNAMED tensor "leaf_%d" / "node_%d" by its position in the
    // graph being built. Those indices are NOT a stable per-weight identity across a
    // host's several sub-graphs: whisper.cpp never names its weight tensors and builds
    // separate conv/encode/cross/decode graphs, so distinct weights (even different
    // shapes) reuse the same "leaf_N" string — and the resident-weight cache, keyed on
    // this name, would then serve one weight's packed tiles for another's matmul
    // (garbage output). Reject the ggml-default names: an empty key makes every caller
    // (fp16/int8/int4 wcache) stream the weight per call instead — correct, and
    // timing-neutral for a single-pass encoder (each weight is packed once regardless).
    // Models whose weights carry real names (llama.cpp: "blk.N.attn_q.weight", ...) never
    // match, so their resident-weight caching is unchanged.
    auto is_ggml_autoname = [](const std::string & s) -> bool {
        const char * p;
        if      (s.compare(0, 5, "leaf_") == 0) p = s.c_str() + 5;
        else if (s.compare(0, 5, "node_") == 0) p = s.c_str() + 5;
        else return false;
        if (!*p) return false;                 // "leaf_" with no index -> not the pattern
        for (; *p; ++p) if (*p < '0' || *p > '9') return false;
        return true;                           // leaf_<digits> / node_<digits>
    };
    if (is_ggml_autoname(key)) return std::string();
    if (t->data) {
        char id[24];
        snprintf(id, sizeof id, "@%016llx", (unsigned long long)rocket_weight_fingerprint(t));
        key += id;
    }
    return key;
}

// ROCKET_PREPACK_MADVISE=1: after a weight is scattered
// into its resident NPU BO, MADV_DONTNEED the row-major GGUF source pages to
// reclaim RAM. The GGUF is mmap'd PROT_READ,
// so the pages are clean and the kernel drops them with no data loss (a later read
// re-faults from the file).
//
// WARNING: PREFILL / llama-bench `-n 0` ONLY. This BREAKS CPU decode. Our hybrid runs
// prefill on the NPU but DECODE on the CPU, which reads these SAME row-major weights
// every token -- dropping them forces a per-token re-fault from NVMe (or, under
// --no-mmap, anonymous pages re-fault to ZERO -> garbage). It is safe ONLY when the
// row-major source is never read again. Hence a distinct opt-in flag, separate from
// ROCKET_FORCE_PREPACK: the madvise is purely the RAM lever that lets the resident
// (~22GB tiled) + GGUF (~22GB) coexistence fit under 32GB for prefill-only runs.
static bool rocket_prepack_madvise_on(void) {
    static const int v = rocket_knob_int("ROCKET_PREPACK_MADVISE", 0);
    return v > 0;
}
// True if every byte of [beg, end) lies in READ-ONLY FILE-BACKED mappings (a real backing file
// with a non-zero inode in /proc/self/maps), as opposed to anonymous memory. MADV_DONTNEED on a
// file-backed clean page drops it harmlessly (a later read re-faults from the file). Two kinds
// of page it must never reach:
//   - an ANONYMOUS page (e.g. a --no-mmap model copied into a malloc'd buffer) zero-fills on
//     next touch -> silent weight corruption;
//   - a WRITABLE private file page may hold a copy-on-write modification, which is discarded
//     and reverts to the file's contents.
// The whole range is checked, because a range can start in the GGUF's mapping and end past it.
// It may cross from one such mapping to the next (an mprotect or madvise splits a mapping in
// two), but not a gap. Conservative: any parse failure returns false (skip the madvise).
static bool rocket_range_is_ro_file_backed(uintptr_t beg, uintptr_t end) {
    if (end <= beg) return false;
    FILE * f = fopen("/proc/self/maps", "r");
    if (!f) return false;
    char line[512];
    uintptr_t cur = beg;                          // everything below cur is covered
    bool at_line_start = true;                    // a path longer than line[] spans two reads
    while (cur < end && fgets(line, sizeof(line), f)) {
        const bool first = at_line_start;
        at_line_start = strchr(line, '\n') != NULL;
        if (!first) continue;
        unsigned long lo = 0, hi = 0, inode = 0;
        char perms[5] = { 0 };
        // format: lo-hi perms offset dev:dev inode  pathname, ascending and disjoint
        if (sscanf(line, "%lx-%lx %4s %*s %*s %lu", &lo, &hi, perms, &inode) != 4) break;
        if (hi <= cur) continue;
        if (lo > cur) break;                      // a gap: part of the range is not mapped
        if (inode == 0 || perms[1] == 'w') break; // anonymous mappings report inode 0
        cur = hi;
    }
    fclose(f);
    return cur >= end;
}

// Drop only whole pages fully inside [ptr, ptr+len) -- round the start UP and the end
// DOWN to page boundaries -- so a page shared with an adjacent tensor is never
// discarded. Returns the bytes actually dropped (0 on a sub-page weight or failure).
// Refuses to discard anything but read-only file-backed pages: under --no-mmap the model
// is copied into anonymous RAM, where MADV_DONTNEED would zero-fill the weights.
static size_t rocket_madvise_dontneed(const void * ptr, size_t len) {
    const size_t pg = (size_t)sysconf(_SC_PAGESIZE);
    const uintptr_t a   = (uintptr_t)ptr;
    const uintptr_t beg = (a + pg - 1) & ~(uintptr_t)(pg - 1);   // first full page
    const uintptr_t end = (a + len)    & ~(uintptr_t)(pg - 1);   // last full-page bound
    if (end <= beg) return 0;
    if (!rocket_range_is_ro_file_backed(beg, end)) {
        static std::atomic<bool> warned{false};
        if (!warned.exchange(true)) {
            GGML_LOG_WARN("%s: ROCKET_PREPACK_MADVISE is set but the weight source is not a "
                          "read-only file mapping (e.g. --no-mmap) -- skipping reclaim; dropping "
                          "anonymous pages would zero-fill the weights.\n", __func__);
        }
        return 0;
    }
    if (madvise((void *)beg, (size_t)(end - beg), MADV_DONTNEED) != 0) return 0;
    return (size_t)(end - beg);
}
// (Deliberately NO MADV_WILLNEED/SEQUENTIAL prefetch before the pack scatter. Measured on
// RK3588 + NVMe: the kernel's default readahead already streams the cold GGUF mmap in as
// MINOR faults [HW sweep], so the resident-weight load is NVMe-bandwidth-bound, not
// fault-latency-bound. An explicit MADV_WILLNEED is then neutral, and MADV_SEQUENTIAL +
// MADV_WILLNEED is actively HARMFUL -- SEQUENTIAL's drop-behind eviction re-faults the
// pages the tiled scatter revisits across K-blocks, ~+33% wall. Leave the prefetch to the
// kernel.)

// ===========================================================================
// fp16 prepacked (pack-weights-once) matmul
// ===========================================================================
// Pack-weights-once fast path for a plain 2D matmul against a STATIC F16 weight
// (a model parameter: leaf tensor, op == GGML_OP_NONE). The weights are packed
// into resident NPU BOs on first use and cached by weight name (see
// rocket_weight_key); every later forward pass reuses them and only re-packs A.
// Returns 0 on success, <0 to tell
// the caller to fall back to the per-call (rocket_matmul_fp16_mt) path.
static int ggml_backend_rocket_mul_mat_prepacked(
        ggml_backend_rocket_context * ctx, ggml_tensor * dst,
        int M, int K, int N) {
    const ggml_tensor * src0 = dst->src[0];   // weights -> B[N,K]
    const ggml_tensor * src1 = dst->src[1];   // input   -> A[M,K]

    if (ctx->dev_failed || !rk_breaker_allow(ctx->brk_f16res)) return -1;
    if (!ctx->dev) {
        ctx->dev = rocket_ctx_create(ctx->n_threads);
        if (!ctx->dev) { ctx->dev_failed = true; return -1; }
    }

    // The driver plan (and hence the resident weight layout) is keyed on the
    // padded M, so pack/cache/matmul all use Mp; only the copy-back uses M.
    const int Mp = rocket_pad_m(M);

    const std::string key = rocket_weight_key(src0);
    if (key.empty()) { ctx->f16_nokey_calls++; return -1; }   // no stable identity -> mt path
    // Already resident inside a fused group's composite entry -> stream. Packing it again
    // under its own name would hold the same weight twice, permanently (see
    // wcache_fused_members); the streaming fallback is correct and costs only a per-call packB.
    if (ctx->wcache_fused_members.count(key)) return -1;
    // May this weight become resident? Asked BEFORE its fp16 form is built, because a declined
    // weight is streamed, and the streaming path builds that form itself: a decline discovered after
    // the dequant would pay it twice on every micro-batch. With one weight in ten resident that read
    // 0.65x the streamed default on Qwen3.6-27B Q4_K_M, with no disk reads [HW sweep 2026-11-30].
    // Once the window fills (a prior pack failed), dev_resident_full latches so new weights stop
    // trying (those allocs would fail too and could starve the streaming path); already-resident
    // weights keep working.
    const size_t est = (size_t)N * K * sizeof(ggml_fp16_t);   // resident weight bytes (M-independent)
    auto resident_admits = [&]() -> bool {
        if (ctx->dev_resident_full) return false;
        if (ctx->cache_budget && ctx->resident_bytes + est > ctx->cache_budget) {
            rk_f16_stop(ctx, "the %zuMB resident-weight budget would not hold the next %zuMB weight",
                        ctx->cache_budget >> 20, est >> 20);
            return false;                     // over budget -> per-call path (frees per call)
        }
        // Runtime OOM guard (no swap): if free RAM has fallen to the reserve floor, stop making
        // weights resident and stream the rest. The static byte budget is sized from init-time
        // MemAvailable, which counts the not-yet-faulted (reclaimable) GGUF pages as free -- but an
        // F16 resident tile DUPLICATES its still-mapped GGUF weight, so a model that does not fit
        // ~2x can approach the ceiling before the byte budget trips. This latch stops it first.
        if (const size_t floor_b = rk_resident_floor(ctx, src0)) {
            const size_t avail = rocket_meminfo_bytes("MemAvailable");
            if (avail && avail < floor_b) {
                ctx->dev_resident_full = true;   // latch: the rest streams (per-call mt)
                rk_f16_stop(ctx, "MemAvailable %zuMB fell below the %zuMB reserve floor",
                            avail >> 20, floor_b >> 20);
                if (rocket_debug_on())
                    GGML_LOG_DEBUG("[prepack] MemAvailable %zuMB < floor %zuMB at resident=%zuMB"
                            " -> streaming remaining weights\n",
                            avail >> 20, floor_b >> 20, ctx->resident_bytes >> 20);
                return false;
            }
        }
        return true;
    };
    // Build (pack + cache + madvise) an admitted weight, planning its tile layout at pack_m.
    // Returns the weight, or nullptr if the NPU's 32-bit IOVA window is full, in which case the
    // caller streams this weight. Packs from b_src (fp16 [N,K]) -- src0->data for an F16 weight
    // (zero-copy), or a transient dequant buffer for a quantized one (ROCKET_QUANT_RESIDENT). The
    // resident BO becomes the only persistent fp16 copy, so the dequant buffer can be freed after.
    auto build_resident = [&](int pack_m, const ggml_fp16_t * b_src,
                              int pow2, bool prescaled) -> rocket_weights * {
        rocket_weights * nw = rocket_weights_pack(ctx->dev, pack_m, K, N,
                                reinterpret_cast<const _Float16 *>(b_src));
        if (!nw) {                            // IOVA/alloc exhausted: latch + stream the rest
            ctx->dev_resident_full = true;
            rk_f16_stop(ctx, "the NPU IOVA window filled (raise ROCKET_N_THREADS for more fds)");
            if (rocket_debug_on())
                GGML_LOG_DEBUG("[prepack] IOVA window full at resident=%zuMB -> streaming remaining weights\n",
                        ctx->resident_bytes >> 20);
            return nullptr;
        }
        // nw holds NPU BOs; free it if the cache insert (rehash / key copy) throws
        // before the map takes ownership. Dismissed once the insert has succeeded.
        rocketraii::scope_guard nw_guard([&] { rocket_weights_free(ctx->dev, nw); });
        ctx->wcache[key] = { nw, pack_m, K, N, est, pow2, prescaled };
        nw_guard.dismiss();
        ctx->resident_bytes += est;
        rk_f16_mark_resident(ctx, key);

        // The tiled copy is now resident, so reclaim the row-major source.
        // PREFILL-ONLY -- breaks CPU decode (see rocket_prepack_madvise_on). The compute
        // below reads the resident BO, never src0->data, so dropping it here is safe.
        if (rocket_prepack_madvise_on()) {
            const size_t dropped = rocket_madvise_dontneed(src0->data, ggml_nbytes(src0));
            ctx->madvised_bytes += dropped;
            if (rocket_debug_on())
                GGML_LOG_DEBUG("[madvise] -%-24s %4zuMB dropped (reclaimed %zuMB, resident BOs %zuMB)\n",
                        key.c_str(), dropped >> 20, ctx->madvised_bytes >> 20,
                        ctx->resident_bytes >> 20);
        }
        return nw;
    };

    // Reuse the resident weight ACROSS M: the scatter layout is M-independent for M>=MAX_TILE,
    // so the cache keys on the weight name/K/N only (NOT the padded M) — a weight packed at one
    // prefill length serves any other M>=MAX_TILE with no re-pack. A weight is made resident only
    // when first seen at a reuse-worthy M (>= max_tile); a small one-shot M (a short-prompt
    // prefill) streams via the per-call mt path instead, so there is no wasted resident pack and
    // no re-pack thrash on mixed-length workloads — a later big prefill makes it resident on its
    // first >= max_tile call, and a smaller M against an already-resident weight returns -2 and
    // streams (leaving the resident weight intact for the big prefills).
    //
    // An op that declares an accumulator below F16 needs the copy packed under the power-of-two
    // pre-scale (rocket_weight_to_fp16_pow2). A copy packed without it is re-packed under it,
    // as a shape change is, and from then on serves every op: the pre-scale is folded back at
    // the unpack whoever reads it.
    const int  max_tile = rocket_hw_current()->max_tile;
    const bool prescale = rocket_op_prescale(dst);
    int        w_pow2   = 0;                  // the resident copy holds the weight * 2^-w_pow2
    rocket_weights * w = nullptr;
    auto it = ctx->wcache.find(key);
    if (it != ctx->wcache.end()) {
        if (it->second.K == K && it->second.N == N && (!prescale || it->second.prescaled)) {
            w      = it->second.w;
            w_pow2 = it->second.pow2;
        } else {                              // different shape, or not pre-scaled: re-pack
            rocket_ctx * dev = ctx->dev;
            rk_cache_evict(ctx->wcache, it, ctx->resident_bytes,
                           [dev](rocket_weight_entry & e) { rocket_weights_free(dev, e.w); });
            rk_f16_mark_evicted(ctx, 1);
        }
    }
    if (!w) {
        // Streamed, whatever the reason: this weight is not resident, and the ledger's job is
        // to say so. A small one-shot M is the one reason that is not a capacity decline, so it
        // does not latch a stop reason -- and if the weight is later seen at M >= max_tile it
        // goes resident and leaves the streamed set.
        if (Mp < max_tile || !resident_admits()) { rk_f16_mark_streamed(ctx, key); return -1; }
        const ggml_fp16_t * b_src;
        std::vector<ggml_fp16_t> b_dq;                    // transient dequant buffer (quant only)
        int pow2 = 0;
        if (prescale) {
            // Decoded once under the pre-scale, F16 included, so the resident copy is bounded
            // below 1 and the op's every fp16 intermediate by K.
            b_dq.resize((size_t)N * K);
            if (!rocket_weight_to_fp16_pow2(src0->data, src0->type, N, K, b_dq.data(), &pow2)) {
                rk_f16_mark_streamed(ctx, key);
                return -1;                                // undecodable type -> caller falls back
            }
            b_src = b_dq.data();
        } else if (ggml_is_quantized(src0->type)) {
            // ROCKET_QUANT_RESIDENT: dequant the quantized weight to fp16 ONCE here (cache
            // miss). rocket_weights_pack copies it into the resident BOs, after which b_dq is
            // freed -- so prefill pays neither the per-call dequant nor the per-call packB the
            // streaming path pays every micro-batch.
            b_dq.resize((size_t)N * K);
            if (!rocket_weight_to_fp16(src0->data, src0->type, N, K, b_dq.data())) {
                rk_f16_mark_streamed(ctx, key);
                return -1;                                // undecodable type -> caller falls back
            }
            b_src = b_dq.data();
        } else {
            b_src = (const ggml_fp16_t *)src0->data;      // F16 zero-copy (the original path)
        }
        if (!(w = build_resident(Mp, b_src, pow2, prescale))) {   // IOVA window full -> streams
            rk_f16_mark_streamed(ctx, key);
            return -1;
        }
        w_pow2 = pow2;
    }

    // Reused context scratch (see rk_scratch); A16's pad rows are cleared by the packer.
    float       * scales = rk_scratch(ctx->scratch_scales, (size_t)M);
    ggml_fp16_t * A16    = rk_fp16_act(ctx, src1, M, Mp, K, scales);
    rk_fold_pow2(scales, M, w_pow2);

    // The driver writes dst itself, each element unscaled as it is read out of the NPU's cube. A
    // failed call can leave dst partly written; every route the caller falls back to rewrites it.
    const rocket_f32_dst out = { (float *)dst->data, N, (size_t)N };
    int rc = rocket_matmul_fp16_prepacked_f32(ctx->dev, Mp, K, N,
                reinterpret_cast<const _Float16 *>(A16), &out, 1, (int)M, scales, w);
    rk_breaker_note(ctx->brk_f16res, rc, "fp16 resident");

    if (rc != 0) {
        // rc == -2: this compute M is smaller than the canonical resident tiling (a short-prompt
        // prefill) -> stream it via the per-call mt path; expected, debug-only, and the resident
        // weight stays put for the big prefills. Any other rc is a real driver failure (e.g. a
        // cold-start fence-wait timeout) -> warn once, since the path self-heals via mt.
        if (rc == -2) {
            if (rocket_debug_on())
                GGML_LOG_DEBUG("[prepack] w=%s M=%d below resident tiling -> mt path\n", key.c_str(), M);
        } else {
            static std::atomic<bool> warned{false};
            if (!warned.exchange(true) || rocket_debug_on()) {
                GGML_LOG_WARN("[PREPACK-FAIL] w=%s M=%d K=%d N=%d rc=%d -> mt fallback\n",
                        key.c_str(), M, K, N, rc);
            }
        }
        return -1;
    }

#ifdef ROCKET_DIAGNOSTICS
    // ROCKET_AB=1: recompute the SAME (scaled A16, F16 weights) via the mt path
    // in-context and compare to the prepacked result, to see if the prepacked
    // driver call diverges from the validated mt call on real inputs. F16-only:
    // a quantized resident weight (ROCKET_QUANT_RESIDENT) has no fp16 src0->data to
    // re-pack from (the dequant buffer was freed after the resident pack).
    if (getenv("ROCKET_AB") && !ggml_is_quantized(src0->type) && w_pow2 == 0) {
        std::vector<ggml_fp16_t> Cmt((size_t)Mp * N), Cpp((size_t)Mp * N);
        ggml_fp16_t * C16 = Cpp.data();
        rocket_matmul_fp16_prepacked(ctx->dev, Mp, K, N, reinterpret_cast<const _Float16 *>(A16),
                                     reinterpret_cast<_Float16 *>(C16), w);
        rocket_matmul_fp16_mt(Mp, (int)K, (int)N,
            reinterpret_cast<const _Float16 *>(A16),
            reinterpret_cast<const _Float16 *>(src0->data),
            reinterpret_cast<_Float16 *>(Cmt.data()), ctx->n_threads);
        double md = 0;
        for (int64_t i = 0; i < (int64_t)M * N; i++) {
            // DECODE fp16 -> fp32 before diffing (ggml_fp16_t is uint16_t; a raw
            // integer cast diffs bit patterns, not values -- that was a metric bug).
            double d = fabs((double)ggml_fp16_to_fp32(C16[i]) - (double)ggml_fp16_to_fp32(Cmt[i]));
            if (d > md) md = d;
        }
        GGML_LOG_DEBUG("[AB] M=%d K=%d N=%d prepacked-vs-mt max_abs(scaled)=%.5f\n",
                (int)M, (int)K, (int)N, md);

        // ROCKET_DUMP=1: on the FIRST badly-diverging op, write the EXACT inputs
        // (scaled A16, F16 weights) + both outputs so we can replay this precise call
        // standalone (the driver's replay harness) and learn whether the garbage is
        // data-specific or live-process-state-specific. Created via mkstemp under
        // $TMPDIR (default /tmp): a unique, O_EXCL, mode-0600 file, so a hostile symlink
        // or a predictable name can't redirect or expose the model data.
        static bool dumped = false;
        if (!dumped && md > 100.0 && getenv("ROCKET_DUMP")) {
            const char * tmpdir = getenv("TMPDIR");
            if (!tmpdir || !*tmpdir) tmpdir = "/tmp";
            char path[512];
            snprintf(path, sizeof(path), "%s/rk_dump_XXXXXX", tmpdir);
            int dfd = mkstemp(path);   // O_CREAT|O_EXCL, mode 0600, unique name
            FILE * f = (dfd >= 0) ? fdopen(dfd, "wb") : nullptr;
            if (f) {
                int hdr[4] = { (int)M, (int)K, (int)N, Mp };
                fwrite(hdr, sizeof(int), 4, f);
                fwrite(A16,         sizeof(ggml_fp16_t), (size_t)Mp * K, f);
                fwrite(src0->data,  sizeof(ggml_fp16_t), (size_t)N  * K, f);
                fwrite(C16,         sizeof(ggml_fp16_t), (size_t)Mp * N, f);  // in-context prepacked
                fwrite(Cmt.data(),  sizeof(ggml_fp16_t), (size_t)Mp * N, f);  // in-context mt
                fclose(f);
                GGML_LOG_DEBUG("[DUMP] wrote %s M=%d K=%d N=%d Mp=%d md=%.1f\n",
                        path, (int)M, (int)K, (int)N, Mp, md);
                dumped = true;
            } else if (dfd >= 0) {
                close(dfd);
            }
        }
    }
#endif // ROCKET_DIAGNOSTICS
    return 0;
}

// ===========================================================================
// Matmul dispatch (path selection) and node fusion
// ===========================================================================
// Per-op diagnostics, run after the NPU has produced dst (so every NPU/driver
// side effect has already happened). Order matters: trace + verify must read the
// NPU result BEFORE CPU_FORWARD overwrites it with the reference.
static void rocket_mul_mat_post(ggml_backend_rocket_context * ctx, ggml_tensor * dst,
                                const char * path) {
    ctx->route_ops[path]++;
#ifdef ROCKET_DIAGNOSTICS
    if (rocket_trace_on())       rocket_trace(dst, path);
    if (rocket_verify_on())      rocket_verify(dst);
    if (rocket_cpu_forward_on()) rocket_cpu_matmul(dst);
#else
    (void)dst; (void)path;
#endif
}

static void ggml_backend_rocket_mul_mat(ggml_backend_rocket_context * ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];   // weights -> B[N,K]
    const ggml_tensor * src1 = dst->src[1];   // input   -> A[M,K]

    const int64_t K  = src0->ne[0];
    const int64_t N  = src0->ne[1];
    const int64_t M  = src1->ne[1];

    // One-time hint, where residency is off: a streamed quantized weight is dequantized on every
    // micro-batch. Residency is an opt-in because it trades RAM for speed, so the line names the cost
    // and the budget form beside the gain. Over six dense Q4_K_M models of 2-9 B,
    // ROCKET_QUANT_RESIDENT=auto at the default -ub reads 1.40-1.57x the streamed default at pp512 and
    // its fp16 copy is 2.4-2.8x the file. -b 2048 -ub 2048 without residency reads 1.08-1.33x on nine
    // models of 2-27 B and 0.93x on the 0.8B, and costs no residency RAM [HW sweep 2026-11-29/30, RK1,
    // SPLL programmed, llama.cpp b11539].
    if (ggml_is_quantized(src0->type) && M < 2048 && !rocket_quant_resident_on()) {
        static std::atomic<bool> ub_hinted{false};
        if (!ub_hinted.exchange(true)) {
            // Emitted on the rocket_log channel (not GGML_LOG_*) so ROCKET_LOG_STDERR
            // can surface it even when the host silences ggml (e.g. llama-bench).
            ROCKET_LOGI("[rocket] quantized weights are streamed: dequantized on every micro-batch, "
                        "with no RAM beyond the file. ROCKET_QUANT_RESIDENT=auto holds an fp16 copy of "
                        "them instead, 1.4-1.6x the prefill at 2-9 B for about 2.4-2.8x a Q4_K_M file "
                        "in RAM. ROCKET_QUANT_RESIDENT=<MB> caps that copy where other processes need "
                        "the RAM. Without it, -b 2048 -ub 2048 amortizes the dequant (1.1-1.3x at "
                        "2-27 B, a loss at 0.8 B)\n");
        }
    }

    // Dedicated bf16 fp32-output datapath, selected by ROCKET_BF16=1: packs
    // activations as bf16 with NO scaling and reads fp32 out directly (bf16's
    // fp32-range exponent makes the per-row amax-scan/scale unnecessary), so it is
    // token-identical to the reference at fp32 accumulate range. 2D src1 only. With
    // ROCKET_BF16 unset -- and for batched src1, or on a decline here -- bf16 weights
    // fall through to the fp16 streaming route below, which decodes bf16 to fp16 like
    // an F32 or quantized weight.
    if (ctx->bf16_mode < 0) ctx->bf16_mode = rocket_knob_int("ROCKET_BF16", 0);
    if (ctx->bf16_mode
        && !ggml_is_quantized(src0->type)   // quantized weights take the fp16 dequant path
        && src0->ne[2] == 1 && src0->ne[3] == 1
        && src1->ne[2] == 1 && src1->ne[3] == 1) {
        if (ggml_backend_rocket_mul_mat_bf16(ctx, dst, (int)M, (int)K, (int)N) == 0) {
            rocket_mul_mat_post(ctx, dst, "bf16");
            return;
        }
        // Declined (device open failed / unsupported shape): fall through to the fp16
        // streaming route, which decodes the bf16 weight to fp16.
    }

    // int8 W8A8 path, opt-in via ROCKET_INT8=1. Routes a plain 2D
    // static-weight GEMM through quantize -> one-shot int8 NPU matmul -> dequantize,
    // bypassing the fp16 prepacked/streaming machinery. Requires N%32 (int8 weight
    // k-group, stricter than fp16's N%16) and 2D shapes; anything else falls through
    // to the fp16 path below. Correctness-first bring-up (re-quants weights per call);
    // ROCKET_VERIFY=1 reports the per-op W8A8-vs-fp32 error (high max_rel localizes
    // the activation-outlier layers the Hadamard rotation must fix).
    if (ctx->int8_mode     < 0) ctx->int8_mode     = rocket_knob_int("ROCKET_INT8", 0);
    if (ctx->int8_resident < 0) ctx->int8_resident = rocket_knob_int("ROCKET_INT8_RESIDENT", 0);
    // N%32 (int8 weight k-group) and K%32 (driver's int8 K-group) are the int8
    // shape contract. supports_op already gates K%32 for offloaded ops, but the
    // dispatch self-guards so a direct/edge caller can't reach rocket_matmul_int8
    // with K%32!=0 (the bf16 branch self-guards via rocket_matmul_plan_bf16).
    if (ctx->int8_mode
        && !ggml_is_quantized(src0->type)   // quantized weights take the fp16 dequant path
        && (N % 32 == 0) && (K % 32 == 0)
        && src0->ne[2] == 1 && src0->ne[3] == 1
        && src1->ne[2] == 1 && src1->ne[3] == 1) {
        // ROCKET_INT8_RESIDENT=1 routes through the resident-weight path;
        // otherwise the one-shot per-call path. Either returning 0 means done; <0
        // falls through to the fp16 path below (the un-resident weight's F16 source
        // is intact -- madvise only drops sources of weights that went resident).
        // On the RK3576 the W8A8 route is a different one — int8 out through a per-column
        // requant, not int32 out — so the branch is chosen off the DETECTED PART, not off
        // a knob. A mis-selected branch here is a REFUSAL and not a wrong surface: the
        // RK3588 generators refuse on this part by construction and the RK3576 entries
        // refuse there, which is the one place this port is protected by the library
        // rather than by review.
        const int r8 = rocket_rk3576_selected()
            ? ggml_backend_rocket_mul_mat_rk3576(ctx, dst, (int)M, (int)K, (int)N)
            : (ctx->int8_resident
                ? ggml_backend_rocket_mul_mat_int8_resident(ctx, dst, (int)M, (int)K, (int)N)
                : ggml_backend_rocket_mul_mat_int8(ctx, dst, (int)M, (int)K, (int)N));
        if (r8 == 0) {
            rocket_mul_mat_post(ctx, dst, rocket_rk3576_selected() ? "i8-76"
                                     : (ctx->int8_resident ? "int8r" : "int8"));
            return;
        }
    }

    // int4 W4A4 path, opt-in via ROCKET_INT4=1. The int4 sibling of the int8 block:
    // quantize -> native int4xint4->int16 NPU matmul -> dequantize. int4's weight
    // k-group is 64 (stricter than int8's N%32); K%32 as int8. Quantized src0 takes
    // the fp16 dequant path. A RAM/bandwidth play, not MAC-bound; W4A4 is a
    // hard quality regime, so it leans on ROCKET_INT4_HADAMARD + group-wise scales.
    if (ctx->int4_mode     < 0) ctx->int4_mode     = rocket_knob_int("ROCKET_INT4", 0);
    if (ctx->int4_resident < 0) ctx->int4_resident = rocket_knob_int("ROCKET_INT4_RESIDENT", 0);
    if (ctx->int4_mode
        && !ggml_is_quantized(src0->type)   // quantized weights take the fp16 dequant path
        && (N % 64 == 0) && (K % 32 == 0)
        && src0->ne[2] == 1 && src0->ne[3] == 1
        && src1->ne[2] == 1 && src1->ne[3] == 1) {
        // Resident int4 first (group-wise weights held in NPU nibble BOs, ~1/4 RAM, no
        // per-call weight scatter); on a miss (per-channel / over budget / IOVA full)
        // fall through to the one-shot int4 path.
        if (ctx->int4_resident
            && ggml_backend_rocket_mul_mat_int4_resident(ctx, dst, (int)M, (int)K, (int)N) == 0) {
            rocket_mul_mat_post(ctx, dst, "int4r");
            return;
        }
        if (ggml_backend_rocket_mul_mat_int4(ctx, dst, (int)M, (int)K, (int)N) == 0) {
            rocket_mul_mat_post(ctx, dst, "int4");
            return;
        }
    }

    // Resident dequant cache for quantized GGUF weights, opt-in via ROCKET_QUANT_RESIDENT=1.
    // A quantized weight is dequantized to fp16 ONCE and scattered into resident NPU BOs
    // (reusing the F16 prepacked path), so prefill pays neither the per-microbatch dequant
    // NOR the per-call packB -- lifting quant prefill from ~0.64x toward F16 parity and fixing
    // the -ub 512 / short-follow-up cases the -ub 2048 amortization can't. Routed for all K
    // (the point is to stop re-dequanting deep-K FFN weights too), 2D static shapes only; on a
    // miss (M below the resident tiling, IOVA window full, over cache_budget) the prepacked call
    // returns <0 and execution falls through to the per-call dequant->fp16 streaming path
    // below -- so an un-resident weight stays correct, just at the streaming cost.
    if (rocket_quant_resident_on()
        && ggml_is_quantized(src0->type)
        && src0->ne[2] == 1 && src0->ne[3] == 1
        && src1->ne[2] == 1 && src1->ne[3] == 1
        && ggml_backend_rocket_mul_mat_prepacked(ctx, dst, (int)M, (int)K, (int)N) == 0) {
        rocket_mul_mat_post(ctx, dst, "prepacked-q");
        return;
    }

    // Fast path: static F16 weight, plain 2D (no batch broadcast). Pack once,
    // reuse across forward passes. Falls through to the per-call path on a miss: the
    // streaming context (rocket_matmul_fp16_stream) first, rocket_matmul_fp16_mt when
    // ROCKET_NO_STREAM is set or the stream fails. ROCKET_NO_PREPACK=1 disables the fast
    // path entirely, so the per-call path takes every op.
    //
    // Prepacked is CORRECT for all K. Coherence rests on two choices that close the
    // cache-aliasing class: the cache keys on the weight NAME [rocket_weight_key], not
    // src0->data (ggml-backend-sched copies weights into pooled, address-reused buffers,
    // so one address backs many logical weights); and supports_buft=is_host stops sched
    // copying weights at all. Address-keying would serve the wrong resident weight --
    // correct matmul math on the wrong weights.
    //
    // The K<=2048 cutoff is a PERF choice, NOT a correctness one: pack-once pays when a
    // weight is reused across forward passes -- whisper's repeated encoder passes (K<=2048),
    // OR a multi-micro-batch / repeated LLM prefill (any K) once residency is enabled. A
    // single-micro-batch one-shot prefill uses each weight once, so there the mt path -- which
    // frees its BOs per call rather than holding them resident -- is just as fast and avoids
    // the resident-BO footprint. So all-K residency is opt-in:
    //   ROCKET_F16_RESIDENT=auto|N|1 -- the production knob: budget-managed, decode-safe (no
    //     madvise), sized from free RAM (see rocket_f16_resident_on / ggml_backend_rocket_init).
    //   ROCKET_FORCE_PREPACK=1       -- the diagnostic force (default 2GB budget unless
    //     ROCKET_CACHE_MB set; +prefill-only ROCKET_PREPACK_MADVISE). Both HW-validated coherent.
    // This is the per-node resident path; a fusable group (QKV / gate-up) under
    // ROCKET_F16_RESIDENT instead goes to ggml_backend_rocket_mul_mat_group_resident (one
    // resident combined-N weight = residency + fusion stacked). ROCKET_FORCE_PREPACK disables
    // fusion, so it residents every weight here individually.
    static const int no_prepack    = rocket_knob_int("ROCKET_NO_PREPACK", 0);
    static const int force_prepack = rocket_knob_int("ROCKET_FORCE_PREPACK", 0);
    const bool cacheable = !no_prepack
        && (K <= 2048 || force_prepack || rocket_f16_resident_on())
        && (src0->type == GGML_TYPE_F16)
        && src0->op == GGML_OP_NONE
        && src0->ne[2] == 1 && src0->ne[3] == 1
        && src1->ne[2] == 1 && src1->ne[3] == 1;
    if (cacheable &&
        ggml_backend_rocket_mul_mat_prepacked(ctx, dst, (int)M, (int)K, (int)N) == 0) {
        rocket_mul_mat_post(ctx, dst, "prepacked");
        return;
    }

    const int64_t ne02 = src0->ne[2], ne03 = src0->ne[3];
    const int64_t ne12 = src1->ne[2], ne13 = src1->ne[3];
    const size_t  nb02 = src0->nb[2], nb03 = src0->nb[3];
    const size_t  nb12 = src1->nb[2], nb13 = src1->nb[3];
    const size_t  nb2  = dst->nb[2],  nb3  = dst->nb[3];

    // broadcast ratios (src0/weights broadcast over src1/input batch dims)
    const int64_t r2 = ne12 / ne02;
    const int64_t r3 = ne13 / ne03;

    const int64_t Mp = rocket_pad_m((int)M);   // pad rows to a multiple of 4
    // All reused context scratch (see rk_scratch). A16's pad rows are cleared per call by
    // rk_fp16_act; C16 and B16 are fully written before they are read.
    float       * scales = rk_scratch(ctx->scratch_scales, (size_t)M);   // per-row activation scale
    // An op declaring an accumulator below F16 takes every weight through the power-of-two
    // pre-scale, F16 included (see rocket_weight_to_fp16_pow2), so it never reads one zero-copy.
    const bool prescale = rocket_op_prescale(dst);
    const bool b_is_f16 = (src0->type == GGML_TYPE_F16) && !prescale;
    ggml_fp16_t * B16 = nullptr;             // used when weights are F32 / BF16 / quantized;
                                             // allocated at the point of use below, so a run
                                             // whose weights are all dequant-cached never
                                             // grows the [N,K] scratch at all

    for (int64_t i3 = 0; i3 < ne13; i3++) {
        for (int64_t i2 = 0; i2 < ne12; i2++) {
            const char * A_src = (const char *)src1->data + i3 * nb13 + i2 * nb12;
            const char * B_src = (const char *)src0->data + (i3 / r3) * nb03 + (i2 / r2) * nb02;
            char       * C_dst = (char *)dst->data + i3 * nb3 + i2 * nb2;

            // A (input, F32) -> per-row scaled fp16 [Mp,K] (pad rows M..Mp-1 cleared)
            ggml_fp16_t * A16 = (ne12 == 1 && ne13 == 1)
                ? rk_fp16_act(ctx, src1, M, (int)Mp, K, scales)
                : rk_fp16_act_slice(ctx, (const float *)A_src, M, Mp, K, scales);

            // B (weights) -> fp16 [N,K]. F16 is zero-copy; F32 / BF16 / quantized
            // (Q8_0 / Q4_K / ...) are dequantized transiently into B16 -- the
            // dequant-into-fp16 path, so a compact quantized GGUF prefills on the NPU
            // with no whole-model F16 intermediate. rocket_weight_to_fp16 never
            // reinterprets a bf16/quant payload as f32 (over-read); supports_op already
            // gated the decodable types, so a false return here is a defensive CPU
            // fallback rather than the expected path.
            const ggml_fp16_t * Bp;
            int w_pow2 = 0;                       // Bp holds this slice's weight * 2^-w_pow2
            if (b_is_f16) {
                Bp = (const ggml_fp16_t *)B_src;
            } else {
                // Held dequantized form if this weight is cached (ROCKET_DEQUANT_CACHE_MB, the
                // -ub mechanism control): the dequant then runs once per weight instead of per
                // micro-batch, and everything downstream -- pack, submit, placement -- is the
                // unchanged streaming path. Batched weights (ne02/ne03 > 1) never cache: the
                // key is the tensor NAME and one name spans every slice. Otherwise dequant
                // transiently into the reused scratch, timed into its own ROCKET_MM_PROFILE
                // bucket (see rocket_convprof_add_dequant): it is the dominant host cost here
                // and is invisible to every other profiler.
                const bool dq_op_ok = ctx->dq_cache_budget
                    && ne02 == 1 && ne03 == 1 && src0->op == GGML_OP_NONE;
                const std::string dqkey = dq_op_ok ? rocket_weight_key(src0) : std::string();
                auto dqit = dqkey.empty() ? ctx->dq_wcache.end() : ctx->dq_wcache.find(dqkey);
                // A held form decoded without the pre-scale cannot serve an op that needs it;
                // it is refilled under it, as a stale shape is.
                if (dqit != ctx->dq_wcache.end() && dqit->second.N == N && dqit->second.K == K
                    && (!prescale || dqit->second.prescaled)) {
                    ctx->dq_hit_calls++;
                    Bp     = dqit->second.B16.data();
                    w_pow2 = dqit->second.pow2;
                } else {
                    const bool wprof = rocket_convprof_on();
                    const double wt0 = wprof ? rocket_now_ms() : 0.0;
                    const size_t est = (size_t)N * K * sizeof(ggml_fp16_t);
                    const bool admit = !dqkey.empty()
                        && ctx->dq_resident_bytes + est <= ctx->dq_cache_budget;
                    ggml_fp16_t * Bdst;
                    rocket_dq_weight * held = nullptr;
                    if (admit) {
                        // Present-at-a-stale-shape: uncharge and drop before re-filling.
                        rk_cache_evict(ctx->dq_wcache, dqit, ctx->dq_resident_bytes,
                                       [](rocket_dq_weight &){});
                        rocket_dq_weight e;
                        e.B16.resize((size_t)N * K); e.N = (int)N; e.K = (int)K; e.bytes = est;
                        auto & slot = (ctx->dq_wcache[dqkey] = std::move(e));
                        ctx->dq_resident_bytes += est;
                        ctx->dq_fill_calls++;
                        Bdst = slot.B16.data();
                        held = &slot;
                    } else {
                        if (ctx->dq_cache_budget) ctx->dq_stream_calls++;
                        B16 = rk_scratch(ctx->scratch_B16, (size_t)N * K);
                        Bdst = B16;
                    }
                    const bool ok = prescale
                        ? rocket_weight_to_fp16_pow2(B_src, src0->type, N, K, Bdst, &w_pow2)
                        : rocket_weight_to_fp16(B_src, src0->type, N, K, Bdst);
                    if (wprof) rocket_convprof_add_dequant(rocket_now_ms() - wt0, (double)N * K);
                    if (ok && held) { held->pow2 = w_pow2; held->prescaled = prescale; }
                    if (ok) {
                        Bp = Bdst;
                    } else {
                        // Defensive path (supports_op gates the decodable types): drop the
                        // half-written cache entry so a later call cannot serve it.
                        if (admit) rk_cache_evict(ctx->dq_wcache, ctx->dq_wcache.find(dqkey),
                                                  ctx->dq_resident_bytes, [](rocket_dq_weight &){});
                        ctx->n_cpu_fallbacks++;
                        rocket_cpu_matmul_slice((const float *)A_src, (const void *)B_src,
                                                src0->type, (float *)C_dst, M, N, K);
                        continue;
                    }
                }
            }

            // dst[M,N] f32, undoing the per-row activation scale and the weight's pre-scale as
            // the result is read back. `scales` is rewritten by the next slice's pack, so the
            // fold is per slice.
            rk_fold_pow2(scales, M, w_pow2);
            bool tried_mt = false;
            const int rc = rk_fp16_gemm_f32(ctx, (int)Mp, (int)K, (int)N, A16, Bp, (float *)C_dst,
                                            M, scales, &tried_mt);
            if (rc != 0) {
                // Don't abort the process: degrade this slice to a correct CPU
                // matmul so llama.cpp/whisper.cpp keep running. Computed
                // from the original f32 inputs, so it ignores the scaled A16 above.
                // A slice the open breaker sent here directly was already announced.
                if (tried_mt)
                    GGML_LOG_ERROR("%s: rocket_matmul_fp16_mt failed (%d) for M=%lld K=%lld N=%lld"
                                   " -> CPU fallback for this slice\n",
                                   __func__, rc, (long long)M, (long long)K, (long long)N);
                ctx->n_cpu_fallbacks++;
                rocket_cpu_matmul_slice((const float *)A_src, (const void *)B_src,
                                        src0->type, (float *)C_dst, M, N, K);
                continue;
            }
        }
    }
    rocket_mul_mat_post(ctx, dst, "mt");
}

// ---------------------------------------------------------------------------
// Graph-level matmul fusion (Q/K/V, gate/up).
//
// Static-weight projections that share one activation source -- Q/K/V read the
// attention-norm output; gate/up read the FFN-norm output -- can be run as ONE
// matmul whose weights are concatenated along N, then the [M, sum(N)] output is
// split back into each projection's own dst. This collapses several NPU jobs +
// A-packs into one and grows N (better core utilization). It does NOT cut the
// weight-scatter bytes (the weights are distinct, each scattered once) -- that
// floor is hardware-mandatory. We do it at EXECUTION time (not via graph_optimize)
// so the graph and the scheduler's dst allocations are untouched: ggml-backend-
// sched hands graph_compute one rocket-only split at a time, with the shared
// activation as a constant split input, so we just bucket the split's MUL_MATs by
// src[1] and write each member's own dst -- no consumer rewiring, no hazards.
//
// A group follows its members' route. Streamed F16 weights (K > 2048 by default) are
// streaming-fused. Weights whose route is resident -- F16 at K <= 2048, F16 at any K under
// ROCKET_F16_RESIDENT, quantized under ROCKET_QUANT_RESIDENT -- are resident-fused under a
// composite per-group cache key (ggml_backend_rocket_mul_mat_group_resident). Streamed quantized
// weights are not fused (see rocket_node_fusable). ROCKET_NO_FUSE=1 disables for clean A/B.
// ---------------------------------------------------------------------------
static bool rocket_fuse_on(void) {
    static const int v = [] {
        // The fused path is fp16-only, so EVERY knob that selects a different precision has
        // to turn it off -- otherwise the group runner claims the fusable projections (Q/K/V,
        // gate/up) in fp16 and the selected precision reaches only the matmuls that happen not
        // to be in a group (o_proj, ffn_down, lm_head). That is not a slow run, it is a
        // MIS-DESCRIBED one: an "int4 run" whose RAM footprint and quality numbers are mostly
        // fp16's. int8 and int4 both route through the single-node dispatch; bf16 declines
        // inside the group runner instead, because its knob is read per context.
        //
        // ROCKET_F16_RESIDENT keeps fusion ON: the group runner routes each fusable group
        // through ggml_backend_rocket_mul_mat_group_resident (one resident combined-N weight),
        // which stacks residency's pack-B-once win with fusion's shared pack-A + single submit.
        // (ROCKET_FORCE_PREPACK -- the 2GB diagnostic -- still turns fusion off, staying on the
        // per-node resident path.) ROCKET_NO_FUSE=1 forces per-node for a clean A/B.
        return (   rocket_knob_int("ROCKET_NO_FUSE", 0)       == 0
                && rocket_knob_int("ROCKET_NO_STREAM", 0)     == 0   // fusion needs the stream path
                && rocket_knob_int("ROCKET_FORCE_PREPACK", 0) == 0   // prepacked fusion is deferred
                && rocket_knob_int("ROCKET_INT8", 0)          == 0
                && rocket_knob_int("ROCKET_INT4", 0)          == 0) ? 1 : 0;
    }();
    return v > 0;
}

// Does this weight take the resident fp16 route, so that its group fuses into one resident
// combined-N weight? A quantized weight does under ROCKET_QUANT_RESIDENT, an F16 one at K <= 2048
// or under ROCKET_F16_RESIDENT. The knobs are the per-node dispatch's own (see
// ggml_backend_rocket_mul_mat).
static bool rocket_weight_route_resident(const ggml_tensor * w) {
    static const int no_prepack = rocket_knob_int("ROCKET_NO_PREPACK", 0);
    if (ggml_is_quantized(w->type)) return rocket_quant_resident_on();
    return w->type == GGML_TYPE_F16 && (rocket_f16_resident_on() || (!no_prepack && w->ne[0] <= 2048));
}

// A MUL_MAT we can fold into one combined-N matmul: a static 2D-weight GEMM we already offload,
// F16, or quantized on the resident route. Mirrors the supports_op check; the shared-src1
// grouping below pairs these up. F32 weights are excluded (the fused driver entries take
// _Float16), and so is an op that needs the weight pre-scale, which no fused path applies.
//
// A streamed quantized weight is NOT fused: a quant-aware streaming-fused path (per-member
// dequant into fp16 scratch, shared activation pack) was a consistent ~2.8% net LOSS on
// quant pp2048 [HW sweep 2026-06-30, Qwen3.5-9B-Q4_K/Q8_0, interleaved clock-fair, before the
// dequant's NEON conversion]. Its members share the activation's conversion through rk_fp16_act.
static bool rocket_node_fusable(const ggml_tensor * op) {
    if (op->op != GGML_OP_MUL_MAT) return false;
    const ggml_tensor * a = op->src[0];   // weights
    const ggml_tensor * b = op->src[1];   // input (the shared activation)
    const int64_t K = a->ne[0], N = a->ne[1], M = b->ne[1];
    return a->op == GGML_OP_NONE
        && (a->type == GGML_TYPE_F16
            || (ggml_is_quantized(a->type) && rocket_quant_resident_on() && !rocket_op_prescale(op)))
        && b->type == GGML_TYPE_F32
        && op->type == GGML_TYPE_F32
        && ggml_is_contiguous(a) && ggml_is_contiguous(b) && ggml_is_contiguous(op)
        && a->ne[0] == b->ne[0]
        && a->ne[2] == 1 && a->ne[3] == 1
        && b->ne[2] == 1 && b->ne[3] == 1
        && (K % 32 == 0) && (N % 16 == 0)
        && K >= 64 && N >= 64 && M >= rocket_min_m();
}
// May these two fusable ops, which read one src1, be one group? Their weights must take the same
// route: a group falls back as a unit, and only a streamed F16 weight has a streaming-fused path.
static bool rocket_nodes_fuse_together(const ggml_tensor * x, const ggml_tensor * y) {
    return rocket_weight_route_resident(x->src[0]) == rocket_weight_route_resident(y->src[0]);
}

// Resident-fused sibling (defined after this function); tried first when ROCKET_F16_RESIDENT
// is on, with the streaming-fused body below as the fallback.
static int ggml_backend_rocket_mul_mat_group_resident(ggml_backend_rocket_context * ctx,
                                                      ggml_tensor ** nodes, int ng);

// Run a group (>=2) of static-F16 MUL_MATs that share src1 as one fused matmul.
// Returns 0 on success (every member's dst written); <0 to tell the caller to run
// the members individually, which rewrites every dst. Members all
// share src1 => identical M and K; only N (src0->ne[1]) differs, which is exactly
// what we concatenate.
static int ggml_backend_rocket_mul_mat_group(ggml_backend_rocket_context * ctx,
                                             ggml_tensor ** nodes, int ng) {
    if (ng < 2 || ng > ROCKET_MAX_FUSE) return -1;

    // bf16 has no fused path yet -> decline so each member runs individually through
    // ggml_backend_rocket_mul_mat (the bf16 branch). Keeps ROCKET_BF16 all-bf16
    // without the caller needing ROCKET_NO_FUSE.
    if (ctx->bf16_mode < 0) ctx->bf16_mode = rocket_knob_int("ROCKET_BF16", 0);
    if (ctx->bf16_mode) return -1;

    // Resident-fused: pack the group into one resident combined-N weight (pack-once, reused
    // across micro-batches/prefills). On decline (small one-shot M, over budget, IOVA/floor
    // full) a group of F16 weights at K > 2048 falls through to the streaming-fused path below.
    // One with a quantized member, or at K <= 2048, runs its members one by one, as they ran
    // before they were a group.
    if (rocket_weight_route_resident(nodes[0]->src[0])) {
        if (ggml_backend_rocket_mul_mat_group_resident(ctx, nodes, ng) == 0) return 0;
        for (int i = 0; i < ng; i++)
            if (nodes[i]->src[0]->type != GGML_TYPE_F16 || nodes[i]->src[0]->ne[0] <= 2048) return -1;
    }

    // The streaming context drives the fused matmul; create it lazily (mirrors the
    // single-node path). On failure, fall back to per-node.
    if (ctx->stream_failed || !rk_breaker_allow(ctx->brk_stream)) return -1;
    if (!ctx->stream) {
        ctx->stream = rocket_stream_create(ctx->n_threads);
        if (!ctx->stream) { ctx->stream_failed = true; return -1; }
    }

    const ggml_tensor * src1 = nodes[0]->src[1];     // shared input A[M,K]
    const int64_t K  = src1->ne[0];
    const int64_t M  = src1->ne[1];
    const int     Mp = rocket_pad_m((int)M);

    // Pack the shared activation ONCE (per-row scaled fp16; pad rows cleared). Reused
    // context scratch -- the group's buffers are the largest this backend touches.
    float       * scales = rk_scratch(ctx->scratch_scales, (size_t)M);
    ggml_fp16_t * A16    = rk_fp16_act(ctx, src1, M, Mp, K, scales);

    // Lay out the group's weights along the combined N.
    const _Float16 * Bs[ROCKET_MAX_FUSE];
    int              Ns[ROCKET_MAX_FUSE];
    for (int i = 0; i < ng; i++) {
        const ggml_tensor * w = nodes[i]->src[0];
        Bs[i] = reinterpret_cast<const _Float16 *>(w->data);
        Ns[i] = (int)w->ne[1];
    }

    // The driver splits the combined [M, Ntot] output into each member's own dst (per-row
    // unscale), honouring each dst separately so its consumers see what they expect.
    rocket_f32_dst outs[ROCKET_MAX_FUSE];
    for (int i = 0; i < ng; i++) outs[i] = { (float *)nodes[i]->data, Ns[i], (size_t)Ns[i] };
    int rc = rocket_matmul_fp16_stream_f32(ctx->stream, Mp, (int)K, Bs, Ns, ng,
                reinterpret_cast<const _Float16 *>(A16), outs, ng, (int)M, scales);
    rk_breaker_note(ctx->brk_stream, rc, "fp16 stream");
    if (rc != 0) return rc;   // some dst bytes may be written; the caller recomputes every member
    for (int i = 0; i < ng; i++) rocket_mul_mat_post(ctx, nodes[i], "fused");
    return 0;
}

// Resident sibling of ggml_backend_rocket_mul_mat_group: pack a fusable group's weights
// ONCE into a single RESIDENT combined-N weight (Q|K|V or gate|up laid contiguously along
// N), cached under a COMPOSITE key (the members' stable names joined by '|'), and reuse it
// across every micro-batch / prefill. Combines the two independent levers: residency's
// pack-B-once (eliminates the per-call weight scatter) AND fusion's shared activation pack +
// single submit over the combined N. Engaged for members whose own route is resident
// (rocket_weight_route_resident); the group runner tries it first.
//
// The combined resident weight is BYTE-IDENTICAL to the streaming-fused layout: both scatter
// the concatenated [Ntot,K] weight into the driver's (N/16,K/32,16,32) tiles through the SAME
// segmented scatter (rocket_weights_pack_seg here, mm_pack_weights_seg inside the stream), so
// greedy output matches the streaming path. Neither materializes a host [Ntot,K] concat; the
// resident weight bytes equal the sum of the members' bytes, i.e. no extra RAM over
// residenting them individually.
//
// Returns 0 (all members' dst written) or <0 to fall back (which rewrites every dst): small
// one-shot M (< max_tile), over budget / IOVA full / MemAvailable floor, no stable weight
// identity, or a driver failure.
static int ggml_backend_rocket_mul_mat_group_resident(
        ggml_backend_rocket_context * ctx, ggml_tensor ** nodes, int ng) {
    if (ng < 1 || ng > ROCKET_MAX_FUSE) return -1;   // the segment arrays below are that wide
    if (ctx->dev_failed || !rk_breaker_allow(ctx->brk_f16res)) return -1;
    if (!ctx->dev) {
        ctx->dev = rocket_ctx_create(ctx->n_threads);
        if (!ctx->dev) { ctx->dev_failed = true; return -1; }
    }

    const ggml_tensor * src1 = nodes[0]->src[1];      // shared input A[M,K]
    const int64_t K  = src1->ne[0];
    const int64_t M  = src1->ne[1];
    const int     Mp = rocket_pad_m((int)M);

    // Composite key = the members' stable weight names joined by '|'. Any member without a
    // stable identity (empty key -- e.g. a ggml auto-name) makes the whole group uncacheable.
    std::string key;
    std::vector<std::string> member_keys;
    int64_t Ntot = 0;
    member_keys.reserve((size_t)ng);
    for (int i = 0; i < ng; i++) {
        std::string mk = rocket_weight_key(nodes[i]->src[0]);
        if (mk.empty()) return -1;
        if (i) key += '|';
        key += mk;
        member_keys.push_back(std::move(mk));
        Ntot += nodes[i]->src[0]->ne[1];
    }

    rocket_weights * w = nullptr;
    auto it = ctx->wcache.find(key);
    if (it != ctx->wcache.end()) {
        if (it->second.K == (int)K && it->second.N == (int)Ntot) {
            w = it->second.w;
        } else {                                      // composite shape drift: re-pack
            rocket_ctx * dev = ctx->dev;
            rk_cache_evict(ctx->wcache, it, ctx->resident_bytes,
                           [dev](rocket_weight_entry & e) { rocket_weights_free(dev, e.w); });
            for (const std::string & mk : member_keys) ctx->wcache_fused_members.erase(mk);
            rk_f16_mark_evicted(ctx, (long)member_keys.size());
        }
    }
    if (!w) {
        // A member already resident inside ANOTHER composite: packing it into this one would
        // hold it twice, permanently, so the group streams -- the per-node path's rule
        // (wcache_fused_members), and the ledger already counts that member as placed.
        for (const std::string & mk : member_keys)
            if (ctx->wcache_fused_members.count(mk)) return -1;
        // A member already resident on its OWN, from a split that ran it without its siblings.
        // Its standalone copy is dropped once the composite holds it (below), so its bytes do
        // not count against the composite's admission.
        size_t own_bytes = 0;
        for (const std::string & mk : member_keys) {
            auto own = ctx->wcache.find(mk);
            if (own != ctx->wcache.end()) own_bytes += own->second.bytes;
        }
        // Small one-shot M streams via the caller's streaming-fused fallback (no wasted
        // resident pack); mirrors the single-weight prepacked path's max_tile pivot.
        // Every decline below leaves the group's members STREAMED (the caller runs them through
        // the streaming-fused path, which never reaches the per-node resident route), so the
        // ledger is written here or those weights are invisible to it. Same three reasons and
        // the same names as build_resident, because it is the same policy.
        auto stream_members = [&]() {
            for (const std::string & mk : member_keys) rk_f16_mark_streamed(ctx, mk);
        };
        if (Mp < rocket_hw_current()->max_tile) { stream_members(); return -1; }
        // Budget / OOM-floor admission -- identical policy to build_resident (single path).
        if (ctx->dev_resident_full) { stream_members(); return -1; }
        const size_t est = (size_t)Ntot * K * sizeof(ggml_fp16_t);
        if (ctx->cache_budget && ctx->resident_bytes - own_bytes + est > ctx->cache_budget) {
            rk_f16_stop(ctx, "the %zuMB resident-weight budget would not hold the next %zuMB group",
                        ctx->cache_budget >> 20, est >> 20);
            stream_members(); return -1;
        }
        if (const size_t floor_b = rk_resident_floor(ctx, nodes[0]->src[0])) {
            const size_t avail = rocket_meminfo_bytes("MemAvailable");
            if (avail && avail < floor_b) {
                ctx->dev_resident_full = true;
                rk_f16_stop(ctx, "MemAvailable %zuMB fell below the %zuMB reserve floor",
                            avail >> 20, floor_b >> 20);
                stream_members(); return -1;
            }
        }
        // The driver scatters each member straight into its global-N slice of the resident
        // weight BO, so an F16 group needs NO host [Ntot,K] concat buffer: its members are
        // contiguous (rocket_node_fusable), which is what lets the pointers be handed over. A
        // quantized member is dequantized to fp16 ONCE here, into a buffer that lives until the
        // pack has copied it, as the per-node path's is.
        const _Float16 * Bs[ROCKET_MAX_FUSE];
        int              Ns[ROCKET_MAX_FUSE];
        std::vector<ggml_fp16_t> dq[ROCKET_MAX_FUSE];
        for (int i = 0; i < ng; i++) {
            const ggml_tensor * mw = nodes[i]->src[0];
            Ns[i] = (int)mw->ne[1];
            if (ggml_is_quantized(mw->type)) {
                dq[i].resize((size_t)Ns[i] * K);
                if (!rocket_weight_to_fp16(mw->data, mw->type, Ns[i], K, dq[i].data())) {
                    stream_members(); return -1;          // undecodable type -> per-node
                }
                Bs[i] = reinterpret_cast<const _Float16 *>(dq[i].data());
            } else {
                Bs[i] = reinterpret_cast<const _Float16 *>(mw->data);
            }
        }
        w = rocket_weights_pack_seg(ctx->dev, Mp, (int)K, (int)Ntot, Bs, Ns, ng);
        if (!w) {                                             // IOVA/alloc full -> stream the rest
            ctx->dev_resident_full = true;
            rk_f16_stop(ctx, "the NPU IOVA window filled (raise ROCKET_N_THREADS for more fds)");
            stream_members(); return -1;
        }
        rocketraii::scope_guard w_guard([&] { rocket_weights_free(ctx->dev, w); });
        ctx->wcache[key] = { w, Mp, (int)K, (int)Ntot, est };
        w_guard.dismiss();
        ctx->resident_bytes += est;
        // The per-node path's prefill-only release of each member's source (rocket_prepack_madvise_on).
        if (rocket_prepack_madvise_on())
            for (int i = 0; i < ng; i++)
                ctx->madvised_bytes += rocket_madvise_dontneed(nodes[i]->src[0]->data,
                                                              ggml_nbytes(nodes[i]->src[0]));
        // Drop the standalone copies the composite replaces. After the pack, not before it: a
        // pack that fails leaves them serving the per-node path.
        for (const std::string & mk : member_keys) {
            auto own = ctx->wcache.find(mk);
            if (own == ctx->wcache.end()) continue;
            rocket_ctx * dev = ctx->dev;
            rk_cache_evict(ctx->wcache, own, ctx->resident_bytes,
                           [dev](rocket_weight_entry & e) { rocket_weights_free(dev, e.w); });
            rk_f16_mark_evicted(ctx, 1);
        }
        // Claim the members: each is now resident inside this composite, so the per-node
        // prepacked path must not pack it a second time under its own name.
        for (const std::string & mk : member_keys) ctx->wcache_fused_members.insert(mk);
        for (const std::string & mk : member_keys) rk_f16_mark_resident(ctx, mk);
    }

    // One shared activation pack (per-row scaled fp16, pad rows cleared) + one combined
    // compute, out of reused context scratch (see rk_scratch).
    float       * scales = rk_scratch(ctx->scratch_scales, (size_t)M);
    ggml_fp16_t * A16    = rk_fp16_act(ctx, src1, M, Mp, K, scales);

    // The combined [M, Ntot] output, split into each member's own dst (per-row unscale).
    rocket_f32_dst outs[ROCKET_MAX_FUSE];
    for (int i = 0; i < ng; i++) {
        const int Ni = (int)nodes[i]->src[0]->ne[1];
        outs[i] = { (float *)nodes[i]->data, Ni, (size_t)Ni };
    }
    int rc = rocket_matmul_fp16_prepacked_f32(ctx->dev, Mp, (int)K, (int)Ntot,
                reinterpret_cast<const _Float16 *>(A16), outs, ng, (int)M, scales, w);
    rk_breaker_note(ctx->brk_f16res, rc, "fp16 resident");
    if (rc != 0) return -1;   // rc==-2 (M below resident tiling) or driver fail -> fall back
    for (int i = 0; i < ng; i++) rocket_mul_mat_post(ctx, nodes[i], "fused-resident");
    return 0;
}

// ===========================================================================
// Backend / device / registry vtables, op support, and graph compute
// ===========================================================================
// ---------------------------------------------------------------------------
// backend interface
// ---------------------------------------------------------------------------
static const char * ggml_backend_rocket_get_name(ggml_backend_t backend) {
    (void)backend; return "ROCKET";
}

static void ggml_backend_rocket_free(ggml_backend_t backend) {
    ggml_backend_rocket_context * ctx = (ggml_backend_rocket_context *)backend->context;
    if (ctx->stream) rocket_stream_free(ctx->stream);
    if (ctx->int8_fd >= 0) rocket_close(ctx->int8_fd);
    if (ctx->int4_fd >= 0) rocket_close(ctx->int4_fd);
    if (ctx->bf16_stream) rocket_bf16_stream_free(ctx->bf16_stream);
    if (ctx->bf16_fd >= 0) rocket_close(ctx->bf16_fd);
    if (ctx->fa_ctx) rocket_fa_ctx_free(ctx->fa_ctx);
    if (ctx->fa_fd   >= 0) rocket_close(ctx->fa_fd);
    if (ctx->dev) {
        for (auto & kv : ctx->wcache) rocket_weights_free(ctx->dev, kv.second.w);
        rocket_ctx_free(ctx->dev);
    }
    // The resident/streaming split of the native-quant MoE experts, stated rather than
    // left to be inferred: a partly-resident model is a partial win by design (admission
    // only, see rocket_moe_expert_resident), and a run that quietly ingested a third of
    // its experts should not look like a run that ingested all of them.
    if (ctx->moe_n_resident || !ctx->moe_streamed_keys.empty()) {
        const long streamed = (long)ctx->moe_streamed_keys.size();
        const long total    = ctx->moe_n_resident + streamed;
        // The denominator is the experts ACTUALLY EXERCISED (an expert the router never sent a
        // row to is never looked up), not the model's expert count -- and that is the right
        // denominator for this ratio: the dequant tax is paid per (op, expert-with-rows) and
        // costs a full [N,K] decode regardless of how many rows that expert got. So this
        // percentage is the fraction of the dequant actually removed, not a residency fraction.
        //
        // rocket_log, not GGML_LOG_*: llama-bench silences ggml, and this line is the one that
        // explains the number llama-bench just printed.
        const double res_pct = total ? 100.0 * (double)ctx->moe_n_resident / (double)total : 0.0;
        ROCKET_LOGI("[moe-int8] experts exercised: %ld resident on the NPU (%zuMB), %ld streamed "
                    "via dequant->fp16 -- %.0f%% of the per-micro-batch dequant removed\n",
                    ctx->moe_n_resident, ctx->moe_i8_resident_bytes >> 20, streamed, res_pct);
        // Under the default the streamed remainder is stacks the budget could not hold, taken only
        // where their experts get enough rows to win (rocket_moe_stream_rows). ROCKET_MOE=1 streams
        // at any row count, and there a short micro-batch is a loss: a streamed expert's dequant
        // does not shrink with its rows, so DeepSeek-V2-Lite half resident reads 0.77x the CPU at
        // pp128 (12 rows an expert) and 1.64x at pp512 (48) [HW sweep 2026-11-29].
        if (res_pct < 80.0 && rocket_moe_mode() == ROCKET_MOE_FORCED)
            ROCKET_LOGW("[moe-int8] only %.0f%% resident under ROCKET_MOE=1 -- a streamed expert's "
                        "dequant does not shrink with its row count, so a short micro-batch (under "
                        "~32 rows an expert) can run BELOW leaving the experts on the CPU. The "
                        "default placement streams an unreserved stack only from "
                        "ROCKET_MOE_STREAM_ROWS rows. Raise ROCKET_MOE_CACHE_MB if the RAM is "
                        "there.\n", res_pct);
        // What that residency cost, once: the price of admission to the route above. It is
        // paid inside the first prefill and it is minutes on a large MoE, so it is reported
        // next to the win rather than left to be discovered as a startup hang. It is also
        // paid PER CONTEXT, which is why a tool that builds a fresh context per measurement
        // (llama-bench does) pays it per row -- see the ingest note in the README.
        if (ctx->moe_ingest_ms + ctx->moe_pack_ms > 0)
            ROCKET_LOGI("[moe-int8] one-time ingest: %.1fs total (%.1fs GGUF->int8 decode, "
                        "%.1fs NPU-BO pack) for %ld experts = %.0fms each\n",
                        (ctx->moe_ingest_ms + ctx->moe_pack_ms) / 1000.0,
                        ctx->moe_ingest_ms / 1000.0, ctx->moe_pack_ms / 1000.0,
                        ctx->moe_n_resident,
                        ctx->moe_n_resident
                            ? (ctx->moe_ingest_ms + ctx->moe_pack_ms) / (double)ctx->moe_n_resident
                            : 0.0);
    }
    // The resident/streamed split of the fp16 residency route (ROCKET_F16_RESIDENT and its
    // quantized sibling ROCKET_QUANT_RESIDENT), on the same teardown path and at the same level
    // as the [moe-int8] line above and for the same reason. The route reports its BUDGET at
    // init and, until this line, nothing reported its OUTCOME: when the cache fills the
    // remaining weights stream, so a run that placed a tenth of its weights reads exactly like
    // a run that placed all of them and gained nothing -- both are a 1.00x row, and the
    // difference between them is the difference between "residency does not pay on this model"
    // and "residency did not happen". A benchmark row cannot tell those apart from the outside.
    //
    // The denominator is the weights OFFERED to the route, not the model's tensor count: a
    // matmul the backend never claimed (wrong type, below rocket_min_m, a shape the offload
    // refuses) was never a residency candidate and belongs in neither column.
    if (ctx->f16_n_resident || !ctx->f16_streamed_keys.empty()) {
        const long streamed = (long)ctx->f16_streamed_keys.size();
        const long total    = ctx->f16_n_resident + streamed;
        const double res_pct = total ? 100.0 * (double)ctx->f16_n_resident / (double)total : 0.0;
        // rocket_log, not GGML_LOG_*: llama-bench silences ggml without -v, which is what made
        // the existing GGML_LOG_DEBUG report unreadable from a bench row in the first place.
        ROCKET_LOGI("[f16-resident] weights offered to the resident route: %ld resident on the "
                    "NPU (%zuMB), %ld streamed via the per-call pack -- %.0f%% resident\n",
                    ctx->f16_n_resident, ctx->resident_bytes >> 20, streamed, res_pct);
        // Which of the three admission limits turned a weight away FIRST, with its numbers.
        // Each takes a different fix -- a larger budget, more free RAM, more worker fds -- and
        // the split above does not say which, so a partial run cannot be acted on without it.
        // "first declined", not "stopped": only the RAM floor and a full IOVA window latch. The
        // byte budget does not, so a smaller weight can still be admitted after it, which is why
        // the resident total above can exceed the figure here.
        if (!ctx->f16_stop_why.empty())
            ROCKET_LOGI("[f16-resident] admission first declined at %zuMB resident: %s\n",
                        ctx->f16_stop_resident >> 20, ctx->f16_stop_why.c_str());
        // A streamed weight is re-packed into NPU tiles on EVERY call (and a quantized one is
        // re-dequantized too), which is the whole cost residency exists to remove, so a
        // majority-streamed run is not a small shortfall -- it is most of the route missing.
        if (res_pct < 80.0)
            ROCKET_LOGW("[f16-resident] only %.0f%% resident -- a streamed weight pays a full "
                        "per-call pack (and a per-micro-batch dequant if the GGUF is quantized), "
                        "so this run measures the streaming path with a residency label on it. "
                        "Raise the budget (ROCKET_F16_RESIDENT / ROCKET_QUANT_RESIDENT take MB, "
                        "or 'auto') if the RAM is there.\n", res_pct);
        // Reported as CALLS, not weights: a weight with no stable name cannot be counted once,
        // which is the same reason it can never be cached. Silent unless it happened.
        if (ctx->f16_nokey_calls)
            ROCKET_LOGI("[f16-resident] %ld offloaded calls had no stable weight name and could "
                        "not be resident under any budget\n", ctx->f16_nokey_calls);
    }
    // The dequant-cache outcome (ROCKET_DEQUANT_CACHE_MB), on the same teardown path as the
    // residency splits above and for the same reason: an arm whose cache never engaged
    // produces the same rows and the same t/s as one it fully served, and only this line
    // tells them apart. "Skipped" counts the per-micro-batch dequants the control removed;
    // a nonzero still-streaming count means some calls re-dequanted every micro-batch (over
    // budget, or no stable weight name) and the arm did NOT isolate the dequant term.
    if (ctx->dq_cache_budget) {
        ROCKET_LOGI("[dq-cache] %zu weights held (%zuMB): %ld dequants skipped, %ld one-time "
                    "fills, %ld still-streaming calls\n",
                    ctx->dq_wcache.size(), ctx->dq_resident_bytes >> 20,
                    ctx->dq_hit_calls, ctx->dq_fill_calls, ctx->dq_stream_calls);
        if (ctx->dq_stream_calls)
            ROCKET_LOGW("[dq-cache] %ld calls re-dequanted per micro-batch -- this run does NOT "
                        "isolate the dequant term; raise ROCKET_DEQUANT_CACHE_MB\n",
                        ctx->dq_stream_calls);
    }
    if (ctx->i8_dev) {   // resident int8 weights hold BOs on the ctx fds -> free first
        for (auto & kv : ctx->i8_rwcache)   rocket_i8_weights_free(ctx->i8_dev, kv.second.w);
        rk_moe_preflight_dense_release(ctx->i8_resident_bytes);
        for (auto & kv : ctx->moe_i8_cache) rocket_i8_weights_free(ctx->i8_dev, kv.second.w);
        rocket_i8_ctx_free(ctx->i8_dev);
    }
    if (ctx->i4_dev) {   // resident int4 weights hold BOs on the ctx fds -> free first
        for (auto & kv : ctx->i4_rwcache) rocket_i4_weights_free(ctx->i4_dev, kv.second.w);
        rocket_i4_ctx_free(ctx->i4_dev);
    }
    if (ctx->rk76_fd >= 0) {   // rk3576 device weight cubes + any pooled transient BOs
        for (auto & kv : ctx->rk76_wcache)
            for (auto & q : kv.second.ch)
                if (q.wbo) { rocket_rk3576_wbo_free(ctx->rk76_fd, q.wbo); q.wbo = nullptr; }
        rocket_rk3576_bo_pool_drain(ctx->rk76_fd);
        rocket_close(ctx->rk76_fd);
    }
    // Last, once every resident BO above is freed: return this backend's claimed expert copies
    // to the residency ledger and drop its live count. Done first, a backend created in the
    // gap could clear and re-admit the ledger while these BOs still held their memory.
    rk_moe_preflight_close(ctx->moe_claims);
    delete ctx;
    delete backend;
}

// ---------------------------------------------------------------------------
// The FA handler's host walks, and how they are split.
//
// The gather and scatter around the on-NPU attention are not backend glue that overlaps
// the device: the handler runs on the dispatch thread while the ggml scheduler waits, so
// every millisecond in them is a millisecond of prefill wall. rk_fa_walk is the one place
// that decides whether a walk runs inline or fans out, so all five walks answer to a
// single knob, and ROCKET_FA_THREADS=1 is the loop that runs inline.
//
// The fan-out borrows the process-wide dequant pool rather than creating a second one.
// The two never overlap -- a graph's ops are computed one at a time on the calling thread,
// so a dequant fan-out has returned before an attention op starts -- and pool.run() is
// serialized anyway, so a caller that did overlap would take turns rather than
// oversubscribe. The pool's workers are already pinned to the big cluster, which is where
// this work has to land.
static int rocket_fa_walk_chunks(void) {
    const int want = rocket_fa_threads();
    if (want <= 1) return 1;
    const int have = rocket_get_dequant_pool().size();
    return want < have ? want : have;
}

// Run job over [0,n) as nc contiguous chunks. nc == 1 runs it inline on the calling
// thread, which is the serial walk with no pool touched and no thread state read.
template <typename F>
static inline void rk_fa_walk(int nc, int64_t n, F && job) {
    if (nc <= 1 || n <= 0) { job(0, n); return; }
    const int64_t per = (n + nc - 1) / nc;
    rocket_get_dequant_pool().run([&](int i) {
        const int64_t lo = (int64_t)i * per;
        if (lo >= n) return;                    // pool wider than nc, or n < nc
        const int64_t hi = lo + per > n ? n : lo + per;
        job(lo, hi);
    });
}

// ---------------------------------------------------------------------------
// FLASH_ATTN_EXT (LLM prefill attention)
//
// llama.cpp fuses attention into one GGML_OP_FLASH_ATTN_EXT op (the QK/softmax/AV
// matmuls never appear as separate nodes), so the LLM attention offload is this op,
// not a mul_mat interception. The on-NPU per-head QK -> mask -> softmax -> P*V lives in
// librocketnpu (rocket_flash_attn_fp16); here we gather the op's strided/permuted
// ggml operands into the dense head-major fp16 layout that primitive expects, run it,
// and scatter the F32 result. The causal + sliding-window mask is an INPUT (src3) we
// apply additively -- the backend does not synthesise it.
//
// op layout (ggml_flash_attn_ext): src0=Q F32 [head_dim, n_tokens, n_head, 1] (permuted),
// src1=K / src2=V F16 [head_dim, n_kv, n_kv_heads, 1] (strided cache views), src3=mask F16
// [n_kv, n_tokens(padded), 1, 1]; dst F32 [head_dim, n_head, n_tokens, 1] contiguous.
// op_params = {scale, max_bias, logit_softcap}. Returns 0, or <0 to fall back to CPU.
//
// THE PRECISION DECLARATION. llama.cpp declares GGML_PREC_F32 on every FA op. The CPU backend
// runs that and GGML_PREC_DEFAULT through one kernel, which for F16 K/V narrows Q to fp16 and
// accumulates P*V in an fp16 accumulator (ggml-cpu ops.cpp, VKQ16). This route accumulates
// both contractions in fp32 on the NPU and runs the soft-cap, mask and softmax in fp32 on the
// host; what it keeps in fp16 is Q (scaled), the score surface between the contractions, P,
// and the output. Rounding there is what the declaration's own reference implementation
// also does. RANGE is not: a scaled logit past 65504 overflows the fp16 score surface --
// measured on the RK3588, a score from 65504 to 65519 is written as 65504 and one of 65520
// or more as inf, from one product or a sum -- so the softmax either ties the keys at the
// limit or goes NaN. So range is guarded, both ends: a scaled Q that does not fit fp16 is
// caught at the gather, and the library flags an overflowed score (ROCKET_E_RANGE). Either sends the op to rocket_fa_ref_f32, which needs no fp16 surface.

// The full-precision reference for one FLASH_ATTN_EXT op, written straight into dst: Q read as
// the op's F32 (not narrowed), K, V and the mask from the dense fp16 tiles (exactly the op's
// fp16 values), q.k, the scale, the soft-cap, the mask and the softmax in double, and the
// output rounded once, to F32. A fully masked row is written as zeros, as the CPU backend
// writes it. Slower than the NPU and the CPU backend alike; reached only when the fp16
// surfaces cannot hold the op's range.
static void rocket_fa_ref_f32(const ggml_tensor * q, ggml_tensor * dst,
                              const ggml_fp16_t * Kd, const ggml_fp16_t * Vd, const ggml_fp16_t * Md,
                              int n_tokens, int n_kv, int head_dim, int dv, int n_head, int n_kv_heads,
                              float scale, float softcap) {
    const int gqa = n_head / n_kv_heads;
    const int nc  = rocket_get_dequant_pool().size();
    rk_fa_walk(nc, (int64_t)n_head * n_tokens, [&](int64_t r0, int64_t r1) {
        std::vector<double> qd((size_t)head_dim), sc((size_t)n_kv), acc((size_t)dv);
        for (int64_t r = r0; r < r1; r++) {
            const int h = (int)(r / n_tokens), t = (int)(r % n_tokens), hk = h / gqa;
            const char * qs = (const char *)q->data + (size_t)t*q->nb[1] + (size_t)h*q->nb[2];
            for (int c = 0; c < head_dim; c++) qd[c] = *(const float *)(qs + (size_t)c*q->nb[0]);
            const ggml_fp16_t * Kh = Kd + (size_t)hk * n_kv * head_dim;
            const ggml_fp16_t * Vh = Vd + (size_t)hk * dv * n_kv;
            const ggml_fp16_t * mr = Md ? Md + (size_t)t * n_kv : nullptr;
            double mx = -INFINITY;
            for (int j = 0; j < n_kv; j++) {
                const double mv = mr ? (double)ggml_fp16_to_fp32(mr[j]) : 0.0;
                if (mv == -INFINITY) { sc[j] = -INFINITY; continue; }
                const ggml_fp16_t * kr = Kh + (size_t)j * head_dim;
                double d = 0.0;
                for (int c = 0; c < head_dim; c++) d += qd[c] * (double)ggml_fp16_to_fp32(kr[c]);
                double s = d * (double)scale;
                if (softcap != 0.0f) s = (double)softcap * tanh(s / (double)softcap);
                s += mv;
                sc[j] = s;
                if (s > mx) mx = s;
            }
            double sum = 0.0;
            for (int j = 0; j < n_kv; j++) {   // sc[j] becomes the unnormalized weight p_j
                sc[j] = (mx == -INFINITY || sc[j] == -INFINITY) ? 0.0 : exp(sc[j] - mx);
                sum += sc[j];
            }
            for (int c = 0; c < dv; c++) {      // Vd is [dv][n_kv], so this walks V contiguously
                const ggml_fp16_t * vr = Vh + (size_t)c * n_kv;
                double a = 0.0;
                for (int j = 0; j < n_kv; j++) a += sc[j] * (double)ggml_fp16_to_fp32(vr[j]);
                acc[c] = a;
            }
            const double inv = sum > 0.0 ? 1.0 / sum : 0.0;
            char * dr = (char *)dst->data + (size_t)h*dst->nb[1] + (size_t)t*dst->nb[2];
            for (int c = 0; c < dv; c++) *(float *)(dr + (size_t)c*dst->nb[0]) = (float)(acc[c] * inv);
        }
    });
}

// One Q row of the FA gather: n f32 values `nb0` bytes apart, scaled, to fp16. Returns the
// largest magnitude AFTER the scale, ignoring a NaN as fmaxf does. One FA scatter row: n fp16
// values to f32 values `nb0` bytes apart. llama.cpp's Q view and the op's dst are contiguous
// along a row (nb0 == 4), and those rows take the lanes; the strided loop is the general case.
static inline float rk_fa_q_row(const char * src, size_t nb0, ggml_fp16_t * d, int64_t n, float scale) {
    float amax = 0.0f;
    int64_t c = 0;
#ifdef ROCKET_NEON_FP16
    if (nb0 == sizeof(float)) {
        const float * s = (const float *)src;
        const float32x4_t vs = vdupq_n_f32(scale);
        float32x4_t vm = vdupq_n_f32(0.0f);
        __fp16 * dh = (__fp16 *)d;
        for (; c + 4 <= n; c += 4) {
            const float32x4_t x = vmulq_f32(vs, vld1q_f32(s + c));
            vm = vmaxnmq_f32(vm, vabsq_f32(x));
            vst1_f16(dh + c, vcvt_f16_f32(x));
        }
        amax = vmaxnmvq_f32(vm);
    }
#endif
    for (; c < n; c++) {
        const float x = scale * *(const float *)(src + (size_t)c * nb0);
        amax = fmaxf(amax, fabsf(x));
        d[c] = ggml_fp32_to_fp16(x);
    }
    return amax;
}
static inline void rk_fa_o_row(const ggml_fp16_t * s, char * dst, size_t nb0, int64_t n) {
    if (nb0 == sizeof(float)) { rk_f16_to_f32_row(s, (float *)dst, n); return; }
    for (int64_t c = 0; c < n; c++) *(float *)(dst + (size_t)c * nb0) = ggml_fp16_to_fp32(s[c]);
}

static int ggml_backend_rocket_flash_attn(ggml_backend_rocket_context * ctx, ggml_tensor * dst) {
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * v = dst->src[2];
    const ggml_tensor * m = dst->src[3];

    const int head_dim   = (int)q->ne[0];   // dk: Q/K head dim (QK contraction)
    const int dv         = (int)v->ne[0];    // dv: V/output head dim (== head_dim for GQA; MLA differs)
    const int n_tokens   = (int)q->ne[1];
    const int n_head     = (int)q->ne[2];
    const int n_kv       = (int)k->ne[1];
    const int n_kv_heads = (int)k->ne[2];

    float scale = 1.0f, max_bias = 0.0f, softcap = 0.0f;
    memcpy(&scale,    (const float *)dst->op_params + 0, sizeof(float));
    memcpy(&max_bias, (const float *)dst->op_params + 1, sizeof(float));
    memcpy(&softcap,  (const float *)dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f) return -1;            // ALiBi unsupported (rope models pass 0)
    // m == NULL is an unmasked (encoder) attention; the driver takes a NULL mask as such.
    // The scale goes into Q below (ROCKET_FA_QSCALE), and the driver gets what is left of it.
    const float q_scale     = (rocket_fa_qscale_on() && scale != 0.0f) ? scale : 1.0f;
    const float score_scale = scale / q_scale;

    // Lazily create the persistent FA context (worker fds + resident scratch); if it can't
    // open its fds, fall through to the lazy single fa_fd (and, failing that, the host
    // reference) — supports_op already accepted the op, so it must produce a result.
    if (rocket_flash_attn_no_ctx()) ctx->fa_ctx_failed = true;   // A/B: force per-call mt path
    if (!ctx->fa_ctx_failed && !ctx->fa_ctx) {
        ctx->fa_ctx = rocket_fa_ctx_create(ctx->n_threads);
        if (!ctx->fa_ctx) ctx->fa_ctx_failed = true;
    }
    if (rocket_debug_on()) {
        static std::atomic<bool> once{false};
        if (!once.exchange(true)) {
            GGML_LOG_DEBUG("rocket FA: path=%s (n_threads=%d)\n",
                    ctx->fa_ctx ? "persistent-ctx" : "per-call-mt", ctx->n_threads); }
    }
    if (!ctx->fa_ctx && !ctx->fa_failed && ctx->fa_fd < 0) {
        ctx->fa_fd = rocket_open();
        if (ctx->fa_fd < 0) ctx->fa_failed = true;
    }
    const int use_fd = ctx->fa_failed ? -1 : ctx->fa_fd;

    // Gather the op's strided/permuted operands into dense head-major fp16 tiles.
    const bool fatiming = rocket_fatiming_on();
    const double t_g0 = fatiming ? rocket_now_ms() : 0.0;
    ggml_fp16_t * Qd = rk_scratch(ctx->fa_Qd, (size_t)n_head     * n_tokens * head_dim); // [n_head][n_tokens][dk]
    ggml_fp16_t * Kd = rk_scratch(ctx->fa_Kd, (size_t)n_kv_heads * n_kv     * head_dim); // [n_kv_heads][n_kv][dk]
    ggml_fp16_t * Vd = rk_scratch(ctx->fa_Vd, (size_t)n_kv_heads * dv       * n_kv);     // [n_kv_heads][dv][n_kv]
    ggml_fp16_t * Md = m ? rk_scratch(ctx->fa_Md, (size_t)n_tokens * n_kv) : NULL;       // NULL = unmasked
    ggml_fp16_t * Od = rk_scratch(ctx->fa_Od, (size_t)n_head     * n_tokens * dv);       // [n_head][n_tokens][dv]

    // Each walk below is written as a closure over a contiguous range of its OWN outer
    // index, and rk_fa_walk runs that range either inline (nc == 1, the default, which is
    // the loop that shipped) or as nc disjoint chunks on the shared host pool. Splitting on
    // the outer index is what makes the chunks independent: every chunk writes a disjoint
    // slice of the dense destination tile and reads nothing another chunk writes, so the
    // result is bit-identical to the serial walk at any nc.
    const int fa_nc = rocket_fa_walk_chunks();

    // A scaled Q element past fp16's range would reach the NPU as inf; the gather notes it,
    // and the op goes to the full-precision reference instead (see the declaration note).
    const char * qb = (const char *)q->data;
    std::atomic<bool> q_out_of_range{false};
    rk_fa_walk(fa_nc, (int64_t)n_head * n_tokens, [&](int64_t r0, int64_t r1) {
        for (int64_t r = r0; r < r1; r++) {
            const int h = (int)(r / n_tokens), t = (int)(r % n_tokens);
            ggml_fp16_t * dstrow = Qd + (size_t)r * head_dim;
            const char * src = qb + (size_t)t*q->nb[1] + (size_t)h*q->nb[2];
            // Q is F32; the op's scale is folded in here
            const float amax = rk_fa_q_row(src, q->nb[0], dstrow, head_dim, q_scale);
            if (amax > 65504.0f) q_out_of_range.store(true, std::memory_order_relaxed);
        }
    });
    // K: [n_kv_heads][n_kv][head_dim]. In the normal KV-cache view a row IS contiguous
    // (nb[0] == 2), so the walk is a memcpy; the strided loop stays as the general case,
    // because the cache view is a promise about llama.cpp's graph and not about the op.
    const char * kb = (const char *)k->data;
    const bool k_row_contig = (k->nb[0] == sizeof(ggml_fp16_t));
    rk_fa_walk(fa_nc, (int64_t)n_kv_heads * n_kv, [&](int64_t r0, int64_t r1) {
        for (int64_t r = r0; r < r1; r++) {
            const int hk = (int)(r / n_kv), j = (int)(r % n_kv);
            ggml_fp16_t * dstrow = Kd + (size_t)r * head_dim;
            const char * src = kb + (size_t)j*k->nb[1] + (size_t)hk*k->nb[2];
            if (k_row_contig) { memcpy(dstrow, src, (size_t)head_dim * sizeof(ggml_fp16_t)); continue; }
            for (int c = 0; c < head_dim; c++)
                dstrow[c] = *(const ggml_fp16_t *)(src + (size_t)c*k->nb[0]);
        }
    });
    // V: [n_kv_heads][dv][n_kv] -- a genuine TRANSPOSE of the cache layout, so there is no
    // contiguous run to copy either way. Walk it in cache-friendly blocks instead: reading
    // BLK source rows at a time keeps the destination writes inside one set of cache lines
    // per column block rather than touching dv distinct lines per element. The chunk unit
    // is that block, not a row, so the blocking survives the split.
    const char * vb = (const char *)v->data;
    const int VBLK = 32;
    const int64_t v_nblk_per_head = (n_kv + VBLK - 1) / VBLK;
    rk_fa_walk(fa_nc, (int64_t)n_kv_heads * v_nblk_per_head, [&](int64_t b0, int64_t b1) {
        for (int64_t b = b0; b < b1; b++) {
            const int hk = (int)(b / v_nblk_per_head);
            const int j0 = (int)(b % v_nblk_per_head) * VBLK;
            const int j1 = (j0 + VBLK < n_kv) ? j0 + VBLK : n_kv;
            const char  * vh = vb + (size_t)hk*v->nb[2];
            ggml_fp16_t * vd = Vd + (size_t)hk * dv * n_kv;
            for (int c = 0; c < dv; c++) {
                ggml_fp16_t * dstrow = vd + (size_t)c * n_kv;
                const char  * src    = vh + (size_t)c*v->nb[0];
                for (int j = j0; j < j1; j++)
                    dstrow[j] = *(const ggml_fp16_t *)(src + (size_t)j*v->nb[1]);
            }
        }
    });
    // mask: [n_kv, n_tokens] -> [n_tokens][n_kv]. supports_op requires ggml_is_contiguous(m),
    // so nb[0] is 2 for every op the scheduler places here and the whole row is one memcpy.
    // The strided walk stays as the general case rather than becoming an assert: this
    // handler is reachable directly, and degrading to a slower correct copy beats aborting
    // the host process over a shape the gate would have refused.
    if (m) {
        const char * mb = (const char *)m->data;
        const bool m_row_contig = (m->nb[0] == sizeof(ggml_fp16_t));
        rk_fa_walk(fa_nc, (int64_t)n_tokens, [&](int64_t t0, int64_t t1) {
            for (int64_t t = t0; t < t1; t++) {
                ggml_fp16_t * dstrow = Md + (size_t)t * n_kv;
                const char * src = mb + (size_t)t*m->nb[1];
                if (m_row_contig) { memcpy(dstrow, src, (size_t)n_kv * sizeof(ggml_fp16_t)); continue; }
                for (int j = 0; j < n_kv; j++)
                    dstrow[j] = *(const ggml_fp16_t *)(src + (size_t)j*m->nb[0]);
            }
        });
    }
    const double t_g1 = fatiming ? rocket_now_ms() : 0.0;

    // Fan the heads across the worker fds (one drm entity per fd -> the NPU cores run
    // the head ranges in parallel). Running all heads on one fd serializes the per-head
    // submits (the dispatch-bound bottleneck); ctx->n_threads is the same worker count the
    // weight-GEMM path tuned to (5: 3 cores + 2 to fill the gather/softmax bubbles). The
    // persistent fa_ctx reuses its worker fds + resident scratch across calls; only if its
    // create failed do we fall to the per-call _mt path (own fds, per-call scratch).
    const bool q_range = q_out_of_range.load(std::memory_order_relaxed);
    const bool fa_try  = !q_range && rk_breaker_allow(ctx->brk_fa);
    int rc = q_range ? (int)ROCKET_E_RANGE : -1;
    if (fa_try) {
        rc = ctx->fa_ctx
            ? rocket_flash_attn_fp16_ctx(ctx->fa_ctx, n_tokens, n_kv, head_dim, dv, n_head, n_kv_heads,
                                        score_scale, softcap,
                                        reinterpret_cast<const _Float16 *>(Qd),
                                        reinterpret_cast<const _Float16 *>(Kd),
                                        reinterpret_cast<const _Float16 *>(Vd),
                                        reinterpret_cast<const _Float16 *>(Md),
                                        reinterpret_cast<_Float16 *>(Od))
            : rocket_flash_attn_fp16_mt(use_fd, n_tokens, n_kv, head_dim, dv, n_head, n_kv_heads,
                                        score_scale, softcap,
                                        reinterpret_cast<const _Float16 *>(Qd),
                                        reinterpret_cast<const _Float16 *>(Kd),
                                        reinterpret_cast<const _Float16 *>(Vd),
                                        reinterpret_cast<const _Float16 *>(Md),
                                        reinterpret_cast<_Float16 *>(Od), ctx->n_threads);
        rk_breaker_note(ctx->brk_fa, rc, "flash attention");
    }
    // Degrade rather than abort, as the two sibling offloads do (MUL_MAT degrades the slice,
    // MUL_MAT_ID the expert). A driver error here -- a cold-start fence-wait timeout, say --
    // otherwise kills the whole inference, and only when it lands on attention. The operands
    // are already gathered into exactly the dense fp16 tiles the host reference wants, and it
    // is the same reference rocket_flash_attn_fp16_mt itself falls back to when it has no fd,
    // so this is one slow-but-correct layer instead of a failed graph. An op whose range the
    // fp16 surfaces cannot hold goes to the full-precision reference instead, which writes dst
    // itself, so the scatter below is skipped for it.
    bool dst_written = false;
    if (rc == 0) ctx->route_ops["fa"]++;
    else if (rc == ROCKET_E_RANGE) {
        ctx->n_cpu_fallbacks++;
        static std::atomic<bool> warned_range{false};
        if (!warned_range.exchange(true) || rocket_debug_on())
            GGML_LOG_WARN("%s: a %s leaves fp16's range at n_tokens=%d n_kv=%d -- this op "
                          "runs on the full-precision host reference\n", __func__,
                          q_range ? "scaled Q element" : "scaled attention logit", n_tokens, n_kv);
        rocket_fa_ref_f32(q, dst, Kd, Vd, Md, n_tokens, n_kv, head_dim, dv, n_head, n_kv_heads,
                          scale, softcap);
        dst_written = true;
    } else {
        ctx->n_cpu_fallbacks++;
        if (fa_try)   // a call the open breaker sent here directly was already announced
            GGML_LOG_WARN("%s: NPU attention failed (rc=%d) at n_tokens=%d n_kv=%d -- this layer "
                          "falls back to the host reference\n", __func__, rc, n_tokens, n_kv);
        rocket_flash_attn_ref_fp16(n_tokens, n_kv, head_dim, dv, n_head, n_kv_heads,
                                   score_scale, softcap,
                                   reinterpret_cast<const _Float16 *>(Qd),
                                   reinterpret_cast<const _Float16 *>(Kd),
                                   reinterpret_cast<const _Float16 *>(Vd),
                                   reinterpret_cast<const _Float16 *>(Md),
                                   reinterpret_cast<_Float16 *>(Od));
    }
    // After the fallback, so a degraded layer's host reference is charged to the COMPUTE
    // bucket rather than to the scatter it precedes.
    const double t_c1 = fatiming ? rocket_now_ms() : 0.0;

    // scatter Od [n_head][n_tokens][dv] -> dst F32 [dv, n_head, n_tokens]. Chunked on the
    // token index, so a chunk owns whole dst rows across every head.
    char * db = (char *)dst->data;
    if (!dst_written) rk_fa_walk(fa_nc, (int64_t)n_tokens, [&](int64_t t0, int64_t t1) {
        for (int64_t t = t0; t < t1; t++)
            for (int h = 0; h < n_head; h++) {
                const ggml_fp16_t * srcrow = Od + ((size_t)h * n_tokens + (size_t)t) * dv;
                char * dr = db + (size_t)h*dst->nb[1] + (size_t)t*dst->nb[2];
                rk_fa_o_row(srcrow, dr, dst->nb[0], dv);
            }
    });
    if (fatiming) rocket_fatiming_add(t_g1 - t_g0, t_c1 - t_g1, rocket_now_ms() - t_c1, n_kv);
    // After the timing add, so hashing the surface is never charged to the scatter bucket it
    // would otherwise inflate.
    if (rocket_facheck_on()) {
        const size_t nq = (size_t)n_head * n_tokens * head_dim * sizeof(ggml_fp16_t);
        const size_t nk = (size_t)n_kv_heads * n_kv * head_dim * sizeof(ggml_fp16_t);
        const size_t nv = (size_t)n_kv_heads * dv * n_kv * sizeof(ggml_fp16_t);
        const size_t nm = m ? (size_t)n_tokens * n_kv * sizeof(ggml_fp16_t) : 0;
        const size_t no = (size_t)n_head * n_tokens * dv * sizeof(ggml_fp16_t);
        if (rocket_facheck_level() >= 3) {
            g_facheck_in[0] = rocket_fnv1a(Qd, nq);
            g_facheck_in[1] = rocket_fnv1a(Kd, nk);
            g_facheck_in[2] = rocket_fnv1a(Vd, nv);
            g_facheck_in[3] = m ? rocket_fnv1a(Md, nm) : 0;
        }
        if (rocket_fadump_op() == g_facheck.calls) {
            const char * dir = getenv("ROCKET_FA_DUMP_DIR");
            if (!dir || !*dir) dir = "/tmp";
            const int dfd = rocket_fadump_open_dir(dir);
            if (dfd >= 0) {
                int ok = 0;
                ok += rocket_fadump_write(dfd, dir, g_facheck.calls, "q", Qd, nq);
                ok += rocket_fadump_write(dfd, dir, g_facheck.calls, "k", Kd, nk);
                ok += rocket_fadump_write(dfd, dir, g_facheck.calls, "v", Vd, nv);
                ok += rocket_fadump_write(dfd, dir, g_facheck.calls, "m", Md, nm);
                // The range fallback writes dst itself and never fills Od, whose bytes are an
                // earlier op's; there is no fp16 output tile to dump for such an op.
                if (!dst_written) ok += rocket_fadump_write(dfd, dir, g_facheck.calls, "o", Od, no);
                close(dfd);
                GGML_LOG_INFO("ROCKET FA dump: op %ld n_tokens=%d n_head=%d n_kv=%d n_kv_heads=%d "
                              "dk=%d dv=%d: %d of 5 tiles written to %s%s\n", g_facheck.calls,
                              n_tokens, n_head, n_kv, n_kv_heads, head_dim, dv, ok, dir,
                              dst_written ? " (no output tile: the op ran on the full-precision "
                                            "host reference)" : "");
            }
        }
        rocket_facheck_add(dst->data, ggml_nbytes(dst), n_tokens, n_head, n_kv);
    }
    return 0;
}

// ===========================================================================
// Native-quant MoE experts: GGUF quant blocks -> resident int8 on the NPU
//
// A quantized MoE expert costs a full host dequant->fp16 of its [N,K] weight EVERY
// micro-batch (rocket_weight_to_fp16), and a MoE layer has n_expert times more distinct
// weights than a dense one -- which is why the fp16 MUL_MAT_ID offload is a net loss on
// every MoE that actually ships quantized. The fix is to stop dequantizing: ingest each
// expert ONCE into int8 codes, leave them resident in NPU BOs, and quantize only the
// activation per call.
//
// The NPU cannot apply a K-blocked scale on chip -- at the output stage K is fully
// contracted, so no register or operand cube is indexed by a K-block, for any dtype. But
// integer partials ALREADY leave the chip at every K-tile boundary (no on-device integer
// K-accumulation is implemented), so a per-K-group scale rides along for free at a
// boundary that is already being paid for. Keep each K-tile inside one quant group,
// multiply its int32 partial by that group's scale, accumulate in fp32 on the host --
// which is exactly rocket_matmul_int8_prepacked_gw's contract, and why the ingest emits
// per-(output-channel, K-group) scales rather than one scale per channel.
//
// WHERE THE SPEED COMES FROM, precisely: NOT from the quantization. The int8 GEMM's int32
// output is read back at 8 B/element (the HW output-cube stride), so at the group the CBUF
// allows it moves MORE bytes than the equivalent fp16 GEMM. The entire win is deleting the
// per-micro-batch dequant and weight scatter. Quantization here buys residency, and
// residency buys the speed. A change that reintroduces a per-call pass over the weight --
// or a separate scale-and-convert pass over the int32 output -- hands the win straight back.
// ===========================================================================

// The MXFP4 codebook, mirroring kvalues_mxfp4 (ggml-common.h). The mantissa is DECLARED
// int8_t and reaches only +/-12, so an MXFP4 code IS an exact int8 value with 3 bits of
// headroom under int8's +/-127: the weight side of a native-int8 expert path is a
// shift-and-copy, not a quantization -- and strictly MORE faithful than the fp16->int8
// rounding rocket_quant_wt_int8 does. Mirrored rather than pulled in via
// GGML_COMMON_IMPL_CPP so we don't drag ggml-common's other (large, unused) codebooks
// into the .so; the block STRUCT still comes from the real header, so a layout change is
// a build error. rk_moe_ingest_mxfp4_row asserts the block geometry at compile time.
static const int8_t rk_mxfp4_kvalues[16] = { 0, 1, 2, 3, 4, 6, 8, 12,
                                             0, -1, -2, -3, -4, -6, -8, -12 };

// Move one MXFP4 code from its own block's exponent onto the merged group's reference
// exponent. sh = e_block - e_ref.
//
// A LEFT shift is exact and cannot overflow int8: e_ref >= e_max - 3, so sh <= 3 for any
// code that is nonzero (a nonzero code implies a nonzero block, and only nonzero blocks
// enter e_max), and |code| <= 12 gives 12 << 3 = 96 <= 127.
// A RIGHT shift rounds to nearest (half away from zero) and can only shrink the value.
// A zero code stays zero for ANY sh -- which is what keeps an all-zero block, whose
// exponent is meaningless and is therefore excluded from the group's band, from shifting
// by an out-of-range amount.
static inline int8_t rk_mxfp4_shift(int code, int sh) {
    if (code == 0) return 0;
    if (sh >= 0) {
        // sh <= 3 here (see above). Clamp anyway: a future change to the e_ref rule must
        // not be able to turn this into an undefined shift.
        return (int8_t)(code << (sh < 3 ? sh : 3));
    }
    const int s = -sh;
    if (s >= 5) return 0;                 // |code| <= 12 < 2^4, so code/2^5 rounds to 0
    const int half = 1 << (s - 1);
    const int mag  = ((code < 0 ? -code : code) + half) >> s;
    return (int8_t)(code < 0 ? -mag : mag);
}

// Ingest ONE row of an MXFP4 expert weight: merge each K-group's `group/32` native blocks
// onto a single exponent and emit the group's int8 codes + its fp32 scale.
//
// MXFP4's block scale is E8M0 -- an EXACT power of two, 2^(e-128) -- so the merge is an
// integer shift of the codes, not a requantization. The group's reference exponent is
//
//     e_ref = max(e_min, e_max - 3)
//
// and NOT "clamp everything onto e_min". The choice is load-bearing for the ~0.1% of
// groups whose exponent band is wider than 3 octaves, because it decides WHERE their
// error lands. Under e_ref every block at or above e_ref left-shifts exactly, and a block
// further down right-shifts (rounding) instead -- so the error falls on the group's
// SMALLEST weights. Clamping to e_min would instead have to clip the group's LARGEST
// weights (a 12<<9 saturated to 127 is a 48x underestimate), and measures 19x less
// faithful: cosine 0.9958 (clamp) vs 0.9998 (e_ref) at group=576, pooled over all 72
// gpt-oss expert tensors.
//
// The merge is EXACTLY lossless whenever the group's spread is <= 3 octaves, which holds
// for 99.9% of groups at group=576 [offline sweep, 597M native blocks]. No other GGUF
// format offers this lever -- Q4_K's d/dmin are fp16, not powers of two -- which is why
// every other type takes the dequantize-once-then-requantize route below.
static void rk_moe_ingest_mxfp4_row(const void * W_src, int64_t n, int64_t K, int group,
                                    int nG, int8_t * qB, float * b_scale) {
    static_assert(sizeof(block_mxfp4) == 17, "MXFP4 block layout changed");
    const int nblk_g = group / 32;                   // native blocks per merged group
    const block_mxfp4 * row = (const block_mxfp4 *)W_src + (size_t)n * (K / 32);
    int8_t * qrow = qB      + (size_t)n * K;
    float  * srow = b_scale + (size_t)n * nG;

    for (int g = 0; g < nG; g++) {
        const block_mxfp4 * blk = row + (size_t)g * nblk_g;

        // Pass 1: the group's exponent band, over the NONZERO blocks only. An all-zero
        // block constrains nothing (0 shifts to 0) and its exponent is arbitrary, so
        // letting it into the band would widen it for no reason. A code is zero iff its
        // nibble's low 3 bits are zero (kvalues[0] == kvalues[8] == 0).
        int e_min = 255, e_max = -1;
        for (int b = 0; b < nblk_g; b++) {
            bool nz = false;
            for (int j = 0; j < 16; j++)
                if (blk[b].qs[j] & 0x77) { nz = true; break; }
            if (!nz) continue;
            const int e = blk[b].e;
            if (e < e_min) e_min = e;
            if (e > e_max) e_max = e;
        }
        if (e_max < 0) {                             // the whole group is zero
            srow[g] = 1.0f;
            memset(qrow + (size_t)g * group, 0, (size_t)group);
            continue;
        }

        int e_ref = e_max - 3;
        if (e_ref < e_min) e_ref = e_min;
        // The SAME conversion ggml uses for a block scale, so the merged scale is exactly
        // the power of two the source blocks were built on -- no fp32 re-derivation.
        srow[g] = GGML_E8M0_TO_FP32_HALF((uint8_t)e_ref);

        // Pass 2: shift each block's codes onto e_ref. Byte j of a block holds element j
        // in its low nibble and element j+16 in its high nibble (ggml's MXFP4 packing).
        for (int b = 0; b < nblk_g; b++) {
            const int sh = (int)blk[b].e - e_ref;
            int8_t * out = qrow + ((size_t)g * nblk_g + b) * 32;
            for (int j = 0; j < 16; j++) {
                const uint8_t byte = blk[b].qs[j];
                out[j]      = rk_mxfp4_shift(rk_mxfp4_kvalues[byte & 0x0F], sh);
                out[j + 16] = rk_mxfp4_shift(rk_mxfp4_kvalues[byte >> 4],   sh);
            }
        }
    }
}

// Ingest ONE row of a NON-MXFP4 quantized expert weight: dequantize it with the type's own
// ggml dequantizer (bit-identical to what the CPU backend reads), then symmetric-int8
// quantize it per K-group.
//
// The MXFP4 merge lever is a BONUS, not a requirement. What costs is a dequant per
// MICRO-BATCH; a one-time one at ingest does not, so ANY format can be dequantized once
// and requantized to whatever group the CBUF wants. int8 at group ~512 carries 255 levels
// where Q4_K has 16 per 32-element sub-block, so the requant is FINER than the source
// quantization (cosine 0.99997 on DeepSeek's Q4_K experts, 0.999976 on its Q8_0 ones).
// The asymmetric min of a K-quant needs no special algebra here either: dequantizing folds
// the offset in before the requant. This also covers DeepSeek-V2-Lite's MIXED-format expert
// stacks (Q4_K gate/up, Q8_0 *and* Q5_0 down, by layer), which a format-specific ingest
// would not.
//
// `frow` is caller-owned scratch of K floats (one per worker thread).
static bool rk_moe_ingest_generic_row(const void * W_src, ggml_type wt, int64_t n, int64_t K,
                                      int group, int nG, int8_t * qB, float * b_scale,
                                      float * frow) {
    const ggml_type_traits * tr = ggml_get_type_traits(wt);
    if (!tr || !tr->to_float) return false;
    const size_t rbytes = ggml_row_size(wt, K);      // bytes of one [K] quantized row
    tr->to_float((const char *)W_src + (size_t)n * rbytes, frow, K);

    int8_t * qrow = qB      + (size_t)n * K;
    float  * srow = b_scale + (size_t)n * nG;
    for (int g = 0; g < nG; g++)
        srow[g] = rk_quant_row<127>(frow + (size_t)g * group, qrow + (size_t)g * group, group);
    return true;
}

// Ingest a whole [N,K] quantized expert weight into int8 codes + [N*nG] fp32 group scales.
// Rows are independent (a private scratch in, a disjoint output slice out), so they fan
// across the persistent dequant pool -- this runs once per expert at model load, over
// n_expert * 3 * n_layer weights, so the serial cost would be minutes. Bit-identical to
// the serial loop (no cross-row state). Returns false for a type ggml cannot decode, and
// the caller then leaves that expert on the fp16 route.
static bool rocket_moe_ingest_int8(const void * W_src, ggml_type wt, int64_t N, int64_t K,
                                   int group, int8_t * qB, float * b_scale) {
    if (!ggml_is_quantized(wt) || group <= 0 || K % group) return false;
    const int nG      = (int)(K / group);
    const bool mxfp4  = (wt == GGML_TYPE_MXFP4) && (ggml_blck_size(wt) == 32)
                                                && (ggml_type_size(wt) == sizeof(block_mxfp4));
    std::atomic<bool> ok(true);

    auto ingest_rows = [&](int64_t n0, int64_t n1) {
        if (mxfp4) {
            for (int64_t n = n0; n < n1; n++)
                rk_moe_ingest_mxfp4_row(W_src, n, K, group, nG, qB, b_scale);
            return;
        }
        std::vector<float> frow((size_t)K);
        for (int64_t n = n0; n < n1 && ok.load(std::memory_order_relaxed); n++)
            if (!rk_moe_ingest_generic_row(W_src, wt, n, K, group, nG, qB, b_scale, frow.data()))
                ok.store(false, std::memory_order_relaxed);
    };

    const int nthr = rocket_dequant_threads();
    if (N < 64 || nthr <= 1) { ingest_rows(0, N); return ok.load(); }
    rocket_dequant_pool & pool = rocket_get_dequant_pool();
    const int64_t per = (N + pool.size() - 1) / pool.size();
    pool.run([&](int i) {
        const int64_t n0 = (int64_t)i * per, n1 = n0 + per > N ? N : n0 + per;
        if (n0 < n1) ingest_rows(n0, n1);
    });
    return ok.load();
}

// Quantize one activation row's K-group to symmetric int8 + its scale (= amax/127).
// [-127,127], NOT -128, so +/- are symmetric and the scale is exact both ways -- the same
// arithmetic as rocket_quant_act_int8, only the scale granularity differs (the activation
// must be quantized on the SAME K-group grid as the weight, since the matmul applies
// a_scale[m,g] * b_scale[n,g] to K-group g's int32 partial as it reads it back).
//
// This is the LAST host cost on the native-quant path: the weight ingest is one-time and
// the per-K-group weight scale fuses into the readback loop the integer partials already
// force, where it costs nothing over the per-channel readback (measured). Hence the lane kernels -- a K-group is a contiguous run, so it
// is the same max-abs -> scale -> quantize rk_quant_row does for a whole row.
static inline void rk_quant_act_i8_group(const float * src, int8_t * dst, int group,
                                         float * pscale) {
    *pscale = rk_quant_row<127>(src, dst, group);   // a group is a contiguous run, like a row
}

// How many chunks a per-expert pass over `elems` elements takes. An expert's rows are few, so
// the threshold is work and not rows (RK_ROWS_FANOUT_MIN would leave most experts serial): below
// it, waking the pool costs as much as the pass. 16384 and 65536 read the same on DeepSeek-V2-Lite
// and gpt-oss-20b, 1.02-1.03x the serial passes at pp512 [HW sweep 2026-11-30, RK1].
static constexpr int64_t RK_MOE_FANOUT_MIN_ELEMS = 65536;
static int rk_moe_chunks(int64_t elems) {
    if (elems < RK_MOE_FANOUT_MIN_ELEMS || rocket_convert_threads() == 1 || rocket_dequant_threads() <= 1)
        return 1;
    return rocket_get_dequant_pool().size();
}

// A's M rows, row m at row(m), f32 -> int8 [M,K] + per-(row, K-group) scale a_scale[m*nG + g].
// The rows are read where the graph left them, so an expert's scattered input rows need no
// gather first. They are independent, so they fan across the persistent dequant pool
// (bit-identical to the serial loop). Pad rows M..Mp are the caller's business.
template <typename Row>
static void rocket_quant_act_int8_grouped_rows(const Row & row, int8_t * dst, int64_t M,
                                               int64_t K, int group, float * a_scale) {
    const bool prof = rocket_convprof_on();
    const double t0 = prof ? rocket_now_ms() : 0.0;
    const int nG = (int)(K / group);
    rk_rows_fanout(rk_moe_chunks(M * K), M, [&](int, int64_t m0, int64_t m1) {
        for (int64_t m = m0; m < m1; m++) {
            const float * src = row(m);
            for (int g = 0; g < nG; g++)
                rk_quant_act_i8_group(src + (size_t)g * group, dst + m * K + (size_t)g * group,
                                      group, a_scale + m * nG + g);
        }
    });
    // Counted on the MoE line, not the dense W8A8 one: this quant is reached only from
    // ggml_backend_rocket_mul_mat_id, and it is the host lever that route is judged on.
    if (prof) { rocket_moeprof_arm(); g_moeprof.quant += rocket_now_ms() - t0; }
}

// The K-group the native-quant expert path quantizes on, for a given (K,N). 0 = none legal
// (the caller then leaves this weight on the fp16 route).
//
// Readback (~ M*N*nKt, nKt = K/Kt) is what these integer paths are bound by. A K-tile must
// lie wholly inside one quant group, so the group UPPER-BOUNDS the driver's K-tile and the
// CBUF caps it. The best group is therefore the LARGEST divisor of K that is a multiple of
// 32 and that the group-wise planner can still serve with Kt == group: that reaches the
// readback floor, and no larger group can beat it (a group too wide for the CBUF is split
// into several K-tiles, which costs readback without buying accuracy). For gpt-oss's
// K=2880 that is 576 (nKt=5); for K=2048 it is 512 (nKt=4).
//
// Probe the SHIPPED planner rather than re-deriving its CBUF arithmetic here -- the cap is
// a machine parameter (CBUF banks x tile geometry), not a constant to copy. Pure and
// cheap: a few dozen calls to a pure function, once per MUL_MAT_ID op.
//
// The native MXFP4 block size (group=32) is NOT the operating point and never can be: it
// would mean nKt=90 and a readback that swamps the whole win.
static int rocket_moe_pick_group(int K, int N) {
    const int max_tile = rocket_hw_current()->max_tile;   // the canonical resident tile M
    auto legal = [&](int g) -> bool {
        if (g < 32 || g % 32 || K % g) return false;
        int Mt, Kt, Nt;
        if (rocket_matmul_plan_int8_gw(max_tile, K, N, g, &Mt, &Kt, &Nt) < 0) return false;
        return Kt == g;                                   // group kept whole -> readback floor
    };
    const int forced = rocket_moe_group_env();
    if (forced > 0) {
        // An explicit group is honoured even when the CBUF must split it across K-tiles
        // (that is legal -- just slower); only a shape-illegal group is rejected.
        int Mt, Kt, Nt;
        if (forced % 32 == 0 && K % forced == 0
            && rocket_matmul_plan_int8_gw(max_tile, K, N, forced, &Mt, &Kt, &Nt) >= 0)
            return forced;
        GGML_LOG_WARN("%s: ROCKET_MOE_GROUP=%d is not legal for K=%d N=%d "
                      "(need %%32 and to divide K) -> auto\n", __func__, forced, K, N);
    }
    for (int g = (K / 32) * 32; g >= 32; g -= 32)
        if (legal(g)) return g;
    return 0;
}

// ---------------------------------------------------------------------------
// MoE residency pre-flight — the check that makes the expert route a DEFAULT
// ---------------------------------------------------------------------------
//
// The native-quant route's sign depends on how much of the expert stack it ingests stays
// RESIDENT. A streamed expert keeps paying a weight dequant that is INDEPENDENT of its row
// count (it decodes the whole [N,K] whatever the router gave it), while a resident one pays
// a GEMM that shrinks with M -- so the streamed remainder's share of the wall clock GROWS as
// the prefill shortens, and a badly-resident run can land BELOW simply leaving the experts on
// the CPU. Measured on gpt-oss-20b at pp512, 600 MHz: at 52% resident the route reads
// **13.63** against a **14.08** experts-on-CPU baseline -- a net loss [HW sweep 2026-08-27].
//
// A default whose sign depends on the host's RAM is not a default, which is why this route
// shipped opt-in. The pre-flight removes the dependence instead of documenting it: an expert
// stack's resident cost is knowable from its tensor alone -- [K, N, n_expert] plus the GGUF
// source stride -- so the decision can be taken in supports_op, BEFORE the first ingest, and
// a stack that will not fit is left on the CPU whole rather than half-ingested into a loss.
//
// WHAT THIS COSTS, because it is not free and the tempting summary is wrong. Reserving is
// strictly more conservative than the lazy admission it front-runs: this reserves all
// n_expert experts of a stack, while admission charges only the ones the router actually
// exercises (~82% at pp512-2048). So on a board that NEARLY fits, the pre-flight claims fewer
// stacks than ROCKET_MOE=1 holds, and CPU-placing a whole stack turns out to be dearer than
// streaming a few experts: gpt-oss-20b on a 31 GiB board reads 20.8/24.8 (pp512/pp2048)
// against 24.5/32.9 forced, which streams 9% [HW sweep 2026-08-27]. **"Any streaming is a
// cliff" is too strong** -- 91% resident was the fastest arm measured. On this build the
// crossover is somewhere between 52% and 91%, and no run has bracketed it more tightly than
// that. (The 82% that measured below the CPU is the 2026-07-14 build's; see
// rocket_moe_expert_resident.)
//
// The trade is therefore SIGN for PEAK, and it is the right one for a default: this is never
// below the experts-on-CPU baseline at any budget (1.47-1.81x above it on a 31 GiB board,
// 1.21-1.34x at an induced 12 GB one), where ROCKET_MOE=1 is 0.97x at pp512 on the latter.
// A user with headroom to spare buys the peak back with ROCKET_MOE_CACHE_MB, which keeps the
// zero-streamed property, rather than with ROCKET_MOE=1, which does not.
//
// THE GRAIN IS ONE WEIGHT STACK (one layer's ffn_gate_exps / ffn_up_exps / ffn_down_exps),
// not the whole model, and that is the load-bearing choice. "Decline unless the entire
// model fits" would decline gpt-oss-20b on the very 32 GB board its 2.16x was measured on:
// 19.1 GiB of int8 codes plus the 11.3 GiB GGUF they are decoded from do not both fit, and
// the winning run was 99% resident, not 100%. Per-stack admission keeps that win and still
// has no cliff, because a DECLINED stack runs on the CPU rather than streaming -- the
// M-independent dequant that makes partial residency lose is then never paid at all. What
// is left is a blend of the 2.16x route and the CPU baseline, bounded below by the baseline
// at every RAM size. That is what a default has to be.
//
// A declined stack costs nothing at the seam, either: this backend's buffer type IS the CPU
// buffer type, so an op placed on the CPU beside an offloaded neighbour is a scheduler
// bookkeeping entry and not a copy.
//
// TWO budgets, and the second is not RAM. Every BO on a worker fd must live in that fd's
// low 4 GB IOVA window (the regcmd's address fields are 32-bit — rocket_op_iova_overflow),
// and the resident weights are split across the fds, so the aggregate ceiling on resident
// expert CODES is n_threads * 4 GB: 20 GB at the default 5 workers, which gpt-oss's 19.1 GiB
// sits just under. Running that window out mid-model produces exactly the streamed remainder
// the pre-flight exists to prevent, so it is a budget here and not a surprise at pack time.

// The resident native-quant EXPERT budget in bytes (0 = unlimited): ROCKET_MOE_CACHE_MB, or
// AUTO from MemAvailable minus the standard reserve.
//
// A much bigger appetite than the other weight caches, and it needs its own budget rather
// than the dense path's fixed 4GB default: a real MoE's expert stack is the bulk of the
// model (gpt-oss-20b: 19.1 GiB of int8 expert codes), and the GGUF it was ingested from must
// stay mapped -- MoE DECODE reads the active experts from it on the CPU every token, so it
// cannot be reclaimed. A blanket "unlimited" on a memory-tight board is a trap (these boards
// have no swap); a fixed default would be wrong on every board but one.
//
// ONE number, computed ONCE for the process. The pre-flight decides before any ingest and
// the runtime admission charges during it, and MemAvailable falls by exactly the bytes an
// ingest commits -- so a budget re-read per context would shrink under its own success, and
// the second llama_context of a llama-bench run would decline what the first admitted.
// The headroom the MoE auto budget holds back: KV cache, activations, general headroom.
// The 6 GiB floor of the shared rule, WITHOUT its 30%-of-RAM arm -- see rk_moe_ram_budget for
// why that arm would double-count the GGUF this route already charges per expert. Honours the
// same override knob, so a board that needs a different headroom sets it in one place.
static size_t rocket_moe_budget_reserve(void) {
    size_t reserve = (size_t)6144 << 20;
    if (const char * r = getenv("ROCKET_QUANT_RESIDENT_RESERVE_MB")) {
        size_t rb; if (rocket_parse_mb_budget("ROCKET_QUANT_RESIDENT_RESERVE_MB", r, &rb)) reserve = rb;
    }
    return reserve;
}

static size_t rk_moe_ram_budget(void) {
    static const size_t b = [] () -> size_t {
        const char * e = getenv("ROCKET_MOE_CACHE_MB");
        size_t v;
        if (e && *e && rocket_parse_mb_budget("ROCKET_MOE_CACHE_MB", e, &v)) {
            ROCKET_LOGI("[rocket] ROCKET_MOE_CACHE_MB=%s -> resident expert budget %s\n",
                        e, v ? "set" : "unlimited");
            return v;
        }
        const size_t avail = rocket_meminfo_bytes("MemAvailable");
        if (!avail) return (size_t)4096 << 20;                  // no signal -> conservative
        // NOT rocket_auto_budget_reserve(): that rule is max(6 GiB, 30% of RAM), and the 30%
        // arm exists to cover a resident set that DUPLICATES a still-mapped GGUF (the dense
        // F16/quant residency paths hold an anonymous copy of a weight the mmap still holds).
        // This route charges that same GGUF EXPLICITLY, per expert, in the admission estimate
        // -- so applying the 30% arm on top counts the mapping twice, and the double-count is
        // the whole gap between what the pre-flight will reserve and what the route can
        // actually hold. Measured on gpt-oss-20b, 31 GiB board: the shared rule gave a
        // 21.2 GB budget and 54 of 72 stacks; the route ran comfortably at ~25 GB committed,
        // and a 26 GB budget took 66 stacks with ZERO streaming and +19%/+22% (pp512/pp2048)
        // [HW sweep 2026-08-27, 600 MHz].
        //
        // What is left is the reserve's OTHER job -- KV cache, activations, general headroom
        // -- which is the 6 GiB floor, and that floor still binds on every board where the
        // 30% arm was not the larger of the two (16 GiB and under). So this changes the
        // budget only on the boards where the double-count was real.
        //
        // FLAT IS ALSO WHAT MAKES auto CONSERVATIVE ON A SMALL BOARD, so do not "fix" this
        // into a proportional reserve. A constant 6 GiB is 19% of a 32 GB board, 37.5% of
        // 16 GB and 75% of 8 GB: the smaller the board, the larger the fraction withheld,
        // until at 8 GB the budget is small enough that the pre-flight admits nothing and
        // the route effectively turns itself off. That is the direction to fail in, and it
        // is why the flatness is not an oversight to be tidied. All of the boards this has
        // run on are 31 GiB, so the small-board behaviour is arithmetic from this rule and
        // the measured charge, not a measurement [expected].
        const size_t reserve = rocket_moe_budget_reserve();
        return (avail > reserve) ? (avail - reserve) : ((size_t)256 << 20);
    }();
    return b;
}

// The per-fd IOVA window the resident weight BOs must fit inside, less the slack left for
// the shared per-shape scratch (in/out/regcmd BOs, one set per distinct (M,K,N,group) the
// bucket ladder produces) that lives in the same window.
#define RK_MOE_IOVA_PER_FD  ((size_t)4 << 30)
#define RK_MOE_IOVA_SLACK   ((size_t)256 << 20)

// The ledger. Process-wide because supports_op is a DEVICE method with no context handle --
// which is also the honest accounting: two llama_contexts on one board compete for the same
// RAM and the same fds, so a cumulative charge is right and a per-context one would
// double-admit. It is cleared when the last rocket backend is freed, so the fresh context
// llama-bench builds for every row starts from an empty ledger rather than from the
// exhausted one the previous row left behind.
//
// THE DECISION IS PROCESS-WIDE, THE RESIDENT COPY IS NOT. Each backend holds its own
// moe_i8_cache, so two live backends that run the same stack hold two resident copies, and
// a reservation charged once would let the second exceed the budget by a whole copy. So a
// stack records what ONE copy costs, how many copies are charged, and how many of those a
// live backend has claimed. The pre-flight charges the first copy; a backend claims a copy
// before its first expert of the stack is ingested (rk_moe_preflight_claim), taking the
// pre-flight's copy if it is unclaimed and charging a new one otherwise; and it releases its
// claims when it is freed, after its resident BOs are (rk_moe_preflight_close). The GGUF
// source is charged once per stack while any copy holds it: two backends on one model read
// one mapping. The key is rocket_weight_key's, which carries the source identity, so two
// models with the same tensor names are two stacks.
struct rk_moe_stack {
    bool   admitted = false;    // the placement decision supports_op returns, memoized
    size_t codes    = 0;        // one resident copy: int8 codes + scales (RAM)
    size_t src      = 0;        // the stack's GGUF source (RAM); 0 under all_src
    size_t iova     = 0;        // one resident copy's codes in the NPU IOVA window
    int    copies   = 0;        // copies charged to the ledger
    int    claimed  = 0;        // of those, copies a live backend has claimed
};
struct rk_moe_preflight {
    std::mutex mu;
    bool   frozen    = false;   // budgets resolved (lazily, so n_threads is already known)
    size_t ram       = 0;       // bytes; 0 = unlimited
    size_t iova      = 0;       // bytes; aggregate resident-code ceiling across the fds
    size_t ram_used  = 0;
    size_t iova_used = 0;
    size_t src_used  = 0;       // ROCKET_MOE_CHARGE_ALL_SOURCE: the whole mmapped weight
                                // buffer, charged once, whether or not a stack is placed
    bool   all_src   = false;   // resolved with the budgets
    std::unordered_set<const void *> src_bufs;   // weight buffers already charged
    size_t dense_i8  = 0;       // dense resident int8 BO bytes: they share i8_dev's windows
    int    n_workers = 0;       // published by the backend at init / set_n_threads
    int    live      = 0;       // live rocket backends; the ledger clears when this hits 0
    bool   announced = false;   // the "budget reached" line is printed once
    std::unordered_map<std::string, rk_moe_stack> stacks;   // stack key -> decision + copies
};
static rk_moe_preflight g_moe_pf;

// ROCKET_MOE_CHARGE_ALL_SOURCE: the corrected admission charge, OPT-IN, default off.
//
// The default charge below is per PLACED stack: int8 codes + scales + that stack's GGUF
// source bytes. A stack this pre-flight DECLINES is charged nothing at all -- and its
// experts are still read from the same mmap by the CPU path every micro-batch, so their
// source is just as unreclaimable as a placed stack's. The budget therefore says there is
// room after the true hot set has already crossed RAM, and the route places past the point
// where placing more pays. Setting this knob to 1 charges the whole mmapped weight buffer
// once, up front, and leaves only the codes and scales in the per-stack charge.
//
// WHY IT IS NOT THE DEFAULT. What the defect costs is not measurable on this board. The
// evidence for it is a ladder on ONE model, Qwen3-30B-A3B, where the 18000-21000 MB plateau
// (58-67 stacks, n=7) reads 1.046x against auto's 79 stacks (n=3) at 1.014x. That 3.2% gap
// is inside the 8-13% per-process spread this board shows at those rung depths, and the
// re-take that would settle it needs 27 rotated passes for 3 sigma (18.4 h) -- so it keeps
// exactly the support the original ladder gave it and can gain none [a prediction
// registered 2026-08-28, scored "unresolved -- bound fired"].
//
// AND THE CORRECTION MOVES BOTH MODEL CLASSES, IN OPPOSITE DIRECTIONS. On an
// expert-dominated model (Qwen3-30B-A3B: 29 of 30.5 B in the experts) the correction lands
// near 46 stacks, below the measured plateau and on its conservative side. On gpt-oss-20b it
// lands near 58 of the 63 that auto places [expected -- derived from the published 1.521
// charge factor, not measured] -- and that model's own measured ladder runs the other way:
// 66 stacks reads +4.3%/+5.1% and 71 reads +8.3%/+14.1% over the 63 auto takes, monotone,
// with no degradation. So making this the default would trade an unconfirmable gain on one
// architecture for an unconfirmable loss on another, decided by which model happened to be
// on the board. It ships as a knob until a model that actually reaches the scarcity regime
// can measure it. Inducing that regime with ballast does NOT work and must not be retried:
// the budget is MemAvailable minus the reserve, so the ballast is subtracted from the budget
// before it can be over-committed [HW sweep 2026-08-28, five rungs, no turn at any].
//
// Scope: the PRE-FLIGHT, which is what decides whether an op is claimed and therefore how
// many stacks are placed. A second live backend's copy of a placed stack is charged at its
// claim (rk_moe_preflight_claim) under either setting. The backend's own budget in
// rocket_moe_expert_resident is consulted only for a stack the pre-flight never admitted,
// which means ROCKET_MOE=1 forced mode, where reserving nothing is the documented behaviour.

// Reserve one expert stack. True iff the WHOLE stack fits both budgets, in which case it is
// charged. The answer is memoized per stack name because supports_op is asked again for
// every micro-batch, and an answer that drifted would move one op between backends between
// two prefills -- re-ingesting the stack it had already placed.
static bool rk_moe_preflight_admit(const std::string & key, int64_t K, int64_t N,
                                   int64_t n_expert, int group, size_t src_bytes,
                                   const void * src_buf, size_t src_buf_bytes) {
    // No stable name -> the resident cache has no key to hold this weight under and the
    // runtime would stream it. Decline rather than admit something we cannot reserve.
    if (key.empty() || n_expert <= 0 || group <= 0 || K <= 0 || N <= 0) return false;

    std::lock_guard<std::mutex> lk(g_moe_pf.mu);
    auto it = g_moe_pf.stacks.find(key);
    if (it != g_moe_pf.stacks.end()) return it->second.admitted;

    if (!g_moe_pf.frozen) {
        g_moe_pf.ram = rk_moe_ram_budget();
        int nw = g_moe_pf.n_workers;                 // what a live backend actually opened
        if (nw <= 0) nw = rocket_knob_int("ROCKET_N_THREADS", 5);   // the ctx default
        if (nw < 1) nw = 1;
        if (nw > 8) nw = 8;
        const size_t per_fd = RK_MOE_IOVA_PER_FD - RK_MOE_IOVA_SLACK;
        g_moe_pf.iova   = (size_t)nw * per_fd;
        g_moe_pf.all_src = rocket_knob_int("ROCKET_MOE_CHARGE_ALL_SOURCE", 0) != 0;
        g_moe_pf.frozen = true;
        ROCKET_LOGI("[moe-int8] residency pre-flight: %zuMB RAM budget, %zuMB NPU IOVA "
                    "across %d worker fds; %s\n",
                    g_moe_pf.ram >> 20, g_moe_pf.iova >> 20, nw,
                    g_moe_pf.all_src
                        ? "charging the whole mapped weight buffer's GGUF source"
                        : "the charge is an ESTIMATE: a declined stack's GGUF source is not "
                          "charged (ROCKET_MOE_CHARGE_ALL_SOURCE=1 charges the whole mapping)");
    }

    // The SAME per-expert charge the runtime admission uses (rocket_moe_expert_resident),
    // deliberately: the two must agree, and the runtime's own pre-check is skipped for a
    // stack this function admitted. int8 codes + the per-(channel, K-group) scales + the
    // expert's GGUF source bytes -- the source is charged because it is not reclaimable
    // here, MoE decode reads the active experts from it on the CPU every token.
    const size_t codes     = (size_t)N * (size_t)K;
    const size_t scales    = (size_t)N * (size_t)(K / group) * sizeof(float);
    const size_t iova_need = (size_t)n_expert * codes;

    // The two halves of the charge are tracked separately so the log reads the same either
    // way: ram_used is codes and scales, src_used is mmapped GGUF weights. What the knob
    // changes is WHAT the source half counts. Under the default it is this stack's own
    // source, charged only if this stack is admitted, so a declined stack's source is
    // charged to nobody. Under the knob it is the whole weight BUFFER this stack came from,
    // charged once on first sight and before any fit is tested.
    //
    // Per-stack source cannot be the fix, and the arithmetic says why: with uniform stacks
    // the k-th admission costs `k * (codes + scales + src)` either way, so moving the same
    // per-stack quantity earlier changes nothing at all. What the default misses is the
    // source of the stacks it never places, and the only quantity at this seam that covers
    // those is the buffer holding them.
    const size_t src_need   = (size_t)n_expert * src_bytes;
    const size_t codes_need = (size_t)n_expert * (codes + scales);
    if (g_moe_pf.all_src && src_buf && src_buf_bytes
        && g_moe_pf.src_bufs.insert(src_buf).second) {
        g_moe_pf.src_used += src_buf_bytes;
    }

    const size_t ram_need = codes_need + (g_moe_pf.all_src ? 0 : src_need);
    const bool fits_ram  = !g_moe_pf.ram
                         || g_moe_pf.ram_used + g_moe_pf.src_used + ram_need <= g_moe_pf.ram;
    const bool fits_iova = g_moe_pf.iova_used + g_moe_pf.dense_i8 + iova_need <= g_moe_pf.iova;
    const bool ok        = fits_ram && fits_iova;
    rk_moe_stack st;
    if (ok) {
        st.admitted = true;
        st.codes    = codes_need;
        st.src      = g_moe_pf.all_src ? 0 : src_need;
        st.iova     = iova_need;
        st.copies   = 1;                       // the first copy, unclaimed until a backend runs it
        g_moe_pf.ram_used  += st.codes;
        g_moe_pf.src_used  += st.src;
        g_moe_pf.iova_used += st.iova;
    } else if (!g_moe_pf.announced) {
        g_moe_pf.announced = true;
        // rocket_log, not GGML_LOG_*: llama-bench silences ggml's logger, and llama-bench is
        // the tool this placement is measured with. Say WHICH budget bound it, because the
        // two have different exits.
        ROCKET_LOGI("[moe-int8] resident budget reached after %zu expert stacks (%zuMB RAM "
                    "of which %zuMB is GGUF source, %zuMB IOVA) -- the rest of the stacks "
                    "stream to the NPU as fp16 where an expert receives at least %d rows "
                    "(ROCKET_MOE_STREAM_ROWS), and run on the CPU below that. %s\n",
                    g_moe_pf.stacks.size(),
                    (g_moe_pf.ram_used + g_moe_pf.src_used) >> 20,
                    g_moe_pf.src_used >> 20,
                    g_moe_pf.iova_used >> 20, rocket_moe_stream_rows(),
                    fits_ram ? "Bound by NPU IOVA: raise ROCKET_N_THREADS for more per-fd "
                               "window."
                             : "Bound by RAM: raise ROCKET_MOE_CACHE_MB if it is there.");
    }
    g_moe_pf.stacks[key] = st;
    return ok;
}

// Has this stack already been decided? supports_op is asked again for every node of every
// graph split, so the answer is looked up before the group probe that would otherwise be
// re-run to produce it.
static bool rk_moe_preflight_decided(const std::string & key, bool * admitted) {
    if (key.empty()) return false;
    std::lock_guard<std::mutex> lk(g_moe_pf.mu);
    auto it = g_moe_pf.stacks.find(key);
    if (it == g_moe_pf.stacks.end()) return false;
    *admitted = it->second.admitted;
    return true;
}

// What a backend may do with a stack's experts, asked once per (backend, stack) before the
// first of them is ingested. UNDECIDED: the pre-flight was never asked about this stack, which
// is ROCKET_MOE=1, where nothing is reserved and the backend's own budget decides. CLAIMED:
// this backend holds one charged copy and ingests without re-judging it. DECLINED: the stack
// does not fit the budget, and its op was claimed to stream (rocket_moe_stream_rows), so none
// of its experts is ingested. REFUSED: the op was placed, but every charged copy belongs to
// another live backend and a new one does not fit, so this backend streams the stack --
// slower, and never past the budget.
enum rk_moe_claim_e { RK_MOE_UNDECIDED = 0, RK_MOE_CLAIMED = 1, RK_MOE_REFUSED = 2, RK_MOE_DECLINED = 3 };
static int rk_moe_preflight_claim(const std::string & key) {
    if (key.empty()) return RK_MOE_UNDECIDED;
    std::lock_guard<std::mutex> lk(g_moe_pf.mu);
    auto it = g_moe_pf.stacks.find(key);
    if (it == g_moe_pf.stacks.end()) return RK_MOE_UNDECIDED;
    if (!it->second.admitted)        return RK_MOE_DECLINED;
    rk_moe_stack & st = it->second;
    if (st.claimed < st.copies) { st.claimed++; return RK_MOE_CLAIMED; }
    // A new copy pays its own codes and IOVA, and the source only if no copy holds it now.
    const size_t src_need  = st.copies ? 0 : st.src;
    const bool   fits_ram  = !g_moe_pf.ram || g_moe_pf.ram_used + g_moe_pf.src_used
                                              + st.codes + src_need <= g_moe_pf.ram;
    const bool   fits_iova = g_moe_pf.iova_used + g_moe_pf.dense_i8 + st.iova <= g_moe_pf.iova;
    if (!fits_ram || !fits_iova) return RK_MOE_REFUSED;
    g_moe_pf.ram_used  += st.codes;
    g_moe_pf.src_used  += src_need;
    g_moe_pf.iova_used += st.iova;
    st.copies++;
    st.claimed++;
    return RK_MOE_CLAIMED;
}

// Return one claimed copy: its codes and IOVA, and the source with the last copy. Called
// from rk_moe_preflight_close, after the backend's resident BOs are freed.
static void rk_moe_preflight_release_locked(const std::string & key) {
    auto it = g_moe_pf.stacks.find(key);
    if (it == g_moe_pf.stacks.end() || it->second.claimed <= 0) return;
    rk_moe_stack & st = it->second;
    st.claimed--;
    st.copies--;
    g_moe_pf.ram_used  -= st.codes;
    g_moe_pf.iova_used -= st.iova;
    if (st.copies == 0) g_moe_pf.src_used -= st.src;
}

// Backend lifetime. The ledger tracks what is COMMITTED, so it is cleared when the last
// backend that could be holding those bytes goes away -- otherwise llama-bench's second row
// would inherit the first row's exhausted budget and place every expert on the CPU.
static void rk_moe_preflight_open(int n_workers) {
    std::lock_guard<std::mutex> lk(g_moe_pf.mu);
    if (g_moe_pf.live == 0) {
        g_moe_pf.stacks.clear();
        g_moe_pf.src_bufs.clear();
        g_moe_pf.ram_used = g_moe_pf.iova_used = g_moe_pf.src_used = 0;
        g_moe_pf.frozen = g_moe_pf.announced = false;
    }
    if (n_workers > 0) g_moe_pf.n_workers = n_workers;
    g_moe_pf.live++;
}
// Called once the backend's resident expert BOs are freed: its claimed copies go back to the
// ledger, so a backend that outlives this one is not refused on memory that is free, and the
// ledger is only cleared (by the next open) once no backend can still hold resident bytes.
static void rk_moe_preflight_close(const std::unordered_map<std::string, int> & claims) {
    std::lock_guard<std::mutex> lk(g_moe_pf.mu);
    for (const auto & kv : claims)
        if (kv.second == RK_MOE_CLAIMED) rk_moe_preflight_release_locked(kv.first);
    if (g_moe_pf.live > 0) g_moe_pf.live--;
}
// The dense resident int8 weights (ROCKET_INT8_RESIDENT) live in the same i8_dev as the experts,
// so in the same per-fd IOVA windows, and they are packed lazily while the expert stacks are
// reserved up front. Admitting a dense weight into window a stack has reserved would fail that
// stack's own ingest later, half resident -- the loss the pre-flight exists to prevent -- so a
// dense weight takes only what the reservations leave, and the rest of the dense weights stream
// on fp16. Before any stack has been judged there is no reservation to protect.
static bool rk_moe_preflight_dense_admits(size_t bytes) {
    std::lock_guard<std::mutex> lk(g_moe_pf.mu);
    return !g_moe_pf.frozen || !g_moe_pf.iova_used
        || g_moe_pf.iova_used + g_moe_pf.dense_i8 + bytes <= g_moe_pf.iova;
}
static void rk_moe_preflight_dense_charge(size_t bytes) {
    std::lock_guard<std::mutex> lk(g_moe_pf.mu);
    g_moe_pf.dense_i8 += bytes;
}
static void rk_moe_preflight_dense_release(size_t bytes) {
    std::lock_guard<std::mutex> lk(g_moe_pf.mu);
    g_moe_pf.dense_i8 -= bytes < g_moe_pf.dense_i8 ? bytes : g_moe_pf.dense_i8;
}
// A worker count set through the public API after init. No effect once the budgets are
// frozen (the first supports_op), which is the same "call before graph compute" contract
// ggml_backend_rocket_set_n_threads already documents for the worker pools themselves.
static void rk_moe_preflight_set_workers(int n_workers) {
    if (n_workers <= 0) return;
    std::lock_guard<std::mutex> lk(g_moe_pf.mu);
    g_moe_pf.n_workers = n_workers;
}

// Round an expert's ragged row count up to a coarse bucket. TWO hard constraints meet here,
// and one bucket satisfies both:
//
//  - M%4 is a HW contract. The resident paths reject an unaligned M outright, because an
//    unaligned M does not merely tile badly -- it MISCOMPUTES (the matmul's rows are the
//    conv's spatial height, and a height below 4 is broken silicon geometry). A router
//    hands out whatever row count it likes, so this is the shape that actually occurs.
//    Pad rows quantize to zero and contribute nothing.
//  - The driver caches its resident scratch per (M,K,N,group) in a FIXED-SIZE table (32
//    slots), each slot holding its own NPU BOs. A distinct M per (expert, layer,
//    micro-batch) would exhaust that table partway through a single forward pass, after
//    which every remaining expert's matmul returns -1 and degrades to the CPU -- which
//    reads as "the win didn't materialize", not as a bug.
//
// M_e is rounded up to a rung of a FIXED ladder with two steps per octave, starting at the
// granule (default 16):
//
//     16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096, ...
//
// Two properties, and both are the whole point:
//
//   BOUNDED BY CONSTRUCTION. An expert's rows never exceed the micro-batch (a token routes to
//   an expert at most once), so at the default floor -ub 512 reaches 11 rungs and -ub 2048 15.
//   A model with two expert shapes (gate/up and down) therefore asks for at most 22 slots at
//   -ub 512 and 30 at -ub 2048: inside the driver's 32-slot table, and bounded with no state
//   that can be got wrong. Past -ub 2048 a two-shape model can exceed the table. Both
//   128-expert models measured reach 29-30 at -ub 2048 under llama-bench's prompt
//   (Qwen3-30B-A3B and Inkling-2-Mini: some expert receives more than 1536 of a micro-batch's
//   2048 rows), and the library recycled no slot in either run [HW sweep 2026-11-24, RK1].
//   ROCKET_MOE_M_BUCKET=64 drops the four lowest rungs.
//
//   PADDING IS CAPPED. A rung is at most 1.5x the one below, so a bucket never exceeds M by
//   more than ~33%, and is ~15% over on average. Pad rows quantize to zero and contribute
//   nothing to the result, but the GEMM still computes and reads them back, so they are paid
//   in full and the cap matters.
//
// This REPLACES an adaptive granule that doubled whenever the distinct-slot count neared the
// cap, and that design had a fatal RATCHET. The slot set it counted never shrinks -- moe_slots
// records every shape ever requested, whatever librocketnpu has since recycled -- so once the
// set passed the cap, the "do we still have headroom" test could never become true again. Every subsequent new bucket therefore
// doubled the granule, in a loop, until it hit its 4096 ceiling on the very first overflow.
// After that a 356-row expert computed 4096 rows: 88% of every expert GEMM was padding, and the
// native route measured 6.11 t/s at pp2048 where it should be several times that. The bug was
// invisible without an explicit padded-row counter, because nothing failed -- it just quietly
// did 8x the arithmetic. A fixed ladder cannot ratchet, because there is nothing to adapt.
static inline uint64_t rk_moe_slot_key(int Mb, int K, int N) {
    return ((uint64_t)(uint32_t)Mb << 42) | ((uint64_t)(uint32_t)K << 21) | (uint32_t)N;
}
// The ladder itself: the smallest rung at or above M, from a granule g (a power of two >= 4,
// see the env reader). The fp16 route's GEMM takes it too.
static inline int rk_moe_rung(int g, int M) {
    if (M <= g) return g;
    for (int p = g; p <= (1 << 22); p *= 2) {
        // The 1.5x rung between p and 2p, rounded up onto the planners' M%4 rule. That
        // rounding is load-bearing at a small granule: at g=4 the raw rung would be 6, which
        // the resident int8 planner refuses (-1) and the expert would silently fall back to
        // fp16.
        const int mid = (p + p / 2 + 3) & ~3;
        if (M <= mid)   return mid;
        if (M <= p * 2) return p * 2;
    }
    return (M + 3) & ~3;                            // absurd M: still M%4-legal
}
static int rocket_moe_bucket_m(ggml_backend_rocket_context * ctx, int M, int K, int N) {
    if (ctx->moe_m_granule == 0) ctx->moe_m_granule = rocket_moe_m_bucket_env();
    const int Mb = rk_moe_rung(ctx->moe_m_granule, M);

    // Track the distinct (M,K,N) slots we have asked librocketnpu for. Purely diagnostic now
    // that the ladder bounds them -- but warn once if we ever near its 32-slot table. Past it the
    // library recycles the least recently used slot (rocket_slot_get), so shapes that cycle
    // through more than 32 slots free and re-allocate scratch BOs on every miss, and an
    // allocation that fails (rki_ctx_scratch returns NULL) degrades that expert to fp16. Both
    // read as "the win didn't materialize" rather than as a fault. The table belongs to i8_dev,
    // which only these experts use unless ROCKET_INT8_RESIDENT also puts dense int8 weights in
    // it, and this count does not see those shapes. So the warning fires on the 33rd shape,
    // where recycling starts, and at 28 when the dense path shares the table; either way on
    // the one insert that adds that shape. Shapes past 2^21 cannot be packed into the key;
    // they are far outside any real model, so skip the accounting rather than mis-key it.
    if (K < (1 << 21) && N < (1 << 21)) {
        const bool   added = ctx->moe_slots.insert(rk_moe_slot_key(Mb, K, N)).second;
        const size_t n     = ctx->moe_slots.size();
        if (added && (n == 28 || n == 33)) {
            const bool shared = rocket_knob_int("ROCKET_INT8_RESIDENT", 0) > 0;
            if (n == (shared ? 28u : 33u))
                GGML_LOG_WARN("[moe-int8] %zu distinct (M,K,N) scratch slots%s: past librocketnpu's "
                              "32 it recycles the least recently used, re-allocating scratch on "
                              "every miss. Raise ROCKET_MOE_M_BUCKET to collapse them.\n", n,
                              shared ? ", sharing the table with ROCKET_INT8_RESIDENT's weights" : "");
        }
    }
    return Mb;
}

// Fetch (or build) expert `e`'s resident int8 weight. Returns nullptr to tell the caller to
// stream this expert on the fp16 dequant path -- over budget, IOVA window full, no stable
// weight name, or an undecodable type. All of those are SAFE: the fp16 route reads the
// untouched GGUF source (the native path never madvises it away; see below).
//
// ADMISSION ONLY, no eviction, and that is the correct policy rather than a missing feature:
// prefill touches EVERY expert EVERY micro-batch, so there is no hotness for an eviction
// policy to exploit -- the only thing that decides how much of the dequant tax is removed
// is the total resident bytes.
//
// Removing 60% of the tax is NOT worth 60% of the win, though. What a streamed expert keeps
// paying is M-independent, so the remainder's share of the wall grows as the prefill shortens,
// and under 16-32 rows an expert it costs more than the CPU does. That is why the placement
// decision is taken in supports_op, before any of this runs -- see rk_moe_preflight_admit and
// rocket_moe_stream_rows. Under the default this path is reached with the stack already reserved,
// or declined and streaming whole; the budget test below is the ROCKET_MOE=1 arm's, and the
// fallbacks past it are the ones no pre-flight can predict.
static const rocket_moe_i8_expert * rocket_moe_expert_resident(
        ggml_backend_rocket_context * ctx, const ggml_tensor * as, const std::string & base,
        int64_t e, int K, int N, int group) {
    if (ctx->i8_dev_failed) return nullptr;
    if (!ctx->i8_dev) {
        // Shared with the dense W8A8 resident path (same device, same worker fds). More
        // worker fds is also more IOVA: the 4GB window is PER FD, and the expert stack of
        // a real MoE is tens of GB, so the fan-out is what makes any of it resident at all.
        ctx->i8_dev = rocket_i8_ctx_create(ctx->n_threads);
        if (!ctx->i8_dev) { ctx->i8_dev_failed = true; return nullptr; }
    }

    // Key on (weight key, expert index). `base` is rocket_weight_key(as), computed once per op
    // by the caller, and it names the whole [K,N,n_expert] stack, so a key without the index
    // would serve expert 0's tiles for every expert's matmul -- correct arithmetic on the
    // wrong weights.
    if (base.empty()) return nullptr;                  // no stable identity -> fp16 route
    std::string key = base + "/e";
    key += std::to_string((long long)e);               // appended, not prepended: glibc_compat.c

    auto it = ctx->moe_i8_cache.find(key);
    if (it != ctx->moe_i8_cache.end()) {
        if (it->second.K == K && it->second.N == N && it->second.group == group)
            return &it->second;                        // reused across every M (M-independent)
        // Genuine shape/group change. The expert cache charges a SECOND counter (the
        // mmapped GGUF bytes that must stay resident beside the codes), so that one is
        // uncharged here rather than inside the shared helper.
        ctx->moe_charged_bytes -= it->second.charged;
        ctx->moe_n_resident--;
        rocket_i8_ctx * dev = ctx->i8_dev;
        rk_cache_evict(ctx->moe_i8_cache, it, ctx->moe_i8_resident_bytes,
                       [dev](rocket_moe_i8_expert & ent) { rocket_i8_weights_free(dev, ent.w); });
    }
    if (ctx->moe_i8_full) { ctx->moe_streamed_keys.insert(key); return nullptr; }

    // This backend's claim on the stack's resident copy, taken once, before its first expert
    // is ingested (see rk_moe_preflight_claim). A refused or declined one streams the whole
    // stack here.
    auto cl = ctx->moe_claims.find(base);
    if (cl == ctx->moe_claims.end()) {
        // The slot first and the claim second, so an allocation that throws cannot strand a
        // charged copy the backend never recorded and so would never release.
        cl = ctx->moe_claims.emplace(base, (int)RK_MOE_UNDECIDED).first;
        cl->second = rk_moe_preflight_claim(base);
        if (cl->second == RK_MOE_REFUSED)
            ROCKET_LOGI("[moe-int8] %s is placed, but another live backend holds its resident "
                        "copy and a second one does not fit the residency budget -- this "
                        "backend streams its experts via dequant->fp16\n", base.c_str());
    }
    if (cl->second == RK_MOE_REFUSED || cl->second == RK_MOE_DECLINED) {
        ctx->moe_streamed_keys.insert(key);
        return nullptr;
    }

    // Charge the budget for the int8 codes, the group scales, AND the expert's GGUF source
    // bytes (as->nb[2] is exactly one expert's payload).
    //
    // The source is NOT reclaimable here the way a dense resident weight's is. llama.cpp
    // MMAPS the GGUF, so it lives in page cache -- which a large anonymous allocation will
    // happily evict -- and MoE DECODE reads the active experts from it on the CPU every
    // token, so evicting it means faulting the expert back from NVMe per token. Both copies
    // have to coexist, so both are charged.
    //
    // This is a PROXY, and it under-charges when residency is partial: a streamed expert's
    // source still occupies page cache but is charged to nobody. It is deliberately the
    // conservative direction to be wrong in, and it is what keeps a full-residency model
    // honest -- when every expert is resident the charge is exact. Charging the int8 bytes
    // alone is what turns "19.1 GiB of gpt-oss int8 experts fits a 31 GiB board" into a
    // thrash: it does fit, but only by evicting the 11 GiB GGUF it was made from.
    //
    // A stack this backend CLAIMED from the pre-flight is not re-judged here. The claim holds
    // one charged copy of the whole [K,N,n_expert] stack against the same formula, and it is
    // what makes the placement safe: half-ingesting an admitted stack -- some experts
    // resident, the rest streaming an M-independent dequant -- is exactly the loss the
    // pre-flight exists to prevent. Re-testing the same estimate here could only refuse on
    // the rounding between an estimate and the true packed footprint.
    const int    nG  = (int)(K / group);
    const size_t est = (size_t)N * K + (size_t)N * nG * sizeof(float) + (size_t)as->nb[2];
    if (cl->second != RK_MOE_CLAIMED
        && ctx->moe_cache_budget != 0
        && ctx->moe_charged_bytes + est > ctx->moe_cache_budget) {
        ctx->moe_i8_full = true;                       // latch: the rest streams on fp16
        ctx->moe_streamed_keys.insert(key);
        // On the rocket_log channel, NOT GGML_LOG_*: llama-bench SILENCES ggml's logger, and
        // llama-bench is precisely the tool this path is measured with -- a split that only
        // prints under llama-cli is a split nobody sees when it matters.
        ROCKET_LOGI("[moe-int8] resident budget reached at %ld experts (%zuMB on the NPU, "
                    "%zuMB charged incl. the GGUF source) -- the remaining experts stream via "
                    "dequant->fp16 (raise ROCKET_MOE_CACHE_MB, or ROCKET_N_THREADS for more "
                    "per-fd IOVA)\n",
                    ctx->moe_n_resident, ctx->moe_i8_resident_bytes >> 20,
                    ctx->moe_charged_bytes >> 20);
        return nullptr;
    }

    if (ctx->moe_n_resident == 0) {
        char budget[32];
        if (ctx->moe_cache_budget) snprintf(budget, sizeof(budget), "%zuMB", ctx->moe_cache_budget >> 20);
        else                       snprintf(budget, sizeof(budget), "unlimited");
        ROCKET_LOGI("[rocket] MoE native-quant experts ON: %s -> int8, group=%d (nKt=%d), "
                    "resident budget %s (ROCKET_MOE_NATIVE=0 for the fp16 dequant route)\n",
                    ggml_type_name(as->type), group, nG, budget);
    }

    // Ingest ONCE: GGUF quant blocks -> int8 codes + per-(channel, group) scales. Into the
    // context's grow-only scratch: the codes are consumed by the pack below (which scatters
    // them into the resident NPU BOs) and then dropped, so only the scales are kept.
    const char * W_src = (const char *)as->data + (size_t)e * as->nb[2];
    rk_scratch(ctx->moe_ingest_codes, (size_t)N * K);
    rk_scratch(ctx->moe_ingest_scales, (size_t)N * nG);
    const double t_ingest = rocket_now_ms();
    if (!rocket_moe_ingest_int8(W_src, as->type, N, K, group,
                                ctx->moe_ingest_codes.data(), ctx->moe_ingest_scales.data())) {
        ctx->moe_streamed_keys.insert(key);            // undecodable type -> fp16 route
        return nullptr;
    }
    const double t_pack = rocket_now_ms();
    ctx->moe_ingest_ms += t_pack - t_ingest;

    rocket_i8_weights * rw = rocket_i8_weights_pack_gw(
            ctx->i8_dev, rocket_hw_current()->max_tile, K, N,
            ctx->moe_ingest_codes.data(), group);
    ctx->moe_pack_ms += rocket_now_ms() - t_pack;
    if (!rw) {                                         // IOVA/alloc exhausted
        ctx->moe_i8_full = true;
        ctx->moe_streamed_keys.insert(key);
        ROCKET_LOGI("[moe-int8] NPU IOVA window full at %ld experts / %zuMB -- the remaining "
                    "experts stream via dequant->fp16 (more workers = more per-fd IOVA: "
                    "ROCKET_N_THREADS)\n",
                    ctx->moe_n_resident, ctx->moe_i8_resident_bytes >> 20);
        return nullptr;
    }
    // rw holds resident NPU BOs and the cache entry stores it as a raw pointer with no
    // destructor, so it is owned from here until the map holds it: everything between this
    // line and the insert can allocate (the slot set, the scale copy, the map node) and a
    // throw would otherwise strand the BOs.
    rocketraii::scope_guard rw_guard([&] { rocket_i8_weights_free(ctx->i8_dev, rw); });
    // The pack planned its scratch at the canonical tile M; register that slot so the
    // bucket accounting sees it (it competes for the same 32-slot table).
    if (K < (1 << 21) && N < (1 << 21))
        ctx->moe_slots.insert(rk_moe_slot_key(rocket_hw_current()->max_tile, K, N));

    // The BUDGET pre-check used an estimate; the running total uses the weight's TRUE
    // resident NPU-BO footprint (queried from the packed weight) plus the same source
    // charge, so the cap tracks what memory is actually committed.
    const size_t bytes   = rocket_i8_weights_bytes(rw);
    const size_t charged = bytes + (size_t)as->nb[2];
    rocket_moe_i8_expert ent;
    ent.w = rw;
    // Copied out of the shared ingest scratch (it is reused by the next expert); the scales
    // are the only host-side state a resident expert keeps -- the codes now live on the NPU.
    ent.b_scale.assign(ctx->moe_ingest_scales.begin(),
                       ctx->moe_ingest_scales.begin() + (size_t)N * nG);
    ent.K = K; ent.N = N; ent.group = group; ent.bytes = bytes; ent.charged = charged;
    auto & slot = (ctx->moe_i8_cache[key] = std::move(ent));
    rw_guard.dismiss();
    ctx->moe_i8_resident_bytes += bytes;
    ctx->moe_charged_bytes     += charged;
    ctx->moe_n_resident++;

    // NOTE: deliberately NO ROCKET_PREPACK_MADVISE reclaim of the GGUF source here, unlike
    // the dense resident paths. Two reasons, either alone sufficient: MoE DECODE reads the
    // active experts from that source on the CPU every token, and under partial residency
    // the experts that did NOT go resident need it for their fp16 route -- and the source
    // is one [K,N,n_expert] mapping shared by all of them.

    if (rocket_debug_on())
        GGML_LOG_DEBUG("[moe-int8] +%-30s K=%5d N=%5d group=%3d  resident=%zuMB (%ld experts)\n",
                       key.c_str(), K, N, group, ctx->moe_i8_resident_bytes >> 20,
                       ctx->moe_n_resident);
    // The ingest is lazy, so it lands inside the FIRST prefill -- and on a real MoE that is
    // thousands of experts and tens of GB of decode + NPU-BO scatter, i.e. minutes. A silent
    // multi-minute stall at the first token reads as a hang, so tick every 256 experts, and
    // carry the elapsed time so the tick is a progress RATE and not just a sign of life.
    else if ((ctx->moe_n_resident % 256) == 0)
        ROCKET_LOGI("[moe-int8] ingesting experts to int8: %ld done, %zuMB resident, %.0fs elapsed\n",
                    ctx->moe_n_resident, ctx->moe_i8_resident_bytes >> 20,
                    (ctx->moe_ingest_ms + ctx->moe_pack_ms) / 1000.0);
    return &slot;
}

// Bucket a MUL_MAT_ID's (slot, token) rows by expert id: the CPU reference's matrix_rows, as
// a counting sort. Pass 1 counts rows per expert into off[x+1], a prefix sum turns the counts
// into each expert's contiguous span [off[x], off[x+1]), and pass 2 fills slot[] and tok[] in
// that order. Within an expert, rows keep (token, slot) order.
//
// A NEGATIVE id skips its slot, and that slot's dst row is zeroed here: ggml.h's contract is
// that an id of -1 skips the slot and zeroes the matching row of the result, which is what the
// CPU backend does. Every negative id is read the same way. The CPU backend asserts on one
// other than -1, and none of them can index an expert. A skipped row enters no bucket, so the
// spans total fewer rows than n_used * n_tokens.
//
// A DUPLICATE id (one expert chosen by two slots of one token) needs nothing: each (slot,
// token) is its own row of the bucket with its own dst row, so the expert's GEMM computes both.
//
// Returns false on an id at or above n_expert, a malformed graph that supports_op cannot see
// because ids is data. dst rows already zeroed by then are left so; the graph fails.
static bool rk_moe_bucket_rows(const ggml_tensor * ids, int64_t n_expert, ggml_tensor * dst,
                               std::vector<int32_t> & off, std::vector<int32_t> & slot,
                               std::vector<int32_t> & tok) {
    const int64_t n_used   = ids->ne[0];
    const int64_t n_tokens = ids->ne[1];
    auto id_at = [&](int64_t e, int64_t t) {
        return *(const int32_t *)((const char *)ids->data + t * ids->nb[1] + e * ids->nb[0]);
    };
    off.assign((size_t)n_expert + 1, 0);
    for (int64_t t = 0; t < n_tokens; t++) {
        for (int64_t e = 0; e < n_used; e++) {
            const int32_t x = id_at(e, t);
            if (x < 0) {
                memset((char *)dst->data + t * dst->nb[2] + e * dst->nb[1], 0,
                       (size_t)dst->ne[0] * sizeof(float));
                continue;
            }
            if (x >= n_expert) return false;
            off[(size_t)x + 1]++;
        }
    }
    for (int64_t x = 0; x < n_expert; x++) off[(size_t)x + 1] += off[(size_t)x];
    const int32_t n_rows = off[(size_t)n_expert];
    slot.resize((size_t)n_rows);
    tok.resize((size_t)n_rows);
    std::vector<int32_t> cur(off.begin(), off.end() - 1);   // per-expert write cursor
    for (int64_t t = 0; t < n_tokens; t++) {
        for (int64_t e = 0; e < n_used; e++) {
            const int32_t x = id_at(e, t);
            if (x < 0) continue;
            const int32_t p = cur[(size_t)x]++;
            slot[(size_t)p] = (int32_t)e;
            tok[(size_t)p]  = (int32_t)t;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// MUL_MAT_ID (MoE routed-expert FFN)
//
// llama.cpp lowers every mixture-of-experts gate/up/down projection to one
// GGML_OP_MUL_MAT_ID op:
//     as  (src0) -> [K, N, n_expert]                 the per-expert weight matrices
//     b   (src1) -> [K, ne11, n_tokens]              the input activations (ne11 = 1 or n_used)
//     ids (src2) -> [n_expert_used, n_tokens] (i32)  which expert each token-slot picks
//     dst        -> [N, n_expert_used, n_tokens]
// and, for every (slot e in 0..n_used, token t):
//     x         = ids[e, t]                          (the selected expert)
//     dst[:,e,t] = as[:,:,x] @ b[:, e % ne11, t]     (zero when x is negative)
//
// The dense MUL_MAT handler can't run this: the weight is selected per row by a
// runtime index, so the op is n_expert independent small GEMMs whose row counts
// depend on the routing. This handler reproduces the CPU reference's row-grouping
// (ggml_compute_forward_mul_mat_id): bucket the (slot,token) rows by their expert
// id, then for each expert with a nonzero bucket gather its rows into a dense
// [M_e,K] activation tile, run [M_e,K] x [N,K]^T on the NPU, and scatter the [M_e,N]
// result back to each row's dst slot.
//
// TWO weight routes, chosen per expert:
//
//   NATIVE-QUANT (a GGUF-quantized expert, the default under ROCKET_MOE=1). The expert's
//   quant blocks were ingested ONCE into int8 codes that live in NPU BOs, so the call
//   quantizes only the activation (per row, per K-group) and runs the resident group-wise
//   int8 matmul, which returns fp32 with every scale already applied. No host dequant, no
//   weight scatter -- which IS the win; see the native-quant section above.
//
//   fp16 (an F16/F32/BF16 expert, an expert that did not fit the resident budget, or
//   ROCKET_MOE_NATIVE=0). The weight is dequantized to fp16 per micro-batch and run
//   through the multicore fp16 GEMM -- the original route, kept as the fallback and as the
//   A/B baseline. For an op that declares an accumulator below F16 (llama.cpp does, on every
//   NVFP4 expert stack) the dequant runs under the power-of-two pre-scale, which bounds every
//   fp16 intermediate by K; see rocket_weight_to_fp16_pow2. The native route needs nothing
//   for it: its K-group partials are int32 and their combine is fp32.
//
// Faithful to the reference within each route's numeric envelope -- proven by
// test-rocket-moe (cosine vs the CPU backend, on both routes) and the per-model
// differential-PPL / greedy-match gates.
//
// Returns 0 on success. A failed NPU job degrades that ONE expert (native -> fp16 -> CPU),
// never aborting the graph; nonzero is returned only on a malformed graph (an id at or above
// n_expert, which supports_op cannot see because ids is data). A negative id skips its slot;
// see rk_moe_bucket_rows.
static int ggml_backend_rocket_mul_mat_id(ggml_backend_rocket_context * ctx, ggml_tensor * dst) {
    const ggml_tensor * as  = dst->src[0];   // experts [K, N, n_expert]
    const ggml_tensor * b   = dst->src[1];   // input   [K, ne11, n_tokens]
    const ggml_tensor * ids = dst->src[2];   // ids     [n_used, n_tokens] i32

    const int64_t K        = as->ne[0];
    const int64_t N        = as->ne[1];
    const int64_t n_expert = as->ne[2];
    const int64_t ne11     = b->ne[1];       // b's expert-slot dim (1 broadcasts, or n_used)
    const ggml_type wt     = as->type;
    // An op declaring an accumulator below F16 takes the fp16 route's weight through the
    // power-of-two pre-scale, F16 included, so it never reads an F16 expert zero-copy.
    const bool  prescale   = rocket_op_prescale(dst);
    const bool  w_is_f16   = (wt == GGML_TYPE_F16) && !prescale;

    // --- bucket (slot,token) rows by expert id (the reference's matrix_rows) ---
    std::vector<int32_t> & off  = ctx->moe_expert_off;
    std::vector<int32_t> & slot = ctx->moe_row_slot;
    std::vector<int32_t> & tok  = ctx->moe_row_tok;
    if (!rk_moe_bucket_rows(ids, n_expert, dst, off, slot, tok)) return 1;   // malformed graph

    const size_t nb_b_slot = b->nb[1];    // stride over b's expert-slot dim
    const size_t nb_b_tok  = b->nb[2];    // stride over b's token dim
    const size_t nb_d_slot = dst->nb[1];  // stride over dst's slot dim
    const size_t nb_d_tok  = dst->nb[2];  // stride over dst's token dim

    // Scatter one expert's [M_e,N] fp16 result (undoing the per-row activation
    // scale, with the weight's pre-scale folded into it) into each row's dst[:, slot, tok].
    // Its rows are distinct (slot, token) pairs, so the chunks write disjoint destinations.
    auto scatter_fp16 = [&](const ggml_fp16_t * C16, const float * scales, int64_t r0, int64_t M_e) {
        rk_rows_fanout(rk_moe_chunks(M_e * N), M_e, [&](int, int64_t a, int64_t z) {
            for (int64_t r = a; r < z; r++) {
                float * drow = (float *)((char *)dst->data + tok[r0 + r] * nb_d_tok + slot[r0 + r] * nb_d_slot);
                rk_unpack_row(C16 + (size_t)r * N, drow, N, scales[r]);
            }
        });
    };
    // Scatter a [M_e,N] f32 result: the native route's, or a CPU fallback's (no scale).
    auto scatter_f32 = [&](const float * Cf, int64_t r0, int64_t M_e) {
        rk_rows_fanout(rk_moe_chunks(M_e * N), M_e, [&](int, int64_t a, int64_t z) {
            for (int64_t r = a; r < z; r++) {
                float * drow = (float *)((char *)dst->data + tok[r0 + r] * nb_d_tok + slot[r0 + r] * nb_d_slot);
                memcpy(drow, Cf + (size_t)r * N, (size_t)N * sizeof(float));
            }
        });
    };

    // --- native-quant route: is it available for THIS op? ---
    // Only a GGUF-quantized expert has a per-micro-batch dequant to delete, so an F16
    // expert stays on the fp16 route (int8 would cost accuracy and buy nothing). int8's
    // weight k-group is 32, stricter than the N%16 supports_op gate, so self-guard it.
    // rocket_moe_pick_group returns 0 when no legal K-group exists, which also disables it.
    const bool native_type = rocket_moe_native_on() && ggml_is_quantized(wt)
                          && (K % 32 == 0) && (N % 32 == 0);
    const int  group = native_type ? rocket_moe_pick_group((int)K, (int)N) : 0;
    const int  nG    = group > 0 ? (int)(K / group) : 0;

    // ROCKET_MM_PROFILE: split this op into gather / quant / GEMM / scatter, and count the
    // rows the M-bucket padding makes us compute and throw away. See g_moeprof.
    const bool prof = rocket_convprof_on();
    if (prof) { rocket_moeprof_arm(); g_moeprof.calls++; }

    // ROCKET_MOE_COSINE: probe ONE expert per op against the fp64 CPU reference, rotating the
    // chosen expert across ops so the sample sweeps every layer, every projection and the
    // whole expert set instead of camping on expert 0. See rocket_moe_cosine_on.
    const bool cos_probe = rocket_moe_cosine_on() && group > 0;
    static long   cos_op     = 0;
    const int64_t cos_expert = cos_probe ? (cos_op++ % n_expert) : -1;

    // The stack's cache key, once per op: it samples the weight's bytes (rocket_weight_key),
    // and the experts below all share it.
    const std::string moe_base = group > 0 ? rocket_weight_key(as) : std::string();

    // --- per-expert GEMM ---
    for (int64_t e = 0; e < n_expert; e++) {
        const int64_t r0 = off[e], r1 = off[e + 1];
        const int64_t M_e = r1 - r0;
        if (M_e == 0) continue;   // this expert got no tokens this micro-batch

        const char * W_src = (const char *)as->data + e * as->nb[2];   // expert weight [N,K]

        // This expert's input row r, where the graph left it. The native route quantizes it
        // from there.
        auto src_row = [&](int64_t r) -> const float * {
            const int64_t i11 = slot[r0 + r] % ne11;   // b's slot (broadcast when ne11==1)
            const int64_t i12 = tok[r0 + r];
            return (const float *)((const char *)b->data + i12 * nb_b_tok + i11 * nb_b_slot);
        };
        // The M_e rows gathered into a dense [M_e,K] f32 tile, which the fp16 route, the CPU
        // fallbacks and the cosine probe read. Gathered on first use.
        // Every buffer below is grow-only (rk_scratch): the router hands each expert a different
        // M_e, and a plain resize() would shrink the vector for a small expert and zero the tail
        // again for the next large one, a write of bytes that are then written a second time.
        float * gathered = nullptr;
        auto dense_rows = [&]() -> const float * {
            if (gathered) return gathered;
            const double t_gather = prof ? rocket_now_ms() : 0.0;
            float * Af32 = rk_scratch(ctx->moe_Af32, (size_t)M_e * K);
            rk_rows_fanout(rk_moe_chunks(M_e * K), M_e, [&](int, int64_t a, int64_t z) {
                for (int64_t r = a; r < z; r++)
                    memcpy(Af32 + (size_t)r * K, src_row(r), (size_t)K * sizeof(float));
            });
            if (prof) g_moeprof.gather += rocket_now_ms() - t_gather;
            return gathered = Af32;
        };

        // ---- route 1: NATIVE-QUANT (resident int8 codes, group-wise scales) ----
        if (group > 0) {
            // NB: the one-time ingest happens inside this call on an expert's first touch.
            // It is timed separately (ctx->moe_ingest_ms) and is deliberately NOT part of
            // any per-call bucket below -- folding a minutes-long startup cost into a
            // per-micro-batch line would make every phase unreadable.
            const rocket_moe_i8_expert * rw = rk_breaker_allow(ctx->brk_i8)
                ? rocket_moe_expert_resident(ctx, as, moe_base, e, (int)K, (int)N, group)
                : nullptr;
            if (rw) {
                // Bucket M (>= M_e, %4) -- both a HW contract and what keeps the driver's
                // fixed-size resident-scratch table from filling. Pad rows quantize to zero
                // and contribute nothing; their output rows are computed and discarded.
                const int Mb = rocket_moe_bucket_m(ctx, (int)M_e, (int)K, (int)N);
                int8_t * qA      = rk_scratch(ctx->moe_qA, (size_t)Mb * K);
                float  * a_scale = rk_scratch(ctx->moe_a_scale, (size_t)Mb * nG);
                float  * Cgw     = rk_scratch(ctx->moe_Cgw, (size_t)Mb * N);
                if (Mb > M_e) {   // the scratch is reused across experts -> clear the pad
                    memset(qA + (size_t)M_e * K, 0, (size_t)(Mb - M_e) * K);
                    std::fill(a_scale + (size_t)M_e * nG, a_scale + (size_t)Mb * nG, 1.0f);
                }
                rocket_quant_act_int8_grouped_rows(src_row, qA, M_e, K, group, a_scale);

                // The primitive applies a_scale[m,g]*b_scale[n,g] to each K-group's int32
                // partial INSIDE the readback loop the integer partials already force, and
                // hands back fp32 -- so there is nothing left to convert or rescale here.
                // Do not add a pass over the output: that is exactly the cost this design
                // avoids (+0.6% as fused, vs the ~2.8ms a separate pass was projected at).
                const double t_gemm = prof ? rocket_now_ms() : 0.0;
                const int rc = rocket_matmul_int8_prepacked_gw(
                        ctx->i8_dev, Mb, (int)K, (int)N, qA,
                        a_scale, rw->b_scale.data(), Cgw, rw->w);
                rk_breaker_note(ctx->brk_i8, rc, "MoE resident int8");
                if (prof) {
                    g_moeprof.gemm += rocket_now_ms() - t_gemm;
                    g_moeprof.gemms++;
                    g_moeprof.rows_used     += M_e;   // the rows the router actually asked for
                    g_moeprof.rows_computed += Mb;    // the rows the bucketed GEMM ran
                }
                if (rc == 0) {
                    // Faithfulness probe (ROCKET_MOE_COSINE=1): one expert per op, rotating,
                    // against the fp64 CPU reference. See rocket_moe_cosine_on.
                    if (cos_probe && e == cos_expert) {
                        float * Cf32 = rk_scratch(ctx->moe_Cf32, (size_t)M_e * N);
                        rocket_cpu_matmul_slice(dense_rows(), (const void *)W_src, wt, Cf32, M_e, N, K);
                        const double c = rocket_cosine_f32(Cgw, Cf32, (size_t)M_e * N);
                        if (!g_moecos_armed) { atexit(rocket_moecos_dump); g_moecos_armed = 1; }
                        g_moecos.sum += c;
                        if (c < g_moecos.min) g_moecos.min = c;
                        g_moecos.n++;
                        // Report as we go, not only at exit. atexit is not enough: the host may
                        // never exit cleanly (llama-cli drops into an interactive loop after
                        // generating, so a harness has to kill it), and a diagnostic that only
                        // prints on a graceful shutdown is a diagnostic you do not get.
                        if ((g_moecos.n % 24) == 0) rocket_moecos_dump();
                    }
                    const double t_sc = prof ? rocket_now_ms() : 0.0;
                    scatter_f32(Cgw, r0, M_e);   // first M_e rows; pad discarded
                    if (prof) g_moeprof.scatter += rocket_now_ms() - t_sc;
                    continue;
                }
                // A driver decline here (a re-pack request, or an exhausted scratch table)
                // is not a wrong answer -- it fails closed. Degrade THIS expert to the fp16
                // route below, and say so once: silently reverting mid-prefill is exactly
                // how a lost win gets mistaken for a bug.
                static std::atomic<bool> warned_gw{false};
                if (!warned_gw.exchange(true) || rocket_debug_on()) {
                    GGML_LOG_WARN("[moe-int8] resident group-wise matmul declined (rc=%d) for "
                                  "expert=%lld M=%d K=%lld N=%lld group=%d -> fp16 route for it\n",
                                  rc, (long long)e, Mb, (long long)K, (long long)N, group);
                }
            }
            // rw == nullptr: admission declined this expert (budget / IOVA / no stable
            // name). It streams on the fp16 route below -- correct, just at the streaming
            // cost. rocket_moe_expert_resident has already recorded and logged the split.
        }

        // ---- route 2: fp16 (dequant per micro-batch) ----
        // One timer for the whole route, charged on every way out of it (the two CPU
        // fallbacks `continue`, the normal path falls through), because what matters is the
        // total that streaming still costs -- not which of its steps it was spent in.
        const double t_fp16 = prof ? rocket_now_ms() : 0.0;
        rocketraii::scope_guard fp16_timer([&] {
            if (prof) { g_moeprof.fp16 += rocket_now_ms() - t_fp16; g_moeprof.fp16_gemms++; }
        });

        // The streaming context caches scratch BOs per (M,K,N), so the row count goes up the
        // native route's ladder here too: a distinct M per expert would allocate a slot per call.
        const int64_t Mp = rk_moe_rung(rocket_moe_m_bucket_env(), (int)M_e);   // %4; pad rows = 0
        ggml_fp16_t * A16 = rk_scratch(ctx->moe_A16, (size_t)Mp * K);
        if (Mp > M_e)   // clear the pad rows (moe_A16 is reused, so they may be stale)
            memset(A16 + (size_t)M_e * K, 0, (size_t)(Mp - M_e) * K * sizeof(ggml_fp16_t));
        float * scales = rk_scratch(ctx->moe_scales, (size_t)M_e);
        rocket_pack_activations_rows(src_row, A16, M_e, K, scales, rk_moe_chunks(M_e * K));

        // expert weight slice [N,K]: F16 zero-copy, else dequant->fp16 (F32/BF16/quant), under
        // the pre-scale when the op declares an accumulator below F16
        const ggml_fp16_t * Bp;
        int w_pow2 = 0;                           // Bp holds the expert's weight * 2^-w_pow2
        if (w_is_f16) {
            Bp = (const ggml_fp16_t *)W_src;
        } else {
            ggml_fp16_t * B16 = rk_scratch(ctx->moe_B16, (size_t)N * K);
            const bool ok = prescale
                ? rocket_weight_to_fp16_pow2(W_src, wt, N, K, B16, &w_pow2)
                : rocket_weight_to_fp16(W_src, wt, N, K, B16);
            if (ok) {
                Bp = B16;
            } else {
                // undecodable weight (supports_op gates the types, so this is defensive):
                // CPU-fallback this expert straight from the raw weight.
                float * Cf32 = rk_scratch(ctx->moe_Cf32, (size_t)M_e * N);
                ctx->n_cpu_fallbacks++;
                rocket_cpu_matmul_slice(dense_rows(), (const void *)W_src, wt, Cf32, M_e, N, K);
                scatter_f32(Cf32, r0, M_e);
                continue;
            }
        }

        // NPU GEMM: C[Mp,N] = A[Mp,K] * Bp[N,K]^T, N fanned across the worker fds.
        ggml_fp16_t * C16 = rk_scratch(ctx->moe_C16, (size_t)Mp * N);
        bool tried_mt = false;
        const int rc = rk_fp16_gemm(ctx, (int)Mp, (int)K, (int)N, A16, Bp, C16, &tried_mt);
        if (rc != 0) {
            // Degrade this expert to a correct CPU matmul (from the original f32
            // inputs, ignoring the scaled A16) rather than aborting the graph.
            // An expert the open breakers sent here directly was already announced.
            if (tried_mt)
                GGML_LOG_ERROR("%s: the fp16 GEMM failed (%d) expert=%lld M_e=%lld K=%lld N=%lld"
                               " -> CPU fallback for this expert\n",
                               __func__, rc, (long long)e, (long long)M_e, (long long)K, (long long)N);
            float * Cf32 = rk_scratch(ctx->moe_Cf32, (size_t)M_e * N);
            ctx->n_cpu_fallbacks++;
            rocket_cpu_matmul_slice(dense_rows(), (const void *)W_src, wt, Cf32, M_e, N, K);
            scatter_f32(Cf32, r0, M_e);
            continue;
        }
        rk_fold_pow2(scales, M_e, w_pow2);
        scatter_fp16(C16, scales, r0, M_e);
    }
    ctx->route_ops["moe"]++;   // an expert that fell back counts in n_cpu_fallbacks instead
    return 0;
}

// The diagnostic aggregates (g_convprof, g_i8prof, g_moeprof, g_moecos, g_rk76_fe and its
// shape table, g_fatiming, g_facheck) and the profiling-only statics beside them are
// process-wide and written without locks. One backend's graph_compute is serial, but two
// backend instances are not serialized against each other, so while any of those probes is
// armed the whole graph_compute runs under one process lock. An armed probe already perturbs
// the timing it reports; what it must not do is race. Unarmed, the lock is never taken.
static std::mutex g_diag_mu;
static bool rocket_diag_serialize(void) {
    static const bool v = rocket_convprof_on() || rocket_fatiming_on() || rocket_facheck_on()
                       || rocket_moe_cosine_on()
#ifdef ROCKET_DIAGNOSTICS
                       || rocket_verify_on() || rocket_cpu_forward_on() || rocket_trace_on()
                       || getenv("ROCKET_AB") || getenv("ROCKET_DUMP")
#endif
                       ;
    return v;
}


// ---------------------------------------------------------------------------
// Repacked-weight sources (ggml-cpu CPU_REPACK coexistence)
// ---------------------------------------------------------------------------
// ggml-cpu's repack extra buffer type keeps quantized weights in an interleaved,
// non-host CPU_REPACK buffer for its fast decode kernels. The NPU cannot read that
// layout. A model loader that still holds the original (GGUF, mmapped) bytes of such a
// tensor registers them here, through the "ggml_backend_rocket_register_weight_source"
// proc address. The loader must keep those bytes mapped while the tensor lives, and must
// unregister the tensor (data == nullptr) before it frees it.
//
// supports_buft then also accepts CPU_REPACK, supports_op declines any op one of whose
// sources lives in a non-host buffer with no registered source, and graph_compute
// points each reading node's src at a private copy of that tensor, whose ->data is the
// registered bytes, for the duration of the split (restored on every way out of it). So every
// read of weight data in this backend -- the fp16/int8/int4/MoE/CPU-fallback paths alike --
// sees the original layout. Decode (M < rocket_min_m) is declined by supports_op and stays on
// the CPU's repacked copy.
//
// The model's own tensor is never written. It is shared by every context on the model, so
// writing its ->data would hand the original bytes to another context's CPU split, which reads
// them through the repacked kernels, and two rocket backends would restore each other's
// pointer. A node belongs to one graph, and one graph is computed by one thread at a time.
//
// The scheduler reaches a repacked weight's op through its weight branch, which asks
// supports_buft + supports_op and never op_offload (op_offload is only consulted for a host
// buffer). So `--no-op-offload` does not keep a registered weight's matmul on the CPU.
struct rocket_wsrc_entry {
    const void * data;
    size_t       nbytes;
    std::string  name;
};
static std::mutex g_wsrc_mu;
static std::unordered_map<const ggml_tensor *, rocket_wsrc_entry> g_wsrc;
static std::atomic<size_t> g_wsrc_count{0};

static void ggml_backend_rocket_register_weight_source(const ggml_tensor * t, const void * data, size_t nbytes) {
    if (!t) return;
    std::lock_guard<std::mutex> lk(g_wsrc_mu);
    if (data == nullptr) {
        g_wsrc.erase(t);
    } else {
        g_wsrc[t] = rocket_wsrc_entry{ data, nbytes, std::string(t->name) };
    }
    g_wsrc_count.store(g_wsrc.size(), std::memory_order_release);
}

static bool rocket_buft_is_repack(ggml_backend_buffer_type_t buft) {
    if (!buft) return false;
    const char * n = ggml_backend_buft_name(buft);
    return n && strcmp(n, "CPU_REPACK") == 0;
}

// The tensor (or the tensor it views) lives in a buffer whose bytes this backend cannot
// read directly.
static bool rocket_tensor_needs_source(const ggml_tensor * t) {
    const ggml_tensor * base = t->view_src ? t->view_src : t;
    return base->buffer && !ggml_backend_buffer_is_host(base->buffer);
}

// Registered original bytes for t (offset for a view), or nullptr. The entry must still
// describe the same tensor (name and size). That catches a tensor struct reused for a
// DIFFERENT weight. It cannot catch the same model reloaded into a reused struct, whose names
// and sizes all match, which is why the host must unregister before it frees.
static const void * rocket_tensor_source(const ggml_tensor * t) {
    const ggml_tensor * base = t->view_src ? t->view_src : t;
    const size_t offs = t->view_src ? t->view_offs : 0;
    if (g_wsrc_count.load(std::memory_order_acquire) == 0) return nullptr;
    std::lock_guard<std::mutex> lk(g_wsrc_mu);
    auto it = g_wsrc.find(base);
    if (it == g_wsrc.end()) return nullptr;
    if (it->second.nbytes != ggml_nbytes(base) || it->second.name != base->name) return nullptr;
    if (offs + ggml_nbytes(t) > it->second.nbytes) return nullptr;
    return (const char *)it->second.data + offs;
}

static bool rocket_op_sources_readable(const ggml_tensor * op) {
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        const ggml_tensor * s = op->src[i];
        if (!s) continue;
        if (rocket_tensor_needs_source(s) && !rocket_tensor_source(s)) return false;
    }
    return true;
}

static enum ggml_status ggml_backend_rocket_graph_compute_impl(ggml_backend_t backend, ggml_cgraph * cgraph);

static enum ggml_status ggml_backend_rocket_graph_compute(ggml_backend_t backend, ggml_cgraph * cgraph) {
    if (g_wsrc_count.load(std::memory_order_acquire) == 0) {
        return ggml_backend_rocket_graph_compute_impl(backend, cgraph);
    }
    // One copy per distinct source, so two nodes that read one weight still share its pointer.
    // Heap-held: a node keeps the address while the map grows.
    std::unordered_map<const ggml_tensor *, std::unique_ptr<ggml_tensor>> copies;
    struct src_slot { ggml_tensor * node; int j; ggml_tensor * orig; };
    std::vector<src_slot> swapped;
    // A guard rather than a call after the compute: a std::bad_alloc from the compute's scratch
    // growth must not leave a node pointing at a copy that has been freed.
    rocketraii::scope_guard restore([&] {
        for (auto it = swapped.rbegin(); it != swapped.rend(); ++it) it->node->src[it->j] = it->orig;
    });
    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_tensor * node = cgraph->nodes[i];
        // A no-op node never reads its sources' bytes here. A view of a weight is replaced
        // where it is read, through its own view_src and offset.
        if (node->op == GGML_OP_NONE || node->op == GGML_OP_RESHAPE || node->op == GGML_OP_VIEW
            || node->op == GGML_OP_PERMUTE || node->op == GGML_OP_TRANSPOSE) {
            continue;
        }
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            ggml_tensor * s = node->src[j];
            if (!s || !rocket_tensor_needs_source(s)) continue;
            std::unique_ptr<ggml_tensor> & copy = copies[s];
            if (!copy) {
                const void * p = rocket_tensor_source(s);
                if (!p) {
                    GGML_LOG_ERROR("[rocket] %s: source %s of %s (%s) lives in a %s buffer with no registered "
                                   "original bytes\n", __func__, s->name, node->name, ggml_op_name(node->op),
                                   ggml_backend_buffer_name(s->view_src ? s->view_src->buffer : s->buffer));
                    return GGML_STATUS_FAILED;
                }
                copy = std::make_unique<ggml_tensor>(*s);
                copy->data = const_cast<void *>(p);
            }
            swapped.push_back({ node, j, s });      // recorded before the write, so it is undone
            node->src[j] = copy.get();
        }
    }
    return ggml_backend_rocket_graph_compute_impl(backend, cgraph);
}

static enum ggml_status ggml_backend_rocket_graph_compute_impl(ggml_backend_t backend, ggml_cgraph * cgraph) {
    ggml_backend_rocket_context * ctx = (ggml_backend_rocket_context *)backend->context;
    std::unique_lock<std::mutex> diag_lk(g_diag_mu, std::defer_lock);
    if (rocket_diag_serialize()) diag_lk.lock();
    const int  n    = cgraph->n_nodes;
    const bool fuse = rocket_fuse_on();
    ctx->graph_epoch++;   // retires the previous call's activation memo (rk_int_act, rk76_act)

    // ROCKET_DEBUG_GRAPH=1: one line per graph_compute call (per scheduler split)
    // listing its MUL_MATs + src1 -- to see whether Q/K/V (or other projections)
    // co-occur in a single split (fusable) or are isolated by interleaved CPU ops
    // (reshape/norm/rope) into separate splits (NOT fusable from a backend). Separate
    // env from ROCKET_DEBUG so it isn't drowned by the per-worker affinity logging.
    if (rocket_debug_graph_on()) {
        int nmm = 0;
        for (int i = 0; i < n; i++) if (cgraph->nodes[i]->op == GGML_OP_MUL_MAT) nmm++;
        // Assemble the whole census as one string and emit it in a single log call:
        // a host callback may prefix each call (timestamp/level), which would otherwise
        // fragment a line built from many GGML_LOG_* calls.
        char buf[80];
        snprintf(buf, sizeof(buf), "[GRAPH] split: %d nodes, %d matmuls:", n, nmm);
        std::string line = buf;
        for (int i = 0; i < n; i++) {
            const ggml_tensor * nd = cgraph->nodes[i];
            if (nd->op == GGML_OP_MUL_MAT) {
                line += ' ';
                line += nd->src[0]->name[0] ? nd->src[0]->name : "(noname)";
                snprintf(buf, sizeof(buf), "(src1=%p)", (void *)nd->src[1]);
                line += buf;
            }
        }
        GGML_LOG_DEBUG("%s\n", line.c_str());
    }

    // A fused group computes several MUL_MAT nodes at once; mark them so the
    // main loop skips them when it reaches their indices.
    std::vector<bool> fused_done(fuse ? (size_t)n : 0, false);

    for (int i = 0; i < n; i++) {
        ggml_tensor * node = cgraph->nodes[i];
        if (fuse && fused_done[i]) continue;
        switch (node->op) {
            case GGML_OP_MUL_MAT: {
                // Gather the later MUL_MATs in this split that share src1 and are
                // fusable into one combined-N matmul. The split is rocket-only and
                // src1 is a constant split input, so computing several members at
                // this position (reading the shared src1, writing each member's own
                // dst) is order-independent and hazard-free: nothing in the split
                // rewrites src1, and a member's output is only consumed after its
                // original index. (See the fusion note above.)
                if (fuse && rocket_node_fusable(node)) {
                    ggml_tensor * group[ROCKET_MAX_FUSE];
                    int           gidx[ROCKET_MAX_FUSE];
                    int           ng = 0;
                    group[ng] = node; gidx[ng] = i; ng++;
                    for (int j = i + 1; j < n && ng < ROCKET_MAX_FUSE; j++) {
                        ggml_tensor * nj = cgraph->nodes[j];
                        if (!fused_done[j] && nj->op == GGML_OP_MUL_MAT
                            && nj->src[1] == node->src[1] && rocket_node_fusable(nj)
                            && rocket_nodes_fuse_together(node, nj)) {
                            group[ng] = nj; gidx[ng] = j; ng++;
                        }
                    }
                    if (ng >= 2) {
                        if (rocket_debug_on()) {
                            // One string, one log call (see the [GRAPH] census note above).
                            char buf[80];
                            snprintf(buf, sizeof(buf), "[FUSE] %d matmuls share src1=%p:",
                                     ng, (void *)node->src[1]);
                            std::string line = buf;
                            for (int g = 0; g < ng; g++) {
                                line += ' ';
                                line += group[g]->src[0]->name[0] ? group[g]->src[0]->name : "(noname)";
                                snprintf(buf, sizeof(buf), "(N=%lld)", (long long)group[g]->src[0]->ne[1]);
                                line += buf;
                            }
                            GGML_LOG_DEBUG("%s\n", line.c_str());
                        }
                        if (ggml_backend_rocket_mul_mat_group(ctx, group, ng) == 0) {
                            for (int g = 0; g < ng; g++) fused_done[gidx[g]] = true;
                            break;   // group handled; other members skipped via fused_done
                        }
                        // fusion failed -> run `node` per-node below; the other
                        // members aren't marked done, so they run individually too.
                    }
                }
                ggml_backend_rocket_mul_mat(ctx, node);
                break;
            }
            case GGML_OP_MUL_MAT_ID:
                if (ggml_backend_rocket_mul_mat_id(ctx, node) != 0) {
                    GGML_LOG_ERROR("%s: MUL_MAT_ID handler failed\n", __func__);
                    return GGML_STATUS_FAILED;
                }
                break;
            case GGML_OP_FLASH_ATTN_EXT:
                if (ggml_backend_rocket_flash_attn(ctx, node) != 0) {
                    GGML_LOG_ERROR("%s: FLASH_ATTN_EXT handler failed\n", __func__);
                    return GGML_STATUS_FAILED;
                }
                break;
            case GGML_OP_NONE:
            case GGML_OP_RESHAPE:
            case GGML_OP_VIEW:
            case GGML_OP_PERMUTE:
            case GGML_OP_TRANSPOSE:
                break;   // no-ops on a view of already-computed data
            default:
                GGML_LOG_ERROR("%s: unsupported op %s\n", __func__, ggml_op_name(node->op));
                return GGML_STATUS_FAILED;
        }
    }
    return GGML_STATUS_SUCCESS;
}

// The vtables below (ggml_backend_i / ggml_backend_device_i / ggml_backend_reg_i) and the
// structs that carry them use C++20 designated initializers, so each function binds to its
// slot by NAME. Only the slots this backend fills are named, and every other slot is NULL,
// which ggml reads as an unimplemented optional slot. So a slot ggml inserts, or a change to
// a slot left NULL, compiles unchanged. A filled slot that ggml renames, retypes or reorders
// is a compile error.
//
// Naming cannot see a NEW slot that ggml requires. ggml announces a change to these structs
// with a GGML_BACKEND_API_VERSION bump, so a version not yet audited against
// ggml-backend-impl.h warns, and GGML_ROCKET_STRICT_ABI (the CMake option CI builds with)
// turns the warning into an error. To admit a version, audit the three vtables below and add
// it to the condition. Version 3 (llama.cpp b11351) inserted alloc_buffer_n and
// get_alloc_size_n into ggml_backend_buffer_type_i, a vtable this backend never fills:
// get_buffer_type hands out the host's own CPU buffer type.
#if GGML_BACKEND_API_VERSION != 2 && GGML_BACKEND_API_VERSION != 3
#  define ROCKET_STR_(x) #x
#  define ROCKET_STR(x)  ROCKET_STR_(x)
#  pragma message("ggml-rocket: this host's GGML_BACKEND_API_VERSION is " ROCKET_STR(GGML_BACKEND_API_VERSION))
#  if defined(GGML_ROCKET_STRICT_ABI)
#    error "ggml-rocket: unaudited GGML_BACKEND_API_VERSION (audited: 2, 3). Audit the vtables against ggml-backend-impl.h, then admit it."
#  else
#    warning "ggml-rocket is checked against GGML_BACKEND_API_VERSION 2 and 3 only. The build continues. If the ROCKET device misbehaves, report it at https://github.com/gregordinary/ggml-rocket/issues"
#  endif
#endif

// -Wextra's -Wmissing-field-initializers flags every slot left unnamed, which is the point of
// naming only the filled ones. These bracket the three vtables and nothing else.
#define ROCKET_VTABLE_BEGIN _Pragma("GCC diagnostic push") \
                            _Pragma("GCC diagnostic ignored \"-Wmissing-field-initializers\"")
#define ROCKET_VTABLE_END   _Pragma("GCC diagnostic pop")

ROCKET_VTABLE_BEGIN
static const ggml_backend_i rocket_backend_i = {
    .get_name      = ggml_backend_rocket_get_name,
    .free          = ggml_backend_rocket_free,
    .graph_compute = ggml_backend_rocket_graph_compute,
};
ROCKET_VTABLE_END

static ggml_guid_t ggml_backend_rocket_guid(void) {
    // any fixed 16-byte GUID ("ROCK" + random)
    static ggml_guid guid = { 0x52,0x4f,0x43,0x4b, 0x88,0x12,0x4f,0x3a,
                              0x9b,0x55,0x21,0xee, 0x73,0x0c,0x6d,0x42 };
    return &guid;
}

// ---------------------------------------------------------------------------
// device interface
// ---------------------------------------------------------------------------
static const char * ggml_backend_rocket_device_get_name(ggml_backend_dev_t dev) {
    (void)dev; return "ROCKET";
}
// The part is DETECTED, not compiled in -- rocket_hw_current() is what the matmul dispatch
// branches on -- so this is where llama.cpp's device list learns which SoC it is actually
// running on. Formatted once, in a static's initializer so that two threads asking first get
// one finished string: the return type is a borrowed pointer with no lifetime, and the profile
// does not change under a running process.
static const char * ggml_backend_rocket_device_get_description(ggml_backend_dev_t dev) {
    (void)dev;
    struct desc_text {
        char s[96];   // headroom: the driver name is a build-time string
        desc_text() {
            const struct rocket_hw_profile * hw = rocket_hw_current();
            char part[16] = "Rockchip";
            if (hw && hw->name) {   // the profile spells it "rk3588"; the device list wants "RK3588"
                size_t i = 0;
                for (; i + 1 < sizeof(part) && hw->name[i]; i++)
                    part[i] = (char)toupper((unsigned char)hw->name[i]);
                part[i] = '\0';
            }
            // Name the driver this build actually reaches, not a literal: the same source
            // runs over mainline `rocket` and over the vendor `rknpu` BSP driver through an
            // external submit provider, and a device listing that names the wrong one is
            // worst on the BSP boards, where which kernel path is live is the whole question.
            snprintf(s, sizeof(s), "%s NPU (%s)", part, rocket_driver_name());
        }
    };
    static const desc_text desc;
    return desc.s;
}
// The NPU has no private memory -- it computes out of system DRAM through mapped BOs.
// Reporting 0/0 is not the neutral answer it looks like: llama.cpp's device auto-fit reads
// memory_free, concludes nothing fits, and prints "failed to fit params to free device
// memory ... abort" before falling back to the normal path and running correctly anyway.
// Report what the device can actually use. MemAvailable counts the mmapped GGUF's
// reclaimable pages as free, which is the right answer for a backend whose weights ARE
// host pages. If /proc/meminfo is unreadable there is nothing honest to report, so the
// zeroes stand.
static void ggml_backend_rocket_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    (void)dev;
    const char * fields[2] = { "MemTotal", "MemAvailable" };
    size_t v[2];
    rocket_meminfo_read(fields, v, 2);   // one pass over /proc/meminfo, not two
    *total = v[0];
    *free  = v[1];
    if (*free > *total) *free = *total;   // MemAvailable is an estimate, not a subset by construction
}
static enum ggml_backend_dev_type ggml_backend_rocket_device_get_type(ggml_backend_dev_t dev) {
    (void)dev; return GGML_BACKEND_DEVICE_TYPE_ACCEL;
}
// caps.mmap_support arrived in ggml 0.25 with no API-version bump, so naming it directly would not
// compile against an older host. This sets it when the host's header has it and compiles to
// nothing when not.
// True, because the weights are read in place from the host's own (mmapped) CPU buffers. llama.cpp
// turns mmap off for a whole model when a device of it reports false, though today it asks only
// its GPU devices and skips an ACCEL one.
template <typename caps_t>
static auto rocket_caps_set_mmap(caps_t & caps, int) -> decltype(caps.mmap_support = true, void()) {
    caps.mmap_support = true;
}
template <typename caps_t>
static void rocket_caps_set_mmap(caps_t &, long) {}

static void ggml_backend_rocket_device_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    props->name        = ggml_backend_rocket_device_get_name(dev);
    props->description  = ggml_backend_rocket_device_get_description(dev);
    props->type         = ggml_backend_rocket_device_get_type(dev);
    props->device_id    = nullptr;   // no PCI/UUID identity to report; the caller may not have zeroed it
    ggml_backend_rocket_device_get_memory(dev, &props->memory_free, &props->memory_total);
    props->caps = {};
    props->caps.async                = false;
    props->caps.host_buffer          = false;
    props->caps.buffer_from_host_ptr = true;
    props->caps.events               = false;
    rocket_caps_set_mmap(props->caps, 0);
}
static ggml_backend_t ggml_backend_rocket_device_init(ggml_backend_dev_t dev, const char * params) {
    (void)dev; (void)params; return ggml_backend_rocket_init();
}
static ggml_backend_buffer_type_t ggml_backend_rocket_device_get_buffer_type(ggml_backend_dev_t dev) {
    (void)dev; return ggml_backend_cpu_buffer_type();
}
static ggml_backend_buffer_t ggml_backend_rocket_device_buffer_from_host_ptr(
        ggml_backend_dev_t dev, void * ptr, size_t size, size_t max_tensor_size) {
    (void)dev; (void)max_tensor_size; return ggml_backend_cpu_buffer_from_ptr(ptr, size);
}

// ggml's precision contract (ggml.h, [TAG_GGML_PREC]). A graph may declare, per op, the least
// precision an implementation may use, and a backend that cannot meet a declaration has to
// decline the op, so the scheduler places it where it can be met. The declarations live in
// op_params:
//
//   MUL_MAT, MUL_MAT_ID  [0]  accumulator: the result must be accumulated at least this wide
//   MUL_MAT, MUL_MAT_ID  [3]  src1: the activation may be converted to nothing below this rank
//   MUL_MAT              [1]  hint: GGML_HINT_SRC0_IS_HADAMARD, src0 is a Walsh-Hadamard matrix
//   FLASH_ATTN_EXT       [3]  accumulator
//
// The ranks, highest first, are F32 (10), BF16 (15), F16 (20), Q8 (30) and Q4 (40), and 0 means
// nothing was declared. A larger value is a LOWER rank, so a route meets a declaration when its
// own value is no larger. ggml before 0.25 names only 0 and F32, so the ranks are spelled here
// to build against every host; on those hosts nothing writes the src1 slot and it reads 0.
enum : int32_t {
    RK_PREC_UNDECLARED = 0,
    RK_PREC_F32        = 10,
    RK_PREC_BF16       = 15,
    RK_PREC_F16        = 20,
    RK_PREC_Q8         = 30,
    RK_PREC_Q4         = 40,
};

// The lowest rank a claimed MUL_MAT / MUL_MAT_ID can convert its activation to. It is the worst
// route the op may take, not the likeliest, because every route falls back to the fp16 one on a
// decline and the int8 / int4 routes are tried first: an op this gate accepts must be computable
// at the declared rank whichever of them ends up running it.
//   - the fp16 route converts src1 to fp16                                       -> F16
//   - ROCKET_INT8 / ROCKET_INT4 quantize an F16/F32/BF16 weight's activation     -> Q8 / Q4
//   - the RK3576's only route is W8A8                                            -> Q8
//   - the native MoE route quantizes a GGUF-quantized expert's activation per
//     (row, K-group) to int8                                                     -> Q8
// ROCKET_BF16's route keeps src1 at bf16, and still falls back to fp16, so it adds nothing here.
static int32_t rocket_src1_route_rank(const ggml_tensor * op) {
    const bool a_quant = ggml_is_quantized(op->src[0]->type);
    if (rocket_rk3576_selected()) return RK_PREC_Q8;
    if (op->op == GGML_OP_MUL_MAT_ID) {
        return (a_quant && rocket_moe_native_on()) ? RK_PREC_Q8 : RK_PREC_F16;
    }
    if (!a_quant && rocket_int4_mode_on()) return RK_PREC_Q4;
    if (!a_quant && rocket_int8_mode_on()) return RK_PREC_Q8;
    return RK_PREC_F16;
}

// Does this MUL_MAT / MUL_MAT_ID declare an accumulator below F16, so that its fp16 routes take
// the power-of-two weight pre-scale (rocket_weight_to_fp16_pow2)? Only an op rocket_prec_declines
// admits reaches compute, so at compute this is an admitted BF16 declaration.
static bool rocket_op_prescale(const ggml_tensor * op) {
    const int32_t acc = ggml_get_op_params_i32(op, 0);
    return acc != RK_PREC_UNDECLARED && acc < RK_PREC_F16;
}

// Does this MUL_MAT / MUL_MAT_ID declare a precision no route here meets?
//
// THE ACCUMULATOR. F32 is declined. No matmul route guarantees an fp32 result: the fp16 route
// writes an fp16 C and, with ROCKET_KACC on (its default), sums the K-partials in fp16 on the
// DPU; the RK3576's W8A8 route writes int8 through a per-column requant; and the bf16, int8 and
// int4 routes, which do write fp32 or int32, fall back to the fp16 route on a decline. An
// accumulator declared F16 is met by all of them.
//
// BF16 is met by a ggml-QUANTIZED weight on the RK3588, and declined for every other weight.
// What BF16 adds over F16 is range: fp16's 11-bit significand is wider than bf16's 8, so an fp16
// route meets it wherever nothing overflows. Every route a quantized weight can take holds that:
//   - the native MoE route sums each K-group's partial in int32 and combines them in fp32 on the
//     host (rocket_matmul_int8_prepacked_gw), with no fp16 step;
//   - the fp16 routes -- dense streaming, dense resident (ROCKET_QUANT_RESIDENT), and the MoE
//     fallback for an expert the native route declines or cannot hold -- dequantize under the
//     power-of-two pre-scale, which keeps the weight below 1 so every fp16 product sum, KACC
//     partial and output is bounded by K. K is capped at RK_PRESCALE_MAX_K, fp16's largest
//     finite value, so the bound is a guarantee and not a typical case;
//   - the CPU fallback computes in f32.
// A quantized weight never reaches the bf16, int8 or int4 modes or the fused group, which take
// no pre-scale. An F16, F32 or BF16 weight does reach them, so it stays declined, and so does any
// weight on the RK3576, whose only route quantizes to int8 through a per-column requant.
// llama.cpp declares BF16 on every MUL_MAT and MUL_MAT_ID whose weight is NVFP4: the GGUF keeps
// each tensor's global scale as a separate F32 tensor, so the raw product runs to fp16's limit and
// past it. Hosts before a3869501 apply the scale in a later op; see THE QUANTIZATION SCALES.
//
// THE ACTIVATION. Declined when the declared rank is above rocket_src1_route_rank. llama.cpp
// declares F32 for Mistral4's routed-expert down-projection, whose activation "can exceed F16
// range"; the CUDA, Vulkan and WebGPU backends decline that op, and on an fp16 route its
// overflow would reach the output as inf. A GGUF can also declare a rank per weight
// (llama_prec_policy, from general.tensor_extra), so this is not specific to one model.
//
// THE HADAMARD HINT. Declined. The CPU backend evaluates a Hadamard-tagged matmul as a fast
// Walsh-Hadamard transform, O(n log n) a row and exact in f32; here it would be a dense n x n
// fp16 GEMM. llama.cpp tags the rotation it applies around a QUANTIZED KV cache (-ctk / -ctv
// with a quantized type) and DeepSeek's lightning indexer; with an F16 cache it builds none.
//
// THE QUANTIZATION SCALES. Declined. From llama.cpp a3869501 (2026-11-27) an NVFP4 or FP8 weight's
// scale is an operand of the matmul itself (ggml_mul_mat_ext: src[2], and src[3] for the
// activation's; ggml_mul_mat_id_ext: src[3] and src[4]), which ggml applies to the result. No route
// here reads either, so a claimed op would return the unscaled product. Before that commit the
// slots are always null.
static bool rocket_op_has_scale(const ggml_tensor * op) {
    const int first = op->op == GGML_OP_MUL_MAT_ID ? 3 : 2;
    return op->src[first] || op->src[first + 1];
}

static bool rocket_prec_declines(const ggml_tensor * op) {
    if (rocket_op_has_scale(op)) return true;
    if (rocket_op_prescale(op)) {
        const ggml_tensor * a = op->src[0];
        const bool met = ggml_get_op_params_i32(op, 0) >= RK_PREC_BF16
                      && ggml_is_quantized(a->type)
                      && !rocket_rk3576_selected()
                      && a->ne[0] <= RK_PRESCALE_MAX_K;
        if (!met) return true;
    }
    const int32_t src1 = ggml_get_op_params_i32(op, 3);
    if (src1 != RK_PREC_UNDECLARED && src1 < rocket_src1_route_rank(op)) return true;
    if (op->op == GGML_OP_MUL_MAT
        && ggml_get_op_params_i32(op, 1) == GGML_HINT_SRC0_IS_HADAMARD) return true;
    return false;
}

static bool ggml_backend_rocket_device_supports_op_impl(ggml_backend_dev_t dev, const ggml_tensor * op);

// A weight in a buffer this backend cannot read directly (CPU_REPACK) is only usable
// through its registered original bytes; without them the op stays on the CPU.
static bool ggml_backend_rocket_device_supports_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    if (!rocket_op_sources_readable(op)) return false;
    return ggml_backend_rocket_device_supports_op_impl(dev, op);
}

static bool ggml_backend_rocket_device_supports_op_impl(ggml_backend_dev_t dev, const ggml_tensor * op) {
    (void)dev;
    switch (op->op) {
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
            return true;
        case GGML_OP_MUL_MAT: {
            const ggml_tensor * a = op->src[0];   // weights
            const ggml_tensor * b = op->src[1];   // input
            const int64_t K = a->ne[0];
            const int64_t N = a->ne[1];
            const int64_t M = b->ne[1];
            // Only offload big STATIC-WEIGHT GEMMs (q/k/v/o/gate/up/down/lm_head:
            // src0 is a model parameter -> leaf, op == GGML_OP_NONE). This skips
            // the attention QK/AV matmuls (src0 is a computed/view tensor): they
            // are small-K, dynamic, and would churn fds per call for no win.
            // M is padded to a multiple of 4 internally, so M%4==0 is not required.
            // We DO require M >= rocket_min_m() so decode (M=1 GEMV) and tiny
            // ubatches stay on the CPU.
            // Quantized weights (Q8_0 / Q4_K / Q6_K / ...) are dequantized to fp16 on
            // the streaming/mt path (rocket_weight_to_fp16). They need K aligned
            // to the type's block size so each [K] row is a whole number of quant blocks
            // (K%32 below already covers Q8_0's block 32; K-quants use 256).
            const bool a_quant = ggml_is_quantized(a->type);
            if (rocket_prec_declines(op)) return false;
            // On the RK3576 the W8A8 route is the ONLY matmul route: the RK3588 fp16
            // generators refuse on that part by construction, so an op accepted here and
            // then declined by the W8A8 entry does not fall back — it fails at compute
            // time. So the gate is exactly what that entry can run, and nothing wider.
            // The library refuses K >= 6176 (no single-task plan). Its int32 K-split entry
            // wedged the part on the older narrow writer and runs on the dense writer, its
            // default (345.7 ms at M=512 K=8192 N=2048), but this handler does not call it.
            // The handler can instead split K on the HOST, one whole W8A8 GEMM per chunk with
            // the f32 partials summed, so the claim is "a chunking exists" rather than a depth
            // bound. That is OFF by default and ROCKET_RK3576_KSPLIT=1 turns it on: it is
            // fast and exact, and it costs the one model measured 1.60x perplexity, because
            // what it reaches is the FFN down-projection and the route's per-tensor
            // activation scale does not carry that input. See rk76_ksplit.
            if (rocket_rk3576_selected()) {
                return rocket_int8_mode_on()
                    && a->op == GGML_OP_NONE
                    && (a->type == GGML_TYPE_F16 || a->type == GGML_TYPE_F32)
                    && b->type == GGML_TYPE_F32
                    && op->type == GGML_TYPE_F32
                    && ggml_is_contiguous(a) && ggml_is_contiguous(b)
                    && ggml_is_contiguous(op)
                    && a->ne[0] == b->ne[0]
                    && a->ne[2] == 1 && a->ne[3] == 1
                    && b->ne[2] == 1 && b->ne[3] == 1
                    && (K % 32 == 0) && (N % 32 == 0)   // int8 weight k-group AND N-group
                    && K >= 64 && N >= 32
                    && rk76_ksplit((int)K, NULL)        // a chunking the entry will take,
                                                        // each chunk rotatable and under
                                                        // the library's own refusal
                    && M >= rocket_min_m();
            }
            return a->op == GGML_OP_NONE
                && (a->type == GGML_TYPE_F16 || a->type == GGML_TYPE_F32
                    || a->type == GGML_TYPE_BF16   // decoded to fp16; ROCKET_BF16=1 selects the fp32-out datapath
                    || a_quant)                    // dequant->fp16
                && b->type == GGML_TYPE_F32
                && op->type == GGML_TYPE_F32
                && ggml_is_contiguous(a) && ggml_is_contiguous(b)
                // Both matmul paths write M*N contiguous floats into dst->data; a
                // viewed/strided dst would smear a neighbouring tensor. Require a
                // contiguous output until copyback honours dst->nb.
                && ggml_is_contiguous(op)
                && a->ne[0] == b->ne[0]
                && a->ne[2] == 1 && a->ne[3] == 1   // plain 2D weight
                && (!a_quant || (K % ggml_blck_size(a->type) == 0))
                && (K % 32 == 0) && (N % 16 == 0)
                && K >= 64 && N >= 64
                // Quantized weights take the dequant->fp16 path (a fixed per-microbatch
                // dequant cost); it needs more rows than the F16 path to amortize, so gate
                // it on a higher floor (rocket_min_m_quant). Native int4/int8 modes
                // re-quantize F16 weights, not ggml_is_quantized ones, so a_quant here is
                // exactly the dequant path.
                && M >= (a_quant ? rocket_min_m_quant(rocket_tensor_needs_source(a)) : rocket_min_m());
        }
        case GGML_OP_MUL_MAT_ID: {
            // MoE routed-expert FFN. The handler (ggml_backend_rocket_mul_mat_id)
            // buckets the (slot,token) rows by expert id, then runs one dense
            // [M_e,K] x [N,K]^T NPU GEMM per active expert. Gate exactly what it
            // can compute so it never fails at compute time.
            //   as  (src0) [K, N, n_expert]                 static expert weights
            //   b   (src1) [K, ne11, n_tokens] F32          input activations
            //   ids (src2) [n_expert_used, n_tokens] I32    routing
            //   dst        [N, n_expert_used, n_tokens] F32
            const int moe_mode = rocket_moe_mode();
            if (moe_mode == ROCKET_MOE_OFF) return false;
            const ggml_tensor * a  = op->src[0];
            const ggml_tensor * b  = op->src[1];
            const ggml_tensor * id = op->src[2];
            if (!a || !b || !id) return false;
            // Before the residency pre-flight below, which charges its ledger on an accept.
            if (rocket_prec_declines(op)) return false;
            const int64_t K = a->ne[0];
            const int64_t N = a->ne[1];
            const int64_t n_tokens = id->ne[1];
            // Weight types mirror the dense MUL_MAT gate: F16 zero-copy, F32/BF16/
            // quantized (MXFP4/Q4_K/...) dequant->fp16 via rocket_weight_to_fp16.
            const bool a_quant = ggml_is_quantized(a->type);
            const bool computable =
                   a->op == GGML_OP_NONE
                && (a->type == GGML_TYPE_F16 || a->type == GGML_TYPE_F32
                    || a->type == GGML_TYPE_BF16 || a_quant)
                && b->type == GGML_TYPE_F32
                && id->type == GGML_TYPE_I32
                && op->type == GGML_TYPE_F32
                // The gather/scatter read b rows / write dst rows as contiguous
                // [K]/[N] spans indexed by the per-token/per-slot strides; require
                // both contiguous (the fresh dst always is; b is in MoE graphs).
                && ggml_is_contiguous(a) && ggml_is_contiguous(b) && ggml_is_contiguous(op)
                && a->ne[0] == b->ne[0]           // can_mul_mat (K matches)
                && a->ne[3] == 1                  // as is 3D (one matrix per expert)
                && a->ne[2] > 0                   // at least one expert
                // The extents the handler indexes by, as ggml_mul_mat_id's own asserts state
                // them: b's slot dim divides the routed slots (it broadcasts; the handler reads
                // slot % b->ne[1]), and b, ids and dst agree on the tokens and have no batch dim.
                && id->ne[0] > 0 && b->ne[1] > 0 && id->ne[0] % b->ne[1] == 0
                && b->ne[2] == n_tokens && b->ne[3] == 1
                && id->ne[2] == 1 && id->ne[3] == 1
                && op->ne[0] == N && op->ne[1] == id->ne[0]
                && op->ne[2] == n_tokens && op->ne[3] == 1
                && (!a_quant || (K % ggml_blck_size(a->type) == 0))
                && (K % 32 == 0) && (N % 16 == 0)
                && K >= 64 && N >= 64
                // Prefill-gate on the micro-batch token count (M_e ~ n_tokens *
                // n_used / n_expert): short prefills and decode stay on the CPU.
                && n_tokens >= rocket_moe_min_tokens();
            if (!computable) return false;
            // NOT ON THE RK3576, in any mode. Every expert GEMM would reach the RK3588
            // geometry-register generator, which refuses on that part by construction, degrade
            // to the fp16 route into the same refusal, and land on the single-threaded host
            // reference -- with the scheduler having nowhere else to put the op once we have
            // claimed it. The same reasoning as the FLASH_ATTN_EXT gate below. ROCKET_MOE=1
            // claims what the handler can compute, and on this part it computes none of it.
            if (rocket_rk3576_selected()) return false;
            // ROCKET_MOE=1 claims everything the handler can compute, which is the A/B arm
            // and the configuration the archived MoE measurements were taken under.
            if (moe_mode == ROCKET_MOE_FORCED) return true;

            // AUTO (the default) narrows that to where the offload is MEASURED to win and
            // can be held in that regime. Two conditions, each of which is a loss and not
            // merely a wash when it fails:
            //
            //  - A GGUF-QUANTIZED stack. The native route deletes its per-micro-batch host dequant.
            //    An F16/F32/BF16 stack has none to delete and takes the streaming route, whose gain
            //    over the CPU's F16 kernel is not measured on today's form; ROCKET_MOE=1 takes it.
            //  - THE WHOLE STACK RESERVED, before the first ingest (rk_moe_preflight_admit), or, for
            //    a stack the budget cannot hold, enough rows an expert to stream
            //    (rocket_moe_stream_rows). The grain is one weight stack either way: a stack half
            //    ingested would stream at row counts where streaming loses.
            if (!a_quant || !rocket_moe_native_on()) return false;
            if ((K % 32) || (N % 32)) return false;   // int8 weight k-group AND N-group
            // TWO FLOORS, AND THEY ARE DIFFERENT QUESTIONS. n_tokens answers neither, and
            // rocket_moe_min_tokens() is the wrong gate to rely on alone, because the rows an
            // expert actually receives are M_e = n_tokens * n_used / n_expert -- a property of
            // the ARCHITECTURE, not of the prompt. gpt-oss routes 4 of 32, so 512 tokens give
            // each expert ~64 rows; DeepSeek-V2-Lite routes 6 of 64, so the same 512 tokens
            // give ~48.
            //
            // FLOOR 1, THE TILE GRANULE. An expert GEMM smaller than the smallest tile the
            // resident path can run is mostly padding -- M_e is rounded up onto the bucket
            // ladder and the pad rows are computed and read back in full (rocket_moe_bucket_m).
            // This is a geometry requirement, and the granule is the number that already
            // encodes this machine's row quantum.
            //
            // FLOOR 2, THE WORK ONE DISPATCH CARRIES, and this is the one that separates the
            // architectures. The cost floor 1 exists to amortise is paid PER DISPATCH -- one
            // gather, one per-(row,K-group) activation quantize, one submit, one fence, one
            // scatter, per (op, expert-with-rows) -- while the work a dispatch carries is
            // M_e * K * N. The NPU beats the CPU on that expert when
            //
            //     fixed_dispatch  <  M_e * K * N * (1/rate_cpu - 1/rate_npu)
            //
            // so the crossover is a threshold on M_e * K * N, and M_e is a proxy for it only
            // while K * N is held constant. It is not: gpt-oss's expert GEMM is 2880x2880 and
            // DeepSeek-V2-Lite's is 2048x1408, 2.88x smaller at the SAME row count.
            //
            // A row floor alone therefore cannot be right, and the map shows it. Each cell is
            // offloaded / experts-on-CPU in steady state (the one-time ingest excluded): on
            // DeepSeek and gpt-oss one micro-batch of the prompt that gives that M_e, at -ub 2048;
            // on Qwen3 pp2048 at -ub 256, 512 and 2048. Every placed stack is whole and resident,
            // nothing streamed [HW sweep
            // 2026-11-24, RK1, SPLL programmed, governor performance; DeepSeek and gpt-oss on the
            // 1028 MHz part, Qwen3 on the 927.5 MHz part with 80 of its 144 stacks placed
            // (RAM-bound) and the rest on the CPU]:
            //
            //     MMAC a dispatch   DeepSeek-V2-Lite   gpt-oss-20b     Qwen3-30B-A3B
            //          17           1.01x (M_e   6)
            //          25                                              1.05x (M_e  16)
            //       33-35           1.19x (M_e  12)    1.16x (M_e  4)
            //          50                                              1.15x (M_e  32)
            //       66-69           1.27x (M_e  24)    1.36x (M_e  8)
            //     133-138           1.52x (M_e  48)    1.68x (M_e 16)
            //     201-208           1.77x (M_e  72)                    1.22x (M_e 128)
            //     531-554           1.71x (M_e 192)    2.55x (M_e 64)
            //
            // At M_e 16 gpt-oss reads 1.68x and Qwen3 1.05x. The row count at which each model
            // crosses into a material win runs from under 4 (gpt-oss) through 6-12 (DeepSeek) to
            // 16-32 (Qwen3), so no row floor serves all three. In work a dispatch the same
            // crossings fall at under 33, 17-35 and 25-50 MMAC, and one threshold does.
            //
            // AND THE BAR IS MATERIALITY, NOT > 1.00, because the one-time expert ingest is charged
            // ONLY IF THIS GATE ACCEPTS -- so the gate is the one place it can be avoided. An
            // offload at ratio r saves 1 - 1/r of prefill wall against that fixed ingest, 14-26 s
            // on these three models. Qwen3 at 25 MMAC (1.05x) repays its ingest only after ~9400
            // tokens of prefill at that micro-batch size; the next points up, 33-35 MMAC
            // (1.16-1.19x), repay theirs in ~1500-2000, and Qwen3 at 50 MMAC in ~3400
            // [host-computed]. The default, 30 MMAC, sits in that gap. Its one placement
            // difference from a floor at 24, the geometric midpoint of DeepSeek's 17-35 bracket,
            // is Qwen3-30B-A3B at 256-319 tokens a micro-batch, which 30 keeps on the CPU;
            // ROCKET_MOE_MIN_WORK=24 takes that cell.
            //
            // The FORM is derived; the NUMBER is fitted on three architectures. What the form does
            // not carry is rate_cpu, or residency: at matched work gpt-oss and DeepSeek read 1.16x
            // and 1.19x at 33-35 MMAC but 2.55x and 1.71x at 531-554, a gap that grows with work
            // because their CPU kernels differ (MXFP4 against Q4_K), and Qwen3's partial residency
            // dilutes its whole curve. So treat the threshold as a measured boundary between
            // points, not as a bound.
            //
            // WHICH FLOOR BINDS IS PER ARCHITECTURE. gpt-oss (4 of 32, 2880x2880): the token
            // floor and the row floor meet at n_tokens 128 (M_e 16, 133 MMAC); the work floor
            // would bind only at M_e 4. DeepSeek-V2-Lite (6 of 64, 2048x1408): the row floor, at
            // n_tokens 171 (M_e 16, 46 MMAC). Qwen3-30B-A3B (8 of 128, 2048x768): the work
            // floor, at n_tokens 320 (M_e 20, 31.5 MMAC). Inkling-2-Mini (8 of 128, gate_up
            // 2304x2304, down 1152x2304): the row floor, at n_tokens 256 (85 and 42 MMAC).
            const int64_t moe_n_used   = id->ne[0];
            const int64_t moe_n_expert = a->ne[2];   // > 0: in `computable`
            const int64_t moe_m_e = n_tokens * moe_n_used / moe_n_expert;
            if (moe_m_e < rocket_moe_m_bucket_env()) return false;
            // M_e <= n_tokens * n_used (a few thousand) and K * N <= ~1e7, so the product is
            // comfortably inside int64 for any shape a real MoE produces.
            if (moe_m_e * K * N < (int64_t)rocket_moe_min_work_mmac() * 1000000) return false;
            const std::string moe_key = rocket_weight_key(a);
            if (moe_key.empty()) return false;        // nothing to reserve or to key the ledger on
            // A stack the pre-flight does not admit streams where its experts receive enough rows
            // (rocket_moe_stream_rows), and stays on the CPU below that. The reservation is
            // process-wide and permanent; this half is per micro-batch, and moving a streamed op
            // between backends costs nothing, because it holds nothing.
            const bool moe_streams = rocket_moe_stream_rows() > 0 && moe_m_e >= rocket_moe_stream_rows();
            bool moe_admitted = false;
            if (rk_moe_preflight_decided(moe_key, &moe_admitted)) return moe_admitted || moe_streams;
            const int moe_group = rocket_moe_pick_group((int)K, (int)N);
            if (moe_group <= 0) return false;         // no legal K-group -> fp16 route only
            // The buffer is what ROCKET_MOE_CHARGE_ALL_SOURCE charges: llama.cpp mmaps
            // the GGUF and hands every weight of a split out of one backend buffer, so its
            // size is the mmapped weight bytes that must stay resident beside the codes.
            // It is null for a graph built with no_alloc, and the knob then charges nothing.
            const void * src_buf   = (const void *)a->buffer;
            const size_t src_buf_b = a->buffer ? ggml_backend_buffer_get_size(a->buffer) : 0;
            return rk_moe_preflight_admit(moe_key, K, N, a->ne[2],
                                          moe_group, (size_t)a->nb[2], src_buf, src_buf_b)
                || moe_streams;
        }
        case GGML_OP_FLASH_ATTN_EXT: {
            // Offload the fused attention op (LLM prefill). Gate exactly what the handler
            // can compute so it never fails at compute time: F32 Q / F16 K,V / F16
            // contiguous mask / F32 contiguous dst, no batch dim, ALiBi off (max_bias==0),
            // GQA divides, head_dim%32 (the QK contraction alignment), and a prefill-sized
            // n_tokens (decode's single token stays on the CPU). Caller passes scale/softcap
            // in op_params; both are handled.
            //
            // The handler (ggml_backend_rocket_flash_attn) gathers strided operands into
            // dense tiles BEFORE touching the NPU, indexing K/V/mask by extents INFERRED
            // from k (n_kv = k->ne[1], n_kv_heads = k->ne[2]) and q (n_tokens, n_head).
            // ggml's own op constructor does not assert that V's KV extents match K's, nor
            // that the mask covers [n_kv, n_tokens] (ggml.c: ggml_flash_attn_ext only checks
            // head_dim/batch/GQA divisibility, with a standing TODO on the V check). So the
            // gather would read out of bounds on a malformed graph unless we validate those
            // extents here -- this gate is the handler's only contract check. Real llama.cpp
            // graphs always satisfy them; the explicit checks make a bad graph fall to the
            // CPU instead of reading past K/V/mask.
            const ggml_tensor * q = op->src[0];
            const ggml_tensor * k = op->src[1];
            const ggml_tensor * v = op->src[2];
            // The mask is OPTIONAL to the handler and the driver (NULL = unmasked,
            // rocket_attn.h), and an ENCODER's self-attention passes none: whisper.cpp's
            // audio encoder and the vision encoders behind mtmd build ggml_flash_attn_ext
            // with src[3] NULL, and whisper.cpp's decoder cross-attention does too. They are
            // admitted by default (ROCKET_FLASH_ATTN_UNMASKED=0 declines them) under the same
            // n_tokens and n_kv floors as a masked op. Whisper's encoder (d=64, T=n_kv=1500)
            // encodes in 0.92-0.93x the declined time on tiny, 0.80-0.81x on base and
            // 0.72x on small; whisper-cli on a 176 s clip (beam 5, whose prompt passes of 16+
            // tokens also offload the cross-attention) runs in 0.995x / 0.92x / 0.88x the
            // wall at 0.92x / 0.83x / 0.78x the core-seconds, transcripts byte-identical
            // [HW sweep 2026-11-22, RK3588 at 927.5 MHz, SPLL programmed, 4 threads on the
            // A76s]. The vision encoders measured here (SigLIP, d=72) fail the head_dim
            // alignment below and stay on the CPU either way.
            const ggml_tensor * m = op->src[3];
            if (!rocket_flash_attn_on() || !q || !k || !v) return false;
            if (!m && !rocket_flash_attn_unmasked()) return false;
            // NOT ON THE RK3576. Every compute path in the handler goes through
            // rocket_flash_attn_fp16*, and every path in THAT goes through
            // rocket_matmul_fp16, which refuses on any profile that is not rk3588 -- the
            // attention primitive has no encoder for this part. Claiming the op would hand
            // the scheduler something only the host reference can compute: correct, but
            // single-threaded and slower than the CPU backend's own kernel, and the
            // scheduler has nowhere else to put it once we have claimed it.
            //
            // This gate was ported to the RK3576 by not being touched. At a prompt of 512
            // the n_kv floor kept it out of reach, which is why the whole W8A8 corpus ran;
            // past ~1024 of context it fired, and llama.cpp returned `res = -3` with the
            // explanation swallowed by llama-bench's no-op ggml log callback. Declining is
            // what ROCKET_FLASH_ATTN=0 already did by hand, and it is the configuration
            // every RK3576 number on that route was measured under.
            if (rocket_rk3576_selected()) return false;
            // ATTENTION SINKS (src[4]) — DECLINE. A sink is a learned per-head logit that joins
            // the softmax denominator: softmax over [scale*QK^T + mask, sink] rather than over
            // the scores alone. The handler computes softmax(scale*QK^T + mask) and carries no
            // sink term, so accepting such an op does not merely lose accuracy — it computes a
            // DIFFERENT attention, silently, and the graph has no way to notice.
            //
            // This is not hypothetical: gpt-oss ships sinks on every layer
            // (llama.cpp openai-moe: attn_sinks -> ggml_flash_attn_ext_add_sinks -> src[4]), and
            // the gate below accepts everything else about its FA ops. The bug was invisible
            // because it only fires past the n_kv floor (1024), so short-prompt tests never
            // reached it, and because a wrong-but-plausible attention still produces fluent text
            // — the differential-PPL check read it as +1.0%, i.e. "within noise".
            //
            // Declining is also FASTER on this model, which is why the loss looked like a
            // performance regression: the offload was costing time to compute the wrong answer.
            // Implementing the sink is easy in principle (the softmax is host-side, so it is one
            // extra term in the denominator) — but do that only if the offload is a WIN on a
            // sink-carrying model, which on gpt-oss it is not.
            if (op->src[4]) return false;
            // EVERY LATER SOURCE, for the same reason. ggml_flash_attn_ext_rows (ggml 1.0.0) puts
            // a K/V row selector in src[5]: mask column i then reads row kv_rows[i] of K and V,
            // which the dense gather below does not, so the mask would be applied to the wrong
            // rows. A source this handler has never heard of changes what the op computes.
            for (int s = 5; s < GGML_MAX_SRC; s++) if (op->src[s]) return false;
            // THE ACCUMULATOR DECLARATION (op_params[3]) IS ACCEPTED, AND ITS RANGE IS GUARDED.
            // llama.cpp declares F32 on every FLASH_ATTN_EXT it builds, whatever the model, and
            // every FA measurement here (perplexity equal to the CPU's, the 1.25-1.50x
            // long-context wins) was taken with it set, so declining it would retire the
            // offload outright. The CPU backend, the declaration's reference implementation,
            // runs F32 and DEFAULT through one kernel that for F16 K/V narrows Q to fp16 and
            // accumulates P*V in fp16 (ggml-cpu ops.cpp, VKQ16), and on an ARMv8.2 build its
            // fp16 dot product overflows at a RAW q.k past 65504. This route accumulates both
            // contractions in fp32 on the NPU, folds the scale into Q (ROCKET_FA_QSCALE) so the
            // fp16 score surface holds scale*q.k, and runs soft-cap, mask and softmax in fp32 on
            // the host. Its fp16 rounding is the reference's; its fp16 RANGE is guarded: a
            // scaled Q element or a scaled logit past 65504 sends the op to the full-precision
            // host reference (see ggml_backend_rocket_flash_attn), because the score surface
            // writes 65504 or inf there. test-rocket-fa scores a raw q.k of
            // 60000-135000 on the NPU and a scaled logit past 65504 on that reference, both
            // against a double oracle.
            float max_bias = 0.0f;
            memcpy(&max_bias, (const float *)op->op_params + 1, sizeof(float));
            // head_dim (= DK) is the QK contraction dim; dv (= DV) the value/output dim.
            // They are equal for GQA/MHA and DIFFER for MLA (DeepSeek: DK=192, DV=128) --
            // the handler threads both, so the gate only requires K to match Q on DK and V
            // to carry a DV that clears the AV output alignment.
            const int64_t head_dim = q->ne[0], n_tokens = q->ne[1], n_head = q->ne[2];
            const int64_t dv = v->ne[0];
            const int64_t n_kv = k->ne[1], n_kv_heads = k->ne[2];
            return max_bias == 0.0f
                && q->type == GGML_TYPE_F32 && k->type == GGML_TYPE_F16
                && v->type == GGML_TYPE_F16
                && (!m || (m->type == GGML_TYPE_F16 && ggml_is_contiguous(m)))
                && op->type == GGML_TYPE_F32
                && ggml_is_contiguous(op)
                && q->ne[3] == 1 && k->ne[3] == 1   // no batch dim (LLM prefill)
                && k->ne[0] == head_dim             // K matches Q on the QK contraction (DK)
                // dst is [dv, n_head, n_tokens]: the scatter writes every (head, token) row.
                && op->ne[0] == dv && op->ne[1] == n_head
                && op->ne[2] == n_tokens && op->ne[3] == 1
                // V's KV extents must match K's: the handler reads V as
                // [n_kv_heads][dv][n_kv] (v->nb[1] over n_kv, v->nb[2] over n_kv_heads).
                && v->ne[1] == n_kv && v->ne[2] == n_kv_heads && v->ne[3] == 1
                && head_dim % 32 == 0                // QK contraction alignment (DK)
                && dv % 16 == 0                      // AV output alignment (DV)
                && n_kv_heads > 0                    // guard the GQA modulo (div-by-zero)
                && n_head % n_kv_heads == 0          // GQA group divides cleanly
                // The mask gather reads m[t in 0..n_tokens, j in 0..n_kv]; require it to
                // span at least that (ggml pads ne[1] up to GGML_KQ_MASK_PAD, so >=). One mask
                // serves every head: ggml also admits a per-head mask (m->ne[2] dividing
                // n_head), whose other slices the gather would never read.
                && (!m || (m->ne[0] >= n_kv && m->ne[1] >= n_tokens
                           && m->ne[2] == 1 && m->ne[3] == 1))
                && n_tokens >= rocket_flash_attn_min_t()    // decode (1 token) stays on CPU
                && n_kv >= rocket_flash_attn_min_kv();       // short context stays on CPU (parity below ~1K)
        }
        default:
            return false;
    }
}
// Accept any HOST-accessible buffer (mirrors the BLAS backend), not just the
// exact cpu buffer type. The model's mmapped weights live in a CPU_Mapped buft;
// rejecting it forced ggml-backend-sched to COPY every weight into a pooled,
// address-reused buffer -- which is what let the prepacked cache alias distinct
// weights onto one address (see rocket_weight_key). Accepting host bufts lets
// sched use the weights in place: src0->data becomes the real, unique, stable
// weight address (the alias can't even form), and a per-op weight copy is
// dropped. We still only run MUL_MAT (supports_op) and still hand out cpu buffers
// (get_buffer_type), so this changes whether inputs are copied, not op placement.
//
// QUANTIZED WEIGHTS AND THE CPU REPACK: with ggml-cpu's repack extra-buffer-type enabled
// (the GGML_CPU_REPACK build option, on by default), quantized weights are loaded into a
// non-host "CPU_REPACK" buffer, in an interleaved layout for the CPU's repacked kernels. This
// accepts that buffer type, but supports_op declines an op on such a weight unless the host
// registered the weight's original bytes (ggml_backend_rocket_register_weight_source, see the
// repacked-weight sources), and graph_compute then reads those. No stock host registers
// them, so with llama.cpp the prefill of a repacked weight stays on the CPU. To prefill a
// quantized GGUF on the NPU there (dequant->fp16, see rocket_weight_to_fp16), turn the host's
// repack off so the weights stay in a host (CPU_Mapped) buffer: `-nr` / `--no-repack`
// (llama-bench `--repack 0`), which sets use_extra_bufts, or a GGML_CPU_REPACK=OFF build. The
// runtime flag leaves a CPU-only run its repack, worth 1.3-1.7x on quantized prefill. F16
// weights are never repacked.
static bool ggml_backend_rocket_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    (void)dev; return ggml_backend_buft_is_host(buft) || rocket_buft_is_repack(buft);
}

// The scheduler only pulls a CPU/host-resident op onto an accel device when the
// device's offload_op ALSO says yes (ggml-backend.cpp: supports_op && offload_op).
// Our weights live in CPU buffers, so without this every matmul stays on the CPU
// even though supports_op accepts it. Offload exactly the weight ops we can run.
//
// Why this is MUL_MAT / MUL_MAT_ID (and FLASH_ATTN_EXT is not here): the scheduler
// consults offload_op ONLY inside its weight-source branch -- for an op one of whose
// srcs lives in a GGML_BACKEND_BUFFER_USAGE_WEIGHTS host buffer (ggml-backend.cpp
// ggml_backend_sched_backend_id_from_cur). A MUL_MAT's src0 (the projection weight)
// and a MUL_MAT_ID's src0 (the per-expert weight stack) are both such weights, so this
// hook decides their placement. FLASH_ATTN_EXT has NO weight src (Q/K/V/mask are computed
// tensors and KV-cache views, not WEIGHTS buffers), so offload_op is never evaluated for
// it -- adding it here would be dead code. Attention instead reaches the NPU via
// supports_op + the scheduler's "expand" passes: the surrounding Q/K/V/O projection
// matmuls are placed on the NPU by this hook, and expand-up/down propagate that NPU
// assignment to the adjacent FLASH_ATTN_EXT through set_if_supported (which checks
// supports_op only). So FA placement rides on its neighbourhood being NPU-resident --
// which holds for LLM prefill graphs, where attention sits between NPU projections. The
// trade-off: FA placement is neighbourhood-driven, not policy-pinned, so a graph that
// isolated the attention op between CPU-only ops would silently leave it on the CPU.
// test-rocket-placement pins the supports_op contract that this expansion relies on.
static bool ggml_backend_rocket_device_offload_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    // MUL_MAT and MUL_MAT_ID both have a static-weight src0 (the projection weight /
    // the per-expert weight stack) in a WEIGHTS host buffer, so the scheduler's
    // weight-source branch consults offload_op for them. FLASH_ATTN_EXT has no
    // weight src (see the note above) -- it rides its neighbourhood, not this hook.
    return (op->op == GGML_OP_MUL_MAT || op->op == GGML_OP_MUL_MAT_ID)
        && ggml_backend_rocket_device_supports_op(dev, op);
}

ROCKET_VTABLE_BEGIN
static const ggml_backend_device_i rocket_device_i = {
    .get_name             = ggml_backend_rocket_device_get_name,
    .get_description      = ggml_backend_rocket_device_get_description,
    .get_memory           = ggml_backend_rocket_device_get_memory,
    .get_type             = ggml_backend_rocket_device_get_type,
    .get_props            = ggml_backend_rocket_device_get_props,
    .init_backend         = ggml_backend_rocket_device_init,
    .get_buffer_type      = ggml_backend_rocket_device_get_buffer_type,
    .buffer_from_host_ptr = ggml_backend_rocket_device_buffer_from_host_ptr,
    .supports_op          = ggml_backend_rocket_device_supports_op,
    .supports_buft        = ggml_backend_rocket_device_supports_buft,
    .offload_op           = ggml_backend_rocket_device_offload_op,
};
ROCKET_VTABLE_END

// ---------------------------------------------------------------------------
// registry
// ---------------------------------------------------------------------------
static const char * ggml_backend_rocket_reg_get_name(ggml_backend_reg_t reg) {
    (void)reg; return "ROCKET";
}
static size_t ggml_backend_rocket_reg_get_device_count(ggml_backend_reg_t reg) {
    (void)reg; return 1;
}
// "ggml_backend_rocket_register_weight_source":
//   void (*)(const struct ggml_tensor * t, const void * data, size_t nbytes)
// data == nullptr unregisters t. See the repacked-weight sources note above.
static void * ggml_backend_rocket_reg_get_proc_address(ggml_backend_reg_t reg, const char * name) {
    (void)reg;
    if (name && strcmp(name, "ggml_backend_rocket_register_weight_source") == 0) {
        return (void *)ggml_backend_rocket_register_weight_source;
    }
    return nullptr;
}
static ggml_backend_dev_t ggml_backend_rocket_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    GGML_ASSERT(index == 0);
    static ggml_backend_device device = {
        .iface   = rocket_device_i,
        .reg     = reg,
        .context = nullptr,
    };
    return &device;
}

ROCKET_VTABLE_BEGIN
static const ggml_backend_reg_i rocket_reg_i = {
    .get_name         = ggml_backend_rocket_reg_get_name,
    .get_device_count = ggml_backend_rocket_reg_get_device_count,
    .get_device       = ggml_backend_rocket_reg_get_device,
    .get_proc_address = ggml_backend_rocket_reg_get_proc_address,
};
ROCKET_VTABLE_END

// ===========================================================================
// Log bridge, registration, and the .so entry points
// ===========================================================================
// ---------------------------------------------------------------------------
// Unified diagnostic channel. Everything this backend stack emits — the backend's
// own messages (the GGML_LOG_* calls plus the profile/trace lines routed below)
// AND the librocketnpu driver's messages — flows through ggml's logger, so the
// host (llama.cpp / whisper.cpp) can redirect or silence all of it via
// ggml_log_set instead of raw stderr writes leaking past the host's log settings.
//
// The driver keeps its own channel (rocket_log), with its ROCKET_LOG_LEVEL /
// ROCKET_DEBUG threshold applied FIRST; we install a forwarding sink that maps a
// rocket_log_level onto the matching ggml_log_level and re-emits the already-
// formatted, newline-terminated line. A driver DEBUG trace therefore needs both
// its driver-side gate (ROCKET_DEBUG) and a host logger that prints DEBUG.
static void rocket_log_forward_to_ggml(rocket_log_level level, const char * text, void * user_data) {
    (void) user_data;
    enum ggml_log_level g;
    switch (level) {
        case ROCKET_LOG_ERROR: g = GGML_LOG_LEVEL_ERROR; break;
        case ROCKET_LOG_WARN:  g = GGML_LOG_LEVEL_WARN;  break;
        case ROCKET_LOG_DEBUG: g = GGML_LOG_LEVEL_DEBUG; break;
        case ROCKET_LOG_INFO:
        default:               g = GGML_LOG_LEVEL_INFO;  break;
    }
    ggml_log_internal(g, "%s", text);   // text already formatted by rocket_log; %s avoids re-parsing it
}
static void rocket_install_log_bridge(void) {
    // Installed once, from the registry accessor below — before any offload, on the
    // single-threaded backend-discovery path. rocket_log_set_callback is set-once-
    // before-first-use, so call_once matches its contract.
    static std::once_flag once;
    std::call_once(once, [] { rocket_log_set_callback(rocket_log_forward_to_ggml, nullptr); });
}

ggml_backend_reg_t ggml_backend_rocket_reg(void) {
    rocket_install_log_bridge();
    static ggml_backend_reg reg = {
        .api_version = GGML_BACKEND_API_VERSION,
        .iface       = rocket_reg_i,
        .context     = nullptr,
    };
    return &reg;
}

// ---------------------------------------------------------------------------
// public API
// ---------------------------------------------------------------------------

// Parse an MB-budget env knob into bytes, the one parser every MB knob goes through. The
// value must be a whole non-negative decimal number and nothing else (surrounding whitespace
// is allowed): "128junk", "-1", "   " and a number past strtoll's range are refused with a
// warning naming the knob, and the caller keeps its default. Two values are refused SILENTLY:
// an unset or empty one, which is the set-but-empty rule above applied once for every MB
// knob, and "auto", because the knobs that accept it resolve it themselves on a false return.
// The value is capped (far past any real RAM) so the MB->bytes multiplication cannot overflow
// size_t. 0 stays the documented "unlimited".
static bool rocket_parse_mb_budget(const char * name, const char * e, size_t * out_bytes) {
    if (!e || !*e) return false;
    const char * p = e;
    while (isspace((unsigned char)*p)) p++;
    if (strncmp(p, "auto", 4) == 0) {
        const char * t = p + 4;
        while (isspace((unsigned char)*t)) t++;
        if (!*t) return false;
    }
    errno = 0;
    char * end = nullptr;
    const long long mb = strtoll(p, &end, 10);
    const bool out_of_range = (errno == ERANGE);
    const char * t = end;
    while (t && isspace((unsigned char)*t)) t++;
    if (end == p || !t || *t || out_of_range || mb < 0) {
        ROCKET_LOGW("[rocket] %s=\"%s\" is not a whole non-negative number of MB -- ignored, "
                    "the default stands\n", name, e);
        return false;
    }
    const unsigned long long cap = (SIZE_MAX >> 20) < (1ULL << 40) ? (unsigned long long)(SIZE_MAX >> 20)
                                                                   : (1ULL << 40);
    const unsigned long long v = (unsigned long long)mb > cap ? cap : (unsigned long long)mb;
    *out_bytes = (size_t)v << 20;
    return true;
}

// Read one "Field: N kB" line from /proc/meminfo into bytes. 0 if unreadable / absent,
// which the caller treats as "signal unavailable" (falls back to the fixed default budget).
// Read several "Field: N kB" lines in ONE pass. The resident-weight admission asks for
// MemAvailable once per candidate weight while the resident set is filling, and the
// auto-budget rule wants MemTotal and MemAvailable together -- so the two-field caller
// reads the file once rather than twice, and neither re-scans it per field.
// `out[i]` is left at 0 for a field the file does not carry.
static void rocket_meminfo_read(const char * const * fields, size_t * out, int n) {
    for (int i = 0; i < n; i++) out[i] = 0;
    FILE * f = fopen("/proc/meminfo", "r");
    if (!f) return;
    char line[256];
    int found = 0;
    while (found < n && fgets(line, sizeof(line), f)) {
        for (int i = 0; i < n; i++) {
            if (out[i]) continue;
            const size_t flen = strlen(fields[i]);
            if (strncmp(line, fields[i], flen) == 0 && line[flen] == ':') {
                out[i] = strtoull(line + flen + 1, nullptr, 10) << 10;   // " <N> kB"
                found++;
                break;
            }
        }
    }
    fclose(f);
}

static size_t rocket_meminfo_bytes(const char * field) {
    size_t out = 0;
    rocket_meminfo_read(&field, &out, 1);
    return out;
}

// The reserve the auto budget modes hold back: KV cache, activations, general headroom,
// and -- for F16 residency -- the still-mapped GGUF the resident tiles duplicate. The
// board has no swap, so an over-commit is a hard kill and the reserve is deliberately
// generous. The dense residency routes (ROCKET_F16_RESIDENT, ROCKET_QUANT_RESIDENT) use this
// rule. The MoE expert budget keeps only its 6 GiB arm (rocket_moe_budget_reserve, which
// says why), and ROCKET_QUANT_RESIDENT_RESERVE_MB overrides both. The two budgets are sized
// independently, from the same MemAvailable at init, and the MoE pre-flight charges expert
// stacks only, so together they can promise more than is there: on gpt-oss-20b (MXFP4) on a
// 31 GiB board, with ROCKET_QUANT_RESIDENT=auto, both read 19930MB and budgeted 13786MB (MoE)
// and 10394MB (dense), 4250MB past it. That run placed no measurable dense resident bytes --
// MemAvailable's minimum matched the MoE route alone within 16 MiB, and pp512 was unchanged
// [HW sweep 2026-10-29] -- so on a model whose dense route does place weights, they come out
// of the MoE route's headroom [hypothesis: no run has had both routes fill].
static size_t rocket_auto_budget_reserve(void) {
    const char * fields[1] = { "MemTotal" };
    size_t total = 0;
    rocket_meminfo_read(fields, &total, 1);
    size_t reserve = (size_t)6144 << 20;                       // 6 GiB floor
    if (total / 10 * 3 > reserve) reserve = total / 10 * 3;    // or 30% of RAM
    if (const char * r = getenv("ROCKET_QUANT_RESIDENT_RESERVE_MB")) {
        size_t rb; if (rocket_parse_mb_budget("ROCKET_QUANT_RESIDENT_RESERVE_MB", r, &rb)) reserve = rb;
    }
    return reserve;
}

ggml_backend_t ggml_backend_rocket_init(void) {
    // Own the context until the backend takes it, so a std::bad_alloc from the
    // backend allocation below cannot leak it (released on the success path).
    auto ctx = std::make_unique<ggml_backend_rocket_context>();
    // ROCKET_N_THREADS overrides the NPU worker/fd count (1..8) without a rebuild,
    // for sweeping multicore vs per-job fence overhead on a given workload.
    if (const char * e = getenv("ROCKET_N_THREADS")) {
        int v = atoi(e);
        if (v >= 1 && v <= 8) ctx->n_threads = v;
    }
    // ROCKET_CACHE_MB: resident packed-weight budget in MB (0 = unlimited). Only a value the
    // parser accepts overrides the residency modes' budget below: an empty one is unset, and
    // a refused one leaves the budget to them rather than pinning it at the 2 GB default.
    bool cache_mb_set = false;
    if (const char * e = getenv("ROCKET_CACHE_MB"); e && *e) {
        size_t b;
        if (rocket_parse_mb_budget("ROCKET_CACHE_MB", e, &b)) { ctx->cache_budget = b; cache_mb_set = true; }
    }
    // ROCKET_QUANT_RESIDENT / ROCKET_F16_RESIDENT budget modes (on/off gates are
    // rocket_quant_resident_on / rocket_f16_resident_on). Both size the SAME resident-weight
    // budget (cache_budget) -- QUANT_RESIDENT holds a quant GGUF's dequant->fp16 form resident,
    // F16_RESIDENT holds an F16 GGUF's scattered tiles resident:
    //   auto    -> size the budget from free RAM: MemAvailable minus a reserve (KV cache /
    //              activations / general headroom, and -- for F16 -- the still-mapped GGUF the
    //              resident tiles duplicate). Promotes as many weights as SAFELY fit, so the
    //              "RAM to spare" case needs no hand-computed ROCKET_CACHE_MB. The RK1 has no
    //              swap, so the reserve is deliberately generous (default max(6GiB, 30% of RAM);
    //              override ROCKET_QUANT_RESIDENT_RESERVE_MB) AND a runtime MemAvailable floor
    //              (resident_floor_bytes, checked in build_resident) latches before an OOM.
    //   <N>>=2  -> an explicit N-MB budget (same effect as ROCKET_CACHE_MB=N, co-located here).
    //   1       -> blanket, bounded by the existing cache_budget default.
    // An explicit ROCKET_CACHE_MB always wins -- it is the lower-level knob. Promotion order
    // is weight-encounter (~layer) order, which is optimal here: LLM prefill uses every weight
    // once per micro-batch, so per-layer "hotness" is uniform and only total resident bytes
    // (hence the budget) sets the fraction of the packB / dequant tax removed.
    // The budget comes from the variable that turned residency on, ROCKET_F16_RESIDENT first.
    // Testing for the variable's presence instead let an empty or "0" ROCKET_F16_RESIDENT
    // hide ROCKET_QUANT_RESIDENT=auto's budget while its on/off gate still read it as on.
    const char * rez = nullptr;
    const char * rez_name = nullptr;
    if (rocket_f16_resident_on()) {
        rez = getenv("ROCKET_F16_RESIDENT");   rez_name = "ROCKET_F16_RESIDENT";
    } else if (rocket_quant_resident_on()) {
        rez = getenv("ROCKET_QUANT_RESIDENT"); rez_name = "ROCKET_QUANT_RESIDENT";
    }
    if (rez) {
        if (!cache_mb_set) {                              // explicit budget overrides
            const size_t reserve = rocket_auto_budget_reserve();
            if (strcmp(rez, "auto") == 0) {
                const size_t avail = rocket_meminfo_bytes("MemAvailable");
                const size_t budget = (avail > reserve) ? (avail - reserve)
                                                        : ((size_t)256 << 20);  // minimal floor
                if (avail) ctx->cache_budget = budget;            // 0 avail -> keep default
                ctx->resident_floor_bytes = reserve;              // runtime OOM guard
                ctx->resident_holds_source = !rocket_f16_resident_on();
                // rocket_log channel (not GGML_LOG_*) so ROCKET_LOG_STDERR shows this
                // budget decision even under a host that silences ggml (llama-bench).
                ROCKET_LOGI("[rocket] %s=auto -> resident budget %zuMB "
                            "(MemAvailable %zuMB - reserve %zuMB, no swap)\n",
                            rez_name, ctx->cache_budget >> 20, avail >> 20, reserve >> 20);
            } else {
                // 0 and 1 are the off/on spellings (rocket_f16_resident_on), not budgets, so
                // only 2 MB and up sets one -- through the shared parser, so a malformed or
                // out-of-range value is refused the way every other MB knob refuses it.
                size_t b = 0;
                if (rocket_parse_mb_budget(rez_name, rez, &b) && b >= ((size_t)2 << 20)) {
                    ctx->cache_budget = b;
                    ctx->resident_floor_bytes = reserve;          // guard explicit budgets too
                    ROCKET_LOGI("[rocket] %s=%s -> resident budget %zuMB\n", rez_name, rez, b >> 20);
                }
            }
        }
    }
    // ROCKET_INT8_CACHE_MB: the int8 weight budget in MB, which each int8 cache charges its own
    // bytes against (rk_int8_budget_admits). N sets an N-MB budget and 0 removes it. Unset, empty
    // or "auto" (the default) sizes it the way ROCKET_F16_RESIDENT=auto sizes its own --
    // MemAvailable at init less rocket_auto_budget_reserve() -- but never below the fixed
    // RK_INT8_BUDGET_BASE (4096 MB) it replaced, and the bytes past that base are admitted only
    // while MemAvailable stays above the reserve. The fixed 4096 MB held 141 of Ministral-3-8B's
    // 235 int8 weights (4094 of 6940 MB) and cost 9.7-10.4% at pp512 against no budget, 5.6-9.0%
    // on Qwen3.5-9B (125 weights held) [HW sweep 2026-11-21, RK1 32 GB at 1028 MHz, SPLL
    // programmed, ROCKET_INT8_RESIDENT=1]. A board with less free RAM than base + reserve keeps
    // the 4096 MB budget it had. Computed only when ROCKET_INT8 is on, the routes' one opt-in.
    {
        const char * e = getenv("ROCKET_INT8_CACHE_MB");
        size_t b;
        if (e && *e && strcmp(e, "auto") != 0) {
            if (rocket_parse_mb_budget("ROCKET_INT8_CACHE_MB", e, &b)) ctx->int8_cache_budget = b;
        } else if (rocket_int8_mode_on()) {
            const size_t avail   = rocket_meminfo_bytes("MemAvailable");
            const size_t reserve = rocket_auto_budget_reserve();
            if (avail > reserve && avail - reserve > RK_INT8_BUDGET_BASE) {
                ctx->int8_cache_budget = avail - reserve;
                ctx->int8_floor_bytes  = reserve;
            }
            ROCKET_LOGI("[rocket] ROCKET_INT8_CACHE_MB=auto -> int8 weight budget %zuMB "
                        "(MemAvailable %zuMB - reserve %zuMB, floor %zuMB)\n",
                        ctx->int8_cache_budget >> 20, avail >> 20, reserve >> 20,
                        RK_INT8_BUDGET_BASE >> 20);
        }
    }
    // ROCKET_INT4_CACHE_MB: int4 weight budget in MB (0 = unlimited). Caps BOTH the
    // one-shot host int4 cache and the resident int4 NPU-BO total (the nibble-packed
    // resident weights are ~1/4 fp16, so a full 12B fits a few GB).
    if (const char * e = getenv("ROCKET_INT4_CACHE_MB")) {
        size_t b; if (rocket_parse_mb_budget("ROCKET_INT4_CACHE_MB", e, &b)) ctx->int4_cache_budget = b;
    }
    // The resident native-quant EXPERT budget (ROCKET_MOE_CACHE_MB, or auto from
    // MemAvailable). Read from the one process-wide helper the residency PRE-FLIGHT also
    // reads, so the decision taken in supports_op and the charge taken here are against the
    // same number -- see rk_moe_ram_budget. Register this backend with the pre-flight ledger
    // at the same time, which is what tells it how many worker fds (hence how much IOVA
    // window) the experts will actually be spread over.
    ctx->moe_cache_budget = rk_moe_ram_budget();
    // ROCKET_BF16_CACHE_MB: host fp32 weight cache for the ROCKET_BF16 datapath, in MB.
    // Default 0 = OFF, unlike every other cache here, because this one holds fp32 -- twice
    // the bf16 weight it was derived from. What it buys is the per-micro-batch BF16/F16 ->
    // fp32 conversion, which is that route's dominant host term; run ROCKET_MM_PROFILE and
    // read the dequant bucket to decide whether the RAM is worth it on a given model.
    if (const char * e = getenv("ROCKET_BF16_CACHE_MB")) {
        size_t b;
        if (rocket_parse_mb_budget("ROCKET_BF16_CACHE_MB", e, &b)) {
            ctx->bf16_cache_budget = b ? b : (size_t)-1;   // an explicit 0 means unlimited here
            ROCKET_LOGI("[rocket] ROCKET_BF16_CACHE_MB=%s -> bf16 fp32 weight cache %s\n",
                        e, b ? "set" : "unlimited");
        }
    }
    // ROCKET_DEQUANT_CACHE_MB: host fp16 cache for the streaming quant path's per-micro-batch
    // dequant, in MB (explicit 0 = unlimited). Default off = the shipped path. This is the
    // -ub lever's MECHANISM CONTROL, not a recommendation: it removes the dequant term alone
    // -- the per-call pack/upload and the placement stay the shipped streaming path -- so a
    // stock-vs-ub2048 A/B under it prices what the flag buys BEYOND dequant amortization,
    // the dense analogue of the MoE units' ROCKET_MOE=0 arm. As a user lever it is dominated
    // by ROCKET_QUANT_RESIDENT: the same fp16 footprint buys strictly more there.
    if (const char * e = getenv("ROCKET_DEQUANT_CACHE_MB")) {
        size_t b;
        if (rocket_parse_mb_budget("ROCKET_DEQUANT_CACHE_MB", e, &b)) {
            ctx->dq_cache_budget = b ? b : (size_t)-1;
            ROCKET_LOGI("[rocket] ROCKET_DEQUANT_CACHE_MB=%s -> host fp16 dequant cache %s\n",
                        e, b ? "set" : "unlimited");
        }
    }
    const int backend_n_threads = ctx->n_threads;   // ctx is released to the backend below
    ggml_backend_t backend = new ggml_backend {
        .guid    = ggml_backend_rocket_guid(),
        .iface   = rocket_backend_i,
        .device  = ggml_backend_reg_dev_get(ggml_backend_rocket_reg(), 0),
        .context = ctx.get(),
    };
    ctx.release();   // ownership transferred to backend->context; freed in ggml_backend_rocket_free
    // Register with the MoE residency ledger only once the backend exists, so the claim is
    // paired with the ggml_backend_rocket_free that releases it. It also tells the pre-flight
    // how many worker fds the resident experts will be spread over -- the 4 GB IOVA window is
    // per fd, so that count is half of the ceiling it reserves against.
    rk_moe_preflight_open(backend_n_threads);
    return backend;
}

bool ggml_backend_is_rocket(ggml_backend_t backend) {
    return backend != NULL && ggml_guid_matches(backend->guid, ggml_backend_rocket_guid());
}

void ggml_backend_rocket_moe_stats(ggml_backend_t backend, long * n_resident, long * n_streamed) {
    GGML_ASSERT(ggml_backend_is_rocket(backend));
    const ggml_backend_rocket_context * ctx = (const ggml_backend_rocket_context *)backend->context;
    if (n_resident) *n_resident = ctx->moe_n_resident;
    if (n_streamed) *n_streamed = (long)ctx->moe_streamed_keys.size();
}

long ggml_backend_rocket_route_ops(ggml_backend_t backend, const char * route) {
    GGML_ASSERT(ggml_backend_is_rocket(backend));
    const ggml_backend_rocket_context * ctx = (const ggml_backend_rocket_context *)backend->context;
    if (!route) {
        long total = 0;
        for (const auto & kv : ctx->route_ops) total += kv.second;
        return total;
    }
    auto it = ctx->route_ops.find(route);
    return it == ctx->route_ops.end() ? 0 : it->second;
}

long ggml_backend_rocket_cpu_fallbacks(ggml_backend_t backend) {
    GGML_ASSERT(ggml_backend_is_rocket(backend));
    return ((const ggml_backend_rocket_context *)backend->context)->n_cpu_fallbacks;
}

void ggml_backend_rocket_set_n_threads(ggml_backend_t backend, int n_threads) {
    GGML_ASSERT(ggml_backend_is_rocket(backend));
    ggml_backend_rocket_context * ctx = (ggml_backend_rocket_context *)backend->context;
    // Clamp to the same 1..8 worker range the ROCKET_N_THREADS env path enforces, so
    // the public API can't install a 0/negative/huge worker count that the lazy
    // rocket_*_create paths would pass to the driver. Out-of-range -> clamp + warn
    // rather than silently store a bad value.
    int v = n_threads;
    if (v < 1) v = 1;
    if (v > 8) v = 8;
    if (v != n_threads)
        GGML_LOG_WARN("%s: n_threads=%d out of range, clamped to %d (valid 1..8)\n",
                      __func__, n_threads, v);
    // Effective only BEFORE the first offload: every per-route context and fd captures the
    // worker count at lazy-create time, so a call after the first offload updates the field
    // but not the live worker pools. This matches the header contract ("call before graph
    // compute"); warn if the resources already exist so the no-op is not silent. The probe
    // must name EVERY lazily created resource -- one omitted is a route on which the warning
    // does not fire and the no-op is silent again.
    const bool workers_live = ctx->dev || ctx->stream || ctx->i8_dev || ctx->i4_dev
        || ctx->int8_fd >= 0 || ctx->int4_fd >= 0 || ctx->bf16_fd >= 0
        || ctx->bf16_stream || ctx->rk76_fd >= 0
        || ctx->fa_ctx || ctx->fa_fd >= 0;
    if (workers_live)
        GGML_LOG_WARN("%s: called after the first offload; worker pools already sized to "
                      "%d -> the new value (%d) does not reconfigure them\n",
                      __func__, ctx->n_threads, v);
    ctx->n_threads = v;
    // The MoE residency pre-flight sizes its IOVA budget from the worker count (the 4 GB
    // window is per fd), and it resolves that budget lazily at the first supports_op --
    // which is after this call in every host that uses it. Keep it told.
    rk_moe_preflight_set_workers(v);
}

#ifdef GGML_BACKEND_DL
// The op ORDINALS this .so was compiled with must name the same ops in the host's ggml, and
// nothing else checks that. GGML_BACKEND_API_VERSION does not move when ggml inserts or removes
// an op, and either shifts every ordinal after it. ggml 0.15 added COL2IM_1D ahead of
// FLASH_ATTN_EXT (73 -> 74), so a .so built against whisper.cpp 1.8.6 loads into 1.9.x, passes
// the version check, keeps offloading MUL_MAT (29, unmoved there) and never recognizes an
// attention op again. ggml 1.0.0 removed ADD1 ahead of MUL_MAT and DIAG_MASK_INF/ZERO ahead of
// FLASH_ATTN_EXT, so MUL_MAT moves 29 -> 28 and FLASH_ATTN_EXT 74 -> 71: a .so built before it
// would take the host's MUL_MAT_ID for MUL_MAT.
// ggml_op_name reads the HOST's name table, so asking it to name our ordinals compares the two
// enums at every op the backend switches on. (Every ordinal here is under 80 and every host
// ggml this builds against has more ops than that, so the lookup stays in the host's table.)
static bool rocket_host_op_ordinals_match(void) {
    static const struct { ggml_op op; const char * name; } ops[] = {
        { GGML_OP_NONE,           "NONE"           },
        { GGML_OP_MUL_MAT,        "MUL_MAT"        },
        { GGML_OP_MUL_MAT_ID,     "MUL_MAT_ID"     },
        { GGML_OP_RESHAPE,        "RESHAPE"        },
        { GGML_OP_VIEW,           "VIEW"           },
        { GGML_OP_PERMUTE,        "PERMUTE"        },
        { GGML_OP_TRANSPOSE,      "TRANSPOSE"      },
        { GGML_OP_FLASH_ATTN_EXT, "FLASH_ATTN_EXT" },
    };
    bool ok = true;
    for (const auto & e : ops) {
        const char * host = ggml_op_name(e.op);
        if (!host || strcmp(host, e.name) != 0) {
            GGML_LOG_ERROR("ggml-rocket: op ordinal %d is %s in this .so and %s in the host's ggml\n",
                           (int) e.op, e.name, host ? host : "(null)");
            ok = false;
        }
    }
    return ok;
}

// The dlopen entry. Declining here is the loader's own failure path: it logs that
// ggml_backend_init returned NULL, unloads the .so, and the host runs without the device.
static ggml_backend_reg_t ggml_backend_rocket_dl_init(void) {
    if (!rocket_host_op_ordinals_match()) {
        GGML_LOG_ERROR("ggml-rocket: this .so was built against a different ggml than the host "
                       "loading it; rebuild it with -DHOST_DIR pointing at this host's tree\n");
        return nullptr;
    }
    return ggml_backend_rocket_reg();
}

GGML_BACKEND_DL_IMPL(ggml_backend_rocket_dl_init)
#endif
