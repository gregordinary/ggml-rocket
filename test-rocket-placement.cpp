// SPDX-License-Identifier: MIT
// Copyright (C) 2026 The ggml-rocket authors
/*
 * test-rocket-placement.cpp — placement-gate regression guard for the rocket backend's
 * device supports_op / offload_op contract.
 *
 * The device-level supports_op is a pure function of the op's shape/type (no data, no
 * device handle), so this gate is metadata-only and runs ANYWHERE (CI included) — it
 * needs the backend registry, not an open NPU. It pins down exactly which MUL_MATs the
 * scheduler may pull onto the NPU and, just as importantly, which it must leave on the
 * CPU: the shape contract (K%32, N%16, K>=64, N>=64, M>=min_m), static-leaf-weight only,
 * and "MUL_MAT only". Complements test-rocket-matmul (the offloaded math) and
 * test-rocket-bf16 (the bf16 decode route).
 *
 * THE ACCEPT-SET IS PER-PART. On the RK3588 a weight reaches the NPU as fp16, so BF16 and
 * the ggml-quantized types are accepted (decoded / dequantized on the way) and attention
 * offloads. The RK3576 has no fp16 matmul encoder at all: its only matmul route is the
 * W8A8 one, which ROCKET_INT8 selects and which takes an F16/F32 leaf on a K%32/N%32 shape
 * -- so bf16, the quantized types and FLASH_ATTN_EXT are declined there, and declining is
 * correct (claiming them would hand the scheduler work only the host reference can do).
 * Each expectation below therefore names the part it holds for.
 */
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-rocket.h"
#include "test-common.h"   // rk_is_rk3576()

#include <cstdio>
#include <cstdlib>
#include <cstring>       // strcmp
#include <functional>
#include <unistd.h>      // fork/_exit — one child per cached-getenv MoE mode
#include <sys/wait.h>

// supports_op for a 2D mul_mat: W[K,N] (type wt, leaf) x X[K,M] (f32) -> f32 [N,M].
static bool mm_supported(ggml_backend_dev_t dev, int K, int N, int M, ggml_type wt) {
    ggml_init_params ip = { ggml_tensor_overhead()*4 + ggml_graph_overhead(), NULL, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * W = ggml_new_tensor_2d(ctx, wt, K, N);
    ggml_tensor * X = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
    ggml_tensor * dst = ggml_mul_mat(ctx, W, X);
    bool ok = ggml_backend_dev_supports_op(dev, dst);
    ggml_free(ctx);
    return ok;
}

// The same 2D mul_mat with one op_params slot written: a precision declaration (ggml.h,
// [TAG_GGML_PREC]; slot 0 the accumulator, 3 the activation) or the op hint (slot 1). The slot
// is written directly rather than through ggml_prec_set_*, which ggml before 0.25 lacks, so the
// case builds against every host this backend supports. `scale_src`, when given, is the source
// slot a quantization scale is attached at (ggml_mul_mat_ext's 2 for the weight's, 3 for the
// activation's).
static bool mm_declared(ggml_backend_dev_t dev, int K, int N, int M, ggml_type wt,
                        int slot, int32_t value, int scale_src = 0) {
    ggml_init_params ip = { ggml_tensor_overhead()*4 + ggml_graph_overhead(), NULL, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * W = ggml_new_tensor_2d(ctx, wt, K, N);
    ggml_tensor * X = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
    ggml_tensor * dst = rk_mul_mat(ctx, W, X);
    ((int32_t *) dst->op_params)[slot] = value;
    if (scale_src) dst->src[scale_src] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
    bool ok = ggml_backend_dev_supports_op(dev, dst);
    ggml_free(ctx);
    return ok;
}

// supports_op for a mul_mat whose src0 is a COMPUTED tensor (op != GGML_OP_NONE), the
// attention QK/AV case. We only offload static leaf weights, so this must be rejected.
static bool mm_computed_w_supported(ggml_backend_dev_t dev, int K, int N, int M) {
    ggml_init_params ip = { ggml_tensor_overhead()*8 + ggml_graph_overhead(), NULL, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * W0 = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, K, N);
    ggml_tensor * W  = ggml_scale(ctx, W0, 1.0f);   // W->op == GGML_OP_SCALE (non-leaf)
    ggml_tensor * X  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
    ggml_tensor * dst = ggml_mul_mat(ctx, W, X);
    bool ok = ggml_backend_dev_supports_op(dev, dst);
    ggml_free(ctx);
    return ok;
}

// offload_op (= MUL_MAT && supports_op) for a non-MUL_MAT compute op: a plain ADD must
// never be pulled onto the NPU.
static bool add_offloaded(ggml_backend_dev_t dev, int K, int M) {
    ggml_init_params ip = { ggml_tensor_overhead()*4 + ggml_graph_overhead(), NULL, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * A = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
    ggml_tensor * B = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
    ggml_tensor * dst = ggml_add(ctx, A, B);
    bool ok = ggml_backend_dev_offload_op(dev, dst);
    ggml_free(ctx);
    return ok;
}

// offload_op for the canonical offloadable GEMM; must agree with supports_op.
static bool mm_offloaded(ggml_backend_dev_t dev, int K, int N, int M) {
    ggml_init_params ip = { ggml_tensor_overhead()*4 + ggml_graph_overhead(), NULL, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * W = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, K, N);
    ggml_tensor * X = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
    ggml_tensor * dst = ggml_mul_mat(ctx, W, X);
    bool ok = ggml_backend_dev_offload_op(dev, dst);
    ggml_free(ctx);
    return ok;
}

// supports_op for a FLASH_ATTN_EXT op (the LLM-prefill attention offload). Q is
// [head_dim, n_tokens, n_head] F32; K/V are [head_dim, n_kv, n_kv_heads] (type kv_t);
// the mask is [n_kv, n_tokens_pad] F16. The ggml constructor (ggml_flash_attn_ext)
// already enforces head_dim / GQA / batch consistency, so this exercises the dtype and
// size floors our gate adds: n_tokens>=min_t, n_kv>=min_kv, head_dim%32, K/V F16,
// ALiBi off. `edit`, when given, changes the built op before it is asked about: the extents
// supports_op checks that the constructor does not, and the sources it can attach.
static bool fa_supported(ggml_backend_dev_t dev, int head_dim, int n_tokens, int n_head,
                         int n_kv, int n_kv_heads, ggml_type kv_t, float max_bias,
                         int32_t acc = 0,
                         const std::function<void(ggml_context *, ggml_tensor *)> & edit = nullptr) {
    ggml_init_params ip = { ggml_tensor_overhead()*8 + ggml_graph_overhead(), NULL, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, head_dim, n_tokens, n_head, 1);
    ggml_tensor * k = ggml_new_tensor_4d(ctx, kv_t, head_dim, n_kv, n_kv_heads, 1);
    ggml_tensor * v = ggml_new_tensor_4d(ctx, kv_t, head_dim, n_kv, n_kv_heads, 1);
    const int n_tok_pad = ((n_tokens + 31) / 32) * 32;             // mask rows padded (>= n_tokens)
    ggml_tensor * mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_kv, n_tok_pad);
    ggml_tensor * dst = ggml_flash_attn_ext(ctx, q, k, v, mask, 1.0f, max_bias, 0.0f);
    if (acc) ((int32_t *) dst->op_params)[3] = acc;   // the accumulator declaration's slot
    if (edit) edit(ctx, dst);
    bool ok = ggml_backend_dev_supports_op(dev, dst);
    ggml_free(ctx);
    return ok;
}

// supports_op for a MoE routed-expert op: As[K,N,n_expert] x B[K,1,n_tokens] with
// Ids[n_used,n_tokens] -> [N,n_used,n_tokens]. `name` is load-bearing, not decoration: the
// residency pre-flight keys its ledger on the weight's name, and an unnamed stack has no
// identity the resident expert cache could hold it under.
static bool moe_supported(ggml_backend_dev_t dev, int K, int N, int n_expert, int n_tokens,
                          ggml_type wt, const char * name, int n_used_in = 4,
                          int32_t src1_prec = 0, int32_t acc_prec = 0, int b_slots = 1,
                          const std::function<void(ggml_tensor *)> & edit = nullptr) {
    const int n_used = n_used_in;
    ggml_init_params ip = { ggml_tensor_overhead()*8 + ggml_graph_overhead(), NULL, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * as  = ggml_new_tensor_3d(ctx, wt, K, N, n_expert);
    if (name) ggml_set_name(as, name);
    ggml_tensor * b   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, b_slots, n_tokens);
    ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tokens);
    ggml_tensor * dst = rk_mul_mat_id(ctx, as, b, ids);
    if (src1_prec) ((int32_t *) dst->op_params)[3] = src1_prec;   // the activation's slot
    if (acc_prec)  ((int32_t *) dst->op_params)[0] = acc_prec;    // the accumulator's slot
    if (edit) edit(dst);
    bool ok = ggml_backend_dev_supports_op(dev, dst);
    ggml_free(ctx);
    return ok;
}

#define CHECK(cond, msg) do { bool _c = (cond); \
    printf("  [%s] %s\n", _c ? "PASS" : "FAIL", msg); if (!_c) fails++; } while (0)

// ---------------------------------------------------------------------------
// MoE expert placement (MUL_MAT_ID) — the residency pre-flight
// ---------------------------------------------------------------------------
// ROCKET_MOE's three states and the pre-flight's budget are read ONCE per process (cached
// getenv, and the budget is deliberately frozen so it cannot shrink under its own ingest),
// so each mode gets its own forked child rather than a setenv the running process would
// not see. Each child returns its own failure count.
//
// The pre-flight's ledger is also cumulative across the stacks a child asks about, which is
// the point of it -- so a child asserts at most one "does not fit" case, and asks about the
// fitting stacks first.
static int moe_child(const char * moe, const char * budget_mb) {
    if (moe)       setenv("ROCKET_MOE", moe, 1); else unsetenv("ROCKET_MOE");
    if (budget_mb) setenv("ROCKET_MOE_CACHE_MB", budget_mb, 1);

    ggml_backend_reg_t reg = ggml_backend_rocket_reg();
    ggml_backend_dev_t dev = ggml_backend_reg_dev_get(reg, 0);
    const bool rk76 = rk_is_rk3576();
    int fails = 0;

    // K/N are the int8 route's contract (K%32, N%32, K>=64, N>=64) and K picks a legal
    // quant K-group; n_tokens clears the prefill floor (ROCKET_MOE_MIN_TOKENS, 128).
    //
    // These are gpt-oss-20b's REAL expert dimensions, not a token 256x256, because the
    // placement gate now has a per-dispatch WORK floor (M_e * K * N) and a toy shape sits
    // three orders of magnitude under it -- every "should offload" case would pass for the
    // wrong reason, or rather fail for one. The DeepSeek-V2-Lite cases below use that
    // model's real 2048x1408 for the same reason: the whole point of those cells is that
    // K * N differs 2.88x between the two architectures.
    const int EK = 2880, EN = 2880, NE = 8, NT = 512;
    const int DK = 2048, DN = 1408;                  // DeepSeek-V2-Lite's expert GEMM

    if (!moe) {   // AUTO — the default
        printf("  -- ROCKET_MOE unset (AUTO) --\n");
        // A declared activation precision the route cannot meet. These come first because a
        // decline charges nothing to the pre-flight's ledger, and the accept right after them,
        // the same stack shape and type with nothing declared, is what makes them non-vacuous.
        // F32 is what llama.cpp declares on Mistral4's routed down-projection. F16 is declined
        // too, because the native route quantizes a quantized expert's activation to int8.
        CHECK( !moe_supported(dev, EK, EN, NE, NT, GGML_TYPE_Q8_0, "blk.20.ffn_down_exps.weight", 4, 10),
               "MoE: Q8_0 experts, src1 F32 declared -> CPU (Mistral4's down_exps)" );
        CHECK( !moe_supported(dev, EK, EN, NE, NT, GGML_TYPE_Q8_0, "blk.21.ffn_down_exps.weight", 4, 20),
               "MoE: Q8_0 experts, src1 F16 declared -> CPU (the native route is int8)" );
        // NVFP4 experts at Inkling-2-Mini's gate_up shape (2304x2304, 8 used; 32 of its 128
        // experts, which keeps M_e at 128 and the reservation small). llama.cpp declares a BF16
        // accumulator on every NVFP4 matmul. The native route's int32 partials and fp32 combine
        // meet it, and so does the pre-scaled fp16 fallback; an F32 declaration is still met
        // by no route. The decline comes first: it charges nothing to the ledger.
        CHECK( !moe_supported(dev, 2304, 2304, 32, NT, GGML_TYPE_NVFP4,
                              "blk.22.ffn_gate_up_exps.weight", 8, 0, 10),
               "MoE: NVFP4 experts, acc F32 declared  -> CPU" );
        CHECK( moe_supported(dev, 2304, 2304, 32, NT, GGML_TYPE_NVFP4,
                             "blk.23.ffn_gate_up_exps.weight", 8, 0, 15) == !rk76,
               rk76 ? "MoE: NVFP4 experts, acc BF16 declared -> CPU (rk3576)"
                    : "MoE: NVFP4 experts, acc BF16 declared -> offload (int8 native, pre-scaled fallback)" );
        // A scale operand (ggml_mul_mat_id_ext's src[3] and src[4]) is applied by no route.
        for (int slot = 3; slot <= 4; slot++) {
            CHECK( !moe_supported(dev, 2304, 2304, 32, NT, GGML_TYPE_NVFP4,
                                  "blk.24.ffn_gate_up_exps.weight", 8, 0, 15, 1,
                                  [slot](ggml_tensor * d) { d->src[slot] = d->src[1]; }),
                   slot == 3 ? "MoE: NVFP4 experts, weight scale operand -> CPU"
                             : "MoE: NVFP4 experts, activation scale operand -> CPU" );
        }
        // A quantized expert stack that fits: the native-quant route, which is the only MoE
        // route measured to WIN. RK3576 declines it -- there is no encoder for this
        // datapath on that part, so claiming it would hand the scheduler host-reference work.
        CHECK( moe_supported(dev, EK, EN, NE, NT, GGML_TYPE_Q8_0, "blk.0.ffn_gate_exps.weight") == !rk76,
               rk76 ? "MoE: Q8_0 experts, fits budget  -> CPU (no expert encoder on rk3576)"
                    : "MoE: Q8_0 experts, fits budget  -> offload (native-quant, reserved)" );
        // An F16/BF16/F32 stack has no per-micro-batch host dequant to delete, so the only
        // route left for it is the streaming one that measured 0.42-0.90x. Not a default.
        CHECK( !moe_supported(dev, EK, EN, NE, NT, GGML_TYPE_F16, "blk.1.ffn_gate_exps.weight"),
               "MoE: F16 experts                -> CPU (no dequant to delete)" );
        // No stable name -> nothing the resident cache could key the ingest on, so the
        // pre-flight cannot reserve it and the runtime would stream it.
        CHECK( !moe_supported(dev, EK, EN, NE, NT, GGML_TYPE_Q8_0, nullptr),
               "MoE: unnamed expert stack       -> CPU (nothing to reserve)" );
        // Decode and short micro-batches: M_e ~ n_tokens*n_used/n_expert is too small.
        CHECK( !moe_supported(dev, EK, EN, NE, 1, GGML_TYPE_Q8_0, "blk.2.ffn_gate_exps.weight"),
               "MoE: n_tokens=1 (decode)        -> CPU" );
        // The shape contract, same int8 k-group/N-group the dense W8A8 route uses.
        CHECK( !moe_supported(dev, 80, EN, NE, NT, GGML_TYPE_Q8_0, "blk.3.ffn_gate_exps.weight"),
               "MoE: K%32!=0 (K=80)             -> CPU" );
        // THREE FLOORS, and each pair below isolates one of them: the declined case clears the
        // other two, and the accepted case differs from it by one token. The values are the
        // defaults (ROCKET_MOE_MIN_TOKENS 128, ROCKET_MOE_M_BUCKET 16, ROCKET_MOE_MIN_WORK 30
        // MMAC); see supports_op for the map they are fitted to.
        //
        // The default -ub on the two models the old floors declined or admitted on rows alone.
        // gpt-oss's 4-of-32 gives 512 tokens 64 rows an expert (531 MMAC a dispatch);
        // DeepSeek-V2-Lite's 6-of-64 gives 48 (138 MMAC). Both win: 2.55x and 1.52x forced at
        // pp512 in one micro-batch, steady state, and DeepSeek 1.46x at pp2048 -ub 512
        // [HW sweep 2026-11-24].
        CHECK( moe_supported(dev, EK, EN, 32, 512, GGML_TYPE_Q8_0,
                             "blk.4.ffn_gate_exps.weight", 4) == !rk76,
               rk76 ? "MoE: 4-of-32, M_e=64, 531 MMAC  -> CPU (no expert encoder on rk3576)"
                    : "MoE: 4-of-32, M_e=64, 531 MMAC  -> offload" );
        CHECK( moe_supported(dev, DK, DN, 64, 512, GGML_TYPE_Q8_0,
                             "blk.5.ffn_gate_exps.weight", 6) == !rk76,
               rk76 ? "MoE: 6-of-64, M_e=48, 138 MMAC  -> CPU (rk3576)"
                    : "MoE: 6-of-64, M_e=48, 138 MMAC  -> offload" );
        CHECK( moe_supported(dev, DK, DN, 64, 2048, GGML_TYPE_Q8_0,
                             "blk.6.ffn_gate_exps.weight", 6) == !rk76,
               rk76 ? "MoE: 6-of-64, M_e=192 at pp2048 -> CPU (rk3576)"
                    : "MoE: 6-of-64, M_e=192 at pp2048 -> offload" );

        // THE TOKEN FLOOR. 4-of-8 at gpt-oss's shape gives 127 tokens 63 rows and 522 MMAC,
        // over the row and work floors, so only the token floor declines it. 4-of-32 at 128
        // tokens is M_e 16 and 133 MMAC, where gpt-oss measured 1.68x.
        CHECK( !moe_supported(dev, EK, EN, NE, 127, GGML_TYPE_Q8_0,
                              "blk.7.ffn_gate_exps.weight", 4),
               "MoE: n_tokens=127, M_e=63, 522 MMAC -> CPU (under the token floor)" );
        CHECK( moe_supported(dev, EK, EN, 32, 128, GGML_TYPE_Q8_0,
                             "blk.8.ffn_gate_exps.weight", 4) == !rk76,
               rk76 ? "MoE: n_tokens=128, M_e=16, 133 MMAC -> CPU (rk3576)"
                    : "MoE: n_tokens=128, M_e=16, 133 MMAC -> offload (at the token floor)" );

        // THE ROW FLOOR, a tile-geometry requirement. 2-of-32 at gpt-oss's shape gives 255
        // tokens 15 rows and 124 MMAC, over the token and work floors, so only the row floor
        // declines it; 256 tokens give 16.
        CHECK( !moe_supported(dev, EK, EN, 32, 255, GGML_TYPE_Q8_0,
                              "blk.9.ffn_gate_exps.weight", 2),
               "MoE: 2-of-32 M_e=15, 124 MMAC  -> CPU (under the row floor)" );
        CHECK( moe_supported(dev, EK, EN, 32, 256, GGML_TYPE_Q8_0,
                             "blk.10.ffn_gate_exps.weight", 2) == !rk76,
               rk76 ? "MoE: 2-of-32 M_e=16, 133 MMAC  -> CPU (rk3576)"
                    : "MoE: 2-of-32 M_e=16, 133 MMAC  -> offload (at the row floor)" );

        // THE PER-DISPATCH WORK FLOOR, the one a row floor cannot be. Qwen3-30B-A3B's 8-of-128
        // at its 2048x768 expert GEMM: 256 tokens give 16 rows and 25 MMAC, over the row floor,
        // and measured 1.05x, under the materiality bar; 319 give 19 rows and 29.9 MMAC; 320
        // give 20 rows and 31.5 MMAC; 512 give 32 rows and 50 MMAC, measured 1.15x. At the
        // same 16 rows gpt-oss's 2880x2880 GEMM carries 133 MMAC and is accepted above.
        const int QK = 2048, QN = 768;                   // Qwen3-30B-A3B's expert GEMM
        CHECK( !moe_supported(dev, QK, QN, 128, 256, GGML_TYPE_Q8_0,
                              "blk.11.ffn_gate_exps.weight", 8),
               "MoE: 8-of-128 M_e=16, 25 MMAC  -> CPU (under the work floor)" );
        CHECK( !moe_supported(dev, QK, QN, 128, 319, GGML_TYPE_Q8_0,
                              "blk.12.ffn_gate_exps.weight", 8),
               "MoE: 8-of-128 M_e=19, 29.9 MMAC -> CPU (under the work floor)" );
        CHECK( moe_supported(dev, QK, QN, 128, 320, GGML_TYPE_Q8_0,
                             "blk.13.ffn_gate_exps.weight", 8) == !rk76,
               rk76 ? "MoE: 8-of-128 M_e=20, 31.5 MMAC -> CPU (rk3576)"
                    : "MoE: 8-of-128 M_e=20, 31.5 MMAC -> offload (over the work floor)" );
        return fails;
    }
    if (moe[0] == '0') {
        printf("  -- ROCKET_MOE=0 (OFF) --\n");
        CHECK( !moe_supported(dev, EK, EN, NE, NT, GGML_TYPE_Q8_0, "blk.0.ffn_gate_exps.weight"),
               "MoE: Q8_0 experts, ROCKET_MOE=0 -> CPU" );
        return fails;
    }
    printf("  -- ROCKET_MOE=1 (FORCED) --\n");
    // FORCED claims everything the handler can compute, which is what the archived MoE
    // measurements were taken under: the fp16 streaming route included, and with no
    // residency reservation. It is the A/B arm, not the recommended setting.
    CHECK( moe_supported(dev, EK, EN, NE, NT, GGML_TYPE_F16, "blk.0.ffn_gate_exps.weight") == !rk76,
           rk76 ? "MoE: F16 experts, ROCKET_MOE=1  -> CPU (rk3576 has no MoE route at all)"
                : "MoE: F16 experts, ROCKET_MOE=1  -> offload (the streaming A/B arm)" );
    CHECK( !moe_supported(dev, EK, EN, NE, 1, GGML_TYPE_Q8_0, "blk.1.ffn_gate_exps.weight"),
           "MoE: n_tokens=1, ROCKET_MOE=1   -> CPU (the prefill floor still holds)" );
    // An F16 stack takes the fp16 streaming route, so it meets an F16 declaration and not F32.
    CHECK( moe_supported(dev, EK, EN, NE, NT, GGML_TYPE_F16, "blk.2.ffn_down_exps.weight", 4, 20) == !rk76,
           rk76 ? "MoE: F16 experts, src1 F16 declared -> CPU (rk3576)"
                : "MoE: F16 experts, src1 F16 declared -> offload (the fp16 route meets it)" );
    CHECK( !moe_supported(dev, EK, EN, NE, NT, GGML_TYPE_F16, "blk.3.ffn_down_exps.weight", 4, 10),
           "MoE: F16 experts, src1 F32 declared -> CPU" );
    // The extents the handler indexes by, in the mode with no other gate behind them. b's slot
    // dim may be anything that divides the routed slots, which is ggml_mul_mat_id's own contract.
    auto moe_edit = [&](int slots, const std::function<void(ggml_tensor *)> & e) {
        return moe_supported(dev, EK, EN, NE, NT, GGML_TYPE_F16, "blk.4.ffn_down_exps.weight", 4, 0, 0, slots, e);
    };
    for (int slots : { 1, 2, 4 }) {
        char what[96];
        snprintf(what, sizeof what, "MoE: b with %d of 4 slots        -> %s", slots, rk76 ? "CPU (rk3576)" : "offload (broadcasts)");
        CHECK( moe_edit(slots, [](ggml_tensor *) {}) == !rk76, what );
    }
    CHECK( !moe_edit(1, [](ggml_tensor * d) { d->src[1]->ne[1] = 3; }),
           "MoE: b's slot dim not dividing the slots -> CPU" );
    CHECK( !moe_edit(1, [](ggml_tensor * d) { d->src[1]->ne[1] = 0; }),
           "MoE: b with no slot             -> CPU" );
    CHECK( !moe_edit(1, [](ggml_tensor * d) { d->src[1]->ne[2] = 128; }),
           "MoE: b with fewer tokens than ids -> CPU" );
    CHECK( !moe_edit(1, [](ggml_tensor * d) { d->src[1]->ne[3] = 2; }),
           "MoE: b with a batch dim         -> CPU" );
    CHECK( !moe_edit(1, [](ggml_tensor * d) { d->src[2]->ne[2] = 2; }),
           "MoE: ids with a batch dim       -> CPU" );
    CHECK( !moe_edit(1, [](ggml_tensor * d) { d->src[0]->ne[2] = 0; }),
           "MoE: no experts                 -> CPU" );
    CHECK( !moe_edit(1, [](ggml_tensor * d) { d->ne[0] = 1440; }),
           "MoE: dst narrower than N        -> CPU" );
    CHECK( !moe_edit(1, [](ggml_tensor * d) { d->ne[1] = 2; }),
           "MoE: dst with fewer slots       -> CPU" );
    CHECK( !moe_edit(1, [](ggml_tensor * d) { d->ne[2] = 128; }),
           "MoE: dst with fewer tokens      -> CPU" );
    return fails;
}

// The budget-exhaustion case gets its own child: it needs a budget small enough that a
// stack cannot fit, and the budget is frozen for the life of the process.
static int moe_budget_child(void) {
    setenv("ROCKET_MOE_CACHE_MB", "1", 1);   // 1 MB: smaller than any real expert stack
    unsetenv("ROCKET_MOE");
    ggml_backend_reg_t reg = ggml_backend_rocket_reg();
    ggml_backend_dev_t dev = ggml_backend_reg_dev_get(reg, 0);
    int fails = 0;
    printf("  -- ROCKET_MOE unset (AUTO), ROCKET_MOE_CACHE_MB=1 --\n");
    // A stack the budget cannot hold is never half-ingested. It streams where its experts receive
    // ROCKET_MOE_STREAM_ROWS rows (default 32), and stays on the CPU below that: 4 of 32 routed
    // gives 32 rows at 256 tokens and 31 at 255.
    // Real expert dimensions, deliberately: a toy 256x256 stack is declined by the per-dispatch
    // work floor long before the budget is consulted, so the case would pass while testing
    // nothing about the pre-flight.
    const bool rk76 = rk_is_rk3576();
    CHECK( !moe_supported(dev, 2880, 2880, 32, 255, GGML_TYPE_Q8_0, "blk.0.ffn_gate_exps.weight"),
           "MoE: over the RAM budget, M_e=31 -> CPU (under the stream floor)" );
    CHECK( moe_supported(dev, 2880, 2880, 32, 256, GGML_TYPE_Q8_0, "blk.0.ffn_gate_exps.weight") == !rk76,
           rk76 ? "MoE: over the RAM budget, M_e=32 -> CPU (rk3576)"
                : "MoE: over the RAM budget, M_e=32 -> offload (streamed, the same stack)" );
    CHECK( !moe_supported(dev, 2880, 2880, 32, 255, GGML_TYPE_Q8_0, "blk.0.ffn_gate_exps.weight"),
           "MoE: and M_e=31 again            -> CPU (the stream half is per micro-batch)" );
    CHECK( moe_supported(dev, 2880, 2880, 32, 512, GGML_TYPE_Q8_0, "blk.1.ffn_gate_exps.weight") == !rk76,
           rk76 ? "MoE: over budget, first asked at M_e=64 -> CPU (rk3576)"
                : "MoE: over budget, first asked at M_e=64 -> offload (streamed)" );
    return fails;
}

// ROCKET_MOE_STREAM_ROWS=0 restores the placement that leaves every unreserved stack on the CPU.
static int moe_budget_nostream_child(void) {
    setenv("ROCKET_MOE_CACHE_MB", "1", 1);
    setenv("ROCKET_MOE_STREAM_ROWS", "0", 1);
    unsetenv("ROCKET_MOE");
    ggml_backend_dev_t dev = ggml_backend_reg_dev_get(ggml_backend_rocket_reg(), 0);
    int fails = 0;
    printf("  -- ROCKET_MOE unset (AUTO), ROCKET_MOE_CACHE_MB=1, ROCKET_MOE_STREAM_ROWS=0 --\n");
    CHECK( !moe_supported(dev, 2880, 2880, 8, 512, GGML_TYPE_Q8_0, "blk.0.ffn_gate_exps.weight"),
           "MoE: stack over the RAM budget  -> CPU (streaming off)" );
    return fails;
}

// ROCKET_MOE_CHARGE_ALL_SOURCE, the corrected admission charge. Two children at the SAME
// budget over the SAME four stacks in ONE mmap-shaped weight buffer: the default admits
// more of them than the knob does, and the difference is exactly the source bytes of the
// stacks that are never placed.
//
// The buffer is real here, and it has to be. The knob charges `a->buffer`'s size, which
// stands in for llama.cpp's mmapped weight buffer, and every other case in this file builds
// its tensors with `no_alloc` so that pointer is null. It also has to hold MORE THAN ONE
// stack: with one stack per buffer the two accountings charge the same bytes and the case
// would pass while testing nothing.
//
// Real gpt-oss expert dimensions, with n_expert cut to 4 to keep the allocation near
// 141 MB. M_e is 512*4/4 = 512, over both the tile granule and the per-dispatch work floor,
// so the stacks are declined on the budget and not on a shape rule.
#define RK_MOE_SRC_STACKS 4
static int moe_src_charge_cases(bool all_src) {
    if (all_src) setenv("ROCKET_MOE_CHARGE_ALL_SOURCE", "1", 1);
    else         unsetenv("ROCKET_MOE_CHARGE_ALL_SOURCE");
    setenv("ROCKET_MOE_STREAM_ROWS", "0", 1);   // count the reserved stacks, not the streamed ones
    unsetenv("ROCKET_MOE");

    ggml_backend_reg_t reg = ggml_backend_rocket_reg();
    ggml_backend_dev_t dev = ggml_backend_reg_dev_get(reg, 0);

    const int EK = 2880, EN = 2880, NE = 4, NT = 512, NUSED = 4;
    ggml_init_params ip = { ggml_tensor_overhead()*(RK_MOE_SRC_STACKS + 8) + ggml_graph_overhead(),
                            NULL, true };
    ggml_context * wctx = ggml_init(ip);
    ggml_tensor * as[RK_MOE_SRC_STACKS];
    for (int i = 0; i < RK_MOE_SRC_STACKS; i++) {
        as[i] = ggml_new_tensor_3d(wctx, GGML_TYPE_Q8_0, EK, EN, NE);
        char nm[64]; snprintf(nm, sizeof(nm), "blk.%d.ffn_gate_exps.weight", i);
        ggml_set_name(as[i], nm);
    }
    // The rocket backend's buffer type IS the CPU buffer type, so this allocates plain host
    // memory and gives the four stacks one shared ggml_backend_buffer, which is the shape
    // llama.cpp's mmapped weight buffer has.
    ggml_backend_buffer_t buf =
        ggml_backend_alloc_ctx_tensors_from_buft(wctx, ggml_backend_cpu_buffer_type());
    if (!buf) {
        printf("  [FAIL] could not allocate the shared expert weight buffer\n");
        ggml_free(wctx);
        return 1;
    }

    // The budget is set from the buffer, not typed in, because what discriminates the two
    // accountings is a ratio and not a byte count. At 1.6x the source the default admits
    // three of the four stacks and the knob two: the default needs `k * (codes + source/k)`
    // to fit, the knob `source + k * codes`, and between 1.5x and 1.7x those give different
    // k for any codes-to-source ratio near 1. The pre-flight resolves its budget lazily at
    // the first supports_op, so setting it here is in time.
    char budget[32];
    snprintf(budget, sizeof(budget), "%zu",
             (size_t)((ggml_backend_buffer_get_size(buf) * 16 / 10) >> 20));
    setenv("ROCKET_MOE_CACHE_MB", budget, 1);

    int admitted = 0;
    for (int i = 0; i < RK_MOE_SRC_STACKS; i++) {
        ggml_init_params gp = { ggml_tensor_overhead()*8 + ggml_graph_overhead(), NULL, true };
        ggml_context * gctx = ggml_init(gp);
        ggml_tensor * b   = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, EK, 1, NT);
        ggml_tensor * ids = ggml_new_tensor_2d(gctx, GGML_TYPE_I32, NUSED, NT);
        ggml_tensor * dst = ggml_mul_mat_id(gctx, as[i], b, ids);
        if (ggml_backend_dev_supports_op(dev, dst)) admitted++;
        ggml_free(gctx);
    }
    ggml_backend_buffer_free(buf);
    ggml_free(wctx);
    return admitted;
}
static int moe_src_default_child(void) { return moe_src_charge_cases(false); }
static int moe_src_knob_child(void)    { return moe_src_charge_cases(true);  }

// Run one child's cases in a forked process and return its failure count. The knobs the
// child sets are cached-getenv statics; a fork is what keeps them independent.
static int run_moe_child(int (*fn)(void)) {
    fflush(stdout);
    pid_t pid = fork();
    if (pid < 0) { printf("  [FAIL] fork() for the MoE placement cases\n"); return 1; }
    if (pid == 0) { int f = fn(); fflush(stdout); _exit(f > 100 ? 100 : f); }
    int st = 0;
    waitpid(pid, &st, 0);
    if (!WIFEXITED(st)) { printf("  [FAIL] MoE placement child did not exit cleanly\n"); return 1; }
    return WEXITSTATUS(st);
}
// ROCKET_INT8 / ROCKET_INT4 quantize an F16/F32 weight's activation, so under them a declared
// activation rank is met only down to Q8 / Q4. RK3588 only: the RK3576 has run with ROCKET_INT8
// set from the start of main, and its cases there already cover a Q8 route.
static int prec_quant_child(const char * knob) {
    setenv(knob, "1", 1);
    ggml_backend_reg_t reg = ggml_backend_rocket_reg();
    ggml_backend_dev_t dev = ggml_backend_reg_dev_get(reg, 0);
    int fails = 0;
    const bool i4 = strcmp(knob, "ROCKET_INT4") == 0;
    printf("  -- %s=1, precision declarations --\n", knob);
    CHECK( !mm_declared(dev, 256, 128, 256, GGML_TYPE_F16, 3, 20),
           i4 ? "src1 F16 declared, INT4 -> CPU" : "src1 F16 declared, INT8 -> CPU" );
    CHECK(  mm_declared(dev, 256, 128, 256, GGML_TYPE_F16, 3, 30) == !i4,
           i4 ? "src1 Q8 declared,  INT4 -> CPU (the route is 4-bit)"
              : "src1 Q8 declared,  INT8 -> offload" );
    CHECK(  mm_declared(dev, 256, 128, 256, GGML_TYPE_F16, 3, 40),
           i4 ? "src1 Q4 declared,  INT4 -> offload" : "src1 Q4 declared,  INT8 -> offload" );
    // A GGUF-quantized weight takes the dequant->fp16 route under either knob.
    CHECK(  mm_declared(dev, 256, 128, 512, GGML_TYPE_Q8_0, 3, 20),
           "Q8_0 weight, src1 F16 declared -> offload (dequant->fp16, not the quantizing route)" );
    return fails;
}
static int prec_int8_child(void) { return prec_quant_child("ROCKET_INT8"); }
static int prec_int4_child(void) { return prec_quant_child("ROCKET_INT4"); }

static int moe_auto_child(void)   { return moe_child(nullptr, nullptr); }
static int moe_off_child(void)    { return moe_child("0", nullptr); }
static int moe_forced_child(void) { return moe_child("1", nullptr); }

int main() {
    // The RK3576's only matmul route is the W8A8 one, and ROCKET_INT8 selects it. Set it
    // BEFORE the first supports_op call: rocket_int8_mode_on() caches the knob on first
    // read, so a later setenv would not be seen. With it unset the part offloads no matmul
    // at all, which is correct but asserts nothing.
    const bool rk76 = rk_is_rk3576();
    if (rk76) setenv("ROCKET_INT8", "1", 1);

    ggml_backend_reg_t reg = ggml_backend_rocket_reg();
    if (!reg || ggml_backend_reg_dev_count(reg) == 0) {
        fprintf(stderr, "rocket backend registry/device unavailable\n");
        return 1;
    }
    ggml_backend_dev_t dev = ggml_backend_reg_dev_get(reg, 0);

    int fails = 0;
    // The int8 / int4 precision children go FIRST: the knobs they set are cached on first read,
    // and a fork inherits the parent's cache, so they must run before this process asks
    // supports_op about any declared activation precision.
    if (!rk76) {
        fails += run_moe_child(prec_int8_child);
        fails += run_moe_child(prec_int4_child);
    }
    const int K = 256, N = 128, M = 256;   // valid F16/F32 shape (floor = rocket_min_m, default 24)
    const int Mq = 48;                     // quantized floor = rocket_min_m_quant (default 48 for a weight in a host buffer)
    const int Mlo = 47;                    // above the F16 floor, below the quantized one

    // ACCEPT — the canonical static-weight GEMM we offload (F16, F32, and BF16 weights;
    // a BF16 weight is decoded to fp16 on the streaming/mt path, same as F32).
    CHECK( mm_supported(dev, K, N, M, GGML_TYPE_F16),  "F16 leaf weight, valid shape  -> offload" );
    CHECK( mm_supported(dev, K, N, M, GGML_TYPE_F32),  "F32 leaf weight, valid shape  -> offload" );
    // BF16 reaches the NPU by being decoded to fp16 — an RK3588-only route. The RK3576's
    // W8A8 entry takes an F16/F32 leaf and quantizes it itself; bf16 is not on its list.
    CHECK( mm_supported(dev, K, N, M, GGML_TYPE_BF16) == !rk76,
           rk76 ? "BF16 leaf weight              -> CPU (no bf16 decode route on rk3576)"
                : "BF16 leaf weight, valid shape -> offload (decoded to fp16)" );

    // ACCEPT — quantized leaf weights: dequantized to fp16 on the streaming/mt path, but
    // only at M >= rocket_min_m_quant (the per-microbatch dequant needs more rows to
    // amortize than the F16 path). K=256 is a whole number of blocks for Q8_0 (block 32)
    // and the K-quants (256).
    // On the RK3576 there is no dequant->fp16 path to reach, so a ggml-quantized weight
    // stays on the CPU whatever M is.
    CHECK( mm_supported(dev, K, N, Mq, GGML_TYPE_Q8_0) == !rk76,
           rk76 ? "Q8_0 leaf                            -> CPU (no dequant->fp16 on rk3576)"
                : "Q8_0 leaf, K%32==0,  M>=quant floor -> offload" );
    CHECK( mm_supported(dev, K, N, Mq, GGML_TYPE_Q4_K) == !rk76,
           rk76 ? "Q4_K leaf                            -> CPU (no dequant->fp16 on rk3576)"
                : "Q4_K leaf, K%256==0, M>=quant floor -> offload" );
    CHECK( mm_supported(dev, K, N, Mq, GGML_TYPE_Q6_K) == !rk76,
           rk76 ? "Q6_K leaf                            -> CPU (no dequant->fp16 on rk3576)"
                : "Q6_K leaf, K%256==0, M>=quant floor -> offload" );
    // REJECT — a quantized weight below the higher quant floor (but above the F16 floor):
    // the dequant doesn't amortize, so a short quant prefill stays on the CPU even at an M
    // that an F16 weight offloads at. Pins the rocket_min_m_quant > rocket_min_m gap.
    CHECK( !mm_supported(dev, K, N, Mlo, GGML_TYPE_Q4_K), "Q4_K leaf, M(47)<quant floor    -> CPU" );
    // (A K-quant weight with K not a multiple of its 256-block is rejected by the
    // K%ggml_blck_size guard in supports_op, but ggml itself can't construct such a
    // tensor -- row_size truncates to a transposed-looking layout that aborts in
    // ggml_mul_mat -- and a real GGUF never has one, so there's nothing to assert here.)

    // REJECT — shape-contract violations stay on the CPU.
    CHECK( !mm_supported(dev, 80,  N, M, GGML_TYPE_F16), "K%32!=0 (K=80)   -> CPU" );
    CHECK( !mm_supported(dev, K,  70, M, GGML_TYPE_F16), "N%16!=0 (N=70)   -> CPU" );
    // The two parts round N differently: the RK3588 fp16 route wants N%16, the RK3576 int8
    // weight N-group is 32. N=112 is a multiple of 16 and not of 32, so it is the shape
    // that separates them — offloadable on one part, CPU on the other.
    CHECK( mm_supported(dev, K, 112, M, GGML_TYPE_F16) == !rk76,
           rk76 ? "N%32!=0 (N=112)  -> CPU (rk3576 int8 N-group is 32)"
                : "N=112 (N%16==0) -> offload" );
    CHECK( !mm_supported(dev, 32,  N, M, GGML_TYPE_F16), "K<64 (K=32)      -> CPU" );
    CHECK( !mm_supported(dev, K,  48, M, GGML_TYPE_F16), "N<64 (N=48)      -> CPU" );
    CHECK( !mm_supported(dev, K,   N, 1, GGML_TYPE_F16), "M=1 decode GEMV  -> CPU" );

    // REJECT — not a static leaf weight (computed src0 = attention QK/AV).
    CHECK( !mm_computed_w_supported(dev, K, N, M), "computed (non-leaf) src0 -> CPU" );

    // offload_op agrees with supports_op for MUL_MAT, and rejects a non-MUL_MAT op.
    CHECK(  mm_offloaded(dev, K, N, M), "offload_op: valid GEMM   -> offload" );
    CHECK( !add_offloaded(dev, K, M),   "offload_op: GGML_OP_ADD  -> CPU" );

    // THE PRECISION CONTRACT (ggml.h, [TAG_GGML_PREC]; see rocket_prec_declines). Each case is
    // the canonical accepted F16 GEMM above with ONE declaration added, so a decline here is the
    // declaration's. Values: F32 10, BF16 15, F16 20, Q8 30, Q4 40.
    CHECK( !mm_declared(dev, K, N, M, GGML_TYPE_F16, 0, 10), "acc F32 declared   -> CPU (no route writes an fp32 result)" );
    CHECK( !mm_declared(dev, K, N, M, GGML_TYPE_F16, 0, 15), "acc BF16 declared  -> CPU (an F16 weight takes no pre-scale)" );
    // A quantized weight meets BF16: every route it takes is the dequant->fp16 one under the
    // power-of-two pre-scale, which bounds each fp16 intermediate by K. NVFP4 is the weight
    // llama.cpp declares it for. The RK3576 takes no quantized weight at all.
    CHECK(  mm_declared(dev, K, N, Mq, GGML_TYPE_NVFP4, 0, 15) == !rk76,
           rk76 ? "NVFP4 leaf, acc BF16 declared -> CPU (no dequant->fp16 on rk3576)"
                : "NVFP4 leaf, acc BF16 declared -> offload (pre-scaled dequant->fp16)" );
    CHECK( !mm_declared(dev, K, N, Mq, GGML_TYPE_NVFP4, 0, 10), "NVFP4 leaf, acc F32 declared  -> CPU" );
    // A scale operand, which llama.cpp attaches to every NVFP4 matmul from a3869501 on: no route
    // applies it, so the op stays on the CPU.
    CHECK( !mm_declared(dev, K, N, Mq, GGML_TYPE_NVFP4, 0, 15, 2), "NVFP4 leaf, weight scale operand -> CPU" );
    CHECK( !mm_declared(dev, K, N, Mq, GGML_TYPE_NVFP4, 0, 15, 3), "NVFP4 leaf, activation scale operand -> CPU" );
    CHECK( !mm_declared(dev, K, N, Mq, GGML_TYPE_Q8_0,  0, 0,  2), "Q8_0 leaf, weight scale operand -> CPU" );
    CHECK(  mm_declared(dev, K, N, M, GGML_TYPE_F16, 0, 20), "acc F16 declared   -> offload" );
    CHECK( !mm_declared(dev, K, N, M, GGML_TYPE_F16, 3, 10), "src1 F32 declared  -> CPU (the activation is converted)" );
    CHECK( !mm_declared(dev, K, N, M, GGML_TYPE_F16, 3, 15), "src1 BF16 declared -> CPU" );
    CHECK(  mm_declared(dev, K, N, M, GGML_TYPE_F16, 3, 20) == !rk76,
           rk76 ? "src1 F16 declared  -> CPU (rk3576 quantizes it to int8)"
                : "src1 F16 declared  -> offload (the fp16 route meets it)" );
    CHECK(  mm_declared(dev, K, N, M, GGML_TYPE_F16, 3, 30), "src1 Q8 declared   -> offload" );
    // The Hadamard hint, at the rotation's own shape (n = head_dim = 128, an F32 leaf): the
    // untagged shape offloads, the tagged one stays with the CPU's fast Walsh-Hadamard transform.
    CHECK(  mm_supported(dev, 128, 128, M, GGML_TYPE_F32),        "128x128 F32 leaf            -> offload" );
    CHECK( !mm_declared(dev, 128, 128, M, GGML_TYPE_F32, 1, 1),   "same, SRC0_IS_HADAMARD hint -> CPU" );

    // FLASH_ATTN_EXT placement (the LLM-prefill attention offload, default-on). FA has no
    // weight src, so the scheduler never consults offload_op for it -- it reaches the NPU
    // via supports_op + the expand passes (see ggml_backend_rocket_device_offload_op). So
    // pinning supports_op is exactly what guards FA placement; assert its accept/reject set.
    const int HD = 64, NH = 8, NKVH = 2;   // head_dim%32==0, GQA 8/2 divides cleanly
    // Every compute path in the FA handler goes through rocket_matmul_fp16, which refuses
    // on any profile that is not rk3588 — so the RK3576 declines the op rather than claim
    // work only the single-threaded host reference could do. The remaining FA cases below
    // are rejected on both parts, for the reasons their labels give.
    CHECK(  fa_supported(dev, HD, 256, NH, 1024, NKVH, GGML_TYPE_F16, 0.0f) == !rk76,
            rk76 ? "FA: F16 KV                                -> CPU (no fp16 attention encoder on rk3576)"
                 : "FA: F16 KV, n_tokens>=min_t, n_kv>=min_kv -> offload" );
    // llama.cpp declares an F32 accumulator on EVERY FA op; the gate reads it and does not
    // enforce it (see supports_op), so the declared op places exactly as the undeclared one.
    CHECK(  fa_supported(dev, HD, 256, NH, 1024, NKVH, GGML_TYPE_F16, 0.0f, 10) == !rk76,
            rk76 ? "FA: acc F32 declared                      -> CPU (rk3576)"
                 : "FA: acc F32 declared                      -> offload (read, not enforced)" );
    CHECK( !fa_supported(dev, HD,   1, NH, 1024, NKVH, GGML_TYPE_F16, 0.0f),
            "FA: decode (n_tokens=1 < min_t)           -> CPU" );
    CHECK( !fa_supported(dev, HD, 256, NH,  512, NKVH, GGML_TYPE_F16, 0.0f),
            "FA: short context (n_kv=512 < min_kv)     -> CPU" );
    CHECK( !fa_supported(dev, 48, 256, NH, 1024, NKVH, GGML_TYPE_F16, 0.0f),
            "FA: head_dim%32!=0 (48)                   -> CPU" );
    CHECK( !fa_supported(dev, HD, 256, NH, 1024, NKVH, GGML_TYPE_F32, 0.0f),
            "FA: K/V not F16                           -> CPU" );
    CHECK( !fa_supported(dev, HD, 256, NH, 1024, NKVH, GGML_TYPE_F16, 8.0f),
            "FA: ALiBi (max_bias>0)                    -> CPU" );

    // The extents the handler gathers and scatters by, one wrong at a time. Each is an op the
    // case above accepts with a single field changed, so nothing else can be what declines it.
    auto fa_edit = [&](const std::function<void(ggml_context *, ggml_tensor *)> & e) {
        return fa_supported(dev, HD, 256, NH, 1024, NKVH, GGML_TYPE_F16, 0.0f, 0, e);
    };
    CHECK( fa_edit([](ggml_context *, ggml_tensor *) {}) == !rk76, "FA: the unedited op" );
    CHECK( !fa_edit([](ggml_context *, ggml_tensor * d) { d->src[2]->ne[3] = 2; }),
            "FA: V with a batch dim                    -> CPU" );
    CHECK( !fa_edit([](ggml_context *, ggml_tensor * d) { d->ne[1] = 4; }),
            "FA: dst with fewer heads than Q           -> CPU" );
    CHECK( !fa_edit([](ggml_context *, ggml_tensor * d) { d->ne[2] = 128; }),
            "FA: dst with fewer tokens than Q          -> CPU" );
    CHECK( !fa_edit([](ggml_context *, ggml_tensor * d) { d->ne[3] = 2; }),
            "FA: dst with a batch dim                  -> CPU" );
    CHECK( !fa_edit([](ggml_context * c, ggml_tensor * d) {
                d->src[3] = ggml_new_tensor_3d(c, GGML_TYPE_F16, 1024, 256, 8); }),
            "FA: one mask per head                     -> CPU" );
    CHECK( !fa_edit([](ggml_context * c, ggml_tensor * d) {
                d->src[3] = ggml_new_tensor_4d(c, GGML_TYPE_F16, 1024, 256, 1, 2); }),
            "FA: a batched mask                        -> CPU" );
    CHECK( !fa_edit([](ggml_context * c, ggml_tensor * d) {
                d->src[4] = ggml_new_tensor_1d(c, GGML_TYPE_F32, 8); }),
            "FA: attention sinks (src[4])              -> CPU" );
    CHECK( !fa_edit([](ggml_context * c, ggml_tensor * d) {
                d->src[5] = ggml_new_tensor_2d(c, GGML_TYPE_I32, 1024, 1); }),
            "FA: a K/V row selector (src[5])           -> CPU" );

    // MoE routed-expert placement. Each mode is a forked child (see run_moe_child).
    fails += run_moe_child(moe_auto_child);
    fails += run_moe_child(moe_budget_child);
    fails += run_moe_child(moe_budget_nostream_child);
    fails += run_moe_child(moe_off_child);
    fails += run_moe_child(moe_forced_child);

    // ROCKET_MOE_CHARGE_ALL_SOURCE. Each child returns the number of stacks it admitted,
    // not a failure count, so these two are compared rather than summed.
    printf("  -- ROCKET_MOE_CHARGE_ALL_SOURCE, same 460MB budget over 4 stacks in one buffer --\n");
    const int n_default = run_moe_child(moe_src_default_child);
    const int n_all_src = run_moe_child(moe_src_knob_child);
    // The RK3576 has no MoE route, so it admits no stack under either charge and the
    // contrast does not exist there; what holds on that part is that nothing is claimed.
    const bool src_ok = rk76 ? (n_default == 0 && n_all_src == 0) : (n_all_src < n_default);
    printf("  [%s] MoE source charge: default admitted %d of %d, knob admitted %d%s\n",
           src_ok ? "PASS" : "FAIL", n_default, RK_MOE_SRC_STACKS, n_all_src,
           rk76 ? " (rk3576: no MoE route, nothing claimed)" : "");
    if (!src_ok) fails++;

    printf("%s\n", fails ? "SOME TESTS FAILED" : "ALL PASS");
    return fails ? 1 : 0;
}
