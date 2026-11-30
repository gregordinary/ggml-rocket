// SPDX-License-Identifier: MIT
// Copyright (C) 2026 The ggml-rocket authors
/*
 * test-rocket-internals.cpp — host-only gate for the backend's internal contracts that no
 * device run can see: the FA dump's file handling, the MB-budget parser, the weight cache's
 * identity, the MoE residency ledger across two live backends, the resident-weight budget
 * each residency variable sets at init, the H60 table's one-time
 * build under concurrent first use, the device-route circuit breaker, the registered
 * sources of weights ggml-cpu repacked, the MUL_MAT_ID bucketing of skipped and duplicate
 * expert ids and its host scratch, the weight and activation converters against serial loops
 * (the RK3576 route's included), the FA handler's row converters, the mappings the weight
 * reclaim may drop, and an NVFP4 weight under a BF16 accumulator declaration (the precision
 * rule, the power-of-two pre-scale of the fp16 routes, and the native MoE route's int8 ingest).
 *
 * It includes ggml-rocket.cpp directly, so every `static` helper is in reach without a test
 * seam in the shipped backend, and links ggml, ggml-cpu and rocketnpu in place of the
 * ggml-rocket library. Nothing here opens the NPU, so it runs on any host, CI included.
 */
#include "ggml-rocket.cpp"
#include "test-common.h"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>
#include <sys/stat.h>
#include <sys/wait.h>

static int g_fails = 0;
#define CHECK(cond, what) do {                                              \
        const bool ok_ = (cond);                                            \
        printf("  [%s] %s\n", ok_ ? "PASS" : "FAIL", what);                 \
        if (!ok_) g_fails++;                                                \
    } while (0)

// ---------------------------------------------------------------------------
// FA dump: a planted symlink at the next name is refused, and its target is untouched.
static void test_fadump(void) {
    printf("-- FA dump file handling\n");
    char tmpl[] = "/tmp/rk_fadump_test_XXXXXX";
    const char * dir = mkdtemp(tmpl);
    if (!dir) { CHECK(false, "mkdtemp"); return; }
    const std::string victim = std::string(dir) + "/victim";
    { FILE * f = fopen(victim.c_str(), "w"); fputs("keep", f); fclose(f); }

    const long op = 7;
    char name[128];
    snprintf(name, sizeof name, "%s/fa_op%04ld_pid%d_q.f16", dir, op, (int)getpid());
    CHECK(symlink(victim.c_str(), name) == 0, "plant a symlink at the dump's next name");

    const int dfd = rocket_fadump_open_dir(dir);
    CHECK(dfd >= 0, "open the dump directory");
    const char payload[16] = "model-data-here";
    CHECK(!rocket_fadump_write(dfd, dir, op, "q", payload, sizeof payload),
          "a write to the planted name is refused");
    struct stat st;
    CHECK(stat(victim.c_str(), &st) == 0 && st.st_size == 4, "the symlink's target is untouched");
    CHECK(rocket_fadump_write(dfd, dir, op, "k", payload, sizeof payload), "a fresh name is written");
    snprintf(name, sizeof name, "%s/fa_op%04ld_pid%d_k.f16", dir, op, (int)getpid());
    CHECK(stat(name, &st) == 0 && (st.st_mode & 0777) == 0600 && st.st_size == (off_t)sizeof payload,
          "the dump is a mode-0600 regular file of the full size");
    CHECK(!rocket_fadump_write(dfd, dir, op, "k", payload, sizeof payload),
          "an existing dump is never replaced");
    close(dfd);

    // The directory itself may not be a planted link.
    const std::string dlink = std::string(dir) + "/dirlink";
    CHECK(symlink(dir, dlink.c_str()) == 0, "plant a symlink to a directory");
    const int bad = rocket_fadump_open_dir(dlink.c_str());
    CHECK(bad < 0, "a symlinked dump directory is refused");
    if (bad >= 0) close(bad);

    unlink(dlink.c_str());
    snprintf(name, sizeof name, "%s/fa_op%04ld_pid%d_q.f16", dir, op, (int)getpid()); unlink(name);
    snprintf(name, sizeof name, "%s/fa_op%04ld_pid%d_k.f16", dir, op, (int)getpid()); unlink(name);
    unlink(victim.c_str());
    rmdir(dir);
}

// ---------------------------------------------------------------------------
// The MB parser: whole numbers only, auto is the caller's, the cap holds.
static void test_parser(void) {
    printf("-- MB budget parser\n");
    size_t b = 12345;
    struct { const char * in; bool ok; size_t want; } cases[] = {
        { "0",      true,  0 },
        { "1",      true,  (size_t)1 << 20 },
        { " 128 ",  true,  (size_t)128 << 20 },
        { "",       false, 0 },
        { "   ",    false, 0 },
        { "-1",     false, 0 },
        { "128junk",false, 0 },
        { "1e3",    false, 0 },
        { "auto",   false, 0 },
        { " auto ", false, 0 },
        { "99999999999999999999999", false, 0 },   // past strtoll: ERANGE
    };
    for (const auto & c : cases) {
        b = 12345;
        const bool ok = rocket_parse_mb_budget("TEST_KNOB", c.in, &b);
        char what[96];
        snprintf(what, sizeof what, "\"%s\" -> %s", c.in, c.ok ? "accepted" : "refused, default kept");
        CHECK(ok == c.ok && (ok ? b == c.want : b == 12345), what);
    }
    b = 0;
    CHECK(rocket_parse_mb_budget("TEST_KNOB", "9223372036854775807", &b) && b == ((size_t)(1ULL << 40) << 20),
          "the largest strtoll value is capped, not wrapped");
}

// ---------------------------------------------------------------------------
// Weight identity: the scheduler-copy grammar, duplicate names, changed contents.
static void test_weight_key(void) {
    printf("-- weight cache identity\n");
    ggml_init_params ip = { 16 * ggml_tensor_overhead() + 8 * 4096 * 4, NULL, false };
    ggml_context * ctx = ggml_init(ip);
    auto mk = [&](const char * name, float fill) {
        ggml_tensor * t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 16);
        ggml_set_name(t, name);
        float * d = (float *)t->data;
        for (int i = 0; i < 64 * 16; i++) d[i] = fill + 0.001f * (float)i;
        return t;
    };
    ggml_tensor * a = mk("a#shared#0", 1.0f);
    ggml_tensor * b = mk("b#shared#1", 1.0f);
    CHECK(rocket_weight_key(a) != rocket_weight_key(b),
          "a model's own '#' names are not stripped: a#shared#0 and b#shared#1 stay two weights");
    CHECK(rocket_weight_key(a).rfind("a#shared#0@", 0) == 0, "a model name keeps every '#'");

    ggml_tensor * orig = mk("blk.0.attn_q.weight", 2.0f);
    ggml_tensor * copy = mk("ROCKET#blk.0.attn_q.weight#0", 2.0f);
    CHECK(rocket_weight_key(orig) == rocket_weight_key(copy),
          "a scheduler copy of identical bytes maps to its original's key");
    ggml_tensor * trunc = mk("ROCKET#blk.0.attn_q.weight", 2.0f);   // suffix lost to GGML_MAX_NAME
    CHECK(rocket_weight_key(trunc) == rocket_weight_key(orig), "a copy name truncated before its index");

    ggml_tensor * same = mk("blk.0.attn_q.weight", 3.0f);
    CHECK(rocket_weight_key(same) != rocket_weight_key(orig),
          "same name, same shape, different bytes -> two keys (a reload, a second model)");
    const std::string before = rocket_weight_key(orig);
    CHECK(rocket_weight_key(orig) == before, "an unchanged weight keeps its key across calls");
    ((float *)orig->data)[0] += 1.0f;
    CHECK(rocket_weight_key(orig) != before, "a leaf whose contents change gets a new key");

    ggml_tensor * leaf = mk("leaf_12", 1.0f);
    CHECK(rocket_weight_key(leaf).empty(), "a ggml auto-name stays uncacheable");
    ggml_free(ctx);

    ggml_init_params np = { 4 * ggml_tensor_overhead(), NULL, true };
    ggml_context * nctx = ggml_init(np);
    ggml_tensor * nd = ggml_new_tensor_2d(nctx, GGML_TYPE_F32, 64, 16);
    ggml_set_name(nd, "blk.3.ffn_up.weight");
    CHECK(rocket_weight_key(nd) == "blk.3.ffn_up.weight", "a tensor with no data keys on its name");
    ggml_free(nctx);
}

// ---------------------------------------------------------------------------
// The MoE ledger across two live backends. Runs in a child: the ledger's budget is frozen
// for the life of the process at its first admission.
static int test_moe_ledger_child(void) {
    printf("-- MoE residency ledger, two live backends\n");
    // One big stack's copy (codes+scales ~34.6 MB, source ~35.7 MB) fits 80 MB; two do not.
    setenv("ROCKET_MOE_CACHE_MB", "80", 1);
    const int64_t BK = 2048, BN = 2048, BE = 8, G = 128;
    const size_t  bsrc = (size_t)BN * BK * 34 / 32;              // one Q8_0 expert's bytes
    const size_t  bcodes = (size_t)BE * ((size_t)BN * BK + (size_t)BN * (BK / G) * sizeof(float));
    // A small stack, ~8.8 MB a copy, for the different-key case.
    const int64_t SK = 1024, SN = 1024, SE = 4;
    const size_t  ssrc = (size_t)SN * SK * 34 / 32;
    const size_t  scodes = (size_t)SE * ((size_t)SN * SK + (size_t)SN * (SK / G) * sizeof(float));

    rk_moe_preflight_open(5);                    // backend A
    rk_moe_preflight_open(5);                    // backend B
    std::unordered_map<std::string, int> claims_a, claims_b;

    CHECK(rk_moe_preflight_admit("big", BK, BN, BE, (int)G, bsrc, nullptr, 0),
          "the pre-flight admits one copy of the big stack");
    const size_t ram0 = g_moe_pf.ram_used, src0 = g_moe_pf.src_used;
    CHECK(ram0 == bcodes && src0 == (size_t)BE * bsrc, "the first copy is charged codes and source");

    claims_a["big"] = rk_moe_preflight_claim("big");
    CHECK(claims_a["big"] == RK_MOE_CLAIMED && g_moe_pf.ram_used == ram0,
          "backend A takes the pre-flight's copy without a second charge");
    claims_b["big"] = rk_moe_preflight_claim("big");
    CHECK(claims_b["big"] == RK_MOE_REFUSED && g_moe_pf.ram_used == ram0,
          "backend B's second copy does not fit and is refused, not admitted past the budget");

    // A stack no copy of which fits is declined for every backend, and a stack the pre-flight was
    // never asked about is not: the first streams whole, the second is ROCKET_MOE=1's, which its
    // backend's own budget judges.
    CHECK(!rk_moe_preflight_admit("huge", BK, BN, BE * 8, (int)G, bsrc, nullptr, 0),
          "a stack past the budget is not admitted");
    CHECK(rk_moe_preflight_claim("huge") == RK_MOE_DECLINED && g_moe_pf.ram_used == ram0,
          "its experts are declined at the claim, and nothing is charged");
    CHECK(rk_moe_preflight_claim("unasked") == RK_MOE_UNDECIDED,
          "a stack the pre-flight never saw stays undecided");

    // Different keys: B places the small stack while A is live.
    CHECK(rk_moe_preflight_admit("small", SK, SN, SE, (int)G, ssrc, nullptr, 0),
          "the pre-flight admits the small stack");
    claims_b["small"] = rk_moe_preflight_claim("small");
    CHECK(claims_b["small"] == RK_MOE_CLAIMED, "backend B claims the small stack");
    const size_t ram1 = g_moe_pf.ram_used, src1 = g_moe_pf.src_used;
    CHECK(ram1 == bcodes + scodes && src1 == (size_t)BE * bsrc + (size_t)SE * ssrc,
          "both stacks are charged once");

    // A is freed while B lives: A's copy of the big stack goes back to the ledger.
    rk_moe_preflight_close(claims_a);
    CHECK(g_moe_pf.ram_used == scodes && g_moe_pf.src_used == (size_t)SE * ssrc,
          "freeing backend A returns its copy while backend B is still live");
    CHECK(g_moe_pf.live == 1, "one backend remains live");

    // A third backend on the same model now finds the big stack's copy free and re-charges it.
    rk_moe_preflight_open(5);
    std::unordered_map<std::string, int> claims_c;
    claims_c["big"] = rk_moe_preflight_claim("big");
    CHECK(claims_c["big"] == RK_MOE_CLAIMED && g_moe_pf.ram_used == scodes + bcodes
              && g_moe_pf.src_used == (size_t)SE * ssrc + (size_t)BE * bsrc,
          "a later backend's copy is charged again, codes and source");
    bool admitted = false;
    CHECK(rk_moe_preflight_decided("big", &admitted) && admitted,
          "the placement decision itself is unchanged by claims and releases");

    rk_moe_preflight_close(claims_b);
    rk_moe_preflight_close(claims_c);
    CHECK(g_moe_pf.ram_used == 0 && g_moe_pf.src_used == 0 && g_moe_pf.iova_used == 0
              && g_moe_pf.live == 0,
          "every claimed copy is returned when the last backend is freed");

    // Dense resident int8 weights share the experts' IOVA windows: they get what the reserved
    // stacks leave, and what they hold counts against the next stack. Both small stacks fit the
    // RAM budget here, so the window is the only thing that can decline one.
    CHECK(rk_moe_preflight_dense_admits(g_moe_pf.iova * 2), "no reservation, nothing to protect from a dense weight");
    CHECK(rk_moe_preflight_admit("s1", SK, SN, SE, (int)G, ssrc, nullptr, 0), "a small stack is reserved");
    const size_t need = (size_t)SE * SN * SK;
    const size_t left = g_moe_pf.iova - g_moe_pf.iova_used;
    CHECK(rk_moe_preflight_dense_admits(left) && !rk_moe_preflight_dense_admits(left + 1),
          "a dense weight is admitted into the window the reserved stacks leave, and no further");
    rk_moe_preflight_dense_charge(left - need + 1);
    CHECK(!rk_moe_preflight_admit("s2", SK, SN, SE, (int)G, ssrc, nullptr, 0)
              && g_moe_pf.ram_used + g_moe_pf.src_used + need + (size_t)SE * ssrc < g_moe_pf.ram,
          "a stack the dense weights leave one byte too little window for is declined");
    rk_moe_preflight_dense_release(1);
    CHECK(rk_moe_preflight_admit("s3", SK, SN, SE, (int)G, ssrc, nullptr, 0), "with that byte back, the same stack fits");
    rk_moe_preflight_dense_release(left - need);
    CHECK(g_moe_pf.dense_i8 == 0, "released dense bytes return to the window");
    return g_fails;
}

static void test_moe_ledger(void) {
    fflush(stdout);
    const pid_t pid = fork();
    if (pid == 0) { const int f = test_moe_ledger_child(); fflush(stdout); _exit(f ? 1 : 0); }
    int status = 0;
    waitpid(pid, &status, 0);
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        printf("  [FAIL] the MoE ledger child failed\n");
        g_fails++;
    }
}

// ---------------------------------------------------------------------------
// The resident-weight budget at init: the variable that turned residency on sizes it, and only
// an accepted ROCKET_CACHE_MB overrides it. One child per case, because the on/off readers
// cache the environment for the life of the process.
static const size_t BUDGET_AUTO = SIZE_MAX;   // want_mb marker: the auto branch ran
struct budget_case { const char * cache_mb, * f16, * quant; size_t want_mb; const char * what; };

static int test_init_budget_child(const budget_case & c) {
    const char * names[] = { "ROCKET_CACHE_MB", "ROCKET_F16_RESIDENT", "ROCKET_QUANT_RESIDENT",
                             "ROCKET_QUANT_RESIDENT_RESERVE_MB" };
    for (const char * n : names) unsetenv(n);
    if (c.cache_mb) setenv("ROCKET_CACHE_MB", c.cache_mb, 1);
    if (c.f16)      setenv("ROCKET_F16_RESIDENT", c.f16, 1);
    if (c.quant)    setenv("ROCKET_QUANT_RESIDENT", c.quant, 1);
    ggml_backend_t be = ggml_backend_rocket_init();
    const auto * ctx = (const ggml_backend_rocket_context *)be->context;
    if (c.want_mb == BUDGET_AUTO)
        CHECK(ctx->resident_floor_bytes == rocket_auto_budget_reserve(), c.what);
    else
        CHECK(ctx->cache_budget == c.want_mb << 20, c.what);
    ggml_backend_free(be);
    return g_fails;
}

static void test_init_budget(void) {
    printf("-- resident-weight budget at init\n");
    const budget_case cases[] = {
        { nullptr, nullptr, nullptr, 2048, "with nothing set the budget is the 2 GB default" },
        { nullptr, "1",     nullptr, 2048, "ROCKET_F16_RESIDENT=1 keeps the default budget" },
        { nullptr, "",      "3000",  3000, "an empty ROCKET_F16_RESIDENT leaves ROCKET_QUANT_RESIDENT's budget" },
        { nullptr, "0",     "3000",  3000, "ROCKET_F16_RESIDENT=0 leaves ROCKET_QUANT_RESIDENT's budget" },
        { nullptr, "",      "auto",  BUDGET_AUTO,
          "an empty ROCKET_F16_RESIDENT leaves ROCKET_QUANT_RESIDENT=auto's budget and floor" },
        { nullptr, "3000",  "5000",  3000, "ROCKET_F16_RESIDENT's budget wins when both are on" },
        { "",      "3000",  nullptr, 3000, "an empty ROCKET_CACHE_MB does not override the residency budget" },
        { "abc",   "3000",  nullptr, 3000, "a refused ROCKET_CACHE_MB does not override the residency budget" },
        { "4096",  "3000",  nullptr, 4096, "an accepted ROCKET_CACHE_MB overrides the residency budget" },
    };
    for (const auto & c : cases) {
        fflush(stdout);
        const pid_t pid = fork();
        if (pid == 0) { const int f = test_init_budget_child(c); fflush(stdout); _exit(f ? 1 : 0); }
        int status = 0;
        waitpid(pid, &status, 0);
        if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) g_fails++;
    }
}

// ---------------------------------------------------------------------------
// H60: concurrent first callers all see the finished table.
static void test_h60(void) {
    printf("-- H60 one-time build under concurrent first use\n");
    std::vector<std::thread> th;
    for (int i = 0; i < 8; i++) th.emplace_back([] { rk_build_H60(); });
    for (auto & t : th) t.join();
    bool hadamard = true;
    for (int i = 0; i < 60 && hadamard; i++)
        for (int j = 0; j < 60; j++) {
            double d = 0.0;
            for (int k = 0; k < 60; k++) d += (double)g_H60[i][k] * (double)g_H60[j][k];
            if (fabs(d - (i == j ? 60.0 : 0.0)) > 1e-9) { hadamard = false; break; }
        }
    CHECK(hadamard, "H60 * H60^T == 60 I after eight concurrent first calls");
}

// ---------------------------------------------------------------------------
// The host converts' row fan-out: every converter that splits its rows over the big-core
// pool returns exactly what a serial row loop returns, at row counts on both sides of the
// fan-out threshold and at counts the chunking does not divide. The references below are the
// loops as they stood before the fan-out, one row at a time over the same per-row kernels, so
// what is under test is the partition, not the kernels (test-hadamard-neon gates those).
static uint32_t g_lcg = 12345u;
static float rk_test_rand(void) {   // uniform in [-1, 1)
    g_lcg = g_lcg * 1664525u + 1013904223u;
    return (float)((g_lcg >> 8) & 0xFFFFFF) / (float)0x800000 - 1.0f;
}
// Rows of noise with an outlier channel, one all-zero row (the scale-1 branch) and, for the
// group-wise form, one all-zero group at the end of every row.
static std::vector<float> rk_test_rows(int64_t M, int64_t K, int zero_group) {
    std::vector<float> a((size_t)(M * K));
    for (auto & v : a) v = rk_test_rand();
    for (int64_t m = 0; m < M; m++) a[(size_t)(m * K + (m * 7) % K)] *= 40.0f;
    if (M > 2) for (int64_t k = 0; k < K; k++) a[(size_t)(2 * K + k)] = 0.0f;
    if (zero_group > 0)
        for (int64_t m = 0; m < M; m++)
            for (int64_t k = K - zero_group; k < K; k++) a[(size_t)(m * K + k)] = 0.0f;
    return a;
}
template <int QMAX>
static void rk_test_ref_act(const float * src, int8_t * dst, int64_t M, int64_t K, float * sc,
                            bool had) {
    std::vector<float> t((size_t)K);
    for (int64_t m = 0; m < M; m++) {
        if (!had) { sc[m] = rk_quant_row<QMAX>(src + m * K, dst + m * K, K); continue; }
        for (int64_t k = 0; k < K; k++) t[(size_t)k] = src[m * K + k];
        rk_hadamard_rotate(t.data(), (int)K);
        sc[m] = rk_quant_row<QMAX>(t.data(), dst + m * K, K);
    }
}
template <int QMAX>
static bool rk_test_act_case(int64_t M, int64_t K, bool had) {
    const std::vector<float> a = rk_test_rows(M, K, 0);
    std::vector<int8_t> q0((size_t)(M * K)), q1((size_t)(M * K), 99);
    std::vector<float>  s0((size_t)M), s1((size_t)M, -1.0f), tmp;
    rk_test_ref_act<QMAX>(a.data(), q0.data(), M, K, s0.data(), had);
    if (had) { if (rk_quant_act_had<QMAX>(a.data(), q1.data(), M, K, s1.data(), tmp) != 0) return false; }
    else     { rk_quant_act<QMAX>(a.data(), q1.data(), M, K, s1.data()); }
    return q0 == q1 && memcmp(s0.data(), s1.data(), s0.size() * sizeof(float)) == 0;
}
static void test_convert_fanout(void) {
    printf("-- host converts: the row fan-out against a serial row loop\n");
    if (!rk_ispow2(3840)) rk_build_H60();
    const int nc = rk_rows_chunks(517);
    printf("  (pool width %d; a call fans out from %lld rows)\n", nc, (long long)RK_ROWS_FANOUT_MIN);
    CHECK(nc > 1 || std::thread::hardware_concurrency() <= 1, "the fan-out engages on this host");
    CHECK(rk_rows_chunks(RK_ROWS_FANOUT_MIN - 1) == 1, "a call below the threshold runs inline");

    const int64_t Ms[] = { 1, 4, 63, 64, 65, 129, 517 };
    const int64_t Ks[] = { 64, 3840, 4096 };
    bool act8 = true, act8h = true, act4 = true, act4h = true;
    for (int64_t M : Ms)
        for (int64_t K : Ks) {
            act8  &= rk_test_act_case<127>(M, K, false);
            act8h &= rk_test_act_case<127>(M, K, true);
            act4  &= rk_test_act_case<7>(M, K, false);
            act4h &= rk_test_act_case<7>(M, K, true);
        }
    CHECK(act8,  "int8 activation quant: codes and scales bit-identical, M 1-517, K 64/3840/4096");
    CHECK(act8h, "int8 rotated activation quant: bit-identical (FWHT and Paley K)");
    CHECK(act4,  "int4 activation quant: bit-identical");
    CHECK(act4h, "int4 rotated activation quant: bit-identical");

    // The fp16 route's activation pack and output unpack (whole tile and a column slice of a
    // wider fused output), each against a serial loop over the same per-row kernel.
    bool pk = true, up = true;
    for (int64_t M : Ms)
        for (int64_t K : Ks) {
            const std::vector<float> a = rk_test_rows(M, K, 0);
            std::vector<ggml_fp16_t> p0((size_t)(M * K)), p1((size_t)(M * K), 0x7c00);
            std::vector<float> s0((size_t)M), s1((size_t)M, -1.0f);
            for (int64_t m = 0; m < M; m++) s0[(size_t)m] = rk_pack_act_row(a.data() + m * K, p0.data() + m * K, K);
            rocket_pack_activations(a.data(), p1.data(), M, K, s1.data());
            pk &= memcmp(p0.data(), p1.data(), p0.size() * sizeof(ggml_fp16_t)) == 0
               && memcmp(s0.data(), s1.data(), s0.size() * sizeof(float)) == 0;

            // Unpack the packed tile as an [M,K] output with the pack's scales.
            std::vector<float> u0((size_t)(M * K)), u1((size_t)(M * K), 7.0f);
            for (int64_t m = 0; m < M; m++) rk_unpack_row(p0.data() + m * K, u0.data() + m * K, K, s0[(size_t)m]);
            rocket_unpack_output(p0.data(), u1.data(), M, K, s0.data());
            up &= memcmp(u0.data(), u1.data(), u0.size() * sizeof(float)) == 0;
        }
    CHECK(pk,  "fp16 activation pack: values and scales bit-identical, M 1-517, K 64/3840/4096");
    CHECK(up,  "fp16 output unpack: bit-identical");

    // The int32 dequant: each output row from its own accumulator row and scale.
    bool dq = true;
    for (int64_t M : Ms) {
        const int64_t N = 96;
        std::vector<int32_t> c((size_t)(M * N));
        for (auto & v : c) v = (int32_t)(rk_test_rand() * 2.0e9f);
        std::vector<float> as((size_t)M), bs((size_t)N), d0((size_t)(M * N)), d1((size_t)(M * N), 7.0f);
        for (auto & v : as) v = rk_test_rand() * 1e-3f;
        for (auto & v : bs) v = rk_test_rand() * 1e-2f;
        for (int64_t m = 0; m < M; m++)
            for (int64_t n = 0; n < N; n++)
                d0[(size_t)(m * N + n)] = (float)c[(size_t)(m * N + n)] * as[(size_t)m] * bs[(size_t)n];
        rocket_dequant_int8(c.data(), d1.data(), M, N, as.data(), bs.data());
        dq &= memcmp(d0.data(), d1.data(), d0.size() * sizeof(float)) == 0;
    }
    CHECK(dq, "int32 dequant: bit-identical to the scalar loop, M 1-517");

    // The group-wise int4 quant, rotated and not, with an all-zero group closing every row.
    bool g4 = true;
    for (int64_t M : Ms)
        for (int64_t K : { (int64_t)3840, (int64_t)4096 })
            for (int group : { 32, 128 })
                for (bool had : { false, true }) {
                    const int nG = (int)(K / group);
                    const std::vector<float> a = rk_test_rows(M, K, group);
                    std::vector<int8_t> q0((size_t)(M * K)), q1((size_t)(M * K), 99);
                    std::vector<float>  s0((size_t)M * nG), s1((size_t)M * nG, -1.0f), t((size_t)K), rs;
                    for (int64_t r = 0; r < M; r++)
                        rk_quant_int4_grouped_row(a.data(), GGML_TYPE_F32, q0.data(), r, K,
                                                  group, nG, had, s0.data(), t.data());
                    g4 &= rocket_quant_int4_grouped(a.data(), GGML_TYPE_F32, q1.data(), M, K,
                                                    group, had, s1.data(), rs) == 0
                       && q0 == q1
                       && memcmp(s0.data(), s1.data(), s0.size() * sizeof(float)) == 0;
                }
    CHECK(g4, "group-wise int4 quant: bit-identical, groups 32/128, zero groups, both rotations");
}

// The rotation's Paley path (K = 60 * 2^k) against its previous form, bit for bit: one H_60
// output at a time, and the FWHT across blocks gathered per lane. Without NEON both are the
// scalar form, so the check is meaningful on aarch64 (the RK1 runs it).
static void rk_test_rotate_prev(float * row, int K) {
    const float inv = 1.0f / sqrtf((float)K);
    const int B2 = K / 60;
    std::vector<float> col((size_t)B2);
    for (int b = 0; b < B2; b++) {
        float * blk = row + b * 60, out[60];
        for (int o = 0; o < 60; o++) {
            const float * h = g_H60[o];
#ifdef ROCKET_NEON_F32
            float32x4_t acc = vdupq_n_f32(0.0f);
            for (int k = 0; k < 60; k += 4) acc = vfmaq_f32(acc, vld1q_f32(h + k), vld1q_f32(blk + k));
            out[o] = vaddvq_f32(acc);
#else
            float sum = 0; for (int k = 0; k < 60; k++) sum += h[k] * blk[k]; out[o] = sum;
#endif
        }
        for (int o = 0; o < 60; o++) blk[o] = out[o];
    }
    for (int lane = 0; lane < 60; lane++) {
        for (int b = 0; b < B2; b++) col[(size_t)b] = row[b * 60 + lane];
        rk_fwht(col.data(), B2);
        for (int b = 0; b < B2; b++) row[b * 60 + lane] = col[(size_t)b];
    }
    int k = 0;
#ifdef ROCKET_NEON_F32
    const float32x4_t vinv = vdupq_n_f32(inv);
    for (; k + 4 <= K; k += 4) vst1q_f32(row + k, vmulq_f32(vld1q_f32(row + k), vinv));
#endif
    for (; k < K; k++) row[k] *= inv;
}
static void test_rotate_prev(void) {
#ifdef ROCKET_NEON_F32
    printf("-- Hadamard rotation: the NEON Paley path against its previous form\n");
#else
    printf("-- Hadamard rotation: the Paley path against its previous form (scalar build)\n");
#endif
    rk_build_H60();
    bool same = true;
    for (int K : { 960, 3840, 7680, 15360 })
        for (int r = 0; r < 8; r++) {
            std::vector<float> a = rk_test_rows(1, K, 0), b = a;
            if (r == 1) for (auto & v : a) v *= 1e30f;       // the scale's exponent range
            b = a;
            same &= rk_hadamard_rotate(a.data(), K) == 0;
            rk_test_rotate_prev(b.data(), K);
            same &= memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
        }
    CHECK(same, "Paley rotation bit-identical to the previous form, K 960/3840/7680/15360");
}

// The FWHT's in-register first stages against the scalar butterflies.
static void test_fwht(void) {
    printf("-- FWHT: the in-register first stages against scalar butterflies\n");
    bool same = true;
    for (int n = 1; n <= 8192; n *= 2) {
        std::vector<float> a = rk_test_rows(1, n < 64 ? 64 : n, 0), b;
        a.resize((size_t)n);
        b = a;
        rk_fwht(a.data(), n);
        for (int len = 1; len < n; len <<= 1)
            for (int i = 0; i < n; i += len << 1)
                for (int j = i; j < i + len; j++) {
                    const float x = b[(size_t)j], y = b[(size_t)(j + len)];
                    b[(size_t)j] = x + y; b[(size_t)(j + len)] = x - y;
                }
        same &= memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
    }
    CHECK(same, "bit-identical at every length 1-8192");
}

// The row converters against ggml's per-element functions: every fp16 and bf16 pattern, and the
// f32 values on both sides of each fp16 rounding and range boundary. A NaN must stay a NaN.
static void test_row_converters(void) {
    printf("-- fp16 / bf16 row converters against ggml's scalar ones\n");
    auto f16_nan = [](ggml_fp16_t h) { return (h & 0x7c00) == 0x7c00 && (h & 0x3ff); };
    std::vector<ggml_fp16_t> h(65536 + 3), hb(65536 + 3), hb_ref;
    std::vector<ggml_bf16_t> bf(65536 + 3);
    for (size_t i = 0; i < h.size(); i++) { h[i] = (ggml_fp16_t)i; bf[i].bits = (uint16_t)i; }
    std::vector<float> f(h.size());
    rk_f16_to_f32_row(h.data(), f.data(), (int64_t)h.size());
    rk_bf16_to_f16_row(bf.data(), hb.data(), (int64_t)bf.size());
    bool a = true, b = true;
    for (size_t i = 0; i < h.size(); i++) {
        const float w = ggml_fp16_to_fp32(h[i]);
        a &= (w != w) ? f[i] != f[i] : memcmp(&w, &f[i], 4) == 0;
        const ggml_fp16_t wb = ggml_fp32_to_fp16(ggml_bf16_to_fp32(bf[i]));
        b &= f16_nan(wb) ? f16_nan(hb[i]) : wb == hb[i];
    }
    CHECK(a, "fp16 -> f32: all 65536 patterns");
    CHECK(b, "bf16 -> fp16: all 65536 patterns");
    // f32 -> fp16: the midpoint between every pair of neighbouring fp16 values and one ulp
    // either side of it, both signs, plus noise over the whole exponent range.
    std::vector<float> x;
    for (uint32_t i = 0; i < 0x7c00; i++) {
        const float lo = ggml_fp16_to_fp32((ggml_fp16_t)i);
        const float hi = i + 1 < 0x7c00 ? ggml_fp16_to_fp32((ggml_fp16_t)(i + 1)) : 65536.0f;
        const float mid = lo + (hi - lo) * 0.5f;
        for (float v : { lo, mid, nextafterf(mid, 0.0f), nextafterf(mid, INFINITY) }) {
            x.push_back(v); x.push_back(-v);
        }
    }
    for (float v : { 65504.0f, 65519.0f, 65519.996f, 65520.0f, 65536.0f, 1e38f, INFINITY, 1e-45f, 1e-38f, 5.9e-8f, 2.9e-8f })
        { x.push_back(v); x.push_back(-v); }
    for (int i = 0; i < 2000000; i++) x.push_back(ldexpf(rk_test_rand(), (i % 60) - 30));
    std::vector<ggml_fp16_t> y(x.size());
    rk_f32_to_f16_row(x.data(), y.data(), (int64_t)x.size());
    bool c = true;
    for (size_t i = 0; i < x.size(); i++) c &= y[i] == ggml_fp32_to_fp16(x[i]);
    CHECK(c, "f32 -> fp16: every fp16 rounding boundary, the range limits, and 2M values");
}

// The weight quantizers, from each of the three float types a weight can hold, against a serial
// loop that decodes with ggml's scalar functions. Every source ends at a page that cannot be
// read, so a decoder that takes a 2-byte element for a 4-byte one stops the test instead of
// reading the next tensor.
struct rk_test_guarded {
    size_t pg = 0, len = 0, span = 0;
    char * base = nullptr, * p = nullptr;
    explicit rk_test_guarded(size_t n) : len(n) {
        pg = (size_t)sysconf(_SC_PAGESIZE);
        span = (n + pg - 1) / pg * pg;
        base = (char *)mmap(nullptr, span + pg, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (base == (char *)MAP_FAILED || mprotect(base + span, pg, PROT_NONE) != 0) abort();
        p = base + span - n;
    }
    ~rk_test_guarded() { munmap(base, span + pg); }
    rk_test_guarded(const rk_test_guarded &) = delete;
    rk_test_guarded & operator=(const rk_test_guarded &) = delete;
};
template <int QMAX>
static void rk_test_ref_wt(const float * row, int8_t * dst, int64_t K, float * sc, bool had, bool blocks) {
    std::vector<float> t(row, row + K);
    if (had) { if (blocks) rk_hadamard_rotate_blocks(t.data(), (int)K); else rk_hadamard_rotate(t.data(), (int)K); }
    float amax = 0.0f;
    for (int64_t k = 0; k < K; k++) { const float v = fabsf(t[(size_t)k]); if (v > amax) amax = v; }
    const float s = amax > 0.0f ? amax / (float)QMAX : 1.0f, inv = 1.0f / s;
    for (int64_t k = 0; k < K; k++) dst[k] = rk_q_scalar<QMAX>(t[(size_t)k], inv);
    *sc = s;
}
template <int QMAX>
static bool rk_test_wt_case(int64_t N, int64_t K, ggml_type ty, bool had, bool blocks) {
    const std::vector<float> a = rk_test_rows(N, K, 0);
    const size_t es = ggml_type_size(ty);
    rk_test_guarded src((size_t)(N * K) * es);
    std::vector<float> dec((size_t)(N * K));              // what the source's values decode to
    for (size_t i = 0; i < dec.size(); i++) {
        if (ty == GGML_TYPE_F16)       { const ggml_fp16_t v = ggml_fp32_to_fp16(a[i]); memcpy(src.p + i * es, &v, es); dec[i] = ggml_fp16_to_fp32(v); }
        else if (ty == GGML_TYPE_BF16) { const ggml_bf16_t v = ggml_fp32_to_bf16(a[i]); memcpy(src.p + i * es, &v, es); dec[i] = ggml_bf16_to_fp32(v); }
        else                           { memcpy(src.p + i * es, &a[i], es); dec[i] = a[i]; }
    }
    std::vector<int8_t> q0((size_t)(N * K)), q1((size_t)(N * K), 99);
    std::vector<float>  s0((size_t)N), s1((size_t)N, -1.0f);
    for (int64_t n = 0; n < N; n++)
        rk_test_ref_wt<QMAX>(dec.data() + n * K, q0.data() + n * K, K, &s0[(size_t)n], had, blocks);
    if (had) { if (rk_quant_wt_had<QMAX>(src.p, ty, q1.data(), N, K, s1.data(), blocks) != 0) return false; }
    else     { rk_quant_wt<QMAX>(src.p, ty, q1.data(), N, K, s1.data()); }
    return q0 == q1 && memcmp(s0.data(), s1.data(), s0.size() * sizeof(float)) == 0;
}
static void test_quant_weights(void) {
    printf("-- weight quantizers: F32, F16 and BF16 sources against a serial scalar loop\n");
    rk_build_H60();
    for (ggml_type ty : { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16 }) {
        bool w8 = true, w8h = true, w4 = true, w4h = true, blk = true, g4 = true;
        for (int64_t N : { (int64_t)1, (int64_t)63, (int64_t)64, (int64_t)130 }) {
            for (int64_t K : { (int64_t)64, (int64_t)3840, (int64_t)4096 }) {
                w8  &= rk_test_wt_case<127>(N, K, ty, false, false);
                w8h &= rk_test_wt_case<127>(N, K, ty, K == 64 || true, false);
                w4  &= rk_test_wt_case<7>(N, K, ty, false, false);
                w4h &= rk_test_wt_case<7>(N, K, ty, true, false);
            }
            blk &= rk_test_wt_case<127>(N, 1536, ty, true, true);   // the RK3576 block rotation
            // Group-wise int4 from this type equals group-wise int4 from its decoded values.
            const int64_t K = 3840; const int group = 128, nG = (int)(K / group);
            const std::vector<float> a = rk_test_rows(N, K, 0);
            const size_t es = ggml_type_size(ty);
            rk_test_guarded src((size_t)(N * K) * es);
            std::vector<float> dec((size_t)(N * K));
            for (size_t i = 0; i < dec.size(); i++) {
                if (ty == GGML_TYPE_F16)       { const ggml_fp16_t v = ggml_fp32_to_fp16(a[i]); memcpy(src.p + i * es, &v, es); dec[i] = ggml_fp16_to_fp32(v); }
                else if (ty == GGML_TYPE_BF16) { const ggml_bf16_t v = ggml_fp32_to_bf16(a[i]); memcpy(src.p + i * es, &v, es); dec[i] = ggml_bf16_to_fp32(v); }
                else                           { memcpy(src.p + i * es, &a[i], es); dec[i] = a[i]; }
            }
            std::vector<int8_t> q0((size_t)(N * K)), q1((size_t)(N * K), 99);
            std::vector<float>  s0((size_t)N * nG), s1((size_t)N * nG, -1.0f), t((size_t)K), rs;
            for (int64_t r = 0; r < N; r++)
                rk_quant_int4_grouped_row(dec.data(), GGML_TYPE_F32, q0.data(), r, K, group, nG, true, s0.data(), t.data());
            g4 &= rocket_quant_int4_grouped(src.p, ty, q1.data(), N, K, group, true, s1.data(), rs) == 0
               && q0 == q1 && memcmp(s0.data(), s1.data(), s0.size() * sizeof(float)) == 0;
        }
        char what[128];
        snprintf(what, sizeof what, "%s: int8 %s%s, int4 %s%s, block-rotated %s, group-wise int4 %s", ggml_type_name(ty),
                 w8 ? "ok" : "WRONG", w8h ? ", rotated ok" : ", rotated WRONG", w4 ? "ok" : "WRONG",
                 w4h ? ", rotated ok" : ", rotated WRONG", blk ? "ok" : "WRONG", g4 ? "ok" : "WRONG");
        CHECK(w8 && w8h && w4 && w4h && blk && g4, what);
    }
}

// The RK3576 route's host passes against the serial loops they were, verbatim.
static void rk_test_ref_rk76_quant(const float * src, int8_t * dst, int64_t M, int64_t K,
                                   float * a_scale, float * rot, int64_t stride, bool per_row) {
    float amax = 0.0f;
    for (int64_t m = 0; m < M; m++) {
        float * r = rot + m * K;
        for (int64_t k = 0; k < K; k++) r[k] = src[m * stride + k];
        rk76_rotate(r, (int)K);
        const float rmax = rk_amax_row(r, K);
        if (rmax > amax) amax = rmax;
        if (per_row) {
            const float s = (rmax > 0.0f) ? rmax / 127.0f : 1.0f, inv = 1.0f / s;
            rk_q8_row(r, dst + m * K, K, inv);
            a_scale[m] = s;
        }
    }
    if (per_row) return;
    const float s = (amax > 0.0f) ? amax / 127.0f : 1.0f, inv = 1.0f / s;
    rk_q8_row(rot, dst, M * K, inv);
    for (int64_t m = 0; m < M; m++) a_scale[m] = s;
}
static uint64_t rk_test_ref_rk76_dequant(const int8_t * src, float * dst, int64_t M, int64_t N,
                                         const float * a_scale, const float * b_scale,
                                         const float * scale_n, bool acc, bool per_row_scale, float * f) {
    uint64_t sat = 0;
    if (!per_row_scale) {
        for (int64_t n = 0; n < N; n++) f[n] = a_scale[0] * b_scale[n] / scale_n[n];
        for (int64_t m = 0; m < M; m++) {
            const int8_t * srow = src + m * N;
            float * drow = dst + m * N;
            for (int64_t n = 0; n < N; n++) {
                const int v = srow[n];
                if (v >= 127 || v <= -127) sat++;
                if (acc) drow[n] += (float)v * f[n]; else drow[n] = (float)v * f[n];
            }
        }
        return sat;
    }
    for (int64_t n = 0; n < N; n++) f[n] = b_scale[n] / scale_n[n];
    for (int64_t m = 0; m < M; m++) {
        const int8_t * srow = src + m * N;
        float * drow = dst + m * N;
        const float a = a_scale[m];
        for (int64_t n = 0; n < N; n++) {
            const int v = srow[n];
            if (v >= 127 || v <= -127) sat++;
            if (acc) drow[n] += (float)v * a * f[n]; else drow[n] = (float)v * a * f[n];
        }
    }
    return sat;
}
static void test_rk76_host(void) {
    printf("-- RK3576 route: the fanned host passes against their serial forms\n");
    rk_build_H60();
    bool q_ok = true, d_ok = true;
    for (int64_t M : { (int64_t)1, (int64_t)63, (int64_t)64, (int64_t)129, (int64_t)517 }) {
        for (int64_t K : { (int64_t)1536, (int64_t)2048 })
            for (bool per_row : { false, true }) {
                const int64_t stride = K + 512, K0 = 256;          // a chunk out of a wider row
                const std::vector<float> a = rk_test_rows(M, stride, 0);
                std::vector<int8_t> q0((size_t)(M * K)), q1((size_t)(M * K), 99);
                std::vector<float> s0((size_t)M), s1((size_t)M, -1.0f), r0((size_t)(M * K)), r1((size_t)(M * K));
                rk_test_ref_rk76_quant(a.data() + K0, q0.data(), M, K, s0.data(), r0.data(), stride, per_row);
                q_ok &= rk76_quant_act(a.data() + K0, q1.data(), M, K, s1.data(), r1.data(), stride, per_row) == 0
                     && q0 == q1 && memcmp(s0.data(), s1.data(), s0.size() * sizeof(float)) == 0;
            }
        const int64_t N = 97;
        std::vector<int8_t> c((size_t)(M * N));
        for (auto & v : c) v = (int8_t)lrintf(rk_test_rand() * 128.0f < -128.0f ? -128.0f : rk_test_rand() * 127.6f);
        std::vector<float> as((size_t)M), bs((size_t)N), sn((size_t)N), f0((size_t)N), f1((size_t)N);
        for (auto & v : as) v = fabsf(rk_test_rand()) + 1e-3f;
        for (auto & v : bs) v = fabsf(rk_test_rand()) + 1e-3f;
        for (auto & v : sn) v = fabsf(rk_test_rand()) + 1e-3f;
        for (bool acc : { false, true })
            for (bool per_row : { false, true }) {
                std::vector<float> d0((size_t)(M * N));
                for (auto & v : d0) v = rk_test_rand();
                std::vector<float> d1 = d0;
                uint64_t sat1 = 5;
                const uint64_t sat0 = rk_test_ref_rk76_dequant(c.data(), d0.data(), M, N, as.data(), bs.data(),
                                                               sn.data(), acc, per_row, f0.data());
                rk76_dequant(c.data(), d1.data(), M, N, as.data(), bs.data(), sn.data(), &sat1, acc, per_row, f1.data());
                d_ok &= sat1 == sat0 + 5 && memcmp(d0.data(), d1.data(), d0.size() * sizeof(float)) == 0;
            }
    }
    CHECK(q_ok, "rotate and quantize: codes and scales bit-identical, per tensor and per row, strided");
    CHECK(d_ok, "dequantize: values bit-identical and saturation counts equal, all four forms");

    // The memo: the second projection of one call takes the first one's conversion.
    const int64_t M = 65, K = 1536;
    ggml_init_params ip = { 2 * ggml_tensor_overhead(), nullptr, true };
    ggml_context * gctx = ggml_init(ip);
    ggml_tensor * x = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, K, M);
    std::vector<float> xa = rk_test_rows(M, K, 0), rot((size_t)(M * K));
    x->data = xa.data();
    ggml_backend_rocket_context c;
    c.graph_epoch = 1;
    const int8_t * q = nullptr, * q2 = nullptr; const float * s = nullptr, * s2 = nullptr;
    auto act = [&](int64_t K0, int64_t Kc, bool row, const int8_t ** qo, const float ** so) {
        return rk76_act(&c, x, M, K, K0, Kc, row, rot.data(), qo, so) == 0;
    };
    auto redone = [&](int64_t K0, int64_t Kc, bool row) {
        std::vector<int8_t> want((size_t)(M * Kc)); std::vector<float> ws((size_t)M), wr((size_t)(M * Kc));
        rk_test_ref_rk76_quant(xa.data() + K0, want.data(), M, Kc, ws.data(), wr.data(), K, row);
        if (!c.act_memo.q.empty()) c.act_memo.q[0] ^= 0x55;
        const int8_t * qq = nullptr; const float * ss = nullptr;
        return act(K0, Kc, row, &qq, &ss) && memcmp(qq, want.data(), want.size()) == 0
            && memcmp(ss, ws.data(), ws.size() * sizeof(float)) == 0;
    };
    CHECK(redone(0, K, false), "a first conversion equals the serial one");
    CHECK(act(0, K, false, &q, &s) && act(0, K, false, &q2, &s2) && q == q2 && s == s2
              && !redone(0, K, false), "the same activation in the same call is served from the memo");
    c.act_memo.src = nullptr;
    CHECK(act(0, K, false, &q, &s) && redone(0, K, true), "the per-row scale form converts afresh");
    CHECK(act(0, K, false, &q, &s) && redone(512, 512, false), "another chunk of the same activation converts afresh");
    CHECK(act(0, K, false, &q, &s), "the whole activation again");
    c.graph_epoch++;
    CHECK(redone(0, K, false), "the next graph_compute call converts afresh");
    ggml_free(gctx);
}

// The FA handler's Q gather and O scatter rows against the scalar strided loops.
static void test_fa_rows(void) {
    printf("-- FLASH_ATTN_EXT: the Q gather and O scatter rows against their scalar loops\n");
    bool q_ok = true, o_ok = true;
    for (int64_t n : { (int64_t)1, (int64_t)3, (int64_t)4, (int64_t)32, (int64_t)67, (int64_t)256 })
        for (size_t nb : { sizeof(float), 3 * sizeof(float) })
            for (float scale : { 1.0f, 0.0625f, 4000.0f }) {
                const size_t step = nb / sizeof(float);
                std::vector<float> src = rk_test_rows(1, (int64_t)(n * step) < 64 ? 64 : (int64_t)(n * step), 0);
                if (n > 2) src[2 * step] = 30000.0f;             // past fp16's range once scaled
                if (n > 3) src[3 * step] = NAN;                  // ignored by the maximum
                std::vector<ggml_fp16_t> d0((size_t)n), d1((size_t)n);
                float a0 = 0.0f;
                for (int64_t c = 0; c < n; c++) {
                    const float x = scale * src[(size_t)c * step];
                    a0 = fmaxf(a0, fabsf(x));
                    d0[(size_t)c] = ggml_fp32_to_fp16(x);
                }
                const float a1 = rk_fa_q_row((const char *)src.data(), nb, d1.data(), n, scale);
                for (int64_t c = 0; c < n; c++) {
                    const bool nan0 = (d0[(size_t)c] & 0x7fff) > 0x7c00, nan1 = (d1[(size_t)c] & 0x7fff) > 0x7c00;
                    q_ok &= nan0 ? nan1 : d0[(size_t)c] == d1[(size_t)c];
                }
                q_ok &= memcmp(&a0, &a1, sizeof a0) == 0;
                std::vector<float> o0((size_t)n * step, 7.0f), o1((size_t)n * step, 7.0f);
                for (auto & h : d0) if ((h & 0x7fff) > 0x7c00) h = 0x3c00;
                for (int64_t c = 0; c < n; c++) o0[(size_t)c * step] = ggml_fp16_to_fp32(d0[(size_t)c]);
                rk_fa_o_row(d0.data(), (char *)o1.data(), nb, n);
                o_ok &= memcmp(o0.data(), o1.data(), o0.size() * sizeof(float)) == 0;
            }
    CHECK(q_ok, "Q rows: values and the range maximum, contiguous and strided, NaN ignored");
    CHECK(o_ok, "O rows: values, contiguous and strided, nothing written between");
    // The split the threaded walks make, on the two rows above: any chunk count is the serial walk.
    const int64_t R = 37, n = 64;
    const std::vector<float> src = rk_test_rows(R, n, 0);
    std::vector<ggml_fp16_t> ref((size_t)(R * n));
    for (int64_t r = 0; r < R; r++) rk_fa_q_row((const char *)(src.data() + r * n), 4, ref.data() + r * n, n, 0.125f);
    bool split = true;
    for (int nc = 1; nc <= 9; nc++) {
        std::vector<ggml_fp16_t> got((size_t)(R * n), 0x7e00);
        rk_fa_walk(nc, R, [&](int64_t r0, int64_t r1) {
            for (int64_t r = r0; r < r1; r++) rk_fa_q_row((const char *)(src.data() + r * n), 4, got.data() + r * n, n, 0.125f);
        });
        // A chunk count past the pool's width leaves rows unwalked; the handler clamps to it.
        if (nc <= rocket_get_dequant_pool().size()) split &= got == ref;
    }
    CHECK(split, "a walk split into any chunk count up to the pool's width covers every row, identically");
}

// The reclaim's mapping check: every page read-only and file-backed, or nothing is dropped.
static void test_madvise_range(void) {
    printf("-- ROCKET_PREPACK_MADVISE: which mappings may be dropped\n");
    const size_t pg = (size_t)sysconf(_SC_PAGESIZE);
    char path[] = "/tmp/rk_madv_XXXXXX";
    const int fd = mkstemp(path);
    std::vector<char> fill(8 * pg, 'x');
    const bool wrote = fd >= 0 && write(fd, fill.data(), fill.size()) == (ssize_t)fill.size();
    CHECK(wrote, "a scratch file to map");
    if (!wrote) { if (fd >= 0) { close(fd); unlink(path); } return; }
    auto beg = [](void * p) { return (uintptr_t)p; };
    char * ro = (char *)mmap(nullptr, 8 * pg, PROT_READ, MAP_SHARED, fd, 0);
    char * rw = (char *)mmap(nullptr, 8 * pg, PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, 0);
    char * an = (char *)mmap(nullptr, 8 * pg, PROT_READ, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    CHECK(rocket_range_is_ro_file_backed(beg(ro), beg(ro) + 8 * pg), "a read-only file mapping is accepted");
    CHECK(!rocket_range_is_ro_file_backed(beg(an), beg(an) + pg), "an anonymous mapping is refused");
    CHECK(!rocket_range_is_ro_file_backed(beg(rw), beg(rw) + pg), "a writable private file mapping is refused");
    rw[0] = 'm';
    CHECK(rocket_madvise_dontneed(rw, 8 * pg) == 0 && rw[0] == 'm', "its copy-on-write bytes survive the reclaim");
    CHECK(!rocket_range_is_ro_file_backed(0x10, 0x10 + pg), "an unmapped range is refused");
    // A file mapping whose tail is replaced by an anonymous one: the start alone looks fine.
    char * mix = (char *)mmap(nullptr, 8 * pg, PROT_READ, MAP_SHARED, fd, 0);
    void * tail = mmap(mix + 4 * pg, 4 * pg, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);
    CHECK(tail == mix + 4 * pg, "a mapping with an anonymous tail");
    mix[5 * pg] = 'w';
    CHECK(rocket_range_is_ro_file_backed(beg(mix), beg(mix) + 4 * pg), "its file half alone is accepted");
    CHECK(!rocket_range_is_ro_file_backed(beg(mix), beg(mix) + 6 * pg), "a range ending past the file half is refused");
    CHECK(rocket_madvise_dontneed(mix, 8 * pg) == 0 && mix[5 * pg] == 'w', "the anonymous bytes survive the reclaim");
    // A mapping the kernel keeps as two, split by a protection change.
    char * two = (char *)mmap(nullptr, 8 * pg, PROT_READ, MAP_SHARED, fd, 0);
    const bool split = mprotect(two + 4 * pg, 4 * pg, PROT_READ | PROT_EXEC) == 0;
    CHECK(!split || rocket_range_is_ro_file_backed(beg(two), beg(two) + 8 * pg), "two adjacent read-only file mappings are accepted");
    CHECK(rocket_madvise_dontneed(ro + 1, 4 * pg) == 3 * pg, "whole pages only: 4 pages at an odd start drop 3");
    munmap(ro, 8 * pg); munmap(rw, 8 * pg); munmap(an, 8 * pg); munmap(mix, 8 * pg); munmap(two, 8 * pg);
    close(fd); unlink(path);
}

// The RK3576 calibration map's file: new, private, never through a symlink.
static void test_calmap_open(void) {
    printf("-- ROCKET_RK3576_CALMAP: how the file is opened\n");
    char dir[] = "/tmp/rk_calmap_XXXXXX";
    if (!mkdtemp(dir)) { CHECK(false, "a scratch directory"); return; }
    const std::string victim = std::string(dir) + "/victim", link = std::string(dir) + "/link", fresh = std::string(dir) + "/map.csv";
    { FILE * v = fopen(victim.c_str(), "w"); if (v) { fputs("keep", v); fclose(v); } }
    if (symlink(victim.c_str(), link.c_str()) != 0) { CHECK(false, "a planted symlink"); return; }
    CHECK(rk76_calmap_open(link.c_str()) == NULL, "a planted symlink is refused");
    CHECK(rk76_calmap_open(victim.c_str()) == NULL, "an existing file is refused, not truncated");
    struct stat st;
    CHECK(stat(victim.c_str(), &st) == 0 && st.st_size == 4, "its contents are untouched");
    const mode_t um = umask(0);
    FILE * h = rk76_calmap_open(fresh.c_str());
    umask(um);
    CHECK(h && stat(fresh.c_str(), &st) == 0 && (st.st_mode & 0777) == 0600, "a new file is created mode 0600");
    if (h) fclose(h);
    unlink(fresh.c_str()); unlink(link.c_str()); unlink(victim.c_str()); rmdir(dir);
}

// The device description: one finished string, whichever thread asks first.
static void test_description(void) {
    printf("-- device description under concurrent first use\n");
    std::vector<std::thread> th;
    std::vector<std::string> got(16);
    std::atomic<bool> go(false);
    for (size_t i = 0; i < got.size(); i++)
        th.emplace_back([&, i] { while (!go.load()) {} got[i] = ggml_backend_rocket_device_get_description(nullptr); });
    go = true;
    for (auto & t : th) t.join();
    bool same = !got[0].empty() && got[0].find("NPU") != std::string::npos;
    for (auto & s : got) same &= s == got[0];
    CHECK(same, "every thread reads the same complete string");
}

// The MoE handler off-device: every expert falls back, and a ragged row count neither shrinks
// nor re-zeroes the scratch. The fp16 route's row count climbs the native route's ladder.
static void test_moe_scratch(void) {
    printf("-- MUL_MAT_ID host scratch across ragged experts\n");
    bool rung = true;
    for (int g : { 4, 16, 64 }) {
        int prev = 0;
        for (int M = 1; M <= 5000; M++) {
            const int r = rk_moe_rung(g, M);
            rung &= r >= M && r % 4 == 0 && r >= prev && r >= g && (M <= g || r * 2 <= M * 3 + 8);
            prev = r;
        }
    }
    CHECK(rung, "the row ladder: at least M, a multiple of 4, monotone, at most 1.5x and a round-up");

    const int K = 64, N = 64, n_expert = 4, n_used = 1, n_tokens = 130;
    ggml_init_params ip = { (size_t)8 << 20, nullptr, false };
    ggml_context * g = ggml_init(ip);
    ggml_tensor * as  = ggml_new_tensor_3d(g, GGML_TYPE_F32, K, N, n_expert);
    ggml_tensor * b   = ggml_new_tensor_3d(g, GGML_TYPE_F32, K, n_used, n_tokens);
    ggml_tensor * ids = ggml_new_tensor_2d(g, GGML_TYPE_I32, n_used, n_tokens);
    ggml_tensor * dst = ggml_mul_mat_id(g, as, b, ids);
    for (int64_t i = 0; i < ggml_nelements(as); i++) ((float *)as->data)[i] = rk_test_rand();
    for (int64_t i = 0; i < ggml_nelements(b);  i++) ((float *)b->data)[i]  = rk_test_rand();
    // Experts get 100, 5, 24 and 1 rows: large, small, medium, smallest.
    for (int t = 0; t < n_tokens; t++)
        ((int32_t *)ids->data)[t] = t < 100 ? 0 : t < 105 ? 1 : t < 129 ? 2 : 3;
    ggml_backend_rocket_context c;
    c.stream_failed = true;                              // no device: straight to the fallback
    c.brk_mt.skip   = 1000;
    const int rc = ggml_backend_rocket_mul_mat_id(&c, dst);
    bool right = rc == 0;
    for (int t = 0; right && t < n_tokens; t++) {
        const int e = ((int32_t *)ids->data)[t];
        for (int n = 0; n < N; n++) {
            double want = 0;
            for (int k = 0; k < K; k++)
                want += (double)((float *)as->data)[((size_t)e * N + n) * K + k] * (double)((float *)b->data)[(size_t)t * K + k];
            right &= fabs(want - (double)((float *)dst->data)[(size_t)t * N + n]) <= 1e-4;
        }
    }
    CHECK(right && c.n_cpu_fallbacks == n_expert, "with both breakers open every expert runs on the CPU, correctly");
    CHECK(c.moe_Af32.size() >= (size_t)100 * K && c.moe_Cf32.size() >= (size_t)100 * N,
          "the smaller experts after the largest leave the buffers at its size");
    ggml_free(g);
}

// The int8 route's activation memo (rk_int8_act): a later projection reading the same src1
// in the same graph_compute call gets the codes already made; anything else converts afresh.
static void test_act_memo(void) {
    printf("-- int8 activation memo\n");
    const int64_t M = 65, K = 4096;
    const int Mp = rocket_pad_m((int)M);
    ggml_init_params ip = { 4 * ggml_tensor_overhead(), nullptr, true };
    ggml_context * gctx = ggml_init(ip);
    ggml_tensor * x = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, K, M);
    ggml_tensor * y = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, K, M);
    std::vector<float> xa = rk_test_rows(M, K, 0), ya = rk_test_rows(M, K, 0);
    x->data = xa.data(); y->data = ya.data();

    ggml_backend_rocket_context c;
    c.graph_epoch = 1;
    const int8_t * q = nullptr; const float * s = nullptr;
    const int8_t * q2 = nullptr; const float * s2 = nullptr;

    // A fresh conversion is the serial reference, pad rows zero.
    bool ok = rk_int8_act(&c, x, M, Mp, K, true, &q, &s) == 0;
    std::vector<int8_t> r((size_t)Mp * K, 0); std::vector<float> rs((size_t)M);
    rk_test_ref_act<127>(xa.data(), r.data(), M, K, rs.data(), true);
    CHECK(ok && memcmp(q, r.data(), r.size()) == 0 && memcmp(s, rs.data(), rs.size() * sizeof(float)) == 0,
          "a fresh conversion equals the serial rotated quant, pad rows zero");

    ok = rk_int8_act(&c, x, M, Mp, K, true, &q2, &s2) == 0;
    CHECK(ok && q2 == q && s2 == s, "the same src1 in the same call is served from the memo");

    // Every key field that differs converts afresh. Scribbling over the memo's codes first
    // shows whether a call reconverted: a reconversion writes the reference back.
    auto reconverted = [&](const ggml_tensor * t, bool had, const std::vector<int8_t> & want) {
        c.act_memo.q[0] ^= 0x55;
        const int8_t * qq = nullptr; const float * ss = nullptr;
        if (rk_int8_act(&c, t, M, Mp, K, had, &qq, &ss) != 0) return false;
        return memcmp(qq, want.data(), (size_t)M * K) == 0;
    };
    std::vector<int8_t> rp((size_t)Mp * K, 0), ry((size_t)Mp * K, 0);
    std::vector<float> tmp((size_t)M);
    rk_test_ref_act<127>(xa.data(), rp.data(), M, K, tmp.data(), false);
    rk_test_ref_act<127>(ya.data(), ry.data(), M, K, tmp.data(), true);
    CHECK(reconverted(y, true, ry), "another src1 tensor converts afresh");
    CHECK(reconverted(x, false, rp), "the same src1 without the rotation converts afresh");
    rk_int8_act(&c, x, M, Mp, K, true, &q, &s);
    c.graph_epoch++;
    CHECK(reconverted(x, true, r), "the next graph_compute call converts afresh");
    std::vector<float> xb = xa;               // same tensor, moved to another buffer
    x->data = xb.data();
    CHECK(reconverted(x, true, r), "the same tensor at another data pointer converts afresh");
    x->data = xa.data();

    // The int4 forms share the memo and not each other's entries.
    auto int4 = [&](int group, const int8_t ** qo, const float ** so) {
        return rk_int_act(&c, x, RK_ACT_INT4, M, Mp, K, true, group, qo, so) == 0;
    };
    std::vector<int8_t> r4((size_t)Mp * K, 0), rg((size_t)Mp * K, 0);
    std::vector<float> s4((size_t)M), t((size_t)K);
    rk_test_ref_act<7>(xa.data(), r4.data(), M, K, s4.data(), true);
    const int group = 128, nG = (int)(K / group);
    std::vector<float> sg((size_t)Mp * nG, 1.0f);
    for (int64_t m = 0; m < M; m++)
        rk_quant_int4_grouped_row(xa.data(), GGML_TYPE_F32, rg.data(), m, K, group, nG, true, sg.data(), t.data());
    CHECK(int4(0, &q, &s) && memcmp(q, r4.data(), r4.size()) == 0 && memcmp(s, s4.data(), s4.size() * sizeof(float)) == 0,
          "int4 after int8 on the same src1 converts afresh, and is the serial rotated quant");
    CHECK(int4(group, &q, &s) && memcmp(q, rg.data(), rg.size()) == 0 && memcmp(s, sg.data(), sg.size() * sizeof(float)) == 0,
          "group-wise int4 converts afresh: the serial codes, pad rows zero, pad scales one");
    CHECK(int4(group, &q2, &s2) && q2 == q && s2 == s, "a second group-wise call is served from the memo");
    c.act_memo.q[0] ^= 0x55;
    CHECK(int4(64, &q, &s) && int4(group, &q, &s) && memcmp(q, rg.data(), rg.size()) == 0,
          "another group size displaces it");
    CHECK(reconverted(x, true, r), "int8 after int4 converts afresh");
    ggml_free(gctx);
}

// ---------------------------------------------------------------------------
// The fp16 activation memo: the same key rules as the integer one, over scratch_A16 and the
// unfolded row scales.
static void test_fp16_act_memo(void) {
    printf("-- fp16 activation memo\n");
    const int64_t M = 65, K = 1024;
    const int Mp = rocket_pad_m((int)M);
    ggml_init_params ip = { 4 * ggml_tensor_overhead(), nullptr, true };
    ggml_context * gctx = ggml_init(ip);
    ggml_tensor * x = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, K, M);
    ggml_tensor * y = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, K, M);
    std::vector<float> xa = rk_test_rows(M, K, 0), ya = rk_test_rows(M, K, 0);
    x->data = xa.data(); y->data = ya.data();

    auto reference = [&](const std::vector<float> & a, std::vector<ggml_fp16_t> & A, std::vector<float> & sc) {
        A.assign((size_t)Mp * K, 0); sc.assign((size_t)M, 0.0f);
        rocket_pack_activations(a.data(), A.data(), M, K, sc.data());
    };
    std::vector<ggml_fp16_t> rx, ry; std::vector<float> rxs, rys;
    reference(xa, rx, rxs); reference(ya, ry, rys);

    ggml_backend_rocket_context c;
    c.graph_epoch = 1;
    std::vector<float> sc((size_t)M);
    auto is = [&](const ggml_fp16_t * A, const std::vector<ggml_fp16_t> & r, const std::vector<float> & rs) {
        return memcmp(A, r.data(), r.size() * sizeof(ggml_fp16_t)) == 0
            && memcmp(sc.data(), rs.data(), rs.size() * sizeof(float)) == 0;
    };
    const ggml_fp16_t * A = rk_fp16_act(&c, x, M, Mp, K, sc.data());
    CHECK(is(A, rx, rxs), "a fresh conversion is the plain one, pad rows zero");

    // The caller folds a weight's pre-scale into its scales, which must not reach the next caller.
    for (float & v : sc) v *= 4.0f;
    c.scratch_A16[0] ^= 0x55;           // seen only if the second call is served from the memo
    const ggml_fp16_t * A2 = rk_fp16_act(&c, x, M, Mp, K, sc.data());
    CHECK(A2 == A && (A2[0] ^ 0x55) == rx[0] && memcmp(sc.data(), rxs.data(), rxs.size() * sizeof(float)) == 0,
          "the same src1 in the same call is served from the memo, its scales unfolded");

    auto reconverted = [&](const ggml_tensor * t, int64_t m, const std::vector<ggml_fp16_t> & r,
                           const std::vector<float> & rs) {
        c.scratch_A16[0] ^= 0x55;
        const ggml_fp16_t * Aq = rk_fp16_act(&c, t, m, rocket_pad_m((int)m), K, sc.data());
        return memcmp(Aq, r.data(), (size_t)m * K * sizeof(ggml_fp16_t)) == 0
            && memcmp(sc.data(), rs.data(), (size_t)m * sizeof(float)) == 0;
    };
    c.scratch_A16[0] ^= 0x55;
    CHECK(reconverted(y, M, ry, rys), "another src1 tensor converts afresh");
    CHECK(reconverted(y, M - 1, ry, rys), "the same src1 at another M converts afresh");
    CHECK(reconverted(x, M, rx, rxs), "the first src1 again converts afresh");
    c.graph_epoch++;
    CHECK(reconverted(x, M, rx, rxs), "the next graph_compute call converts afresh");
    std::vector<float> xb = xa;
    x->data = xb.data();
    CHECK(reconverted(x, M, rx, rxs), "the same tensor at another data pointer converts afresh");
    x->data = xa.data();
    rk_fp16_act(&c, x, M, Mp, K, sc.data());
    A = rk_fp16_act_slice(&c, ya.data(), M, Mp, K, sc.data());
    CHECK(is(A, ry, rys), "a batched slice is the plain conversion");
    CHECK(reconverted(x, M, rx, rxs), "and it empties the memo");
    ggml_free(gctx);
}

// ---------------------------------------------------------------------------
// Which weights fuse, and with which. The residency readers cache the environment for the life
// of the process, so each setting has its own child.
static int test_fuse_rules_child(bool quant_resident, bool f16_resident) {
    for (const char * n : { "ROCKET_F16_RESIDENT", "ROCKET_QUANT_RESIDENT", "ROCKET_NO_PREPACK" }) unsetenv(n);
    if (quant_resident) setenv("ROCKET_QUANT_RESIDENT", "1", 1);
    if (f16_resident)   setenv("ROCKET_F16_RESIDENT", "1", 1);
    ggml_init_params ip = { 32 * ggml_tensor_overhead(), nullptr, true };
    ggml_context * g = ggml_init(ip);
    const int64_t M = 64, N = 1024;
    auto op = [&](ggml_type t, int64_t K) {
        ggml_tensor * w = ggml_new_tensor_2d(g, t, K, N);
        return ggml_mul_mat(g, w, ggml_new_tensor_2d(g, GGML_TYPE_F32, K, M));
    };
    ggml_tensor * f16_big = op(GGML_TYPE_F16, 4096), * f16_small = op(GGML_TYPE_F16, 1024);
    ggml_tensor * q4 = op(GGML_TYPE_Q4_K, 4096), * q8 = op(GGML_TYPE_Q8_0, 4096), * f32 = op(GGML_TYPE_F32, 4096);
    ggml_tensor * q4_bf16 = op(GGML_TYPE_Q4_K, 4096);
    q4_bf16->op_params[0] = RK_PREC_BF16;       // an accumulator that takes the pre-scale
    CHECK(rocket_node_fusable(f16_big) && rocket_node_fusable(f16_small), "F16 weights fuse at any K");
    CHECK(rocket_node_fusable(q4) == quant_resident, "a quantized weight fuses only on the resident route");
    CHECK(!rocket_node_fusable(q4_bf16), "a quantized weight under the pre-scale never fuses");
    CHECK(!rocket_node_fusable(f32), "an F32 weight never fuses");
    CHECK(rocket_nodes_fuse_together(q4, q8), "two quantized types share a group");
    CHECK(rocket_nodes_fuse_together(q4, f16_big) == (quant_resident == f16_resident),
          "a group holds one route");
    CHECK(rocket_weight_route_resident(f16_small->src[0]), "an F16 weight at K 1024 is resident");
    CHECK(rocket_weight_route_resident(f16_big->src[0]) == f16_resident,
          "an F16 weight at K 4096 is resident only under ROCKET_F16_RESIDENT");
    ggml_free(g);
    return g_fails;
}
static void test_fuse_rules(void) {
    printf("-- matmul fusion: which weights fuse, and with which\n");
    for (int i = 0; i < 4; i++) {
        fflush(stdout);
        const pid_t pid = fork();
        if (pid == 0) { const int f = test_fuse_rules_child(i & 1, i & 2); fflush(stdout); _exit(f ? 1 : 0); }
        int status = 0;
        waitpid(pid, &status, 0);
        if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) { printf("  [FAIL] the fuse-rules child failed\n"); g_fails++; }
    }
}

// ---------------------------------------------------------------------------
// The circuit breaker: transient failures cost a retry, persistent ones are bypassed.
static void test_breaker(void) {
    printf("-- device-route circuit breaker\n");
    rk_breaker b;
    rk_breaker_note(b, ROCKET_E_DEVICE, "test");
    rk_breaker_note(b, ROCKET_E_DEVICE, "test");
    CHECK(rk_breaker_allow(b), "two failures leave the route in use");
    rk_breaker_note(b, 0, "test");
    rk_breaker_note(b, ROCKET_E_DEVICE, "test");
    rk_breaker_note(b, ROCKET_E_DEVICE, "test");
    CHECK(rk_breaker_allow(b), "a success in between resets the count");
    rk_breaker_note(b, ROCKET_E_TILING, "test");
    rk_breaker_note(b, ROCKET_E_UNSUPPORTED, "test");
    rk_breaker_note(b, ROCKET_E_RANGE, "test");
    CHECK(rk_breaker_allow(b), "structural declines and range verdicts do not count");
    rk_breaker_note(b, ROCKET_E_DEVICE, "test");       // third consecutive device failure
    int skipped = 0;
    while (!rk_breaker_allow(b)) skipped++;
    CHECK(skipped == 64, "three consecutive failures bypass the route for 64 calls, then probe");
    rk_breaker_note(b, -1, "test");                    // the probe fails
    skipped = 0;
    while (!rk_breaker_allow(b)) skipped++;
    CHECK(skipped == 128, "a failed probe reopens for twice as long");
    rk_breaker_note(b, 0, "test");                     // the probe succeeds
    CHECK(rk_breaker_allow(b) && rk_breaker_allow(b), "a successful probe closes the breaker");
}

// ---------------------------------------------------------------------------
// A quantized weight the residency budget declines is streamed, and the streaming path dequantizes
// it. So the decline must come before the resident path's own dequant: here the weight has no data,
// and a resident path that decoded it before declining would read it.
static void test_resident_decline_first(void) {
    printf("-- residency declines before it dequantizes\n");
    ggml_init_params ip = { 8 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * g = ggml_init(ip);
    ggml_tensor * w = ggml_new_tensor_2d(g, GGML_TYPE_Q8_0, 256, 256);
    ggml_set_name(w, "blk.0.ffn_up.weight");
    ggml_tensor * b = ggml_new_tensor_2d(g, GGML_TYPE_F32, 256, 512);
    ggml_tensor * mm = ggml_mul_mat(g, w, b);
    ggml_backend_rocket_context c;
    c.dev = reinterpret_cast<rocket_ctx *>(&c);          // never reached: every case declines first
    c.dev_resident_full = true;
    CHECK(ggml_backend_rocket_mul_mat_prepacked(&c, mm, 512, 256, 256) == -1, "a full device declines unread");
    c.dev_resident_full = false;
    c.cache_budget = 1024;
    CHECK(ggml_backend_rocket_mul_mat_prepacked(&c, mm, 512, 256, 256) == -1, "a spent budget declines unread");
    c.cache_budget = 0;
    c.resident_floor_bytes = (size_t)1 << 60;
    CHECK(ggml_backend_rocket_mul_mat_prepacked(&c, mm, 512, 256, 256) == -1 && c.dev_resident_full,
          "free RAM under the floor declines unread, and latches");
    c.dev = nullptr;
    ggml_free(g);
}

// ---------------------------------------------------------------------------
// The residency floor under ROCKET_QUANT_RESIDENT=auto holds the mapped GGUF: each mapped weight
// buffer counts once, a buffer that is not a mapping does not, an F16 weight keeps the plain
// reserve, and the F16 route (resident_holds_source unset) is untouched.
static void test_resident_floor(void) {
    printf("-- residency floor and the mapped weight buffer\n");
    const size_t GiB = (size_t)1 << 30;
    ggml_init_params ip = { 8 * ggml_tensor_overhead(), nullptr, true };
    ggml_context * wctx = ggml_init(ip);
    ggml_tensor * q = ggml_new_tensor_2d(wctx, GGML_TYPE_Q8_0, 64, 64);
    ggml_tensor * r = ggml_new_tensor_2d(wctx, GGML_TYPE_Q8_0, 64, 64);
    ggml_tensor * h = ggml_new_tensor_2d(wctx, GGML_TYPE_F16, 64, 64);
    // A mapping is only counted, never read, so its size need not be backed.
    static char page[64] __attribute__((aligned(64)));
    ggml_backend_buffer_t m1 = ggml_backend_cpu_buffer_from_ptr(page, 16 * GiB);
    ggml_backend_buffer_t m2 = ggml_backend_cpu_buffer_from_ptr(page, 4 * GiB);
    ggml_backend_buffer_t an = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), 4096);
    q->buffer = m1; h->buffer = m1;

    ggml_backend_rocket_context c;
    c.resident_floor_bytes = 9 * GiB;
    CHECK(rk_resident_floor(&c, q) == 9 * GiB, "an explicit budget or the F16 route keeps the reserve");
    c.resident_holds_source = true;
    CHECK(rk_resident_floor(&c, h) == 9 * GiB, "an F16 weight keeps the reserve");
    CHECK(rk_resident_floor(&c, q) == 18 * GiB, "a mapped 16 GiB file raises the floor to 18 GiB");
    CHECK(rk_resident_floor(&c, q) == 18 * GiB, "and is counted once");
    r->buffer = m2;
    CHECK(rk_resident_floor(&c, r) == 22 * GiB, "a second mapping (a split GGUF) adds to it");
    r->buffer = an;
    CHECK(rk_resident_floor(&c, r) == 22 * GiB, "a buffer that is not a mapping adds nothing");
    ggml_backend_rocket_context d;
    d.resident_floor_bytes = 9 * GiB; d.resident_holds_source = true;
    r->buffer = m2;
    CHECK(rk_resident_floor(&d, r) == 9 * GiB, "a file the reserve already covers changes nothing");
    ggml_backend_buffer_free(m1); ggml_backend_buffer_free(m2); ggml_backend_buffer_free(an);
    ggml_free(wctx);
}

// ---------------------------------------------------------------------------
// Repacked-weight sources: a weight in ggml-cpu's CPU_REPACK buffer is claimed only through its
// registered original bytes, and its weight key is one key whether supports_op computes it (data
// at the repacked copy) or compute does (data pointed at the registered bytes). The MoE
// pre-flight reserves a stack under the first and compute claims it under the second.
static void test_repacked_sources(void) {
    printf("-- repacked-weight sources\n");
    ggml_backend_reg_t cpu_reg = ggml_backend_cpu_reg();
    auto get_extra = (ggml_backend_dev_get_extra_bufts_t)
        ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_dev_get_extra_bufts");
    ggml_backend_buffer_type_t repack = nullptr;
    for (ggml_backend_buffer_type_t * bt = get_extra ? get_extra(ggml_backend_reg_dev_get(cpu_reg, 0)) : nullptr;
         bt && *bt; bt++) {
        if (rocket_buft_is_repack(*bt)) repack = *bt;
    }
    if (!repack) { printf("  [SKIP] this ggml-cpu has no CPU_REPACK buffer type\n"); return; }

    const int K = 256, N = 64;
    ggml_init_params wp = { 4 * ggml_tensor_overhead(), nullptr, true };
    ggml_context * wctx = ggml_init(wp);
    ggml_tensor * w = ggml_new_tensor_2d(wctx, GGML_TYPE_Q4_0, K, N);
    ggml_set_name(w, "blk.0.ffn_down.weight");
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors_from_buft(wctx, repack);
    if (!wbuf || !w->extra) {                           // no repack for this CPU and shape
        printf("  [SKIP] this CPU repacks no Q4_0 weight of %dx%d\n", K, N);
        if (wbuf) ggml_backend_buffer_free(wbuf);
        ggml_free(wctx);
        return;
    }
    // The original bytes, as a GGUF holds them, then the repacked copy ggml-cpu makes of them.
    std::vector<float> f((size_t)K * N);
    for (size_t i = 0; i < f.size(); i++) f[i] = (float)((i * 2654435761u) % 2001) / 1000.0f - 1.0f;
    std::vector<uint8_t> orig(ggml_nbytes(w));
    ggml_quantize_chunk(GGML_TYPE_Q4_0, f.data(), orig.data(), 0, N, K, nullptr);
    ggml_backend_tensor_set(w, orig.data(), 0, orig.size());
    CHECK(memcmp(w->data, orig.data(), orig.size()) != 0, "ggml-cpu stores the weight in another layout");

    ggml_init_params op = { 16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * octx = ggml_init(op);
    ggml_tensor * b  = ggml_new_tensor_2d(octx, GGML_TYPE_F32, K, rocket_min_m_quant(true));
    ggml_tensor * mm = ggml_mul_mat(octx, w, b);
    const bool fp16_route = !rocket_rk3576_selected();  // the RK3576 route declines quantized weights

    CHECK(ggml_backend_rocket_device_supports_buft(nullptr, repack), "supports_buft accepts CPU_REPACK");
    CHECK(rocket_tensor_needs_source(w) && !rocket_tensor_source(w)
          && !ggml_backend_rocket_device_supports_op(nullptr, mm),
          "an unregistered repacked weight's MUL_MAT is declined");

    ggml_backend_rocket_register_weight_source(w, orig.data(), orig.size());
    CHECK(rocket_tensor_source(w) == orig.data(), "a registered weight reads its registered bytes");
    if (fp16_route) {
        CHECK(ggml_backend_rocket_device_supports_op(nullptr, mm), "a registered weight's MUL_MAT is claimed");
        // Its CPU half is the repacked kernel, so its floor is the higher one: a row count that a
        // host-buffer weight offloads at stays on the CPU here.
        ggml_tensor * b_lo = ggml_new_tensor_2d(octx, GGML_TYPE_F32, K, rocket_min_m_quant(false));
        CHECK(rocket_min_m_quant(false) < rocket_min_m_quant(true)
              && !ggml_backend_rocket_device_supports_op(nullptr, ggml_mul_mat(octx, w, b_lo)),
              "a registered weight at the host-buffer floor's row count is declined");
    }

    const std::string k_place = rocket_weight_key(w);
    void * repacked = w->data;
    w->data = orig.data();                              // what graph_compute does for the split
    const std::string k_compute = rocket_weight_key(w);
    w->data = repacked;
    CHECK(!k_place.empty() && k_place == k_compute,
          "the weight key is the same in supports_op and in compute");

    char name[GGML_MAX_NAME];
    snprintf(name, sizeof name, "%s", w->name);
    ggml_set_name(w, "blk.1.ffn_down.weight");
    CHECK(!rocket_tensor_source(w), "a renamed tensor does not use the old registration");
    ggml_set_name(w, name);
    ggml_backend_rocket_register_weight_source(w, orig.data(), orig.size() - 1);
    CHECK(!rocket_tensor_source(w), "a registration of another size is not used");

    // A view node ahead of a node that reads the weight directly. The view reads no bytes, and it
    // must not mark the weight as checked: unregistered, the split fails before any route reads
    // the repacked layout. A second registration keeps the registry non-empty, so the check runs.
    ggml_backend_rocket_register_weight_source(w, nullptr, 0);
    ggml_backend_rocket_register_weight_source(b, f.data(), 0);
    ggml_tensor * v   = ggml_view_2d(octx, w, K, N / 2, w->nb[1], 0);
    ggml_tensor * mm2 = ggml_mul_mat(octx, w, b);
    ggml_cgraph * gf  = ggml_new_graph(octx);
    ggml_build_forward_expand(gf, v);
    ggml_build_forward_expand(gf, mm2);
    fflush(stdout);
    const pid_t pid = fork();
    if (pid == 0) _exit(ggml_backend_rocket_graph_compute(nullptr, gf) == GGML_STATUS_FAILED ? 0 : 1);
    int status = 0;
    waitpid(pid, &status, 0);
    CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0,
          "an unregistered weight behind a view node fails the split");

    ggml_backend_rocket_register_weight_source(b, nullptr, 0);

    // A registered split: the model's tensor is never written, the node's src is put back on
    // every way out, and the routes read the registered bytes. The weight's own data pointer is
    // sampled by a second thread for the whole of each compute, as another context would read it.
    ggml_backend_rocket_register_weight_source(w, orig.data(), orig.size());
    ggml_context * cctx = ggml_init({ (size_t)4 << 20, nullptr, false });
    ggml_tensor * bb  = ggml_new_tensor_2d(cctx, GGML_TYPE_F32, K, 8);
    for (int64_t i = 0; i < ggml_nelements(bb); i++) ((float *)bb->data)[i] = rk_test_rand();
    ggml_tensor * mm3 = ggml_mul_mat(cctx, w, bb);
    ggml_tensor * mm4 = ggml_mul_mat(cctx, w, bb);
    ggml_cgraph * gr  = ggml_new_graph(cctx);
    ggml_build_forward_expand(gr, mm3);
    ggml_build_forward_expand(gr, mm4);
    auto * rctx = new ggml_backend_rocket_context;
    rctx->stream_failed = true;                           // no device: the CPU reference reads src0
    rctx->brk_mt.skip = 1000000;
    ggml_backend be = {};
    be.context = rctx;
    std::atomic<bool> stop(false), moved(false);
    std::thread watch([&] { while (!stop.load()) if (w->data != repacked) moved = true; });
    bool st_ok = true;
    for (int i = 0; i < 50; i++) st_ok &= ggml_backend_rocket_graph_compute(&be, gr) == GGML_STATUS_SUCCESS;
    stop = true; watch.join();
    CHECK(st_ok && !moved.load() && w->data == repacked, "computing a registered split never writes the model's tensor");
    CHECK(mm3->src[0] == w && mm4->src[0] == w, "the nodes' sources are put back");
    std::vector<float> want((size_t)N * 8);
    { std::vector<float> row((size_t)K);
      for (int n = 0; n < N; n++) {
          ggml_get_type_traits(GGML_TYPE_Q4_0)->to_float(orig.data() + (size_t)n * ggml_row_size(GGML_TYPE_Q4_0, K), row.data(), K);
          for (int m = 0; m < 8; m++) {
              double acc = 0;
              for (int k = 0; k < K; k++) acc += (double)row[(size_t)k] * (double)((float *)bb->data)[(size_t)m * K + k];
              want[(size_t)m * N + n] = (float)acc;
          }
      } }
    bool right = true;
    for (size_t i = 0; i < want.size(); i++)
        right &= fabsf(((float *)mm3->data)[i] - want[i]) <= 1e-3f && fabsf(((float *)mm4->data)[i] - want[i]) <= 1e-3f;
    CHECK(right, "both nodes compute from the registered bytes");
    // An unregistered second weight further down the split: the first node is put back too.
    ggml_tensor * w2 = ggml_dup_tensor(octx, w);
    ggml_set_name(w2, "blk.9.ffn_down.weight");
    w2->buffer = w->buffer; w2->data = w->data;
    ggml_tensor * mm5 = ggml_mul_mat(cctx, w2, bb);
    ggml_cgraph * gr2 = ggml_new_graph(cctx);
    ggml_build_forward_expand(gr2, mm3);
    ggml_build_forward_expand(gr2, mm5);
    CHECK(ggml_backend_rocket_graph_compute(&be, gr2) == GGML_STATUS_FAILED
              && mm3->src[0] == w && mm5->src[0] == w2, "a split that fails half way leaves every node's sources as they were");
    delete rctx;
    ggml_free(cctx);
    ggml_backend_rocket_register_weight_source(w, nullptr, 0);

    ggml_backend_buffer_free(wbuf);
    ggml_free(octx);
    ggml_free(wctx);
}

// ---------------------------------------------------------------------------
// MUL_MAT_ID bucketing. ggml.h: an id of -1 skips the slot and zeroes its row of the result.
// One expert chosen twice by a token is two rows with two dst rows. An id at or above n_expert
// is a malformed graph.
static void test_moe_bucket(void) {
    printf("-- MUL_MAT_ID bucketing: skipped and duplicate expert ids\n");
    const int n_used = 4, n_tokens = 5, n_expert = 6, N = 3;
    ggml_init_params ip = { 4 * ggml_tensor_overhead() + 4096, nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tokens);
    ggml_tensor * dst = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, N, n_used, n_tokens);
    int32_t route[5][4] = {             // [token][slot], the layout of ids
        {  2,  5,  2, -1 },             // expert 2 in two slots; slot 3 skipped
        { -1, -1,  0,  1 },
        {  5,  5,  5,  5 },             // one expert in every slot
        {  0, -2,  3,  2 },             // a negative id other than -1
        { -1, -1, -1, -1 },             // the whole token skipped
    };
    memcpy(ids->data, route, sizeof route);
    float * d = (float *)dst->data;
    for (int i = 0; i < N * n_used * n_tokens; i++) d[i] = 7.0f;

    std::vector<int32_t> off, slot, tok;
    CHECK(rk_moe_bucket_rows(ids, n_expert, dst, off, slot, tok),
          "ids holding -1, -2 and duplicates are accepted");

    // The expected buckets: every (slot, token) with a non-negative id, once, in its expert's
    // span, in (token, slot) order.
    bool spans = (int)off.size() == n_expert + 1;
    int  n_rows = 0;
    for (int x = 0; spans && x < n_expert; x++) {
        int r = off[(size_t)x];
        for (int t = 0; t < n_tokens; t++)
            for (int s = 0; s < n_used; s++) {
                if (route[t][s] != x) continue;
                spans = spans && r < off[(size_t)x + 1] && slot[(size_t)r] == s && tok[(size_t)r] == t;
                r++;
                n_rows++;
            }
        spans = spans && r == off[(size_t)x + 1];
    }
    CHECK(spans && off[(size_t)n_expert] == n_rows && n_rows == 12 && (int)slot.size() == n_rows,
          "each non-negative (slot, token) lands once in its expert's span, skipped ones in none");
    CHECK(off[3] - off[2] == 3 && slot[(size_t)off[2]] == 0 && slot[(size_t)off[2] + 1] == 2
              && tok[(size_t)off[2]] == 0 && tok[(size_t)off[2] + 1] == 0,
          "a duplicated expert holds both of the token's slots as separate rows");
    CHECK(off[6] - off[5] == 5, "one expert in every slot of a token takes all of them");

    bool zeroed = true, kept = true;
    for (int t = 0; t < n_tokens; t++)
        for (int s = 0; s < n_used; s++)
            for (int n = 0; n < N; n++) {
                const float v = d[(t * n_used + s) * N + n];
                if (route[t][s] < 0) zeroed = zeroed && v == 0.0f;
                else                 kept   = kept   && v == 7.0f;
            }
    CHECK(zeroed, "every skipped slot's dst row is zeroed");
    CHECK(kept, "no routed slot's dst row is touched by the bucketing");

    route[1][1] = n_expert;
    memcpy(ids->data, route, sizeof route);
    CHECK(!rk_moe_bucket_rows(ids, n_expert, dst, off, slot, tok),
          "an id equal to n_expert is a malformed graph");
    route[1][1] = n_expert - 1;
    memcpy(ids->data, route, sizeof route);
    CHECK(rk_moe_bucket_rows(ids, n_expert, dst, off, slot, tok), "an id of n_expert - 1 is not");
    ggml_free(ctx);
}

// ---------------------------------------------------------------------------
// NVFP4 under a BF16 accumulator declaration: the precision rule, the power-of-two pre-scale
// on the fp16 routes, and the native MoE route's int8 ingest. Host arithmetic only; the
// device runs of the same routes are test-rocket-matmul's and test-rocket-moe's NVFP4 cases.

// A synthetic NVFP4 slice shaped like Inkling-2-Mini's experts (raw decode RMS ~460, the
// UE4M3 sub-block scale varying ~5x along a row), quantized by ggml itself. Values are kept
// under NVFP4's 2688 ceiling so the encode does not clip.
static std::vector<uint8_t> rk_test_nvfp4(int64_t N, int64_t K, uint32_t seed) {
    g_lcg = seed;
    std::vector<float> w((size_t)(N * K));
    for (int64_t n = 0; n < N; n++)
        for (int64_t sb = 0; sb < K / 16; sb++) {
            const float mag = 460.0f * exp2f(2.3f * (0.5f * (rk_test_rand() + 1.0f)) - 1.15f);
            for (int j = 0; j < 16; j++) {
                const float g = (rk_test_rand() + rk_test_rand() + rk_test_rand()) * 1.0f;
                w[(size_t)(n * K + sb * 16 + j)] = fmaxf(-2600.0f, fminf(2600.0f, g * mag));
            }
        }
    std::vector<uint8_t> q((size_t)N * ggml_row_size(GGML_TYPE_NVFP4, K));
    ggml_quantize_chunk(GGML_TYPE_NVFP4, w.data(), q.data(), 0, N, K, nullptr);
    return q;
}

// The fp16 GEMM as an fp16 route forms it: fp16 operands, an fp32 sum within each K-tile, each
// tile's partial rounded to fp16, and the partials summed in fp16 (the ROCKET_KACC chain).
static void rk_test_gemm_f16(const ggml_fp16_t * A, const ggml_fp16_t * B, ggml_fp16_t * C,
                             int64_t M, int64_t N, int64_t K, int64_t kt) {
    for (int64_t m = 0; m < M; m++)
        for (int64_t n = 0; n < N; n++) {
            float acc16 = 0.0f;
            for (int64_t k0 = 0; k0 < K; k0 += kt) {
                float part = 0.0f;
                for (int64_t k = k0; k < k0 + kt && k < K; k++)
                    part += ggml_fp16_to_fp32(A[m * K + k]) * ggml_fp16_to_fp32(B[n * K + k]);
                acc16 = ggml_fp16_to_fp32(ggml_fp32_to_fp16(
                            acc16 + ggml_fp16_to_fp32(ggml_fp32_to_fp16(part))));
            }
            C[m * N + n] = ggml_fp32_to_fp16(acc16);
        }
}

static void test_nvfp4_bf16(void) {
    printf("-- NVFP4 under a BF16 accumulator declaration\n");

    // The rule, on the ops llama.cpp builds: build_lora_mm / build_lora_mm_id declare BF16 on an
    // NVFP4 weight. Each op is built with one declaration written into op_params[0].
    {
        ggml_init_params ip = { 64 * ggml_tensor_overhead(), nullptr, true };
        ggml_context * c = ggml_init(ip);
        auto mm = [&](ggml_type wt, int64_t K, int32_t acc) {
            ggml_tensor * w = ggml_new_tensor_2d(c, wt, K, 128);
            ggml_tensor * x = ggml_new_tensor_2d(c, GGML_TYPE_F32, K, 256);
            ggml_tensor * o = rk_mul_mat(c, w, x);
            ((int32_t *)o->op_params)[0] = acc;
            return o;
        };
        ggml_tensor * as  = ggml_new_tensor_3d(c, GGML_TYPE_NVFP4, 2304, 2304, 8);
        ggml_tensor * b   = ggml_new_tensor_3d(c, GGML_TYPE_F32, 2304, 1, 64);
        ggml_tensor * ids = ggml_new_tensor_2d(c, GGML_TYPE_I32, 2, 64);
        ggml_tensor * id15 = rk_mul_mat_id(c, as, b, ids);
        ((int32_t *)id15->op_params)[0] = 15;
        ggml_tensor * id10 = rk_mul_mat_id(c, as, b, ids);
        ((int32_t *)id10->op_params)[0] = 10;
        const bool rk76 = rocket_rk3576_selected();
        CHECK(rocket_prec_declines(mm(GGML_TYPE_NVFP4, 2304, 15)) == rk76,
              rk76 ? "MUL_MAT, NVFP4, acc BF16 -> declined (rk3576)"
                   : "MUL_MAT, NVFP4, acc BF16 -> met (pre-scaled fp16 routes)");
        CHECK(rocket_prec_declines(mm(GGML_TYPE_Q4_K, 2304, 15)) == rk76,
              "MUL_MAT, Q4_K, acc BF16 -> the same rule for any quantized weight");
        CHECK(rocket_prec_declines(mm(GGML_TYPE_NVFP4, 2304, 10)), "MUL_MAT, NVFP4, acc F32 -> declined");
        CHECK(rocket_prec_declines(mm(GGML_TYPE_F16, 2304, 15)),
              "MUL_MAT, F16 weight, acc BF16 -> declined (its routes take no pre-scale)");
        CHECK(!rocket_prec_declines(mm(GGML_TYPE_NVFP4, 2304, 20)), "MUL_MAT, NVFP4, acc F16 -> met");
        CHECK(rocket_prec_declines(mm(GGML_TYPE_NVFP4, 65536, 15)),
              "MUL_MAT, NVFP4, acc BF16, K past fp16's 65504 -> declined (the bound needs K <= 65504)");
        CHECK(rocket_prec_declines(id15) == rk76,
              rk76 ? "MUL_MAT_ID, NVFP4, acc BF16 -> declined (rk3576)"
                   : "MUL_MAT_ID, NVFP4, acc BF16 -> met");
        CHECK(rocket_prec_declines(id10), "MUL_MAT_ID, NVFP4, acc F32 -> declined");
        for (int slot = 2; slot <= 3; slot++) {
            ggml_tensor * o = mm(GGML_TYPE_NVFP4, 2304, 15);
            o->src[slot] = ggml_new_tensor_1d(c, GGML_TYPE_F32, 1);
            CHECK(rocket_prec_declines(o), slot == 2 ? "MUL_MAT, weight scale operand -> declined"
                                                     : "MUL_MAT, activation scale operand -> declined");
        }
        for (int slot = 3; slot <= 4; slot++) {
            ggml_tensor * o = rk_mul_mat_id(c, as, b, ids);
            ((int32_t *)o->op_params)[0] = 15;
            o->src[slot] = ggml_new_tensor_1d(c, GGML_TYPE_F32, 1);
            CHECK(rocket_prec_declines(o), slot == 3 ? "MUL_MAT_ID, weight scale operand -> declined"
                                                     : "MUL_MAT_ID, activation scale operand -> declined");
        }
        CHECK(rocket_op_prescale(id15) && !rocket_op_prescale(mm(GGML_TYPE_NVFP4, 2304, 20))
                  && !rocket_op_prescale(mm(GGML_TYPE_NVFP4, 2304, 0)),
              "the pre-scale engages for a BF16 declaration and for nothing at F16 or undeclared");
        ggml_free(c);
    }

    // The native route's K-group on Inkling-2-Mini's expert shapes.
    for (const int K : { 2304, 1152 }) {
        const int g = rocket_moe_pick_group(K, 2304);
        char what[96];
        snprintf(what, sizeof what, "rocket_moe_pick_group(K=%d, N=2304) = %d, a legal K-group", K, g);
        CHECK(g >= 32 && g % 32 == 0 && K % g == 0, what);
    }

    const int64_t N = 64, K = 2304, M = 8, KT = 512;
    const std::vector<uint8_t> W = rk_test_nvfp4(N, K, 4242u);
    std::vector<float> Wf((size_t)(N * K));
    for (int64_t n = 0; n < N; n++)
        ggml_get_type_traits(GGML_TYPE_NVFP4)->to_float(
            W.data() + (size_t)n * ggml_row_size(GGML_TYPE_NVFP4, K), Wf.data() + n * K, K);
    double ss = 0.0; float wmax = 0.0f;
    for (float v : Wf) { ss += (double)v * v; wmax = fmaxf(wmax, fabsf(v)); }
    printf("  (synthetic NVFP4 slice: raw RMS %.0f, max %.0f)\n", sqrt(ss / (double)Wf.size()), wmax);

    // Activations: row 0 is the sign pattern of weight row 0, the worst case for that output
    // (sum_k |w|); the rest are noise with an outlier channel.
    std::vector<float> A = rk_test_rows(M, K, 0);
    for (int64_t k = 0; k < K; k++) A[(size_t)k] = Wf[(size_t)k] < 0.0f ? -1.0f : 1.0f;
    std::vector<float> ref((size_t)(M * N));
    rocket_cpu_matmul_slice(A.data(), W.data(), GGML_TYPE_NVFP4, ref.data(), M, N, K);

    std::vector<ggml_fp16_t> A16((size_t)(M * K));
    std::vector<float> scales((size_t)M);
    rocket_pack_activations(A.data(), A16.data(), M, K, scales.data());

    // Unscaled, as the fp16 routes ran before the pre-scale: the control that makes the rest
    // non-vacuous.
    std::vector<ggml_fp16_t> Bu((size_t)(N * K)), Cu((size_t)(M * N));
    CHECK(rocket_weight_to_fp16(W.data(), GGML_TYPE_NVFP4, N, K, Bu.data()), "NVFP4 decodes to fp16");
    rk_test_gemm_f16(A16.data(), Bu.data(), Cu.data(), M, N, K, KT);
    long nonfin_u = 0;
    for (ggml_fp16_t h : Cu) if (!std::isfinite(ggml_fp16_to_fp32(h))) nonfin_u++;
    char what[128];
    snprintf(what, sizeof what, "control: the unscaled fp16 GEMM overflows (%ld of %lld outputs)",
             nonfin_u, (long long)(M * N));
    CHECK(nonfin_u > 0, what);

    // Pre-scaled.
    std::vector<ggml_fp16_t> Bs((size_t)(N * K)), Cs((size_t)(M * N));
    int e = 0;
    CHECK(rocket_weight_to_fp16_pow2(W.data(), GGML_TYPE_NVFP4, N, K, Bs.data(), &e),
          "NVFP4 decodes to fp16 under the pre-scale");
    float bmax = 0.0f;
    long inexact = 0, compared = 0;
    for (size_t i = 0; i < Bs.size(); i++) {
        const float s = ggml_fp16_to_fp32(Bs[i]);
        bmax = fmaxf(bmax, fabsf(s));
        const float want = ldexpf(ggml_fp16_to_fp32(Bu[i]), -e);
        if (fabsf(want) >= ldexpf(1.0f, -14)) {               // fp16-normal after the scale
            compared++;
            if (s != want) inexact++;
        }
    }
    snprintf(what, sizeof what, "the slice's max is in [0.5, 1) at 2^-%d (max %.4f)", e, bmax);
    CHECK(bmax >= 0.5f && bmax < 1.0f, what);
    snprintf(what, sizeof what, "the pre-scale is exact on every fp16-normal value (%ld of %ld differ)",
             inexact, compared);
    CHECK(inexact == 0 && compared > 0, what);

    rk_test_gemm_f16(A16.data(), Bs.data(), Cs.data(), M, N, K, KT);
    long nonfin_s = 0; float cmax = 0.0f;
    for (ggml_fp16_t h : Cs) {
        const float v = ggml_fp16_to_fp32(h);
        if (!std::isfinite(v)) nonfin_s++;
        else cmax = fmaxf(cmax, fabsf(v));
    }
    snprintf(what, sizeof what, "pre-scaled: every fp16 output finite and under K (max %.1f)", cmax);
    CHECK(nonfin_s == 0 && cmax < (float)K, what);

    std::vector<float> out((size_t)(M * N));
    std::vector<float> fs = scales;
    rk_fold_pow2(fs.data(), M, e);
    for (int64_t m = 0; m < M; m++) rk_unpack_row(Cs.data() + m * N, out.data() + m * N, N, fs[(size_t)m]);
    // The fp16 envelope: operands and every K-partial carry 11 significant bits, so an output's
    // error is a few 2^-11 of its row's sum of |a||b|, not of the output itself. Row 0 is a sum
    // of |w| and is compared against its own value; the others against the row's largest output.
    double worst = 0.0;
    for (int64_t m = 0; m < M; m++) {
        double rmax = 0.0, emax = 0.0;
        for (int64_t n = 0; n < N; n++) {
            rmax = fmax(rmax, fabs((double)ref[(size_t)(m * N + n)]));
            emax = fmax(emax, fabs((double)out[(size_t)(m * N + n)] - (double)ref[(size_t)(m * N + n)]));
        }
        worst = fmax(worst, emax / rmax);
    }
    const double cos = rocket_cosine_f32(out.data(), ref.data(), out.size());
    snprintf(what, sizeof what, "pre-scaled result vs the f32 reference: cosine %.7f, worst row error "
             "%.2e of the row's largest output", cos, worst);
    CHECK(cos > 0.99999 && worst < 1e-2, what);

    // The native MoE route: ingest an NVFP4 stack of two experts to int8 at the planner's group,
    // and run its arithmetic -- int32 K-group partials, fp32 combine -- on the host.
    const int64_t E = 2;
    const int group = rocket_moe_pick_group((int)K, (int)N);
    const int nG = group > 0 ? (int)(K / group) : 0;
    std::vector<uint8_t> stack;
    for (int64_t x = 0; x < E; x++) {
        const std::vector<uint8_t> s = rk_test_nvfp4(N, K, 777u + (uint32_t)x);
        stack.insert(stack.end(), s.begin(), s.end());
    }
    const size_t eb = (size_t)N * ggml_row_size(GGML_TYPE_NVFP4, K);
    double cos_w = 1.0, cos_c = 1.0;
    bool ingest_ok = group > 0, finite_c = true;
    std::vector<int8_t> codes((size_t)(N * K)), qA((size_t)(M * K));
    std::vector<float>  bsc((size_t)N * nG), asc((size_t)M * nG), wf((size_t)(N * K)), wq((size_t)(N * K));
    std::vector<float>  cref((size_t)(M * N)), c8((size_t)(M * N));
    for (int64_t x = 0; ingest_ok && x < E; x++) {
        const uint8_t * Ws = stack.data() + (size_t)x * eb;
        ingest_ok = rocket_moe_ingest_int8(Ws, GGML_TYPE_NVFP4, N, K, group, codes.data(), bsc.data());
        if (!ingest_ok) break;
        for (int64_t n = 0; n < N; n++) {
            ggml_get_type_traits(GGML_TYPE_NVFP4)->to_float(
                Ws + (size_t)n * ggml_row_size(GGML_TYPE_NVFP4, K), wf.data() + n * K, K);
            for (int64_t k = 0; k < K; k++)
                wq[(size_t)(n * K + k)] = (float)codes[(size_t)(n * K + k)] * bsc[(size_t)(n * nG + k / group)];
        }
        cos_w = fmin(cos_w, rocket_cosine_f32(wq.data(), wf.data(), wq.size()));

        rocket_quant_act_int8_grouped_rows([&](int64_t m) { return A.data() + m * K; }, qA.data(), M, K, group, asc.data());
        for (int64_t m = 0; m < M; m++)
            for (int64_t n = 0; n < N; n++) {
                float acc = 0.0f;
                for (int g = 0; g < nG; g++) {
                    int32_t part = 0;
                    for (int64_t k = (int64_t)g * group; k < (int64_t)(g + 1) * group; k++)
                        part += (int32_t)qA[(size_t)(m * K + k)] * (int32_t)codes[(size_t)(n * K + k)];
                    acc += asc[(size_t)(m * nG + g)] * bsc[(size_t)(n * nG + g)] * (float)part;
                }
                c8[(size_t)(m * N + n)] = acc;
                finite_c = finite_c && std::isfinite(acc);
            }
        rocket_cpu_matmul_slice(A.data(), Ws, GGML_TYPE_NVFP4, cref.data(), M, N, K);
        cos_c = fmin(cos_c, rocket_cosine_f32(c8.data(), cref.data(), c8.size()));
    }
    snprintf(what, sizeof what, "NVFP4 int8 ingest at group %d: weight cosine %.6f over %lld experts",
             group, cos_w, (long long)E);
    CHECK(ingest_ok && cos_w > 0.9999, what);
    // The activation's 40x outlier channel costs the other channels of its K-group their int8
    // resolution, which is what holds this cosine under the weight's; a scale or code applied to
    // the wrong group or channel reads far below the floor.
    snprintf(what, sizeof what, "the native route's int32-partial, fp32-combine arithmetic: finite, "
             "cosine %.6f against the f32 reference", cos_c);
    CHECK(ingest_ok && finite_c && cos_c > 0.998, what);

    // An all-zero slice keeps a zero exponent, and an F16 slice is scaled exactly too.
    {
        std::vector<ggml_fp16_t> z((size_t)(4 * 64), ggml_fp32_to_fp16(0.0f)), zo(z.size());
        int ez = 99;
        CHECK(rocket_weight_to_fp16_pow2(z.data(), GGML_TYPE_F16, 4, 64, zo.data(), &ez) && ez == 0
                  && memcmp(z.data(), zo.data(), z.size() * sizeof(ggml_fp16_t)) == 0,
              "an all-zero slice: exponent 0, zeros out");
        std::vector<ggml_fp16_t> h((size_t)(4 * 64)), ho(h.size());
        for (size_t i = 0; i < h.size(); i++) h[i] = ggml_fp32_to_fp16(rk_test_rand() * 3000.0f);
        int eh = 0;
        bool exact = rocket_weight_to_fp16_pow2(h.data(), GGML_TYPE_F16, 4, 64, ho.data(), &eh);
        for (size_t i = 0; exact && i < h.size(); i++) {
            const float want = ldexpf(ggml_fp16_to_fp32(h[i]), -eh);
            if (fabsf(want) >= ldexpf(1.0f, -14)) exact = ggml_fp16_to_fp32(ho[i]) == want;
        }
        CHECK(exact && eh == 12, "an F16 slice under 3000: exponent 12, every normal value exact");
    }
}

int main(void) {
    test_fadump();
    test_parser();
    test_weight_key();
    test_moe_ledger();
    test_init_budget();
    test_h60();
    test_convert_fanout();
    test_rotate_prev();
    test_fwht();
    test_row_converters();
    test_quant_weights();
    test_rk76_host();
    test_fa_rows();
    test_madvise_range();
    test_calmap_open();
    test_description();
    test_moe_scratch();
    test_act_memo();
    test_fp16_act_memo();
    test_fuse_rules();
    test_breaker();
    test_resident_decline_first();
    test_resident_floor();
    test_repacked_sources();
    test_moe_bucket();
    test_nvfp4_bf16();
    printf("%s\n", g_fails ? "FAIL" : "PASS");
    return g_fails ? 1 : 0;
}
