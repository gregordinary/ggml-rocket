# ggml-rocket: MoE and MLA models

Mixture-of-experts models compute their expert FFNs with `MUL_MAT_ID`. The backend's `MUL_MAT_ID`
handler groups the routed `(slot,token)` rows by expert and runs each active expert's
`[M_e,K]x[N,K]ᵀ` GEMM on the NPU, spread across its workers. `M_e` is the number of rows routed to
that expert. The handler then scatters the rows back into the output.

Each comparison names its baseline. The experts-on-CPU baseline is the backend with
`ROCKET_MOE=0`, which offloads the dense matmuls and leaves the experts on the CPU. The models
measured are gpt-oss-20b, DeepSeek-V2-Lite, Qwen3-30B-A3B and Inkling-2-Mini. Unless a Conditions
line says otherwise, a figure here was measured on the RK3588 with the NPU at ~816 MHz (the
600 MHz request). Its boot loader left [SPLL](README.md#terms) unprogrammed.

A figure dated 2026-11-24 was measured with SPLL programmed, CPU governor `performance`, 8 unpinned
threads and llama.cpp b11539, on the backend of that date. Every configuration ran with
`--repack 0`, so the CPU backend's expert kernels are unrepacked. It ran on an RK1 at 1028 MHz (the
900 MHz request), unless its Conditions line names a second RK1 at 927.5 MHz. Its ratio is the
steady state, with the one-time [ingest](README.md#terms) excluded.

A figure dated 2026-11-29 ran under the same conditions on the builds that
[MEASUREMENTS.md](MEASUREMENTS.md#the-series-of-2026-11-29-and-2026-11-30) lists, with 4 threads
pinned to the A76 cores (`taskset 0xf0 -t 4`). gpt-oss-20b and DeepSeek-V2-Lite ran on the RK1 at
1028 MHz, and Qwen3-30B-A3B on the second RK1.

**Not characterized:** with SPLL programmed, the figures dated before 2026-11-24. The three models
against a CPU backend alone, with its weight repack on, on the current backend.

A MoE model's architecture decides whether its experts offload. One model's ratio does not
transfer to another. The default needs no environment variable. Where the experts offload, add
`-b 2048 -ub 2048` and `ROCKET_N_THREADS=6`, as [Settings](#settings) explains.

## Results

With the default placement, the three models measured on the current backend prefill at 1.2-3.8x
the experts-on-CPU baseline:

| Model | Test | `-ub` | Experts on the CPU, t/s | Default, t/s | Speedup |
|---|---|---:|---:|---:|---:|
| gpt-oss-20b MXFP4 | `pp512` | 512 | 14.8 | 54.2-54.3 | 3.66-3.67x |
| gpt-oss-20b MXFP4 | `pp2048` | 2048 | 14.2 | 54.3-54.6 | 3.82-3.84x |
| DeepSeek-V2-Lite `Q4_K_M` | `pp512` | 512 | 28.1 | 59.9 | 2.13-2.14x |
| DeepSeek-V2-Lite `Q4_K_M` | `pp2048` | 2048 | 25.6 | 56.4-56.7 | 2.20-2.21x |
| Qwen3-30B-A3B `Q4_K_M` | `pp512` | 512 | 18.4 | 22.8-22.9 | 1.24x |
| Qwen3-30B-A3B `Q4_K_M` | `pp2048` | 2048 | 17.6 | 29.5-29.6 | 1.68x |

**Conditions:** `-b` at llama.cpp's default or 2048, with `-ub` as the table gives. 31 GiB boards
[HW sweep 2026-11-29].

### gpt-oss-20b

The default budget places 63 or 64 of gpt-oss-20b's 72 [expert stacks](README.md#terms) as resident
weights [HW sweep 2026-11-24], and the others stream. Streaming them measures 1.14x at `pp512` and
1.20-1.21x at `pp2048` and `-b 2048 -ub 2048`, over leaving them on the CPU [HW sweep 2026-11-29].

The gain of the resident codes depends on the micro-batch. At `-b 2048 -ub 2048` a 256 MB budget
prefills at 0.97x the default budget's rate with no resident expert, as
[Raising the budget](#raising-the-budget) shows.

### DeepSeek-V2-Lite

DeepSeek-V2-Lite combines Multi-head Latent Attention (MLA), with DK 192 and DV 128, with routed
experts. The backend claims a `FLASH_ATTN_EXT` whose DK and DV differ, so MLA attention offloads at
`n_kv` >= 1024 whenever the host runs flash attention (`-fa`). With the experts on the NPU at
`-b 2048 -ub 2048` and 928 MHz, `-fa on` prefills 1.04-1.05x as fast as `-fa off` at `pp2048`.
At `pp4096` it is 1.10-1.11x [HW sweep 2026-11-02]. Its output was not compared against the
CPU's on this model.

The backend also offloads the large MLA projections, the two always-on shared experts and `lm_head`
as ordinary `MUL_MAT` ops. The default budget places all 78 expert stacks and streams none.

At `-c 2048`, where `M_e` is 192, the routed experts on the NPU change perplexity by −0.12% ±
0.10% against `ROCKET_MOE=0` [HW sweep 2026-08-27]. That difference is within two standard
errors of zero. Against the CPU
backend the default measures −0.42%, which includes the dense offload's −0.30%. The absolute
perplexity, ~8.2, is meaningful because this is a base model.

### Qwen3-30B-A3B

Qwen3-30B-A3B routes 8 of 128 experts of 2048×768. The default budget places 80 of its 144 stacks,
bound by RAM [HW sweep 2026-11-24]. The other 64 stream from 512 tokens in a micro-batch. Streaming
them measures 1.13-1.17x at `pp512` and 1.27-1.28x at `pp2048` and `-b 2048 -ub 2048`, over leaving
them on the CPU. At `pp1024` and `-b 1024 -ub 1024` it measures 1.26x [HW sweep 2026-11-29].

`ROCKET_MOE=1` reserves nothing and streams every expert past the budget. With 66-68% of the
experts resident, it measures 1.34-1.38x the experts-on-CPU baseline at `pp512`. At `pp2048` and
`-b 2048 -ub 2048` it measures 1.71x [HW sweep 2026-11-29].

### Inkling-2-Mini

Inkling-2-Mini routes 8 of 128 experts, NVFP4 in 20 of its 24 layers and `Q8_0` in the other 4. It
holds 32 of its 48 stacks resident, bound by RAM, and ran the other 16 on the CPU. It prefills at
1.50-1.53x the experts-on-CPU baseline at `pp2048` and the default `-ub 512`. The ingest takes
26.5-27.1 s, which the offload repays after ~540-640 tokens of prefill [host-computed].

On llama.cpp builds from 2026-11-27 (`a3869501`) the NVFP4 stacks stay on the CPU. Those builds
attach each stack's scale to the matmul as an operand, which no route reads
([Precision declarations](API.md#precision-declarations)). Only the 8 `Q8_0` stacks offload there
[HW sweep 2026-11-30].

**Conditions:** `UD-Q4_K_XL`, llama.cpp `56eea9e4` (ggml 1.0.0), `ROCKET_QUANT_RESIDENT=auto`,
`taskset 0xf0 -t 4`, on the placement of 2026-11-24, which `ROCKET_MOE_STREAM_ROWS=0` selects
[HW sweep 2026-11-24].

**Not characterized:** the current default, which streams the other 16 stacks from 512 tokens in a
micro-batch, and NVFP4 experts on the streamed route.

## Settings

### Micro-batch size

Run a model whose experts offload at `-b 2048 -ub 2048`. A smaller micro-batch gives each expert
fewer rows: 64 at `-ub 512` against 256 at `-ub 2048` on gpt-oss-20b. The fixed cost of each
dispatch stays the same. On every model measured, the offload gains more over the experts-on-CPU
baseline at four times the rows. The dense quantized weights are also dequantized on every
micro-batch. At `pp2048` the default measures:

| Model | Default `-ub 512`, t/s | `-b 2048 -ub 2048`, t/s | Speedup |
|---|---:|---:|---:|
| gpt-oss-20b | 48.6-48.8 | 54.3-54.6 | 1.12x |
| DeepSeek-V2-Lite | 50.6-51.1 | 56.4-56.7 | 1.11-1.12x |

**Conditions:** the default budget [HW sweep 2026-11-29].

**Not characterized:** a micro-batch between 512 and 2048 tokens, beyond the one 1024-token point
on Qwen3-30B-A3B. Qwen3-30B-A3B and Inkling-2-Mini at `pp2048` and the default `-ub`.

Keep the default `-ub` for a model whose experts stay on the CPU. With Qwen3-30B-A3B's experts on
the CPU, `-ub 2048` measured 0.908x the default `-ub` [HW sweep 2026-08-30]. The pre-flight's
startup line says which stacks the backend placed.

### Worker count

Set `ROCKET_N_THREADS=6`. On the native-quant route six workers measure 1.022x the default five on
gpt-oss-20b at `pp2048`, and seven and eight measure no more. Each worker past six adds
oversubscription cost without adding speed. The gain does not come from placement. The same
stacks are placed at every count, because RAM binds before the
[IOVA window](README.md#terms) on this route ([The IOVA window](#the-iova-window)).

### The budget

`ROCKET_MOE_CACHE_MB` sets the memory that resident expert stacks can take. A stack past the budget
streams where its experts receive enough rows. The setting therefore decides how much of the model
is resident. The gain from that share depends on the model and the micro-batch, as
[Raising the budget](#raising-the-budget) gives. Lower it to free RAM on gpt-oss-20b at
`-b 2048 -ub 2048`, where the resident codes add 3% to prefill. Keep `auto` on DeepSeek-V2-Lite,
where each step of the budget raises prefill.

## Placement

### Expert routes

An expert reaches the NPU by one of two [routes](README.md#terms):

- The [native-quant](README.md#terms) route (`ROCKET_MOE_NATIVE`, on by default) converts a
  GGUF-quantized expert once into int8 codes held [resident](README.md#terms) in NPU buffers. Each
  call then quantizes only the activation, per `(row, K-group)`. It is the faster route, and takes
  the stacks the budget holds.
- The fp16 route dequantizes each expert weight to fp16 on the host every micro-batch. The default
  placement streams there the stacks the budget cannot hold. `ROCKET_MOE_NATIVE=0` selects it for
  every expert, with `ROCKET_MOE=1`. An F16 expert always takes it, because it has nothing to
  dequantize.

On DeepSeek-V2-Lite `Q4_K_M` at `pp512`, every expert streamed prefills at 40.7 t/s, 1.45x the
experts-on-CPU baseline's 28.1. All 78 stacks resident prefill at 60.2-60.4 t/s
[HW sweep 2026-11-29].

### The `ROCKET_MOE` setting

`ROCKET_MOE` selects which `MUL_MAT_ID` ops the backend [claims](README.md#terms). In every
state, a micro-batch below `ROCKET_MOE_MIN_TOKENS` (128 tokens) stays on the CPU, which keeps
decode and the shortest prompts there.

| `ROCKET_MOE` | Placement |
|---|---|
| unset (default) | On the RK3588, claims an expert op only where the offload is measured to be faster. The stack must be GGUF-quantized, and each expert's GEMM must meet both size minimums, `ROCKET_MOE_M_BUCKET` and `ROCKET_MOE_MIN_WORK`. A stack the [pre-flight](README.md#terms) reserves is resident, and any other streams from `ROCKET_MOE_STREAM_ROWS` rows an expert and stays on the CPU below that. |
| `1` | Claims every `MUL_MAT_ID` the handler can compute, reserving nothing and applying neither size minimum. Experts past the budget stream at any row count, and F16 stacks offload too. With few rows an expert, streaming is slower than the CPU: 0.63x at 12 rows on DeepSeek-V2-Lite. It is a comparison configuration. |
| `0` | The experts stay on the CPU, whatever the shape. |

The unit of placement is one expert stack. A model whose whole expert set does not fit still
offloads the stacks that do, and the backend ingests no stack in part. A stack the pre-flight
declines streams whole or stays on the CPU whole. On gpt-oss-20b and DeepSeek-V2-Lite the result is
above the experts-on-CPU baseline at every budget measured, 256 MB to the default.

A stack on the CPU costs no copy. The backend's buffer type is the CPU buffer type, so a CPU-placed
op beside an offloaded one is only a scheduler entry.

### Pre-flight

The pre-flight runs in `supports_op`, before the first ingest, because a stack's resident cost
follows from its tensor alone: `[K, N, n_expert]` and the GGUF source stride. It charges the stack
against RAM and against the IOVA window. Each worker has a 4 GB IOVA window, of which the
pre-flight budgets 3840 MB. A stack that does not fit either budget is not resident. The
reservation is process-wide and permanent, and whether the stack then streams is decided per
micro-batch.

The teardown report counts the experts exercised as resident or [streamed](README.md#terms). A
streamed share under the default is the stacks the pre-flight declined. Its
`resident budget reached` line names the budget that stopped it. Under `ROCKET_MOE=1`, a run below
80% resident also warns at teardown.

### Streamed stacks

`ROCKET_MOE_STREAM_ROWS` (32) sets the fewest rows an expert must receive before the default
streams a stack the budget cannot hold. The rows are `M_e = n_tokens · n_used / n_expert`, and the
size minimums still apply. A streamed expert costs a dequantization and a weight pack that do not
shrink with its rows. Its threshold is therefore a row count, where a resident expert's is the work
of its dispatch. With every expert streamed and none resident:

| Model | Rows an expert, `M_e` | Test | Streamed over the experts on the CPU |
|---|---:|---|---:|
| gpt-oss-20b | 16 | `pp128` | 0.96-0.97x |
| gpt-oss-20b | 32 | `pp256` | 1.64-1.65x |
| gpt-oss-20b | 64 | `pp512` | 2.48x |
| gpt-oss-20b | 256 | `pp2048`, `-ub 2048` | 3.71-3.72x |
| DeepSeek-V2-Lite | 12 | `pp128` | 0.63-0.64x |
| DeepSeek-V2-Lite | 24 | `pp256` | 0.97x |
| DeepSeek-V2-Lite | 48 | `pp512` | 1.45x |
| DeepSeek-V2-Lite | 192 | `pp2048`, `-ub 2048` | 1.42x |
| Qwen3-30B-A3B | 32 | `pp512` | 1.19-1.20x |
| Qwen3-30B-A3B | 128 | `pp2048`, `-ub 2048` | 1.55-1.56x |

**Conditions:** prefill with `ROCKET_MOE=1 ROCKET_MOE_NATIVE=0` over the experts-on-CPU baseline,
at `-ub 512` unless the row names another. At `pp128` the dense matmuls ran on the CPU in both
configurations [HW sweep 2026-11-29].

The streamed experts pass the CPU between 16 and 32 rows on gpt-oss-20b and between 24 and 48 on
DeepSeek-V2-Lite. The default of 32 is above the first crossing and inside the second bracket,
where the table below measures 1.13x. Qwen3-30B-A3B was measured from 32 rows up.

A lower value is faster on gpt-oss-20b. At `pp192` its experts receive 24 rows, and a 9800 MB
budget with `ROCKET_MOE_STREAM_ROWS=24` measures 1.40x the default [HW sweep 2026-11-29]. The
default stays 32 because 24 rows measure 0.99-1.00x on DeepSeek-V2-Lite.

With part of a model resident, streaming the rest measures this over leaving it on the CPU
(`ROCKET_MOE_STREAM_ROWS=0`):

| Model | Budget, MB | `M_e` | Test | Stream rows 0, t/s | Default, t/s | Speedup |
|---|---:|---:|---|---:|---:|---:|
| gpt-oss-20b | 9800 | 32 | `pp256` | 19.6 | 31.6-31.7 | 1.62x |
| gpt-oss-20b | 9800 | 64 | `pp512` | 20.2 | 42.9-43.0 | 2.13x |
| gpt-oss-20b | 9800 | 256 | `pp2048`, `-ub 2048` | 19.4 | 54.2 | 2.79-2.80x |
| DeepSeek-V2-Lite | 7200 | 32 | `pp344` | 32.7 | 37.1 | 1.13x |
| DeepSeek-V2-Lite | 7200 | 48 | `pp512` | 33.9 | 46.4-46.5 | 1.37x |
| DeepSeek-V2-Lite | 7200 | 192 | `pp2048`, `-ub 2048` | 30.9-31.0 | 40.8-40.9 | 1.32x |
| Qwen3-30B-A3B | `auto` | 32 | `pp512` | 19.6-20.3 | 22.8-22.9 | 1.13-1.17x |
| Qwen3-30B-A3B | `auto` | 128 | `pp2048`, `-ub 2048` | 23.3 | 29.6-29.9 | 1.27-1.28x |

**Conditions:** `-ub 512` unless the row names another. The 9800 MB and 7200 MB budgets hold about
a third of each model's stacks [host-computed]. Qwen3-30B-A3B's `auto` holds 80 of 144, and its
`pp2048` row is one pass [HW sweep 2026-11-29].

The streamed route's perplexity against the experts-on-CPU baseline:

| Model | Placement | Perplexity change |
|---|---|---:|
| DeepSeek-V2-Lite | Every expert resident | +0.02% |
| DeepSeek-V2-Lite | Every expert streamed | +0.00% |
| Qwen3-30B-A3B | 57% of the dispatched experts resident, the others on the CPU | +0.40% |
| Qwen3-30B-A3B | 57% resident, the others streamed | +0.66% |
| gpt-oss-20b | 90% resident, the others streamed | +3.0% |
| gpt-oss-20b | Every expert streamed | +1.8% |

**Conditions:** `llama-perplexity` over three 2048-token chunks of wikitext-2 at `-b 2048 -ub 2048`
[HW sweep 2026-11-29]. Wikitext is a poor measure for gpt-oss-20b, a reasoning model whose absolute
perplexity is ~1000 on it.

### Size minimums

Residency alone does not make the offload faster. The rows an expert receives,
`M_e = n_tokens · n_used / n_expert`, depend on the architecture's routing, and the work of its
GEMM depends on the expert's shape as well. The default placement claims an expert op only where it
meets three minimums, and a stack that streams meets the row threshold above as well:

- The token minimum, `ROCKET_MOE_MIN_TOKENS` (128 tokens in the micro-batch). It applies under
  every `ROCKET_MOE` value, and it decides which prompt takes the ingest, as
  [Expert ingest](#expert-ingest) describes.
- The bucket minimum, `ROCKET_MOE_M_BUCKET` (16 rows). The backend rounds `M_e` up onto a ladder
  of buckets, 16, 24, 32, 48, 64 and on, and computes the pad rows in full.
- The [work per dispatch](README.md#terms), `ROCKET_MOE_MIN_WORK` (30 million MACs). Each
  dispatch has a fixed cost in gather, activation quantization, submit, fence and scatter. The
  point where the offload gains is therefore a threshold on the work it does.

The architecture decides which minimum binds:

| Model | Experts routed | Expert GEMM, `K`×`N` | Minimum that binds | Resident stack offloads from, tokens in a micro-batch | Declined stack streams from, tokens |
|---|---|---|---|---:|---:|
| gpt-oss-20b | 4 of 32 | 2880×2880 | Token and bucket, together | 128 | 256 |
| DeepSeek-V2-Lite | 6 of 64 | 2048×1408 | Bucket | 171 | 342 |
| Inkling-2-Mini | 8 of 128 | 2304×2304 and 1152×2304 | Bucket | 256 | 512 |
| Qwen3-30B-A3B | 8 of 128 | 2048×768 | Work | 320 | 512 |

The row count alone cannot separate the architectures, because their expert GEMMs differ in size.
The work per dispatch does:

| Work per dispatch, million MACs | DeepSeek-V2-Lite | gpt-oss-20b | Qwen3-30B-A3B |
|---|---|---|---|
| 17 | 1.01x (`M_e` 6) | n/a | n/a |
| 25 | n/a | n/a | 1.05x (`M_e` 16) |
| 33-35 | 1.19x (`M_e` 12) | 1.16x (`M_e` 4) | n/a |
| 50 | n/a | n/a | 1.15x (`M_e` 32) |
| 66-69 | 1.27x (`M_e` 24) | 1.36x (`M_e` 8) | n/a |
| 133-138 | 1.52x (`M_e` 48) | 1.68x (`M_e` 16) | n/a |
| 201-208 | 1.77x (`M_e` 72) | n/a | 1.22x (`M_e` 128) |
| 531-554 | 1.71x (`M_e` 192) | 2.55x (`M_e` 64) | n/a |

**Conditions:** offloaded experts against the experts-on-CPU baseline, every placed stack whole and
resident, the others on the CPU [HW sweep 2026-11-24]. DeepSeek-V2-Lite and gpt-oss-20b ran
`-b 2048 -ub 2048` with a prompt of one micro-batch, with the minimums lowered so that every point
offloads. Qwen3-30B-A3B ran `pp2048` on the second RK1, with 80 of its 144 stacks placed and `-ub`
setting `M_e`. Both configurations of that backend dequantize the dense weights more slowly than
the current one does.

**Not characterized:** the whole map on the current backend. gpt-oss-20b measures 2.78x there at
`M_e` 32 and 3.21-3.22x at 64. DeepSeek-V2-Lite measures 1.77-1.78x at 24, 2.15x at 48 and 2.20x at
192 [HW sweep 2026-11-29].

At 16 rows an expert, gpt-oss-20b measures 1.68x and Qwen3-30B-A3B 1.05x. The offload passes 1.15x
at 4 rows or fewer on gpt-oss-20b and at 16-32 rows on Qwen3-30B-A3B. No row minimum therefore
serves all three. In work per dispatch the same crossings fall at 33 million MACs or fewer on
gpt-oss-20b, 17-35 on DeepSeek-V2-Lite and 25-50 on Qwen3-30B-A3B. The ratio at one work per
dispatch still depends on the CPU kernel the offload replaces and on residency. At 531-554 million MACs, gpt-oss-20b's MXFP4 experts measure 2.55x and
DeepSeek-V2-Lite's `Q4_K` experts 1.71x.

**Not characterized:** Qwen3-30B-A3B at 320-511 tokens in a micro-batch, 31-49 million MACs,
which the default claims.

The work minimum sits above the point where the offload first gains, because the backend runs the
one-time [ingest](README.md#terms) only for a claimed op. An offload `r` times as fast as the
baseline saves `1 − 1/r` of prefill time. It repays the ingest only after enough prefill at its
micro-batch size:

| Model | `-ub` | Work per dispatch, million MACs | Prefill against the experts-on-CPU baseline | Ingest, s | Prefill to repay the ingest, tokens |
|---|---:|---:|---:|---:|---:|
| Qwen3-30B-A3B | 256 | 25 | 1.04-1.06x | 24.6-25.5 | ~9400 |
| Qwen3-30B-A3B | 512 | 50 | 1.14-1.16x | 24.7-24.8 | ~3400 |
| DeepSeek-V2-Lite | 512 | 138 | 1.48x | 15.0 | ~1100 |
| gpt-oss-20b | 256 | 265 | 2.14-2.18x | 19.7-19.8 | ~520 |

**Conditions:** `pp2048` on the second RK1, with the placement the current minimums give, and
`ROCKET_MOE_MIN_WORK=24` for the first row [HW sweep 2026-11-24]. Each prefill count is the ingest
divided by the time the offload saves per prompt token [host-computed].

The default of 30 million MACs claims every configuration that repays its ingest within ~3400
tokens. It declines Qwen3-30B-A3B at 256-319 tokens in a micro-batch, which needs ~9400.
`ROCKET_MOE_MIN_WORK=24` claims that configuration as well. The next configurations measured above
it, gpt-oss-20b and DeepSeek-V2-Lite at 33-35 million MACs, repay the ingest in ~1500-2000 tokens
[host-computed].

The ladder steps twice per octave, so padding is at most ~33% of `M_e` and ~15% on average. An
expert's rows never exceed the micro-batch, so at the default bucket minimum `-ub 512` reaches 11
buckets and `-ub 2048` reaches 15. `librocketnpu` keeps scratch for 32 `(M,K,N,group)` shapes per
context and reallocates the least recently used one past that. A model whose experts have two
shapes, `ffn_gate_exps` and `ffn_up_exps` against `ffn_down_exps`, therefore uses at most 22 at
`-ub 512` and 30 at `-ub 2048`.

The backend logs `[moe-int8] 33 distinct (M,K,N) scratch slots` once, when the experts reach a
33rd shape and the library starts to reallocate. With `ROCKET_INT8_RESIDENT=1` the dense int8
weights share the table, and the warning comes at the 28th shape instead. If it prints, raise
`ROCKET_MOE_M_BUCKET` to 64, which drops the four lowest buckets. On Qwen3-30B-A3B and
Inkling-2-Mini at `-ub 2048`, some expert receives more than 1536 of a micro-batch's 2048 rows.
Both models therefore pass 28 shapes and stay within 32 [HW sweep 2026-11-24].

## The expert budget

`ROCKET_MOE_CACHE_MB` sets the budget in MB that the pre-flight and the ingest both charge. `0` is
unlimited. The default, `auto`, is `MemAvailable` minus a flat 6 GiB reserve. Unlike the dense
residency routes, whose reserve is `max(6 GiB, 30% of RAM)`, it has no proportional term. It
therefore withholds 19% of 32 GB, 37.5% of 16 GB and 75% of 8 GB. At 8 GB, `auto` effectively disables the
route [expected].

> [!NOTE]
> `ROCKET_MOE_CACHE_MB` bounds the admission charge, not the RAM the experts occupy. A value that
> suits one quantization or one board does not transfer to another by RAM arithmetic alone.

### Charge factor

Per expert, the admission charge is `N·K` bytes of int8 codes, `N·(K/group)·4` bytes of scales,
and the expert's GGUF source stride. The source bytes are in the charge because the GGUF stays
mapped: MoE decode reads the active experts from it on the CPU every token. A budget therefore
holds less resident code than it names, by the charge factor `1 + 4/group +
source_bits_per_weight/8`.

For Qwen3-30B-A3B `Q4_K_M` (4.87 bits per weight, `K`=2048, group 512) the factor is 1.617. For
the same placement it is about 2.07 for a `Q8_0` MoE and 1.54 for `IQ4_XS` [expected].

When the budget stops admission, the pre-flight logs
`resident budget reached after N expert stacks (XMB RAM of which SMB is GGUF source, YMB IOVA)`.
Under the default charge, `X/Y` is the charge factor as the run applied it. It is 1.610 on
Qwen3-30B-A3B and 1.521 on gpt-oss-20b MXFP4, against 1.617 and 1.538 derived. The formula sizes a
budget to within ~1% before a run.

### Raising the budget

On gpt-oss-20b at `-b 2048 -ub 2048`, where an expert receives 256 rows, the resident share hardly
matters. At the default `-ub`, and on DeepSeek-V2-Lite at both, each step of the budget raises
prefill:

| Model | Budget, MB | `pp512`, default `-ub`, t/s | `pp2048`, default `-ub`, t/s | `pp2048`, `-b 2048 -ub 2048`, t/s |
|---|---:|---:|---:|---:|
| gpt-oss-20b | 256 | 36.2-36.3 | 33.4 | 52.7-52.8 |
| gpt-oss-20b | 4900 | 39.8-40.0 | 36.5-36.6 | 53.2-53.8 |
| gpt-oss-20b | 9800 | 44.1-44.2 | 40.1 | 54.2-54.4 |
| gpt-oss-20b | 14700 | 46.8-47.0 | 42.6-42.7 | 54.7 |
| gpt-oss-20b | `auto` (~24.9 GB) | 54.2-54.3 | 48.6-48.8 | 54.3-54.6 |
| DeepSeek-V2-Lite | 256 | 40.0-40.1 | 35.7 | 36.2-36.3 |
| DeepSeek-V2-Lite | 3600 | 42.6-42.7 | 37.5-37.8 | 38.2-38.4 |
| DeepSeek-V2-Lite | 7200 | 45.4 | 39.5-39.6 | 40.9-41.1 |
| DeepSeek-V2-Lite | 10800 | 47.6-47.7 | 41.6-41.7 | 44.0 |
| DeepSeek-V2-Lite | `auto` (~25.0 GB) | 59.9 | 50.6-51.1 | 56.4-56.7 |

**Conditions:** 31 GiB boards [HW sweep 2026-11-29]. `auto` places 63 or 64 of gpt-oss-20b's 72
stacks and all 78 of DeepSeek-V2-Lite's.

A 256 MB budget holds no stack. At `-b 2048 -ub 2048` on gpt-oss-20b it prefills at 0.97x the
default budget's rate, 3.71x the experts-on-CPU baseline. It needs no ingest and none of the ~15 GB
of resident codes. Use it where the board's RAM is needed for something else. The same budget
measures 0.68-0.69x the default's rate at the default `-ub`, and 0.64-0.71x on DeepSeek-V2-Lite.

> [!CAUTION]
> `ROCKET_MOE_CACHE_MB=0` removes the budget. To hold no stack, name a budget smaller than one
> stack's charge, such as 256.

A resident stack costs an ingest that its gain over streaming repays. On gpt-oss-20b that is ~2000
tokens of prefill at the default `-ub` and ~32000 at `-ub 2048`. On DeepSeek-V2-Lite it is ~1800
and ~1500 tokens [host-computed].

### An expert GGUF large against RAM

`auto` can overcommit a model whose expert GGUF is large against RAM. The default charge omits the
GGUF source of the stacks that are not resident. The host reads those experts from the same
mapping, so the working set outgrows RAM before the budget shows it. Size the budget for such a
model through the charge factor:

    budget_MB ~ (1 + source_bits_per_weight/8) * (MemTotal − whole expert GGUF − runtime headroom)

On the 31 GiB board with Qwen3-30B-A3B, whose experts hold 29 of its 30.5 B parameters in a 17.28
GiB GGUF, that is `1.610 × (31.7 − 17.3 − 1.2 GB)` = 21.3 GB. The headroom term is chosen to match
a plateau measured on an earlier build, at 18000-21000 MB [HW sweep 2026-08-28].

On the current backend, `auto` places 80 stacks there and the rest stream. It measures 1.24x the
experts-on-CPU baseline at `pp512` and 1.68x at `pp2048` and `-b 2048 -ub 2048`
[HW sweep 2026-11-29].

**Not characterized:** the budgets other than `auto` on Qwen3-30B-A3B under the current placement,
and so whether `auto` still sits past the plateau. CPU decode after a MoE prefill whose resident
codes and mapped GGUF do not both fit.

### Charging the whole mapping

`ROCKET_MOE_CHARGE_ALL_SOURCE=1` charges the whole mapped weight buffer once, up front, and leaves
only the codes and scales in each stack's charge. The pre-flight then also counts the source of the
stacks it declines. On the 31 GiB board it places about 46 Qwen3-30B-A3B stacks against the
default's 80. On gpt-oss-20b it places about 58 of the 63 that `auto` places [expected]. The stacks
it leaves out stream. `test-rocket-placement` checks the contrast: at one budget over four stacks
in one buffer, the default admits 3 and the variable 2.

### The budget across processes

`auto` is resolved once per process, at the first `supports_op` or backend initialization, and
then frozen. It still varies between processes. On one board, the same DeepSeek-V2-Lite run saw
24.6 GB early and 20.7 GB after hours of multi-GB allocation churn. Those budgets admit all 78 of
its expert stacks and 70 of them. A long-lived server that builds a fresh `llama_context`
late in its life can therefore place fewer stacks than at startup, with no warning. The teardown
line from `ggml_backend_rocket_moe_stats` is the only place the difference shows.

To make placement reproducible, pin `ROCKET_MOE_CACHE_MB` to a value the board can hold, or drop
the page cache, as root, before the run:

```sh
echo 3 > /proc/sys/vm/drop_caches
```

### Several live backends

Each live backend holds its own resident copy of a placed stack, and the pre-flight charges each
copy against the same budget. Placement is decided once per process. A stack is identified by a
sampled fingerprint of its bytes, so two models with the same tensor names are two stacks. The
GGUF source is charged once per stack, because both backends read one mapping. A copy that does
not fit is refused, and that backend dequantizes the stack to fp16 on every call, correctly and
more slowly. A freed backend releases its copies after its resident buffers.

## The native-quant route

The native-quant route's speed comes from removing the per-micro-batch dequantization and weight
pack, not from int8 arithmetic. Its int32 output reads back at 8 bytes per element, more than the
equivalent fp16 GEMM moves. The route is therefore at most as fast as a resident fp16 expert.

The route applies a scale per K-group. The NPU contracts the whole of `K` at its output stage, and
the backend has no on-device integer [K-accumulation](README.md#terms). The integer partials
therefore leave the chip at every K-tile boundary. The backend keeps each K-tile inside one quant group and
applies the group's scale in the readback loop, at no added cost. `ROCKET_MOE_GROUP=0` picks the
largest group that fits the [CBUF](README.md#terms) as one K-tile: 576 for gpt-oss-20b's `K`=2880.

MXFP4 converts to int8 exactly. Its codebook reaches only ±12, and its E8M0 block scale is an
exact power of two. Merging a K-group's 32-element blocks onto one exponent is therefore an
integer shift. Every other quantized type is dequantized once and requantized. `test-rocket-moe` checks
the route against the CPU backend with outlier-channel activations at cosine 0.9999 for MXFP4,
`Q4_K` and `Q8_0`.

Residency is admission-only: a converted expert stays resident, and the backend evicts nothing.
`ggml_backend_rocket_moe_stats` reports the resident and streamed counts, and the backend logs
them at teardown.

### Expert ingest

The backend converts and packs the experts once per `llama_context`, lazily. Each expert converts
on the first micro-batch that routes to it, so the first prompt the backend offloads takes most of
the ingest:

| Model | Experts | Conversion to int8, s | NPU buffer pack, s | Total, s | Per expert, ms |
|---|---:|---:|---:|---:|---:|
| DeepSeek-V2-Lite | 4746-4782 | 4.6-5.0 | 9.4-10.1 | 14.0-15.1 | 2.9-3.2 |
| gpt-oss-20b | 1668-1741 | 9.4-10.0 | 8.7-9.1 | 18.1-19.1 | 10.8-11.0 |
| Qwen3-30B-A3B | 9027 | 11.5-12.8 | 12.3-12.8 | 24.1-25.5 | 2.7-2.8 |

**Conditions:** `-b 2048 -ub 2048`, `pp512` to `pp2048` [HW sweep 2026-11-24]. Qwen3-30B-A3B on
the second RK1 at `pp2048`, with 80 of its 144 stacks placed.

The total grows with the experts the prompts route to, and the pack's time with the bytes held
resident. With `ROCKET_LOG_STDERR=1`, the backend prints an `[moe-int8] ingesting experts` line
every 256 experts, so the ingest does not look like a hang.

`ROCKET_MOE_MIN_TOKENS` decides which prompt takes the ingest. At the default of 128 tokens, a
first prompt of 128-511 tokens offloads wherever the other minimums admit its micro-batch. That
prompt then takes most of the ingest, which is 14-27 s in full on the four models measured.

The default lets those prompts offload their experts. To keep the ingest off a short first prompt,
set `ROCKET_MOE_MIN_TOKENS=512` in place of the default. Every micro-batch under 512 tokens then
runs its experts on the CPU, which includes every run at a smaller `-ub`. Decode stays on the CPU
either way.

`llama-bench` builds a fresh `llama_context` for each test row, so it runs the ingest once per row,
and its prefill figure includes part of it. Its warm-up ingests every expert it routes to, and an
expert first routed in a timed repetition ingests inside that repetition. Compare MoE figures only
between runs whose ingest costs the same, or read the third and later repetitions. A long-running
host such as `llama-cli` or `llama-server` runs the ingest once.

### The IOVA window

Each worker's file descriptor has its own IOVA window, and the pre-flight charges each stack
`codes + scales + source` against RAM and `codes` alone against the window,
`ROCKET_N_THREADS x 3840 MB`. The window binds first only where `RAM budget / IOVA budget` exceeds
the charge factor. On gpt-oss-20b MXFP4 that ratio is 1.28 at five workers, against a factor of
1.538, so RAM binds, and more workers place no more stacks. At five workers the window binds only
with `MemAvailable` above 35.7 GB.

On this route, read the pre-flight's line, and raise `ROCKET_MOE_CACHE_MB` to place more stacks.
The F16 residency route behaves differently: its window can bind, and
[TUNING.md](TUNING.md#f16-weights) gives its worker count.
