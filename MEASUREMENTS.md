# ggml-rocket: measurement record

This record states how the figures in the other documents were measured. It gives the comparison
method, the run and pass counts and the spread, and the figures a later measurement replaced. Each section follows the document it serves.

## Method

A comparison between two configurations on the RK1 runs interleaved passes with the
configuration order rotated, and pairs each ratio within a pass. The board's memory state moves a
single process by up to 8-13%, so one process per configuration does not settle a sign. A memory
reset (`drop_caches` and `compact_memory`) precedes each timed configuration. "Three
rotated passes" below means that protocol with three passes.

The CPU governor is pinned to `performance` unless a figure says `ondemand`. An offloading
process blocks with its threads off the run queue. An unpinned governor then parks the big cores
and biases a comparison against the NPU.

Every RK3588 figure dated before 2026-11-21 ran behind a U-Boot whose SPL left SPLL unprogrammed,
which halves the NPU's DDR read rate. The series of 2026-11-21 and 2026-11-22 ran with SPLL
programmed, on kernel 7.3.3 with `rocket` 1.3.0 and the backend built from the repository's
2026-11-11 state. Its LLM figures ran on llama.cpp b11539 and its speech figures on whisper.cpp
v1.9.5. The figures that check the defaults of 2026-11-22 ran a build of the backend with those
defaults, and name it as the backend of 2026-11-22.

Two RK1 boards ran the series. The first runs the 900 MHz request at 927.5 MHz and ran most of the
earlier figures. The second runs it at 1028 MHz. Every process of the series completed, and the
kernel log showed no job timeout or IOMMU warning.

### The series of 2026-11-29 and 2026-11-30

The figures dated 2026-11-29 and 2026-11-30 re-measured the quantized and MoE prefill, the offload
threshold of a quantized weight and the attention threads. Both RK1 boards ran it, as root, with
SPLL programmed and the CPU governor at `performance`. The host was llama.cpp b11539 and
whisper.cpp v1.9.5. Every process followed a `drop_caches` and a `compact_memory`, and the kernel
log showed no job timeout or IOMMU warning in the whole series.

`llama-bench` ran with `-n 0`, `taskset 0xf0 -t 4` and `--repack 0` on the NPU configurations. The
CPU baselines of the crossovers ran the CPU backend alone, repacked on 4 pinned and on 8 unpinned
threads, and un-repacked on 4 pinned. A figure is the mean of a process's repetitions after the
first, or its one repetition at `-r 1`. Ratios pair two configurations within a pass, and the
configuration order was rotated or reversed between passes.

| Board | Models |
|---|---|
| The RK1 at 1028 MHz | Qwen3.5-0.8B, SmolVLM2-2.2B, Ministral-3-3B, Phi-4-mini, Ministral-3-8B and Phi-4 for the micro-batch and residency figures, the crossover of Phi-4-mini, the attention pairs on Llama-3.2-3B, and gpt-oss-20b and DeepSeek-V2-Lite |
| The RK1 at 927.5 MHz | Llama-3.2-3B, Qwen3.5-9B, Gemma-4-12B and Qwen3.6-27B for the micro-batch and residency figures, the other six crossovers, the tail lengths, Qwen3-30B-A3B, and the Whisper figures |

Five builds of the backend ran it, in this order:

| Build | What it differs in | What it ran |
|---|---|---|
| The backend of 2026-11-24 | The baseline: the scalar dequantization, a 256-row threshold, with the library of its date | The streamed `pp512` baseline of every model in the micro-batch table |
| The first build | The NEON dequantization and today's library. A 256-row threshold, and declined MoE stacks on the CPU | The crossovers, the micro-batch and residency figures, the attention pairs, the MoE comparison of all-resident, all-streamed and half-budget placements |
| The second build | The 48 and 96-row thresholds, and declined MoE stacks streaming from 48 rows | The tail lengths, the MoE budgets and stream thresholds, the MoE perplexities |
| The third build | The current defaults, and `auto` holds the mapped GGUF | DeepSeek-V2-Lite at 344 and 384 tokens, the Whisper figures, the Gemma `Q8_0` decode, the check of the 48-row default |
| The fifth build | A declined weight is not dequantized | The `auto` rows of Phi-4, Gemma-4-12B and Qwen3.6-27B |

Where every weight of a model fits, the first build and the fifth one place the same weights
under `auto`, and their streamed rates agree. Those models' rows hold. The partly resident models'
first `auto` rows were measured on the first build, whose declined weights dequantized twice, and
the fifth build's rows replace them. A second variant of the fifth build kept the reserve
alone as its minimum. It gives the reserve-alone column of the decode and prefill table, and the
combined `auto` with `-b 2048 -ub 2048` rows of Gemma-4-12B and Phi-4.

Qwen3.6-27B's and Gemma-4-12B's `auto` rows on the fifth build are one pass of one repetition.
[Shared resident groups and direct outputs](#shared-resident-groups-and-direct-outputs) replaces the
residency table's `pp512` and `pp2048` figures.
The other rows of the residency and micro-batch tables are three passes, except Qwen3.6-27B's
streamed and `-ub 2048` rows, which are two. Repetitions were 1-3 a process.

### Shared resident groups and direct outputs

These figures compare the backend and the library before and after three changes to the host's work
around a matmul. Resident groups cover quantized weights, and F16 weights at `K` 2048 and below. The
fp16 routes convert a shared activation once. The driver writes each scaled result into its
destination. The library's changes are in the same pairs:

- One cache sync a job for an output buffer
- Four rows a cube line in the scatters
- Vector readbacks for int8, int4 and bf16
- `-O3`

The protocol is the one above, on the RK1 at 927.5 MHz and llama.cpp b11539.

| Route | Model | `pp512` | `pp2048` | Passes |
|---|---|---:|---:|---:|
| `Q4_K_M`, `auto` residency | Llama-3.2-3B | 1.131-1.133x | 1.142-1.144x | 2 |
| `Q4_K_M`, streamed | Llama-3.2-3B | 1.043-1.044x | 1.052-1.058x | 2 |
| F16, resident | Gemma-4-12B | 1.041-1.049x | Not measured | 2 |
| W4A4, resident | Gemma-4-12B | 1.501-1.591x | Not measured | 2 |
| `Q4_K_M`, MoE | DeepSeek-V2-Lite | 1.063-1.071x | Not measured | 2 |

The rows below ran the same changes with the library at `-O2`, which is level with `-O3` at `pp512`:

| Route | Model | `pp512` | `pp2048` | Passes |
|---|---|---:|---:|---:|
| `Q4_K_M`, `auto` residency | Ministral-3-3B | 1.098-1.102x | 1.105-1.115x | 3 |
| `Q4_K_M`, `auto` residency | Qwen3.5-9B | 1.077-1.085x | 1.065-1.097x | 2 |
| `Q4_K_M`, `auto` residency | Qwen3.5-0.8B | 1.014-1.044x | 0.973-1.048x | 3 |
| `Q4_K_M`, streamed | Qwen3.5-9B | 1.018-1.045x | Not measured | 2 |
| `Q4_K_M`, streamed | Qwen3.5-0.8B | 0.991-1.137x | 0.997-1.014x | 3 |
| F16, streamed | Llama-3.2-3B | 1.037-1.041x | Not measured | 3 |
| F16, resident by default | Qwen3.5-0.8B | 0.925-1.049x | 0.991-1.067x | 3 |
| W8A8, resident | Llama-3.2-3B | 1.043-1.048x | Not measured | 3 |
| W4A4, resident | Llama-3.2-3B | 1.739-1.771x | Not measured | 3 |
| bf16 | Llama-3.2-3B | 1.041-1.044x | Not measured | 3 |
| MXFP4, MoE | gpt-oss-20b | 1.045-1.046x | Not measured | 2 |

The 0.8B model's pairs spread more than the changes move them. The whisper-small pairs are five,
over a 176 s recording. The F16 encoder runs at 1.075-1.093x and the `Q8_0` one at 1.032-1.037x.
All 20 processes gave the same transcript. On the MoE rows, the fan-out of the per-expert passes
alone is 1.027x on DeepSeek-V2-Lite and 1.023x on gpt-oss-20b.

A second series measured the residency table and the budgets on the final build alone, on both RK1
boards. Streamed, `auto`, `auto` with `ROCKET_NO_FUSE=1` and the budgets rotated in each pass. The
models up to 4 B ran three passes, the 8-14 B models two, and Qwen3.6-27B and the Gemma `Q8_0` one.
The partly resident models also ran the earlier build under `auto`:

| Comparison under `auto` | Model | `pp512` | `pp2048` |
|---|---|---:|---:|
| Fused over `ROCKET_NO_FUSE=1` | Llama-3.2-3B | 1.062-1.068x | 1.064-1.068x |
| Fused over `ROCKET_NO_FUSE=1` | Ministral-3-3B | 1.052-1.055x | 1.043-1.044x |
| Fused over `ROCKET_NO_FUSE=1` | Ministral-3-8B | 1.037-1.040x | 1.026-1.045x |
| Fused over `ROCKET_NO_FUSE=1` | Phi-4-mini | 0.998-1.001x | 0.998-1.004x |
| Fused over `ROCKET_NO_FUSE=1` | Qwen3.5-9B | 0.986-0.992x | 0.980-1.017x |
| Final over earlier build | Gemma-4-12B `Q4_K_M` | 1.001-1.059x | 1.054-1.064x |
| Final over earlier build | Gemma-4-12B `Q8_0` | 1.043x | Not measured |
| Final over earlier build | Phi-4 (14B) | 1.058-1.071x | 1.068-1.072x |
| Final over earlier build | Qwen3.6-27B | 1.031x | Not measured |

The RAM figures come from the same build. A sampler read `MemAvailable` every 0.5 s through one
`pp512` process, after a memory reset. `auto` took its lowest value 5.8 GiB further down than the
streamed process on Llama-3.2-3B, 6.0 on Ministral-3-3B, 13.6 on Qwen3.5-9B and 1.1 on Qwen3.5-0.8B. A
2600 MB budget on Llama-3.2-3B took it 3.1 GiB down.

Perplexity is the same to every printed digit before and after, on 4 to 8 chunks of 1024 tokens of
wikitext. The eight cases are:

- Llama-3.2-3B `Q4_K_M`, streamed and resident
- Qwen3.5-0.8B `Q4_K_M` resident, and F16
- Llama-3.2-3B W8A8 and W4A4
- DeepSeek-V2-Lite and gpt-oss-20b

## README

The F16 and decode tables, the interactive turn, and the language-model figures dated 2026-11-01 in
[MODELS.md](MODELS.md) are one measurement series on the RK1. It ran llama.cpp b11539 with the
backend built from the repository's 2026-10-29 state, the NPU at 928 MHz, SPLL unprogrammed and the
CPU governor at `performance`.

Each configuration of a GGUF ran in its own process from a memory reset. An NPU configuration first
ran a discarded warm-up process. `llama-bench` ran three repetitions on the NPU and one on the CPU.
The series made two passes, and the second reversed both the GGUF order and the configuration
order.

Each speedup is the mean of the two per-pass ratios. The two ratios of a table entry agree within
2% on 24 of the 27 entries, and within 5.6% on all of them. Every configuration completed.

The 3-12 B F16 configurations stream their weights. By default the F16 residency admits only a
weight with `K` <= 2048, and these models have none. SmolVLM2's F16 configuration holds 130 of its 142
weights resident under the default 2048 MB budget. The quantized Ministral-3-8B configurations
hold all 235 weights resident, and the Gemma-4-12B ones 298-310 of 325.

The series' quantized and MoE rows were replaced by the figures of 2026-11-29 and 2026-11-30. The
later backend dequantizes faster and streams the MoE stacks that the budget declines. The rows were
`pp2048` at `-b 2048 -ub 2048`, over the 8-thread CPU backend with its weight repack on:

| Model | GGUF | NPU, t/s | Speedup over the CPU |
|---|---|---:|---:|
| Phi-4 (14B) | `Q4_K_M` | 21.9 | 4.0x |
| Qwen3.6-27B | `Q4_K_M` | 11.5 | 3.8x |
| DeepSeek-V2-Lite | `Q4_K_M` | 43.4 | 1.83x |
| gpt-oss-20b | MXFP4 | 37.8 | 2.29x |

On the MoE rows the mean of the three repetitions agreed with the last repetition within 0.3%. The
one-time expert conversion therefore did not reach the timed repetitions. gpt-oss-20b placed 62 of
its 72 stacks. Gemma-4-12B under `ROCKET_QUANT_RESIDENT=auto`, at the default `-ub`, measured 26.45
t/s at `pp512` on `Q8_0` and 26.25 on `Q4_K_M`, 3.1x and 3.8x the CPU backend. Its weights were
92-95% resident, under a minimum of the reserve alone.

The Performance section's `Q4_K_M` rows are the `pp512` rows of the residency table. The CPU rates
beside them are one process per model with the repack on, two repetitions each. The MoE rows divide
the last build's budget figures by the first build's experts-on-CPU rates, both at
`-b 2048 -ub 2048`. The experts-on-CPU rate is the same on either build at those lengths, where the
quantized dense matmuls offload on both [expected].

The figures this series replaced were measured at ~816 MHz. The F16 rows were 2026-07 sessions
and the quantized ones 2026-09-29 on llama.cpp b11242. They gave 1.9-3.5x on the dense rows and
1.44-1.90x on the MoE rows. Their NPU rates were 0.45-0.69x this series' on the F16 rows and
0.76-0.83x on the quantized ones. The CPU rates the old ratios imply are within about 4% of this
series'. The series does not decompose the NPU's rise among the clock, CBUF weight streaming, the
host-cost cuts and the governor.

The decode column was 8-thread decode before. On b11539 the 8-thread CPU backend decodes slower
than 4 threads on the A76 cores on every GGUF measured. The column reports the 4-thread rate:

| GGUF | 8 threads, t/s | 4 threads on the A76s, t/s | Ratio |
|---|---:|---:|---:|
| SmolVLM2-2.2B `Q4_K_M` | 5.90 | 20.70 | 3.51x |
| Llama-3.2-3B `Q4_K_M` | 4.51 | 11.09 | 2.46x |
| Ministral-3-3B `Q4_K_M` | 5.02 | 10.47 | 2.08x |
| Phi-4-mini `Q4_K_M` | 4.15 | 8.77 | 2.11x |
| Ministral-3-8B F16 | 1.21 | 1.60 | 1.32x |
| Ministral-3-8B `Q8_0` | 1.97 | 3.01 | 1.53x |
| Ministral-3-8B `Q4_K_M` | 2.39 | 4.72 | 1.98x |
| Qwen3.5-9B `Q4_K_M` | 1.90 | 4.00 | 2.11x |
| Gemma-4-12B F16 | 0.80 | 1.07 | 1.33x |
| Gemma-4-12B `Q8_0` | 1.27 | 1.97 | 1.55x |
| Gemma-4-12B `Q4_K_M` | 1.50 | 3.05 | 2.03x |
| Phi-4 `Q4_K_M` | 1.70 | 2.74 | 1.62x |
| DeepSeek-V2-Lite `Q4_K_M` | 3.20 | 13.52 | 4.22x |
| gpt-oss-20b MXFP4 | 3.14 | 9.11 | 2.90x |
| Qwen3.6-27B `Q4_K_M` | 0.79 | 1.30 | 1.65x |

**Conditions:** `tg64`, three repetitions, the first pass only, each configuration from a memory
reset [HW sweep 2026-11-01]. The 4-thread configuration is `taskset 0xf0 -t 4`.

The F16 GGUFs gain least, which fits a decode near the memory-bandwidth bound at four threads.
Why eight threads lose 1.3-4.2x is not established here. The likely cause is that each decode
step waits on its A55 threads [hypothesis].

The interactive turns are computed from the series' rates, not timed as turns. The README's
turn they replaced was a 2026-07-01 session at ~816 MHz. It took 299 s, 96 s and 118 s to the
first token, and 445 s, 236 s and 170 s in total.

The 2026-11-01 MoE rows had replaced the 2026-09-29 build. The expert route after that build
measured 1.09-1.10x its NPU prefill on gpt-oss-20b at `pp512`: 24.90-25.23 t/s. On DeepSeek-V2-Lite
at `pp2048` it measured 1.09-1.14x: 32.69-32.83 t/s. Both were NPU only, at governor `ondemand`
[HW sweep 2026-10-09]. That route also halves DeepSeek-V2-Lite's one-time expert conversion.

The boot-loader figures in the README's Requirements are one RK1 at 1028 MHz under three boot
areas in sequence [HW sweep 2026-11-21]. A mainline U-Boot v2026.07 build that leaves SPLL
unprogrammed ran first and last, and Armbian's `2026.07_armbian` build, which programs it, ran
between. The two unprogrammed configurations agree within 2% on every row. Each configuration ran
two passes in rotated order, each process after a page-cache drop and a discarded warm-up process:

| Workload | SPLL programmed | SPLL unprogrammed | Ratio |
|---|---:|---:|---:|
| int8 weight read, 4×2048×4096, one task, one core | 0.796-0.802 ms | 1.578-1.586 ms | 1.98x |
| Llama-3.2-3B F16, `pp512`, fp16 route | 105.7-108.4 t/s | 97.8-101.4 t/s | 1.07-1.11x |
| Qwen3.5-9B F16, `pp512`, fp16 route | 40.1-40.5 t/s | 38.3-39.5 t/s | 1.01-1.05x |
| Qwen3.5-9B F16, `pp512`, rotated resident int8 | 45.0-45.9 t/s | 43.6-44.3 t/s | 1.02-1.05x |
| Whisper base encoder, 30 s window | 887-907 ms | 896-910 ms | 0.99-1.03x |
| Whisper small encoder, 30 s window | 2585-2593 ms | 2600-2625 ms | 1.00-1.02x |
| Llama-3.2-3B F16, `pp512`, CPU only | 20.7 t/s | 20.5-20.7 t/s | 1.00-1.01x |

**Conditions:** kernel 7.3.3, `rocket` 1.3.0, CPU governor `performance`, DDR at 2112 MHz.
`llama-bench -p 512 -t 8` unpinned on llama.cpp b11539, and `whisper-bench` on 4 threads on
whisper.cpp v1.9.5.

The decode comparison divides weight bytes by time. At M 4, three processes drive the NPU's three
cores to 30.0-30.2 GB/s at fp16 and 27.5-29.3 GB/s at int8. The NPU rates were measured on the RK1
at 1028 MHz with SPLL programmed [HW sweep 2026-11-21]. The CPU decoder's `tg64` rates of
2026-11-01 at `taskset 0xf0 -t 4` on llama.cpp b11539 imply ~22-27 GB/s on the four A76 cores
[host-computed].

The clock figure is fp16 `512×3840×4096` on one core with SPLL programmed: 37.55-37.58 ms at
471.9 MHz, 22.89-23.74 ms at 905.0 MHz and 18.97-21.42 ms at 1028 MHz [HW sweep 2026-11-21]. The
device time fits 14830/f + 6.2 ms, with f in MHz, so ~70% of it scales with the clock at 1028 MHz.
The 1.044x with SPLL unprogrammed is fp16 `512×3840×4096` on two cores, 25.07 ms at ~816 MHz
against 24.02 ms at 928 MHz [HW sweep 2026-10-19].

## TUNING

### Threads and residency

The `taskset 0xf0 -t 4` prefill figures are three rotated passes on three models, with the NPU
half identical in every configuration. They give 1.126x on Qwen3.5-0.8B F16, 1.062x on Qwen3.5-9B
`Q4_K_M` under quantized residency and 1.062x on Gemma-4-12B F16. Plain `taskset 0xf0` at 8 threads
gave 1.103x, 1.059x and 1.046x on the same three.

The decode figures are the README section's table above. An earlier record had pinned decode 34%
slower on Gemma-4-12B F16, with no protocol or raw data kept. On b11539 the same GGUF decodes 1.33x
faster pinned at `-t 4`. Whether that record ran 8 threads on the four A76 cores is not known.

The CPU-only prefill comparison is one process per thread count at `pp512`, governor `performance`,
before the series [HW 2026-11-01]. SmolVLM2-2.2B F16 ran at 30.94 t/s at 8 threads and 29.63 at 4
on the A76s, 1.04x. Ministral-3-8B `Q4_K_M` ran at 10.29 and 9.34, 1.10x. The crossovers' CPU
configurations give the 8-thread rate over the 4-thread one at 256 rows. It is 1.08x on Phi-4-mini,
and 1.11x on Ministral-3-8B and Qwen3.5-9B. It is 0.98x on Llama-3.2-3B `Q4_K_M`, 0.94x on its
`Q8_0` and 0.88x on Qwen3.5-0.8B [HW sweep 2026-11-29].

The `ROCKET_F16_RESIDENT` table pairs the default and resident fp16 configurations of the
quantization table's series, below, each ratio within one pass. The teardown report put every
weight of the 3-9 B models resident, and 307 of Gemma-4-12B-it's 325, where the IOVA window
filled. Gemma-4-12B-it's `pp512` ratios ran 0.981-1.137x, in the process modes that series
describes.

The table replaced a measurement on llama.cpp b10558 at ~816 MHz with SPLL unprogrammed [HW sweep
2026-08-29]. It ran `pp2048` at the default `-b` and `-ub`, with every weight resident, in three
rotated passes per configuration. Each speedup is the ratio of two means:

| Model, F16 | Streamed weights, t/s | `ROCKET_F16_RESIDENT=auto`, t/s | Speedup |
|---|---:|---:|---:|
| Llama-3.2-3B | 56.01 | 60.54 | 1.081x |
| Ministral-3-3B | 48.28 | 52.04 | 1.078x |
| Phi-4-mini | 50.19 | 54.40 | 1.084x |

An earlier build measured a larger gain at shorter prefills: Llama-3.2-3B +9.5% at `pp512`
against +5.9% at `pp2048`, with output token-identical to the streamed configuration.
Phi-4-mini, whose single `qkv` and `gate_up` weights leave nothing to fuse, measured +21% at
`pp512` and +16% at `pp1024` there. The likely cause of the smaller long-prefill gain is that
attention stays on the CPU at long prefill and dilutes the offloaded matmuls' share [hypothesis].

The residency cache's key includes the content fingerprint because the scheduler reuses pooled
addresses across weights. A cache keyed on the address served one weight's packed tiles for
another, and the model produced gibberish.

The `auto` residency table and the micro-batch table are the series of 2026-11-29 and 2026-11-30.
The streamed configuration of the backend of 2026-11-24 ran in the same passes at `pp512`. Over it,
the streamed default of the first build measured:

| Model, `Q4_K_M` | Streamed default over the backend of 2026-11-24, `pp512` |
|---|---:|
| Qwen3.5-0.8B | 1.13-1.16x |
| SmolVLM2-2.2B | 1.40-1.41x |
| Ministral-3-3B | 1.46x |
| Llama-3.2-3B | 1.48x |
| Phi-4-mini | 1.49x |
| Qwen3.5-9B | 1.49-1.55x |
| Gemma-4-12B | 1.52x |
| Ministral-3-8B | 1.55x |
| Qwen3.6-27B | 1.54-1.56x |
| Phi-4 (14B) | 1.58x |

On Qwen3.5-0.8B the F16 rate varies by 13% between processes and the streamed `Q4_K_M` one by 7%,
so its ratios spread more than the others'. On Qwen3.5-9B a process's streamed rate varies by 4%.

The tables these replaced compared `auto` with the streamed default of earlier builds, which
dequantized at five times the cost. On seven models of 1.8-11.9 B `auto` at the default `-ub`
measured 1.35-1.75x that default, and 1.00-1.66x combined with `-b 2048 -ub 2048`. Those are three
rotated passes per configuration [HW sweep 2026-08-29/31]. The Qwen3.5-9B `Q4_K_M` table was one of
them:

| Configuration | `pp2048`, t/s | Speedup over the streamed default |
|---|---:|---:|
| Streamed, default `-ub` | 19.14 | |
| Streamed, `-b 2048 -ub 2048` | 27.26 | 1.424x |
| `auto` with `-b 2048 -ub 2048` | 31.78 | 1.661x |
| `auto`, default `-ub` | 33.45 | 1.752x |

The `auto` at the default `-ub` row is a second session [HW sweep 2026-08-31], whose streamed
default measured 19.10 t/s. On eleven models, `-b 2048 -ub 2048` alone measured 0.91-1.53x the
default `-ub 512` on those builds. Eight A76 and A55 dequantization threads gave 1.33x the serial
prefill at `-ub 512` and 1.19x at `-ub 2048` on a 9B `Q4_K` [HW sweep 2026-06-28].

The resident `Q4_K_M` rates against resident F16, 0.95-1.00x on three models of 3-4 B, come from
two series on llama.cpp b10558 at governor `performance`. The `Q4_K_M` columns are one
[HW sweep 2026-08-31], and the F16 column the other [HW sweep 2026-08-29]. Their streamed `Q4_K_M`
figures agree within 0.7%:

| Model | `Q4_K_M` streamed, t/s | `Q4_K_M` resident, t/s | F16 resident, t/s |
|---|---:|---:|---:|
| Llama-3.2-3B | 39.20 | 57.72 | 60.54 |
| Ministral-3-3B | 34.60 | 50.00 | 52.04 |
| Phi-4-mini | 35.94 | 54.18 | 54.40 |

An earlier build measured residency on Qwen3.5 at `pp2048` [HW sweep 2026-06-28]:

| Configuration | t/s |
|---|---|
| 0.8B `Q4_K` resident | 89, equal to F16's 89 |
| 0.8B `Q4_K` streamed, `-ub 2048` | 81 |
| 0.8B `Q4_K` streamed, `-ub 512` | 51 |
| 9B `Q4_K` resident | 24.6, ~0.92x F16 |
| 9B `Q4_K` streamed, `-ub 2048`, serial dequantization | 15.8 |

The 0.8B resident row's `-ub` was not recorded. On the 9B, residency was 1.56x, and the per-call
`packB` fell from 12440 to 889 ms. On an earlier build, a blanket `ROCKET_QUANT_RESIDENT=1` at the
default budget measured 19.3 t/s on the 9B `Q4_K`, against 22.1 t/s streamed, at `pp2048` and
`-ub 2048`.

The `ROCKET_DEQUANT_THREADS` gains pair one thread with the default four within a pass of three
rotated passes.

### Defaults and the offload threshold

The defaults table's first three rows are steps on Gemma-4-12B F16 at `pp2048`. Each was added to
the one before it, on builds from 2026-06 and 2026-07:

| Step | t/s | Gain |
|---|---:|---:|
| 200 MHz boot clock | 7.98 | |
| NPU ~816 MHz (the 600 MHz request) | 11.40 | 1.43x |
| fp16 K-accumulation on the NPU | 13.38 | +19% |
| CBUF data reuse | ~14.5 | +7% |
| Resident weights | ~15.1 | +6% |

A later build measured Gemma-4-12B F16 at 19.96 t/s at `pp2048` over six rotated passes
[HW sweep 2026-09-02, llama.cpp b10558]. It ran at the default `-b` and `-ub` and governor
`performance`, without CBUF weight streaming.

The `ROCKET_MM_STREAM` speedups are three rotated passes per configuration.

The `ROCKET_MIN_M` crossover table divides the NPU's prefill rate by the faster of the 4- and
8-thread CPU backends at each length. It ran on the first RK1 [HW sweep 2026-11-21]. `llama-bench`
ran `-p 8,12,16,20,24,32,48,64,128 -n 0 -r 3` in two passes with the configurations rotated, and
every per-pass spread was under 1%. The 4-thread CPU configuration loads the backend and declines
every op (`ROCKET_MIN_M=1000000 ROCKET_FLASH_ATTN=0`).

The table replaced a 2026-10-09 measurement on llama.cpp a7fb71f and the backend of that date, at
~816 MHz with SPLL unprogrammed. It put the crossover at 21-25 rows:

| F16 model | `pp16` | `pp32` | `pp64` | `pp128` |
|---|---:|---:|---:|---:|
| Qwen3.5-0.8B | 0.75x | 1.20x | 1.71x | 1.96x |
| Llama-3.2-3B | 0.78x | 1.40x | 2.51x | 3.68x |
| Ministral-3-8B | 0.77x | 1.46x | 2.75x | 3.90x |

Most of the crossover's move comes from the newer backend. The 2026-10-09 build ran on
Llama-3.2-3B as a fourth configuration in the same passes. Its NPU rate rose 1.04-1.08x over its
own 2026-10-09 reading, a rise that includes both SPLL and the clock's move from ~816 to 927.5 MHz.
The current build measured 1.19x that build at `pp16`, and the CPU configurations were unchanged.
Interpolated on the earlier table's grid of 16 and 32 rows, the crossover on Llama-3.2-3B was 21.7
rows. The 2026-10-09 build moves it to about 19.7 rows, and the current one to 16.1.

The default of 24 was checked on the backend of 2026-11-22 [HW sweep 2026-11-22]. Llama-3.2-3B F16
prefilled a 24-row prompt at 23.81-23.86 t/s at the default. Under `ROCKET_MIN_M=32`, which keeps
it on the CPU, it ran at 16.52-16.55 t/s. The default ran 1.442x as fast in each of two rotated
passes. Both configurations ran `taskset -c 4-7 -t 4` and loaded the backend. The table's figure
for the same model and length is 1.444-1.447x the faster CPU configuration.

The Whisper beam figures ran `whisper-cli` at its defaults (beam 5, best-of 5, flash attention on)
on a 176 s clip, 4 threads pinned to the A76 cores [HW sweep 2026-11-22]. Three passes ran with the
thresholds rotated. The beam steps are whisper.cpp's `batchd` time, the M=5 calls. Thresholds of
8 and 32 measured the same, 0.988-1.011x, and the transcripts were md5-identical across the
thresholds of 4, 8 and 32. At a threshold of 4, `ROCKET_MM_PROFILE` put whisper-small's weight
pack at 13.0 s, against 1.0 s at a threshold of 8. With SPLL unprogrammed, the beam steps at 4
measured 2.3x their CPU time and the transcription 1.40x as long.

### Attention and speech

The attention context table ran two passes with the configurations rotated, on the first RK1
[HW sweep 2026-11-21]. The 8K and 16K tests ran one repetition with `--no-warmup`, after the
discarded warm-up process. A 512-token prompt with every op offloaded (`ROCKET_FLASH_ATTN_MIN_KV`
of 512) measured 0.992-0.998x on Gemma-4-12B and 0.976-0.990x on Llama-3.2-3B. At a 1K prompt
that threshold measured 1.082-1.083x and 1.074-1.087x, against the default's 1.069-1.086x and
1.073-1.083x. The pinned figure pairs `taskset 0xf0 -t 4` configurations with the offload on and
off at `pp2048`, in two passes.

The table replaced Gemma-4-12B F16 figures at ~816 MHz with SPLL unprogrammed, on the backend and
llama.cpp of that month [HW sweep 2026-06-26/28]. They were parity at 1K and below, 1.07x at 4K,
1.45-1.50x at 8K and 1.25x at 16K. At `pp2048` the same pinned and unpinned pairs measured 1.079x
and 1.045x [HW sweep 2026-09-03], against 1.240-1.252x and 1.199-1.205x now. Between those dates
the offload-off configurations gained 1.12-1.15x and the offload-on configurations 1.29-1.33x. The
two dates differ in the boot loader, the NPU clock, the backend's softmax, score de-tile and row
handoff, and the llama.cpp build. The measurements do not separate those causes.

The encoder-attention figures ran on the first RK1 with the backend of 2026-11-22 [HW sweep
2026-11-22]. Three configurations ran per model: the default, `ROCKET_FLASH_ATTN_UNMASKED=0`, and
the CPU backend without `libggml-rocket.so`. Every process ran `taskset -c 4-7 -t 4` after a memory
reset, and each backend configuration had a discarded warm-up process per model. The models are
whisper.cpp's multilingual `ggml-tiny`, `ggml-base` and `ggml-small`, F16, whose encoders attend
over `T` = `n_kv` = 1500 with `d`=64.

`whisper-bench` ran three passes with the configurations rotated. Its encode times, in ms:

| Model | Default | `ROCKET_FLASH_ATTN_UNMASKED=0` | CPU backend |
|---|---:|---:|---:|
| `tiny` | 438.2-442.8 | 475.5-478.3 | 666.0-668.2 |
| `base` | 749.7-761.6 | 941.7-943.7 | 1524.2-1533.2 |
| `small` | 1919.0-1923.9 | 2674.7-2686.5 | 5562.0-5569.1 |

The process core-seconds cover `whisper-bench`'s whole run, its decode benchmarks included. They
were 32.4-32.5 against 35.6-35.8 on `tiny`, 55.8-56.3 against 64.3-64.6 on `base`, and
132.2-133.9 against 161.2-163.2 on `small`. One untimed `ROCKET_FA_TIMING=1` process per
configuration counted 84, 126 and 252 offloaded attention ops at the default and none at `=0`. A
series on the backend of 2026-11-11 with `ROCKET_FLASH_ATTN_UNMASKED=1` measured `small` at
1913.7-1932.3 ms against 2673.4-2682.8 ms without it.

`whisper-cli` ran one process per configuration and model on a 176 s English clip, with `-nt` and
the default beam search.
Its wall-clock times were 10.03 s against 10.08 s on `tiny`, 17.06 s against 18.49 s on `base` and
39.53 s against 44.84 s on `small`. Its core-seconds were 30.5 against 33.3, 52.7 against 63.6 and
123.6 against 157.5. The transcripts' md5s matched between the two configurations, and on base and
small they matched the transcripts of the threshold comparison above. Each default process
offloaded `6 x n_audio_layer` ops for its six encodes and `5 x n_text_layer` more. Five decoder
prompt passes that offload their cross-attention give that remainder [hypothesis].

With SPLL unprogrammed, on 2026-09-03, the offload took 36% longer than the CPU kernel. Through
`whisper-cli` on a 20 s window, its encode took 4.31 s against 3.17 s, with an md5-identical
transcript. That build predates the fused NEON softmax, the direct score de-tile and the row
handoff. The offload used as many CPU core-seconds as the CPU kernel (16.1 against its 16.2), and
with the on-NPU softmax encoding took 96% longer. The two dates differ in both the boot loader and
the backend, and the measurements do not separate them.

The voice-command table ran `parakeet-cli` over four sets of ten utterances [HW sweep 2026-11-22].
Three repetitions rotated five configurations: the CPU only, and thresholds of 4, 8, 16 and 32. Each
per-utterance cost is a 10-file process less a 1-file process, divided by nine, in wall-clock time
and in user plus system core-seconds. Thresholds of 4, 8 and 16 admit the same GEMMs and measured
within 1.5% of each other. The transcripts were byte-identical across all five configurations.

The table replaced figures at ~816 MHz with SPLL unprogrammed and CPU governor `ondemand`
[HW sweep 2026-09-30]. A threshold of 4 then tied the CPU at 1.3-1.8 s and ran 1.18-1.73x its
speed at 2-6 s, freeing 34-61% of the CPU core-seconds.

### Quantized offload and dequantization

The `ROCKET_MIN_M_QUANT` table ran `llama-bench` at `-p 24,32,48,64,96,128,192,256`, each prompt
one micro-batch. Three NPU processes per model were interleaved with one process of each CPU
configuration [HW sweep 2026-11-29]. The NPU read the weights from host buffers. The registered
repacked case is therefore the CPU's repacked kernel, not a host that registers the bytes. At 24
and 32 rows the 8 unpinned threads were slower than the 4 pinned ones on every model. The default
of 48 was checked on Llama-3.2-3B `Q4_K_M`: 23.6-23.7 t/s at 48 rows, 48.4-48.8 at 128 and
90.8-91.2 at `pp512`.

The tail-length table ran three passes, with the two thresholds and the default in rotated order
and two repetitions each. At `ROCKET_MIN_M_QUANT=96` the 600-token prompt measures 50.7-50.8 t/s
and the 640-token one 75.0-75.1.

The table replaced a 256-row threshold fitted to the slower dequantization. Its crossovers were
142-143 rows on Qwen3.5-9B `Q4_K_M` and 137 on Qwen3.6-27B [HW sweep 2026-11-21/22]. At ~816 MHz
with a serial dequantization the crossover was ~360 rows on 9B and 27B `Q4_K`
[HW sweep 2026-06-28]. At 928 MHz with SPLL unprogrammed it was ~145 rows on the 9B
[HW sweep 2026-11-02].

The `ROCKET_FA_THREADS` walk times are from `ROCKET_FA_TIMING=1` with `llama-bench -v`. Two
processes a setting ran Gemma-4-12B F16 at `pp2048 -fa 1`, pinned to the A76 cores, in rotated
order. Each process runs two prefills, so a printed total is halved. The scalar conversions' walks
took 6.3-6.4 s per prefill in the same runs: 4.5 s gathering and 1.9 s scattering. The prefill
ratios pair five runs within a pass, with no memory reset, on an RK1 at 927.5 MHz
[HW sweep 2026-11-29]. The scalar form's own sweep measured 5.80, 3.17 and 1.87 s at 1, 2 and 4
workers [HW sweep 2026-09-07].

The Llama-3.2-3B F16 pairs ran at `pp4096 -fa 1`, with the two settings in alternating order over
five passes, on the RK1 at 1028 MHz. They measured 1.032x, 1.017x, 1.032x, 1.015x and 1.016x,
90.8-91.9 t/s at 1 worker against 93.0-93.8 at 4.

The streamed dequantization's before and after are the scalar and the NEON conversion. Both ran on
llama.cpp b11539 with the same `librocketnpu`, on an RK1 at 927.5 MHz [HW sweep 2026-11-29]. Every
model ran three passes with the two builds in rotated order, after one discarded process. There was
no memory reset. The NPU reads the weights from host buffers at the default `-ub`:

| Model | Streamed before, t/s | Streamed, t/s | Speedup |
|---|---:|---:|---:|
| Llama-3.2-3B `Q4_K_M` | 62.3-62.5 | 91.9-92.1 | 1.473-1.475x |
| Llama-3.2-3B `Q8_0` | 62.7-63.1 | 92.9-93.2 | 1.476-1.478x |
| Qwen3.5-9B `Q4_K_M` | 24.5-25.2 | 36.1-36.5 | 1.44-1.47x |
| Gemma-4-12B `Q4_K_M` | 16.4-16.7 | 24.4-25.3 | 1.46-1.53x |

`ROCKET_MM_PROFILE` on Llama-3.2-3B `Q4_K_M` put `weight_dequant` at 19.79 s before and 3.95 s
after, over six `pp512` prefills. `llama-perplexity` over wikitext-2, six 512-token chunks, printed
the same value at every chunk on both builds, each run twice.

The decode figures after an `auto` prefill are one process per configuration of
`llama-bench -p 512 -pg 512,24` on Gemma-4-12B `Q8_0`, with `-pg 512,32` on Phi-4. The decode time
is the combined run's time less the prefill's. The reserve-alone Gemma process ran on the first
build. It pulled 156 MB/s of reads off the NVMe, and 24 tokens had not finished in 48 minutes, when
it was stopped. Qwen3.6-27B's prefill with the reserve alone measured 5.30 t/s at `pp512` and 7.28
at `pp2048`, one process with 42% of its weights resident.

### int8 and the host conversions

The quantization table's configurations ran on one build, selected by environment alone, on the
second RK1 at 1028 MHz [HW sweep 2026-11-21]. Each process followed a memory reset and a discarded
warm-up process. Three passes ran with the order rotated, and each ratio pairs two configurations
within one pass. The 8-9 B models added the int8 route at a 4096 MB budget as a fifth
configuration in the same passes. The fifth configuration gives the 4096 MB budget's figures on
Qwen3.5-9B and at `pp2048`. One untimed `ROCKET_DEBUG=1` process per model read that budget's
placement on 2026-11-22.

Qwen3.5-9B's configurations spread more between processes than the other models' (resident fp16
at 44.71-47.24 t/s at `pp512`), so its per-pass ratios against resident fp16 straddle 1.00. Its
rotated route against the default, 1.090-1.145x at `pp512`, agrees with a run on the same board
the day before, 1.116x and 1.125x.

Gemma-4-12B-it's `pp512` rates ran in modes between processes. The unrotated int8 route measured
25.36 t/s in one process and 39.89 in another, while each process's repetitions agreed within
0.3 t/s. Its `pp512` ratios against resident fp16 were 0.804-1.477x unrotated and 1.142-1.319x
rotated, and the table omits that test.

The whole-tile int8 and resident int4 figures are one series on Gemma-4-12B-it at `pp512` [HW sweep
2026-11-22]. Resident fp16 and the streamed int8 plan ran in the same passes as references. The
whole-tile plan ran at 19.02-20.03 t/s and the streamed plan at 38.97-40.04, whose repetitions held
within 0.3 t/s. Resident fp16 ran at 26.70-27.25 t/s, with its repetitions spread ±7-9 t/s within
each process, so the ratios against it are approximate. One untimed `ROCKET_DEBUG=1` process
confirmed that the int4 route placed all 325 weights resident.

The table replaced these figures, measured on the first RK1 at 928 MHz with SPLL unprogrammed:

| Date | What was measured | Earlier value |
|---|---|---|
| 2026-11-06 | Resident int8 against resident fp16, Llama-3.2-3B-Instruct and Ministral-3-3B-Instruct | 0.948-0.967x at `pp512` and 0.964-0.978x at `pp2048` on Llama-3.2-3B-Instruct. 0.971-0.990x and 0.968-0.984x on Ministral-3-3B-Instruct |
| 2026-11-07 | Resident int8 against resident fp16, Ministral-3-8B-Instruct and Qwen3.5-9B | 0.893-0.899x and 0.908-0.921x on Ministral-3-8B-Instruct, 0.914-0.927x and 0.921-0.949x on Qwen3.5-9B, with the K passes summed in an int64 accumulator |
| 2026-11-07 | The int8 route with each K pass added straight into the output | 1.07-1.12x the int64 build on Ministral-3-8B-Instruct, 51.5-52.0 t/s at `pp512`, and 1.01-1.03x on Llama-3.2-3B-Instruct |
| 2026-11-06/07 | The whole-tile int8 plan against resident fp16 | 0.61-0.66x: 69.4-70.5 t/s on Llama-3.2-3B-Instruct and 31.7-31.8 t/s on Ministral-3-8B-Instruct at `pp512`. An earlier record measured 0.60x on Gemma-4-12B F16 at `pp2048` at ~816 MHz |
| 2026-11-07 | The 4096 MB int8 budget against `0` | It held 58-62% of the int8 weights, and cost 3-5% on Ministral-3-8B-Instruct and 1-3% on Qwen3.5-9B |
| 2026-11-11 | The rotated route against the unrotated one on Qwen3.5-9B at `pp512` | 0.951-0.972x, and 0.855-0.867x with the conversions on one thread |
| 2026-11-11 | Gemma-4-12B-it with every int8 weight resident | Unrotated, 1.35-1.37x the default fp16 route at `pp512` and 1.30-1.32x at `pp2048`. Rotated, 31.8-31.9 t/s at `pp512` against 25.5-25.9 for the fp16 route |

The int8 route's perplexity is the same on the whole-tile and streamed plans at every chunk,
11.0729 on Llama-3.2-3B-Instruct [HW sweep 2026-11-06]. Resident fp16 places every weight of the
3-9 B models because a prefill-only process drops each F16 source page once its weight is
resident.

The `ROCKET_INT8_CACHE_MB` default's figures ran on Ministral-3-8B-Instruct F16 at `pp512` on the
second RK1, with the backend of 2026-11-22 [HW sweep 2026-11-22]. Three configurations of
`ROCKET_INT8=1 ROCKET_INT8_RESIDENT=1` ran three rotated passes: the default,
`ROCKET_INT8_CACHE_MB=0` and `=4096`. Each ratio pairs two of them within one pass. The default ran
at 58.87-59.64 t/s, `0` at 59.22-59.62 and 4096 at 53.39-53.70.

Every default process logged a budget of 21552-21580 MB, from a `MemAvailable` of ~31 GB less a
9535 MB reserve, and none logged the reserve stopping admission. One untimed `ROCKET_DEBUG=1`
process per configuration counted 235 of 235 int8 weights resident at the default and at `0`, and
141 at 4096. On the 2026-11-11 build, `0` ran at 60.04-60.19 t/s and 4096 at 0.896-0.903x it, in
the quantization series.

The `ROCKET_CONVERT_THREADS` figures are four configurations on one build, on Qwen3.5-9B F16 with
every int8 weight resident. Rotated and unrotated each ran with the host conversions spread over
the A76 cores and on one thread (`ROCKET_CONVERT_THREADS=1 ROCKET_NO_ACT_REUSE=1`). The governor
was `performance`. Three passes ran with the order rotated, and a memory reset and a discarded
warm-up process came before every configuration [HW sweep 2026-11-11]. Each ratio pairs two
configurations within one pass.

Rotated, the spread conversions ran at 41.38-42.03 t/s against 35.92-36.02 on one thread.
Unrotated, they ran at 42.94-43.65 t/s against 41.51-42.03. The one-thread unrotated rate matches
the serial build's of the day before, 41.7-42.0 t/s. The one-thread rotated rate is 2-3% under
that build's 36.6-37.0, because its rotation took 4.47 s against 4.11 over two `pp512` runs.
Against the previous build the rotated gain is 1.12-1.15x.

Perplexity over 4 chunks of 512 of wikitext-2 test was the same at every chunk within each pair
[HW sweep 2026-11-10]. The `ROCKET_MM_PROFILE` processes put the rotated activation conversions
at 5.31 s of caller time on one thread and 1.23 s spread, over two `pp512` runs. The unrotated
ones took 0.95 s and 0.32 s. The dequantization fell from 0.80-0.93 s to 0.53 s. The NPU wait and
the packing did not change.

The fp16 conversion figures are Ministral-3-8B-Instruct F16 at `pp512` on one build [HW sweep
2026-11-11]. They cover resident fp16 weights (`ROCKET_F16_RESIDENT=auto`) and the default route,
each against `ROCKET_CONVERT_THREADS=1`, under the protocol above. Resident, the spread
conversions ran at 52.70-52.88 t/s against 51.48-52.03. On the default route they ran at
44.28-44.44 against 43.79-43.84. In the `ROCKET_MM_PROFILE` processes the activation scaling fell from 733 to
331 ms over two runs and the output unscaling from 529 to 413 ms. The library's own activation
pack rose from 746 to 906 ms, taking back part of the saving.

On 2026-11-11, one series compared the Gemma-4-12B rotated rate on two builds [HW sweep
2026-11-11]. The later one restructured the 60-point rotation. The two builds'
rotations give the same bits. Over three passes in alternating order the newer one ran at
31.77-31.93 t/s against 29.09-29.24, 1.090-1.093x. Its `ROCKET_MM_PROFILE` process put the rotated
conversions at 3.50 s over two `pp512` runs, against 6.35 s for the earlier build. The fp16 route's
25.48-25.93 t/s comes from a series earlier that day under the same protocol.

The perplexity rows in [MODELS.md](MODELS.md#int8-w8a8) are 8 chunks of 512 of wikitext-2 test.
Each arm's error estimate is ~5%, so the sign of each difference rests on the per-chunk running
estimates. int8 is above fp16 at every chunk on both 8-9 B models.

## MODELS

The Whisper encoder speedups at the defaults, which the README also gives, divide the CPU
backend's encode time by the default configuration's within each pass. They come from the
encoder-attention series under [TUNING](#tuning).

The quantized Whisper figures ran whisper.cpp v1.9.5's `whisper-cli` at `-bs 5 -nt`, 4 threads
pinned to the A76 cores [HW sweep 2026-11-30]. The audio is two LibriSpeech clips of about four
minutes, one per speaker. Two passes ran every configuration, and they agree within 2% on every
encode time. The encode times, in seconds:

| `ggml-small` | Backend of 2026-11-24 | Default | `ROCKET_MIN_M_QUANT=256` |
|---|---:|---:|---:|
| F16, one attention thread | Not measured | 14.7 | Not applicable |
| F16, four attention threads (the default) | Not measured | 14.5 | Not applicable |
| `q8_0` | 20.0 | 18.5-18.6 | 18.5-18.6 |
| `q5_1` | 17.1-17.4 | 14.7-14.8 | 14.7-14.8 |

`q5_1` at `ROCKET_FA_THREADS=1` and the 256-row threshold takes 15.0-15.1 s. The word error rates:

| Clip | F16 | `q8_0`, every configuration | `q5_1`, backend of 2026-11-24 and `=256` | `q5_1`, default |
|---|---:|---:|---:|---:|
| 644 words | 1.24% (8) | 1.24% (8) | 1.40% (9) | 1.55% (10) |
| 659 words | 5.16% (34) | 13.81% (91) | 12.29% (81) | 12.29% (81) |

The `q8_0` transcripts are byte-identical across all three configurations on each clip. At the
256-row threshold, the `q5_1` transcripts of the current build match the backend of 2026-11-24's.
At the default they differ by one word on the first clip. The decoder's prompt passes offload at
the 48-row threshold, and the `q5_1` prompt time falls from 10.3-10.8 s to 5.3-5.5 s.

The whole `q5_1` transcription falls from 82.3-82.5 s to 73.8-74.2 s on the first clip, and from
85.5 s to 79.9-81.0 s on the second. Two speakers and one model are the whole check.

On a clip of six 30 s windows, three passes of F16 encodes took 10.6-10.7 s at four attention
threads and 10.8-10.9 s at one, with identical transcripts. The third build ran them.

The Ministral-3-8B and Gemma-4-12B tables replaced 2026-07-01 and 2026-07-02 sessions at ~816 MHz.
Their quantized rows ran at `-b 2048 -ub 2048`, against a CPU backend without the weight repack. On
those sessions the F16 speedup narrowed with `M`, from 3.8x to 3.1x on the 8B and from 3.6x to
3.2x on the 12B. In this series the 12B's holds at 5.1-5.2x and the 8B's narrows from 6.1x to
5.8x.

The 3-4 B models' figures replaced `pp512` figures from llama.cpp b9568 [HW sweep 2026-07-02/03]:
Llama-3.2-3B at 61.8 t/s, 3.4x, Ministral-3-3B at 57.6 t/s and Phi-4-mini at 55.4 t/s. Those
sessions measured the speedup narrowing to 2.4-2.6x by `pp2048`. SmolVLM2's replaced 99 t/s at
`pp512`, 3.5x, and a 14.5 t/s decode. This series measured the four at `pp2048` only.

The Qwen figures replaced the 27B's 9.6 t/s, 3.2x [HW sweep 2026-09-29]. They also replaced the
9B F16's 3.65x, the best run of a 2026-06 scaling sweep at `-ub 2048`. That sweep measured the
0.8B F16 at 1.44x the CPU backend at `pp512` [HW sweep 2026-06-27/28]. It is the 0.8B's only
speedup figure, from a build that measured the 3-4 B models at ~3.4x.

The `ROCKET_FLASH_ATTN` perplexity figures, 13.8994 with the offload and 13.9024 without, are
`llama-perplexity` runs on Ministral-3-3B F16. Two offloaded processes agreed to every digit
[HW sweep 2026-09-07].

The int4 table is the quantization series' Gemma-4-12B-it figures at `pp512`, described under
[TUNING](#tuning) [HW sweep 2026-11-22]. It replaced figures on an earlier build at ~816 MHz with
SPLL unprogrammed. The fp16 route ran at 13.18 t/s with ~10.5 GB of weights. Resident int4 ran at
6.94 t/s with 2634 MB, 0.53x fp16, and the per-call int4 route at 3.56 t/s.

## MOE

The figures of 2026-11-29 ran two passes per configuration, with the second in reverse order.
`llama-bench` ran `pp128`, `pp256` and `pp512` at the default `-ub` with three repetitions, and
`pp2048` at `-b 2048 -ub 2048` with two. Qwen3-30B-A3B ran one repetition at `pp2048` and two at
`pp512`. The steady figure is the mean of the repetitions after the first, so the warm-up's ingest
is outside it. On gpt-oss-20b and DeepSeek-V2-Lite the 128, 256 and 512-token tests ran in one
process.

The all-resident, all-streamed, half-budget and experts-on-CPU configurations ran on the first
build. The 128-token tests have their dense matmuls on the CPU there, because that build's
threshold was 256 rows. The default's rates ran on the second build, and so do the budgets and the
stream-threshold pairs. The default ratios of the results table divide one build's rate by the
other's. The two builds' experts-on-CPU rates are equal at 256 tokens and above [expected].

The streamed-threshold pairs set `ROCKET_MOE_STREAM_ROWS` to 0, 24 and 32 on the second build,
whose default was 48. The 32 configurations are the current default's placement. The `pp2048` pairs
of gpt-oss-20b and DeepSeek-V2-Lite used the 48-row default, which is the same placement at 256 and
192 rows. The DeepSeek-V2-Lite pairs at 344 and 384 tokens, where `M_e` is 32 or 36, ran on the
third build. They measured 37.0-37.1 and 39.6-39.8 t/s at 32 rows, and 37.1-37.2 and 40.0 at the
default. At 0 they measured 32.7 and 33.3.

On Qwen3-30B-A3B at `pp2048`, the second pass at 0 measured 20.0 t/s, against 23.3 in the first.
The first build's default placement, the same configuration, measured 23.4-23.5. The table
therefore gives the first pass alone. The pair's ratio in the second pass is 1.47x.

On gpt-oss-20b the 9800 MB budget holds 25 stacks and, with `ROCKET_MOE=1`, 798 of its 2304
experts, 43-46% of those exercised. On DeepSeek-V2-Lite the 7200 MB budget holds 1456-1463 of 4992,
31% of those exercised. Those half-budget processes under `ROCKET_MOE=1` measured 1.40x, 2.28x and
3.08x the experts-on-CPU baseline at 128, 256 and 512 tokens on gpt-oss-20b. They measured 0.77x,
1.15x and 1.64-1.65x on DeepSeek-V2-Lite. At `-ub 2048` they measured 3.81-3.82x and 1.60-1.61x.

The perplexity runs are one process per configuration at `-c 2048 -b 2048 -ub 2048 --chunks 3` on
wikitext-2, with `--no-repack`. The experts-on-CPU, default and all-streamed (256 MB) values were
7.0698, 7.0711 and 7.0701 on DeepSeek-V2-Lite, and 1052.0, 1083.7 and 1071.0 on gpt-oss-20b. On
Qwen3-30B-A3B the experts-on-CPU, resident-only and default values were 8.3027, 8.3361 and 8.3571.
The sample is three chunks.

The MOE.md figures these replaced:

| Date | What was measured | Value |
|---|---|---|
| 2026-08-27 | gpt-oss-20b at `-b 2048 -ub 2048`, on an earlier expert route, unrepacked CPU / `ROCKET_MOE=0` / default / `ROCKET_MOE=1`, t/s | `pp512`: 12.17, 14.08, 22.0 and 24.81. `pp2048`: 11.80, 13.62, 28.1 and 34.01 |
| 2026-08-27 | gpt-oss-20b under `ROCKET_MOE_CACHE_MB` of `auto` (24672), 26000 and 28000 MB, stacks placed and prefill gain over `auto` at `pp512` and `pp2048` | 63, 66 (+4.3%, +5.1%) and 71 (+8.3%, +14.1%). At 28000 MB the default reached 79% of `ROCKET_MOE=1`'s gain at `pp2048` |
| 2026-08-28 | Qwen3-30B-A3B at `-ub 4096`, prefill against the experts-on-CPU baseline, at 12000, 18000-21000, `auto` (24425) and 28000 MB | 1.032x (38 stacks), 1.046x (58-67), 1.014x (79) and 0.999x (90). With SPLL programmed, `auto` measured 1.19-1.21x at `pp4096` [HW sweep 2026-11-24] |
| 2026-11-02 | gpt-oss-20b at `pp512` and the default `-ub`, 64-row bucket minimum, SPLL unprogrammed | 31.3-34.1 t/s, 1.97-2.00x the CPU backend with its repack on and 2.17-2.21x the experts-on-CPU baseline, which is 0.90-0.91x that CPU backend |
| 2026-11-24 | gpt-oss-20b at `pp2048` and `-b 2048 -ub 2048`, with 63-64 stacks placed | 2.69-2.71x the experts-on-CPU baseline |
| 2026-07-03 | DeepSeek-V2-Lite `Q4_K_M`, `-b 2048 -ub 2048`, unrepacked CPU and the NPU with the experts on the CPU, t/s at `pp512`, `pp1024` and `pp2048` | 20.37, 19.92 and 19.01 against 24.04, 24.85 and 23.87 |
| 2026-11-24 | DeepSeek-V2-Lite, the routed experts offloaded | 1.48x the experts-on-CPU baseline at `pp2048` and the default `-ub`. 1.69-1.72x at `-b 2048 -ub 2048` |
| 2026-11-24 | Qwen3-30B-A3B, the 80 placed stacks offloaded and the others on the CPU | 1.14-1.16x the experts-on-CPU baseline at `pp2048` and the default `-ub`. 1.22-1.24x at `-b 2048 -ub 2048`. `ROCKET_MOE=1` 1.08x with 61% resident |
| 2026-11-29 | DeepSeek-V2-Lite at `pp512`, every expert on the streamed route, the build before the streaming default | 38.1-38.9 t/s, 1.48x the experts-on-CPU baseline's 26.0 and 0.67x the native-quant route's 53.6-58.7, 8 unpinned threads |
| 2026-07-14 | gpt-oss-20b at `pp512`, 82% of the experts resident | 12.19 t/s, below the 14.11 with the experts on the CPU |
| 2026-08-27 | gpt-oss-20b at `pp512`, `ROCKET_MOE=1` at an induced 12 GB budget, 52% resident, against the default's 30 whole stacks | 13.63 t/s against 14.08 with the experts on the CPU, and 17.02 for the default |

On a slower form of the streamed route, the streamed remainder took 12% of a `pp2048` prefill's
time and 43% of a `pp512` one's.

The 2026-08-27 gpt-oss-20b default figures are the mean of six runs, which spanned 20.5-22.8 at
`pp512` and 26.9-28.7 at `pp2048` with identical placement. The `ROCKET_MOE=0` configuration was
stable to ±0.05 across the same rebuilds, which places the spread in the default configuration
rather than in the board.

The `ROCKET_MOE=1` gains of 6-13% at `pp512` and 18-21% at `pp2048` over the default span two
measurements, the table's 13% and 21% among them. A third, over three rotated passes, measured
19.7% at `pp2048` [HW sweep 2026-08-29]. The `pp512` half of the range is inside that
configuration's own run-to-run spread.

At llama.cpp's default `-ub 512`, the default placement on gpt-oss-20b measured 22.2 t/s at
`pp512` (range 21.7-22.7) and 22.5 at `pp2048` (range 22.4-22.8). With the experts on the CPU it
measured 14.13 and 13.53 [HW sweep 2026-08-27].

A 2026-10-09 comparison against the build before it ran the NPU configuration only. On that earlier
build, gpt-oss-20b measured 22.78-22.99 t/s at `pp512` at an unchanged ingest. DeepSeek-V2-Lite
measured 28.82-29.99 t/s at `pp2048`, and its ingest fell from 38.3-38.8 s to 18.2-18.4 s inside
the same runs. The comparison measured no CPU ratio.

The three `llama-bench` ingest repetitions on gpt-oss-20b at `pp512` measured 22.60, 22.51 and
21.27 s in one run [HW sweep 2026-10-09]. That run exercised 1629 experts, where a one-repetition
run exercises 1575.

The 2026-08-27 budget figures are one `-r 3` process per budget, so each gain is a single
measurement. A single process on this board can sit ~10% off the level its configuration repeats
at. The `pp512` column also sits inside a ±1.4-2.1 t/s within-process spread. The stack counts are
exact.

The 2026-08-28 Qwen3-30B-A3B plateau figure is pooled over seven processes, `auto` over three (rep
sd ±0.6), and the 12000 MB and 28000 MB figures are one process each (28000 MB rep sd ±1.02). The
3.2% step from the plateau to `auto` is the only difference deep enough to quote as a size. It is
inside the board's 8-13% per-process spread, and resolving it at 3 sigma needs 27 rotated passes.
At 28000 MB the 0.999x shows one process at parity. The sizing formula's headroom term is its one
free parameter, chosen to match the plateau. The formula is therefore consistent with the plateau,
not an independent prediction of it.

With the page cache dropped first, three processes requesting 24679, 26000 and 28000 MB admitted
9539, 10032 and 10810 experts. A repeat of the `auto` configuration came within 13 experts of a
separate probe. `MemAvailable` already counts most reclaimable page cache, so why dropping it
steadies the budget is not established.

The work-per-dispatch map ran one point per `llama-bench` process, `-r` 3-16 by point, over four
passes with the configuration order rotated. Each process followed a memory reset and a discarded
warm-up process, and each ratio pairs two configurations within a pass. The offloaded
configuration disabled the work minimum and set a bucket minimum of 4, 16 or 32 rows. It kept the
pre-flight, so it placed whole stacks and streamed nothing.

An untimed trace process with `ROCKET_DEBUG=1` counted the experts first ingested in each
repetition. The steady figure is the zero-ingest intercept of a per-process least-squares fit of
repetition time on that count [host-computed]. Where some repetitions ingested under 0.5% of their
time, their mean agrees with the fit within 0.02.

`llama-bench`'s own mean includes the experts ingested inside timed repetitions, so it is lower
at the small points. It measured DeepSeek-V2-Lite at 0.91-0.95x at 17 million MACs and 1.15x at
35, and gpt-oss-20b at 1.00x at 33 and 1.25x at 66. At 133-138 million MACs the 4-row bucket
minimum measured 1.57x and 1.70x, against 1.52x and 1.68x at the map's 32- and 16-row minimums.
DeepSeek-V2-Lite's 208 million MACs, 1.77x, sat above both neighbours in all four passes, for a
reason not established. gpt-oss-20b placed 63 or 64 stacks across a 2 MB edge of the RAM budget,
and a 64-stack process ran 1-4% faster.

The Qwen3-30B-A3B points ran `pp2048` on the second RK1. The `-ub` 256 and 512 points are three
rotated passes with `ROCKET_MOE_MIN_WORK=24` and the current bucket and token minimums. The same
fit scores them. The `-ub 2048` point is four rotated passes with `ROCKET_MOE_MIN_WORK=0`, whose
steady figure is the mean of the last three of six repetitions. A `pp640` run at the current
minimums placed no expert at `-ub 256` and 80 stacks at `-ub 320` [HW sweep 2026-11-24].

On Qwen3-30B-A3B the fit's slope was 6-8x the ingest per expert. The offloaded configuration read
205-803 MB of GGUF pages back from storage per repetition, and the slope includes that re-read. A
fit that charges the re-read separately gives 1.140-1.153x at 50 million MACs, and the last
repetition alone 1.120-1.129x.

DeepSeek-V2-Lite at `pp2048` and `-ub 512` is three rotated passes of the current build against
`ROCKET_MOE=0`: 1.479-1.483x steady and 1.465-1.471x as `llama-bench` charges it. The same
placement set by environment variable on the earlier build measured 1.446-1.474x in three passes
earlier that day. Its 1.69-1.72x at `-ub 2048` is the map's `pp2048` point, at a 32-row bucket
minimum. gpt-oss-20b's 2.69-2.71x is the map's `pp2048` point, whose placement equals the current
default's.

The map of 2026-08-27 ran at ~816 MHz with SPLL unprogrammed, with the default placement against
`ROCKET_MOE=0`. It measured gpt-oss-20b at 1.64x, 1.77x, 1.91x, 2.05x and 2.08x at `M_e` 64, 96,
128, 192 and 256. It measured DeepSeek-V2-Lite at 0.948x, 1.049x, 1.225x and 1.313x at `M_e` 72,
96, 144 and 192, each a mean of two to eight adjacent pairs. Those set the earlier minimums of 340
million MACs and 64 rows.

The same session measured DeepSeek-V2-Lite with its experts on the NPU at 19.09 t/s at `pp512` and
27.9 at `pp2048`, 0.73x and 1.29x `ROCKET_MOE=0` (26.04 and 21.63 t/s). The CPU backend measured
19.54 and 18.50 t/s. Halving the work per dispatch at matched residency lowered Qwen3-30B-A3B's
`ROCKET_MOE=1` from 0.834x to 0.661x.

On 2026-08-30, Qwen3-30B-A3B at `-ub 2048` measured 1.000x `ROCKET_MOE=0` with its experts
declined, and `ROCKET_MOE=1` 0.800x with 62% resident. Those are three rotated passes with a memory
reset before every configuration. The 0.834x above, at 62.4% resident, is three process pairs with
the configurations alternated and the page cache dropped first [HW sweep 2026-08-27]. Its series
also ran `-ub` 1024, which gives the matched-residency comparison. On 2026-11-24, `ROCKET_MOE=1`
at `-ub 2048` measured 1.075-1.084x with 61% resident.

The DeepSeek-V2-Lite perplexity differences at `-c 2048` are paired per-chunk differences over 8
chunks. The absolute error bar, ±2.5%, would resolve none of them, and pairing on the same chunks
cancels the variance both configurations share.

The ingest table reads the backend's teardown line over 26 DeepSeek-V2-Lite and 31 gpt-oss-20b
processes at `pp512` to `pp2048`, and four Qwen3-30B-A3B processes at `pp2048`. The expert count
grows with the prompt length and the repetitions. `llama-bench`'s warm-up repetition took 95-99%
of the ingest on DeepSeek-V2-Lite and 79-94% on gpt-oss-20b, the smaller share at the shorter
prompt. On a build of 2026-10-09, with governor `ondemand`, the ingest measured ~21 s for ~1575
gpt-oss-20b experts: 11.2-11.8 s conversion and 9.4-9.9 s pack, 13 ms each. It measured ~18 s for
4746 DeepSeek-V2-Lite experts, 6.4-6.6 s and 11.7-11.8 s. That pack ran at ~1.3 GB/s.

Each prefill count to repay the ingest divides the ingest's seconds by the steady time the offload
saves per prompt token [host-computed]. The 33-35 million MAC counts use the map's points and the
same model's ingest.

At `pp2048`, `-ub 2048` measured 1.191-1.221x the default `-ub` on gpt-oss-20b over four passes,
and 1.722-1.730x on DeepSeek-V2-Lite, under the earlier minimums [HW sweep 2026-11-24]. Those
declined DeepSeek-V2-Lite's experts at the default `-ub`, and placed gpt-oss-20b's there on the
64-row ladder. At gpt-oss-20b's default `-ub`, the current minimums ran 1.066-1.088x the earlier
ones at the same 63 stacks, on the second RK1. On 2026-08-29, `-ub 2048` measured 1.254x on
gpt-oss-20b and 1.323x on DeepSeek-V2-Lite.

Inkling-2-Mini's figures are three rotated passes at the current minimums, run without root. Each
configuration evicted the GGUF's pages from the page cache with fadvise instead of dropping the
caches, and the memory was not compacted. As `llama-bench` charges it, the ratio measured 1.497x,
1.532x and 1.525x. The steady figure fits one ingest slope across the three processes, giving
1.497x to 1.530x. A fit per process came out with slopes of either sign. The late ingest is
under 1% of a repetition, and the offloaded repetitions vary by about 4%.

The scratch-slot counts at `-ub 2048` come from an earlier form of the warning
[HW sweep 2026-11-24]. It printed on every call while the backend held 28 distinct shapes. On
Qwen3-30B-A3B and Inkling-2-Mini it printed only during the warm-up repetition and then stopped
while dispatches continued, so the count passed 28. With two expert shapes, a 29th needs the
2048-row bucket, which an expert reaches only with more than 1536 rows. The library logged no
reallocation on either model with its debug log on.

On the build that first held experts resident, the fp16 dequant route dequantized each gpt-oss-20b
expert in 75 ms per micro-batch. At ~1580 expert dequantizations per prefill, that is ~119 s before
any arithmetic, which gives the route's 4.59 t/s at `pp512` [HW sweep 2026-07-14].

The worker-count ratios are paired within a pass over three rotated passes, and each is resolved
above 1.00. An A/B with the two configurations adjacent measured the 5-to-8 step higher, 1.027x.
The half hour the rotated ladder puts between a pair is the candidate cause [hypothesis].

On the native-quant route the little-cluster instruction share steps from 0.120 to 0.115 at six
workers and does not move again. Migrations and the A76 IPC keep degrading with every worker
added.

The worker-count runs admitted 63 stacks of gpt-oss-20b and the RAM-budget runs 62,
both on 2026-09-02. The `auto` budget is read from `MemAvailable` once per process, and the 63rd
stack brings the admitted total to 24529 MB. The 62-stack runs had budgets of 24517-24526 MB.

On the F16 residency route, each placement count was byte-identical across independent processes.
At `pp2048` eight workers measured 0.987x the prefill speed of five over three rotated passes
[HW sweep 2026-09-01]. They also placed fewer weights, 281 against 286, because the
`MemAvailable` minimum binds there rather than the window. The prefill-time difference between five and six workers is
below the measurement's resolution.

The dense fp16 route's worker sweep, at `pp1024` and `-ub 1024`, measured 7.15, 8.06, 8.24 and 8.27
t/s at three to six workers. That flat step from five to six is why the default stays at five.

## RK3576

The `pp2048` performance table interleaves three processes per configuration in one boot, and the
per-pair ratios behind the 1.31x are 1.30, 1.34 and 1.30. At `pp2048` the route's spread is
±0.02 t/s within a process and 0.3% across its three processes (the Q8_0 CPU configuration's is
3.5%). At `pp512` llama-bench reports ±1.8 t/s (15%) across one process's reps, against ±0.01 t/s
for both CPU configurations. A `pp512 -r 1` run reports 332 of 332 calls as calibration forwards.
In a longer run the first timed rep calibrates and the later reps run converged. The `pp512`
11.78 t/s, 2.01x and 1.02x against the two CPU configurations, averages the two regimes [HW sweep
2026-08-11].

## API

The `ROCKET_FA_CHECKSUM` hash agreed across `ROCKET_FA_THREADS` = 1, 2, 3, 4 and 5. Two runs at one
thread count on Gemma-4-12B F16 also disagreed, twice in seven runs on one build [HW sweep
2026-09-07]. They had the same graph, the same 288 ops and the same 2818572288 bytes.

A replay of
the dumped op gave the odd value in 7-91% of trials at 5 workers [HW sweep 2026-09-26/27]. At 1
worker it never did, 200 of 200. On the op traced, the disagreement is one fp16 ulp at one lane-0
element. The hash cannot separate the thread split from the core that ran each job. An equality across
thread counts is therefore no evidence about the split.

**Not characterized:** whether the attention output is bit-identical at every `ROCKET_FA_THREADS`
value.

The [Repacked weights](API.md#repacked-weights) figures were reported by the contributor of the
registration, from Ollama's `llama-server` registering the sources from its model loader. They
were not reproduced on the RK1. With gemma-4 E2B (Ollama's `gemma4:e2b`) and a 2,000-token prompt:

| Configuration | Prefill, t/s | Decode, t/s |
|---|---:|---:|
| `--no-repack` | 71-75 | 6.2-8.2 |
| Repack on, original bytes registered, `ROCKET_DEQUANT_CACHE_MB=2048` | 80.6 | 11.9-12.7 |

`ROCKET_DEQUANT_CACHE_MB` removes the per-micro-batch dequantization, and only the second
configuration set it. The prefill ratio therefore does not isolate the registration. The decode
gain is ggml-cpu's repacked kernels. Resident memory rose by about 3 GB with the repack on. The
output matched the `--no-repack` configuration at temperature 0.

**Conditions:** RK3588 with 32 GB of RAM, the vendor `rknpu` 0.9.7 driver through `rknpu-submit`,
Ollama's `llama-server` with 4 threads on the A76 cores, reported 2026-11-08. The NPU clock, the
`-b` and `-ub` settings and the run counts were not reported.

**Not characterized:** the registration on the RK1 with the `rocket` driver, and how much
residency `ROCKET_QUANT_RESIDENT=auto` loses to the repacked copy's RAM.
