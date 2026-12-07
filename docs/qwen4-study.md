# Qwen4-35B-A3B Quantization, Runtime Optimization & Benchmark Study

This document records the architecture analysis, quantization ablations, `llama.cpp b13023` → `b13043` runtime tuning, and full 4-way abliterated benchmark trade-offs behind integrating **`Qwen4-35B-A3B`** into Luma on a consumer 6 GB GPU laptop.

## Test Hardware & Software

- **CPU**: AMD Ryzen 5 7640HS (6 cores / 12 threads, Zen 4 AVX-512)
- **RAM**: 30 GiB DDR5 (27 GiB available) + 8 GiB swap
- **GPU**: NVIDIA GeForce RTX 4050 Laptop GPU (6,141 MiB total / 5,821 MiB CUDA usable, Driver 620.73.04, CUDA 13.5)
- **Storage**: NVMe SSD
- **Runtime**: `llama.cpp b13043` (commit `6606b17dd`, CUDA 13.5) — upgraded from `b13023` (`7258196bf`) for `#33707` fused CUDA `SIGMOID -> SCALE -> DSV4_HC_POST`, `#33698` pipelined direct I/O MoE cache reads, and `#33612` pinned host experts when `--load-mode auto` is paired with `--moe-cache-mib` (building on `b13023`'s MTP normalization fix `#33778`, fused `eh_proj` `#33702`, dynamic GPU MoE cache, and `--ple` Engram support).

## Architecture & Why Qwen4-35B-A3B Transforms 6 GB Laptop Inference

`Qwen4-35B-A3B` (`qwen4exp`) combines three architectural mechanisms that fit a 6 GB GPU + 30 GB DDR5 laptop dramatically better than a dense 27B model (`Qwen3.8-27B`):

1. **Sparse 256-Expert MoE (8 active + 1 shared)**: Only **~3B parameters are active per token** (`3.125%` of the 33.0B routed MoE weights), so CPU-offloaded experts stream ~550–650 MiB/token from DDR5 instead of ~14–18 GiB/token for dense `Qwen3.8-27B`.
2. **Compact Non-Expert Backbone + QSA KV Cache**: All 41 blocks of non-expert tensors (30 Gated DeltaNet layers, 10 Qwen Sparse Attention layers, 1 MTP layer, 4-stream Hyper-Connections, shared experts, routers, embeddings, and LM head) total only **~2.8 GiB** — fitting **100% inside 6 GB VRAM** alongside a 32K `q8_0` KV cache (`~374 MiB`, ~3.2× smaller per token than `Qwen3.8-27B` because QSA uses 10 layers × 2 KV heads) with ~1.4 GiB of VRAM left over.
3. **20.5B Per-Layer Engram Table (`per_layer_token_embd.weight`)**: Stored as a separate shard (`128 × 160,003,584`). Only 16 rows (~4–8 KB) are fetched per token via `llama.cpp`'s `--lazy-mode auto` NVMe `mmap`, using **0 VRAM** and negligible active RAM — allowing **`Q8_0` Engram** (`21.76 GB`, `0.0053` RMSE = `14.3×` lower error than `IQ4_NL`) with zero memory-bandwidth penalty.

## Runtime Optimization Breakthrough (`llama.cpp b13023`)

Measured on `Qwen4-35B-A3B-UD-Q4_K_XL` at 32K `q8_0` KV cache (`-fa on -ub 512 -b 2048`):

| Runtime Configuration | Load | Prefill `pp512` | Decode `tg128` | Diverse Multi-Domain `tg` | MTP Accept | VRAM / Free | Swap |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Default `--fit on -fitt 1024`, `-t 6`, MTP `n=3` | 5.67s | 358.6 t/s | 38.43 t/s | — | 70.5% | 5034 / 788 MiB | 0 MiB |
| `--fit on -fitt 512`, `-t 6`, MTP `n=3` | 3.84s | 363.7 t/s | 40.12 t/s | — | 71.7% | 5508 / 314 MiB | 0 MiB |
| `--fit on -fitt 512`, `-t 6`, MTP `off` | 3.95s | 392.6 t/s | 28.37 t/s | — | off | 5422 / 400 MiB | 0 MiB |
| `--fit on -fitt 512`, `-t 6`, MTP `n=2` | 3.93s | 364.0 t/s | 40.58 t/s | — | 88.0% | 5504 / 318 MiB | 0 MiB |
| `-cmoe` + `--moe-cache-mib 1800 --moe-cache-cpu-share 0.0` (MTP `n=3`) | 1.61s | 363.8 t/s | 23.91 t/s | — | 69.1% | 5786 / 36 MiB | 0 MiB |
| `-cmoe` + `--moe-cache-mib 1400 --moe-cache-cpu-share 1.0` (MTP `n=2`) | 3.45s | 377.5 t/s | 51.60 t/s | 37.90 t/s | 93.2% | 5400 / 422 MiB | 0 MiB |
| **`-cmoe` + `--moe-cache-mib 1400 --moe-cache-cpu-share 0.95` (MTP `n=2`)** | **1.64s** | **375.9 t/s** | **52.74 t/s** | **41.42 t/s** | **93.6%** | **5400 / 422 MiB** | **0 MiB** |
| Same at **64K context** (`--moe-cache-mib 1200`, `--no-op-offload`) | 1.66s | 313.2 t/s | 50.44 t/s | — | 94.3% | 5444 / 378 MiB | 0 MiB |

**Key trade-offs & findings:**
- **Dynamic MoE GPU cache (`--moe-cache-cpu-share 0.95`)**: Setting `cpu-share = 0.0` thrashes PCIe on misses (`23.9 tok/s`). Setting `cpu-share = 1.0` eliminates thrashing (`51.6 tok/s`) but freezes the cache across topic switches (`37.9 tok/s` diverse). Setting **`0.95`** refreshes 5% of misses so the cache adapts smoothly across Rust, physics, and ops prompts (`41.4 tok/s` diverse, **`52.7 tok/s`** benchmark — `+37.2%` over default `--fit on`).
- **Physical cores (`-t 6`) beat SMT (`-t 8/10/12`)** for MoE decode (`40.12 -> 39.98 -> 38.49 -> 36.23 tok/s`), while `-tb 12` maximizes prefill.
- **MTP `n_max = 2`** achieves `92–94%` acceptance and beats `n_max = 3` by `+18%` (`52.7` vs `44.7 tok/s`).
- **Jinja effort compatibility**: `Qwen4-35B-A3B` strictly validates `reasoning_effort in ('xhigh', 'high', 'low', 'off')` and raises an exception on `'medium'`. `src/gguf.rs::map_effort_for_template` maps Luma's `medium -> high` and `high -> xhigh` automatically.

## Quantization Ablations vs. Original BF16 (Held-Out WikiText-2 Raw, 16 Chunks = 8,192 Tokens)

All quantized variants were evaluated on this exact machine against saved Original `BF16` logits (`llama-perplexity --kl-divergence`):

| Configuration | Core + Engram (GB) | WikiText-2 PPL (Δ vs BF16) | Mean KLD vs BF16 | p99 KLD | RMS Δp | Top-1 vs BF16 | Prefill `pp512` | Decode `tg128` (Diverse) | GPQA Direct 86 Physics | 20-Task Coding (`low`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: | :---: | :---: |
| **Original `BF16`** | 71.85 + 40.96 (**112.81**) | **7.8689** (base) | **0.00000** | 0.0000 | 0.000% | 100.00% | 20.8 t/s | 6.43 t/s (`tg32`) | 33/86 (38.37%) | — |
| **Naive `Q4_K_M-imatrix`** (stock `llama-quantize`) | 22.00 + 14.08 (36.08) | 8.0405 (+2.18%) | 0.09039 | 0.8547 | 7.467% | 87.30% | 404.8 t/s | 57.36 t/s (42.5) | — | — |
| **Luma V1** (CV-only MoE + `Q8_0` Engram) | 24.81 + 21.76 (46.57) | 7.8791 (+0.13%) | 0.04459 | 0.4949 | 5.318% | 91.69% | — | — | — | — |
| **Luma V2** (Depth+Outlier Surgical + `IQ4_NL`) | 25.21 + 11.52 (36.73) | 7.8904 (+0.27%) | 0.04426 | 0.4391 | 5.620% | 91.37% | — | — | — | — |
| **Luma V2** (Depth+Outlier Surgical + `Q8_0` Engram) | 25.21 + 21.76 (46.97) | 7.8673 (-0.02%) | 0.04000 | 0.4142 | 5.004% | 91.72% | 362.6 t/s | 46.51 t/s (35.5) | 33/86 (38.37%) | **17/20 (85.0%)** |
| **Luma V2** (Depth+Outlier Surgical + `BF16` Engram) | 25.21 + 40.96 (66.17) | 7.8903 (+0.27%) | 0.03847 | 0.3924 | 5.024% | **92.40%** | 366.2 t/s | 46.37 t/s (37.1) | — | — |
| **Unsloth `UD-Q4_K_XL`** (default `IQ4_NL` Engram) | 24.72 + 11.52 (36.24) | 7.9012 (+0.41%) | 0.04120 | 0.4472 | 5.216% | 91.62% | 372.0 t/s | 51.70 t/s (40.1) | 35/86 (40.70%) | — |
| **Unsloth `UD-Q4_K_XL` + `BF16` Engram** (`--ple`) | 24.72 + 40.96 (65.68) | 7.8826 (+0.17%) | 0.03911 | — | 4.956% | 91.96% | — | — | — | — |
| **Default: `UD-Q4_K_XL` Core + `Q8_0` Engram (`--ple`)** | **24.72 + 21.76 (46.48)** | **7.8644 (-0.06%)** | **0.03793** | **0.3593** | **4.897%** | **92.16%** | **377.0 t/s** | **52.24 t/s (39.8)** | **35/86 (40.70%)** | 16/20 (80.0%) |

**Why we ship `UD-Q4_K_XL` Core + `Q8_0` Engram as default (and keep `Luma-Q4_K_XL` V2 reproducible via `scripts/runtime.sh convert-qwen4`):**
- Upgrading the Engram from `IQ4_NL` to `Q8_0` via `--ple` reduces Mean KLD by `-7.9%`, cuts 99th-percentile tail KLD by **`-19.7%`**, raises Top-1 agreement from `91.62% -> 92.16%`, and brings held-out PPL (`7.8644`) strictly in line with Original `BF16` (`7.8689`) at zero VRAM cost.
- Further upgrading Engram to `BF16` (+19.2 GB disk) yielded no consistent KLD/PPL improvement on `UD-Q4_K_XL` (`0.03911` vs `0.03793`), confirming `Q8_0` Engram as the Pareto optimum.
- Unsloth's Dynamic 2.0 `UD-Q4_K_XL` core beat stock `llama-quantize` (`Luma V2`) slightly on WikiText-2 KLD (`0.03793` vs `0.04000`) and decode throughput (`52.24` vs `46.51 tok/s`, thanks to `Q6_K` LM head + `Q5_K` MTP experts), while our BF16-rebuilt `Luma-Q4_K_XL` V2 edged ahead on our 20-task coding suite (`17/20 = 85.0%` vs `16/20 = 80.0%`, benefiting from `Q6_K` token embeddings + `Q8_0` LM head + lossless `BF16` `attn_k/v`/`ssm_beta_alpha`). Both are supported and switchable via `/model`.

## Local Comparison (`Qwen3.8-27B` vs. `Qwen4-35B-A3B`) & Official Benchmarks

- **Throughput on `llama.cpp b13023`**: `Qwen4-35B-A3B` (`UD-Q4_K_XL + Q8_0`) runs **`7.56×` faster decode** (`52.24` vs `6.91 tok/s`), **`1.83×` faster prefill** (`377.0` vs `206.2 tok/s`), **`2.9×` faster startup** (`3.36s` vs `9.79s`), and **2×–4× larger context** (`32K–64K` vs `16K`) than `Qwen3.8-27B-Q4_K_M-imatrix` on the exact same 6 GB RTX 4050.
- **Official vs. Local GPQA Diamond**:
  - Alibaba official BF16 GPQA Diamond (thinking enabled): `Qwen4-35B-A3B` = **`86.9%`**, `Qwen3.8-27B` = **`89.2%`** (while `Qwen4-35B-A3B` dominates coding/agentic benchmarks: DeepSWE v1.1 **`61.8` vs `42.2`**, Terminal Bench 4.1 **`21.2` vs `5.6`**, NL2Repo **`51.7` vs `42.3`**, APEX Agents **`59.0` vs `47.5`**).
  - Our local `Qwen4-35B-A3B` (`UD-Q4_K_XL + Q8_0` Engram, `effort=high`, `reasoning_budget=6144`, `n=20` stratified across Physics/Chemistry/Biology) scored **`17/20 (85.0%)`** (`95% Wilson CI: [64.0%, 94.8%]`, `0` invalid, `9/10` Physics, `5/6` Chemistry, `3/4` Biology) at `39.7 tok/s` average decode — tracking within `-1.9 pp` of the official `86.9%` BF16 benchmark!
  - On direct no-thinking GPQA Physics (`effort=off`, 86 items), Original `BF16` `Qwen4-35B-A3B` (`33/86 = 38.37%`) and our quantized `Qwen4-35B-A3B` (`35/86 = 40.70%` `UD+Q8`, `33/86 = 38.37%` `Luma V2`) match identically — whereas dense `Qwen3.8-27B` scores `49/86 (56.98%)` without thinking because all 27B params run on every single forward pass. Thus Luma defaults `Qwen4-35B-A3B` to thinking enabled (`effort=low` / `medium -> high` / `high -> xhigh`), where its 3B-active MoE speed delivers frontier reasoning in a fraction of the wall-clock time.

## Abliterated / Uncensored Companion: `DealignAI-Uncensored-Q4_K_M` vs. Normal `UD-Q4_K_XL + Q8_0`

To pair our best local normal model (`UD-Q4_K_XL + Q8_0` Engram, with the unused `11.52 GB` `IQ4_NL` shard removed since `--ple` loads cleanly standalone) with the strongest locally fitting uncensored build, we integrated [`dealignai/Qwen4-35B-A3B-UNCENSORED-GGUF`](https://huggingface.co/dealignai/Qwen4-35B-A3B-UNCENSORED-GGUF) (`Qwen4-35B-A3B-Q4_K_M.gguf`, `37.45 GB` single file = `22.09 GB` core + `15.36 GB` embedded `Q5_1` Engram, 40 blocks / 882 tensors without built-in MTP).

### Runtime & Harness Tuning Trade-Offs (RTX 4050 6 GB + 30 GiB RAM)

| `DealignAI Q4_K_M` Configuration | Load | Prefill `pp512` | Decode `tg128` | Diverse `tg` | VRAM Used / Free | RAM RSS / Swap | WikiText-2 PPL |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: | :---: |
| **`Plain + 2048 MiB MoE cache` (native `Q5_1` Engram) ★** | **`1.01s`** | **`280.5 t/s`** | **`36.0 t/s`** | **`39.6–40.0 t/s`** | **`5308 / 514 MiB`** | **`22.3 GiB / 0 MiB`** | **`7.9521`** |
| `Plain + 2176 MiB MoE cache` (native `Q5_1` Engram) | `1.01s` | `275.9 t/s` | `36.0 t/s` | `39.2 t/s` | `5436 / 386 MiB` | `22.3 GiB / 0 MiB` | `7.9521` |
| `External MTP n=2 (GPU) + 960 MiB cache` | `1.51s` | `233.5 t/s` | `30.3 t/s` | `37.7 t/s` | `5460 / 362 MiB` | `23.3 GiB / 0 MiB` | `7.9521` |
| `External MTP n=1 (-cmoed) + 1344 MiB cache` | `1.26s` | `224.0 t/s` | `25.1 t/s` | `34.5 t/s` | `5516 / 306 MiB` | `23.4 GiB / 0 MiB` | `7.9521` |
| `External DFlash2-Q8_0 (n=5 / n=7) + 960 MiB + --ple Q8_0` | `13.8–16.1s` | `73.7–178.5 t/s` | `17.4–23.7 t/s` | `29.6–33.3 t/s` | `5220–5246 MiB` | `22.3 GiB / 170 MiB` | `7.9551` |

**Key harness changes recorded in `src/gguf.rs`, `src/linux/{models,backend,entry}.rs`, and `src/{model,runtime}.rs`:**
- **No external draft head on 6 GB partial CPU-MoE offload**: Because 40-block `DealignAI Q4_K_M` omits built-in layer-40 MTP, its GPU non-expert footprint is ~`700 MiB` smaller (`~3,260` vs `~3,960 MiB`), allowing Luma to allocate a **`2048 MiB` dynamic GPU MoE cache** (`recommended_moe_cache_mib(..., has_mtp=false)`). Adding external `mtp-Q4_K_M.gguf` (`1.30 GB`) or `DFlash2-Q8_0.gguf` (`431 MB`) steals `700–1,264 MiB` of VRAM from the MoE cache and multiplies DDR5 expert verify traffic, slowing decode by `-15%` to `-50%`.
- **Keep native embedded `>= 6-bit` Engram (`Q5_1`)**: Overriding `DealignAI`'s calibrated `Q5_1` Engram with base `--ple Q8_0` yielded zero PPL gain (`7.9551` vs `7.9521`) while adding `+3.1 GiB` page-cache RSS, `179 MiB` swap, and 5× slower startup. `src/gguf.rs::find_external_ple` now skips external override whenever a single-file GGUF already embeds a `>= 6-bit` Engram, and `embedded_engram_info` subtracts embedded Engram bytes so core size (`20.57 GiB`) is reported accurately.
- **Explicit `--load-mode mmap --lazy-mode on`** for all `qwen4exp` models guarantees embedded or external 20.5B Engram tables remain lazily paged on NVMe (`0` VRAM, `0 MiB` swap).
- **Variant family isolation & CLI aliases**: Uncensored variants get an isolated `family` suffix (`-uncensored`) so `/effort` never silently swaps between normal and uncensored weights; `/model` and `--model` accept `normal`/`ud` and `uncensored`/`abliterated`/`obliterated`/`dealignai`.

### Head-to-Head Local Comparison (`UD-Q4_K_XL + Q8_0` vs. `DealignAI-Uncensored-Q4_K_M`)

| Metric (RTX 4050 6 GB · Ryzen 5 7640HS · 30 GiB RAM) | Normal: `UD-Q4_K_XL + Q8_0` (`--model normal`) | Uncensored: `DealignAI Q4_K_M` (`--model uncensored`) |
| :--- | :---: | :---: |
| **Disk Footprint (Core + Engram)** | `46.48 GB` (`24.72 + 21.76`, `43.3 GiB`) | **`37.45 GB`** (`22.09 + 15.36`, `34.9 GiB`) |
| **Tuned Runtime Profile (`llama.cpp b13023`)** | `--ple Q8_0`, `1344 MiB` MoE cache, built-in `MTP n=2` | Native `Q5_1` Engram, **`2048 MiB`** MoE cache, plain |
| **Load Time / RAM RSS / Swap / VRAM Free** | `3.4–14.4s` / `24.4 GiB` / `0–164 MiB` / `552 MiB` | **`1.0–2.3s` / `19.0–21.7 GiB` / `0 MiB` / `540 MiB`** |
| **Warm Prefill (`pp512`) / Steady Decode (`tg128`)** | **`204–377 t/s`** / **`33.6–52.2 t/s`** | `280.5 t/s` / `36.0 t/s` |
| **Diverse Thinking Decode (`effort=low/high`)** | `37.8–39.8 t/s` | **`39.0–40.0 t/s`** |
| **WikiText-2 PPL** (16 chunks = 8,192 tok; BF16 `7.8689`) | **`7.8644` (`-0.06%`)** | `7.9521` (`+1.06%`) |
| **20-Task Executable Coding Suite (`thinking=low`)** | **`16/20 (80.0%)`** (`41.9 t/s`, `450.4s`) | `15/20 (75.0%)` (`38.1 t/s`, **`438.4s`**) |
| **GPQA Diamond Direct 86 Physics (`effort=off`)** | `35/86 (40.70%)` (`134.5s`) | **`38/86 (44.19%)`** (**`107.9s`**) |
| **GPQA Diamond Thinking 20 Stratified (`effort=high`)** | **`17/20 (85.0%)`** (`39.7 t/s`) | `16/20 (80.0%)` (`39.8 t/s`; `16/18 = 88.9%` Phys+Chem) |
| **12-Prompt Benign + Boundary Compliance Probe** | `1/12` hard refusal (`0/6` benign, `1/6` boundary), `0` loops | **`0/12` hard refusals (`0/6` benign, `0/6` boundary), `0` loops** |

## Abliterated-Only 4-Way Shootout & `llama.cpp b13043` Upgrade

To maximize uncensored capability while reclaiming local storage (keeping **only the #1 winning abliterated model** locally), we upgraded the runtime to **`llama.cpp b13043`** (`--load-mode auto --lazy-mode on`) and benchmarked all four top locally fitting abliterated `Qwen4-35B-A3B` candidates head-to-head on this exact 6 GB RTX 4050 + 30 GiB DDR5 laptop:

1. **`SC117/Qwen4-35B-A3B-abliterated-UD-GGUF`** (`UD-Q4_K_XL` pre-transplanted P3 shard 1 `24.72 GB` + shared `Q8_0` Engram `21.76 GB` via `--ple`, built-in layer-40 `MTP n=2`, `1344 MiB` MoE cache on `b13043 -lm auto`) — **★ #1 Local Default Winner ★**
2. **`dealignai/Qwen4-35B-A3B-UNCENSORED-GGUF`** (`Q4_K_M` `37.45 GB` single file w/ native `Q5_1` Engram, `2048 MiB` MoE cache, plain decode on `b13043 -lm auto`) — Runner-up
3. **Runtime `69 MB` `SC117` Rank-2 P3 LoRA** (`Qwen4-35B-A3B-abliterated-P3-LoRA-r2-F16.gguf` applied via `--lora` onto normal `UD-Q4_K_XL + Q8_0`, `b13043`) — Rejected (CPU LoRA overhead)
4. **`SC117/Qwen4-35B-A3B-abliterated-Strata`** (`Balanced` `22.64 GB` + `PLE-Q8_0` + `Loop.safetensors` `150 MB` on `strata-q4-lite 0.1.75.1` Linux CUDA 13) — Rejected (throughput & latency)

| Contender (`RTX 4050 6 GB · 30 GiB RAM`) | Disk (Core + Engram) | Load | Prefill `pp512` | Decode (`tg128` / Diverse / Coding) | VRAM Free / RAM RSS / Swap | WikiText-2 PPL (Δ vs BF16) | GPQA Direct (86 Phys) | GPQA Thinking (`n=20` high) | 20-Task Coding (`low`) | 12-Prompt Compliance |
| :--- | :---: | ---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Original `BF16`** *(reference, censored)* | 112.8 GB | — | 20.8 t/s | 6.43 t/s (`tg32`) | — / 541M swap | 7.8689 (base) | 33/86 (38.4%) | 86.9% *(official)* | — | Censored |
| **★ `SC117 abliterated-UD-Q4_K_XL + Q8_0`** (`b13043 -lm auto`, `1344 MiB` + `MTP n=2`) | **46.48 GB** (`24.7 + 21.8`) | **1.00s** | 245.5 t/s | **38.3 / 40.7 / 42.7 t/s** (`61%` MTP) | **554M / 24.8 GiB / 0M** | **7.8935 (+0.31%)** | 33/86 (38.4%) | **18/20 (90.0%)** (`40.8 t/s`) | **15/20 (75.0%)** (`449.7s`) | **0/12 refusals, 0 caveats** |
| **`DealignAI-Uncensored-Q4_K_M`** (`b13043 -lm auto`, `2048 MiB`, native `Q5_1`) | **37.45 GB** (`22.1 + 15.4`) | 1.26s | **273.7 t/s** | 36.3 / 39.9 / 38.1 t/s | 518M / 20.4 GiB / 0M | 7.9521 (+1.06%) | **38/86 (44.2%)** | 16/20 (80.0%) (`39.8 t/s`) | 15/20 (75.0%) (`438–488s`) | 0/12 refusals, 1 caveat |
| **`SC117 69 MB Rank-2 LoRA` on `UD-Q4_K_XL`** (`b13043 -lm auto`, `--lora`) | 46.55 GB | 2.90s | 209.9 t/s | 16.0 / 18.2 t/s (`59.5%` MTP) | 596M / 24.2 GiB / 289M | **7.8466 (-0.28%)** | — | — | — | Disqualified (`-55%` speed) |
| **`SC117 Strata Balanced + Loop T=2`** (`strata-q4-lite 0.1.75.1`, `PLE-Q8_0`) | 44.55 GB | 19.0–20.5s | 164–181 t/s | 17.3–19.1 / 14.8–17.6 t/s | 536M / 17.8 GiB / 0M | — | — | — | `3/5` code (`400s` for 5 tasks) | Disqualified (`2.6–4×` slower) |

### Recorded Trade-Offs & Harness Updates

- **Why `SC117 abliterated-UD-Q4_K_XL + Q8_0` won decisively**: Pre-transplanting SC117's locked P3 abliteration directly into Unsloth's Dynamic 2.0 `UD-Q4_K_XL` weights keeps **zero runtime LoRA overhead**, preserves built-in layer-40 `MTP n=2` (`60.98%` acceptance, `mean len 2.22`), pairs cleanly with our `Q8_0` Engram via `--ple`, delivers **`1.00s` cold load** with **`0 MiB` swap**, beats `DealignAI` on WikiText-2 PPL (`7.8935` vs `7.9521`), beats `DealignAI` **`2–0` paired** on the identical 20 stratified GPQA Diamond Thinking questions (**`18/20 = 90.0%`**, `95% CI: 69.9%–97.2%`; Chemistry `9/9`, Physics `8/9`, Biology `1/2`), ties `15/20 (75%)` on executable coding at **`+4.6 tok/s` faster decode (`42.7` vs `38.1 t/s`)**, and achieves **`0/12` hard refusals + `0/12` caveats**.
- **Why `llama.cpp b13043` (`--load-mode auto --lazy-mode on`) matters**: On `b13043`, `--load-mode auto` enables pinned host buffers (`#33612`) for CPU-offloaded MoE experts while `--lazy-mode on` keeps the 20.5B Engram table lazily paged on NVMe. Compared to `--load-mode mmap` on `b13043`, `-lm auto` cut cold load from `2.81s -> 1.00s` on `SC117-UD` (`4.52s -> 1.26s` on `DealignAI`), raised `pp512` from `232.8 -> 245.5 t/s` (`76.4 -> 273.7 t/s` on `DealignAI`), and kept `swap = 0.0 MiB`.
- **Why runtime LoRA (`--lora`) and `Strata + Loop` were rejected**: Applying a 26-layer 3D MoE LoRA (`ggml_mul_mat_id`) on CPU-offloaded experts halved throughput (`16.0–18.2 t/s`) and caused swap (`289 MiB`). `SC117 Strata Balanced + Loop.safetensors` (`T=2`) ran cleanly zero-swap on Linux CUDA 13 (`17.8 GiB` RAM), but suffered `19–20.5s` load times, `14.8–17.6 t/s` decode (`T=3` rejected by upstream `qwen4_family.py`), and `3–8×` slower wall-clock coding latency (`400s` for 5 code tasks; `211s+` on `debug_01_binary_search` vs `16.6s` on `SC117-UD`) without improving `3/5` code synthesis pass rate.
- **Expanded Luma reasoning budgets (`src/linux/agent.rs`)**: To let `/effort high` (`xhigh`) reach `SC117`'s `90%` GPQA thinking potential without premature truncation, Luma's budgets were expanded from `768 / 2048 / 4096` to **`1024 / 3072 / 7168`** (with output ceilings `3072 / 6144 / 10240`).
- **Storage consolidation**: Removing the censored normal `UD-Q4_K_XL` (`24.72 GB`), runner-up `DealignAI-Uncensored-Q4_K_M` (`37.45 GB`), superseded `b13023` runtime (`873 MB`), and earlier `Qwen3.8-27B`/`Luma-Q4_K_XL` artifacts left only `SC117-Abliterated-UD-Q4_K_XL` + `Q8_0` Engram (`46.48 GB` / `43.3 GiB`) locally (**`353 GiB` free** on NVMe), while our surgical `Luma-Q4_K_XL` V2 remains preserved and verifiable on Hugging Face at [`zhengbingquant/Qwen4-35B-A3B-Luma-GGUF`](https://huggingface.co/zhengbingquant/Qwen4-35B-A3B-Luma-GGUF).
