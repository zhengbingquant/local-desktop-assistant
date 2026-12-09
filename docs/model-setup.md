# Model and runtime

## How models are detected

The assistant reads each GGUF file's embedded metadata via the shared parser in `src/gguf.rs` (consumed by both `src/model.rs` on Windows and `src/linux/models.rs` on Linux) instead of guessing from file names:

| Metadata | Used for |
| :-- | :-- |
| `tokenizer.chat_template` contains `<think>` / `enable_thinking` | Reasoning on/off, sampling defaults, reasoning-effort request fields |
| `<arch>.nextn_predict_layers > 0` | A built-in MTP head is available for speculative decoding |
| `<arch>.context_length` | Upper bound for the context window |
| `general.sampling.*` | Recommended temperature / top-p / top-k when the GGUF ships them |
| `general.name` | Display name and the model identity given to the assistant |

The `/model` menu shows discovered model filenames and selects the exact file, including when several quantizations share the same model name. Discovery skips projectors, draft files, files under 100 MiB and downloads with an aria2 control file. Use `/model <filename>` to select a model by its installed name, or `luma --model /path/to/model.gguf` to select an explicit file.

## Supported models

### Qwen4-35B-A3B (default download, hybrid MoE + Q8_0 Engram)

- **SC117 variant used in the b13043 Linux study**: [`SC117/Qwen4-35B-A3B-abliterated-UD-GGUF`](https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-UD-GGUF) (`Qwen4-35B-A3B-abliterated-UD-Q4_K_XL-00001-of-00002.gguf`, `24.72 GB` pre-transplanted P3 abliterated core with built-in layer-40 MTP) paired automatically via `--ple` with `engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file` (`21.76 GB`, `0.0053` RMSE = `14.3×` lower error than `IQ4_NL`, loaded lazily via NVMe with `0` VRAM; `46.48 GB` / `43.3 GiB` total). On `llama.cpp b13043` with `--load-mode auto --lazy-mode on` and `1344 MiB` MoE cache + `MTP n=2`: **`1.00s` load, `0 MiB` swap, `40.7–42.7 tok/s` thinking/coding decode (`61%` MTP acceptance), `7.8935` WikiText-2 PPL (`+0.31%` vs. BF16), `18/20 (90.0%)` GPQA Diamond Thinking, `15/20 (75.0%)` 20-task coding, and `0/12` refusals + `0/12` caveats**.
- **Default download and optional rebuild**: `unsloth/Qwen4-35B-A3B-GGUF` `UD-Q4_K_XL` core (`24.72 GB`) + shared `Q8_0` Engram (`0.03793` KLD vs. BF16, `7.8644` PPL, `16/20` coding, `17/20` GPQA Thinking), or our published BF16-rebuilt surgical variant [`zhengbingquant/Qwen4-35B-A3B-Luma-GGUF`](https://huggingface.co/zhengbingquant/Qwen4-35B-A3B-Luma-GGUF) (`Luma-Q4_K_XL` V2, `25.21 GB` + `21.76 GB` `Q8_0`, `0.04000` KLD, `17/20 = 85%` coding; reproducible via `bash scripts/runtime.sh convert-qwen4`).
- **Single-file variant in the study**: [`dealignai/Qwen4-35B-A3B-UNCENSORED-GGUF`](https://huggingface.co/dealignai/Qwen4-35B-A3B-UNCENSORED-GGUF) (`37.45 GB` single file with embedded `Q5_1` Engram, `2048 MiB` MoE cache, plain decode, `7.9521` PPL, `16/20 = 80%` GPQA Thinking, `15/20 = 75%` coding). Smaller disk footprint (`−9 GB`), but outperformed by `SC117 abliterated-UD-Q4_K_XL + Q8_0` on PPL, GPQA Thinking (`2–0` paired), and coding speed (`42.7` vs `38.1 tok/s`).
- `python3 scripts/download.py qwen4` on Linux and `luma download qwen4` on Windows fetch the base UD-Q4_K_XL core and Q8_0 Engram. On Linux a new profile prefers SC117 only when its core is already installed in the standard location. Use an exact path to select a particular variant when several are installed.
- **Architecture**: `qwen4exp` hybrid MoE. 40 layers (`10 × [3 × Gated DeltaNet + 1 × Qwen Sparse Attention]`) + optional layer-40 MTP, 256 routed experts (8 active/token) + 1 shared expert, 20.5B per-layer Engram table (`per_layer_token_embd.weight`), 1M native context.
- **Runtime Tuning (`llama.cpp b13043`)**: Luma automatically launches partial-offload `qwen4exp` models with `--load-mode auto --lazy-mode on --fit off --n-gpu-layers 99 --cpu-moe --moe-cache-mib <auto> --moe-cache-cpu-share 0.95` (`1344 MiB` cache + built-in `MTP n=2` for 41-block builds; `2048 MiB` cache without external draft overhead for 40-block builds), physical-core decode threads, and `--batch-size 2048 --ubatch-size 512`. See [docs/qwen4-study.md](qwen4-study.md) for all ablations and trade-offs.

### Qwen3.8-27B (dense hybrid — Luma Surgical IMatrix)

- **Default GGUF (`27b`)**: `Qwen3.8-27B-Q4_K_M-imatrix.gguf`, 18,516,160,960 bytes (17.24 GiB), from [`blue1ambient/Qwen3.8-27B-Luma-GGUF`](https://huggingface.co/blue1ambient/Qwen3.8-27B-Luma-GGUF) (BF16 `ssm_beta_alpha`, `Q8_0` K/V/LM/MTP, BF16 imatrix; `−58.7%` KLD vs. naive `Q4_K_M`)
- **High-effort GGUF (`27b-q6`)**: `Qwen3.8-27B-Q6_K-imatrix.gguf`, 23,211,160,000 bytes (21.61 GiB), from [`blue1ambient/Qwen3.8-27B-Luma-GGUF`](https://huggingface.co/blue1ambient/Qwen3.8-27B-Luma-GGUF) (`−93.5%` KLD vs. naive `Q4_K_M`; auto-selected by `/effort high`)
- **Windows download**: `luma download 27b` (or `.\scripts\download-model.ps1`) and optionally `luma download 27b-q6` (SHA-256 verified)
- For a Linux rebuild from the 27B publisher snapshot, run `python3 scripts/download.py 27b`, `bash scripts/runtime.sh install-converter`, and `bash scripts/runtime.sh convert Q4_K_M`. Install the inference runtime separately with `bash scripts/runtime.sh install`. [Linux setup](linux.md)
- **Architecture**: `qwen35` hybrid. 48 Gated DeltaNet linear-attention layers + 16 full-attention layers (every 4th layer, so only 16 of 64 layers keep a KV cache) + 1 built-in MTP (multi-token prediction) layer.
- **License**: Apache 2.0 (inherited from `Qwen/Qwen3.8-27B`)

It does not fit in 6 GB of VRAM: about 12 of its 65 layers run on the GPU and the rest stream from system RAM, so generation is bound by memory bandwidth. The optional `-MTP` download (a separate 1.3 GB draft file) is not needed with the bundled llama.cpp build, which uses the MTP head inside the main GGUF.

### Qwen 2.5 Coder 7B Instruct (fast fallback)

- **GGUF**: `qwen2.5-coder-7b-instruct-q4_k_m.gguf`, 4,683,073,536 bytes (4.36 GiB), from [Qwen/Qwen2.5-Coder-7B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct-GGUF)
- **Download**: `.\scripts\download-coder-7b.ps1` (SHA-256 verified)
- **License**: Apache 2.0

With a q8_0 KV cache and a 512 MiB VRAM reserve it fits entirely on the GPU at 8K context. It is fast but much weaker at multi-step agent work than the 27B.

## Historical Windows laptop tuning

These measurements used an AMD Ryzen 5 7640HS (6 cores, 12 threads), 32 GB DDR5-5600 and a 6 GB RTX 4050 Laptop GPU on Windows 11. The original bring-up used llama.cpp `b11748`. The table records the 27B and 7B profiles used in that comparison. A later Linux study used `b12927` for its 27B imatrix quantization and benchmarks. Fresh inference installs use `b13023`. [27B quantization study](paper.md)

| Setting | Spills into RAM (27B) | GPU-resident (7B) | Old default |
| :-- | :-- | :-- | :-- |
| Context | 16K | 8K | 8K |
| KV cache | q8_0 | q8_0 | f16 |
| VRAM reserve (`--fit-target`) | 512 MiB | 512 MiB | 1024 MiB |
| Batch / micro-batch | 512 / 512 | 256 / 128 | 256 / 128 |
| CPU threads | ⅔ of logical cores (8) | llama.cpp default | 6 for the 27B |
| Speculative decoding | built-in MTP, 1-token draft | none (no MTP head) | none |

### Results

These figures were recorded with the system prompt and tool schemas used for the original llama.cpp tuning run. They predate the Rust port. The Windows model inspector in `src/model.rs` determines the active profile from the installed GGUF, detected hardware and user options.

#### Qwen3.8-27B

| | Before | After |
| :-- | --: | --: |
| First request (2,281 prompt tokens) | 35.3 s (64.6 tok/s) | 15.8 s (145 tok/s) |
| Each tool round (~750–880 new tokens) | 12–14 s | 6.0 s |
| Generation | 2.04 tok/s | 2.94 tok/s |
| Context window | 8K | 16K |

#### Qwen 2.5 Coder 7B

| | Before | After |
| :-- | --: | --: |
| GPU layers | 24 of 29 | 29 of 29 |
| Prefill | 824 tok/s | 1,756 tok/s |
| Generation | 19.0 tok/s | 36.8 tok/s |

### Experiments behind the choices (Qwen3.8-27B)

- **CPU threads** (`llama-bench`, 14 GPU layers): 6 → 2.24, 7 → 2.38, **8 → 2.54**, 10 → 2.47, 12 → 2.38 tok/s. Decode is memory-bound; a few SMT threads help, all 12 contend.
- **Micro-batch vs. prefill** (10 GPU layers): ub128 → 71, ub256 → 125, **ub512 → 182**, ub1024 → 266 tok/s. Weights that live in system RAM are copied to the GPU once per micro-batch, so bigger micro-batches amortize the PCIe transfer.
- **Micro-batch vs. GPU layers** (512 MiB reserve): ub128 → 14 layers, ub512 → 12, ub1024 → 10, ub2048 → 6. Generation at 14 / 12 / 10 layers: 2.54 / 2.47 / 2.38 tok/s.
- **MTP draft length** (256 tokens of code and reasoning): no speculation 2.42, **1 token 2.94** (95% accepted), 3 tokens 2.75 (76% accepted) tok/s. Verifying several draft tokens on the CPU-resident layers is compute-bound on six cores.
- **Context length**: 8K, 16K, and 32K fit the same number of GPU layers. The hybrid model's KV cache is small and mostly sits with the CPU-resident layers.
- **Prompt cache**: llama.cpp's default context checkpoints already reuse the cache across agent rounds on this hybrid model (only the new tokens are processed), so no checkpoint tuning is needed.

### Trade-offs

- **ub512 over ub1024**: 1024 prefills 46% faster but costs two more GPU layers (about 4% slower generation). Generation dominates a typical 27B agent turn, so 512 is the better balance.
- **512 MiB VRAM reserve** instead of llama.cpp's 1 GiB: buys two GPU layers. On this laptop the RTX 4050 drives no display and idles at about 300 MiB used. If another program needs VRAM, launch with `-GPUReserveMiB 1024`.
- **q8_0 KV cache**: halves KV memory with negligible quality loss. Compare with `-KVCacheType f16`.
- **16K context for the 27B**: costs no GPU layers and about 0.5 GiB of RAM, and halves how often older turns must be summarized.
- **⅔-of-cores heuristic**: measured on one 6-core SMT CPU. Override with `-CPUThreads`.

## Runtime and download

- **Inference**: standalone `llama.cpp`; Ollama is not required. `.\scripts\install-runtime.ps1` (or `luma install-runtime`) downloads the pinned build (`b13023`, CUDA 13) into `runtime\llama.cpp` and checks the SHA-256 digests GitHub publishes. Use `-Backend cuda-12` for older NVIDIA drivers, `-Backend vulkan` or `-Backend cpu` without an NVIDIA GPU, and `-Tag latest -Force` to upgrade. On Linux, `bash scripts/runtime.sh install` installs the pinned `b13023` CUDA 13.5 runtime. With standard install paths, a new Linux profile prefers an already-installed `b13043`. The separate Linux `install-converter` command uses `b12927` for the 27B rebuild.
- **Entry point**: `llama-server` / `llama-server.exe`, launched by the Rust controller, bound to `127.0.0.1` on a temporary port with a per-session API key.
- **Server config**: Web UI disabled (`--no-ui`), built-in agent tools disabled (`--no-agent`), `--offline`, and `--no-reasoning-preserve` set on both platforms. The Rust controller calls the chat-completions endpoint locally. Weights and runtime setup are available through `luma download` / `luma install-runtime` on Windows and `scripts/download.py` / `scripts/runtime.sh` on Linux. The old PowerShell scripts forward to the Rust binary.
- **Plain chat**: `.\scripts\start-cli.ps1 [-Model auto|27b|7b]` gives a direct chat without workspace tools.
- Models, caches, and runtime binaries are machine-local and excluded from Git.
