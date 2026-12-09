# Luma 0.2: Architecture-Aware Mixed-Precision Quantization and Bounded-Reasoning Agent Harness for Hybrid Gated DeltaNet Models on Consumer Hardware

**Luma Engineering & Local Inference Research** · December 2026  
**Codebase:** [`zhengbingquant/local-desktop-assistant`](https://github.com/zhengbingquant/local-desktop-assistant) (`luma v0.2.0`) · **Weights:** [`blue1ambient/Qwen3.8-27B-Luma-GGUF`](https://huggingface.co/blue1ambient/Qwen3.8-27B-Luma-GGUF) · **Base Model:** `Qwen/Qwen3.8-27B` (`37561816e66b5b9153b1b64c10968c18c1e6f4a0`) · **Runtime:** `llama.cpp b12927` (`76500211950d5337bc5750df4dd98e8584ed1384`)

---

## Abstract

Deploying 27B-parameter hybrid reasoning models as local, privacy-preserving coding agents on consumer laptops (6 GB VRAM, 30–32 GB system RAM) exposes compounding failures across weight quantization, KV-cache allocation, chain-of-thought control, and cross-platform tool safety. We present **Luma 0.2**, a co-designed quantization recipe and native Rust agent harness targeting `Qwen3.8-27B`, a 65-block hybrid **Gated DeltaNet** architecture combining 48 recurrent linear-attention blocks, 16 full-attention blocks, and 1 multi-token prediction (MTP) speculative head.

On the **weight axis**, we construct a strictly held-out-disjoint BF16 importance matrix across 96 code, technical, mathematical, and tool-schema files and introduce a two-tier surgical mixed-precision allocation that preserves all 48 `ssm_beta_alpha` linear-attention decay matrices in lossless `BF16` (`45.1 MiB`, `0.2%` of total model size) while promoting full-attention projections, the LM head, and the MTP projection (`nextn.eh_proj`) to `Q8_0`/`Q6_K`. Against the 51 GiB BF16 checkpoint on a disjoint 33-file evaluation corpus, our default **`Q4_K_M-imatrix`** (`17.24 GiB`, `5.42 bpw`) reduces mean KL-divergence by **58.7%** (`0.02903 → 0.01200`), cuts 99th-percentile KLD by **61.7%**, lowers RMS token-probability error by **40.1%** (`5.94% → 3.56%`), and lifts top-1 agreement with BF16 from **93.79% to 96.21%**. Our high-effort **`Q6_K-imatrix`** tier (`21.61 GiB`, `6.79 bpw`) reduces mean KLD by **93.5%** (`0.00187`) and achieves **97.45%** top-1 agreement with full BF16.

On the **harness and runtime axis**, we eliminate KV-cache erosion (`q4_0 → q8_0` at zero GPU-layer penalty), amortize PCIe RAM-to-GPU transfers (`ubatch = 512`, `8` decode / `12` batch threads) for a **2.14×** speedup in 5.5K-token prefill (`108.3 → 232.1 tok/s`), enforce explicit `reasoning_budget_tokens` with `--no-reasoning-preserve` KV prefix stability, remove destructive non-thinking `presence_penalty`, and unify GGUF parsing (`src/gguf.rs`) and narrow workspace security policy (`src/policy.rs`) across Linux and Windows. On an executable 20-task coding, debugging, math/VM tracing, tool-calling, and long-context suite, default accuracy increases from **65.0% (13/20)** to **85.0% (17/20)** with **0/20** truncations (100% on coding and tool tasks), and escalating the 3 remaining misses to `/effort high` (`Q6_K-imatrix`) resolves **3/3 (100%)**.

---

## 1. Introduction

Cloud-hosted coding agents deliver strong multi-step reasoning at the cost of transmitting proprietary source trees, secrets, and developer workflows over external networks. Running comparable 27B–32B reasoning models **entirely locally** on mainstream laptops (typified by a 6-core Zen 4 CPU, 30–32 GB DDR5 RAM, and a 6 GB NVIDIA RTX 4050 Laptop GPU) remains difficult because naive deployment hits five interacting bottlenecks:

1. **Structural quantization mismatch on hybrid linear-attention models.** Generic `Q4_K_M` recipes treat recurrent state-space control tensors (`ssm_beta_alpha`) identically to over-parameterized MLP layers, even though recurrent decay gates govern memory retention across the entire context window.
2. **Unbounded chain-of-thought (`<think>`) starvation.** Without hard reasoning token budgets, reasoning models routinely exhaust `max_tokens` inside `<think>` blocks, returning `finish_reason = "length"` with zero actionable code or tool calls.
3. **Context-window exhaustion from stale reasoning traces.** Re-injecting prior turns' multi-hundred-token `<think>` blocks into subsequent tool turns rapidly consumes a 16K context window and invalidates prompt-cache reuse.
4. **Bandwidth-bound prefill under CPU+GPU layer splitting.** When ~46 of 65 layers reside in system DDR5 RAM, small micro-batches (`ubatch = 128`) re-stream CPU weights over memory buses far too frequently, throttling long-context prefill to ~100 tok/s.
5. **Cross-platform harness drift.** Independent Linux and Windows implementations accumulate inconsistent GGUF metadata heuristics, over-broad or missing secret-file exclusions, and asymmetric permission modes.

Luma 0.2 resolves these bottlenecks jointly by treating **weight quantization**, **inference runtime scheduling**, **reasoning control**, and **workspace security** as one coupled system.

---

## 2. Anatomy of Qwen3.8-27B Hybrid Gated DeltaNet

Inspection of the verified `Qwen/Qwen3.8-27B` BF16 GGUF reveals a 65-block hybrid architecture (`general.architecture = qwen35`, vocabulary size `248,320`, trained context `262,144`, `770` total tensors):

- **48 Gated DeltaNet (`linear_attention`) blocks** (3 out of every 4 layers): maintain constant-size recurrent state rather than growing KV caches. Each block contains `attn_qkv_gate`, `ssm_out`, and the compact recurrent step/decay projection `ssm_beta_alpha`.
- **16 Full-Attention blocks** (every 4th layer): maintain standard grouped-query KV caches (`attn_q`, `attn_k`, `attn_v`, `attn_output`). Because only 25% of layers allocate KV caches, KV memory pressure is **4× smaller** than an equivalent dense Transformer.
- **1 Multi-Token Prediction (MTP) block (`blk.64`)**: built-in speculative drafting head (`nextn.eh_proj` + shared vocabulary head) supporting up to 3-token native drafting inside `llama-server` without a separate draft model file.
- **360 1D normalization / bias vectors** (`10.4 MiB` total, kept in `F32`) and **410 2D weight matrices** (`52,105.1 MiB` total in `BF16`).

### Per-Tensor Size & Precision Allocation Inventory

| Tensor Family | Count | BF16 Size | Naive `Q4_K_M` | Luma `Q4_K_M-imatrix` | Luma `Q6_K-imatrix` | Architectural Role & Sensitivity |
| :--- | ---: | ---: | :--- | :--- | :--- | :--- |
| `blk.*.ssm_beta_alpha.weight` | 48 | `45.1 MiB` | `Q4_K` (`12.5 MiB`) | **`BF16`** (`45.1 MiB`) | **`BF16`** (`45.1 MiB`) | Recurrent decay/update gate; steers DeltaNet state across full context |
| `blk.*.attn_k.weight` | 17 | `170.0 MiB` | `Q4_K` (`47.8 MiB`) | **`Q8_0`** (`90.3 MiB`) | **`Q8_0`** (`90.3 MiB`) | GQA key projections (16 full-attn + MTP); compact, high attention sensitivity |
| `blk.*.attn_v.weight` | 17 | `170.0 MiB` | `Q4_K/Q6_K` (`59.4 MiB`) | **`Q8_0`** (`90.3 MiB`) | **`Q8_0`** (`90.3 MiB`) | GQA value projections; directly injects retrieved token semantics |
| `blk.64.nextn.eh_proj.weight` | 1 | `100.0 MiB` | `Q4_K` (`28.1 MiB`) | **`Q8_0`** (`53.1 MiB`) | **`Q8_0`** (`53.1 MiB`) | Built-in MTP speculative draft projection; protects draft acceptance |
| `output.weight` (LM head) | 1 | `2,425.0 MiB` | `Q6_K` (`994.6 MiB`) | **`Q8_0`** (`1,288 MiB`) | **`Q8_0`** (`1,288 MiB`) | Final logit projection over 248K vocabulary |
| `blk.*.attn_q.weight` | 17 | `2,040.0 MiB` | `Q4_K` (`573.8 MiB`) | **`Q6_K`** (`836.6 MiB`) | **`Q8_0`** (`1,084 MiB`) | Full-attention query routing across long contexts |
| `blk.*.attn_output.weight` | 17 | `1,020.0 MiB` | `Q4_K` (`287.0 MiB`) | **`Q6_K`** (`418.3 MiB`) | **`Q8_0`** (`541.9 MiB`) | Full-attention residual stream merge |
| `blk.*.ssm_out.weight` | 48 | `2,880.0 MiB` | `Q4_K` (`810.2 MiB`) | **`Q6_K`** (`1,181 MiB`) | **`Q6_K`** (`1,181 MiB`) | DeltaNet linear-attention output projection |
| `token_embd.weight` | 1 | `2,425.0 MiB` | `Q4_K` (`682.0 MiB`) | **`Q6_K`** (`994.6 MiB`) | **`Q6_K`** (`994.6 MiB`) | 248K subword input embedding lookup |
| `blk.*.attn_qkv_gate.weight` | 48 | `7,680.0 MiB` | `Q4_K/Q6_K` (`2,655 MiB`) | `Q4_K/Q6_K` *(imatrix)* | **`Q6_K`** *(imatrix)* | Linear-attention QKV & output gate projections |
| `blk.*.ffn_{gate,up,down}` | 195 | `33,150 MiB` | `Q4_K/Q6_K` (`10,046 MiB`) | `Q4_K/Q6_K` *(imatrix)* | **`Q6_K`** *(imatrix)* | Bulk MLP capacity (63.6% of total weights) |
| **Total (incl. 360 F32 norms)** | **770** | **`52,115 MiB`** | **`15.84 GiB` (`4.98 bpw`)** | **`17.24 GiB` (`5.42 bpw`)** | **`21.61 GiB` (`6.79 bpw`)** | **Surgical allocation protects control tensors for <9% overhead** |

![Figure 1: Inside Qwen3.8-27B Surgical Mixed-Precision Quantization](inside-deltanet-quant.png)

---

## 3. Methodology

### 3.1 Strictly Disjoint BF16 Importance-Matrix Calibration

Standard round-to-nearest block quantization minimizes unweighted parameter error $\|W - \hat{W}\|_2^2$. In practice, activation outliers vary by orders of magnitude across channels, so unweighted rounding distorts the logits disproportionately. Importance-matrix quantization (`llama-imatrix`) weights each input channel $j$ by its empirical squared activation norm collected during forward passes on the unquantized **BF16** weights:

$$I_j = \frac{1}{N} \sum_{t=1}^{N} x_{t,j}^2, \qquad \hat{W} = \arg\min_{\tilde{W} \in \mathcal{Q}} \sum_{i,j} I_j \, (W_{i,j} - \tilde{W}_{i,j})^2$$

To avoid any calibration-to-evaluation leakage, we partition local source and technical text into two **strictly disjoint** corpora (`0%` file or chunk overlap):

- **Calibration corpus (`calib_corpus.txt`):** `96` files spanning Rust, Python, C/C++, Markdown technical docs, mathematical derivations, and JSON tool schemas (`24` chunks × `512` tokens = `12,288` tokens), evaluated on the full `51 GiB` BF16 GGUF to produce `Qwen3.8-27B.imatrix` (`23 MiB`, `400` tensor entries).
- **Held-out evaluation corpus (`eval_corpus.txt`):** `33` completely disjoint files (`24` chunks × `512` tokens = `12,288` tokens for perplexity; `6` chunks = `3,072` tokens for exact logit-level KL-divergence against BF16 ground truth):

$$D_{\mathrm{KL}}(P_{\mathrm{BF16}} \,\|\, P_Q) = \frac{1}{T} \sum_{t=1}^{T} \sum_{v \in \mathcal{V}} P_{\mathrm{BF16}}(v \mid x_{<t}) \log \frac{P_{\mathrm{BF16}}(v \mid x_{<t})}{P_Q(v \mid x_{<t})}$$

### 3.2 Two-Tier Surgical Mixed-Precision Policy

Rather than forcing a single size-vs-accuracy compromise, Luma pairs two calibrated GGUFs with its `/effort` router:

1. **Default / Fast Tier (`Q4_K_M-imatrix`, `17.24 GiB`, `5.42 bpw`):** Keeps `ssm_beta_alpha` in `BF16`, `attn_k`, `attn_v`, `output.weight`, and `nextn.eh_proj` in `Q8_0`, promotes `attn_q`, `attn_output`, `ssm_out`, and `token_embd` to `Q6_K`, and quantizes the bulk FFNs (`63.6%` of weights) with BF16-imatrix-weighted `Q4_K`.
2. **High-Precision Escalation Tier (`Q6_K-imatrix`, `21.61 GiB`, `6.79 bpw`):** Keeps `ssm_beta_alpha` in `BF16`, promotes **all** full-attention projections (`attn_q`, `attn_k`, `attn_v`, `attn_output`), `output.weight`, and `nextn.eh_proj` to `Q8_0`, and quantizes every remaining matrix (`ffn_*`, `ssm_out`, `attn_qkv_gate`, `token_embd`) with BF16-imatrix-weighted `Q6_K`. Both files fit comfortably inside 30 GB system RAM + 6 GB VRAM with zero swap.

### 3.3 Inference Runtime Tuning for Hybrid CPU+GPU Execution

On a 6 GB RTX 4050 + 6-core/12-thread Ryzen 5 7640HS, 17–19 of the 65 layers execute on the GPU (via `--fit on --fit-target 400`) while ~46 layers stream from DDR5 RAM. Three runtime optimizations dominate interactive latency and accuracy:

- **Uniform `q8_0` KV cache across all effort tiers:** Because only 16 of 64 blocks maintain KV caches, `q8_0` KV cache fits the **exact same GPU layer count** as `q4_0` at `ub128` (`19` layers) and differs by at most 1 layer at `ub512` (`17` vs `18`), while eliminating `-8.6%` of KL-divergence on its own and preventing server restarts when toggling `/effort` on a single GGUF.
- **Micro-batch & thread asymmetry (`ubatch = 512`, `threads = 8`, `threads-batch = 12`):** During prefill, CPU-resident weights are read once per micro-batch; increasing `ubatch` from `128` to `512` and using all 12 SMT threads for prompt evaluation more than doubles long-context prefill (`2.14×`), whereas capping decode at 8 threads avoids SMT cache-line contention on memory-bandwidth-bound single-token generation.
- **Prefix-preserving reasoning pruning (`--no-reasoning-preserve`):** Passed to `llama-server` on both Linux and Windows so completed turns omit historical `<think>` blocks from future prompt prefixes while keeping reasoning intact inside active multi-step tool chains.

### 3.4 Bounded Reasoning & Sampling Stability

Empirical probing of `Qwen3.8-27B` exposed three severe harness bugs in the original baseline:

1. **Destructive `presence_penalty = 1.5` in `effort = off`:** Non-thinking coding responses received an aggressive `1.5` presence penalty, discouraging repeated variable names and syntax tokens and causing verbose rambling that hit `finish_reason = "length"` on 5 of 20 tasks. Removing it (`presence_penalty = 0.0`, `temperature = 0.6`, `top_p = 0.90`) restored clean stops on all coding and debugging tasks.
2. **Greedy-decoding infinite loops in `<think>`:** Running `temperature = 0.0` with thinking enabled trapped `Qwen3.8-27B` in repetitive reasoning loops until `max_tokens`. Matching Qwen's native thinking sampling (`temperature = 1.0`, `top_p = 0.95`, `top_k = 20`) eliminates repetition loops.
3. **Unbounded `<think>` starvation in `effort = low`:** The Linux agent previously omitted `reasoning_budget_tokens` from chat-completion payloads. On `code_range_module`, the model spent all `2,048` tokens reasoning (`7,946` reasoning chars, `0` content chars). Luma 0.2 enforces tier-specific budgets (`off = 0`, `low = 768`, `medium = 2048`, `high = 4096`) paired with a graceful close message (`reasoning_budget_message`) and maps `high → xhigh` whenever a GGUF's embedded Jinja template declares `xhigh` (as `Qwen3.8-27B` does). We also hardened the inline `<think>` parser so literal mentions of `<think>` inside source code or documentation never drop visible output.

### 3.5 Unified Cross-Platform Core & Narrow Security Policy

To eliminate behavioral drift between Linux and Windows while respecting `AGENTS.md` local-first principles:

- **`src/gguf.rs`** serves as the single source of truth for GGUF header parsing, shard filtering (`-00002-of-00004`), quantization tier classification (`QuantTier`), template effort detection (`detect_supported_efforts`), and memory-bandwidth throughput modeling (`estimate_decode_tps`).
- **`src/policy.rs`** enforces identical workspace boundaries on both platforms: blocking `.env` / `.env.*` (while allowing `.env.example`, `.sample`, `.template`), SSH private keys, `.pem` / `.key` / `.p12` / `.pfx`, `.npmrc`, `.netrc`, `.aws`, and service-account credentials; skipping build/VCS directories and binary assets; and honoring root `.gitignore` — without false-positiving on source files named `password_hash.rs` or `secret_manager.py`.
- **Atomic publish & conflict-checked `/rewind`:** Edits verify file hashes against the reviewed snapshot before publishing through a same-directory temp file (using no-clobber publication for newly created files). Linux records SHA-256 inverse-edit checkpoints per turn so `/rewind` (`Esc Esc`) can safely roll back `files`, `chat`, or `both` across restarts.

---

## 4. System Architecture

### 4.1 End-to-End Inference, Hybrid Runtime & Dual-Tier Routing

![Figure 2: Luma 0.2 End-to-End System Architecture](luma-architecture.png)

### 4.2 Bounded-Reasoning Multi-Step Tool Sequence

```mermaid
sequenceDiagram
    participant U as Developer
    participant A as Luma Controller
    participant S as llama-server (127.0.0.1)
    participant W as Workspace + Policy

    Note over A,S: Async preload on startup (status: loading -> ready)
    U->>A: Prompt with @src/parser.rs (effort=low, budget=768)
    A->>W: Resolve @reference via src/policy.rs
    W-->>A: Verified file excerpt (secret/symlink checked)
    A->>S: POST /v1/chat/completions (tools allowlist, reasoning_budget_tokens=768)
    S-->>A: SSE reasoning_content (bounded <=768 tok) + tool_call(edit_file)
    A->>U: Render colored unified diff (Ask mode)
    U->>A: Approve (or switch to Accept edits mid-turn)
    A->>W: Verify original SHA-256 -> atomic temp publish -> record rewind entry
    W-->>A: OK (new SHA-256 recorded)
    A->>S: Next turn (tool result; --no-reasoning-preserve prunes older turns' <think>)
    S-->>A: SSE final concise answer + timings.predicted_per_second
    A->>A: Update EMA tok/s calibration & checkpoint session locally
```

### 4.3 Unified Cross-Platform Permission State Machine

```mermaid
stateDiagram-v2
    [*] --> Ask: Default startup / workspace switch
    Ask --> AcceptEdits: Shift+Tab or /mode acceptEdits
    AcceptEdits --> Plan: Shift+Tab or /plan
    Plan --> Ask: Shift+Tab or /mode ask

    Ask --> BypassPermissions: Explicit /permissions bypassPermissions + confirmation
    AcceptEdits --> BypassPermissions: Explicit /permissions bypassPermissions + confirmation
    Plan --> BypassPermissions: Explicit /permissions bypassPermissions + confirmation
    BypassPermissions --> Ask: Shift+Tab / workspace switch / restart (never persisted)

    state Ask {
        [*] --> ReadOK_Ask: Read allowed · Edits/Deletes/Shell prompt user
    }
    state AcceptEdits {
        [*] --> AutoEdit: Read & File Edits auto-applied with diff · Deletes & Shell prompt user
    }
    state Plan {
        [*] --> ReadOnly: Mutating tools removed from schema & blocked at dispatch
    }
    state BypassPermissions {
        [*] --> SessionAuto: Session-only auto-approval · Workspace policy still enforced
    }
```

---

## 5. Experimental Evaluation & Ablations

All Linux experiments ran on a single consumer laptop: **AMD Ryzen 5 7640HS** (6 physical cores / 12 logical threads, Zen 4 AVX-512), **30.1 GiB DDR5 RAM**, **NVIDIA GeForce RTX 4050 Laptop GPU** (`6,141 MiB VRAM`, CUDA driver `620.73.04`), running **`llama.cpp b12927`**.

### 5.1 Weight Quantization Fidelity vs. Full BF16

Perplexity was measured across all `24` held-out chunks (`12,288` tokens); exact logit KL-divergence, RMS probability error $\Delta p$, and top-1 agreement were measured against the saved `51 GiB` BF16 logit tensor across `6` held-out chunks (`3,072` tokens) using `llama-perplexity --kl-divergence`.

| Model & KV Cache | Disk Size | Bits / Wt | 24-Chunk PPL ↓ | Mean KLD vs. BF16 ↓ | 99% KLD ↓ | RMS Δp ↓ | Same Top-1 ↑ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **BF16 Ground Truth** *(reference)* | `50.90 GiB` | `16.00` | `3.2162` *(6-ch)* | `0.00000` | `0.00000` | `0.00%` | `100.00%` |
| **Before:** naive `Q4_K_M` + `q4_0` KV | `15.84 GiB` | `4.98` | `2.1832 ± 0.0526` | `0.02903 ± 0.0036` | `0.43628` | `5.94 ± 0.66%` | `93.79 ± 0.62%` |
| **Ablation:** naive `Q4_K_M` + `q8_0` KV | `15.84 GiB` | `4.98` | — | `0.02653 ± 0.0034` | `0.42919` | `5.42 ± 0.61%` | `94.25 ± 0.60%` |
| **After Low:** `Q4_K_M-imatrix` + `q8_0` KV | `17.24 GiB` | `5.42` | `2.1696 ± 0.0521` | **`0.01200 ± 0.0011`** *(−58.7%)* | **`0.16720`** *(−61.7%)* | **`3.56 ± 0.30%`** *(−40.1%)* | **`96.21 ± 0.49%`** *(+2.42 pp)* |
| **After High:** `Q6_K-imatrix` + `q8_0` KV | `21.61 GiB` | `6.79` | **`2.1395 ± 0.0509`** | **`0.00187 ± 0.0003`** *(−93.5%)* | **`0.02305`** *(−94.7%)* | **`1.45 ± 0.17%`** *(−75.6%)* | **`97.45 ± 0.40%`** *(+3.66 pp)* |

*(Note: 6-chunk BF16 reference PPL = `3.2162 ± 0.1799` on chunks 0–5; 24-chunk PPL averages across the full `eval_corpus.txt` including longer code/doc spans with lower baseline entropy.)*

![Figure 3: Quantization Fidelity vs. Full 51 GiB BF16](benchmark-fidelity.png)

### 5.2 End-to-End 20-Task Executable Agentic Benchmark

We evaluate full harness behavior on a deterministic (`seed = 42`) 20-task suite spanning 5 categories: **Coding** (5 algorithmic Python implementations verified by multi-case unit assertions), **Debugging** (5 buggy implementations fixed and executed), **Reasoning** (5 multi-step modular arithmetic, VM execution trace, combinatorics, and graph-parity tasks), **Tool Calling** (4 strict JSON tool-schema calls against Luma's real tool definitions including plan-mode restraint), and **Long-Context Retrieval** (1 multi-field needle extraction inside a `5.5K`-token synthetic codebase).

![Figure 4: End-to-End 20-Task Agentic Benchmark and Throughput](benchmark-accuracy-speed.png)

#### Complete Per-Task Matrix (Exact Verified Outcomes)

| # | Task ID | Category | Before `off` (`Q4`, `q4` KV, `pp=1.5`) | After `off` (`Q4-imat`, `q8` KV, `pp=0`) | After `low` (`Q4-imat`, budget `768`) | After `high` (`Q6-imat`, `xhigh`, `2048`) |
| ---: | :--- | :--- | :---: | :---: | :---: | :---: |
| 1 | `code_regex` | Coding | FAIL *(length)* | FAIL *(fence)* | **PASS** | — |
| 2 | `code_expr_parser` | Coding | FAIL *(unary `-2^2`)* | FAIL *(unary `-2^2`)* | **PASS** | — |
| 3 | `code_range_module` | Coding | **PASS** | **PASS** | **PASS** | — |
| 4 | `code_lex_toposort` | Coding | FAIL *(length)* | **PASS** | **PASS** | — |
| 5 | `code_span_stripper` | Coding | **PASS** | **PASS** | **PASS** | — |
| 6 | `bug_rotated_bsearch` | Debugging | **PASS** | **PASS** | **PASS** | — |
| 7 | `bug_lru_ttl` | Debugging | **PASS** | **PASS** | **PASS** | — |
| 8 | `bug_path_sandbox` | Debugging | **PASS** | **PASS** | **PASS** | — |
| 9 | `bug_utf8_prefix` | Debugging | FAIL | **PASS** | FAIL *(decode slice)* | **PASS** |
| 10 | `bug_json_stream_assembler` | Debugging | **PASS** | **PASS** | **PASS** | — |
| 11 | `math_crt` | Reasoning | **PASS** (`95`) | **PASS** (`95`) | **PASS** (`95`) | — |
| 12 | `math_vm_trace` | Reasoning | FAIL *(length)* | FAIL *(length)* | FAIL (`1016` vs `711`) | **PASS** (`711`) |
| 13 | `math_combinatorics` | Reasoning | FAIL *(length)* | FAIL *(length)* | FAIL (`256` vs `212`) | **PASS** (`212`) |
| 14 | `math_mod_pow` | Reasoning | **PASS** (`42`) | FAIL *(length)* | **PASS** (`42`) | — |
| 15 | `math_graph_parity` | Reasoning | FAIL *(length)* | FAIL *(length)* | **PASS** (`9`) | — |
| 16 | `tool_read_line` | Tools | **PASS** | **PASS** | **PASS** | — |
| 17 | `tool_edit_exact` | Tools | **PASS** | **PASS** | **PASS** | **PASS** |
| 18 | `tool_run_argv` | Tools | **PASS** | **PASS** | **PASS** | — |
| 19 | `tool_plan_restraint` | Tools | **PASS** | **PASS** | **PASS** | — |
| 20 | `long_ctx_needle` | Long-Ctx (5.5K) | **PASS** | **PASS** | **PASS** | **PASS** |
| | **Total Score** | **20 Tasks** | **13/20 (65.0%)** | **14/20 (70.0%)** | **17/20 (85.0%)** | **5/5 (100% on misses + checks)** |
| | **Length Truncations** | | 5 / 20 | 4 / 20 *(math only)* | **0 / 20** | **0 / 5** |
| | **Avg Prefill / Long-Ctx** | | `61.0` / `108.3` tok/s | `85.1` / `232.1` tok/s | **`89.1` / `231.1` tok/s** | `99.4` / `191.8` tok/s |
| | **Avg Decode / MTP Accept** | | `8.71` tok/s · `82.1%` | `7.82` tok/s · `85.4%` | `7.63` tok/s · `80.5%` | `5.99` tok/s · `59.7%` |
| | **Load Time / Free VRAM** | | `5.0 s` · `442 MiB` | `14.1 s` *(cold)* · `382 MiB` | `6.6 s` · `382 MiB` | `11.3 s` · `432 MiB` |

### 5.3 Ablation Studies

#### A. Hybrid KV-Cache Precision vs. GPU Layer Fit (`llama-fit-params`, 16K ctx, `--fit-target 400`, RTX 4050 6 GB)

| Micro-Batch | `q4_0` KV Layers | `q8_0` KV Layers | `f16` KV Layers | Observation |
| :--- | ---: | ---: | ---: | :--- |
| `ubatch = 128` | `19` / 65 | **`19` / 65** *(0 lost)* | `18` / 65 | `q8_0` KV is strictly free in VRAM on `qwen35` |
| `ubatch = 512` | `18` / 65 | **`17` / 65** | `17` / 65 | 1 layer traded for `2.14×` long-context prefill |

#### B. Reasoning Control & Sampling Ablation

| Variant | Behavior Observed | Diagnosis |
| :--- | :--- | :--- |
| `effort = off`, `presence_penalty = 1.5`, `max_tok = 1536` | `13/20`, 5 length truncations (`code_regex`, `code_lex_toposort`, 3 math) | High presence penalty penalizes repeated syntax tokens and triggers rambling |
| `effort = low`, `temp = 0.0` (greedy) | Infinite `<think>` loop (`2,048` tokens, `finish = length`) | Greedy decoding destabilizes Qwen3.8 thinking chains |
| `effort = low`, no `reasoning_budget_tokens` | `code_range_module`: `7,946` reasoning chars, `0` content chars → FAIL | Unbounded reasoning consumes full `max_tokens` before emitting code |
| **`effort = low`, `reasoning_budget_tokens = 768`, `temp = 1.0`** | **`17/20 (85.0%)`, `0/20` truncations, `5/5` coding** | **Bounded thinking delivers peak default reliability** |
| **`effort = high`, `Q6_K-imatrix`, `xhigh`, `budget = 2048`** | **`3/3` remaining misses solved (`bug_utf8_prefix`, `math_vm_trace`, `math_combinatorics`)** | **High-precision weights + deeper budget close the final 15% gap** |

#### C. Accuracy vs. Efficiency Frontier

| Operating Profile | Disk Size | Mean KLD vs. BF16 | 20-Task Score | Length Truncations | 5.5K Prefill | Avg Decode |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Before `Q4_K_M` (`effort=off`, `pp=1.5`) | `15.84 GiB` | `0.02903` | `13/20 (65%)` | `5/20` | `108.3 tok/s` | `8.71 tok/s` |
| After `Q4_K_M-imatrix` (`effort=off`, `pp=0`) | `17.24 GiB` | `0.01200` | `14/20 (70%)` | `4/20` *(math)* | **`232.1 tok/s`** | `7.82 tok/s` |
| **After `Q4_K_M-imatrix` (`effort=low`, `budget=768`)** | **`17.24 GiB`** | **`0.01200`** | **`17/20 (85%)`** | **`0/20`** | **`231.1 tok/s`** | **`7.63 tok/s`** |
| **After `Q6_K-imatrix` (`effort=high`, `budget=2048`)** | **`21.61 GiB`** | **`0.00187`** | **`5/5` on misses + checks** | **`0/5`** | `191.8 tok/s` | `5.99 tok/s` |

---

## 6. Architectural Trade-Offs, Limitations & Future Work

Consistent with Luma's repository design rules, we record the explicit engineering trade-offs behind each decision:

1. **Weight precision vs. raw decode speed (`+1.4 GiB`, `−10%` decode TPS for `−58.7%` KLD):** Promoting `ssm_beta_alpha`, full-attention projections, `ssm_out`, `token_embd`, LM head, and `nextn.eh_proj` increases default disk/RAM footprint from `15.84 GiB` to `17.24 GiB` and reduces average decode throughput from `8.71` to `7.63–7.82 tok/s` due to DDR5 memory bandwidth scaling. In exchange, `Q4_K_M-imatrix` cuts KL-divergence by more than half and raises 20-task accuracy by `+20` percentage points. For fast low-latency edits without thinking, `/effort off` or `Qwen 2.5 Coder 7B` (GPU-resident at ~37 tok/s) remains one slash command away.
2. **Micro-batch `512` over `128` or `1024`:** `ub512` gives up 1–2 GPU layers compared to `ub128` but more than doubles long-context prefill (`108.3 → 232.1 tok/s`), drastically reducing wall-clock wait during multi-file tool loops. Moving further to `ub1024` sacrifices additional GPU layers and harms generation speed on 6 GB cards.
3. **Uniform `q8_0` KV cache across effort levels:** Choosing `q8_0` over `q4_0` costs zero GPU layers at `ub128` and avoids a 6–11 second server reload whenever the user toggles `/effort off|low|medium` on the same GGUF.
4. **Platform-native persistence (`JSON + flock` on Linux vs. `SQLite` on Windows):** Linux preserves lightweight file-per-session JSON with SHA-256 inverse-edit `/rewind` and zero C-library link requirements, whereas Windows preserves full backward compatibility with `%LOCALAPPDATA%\LocalAssistant\sessions\history.sqlite3` and Windows Job Objects. Both platforms now share `src/gguf.rs`, `src/policy.rs`, `src/welcome.rs`, `llama.cpp b12927`, `--no-reasoning-preserve`, effort-tiered weight routing, and unified permission semantics.
5. **Single-model lock & async server preloading:** Preloading `llama-server` on interactive startup reserves VRAM before the first message is sent (yielding lower time-to-first-token while keeping the prompt responsive immediately), and enforcing one server per installation prevents accidental 6 GB VRAM OOM when two terminals launch concurrently.
6. **Limitations & Future Work:**
   - The 20-task suite measures deterministic single-turn and tool-schema tasks on one laptop (`seed = 42`); multi-seed confidence intervals and multi-repo SWE-bench-style patches are valuable future extensions.
   - `Q6_K-imatrix` was evaluated on the 3 hard misses plus 2 regression tasks (`5/5`) rather than re-running all 15 tasks already solved at `low` effort.
   - Exploring `IQ4_XS` / `Q5_K_M` imatrix intermediates, dynamic MTP draft depth (`1` vs `3` based on acceptance rate), and bringing Linux's SHA-256 `/rewind` engine to Windows are natural next milestones.

---

## 7. Reproducibility & Artifact Manifest

The table identifies the runtime, checkpoint and published weights used in this study. Repeating the original evaluation also requires its calibration and evaluation corpora and its 20-task runner. This repository includes the separate decode and direct-answer GPQA Physics scripts.

| Artifact | Pinned Identifier / Digest |
| :--- | :--- |
| **Published Quantized Weights** | [`blue1ambient/Qwen3.8-27B-Luma-GGUF`](https://huggingface.co/blue1ambient/Qwen3.8-27B-Luma-GGUF) (Apache 2.0, Hugging Face) |
| **Upstream BF16 Checkpoint** | `Qwen/Qwen3.8-27B` @ `37561816e66b5b9153b1b64c10968c18c1e6f4a0` |
| **Inference Runtime & Quantizer** | `ggml-org/llama.cpp` release `b12927` (`76500211950d5337bc5750df4dd98e8584ed1384`) |
| **`Qwen3.8-27B-Q4_K_M-imatrix.gguf`** | `18,516,160,960 B` (`17.24 GiB`) · SHA-256 `e5180db10c94c2a2a23b6b97793383d6ba0517283a31e26fdf842c1bc0290c90` |
| **`Qwen3.8-27B-Q6_K-imatrix.gguf`** | `23,211,160,000 B` (`21.61 GiB`) · SHA-256 `933a092ee730f989c35cf3631ee2bbd43be19476128572292cec106e40269892` |
| **[Qwen3.8-27B.imatrix](https://huggingface.co/blue1ambient/Qwen3.8-27B-Luma-GGUF/blob/a8ce61ef353a364f7f8f201c4565c7b1b2568e1e/Qwen3.8-27B.imatrix)** | 23,337,216 bytes · SHA-256 `dd0beb2b09f50fffb114ce540342900ca482b8595cf2aa081c22ad4c6880526c` |

### Rebuilding the published model tiers (Linux)

```bash
# 1. Fetch the 27B BF16 source and the study’s b12927 converter and quantizer
python3 scripts/download.py 27b
bash scripts/runtime.sh install-converter

# 2. Place the published Qwen3.8-27B.imatrix from the table in the models
# directory and check its SHA-256 against the manifest before continuing.
# 3. Quantize both tiers with DeltaNet tensor protection (auto-uses .imatrix when present)
bash scripts/runtime.sh convert Q4_K_M
bash scripts/runtime.sh convert Q6_K

# 4. Build & verify installation
source "$HOME/.cargo/env"
cargo install --locked --path . --root "$HOME/.local"
luma doctor
```

*Models, importance matrices, and session logs remain outside Git in local user data directories (`~/.local/share/luma/` or `%LOCALAPPDATA%\LocalAssistant\`).*
