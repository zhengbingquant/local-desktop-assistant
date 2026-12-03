# Luma for Linux

![Cyan LOCALAI wordmark above the active model in Luma](welcome.png)

A local Rust terminal coding agent for Qwen3.8-27B. Run it from the project you want it to work on. It opens the prompt immediately and starts preloading its private loopback llama.cpp server in the background so the model is ready (or nearly ready) by the time you send your first message. The server stays warm between turns, remembers your `/effort` and `/think` choices across sessions, and releases GPU memory when you exit.

```bash
luma
```

Try “Find the function that parses the config, explain its fallback behavior, and show me the relevant lines.” For a change, describe the intended behavior and ask it to run the project's tests.

| Command | Use |
| --- | --- |
| `luma -C /path/to/project` | Work in a specific project. |
| `luma --resume` | Continue the latest saved conversation for this project. |
| `luma --resume SESSION_ID` | Continue a particular conversation. |
| `luma --read-only -p 'How do I run the tests?'` | Ask one question and exit. |
| `luma --dangerously-skip-permissions` | Skip tool approval prompts for this session only (never saved as default; press `Shift+Tab` to return to `ask`). |
| `luma --think` | Enable high reasoning effort for harder tasks. |
| `luma --effort low\|high` | Start with a specific effort & quantization profile (`off`, `low`, `medium`, `high`). |
| `luma --show-thinking` | Stream the model's live thinking process instead of compact `Thinking…`. |
| `luma doctor` | Inspect the installation, GPU detection, installed GGUFs with estimated tok/s, and inference settings. |

### Interactive controls

Type `/` at the prompt to open the live filterable Claude Code-style command palette, navigate with **↑ / ↓**, press **Tab** to complete with arguments, **Enter** to run, or **Esc** to close. Type `@` to open the live workspace file picker (or reference `@src/main.rs` / `@"notes with spaces.txt"`). Type `!command` to run a shell command after confirmation and record its output. Press `?` on an empty prompt for shortcuts, **Ctrl+O** to toggle live thinking display vs. compact `Thinking…`, **Shift+Tab** to cycle modes, **Esc Esc** on an empty prompt to open `/rewind`, **Ctrl+L** to clear the screen without clearing chat, **Ctrl+R** to reverse-search prompt history, **Alt+Enter** / **Ctrl+J** to insert a newline, and **Ctrl+C** to interrupt inference or clear a draft (twice to exit). The welcome screen and status bar adapt to small terminals and `NO_COLOR`.

| Control | Behavior |
| --- | --- |
| `Shift+Tab` or `/permissions [MODE]` (`/mode`) | Cycle `default` (`ask`), `acceptEdits`, or `plan` while preserving your draft (`Shift+Tab` never enters `bypassPermissions`; it exits back to `ask`). `/permissions bypassPermissions` requires confirmation and is never saved to `settings.toml`. |
| `/effort [off\|low\|medium\|high]` | Pick thinking effort and quantization tier with estimated tokens/sec. `low` uses brief thinking, `q4_0` KV cache, and prefers lower-bit GGUFs (e.g. `Q4_K_M`). `high` uses deep thinking, `q8_0` KV cache, and auto-selects `Q8_0`/`Q6_K` GGUFs of the same model family when installed. |
| `/think [on\|off]` (`/verbose`, `Ctrl+O`) | Toggle showing the live dimmed thinking process vs. a compact `Thinking…` spinner and collapsed `∴ Thought for Xs` summary. |
| `/model [NAME\|PATH]` | Pick from installed local GGUF weights with quantization tags, sizes, and estimated tokens/sec. |
| `/plan [task]` | Switch to read-only inspection tools (optionally running a task immediately). Starting with `--read-only` locks plan mode. |
| `/diff [git]` | Review colored session edits, including new files. Use `/diff git` for tracked changes against HEAD. |
| `/rewind` (`/checkpoint`, `/undo`, `Esc Esc`) | Interactively pick a turn and restore `files`, `chat`, or `both`. Shell-command edits stay outside file rewind. |
| `/resume [ID\|N]` (`/continue`) | Search and pick a saved conversation in this workspace. `luma -c` continues the latest session. |
| `/compact [focus]` | Summarize the conversation into a concise continuation while keeping the original session. |
| `/btw <question>` | Ask a quick side question without adding it to the main conversation history. |
| `/context` | Show a visual context-window progress bar and token breakdown. |
| `/status`, `/cost` (`/stats`), `/memory`, `/init` | Inspect active model/quant/speed/server state, local token stats, loaded `AGENTS.md`/`CLAUDE.md`, or propose an `AGENTS.md`. |
| `/config` (`/settings`) | Interactively change thinking display, effort, model, or mode, or save defaults to `settings.toml`. |
| `/clear` (`/reset`, `/new`), `/history`, `/cls`, `/exit` | Start fresh, print the formatted transcript, clear the screen (`Ctrl+L`), or quit. |

Run `luma -p "question"` for a one-shot answer. Pipe text alongside a prompt with `cat build.log | luma -p "explain the failure"`. Piped input runs in plan mode. An interactive one-shot can request approvals.

File rewind works across restarts for edits recorded by this version. It reconstructs each inverse edit from the saved tool arguments and verifies content hashes before restoring files. If another program has changed an affected file, Luma reports the conflict and leaves the later work in place.

## Tools and settings

The model can list directories, search literal text, read lines, create files, replace a unique passage in a file, and run a command with an argument array. Default mode shows the exact edit or command for approval. On Linux, accept-edits mode creates new files after displaying the contents. Overwriting an existing file and running a command each require confirmation. Press Enter to decline. Built-in file tools resolve paths within the selected workspace. Approved commands start in that workspace and run with your normal OS permissions. They have a 60-second default timeout and a 300-second maximum.

Use `/config` to inspect, interactively adjust, auto-tune CPU/GPU threads, or save effective settings. Edit `~/.config/luma/settings.toml` to change defaults including `permission_mode` (`default`, `acceptEdits`, or `plan`), `effort` (`off`, `low`, `medium`, `high`), `show_thinking`, `auto_fit_gpu` (defaults to `true` using `--fit on --fit-target 400` to fill available VRAM automatically for the active KV cache), `gpu_reserve_mib`, optional `kv_cache_type`, optional `low_effort_model` / `high_effort_model`, context window, maximum output, step limit, CPU threads, GPU layers (when `auto_fit_gpu = false`), batch sizes, model path or server binary. Project-root `AGENTS.md` and `CLAUDE.md` supply project instructions, in that order. Luma reads up to 6 KiB per file.

Transcripts are stored under `~/.local/share/luma/sessions/` and checkpointed after complete tool batches and turns. To fit long conversations, luma first removes older turns from the inference request, then shortens large tool payloads if needed. The full transcript stays on disk. The latest backend log is at `~/.local/share/luma/run/server.log`. One model process can use an installation at a time.

## Measured laptop profile

On the Ryzen 5 7640HS and 6 GB RTX 4050 Laptop GPU, luma uses 16 GPU layers, six CPU threads, flash attention, and a 16,384-token context. The model's own multi-token prediction head proposes up to three tokens per step. The main model checks those proposals. Set `draft_tokens = 0` in the settings file to turn this off.

| Profile | Context | Generation, sample 1 | Generation, sample 2 | Free VRAM after tool request |
| --- | ---: | ---: | ---: | ---: |
| 18 GPU layers | 8,192 | 4.19 tok/s | 4.20 tok/s | 756 MiB |
| 18 GPU layers | 16,384 | 4.20 tok/s | 4.20 tok/s | 622 MiB |
| **16 GPU layers + three draft tokens** | **16,384** | **6.77 tok/s** | **7.98 tok/s** | **710 MiB** |

Each sample generated 72 tokens on AC power. These are generation rates. End-to-end tasks also include model startup, prompt processing, tool execution, and approvals. Raw measurements and server commands are saved in `~/.local/share/luma/logs/server-*.json`.

The installed CLI was also tested in a disposable project with a failing subtotal calculation. Qwen read the Python file, proposed the one-line fix, applied it after confirmation, ran the project's two unit tests after confirmation and streamed the passing result. An independent rerun passed both tests.

## Model provenance and rebuild

The downloader pins Qwen's original BF16 checkpoint to revision `37561816e66b5b9153b1b64c10968c18c1e6f4a0`. It verifies the published SHA-256 of every weight shard and the Git blob IDs of the accompanying files. The converter builds a local text GGUF from that checkpoint and quantizes it to Q4_K_M. The GPU runs part of the model and the CPU runs the rest. This harness accepts text and terminal tool output. [Qwen source checkpoint](https://huggingface.co/Qwen/Qwen3.8-27B/tree/37561816e66b5b9153b1b64c10968c18c1e6f4a0) · [Pinned llama.cpp runtime](https://github.com/ggml-org/llama.cpp/releases/tag/b12927)

On this x86-64 Linux machine, the setup uses an NVIDIA driver, Rust, Python 3, uv, curl and Git. Allow about 130 GiB of free disk for the original weights, temporary BF16 conversion, quantized output and build files. The converter removes its temporary BF16 GGUF after success and keeps the publisher checkpoint. The Python environment is for conversion. Normal sessions run the Rust CLI and native inference server.

```bash
cd local-desktop-assistant  # the cloned repository
python3 scripts/download.py
bash scripts/runtime.sh install
bash scripts/runtime.sh convert         # builds Q4_K_M (fast / low-effort quant)
# Optional: build Q8_0 weights locally for /effort high (~28 GiB, slower decode):
# bash scripts/runtime.sh convert Q8_0
. "$HOME/.cargo/env"
cargo install --locked --path . --root "$HOME/.local"
luma doctor
```

The model and runtime default to `~/.local/share/luma`. Upgrading a Qwork installation reuses its existing data and settings when the Luma directories are absent. `luma doctor` reports the paths in use. To install elsewhere, set `LUMA_DATA` for all setup commands and luma, then check the paths in your settings file. Rerunning the downloader verifies existing files and resumes partial downloads. The installed 17,005,351,136-byte GGUF has SHA-256 `56f8722d69c3a7b5be68451dd6adcc2df670485a8bdba48dda63de1492ec720d`. Its embedded chat template matches the original Qwen template byte for byte. To recheck the file, run `sha256sum -c Qwen3.8-27B-Q4_K_M.gguf.sha256` from the models directory.
