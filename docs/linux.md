# Luma for Linux

![Cyan LOCALAI wordmark above the active model in Luma](welcome.png)

A local Rust terminal coding agent for Qwen3.8-27B. Run it from the project you want it to work on. It opens immediately and loads its private loopback llama.cpp server on the first model request. The server stays warm between turns. Exiting releases the model memory.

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
| `luma --think` | Enable Qwen's medium reasoning effort for harder tasks. |
| `luma doctor` | Inspect the installation, GPU detection, model path and inference settings. |

### Interactive controls

Reference a workspace file with `@src/main.rs` or `@"notes with spaces.txt"`. Type `!command` to run a shell command after confirmation and add its output to the conversation. Type a task or start with `luma "explain this project"`. Use Tab to complete slash commands or workspace paths after `@`, Alt+Enter to insert a line, and Ctrl+C to cancel model loading or generation. The next request can restart inference. The welcome screen adapts to small terminals and `NO_COLOR`.

| Control | Behavior |
| --- | --- |
| Shift+Tab or `/permissions MODE` | Cycle or select `default`, `acceptEdits`, or `plan`. The input draft survives a mode change. |
| `/plan` | Expose only project inspection tools. Starting with `--read-only` locks that mode. |
| `/diff` | Review the edits in this conversation, including new files. Use `/diff git` for tracked changes against HEAD. |
| `/rewind`, `/rewind N` | List turns or review a restore to before turn N. Append `files`, `chat`, or `both` to select what to restore. File changes made through shell commands are outside file rewind. |
| `/resume`, `/resume ID`, `/resume N` | List conversations in this workspace or switch to one. `luma -c` continues the latest saved session. |
| `/compact [focus]` | Ask Qwen for a continuation summary. Start a new conversation with it and keep the original session. |
| `/model` | Show the model name from the selected GGUF and its weights path without starting inference. Luma includes the same identity in the model’s system prompt. |
| `/history`, `/context`, `/status` | Read the transcript, last measured input size, or active settings. |
| `/clear`, `/think`, `/quit` | Start a fresh conversation, toggle reasoning, or exit. |

Run `luma -p "question"` for a one-shot answer. Pipe text alongside a prompt with `cat build.log | luma -p "explain the failure"`. Piped input runs in plan mode. An interactive one-shot can request approvals.

File rewind works across restarts for edits recorded by this version. It reconstructs each inverse edit from the saved tool arguments and verifies content hashes before restoring files. If another program has changed an affected file, Luma reports the conflict and leaves the later work in place.

## Tools and settings

The model can list directories, search literal text, read lines, create files, replace a unique passage in a file, and run a command with an argument array. Default mode shows the exact edit or command for approval. On Linux, accept-edits mode creates new files after displaying the contents. Overwriting an existing file and running a command each require confirmation. Press Enter to decline. Built-in file tools resolve paths within the selected workspace. Approved commands start in that workspace and run with your normal OS permissions. They have a 60-second default timeout and a 300-second maximum.

Use `/config` to inspect the effective settings. Edit `~/.config/luma/settings.toml` to change the default `permission_mode` (`default`, `acceptEdits`, or `plan`), the context window, maximum output, step limit, thinking mode, CPU threads, GPU layers, batch sizes, model path or server binary. Restart luma to apply saved settings. Project-root `AGENTS.md` and `CLAUDE.md` supply project instructions, in that order. Luma reads up to 6 KiB per file.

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
bash scripts/runtime.sh convert
. "$HOME/.cargo/env"
cargo install --locked --path . --root "$HOME/.local"
luma doctor
```

The model and runtime default to `~/.local/share/luma`. Upgrading a Qwork installation reuses its existing data and settings when the Luma directories are absent. `luma doctor` reports the paths in use. To install elsewhere, set `LUMA_DATA` for all setup commands and luma, then check the paths in your settings file. Rerunning the downloader verifies existing files and resumes partial downloads. The installed 17,005,351,136-byte GGUF has SHA-256 `56f8722d69c3a7b5be68451dd6adcc2df670485a8bdba48dda63de1492ec720d`. Its embedded chat template matches the original Qwen template byte for byte. To recheck the file, run `sha256sum -c Qwen3.8-27B-Q4_K_M.gguf.sha256` from the models directory.
