# Agent harness

## Terminal and runtime

Luma is a native Rust executable. Its editor draws beneath the conversation in the terminal’s normal scrollback. Crossterm supplies key, paste, resize, and cursor events. Windows also accepts commands through line-oriented stdin. Linux treats piped stdin as a one-shot prompt. The interaction design uses a filterable slash menu, Shift+Tab mode switching, and a visible permission indicator. [Claude Code interactive controls](https://code.claude.com/docs/en/interactive-mode) · [Crossterm events](https://docs.rs/crossterm/latest/crossterm/event/)

The Windows release build links SQLite and Rust dependencies into the application. This adds a Rust/C build toolchain requirement for developers. Running a built installation requires the executable, a compatible llama.cpp distribution, and local model weights. PowerShell scripts translate the original setup entry points. Cargo’s lockfile pins the build dependencies. [Cargo build](https://doc.rust-lang.org/cargo/commands/cargo-build.html)

| Module | Responsibility |
| --- | --- |
| `src/gguf.rs` | Shared GGUF header parser, `QuantInfo`/`QuantTier`, shard filter, template effort mapping, and bandwidth throughput estimator (used by both Linux and Windows) |
| `src/policy.rs` | Shared workspace security policy: secret-file guards (`.env`/SSH/keys/credentials), ignored build/VCS dirs, binary-asset filter, and root `.gitignore` matching |
| `src/welcome.rs` | Shared cyan `LOCALAI` terminal wordmark renderer |
| `src/ui.rs` | Windows draft editing, slash completion, filtered menus, mode shortcuts, terminal restoration |
| `src/agent.rs` | Windows commands, approval modes, effort-tiered model routing, inference rounds, context accounting |
| `src/history.rs` | Windows transcript repair, compaction, legacy tool formats, nested thinking-span stripping |
| `src/model.rs` | Windows model discovery, GPU-resident vs. hybrid tuning, effort-tiered model pairing (delegates GGUF math to `src/gguf.rs`) |
| `src/runtime.rs`, `src/process.rs` | Private Windows `llama-server` (`b13023` by default, `--no-reasoning-preserve`), streaming HTTP, cancellation and Job Object cleanup |
| `src/workspace.rs`, `src/web.rs` | Windows scoped file tools (via `src/policy.rs`), diff review, PowerShell, opt-in public research |
| `src/sessions.rs` | Windows SQLite saves, conflict handling, resume and legacy import |
| `src/setup.rs` | Explicit Windows runtime (`b13023`) and weight downloads, command installation and plain chat |
| `src/linux/*` | Linux interactive `crossterm` UI, bounded-reasoning agent loop, effort-tiered model routing, atomic file tools (via `src/policy.rs`), SHA-256 `/rewind`, and file-backed sessions |

## Inference and cancellation

Both platforms preload the model when the interactive terminal opens. On Linux a one-shot request starts the server when inference is needed. The server binds to `127.0.0.1` on a temporary port. The controller passes a fresh per-run key through the server's environment and starts it offline with its web UI and built-in agent disabled. The inference client bypasses proxies and rejects redirects. Model weights and runtime binaries are separate from the controller executable. [llama.cpp server API](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)

Both controllers assemble streamed tool calls before dispatch. Interrupting generation stops the local server and the next request reloads it. Windows reads stream chunks through a bounded channel while the terminal thread watches for cancellation. Its server and approved shell processes run in kill-on-close Job Objects. Linux installs a SIGINT handler for inference and launches approved commands in separate process groups.

Windows compacts older messages when space runs low and can retry a context overflow. It allows up to eight tool rounds and twelve calls per request before asking the model for a summary. Linux retains the transcript and compacts only the messages sent to the model, first dropping older turns and then shortening tool payloads if needed. Its default `max_steps` is 16.

## Tool execution

The controller sends the schemas allowed in the current mode and checks the tool name again before dispatch. Plan mode exposes only read-only workspace inspection tools. In Ask mode, edits, creations, deletions, and shell commands require an affirmative answer after displaying the diff or command. In Accept-edits mode (`acceptEdits` on Linux, `/mode workspace` on Windows), file edits and creations auto-apply while displaying colored diffs, whereas deletions and shell commands still require explicit confirmation. The README covers all four permission modes.

Path resolution checks workspace boundaries, blocked credential names, ignored directories and the root `.gitignore`. Search skips binary assets. Before publishing an edit, the file tools compare the reviewed contents with the current file. New-file operations preserve an existing destination. Linux stages the complete file, tries a hard link, and falls back to a no-replace rename on supported filesystems. Windows uses a temporary file and `persist_noclobber` for creation.

Both platforms use native structured function calls. Windows also recognizes text-based calls from local models. A code fence can become a new-file proposal when the user explicitly names one compatible target. The same permission checks apply. Incomplete arguments receive a tool error.

Windows web tools are disabled by default and unavailable in plan mode. After web access is enabled, Luma displays each HTTPS request and asks for confirmation before resolving the host or sending the request. Confirmation applies to the DuckDuckGo query, each page request and each redirect, including in full-access mode. The client accepts public HTTPS on port 443, validates resolved addresses, and pins the connection to them. Linux has no built-in web search or URL tool. Files, pages, search results and command output are treated as untrusted input.

## Windows session compatibility

Luma opens the existing `%LOCALAPPDATA%\LocalAssistant\sessions\history.sqlite3` schema and uses the same Windows workspace keys as the previous controller. No database export is required. Each save updates the transcript, revision and workspace’s active chat in one transaction. The portable build uses bundled SQLite through rusqlite. [rusqlite](https://docs.rs/rusqlite/latest/rusqlite/) · [SQLite atomic commit](https://www.sqlite.org/atomiccommit.html)

- The controller saves an accepted user request before inference, completed tool rounds before the next generation, and the final answer. Concurrent edits to one revision create separate chats. A failed save retains the in-memory conversation.
- `/resume` provides a filterable selection. `/resume list` keeps a numbered snapshot for the current window. `/resume N --here` copies a chat into a new workspace. Permissions reset to Ask when switching to a different project.
- `/new` records an empty workspace selection. Quitting immediately leaves that selection intact on the next launch.
- Existing profile JSON and timestamped archives import at startup. Opening a workspace imports its legacy `.local_assistant\chat-session.json`. A content-based ID makes imports repeatable after an interruption. Import keeps the source file. SQLite records the content-based import ID in the same transaction as the imported chat.
- `/delete` and `/delete all` require confirmation. These commands clear the selected database records and matching legacy files in the profile and current workspace. Legacy JSON files in other project directories can remain on disk. SQLite secure deletion is enabled. Backups and filesystem snapshots have independent retention. [SQLite secure deletion](https://www.sqlite.org/pragma.html#pragma_secure_delete)

## Linux terminal implementation

The root Cargo package builds the `luma` executable on both platforms. Linux uses its agent loop in `src/linux/` with file-based sessions and a `crossterm`-driven Claude Code-style interactive terminal UI (`src/linux/terminal.rs`), replacing the earlier `rustyline` prompt so Linux gains a live filterable `/` command palette, `@file` picker, interactive menus (`/effort`, `/model`, `/permissions`, `/resume`, `/rewind`, `/config`), `Ctrl+O` thinking-display toggle, `Esc Esc` rewind, `Ctrl+L` redraw, `Ctrl+R` history search, and a persistent status footer. Trade-off: removing `rustyline` requires handling line editing and paste directly in `terminal.rs`, which keeps dependencies smaller (reusing `crossterm` and `unicode-width` already shared with Windows) and enables consistent multi-row dropdown UI without raw-mode conflicts during blocking inference.

Linux effort profiles use GGUF metadata to identify supported thinking levels, weight precision and sampling settings. Low, medium and high effort target 1,024, 3,072 and 7,168 reasoning tokens respectively, subject to context and output limits. The profile selects paired weights when they are installed and maps the requested level to the model's supported template values. All efforts default to `q8_0` KV cache, so changing effort on the same weights usually reuses the running server. Throughput estimates are calibrated against measured `timings.predicted_per_second`.

Interactive `/effort` and `/think` changes update their own preferences in the latest `settings.toml` under a lock. Linux saves transcripts after complete tool batches and turns. File rewind verifies content hashes and attempts to roll files back if the transcript save fails. A process or machine crash can still interrupt the interval between the file change and the transcript checkpoint. Windows stores its preferences and session checkpoints in SQLite.

Both installers pin inference to `b13023`. A new Linux profile prefers `b13043` if it is already installed in the standard directory. The earlier Windows `b11748` results, the Linux `b12927` 27B quantization study, and the later `b13043` Qwen4 measurements describe different workloads and runtime builds. The 27B rebuild keeps its own `b12927` conversion tools. [27B study](paper.md) · [Qwen4 study](qwen4-study.md) · [Linux setup and controls](linux.md)
