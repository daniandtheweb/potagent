# Potagent — Private Open Tiny Agent

A minimal, zero-runtime-dependency LLM agent harness built for [llama.cpp](https://github.com/ggml-org/llama.cpp) (`llama-server`).

> *Pòta*, a harmless interjection from the Brescian dialect (Brescia, Italy) meaning "oh well, don't overthink it" — the spirit of a lightweight agent that takes things in stride and gets the job done. *Pòta, it's an agent harness.*

## Features

- **Zero runtime dependencies** — pure Python stdlib, including the full-screen terminal UI (Markdown, GFM tables, scrollable code/tool/context panels, live task checklist, mouse selection, and clipboard copy via OSC 52 / `pbcopy` / `wl-copy` / `xclip` / `xsel`)
- **llama.cpp-native** — auto-detects single-model and router mode, and reads per-model context size and thinking capabilities from `/props` and `/models`
- **Thinking modes** — reasoning toggle, per-model effort levels, history preservation, and collapsible thinking panels
- **Built-in agent tools** — workspace file ops, search, shell execution, live todo checklist, and API-key-free web search & fetch
- **Conversation tree & sessions** — auto-saved append-only JSONL sessions with branching, rewinding (`/tree`), and resume
- **Image input** — drag an image file into the prompt or press `Ctrl+V` to paste one from the clipboard; it appears as an `[Image #n]` chip and is sent to vision models (PNG, JPEG, GIF, BMP)
- **Context management** — auto-compaction near `n_ctx`, live context usage meter, and `/context` inspection

## Requirements

- Python **3.11+**
- **Linux** or **macOS** (Windows support is WIP; the interactive TUI currently requires a POSIX terminal or WSL)
- A running [`llama-server`](https://github.com/ggml-org/llama.cpp) (defaults to `http://127.0.0.1:9931`)
- [`uv`](https://github.com/astral-sh/uv) or [`pipx`](https://pipx.pypa.io)

## Install

```bash
# Latest release (recommended)
uv tool install git+https://github.com/daniandtheweb/potagent@release

# Specific version
uv tool install git+https://github.com/daniandtheweb/potagent@v0.1.0

# Upgrade to the latest release
uv tool upgrade potagent
```

`pipx` works the same way (`pipx install` / `pipx upgrade`). You can also install a prebuilt `.whl` directly from [GitHub Releases](https://github.com/daniandtheweb/potagent/releases) or from a local clone (`uv tool install .`). This installs both `potagent` and the short alias `pota` on your `PATH`.

## Usage

```bash
# Start interactive TUI in the current workspace
potagent                                  # or: pota

# Custom server URL or explicit model
potagent --url http://host:9931 -m <model-id>

# Resume latest workspace session, open picker, or jump by ID
potagent -c
potagent --resume [session-id]

# List available models / run a single non-interactive prompt
potagent --models
potagent -p "Inspect pyproject.toml and summarize the project."

# Attach images to a one-shot prompt (vision model required)
potagent -p "What is in this screenshot?" -i shot.png
```

Run `potagent --help` for all CLI flags (`--api-key`, `-d/--dir`, `--no-tools`, `--read-only`, `--no-web`, `--no-auto-compact`, `--no-reasoning`).

Inside the TUI, type `/help` for slash commands (`/model`, `/thinking`, `/tree`, `/resume`, `/tools`, `/readonly`, `/compact`, `/context`, `/todo`, `/skill:name`, `/reload`, `/config`, `/props`, `/clear`, `/exit`). Keybindings: `Enter` send, `Ctrl+J` newline, `Ctrl+V` paste clipboard image, `Tab` complete, `Esc` interrupt, `Ctrl+L` new session, `Ctrl+C` ×2 / `Ctrl+D` quit, `PgUp`/`PgDn` scroll.

## Tools

- **Navigation & search:** `list_dir`, `glob`, `grep` (`ripgrep` fast path with pure-Python fallback)
- **Files:** `read_file`, `write_file`, `edit_file` (binary guard, CRLF-preserving edits with unified diffs; `read_file` also shows PNG, JPEG, GIF and BMP images to vision models)
- **Shell:** `run_shell` (interruptible via `Esc`/timeout, tail-truncated live output)
- **Tasks & web:** `todo_write`, `web_search` (DuckDuckGo HTML), `web_fetch` (HTML-to-Markdown; long pages saved to a file)

Toggle tools interactively with `/tools on|off`, switch to read-only inspection with `/readonly` (or `--read-only`), or start with `--no-tools` / `--no-web`.

> **Note:** `run_shell` currently executes commands without interactive confirmation; use `--read-only` / `/readonly` for safe inspection or `--no-tools` / `/tools off` for plain chat.

## Configuration & Sessions

On first run, Potagent creates a starter `config.toml` (with a refreshed `.bak` reference) in your OS config directory and auto-saves sessions as append-only JSONL files in your data directory:

| Platform | Config | Sessions |
| --- | --- | --- |
| Linux / POSIX | `~/.config/potagent/` | `~/.local/share/potagent/sessions/` |
| macOS | `~/Library/Application Support/potagent/` | `~/Library/Application Support/potagent/data/sessions/` |
| Windows *(WIP)* | `%APPDATA%\potagent\` | `%LOCALAPPDATA%\potagent\data\sessions\` |
| Portable | `$POTAGENT_HOME/config/` | `$POTAGENT_HOME/data/sessions/` |

- **Workspace overrides:** optional `<workspace>/.potagent.toml`, plus `<workspace>/AGENTS.md` (or `CLAUDE.md` as a fallback) loaded as project instructions.
- **Skills:** [Agent Skills](https://agentskills.io/specification) from `~/.agents/skills/` and `.agents/skills/` (workspace up to the git root); the model picks them by description, or run one with `/skill:name`.
- **System prompt:** the built-in instructions, dynamic tool-usage rules from the active tools, the available skills, an optional config-level `AGENTS.md` (user instructions), and an optional workspace `AGENTS.md`/`CLAUDE.md` (project instructions) — each section omitted when empty.
- **Environment variables:** `POTAGENT_URL` (or `LLAMA_SERVER_URL`), `POTAGENT_MODEL`, `POTAGENT_API_KEY`, `POTAGENT_SYSTEM_PROMPT`, `POTAGENT_AUTO_COMPACT`, `POTAGENT_COMPACT_THRESHOLD`, `POTAGENT_THINKING`, `POTAGENT_THINKING_EFFORT`, `POTAGENT_PRESERVE_THINKING`, `POTAGENT_WEB`, `POTAGENT_READ_ONLY`, `POTAGENT_CHECKPOINT_INTERVAL`, `POTAGENT_HOME`.
- **Resuming:** on exit, Potagent prints `potagent --resume <session-uuid>`. Use `/tree` to browse branches, rewind, or fork.

## Roadmap

- **Orchestrator mode** — paired planner/executor models (or high → low effort handoffs) from `/model`
- **Subagents** — context-isolated `research` and `worker` subagents with parallel execution
- **Python extensions & `/reload`** — hook/tool plugins with live hot-reload
- **Safety** — interactive tool confirmation

## Contributors

Thank you to all the contributors!

[![Contributors](https://contrib.rocks/image?repo=daniandtheweb/potagent)](https://github.com/daniandtheweb/potagent/graphs/contributors)

## Star History

<a href="https://www.star-history.com/?type=date&repos=daniandtheweb%2Fpotagent">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/chart?repos=daniandtheweb/potagent&type=date&theme=dark&legend=top-left" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/chart?repos=daniandtheweb/potagent&type=date&legend=top-left" />
   <img alt="Star History Chart" src="https://api.star-history.com/chart?repos=daniandtheweb/potagent&type=date&legend=top-left" />
 </picture>
</a>

## License

AGPL-3.0-only — see [LICENSE.md](LICENSE.md).
