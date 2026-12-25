# Offgrid (OffgridLLM) — Project Roadmap

**Offgrid** (full name: **OffgridLLM**; the "LLM" suffix is optional) is a fully local
chatbot engine that loads **gpt-oss-20b** directly from a model file,
with no Ollama and no external APIs. Everything runs on the user's own machine.
The command-line entry point is simply `offgrid`.

This document explains **what** will be built, **why** each piece exists and
**how** it works internally. It is meant to be read top to bottom, and then used
as a checklist while developing.

---

## Table of contents

1. [Goals and non-goals](#1-goals-and-non-goals)
2. [Big picture: how a local LLM chat works](#2-big-picture-how-a-local-llm-chat-works)
3. [Architecture](#3-architecture)
4. [Technology map: what each language is used for](#4-technology-map-what-each-language-is-used-for)
5. [Repository layout](#5-repository-layout)
   - [5.1 Naming and command-line interface](#51-naming-and-command-line-interface)
6. [Hardware and model notes](#6-hardware-and-model-notes)
7. [Phase 0: Environment setup](#phase-0-environment-setup)
8. [Phase 1: Load the model and chat in the terminal (Python)](#phase-1-load-the-model-and-chat-in-the-terminal-python)
9. [Phase 2: Persistence with SQLite (SQL)](#phase-2-persistence-with-sqlite-sql)
10. [Phase 3: Backend API with streaming (Python + FastAPI)](#phase-3-backend-api-with-streaming-python--fastapi)
11. [Phase 4: Desktop application (QML)](#phase-4-desktop-application-qml)
12. [Phase 5: Native inference core (C/C++)](#phase-5-native-inference-core-cc)
13. [Phase 6: Rust components](#phase-6-rust-components)
14. [Phase 7: Optional web frontend (TypeScript)](#phase-7-optional-web-frontend-typescript)
15. [Phase 8: Packaging, tests and GitHub release](#phase-8-packaging-tests-and-github-release)
16. [Milestone checklist](#milestone-checklist)
17. [Risks and pitfalls](#risks-and-pitfalls)
18. [Glossary](#glossary)
19. [Working method](#working-method)

---

## 1. Goals and non-goals

### Goals

- Run **gpt-oss-20b** locally by loading the model file directly.
- Offer a chat experience with **streaming** (text appears token by token).
- Store conversations **locally** in SQLite so the bot remembers past sessions.
- Practice a multi-language stack where each language has a real reason to exist.
- Produce a clean, documented repository that can be published on GitHub.

### Non-goals

- Hosting the project on the public web.
- Multi-user accounts, authentication or cloud sync.
- Training or fine-tuning models.
- Beating llama.cpp in raw performance. We build **on top of** it.

### Design principles

1. **Make it work first, then make it fast.** Every phase ends with something runnable.
2. **One responsibility per component.** Inference, storage, API and UI are separate.
3. **Replaceable parts.** The UI must not care whether inference is Python or C++.
4. **Local only.** The server binds to `127.0.0.1` by default.
5. **Understand every line.** Nothing is copied without being explained.

---

## 2. Big picture: how a local LLM chat works

Before writing code, it helps to understand what actually happens when you
type a message and the model answers.

### 2.1 The model is just a file

A model like gpt-oss-20b is a large file of numbers (the *weights*).
Common formats:

| Format | Used by | Notes |
|---|---|---|
| `.gguf` | llama.cpp and wrappers | Single file, includes metadata and tokenizer. Our main target. |
| `.safetensors` | Hugging Face `transformers` | Several shards plus separate config and tokenizer files. |

Ollama is only a convenient wrapper: it downloads these files, manages them and
exposes a local HTTP API. Under the hood it uses llama.cpp. We replace that
wrapper with our own code.

### 2.2 From text to text: the inference loop

1. **Chat template.** Messages (`system`, `user`, `assistant`) are converted into
   one long string using the model's own special format.
2. **Tokenization.** That string is split into integer *token IDs*.
3. **Prompt processing (prefill).** The model reads all prompt tokens and fills
   its *KV cache* (an internal memory of the context).
4. **Generation (decode).** The model predicts a probability distribution over
   the next token. One token is **sampled** from it and appended.
5. **Repeat** step 4 until a stop token appears or the token limit is reached.
6. **Detokenization.** Token IDs are turned back into text, streamed to the UI.

### 2.3 Key concepts you will meet

- **Context window:** the maximum number of tokens (prompt plus answer) the model can see.
- **KV cache:** memory that avoids recomputing past tokens. It grows with context length.
- **Sampling parameters:** `temperature`, `top_p`, `top_k`, `repeat_penalty`, `seed`.
  They control how random or conservative the output is.
- **Quantization:** storing weights with fewer bits to save memory.
- **GPU offloading:** deciding how many model layers live in VRAM instead of RAM.
- **Mixture of Experts (MoE):** gpt-oss-20b only activates a fraction of its
  parameters per token, which makes it lighter to run than its size suggests.

### 2.4 The harmony format and reasoning

gpt-oss models were trained with a specific chat format called **harmony**.
It separates output into *channels*, for example a reasoning channel (the model
"thinking") and a final channel (the answer shown to the user).

Consequences for this project:

- The chat template **must** be applied correctly or answers will look broken.
- The UI should decide how to treat the reasoning text (hide it, collapse it or show it).
- The database should store reasoning and final answer separately.

> Verify this phase by phase against the model card and the llama.cpp
> documentation, because template support evolves quickly.

---

## 3. Architecture

### 3.1 Final target diagram

```
+--------------------+        HTTP / SSE         +-----------------------------+
|  Web UI (optional) | <-----------------------> |  API server (FastAPI)       |
|  TypeScript        |                           |  - routes                   |
+--------------------+                           |  - chat service             |
                                                 |  - prompt/context builder   |
                                                 +--------+--------------+-----+
                                                          |              |
                                              inference   |              |  SQL
                                              interface   v              v
                                        +-------------------+   +----------------+
                                        | Inference backend |   | SQLite (local) |
                                        |  (A) llama-cpp-py |   | offgrid.db       |
                                        |  (B) C++ core     |   +----------------+
                                        +---------+---------+
                                                  |
                                                  v
                                        gpt-oss-20b (.gguf)

        Rust tools (CLI): export / search / maintain offgrid.db, token counting
```

The **QML desktop app** is the main interface. It does not go through HTTP: it calls
the chat service directly, in process. The diagram above shows the optional web path.

### 3.2 The inference interface

The most important design decision: define a small **abstract interface** that
all inference backends implement. The rest of the app depends only on it.

```python
# Conceptual interface (Phase 1 defines the real one)
class InferenceBackend:
    def load(self, model_path: str, **options) -> None: ...
    def stream_chat(self, messages: list[dict], **sampling) -> Iterator[Token]: ...
    def count_tokens(self, text: str) -> int: ...
    def unload(self) -> None: ...
```

Backend (A) uses `llama-cpp-python`. Backend (B), added in Phase 5, is our own
C++ code. Because both honor the same interface, we can swap or benchmark them.

### 3.3 Data flow for one message

1. UI sends `POST /api/chats/{id}/messages` with the user text.
2. API stores the user message in SQLite.
3. API loads recent history and builds the prompt list.
4. API calls `stream_chat(...)`.
5. Each generated token chunk is forwarded to the UI through Server-Sent Events.
6. When generation ends, the API stores the complete assistant message.

---

## 4. Technology map: what each language is used for

| Language | Role | Why it earns its place |
|---|---|---|
| **Python** | Orchestration, API, first inference backend | Fastest to iterate; best ecosystem for LLM tooling. |
| **SQL (SQLite)** | Local chat storage | Zero setup, single file, perfect for local history. |
| **TypeScript / JavaScript** | Optional web UI | Secondary browser client. |
| **C / C++** | Native inference core using llama.cpp directly | Maximum control, closest to the metal, learn how inference really works. |
| **Rust** | Command-line tools and a safe utility library | Reliable tooling for export, search and token budgeting. |
| **QML** | Desktop application (main UI) | Chat in a native window, no browser needed. |
| **just** | Task runner | One place for setup, build and test commands. |
| **Docker** (optional) | Reproducible packaging | Easy for others to try the project. |
| **YAML / JSON** | Configuration and CI | Settings files, GitHub Actions. |

Rule: a language is only added when a phase gives it a concrete job. No decoration.

---

## 5. Repository layout

```
OffgridLLM/
├── README.md
├── justfile                    <- development tasks
├── ROADMAP.md                  <- this file
├── LICENSE
├── .gitignore                  <- must ignore models/, *.gguf, *.db, build outputs
├── config/
│   ├── default.yaml            <- model path, sampling defaults, server port
│   └── schema.json             <- JSON schema describing the config file
├── models/                     <- NOT committed. Put .gguf files here.
├── backend/
│   ├── pyproject.toml
│   ├── offgrid/                <- Python package (import offgrid)
│   │   ├── main.py             <- FastAPI entry point
│   │   ├── cli.py              <- the `offgrid` command (argparse or Typer)
│   │   ├── api/                <- routes (chats, messages, models, health)
│   │   ├── core/               <- settings, logging, errors
│   │   ├── inference/
│   │   │   ├── base.py         <- InferenceBackend interface
│   │   │   ├── llamacpp_py.py  <- backend A
│   │   │   └── native_cpp.py   <- backend B (binds to C++ core)
│   │   ├── services/           <- chat service, prompt builder
│   │   └── db/
│   │       ├── schema.sql
│   │       ├── migrations/
│   │       └── repository.py
│   └── tests/
├── cli/
│   └── terminal_chat.py        <- Phase 1 prototype, later folded into `offgrid chat`
├── frontend/
│   ├── package.json
│   ├── tsconfig.json
│   └── src/                    <- TypeScript UI
├── native/
│   ├── CMakeLists.txt
│   ├── src/                    <- C++ inference core
│   └── bindings/               <- pybind11 or C ABI wrapper
├── rust/
│   ├── Cargo.toml              <- workspace
│   ├── offgrid-db/             <- export / search tool (`offgrid db ...`)
│   └── offgrid-tokenbudget/    <- context budgeting library
├── desktop-qml/                <- main UI (QML files)
├── docker/
│   ├── Dockerfile
│   └── compose.yaml
└── docs/
    ├── architecture.md
    └── decisions/              <- short notes on each technical decision
```

Keep a `docs/decisions/` folder: one short file per important decision
("why SSE instead of WebSockets", "why SQLite"). It is great for learning
and looks excellent on GitHub.

### 5.1 Naming and command-line interface

#### Naming conventions

One name, used consistently in every language:

| Where | Name |
|---|---|
| Project display name | **Offgrid** (or **OffgridLLM**, both are valid) |
| GitHub repository | `OffgridLLM` |
| Python package | `offgrid` |
| Command-line command | `offgrid` |
| Rust crates | `offgrid-db`, `offgrid-tokenbudget` |
| C++ namespace and library | `offgrid`, `liboffgrid` |
| Environment variable prefix | `OFFGRID_` (for example `OFFGRID_MODEL`) |
| Database file | `offgrid.db` |

The command is registered through `pyproject.toml`:

```toml
[project.scripts]
offgrid = "offgrid.cli:main"
```

After `pip install -e backend`, the `offgrid` command exists in your terminal.
This works even without publishing anything to PyPI.

#### Command design

Everything is a **subcommand** of `offgrid`, and every setting is a **flag**:

| Command | Purpose |
|---|---|
| `offgrid chat` | Interactive terminal chat with streaming |
| `offgrid app` | Open the desktop application |
| `offgrid serve` | Start the local API and web UI |
| `offgrid model info` | Show model file, size, context, template |
| `offgrid model check` | Verify the file exists and loads, print GPU offload status |
| `offgrid db list` | List saved chats (delegates to the Rust tool) |
| `offgrid db export` | Export a chat to Markdown or JSON |
| `offgrid db search` | Search messages |
| `offgrid db stats` | Show database statistics |
| `offgrid bench` | Run the benchmark against the selected backend |
| `offgrid config show` | Print the effective configuration |
| `offgrid --version` | Print the version |

Flags for `offgrid chat` and `offgrid serve` (shared where it makes sense):

| Flag | Meaning |
|---|---|
| `--model PATH` | Path to the `.gguf` file |
| `--backend NAME` | `llamacpp_py` or `native_cpp` |
| `--ctx N` | Context window size in tokens |
| `--gpu-layers N` | Layers offloaded to the GPU (`-1` means all) |
| `--temp F` | Sampling temperature |
| `--top-p F` / `--top-k N` | Sampling limits |
| `--max-tokens N` | Maximum tokens per answer |
| `--seed N` | Fixed seed for reproducible output |
| `--system TEXT` | System prompt |
| `--chat ID` | Resume an existing saved chat (`chat` only) |
| `--show-reasoning` | Display the reasoning channel (`chat` only) |
| `--host H` / `--port P` | Bind address and port (`serve` only, default `127.0.0.1:8000`) |

Global flags available on every command: `--config FILE`, `--data-dir DIR`,
`-v/--verbose`, `-q/--quiet`, `--help`.

#### Configuration precedence

When the same setting is defined in several places, the most specific wins:

1. Command-line flags
2. Environment variables (`OFFGRID_*`)
3. `config/default.yaml`
4. Built-in defaults

This precedence is implemented once, in a settings module, and tested.

#### Implementation notes

- Start with the standard library `argparse` so you understand subcommands, flags
  and parsing. Moving to **Typer** later is optional.
- Keep `cli.py` thin: it only parses arguments and calls services. No business logic.
- Every command must have useful `--help` text.
- Exit codes: `0` success, `1` generic error, `2` usage error.

---

## 6. Hardware and model notes

### 6.1 Memory budget

gpt-oss-20b has roughly 21 billion parameters but is a Mixture of Experts model
with only a few billion active per token. Its published weights use a 4-bit
format (MXFP4), so the model file is around 12-13 GB.

Rough budget on a GPU with 16 GB of VRAM:

| Item | Approximate size |
|---|---|
| Model weights | ~12-13 GB |
| KV cache | grows with context length (hundreds of MB to several GB) |
| Runtime overhead | ~1 GB |

Takeaways:

- It fits on 16 GB, but **context length is the lever** you tune.
- Start with a modest context (for example 4096) and increase it gradually.
- If VRAM runs out, offload fewer layers to the GPU and keep the rest in RAM.
- Always measure instead of assuming: log VRAM and tokens per second.

### 6.2 Where to get the model

- Official weights are published on Hugging Face by OpenAI under a permissive
  license. GGUF conversions are available from the llama.cpp community.
- Always download from a source you trust and note the exact filename and hash
  in `docs/decisions/model-source.md`.
- **Never commit model files** to Git. Add them to `.gitignore` from day one.

### 6.3 Performance metrics to track

- Time to first token (prompt processing speed).
- Tokens per second during generation.
- Peak VRAM and RAM usage.
- Context length used per conversation.

Create a small benchmark script early (Phase 1) and reuse it for every backend.

---

## Phase 0: Environment setup

**Goal:** a reproducible development environment and an empty but organized repo.

### Tasks

1. Create the GitHub repository and clone it.
2. Add `.gitignore`, `LICENSE`, a short `README.md` and this `ROADMAP.md`.
3. Install the toolchains, only the ones needed for the current phase:
   - Python 3.11 or newer, with a virtual environment.
   - Node.js (LTS) for the frontend later.
   - A C++ compiler and CMake for Phase 5.
   - Rust via `rustup` for Phase 6.
   - NVIDIA driver and CUDA toolkit for GPU acceleration.
4. Create the folder structure from section 5 (empty folders can hold `.gitkeep`).
5. Set up formatting and linting from the beginning:
   - Python: `ruff` and `pytest`.
   - TypeScript: `eslint` and `prettier`.
   - Rust: `cargo fmt` and `cargo clippy`.
   - C++: `clang-format`.

### Task runner: just

`offgrid` is the CLI for **using** the program; `just` is for **developing** it.
Install it (on Windows: `winget install Casey.Just`) and add a `justfile` at the root.
Python recipes assume the virtual environment is active.

```just
# Use PowerShell on Windows
set windows-shell := ["powershell.exe", "-NoLogo", "-Command"]

# List available recipes
default:
    @just --list

# Install the Python package in editable mode
setup:
    python -m pip install -e backend

# Run the terminal chat, forwarding any flags
chat *args:
    offgrid chat {{args}}

# Open the desktop app
app:
    offgrid app

# Start the local API
serve *args:
    offgrid serve {{args}}

# Run Python tests
test:
    python -m pytest backend/tests
```

Recipes work once the matching command exists. Add C++, Rust and frontend recipes
when you reach those phases.

### Concepts to understand

- Virtual environments and why dependencies are isolated.
- What CUDA is and why a CPU-only build would be much slower.
- Why a `.gitignore` for models and databases is mandatory.

### Definition of done

- `python --version`, `node --version`, `cmake --version`, `cargo --version` all work.
- The repo is pushed to GitHub with the initial structure.
- `nvidia-smi` shows the GPU.

---

## Phase 1: Load the model and chat in the terminal (Python)

**Goal:** talk to gpt-oss-20b from a terminal script with streaming output.
This is the most important phase: everything else is built on top of it.

### Step 1.1: Install llama-cpp-python with GPU support

The default `pip install` builds a CPU-only version. A CUDA build requires
compiling with the CUDA flag enabled. The exact command depends on the library
version and on your OS, so follow the project's installation instructions and
confirm in the startup logs that layers are really offloaded to the GPU.

> Pitfall: a silent CPU-only install works but is painfully slow. Always check the logs.

### Step 1.2: Minimal generation

```python
from llama_cpp import Llama

llm = Llama(
    model_path="models/gpt-oss-20b.gguf",  # use your real filename
    n_ctx=4096,        # context window
    n_gpu_layers=-1,   # try to offload everything; reduce if VRAM runs out
    verbose=True,      # keep logs on while learning
)

result = llm.create_chat_completion(
    messages=[{"role": "user", "content": "Say hello in one sentence."}],
    max_tokens=128,
)
print(result["choices"][0]["message"]["content"])
```

What each parameter means and what happens if you change it is the first thing
to explore. Try different `n_ctx` and `n_gpu_layers` values and record the results.

### Step 1.3: Streaming

Use `stream=True` to receive chunks as they are generated:

```python
for chunk in llm.create_chat_completion(messages=msgs, stream=True):
    delta = chunk["choices"][0]["delta"]
    if "content" in delta:
        print(delta["content"], end="", flush=True)
```

Understand: a *chunk* is a small piece of text, not always exactly one token.

### Step 1.4: The chat template and harmony

- Inspect which chat template the loaded model uses (it is stored in the GGUF metadata).
- Print the final prompt string that is sent to the model and read it.
- Confirm that reasoning and final answer are separated as expected.
- If the output looks wrong, the template is the first suspect.

### Step 1.5: Build the terminal chat

Create `cli/terminal_chat.py` with:

- A loop reading user input.
- A conversation history list.
- Commands: `/reset`, `/system <text>`, `/temp <value>`, `/quit`.
- Streaming output and a tokens-per-second summary after each answer.
- Graceful handling of `Ctrl+C` (stop generation, do not crash).

### Step 1.6: Define the inference interface

Refactor the working code into `backend/offgrid/inference/base.py` and
`llamacpp_py.py` using the abstract interface from section 3.2.
This refactor is what makes Phase 5 possible later.

### Step 1.7: Benchmark script

Write a script that runs a fixed prompt several times and prints:
time to first token, tokens/second, memory usage. Save results in `docs/benchmarks.md`.

### Step 1.8: Wrap it in the `offgrid` command

Move the terminal chat behind the real command so the prototype becomes the product:

- Create `backend/offgrid/cli.py` with an `offgrid chat` subcommand.
- Map the flags from section 5.1 (`--model`, `--ctx`, `--gpu-layers`, `--temp`, ...).
- Register the entry point in `pyproject.toml` and install with `pip install -e backend`.
- Add `offgrid model check` and `offgrid bench` using the existing scripts.
- Keep `cli/terminal_chat.py` only if you want it as a minimal reference example.

### Concepts to understand

- Difference between prompt processing speed and generation speed.
- Why long conversations get slower and use more memory.
- What happens when the history exceeds `n_ctx` (truncation strategies come in Phase 3).

### Definition of done

- You can chat with the model offline in the terminal with live streaming.
- The inference code lives behind an interface.
- Benchmarks are recorded.

---

## Phase 2: Persistence with SQLite (SQL)

**Goal:** save and reload conversations locally. No server needed: SQLite is one file.

### Step 2.1: Schema design

```sql
-- schema.sql (all comments and names in English)
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS chats (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    title       TEXT    NOT NULL DEFAULT 'New chat',
    system_prompt TEXT,
    created_at  TEXT    NOT NULL DEFAULT (datetime('now')),
    updated_at  TEXT    NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS messages (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    chat_id     INTEGER NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
    role        TEXT    NOT NULL CHECK (role IN ('system', 'user', 'assistant')),
    content     TEXT    NOT NULL,          -- final visible answer
    reasoning   TEXT,                      -- optional reasoning channel
    token_count INTEGER,
    created_at  TEXT    NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_messages_chat ON messages(chat_id, id);
```

Why this design:

- `ON DELETE CASCADE` removes messages when a chat is deleted.
- `reasoning` is separate so the UI can hide it and prompts can exclude it.
- The index makes loading a chat's messages fast.

### Step 2.2: Repository layer

Create `repository.py` with functions such as `create_chat`, `list_chats`,
`add_message`, `get_messages`, `rename_chat`, `delete_chat`.
Rules:

- Always use **parameterized queries** (never build SQL with string concatenation).
- Use one connection per request or a small connection helper.
- Wrap multi-step writes in a transaction.

### Step 2.3: Migrations

Add a `schema_version` table and a tiny migration runner that applies numbered
`.sql` files in order. Even a simple version teaches how real projects evolve schemas.

### Step 2.4: Full-text search (stretch)

SQLite's FTS5 extension can index message content so you can search all past chats.
Create a virtual table and keep it in sync with triggers.

### Step 2.5: Tests

Test the repository against an in-memory SQLite database (`:memory:`).
Cover creating, listing, cascade deletion and ordering.

### Concepts to understand

- Primary keys, foreign keys, indexes, transactions.
- Why parameterized queries prevent SQL injection even in a local app.
- Backup is trivial: copy the `.db` file.

### Definition of done

- The terminal chat can create, resume and delete saved chats.
- Tests for the repository pass.

---

## Phase 3: Backend API with streaming (Python + FastAPI)

**Goal:** wrap everything in a local HTTP API that any UI can use.

### Step 3.1: Project setup

- `pyproject.toml` with dependencies: `fastapi`, `uvicorn`, `pydantic`, `pyyaml`.
- Load configuration from `config/default.yaml` with environment variable overrides.
- Bind to `127.0.0.1` by default.
- Expose it as `offgrid serve` with `--host`, `--port`, `--model` and `--backend` flags.

### Step 3.2: Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | Server and model status |
| GET | `/api/chats` | List chats |
| POST | `/api/chats` | Create a chat |
| GET | `/api/chats/{id}` | Chat with its messages |
| PATCH | `/api/chats/{id}` | Rename or change the system prompt |
| DELETE | `/api/chats/{id}` | Delete a chat |
| POST | `/api/chats/{id}/messages` | Send a message, stream the answer |
| POST | `/api/chats/{id}/stop` | Cancel generation |
| GET | `/api/models` | Show the loaded model and settings |

### Step 3.3: Streaming with Server-Sent Events (SSE)

SSE is a simple one-way stream from server to browser over plain HTTP.
It fits token streaming well and is easier than WebSockets.

Event types to define:

```
event: token      data: {"text": "Hel"}
event: reasoning  data: {"text": "..."}
event: done       data: {"message_id": 42, "tokens": 187, "tps": 41.3}
event: error      data: {"message": "..."}
```

### Step 3.4: One model, one generation at a time

The model is loaded **once** at startup and shared. A GPU model usually cannot
serve parallel generations well, so:

- Use a lock or a queue so requests are processed one at a time.
- Return a clear "busy" status if a second request arrives.
- Run blocking inference in a worker thread so the event loop stays responsive.

### Step 3.5: Context management

When the conversation is longer than the context window you must decide what to send:

1. Always keep the system prompt.
2. Keep the most recent messages that fit within the token budget.
3. Reserve space for the answer (`max_tokens`).
4. Drop reasoning text of old messages (it is rarely needed in history).
5. (Stretch) Summarize old messages into a short note.

Implement this in a `prompt_builder` service and unit test it heavily.

### Step 3.6: Cancellation

If the user closes the tab or presses Stop, generation must end. Check for client
disconnects and stop the loop. Otherwise the GPU keeps working for nothing.

### Step 3.7: Error handling and logging

- Consistent error responses.
- Structured logs: request id, chat id, tokens, time.
- Never log full private conversations at default log level.

### Definition of done

- You can test every endpoint with `curl` or the built-in `/docs` page.
- Streaming works and stops cleanly on cancel.
- Long chats are truncated correctly.

---

## Phase 4: Desktop application (QML)

**Goal:** the main way to use Offgrid: a native desktop window where you chat
without opening a browser or visiting `127.0.0.1`.

### Approach

- Use **PySide6** (Qt for Python) to host the QML interface.
- The desktop app calls the Python **chat service** directly, in the same process.
  No HTTP server and no open port are needed.
- The chat service (history, prompt building, inference, storage) is shared with
  the API from Phase 3, so no logic is duplicated.
- Start it with `offgrid app`.

```
QML views <-> Python bridge (QObject) <-> chat service <-> inference + SQLite
```

### Step 4.1: Separate the chat service

Make sure the service layer does not import FastAPI. Routes and the desktop
bridge are two thin clients of the same service.

### Step 4.2: Window and layout

- `Main.qml` with a sidebar (chat list) and a conversation view.
- `ListView` backed by a `QAbstractListModel` for chats and messages.
- Input area (Enter sends, Shift+Enter adds a line).

### Step 4.3: Python to QML bridge

- Expose a `QObject` with slots: `send_message`, `stop`, `new_chat`, `delete_chat`.
- Emit signals: `token_received`, `generation_finished`, `error_occurred`.

### Step 4.4: Streaming without freezing

- Run inference in a worker thread, never on the UI thread.
- Deliver tokens to the UI through signals (queued across threads).
- The Stop button sets a flag that the generation loop checks on every token.

### Step 4.5: Features

1. Create, rename and delete chats.
2. Live streaming answers with Markdown and readable code blocks.
3. Collapsible reasoning section.
4. Model selector and settings (temperature, context, system prompt).
5. Model loading indicator, so the window is responsive while weights load.
6. Dark and light theme.

### Definition of done

- `offgrid app` opens a window, chats with streaming, and keeps history after restart.

---

## Phase 5: Native inference core (C/C++)

**Goal:** replace the Python wrapper with your own C++ code that calls llama.cpp.
This is where you learn what the wrapper was hiding.

### Step 5.1: Build llama.cpp as a dependency

- Add llama.cpp as a Git submodule or fetch it with CMake `FetchContent`.
- Pin a specific commit for reproducibility.
- Build with CUDA enabled.

### Step 5.2: Understand the C API lifecycle

Conceptual order of operations (names may change between versions, so read the
headers of your pinned commit):

1. Initialize the backend.
2. Load the model from the `.gguf` file.
3. Create a context (sets `n_ctx`, batch sizes, threads).
4. Tokenize the prompt.
5. Decode the prompt batch (fills the KV cache).
6. Build a **sampler chain** (temperature, top-k, top-p, and so on).
7. Loop: sample a token, check for end-of-generation, convert to text, decode it.
8. Free sampler, context and model in the right order.

### Step 5.3: Design the C++ class

```cpp
// Conceptual API (all identifiers and comments in English)
class Engine {
public:
    explicit Engine(const EngineConfig& config);
    ~Engine();

    // Streams generated text pieces through the callback.
    // Return false from the callback to stop generation.
    void generate(const std::string& prompt,
                  const SamplingParams& params,
                  const std::function<bool(const std::string&)>& on_piece);

    int count_tokens(const std::string& text) const;
};
```

Use RAII so resources are always released and avoid raw `new`/`delete`.

### Step 5.4: Chat template in C++

The engine can either receive an already formatted prompt from Python, or apply
the template itself using llama.cpp's template helpers. Start with Python
formatting the prompt (simpler), then move it into C++ as a stretch.

### Step 5.5: A standalone C++ test program

Before binding to Python, write `native/src/main.cpp`: a tiny command-line chat.
If it works, the core is healthy and any later bug is in the binding.

### Step 5.6: Expose it to Python

Pick **one** approach:

| Option | Pros | Cons |
|---|---|---|
| **pybind11** | Natural Python objects, callbacks easy | Extra build dependency |
| **C ABI + ctypes/cffi** | Very small and stable surface | More manual work, careful with memory |
| **Separate process (local socket)** | Crash isolation, language agnostic | More moving parts |

Recommendation: pybind11 for learning; keep the C ABI idea as an alternative.

Be careful with:

- The GIL: release it during long generation if possible.
- Callbacks from C++ into Python and exceptions crossing the boundary.
- Memory ownership: who frees what.

### Step 5.7: Implement `native_cpp.py`

Create the second backend that satisfies `InferenceBackend`, then add a config option
`inference.backend: llamacpp_py | native_cpp`.

### Step 5.8: Compare

Run the Phase 1 benchmark against both backends and document results honestly.
They may be close, because both use the same engine. The real win is understanding and control.

### Definition of done

- The API can run on either backend by changing one config value.
- A standalone C++ chat binary exists and is documented.

---

## Phase 6: Rust components

**Goal:** give Rust a real, useful job instead of a token appearance.

### Option A: `offgrid-db` (recommended first)

A Rust binary (`offgrid-db`) that works on the SQLite file. The Python `offgrid` command
exposes it as the `offgrid db` subcommand by delegating to this binary:

- `offgrid db list` shows chats.
- `offgrid db export <id> --format md|json` exports a conversation.
- `offgrid db search "<query>"` searches message text.
- `offgrid db stats` shows counts and token totals.
- `offgrid db vacuum` compacts the database.

Suggested crates: `clap` (arguments), `rusqlite` (SQLite), `serde` and `serde_json`
(JSON), `anyhow` (errors).

What you learn: ownership and borrowing in a practical setting, error handling
with `Result`, and a clean CLI design.

### Option B: `offgrid-tokenbudget` library

A small library that decides which messages fit in the context window.
It could be exposed to Python with **PyO3** and `maturin`, replacing the Python
`prompt_builder` truncation logic.

Why it fits Rust: pure logic, easy to test, fast, no runtime surprises.

### Option C: a Rust inference client or tiny HTTP front

Less necessary, but possible if you want to practice async Rust (`tokio`, `axum`).
Only do this if A and B are finished.

### Quality rules

- `cargo fmt` and `cargo clippy` must pass.
- Unit tests for core logic, plus one integration test using a temporary database.

### Definition of done

- At least `offgrid-db` works on a real database produced by the app.

---

## Phase 7: Optional web frontend (TypeScript)

**Goal:** a browser interface on top of the Phase 3 API. The desktop app is the
main interface; this phase is a secondary client.

### Step 7.1: Tooling

- **Vite + vanilla TypeScript** to learn the DOM and streams. Move to React only if it hurts.

### Step 7.2: Features

- Chat list, message view, input box and Stop button.
- Live streaming with Markdown rendering.

### Step 7.3: Consuming the stream

Because sending a message is a `POST`, use `fetch` and read `response.body` with a
stream reader (`EventSource` only supports `GET`). Buffer incomplete lines, decode
UTF-8 with a streaming `TextDecoder` and cancel with `AbortController`.

### Step 7.4: Safety and serving

- Sanitize rendered Markdown: model output is untrusted text.
- Build static files and let FastAPI serve them with `offgrid serve`.

### Definition of done

- Open `http://127.0.0.1:8000` and see the same chats as in the desktop app.

---

## Phase 8: Packaging, tests and GitHub release

**Goal:** make the project pleasant for other people (and for future you).

### Step 8.1: Testing strategy

| Layer | Tool | What to test |
|---|---|---|
| Repository | pytest | SQL logic against in-memory DB |
| Prompt builder | pytest | Truncation edge cases |
| API | pytest + FastAPI test client | Routes with a **fake** inference backend |
| Frontend | Vitest (optional) | Stream parser |
| C++ | CTest or Catch2 | Tokenization helpers, config parsing |
| Rust | `cargo test` | CLI logic, token budget |

A **fake inference backend** that returns canned text lets you test everything
without loading a 12 GB model. This is a major quality-of-life win.

### Step 8.2: Continuous integration (YAML)

GitHub Actions workflow that runs linters and tests on every push.
CI will not have your GPU, so it only runs tests that use the fake backend.

### Step 8.3: Docker (optional)

- A Dockerfile for the backend and frontend.
- GPU access requires the NVIDIA container toolkit and a compose file with GPU reservations.
- Mount `models/` and the database folder as volumes, never bake them into the image.

### Step 8.4: Documentation

- `README.md`: what it is, screenshot, quick start, hardware requirements.
- `docs/architecture.md`: the diagrams from this roadmap, kept up to date.
- `docs/decisions/*.md`: decision records.
- A `CONTRIBUTING.md` if you want others to participate.

### Step 8.5: Release checklist

- [ ] No secrets, personal chats or model files in Git history.
- [ ] License file present and compatible with dependencies.
- [ ] README explains how to download a model and where to put it.
- [ ] Tagged release (`v0.1.0`) with a changelog.
- [ ] `offgrid --help` documents every subcommand and flag.
- [ ] Known limitations listed honestly.

---

## Milestone checklist

Use this as the living checklist. Tick items as you finish them.

### M0 — Foundation
- [ ] Repository, structure and tooling
- [ ] Toolchains installed and verified

### M1 — Terminal chat
- [ ] Model loads on GPU
- [ ] Streaming works in terminal
- [ ] Harmony template understood and verified
- [ ] Inference interface defined
- [ ] `offgrid chat` command with flags
- [ ] Benchmark recorded

### M2 — Persistence
- [ ] Schema and migrations
- [ ] Repository with tests
- [ ] Terminal chat saves and resumes chats

### M3 — API
- [ ] All endpoints implemented
- [ ] `offgrid serve` command
- [ ] SSE streaming with cancel
- [ ] Context truncation tested

### M4 — Desktop app (QML)
- [ ] Chat service independent from FastAPI
- [ ] `offgrid app` window with chat list and messages
- [ ] Streaming in a worker thread with Stop button
- [ ] Settings and model selector

### M5 — Native core
- [ ] llama.cpp builds with CUDA through CMake
- [ ] Standalone C++ chat works
- [ ] Python binding and second backend
- [ ] Backend comparison documented

### M6 — Rust
- [ ] `offgrid-db` list, export, search, stats
- [ ] (optional) `offgrid-tokenbudget` with PyO3

### M7 — Web UI (optional)
- [ ] Browser chat with streaming over the API

### M8 — Release
- [ ] CI green
- [ ] Docs complete
- [ ] `v0.1.0` published

---

## Risks and pitfalls

| Risk | Why it happens | Mitigation |
|---|---|---|
| Out of VRAM | Context too large or too many layers on GPU | Lower `n_ctx`, offload fewer layers, monitor memory |
| Garbled or odd answers | Wrong chat template or harmony handling | Print the final prompt, compare with the model card |
| Very slow generation | CPU-only build or layers not offloaded | Check startup logs, confirm CUDA build |
| Model not supported by the wrapper version | New architectures need recent llama.cpp | Update or pin a known good version, check release notes |
| Build failures on Windows | Compiler, CUDA and CMake version mismatch | Document exact versions, use a clean build directory |
| UI freezes during generation | Blocking inference on the main thread | Worker thread, async streaming |
| GPU keeps running after cancel | No disconnect handling | Check the stop flag every token |
| Repository bloat | Model or DB committed by accident | `.gitignore` first, pre-commit check on file size |
| Scope creep | Too many languages at once | Finish each phase before starting the next |
| Rendering unsafe HTML | Model output treated as trusted | Sanitize Markdown output |

---

## Glossary

- **Token:** a piece of text (word fragment) the model reads and writes.
- **Context window:** maximum tokens the model can consider at once.
- **KV cache:** stored attention data for already processed tokens.
- **Quantization:** reducing weight precision to save memory.
- **GGUF:** the single-file model format used by llama.cpp.
- **Sampler:** the logic that picks the next token from probabilities.
- **Temperature:** randomness control; low is focused, high is creative.
- **Top-p / top-k:** limit sampling to the most likely candidates.
- **Prefill:** processing the prompt before generating.
- **Decode:** generating tokens one at a time.
- **SSE:** Server-Sent Events, a one-way HTTP stream.
- **MoE:** Mixture of Experts, only part of the network runs per token.
- **Harmony:** the chat/reasoning format used by gpt-oss models.
- **RAII:** C++ pattern where resource lifetime is tied to object lifetime.
- **FFI:** foreign function interface, calling code across languages.

---

## Working method

The project is built to be **understood**, not just completed. For every file:

1. Write or paste the code.
2. Read it line by line and explain what each part does.
3. Run it, break it on purpose, and observe the result.
4. Write one short note in `docs/decisions/` if a choice mattered.
5. Commit with a clear message (`feat:`, `fix:`, `docs:`, `test:`).

Suggested pace: one phase at a time, and do not start Phase N+1 until the
Definition of done of Phase N is met.

> **Next action:** start Phase 0, then Phase 1, Step 1.1.
