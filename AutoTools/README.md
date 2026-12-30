# AutoTools (`btls`) — Self-Evolving Tool Store & Minimal OS Agent Harness

A zero-dependency (Python 3.9+ stdlib-only) framework for **automated tool self-evolution**: online solving agents stay laser-focused on solving tasks via plain Python imports from a shared `tools/` package, while an offline **Librarian Maintainer Agent** continuously creates, composes, refactors, and prunes tools verified by an automated **Constitutional Commit Gate** on real historical workspaces.

---

## Core Self-Evolution Loop

```
  Online Solving Batch (btls run / btls batch)
    ├─ Mounts <store>/tools/ + concise tools/INDEX.md
    ├─ Auto-instruments tools.* calls via sitecustomize.py (zero serialization overhead)
    │   └─ Tracks direct vs nested calls (ContextVar call stack across threads/parallel),
    │      class methods, CLI invocations, latency, errors & per-tool LLM ops attribution
    └─ Records traces, clean pitfalls, scores & read-only workspace snapshots (symlink-preserving)
                                   │
                                   ▼
  Offline Librarian Maintainer Agent (btls maintain)
    ├─ Inputs: BATCH_DIGEST.md + TOOL_TELEMETRY.md / telemetry.json + $BTLS_SNAPSHOTS_DIR
    ├─ Works inside an isolated staging copy of tools/ (never corrupts live tools/)
    └─ Can create, refactor, freely compose (incl. nested LLM tools), or prune zombie tools
                                   │
                                   ▼
  Constitutional Commit Gate (validate_tools_commit)
    ├─ Static AST checks: syntax, cycles, broken imports (`used_by` protection),
    │   composition depth, configurable LLM nesting depth (`--max-llm-depth`),
    │   per-module LOC cap + shrink-only ratchet (`--max-tool-lines`)
    ├─ Budgets & Docs: per-batch change budget, active tool cap, complete INDEX.md
    ├─ Real-Workspace Replay Tests: executes all tools/tests/test_*.py in isolated
    │   subprocesses (with temporary ToolBridgeServer for `llm()`/`agent()` tools)
    │   verifying >= 2 real historical task snapshots within `--test-timeout`
    └─ 1-shot automatic `librarian_repair` on rejection; atomic promotion + versioned `history/vNNNN/`
```

---

## Architecture

### 1. Thin Online OS Kernel (`btls run`)
- **Single JSON tool primitive**: The LLM only ever sees `bash(command, timeout_s?)` (~0.4K static prefix).
- **Editable provider-native memory**: Live `transcript.json` with mid-turn tail preservation and HTTP 400 rollback across 4 native SSE-streaming protocols (`openai_responses`, `openai_chat`, `anthropic`, `gemini`).
- **Runtime primitives**: Persistent Python kernel (`btls py`), workspace checkpoints (`btls checkpoint`), host-only verifier (`--verify`), `flock`-synchronized `TreeLedger` & `[meter]`, and `btls_sdk` (`llm`, `agent`, `parallel`, `tools`, `traces`, `checkpoint`, `memory`, `state`).
- **Plain `tools/` Python package with zero-overhead auto-telemetry**: When `--store <dir>` (or read-only `--tools-dir <dir>`) is mounted:
  - Concise `tools/INDEX.md` (2–3 lines per tool) is surfaced directly to the solver—zero search friction, zero forced workflow, zero reflection/registration chores.
  - An auto-injected `sitecustomize.py` hook transparently instruments `tools.<mod>.<fn>` and class methods inside any Python subprocess (`python3`, conda/venv, `btls py`) with **zero serialization overhead** for Tensors/DataFrames, tracking **direct calls** vs **nested dependency calls** (`C -> A`, including across `btls_sdk.parallel()` worker threads), per-tool LLM call attribution, latency, and errors automatically.

### 2. Offline Tool-Library Maintainer Agent (`btls maintain`)
Wakes offline after every batch of `K` tasks as an internal platform engineer:
- **High-SNR inputs (auto-packed)**:
  - `BATCH_DIGEST.md`: pass/fail, scores, turns, clean extracted pitfalls/errors (with harness `[meter]` lines stripped), and read-only paths to real task workspace snapshots (`$BTLS_SNAPSHOTS_DIR`).
  - `TOOL_TELEMETRY.md` & `telemetry.json`: direct vs nested task-level adoption, per-module `LOC`, replay `Test(s)` durations, error rate, consecutive unused batches (`batches_unused`), static **`used_by`** dependency protection, `uses_llm` / `uses_agent` / `llm_depth` / `llm_ops_total`, composition depth, and recent Commit Gate rejection history.
- **Full freedom to maintain `tools/`**:
  - **Create** new tools (pure Python functions, classes, CLI scripts, or tools using `btls_sdk.llm()` / `parallel()` / `agent()`).
  - **Refactor & generalize** brittle or failing tools while respecting the LOC ratchet.
  - **Freely compose** higher-level tools (`tools/C.py` importing `tools/A.py` & `tools/B.py` with branching, retries, or checks—while keeping primitives visible in `INDEX.md`).
  - **Prune** zombie or high-error tools (protected by `used_by` so live dependencies are never accidentally deleted).
- **Constitutional Commit Gate (`validate_tools_commit`)**:
  1. **No broken imports (`used_by` protection)** & zero syntax errors/cycles.
  2. **Controlled composition & LLM nesting**: configurable `--max-composition-depth` and `--max-llm-depth` (`0` forbids LLM-in-LLM nesting; `k > 0` permits up to `k` nesting levels).
  3. **Change budget, tool cap & LOC ratchet**: per-batch change budget (`--max-changes`), active tool cap (`--max-tools`), and per-module LOC cap (`--max-tool-lines`, with a shrink-only ratchet for legacy modules).
  4. **Complete, concise `tools/INDEX.md`** (`<= 4500` chars; every active module must be documented).
  5. **Real-workspace replay & regression tests**: every `tools/tests/test_*.py` must pass in an isolated subprocess within `--test-timeout`, and new/modified tools must replay against `>= 2` real historical task snapshots. Includes automatic 1-shot `librarian_repair` on gate failure; live `tools/` is never corrupted, and rejection reasons + test runtimes are persisted to `state.json` for cross-batch memory.

### 3. Scale-Ready Parallel Batch Runner (`btls batch`)
Built directly into `src/btls/batch.py` (pure stdlib) for running multi-batch evolution at scale:
- **Parallel execution, GPU slot leasing & resumability**: Ingests any JSONL task pool (`{"task_id", "prompt", "setup_cmd"?, "verify_cmd"?, "workdir"?}`), leases CUDA devices across workers (`--gpus 0,1`), bounds `snapshots/` disk usage (`--max-snapshots`), and automatically invokes `maintain_tools()` after every batch.
- **Strictly leak-free held-out OOD learning curve (`--heldout`, `--eval-every`)**: Periodically evaluates unseen held-out tasks with ONLY read-only `--tools-dir` mounted (never recorded into `snapshots/`, `state.json`, or `traces/`), appending pass rate, score, turns, tokens, cost, and tool adoption rate to `<store>/eval_curve.jsonl` (`btls store curve`).
- **Streaming auto-maintenance**: Calling `btls run --store <dir> --auto-maintain-every 5` automatically triggers the offline maintainer every `K` tasks under a non-blocking `flock` guard.

---

## Quick Start

```bash
cd AutoTools

# Install editable (zero third-party dependencies)
pip install -e .
# or run directly without installing:
PYTHONPATH=src python3 -m btls --help
```

### Option A — Multi-batch tool self-evolution with `btls batch`

```bash
export BTLS_API_KEY=...
export ML_PYTHON=$(which python3)   # or path to your conda/venv Python

# 1. Generate a 300-task + 30-OOD multi-family ML benchmark JSONL pool
"$ML_PYTHON" examples/ml_suite/generate_suite.py \
  --num-tasks 300 --heldout 30 --python "$ML_PYTHON"

# 2. Run parallel batches with automatic offline maintenance + leak-free OOD eval curve
PYTHONPATH=src python3 -m btls batch \
  --store output/ml_suite/store \
  --tasks output/ml_suite/tasks.jsonl \
  --heldout output/ml_suite/heldout.jsonl \
  --heldout-limit 12 --batch-size 6 --concurrency 6 --eval-every 5 \
  --max-tools 16 --max-changes 5 --max-tool-lines 500 --test-timeout 60 \
  --python "$ML_PYTHON" \
  -p openai_chat --api-base https://api.openai.com/v1 -m gpt-4.1

# 3. Inspect tool health telemetry & held-out OOD learning curve
PYTHONPATH=src python3 -m btls store status --store output/ml_suite/store
PYTHONPATH=src python3 -m btls store curve  --store output/ml_suite/store
```

### Option B — Individual tasks & manual / streaming maintenance

```bash
# Solve tasks attached to a shared store (auto-maintaining every 5 tasks)
PYTHONPATH=src python3 -m btls run \
  -p openai_chat --api-base https://api.openai.com/v1 -m gpt-4.1 \
  --store ./my_store \
  --auto-maintain-every 5 \
  --task-id task_01 \
  --verify "pytest -q" \
  "Solve task 01..."

# Inspect pending digest or invoke the offline maintainer manually
PYTHONPATH=src python3 -m btls store digest --store ./my_store
PYTHONPATH=src python3 -m btls maintain --store ./my_store -m gpt-4.1
```

---

## Module Layout

| File | Responsibility |
| :--- | :--- |
| `src/btls/tools_pkg.py` | Plain `tools/` AST analyzer (`used_by`, `uses_llm`, `llm_depth`, composition depth), `sitecustomize.py` zero-overhead auto-telemetry hook, Constitutional Commit Gate |
| `src/btls/store.py` | `ToolStore`, `BATCH_DIGEST.md` + `TOOL_TELEMETRY.md` packer, Offline Librarian Maintainer Agent (`maintain_tools`, `maybe_auto_maintain`) |
| `src/btls/batch.py` | Scale-ready parallel `BatchRunner` (`btls batch`), GPU slot leasing, JSONL task pool loader, resumability & leak-free OOD `eval_curve.jsonl` |
| `src/btls/agent.py` | Minimal OS agent loop, lossless command archive, host verifier, store recorder & auto-maintain hook |
| `src/btls/prompt.py` | Thin OS prompt + optional `tools/INDEX.md` injection + single `bash` schema |
| `src/btls/toolbridge.py` | Host Unix-socket RPC for external `--tools`/MCP, stateless `llm()` (with tool-stack billing), and raw `traces` search |
| `src/btls/traces.py` | Raw trajectory & error→recovery pitfall archive with stdlib BM25 search |
| `src/btls/checkpoint.py` | Content-addressed workspace snapshot/diff/restore primitive |
| `src/btls/pykernel.py` | Persistent per-session stateful Python kernel (`btls py`) |
| `src/btls/providers.py` | Stdlib-only SSE-streaming adapters (`openai_responses`, `openai_chat`, `anthropic`, `gemini`) |
| `src/btls/shell.py` | Self-timed `bash -lc`, process-group kill on timeout, output spill-to-file |
| `src/btls/transcript.py` | Editable provider-native `transcript.json`, mid-turn tail preservation, HTTP 400 rollback |
| `src/btls/ledger.py` | `flock`-synchronized tree ledger (runs + `llm_ops` + per-tool attribution + `tool_calls` + shared boundaries) |
| `src/btls/meter.py` | One-line `[meter]` resource status footer |
| `src/btls/sdk.py` | `btls_sdk`: `llm`, `agent`, `parallel`, `tools`, `traces`, `checkpoint`, `memory`, `state` |
| `src/btls/cli.py` | `btls run|batch|maintain|store|py|tools|traces|checkpoint|status|trace` |
| `src/btls/integrations/harbor.py` | Harbor `BaseAgent` adapter |
| `examples/ml_suite/` | Procedural 300-task + 30-OOD multi-family ML benchmark & paired A/B evaluation |
| `examples/airs_bench/` | AIRS-Bench evolution & paired strict OOD A/B runners |
| `examples/mlebench_gpu_evo/` | MLE-bench multi-GPU evolution & paired OOD A/B runners |
| `results/` | Completed experiment reports, curves, figures, and evolved toolkits ([results/README.md](results/README.md)) |

---

## Completed Experiments

- **MLE-bench 120-Task Multimodal GPU Evolution × Official Kaggle OOD**: [results/mlebench_gpu_120/REPORT.md](results/mlebench_gpu_120/REPORT.md) (`Valid 66.7% → 91.7%`, `Medal 16.7% → 33.3%`, `Avg Kaggle Percentile 42.82% → 59.42%`, `Cost/Medal -52.6%`; 9 evolved tools).
- **AIRS-Bench 20-Task Evolution & Paired A/B**: [results/airs_bench_20/README.md](results/airs_bench_20/README.md) (`Mean Normalized Score 0.4212 → 0.5613 (+33.3%)`, `Total Tokens -35.1%`, `Cost -15.7%`; 5 evolved tools including emergent `llmvote.py`).

---

## Running Tests

```bash
cd AutoTools
PYTHONPATH=src:. python3 -m unittest discover -s tests -v
```
