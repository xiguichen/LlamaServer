# LlamaServer — agent guide

iOS app that runs llama.cpp in-process and exposes an OpenAI-compatible HTTP
API (SwiftUI UI + Telegraph server). No separate server binary.

**Keep this file short.** It is prepended to the system prompt of every agent
turn, and a long prompt measurably degrades the model's tool calling
(`docs/TOOL-CALLS.md` → *Prompt dilution*). Put detail in `docs/`, not here.

## Local development

No local Xcode build or test runs — use CI (`docs/CI.md`). Run
`bash scripts/check-swift.sh <file>` after each `.swift` edit.

## Read when you need it

| Doc | Load it when |
|---|---|
| [`docs/STACK.md`](docs/STACK.md) | upstream links and versions (model card, llama.cpp, Telegraph, XcodeGen) or pointing a client at the server |
| [`docs/ENGINE.md`](docs/ENGINE.md) | touching `LlamaInference.swift`: MTP rounds, sampling, generation loop/timings, context recreate, decode-failure recovery |
| [`docs/MEMORY.md`](docs/MEMORY.md) | touching KV cache, context sizing/clamping, YaRN, or the memory budget |
| [`docs/MOE-STREAMING.md`](docs/MOE-STREAMING.md) | loading Qwen4-35B-A3B / a MoE larger than RAM: expert slots, ubatch 1, remaining gaps |
| [`docs/TOOL-CALLS.md`](docs/TOOL-CALLS.md) | touching tool prompts, parsing, streaming filters, thinking switches — or debugging a turn that fails to call a tool |
| [`docs/SMALL-MODEL.md`](docs/SMALL-MODEL.md) | running `qwen3.5:4b`, or an agent announces a tool and stops |
| [`docs/API.md`](docs/API.md) | touching request/response types, token limits, `stop`, `enable_thinking`, OpenAI field presence |
| [`docs/LOGGING.md`](docs/LOGGING.md) | adding log lines, changing the in-app panel, or fetching logs |
| [`docs/OPERATIONS.md`](docs/OPERATIONS.md) | debugging a deployed build, uploading an IPA, or running on-device compliance tests |
| [`docs/CI.md`](docs/CI.md) | CI configuration: test & build jobs (macos-latest runner, xcodegen + xcodebuild) |
| [`docs/PERFORMANCE.md`](docs/PERFORMANCE.md) | making or repeating any performance claim (measured baseline, method, disproved claims) |
| [`docs/BENCH.md`](docs/BENCH.md) | running the on-device benchmark or adding a PERFORMANCE.md row |
| [`.github/workflows/build.yml`](.github/workflows/build.yml) | CI configuration: test & build jobs (macos-latest runner, xcodegen + xcodebuild)


## Commit & push cadence

Work in small steps, one logical change per commit. After each step: update the
owning doc (`docs/MOE-STREAMING.md`, `docs/ENGINE.md`, …) with what changed and
what the next step is, then commit and `git push` before starting the next step.
Do not batch several steps into one commit, and do not leave a finished step
uncommitted. A step that cannot be verified says so in its doc line.

## Build & test

Local Xcode build/test is not possible. Push and let CI run; use the wrappers —
`bash scripts/ci-wait.sh <run-id>` and `bash scripts/ci-logs.sh <run-id>`. Never
`curl` GitHub. The test job must pass; the build job produces the IPA.

`swiftc -parse` is the local syntax gate: `bash scripts/check-swift.sh <file>`
after every `.swift` edit, and `bash scripts/install-hooks.sh` once per clone to
make the pre-commit hook enforce it.

## CI notes

- **No `Package.swift`.** The project is defined in `project.yml` (XcodeGen). Always edit `project.yml`, never the `.xcodeproj`; CI regenerates it and it is never committed.
- `vendor/llama.xcframework` is prebuilt, fetched by `bash scripts/fetch-llama-xcframework.sh` from the `xiguichen/llama.cpp` fork's latest release (or a tag via `LLAMA_TAG`). There is no local llama.cpp compilation.
- The framework download is cached across runs by release tag + script hash.

## Architecture

- **Single process.** llama.cpp linked as a framework (`import llama`), runs in-process.
- **HTTP server**: Telegraph. Streaming requests are intercepted via `interceptHandler` on `StreamableServer` and written straight to `HTTPConnection`.
- **Serial inference queue**: `DispatchQueue(label: "llama.inference.serial")` — every `LlamaInference` call goes through it (not thread-safe).
- **Context recreated** every 10 generations to flush Metal/allocator state. The recreate runs off the response path and the prefix-reuse snapshot survives it. See `docs/ENGINE.md`.
- **Streaming** flushes each token as SSE, with empty delta keep-alives every 2 s; **non-streaming** runs synchronously on the serial queue.

## Key source files

| File | Role |
|------|------|
| `Sources/App/LlamaInference.swift` | C API wrapper: load model, tokenize, decode, sample (MTP-aware) |
| `Sources/App/LlamaHTTPServer.swift` | Telegraph routes, streaming handler, tool-call parsing, recreate logic |
| `Sources/App/OpenAIModels.swift` | Codable OpenAI request/response types + `ChatRequestSpec` (pure 400-on-missing-model) |
| `Sources/App/ToolCallParser.swift` | Parse JSON/XML `<tool_call>` envelopes and `<think>` blocks; streaming filters |
| `Sources/App/ToolPrompt.swift` | Pure tool-schema injection, wire-format detection, history replay |
| `Sources/App/ThinkingSwitch.swift` | Pure: closes the reasoning block when `enable_thinking:false` |
| `Sources/App/ServerViewModel.swift` | @MainActor glue: model library, start/stop engine, UI state |
| `Sources/App/KVCacheSpec.swift` | Pure KV decisions: bytes/token, head dims, quant capability, context clamp, YaRN |
| `Sources/App/RecreateTracker.swift` | Pure: when a recreate is due, and its off-response-path placement |
| `Sources/App/ReuseSurvival.swift` | Pure: the prefix-reuse snapshot survives `recreateContext()` |
| `Sources/App/FileLogger.swift` | Crash-survivable on-disk log; error/warn fsync'd, info+ buffered |
| `Sources/App/LogRouter.swift` | Pure: which file (server/inference/payloads) a line lands in |
| `Sources/App/LogPanelSpec.swift` | Pure panel budget: basic-only filter, line cap, truncation |
| `Sources/App/LogFetchSpec.swift` | Pure `GET /logs` contract |
| `Sources/App/UpdateSpec.swift` / `UpdateStore.swift` | Self-upgrade contract + the upload's filesystem half |
| `Sources/App/StartupTimer.swift` | Pure startup-phase accumulator (`load phases:` / `Startup gap:`) |
| `Sources/App/PrefillStats.swift` | Pure `prefill=` segment: rate over **decoded** tokens + `(X of Y, Z reused)` |

## Invariants (do not break)

- **One queue.** Never call `LlamaInference` off `llama.inference.serial`.
- **Prefix reuse.** Dense caches trim with `seq_rm`; hybrid/SSM caches cannot trim a suffix and restore a whole-state snapshot instead. `docs/ENGINE.md`.
- **`unload()` before discarding `LlamaInference`**, or the multi-GB Metal allocation stays resident and the next model load returns NULL (OOM).
- **`llama_memory_clear(mem, false)`** — `true` memsets the buffers (~39 ms for a 2 GiB q8_0 KV) and buys nothing.
- **The memory ceiling is measured**, never an assumed fraction of RAM; the MTP draft context counts at its own size and the context plan reserves its measured compute. `docs/MEMORY.md`.
- **Tool calls use the model's own wire format**, replay assistant `tool_calls` into history, and serialize arguments with `.fragmentsAllowed` (without it a scalar argument raises an uncatchable ObjC exception → process abort). `docs/TOOL-CALLS.md`.
- **A tool turn filters reasoning then tool envelopes** (`ReasoningStreamFilter` → `ToolStreamFilter`).
- **OpenAI field presence is load-bearing**: `logprobs`/`refusal`/`content` are explicit null when absent, and a missing/empty `model` is a 400. These gate the compliance tests. `docs/API.md`.
- **Context-cap messages name the real cause** (model window vs memory), never "to fit device memory" by default.

## Performance

**Measured, not inferred — [`docs/PERFORMANCE.md`](docs/PERFORMANCE.md) is the only source of numbers.** Read it before quoting or measuring; add a row when you measure. Never infer performance from code.

A19 Pro, 4B Q4_K_M: prefill 170–350 t/s for new tokens; generation 10–17 t/s at 24–48k context (shorter context is faster); `verify-gpu` is 80–90% of each MTP round. Thermals swing ~30%: quote the context and pair A/B runs. MTP depth 2 (current): **+1.6–4.8%** vs depth 1 at ≤14k prompt tokens, **−2.5%** at 21k; depth 1 vs MTP off is **+11–16%** generation / −4% prefill.

## Tests

- Pure-logic specs in `Tests/LlamaServerTests/` — no model file, no inference, all run in CI: OpenAI models, tool parser/prompt, thinking switch, chat-spec compliance, log routing/fetch, prefill stats, update spec/store, and the engine specs (`Mtp*`, `KVCacheSpec`, `MemoryBudget`, `DecodeRetry`). Add new sources to `project.yml`; do not `import` the app module (tests compile app sources directly).
- Run focused: `xcodebuild test -project LlamaServer.xcodeproj -scheme LlamaServerTests -sdk iphonesimulator -destination 'platform=iOS Simulator,name=iPhone 17' -only-testing:LlamaServerTests/ToolCallParserTests CODE_SIGNING_ALLOWED=NO`
- Local machine is CLT-only (no XCTest): `bash scripts/check-swift.sh` checks Swift syntax and `xcodegen generate` validates the project; CI runs the tests.

## Style

- `OSAllocatedUnfairLock` for thread-safe flags/counters (not the `os_unfair_lock` C API).
- No `#warning` — use `FileLogger.shared.warn(...)` for recoverable issues.
- Logging rules (levels, routing, fsync policy, panel budget) are in `docs/LOGGING.md`.

## Agent execution rules (all models; small models must follow exactly)

1. **Act in the first turn.** Keep making tool calls until the task is done.
   Never end a turn with "Let me…", "I'll…", "Using…", or a plan.
2. **One task, one file.** Read the target before editing; keep each edit to a
   short, unique anchor (≤3 lines).
3. **Verify every edit.** Run `bash scripts/check-swift.sh <file>` after each
   `.swift` edit and fix the error before the next edit.
4. **No claims without output.** "Done/fixed/passing" requires the check or CI
   output in the same turn.
5. **CI only.** Never run `xcodebuild` locally and never `curl` GitHub; use the
   wrappers in `docs/CI.md`.
6. **No invented tools.** There is no `brainstorming`, `gh`, `notes`, or skill
   tool. To use a skill, `read` its `SKILL.md`.
7. **Stop after two failures.** `git checkout -- <file>`, report the failing
   output, and stop. Do not try a third blind fix.
8. **Evidence for numbers.** Performance/device claims come only from
   `docs/PERFORMANCE.md` or a log you just read; otherwise say "unknown".
9. **Small model.** For `qwen3.5:4b`, start with `bash scripts/pi4b.sh`.
