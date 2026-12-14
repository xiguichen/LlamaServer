# MoE expert streaming (Qwen4-35B-A3B)

Status of running a MoE GGUF larger than physical RAM on an iPhone, and the
gaps that remain. Numbers here come from the fork's `docs/fork/HANDOFF.md`
(2026-12-08, Linux VM) — **no Qwen4 run has been measured on a device yet**.

## Target

`Qwen/Qwen4-35B-A3B` Q4_K_M: 32.9 GB across 3 shards, 40 MoE layers, 256
experts, 8 active. Fork breakdown (HANDOFF):

| Part | Size | Treatment |
|---|---|---|
| Dense weights (attention, shared experts, router, output, token_embd, norms) | ~3.2 GB | mapped; resident only in `mmap-resident` mode |
| Routed experts (`*_exps`) | ~18.1 GB | mapped, read on demand via the expert slot cache |
| PLE table (`per_layer_token_embd`) | ~11.5 GB | mapped, token-indexed rows only |

## What the app does now

1. **Admission** (`MemoryBudget.modelAdmission`): the size is the **whole shard
   set** in the directory, not the selected file — Qwen4's shard 1 is
   metadata-only. A set over the per-process budget is pinned to
   `LLAMA_LOAD_MODE_MMAP`; a set over physical RAM is attempted only as a
   mapping (`streamed`). Missing shards are logged; llama.cpp refuses the load
   until the set is complete.
2. **Probe** (`no_alloc`, mmap off — the loader asserts that pairing):
   before the real load, read the model's total size across shards and its
   expert count, because a sharded model's first shard can fit RAM while the
   whole model does not.
3. **CPU experts**: when the probed model exceeds physical RAM, `*_exps` is
   overridden to the CPU buffer type (the fork's `--cpu-moe`) and weight
   repacking is turned off (`-nr`: CPU_REPACK would copy ~17 GB of experts into
   RAM). `n_gpu_layers = 999` then never allocates a GPU buffer for the expert
   set; the experts stay host weights read through the mapping.
4. **Post-load check**: `llama_model_size` (all shards) over physical RAM is
   admitted only when the GGUF reports MoE experts (`*.expert_count > 1`).
   A dense model this size is freed and refused with its total size.
5. **Budget**: a streamed MoE is charged **0** against the 8.5 GiB system wired
   cap — its weights stay file-backed and reclaimable, so only KV + compute +
   the expert cache are private. Non-streamed models keep the existing charge.
6. **Expert cache** (`ExpertStreamSpec`): for `qwen4exp` only, slots are funded
   from KV the context plan did not need, capped at 32 (32 × 70.8 MB ≈ 2.27 GB),
   plus a 256 MB safety margin held back in the plan. The context is granted
   first and is never shrunk to buy cache. The same slots/prefetch are set on
   every `recreateContext()`.
7. **Micro-batch**: with slots on, `n_ubatch = 1`. The fork `GGML_ABORT`s when
   one layer sees more distinct experts in a micro-batch than the cache holds
   (8 active × N tokens > 32 at N = 5), so prompt prefill decodes one token per
   micro-batch. Decode is one token anyway; only prefill pays.

Slot sizing is `ExpertStreamSpec.plan` (pure, tested): leftover KV after
context and safety, divided by the per-slot cost (40 layers × 1.77 MB).

## Measured on the fork (Linux, not this device)

- 32 slots at 128K q4_0: ~4.0 GiB peak private, 65–78% hit rate (run-dependent).
- Prefetch adds ~2.6 hit points after the dependency fix; cap 4.
- mmap vs mmap-resident at 128K: 2,327 vs 5,430 MiB private (dense = 3,103 MiB);
  decode medians 3.7 vs 5.8 tok/s, spread larger than the difference.
- No cache, one token reads 8 experts × 40 layers ≈ 0.57 GB.

## Gaps (in order of risk)

1. **Metal transport.** The expert cache is a CPU buffer plus a CPU custom op,
   and the `--cpu-moe` override pins expert weights to the CPU. With
   `n_gpu_layers = 999` the graph is split and expert matmuls run on the CPU
   while the rest runs on Metal — lots of per-layer transfers. The fork's Metal
   `llama_moe_cache` design (device banks, copy callback, async reader) is not
   implemented or tested, and `moe_cache_size` is not wired by the app. This is
   the main blocker for usable speed.
2. **No device measurement.** Load, resident set, prefill rate and decode rate
   for Qwen4 on a 12 GB phone are all unknown. Do not quote numbers here.
3. **Prefill at micro-batch 1.** Correct (avoids the abort) but unmeasured; a
   long prompt may take minutes. A larger cache or chunked slot design would be
   needed to restore batched prefill.
4. **Dense weights stay mapped.** `MMAP_RESIDENT` (3.1 GB private) is documented
   but not used: it must be charged against the budget and measured under
   device pressure first.
5. **MTP is not validated** on this architecture; the draft context keeps
   `expert_cache_slots = 0`.
6. **Other MoE architectures** stay at 0 slots until their slice cost is
   measured; they still stream through the mapping.
7. **Shard downloads.** The UI downloads one URL at a time, so a split model
   needs each shard URL entered separately; all three must land in the same
   Models directory. A repo/quant picker is not implemented.

## How to try it on a device

1. Put all shard files from the repo in the same Models directory (the app
   downloads one URL at a time), then select **any** shard; llama.cpp loads the
   set. Missing shards are named in the log.
2. Start conservatively: a small context (32k) and MTP off, then raise the
   context once the first run stays alive. The plan clamps any context the
   budget cannot back.
3. The log should show, in order: `sharded model: 3 shard files`, `model probe:
   … across all shards`, `MoE experts pinned to the CPU`, `expert cache: …
   slots/layer`, `creating context (… ubatch 1 …)`, `context ready`.
4. A load that returns NULL is recoverable (the app reports it); a jetsam is
   not. If the load dies, record the last log lines — they say whether the
   probe, the expert placement or the context failed.

## Rules for changing this

- The cache may only take KV the context did not need; the context never shrinks
  to buy cache.
- Experts must be pinned to the CPU *before* the load when the metadata probe
  says the model exceeds physical RAM; a GPU allocation cannot be undone after
  the post-load check.
- A streamed model is charged 0 to the wired cap only because it is mapped. If
  `MMAP_RESIDENT` is enabled, charge the measured dense bytes (~3.2 GB) first.
- `n_ubatch` must be 1 whenever slots > 0 (`ExpertStreamSpec.microBatch`).
- Add a row to `docs/PERFORMANCE.md` before quoting any device number.
