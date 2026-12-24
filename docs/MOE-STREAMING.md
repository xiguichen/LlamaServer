# MoE expert streaming (Qwen4-35B-A3B)

Status of running a MoE GGUF larger than physical RAM on an iPhone, and the
gaps that remain. Early numbers here come from the fork's `docs/fork/HANDOFF.md`
(2026-12-08, Linux VM); device runs are now recorded in
[`PERFORMANCE.md`](PERFORMANCE.md#qwen4-35b-a3b-streaming-moe-prefill-2026-12-19).

**2026-12-15:** a selected shard 2/3 is resolved to shard 1 before the probe and
load (`GGUFShardSpec.loadPath`), and a NULL load reports llama.cpp's own last
native line instead of "the architecture may be unsupported". Imports are stored
under the header's canonical shard name, and a renamed shard is refused with a
message that names the missing set instead of the loader's "invalid split file
name". Next: CI build + the on-device load in *How to try it*.

**2026-12-16:** the first device run of the device cache ended in a `SIGABRT`
(10:30:25, iPhone18,2 / iPhone OS 27.0.1 (24A446)), not in a wrong token: after a
GPU fault the app's decode-failure recovery called `llama_free`, whose
expert-cache teardown waited on an upload event the reset can never signal and
`GGML_ABORT`ed. The teardown path is fixed in fork release `b13140` (*Gaps* 2).

**2026-12-17:** a second device crash on `b13140` showed the same event wait on
the decode path: `llama_decode` -> `llama_moe_cache::flush_uploads` ->
`moe_cache_reader::upload` -> `take_slot` waited on the Metal upload event of a
staging slot being reused, then `GGML_ABORT`ed (16:37:53, iPhone18,2 / iPhone OS
27.0.1 (24A446), `llama.inference.serial` during streaming). Fixed in fork
release `b13141` (*Gaps* 2); the app now pins `b13142`, which carries both.

**2026-12-19:** large batches (`n_tokens > 32`) bypass the slot maps but still copied
the experts that happened to be in the warm bank, splitting each expert tensor into
scattered single-expert reads and synchronizing the backend for every reused staging
slot. Fork release `b13142` skips those cache copies for large batches, uploads each
contiguous run of used experts as one direct-I/O range, fills the staging ring in waves
with one backend synchronize per wave, and drops the now-unused per-slot Metal events.
Fork release `b13143` (`5c214f421`) fills the ring in half-ring waves so the next wave's
reads overlap the previous wave's uploads, with one backend synchronize per pair of
waves; the app pins `b13143`. **Measured on device** (`llamaserver-fe3a5c1`, 132,144
context, q4_0 KV, full 4,051 MB bank, prefetch on): a 7,567-token prompt went
from 822.87 s (9.20 t/s) on `07735a5`/`b13141` to **59.67 s (126.8 t/s)**, and a
210-token prompt from 69.67 s (3.01 t/s) to **7.54 s (27.9 t/s)**; three-repeat
medians were 45.1 t/s at 210–220 tokens and 127.1 t/s at 7,567–7,992. No GPU
reset occurred. The reader still has no automated test.

**2026-12-20:** importing a model from the phone's own disk no longer duplicates
multi-GB files. App-container files are moved (same-volume rename) into
`Documents/models`; files outside the container are linked in place with a
security-scoped bookmark persisted in `Library/Application Support/ModelReferences/references.json`,
held for the process lifetime and resolved on each launch. Only a renamed
external split shard is copied to get the canonical filename llama.cpp requires.
Deleting a linked model removes the link only. Next: CI build + an on-device
import and relaunch check.

**2026-12-21:** `scripts/bench.py --repeats 2` on `llamaserver-299f1e1`
(batch 1024, raw disk snapshots, 32-slot 2,160 MB bank at 132,214 context
q4_0) measured prefill medians 42.2 t/s at 210–220 tokens, 135.1 at 7.5–8k,
130.4 at 16k, 131.2 at 32k and generation 7.5 / 7.8 / 7.5 / 6.8 t/s. Per
generated token `llama_decode` is 93–95% of the step (113.5–140.0 ms);
`gpu-wait` is 7.7–9.1 ms. A partially completed full-bank run (4,051 MB, same
batch/disk) gave 210 tokens 32.1 t/s / gen 8.12 and 7,567 tokens 120.3 t/s /
gen 9.39 — not a paired A/B. `scripts/bench.py` now parses the `creating
context` line's `, device expert cache N MB` suffix. Table:
`docs/PERFORMANCE.md`.

**2026-12-21 (MTP crash):** enabling MTP on the 35B streamed MoE aborted the
server in `LlamaInference.mirrorPromptChunkIntoDraft` -> `llama_decode` ->
`llm_graph_input_rs::set_input_rep` on the first prompt mirror. The draft
context was created with `n_rs_seq = mtpMaxDraft`, but qwen4exp's MTP context
keeps no recurrent layer: `rs_replay` created `rep_n`/`rep_cols` inputs that
no node consumed, so they were never allocated and the host-buffer assert
fired. Upstream creates the draft context with `n_rs_seq = 0`; the fix sets
that and keeps the ring on the target context only. Next: CI build, device
recheck with MTP on, then the MTP benchmark.

**2026-12-22 (MTP expert caches):** fork `b13146` makes both MoE caches
context-type aware (a default context caches the 40 trunk layers, an MTP
context caches only the nextn layer), and qwen4exp's `graph_mtp` skips the FFN
when a draft prompt-mirror batch has no outputs and crops non-output rows
before the draft decode's FFN/head. The app now plans both caches from one
leftover KV budget in `ExpertStreamSpec.planMTP`: the target verify batch
needs `(mtpMaxDraft + 1) × 8` = 24 group slices — the device bank shares one
pool across the 40 trunk layers, so one planned slot covers it (39 usable
slices after the fork's extra bank slice), while the CPU-slot path is per
layer at ubatch 1 and needs 8 slots; the draft
cache needs at least 8 slots (~16 MB including the fork's extra-slice
overhead, not the 40-layer `qwen4BytesPerSlot`) and is capped at 32 slots with
prefetch off.
The plan is wired into `setupDraftContext` (used by init and
`recreateContext`), with the draft on the same transport as the target (device
bank or CPU slots). The app pins `b13146`. Next: CI build and device
validation — MTP-off output and speed parity, draft logits equivalence after
the graph crop, and MTP-on generation speed with the draft cache.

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
   plus a 256 MB safety margin held back in the plan. The opt-in *Full expert
   bank (MoE, device cache only)* toggle lifts that cap to the model's expert
   count (256) on the device cache path, so the bank spends all leftover KV
   budget instead of stopping at 32 slots (at 262,144 q4_0 with the 8.05 GB
   budget: 50 slots ≈ 3.54 GB, ~8 MiB slack). Off is the default and keeps the
   measured 32-slot cap; the CPU-slot path always keeps it. The context is
   granted first and is never shrunk to buy cache. The same slots/prefetch are
   set on every `recreateContext()`. With MTP on, `ExpertStreamSpec.planMTP`
   sizes both caches from that leftover budget with one 256 MB safety margin:
   the target verify batch needs `(mtpMaxDraft + 1) × 8` = 24 fork group
   slices. The device bank shares one pool across the 40 trunk layers, so one
   planned slot buys ~39 usable slices (one extra bank slice) and covers the
   batch; the CPU-slot path is per layer at ubatch 1 and needs 8 slots per
   layer. Below that target floor the
   target cache is disabled. The draft context gets its own cache for its
   nextn layer(s) — at least 8 slots at ~1.77 MB/slot (~16 MB with the fork's
   extra-slice overhead), capped at 32 with prefetch off. The draft minimum is
   held back before the target's full-bank ceiling, and the draft uses the
   target's transport (device bank or CPU slots). MTP off keeps the original
   single-cache plan unchanged.
7. **Micro-batch**: with slots on, `n_ubatch = 1`. The fork `GGML_ABORT`s when
   one layer sees more distinct experts in a micro-batch than the cache holds
   (8 active × N tokens > 32 at N = 5), so prompt prefill decodes one token per
   micro-batch. Decode is one token anyway; only prefill pays.
8. **Device cache (opt-in)**: *Device expert cache (MoE)* spends the same slot
   budget on `moe_cache_size` instead of CPU slots. The fork's `llama_moe_cache`
   keeps the selected expert slices in a Metal bank, so the expert matmuls stay
   on the GPU; CPU slots are then 0. `n_ubatch` returns to `batchSize` because
   the cache skips a layer whose micro-batch selects more experts than it holds
   instead of aborting, which restores batched prefill. This is the app half of
   the fork's Metal transport. *Expert read-ahead (MoE)* sets
   `moe_cache_prefetch` (cap from the plan's slot count) against the b13137
   xcframework, which carries the param; it is in the engine cache key, so
   flipping it reloads instead of reusing the old context. The fork queues those reads
   without blocking and flushes them before the next layer's plan, so a wrong
   prediction costs a slot, not a stall. The reader's staging ring (32 × 2 MiB
   per device) lives inside the 256 MB safety margin, not in the slot budget.
   Whether the read-ahead helps on a phone is not established: the reader has no
   automated test, and same-day sequential ON/OFF runs on `b13142` showed no
   clear effect (prefill medians 45.1/127.1 t/s ON vs 48.5/136.1 t/s OFF at
   132,144/132,214 context; thermal sequence and the 70-token context mismatch
   confound the comparison). *Full expert bank (MoE)* is part of
   the engine cache key (appended only when on, so the default key still finds
   snapshots saved by earlier builds) and reloads the engine when flipped.

9. **Large prefill batch (opt-in, measured at 132k).** *Large prefill batch (MoE,
   2048, device cache only)* adds a 2,048-token tier to `KVCacheSpec.contextPlan`
   (`[2048, 1024, 512]`) with a **measured** 2,600 MiB target-compute reserve
   (2,400 MiB on the MTP system cap) from the 2026-12-23 `c72045a` log:
   target 2048 = 2,144.85 MTL0 + 211.66 CPU = 2,356.51 MiB at 132,214 ctx
   (batch 1024 = 1,073.69 + 106.78 = 1,180.47 MiB; draft 64 = 94.01 + 8.44 =
   102.45 MiB). The extra compute is taken from the
   leftover bank budget (a static elastic split: the context is still granted
   first and never shrinks to buy cache), and the plan falls back to 1,024/512
   if 2,048 cannot back the desired context. It only applies when the device
   cache is on — with CPU slots `n_ubatch` stays 1. It is in the engine cache
   key (`|largePrefillBatch` only when on, so the default key is unchanged).
   **Measured on device 2026-12-23** (`c72045a`, MTP on, 132,214 ctx q4_0,
   cap 4): 2,048 cuts prefill time ~14–20% (8k 127.6 → 153.0 t/s, 16k 130.1 →
   148.9 t/s) but the extra 1,800 MiB compute reserve shrinks the target bank
   from 2,160 MB (32 slots) to **945 MB** (14 slots), dropping cache hit rate
   from 85–87% to 62% and generation from 9.3 to 7.1–7.9 t/s; net faster only
   for short replies (~<700–1,000 generated tokens). That run used the old
   5,600 MiB compute reserve; the measured `sched_reserve` buffers are only
   2,356.51 + 102.45 MiB, so the tightened reserve keeps **batch 2048 + the
   32-slot bank** (2,160 MB bank, 55 MB draft cache, 608 MB KV slack) with
   MTP on. Measured on `5544e0e` (2026-12-24, 200/8,000 prompts x2): prefill
   **158.4 t/s** at 8k (+26% vs batch 1,024) with generation unchanged at
   **9.7 t/s** and hit rate 85.9%. MTP-off 2,048, 16k/32k prompts and 262,144
   context with 2,048 are still unmeasured. See `docs/PERFORMANCE.md` →
   *Large prefill batch 2048 with the measured reserve*.

Slot sizing is `ExpertStreamSpec.plan` (pure, tested) when MTP is off:
leftover KV after context and safety, divided by the per-slot cost (40 layers ×
1.77 MB); `ExpertStreamSpec.slotCap` gates the opt-in full-bank ceiling to the
device cache path. With MTP on, `ExpertStreamSpec.planMTP` applies the target
verify floor (one planned slot on the shared device bank, or 8 per-layer slots
on the CPU path at ubatch 1) and funds the separate nextn-layer draft cache
(1.77 MB/slot, 8-slot floor, 32-slot cap) from the same leftover budget before
the target's full-bank ceiling.

## Measured on the fork (Linux, not this device)

- 32 slots at 128K q4_0: ~4.0 GiB peak private, 65–78% hit rate (run-dependent).
- Prefetch adds ~2.6 hit points after the dependency fix; cap 4.
- mmap vs mmap-resident at 128K: 2,327 vs 5,430 MiB private (dense = 3,103 MiB);
  decode medians 3.7 vs 5.8 tok/s, spread larger than the difference.
- No cache, one token reads 8 experts × 40 layers ≈ 0.57 GB.

## Gaps (in order of risk)

1. **Metal transport / read-ahead validation.** The app side is wired: *Device
   expert cache (MoE)* sets `moe_cache_size` from the same slot plan, zeroes the
   CPU slots, and restores batched prefill (`n_ubatch = batchSize`). The fork
   builds the next cached layer's router logits, calls `plan_prefetch`, and
   queues the reads without blocking the copy callback (`moe_cache_prefetch`,
   default off; flushed before the next layer's plan); the app sets both params
   from the same plan. It is compile-checked on the CPU backend only: the reader
   has no automated test, and the read-ahead's device benefit is **not
   established** (sequential prefetch ON/OFF runs showed no clear effect; an
   interleaved paired A/B is still needed). Next: a CPU-backend integration test
   of the reader in the fork, then an interleaved device A/B of the toggle with
   prefetch on and off. If the fork lacks the needed fix/param, update the fork
   and publish a new xcframework release before bumping this app
   (`docs/STACK.md`).
   **Read-ahead max is a launch setting (not yet measured).** *Read-ahead max*
   (4/8/16/24 experts per layer, default 4) sets `moe_cache_prefetch`, the
   ceiling of the fork's per-layer adaptive cap (`b13148`): each layer starts
   at 4 and grows by one while its read-ahead precision (EWMA) is ≥60%, or
   shrinks while it is <30%, so the default can only shrink. The log adds
   `read ahead = N, used = U of C (P%)` and `adaptive read-ahead cap: min/mean/max`;
   `LLAMA_MOE_CACHE_PREFETCH_ADAPT=0` restores the fixed cap (no app toggle yet).
   `ExpertStreamSpec.resolvedPrefetchCap` bounds it at half the slices the
   bank can hold (`slots × 40` for the device bank) so read-ahead cannot evict
   the demand set. A non-default cap is in the engine cache key (a reload) but
   not the prompt-snapshot key. MobiInfer measured misses growing ~`rows^0.85`
   and found 8–10 the best budget for their cache; that is their device, not
   ours. Next: an interleaved device A/B of caps 4/8/16/24 with MTP on, with
   `read ahead =` and the hit rate from the `ubatch <= 8` lines recorded in
   `docs/PERFORMANCE.md`.
   Large-batch prompt prefill (`n_tokens > 32`) is handled separately: `b13142`
   skips piecemeal cache-hit copies and streams contiguous expert runs, with one
   backend synchronize per staging wave. Measured on device 2026-12-19: 7,567
   tokens in 59.67 s (126.8 t/s) vs 822.87 s (9.20 t/s) on `b13141`; see
   `docs/PERFORMANCE.md`.
2. **The reader's event waits aborted after a GPU reset — fixed in `b13140` and
   `b13141`.**
   - Teardown (device finding, 2026-12-16 10:30:25, first device run of the
     device cache): `llama_free` -> `~moe_cache_reader` waited on the Metal upload
     event of each busy staging slot; a reset discards the command buffer that
     would signal it, the 60 s wait failed and
     `ggml_metal_device_event_synchronize` `GGML_ABORT`ed (SIGABRT in the app's
     decode-failure recovery). `b13140` makes the teardown wait out a busy stage
     with `ggml_backend_synchronize(backend)`, which returns early in the error
     state instead of aborting, and destroys the cache in `~llama_context` while
     the backends are still alive — `moe_cache` is declared before
     `sched`/`backends`, so member destruction used to free them first.
   - Slot reuse (device finding, 2026-12-17 16:37:53, `b13140` during
     streaming): `llama_decode` -> `sched_copy_experts` ->
     `llama_moe_cache::flush_uploads` -> `moe_cache_reader::upload` ->
     `take_slot` waited on the same event for a staging slot being reused, then
     `GGML_ABORT`ed on the `llama.inference.serial` queue. `b13141` waits on
     `ggml_backend_synchronize(backend)` there too, so `llama_decode` returns
     the decode failure and the app recreates the context instead of aborting.
   `LLAMA_TAG` is pinned to `b13146`, which carries both fixes plus the MoE
   streaming, half-ring upload, and MTP-aware cache/draft graph changes.
   **Still
   unverified on a device:** the slot-reuse fix is built by the fork release; a
   device run that survives a GPU reset with the device cache on is the remaining
   step.
3. **Device measurement is only a start.** The 2026-12-19 `b13142` runs measured
   prefill with the full expert bank on (4,051 MB at 132,144 context q4_0):
   7,567 prompt tokens in 59.67 s (126.8 t/s; median 127.1 t/s over three
   prompts of 7,567–7,992) and 210 tokens in 7.54 s (27.9 t/s; median 45.1 t/s
   over 210–220), see `docs/PERFORMANCE.md`. A same-build full-bank-OFF run
   (2,160 MB, 132,214 context) gave prefill medians 46.1 t/s at 210–220 and
   137.7 t/s at 7,567–7,992 — prefill is unchanged by the bank, as expected
   since large batches bypass it. Prefetch OFF (4,051 MB bank, 132,214 context)
   gave 48.5 and 136.1 t/s; the ON/OFF comparison is sequential, so a clean
   interleaved prefetch pair remains open. Contexts up to 32k at the 32-slot
   cap were measured 2026-12-21 (see the dated note above); still unmeasured:
   resident set, and a paired bank-ON/OFF generation A/B at 16k+.
4. **Prefill at micro-batch 1** on the CPU-slot path. The device cache path
   avoids it; on the CPU path a long prompt may still take minutes. Device logs
   (2026-12-18, build `c57f70b`, device expert cache on) show ~100–114 t/s on
   cold prompt tokens, so a ~65k-token OpenCode prompt takes roughly 10 minutes
   before the first token. That is prefill time, not a stuck request (SSE
   keep-alives continue). The persisted prompt snapshot and mid-prefill
   checkpoints (`docs/ENGINE.md`) make a same-config reload or an interrupted
   prefill resume from its saved prefix; they do not make an uncached cold
   prefill faster. Next: device-verify a cancelled/restarted long prefill
   restores its checkpoint on the first request, and measure checkpoint
   save/disk cost at 16k–64k tokens.
5. **Dense weights stay mapped.** `MMAP_RESIDENT` (3.1 GB private) is documented
   but not used: it must be charged against the budget and measured under
   device pressure first.
6. **MTP is wired but not validated** on this architecture. The 2026-12-22
   changes size and pass a separate draft cache (≥8 slots, one nextn layer,
   prefetch off) and apply the target verify floor (24 fork group slices: one
   planned slot on the shared device bank, 8 per-layer slots on the CPU path);
   fork `b13146` adds the context-type layer filter and the draft graph
   skip/crop. The 2026-12-21 `n_rs_seq` crash fix, the new draft cache, and
   MTP-off parity are awaiting device validation, then the MTP benchmark.
7. **Other MoE architectures** stay at 0 slots until their slice cost is
   measured; they still stream through the mapping.
8. **Shard downloads.** One shard URL now pulls the whole set and skips
   shards already in `Models/` (`ShardDownloadSpec`), so Qwen4 needs one paste,
   not three. An interrupted set resumes by entering the URL again; iOS
   terminating the app mid-set does not continue the remaining shards by itself.
   A repo/quant picker is still not implemented.

## Ideas checked against MobiInfer-Android (2026-12-23)

MobiInfer v0.5.9 (NPU, ~9 GiB of experts resident, a trained drafter) reports
64.9 tok/s; at low memory it reports 8–13 tok/s, close to our ~9. Of the seven
ideas taken from it, three were implemented in the app and four were already
covered or are not worth it yet:

| Idea | Status | Evidence |
|---|---|---|
| Adaptive MTP draft depth | App: `MtpDepthController` (`docs/ENGINE.md` → *Depth*) | Not measured on device |
| Read-ahead cap A/B | App: *Read-ahead max* setting (Gaps #1); fork `b13148` measures precision and adapts the cap per layer below it | Not measured on device |
| Memory-pressure margin | App: level-tagged `MEMORY PRESSURE` log; margin is the existing 256 MB `safetyBytes` (`docs/MEMORY.md`) | Not yet seen on device |
| Speculation-window expert reuse | Already in the fork | `moe_cache_lru::plan()` unions the experts of every ubatch token (the MTP verify batch) before choosing victims, and `stage_fills` merges consecutive expert/slot runs into one read |
| Layer-wise mixed precision | Already in the model | UD-IQ2_XS is Unsloth's dynamic per-layer quant: the load log reports `file size 22.78 GiB (3.47 BPW)` against 2.31 nominal |
| Global hot-expert residency | Already in the fork | The cache is ClassLRU with CRF frequency classes (128-token half-life; victim score age/2^class), so frequently routed experts survive across layers and tokens; a static pin would duplicate this with less adaptivity |
| Contiguous flash layout | Tooling only | Each miss reads 3 tensors of ~0.32 MiB (~0.97 MiB); a fused per-expert layout would make it one read of the same bytes. Turn on *Record MoE routing trace* (off by default, needs the device expert cache): each context writes `Documents/moe-traces/moe-trace-<UTC session>-<NNNN>.mct` (Files app/Finder). Replay with the fork's `scripts/moe-cache-layout.py --cache-mib <bank MiB> <traces>`. A synthetic Qwen-shaped trace gives 1.00 experts per merged run, so fused saves 2/3 of reads; whether that saves time depends on device flash IOPS at 340 KiB vs 1 MiB, also unmeasured. Repack + loader only after both numbers justify a 22 GB repack |

## How to try it on a device

1. Put all shard files from the repo in the same Models directory (one shard URL
   downloads the whole set, or import them in place from Files), then select the model.
   The library lists each shard separately; selecting shard 2/3 is resolved to
   shard 1 before the probe and load, because `llama_model_load_from_file`
   rejects any other shard (`illegal split file idx ... model must be loaded
   with the first split`) and finds the rest from the first one's name. Missing
   shards are named in the log.
   **One shard is not a model:** shard 1 of Qwen4-35B-A3B is 10.9 MB of metadata
   and holds no weights (shards 2–3 are 28.0 GB and 4.9 GB). Importing it alone
   and renaming it (`Qwen4-35b-a3b.gguf`) used to fail with llama.cpp's `invalid
   split file name`; the app now reads `split.count` from the header and says
   that the other shards are missing. Imports are also stored under the canonical
   `<name>-0000N-of-0000M.gguf` from `split.no`, so three files that arrived with
   the same or deduped names still pair up. App-local files are renamed in place;
   external files keep their original location via a security-scoped bookmark,
   while only a renamed external shard is copied to obtain the canonical name.
   That scan covers any shard count and
   any repo: unsloth's per-quant folders split into 2 files, and their headers
   carry a full ~11 MB tokenizer block before the `split.*` keys.
2. Start conservatively: a small context (32k) and MTP off, then raise the
   context once the first run stays alive. The plan clamps any context the
   budget cannot back. Leave *Long context (YaRN)* off for Qwen4: it is native
   1M (`qwen4exp.context_length = 1,048,576`), so 262,144 needs no scaling and
   YaRN ×4 lowered coding quality in external Qwen4 tests (`docs/MEMORY.md`).
3. For the Metal path, enable *Device expert cache (MoE)* before starting. The
   log should then show `expert cache: device … MB in a Metal bank), prefetch
   …` and `creating context (… device expert cache …)`, and **not** `expert
   slots`. With MTP on, the expert cache line also logs `draft N slots/nextn
   layer (~M MB)` and the creating-context line the draft cache suffix. Leave
   it off to compare against the CPU-slot path. *Full expert
   bank (MoE, device cache only)* lifts the 32-slot cap on that bank to spend
   all leftover KV budget (log shows the larger device MB); leave it off for
   the measured 32-slot baseline. *Expert read-ahead
   (MoE)* is the A/B: run the same prompt with it on and off at the same
   context — the fork logs its cache stats (hit rate, `read ahead = N`) about
   every 100 decode tokens and again at unload. *Large prefill batch* is the
   2,048-token prefill A/B (device cache on); with the measured reserve the log
   shows `batch 2048` and the same 32-slot device bank as batch 1024.
4. The log should show, in order: `sharded model: 3 shard files`, `model probe:
   … across all shards`, `MoE experts pinned to the CPU`, the expert cache line,
   `creating context (… ubatch … …)`, `context ready`.
5. A load that returns NULL is recoverable (the app reports it); a jetsam is
   not. The error now carries llama.cpp's last native line for that load (for
   example `illegal split file idx ...`), and every native line is written at
   error level, so the reported reason is the loader's, not a guess. If the
   load dies, record the last log lines — they say whether the probe, the
   expert placement or the context failed.

## Rules for changing this

- The cache may only take KV the context did not need; the context never shrinks
  to buy cache.
- Experts must be pinned to the CPU *before* the load when the metadata probe
  says the model exceeds physical RAM; a GPU allocation cannot be undone after
  the post-load check.
- A streamed model is charged 0 to the wired cap only because it is mapped. If
  `MMAP_RESIDENT` is enabled, charge the measured dense bytes (~3.2 GB) first.
- `n_ubatch` must be 1 whenever CPU slots > 0 (`ExpertStreamSpec.microBatch`).
  A device cache (`moe_cache_size`) keeps the batch: it skips a wide layer
  instead of aborting.
- **A split model starts at its first shard.** `GGUFShardSpec.loadPath`
  resolves a selection of shard 2/3 to shard 1 before the probe and the load:
  `llama_model_load_from_file` rejects every other index and then discovers the
  rest from the first shard's name. It resolves even when shard 1 is missing, so
  the loader names the file to fetch instead of failing on the split index.
- **A split file's name is part of the wire format.** llama.cpp derives the
  sibling shard names from the selected file's name, so a renamed shard cannot
  load and the loader's error (`invalid split file name`) hides which shards are
  missing. `ModelStore.importModel` moves app-local files and links external
  files in place under `<base>-0000N-of-0000M.gguf` from the header's `split.no`
  (only a renamed external shard is copied to obtain that canonical name), and
  `GGUFShardSpec.splitLoadReason` refuses a renamed shard before the load with
  the count read from `split.count` (`GGUFHeader`). External links are held via
  security-scoped bookmarks in `Application Support/ModelReferences`.
- The CPU slot cache and the device cache never run at once: the device cache
  uses the slot budget and the CPU slots stay 0.
- **The MTP draft cache is a separate group**, sized for the nextn layer(s)
  (~1.77 MB/slot on qwen4exp, at least 8 slots, prefetch off), never charged the
  40-layer slot cost. The target verify batch needs 24 fork group slices when
  MTP is on: one planned slot on the shared device bank, or 8 per-layer slots
  on the CPU path at ubatch 1.
- **A device-cache context must be freed, and its reader waited out on the
  backend.** `b13141` does both: teardown and slot reuse (`take_slot`)
  synchronize the backend (early return in the error state), and
  `~llama_context` drops the cache before its backends. `b13140` fixed only
  teardown; reusing a staging slot during decode still aborted after a GPU
  reset. `b13142` also streams large-batch expert runs in waves with one
  synchronize per wave, and `b13143` overlaps the reads of one half-ring wave
  with the previous wave's uploads. Do not lower `LLAMA_TAG` below `b13143`
  (the MTP MoE cache path needs `b13146`).
- Add a row to `docs/PERFORMANCE.md` before quoting any device number.
