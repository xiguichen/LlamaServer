# Engine internals (`LlamaInference.swift`)

Read this when touching model loading, MTP speculative decoding, sampling, the
generation loop, or context lifecycle. Loaded on demand — do not repeat this
detail in `AGENTS.md`.

## Context lifecycle

- **Recreate every 10 generations** (`contextRecreateThreshold`) to flush Metal
  GPU/allocator state that can cause hangs.
- The recreate runs **off the response path** (`RecreateTracker`, called after
  the finish chunk in streaming), and the prefix-reuse snapshot survives it
  (`ReuseSurvival`). Before freeing a dense model's context, `recreateContext()`
  serializes its live KV state to the same on-disk blob the hybrid path uses,
  then clears `cachedTokenIds`; the next turn restores from disk instead of
  re-decoding the whole prompt. Hybrid snapshots are written on a recreate turn
  or when the live cache was not reusable (see below).
  A recreate triggered by a mid-generation decode failure skips this capture:
  `cachedTokenIds` is only updated after a successful generation, so the live
  KV would no longer match it.
- `recreateContext()` frees the old context **before** creating the new one and
  sets `contextValid = false` immediately after the free, so a subsequent
  failure cannot use the dangling pointer.
- Prefix reuse: dense caches trim with `seq_rm`. Hybrid/SSM caches have
  `can_shift = false`, so `llama_memory_seq_rm` can never drop a suffix; instead
  `generate` restores the previous prompt's serialized sequence state
  (`restorePromptSnapshot` → `llama_state_seq_load_file`, saved by
  `savePromptSnapshot` → `llama_state_seq_save_file`) and decodes only the
  suffix. This is real reuse:
  `KV snapshot restored (48337 tokens, prompt 48450); decoding 113 new`.
- Automatic snapshots live under Application Support (`PromptSnapshots/`),
  keyed by `EngineConfigSpec.promptSnapshotKey` (model file name + settings,
  not the sandbox-absolute path, which can change when iOS moves the app
  container) through the deterministic FNV-1a identifier in
  `PromptSnapshotSpec`. A metadata sidecar stores the exact token IDs, blob file
  name, and blob size; blob names are versioned and metadata is written
  atomically, so a crash mid-save never pairs old tokens with a new blob.
  `LlamaInference` loads one legacy absolute-path-keyed snapshot once for
  migration after an upgrade, then rewrites it under the stable key on the next
  save. In disk mode it loads the metadata at init: a same-config reload (app
  restart, or a context-invalid rebuild) restores the previous prefix instead
  of cold-prefilling it again. A model/settings change keys a different file
  (and `ServerViewModel` passes `preservePromptSnapshot: false` to `unload`),
  deleting incompatible automatic snapshots; saving prunes stale artifacts
  scoped by identifier. Across app restarts, `ServerLaunchState` restores the
  model/settings and `useInMemorySnapshot` only from the last explicit **Save
  State** tap (and auto-starts if saved while running), keeping the snapshot
  key matched to the persisted state.
- Automatic storage is selected by the UI **Keep automatic snapshots in
  memory** toggle (`useInMemorySnapshot`, persisted with Save State). Disk
  (default) writes versioned blobs via `llama_state_seq_save_file`; memory
  keeps the raw `llama_state_seq_get_data` payload in RAM and restores it with
  `llama_state_seq_set_data`, avoiding per-turn/checkpoint disk I/O. Memory
  mode skips loading persisted automatic snapshots at init and reserves
  `KVCacheSpec.inMemorySnapshotBytesPerToken` (the target KV per token plus
  ~25% conservative headroom) in `contextPlan`, so the KV context never plans
  against bytes the snapshot also needs. Toggling the mode changes the engine
  cache key and reloads the engine, but preserves existing disk snapshots so
  toggling back to disk can restore them; memory snapshots do not survive a
  relaunch. Session anchors are separate and always disk-backed (below), so
  the headroom is a safety margin rather than a second in-RAM anchor copy.
- Manual **Save State** snapshots are always disk-backed under
  `EngineConfigSpec.manualSnapshotKey` (`<promptSnapshotKey>|manual`) and are
  never loaded at engine init. After a relaunch the user must tap **Load Saved
  Snapshot**, which restores that blob into the active context
  (`loadManualSnapshot()`). Automatic, session-anchor, and manual snapshots
  share the directory, but cleanup is scoped by `PromptSnapshotSpec.identifier`
  so one cache key cannot delete another's artifacts.
- **Session prefix anchors** (pi/opencode): a request is recognized as a first
  message when its original messages start with contiguous `system` turns and
  contain no `assistant`/`tool` turn (`PromptSessionSpec.isFirstRequest`); bare
  completions or continuations are not first requests. The leading system
  messages — including the tool schema block injected by `ToolPrompt.inject`
  and any skills text — are rendered with `addGenerationPrompt: false` and
  tokenized into the exact leading token prefix. The anchor is named by the
  SHA-256 of the first `PromptSessionSpec.anchorHeadTokenCount` (1,024) tokens
  (`anchorHeadSHA`), not the whole prefix: a client can change trailing system
  text between sessions (pi's MCP `connecting` note is the measured case)
  without losing the anchor. Before restore, the saved token array must still
  be an exact prefix of the request (`anchorIsCompatible`); the head SHA only
  narrows the lookup, so a collision cannot apply a wrong state.
  The saved boundary is `anchorSaveLength` — the system prefix minus up to
  `anchorTailTokenCount` (256) trailing tokens, keeping at least half of a
  short prefix. A small tail change therefore cannot make the saved state
  longer than the new prompt, which a hybrid cache cannot trim.
  The first request (and any later request whose compatible anchor is missing)
  saves a snapshot at that boundary during prefill
  (`saveAnchorSnapshot`); later requests look it up
  (`prepareAnchorSnapshot`) and restore it when the live cache cannot satisfy
  the prompt, falling back to the automatic snapshot or a full decode. A
  compatible but longer stored anchor is kept (dense caches can trim it) and
  is not overwritten by a shorter request.
  Session anchors are **always disk-backed**, independent of the
  `useInMemorySnapshot` toggle: they are written at most once per new session,
  not per turn, and surviving a relaunch is their purpose. The toggle still
  controls the high-frequency automatic per-turn/checkpoint snapshots.
  Device evidence 2026-12-20 (`llamaserver-08947ae`): two pi sessions differed
  only by 19 tokens in the `codemode` MCP connection note (7,213 → 7,194
  prefix tokens); the whole-prefix SHA missed. The 6,957-token tail-trimmed
  anchor is a valid prefix of the second session; device verification on the
  new build is pending. Logs: `KV session anchor hit/miss`,
  `first request session prefix detected`, and the saved token count at INFO.
- **TODO (deferred): `/compact`.** Handle `/compact` specially when it is
  implemented: it is a mid-conversation prefix replacement, not a new
  pi/opencode first request, and must not overwrite or be misclassified as a
  session anchor. No `/compact` handling exists yet.
- Dense caches persist their live prefix too: besides the capture before
  `recreateContext()`, `persistPromptSnapshotIfNeeded()` runs through the same
  serial inference queue on backgrounding, server stop, and a same-config
  `unload(preservePromptSnapshot: true)` in disk mode (a terminal unload in
  memory mode skips the lost RAM copy). On the fresh context it restores the
  blob and trims it to
  the shared token prefix with `seq_rm`
  (`ReuseSurvival.denseSnapshotRestorablePrefix`), leaving one prompt token to
  decode for fresh logits. On a hybrid/recurrent cache the restore remains
  whole-state-only, so a snapshot that is longer than the new prompt (or whose
  prefix changed) cannot be used and is rejected with an INFO line.
- Long hybrid/recurrent prefills checkpoint the stable prefix every 16,384
  decoded tokens, on pause, and on cancellation (`PromptSnapshotSpec.
  checkpointDue` + `savePrefillCheckpoint`), always before the primer boundary.
  A Stop or background termination during a multi-minute cold prefill therefore
  leaves a restorable prefix for the next same-config request. The checkpoint
  is a state serialization only; decoded tokens, cache contents, and results
  are unchanged. Its device write cost is not measured yet.
- The snapshot is not free (size and per-turn write cost are measured in
  `docs/PERFORMANCE.md`). It is taken at the *stable* prefix, before generation,
  so the next turn re-decodes the previous turn's generation.
- The boundary never covers the whole prompt
  (`PromptBoundary.snapshotBoundary` holds the last token back): the next turn
  replaces the trailing primer token, and a completions append can re-merge the
  final BPE token, so a whole-prompt blob always mismatches at its last token and
  is thrown away for a full re-prefill (measured 65 s / 15.6k tokens). The token
  held back is decoded immediately after the save. Verified on device
  2026-11-15 (build `llamaserver-28222b3`): 14,184-token prompt repeated costs
  0.21 s instead of a full 62.78 s decode — see `docs/PERFORMANCE.md`.
- The write is skipped when the live cache already held the whole prompt prefix
  and no recreate is due (`ReuseSurvival.hybridSnapshotSaveNeeded`). It is
  refreshed on a recreate turn and whenever the live cache could not be reused
  (a transformed replay, a cleared cache, or a cold start), so the fallback stays
  current for the clients that need it.
- A snapshot miss is logged at INFO (`KV snapshot unusable — prompt prefix
  changed at token X (snapshot Y, prompt Z); full decode`) so an unexpected cold
  re-prefill is visible without debug logging (`ReuseSurvival.
  snapshotMissDescription`). Device 2026-12-18 (`c57f70b`, #54→#55): a pi
  session reload added a `<skills>` section to the system prompt, changing the
  prefix before the conversation; the whole-state hybrid blob cannot trim to a
  partial prefix, so #55 decoded all 43,317 tokens cold (prefill 418.22 s,
  103.57 t/s, `0 reused`) and #56 reused normally afterwards. No server-side
  reuse is possible when the client rewrites the prompt prefix; the engine-side
  interrupt checkpoint/snapshot handling is not at fault.
- The MTP path **publishes its resident target prefix** after a normal
  generation (`MtpKVPlan` + the live sequence-bounds guard), so the next turn
  reuses the live KV instead of restoring the snapshot. For a hybrid model with
  full attention (`n_swa == 0`) the guard checks only the end bound: the hybrid
  `seq_pos_min` is the recurrent tail, not an evicted attention front. The
  snapshot remains the fallback: clients that replay transformed assistant text
  (reasoning stripped, tool envelopes re-rendered) may not match the raw
  generated tokens, and any abnormal exit or guard mismatch clears both caches
  as before. Invariant, trim rule, draft-context consequences, and the required
  paired A/B are in [`docs/MTP-KV-REUSE.md`](MTP-KV-REUSE.md).

## App lifecycle pause

- `ServerViewModel` observes `willResignActive`/`didEnterBackground` and
  `didBecomeActive`, and calls `LlamaInference.setPaused(_:)` on the resident
  engine (plus the initial/current state when an engine is created). Multiple
  notifications for one transition are idempotent.
- The pause gate is an `NSCondition` separate from the serial inference queue,
  so it can be set while a decode is in flight. It is checked between prompt
  chunks, plain generation steps, and MTP rounds. A single `llama_decode` cannot
  be interrupted, so pause begins at the next chunk/step boundary (up to one
  1024-token prefill chunk on the streamed MoE). Results are unchanged: waiting
  touches no cache or sampling state.
- Before blocking, `synchronizeGPUContexts()` waits out the target and draft
  GPU work so no Metal command buffer is left in flight in the background.
- `requestCancellation()` broadcasts the same condition: a Stop while paused
  wakes the prefill (throws `.cancelled`) or generation (`finish=stopped`)
  immediately instead of waiting for foreground.

## MTP (Multi-Token Prediction)

### Output slots

`n_outputs_max` is resolved by `MtpSpec.resolveOutputSlots`: the larger of the
model's GGUF-derived head count (`nextn_predict_layers`, or fallback
`n_predict_layers`, `+1` for the main head, fallback 3 when absent, overridable
by an explicit count) and the verify batch `maxDraft + 1`.

- **Never sample from more slots than the model supports** — it `ggml_abort`s in
  `llama_sampler_sample`. The runtime guard `llama_get_logits_ith(ctx, i) != nil`
  prevents this (the plain path probes via `MtpProbe`).
- **A non-negative index is a BATCH token index, not an output slot**: a row with
  `logits = 0` returns NULL and `llama_sampler_sample` aborts. Read the draft
  context's logits with index `-1` (last output row), never a batch index whose
  row has no logits.
- The target's unmasked nextn hidden states are indexed by token offset within
  the last `llama_decode` batch, so after the prompt the last token's `h` is row
  `lastChunkCount − 1`.

### Depth

`mtpMaxDraft = 2` (hard-coded, no UI toggle; raised from 1 on 2026-10-19) is the
**ceiling**. The round machinery is depth-N capable (chained drafts, N-row
verify, draft seed rows). A deeper chain adds a chained draft decode and another
verify row, so its marginal gain fades as context grows. The measured
depth-1/depth-2 comparison is in `docs/PERFORMANCE.md` — do not restate the
numbers here.

**Adaptive depth (2026-12-23).** Each round's depth in `1...mtpMaxDraft` comes
from `MtpDepthController` (pure, `MtpDepthControllerTests`). It keeps an EWMA
of the round wall time per depth and of each draft position's conditional
acceptance, and picks the depth maximising `E[tokens | k] / T(k)` with
`E[tokens | k] = 1 + Σ_{i<k} Π_{j≤i} p_j`. Each depth gets 3 warmup rounds,
the other depth is explored once every 16 rounds, and a switch needs a 3% lead.
The controller lives on the `LlamaInference` instance, so its estimates carry
across requests. It is lossless, because only the number of drafted tokens
changes. On the streamed MoE a wider verify batch reads more experts from flash
(MobiInfer-Android PR #146 measured misses growing ~`rows^0.85`), so the best
depth depends on context and content. A depth-1 round skips the chained draft
decode and is the same path the gate's chain cut already used.
`MTP depth:` logs the per-depth rounds, wall, expected t/s, acceptance and the
current pick after each generation. **Unmeasured on device:** next, an MTP run
via `scripts/bench.py` compared against Run E in `PERFORMANCE.md`.

The MTP path also pays a prefill cost: it mirrors each prompt chunk into the
draft context (`mirrorPromptChunkIntoDraft`).

### One round

1. Draft up to the round's depth (`MtpDepthController.choose()`, at most
   `mtpMaxDraft`) tokens with the `draft` context
   (`LLAMA_CONTEXT_TYPE_MTP`). The draft token is a greedy `MtpSpec.argmax`
   (vDSP) over `llama_get_logits_ith(dft, -1)`.
2. The confidence gate (`MtpSpec.draftConfidence >= MtpSpec.pMin`) is **off**:
   `pMin` is 0.0 (`MtpSpec.gateEnabled` false), so a computed draft is always
   verified.
3. The target verifies `[idLast] + drafts` in one batch. **Every emitted token is
   sampled from the target**, so a bad draft costs a round but never corrupts
   output.
4. Verify rows are sampled lazily: sampling stops at the first real that misses
   its draft or is eog, because later rows are never emitted.
5. `MtpSpeculator.decide` is the pure acceptance rule (`accepted`, `emitCount`,
   `rollbackPos`, `carryHFromRow = emitCount − 1`).
6. On a full accept the draft context has a one-position gap (the last accepted
   token was never drafted into it). `MtpSpeculator.draftSeedIndices` lists the
   missing rows; they are decoded as **leading seed rows of the next round's
   draft decode** (one weight pass), not as a separate catch-up decode. Partial
   accepts stay contiguous after the two-context `seq_rm` rollback.
7. `llama_sampler_sample` accepts the token it returns, so the driver never calls
   `llama_sampler_accept` itself.

### Target KV after a generation

The speculative loop used to wipe the target and draft caches at the end of
every MTP generation, so the next turn could only recover a prefix from the
snapshot. It now reconstructs what is resident and keeps the target when the
bookkeeping agrees with the live sequence:

- A normal verify round leaves `nextPos + actualEmitted` rows resident. The last
  emitted token is a prediction, not a decoded row, so it is excluded; a
  fallback round that stops on eog keeps the decoded `idLast` row
  (`MtpKVPlan.committedResident` / `fallbackStopResident`).
- A stop string, token limit, or client cancel trims both contexts to
  `nextPos + actualEmitted` even when `rollbackPos` is nil, because
  `rollbackPos` only drops whole unaccepted rows. When the emit loop stopped
  early, only that trim runs: the smaller trim subsumes `rollbackPos`, and the
  recurrent rollback is single-use, so a second `seq_rm` in the same round
  would fail and leave rejected rows resident.
- Before publishing, `MtpKVPlan.boundsMatch` requires
  `seq_pos_max + 1 == resident`, and `seq_pos_min == 0` unless the model is a
  full-attention hybrid (`n_swa == 0`). For that model the hybrid
  `seq_pos_min` is the maximum of the attention and recurrent minima, and the
  recurrent component reports its tail, so `posMin > 0` is normal. With full
  attention the attention rows from 0 cannot be evicted within the context, so
  the end bound is the meaningful check. A sampler error is never publishable
  (the decision was not committed). Any failure falls back to
  `llama_memory_clear(mem, false)` and `cachedTokenIds = []`.
- The draft is cleared only when the target is cleared (shared-memory case);
  with its own memory it is retained and trimmed at the next prompt start.

### The draft context must see the prompt

llama.cpp drops `ctx_other` for non-Gemma4 archs, so the draft has its own
memory. `mirrorPromptChunkIntoDraft` decodes every target prompt chunk into it
(row `k` = token `x_k` with target `h_{k−1}`, logits off), like upstream
draft-mtp `process()`. It is skipped when the draft shares the target's memory
(`is_mem_shared`).

- The draft KV is kept across generations and trimmed to the target's reused
  prefix when `draftResidentTokens` (which includes the generated rows target-KV
  preservation keeps) shows it holds the same tokens; otherwise it starts empty.
  Publishing those ids is gated on a gap-free sequence: a failed draft decode or
  rollback is not visible in `seq_pos_min`/`seq_pos_max`, so a private flag
  disqualifies it.
- A failed mirror leaves the draft **empty**, never with a position gap, because
  a gap makes every later draft decode fail.
- The draft context is built with a much smaller `n_batch`/`n_ubatch`
  (`draftBatchSize`, 64) than the target. Its compute workspace is dominated by
  the attention mask over `n_ctx` and scales with `n_ubatch`, not with the
  one-layer MTP weights, so mirroring a target-sized 512/1024-token chunk in one
  decode reserves a target-sized buffer. `MtpSpec.mirrorChunks` splits the
  chunk; draft generation itself decodes only `mtpMaxDraft` rows. Measured at
  262,144 (q4_0, build `2b6dd82`): the draft still reserved 1,079.56 MiB MTL0 +
  33.52 MiB CPU at batch 64, down from 1,304.46 + 256.78 MiB at batch 512. The
  cap buys ≈448 MiB but ≈1.1 GiB of fixed MTP-graph workspace remains, which
  is why `KVCacheSpec.contextPlan` reserves the draft compute for MTP.
- `n_rs_seq` belongs on the **target** context only. Upstream creates the
  draft context with `n_rs_seq = 0` (`common/speculative.cpp`,
  `common_fit_apply`), and qwen4exp's MTP context filters out every recurrent
  layer. Setting it on the draft turns on `rs_replay`, so `build_rs_inp`
  creates `rep_n`/`rep_cols` inputs that no layer consumes; the MTP graph only
  expands `s_copy` for allocation, so on the first prompt mirror
  `set_input_rep` asserts `ggml_backend_buffer_is_host` on an unallocated
  (null-buffer) input (`SIGABRT`). That was the 2026-12-21 MTP crash; the
  draft now uses `n_rs_seq = 0` while the target keeps `mtpMaxDraft`.
- **Draft expert cache.** On a streamed qwen4exp model, `ExpertStreamSpec.planMTP`
  sizes the target and draft MoE caches together from leftover KV with one
  safety margin: the target verify batch `[idLast] + drafts` (3 rows × 8
  experts) needs 24 fork group slices. The device bank shares one pool across
  the 40 trunk layers, so one planned slot (~39 usable slices after the fork's
  extra bank slice) covers it; the CPU-slot
  path is per layer at ubatch 1 and needs 8 slots per layer. The draft
  context's one nextn layer needs its own group (at least 8 slots, ~1.77
  MB/slot, 32-slot cap, prefetch off) or every draft step reads its experts
  from the mapping. The draft minimum is held back before the target's
  full-bank ceiling, and `setupDraftContext` passes it on the target's
  transport (device bank or CPU slots); `recreateContext()` reuses the stored
  values. Fork `b13146` makes both caches context-type aware (only nextn layers
  on an MTP context) and has `graph_mtp` skip FFN for prompt-mirror rows
  (`n_outputs == 0`) and crop non-output seed rows before the draft decode FFN,
  so 8 draft slots suffice for the one output row. MTP off keeps the original
  `ExpertStreamSpec.plan` policy unchanged.
- **Hidden-state row width is `n_embd_out`, not `n_embd`** (2026-12-23, build
  `7619c36`). The target's nextn buffer and the draft batch's embd rows are
  `llama_model_n_embd_out` floats wide (fork `llama_batch_compat::init` strides
  MTP state rows by `n_embd_state = n_embd_out` for `LLAMA_CONTEXT_TYPE_MTP`).
  `nEmbd` now comes from `llama_model_n_embd_out`, which is correct for any
  hyper-connection model. **It did not fix the crash**: on this model the log
  shows `n_embd_out 2048`, equal to the `n_embd 2048` logged before, so the
  change is a no-op here. The 2026-12-23 `SIGBUS` (`vector::insert` in
  `llama_batch_compat::init` from `mirrorPromptChunkIntoDraft` at a 16k prompt,
  `LlamaServer-2026-12-23-131918.ips`) happened on a 262,144 context with a
  1,958 MB bank and 26 MB kv slack; the same sweep at 132,214 context never
  crashed. Cause is **unknown**: an identical-config re-run on `7619c36`
  completed all four cases (`PERFORMANCE.md`, run E), so the crash is either
  fixed by something in that build or intermittent; watch for a recurrence.

### Timings and the stats line

Metal decode is async and the first logits read waits for it, so the round calls
`llama_synchronize` on the draft right after `decodeDraft` and on the target
right after `decodeVerify` (free — the read would wait anyway):

- `draft` / `verify` = CPU enqueue only
- `draft-gpu` / `verify-gpu` = the GPU waits
- `sample` = CPU sampling only
- `host` = the rest of the wall clock

The `MTP stats:` line reports `accepted`/`depth` (avg accepted drafts per round)
plus per-phase ms per round (`MtpPhaseStats`):
`draft + verify + sample (N rounds); draft-gpu + verify-gpu + emit + host = wall`.
**Keep the part before `;` unchanged** (log parsers match it); new fields go
after it. Logs from before this split bill both GPU waits to `sample`.

The plain path logs
`plain stats: emitted=N; gpu-wait + sample + host = wall (N steps); decode + emit + other`
(`PlainStepStats`), syncing the previous decode at the top of each step.
`host` stays `wall − gpu-wait − sample`; the suffix splits it into the
`llama_decode` call time (`decode`), `consumeToken`/stream emit (`emit`), and
the remaining loop overhead (`other`), so the prefix before `;` stays
parser-compatible.

## Generation loop

### Gen clock

`generate` calls `llama_synchronize` on the target (and on the draft when the
prompt was mirrored) right before `prefillEnd`, and the gen clock
(`firstTokenTime`) starts there for **both** paths. Do not move it back into a
path: the prompt's GPU tail would then land in plain `gen` but not MTP `gen`, and
the MTP/plain ratio stops being comparable.

The `generated N tokens` line prints seconds and t/s with 2 decimals, and its
`prefill` segment comes from `PrefillStats.segment` — the rate is over the
**decoded** tokens (`X of Y, Z reused`), never the full prompt length. Before
2026-10-18 it divided the full prompt by the delta decode time and printed rates
like `33116.58t/s` after cache reuse; re-derive such numbers by hand.

### Greedy fast path

When the chain is pure greedy (`MtpSpec.isPureGreedy`: temperature <= 0 and no
penalty sampler; the chain and the check share one `MtpSpec.hasPenalties`
result), `sampleTarget` takes `MtpSpec.argmax` over `llama_get_logits_ith`
instead of `llama_sampler_sample`. That gives the same token (first max on a tie;
greedy `accept` is a no-op) and applies to the plain step and the MTP
first/fallback/verify rows.

On the greedy path only, a NULL logits row yields -1 (`sampler_error`) instead of
a sample; the sampler path keeps llama.cpp's behaviour. Any stateful sampler
stage (penalties) keeps the sampler path.

### Token limit

The plain loop breaks **before** decoding the token that reaches the limit
(nobody reads its logits), so `decodedGenerated` lags by that token and
`cachedTokenIds` excludes it — the same rule as a stop-string break.

### KV clearing

Use `llama_memory_clear(mem, false)` everywhere. `true` also memsets the buffers
(~39 ms per call for a 2 GiB q8_0 KV on device) and buys nothing: cleared KV
cells are masked and fresh recurrent cells are zeroed in-graph (`rs_z`), so stale
bytes are never read. Decode-failure recovery recreates the context and does not
rely on a clear. The one intentional exception is the MTP preservation path
above: a normal generation keeps the live target KV instead of clearing it.

## Failure recovery

### Decode failure (automatic)

A `llama_decode` failure (`ret = -3`) comes from the GPU discarding our Metal
command buffers (`kIOGPUCommandBufferCallbackErrorInnocentVictim` — a GPU reset
caused outside this process; llama.cpp then says "recreate the backend to
recover"). `recoverFromDecodeFailure()` rebuilds the context and dumps the tail
of llama.cpp's own log (`NativeLogRing`, last 16 lines) at error level, because
those native lines are routed at `.debug` and are otherwise absent from a
default-level device log — without the dump a device log shows only the return
code.

`generate` is a thin retry wrapper around `generateOnce`: `DecodeRetry` allows
one retry only when the failure is `.decode` and nothing was delivered yet (a
delivered token cannot be unsent). A prompt larger than the context throws
`.contextTooFull` (400), never `.decode`.

**GPU fault with the device MoE cache.** Fixed across fork releases `b13140` and
`b13141`. Two waits on the Metal upload event aborted after a GPU reset:

- **Teardown (`b13140`):** `llama_free` -> `~llama_moe_cache` ->
  `~moe_cache_reader` waited on every busy staging slot (device crash 2026-12-16
  10:30:25, `ggml_metal_device_event_synchronize` under `moe_cache_reader::reset`).
  `b13140` waits on the backend instead (`ggml_backend_synchronize` returns early
  in the error state) and destroys the cache in `~llama_context` while the
  backends it waits on are still alive.
- **Slot reuse during decode (`b13141`):** `llama_decode` -> `sched_copy_experts`
  -> `llama_moe_cache::flush_uploads` -> `moe_cache_reader::upload` ->
  `take_slot` waited on the event of a staging slot being reused (device crash
  2026-12-17 16:37:53, `llama.inference.serial` during streaming). `b13141` waits
  on `ggml_backend_synchronize(backend)` there too, so `llama_decode` returns the
  failure and `recoverFromDecodeFailure()` recreates the context instead of
  aborting.

The context recreate above therefore recovers a device-cache model like any
other; `LLAMA_TAG` is pinned to `b13146`, which carries both fixes, the
large-batch MoE streaming change, overlapped half-ring uploads, and the
MTP-aware MoE cache / draft graph changes — see `docs/MOE-STREAMING.md`.

### Unloading

`unload()` must be called before discarding `LlamaInference` — otherwise ARC
runs `deinit` and the (multi-GB) Metal/CPU allocation stays resident, causing the
next `llama_model_load_from_file` to return NULL (OOM).

### Vendored llama.cpp

`LLAMA_TAG` in `scripts/fetch-llama-xcframework.sh` defaults to `latest`, which
resolves through the `VERSION` asset of the newest
[xiguichen/llama.cpp](https://github.com/xiguichen/llama.cpp) release. It can
also be set to a concrete tag. Changing the tag may require adapting
`Sources/App/LlamaInference.swift` for API drift. If a needed llama.cpp fix or
feature is missing, update the fork and publish a new xcframework release first
(see `docs/STACK.md`).

## Startup

`StartupTimer` records named phases and durations and formats the
`load phases:` / `Startup gap:` breakdown line.
