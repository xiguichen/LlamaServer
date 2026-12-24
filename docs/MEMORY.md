# Memory, KV cache, and context sizing

Read this when touching `KVCacheSpec.swift`, the memory budget, context
clamping, KV quantization, YaRN, or Metal pre-warm.

## The memory ceiling is measured, never assumed

`MemoryBudget.settledCeiling` derives the planning ceiling from readings of
`os_proc_available_memory()` + `task_vm_info.phys_footprint` (the syscalls live
in `ProcessMemory`; the policy stays pure). `MemoryBudget.ceiling` is the
conservative smallest-wins fallback it uses when no plateau exists.

- `os_proc_available_memory()` returns the limit **minus the caller's current
  footprint**, so the ceiling is their **sum** (capped at physical).
- `available == 0` is a **failed read**, not a zero ceiling.
- **While the tier is unchanged, readings measure the same constant.** The
  ceiling is a property of the device+state, not something that rises as the
  process settles. iOS 27 adds one deliberate exception: Game Mode raises the
  12GB A19 Pro tier from 6GiB to 8GiB mid-launch (see below).
- **Within a state, when readings disagree, the smallest successful reading
  wins.** A disagreement means one operand was stale, and the failure modes are
  asymmetric: planning above the real ceiling is a jetsam SIGKILL, planning
  below it only costs context tokens. A failed reading never wins. A *rise* is
  accepted only as a **corroborated plateau** (three consecutive readings at the
  same new limit); a lone high reading still loses.
- Half of physical applies only when *every* reading failed, and the line says
  `from fallback (every reading failed)` so an assumption is never read as a
  measurement.
- A low but *valid* reading is deliberately respected: a config whose KV cannot
  fit is clamped, and a dense model larger than physical RAM is unloaded and
  refused with its numbers logged, which is the intended trade.
- **No assumed fraction of RAM may override a successful measurement.** A
  55%-of-physical floor was removed on 2026-10-18: it sat *above* the measured
  6.44 GB limit, so the measurement never got a vote and the logged budget was a
  number no reading produced.
- **No stale reading may inflate the budget either.** The old "largest reading
  wins" rule let `available` paired with a 4.58 GB **rss** value (not
  `phys_footprint`) produce a ~9.17 GB ceiling, which approved a 262,144-token
  q8_0 KV the device cannot hold. Resolving downward is what makes the 6 GiB
  tier a hard limit rather than a suggestion. The later Game Mode uplift is
  accepted only as a corroborated plateau, so the same guard still rejects a
  single stale reading.

### What this device actually reports

Three samples of 2026-10-18 (build `698dbbf`) each sum to **exactly
6,442,450,944 B (6 GiB)**:

| Moment | available | footprint |
|---|---|---|
| at init | 6.35 GB | 90.2 MB |
| after model load | 6.29 GB | 153.8 MB |
| idle, both contexts live | 4.36 GB | 1.78 GB |

That is **the iOS 26 6 GiB tier the kernel bakes for this device**, an Apple
per-device constant rather than a fraction of RAM: xnu's
`memorystatus_get_default_task_active_limit` takes
`MAX(max_task_footprint_mb, memorystatus_entitled_max_task_footprint_mb)` and the
second term is a **device-tree tunable** (`entitled_max_task_pmem`,
`TUNABLE_DT_WRITEABLE`). The entitlement only *unlocks* the tier; on iOS 26 no
SDK, build flag or app-side choice exceeds it (an independent report from the
same model measures the same 6144 MB *with* the entitlement). The next knob,
`increased-debugging-memory-limit`, opens the whole DRAM config and needs a
profile that sideloading cannot carry. iOS 27's Game Mode tier (below) is the
supported way past 6 GiB without that profile.

### iOS 27 Game Mode raises the tier to 8 GiB

iOS 27 raises the 12 GB A19 Pro per-process ceiling from **6 GiB (6,144 MiB)
to 8 GiB (8,192 MiB) while Game Mode is active**. This is not a larger
entitlement: `increased-memory-limit` still unlocks only the 6 GiB tier, and
the extra 2 GiB appears only when the OS turns Game Mode on for the app. Game
Mode activates a few seconds after a Game-Mode-capable app is foregrounded, so
the same launch can read 6,144 MiB first and 8,192 MiB moments later. Sources:
the LiveContainer iOS 27 report (8 GB requires Game Mode; add
`GCSupportsGameMode`), a Playport device trace (6,144 MiB at app start, 8,192
MiB once Game Mode's banner appeared), and the iOS 27 beta 3 report of the
raised cap on 12 GB phones.

The app opts in through `LSSupportsGameMode` (iOS 26+), `GCSupportsGameMode`
(iOS 18+) and `LSApplicationCategoryType: public.app-category.games` in
`project.yml`. Consequences:

- the system shows the Game Mode banner while it is on;
- App Review rejects non-games that opt in, so this is for the sideloaded build;
- if the user disables Game Mode for the app, the ceiling drops back to 6 GiB
  and the budget follows the measurement.

Because the tier moves mid-launch, the planning reading is a **settled plateau**,
not a single sample: `ProcessMemory.settleCeiling` samples every 250 ms after
the model load (up to 5 s) and stops when three consecutive readings agree.
`MemoryBudget.settledCeiling` accepts the highest *corroborated* plateau and
still falls back to smallest-wins when no plateau exists, so a lone high reading
(the old `available + rss` 9.17 GB shape) never wins.

**Measured 2026-11-07 (build `85e00fc`, iOS 27, Game Mode on):** the init
reading was already `8,499,427,416 B + 90,507,176 B = 8,589,934,592 B`
(**8 GiB**); the post-load plateau settled at `8,412,803,144 B + 177,131,448 B
= 8,589,934,592 B` after 0.51 s. The budget became **8,053,063,680 B
(7.5 GiB)**, up from 5,905,580,032 B (5.91 GB) on the 6 GiB tier, with no
jetsam or error lines. q4_0 + MTP still reaches the model's full 262,144-token
window and completed a request (HTTP 200). Measured since then: q8_0 + MTP at
252,416 tokens **OOM'd** on the first decode (see below), and q8_0 with MTP off
at the full window is planned but has **not** been re-measured; run it before
quoting a q8_0 context.

Disproved (do not reuse):

- "~3.3 GB un-entitled" — was a *class assumption*; now a 2026-12-15 field
  reading on an i4/爱思 re-signed build (the sign succeeded, the budget fell to
  ~3 GB with the probe showing `entitlement ABSENT`). The same IPA re-signed
  with **iLoader (2.4.x)** on the same free Apple ID reports
  `entitlement present` and leaves that clamp behind, so ~3 GB is the signature
  of a re-sign that dropped the entitlement (i4), not a device constant — see
  `docs/OPERATIONS.md` (*Re-signing and the memory entitlement*).
- "~9 GB" — came from adding `available` to an `rss` reading; rss is not the
  ceiling operand.
- `MemoryLimitProbe`'s "base per-process limit" half (`kern.max_task_pmem`) is
  uninformative: it returns 0 even on unsandboxed macOS, and
  `kern.max_task_footprint_mb` does not exist. Use the measured ceiling half.

### What the ceiling covers (and what it does not)

The model's file-backed mmap is mostly outside the charged footprint (loading
2.78 GB of weights moved it by 63.6 MB). The Metal compute buffers are private
storage and **are inside** it. A KV budget derived from the ceiling must
therefore reserve the compute buffers it will allocate. The model is guarded
twice, for two different kinds of memory:

- **Admission (load pre-check).** The file is only charged to the per-process
  budget when it would be loaded *resident*. Since llama.cpp maps it
  (`LLAMA_LOAD_MODE_AUTO` resolves to mmap on iOS), a file larger than the
  process budget is still admitted when it fits physical RAM, and the load is
  pinned to `LLAMA_LOAD_MODE_MMAP` so a backend without mapping support returns
  NULL instead of reading a multi-GB file into RAM and being SIGKILLed. A file
  larger than physical RAM is mapped too, but only for a model whose metadata
  reports MoE experts: after the load, `llama_model_size` above physical RAM is
  a streamed admission for MoE and an unload-and-refuse for a dense model.
  This is what stopped the pre-check from rejecting usable 5 GB GGUFs, and it
  is the admission Qwen4-35B-A3B (32.9 GB) needs.
- **System wired cap (context plan).** The mapped weights are not process
  memory, but the GPU reads them every token, so their Metal pages compete with
  the KV caches for system wired memory: the q4_0+MTP run completed at an
  estimated 8.411 GiB wired, the q8_0+MTP run jetsammed at ≈10.0 GiB.
  `contextPlan` therefore charges `llama_model_size` once against the 8.5 GiB
  system wired budget. A large model may still clamp the context; it no longer
  makes the model unloadable. A streamed MoE is charged 0 there: its weights
  stay file-backed and reclaimable, so only KV, compute and (later) the expert
  cache are process memory.

The expert slot cache is wired for `qwen4exp` only (`ExpertStreamSpec`): slots
are funded from KV the context plan did not need, capped at 32 with prefetch cap
4, and the reserve is re-applied on every context recreate. An opt-in device
cache spends that same budget on the fork's Metal bank (`moe_cache_size`)
instead, with CPU slots 0 and batched prefill. A metadata-only
probe (`no_alloc`) decides *before* the load whether the whole sharded model
fits physical RAM; if it does not, `*_exps` is overridden to the CPU buffer type
(the fork's `--cpu-moe`) so Metal never allocates the expert set. Slots force
`n_ubatch = 1` because the fork aborts when one micro-batch needs more distinct
experts than the cache holds. Other MoE archs keep `expert_cache_slots = 0`
until their slice size is measured; they still stream through the mapping.
Load, speed and memory of Qwen4 on iOS are **unmeasured**, and the fork's CPU
expert path splits the Metal graph. See [`MOE-STREAMING.md`](MOE-STREAMING.md)
for the measurement record and the remaining gaps.

**Measured 2026-11-08 (8 GiB tier):**

| workload (build) | batch (target / draft) | target compute (MTL0 + CPU) | draft compute (MTL0 + CPU) |
|---|---|---|---|
| q4_0 + MTP, 262,144 ctx (`2b6dd82`) | 1024 / 64 | 1,673.31 + 552.32 MiB | 1,079.56 + 33.52 MiB |
| q8_0 + MTP, 252,416 ctx, OOM (`85e00fc`) | 512 / 512 | 1,309.47 + 266.79 MiB | 1,304.46 + 256.78 MiB |

The draft workspace is dominated by the attention mask over `n_ctx` and scales
with the draft's `n_ubatch`, not by the one-layer MTP weights. Capping the draft
batch at 64 cut it from 1,304.46 + 256.78 MiB to 1,079.56 + 33.52 MiB, but
≈1.1 GiB of fixed MTP-graph workspace remains. The q8_0 draft at batch 64 has
not been measured separately; the reserve uses the q4_0 measurement plus
≈90 MiB of margin.

**The 10:32 OOM** (build `85e00fc`, q8_0 + MTP, 252,416 tokens, draft batch 512)
failed on the first decode with `kIOGPUCommandBufferCallbackErrorOutOfMemory`,
then `ggml_metal_synchronize ... status 5`, `backend is in error state`, and
`llama_decode ... ret = -3`. The clamp had charged 19,584 B/token
(17,408 target + 2,176 draft) and held back only 320 MiB of compute, but the
two `sched_reserve` allocations were ≈3.29 GB. The failure was uncharged
compute, not the KV cache itself.

**Current plan** (`KVCacheSpec.contextPlan`) holds back the measured reserve:

| target batch | reserve, MTP off | reserve, MTP on |
|---|---|---|
| 512 | 1,800 MiB | 3,000 MiB |
| 1024 | 2,600 MiB | 3,800 MiB |
| 2048 (opt-in) | 2,600 MiB | 3,800 MiB |

The 2,048 target reserve replaces the old 4,400/3,600 MiB extrapolation with a
measurement from the 2026-12-23 device log (build `c72045a`, Qwen4-35B-A3B
IQ2_XS, 132,214 ctx q4_0): 2,144.85 MTL0 + 211.66 CPU = **2,356.51 MiB**
(2,600 MiB reserve; system tier 2,400 MiB). The draft context on that model
measured 94.01 + 8.44 = 102.45 MiB, still well inside the shared 1,200/1,120
MiB draft reserve. This is the tier that restores the 32-slot bank beside a
2,048 prefill batch with MTP on.

`kvBudget = budget - computeReserve`; `maxContextByMemory` divides that by the
charged KV bytes/token. The plan tries 1024 first and falls back to 512 before
clamping (the opt-in large prefill tier tries 2048, then 1024, then 512). On the
8,053,063,680 B budget:

- q4_0 + MTP: 262,144 at batch 1024 (measured HTTP 200).
- q8_0 + MTP: 250,368 at batch 512 (below the 252,416 OOM; not yet re-measured).
- q4_0, MTP off: 262,144 at batch 1024.
- q8_0, MTP off: 262,144 at batch 1024 (planned; not yet re-measured).

The constants are rounded up from the measurements above and are KV-type
agnostic: the batch, not the KV type, dominates the workspace.

When automatic prompt snapshots use RAM (`useInMemorySnapshot`), `contextPlan`
adds `KVCacheSpec.inMemorySnapshotBytesPerToken(targetKvBytesPerToken:)` to the
per-token charge: one target-KV-sized serialized state plus ~25% conservative
headroom. Session anchors are disk-backed, so the headroom is not a second
in-RAM anchor copy. The effective per-token divisor is
`chargedBytesPerToken + snapshotBytesPerToken`, so the KV cache and the RAM
snapshot cannot spend the same bytes. The reserve is a conservative planning
figure, not a measured snapshot size; disk mode adds zero.

### When readings are taken

`LlamaInference.init` takes a conservative reading at init (for the file-size
pre-check and so a refusal leaves the numbers on disk), then after the model
load samples the ceiling until it is stable (`ProcessMemory.settleCeiling`:
three agreeing readings 250 ms apart) and plans the KV clamp on
`MemoryBudget.settledCeiling`. The log line lists every sample and names the
settled winner; a 6 GiB init followed by an 8 GiB settled plateau is therefore
visible in one line. The probe line (`MemoryLimitProbe`) is logged at both
points, so a reader can see which ceiling the context was actually planned
against. If the sampler never sees a plateau, `settledCeiling` falls back to the
conservative smallest-successful rule.

The budget line prints each reading's raw `available` + `footprint` + derived
ceiling and names the winner, so the derivation is checkable from one line. The
entitlement warning keys on the winning ceiling (below half of physical = missing
uplift) or on the fallback having run. The heartbeat (`systemMemoryLog`) prints
`footprint=` **and** `available=` in the same line, so `available + footprint` is
the live ceiling check.

Pressure is logged at its level: `MEMORY PRESSURE warning|critical:` (a
`DispatchSource` memory-pressure source in `LlamaHTTPServer`) carries the same
`systemMemoryLog` fields as the UIKit `MEMORY WARNING:` line, which has no
level. A `critical` line right before a kill points at jetsam; no such line
before a crash points elsewhere (Run C's MTP crash was a heap overrun, not
jetsam). The margin itself is not a new constant: an expert-cache plan already
reserves `safetyBytes` (256 MB) below the measured ceiling. Not yet seen on
device.

## Every context counts, at its own size

The MTP path creates a **second** context on the same model with the same
`n_ctx` (`LlamaInference.setupDraftContext`), and llama.cpp commits its KV up
front. So both the clamp and the batch plan charge
`KVCacheSpec.chargedKvBytesPerToken` = target bytes/token **+ draft bytes/token**.

The draft context is typed `LLAMA_CONTEXT_TYPE_MTP`, so llama.cpp builds only the
model's nextn blocks (`llama_model_n_layer_nextn`, 1 on this model). The device
log of 2026-10-18 21:04 (build `698dbbf`) measures both at 80,128 tokens:

- target cache **1,330.25 MiB**
- draft cache **166.28 MiB**
- 2,176 B/token, exactly one of the target's eight layers

History: the earlier flat "two caches" count (`KVCacheSpec.kvCacheCount`) charged
the draft 8× what it stores and clamped a viable **142,336** tokens down to
**80,128**; charging one cache would over-approve just as badly, since the draft
holds a real (if small) cache. The clamp's warning prints the split
(`17408 target + 2176 draft x1 nextn`) so the number is checkable against
llama.cpp's own `MTL0 KV buffer size` lines.

## Which cap decided the context is classified, never guessed

`KVCacheSpec.contextClamp` → `LlamaInference.contextClamp` → `ServerViewModel`.

The UI used to print "Context reduced to \(N) tokens **to fit device memory**"
for *any* reduction — including a hard ceiling the request tripped, while the KV
cache was nowhere near its limit. The message now distinguishes a model-window
cap from a memory cap (only the latter has a memory remedy). `hardMaxContext` is
262,144 (the model's own window), so asking for the full window is no longer
silently a hard-cap case.

## KV cache sizing

### UI context choices: 128K and 200K

The Server section offers a picker with two values, 131,072 (128K) and 204,800 (200K)
(`ServerLaunchState.contextSizeChoices`), instead of a free-text field. A saved
state from before the picker (e.g. `262144`, `132214`) snaps to the nearest choice
on launch (`snappedContextSize`).

200K is the largest round choice that keeps the full 32-slot bank for Qwen4-35B-A3B
at batch 2048 with MTP. With the current compute reserves, the planner keeps all 32
slots up to 232,704 tokens; above that the bank shrinks (29 slots at 262,144, run E).
At 200K the plan leaves 170 MiB of KV slack plus the 256 MiB safety margin.

**Measured on 2026-12-24 (`9f977e1`)**: at 204,800 tokens the compute buffers are
2,146.23 MTL0 + 283.45 CPU MiB (main) and 141.61 + 11.69 MiB (draft), 2,583 MiB in total.
At 132k the total was 2,459 MiB, so the growth is about 1.8 KB per context token,
not the ~4 KB per mask tensor estimated from the QSA graph. The Metal buffer is almost
flat; the growth is in the CPU and draft buffers. About 1,217 MiB of the 3,800 MiB
reserve is unused at 200K, and growth to 232,704 tokens adds only ~50 MiB. Benchmark:
`docs/PERFORMANCE.md` → *200K context (204,800) with batch 2048 and 32 slots*.

Possible next step (not done): fit the batch-2048 reserves to these measurements to
fund a larger context with all 32 slots.

### Head dims come from GGUF

Read `attention.key_length` / `value_length` (suffix-matched via
`LlamaInference.ggufMetaValue`), falling back to `n_embd/n_head`. Qwen3-4B stores
128 while the derived value is 80 — deriving alone under-counts f16 KV cost by
1.6× and approved unbackable contexts.

### Hybrid models keep KV only on full-attention layers

`KVCacheSpec.kvLayerCount` reads the GGUF `<arch>.full_attention_interval` (e.g.
Qwen3.5 SSM+attention, interval 4 → 8 of 32 layers); recurrent layers have
fixed-size state. Counting all layers over-estimates KV cost interval× (observed
36,864 vs actual 9,216 B/token → a viable 131,072 context clamped to 83,968).

### Quantized KV cache

`kvCacheType` q8_0/q4_0 is allowed only when `head_dim % 32 == 0` (llama.cpp
b11557 validates per-head). Quantized `type_v` requires flash attention, so
`flash_attn_type` is forced `ENABLED` (AUTO can resolve off → constructor throw →
NULL). Ineligible models fall back to f16 with a warn log
(`KVCacheSpec.resolveCacheType`).

Measured on device: **q4_0 reaches the full 262,144 context** where q8_0 clamps
to **160,512**.

### YaRN long-context

`longContextYarn` sets `rope_scaling_type = YARN`, `yarn_orig_ctx = 32768`, and a
factor **derived from the context being built** (`KVCacheSpec.yarnFactor(forContext:)`
— the recipe's factor *is* the extension ratio: ×4 at 131,072, ×8 at 262,144,
exactly the model card's documented 128K/256K recipes; a fixed ×4 left everything
past 131,072 unscaled). It is applied to every context (target/MTP/recreate).

It lifts the `n_ctx_train` clamp; llama.cpp then re-sets
`n_ctx_train = yarn_orig_ctx / rope_freq_scale` (`llama-context.cpp`, only when
the freq scale differs from the model's trained one), so the derived factor lands
the adjusted window exactly on the built context. Still memory-clamped, and
`hardMaxContext` (262,144) is the outer bound.

**Qwen4-35B-A3B: leave YaRN off for 256K.** Qwen4 is natively long
(`qwen4exp.context_length = 1,048,576`), so 262,144 is inside its trained
window and loads with YaRN off (device log 2026-12-18 10:02: `Model loaded
(context 262144)`). Turning the toggle on at 262,144 applies an ×8 static
stretch (`yarn_orig_ctx = 32768`) to positions that need no scaling; an
external Qwen4 test found YaRN ×4 lowered coding quality even on short/256K
prompts (93.8 → 68.8 / 81.2, Strata issue #9264), so the toggle is only for
models trained below the requested context (and is not Qwen3-specific).

## Metal pre-warm

Gated on the context size (`KVCacheSpec.needsMetalPrewarm(contextSize:)`, >= 32k),
never on the micro-batch (only 512/1024). Load logs show `metal pre-warm done`
for those contexts.
