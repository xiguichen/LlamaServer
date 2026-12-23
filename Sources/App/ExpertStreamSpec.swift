import Foundation

/// Sizing for the fork's per-layer MoE expert slot cache.
///
/// `llama_context_params.expert_cache_slots` allocates N whole expert slices per
/// MoE layer in CPU RAM; a token's selected experts are copied into a slot from
/// the model mapping on a miss (fork `llama-expert-stream.cpp`). That memory is
/// **private**, so it competes with the KV cache for the per-process budget. It
/// must therefore be sized from what the context plan already granted, never
/// instead of it: a cache that shrinks the context is a bad trade on a phone.
///
/// The per-slot cost is a model fact, not a device fact. Qwen4-35B-A3B Q4_K_M
/// has 40 MoE layers and a 1.77 MB expert slice (gate + up + down), so one slot
/// across every layer is ~70.8 MB; the fork records 16 slots ≈ 1.1 GB
/// (`docs/fork/HANDOFF.md`, 2026-12-08). The app enables the cache only for
/// `qwen4exp` until another architecture has a measured slice size.
enum ExpertStreamSpec {

    /// Fork decision: 32 slots (128K, q4_0 KV) was the largest measured win
    /// before the curve flattened; 16 is the safe fallback on tight budgets.
    static let maxSlots = 32

    /// Slot ceiling per layer for the opt-in full-bank mode: one slot per
    /// expert of the model (the remaining KV budget is split by the slot cost
    /// inside `plan`). Only the device bank may exceed `maxSlots`; the CPU-slot
    /// path keeps the measured 32-slot cap.
    static func slotCap(deviceCache: Bool, fullExpertBank: Bool, expertCount: Int) -> Int {
        guard deviceCache && fullExpertBank else { return maxSlots }
        return max(maxSlots, expertCount)
    }

    /// Kept free after the context and the cache for allocator/Metal churn.
    /// Charged only when the cache is actually enabled: a zero-slot model keeps
    /// the context plan's own headroom.
    static let safetyBytes = 256 * 1024 * 1024

    /// Fork default `min(4, slots/2)`; 4 was the best measured cap on the
    /// fork's Linux runs. The device read-ahead cap is a launch setting
    /// (`prefetchCapChoices`) so it can be A/B'd on the phone: LES
    /// (MobiInfer-Android) measured a budget of 8–10 best on an iPad, and the
    /// fork merges the predictions of every row of a ubatch under one cap, so
    /// a 3-row MTP verify reads ahead at most `cap` of its up to 24 experts.
    static let prefetchCap = 4

    /// Read-ahead caps offered in the UI; the first is the default.
    static let prefetchCapChoices = [4, 8, 16, 24]

    /// Per-layer read-ahead cap. Never queue more experts than half the room
    /// the cache has for a layer: `slots` per layer on the CPU path, and
    /// `slots × trunkLayers` group slices on the device bank, which shares one
    /// pool across the trunk layers.
    static func resolvedPrefetchCap(slots: Int, cap: Int = prefetchCap,
                                    deviceCache: Bool = false,
                                    trunkLayers: Int = qwen4TrunkLayers) -> Int {
        guard slots > 0 else { return 0 }
        let room = deviceCache ? slots * max(1, trunkLayers) : slots
        return min(max(1, cap), max(1, room / 2))
    }

    /// Fork pattern (`LLM_FFN_EXPS_REGEX`): every routed-expert weight.
    static let expertTensorPattern = "\\.ffn_(up|down|gate|gate_up)_(ch|)exps"

    /// Whether the expert weights must be pinned to the CPU.
    ///
    /// A model that does not fit physical RAM cannot have its expert set
    /// allocated as a GPU buffer: the allocation would fail at load or pin tens
    /// of GB that cannot be reclaimed later. In that case the experts stay host
    /// weights and are read through the mapping (the fork's `--cpu-moe`).
    static func pinsExpertsToCPU(modelBytes: Int, physicalRAM: Int) -> Bool {
        modelBytes > 0 && modelBytes > physicalRAM
    }

    /// MoE trunk layers of Qwen4-35B-A3B Q4_K_M. The device cache shares one
    /// slot pool across the trunk layers of a layout group, so one planned
    /// "slot per layer" buys this many slices in the group.
    static let qwen4TrunkLayers = 40

    /// One MoE layer's expert slice (gate + up + down) for Qwen4-35B-A3B
    /// Q4_K_M: ~18.12 GB / 40 layers / 256 experts.
    static let qwen4BytesPerLayerSlot = 1_770_000

    /// 40 MoE layers × 1.77 MB per expert slice (Qwen4-35B-A3B Q4_K_M).
    static let qwen4BytesPerSlot = qwen4TrunkLayers * qwen4BytesPerLayerSlot

    /// Experts selected per token. A cache group with fewer slots than this
    /// is rejected by the fork (`llama_moe_cache`: "too small to hold the
    /// experts of one token"); the MTP draft context runs one nextn layer.
    static let qwen4ExpertsPerToken = 8

    /// Minimum slots the MTP draft cache needs: a draft decode crops the MTP
    /// graph to the one output row, and that row's FFN selects
    /// `qwen4ExpertsPerToken` experts. The fork rejects a smaller group.
    static let qwen4DraftMinSlots = qwen4ExpertsPerToken

    /// The fork's bank also stores one extra slot after the usable ones (CUDA
    /// MMQ reads past the last expert) plus alignment padding and scales. One
    /// extra slice plus a small pad covers a single-layer MTP draft group.
    static let qwen4DraftOverheadBytes = qwen4BytesPerLayerSlot + 64 * 1024

    /// Bytes for a draft-context cache of `slots` per nextn layer (one layer
    /// on qwen4exp), including the single-layer group overhead. Zero when off.
    static func draftCacheBytes(slots: Int,
                                bytesPerSlot: Int = qwen4BytesPerLayerSlot,
                                overheadBytes: Int = qwen4DraftOverheadBytes) -> Int {
        guard slots > 0 else { return 0 }
        return slots * max(0, bytesPerSlot) + max(0, overheadBytes)
    }

    /// Largest draft-cache slot count that fits `budgetBytes`, clamped to
    /// `[minSlots, maxSlots]`. Zero when even `minSlots` does not fit: the
    /// fork would reject a smaller group as too small for one token.
    static func draftSlots(budgetBytes: Int,
                           minSlots: Int = qwen4DraftMinSlots,
                           maxSlots: Int = maxSlots,
                           bytesPerSlot: Int = qwen4BytesPerLayerSlot,
                           overheadBytes: Int = qwen4DraftOverheadBytes) -> Int {
        let floor = max(0, minSlots)
        let cap = max(0, maxSlots)
        let cost = max(0, bytesPerSlot)
        guard cost > 0, cap >= floor else { return 0 }
        let available = max(0, budgetBytes) - max(0, overheadBytes)
        guard available >= 0 else { return 0 }
        let affordable = available / cost
        guard affordable >= floor else { return 0 }
        return min(cap, affordable)
    }

    /// Fork group slots an MTP target verify batch needs: `maxDraft + 1` rows
    /// (the last real token plus the drafts) each select up to
    /// `qwen4ExpertsPerToken` experts, and `llama_moe_cache` skips a cached
    /// layer when `n_tokens * n_expert_used` exceeds its group's total slots
    /// (the device bank is shared across the layers of a layout group).
    static func mtpTargetGroupSlots(maxDraft: Int,
                                    expertsPerToken: Int = qwen4ExpertsPerToken) -> Int {
        (max(0, maxDraft) + 1) * max(1, expertsPerToken)
    }

    /// Minimum target cache in `Plan` units for an MTP verify batch.
    ///
    /// The device cache shares one bank across the trunk layers of a layout
    /// group, so one `Plan` slot buys `trunkLayers` group slices (~40 on
    /// qwen4exp): a 3-row batch needs 24 group slices, which one planned slot
    /// already covers. The fork's bank also keeps one extra slice per tensor
    /// (`n_slots + 1` in `alloc_size`), so P planned slots yield at most
    /// `P * trunkLayers - 1` group slices. The CPU slot cache holds `slots` per
    /// layer and the MTP target runs it at `n_ubatch = 1` (see `microBatch`),
    /// so each verify row is its own one-token batch and that token's
    /// `qwen4ExpertsPerToken` distinct experts must fit or the fork aborts.
    static func mtpTargetMinSlots(maxDraft: Int,
                                  deviceCache: Bool,
                                  trunkLayers: Int = qwen4TrunkLayers,
                                  expertsPerToken: Int = qwen4ExpertsPerToken) -> Int {
        let perToken = max(1, expertsPerToken)
        if deviceCache {
            let layers = max(1, trunkLayers)
            let group = mtpTargetGroupSlots(maxDraft: maxDraft, expertsPerToken: perToken)
            // Need P*layers - 1 >= group, i.e. ceil((group + 1) / layers).
            return max(1, (group + 1 + layers - 1) / layers)
        }
        return perToken
    }

    struct MTPPlan: Equatable {
        /// Target context's cache (trunk layers). Zero slots when the leftover
        /// cannot fund `mtpTargetMinSlots`.
        let target: Plan
        /// Draft context's cache: one nextn layer on qwen4exp. Zero when the
        /// leftover cannot fund `qwen4DraftMinSlots`.
        let draftSlots: Int
        let draftCacheBytes: Int
        /// Target + draft caches plus one `safetyBytes` margin when either is
        /// enabled. This is what the context plan subtracts.
        let reserveBytes: Int
    }

    /// Sizes both caches of a streamed qwen4exp model when MTP is on.
    ///
    /// Both come out of the same leftover KV after the context and one safety
    /// margin. The target cache must reach `mtpTargetMinSlots` to cover the
    /// verify batch (one planned slot on the shared device bank, or one
    /// token's experts per layer on the CPU path); the draft cache must reach
    /// `qwen4DraftMinSlots` or the fork rejects it as too small for one token.
    /// The draft minimum is held back only when the target can still meet its
    /// floor; otherwise the target is funded first and the draft gets what
    /// remains. The draft's prefetch is always off: it caches one nextn layer
    /// with no successor to read ahead.
    static func planMTP(kvBudgetBytes: Int,
                        contextBytes: Int,
                        maxDraft: Int,
                        deviceCache: Bool = true,
                        targetMaxSlots: Int = maxSlots,
                        draftMaxSlots: Int = maxSlots,
                        targetBytesPerSlot: Int = qwen4BytesPerSlot,
                        draftBytesPerSlot: Int = qwen4BytesPerLayerSlot,
                        draftOverheadBytes: Int = qwen4DraftOverheadBytes,
                        safetyBytes: Int = safetyBytes,
                        prefetch: Bool = true) -> MTPPlan {
        let budget = max(0, kvBudgetBytes)
        let context = max(0, contextBytes)
        let safety = max(0, safetyBytes)
        let left = max(0, budget - context - safety)
        let targetMin = mtpTargetMinSlots(maxDraft: maxDraft, deviceCache: deviceCache)
        let draftMin = qwen4DraftMinSlots
        let draftMinBytes = draftCacheBytes(slots: draftMin,
                                            bytesPerSlot: draftBytesPerSlot,
                                            overheadBytes: draftOverheadBytes)
        let targetCost = max(0, targetBytesPerSlot)
        let targetFloorBytes = targetCost > 0 ? targetMin * targetCost : 0
        let reservedDraft = draftMinBytes > 0 && left >= targetFloorBytes + draftMinBytes
            ? draftMinBytes : 0
        let targetBudget = max(0, left - reservedDraft)
        let targetPlan = plan(
            kvBudgetBytes: context + safety + targetBudget,
            contextBytes: context,
            bytesPerSlot: targetBytesPerSlot,
            maxSlots: targetMaxSlots,
            minSlots: targetMin,
            safetyBytes: safety,
            prefetch: prefetch)
        let remaining = max(0, left - targetPlan.cacheBytes)
        let draftCount = draftSlots(
            budgetBytes: remaining,
            minSlots: draftMin,
            maxSlots: draftMaxSlots,
            bytesPerSlot: draftBytesPerSlot,
            overheadBytes: draftOverheadBytes)
        let draftBytes = draftCacheBytes(
            slots: draftCount,
            bytesPerSlot: draftBytesPerSlot,
            overheadBytes: draftOverheadBytes)
        let caches = targetPlan.cacheBytes + draftBytes
        return MTPPlan(target: targetPlan,
                       draftSlots: draftCount,
                       draftCacheBytes: draftBytes,
                       reserveBytes: caches > 0 ? caches + safety : 0)
    }

    /// Micro-batch size for a given slot count.
    ///
    /// The CPU slot cache aborts when one layer sees more distinct experts in a
    /// single micro-batch than the cache has slots (`GGML_ABORT` in
    /// `llama-expert-stream.cpp`): 8 active experts x N prompt tokens exceeds
    /// 32 slots at N = 5. With CPU slots on, a prompt must therefore decode one
    /// token per micro-batch (`n_ubatch = 1`). Decode is already one token, so
    /// only prefill pays — an unmeasured cost of this path, not a free win.
    ///
    /// The device cache (`moe_cache_size`) does not abort: it skips a layer
    /// whose micro-batch selects more experts than the cache holds
    /// (`n_tokens * n_expert_used > n_slots` in `llama-moe-cache.cpp`), so that
    /// layer computes from the host experts while decode still uses the cache.
    /// A wide prefill ubatch is therefore safe and is what restores batched
    /// prefill on this path.
    static func microBatch(slots: Int, deviceCacheBytes: Int = 0, batchSize: Int) -> Int {
        if deviceCacheBytes > 0 { return max(1, batchSize) }
        return slots > 0 ? 1 : max(1, batchSize)
    }

    struct Plan: Equatable {
        let slots: Int
        let cacheBytes: Int
        /// What the context plan must subtract: the cache plus `safetyBytes`
        /// when any slot is enabled, otherwise 0.
        let reserveBytes: Int
        let prefetch: Bool
    }

    /// - Parameters:
    ///   - kvBudgetBytes: the KV budget the plan already produced (after
    ///     compute), i.e. `ContextPlan.bindingKvBudgetBytes`.
    ///   - contextBytes: `chargedBytesPerToken × contextSize` for the context
    ///     the plan selected. The cache only takes bytes left after this.
    ///   - bytesPerSlot: model-calibrated cost of one slot across every layer.
    static func plan(kvBudgetBytes: Int, contextBytes: Int,
                     bytesPerSlot: Int,
                     maxSlots: Int = maxSlots,
                     minSlots: Int = 0,
                     safetyBytes: Int = safetyBytes,
                     prefetch: Bool = true) -> Plan {
        let budget = max(0, kvBudgetBytes)
        let left = budget - max(0, contextBytes) - max(0, safetyBytes)
        let cost = max(0, bytesPerSlot)
        let affordable = cost > 0 ? max(0, min(max(0, maxSlots), left / cost)) : 0
        // A cache below the caller's floor is not useful (the MTP target
        // verify floor): fund nothing rather than charge for a cache that
        // cannot cover the batch.
        let slots = affordable >= max(0, minSlots) ? affordable : 0
        let cache = slots * cost
        return Plan(slots: slots,
                    cacheBytes: cache,
                    reserveBytes: slots > 0 ? cache + max(0, safetyBytes) : 0,
                    prefetch: prefetch && slots > 0)
    }
}
