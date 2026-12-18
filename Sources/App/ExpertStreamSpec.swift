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

    /// Fork default `min(4, slots/2)`; 4 was the best measured cap.
    static let prefetchCap = 4

    /// Per-layer read-ahead cap for a given slot count. The fork's own default
    /// is `min(4, slots/2)`; never queue more experts than the cache can make
    /// room for.
    static func resolvedPrefetchCap(slots: Int) -> Int {
        slots > 0 ? min(prefetchCap, max(1, slots / 2)) : 0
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

    /// 40 MoE layers × 1.77 MB per expert slice (Qwen4-35B-A3B Q4_K_M).
    static let qwen4BytesPerSlot = 40 * 1_770_000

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
                     safetyBytes: Int = safetyBytes,
                     prefetch: Bool = true) -> Plan {
        let budget = max(0, kvBudgetBytes)
        let left = budget - max(0, contextBytes) - max(0, safetyBytes)
        let cost = max(0, bytesPerSlot)
        let slots = cost > 0 ? max(0, min(max(0, maxSlots), left / cost)) : 0
        let cache = slots * cost
        return Plan(slots: slots,
                    cacheBytes: cache,
                    reserveBytes: slots > 0 ? cache + max(0, safetyBytes) : 0,
                    prefetch: prefetch && slots > 0)
    }
}
