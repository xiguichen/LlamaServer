import Foundation

/// Decisions about carrying sequence-state reuse across a context recreate.
///
/// `recreateContext()` builds a brand-new `llama_context` to flush accumulated
/// Metal GPU/allocator state that can hang `llama_sampler_sample`. The recreate
/// used to drop prefix reuse unconditionally (`cachedTokenIds = []`), which
/// forced the next turn to re-decode the whole prompt.
///
/// That cost is unnecessary. The reuse snapshot is an on-disk blob of the seq_0
/// sequence state (`llama_state_seq_save_file`) plus the token ids of the prompt
/// prefix it represents. `llama_state_seq_load_file` restores the entire
/// sequence into any compatible context on the same model — the fresh context
/// created by the recreate is just as valid a destination as the original. So
/// for BOTH dense (partial-reuse via `seq_rm`) and hybrid (snapshot-only) models
/// the snapshot survives a recreate and the next turn restores it.
///
/// This function exists so that decision is explicit and testable in isolation,
/// instead of being an implicit invariant of the call sites.
enum ReuseSurvival {

    /// Whether the sequence-state snapshot taken before a recreate can still be
    /// trusted and restored after the new context is built.
    ///
    /// Both cache strategies keep their snapshot across a recreate:
    ///  - Dense (`supportsPartialReuse == true`): the on-disk seq_0 blob is
    ///    restorable into the fresh context exactly like the live cache was.
    ///  - Hybrid (`supportsPartialReuse == false`): already relied on the
    ///    snapshot for every turn; the recreate must not break that.
    static func snapshotSurvivesRecreate(supportsPartialReuse: Bool) -> Bool {
        // The snapshot file and `snapshotTokens` are instance state that persist
        // across `recreateContext()`; nothing in the recreate invalidates them.
        _ = supportsPartialReuse
        return true
    }

    /// Whether the per-turn hybrid/recurrent snapshot save is needed.
    ///
    /// Hybrid models cannot trim a KV suffix, so their snapshot is the fallback
    /// when the live cache is not a prefix of the new prompt (a client that
    /// replayed transformed assistant text, or a bounds-guard failure). It is
    /// also the only state that survives a periodic `recreateContext()`.
    ///
    /// When the live cache *was* reused, the snapshot would only be needed for
    /// the next recreate, and `recreateDue` already says whether that is now.
    /// Skipping it otherwise removes the measured ~1.2 s / 664–897 MB write per
    /// turn (`docs/PERFORMANCE.md`, "Snapshot cost") from the common agent loop.
    static func hybridSnapshotSaveNeeded(recreateDue: Bool,
                                         liveCacheReused: Bool) -> Bool {
        recreateDue || !liveCacheReused
    }

    /// Whether `recreateContext()` must serialize the live KV cache to disk
    /// before freeing it.
    ///
    /// Dense models normally reuse their live KV cache via `seq_rm` and never
    /// write a snapshot during generation. A recreate destroys that cache, so
    /// the only way to keep prefix reuse (and to avoid treating a now-empty
    /// cache as resident) is to save the current sequence state first. Hybrid
    /// models already write their snapshot every turn, so they need no extra
    /// capture.
    static func denseSnapshotCaptureNeeded(supportsPartialReuse: Bool,
                                           hasCachedTokens: Bool) -> Bool {
        supportsPartialReuse && hasCachedTokens
    }

    /// For hybrid/recurrent models (`supportsPartialReuse == false`), the live
    /// KV cache is still reusable without any trim when it is already a strict
    /// prefix of the new prompt. The snapshot path is the general fallback, but
    /// it serializes and reloads a multi-megabyte blob even when the live cache
    /// already holds exactly the right tokens (for example a client that resends
    /// a growing prompt, or an assistant-continuation request).
    ///
    /// The live cache is trusted only when its sequence bounds prove the whole
    /// tracked prefix is resident: `seq_pos_min == 0` (nothing evicted from the
    /// front) and `seq_pos_max + 1 == cachedTokens.count` (the cache ends where
    /// `cachedTokenIds` says it does). At least one prompt token must remain to
    /// decode so the forward pass yields fresh logits.
    ///
    /// `hybridFullAttention` handles the hybrid-cache quirk: `seq_pos_min` is
    /// the maximum of the attention and recurrent minima, and the recurrent
    /// component reports its tail — so it is > 0 even when the attention rows
    /// from 0 are all resident. When the model has no sliding window
    /// (`n_swa == 0`) the attention component cannot evict the front within the
    /// context, so only the end bound is meaningful. See
    /// `MtpKVPlan.boundsMatch` for the same rule on the publish side.
    ///
    /// Token ids are `Int32` (llama_token's underlying type) so this file stays
    /// free of the llama module, like the other pure specs compiled into tests.
    ///
    /// - Returns: the reusable prefix length, or nil when the live cache cannot
    ///   be used whole and the caller must fall back to the snapshot / full
    ///   decode.
    /// Whether a restored prompt-state snapshot can supply `lcp` tokens of `prompt`.
    ///
    /// The snapshot is one indivisible state blob at position `snapshotCount`, so
    /// it can only be restored whole: every one of its token ids must match the
    /// new prompt, and at least one prompt token must remain to decode for fresh
    /// logits. Returns the number of tokens the restored state covers, or nil
    /// when the caller must clear the cache and decode from scratch.
    ///
    /// This is why the snapshot boundary may never be the whole prompt
    /// (`PromptBoundary.snapshotBoundary`): a chat turn replaces the trailing
    /// primer token and a completions append re-merges the final BPE token, so a
    /// whole-prompt blob has `lcp == snapshotCount - 1` and is rejected.
    static func snapshotRestorablePrefix(lcp: Int,
                                         snapshotCount: Int,
                                         promptCount: Int) -> Int? {
        guard snapshotCount > 0, lcp == snapshotCount, snapshotCount < promptCount else {
            return nil
        }
        return snapshotCount
    }

    /// Whether a dense snapshot can be restored when the new prompt shares a
    /// prefix with it, returning how many prompt tokens can stay resident.
    ///
    /// Unlike a hybrid/recurrent blob (indivisible, whole only), a dense cache
    /// supports `llama_memory_seq_rm`, so a snapshot taken after a session
    /// (prompt + generated tokens) is still useful for a new session repeating
    /// the same opening prompt: load it, trim the suffix beyond `lcp`, and
    /// decode the rest. Always leaves at least one prompt token to decode for
    /// fresh logits. Returns nil when no prefix can be reused.
    static func denseSnapshotRestorablePrefix(lcp: Int,
                                              snapshotCount: Int,
                                              promptCount: Int) -> Int? {
        guard snapshotCount > 0, promptCount > 1 else { return nil }
        let shared = min(min(lcp, snapshotCount), promptCount)
        let reuse = min(shared, promptCount - 1)
        return reuse > 0 ? reuse : nil
    }

    /// Why a snapshot restore missed, for the INFO line logged when a turn
    /// unexpectedly falls back to a full decode. A mid-session prompt edit
    /// (e.g. pi adding a system-prompt section on session reload) shows up as
    /// a small prefix-change position instead of a silent `0 reused`.
    static func snapshotMissDescription(lcp: Int,
                                        snapshotCount: Int,
                                        promptCount: Int) -> String {
        if snapshotCount <= 0 {
            return "no snapshot to restore (prompt \(promptCount))"
        }
        if lcp < snapshotCount {
            return "prompt prefix changed at token \(lcp) (snapshot \(snapshotCount), prompt \(promptCount))"
        }
        return "prompt does not extend the snapshot (snapshot \(snapshotCount), prompt \(promptCount))"
    }

    static func liveHybridReuseLen(cachedTokens: [Int32],
                                   promptTokens: [Int32],
                                   seqPosMin: Int,
                                   seqPosMax: Int,
                                   hybridFullAttention: Bool = false) -> Int? {
        guard !cachedTokens.isEmpty, cachedTokens.count < promptTokens.count else { return nil }
        let boundsMatch = seqPosMax + 1 == cachedTokens.count
            && (hybridFullAttention || seqPosMin == 0)
        guard boundsMatch else { return nil }
        guard zip(cachedTokens, promptTokens).allSatisfy({ $0.0 == $0.1 }) else { return nil }
        return cachedTokens.count
    }
}
