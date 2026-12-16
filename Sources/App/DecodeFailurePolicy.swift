import Foundation

/// What the engine does to the live `llama_context` after `llama_decode` failed.
///
/// Why this exists: a GPU reset (`kIOGPUCommandBufferCallbackErrorInnocentVictim`)
/// leaves the Metal backend in an error state, and rebuilding the context is the
/// documented recovery — except when the device expert cache is on
/// (`moe_cache_size > 0`). The fork's `llama_moe_cache` keeps a staging ring of
/// pinned slots and records a Metal event after each upload; teardown waits on
/// every slot that is still `busy` (`~moe_cache_reader` →
/// `ggml_backend_event_synchronize` → 60 s timeout → `GGML_ABORT`). A command
/// buffer discarded by the reset never signals that event, so `llama_free()`
/// aborts the process — observed on device 2026-12-16 10:30:25, inside
/// `LlamaInference.recreateContext` after a failed decode of a streamed MoE.
///
/// Rebuilding is not an option there: slot reuse takes the same event wait
/// (`take_slot` → `ggml_backend_event_synchronize`), so a context that lost its
/// uploads cannot serve another token even if it were never freed. The engine
/// therefore abandons the context (leaks it for the process lifetime) and
/// reports that it needs a restart.
///
/// The abandon path is a property of the pinned xcframework, not of the design:
/// once a fork release makes the reader's teardown synchronize the backend
/// instead of the per-slot event, `recovery` should return `.rebuildContext` for
/// every model again (see `docs/MOE-STREAMING.md`).
enum DecodeFailurePolicy {
    enum Recovery: Equatable {
        /// `recreateContext()`: free the old context and build a fresh one. The
        /// request can be retried transparently (`DecodeRetry`).
        case rebuildContext
        /// Do not call `llama_free` on the old context: its expert-cache teardown
        /// would abort. Mark the engine unusable so nothing decodes into it.
        case abandonContext
    }

    /// - Parameter deviceCacheBytes: the context's `moe_cache_size` (0 when the
    ///   device expert cache is off).
    static func recovery(deviceCacheBytes: Int) -> Recovery {
        deviceCacheBytes > 0 ? .abandonContext : .rebuildContext
    }
}
