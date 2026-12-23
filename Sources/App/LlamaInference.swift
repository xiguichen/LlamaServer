import Foundation
import os          // os_proc_available_memory()
import llama   // module provided by vendor/llama.xcframework

/// Thin Swift wrapper around the llama.cpp C API.
///
/// Mirrors the flow of llama.cpp's `examples/simple/simple.cpp`:
///   load model -> create context -> tokenize prompt -> decode loop -> sample.
///
/// NOTE: a single `LlamaInference` / `llama_context` is NOT thread-safe. Callers
/// must serialize access (the HTTP server does this with a serial queue).
///
/// This file is pinned to a recent llama.cpp API (functions such as
/// `llama_model_load_from_file`, `llama_init_from_model`, `llama_model_get_vocab`,
/// the `llama_sampler_*` chain API, and `llama_vocab_is_eog`). If you bump the
/// pinned llama.cpp tag in scripts/build-llama-xcframework.sh and the build fails,
/// this is the file to adjust.
/// All mutable state is guarded by the serial `inferenceQueue` in
/// `LlamaHTTPServer`, so cross-thread access is safe despite the non-Sendable
/// C pointers (OpaquePointer) this class holds.
final class LlamaInference: @unchecked Sendable {

    enum InferenceError: Error, LocalizedError {
        case backendInit
        case modelLoad(String, reason: String?)
        case contextInit
        case tokenize
        case decode
        case insufficientMemory(String)
        /// The prompt leaves no room for a usable response (see
        /// `ContextHeadroom`); carries an actionable message for the client.
        case contextTooFull(String)
        /// Generation was aborted because the server is shutting down. Not a
        /// failure: callers should finish the response without an error.
        case cancelled

        var errorDescription: String? {
            switch self {
            case .backendInit:           return "Failed to initialize llama backend."
            case .modelLoad(let p, let reason):
                let name = (p as NSString).lastPathComponent
                if let reason, !reason.isEmpty {
                    return "Failed to load model \(name): \(reason)"
                }
                return "Failed to load model \(name). llama.cpp returned no reason; see the server log."
            case .contextInit:           return "Failed to create llama context."
            case .tokenize:              return "Failed to tokenize input."
            case .decode:                return "llama_decode failed: the Metal backend hit a GPU error and the engine context was reset. Retry the request."
            case .insufficientMemory(let m): return m
            case .contextTooFull(let m):    return m
            case .cancelled:                return "Generation was cancelled because the server is stopping."
            }
        }
    }

    private let model: OpaquePointer
    private var context: OpaquePointer
    private let vocab: OpaquePointer
    private let threadCount: Int32

    /// The MTP "draft" context (ctx_dft). Created alongside the main "target"
    /// context (ctx_tgt = `context`) only when MTP is enabled. It shares the same
    /// model and is linked to the target via `ctx_other`, running the MTP graph
    /// (LLAMA_CONTEXT_TYPE_MTP) to speculatively draft the next token. nil when
    /// MTP is off. Freed in `unload()` / recreated in `recreateContext()`.
    private var mtpContext: OpaquePointer?

    /// Whether two-context speculative MTP is active for this instance. Set once
    /// in init (and mirrored in recreateContext). When true the generation loop
    /// uses the speculative draft/verify path; when false the plain single-token
    /// path. Distinct from `useMtp` (the user request) because MTP may fail to
    /// initialize (e.g. draft context creation fails) and gracefully fall back.
    private var mtpEnabled = false

    /// The exact token IDs resident in the draft sequence (the prompt plus the
    /// generated rows it kept, which mirror the target's published prefix).
    /// Lets the next prompt trim the draft to the shared prefix instead of
    /// leaving it without the reused rows. Empty when the draft holds no
    /// contiguous state that can be trusted.
    private var draftResidentTokens: [llama_token] = []

    /// Target hidden state h_{end-1} at each prompt-decode boundary `end` of
    /// that same prompt. When the next prompt keeps the draft prefix
    /// [0, end), the first newly mirrored row (position `end`) pairs with
    /// h_{end-1} from here instead of zeros. The hybrid snapshot boundary
    /// (stableLen) is always one of these ends.
    private var draftPromptBoundaryH: [Int: [Float]] = [:]

    /// Width of one MTP hidden-state row: `llama_model_n_embd_out`, the stride
    /// of the target's nextn buffer and of the draft batch's embd rows. Equals
    /// n_embd on dense models but is hc_mult × n_embd on hyper-connection
    /// models (qwen4exp); using n_embd there overran the draft batch (SIGBUS).
    private var nEmbd = 0

    /// Max speculative draft depth per round. The round machinery is
    /// depth-N capable (chained drafts, N-row verify, catch-up); the
    /// configured depth is 2 (raised from 1 on 2026-10-19). Paired re-test
    /// 2026-10-20 (single build, temperature 0, fresh prompt per case):
    /// +1.6-4.8% generation at 48-14k prompt tokens, -2.5% at 21k (within
    /// run-to-run noise). The second link is accepted in ~35-43% of rounds,
    /// so a round emits ~20% more tokens for ~19% more wall (a chained draft
    /// plus a third verify row). The earlier depth-2 run's ~9-13% slowdown
    /// was a cross-build comparison that billed GPU waits to "sample"; the
    /// phases are now split (MtpPhaseStats draft-gpu / verify-gpu). The target
    /// rollback distance is covered by the recurrent-state ring (`n_rs_seq`,
    /// derived from this value), so rejected drafts roll back with a cheap
    /// `seq_rm` (the upstream "RS" path) rather than a full-state checkpoint
    /// restore. Measure with the method in `docs/PERFORMANCE.md`.
    private let mtpMaxDraft = 2

    /// Per-round draft depth in `1...mtpMaxDraft`, chosen online from the
    /// measured round cost and acceptance (`MtpDepthController`). Kept across
    /// requests so a turn starts from the previous turn's estimates.
    private lazy var mtpDepthController = MtpDepthController(maxDepth: mtpMaxDraft)
    /// Whether to use Multi-Token Prediction (MTP). When enabled the model
    /// predicts multiple future tokens per forward pass, which can increase
    /// throughput on supported models.
    private let useMtp: Bool

    /// Engine-configuration identity for the persisted prompt-state snapshot.
    /// Uses `EngineConfigSpec.promptSnapshotKey` (model file name, not the
    /// sandbox-absolute path) so a same-config reload on a relaunch finds the
    /// snapshot even if iOS moved the app data container.
    private let promptSnapshotKey: String
    /// Explicitly saved state (the UI Save State button) always lives on disk
    /// under this separate key and is only loaded by the explicit Load action.
    /// It never shares metadata with automatic snapshots.
    private let manualSnapshotKey: String
    /// Whether automatic snapshot save/restore uses RAM instead of disk. User
    /// saves are always disk-backed regardless of this setting.
    private let inMemorySnapshot: Bool
    /// Previous builds keyed snapshots by the absolute model path. Kept only
    /// to migrate an existing snapshot once after an upgrade; new saves always
    /// use `promptSnapshotKey`.
    private let legacyPromptSnapshotKey: String

    /// How many MTP heads to use (n_outputs_max). Only meaningful when useMtp is
    /// true. 0 means "let llama.cpp pick" (defaults to the model's MTP head count).
    private let mtpHeads: Int

    /// Computed number of MTP output slots (main head + MTP heads) derived from
    /// the model's GGUF metadata or, as a fallback, the user-provided mtpHeads.
    /// Always 1 when useMtp is false.
    private let mtpOutputCount: Int

    /// Whether this model's KV cache supports partial suffix removal
    /// (`llama_memory_seq_rm`). Hybrid attention/SSM and recurrent models keep a
    /// recurrent state that cannot be partially trimmed, so seq_rm always fails
    /// for them — we must clear the whole cache instead of attempting (and
    /// logging a warning for) a removal that can never succeed.
    private var supportsPartialCacheReuse = true

    /// True when the model is hybrid (recurrent + attention layers) and its
    /// attention layers are full (model `n_swa == 0`). In that case the hybrid
    /// memory's `seq_pos_min` is the recurrent tail — `posMin > 0` is normal,
    /// not proof of an evicted prefix — and the attention rows from 0 cannot be
    /// evicted within the context. The publish and live-reuse guards then check
    /// only the end bound. Hybrid models with a sliding window keep the strict
    /// guard (`MtpKVPlan.boundsMatch`, `ReuseSurvival.liveHybridReuseLen`).
    private var hybridFullAttention = false

    /// The model's GGUF chat template (raw Jinja), set once after load. The
    /// server reads it to pick the tool wire-format (`ToolWireFormat.detect`)
    /// so it can emulate the template's `tools` branch.
    private(set) var chatTemplateString: String?

    /// The effective context size actually used (may be smaller than requested
    /// after clamping to the device's memory budget and the model's train window).
    let contextSize: Int

    /// The KV-cache element type actually in use. The user's selection is
    /// honored only when the model's head dims admit quantization
    /// (`KVCacheSpec.supports`); otherwise this is `.f16` — see init.
    private let kvCacheType: KVCacheType

    /// Whether YaRN long-context scaling is active. When true the n_ctx_train
    /// clamp is lifted and rope params are applied to EVERY context this
    /// instance creates (target, MTP draft, recreate).
    private let yarnLongContext: Bool

    /// True when the model is larger than physical RAM and its routed experts
    /// are read on demand through the mapping (the fork's expert stream).
    private(set) var expertStreaming = false

    /// Expert slots per MoE layer (`expert_cache_slots`), 0 when off. Sized by
    /// `ExpertStreamSpec` from the KV budget the context plan already granted.
    private(set) var expertCacheSlots = 0

    /// Device expert cache bytes (`moe_cache_size`), 0 when off. This is the
    /// Metal transport for a streamed MoE: the fork's `llama_moe_cache` keeps
    /// the selected expert slices in a device bank and reads a miss from the
    /// mapping, so the expert matmuls run on the GPU instead of the CPU. It
    /// replaces the CPU slot cache on the same budget; both must never run at
    /// once. Opt-in until the iOS path has been measured on a device.
    private(set) var expertCacheBytes = 0

    /// Draft context's expert cache, sized with the target cache by
    /// `ExpertStreamSpec.planMTP` when MTP is on. The draft context runs only
    /// its nextn layer(s), so this is a separate tiny group (~1.77 MB/slot),
    /// on the same transport as the target: either CPU slots here or a device
    /// bank in `draftExpertCacheBytes`, never both. Prefetch stays off: one
    /// nextn layer has no successor to read ahead. Preserved across
    /// `recreateContext()` by `setupDraftContext`.
    private var draftExpertCacheSlots = 0
    private var draftExpertCacheBytes = 0

    /// Whether the expert cache prefetches layer l+1 while layer l computes.
    private var expertPrefetch = false

    /// Resolved per-layer read-ahead cap (`ExpertStreamSpec.resolvedPrefetchCap`)
    /// passed to the fork; reused by `recreateContext()`.
    private var expertPrefetchCap = 0

    /// Directory the target context's MoE routing traces go to, nil when
    /// tracing is off (`MoeTraceSpec`). Each creation writes its own file.
    private var moeTraceDirectory: URL?
    private var moeTraceSession = ""
    private var moeTraceIndex = 0

    /// Runs `body` with `LLAMA_MOE_CACHE_TRACE` set to trace file `index` when
    /// `directory` is set, and always unset afterwards so the draft and
    /// pre-warm contexts never open (and truncate) a trace. Static because
    /// `init` calls it before `self` is fully initialized.
    private static func withMoeTrace<T>(directory: URL?, session: String, index: Int, _ body: () -> T) -> T {
        guard let directory else { return body() }
        let url = directory.appendingPathComponent(MoeTraceSpec.fileName(session: session, index: index))
        setenv(MoeTraceSpec.environmentKey, url.path, 1)
        defer { unsetenv(MoeTraceSpec.environmentKey) }
        FileLogger.shared.info("MoE routing trace: \(url.lastPathComponent)")
        return body()
    }

    /// Logical max tokens per llama_decode call. A single decode must NOT exceed
    /// this or llama.cpp aborts (ggml_abort) — the prompt is decoded in chunks.
    let batchSize: Int

    /// Logical max tokens per draft-context llama_decode. Deliberately much
    /// smaller than the target's `batchSize`: the draft's compute workspace is
    /// dominated by the attention mask over the full context, which scales with
    /// n_ubatch, not by its one-layer MTP weights. The prompt mirror splits the
    /// target's chunk into pieces of this size (see `mirrorPromptChunkIntoDraft`
    /// and `MtpSpec.mirrorChunks`). Draft generation itself only decodes
    /// `mtpMaxDraft` rows, so it is unaffected.
    let draftBatchSize: Int

    let modelName: String

    /// Which cap decided the effective context, when it came out below the
    /// request. The UI reports this instead of guessing "device memory": a
    /// window cap and a memory cap are different problems with different
    /// remedies, and the field default (262,144) used to make every start print
    /// a memory message for what was really the hard 131,072 ceiling.
    private(set) var contextClamp: KVCacheSpec.ContextClamp = .notReduced

    // MARK: - Lifecycle

    /// First GGUF metadata value whose key ends with `suffix` (e.g.
    /// ".attention.key_length" → "qwen3.attention.key_length"). Keys are
    /// arch-prefixed, so a suffix match avoids hardcoding arch names.
    private static func ggufMetaValue(_ model: OpaquePointer, suffix: String) -> String? {
        let count = Int(llama_model_meta_count(model))
        for i in 0..<count {
            var keyBuf = [CChar](repeating: 0, count: 256)
            guard llama_model_meta_key_by_index(model, Int32(i), &keyBuf, keyBuf.count) > 0 else { continue }
            guard String(cString: keyBuf).hasSuffix(suffix) else { continue }
            var valBuf = [CChar](repeating: 0, count: 32)
            guard llama_model_meta_val_str_by_index(model, Int32(i), &valBuf, valBuf.count) > 0 else { return nil }
            return String(cString: valBuf)
        }
        return nil
    }

    /// Exact-key metadata lookup (the arch string, which has no shared suffix).
    private static func ggufMeta(_ model: OpaquePointer, key: String) -> String? {
        var buf = [CChar](repeating: 0, count: 64)
        guard llama_model_meta_val_str(model, key, &buf, buf.count) > 0 else { return nil }
        return String(cString: buf)
    }

    /// Total bytes of the shard set that starts at `path`.
    ///
    /// The selected file can be a metadata-only shard (Qwen4's shard 1 is), so
    /// its own size cannot be used for admission. Every sibling with the same
    /// prefix and shard count is summed; a missing shard is counted and logged
    /// because llama.cpp will refuse the load until the set is complete.
    private static func modelSetSize(path: String) -> (bytes: Int, present: Int, expected: Int) {
        let url = URL(fileURLWithPath: path)
        let own = (try? FileManager.default.attributesOfItem(atPath: path))
            .flatMap { ($0[.size] as? NSNumber)?.intValue } ?? 0
        guard let shard = GGUFShardSpec.parse(fileName: url.lastPathComponent) else {
            return (own, 1, 1)
        }
        var total = 0
        var present = 0
        for name in GGUFShardSpec.shardNames(shard) {
            let sibling = url.deletingLastPathComponent().appendingPathComponent(name).path
            if let size = (try? FileManager.default.attributesOfItem(atPath: sibling))
                .flatMap({ ($0[.size] as? NSNumber)?.intValue }) {
                total += size
                present += 1
            }
        }
        return (total > 0 ? total : own, present, shard.count)
    }

    /// Metadata-only load (`no_alloc`): the model's total size across shards and
    private static func probeModel(path: String, useMtp: Bool) -> (bytes: Int, experts: Int, arch: String?)? {
        var params = llama_model_default_params()
        params.no_alloc = true
        params.load_mtp = useMtp
        // no_alloc is the memory-fit pass: the loader asserts that a mapped
        // context is never combined with no_alloc ("GGML_ASSERT(!ml.no_alloc)"
        // when a host-pointer buffer would wrap the mapping), so the probe must
        // not map. It still reads every shard's metadata and tensor table.
        params.load_mode = LLAMA_LOAD_MODE_NONE
        guard let model = llama_model_load_from_file(path, params) else { return nil }
        defer { llama_model_free(model) }
        return (Int(llama_model_size(model)),
                Int(ggufMetaValue(model, suffix: ".expert_count") ?? "") ?? 0,
                ggufMeta(model, key: "general.architecture"))
    }

    /// Load the model, optionally pinning MoE expert tensors to the CPU.
    ///
    /// The fork's streamed path keeps `*_exps` as host weights and reads them
    /// through the mapping; that is also its `--cpu-moe` setup. Without the
    /// override, `n_gpu_layers = 999` allocates GPU buffers for the whole expert
    /// set. The pattern is the fork's own `LLM_FFN_EXPS_REGEX` (regex_search, so
    /// it matches `blk.N.ffn_{gate,up,down,gate_up}_exps.weight`).
    private static func loadModel(_ path: String, params: llama_model_params,
                                  cpuOnlyExperts: Bool) -> OpaquePointer? {
        guard cpuOnlyExperts else { return llama_model_load_from_file(path, params) }
        var withOverrides = params
        // strdup keeps the pattern alive for the whole load; the loader compiles
        // it to a regex per tensor and does not retain the pointer afterwards.
        let pattern = strdup(ExpertStreamSpec.expertTensorPattern)
        defer { free(pattern) }
        var overrides = [
            llama_model_tensor_buft_override(pattern: pattern.map { UnsafePointer($0) },
                                             buft: ggml_backend_cpu_buffer_type()),
            llama_model_tensor_buft_override(pattern: nil, buft: nil)
        ]
        return overrides.withUnsafeMutableBufferPointer { buffer in
            withOverrides.tensor_buft_overrides = buffer.baseAddress.map { UnsafePointer($0) }
            return llama_model_load_from_file(path, withOverrides)
        }
    }

    init(modelPath: String, contextSize requestedContext: Int = 131072, threads: Int32 = 0, useMtp: Bool = false, mtpHeads: Int = 0, kvCacheType requestedKVCacheType: KVCacheType = .f16, yarnLongContext requestedYarnLongContext: Bool = false, deviceExpertCache: Bool = false, useExpertPrefetch: Bool = true, expertPrefetchCap requestedPrefetchCap: Int = ExpertStreamSpec.prefetchCap, fullExpertBank: Bool = false, largePrefillBatch: Bool = false, inMemorySnapshot: Bool = false, moeTraceDirectory: URL? = nil) throws {
        self.useMtp = useMtp
        self.mtpHeads = mtpHeads
        self.inMemorySnapshot = inMemorySnapshot
        let snapshotKey = EngineConfigSpec.promptSnapshotKey(
            modelName: (modelPath as NSString).lastPathComponent,
            contextSize: requestedContext,
            kvCacheType: requestedKVCacheType.rawValue,
            yarnLongContext: requestedYarnLongContext, useMtp: useMtp,
            deviceExpertCache: deviceExpertCache,
            expertPrefetch: useExpertPrefetch,
            fullExpertBank: fullExpertBank,
            largePrefillBatch: largePrefillBatch)
        self.promptSnapshotKey = snapshotKey
        self.manualSnapshotKey = EngineConfigSpec.manualSnapshotKey(snapshotKey)
        self.legacyPromptSnapshotKey = EngineConfigSpec.cacheKey(
            modelPath: modelPath,
            contextSize: requestedContext,
            kvCacheType: requestedKVCacheType.rawValue,
            yarnLongContext: requestedYarnLongContext, useMtp: useMtp,
            deviceExpertCache: deviceExpertCache,
            expertPrefetch: useExpertPrefetch,
            fullExpertBank: fullExpertBank,
            largePrefillBatch: largePrefillBatch)
        // Backend init is idempotent across instances within a process. Timed
        // because on a cold app launch this one-time Metal device setup can
        // dominate startup (observed ~6.7s before the first model load).
        let backendInitStart = Date()
        llama_backend_init()
        let backendInitSeconds = Date().timeIntervalSince(backendInitStart)

        // Route llama.cpp's own internal log (including the real reason a
        // `llama_decode` fails) into our file log. Without this we only see the
        // non-zero return code, never the native explanation. The closure
        // captures nothing (FileLogger.shared is a global), so it converts to a
        // C function pointer. Routed at debug level since model load is verbose.
        llama_log_set({ _, text, _ in
            guard let text else { return }
            let msg = String(cString: text).trimmingCharacters(in: .whitespacesAndNewlines)
            guard !msg.isEmpty else { return }
            // Keep a short tail of native lines: this is the only record of *why*
            // a decode failed, and recoverFromDecodeFailure dumps it at error level.
            LlamaInference.nativeLogRing.withLock { (lines: inout [String]) in
                NativeLogRing.append(msg, to: &lines)
            }
            FileLogger.shared.debug("[llama] \(msg)")
        }, nil)

        // A split model is listed shard by shard, but llama.cpp starts a split
        // set only from its first shard (`split.no == 0`) and discovers the
        // rest from that shard's name. Without this, selecting shard 2/3 fails
        // the load and used to be reported as an unsupported architecture.
        let loadPath = GGUFShardSpec.loadPath(for: modelPath)
        if loadPath != modelPath {
            FileLogger.shared.info(
                "selected shard '\((modelPath as NSString).lastPathComponent)' is not the first split; loading the set from '\((loadPath as NSString).lastPathComponent)'")
        }
        self.modelName = (loadPath as NSString).lastPathComponent

        // A split GGUF is only recognisable from its file name: llama.cpp derives
        // every sibling shard from `<name>-00001-of-000NN.gguf`. A renamed shard
        // (or a lone, metadata-only first shard) would fail inside the loader
        // with "invalid split file name", which does not say that the other
        // shards are missing. The header carries the count, so name the problem
        // before the 33 GB set is touched. A canonical shard name needs no read.
        if GGUFShardSpec.parse(fileName: (loadPath as NSString).lastPathComponent) == nil,
           let split = GGUFHeader.split(path: loadPath),
           let reason = GGUFShardSpec.splitLoadReason(
               fileName: (loadPath as NSString).lastPathComponent, split: split) {
            FileLogger.shared.warn("cannot load split model '\(self.modelName)': \(reason)")
            throw InferenceError.modelLoad(loadPath, reason: reason)
        }

        // Memory budget. iOS jetsam-kills (SIGKILL — uncatchable) apps at a
        // per-process limit well below total RAM, and that limit is Apple's
        // per-device constant, *not* a fraction of RAM: on iPhone 17 Pro Max
        // (12GB) it is exactly 6GiB (6,442,450,944B) and the
        // increased-memory-limit entitlement only unlocks it (xnu
        // `memorystatus_get_default_task_active_limit` takes the MAX of the base
        // limit and the device-tree `entitled_max_task_pmem`). So we fail
        // *gracefully* with a message instead of letting a too-big load/KV-cache
        // get us SIGKILLed with no log.
        //
        // The budget is the device's own measured ceiling minus transient
        // headroom (see MemoryBudget) — no assumed fraction of RAM may override
        // a successful measurement. While the tier is unchanged the ceiling is
        // a constant of the launch: measured 2026-10-18, one launch gave 6.35GB
        // available + a 90.2MB footprint at init and 6.29GB available + a
        // 153.8MB footprint after the model loaded — each sum is exactly
        // 6,442,450,944B. iOS 27 can raise that tier once, to 8GiB, when Game
        // Mode activates; the post-load sample below waits for the new plateau
        // and `settledCeiling` accepts only a corroborated rise. A single bad
        // reading still cannot plan memory the kernel will not grant. The
        // pre-check can only use the reading that exists before memory is
        // committed.
        let totalRAM = Int(ProcessInfo.processInfo.physicalMemory)
        var readings = [MemoryBudget.Reading("at init",
                                             available: ProcessMemory.availableBytes(),
                                             footprint: ProcessMemory.footprintBytes())]
        let initCeiling = MemoryBudget.ceiling(physicalRAM: totalRAM, readings: readings)
        let initBudget = MemoryBudget.budgetBytes(physicalRAM: totalRAM, ceiling: initCeiling.bytes)
        // Conservative headroom only for the model-load pre-check. The context
        // itself is planned against the measured scheduler compute reserve in
        // `KVCacheSpec.contextPlan`; the model file is mostly file-backed and
        // must not be charged twice there.
        let preLoadReserve = 320 * 1024 * 1024

        // Derivation logged BEFORE the pre-check so a refusal always leaves the
        // numbers on disk: every reading's raw inputs, the ceiling it derives
        // and which reading won, all in bytes. A change in any input —
        // toolchain, entitlement, a still-resident previous engine — stays
        // diagnosable from this one line. Logged again after the load with both
        // readings; the later line's ceiling is what the KV budget is sized
        // against.
        FileLogger.shared.info(MemoryBudget.logLine(budget: initBudget, ceiling: initCeiling,
                                                    readings: readings, physicalRAM: totalRAM))

        // A ceiling below half of physical is the signature of a *missing*
        // entitlement, so it is flagged here and probed below: the probe names
        // the kernel's base limit and this process's effective entitlement, so a
        // small budget always says *which* of the two causes it was.
        if initCeiling.usedFallback {
            FileLogger.shared.warn(
                "os_proc_available_memory() unreadable (\(readings[0].available)B); " +
                "assuming half of physical (\(initCeiling.bytes)B). The " +
                "\(initBudget)B budget is a fallback, not a measurement.")
        } else if initCeiling.bytes < totalRAM / 2 {
            FileLogger.shared.warn(
                "increased-memory-limit entitlement appears MISSING: measured ceiling " +
                "\(initCeiling.bytes)B is below half of physical \(totalRAM)B. " +
                "Re-sign with iLoader 2.4.1+ (Import IPA), AltStore 2.3+ " +
                "(AltSign >= b2c8861793) or Xcode Personal Team.")
        }

        // The read-only probe that separates the two causes, in one greppable
        // line: the device's base per-process limit (`kern.max_task_pmem`) and
        // whether the running (re-signed) binary actually carries the
        // entitlement. Equal numbers mean the entitlement is decorative on this
        // device because the base tier already IS the entitled tier.
        FileLogger.shared.info(MemoryLimitProbe.line(
            baseLimitMB: MemoryLimitProbe.baseLimitMB(),
            ceilingBytes: initCeiling.bytes,
            entitlement: MemoryLimitProbe.entitlementPresent()))

        // Pre-check the model file size before attempting a load that could
        // OOM-kill the whole app. Deliberately the *conservative* (pre-load)
        // reading: the ceiling rises once the model is in, so a model this
        // rejects might have fit — but nothing can tell "rejected early" from
        // "killed" after the fact, so the check errs toward refusing.
        //
        // The file is memory-mapped, not read into the process: the measured
        // 2.78GB load moved `phys_footprint` by only 63.6MB (docs/MEMORY.md),
        // so the per-process budget only bounds a *resident* load. Comparing
        // the whole file against that budget rejected 5GB GGUFs that mmap can
        // page through fine. An over-budget file is pinned to mmap below so the
        // loader cannot silently fall back to a resident read of that size; the
        // post-load check is the one that decides whether the *model* (all
        // shards, not this file) fits.
        let modelSet = Self.modelSetSize(path: loadPath)
        let modelFileBytes = modelSet.bytes
        if modelSet.expected > 1 {
            let f = ByteCountFormatter.string(fromByteCount: Int64(modelSet.bytes), countStyle: .file)
            if modelSet.present < modelSet.expected {
                FileLogger.shared.warn(
                    "sharded model: only \(modelSet.present) of \(modelSet.expected) shard files are present (\(f)); the load will fail until all are downloaded")
            } else {
                FileLogger.shared.info(
                    "sharded model: \(modelSet.expected) shard files, \(f) total")
            }
        }
        let admission = MemoryBudget.modelAdmission(
            fileBytes: modelFileBytes,
            processBudget: initBudget,
            physicalRAM: totalRAM,
            reserve: preLoadReserve,
            mmap: true)
        if admission == .tooLarge {
            let f = ByteCountFormatter.string(fromByteCount: Int64(modelFileBytes), countStyle: .file)
            throw InferenceError.insufficientMemory(
                "Model is \(f) but memory-mapping is unavailable and it does not fit the per-process budget. Try a smaller model.")
        }
        if admission == .mmapBacked {
            let f = ByteCountFormatter.string(fromByteCount: Int64(modelFileBytes), countStyle: .file)
            let b = ByteCountFormatter.string(fromByteCount: Int64(initBudget), countStyle: .file)
            FileLogger.shared.info(
                "model file \(f) exceeds the \(b) per-process budget as resident memory; loading it by mmap (file-backed pages are not charged to the process)")
        }
        if admission == .streamed {
            let f = ByteCountFormatter.string(fromByteCount: Int64(modelFileBytes), countStyle: .file)
            let ph = ByteCountFormatter.string(fromByteCount: Int64(totalRAM), countStyle: .file)
            FileLogger.shared.info(
                "model file \(f) exceeds physical RAM \(ph); attempting a memory-mapped load and requiring MoE expert streaming")
        }

        var modelParams = llama_model_default_params()
        // Offload everything to Metal GPU when available.
        modelParams.n_gpu_layers = 999
        if admission != .resident {
            // File > per-process budget: only a mapping avoids a resident read
            // that the kernel would SIGKILL mid-load. Pin the mode rather than
            // trusting AUTO to resolve to mmap; if the backend cannot map it,
            // `llama_model_load_from_file` returns NULL, which is recoverable.
            modelParams.load_mode = LLAMA_LOAD_MODE_MMAP
        }

        // A sharded MoE can have a first shard that fits physical RAM while the
        // whole model does not, so the shard's own size cannot decide whether
        // the experts must stay host-side. Probe the metadata first, then pin
        // `*_exps` to the CPU when the model will not fit — the expert set is
        // far too large to allocate as a GPU buffer and reclaim later.
        var cpuOnlyExperts = false
        if admission != .resident {
            if let probe = Self.probeModel(path: loadPath, useMtp: useMtp) {
                cpuOnlyExperts = ExpertStreamSpec.pinsExpertsToCPU(modelBytes: probe.bytes,
                                                                   physicalRAM: totalRAM)
                let f = ByteCountFormatter.string(fromByteCount: Int64(probe.bytes), countStyle: .file)
                FileLogger.shared.info(
                    "model probe: \(f) across all shards, \(probe.experts) experts/layer, arch \(probe.arch ?? "?")")
            } else {
                // No metadata verdict. The file is over the process budget and
                // may be one shard of a larger MoE, so keep experts host-side;
                // for a dense model the override matches no tensor.
                cpuOnlyExperts = true
                FileLogger.shared.warn(
                    "model probe (no_alloc) failed; keeping MoE expert weights on the CPU")
            }
        }
        if cpuOnlyExperts {
            // The fork measured with `-nr`: without this, CPU_REPACK copies the
            // expert set into RAM (about 17GB for Qwen4) instead of leaving it
            // mapped, which is exactly the memory the stream avoids.
            modelParams.use_extra_bufts = false
            FileLogger.shared.info(
                "MoE experts pinned to the CPU (host-mapped) so streamed expert weights stay out of GPU buffers; weight repacking off")
        }
        // llama.cpp b11557 defaults load_mtp=false and skips the NextN/MTP
        // tensors at load (TENSOR_SKIP); building an MTP draft context on a
        // model loaded without them aborts in graph_mtp ("MTP block missing
        // nextn.eh_proj"). Set it explicitly from the request — with MTP off
        // this now also skips the nextn weights (lower RSS than b9553, which
        // always loaded them).
        modelParams.load_mtp = useMtp

        // Durable breadcrumb flushed to disk: if llama.cpp hard-aborts
        // (GGML_ABORT/SIGABRT) on an unsupported architecture or OOMs during
        // load, this line survives the crash in llamaserver.log — so a crash is
        // never "without any log", and it's readable on-device (no Mac needed).
        FileLogger.shared.info("loading model '\(self.modelName)' (requested ctx \(requestedContext), budget \(initBudget / (1024 * 1024)) MB)")

        // Start the native tail at this load: a NULL is explained by this
        // load's own error line, not by an earlier request's last message.
        Self.nativeLogRing.withLock { (lines: inout [String]) in lines.removeAll() }

        let modelLoadStart = Date()
        guard let loadedModel = Self.loadModel(loadPath, params: modelParams,
                                               cpuOnlyExperts: cpuOnlyExperts) else {
            let reason = Self.nativeLogRing.withLock { (lines: inout [String]) -> String? in
                lines.last
            }
            for line in NativeLogRing.dump(Self.nativeLogRing.withLock { (lines: inout [String]) -> [String] in
                lines
            }) {
                FileLogger.shared.error(line)
            }
            FileLogger.shared.error("model load returned NULL for '\(self.modelName)'")
            throw InferenceError.modelLoad(loadPath, reason: reason)
        }
        let modelLoadSeconds = Date().timeIntervalSince(modelLoadStart)
        FileLogger.shared.info("model loaded OK: '\(self.modelName)'")
        self.model = loadedModel
        // The model's own Jinja chat template decides the tool wire-format
        // (see `ToolWireFormat.detect`). Read it once here so the server can
        // emulate its `tools` branch instead of guessing.
        if let tmpl = llama_model_chat_template(loadedModel, nil) {
            self.chatTemplateString = String(cString: tmpl)
            FileLogger.shared.debug("chat template loaded (\(self.chatTemplateString?.count ?? 0) chars), tool format=\(ToolWireFormat.detect(template: self.chatTemplateString))")
        }

        guard let loadedVocab = llama_model_get_vocab(loadedModel) else {
            llama_model_free(loadedModel)
            throw InferenceError.contextInit
        }
        self.vocab = loadedVocab

        // Second memory snapshot, now that the model's pages are committed.
        // The model load is also the window in which iOS 27's Game Mode can
        // raise the per-process tier from 6GiB to 8GiB (it activates a few
        // seconds after a Game-Mode-capable app is foregrounded). Sample until
        // the ceiling holds still, then accept only a corroborated plateau: the
        // one legitimate rise is allowed, while a single high reading still
        // loses to the conservative rule (the 9.17GB `available + rss`
        // regression). The pre-load reading stays in the array so the log shows
        // both states and the weight of evidence.
        let settleStart = Date()
        let settled = ProcessMemory.settleCeiling(physicalRAM: totalRAM,
                                                  label: "after model load")
        let settleSeconds = Date().timeIntervalSince(settleStart)
        readings.append(contentsOf: settled.readings)
        let ceiling = MemoryBudget.settledCeiling(physicalRAM: totalRAM,
                                                  readings: readings,
                                                  stableSamples: settled.stableSamples)
        let budget = MemoryBudget.budgetBytes(physicalRAM: totalRAM, ceiling: ceiling.bytes)
        FileLogger.shared.info(MemoryBudget.logLine(budget: budget, ceiling: ceiling,
                                                    readings: readings, physicalRAM: totalRAM))
        // Re-log the probe with the final ceiling: the init line above may
        // legitimately show the pre-Game-Mode 6GiB tier, and a reader must be
        // able to see which ceiling the context was actually planned against.
        FileLogger.shared.info(MemoryLimitProbe.line(
            baseLimitMB: MemoryLimitProbe.baseLimitMB(),
            ceilingBytes: ceiling.bytes,
            entitlement: MemoryLimitProbe.entitlementPresent()))
        if ceiling.usedFallback {
            FileLogger.shared.warn(
                "memory ceiling fell back to half of physical (\(ceiling.bytes)B) — " +
                "every sample failed")
        }

        // Clamp the context size to (a) the model's trained window, (b) a hard
        // ceiling, and (c) what the KV cache can fit in the memory budget.
        // Without this, a large value allocates a multi-GB KV cache and the app
        // is instantly OOM-killed; (c) is the real per-device guard — it logs a
        // reduction (or refuses gracefully) based on the live memory budget.
        let nLayer    = Int(llama_model_n_layer(loadedModel))
        let nHead     = max(1, Int(llama_model_n_head(loadedModel)))
        let nHeadKV   = max(1, Int(llama_model_n_head_kv(loadedModel)))
        let nEmbd     = Int(llama_model_n_embd(loadedModel))
        let nCtxTrain = Int(llama_model_n_ctx_train(loadedModel))

        // Head dims come from the GGUF's explicit attention.key_length /
        // attention.value_length when present (Qwen3-4B stores 128 while
        // n_embd/n_head is 80), falling back to the derived n_embd/n_head.
        // Deriving alone under-estimates f16 KV cost by 1.6x for such models,
        // letting the clamp approve contexts the device cannot back.
        let headDimDerived = max(1, nEmbd / nHead)
        let headDimK = KVCacheSpec.resolveHeadDim(
            ggufValue: Self.ggufMetaValue(loadedModel, suffix: ".attention.key_length"),
            fallback: headDimDerived)
        let headDimV = KVCacheSpec.resolveHeadDim(
            ggufValue: Self.ggufMetaValue(loadedModel, suffix: ".attention.value_length"),
            fallback: headDimDerived)

        // Hybrid models (SSM + attention, e.g. Qwen3.5) only keep a KV
        // cache on every full_attention_interval-th layer; the recurrent
        // layers' state is fixed-size. Counting all layers over-estimates
        // KV cost by the interval factor and clamps away contexts the
        // device can actually hold (observed: 83,968 instead of 131,072).
        let fullAttnInterval = Self.ggufMetaValue(
            loadedModel, suffix: ".full_attention_interval")
        let kvLayers = KVCacheSpec.kvLayerCount(
            nLayer: nLayer, fullAttentionInterval: fullAttnInterval)

        // KV element type: honor the selection only when the model's head dims
        // pass llama.cpp's quantization check (head_dim % 32 == 0), else fall
        // back to f16 so context creation cannot fail on a type rule.
        let (resolvedKV, kvFellBack) = KVCacheSpec.resolveCacheType(
            selected: requestedKVCacheType, headDimK: headDimK, headDimV: headDimV)
        self.kvCacheType = resolvedKV
        self.yarnLongContext = requestedYarnLongContext
        if kvFellBack {
            FileLogger.shared.warn(
                "KV cache type \(requestedKVCacheType.rawValue) unsupported (head_dim K=\(headDimK) V=\(headDimV), need %32==0) — using f16")
        }

        let kvBytesPerToken = max(1, KVCacheSpec.kvBytesPerToken(
            nLayer: kvLayers, headDimK: headDimK, headDimV: headDimV,
            nHeadKV: nHeadKV, type: resolvedKV))

        // Clamp the context size to (a) the model's trained window — lifted
        // when YaRN long-context is on — (b) the 256..hardMaxContext bounds,
        // and later (c) what the KV caches can fit in the memory budget.
        var effective = KVCacheSpec.contextCap(
            requested: requestedContext, nCtxTrain: nCtxTrain,
            longContext: requestedYarnLongContext)

        // Every context on this model holds its OWN cache, but they are not the
        // same size: the MTP draft context is typed LLAMA_CONTEXT_TYPE_MTP
        // (setupDraftContext), so llama.cpp builds only the model's nextn blocks
        // and commits KV for those alone. Device log 2026-10-18 (build
        // 698dbbf): at 80,128 tokens the target cache was 1,330.25 MiB and the
        // draft's 166.28 MiB — 2,176 B/token, exactly one of the target's eight
        // layers. Charging the draft a second *full* cache clamped a viable
        // 142,336 tokens down to 80,128.
        let draftLayers = KVCacheSpec.draftKVLayers(
            nextnLayers: Int(llama_model_n_layer_nextn(loadedModel)), useMtp: useMtp)
        let draftBytesPerToken = KVCacheSpec.kvBytesPerToken(
            nLayer: draftLayers, headDimK: headDimK, headDimV: headDimV,
            nHeadKV: nHeadKV, type: resolvedKV)
        let chargedBytesPerToken = KVCacheSpec.chargedKvBytesPerToken(
            targetKvBytesPerToken: kvBytesPerToken, draftKvBytesPerToken: draftBytesPerToken)
        // The log must show what the clamp charged, not just the total: e.g.
        // "17408 target + 2176 draft x1 nextn". A number that can't be checked
        // against llama.cpp's own buffer sizes is how the 8x over-charge hid.
        let chargeDesc = draftLayers > 0
            ? "\(kvBytesPerToken) target + \(draftBytesPerToken) draft x\(draftLayers) nextn"
            : "\(kvBytesPerToken)"
        // The context plan subtracts the *measured* scheduler compute at the
        // batch it picks, then divides what remains by the per-token KV charge
        // (target + draft). It tries 1024 first (measured ~29% faster prefill)
        // and falls back to 512 — which leaves ~0.8 GiB more for KV — before it
        // clamps. This is what keeps the measured q8_0+MTP 252,416 OOM below
        // the line while leaving the working q4_0+MTP 262,144 alone.
        let modelBytes = Int(llama_model_size(loadedModel))
        // A model larger than physical RAM cannot be held resident, but a MoE
        // model can still run: its routed experts stay mapped and are read on
        // demand (the fork's expert stream). Detect that here, after the
        // metadata is available — the selected file may be shard 1 of several
        // and its own size says nothing about the total. A dense model this
        // large has no on-demand path, so unload it and refuse cleanly.
        let expertCount = Int(Self.ggufMetaValue(loadedModel, suffix: ".expert_count") ?? "") ?? 0
        let streamExperts = modelBytes > totalRAM && expertCount > 1
        let arch = Self.ggufMeta(loadedModel, key: "general.architecture")
        // A 2,048-token prefill micro-batch only applies to the qwen4exp device
        // cache (the model whose scheduler buffers the 2,048 reserve measures):
        // with CPU slots the micro-batch stays 1, so the larger reserve would
        // be held back for no gain.
        let useLargeBatch = largePrefillBatch && deviceExpertCache
            && streamExperts && arch == "qwen4exp"
        if modelBytes > totalRAM && !streamExperts {
            llama_model_free(loadedModel)
            let f = ByteCountFormatter.string(fromByteCount: Int64(modelBytes), countStyle: .file)
            let ph = ByteCountFormatter.string(fromByteCount: Int64(totalRAM), countStyle: .file)
            throw InferenceError.insufficientMemory(
                "Model is \(f) but this device has \(ph) of physical memory; only a MoE model with on-demand expert streaming can exceed physical RAM. Try a smaller model.")
        }
        if streamExperts {
            FileLogger.shared.info(
                "MoE model (\(expertCount) experts/layer) is larger than physical RAM; experts stay memory-mapped and are read on demand")
        }
        // For streaming, the weights stay file-backed: the process budget backs
        // only KV + compute + the expert cache, so the model is not charged
        // again here. A non-streaming mmap model keeps the existing system
        // wired charge (its Metal pages compete with the KV caches).
        let planModelBytes = streamExperts ? 0 : modelBytes
        // The per-process budget cannot see the model's Metal pages, so the
        // plan applies a second check against the measured system wired
        // ceiling: model + compute + charged KV. Use the smaller KV budget for
        // messages and slack; `computeReserveBytes` alone would quote headroom
        // the machine does not have.
        // In-memory automatic snapshots hold a serialized copy of the target
        // sequence state (~the target KV cache plus the session-anchor share).
        // Charge that per-token reserve so the context plan never spends the
        // same bytes on both the KV cache and the RAM snapshot.
        let snapshotBytesPerToken = inMemorySnapshot
            ? KVCacheSpec.inMemorySnapshotBytesPerToken(targetKvBytesPerToken: kvBytesPerToken)
            : 0
        var plan = KVCacheSpec.contextPlan(
            budgetBytes: budget,
            modelBytes: planModelBytes,
            chargedBytesPerToken: chargedBytesPerToken,
            desiredContext: effective,
            useMtp: useMtp,
            largePrefillBatch: useLargeBatch,
            snapshotBytesPerToken: snapshotBytesPerToken)
        var plannedExpertSlots = 0
        var plannedExpertPrefetch = false
        var plannedExpertPrefetchCap = 0
        var plannedExpertCacheBytes = 0
        var plannedDraftExpertSlots = 0
        var plannedDraftExpertCacheBytes = 0
        // A streamed MoE can spend what the context does not need on expert
        // slots. Size them *after* the context is granted, then hold the cache
        // back from the plan: the context never shrinks to buy cache. Only the
        // architecture with a measured slice size gets a cache; without one the
        // model still runs, just with every active expert read from the mapping.
        if streamExperts, arch == "qwen4exp" {
            let maxSlots = ExpertStreamSpec.slotCap(
                deviceCache: deviceExpertCache,
                fullExpertBank: fullExpertBank,
                expertCount: expertCount)
            let contextBytes = plan.contextSize * (chargedBytesPerToken + snapshotBytesPerToken)
            let cache: ExpertStreamSpec.Plan
            let draftSlots: Int
            let draftBytes: Int
            let reserveBytes: Int
            if useMtp {
                // MTP runs a second context for the nextn layer(s): the target
                // verify batch needs (mtpMaxDraft + 1) * 8 group slices (one
                // planned slot on the shared device bank, 8 per-layer slots on
                // the CPU path at ubatch 1), and the draft needs its own small
                // cache or it re-reads 1.77 MB per active expert from the
                // mapping on every draft step. Both come out of the same
                // leftover KV with one safety margin; planMTP keeps the draft
                // minimum from being consumed by a full-bank target.
                let mtp = ExpertStreamSpec.planMTP(
                    kvBudgetBytes: plan.bindingKvBudgetBytes,
                    contextBytes: contextBytes,
                    maxDraft: mtpMaxDraft,
                    deviceCache: deviceExpertCache,
                    targetMaxSlots: maxSlots,
                    prefetch: useExpertPrefetch)
                cache = mtp.target
                draftSlots = mtp.draftSlots
                draftBytes = mtp.draftCacheBytes
                reserveBytes = mtp.reserveBytes
            } else {
                // MTP off keeps the original single-cache policy unchanged.
                cache = ExpertStreamSpec.plan(
                    kvBudgetBytes: plan.bindingKvBudgetBytes,
                    contextBytes: contextBytes,
                    bytesPerSlot: ExpertStreamSpec.qwen4BytesPerSlot,
                    maxSlots: maxSlots,
                    prefetch: useExpertPrefetch)
                draftSlots = 0
                draftBytes = 0
                reserveBytes = cache.reserveBytes
            }
            if reserveBytes > 0 {
                plan = KVCacheSpec.contextPlan(
                    budgetBytes: budget,
                    modelBytes: planModelBytes,
                    chargedBytesPerToken: chargedBytesPerToken,
                    desiredContext: effective,
                    useMtp: useMtp,
                    extraReserveBytes: reserveBytes,
                    largePrefillBatch: useLargeBatch,
                    snapshotBytesPerToken: snapshotBytesPerToken)
            }
            let draftNote = draftSlots > 0
                ? ", draft \(draftSlots) slots/nextn layer (~\(draftBytes / (1024 * 1024)) MB)"
                : ""
            if cache.slots > 0 {
                if deviceExpertCache {
                    // The same budget, spent on the device bank instead of CPU
                    // slots: the fork's MoE cache uploads the selected experts
                    // to Metal. `moe_cache_size` is the whole bank, so the CPU
                    // slot path stays at zero (llama.cpp prefers the cache and
                    // would otherwise skip `llama_expert_stream` anyway).
                    plannedExpertCacheBytes = cache.cacheBytes
                    plannedExpertPrefetch = cache.prefetch
                    plannedExpertPrefetchCap = ExpertStreamSpec.resolvedPrefetchCap(
                        slots: cache.slots, cap: requestedPrefetchCap, deviceCache: true)
                    FileLogger.shared.info(
                        "expert cache: device (\(cache.cacheBytes / (1024 * 1024)) MB in a Metal bank), prefetch \(cache.prefetch ? "on" : "off") (cap \(plannedExpertPrefetchCap))\(draftNote), holding back \(reserveBytes / (1024 * 1024)) MB")
                } else {
                    plannedExpertSlots = cache.slots
                    plannedExpertPrefetch = cache.prefetch
                    plannedExpertPrefetchCap = ExpertStreamSpec.resolvedPrefetchCap(
                        slots: cache.slots, cap: requestedPrefetchCap)
                    FileLogger.shared.info(
                        "expert cache: \(cache.slots) slots/layer (~\(cache.cacheBytes / (1024 * 1024)) MB), prefetch \(cache.prefetch ? "on" : "off") (cap \(plannedExpertPrefetchCap))\(draftNote), holding back \(reserveBytes / (1024 * 1024)) MB")
                }
            }
            if draftSlots > 0 {
                if deviceExpertCache {
                    // `draftBytes` includes the fork's extra-slice bank
                    // overhead, so its budget split keeps every planned slot.
                    plannedDraftExpertCacheBytes = draftBytes
                } else {
                    plannedDraftExpertSlots = draftSlots
                }
                if cache.slots == 0 {
                    FileLogger.shared.info(
                        "expert cache: target off, draft \(draftSlots) slots/nextn layer (~\(draftBytes / (1024 * 1024)) MB), prefetch off, holding back \(reserveBytes / (1024 * 1024)) MB")
                }
            }
        }
        expertStreaming = streamExperts
        expertCacheSlots = plannedExpertSlots
        expertPrefetch = plannedExpertPrefetch
        expertPrefetchCap = plannedExpertPrefetchCap
        expertCacheBytes = plannedExpertCacheBytes
        // Only a device expert cache writes a routing trace.
        let traceDirectory = plannedExpertCacheBytes > 0 ? moeTraceDirectory : nil
        let traceSession = MoeTraceSpec.session(for: Date())
        self.moeTraceDirectory = traceDirectory
        self.moeTraceSession = traceSession
        self.moeTraceIndex = 1
        draftExpertCacheSlots = plannedDraftExpertSlots
        draftExpertCacheBytes = plannedDraftExpertCacheBytes
        let kvBudget = plan.bindingKvBudgetBytes
        let bindingComputeBytes = plan.systemCap < plan.processCap
            ? plan.systemComputeBytes : plan.computeReserveBytes
        let kvTokenSize = ByteCountFormatter.string(fromByteCount: Int64(chargedBytesPerToken), countStyle: .memory)
        let kvBudgetStr = ByteCountFormatter.string(fromByteCount: Int64(kvBudget), countStyle: .memory)
        let totalChargedBytesPerToken = chargedBytesPerToken + snapshotBytesPerToken
        if kvBudget < totalChargedBytesPerToken * 256 {
            llama_model_free(loadedModel)
            throw InferenceError.insufficientMemory(
                "Not enough memory for \(requestedContext)-token context (KV cache needs ~\(kvTokenSize)/token across every context [\(chargeDesc)]\(inMemorySnapshot ? " plus in-memory snapshot reserve" : ""), only \(kvBudgetStr) available). Close other apps or reduce context size.")
        }
        if plan.systemCap < plan.processCap {
            let wiredStr = ByteCountFormatter.string(fromByteCount: Int64(KVCacheSpec.systemWiredBudgetBytes), countStyle: .memory)
            let modelStr = ByteCountFormatter.string(fromByteCount: Int64(modelBytes), countStyle: .memory)
            let computeStr = ByteCountFormatter.string(fromByteCount: Int64(plan.systemComputeBytes), countStyle: .memory)
            FileLogger.shared.warn("system wired budget \(wiredStr): model \(modelStr) + compute \(computeStr) + KV \(kvBudgetStr) at batch \(plan.batchSize); capping context at \(plan.systemCap) tokens")
        }
        if effective > plan.contextSize {
            FileLogger.shared.warn("requested ctx \(effective) exceeds memory budget (\(kvBudgetStr) KV + \(bindingComputeBytes / (1024 * 1024)) MB compute at batch \(plan.batchSize), \(chargedBytesPerToken) B/token charged [\(chargeDesc)]); reducing to \(plan.contextSize)")
        }
        // Classify the reduction *before* applying the memory clamp: `effective`
        // here is already the window/ceiling cap, so the pair (windowCap,
        // memoryCap) identifies which one binds. The UI reports this instead of
        // always blaming device memory. `plan.memoryCap` is the chosen batch's
        // real KV ceiling, which may sit above the window cap (a 1024→512
        // fallback that still backs the whole window is not a memory clamp).
        self.contextClamp = KVCacheSpec.contextClamp(requested: requestedContext,
                                                     windowCap: effective,
                                                     memoryCap: plan.memoryCap)
        effective = plan.contextSize
        self.contextSize = effective

        // Logged after the clamps so the YaRN factor is the one the context is
        // actually built with: the recipe's factor IS the extension ratio over
        // the 32K original window (×4 at 131,072, ×8 at 262,144), not a fixed
        // constant — a fixed ×4 left everything past 131,072 unscaled.
        if resolvedKV != .f16 || requestedYarnLongContext {
            let yarnDesc = requestedYarnLongContext
                ? "on (x\(KVCacheSpec.yarnFactor(forContext: effective)), orig \(KVCacheSpec.yarnOrigCtx))" : "off"
            FileLogger.shared.info(
                "KV cache \(resolvedKV.rawValue) (\(chargedBytesPerToken) B/token charged [\(chargeDesc)]), kv layers \(kvLayers)/\(nLayer), YaRN long-context \(yarnDesc), head_dim K=\(headDimK) V=\(headDimV)")
        }

        // Physical micro-batch (n_ubatch) drives prefill GPU parallelism. The
        // plan already chose it against the measured compute + charged KV; a
        // 1024→512 fallback is what buys q8_0+MTP its extra KV headroom.
        // A >=32k context still needs `prewarmMetal` first: on a fresh launch
        // the Metal backend's async shader-set init can still be running and a
        // large context creation null-derefs in ggml_metal_buffer_is_shared.
        let kvSlack = kvBudget - totalChargedBytesPerToken * effective
        let snapshotReserveAtContext = snapshotBytesPerToken * effective
        let effectiveBatch = min(effective, plan.batchSize)
        let fastPrefill = effectiveBatch >= 1024
        self.batchSize = effectiveBatch
        // The draft only ever decodes one to `mtpMaxDraft` rows outside the
        // prompt mirror. Cap its batch at 64 so its n_ubatch-sized attention
        // mask stays small; the mirror chunks accordingly.
        self.draftBatchSize = min(effectiveBatch, 64)

        var ctxParams = llama_context_default_params()
        ctxParams.n_ctx = UInt32(effective)
        ctxParams.n_batch = UInt32(batchSize)
        // n_ubatch is the physical sub-batch llama.cpp actually decodes on the
        // GPU; match it to our logical batch so a full chunk is prefilled in one
        // pass. n_batch must be >= n_ubatch, which holds since both equal
        // batchSize. CPU slots must use 1; the device cache may keep the batch
        // (it skips a layer that does not fit, see ExpertStreamSpec).
        ctxParams.n_ubatch = UInt32(ExpertStreamSpec.microBatch(
            slots: plannedExpertSlots, deviceCacheBytes: plannedExpertCacheBytes,
            batchSize: batchSize))
        let hwThreads = Int32(ProcessInfo.processInfo.activeProcessorCount)
        let useThreads = threads > 0 ? threads : max(1, hwThreads)
        ctxParams.n_threads = useThreads
        ctxParams.n_threads_batch = useThreads
        self.threadCount = useThreads
        // Sliding-window-attention (SWA) models otherwise keep only a partial KV
        // cache, which makes `llama_memory_seq_rm` fail on any prefix that reaches
        // before the window — defeating all prefix reuse. Keeping the full SWA
        // cache lets seq_rm trim a divergent suffix so the shared prefix is reused.
        // The cost is the full per-token KV our memory budget already assumes.
        ctxParams.swa_full = true
        // Fork expert slot cache. Per-context memory, so `recreateContext()`
        // applies the same values; slots are 0 unless the model is a streamed
        // MoE with a calibrated slice size (see ExpertStreamSpec).
        ctxParams.expert_cache_slots = Int32(plannedExpertSlots)
        ctxParams.expert_prefetch = plannedExpertPrefetch
        ctxParams.expert_prefetch_cap = Int32(plannedExpertPrefetchCap)
        // Device expert cache (fork `llama_moe_cache`). Zero keeps the CPU slot
        // path; a non-zero size moves the same budget into a Metal bank that the
        // expert matmuls read, so the graph stops splitting per layer.
        ctxParams.moe_cache_size = plannedExpertCacheBytes
        ctxParams.moe_cache_cpu_share = 0
        // Read the experts predicted for the next layer while this one computes.
        // The fork queues the reads without blocking and flushes them before the
        // next layer's plan, so a wrong prediction costs a slot, not a stall.
        ctxParams.moe_cache_prefetch = plannedExpertPrefetch
        ctxParams.moe_cache_prefetch_cap = Int32(plannedExpertPrefetchCap)

        // Determine the number of MTP output slots. When mtpHeads is explicitly
        // set (non-zero), honour that. Otherwise query the model's GGUF metadata
        // for nextn_predict_layers (the number of MTP heads) and add 1 for the
        // main head. Falls back to 3 when the metadata is unavailable.
        //
        // NOTE: qwen35 and other MTP models are HYBRID (recurrent + attention).
        // Earlier we disabled MTP for hybrid models because a SINGLE
        // LLAMA_CONTEXT_TYPE_MTP context cannot transfer the recurrent state and
        // produced garbage. The correct design (mirrored from llama.cpp's
        // common_speculative_impl_draft_mtp) uses TWO contexts on one model: a
        // NORMAL "target" context (this `context`) that is the source of truth,
        // and a separate MTP "draft" context (`mtpContext`) linked via ctx_other.
        // So hybrid models ARE supported here — the recurrent rollback on a
        // mispredicted draft is handled by the recurrent-state ring (n_rs_seq).
        let wantMtp = useMtp
        if wantMtp {
            // GGUF-derived slot count: nextn_predict_layers (+1 for the main
            // head). Only scanned when no explicit count was provided; nil
            // keeps MtpSpec's metadata-absent fallback of 3.
            var headsFromGGUF: Int? = nil
            if mtpHeads <= 0 {
                var layers = 0
                var found = false
                let metaCount = Int(llama_model_meta_count(loadedModel))
                for i in 0..<metaCount {
                    var keyBuf = [CChar](repeating: 0, count: 128)
                    guard llama_model_meta_key_by_index(loadedModel, Int32(i), &keyBuf, keyBuf.count) > 0 else { continue }
                    let key = String(cString: keyBuf)
                    guard key.hasSuffix("nextn_predict_layers") || key.hasSuffix("n_predict_layers") else { continue }
                    var valBuf = [CChar](repeating: 0, count: 16)
                    guard llama_model_meta_val_str_by_index(loadedModel, Int32(i), &valBuf, valBuf.count) > 0 else { continue }
                    layers = Int(String(cString: valBuf)) ?? 0
                    found = true
                    break
                }
                headsFromGGUF = found ? layers + 1 : nil
            }
            mtpOutputCount = MtpSpec.resolveOutputSlots(headsFromGGUF: headsFromGGUF,
                                                        explicitHeads: mtpHeads,
                                                        maxDraft: mtpMaxDraft)
        } else {
            mtpOutputCount = 1
        }
        self.nEmbd = Int(llama_model_n_embd_out(loadedModel))
        // The TARGET context stays a NORMAL context. Give it a recurrent-state
        // ring large enough to roll back a mispredicted draft (depth <= mtpMaxDraft)
        // with a cheap `llama_memory_seq_rm` instead of a full-state restore.
        if wantMtp {
            ctxParams.n_rs_seq = UInt32(max(1, mtpMaxDraft))
        }

        Self.applyCacheAndRopeParams(&ctxParams, kvCacheType: kvCacheType, yarnLongContext: yarnLongContext, context: contextSize)

        // Force Metal's async shader-set initialization to completion BEFORE
        // building the large context, whenever the context size is >= 32k
        // (KVCacheSpec.needsMetalPrewarm; such contexts get the 1024
        // micro-batch when KV slack allows). ggml_metal finishes loading its pipelines asynchronously;
        // a >=32k context created on a cold backend hits a null-deref in
        // ggml_metal_buffer_is_shared. A tiny decode waits that out (kernels are
        // size-independent pipeline objects, so what warms here is what the large
        // context needs). Best-effort: failure just means we skip the warmup.
        let ctxCreateStart = Date()
        if KVCacheSpec.needsMetalPrewarm(contextSize: effective) {
            Self.prewarmMetal(model: loadedModel, ctxParams: ctxParams)
        }

        let nSwa = Int(llama_model_n_swa(loadedModel))
        let expertNote = expertCacheBytes > 0
            ? ", device expert cache \(expertCacheBytes / (1024 * 1024)) MB"
            : expertCacheSlots > 0
            ? ", expert slots \(expertCacheSlots)/layer ubatch 1 (prefill is per-token; see ExpertStreamSpec)"
            : ""
        let draftExpertNote = draftExpertCacheBytes > 0
            ? ", device draft expert cache \(draftExpertCacheBytes / (1024 * 1024)) MB"
            : draftExpertCacheSlots > 0
            ? ", draft expert slots \(draftExpertCacheSlots)/nextn layer"
            : ""
        let snapshotNote = inMemorySnapshot
            ? ", in-memory snapshot reserve ~\(snapshotReserveAtContext / (1024 * 1024)) MB"
            : ""
        FileLogger.shared.info("creating context (\(effective) tokens, batch \(batchSize) [fast prefill \(fastPrefill), kv slack \(kvSlack / (1024 * 1024)) MB]\(snapshotNote), swa_window \(nSwa), swa_full on, mtp=\(wantMtp)\(expertNote)\(draftExpertNote)) for '\(self.modelName)'")
        guard let ctx = Self.withMoeTrace(directory: traceDirectory, session: traceSession, index: 0, {
            llama_init_from_model(loadedModel, ctxParams)
        }) else {
            FileLogger.shared.error("context creation returned NULL (ctx=\(effective), batch=\(batchSize))")
            let ctxMem = ByteCountFormatter.string(fromByteCount: Int64(chargedBytesPerToken * effective), countStyle: .memory)
            let compMem = ByteCountFormatter.string(fromByteCount: Int64(bindingComputeBytes), countStyle: .memory)
            let avail = ByteCountFormatter.string(fromByteCount: Int64(kvBudget), countStyle: .memory)
            llama_model_free(loadedModel)
            throw InferenceError.insufficientMemory(
                "Failed to create context: need ~\(ctxMem) KV + ~\(compMem) compute, only \(avail) available. Close other apps or reduce context size.")
        }
        self.context = ctx
        let ctxCreateSeconds = Date().timeIntervalSince(ctxCreateStart)
        // One-time ground-truth diagnostic for the persistent `seq_rm` failure.
        // swa_full proved ineffective (swa_window 0), so log the cache traits that
        // actually decide whether a partial suffix removal is supported.
        let isRecurrent = llama_model_is_recurrent(loadedModel)
        let isHybrid = llama_model_is_hybrid(loadedModel)
        let canShift = (llama_get_memory(ctx).map { llama_memory_can_shift($0) }) ?? false
        self.hybridFullAttention = isHybrid && nSwa == 0
        FileLogger.shared.info("context ready (\(effective) tokens) [recurrent \(isRecurrent), hybrid \(isHybrid), hybrid_full_attn \(self.hybridFullAttention), can_shift \(canShift)]")
        // Use the authoritative can_shift flag instead of inferring from model
        // type: hybrid/recurrent caches can't partially drop a suffix, and even
        // some pure-attention architectures may have immovable cache state.
        self.supportsPartialCacheReuse = canShift

        // Two-context speculative MTP setup. The target context (`context`) is the
        // source of truth; the draft context (`mtpContext`) runs the MTP graph to
        // propose the next token, which the target then verifies. Best-effort: if
        // the draft context can't be created we log and fall back to plain decoding
        // (mtpEnabled stays false) — never a hard failure.
        var mtpSetupSeconds: TimeInterval = 0
        if wantMtp {
            let mtpSetupStart = Date()
            self.mtpEnabled = setupDraftContext(target: ctx)
            mtpSetupSeconds = Date().timeIntervalSince(mtpSetupStart)
            FileLogger.shared.info("MTP \(self.mtpEnabled ? "enabled" : "unavailable") (two-context speculative, n_embd_out \(nEmbd), output slots \(mtpOutputCount), max draft \(mtpMaxDraft), draft batch \(draftBatchSize))")
        }

        // Load-gap breakdown (#6): where the engine's startup time went. The
        // outer tap-to-listening gap (engine init + HTTP server start) is
        // logged separately by ServerViewModel. Pure formatting lives in
        // StartupTimer so the line is unit-testable.
        var loadPhases = StartupTimer()
        loadPhases.record("backend init", seconds: backendInitSeconds)
        loadPhases.record("model load", seconds: modelLoadSeconds)
        loadPhases.record("memory settle", seconds: settleSeconds)
        loadPhases.record("context", seconds: ctxCreateSeconds)
        if wantMtp { loadPhases.record("mtp draft", seconds: mtpSetupSeconds) }
        FileLogger.shared.info("load phases: \(loadPhases.summary())")
        FileLogger.shared.info("automatic prompt snapshots: \(inMemorySnapshot ? "memory" : "disk")")
        loadPersistedPromptSnapshotIfNeeded()
    }

    /// Applies the KV-cache element type and YaRN rope settings to a context
    /// params block. Called for EVERY context this instance creates (target,
    /// MTP draft, recreate) so rope/KV behavior stays identical across them —
    /// a draft context with different rope scaling would misalign positions.
    ///
    /// Static because the target context's params are built before
    /// `self.context` exists (definite initialization would reject an
    /// instance-method call that early).
    ///
    /// Quantized caches force flash attention ENABLED (not AUTO): llama.cpp
    /// rejects a quantized V cache without flash attention, and AUTO can
    /// resolve off, which would throw during context construction.
    private static func applyCacheAndRopeParams(_ p: inout llama_context_params,
                                                kvCacheType: KVCacheType,
                                                yarnLongContext: Bool,
                                                context: Int) {
        switch kvCacheType {
        case .f16:
            break // llama.cpp defaults type_k/type_v to F16
        case .q8_0:
            p.type_k = GGML_TYPE_Q8_0
            p.type_v = GGML_TYPE_Q8_0
            p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED
        case .q4_0:
            p.type_k = GGML_TYPE_Q4_0
            p.type_v = GGML_TYPE_Q4_0
            p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED
        }
        if yarnLongContext {
            // The model card's documented recipe: --rope-scaling yarn
            // --rope-scale N --yarn-orig-ctx 32768, where N is the extension
            // ratio (4 for 128K, 8 for 256K). llama.cpp derives the factor from
            // 1/rope_freq_scale and re-adjusts the model's n_ctx_train to
            // n_ctx_orig_yarn / rope_freq_scale, so deriving the factor from the
            // context leaves the adjusted window exactly on the built context.
            p.rope_scaling_type = LLAMA_ROPE_SCALING_TYPE_YARN
            p.rope_freq_scale = KVCacheSpec.yarnRopeFreqScale(forContext: context)
            p.yarn_orig_ctx = UInt32(KVCacheSpec.yarnOrigCtx)
        }
    }

    /// Forces Metal's async shader-set initialization to completion with a
    /// tiny decode before the caller builds the large context.
    ///
    /// ggml_metal finishes loading its pipelines asynchronously; building a
    /// >=32k-token context with a 1024 micro-batch while that is still running
    /// hits a null-deref in ggml_metal_buffer_is_shared (seen on fresh app
    /// launches). A tiny 256-token context with a small ubatch, decoding a
    /// single token, waits that out. Kernels are size-independent pipeline
    /// objects, so what this warms is exactly what the large context needs.
    ///
    /// Best-effort: a failure (context creation or decode) just skips the
    /// warmup and logs; the caller proceeds regardless — worst case we're in
    /// the old behavior. Runs on the serial inference queue during init.
    private static func prewarmMetal(model: OpaquePointer, ctxParams baseParams: llama_context_params) {
        var p = baseParams
        p.n_ctx = 256
        p.n_batch = 8
        p.n_ubatch = 8
        p.n_rs_seq = 0
        // Warm the Metal pipelines, not the expert cache: a multi-GB bank
        // allocated here would be freed again before the real context and only
        // raise the transient peak.
        p.expert_cache_slots = 0
        p.expert_prefetch = false
        p.expert_prefetch_cap = 0
        p.moe_cache_size = 0
        p.moe_cache_prefetch = false
        p.moe_cache_prefetch_cap = 0
        guard let ctx = llama_init_from_model(model, p) else {
            FileLogger.shared.warn("metal pre-warm: tiny context creation returned NULL; skipping warmup")
            return
        }
        defer { llama_free(ctx) }
        // Any valid id warms the same kernels; some vocabs have no BOS (-1).
        let bos = llama_vocab_bos(llama_model_get_vocab(model))
        var token: llama_token = bos >= 0 ? bos : 0
        let batch = llama_batch_get_one(&token, 1)
        if llama_decode(ctx, batch) != 0 {
            FileLogger.shared.warn("metal pre-warm: decode failed; skipping warmup")
            return
        }
        FileLogger.shared.info("metal pre-warm done (tiny context + 1-token decode before large-context build)")
    }

    /// Enables the target context's post-norm next-token hidden state and creates
    /// the linked MTP draft context (ctx_dft). Returns true on success. On any
    /// failure the draft context is left nil and the caller falls back to plain
    /// single-token decoding. Mirrors llama.cpp's draft-mtp setup:
    ///   llama_set_embeddings_nextn(ctx_tgt, true, /*masked*/ false)
    ///   llama_set_embeddings_nextn(ctx_dft, true, /*masked*/ true)
    /// with ctx_dft created on the SAME model, typed LLAMA_CONTEXT_TYPE_MTP and
    /// linked back to the target via ctx_other.
    private func setupDraftContext(target: OpaquePointer) -> Bool {
        var ctxParams = llama_context_default_params()
        ctxParams.n_ctx = UInt32(contextSize)
        // Not the target's batch: the draft's compute workspace (the attention
        // mask over the full context) scales with n_ubatch. The target prefills
        // in batchSize chunks; the draft mirrors those chunks in draftBatchSize
        // pieces. Draft generation decodes only mtpMaxDraft rows.
        ctxParams.n_batch = UInt32(draftBatchSize)
        ctxParams.n_ubatch = UInt32(draftBatchSize)
        ctxParams.n_threads = threadCount
        ctxParams.n_threads_batch = threadCount
        ctxParams.swa_full = true
        ctxParams.ctx_type = LLAMA_CONTEXT_TYPE_MTP
        ctxParams.n_outputs_max = UInt32(mtpOutputCount)
        // The MTP draft context has no recurrent layer (llama.cpp filters
        // them out for qwen4exp's MTP context), and upstream creates the
        // draft context with n_rs_seq = 0. A nonzero value turns on
        // rs_replay here, so the graph creates rep_n/rep_cols replay inputs
        // that only a recurrent layer consumes; the MTP graph expands only
        // s_copy, so those tensors stay unallocated and set_input_rep aborts
        // on the first mirrored prompt decode.
        ctxParams.n_rs_seq = 0
        ctxParams.ctx_other = target
        // Draft expert cache: the MTP context runs only the nextn layer(s), so
        // its group is sized separately (~1.77 MB/slot on qwen4exp, at least
        // 8 slots) and uses the same transport as the target. Prefetch is off:
        // a single nextn layer has no successor layer to read ahead into.
        if draftExpertCacheBytes > 0 {
            ctxParams.expert_cache_slots = 0
            ctxParams.expert_prefetch = false
            ctxParams.expert_prefetch_cap = 0
            ctxParams.moe_cache_size = draftExpertCacheBytes
            ctxParams.moe_cache_cpu_share = 0
            ctxParams.moe_cache_prefetch = false
            ctxParams.moe_cache_prefetch_cap = 0
        } else if draftExpertCacheSlots > 0 {
            ctxParams.expert_cache_slots = Int32(draftExpertCacheSlots)
            ctxParams.expert_prefetch = false
            ctxParams.expert_prefetch_cap = 0
            ctxParams.moe_cache_size = 0
            ctxParams.moe_cache_cpu_share = 0
            ctxParams.moe_cache_prefetch = false
            ctxParams.moe_cache_prefetch_cap = 0
        }
        Self.applyCacheAndRopeParams(&ctxParams, kvCacheType: kvCacheType, yarnLongContext: yarnLongContext, context: contextSize)

        draftResidentTokens = []
        draftPromptBoundaryH = [:]
        guard let dft = llama_init_from_model(model, ctxParams) else {
            FileLogger.shared.warn("MTP: draft context creation returned NULL — falling back to plain decoding")
            return false
        }
        // Enable the next-token hidden-state outputs on both contexts.
        // Target: dense (masked == false) so every decoded row exposes its h.
        // Draft:  masked == true (it consumes the seeded h to draft).
        cllama_set_embeddings_nextn(UnsafeMutableRawPointer(target), true, false)
        cllama_set_embeddings_nextn(UnsafeMutableRawPointer(dft), true, true)
        self.mtpContext = dft
        return true
    }

    /// Mirrors a prompt chunk the target just decoded into the MTP draft
    /// context, so the draft's attention layer sees the prompt (llama.cpp's
    /// draft-mtp `process()` hook). Without it the draft context holds only
    /// generated tokens and drafts from almost no context. Row k pairs token
    /// x_{start+k} with h_{start+k-1}: the target's unmasked nextn rows shifted
    /// right by one, with `carryH` (the previous chunk's last h, zeros at the
    /// start) in row 0. No row requests logits, so no lm_head pass.
    /// Returns false if the mirror could not be written; drafts then degrade
    /// but stay correct, since every emitted token comes from the target.
    private func mirrorPromptChunkIntoDraft(_ tokens: UnsafePointer<llama_token>, start: Int, count: Int,
                                            carryH: inout [Float]) -> Bool {
        guard mtpEnabled, let dft = mtpContext, nEmbd > 0, count > 0,
              let hTgt = cllama_get_embeddings_nextn(UnsafeMutableRawPointer(context))
        else { return false }
        // The draft context's n_ubatch is draftBatchSize (64), not the target's
        // batch. Feeding it the target's 512/1024-token chunk in one decode
        // would reserve the target-sized attention mask again — the exact
        // 1.3 GiB workspace that made q8_0+MTP OOM at 252k. Split the chunk.
        let pieces = MtpSpec.mirrorChunks(total: count, batchSize: draftBatchSize)
        guard !pieces.isEmpty else { return false }
        let previousH = carryH

        // One batch buffer for every piece. A prompt is split into hundreds of
        // draft-sized pieces, and allocating/freeing all of llama_batch's arrays
        // per piece is pure allocator churn. Reusing one max-sized batch is safe
        // because llama_decode consumes the rows synchronously — the old code
        // freed the batch immediately after each decode.
        let maxPiece = pieces.map(\.length).max() ?? 0
        guard maxPiece > 0 else { return false }
        var batch = llama_batch_init(Int32(maxPiece), Int32(nEmbd), 1)
        var ownTok: UnsafeMutablePointer<llama_token>? = nil
        if batch.token == nil {
            ownTok = UnsafeMutablePointer<llama_token>.allocate(capacity: maxPiece)
            batch.token = ownTok
        }
        defer {
            if let ot = ownTok { batch.token = nil; ot.deallocate() }
            llama_batch_free(batch)
        }
        guard batch.token != nil, batch.embd != nil else { return false }

        for piece in pieces {
            batch.n_tokens = Int32(piece.length)
            for k in 0..<piece.length {
                batch.token[k] = tokens[piece.offset + k]
                batch.pos[k] = llama_pos(start + piece.offset + k)
                batch.n_seq_id[k] = 1
                batch.seq_id[k]![0] = 0
                batch.logits[k] = 0
            }
            // Row k pairs token x_{start+offset+k} with h_{start+offset+k-1}.
            // For the first piece row 0 uses the previous target chunk's last
            // h (carryH); later pieces use the preceding row in the same target
            // chunk. Rows 1... come from the target's h buffer.
            let embd = batch.embd!
            if piece.offset == 0 {
                previousH.withUnsafeBufferPointer { embd.update(from: $0.baseAddress!, count: nEmbd) }
            } else {
                embd.update(from: hTgt.advanced(by: (piece.offset - 1) * nEmbd), count: nEmbd)
            }
            if piece.length > 1 {
                embd.advanced(by: nEmbd).update(from: hTgt.advanced(by: piece.offset * nEmbd),
                                                count: (piece.length - 1) * nEmbd)
            }
            guard llama_decode(dft, batch) == 0 else { return false }
        }
        let lastH = Array(UnsafeBufferPointer(start: hTgt.advanced(by: (count - 1) * nEmbd), count: nEmbd))
        carryH = lastH
        return true
    }

    /// Frees the old llama_context and creates a fresh one. This is called after
    /// many generations to flush any accumulated GPU/allocator state that could
    /// cause Metal to hang on `llama_sampler_sample`.
    ///
    /// `captureDenseSnapshot` must be false when the recreate is recovering from
    /// a mid-generation decode failure: the live KV then contains tokens that
    /// `cachedTokenIds` does not describe (it is only updated at the end of a
    /// successful generation), so serializing it would label a larger state with
    /// stale token metadata and restore it at the wrong positions later.
    func recreateContext(captureDenseSnapshot: Bool = true) throws {
        // Start timing the entire recreate operation
        let recreateStart = Date()

        // A dense model keeps its reusable prefix in the live KV cache, so
        // serialize it to disk BEFORE freeing the context. The new context has
        // an empty cache; without this snapshot the next turn would either
        // re-decode the whole prompt or — worse — trust the stale
        // `cachedTokenIds` below and skip decoding a prefix that is no longer
        // resident. The hybrid path already saved its snapshot during
        // generation, so this only runs for dense models.
        if captureDenseSnapshot, contextValid,
           ReuseSurvival.denseSnapshotCaptureNeeded(
               supportsPartialReuse: supportsPartialCacheReuse,
               hasCachedTokens: !cachedTokenIds.isEmpty) {
            savePromptSnapshot(cachedTokenIds)
        }

        // Free the linked draft context FIRST: on shared-memory MTP models it
        // references the target through ctx_other, so it must never outlive the
        // target even for the duration of a free call.
        if let dft = mtpContext {
            llama_free(dft)
            mtpContext = nil
        }
        mtpEnabled = false
        llama_free(context)
        // The old context is now gone; until the new one is created the pointer
        // is dangling. Mark it invalid so a failure below can't be used.
        contextValid = false
        
        var ctxParams = llama_context_default_params()
        ctxParams.n_ctx = UInt32(contextSize)
        ctxParams.n_batch = UInt32(batchSize)
        ctxParams.n_ubatch = UInt32(ExpertStreamSpec.microBatch(
            slots: expertCacheSlots, deviceCacheBytes: expertCacheBytes,
            batchSize: batchSize))
        ctxParams.n_threads = threadCount
        ctxParams.n_threads_batch = threadCount
        // Keep the full SWA cache so prefix reuse (seq_rm) works — see init().
        ctxParams.swa_full = true
        // Expert cache is per-context and must survive a recreate, or the first
        // recreate would silently drop the streamed MoE back to mapping reads.
        ctxParams.expert_cache_slots = Int32(expertCacheSlots)
        ctxParams.expert_prefetch = expertPrefetch
        ctxParams.expert_prefetch_cap = Int32(expertPrefetchCap)
        ctxParams.moe_cache_size = expertCacheBytes
        ctxParams.moe_cache_cpu_share = 0
        ctxParams.moe_cache_prefetch = expertPrefetch
        ctxParams.moe_cache_prefetch_cap = Int32(expertPrefetchCap)
        // Target stays a NORMAL context; give it the recurrent-state ring for
        // cheap draft rollback when MTP is requested (see init()).
        if useMtp {
            ctxParams.n_rs_seq = UInt32(max(1, mtpMaxDraft))
        }
        Self.applyCacheAndRopeParams(&ctxParams, kvCacheType: kvCacheType, yarnLongContext: yarnLongContext, context: contextSize)
        
        let traceIndex = moeTraceIndex
        moeTraceIndex += 1
        guard let ctx = Self.withMoeTrace(directory: moeTraceDirectory, session: moeTraceSession, index: traceIndex, {
            llama_init_from_model(model, ctxParams)
        }) else {
            // `context` still holds the freed pointer; leave `contextValid` false
            // so generate()/unload() never touch it. The engine is now unusable
            // and the next request will surface a clear error.
            FileLogger.shared.error("recreateContext: llama_init_from_model returned NULL — engine unusable")
            throw InferenceError.contextInit
        }
        context = ctx
        contextValid = true
        if useMtp {
            mtpEnabled = setupDraftContext(target: ctx)
        }
        // A recreate rebuilds the llama_context and therefore starts with an
        // EMPTY KV cache. The on-disk prompt snapshot survives (dense models
        // just wrote it above; hybrid models save one every turn), so the next
        // turn can restore it. Never carry `cachedTokenIds` across: they describe
        // the freed cache, not the new one.
        cachedTokenCount = 0
        cachedTokenIds = []
        if ReuseSurvival.snapshotSurvivesRecreate(supportsPartialReuse: supportsPartialCacheReuse), hasSnapshot {
            FileLogger.shared.info("context recreated (\(contextSize) tokens, mtp=\(mtpEnabled)); prompt snapshot preserved for reuse")
        } else {
            FileLogger.shared.info("context recreated (\(contextSize) tokens, mtp=\(mtpEnabled))")
        }
        
        // End timing — report the total recreate duration
        let recreateDuration = Date().timeIntervalSince(recreateStart)
        FileLogger.shared.info("recreateContext took \(recreateDuration * 1000) ms")
    }

    /// Last llama.cpp native log lines, for post-mortem dumps (see
    /// `recoverFromDecodeFailure`). Static because the `llama_log_set` callback
    /// must be a C function pointer and therefore cannot capture anything.
    private static let nativeLogRing = OSAllocatedUnfairLock(initialState: [String]())

    /// Recovers after a `llama_decode` returns non-zero. On hybrid attention/SSM
    /// and recurrent models (can_shift == false) a single failed decode leaves
    /// the context's recurrent state permanently wedged, so EVERY later decode
    /// also fails — surfacing as a generic decode failure even though the context
    /// is nearly empty. On device the trigger is the GPU discarding our command
    /// buffers (`kIOGPUCommandBufferCallbackErrorInnocentVictim`, i.e. a GPU reset
    /// caused outside this process), after which llama.cpp itself asks us to
    /// "recreate the backend to recover". Recreating the context does exactly
    /// that, so the next generation (the retry — see `DecodeRetry`) can succeed.
    /// Best-effort: logs if recreation itself fails (a genuinely unrecoverable
    /// condition).
    private func recoverFromDecodeFailure() {
        FileLogger.shared.error("llama_decode failed — recreating context to recover")
        // The reason lives only in llama.cpp's own log, routed at `.debug`, so a
        // default-level device log shows nothing but the return code. Dump the
        // tail at error level (always written, mirrored to the in-app panel).
        for line in NativeLogRing.dump(Self.nativeLogRing.withLock { $0 }) {
            FileLogger.shared.error(line)
        }
        do {
            // The cache and `cachedTokenIds` disagree here (the failure happened
            // mid-generation), so never snapshot this state.
            try recreateContext(captureDenseSnapshot: false)
        } catch {
            FileLogger.shared.error("context recreation after decode failure FAILED: \(error.localizedDescription)")
        }
    }

    /// True when `error` is the backend decode failure `recoverFromDecodeFailure()`
    /// rebuilds the context for — as opposed to a client/input error such as
    /// `.contextTooFull`, or an engine that is beyond recovery.
    private static func isRecoverableDecodeFailure(_ error: Error) -> Bool {
        guard let engineError = error as? InferenceError else { return false }
        if case .decode = engineError { return true }
        return false
    }

    /// Tracks whether MTP head outputs have ever been confirmed available
    /// during the current generate() call. When false, the probe skips
    /// out-of-bounds indices to avoid llama.cpp error logs.
    private var mtpHeadsActive = false
    /// Whether the MTP availability probe has been performed (after the first
    /// generation decode, which is the earliest MTP heads could appear).
    private var mtpAvailabilityChecked = false

    /// Tracks whether the native model/context have already been freed so we
    /// never double-free (which would crash). Set by `unload()`.
    private var isUnloaded = false

    /// Guards both the shutdown cancellation flag and the app-lifecycle pause
    /// flag. One condition lets `requestCancellation()` wake a paused prefill or
    /// generation so a Stop drain never waits for the app to return to active.
    private let runGate = NSCondition()
    private var cancellationRequested = false
    private var pausedForLifecycle = false

    /// Ask an in-flight `generate` to abort at its next safe boundary.
    func requestCancellation() {
        runGate.lock()
        cancellationRequested = true
        runGate.broadcast()
        runGate.unlock()
    }

    /// Clear a previous shutdown request before serving again.
    func clearCancellation() {
        runGate.lock()
        cancellationRequested = false
        runGate.unlock()
    }

    private var isCancellationRequested: Bool {
        runGate.lock()
        defer { runGate.unlock() }
        return cancellationRequested
    }

    /// Pause or resume inference at the next safe boundary (between prompt
    /// chunks, generation steps, or MTP rounds). Set from the main thread on
    /// app lifecycle changes; this flag is independent of the serial inference
    /// queue so it can be changed while a decode is in flight. Results do not
    /// change: no cache or sampling state is modified while waiting.
    func setPaused(_ paused: Bool) {
        runGate.lock()
        let changed = pausedForLifecycle != paused
        pausedForLifecycle = paused
        if changed { runGate.broadcast() }
        runGate.unlock()
        if changed {
            FileLogger.shared.info(paused ? "inference paused (app not active)" : "inference resumed (app active)")
        }
    }

    /// Block at a safe boundary while the app is not active. Returns false when
    /// cancellation was requested (already or while waiting) so callers abort
    /// exactly as they do on shutdown. The GPU is synchronized before blocking
    /// so no Metal command buffer is left in flight in the background.
    private func waitWhilePausedOrCancelled(beforeWait: (() -> Void)? = nil) -> Bool {
        runGate.lock()
        if pausedForLifecycle && !cancellationRequested {
            runGate.unlock()
            synchronizeGPUContexts()
            beforeWait?()
            runGate.lock()
            while pausedForLifecycle && !cancellationRequested {
                runGate.wait()
            }
        }
        let cancelled = cancellationRequested
        runGate.unlock()
        return !cancelled
    }

    private func synchronizeGPUContexts() {
        if contextValid { llama_synchronize(context) }
        if let dft = mtpContext { llama_synchronize(dft) }
    }

    private var isPausedOrCancellationPending: Bool {
        runGate.lock()
        defer { runGate.unlock() }
        return pausedForLifecycle || cancellationRequested
    }

    /// Whether `context` currently points at a live llama_context. Set false the
    /// instant `recreateContext()` frees the old context, and back to true only
    /// after a new one is successfully created. If re-creation fails, this stays
    /// false so `generate()` fails fast (instead of using a dangling pointer —
    /// use-after-free) and `unload()` skips the free (instead of double-freeing).
    private(set) var contextValid = true

    /// Deterministically frees the llama context and model RIGHT NOW, releasing
    /// the (often multi-GB) Metal/CPU allocation instead of waiting for ARC to
    /// run `deinit`. Call this before discarding the instance so a subsequent
    /// model load starts with a clean memory budget — otherwise the old model is
    /// still resident when the next one loads, the real allocation fails, and
    /// `llama_model_load_from_file` returns NULL (surfaced as a generic
    /// model-load error). Idempotent.
    ///
    /// The caller MUST ensure no generation is in flight on the inference queue
    /// before calling this (the HTTP server drains its queue in `stop()`).
    func unload(preservePromptSnapshot: Bool = true) {
        guard !isUnloaded else { return }
        isUnloaded = true
        // A dense model's live cache is otherwise lost here; persist it before
        // freeing the context when a same-config reload will need it (hybrid
        // models no-op: their snapshot is already on disk). An in-memory
        // snapshot belongs to this instance and cannot survive unload, so skip
        // the pointless serialization in that mode.
        if preservePromptSnapshot && !inMemorySnapshot {
            persistPromptSnapshotIfNeeded()
        }
        // Free the linked MTP draft context first: on shared-memory models it
        // references the target through ctx_other, so it must go before the
        // target. Freeing it first also keeps the target alive while the draft
        // tears down.
        if let dft = mtpContext {
            llama_free(dft)
            mtpContext = nil
        }
        mtpEnabled = false
        // Only free the context if it's still live: a failed recreateContext()
        // may have already freed it (contextValid == false), and freeing again
        // would be a double-free.
        if contextValid { llama_free(context) }
        llama_model_free(model)
        // Keep the persisted snapshot by default so a same-config reload (app
        // restart or context-invalid rebuild) can restore the prompt prefix.
        // Switching/deleting the model passes false to free its disk footprint.
        if preservePromptSnapshot {
            hasSnapshot = false
            snapshotTokens = []
            snapshotBlobPath = nil
            snapshotMemoryData = nil
            snapshotMetadataLoaded = true
        } else {
            discardPromptSnapshot()
            discardAnchorSnapshot(removeDisk: true)
        }
        // Release the (small) bookkeeping arrays too. `unload()` is terminal, so
        // nothing may keep a multi-hundred-thousand-token array alive while the
        // instance itself is still referenced by the caller.
        cachedTokenCount = 0
        cachedTokenIds = []
        draftResidentTokens = []
        draftPromptBoundaryH = [:]
        FileLogger.shared.info("inference unloaded (model + context freed)")
    }

    deinit {
        // Free deterministically if the owner already called `unload()`; the
        // guard makes this a no-op in that case. We intentionally do NOT call
        // llama_backend_free() here: other instances in the same process may
        // still need the backend. It is freed on process exit.
        unload()
    }

    // MARK: - Prompt formatting (chat template)

    /// Applies the model's built-in chat template (when present) to a list of
    /// messages, falling back to a generic ChatML-style layout.
    func formatPrompt(messages: [ChatMessage], format: ToolWireFormat = .jsonHermes,
                      addGenerationPrompt: Bool = true) -> String {
        // Render every message exactly once. `promptText` serializes replayed
        // tool-call envelopes, and the old sizing pass rendered each message a
        // second time just to count UTF-8 bytes.
        var rendered: [(role: String, content: String)] = []
        rendered.reserveCapacity(messages.count)
        for message in messages {
            rendered.append((message.role, message.promptText(format: format)))
        }

        // Build C array of llama_chat_message with strdup'd strings.
        var cMessages: [llama_chat_message] = []
        var allocated: [UnsafeMutablePointer<CChar>] = []
        cMessages.reserveCapacity(rendered.count)
        // Free everything on every exit path (including early returns below).
        defer { allocated.forEach { free($0) } }

        for message in rendered {
            // strdup returns nil only on allocation failure — fall back safely
            // instead of force-unwrapping (which would crash).
            guard let rolePtr = strdup(message.role) else {
                return fallbackPrompt(messages: messages, format: format, addGenerationPrompt: addGenerationPrompt)
            }
            allocated.append(rolePtr)
            // The rendered content is never nil: an assistant turn that only
            // carries tool_calls reconstructs the envelope text here, so the
            // template engine never receives a nil content pointer.
            guard let contentPtr = strdup(message.content) else {
                return fallbackPrompt(messages: messages, format: format, addGenerationPrompt: addGenerationPrompt)
            }
            allocated.append(contentPtr)
            cMessages.append(
                llama_chat_message(role: UnsafePointer(rolePtr),
                                   content: UnsafePointer(contentPtr))
            )
        }

        let tmpl = llama_model_chat_template(model, nil) // default template, if any
        if tmpl == nil {
            // Without a GGUF template `llama_chat_apply_template` silently
            // applies its built-in ChatML recipe instead of anything the model
            // was trained on. Say so, so a missing template is never mistaken
            // for a successful render.
            FileLogger.shared.debug("chat template: model has no GGUF template — falling back to generic layout")
        }

        // First call to size the buffer.
        var bufferSize = 0
        for message in rendered {
            bufferSize += message.role.utf8.count + message.content.utf8.count + 16
        }
        bufferSize = max(bufferSize * 2, 1024)

        var buffer = [CChar](repeating: 0, count: bufferSize)
        let written = cMessages.withUnsafeBufferPointer { ptr -> Int32 in
            llama_chat_apply_template(
                tmpl,
                ptr.baseAddress,
                ptr.count,
                addGenerationPrompt, // add assistant generation prompt
                &buffer,
                Int32(buffer.count)
            )
        }

        if written < 0 {
            FileLogger.shared.debug("chat template: llama_chat_apply_template failed (written=\(written)) — rendering with the built-in \(format) layout")
            return fallbackPrompt(messages: messages, format: format, addGenerationPrompt: addGenerationPrompt)
        }

        if Int(written) >= buffer.count {
            // Grow and retry once. Use `>=` because when `written == buffer.count`
            // the buffer is completely filled with no room for the trailing NUL,
            // and `String(cString:)` below would then read past the end of the
            // array (out-of-bounds read / garbage / crash).
            buffer = [CChar](repeating: 0, count: Int(written) + 1)
            let retry = cMessages.withUnsafeBufferPointer { ptr -> Int32 in
                llama_chat_apply_template(tmpl, ptr.baseAddress, ptr.count, addGenerationPrompt,
                                          &buffer, Int32(buffer.count))
            }
            if retry < 0 {
                FileLogger.shared.debug("chat template: llama_chat_apply_template failed on retry (written=\(retry)) — rendering with the built-in \(format) layout")
                return fallbackPrompt(messages: messages, format: format, addGenerationPrompt: addGenerationPrompt)
            }
            return String(cString: buffer)
        }

        // `written` is the length; the buffer is already NUL padded.
        return String(cString: buffer)
    }

    private func fallbackPrompt(messages: [ChatMessage], format: ToolWireFormat = .jsonHermes,
                                addGenerationPrompt: Bool = true) -> String {
        // Only reached when `llama_chat_apply_template` declines the model's
        // template (or the model has none) — for this family it does not: on
        // device the model's own template renders, and it produces this same
        // plain ChatML layout (same bytes as the logged FULL PROMPT). So keep
        // this byte-compatible with that render: one `<|im_start|>role` turn per
        // message plus a bare assistant primer. `promptText(format:)` supplies
        // the replayed tool-call envelopes and the `|trim` the template applies.
        var out = ""
        for message in messages {
            out += "<|im_start|>\(message.role)\n\(message.promptText(format: format))<|im_end|>\n"
        }
        if addGenerationPrompt {
            out += "<|im_start|>assistant\n"
        }
        return out
    }

    /// Tokenizes a request's leading contiguous `system` messages (the
    /// system/skills/tools prefix pi and opencode send) into the exact token
    /// prefix that starts the full prompt. Must run on the serial inference
    /// queue. Returns nil when there is no system prefix or tokenization fails.
    func sessionPrefixTokens(leadingSystemMessages: [ChatMessage],
                             format: ToolWireFormat) -> [llama_token]? {
        guard !leadingSystemMessages.isEmpty else { return nil }
        let text = formatPrompt(messages: leadingSystemMessages, format: format,
                                addGenerationPrompt: false)
        guard let tokens = try? tokenize(text, addBOS: true), !tokens.isEmpty else {
            return nil
        }
        return tokens
    }

    /// Descriptor for the first/continuation request session anchor:
    /// tokenized leading system prefix, its stable head SHA, and whether the
    /// request is the explicit first message of a conversation.
    struct SessionAnchorRequest {
        /// SHA-256 of the stable head of `prefixTokens` (see
        /// `PromptSessionSpec.anchorHeadSHA`). Used to name the anchor; the
        /// full token array is still prefix-checked before restore.
        let headSHA: String
        let prefixTokens: [llama_token]
        let firstRequest: Bool
    }

    // MARK: - Tokenization

    private func tokenize(_ text: String, addBOS: Bool) throws -> [llama_token] {
        let utf8 = Array(text.utf8CString)
        let utf8Count = Int32(text.utf8.count)

        // One pass in the common case. A token consumes at least one UTF-8 byte,
        // so `utf8Count + 1` (BOS) is an upper bound. The old code tokenized the
        // whole prompt once with a nil buffer just to count tokens and then
        // tokenized it again to fill them, doubling prompt-tokenization work on
        // every request.
        var capacity = max(16, Int(utf8Count) + 8)
        var tokens = [llama_token](repeating: 0, count: capacity)
        var count = llama_tokenize(vocab, utf8, utf8Count, &tokens, Int32(capacity), addBOS, true)
        if count < 0 {
            // Defensive: a tokenizer that produces more tokens than input bytes.
            capacity = Int(-count)
            tokens = [llama_token](repeating: 0, count: capacity)
            count = llama_tokenize(vocab, utf8, utf8Count, &tokens, Int32(capacity), addBOS, true)
        }
        guard count >= 0 else { throw InferenceError.tokenize }
        if count == 0 { return [] }
        return Array(tokens.prefix(Int(count)))
    }

    /// Returns the raw bytes for a token's piece. Multi-byte UTF-8 characters
    /// can be split across two tokens, so callers must accumulate bytes and only
    /// decode complete UTF-8 sequences (see `flushDecodableUTF8`). Decoding each
    /// token's bytes individually drops any character whose bytes straddle a
    /// token boundary — which silently corrupts CJK, emoji, and accented text.
    private func pieceBytes(for token: llama_token) -> [UInt8] {
        var buffer = [CChar](repeating: 0, count: 256)
        let n = llama_token_to_piece(vocab, token, &buffer, Int32(buffer.count), 0, true)
        if n < 0 {
            var bigger = [CChar](repeating: 0, count: Int(-n) + 1)
            let m = llama_token_to_piece(vocab, token, &bigger, Int32(bigger.count), 0, true)
            guard m > 0 else { return [] }
            return bigger.prefix(Int(m)).map { UInt8(bitPattern: $0) }
        }
        guard n > 0 else { return [] }
        return buffer.prefix(Int(n)).map { UInt8(bitPattern: $0) }
    }

    /// Pulls every complete UTF-8 character out of `pending`, returning the
    /// decoded string and leaving any trailing incomplete sequence buffered.
    /// A well-formed UTF-8 continuation is at most 4 bytes, so if the buffer
    /// grows past that and still won't decode the leading bytes are genuine
    /// garbage (not a split char) and are flushed lossily to avoid a stall.
    private func flushDecodableUTF8(_ pending: inout [UInt8]) -> String {
        guard !pending.isEmpty else { return "" }
        var tryLen = pending.count
        let minLen = max(0, pending.count - 3)
        while tryLen > minLen {
            if let s = String(bytes: pending[0..<tryLen], encoding: .utf8) {
                pending.removeFirst(tryLen)
                return s
            }
            tryLen -= 1
        }
        // Leading bytes are not the tail of an incomplete char — flush lossily.
        if pending.count > 4 {
            let s = String(decoding: pending, as: UTF8.self)
            pending.removeAll(keepingCapacity: true)
            return s
        }
        return ""
    }

    // MARK: - Generation

    /// Full set of sampling controls honored by `generate`, mirroring the
    /// subset of llama-server's parameters that matter on-device. Defaults match
    /// llama.cpp's defaults so an unspecified field is a no-op.
    struct SamplingParams {
        var temperature: Float = 0.8
        var topP: Float = 0.95
        var topK: Int32 = 40
        var minP: Float = 0.05
        var repeatPenalty: Float = 1.0
        var repeatLastN: Int32 = 64
        var frequencyPenalty: Float = 0.0
        var presencePenalty: Float = 0.0
        var seed: UInt32 = 0xFFFFFFFF
        /// Stop strings: generation halts (finish_reason "stop") when any appears.
        var stop: [String] = []
    }

    struct GenerationResult {
        let text: String
        let promptTokens: Int
        let completionTokens: Int
        let finishReason: String
    }

    /// Tracks the total number of tokens in the KV cache after the last generate()
    /// call (prompt + completion). Used to reuse cache when consecutive requests
    /// share a prefix (e.g. the same conversation history).
    private var cachedTokenCount: Int = 0
    /// The exact token IDs currently resident in the KV cache (prompt + the
    /// generated tokens that were actually decoded). Used to compute the longest
    /// shared prefix with the next prompt so only the divergent suffix is
    /// re-decoded. Must mirror the cache precisely — see the end of `generate`.
    private var cachedTokenIds: [llama_token] = []

    // --- Hybrid/recurrent prompt-state snapshot ----------------------------
    // Hybrid attention/SSM and recurrent models cannot trim a KV suffix
    // (`llama_memory_seq_rm` fails), so the prefix-reuse path above is unusable
    // for them and every turn would otherwise re-decode the entire prompt. The
    // only available reuse mechanism is to serialize the sequence state of the
    // prompt to a file and reload it on the next turn when the new prompt is a
    // strict extension of it. This trades a (large) re-decode for a disk write +
    // read, which is far cheaper for the multi-thousand-token agent prompts.
    /// Directory for persisted sequence-state snapshots, keyed by engine config
    /// so a same-config reload can restore the previous prompt prefix, while a
    /// settings/model change uses a different name. Shared across instances on
    /// purpose (the old per-instance temp path vanished on reload).
    private lazy var snapshotDirectory: URL = {
        let base = FileManager.default.urls(for: .applicationSupportDirectory,
                                            in: .userDomainMask).first
            ?? URL(fileURLWithPath: NSTemporaryDirectory())
        return base.appendingPathComponent("PromptSnapshots", isDirectory: true)
    }()
    private lazy var snapshotIdentifier: String = {
        PromptSnapshotSpec.identifier(for: promptSnapshotKey)
    }()
    private lazy var snapshotMetadataPath: String = {
        snapshotDirectory.appendingPathComponent(
            PromptSnapshotSpec.metadataFileName(identifier: snapshotIdentifier)).path
    }()
    private lazy var legacySnapshotMetadataPath: String = {
        guard legacyPromptSnapshotKey != promptSnapshotKey else { return snapshotMetadataPath }
        let identifier = PromptSnapshotSpec.identifier(for: legacyPromptSnapshotKey)
        return snapshotDirectory.appendingPathComponent(
            PromptSnapshotSpec.metadataFileName(identifier: identifier)).path
    }()
    /// The exact prompt token IDs captured in the automatic snapshot (the
    /// previous turn's prompt, or a dense live prefix). Cheap to hold in RAM
    /// (4 bytes/token) and used to test whether the next prompt extends it.
    private var snapshotTokens: [llama_token] = []
    /// Whether the current automatic snapshot metadata + blob/data pair is valid.
    private var hasSnapshot = false
    /// Path to the versioned blob named by the metadata sidecar (disk mode).
    private var snapshotBlobPath: String?
    /// Raw `llama_state_seq_get_data` payload for the memory-backed automatic
    /// snapshot (memory mode). Never persisted.
    private var snapshotMemoryData: Data?
    /// True once persisted metadata has been consulted (or discarded), so a
    /// missing snapshot is not re-read on every turn.
    private var snapshotMetadataLoaded = false

    // --- Session prefix anchor (system prompt + skills block) -----------------
    // The first request of a pi/opencode session carries the reusable system
    // prompt (including skills/tools instructions). We save a snapshot of the
    // leading prefix, named by the SHA-256 of its stable head and ending a
    // little before the system-prefix tail. Later requests can restore it even
    // when the client changed trailing text (e.g. an MCP "connecting" note) or
    // changed the live history. The saved token array is always prefix-checked
    // before restore, so the head SHA only narrows the lookup.
    //
    // Session anchors are always disk-backed: they are written at most once per
    // new session, not per turn, so the memory/disk toggle for automatic
    // per-turn snapshots does not need to apply to them. Persisting them lets a
    // new session reuse the system prefix after an app relaunch.
    private var anchorHeadSHA: String?
    private var anchorTokens: [llama_token] = []
    private var anchorBlobPath: String?
    private var hasAnchorSnapshot = false

    private func metadataPath(for cacheKey: String) -> String {
        let identifier = PromptSnapshotSpec.identifier(for: cacheKey)
        return snapshotDirectory.appendingPathComponent(
            PromptSnapshotSpec.metadataFileName(identifier: identifier)).path
    }

    private func anchorCacheKey(_ headSHA: String) -> String {
        PromptSessionSpec.anchorCacheKey(configKey: promptSnapshotKey, headSHA: headSHA)
    }

    private func validateBlob(_ meta: PromptSnapshotSpec.Metadata,
                              metadataPath: String) -> URL? {
        let fm = FileManager.default
        let blobURL = snapshotDirectory.appendingPathComponent(meta.blobFileName)
        guard let attrs = try? fm.attributesOfItem(atPath: blobURL.path),
              let size = (attrs[.size] as? NSNumber)?.int64Value,
              size == meta.blobBytes else {
            FileLogger.shared.warn("KV persisted snapshot metadata does not match its blob; ignoring")
            try? fm.removeItem(atPath: metadataPath)
            try? fm.removeItem(atPath: blobURL.path)
            return nil
        }
        return blobURL
    }

    /// Loads this engine config's valid persisted automatic snapshot once. The
    /// metadata carries the exact prompt token IDs and blob size, so a truncated
    /// blob or metadata from another config is ignored before llama.cpp touches
    /// it. Memory mode intentionally skips disk restoration for automatic
    /// snapshots; explicit saved state lives under a separate manual key.
    private func loadPersistedPromptSnapshotIfNeeded() {
        guard !snapshotMetadataLoaded else { return }
        snapshotMetadataLoaded = true
        if inMemorySnapshot {
            FileLogger.shared.debug("KV automatic snapshots use memory — skipping persisted automatic snapshot")
            return
        }
        let fm = FileManager.default
        let candidates: [(path: String, key: String)] = [
            (snapshotMetadataPath, promptSnapshotKey),
            (legacySnapshotMetadataPath, legacyPromptSnapshotKey)
        ]
        var found: (meta: PromptSnapshotSpec.Metadata, path: String)? = nil
        var sawMetadataFile = false
        for candidate in candidates {
            guard let data = try? Data(contentsOf: URL(fileURLWithPath: candidate.path)) else {
                continue
            }
            sawMetadataFile = true
            guard let meta = PromptSnapshotSpec.decodeMetadata(
                data, expectedCacheKey: candidate.key) else { continue }
            found = (meta: meta, path: candidate.path)
            break
        }
        guard let result = found else {
            if sawMetadataFile {
                FileLogger.shared.info("KV persisted snapshot metadata unusable (key/version mismatch or corrupt); ignoring")
            }
            return
        }
        let meta = result.meta
        guard let blobURL = validateBlob(meta, metadataPath: result.path) else { return }
        snapshotTokens = meta.tokens.map { llama_token($0) }
        snapshotBlobPath = blobURL.path
        snapshotMemoryData = nil
        hasSnapshot = true
        FileLogger.shared.info("KV persisted snapshot loaded (\(snapshotTokens.count) tokens, \(meta.blobBytes) bytes)")
    }

    private func removeSnapshotFiles(cacheKey: String, blobPath: String?) {
        let fm = FileManager.default
        let metaPath = metadataPath(for: cacheKey)
        if fm.fileExists(atPath: metaPath) {
            try? fm.removeItem(atPath: metaPath)
        }
        if let blob = blobPath, fm.fileExists(atPath: blob) {
            try? fm.removeItem(atPath: blob)
        }
        if let names = try? fm.contentsOfDirectory(atPath: snapshotDirectory.path) {
            let id = PromptSnapshotSpec.identifier(for: cacheKey)
            for name in PromptSnapshotSpec.staleArtifactNames(existing: names, keeping: [],
                                                              identifier: id) {
                try? fm.removeItem(atPath: snapshotDirectory.appendingPathComponent(name).path)
            }
        }
    }

    /// Deletes the on-disk prompt-state snapshot and forgets its tokens. Safe to
    /// call when no file exists. Used when switching/deleting a model and by the
    /// failure paths that leave a partial/unreadable blob behind.
    private func discardPromptSnapshot() {
        let fm = FileManager.default
        let oldBlob = snapshotBlobPath
        hasSnapshot = false
        snapshotTokens = []
        snapshotBlobPath = nil
        snapshotMemoryData = nil
        snapshotMetadataLoaded = true
        var paths = Set([snapshotMetadataPath, legacySnapshotMetadataPath])
        if let old = oldBlob { paths.insert(old) }
        for path in paths where fm.fileExists(atPath: path) {
            do {
                try fm.removeItem(atPath: path)
            } catch {
                FileLogger.shared.warn("KV prompt-state snapshot cleanup failed: \(error.localizedDescription)")
            }
        }
    }

    private func discardAnchorSnapshot(removeDisk: Bool) {
        if removeDisk, let headSHA = anchorHeadSHA {
            removeSnapshotFiles(cacheKey: anchorCacheKey(headSHA), blobPath: anchorBlobPath)
        }
        anchorHeadSHA = nil
        anchorTokens = []
        anchorBlobPath = nil
        hasAnchorSnapshot = false
    }

    /// Serializes the current sequence-0 state into the selected automatic
    /// storage (RAM or disk). Returns nil if llama.cpp could not produce it.
    private func captureMemorySnapshot(_ tokens: [llama_token]) -> Data? {
        let n = tokens.count
        guard contextValid, n > 0 else { return nil }
        synchronizeGPUContexts()
        let size = llama_state_seq_get_size(context, 0)
        guard size > 0 else {
            FileLogger.shared.warn("KV prompt-state memory snapshot size failed")
            return nil
        }
        var data = Data(count: Int(size))
        let written = data.withUnsafeMutableBytes { raw -> Int in
            guard let base = raw.bindMemory(to: UInt8.self).baseAddress else { return 0 }
            return llama_state_seq_get_data(context, base, size, 0)
        }
        guard written > 0 else {
            FileLogger.shared.warn("KV prompt-state memory snapshot save failed")
            return nil
        }
        if written < data.count {
            data.removeSubrange(written..<data.count)
        }
        return data
    }

    /// Writes a versioned sequence-state blob + metadata sidecar under a cache
    /// key. The old metadata+blob pair stays valid until the new pair is
    /// complete, so a failed/crashed save cannot pair new tokens with an old
    /// blob. Best-effort; returns the new blob path.
    private func writeDiskSnapshot(_ tokens: [llama_token],
                                   cacheKey: String,
                                   metadataPath: String,
                                   prefixSHA: String?) -> String? {
        let n = tokens.count
        guard contextValid, n > 0 else { return nil }
        synchronizeGPUContexts()
        let fm = FileManager.default
        let identifier = PromptSnapshotSpec.identifier(for: cacheKey)
        let nonce = UUID().uuidString.replacingOccurrences(of: "-", with: "").lowercased()
        let blobName = PromptSnapshotSpec.blobFileName(identifier: identifier, nonce: nonce)
        let blobURL = snapshotDirectory.appendingPathComponent(blobName)
        var blobCreated = false
        do {
            try fm.createDirectory(at: snapshotDirectory, withIntermediateDirectories: true)
            var dirURL = snapshotDirectory
            var values = URLResourceValues()
            values.isExcludedFromBackup = true
            try? dirURL.setResourceValues(values)
            let written = tokens.withUnsafeBufferPointer { buf in
                llama_state_seq_save_file(context, blobURL.path, 0, buf.baseAddress, n)
            }
            guard written > 0 else {
                try? fm.removeItem(atPath: blobURL.path)
                FileLogger.shared.warn("KV prompt-state snapshot save failed")
                return nil
            }
            blobCreated = true
            let attrs = try fm.attributesOfItem(atPath: blobURL.path)
            let blobBytes = (attrs[.size] as? NSNumber)?.int64Value ?? Int64(written)
            guard let metaData = PromptSnapshotSpec.encodeMetadata(
                cacheKey: cacheKey, blobFileName: blobName,
                blobBytes: blobBytes, tokens: tokens.map { Int32($0) },
                prefixSHA: prefixSHA) else {
                try? fm.removeItem(atPath: blobURL.path)
                FileLogger.shared.warn("KV prompt-state snapshot metadata encode failed")
                return nil
            }
            try metaData.write(to: URL(fileURLWithPath: metadataPath), options: .atomic)
            let keeping: Set<String> = [
                PromptSnapshotSpec.metadataFileName(identifier: identifier),
                blobName
            ]
            if let names = try? fm.contentsOfDirectory(atPath: snapshotDirectory.path) {
                for name in PromptSnapshotSpec.staleArtifactNames(existing: names, keeping: keeping,
                                                                  identifier: identifier) {
                    try? fm.removeItem(atPath: snapshotDirectory.appendingPathComponent(name).path)
                }
            }
            FileLogger.shared.debug("KV prompt-state snapshot saved (\(n) tokens, \(blobBytes) bytes, key \(cacheKey))")
            return blobURL.path
        } catch {
            if blobCreated { try? fm.removeItem(atPath: blobURL.path) }
            FileLogger.shared.warn("KV prompt-state snapshot save failed: \(error.localizedDescription)")
            return nil
        }
    }

    private func savePromptSnapshot(_ promptTokens: [llama_token]) {
        if inMemorySnapshot {
            guard let data = captureMemorySnapshot(promptTokens) else { return }
            snapshotMemoryData = data
            snapshotBlobPath = nil
            snapshotTokens = promptTokens
            hasSnapshot = true
            snapshotMetadataLoaded = true
            FileLogger.shared.debug("KV prompt-state snapshot saved in memory (\(promptTokens.count) tokens, \(data.count) bytes)")
            return
        }
        guard let path = writeDiskSnapshot(promptTokens, cacheKey: promptSnapshotKey,
                                           metadataPath: snapshotMetadataPath,
                                           prefixSHA: nil) else { return }
        snapshotMemoryData = nil
        snapshotBlobPath = path
        snapshotTokens = promptTokens
        hasSnapshot = true
        snapshotMetadataLoaded = true
    }

    /// Ensures the anchor record for the request's stable head is loaded from
    /// disk. Returns true when the loaded token array is an exact prefix of
    /// `requestPrefix`; a head collision or a changed body rejects the record
    /// and makes the caller save a fresh anchor.
    @discardableResult
    private func prepareAnchorSnapshot(headSHA: String,
                                       requestPrefix: [llama_token]) -> Bool {
        let requestInts = requestPrefix.map { Int32($0) }
        if anchorHeadSHA == headSHA, hasAnchorSnapshot, !anchorTokens.isEmpty {
            let anchorInts = anchorTokens.map { Int32($0) }
            if PromptSessionSpec.anchorIsCompatible(anchor: anchorInts,
                                                    requestPrefix: requestInts) {
                FileLogger.shared.info("KV session anchor hit for sha \(headSHA.prefix(12)) (\(anchorTokens.count) tokens, disk)")
                return true
            }
            // Keep a longer in-memory anchor: a dense cache can trim it, and a
            // later longer prompt can use it. Do not replace it with a shorter
            // one for this request.
            if anchorTokens.count > requestPrefix.count,
               requestInts.elementsEqual(anchorInts.prefix(requestInts.count)) {
                FileLogger.shared.info("KV session anchor is longer than this request (sha \(headSHA.prefix(12)), \(anchorTokens.count) vs \(requestPrefix.count) tokens); keeping it")
                return false
            }
            // Same head but a genuinely different body: this record is stale.
            discardAnchorSnapshot(removeDisk: true)
        } else {
            // A different head leaves other disk anchors addressable by their
            // own key; just drop this instance's in-memory record.
            discardAnchorSnapshot(removeDisk: false)
        }
        let key = anchorCacheKey(headSHA)
        let metaPath = metadataPath(for: key)
        guard let data = try? Data(contentsOf: URL(fileURLWithPath: metaPath)) else {
            FileLogger.shared.info("KV session anchor miss for sha \(headSHA.prefix(12)) — will generate and save")
            return false
        }
        guard let meta = PromptSnapshotSpec.decodeMetadata(data, expectedCacheKey: key),
              meta.prefixSHA == nil || meta.prefixSHA == headSHA else {
            FileLogger.shared.warn("KV session anchor metadata unusable for sha \(headSHA.prefix(12)); ignoring")
            return false
        }
        guard let blobURL = validateBlob(meta, metadataPath: metaPath) else { return false }
        let tokens = meta.tokens.map { llama_token($0) }
        let tokenInts = tokens.map { Int32($0) }
        if !PromptSessionSpec.anchorIsCompatible(anchor: tokenInts,
                                                 requestPrefix: requestInts) {
            // A longer stored anchor can still serve a dense cache (which trims
            // the suffix) and is valuable for a later longer prompt. Keep it
            // instead of replacing it with a shorter one; the caller will skip
            // the save for this request.
            let storedIsLongerPrefix = tokens.count > requestPrefix.count
                && requestInts.elementsEqual(tokenInts.prefix(requestInts.count))
            if storedIsLongerPrefix {
                anchorHeadSHA = headSHA
                anchorTokens = tokens
                anchorBlobPath = blobURL.path
                hasAnchorSnapshot = true
                FileLogger.shared.info("KV session anchor is longer than this request (sha \(headSHA.prefix(12)), \(tokens.count) vs \(requestPrefix.count) tokens); keeping it")
                return false
            }
            FileLogger.shared.info("KV session anchor unusable for sha \(headSHA.prefix(12)) — stored \(tokens.count) tokens no longer prefix this request; replacing")
            removeSnapshotFiles(cacheKey: key, blobPath: blobURL.path)
            return false
        }
        anchorHeadSHA = headSHA
        anchorTokens = tokens
        anchorBlobPath = blobURL.path
        hasAnchorSnapshot = true
        FileLogger.shared.info("KV session anchor hit for sha \(headSHA.prefix(12)) (\(tokens.count) tokens, \(meta.blobBytes) bytes)")
        return true
    }

    /// Session anchors are always disk-backed: they are written at most once
    /// per new session, and surviving a relaunch is the point. The memory/disk
    /// toggle remains for the high-frequency automatic snapshots.
    @discardableResult
    private func saveAnchorSnapshot(_ tokens: [llama_token], headSHA: String) -> Bool {
        guard !tokens.isEmpty else { return false }
        let key = anchorCacheKey(headSHA)
        guard let path = writeDiskSnapshot(tokens, cacheKey: key,
                                           metadataPath: metadataPath(for: key),
                                           prefixSHA: headSHA) else { return false }
        anchorHeadSHA = headSHA
        anchorTokens = tokens
        anchorBlobPath = path
        hasAnchorSnapshot = true
        FileLogger.shared.info("KV session anchor saved to disk (sha \(headSHA.prefix(12)), \(tokens.count) tokens)")
        return true
    }

    /// Restores the best usable snapshot (automatic or the matching session
    /// anchor) when `promptTokens` shares a reusable prefix, returning the
    /// number of leading tokens now resident in the cache (so the caller decodes
    /// only the suffix). Returns 0 (after clearing the cache) when nothing can
    /// be applied.
    ///
    /// Every `llama_memory_clear` in this file passes `data: false`: it resets
    /// the cell metadata but skips zeroing the buffers (~39 ms for the 2 GiB
    /// q8_0 KV on device). Nothing reads the stale bytes: cleared KV cells
    /// are masked out of attention, and a fresh recurrent cell is sourced
    /// from the `rs_z` cell, which the graph zeroes itself (b11557
    /// llama-memory-recurrent.cpp find_slot, llama-graph.cpp build_rs).
    private func restorePromptSnapshot(for promptTokens: [llama_token],
                                       memory: OpaquePointer,
                                       anchorSHAForRequest: String?) -> Int {
        loadPersistedPromptSnapshotIfNeeded()

        struct Candidate {
            let kind: String
            let tokens: [llama_token]
            let memory: Data?
            let blobPath: String?
            let sha: String?
        }
        var candidates: [Candidate] = []
        if hasSnapshot, !snapshotTokens.isEmpty {
            candidates.append(Candidate(kind: "automatic", tokens: snapshotTokens,
                                        memory: snapshotMemoryData, blobPath: snapshotBlobPath,
                                        sha: nil))
        }
        if let sha = anchorSHAForRequest, hasAnchorSnapshot, anchorHeadSHA == sha,
           !anchorTokens.isEmpty {
            candidates.append(Candidate(kind: "anchor", tokens: anchorTokens,
                                        memory: nil, blobPath: anchorBlobPath,
                                        sha: sha))
        }
        guard !candidates.isEmpty else {
            llama_memory_clear(memory, false)
            FileLogger.shared.info("KV snapshot unusable — no snapshot to restore (prompt \(promptTokens.count)); full decode")
            return 0
        }

        var best: (candidate: Candidate, restorable: Int)? = nil
        var bestMiss: (candidate: Candidate, lcp: Int)? = nil
        for candidate in candidates {
            let maxLCP = min(candidate.tokens.count, promptTokens.count)
            var lcp = 0
            while lcp < maxLCP && candidate.tokens[lcp] == promptTokens[lcp] { lcp += 1 }
            let restorable: Int?
            if supportsPartialCacheReuse {
                // Dense caches support seq_rm, so a snapshot longer than the new
                // prompt (e.g. an end-of-session screenshot repeated as a new
                // session's opening prompt) can be trimmed after loading.
                restorable = ReuseSurvival.denseSnapshotRestorablePrefix(
                    lcp: lcp,
                    snapshotCount: candidate.tokens.count,
                    promptCount: promptTokens.count)
            } else {
                // Hybrid/recurrent: one indivisible state blob, whole only.
                // Require the new prompt to contain it entirely AND leave >= 1
                // token to decode for fresh logits.
                restorable = ReuseSurvival.snapshotRestorablePrefix(
                    lcp: lcp,
                    snapshotCount: candidate.tokens.count,
                    promptCount: promptTokens.count)
            }
            if let r = restorable, r > 0 {
                if best == nil || r > best!.restorable {
                    best = (candidate: candidate, restorable: r)
                }
            } else if bestMiss == nil || lcp > bestMiss!.lcp {
                bestMiss = (candidate: candidate, lcp: lcp)
            }
        }
        guard let chosen = best else {
            llama_memory_clear(memory, false)
            if let miss = bestMiss {
                let desc = ReuseSurvival.snapshotMissDescription(
                    lcp: miss.lcp, snapshotCount: miss.candidate.tokens.count,
                    promptCount: promptTokens.count)
                FileLogger.shared.info("KV snapshot unusable — \(desc) [\(miss.candidate.kind)]; full decode")
            } else {
                FileLogger.shared.info("KV snapshot unusable — no snapshot to restore (prompt \(promptTokens.count)); full decode")
            }
            return 0
        }

        let candidate = chosen.candidate
        let restorable = chosen.restorable
        // Start from a clean cache, then load the saved prompt state into seq 0.
        llama_memory_clear(memory, false)
        if let data = candidate.memory {
            let nread = data.withUnsafeBytes { raw -> Int in
                guard let base = raw.bindMemory(to: UInt8.self).baseAddress else { return 0 }
                return llama_state_seq_set_data(context, base, data.count, 0)
            }
            guard nread > 0 else {
                FileLogger.shared.warn("KV \(candidate.kind) memory snapshot load failed (nread \(nread)); full decode")
                llama_memory_clear(memory, false)
                if candidate.kind == "anchor" {
                    discardAnchorSnapshot(removeDisk: false)
                } else {
                    snapshotMemoryData = nil
                    hasSnapshot = false
                    snapshotTokens = []
                }
                return 0
            }
        } else if let blobPath = candidate.blobPath {
            var loaded = [llama_token](repeating: 0, count: candidate.tokens.count)
            var nOut = 0
            let nread = llama_state_seq_load_file(context, blobPath, 0,
                                                  &loaded, candidate.tokens.count, &nOut)
            guard nread > 0, nOut == candidate.tokens.count else {
                FileLogger.shared.warn("KV snapshot load failed (nread \(nread), nOut \(nOut)); full decode")
                llama_memory_clear(memory, false)
                if candidate.kind == "anchor", let sha = candidate.sha {
                    removeSnapshotFiles(cacheKey: anchorCacheKey(sha), blobPath: blobPath)
                    discardAnchorSnapshot(removeDisk: false)
                } else {
                    discardPromptSnapshot()
                }
                return 0
            }
        } else {
            llama_memory_clear(memory, false)
            FileLogger.shared.warn("KV snapshot has no storage payload; full decode")
            return 0
        }
        if supportsPartialCacheReuse, restorable < candidate.tokens.count {
            guard llama_memory_seq_rm(memory, 0, llama_pos(restorable), -1) else {
                FileLogger.shared.warn("KV snapshot prefix trim failed at \(restorable)/\(candidate.tokens.count); full decode")
                llama_memory_clear(memory, false)
                return 0
            }
        }
        let anchorNote = candidate.sha.map { ", sha \($0.prefix(12))" } ?? ""
        FileLogger.shared.debug("KV snapshot restored (\(restorable) tokens, prompt \(promptTokens.count), \(candidate.kind)\(anchorNote)); decoding \(promptTokens.count - restorable) new")
        return restorable
    }

    /// Persists the current live sequence state for a later app launch. Used
    /// for dense models (hybrid models already write their stable pre-primer
    /// snapshot every turn): a normal dense turn only lives in RAM, so without
    /// this a stop/relaunch lost the whole prefix. Must run on the serial
    /// inference queue, when no generation is in flight. No-op if tracking was
    /// invalidated (failed/cancelled prompt) or the context is invalid.
    func persistPromptSnapshotIfNeeded() {
        guard supportsPartialCacheReuse, contextValid, !cachedTokenIds.isEmpty else { return }
        savePromptSnapshot(cachedTokenIds)
    }

    /// Explicit Save State action: persist the live sequence state to disk under
    /// the manual key. Always disk-backed (even when automatic snapshots use
    /// RAM) and never consulted automatically at launch.
    @discardableResult
    func saveManualSnapshot() -> Bool {
        guard contextValid, !cachedTokenIds.isEmpty else {
            FileLogger.shared.warn("manual snapshot save skipped — no live prompt state to save")
            return false
        }
        guard let path = writeDiskSnapshot(cachedTokenIds,
                                           cacheKey: manualSnapshotKey,
                                           metadataPath: metadataPath(for: manualSnapshotKey),
                                           prefixSHA: nil) else {
            return false
        }
        FileLogger.shared.info("manual snapshot saved (\(cachedTokenIds.count) tokens, \(path))")
        return true
    }

    /// Explicit Load Saved State action: restore the manual disk snapshot into
    /// the current context. Never called at engine init, so a relaunch always
    /// waits for the user to tap Load.
    @discardableResult
    func loadManualSnapshot() -> Bool {
        guard contextValid else {
            FileLogger.shared.warn("manual snapshot load failed — no valid context")
            return false
        }
        let metaPath = metadataPath(for: manualSnapshotKey)
        guard let data = try? Data(contentsOf: URL(fileURLWithPath: metaPath)),
              let meta = PromptSnapshotSpec.decodeMetadata(data, expectedCacheKey: manualSnapshotKey) else {
            FileLogger.shared.info("manual snapshot load — no saved state found")
            return false
        }
        guard let blobURL = validateBlob(meta, metadataPath: metaPath) else { return false }
        guard let memory = llama_get_memory(context) else { return false }
        llama_memory_clear(memory, false)
        let count = meta.tokens.count
        var loaded = [llama_token](repeating: 0, count: count)
        var nOut = 0
        let nread = llama_state_seq_load_file(context, blobURL.path, 0, &loaded, count, &nOut)
        guard nread > 0, nOut == count else {
            FileLogger.shared.warn("manual snapshot load failed (nread \(nread), nOut \(nOut))")
            llama_memory_clear(memory, false)
            return false
        }
        cachedTokenCount = count
        cachedTokenIds = loaded
        draftResidentTokens = []
        draftPromptBoundaryH = [:]
        FileLogger.shared.info("manual snapshot loaded (\(count) tokens, \(meta.blobBytes) bytes) — cache active")
        return true
    }

    /// Token length of the prompt's "stable prefix" — everything up to (but not
    /// including) the final assistant generation primer the chat template
    /// appends. Excluding the primer from the hybrid/recurrent snapshot is what
    /// makes that snapshot a strict prefix of the next turn's prompt (the primer
    /// is replaced by the real assistant message next turn). Returns the full
    /// length when no primer boundary is found; `PromptBoundary.snapshotBoundary`
    /// then holds the last token back so the save is still a strict prefix.
    /// Re-tokenizes the prefix and takes the common-prefix length
    /// with `promptTokens` to stay robust against BPE boundary drift.
    private func stablePrefixLength(prompt: String, promptTokens: [llama_token]) -> Int {
        guard let r = prompt.range(of: "<|im_start|>assistant", options: .backwards) else {
            return promptTokens.count
        }
        // Fast path: tokenize only the short tail that starts at the final
        // primer and verify it is the exact token suffix of the whole prompt.
        // A special token starts the tail, so BPE cannot merge across the
        // boundary; a mismatch (a tokenizer that splits the tail differently)
        // falls back to the full-prefix tokenization below. This avoids
        // re-tokenizing the entire multi-thousand-token prompt every turn.
        let tail = String(prompt[r.lowerBound...])
        if let tailTokens = try? tokenize(tail, addBOS: false),
           let n = PromptBoundary.stablePrefixLength(promptTokens: promptTokens,
                                                     tailTokens: tailTokens) {
            return n
        }
        let prefixStr = String(prompt[prompt.startIndex..<r.lowerBound])
        guard let prefixTokens = try? tokenize(prefixStr, addBOS: true), !prefixTokens.isEmpty else {
            return promptTokens.count
        }
        let maxN = min(prefixTokens.count, promptTokens.count)
        var n = 0
        while n < maxN && prefixTokens[n] == promptTokens[n] { n += 1 }
        return n
    }

    /// Generates a completion for the given (already chat-formatted) prompt,
    /// retrying once when the engine's Metal backend fails mid-decode.
    ///
    /// `llama_decode` returns non-zero when the GPU discards our command buffers —
    /// observed on device as `kIOGPUCommandBufferCallbackErrorInnocentVictim`
    /// ("victim of GPU error/recovery"): the GPU was reset by something outside
    /// this process and our work was collateral damage. The decode sites call
    /// `recoverFromDecodeFailure()`, which rebuilds the context, so by the time the
    /// error arrives here the engine is healthy and only the in-flight prompt was
    /// lost. Retrying is transparent while the caller has seen nothing and
    /// impossible once it has (delivered text cannot be taken back) — which is
    /// exactly what `DecodeRetry` decides. Without this, a transient GPU fault
    /// surfaced to the client as a 500 for a turn that would have succeeded.
    func generate(prompt: String,
                  maxTokens: Int,
                  params: SamplingParams,
                  recreateDueAfterGeneration: Bool = false,
                  sessionAnchor: SessionAnchorRequest? = nil,
                  onToken: ((String) -> Bool)? = nil) throws -> GenerationResult {
        var retriesSoFar = 0
        // Count what the caller has already been handed, so a retry can never
        // duplicate delivered text.
        var tokensEmitted = 0
        let countedOnToken: ((String) -> Bool)? = onToken.map { deliver in
            { text in
                if !text.isEmpty { tokensEmitted += 1 }
                return deliver(text)
            }
        }
        while true {
            do {
                return try generateOnce(prompt: prompt, maxTokens: maxTokens,
                                        params: params,
                                        recreateDueAfterGeneration: recreateDueAfterGeneration,
                                        sessionAnchor: sessionAnchor,
                                        onToken: countedOnToken)
            } catch {
                guard DecodeRetry.shouldRetry(isDecodeFailure: Self.isRecoverableDecodeFailure(error),
                                              retriesSoFar: retriesSoFar,
                                              tokensEmitted: tokensEmitted) else {
                    throw error
                }
                retriesSoFar += 1
                FileLogger.shared.warn("generate: decode failed with nothing delivered — retrying on the recovered context (\(retriesSoFar)/\(DecodeRetry.maxRetries))")
            }
        }
    }

    /// One generation attempt — no retry, see `generate`.
    /// `onToken` is called for each decoded piece; return `false` to stop early.
    private func generateOnce(prompt: String,
                  maxTokens: Int,
                  params: SamplingParams,
                  recreateDueAfterGeneration: Bool,
                  sessionAnchor: SessionAnchorRequest? = nil,
                  onToken: ((String) -> Bool)? = nil) throws -> GenerationResult {

        // A prior recreateContext() may have failed and left no live context.
        // Fail fast with a clear error instead of decoding into a freed pointer.
        guard contextValid else {
            FileLogger.shared.error("generate called with no valid context (recreate previously failed)")
            throw InferenceError.contextInit
        }

        // The server is stopping: don't spend seconds tokenizing a prompt whose
        // decode is about to be cancelled anyway.
        if isCancellationRequested {
            FileLogger.shared.debug("generate: cancelled before tokenize (server stopping)")
            throw InferenceError.cancelled
        }
        loadPersistedPromptSnapshotIfNeeded()

        let promptTokens = try tokenize(prompt, addBOS: true)
        guard !promptTokens.isEmpty else { throw InferenceError.tokenize }

        // Fail fast when the prompt leaves no room for a usable response:
        // otherwise the engine emits a token or two, hits the context wall,
        // and the client sees a bogus finish_reason "length" truncation.
        if let headroomMessage = ContextHeadroom.check(promptTokens: promptTokens.count,
                                                       contextSize: contextSize) {
            FileLogger.shared.warn("generate: refusing prompt — \(headroomMessage)")
            throw InferenceError.contextTooFull(headroomMessage)
        }

        // --- Session prefix anchor (system prompt + skills block) -------------
        // pi/opencode send the reusable system prompt/skills block on the first
        // request of a conversation. The SHA of its stable head names an anchor
        // snapshot that stops a little before the system-prefix tail; later
        // requests can restore it even when the live cache was cleared, a new
        // session/compaction replaced the history, or the client changed only
        // trailing system text (e.g. an MCP connection note).
        var anchorSaveLen = 0
        var anchorRequestSHA: String? = nil
        var anchorNeedsSave = false
        var anchorIsFirstRequest = false
        if let request = sessionAnchor {
            let maxLCP = min(request.prefixTokens.count, promptTokens.count)
            var lcp = 0
            while lcp < maxLCP && request.prefixTokens[lcp] == promptTokens[lcp] { lcp += 1 }
            if lcp == request.prefixTokens.count, lcp > 0, lcp < promptTokens.count {
                anchorSaveLen = PromptSessionSpec.anchorSaveLength(prefixCount: lcp)
                anchorRequestSHA = request.headSHA
                anchorIsFirstRequest = request.firstRequest
                let hadAnchor = prepareAnchorSnapshot(headSHA: request.headSHA,
                                                      requestPrefix: request.prefixTokens)
                // Save only when this head has no usable anchor. A compatible
                // anchor is never replaced: on a hybrid cache a *shorter*
                // anchor is usable by every later prompt that extends it,
                // while a longer one is unusable for any shorter prompt, so
                // growing it would trade hit rate for a few tokens.
                let storedAnchorIsLonger = !hadAnchor && hasAnchorSnapshot
                    && anchorTokens.count > request.prefixTokens.count
                anchorNeedsSave = anchorSaveLen > 0 && !hadAnchor && !storedAnchorIsLonger
                if request.firstRequest {
                    FileLogger.shared.info("first request session prefix detected (sha \(request.headSHA.prefix(12)), \(lcp) prefix tokens, anchor \(anchorSaveLen), prompt \(promptTokens.count))")
                }
                if anchorNeedsSave {
                    FileLogger.shared.info("KV session anchor will be generated and saved (sha \(request.headSHA.prefix(12)), \(anchorSaveLen) tokens)")
                }
            } else {
                FileLogger.shared.debug("session anchor ignored — prefix mismatch at token \(lcp) (anchor \(request.prefixTokens.count), prompt \(promptTokens.count))")
            }
        }

        // --- KV cache prefix reuse --------------------------------------------
        // Reuse the largest shared *token* prefix between this prompt and what is
        // already in the KV cache, then re-decode only the divergent suffix. The
        // KV cache is keyed by token position, so token IDs are authoritative —
        // a text-prefix check is both weaker and forces all-or-nothing reuse.
        //
        // For an agent loop (e.g. OpenCode) that resends a growing
        // system+history prefix on every turn, this keeps the long shared prefix
        // (often thousands of tokens) cached and only decodes the new tail —
        // turning a multi-second prompt decode into a near-instant one. Upstream
        // llama-server uses the same common-prefix + seq_rm strategy.
        var reuseLen = 0
        // True when the hybrid cache itself (not the on-disk snapshot) already
        // holds the prompt prefix. When it does and no recreate is due, the
        // per-turn snapshot save is unnecessary — see
        // `ReuseSurvival.hybridSnapshotSaveNeeded`.
        var didReuseLiveCache = false
        // A recreated context has a genuinely empty KV cache even though
        // `cachedTokenIds` may still be populated (it survived the recreate).
        // Track whether the live cache actually holds anything so we don't
        // attempt seq_rm against an empty cache (or, worse, skip decoding a
        // prefix the fresh context does not have). `recreateContext()` now
        // clears `cachedTokenIds`, but keep this check defensive.
        let liveCacheHasTokens = !cachedTokenIds.isEmpty
        if let memory = llama_get_memory(context) {
            if !supportsPartialCacheReuse {
                // Hybrid/recurrent model: a KV suffix can't be trimmed, so prefix
                // reuse via seq_rm is impossible. But when the live cache already
                // *is* a strict prefix of the new prompt there is nothing to
                // trim — keep it and skip the snapshot's disk round-trip. Only
                // when that isn't the case fall back to the previous prompt's
                // sequence state (or a full clear + re-decode).
                if let liveLen = ReuseSurvival.liveHybridReuseLen(
                    cachedTokens: cachedTokenIds,
                    promptTokens: promptTokens,
                    seqPosMin: Int(llama_memory_seq_pos_min(memory, 0)),
                    seqPosMax: Int(llama_memory_seq_pos_max(memory, 0)),
                    hybridFullAttention: hybridFullAttention) {
                    reuseLen = liveLen
                    didReuseLiveCache = true
                    FileLogger.shared.debug("KV live cache reused fully (hybrid, \(reuseLen) tokens, prompt \(promptTokens.count))")
                } else {
                    reuseLen = restorePromptSnapshot(for: promptTokens, memory: memory,
                                                     anchorSHAForRequest: anchorRequestSHA)
                }
            } else if !liveCacheHasTokens,
                      hasSnapshot || (anchorRequestSHA != nil && hasAnchorSnapshot) {
                // Dense model on a fresh context (just recreated): the KV cache is
                // empty but the persisted/in-memory prompt snapshot survived, so
                // restore it instead of re-decoding the whole prompt. Falls
                // through to the empty-cache clear below if nothing applies.
                reuseLen = restorePromptSnapshot(for: promptTokens, memory: memory,
                                                 anchorSHAForRequest: anchorRequestSHA)
                if reuseLen > 0 {
                    FileLogger.shared.debug("KV snapshot restored after recreate (\(reuseLen) tokens, prompt \(promptTokens.count))")
                }
                if reuseLen == 0 {
                    // Snapshot couldn't be applied (or none survived) — the fresh
                    // context's cache is already empty, so just start decoding.
                    FileLogger.shared.debug("KV cache cold after recreate (no usable snapshot); full decode")
                }
            } else {
                // Longest common prefix of the cached tokens and the new prompt,
                // clamped to what the live cache actually holds. MTP preservation
                // now extends `cachedTokenIds` into generated text, so the tracked
                // count is load-bearing: never trust more than `seq_pos_max + 1`,
                // and treat an evicted front (`seq_pos_min > 0`) as unusable.
                let posMin = Int(llama_memory_seq_pos_min(memory, 0))
                let posMax = Int(llama_memory_seq_pos_max(memory, 0))
                let liveCount = MtpKVPlan.liveResidentCount(posMin: posMin, posMax: posMax)
                let maxLCP = min(min(cachedTokenIds.count, promptTokens.count), liveCount)
                var lcp = 0
                while lcp < maxLCP && cachedTokenIds[lcp] == promptTokens[lcp] { lcp += 1 }
                // Always leave at least one prompt token to decode so the forward
                // pass produces fresh logits to sample the first new token from.
                if lcp >= promptTokens.count { lcp = promptTokens.count - 1 }

                if lcp <= 0 {
                    let fallbackReuse = (hasSnapshot || (anchorRequestSHA != nil && hasAnchorSnapshot))
                        ? restorePromptSnapshot(for: promptTokens, memory: memory,
                                                anchorSHAForRequest: anchorRequestSHA)
                        : 0
                    if fallbackReuse > 0 {
                        reuseLen = fallbackReuse
                    } else {
                        llama_memory_clear(memory, false)
                        FileLogger.shared.debug("KV cache cleared (no shared prefix; last cached \(cachedTokenIds.count), live \(liveCount))")
                    }
                } else if llama_memory_seq_rm(memory, 0, llama_pos(lcp), -1) {
                    // Drop the diverging suffix [lcp, end) and any rows beyond the
                    // tracked prefix, even on a full reuse (no-op then). Dense
                    // caches always support this trim.
                    reuseLen = lcp
                    if lcp == cachedTokenIds.count && lcp == liveCount {
                        FileLogger.shared.debug("KV cache reused fully (\(reuseLen) tokens, prompt \(promptTokens.count))")
                    } else {
                        FileLogger.shared.debug("KV cache reused (\(reuseLen)/\(cachedTokenIds.count) tracked, live \(liveCount), prompt \(promptTokens.count))")
                    }
                } else {
                    // Partial removal unsupported by this cache type — start fresh.
                    // seq_pos_min > 0 means the cache already evicted the prefix we
                    // tried to keep (SWA/recurrent), the documented reason seq_rm
                    // returns false here.
                    llama_memory_clear(memory, false)
                    FileLogger.shared.warn("KV cache partial-rm failed at lcp \(lcp) [seq_pos_min \(posMin), seq_pos_max \(posMax)]; cleared (last cached \(cachedTokenIds.count))")
                }
            }
        } else {
            FileLogger.shared.warn("llama_get_memory returned nil — KV cache NOT cleared")
        }

        // The session anchor is missing but the reused cache already covers
        // its prefix. Rewind to the anchor boundary so the save below captures
        // exactly the system/skills prefix state: dense caches trim with
        // seq_rm; hybrid caches are indivisible and must clear/re-decode.
        if anchorNeedsSave, anchorSaveLen > 0, reuseLen >= anchorSaveLen {
            if supportsPartialCacheReuse,
               let memory = llama_get_memory(context),
               llama_memory_seq_rm(memory, 0, llama_pos(anchorSaveLen), -1) {
                reuseLen = anchorSaveLen
            } else {
                if let memory = llama_get_memory(context) {
                    llama_memory_clear(memory, false)
                }
                reuseLen = 0
                didReuseLiveCache = false
            }
        }

        // Build the sampler chain. Order mirrors llama.cpp's default pipeline:
        // penalties -> top_k -> top_p -> min_p -> temperature -> distribution.
        var samplerParams = llama_sampler_chain_default_params()
        samplerParams.no_perf = true
        let sampler = llama_sampler_chain_init(samplerParams)
        defer { llama_sampler_free(sampler) }

        // Repetition penalties apply regardless of temperature. The same
        // decision feeds pureGreedy below, so the chain and the greedy fast
        // path cannot drift apart.
        let addPenalties = MtpSpec.hasPenalties(repeatPenalty: params.repeatPenalty,
                                                frequencyPenalty: params.frequencyPenalty,
                                                presencePenalty: params.presencePenalty)
        if addPenalties {
            llama_sampler_chain_add(sampler, llama_sampler_init_penalties(
                llama_vocab_n_tokens(vocab), params.repeatLastN, params.repeatPenalty,
                params.frequencyPenalty, params.presencePenalty))
        }

        if params.temperature <= 0 {
            // Greedy: deterministic argmax, ignores top_k/top_p/min_p.
            llama_sampler_chain_add(sampler, llama_sampler_init_greedy())
        } else {
            if params.topK > 0 {
                llama_sampler_chain_add(sampler, llama_sampler_init_top_k(params.topK))
            }
            llama_sampler_chain_add(sampler, llama_sampler_init_top_p(params.topP, 1))
            if params.minP > 0 {
                llama_sampler_chain_add(sampler, llama_sampler_init_min_p(params.minP, 1))
            }
            llama_sampler_chain_add(sampler, llama_sampler_init_temp(params.temperature))
            llama_sampler_chain_add(sampler, llama_sampler_init_dist(params.seed))
        }

        // Pure greedy (no penalties): take the vDSP argmax of the logits row
        // instead of llama_sampler_sample, which copies all n_vocab logits
        // into a candidate array and scans them in scalar code. Same token,
        // first maximum on a tie, and greedy's accept is a no-op, so the
        // output is bit-identical (MtpSpec.isPureGreedy). A row without
        // logits yields -1 (sampler_error) instead of being sampled.
        let pureGreedy = MtpSpec.isPureGreedy(temperature: params.temperature,
                                              hasPenalties: addPenalties)
        let vocabSize = Int(llama_vocab_n_tokens(vocab))
        func sampleTarget(_ idx: Int32) -> llama_token {
            guard pureGreedy else { return llama_sampler_sample(sampler, context, idx) }
            guard let logits = llama_get_logits_ith(context, idx) else { return -1 }
            return MtpSpec.argmax(row: UnsafeBufferPointer(start: logits, count: vocabSize))
        }

        // Cache and error recovery: if anything below fails, the llama context's
        // internal position counter and KV cache may be in an undefined state
        // (partial prompt decode and/or partial generation).  Invalidate the
        // tracking so the next call always clears the cache and starts fresh.
        var generationSucceeded = false
        // Distinguishes a shutdown abort (expected, logged at debug) from a real
        // failure (logged as an error) in the defer below.
        var cancelledForShutdown = false
        defer {
            if !generationSucceeded {
                if cachedTokenCount > 0 || !cachedTokenIds.isEmpty {
                    if cancelledForShutdown {
                        FileLogger.shared.debug("generation cancelled by shutdown — cache tracking invalidated")
                    } else {
                        FileLogger.shared.error("generation failed — cache tracking invalidated")
                    }
                }
                cachedTokenCount = 0
                cachedTokenIds = []
            }
        }

        let genStart = CFAbsoluteTimeGetCurrent()
        // Decode the prompt. Breadcrumb first: a too-long prompt or a native
        // abort here would otherwise kill the process with no trace.
        FileLogger.shared.debug("decoding prompt (\(promptTokens.count) tokens, ctx \(contextSize), batch \(batchSize))")
        if promptTokens.count >= contextSize {
            // A prompt that cannot fit at all is an input error, not an engine
            // failure — `ContextHeadroom.check` above normally rejects this with a
            // headroom-aware message, so this is the backstop. It must NOT be
            // `.decode`, which now means "the backend wedged and was rebuilt".
            throw InferenceError.contextTooFull(
                "Prompt is \(promptTokens.count) tokens but the context window is only \(contextSize) tokens.")
        }
        // A single llama_decode must NOT exceed n_batch or llama.cpp aborts
        // (ggml_abort/SIGABRT), so feed the prompt in batchSize-sized chunks.
        // Positions auto-continue across calls from the context's KV state.
        // The batch from llama_batch_get_one points INTO this buffer, so the
        // decode must happen while the pointer is valid (inside the closure).
        var tokens = promptTokens
        let total = tokens.count

        // Token count of the last prompt chunk decoded. The target's unmasked
        // nextn hidden states are indexed by token offset WITHIN the last
        // llama_decode batch, so the last prompt token's h is row
        // `lastChunkCount - 1`, not row 0.
        var lastChunkCount = 0

        // MTP: the draft context must see the prompt too (see
        // mirrorPromptChunkIntoDraft). Skipped when the draft shares the
        // target's memory (llama.cpp keeps ctx_other only for such models): the
        // draft then already sees the target's KV, the same `is_mem_shared`
        // rule as upstream draft-mtp.
        // The draft KV is kept across generations. When the target reuses a
        // prefix [0, reuseLen) that the draft also holds (same tokens, per
        // draftResidentTokens), trim the draft to that prefix and mirror only
        // the rest. Otherwise start the draft empty: a draft row is only
        // useful if it was computed from the same tokens.
        let draftSharesTargetMemory = mtpContext.map {
            cllama_get_ctx_other(UnsafeMutableRawPointer($0)) == UnsafeMutableRawPointer(context)
        } ?? false
        var mirrorPrompt = mtpEnabled && mtpContext != nil && !draftSharesTargetMemory
        var draftPrefillH = [Float](repeating: 0, count: max(0, nEmbd))
        let draftMemory = mirrorPrompt ? mtpContext.flatMap { llama_get_memory($0) } : nil
        // Whether the draft ends up holding the whole prompt from position 0.
        var draftHoldsPrompt = false
        if let dmem = draftMemory {
            // `reuseLen` can extend into the generated rows that target-KV
            // preservation keeps, so compare against the draft's *resident*
            // tokens, not just the last prompt. A mismatch (or a draft that
            // holds fewer rows) means it cannot be trimmed to the reused
            // prefix, and mirroring only [reuseLen, total) would leave a
            // position gap, so start it empty instead.
            if let start = MtpKVPlan.draftReuseLen(reuseLen: reuseLen,
                                                   draftTokens: draftResidentTokens,
                                                   promptTokens: promptTokens),
               llama_memory_seq_rm(dmem, 0, llama_pos(start), -1) {
                draftHoldsPrompt = true
                if let h = draftPromptBoundaryH[reuseLen], h.count == draftPrefillH.count { draftPrefillH = h }
            } else {
                llama_memory_clear(dmem, false)
                draftHoldsPrompt = reuseLen == 0
            }
        }
        draftResidentTokens = []
        draftPromptBoundaryH = [:]
        var boundaryH: [Int: [Float]] = [:]
        // Carry the kept prefix's boundary h forward, so it survives a turn
        // whose decodeRange(reuseLen, stableLen) is empty.
        if draftHoldsPrompt && reuseLen > 0 { boundaryH[reuseLen] = draftPrefillH }

        // Hybrid/recurrent snapshot boundary, computed before decoding so long
        // prefills can checkpoint their stable prefix on cancellation/pause.
        // Never covers the trailing assistant primer (see snapshotBoundary).
        let saveSnapshotBoundary = !supportsPartialCacheReuse &&
            ReuseSurvival.hybridSnapshotSaveNeeded(
                recreateDue: recreateDueAfterGeneration,
                liveCacheReused: didReuseLiveCache)
        var stableSnapshotLen = 0
        if saveSnapshotBoundary {
            var stableLen = max(reuseLen,
                                min(total, stablePrefixLength(prompt: prompt,
                                                              promptTokens: promptTokens)))
            stableLen = PromptBoundary.snapshotBoundary(stablePrefix: stableLen, total: total)
            stableSnapshotLen = stableLen
        }
        var lastPrefillCheckpoint = reuseLen
        let prefillCheckpointInterval = 16_384
        func savePrefillCheckpoint(_ decoded: Int) {
            guard !supportsPartialCacheReuse,
                  stableSnapshotLen > reuseLen,
                  decoded > lastPrefillCheckpoint,
                  decoded < stableSnapshotLen else { return }
            // Finish the just-decoded chunk's GPU work before serializing state.
            synchronizeGPUContexts()
            savePromptSnapshot(Array(promptTokens[0..<decoded]))
            lastPrefillCheckpoint = decoded
        }

        // Decodes the token range [lo, hi) in n_batch-sized chunks. Throws (after
        // recovery) on a decode failure. The prompt is split only at snapshot
        // save boundaries below — never affecting what the model finally sees.
        func decodeRange(_ lo: Int, _ hi: Int) throws {
            var off = lo
            while off < hi {
                // Shutdown/pause check BETWEEN chunks: a single llama_decode
                // cannot be interrupted, but Stop must not wait for the whole
                // prompt, and backgrounding should stop before the next chunk.
                // Cache tracking is invalidated by the defer above.
                if !waitWhilePausedOrCancelled(beforeWait: { savePrefillCheckpoint(off) }) {
                    savePrefillCheckpoint(off)
                    cancelledForShutdown = true
                    FileLogger.shared.debug("prompt decode cancelled at \(off)/\(hi) (server stopping)")
                    throw InferenceError.cancelled
                }
                let count = min(batchSize, hi - off)
                let status = tokens.withUnsafeMutableBufferPointer { buf -> Int32 in
                    let chunk = buf.baseAddress!.advanced(by: off)
                    var logits = [Int8](repeating: 0, count: count)
                    logits[count - 1] = 1
                    return logits.withUnsafeMutableBufferPointer { logitsBuf in
                        let batch = llama_batch(
                            n_tokens: Int32(count),
                            token: chunk,
                            embd: nil,
                            pos: nil,
                            n_seq_id: nil,
                            seq_id: nil,
                            logits: logitsBuf.baseAddress
                        )
                        return llama_decode(context, batch)
                    }
                }
                guard status == 0 else {
                    recoverFromDecodeFailure()
                    throw InferenceError.decode
                }
                lastChunkCount = count
                if mirrorPrompt {
                    func mirror() -> Bool {
                        tokens.withUnsafeBufferPointer { buf in
                            mirrorPromptChunkIntoDraft(buf.baseAddress!.advanced(by: off), start: off,
                                                       count: count, carryH: &draftPrefillH)
                        }
                    }
                    var ok = mirror()
                    if !ok, let dmem = draftMemory {
                        // Transient decode failure: retry once on an empty
                        // draft (which accepts any start position).
                        llama_memory_clear(dmem, false)
                        draftHoldsPrompt = false
                        ok = mirror()
                    }
                    if !ok {
                        // Leave the draft EMPTY, never with a gap: a gap makes
                        // every later draft decode fail the position check, so
                        // MTP would silently stop drafting for this generation.
                        FileLogger.shared.warn("MTP: mirroring prompt into the draft context failed at \(off); drafts may degrade")
                        if let dmem = draftMemory { llama_memory_clear(dmem, false) }
                        draftHoldsPrompt = false
                        mirrorPrompt = false
                    }
                }
                off += count
                // Long cold prefills (e.g. a 65k OpenCode prompt) can be
                // interrupted by Stop or background termination. Checkpoint the
                // stable prefix periodically so the work is restorable later.
                if PromptSnapshotSpec.checkpointDue(decoded: off,
                                                    lastCheckpoint: lastPrefillCheckpoint,
                                                    interval: prefillCheckpointInterval) ||
                    isPausedOrCancellationPending {
                    savePrefillCheckpoint(off)
                }
            }
            if mirrorPrompt && hi > lo { boundaryH[hi] = draftPrefillH }
        }

        // Prompt-decode save boundaries. Two optional saves land mid-prefill:
        // the session anchor (system/skills prefix) the first time its SHA is
        // seen, and the hybrid stable-prefix automatic snapshot (below, which
        // must exclude the trailing generation primer so the next turn can
        // restore it whole). Decode up to each boundary so each state is
        // captured at the exact token position; always finish through `total`.
        var boundaries: [Int] = []
        let saveAnchorAt: Int? = (anchorNeedsSave && anchorRequestSHA != nil && anchorSaveLen > 0)
            ? anchorSaveLen : nil
        if let b = saveAnchorAt, b >= reuseLen, b <= total { boundaries.append(b) }
        let saveAutoAt: Int? = (!supportsPartialCacheReuse && saveSnapshotBoundary && stableSnapshotLen > 0)
            ? stableSnapshotLen : nil
        if let b = saveAutoAt, b >= reuseLen, b <= total { boundaries.append(b) }
        boundaries = Array(Set(boundaries)).sorted()

        var cursor = reuseLen
        var anchorSaved = false
        var autoSnapshotSaved = false
        for boundary in boundaries {
            if boundary > cursor {
                try decodeRange(cursor, boundary)
                cursor = boundary
            }
            if let b = saveAnchorAt, boundary == b, !anchorSaved,
               let sha = anchorRequestSHA {
                if saveAnchorSnapshot(Array(promptTokens[0..<b]), headSHA: sha) {
                    anchorSaved = true
                    if anchorIsFirstRequest {
                        FileLogger.shared.info("first request session anchor saved (sha \(sha.prefix(12)), \(b) tokens, disk)")
                    }
                } else {
                    FileLogger.shared.warn("KV session anchor save failed (sha \(sha.prefix(12)), \(b) tokens)")
                }
            }
            if let b = saveAutoAt, boundary == b, !autoSnapshotSaved {
                savePromptSnapshot(Array(promptTokens[0..<b]))
                autoSnapshotSaved = true
            }
        }
        if cursor < total {
            try decodeRange(cursor, total)
        }
        if !supportsPartialCacheReuse && !saveSnapshotBoundary {
            // No snapshot to write at the boundary, so a split would only add
            // another llama_decode (a full weight pass over the tail) for the
            // primer tokens. Decode the delta in one batch instead.
            FileLogger.shared.debug("KV snapshot save skipped (live cache reused, no recreate due)")
        }
        if mirrorPrompt && draftHoldsPrompt {
            draftResidentTokens = promptTokens
            draftPromptBoundaryH = boundaryH
        }

        // Diagnostic: how does the formatted prompt end? It should include the
        // assistant generation header (e.g. "<|im_start|>assistant").
        let promptTail = String(prompt.suffix(180)).replacingOccurrences(of: "\n", with: "\\n")
        FileLogger.shared.verbose("prompt tail: …\(promptTail)")

        // The prompt's last llama_decode returns before its GPU work is done;
        // the first output read would wait for it, which the plain path does
        // after starting the gen clock and the MTP path before. Wait here
        // instead, so prefill owns its whole GPU time and the gen clock starts
        // at the same point for both paths. The draft's prompt mirror is
        // prefill work too. Expect plain gen t/s to rise and prefill t/s to
        // drop to their true values: that is the correction, not a regression.
        llama_synchronize(context)
        if mirrorPrompt, let dft = mtpContext { llama_synchronize(dft) }
        let prefillEnd = CFAbsoluteTimeGetCurrent()
        let firstTokenTime = prefillEnd
        // Reset MTP tracking for a fresh generation (closed over by the
        // while-loop below, which has closure capture for its mutable state).
        mtpHeadsActive = false
        mtpAvailabilityChecked = false
        var genTokens = 0  // separate counter for generation timing
        var output = ""
        var pending: [UInt8] = []        // incomplete trailing UTF-8 bytes
        // Text not yet handed to `onToken`, either because it may be the start
        // of a stop string or because it was appended this token. Keeping this
        // separate avoids recomputing `output.count` and slicing from the start
        // of the whole response on every token (both O(output) per token).
        var pendingEmit = ""
        var generated = 0
        var decodedGenerated = 0         // generated tokens actually fed to the KV cache
        var generatedTokenIds: [llama_token] = []
        var finishReason = "length"
        let limit = max(1, maxTokens)
        var earlyStop = false            // a stop string or client cancel ended it
        // Incremental stop matching: only the last `maxStopLength - 1` characters
        // can complete a new match, so neither detection nor the withheld tail
        // scans the whole response (which would be quadratic over a generation).
        var stopScanner = StopScanner(stops: params.stop)

        // Emits any text that is safe to stream now — i.e. everything past the
        // longest tail that could still be the start of a stop string.
        func emitSafe() -> Bool {
            guard let onToken = onToken else { return true }
            let safeCount = pendingEmit.count - stopScanner.heldSuffixLength()
            guard safeCount > 0 else { return true }
            let cut = pendingEmit.index(pendingEmit.startIndex, offsetBy: safeCount)
            let slice = String(pendingEmit[..<cut])
            pendingEmit.removeFirst(safeCount)
            return onToken(slice)
        }

        let mtpCount = mtpOutputCount

        // Shared per-token consumer for both generation paths. Streams the
        // token's text, applies stop strings, and returns false when generation
        // must stop (stop string matched or the client cancelled).
        func consumeToken(_ token: llama_token) -> Bool {
            generatedTokenIds.append(token)
            pending.append(contentsOf: pieceBytes(for: token))
            let decoded = flushDecodableUTF8(&pending)
            if !decoded.isEmpty {
                output += decoded
                if onToken != nil { pendingEmit += decoded }
            }
            generated += 1

            if !decoded.isEmpty, let cut = stopScanner.append(decoded) {
                // `pendingEmit` is a suffix of the untruncated `output`, so the
                // text before the stop that has not been delivered yet is its
                // prefix of length `cut - delivered`. Both counts are computed
                // once, on the stop, not per token.
                if let onToken = onToken {
                    let delivered = output.count - pendingEmit.count
                    let toEmit = max(0, cut - delivered)
                    if toEmit > 0 {
                        let end = pendingEmit.index(pendingEmit.startIndex, offsetBy: toEmit)
                        _ = onToken(String(pendingEmit[..<end]))
                    }
                    pendingEmit = ""
                }
                let cutIndex = output.index(output.startIndex, offsetBy: cut)
                output = String(output[..<cutIndex])
                finishReason = "stop"
                earlyStop = true
                return false
            }
            if emitSafe() == false {
                finishReason = "stopped"
                earlyStop = true
                return false
            }
            return true
        }

        // Copies `nEmbd` (n_embd_out) floats of the next-token hidden state for the
        // given output row out of a context's internal buffer into an owned Swift
        // array (the pointer is invalidated by the next decode). nil if the model
        // does not expose MTP hidden states.
        func copyH(_ ctx: OpaquePointer, _ row: Int32) -> [Float]? {
            guard nEmbd > 0,
                  let p = cllama_get_embeddings_nextn_ith(UnsafeMutableRawPointer(ctx), row)
            else { return nil }
            return Array(UnsafeBufferPointer(start: p, count: nEmbd))
        }

        // Decide whether the speculative MTP path is viable for this generation.
        // The prompt has just been decoded into the target with nextn enabled, so
        // the last row's hidden state must be readable; if not, the model/runtime
        // isn't actually producing MTP states — fall back to plain decoding.
        let lastPromptRow = Int32(max(0, lastChunkCount - 1))
        var usedMtp = mtpEnabled && mtpContext != nil
        if usedMtp && copyH(context, lastPromptRow) == nil {
            FileLogger.shared.warn("MTP: target nextn hidden state unavailable after prompt decode — using plain decoding")
            usedMtp = false
        }

        // Target-KV reuse bookkeeping for the speculative path. `resident` is
        // the number of prompt+generated tokens actually in the target cache;
        // it starts at the prompt and is updated by every normal exit from the
        // round loop. It is published only when the loop finished with a
        // well-defined state AND the live sequence bounds agree
        // (`MtpKVPlan.boundsMatch`) — otherwise the old clear-and-restart path
        // runs, which is always correct.
        var mtpResidentCount = promptTokens.count
        var mtpResidentPublishable = true
        var mtpKVPublished = false
        var mtpPublishedIds: [llama_token]?
        // Whether the draft's resident rows form a gap-free sequence from
        // position 0. A failed draft decode or rollback leaves a hole that the
        // live seq_pos_min/max bounds cannot see, so this flag gates publishing
        // the draft's ids for the next prompt's reuse.
        var draftContiguous = true

        if usedMtp, let dft = mtpContext {
            // ============================ MTP speculative path ====================
            // Two-context depth-N speculative decoding (mirrors llama.cpp's
            // common_speculative_impl_draft_mtp + the server verify/accept driver):
            //   target = `context` (source of truth, normal logits + h_nextn)
            //   draft  = `dft`     (LLAMA_CONTEXT_TYPE_MTP, ctx_other = target)
            // Each round chains up to mtpMaxDraft drafts through the single MTP
            // head — a low-confidence chain link is cut before the deeper link
            // is decoded — and the target verifies [idLast] + drafts in one
            // batch. EVERY emitted token is sampled from the TARGET, so a bad
            // draft can only cost a round (no speed-up) — never corrupt output.
            // A computed draft is always verified: its decode is already paid
            // for, and the verify row is cheaper than the plain decode it would
            // otherwise be replaced by (see MtpSpec.pMin). Positions the draft
            // context is still missing at the end of a round are carried into
            // the next round's draft decode as leading seed rows, so the draft
            // model is read once per round instead of once per row.

            // --- decode helpers (explicit positions; single sequence id 0) ---
            func decodeSingleTarget(_ token: llama_token, _ pos: llama_pos) -> Int32 {
                var batch = llama_batch_init(1, 0, 1)
                batch.n_tokens = 1
                batch.token[0] = token
                batch.pos[0] = pos
                batch.n_seq_id[0] = 1
                batch.seq_id[0]![0] = 0
                batch.logits[0] = 1
                let rc = llama_decode(context, batch)
                llama_batch_free(batch)
                return rc
            }
            func decodeVerify(_ tokens: [llama_token], _ basePos: llama_pos) -> Int32 {
                let n = Int32(tokens.count)
                var batch = llama_batch_init(n, 0, 1)
                batch.n_tokens = n
                for i in 0..<Int(n) {
                    batch.token[i] = tokens[i]
                    batch.pos[i] = basePos + llama_pos(i)
                    batch.n_seq_id[i] = 1
                    batch.seq_id[i]![0] = 0
                    batch.logits[i] = 1
                }
                let rc = llama_decode(context, batch)
                llama_batch_free(batch)
                return rc
            }
            func decodeDraft(_ rows: [(token: llama_token, pos: llama_pos, h: [Float])]) -> Int32 {
                // MTP needs BOTH a token and an embd row per position;
                // llama_batch_init only allocates one of them, so allocate the
                // token buffer if missing.
                let n = Int32(rows.count)
                var batch = llama_batch_init(n, Int32(nEmbd), 1)
                var ownTok: UnsafeMutablePointer<llama_token>? = nil
                if batch.token == nil {
                    ownTok = UnsafeMutablePointer<llama_token>.allocate(capacity: Int(n))
                    batch.token = ownTok
                }
                batch.n_tokens = n
                for (i, row) in rows.enumerated() {
                    batch.token[i] = row.token
                    batch.pos[i] = row.pos
                    batch.n_seq_id[i] = 1
                    batch.seq_id[i]![0] = 0
                    // Only the LAST row exposes logits; read it via index -1
                    // (last output row). Batch index 0 is a seed row with no
                    // logits once seed rows precede it.
                    batch.logits[i] = i == rows.count - 1 ? 1 : 0
                }
                if let base = batch.embd {
                    for (i, row) in rows.enumerated() {
                        row.h.withUnsafeBufferPointer { hb in
                            if let src = hb.baseAddress {
                                base.advanced(by: i * nEmbd).update(from: src, count: nEmbd)
                            }
                        }
                    }
                }
                let rc = llama_decode(dft, batch)
                if let ot = ownTok { batch.token = nil; ot.deallocate() }
                llama_batch_free(batch)
                return rc
            }

            // The most recent draft decode's logits row. Index -1 (the last
            // OUTPUT row), never 0: a non-negative index is a BATCH token index,
            // and once seed rows precede the draft row, batch row 0 has no
            // logits — llama_get_logits_ith returns NULL and
            // llama_sampler_sample would GGML_ASSERT on it.
            func draftLogits() -> UnsafeBufferPointer<Float>? {
                guard let logits = llama_get_logits_ith(dft, -1) else { return nil }
                return UnsafeBufferPointer(start: logits, count: vocabSize)
            }

            // The draft only proposes (the target's real sampler decides what
            // is emitted), so it is a plain greedy argmax. -1 if no logits.
            func sampleDraft() -> llama_token {
                guard let row = draftLogits() else { return -1 }
                return MtpSpec.argmax(row: row)
            }

            // Softmax probability the draft model assigns to `token`. Only
            // consulted when MtpSpec.gateEnabled — i.e. for depth>1 chain
            // links, to cut a link before the deeper one is decoded. The gate
            // is disabled, so a computed draft (including a depth-2 chain
            // link) is always verified, and this vocab-wide softmax
            // (248K exps) is never evaluated.
            func draftConfidence(_ token: llama_token) -> Float {
                guard let row = draftLogits() else { return 0 }
                return MtpSpec.draftConfidence(row: row, token: token)
            }

            // Draft acceptance instrumentation. A round proposes up to
            // mtpMaxDraft tokens; `accepted` counts drafted tokens verified as
            // real (avg depth = accepted / rounds).
            var mtpRounds = 0      // verify rounds that ran a draft
            var mtpHits = 0        // rounds where at least one draft was accepted
            var mtpAccepted = 0    // total drafted tokens verified as real
            var mtpNoDraft = 0     // rounds with no usable draft (plain fallback)
            // Per-phase timing for the round, aggregated into the stats line.
            // A drafted round records its phases whenever the verify
            // decision ran (including rounds that then stop on eog / stop
            // string / limit); fallback rounds record after a completed
            // decode+sample; rounds aborting before either record nothing.
            var phaseStats = MtpPhaseStats()

            // Position in the target where the next "idLast" will be (re-)decoded.
            // The prompt occupies [0, promptTokens.count); generation starts there.
            var nextPos = llama_pos(promptTokens.count)

            // Emitted tokens the draft context is still missing, carried from
            // the previous round and decoded as a prefix of this round's draft
            // decode instead of a separate one-row decode of their own.
            var pendingDraftSeed: [(token: llama_token, pos: llama_pos, h: [Float])] = []

            // Sample the first generated token from the prompt's last-row logits.
            var idLast = sampleTarget(-1)
            // h at the last prompt position (predicts idLast's successor) — pairs
            // with idLast to seed the draft (MTP head input: token x_p + h_{p-1}).
            var pendingH = copyH(context, lastPromptRow) ?? [Float](repeating: 0, count: nEmbd)

            if idLast == -1 {
                finishReason = "sampler_error"
                FileLogger.shared.error("MTP: first llama_sampler_sample returned -1")
            } else if llama_vocab_is_eog(vocab, idLast) {
                finishReason = "eog_immediate"
            } else {
                genTokens += 1
                if consumeToken(idLast) {
                    while generated < limit {
                        if !waitWhilePausedOrCancelled() { finishReason = "stopped"; break }
                        if Int(nextPos) + mtpMaxDraft + 1 >= contextSize { finishReason = "context_full"; break }
                        genTokens += 1
                        let roundStart = CFAbsoluteTimeGetCurrent()
                        let roundDepth = mtpDepthController.choose()
                        // 1) Draft: chain up to mtpMaxDraft tokens through the
                        //    MTP head. The chained draft is self-conditioned
                        //    (its h comes from the draft's own output), so a
                        //    low-confidence link is cut before the deeper link
                        //    is decoded (MtpSpec.pMin); the gate is off (pMin
                        //    0), so every computed draft is verified.
                        var drafts: [llama_token] = []
                        // Positions actually written into the draft context this
                        // round, counting from nextPos. A gated chain-cut still
                        // decodes the rejected link's position, so this — not
                        // `drafts.count` — tells the seed plan below whether a
                        // gap is already populated. Seed rows carried in from a
                        // previous round sit BEFORE nextPos and are not counted.
                        var draftEntries = 0
                        let phaseDraftStart = CFAbsoluteTimeGetCurrent()
                        // Seed rows deferred by the previous round (positions
                        // before `nextPos`) plus this round's own input row, in
                        // ONE draft decode: the draft model is weight-bound, so
                        // two rows cost one weight pass, not two.
                        var draftRows = pendingDraftSeed
                        pendingDraftSeed = []
                        draftRows.append((idLast, nextPos, pendingH))
                        let drc0 = decodeDraft(draftRows)
                        var phaseDraft = CFAbsoluteTimeGetCurrent() - phaseDraftStart
                        var phaseSample: TimeInterval = 0
                        // Wait for the draft's GPU work explicitly (free: the
                        // logits read below would wait anyway) so it is billed
                        // to draft-gpu, not to sample.
                        var phaseDraftGpu: TimeInterval = 0
                        if drc0 == 0 {
                            let phaseDraftGpuStart = CFAbsoluteTimeGetCurrent()
                            llama_synchronize(dft)
                            phaseDraftGpu += CFAbsoluteTimeGetCurrent() - phaseDraftGpuStart
                            draftEntries = 1
                            let phaseDraftSampleStart = CFAbsoluteTimeGetCurrent()
                            let cand0 = sampleDraft()
                            phaseSample += CFAbsoluteTimeGetCurrent() - phaseDraftSampleStart
                            if cand0 != -1, !llama_vocab_is_eog(vocab, cand0), (!MtpSpec.gateEnabled || draftConfidence(cand0) >= MtpSpec.pMin) {
                                drafts.append(cand0)
                                if roundDepth > 1 {
                                    let phaseChainStart = CFAbsoluteTimeGetCurrent()
                                    // Self-conditioning: the draft's own h for
                                    // the row it just decoded (the last row of
                                    // the batch, not row 0 once seeds precede it).
                                    let chainH = copyH(dft, Int32(draftRows.count - 1)) ?? pendingH
                                    let drc1 = decodeDraft([(cand0, nextPos + 1, chainH)])
                                    phaseDraft += CFAbsoluteTimeGetCurrent() - phaseChainStart
                                    if drc1 == 0 {
                                        let phaseChainGpuStart = CFAbsoluteTimeGetCurrent()
                                        llama_synchronize(dft)
                                        phaseDraftGpu += CFAbsoluteTimeGetCurrent() - phaseChainGpuStart
                                        draftEntries = 2
                                        let phaseChainSampleStart = CFAbsoluteTimeGetCurrent()
                                        let cand1 = sampleDraft()
                                        phaseSample += CFAbsoluteTimeGetCurrent() - phaseChainSampleStart
                                        if cand1 != -1, !llama_vocab_is_eog(vocab, cand1), (!MtpSpec.gateEnabled || draftConfidence(cand1) >= MtpSpec.pMin) {
                                            drafts.append(cand1)
                                        }
                                    } else {
                                        // The chained row was not written; the
                                        // draft now has a hole at nextPos+1.
                                        draftContiguous = false
                                    }
                                }
                            }
                        } else {
                            // `nextPos` was never written into the draft, so it
                            // cannot be trimmed/reused as a prefix next turn.
                            draftContiguous = false
                        }

                        // No usable draft -> plain single-token target decode.
                        if drafts.isEmpty {
                            mtpNoDraft += 1
                            let phaseFallbackStart = CFAbsoluteTimeGetCurrent()
                            let fallbackRC = decodeSingleTarget(idLast, nextPos)
                            let phaseVerify = CFAbsoluteTimeGetCurrent() - phaseFallbackStart
                            guard fallbackRC == 0 else {
                                recoverFromDecodeFailure(); throw InferenceError.decode
                            }
                            let phaseFallbackGpuStart = CFAbsoluteTimeGetCurrent()
                            llama_synchronize(context)
                            let phaseVerifyGpu = CFAbsoluteTimeGetCurrent() - phaseFallbackGpuStart
                            let phaseFallbackSampleStart = CFAbsoluteTimeGetCurrent()
                            let s = sampleTarget(0)
                            if s == -1 {
                                finishReason = "sampler_error"
                                mtpResidentPublishable = false
                                break
                            }
                            if llama_vocab_is_eog(vocab, s) {
                                finishReason = "eog"
                                // The fallback decoded `idLast` at `nextPos`
                                // and stopped: that last emitted row stays
                                // resident (unlike a verify round, where the
                                // sampled eog row is rolled back).
                                mtpResidentCount = MtpKVPlan.fallbackStopResident(
                                    roundStartPos: Int(nextPos))
                                break
                            }
                            phaseSample += CFAbsoluteTimeGetCurrent() - phaseFallbackSampleStart
                            pendingH = copyH(context, 0) ?? pendingH
                            idLast = s
                            nextPos += 1
                            mtpResidentCount = Int(nextPos)
                            let phaseEmitStart = CFAbsoluteTimeGetCurrent()
                            let keepGoing = consumeToken(s)
                            let roundEnd = CFAbsoluteTimeGetCurrent()
                            phaseStats.record(draft: phaseDraft, verify: phaseVerify, sample: phaseSample,
                                              draftGpu: phaseDraftGpu, verifyGpu: phaseVerifyGpu,
                                              emit: roundEnd - phaseEmitStart, wall: roundEnd - roundStart)
                            if !keepGoing { break }
                            continue
                        }

                        // 2) Verify: decode [idLast] + drafts in one target batch.
                        let phaseVerifyStart = CFAbsoluteTimeGetCurrent()
                        let verifyRC = decodeVerify([idLast] + drafts, nextPos)
                        let phaseVerify = CFAbsoluteTimeGetCurrent() - phaseVerifyStart
                        guard verifyRC == 0 else {
                            recoverFromDecodeFailure(); throw InferenceError.decode
                        }
                        // Explicit wait (free: the first row's logits read
                        // would wait anyway), billed to verify-gpu, not sample.
                        let phaseVerifyGpuStart = CFAbsoluteTimeGetCurrent()
                        llama_synchronize(context)
                        let phaseVerifyGpu = CFAbsoluteTimeGetCurrent() - phaseVerifyGpuStart

                        // 3) Sample each row's real successor in order, stopping
                        //    at the first row that can't extend the accepted
                        //    prefix (a real that misses its draft, or eog): the
                        //    rows after it are never emitted, so sampling them
                        //    (a full sampler pass over the vocab each) is pure
                        //    waste. MtpSpeculator decides which become generated
                        //    tokens and accepts the shorter `reals`.
                        //    llama_sampler_sample also ACCEPTS each token it
                        //    returns (penalty history). Stopping at the first
                        //    miss keeps that history to exactly the emitted
                        //    tokens (plus a final eog), so the driver must not
                        //    accept them again.
                        let phaseSampleStart = CFAbsoluteTimeGetCurrent()
                        var reals: [llama_token] = []
                        reals.reserveCapacity(drafts.count + 1)
                        var firstStopRow: Int? = nil
                        var sampleFailed = false
                        for k in 0...drafts.count {
                            let r = sampleTarget(Int32(k))
                            if r == -1 { sampleFailed = true; break }
                            reals.append(r)
                            if llama_vocab_is_eog(vocab, r) { firstStopRow = k; break }
                            if k < drafts.count, r != drafts[k] { break }
                        }
                        phaseSample += CFAbsoluteTimeGetCurrent() - phaseSampleStart
                        if sampleFailed {
                            finishReason = "sampler_error"
                            mtpResidentPublishable = false
                            break
                        }

                        // Pure verify decision (acceptance count, position
                        // advance, rollback position, which hidden state to
                        // carry forward). See MtpSpeculator for the invariants.
                        let step = MtpSpeculator.decide(drafts: drafts, reals: reals,
                                                        firstStopRow: firstStopRow,
                                                        nextPos: Int(nextPos))
                        mtpRounds += 1
                        if step.hit { mtpHits += 1 }
                        mtpAccepted += step.accepted

                        // 4) Emit the committed reals in order. A stop-string
                        //    match or the token limit can end generation before
                        //    `step.emitCount`; the KV-preservation path below
                        //    trims both contexts to what was actually emitted.
                        var stopped = false
                        var actualEmitted = 0
                        let phaseEmitStart = CFAbsoluteTimeGetCurrent()
                        for k in 0..<step.emitCount {
                            if generated >= limit { stopped = true; break }
                            actualEmitted += 1
                            if !consumeToken(reals[k]) { stopped = true; break }
                        }
                        let phaseEmit = CFAbsoluteTimeGetCurrent() - phaseEmitStart

                        // Roll back rejected drafts from BOTH contexts (rows
                        // beyond what was emitted; rollback distance <=
                        // mtpMaxDraft -> cheap RS seq_rm on the hybrid target).
                        // When the emit loop stopped early, the trim below uses a
                        // *smaller* position and subsumes this one. Do only one
                        // trim: the recurrent rollback is single-use (`rs_idx`),
                        // so a second seq_rm in the same round fails and leaves
                        // the rejected rows resident.
                        if let rb = step.rollbackPos, !stopped {
                            if let mem = llama_get_memory(context),
                               !llama_memory_seq_rm(mem, 0, llama_pos(rb), -1) {
                                // A failed target trim leaves rejected rows
                                // resident; never publish this prefix.
                                mtpResidentPublishable = false
                            }
                            if let dmem = llama_get_memory(dft) {
                                // If the draft cannot drop the rejected rows it
                                // no longer matches the target's sequence, so it
                                // must not be published for next-turn reuse.
                                if !llama_memory_seq_rm(dmem, 0, llama_pos(rb), -1) {
                                    draftContiguous = false
                                }
                            }
                        }

                        // A stop string, the token limit, or a client cancel can
                        // stop the emit loop early. `step.rollbackPos` only drops
                        // whole *unaccepted* rows, so trim both contexts to the
                        // rows that were actually emitted before keeping them.
                        if stopped {
                            let trimPos = llama_pos(Int(nextPos) + actualEmitted)
                            if let mem = llama_get_memory(context),
                               !llama_memory_seq_rm(mem, 0, trimPos, -1) {
                                mtpResidentPublishable = false
                            }
                            if let dmem = llama_get_memory(dft) {
                                if !llama_memory_seq_rm(dmem, 0, trimPos, -1) {
                                    draftContiguous = false
                                }
                            }
                        }
                        mtpResidentCount = MtpKVPlan.committedResident(
                            roundStartPos: Int(nextPos), emitted: actualEmitted)

                        // Hidden state pairing with the last emitted token
                        // (carryHFromRow = emitCount - 1) — the input h for the
                        // next round's draft decode.
                        let carryH = copyH(context, step.carryHFromRow) ?? pendingH

                        // Seed the draft context with this round's committed
                        // tokens except the last — that one is the next round's
                        // own input row, so the draft KV ends up contiguous with
                        // the emitted sequence. Deferred to the next round's
                        // draft decode (which prefixes these rows) rather than
                        // decoded here, so both rows share one weight pass.
                        // Skipped when the round stops: the draft KV is not used
                        // again, and the next generation trims or clears it.
                        if !stopped, firstStopRow == nil {
                            for i in MtpSpeculator.draftSeedIndices(emitCount: step.emitCount,
                                                                    draftEntries: draftEntries) {
                                pendingDraftSeed.append((reals[i],
                                                         nextPos + llama_pos(i + 1),
                                                         copyH(context, Int32(i)) ?? pendingH))
                            }
                        }

                        let roundWall = CFAbsoluteTimeGetCurrent() - roundStart
                        phaseStats.record(draft: phaseDraft, verify: phaseVerify, sample: phaseSample,
                                          draftGpu: phaseDraftGpu, verifyGpu: phaseVerifyGpu,
                                          emit: phaseEmit, wall: roundWall)
                        mtpDepthController.record(depth: roundDepth, proposed: drafts.count,
                                                  accepted: step.accepted, wallSeconds: roundWall)

                        if stopped { break }
                        if firstStopRow != nil {
                            // An eog real was sampled beyond the emitted set;
                            // it was never emitted, generation is complete.
                            finishReason = "eog"
                            break
                        }

                        pendingH = carryH
                        nextPos += llama_pos(step.emitCount)
                        idLast = reals[step.emitCount - 1]
                    }
                }
            }

            // Report the draft acceptance so the speed-up (or lack of it) can
            // be attributed: a low depth means the draft head is mispredicting
            // (or pMin is cutting chains); depth near max draft with no
            // throughput gain means the per-round overhead (extra projections,
            // wider verify) is dominating for this model.
            let mtpAttempts = mtpRounds + mtpNoDraft
            let hitPct = mtpRounds > 0 ? (mtpHits * 100 / mtpRounds) : 0
            let avgDepth = Double(mtpAccepted) / Double(max(1, mtpRounds))
            FileLogger.shared.info("MTP stats: rounds=\(mtpRounds) hits=\(mtpHits) (\(hitPct)%) accepted=\(mtpAccepted) depth=\(String(format: "%.2f", avgDepth)) no-draft=\(mtpNoDraft) attempts=\(mtpAttempts) emitted=\(generated); \(phaseStats.summary())")
            FileLogger.shared.info("MTP depth: \(mtpDepthController.summary())")

            // The two-context speculative path manages KV positions explicitly,
            // but the round bookkeeping above reconstructs exactly what ended up
            // resident (see docs/MTP-KV-REUSE.md). Keep the live cache so the
            // next turn can reuse the shared prefix instead of restoring the
            // per-turn snapshot (hybrid) or re-prefilling the whole prompt
            // (dense). The per-turn snapshot save still runs as the fallback.
            // The live sequence bounds are the final authority:
            // a cache type that reports different bounds, or an abnormal exit
            // (sampler error), falls back to the old clear.
            var preserved = false
            if let mem = llama_get_memory(context) {
                let posMin = Int(llama_memory_seq_pos_min(mem, 0))
                let posMax = Int(llama_memory_seq_pos_max(mem, 0))
                let ids = MtpKVPlan.residentIds(prompt: promptTokens,
                                                emitted: generatedTokenIds,
                                                resident: mtpResidentCount)
                preserved = mtpResidentPublishable
                    && MtpKVPlan.boundsMatch(posMin: posMin, posMax: posMax,
                                             resident: mtpResidentCount,
                                             hybridFullAttention: hybridFullAttention)
                    && ids != nil
                if preserved {
                    mtpPublishedIds = ids
                    FileLogger.shared.debug("KV preserved across MTP generation (\(mtpResidentCount) tokens, prompt \(promptTokens.count), generated \(generated), seq_pos_max \(posMax))")
                } else {
                    llama_memory_clear(mem, false)
                    FileLogger.shared.warn("MTP KV preservation skipped (publishable \(mtpResidentPublishable), seq_pos_min \(posMin), seq_pos_max \(posMax), tracked \(mtpResidentCount)); cleared")
                }
            }
            if !preserved {
                // A draft sharing the target's memory is never mirrored or
                // trimmed at prompt start, so its generation rows must be
                // cleared when the target is. A draft with its own memory is
                // kept: the next prompt trims it to the reused prefix.
                if draftSharesTargetMemory, let dmem = llama_get_memory(dft) {
                    llama_memory_clear(dmem, false)
                }
            }

            // The draft mirrors the target's rows and is rolled back at the
            // same positions, so a successful speculative generation leaves it
            // holding exactly the published target prefix — including the
            // generated rows. Record those ids (not just the prompt) so the
            // next turn can trim the draft to `reuseLen` even when reuse
            // extends into generated text. Without this the draft cannot
            // cover the reused prefix, and mirroring only the suffix leaves a
            // position gap that disables drafting.
            if preserved, !draftSharesTargetMemory, mirrorPrompt, draftHoldsPrompt,
               draftContiguous, let ids = mtpPublishedIds,
               let dmem = llama_get_memory(dft) {
                let dposMin = Int(llama_memory_seq_pos_min(dmem, 0))
                let dposMax = Int(llama_memory_seq_pos_max(dmem, 0))
                if MtpKVPlan.boundsMatch(posMin: dposMin, posMax: dposMax,
                                         resident: ids.count) {
                    draftResidentTokens = ids
                } else {
                    // The prefill value (the prompt prefix) remains a safe,
                    // shorter claim; anything longer would be unproven.
                    FileLogger.shared.debug("MTP: draft KV not published (seq_pos_min \(dposMin), seq_pos_max \(dposMax), resident \(ids.count))")
                }
            } else if !preserved {
                draftResidentTokens = []
            }
            mtpKVPublished = preserved
            decodedGenerated = 0
        } else {
        var plainStats = PlainStepStats()
        while generated < limit {
            if !waitWhilePausedOrCancelled() { finishReason = "stopped"; break }
            let nCtxUsed = promptTokens.count + generated
            if nCtxUsed >= contextSize { finishReason = "context_full"; break }

            genTokens += 1

            // One step: wait for the previous decode's GPU work, sample, then
            // text/emit and the next decode's enqueue (PlainStepStats). The
            // explicit wait is free: the first logits read below would wait
            // anyway, and this bills it to gpu-wait instead of sample.
            let stepStart = CFAbsoluteTimeGetCurrent()
            llama_synchronize(context)
            let stepGpuWait = CFAbsoluteTimeGetCurrent() - stepStart
            var stepSample: TimeInterval = 0
            var stepDecodeTime: TimeInterval = 0
            var stepEmitTime: TimeInterval = 0
            defer {
                plainStats.record(gpuWait: stepGpuWait, sample: stepSample,
                                  decode: stepDecodeTime, emit: stepEmitTime,
                                  wall: CFAbsoluteTimeGetCurrent() - stepStart)
            }

            // Probe available output rows. After prompt decode only the main
            // head produces output (n_outputs=1); MTP heads — if the model
            // supports them — become available after the first single-token
            // generation decode. To avoid llama.cpp error logs for
            // out-of-bounds indices we:
            //   1. Skip probing MTP heads on the first iteration (always 1).
            //   2. On the second iteration, check -2 once and cache result.
            //   3. After that, either all slots or just slot -1 — no repeat
            //      probes that would hit the native error path.
            var availableOutputs = MtpProbe.computeOutputs(
                mtpCount: mtpCount,
                genTokens: genTokens,
                mtpAvailabilityChecked: &mtpAvailabilityChecked,
                mtpHeadsActive: &mtpHeadsActive,
                checkLogits: { llama_get_logits_ith(context, $0) != nil }
            )

            // Sample from available output slots using reverse indices.
            // Slot 0 (main head) → -availableOutputs, slot 1 → -(availableOutputs-1), etc.
            var batchTokens: [llama_token] = []
            for i in 0..<min(mtpCount, availableOutputs) {
                if generated + batchTokens.count >= limit { break }
                if nCtxUsed + batchTokens.count >= contextSize { break }

                let logitsIdx = Int32(i - availableOutputs)
                guard llama_get_logits_ith(context, logitsIdx) != nil else { break }

                let token = sampleTarget(logitsIdx)
                guard token != -1 else {
                    if batchTokens.isEmpty {
                        finishReason = "sampler_error"
                        FileLogger.shared.error("llama_sampler_sample returned -1 (invalid token)")
                    }
                    break
                }
                if llama_vocab_is_eog(vocab, token) {
                    if batchTokens.isEmpty {
                        FileLogger.shared.debug("eog token id=\(token) after \(generated) generated tokens")
                        finishReason = generated == 0 ? "eog_immediate" : "eog"
                    }
                    break
                }
                // sampleTarget already accepted `token` (via
                // llama_sampler_sample; pure greedy has nothing to accept).
                batchTokens.append(token)
            }

            stepSample = CFAbsoluteTimeGetCurrent() - stepStart - stepGpuWait

            if batchTokens.isEmpty { break }

            let emitStart = CFAbsoluteTimeGetCurrent()
            for token in batchTokens {
                if !consumeToken(token) { break }
            }
            stepEmitTime = CFAbsoluteTimeGetCurrent() - emitStart
            if earlyStop { break }
            // At the token limit nothing reads the next decode's logits, so
            // skip it. As with a stop-string break, decodedGenerated stays
            // behind, so cachedTokenIds excludes these undecoded tokens.
            if generated >= limit { break }

            // Decode all batch tokens in a single forward pass. Must set logits
            // explicitly (not via llama_batch_get_one) for MTP context type.
            var next = batchTokens
            let decodeStart = CFAbsoluteTimeGetCurrent()
            let stepDecode = next.withUnsafeMutableBufferPointer { buf -> Int32 in
                let count = buf.count
                var logits = [Int8](repeating: 0, count: count)
                if count > 0 { logits[count - 1] = 1 }
                return logits.withUnsafeMutableBufferPointer { logitsBuf in
                    let batch = llama_batch(
                        n_tokens: Int32(count),
                        token: buf.baseAddress,
                        embd: nil,
                        pos: nil,
                        n_seq_id: nil,
                        seq_id: nil,
                        logits: logitsBuf.baseAddress
                    )
                    return llama_decode(context, batch)
                }
            }
            stepDecodeTime = CFAbsoluteTimeGetCurrent() - decodeStart
            guard stepDecode == 0 else {
                recoverFromDecodeFailure()
                throw InferenceError.decode
            }
            // All decoded tokens are now resident in the KV cache.
            decodedGenerated = generated
        }
        FileLogger.shared.info("plain stats: emitted=\(generated); \(plainStats.summary())")
        } // end plain (non-MTP) generation path

        // Flush any trailing bytes (lossy) and any held-back text, unless a stop
        // string / client cancel already finalized the output.
        if !earlyStop {
            if !pending.isEmpty {
                let tail = String(decoding: pending, as: UTF8.self)
                pending.removeAll()
                output += tail
                if onToken != nil { pendingEmit += tail }
            }
            if let onToken = onToken, !pendingEmit.isEmpty {
                let tail = pendingEmit
                pendingEmit = ""
                _ = onToken(tail)
            }
        }

        generationSucceeded = true

        // Update cache tracking so the next call can reuse the shared prefix.
        // Only tokens actually decoded into the KV cache are recorded —
        // `decodedGenerated` excludes any final token from a stop-string or
        // client-cancel break that was sampled but never fed back to the cache.
        if usedMtp {
            // Publish the resident prefix only when the speculative loop exited
            // normally and the live bounds guard agreed (see MtpKVPlan). On the
            // fallback path the caches were cleared above, so a clean slate is
            // the only safe tracking state.
            if mtpKVPublished, let ids = mtpPublishedIds {
                cachedTokenCount = mtpResidentCount
                cachedTokenIds = ids
            } else {
                cachedTokenCount = 0
                cachedTokenIds = []
            }
        } else {
            cachedTokenCount = promptTokens.count + decodedGenerated
            cachedTokenIds = promptTokens + generatedTokenIds.prefix(decodedGenerated)
        }

        let genEnd = CFAbsoluteTimeGetCurrent()
        let prefillSecs = prefillEnd - genStart
        let genSecs = genEnd - firstTokenTime
        // The prefill phase decodes only the prompt suffix after cache reuse
        // (`reuseLen` tokens came back from the KV cache or the snapshot), so
        // the rate must divide the *decoded* count — see PrefillStats.
        let prefillSegment = PrefillStats.segment(promptTokens: promptTokens.count,
                                                  reusedTokens: reuseLen,
                                                  seconds: prefillSecs)
        let genTokPerSec = genSecs > 0 ? Double(generated) / genSecs : 0
        let tpms = genTokPerSec * 60
        let preview = output.prefix(200).replacingOccurrences(of: "\n", with: "\\n")
        // Two decimals: Int() truncation hid every change under ~4% at ~28 t/s.
        func f2(_ x: Double) -> String { String(format: "%.2f", x) }
        FileLogger.shared.info("generated \(generated) tokens (\(prefillSegment), gen=\(f2(genSecs))s \(f2(genTokPerSec))t/s, \(Int(tpms))t/min, finish=\(finishReason), cache now \(cachedTokenCount)) preview='\(preview)'")

        return GenerationResult(text: output,
                                promptTokens: promptTokens.count,
                                completionTokens: generated,
                                finishReason: finishReason)
    }
}
