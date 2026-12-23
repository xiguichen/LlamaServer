import XCTest

/// Tests for the pure KV-cache sizing / capability decisions in
/// `KVCacheSpec.swift`.
///
/// Why this exists (two bugs/goals it pins down):
///
/// 1. The old clamp computed `headDim = n_embd / n_head` — 80 for Qwen3-4B,
///    whose GGUF actually stores `attention.key_length = 128`. That
///    underestimated f16 KV cost by 1.6x (92,160 vs the true 147,456 B/token)
///    and let the clamp approve contexts the device cannot back.
///
/// 2. Quantized KV caches (q8_0 / q4_0) trade precision for memory:
///    llama.cpp b9553 only accepts them when `head_dim % 32 == 0`
///    (per-head validation in llama_init_from_model) — otherwise context
///    creation returns NULL. `resolveCacheType` must fall back to f16.
///
/// 3. The trained-window clamp (`min(effective, n_ctx_train)`) must be
///    liftable by the YaRN long-context toggle so Qwen3-4B (n_ctx_train
///    40,960) can reach its YaRN-validated 131,072.
final class KVCacheSpecTests: XCTestCase {

    // MARK: - bytesPerElement

    func testBytesPerElementMatchesQuantBlockSizes() {
        // f16: 2 bytes/element.
        XCTAssertEqual(KVCacheSpec.bytesPerElement(.f16), 2.0, accuracy: 1e-9)
        // q8_0: 32-byte payload + 2-byte fp16 scale per 32 values = 34/32.
        XCTAssertEqual(KVCacheSpec.bytesPerElement(.q8_0), 34.0 / 32.0, accuracy: 1e-9)
        // q4_0: 16-byte payload + 2-byte fp16 scale per 32 values = 18/32.
        XCTAssertEqual(KVCacheSpec.bytesPerElement(.q4_0), 18.0 / 32.0, accuracy: 1e-9)
    }

    // MARK: - kvBytesPerToken

    func testKVBytesPerTokenQwen34BFullPrecision() {
        // Qwen3-4B: 36 layers, head_dim 128 (key_length), 8 KV heads.
        let f16 = KVCacheSpec.kvBytesPerToken(
            nLayer: 36, headDimK: 128, headDimV: 128, nHeadKV: 8, type: .f16)
        XCTAssertEqual(f16, 147_456,
                       "true f16 cost: 2(K+V) x 36 x (128 x 8) x 2B")

        let q8 = KVCacheSpec.kvBytesPerToken(
            nLayer: 36, headDimK: 128, headDimV: 128, nHeadKV: 8, type: .q8_0)
        XCTAssertEqual(q8, 78_336, "q8_0 = 34/32 bytes per element")

        let q4 = KVCacheSpec.kvBytesPerToken(
            nLayer: 36, headDimK: 128, headDimV: 128, nHeadKV: 8, type: .q4_0)
        XCTAssertEqual(q4, 41_472, "q4_0 = 18/32 bytes per element")
    }

    func testKVBytesPerTokenMatchesLegacyFormulaForDerivedHeadDim() {
        // Regression: the pre-KVCacheSpec clamp used
        // 2 * nLayer * (headDim * nHeadKV) * 2 with headDim = n_embd/n_head.
        // For headDim 80 / 36 layers / 8 KV heads that is 92,160 B/token —
        // the new formula must agree when given the same (wrong) head dim,
        // so the fallback path doesn't change any numbers silently.
        let legacy = 2 * 36 * (80 * 8) * 2
        let spec = KVCacheSpec.kvBytesPerToken(
            nLayer: 36, headDimK: 80, headDimV: 80, nHeadKV: 8, type: .f16)
        XCTAssertEqual(spec, legacy)
        XCTAssertEqual(spec, 92_160)
    }

    // MARK: - kvLayerCount (hybrid models)

    func testKVLayerCountHybridFullAttentionInterval() {
        // Qwen3.5 hybrid (observed in device log): n_layer 32,
        // `qwen35.full_attention_interval = 4` — only every 4th layer is
        // full attention and keeps a KV cache; the rest are recurrent
        // (Gated Delta Net) layers with a fixed-size state. llama.cpp's
        // own log showed the KV cache at "8 layers" with the others
        // "filtered", and allocated exactly 738 MiB for 83,968 tokens —
        // i.e. 9,216 B/token, a quarter of the all-layers estimate.
        XCTAssertEqual(KVCacheSpec.kvLayerCount(nLayer: 32, fullAttentionInterval: "4"), 8)
        // Uneven division: attention layers are the ones where
        // (index + 1) % interval == 0, so 30 layers / interval 4 → 7.
        XCTAssertEqual(KVCacheSpec.kvLayerCount(nLayer: 30, fullAttentionInterval: "4"), 7)
        // Interval larger than the model: at least one KV layer must remain.
        XCTAssertEqual(KVCacheSpec.kvLayerCount(nLayer: 3, fullAttentionInterval: "4"), 1)
    }

    func testKVLayerCountDefaultsToAllLayersForDenseModels() {
        // Every dense (non-hybrid) model: key absent, unparsable, or <= 1
        // → all layers keep a KV cache (the behavior every previous
        // release relied on).
        XCTAssertEqual(KVCacheSpec.kvLayerCount(nLayer: 32, fullAttentionInterval: nil), 32)
        XCTAssertEqual(KVCacheSpec.kvLayerCount(nLayer: 32, fullAttentionInterval: ""), 32)
        XCTAssertEqual(KVCacheSpec.kvLayerCount(nLayer: 32, fullAttentionInterval: "abc"), 32)
        XCTAssertEqual(KVCacheSpec.kvLayerCount(nLayer: 32, fullAttentionInterval: "0"), 32)
        XCTAssertEqual(KVCacheSpec.kvLayerCount(nLayer: 32, fullAttentionInterval: "1"), 32)
        XCTAssertEqual(KVCacheSpec.kvLayerCount(nLayer: 32, fullAttentionInterval: "-4"), 32)
    }

    func testHybridKVCostMatchesLlamaActualAllocation() {
        // End-to-end pin of the device-log bug: with the corrected layer
        // count the q4_0 estimate must equal llama.cpp's real allocation
        // (738 MiB / 83,968 tokens = 9,216 B/token) instead of the
        // 36,864 B/token all-layers over-count that clamped the context
        // to 83,968 despite ~2.89 GB of KV budget.
        let kvLayers = KVCacheSpec.kvLayerCount(nLayer: 32, fullAttentionInterval: "4")
        let perToken = KVCacheSpec.kvBytesPerToken(
            nLayer: kvLayers, headDimK: 256, headDimV: 256, nHeadKV: 4, type: .q4_0)
        XCTAssertEqual(perToken, 9_216, "matches llama's 738 MiB / 83,968 tokens")
        // 131,072 tokens then need 1.13 GB — inside the observed
        // 3,100,752,896 B kvBudget, so no clamp should fire.
        XCTAssertLessThanOrEqual(131_072 * perToken, 3_100_752_896)
    }

    // MARK: - resolveHeadDim

    func testResolveHeadDimPrefersGGUFKeyLength() {
        XCTAssertEqual(KVCacheSpec.resolveHeadDim(ggufValue: "128", fallback: 80), 128)
        XCTAssertEqual(KVCacheSpec.resolveHeadDim(ggufValue: " 64 ", fallback: 80), 64)
    }

    func testResolveHeadDimFallsBackOnMissingOrBogusValue() {
        XCTAssertEqual(KVCacheSpec.resolveHeadDim(ggufValue: nil, fallback: 80), 80)
        XCTAssertEqual(KVCacheSpec.resolveHeadDim(ggufValue: "", fallback: 80), 80)
        XCTAssertEqual(KVCacheSpec.resolveHeadDim(ggufValue: "abc", fallback: 80), 80)
        XCTAssertEqual(KVCacheSpec.resolveHeadDim(ggufValue: "0", fallback: 80), 80)
        XCTAssertEqual(KVCacheSpec.resolveHeadDim(ggufValue: "-32", fallback: 80), 80)
    }

    // MARK: - supports (quantization capability)

    func testQuantizationRequiresHeadDimDivisibleBy32() {
        // Qwen3-4B head_dim 128: full quantization allowed.
        XCTAssertTrue(KVCacheSpec.supports(.q4_0, headDimK: 128, headDimV: 128))
        XCTAssertTrue(KVCacheSpec.supports(.q8_0, headDimK: 128, headDimV: 128))
        // head_dim 80 (n_embd/n_head-derived): rejected by llama.cpp's
        // per-head % 32 check when flash attention is on (required for V).
        XCTAssertFalse(KVCacheSpec.supports(.q4_0, headDimK: 80, headDimV: 80))
        XCTAssertFalse(KVCacheSpec.supports(.q8_0, headDimK: 80, headDimV: 80))
        // Mixed dims: any non-divisible side poisons the K+V pair.
        XCTAssertFalse(KVCacheSpec.supports(.q4_0, headDimK: 128, headDimV: 80))
        XCTAssertTrue(KVCacheSpec.supports(.q4_0, headDimK: 96, headDimV: 128))
        // f16 always supported.
        XCTAssertTrue(KVCacheSpec.supports(.f16, headDimK: 80, headDimV: 80))
    }

    func testResolveCacheTypeFallsBackToFullPrecision() {
        let (type, fellBack) = KVCacheSpec.resolveCacheType(
            selected: .q4_0, headDimK: 80, headDimV: 80)
        XCTAssertEqual(type, .f16)
        XCTAssertTrue(fellBack, "quantized selection on head_dim 80 must fall back")

        let (same, noFallback) = KVCacheSpec.resolveCacheType(
            selected: .q4_0, headDimK: 128, headDimV: 128)
        XCTAssertEqual(same, .q4_0)
        XCTAssertFalse(noFallback)

        let (plain, plainFallback) = KVCacheSpec.resolveCacheType(
            selected: .f16, headDimK: 80, headDimV: 80)
        XCTAssertEqual(plain, .f16)
        XCTAssertFalse(plainFallback, "selecting f16 is never a fallback")
    }

    // MARK: - contextCap

    func testContextCapClampsToTrainedWindowByDefault() {
        XCTAssertEqual(
            KVCacheSpec.contextCap(requested: 131_072, nCtxTrain: 40_960, longContext: false),
            40_960)
        XCTAssertEqual(
            KVCacheSpec.contextCap(requested: 20_000, nCtxTrain: 40_960, longContext: false),
            20_000)
        XCTAssertEqual(
            KVCacheSpec.contextCap(requested: 131_072, nCtxTrain: 0, longContext: false),
            131_072, "n_ctx_train 0 means unknown — no window clamp")
    }

    func testContextCapLiftsTrainedWindowWithLongContextEnabled() {
        XCTAssertEqual(
            KVCacheSpec.contextCap(requested: 131_072, nCtxTrain: 40_960, longContext: true),
            131_072)
    }

    func testContextCapEnforcesHardBounds() {
        XCTAssertEqual(
            KVCacheSpec.contextCap(requested: 999_999, nCtxTrain: 40_960, longContext: true),
            262_144, "hard ceiling 262144 applies even with YaRN")
        XCTAssertEqual(
            KVCacheSpec.contextCap(requested: 100, nCtxTrain: 40_960, longContext: false),
            256, "floor 256 applies")
    }

    // MARK: - Measured compute reserve, system wired cap, and context plan

    /// The loaded model's measured size (2.78 GB). The mmap-aware admission
    /// bounds only a *resident* load; the system wired cap charges the model
    /// because its Metal pages compete with the KV caches.
    private let systemModelBytes = 2_780_000_000
    private let MiB = 1024 * 1024
    /// Disables the system cap so a test can isolate the per-process fallback.
    private let unlimitedWiredBudget = 100 * 1024 * 1024 * 1024

    func testComputeReserveCountsTheMeasuredSchedulerBuffers() {
        // Device sched_reserve values (2026-11-08, build 2b6dd82):
        // target 512 q8_0 = 1,309.47 + 266.79 MiB; target 1024 q4_0 =
        // 1,673.31 + 552.32 MiB; draft 64 q4_0 = 1,079.56 + 33.52 MiB.
        // The constants round every one of those up.
        XCTAssertEqual(KVCacheSpec.computeReserveBytes(batchSize: 512, useMtp: false),
                       1_800 * 1024 * 1024)
        XCTAssertEqual(KVCacheSpec.computeReserveBytes(batchSize: 1024, useMtp: false),
                       2_600 * 1024 * 1024)
        XCTAssertEqual(KVCacheSpec.computeReserveBytes(batchSize: 512, useMtp: true),
                       3_000 * 1024 * 1024, "target 512 + draft")
        XCTAssertEqual(KVCacheSpec.computeReserveBytes(batchSize: 1024, useMtp: true),
                       3_800 * 1024 * 1024, "target 1024 + draft")
        XCTAssertEqual(KVCacheSpec.computeReserveBytes(batchSize: 2048, useMtp: false),
                       2_600 * 1024 * 1024,
                       "2048 target measured 2,356.51 MiB on Qwen4 MoE")
        XCTAssertEqual(KVCacheSpec.computeReserveBytes(batchSize: 2048, useMtp: true),
                       3_800 * 1024 * 1024, "target 2048 + draft")
    }

    func testSystemComputeUsesTheMeasuredMTPBuffers() {
        // q4_0 + MTP 262,144, build 2b6dd82: target 1024 = 1,673.31 +
        // 552.32 = 2,225.63 MiB; draft 64 = 1,079.56 + 33.52 = 1,113.08 MiB.
        // q8_0 + MTP 262,144, build 2287162: target 512 = 1,309.47 +
        // 266.79 = 1,576.26 MiB; draft 64 = 1,032.12 + 32.08 = 1,064.20 MiB.
        // The system cap rounds those up; the MTP-off path keeps the
        // conservative per-process reserve.
        XCTAssertEqual(KVCacheSpec.systemComputeBytes(batchSize: 1024, useMtp: true),
                       3_370 * MiB)
        XCTAssertEqual(KVCacheSpec.systemComputeBytes(batchSize: 512, useMtp: true),
                       2_720 * MiB)
        XCTAssertEqual(KVCacheSpec.systemComputeBytes(batchSize: 1024, useMtp: false),
                       2_600 * MiB)
        XCTAssertEqual(KVCacheSpec.systemComputeBytes(batchSize: 512, useMtp: false),
                       1_800 * MiB)
        XCTAssertEqual(KVCacheSpec.systemComputeBytes(batchSize: 2048, useMtp: true),
                       3_520 * MiB)
        XCTAssertEqual(KVCacheSpec.systemComputeBytes(batchSize: 2048, useMtp: false),
                       2_600 * MiB)
    }

    func testSystemWiredBudgetSitsBetweenTheMeasuredWorkingAndCrashTotals() {
        // q4_0 + MTP 262,144 completed a request; q8_0 + MTP 262,144 was
        // jetsam-killed (vm-pageshortage, system free 75 MB, wired 10.77 GB).
        // The cap must keep the measured-working total and reject the crash
        // total; the q8 clamp below is the consequence.
        let q4Working = systemModelBytes
            + KVCacheSpec.systemComputeBytes(batchSize: 1024, useMtp: true)
            + 262_144 * 10_368
        let q8Crash = systemModelBytes
            + KVCacheSpec.systemComputeBytes(batchSize: 512, useMtp: true)
            + 262_144 * 19_584
        XCTAssertLessThanOrEqual(q4Working, KVCacheSpec.systemWiredBudgetBytes)
        XCTAssertGreaterThan(q8Crash, KVCacheSpec.systemWiredBudgetBytes)
        XCTAssertEqual(KVCacheSpec.systemWiredBudgetBytes, 8_704 * MiB,
                       "8.5 GiB")
    }

    func testContextPlanPreservesQ4MTPFullWindow() {
        // The measured q4_0 + MTP 262,144 run completed a request (HTTP 200)
        // with target batch 1024 and draft batch 64. The system wired cap
        // (8.5 GiB) is above its 8.411 GiB estimated total, so it must not
        // clamp the measured-working configuration.
        let plan = KVCacheSpec.contextPlan(
            budgetBytes: 8_053_063_680, modelBytes: systemModelBytes,
            chargedBytesPerToken: 10_368,
            desiredContext: 262_144, useMtp: true)
        XCTAssertEqual(plan.contextSize, 262_144)
        XCTAssertEqual(plan.batchSize, 1024)
        XCTAssertEqual(plan.computeReserveBytes, 3_800 * MiB)
        XCTAssertEqual(plan.memoryCap, 271_104)
        XCTAssertEqual(plan.systemCap, 271_104)
        XCTAssertEqual(plan.processCap, 392_192)
        XCTAssertGreaterThanOrEqual(plan.memoryCap, 262_144)
    }

    func testInMemorySnapshotReserveIsChargedToTheContextPlan() {
        XCTAssertEqual(KVCacheSpec.inMemorySnapshotBytesPerToken(targetKvBytesPerToken: 4096),
                       5120, "a serialized state plus the anchor share (~25%)")
        XCTAssertEqual(KVCacheSpec.inMemorySnapshotBytesPerToken(targetKvBytesPerToken: 0), 0)
        let plain = KVCacheSpec.contextPlan(
            budgetBytes: 8_053_063_680, modelBytes: systemModelBytes,
            chargedBytesPerToken: 10_368,
            desiredContext: 262_144, useMtp: true)
        let memory = KVCacheSpec.contextPlan(
            budgetBytes: 8_053_063_680, modelBytes: systemModelBytes,
            chargedBytesPerToken: 10_368,
            desiredContext: 262_144, useMtp: true,
            snapshotBytesPerToken: 5120)
        XCTAssertEqual(plain.snapshotBytesPerToken, 0)
        XCTAssertEqual(memory.snapshotBytesPerToken, 5120)
        XCTAssertLessThan(memory.contextSize, plain.contextSize,
                          "in-memory snapshots must share the budget with the KV cache")
    }

    func testContextPlanClampsQ8MTPBelowTheMeasuredJetsamContext() {
        // q8_0 + MTP at 262,144 (build 2287162) was killed by jetsam even
        // with a single LlamaServer process: 325,112 pages resident, only
        // 75 MB free, 10.77 GB system wired. The per-process plan approved
        // 250,368; the system wired cap is the binding limit and clamps to
        // 178,432 at batch 512 (8.500 GiB estimated).
        let plan = KVCacheSpec.contextPlan(
            budgetBytes: 8_053_063_680, modelBytes: systemModelBytes,
            chargedBytesPerToken: 19_584,
            desiredContext: 262_144, useMtp: true)
        XCTAssertEqual(plan.batchSize, 512, "1024 cannot back the requested window")
        XCTAssertEqual(plan.contextSize, 178_432)
        XCTAssertEqual(plan.memoryCap, 178_432)
        XCTAssertEqual(plan.systemCap, 178_432)
        XCTAssertEqual(plan.processCap, 250_368)
        XCTAssertLessThan(plan.contextSize, 252_416,
                          "the measured OOM context must not be approved")
    }

    func testContextPlanClampsQ8MTPOffToTheSystemWiredBoundary() {
        // q8_0 with MTP off has no draft allocation, but the full 262,144
        // window would still be ~8.6 GiB wired. 512 backs the most KV under
        // the 8.5 GiB cap: 256,000 tokens (8.497 GiB conservative).
        let plan = KVCacheSpec.contextPlan(
            budgetBytes: 8_053_063_680, modelBytes: systemModelBytes,
            chargedBytesPerToken: 17_408,
            desiredContext: 262_144, useMtp: false)
        XCTAssertEqual(plan.batchSize, 512)
        XCTAssertEqual(plan.contextSize, 256_000)
        XCTAssertEqual(plan.systemCap, 256_000)
        XCTAssertLessThan(plan.contextSize, 262_144)
    }

    func testContextPlanKeepsQ4MTPOffOnTheFullWindow() {
        let plan = KVCacheSpec.contextPlan(
            budgetBytes: 8_053_063_680, modelBytes: systemModelBytes,
            chargedBytesPerToken: 10_368,
            desiredContext: 262_144, useMtp: false)
        XCTAssertEqual(plan.contextSize, 262_144)
        XCTAssertEqual(plan.batchSize, 1024)
        XCTAssertEqual(plan.computeReserveBytes, 2_600 * MiB)
    }

    func testFiveGiBModelStillGetsAUsableContext() {
        // Regression: the app used to refuse a 5GiB GGUF before loading it
        // because the whole file was compared with the per-process budget.
        // With the mmap admission (MemoryBudgetTests) the model loads; the
        // context plan then charges it once against the system wired cap and
        // must still back far more than the 256-token floor. q4_0, MTP off,
        // 5GiB model: systemKv = 8.5 GiB - 5 GiB - 1.8 GiB = 1,784 MiB,
        // which is 180,224 tokens at 10,368 B/token.
        let plan = KVCacheSpec.contextPlan(
            budgetBytes: 8_053_063_680, modelBytes: 5 * 1024 * MiB,
            chargedBytesPerToken: 10_368,
            desiredContext: 262_144, useMtp: false)
        XCTAssertEqual(plan.batchSize, 512)
        XCTAssertEqual(plan.contextSize, 180_224)
        XCTAssertGreaterThanOrEqual(plan.contextSize, 256,
                                    "a large model must clamp, not become unusable")
    }

    func testContextPlanFallsBackTo512BeforeClamping() {
        // With the system cap disabled, this isolates the per-process plan:
        // 1024 can back 513,536 but not 550,000; 512 can back 594,432.
        let plan = KVCacheSpec.contextPlan(
            budgetBytes: 8_053_063_680, modelBytes: 0,
            chargedBytesPerToken: 10_368,
            desiredContext: 550_000, useMtp: false,
            wiredBudgetBytes: unlimitedWiredBudget)
        XCTAssertEqual(plan.batchSize, 512)
        XCTAssertEqual(plan.contextSize, 550_000)
        XCTAssertEqual(plan.memoryCap, 594_432)
    }

    func testContextPlanPicks2048OnlyWhenOptedIn() {
        // Qwen4-35B-A3B IQ2_XS q4_0 KV on the 12.26 GB device: 5,760 B/token,
        // 132,144 tokens at batch 1024 with the 4,051 MB full bank. Opting
        // into the large prefill batch uses the measured 2048 reserve (equal
        // to the 1024 reserve) and keeps the desired context next to the
        // 32-slot bank.
        let plan = KVCacheSpec.contextPlan(
            budgetBytes: 8_053_063_680, modelBytes: 0,
            chargedBytesPerToken: 5_760,
            desiredContext: 132_144, useMtp: false,
            extraReserveBytes: 0, largePrefillBatch: true)
        XCTAssertEqual(plan.batchSize, 2048)
        XCTAssertEqual(plan.contextSize, 132_144)
        XCTAssertEqual(plan.computeReserveBytes, 2_600 * MiB)
        let bank = KVCacheSpec.contextPlan(
            budgetBytes: 8_053_063_680, modelBytes: 0,
            chargedBytesPerToken: 5_760,
            desiredContext: 132_144, useMtp: false,
            extraReserveBytes: 2_160 * MiB + 256 * MiB,
            largePrefillBatch: true)
        XCTAssertEqual(bank.batchSize, 2048,
                       "2048 still fits the desired context next to the 32-slot bank")
        XCTAssertEqual(bank.contextSize, 132_144)
        let defaultPlan = KVCacheSpec.contextPlan(
            budgetBytes: 8_053_063_680, modelBytes: 0,
            chargedBytesPerToken: 5_760,
            desiredContext: 132_144, useMtp: false,
            extraReserveBytes: 2_160 * MiB + 256 * MiB)
        XCTAssertEqual(defaultPlan.batchSize, 1024,
                       "large prefill batch must be opt-in")
        XCTAssertEqual(defaultPlan.contextSize, 132_144)
    }

    func testContextPlanFallsBackFrom2048To512BeforeClamping() {
        // 2048 and 1024 now share the same 2,600 MiB target reserve (2048 is
        // measured, not extrapolated), so a 950k window neither can back falls
        // all the way to 512 (cap 1,070,421) rather than clamping the context.
        let plan = KVCacheSpec.contextPlan(
            budgetBytes: 8_053_063_680, modelBytes: 0,
            chargedBytesPerToken: 5_760,
            desiredContext: 950_000, useMtp: false,
            wiredBudgetBytes: unlimitedWiredBudget,
            largePrefillBatch: true)
        XCTAssertEqual(plan.batchSize, 512)
        XCTAssertEqual(plan.contextSize, 950_000)
        XCTAssertEqual(plan.computeReserveBytes, 1_800 * MiB)
    }

    func testContextPlanClampsWhenNeitherBatchCanBackTheWindow() {
        let plan = KVCacheSpec.contextPlan(
            budgetBytes: 8_053_063_680, modelBytes: 0,
            chargedBytesPerToken: 10_368,
            desiredContext: 600_000, useMtp: false,
            wiredBudgetBytes: unlimitedWiredBudget)
        XCTAssertEqual(plan.batchSize, 512)
        XCTAssertEqual(plan.contextSize, 594_432)
        XCTAssertEqual(plan.memoryCap, 594_432)
    }

    func testContextPlanReportsTheBindingBudget() {
        // When the wired cap binds, the plan must expose the smaller KV budget
        // so the refusal/slack messages can't quote the larger per-process one.
        let plan = KVCacheSpec.contextPlan(
            budgetBytes: 8_053_063_680, modelBytes: systemModelBytes,
            chargedBytesPerToken: 19_584,
            desiredContext: 262_144, useMtp: true)
        XCTAssertEqual(plan.bindingKvBudgetBytes,
                       KVCacheSpec.systemWiredBudgetBytes - systemModelBytes - KVCacheSpec.systemComputeBytes(batchSize: 512, useMtp: true))
        XCTAssertLessThan(plan.bindingKvBudgetBytes,
                          8_053_063_680 - plan.computeReserveBytes)
    }

    func testMetalPrewarmIsGatedOnContextSize() {
        XCTAssertTrue(KVCacheSpec.needsMetalPrewarm(contextSize: 131_072))
        XCTAssertTrue(KVCacheSpec.needsMetalPrewarm(contextSize: 32_768),
                      "the threshold itself is pre-warmed")
        XCTAssertFalse(KVCacheSpec.needsMetalPrewarm(contextSize: 32_767))
        // Regression: the gate once compared the micro-batch, which never
        // exceeds 1024, so the pre-warm never ran for any context.
        XCTAssertFalse(KVCacheSpec.needsMetalPrewarm(contextSize: 1024))
    }

    // MARK: - Which clamp decided the context

    func testContextClampNamesTheBindingLimit() {
        // The device's own case (2026-10-18): requested 262,144, hard ceiling
        // 131,072, memory room for hundreds of thousands of tokens. The
        // *ceiling* decided — yet the on-device message said "reduced to fit
        // device memory", blaming memory for a request that was simply above
        // the hard cap (the field default is 262,144, so it printed on every
        // start).
        XCTAssertEqual(
            KVCacheSpec.contextClamp(requested: 262_144, windowCap: 131_072, memoryCap: 400_000),
            .modelWindow(cap: 131_072))
        // Memory binds when it is the smaller cap.
        XCTAssertEqual(
            KVCacheSpec.contextClamp(requested: 262_144, windowCap: 131_072, memoryCap: 83_968),
            .memoryBudget(cap: 83_968))
        // Request small enough that nothing clamps.
        XCTAssertEqual(
            KVCacheSpec.contextClamp(requested: 4_096, windowCap: 131_072, memoryCap: 90_000),
            .notReduced)
        // A window below the request wins even with roomy memory.
        XCTAssertEqual(
            KVCacheSpec.contextClamp(requested: 8_192, windowCap: 4_096, memoryCap: 90_000),
            .modelWindow(cap: 4_096))
        // Ties go to memory: that is the message worth printing, because it is
        // the one the user can act on (KV type, context, model size).
        XCTAssertEqual(
            KVCacheSpec.contextClamp(requested: 9_000, windowCap: 8_000, memoryCap: 8_000),
            .memoryBudget(cap: 8_000))
    }

    // MARK: - YaRN scaling is derived from the target context

    func testYarnFactorMatchesTheValidatedRecipeAt131k() {
        // Qwen's validated recipe: --rope-scaling yarn --rope-scale 4
        // --yarn-orig-ctx 32768 extends 32K to 131,072. The factor IS the
        // extension ratio, so the same recipe must produce it at 131,072.
        XCTAssertEqual(KVCacheSpec.yarnOrigCtx, 32_768)
        XCTAssertEqual(KVCacheSpec.yarnFactor(forContext: 131_072), 4.0, accuracy: 1e-6)
        XCTAssertEqual(KVCacheSpec.yarnRopeFreqScale(forContext: 131_072), 0.25, accuracy: 1e-6)
        // llama.cpp computes factor = 1 / rope_freq_scale.
        XCTAssertEqual(
            KVCacheSpec.yarnRopeFreqScale(forContext: 131_072)
                * KVCacheSpec.yarnFactor(forContext: 131_072), 1.0, accuracy: 1e-6)
    }

    func testYarnFactorTracksTheContextNotAConstant() {
        // The whole point of deriving it: 262,144 needs twice the extension.
        XCTAssertEqual(KVCacheSpec.yarnFactor(forContext: 262_144), 8.0, accuracy: 1e-6)
        XCTAssertEqual(KVCacheSpec.yarnRopeFreqScale(forContext: 262_144), 0.125, accuracy: 1e-6)
        // At or below the original window there is nothing to extend — a fixed
        // factor 4 used to over-stretch these positions for no reason.
        XCTAssertEqual(KVCacheSpec.yarnFactor(forContext: 32_768), 1.0, accuracy: 1e-6)
        XCTAssertEqual(KVCacheSpec.yarnFactor(forContext: 16_000), 1.0, accuracy: 1e-6)
        // Rounded UP: a factor below the ratio would leave positions past the
        // trained window unscaled.
        XCTAssertEqual(KVCacheSpec.yarnFactor(forContext: 32_769), 2.0, accuracy: 1e-6)
        XCTAssertEqual(KVCacheSpec.yarnFactor(forContext: 100_000), 4.0, accuracy: 1e-6)
    }

    func testHardCeilingAllows256kWithYarn() {
        // Raised from 131,072 so a 262,144 request can actually take effect
        // (32768 × 8). Without long context the trained window still caps it.
        XCTAssertEqual(KVCacheSpec.hardMaxContext, 262_144)
        XCTAssertEqual(
            KVCacheSpec.contextCap(requested: 262_144, nCtxTrain: 32_768, longContext: true),
            262_144)
        XCTAssertEqual(
            KVCacheSpec.contextCap(requested: 262_144, nCtxTrain: 32_768, longContext: false),
            32_768)
        XCTAssertEqual(
            KVCacheSpec.contextCap(requested: 524_288, nCtxTrain: 32_768, longContext: true),
            262_144)
    }

    // MARK: - Every context the engine allocates counts — at its real size

    func testDraftKVLayersAreTheModelsNextnBlocks() {
        // The draft context is typed LLAMA_CONTEXT_TYPE_MTP, so llama.cpp builds
        // only the model's nextn blocks. The device log settled it (2026-10-18,
        // build 698dbbf): at 80,128 tokens the target context allocated
        // 1,330.25 MiB and the draft context 166.28 MiB — 2,176 B/token, exactly
        // one of the target's eight layers (nextn_predict_layers = 1). A flat
        // "second cache" charged the draft eight times what it stores.
        XCTAssertEqual(KVCacheSpec.draftKVLayers(nextnLayers: 1, useMtp: true), 1)
        XCTAssertEqual(KVCacheSpec.draftKVLayers(nextnLayers: 3, useMtp: true), 3)
        XCTAssertEqual(KVCacheSpec.draftKVLayers(nextnLayers: 1, useMtp: false), 0,
                       "no draft context exists without MTP")
        // A model reporting no nextn block cannot be drafted at all (the MTP
        // graph aborts), so a zero is a mis-report: the draft cache must never
        // be charged nothing.
        XCTAssertEqual(KVCacheSpec.draftKVLayers(nextnLayers: 0, useMtp: true), 1)
    }

    func testChargedKvBytesPerTokenAddsTheDraftCacheOnly() {
        // Device numbers: 8 KV layers x 4 heads x 256 dims at q8_0 = 17,408
        // B/token for the target, 2,176 for the one-layer draft.
        let target = KVCacheSpec.kvBytesPerToken(
            nLayer: 8, headDimK: 256, headDimV: 256, nHeadKV: 4, type: .q8_0)
        let draft = KVCacheSpec.kvBytesPerToken(
            nLayer: 1, headDimK: 256, headDimV: 256, nHeadKV: 4, type: .q8_0)
        XCTAssertEqual(target, 17_408)
        XCTAssertEqual(draft, 2_176)
        let charged = KVCacheSpec.chargedKvBytesPerToken(targetKvBytesPerToken: target,
                                                         draftKvBytesPerToken: draft)
        XCTAssertEqual(charged, 19_584)
        // llama.cpp's own two buffers at 80,128 tokens: 1,330.25 + 166.28 MiB.
        XCTAssertEqual(80_128 * charged, 1_569_226_752)
        // MTP off adds nothing; a zero total would make the clamp unbounded.
        XCTAssertEqual(KVCacheSpec.chargedKvBytesPerToken(targetKvBytesPerToken: target,
                                                          draftKvBytesPerToken: 0), 17_408)
        XCTAssertEqual(KVCacheSpec.chargedKvBytesPerToken(targetKvBytesPerToken: 0,
                                                          draftKvBytesPerToken: 0), 1)
    }

    func testMaxContextByMemoryReclaimsTheDraftOverCharge() {
        // A historical 6 GiB-tier KV budget (5,905,580,032 − model − 320 MiB).
        // This test pins the per-token charge math only; the compute-reserve
        // policy is covered by the context-plan tests above.
        let kvBudget = 2_789_740_288
        let target = 17_408
        // The old charge — a second full cache — is why the request was clamped.
        XCTAssertEqual(
            KVCacheSpec.maxContextByMemory(kvBudgetBytes: kvBudget,
                                           chargedBytesPerToken: target * 2),
            80_128, "the old two-cache charge, i.e. the device's observed clamp")
        // The real charge backs a 78% larger window from the same budget.
        XCTAssertEqual(
            KVCacheSpec.maxContextByMemory(kvBudgetBytes: kvBudget,
                                           chargedBytesPerToken: 19_584),
            142_336, "target 17,408 + draft 2,176")
        // MTP off: one cache, 160,256.
        XCTAssertEqual(
            KVCacheSpec.maxContextByMemory(kvBudgetBytes: kvBudget,
                                           chargedBytesPerToken: target),
            160_256)
        // q4_0 KV shrinks both caches enough for the full 262,144 window.
        let q4Charged = KVCacheSpec.chargedKvBytesPerToken(targetKvBytesPerToken: 9_216,
                                                           draftKvBytesPerToken: 1_152)
        XCTAssertGreaterThanOrEqual(
            KVCacheSpec.maxContextByMemory(kvBudgetBytes: kvBudget,
                                           chargedBytesPerToken: q4Charged),
            262_144)
        // Alignment and degenerate inputs.
        XCTAssertEqual(
            KVCacheSpec.maxContextByMemory(kvBudgetBytes: 300, chargedBytesPerToken: 1), 256)
        XCTAssertEqual(
            KVCacheSpec.maxContextByMemory(kvBudgetBytes: 100, chargedBytesPerToken: 1), 0)
        XCTAssertEqual(
            KVCacheSpec.maxContextByMemory(kvBudgetBytes: -1, chargedBytesPerToken: 1), 0,
            "a reserve larger than the budget must not produce a negative context")
    }
}
