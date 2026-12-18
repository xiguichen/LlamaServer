import Foundation
import XCTest

/// Expert slot cache sizing. The cache is private memory: it may only be funded
/// from KV the context plan did not need, and the context must never shrink to
/// buy cache.
final class ExpertStreamSpecTests: XCTestCase {
    private let MiB = 1024 * 1024
    private let GiB = 1024 * 1024 * 1024

    func testQwen4SlotIsTheForkCalibration() {
        // 40 MoE layers x 1.77 MB per expert slice (Qwen4-35B-A3B Q4_K_M);
        // the fork records 16 slots ~= 1.1 GB.
        XCTAssertEqual(ExpertStreamSpec.qwen4BytesPerSlot, 40 * 1_770_000)
        XCTAssertEqual(ExpertStreamSpec.maxSlots, 32)
        XCTAssertEqual(ExpertStreamSpec.prefetchCap, 4)
    }

    func testCacheOnlyTakesWhatTheContextDoesNotNeed() {
        // 5.7GiB KV budget, a 1.51GiB context, 256MiB safety: ~3.94GiB is left,
        // enough for the 32-slot cap (32 x 70.8MB = 2.27GB).
        let context = 1_509_949_440   // 262,144 x 5,760 B/token (q4_0, Qwen4)
        let budget = 5_700_000_000
        let plan = ExpertStreamSpec.plan(kvBudgetBytes: budget,
                                         contextBytes: context,
                                         bytesPerSlot: ExpertStreamSpec.qwen4BytesPerSlot)
        XCTAssertEqual(plan.slots, 32)
        XCTAssertEqual(plan.cacheBytes, 32 * ExpertStreamSpec.qwen4BytesPerSlot)
        XCTAssertEqual(plan.reserveBytes,
                       plan.cacheBytes + ExpertStreamSpec.safetyBytes)
        XCTAssertTrue(plan.prefetch)
    }

    func testTightBudgetLeavesTheContextAlone() {
        // No bytes beyond the context and the safety margin: zero slots, and no
        // reserve is charged, so the plan is exactly the one without a cache.
        let context = 2_000 * MiB
        let plan = ExpertStreamSpec.plan(kvBudgetBytes: context + 100 * MiB,
                                         contextBytes: context,
                                         bytesPerSlot: ExpertStreamSpec.qwen4BytesPerSlot)
        XCTAssertEqual(plan.slots, 0)
        XCTAssertEqual(plan.cacheBytes, 0)
        XCTAssertEqual(plan.reserveBytes, 0)
        XCTAssertFalse(plan.prefetch, "no slots means nothing to prefetch")
    }

    func testSlotCountIsCapped() {
        let plan = ExpertStreamSpec.plan(kvBudgetBytes: 100 * GiB,
                                         contextBytes: 0,
                                         bytesPerSlot: 1_000_000)
        XCTAssertEqual(plan.slots, ExpertStreamSpec.maxSlots)
    }

    func testFullBankOnlyLiftsTheCapOnTheDeviceCachePath() {
        // Default off and the CPU-slot path keep the measured 32-slot cap.
        XCTAssertEqual(ExpertStreamSpec.slotCap(deviceCache: false, fullExpertBank: true, expertCount: 256), 32)
        XCTAssertEqual(ExpertStreamSpec.slotCap(deviceCache: true, fullExpertBank: false, expertCount: 256), 32)
        // Opt-in full bank on the device cache: one slot per expert of the model.
        XCTAssertEqual(ExpertStreamSpec.slotCap(deviceCache: true, fullExpertBank: true, expertCount: 256), 256)
        // Never below the measured cap (missing/odd metadata stays safe).
        XCTAssertEqual(ExpertStreamSpec.slotCap(deviceCache: true, fullExpertBank: true, expertCount: 0), 32)

        // At 262,144 q4_0 on the 8.05 GB budget (KV budget after the 2600 MiB
        // compute reserve) the 32-slot cap leaves ~1.2 GiB unused; the full bank
        // spends it (50 slots) instead of stopping at 32.
        let budget = 8_053_063_680
        let bpt = 5_760
        let context = 262_144 * bpt
        let capped = ExpertStreamSpec.plan(kvBudgetBytes: budget - 2_600 * MiB,
                                           contextBytes: context,
                                           bytesPerSlot: ExpertStreamSpec.qwen4BytesPerSlot,
                                           maxSlots: ExpertStreamSpec.slotCap(deviceCache: true, fullExpertBank: false, expertCount: 256))
        let full = ExpertStreamSpec.plan(kvBudgetBytes: budget - 2_600 * MiB,
                                         contextBytes: context,
                                         bytesPerSlot: ExpertStreamSpec.qwen4BytesPerSlot,
                                         maxSlots: ExpertStreamSpec.slotCap(deviceCache: true, fullExpertBank: true, expertCount: 256))
        XCTAssertEqual(capped.slots, 32)
        XCTAssertEqual(full.slots, 50)
        XCTAssertEqual(full.cacheBytes, 50 * ExpertStreamSpec.qwen4BytesPerSlot)
        // Leftover after context+safety is fully spent up to one slot of slack.
        XCTAssertLessThan(full.reserveBytes - full.cacheBytes - ExpertStreamSpec.safetyBytes,
                          ExpertStreamSpec.qwen4BytesPerSlot)
    }

    func testZeroSlotCostDoesNotDivideByZero() {
        let plan = ExpertStreamSpec.plan(kvBudgetBytes: 8 * GiB,
                                         contextBytes: 1 * GiB,
                                         bytesPerSlot: 0)
        XCTAssertEqual(plan.slots, 0)
        XCTAssertEqual(plan.reserveBytes, 0)
    }

    func testPrefetchCanBeDisabled() {
        let plan = ExpertStreamSpec.plan(kvBudgetBytes: 8 * GiB,
                                         contextBytes: 1 * GiB,
                                         bytesPerSlot: ExpertStreamSpec.qwen4BytesPerSlot,
                                         prefetch: false)
        XCTAssertGreaterThan(plan.slots, 0)
        XCTAssertFalse(plan.prefetch)
    }

    func testSlotsForceSingleTokenMicroBatches() {
        // The fork aborts when a layer needs more distinct experts in one
        // micro-batch than it has slots; prompt tokens must not share one.
        XCTAssertEqual(ExpertStreamSpec.microBatch(slots: 32, batchSize: 1024), 1)
        XCTAssertEqual(ExpertStreamSpec.microBatch(slots: 1, batchSize: 512), 1)
        XCTAssertEqual(ExpertStreamSpec.microBatch(slots: 0, batchSize: 1024), 1024)
        XCTAssertEqual(ExpertStreamSpec.microBatch(slots: 0, batchSize: 0), 1)
    }

    func testDeviceCacheKeepsBatchedPrefill() {
        // `llama_moe_cache` skips a layer whose micro-batch is wider than the
        // cache, so a batch does not abort — prefill stays batched and only
        // decode (one token) uses the device bank.
        XCTAssertEqual(ExpertStreamSpec.microBatch(slots: 0, deviceCacheBytes: 2 << 30, batchSize: 1024), 1024)
        XCTAssertEqual(ExpertStreamSpec.microBatch(slots: 0, deviceCacheBytes: 2 << 30, batchSize: 0), 1)
        // No device bank keeps the CPU-slot rule.
        XCTAssertEqual(ExpertStreamSpec.microBatch(slots: 32, deviceCacheBytes: 0, batchSize: 1024), 1)
    }

    func testExpertPatternMatchesOnlyRoutedExperts() {
        let regex = try! NSRegularExpression(pattern: ExpertStreamSpec.expertTensorPattern)
        func matches(_ name: String) -> Bool {
            regex.firstMatch(in: name, range: NSRange(name.startIndex..., in: name)) != nil
        }
        XCTAssertTrue(matches("blk.3.ffn_up_exps.weight"))
        XCTAssertTrue(matches("blk.3.ffn_gate_exps.weight"))
        XCTAssertTrue(matches("blk.3.ffn_down_exps.weight"))
        XCTAssertTrue(matches("blk.3.ffn_gate_up_exps.weight"))
        XCTAssertFalse(matches("blk.3.ffn_up.weight"))
        XCTAssertFalse(matches("blk.3.ffn_down.weight"))
        XCTAssertFalse(matches("blk.3.attn_q.weight"))
        // regex_search, like the loader: the fork's pattern is substring-based
        // and also catches any expert bias, which is harmless on the host.
        XCTAssertTrue(matches("blk.3.ffn_up_exps.bias"))
    }

    func testPrefetchCapNeverExceedsTheCache() {
        XCTAssertEqual(ExpertStreamSpec.resolvedPrefetchCap(slots: 0), 0)
        XCTAssertEqual(ExpertStreamSpec.resolvedPrefetchCap(slots: 2), 1)
        XCTAssertEqual(ExpertStreamSpec.resolvedPrefetchCap(slots: 8), 4)
        XCTAssertEqual(ExpertStreamSpec.resolvedPrefetchCap(slots: 32), 4)
    }

    func testExpertsArePinnedOnlyWhenTheModelCannotFit() {
        let gb = 1024 * 1024 * 1024
        XCTAssertTrue(ExpertStreamSpec.pinsExpertsToCPU(modelBytes: 33 * gb, physicalRAM: 12 * gb))
        XCTAssertFalse(ExpertStreamSpec.pinsExpertsToCPU(modelBytes: 5 * gb, physicalRAM: 12 * gb))
        XCTAssertFalse(ExpertStreamSpec.pinsExpertsToCPU(modelBytes: 12 * gb, physicalRAM: 12 * gb),
                       "fits exactly is not over")
        XCTAssertFalse(ExpertStreamSpec.pinsExpertsToCPU(modelBytes: 0, physicalRAM: 12 * gb),
                       "unknown size must not force a policy")
    }

    // MARK: - Interaction with the context plan

    func testQwen4OnTheEightGiBTierKeepsTheWindowAndGetsSlots() {
        // The plan first grants 262,144 at batch 1024; the cache is then sized
        // from the leftover and held back, so the context stays at the window.
        let budget = 8_053_063_680
        let bpt = 5_760
        let first = KVCacheSpec.contextPlan(
            budgetBytes: budget, modelBytes: 0,
            chargedBytesPerToken: bpt,
            desiredContext: 262_144, useMtp: false)
        XCTAssertEqual(first.contextSize, 262_144)

        let cache = ExpertStreamSpec.plan(
            kvBudgetBytes: first.bindingKvBudgetBytes,
            contextBytes: first.contextSize * bpt,
            bytesPerSlot: ExpertStreamSpec.qwen4BytesPerSlot)
        XCTAssertEqual(cache.slots, 32)

        let final = KVCacheSpec.contextPlan(
            budgetBytes: budget, modelBytes: 0,
            chargedBytesPerToken: bpt,
            desiredContext: 262_144, useMtp: false,
            extraReserveBytes: cache.reserveBytes)
        XCTAssertEqual(final.contextSize, 262_144,
                       "the cache must not shrink the granted context")
        XCTAssertEqual(final.extraReserveBytes, cache.reserveBytes)
        XCTAssertGreaterThanOrEqual(final.bindingKvBudgetBytes, 262_144 * bpt)
    }
}
