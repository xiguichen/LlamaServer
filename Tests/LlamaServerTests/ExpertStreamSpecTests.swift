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
        XCTAssertEqual(ExpertStreamSpec.qwen4TrunkLayers, 40)
        XCTAssertEqual(ExpertStreamSpec.qwen4BytesPerLayerSlot, 1_770_000)
        XCTAssertEqual(ExpertStreamSpec.qwen4BytesPerSlot, 40 * 1_770_000)
        XCTAssertEqual(ExpertStreamSpec.maxSlots, 32)
        XCTAssertEqual(ExpertStreamSpec.prefetchCap, 4)
    }

    func testDraftCacheSizingIsOneNextnLayer() {
        // The draft context runs one nextn layer, not the 40 trunk layers: a
        // draft slot costs 1/40 of qwen4BytesPerSlot. The fork rejects a group
        // below n_expert_used = 8 ("too small to hold the experts of one
        // token"), and its bank needs one extra slice + alignment overhead.
        XCTAssertEqual(ExpertStreamSpec.qwen4ExpertsPerToken, 8)
        XCTAssertEqual(ExpertStreamSpec.qwen4DraftMinSlots, 8)
        XCTAssertEqual(ExpertStreamSpec.qwen4DraftOverheadBytes,
                       ExpertStreamSpec.qwen4BytesPerLayerSlot + 64 * 1024)
        let oneSlot = ExpertStreamSpec.draftCacheBytes(slots: 1)
        XCTAssertEqual(oneSlot,
                       1 * ExpertStreamSpec.qwen4BytesPerLayerSlot
                       + ExpertStreamSpec.qwen4DraftOverheadBytes)
        XCTAssertEqual(ExpertStreamSpec.draftCacheBytes(slots: 0), 0)
        XCTAssertEqual(ExpertStreamSpec.draftCacheBytes(slots: 8),
                       8 * ExpertStreamSpec.qwen4BytesPerLayerSlot
                       + ExpertStreamSpec.qwen4DraftOverheadBytes)

        // One byte short of the 8-slot floor means no draft cache.
        let floorBytes = ExpertStreamSpec.draftCacheBytes(slots: 8)
        XCTAssertEqual(ExpertStreamSpec.draftSlots(budgetBytes: floorBytes - 1), 0)
        XCTAssertEqual(ExpertStreamSpec.draftSlots(budgetBytes: floorBytes), 8)
        XCTAssertEqual(ExpertStreamSpec.draftSlots(budgetBytes: 100 * GiB),
                       ExpertStreamSpec.maxSlots)
        XCTAssertEqual(ExpertStreamSpec.draftSlots(budgetBytes: floorBytes, maxSlots: 8), 8)
        XCTAssertEqual(ExpertStreamSpec.draftSlots(budgetBytes: 100 * GiB, maxSlots: 4), 0,
                       "a cap below the floor cannot fund a valid draft group")
        XCTAssertEqual(ExpertStreamSpec.resolvedPrefetchCap(slots: 8),
                       ExpertStreamSpec.prefetchCap)
    }

    func testTargetMTPFloorCoversTheVerifyBatch() {
        // Target verify decodes [idLast] + maxDraft drafts in one batch; each
        // row selects 8 experts, and llama_moe_cache skips a cached layer when
        // n_tokens * n_expert_used exceeds its group's total slots.
        XCTAssertEqual(ExpertStreamSpec.mtpTargetGroupSlots(maxDraft: 0), 8)
        XCTAssertEqual(ExpertStreamSpec.mtpTargetGroupSlots(maxDraft: 1), 16)
        XCTAssertEqual(ExpertStreamSpec.mtpTargetGroupSlots(maxDraft: 2), 24)
        XCTAssertEqual(ExpertStreamSpec.mtpTargetGroupSlots(maxDraft: 3), 32)

        // The device bank is one shared pool across the 40 trunk layers, so a
        // 3-row verify batch's 24 group slices fit in one planned slot (which
        // buys ~40 slices). The CPU slot cache is per layer and runs at
        // n_ubatch 1, so one token's 8 experts must fit per layer.
        XCTAssertEqual(ExpertStreamSpec.mtpTargetMinSlots(maxDraft: 2, deviceCache: true), 1)
        XCTAssertEqual(ExpertStreamSpec.mtpTargetMinSlots(maxDraft: 4, deviceCache: true), 2,
                       "40 group slices need 41 with the fork's extra bank slice")
        XCTAssertEqual(ExpertStreamSpec.mtpTargetMinSlots(maxDraft: 5, deviceCache: true), 2)
        XCTAssertEqual(ExpertStreamSpec.mtpTargetMinSlots(
            maxDraft: 2, deviceCache: true, trunkLayers: 10), 3)
        XCTAssertEqual(ExpertStreamSpec.mtpTargetMinSlots(maxDraft: 2, deviceCache: false), 8)
        XCTAssertEqual(ExpertStreamSpec.mtpTargetMinSlots(maxDraft: 5, deviceCache: false), 8)

        // A plan below the floor funds nothing and charges no reserve; exactly
        // the floor is accepted. A 0-slot cache must not charge safety bytes.
        let context = 1 * GiB
        let cost = ExpertStreamSpec.qwen4BytesPerSlot
        let floorLeft = 8 * cost
        let short = ExpertStreamSpec.plan(
            kvBudgetBytes: context + ExpertStreamSpec.safetyBytes + floorLeft - 1,
            contextBytes: context,
            bytesPerSlot: cost,
            minSlots: 8)
        XCTAssertEqual(short.slots, 0)
        XCTAssertEqual(short.reserveBytes, 0)
        let exact = ExpertStreamSpec.plan(
            kvBudgetBytes: context + ExpertStreamSpec.safetyBytes + floorLeft,
            contextBytes: context,
            bytesPerSlot: cost,
            minSlots: 8)
        XCTAssertEqual(exact.slots, 8)
        XCTAssertEqual(exact.reserveBytes,
                       8 * cost + ExpertStreamSpec.safetyBytes)
    }

    func testMTPOffPlanIsUnchangedByTheFloorArgument() {
        // MTP off keeps the old single-cache policy exactly: a tight leftover
        // that buys 10 slots still buys 10 slots (no 24-slot MTP floor).
        let context = 2 * GiB
        let budget = context + ExpertStreamSpec.safetyBytes
            + 10 * ExpertStreamSpec.qwen4BytesPerSlot
        let old = ExpertStreamSpec.plan(kvBudgetBytes: budget,
                                        contextBytes: context,
                                        bytesPerSlot: ExpertStreamSpec.qwen4BytesPerSlot)
        let new = ExpertStreamSpec.plan(kvBudgetBytes: budget,
                                        contextBytes: context,
                                        bytesPerSlot: ExpertStreamSpec.qwen4BytesPerSlot,
                                        minSlots: 0)
        XCTAssertEqual(old, new)
        XCTAssertEqual(old.slots, 10)
    }

    func testMTPPlanFundsBothCachesFromOneSafetyMargin() {
        let context = 1 * GiB
        let targetCost = ExpertStreamSpec.qwen4BytesPerSlot
        // Enough for the 32-slot target cap, the 32-slot draft cap, and slack.
        let budget = context + ExpertStreamSpec.safetyBytes
            + 32 * targetCost
            + ExpertStreamSpec.draftCacheBytes(slots: 32)
            + 10 * MiB
        let plan = ExpertStreamSpec.planMTP(
            kvBudgetBytes: budget, contextBytes: context, maxDraft: 2)
        XCTAssertEqual(plan.target.slots, 32)
        XCTAssertEqual(plan.draftSlots, 32)
        XCTAssertEqual(plan.draftCacheBytes,
                       ExpertStreamSpec.draftCacheBytes(slots: 32))
        XCTAssertEqual(plan.reserveBytes,
                       plan.target.cacheBytes + plan.draftCacheBytes
                       + ExpertStreamSpec.safetyBytes)
        XCTAssertLessThanOrEqual(plan.reserveBytes, budget - context)
        XCTAssertTrue(plan.target.prefetch)

        // Full-bank target cap: the draft minimum is still held back, so a
        // 256-slot target bank cannot consume the draft's cache.
        let fullBudget = context + ExpertStreamSpec.safetyBytes
            + 50 * targetCost + ExpertStreamSpec.draftCacheBytes(slots: 8)
        let full = ExpertStreamSpec.planMTP(
            kvBudgetBytes: fullBudget, contextBytes: context, maxDraft: 2,
            targetMaxSlots: 256)
        XCTAssertEqual(full.target.slots, 50)
        XCTAssertEqual(full.draftSlots, 8)
        XCTAssertEqual(full.reserveBytes,
                       full.target.cacheBytes + full.draftCacheBytes
                       + ExpertStreamSpec.safetyBytes)
        XCTAssertLessThanOrEqual(full.reserveBytes, fullBudget - context)

        // A tight leftover below 24 planned slots (the old 24-slot floor)
        // still funds a device target cache: the shared group only needs 24
        // slices, which one planned slot buys. Both minimums fit here.
        let tightBudget = context + ExpertStreamSpec.safetyBytes
            + 13 * targetCost + ExpertStreamSpec.draftCacheBytes(slots: 8)
        let tight = ExpertStreamSpec.planMTP(
            kvBudgetBytes: tightBudget, contextBytes: context, maxDraft: 2)
        XCTAssertEqual(tight.target.slots, 13)
        XCTAssertEqual(tight.draftSlots, 8)
        XCTAssertEqual(tight.reserveBytes,
                       tight.target.cacheBytes + tight.draftCacheBytes
                       + ExpertStreamSpec.safetyBytes)
    }

    func testMTPPlanTargetFloorWinsWhenBothMinimumsDoNotFit() {
        let context = 1 * GiB
        let targetCost = ExpertStreamSpec.qwen4BytesPerSlot
        // Exactly the target floor, with no room for the draft minimum: fund
        // the target; draft stays off. The device floor is one planned slot
        // (a shared 40-layer group), the CPU floor is 8 per-layer slots.
        for (deviceCache, targetSlots) in [(true, 1), (false, 8)] {
            let budget = context + ExpertStreamSpec.safetyBytes
                + targetSlots * targetCost
            let plan = ExpertStreamSpec.planMTP(
                kvBudgetBytes: budget, contextBytes: context, maxDraft: 2,
                deviceCache: deviceCache)
            XCTAssertEqual(plan.target.slots, targetSlots)
            XCTAssertEqual(plan.draftSlots, 0)
            XCTAssertEqual(plan.draftCacheBytes, 0)
            XCTAssertEqual(plan.reserveBytes,
                           targetSlots * targetCost + ExpertStreamSpec.safetyBytes)
        }
    }

    func testMTPPlanUsesDraftOnlyWhenTheTargetFloorCannotFit() {
        let context = 1 * GiB
        let draftMin = ExpertStreamSpec.draftCacheBytes(slots: 8)
        let budget = context + ExpertStreamSpec.safetyBytes + draftMin
        for deviceCache in [true, false] {
            let plan = ExpertStreamSpec.planMTP(
                kvBudgetBytes: budget, contextBytes: context, maxDraft: 2,
                deviceCache: deviceCache)
            XCTAssertEqual(plan.target.slots, 0)
            XCTAssertEqual(plan.target.reserveBytes, 0)
            XCTAssertEqual(plan.draftSlots, 8)
            XCTAssertEqual(plan.draftCacheBytes, draftMin)
            XCTAssertEqual(plan.reserveBytes,
                           draftMin + ExpertStreamSpec.safetyBytes)
        }
    }

    func testMTPPlanEmptyLeftoverChargesNothing() {
        let context = 1 * GiB
        let plan = ExpertStreamSpec.planMTP(
            kvBudgetBytes: context + ExpertStreamSpec.safetyBytes - 1,
            contextBytes: context, maxDraft: 2)
        XCTAssertEqual(plan.target.slots, 0)
        XCTAssertEqual(plan.draftSlots, 0)
        XCTAssertEqual(plan.draftCacheBytes, 0)
        XCTAssertEqual(plan.reserveBytes, 0)
        XCTAssertFalse(plan.target.prefetch)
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

    func testRaisedPrefetchCapIsBoundedByTheCachesRoom() {
        // CPU slots: half the per-layer slots.
        XCTAssertEqual(ExpertStreamSpec.resolvedPrefetchCap(slots: 32, cap: 24), 16)
        XCTAssertEqual(ExpertStreamSpec.resolvedPrefetchCap(slots: 8, cap: 24), 4)
        // Device bank: one planned slot is `trunkLayers` group slices.
        XCTAssertEqual(ExpertStreamSpec.resolvedPrefetchCap(slots: 32, cap: 24, deviceCache: true), 24)
        XCTAssertEqual(ExpertStreamSpec.resolvedPrefetchCap(slots: 1, cap: 24, deviceCache: true), 20)
        XCTAssertEqual(ExpertStreamSpec.resolvedPrefetchCap(slots: 0, cap: 24, deviceCache: true), 0)
        XCTAssertEqual(ExpertStreamSpec.resolvedPrefetchCap(slots: 32, cap: 0, deviceCache: true), 1)
        XCTAssertEqual(ExpertStreamSpec.prefetchCapChoices.first, ExpertStreamSpec.prefetchCap)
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

    func testMTPPlanReserveFitsBesideTheGrantedContext() {
        // App flow with MTP on: plan the context with the target + draft KV
        // charge, size both caches from the leftover, then re-plan with the
        // combined reserve. The context is granted first and must not shrink.
        let budget = 8_053_063_680
        let bpt = 10_368
        let desired = 131_072
        let first = KVCacheSpec.contextPlan(
            budgetBytes: budget, modelBytes: 0,
            chargedBytesPerToken: bpt,
            desiredContext: desired, useMtp: true)
        XCTAssertEqual(first.contextSize, desired)
        let contextBytes = first.contextSize * bpt
        let mtp = ExpertStreamSpec.planMTP(
            kvBudgetBytes: first.bindingKvBudgetBytes,
            contextBytes: contextBytes,
            maxDraft: 2, deviceCache: true)
        XCTAssertGreaterThanOrEqual(mtp.target.slots, 1)
        XCTAssertGreaterThanOrEqual(mtp.draftSlots, 8)
        XCTAssertLessThanOrEqual(mtp.reserveBytes,
                                 first.bindingKvBudgetBytes - contextBytes)

        let final = KVCacheSpec.contextPlan(
            budgetBytes: budget, modelBytes: 0,
            chargedBytesPerToken: bpt,
            desiredContext: desired, useMtp: true,
            extraReserveBytes: mtp.reserveBytes)
        XCTAssertEqual(final.contextSize, desired)
        XCTAssertEqual(final.extraReserveBytes, mtp.reserveBytes)
        XCTAssertGreaterThanOrEqual(final.bindingKvBudgetBytes, contextBytes)
    }

    func testQwen4Batch2048MTPKeepsTheFull32SlotBank() {
        // Measured on device 2026-12-23 (build c72045a, Qwen4-35B-A3B
        // IQ2_XS, 132,214 ctx q4_0, MTP on): the 2,048 target workspace is
        // 2,356.51 MiB, not the old 4,400 MiB extrapolation. With the
        // tightened reserve the opt-in 2,048 prefill batch keeps the same
        // 32-slot target bank and 32-slot draft cache as batch 1024.
        let budget = 8_053_063_680
        let bpt = 6_336 // 5,760 target + 576 draft x1 nextn
        let desired = 132_214
        let first = KVCacheSpec.contextPlan(
            budgetBytes: budget, modelBytes: 0,
            chargedBytesPerToken: bpt,
            desiredContext: desired, useMtp: true,
            largePrefillBatch: true)
        XCTAssertEqual(first.batchSize, 2048)
        XCTAssertEqual(first.contextSize, desired)
        XCTAssertEqual(first.computeReserveBytes, 3_800 * MiB)

        let contextBytes = first.contextSize * bpt
        let mtp = ExpertStreamSpec.planMTP(
            kvBudgetBytes: first.bindingKvBudgetBytes,
            contextBytes: contextBytes,
            maxDraft: 2, deviceCache: true)
        XCTAssertEqual(mtp.target.slots, 32)
        XCTAssertEqual(mtp.draftSlots, 32)

        let final = KVCacheSpec.contextPlan(
            budgetBytes: budget, modelBytes: 0,
            chargedBytesPerToken: bpt,
            desiredContext: desired, useMtp: true,
            extraReserveBytes: mtp.reserveBytes,
            largePrefillBatch: true)
        XCTAssertEqual(final.batchSize, 2048)
        XCTAssertEqual(final.contextSize, desired)
        XCTAssertGreaterThanOrEqual(final.bindingKvBudgetBytes, contextBytes)
    }

    func testMTPPlanKeepsTheFullWindowAndFundsTheDeviceTargetCache() {
        // The measured-working q4_0 + MTP 262,144 configuration has ~1.08 GB
        // leftover after context + safety. The old 24-per-layer floor rejected
        // that leftover (940 plan slots' worth) and turned the device target
        // cache off; one shared-group slot covers the 3-row verify batch, so
        // the leftover funds ~15 target slots plus the draft minimum.
        let budget = 8_053_063_680
        let bpt = 10_368
        let desired = 262_144
        let first = KVCacheSpec.contextPlan(
            budgetBytes: budget, modelBytes: 0,
            chargedBytesPerToken: bpt,
            desiredContext: desired, useMtp: true)
        XCTAssertEqual(first.contextSize, desired)
        XCTAssertEqual(first.batchSize, 1024)

        let contextBytes = first.contextSize * bpt
        let mtp = ExpertStreamSpec.planMTP(
            kvBudgetBytes: first.bindingKvBudgetBytes,
            contextBytes: contextBytes,
            maxDraft: 2, deviceCache: true)
        XCTAssertEqual(mtp.target.slots, 15)
        XCTAssertGreaterThanOrEqual(mtp.draftSlots, 8)
        XCTAssertLessThanOrEqual(mtp.reserveBytes,
                                 first.bindingKvBudgetBytes - contextBytes)

        let final = KVCacheSpec.contextPlan(
            budgetBytes: budget, modelBytes: 0,
            chargedBytesPerToken: bpt,
            desiredContext: desired, useMtp: true,
            extraReserveBytes: mtp.reserveBytes)
        XCTAssertEqual(final.contextSize, desired,
                       "the MTP caches must not shrink the granted window")
        XCTAssertEqual(final.batchSize, 1024)
        XCTAssertGreaterThanOrEqual(final.bindingKvBudgetBytes, contextBytes)
    }
}
