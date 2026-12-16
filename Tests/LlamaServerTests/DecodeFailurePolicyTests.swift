import XCTest

/// Tests for what happens to the context after a failed `llama_decode`.
///
/// Why this exists: on a device-memory MoE model the fork's expert cache tears
/// down by waiting on the Metal upload event of every busy staging slot, and a
/// GPU reset never signals it — `llama_free()` then aborts the process (device
/// crash 2026-12-16 10:30:25, `ggml_abort` in
/// `ggml_metal_device_event_synchronize` under `~moe_cache_reader`). The choice
/// between "rebuild the context" and "abandon it" is pure, so it is pinned here.
final class DecodeFailurePolicyTests: XCTestCase {

    func testRebuildsTheContextWithoutADeviceExpertCache() {
        XCTAssertEqual(DecodeFailurePolicy.recovery(deviceCacheBytes: 0), .rebuildContext,
                       "a CPU-slot or non-MoE context has no staging ring, so freeing it is safe and the retry can recover")
    }

    func testAbandonsTheContextWithADeviceExpertCache() {
        XCTAssertEqual(DecodeFailurePolicy.recovery(deviceCacheBytes: 32 * 70 * 1024 * 1024), .abandonContext,
                       "freeing it would abort in ~moe_cache_reader, and slot reuse takes the same event wait")
    }

    func testAnyDeviceCacheSizeAbandons() {
        XCTAssertEqual(DecodeFailurePolicy.recovery(deviceCacheBytes: 1), .abandonContext,
                       "the rule is deliberately conservative: any non-zero moe_cache_size is treated as a context whose teardown can abort")
    }
}
