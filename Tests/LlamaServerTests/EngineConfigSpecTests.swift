import Foundation
import XCTest

/// EngineConfigSpec is the cache-identity rule for the kept-alive inference
/// engine. The server reuses a loaded engine across stop/start and only
/// reloads when the `modelKey` changes. This pins the fix for a real bug:
/// `useMtp` was omitted from the key, so toggling MTP and restarting reused
/// the MTP-off engine and the toggle did nothing — which would have made an
/// on-device MTP A/B measure MTP-off twice.
final class EngineConfigSpecTests: XCTestCase {

    private func key(_ mtp: Bool,
                     ctx: Int = 131072,
                     kv: String = "q8_0",
                     yarn: Bool = true,
                     deviceCache: Bool = false,
                     prefetch: Bool = true,
                     fullBank: Bool = false,
                     largeBatch: Bool = false,
                     prefetchCap: Int = ExpertStreamSpec.prefetchCap,
                     moeTrace: Bool = false,
                     inMemorySnapshot: Bool = false,
                     path: String = "m.gguf") -> String {
        EngineConfigSpec.cacheKey(modelPath: path, contextSize: ctx,
                                  kvCacheType: kv, yarnLongContext: yarn, useMtp: mtp,
                                  deviceExpertCache: deviceCache,
                                  expertPrefetch: prefetch,
                                  fullExpertBank: fullBank,
                                  largePrefillBatch: largeBatch,
                                  prefetchCap: prefetchCap,
                                  moeTrace: moeTrace,
                                  inMemorySnapshot: inMemorySnapshot)
    }

    func testTogglingMtpChangesCacheKey() {
        XCTAssertFalse(key(false) == key(true),
                       "toggling MTP must change the cache key, else the toggle is ignored on restart")
    }

    func testSameConfigProducesSameKey() {
        // Unchanged config must still hit the fast path (no reload).
        XCTAssertEqual(key(false), key(false))
    }

    func testEachVaryingSettingChangesKey() {
        let base = key(false)
        XCTAssertFalse(base == key(false, ctx: 4096), "context size must be part of the key")
        XCTAssertFalse(base == key(false, kv: "f16"), "KV cache type must be part of the key")
        XCTAssertFalse(base == key(false, yarn: false), "YaRN must be part of the key")
        XCTAssertFalse(base == key(false, path: "other.gguf"), "model path must be part of the key")
        XCTAssertFalse(base == key(false, deviceCache: true),
                       "device expert cache must be part of the key, else the toggle is ignored on restart")
        XCTAssertFalse(base == key(false, prefetch: false),
                       "expert prefetch must be part of the key, else the A/B measures one setting twice")
        XCTAssertFalse(base == key(false, fullBank: true),
                       "full expert bank must be part of the key, else the toggle is ignored on restart")
        XCTAssertFalse(base == key(false, largeBatch: true),
                       "large prefill batch must be part of the key, else the toggle is ignored on restart")
        XCTAssertFalse(base == key(false, inMemorySnapshot: true),
                       "in-memory snapshot mode must be part of the key, else the toggle is ignored on restart")
        XCTAssertFalse(base == key(false, prefetchCap: 8),
                       "read-ahead cap must be part of the key, else the A/B measures one cap twice")
        XCTAssertFalse(base == key(false, moeTrace: true),
                       "routing trace must be part of the key, else turning it on reuses an untraced engine")
        XCTAssertEqual(key(false, prefetchCap: 8, inMemorySnapshot: true),
                       "m.gguf|131072|q8_0|true|false|false|true|prefetchCap8|inMemorySnapshot",
                       "the in-memory suffix stays last so the disk-key comparison still works")
    }

    func testDefaultKeyStaysStableForExistingSnapshots() {
        // Full expert bank is appended only when on, so the default key keeps
        // matching the KV prompt snapshot written by earlier builds.
        XCTAssertEqual(key(false),
                       "m.gguf|131072|q8_0|true|false|false|true",
                       "default cache key format must stay compatible with earlier builds")
    }

    func testManualSnapshotKeyIsSeparateFromAutomaticKeys() {
        let automatic = EngineConfigSpec.promptSnapshotKey(
            modelName: "m.gguf", contextSize: 131072, kvCacheType: "q8_0",
            yarnLongContext: true, useMtp: false, deviceExpertCache: false,
            expertPrefetch: true)
        let manual = EngineConfigSpec.manualSnapshotKey(automatic)
        XCTAssertEqual(manual, automatic + "|manual")
        XCTAssertNotEqual(manual, automatic)
        // The automatic prompt key stays independent of the RAM/disk toggle so
        // a manual disk snapshot found before or after toggling shares a key.
        XCTAssertEqual(automatic, "m.gguf|131072|q8_0|true|false|false|true")
    }

    func testModelPathStaysKeyPrefix() {
        // ServerViewModel does loadedModelKey.hasPrefix(path + "|") to detect
        // "is this file loaded" — the path must remain the key's prefix.
        let k = key(true, path: "/docs/m.gguf")
        XCTAssertTrue(k.hasPrefix("/docs/m.gguf|"))
    }
}
