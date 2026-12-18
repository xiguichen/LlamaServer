import Foundation
import XCTest

/// Server settings/model state explicitly saved across app restarts so a
/// persisted KV prompt snapshot's `EngineConfigSpec.cacheKey` still matches
/// after relaunch.
final class ServerLaunchStateTests: XCTestCase {

    private func makeDefaults() -> UserDefaults {
        let suite = "ServerLaunchStateTests-\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suite)!
        defaults.removePersistentDomain(forName: suite)
        return defaults
    }

    func testMissingOrCorruptStateFallsBackToDefaults() {
        let defaults = makeDefaults()
        XCTAssertEqual(ServerLaunchStateStore.load(from: defaults), .defaults)
        defaults.set(Data("not json".utf8), forKey: ServerLaunchStateStore.defaultsKey)
        XCTAssertEqual(ServerLaunchStateStore.load(from: defaults), .defaults)
    }

    func testRoundTripRestoresModelSettingsAndRunningIntent() {
        let defaults = makeDefaults()
        let state = ServerLaunchState(
            port: "8444",
            contextSize: "131072",
            useMtp: true,
            useDeviceExpertCache: true,
            useExpertPrefetch: false,
            kvCacheType: "q4_0",
            longContextYarn: true,
            selectedModelName: "Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf",
            wasRunning: true)
        ServerLaunchStateStore.save(state, to: defaults)
        XCTAssertEqual(ServerLaunchStateStore.load(from: defaults), state)
    }

    func testRestoredStateKeepsEngineConfigCacheKeyStable() {
        let defaults = makeDefaults()
        let state = ServerLaunchState(
            port: "8443",
            contextSize: "262144",
            useMtp: false,
            useDeviceExpertCache: true,
            useExpertPrefetch: true,
            kvCacheType: "q4_0",
            longContextYarn: true,
            selectedModelName: "model.gguf",
            wasRunning: true)
        let modelPath = "/docs/models/model.gguf"
        let before = EngineConfigSpec.cacheKey(
            modelPath: modelPath, contextSize: Int(state.contextSize)!, kvCacheType: state.kvCacheType,
            yarnLongContext: state.longContextYarn, useMtp: state.useMtp,
            deviceExpertCache: state.useDeviceExpertCache, expertPrefetch: state.useExpertPrefetch)
        ServerLaunchStateStore.save(state, to: defaults)
        let restored = ServerLaunchStateStore.load(from: defaults)
        let after = EngineConfigSpec.cacheKey(
            modelPath: modelPath, contextSize: Int(restored.contextSize)!, kvCacheType: restored.kvCacheType,
            yarnLongContext: restored.longContextYarn, useMtp: restored.useMtp,
            deviceExpertCache: restored.useDeviceExpertCache, expertPrefetch: restored.useExpertPrefetch)
        XCTAssertEqual(before, after,
                       "persisted snapshot lookup must use the same cache key after app restart")
    }
}
