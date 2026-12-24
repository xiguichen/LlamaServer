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

    func testContextSizeSnapsToNearestPickerChoice() {
        XCTAssertEqual(ServerLaunchState.snappedContextSize("131072"), "131072")
        XCTAssertEqual(ServerLaunchState.snappedContextSize("204800"), "204800")
        XCTAssertEqual(ServerLaunchState.snappedContextSize("132214"), "131072")
        XCTAssertEqual(ServerLaunchState.snappedContextSize("262144"), "204800")
        XCTAssertEqual(ServerLaunchState.snappedContextSize("4096"), "131072")
        XCTAssertEqual(ServerLaunchState.snappedContextSize("abc"), "131072")
        XCTAssertTrue(ServerLaunchState.contextSizeChoices.contains(Int(ServerLaunchState.defaults.contextSize)!))
    }

    func testRoundTripRestoresModelSettingsAndRunningIntent() {
        let defaults = makeDefaults()
        let state = ServerLaunchState(
            port: "8444",
            contextSize: "131072",
            useMtp: true,
            useDeviceExpertCache: true,
            useExpertPrefetch: false,
            useFullExpertBank: true,
            useLargePrefillBatch: true,
            useInMemorySnapshot: true,
            expertPrefetchCap: 16,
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
            useFullExpertBank: true,
            useLargePrefillBatch: true,
            useInMemorySnapshot: true,
            kvCacheType: "q4_0",
            longContextYarn: true,
            selectedModelName: "model.gguf",
            wasRunning: true)
        let modelPath = "/docs/models/model.gguf"
        let before = EngineConfigSpec.cacheKey(
            modelPath: modelPath, contextSize: Int(state.contextSize)!, kvCacheType: state.kvCacheType,
            yarnLongContext: state.longContextYarn, useMtp: state.useMtp,
            deviceExpertCache: state.useDeviceExpertCache, expertPrefetch: state.useExpertPrefetch,
            fullExpertBank: state.useFullExpertBank,
            largePrefillBatch: state.useLargePrefillBatch,
            inMemorySnapshot: state.useInMemorySnapshot)
        ServerLaunchStateStore.save(state, to: defaults)
        let restored = ServerLaunchStateStore.load(from: defaults)
        let after = EngineConfigSpec.cacheKey(
            modelPath: modelPath, contextSize: Int(restored.contextSize)!, kvCacheType: restored.kvCacheType,
            yarnLongContext: restored.longContextYarn, useMtp: restored.useMtp,
            deviceExpertCache: restored.useDeviceExpertCache, expertPrefetch: restored.useExpertPrefetch,
            fullExpertBank: restored.useFullExpertBank,
            largePrefillBatch: restored.useLargePrefillBatch,
            inMemorySnapshot: restored.useInMemorySnapshot)
        XCTAssertEqual(before, after,
                       "persisted snapshot lookup must use the same cache key after app restart")
    }

    /// iOS can move the app's data container (new UUID directory) on an
    /// update/reinstall while Documents/models survives. The snapshot key must
    /// use the model file name so it still matches in the new container.
    func testPromptSnapshotKeyIsIndependentOfSandboxContainerPath() {
        let oldPath = "/var/mobile/Containers/Data/Application/OLD/Documents/models/model.gguf"
        let newPath = "/var/mobile/Containers/Data/Application/NEW/Documents/models/model.gguf"
        let oldKey = EngineConfigSpec.promptSnapshotKey(
            modelName: (oldPath as NSString).lastPathComponent,
            contextSize: 262144, kvCacheType: "q8_0", yarnLongContext: false,
            useMtp: false, deviceExpertCache: false, expertPrefetch: true)
        let newKey = EngineConfigSpec.promptSnapshotKey(
            modelName: (newPath as NSString).lastPathComponent,
            contextSize: 262144, kvCacheType: "q8_0", yarnLongContext: false,
            useMtp: false, deviceExpertCache: false, expertPrefetch: true)
        XCTAssertEqual(oldKey, newKey,
                       "a container move must not change the persisted snapshot key")
        XCTAssertEqual(oldKey, "model.gguf|262144|q8_0|false|false|false|true")
        XCTAssertNotEqual(oldKey,
                          EngineConfigSpec.promptSnapshotKey(
                            modelName: "model.gguf", contextSize: 262144,
                            kvCacheType: "q4_0", yarnLongContext: false,
                            useMtp: false, deviceExpertCache: false, expertPrefetch: true),
                          "settings must still distinguish engine configs")
    }

    func testLegacySavedStateWithoutFullBankDecodesAsOff() {
        // State written before the Full expert bank toggle has no such key:
        // it must still restore, with the new setting off.
        let legacy = """
        {"port":"8443","contextSize":"262144","useMtp":false,"useDeviceExpertCache":true,"useExpertPrefetch":true,"kvCacheType":"q4_0","longContextYarn":true,"selectedModelName":"model.gguf","wasRunning":true}
        """
        let defaults = makeDefaults()
        defaults.set(Data(legacy.utf8), forKey: ServerLaunchStateStore.defaultsKey)
        let restored = ServerLaunchStateStore.load(from: defaults)
        XCTAssertEqual(restored.port, "8443")
        XCTAssertEqual(restored.contextSize, "262144")
        XCTAssertTrue(restored.useDeviceExpertCache)
        XCTAssertTrue(restored.longContextYarn)
        XCTAssertEqual(restored.selectedModelName, "model.gguf")
        XCTAssertTrue(restored.wasRunning)
        XCTAssertFalse(restored.useFullExpertBank)
        XCTAssertFalse(restored.useLargePrefillBatch)
        XCTAssertFalse(restored.useInMemorySnapshot)
        XCTAssertEqual(restored.expertPrefetchCap, ExpertStreamSpec.prefetchCap)
    }
}
