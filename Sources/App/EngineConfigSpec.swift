import Foundation

/// Pure cache-identity rules for the kept-alive inference engine.
///
/// The server reuses a loaded engine across stop/start for a fast restart and
/// only reloads when the `modelKey` changes. That key must capture EVERY
/// `LlamaInference` constructor input the UI can vary — omitting one means
/// toggling that setting is silently ignored on restart (the old engine is
/// reused and the new setting never takes effect).
///
/// This happened with MTP: `useMtp` was left out, so flipping the MTP toggle
/// and restarting reused the MTP-off engine — an on-device MTP A/B would then
/// measure MTP-off twice and conclude (wrongly) that MTP gives no speedup.
enum EngineConfigSpec {

    /// Cache key identifying a loaded engine. The model path stays FIRST so a
    /// `hasPrefix(path + "|")` check (used to answer "is this file loaded?")
    /// keeps working.
    static func cacheKey(modelPath: String,
                         contextSize: Int,
                         kvCacheType: String,
                         yarnLongContext: Bool,
                         useMtp: Bool,
                         deviceExpertCache: Bool,
                         expertPrefetch: Bool,
                         fullExpertBank: Bool = false,
                         largePrefillBatch: Bool = false,
                         prefetchCap: Int = ExpertStreamSpec.prefetchCap,
                         moeTrace: Bool = false,
                         inMemorySnapshot: Bool = false) -> String {
        // The full-bank flag is appended only when enabled so the default key
        // stays byte-identical to earlier builds and still finds their
        // persisted KV prompt snapshot after an upgrade. The large-prefill-batch
        // flag and a non-default read-ahead cap follow the same rule.
        let key = "\(modelPath)|\(contextSize)|\(kvCacheType)|\(yarnLongContext)|\(useMtp)|\(deviceExpertCache)|\(expertPrefetch)"
        let withBank = fullExpertBank ? key + "|fullExpertBank" : key
        let withLarge = largePrefillBatch ? withBank + "|largePrefillBatch" : withBank
        let withCap = prefetchCap != ExpertStreamSpec.prefetchCap ? withLarge + "|prefetchCap\(prefetchCap)" : withLarge
        let withTrace = moeTrace ? withCap + "|moeTrace" : withCap
        return inMemorySnapshot ? withTrace + "|inMemorySnapshot" : withTrace
    }

    /// Cache key for a manually saved prompt snapshot. Manual saves always
    /// live on disk and are only loaded by the explicit UI action; automatic
    /// saves use a different key/directory and never overwrite this one.
    static func manualSnapshotKey(_ promptSnapshotKey: String) -> String {
        "\(promptSnapshotKey)|manual"
    }

    /// Cache key for the persisted KV prompt snapshot.
    ///
    /// Uses the model's file name, not its absolute path. iOS can move the
    /// app's data container to a new UUID on an update/reinstall while
    /// `Documents/models` and Application Support files survive; hashing the
    /// old absolute path would then look for a different snapshot file and
    /// silently report `0 reused` after a deploy. Model file names are unique
    /// inside `Documents/models`, so the name alone identifies the model.
    static func promptSnapshotKey(modelName: String,
                                  contextSize: Int,
                                  kvCacheType: String,
                                  yarnLongContext: Bool,
                                  useMtp: Bool,
                                  deviceExpertCache: Bool,
                                  expertPrefetch: Bool,
                                  fullExpertBank: Bool = false,
                                  largePrefillBatch: Bool = false) -> String {
        // Same format as `cacheKey`; only the first component changes from the
        // sandbox-absolute model path to the stable model file name. The
        // read-ahead cap is left out: it does not change the KV contents, so a
        // snapshot stays reusable across caps.
        Self.cacheKey(modelPath: modelName, contextSize: contextSize,
                      kvCacheType: kvCacheType, yarnLongContext: yarnLongContext,
                      useMtp: useMtp, deviceExpertCache: deviceExpertCache,
                      expertPrefetch: expertPrefetch, fullExpertBank: fullExpertBank,
                      largePrefillBatch: largePrefillBatch,
                      inMemorySnapshot: false)
    }
}
