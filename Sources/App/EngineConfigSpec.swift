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
                         largePrefillBatch: Bool = false) -> String {
        // The full-bank flag is appended only when enabled so the default key
        // stays byte-identical to earlier builds and still finds their
        // persisted KV prompt snapshot after an upgrade. The large-prefill-batch
        // flag follows the same rule.
        let key = "\(modelPath)|\(contextSize)|\(kvCacheType)|\(yarnLongContext)|\(useMtp)|\(deviceExpertCache)|\(expertPrefetch)"
        let withBank = fullExpertBank ? key + "|fullExpertBank" : key
        return largePrefillBatch ? withBank + "|largePrefillBatch" : withBank
    }
}
