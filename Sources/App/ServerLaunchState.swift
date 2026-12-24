import Foundation

/// Server settings + selected model captured by the explicit Save State button
/// and restored across app launches.
///
/// The KV prompt snapshot on disk is keyed by `EngineConfigSpec.promptSnapshotKey`
/// (model file name + settings, independent of the iOS data-container path).
/// Restoring the saved model and settings keeps that cache key stable after a
/// restart so a snapshot saved before the restart still matches the next
/// request. Nothing is written automatically; only tapping Save State updates
/// the stored state.
struct ServerLaunchState: Codable, Equatable {
    var port: String
    var contextSize: String
    var useMtp: Bool
    var useDeviceExpertCache: Bool
    var useExpertPrefetch: Bool
    var useFullExpertBank: Bool
    var useLargePrefillBatch: Bool
    var useInMemorySnapshot: Bool
    /// Per-layer expert read-ahead cap (`ExpertStreamSpec.prefetchCapChoices`).
    var expertPrefetchCap: Int
    var kvCacheType: String
    var longContextYarn: Bool
    var selectedModelName: String?
    var wasRunning: Bool

    enum CodingKeys: String, CodingKey {
        case port, contextSize, useMtp, useDeviceExpertCache, useExpertPrefetch
        case useFullExpertBank
        case useLargePrefillBatch
        case useInMemorySnapshot
        case expertPrefetchCap
        case kvCacheType, longContextYarn, selectedModelName, wasRunning
    }

    init(port: String,
         contextSize: String,
         useMtp: Bool,
         useDeviceExpertCache: Bool,
         useExpertPrefetch: Bool,
         useFullExpertBank: Bool = false,
         useLargePrefillBatch: Bool = false,
         useInMemorySnapshot: Bool = false,
         expertPrefetchCap: Int = ExpertStreamSpec.prefetchCap,
         kvCacheType: String,
         longContextYarn: Bool,
         selectedModelName: String?,
         wasRunning: Bool) {
        self.port = port
        self.contextSize = contextSize
        self.useMtp = useMtp
        self.useDeviceExpertCache = useDeviceExpertCache
        self.useExpertPrefetch = useExpertPrefetch
        self.useFullExpertBank = useFullExpertBank
        self.useLargePrefillBatch = useLargePrefillBatch
        self.useInMemorySnapshot = useInMemorySnapshot
        self.expertPrefetchCap = expertPrefetchCap
        self.kvCacheType = kvCacheType
        self.longContextYarn = longContextYarn
        self.selectedModelName = selectedModelName
        self.wasRunning = wasRunning
    }

    /// Older saved states predate `useFullExpertBank` and
    /// `useLargePrefillBatch`: decode each as off so an existing Save State
    /// payload still restores instead of being discarded.
    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        port = try c.decode(String.self, forKey: .port)
        contextSize = try c.decode(String.self, forKey: .contextSize)
        useMtp = try c.decode(Bool.self, forKey: .useMtp)
        useDeviceExpertCache = try c.decode(Bool.self, forKey: .useDeviceExpertCache)
        useExpertPrefetch = try c.decode(Bool.self, forKey: .useExpertPrefetch)
        useFullExpertBank = try c.decodeIfPresent(Bool.self, forKey: .useFullExpertBank) ?? false
        useLargePrefillBatch = try c.decodeIfPresent(Bool.self, forKey: .useLargePrefillBatch) ?? false
        useInMemorySnapshot = try c.decodeIfPresent(Bool.self, forKey: .useInMemorySnapshot) ?? false
        expertPrefetchCap = try c.decodeIfPresent(Int.self, forKey: .expertPrefetchCap) ?? ExpertStreamSpec.prefetchCap
        kvCacheType = try c.decode(String.self, forKey: .kvCacheType)
        longContextYarn = try c.decode(Bool.self, forKey: .longContextYarn)
        selectedModelName = try c.decodeIfPresent(String.self, forKey: .selectedModelName)
        wasRunning = try c.decode(Bool.self, forKey: .wasRunning)
    }

    /// The context sizes the UI offers: 128K and 200K. 200K stays under the
    /// 32-slot expert-bank limit (232,704 tokens at batch 2048 + MTP); see
    /// docs/MEMORY.md.
    static let contextSizeChoices = [131_072, 204_800]

    /// Snap a saved or typed context size to the nearest offered choice, so a
    /// state saved before the picker existed (e.g. "262144", "132214") still
    /// restores to a value the picker can show. Unparseable input → 128K.
    static func snappedContextSize(_ raw: String) -> String {
        guard let value = Int(raw.trimmingCharacters(in: .whitespaces)) else {
            return String(contextSizeChoices[0])
        }
        let nearest = contextSizeChoices.min { abs($0 - value) < abs($1 - value) }!
        return String(nearest)
    }

    static let defaults = ServerLaunchState(
        port: "8443",
        contextSize: "204800",
        useMtp: false,
        useDeviceExpertCache: false,
        useExpertPrefetch: true,
        useFullExpertBank: false,
        useLargePrefillBatch: false,
        useInMemorySnapshot: false,
        expertPrefetchCap: ExpertStreamSpec.prefetchCap,
        kvCacheType: "q8_0",
        longContextYarn: false,
        selectedModelName: nil,
        wasRunning: false)
}

enum ServerLaunchStateStore {
    static let defaultsKey = "llamaserver.launchState.v1"

    static func load(from defaults: UserDefaults = .standard) -> ServerLaunchState {
        guard let data = defaults.data(forKey: defaultsKey),
              let state = try? JSONDecoder().decode(ServerLaunchState.self, from: data),
              !state.port.isEmpty,
              !state.contextSize.isEmpty,
              !state.kvCacheType.isEmpty else {
            return .defaults
        }
        return state
    }

    static func save(_ state: ServerLaunchState, to defaults: UserDefaults = .standard) {
        guard let data = try? JSONEncoder().encode(state) else { return }
        defaults.set(data, forKey: defaultsKey)
    }
}
