import Foundation

/// Server settings + selected model captured by the explicit Save State button
/// and restored across app launches.
///
/// The KV prompt snapshot on disk is keyed by `EngineConfigSpec.cacheKey`.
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
    var kvCacheType: String
    var longContextYarn: Bool
    var selectedModelName: String?
    var wasRunning: Bool

    static let defaults = ServerLaunchState(
        port: "8443",
        contextSize: "262144",
        useMtp: false,
        useDeviceExpertCache: false,
        useExpertPrefetch: true,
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
