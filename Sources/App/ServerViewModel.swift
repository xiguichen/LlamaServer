import Foundation
import Combine
import UIKit

/// The in-app log panel's buffer.
///
/// A standalone `ObservableObject` so log traffic only invalidates the panel's
/// row view, never the enclosing `Form`. The sequence ids are what let SwiftUI
/// apply a batch as a tail insertion plus a front removal instead of rewriting
/// every visible row (`LogPanelSpec.maxLines` caps the buffer).
@MainActor
final class LogPanelModel: ObservableObject {

    @Published private(set) var lines: [LogPanelLine] = []
    private var nextID = 0

    /// Append a flushed batch, honouring the panel budget.
    func append(_ newLines: [String]) {
        LogPanelSpec.append(contentsOf: newLines, to: &lines, nextID: &nextID)
    }

    /// Replace the whole buffer (initial load, Reload, Clear).
    ///
    /// Builds the replacement off to the side so a reload publishes once rather
    /// than once for the reset and once for the contents. Ids restart at 0: the
    /// panel is rebuilt wholesale, so SwiftUI has no old rows to reconcile.
    func replace(with texts: [String]) {
        nextID = 0
        var fresh: [LogPanelLine] = []
        fresh.reserveCapacity(min(texts.count, LogPanelSpec.maxLines))
        LogPanelSpec.append(contentsOf: texts, to: &fresh, nextID: &nextID)
        lines = fresh
    }
}

/// Drives the UI: model library (list / import / download), selecting a model,
/// and starting/stopping the inference engine + HTTPS server.
@MainActor
final class ServerViewModel: ObservableObject {

    enum Status: Equatable {
        case stopped
        case loadingModel
        case running
        case error(String)

        var label: String {
            switch self {
            case .stopped:      return "Stopped"
            case .loadingModel: return "Loading model…"
            case .running:      return "Running"
            case .error(let m): return "Error: \(m)"
            }
        }
    }

    // Server state
    @Published private(set) var status: Status = .stopped
    /// True while a non-blocking `stop()` drain is still in flight. Blocks
    /// Start/model-switch until the old listener is closed, so a new server
    /// cannot race it for the port or free the engine under a live request.
    @Published private var stopping = false
    /// Invalidates a late stop completion after `unloadEngine()` takes over.
    private var stopGeneration = 0
    @Published var port: String = "8443"
    @Published var contextSize: String = "204800"
    /// The in-app log panel's buffer.
    ///
    /// Deliberately a separate observable, not `@Published` on this object:
    /// requests emit basic log lines continuously, and publishing them from here
    /// invalidated the whole `Form` (model list, settings, status) on every
    /// batch. Only the panel's row view observes this.
    let logPanel = LogPanelModel()
    @Published private(set) var ipAddress: String? = NetworkInfo.wifiIPv4Address()

    /// Controls how much the server records. `.verbose` captures full request and
    /// response payloads so issues can be diagnosed from the server log alone.
    /// Persisted by `FileLogger` across launches.
    @Published var logLevel: LogLevel = FileLogger.shared.minimumLevel {
        didSet { FileLogger.shared.minimumLevel = logLevel }
    }

    /// Whether to log full prompt/response payloads. Separate from `logLevel` so
    /// `.verbose` level can be used for other diagnostics without leaking sensitive
    /// or bulky prompt content.
    @Published var logPromptContent: Bool = FileLogger.shared.logPromptContent {
        didSet { FileLogger.shared.logPromptContent = logPromptContent }
    }

    // Model library
    @Published private(set) var models: [ModelFile] = []
    @Published var selectedModel: ModelFile?
    @Published var downloadURLString: String = ""

    /// Whether to enable Multi-Token Prediction (MTP) on supported models.
    @Published var useMtp: Bool = false

    /// Keep a streamed MoE's selected experts in a Metal bank (the fork's
    /// `moe_cache_size`) instead of CPU slots. Opt-in: the iOS device path has
    /// not been measured yet, and the CPU slot path is the known-good one.
    @Published var useDeviceExpertCache: Bool = false
    /// Read the next layer's predicted experts while this layer computes.
    @Published var useExpertPrefetch: Bool = true
    /// Per-layer read-ahead cap (`ExpertStreamSpec.prefetchCapChoices`).
    @Published var expertPrefetchCap: Int = ExpertStreamSpec.prefetchCap
    /// Write the device expert cache's routing trace to Documents/moe-traces
    /// (`MoeTraceSpec`). Diagnostics only, so not persisted across launches.
    @Published var recordMoeTrace: Bool = false

    /// Documents/moe-traces, created on demand; nil if it cannot be created.
    nonisolated static func moeTraceDirectory() -> URL? {
        guard let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first else { return nil }
        let dir = docs.appendingPathComponent("moe-traces", isDirectory: true)
        do {
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            return dir
        } catch {
            FileLogger.shared.warn("MoE routing trace: cannot create \(dir.path): \(error)")
            return nil
        }
    }
    /// Spend all leftover KV budget on the device expert bank instead of
    /// capping it at the measured 32 slots/layer. Opt-in, default off; only
    /// affects the device cache path (`useDeviceExpertCache`).
    @Published var useFullExpertBank: Bool = false
    /// Opt-in 2,048-token prefill micro-batch tier. Larger ubatches amortize
    /// each layer's expert reads over twice as many prompt tokens; the larger
    /// compute reserve is taken from the bank budget (a static elastic split).
    /// Off keeps the measured 1,024/512 tiers.
    @Published var useLargePrefillBatch: Bool = false
    /// Keep automatic (per-turn / checkpoint) prompt snapshots in RAM instead
    /// of writing them to disk. Explicit Save State snapshots always go to disk;
    /// this only removes the high-frequency automatic writes.
    @Published var useInMemorySnapshot: Bool = false

    /// KV-cache element type (raw `KVCacheType` value for picker bindings):
    /// `f16` = full precision; `q8_0`/`q4_0` quantize the cache for far less
    /// memory per token (q4_0 ≈ 3.6x smaller, tiny accuracy cost). Models
    /// whose head_dim isn't divisible by 32 fall back to f16 (logged at start).
    @Published var kvCacheType: String = KVCacheType.q8_0.rawValue

    /// Lifts the model's trained-window clamp (n_ctx_train) via YaRN rope
    /// scaling. The factor is derived from the target context — the recipe's
    /// factor IS the extension ratio over a 32K original window (×4 at
    /// 131,072, ×8 at 262,144), which is exactly the model card's documented
    /// 128K/256K recipe. Leave off for models already trained at large windows.
    @Published var longContextYarn: Bool = false

    /// Re-published so the UI updates on download progress.
    let downloader = ModelDownloader()

    private var inference: LlamaInference?
    private var httpServer: LlamaHTTPServer?
    /// Identifies the model+context currently loaded into `inference` so a
    /// stop→start of the *same* model can reuse the loaded engine instead of
    /// freeing and reloading it. Reloading the model in the same process is what
    /// intermittently fails with "model load returned NULL" (a llama.cpp/Metal
    /// reload race), so we avoid it entirely for the common restart case.
    private var loadedModelKey: String?
    private var cancellables = Set<AnyCancellable>()
    /// App-lifecycle state for pausing inference while not active. MainActor
    /// owned; also passed into freshly loaded engines on a detached task.
    private var appIsActive = true
    private var lifecycleObservers: [NSObjectProtocol] = []
    /// Feedback line shown under the Save State / Load Saved Snapshot buttons
    /// after an explicit action.
    @Published private(set) var savedStateMessage: String?
    private var resumeServerOnAppear = false
    /// Set when Load Saved Snapshot is tapped before a model is loaded; the
    /// explicit start path runs the disk restore once the context exists.
    private var pendingManualSnapshotLoad = false

    init() {
        // Restore the state the user explicitly saved before, including the
        // model name, so the first engine gets the same config cache key as
        // the persisted KV prompt snapshot.
        let launch = ServerLaunchStateStore.load()
        port = launch.port
        contextSize = ServerLaunchState.snappedContextSize(launch.contextSize)
        useMtp = launch.useMtp
        useDeviceExpertCache = launch.useDeviceExpertCache
        useExpertPrefetch = launch.useExpertPrefetch
        expertPrefetchCap = launch.expertPrefetchCap
        useFullExpertBank = launch.useFullExpertBank
        useLargePrefillBatch = launch.useLargePrefillBatch
        useInMemorySnapshot = launch.useInMemorySnapshot
        kvCacheType = launch.kvCacheType
        longContextYarn = launch.longContextYarn
        // Forward the downloader's changes so views observing this VM refresh.
        downloader.objectWillChange
            .sink { [weak self] in self?.objectWillChange.send() }
            .store(in: &cancellables)
        // Show persisted history (incl. breadcrumbs from before any prior crash).
        logPanel.replace(with: FileLogger.shared.tailBasic(maxLines: LogPanelSpec.maxLines))
        // Mirror every BASIC line (error/warn/info) the server writes into the
        // panel, so the in-app log is a readable console. Debug/verbose payload
        // lines stay on disk only — rendering them was what made the panel the
        // app's heaviest CPU consumer (see `LogPanelSpec`).
        FileLogger.shared.onLine = { [weak self] lines in
            // One Task per flushed batch (see FileLogger.scheduleMirrorFlush).
            Task { @MainActor in self?.logPanel.append(lines) }
        }
        appIsActive = UIApplication.shared.applicationState == .active
        let center = NotificationCenter.default
        for (name, active) in [
            (UIApplication.willResignActiveNotification, false),
            (UIApplication.didEnterBackgroundNotification, false),
            (UIApplication.didBecomeActiveNotification, true)
        ] {
            lifecycleObservers.append(center.addObserver(forName: name, object: nil, queue: .main) { [weak self] _ in
                Task { @MainActor in self?.setAppActive(active) }
            })
        }
        refreshModels()
        if let name = launch.selectedModelName {
            if let model = models.first(where: { $0.name == name }) {
                selectedModel = model
                if launch.wasRunning {
                    resumeServerOnAppear = true
                    FileLogger.shared.info("Saved server state restored (model \(model.name)); waiting to resume server")
                } else {
                    FileLogger.shared.info("Saved server settings restored (model \(model.name))")
                }
            } else {
                FileLogger.shared.warn("Saved model '\(name)' is no longer in the library; saved state not restored")
            }
        }
    }

    /// Called once when the main view appears. Starts the server from a saved
    /// state that recorded it as running when the user tapped Save State.
    func resumeSavedServerIfNeeded() {
        guard resumeServerOnAppear else { return }
        resumeServerOnAppear = false
        guard let model = selectedModel, !isRunning, !isBusy else { return }
        log("Resuming saved server session with \(model.name)…")
        start()
    }

    /// Explicit Save State button: persist the selected model, server settings,
    /// whether the server is currently running, and a manual KV snapshot of the
    /// live prompt state. Manual snapshots are ALWAYS written to disk (even when
    /// automatic snapshots use RAM) and are only restored by the explicit Load
    /// Saved Snapshot button after a relaunch.
    func saveState() {
        let wasRunning = isRunning
        let state = ServerLaunchState(
            port: port,
            contextSize: contextSize,
            useMtp: useMtp,
            useDeviceExpertCache: useDeviceExpertCache,
            useExpertPrefetch: useExpertPrefetch,
            useFullExpertBank: useFullExpertBank,
            useLargePrefillBatch: useLargePrefillBatch,
            useInMemorySnapshot: useInMemorySnapshot,
            expertPrefetchCap: expertPrefetchCap,
            kvCacheType: kvCacheType,
            longContextYarn: longContextYarn,
            selectedModelName: selectedModel?.name,
            wasRunning: wasRunning)
        ServerLaunchStateStore.save(state)
        let modelName = selectedModel?.name ?? "none"
        let stateOnlyMessage = wasRunning
            ? "State saved — server will resume on next launch."
            : "State saved — model and settings will restore on next launch."
        guard let engine = inference else {
            savedStateMessage = stateOnlyMessage
            log("Saved server state (model \(modelName), server \(wasRunning ? "running" : "stopped")); no engine loaded for a manual snapshot")
            return
        }
        savedStateMessage = "Saving state and manual snapshot…"
        LlamaHTTPServer.sharedInferenceQueue.async { [weak self] in
            let saved = engine.saveManualSnapshot()
            guard let self else { return }
            Task { @MainActor in
                if saved {
                    self.savedStateMessage = "State and snapshot saved to disk. After relaunch, tap Load Saved Snapshot to restore the snapshot."
                    self.log("Saved server state and manual snapshot to disk (model \(modelName), server \(wasRunning ? "running" : "stopped"))")
                } else {
                    self.savedStateMessage = stateOnlyMessage + " No live prompt snapshot was available to save."
                    self.log("Saved server state (model \(modelName), server \(wasRunning ? "running" : "stopped")); manual snapshot skipped — no live prompt state")
                }
            }
        }
    }

    /// Explicit Load Saved Snapshot button: restore the disk-backed manual
    /// snapshot into the active context. Never runs automatically at launch.
    func loadSavedSnapshot() {
        guard let engine = inference else {
            guard let model = selectedModel else {
                savedStateMessage = "Select the saved model before loading its snapshot."
                log("Load saved snapshot skipped — no model selected")
                return
            }
            guard !isBusy else { return }
            pendingManualSnapshotLoad = true
            savedStateMessage = "Starting \(model.name) to load the saved snapshot…"
            log("Starting server to load the saved snapshot for \(model.name)")
            start()
            return
        }
        let modelName = selectedModel?.name ?? engine.modelName
        savedStateMessage = "Loading saved snapshot…"
        LlamaHTTPServer.sharedInferenceQueue.async { [weak self] in
            let loaded = engine.loadManualSnapshot()
            guard let self else { return }
            Task { @MainActor in
                if loaded {
                    self.savedStateMessage = "Saved snapshot loaded into the active context."
                    self.log("Loaded manual snapshot from disk (\(modelName))")
                } else {
                    self.savedStateMessage = "No saved snapshot found for this model/settings."
                    self.log("Load saved snapshot failed or absent (\(modelName))")
                }
            }
        }
    }

    private func runPendingManualSnapshotLoadIfNeeded() {
        guard pendingManualSnapshotLoad else { return }
        pendingManualSnapshotLoad = false
        loadSavedSnapshot()
    }

    private func setAppActive(_ active: Bool) {
        guard appIsActive != active else { return }
        appIsActive = active
        inference?.setPaused(!active)
        if !active {
            // Background termination can kill the process before any Stop tap:
            // give dense models a chance to persist their live prefix for the
            // next launch. Queued on the inference queue, so it runs only when
            // no generation is mutating the cache.
            httpServer?.persistPromptSnapshot()
        }
    }

    /// URLs of the on-disk logs, for ShareLink / the Files app. One file per
    /// subsystem: server, inference, payloads.
    var logFileURLs: [URL] { FileLogger.shared.allFileURLs }

    /// Reload the persisted log into the panel (e.g. after a crash + relaunch).
    func reloadLogs() {
        logPanel.replace(with: FileLogger.shared.tailBasic(maxLines: LogPanelSpec.maxLines))
    }

    func clearLogs() {
        FileLogger.shared.clear()
        logPanel.replace(with: [])
    }

    var isRunning: Bool {
        if case .running = status { return true }
        return false
    }

    var isBusy: Bool {
        if case .loadingModel = status { return true }
        return stopping
    }

    var serverURL: String? {
        guard let ip = ipAddress else { return nil }
        return "http://\(ip):\(port)"
    }

    // MARK: - Model library

    func refreshModels() {
        models = ModelStore.shared.list()
        // Drop selection if the file is gone.
        if let selected = selectedModel, !models.contains(selected) {
            selectedModel = models.first(where: { $0.url == selected.url })
        }
    }

    func selectModel(_ model: ModelFile) {
        guard !isRunning, !isBusy else { return }
        // If a different model is still resident from a previous run, free it so
        // it doesn't keep occupying memory once the user has moved on.
        if let key = loadedModelKey, !key.hasPrefix("\(model.url.path)|") {
            unloadEngine()
            log("Unloaded previous model from memory.")
        }
        selectedModel = model
        log("Selected model: \(model.name)")
    }

    func importModel(from url: URL) {
        log("Importing \(url.lastPathComponent)…")
        Task.detached(priority: .userInitiated) {
            do {
                let dest = try ModelStore.shared.importModel(from: url)
                await MainActor.run {
                    self.refreshModels()
                    self.selectedModel = self.models.first { $0.url == dest }
                    self.log("Imported \(dest.lastPathComponent)")
                }
            } catch {
                await MainActor.run {
                    self.log("Import failed: \(error.localizedDescription)")
                }
            }
        }
    }

    func deleteModels(at offsets: IndexSet) {
        guard !isRunning, !isBusy else { return }
        let targets = offsets.map { models[$0] }
        for model in targets {
            do {
                try ModelStore.shared.delete(model.url)
                log("Deleted \(model.name)")
                // Free the resident engine if we just deleted the loaded model.
                if let key = loadedModelKey, key.hasPrefix("\(model.url.path)|") {
                    unloadEngine()
                }
                if selectedModel == model { selectedModel = nil }
            } catch {
                log("Delete failed: \(error.localizedDescription)")
            }
        }
        refreshModels()
    }

    // MARK: - Download

    func startDownload() {
        let urlString = downloadURLString
        guard !urlString.isEmpty else { return }
        // Keep the screen awake so auto-lock doesn't suspend us mid-download.
        UIApplication.shared.isIdleTimerDisabled = true
        log("Downloading from \(urlString)")
        downloader.start(urlString: urlString) { [weak self] dest in
            Task { @MainActor in
                guard let self else { return }
                UIApplication.shared.isIdleTimerDisabled = false
                if let dest = dest {
                    self.refreshModels()
                    self.selectedModel = self.models.first { $0.url == dest }
                    self.downloadURLString = ""
                    self.log("Downloaded \(dest.lastPathComponent)")
                } else {
                    self.log("Download failed: \(self.downloader.error ?? "cancelled")")
                }
            }
        }
    }

    func cancelDownload() {
        downloader.cancel()
        UIApplication.shared.isIdleTimerDisabled = false
        log("Download cancelled")
    }

    // MARK: - Start / Stop

    func start() {
        guard !isRunning, !isBusy else { return }
        guard let model = selectedModel else {
            status = .error("No model selected")
            return
        }
        guard let portValue = UInt16(port) else {
            status = .error("Invalid port")
            return
        }
        let ctxSize = Int(contextSize) ?? 4096
        let kvCache = KVCacheType(rawValue: self.kvCacheType) ?? .f16
        let yarnLongContext = self.longContextYarn
        let modelPath = model.url.path
        let useMtp = self.useMtp
        let deviceExpertCache = self.useDeviceExpertCache
        let expertPrefetch = self.useExpertPrefetch
        let prefetchCap = self.expertPrefetchCap
        let fullExpertBank = self.useFullExpertBank
        let largePrefillBatch = self.useLargePrefillBatch
        let inMemorySnapshot = self.useInMemorySnapshot
        let moeTraceDirectory = self.recordMoeTrace ? Self.moeTraceDirectory() : nil
        let moeTrace = moeTraceDirectory != nil
        let initiallyPaused = !appIsActive
        // Cache identity must include EVERY setting baked into the engine at
        // construction — omitting one (as `useMtp` was) makes that toggle
        // silently ignored on restart. See EngineConfigSpec.
        let modelKey = EngineConfigSpec.cacheKey(modelPath: modelPath, contextSize: ctxSize,
                                                 kvCacheType: kvCache.rawValue,
                                                 yarnLongContext: yarnLongContext, useMtp: useMtp,
                                                 deviceExpertCache: deviceExpertCache,
                                                 expertPrefetch: expertPrefetch,
                                                 fullExpertBank: fullExpertBank,
                                                 largePrefillBatch: largePrefillBatch,
                                                 prefetchCap: prefetchCap,
                                                 moeTrace: moeTrace,
                                                 inMemorySnapshot: inMemorySnapshot)
        // Toggling only the automatic snapshot storage (memory vs disk) changes
        // the engine cache key (so the engine reloads) but NOT the persisted
        // snapshot key: keep the existing disk snapshot/anchors intact so
        // toggling back to disk can still restore them.
        let diskSnapshotConfigKey = EngineConfigSpec.cacheKey(
            modelPath: modelPath, contextSize: ctxSize, kvCacheType: kvCache.rawValue,
            yarnLongContext: yarnLongContext, useMtp: useMtp,
            deviceExpertCache: deviceExpertCache, expertPrefetch: expertPrefetch,
            fullExpertBank: fullExpertBank, largePrefillBatch: largePrefillBatch,
            prefetchCap: prefetchCap,
            moeTrace: moeTrace,
            inMemorySnapshot: false)
        let reloadPreservesSnapshot = loadedModelKey == modelKey ||
            loadedModelKey == diskSnapshotConfigKey ||
            loadedModelKey == diskSnapshotConfigKey + "|inMemorySnapshot"

        status = .loadingModel
        ipAddress = NetworkInfo.wifiIPv4Address()

        // Engine that must be freed before the new model is constructed. It is
        // unloaded inside the detached load task, never inline: `unload()` frees
        // the multi-GB model + Metal/KV allocations, and doing that on the main
        // thread froze the UI on a model switch. Ordering is unchanged — the
        // task still frees it BEFORE building the new engine, or both models
        // would be resident at once and the load can return NULL.
        var previousEngine: LlamaInference?

        // Fast path: the same model+context is already loaded and healthy
        // (e.g. the user stopped and is starting again). Reuse the live engine
        // and just bring a fresh HTTP server up — no model reload, so the
        // "model load returned NULL" reload race cannot happen.
        if let engine = inference, loadedModelKey == modelKey {
            if !engine.contextValid {
                log("Cached engine has no valid context — reloading model")
                // Unload the dead engine and fall through to the slow path below
                // instead of reusing it (which would serve 500s for every request).
                httpServer?.stop()
                httpServer = nil
                previousEngine = engine
                inference = nil
                loadedModelKey = nil
                // Do NOT return — fall through to the slow path.
            } else {
                log("Restarting server (model already loaded)…")
                engine.setPaused(!appIsActive)
                let portValue2 = portValue
                Task.detached(priority: .userInitiated) { [weak self] in
                    guard let self else { return }
                    do {
                        let server = LlamaHTTPServer(inference: engine)
                        try server.start(port: portValue2)
                        await MainActor.run {
                            self.httpServer = server
                            self.status = .running
                            UIApplication.shared.isIdleTimerDisabled = true
                            self.log("HTTP server listening on port \(portValue2).")
                            if let url = self.serverURL { self.log("Reachable at \(url)") }
                            self.runPendingManualSnapshotLoadIfNeeded()
                        }
                    } catch {
                        await MainActor.run {
                            self.status = .error(error.localizedDescription)
                            self.log("Failed to start server: \(error.localizedDescription)")
                            self.httpServer = nil
                        }
                    }
                }
                return
            }
        }

        // A different model (or none) is loaded: free the old engine first so the
        // new one loads into a clean memory budget, then load.
        if let old = inference {
            httpServer?.stop()
            httpServer = nil
            previousEngine = old
            inference = nil
            loadedModelKey = nil
        }
        // Immutable capture: the detached task must not share a mutable local.
        let engineToUnload = previousEngine
        let preserveOldSnapshot = reloadPreservesSnapshot

        log("Starting… loading \(model.name) into memory")

        Task.detached(priority: .userInitiated) { [weak self] in
            guard let self else { return }
            // Teardown stays here, off the main thread (see `previousEngine`).
            if let stale = engineToUnload {
                let unloadStart = Date()
                stale.unload(preservePromptSnapshot: preserveOldSnapshot)
                let unloadMs = Int(Date().timeIntervalSince(unloadStart) * 1000)
                FileLogger.shared.info("previous engine unloaded off the main thread in \(unloadMs) ms")
            }
            do {
                let engineStart = Date()
                let engine = try LlamaInference(modelPath: modelPath, contextSize: ctxSize, useMtp: useMtp, kvCacheType: kvCache, yarnLongContext: yarnLongContext, deviceExpertCache: deviceExpertCache, useExpertPrefetch: expertPrefetch, expertPrefetchCap: prefetchCap, fullExpertBank: fullExpertBank, largePrefillBatch: largePrefillBatch, inMemorySnapshot: inMemorySnapshot, moeTraceDirectory: moeTraceDirectory)
                engine.setPaused(initiallyPaused)
                let engineSeconds = Date().timeIntervalSince(engineStart)
                let server = LlamaHTTPServer(inference: engine)
                let serverStart = Date()
                try server.start(port: portValue)
                let serverSeconds = Date().timeIntervalSince(serverStart)

                // Load-gap instrumentation (#6): the tap-to-listening window a
                // client actually experiences, split into engine init (model
                // load + context, broken down further by LlamaInference's
                // "load phases" line) and HTTP server start. Durable record via
                // FileLogger; its onLine mirror also surfaces it in the in-app
                // panel, so this must NOT call self.log() again — that emitted
                // the same line twice.
                var gap = StartupTimer()
                gap.record("engine init", seconds: engineSeconds)
                gap.record("server start", seconds: serverSeconds)
                let gapLine = "Startup gap: \(gap.summary())"
                FileLogger.shared.info(gapLine)

                let effectiveCtx = engine.contextSize
                await MainActor.run {
                    self.inference = engine
                    engine.setPaused(!self.appIsActive)
                    self.httpServer = server
                    self.loadedModelKey = modelKey
                    self.status = .running
                    UIApplication.shared.isIdleTimerDisabled = true
                    // Say which cap decided the context. The old message blamed
                    // device memory for *any* reduction — including a hard
                    // ceiling, which a larger request tripped on every start
                    // while the KV cache was far from its limit.
                    switch engine.contextClamp {
                    case .notReduced:
                        break
                    case .memoryBudget(let cap):
                        self.log("Context reduced to \(cap) tokens by the device memory budget (requested \(ctxSize)).")
                    case .modelWindow(let cap):
                        self.log("Context capped to \(cap) tokens by the model's window (requested \(ctxSize); enable long context or choose a bigger-window model for more).")
                    }
                    if kvCache != .f16 || yarnLongContext {
                        self.log("KV cache \(kvCache.rawValue)\(yarnLongContext ? ", YaRN long-context on" : "").")
                    }
                    self.log("Model loaded (context \(effectiveCtx), build \(openAISystemFingerprint)). HTTP server listening on port \(portValue).")
                    if let url = self.serverURL { self.log("Reachable at \(url)") }
                    self.runPendingManualSnapshotLoadIfNeeded()
                }
            } catch {
                await MainActor.run {
                    self.status = .error(error.localizedDescription)
                    self.log("Failed to start: \(error.localizedDescription)")
                    self.inference?.unload()
                    self.inference = nil
                    self.httpServer = nil
                    self.loadedModelKey = nil
                    self.pendingManualSnapshotLoad = false
                }
            }
        }
    }

    func stop() {
        status = .stopped
        UIApplication.shared.isIdleTimerDisabled = false
        // Keep the model resident so a restart is instant and reliable (reloading
        // in-process can fail with "model load returned NULL"). The engine is
        // freed when a different model is selected/deleted via `unloadEngine()`.
        guard let server = httpServer else {
            log("Server stopped (model kept in memory for fast restart).")
            return
        }
        guard !stopping else { return }
        stopping = true
        stopGeneration += 1
        let generation = stopGeneration
        log("Stopping server…")
        // The drain runs off the main thread (LlamaHTTPServer.stop(completion:)),
        // so a Stop during a cold prefill no longer freezes the UI.
        server.stop { [weak self] in
            guard let self, self.stopGeneration == generation else { return }
            self.httpServer = nil
            self.stopping = false
            self.log("Server stopped (model kept in memory for fast restart).")
        }
    }

    /// Frees the resident engine and its model memory. Call when switching away
    /// from the loaded model so it doesn't keep occupying the memory budget.
    private func unloadEngine() {
        // This call owns the teardown now; a late async-stop completion must not
        // touch the state it replaces.
        stopGeneration += 1
        stopping = false
        // Blocking drain: the engine must be idle before its multi-GB Metal
        // allocations are freed (and before the next model load).
        httpServer?.stop()
        httpServer = nil
        inference?.unload(preservePromptSnapshot: false)
        inference = nil
        loadedModelKey = nil
    }

    func toggle() {
        isRunning ? stop() : start()
    }

    // MARK: - Logging

    /// UI-originated events log at `.info`. The `onLine` mirror appends the
    /// formatted line to the panel, so this does NOT append directly (avoids
    /// duplicates and keeps the panel identical to the on-disk log).
    func log(_ message: String) {
        FileLogger.shared.info(message)
    }
}
