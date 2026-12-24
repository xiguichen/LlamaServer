import SwiftUI
import UniformTypeIdentifiers

struct ContentView: View {
    @EnvironmentObject private var viewModel: ServerViewModel
    @State private var showingImporter = false

    /// .gguf has no registered UTType; accept any file and let the user pick.
    private var allowedTypes: [UTType] { [.data, .item] }

    var body: some View {
        NavigationView {
            Form {
                modelsSection
                downloadSection
                serverSection
                statusSection
                logSection
            }
            .navigationTitle("LlamaServer")
            .onAppear {
                viewModel.refreshModels()
                viewModel.reloadLogs()
                viewModel.resumeSavedServerIfNeeded()
            }
            .fileImporter(isPresented: $showingImporter,
                          allowedContentTypes: allowedTypes,
                          allowsMultipleSelection: false) { result in
                switch result {
                case .success(let urls):
                    if let url = urls.first { viewModel.importModel(from: url) }
                case .failure(let error):
                    viewModel.log("File pick failed: \(error.localizedDescription)")
                }
            }
        }
        .navigationViewStyle(.stack)
    }

    // MARK: - Models

    private var modelsSection: some View {
        Section {
            if viewModel.models.isEmpty {
                Text("No models yet. Import a .gguf or download one below.")
                    .foregroundColor(.secondary)
            } else {
                ForEach(viewModel.models) { model in
                    Button { viewModel.selectModel(model) } label: {
                        HStack(spacing: 12) {
                            Image(systemName: viewModel.selectedModel == model
                                  ? "checkmark.circle.fill" : "circle")
                                .foregroundColor(viewModel.selectedModel == model
                                                 ? .accentColor : .secondary)
                            VStack(alignment: .leading, spacing: 2) {
                                Text(model.name).lineLimit(1).truncationMode(.middle)
                                Text(model.sizeText).font(.caption).foregroundColor(.secondary)
                            }
                            Spacer()
                        }
                    }
                    .buttonStyle(.plain)
                    .disabled(viewModel.isRunning || viewModel.isBusy)
                }
                .onDelete { viewModel.deleteModels(at: $0) }
            }
        } header: {
            HStack {
                Text("Models")
                Spacer()
                Button { showingImporter = true } label: {
                    Label("Import", systemImage: "square.and.arrow.down")
                }
                .disabled(viewModel.isRunning || viewModel.isBusy)
            }
        }
    }

    // MARK: - Download

    private var downloadSection: some View {
        Section {
            TextField("https://…/model.gguf", text: $viewModel.downloadURLString)
                .textInputAutocapitalization(.never)
                .disableAutocorrection(true)
                .keyboardType(.URL)
                .disabled(viewModel.downloader.isDownloading)

            if viewModel.downloader.isDownloading {
                VStack(alignment: .leading, spacing: 8) {
                    ProgressView(value: viewModel.downloader.progress)
                    HStack {
                        Text(viewModel.downloader.progressText)
                            .font(.caption).foregroundColor(.secondary)
                        Spacer()
                        Button("Cancel", role: .destructive) { viewModel.cancelDownload() }
                    }
                }
            } else {
                Button { viewModel.startDownload() } label: {
                    Label("Download", systemImage: "arrow.down.circle")
                }
                .disabled(viewModel.downloadURLString.isEmpty || viewModel.isRunning)
            }

            if let err = viewModel.downloader.error, !viewModel.downloader.isDownloading {
                Text(err).font(.caption).foregroundColor(.red)
            }
        } header: {
            Text("Download from URL")
        } footer: {
            Text("Downloads continue when the screen locks or the app is backgrounded — you don't need to keep the screen on. One URL of a split model downloads every shard; shards already present are skipped, so entering the URL again resumes an interrupted set.")
        }
    }

    // MARK: - Server config

    private var serverSection: some View {
        Section {
            HStack {
                Text("Port")
                Spacer()
                TextField("8443", text: $viewModel.port)
                    .keyboardType(.numberPad)
                    .multilineTextAlignment(.trailing)
                    .frame(width: 100)
                    .disabled(viewModel.isRunning || viewModel.isBusy)
            }
            Picker("Context size", selection: $viewModel.contextSize) {
                ForEach(ServerLaunchState.contextSizeChoices, id: \.self) { size in
                    Text("\(size / 1024)K").tag(String(size))
                }
            }
            .disabled(viewModel.isRunning || viewModel.isBusy)
            Toggle("Multi-Token Prediction (MTP)", isOn: $viewModel.useMtp)
                .disabled(viewModel.isRunning || viewModel.isBusy)
                .font(.caption)
            Toggle("Device expert cache (MoE)", isOn: $viewModel.useDeviceExpertCache)
                .disabled(viewModel.isRunning || viewModel.isBusy)
                .font(.caption)
            Toggle("Expert read-ahead (MoE)", isOn: $viewModel.useExpertPrefetch)
                .disabled(viewModel.isRunning || viewModel.isBusy)
                .font(.caption)
            Picker("Read-ahead max (experts/layer)", selection: $viewModel.expertPrefetchCap) {
                ForEach(ExpertStreamSpec.prefetchCapChoices, id: \.self) { cap in
                    Text("\(cap)").tag(cap)
                }
            }
            .disabled(viewModel.isRunning || viewModel.isBusy || !viewModel.useExpertPrefetch)
            .font(.caption)
            Toggle("Record MoE routing trace", isOn: $viewModel.recordMoeTrace)
                .disabled(viewModel.isRunning || viewModel.isBusy || !viewModel.useDeviceExpertCache)
                .font(.caption)
            Toggle("Full expert bank (MoE, device cache only)", isOn: $viewModel.useFullExpertBank)
                .disabled(viewModel.isRunning || viewModel.isBusy)
                .font(.caption)
            Toggle("Large prefill batch (MoE, 2048, device cache only)", isOn: $viewModel.useLargePrefillBatch)
                .disabled(viewModel.isRunning || viewModel.isBusy)
                .font(.caption)
            Toggle("Keep automatic snapshots in memory", isOn: $viewModel.useInMemorySnapshot)
                .disabled(viewModel.isRunning || viewModel.isBusy)
                .font(.caption)
            Picker("KV cache", selection: $viewModel.kvCacheType) {
                ForEach(KVCacheType.allCases, id: \.rawValue) { type in
                    Text(type.rawValue).tag(type.rawValue)
                }
            }
            .disabled(viewModel.isRunning || viewModel.isBusy)
            Toggle("Long context (YaRN)", isOn: $viewModel.longContextYarn)
                .disabled(viewModel.isRunning || viewModel.isBusy)
                .font(.caption)
        } header: {
            Text("Server")
        } footer: {
            Text("Context size is 128K or 200K (200K keeps the full 32-slot expert bank for Qwen4-35B-A3B at batch 2048 + MTP); it is still capped to fit this device's memory and the model's trained window. q8_0/q4_0 shrink the KV cache (far more tokens per byte — q4_0 ≈ 3.6x — for a tiny quality cost). \"Long context\" lifts the trained-window cap with YaRN RoPE scaling (factor derived from the context: ×4 at 128K, ×8 at 256K); leave it off for models already trained at the target — e.g. Qwen4-35B-A3B is native 1M, so 256K needs no YaRN. \"Device expert cache\" keeps a streamed MoE's experts in a Metal bank instead of CPU slots and reads ahead the next layer's predicted experts — experimental, measure it before trusting it. \"Full expert bank\" lifts that bank's 32-slot cap so it uses all leftover memory after the context (off = measured 32-slot cap; device cache only). \"Large prefill batch\" trades part of that leftover memory for a 2,048-token compute micro-batch (2048/1024/512 fallback, device cache only; experimental, measure it). \"Keep automatic snapshots in memory\" avoids repeated disk writes for per-turn/checkpoint prompt snapshots (they are lost on relaunch and reserve memory in the context plan); off keeps automatic snapshots on disk. Session-prefix anchors and manual Save State snapshots always go to disk.")
        }
    }

    // MARK: - Status / control

    private var statusSection: some View {
        Section {
            HStack {
                Circle().fill(statusColor).frame(width: 10, height: 10)
                Text(viewModel.status.label)
                Spacer()
                if viewModel.isBusy { ProgressView() }
            }

            if let url = viewModel.serverURL, viewModel.isRunning {
                VStack(alignment: .leading, spacing: 4) {
                    Text("Endpoint").font(.caption).foregroundColor(.secondary)
                    Text(url).font(.system(.body, design: .monospaced)).textSelection(.enabled)
                    Text("POST \(url)/v1/chat/completions")
                        .font(.system(.caption, design: .monospaced))
                        .foregroundColor(.secondary)
                        .textSelection(.enabled)
                }
            }

            Button(action: { viewModel.toggle() }) {
                Text(viewModel.isRunning ? "Stop Server" : "Start Server")
                    .frame(maxWidth: .infinity)
                    .fontWeight(.semibold)
            }
            .buttonStyle(.borderedProminent)
            .tint(viewModel.isRunning ? .red : .green)
            .disabled(viewModel.isBusy || (viewModel.selectedModel == nil && !viewModel.isRunning))

            Button { viewModel.saveState() } label: {
                Label("Save State", systemImage: "square.and.arrow.down")
                    .frame(maxWidth: .infinity)
            }
            .disabled(viewModel.isBusy)
            Button { viewModel.loadSavedSnapshot() } label: {
                Label("Load Saved Snapshot", systemImage: "square.and.arrow.up")
                    .frame(maxWidth: .infinity)
            }
            .disabled(viewModel.isBusy || viewModel.selectedModel == nil)
            if let message = viewModel.savedStateMessage {
                Text(message)
                    .font(.caption)
                    .foregroundColor(.secondary)
            }
        } header: {
            Text("Status")
        } footer: {
            Text("Save State stores the selected model, server settings, whether the server is running, and a disk-backed snapshot of the current prompt state. On next launch the saved model/settings restore (and a server saved as running starts automatically), but the saved snapshot is NOT loaded automatically — tap Load Saved Snapshot to restore it. Automatic per-turn snapshots use memory or disk per the toggle above; Save State snapshots always use disk.")
        }
    }

    private var logSection: some View {
        Section {
            Picker("Detail level", selection: $viewModel.logLevel) {
                ForEach(LogLevel.allCases) { level in
                    Text(level.label).tag(level)
                }
            }
            Text(viewModel.logLevel.detail)
                .font(.caption)
                .foregroundColor(.secondary)

            Toggle("Log prompt & response content", isOn: $viewModel.logPromptContent)
                .font(.caption)
                .disabled(viewModel.logLevel != .verbose)

            LogLinesView(panel: viewModel.logPanel)
        } header: {
            HStack {
                Text("Logs")
                Spacer()
                Button { viewModel.reloadLogs() } label: {
                    Image(systemName: "arrow.clockwise")
                }
                ShareLink(items: viewModel.logFileURLs) {
                    Image(systemName: "square.and.arrow.up")
                }
                Button(role: .destructive) { viewModel.clearLogs() } label: {
                    Image(systemName: "trash")
                }
            }
        } footer: {
            Text("This panel shows the basic (error/warning/info) log. Everything persists across crashes in three files — llamaserver.log (server), llamaserver-inference.log (engine) and llamaserver-payloads.log (requests/prompts/responses) — readable on-device via Files → On My iPhone → LlamaServer, or tap Share above. After a crash, reopen the app and tap Reload; the last line shows the step that crashed. While the server is running you can also pull all three over HTTP for analysis elsewhere: GET <endpoint>/logs (?name=server|inference|payloads, ?tail=N, ?format=json) — see the README.")
        }
    }

    private var statusColor: Color {
        switch viewModel.status {
        case .running:      return .green
        case .loadingModel: return .orange
        case .error:        return .red
        case .stopped:      return .gray
        }
    }
}

/// The live log rows.
///
/// Only this view observes `LogPanelModel`, so a log batch re-renders these
/// rows without invalidating the enclosing `Form` (model list, settings,
/// status). Rows are identified by their sequence id, so trimming the capped
/// buffer is a front removal plus a tail insertion rather than a rewrite of
/// every visible row.
private struct LogLinesView: View {
    @ObservedObject var panel: LogPanelModel

    var body: some View {
        if panel.lines.isEmpty {
            Text("No activity yet.").foregroundColor(.secondary)
        } else {
            // LazyVStack (not a plain VStack): only the visible lines are laid
            // out. The panel renders basic (error/warn/info) lines only, capped
            // by `LogPanelSpec` — laying out payload-sized lines here was the
            // app's heaviest CPU consumer.
            ScrollView {
                LazyVStack(alignment: .leading, spacing: 2) {
                    ForEach(panel.lines) { line in
                        Text(line.text)
                            .font(.system(.caption2, design: .monospaced))
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .textSelection(.enabled)
                    }
                }
            }
            .frame(height: 180)
        }
    }
}
