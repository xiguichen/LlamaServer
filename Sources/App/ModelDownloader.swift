import Foundation
import Combine

/// Downloads a `.gguf` model from an HTTP(S) URL into the model library, with
/// live progress. Uses a `URLSessionDownloadTask` so large files stream to disk
/// rather than buffering in memory.
///
/// A shard URL pulls the whole set (`ShardDownloadSpec`): llama.cpp loads every
/// shard of a split model and refuses an incomplete one, so stopping after the
/// entered file would leave a 33 GB model that cannot load. Shards already in the
/// library are skipped, which is also how a cancelled or relaunched download
/// resumes — enter the same URL again.
final class ModelDownloader: NSObject, ObservableObject {

    @Published private(set) var isDownloading = false
    @Published private(set) var progress: Double = 0      // 0...1 over the whole set
    @Published private(set) var receivedBytes: Int64 = 0  // of the file in flight
    @Published private(set) var totalBytes: Int64 = 0
    @Published private(set) var error: String?
    /// "Shard 2 of 3" while a split model downloads, nil for a single file.
    @Published private(set) var shardText: String?

    /// Stored by the app delegate when iOS relaunches the app to deliver
    /// background-download completion events.
    static var backgroundCompletionHandler: (() -> Void)?

    /// Serializes the queue and the current-task fields. The URLSession delegate
    /// callbacks arrive on their own serial queue; UI updates are published on
    /// main.
    private let stateQueue = DispatchQueue(label: "llamaserver.modeldownload.state")

    private var task: URLSessionDownloadTask?
    private var onComplete: ((URL?) -> Void)?
    /// Destination of the file the user entered: the model list selects it.
    private var enteredDestination: URL?
    private var queue: [ShardDownloadSpec.Request] = []
    private var totalCount = 1
    private var completedCount = 0
    private var currentFraction: Double = 0

    /// Throttle UI progress publishing. didWriteData fires per network chunk
    /// (hundreds–thousands/sec); publishing each one storms SwiftUI and pegs the
    /// main thread, tripping the iOS CPU watchdog. Touched only on `stateQueue`.
    private var lastProgressPublish: CFAbsoluteTime = 0
    private let progressMinInterval: CFAbsoluteTime = 0.1   // ~10 updates/sec max

    private lazy var session: URLSession = {
        // A background session lets the download continue when the screen is
        // locked or the app is backgrounded — the system transfer daemon keeps
        // going and wakes the app to finish. Avoids losing the connection on
        // auto-lock/suspend.
        let config = URLSessionConfiguration.background(withIdentifier: "llamaserver.modeldownload")
        config.isDiscretionary = false          // user-initiated: start immediately
        config.sessionSendsLaunchEvents = true  // relaunch app to finish if needed
        // Model downloads can be large/slow; allow generous resource timeout.
        config.timeoutIntervalForResource = 6 * 60 * 60
        return URLSession(configuration: config, delegate: self, delegateQueue: nil)
    }()

    var progressText: String {
        let received = ByteCountFormatter.string(fromByteCount: receivedBytes, countStyle: .file)
        let bytes: String
        if totalBytes > 0 {
            let total = ByteCountFormatter.string(fromByteCount: totalBytes, countStyle: .file)
            bytes = "\(received) / \(total) (\(Int(progress * 100))%)"
        } else {
            bytes = "\(received) (\(Int(progress * 100))%)"
        }
        return shardText.map { "\($0) · \(bytes)" } ?? bytes
    }

    /// Starts a download. `onComplete` is called on the main thread with the
    /// entered file's destination URL on success, or `nil` on failure/cancel.
    func start(urlString: String, onComplete: @escaping (URL?) -> Void) {
        let trimmed = urlString.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let url = URL(string: trimmed),
              let scheme = url.scheme?.lowercased(),
              scheme == "http" || scheme == "https" else {
            setError("Enter a valid http(s) URL")
            onComplete(nil)
            return
        }

        let requests = ShardDownloadSpec.requests(for: url)
        let existing = Set(ModelStore.shared.list().map(\.name))
        let pending = ShardDownloadSpec.pending(requests, existingNames: existing)

        stateQueue.async {
            self.onComplete = onComplete
            self.enteredDestination = ModelStore.shared.destinationURL(for: url.lastPathComponent)
            self.queue = pending
            self.totalCount = requests.count
            self.completedCount = requests.count - pending.count
            self.currentFraction = 0
            self.lastProgressPublish = 0
            self.publish {
                self.isDownloading = true
                self.error = nil
                self.progress = ShardDownloadSpec.progress(
                    completed: self.completedCount, total: self.totalCount, currentFraction: 0)
                self.receivedBytes = 0
                self.totalBytes = 0
                self.shardText = nil
            }
            self.startNext()
        }
    }

    func cancel() {
        stateQueue.async {
            self.task?.cancel()
            self.task = nil
            self.queue.removeAll()
            let completion = self.onComplete
            self.onComplete = nil
            self.publish {
                self.isDownloading = false
                self.shardText = nil
                completion?(nil)
            }
        }
    }

    private func setError(_ message: String) {
        DispatchQueue.main.async {
            self.error = message
            self.isDownloading = false
        }
    }

    /// Starts the next pending file (on `stateQueue`). Finishes the download when
    /// the queue is empty.
    private func startNext() {
        guard !queue.isEmpty else {
            finish(enteredDestination)
            return
        }
        let request = queue.removeFirst()
        currentFraction = 0
        let shard = ShardDownloadSpec.shardLabel(for: request)
        let overall = ShardDownloadSpec.progress(
            completed: completedCount, total: totalCount, currentFraction: 0)
        publish {
            self.shardText = shard
            self.receivedBytes = 0
            self.totalBytes = 0
            self.progress = overall
        }
        let task = session.downloadTask(with: request.url)
        self.task = task
        task.resume()
    }

    /// Ends the download (on `stateQueue`), publishing on main.
    private func finish(_ url: URL?) {
        let completion = onComplete
        onComplete = nil
        task = nil
        queue.removeAll()
        let success = url != nil
        publish {
            self.isDownloading = false
            self.shardText = nil
            if success { self.progress = 1 }
            completion?(url)
        }
    }

    private func publish(_ body: @escaping () -> Void) {
        DispatchQueue.main.async(execute: body)
    }
}

extension ModelDownloader: URLSessionDownloadDelegate {

    func urlSession(_ session: URLSession,
                    downloadTask: URLSessionDownloadTask,
                    didWriteData bytesWritten: Int64,
                    totalBytesWritten: Int64,
                    totalBytesExpectedToWrite: Int64) {
        stateQueue.async {
            // Coalesce high-frequency chunk callbacks into at most ~10 UI
            // updates/sec (always emit the final one) to avoid a SwiftUI
            // re-render storm.
            let isFinal = totalBytesExpectedToWrite > 0 && totalBytesWritten >= totalBytesExpectedToWrite
            let now = CFAbsoluteTimeGetCurrent()
            guard isFinal || now - self.lastProgressPublish >= self.progressMinInterval else { return }
            self.lastProgressPublish = now

            self.currentFraction = totalBytesExpectedToWrite > 0
                ? Double(totalBytesWritten) / Double(totalBytesExpectedToWrite)
                : 0
            let fraction = self.currentFraction
            let overall = ShardDownloadSpec.progress(
                completed: self.completedCount, total: self.totalCount, currentFraction: fraction)
            self.publish {
                self.receivedBytes = totalBytesWritten
                self.totalBytes = totalBytesExpectedToWrite
                self.progress = overall
            }
        }
    }

    func urlSession(_ session: URLSession,
                    downloadTask: URLSessionDownloadTask,
                    didFinishDownloadingTo location: URL) {
        // `location` is a temp file deleted right after this returns — move it
        // into the library synchronously here.
        if let response = downloadTask.response as? HTTPURLResponse,
           !(200...299).contains(response.statusCode) {
            stateQueue.async {
                self.queue.removeAll()
                self.publish {
                    self.error = "Server returned HTTP \(response.statusCode)"
                    self.isDownloading = false
                    self.shardText = nil
                }
                self.finish(nil)
            }
            return
        }
        do {
            // Name from the request, not in-memory state: after a background
            // relaunch this callback is the first code to run and the fields are
            // defaults. A lost name would break the shard set.
            let name = downloadTask.originalRequest?.url?.lastPathComponent ?? "model.gguf"
            let dest = ModelStore.shared.destinationURL(for: name)
            let fm = FileManager.default
            if fm.fileExists(atPath: dest.path) { try fm.removeItem(at: dest) }
            try fm.moveItem(at: location, to: dest)
        } catch {
            stateQueue.async {
                self.queue.removeAll()
                self.publish {
                    self.error = error.localizedDescription
                    self.isDownloading = false
                    self.shardText = nil
                }
                self.finish(nil)
            }
            return
        }
        stateQueue.async {
            self.completedCount += 1
            self.currentFraction = 0
            self.startNext()
        }
    }

    /// Called after all background events for the session have been delivered;
    /// invoke the system-provided completion handler so iOS knows we're done.
    func urlSessionDidFinishEvents(forBackgroundURLSession session: URLSession) {
        DispatchQueue.main.async {
            let handler = ModelDownloader.backgroundCompletionHandler
            ModelDownloader.backgroundCompletionHandler = nil
            handler?()
        }
    }

    func urlSession(_ session: URLSession,
                    task: URLSessionTask,
                    didCompleteWithError error: Error?) {
        // Success is handled in didFinishDownloadingTo; only act on errors here.
        guard let error = error else { return }
        // Ignore explicit cancels (already handled in cancel()).
        if (error as NSError).code == NSURLErrorCancelled { return }
        stateQueue.async {
            self.queue.removeAll()
            self.publish {
                self.error = error.localizedDescription
                self.isDownloading = false
                self.shardText = nil
            }
            self.finish(nil)
        }
    }
}
