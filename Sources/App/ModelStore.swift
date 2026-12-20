import Foundation
import os

/// A `.gguf` model file stored in the app's Documents/models directory, or an
/// external on-device file linked in place by a security-scoped bookmark.
struct ModelFile: Identifiable, Hashable {
    let url: URL
    let size: Int64

    var id: URL { url }
    var name: String { url.lastPathComponent }
    var sizeText: String {
        ByteCountFormatter.string(fromByteCount: size, countStyle: .file)
    }
}

/// Owns the on-device model library:
///
/// - Downloaded files and files imported from the app's own container live in
///   `Documents/models` (fully owned, mmap-friendly).
/// - Files imported from outside the app container are linked in place with a
///   security-scoped bookmark; the original bytes stay where the user put them
///   and no multi-GB duplicate is written to `Documents/models`.
final class ModelStore: @unchecked Sendable {
    static let shared = ModelStore()

    /// One external model link persisted in Application Support.
    private struct StoredReference: Codable, Equatable {
        let bookmark: Data
    }

    private struct State {
        var references: [StoredReference] = []
        var loaded = false
        /// Security-scoped URLs whose access token we currently hold, keyed by
        /// canonical path so resolving a bookmark again does not start twice.
        var scopedURLs: [String: URL] = [:]
    }

    private let fm = FileManager.default
    private let stateLock = OSAllocatedUnfairLock(initialState: State())

    /// Documents/models (created on first access).
    var directory: URL {
        let docs = fm.urls(for: .documentDirectory, in: .userDomainMask)[0]
        let dir = docs.appendingPathComponent("models", isDirectory: true)
        if !fm.fileExists(atPath: dir.path) {
            try? fm.createDirectory(at: dir, withIntermediateDirectories: true)
        }
        return dir
    }

    /// Persisted security-scoped bookmarks for external model files.
    private var referencesFileURL: URL {
        let base = fm.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
            ?? fm.urls(for: .documentDirectory, in: .userDomainMask)[0]
        return base.appendingPathComponent("ModelReferences", isDirectory: true)
            .appendingPathComponent("references.json")
    }

    private func fileKey(_ url: URL) -> String {
        url.standardizedFileURL.resolvingSymlinksInPath().path
    }

    private func fileSize(_ url: URL) -> Int64 {
        (try? url.resourceValues(forKeys: [.fileSizeKey]).fileSize)
            .flatMap { Int64($0) } ?? 0
    }

    private func ensureReferencesLoaded() {
        stateLock.withLock { state in
            guard !state.loaded else { return }
            state.loaded = true
            guard let data = try? Data(contentsOf: referencesFileURL),
                  let refs = try? JSONDecoder().decode([StoredReference].self, from: data) else {
                return
            }
            state.references = refs
        }
    }

    /// Must be called while holding `stateLock`.
    private func persistLocked(_ refs: [StoredReference]) {
        do {
            let url = referencesFileURL
            try fm.createDirectory(at: url.deletingLastPathComponent(),
                                   withIntermediateDirectories: true)
            let data = try JSONEncoder().encode(refs)
            try data.write(to: url, options: .atomic)
        } catch {
            FileLogger.shared.warn("model references: failed to persist link manifest: \(error.localizedDescription)")
        }
    }

    /// Resolves external links, refreshes stale bookmarks, and holds their
    /// security-scoped access for as long as the app is running.
    private func resolvedReferences() -> [URL] {
        ensureReferencesLoaded()
        return stateLock.withLock { state -> [URL] in
            var urls: [URL] = []
            var kept: [StoredReference] = []
            var changed = false
            for ref in state.references {
                var stale = false
                do {
                    let resolved = try URL(resolvingBookmarkData: ref.bookmark,
                                           options: [], relativeTo: nil,
                                           bookmarkDataIsStale: &stale)
                        .standardizedFileURL
                    let key = fileKey(resolved)
                    let alreadyScoped = state.scopedURLs[key] != nil
                    let startedHere = !alreadyScoped && resolved.startAccessingSecurityScopedResource()
                    guard fm.fileExists(atPath: resolved.path) else {
                        if startedHere {
                            resolved.stopAccessingSecurityScopedResource()
                        }
                        FileLogger.shared.warn("linked model missing: \(resolved.path) — dropping reference")
                        changed = true
                        continue
                    }
                    if startedHere {
                        state.scopedURLs[key] = resolved
                        FileLogger.shared.info("linked model access granted: \(resolved.lastPathComponent) (\(resolved.path))")
                    } else if !alreadyScoped {
                        FileLogger.shared.debug("linked model has no security-scoped token: \(resolved.path)")
                    }
                    if stale {
                        if let fresh = try? resolved.bookmarkData(options: .minimalBookmark,
                                                                  includingResourceValuesForKeys: nil,
                                                                  relativeTo: nil) {
                            kept.append(StoredReference(bookmark: fresh))
                            changed = true
                        } else {
                            kept.append(ref)
                        }
                    } else {
                        kept.append(ref)
                    }
                    urls.append(resolved)
                } catch {
                    FileLogger.shared.warn("linked model bookmark resolution failed — dropping reference: \(error.localizedDescription)")
                    changed = true
                }
            }
            if changed {
                state.references = kept
                persistLocked(kept)
            }
            return urls
        }
    }

    /// Names of `.gguf` files physically present in `Documents/models` (excludes
    /// linked external originals). Used by the downloader to resume/skip local
    /// shards without mistaking an in-place external link for a local file.
    func localFileNames() -> Set<String> {
        let items = (try? fm.contentsOfDirectory(
            at: directory,
            includingPropertiesForKeys: nil,
            options: [.skipsHiddenFiles]
        )) ?? []
        return Set(items
            .filter { $0.pathExtension.lowercased() == "gguf" }
            .map { $0.lastPathComponent })
    }

    /// All `.gguf` files in the library plus linked external models, sorted by
    /// name.
    func list() -> [ModelFile] {
        let linked = resolvedReferences()
        let keys: [URLResourceKey] = [.fileSizeKey]
        var files: [ModelFile] = []
        var seen = Set<String>()

        if let items = try? fm.contentsOfDirectory(
            at: directory,
            includingPropertiesForKeys: keys,
            options: [.skipsHiddenFiles]
        ) {
            for url in items where url.pathExtension.lowercased() == "gguf" {
                let std = url.standardizedFileURL
                guard seen.insert(fileKey(std)).inserted else { continue }
                files.append(ModelFile(url: std, size: fileSize(std)))
            }
        }

        for url in linked {
            let std = url.standardizedFileURL
            guard seen.insert(fileKey(std)).inserted else { continue }
            files.append(ModelFile(url: std, size: fileSize(std)))
        }

        return files.sorted { $0.name.localizedCaseInsensitiveCompare($1.name) == .orderedAscending }
    }

    /// Destination URL for a given file name inside the library, ensuring a safe,
    /// non-empty `.gguf` name. Sanitizes against path traversal — a name from an
    /// untrusted download URL must not be able to escape the models directory.
    func destinationURL(for fileName: String) -> URL {
        // Keep only the final path component, then strip separators / leading
        // dots so values like "..", "../x", or "a/b" can't traverse out.
        var name = (fileName as NSString).lastPathComponent
            .replacingOccurrences(of: "/", with: "_")
            .replacingOccurrences(of: "\\", with: "_")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        while name.hasPrefix(".") { name.removeFirst() }
        if name.isEmpty { name = "model.gguf" }
        if !name.lowercased().hasSuffix(".gguf") { name += ".gguf" }

        let dest = directory.appendingPathComponent(name)
        // Defense in depth: confirm the result is still directly inside the dir.
        guard dest.deletingLastPathComponent().standardizedFileURL.path
                == directory.standardizedFileURL.path else {
            return directory.appendingPathComponent("model.gguf")
        }
        return dest
    }

    /// Makes a picked file usable by the library without a second multi-GB copy:
    ///
    /// - Inside the app's own container: move (same-volume rename) into
    ///   `Documents/models`.
    /// - Outside the container: keep the original file and persist a
    ///   security-scoped bookmark. Only a renamed split shard (llama.cpp
    ///   requires its canonical file name) falls back to copying.
    ///
    /// A split GGUF is stored under its canonical shard name: llama.cpp finds
    /// the rest of the set from the first shard's name, and the picker hands out
    /// duplicate markers (`name (2).gguf`) or the user's own rename. Naming by
    /// the header's `split.no` also keeps two shards with the same source name
    /// from overwriting each other.
    @discardableResult
    func importModel(from source: URL) throws -> URL {
        let scoped = source.startAccessingSecurityScopedResource()
        var keepScope = false
        defer { if scoped && !keepScope { source.stopAccessingSecurityScopedResource() } }

        let stdSource = source.standardizedFileURL
        let sourcePath = fileKey(stdSource)
        let homePath = fileKey(URL(fileURLWithPath: NSHomeDirectory(), isDirectory: true))
        let sourceKind = ModelImportSpec.sourceKind(sourcePath: sourcePath,
                                                    homeDirectory: homePath)

        var name = source.lastPathComponent
        var renamedForSplit = false
        // A canonical shard name is already what llama.cpp needs, and reading
        // the header of every import (the tokenizer block can be ~11 MB) buys
        // nothing there.
        if GGUFShardSpec.parse(fileName: name) == nil {
            let split = GGUFHeader.split(path: source.path)
            let canonical = ModelImportSpec.canonicalImportName(
                sourceName: name, splitIndex: split?.index, splitCount: split?.count)
            name = canonical.name
            renamedForSplit = canonical.rewritten
            if renamedForSplit, let split = split {
                FileLogger.shared.info(
                    "import: shard \(split.index) of \(split.count) '\(source.lastPathComponent)' stored as '\(name)' so llama.cpp can find the set")
            }
        }

        if sourceKind == .appContainer {
            let dest = destinationURL(for: name).standardizedFileURL
            if fileKey(dest) == sourcePath {
                return dest
            }
            try fm.createDirectory(at: directory, withIntermediateDirectories: true)
            if fm.fileExists(atPath: dest.path) { try fm.removeItem(at: dest) }
            try fm.moveItem(at: stdSource, to: dest)
            FileLogger.shared.info("import: moved app-local model '\(source.lastPathComponent)' to '\(dest.path)' without copying")
            return dest
        }

        if renamedForSplit {
            // Cannot link the original under a different name: llama.cpp
            // derives every sibling shard name from the selected file's name.
            let dest = destinationURL(for: name).standardizedFileURL
            if fm.fileExists(atPath: dest.path) { try fm.removeItem(at: dest) }
            try fm.copyItem(at: stdSource, to: dest)
            FileLogger.shared.info("import: copied external split shard '\(source.lastPathComponent)' as '\(dest.lastPathComponent)' (canonical shard name required)")
            return dest
        }

        // Reuse an existing link to the same original instead of duplicating it.
        let existing = resolvedReferences()
        if let match = existing.first(where: { fileKey($0) == sourcePath }) {
            return match
        }

        let bookmark = try source.bookmarkData(options: .minimalBookmark,
                                               includingResourceValuesForKeys: nil,
                                               relativeTo: nil)
        if scoped {
            let key = fileKey(stdSource)
            stateLock.withLock { state in
                if state.scopedURLs[key] == nil { state.scopedURLs[key] = source }
            }
            keepScope = true
        }
        stateLock.withLock { state in
            let ref = StoredReference(bookmark: bookmark)
            if !state.references.contains(ref) {
                state.references.append(ref)
                persistLocked(state.references)
            }
        }
        FileLogger.shared.info("import: linked external model '\(source.lastPathComponent)' in place (no copy)")
        return stdSource
    }

    func delete(_ url: URL) throws {
        let targetPath = fileKey(url)
        let libraryPath = fileKey(directory)
        if ModelImportSpec.isInside(targetPath, directory: libraryPath) {
            try fm.removeItem(at: url.standardizedFileURL)
            return
        }

        ensureReferencesLoaded()
        var removed = false
        stateLock.withLock { state in
            var kept: [StoredReference] = []
            for ref in state.references {
                var stale = false
                if let resolved = try? URL(resolvingBookmarkData: ref.bookmark,
                                           options: [], relativeTo: nil,
                                           bookmarkDataIsStale: &stale),
                   fileKey(resolved) == targetPath {
                    removed = true
                    let key = fileKey(resolved)
                    if let active = state.scopedURLs.removeValue(forKey: key) {
                        active.stopAccessingSecurityScopedResource()
                    }
                    continue
                }
                kept.append(ref)
            }
            if removed {
                state.references = kept
                persistLocked(kept)
            }
        }
        if !removed {
            throw CocoaError(.fileNoSuchFile)
        }
    }
}
