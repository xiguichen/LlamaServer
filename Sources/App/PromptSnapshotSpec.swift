import Foundation

/// Pure rules for the persisted hybrid/dense prompt-state snapshot.
///
/// The engine used to keep the serialized sequence-state blob and its token
/// metadata only in one `LlamaInference` instance's temporary directory. A
/// same-config model reload (app restart, context-invalid reload) therefore
/// threw away a prompt prefix llama.cpp could restore into the new context.
/// The blob lives under Application Support keyed by the engine config, with a
/// small metadata sidecar. Versioned blob names keep a crashed save from
/// pairing new metadata with an old blob.
enum PromptSnapshotSpec {

    static let metadataVersion = 1
    static let artifactPrefix = "ps-"

    /// Versioned metadata written next to the sequence-state blob.
    struct Metadata: Codable, Equatable {
        let version: Int
        let cacheKey: String
        let blobFileName: String
        let blobBytes: Int64
        let tokens: [Int32]
        /// SHA-256 of the stable head of the tokenized system/skills prefix
        /// for a session anchor (see `PromptSessionSpec.anchorHeadSHA`). nil
        /// for the ordinary per-engine automatic/manual snapshots.
        let prefixSHA: String?
        /// Optional format marker for a blob stored as a raw
        /// `llama_state_seq_get_data` payload instead of a
        /// `llama_state_seq_save_file` file with its own header. Disk saves
        /// currently always use the file format and leave this nil; in-memory
        /// automatic snapshots are never persisted with metadata.
        let rawState: Bool?
    }

    /// Stable, process-independent identifier for an engine configuration.
    /// Swift's `Hasher` is randomized per process and cannot name a file a
    /// later app launch must find again, so use FNV-1a 64-bit.
    static func identifier(for cacheKey: String) -> String {
        var hash: UInt64 = 0xcbf29ce484222325
        for byte in cacheKey.utf8 {
            hash ^= UInt64(byte)
            hash = hash &* 0x100000001b3
        }
        let digits = String(hash, radix: 16, uppercase: false)
        return String(repeating: "0", count: max(0, 16 - digits.count)) + digits
    }

    static func metadataFileName(identifier: String) -> String {
        "\(artifactPrefix)\(identifier).meta"
    }

    static func blobFileName(identifier: String, nonce: String) -> String {
        "\(artifactPrefix)\(identifier)-\(nonce).bin"
    }

    static func isArtifact(_ fileName: String) -> Bool {
        guard fileName == (fileName as NSString).lastPathComponent else { return false }
        guard fileName.hasPrefix(artifactPrefix) else { return false }
        return fileName.hasSuffix(".meta") || fileName.hasSuffix(".bin")
    }

    /// True when an artifact belongs to the given config identifier (and not a
    /// different config, session anchor, or manual snapshot sharing the dir).
    static func belongsToIdentifier(_ fileName: String, identifier: String) -> Bool {
        guard isArtifact(fileName) else { return false }
        let meta = metadataFileName(identifier: identifier)
        if fileName == meta { return true }
        return fileName.hasPrefix("\(artifactPrefix)\(identifier)-")
    }

    static func isSafeBlobFileName(_ fileName: String) -> Bool {
        guard isArtifact(fileName), fileName.hasSuffix(".bin") else { return false }
        guard !fileName.contains("/"), !fileName.contains("\\"), !fileName.contains("..") else {
            return false
        }
        return true
    }

    static func encodeMetadata(cacheKey: String,
                               blobFileName: String,
                               blobBytes: Int64,
                               tokens: [Int32],
                               prefixSHA: String? = nil,
                               rawState: Bool = false) -> Data? {
        guard isSafeBlobFileName(blobFileName), blobBytes > 0, !tokens.isEmpty else {
            return nil
        }
        let encoder = PropertyListEncoder()
        encoder.outputFormat = .binary
        return try? encoder.encode(Metadata(version: metadataVersion,
                                           cacheKey: cacheKey,
                                           blobFileName: blobFileName,
                                           blobBytes: blobBytes,
                                           tokens: tokens,
                                           prefixSHA: prefixSHA,
                                           rawState: rawState ? true : nil))
    }

    static func decodeMetadata(_ data: Data, expectedCacheKey: String) -> Metadata? {
        guard let m = try? PropertyListDecoder().decode(Metadata.self, from: data),
              m.version == metadataVersion,
              m.cacheKey == expectedCacheKey,
              m.blobBytes > 0,
              !m.tokens.isEmpty,
              isSafeBlobFileName(m.blobFileName) else {
            return nil
        }
        return m
    }

    /// Files to remove when keeping only the current metadata + blob. Anything
    /// matching the artifact naming is ours, including orphaned versioned blobs
    /// left by a crashed save. When `identifier` is supplied, only artifacts
    /// belonging to that one cache key are considered, so automatic snapshots,
    /// session anchors, and manual saved states can share the directory.
    static func staleArtifactNames(existing: [String], keeping: Set<String>,
                                   identifier: String? = nil) -> [String] {
        existing.filter { name in
            guard isArtifact(name), !keeping.contains(name) else { return false }
            guard let identifier = identifier else { return true }
            return belongsToIdentifier(name, identifier: identifier)
        }
    }

    /// Mid-prefill checkpoints: save at most every `interval` decoded tokens,
    /// never twice at the same position.
    static func checkpointDue(decoded: Int, lastCheckpoint: Int, interval: Int) -> Bool {
        guard interval > 0 else { return false }
        return decoded > lastCheckpoint && decoded - lastCheckpoint >= interval
    }
}
