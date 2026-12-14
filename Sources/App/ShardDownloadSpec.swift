import Foundation

/// Which files one download URL pulls.
///
/// A split GGUF is useless without every shard: llama.cpp loads the set and
/// refuses an incomplete one. The download field used to take one URL at a time,
/// so getting Qwen4-35B-A3B (3 shards) onto the phone meant finding and pasting
/// three URLs and hoping all of them landed in `Models/`. The rule here is
/// deliberately small and pure: a shard URL expands to its whole set; anything
/// else stays a single file. Shards already in the library are skipped, which is
/// also how a cancelled or relaunched download resumes.
enum ShardDownloadSpec {
    struct Request: Equatable {
        let url: URL
        /// File name inside the model library (the URL's last path component).
        let name: String
        /// Set when the file is one shard of a split model.
        let shard: GGUFShardSpec.Shard?
    }

    /// Every file the entered URL implies, in shard order.
    ///
    /// The sibling URLs are rebuilt from the shard name on the same base URL, so
    /// a repo path or query string is preserved. A non-shard URL is returned
    /// as-is (one request).
    static func requests(for url: URL) -> [Request] {
        let fileName = url.lastPathComponent
        guard let shard = GGUFShardSpec.parse(fileName: fileName) else {
            return [Request(url: url, name: fileName, shard: nil)]
        }
        let base = url.deletingLastPathComponent()
        return GGUFShardSpec.shardNames(shard).enumerated().map { index, name in
            Request(url: base.appendingPathComponent(name), name: name,
                    shard: GGUFShardSpec.Shard(prefix: shard.prefix,
                                               index: index + 1, count: shard.count))
        }
    }

    /// The requests whose file is not in the library yet, in download order.
    static func pending(_ requests: [Request], existingNames: Set<String>) -> [Request] {
        requests.filter { !existingNames.contains($0.name) }
    }

    /// "Shard 2 of 3" for a split model, nil for a single file.
    static func shardLabel(for request: Request) -> String? {
        guard let shard = request.shard else { return nil }
        return "Shard \(shard.index) of \(shard.count)"
    }

    /// Overall 0...1 progress over the whole set. `completed` files are done and
    /// `currentFraction` belongs to the file in flight.
    static func progress(completed: Int, total: Int, currentFraction: Double) -> Double {
        guard total > 0 else { return 0 }
        let done = Double(max(0, min(completed, total)))
        let fraction = min(max(currentFraction, 0), 1)
        return min(1, (done + fraction) / Double(total))
    }
}
