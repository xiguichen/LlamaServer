import Foundation

/// Split GGUF names (`*-00002-of-00003.gguf`).
///
/// A sharded model's selected shard says nothing about the model: llama.cpp
/// probes the shard set and loads every shard, and the first shard can be
/// metadata-only (Qwen4-35B-A3B's is). Admission and the expert-placement probe
/// must therefore see the whole set, or a 32.9 GB model is treated as a small
/// file because the user picked shard 1. The load itself must start at shard 1
/// (`loadPath`): llama.cpp refuses any other split index.
enum GGUFShardSpec {
    struct Shard: Equatable {
        let prefix: String
        /// 1-based shard number as written in the name.
        let index: Int
        let count: Int
    }

    static func parse(fileName: String) -> Shard? {
        guard let regex = try? NSRegularExpression(
            pattern: "^(.*)-(\\d{5})-of-(\\d{5})\\.gguf$",
            options: [.caseInsensitive]) else { return nil }
        let range = NSRange(fileName.startIndex..., in: fileName)
        guard let match = regex.firstMatch(in: fileName, range: range),
              match.numberOfRanges == 4 else { return nil }
        func group(_ i: Int) -> String? {
            guard let r = Range(match.range(at: i), in: fileName) else { return nil }
            return String(fileName[r])
        }
        guard let prefix = group(1),
              let indexText = group(2), let index = Int(indexText),
              let countText = group(3), let count = Int(countText),
              index >= 1, count >= 1, index <= count else { return nil }
        return Shard(prefix: prefix, index: index, count: count)
    }

    /// Names of every shard in this set, in index order.
    static func shardNames(_ shard: Shard) -> [String] {
        (1...shard.count).map {
            String(format: "%@-%05d-of-%05d.gguf", shard.prefix, $0, shard.count)
        }
    }

    /// The path llama.cpp must be handed for a split model: its first shard.
    ///
    /// `llama_model_load_from_file` rejects every shard whose `split.no` is not
    /// zero ("illegal split file idx ... model must be loaded with the first
    /// split") and only then discovers the rest of the set from that first
    /// shard's name (`src/llama-model-loader.cpp`). The library lists every
    /// shard, so selecting `-00002-` or `-00003-` must still load `-00001-`.
    ///
    /// Returns the first shard even when it is missing: the loader then names
    /// the file it could not open, which tells the user which shard to fetch.
    /// Handing it the selected later shard instead would surface the split-index
    /// error and hide the missing download.
    static func loadPath(for path: String) -> String {
        let fileName = (path as NSString).lastPathComponent
        guard let shard = parse(fileName: fileName), shard.index != 1 else { return path }
        return URL(fileURLWithPath: path)
            .deletingLastPathComponent()
            .appendingPathComponent(shardNames(shard)[0])
            .path
    }
}
