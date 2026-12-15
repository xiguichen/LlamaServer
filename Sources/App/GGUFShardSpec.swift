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

    /// Canonical file name of one shard: `<base>-00002-of-00003.gguf`.
    static func canonicalName(base: String, index: Int, count: Int) -> String {
        String(format: "%@-%05d-of-%05d.gguf", base, index, count)
    }

    /// The model name inside an imported file's name: a canonical shard suffix
    /// and the picker's duplicate marker (`name (2).gguf`) removed.
    ///
    /// Shards of one model must share this base: llama.cpp builds every sibling
    /// name from the first shard's name, so importing the same set twice (or
    /// after a rename) has to land on one base, not one base per file.
    static func baseName(from fileName: String) -> String {
        var name = fileName
        if name.lowercased().hasSuffix(".gguf") { name.removeLast(5) }
        if let shard = parse(fileName: fileName) {
            name = shard.prefix
        } else if let regex = try? NSRegularExpression(pattern: "\\s*\\(\\d+\\)$") {
            let range = NSRange(name.startIndex..., in: name)
            if let match = regex.firstMatch(in: name, range: range),
               let matchRange = Range(match.range, in: name) {
                name.removeSubrange(matchRange)
            }
        }
        name = name.trimmingCharacters(in: .whitespacesAndNewlines)
        return name.isEmpty ? "model" : name
    }

    /// Why this split GGUF cannot be loaded from the selected file, or nil when
    /// llama.cpp can find the set itself.
    ///
    /// llama.cpp recognises a split set only when the selected file's name ends
    /// in `-00001-of-000NN.gguf`; it derives every sibling name from that
    /// suffix. A renamed shard therefore fails inside the loader with "invalid
    /// split file name", which names neither the missing files nor the rename.
    static func splitLoadReason(fileName: String, split: GGUFHeader.Split) -> String? {
        guard split.count > 1, parse(fileName: fileName) == nil else { return nil }
        let suffix = String(format: "-%05d-of-%05d.gguf", split.index, split.count)
        let firstSuffix = String(format: "-%05d-of-%05d.gguf", 1, split.count)

        // Shards are concatenated into one file by hand all the time; the
        // header still declares the set, and llama.cpp refuses it.
        if let set = split.setTensors, set > 0, split.fileTensors == set {
            return "this file holds all \(set) tensors of a \(split.count)-shard model, "
                + "but its header still declares split.count=\(split.count). llama.cpp "
                + "cannot load a concatenation of the shards; use the \(split.count) files it "
                + "was split into."
        }
        if split.index == 1, split.fileTensors == 0 {
            return "this is the first shard of a \(split.count)-shard model and holds no "
                + "tensors: a split GGUF's first shard carries the metadata only. llama.cpp "
                + "needs all \(split.count) shard files, and it finds the others from this "
                + "file's name, which no longer ends in '\(firstSuffix)'."
        }
        return "this is shard \(split.index) of \(split.count) of a split model, but its "
            + "name does not end in '\(suffix)'. llama.cpp derives every other shard's name "
            + "from the selected file's name, so it cannot load this copy. Restore the "
            + "original name, or select the first shard of the set."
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
