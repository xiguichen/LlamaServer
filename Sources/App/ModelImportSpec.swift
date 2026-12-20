import Foundation

/// Pure path/name rules for importing a model without duplicating it on the
/// phone.
///
/// Files already inside this app's sandbox (for example a model dropped into
/// `On My iPhone -> LlamaServer`) are owned by us and can be moved into
/// `Documents/models` with a same-volume rename. Files outside the sandbox
/// belong to another provider or app: importing them links the original path
/// with a security-scoped bookmark instead of copying multi-GB bytes.
enum ModelImportSpec {

    enum Source: Equatable {
        /// Inside this app's container: move/rename into `Documents/models`.
        case appContainer
        /// Outside the app container: reference the original via bookmark.
        case external
    }

    /// `NSString.standardizingPath` resolves `.`/`..` and a leading `~`; trim
    /// trailing slashes so `/a/b/` and `/a/b` are the same directory.
    static func normalizedPath(_ path: String) -> String {
        var result = (path as NSString).standardizingPath
        while result.count > 1 && result.hasSuffix("/") {
            result.removeLast()
        }
        return result
    }

    /// True only for the directory itself or a descendant, never a sibling
    /// sharing a name prefix (`.../models2` is not inside `.../models`).
    static func isInside(_ path: String, directory: String) -> Bool {
        let p = normalizedPath(path)
        let d = normalizedPath(directory)
        return p == d || p.hasPrefix(d + "/")
    }

    static func sourceKind(sourcePath: String, homeDirectory: String) -> Source {
        isInside(sourcePath, directory: homeDirectory) ? .appContainer : .external
    }

    /// The name to store in `Documents/models`. llama.cpp derives split sibling
    /// names from the selected file's name, so a non-canonical split shard must
    /// be stored as `<base>-0000N-of-0000M.gguf`. `rewritten` tells the caller
    /// an external original cannot be linked under its current name and must
    /// fall back to a canonical copy.
    static func canonicalImportName(sourceName: String,
                                    splitIndex: Int?,
                                    splitCount: Int?) -> (name: String, rewritten: Bool) {
        guard let index = splitIndex, let count = splitCount, count > 1,
              GGUFShardSpec.parse(fileName: sourceName) == nil else {
            return (sourceName, false)
        }
        let canonical = GGUFShardSpec.canonicalName(
            base: GGUFShardSpec.baseName(from: sourceName), index: index, count: count)
        return (canonical, canonical.caseInsensitiveCompare(sourceName) != .orderedSame)
    }
}
