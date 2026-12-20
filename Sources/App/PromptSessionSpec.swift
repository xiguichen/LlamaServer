import Foundation
import CryptoKit

/// Storage for automatic (per-turn / lifecycle) prompt snapshots.
///
/// Explicitly saved snapshots are always written to disk so they survive a
/// relaunch; this switch only controls the high-frequency automatic copies.
enum PromptSnapshotStorage: String, CaseIterable {
    case disk
    case memory
}

/// Pure rules for identifying the first request of a client conversation and
/// naming a reusable system/skills prefix snapshot by the SHA-256 of its
/// stable head.
enum PromptSessionSpec {

    /// Leading contiguous `system` turns. pi/opencode carry the system prompt,
    /// skills block, and (usually) the tool schema in the first system message;
    /// this is the reusable prefix shared by every request in the session.
    static func leadingSystemMessages(_ messages: [ChatMessage]) -> [ChatMessage] {
        var result: [ChatMessage] = []
        for message in messages {
            guard message.role == "system" else { break }
            result.append(message)
        }
        return result
    }

    /// True when a chat request is the first message of a conversation. pi and
    /// opencode send their system prompt, skills and tool block on this request;
    /// later turns replay assistant/tool messages as well. A request with any
    /// assistant or tool turn is a continuation, not a new session. Requiring
    /// a leading system prompt keeps this from treating every bare completion
    /// request as a new pi/opencode session.
    static func isFirstRequest(_ messages: [ChatMessage]) -> Bool {
        guard !messages.isEmpty else { return false }
        guard !leadingSystemMessages(messages).isEmpty else { return false }
        return !messages.contains { $0.role == "assistant" || $0.role == "tool" }
    }

    /// Stable SHA-256 of a token prefix, as lowercase hex. Token ids are hashed
    /// with a comma separator so the boundary between token values is
    /// unambiguous. Used in metadata/logs and to key the session prefix anchor.
    static func prefixSHA256(tokens: [Int32]) -> String {
        let text = tokens.map(String.init).joined(separator: ",")
        return sha256Hex(Data(text.utf8))
    }

    static func sha256Hex(_ data: Data) -> String {
        SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }

    // MARK: - Session anchor rules

    /// Leading tokens that form the stable anchor key. A client can change
    /// trailing system-prompt text between sessions (e.g. pi adding or removing
    /// an MCP "connecting" note) without changing this head, so the anchor
    /// remains addressable. The saved token array is still verified as an
    /// exact prefix before restore, so a head collision cannot apply a wrong
    /// state.
    static let anchorHeadTokenCount = 1024

    /// Trailing system-prefix tokens left out of the saved anchor. The anchor
    /// then stays a valid prefix when the client shortens the prompt tail by
    /// up to this many tokens, which is the observed failure mode (a 19-token
    /// MCP connection note). This is a robustness margin, not a correctness
    /// boundary; every restore still checks the exact token prefix.
    static let anchorTailTokenCount = 256

    /// Stable head used to name an anchor, so the same system/skills prefix
    /// remains findable when only its tail changed.
    static func anchorHeadSHA(tokens: [Int32]) -> String {
        prefixSHA256(tokens: Array(tokens.prefix(min(tokens.count, anchorHeadTokenCount))))
    }

    /// Number of leading tokens to save for a system prefix of `prefixCount`
    /// tokens. Leave the tail out, but for a short prefix leave at most a
    /// quarter so a usable anchor still exists.
    static func anchorSaveLength(prefixCount: Int) -> Int {
        guard prefixCount > 1 else { return 0 }
        let margin = min(anchorTailTokenCount, max(0, prefixCount / 4))
        return max(1, prefixCount - margin)
    }

    /// True when `anchor` is a non-empty prefix of `requestPrefix`. This is the
    /// exact check used before restoring a session anchor; the head SHA only
    /// narrows the search, it never replaces this comparison.
    static func anchorIsCompatible(anchor: [Int32], requestPrefix: [Int32]) -> Bool {
        guard !anchor.isEmpty, anchor.count <= requestPrefix.count else { return false }
        return anchor.elementsEqual(requestPrefix.prefix(anchor.count))
    }

    /// Cache key stored with the session prefix anchor. It carries the stable
    /// head SHA so a request whose system prompt changed after the head still
    /// finds the anchor, while `anchorIsCompatible` rejects a real mismatch.
    static func anchorCacheKey(configKey: String, headSHA: String) -> String {
        "\(configKey)|anchor|\(headSHA)"
    }
}
