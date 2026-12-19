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
/// naming a reusable system/skills prefix snapshot by its SHA-256.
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

    /// Cache key stored with the session prefix anchor. It carries the system
    /// prefix SHA so a request with a different system prompt/skills block
    /// cannot accidentally restore the old anchor.
    static func anchorCacheKey(configKey: String, prefixSHA: String) -> String {
        "\(configKey)|anchor|\(prefixSHA)"
    }
}
