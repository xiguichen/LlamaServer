import Foundation

/// Online choice of the MTP draft depth for each speculative round.
///
/// A deeper draft only pays when its extra accepted tokens outweigh the extra
/// round cost. On a streamed MoE that cost is mostly flash reads: a verify
/// batch of `depth + 1` rows selects more distinct experts per layer, so a
/// round's wall time grows with the depth while acceptance of the deeper links
/// flattens (measured on device: depth 2 is +1.6–4.8% vs depth 1 at ≤14k
/// prompt tokens and −2.5% at 21k, `docs/PERFORMANCE.md`). The fixed depth
/// cannot be right for both, so this picks the depth that maximises the
/// expected tokens per second from what it measures:
///
///     E[tokens | k] = 1 + Σ_{i<k} Π_{j≤i} p_j      TPS(k) = E[tokens | k] / T(k)
///
/// where `p_j` is the acceptance of draft `j` given that drafts `0..<j` were
/// accepted and `T(k)` is the measured round wall time at depth `k`, both
/// exponentially weighted so they follow the context length and content.
/// Adapted from MobiInfer-Android PR #146 (I/O-aware adaptive draft length).
///
/// It is lossless: only the number of drafted tokens changes; the target still
/// verifies every token. Pure (no clocks, no llama API), see
/// `MtpDepthControllerTests`.
struct MtpDepthController {

    /// Rounds each depth gets before the controller exploits its estimates.
    static let warmupRounds = 3
    /// One round of the non-chosen depth every this many rounds, so a depth
    /// that is not running keeps a fresh cost and acceptance estimate (the
    /// deepest link's acceptance is only observed while that depth runs).
    static let exploreEvery = 16
    /// The other depth must beat the current one by this fraction to switch.
    static let hysteresis = 0.03
    static let wallAlpha = 0.25
    static let acceptAlpha = 0.1
    /// Acceptance prior before a position has been observed.
    static let acceptPrior = 0.5

    let maxDepth: Int

    /// EWMA of the round wall time in seconds, index `depth - 1`.
    private(set) var wall: [Double?]
    /// EWMA of the conditional acceptance of draft position `i`.
    private(set) var accept: [Double?]
    /// Rounds recorded per depth, index `depth - 1`.
    private(set) var rounds: [Int]
    private(set) var current: Int
    private var sinceExplore = 0

    init(maxDepth: Int) {
        self.maxDepth = max(1, maxDepth)
        wall = Array(repeating: nil, count: self.maxDepth)
        accept = Array(repeating: nil, count: self.maxDepth)
        rounds = Array(repeating: 0, count: self.maxDepth)
        current = self.maxDepth
    }

    /// Expected emitted tokens of a round at `depth` (the verified real token
    /// plus the accepted drafts).
    func expectedTokens(depth: Int) -> Double {
        let k = min(max(1, depth), maxDepth)
        var survive = 1.0
        var total = 1.0
        for i in 0..<k {
            survive *= accept[i] ?? Self.acceptPrior
            total += survive
        }
        return total
    }

    /// Expected tokens per second at `depth`, nil until that depth has a cost.
    func throughput(depth: Int) -> Double? {
        let k = min(max(1, depth), maxDepth)
        guard let t = wall[k - 1], t > 0 else { return nil }
        return expectedTokens(depth: k) / t
    }

    /// The depth for the next round.
    mutating func choose() -> Int {
        guard maxDepth > 1 else { return 1 }
        // Warm up the least-sampled depth first (deeper first on a tie).
        if let cold = (1...maxDepth).reversed().min(by: { rounds[$0 - 1] < rounds[$1 - 1] }),
           rounds[cold - 1] < Self.warmupRounds {
            return cold
        }
        sinceExplore += 1
        if sinceExplore >= Self.exploreEvery {
            sinceExplore = 0
            // Refresh the depth that has gone longest without a round: the
            // depth after the current one, wrapping around.
            return current % maxDepth + 1
        }
        var best = current
        var bestTps = throughput(depth: current) ?? 0
        for k in 1...maxDepth where k != current {
            if let tps = throughput(depth: k), tps > bestTps * (1 + Self.hysteresis) {
                best = k
                bestTps = tps
            }
        }
        current = best
        return best
    }

    /// Records one verified round run at `depth`: `proposed` drafts were
    /// verified (a chain may stop early on eog or a failed draft decode) and
    /// the first `accepted` of them matched the target. Fallback rounds with no
    /// draft are not recorded.
    mutating func record(depth: Int, proposed: Int, accepted: Int, wallSeconds: Double) {
        guard depth >= 1, depth <= maxDepth, proposed >= 1, wallSeconds.isFinite, wallSeconds > 0 else { return }
        let i = depth - 1
        rounds[i] += 1
        wall[i] = wall[i].map { $0 + Self.wallAlpha * (wallSeconds - $0) } ?? wallSeconds
        let reached = min(max(0, accepted), proposed)
        for pos in 0..<min(proposed, maxDepth) {
            let hit = pos < reached ? 1.0 : 0.0
            accept[pos] = accept[pos].map { $0 + Self.acceptAlpha * (hit - $0) } ?? hit
            if hit == 0 { break }
        }
    }

    /// e.g. `d1 12 rd 180.2ms 9.44t/s, d2 46 rd 240.1ms 9.04t/s; accept 0.72/0.61; current 1`.
    func summary() -> String {
        var parts: [String] = []
        for k in 1...maxDepth {
            let ms = wall[k - 1].map { String(format: "%.1fms", $0 * 1000) } ?? "-"
            let tps = throughput(depth: k).map { String(format: "%.2ft/s", $0) } ?? "-"
            parts.append("d\(k) \(rounds[k - 1]) rd \(ms) \(tps)")
        }
        let acc = accept.map { $0.map { String(format: "%.2f", $0) } ?? "-" }.joined(separator: "/")
        return parts.joined(separator: ", ") + "; accept \(acc); current \(current)"
    }
}
