import XCTest

final class MtpDepthControllerTests: XCTestCase {

    /// Runs the warmup: each round records the given wall/acceptance for the
    /// depth the controller asked for.
    private func warm(_ c: inout MtpDepthController,
                      d1: (wall: Double, accepted: Int),
                      d2: (wall: Double, accepted: Int)) {
        for _ in 0..<(2 * MtpDepthController.warmupRounds) {
            let d = c.choose()
            let r = d == 1 ? d1 : d2
            c.record(depth: d, proposed: d, accepted: r.accepted, wallSeconds: r.wall)
        }
        XCTAssertEqual(c.rounds, [MtpDepthController.warmupRounds, MtpDepthController.warmupRounds])
    }

    func testSingleDepthAlwaysOne() {
        var c = MtpDepthController(maxDepth: 1)
        XCTAssertEqual(c.choose(), 1)
        c.record(depth: 1, proposed: 1, accepted: 1, wallSeconds: 0.2)
        XCTAssertEqual(c.choose(), 1)
    }

    func testWarmupSamplesTheDeeperDepthFirst() {
        var c = MtpDepthController(maxDepth: 2)
        XCTAssertEqual(c.choose(), 2)
        c.record(depth: 2, proposed: 2, accepted: 1, wallSeconds: 0.24)
        // Fewer rounds at depth 1 now, so it is warmed next.
        XCTAssertEqual(c.choose(), 1)
    }

    func testPrefersDepthOneWhenTheSecondDraftIsRejected() {
        // Same expected tokens (2) at both depths, depth 2 costs more.
        var c = MtpDepthController(maxDepth: 2)
        warm(&c, d1: (0.19, 1), d2: (0.24, 1))
        XCTAssertEqual(c.accept[1], 0)
        XCTAssertEqual(c.choose(), 1)
    }

    func testPrefersDepthTwoWhenTheSecondDraftIsAccepted() {
        // Depth 2: 3 tokens / 240 ms = 12.5 t/s; depth 1: 2 / 190 ms = 10.5 t/s.
        var c = MtpDepthController(maxDepth: 2)
        warm(&c, d1: (0.19, 1), d2: (0.24, 2))
        XCTAssertEqual(c.choose(), 2)
    }

    func testHysteresisKeepsTheCurrentDepthOnANearTie() {
        // Depth 1 is 1.3% faster (2 / 158 ms vs 3 / 240 ms): below the switch margin.
        var c = MtpDepthController(maxDepth: 2)
        warm(&c, d1: (0.158, 1), d2: (0.24, 2))
        XCTAssertEqual(c.choose(), 2)
    }

    func testExploresTheOtherDepthPeriodically() {
        var c = MtpDepthController(maxDepth: 2)
        warm(&c, d1: (0.19, 1), d2: (0.24, 1))
        var picks: [Int] = []
        for _ in 0..<MtpDepthController.exploreEvery {
            let d = c.choose()
            picks.append(d)
            c.record(depth: d, proposed: d, accepted: 1, wallSeconds: d == 1 ? 0.19 : 0.24)
        }
        XCTAssertEqual(picks.filter { $0 == 2 }.count, 1)
        XCTAssertEqual(picks.filter { $0 == 1 }.count, MtpDepthController.exploreEvery - 1)
    }

    func testSwitchesBackWhenTheDeepLinkStartsBeingAccepted() {
        var c = MtpDepthController(maxDepth: 2)
        warm(&c, d1: (0.19, 1), d2: (0.24, 1))
        XCTAssertEqual(c.choose(), 1)
        // Content turns predictable: the explored depth-2 rounds accept both drafts.
        for _ in 0..<(12 * MtpDepthController.exploreEvery) {
            let d = c.choose()
            c.record(depth: d, proposed: d, accepted: d, wallSeconds: d == 1 ? 0.19 : 0.24)
        }
        XCTAssertEqual(c.current, 2)
    }

    func testAcceptanceStopsAtTheFirstRejection() {
        var c = MtpDepthController(maxDepth: 2)
        c.record(depth: 2, proposed: 2, accepted: 0, wallSeconds: 0.24)
        XCTAssertEqual(c.accept[0], 0)
        XCTAssertNil(c.accept[1])
    }

    func testExpectedTokensChainsTheAcceptance() {
        var c = MtpDepthController(maxDepth: 2)
        c.record(depth: 2, proposed: 2, accepted: 2, wallSeconds: 0.24)
        XCTAssertEqual(c.expectedTokens(depth: 1), 2, accuracy: 1e-9)
        XCTAssertEqual(c.expectedTokens(depth: 2), 3, accuracy: 1e-9)
        XCTAssertEqual(c.throughput(depth: 2)!, 12.5, accuracy: 1e-9)
        XCTAssertNil(c.throughput(depth: 1))
    }

    func testInvalidRecordsAreIgnored() {
        var c = MtpDepthController(maxDepth: 2)
        c.record(depth: 0, proposed: 1, accepted: 1, wallSeconds: 0.2)
        c.record(depth: 3, proposed: 1, accepted: 1, wallSeconds: 0.2)
        c.record(depth: 1, proposed: 0, accepted: 0, wallSeconds: 0.2)
        c.record(depth: 1, proposed: 1, accepted: 1, wallSeconds: -1)
        c.record(depth: 1, proposed: 1, accepted: 1, wallSeconds: .nan)
        XCTAssertEqual(c.rounds, [0, 0])
    }

    func testSummaryNamesBothDepths() {
        var c = MtpDepthController(maxDepth: 2)
        c.record(depth: 2, proposed: 2, accepted: 1, wallSeconds: 0.24)
        XCTAssertEqual(c.summary(), "d1 0 rd - -, d2 1 rd 240.0ms 8.33t/s; accept 1.00/0.00; current 2")
    }
}
