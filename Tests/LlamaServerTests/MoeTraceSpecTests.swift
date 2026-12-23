import Foundation
import XCTest

/// Each target-context creation writes its own trace; the replay script
/// concatenates them in sorted-name order, so names must sort by creation.
final class MoeTraceSpecTests: XCTestCase {

    func testNamesSortInCreationOrderPastNineFiles() {
        let names = (0..<12).map { MoeTraceSpec.fileName(session: "20261223-080000", index: $0) }
        XCTAssertEqual(names.sorted(), names)
        XCTAssertEqual(names[10], "moe-trace-20261223-080000-0010.mct")
    }

    func testSessionStampIsUtcAndSortable() {
        let date = Date(timeIntervalSince1970: 1_798_012_800) // 2026-12-23T08:00:00Z
        XCTAssertEqual(MoeTraceSpec.session(for: date), "20261223-080000")
    }
}
