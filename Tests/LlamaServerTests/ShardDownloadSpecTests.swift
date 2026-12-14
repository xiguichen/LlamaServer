import Foundation
import XCTest

/// One URL must pull a whole shard set. Qwen4-35B-A3B has 3 shards and llama.cpp
/// refuses an incomplete set, so a download that stops after the entered file is
/// a model that cannot load.
final class ShardDownloadSpecTests: XCTestCase {

    private func url(_ s: String) -> URL { URL(string: s)! }

    func testShardURLExpandsToEverySibling() {
        let requests = ShardDownloadSpec.requests(
            for: url("https://huggingface.co/Qwen/Qwen4-35B-A3B-GGUF/resolve/main/Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf"))
        XCTAssertEqual(requests.count, 3)
        XCTAssertEqual(requests.map(\.name), [
            "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf",
            "Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf",
            "Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf",
        ])
        XCTAssertEqual(requests.map { $0.shard?.index }, [1, 2, 3])
        XCTAssertEqual(requests[0].url.absoluteString,
                       "https://huggingface.co/Qwen/Qwen4-35B-A3B-GGUF/resolve/main/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf")
        XCTAssertEqual(requests[2].url.absoluteString,
                       "https://huggingface.co/Qwen/Qwen4-35B-A3B-GGUF/resolve/main/Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf")
    }

    func testShardLabelNamesTheSetPosition() {
        let requests = ShardDownloadSpec.requests(
            for: url("https://example.com/model-00001-of-00002.gguf"))
        XCTAssertEqual(ShardDownloadSpec.shardLabel(for: requests[0]), "Shard 1 of 2")
        XCTAssertEqual(ShardDownloadSpec.shardLabel(for: requests[1]), "Shard 2 of 2")
    }

    func testSingleFileStaysSingleRequest() {
        let requests = ShardDownloadSpec.requests(for: url("https://example.com/Qwen3.5-4B-Q4_K_M.gguf"))
        XCTAssertEqual(requests.count, 1)
        XCTAssertEqual(requests[0].name, "Qwen3.5-4B-Q4_K_M.gguf")
        XCTAssertNil(requests[0].shard)
        XCTAssertNil(ShardDownloadSpec.shardLabel(for: requests[0]))
    }

    func testPresentShardsAreSkippedAndOrderIsKept() {
        let requests = ShardDownloadSpec.requests(
            for: url("https://example.com/m-00002-of-00003.gguf"))
        let pending = ShardDownloadSpec.pending(requests, existingNames: ["m-00001-of-00003.gguf"])
        XCTAssertEqual(pending.map(\.name), ["m-00002-of-00003.gguf", "m-00003-of-00003.gguf"])
    }

    func testAllPresentMeansNothingToDownload() {
        let requests = ShardDownloadSpec.requests(
            for: url("https://example.com/m-00001-of-00002.gguf"))
        let pending = ShardDownloadSpec.pending(
            requests, existingNames: ["m-00001-of-00002.gguf", "m-00002-of-00002.gguf"])
        XCTAssertTrue(pending.isEmpty)
    }

    func testProgressCountsFinishedShardsAndTheCurrentOne() {
        XCTAssertEqual(ShardDownloadSpec.progress(completed: 0, total: 3, currentFraction: 0), 0)
        XCTAssertEqual(ShardDownloadSpec.progress(completed: 0, total: 3, currentFraction: 0.5), 1.0 / 6.0, accuracy: 1e-9)
        XCTAssertEqual(ShardDownloadSpec.progress(completed: 1, total: 3, currentFraction: 0.5), 0.5, accuracy: 1e-9)
        XCTAssertEqual(ShardDownloadSpec.progress(completed: 2, total: 3, currentFraction: 1), 1, accuracy: 1e-9)
    }

    func testProgressClampsAndSurvivesEmptySets() {
        XCTAssertEqual(ShardDownloadSpec.progress(completed: 9, total: 3, currentFraction: 2), 1)
        XCTAssertEqual(ShardDownloadSpec.progress(completed: 0, total: 0, currentFraction: 0.5), 0)
    }
}
