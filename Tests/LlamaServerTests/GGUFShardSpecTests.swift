import XCTest

final class GGUFShardSpecTests: XCTestCase {
    func testParsesAHuggingFaceShardName() {
        let shard = GGUFShardSpec.parse(fileName: "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf")
        XCTAssertEqual(shard, GGUFShardSpec.Shard(
            prefix: "Qwen4-35B-A3B-Q4_K_M", index: 1, count: 3))
    }

    func testReconstructsEveryShardName() {
        let shard = GGUFShardSpec.parse(fileName: "m-00002-of-00003.gguf")!
        XCTAssertEqual(GGUFShardSpec.shardNames(shard),
                       ["m-00001-of-00003.gguf",
                        "m-00002-of-00003.gguf",
                        "m-00003-of-00003.gguf"])
    }

    func testRejectsNamesThatAreNotSplitGgufs() {
        XCTAssertNil(GGUFShardSpec.parse(fileName: "model.gguf"))
        XCTAssertNil(GGUFShardSpec.parse(fileName: "model-00001.gguf"))
        XCTAssertNil(GGUFShardSpec.parse(fileName: "model-00001-of-00003.gguf.part"))
        // Out-of-range or malformed indices must not be treated as a set.
        XCTAssertNil(GGUFShardSpec.parse(fileName: "model-00004-of-00003.gguf"))
        XCTAssertNil(GGUFShardSpec.parse(fileName: "model-00000-of-00003.gguf"))
    }

    func testCaseInsensitiveSuffix() {
        XCTAssertEqual(GGUFShardSpec.parse(fileName: "M-00001-OF-00002.GGUF")?.count, 2)
    }

    /// llama.cpp only starts a split model from `split.no == 0`; selecting
    /// shard 2/3 in the library must still hand it shard 1.
    func testLaterShardResolvesToTheFirstShard() {
        XCTAssertEqual(
            GGUFShardSpec.loadPath(for: "/models/Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf"),
            "/models/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf")
        XCTAssertEqual(
            GGUFShardSpec.loadPath(for: "/models/Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf"),
            "/models/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf")
    }

    func testFirstShardAndUnshardedFilesAreUnchanged() {
        XCTAssertEqual(
            GGUFShardSpec.loadPath(for: "/models/m-00001-of-00003.gguf"),
            "/models/m-00001-of-00003.gguf")
        XCTAssertEqual(
            GGUFShardSpec.loadPath(for: "/models/model.gguf"),
            "/models/model.gguf")
    }

    /// A set missing its first shard still resolves to shard 1, so the loader's
    /// error names the file to download instead of blaming the split index.
    func testMissingFirstShardStillResolvesToShardOne() {
        XCTAssertEqual(
            GGUFShardSpec.loadPath(for: "/models/m-00002-of-00003.gguf"),
            "/models/m-00001-of-00003.gguf")
    }
}
