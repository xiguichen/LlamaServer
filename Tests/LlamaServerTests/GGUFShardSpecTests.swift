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

    func testCanonicalNameUsesTheShardIndex() {
        XCTAssertEqual(
            GGUFShardSpec.canonicalName(base: "Qwen4", index: 2, count: 3),
            "Qwen4-00002-of-00003.gguf")
    }

    /// Files renames and the picker's duplicate marker must not split one model
    /// into three bases — llama.cpp pairs the shards by their common name.
    func testBaseNameDropsSuffixesAndDuplicateMarkers() {
        XCTAssertEqual(GGUFShardSpec.baseName(from: "Qwen4-35b-a3b.gguf"), "Qwen4-35b-a3b")
        XCTAssertEqual(GGUFShardSpec.baseName(from: "Qwen4-35b-a3b (2).gguf"), "Qwen4-35b-a3b")
        XCTAssertEqual(GGUFShardSpec.baseName(from: "Qwen4-35b-a3b (12).GGUF"), "Qwen4-35b-a3b")
        XCTAssertEqual(
            GGUFShardSpec.baseName(from: "Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf"),
            "Qwen4-35B-A3B-Q4_K_M")
        XCTAssertEqual(GGUFShardSpec.baseName(from: ".gguf"), "model")
    }

    /// A renamed shard cannot be loaded: llama.cpp builds the sibling names from
    /// the selected file's name.
    func testRenamedShardExplainsWhatIsMissing() {
        let first = GGUFHeader.Split(index: 1, count: 3, fileTensors: 0, setTensors: 882)
        let reason = GGUFShardSpec.splitLoadReason(
            fileName: "Qwen4-35b-a3b.gguf", split: first)
        XCTAssertNotNil(reason)
        XCTAssertTrue(reason?.contains("first shard of a 3-shard model") == true)
        XCTAssertTrue(reason?.contains("-00001-of-00003.gguf") == true)

        let later = GGUFHeader.Split(index: 3, count: 3, fileTensors: 764, setTensors: 882)
        XCTAssertTrue(GGUFShardSpec.splitLoadReason(fileName: "Qwen4.gguf", split: later)?
            .contains("shard 3 of 3") == true)

        let concatenated = GGUFHeader.Split(index: 1, count: 3, fileTensors: 882, setTensors: 882)
        XCTAssertTrue(GGUFShardSpec.splitLoadReason(fileName: "Qwen4.gguf", split: concatenated)?
            .contains("concatenation") == true)
    }

    func testCanonicalShardNeedsNoExplanation() {
        let split = GGUFHeader.Split(index: 2, count: 3, fileTensors: 118, setTensors: 882)
        XCTAssertNil(GGUFShardSpec.splitLoadReason(
            fileName: "Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf", split: split))
        // A single-file GGUF has no set to explain.
        XCTAssertNil(GGUFShardSpec.splitLoadReason(
            fileName: "model.gguf",
            split: GGUFHeader.Split(index: 1, count: 1, fileTensors: 10, setTensors: nil)))
    }
}
