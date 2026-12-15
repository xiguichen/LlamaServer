import XCTest

final class GGUFHeaderTests: XCTestCase {

    // MARK: - Header builder

    private func le(_ value: UInt64, _ width: Int = 8) -> [UInt8] {
        (0..<width).map { UInt8(truncatingIfNeeded: value >> (8 * $0)) }
    }

    private func string(_ value: String) -> [UInt8] {
        le(UInt64(value.utf8.count)) + Array(value.utf8)
    }

    /// A GGUF header with the given key/value block, no tensor data.
    private func header(version: UInt32 = 3,
                        tensors: UInt64 = 0,
                        kv: [(String, UInt32, [UInt8])]) -> Data {
        var bytes = Array("GGUF".utf8)
        bytes += le(UInt64(version), 4)
        bytes += le(tensors)
        bytes += le(UInt64(kv.count))
        for (key, type, value) in kv {
            bytes += string(key)
            bytes += le(UInt64(type), 4)
            bytes += value
        }
        return Data(bytes)
    }

    private func u16(_ value: UInt16) -> [UInt8] { le(UInt64(value), 2) }
    private func i32(_ value: Int32) -> [UInt8] { le(UInt64(bitPattern: Int64(value)), 4) }

    // MARK: - Split metadata

    func testReadsTheSplitKeysOfAShard() {
        let data = header(kv: [
            ("split.no", 2, u16(0)),
            ("split.count", 2, u16(3)),
            ("split.tensors.count", 5, i32(882)),
        ])
        let split = GGUFHeader.split(data: data)
        XCTAssertEqual(split, GGUFHeader.Split(index: 1, count: 3,
                                               fileTensors: 0, setTensors: 882))
    }

    func testReadsALaterShardAndItsTensorCount() {
        let data = header(tensors: 118, kv: [
            ("split.no", 2, u16(1)),
            ("split.count", 2, u16(3)),
            ("split.tensors.count", 5, i32(882)),
        ])
        let split = GGUFHeader.split(data: data)
        XCTAssertEqual(split, GGUFHeader.Split(index: 2, count: 3,
                                               fileTensors: 118, setTensors: 882))
    }

    /// The split keys sit after ordinary metadata in some files; the walk has
    /// to step over strings and arrays to reach them.
    func testSkipsOrdinaryMetadataBeforeTheSplitKeys() {
        let array = le(4, 4) + le(2) + le(1, 4) + le(2, 4)   // array<u32> of 2
        let data = header(tensors: 764, kv: [
            ("general.architecture", 8, string("qwen4exp")),
            ("tokenizer.ggml.tokens", 9, array),
            ("general.alignment", 4, le(32, 4)),
            ("split.no", 2, u16(2)),
            ("split.count", 2, u16(3)),
            ("split.tensors.count", 5, i32(882)),
        ])
        XCTAssertEqual(GGUFHeader.split(data: data),
                       GGUFHeader.Split(index: 3, count: 3,
                                        fileTensors: 764, setTensors: 882))
    }

    func testAnUnsplitFileHasNoSplitMetadata() {
        let data = header(kv: [("general.architecture", 8, string("llama"))])
        XCTAssertNil(GGUFHeader.split(data: data))
    }

    func testRejectsNonGgufBytes() {
        XCTAssertNil(GGUFHeader.split(data: Data(Array("NOPE".utf8) + [0, 0, 0, 0])))
        XCTAssertNil(GGUFHeader.split(data: Data()))
    }

    /// A truncated header must not be read as a valid split set.
    func testRejectsATruncatedHeader() {
        var data = header(kv: [("split.no", 2, u16(0))])
        data.removeLast(10)
        XCTAssertNil(GGUFHeader.split(data: data))
    }
}
