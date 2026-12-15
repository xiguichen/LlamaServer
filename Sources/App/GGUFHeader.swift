import Foundation

/// The split keys of a GGUF header.
///
/// A split model stores `split.no` (0-based shard number), `split.count` (files
/// in the set) and `split.tensors.count` (tensors across the set) in the key/
/// value block that precedes the tensor data. Reading them is how the app can
/// tell "this is shard 1 of 3" from a single file before handing anything to
/// llama.cpp — Qwen4-35B-A3B's first shard is metadata only, 10.9 MB of a
/// 33.4 GB set, so on its own it looks like a small model.
///
/// The scan is bounded (`maxScanBytes`) and stops at the tensor-data offset: a
/// non-split model's tokenizer block can be tens of megabytes and its split keys
/// (when present at all) come before it.
enum GGUFHeader {
    struct Split: Equatable {
        /// 1-based shard number, the `00002` in `...-00002-of-00003.gguf`.
        let index: Int
        /// Number of files in the set.
        let count: Int
        /// Tensors stored in *this* file. The first shard of a split GGUF holds
        /// none.
        let fileTensors: Int
        /// `split.tensors.count`: tensors across the whole set, when present.
        let setTensors: Int?
    }

    /// GGUF metadata value types (`gguf_type`), as far as the walk needs them.
    private enum ValueType: UInt32 {
        case u8 = 0, i8 = 1, u16 = 2, i16 = 3, u32 = 4, i32 = 5
        case f32 = 6, bool = 7, string = 8, array = 9, u64 = 10, i64 = 11, f64 = 12

        /// Bytes for a fixed-width scalar; nil for a string or an array.
        var fixedSize: Int? {
            switch self {
            case .u8, .i8, .bool:       return 1
            case .u16, .i16:            return 2
            case .u32, .i32, .f32:      return 4
            case .u64, .i64, .f64:      return 8
            case .string, .array:       return nil
            }
        }
    }

    private enum ReadError: Error {
        case eof
        case limit
        case unsupported
    }

    private static let magic: [UInt8] = Array("GGUF".utf8)

    /// Cap on bytes read from the file. A full Qwen4 header — tokenizer block
    /// first, the split keys appended after it — is ~11 MB; the walk stops at
    /// the last split key or at the end of the key/value block, so this only
    /// bounds pathological files. Past it the answer is "not a split member".
    static let maxScanBytes = 32 << 20

    /// Split metadata of the GGUF at `path`, or nil when the file is not a
    /// readable GGUF or does not declare a multi-file set.
    static func split(path: String) -> Split? {
        guard let handle = FileHandle(forReadingAtPath: path) else { return nil }
        defer { try? handle.close() }
        var source = Source(handle: handle)
        return try? parse(&source)
    }

    /// Parse a header that is already in memory. Used by the tests.
    static func split(data: Data) -> Split? {
        var source = Source(data: data)
        return try? parse(&source)
    }

    // MARK: - Parsing

    private static func parse(_ source: inout Source) throws -> Split? {
        guard try source.read(4) == magic else { return nil }
        let version = littleEndian(try source.read(4))
        // v2 and v3 share the header layout; v1 used 32-bit counts.
        guard version == 2 || version == 3 else { return nil }
        guard let fileTensors = nonNegative(try source.read(8)),
              let kvCount = nonNegative(try source.read(8)) else { return nil }

        var index: Int?
        var count: Int?
        var setTensors: Int?

        for _ in 0..<kvCount {
            guard let keyLength = nonNegative(try source.read(8)),
                  keyLength <= 1 << 16 else { return nil }
            let key = String(decoding: try source.read(keyLength), as: UTF8.self)
            guard let type = ValueType(rawValue: UInt32(truncatingIfNeeded: littleEndian(try source.read(4)))) else {
                throw ReadError.unsupported
            }

            if let value = try source.integer(type) {
                switch key {
                // Stored 0-based by gguf-split; the file name is 1-based.
                case "split.no":            index = Int(value) + 1
                case "split.count":         count = Int(value)
                case "split.tensors.count": setTensors = Int(value)
                default: break
                }
            } else {
                try source.skipValue(type)
            }

            if index != nil, count != nil, setTensors != nil { break }
        }

        guard let index, let count, count > 1, index >= 1, index <= count,
              fileTensors >= 0 else { return nil }
        return Split(index: index, count: count, fileTensors: fileTensors,
                     setTensors: setTensors)
    }

    private static func nonNegative(_ bytes: [UInt8]) -> Int? {
        let value = littleEndian(bytes)
        guard value <= UInt64(Int.max) else { return nil }
        return Int(value)
    }

    private static func littleEndian(_ bytes: [UInt8]) -> UInt64 {
        var value: UInt64 = 0
        for (offset, byte) in bytes.enumerated() {
            value |= UInt64(byte) << (8 * offset)
        }
        return value
    }

    /// Bounded reader over the first bytes of a GGUF. Never reads past
    /// `maxScanBytes` unless the caller asks for a single larger `read`, which
    /// the parser does not.
    private struct Source {
        private let handle: FileHandle?
        private let data: Data?
        private var buffer: [UInt8] = []
        private var position = 0
        private var consumed = 0
        private let limit: Int

        init(handle: FileHandle, limit: Int = GGUFHeader.maxScanBytes) {
            self.handle = handle
            self.data = nil
            self.limit = limit
        }

        init(data: Data, limit: Int = GGUFHeader.maxScanBytes) {
            self.handle = nil
            self.data = data
            self.limit = limit
        }

        mutating func read(_ count: Int) throws -> [UInt8] {
            guard count >= 0, count <= limit else { throw ReadError.limit }
            while buffer.count - position < count {
                let missing = count - (buffer.count - position)
                let chunk = try nextBytes(min(max(4096, missing), limit - consumed))
                if position > 0 {
                    buffer.removeFirst(position)
                    position = 0
                }
                buffer.append(contentsOf: chunk)
            }
            let result = Array(buffer[position..<(position + count)])
            position += count
            return result
        }

        mutating func skip(_ count: Int) throws {
            guard count >= 0 else { throw ReadError.limit }
            var remaining = count
            let buffered = buffer.count - position
            let take = min(remaining, buffered)
            position += take
            remaining -= take
            while remaining > 0 {
                let chunk = try nextBytes(min(remaining, 1 << 20))
                remaining -= chunk.count
            }
        }

        /// Reads an integer-typed value, or returns nil without consuming
        /// anything when the type is not an integer (the caller must skip it).
        mutating func integer(_ type: ValueType) throws -> Int64? {
            switch type {
            case .u8:  return Int64(try read(1)[0])
            case .i8:  return Int64(Int8(bitPattern: try read(1)[0]))
            case .u16: return Int64(UInt16(truncatingIfNeeded: GGUFHeader.littleEndian(try read(2))))
            case .i16: return Int64(Int16(bitPattern: UInt16(truncatingIfNeeded: GGUFHeader.littleEndian(try read(2)))))
            case .u32: return Int64(UInt32(truncatingIfNeeded: GGUFHeader.littleEndian(try read(4))))
            case .i32: return Int64(Int32(bitPattern: UInt32(truncatingIfNeeded: GGUFHeader.littleEndian(try read(4)))))
            case .u64: return Int64(bitPattern: GGUFHeader.littleEndian(try read(8)))
            case .i64: return Int64(bitPattern: GGUFHeader.littleEndian(try read(8)))
            default:   return nil
            }
        }

        mutating func skipValue(_ type: ValueType) throws {
            switch type {
            case .u8, .i8, .bool:    try skip(1)
            case .u16, .i16:         try skip(2)
            case .u32, .i32, .f32:   try skip(4)
            case .u64, .i64, .f64:   try skip(8)
            case .string:
                let length = GGUFHeader.littleEndian(try read(8))
                guard length <= UInt64(limit) else { throw ReadError.limit }
                try skip(Int(length))
            case .array:
                guard let element = ValueType(rawValue: UInt32(truncatingIfNeeded: GGUFHeader.littleEndian(try read(4)))) else {
                    throw ReadError.unsupported
                }
                let count = GGUFHeader.littleEndian(try read(8))
                if let stride = element.fixedSize {
                    guard count <= UInt64(limit / stride) else { throw ReadError.limit }
                    try skip(stride * Int(count))
                } else {
                    guard count <= UInt64(limit) else { throw ReadError.limit }
                    for _ in 0..<Int(count) {
                        try skipValue(element)
                    }
                }
            }
        }

        private mutating func nextBytes(_ count: Int) throws -> [UInt8] {
            guard count > 0 else { throw ReadError.eof }
            let chunk: Data
            if let handle {
                chunk = handle.readData(ofLength: count)
            } else if let data {
                guard position < data.count else { throw ReadError.eof }
                // `data` is only used by the tests and is fully in memory, so
                // the whole remainder is handed over once.
                chunk = data.subdata(in: position..<data.count)
            } else {
                throw ReadError.eof
            }
            guard !chunk.isEmpty else { throw ReadError.eof }
            consumed += chunk.count
            guard consumed <= limit else { throw ReadError.limit }
            return [UInt8](chunk)
        }
    }
}
