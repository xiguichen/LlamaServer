import Foundation
import XCTest

/// Pure rules for the persistent prompt-state snapshot: deterministic naming,
/// metadata validation, stale cleanup, and mid-prefill checkpoint cadence.
final class PromptSnapshotSpecTests: XCTestCase {

    func testIdentifierIsStableFNV1a64() {
        XCTAssertEqual(PromptSnapshotSpec.identifier(for: ""), "cbf29ce484222325")
        XCTAssertEqual(PromptSnapshotSpec.identifier(for: "a"), "af63dc4c8601ec8c")
        XCTAssertEqual(PromptSnapshotSpec.identifier(for: "foobar"), "85944171f73967e8")
        XCTAssertEqual(PromptSnapshotSpec.identifier(for: "model.gguf|262144|q4_0|true|false|true|true"),
                       PromptSnapshotSpec.identifier(for: "model.gguf|262144|q4_0|true|false|true|true"),
                       "same config key must map to the same file across app launches")
        XCTAssertNotEqual(PromptSnapshotSpec.identifier(for: "a"),
                          PromptSnapshotSpec.identifier(for: "b"))
    }

    func testMetadataRoundTrips() {
        let blob = PromptSnapshotSpec.blobFileName(identifier: "0123456789abcdef", nonce: "abc")
        guard let data = PromptSnapshotSpec.encodeMetadata(cacheKey: "cfg",
                                                           blobFileName: blob,
                                                           blobBytes: 4096,
                                                           tokens: [1, 2, 3, 4]) else {
            return XCTFail("metadata encode failed")
        }
        let decoded = PromptSnapshotSpec.decodeMetadata(data, expectedCacheKey: "cfg")
        XCTAssertEqual(decoded?.blobFileName, blob)
        XCTAssertEqual(decoded?.blobBytes, 4096)
        XCTAssertEqual(decoded?.tokens, [1, 2, 3, 4])
    }

    func testMetadataRejectsWrongKeyCorruptionAndUnsafePaths() {
        let blob = PromptSnapshotSpec.blobFileName(identifier: "0123456789abcdef", nonce: "abc")
        let data = PromptSnapshotSpec.encodeMetadata(cacheKey: "cfg",
                                                     blobFileName: blob,
                                                     blobBytes: 4096,
                                                     tokens: [1, 2, 3])!
        XCTAssertNil(PromptSnapshotSpec.decodeMetadata(data, expectedCacheKey: "other"),
                     "a snapshot for another engine config must not be reused")
        XCTAssertNil(PromptSnapshotSpec.decodeMetadata(Data("not a plist".utf8),
                                                       expectedCacheKey: "cfg"))
        XCTAssertNil(PromptSnapshotSpec.encodeMetadata(cacheKey: "cfg",
                                                       blobFileName: "../escape.bin",
                                                       blobBytes: 1,
                                                       tokens: [1]))
        XCTAssertNil(PromptSnapshotSpec.encodeMetadata(cacheKey: "cfg",
                                                       blobFileName: blob,
                                                       blobBytes: 1,
                                                       tokens: []))
        XCTAssertFalse(PromptSnapshotSpec.isSafeBlobFileName("ps-0123.meta"))
        XCTAssertTrue(PromptSnapshotSpec.isSafeBlobFileName("ps-0123-abc.bin"))
        XCTAssertFalse(PromptSnapshotSpec.isSafeBlobFileName("ps-0123/../x.bin"))
        XCTAssertFalse(PromptSnapshotSpec.isSafeBlobFileName("ps-..bin"))
    }

    func testStaleCleanupRemovesOtherArtifactsOnly() {
        let meta = PromptSnapshotSpec.metadataFileName(identifier: "0123456789abcdef")
        let current = PromptSnapshotSpec.blobFileName(identifier: "0123456789abcdef", nonce: "new")
        let old = PromptSnapshotSpec.blobFileName(identifier: "0123456789abcdef", nonce: "old")
        let other = PromptSnapshotSpec.blobFileName(identifier: "fedcba9876543210", nonce: "x")
        let existing = [meta, current, old, other, "unrelated.bin", "llamaserver.log"]
        let stale = PromptSnapshotSpec.staleArtifactNames(existing: existing,
                                                          keeping: [meta, current])
        XCTAssertEqual(Set(stale), Set([old, other]))
        XCTAssertFalse(stale.contains("unrelated.bin"))
        XCTAssertFalse(stale.contains("llamaserver.log"))
    }

    func testStaleCleanupCanBeScopedToOneCacheKey() {
        let autoID = PromptSnapshotSpec.identifier(for: "cfg")
        let anchorID = PromptSnapshotSpec.identifier(for: "cfg|anchor|sha")
        let autoMeta = PromptSnapshotSpec.metadataFileName(identifier: autoID)
        let autoBlob = PromptSnapshotSpec.blobFileName(identifier: autoID, nonce: "a")
        let anchorMeta = PromptSnapshotSpec.metadataFileName(identifier: anchorID)
        let anchorBlob = PromptSnapshotSpec.blobFileName(identifier: anchorID, nonce: "b")
        let existing = [autoMeta, autoBlob, anchorMeta, anchorBlob]
        let stale = PromptSnapshotSpec.staleArtifactNames(existing: existing,
                                                          keeping: [autoMeta, autoBlob],
                                                          identifier: autoID)
        XCTAssertTrue(stale.isEmpty, "cleaning one cache key must not delete session anchors or manual saves")
        XCTAssertTrue(PromptSnapshotSpec.belongsToIdentifier(autoBlob, identifier: autoID))
        XCTAssertFalse(PromptSnapshotSpec.belongsToIdentifier(anchorBlob, identifier: autoID))
        XCTAssertFalse(PromptSnapshotSpec.belongsToIdentifier("unrelated.bin", identifier: autoID))
    }

    func testMetadataCarriesPrefixSHAAndRawState() {
        let blob = PromptSnapshotSpec.blobFileName(identifier: "0123456789abcdef", nonce: "abc")
        let data = PromptSnapshotSpec.encodeMetadata(cacheKey: "cfg", blobFileName: blob,
                                                     blobBytes: 4096, tokens: [1, 2],
                                                     prefixSHA: "deadbeef", rawState: true)!
        let decoded = PromptSnapshotSpec.decodeMetadata(data, expectedCacheKey: "cfg")
        XCTAssertEqual(decoded?.prefixSHA, "deadbeef")
        XCTAssertEqual(decoded?.rawState, true)
    }

    func testCheckpointCadence() {
        XCTAssertTrue(PromptSnapshotSpec.checkpointDue(decoded: 16384, lastCheckpoint: 0,
                                                       interval: 16384))
        XCTAssertFalse(PromptSnapshotSpec.checkpointDue(decoded: 16383, lastCheckpoint: 0,
                                                        interval: 16384))
        XCTAssertFalse(PromptSnapshotSpec.checkpointDue(decoded: 16384, lastCheckpoint: 16384,
                                                        interval: 16384),
                       "never save twice at the same decoded position")
        XCTAssertFalse(PromptSnapshotSpec.checkpointDue(decoded: 20000, lastCheckpoint: 19000,
                                                        interval: 0))
    }
}
