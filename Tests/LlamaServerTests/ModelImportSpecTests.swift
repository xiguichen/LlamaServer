import Foundation
import XCTest

/// Path and filename rules for importing without copying the original model.
final class ModelImportSpecTests: XCTestCase {

    func testContainmentRespectsPathBoundaries() {
        XCTAssertTrue(ModelImportSpec.isInside(
            "/App/Documents/models/model.gguf", directory: "/App/Documents/models"))
        XCTAssertTrue(ModelImportSpec.isInside(
            "/App/Documents/models", directory: "/App/Documents/models/"))
        XCTAssertFalse(ModelImportSpec.isInside(
            "/App/Documents/models2/model.gguf", directory: "/App/Documents/models"),
            "a sibling directory sharing a name prefix is not inside the library")
        XCTAssertFalse(ModelImportSpec.isInside(
            "/App/Documents/model.gguf", directory: "/App/Documents/models"))
        XCTAssertTrue(ModelImportSpec.isInside(
            "/App/Documents/models/../models/model.gguf", directory: "/App/Documents/models"))
    }

    func testSourceKindDistinguishesAppContainerFromExternalFiles() {
        XCTAssertEqual(ModelImportSpec.sourceKind(
            sourcePath: "/var/mobile/Containers/Data/Application/ABC/Documents/model.gguf",
            homeDirectory: "/var/mobile/Containers/Data/Application/ABC"),
            .appContainer)
        XCTAssertEqual(ModelImportSpec.sourceKind(
            sourcePath: "/var/mobile/Containers/Shared/AppGroup/XYZ/model.gguf",
            homeDirectory: "/var/mobile/Containers/Data/Application/ABC"),
            .external)
        XCTAssertEqual(ModelImportSpec.sourceKind(
            sourcePath: "/var/mobile/Containers/Data/Application/ABC/Documents/models/model.gguf",
            homeDirectory: "/var/mobile/Containers/Data/Application/ABC/"),
            .appContainer)
    }

    func testRenamedSplitShardGetsCanonicalNameAndNeedsRewrite() {
        let result = ModelImportSpec.canonicalImportName(
            sourceName: "Qwen4-35B-A3B-Q4_K_M (2).gguf",
            splitIndex: 1, splitCount: 3)
        XCTAssertEqual(result.name, "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf")
        XCTAssertTrue(result.rewritten)
    }

    func testCanonicalShardAndSingleFileAreNotRewritten() {
        let canonical = ModelImportSpec.canonicalImportName(
            sourceName: "Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf",
            splitIndex: 2, splitCount: 3)
        XCTAssertEqual(canonical.name, "Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf")
        XCTAssertFalse(canonical.rewritten)

        let single = ModelImportSpec.canonicalImportName(
            sourceName: "Qwen3.5-4B-Q4_K_M.gguf", splitIndex: nil, splitCount: nil)
        XCTAssertEqual(single.name, "Qwen3.5-4B-Q4_K_M.gguf")
        XCTAssertFalse(single.rewritten)

        let notSplit = ModelImportSpec.canonicalImportName(
            sourceName: "Qwen3.5-4B-Q4_K_M.gguf", splitIndex: 1, splitCount: 1)
        XCTAssertFalse(notSplit.rewritten)
    }
}
