import Foundation
import XCTest

final class PromptSessionSpecTests: XCTestCase {

    func testFirstRequestIsDetectedWithoutAssistantOrToolTurns() {
        let first = [
            ChatMessage(role: "system", content: "system + skills + tools"),
            ChatMessage(role: "user", content: "hello")
        ]
        XCTAssertTrue(PromptSessionSpec.isFirstRequest(first))

        let continuation = first + [
            ChatMessage(role: "assistant", content: "hi"),
            ChatMessage(role: "user", content: "next")
        ]
        XCTAssertFalse(PromptSessionSpec.isFirstRequest(continuation))

        let toolContinuation = first + [
            ChatMessage(role: "tool", content: "result")
        ]
        XCTAssertFalse(PromptSessionSpec.isFirstRequest(toolContinuation))
        XCTAssertFalse(PromptSessionSpec.isFirstRequest([]))
        XCTAssertFalse(PromptSessionSpec.isFirstRequest([
            ChatMessage(role: "user", content: "bare request")
        ]), "a request without a system prefix is not a pi/opencode first message")
    }

    func testLeadingSystemMessagesStopAtFirstNonSystemTurn() {
        let messages = [
            ChatMessage(role: "system", content: "system"),
            ChatMessage(role: "system", content: "skills"),
            ChatMessage(role: "user", content: "hello"),
            ChatMessage(role: "system", content: "later system is not prefix")
        ]
        let leading = PromptSessionSpec.leadingSystemMessages(messages)
        XCTAssertEqual(leading.map { $0.content?.textValue ?? "" }, ["system", "skills"])
    }

    func testPrefixSHAIsStableAndBoundarySensitive() {
        let a = PromptSessionSpec.prefixSHA256(tokens: [1, 2, 3])
        let b = PromptSessionSpec.prefixSHA256(tokens: [1, 2, 3])
        let c = PromptSessionSpec.prefixSHA256(tokens: [1, 23])
        XCTAssertEqual(a, b)
        XCTAssertNotEqual(a, c)
        XCTAssertEqual(a.count, 64)
        XCTAssertEqual(PromptSessionSpec.sha256Hex(Data("".utf8)),
                       "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855")
    }

    func testAnchorKeyIncludesSHAAndConfig() {
        let sha = PromptSessionSpec.prefixSHA256(tokens: [7, 8])
        let key = PromptSessionSpec.anchorCacheKey(configKey: "model|ctx", headSHA: sha)
        XCTAssertTrue(key.hasPrefix("model|ctx|anchor|"))
        XCTAssertNotEqual(key,
                          PromptSessionSpec.anchorCacheKey(configKey: "model|ctx",
                                                           headSHA: "other"))
    }

    func testAnchorHeadIgnoresTailChanges() {
        let stable = Array(0..<2_000).map { Int32($0) }
        var changedTail = stable
        changedTail[1_950] = 99_999
        XCTAssertEqual(PromptSessionSpec.anchorHeadSHA(tokens: stable),
                       PromptSessionSpec.anchorHeadSHA(tokens: changedTail))
        XCTAssertNotEqual(PromptSessionSpec.prefixSHA256(tokens: stable),
                          PromptSessionSpec.prefixSHA256(tokens: changedTail))
    }

    func testAnchorHeadDetectsChangesInsideTheHead() {
        let stable = Array(0..<2_000).map { Int32($0) }
        var changedHead = stable
        changedHead[10] = 99_999
        XCTAssertNotEqual(PromptSessionSpec.anchorHeadSHA(tokens: stable),
                          PromptSessionSpec.anchorHeadSHA(tokens: changedHead))
    }

    func testAnchorSaveLengthLeavesATailMargin() {
        XCTAssertEqual(PromptSessionSpec.anchorSaveLength(prefixCount: 7_213), 6_957)
        XCTAssertEqual(PromptSessionSpec.anchorSaveLength(prefixCount: 7_194), 6_938)
        XCTAssertEqual(PromptSessionSpec.anchorSaveLength(prefixCount: 1), 0)
        XCTAssertEqual(PromptSessionSpec.anchorSaveLength(prefixCount: 100), 75)
    }

    func testAnchorCompatibilityRequiresAnExactPrefix() {
        let anchor = Array(0..<6_957).map { Int32($0) }
        var prompt = Array(0..<7_194).map { Int32($0) }
        XCTAssertTrue(PromptSessionSpec.anchorIsCompatible(anchor: anchor,
                                                           requestPrefix: prompt))
        prompt[6_900] = 99_999
        XCTAssertFalse(PromptSessionSpec.anchorIsCompatible(anchor: anchor,
                                                            requestPrefix: prompt))
        XCTAssertFalse(PromptSessionSpec.anchorIsCompatible(anchor: anchor,
                                                            requestPrefix: Array(prompt.prefix(6_000))))
    }

    func testObservedMCPConnectionNoteChangeStillHitsTheAnchor() {
        // Device 2026-12-20: two pi sessions had 7,213 and 7,194 system-prefix
        // tokens; only the trailing codemode MCP note differed. The saved
        // anchor (7,213 - 256) must remain a valid prefix of the second one.
        let first = Array(0..<7_213).map { Int32($0) }
        var second = Array(0..<7_194).map { Int32($0) }
        for i in 7_190..<7_194 { second[i] = Int32(i + 10_000) }

        let anchorLen = PromptSessionSpec.anchorSaveLength(prefixCount: first.count)
        XCTAssertEqual(anchorLen, 6_957)
        XCTAssertEqual(PromptSessionSpec.anchorHeadSHA(tokens: first),
                       PromptSessionSpec.anchorHeadSHA(tokens: second))
        XCTAssertTrue(PromptSessionSpec.anchorIsCompatible(
            anchor: Array(first.prefix(anchorLen)), requestPrefix: second))
    }
}
