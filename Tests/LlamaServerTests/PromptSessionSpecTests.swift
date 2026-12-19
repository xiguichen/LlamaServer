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
        let key = PromptSessionSpec.anchorCacheKey(configKey: "model|ctx", prefixSHA: sha)
        XCTAssertTrue(key.hasPrefix("model|ctx|anchor|"))
        XCTAssertNotEqual(key,
                          PromptSessionSpec.anchorCacheKey(configKey: "model|ctx",
                                                           prefixSHA: "other"))
    }
}
