import Foundation
import XCTest

@testable import Lithium

final class LithiumTests: XCTestCase {
    private func engine() throws -> LithiumEngine {
        let home = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        return try LithiumEngine(home: home, memoryLimit: 1200 << 20)
    }

    func testDevice() async throws {
        let e = try engine()
        let memory = try await e.inspectDevice()["memory"] as? [String: Any]
        XCTAssertGreaterThan(memory?["total"] as? UInt64 ?? 0, 0)
        do {
            _ = try await e.load("missing")
            XCTFail("loaded a missing model")
        } catch let error as LithiumError {
            XCTAssertTrue(error.description.contains("missing"), error.description)
        }
    }

    /// Needs LITHIUM_TEST_MODELS.
    func testGeneration() async throws {
        guard let dir = ProcessInfo.processInfo.environment["LITHIUM_TEST_MODELS"] else {
            throw XCTSkip("no test models")
        }
        let model = try await engine().load("\(dir)/Qwen3-0.6B-Q4_K_M.gguf", profile: .lowMemory, context: 1024)
        let session = try model.newSession()
        var text = ""
        for try await piece in session.generate("Name the capital of France. /no_think", maxTokens: 40, temperature: 0) {
            text += piece
        }
        XCTAssertTrue(text.contains("Paris"), text)
        session.reset()
        for try await _ in session.generate("Count to one thousand.") { break }
    }
}
