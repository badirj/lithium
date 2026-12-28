import CLithium
import Foundation

/// An error reported by the engine.
public struct LithiumError: Error, CustomStringConvertible {
    public let description: String

    static func last() -> LithiumError {
        LithiumError(description: String(cString: lithium_last_error()))
    }
}

public enum Profile: String, Sendable {
    case auto, performance, balanced
    case batterySaver = "battery-saver"
    case lowMemory = "low-memory"
    case maximumCapacity = "maximum-capacity"
}

/// Take ownership of a JSON string returned by the C ABI.
private func take(_ p: UnsafeMutablePointer<CChar>?) throws -> Any {
    guard let p else { throw LithiumError.last() }
    defer { lithium_string_free(p) }
    let data = Data(bytes: p, count: strlen(p))
    return try JSONSerialization.jsonObject(with: data, options: .fragmentsAllowed)
}

private func encode(_ object: [String: Any]) throws -> String {
    String(decoding: try JSONSerialization.data(withJSONObject: object), as: UTF8.self)
}

/// Run a blocking call away from Swift's cooperative threads.
private func background<T>(_ body: @escaping () throws -> T) async throws -> T {
    try await withCheckedThrowingContinuation { c in
        DispatchQueue.global(qos: .userInitiated).async { c.resume(with: Result(catching: body)) }
    }
}

/// The entry point. Create one per process; all models share its memory budget.
public final class LithiumEngine: @unchecked Sendable {
    let handle: OpaquePointer
    private var pressure: DispatchSourceMemoryPressure?

    /// - Parameters:
    ///   - home: directory for models and profiles. Defaults to Application Support.
    ///   - memoryLimit: bytes for all models. By default derived from free memory.
    public init(home: URL? = nil, memoryLimit: UInt64? = nil) throws {
        let home = try home ?? FileManager.default
            .url(for: .applicationSupportDirectory, in: .userDomainMask, appropriateFor: nil, create: true)
            .appendingPathComponent("lithium")
        var config: [String: Any] = ["home": home.path]
        config["memory_limit"] = memoryLimit
        guard let h = lithium_engine_new(try encode(config)) else { throw LithiumError.last() }
        handle = h
        // Give memory back when the system asks: expert caches shrink, idle models are unloaded.
        let source = DispatchSource.makeMemoryPressureSource(eventMask: [.warning, .critical], queue: .global())
        source.setEventHandler { [weak self, weak source] in
            guard let self, let source else { return }
            let level = source.data.contains(.critical) ? "critical" : "warning"
            _ = try? self.callBlocking("engine.relieve_pressure", ["level": level])
        }
        source.activate()
        pressure = source
    }

    deinit {
        pressure?.cancel()
        lithium_engine_free(handle)
    }

    private func callBlocking(_ method: String, _ params: [String: Any]) throws -> Any {
        try take(lithium_engine_call(handle, method, encode(params)))
    }

    /// Call an engine method; docs/sdk/c.md lists them.
    public func call(_ method: String, _ params: [String: Any] = [:]) async throws -> Any {
        try await background { try self.callBlocking(method, params) }
    }

    public func inspectDevice() async throws -> [String: Any] {
        try await call("device.inspect") as? [String: Any] ?? [:]
    }

    /// Download a catalog alias or `org/repo:quantization`. Return false from `progress` to stop; a
    /// later call resumes.
    public func download(_ model: String, progress: @escaping (UInt64, UInt64) -> Bool = { _, _ in true }) async throws {
        final class Box { let f: (UInt64, UInt64) -> Bool; init(_ f: @escaping (UInt64, UInt64) -> Bool) { self.f = f } }
        try await background {
            let box = Box(progress)
            try withExtendedLifetime(box) {
                _ = try take(lithium_model_download(self.handle, model, { done, total, user in
                    Unmanaged<Box>.fromOpaque(user!).takeUnretainedValue().f(done, total)
                }, Unmanaged.passUnretained(box).toOpaque()))
            }
        }
    }

    /// Load an installed model id or the path of a GGUF file.
    public func load(_ model: String, profile: Profile = .auto, context: Int? = nil) async throws -> LithiumModel {
        try await background {
            var request: [String: Any] = ["profile": profile.rawValue]
            request["context"] = context
            guard let h = lithium_model_load(self.handle, model, try encode(request)) else { throw LithiumError.last() }
            return LithiumModel(handle: h)
        }
    }
}

public final class LithiumModel: @unchecked Sendable {
    let handle: OpaquePointer

    init(handle: OpaquePointer) { self.handle = handle }
    deinit { lithium_model_free(handle) }

    /// The chosen configuration and the reasons for it.
    public func plan() throws -> [String: Any] {
        try take(lithium_model_plan(handle)) as? [String: Any] ?? [:]
    }

    /// Start a conversation with its own context.
    public func newSession() throws -> LithiumSession {
        guard let h = lithium_session_new(handle) else { throw LithiumError.last() }
        return LithiumSession(handle: h)
    }
}

/// A conversation. One generation runs at a time.
public final class LithiumSession: @unchecked Sendable {
    let handle: OpaquePointer

    init(handle: OpaquePointer) { self.handle = handle }
    deinit { lithium_session_free(handle) }

    /// Answer the next user message. Ending the iteration early stops the model.
    public func generate(_ message: String, maxTokens: Int = 1024, temperature: Double = 0.7) -> AsyncThrowingStream<String, Error> {
        AsyncThrowingStream { continuation in
            final class Box { let c: AsyncThrowingStream<String, Error>.Continuation; init(_ c: AsyncThrowingStream<String, Error>.Continuation) { self.c = c } }
            continuation.onTermination = { reason in
                if case .cancelled = reason { self.cancel() }
            }
            DispatchQueue.global(qos: .userInitiated).async {
                do {
                    let input = try encode([
                        "message": message,
                        "options": ["max_tokens": maxTokens, "sampling": ["temperature": temperature]],
                    ])
                    let box = Box(continuation)
                    try withExtendedLifetime(box) {
                        _ = try take(lithium_session_generate(self.handle, input, { text, user in
                            let box = Unmanaged<Box>.fromOpaque(user!).takeUnretainedValue()
                            if case .terminated = box.c.yield(String(cString: text!)) { return false }
                            return true
                        }, Unmanaged.passUnretained(box).toOpaque()))
                    }
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
        }
    }

    /// Stop the running generation, also while it still reads the prompt.
    public func cancel() { _ = lithium_session_cancel(handle) }

    /// Forget the conversation.
    public func reset() { _ = lithium_session_reset(handle) }

    /// Write the conversation to a file, for example when the app goes to the background, so that
    /// `restore` can continue it after the app was ended. The file contains the conversation in readable
    /// form.
    public func save(to file: URL) throws {
        guard lithium_session_save(handle, file.path) == 0 else { throw LithiumError.last() }
    }

    /// Continue a conversation from a file without reading it again. Needs the same model, settings and
    /// version of Lithium, and otherwise throws; the session is then empty.
    public func restore(from file: URL) throws {
        guard lithium_session_restore(handle, file.path) == 0 else { throw LithiumError.last() }
    }
}
