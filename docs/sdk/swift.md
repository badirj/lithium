# Swift SDK

**Experimental.** Tested with a real model on macOS in CI. The iOS library builds but has never run.

```sh
cargo build --release -p lithium-ffi
mkdir -p sdk/swift/lib && cp target/release/liblithium.a sdk/swift/lib/
cd sdk/swift && swift test -Xlinker -Llib
```

For iOS, `scripts/build_apple.sh` creates `target/Lithium.xcframework`; add it and the files in
`sdk/swift/Sources/Lithium` to your project.

```swift
let engine = try LithiumEngine()
try await engine.download("qwen3-0.6b")
let model = try await engine.load("qwen3-0.6b", profile: .balanced)
let chat = try model.newSession()
for try await text in chat.generate("Why is the sky blue?") {
    print(text, terminator: "")
}
```

Leaving the loop stops the model. The engine reacts to the system's memory pressure events.

`try chat.save(to: url)` writes the conversation, `try chat.restore(from: url)` continues it after the app was ended.
The file contains the conversation in readable form, so keep it in private storage. It fits only the same model file, KV type and
version of Lithium; otherwise restoring fails and leaves an empty session.
