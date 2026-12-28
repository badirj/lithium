# Dart SDK for Flutter

**Experimental.** Tested with a real model on Linux in CI. There is no Flutter plugin that bundles the
native library yet: add `liblithium.so` from a release to `android/app/src/main/jniLibs/arm64-v8a/`.
The iOS setup has not been tried.

```yaml
dependencies:
  lithium_runtime:
    git: { url: https://github.com/badirj/lithium, path: sdk/flutter, ref: v0.2.0 }
```

```dart
final engine = LithiumEngine();
await engine.initialize(home: (await getApplicationSupportDirectory()).path);
await for (final p in engine.downloadModel('qwen3-0.6b')) {
  print('${p.doneBytes} of ${p.totalBytes}');
}
final model = await engine.load('qwen3-0.6b', profile: LithiumProfile.balanced);
final chat = await model.newSession();
await for (final text in chat.generateStream(prompt: 'Why is the sky blue?')) {
  stdout.write(text);
}
```

Native calls run in helper isolates. Cancelling the subscription stops the model. Forward
`didHaveMemoryPressure` to `engine.relieveMemoryPressure()`.

`await chat.save(path)` writes the conversation, for example when the app is paused, and `await chat.restore(path)` continues it after a
restart.
The file contains the conversation in readable form, so keep it in private storage. It fits only the same model file, KV type and
version of Lithium; otherwise restoring fails and leaves an empty session.
