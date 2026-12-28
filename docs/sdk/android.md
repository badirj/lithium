# Kotlin SDK for Android

**Experimental.** CI builds the AAR and tests its JNI layer with a real model on a desktop JVM. It
has not run on a phone.

Take `lithium-*-android.aar` from a release, or build it (needs the NDK):

```sh
export ANDROID_NDK_HOME=/path/to/ndk
scripts/build_android.sh aarch64
cd sdk/android && gradle :lithium:assembleRelease
```

```kotlin
val engine = LithiumEngine.create(context)
engine.download("qwen3-0.6b").collect { showProgress(it.doneBytes, it.totalBytes) }
val model = engine.load("qwen3-0.6b", LoadOptions(profile = Profile.BALANCED))
val chat = model.newSession()
chat.generate("Why is the sky blue?").collect { event ->
    if (event is GenerationEvent.Text) append(event.text)
}
```

Cancelling the coroutine stops the model. The engine listens to `onTrimMemory`. Requirements: API
level 28 and an ARMv8.2 CPU with dot-product instructions (most phones since 2018); the engine
refuses to start on others.

Android ends applications in the background. Save the conversation in `onStop` and continue it later:

```kotlin
val file = File(context.noBackupFilesDir, "chat.session")
chat.save(file)
// after a restart
val chat = model.newSession()
if (file.exists()) runCatching { chat.restore(file) }
```

The file contains the conversation in readable form, so keep it in private storage. It fits only the same model file, KV type and
version of Lithium; otherwise restoring fails and leaves an empty session.

## Test on a phone

Enable USB debugging, connect the phone, and check that `adb devices` lists it. With
`lithium-*-aarch64-linux-android.tar.gz` from a release:

```sh
adb shell mkdir -p /data/local/tmp/lithium
adb push lithium qwen3.gguf /data/local/tmp/lithium/
adb shell
cd /data/local/tmp/lithium && chmod +x lithium && export LITHIUM_HOME=$PWD/home
./lithium device inspect
./lithium device benchmark --file qwen3.gguf
./lithium --json bench qwen3.gguf --sustained 300 -o bench.json
```

`--sustained` shows how the speed falls as the phone heats up. Please attach `bench.json` to a
[benchmark issue](https://github.com/badirj/lithium/issues/new/choose).
