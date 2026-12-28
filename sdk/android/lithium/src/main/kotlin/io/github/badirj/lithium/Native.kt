package io.github.badirj.lithium

/** Thrown when the engine reports an error. */
class LithiumException(message: String) : RuntimeException(message)

internal fun interface TextSink {
    fun onText(text: String): Boolean
}

internal fun interface ProgressSink {
    fun onProgress(done: Long, total: Long): Boolean
}

/** Functions implemented in crates/lithium-jni. Longs are native handles. */
internal object Native {
    init {
        System.loadLibrary("lithium_jni")
    }

    @JvmStatic external fun engineNew(config: String): Long
    @JvmStatic external fun engineCall(engine: Long, method: String, params: String): String
    @JvmStatic external fun download(engine: Long, model: String, sink: ProgressSink): String
    @JvmStatic external fun engineFree(engine: Long)
    @JvmStatic external fun modelLoad(engine: Long, model: String, request: String): Long
    @JvmStatic external fun modelPlan(model: Long): String
    @JvmStatic external fun modelFree(model: Long)
    @JvmStatic external fun sessionNew(model: Long): Long
    @JvmStatic external fun sessionGenerate(session: Long, input: String, sink: TextSink): String
    @JvmStatic external fun sessionCancel(session: Long)
    @JvmStatic external fun sessionReset(session: Long)
    @JvmStatic external fun sessionSave(session: Long, path: String)
    @JvmStatic external fun sessionRestore(session: Long, path: String)
    @JvmStatic external fun sessionFree(session: Long)
}
