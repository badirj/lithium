package io.github.badirj.lithium

import android.content.ComponentCallbacks2
import android.content.Context
import android.content.res.Configuration
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.channels.awaitClose
import kotlinx.coroutines.channels.trySendBlocking
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.callbackFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject
import org.json.JSONTokener

enum class Profile(internal val id: String) {
    AUTO("auto"),
    PERFORMANCE("performance"),
    BALANCED("balanced"),
    BATTERY_SAVER("battery-saver"),
    LOW_MEMORY("low-memory"),
    MAXIMUM_CAPACITY("maximum-capacity"),
}

/** How to load a model. Null leaves the choice to the planner. */
data class LoadOptions(
    val profile: Profile = Profile.AUTO,
    val contextTokens: Int? = null,
    val threads: Int? = null,
    val expertCacheBytes: Long? = null,
) {
    internal fun json() = JSONObject()
        .put("profile", profile.id)
        .putOpt("context", contextTokens)
        .putOpt("threads", threads)
        .putOpt("expert_cache", expertCacheBytes)
        .toString()
}

data class DownloadProgress(val doneBytes: Long, val totalBytes: Long)

/**
 * The entry point. Create one per process; all models share its memory budget.
 *
 * It listens to [ComponentCallbacks2] and gives memory back when Android asks for it: expert caches
 * shrink and idle models are unloaded.
 */
class LithiumEngine private constructor(
    private val app: Context,
    private val handle: Handle,
    private val dispatcher: CoroutineDispatcher,
) : AutoCloseable {
    private val callbacks = object : ComponentCallbacks2 {
        override fun onConfigurationChanged(newConfig: Configuration) = Unit

        @Deprecated("Required by the interface")
        override fun onLowMemory() = relieve("critical")

        override fun onTrimMemory(level: Int) {
            // Newer Android versions only send UI_HIDDEN and BACKGROUND.
            relieve(if (level >= ComponentCallbacks2.TRIM_MEMORY_BACKGROUND) "critical" else "warning")
        }
    }

    init {
        app.registerComponentCallbacks(callbacks)
    }

    private fun relieve(level: String) {
        // Off the main thread: a busy model holds locks for a moment.
        Thread {
            runCatching {
                handle.use { Native.engineCall(it, "engine.relieve_pressure", """{"level":"$level"}""") }
            }
        }.start()
    }

    /** Call an engine method that has no typed wrapper; docs/sdk/c.md lists them. */
    suspend fun call(method: String, params: JSONObject = JSONObject()): Any? =
        withContext(dispatcher) {
            val json = handle.use { Native.engineCall(it, method, params.toString()) }
            JSONTokener(json).nextValue().takeIf { it != JSONObject.NULL }
        }

    suspend fun inspectDevice(): JSONObject = call("device.inspect") as JSONObject

    suspend fun benchmarkDevice(): JSONObject = call("device.benchmark") as JSONObject

    /** Memory budget, process memory and loaded models. */
    suspend fun status(): JSONObject = call("engine.status") as JSONObject

    suspend fun catalog(): JSONArray = call("models.catalog") as JSONArray

    suspend fun installedModels(): JSONArray = call("models.list") as JSONArray

    /** Facts, compatibility and plan. For a model that is not installed, only its header is read. */
    suspend fun inspectModel(model: String): JSONObject =
        call("models.inspect", JSONObject().put("model", model)) as JSONObject

    suspend fun removeModel(model: String) {
        call("models.remove", JSONObject().put("model", model))
    }

    /** Download a catalog alias or `org/repo:quantization`. Cancelling keeps the part for later. */
    fun download(model: String): Flow<DownloadProgress> = callbackFlow {
        launch(dispatcher) {
            val result = runCatching {
                handle.use {
                    Native.download(it, model) { done, total ->
                        trySendBlocking(DownloadProgress(done, total)).isSuccess
                    }
                }
            }
            close(result.exceptionOrNull())
        }
        awaitClose()
    }

    /** Load an installed model id or the path of a GGUF file. */
    suspend fun load(model: String, options: LoadOptions = LoadOptions()): LithiumModel =
        withContext(dispatcher) {
            LithiumModel(handle.use { Native.modelLoad(it, model, options.json()) }, dispatcher)
        }

    override fun close() {
        app.unregisterComponentCallbacks(callbacks)
        handle.close()
    }

    companion object {
        /** @param memoryLimitBytes limit for all models; by default derived from free memory. */
        suspend fun create(
            context: Context,
            memoryLimitBytes: Long? = null,
            dispatcher: CoroutineDispatcher = Dispatchers.IO,
        ): LithiumEngine = withContext(dispatcher) {
            val app = context.applicationContext
            val config = JSONObject()
                .put("home", app.filesDir.resolve("lithium").path)
                .putOpt("memory_limit", memoryLimitBytes)
            LithiumEngine(app, Handle(Native.engineNew(config.toString()), Native::engineFree), dispatcher)
        }
    }
}
