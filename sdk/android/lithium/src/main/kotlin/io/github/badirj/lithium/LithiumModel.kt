package io.github.badirj.lithium

import java.io.File
import java.util.concurrent.atomic.AtomicBoolean
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.channels.awaitClose
import kotlinx.coroutines.channels.trySendBlocking
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.callbackFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.json.JSONObject

/** A loaded model. Close it when it is no longer needed; its sessions stay valid. */
class LithiumModel internal constructor(
    pointer: Long,
    private val dispatcher: CoroutineDispatcher,
) : AutoCloseable {
    private val handle = Handle(pointer, Native::modelFree)

    /** The chosen configuration and the reasons for it. */
    val plan: JSONObject = JSONObject(handle.use(Native::modelPlan))

    /** Start a conversation with its own context. */
    suspend fun newSession(): LithiumSession = withContext(dispatcher) {
        LithiumSession(handle.use(Native::sessionNew), dispatcher)
    }

    override fun close() = handle.close()
}

data class GenerationOptions(
    val maxTokens: Int = 1024,
    /** 0 always picks the most likely token. */
    val temperature: Double = 0.7,
    val seed: Int? = null,
    val stop: List<String> = emptyList(),
) {
    internal fun json(): JSONObject = JSONObject()
        .put("max_tokens", maxTokens)
        .put("stop", org.json.JSONArray(stop))
        .put("sampling", JSONObject().put("temperature", temperature).putOpt("seed", seed))
}

sealed interface GenerationEvent {
    data class Text(val text: String) : GenerationEvent

    /** Always the last event. [result] has `text`, `finish` and `stats`. */
    data class Done(val result: JSONObject) : GenerationEvent
}

/** A conversation. One generation runs at a time. */
class LithiumSession internal constructor(
    pointer: Long,
    private val dispatcher: CoroutineDispatcher,
) : AutoCloseable {
    private val handle = Handle(pointer, Native::sessionFree)

    /** Answer the next user message. Cancelling the collector stops the model. */
    fun generate(
        message: String,
        options: GenerationOptions = GenerationOptions(),
    ): Flow<GenerationEvent> = callbackFlow {
        val input = JSONObject().put("message", message).put("options", options.json())
        val stopped = AtomicBoolean(false)
        launch(dispatcher) {
            val result = runCatching {
                val json = handle.use {
                    Native.sessionGenerate(it, input.toString()) { text ->
                        !stopped.get() && trySendBlocking(GenerationEvent.Text(text)).isSuccess
                    }
                }
                trySendBlocking(GenerationEvent.Done(JSONObject(json)))
            }
            close(result.exceptionOrNull())
        }
        awaitClose {
            stopped.set(true)
            this@LithiumSession.cancel()
        }
    }

    /** Stop the running generation, also while it still reads the prompt. */
    fun cancel() {
        runCatching { handle.use(Native::sessionCancel) }
    }

    /** Forget the conversation. */
    suspend fun reset() = withContext(dispatcher) { handle.use(Native::sessionReset) }

    /**
     * Write the conversation to [file], for example in `onStop`, so that [restore] can continue it after
     * the app was killed. The file contains the conversation in readable form: use `noBackupFilesDir`.
     */
    suspend fun save(file: File) = withContext(dispatcher) {
        handle.use { Native.sessionSave(it, file.path) }
    }

    /**
     * Continue a conversation from [file] without reading it again. Needs the same model, settings and
     * version of Lithium, and otherwise throws; the session is then empty.
     */
    suspend fun restore(file: File) = withContext(dispatcher) {
        handle.use { Native.sessionRestore(it, file.path) }
    }

    /** Stops a running generation and waits for it. */
    override fun close() {
        cancel()
        handle.close()
    }
}
