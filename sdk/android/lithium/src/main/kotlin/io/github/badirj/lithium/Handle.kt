package io.github.badirj.lithium

import java.util.concurrent.locks.ReentrantReadWriteLock
import kotlin.concurrent.read
import kotlin.concurrent.write

/** A native handle that is freed once, and only when no call is using it. */
internal class Handle(private var pointer: Long, private val free: (Long) -> Unit) : AutoCloseable {
    private val lock = ReentrantReadWriteLock()

    /** Calls may overlap; the native side orders them where needed. */
    fun <T> use(block: (Long) -> T): T = lock.read {
        check(pointer != 0L) { "This object is closed" }
        block(pointer)
    }

    override fun close() = lock.write {
        if (pointer != 0L) {
            free(pointer)
            pointer = 0L
        }
    }
}
