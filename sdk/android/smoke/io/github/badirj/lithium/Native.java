package io.github.badirj.lithium;

/** The declarations of Native.kt in Java, so that the JNI layer can be tested without Android. */
final class Native {
    static native long engineNew(String config);
    static native String engineCall(long engine, String method, String params);
    static native void engineFree(long engine);
    static native long modelLoad(long engine, String model, String request);
    static native String modelPlan(long model);
    static native void modelFree(long model);
    static native long sessionNew(long model);
    static native String sessionGenerate(long session, String input, TextSink sink);
    static native void sessionCancel(long session);
    static native void sessionReset(long session);
    static native void sessionSave(long session, String path);
    static native void sessionRestore(long session, String path);
    static native void sessionFree(long session);

    interface TextSink {
        boolean onText(String text);
    }

    private Native() {}
}
