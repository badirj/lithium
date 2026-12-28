package io.github.badirj.lithium;

import java.nio.file.Files;

/** Usage: java -cp out io.github.badirj.lithium.Smoke LIBRARY [MODEL.gguf] */
public final class Smoke {
    static void check(boolean ok, String what) {
        if (!ok) throw new AssertionError(what);
    }

    static String failure(Runnable r) {
        try {
            r.run();
        } catch (LithiumException e) {
            return e.getMessage();
        }
        throw new AssertionError("expected a LithiumException");
    }

    public static void main(String[] args) throws Exception {
        System.load(args[0]);
        String home = Files.createTempDirectory("lithium").toString().replace('\\', '/');
        long engine = Native.engineNew("{\"home\": \"" + home + "\", \"memory_limit\": 1258291200}");
        check(Native.engineCall(engine, "device.inspect", "").contains("hardware"), "inspect");
        check(failure(() -> Native.engineNew("{\"nope\": 1}")).contains("nope"), "bad config");
        check(failure(() -> Native.engineCall(0, "models.list", "")).contains("closed"), "closed");
        if (args.length > 1) {
            long model = Native.modelLoad(engine, args[1].replace('\\', '/'), "{\"context\": 1024}");
            check(Native.modelPlan(model).contains("reasons"), "plan");
            long session = Native.sessionNew(model);
            Native.modelFree(model);
            Native.engineFree(engine);
            String input = "{\"message\": \"Name the capital of France. /no_think\","
                + " \"options\": {\"max_tokens\": 40, \"sampling\": {\"temperature\": 0}}}";
            StringBuilder text = new StringBuilder();
            String result = Native.sessionGenerate(session, input, t -> {
                text.append(t);
                return true;
            });
            check(text.toString().contains("Paris"), text.toString());
            check(result.contains("\"finish\":\"stop\""), result);
            Native.sessionSave(session, home + "/chat.session");
            Native.sessionReset(session);
            Native.sessionRestore(session, home + "/chat.session");
            check(failure(() -> Native.sessionRestore(session, home + "/none")).contains("saved"), "none");
            Native.sessionReset(session);
            check(Native.sessionGenerate(session, input, t -> false).contains("cancelled"), "stop");
            Native.sessionReset(session);
            try {
                Native.sessionGenerate(session, input, t -> {
                    throw new IllegalStateException("mine");
                });
                throw new AssertionError("the callback's exception was lost");
            } catch (IllegalStateException e) {
                check("mine".equals(e.getMessage()), "own exception");
            }
            Native.sessionFree(session);
        } else {
            Native.engineFree(engine);
        }
        System.out.println("JNI smoke test passed" + (args.length > 1 ? " with a model" : ""));
    }
}
