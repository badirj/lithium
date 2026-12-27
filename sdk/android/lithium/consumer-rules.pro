# Called from native code by name.
-keep class io.github.badirj.lithium.Native { *; }
-keep class io.github.badirj.lithium.LithiumException { <init>(java.lang.String); }
-keep interface io.github.badirj.lithium.TextSink { *; }
-keep interface io.github.badirj.lithium.ProgressSink { *; }
-keepclassmembers class * implements io.github.badirj.lithium.TextSink { boolean onText(java.lang.String); }
-keepclassmembers class * implements io.github.badirj.lithium.ProgressSink { boolean onProgress(long, long); }
