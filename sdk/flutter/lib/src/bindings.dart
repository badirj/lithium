import 'dart:convert';
import 'dart:ffi';
import 'dart:io';

import 'package:ffi/ffi.dart';

typedef TextCallbackC = Bool Function(Pointer<Utf8> text, Pointer<Void> user);
typedef ProgressCallbackC = Bool Function(
    Uint64 done, Uint64 total, Pointer<Void> user);

/// Functions of crates/lithium-ffi/include/lithium.h. Handles are passed between isolates as
/// addresses, so everything here takes plain integers.
class Bindings {
  Bindings(DynamicLibrary lib)
      : lastError = lib.lookupFunction<Pointer<Utf8> Function(),
            Pointer<Utf8> Function()>('lithium_last_error'),
        stringFree = lib.lookupFunction<Void Function(Pointer<Utf8>),
            void Function(Pointer<Utf8>)>('lithium_string_free'),
        engineNew = lib.lookupFunction<Pointer<Void> Function(Pointer<Utf8>),
            Pointer<Void> Function(Pointer<Utf8>)>('lithium_engine_new'),
        engineFree = lib.lookupFunction<Void Function(Pointer<Void>),
            void Function(Pointer<Void>)>('lithium_engine_free'),
        engineCall = lib.lookupFunction<
            Pointer<Utf8> Function(Pointer<Void>, Pointer<Utf8>, Pointer<Utf8>),
            Pointer<Utf8> Function(Pointer<Void>, Pointer<Utf8>,
                Pointer<Utf8>)>('lithium_engine_call'),
        modelDownload = lib.lookupFunction<
            Pointer<Utf8> Function(Pointer<Void>, Pointer<Utf8>,
                Pointer<NativeFunction<ProgressCallbackC>>, Pointer<Void>),
            Pointer<Utf8> Function(
                Pointer<Void>,
                Pointer<Utf8>,
                Pointer<NativeFunction<ProgressCallbackC>>,
                Pointer<Void>)>('lithium_model_download'),
        modelLoad = lib.lookupFunction<
            Pointer<Void> Function(Pointer<Void>, Pointer<Utf8>, Pointer<Utf8>),
            Pointer<Void> Function(Pointer<Void>, Pointer<Utf8>,
                Pointer<Utf8>)>('lithium_model_load'),
        modelPlan = lib.lookupFunction<Pointer<Utf8> Function(Pointer<Void>),
            Pointer<Utf8> Function(Pointer<Void>)>('lithium_model_plan'),
        modelFree =
            lib.lookupFunction<Void Function(Pointer<Void>), void Function(Pointer<Void>)>(
                'lithium_model_free'),
        sessionNew = lib.lookupFunction<Pointer<Void> Function(Pointer<Void>),
            Pointer<Void> Function(Pointer<Void>)>('lithium_session_new'),
        sessionGenerate = lib.lookupFunction<
            Pointer<Utf8> Function(Pointer<Void>, Pointer<Utf8>,
                Pointer<NativeFunction<TextCallbackC>>, Pointer<Void>),
            Pointer<Utf8> Function(
                Pointer<Void>,
                Pointer<Utf8>,
                Pointer<NativeFunction<TextCallbackC>>,
                Pointer<Void>)>('lithium_session_generate'),
        sessionCancel =
            lib.lookupFunction<Int Function(Pointer<Void>), int Function(Pointer<Void>)>(
                'lithium_session_cancel'),
        sessionReset =
            lib.lookupFunction<Int Function(Pointer<Void>), int Function(Pointer<Void>)>(
                'lithium_session_reset'),
        sessionSave = lib.lookupFunction<Int Function(Pointer<Void>, Pointer<Utf8>),
            int Function(Pointer<Void>, Pointer<Utf8>)>('lithium_session_save'),
        sessionRestore = lib.lookupFunction<Int Function(Pointer<Void>, Pointer<Utf8>),
            int Function(Pointer<Void>, Pointer<Utf8>)>('lithium_session_restore'),
        sessionFree =
            lib.lookupFunction<Void Function(Pointer<Void>), void Function(Pointer<Void>)>(
                'lithium_session_free');

  /// Open the library at [path], or the one bundled with the application.
  factory Bindings.open(String? path) {
    if (path != null) return Bindings(DynamicLibrary.open(path));
    if (Platform.isIOS) return Bindings(DynamicLibrary.process());
    if (Platform.isMacOS) return Bindings(DynamicLibrary.open('liblithium.dylib'));
    if (Platform.isWindows) return Bindings(DynamicLibrary.open('lithium.dll'));
    return Bindings(DynamicLibrary.open('liblithium.so'));
  }

  final Pointer<Utf8> Function() lastError;
  final void Function(Pointer<Utf8>) stringFree;
  final Pointer<Void> Function(Pointer<Utf8>) engineNew;
  final void Function(Pointer<Void>) engineFree;
  final Pointer<Utf8> Function(Pointer<Void>, Pointer<Utf8>, Pointer<Utf8>)
      engineCall;
  final Pointer<Utf8> Function(Pointer<Void>, Pointer<Utf8>,
      Pointer<NativeFunction<ProgressCallbackC>>, Pointer<Void>) modelDownload;
  final Pointer<Void> Function(Pointer<Void>, Pointer<Utf8>, Pointer<Utf8>)
      modelLoad;
  final Pointer<Utf8> Function(Pointer<Void>) modelPlan;
  final void Function(Pointer<Void>) modelFree;
  final Pointer<Void> Function(Pointer<Void>) sessionNew;
  final Pointer<Utf8> Function(Pointer<Void>, Pointer<Utf8>,
      Pointer<NativeFunction<TextCallbackC>>, Pointer<Void>) sessionGenerate;
  final int Function(Pointer<Void>) sessionCancel;
  final int Function(Pointer<Void>) sessionReset;
  final int Function(Pointer<Void>, Pointer<Utf8>) sessionSave;
  final int Function(Pointer<Void>, Pointer<Utf8>) sessionRestore;
  final void Function(Pointer<Void>) sessionFree;

  String error() => lastError().toDartString();

  /// Decode an owned JSON result and free it.
  Object? take(Pointer<Utf8> p) {
    if (p == nullptr) throw LithiumException(error());
    try {
      return jsonDecode(p.toDartString());
    } finally {
      stringFree(p);
    }
  }

  int takeHandle(Pointer<Void> p) {
    if (p == nullptr) throw LithiumException(error());
    return p.address;
  }
}

/// An error reported by the engine.
class LithiumException implements Exception {
  LithiumException(this.message);
  final String message;
  @override
  String toString() => 'LithiumException: $message';
}
