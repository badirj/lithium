import 'dart:async';
import 'dart:convert';
import 'dart:ffi';
import 'dart:isolate';

import 'package:ffi/ffi.dart';

import 'bindings.dart';

export 'bindings.dart' show LithiumException;

enum LithiumProfile {
  auto('auto'),
  performance('performance'),
  balanced('balanced'),
  batterySaver('battery-saver'),
  lowMemory('low-memory'),
  maximumCapacity('maximum-capacity');

  const LithiumProfile(this.id);
  final String id;
}

class DownloadProgress {
  const DownloadProgress(this.doneBytes, this.totalBytes);
  final int doneBytes;
  final int totalBytes;
}

Pointer<Void> _pointer(int address) => Pointer<Void>.fromAddress(address);

/// The entry point. Create one per process; all models share its memory budget.
///
/// Native calls block, so they run in helper isolates and never stall the user interface.
class LithiumEngine {
  /// [libraryPath] is only needed when the native library is not bundled with the application.
  LithiumEngine({this.libraryPath}) : _native = Bindings.open(libraryPath);

  final String? libraryPath;
  final Bindings _native;
  int _handle = 0;

  int get _open => _handle != 0
      ? _handle
      : throw StateError('Call initialize() first, and nothing after dispose()');

  /// [home] is the directory for models and profiles. Mobile applications must pass one of their
  /// own directories. [memoryLimit] is in bytes; by default it follows from free memory.
  Future<void> initialize({String? home, int? memoryLimit}) async {
    if (_handle != 0) return;
    final config = jsonEncode({
      if (home != null) 'home': home,
      if (memoryLimit != null) 'memory_limit': memoryLimit,
    });
    final path = libraryPath;
    _handle = await Isolate.run(() => using((arena) {
          final n = Bindings.open(path);
          return n.takeHandle(n.engineNew(config.toNativeUtf8(allocator: arena)));
        }));
  }

  /// Call an engine method; docs/sdk/c.md lists them.
  Future<Object?> call(String method, [Map<String, Object?> params = const {}]) {
    final (path, engine, json) = (libraryPath, _open, jsonEncode(params));
    return Isolate.run(() => using((arena) {
          final n = Bindings.open(path);
          return n.take(n.engineCall(
              _pointer(engine),
              method.toNativeUtf8(allocator: arena),
              json.toNativeUtf8(allocator: arena)));
        }));
  }

  Future<Map<String, Object?>> inspectDevice() async =>
      (await call('device.inspect'))! as Map<String, Object?>;

  /// Memory budget, process memory and loaded models.
  Future<Map<String, Object?>> status() async =>
      (await call('engine.status'))! as Map<String, Object?>;

  Future<List<Object?>> catalog() async =>
      (await call('models.catalog'))! as List<Object?>;

  Future<List<Object?>> installedModels() async =>
      (await call('models.list'))! as List<Object?>;

  /// Give memory back. Call it from `didHaveMemoryPressure` in a Flutter `WidgetsBindingObserver`.
  Future<void> relieveMemoryPressure({bool critical = true}) => call(
      'engine.relieve_pressure', {'level': critical ? 'critical' : 'warning'});

  /// Download a catalog alias or `org/repo:quantization`. Cancelling the subscription stops the
  /// download; a later call resumes it.
  Stream<DownloadProgress> downloadModel(String model) {
    final (path, engine) = (libraryPath, _open);
    return _stream<DownloadProgress>(_downloadWork(path, engine, model));
  }

  /// Load an installed model id or the path of a GGUF file.
  Future<LithiumModel> load(
    String model, {
    LithiumProfile profile = LithiumProfile.auto,
    int? contextTokens,
  }) async {
    final request = jsonEncode({
      'profile': profile.id,
      if (contextTokens != null) 'context': contextTokens,
    });
    final (path, engine) = (libraryPath, _open);
    final handle = await Isolate.run(() => using((arena) {
          final n = Bindings.open(path);
          return n.takeHandle(n.modelLoad(
              _pointer(engine),
              model.toNativeUtf8(allocator: arena),
              request.toNativeUtf8(allocator: arena)));
        }));
    return LithiumModel._(_native, libraryPath, handle);
  }

  /// Release the engine. Loaded models stay valid until they are disposed.
  void dispose() {
    if (_handle != 0) _native.engineFree(_pointer(_handle));
    _handle = 0;
  }
}

class LithiumModel {
  LithiumModel._(this._native, this._path, this._handle);

  final Bindings _native;
  final String? _path;
  int _handle;

  int get _open =>
      _handle != 0 ? _handle : throw StateError('The model is disposed');

  /// The chosen configuration and the reasons for it.
  Map<String, Object?> get plan =>
      _native.take(_native.modelPlan(_pointer(_open)))! as Map<String, Object?>;

  /// Start a conversation with its own context.
  Future<LithiumSession> newSession() async {
    final (path, model) = (_path, _open);
    final handle = await Isolate.run(() {
      final n = Bindings.open(path);
      return n.takeHandle(n.sessionNew(_pointer(model)));
    });
    return LithiumSession._(_native, path, handle);
  }

  /// Release the model. Its sessions stay valid.
  void dispose() {
    if (_handle != 0) _native.modelFree(_pointer(_handle));
    _handle = 0;
  }
}

/// A conversation. One generation runs at a time.
class LithiumSession {
  LithiumSession._(this._native, this._path, this._handle);

  final Bindings _native;
  final String? _path;
  int _handle;
  Future<void> _running = Future.value();

  /// `text`, `finish` and `stats` of the last complete generation.
  Map<String, Object?>? lastResult;

  int get _open =>
      _handle != 0 ? _handle : throw StateError('The session is disposed');

  /// Answer the next user message. Cancelling the subscription stops the model.
  Stream<String> generateStream({
    required String prompt,
    int maxTokens = 1024,
    double temperature = 0.7,
    int? seed,
  }) {
    final input = jsonEncode({
      'message': prompt,
      'options': {
        'max_tokens': maxTokens,
        'sampling': {
          'temperature': temperature,
          if (seed != null) 'seed': seed,
        },
      },
    });
    final (path, session) = (_path, _open);
    final done = Completer<void>();
    _running = done.future;
    return _stream<String>(
      _generateWork(path, session, input),
      onResult: (r) => lastResult = r,
      onCancel: cancel,
      onExit: done.complete,
    );
  }

  /// Stop the running generation, also while it still reads the prompt.
  void cancel() {
    if (_handle != 0) _native.sessionCancel(_pointer(_handle));
  }

  /// Forget the conversation, after a running generation has ended.
  Future<void> reset() async {
    await _running;
    _native.sessionReset(_pointer(_open));
  }

  /// Write the conversation to the file at [path], for example when the app is
  /// paused, so that [restore] can continue it after the app was killed. The
  /// file contains the conversation in readable form.
  Future<void> save(String path) => _file(path, restore: false);

  /// Continue a conversation from the file at [path] without reading it again.
  /// Needs the same model, settings and version of Lithium, and otherwise
  /// throws; the session is then empty.
  Future<void> restore(String path) => _file(path, restore: true);

  Future<void> _file(String file, {required bool restore}) async {
    await _running;
    final done = Completer<void>();
    _running = done.future;
    try {
      await _fileWork(_path, _open, file, restore);
    } finally {
      done.complete();
    }
  }

  /// Stop a running generation and release the session.
  Future<void> dispose() async {
    if (_handle == 0) return;
    cancel();
    final handle = _handle;
    _handle = 0;
    await _running;
    _native.sessionFree(_pointer(handle));
  }
}

typedef _Work = void Function(SendPort port, int stop);

// These closures travel to another isolate, so they are built where nothing else can be captured.

Future<void> _fileWork(String? path, int session, String file, bool restore) =>
    Isolate.run(() => using((arena) {
          final n = Bindings.open(path);
          final call = restore ? n.sessionRestore : n.sessionSave;
          if (call(_pointer(session), file.toNativeUtf8(allocator: arena)) != 0) {
            throw LithiumException(n.error());
          }
        }));

_Work _downloadWork(String? path, int engine, String model) => (port, stop) {
      final n = Bindings.open(path);
      final callback = NativeCallable<ProgressCallbackC>.isolateLocal(
          (int done, int total, Pointer<Void> _) {
        port.send(DownloadProgress(done, total));
        return !_stopped(stop);
      }, exceptionalReturn: false);
      try {
        using((arena) => n.take(n.modelDownload(
            _pointer(engine),
            model.toNativeUtf8(allocator: arena),
            callback.nativeFunction,
            nullptr)));
      } finally {
        callback.close();
      }
    };

_Work _generateWork(String? path, int session, String input) => (port, stop) {
      final n = Bindings.open(path);
      final callback = NativeCallable<TextCallbackC>.isolateLocal(
          (Pointer<Utf8> text, Pointer<Void> _) {
        port.send(text.toDartString());
        return !_stopped(stop);
      }, exceptionalReturn: false);
      try {
        using((arena) => port.send(_Result(n.take(n.sessionGenerate(
            _pointer(session),
            input.toNativeUtf8(allocator: arena),
            callback.nativeFunction,
            nullptr))! as Map<String, Object?>)));
      } finally {
        callback.close();
      }
    };

class _Result {
  _Result(this.value);
  final Map<String, Object?> value;
}

class _Failure {
  _Failure(this.message);
  final String message;
}

bool _stopped(int flag) => Pointer<Bool>.fromAddress(flag).value;

/// Run [work] in an isolate and forward what it sends. [work] also gets the address of a flag that
/// becomes true when the listener has gone.
Stream<T> _stream<T>(
  _Work work, {
  void Function(Map<String, Object?>)? onResult,
  void Function()? onCancel,
  void Function()? onExit,
}) {
  final stop = calloc<Bool>();
  final port = ReceivePort();
  late final StreamController<T> out;
  var exited = false;
  void finish() {
    if (exited) return;
    exited = true;
    port.close();
    calloc.free(stop);
    onExit?.call();
    out.close();
  }

  out = StreamController<T>(
    onListen: () async {
      final (send, flag) = (port.sendPort, stop.address);
      port.listen((m) {
        switch (m) {
          case null:
            finish();
          case final T event:
            if (!out.isClosed) out.add(event);
          case final _Result r:
            onResult?.call(r.value);
          case final _Failure f:
            out.addError(LithiumException(f.message));
        }
      });
      // The null sent on exit is the last message, so nothing uses the flag afterwards.
      await _spawn(work, send, flag);
    },
    onCancel: () {
      if (exited) return;
      stop.value = true;
      onCancel?.call();
    },
  );
  return out.stream;
}

Future<void> _spawn(_Work work, SendPort send, int flag) async {
  await Isolate.spawn((_) {
    try {
      work(send, flag);
    } on LithiumException catch (e) {
      send.send(_Failure(e.message));
    } catch (e) {
      send.send(_Failure('$e'));
    }
  }, null, onExit: send);
}
