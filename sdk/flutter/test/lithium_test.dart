import 'dart:io';

import 'package:lithium_runtime/lithium.dart';
import 'package:test/test.dart';

/// LITHIUM_LIBRARY is the path of liblithium; the generation test also needs LITHIUM_TEST_MODELS.
void main() {
  final library = Platform.environment['LITHIUM_LIBRARY'];
  final models = Platform.environment['LITHIUM_TEST_MODELS'];
  late Directory home;
  late LithiumEngine engine;

  setUp(() async {
    home = Directory.systemTemp.createTempSync('lithium');
    engine = LithiumEngine(libraryPath: library);
    await engine.initialize(home: home.path, memoryLimit: 1200 << 20);
  });
  tearDown(() {
    engine.dispose();
    home.deleteSync(recursive: true);
  });

  test('inspects the device and reports errors', () async {
    final memory = (await engine.inspectDevice())['memory']! as Map;
    expect(memory['total'], greaterThan(0));
    expect(await engine.installedModels(), isEmpty);
    await expectLater(engine.load('missing'), throwsA(isA<LithiumException>()));
    await expectLater(
        engine.downloadModel('not a reference'), emitsError(isA<LithiumException>()));
  });

  test('streams an answer and stops', () async {
    final model = await engine.load('$models/Qwen3-0.6B-Q4_K_M.gguf',
        profile: LithiumProfile.lowMemory, contextTokens: 1024);
    expect(model.plan['profile'], 'low-memory');
    final session = await model.newSession();
    model.dispose();
    final text = await session
        .generateStream(
            prompt: 'Name the capital of France. /no_think',
            maxTokens: 40,
            temperature: 0)
        .join();
    expect(text, contains('Paris'));
    expect(session.lastResult!['finish'], 'stop');
    await session.reset();
    final first = await session
        .generateStream(prompt: 'Count to one thousand.')
        .take(2)
        .toList();
    expect(first, hasLength(2));
    await session.dispose();
  }, skip: models == null ? 'no test models' : false);
}
