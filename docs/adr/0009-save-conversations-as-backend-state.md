# 9. A saved conversation is the state of the backend plus a checked trailer

**Context.** Phones end applications in the background. Reading a long conversation again takes seconds to minutes when experts are streamed. The state
of the KV cache is raw memory: it only fits the same model, type and version, and a damaged file gives plausible but wrong text instead of an error
([Yamamoto, 2026](https://arxiv.org/abs/2604.17249)).

**Decision.** The file starts with what llama.cpp writes for a sequence. A JSON trailer follows with the messages, the KV type, the version of the backend and a fingerprint of the model, then a SHA-256
of everything before. Restoring checks all of that first, and otherwise fails with an empty session. The file is written under another name,
flushed and renamed, so that a crash leaves the older one.

The fingerprint covers the size, the first megabyte and 64 samples of the model file. A hash of all bytes would take almost two minutes for 18 GB on our disk.

**Rejected.** Migrating between versions: the application still has the messages and can send them again. Encrypting: the key would have to live in the application;
the documentation tells it to use private storage.

**Consequences.** The file holds the conversation in readable form. An update of llama.cpp makes old files useless. Automated tests cover a dense and a mixture-of-experts model;
a hybrid one (Qwen3.5 0.8B) continued with the same text in a single trial.
