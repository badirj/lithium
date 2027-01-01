# 10. Documents are read ahead, with one exact state per section

**Context.** On a CPU, most of the time until an answer about a document goes into reading the passage, again for every question. States of passages can be
prepared and [joined](../research/document-questions.md), but then the model computes something it would not have computed.

**Decision.** `lithium serve --documents` splits documents into sections of up to 700 tokens (less if the context is small). The model reads each one once, right after fixed instructions, and
the state goes to the disk in the format of [ADR 9](0009-save-conversations-as-backend-state.md). A question continues from the state of the section that fits best; if the model finds no answer
there, the next section is tried, up to eight (three until 0.3.0; [contracts](../benchmarks/README.md#questions-about-real-contracts) showed that this was too few). Preparation runs only while nobody waits and is interrupted by requests. A state that is missing, damaged or from another model
is read again, so states are a cache and never the only copy.

Sections are found with BM25 over sequences of four letters, in the whole section and in its best window of about 60 tokens, without a second model.

**Rejected.** Joining states: worse answers unless corrected. Embeddings: another model in memory, and no clear gain in the study we read for Turkish. One state for a whole
document: too long for small models and small contexts, and every answer would load all of it. An encrypted store: the key would lie next to it; the directory is private to the user instead.

**Consequences.** Questions whose answer is spread over sections are answered badly. Disk space: 27 to 30 MB per section with Qwen3.5 0.8B and 70 MB with Qwen3.6 35B, limited by
`--documents-cache`. Text and states contain the documents in readable form until the user deletes them. The instructions are part of the
prefix: changing them makes all states useless.

`pdf-extract` and `zip` are new dependencies, because writing a PDF reader is not our job. They read untrusted files: sizes are limited, and a panic becomes an error. There is no text recognition for scanned pages.
