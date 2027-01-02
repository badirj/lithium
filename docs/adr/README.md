# Architecture decisions

Short records of decisions that are expensive to change. Newer records replace older ones; records
are not rewritten.

| | Decision | Status |
|---|---|---|
| [1](0001-llama-cpp-behind-a-shim.md) | llama.cpp behind a small C++ shim | Accepted |
| [2](0002-experts-in-a-virtual-arena.md) | Experts live in a virtual memory arena | Accepted |
| [3](0003-lossless-by-default.md) | Never change what the model computes | Accepted |
| [4](0004-lfru-eviction.md) | LFRU is the default eviction policy | Replaced by 7 |
| [5](0005-json-at-the-c-boundary.md) | JSON at the C boundary | Accepted |
| [6](0006-drafts-from-the-text.md) | Drafts come from the text, and a gate decides | Accepted |
| [7](0007-evict-by-expected-wait.md) | Evict the expert with the longest expected wait | Accepted |
| [8](0008-lend-session-memory-to-experts.md) | Unused memory of a session belongs to the experts | Accepted |
| [9](0009-save-conversations-as-backend-state.md) | A saved conversation is the state of the backend plus a checked trailer | Accepted |
| [10](0010-one-exact-state-per-section.md) | Documents are read ahead, with one exact state per section | Accepted |
| [11](0011-park-chats-on-the-disk.md) | Chats that take turns wait on the disk, if the user wants it | Accepted |
