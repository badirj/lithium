# 11. Chats that take turns wait on the disk, if the user wants it

**Context.** The server has one KV cache. When two chats take turns, each message made the model read its whole chat again: 3 to 5 s on a Raspberry Pi 5 with a small model in RAM, 35 s with a streamed one.

**Decision.** `lithium serve --chats-cache SIZE` saves the state of a chat in the format of [ADR 9](0009-save-conversations-as-backend-state.md) when a request is about to overwrite at least 64 tokens of it. A prompt that shares at least 64 tokens more with a saved state than
with the KV cache continues from that state. Clients need not name their chats; only the tokens count. Earlier states of the same chat are deleted, then those used longest ago until the limit is met. A file that is missing, damaged or from
another model is read again, and a full disk only writes a warning.

**Off by default**, because it writes what people said to the disk in readable form, which the server did not do before. The directory is private to the user.

**Rejected.** Several KV caches in memory: the memory belongs to the experts. Blocks of 256 tokens with a hash each, as [llama.blood](../research/engines.md#llamablood) does: equal beginnings would share files, but models with a recurrent state cannot be cut into blocks, and our states are small.

**Consequences.** The first change of chat costs the time of one write, about 1 s on an SD card. Models that cannot take tokens back profit only if the new prompt contains the saved state completely. Not together with `--documents`, which has its own states.
