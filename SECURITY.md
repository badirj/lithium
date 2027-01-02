# Security

Please report vulnerabilities privately through
[GitHub security advisories](https://github.com/badirj/lithium/security/advisories/new), not in public
issues. Only the latest release gets fixes.

## What to expect from Lithium

- **Model files are untrusted input.** Lithium's own GGUF reader is tested with truncated and mutated
  files. llama.cpp then parses the file with its C++ code, which has had vulnerabilities. Load models
  from sources you trust.
- **Downloads** use HTTPS and are checked against the SHA-256 that the hub publishes, or that the
  catalog pins. This proves that the file is the published one, not that its author is honest.
- **The server** listens on localhost, sends no CORS headers and accepts only JSON, so web pages cannot
  use it. Without an API key it also rejects requests whose `Host` is not local. If you bind it to another address, set `LITHIUM_API_KEY` and put TLS in front.
- **Privacy.** Prompts and answers stay on the device and are not logged. Lithium connects to the network
  only for the model commands, and sends no telemetry. Two options of the server write to the disk in readable form, in a directory that only the user
  can open: `--documents` and `--chats-cache`. Delete `documents` or `chats` in Lithium's directory to remove it.
