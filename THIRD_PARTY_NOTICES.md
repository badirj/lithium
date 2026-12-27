# Third-party notices

Lithium is licensed under Apache-2.0. Its binaries contain the following components.

## llama.cpp and ggml

MIT License, Copyright (c) 2023-2026 The ggml authors. Source: `third_party/llama.cpp`, unmodified, tag
b13735. Parts of ggml come from other projects under compatible licences; see the file headers and
`third_party/llama.cpp/licenses`.

```text
MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Rust crates

All dependencies are available under Apache-2.0, MIT, BSD-3-Clause, ISC, Zlib, Unicode-3.0 or
CDLA-Permissive-2.0 (the certificate list in `webpki-roots`). `deny.toml` enforces this list in CI. The
exact versions are in `Cargo.lock`; `cargo tree --workspace` prints them.

## Models

No model is distributed with Lithium. The catalog links to files on Hugging Face:

| Alias | Model | Licence |
|---|---|---|
| `qwen3-0.6b` | Qwen3 0.6B by Alibaba Cloud, GGUF by Unsloth | Apache-2.0 |
| `granite-1b-moe` | Granite 3.1 1B A400M Instruct by IBM, GGUF by bartowski | Apache-2.0 |
