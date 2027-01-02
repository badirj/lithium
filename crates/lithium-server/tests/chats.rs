//! Chats that take turns, with real models; skipped unless LITHIUM_TEST_MODELS is set.

use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use lithium_core::{Engine, EngineConfig, KvType, Request};
use lithium_server::{ApiServer, ChatsConfig, ServerConfig};
use serde_json::{Value, json};

struct Guard<F: Fn()>(F);
impl<F: Fn()> Drop for Guard<F> {
    fn drop(&mut self) {
        (self.0)();
    }
}

fn chat(address: &str, messages: &Value) -> (String, u64) {
    let body = json!({"messages": messages, "temperature": 0, "max_tokens": 12}).to_string();
    let mut s = TcpStream::connect(address).unwrap();
    write!(
        s,
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    let mut text = String::new();
    s.read_to_string(&mut text).unwrap();
    let v: Value = serde_json::from_str(text.split_once("\r\n\r\n").unwrap().1).unwrap();
    (
        v["choices"][0]["message"]["content"]
            .as_str()
            .unwrap_or_else(|| panic!("{v}"))
            .to_owned(),
        v["usage"]["prompt_tokens_details"]["cached_tokens"]
            .as_u64()
            .unwrap(),
    )
}

/// Send chats to a new server, one after another.
fn serve(
    model: &Path,
    limit: u64,
    chats: Option<(&Path, u64)>,
    requests: &[&Value],
) -> Vec<(String, u64)> {
    let home = tempfile::tempdir().unwrap();
    let engine = Arc::new(
        Engine::new(EngineConfig {
            home: home.path().into(),
            memory_limit: Some(limit),
        })
        .unwrap(),
    );
    let req = Request {
        context: Some(1024),
        kv_type: Some(KvType::Q8),
        ..Default::default()
    };
    let model = engine.load(model.to_str().unwrap(), &req).unwrap();
    let config = ServerConfig {
        address: "127.0.0.1:0".into(),
        api_key: None,
        workers: 1,
        documents: None,
        chats: chats.map(|(dir, bytes)| ChatsConfig {
            dir: dir.into(),
            bytes,
        }),
    };
    let server = ApiServer::bind(engine, model, &config).unwrap();
    let address = server.address();
    std::thread::scope(|s| {
        s.spawn(|| server.run());
        let _guard = Guard(server.stopper());
        requests.iter().map(|m| chat(&address, m)).collect()
    })
}

fn story(rule: &str) -> String {
    (1..=10)
        .map(|i| format!("Rule {i}: {rule} "))
        .collect::<String>()
}

fn take_turns(model: &Path, limit: u64) {
    let a1 = json!([{"role": "user", "content":
        story("ships wait outside the harbour until the tide turns.") + "When may ships enter?"}]);
    let b1 = json!([{"role": "user", "content":
        story("bread is baked before sunrise and sold until noon.") + "When is bread sold?"}]);
    let next = |first: &Value, answer: &str, question: &str| {
        let mut m = first.as_array().unwrap().clone();
        m.push(json!({"role": "assistant", "content": answer}));
        m.push(json!({"role": "user", "content": question}));
        Value::Array(m)
    };
    let first = serve(model, limit, None, &[&a1, &b1]);
    let a2 = next(&a1, &first[0].0, "Why?");
    let b2 = next(&b1, &first[1].0, "Why?");

    // Nobody in between, and somebody in between without states.
    let alone = serve(model, limit, None, &[&a1, &a2]);
    let disturbed = serve(model, limit, None, &[&a1, &b1, &a2]);
    assert!(alone[1].1 > 100 && disturbed[2].1 < 64, "{disturbed:?}");

    let dir = tempfile::tempdir().unwrap();
    let big = Some((dir.path(), 1 << 30));
    let turns = serve(model, limit, big, &[&a1, &b1, &a2]);
    assert_eq!(turns[2], alone[1], "as if nobody had been in between");
    // The state of the other chat outlives the server.
    let later = serve(model, limit, big, &[&b2]);
    assert!(later[0].1 > 100, "{later:?}");

    // A damaged state is read again, and the answer stays right.
    for f in std::fs::read_dir(dir.path()).unwrap() {
        let f = f.unwrap().path();
        if f.extension().is_some_and(|x| x == "state") {
            let mut bytes = std::fs::read(&f).unwrap();
            let middle = bytes.len() / 2;
            bytes[middle] ^= 1;
            std::fs::write(&f, bytes).unwrap();
        }
    }
    let damaged = serve(model, limit, big, &[&b2]);
    assert_eq!(damaged[0].1, 0);

    // No room: nothing stays on the disk and nothing fails.
    let dir = tempfile::tempdir().unwrap();
    let full = serve(model, limit, Some((dir.path(), 1000)), &[&a1, &b1, &a2]);
    assert!(full[2].1 < 64);
    assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);
}

fn models() -> Option<PathBuf> {
    std::env::var_os("LITHIUM_TEST_MODELS").map(PathBuf::from)
}

#[test]
fn chats_take_turns() {
    let Some(dir) = models() else { return };
    take_turns(&dir.join("Qwen3-0.6B-Q4_K_M.gguf"), 1200 << 20);
}

#[test]
fn chats_take_turns_with_streamed_experts() {
    let Some(dir) = models() else { return };
    let file = "granite-3.1-1b-a400m-instruct-Q4_K_M.gguf";
    take_turns(&dir.join(file), 550 << 20);
}
