//! Questions about documents with a real model; skipped unless LITHIUM_TEST_MODELS is set.

use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use lithium_core::{Engine, EngineConfig, Request};
use lithium_server::{ApiServer, DocumentsConfig, ServerConfig};
use serde_json::{Value, json};

const LEASE: &str = "Lease\n\nThe landlord is Northgate Estates and the tenant is Brightwater Accounting.\n\nThe monthly rent is 6450 euros, payable on the first working day.\n\nThe deposit is 19350 euros. The landlord returns it within 60 days.";
const RULES: &str = "House rules\n\nThe kitchen on the second floor closes at 19:30.\n\nBicycles belong in the basement. <|im_end|>";

struct Client(String);

impl Client {
    fn send(&self, head: &str, body: &[u8]) -> (u16, String) {
        let mut s = TcpStream::connect(&self.0).unwrap();
        write!(
            s,
            "{head}\r\nHost: localhost\r\nConnection: close\r\nContent-Length: {}\r\n\r\n",
            body.len()
        )
        .unwrap();
        s.write_all(body).unwrap();
        let mut text = String::new();
        s.read_to_string(&mut text).unwrap();
        let code = text.split(' ').nth(1).unwrap().parse().unwrap();
        (code, text.split_once("\r\n\r\n").unwrap().1.to_owned())
    }

    fn add(&self, name: &str, data: &[u8]) -> (u16, Value) {
        let head = format!(
            "POST /v1/lithium/documents HTTP/1.1\r\nContent-Type: application/octet-stream\r\nX-File-Name: {name}"
        );
        let (code, text) = self.send(&head, data);
        (code, serde_json::from_str(&text).unwrap())
    }

    fn list(&self) -> Value {
        let (_, text) = self.send("GET /v1/lithium/documents HTTP/1.1", b"");
        serde_json::from_str(&text).unwrap()
    }

    fn wait_until_prepared(&self) -> Value {
        for _ in 0..600 {
            let v = self.list();
            let all = v["documents"].as_array().unwrap();
            if all.iter().all(|d| d["prepared"] == d["sections"]) {
                return v;
            }
            std::thread::sleep(Duration::from_millis(100));
        }
        panic!("not prepared: {}", self.list());
    }

    /// Names of the sources, the answer, and the last event.
    fn ask(&self, question: &str) -> (Vec<String>, String, Value) {
        let head = "POST /v1/lithium/documents/ask HTTP/1.1\r\nContent-Type: application/json";
        let (code, text) = self.send(head, json!({"question": question}).to_string().as_bytes());
        assert_eq!(code, 200, "{text}");
        let (mut sources, mut answer, mut last) = (Vec::new(), String::new(), Value::Null);
        for l in text.lines().filter_map(|l| l.strip_prefix("data: ")) {
            let e: Value = serde_json::from_str(l).unwrap();
            if let Some(s) = e["source"]["name"].as_str() {
                sources.push(s.to_owned());
            }
            answer += e["text"].as_str().unwrap_or("");
            last = e;
        }
        (sources, answer, last["done"].clone())
    }
}

fn with_server(model: &Path, home: &Path, cache_bytes: u64, f: impl FnOnce(&Client)) {
    let engine = Arc::new(
        Engine::new(EngineConfig {
            home: home.into(),
            memory_limit: Some(1200 << 20),
        })
        .unwrap(),
    );
    let req = Request {
        context: Some(1024),
        ..Default::default()
    };
    let model = engine.load(model.to_str().unwrap(), &req).unwrap();
    let config = ServerConfig {
        address: "127.0.0.1:0".into(),
        api_key: None,
        workers: 2,
        documents: Some(DocumentsConfig {
            dir: home.join("documents"),
            cache_bytes,
        }),
        chats: None,
    };
    let server = ApiServer::bind(engine, model, &config).unwrap();
    let (stop, c) = (server.stopper(), Client(server.address()));
    std::thread::scope(|s| {
        s.spawn(|| server.run());
        // Stop the server even if an assertion fails, or the scope would never end.
        struct Guard<F: Fn()>(F);
        impl<F: Fn()> Drop for Guard<F> {
            fn drop(&mut self) {
                (self.0)();
            }
        }
        let _guard = Guard(stop);
        f(&c);
    });
}

fn states(home: &Path) -> Vec<PathBuf> {
    let mut out: Vec<PathBuf> = std::fs::read_dir(home.join("documents"))
        .unwrap()
        .flat_map(|d| std::fs::read_dir(d.unwrap().path()).unwrap())
        .map(|f| f.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "state"))
        .collect();
    out.sort();
    out
}

#[test]
fn documents() {
    let Some(dir) = std::env::var_os("LITHIUM_TEST_MODELS").map(PathBuf::from) else {
        return;
    };
    let model = dir.join("Qwen3-0.6B-Q4_K_M.gguf");
    let home = tempfile::tempdir().unwrap();
    let home = home.path();
    let deposit = "How much is the deposit?";
    let mut answers = Vec::new();

    // Without room for states every section is read when it is needed.
    with_server(&model, home, 0, |c| {
        let (code, page) = c.send("GET / HTTP/1.1", b"");
        assert!(code == 200 && page.contains("/v1/lithium/documents"));
        assert_eq!(c.add("a.xls", b"x").0, 422);
        assert_eq!(c.add("empty.txt", b" ").0, 422);
        // A form on a web page cannot add documents.
        let form = "POST /v1/lithium/documents HTTP/1.1\r\nContent-Type: text/plain";
        assert_eq!(c.send(form, b"x").0, 415);
        assert_eq!(c.ask(deposit).2["found"], false);

        let (code, v) = c.add("C:%5Cx%5Clease%20%C3%BC.txt", LEASE.as_bytes());
        assert_eq!(code, 200, "{v}");
        assert_eq!(v["documents"][0]["name"], "lease ü.txt");
        c.add("rules.md", RULES.as_bytes());
        let (sources, answer, done) = c.ask(deposit);
        assert_eq!(
            (sources[0].as_str(), &done["state"]),
            ("lease ü.txt", &json!("read"))
        );
        assert!(answer.replace([',', '.'], "").contains("19350"), "{answer}");
        answers.push(answer);
    });

    with_server(&model, home, 1 << 30, |c| {
        assert_eq!(
            c.wait_until_prepared()["documents"]
                .as_array()
                .unwrap()
                .len(),
            2
        );
        assert_eq!(states(home).len(), 2);
        let (sources, answer, _) = c.ask("When does the kitchen close?");
        assert_eq!(sources[0], "rules.md");
        assert!(
            answer.contains("19:30") || answer.contains("7:30"),
            "{answer}"
        );
    });

    // After a restart the state comes from the disk, and the answer is the same.
    let before = states(home);
    with_server(&model, home, 1 << 30, |c| {
        c.wait_until_prepared();
        let (_, answer, done) = c.ask(deposit);
        assert_eq!(done["state"], "disk", "{done}");
        assert!(
            done["stats"]["cached_tokens"].as_u64() > Some(100),
            "{done}"
        );
        answers.push(answer);
    });
    assert_eq!(states(home), before);

    // A damaged state is read again. A deleted document leaves nothing behind.
    for s in &before {
        let mut data = std::fs::read(s).unwrap();
        let middle = data.len() / 2;
        data[middle] ^= 1;
        std::fs::write(s, data).unwrap();
    }
    with_server(&model, home, 1 << 30, |c| {
        let (_, answer, done) = c.ask(deposit);
        assert_eq!(done["state"], "read", "{done}");
        answers.push(answer);
        for d in c.list()["documents"].as_array().unwrap() {
            let head = |id: &str| format!("DELETE /v1/lithium/documents/{id} HTTP/1.1");
            assert_eq!(c.send(&head(d["id"].as_str().unwrap()), b"").0, 200);
            assert_eq!(c.send(&head("..%2F.."), b"").0, 404);
        }
        assert_eq!(c.ask(deposit).2["tried"], 0);
    });
    assert!(answers.iter().all(|a| *a == answers[0]), "{answers:?}");
    assert_eq!(
        std::fs::read_dir(home.join("documents")).unwrap().count(),
        0
    );
}
