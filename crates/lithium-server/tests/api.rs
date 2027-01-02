//! The HTTP API with a real model; skipped unless LITHIUM_TEST_MODELS is set.

use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::PathBuf;
use std::sync::Arc;

use lithium_core::{Engine, EngineConfig, Request};
use lithium_server::{ApiServer, ServerConfig};
use serde_json::{Value, json};

struct Client(String);

impl Client {
    fn send(&self, head: &str, body: &str) -> (u16, String) {
        let mut s = TcpStream::connect(&self.0).unwrap();
        write!(
            s,
            "{head}\r\nHost: localhost\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        )
        .unwrap();
        let mut text = String::new();
        s.read_to_string(&mut text).unwrap();
        let code = text.split(' ').nth(1).unwrap().parse().unwrap();
        (code, text.split_once("\r\n\r\n").unwrap().1.to_owned())
    }

    fn post(&self, path: &str, body: &Value) -> (u16, String) {
        self.send(
            &format!(
                "POST {path} HTTP/1.1\r\nAuthorization: Bearer k\r\nContent-Type: application/json"
            ),
            &body.to_string(),
        )
    }
}

fn parse(s: &str) -> Value {
    serde_json::from_str(s).unwrap_or_else(|e| panic!("{e}: {s}"))
}

#[test]
fn api() {
    let Some(dir) = std::env::var_os("LITHIUM_TEST_MODELS").map(PathBuf::from) else {
        return;
    };
    let home = tempfile::tempdir().unwrap();
    let engine = Arc::new(
        Engine::new(EngineConfig {
            home: home.path().into(),
            memory_limit: Some(1200 << 20),
        })
        .unwrap(),
    );
    let path = dir.join("Qwen3-0.6B-Q4_K_M.gguf");
    let req = Request {
        context: Some(1024),
        ..Default::default()
    };
    let model = engine.load(path.to_str().unwrap(), &req).unwrap();
    let config = ServerConfig {
        address: "127.0.0.1:0".into(),
        api_key: Some("k".into()),
        workers: 2,
        documents: None,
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

        assert_eq!(c.send("GET /health HTTP/1.1", "").0, 200);
        assert_eq!(c.send("GET /v1/models HTTP/1.1", "").0, 401);
        let wrong = "GET /v1/models HTTP/1.1\r\nAuthorization: Bearer x";
        assert_eq!(c.send(wrong, "").0, 401);
        let (code, models) = c.send("GET /v1/models HTTP/1.1\r\nAuthorization: Bearer k", "");
        assert_eq!(code, 200);
        // A local path must not leak its directories.
        assert_eq!(parse(&models)["data"][0]["id"], "Qwen3-0.6B-Q4_K_M.gguf");
        let status = c.send(
            "GET /v1/lithium/status HTTP/1.1\r\nAuthorization: Bearer k",
            "",
        );
        assert!(parse(&status.1)["memory"]["limit"].as_u64().unwrap() > 0);

        // What a form on a web page could send.
        let form =
            "POST /v1/completions HTTP/1.1\r\nAuthorization: Bearer k\r\nContent-Type: text/plain";
        assert_eq!(c.send(form, "{}").0, 415);
        assert_eq!(c.post("/v1/nothing", &json!({})).0, 404);
        assert_eq!(
            c.post("/v1/chat/completions", &json!({"messages": []})).0,
            400
        );
        assert_eq!(
            c.post("/v1/completions", &json!({"prompt": "a", "n": 2})).0,
            400
        );
        assert_eq!(c.post("/v1/embeddings", &json!({"input": "a"})).0, 501);
        let long = "word ".repeat(3000);
        assert_eq!(c.post("/v1/completions", &json!({"prompt": long})).0, 400);

        let mut body = json!({
            "messages": [{"role": "user", "content": "Name the capital of France. /no_think"}],
            "temperature": 0, "max_tokens": 40,
        });
        let (code, text) = c.post("/v1/chat/completions", &body);
        assert_eq!(code, 200, "{text}");
        let v = parse(&text);
        let answer = v["choices"][0]["message"]["content"].as_str().unwrap();
        assert!(answer.contains("Paris"), "{v}");
        assert_eq!(v["choices"][0]["finish_reason"], "stop");

        body["stream"] = json!(true);
        let (code, text) = c.post("/v1/chat/completions", &body);
        assert_eq!(code, 200);
        let events: Vec<&str> = text
            .lines()
            .filter_map(|l| l.strip_prefix("data: "))
            .collect();
        assert_eq!(events.last(), Some(&"[DONE]"));
        let streamed: String = events[..events.len() - 1]
            .iter()
            .filter_map(|e| {
                parse(e)["choices"][0]["delta"]["content"]
                    .as_str()
                    .map(str::to_owned)
            })
            .collect();
        assert_eq!(streamed, answer);

        // Browsers and SDKs keep the connection open, so the end must be visible in the stream.
        let mut s = TcpStream::connect(&c.0).unwrap();
        s.set_read_timeout(Some(std::time::Duration::from_secs(60)))
            .unwrap();
        let body = json!({"prompt": "One, two,", "max_tokens": 3, "stream": true}).to_string();
        for _ in 0..2 {
            write!(
                s,
                "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer k\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            )
            .unwrap();
            let mut seen = Vec::new();
            while !seen.ends_with(b"\r\n0\r\n\r\n") {
                let mut b = [0u8; 512];
                let n = s.read(&mut b).unwrap();
                assert!(n > 0, "closed early: {}", String::from_utf8_lossy(&seen));
                seen.extend(&b[..n]);
            }
            assert!(String::from_utf8_lossy(&seen).contains("[DONE]"));
        }
    });
}
