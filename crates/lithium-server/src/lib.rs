//! A local server that speaks a subset of the OpenAI API.
//!
//! Security defaults: it listens on loopback only, sends no CORS headers, and requires a JSON
//! content type, so a web page in the user's browser can neither read answers nor trigger work.
//! Without an API key it also insists on a local `Host`, which stops pages that point their own
//! domain at 127.0.0.1 (DNS rebinding).

use std::io::{Read, Write};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

use lithium_core::{
    ChatMessage, Engine, Error, FinishReason, GenerateOptions, Generation, LoadedModel,
    SamplingParams, Session,
};
use serde::Deserialize;
use serde_json::{Value, json};
use tiny_http::{Header, Method, Request, Response, Server};

const MAX_BODY: u64 = 8 << 20;

#[derive(Debug, thiserror::Error)]
pub enum ServerError {
    #[error("cannot listen on {0}: {1}")]
    Bind(String, String),
    #[error(transparent)]
    Engine(#[from] Error),
}

#[derive(Clone, Debug)]
pub struct ServerConfig {
    pub address: String,
    /// Required as a bearer token if set.
    pub api_key: Option<String>,
    /// Connections served at the same time. Generations still run one after another.
    pub workers: usize,
}

struct Shared {
    engine: Arc<Engine>,
    model: Arc<LoadedModel>,
    /// One KV cache. Requests queue here; prefix reuse makes multi-turn chats cheap.
    session: Mutex<Session>,
    api_key: Option<String>,
    /// Accept only requests addressed to this machine by a local name.
    local_only: bool,
    next_id: AtomicU64,
}

pub struct ApiServer {
    http: Arc<Server>,
    shared: Arc<Shared>,
    workers: usize,
}

struct ApiError(u16, &'static str, String);

impl From<Error> for ApiError {
    fn from(e: Error) -> Self {
        use lithium_core::BackendError as B;
        let code = match &e {
            Error::Backend(B::ContextFull) => 400,
            Error::Backend(B::Unsupported(_)) => 501,
            _ => 500,
        };
        Self(code, "inference_error", e.to_string())
    }
}

#[derive(Deserialize)]
#[serde(untagged)]
enum OneOrMany {
    One(String),
    Many(Vec<String>),
}

impl OneOrMany {
    fn into_vec(self) -> Vec<String> {
        match self {
            Self::One(s) => vec![s],
            Self::Many(v) => v,
        }
    }
}

#[derive(Deserialize)]
struct Body {
    messages: Option<Vec<ChatMessage>>,
    prompt: Option<String>,
    input: Option<OneOrMany>,
    max_tokens: Option<u32>,
    max_completion_tokens: Option<u32>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<i32>,
    min_p: Option<f32>,
    seed: Option<u32>,
    stop: Option<OneOrMany>,
    grammar: Option<String>,
    #[serde(default)]
    stream: bool,
    n: Option<u32>,
}

impl Body {
    fn options(&mut self) -> GenerateOptions {
        let d = SamplingParams::default();
        GenerateOptions {
            max_tokens: self
                .max_completion_tokens
                .or(self.max_tokens)
                .unwrap_or(1024),
            sampling: SamplingParams {
                temperature: self.temperature.unwrap_or(d.temperature),
                top_p: self.top_p.unwrap_or(d.top_p),
                top_k: self.top_k.unwrap_or(d.top_k),
                min_p: self.min_p.unwrap_or(d.min_p),
                seed: self.seed.unwrap_or_else(|| now().1),
                grammar: self.grammar.take(),
                ..d
            },
            stop: self.stop.take().map_or_else(Vec::new, OneOrMany::into_vec),
            ignore_end: false,
        }
    }
}

/// Seconds since 1970, and a number that differs between calls.
fn now() -> (u64, u32) {
    let d = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    (d.as_secs(), d.subsec_nanos())
}

impl ApiServer {
    pub fn bind(
        engine: Arc<Engine>,
        model: Arc<LoadedModel>,
        config: &ServerConfig,
    ) -> Result<Self, ServerError> {
        let session = Mutex::new(model.session()?);
        let http = Server::http(&config.address)
            .map_err(|e| ServerError::Bind(config.address.clone(), e.to_string()))?;
        let loopback = http
            .server_addr()
            .to_ip()
            .is_some_and(|a| a.ip().is_loopback());
        Ok(Self {
            http: Arc::new(http),
            shared: Arc::new(Shared {
                engine,
                model,
                session,
                api_key: config.api_key.clone(),
                local_only: loopback && config.api_key.is_none(),
                next_id: AtomicU64::new(1),
            }),
            workers: config.workers.max(1),
        })
    }

    pub fn address(&self) -> String {
        self.http.server_addr().to_string()
    }

    /// A function that makes [`Self::run`] return.
    pub fn stopper(&self) -> impl Fn() + Send + Sync + use<> {
        let (http, n) = (self.http.clone(), self.workers);
        move || (0..n).for_each(|_| http.unblock())
    }

    /// Serve until stopped.
    pub fn run(&self) {
        std::thread::scope(|s| {
            for _ in 0..self.workers {
                s.spawn(|| {
                    while let Ok(req) = self.http.recv() {
                        self.shared.handle(req);
                    }
                });
            }
        });
    }
}

fn respond(req: Request, code: u16, body: &Value) {
    let h = Header::from_bytes("Content-Type", "application/json").expect("valid header");
    let r = Response::from_string(body.to_string())
        .with_status_code(code)
        .with_header(h);
    if let Err(e) = req.respond(r) {
        tracing::debug!("client went away: {e}");
    }
}

fn header<'a>(req: &'a Request, name: &'static str) -> Option<&'a str> {
    req.headers()
        .iter()
        .find(|h| h.field.equiv(name))
        .map(|h| h.value.as_str())
}

/// Whether a `Host` header names this machine.
fn is_local(host: &str) -> bool {
    let name = match host.rfind(':') {
        Some(i) if !host.ends_with(']') => &host[..i],
        _ => host,
    };
    name == "localhost"
        || name
            .trim_matches(['[', ']'])
            .parse::<std::net::IpAddr>()
            .is_ok_and(|a| a.is_loopback())
}

/// A page to try the model and watch its memory. It holds no data itself.
fn demo(req: Request) {
    let mut r = Response::from_string(include_str!("demo.html"));
    for (k, v) in [
        ("Content-Type", "text/html; charset=utf-8"),
        (
            "Content-Security-Policy",
            "default-src 'none'; connect-src 'self'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'",
        ),
    ] {
        r.add_header(Header::from_bytes(k, v).expect("valid header"));
    }
    if let Err(e) = req.respond(r) {
        tracing::debug!("client went away: {e}");
    }
}

/// Compare without revealing through timing how much of the key matched.
fn same_key(a: &str, b: &str) -> bool {
    a.len() == b.len() && a.bytes().zip(b.bytes()).fold(0, |x, (a, b)| x | (a ^ b)) == 0
}

impl Shared {
    fn handle(&self, mut req: Request) {
        if req.method() == &Method::Get && req.url() == "/" && self.api_key.is_none() {
            return demo(req);
        }
        let path = req.url().split('?').next().unwrap_or("").to_owned();
        tracing::debug!("{} {path}", req.method());
        let result = self.check(&req, &path).and_then(|()| {
            Ok(match (req.method(), path.as_str()) {
                (Method::Get, "/health") => Some(json!({"status": "ok"})),
                (Method::Get, "/v1/models") => Some(self.models()),
                (Method::Get, "/v1/lithium/status") => Some(self.status()),
                (Method::Post, "/v1/chat/completions" | "/v1/completions" | "/v1/embeddings") => {
                    None
                }
                _ => return Err(ApiError(404, "not_found", format!("no endpoint {path}"))),
            })
        });
        let body = match result {
            Ok(Some(v)) => return respond(req, 200, &v),
            Ok(None) => Self::body(&mut req),
            Err(e) => Err(e),
        };
        let body = match body {
            Ok(b) => b,
            Err(e) => return Self::fail(req, e),
        };
        if path == "/v1/embeddings" {
            return match self.embeddings(body) {
                Ok(v) => respond(req, 200, &v),
                Err(e) => Self::fail(req, e),
            };
        }
        match self.complete(req, body, path == "/v1/chat/completions") {
            Ok(Some((req, v))) => respond(req, 200, &v),
            Ok(None) => {}
            Err((req, e)) => Self::fail(req, e),
        }
    }

    fn fail(req: Request, ApiError(code, kind, message): ApiError) {
        respond(
            req,
            code,
            &json!({"error": {"type": kind, "message": message}}),
        );
    }

    fn check(&self, req: &Request, path: &str) -> Result<(), ApiError> {
        if self.local_only && !header(req, "Host").is_some_and(is_local) {
            return Err(ApiError(
                403,
                "forbidden",
                "this server only answers to localhost".into(),
            ));
        }
        if let Some(key) = &self.api_key
            && path != "/health"
        {
            let given = header(req, "Authorization").and_then(|v| v.strip_prefix("Bearer "));
            if !given.is_some_and(|g| same_key(g, key)) {
                return Err(ApiError(
                    401,
                    "unauthorized",
                    "missing or wrong API key".into(),
                ));
            }
        }
        if *req.method() == Method::Post
            && !header(req, "Content-Type").is_some_and(|c| c.starts_with("application/json"))
        {
            return Err(ApiError(
                415,
                "invalid_request_error",
                "Content-Type must be application/json".into(),
            ));
        }
        Ok(())
    }

    fn body(req: &mut Request) -> Result<Body, ApiError> {
        let bad = |m: String| ApiError(400, "invalid_request_error", m);
        let mut text = Vec::new();
        req.as_reader()
            .take(MAX_BODY + 1)
            .read_to_end(&mut text)
            .map_err(|e| bad(e.to_string()))?;
        if text.len() as u64 > MAX_BODY {
            return Err(ApiError(
                413,
                "invalid_request_error",
                "body too large".into(),
            ));
        }
        let b: Body = serde_json::from_slice(&text).map_err(|e| bad(e.to_string()))?;
        if b.n.is_some_and(|n| n != 1) {
            return Err(bad("only n = 1 is supported".into()));
        }
        Ok(b)
    }

    fn models(&self) -> Value {
        json!({"object": "list", "data": [{
            "id": self.name(), "object": "model", "owned_by": "local",
            "context_length": self.model.plan().session.context,
        }]})
    }

    fn status(&self) -> Value {
        json!({
            "version": env!("CARGO_PKG_VERSION"),
            "model": self.name(),
            "plan": self.model.plan(),
            "memory": self.engine.budget(),
            "process": lithium_core::memory::process_memory(),
            "expert_cache": self.model.backend().moe_stats(),
            "models": self.engine.loaded(),
        })
    }

    /// The model's name without the directories of a local path.
    fn name(&self) -> &str {
        self.model
            .id()
            .rsplit(['/', '\\'])
            .next()
            .unwrap_or_default()
    }

    fn embeddings(&self, b: Body) -> Result<Value, ApiError> {
        let input = b.input.map(OneOrMany::into_vec).unwrap_or_default();
        if input.is_empty() {
            return Err(ApiError(
                400,
                "invalid_request_error",
                "`input` is missing".into(),
            ));
        }
        if !self.model.plan().session.embeddings {
            return Err(ApiError(
                501,
                "unsupported",
                "start the server with --embeddings".into(),
            ));
        }
        let mut s = self.session.lock().unwrap_or_else(PoisonError::into_inner);
        let data = input
            .iter()
            .enumerate()
            .map(|(i, t)| Ok(json!({"object": "embedding", "index": i, "embedding": s.embed(t)?})))
            .collect::<Result<Vec<_>, Error>>()?;
        Ok(json!({"object": "list", "model": self.name(), "data": data}))
    }

    /// Answer a completion. Returns None if the response has been streamed already.
    #[allow(clippy::type_complexity, clippy::result_large_err)]
    fn complete(
        &self,
        req: Request,
        mut b: Body,
        chat: bool,
    ) -> Result<Option<(Request, Value)>, (Request, ApiError)> {
        let opts = b.options();
        let missing = |f: &str| {
            ApiError(
                400,
                "invalid_request_error",
                format!("`{f}` is missing or empty"),
            )
        };
        let prompt = if chat {
            match b.messages.filter(|m| !m.is_empty()) {
                Some(m) => self
                    .model
                    .backend()
                    .format_chat(&m)
                    .map_err(|e| ApiError::from(Error::from(e))),
                None => Err(missing("messages")),
            }
        } else {
            b.prompt
                .filter(|p| !p.is_empty())
                .ok_or_else(|| missing("prompt"))
        };
        let prompt = match prompt {
            Ok(p) => p,
            Err(e) => return Err((req, e)),
        };
        let id = format!("lithium-{}", self.next_id.fetch_add(1, Ordering::Relaxed));
        let created = now().0;
        let mut session = self.session.lock().unwrap_or_else(PoisonError::into_inner);
        let usage = |g: &Generation| {
            json!({
                "prompt_tokens": g.stats.prompt_tokens,
                "completion_tokens": g.stats.generated_tokens,
                "total_tokens": g.stats.prompt_tokens + g.stats.generated_tokens,
                "prompt_tokens_details": {"cached_tokens": g.stats.cached_tokens},
            })
        };
        let reason = |f| match f {
            FinishReason::MaxTokens | FinishReason::ContextFull => "length",
            FinishReason::Stop | FinishReason::Cancelled => "stop",
        };
        if !b.stream {
            return match session.generate(&prompt, &opts, &mut |_| true) {
                Ok(g) => {
                    let mut choice = json!({"index": 0, "finish_reason": reason(g.finish)});
                    if chat {
                        choice["message"] = json!({"role": "assistant", "content": g.text});
                    } else {
                        choice["text"] = json!(g.text);
                    }
                    let object = if chat {
                        "chat.completion"
                    } else {
                        "text_completion"
                    };
                    Ok(Some((
                        req,
                        json!({
                            "id": id, "object": object, "created": created, "model": self.name(),
                            "choices": [choice], "usage": usage(&g), "lithium": g.stats,
                        }),
                    )))
                }
                Err(e) => Err((req, e.into())),
            };
        }

        let object = if chat {
            "chat.completion.chunk"
        } else {
            "text_completion"
        };
        let chunk = |text: Option<&str>, finish: Option<&str>| {
            let mut choice = json!({"index": 0, "finish_reason": finish});
            if chat {
                choice["delta"] = text.map_or(json!({}), |t| json!({"content": t}));
            } else {
                choice["text"] = json!(text.unwrap_or(""));
            }
            json!({
                "id": id, "object": object, "created": created, "model": self.name(),
                "choices": [choice],
            })
        };
        let mut out = req.into_writer();
        let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nTransfer-Encoding: chunked\r\n\r\n";
        if out.write_all(head.as_bytes()).is_err() {
            return Ok(None);
        }
        // A failed write means that the client is gone, which stops the generation.
        let mut send = |v: &str| -> bool {
            // One HTTP chunk per event: "data: ", the value and two line ends.
            write!(out, "{:x}\r\ndata: {v}\n\n\r\n", v.len() + 8)
                .and_then(|()| out.flush())
                .is_ok()
        };
        let result = session.generate(&prompt, &opts, &mut |t| {
            send(&chunk(Some(t), None).to_string())
        });
        match result {
            Ok(g) => {
                let mut last = chunk(None, Some(reason(g.finish)));
                last["usage"] = usage(&g);
                let _ = send(&last.to_string()) && send("[DONE]");
            }
            Err(e) => {
                send(
                    &json!({"error": {"type": "inference_error", "message": e.to_string()}})
                        .to_string(),
                );
            }
        }
        // The empty chunk ends the response; the connection stays open for the next request.
        let _ = out.write_all(b"0\r\n\r\n").and_then(|()| out.flush());
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn local_hosts() {
        for h in [
            "localhost",
            "localhost:8088",
            "127.0.0.1:1",
            "[::1]:8088",
            "[::1]",
        ] {
            assert!(super::is_local(h), "{h}");
        }
        for h in [
            "evil.example",
            "localhost.evil.example:8088",
            "127.0.0.1.evil.example",
            "192.168.1.2:80",
            "",
        ] {
            assert!(!super::is_local(h), "{h}");
        }
    }
}
