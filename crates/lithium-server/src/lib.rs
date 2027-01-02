//! A local server that speaks a subset of the OpenAI API.
//!
//! Security defaults: it listens on loopback only, sends no CORS headers, and requires a JSON
//! content type, so a web page in the user's browser can neither read answers nor trigger work.
//! Without an API key it also insists on a local `Host`, which stops pages that point their own
//! domain at 127.0.0.1 (DNS rebinding).

mod chats;
mod documents;

use std::io::{Read, Write};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, TryLockError};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use lithium_core::{
    CancelToken, ChatMessage, Engine, Error, FinishReason, GenerateOptions, Generation,
    LoadedModel, SamplingParams, Session,
};
use serde::Deserialize;
use serde_json::{Value, json};
use tiny_http::{Header, Method, Request, Response, Server};

use chats::Chats;
pub use chats::ChatsConfig;
use documents::Documents;
pub use documents::DocumentsConfig;

const MAX_BODY: u64 = 8 << 20;

#[derive(Debug, thiserror::Error)]
pub enum ServerError {
    #[error("cannot listen on {0}: {1}")]
    Bind(String, String),
    #[error(transparent)]
    Engine(#[from] Error),
    #[error("documents: {0}")]
    Documents(#[from] lithium_documents::Error),
    #[error("states of chats: {0}")]
    Chats(std::io::Error),
}

#[derive(Clone, Debug)]
pub struct ServerConfig {
    pub address: String,
    /// Required as a bearer token if set.
    pub api_key: Option<String>,
    /// Connections served at the same time. Generations still run one after another.
    pub workers: usize,
    /// Answer questions about documents, with a page for it.
    pub documents: Option<DocumentsConfig>,
    /// Keep the states of chats on disk, so that chats that take turns are not read again.
    pub chats: Option<ChatsConfig>,
}

struct Shared {
    engine: Arc<Engine>,
    model: Arc<LoadedModel>,
    /// One KV cache. Requests queue here; prefix reuse makes multi-turn chats cheap.
    session: Mutex<Session>,
    /// Requests that wait for the session. Preparing documents makes way for them.
    waiting: AtomicU64,
    /// Whether documents are being prepared at this moment, and how to interrupt it.
    preparing: Mutex<bool>,
    cancel: CancelToken,
    documents: Option<Documents>,
    /// Locked only by whoever holds the session.
    chats: Option<Mutex<Chats>>,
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
        let session = model.session()?;
        let documents = config
            .documents
            .as_ref()
            .map(|c| Documents::open(c, &model))
            .transpose()?;
        let chats = match &config.chats {
            Some(c) => {
                let chats = Chats::open(c, model.state_key()?).map_err(ServerError::Chats)?;
                Some(Mutex::new(chats))
            }
            None => None,
        };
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
                cancel: session.cancel_token(),
                session: Mutex::new(session),
                waiting: AtomicU64::new(0),
                preparing: Mutex::new(false),
                documents,
                chats,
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
            if let Some(d) = &self.shared.documents {
                d.start();
                s.spawn(|| self.shared.prepare(d));
            }
            for _ in 0..self.workers {
                s.spawn(|| {
                    while let Ok(req) = self.http.recv() {
                        self.shared.handle(req);
                    }
                    if let Some(d) = &self.shared.documents {
                        d.stop();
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

/// A page that holds no data itself.
fn page(req: Request, html: &str) {
    let mut r = Response::from_string(html);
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

/// The type a POST must have. A web page cannot send either of them to another site without asking first.
fn type_for(path: &str) -> &'static str {
    match path {
        "/v1/lithium/documents" => "application/octet-stream",
        _ => "application/json",
    }
}

/// Server-sent events in a chunked response.
struct Events(Box<dyn Write + Send>);

impl Events {
    fn begin(req: Request) -> Option<Self> {
        let mut out = req.into_writer();
        let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nTransfer-Encoding: chunked\r\n\r\n";
        out.write_all(head.as_bytes()).ok()?;
        Some(Self(out))
    }

    /// False means that the client is gone.
    fn send(&mut self, v: &str) -> bool {
        // One HTTP chunk per event: "data: ", the value and two line ends.
        write!(self.0, "{:x}\r\ndata: {v}\n\n\r\n", v.len() + 8)
            .and_then(|()| self.0.flush())
            .is_ok()
    }

    /// The empty chunk ends the response; the connection stays open for the next request.
    fn end(mut self) {
        let _ = self.0.write_all(b"0\r\n\r\n").and_then(|()| self.0.flush());
    }
}

/// Compare without revealing through timing how much of the key matched.
fn same_key(a: &str, b: &str) -> bool {
    a.len() == b.len() && a.bytes().zip(b.bytes()).fold(0, |x, (a, b)| x | (a ^ b)) == 0
}

impl Shared {
    fn handle(&self, mut req: Request) {
        if req.method() == &Method::Get && req.url() == "/" && self.api_key.is_none() {
            return match self.documents {
                Some(_) => page(req, include_str!("documents.html")),
                None => page(req, include_str!("demo.html")),
            };
        }
        let path = req.url().split('?').next().unwrap_or("").to_owned();
        tracing::debug!("{} {path}", req.method());
        let checked = self.check(&req, &path);
        if let (Some(d), Some(rest)) = (&self.documents, path.strip_prefix("/v1/lithium/documents"))
        {
            return match checked {
                Ok(()) => self.documents(d, req, rest),
                Err(e) => Self::fail(req, e),
            };
        }
        let result = checked.and_then(|()| {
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
            && !header(req, "Content-Type").is_some_and(|c| c.starts_with(type_for(path)))
        {
            return Err(ApiError(
                415,
                "invalid_request_error",
                format!("Content-Type must be {}", type_for(path)),
            ));
        }
        Ok(())
    }

    /// The session, for a request. Stops preparing documents if that is what it is busy with.
    fn session(&self) -> MutexGuard<'_, Session> {
        self.waiting.fetch_add(1, Ordering::AcqRel);
        // Again and again, because a cancellation just before the start of an evaluation has no effect.
        // `preparing` is held meanwhile, so that it cannot hit another request.
        while self.documents.is_some()
            && matches!(self.session.try_lock(), Err(TryLockError::WouldBlock))
        {
            let preparing = self
                .preparing
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            if *preparing {
                self.cancel.cancel();
            }
            drop(preparing);
            std::thread::sleep(Duration::from_millis(5));
        }
        let s = self.session.lock().unwrap_or_else(PoisonError::into_inner);
        self.waiting.fetch_sub(1, Ordering::AcqRel);
        s
    }

    fn bytes(req: &mut Request, limit: u64) -> Result<Vec<u8>, ApiError> {
        let mut data = Vec::new();
        req.as_reader()
            .take(limit + 1)
            .read_to_end(&mut data)
            .map_err(|e| ApiError(400, "invalid_request_error", e.to_string()))?;
        if data.len() as u64 > limit {
            return Err(ApiError(
                413,
                "invalid_request_error",
                "body too large".into(),
            ));
        }
        Ok(data)
    }

    fn body(req: &mut Request) -> Result<Body, ApiError> {
        let bad = |m: String| ApiError(400, "invalid_request_error", m);
        let text = Self::bytes(req, MAX_BODY)?;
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
        let mut s = self.session();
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
        let prompt = prompt.and_then(|p| {
            let tokens = self.model.backend().tokenize(&p, true);
            tokens.map_err(|e| ApiError::from(Error::from(e)))
        });
        let prompt = match prompt {
            Ok(p) => p,
            Err(e) => return Err((req, e)),
        };
        let id = format!("lithium-{}", self.next_id.fetch_add(1, Ordering::Relaxed));
        let created = now().0;
        let mut session = self.session();
        // A prompt that is too long is refused, and then the current chat can stay.
        if let Some(chats) = &self.chats
            && prompt.len() < self.model.plan().session.context as usize
        {
            let mut chats = chats.lock().unwrap_or_else(PoisonError::into_inner);
            chats.switch(&mut session, &prompt);
        }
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
            return match session.generate_tokens(&prompt, &opts, &mut |_| true) {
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
        let Some(mut out) = Events::begin(req) else {
            return Ok(None);
        };
        let result = session.generate_tokens(&prompt, &opts, &mut |t| {
            out.send(&chunk(Some(t), None).to_string())
        });
        match result {
            Ok(g) => {
                let mut last = chunk(None, Some(reason(g.finish)));
                last["usage"] = usage(&g);
                let _ = out.send(&last.to_string()) && out.send("[DONE]");
            }
            Err(e) => {
                out.send(
                    &json!({"error": {"type": "inference_error", "message": e.to_string()}})
                        .to_string(),
                );
            }
        }
        out.end();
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
