//! Safe facade with JSON in and out. The C ABI and the JNI bindings are thin layers over it, so
//! every SDK sees the same behaviour.

use std::path::PathBuf;
use std::sync::{Arc, Mutex, PoisonError};

use lithium_core::backend::CancelToken;
use lithium_core::memory::PressureLevel;
use lithium_core::registry::{Progress, Registry};
use lithium_core::storage::Gguf;
use lithium_core::{
    ChatMessage, Engine, EngineConfig, GenerateOptions, Generation, LoadedModel, Request, Session,
    hardware,
};
use serde::Deserialize;
use serde::de::DeserializeOwned;
use serde_json::{Value, json};

/// Error text for the caller.
pub type Result<T> = std::result::Result<T, String>;

fn text(e: impl std::fmt::Display) -> String {
    e.to_string()
}

/// Empty input means defaults.
fn parse<T: DeserializeOwned>(json: &str) -> Result<T> {
    let json = if json.trim().is_empty() { "{}" } else { json };
    serde_json::from_str(json).map_err(|e| format!("invalid JSON argument: {e}"))
}

#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct Config {
    home: Option<PathBuf>,
    memory_limit: Option<u64>,
}

#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct Params {
    model: Option<String>,
    query: Option<String>,
    limit: Option<usize>,
    path: Option<PathBuf>,
    name: Option<String>,
    level: Option<String>,
    request: Request,
}

impl Params {
    fn model(&self) -> Result<&str> {
        self.model
            .as_deref()
            .ok_or_else(|| "`model` is missing".into())
    }
}

pub struct ApiEngine(Engine);

impl ApiEngine {
    /// `config`: `{"home": path, "memory_limit": bytes}`, both optional.
    pub fn new(config: &str) -> Result<Self> {
        let c: Config = parse(config)?;
        let mut e = EngineConfig::default();
        if let Some(h) = c.home {
            e.home = h;
        }
        e.memory_limit = c.memory_limit;
        Engine::new(e).map(Self).map_err(text)
    }

    /// Everything that needs no callback. See docs/sdk/c.md for methods and parameters.
    pub fn call(&self, method: &str, params: &str) -> Result<Value> {
        let e = &self.0;
        let r = e.registry();
        let p: Params = parse(params)?;
        Ok(match method {
            "device.inspect" => json!({
                "hardware": e.hardware(),
                "memory": hardware::memory_now(),
                "power": hardware::power_state(),
                "devices": e.devices(),
                "backend": e.capabilities(),
                "budget": e.budget(),
                "profile": e.profile(),
            }),
            "device.benchmark" => json!(e.benchmark_device().map_err(text)?),
            "engine.status" => json!({
                "version": env!("CARGO_PKG_VERSION"),
                "budget": e.budget(),
                "process": lithium_core::memory::process_memory(),
                "pressure": format!("{:?}", e.pressure()).to_lowercase(),
                "models": e.loaded(),
            }),
            "engine.relieve_pressure" => {
                e.relieve_pressure(match p.level.as_deref() {
                    Some("warning") => PressureLevel::Warning,
                    Some("critical") => PressureLevel::Critical,
                    _ => return Err("`level` must be `warning` or `critical`".into()),
                });
                Value::Null
            }
            "models.catalog" => json!(Registry::catalog()),
            "models.search" => {
                let q = p.query.as_deref().ok_or("`query` is missing")?;
                json!(r.search(q, p.limit.unwrap_or(20)).map_err(text)?)
            }
            "models.list" => json!(r.list().map_err(text)?),
            "models.inspect" => {
                let gguf = match r.locate(p.model()?) {
                    Ok(path) => Gguf::open(&path).map_err(text)?,
                    Err(_) => {
                        let m = r.resolve(p.model()?).map_err(text)?;
                        r.inspect_remote(&m).map_err(text)?
                    }
                };
                let plan = e.plan(&gguf, &p.request);
                json!({
                    "model": gguf.summary(),
                    "compatibility": e.compatibility(&gguf),
                    "problem": plan.as_ref().err().map(text),
                    "plan": plan.ok(),
                })
            }
            "models.import" => {
                let path = p.path.as_deref().ok_or("`path` is missing")?;
                json!(r.import(path, p.name.as_deref()).map_err(text)?)
            }
            "models.remove" => {
                r.remove(p.model()?).map_err(text)?;
                Value::Null
            }
            "models.verify" => {
                r.verify(p.model()?).map_err(text)?;
                Value::Null
            }
            "models.unload" => json!(e.unload(p.model()?)),
            _ => return Err(format!("unknown method `{method}`")),
        })
    }

    /// Download a model. `progress` gets done and total bytes and returns false to stop; a later
    /// call resumes.
    pub fn download(
        &self,
        model: &str,
        progress: &mut dyn FnMut(u64, u64) -> bool,
    ) -> Result<Value> {
        let r = self.0.registry();
        let m = r.resolve(model).map_err(text)?;
        let mut f = |p: Progress| progress(p.done, p.total);
        Ok(json!(r.download(&m, &mut f).map_err(text)?))
    }

    /// Load an installed model id or a file. `request` holds the fields of [`Request`].
    pub fn load(&self, model: &str, request: &str) -> Result<ApiModel> {
        let req: Request = parse(request)?;
        self.0.load(model, &req).map(ApiModel).map_err(text)
    }
}

pub struct ApiModel(Arc<LoadedModel>);

impl ApiModel {
    pub fn plan(&self) -> Value {
        json!(self.0.plan())
    }

    pub fn session(&self) -> Result<ApiSession> {
        let s = self.0.session().map_err(text)?;
        Ok(ApiSession {
            cancel: s.cancel_token(),
            inner: Mutex::new(s),
        })
    }
}

#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct Input {
    /// The next user message. The session keeps the conversation.
    message: Option<String>,
    /// A whole conversation, for applications that keep the history themselves.
    messages: Option<Vec<ChatMessage>>,
    /// Text that is continued without a chat template.
    prompt: Option<String>,
    options: GenerateOptions,
}

pub struct ApiSession {
    inner: Mutex<Session>,
    cancel: CancelToken,
}

impl ApiSession {
    fn lock(&self) -> std::sync::MutexGuard<'_, Session> {
        self.inner.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// `input` has one of `message`, `messages` and `prompt`, and optional `options`.
    pub fn generate(&self, input: &str, on_text: &mut dyn FnMut(&str) -> bool) -> Result<Value> {
        let i: Input = parse(input)?;
        let mut s = self.lock();
        let g = match (&i.message, &i.messages, &i.prompt) {
            (Some(m), None, None) => s.chat(m, &i.options, on_text),
            (None, Some(m), None) => s.complete_chat(m, &i.options, on_text),
            (None, None, Some(p)) => s.generate(p, &i.options, on_text),
            _ => return Err("pass exactly one of `message`, `messages` and `prompt`".into()),
        };
        g.map(|g| result(&g)).map_err(text)
    }

    pub fn embed(&self, input: &str) -> Result<Value> {
        Ok(json!(self.lock().embed(input).map_err(text)?))
    }

    /// Stop a running generation. Safe from any thread.
    pub fn cancel(&self) {
        self.cancel.cancel();
    }

    /// Forget the conversation.
    pub fn reset(&self) {
        self.lock().reset();
    }

    pub fn save(&self, path: &str) -> Result<()> {
        self.lock().save(path.as_ref()).map_err(text)
    }

    pub fn restore(&self, path: &str) -> Result<()> {
        self.lock().restore(path.as_ref()).map_err(text)
    }
}

fn result(g: &Generation) -> Value {
    let s = &g.stats;
    json!({
        "text": g.text,
        "finish": g.finish,
        "stats": {
            "prompt_tokens": s.prompt_tokens,
            "cached_tokens": s.cached_tokens,
            "generated_tokens": s.generated_tokens,
            "first_token_ms": s.first_token.as_secs_f64() * 1e3,
            "prefill_tok_s": s.prefill_tok_s(),
            "decode_tok_s": s.decode_tok_s(),
            "expert_cache": s.moe,
        },
    })
}
