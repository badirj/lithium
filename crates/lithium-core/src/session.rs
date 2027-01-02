use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use lithium_backend::{
    BackendError, CancelToken, ChatMessage, MoeStats, SamplingParams, Session as BackendSession,
    SessionMemory, Token,
};
use lithium_hardware::{ThermalState, power_state};
use lithium_memory::Reservation;
use lithium_planner::thermal_threads;
use serde::Serialize;

use crate::draft::Drafter;
use crate::engine::LoadedModel;
use crate::saved::{self, Trailer};
use crate::text::TextStream;
use crate::{Error, Result};

/// Tokens between two looks at the thermal state.
const THERMAL_INTERVAL: u32 = 32;

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct GenerateOptions {
    pub max_tokens: u32,
    pub sampling: SamplingParams,
    /// Generation ends before any of these strings.
    pub stop: Vec<String>,
    /// Ignore the end-of-text token. For benchmarks that need a fixed length.
    pub ignore_end: bool,
}

impl Default for GenerateOptions {
    fn default() -> Self {
        Self {
            max_tokens: 512,
            sampling: SamplingParams::default(),
            stop: Vec::new(),
            ignore_end: false,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum FinishReason {
    /// The model ended its answer or a stop string was found.
    Stop,
    MaxTokens,
    ContextFull,
    Cancelled,
}

#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct GenerationStats {
    pub prompt_tokens: u32,
    /// Prompt tokens that were still in the KV cache from the previous call.
    pub cached_tokens: u32,
    pub generated_tokens: u32,
    /// Tokens guessed from the text, and how many of them the model confirmed.
    pub drafted_tokens: u32,
    pub accepted_tokens: u32,
    #[serde(serialize_with = "millis")]
    pub prefill: Duration,
    /// From the start of the call to the first token.
    #[serde(serialize_with = "millis")]
    pub first_token: Duration,
    /// Time spent on tokens after the first.
    #[serde(serialize_with = "millis")]
    pub decode: Duration,
    /// Fewest threads used because of heat; 0 if never reduced.
    pub throttled_threads: u32,
    /// Expert cache activity of this call.
    pub moe: Option<MoeStats>,
}

fn millis<S: serde::Serializer>(d: &Duration, s: S) -> std::result::Result<S::Ok, S::Error> {
    s.serialize_f64(d.as_secs_f64() * 1e3)
}

impl GenerationStats {
    pub fn prefill_tok_s(&self) -> f64 {
        f64::from(self.prompt_tokens - self.cached_tokens) / self.prefill.as_secs_f64().max(1e-9)
    }
    pub fn decode_tok_s(&self) -> f64 {
        f64::from(self.generated_tokens.saturating_sub(1)) / self.decode.as_secs_f64().max(1e-9)
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct Generation {
    pub text: String,
    pub finish: FinishReason,
    pub stats: GenerationStats,
}

/// A conversation or text sequence on a loaded model.
///
/// Prompts are compared with what is already in the KV cache, and only the part after the common
/// prefix is evaluated. Sending a growing conversation therefore costs only its new messages.
pub struct Session {
    inner: Box<dyn BackendSession>,
    model: Arc<LoadedModel>,
    /// Tokens whose state is in the KV cache.
    cached: Vec<Token>,
    history: Vec<ChatMessage>,
    cancel: CancelToken,
    threads: (u32, u32),
    _reservations: Vec<Reservation>,
}

impl Session {
    pub(crate) fn new(
        inner: Box<dyn BackendSession>,
        model: Arc<LoadedModel>,
        cancel: CancelToken,
        reservations: Vec<Reservation>,
    ) -> Self {
        let cfg = &model.plan().session;
        Self {
            threads: (cfg.threads, cfg.threads_batch),
            inner,
            model,
            cached: Vec::new(),
            history: Vec::new(),
            cancel,
            _reservations: reservations,
        }
    }

    /// Token that stops a running call from another thread. The next call starts fresh.
    pub fn cancel_token(&self) -> CancelToken {
        self.cancel.clone()
    }

    pub fn model(&self) -> &Arc<LoadedModel> {
        &self.model
    }

    /// Override the planned thread counts for generation and prompt processing.
    pub fn set_threads(&mut self, threads: u32, threads_batch: u32) {
        self.threads = (threads.max(1), threads_batch.max(1));
        self.inner.set_threads(self.threads.0, self.threads.1);
    }

    pub fn memory(&self) -> SessionMemory {
        self.inner.memory()
    }

    pub fn history(&self) -> &[ChatMessage] {
        &self.history
    }

    /// Replace the conversation that [`Self::chat`] continues, for example to begin with a system
    /// message.
    pub fn set_history(&mut self, history: Vec<ChatMessage>) {
        self.history = history;
    }

    /// Write the conversation and its state to a file, so that [`Self::restore`] can continue it later.
    /// The size grows with the text; a file at `path` is replaced once the new one is complete.
    ///
    /// The file contains the conversation in readable form. Keep it where only the user can read it.
    pub fn save(&mut self, path: &Path) -> Result<()> {
        if self.cached.is_empty() {
            return Err(Error::SavedSession("there is no conversation yet".into()));
        }
        let trailer = Trailer {
            key: self.model.key()?,
            tokens: self.cached.len(),
            history: self.history.clone(),
        };
        let (inner, cached) = (&mut self.inner, &self.cached);
        saved::write(path, &trailer, |p| Ok(inner.save(p, cached)?))
    }

    /// Continue a conversation from a file of [`Self::save`]. The answers are the same as if the session
    /// had never ended. Needs the same model file, KV cache type and version of Lithium's backend, and a
    /// context that is large enough. After an error the session is empty.
    pub fn restore(&mut self, path: &Path) -> Result<()> {
        self.reset();
        let t = saved::read(path)?;
        let key = self.model.key()?;
        if t.key.model != key.model {
            return Err(Error::SavedSession("it belongs to another model".into()));
        }
        if t.key != key {
            return Err(Error::SavedSession(format!(
                "it was made with llama.cpp {} and a {:?} KV cache, not with {} and {:?}",
                t.key.backend, t.key.kv_type, key.backend, key.kv_type
            )));
        }
        if t.tokens > self.inner.context_size() as usize {
            return Err(BackendError::ContextFull.into());
        }
        let model = self.model.clone();
        let _busy = model.busy();
        match self.inner.restore(path, t.tokens) {
            Ok(tokens) => self.cached = tokens,
            Err(e) => {
                self.inner.truncate(0);
                return Err(e.into());
            }
        }
        self.history = t.history;
        Ok(())
    }

    /// Tokens whose state is in the KV cache.
    pub fn tokens(&self) -> &[Token] {
        &self.cached
    }

    /// How many tokens at the start of `prompt` are in the KV cache, and whether the cache holds more than
    /// those. Backends that cannot rewind have to read a prompt again if it does.
    pub fn cached(&self, prompt: &[Token]) -> (usize, bool) {
        let n = self
            .cached
            .iter()
            .zip(prompt)
            .take_while(|(a, b)| a == b)
            .count();
        (n, n < self.cached.len())
    }

    /// Forget the conversation and the KV cache.
    pub fn reset(&mut self) {
        self.history.clear();
        self.cached.clear();
        self.inner.truncate(0);
    }

    /// Add a user message to the conversation and generate the answer.
    pub fn chat(
        &mut self,
        message: &str,
        opts: &GenerateOptions,
        on_text: &mut dyn FnMut(&str) -> bool,
    ) -> Result<Generation> {
        self.history.push(ChatMessage {
            role: "user".into(),
            content: message.into(),
        });
        let messages = self.history.clone();
        match self.complete_chat(&messages, opts, on_text) {
            Ok(g) => {
                self.history.push(ChatMessage {
                    role: "assistant".into(),
                    content: g.text.clone(),
                });
                Ok(g)
            }
            Err(e) => {
                self.history.pop();
                Err(e)
            }
        }
    }

    /// Generate the answer to a whole conversation, without touching the session's own history.
    pub fn complete_chat(
        &mut self,
        messages: &[ChatMessage],
        opts: &GenerateOptions,
        on_text: &mut dyn FnMut(&str) -> bool,
    ) -> Result<Generation> {
        let prompt = self.model.backend().format_chat(messages)?;
        self.generate(&prompt, opts, on_text)
    }

    /// Continue `prompt`. `on_text` receives text as it is produced and returns false to stop.
    pub fn generate(
        &mut self,
        prompt: &str,
        opts: &GenerateOptions,
        on_text: &mut dyn FnMut(&str) -> bool,
    ) -> Result<Generation> {
        let tokens = self.model.backend().tokenize(prompt, true)?;
        self.generate_tokens(&tokens, opts, on_text)
    }

    pub fn generate_tokens(
        &mut self,
        prompt: &[Token],
        opts: &GenerateOptions,
        on_text: &mut dyn FnMut(&str) -> bool,
    ) -> Result<Generation> {
        self.cancel.reset();
        let model = self.model.clone();
        let _busy = model.busy();
        let result = self.run(prompt, opts, on_text);
        if result.is_err() {
            // After a failed evaluation the KV cache is in an unknown state.
            self.cached.clear();
            self.inner.truncate(0);
        }
        result
    }

    fn run(
        &mut self,
        prompt: &[Token],
        opts: &GenerateOptions,
        on_text: &mut dyn FnMut(&str) -> bool,
    ) -> Result<Generation> {
        let model = self.model.clone();
        let backend = model.backend();
        let moe_before = backend.moe_stats();
        let start = Instant::now();
        let mut stats = GenerationStats {
            prompt_tokens: prompt.len() as u32,
            ..Default::default()
        };
        if prompt.is_empty() {
            return Err(BackendError::Decode("the prompt is empty".into()).into());
        }
        if prompt.len() >= self.inner.context_size() as usize {
            return Err(BackendError::ContextFull.into());
        }
        self.inner.set_sampling(&opts.sampling)?;

        let common = self.cached(prompt).0;
        // The last prompt token is always evaluated, because its logits are needed.
        let mut keep = common.min(prompt.len() - 1);
        if keep < self.cached.len() && !self.inner.truncate(keep as u32) {
            keep = 0;
        }
        self.cached.truncate(keep);
        stats.cached_tokens = keep as u32;

        let mut finish = FinishReason::MaxTokens;
        let mut text = String::new();
        let mut stream = TextStream::new(&opts.stop);
        let batch = model.plan().session.batch as usize;
        for chunk in prompt[keep..].chunks(batch) {
            match self.inner.decode(chunk, self.cached.len() as u32, false) {
                Ok(()) => self.cached.extend_from_slice(chunk),
                Err(BackendError::Cancelled) => {
                    self.inner.truncate(self.cached.len() as u32);
                    finish = FinishReason::Cancelled;
                    break;
                }
                Err(e) => return Err(Error::from(e)),
            }
        }
        stats.prefill = start.elapsed();

        let (planned, planned_batch) = self.threads;
        let mut threads = planned;
        let mut decode_start = start;
        let longest_draft = if backend.info().can_rewind {
            model.plan().session.max_outputs.saturating_sub(1) as usize
        } else {
            0
        };
        if longest_draft > 0 {
            // A draft is a small batch. More threads than cores, which can be best for prompts,
            // sometimes stalled one for most of a second.
            self.inner.set_threads(planned, planned);
        }
        let mut drafter = Drafter::new(longest_draft, prompt);
        // Tokens evaluated ahead of time, and how many of them turned out right.
        let mut draft: Vec<Token> = Vec::new();
        let mut accepted = 0;
        let mut round: Option<Duration> = None;
        while finish == FinishReason::MaxTokens && stats.generated_tokens < opts.max_tokens {
            if self.cancel.is_cancelled() {
                finish = FinishReason::Cancelled;
                break;
            }
            let token = match draft.len() {
                0 => self.inner.sample()?,
                _ => self.inner.sample_at(accepted)?,
            };
            stats.generated_tokens += 1;
            if stats.generated_tokens == 1 {
                stats.first_token = start.elapsed();
                decode_start = Instant::now();
            } else {
                stats.decode = decode_start.elapsed();
            }
            if backend.is_end(token) && !opts.ignore_end {
                finish = FinishReason::Stop;
                break;
            }
            let piece = stream.push(&backend.token_bytes(token));
            text.push_str(&piece);
            if !piece.is_empty() && !on_text(&piece) {
                finish = FinishReason::Cancelled;
                break;
            }
            if stream.stopped {
                finish = FinishReason::Stop;
                break;
            }
            if stats.generated_tokens == opts.max_tokens {
                break;
            }
            if self.cached.len() >= self.inner.context_size() as usize {
                finish = FinishReason::ContextFull;
                break;
            }
            if stats.generated_tokens.is_multiple_of(THERMAL_INTERVAL) {
                let state = power_state().thermal;
                let wanted = thermal_threads(planned, state);
                if wanted != threads {
                    tracing::info!(?state, threads = wanted, "adjusting threads to heat");
                    self.inner.set_threads(wanted, wanted);
                    threads = wanted;
                    if state >= ThermalState::Serious {
                        stats.throttled_threads = match stats.throttled_threads {
                            0 => wanted,
                            t => t.min(wanted),
                        };
                    }
                }
            }
            drafter.push(token);
            if draft.get(accepted) == Some(&token) {
                self.cached.push(token);
                accepted += 1;
                stats.accepted_tokens += 1;
                continue;
            }
            if accepted < draft.len() {
                self.inner.truncate(self.cached.len() as u32);
            }
            let began = Instant::now();
            // The time of a round counts once it is known how much of the draft was right.
            if let Some(took) = round.take() {
                tracing::debug!(?took, drafted = draft.len(), accepted, "evaluated");
                drafter.record(took, draft.len(), accepted);
            }
            let left = (opts.max_tokens - stats.generated_tokens).saturating_sub(1) as usize;
            let room = (self.inner.context_size() as usize).saturating_sub(self.cached.len() + 1);
            draft = drafter.propose(left.min(room));
            accepted = 0;
            stats.drafted_tokens += draft.len() as u32;
            let batch: Vec<Token> = std::iter::once(token)
                .chain(draft.iter().copied())
                .collect();
            match self
                .inner
                .decode(&batch, self.cached.len() as u32, !draft.is_empty())
            {
                Ok(()) => self.cached.push(token),
                Err(BackendError::Cancelled) => {
                    self.inner.truncate(self.cached.len() as u32);
                    draft.clear();
                    finish = FinishReason::Cancelled;
                }
                Err(e) => return Err(e.into()),
            }
            round = Some(began.elapsed());
        }
        if accepted < draft.len() {
            self.inner.truncate(self.cached.len() as u32);
        }
        if threads != planned || longest_draft > 0 {
            self.inner.set_threads(planned, planned_batch);
        }
        let rest = stream.finish();
        if !rest.is_empty() {
            text.push_str(&rest);
            on_text(&rest);
        }
        stats.moe = backend
            .moe_stats()
            .zip(moe_before)
            .map(|(now, before)| now.since(&before));
        Ok(Generation {
            text,
            finish,
            stats,
        })
    }

    /// Embedding of a text, normalised to length 1. The model must have been loaded with
    /// `embeddings` set in the request.
    pub fn embed(&mut self, text: &str) -> Result<Vec<f32>> {
        let tokens = self.model.backend().tokenize(text, true)?;
        let model = self.model.clone();
        let _busy = model.busy();
        self.cached.clear();
        self.inner.truncate(0);
        if tokens.len() > self.model.plan().session.micro_batch as usize {
            return Err(BackendError::ContextFull.into());
        }
        self.inner.decode(&tokens, 0, false)?;
        let e = self
            .inner
            .embedding()
            .ok_or_else(|| BackendError::Unsupported("embeddings".into()))?;
        let norm = e.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
        let out = e.iter().map(|x| x / norm).collect();
        self.inner.truncate(0);
        Ok(out)
    }
}
