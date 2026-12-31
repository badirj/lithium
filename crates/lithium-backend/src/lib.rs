//! The interface between Lithium and an inference backend.
//!
//! A backend turns a model file into a [`Model`], and a model into [`Session`]s that hold a KV
//! cache. Planning, budgets and scheduling live above this interface and work with any backend.

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

pub use lithium_moe::{ExpertStoreConfig, MoeStats, PolicyKind};
use serde::{Deserialize, Serialize};

pub type Token = i32;

#[derive(Debug, thiserror::Error)]
pub enum BackendError {
    #[error("cannot load model: {0}")]
    Load(String),
    #[error("cannot create session: {0}")]
    Session(String),
    #[error("inference failed: {0}")]
    Decode(String),
    #[error("the context is full")]
    ContextFull,
    #[error("cancelled")]
    Cancelled,
    #[error("not supported by this backend or model: {0}")]
    Unsupported(String),
}

pub type Result<T> = std::result::Result<T, BackendError>;

/// Cooperative cancellation, shared between the caller and a running evaluation.
#[derive(Clone, Debug, Default)]
pub struct CancelToken(Arc<AtomicBool>);

impl CancelToken {
    pub fn cancel(&self) {
        self.0.store(true, Ordering::Release);
    }
    pub fn reset(&self) {
        self.0.store(false, Ordering::Release);
    }
    pub fn is_cancelled(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }
}

/// How weights get from the file into memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LoadMode {
    /// Map the file. Clean pages can be dropped by the OS under pressure.
    Mmap,
    /// Copy weights into anonymous memory.
    Read,
}

/// Element type of the KV cache.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KvType {
    F16,
    Q8,
}

impl KvType {
    /// Bytes for `elements` values.
    pub fn bytes(self, elements: u64) -> u64 {
        match self {
            Self::F16 => elements * 2,
            Self::Q8 => elements * 34 / 32,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LoadConfig {
    /// Layers placed on the GPU; -1 means all.
    pub gpu_layers: i32,
    pub load_mode: LoadMode,
    /// Rearrange CPU weights for faster kernels. Repacked weights are copies in RAM.
    pub repack: bool,
    /// Stream experts from storage within a budget instead of loading all of them.
    pub expert_store: Option<ExpertStoreConfig>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionConfig {
    pub context: u32,
    pub batch: u32,
    pub micro_batch: u32,
    pub threads: u32,
    pub threads_batch: u32,
    /// How long idle worker threads spin before they sleep, 0 to 100. Spinning answers faster and
    /// costs energy.
    pub poll: u32,
    pub kv_type: KvType,
    pub embeddings: bool,
    /// Most tokens of one batch that can have logits. Each costs four bytes per vocabulary entry.
    pub max_outputs: u32,
    /// Bytes set aside for the KV cache and scratch memory of a model with streamed experts. The
    /// expert cache uses what the session does not need of it.
    #[serde(default)]
    pub reserved: u64,
    /// What the whole process may use, if somebody chose a limit. Where the system tells how much it
    /// counts, the expert cache shrinks before the limit is reached.
    #[serde(default)]
    pub process_limit: Option<u64>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SamplingParams {
    /// Zero or less selects the most likely token.
    pub temperature: f32,
    pub top_k: i32,
    pub top_p: f32,
    pub min_p: f32,
    pub repeat_penalty: f32,
    pub repeat_last_n: i32,
    pub seed: u32,
    /// GBNF grammar that constrains the output.
    pub grammar: Option<String>,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.7,
            top_k: 40,
            top_p: 0.95,
            min_p: 0.05,
            repeat_penalty: 1.0,
            repeat_last_n: 64,
            seed: 0,
            grammar: None,
        }
    }
}

impl SamplingParams {
    pub fn greedy() -> Self {
        Self {
            temperature: 0.0,
            ..Self::default()
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DeviceKind {
    Cpu,
    Gpu,
    IntegratedGpu,
    Accelerator,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ComputeDevice {
    pub name: String,
    pub description: String,
    pub kind: DeviceKind,
    pub memory_free: u64,
    pub memory_total: u64,
    /// The device uses the system's RAM, as in phones and Apple computers. What it allocates counts
    /// towards the memory budget.
    pub shares_ram: bool,
}

impl ComputeDevice {
    pub fn is_gpu(&self) -> bool {
        matches!(self.kind, DeviceKind::Gpu | DeviceKind::IntegratedGpu)
    }
}

/// What a backend can do. Callers check this instead of the backend's name.
#[derive(Clone, Debug, Serialize)]
pub struct Capabilities {
    pub name: &'static str,
    pub version: String,
    pub formats: Vec<&'static str>,
    pub kv_types: Vec<KvType>,
    pub gpu_offload: bool,
    pub expert_streaming: bool,
    pub embeddings: bool,
    pub grammar: bool,
    /// Instruction sets and options compiled in, as reported by the backend.
    pub build: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct ModelInfo {
    pub context_train: u32,
    pub embedding: u32,
    pub layers: u32,
    pub vocab: u32,
    pub experts: u32,
    pub parameters: u64,
    pub weight_bytes: u64,
    /// The KV cache can go back to any earlier position. Recurrent state cannot.
    pub can_rewind: bool,
}

/// Buffer sizes of a session as allocated, in bytes. `host_*` is everything in RAM, also when a GPU
/// that shares it did the allocation. Streamed experts are counted by [`MoeStats`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct SessionMemory {
    pub host_weights: u64,
    pub host_kv: u64,
    pub host_compute: u64,
    pub device_total: u64,
}

pub trait Backend: Send + Sync {
    fn capabilities(&self) -> Capabilities;
    fn devices(&self) -> Vec<ComputeDevice>;
    /// `progress` receives 0.0 to 1.0 and can return false to abort the load.
    fn load(
        &self,
        path: &Path,
        config: &LoadConfig,
        progress: &mut dyn FnMut(f32) -> bool,
    ) -> Result<Arc<dyn Model>>;
}

pub trait Model: Send + Sync {
    fn info(&self) -> &ModelInfo;
    fn tokenize(&self, text: &str, add_special: bool) -> Result<Vec<Token>>;
    /// Bytes of one token. A character may span several tokens.
    fn token_bytes(&self, token: Token) -> Vec<u8>;
    fn is_end(&self, token: Token) -> bool;
    /// Format a conversation with the model's own template, ready for the assistant's answer.
    fn format_chat(&self, messages: &[ChatMessage]) -> Result<String>;
    fn new_session(
        self: Arc<Self>,
        config: &SessionConfig,
        cancel: CancelToken,
    ) -> Result<Box<dyn Session>>;
    /// Expert cache counters, if experts are streamed.
    fn moe_stats(&self) -> Option<MoeStats> {
        None
    }
    /// Change the memory limit of the expert cache and return the limit in effect. It cannot go
    /// below the size of one layer. Blocks while an evaluation loads experts.
    fn resize_expert_cache(&self, _budget: u64) -> Result<u64> {
        Err(BackendError::Unsupported("expert cache".into()))
    }
    fn moe_trace(&self) -> Option<lithium_moe::sim::Trace> {
        None
    }
}

/// One sequence with its KV cache.
pub trait Session: Send {
    fn context_size(&self) -> u32;
    fn memory(&self) -> SessionMemory;
    /// Evaluate `tokens` starting at `position`. Logits are kept for the last token, or for all.
    fn decode(&mut self, tokens: &[Token], position: u32, all_logits: bool) -> Result<()>;
    /// Logits of the token at `index` in the last batch.
    fn logits(&self, index: usize) -> Option<&[f32]>;
    fn embedding(&self) -> Option<&[f32]>;
    fn set_sampling(&mut self, params: &SamplingParams) -> Result<()>;
    /// Pick the next token from the last logits.
    fn sample(&mut self) -> Result<Token>;
    /// Pick a token from the logits of the token at `index` in the last batch. Sampling advances
    /// the sampler, so call this in the order of the text.
    fn sample_at(&mut self, index: usize) -> Result<Token>;
    /// Forget everything from `position` on. False if the model cannot rewind; the session is then
    /// empty.
    fn truncate(&mut self, position: u32) -> bool;
    /// Write the state of the sequence and its tokens to a new file.
    fn save(&mut self, _path: &Path, _tokens: &[Token]) -> Result<()> {
        Err(BackendError::Unsupported("saving a session".into()))
    }
    /// Replace the sequence by one that [`Self::save`] has written, and return its tokens. The caller has
    /// checked that the file is intact and was written with the same model and settings. Data may follow
    /// the state in the file.
    fn restore(&mut self, _path: &Path, _tokens: usize) -> Result<Vec<Token>> {
        Err(BackendError::Unsupported("restoring a session".into()))
    }
    fn set_threads(&mut self, threads: u32, threads_batch: u32);
}
