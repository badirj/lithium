//! The Lithium engine: device facts, model lifecycle, one shared memory budget and generation.
//!
//! ```no_run
//! use lithium_core::{Engine, EngineConfig, GenerateOptions, Request};
//!
//! let engine = Engine::new(EngineConfig::default())?;
//! let model = engine.load("qwen3-0.6b", &Request::default())?;
//! let mut session = model.session()?;
//! let result = session.chat("Explain gravity.", &GenerateOptions::default(), &mut |text| {
//!     print!("{text}");
//!     true
//! })?;
//! println!("{:.1} tokens/s", result.stats.decode_tok_s());
//! # Ok::<(), lithium_core::Error>(())
//! ```

mod draft;
mod engine;
mod saved;
mod session;
mod text;

pub use engine::{Engine, EngineConfig, LoadedModel, ModelStatus};
pub use lithium_backend::{
    self as backend, BackendError, CancelToken, ChatMessage, KvType, MoeStats, PolicyKind,
    SamplingParams,
};
pub use lithium_hardware as hardware;
pub use lithium_memory as memory;
pub use lithium_planner as planner;
pub use lithium_planner::{Compatibility, Plan, Profile, Request};
pub use lithium_registry as registry;
pub use lithium_storage as storage;
pub use session::{FinishReason, GenerateOptions, Generation, GenerationStats, Session};

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error(transparent)]
    Backend(#[from] BackendError),
    #[error(transparent)]
    Registry(#[from] lithium_registry::RegistryError),
    #[error(transparent)]
    Plan(#[from] lithium_planner::Infeasible),
    #[error(transparent)]
    Budget(#[from] lithium_memory::BudgetError),
    #[error(transparent)]
    Profile(#[from] lithium_hardware::ProfileError),
    #[error(transparent)]
    Gguf(#[from] lithium_storage::GgufError),
    #[error("{0}")]
    UnsupportedDevice(String),
    #[error("saved session: {0}")]
    SavedSession(String),
}

pub type Result<T> = std::result::Result<T, Error>;
