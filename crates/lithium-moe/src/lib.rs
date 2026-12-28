//! Running mixture-of-experts models whose experts do not fit in RAM.
//!
//! [`ExpertStore`] gives every expert tensor a virtual address range but keeps physical memory only
//! for experts that are resident. The backend tells it which experts a layer is about to use; the
//! store evicts, reads the missing ones from storage in parallel, and returns. The weights are the
//! exact bytes of the model file, so the cache cannot change model output.
//!
//! [`sim`] replays recorded routing traces to compare eviction policies without running a model.

mod arena;
mod forecast;
mod policy;
pub mod sim;
mod store;

pub use arena::{Arena, discard, whole_pages};
pub use policy::{ExpertKey, PolicyKind};
pub use store::{ExpertStore, ExpertStoreConfig, ExpertStoreError, MoeStats};
