//! Model files on storage: a defensive GGUF reader, the byte ranges of individual experts, reads
//! that bypass the OS file cache, and a storage probe.

mod direct;
pub mod gguf;
mod mapped;
mod pool;
mod probe;

pub use direct::{AlignedBuf, DIRECT_ALIGN, DirectFile};
pub use gguf::{ExpertTensor, Gguf, GgufError, ModelSummary, TensorInfo, Value, type_layout};
pub use mapped::MappedRange;
pub use pool::ReadPool;
pub use probe::{StorageProfile, probe_storage};
