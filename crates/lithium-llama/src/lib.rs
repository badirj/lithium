//! llama.cpp backend.
//!
//! All `unsafe` that touches llama.cpp is in this crate. Ownership is simple: a session holds an
//! `Arc` of its model, a model holds its expert store, and native handles are freed on drop.

mod ffi;

use std::ffi::{CStr, CString, c_char, c_void};
use std::io;
use std::path::Path;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use lithium_backend::{
    Backend, BackendError, CancelToken, Capabilities, ChatMessage, ComputeDevice, DeviceKind,
    KvType, LoadConfig, LoadMode, Model, ModelInfo, MoeStats, Result, SamplingParams, Session,
    SessionConfig, SessionMemory, Token,
};
use lithium_moe::{ExpertStore, sim::Trace};
use lithium_storage::Gguf;

/// Revision of the vendored llama.cpp submodule.
pub const LLAMA_CPP_VERSION: &str = "b13735";

extern "C" fn on_log(level: i32, text: *const c_char, _: *mut c_void) {
    // SAFETY: llama.cpp passes a NUL-terminated string that is valid during the call.
    let text = unsafe { CStr::from_ptr(text) }.to_string_lossy();
    let text = text.trim_end();
    if text.is_empty() || text == "." {
        return;
    }
    match level {
        4 => tracing::error!(target: "llama", "{text}"),
        // Its warnings are mostly about model metadata that users cannot change.
        3 => tracing::info!(target: "llama", "{text}"),
        _ => tracing::debug!(target: "llama", "{text}"),
    }
}

fn c_chars(buf: &[c_char]) -> String {
    let bytes: Vec<u8> = buf
        .iter()
        .take_while(|&&c| c != 0)
        .map(|&c| c as u8)
        .collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

/// Entry point of the backend. Cheap to create; the native library is initialised once.
pub struct LlamaBackend(());

impl LlamaBackend {
    pub fn new() -> Self {
        // SAFETY: lth_init guards itself with call_once, and `on_log` lives as long as the program.
        unsafe { ffi::lth_init(on_log, std::ptr::null_mut()) };
        Self(())
    }
}

impl Default for LlamaBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl Backend for LlamaBackend {
    fn capabilities(&self) -> Capabilities {
        // SAFETY: returns a pointer to a static string.
        let build = unsafe { CStr::from_ptr(ffi::lth_system_info()) };
        Capabilities {
            name: "llama.cpp",
            version: LLAMA_CPP_VERSION.to_owned(),
            formats: vec!["gguf"],
            kv_types: vec![KvType::F16, KvType::Q8],
            gpu_offload: self.devices().iter().any(|d| d.kind != DeviceKind::Cpu),
            expert_streaming: true,
            embeddings: true,
            grammar: true,
            build: build.to_string_lossy().trim().to_owned(),
        }
    }

    fn devices(&self) -> Vec<ComputeDevice> {
        let mut out: Vec<ffi::Device> = Vec::with_capacity(16);
        // SAFETY: the function writes at most `cap` items and returns how many exist.
        unsafe {
            let n = ffi::lth_devices(out.as_mut_ptr(), 16);
            out.set_len(n.min(16));
        }
        out.iter()
            .map(|d| ComputeDevice {
                name: c_chars(&d.name),
                description: c_chars(&d.description).trim().to_owned(),
                kind: match d.kind {
                    0 => DeviceKind::Cpu,
                    1 => DeviceKind::Gpu,
                    2 => DeviceKind::IntegratedGpu,
                    _ => DeviceKind::Accelerator,
                },
                memory_free: d.memory_free,
                memory_total: d.memory_total,
                // ggml reports Apple's GPUs as discrete.
                shares_ram: d.kind == 2 || cfg!(target_vendor = "apple"),
            })
            .collect()
    }

    fn load(
        &self,
        path: &Path,
        config: &LoadConfig,
        progress: &mut dyn FnMut(f32) -> bool,
    ) -> Result<Arc<dyn Model>> {
        let load_err = |e: &dyn std::fmt::Display| BackendError::Load(e.to_string());
        let c_path = path_string(path).map_err(BackendError::Load)?;

        // llama.cpp counts streamed experts in its progress, but never loads them.
        let mut speed = 1.0;
        let experts = match &config.expert_store {
            None => None,
            Some(cfg) => {
                let gguf = Gguf::open(path).map_err(|e| load_err(&e))?;
                if gguf.summary().shards > 1 {
                    return Err(BackendError::Unsupported(
                        "expert streaming from a split GGUF; merge it with llama-gguf-split".into(),
                    ));
                }
                let tensors = gguf.expert_tensors();
                let streamed: u64 = tensors
                    .iter()
                    .map(|t| t.stride * u64::from(t.experts))
                    .sum();
                let all: u64 = gguf.tensors.iter().map(|t| t.size).sum();
                speed = all as f32 / all.saturating_sub(streamed).max(1) as f32;
                let store =
                    ExpertStore::new(path, tensors, cfg.clone()).map_err(|e| load_err(&e))?;
                Some(Box::new(ExpertBridge {
                    store,
                    work: gguf.expert_work_bytes(),
                    error: Mutex::new(None),
                }))
            }
        };
        let host = experts.as_ref().map(|b| ffi::ExpertHost {
            place: on_place,
            route: on_route,
            wait: on_wait,
            want_scores: config.expert_store.as_ref().is_some_and(|c| c.record_trace),
            user: std::ptr::from_ref::<ExpertBridge>(b).cast_mut().cast(),
        });

        extern "C" fn on_progress(p: f32, user: *mut c_void) -> bool {
            // SAFETY: `user` is the `progress` reference below, alive during lth_model_load.
            let f = unsafe { &mut *user.cast::<&mut dyn FnMut(f32) -> bool>() };
            f(p)
        }
        let mut scaled = |p: f32| progress((p * speed).min(1.0));
        let mut progress: &mut dyn FnMut(f32) -> bool = &mut scaled;
        let params = ffi::ModelParams {
            n_gpu_layers: config.gpu_layers,
            // With an expert store the whole file must not be mapped: llama.cpp would prefetch it.
            load_mode: match config.load_mode {
                LoadMode::Mmap if host.is_none() => 1,
                _ => 0,
            },
            repack: config.repack,
            progress: Some(on_progress),
            progress_user: (&raw mut progress).cast(),
            experts: host.as_ref().map_or(std::ptr::null(), std::ptr::from_ref),
        };
        let mut err = [0 as c_char; 512];
        // SAFETY: all pointers are valid during the call. The expert host's user pointer refers to
        // a Box that is stored in the model and so outlives every callback.
        let raw =
            unsafe { ffi::lth_model_load(c_path.as_ptr(), &params, err.as_mut_ptr(), err.len()) };
        let raw = NonNull::new(raw).ok_or_else(|| BackendError::Load(c_chars(&err)))?;
        let mut info = ffi::ModelInfo::default();
        // SAFETY: the handle was just created and `info` is writable.
        unsafe { ffi::lth_model_get_info(raw.as_ptr(), &mut info) };
        Ok(Arc::new(LlamaModel {
            raw,
            info: ModelInfo {
                context_train: info.n_ctx_train as u32,
                embedding: info.n_embd as u32,
                layers: info.n_layer as u32,
                vocab: info.n_vocab as u32,
                experts: info.n_expert as u32,
                parameters: info.n_params,
                weight_bytes: info.size_bytes,
                can_rewind: info.can_rewind,
            },
            experts,
            in_use: AtomicBool::new(false),
        }))
    }
}

fn path_string(path: &Path) -> std::result::Result<CString, String> {
    path.to_str()
        .and_then(|s| CString::new(s).ok())
        .ok_or_else(|| format!("{} is not valid UTF-8", path.display()))
}

/// Connects llama.cpp's callbacks to the expert store. A callback cannot return an error, so the
/// first one is kept here until the evaluation has stopped.
struct ExpertBridge {
    store: ExpertStore,
    /// See [`Gguf::expert_work_bytes`].
    work: u64,
    error: Mutex<Option<String>>,
}

impl ExpertBridge {
    fn fail(&self, e: &dyn std::fmt::Display) {
        let mut error = self.error.lock().unwrap_or_else(PoisonError::into_inner);
        error.get_or_insert_with(|| e.to_string());
    }
    fn take_error(&self) -> Option<String> {
        self.error
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
    }
}

extern "C" fn on_place(name: *const c_char, _size: usize, user: *mut c_void) -> *mut c_void {
    // SAFETY: `user` is the ExpertBridge owned by the model that is being loaded, and `name` is a
    // NUL-terminated tensor name.
    let (bridge, name) = unsafe { (&*user.cast::<ExpertBridge>(), CStr::from_ptr(name)) };
    name.to_str()
        .ok()
        .and_then(|n| bridge.store.address_of(n))
        .map_or(std::ptr::null_mut(), <*mut u8>::cast)
}

extern "C" fn on_route(
    layer: i32,
    ids: *const i32,
    n: usize,
    scores: *const f32,
    n_scores: usize,
    user: *mut c_void,
) -> bool {
    // SAFETY: `user` is the ExpertBridge owned by the model that is running. `ids` points to `n`
    // integers and `scores`, unless null, to `n_scores` floats, all valid during the call.
    let (bridge, ids, scores) = unsafe {
        (
            &*user.cast::<ExpertBridge>(),
            std::slice::from_raw_parts(ids, n),
            (!scores.is_null()).then(|| std::slice::from_raw_parts(scores, n_scores)),
        )
    };
    match bridge.store.request(layer, ids, scores) {
        Ok(()) => true,
        Err(e) => {
            bridge.fail(&e);
            false
        }
    }
}

extern "C" fn on_wait(address: *const c_void, user: *mut c_void) -> i32 {
    // SAFETY: `user` is the ExpertBridge owned by the model that is running.
    let bridge = unsafe { &*user.cast::<ExpertBridge>() };
    match bridge.store.wait_for(address.cast()) {
        Ok(more) => i32::from(more),
        Err(e) => {
            bridge.fail(&e);
            -1
        }
    }
}

struct LlamaModel {
    raw: NonNull<ffi::Model>,
    info: ModelInfo,
    experts: Option<Box<ExpertBridge>>,
    /// Set while a session exists on a model with an expert store, which allows only one.
    in_use: AtomicBool,
}

// SAFETY: llama.cpp models are immutable after loading and documented as shareable between threads.
unsafe impl Send for LlamaModel {}
// SAFETY: as above.
unsafe impl Sync for LlamaModel {}

impl Drop for LlamaModel {
    fn drop(&mut self) {
        // SAFETY: sessions hold an Arc of the model, so none is left.
        unsafe { ffi::lth_model_free(self.raw.as_ptr()) };
    }
}

impl Model for LlamaModel {
    fn info(&self) -> &ModelInfo {
        &self.info
    }

    fn tokenize(&self, text: &str, add_special: bool) -> Result<Vec<Token>> {
        let len = i32::try_from(text.len())
            .map_err(|_| BackendError::Decode("text is too long".into()))?;
        let mut out = vec![0; text.len() + 8];
        loop {
            // SAFETY: pointers and lengths describe `text` and `out`.
            let n = unsafe {
                ffi::lth_tokenize(
                    self.raw.as_ptr(),
                    text.as_ptr().cast(),
                    len,
                    out.as_mut_ptr(),
                    out.len() as i32,
                    add_special,
                )
            };
            if n >= 0 {
                out.truncate(n as usize);
                return Ok(out);
            }
            if n == i32::MIN || out.len() >= n.unsigned_abs() as usize {
                return Err(BackendError::Decode("cannot tokenize text".into()));
            }
            out.resize(n.unsigned_abs() as usize, 0);
        }
    }

    fn token_bytes(&self, token: Token) -> Vec<u8> {
        if !(0..self.info.vocab as i32).contains(&token) {
            return Vec::new();
        }
        let mut buf = vec![0u8; 64];
        loop {
            // SAFETY: pointer and length describe `buf`.
            let n = unsafe {
                ffi::lth_token_piece(
                    self.raw.as_ptr(),
                    token,
                    buf.as_mut_ptr().cast(),
                    buf.len() as i32,
                    false,
                )
            };
            if n >= 0 {
                buf.truncate(n as usize);
                return buf;
            }
            buf.resize(n.unsigned_abs() as usize, 0);
        }
    }

    fn is_end(&self, token: Token) -> bool {
        // SAFETY: the handle is valid; the range check keeps llama.cpp from asserting.
        (0..self.info.vocab as i32).contains(&token)
            && unsafe { ffi::lth_token_is_eog(self.raw.as_ptr(), token) }
    }

    fn format_chat(&self, messages: &[ChatMessage]) -> Result<String> {
        let c = |s: &str| CString::new(s.replace('\0', "")).expect("NUL bytes were removed");
        let roles: Vec<_> = messages.iter().map(|m| c(&m.role)).collect();
        let contents: Vec<_> = messages.iter().map(|m| c(&m.content)).collect();
        let role_ptrs: Vec<_> = roles.iter().map(|s| s.as_ptr()).collect();
        let content_ptrs: Vec<_> = contents.iter().map(|s| s.as_ptr()).collect();
        let mut buf = vec![0u8; 1024 + messages.iter().map(|m| m.content.len() * 2).sum::<usize>()];
        loop {
            // SAFETY: both arrays hold messages.len() valid strings; `buf` is writable.
            let n = unsafe {
                ffi::lth_chat_format(
                    self.raw.as_ptr(),
                    role_ptrs.as_ptr(),
                    content_ptrs.as_ptr(),
                    messages.len(),
                    true,
                    buf.as_mut_ptr().cast(),
                    buf.len() as i32,
                )
            };
            let n = usize::try_from(n).map_err(|_| {
                BackendError::Unsupported(
                    "the model has no chat template that llama.cpp knows".into(),
                )
            })?;
            if n <= buf.len() {
                buf.truncate(n);
                return Ok(String::from_utf8_lossy(&buf).into_owned());
            }
            buf.resize(n, 0);
        }
    }

    fn new_session(
        self: Arc<Self>,
        config: &SessionConfig,
        cancel: CancelToken,
    ) -> Result<Box<dyn Session>> {
        extern "C" fn on_abort(user: *mut c_void) -> bool {
            // SAFETY: `user` is the boxed CancelToken owned by the session.
            unsafe { &*user.cast::<CancelToken>() }.is_cancelled()
        }
        let lease = Lease::take(self)?;
        let cancel = Box::new(cancel);
        let kv = match config.kv_type {
            KvType::F16 => 1,
            KvType::Q8 => 8,
        };
        let params = ffi::CtxParams {
            n_ctx: config.context,
            n_batch: config.batch,
            n_ubatch: config.micro_batch,
            n_outputs_max: config.max_outputs.clamp(1, config.micro_batch),
            n_threads: config.threads as i32,
            n_threads_batch: config.threads_batch as i32,
            poll: config.poll,
            type_k: kv,
            type_v: kv,
            // A quantized V cache only works with flash attention.
            flash_attn: if config.kv_type == KvType::F16 { -1 } else { 1 },
            embeddings: config.embeddings,
            offload_kqv: true,
            abort: Some(on_abort),
            abort_user: std::ptr::from_ref::<CancelToken>(&cancel).cast_mut().cast(),
        };
        let mut err = [0 as c_char; 512];
        // SAFETY: the model handle is valid. The abort token is boxed and stored next to the
        // context, so its address stays valid for the context's lifetime.
        let raw =
            unsafe { ffi::lth_ctx_new(lease.0.raw.as_ptr(), &params, err.as_mut_ptr(), err.len()) };
        let raw = NonNull::new(raw).ok_or_else(|| BackendError::Session(c_chars(&err)))?;
        let mut s = LlamaSession {
            raw,
            sampler: None,
            cancel,
            last_batch: 0,
            max_outputs: config.max_outputs as usize,
            last_all: false,
            spare: lease.0.experts.as_ref().map(|b| Spare {
                work: b.work,
                longest: 0,
                kv: Vec::new(),
                cells: 0,
                scratch: 0,
                logits: u64::from(config.max_outputs) * u64::from(lease.0.info.vocab) * 4,
                micro_batch: u64::from(config.micro_batch.max(1)),
                tokens: 0,
                extra: config.reserved,
                limit: config.process_limit,
                over: 0,
            }),
            lease,
        };
        s.set_sampling(&SamplingParams::default())?;
        Ok(Box::new(s))
    }

    fn moe_stats(&self) -> Option<MoeStats> {
        self.experts.as_ref().map(|b| b.store.stats())
    }

    fn resize_expert_cache(&self, budget: u64) -> Result<u64> {
        let Some(b) = &self.experts else {
            return Err(BackendError::Unsupported(
                "the model has no expert cache".into(),
            ));
        };
        b.store
            .set_budget(budget)
            .map_err(|e| BackendError::Decode(e.to_string()))
    }

    fn moe_trace(&self) -> Option<Trace> {
        self.experts.as_ref().map(|b| b.store.trace())
    }
}

/// Memory that a session has reserved but does not need yet: cells of the KV cache behind the end of
/// the text, and scratch memory for longer batches. The expert cache uses it in the meantime.
///
/// Memory is only ever given back where nothing is stored, so a wrong estimate of what an evaluation
/// needs costs memory and never changes a result.
struct Spare {
    /// Tensors of the KV cache, one row per cell. Empty until an evaluation has shown them.
    kv: Vec<ffi::Range>,
    /// Cells that may be in use, counted from the start.
    cells: u64,
    /// Scratch memory for a whole micro-batch, and the size of that batch in tokens.
    scratch: u64,
    micro_batch: u64,
    /// The part for logits, which depends on the outputs and not on the tokens.
    logits: u64,
    /// Scratch memory has been written for batches of up to this many tokens.
    tokens: u64,
    /// Memory that was set aside for the session and not allocated.
    extra: u64,
    /// Bytes per token that ggml's threads need, and the longest batch so far. They keep that memory.
    work: u64,
    longest: u64,
    /// What the whole process may use, and how much more than the estimate has to be kept back for it.
    limit: Option<u64>,
    over: u64,
}

impl Spare {
    /// llama.cpp looks at cells in steps of this size.
    const CELLS: u64 = 256;
    /// Smaller batches are not worth a call to the system.
    const TOKENS: u64 = 64;
    /// Kept back for what no estimate counts: the vocabulary, code, stacks, and 512 KiB for each of
    /// ggml's threads on x86. Measured: 20 MiB with Granite 3.1 1B on Windows, 32 MiB with OLMoE on
    /// Linux.
    const OVERHEAD: u64 = 36 << 20;

    /// The part of a KV tensor that is not in use.
    fn unused(&self, r: &ffi::Range) -> (*mut u8, usize) {
        let used = r.row_bytes * self.cells.min(r.rows);
        let start = r.data.cast::<u8>().wrapping_add(used as usize);
        (start, (r.row_bytes * r.rows - used) as usize)
    }

    /// Left free below the limit for what a measurement between evaluations does not show: structures
    /// of the system for the process (17 MiB with Qwen3.6 35B on Linux), pages of the program's code,
    /// and peaks within an evaluation. 32 MiB were enough for Granite 3.1 1B in 600 MiB and not for
    /// Qwen3.6 35B in 5000 MiB.
    fn margin(limit: u64) -> u64 {
        (32 << 20) + limit / 128
    }

    /// Compare what the process really uses with its limit. Estimates miss more with larger models:
    /// with Qwen3.6 35B in 5000 MiB, Linux ended the process.
    fn measure(&mut self, used: u64) {
        let Some(limit) = self.limit else { return };
        let over = (used + Self::margin(limit)).saturating_sub(limit);
        if over > 0 {
            self.over += over;
            tracing::debug!(over = self.over, "the expert cache gives memory back");
        }
    }

    /// What the expert cache may use beyond its own share. Negative if it has to give some up.
    fn total(&self) -> i64 {
        let cells = self.kv.iter().map(|r| {
            let (start, len) = self.unused(r);
            lithium_moe::whole_pages(start, len).1 as u64
        });
        let scratch = self.scratch * self.tokens.min(self.micro_batch) / self.micro_batch;
        let unused = cells.sum::<u64>() + self.scratch.saturating_sub(scratch + self.logits);
        // The page tables take 8 bytes for each page of 4 KiB.
        let kept = Self::OVERHEAD
            .saturating_add(self.work.saturating_mul(self.longest))
            .saturating_add(self.limit.unwrap_or(0) / 512);
        // Only a measurement takes away from the cache's own share, not an estimate.
        (unused + self.extra).saturating_sub(kept) as i64 - self.over as i64
    }

    /// Give the memory of unused cells back to the system.
    ///
    /// # Safety
    /// The context exists, is idle, and stores nothing in cells from `self.cells` on.
    unsafe fn discard_cells(&self) -> io::Result<()> {
        self.kv.iter().try_for_each(|r| {
            let (start, len) = self.unused(r);
            // SAFETY: the range is a part of the tensor without contents.
            unsafe { lithium_moe::discard(start, len) }
        })
    }
}

fn ranges(of: impl Fn(*mut ffi::Range, usize) -> usize) -> Vec<ffi::Range> {
    let mut out = Vec::with_capacity(of(std::ptr::null_mut(), 0));
    let n = of(out.as_mut_ptr(), out.capacity());
    // SAFETY: the shim has written n ranges, which is at most the capacity.
    unsafe { out.set_len(n.min(out.capacity())) };
    out
}

impl LlamaSession {
    /// Take back from the expert cache what a batch of `tokens` that ends at position `end` needs, and
    /// lend it the rest.
    fn before_batch(&mut self, tokens: u64, end: u64) -> Result<()> {
        let (Some(b), Some(spare)) = (&self.lease.0.experts, &mut self.spare) else {
            return Ok(());
        };
        if tokens > spare.micro_batch {
            // llama.cpp may then move the scratch memory between two parts of the batch.
            return self.stop_lending("a batch is longer than a micro-batch");
        }
        spare.cells = spare.cells.max(end.next_multiple_of(Spare::CELLS));
        let tokens = tokens.max(Spare::TOKENS);
        if tokens < spare.tokens && !spare.kv.is_empty() {
            let raw = self.raw.as_ptr();
            // SAFETY: valid handle; the pointer and size describe the vector. Scratch memory holds
            // nothing between evaluations.
            let done = ranges(|p, n| unsafe { ffi::lth_ctx_scratch(raw, p, n) })
                .iter()
                .try_for_each(|r| unsafe {
                    lithium_moe::discard(r.data.cast(), (r.row_bytes * r.rows) as usize)
                });
            if let Err(e) = done {
                return self.stop_lending(&e.to_string());
            }
        }
        spare.tokens = tokens;
        spare.longest = spare.longest.max(tokens);
        let loan = if spare.kv.is_empty() {
            0
        } else {
            spare.total()
        };
        b.store
            .lend(loan)
            .map_err(|e| BackendError::Decode(e.to_string()))
    }

    /// The first successful evaluation shows where the KV cache is. llama.cpp has filled all of it with
    /// zeros.
    fn after_batch(&mut self) -> Result<()> {
        if let Some(spare) = self.spare.as_mut().filter(|s| s.limit.is_some())
            && let Some(used) = lithium_memory::unreclaimable()
        {
            spare.measure(used);
        }
        let Some(spare) = self.spare.as_mut().filter(|s| s.kv.is_empty()) else {
            return Ok(());
        };
        let raw = self.raw.as_ptr();
        // SAFETY: valid handle; the pointer and size describe the vector.
        spare.kv = ranges(|p, n| unsafe { ffi::lth_ctx_kv(raw, p, n) });
        if spare.kv.is_empty() {
            self.spare = None;
            return Ok(());
        }
        let mut m = ffi::Memory::default();
        // SAFETY: valid handle and writable output.
        unsafe { ffi::lth_ctx_memory(raw, &mut m) };
        spare.scratch = m.host_compute;
        spare.extra = spare.extra.saturating_sub(m.host_context + m.host_compute);
        self.discard_cells()
    }

    fn discard_cells(&mut self) -> Result<()> {
        // SAFETY: the context is idle. `cells` is never less than the end of the text, and a new or
        // cleared cache is filled from its start.
        match self.spare.as_ref().map(|s| unsafe { s.discard_cells() }) {
            Some(Err(e)) => self.stop_lending(&e.to_string()),
            _ => Ok(()),
        }
    }

    fn stop_lending(&mut self, why: &str) -> Result<()> {
        tracing::warn!("unused memory is no longer lent to the expert cache: {why}");
        self.spare = None;
        match &self.lease.0.experts {
            Some(b) => b
                .store
                .lend(0)
                .map_err(|e| BackendError::Decode(e.to_string())),
            None => Ok(()),
        }
    }
}

/// Keeps the model alive and, for a model with an expert store, exclusively in use.
struct Lease(Arc<LlamaModel>);

impl Lease {
    fn take(model: Arc<LlamaModel>) -> Result<Self> {
        if model.experts.is_some() && model.in_use.swap(true, Ordering::AcqRel) {
            return Err(BackendError::Session(
                "a model with streamed experts supports one session at a time".into(),
            ));
        }
        Ok(Self(model))
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        self.0.in_use.store(false, Ordering::Release);
    }
}

struct LlamaSession {
    raw: NonNull<ffi::Ctx>,
    sampler: Option<NonNull<ffi::Sampler>>,
    cancel: Box<CancelToken>,
    last_batch: usize,
    max_outputs: usize,
    /// The last batch has logits for every token, not only for its last one.
    last_all: bool,
    /// None if the model has no expert cache or its memory cannot be lent.
    spare: Option<Spare>,
    // Declared last: the context is freed in Drop, before the lease ends.
    lease: Lease,
}

// SAFETY: a context may move between threads as long as one thread uses it at a time, which
// `&mut self` guarantees for everything that evaluates.
unsafe impl Send for LlamaSession {}

impl Drop for LlamaSession {
    fn drop(&mut self) {
        // SAFETY: both handles are owned by this session and freed once.
        unsafe {
            if let Some(s) = self.sampler {
                ffi::lth_sampler_free(s.as_ptr());
            }
            ffi::lth_ctx_free(self.raw.as_ptr());
        }
        // The next session takes the memory.
        if let Some(b) = &self.lease.0.experts
            && let Err(e) = b.store.lend(0)
        {
            tracing::warn!("the expert cache did not shrink: {e}");
        }
    }
}

impl Session for LlamaSession {
    fn context_size(&self) -> u32 {
        // SAFETY: valid handle.
        unsafe { ffi::lth_ctx_size(self.raw.as_ptr()) }
    }

    fn decode(&mut self, tokens: &[Token], position: u32, all_logits: bool) -> Result<()> {
        self.last_batch = 0;
        if tokens.is_empty() {
            return Err(BackendError::Decode("empty batch".into()));
        }
        if all_logits && tokens.len() > self.max_outputs {
            return Err(BackendError::Unsupported(
                "logits for this many tokens; create the session with more `max_outputs`".into(),
            ));
        }
        if position as usize + tokens.len() > self.context_size() as usize {
            return Err(BackendError::ContextFull);
        }
        self.before_batch(
            tokens.len() as u64,
            u64::from(position) + tokens.len() as u64,
        )?;
        if let Some(b) = &self.lease.0.experts {
            b.store.begin(tokens);
        }
        // SAFETY: valid handle; pointer and length describe `tokens`.
        let rc = unsafe {
            ffi::lth_decode(
                self.raw.as_ptr(),
                tokens.as_ptr(),
                tokens.len() as i32,
                position as i32,
                all_logits,
            )
        };
        // Checked first: llama.cpp reports success when a callback stops the graph early.
        if let Some(e) = self.lease.0.experts.as_ref().and_then(|b| b.take_error()) {
            return Err(BackendError::Decode(e));
        }
        match rc {
            0 => {
                self.last_batch = tokens.len();
                self.last_all = all_logits;
                self.after_batch()
            }
            1 => Err(BackendError::ContextFull),
            2 => Err(BackendError::Cancelled),
            _ if self.cancel.is_cancelled() => Err(BackendError::Cancelled),
            n => Err(BackendError::Decode(format!("llama.cpp returned {n}"))),
        }
    }

    fn memory(&self) -> SessionMemory {
        let mut m = ffi::Memory::default();
        // SAFETY: valid handle and writable output.
        unsafe { ffi::lth_ctx_memory(self.raw.as_ptr(), &mut m) };
        let shared = LlamaBackend::new()
            .devices()
            .iter()
            .find(|d| d.is_gpu())
            .is_some_and(|d| d.shares_ram);
        if shared {
            return SessionMemory {
                host_weights: m.host_weights + m.device_weights,
                host_kv: m.host_context + m.device_context,
                host_compute: m.host_compute + m.device_compute,
                device_total: 0,
            };
        }
        SessionMemory {
            host_weights: m.host_weights,
            host_kv: m.host_context,
            host_compute: m.host_compute,
            device_total: m.device_weights + m.device_context + m.device_compute,
        }
    }

    fn logits(&self, index: usize) -> Option<&[f32]> {
        let last = index + 1 == self.last_batch;
        if !last && (index >= self.last_batch || !self.last_all) {
            return None;
        }
        // SAFETY: valid handle; llama.cpp returns NULL if the token has no logits. The slice
        // borrows self, and only `&mut self` methods can overwrite the buffer.
        unsafe {
            let p = ffi::lth_logits(self.raw.as_ptr(), index as i32);
            (!p.is_null()).then(|| std::slice::from_raw_parts(p, self.lease.0.info.vocab as usize))
        }
    }

    fn embedding(&self) -> Option<&[f32]> {
        if self.last_batch == 0 {
            return None;
        }
        // SAFETY: as in `logits`.
        unsafe {
            let p = ffi::lth_embeddings(self.raw.as_ptr());
            (!p.is_null())
                .then(|| std::slice::from_raw_parts(p, self.lease.0.info.embedding as usize))
        }
    }

    fn set_sampling(&mut self, p: &SamplingParams) -> Result<()> {
        let grammar = p
            .grammar
            .as_deref()
            .map(CString::new)
            .transpose()
            .map_err(|_| BackendError::Decode("grammar contains a NUL byte".into()))?;
        let params = ffi::SamplerParams {
            temperature: p.temperature,
            top_p: p.top_p,
            min_p: p.min_p,
            repeat_penalty: p.repeat_penalty,
            top_k: p.top_k,
            repeat_last_n: p.repeat_last_n,
            seed: p.seed,
            grammar: grammar.as_ref().map_or(std::ptr::null(), |g| g.as_ptr()),
        };
        // SAFETY: valid model handle; the grammar string outlives the call.
        let new = unsafe { ffi::lth_sampler_new(self.lease.0.raw.as_ptr(), &params) };
        let new =
            NonNull::new(new).ok_or_else(|| BackendError::Decode("invalid grammar".into()))?;
        if let Some(old) = self.sampler.replace(new) {
            // SAFETY: the old sampler was owned by this session and is no longer referenced.
            unsafe { ffi::lth_sampler_free(old.as_ptr()) };
        }
        Ok(())
    }

    fn sample(&mut self) -> Result<Token> {
        match self.last_batch {
            0 => Err(BackendError::Decode("nothing to sample from".into())),
            n => self.sample_at(n - 1),
        }
    }

    fn sample_at(&mut self, index: usize) -> Result<Token> {
        let (Some(sampler), true) = (self.sampler, self.logits(index).is_some()) else {
            return Err(BackendError::Decode("nothing to sample from".into()));
        };
        // SAFETY: both handles are valid, and the token has logits.
        let t = unsafe { ffi::lth_sample(sampler.as_ptr(), self.raw.as_ptr(), index as i32) };
        if t < 0 {
            return Err(BackendError::Decode("sampling failed".into()));
        }
        Ok(t)
    }

    fn truncate(&mut self, position: u32) -> bool {
        self.last_batch = 0;
        // SAFETY: valid handle.
        let ok = unsafe { ffi::lth_memory_truncate(self.raw.as_ptr(), position as i32) };
        if !ok {
            // Recurrent models cannot rewind to an arbitrary position.
            // SAFETY: valid handle.
            unsafe { ffi::lth_memory_truncate(self.raw.as_ptr(), 0) };
        }
        if (position == 0 || !ok)
            && let Some(spare) = &mut self.spare
        {
            spare.cells = 0;
            if let Err(e) = self.discard_cells() {
                tracing::warn!("{e}");
            }
        }
        ok
    }

    fn save(&mut self, path: &Path, tokens: &[Token]) -> Result<()> {
        let c_path = path_string(path).map_err(BackendError::Session)?;
        // SAFETY: valid handle and path; pointer and length describe `tokens`.
        let ok = unsafe {
            ffi::lth_ctx_save(
                self.raw.as_ptr(),
                c_path.as_ptr(),
                tokens.as_ptr(),
                tokens.len(),
            )
        };
        ok.then_some(())
            .ok_or_else(|| BackendError::Session("the state could not be written (see log)".into()))
    }

    fn restore(&mut self, path: &Path, tokens: usize) -> Result<Vec<Token>> {
        let c_path = path_string(path).map_err(BackendError::Session)?;
        self.truncate(0);
        // The state fills as many cells as a batch of these tokens would.
        self.before_batch(1, tokens as u64)?;
        let mut out = vec![0; tokens];
        // SAFETY: valid handle and path; pointer and length describe `out`.
        let ok = unsafe {
            ffi::lth_ctx_restore(self.raw.as_ptr(), c_path.as_ptr(), out.as_mut_ptr(), tokens)
        };
        ok.then_some(out)
            .ok_or_else(|| BackendError::Session("the state could not be read (see log)".into()))
    }

    fn set_threads(&mut self, threads: u32, threads_batch: u32) {
        // SAFETY: valid handle.
        unsafe {
            ffi::lth_ctx_set_threads(self.raw.as_ptr(), threads as i32, threads_batch as i32);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::ffi::c_int;

    unsafe extern "C" {
        fn ggml_blck_size(t: c_int) -> i64;
        fn ggml_type_size(t: c_int) -> usize;
    }

    #[test]
    fn a_measured_excess_is_taken_from_the_expert_cache() {
        const MIB: u64 = 1 << 20;
        let mut s = super::Spare {
            kv: Vec::new(),
            cells: 0,
            scratch: 0,
            micro_batch: 1,
            logits: 0,
            tokens: 0,
            extra: 100 * MIB,
            work: 0,
            longest: 0,
            limit: Some(5120 * MIB),
            over: 0,
        };
        // 36 MiB are always kept back, and 10 MiB for the page tables.
        assert_eq!(s.total(), 54 << 20);
        s.measure(5048 * MIB);
        assert_eq!(s.total(), 54 << 20);
        s.measure(5078 * MIB);
        assert_eq!(s.total(), 24 << 20);
        s.measure(5108 * MIB);
        assert_eq!(s.total(), -36 << 20);
        s.limit = None;
        s.measure(u64::MAX / 2);
        assert_eq!(s.total(), (54 + 10 - 90) << 20);
    }

    /// The GGUF reader has its own table, because it works without native code.
    #[test]
    fn tensor_sizes_agree_with_ggml() {
        let wrong: Vec<_> = (0..144)
            .filter_map(|t| {
                // SAFETY: b13735 has types 0 to 143; both functions only read a table.
                let (block, bytes) =
                    unsafe { (ggml_blck_size(t) as u64, ggml_type_size(t) as u64) };
                let ggml = (block > 0 && bytes > 0).then_some((block, bytes));
                let ours = lithium_storage::type_layout(t as u32);
                (ours != ggml).then_some((t, ours, ggml))
            })
            .collect();
        assert!(wrong.is_empty(), "(type, ours, ggml): {wrong:?}");
    }
}
