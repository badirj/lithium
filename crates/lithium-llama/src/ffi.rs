//! Declarations of `native/shim.h`. Keep both files in step.

use std::ffi::{c_char, c_void};

#[repr(C)]
pub struct Model {
    _private: [u8; 0],
}
#[repr(C)]
pub struct Ctx {
    _private: [u8; 0],
}
#[repr(C)]
pub struct Sampler {
    _private: [u8; 0],
}

pub type LogFn = extern "C" fn(i32, *const c_char, *mut c_void);
pub type ProgressFn = extern "C" fn(f32, *mut c_void) -> bool;
pub type AbortFn = extern "C" fn(*mut c_void) -> bool;

#[repr(C)]
pub struct ExpertHost {
    pub place: extern "C" fn(*const c_char, usize, *mut c_void) -> *mut c_void,
    pub route: extern "C" fn(i32, *const i32, usize, *const f32, usize, *mut c_void) -> bool,
    pub wait: extern "C" fn(*const c_void, *mut c_void) -> i32,
    pub want_scores: bool,
    pub lookup: bool,
    pub user: *mut c_void,
}

#[repr(C)]
pub struct ModelParams {
    pub n_gpu_layers: i32,
    pub load_mode: i32,
    pub repack: bool,
    pub progress: Option<ProgressFn>,
    pub progress_user: *mut c_void,
    pub experts: *const ExpertHost,
}

#[repr(C)]
pub struct CtxParams {
    pub n_ctx: u32,
    pub n_batch: u32,
    pub n_ubatch: u32,
    pub n_outputs_max: u32,
    pub n_threads: i32,
    pub n_threads_batch: i32,
    pub poll: u32,
    pub type_k: i32,
    pub type_v: i32,
    pub flash_attn: i32,
    pub embeddings: bool,
    pub offload_kqv: bool,
    pub abort: Option<AbortFn>,
    pub abort_user: *mut c_void,
}

#[repr(C)]
#[derive(Default)]
pub struct ModelInfo {
    pub n_ctx_train: i32,
    pub n_embd: i32,
    pub n_layer: i32,
    pub n_vocab: i32,
    pub n_expert: i32,
    pub n_params: u64,
    pub size_bytes: u64,
    pub has_encoder: bool,
    pub has_decoder: bool,
    pub can_rewind: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Range {
    pub data: *mut c_void,
    pub row_bytes: u64,
    pub rows: u64,
}

#[repr(C)]
#[derive(Default)]
pub struct Memory {
    pub host_weights: u64,
    pub host_context: u64,
    pub host_compute: u64,
    pub device_weights: u64,
    pub device_context: u64,
    pub device_compute: u64,
}

#[repr(C)]
pub struct SamplerParams {
    pub temperature: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub repeat_penalty: f32,
    pub top_k: i32,
    pub repeat_last_n: i32,
    pub seed: u32,
    pub grammar: *const c_char,
}

#[repr(C)]
pub struct Device {
    pub name: [c_char; 64],
    pub description: [c_char; 128],
    pub kind: i32,
    pub memory_free: u64,
    pub memory_total: u64,
}

unsafe extern "C" {
    pub fn lth_init(log: LogFn, user: *mut c_void);
    pub fn lth_system_info() -> *const c_char;
    pub fn lth_devices(out: *mut Device, cap: usize) -> usize;

    pub fn lth_model_load(
        path: *const c_char,
        params: *const ModelParams,
        err: *mut c_char,
        err_cap: usize,
    ) -> *mut Model;
    pub fn lth_model_free(model: *mut Model);
    pub fn lth_model_get_info(model: *const Model, out: *mut ModelInfo);
    pub fn lth_tokenize(
        model: *const Model,
        text: *const c_char,
        len: i32,
        out: *mut i32,
        cap: i32,
        special: bool,
    ) -> i32;
    pub fn lth_token_piece(
        model: *const Model,
        token: i32,
        out: *mut c_char,
        cap: i32,
        special: bool,
    ) -> i32;
    pub fn lth_token_is_eog(model: *const Model, token: i32) -> bool;
    pub fn lth_chat_format(
        model: *const Model,
        roles: *const *const c_char,
        contents: *const *const c_char,
        n: usize,
        add_assistant: bool,
        out: *mut c_char,
        cap: i32,
    ) -> i32;

    pub fn lth_ctx_new(
        model: *mut Model,
        params: *const CtxParams,
        err: *mut c_char,
        err_cap: usize,
    ) -> *mut Ctx;
    pub fn lth_ctx_free(ctx: *mut Ctx);
    pub fn lth_ctx_save(ctx: *mut Ctx, path: *const c_char, tokens: *const i32, n: usize) -> bool;
    pub fn lth_ctx_restore(ctx: *mut Ctx, path: *const c_char, tokens: *mut i32, n: usize) -> bool;
    pub fn lth_ctx_memory(ctx: *const Ctx, out: *mut Memory);
    pub fn lth_ctx_kv(ctx: *const Ctx, out: *mut Range, cap: usize) -> usize;
    pub fn lth_ctx_scratch(ctx: *const Ctx, out: *mut Range, cap: usize) -> usize;
    pub fn lth_ctx_size(ctx: *const Ctx) -> u32;
    pub fn lth_ctx_set_threads(ctx: *mut Ctx, n_threads: i32, n_threads_batch: i32);
    pub fn lth_decode(
        ctx: *mut Ctx,
        tokens: *const i32,
        n: i32,
        pos0: i32,
        all_logits: bool,
    ) -> i32;
    pub fn lth_logits(ctx: *mut Ctx, index: i32) -> *const f32;
    pub fn lth_embeddings(ctx: *mut Ctx) -> *const f32;
    pub fn lth_memory_truncate(ctx: *mut Ctx, from_pos: i32) -> bool;

    pub fn lth_sampler_new(model: *const Model, params: *const SamplerParams) -> *mut Sampler;
    pub fn lth_sampler_free(sampler: *mut Sampler);
    pub fn lth_sample(sampler: *mut Sampler, ctx: *mut Ctx, index: i32) -> i32;
}
