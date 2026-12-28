//! C ABI. `include/lithium.h` documents it for callers; this file holds the pointer handling.
//!
//! Conventions: handles come from a `_new`/`_load` function and go to the matching `_free`.
//! Failing functions return null or a negative number and store a message for the calling thread.
//! Panics never cross the boundary.

pub mod api;

use std::cell::RefCell;
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr;

use api::{ApiEngine, ApiModel, ApiSession};

/// Receives generated text, UTF-8 and NUL-terminated, valid during the call. Return false to stop.
pub type TextCallback = unsafe extern "C" fn(text: *const c_char, user: *mut c_void) -> bool;
/// Receives done and total bytes. Return false to stop.
pub type ProgressCallback = unsafe extern "C" fn(done: u64, total: u64, user: *mut c_void) -> bool;

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::default();
}

/// NUL bytes cannot be represented in a C string and are dropped.
fn c_string(s: &str) -> CString {
    CString::new(s).unwrap_or_else(|_| CString::new(s.replace('\0', "")).unwrap_or_default())
}

fn set_error(message: &str) {
    LAST_ERROR.with(|e| *e.borrow_mut() = c_string(message));
}

/// Run `f`; turn errors and panics into `failure` and a stored message.
fn guard<T>(failure: T, f: impl FnOnce() -> api::Result<T>) -> T {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(v)) => v,
        Ok(Err(e)) => {
            set_error(&e);
            failure
        }
        Err(_) => {
            set_error("internal error (panic) in Lithium");
            failure
        }
    }
}

/// # Safety
/// `s` is null or a NUL-terminated string that outlives the result.
unsafe fn string<'a>(s: *const c_char) -> api::Result<&'a str> {
    if s.is_null() {
        return Ok("");
    }
    // SAFETY: promised by the caller.
    unsafe { CStr::from_ptr(s) }
        .to_str()
        .map_err(|_| "a string argument is not UTF-8".into())
}

/// # Safety
/// `p` is null or a live handle of type `T`.
unsafe fn handle<'a, T>(p: *const T) -> api::Result<&'a T> {
    // SAFETY: promised by the caller.
    unsafe { p.as_ref() }.ok_or_else(|| "a handle is null".into())
}

fn boxed<T>(v: T) -> *mut T {
    Box::into_raw(Box::new(v))
}

/// # Safety
/// `p` is null or came from [`boxed`] and is not used again.
unsafe fn drop_box<T>(p: *mut T) {
    if !p.is_null() {
        // SAFETY: promised by the caller.
        let b = unsafe { Box::from_raw(p) };
        guard((), || {
            drop(b);
            Ok(())
        });
    }
}

fn json_out(v: &serde_json::Value) -> *mut c_char {
    c_string(&v.to_string()).into_raw()
}

#[unsafe(no_mangle)]
pub extern "C" fn lithium_version() -> *const c_char {
    concat!(env!("CARGO_PKG_VERSION"), "\0").as_ptr().cast()
}

/// Message of the last failure on this thread. Valid until the next failure on this thread.
#[unsafe(no_mangle)]
pub extern "C" fn lithium_last_error() -> *const c_char {
    LAST_ERROR.with(|e| e.borrow().as_ptr())
}

/// # Safety
/// `s` is null or was returned by a function documented to return an owned string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lithium_string_free(s: *mut c_char) {
    if !s.is_null() {
        // SAFETY: promised by the caller.
        drop(unsafe { CString::from_raw(s) });
    }
}

/// # Safety
/// `config` is null or a NUL-terminated string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lithium_engine_new(config: *const c_char) -> *mut ApiEngine {
    guard(ptr::null_mut(), || {
        // SAFETY: promised by the caller.
        ApiEngine::new(unsafe { string(config) }?).map(boxed)
    })
}

/// # Safety
/// `engine` is null or a live handle. Models loaded from it may outlive it.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lithium_engine_free(engine: *mut ApiEngine) {
    // SAFETY: promised by the caller.
    unsafe { drop_box(engine) }
}

/// # Safety
/// `engine` is a live handle; the strings are null or NUL-terminated.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lithium_engine_call(
    engine: *const ApiEngine,
    method: *const c_char,
    params: *const c_char,
) -> *mut c_char {
    // SAFETY: promised by the caller.
    guard(ptr::null_mut(), || unsafe {
        let v = handle(engine)?.call(string(method)?, string(params)?)?;
        Ok(json_out(&v))
    })
}

/// # Safety
/// `engine` is a live handle, `model` is NUL-terminated, and `progress` accepts `user`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lithium_model_download(
    engine: *const ApiEngine,
    model: *const c_char,
    progress: Option<ProgressCallback>,
    user: *mut c_void,
) -> *mut c_char {
    // SAFETY: promised by the caller.
    guard(ptr::null_mut(), || unsafe {
        let mut f = |done, total| progress.is_none_or(|p| p(done, total, user));
        let v = handle(engine)?.download(string(model)?, &mut f)?;
        Ok(json_out(&v))
    })
}

/// # Safety
/// `engine` is a live handle; the strings are null or NUL-terminated.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lithium_model_load(
    engine: *const ApiEngine,
    model: *const c_char,
    request: *const c_char,
) -> *mut ApiModel {
    // SAFETY: promised by the caller.
    guard(ptr::null_mut(), || unsafe {
        handle(engine)?
            .load(string(model)?, string(request)?)
            .map(boxed)
    })
}

/// # Safety
/// `model` is a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lithium_model_plan(model: *const ApiModel) -> *mut c_char {
    guard(ptr::null_mut(), || {
        // SAFETY: promised by the caller.
        Ok(json_out(&unsafe { handle(model) }?.plan()))
    })
}

/// # Safety
/// `model` is null or a live handle. Its sessions may outlive it.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lithium_model_free(model: *mut ApiModel) {
    // SAFETY: promised by the caller.
    unsafe { drop_box(model) }
}

/// # Safety
/// `model` is a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lithium_session_new(model: *const ApiModel) -> *mut ApiSession {
    guard(ptr::null_mut(), || {
        // SAFETY: promised by the caller.
        unsafe { handle(model) }?.session().map(boxed)
    })
}

/// # Safety
/// `session` is a live handle, `input` is NUL-terminated, and `on_text` accepts `user`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lithium_session_generate(
    session: *const ApiSession,
    input: *const c_char,
    on_text: Option<TextCallback>,
    user: *mut c_void,
) -> *mut c_char {
    // SAFETY: promised by the caller.
    guard(ptr::null_mut(), || unsafe {
        let mut f = |t: &str| on_text.is_none_or(|cb| cb(c_string(t).as_ptr(), user));
        let v = handle(session)?.generate(string(input)?, &mut f)?;
        Ok(json_out(&v))
    })
}

/// # Safety
/// `session` is a live handle and `text` is NUL-terminated.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lithium_session_embed(
    session: *const ApiSession,
    text: *const c_char,
) -> *mut c_char {
    // SAFETY: promised by the caller.
    guard(ptr::null_mut(), || unsafe {
        Ok(json_out(&handle(session)?.embed(string(text)?)?))
    })
}

/// # Safety
/// `session` is a live handle. May be called while another thread generates.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lithium_session_cancel(session: *const ApiSession) -> c_int {
    guard(-1, || {
        // SAFETY: promised by the caller.
        unsafe { handle(session) }?.cancel();
        Ok(0)
    })
}

/// # Safety
/// `session` is a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lithium_session_reset(session: *const ApiSession) -> c_int {
    guard(-1, || {
        // SAFETY: promised by the caller.
        unsafe { handle(session) }?.reset();
        Ok(0)
    })
}

/// # Safety
/// `session` is a live handle and `path` is NUL-terminated.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lithium_session_save(
    session: *const ApiSession,
    path: *const c_char,
) -> c_int {
    // SAFETY: promised by the caller.
    guard(-1, || unsafe {
        handle(session)?.save(string(path)?)?;
        Ok(0)
    })
}

/// # Safety
/// `session` is a live handle and `path` is NUL-terminated.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lithium_session_restore(
    session: *const ApiSession,
    path: *const c_char,
) -> c_int {
    // SAFETY: promised by the caller.
    guard(-1, || unsafe {
        handle(session)?.restore(string(path)?)?;
        Ok(0)
    })
}

/// # Safety
/// `session` is null or a live handle that no thread is using.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lithium_session_free(session: *mut ApiSession) {
    // SAFETY: promised by the caller.
    unsafe { drop_box(session) }
}
