//! Calls the C ABI as a foreign caller would. The generation part needs LITHIUM_TEST_MODELS.
#![allow(clippy::undocumented_unsafe_blocks)] // Every block calls the C ABI with live handles.

use std::ffi::{CStr, CString, c_char, c_void};
use std::ptr::null;

use lithium::*;
use serde_json::{Value, json};

fn c(s: &str) -> CString {
    CString::new(s).unwrap()
}

/// Take ownership of a result, or report the error.
unsafe fn take(p: *mut c_char) -> Result<Value, String> {
    unsafe {
        if p.is_null() {
            return Err(CStr::from_ptr(lithium_last_error())
                .to_str()
                .unwrap()
                .into());
        }
        let v = serde_json::from_slice(CStr::from_ptr(p).to_bytes()).unwrap();
        lithium_string_free(p);
        Ok(v)
    }
}

unsafe extern "C" fn collect(text: *const c_char, user: *mut c_void) -> bool {
    unsafe { &mut *user.cast::<String>() }
        .push_str(unsafe { CStr::from_ptr(text) }.to_str().unwrap());
    true
}

unsafe extern "C" fn stop(_: *const c_char, _: *mut c_void) -> bool {
    false
}

#[test]
fn abi() {
    let home = tempfile::tempdir().unwrap();
    let config = json!({"home": home.path(), "memory_limit": 1200u64 << 20}).to_string();
    unsafe {
        assert!(lithium_engine_new(c("{\"nope\": 1}").as_ptr()).is_null());
        assert!(take(std::ptr::null_mut()).unwrap_err().contains("nope"));
        assert!(
            take(lithium_engine_call(null(), null(), null()))
                .unwrap_err()
                .contains("null")
        );

        let e = lithium_engine_new(c(&config).as_ptr());
        assert!(!e.is_null());
        let call = |m: &str, p: &str| take(lithium_engine_call(e, c(m).as_ptr(), c(p).as_ptr()));
        assert!(call("device.inspect", "").unwrap()["memory"]["total"].as_u64() > Some(0));
        assert_eq!(
            call("engine.status", "").unwrap()["budget"]["limit"],
            1200u64 << 20
        );
        assert_eq!(call("models.list", "").unwrap(), json!([]));
        assert!(call("nope", "").is_err() && call("models.verify", "").is_err());
        assert!(lithium_model_load(e, c("missing").as_ptr(), null()).is_null());

        if let Some(dir) = std::env::var_os("LITHIUM_TEST_MODELS") {
            let path = std::path::Path::new(&dir).join("Qwen3-0.6B-Q4_K_M.gguf");
            let request = c(r#"{"profile": "low-memory", "context": 1024}"#);
            let m = lithium_model_load(e, c(path.to_str().unwrap()).as_ptr(), request.as_ptr());
            assert!(!m.is_null(), "{:?}", take(std::ptr::null_mut()));
            assert_eq!(
                take(lithium_model_plan(m)).unwrap()["profile"],
                "low-memory"
            );
            let s = lithium_session_new(m);
            // The session keeps what it needs alive.
            lithium_model_free(m);
            lithium_engine_free(e);
            let input = c(&json!({
                "message": "Name the capital of France. /no_think",
                "options": {"max_tokens": 40, "sampling": {"temperature": 0}},
            })
            .to_string());
            let mut text = String::new();
            let user = (&raw mut text).cast();
            let r = take(lithium_session_generate(
                s,
                input.as_ptr(),
                Some(collect),
                user,
            ))
            .unwrap();
            assert!(text.contains("Paris"));
            assert_eq!(
                (r["text"].as_str(), r["finish"].as_str()),
                (Some(&*text), Some("stop"))
            );
            let file = home.path().join("chat.session");
            let file = c(file.to_str().unwrap());
            assert_eq!(lithium_session_save(s, file.as_ptr()), 0);
            assert_eq!(lithium_session_restore(s, c("missing").as_ptr()), -1);
            assert_eq!(lithium_session_restore(s, file.as_ptr()), 0);
            assert_eq!(lithium_session_reset(s), 0);
            let r = take(lithium_session_generate(
                s,
                input.as_ptr(),
                Some(stop),
                user,
            ))
            .unwrap();
            assert_eq!(r["finish"], "cancelled");
            assert!(take(lithium_session_generate(s, c("{}").as_ptr(), None, user)).is_err());
            lithium_session_free(s);
        } else {
            lithium_engine_free(e);
        }
    }
}
