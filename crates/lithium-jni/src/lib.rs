//! Native side of `io.github.badirj.lithium.Native`. Handles are pointers passed as `long`; the
//! Kotlin classes own them and make sure that a freed handle is never used.

use std::panic::{AssertUnwindSafe, catch_unwind};

use jni::JNIEnv;
use jni::objects::{JClass, JObject, JString, JValue};
use jni::sys::{jlong, jstring};
use lithium::api::{ApiEngine, ApiModel, ApiSession, Result};

const EXCEPTION: &str = "io/github/badirj/lithium/LithiumException";

/// Run `f`; throw a Java exception if it fails or panics.
fn guard<'l, T>(
    env: &mut JNIEnv<'l>,
    failure: T,
    f: impl FnOnce(&mut JNIEnv<'l>) -> Result<T>,
) -> T {
    let error = match catch_unwind(AssertUnwindSafe(|| f(env))) {
        Ok(Ok(v)) => return v,
        Ok(Err(e)) => e,
        Err(_) => "internal error (panic) in Lithium".into(),
    };
    // An exception thrown by a callback is already on its way to the caller.
    if !env.exception_check().unwrap_or(true) {
        // If even this fails, the JVM has a pending error of its own.
        let _ = env.throw_new(EXCEPTION, error);
    }
    failure
}

fn string(env: &mut JNIEnv, s: &JString) -> Result<String> {
    env.get_string(s).map(Into::into).map_err(|e| e.to_string())
}

fn output(env: &mut JNIEnv, v: &serde_json::Value) -> Result<jstring> {
    env.new_string(v.to_string())
        .map(|s| s.into_raw())
        .map_err(|e| e.to_string())
}

fn boxed<T>(v: T) -> jlong {
    Box::into_raw(Box::new(v)) as jlong
}

/// # Safety
/// `h` is 0 or a live handle of type `T`.
unsafe fn handle<'a, T>(h: jlong) -> Result<&'a T> {
    // SAFETY: promised by the caller.
    unsafe { (h as *const T).as_ref() }.ok_or_else(|| "this object is closed".into())
}

/// # Safety
/// `h` is 0 or a live handle of type `T` that is not used again.
unsafe fn free<T>(env: &mut JNIEnv, h: jlong) {
    guard(env, (), |_| {
        if h != 0 {
            // SAFETY: promised by the caller.
            drop(unsafe { Box::from_raw(h as *mut T) });
        }
        Ok(())
    });
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_io_github_badirj_lithium_Native_engineNew<'l>(
    mut env: JNIEnv<'l>,
    _: JClass<'l>,
    config: JString<'l>,
) -> jlong {
    guard(&mut env, 0, |env| {
        ApiEngine::new(&string(env, &config)?).map(boxed)
    })
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_io_github_badirj_lithium_Native_engineCall<'l>(
    mut env: JNIEnv<'l>,
    _: JClass<'l>,
    engine: jlong,
    method: JString<'l>,
    params: JString<'l>,
) -> jstring {
    guard(&mut env, std::ptr::null_mut(), |env| {
        let (m, p) = (string(env, &method)?, string(env, &params)?);
        // SAFETY: the Kotlin class passes a live handle.
        let v = unsafe { handle::<ApiEngine>(engine) }?.call(&m, &p)?;
        output(env, &v)
    })
}

/// `sink` has a method `boolean onProgress(long done, long total)`.
#[unsafe(no_mangle)]
pub extern "system" fn Java_io_github_badirj_lithium_Native_download<'l>(
    mut env: JNIEnv<'l>,
    _: JClass<'l>,
    engine: jlong,
    model: JString<'l>,
    sink: JObject<'l>,
) -> jstring {
    guard(&mut env, std::ptr::null_mut(), |env| {
        let model = string(env, &model)?;
        let mut progress = |done: u64, total: u64| {
            let args = [JValue::Long(done as i64), JValue::Long(total as i64)];
            env.call_method(&sink, "onProgress", "(JJ)Z", &args)
                .and_then(|r| r.z())
                .unwrap_or(false)
        };
        // SAFETY: the Kotlin class passes a live handle.
        let v = unsafe { handle::<ApiEngine>(engine) }?.download(&model, &mut progress)?;
        output(env, &v)
    })
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_io_github_badirj_lithium_Native_engineFree<'l>(
    mut env: JNIEnv<'l>,
    _: JClass<'l>,
    engine: jlong,
) {
    // SAFETY: the Kotlin class frees each handle once.
    unsafe { free::<ApiEngine>(&mut env, engine) }
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_io_github_badirj_lithium_Native_modelLoad<'l>(
    mut env: JNIEnv<'l>,
    _: JClass<'l>,
    engine: jlong,
    model: JString<'l>,
    request: JString<'l>,
) -> jlong {
    guard(&mut env, 0, |env| {
        let (m, r) = (string(env, &model)?, string(env, &request)?);
        // SAFETY: the Kotlin class passes a live handle.
        unsafe { handle::<ApiEngine>(engine) }?
            .load(&m, &r)
            .map(boxed)
    })
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_io_github_badirj_lithium_Native_modelPlan<'l>(
    mut env: JNIEnv<'l>,
    _: JClass<'l>,
    model: jlong,
) -> jstring {
    guard(&mut env, std::ptr::null_mut(), |env| {
        // SAFETY: the Kotlin class passes a live handle.
        let v = unsafe { handle::<ApiModel>(model) }?.plan();
        output(env, &v)
    })
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_io_github_badirj_lithium_Native_modelFree<'l>(
    mut env: JNIEnv<'l>,
    _: JClass<'l>,
    model: jlong,
) {
    // SAFETY: the Kotlin class frees each handle once.
    unsafe { free::<ApiModel>(&mut env, model) }
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_io_github_badirj_lithium_Native_sessionNew<'l>(
    mut env: JNIEnv<'l>,
    _: JClass<'l>,
    model: jlong,
) -> jlong {
    guard(&mut env, 0, |_| {
        // SAFETY: the Kotlin class passes a live handle.
        unsafe { handle::<ApiModel>(model) }?.session().map(boxed)
    })
}

/// `sink` has a method `boolean onText(String text)`.
#[unsafe(no_mangle)]
pub extern "system" fn Java_io_github_badirj_lithium_Native_sessionGenerate<'l>(
    mut env: JNIEnv<'l>,
    _: JClass<'l>,
    session: jlong,
    input: JString<'l>,
    sink: JObject<'l>,
) -> jstring {
    guard(&mut env, std::ptr::null_mut(), |env| {
        let input = string(env, &input)?;
        let mut on_text = |t: &str| {
            // Free the Java string at once; an answer can have thousands of pieces.
            env.with_local_frame(4, |env| {
                let s = env.new_string(t)?;
                env.call_method(&sink, "onText", "(Ljava/lang/String;)Z", &[(&s).into()])?
                    .z()
            })
            .unwrap_or(false)
        };
        // SAFETY: the Kotlin class passes a live handle.
        let v = unsafe { handle::<ApiSession>(session) }?.generate(&input, &mut on_text)?;
        output(env, &v)
    })
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_io_github_badirj_lithium_Native_sessionCancel<'l>(
    mut env: JNIEnv<'l>,
    _: JClass<'l>,
    session: jlong,
) {
    guard(&mut env, (), |_| {
        // SAFETY: the Kotlin class passes a live handle.
        unsafe { handle::<ApiSession>(session) }?.cancel();
        Ok(())
    });
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_io_github_badirj_lithium_Native_sessionReset<'l>(
    mut env: JNIEnv<'l>,
    _: JClass<'l>,
    session: jlong,
) {
    guard(&mut env, (), |_| {
        // SAFETY: the Kotlin class passes a live handle.
        unsafe { handle::<ApiSession>(session) }?.reset();
        Ok(())
    });
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_io_github_badirj_lithium_Native_sessionSave<'l>(
    mut env: JNIEnv<'l>,
    _: JClass<'l>,
    session: jlong,
    path: JString<'l>,
) {
    guard(&mut env, (), |env| {
        let path = string(env, &path)?;
        // SAFETY: the Kotlin class passes a live handle.
        unsafe { handle::<ApiSession>(session) }?.save(&path)
    });
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_io_github_badirj_lithium_Native_sessionRestore<'l>(
    mut env: JNIEnv<'l>,
    _: JClass<'l>,
    session: jlong,
    path: JString<'l>,
) {
    guard(&mut env, (), |env| {
        let path = string(env, &path)?;
        // SAFETY: the Kotlin class passes a live handle.
        unsafe { handle::<ApiSession>(session) }?.restore(&path)
    });
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_io_github_badirj_lithium_Native_sessionFree<'l>(
    mut env: JNIEnv<'l>,
    _: JClass<'l>,
    session: jlong,
) {
    // SAFETY: the Kotlin class frees each handle once.
    unsafe { free::<ApiSession>(&mut env, session) }
}
