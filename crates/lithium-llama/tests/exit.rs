//! A program may exit while a model is loaded and generates. It must not crash then. Needs
//! LITHIUM_TEST_MODELS.

use std::process::Command;
use std::time::Duration;

use lithium_backend::*;
use lithium_llama::LlamaBackend;

const CHILD: &str = "LITHIUM_TEST_EXIT_CHILD";

#[test]
fn exit_during_generation() {
    let Some(dir) = std::env::var_os("LITHIUM_TEST_MODELS") else {
        return;
    };
    if std::env::var_os(CHILD).is_none() {
        let out = Command::new(std::env::current_exe().unwrap())
            .args(["exit_during_generation", "--nocapture"])
            .env(CHILD, "1")
            .output()
            .unwrap();
        let err = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(42), "{:?}\n{err}", out.status);
        return;
    }

    let path = std::path::Path::new(&dir).join("Qwen3-0.6B-Q4_K_M.gguf");
    let config = LoadConfig {
        gpu_layers: -1, // all layers if there is a GPU
        load_mode: LoadMode::Mmap,
        repack: false,
        expert_store: None,
    };
    let model = LlamaBackend::new()
        .load(&path, &config, &mut |_| true)
        .unwrap();
    let session = SessionConfig {
        context: 512,
        batch: 128,
        micro_batch: 128,
        threads: 2,
        threads_batch: 2,
        poll: 0,
        kv_type: KvType::F16,
        embeddings: false,
        max_outputs: 1,
        reserved: 0,
        process_limit: None,
    };
    let mut s = model.new_session(&session, CancelToken::default()).unwrap();
    std::thread::spawn(move || {
        while s.truncate(0) && s.decode(&[1; 64], 0, false).is_ok() {}
        // Dropping the session while the process exits is part of the test.
    });
    std::thread::sleep(Duration::from_millis(500));
    std::process::exit(42);
}
