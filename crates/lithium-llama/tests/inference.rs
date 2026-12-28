//! Runs real models. Set LITHIUM_TEST_MODELS to a directory with the catalog models; without it the
//! tests are skipped, because CI jobs without a model cache could not run them.

use std::path::PathBuf;
use std::sync::Arc;

use lithium_backend::*;
use lithium_llama::LlamaBackend;

fn model(file: &str) -> Option<PathBuf> {
    let dir = std::env::var_os("LITHIUM_TEST_MODELS")?;
    let p = PathBuf::from(dir).join(file);
    assert!(p.exists(), "{} is missing", p.display());
    Some(p)
}

const DENSE: &str = "Qwen3-0.6B-Q4_K_M.gguf";
const MOE: &str = "granite-3.1-1b-a400m-instruct-Q4_K_M.gguf";

fn load_config(expert_store: Option<ExpertStoreConfig>) -> LoadConfig {
    LoadConfig {
        gpu_layers: 0,
        load_mode: LoadMode::Mmap,
        repack: false,
        expert_store,
    }
}

fn session_config(max_outputs: u32) -> SessionConfig {
    SessionConfig {
        context: 512,
        batch: 128,
        micro_batch: 128,
        threads: 4,
        threads_batch: 4,
        poll: 50,
        kv_type: KvType::F16,
        embeddings: false,
        max_outputs,
    }
}

fn load(file: &str, cfg: &LoadConfig) -> Option<Arc<dyn Model>> {
    Some(
        LlamaBackend::new()
            .load(&model(file)?, cfg, &mut |_| true)
            .unwrap(),
    )
}

/// Greedy continuation and the raw logits of every step.
fn generate(m: &Arc<dyn Model>, prompt: &str, n: usize) -> (Vec<Token>, Vec<Vec<f32>>) {
    let mut s = m
        .clone()
        .new_session(&session_config(1), CancelToken::default())
        .unwrap();
    s.set_sampling(&SamplingParams::greedy()).unwrap();
    let tokens = m.tokenize(prompt, true).unwrap();
    s.decode(&tokens, 0, false).unwrap();
    let (mut out, mut logits) = (Vec::new(), Vec::new());
    for pos in (tokens.len() as u32..).take(n) {
        logits.push(s.logits(0).or(s.logits(tokens.len() - 1)).unwrap().to_vec());
        let t = s.sample().unwrap();
        out.push(t);
        s.decode(&[t], pos, false).unwrap();
    }
    (out, logits)
}

#[test]
fn dense_model_answers_and_cancels() {
    let Some(m) = load(DENSE, &load_config(None)) else {
        return;
    };
    let prompt = m
        .format_chat(&[ChatMessage {
            role: "user".into(),
            content: "What is the capital of France? /no_think".into(),
        }])
        .unwrap();
    let (tokens, _) = generate(&m, &prompt, 24);
    let text: Vec<u8> = tokens.iter().flat_map(|&t| m.token_bytes(t)).collect();
    let text = String::from_utf8_lossy(&text);
    assert!(text.contains("Paris"), "{text}");

    let cancel = CancelToken::default();
    let mut s = m
        .clone()
        .new_session(&session_config(1), cancel.clone())
        .unwrap();
    assert!(s.logits(0).is_none());
    assert!(matches!(
        s.decode(&[1; 600], 0, false),
        Err(BackendError::ContextFull)
    ));
    assert!(matches!(
        s.decode(&[1; 4], 0, true),
        Err(BackendError::Unsupported(_))
    ));
    cancel.cancel();
    assert!(matches!(
        s.decode(&[1; 100], 0, false),
        Err(BackendError::Cancelled)
    ));
    cancel.reset();
    assert!(s.truncate(0));
    s.decode(&[1; 100], 0, false).unwrap();
    let mem = s.memory();
    assert!(
        mem.host_kv > 0 && mem.host_compute > 0 && mem.host_weights > 300 << 20,
        "{mem:?}"
    );
}

/// The central claim of the expert store: with a small budget the model produces bit-identical
/// logits, not merely similar text.
#[test]
fn streamed_experts_give_identical_logits() {
    let Some(plain) = load(MOE, &load_config(None)) else {
        return;
    };
    let prompt = "The three most important ideas in computer science are";
    let expected = generate(&plain, prompt, 24);
    drop(plain);
    for policy in [
        PolicyKind::Lru,
        PolicyKind::Lfru,
        PolicyKind::Forecast,
        PolicyKind::LayerLfru,
    ] {
        let budget = 200 << 20;
        let m = load(
            MOE,
            &load_config(Some(ExpertStoreConfig {
                budget,
                policy,
                io_threads: 4,
                experts_used: 8,
                record_trace: true,
            })),
        )
        .unwrap();
        let got = generate(&m, prompt, 24);
        assert_eq!(got.0, expected.0, "{policy:?}");
        assert!(got.1 == expected.1, "logits differ under {policy:?}");
        let s = m.moe_stats().unwrap();
        println!("{policy:?}: hit rate {:.3}, {s:?}", s.hit_rate());
        assert!(s.peak_resident_bytes <= budget && s.evictions > 0 && s.hits > 0);
        assert_eq!(m.moe_trace().unwrap().visits.len(), 25 * 24);

        let first = m
            .clone()
            .new_session(&session_config(1), CancelToken::default());
        assert!(first.is_ok());
        let second = m
            .clone()
            .new_session(&session_config(1), CancelToken::default());
        assert!(
            second.is_err(),
            "a second session could evict experts in use"
        );
    }
}

/// Rejected drafts must leave no trace. Batches of one size are compared, because kernels round
/// differently for other sizes.
#[test]
fn rejected_tokens_leave_no_trace() {
    for file in [
        "Qwen3-0.6B-Q4_K_M.gguf",
        "granite-3.1-1b-a400m-instruct-Q4_K_M.gguf",
    ] {
        let Some(m) = load(file, &load_config(None)) else {
            return;
        };
        let ids = m
            .tokenize(&"The harbour master keeps a log. ".repeat(8), true)
            .unwrap();
        let run = |rejected: [Token; 3]| {
            let mut s = m
                .clone()
                .new_session(&session_config(4), CancelToken::default())
                .unwrap();
            s.decode(&ids[..32], 0, false).unwrap();
            let mut all = Vec::new();
            for (i, &id) in ids[32..40].iter().enumerate() {
                let [a, b, c] = rejected;
                s.decode(&[id, a, b, c], 32 + i as u32, true).unwrap();
                all.push(s.logits(0).unwrap().to_vec());
                assert!(s.truncate(33 + i as u32));
            }
            all
        };
        assert!(run([11, 12, 13]) == run([900, 70, 5]), "{file}");
    }
}
