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

/// More than these sessions allocate, as in the planner's estimates.
const RESERVED: u64 = 192 << 20;

fn session_config(max_outputs: u32) -> SessionConfig {
    SessionConfig {
        process_limit: None,
        context: 512,
        batch: 128,
        micro_batch: 128,
        threads: 4,
        threads_batch: 4,
        poll: 50,
        kv_type: KvType::F16,
        embeddings: false,
        max_outputs,
        reserved: RESERVED,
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
        // The session has lent unused memory to the cache and taken it back at its end.
        assert!(s.peak_resident_bytes > budget && s.resident_bytes <= budget);
        assert!(s.evictions > 0 && s.hits > 0);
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

/// A session lends the empty part of its KV cache and its scratch memory to the expert cache. The
/// results must stay the same when it takes them back, rewinds and starts again.
#[test]
fn lent_memory_changes_no_result() {
    let budget = 300 << 20;
    let streamed = load_config(Some(ExpertStoreConfig {
        budget,
        policy: PolicyKind::Forecast,
        io_threads: 4,
        experts_used: 8,
        record_trace: false,
    }));
    let Some(models) = load(MOE, &load_config(None)).zip(load(MOE, &streamed)) else {
        return;
    };
    let ids = models
        .0
        .tokenize(&"The harbour master keeps a log. ".repeat(100), true)
        .unwrap();
    for kv_type in [KvType::F16, KvType::Q8] {
        let run = |m: &Arc<dyn Model>| {
            let config = SessionConfig {
                context: 2048,
                batch: 512,
                micro_batch: 512,
                kv_type,
                ..session_config(1)
            };
            let mut s = m
                .clone()
                .new_session(&config, CancelToken::default())
                .unwrap();
            let mut all = Vec::new();
            let mut limits = Vec::new();
            let mut step = |s: &mut Box<dyn Session>, from: usize, n: usize| {
                s.decode(&ids[from..from + n], from as u32, false).unwrap();
                all.push(s.logits(n - 1).unwrap().to_vec());
                limits.extend(m.moe_stats().map(|m| m.budget_bytes));
                if let Some(m) = m.moe_stats() {
                    assert!(m.resident_bytes <= m.budget_bytes, "{m:?}");
                }
            };
            step(&mut s, 0, 100);
            step(&mut s, 100, 1);
            step(&mut s, 101, 512);
            step(&mut s, 613, 1);
            assert!(s.truncate(50));
            step(&mut s, 50, 3);
            assert!(s.truncate(0));
            step(&mut s, 0, 7);
            let memory = s.memory();
            assert!(
                memory.host_kv + memory.host_compute < RESERVED,
                "{memory:?}"
            );
            (all, limits)
        };
        let (expected, _) = run(&models.0);
        let (got, limits) = run(&models.1);
        assert!(got == expected, "logits differ with {kv_type:?}");
        println!("{kv_type:?}: budgets {limits:?}");
        // Nothing is known before the first batch. Then the limit falls with the text and with the
        // size of the batch, and never exceeds what the session has reserved.
        assert_eq!(limits[0], budget);
        assert!(
            limits
                .iter()
                .all(|&l| l >= budget && l <= budget + RESERVED)
        );
        assert!(limits[1] > limits[3] && limits[3] > limits[2] && limits[5] > limits[4]);
        assert!(limits[1] > budget + RESERVED / 2);
    }
    assert_eq!(models.1.moe_stats().unwrap().budget_bytes, budget);
}

#[test]
fn a_restored_session_gives_identical_logits() {
    let streamed = load_config(Some(ExpertStoreConfig {
        budget: 400 << 20,
        policy: PolicyKind::Forecast,
        io_threads: 4,
        experts_used: 8,
        record_trace: false,
    }));
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("state");
    for (name, load_config, kv_type) in [
        (DENSE, load_config(None), KvType::F16),
        (MOE, streamed, KvType::Q8),
    ] {
        let Some(m) = load(name, &load_config) else {
            return;
        };
        let ids = m
            .tokenize(&"The harbour master keeps a log. ".repeat(60), true)
            .unwrap();
        let config = SessionConfig {
            context: 1024,
            batch: 512,
            micro_batch: 512,
            kv_type,
            ..session_config(1)
        };
        let session = || {
            m.clone()
                .new_session(&config, CancelToken::default())
                .unwrap()
        };
        let next = |s: &mut Box<dyn Session>| {
            [300, 301].map(|i| {
                s.decode(&ids[i..=i], i as u32, false).unwrap();
                s.logits(0).unwrap().to_vec()
            })
        };
        let mut s = session();
        s.decode(&ids[..300], 0, false).unwrap();
        s.save(&file, &ids[..300]).unwrap();
        let expected = next(&mut s);
        drop(s);

        let mut s = session();
        for used_before in [false, true] {
            assert_eq!(s.restore(&file, 300).unwrap(), &ids[..300]);
            assert!(
                next(&mut s) == expected,
                "{name}, used before: {used_before}"
            );
        }
        assert!(
            s.restore(&file, 299).is_err(),
            "too many tokens in the file"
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
