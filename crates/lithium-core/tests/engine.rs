//! Engine behaviour on real models; skipped unless LITHIUM_TEST_MODELS is set.

use std::path::PathBuf;

use lithium_core::memory::PressureLevel;
use lithium_core::*;

struct Fixture {
    engine: Engine,
    dense: String,
    moe: String,
    _home: tempfile::TempDir,
}

fn fixture(limit_mib: u64) -> Option<Fixture> {
    let dir = PathBuf::from(std::env::var_os("LITHIUM_TEST_MODELS")?);
    let home = tempfile::tempdir().unwrap();
    let path = |f: &str| dir.join(f).to_str().unwrap().to_owned();
    Some(Fixture {
        engine: Engine::new(EngineConfig {
            home: home.path().into(),
            memory_limit: Some(limit_mib << 20),
        })
        .unwrap(),
        dense: path("Qwen3-0.6B-Q4_K_M.gguf"),
        moe: path("granite-3.1-1b-a400m-instruct-Q4_K_M.gguf"),
        _home: home,
    })
}

fn small() -> Request {
    Request {
        context: Some(1024),
        ..Default::default()
    }
}

fn greedy(max_tokens: u32) -> GenerateOptions {
    GenerateOptions {
        max_tokens,
        sampling: SamplingParams::greedy(),
        ..Default::default()
    }
}

#[test]
fn conversation_reuses_the_prefix_and_streams() {
    let Some(f) = fixture(1200) else { return };
    let m = f.engine.load(&f.dense, &small()).unwrap();
    let mut s = m.session().unwrap();
    let mut streamed = String::new();
    let a = s
        .chat(
            "Name the capital of France. /no_think",
            &greedy(40),
            &mut |t| {
                streamed.push_str(t);
                true
            },
        )
        .unwrap();
    assert!(a.text.contains("Paris"), "{}", a.text);
    assert_eq!(a.text, streamed);
    assert_eq!((a.finish, a.stats.cached_tokens), (FinishReason::Stop, 0));
    let b = s
        .chat("And of Italy? /no_think", &greedy(40), &mut |_| true)
        .unwrap();
    assert!(b.text.contains("Rom"), "{}", b.text);
    assert!(b.stats.cached_tokens > 0, "{:?}", b.stats);

    // A fresh session evaluates the same conversation in other batches. Some kernels round
    // differently then, which can turn "Rome" into "Roma", but not into another city.
    let history = s.history()[..3].to_vec();
    let mut fresh = m.session().unwrap();
    let c = fresh
        .complete_chat(&history, &greedy(40), &mut |_| true)
        .unwrap();
    assert!(c.text.contains("Rom"), "{}", c.text);
    assert_eq!(c.stats.cached_tokens, 0);

    let mut n = 0;
    let d = s
        .generate("Once upon a time", &greedy(50), &mut |_| {
            n += 1;
            n < 3
        })
        .unwrap();
    assert_eq!((d.finish, n), (FinishReason::Cancelled, 3));
}

#[test]
fn models_share_one_budget() {
    let Some(f) = fixture(1000) else { return };
    let e = &f.engine;
    {
        let m = e.load(&f.dense, &small()).unwrap();
        let mut s = m.session().unwrap();
        s.generate("Hello", &greedy(2), &mut |_| true).unwrap();
        let used = e.budget();
        assert!(used.used > 380 << 20 && used.used <= used.limit, "{used:?}");
        assert_eq!(e.loaded()[0].references, 2); // `m` and the session
        // The dense model is in use, so the second one has to live with what is left.
        assert!(
            e.load(&f.moe, &small())
                .is_ok_and(|m| m.plan().load.expert_store.is_some())
        );
        assert_eq!(e.loaded().len(), 2);
    }
    e.relieve_pressure(PressureLevel::Warning);
    assert_eq!((e.loaded().len(), e.budget().used), (0, 0));

    e.load(&f.dense, &small()).unwrap();
    let moe = e.load(&f.moe, &small()).unwrap();
    assert_eq!(e.loaded().len(), 1, "the idle model was unloaded");
    let mut s = moe.session().unwrap();
    let before = s.generate("Hello", &greedy(8), &mut |_| true).unwrap();
    e.relieve_pressure(PressureLevel::Critical);
    s.reset();
    let after = s.generate("Hello", &greedy(8), &mut |_| true).unwrap();
    assert_eq!(before.text, after.text);
    if let Some(moe) = after.stats.moe {
        assert!(moe.resident_bytes <= moe.budget_bytes);
    }
    assert!(e.budget().peak <= e.budget().limit);
}

#[test]
fn a_model_that_cannot_fit_is_refused_before_loading() {
    let Some(f) = fixture(150) else { return };
    assert!(matches!(
        f.engine.load(&f.dense, &small()),
        Err(Error::Plan(_))
    ));
    assert_eq!(f.engine.budget().peak, 0);
}

/// Kernels round differently for batches of another size, so the text may differ in a near tie.
/// That rejected drafts leave no trace is checked on logits in lithium-llama.
#[test]
fn drafting_copies_a_list_and_keeps_the_conversation() {
    let Some(f) = fixture(1200) else { return };
    let list = "Copy this list exactly, twice: apple, banana, cherry, grape, lemon, mango, melon, \
                orange, peach, pear, plum, quince. /no_think";
    let req = Request {
        speculate: Some(4),
        ..small()
    };
    let m = f.engine.load(&f.dense, &req).unwrap();
    let mut s = m.session().unwrap();
    let a = s.chat(list, &greedy(100), &mut |_| true).unwrap();
    assert!(a.text.contains("pear, plum, quince"), "{}", a.text);
    let st = a.stats;
    assert!(
        st.accepted_tokens > 8 && st.accepted_tokens <= st.drafted_tokens,
        "{st:?}"
    );
    let b = s
        .chat(
            "Which city is the capital of France? /no_think",
            &greedy(30),
            &mut |_| true,
        )
        .unwrap();
    assert!(b.text.contains("Paris"), "{}", b.text);
    assert!(
        b.stats.cached_tokens > a.stats.prompt_tokens,
        "{:?}",
        b.stats
    );
}
