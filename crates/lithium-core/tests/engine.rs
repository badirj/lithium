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

/// A restored session continues exactly like one that never ended, also with streamed experts.
#[test]
fn a_saved_conversation_continues_after_a_restart() {
    let Some(f) = fixture(1200) else { return };
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("sohbet ü.session");
    let streamed = Request {
        expert_cache: Some(400 << 20),
        kv_type: Some(KvType::Q8),
        ..small()
    };
    for (model, request) in [(&f.dense, small()), (&f.moe, streamed)] {
        let ask = |s: &mut Session, text: &str| s.chat(text, &greedy(10), &mut |_| true).unwrap();
        let first = "Write one sentence about a lighthouse. /no_think";
        let then = "Now one about its keeper. /no_think";
        let m = f.engine.load(model, &request).unwrap();
        let mut s = m.session().unwrap();
        assert!(s.save(&file).is_err(), "there is nothing to save yet");
        ask(&mut s, first);
        s.save(&file).unwrap();
        let expected = ask(&mut s, then);
        let history = s.history().to_vec();
        drop(s);

        let mut s = m.session().unwrap();
        s.restore(&file).unwrap();
        assert_eq!(s.history(), &history[..2]);
        let got = ask(&mut s, then);
        assert_eq!(got.text, expected.text);
        assert_eq!(got.stats.cached_tokens, expected.stats.cached_tokens);
        assert!(got.stats.cached_tokens > 10);
        // Also in a session that was used before.
        s.restore(&file).unwrap();
        assert_eq!(ask(&mut s, then).text, expected.text);

        // Damaged files are refused, and the session can still be used.
        let mut bytes = std::fs::read(&file).unwrap();
        let middle = bytes.len() / 2;
        bytes[middle] ^= 1;
        std::fs::write(&file, &bytes).unwrap();
        assert!(matches!(s.restore(&file), Err(Error::SavedSession(_))));
        assert!(s.history().is_empty());
        ask(&mut s, first);
        s.save(&file).unwrap();
        drop((s, m));
        f.engine.relieve_pressure(PressureLevel::Warning);
    }
    // The file now belongs to the streamed model.
    let m = f.engine.load(&f.dense, &small()).unwrap();
    let refused = m.session().unwrap().restore(&file);
    assert!(refused.unwrap_err().to_string().contains("another model"));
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

/// The planner lets the OS page a model that is a little too large. Sessions must get their memory then too.
#[test]
fn a_mapped_model_larger_than_the_limit_answers() {
    let request = Request {
        profile: Profile::MaximumCapacity,
        context: Some(256),
        gpu_layers: Some(0),
        // On AMD's processors the planner takes 16 bits where there is room, which changes near ties.
        kv_type: Some(KvType::Q8),
        ..Default::default()
    };
    let answer = |limit_mib, moe: bool| {
        let f = fixture(limit_mib)?;
        let m = f.engine.load(if moe { &f.moe } else { &f.dense }, &request);
        let m = m.unwrap();
        assert!(m.plan().load.expert_store.is_none());
        let total = m.plan().memory.total();
        let mut s = m.session().unwrap();
        let text = s.generate("The capital of France is", &greedy(8), &mut |_| true);
        Some((total > limit_mib << 20, text.unwrap().text))
    };
    for (moe, tight) in [(true, 800), (false, 300)] {
        let Some((too_large, text)) = answer(tight, moe) else {
            return;
        };
        assert!(too_large);
        assert_eq!((false, text), answer(1200, moe).unwrap());
    }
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
