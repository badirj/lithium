//! Reproducible benchmarks and the autotuner built on them.

mod eval;
mod report;
mod stats;
mod tune;

use std::path::Path;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

pub use eval::{ChoiceScore, Question, TextScore, score_choices, score_text};
use lithium_core::backend::{SessionMemory, Token};
use lithium_core::hardware::{Energy, EnergyMeter, HardwareInfo, PowerState, power_state};
use lithium_core::memory::{MemorySampler, MemoryTrace};
use lithium_core::{
    BackendError, Engine, Error, GenerateOptions, GenerationStats, MoeStats, Plan, Request,
    SamplingParams,
};
pub use report::{compare_markdown, markdown};
use serde::{Deserialize, Serialize};
pub use stats::Summary;
pub use tune::{Trial, Tuned, tune};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Workload {
    pub prompt_tokens: u32,
    pub generated_tokens: u32,
    pub repetitions: u32,
    /// Runs before measuring. 0 includes the cold start in the results.
    pub warmup: u32,
    /// After the repetitions, generate for this many seconds and record the speed over time.
    pub sustained_seconds: u32,
}

impl Default for Workload {
    fn default() -> Self {
        Self {
            prompt_tokens: 128,
            generated_tokens: 64,
            repetitions: 5,
            warmup: 1,
            sustained_seconds: 0,
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct ModelIdentity {
    pub file: String,
    pub sha256: Option<String>,
    pub revision: Option<String>,
    pub quantization: String,
    pub architecture: String,
    pub bytes: u64,
}

#[derive(Clone, Debug, Serialize)]
pub struct SustainedPoint {
    pub seconds: f64,
    pub decode_tok_s: f64,
}

/// Energy of the measured repetitions, prompts included.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct EnergyReport {
    pub total: Energy,
    /// Power just before the model was loaded. The counter sees more than this process.
    pub idle_watts: f64,
    pub joules_per_token: f64,
    /// Without what the idle machine would have used in the same time.
    pub net_joules_per_token: f64,
}

const IDLE_MEASUREMENT: Duration = Duration::from_secs(3);

/// One benchmark run with everything needed to repeat it.
#[derive(Clone, Debug, Serialize)]
pub struct Report {
    pub schema: u32,
    pub created_unix: u64,
    pub lithium_version: &'static str,
    pub backend: String,
    pub backend_build: String,
    pub hardware: HardwareInfo,
    pub model: ModelIdentity,
    pub workload: Workload,
    pub plan: Plan,
    /// Load time of this process. The OS file cache may have been warm.
    pub load_ms: f64,
    pub first_token_ms: Summary,
    pub prefill_tok_s: Summary,
    pub decode_tok_s: Summary,
    pub memory: MemoryTrace,
    pub buffers: SessionMemory,
    /// Expert cache activity of the measured repetitions.
    pub moe: Option<MoeStats>,
    pub sustained: Vec<SustainedPoint>,
    pub energy: Option<EnergyReport>,
    pub power_before: PowerState,
    pub power_after: PowerState,
    pub not_measured: Vec<&'static str>,
}

/// A fixed text, repeated and cut to length. Real text matters for MoE models: random tokens would
/// give an unrealistic expert routing.
const TEXT: &str = include_str!("workload.txt");

fn prompt(
    model: &lithium_core::LoadedModel,
    tokens: u32,
    variant: u32,
) -> Result<Vec<Token>, Error> {
    let all = model.backend().tokenize(TEXT, true)?;
    // Each repetition starts elsewhere, so that prefix reuse and cached experts do not flatter it.
    let start = 1 + (variant as usize * 97) % (all.len() - 1);
    Ok(std::iter::once(all[0])
        .chain(all[1..].iter().copied().cycle().skip(start))
        .take(tokens.max(1) as usize)
        .collect())
}

fn options(max_tokens: u32) -> GenerateOptions {
    GenerateOptions {
        max_tokens,
        sampling: SamplingParams::greedy(),
        ignore_end: true,
        ..Default::default()
    }
}

/// Load a model and measure it. The model is loaded by this call, so its load time is included.
pub fn run(engine: &Engine, reference: &str, req: &Request, w: &Workload) -> Result<Report, Error> {
    let power_before = power_state();
    let meter = EnergyMeter::detect();
    let idle_watts = meter.as_ref().and_then(|m| {
        let span = m.start();
        std::thread::sleep(IDLE_MEASUREMENT);
        Some(span.stop()?.watts())
    });
    let sampler = MemorySampler::start(Duration::from_millis(5));
    let t = Instant::now();
    let model = engine.load(reference, req)?;
    let load_ms = t.elapsed().as_secs_f64() * 1e3;
    let mut session = model.session()?;

    let mut once = |variant: u32, n: u32| -> Result<GenerationStats, Error> {
        session.reset();
        let p = prompt(&model, w.prompt_tokens, variant)?;
        Ok(session
            .generate_tokens(&p, &options(n), &mut |_| true)?
            .stats)
    };
    for i in 0..w.warmup {
        once(1000 + i, w.generated_tokens.min(16))?;
    }
    let moe_before = model.backend().moe_stats();
    let span = meter.map(|m| m.start());
    let runs = (0..w.repetitions.max(1))
        .map(|i| once(i, w.generated_tokens))
        .collect::<Result<Vec<_>, _>>()?;
    let energy = span
        .and_then(|s| s.stop())
        .zip(idle_watts)
        .map(|(total, idle_watts)| {
            let tokens: u32 = runs
                .iter()
                .map(|r| r.prompt_tokens - r.cached_tokens + r.generated_tokens)
                .sum();
            let per_token = |j: f64| j / f64::from(tokens.max(1));
            EnergyReport {
                total,
                idle_watts,
                joules_per_token: per_token(total.joules),
                net_joules_per_token: per_token(total.joules - idle_watts * total.seconds),
            }
        });
    let moe = model
        .backend()
        .moe_stats()
        .zip(moe_before)
        .map(|(a, b)| a.since(&b));

    let mut sustained = Vec::new();
    let begin = Instant::now();
    let mut variant = 5000;
    while begin.elapsed().as_secs() < w.sustained_seconds.into() {
        let s = once(variant, 64)?;
        variant += 1;
        sustained.push(SustainedPoint {
            seconds: begin.elapsed().as_secs_f64(),
            decode_tok_s: s.decode_tok_s(),
        });
    }
    let memory = sampler.stop();

    let path = engine.registry().locate(reference)?;
    let summary = lithium_storage::Gguf::open(&path)?.summary();
    let installed = engine.registry().installed(reference).ok();
    let caps = engine.capabilities();
    let of = |f: &dyn Fn(&GenerationStats) -> f64| Summary::new(runs.iter().map(f).collect());
    Ok(Report {
        schema: 1,
        created_unix: SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs()),
        lithium_version: env!("CARGO_PKG_VERSION"),
        backend: format!("{} {}", caps.name, caps.version),
        backend_build: caps.build,
        hardware: engine.hardware().clone(),
        model: ModelIdentity {
            file: file_name(&path),
            sha256: installed.as_ref().map(|i| i.sha256.clone()),
            revision: installed.and_then(|i| i.source).map(|s| s.revision),
            quantization: summary.quantization,
            architecture: summary.architecture,
            bytes: summary.file_size,
        },
        workload: w.clone(),
        plan: model.plan().clone(),
        load_ms,
        first_token_ms: of(&|s| s.first_token.as_secs_f64() * 1e3),
        prefill_tok_s: of(&GenerationStats::prefill_tok_s),
        decode_tok_s: of(&GenerationStats::decode_tok_s),
        memory,
        buffers: session.memory(),
        moe,
        sustained,
        energy,
        power_before,
        power_after: power_state(),
        not_measured: match energy {
            Some(_) => Vec::new(),
            None => vec!["energy: this process cannot read an energy counter here"],
        },
    })
}

fn file_name(p: &Path) -> String {
    p.file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default()
}

/// Run `text`, or the benchmark text, through a mixture-of-experts model token by token, as in generation, and
/// return which experts each layer used.
pub fn record_trace(
    engine: &Engine,
    reference: &str,
    req: &Request,
    tokens: u32,
    text: Option<&str>,
) -> Result<lithium_moe::sim::Trace, Error> {
    let model = load_for_trace(engine, reference, req)?;
    let mut ids = match text {
        Some(t) => model.backend().tokenize(t, true)?,
        None => prompt(&model, tokens, 0)?,
    };
    ids.truncate(tokens.min(model.plan().session.context) as usize);
    let mut s = model
        .backend()
        .clone()
        .new_session(&model.plan().session, Default::default())?;
    for (i, t) in ids.iter().enumerate() {
        s.decode(&[*t], i as u32, false)?;
    }
    drop(s);
    routing(&model)
}

/// A conversation to record: the user's messages, and how many tokens each answer gets at most.
#[derive(Clone, Debug, Deserialize)]
pub struct Chat {
    pub label: String,
    pub messages: Vec<String>,
    pub tokens: u32,
}

/// Hold `chats` one after the other, as an application would: prompts are evaluated in batches, the
/// model writes the answers, and a new chat starts without history but with the same expert cache.
pub fn record_chats(
    engine: &Engine,
    reference: &str,
    req: &Request,
    chats: &[Chat],
) -> Result<lithium_moe::sim::Trace, Error> {
    let model = load_for_trace(engine, reference, req)?;
    let mut marks = Vec::new();
    for c in chats {
        marks.push((routing(&model)?.visits.len(), c.label.clone()));
        hold_chats(&model, std::slice::from_ref(c), &mut |_, _| {})?;
    }
    let mut t = routing(&model)?;
    t.marks = marks;
    Ok(t)
}

/// Hold `chats` one after the other and hand every answer to `on_answer`.
pub fn hold_chats(
    model: &std::sync::Arc<lithium_core::LoadedModel>,
    chats: &[Chat],
    on_answer: &mut dyn FnMut(&Chat, &lithium_core::Generation),
) -> Result<(), Error> {
    let mut session = model.session()?;
    for c in chats {
        session.reset();
        for m in &c.messages {
            let opts = GenerateOptions {
                max_tokens: c.tokens,
                sampling: SamplingParams::greedy(),
                ..Default::default()
            };
            on_answer(c, &session.chat(m, &opts, &mut |_| true)?);
        }
    }
    Ok(())
}

fn load_for_trace(
    engine: &Engine,
    reference: &str,
    req: &Request,
) -> Result<std::sync::Arc<lithium_core::LoadedModel>, Error> {
    let gguf = lithium_storage::Gguf::open(&engine.registry().locate(reference)?)?;
    let mut req = req.clone();
    req.record_trace = true;
    // The trace does not depend on the cache size, so use as much as there is.
    req.expert_cache = req.expert_cache.or(Some(gguf.summary().expert_bytes));
    engine.load(reference, &req)
}

fn routing(model: &lithium_core::LoadedModel) -> Result<lithium_moe::sim::Trace, Error> {
    let unsupported = || BackendError::Unsupported("expert routing of this model".into());
    Ok(model.backend().moe_trace().ok_or_else(unsupported)?)
}

/// Perplexity of the model on the built-in text: a quick check that a configuration (KV type,
/// expert streaming) does not change quality. Not comparable with published numbers.
pub fn perplexity(
    engine: &Engine,
    reference: &str,
    req: &Request,
    tokens: u32,
) -> Result<f64, Error> {
    let model = engine.load(reference, req)?;
    let cfg = &model.plan().session;
    let ids = prompt(&model, tokens.min(cfg.context - 1), 0)?;
    Ok(eval::score_tokens(model.backend(), cfg, &ids)?.perplexity)
}
