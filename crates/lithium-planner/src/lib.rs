//! Turns facts about a device, a model and the current situation into a configuration, and says
//! why. Pure functions over plain data: everything measured or read from the OS comes in through
//! [`Situation`], so every decision can be tested.

use lithium_backend::{
    ComputeDevice, ExpertStoreConfig, KvType, LoadConfig, LoadMode, PolicyKind, SessionConfig,
};
use lithium_hardware::{CpuInfo, MemoryBandwidth, PowerState, ThermalState};
use lithium_storage::ModelSummary;
use serde::{Deserialize, Serialize};

const MIB: u64 = 1 << 20;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Profile {
    /// Pick one of the others from the situation.
    #[default]
    Auto,
    Performance,
    Balanced,
    BatterySaver,
    LowMemory,
    MaximumCapacity,
}

impl Profile {
    pub const ALL: [(&'static str, Self); 6] = [
        ("auto", Self::Auto),
        ("performance", Self::Performance),
        ("balanced", Self::Balanced),
        ("battery-saver", Self::BatterySaver),
        ("low-memory", Self::LowMemory),
        ("maximum-capacity", Self::MaximumCapacity),
    ];
    pub fn name(self) -> &'static str {
        Self::ALL
            .iter()
            .find(|(_, p)| *p == self)
            .map_or("auto", |(n, _)| n)
    }
}

impl std::str::FromStr for Profile {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        Self::ALL
            .iter()
            .find(|(n, _)| *n == s)
            .map(|(_, p)| *p)
            .ok_or_else(|| format!("unknown profile `{s}`"))
    }
}

/// Longer drafts are rarely right to the end.
const MAX_DRAFT: u32 = 32;

/// Memory of the process that [`estimate`] leaves out: code, vocabulary, stacks. Measured with
/// Qwen3 0.6B on Linux: 48 MiB. A dense model that misses its limit by this much reads its weights
/// again for every token.
const UNCOUNTED: u64 = 64 * MIB;
/// A model that is too large by at most this part of the free memory is mapped instead of streamed.
/// On a Raspberry Pi 5 `mmap` was faster when 1 and 4 % were missing, streaming when 8 % were
/// (docs/benchmarks).
const NEARLY_FITS: u64 = 20;

/// What the caller asked for. None leaves the choice to the planner.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Request {
    pub profile: Profile,
    pub context: Option<u32>,
    pub threads: Option<u32>,
    /// Threads for prompt processing; defaults to `threads`.
    pub threads_batch: Option<u32>,
    /// See [`SessionConfig::poll`].
    pub poll: Option<u32>,
    pub gpu_layers: Option<i32>,
    pub kv_type: Option<KvType>,
    pub micro_batch: Option<u32>,
    pub expert_cache: Option<u64>,
    pub expert_policy: Option<PolicyKind>,
    /// Record expert routing for analysis.
    pub record_trace: bool,
    pub embeddings: bool,
    /// Longest run of tokens to guess from the text and check in one evaluation; 0 turns it off.
    pub speculate: Option<u32>,
}

/// Everything the decision depends on.
#[derive(Clone, Debug)]
pub struct Situation<'a> {
    pub cpu: &'a CpuInfo,
    /// None if the device has not been benchmarked.
    pub bandwidth: Option<MemoryBandwidth>,
    pub devices: &'a [ComputeDevice],
    /// Bytes that may be used for this model, after the budget and other loaded models.
    pub memory_free: u64,
    pub power: PowerState,
    pub model: &'a ModelSummary,
    pub vocab: u32,
    /// Smallest expert cache that works for this model, and the size that holds all experts.
    pub expert_cache_range: (u64, u64),
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct MemoryEstimate {
    /// Weights that stay in RAM, without streamed experts.
    pub weights: u64,
    pub expert_cache: u64,
    pub kv_cache: u64,
    pub compute: u64,
}

impl MemoryEstimate {
    pub fn total(&self) -> u64 {
        self.weights + self.expert_cache + self.kv_cache + self.compute
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct Plan {
    /// The profile in effect; never `Auto`.
    pub profile: Profile,
    pub load: LoadConfig,
    pub session: SessionConfig,
    pub memory: MemoryEstimate,
    /// Upper bound for generation speed: memory bandwidth divided by the bytes read per token.
    /// An estimate, not a benchmark, and it assumes that no expert has to come from storage.
    pub decode_limit_tok_s: Option<f64>,
    /// One sentence per decision.
    pub reasons: Vec<String>,
}

#[derive(Debug, thiserror::Error, PartialEq)]
#[error("model needs at least {needed} bytes of memory, {available} are available. {hint}")]
pub struct Infeasible {
    pub needed: u64,
    pub available: u64,
    pub hint: String,
}

/// Scratch memory of a graph evaluation. The constants are fitted to llama.cpp's reported buffers
/// (see docs/benchmarks) and rounded up; the engine replaces the estimate by the real size once a
/// session exists.
fn compute_bytes(m: &ModelSummary, s: &SessionConfig, vocab: u32) -> u64 {
    let ub = u64::from(s.micro_batch);
    let activations = ub * u64::from(m.embedding.max(1)) * 4 * 24;
    let mask = ub * u64::from(s.context) * 4;
    // Only the last token of a prompt produces logits.
    let logits = u64::from(vocab) * 4;
    16 * MIB + activations + mask + logits
}

fn gpu<'a>(sit: &Situation<'a>) -> Option<&'a ComputeDevice> {
    sit.devices.iter().find(|d| d.is_gpu())
}

fn estimate(sit: &Situation, load: &LoadConfig, s: &SessionConfig) -> MemoryEstimate {
    let m = sit.model;
    // Layers on a GPU that shares the RAM do not save any.
    let own_memory = gpu(sit).is_some_and(|g| !g.shares_ram);
    let on_gpu = if !own_memory {
        0
    } else if load.gpu_layers < 0 {
        m.weight_bytes
    } else {
        m.weight_bytes / u64::from(m.layers.max(1)) * (load.gpu_layers as u64).min(m.layers.into())
    };
    let host = m.weight_bytes.saturating_sub(on_gpu);
    let kv = 2 * s.kv_type.bytes(m.kv_elements(s.context)) + m.recurrent_bytes;
    MemoryEstimate {
        weights: if load.expert_store.is_some() {
            m.weight_bytes - m.expert_bytes - m.lookup_bytes
        } else {
            host
        },
        expert_cache: load.expert_store.as_ref().map_or(0, |e| e.budget),
        kv_cache: if own_memory && load.gpu_layers < 0 {
            0
        } else {
            kv
        },
        compute: compute_bytes(m, s, sit.vocab),
    }
}

fn resolve_auto(sit: &Situation, reasons: &mut Vec<String>) -> Profile {
    let m = sit.model;
    // Weights plus an allowance for a modest context.
    let rough = m.weight_bytes + 2 * KvType::F16.bytes(m.kv_elements(2048)) + 128 * MIB;
    let (p, why) = if rough > sit.memory_free {
        if m.is_moe() {
            (
                Profile::MaximumCapacity,
                "the model does not fit in free memory and its experts can be streamed",
            )
        } else {
            (Profile::LowMemory, "the model barely fits in free memory")
        }
    } else if sit.power.thermal >= ThermalState::Serious {
        (Profile::BatterySaver, "the device is hot")
    } else {
        match sit.power.battery {
            Some(b) if !b.charging && b.percent.is_some_and(|p| p <= 20) => {
                (Profile::BatterySaver, "the battery is low")
            }
            Some(b) if !b.charging => (Profile::Balanced, "the device runs on battery"),
            _ => (
                Profile::Performance,
                "the model fits and the device has external power",
            ),
        }
    };
    reasons.push(format!("Profile {}: {why}.", p.name()));
    p
}

/// Choose a configuration for `req` in `sit`.
pub fn plan(req: &Request, sit: &Situation) -> Result<Plan, Infeasible> {
    let mut why = Vec::new();
    if req.profile != Profile::Auto {
        why.push(format!("Profile {}: requested.", req.profile.name()));
        return plan_as(req.profile, req, sit, why);
    }
    let first = resolve_auto(sit, &mut why);
    let planned = plan_as(first, req, sit, why);
    if planned.is_ok() || is_saving(first) {
        return planned;
    }
    // `resolve_auto` only guesses the size. If the fast plan turns out too large, save memory.
    let p = if sit.model.is_moe() {
        Profile::MaximumCapacity
    } else {
        Profile::LowMemory
    };
    let why = format!(
        "Profile {}: {} does not fit in free memory.",
        p.name(),
        first.name()
    );
    plan_as(p, req, sit, vec![why])
}

fn is_saving(profile: Profile) -> bool {
    matches!(profile, Profile::LowMemory | Profile::MaximumCapacity)
}

/// [`plan`] with a chosen profile. `req.profile` still tells whether the caller asked for it.
fn plan_as(
    profile: Profile,
    req: &Request,
    sit: &Situation,
    mut why: Vec<String>,
) -> Result<Plan, Infeasible> {
    let m = sit.model;
    let saving = is_saving(profile);

    let cores = sit.cpu.performance_cores().max(1);
    let threads = req.threads.unwrap_or_else(|| {
        if profile == Profile::BatterySaver {
            let t = sit
                .bandwidth
                .map_or(cores.div_ceil(2), |b| b.saturating_threads.min(cores.div_ceil(2)));
            why.push(format!(
                "{t} threads: half of the performance cores, to save energy."
            ));
            t.max(1)
        } else {
            why.push(format!(
                "{cores} threads: one per performance core; SMT siblings and slow cores hold the others back."
            ));
            cores
        }
    });

    let mut session = SessionConfig {
        context: req
            .context
            .unwrap_or(if saving { 2048 } else { 4096 })
            .min(m.context_train.max(512)),
        batch: 512,
        micro_batch: req.micro_batch.unwrap_or(match profile {
            Profile::LowMemory => 128,
            Profile::Performance => 512,
            _ => 256,
        }),
        threads,
        threads_batch: req.threads_batch.unwrap_or(threads),
        // Spinning gave no measurable speed (docs/benchmarks), so save the energy.
        poll: req.poll.unwrap_or(0),
        kv_type: req
            .kv_type
            .unwrap_or(if saving { KvType::Q8 } else { KvType::F16 }),
        embeddings: req.embeddings,
        max_outputs: 1 + req.speculate.unwrap_or(0).min(MAX_DRAFT),
        reserved: 0,
        process_limit: None,
    };
    session.batch = session.batch.max(session.micro_batch);

    let mut load = LoadConfig {
        gpu_layers: 0,
        load_mode: LoadMode::Mmap,
        repack: false,
        expert_store: None,
    };
    if !saving {
        load.repack = true;
        load.load_mode = LoadMode::Read;
        why.push(
            "Weights are read and repacked for faster kernels; mapping the file as well would keep two copies in RAM."
                .into(),
        );
    }

    if let Some(gpu) = gpu(sit) {
        let kv = 2 * session.kv_type.bytes(m.kv_elements(session.context));
        let need = m.weight_bytes + kv + compute_bytes(m, &session, sit.vocab);
        // Leave room for the display and for buffers the estimate does not know.
        let room = gpu.memory_free * 9 / 10;
        load.gpu_layers = req.gpu_layers.unwrap_or_else(|| {
            if gpu.shares_ram && need > sit.memory_free {
                why.push(format!(
                    "No layers on {}: it shares the RAM, which is too small for all weights.",
                    gpu.description
                ));
                0
            } else if need <= room {
                why.push(format!(
                    "All layers on {}: they fit in its memory.",
                    gpu.description
                ));
                -1
            } else {
                let per_layer = (m.weight_bytes + kv) / u64::from(m.layers.max(1));
                let rest = room.saturating_sub(compute_bytes(m, &session, sit.vocab));
                let n = (rest / per_layer.max(1)) as i32;
                why.push(format!(
                    "{n} layers on {}: the rest does not fit.",
                    gpu.description
                ));
                n
            }
        });
        if load.gpu_layers != 0 {
            load.load_mode = LoadMode::Mmap;
        }
    } else if req.gpu_layers.is_some_and(|n| n != 0) {
        why.push("No GPU backend in this build; running on the CPU.".into());
    }

    let (cache_min, cache_all) = sit.expert_cache_range;
    let can_stream = m.is_moe() && m.shards == 1 && cache_min > 0;
    let base = estimate(sit, &load, &session);
    let need = m.weight_bytes + base.kv_cache + base.compute;
    // Mapped pages can pass the limit until the OS takes them back, so only this profile may do it.
    let nearly_fits = profile == Profile::MaximumCapacity
        && req.expert_policy.is_none()
        && !req.record_trace
        && need <= sit.memory_free + sit.memory_free / NEARLY_FITS;
    let wants_stream = req.expert_cache.is_some()
        || (can_stream
            && load.gpu_layers == 0
            && !nearly_fits
            && (saving || base.total() > sit.memory_free)
            && need > sit.memory_free);
    if wants_stream && can_stream {
        let split = |s: &SessionConfig| {
            let dense = MemoryEstimate {
                weights: m.weight_bytes - m.expert_bytes - m.lookup_bytes,
                expert_cache: 0,
                compute: compute_bytes(m, s, sit.vocab),
                ..base
            };
            let room = sit.memory_free.saturating_sub(dense.total());
            (dense, req.expert_cache.unwrap_or(room).min(cache_all))
        };
        // Each micro-batch of a long prompt reads nearly all experts. A large one needs more scratch
        // memory, but the expert cache gets that back after the prompt.
        if req.micro_batch.is_none()
            && let Some(large) = [2048, 1024, 512]
                .into_iter()
                .filter(|&n| n > session.micro_batch && n <= session.context)
                .map(|micro_batch| SessionConfig {
                    micro_batch,
                    ..session.clone()
                })
                .find(|s| {
                    let (dense, budget) = split(s);
                    budget >= cache_min.max(dense.compute)
                })
        {
            session = large;
            why.push(format!(
                "Prompts are read {} tokens at a time, because each step reads nearly all experts.",
                session.micro_batch
            ));
        }
        session.batch = session.micro_batch;
        let (dense, budget) = split(&session);
        if budget < cache_min {
            return Err(Infeasible {
                needed: dense.total() + cache_min,
                available: sit.memory_free,
                hint: "Use a smaller context, a smaller quantization, or free memory.".into(),
            });
        }
        load.gpu_layers = 0;
        load.load_mode = LoadMode::Read;
        load.expert_store = Some(ExpertStoreConfig {
            budget,
            policy: req.expert_policy.unwrap_or(PolicyKind::Forecast),
            io_threads: 4,
            experts_used: m.experts_used,
            record_trace: req.record_trace,
        });
        why.push(format!(
            "Experts are streamed from storage: {} of {} MiB of expert weights fit in the cache.",
            budget / MIB,
            m.expert_bytes / MIB
        ));
        if m.lookup_bytes > 0 {
            why.push(format!(
                "The table of token embeddings stays in the file, which leaves {} MiB for experts.",
                m.lookup_bytes / MIB
            ));
        }
    } else if wants_stream {
        why.push("Expert streaming was requested, but this model does not support it.".into());
    }
    if session.max_outputs > 1 {
        if m.attention_layers < m.layers {
            session.max_outputs = 1;
            why.push("No guessing of tokens: this model cannot take back wrong guesses.".into());
        } else if load.expert_store.is_some() {
            why.push(
                "Guessing tokens with streamed experts reads more experts. It made one model faster and another slower: compare with --speculate 0."
                    .into(),
            );
        }
    }

    // On AMD's x86 processors a dense model generated 27 to 48 % faster with 16 bits; on Intel's and on
    // ARM64 it was up to 10 % slower (docs/benchmarks). So 8 bits have to be needed there: because the
    // caller wants little memory, or 16 bits do not fit, or streamed experts can use the difference.
    if sit.cpu.name.contains("AMD")
        && session.kv_type == KvType::Q8
        && req.kv_type.is_none()
        && req.profile != Profile::LowMemory
    {
        let exact = SessionConfig {
            kv_type: KvType::F16,
            ..session.clone()
        };
        if load.expert_store.is_none()
            && load.gpu_layers == 0
            && estimate(sit, &load, &exact).total() + UNCOUNTED <= sit.memory_free
        {
            session = exact;
            why.push("16-bit KV cache: there is room for it.".into());
        }
    }
    if session.kv_type == KvType::Q8 {
        why.push("8-bit KV cache: halves its size for a small numerical error.".into());
    }

    if load.load_mode == LoadMode::Mmap && load.gpu_layers == 0 {
        why.push(
            "Weights stay in the file mapping, so the OS can drop them under pressure.".into(),
        );
    }

    let memory = estimate(sit, &load, &session);
    if load.expert_store.is_some() {
        session.reserved = memory.kv_cache + memory.compute;
    }
    if memory.total() > sit.memory_free {
        let can_page = load.load_mode == LoadMode::Mmap && load.expert_store.is_none();
        let fixed = memory.kv_cache + memory.compute;
        if profile == Profile::MaximumCapacity && can_page && fixed < sit.memory_free {
            why.push(if can_stream && nearly_fits {
                "The model almost fits: letting the OS re-read a few pages is faster than streaming experts."
                    .into()
            } else {
                "The weights exceed free memory; the OS will re-read them from storage, which is slow."
                    .into()
            });
        } else {
            return Err(Infeasible {
                needed: memory.total(),
                available: sit.memory_free,
                hint: if saving {
                    "Use a smaller model or quantization, or a smaller context.".into()
                } else {
                    "Try the low-memory or maximum-capacity profile.".into()
                },
            });
        }
    }

    Ok(Plan {
        decode_limit_tok_s: sit
            .bandwidth
            .filter(|_| load.gpu_layers == 0 && m.bytes_per_token() > 0)
            .map(|b| b.peak_gb_s * 1e9 / m.bytes_per_token() as f64),
        profile,
        load,
        session,
        memory,
        reasons: why,
    })
}

/// How well a model suits a device before it is downloaded.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Compatibility {
    /// Fits with room to spare.
    Good,
    /// Fits only with a memory-saving configuration.
    Tight,
    /// Runs by streaming experts from storage.
    Streaming,
    Incompatible,
}

/// Classify by planning with and without memory-saving measures.
pub fn compatibility(sit: &Situation) -> Compatibility {
    let with = |profile| {
        plan(
            &Request {
                profile,
                ..Request::default()
            },
            sit,
        )
    };
    if with(Profile::Performance).is_ok_and(|p| {
        p.load.expert_store.is_none() && p.memory.total() <= sit.memory_free / 10 * 8
    }) {
        return Compatibility::Good;
    }
    match with(Profile::LowMemory) {
        Ok(p) if p.load.expert_store.is_none() => Compatibility::Tight,
        Ok(_) => Compatibility::Streaming,
        Err(_) => Compatibility::Incompatible,
    }
}

/// Threads to use at a thermal state, given the planned number. Lowering the load early keeps the
/// clock from being throttled hard later.
pub fn thermal_threads(planned: u32, state: ThermalState) -> u32 {
    match state {
        ThermalState::Unknown | ThermalState::Nominal | ThermalState::Fair => planned,
        ThermalState::Serious => planned.div_ceil(2),
        ThermalState::Critical => 1,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lithium_backend::DeviceKind;
    use lithium_hardware::{BatteryState, CoreCluster};

    fn cpu() -> CpuInfo {
        CpuInfo {
            name: "test".into(),
            physical: 8,
            logical: 8,
            clusters: [(4, 3000), (4, 1800)]
                .map(|(cores, max_mhz)| CoreCluster { cores, max_mhz })
                .to_vec(),
            features: vec![],
        }
    }

    fn model(moe: bool) -> ModelSummary {
        ModelSummary {
            architecture: "test".into(),
            weight_bytes: 4000 * MIB,
            expert_bytes: if moe { 3600 * MIB } else { 0 },
            layers: 16,
            attention_layers: 16,
            embedding: 2048,
            heads: 16,
            heads_kv: 16,
            head_dim: 128,
            context_train: 8192,
            experts: if moe { 64 } else { 0 },
            experts_used: if moe { 8 } else { 0 },
            shards: 1,
            ..Default::default()
        }
    }

    fn sit<'a>(cpu: &'a CpuInfo, model: &'a ModelSummary, free_mib: u64) -> Situation<'a> {
        Situation {
            cpu,
            bandwidth: Some(MemoryBandwidth {
                single_thread_gb_s: 10.0,
                peak_gb_s: 40.0,
                saturating_threads: 3,
            }),
            devices: &[],
            memory_free: free_mib * MIB,
            power: PowerState::default(),
            model,
            vocab: 50_000,
            expert_cache_range: if model.is_moe() {
                (230 * MIB, 3700 * MIB)
            } else {
                (0, 0)
            },
        }
    }

    fn with(profile: Profile) -> Request {
        Request {
            profile,
            ..Default::default()
        }
    }

    #[test]
    fn auto_follows_the_situation() {
        let (c, dense, moe) = (cpu(), model(false), model(true));
        let auto = |s: &Situation| plan(&Request::default(), s).unwrap().profile;
        assert_eq!(auto(&sit(&c, &dense, 16_000)), Profile::Performance);
        let mut s = sit(&c, &dense, 16_000);
        s.power.battery = Some(BatteryState {
            percent: Some(80),
            charging: false,
        });
        assert_eq!(auto(&s), Profile::Balanced);
        s.power.thermal = ThermalState::Serious;
        assert_eq!(auto(&s), Profile::BatterySaver);
        let p = plan(&Request::default(), &sit(&c, &moe, 2_000)).unwrap();
        assert_eq!(p.profile, Profile::MaximumCapacity);
        assert!(p.load.expert_store.is_some());
    }

    #[test]
    fn a_plan_never_exceeds_free_memory() {
        let c = cpu();
        for m in [model(false), model(true)] {
            for free in (200..12_000).step_by(150) {
                for (_, profile) in Profile::ALL {
                    let s = sit(&c, &m, free);
                    match plan(&with(profile), &s) {
                        Ok(p) if p.reasons.iter().any(|r| r.contains("re-read")) => {}
                        Ok(p) => assert!(p.memory.total() <= s.memory_free, "{free} {profile:?}"),
                        Err(e) => assert!(e.needed > e.available),
                    }
                }
            }
        }
    }

    #[test]
    fn a_model_that_almost_fits_is_mapped() {
        let (c, m) = (cpu(), model(true));
        let roomy = plan(&with(Profile::MaximumCapacity), &sit(&c, &m, 16_000)).unwrap();
        let need = roomy.memory.total() / MIB;
        let streams = |req: &Request, free| {
            let p = plan(req, &sit(&c, &m, free)).unwrap();
            p.load.expert_store.is_some()
        };
        let most = with(Profile::MaximumCapacity);
        assert!(!streams(&most, need + 1));
        assert!(!streams(&most, need * 100 / 104));
        assert!(streams(&most, need * 100 / 108));
        // Whoever asks for little memory or for a policy gets the cache, which keeps to the limit.
        assert!(streams(&with(Profile::LowMemory), need * 100 / 104));
        let policy = Request {
            expert_policy: Some(PolicyKind::Lru),
            ..most
        };
        assert!(streams(&policy, need * 100 / 104));
    }

    #[test]
    fn amd_gets_a_16_bit_kv_cache_when_it_fits() {
        let (mut c, dense, moe) = (cpu(), model(false), model(true));
        let other = c.clone();
        c.name = "AMD EPYC 7763 64-Core Processor".into();
        let kv = |req: &Request, m, free| {
            let p = plan(req, &sit(&c, m, free)).unwrap();
            (p.session.kv_type, p.memory.total() / MIB)
        };
        let auto = Request::default();
        // Every limit at which the automatic choice is to save memory.
        let tight: Vec<_> = (4000..6000)
            .filter(|&free| {
                plan(&auto, &sit(&c, &dense, free)).is_ok_and(|p| p.profile == Profile::LowMemory)
            })
            .map(|free| (free, kv(&auto, &dense, free)))
            .collect();
        assert_eq!(tight[0].1.0, KvType::Q8);
        let (most, (roomy, _)) = *tight.last().unwrap();
        assert_eq!(roomy, KvType::F16);
        // Other processors are not faster with 16 bits.
        let p = plan(&auto, &sit(&other, &dense, most)).unwrap();
        assert_eq!(p.session.kv_type, KvType::Q8);
        assert!(tight.is_sorted_by_key(|(_, (kv_type, _))| *kv_type == KvType::F16));
        for (free, (kv_type, total)) in tight {
            assert!(kv_type == KvType::Q8 || total + 64 <= free, "{free}");
        }
        // Whoever asks for little memory or for 8 bits gets it, and streamed experts use the difference.
        let q8 = Request {
            kv_type: Some(KvType::Q8),
            ..Default::default()
        };
        for (req, m, free) in [
            (&with(Profile::LowMemory), &dense, 16_000),
            (&q8, &dense, 16_000),
            (&auto, &moe, 2_000),
        ] {
            assert_eq!(kv(req, m, free).0, KvType::Q8);
        }
    }

    #[test]
    fn auto_loads_whatever_a_saving_profile_loads() {
        let c = cpu();
        let hot = PowerState {
            thermal: ThermalState::Serious,
            ..Default::default()
        };
        for (moe, saving) in [
            (false, Profile::LowMemory),
            (true, Profile::MaximumCapacity),
        ] {
            let m = model(moe);
            for context in [None, Some(8192)] {
                for power in [PowerState::default(), hot] {
                    let fits = |profile, free| {
                        let req = Request {
                            context,
                            ..with(profile)
                        };
                        let mut s = sit(&c, &m, free);
                        s.power = power;
                        let p = plan(&req, &s);
                        if let Ok(p) = &p
                            && p.profile != Profile::MaximumCapacity
                        {
                            assert!(p.memory.total() <= free * MIB, "{free}");
                        }
                        p.is_ok()
                    };
                    for free in (500..10_000).step_by(10) {
                        assert_eq!(fits(Profile::Auto, free), fits(saving, free), "{free}");
                    }
                    assert!(fits(Profile::Auto, 9990));
                }
            }
        }
        // Whoever asks for a fast profile is told that it does not fit.
        let dense = model(false);
        let tight = (4000..10_000).step_by(10).find(|&free| {
            let s = sit(&c, &dense, free);
            plan(&with(Profile::Performance), &s).is_err() && plan(&Request::default(), &s).is_ok()
        });
        assert!(tight.is_some());
    }

    #[test]
    fn slow_cores_are_left_out_and_battery_saver_uses_fewer() {
        let (c, m) = (cpu(), model(false));
        let s = sit(&c, &m, 16_000);
        let threads = |p| plan(&with(p), &s).unwrap().session.threads;
        assert_eq!(threads(Profile::Performance), 4);
        assert_eq!(threads(Profile::BatterySaver), 2);
    }

    /// Streamed prompts are read in large steps, as long as the scratch memory leaves enough for experts.
    #[test]
    fn streamed_prompts_take_large_steps() {
        let (c, m) = (cpu(), model(true));
        let step = |cache: u64, context: u32, micro_batch: Option<u32>| {
            let req = Request {
                expert_cache: Some(cache * MIB),
                context: Some(context),
                micro_batch,
                ..with(Profile::MaximumCapacity)
            };
            let s = plan(&req, &sit(&c, &m, 16_000)).unwrap().session;
            assert_eq!(s.batch, s.micro_batch);
            s.micro_batch
        };
        let sizes = [250, 600, 4000].map(|cache| step(cache, 4096, None));
        assert!(sizes.is_sorted() && sizes[0] < sizes[2], "{sizes:?}");
        assert_eq!(sizes[2], 2048);
        assert_eq!(step(4000, 1024, None), 1024);
        assert_eq!(step(4000, 4096, Some(300)), 300);
    }

    #[test]
    fn explicit_requests_win() {
        let (c, m) = (cpu(), model(true));
        let req = Request {
            context: Some(1024),
            threads: Some(7),
            expert_cache: Some(500 * MIB),
            ..with(Profile::Performance)
        };
        let p = plan(&req, &sit(&c, &m, 16_000)).unwrap();
        assert_eq!((p.session.context, p.session.threads), (1024, 7));
        assert_eq!(p.load.expert_store.unwrap().budget, 500 * MIB);
    }

    #[test]
    fn compatibility_classes() {
        let (c, dense, moe) = (cpu(), model(false), model(true));
        let at = |m, free| compatibility(&sit(&c, m, free));
        assert_eq!(at(&dense, 16_000), Compatibility::Good);
        assert_eq!(at(&dense, 4_600), Compatibility::Tight);
        assert_eq!(at(&dense, 3_000), Compatibility::Incompatible);
        assert_eq!(at(&moe, 2_000), Compatibility::Streaming);
        assert_eq!(at(&moe, 500), Compatibility::Incompatible);
    }

    #[test]
    fn a_gpu_saves_ram_only_if_it_has_its_own() {
        let (c, dense, moe) = (cpu(), model(false), model(true));
        let gpu = |shares_ram| {
            [ComputeDevice {
                name: "GPU0".into(),
                description: "test GPU".into(),
                kind: DeviceKind::Gpu,
                memory_free: 12_000 * MIB,
                memory_total: 12_000 * MIB,
                shares_ram,
            }]
        };
        let (own, shared) = (gpu(false), gpu(true));
        let at = |m, devices, free| {
            let s = Situation {
                devices,
                ..sit(&c, m, free)
            };
            plan(&Request::default(), &s)
        };
        let p = at(&dense, &own[..], 1_000).unwrap();
        assert_eq!((p.load.gpu_layers, p.memory.weights), (-1, 0));
        let p = at(&dense, &shared[..], 16_000).unwrap();
        assert_eq!((p.load.gpu_layers, p.memory.weights), (-1, 4000 * MIB));
        assert!(p.memory.kv_cache > 0);
        assert!(at(&dense, &shared[..], 1_000).is_err());
        let p = at(&moe, &shared[..], 2_000).unwrap();
        assert_eq!(p.load.gpu_layers, 0);
        assert!(p.load.expert_store.is_some());
    }

    #[test]
    fn hybrid_models_do_not_draft() {
        let c = cpu();
        let mut m = model(false);
        let req = Request {
            speculate: Some(4),
            ..Default::default()
        };
        assert_eq!(
            plan(&req, &sit(&c, &m, 16_000))
                .unwrap()
                .session
                .max_outputs,
            5
        );
        m.attention_layers = 4;
        assert_eq!(
            plan(&req, &sit(&c, &m, 16_000))
                .unwrap()
                .session
                .max_outputs,
            1
        );
    }

    #[test]
    fn heat_reduces_threads() {
        assert_eq!(thermal_threads(6, ThermalState::Fair), 6);
        assert_eq!(thermal_threads(5, ThermalState::Serious), 3);
        assert_eq!(thermal_threads(6, ThermalState::Critical), 1);
    }
}
