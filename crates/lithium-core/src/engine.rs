use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use lithium_backend::{Backend, CancelToken, Capabilities, Model as BackendModel};
use lithium_hardware::{HardwareInfo, HardwareProfile, memory_now, power_state};
use lithium_llama::LlamaBackend;
use lithium_memory::{
    BudgetSnapshot, MemoryBudget, MemoryKind, PressureLevel, Reservation, format_bytes,
};
use lithium_moe::ExpertStore;
use lithium_planner::{Compatibility, Plan, Request, Situation, compatibility, plan};
use lithium_registry::Registry;
use lithium_storage::{Gguf, Value};
use serde::Serialize;

use crate::saved::{self, Key};
use crate::session::Session;
use crate::{Error, Result};
use sha2::{Digest, Sha256};

#[derive(Clone, Debug)]
pub struct EngineConfig {
    /// Directory for models and the hardware profile.
    pub home: PathBuf,
    /// Most memory that all loaded models may use together. None: what is available at startup,
    /// minus a reserve for the rest of the system.
    pub memory_limit: Option<u64>,
}

impl Default for EngineConfig {
    /// `$LITHIUM_HOME`, or `.lithium` in the user's home directory.
    fn default() -> Self {
        let home = std::env::var_os("LITHIUM_HOME").map_or_else(
            || {
                let base = std::env::home_dir().unwrap_or_else(|| PathBuf::from("."));
                base.join(".lithium")
            },
            PathBuf::from,
        );
        Self {
            home,
            memory_limit: None,
        }
    }
}

/// Entry point of Lithium. Thread-safe; share it with an `Arc` or a reference.
pub struct Engine {
    config: EngineConfig,
    info: HardwareInfo,
    profile: Mutex<Option<HardwareProfile>>,
    backend: LlamaBackend,
    registry: Registry,
    budget: MemoryBudget,
    /// The limit that somebody chose, plus what the program used before the engine.
    process_limit: Option<u64>,
    models: Mutex<Vec<Arc<LoadedModel>>>,
    clock: Arc<AtomicU64>,
}

/// A model in memory. It is unloaded when the engine and all sessions have let go of it.
pub struct LoadedModel {
    id: String,
    path: PathBuf,
    backend: String,
    plan: Plan,
    inner: Arc<dyn BackendModel>,
    budget: MemoryBudget,
    priority: i32,
    running: AtomicU32,
    last_used: AtomicU64,
    clock: Arc<AtomicU64>,
    // Declared after `inner`: the budget is returned once the memory is really free.
    _weights: Vec<Reservation>,
}

#[derive(Clone, Debug, Serialize)]
pub struct ModelStatus {
    pub id: String,
    pub priority: i32,
    pub busy: bool,
    /// Handles held outside the engine: sessions and `Arc`s kept by the application.
    pub references: usize,
    pub weight_bytes: u64,
    pub expert_cache_bytes: u64,
}

/// Marks a model as in use while a generation runs.
pub(crate) struct Busy<'a>(&'a LoadedModel);

impl Drop for Busy<'_> {
    fn drop(&mut self) {
        self.0.running.fetch_sub(1, Ordering::AcqRel);
        self.0.touch();
    }
}

impl LoadedModel {
    pub fn id(&self) -> &str {
        &self.id
    }
    pub fn plan(&self) -> &Plan {
        &self.plan
    }
    pub fn backend(&self) -> &Arc<dyn BackendModel> {
        &self.inner
    }

    fn touch(&self) {
        let now = self.clock.fetch_add(1, Ordering::Relaxed);
        self.last_used.store(now, Ordering::Relaxed);
    }

    /// Identifies what a saved state depends on.
    pub(crate) fn key(&self) -> Result<Key> {
        Ok(Key {
            model: saved::fingerprint(&self.path)?,
            backend: self.backend.clone(),
            kv_type: self.plan.session.kv_type,
        })
    }

    /// A short name for everything a saved session depends on: model file, backend and type of the KV
    /// cache. A session can only be restored if this did not change.
    pub fn state_key(&self) -> Result<String> {
        let k = self.key()?;
        let text = format!("{} {} {:?}", k.model, k.backend, k.kv_type);
        Ok(format!("{:x}", Sha256::digest(text))[..16].into())
    }

    pub(crate) fn busy(&self) -> Busy<'_> {
        self.running.fetch_add(1, Ordering::AcqRel);
        self.touch();
        Busy(self)
    }

    /// Start a new conversation. The KV cache and scratch buffers are charged to the budget.
    pub fn session(self: &Arc<Self>) -> Result<Session> {
        let est = &self.plan.memory;
        let label = |what: &str| format!("{} {what}", self.id);
        // Reserve before allocating, so that a session that does not fit is never created.
        let kv = self
            .budget
            .reserve(MemoryKind::KvCache, label("KV cache"), est.kv_cache)?;
        let compute = self
            .budget
            .reserve(MemoryKind::Compute, label("compute"), est.compute)?;
        let cancel = CancelToken::default();
        let inner = self
            .inner
            .clone()
            .new_session(&self.plan.session, cancel.clone())?;
        // Replace the estimate by what was really allocated.
        let actual = inner.memory();
        drop((kv, compute));
        let mut reservations = vec![
            self.budget
                .reserve(MemoryKind::KvCache, label("KV cache"), actual.host_kv)?,
            self.budget
                .reserve(MemoryKind::Compute, label("compute"), actual.host_compute)?,
        ];
        // The expert cache takes what the session was granted and does not need.
        let rest =
            (self.plan.session.reserved).saturating_sub(actual.host_kv + actual.host_compute);
        if rest > 0 {
            reservations.push(self.budget.reserve(
                MemoryKind::ExpertCache,
                label("expert cache"),
                rest,
            )?);
        }
        self.touch();
        Ok(Session::new(inner, self.clone(), cancel, reservations))
    }
}

/// Memory left to the rest of the system: 10 % of RAM, between 256 MiB and 1 GiB.
fn system_reserve(total: u64) -> u64 {
    (total / 10).clamp(256 << 20, 1 << 30)
}

impl Engine {
    pub fn new(config: EngineConfig) -> Result<Self> {
        let info = HardwareInfo::detect();
        if let Some(reason) = info.unsupported_reason() {
            return Err(Error::UnsupportedDevice(reason));
        }
        let mem = memory_now();
        let limit = config.memory_limit.unwrap_or_else(|| {
            mem.available
                .saturating_sub(system_reserve(mem.total).min(mem.available / 4))
        });
        tracing::debug!(limit, "memory budget");
        let profile = HardwareProfile::load(&config.home.join("hardware.json")).unwrap_or(None);
        Ok(Self {
            registry: Registry::new(&config.home),
            info,
            profile: Mutex::new(profile),
            backend: LlamaBackend::new(),
            budget: MemoryBudget::new(limit),
            process_limit: config
                .memory_limit
                .map(|l| l + lithium_memory::unreclaimable().unwrap_or(0)),
            models: Mutex::new(Vec::new()),
            clock: Arc::new(AtomicU64::new(1)),
            config,
        })
    }

    pub fn config(&self) -> &EngineConfig {
        &self.config
    }
    pub fn hardware(&self) -> &HardwareInfo {
        &self.info
    }
    pub fn capabilities(&self) -> Capabilities {
        self.backend.capabilities()
    }
    pub fn devices(&self) -> Vec<lithium_backend::ComputeDevice> {
        self.backend.devices()
    }
    pub fn registry(&self) -> &Registry {
        &self.registry
    }
    pub fn budget(&self) -> BudgetSnapshot {
        self.budget.snapshot()
    }

    /// The stored hardware profile, if the device has been benchmarked.
    pub fn profile(&self) -> Option<HardwareProfile> {
        self.profile
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// Benchmark the device (a few seconds) and store the result.
    pub fn benchmark_device(&self) -> Result<HardwareProfile> {
        let p = HardwareProfile::measure();
        p.save(&self.config.home.join("hardware.json"))?;
        *self.profile.lock().unwrap_or_else(PoisonError::into_inner) = Some(p.clone());
        Ok(p)
    }

    fn models(&self) -> MutexGuard<'_, Vec<Arc<LoadedModel>>> {
        self.models.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn with_situation<T>(&self, gguf: &Gguf, free: u64, f: impl FnOnce(&Situation) -> T) -> T {
        let experts = gguf.expert_tensors();
        let vocab = match gguf.metadata.get("tokenizer.ggml.tokens") {
            Some(Value::Array { len, .. }) => *len as u32,
            _ => 0,
        };
        f(&Situation {
            cpu: &self.info.cpu,
            bandwidth: self.profile().map(|p| p.memory),
            devices: &self.devices(),
            memory_free: free,
            power: power_state(),
            model: &gguf.summary(),
            vocab,
            expert_cache_range: (
                ExpertStore::minimum_budget(&experts),
                ExpertStore::full_budget(&experts),
            ),
        })
    }

    /// Plan a model without loading it.
    pub fn plan(&self, gguf: &Gguf, req: &Request) -> Result<Plan> {
        let free = self.budget.snapshot().available();
        Ok(self.with_situation(gguf, free, |s| plan(req, s))?)
    }

    /// How well a model would run here if nothing else were loaded.
    pub fn compatibility(&self, gguf: &Gguf) -> Compatibility {
        self.with_situation(gguf, self.budget.snapshot().limit, compatibility)
    }

    /// Load a model given by file path or installed id, at priority 0.
    pub fn load(&self, reference: &str, req: &Request) -> Result<Arc<LoadedModel>> {
        self.load_with(reference, req, 0, &mut |_| true)
    }

    /// Load a model, or return it if it is loaded already. When the budget does not suffice, idle
    /// models of the same or a lower priority are unloaded, least recently used first.
    pub fn load_with(
        &self,
        reference: &str,
        req: &Request,
        priority: i32,
        progress: &mut dyn FnMut(f32) -> bool,
    ) -> Result<Arc<LoadedModel>> {
        // Held during the load, so two callers cannot load the same model twice.
        let mut models = self.models();
        if let Some(m) = models.iter().find(|m| m.id == reference) {
            m.touch();
            return Ok(m.clone());
        }
        let path = self.registry.locate(reference)?;
        let gguf = Gguf::open(&path)?;
        let mut plan = loop {
            let snap = self.budget.snapshot();
            let attempt = self.with_situation(&gguf, snap.available(), |s| plan(req, s));
            // Prefer unloading an idle model over squeezing the new one into a worse plan.
            let ideal = self.with_situation(&gguf, snap.limit, |s| plan(req, s));
            let squeezed = match (&attempt, &ideal) {
                (Err(_), _) => true,
                (Ok(a), Ok(i)) => a.load != i.load,
                (Ok(_), Err(_)) => false,
            };
            if squeezed && Self::evict_idle(&mut models, priority) {
                continue;
            }
            break attempt?;
        };
        for r in &plan.reasons {
            tracing::info!("{r}");
        }

        // Weights may be larger than the memory if they are mapped: the OS drops pages and reads them
        // again. A session cannot do that, so its part stays free.
        let session = plan.memory.kv_cache + plan.memory.compute;
        let room = (self.budget.snapshot().available()).saturating_sub(session);
        let mut weights = vec![self.budget.reserve(
            MemoryKind::Weights,
            format!("{reference} weights"),
            plan.memory.weights.min(room),
        )?];
        if plan.memory.expert_cache > 0 {
            weights.push(self.budget.reserve(
                MemoryKind::ExpertCache,
                format!("{reference} expert cache"),
                plan.memory.expert_cache,
            )?);
        }
        let inner = self.backend.load(&path, &plan.load, progress)?;
        plan.session.process_limit = self.process_limit;
        let model = Arc::new(LoadedModel {
            id: reference.to_owned(),
            path,
            backend: self.backend.capabilities().version,
            plan,
            inner,
            budget: self.budget.clone(),
            priority,
            running: AtomicU32::new(0),
            last_used: AtomicU64::new(0),
            clock: self.clock.clone(),
            _weights: weights,
        });
        model.touch();
        models.push(model.clone());
        Ok(model)
    }

    /// Drop the least recently used model that nobody else holds.
    fn evict_idle(models: &mut Vec<Arc<LoadedModel>>, max_priority: i32) -> bool {
        let victim = models
            .iter()
            .enumerate()
            .filter(|(_, m)| Arc::strong_count(m) == 1 && m.priority <= max_priority)
            .min_by_key(|(_, m)| (m.priority, m.last_used.load(Ordering::Relaxed)))
            .map(|(i, _)| i);
        let Some(i) = victim else { return false };
        let m = models.remove(i);
        tracing::info!(model = m.id, "unloading idle model");
        true
    }

    /// Release the engine's hold on a model. Memory is freed when its last session ends.
    pub fn unload(&self, id: &str) -> bool {
        let mut models = self.models();
        let before = models.len();
        models.retain(|m| m.id != id);
        models.len() != before
    }

    pub fn loaded(&self) -> Vec<ModelStatus> {
        self.models()
            .iter()
            .map(|m| ModelStatus {
                id: m.id.clone(),
                priority: m.priority,
                busy: m.running.load(Ordering::Acquire) > 0,
                references: Arc::strong_count(m) - 1,
                weight_bytes: m.plan.memory.weights,
                expert_cache_bytes: m.inner.moe_stats().map_or(0, |s| s.resident_bytes),
            })
            .collect()
    }

    /// React to memory pressure: unload idle models, and at critical pressure also halve the
    /// expert caches. Applications call this from the OS callback (`onTrimMemory`,
    /// `didReceiveMemoryWarning`).
    pub fn relieve_pressure(&self, level: PressureLevel) {
        if level == PressureLevel::Normal {
            return;
        }
        let mut models = self.models();
        while Self::evict_idle(&mut models, i32::MAX) {}
        if level == PressureLevel::Critical {
            for m in models.iter() {
                if let Some(s) = m.inner.moe_stats()
                    && let Ok(now) = m.inner.resize_expert_cache(s.budget_bytes / 2)
                {
                    tracing::warn!("expert cache of {} reduced to {}", m.id, format_bytes(now));
                }
            }
        }
    }

    pub fn pressure(&self) -> PressureLevel {
        PressureLevel::from_system(&memory_now())
    }
}
