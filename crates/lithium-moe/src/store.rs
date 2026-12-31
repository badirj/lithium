use std::collections::{HashMap, HashSet};
use std::io;
use std::path::Path;
use std::sync::mpsc::{Receiver, channel};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use lithium_storage::{DirectFile, ExpertTensor, ReadPool};
use serde::{Deserialize, Serialize};

use crate::arena::{Arena, PAGE};
use crate::policy::{ExpertKey, Policy, PolicyKind};
use crate::sim::{Trace, Visit};

/// Longest single read. Longer runs are split so that they use several I/O threads.
const MAX_READ: usize = 1 << 20;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ExpertStoreConfig {
    /// Upper bound for expert weights in RAM, in bytes.
    pub budget: u64,
    pub policy: PolicyKind,
    pub io_threads: usize,
    /// Experts that each token uses in a layer.
    pub experts_used: u32,
    /// Record routing decisions for offline analysis.
    pub record_trace: bool,
}

#[derive(Debug, thiserror::Error)]
pub enum ExpertStoreError {
    #[error("the model has no expert tensors that can be cached")]
    NoExperts,
    #[error("expert cache of {budget} bytes is too small: one layer needs up to {minimum} bytes")]
    BudgetTooSmall { budget: u64, minimum: u64 },
    #[error("router selected expert {expert} in layer {layer}, which does not exist")]
    BadExpert { layer: i32, expert: i32 },
    #[error("the model file ends before its last expert; was it replaced?")]
    Truncated,
    #[error("expert I/O failed: {0}")]
    Io(#[from] io::Error),
}

/// Counters since the model was loaded.
#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct MoeStats {
    /// Distinct experts requested, summed over layer visits.
    pub lookups: u64,
    pub hits: u64,
    pub evictions: u64,
    pub bytes_read: u64,
    pub reads: u64,
    /// Time inference waited for storage.
    pub io_wait_ns: u64,
    /// Time spent on deciding what to evict.
    pub policy_ns: u64,
    pub resident_bytes: u64,
    pub peak_resident_bytes: u64,
    pub budget_bytes: u64,
}

impl MoeStats {
    pub fn hit_rate(&self) -> f64 {
        self.hits as f64 / self.lookups.max(1) as f64
    }
    /// Counters accumulated since `earlier`; gauges keep their current value.
    pub fn since(&self, earlier: &Self) -> Self {
        Self {
            lookups: self.lookups - earlier.lookups,
            hits: self.hits - earlier.hits,
            evictions: self.evictions - earlier.evictions,
            bytes_read: self.bytes_read - earlier.bytes_read,
            reads: self.reads - earlier.reads,
            io_wait_ns: self.io_wait_ns - earlier.io_wait_ns,
            policy_ns: self.policy_ns - earlier.policy_ns,
            ..*self
        }
    }
}

struct Slab {
    info: ExpertTensor,
    arena: Arena,
    /// Offset of the first expert in the arena. Equal to the file offset modulo the page size, so
    /// whole pages can be read from the file straight into place.
    shift: usize,
}

impl Slab {
    fn new(info: ExpertTensor) -> io::Result<Self> {
        let shift = (info.offset % PAGE as u64) as usize;
        let len = info.stride as usize * info.experts as usize;
        Ok(Self {
            arena: Arena::reserve(shift + len)?,
            shift,
            info,
        })
    }
    fn address(&self) -> *mut u8 {
        // SAFETY: shift lies inside the reserved range.
        unsafe { self.arena.base().add(self.shift) }
    }
    fn start(&self, expert: u16) -> usize {
        self.shift + usize::from(expert) * self.info.stride as usize
    }
    /// Page-aligned arena range that covers the expert.
    fn pages(&self, expert: u16) -> (usize, usize) {
        let s = self.start(expert);
        let e = s + self.info.stride as usize;
        (s - s % PAGE, e.next_multiple_of(PAGE))
    }
    fn file_offset(&self, arena_offset: usize) -> u64 {
        self.info.offset - self.shift as u64 + arena_offset as u64
    }
}

/// Reads into one slab.
struct Part {
    slab: usize,
    reads: usize,
    done: Receiver<io::Result<()>>,
}

impl Part {
    /// Wait for all reads, also after one has failed: none may write any more afterwards.
    fn finish(self) -> io::Result<()> {
        let mut result = Ok(());
        for _ in 0..self.reads {
            let read = self.done.recv();
            result = result.and(read.unwrap_or_else(|_| Err(io::Error::other("a read was lost"))));
        }
        result
    }
}

/// Experts of one layer that count as resident while they are still being read.
struct Loading {
    layer: u16,
    experts: Vec<u16>,
    parts: Vec<Part>,
    failed: bool,
}

struct State {
    policy: Policy,
    resident: HashSet<ExpertKey>,
    loading: Option<Loading>,
    /// Slabs of each layer in the order in which the graph uses them, as far as seen.
    order: HashMap<u16, Vec<usize>>,
    layer_use: HashMap<u16, u64>,
    stats: MoeStats,
    trace: Trace,
    /// The budget is what the store owns plus what it was lent. The former can be negative after
    /// `set_budget` was called during a loan.
    own: i64,
    loan: u64,
    watch: Option<Watch>,
}

/// Compares the real use of the process with a limit. Estimates of everything beside the experts
/// miss more with larger models: with Qwen3.6 35B in 5000 MiB, Linux ended the process.
struct Watch {
    limit: u64,
    /// Memory of the process that the system cannot take back, if it tells.
    used: fn() -> Option<u64>,
    last: Option<Instant>,
}

impl Watch {
    /// Reading the number takes some 10 microseconds, a layer of a small model not much longer.
    const PAUSE: Duration = Duration::from_millis(10);

    /// Left free below the limit for what the number does not contain: structures of the system for
    /// the process (17 MiB with Qwen3.6 35B on Linux) and the pages of the program's code.
    fn margin(&self) -> u64 {
        (32 << 20) + self.limit / 128
    }

    /// How many bytes the process would have too much if the cache filled the rest of its budget.
    fn excess(&mut self, room: u64) -> u64 {
        if self.last.is_some_and(|t| t.elapsed() < Self::PAUSE) {
            return 0;
        }
        self.last = Some(Instant::now());
        (self.used)().map_or(0, |used| {
            (used + room + self.margin()).saturating_sub(self.limit)
        })
    }
}

/// Physical memory for the experts of one model, bounded by a budget. See the crate docs.
///
/// Exactly one graph evaluation may use the store at a time: a second one could evict experts that
/// the first is reading. The llama.cpp backend enforces this by allowing a single session.
pub struct ExpertStore {
    file: Arc<DirectFile>,
    pool: ReadPool,
    layers: HashMap<u16, Vec<Slab>>,
    /// Layer and position of the slab whose first expert is at this address.
    addresses: HashMap<usize, (u16, usize)>,
    /// Upper bound of the memory one expert takes, per layer. Pages shared by two neighbours are
    /// counted twice, so real use stays at or below the budget.
    cost: HashMap<u16, u64>,
    minimum: u64,
    config: ExpertStoreConfig,
    state: Mutex<State>,
}

/// A page-aligned arena range that a pool thread fills.
struct Target(*mut u8, usize);
// SAFETY: targets of one batch never overlap, and nobody reads them before `wait_for` or `finish`.
unsafe impl Send for Target {}

impl ExpertStore {
    pub fn new(
        path: &Path,
        tensors: Vec<ExpertTensor>,
        config: ExpertStoreConfig,
    ) -> Result<Self, ExpertStoreError> {
        let file = Arc::new(DirectFile::open(path)?);
        let mut layers: HashMap<u16, Vec<Slab>> = HashMap::new();
        for t in tensors {
            if t.offset + t.stride * u64::from(t.experts) > file.len() {
                return Err(ExpertStoreError::Truncated);
            }
            let layer = u16::try_from(t.layer).map_err(|_| ExpertStoreError::NoExperts)?;
            if t.experts > u32::from(u16::MAX) {
                return Err(ExpertStoreError::NoExperts);
            }
            layers.entry(layer).or_default().push(Slab::new(t)?);
        }
        if layers.is_empty() {
            return Err(ExpertStoreError::NoExperts);
        }
        let cost: HashMap<u16, u64> = layers
            .iter()
            .map(|(&l, slabs)| (l, slabs.iter().map(|s| cost_bound(&s.info)).sum()))
            .collect();
        let minimum = layers
            .iter()
            .map(|(l, s)| cost[l] * u64::from(s[0].info.experts))
            .max()
            .unwrap_or(0);
        if config.budget < minimum {
            return Err(ExpertStoreError::BudgetTooSmall {
                budget: config.budget,
                minimum,
            });
        }
        let mut shape: Vec<(u16, usize)> = layers
            .iter()
            .map(|(&l, slabs)| (l, slabs[0].info.experts as usize))
            .collect();
        shape.sort_unstable();
        let addresses = layers
            .iter()
            .flat_map(|(&l, slabs)| {
                let slabs = slabs.iter().enumerate();
                slabs.map(move |(i, s)| (s.address() as usize, (l, i)))
            })
            .collect();
        Ok(Self {
            file,
            pool: ReadPool::new(config.io_threads),
            state: Mutex::new(State {
                policy: Policy::new(config.policy, &shape),
                resident: HashSet::new(),
                loading: None,
                order: HashMap::new(),
                layer_use: HashMap::new(),
                stats: MoeStats {
                    budget_bytes: config.budget,
                    ..Default::default()
                },
                trace: Trace::default(),
                own: config.budget as i64,
                loan: 0,
                watch: None,
            }),
            layers,
            addresses,
            cost,
            minimum,
            config,
        })
    }

    /// Smallest budget that [`Self::new`] accepts: a long prompt may use every expert of a layer.
    pub fn minimum_budget(tensors: &[ExpertTensor]) -> u64 {
        let mut per_layer: HashMap<u32, u64> = HashMap::new();
        for t in tensors {
            *per_layer.entry(t.layer).or_default() += cost_bound(t) * u64::from(t.experts);
        }
        per_layer.into_values().max().unwrap_or(0)
    }

    /// Budget that keeps every expert resident.
    pub fn full_budget(tensors: &[ExpertTensor]) -> u64 {
        tensors
            .iter()
            .map(|t| cost_bound(t) * u64::from(t.experts))
            .sum()
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Change the budget and return the value in effect, which is at least the size of one layer.
    /// Later changes of the loan (see [`Self::lend`]) are added to it.
    ///
    /// Safe to call while an evaluation runs: a smaller budget is applied at the next routing step,
    /// the only moment at which no expert memory is being read.
    pub fn set_budget(&self, budget: u64) -> Result<u64, ExpertStoreError> {
        let s = &mut *self.lock();
        s.own = budget as i64 - s.loan as i64;
        Ok(self.apply_budget(s))
    }

    /// Keep the whole process below `limit`: from now on, the cache gives up memory if `used`, which
    /// returns what the process holds, shows that the budget is too large. It never gets it back.
    pub fn watch(&self, limit: Option<u64>, used: fn() -> Option<u64>) {
        self.lock().watch = limit.map(|limit| Watch {
            limit,
            used,
            last: None,
        });
    }

    /// Between two layers no read is running, so all resident experts are in memory.
    fn stay_below_limit(&self, s: &mut State) {
        let room = (s.stats.budget_bytes).saturating_sub(s.stats.resident_bytes);
        let excess = s.watch.as_mut().map_or(0, |w| w.excess(room));
        if excess > 0 {
            s.own -= excess as i64;
            let budget = self.apply_budget(s);
            tracing::debug!(
                excess_mib = excess >> 20,
                budget_mib = budget >> 20,
                "the expert cache gives memory up"
            );
        }
    }

    /// Add memory to the budget that its owner does not need for now. Replaces the previous loan. When
    /// this returns, the cache has given back what exceeds the new budget.
    ///
    /// Must not be called while an evaluation runs, because it can evict experts in use.
    pub fn lend(&self, loan: u64) -> Result<(), ExpertStoreError> {
        let s = &mut *self.lock();
        if s.loan == loan {
            return Ok(());
        }
        s.loan = loan;
        self.apply_budget(s);
        self.settle(s)?;
        self.make_room(s, 0, |_| true)?;
        Ok(())
    }

    fn apply_budget(&self, s: &mut State) -> u64 {
        let budget = u64::try_from(s.own + s.loan as i64).unwrap_or(0);
        s.stats.budget_bytes = budget.max(self.minimum);
        s.stats.budget_bytes
    }

    /// Evict experts for which `free` is true until `need` more bytes fit the budget.
    fn make_room(
        &self,
        s: &mut State,
        need: u64,
        free: impl Fn(&ExpertKey) -> bool,
    ) -> io::Result<()> {
        let over = (s.stats.resident_bytes + need).saturating_sub(s.stats.budget_bytes);
        if over == 0 {
            return Ok(());
        }
        let started = Instant::now();
        let candidates = s
            .resident
            .iter()
            .filter(|k| free(k))
            .map(|&k| (k, self.cost[&k.layer]));
        let victims = s.policy.victims(candidates, &s.layer_use, over);
        s.stats.policy_ns += started.elapsed().as_nanos() as u64;
        for (k, bytes) in victims {
            self.evict(&mut s.resident, k)?;
            *s.layer_use.entry(k.layer).or_default() -= bytes;
            s.stats.resident_bytes -= bytes;
            s.stats.evictions += 1;
        }
        Ok(())
    }

    /// Address at which the backend must place the named tensor, or None if it is not cached here.
    pub fn address_of(&self, name: &str) -> Option<*mut u8> {
        let slab = self
            .layers
            .values()
            .flatten()
            .find(|s| s.info.name == name)?;
        Some(slab.address())
    }

    pub fn is_direct_io(&self) -> bool {
        self.file.is_direct()
    }

    /// Tell the store which tokens the next evaluation processes.
    pub fn begin(&self, tokens: &[i32]) {
        if self.config.record_trace {
            let mut s = self.lock();
            let at = s.trace.visits.len();
            s.trace.batches.push((at, tokens.to_vec()));
        }
    }

    /// [`Self::request`] and wait. When this returns Ok, the weights can be read until the next call.
    pub fn ensure(
        &self,
        layer: i32,
        ids: &[i32],
        scores: Option<&[f32]>,
    ) -> Result<(), ExpertStoreError> {
        self.request(layer, ids, scores)?;
        self.wait_for(std::ptr::null())?;
        Ok(())
    }

    /// Make room for the experts and start to read the missing ones. Before a tensor of this layer
    /// is used, [`Self::wait_for`] must have returned for it. `scores` is the router's score of
    /// every expert; it is only recorded.
    pub fn request(
        &self,
        layer: i32,
        ids: &[i32],
        scores: Option<&[f32]>,
    ) -> Result<(), ExpertStoreError> {
        let key_layer = u16::try_from(layer).unwrap_or(u16::MAX);
        let Some(slabs) = self.layers.get(&key_layer) else {
            // A layer without cached tensors keeps its experts in ordinary memory.
            return Ok(());
        };
        let n = slabs[0].info.experts as usize;
        // How many tokens want each expert.
        let mut wanted = vec![0u32; n];
        for &expert in ids {
            match usize::try_from(expert).ok().and_then(|e| wanted.get_mut(e)) {
                Some(w) => *w += 1,
                None => return Err(ExpertStoreError::BadExpert { layer, expert }),
            }
        }
        let experts: Vec<u16> = (0..n)
            .filter(|&e| wanted[e] > 0)
            .map(|e| e as u16)
            .collect();
        let counts: Vec<u32> = if ids.len() == experts.len() {
            Vec::new()
        } else {
            experts.iter().map(|&e| wanted[usize::from(e)]).collect()
        };
        let tokens = (ids.len() as u32 / self.config.experts_used.max(1)).max(1);
        let key = |expert| ExpertKey {
            layer: key_layer,
            expert,
        };

        let mut guard = self.lock();
        let s = &mut *guard;
        self.settle(s)?;
        self.stay_below_limit(s);
        let started = Instant::now();
        s.policy.visit(key_layer, n, &experts, &counts, tokens);
        s.stats.policy_ns += started.elapsed().as_nanos() as u64;
        if self.config.record_trace {
            s.trace.visits.push(Visit {
                layer: key_layer,
                experts: experts.clone(),
                counts,
                scores: scores.map(<[f32]>::to_vec).unwrap_or_default(),
            });
        }
        let missing: Vec<u16> = experts
            .iter()
            .copied()
            .filter(|&e| !s.resident.contains(&key(e)))
            .collect();
        s.stats.lookups += experts.len() as u64;
        s.stats.hits += (experts.len() - missing.len()) as u64;
        let shrink = s.stats.resident_bytes > s.stats.budget_bytes;
        if missing.is_empty() && !shrink {
            return Ok(());
        }

        let (started, policy_ns) = (Instant::now(), s.stats.policy_ns);
        let need = missing.len() as u64 * self.cost[&key_layer];
        self.make_room(s, need, |k| {
            k.layer != key_layer || wanted[usize::from(k.expert)] == 0
        })?;
        let chosen = s.stats.policy_ns - policy_ns;

        for &e in &missing {
            s.resident.insert(key(e));
        }
        *s.layer_use.entry(key_layer).or_default() += need;
        s.stats.resident_bytes += need;
        s.stats.peak_resident_bytes = s.stats.peak_resident_bytes.max(s.stats.resident_bytes);
        s.loading = Some(Loading {
            layer: key_layer,
            experts: missing,
            parts: Vec::new(),
            failed: false,
        });
        let result = self.load(s);
        s.stats.io_wait_ns += started.elapsed().as_nanos() as u64 - chosen;
        Ok(result?)
    }

    /// Wait until the tensor at `address` (see [`Self::address_of`]) holds the requested experts. For
    /// any other address, wait for all reads. Returns whether other tensors are still being read.
    ///
    /// After an error the memory can still be read, but its contents are undefined.
    pub fn wait_for(&self, address: *const u8) -> Result<bool, ExpertStoreError> {
        let mut guard = self.lock();
        let s = &mut *guard;
        let Some(loading) = &mut s.loading else {
            return Ok(false);
        };
        let slab = match self.addresses.get(&(address as usize)) {
            Some(&(layer, slab)) if layer == loading.layer => Some(slab),
            _ => None,
        };
        if let Some(slab) = slab {
            let order = s.order.entry(loading.layer).or_default();
            if !order.contains(&slab) {
                order.push(slab);
            }
        }
        let started = Instant::now();
        let (now, later) = std::mem::take(&mut loading.parts)
            .into_iter()
            .partition(|p| slab.is_none_or(|slab| p.slab == slab));
        loading.parts = later;
        let now: Vec<Part> = now;
        let result = now
            .into_iter()
            .map(Part::finish)
            .fold(Ok(()), io::Result::and);
        s.stats.io_wait_ns += started.elapsed().as_nanos() as u64;
        loading.failed |= result.is_err();
        result?;
        if loading.parts.is_empty() && !loading.failed {
            s.loading = None;
        }
        Ok(s.loading.is_some())
    }

    /// Finish what an earlier request has started, and forget experts that could not be read.
    fn settle(&self, s: &mut State) -> io::Result<()> {
        let Some(loading) = s.loading.take() else {
            return Ok(());
        };
        let mut failed = loading.failed;
        for part in loading.parts {
            failed |= part.finish().is_err();
        }
        if failed {
            for expert in loading.experts {
                let layer = loading.layer;
                self.evict(&mut s.resident, ExpertKey { layer, expert })?;
                *s.layer_use.entry(layer).or_default() -= self.cost[&layer];
                s.stats.resident_bytes -= self.cost[&layer];
            }
        }
        Ok(())
    }

    /// Release the pages of an expert, except boundary pages that a resident neighbour also uses.
    fn evict(&self, resident: &mut HashSet<ExpertKey>, k: ExpertKey) -> io::Result<()> {
        resident.remove(&k);
        let neighbour = |e: Option<u16>| {
            e.is_some_and(|expert| {
                resident.contains(&ExpertKey {
                    layer: k.layer,
                    expert,
                })
            })
        };
        let before = neighbour(k.expert.checked_sub(1));
        let after = neighbour(k.expert.checked_add(1));
        for slab in &self.layers[&k.layer] {
            let (mut a, mut b) = slab.pages(k.expert);
            let start = slab.start(k.expert);
            if before && start != a {
                a += PAGE;
            }
            if after && start + slab.info.stride as usize != b {
                b -= PAGE;
            }
            if a < b {
                slab.arena.decommit(a, b - a)?;
            }
        }
        Ok(())
    }

    /// Start to read the experts of `s.loading`, first those of the tensor that is used first.
    /// Neighbours are merged into one run.
    fn load(&self, s: &mut State) -> io::Result<()> {
        let loading = s.loading.as_mut().expect("set by the caller");
        let slabs = &self.layers[&loading.layer];
        let mut order: Vec<usize> = (0..slabs.len()).collect();
        if let Some(seen) = s.order.get(&loading.layer) {
            order.sort_by_key(|i| seen.iter().position(|x| x == i).unwrap_or(usize::MAX));
        }
        for i in order {
            let slab = &slabs[i];
            let (tx, done) = channel();
            let mut reads = 0;
            let mut runs: Vec<(usize, usize)> = Vec::new();
            for &e in &loading.experts {
                let (a, b) = slab.pages(e);
                match runs.last_mut() {
                    Some(last) if a <= last.1 => last.1 = b,
                    _ => runs.push((a, b)),
                }
            }
            for (a, b) in runs {
                if let Err(e) = slab.arena.commit(a, b - a) {
                    loading.failed = true;
                    loading.parts.push(Part {
                        slab: i,
                        reads,
                        done,
                    });
                    return Err(e);
                }
                for at in (a..b).step_by(MAX_READ) {
                    let len = MAX_READ.min(b - at);
                    s.stats.bytes_read += len as u64;
                    s.stats.reads += 1;
                    reads += 1;
                    // SAFETY: a..b was committed above and lies inside the arena.
                    let target = Target(unsafe { slab.arena.base().add(at) }, len);
                    let (file, offset) = (self.file.clone(), slab.file_offset(at));
                    let tx = tx.clone();
                    self.pool.submit(move || {
                        let t = target;
                        // SAFETY: committed memory that no other job writes. No evaluation reads it
                        // before `wait_for`. It is not released before the reads are finished: `settle`
                        // runs before every eviction, and the pool is dropped before the arenas.
                        let buf = unsafe { std::slice::from_raw_parts_mut(t.0, t.1) };
                        let _ = tx.send(file.read_aligned(buf, offset));
                    });
                }
            }
            loading.parts.push(Part {
                slab: i,
                reads,
                done,
            });
        }
        Ok(())
    }

    pub fn stats(&self) -> MoeStats {
        self.lock().stats
    }

    /// Routing decisions recorded so far; empty unless `record_trace` is set.
    pub fn trace(&self) -> Trace {
        let mut t = self.lock().trace.clone();
        t.experts = self
            .layers
            .values()
            .map(|slabs| slabs[0].info.experts as usize)
            .sum();
        t
    }
}

/// Bytes of whole pages that one expert of `t` can touch, wherever it starts.
fn cost_bound(t: &ExpertTensor) -> u64 {
    let page = PAGE as u64;
    if t.stride.is_multiple_of(page) && t.offset.is_multiple_of(page) {
        t.stride
    } else {
        (t.stride + page - 1).next_multiple_of(page)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    const STRIDE: usize = 40_000; // not a multiple of the page size, so neighbours share pages
    const EXPERTS: usize = 8;

    fn byte(layer: usize, tensor: usize, i: usize) -> u8 {
        (layer * 91 + tensor * 37 + i / 251 + i) as u8
    }

    fn fixture(budget_experts: u64, policy: PolicyKind) -> (tempfile::TempDir, ExpertStore) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("m");
        let mut f = std::fs::File::create(&path).unwrap();
        let mut tensors = Vec::new();
        let mut offset = 96;
        f.write_all(&[0; 96]).unwrap();
        for layer in 0..3 {
            for t in 0..2 {
                let data: Vec<u8> = (0..STRIDE * EXPERTS).map(|i| byte(layer, t, i)).collect();
                f.write_all(&data).unwrap();
                tensors.push(ExpertTensor {
                    name: format!("blk.{layer}.{t}"),
                    layer: layer as u32,
                    offset,
                    stride: STRIDE as u64,
                    experts: EXPERTS as u32,
                });
                offset += data.len() as u64;
            }
        }
        f.sync_all().unwrap();
        drop(f);
        let budget = cost_bound(&tensors[0]) * 2 * budget_experts;
        let store = ExpertStore::new(
            &path,
            tensors,
            ExpertStoreConfig {
                budget,
                policy,
                io_threads: 3,
                experts_used: 2,
                record_trace: true,
            },
        )
        .unwrap();
        (dir, store)
    }

    fn check(store: &ExpertStore, layer: usize, expert: usize) {
        for t in 0..2 {
            let p = store.address_of(&format!("blk.{layer}.{t}")).unwrap();
            // SAFETY: the caller made this expert resident.
            let got = unsafe { std::slice::from_raw_parts(p.add(expert * STRIDE), STRIDE) };
            for (i, &g) in got.iter().enumerate() {
                assert_eq!(
                    g,
                    byte(layer, t, expert * STRIDE + i),
                    "l{layer} t{t} e{expert}"
                );
            }
        }
    }

    /// Random routing under every policy: each requested expert must hold the file's exact bytes
    /// and the budget must never be exceeded.
    #[test]
    fn requested_experts_always_match_the_file() {
        for policy in PolicyKind::ALL {
            let (_dir, store) = fixture(9, policy);
            let mut x = 1u64;
            for step in 0..400 {
                let layer = step % 3;
                let mut ids = Vec::new();
                for _ in 0..3 {
                    x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                    ids.push((x >> 40) as i32 % EXPERTS as i32);
                }
                store.ensure(layer, &ids, None).unwrap();
                for &e in &ids {
                    check(&store, layer as usize, e as usize);
                }
                let s = store.stats();
                assert!(s.resident_bytes <= s.budget_bytes);
            }
            let s = store.stats();
            assert!(s.hits > 0 && s.evictions > 0, "{s:?}");
            assert_eq!(store.trace().visits.len(), 400);
        }
    }

    /// The tensors of a layer may be awaited one by one, in any order, or not at all.
    #[test]
    fn tensors_are_ready_after_their_own_wait() {
        let (_dir, store) = fixture(9, PolicyKind::Forecast);
        for step in 0..60 {
            let layer = step % 3;
            let ids = [step * 5 % 8, step * 3 % 8];
            store.request(layer, &ids, None).unwrap();
            let order = if step % 4 < 2 { [0, 1] } else { [1, 0] };
            for (i, t) in order.into_iter().enumerate() {
                if step % 5 == 0 && i == 1 {
                    continue; // as if the evaluation was cancelled
                }
                let p = store.address_of(&format!("blk.{layer}.{t}")).unwrap();
                let more = store.wait_for(p).unwrap();
                assert!(i == 0 || !more, "nothing is left after the last tensor");
                for &e in &ids {
                    let at = e as usize * STRIDE;
                    // SAFETY: this tensor was awaited.
                    let got = unsafe { std::slice::from_raw_parts(p.add(at), STRIDE) };
                    assert!((0..STRIDE).all(|i| got[i] == byte(layer as usize, t, at + i)));
                }
            }
        }
    }

    /// The process holds 3 MiB beside the experts, which the budget does not know.
    #[test]
    fn the_cache_shrinks_before_the_process_reaches_its_limit() {
        use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
        static RESIDENT: AtomicU64 = AtomicU64::new(0);
        const BESIDE: u64 = 3 << 20;
        let (_dir, store) = fixture(20, PolicyKind::Forecast);
        let budget = store.stats().budget_bytes;
        let one = budget / 20;
        // Room for 12 experts.
        let mut limit = 12 * one + BESIDE + (32 << 20);
        limit += limit / 127 + 1;
        store.watch(Some(limit), || Some(RESIDENT.load(Relaxed) + BESIDE));
        for step in 0..90 {
            store
                .ensure(step % 3, &[step % 8, (step * 3 + 1) % 8], None)
                .unwrap();
            let s = store.stats();
            assert!(s.resident_bytes <= 13 * one, "{s:?}");
            RESIDENT.store(s.resident_bytes, Relaxed);
        }
        let s = store.stats();
        assert!((11 * one..=13 * one).contains(&s.budget_bytes), "{s:?}");
        assert!(s.resident_bytes >= 10 * one, "{s:?}");
    }

    /// An expert that could not be read must not count as resident afterwards.
    #[test]
    fn failed_reads_are_reported_and_forgotten() {
        let (dir, store) = fixture(24, PolicyKind::Lru);
        store.ensure(0, &[1, 2], None).unwrap();
        let before = store.stats().resident_bytes;
        let mut options = std::fs::File::options();
        let file = options.write(true).open(dir.path().join("m")).unwrap();
        file.set_len(96 + 2 * (STRIDE * EXPERTS) as u64).unwrap(); // only layer 0 is left
        for _ in 0..2 {
            assert!(store.ensure(1, &[3], None).is_err(), "also the second time");
        }
        store.ensure(0, &[1], None).unwrap();
        assert_eq!(store.stats().resident_bytes, before);
        check(&store, 0, 1);
    }

    #[test]
    fn a_whole_layer_fits_the_minimum_budget() {
        let (_dir, store) = fixture(8, PolicyKind::Lru);
        let all: Vec<i32> = (0..8).collect();
        for layer in [0, 1, 2, 0] {
            store.ensure(layer, &all, None).unwrap();
            (0..8).for_each(|e| check(&store, layer as usize, e));
        }
        assert_eq!(store.stats().hits, 0);
    }

    #[test]
    fn a_smaller_budget_applies_at_the_next_step() {
        let (_dir, store) = fixture(24, PolicyKind::Lfru);
        let all: Vec<i32> = (0..8).collect();
        (0..3).for_each(|l| store.ensure(l, &all, None).unwrap());
        let full = store.stats().resident_bytes;
        let limit = store.set_budget(full / 2).unwrap();
        assert_eq!(limit, full / 2);
        store.ensure(2, &[1], None).unwrap();
        check(&store, 2, 1);
        assert!(store.stats().resident_bytes <= limit);
        assert_eq!(
            store.set_budget(0).unwrap(),
            full / 3,
            "one layer always fits"
        );
    }

    #[test]
    fn rejects_bad_input() {
        let (_dir, store) = fixture(8, PolicyKind::Lru);
        assert!(matches!(
            store.ensure(0, &[8], None),
            Err(ExpertStoreError::BadExpert { expert: 8, .. })
        ));
        assert!(
            store.ensure(99, &[0], None).is_ok(),
            "unknown layers are ignored"
        );
    }
}
