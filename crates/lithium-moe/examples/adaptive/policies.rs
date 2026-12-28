//! Policies under test. The ones that lost stay here, so that the comparison can be repeated.

use std::collections::{BTreeMap, HashMap, VecDeque};

use crate::{Cache, Load, Policy};

pub fn candidates(load: &Load, slots: usize, set: &str) -> Vec<Box<dyn Policy>> {
    let mut v: Vec<Box<dyn Policy>> = Vec::new();
    if set == "all" || set == "classic" {
        v.push(Box::new(Lru::new(load)));
        v.push(Box::new(Arc::new(load, slots)));
        v.push(Box::new(LeCar::new(load, slots)));
        v.push(Box::new(Lcnu::new(load, false, 1.0)));
        v.push(Box::new(Lcnu::new(load, false, 0.0)));
        v.push(Box::new(Lcnu::new(load, true, 1.0)));
        v.push(Box::new(Follow::new(load, slots, false)));
        v.push(Box::new(Follow::new(load, slots, true)));
    }
    if set == "all" || set == "batch" {
        for h in [16.0, 64.0, 256.0] {
            v.push(Box::new(Rate::new(load, h, Batch::Share)));
            v.push(Box::new(Rate::new(load, h, Batch::PerToken)));
        }
    }
    if set == "all" || set == "adaptive" {
        v.push(Box::new(Shadow::new(load, slots, 2000.0, 0.01)));
        v.push(Box::new(Shadow::new(load, slots, 10000.0, 0.01)));
        v.push(Box::new(Mix::new(load, 0.0)));
        v.push(Box::new(Mix::new(load, 0.001)));
        v.push(Box::new(Learned::new(load, Signals::Rates)));
        v.push(Box::new(Learned::new(load, Signals::RatesAndNextUse)));
        v.push(Box::new(Learned::new(load, Signals::Token)));
        v.push(Box::new(Learned::new(load, Signals::TokenAndNextUse)));
    }
    if set == "final2" {
        // The second frozen set: rivals of the first round, its winner, and the choice by log loss.
        let fixed = Options {
            half_lives: &[1.0, 4.0, 16.0, 64.0, 256.0],
            start: Some(FROM_GRANITE),
            rate: 0.0,
            ..Options::default()
        };
        v.push(Box::new(Lru::new(load)));
        v.push(Box::new(Arc::new(load, slots)));
        v.push(Box::new(LeCar::new(load, slots)));
        v.push(Box::new(Lcnu::new(load, false, 1.0)));
        v.push(Box::new(Lcnu::new(load, false, 0.0)));
        v.push(Box::new(Follow::new(load, slots, false)));
        v.push(Box::new(Follow::new(load, slots, true)));
        v.push(Box::new(Rate::new(load, 16.0, Batch::PerToken)));
        v.push(Box::new(Shadow::new(load, slots, 2000.0, 0.01)));
        v.push(Box::new(Forecast::new(
            load,
            Options {
                start: None,
                rate: 0.02,
                ..fixed
            },
        )));
        v.push(Box::new(Forecast::new(load, fixed)));
        v.push(Box::new(Trust::new(load, slots, fixed, 2_000.0, false)));
    }
    if set == "budget" {
        let learned = Options {
            half_lives: &[1.0, 4.0, 16.0, 64.0, 256.0],
            ..Options::default()
        };
        v.push(Box::new(Lru::new(load)));
        v.push(Box::new(Lcnu::new(load, false, 0.0)));
        v.push(Box::new(Rate::new(load, 16.0, Batch::PerToken)));
        for o in [
            learned,
            Options {
                start: Some(FROM_GRANITE),
                rate: 0.0,
                ..learned
            },
        ] {
            v.push(Box::new(Forecast::new(load, o)));
        }
        let start = Some(FROM_GRANITE);
        let fixed = Options {
            start,
            rate: 0.0,
            ..learned
        };
        v.push(Box::new(Trust::new(load, slots, fixed, 2_000.0, false)));
    }
    if set == "limit" {
        let fixed = Options {
            half_lives: &[1.0, 4.0, 16.0, 64.0, 256.0],
            start: Some(FROM_GRANITE),
            rate: 0.0,
            ..Options::default()
        };
        v.push(Box::new(Lcnu::new(load, false, 0.0)));
        v.push(Box::new(Forecast::new(load, fixed)));
        for most in [0.0, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0] {
            let batch = Batch::AtMost(most);
            v.push(Box::new(Forecast::new(load, Options { batch, ..fixed })));
        }
        for memory in [2_000.0, 20_000.0] {
            v.push(Box::new(Trust::new(load, slots, fixed, memory, false)));
            v.push(Box::new(Trust::new(load, slots, fixed, memory, true)));
        }
    }
    if set == "lcnu" {
        v.push(Box::new(Lcnu::new(load, false, 1.0)));
        v.push(Box::new(Lcnu::new(load, false, 0.0)));
        v.push(Box::new(Follow::new(load, slots, true)));
    }
    if set == "final" {
        // Frozen before any test trace was read, see docs/research/adaptive-cache.md.
        let learned = Options {
            half_lives: &[1.0, 4.0, 16.0, 64.0, 256.0],
            ..Options::default()
        };
        let start = Some(FROM_GRANITE);
        v.push(Box::new(Lru::new(load)));
        v.push(Box::new(Arc::new(load, slots)));
        v.push(Box::new(LeCar::new(load, slots)));
        v.push(Box::new(Lcnu::new(load, false, 1.0)));
        v.push(Box::new(Lcnu::new(load, false, 0.0)));
        v.push(Box::new(Follow::new(load, slots, false)));
        v.push(Box::new(Follow::new(load, slots, true)));
        v.push(Box::new(Rate::new(load, 16.0, Batch::PerToken)));
        v.push(Box::new(Shadow::new(load, slots, 2000.0, 0.01)));
        for o in [
            learned,
            Options {
                start,
                rate: 0.0,
                ..learned
            },
            Options { start, ..learned },
        ] {
            v.push(Box::new(Forecast::new(load, o)));
        }
    }
    if set == "all" || set == "forecast" {
        let base = Options::default();
        let short: &[f64] = &[1.0, 4.0, 16.0, 64.0, 256.0];
        for o in [
            base,
            Options { rate: 0.0, ..base },
            Options {
                rate: 0.005,
                ..base
            },
            Options { rate: 0.05, ..base },
            Options {
                half_lives: short,
                ..base
            },
            Options {
                half_lives: &[4.0, 64.0],
                ..base
            },
            Options {
                half_lives: &[2.0, 16.0, 128.0],
                ..base
            },
            Options {
                half_lives: &[2.0, 16.0, 128.0],
                per_layer: true,
                ..base
            },
            Options {
                half_lives: short,
                per_layer: true,
                ..base
            },
            Options {
                half_lives: short,
                rate: 0.0,
                ..base
            },
            Options {
                half_lives: &[4.0, 64.0],
                rate: 0.0,
                ..base
            },
            Options {
                half_lives: &[2.0, 16.0, 128.0],
                rate: 0.0,
                ..base
            },
            Options {
                half_lives: &[8.0, 32.0],
                rate: 0.0,
                ..base
            },
            Options {
                half_lives: &[16.0],
                rate: 0.0,
                ..base
            },
            Options {
                half_lives: &[16.0],
                ..base
            },
            Options {
                half_lives: short,
                long: true,
                ..base
            },
            Options {
                half_lives: short,
                batch: Batch::AsOne,
                ..base
            },
            Options {
                half_lives: short,
                distance: false,
                ..base
            },
        ] {
            v.push(Box::new(Forecast::new(load, o)));
        }
    }
    v
}

// ---------------------------------------------------------------- fixed

pub struct Lru {
    last: Vec<f64>,
    clock: f64,
}

impl Lru {
    pub fn new(load: &Load) -> Self {
        Self {
            last: vec![0.0; load.keys()],
            clock: 0.0,
        }
    }
}

impl Policy for Lru {
    fn name(&self) -> String {
        "LRU".into()
    }
    fn visit(&mut self, load: &Load, i: usize, _: &[usize]) {
        for &k in &load.events[i].keys {
            self.clock += 1.0;
            self.last[k] = self.clock;
        }
    }
    fn score(&self, k: usize) -> f64 {
        self.last[k]
    }
}

/// How a prompt batch of many tokens enters the use rate.
#[derive(Clone, Copy, PartialEq)]
pub enum Batch {
    /// One visit, however many tokens chose the expert. What Lithium 0.1 does.
    AsOne,
    /// One visit, weighted with the share of tokens that chose the expert.
    Share,
    /// Every token is a visit of its own.
    PerToken,
    /// As `PerToken`, but the batch counts as no more than this many visits.
    AtMost(f64),
}

/// Exponentially decayed use rate of every expert, in units of uses per visit (0 to 1).
/// An infinite half-life is LFU.
#[derive(Clone)]
pub struct Rate {
    half_life: f64,
    decay: f64,
    batch: Batch,
    width: usize,
    /// Rate of each expert as of the last visit of its layer. It changes at no other time.
    rate: Vec<f64>,
    /// Sum of the weights of all visits of each layer, for the bias of a short history.
    mass: Vec<f64>,
}

impl Rate {
    pub fn new(load: &Load, half_life: f64, batch: Batch) -> Self {
        Self {
            half_life,
            decay: 0.5f64.powf(1.0 / half_life),
            batch,
            width: load.width,
            rate: vec![0.0; load.keys()],
            mass: vec![0.0; load.layers],
        }
    }
    pub fn learn(&mut self, load: &Load, i: usize) {
        let e = &load.events[i];
        let n = match self.batch {
            Batch::PerToken => e.tokens,
            Batch::AtMost(_) if e.tokens == 1.0 => 1.0,
            Batch::AtMost(most) => e.tokens.min(most),
            Batch::AsOne | Batch::Share => 1.0,
        };
        let keep = self.decay.powf(n);
        // Weight of n visits in a row.
        let weight = if self.half_life.is_finite() {
            (1.0 - keep) / (1.0 - self.decay)
        } else {
            n
        };
        let first = e.layer * self.width;
        self.rate[first..first + self.width]
            .iter_mut()
            .for_each(|r| *r *= keep);
        self.mass[e.layer] = self.mass[e.layer] * keep + weight;
        for (&k, &c) in e.keys.iter().zip(&e.counts) {
            self.rate[k] += match self.batch {
                Batch::AsOne => weight,
                _ => weight * (c / e.tokens),
            };
        }
    }
    /// Estimated chance that the next token uses the expert.
    pub fn chance(&self, k: usize) -> f64 {
        self.rate[k] / self.mass[k / self.width].max(1.0)
    }
}

impl Policy for Rate {
    fn name(&self) -> String {
        let batch = match self.batch {
            Batch::AsOne => "",
            Batch::Share => ", share",
            Batch::PerToken => ", per token",
            Batch::AtMost(_) => ", limited batches",
        };
        if self.half_life.is_infinite() {
            format!("LFU{batch}")
        } else {
            format!("Rate {}{batch}", self.half_life)
        }
    }
    fn visit(&mut self, load: &Load, i: usize, _: &[usize]) {
        self.learn(load, i);
    }
    fn score(&self, k: usize) -> f64 {
        self.rate[k]
    }
}

// ---------------------------------------------------------------- published adaptive policies

/// ARC (Megiddo and Modha, FAST 2003), adapted to requests of several experts at once: the target is
/// adjusted for every miss, then victims are taken from the two lists without the requested experts.
struct Arc {
    slots: usize,
    target: f64,
    /// Recent (once) and frequent (twice or more), then their ghosts. Front is oldest.
    lists: [VecDeque<usize>; 4],
    place: Vec<u8>,
    order: Vec<f64>,
}

const NOWHERE: u8 = 9;

impl Arc {
    fn new(load: &Load, slots: usize) -> Self {
        Self {
            slots,
            target: 0.0,
            lists: Default::default(),
            place: vec![NOWHERE; load.keys()],
            order: vec![0.0; load.keys()],
        }
    }
    fn take(&mut self, k: usize) {
        if self.place[k] != NOWHERE {
            self.lists[usize::from(self.place[k])].retain(|&x| x != k);
            self.place[k] = NOWHERE;
        }
    }
    fn put(&mut self, k: usize, list: u8) {
        self.take(k);
        self.place[k] = list;
        self.lists[usize::from(list)].push_back(k);
    }
}

impl Policy for Arc {
    fn name(&self) -> String {
        "ARC".into()
    }
    fn visit(&mut self, load: &Load, i: usize, _: &[usize]) {
        for &k in &load.events[i].keys {
            let (b1, b2) = (self.lists[2].len() as f64, self.lists[3].len() as f64);
            match self.place[k] {
                2 => self.target = (self.target + (b2 / b1).max(1.0)).min(self.slots as f64),
                3 => self.target = (self.target - (b1 / b2).max(1.0)).max(0.0),
                _ => {}
            }
            let list = u8::from(self.place[k] != NOWHERE);
            self.put(k, list);
        }
        // The order in which REPLACE would take them: from the recent list while it is above its
        // target, then the oldest of both in turn.
        let surplus = (self.lists[0].len() as f64 - self.target).max(0.0) as usize;
        for (at, &k) in self.lists[0].iter().enumerate() {
            self.order[k] = if at < surplus { 0.0 } else { 1e9 } + at as f64;
        }
        for (at, &k) in self.lists[1].iter().enumerate() {
            self.order[k] = 1e6 + at as f64;
        }
    }
    fn score(&self, k: usize) -> f64 {
        self.order[k]
    }
    fn evicted(&mut self, k: usize) {
        let ghost = self.place[k] + 2;
        self.put(k, ghost);
        for g in [2usize, 3] {
            while self.lists[g].len() > self.slots {
                let old = self.lists[g][0];
                self.take(old);
            }
        }
    }
}

/// LeCaR (Vietri et al., HotStorage 2018): LRU and LFU with weights that fall when the policy evicted
/// something that is wanted again. Constants of the paper.
struct LeCar {
    lru: Lru,
    count: Vec<f64>,
    /// When and by which policy an expert was evicted.
    ghost: BTreeMap<usize, (u8, f64)>,
    weight: f64,
    use_lru: bool,
    slots: f64,
    seed: u64,
}

impl LeCar {
    fn new(load: &Load, slots: usize) -> Self {
        Self {
            lru: Lru::new(load),
            count: vec![0.0; load.keys()],
            ghost: BTreeMap::new(),
            weight: 0.5,
            use_lru: true,
            slots: slots as f64,
            seed: 1,
        }
    }
}

impl Policy for LeCar {
    fn name(&self) -> String {
        "LeCaR".into()
    }
    fn visit(&mut self, load: &Load, i: usize, missing: &[usize]) {
        for &k in missing {
            if let Some((by, when)) = self.ghost.remove(&k) {
                let regret = 0.005f64.powf((self.lru.clock - when) / self.slots / self.slots);
                let punish = (-0.45 * regret).exp();
                let (mut a, mut b) = (self.weight, 1.0 - self.weight);
                if by == 0 {
                    a *= punish
                } else {
                    b *= punish
                }
                self.weight = (a / (a + b)).clamp(0.01, 0.99);
            } else {
                self.count[k] = 0.0;
            }
        }
        self.lru.visit(load, i, missing);
        for &k in &load.events[i].keys {
            self.count[k] += 1.0;
        }
        self.seed ^= self.seed << 13;
        self.seed ^= self.seed >> 7;
        self.seed ^= self.seed << 17;
        self.use_lru = (self.seed % 10_000) as f64 / 1e4 < self.weight;
    }
    fn score(&self, k: usize) -> f64 {
        if self.use_lru {
            self.lru.score(k)
        } else {
            self.count[k] + self.lru.score(k) / (self.lru.clock + 1.0)
        }
    }
    fn evicted(&mut self, k: usize) {
        self.ghost
            .insert(k, (u8::from(!self.use_lru), self.lru.clock));
        if self.ghost.len() as f64 > 2.0 * self.slots {
            let old = self.ghost.iter().min_by(|a, b| a.1.1.total_cmp(&b.1.1));
            if let Some(k) = old.map(|x| *x.0) {
                self.ghost.remove(&k);
            }
        }
    }
}

/// LCNU of MoE-Infinity (benchmarks/cache_simulator/research/decode_policy_study.md at 3270651):
/// expected time until the next use from the distance of the layer and a mix of a fast average with
/// the long-run frequency. Constants as published. With `sees_pass` it also knows the real choices of
/// the rest of the current evaluation, which bounds what any prediction of them can give.
struct Lcnu {
    fast: Vec<f64>,
    count: Vec<f64>,
    /// Visits of the layer before the first use of the expert, which do not count for it.
    first: Vec<Option<f64>>,
    /// Weight of a use in a batch of several tokens. The published variant `lcnu_p` has 0.
    batch_weight: f64,
    visits: Vec<f64>,
    prior: f64,
    sees_pass: bool,
    /// Experts that the rest of the evaluation will use, if `sees_pass`.
    coming: Vec<bool>,
    batch: usize,
    layer: usize,
    layers: usize,
    width: usize,
}

impl Lcnu {
    fn new(load: &Load, sees_pass: bool, batch_weight: f64) -> Self {
        let used = load.events.iter().map(|e| e.keys.len()).min().unwrap_or(1);
        Self {
            fast: vec![0.0; load.keys()],
            count: vec![0.0; load.keys()],
            first: vec![None; load.keys()],
            batch_weight,
            visits: vec![0.0; load.layers],
            prior: used as f64 / load.width as f64,
            sees_pass,
            coming: vec![false; load.keys()],
            batch: usize::MAX,
            layer: 0,
            layers: load.layers,
            width: load.width,
        }
    }
}

impl Policy for Lcnu {
    fn name(&self) -> String {
        if self.sees_pass {
            "= LCNU, sees the pass".into()
        } else if self.batch_weight == 0.0 {
            "LCNU, single tokens".into()
        } else {
            "LCNU".into()
        }
    }
    fn visit(&mut self, load: &Load, i: usize, _: &[usize]) {
        let e = &load.events[i];
        if self.sees_pass && e.batch != self.batch {
            self.batch = e.batch;
            self.coming.fill(false);
            for later in load.events[i..].iter().take_while(|x| x.batch == e.batch) {
                later.keys.iter().for_each(|&k| self.coming[k] = true);
            }
        }
        self.layer = e.layer;
        self.visits[e.layer] += 1.0;
        let first = e.layer * self.width;
        self.fast[first..first + self.width]
            .iter_mut()
            .for_each(|f| *f *= 0.7);
        let weight = if e.tokens > 1.0 {
            self.batch_weight
        } else {
            1.0
        };
        for &k in &e.keys {
            if self.first[k].is_none() {
                self.first[k] = Some(self.visits[e.layer] - 1.0);
                self.fast[k] = 0.7 * self.prior;
            }
            self.fast[k] += 0.3 * weight;
            self.count[k] += weight;
        }
    }
    fn score(&self, k: usize) -> f64 {
        let layer = k / self.width;
        let slow = (self.count[k] + 4.0 * self.prior)
            / (self.visits[layer] - self.first[k].unwrap_or(0.0) + 4.0);
        let p = 0.5 * self.fast[k] + 0.5 * slow;
        let layers = self.layers as f64;
        let ahead = match (layer + self.layers - self.layer) % self.layers {
            0 => layers,
            d => d as f64,
        };
        if self.sees_pass && layer > self.layer {
            let missed = if self.coming[k] { 0.0 } else { layers / p };
            return -(ahead + missed);
        }
        -(ahead + layers * (1.0 / p - 1.0))
    }
}

/// S3-FIFO (Yang et al., SOSP 2023) as a list of keys without data.
struct S3Fifo {
    small: VecDeque<usize>,
    main: VecDeque<usize>,
    ghost: VecDeque<usize>,
    hits: Vec<u8>,
    inside: Vec<bool>,
    slots: usize,
}

impl S3Fifo {
    fn new(keys: usize, slots: usize) -> Self {
        Self {
            small: VecDeque::new(),
            main: VecDeque::new(),
            ghost: VecDeque::new(),
            hits: vec![0; keys],
            inside: vec![false; keys],
            slots,
        }
    }
    fn evict(&mut self) {
        let small = (self.slots / 10).max(1);
        if self.small.len() >= small || self.main.is_empty() {
            while let Some(k) = self.small.pop_front() {
                if self.hits[k] > 1 {
                    self.hits[k] = 0;
                    self.main.push_back(k);
                    if self.main.len() > self.slots - small {
                        break;
                    }
                } else {
                    self.inside[k] = false;
                    self.ghost.push_back(k);
                    if self.ghost.len() > self.slots - small {
                        self.ghost.pop_front();
                    }
                    return;
                }
            }
        }
        while let Some(k) = self.main.pop_front() {
            if self.hits[k] == 0 {
                self.inside[k] = false;
                return;
            }
            self.hits[k] -= 1;
            self.main.push_back(k);
        }
    }
    /// Returns whether it was a miss.
    fn access(&mut self, k: usize) -> bool {
        if self.inside[k] {
            self.hits[k] = (self.hits[k] + 1).min(3);
            return false;
        }
        if self.small.len() + self.main.len() >= self.slots {
            self.evict();
        }
        self.inside[k] = true;
        self.hits[k] = 0;
        if let Some(at) = self.ghost.iter().position(|&g| g == k) {
            self.ghost.remove(at);
            self.main.push_back(k);
        } else {
            self.small.push_back(k);
        }
        true
    }
}

/// FOLLOW of MoE-Infinity: imaginary caches with LCNU and S3-FIFO; the real one first evicts what the
/// leader does not hold. The lead that a change needs grows with each change (its CostFit rule).
/// Without `choose` it always follows S3-FIFO, which gives S3-FIFO itself.
struct Follow {
    lcnu: Lcnu,
    cache: Cache,
    fifo: S3Fifo,
    choose: bool,
    misses: [f64; 2],
    lookups: f64,
    /// Lookups since the last comparison. There is one every 4096.
    since: usize,
    changes: f64,
    leader: usize,
    clock: f64,
    last: Vec<f64>,
}

impl Follow {
    fn new(load: &Load, slots: usize, choose: bool) -> Self {
        Self {
            lcnu: Lcnu::new(load, false, 1.0),
            cache: Cache::new(load.keys(), slots),
            fifo: S3Fifo::new(load.keys(), slots),
            choose,
            misses: [0.0; 2],
            lookups: 0.0,
            since: 0,
            changes: 0.0,
            leader: usize::from(!choose),
            clock: 0.0,
            last: vec![0.0; load.keys()],
        }
    }
}

impl Policy for Follow {
    fn name(&self) -> String {
        if self.choose { "FOLLOW" } else { "S3-FIFO" }.into()
    }
    fn visit(&mut self, load: &Load, i: usize, _: &[usize]) {
        let e = &load.events[i];
        self.lcnu.visit(load, i, &[]);
        let missing = self.cache.missing(e);
        let lcnu = &self.lcnu;
        self.cache.admit(e, &missing, |k| lcnu.score(k));
        let keep = 0.5f64.powf(e.keys.len() as f64 / 32768.0);
        let fifo = e.keys.iter().filter(|&&k| self.fifo.access(k)).count();
        self.misses[0] = self.misses[0] * keep + missing.len() as f64;
        self.misses[1] = self.misses[1] * keep + fifo as f64;
        self.lookups = self.lookups * keep + e.keys.len() as f64;
        self.since += e.keys.len();
        if self.choose && self.since >= 4096 {
            self.since = 0;
            let lead = self.misses[self.leader] - self.misses[1 - self.leader];
            if lead / self.lookups >= 0.005 + 0.0025 * self.changes {
                self.leader = 1 - self.leader;
                self.changes += 1.0;
            }
        }
        for &k in &e.keys {
            self.clock += 1.0;
            self.last[k] = self.clock;
        }
    }
    fn score(&self, k: usize) -> f64 {
        let held = if self.leader == 0 {
            self.cache.holds(k)
        } else {
            self.fifo.inside[k]
        };
        if held {
            1e12 + self.last[k]
        } else {
            self.last[k]
        }
    }
}

// ---------------------------------------------------------------- choosing a half-life

const CHOICES: [f64; 6] = [4.0, 16.0, 64.0, 256.0, 1024.0, f64::INFINITY];

/// Runs one imaginary cache per half-life and follows the one with the fewest misses lately.
/// Every imaginary cache sees every request, so no exploration is needed.
struct Shadow {
    rates: Vec<Rate>,
    caches: Vec<Cache>,
    misses: Vec<f64>,
    memory: f64,
    margin: f64,
    current: usize,
}

impl Shadow {
    fn new(load: &Load, slots: usize, memory: f64, margin: f64) -> Self {
        let rate = |&h: &f64| Rate::new(load, h, Batch::PerToken);
        Self {
            rates: CHOICES.iter().map(rate).collect(),
            caches: CHOICES
                .iter()
                .map(|_| Cache::new(load.keys(), slots))
                .collect(),
            misses: vec![0.0; CHOICES.len()],
            memory,
            margin,
            current: 1,
        }
    }
}

impl Policy for Shadow {
    fn name(&self) -> String {
        format!("Shadow {}", self.memory)
    }
    fn visit(&mut self, load: &Load, i: usize, _: &[usize]) {
        let e = &load.events[i];
        for ((r, c), m) in self
            .rates
            .iter_mut()
            .zip(&mut self.caches)
            .zip(&mut self.misses)
        {
            r.learn(load, i);
            let missing = c.missing(e);
            *m = *m * (1.0 - 1.0 / self.memory) + missing.len() as f64;
            c.admit(e, &missing, |k| r.score(k));
        }
        let best = (0..self.misses.len())
            .min_by(|&a, &b| self.misses[a].total_cmp(&self.misses[b]))
            .expect("there are choices");
        if self.misses[best] < self.misses[self.current] * (1.0 - self.margin) {
            self.current = best;
        }
    }
    fn score(&self, k: usize) -> f64 {
        self.rates[self.current].score(k)
    }
}

/// Mixes the forecasts of all half-lives. Weights follow how well each one predicted (log loss), with
/// a small share that moves back to all, so that a loser can return (Herbster and Warmuth).
struct Mix {
    rates: Vec<Rate>,
    weight: Vec<f64>,
    share: f64,
}

impl Mix {
    fn new(load: &Load, share: f64) -> Self {
        Self {
            rates: CHOICES
                .iter()
                .map(|&h| Rate::new(load, h, Batch::PerToken))
                .collect(),
            weight: vec![1.0 / CHOICES.len() as f64; CHOICES.len()],
            share,
        }
    }
}

impl Policy for Mix {
    fn name(&self) -> String {
        format!("Mix, share {}", self.share)
    }
    fn visit(&mut self, load: &Load, i: usize, _: &[usize]) {
        let e = &load.events[i];
        if e.tokens == 1.0 {
            let first = e.layer * load.width;
            let loss: Vec<f64> = self
                .rates
                .iter()
                .map(|r| {
                    let p = |k| r.chance(k).clamp(0.005, 0.995);
                    let all: f64 = (first..first + load.width)
                        .map(|k| -(1.0 - p(k)).ln())
                        .sum();
                    let used = |&k: &usize| (1.0 - p(k)).ln() - p(k).ln();
                    all + e.keys.iter().map(used).sum::<f64>()
                })
                .collect();
            let least = loss.iter().copied().fold(f64::MAX, f64::min);
            for (w, l) in self.weight.iter_mut().zip(&loss) {
                *w *= (least - l).exp();
            }
            let sum: f64 = self.weight.iter().sum();
            let n = self.weight.len() as f64;
            for w in &mut self.weight {
                *w = *w / sum * (1.0 - self.share) + self.share / n;
            }
        }
        self.rates.iter_mut().for_each(|r| r.learn(load, i));
    }
    fn score(&self, k: usize) -> f64 {
        let parts = self.rates.iter().zip(&self.weight);
        parts.map(|(r, w)| w * r.chance(k)).sum()
    }
}

// ---------------------------------------------------------------- learned forecast

#[derive(Clone, Copy, PartialEq)]
enum Signals {
    /// Use rates over several half-lives.
    Rates,
    /// The same, and the distance to the next visit of the layer.
    RatesAndNextUse,
    /// Use rates, and what the token that is being processed used the last times.
    Token,
    TokenAndNextUse,
}

/// Logistic regression on the use rates, trained while the model runs: every visit shows which
/// experts of the layer were used and which were not, so there is a lot to learn from.
struct Learned {
    signals: Signals,
    rates: Vec<Rate>,
    /// Weights, then the bias; one set for a next visit without and one with a known token.
    weights: [Vec<f64>; 2],
    squares: [Vec<f64>; 2],
    /// Chance that the next visit uses the expert if its token is not known.
    chance: Vec<f64>,
    /// The same for the rest of the current evaluation, where the token is known.
    known: Vec<f64>,
    /// What was known about the token when the evaluation began.
    snapshot: Option<(Vec<f32>, f32)>,
    /// Decayed share of a token's uses of each expert, and how often the token was seen.
    memory: HashMap<i32, (Vec<f32>, f32)>,
    layer: usize,
    layers: usize,
    width: usize,
    batch: usize,
}

fn logit(p: f64) -> f64 {
    let p = p.clamp(0.002, 0.998);
    (p / (1.0 - p)).ln()
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

impl Learned {
    fn new(load: &Load, signals: Signals) -> Self {
        let n = CHOICES.len();
        let start = |extra: usize| {
            let mut w = vec![1.0 / n as f64; n];
            w.extend(vec![0.0; extra + 1]);
            w
        };
        Self {
            signals,
            rates: CHOICES
                .iter()
                .map(|&h| Rate::new(load, h, Batch::PerToken))
                .collect(),
            weights: [start(0), start(2)],
            squares: [vec![1.0; n + 1], vec![1.0; n + 3]],
            chance: vec![0.0; load.keys()],
            known: vec![0.0; load.keys()],
            snapshot: None,
            memory: HashMap::new(),
            layer: 0,
            layers: load.layers,
            width: load.width,
            batch: usize::MAX,
        }
    }
    fn token(&self) -> bool {
        matches!(self.signals, Signals::Token | Signals::TokenAndNextUse)
    }
    fn features(&self, k: usize, token: Option<&(Vec<f32>, f32)>, x: &mut Vec<f64>) {
        x.clear();
        x.extend(self.rates.iter().map(|r| logit(r.chance(k))));
        if let Some((uses, seen)) = token {
            let seen = f64::from(*seen);
            let share = f64::from(uses[k]) / seen.max(1e-6);
            // Trust grows with the number of times that the token was seen.
            let trust = seen / (seen + 1.0);
            x.push(trust * (share - 0.5));
            x.push(trust);
        }
        x.push(1.0);
    }
    fn train(&mut self, load: &Load, i: usize) {
        let e = &load.events[i];
        let first = e.layer * self.width;
        let mut used = vec![false; self.width];
        e.keys.iter().for_each(|&k| used[k - first] = true);
        let mut x = Vec::new();
        for set in 0..2 {
            let memory = self.snapshot.as_ref().filter(|_| set == 1);
            if set == 1 && memory.is_none() {
                continue;
            }
            let mut step = vec![0.0; self.weights[set].len()];
            for (at, &used) in used.iter().enumerate() {
                self.features(first + at, memory, &mut x);
                let p = sigmoid(x.iter().zip(&self.weights[set]).map(|(a, b)| a * b).sum());
                let error = p - f64::from(u8::from(used));
                step.iter_mut().zip(&x).for_each(|(s, x)| *s += error * x);
            }
            for ((w, q), s) in self.weights[set]
                .iter_mut()
                .zip(&mut self.squares[set])
                .zip(step)
            {
                let s = s / self.width as f64;
                *q += s * s;
                *w -= 0.02 * s / q.sqrt();
            }
        }
    }
}

impl Policy for Learned {
    fn name(&self) -> String {
        let s = match self.signals {
            Signals::Rates => "rates",
            Signals::RatesAndNextUse => "rates, next use",
            Signals::Token => "rates, token",
            Signals::TokenAndNextUse => "rates, token, next use",
        };
        format!("Learned: {s}")
    }
    fn visit(&mut self, load: &Load, i: usize, _: &[usize]) {
        let e = &load.events[i];
        let mut x = Vec::new();
        if e.batch != self.batch {
            self.batch = e.batch;
            self.snapshot = None;
            let tokens = load.batches.get(e.batch).map_or(&[][..], |b| b);
            if let (true, [token]) = (self.token(), tokens)
                && let Some(m) = self.memory.get(token).cloned()
            {
                let mut known = std::mem::take(&mut self.known);
                for (k, out) in known.iter_mut().enumerate() {
                    self.features(k, Some(&m), &mut x);
                    let sum = x.iter().zip(&self.weights[1]).map(|(a, b)| a * b).sum();
                    *out = sigmoid(sum);
                }
                self.known = known;
                self.snapshot = Some(m);
            }
        }
        if e.tokens == 1.0 {
            self.train(load, i);
        }
        self.rates.iter_mut().for_each(|r| r.learn(load, i));
        self.layer = e.layer;
        for k in e.layer * self.width..(e.layer + 1) * self.width {
            self.features(k, None, &mut x);
            let sum = x.iter().zip(&self.weights[0]).map(|(a, b)| a * b).sum();
            self.chance[k] = sigmoid(sum);
        }
        // Only single tokens teach the memory: a batch does not say which token used which expert.
        let tokens = load.batches.get(e.batch).map_or(&[][..], |b| b);
        if let (true, [token]) = (self.token(), tokens) {
            let keys = self.layers * self.width;
            let m = self
                .memory
                .entry(*token)
                .or_insert_with(|| (vec![0.0; keys], 0.0));
            if e.layer == 0 {
                m.0.iter_mut().for_each(|u| *u *= 0.7);
                m.1 = m.1 * 0.7 + 1.0;
            }
            e.keys.iter().for_each(|&k| m.0[k] += 1.0);
        }
    }
    fn score(&self, k: usize) -> f64 {
        let layer = k / self.width;
        let later = self.chance[k];
        let next = if self.snapshot.is_some() && layer > self.layer {
            self.known[k]
        } else {
            later
        };
        // Expected number of visits until the next use: the next one, or a later one.
        let turns = self.layers as f64;
        let wait = (1.0 - next) / later.max(1e-4) * turns;
        match self.signals {
            Signals::Rates => later,
            Signals::Token => -wait,
            Signals::RatesAndNextUse | Signals::TokenAndNextUse => {
                let ahead = (layer + self.layers - self.layer) % self.layers;
                let ahead = if ahead == 0 { self.layers } else { ahead };
                -(ahead as f64 + wait)
            }
        }
    }
}

// ---------------------------------------------------------------- what the forecast needs

/// Mean of the weights that three tuning loads of Granite 3.1 1B ended with, at 50 % capacity.
const FROM_GRANITE: &[f64] = &[0.12, 0.0, 0.23, 0.34, 0.20, 0.0];

#[derive(Clone, Copy)]
struct Options {
    half_lives: &'static [f64],
    /// Learning rate. 0 keeps the starting weights.
    rate: f64,
    /// Starting weights and bias. The default is the average.
    start: Option<&'static [f64]>,
    /// Weights for each layer instead of one set for all.
    per_layer: bool,
    /// Learn the chance of a use in a later visit separately from the next one.
    long: bool,
    batch: Batch,
    /// Use the distance to the next visit of the layer.
    distance: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            half_lives: &CHOICES,
            rate: 0.02,
            start: None,
            per_layer: false,
            long: false,
            batch: Batch::PerToken,
            distance: true,
        }
    }
}

/// `Learned` without the token memory, with parts that can be switched off.
struct Forecast {
    o: Options,
    rates: Vec<Rate>,
    /// One set of weights and squared gradients, or one for each layer.
    models: Vec<(Vec<f64>, Vec<f64>)>,
    chance: Vec<f64>,
    layer: usize,
    layers: usize,
    width: usize,
}

impl Forecast {
    fn new(load: &Load, o: Options) -> Self {
        let n = o.half_lives.len();
        let mut weights = vec![1.0 / n as f64; n];
        weights.push(0.0);
        if let Some(start) = o.start {
            weights = start.to_vec();
        }
        let models = if o.per_layer { load.layers } else { 1 };
        Self {
            rates: o
                .half_lives
                .iter()
                .map(|&h| Rate::new(load, h, o.batch))
                .collect(),
            models: vec![(weights, vec![1.0; n + 1]); models],
            chance: vec![0.0; load.keys()],
            layer: 0,
            layers: load.layers,
            width: load.width,
            o,
        }
    }
    fn signals(&self, k: usize, x: &mut Vec<f64>) {
        x.clear();
        x.extend(self.rates.iter().map(|r| logit(r.chance(k))));
        x.push(1.0);
    }
}

impl Policy for Forecast {
    fn name(&self) -> String {
        let o = &self.o;
        let mut s = format!("Forecast {:?} rate {}", o.half_lives, o.rate);
        for (on, text) in [
            (o.start.is_some(), " from Granite"),
            (o.per_layer, " per layer"),
            (o.long, " long"),
            (o.batch == Batch::AsOne, " batch as one"),
            (!o.distance, " no distance"),
        ] {
            if on {
                s += text;
            }
        }
        if let Batch::AtMost(n) = o.batch {
            s += &format!(" batch at most {n}");
        }
        s
    }
    fn visit(&mut self, load: &Load, i: usize, _: &[usize]) {
        let e = &load.events[i];
        if i + 1 == load.events.len() && std::env::var_os("SHOW_WEIGHTS").is_some() {
            eprintln!("{}: {:.3?}", self.name(), self.models[0].0);
        }
        let first = e.layer * self.width;
        let model = if self.o.per_layer { e.layer } else { 0 };
        let mut x = Vec::new();
        if e.tokens == 1.0 && self.o.rate > 0.0 {
            let mut step = vec![0.0; self.rates.len() + 1];
            for k in first..first + self.width {
                self.signals(k, &mut x);
                let used = f64::from(u8::from(e.keys.contains(&k)));
                step.iter_mut()
                    .zip(&x)
                    .for_each(|(s, x)| *s += (self.chance[k] - used) * x);
            }
            let (weights, squares) = &mut self.models[model];
            for ((w, q), s) in weights.iter_mut().zip(squares).zip(step) {
                let s = s / self.width as f64;
                *q += s * s;
                *w -= self.o.rate * s / q.sqrt();
            }
        }
        self.rates.iter_mut().for_each(|r| r.learn(load, i));
        self.layer = e.layer;
        for k in first..first + self.width {
            self.signals(k, &mut x);
            let sum = x
                .iter()
                .zip(&self.models[model].0)
                .map(|(a, b)| a * b)
                .sum();
            self.chance[k] = sigmoid(sum);
        }
    }
    fn score(&self, k: usize) -> f64 {
        let p = self.chance[k];
        if !self.o.distance {
            return p;
        }
        let ahead = match (k / self.width + self.layers - self.layer) % self.layers {
            0 => self.layers,
            d => d,
        };
        let later = if self.o.long {
            self.rates[self.rates.len() - 2].chance(k)
        } else {
            p
        };
        -(ahead as f64 + self.layers as f64 * (1.0 - p) / later.max(1e-4))
    }
}

// ---------------------------------------------------------------- should prompts count?

/// Two forecasts, one that learns from batches and one that does not. Models differ in how much the
/// experts of a prompt say about those of the answer, so the better one is found while running.
struct Trust {
    with: Forecast,
    without: Forecast,
    /// Imaginary caches that follow one forecast each, to choose by misses instead of by log loss.
    ghosts: Option<[Cache; 2]>,
    keep: f64,
    memory: f64,
    /// Above 0: learning from batches was better lately.
    lead: f64,
    width: usize,
}

impl Trust {
    fn new(load: &Load, slots: usize, o: Options, memory: f64, by_misses: bool) -> Self {
        let batch = Batch::AtMost(0.0);
        Self {
            with: Forecast::new(load, o),
            without: Forecast::new(load, Options { batch, ..o }),
            ghosts: by_misses.then(|| [0, 1].map(|_| Cache::new(load.keys(), slots))),
            keep: 0.5f64.powf(1.0 / memory),
            memory,
            lead: 0.0,
            width: load.width,
        }
    }
}

impl Policy for Trust {
    fn name(&self) -> String {
        let by = if self.ghosts.is_some() {
            "misses"
        } else {
            "log loss"
        };
        format!("Trust in prompts by {by}, memory {}", self.memory)
    }
    fn visit(&mut self, load: &Load, i: usize, missing: &[usize]) {
        let e = &load.events[i];
        self.lead *= self.keep;
        if e.tokens == 1.0 && self.ghosts.is_none() {
            for k in e.layer * self.width..(e.layer + 1) * self.width {
                let loss = |f: &Forecast| {
                    let p = f.chance[k].clamp(0.002, 0.998);
                    -if e.keys.contains(&k) {
                        p.ln()
                    } else {
                        (1.0 - p).ln()
                    }
                };
                self.lead += loss(&self.without) - loss(&self.with);
            }
        }
        self.with.visit(load, i, missing);
        self.without.visit(load, i, missing);
        if let Some([a, b]) = &mut self.ghosts {
            let (ma, mb) = (a.missing(e), b.missing(e));
            self.lead += mb.len() as f64 - ma.len() as f64;
            a.admit(e, &ma, |k| self.with.score(k));
            b.admit(e, &mb, |k| self.without.score(k));
        }
    }
    fn score(&self, k: usize) -> f64 {
        if self.lead >= 0.0 {
            self.with.score(k)
        } else {
            self.without.score(k)
        }
    }
}
