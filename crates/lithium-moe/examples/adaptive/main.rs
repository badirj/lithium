//! Research harness: can a cache that adapts beat a well-chosen fixed policy?
//!
//! ```text
//! cargo run --release -p lithium-moe --example adaptive -- --sizes 20,35,50 TRACE...
//! ```
//!
//! Every policy sees only the past. Rows that start with `=` know the future and are bounds, not
//! policies. All experts of a visit are needed at once, so they are looked up together and never evict
//! each other. The cache size is a share of all experts of the model. Counting starts when the cache is
//! full for the first time: until then no policy has made a decision.
//!
//! `--set budget` takes 40 % of the cache away and gives it back every 10,000 visits, as a phone does
//! when other apps need memory.
//!
//! With `CHATS=1` in the environment, each row ends with the misses of every chat, for statistics.

mod policies;

use std::collections::HashMap;
use std::fs::File;
use std::io::BufReader;
use std::sync::Mutex;

use lithium_moe::sim::Trace;

const HALF_LIVES: [f64; 10] = [
    2.0,
    4.0,
    8.0,
    16.0,
    32.0,
    64.0,
    128.0,
    256.0,
    1024.0,
    f64::INFINITY,
];

/// A visit with experts as indices into one array for the whole model.
pub struct Event {
    pub layer: usize,
    pub keys: Vec<usize>,
    pub counts: Vec<f64>,
    pub tokens: f64,
    /// Evaluation that the visit belongs to.
    pub batch: usize,
}

pub struct Load {
    pub events: Vec<Event>,
    pub layers: usize,
    /// Experts of a layer.
    pub width: usize,
    pub parts: Vec<(usize, String)>,
    /// Tokens of each evaluation.
    pub batches: Vec<Vec<i32>>,
}

impl Load {
    fn new(t: &Trace) -> Self {
        let mut layers: Vec<u16> = t.visits.iter().map(|v| v.layer).collect();
        layers.sort_unstable();
        layers.dedup();
        let seen = t.visits.iter().flat_map(|v| &v.experts).max();
        let width = t
            .capacity()
            .div_ceil(layers.len())
            .max(seen.map_or(0, |&e| usize::from(e) + 1));
        let index: HashMap<u16, usize> = layers.iter().enumerate().map(|(i, &l)| (l, i)).collect();
        let used = t.visits.iter().map(|v| v.experts.len()).min().unwrap_or(1) as f64;
        let mut batch = 0;
        let events = t.visits.iter().enumerate().map(|(i, v)| {
            while t.batches.get(batch + 1).is_some_and(|b| b.0 <= i) {
                batch += 1;
            }
            let layer = index[&v.layer];
            let counts: Vec<f64> = match v.counts.as_slice() {
                [] => vec![1.0; v.experts.len()],
                c => c.iter().map(|&c| f64::from(c)).collect(),
            };
            let key = |&e: &u16| layer * width + usize::from(e);
            Event {
                layer,
                keys: v.experts.iter().map(key).collect(),
                tokens: (counts.iter().sum::<f64>() / used).max(1.0),
                counts,
                batch,
            }
        });
        Self {
            events: events.collect(),
            layers: layers.len(),
            width,
            parts: t.marks.clone(),
            batches: t.batches.iter().map(|b| b.1.clone()).collect(),
        }
    }
    pub fn keys(&self) -> usize {
        self.layers * self.width
    }
}

pub trait Policy {
    fn name(&self) -> String;
    /// Learn from visit `i` before its experts are looked up. `missing` are those not in the cache.
    fn visit(&mut self, load: &Load, i: usize, missing: &[usize]);
    /// The lowest score is evicted first.
    fn score(&self, key: usize) -> f64;
    fn evicted(&mut self, _key: usize) {}
}

pub struct Cache {
    present: Vec<bool>,
    needed: Vec<bool>,
    items: Vec<usize>,
    slots: usize,
    scratch: Vec<(f64, usize)>,
}

impl Cache {
    pub fn new(keys: usize, slots: usize) -> Self {
        Self {
            present: vec![false; keys],
            needed: vec![false; keys],
            items: Vec::new(),
            slots,
            scratch: Vec::new(),
        }
    }
    pub fn holds(&self, k: usize) -> bool {
        self.present[k]
    }
    pub fn missing(&self, e: &Event) -> Vec<usize> {
        let absent = |k: &usize| !self.present[*k];
        e.keys.iter().copied().filter(absent).collect()
    }
    /// Make room for `missing` and insert it. Returns the victims.
    pub fn admit(
        &mut self,
        e: &Event,
        missing: &[usize],
        score: impl Fn(usize) -> f64,
    ) -> Vec<usize> {
        let over = (self.items.len() + missing.len()).saturating_sub(self.slots);
        let mut out = Vec::new();
        if over > 0 {
            e.keys.iter().for_each(|&k| self.needed[k] = true);
            let free = self.items.iter().filter(|&&k| !self.needed[k]);
            self.scratch.clear();
            self.scratch.extend(free.map(|&k| (score(k), k)));
            e.keys.iter().for_each(|&k| self.needed[k] = false);
            if over < self.scratch.len() {
                self.scratch.select_nth_unstable_by(over - 1, |a, b| {
                    a.0.total_cmp(&b.0).then(a.1.cmp(&b.1))
                });
            }
            out.extend(self.scratch.iter().take(over).map(|x| x.1));
            out.iter().for_each(|&k| self.present[k] = false);
            let present = &self.present;
            self.items.retain(|&k| present[k]);
        }
        for &k in missing {
            self.present[k] = true;
            self.items.push(k);
        }
        out
    }
}

struct Run {
    misses: Vec<u32>,
    full_at: usize,
}

fn run(load: &Load, slots: impl Fn(usize) -> usize, p: &mut dyn Policy) -> Run {
    let mut cache = Cache::new(load.keys(), slots(0));
    let mut out = Run {
        misses: Vec::with_capacity(load.events.len()),
        full_at: load.events.len(),
    };
    for (i, e) in load.events.iter().enumerate() {
        cache.slots = slots(i);
        let missing = cache.missing(e);
        p.visit(load, i, &missing);
        out.misses.push(missing.len() as u32);
        let victims = cache.admit(e, &missing, |k| p.score(k));
        if !victims.is_empty() {
            out.full_at = out.full_at.min(i);
        }
        victims.into_iter().for_each(|k| p.evicted(k));
    }
    out
}

/// Knows the future: evicts what is needed last.
struct Belady {
    uses: Vec<Vec<usize>>,
    at: usize,
}

impl Belady {
    fn new(load: &Load) -> Self {
        let mut uses = vec![Vec::new(); load.keys()];
        for (i, e) in load.events.iter().enumerate() {
            e.keys.iter().for_each(|&k| uses[k].push(i));
        }
        Self { uses, at: 0 }
    }
}

impl Policy for Belady {
    fn name(&self) -> String {
        "= Belady".into()
    }
    fn visit(&mut self, _: &Load, i: usize, _: &[usize]) {
        self.at = i;
    }
    fn score(&self, k: usize) -> f64 {
        let u = &self.uses[k];
        let next = u.get(u.partition_point(|&x| x <= self.at));
        next.map_or(f64::NEG_INFINITY, |&n| -(n as f64))
    }
}

fn evaluate(load: &Load, slots: usize, set: &str) -> Vec<String> {
    let n = load.events.len();
    let widest = load.events.iter().map(|e| e.keys.len()).max().unwrap_or(0);
    let room = |i: usize| {
        if set == "budget" && i / 10_000 % 2 == 1 {
            (slots * 6 / 10).max(widest)
        } else {
            slots
        }
    };
    let belady = run(load, room, &mut Belady::new(load));
    let from = belady.full_at;
    let count =
        |r: &Run, a: usize, b: usize| -> u64 { r.misses[a..b].iter().map(|&m| u64::from(m)).sum() };
    let lookups: usize = load.events[from..].iter().map(|e| e.keys.len()).sum();
    let percent = |misses: u64| 100.0 * misses as f64 / lookups.max(1) as f64;

    let mut rows: Vec<(String, u64)> = Vec::new();
    // The half-life of 16 is always there: it is what the others are compared with.
    let all = ["all", "fixed", "final", "final2"].contains(&set);
    let fixed: Vec<Run> = HALF_LIVES
        .iter()
        .filter(|&&h| all || h == 16.0)
        .map(|&h| {
            let mut p = policies::Rate::new(load, h, policies::Batch::AsOne);
            let r = run(load, room, &mut p);
            rows.push((p.name(), count(&r, from, n)));
            r
        })
        .collect();
    let base = rows[if all { 3 } else { 0 }].1;
    let best = rows.iter().map(|r| r.1).min().unwrap_or(0);
    if all {
        rows.push(("= Best fixed".into(), best));
    }
    // The best half-life of each part, as if one could switch at no cost.
    let mut bounds = vec![from];
    for w in load.parts.windows(2) {
        if w[0].1 != w[1].1 && w[1].0 > from {
            bounds.push(w[1].0);
        }
    }
    bounds.push(n);
    let part = |w: &[usize]| fixed.iter().map(|r| count(r, w[0], w[1])).min();
    let per_part = bounds.windows(2).filter_map(part).sum();
    if all {
        rows.push(("= Best per part".into(), per_part));
    }
    let mut chats: HashMap<String, String> = HashMap::new();
    let mut per_chat = |name: &str, r: &Run| {
        let mut at: Vec<usize> = load
            .parts
            .iter()
            .map(|p| p.0)
            .filter(|&i| i > from)
            .collect();
        at.push(n);
        let misses = at.windows(2).map(|w| count(r, w[0], w[1]).to_string());
        chats.insert(name.into(), misses.collect::<Vec<_>>().join(","));
    };
    per_chat("Rate 16", &fixed[if all { 3 } else { 0 }]);
    for mut p in policies::candidates(load, slots, set) {
        let r = run(load, room, p.as_mut());
        rows.push((p.name(), count(&r, from, n)));
        per_chat(&p.name(), &r);
    }
    let floor = count(&belady, from, n);
    rows.push(("= Belady".into(), floor));
    rows.into_iter()
        .map(|(name, m)| {
            let closed = 100.0 * (base as f64 - m as f64) / (base as f64 - floor as f64).max(1e-9);
            let ratio = m as f64 / (base as f64).max(1e-9);
            let row = format!("{name}\t{:.3}\t{ratio:.4}\t{closed:.1}", percent(m));
            match (std::env::var_os("CHATS"), chats.get(&name)) {
                (Some(_), Some(c)) => format!("{row}\t{c}"),
                _ => row,
            }
        })
        .collect()
}

fn main() {
    let mut sizes = vec![20, 35, 50, 65];
    let mut files = Vec::new();
    let mut set = "all".to_owned();
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--sizes" => {
                let list = args.next().expect("--sizes needs a list");
                sizes = list
                    .split(',')
                    .map(|s| s.parse().expect("a percentage"))
                    .collect();
            }
            "--set" => set = args.next().expect("--set needs a name"),
            _ => files.push(a),
        }
    }
    println!("trace\tcache\tpolicy\tmiss_percent\tagainst_rate16\tgap_closed");
    let jobs: Vec<(String, usize)> = files
        .iter()
        .flat_map(|f| sizes.iter().map(move |&z| (f.clone(), z)))
        .collect();
    let jobs = Mutex::new(jobs.into_iter());
    std::thread::scope(|s| {
        for _ in 0..5 {
            s.spawn(|| {
                loop {
                    let job = jobs.lock().expect("no panic").next();
                    let Some((f, size)) = job else { break };
                    let t = Trace::read(BufReader::new(File::open(&f).expect("open trace")));
                    let load = Load::new(&t.expect("a trace"));
                    let widest = load.events.iter().map(|e| e.keys.len()).max().unwrap_or(0);
                    let slots = (load.keys() * size / 100).max(widest);
                    let name = f.rsplit(['/', '\\']).next().unwrap_or(&f);
                    let name = name.trim_end_matches(".txt");
                    let lines = evaluate(&load, slots, &set);
                    let text: String = lines
                        .iter()
                        .map(|l| format!("{name}\t{size}\t{l}\n"))
                        .collect();
                    print!("{text}");
                }
            });
        }
    });
}
