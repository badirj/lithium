//! Offline comparison of cache policies on recorded routing traces.

use std::collections::{HashMap, HashSet};
use std::io::{self, BufRead, Write};

use serde::Serialize;

use crate::policy::{ExpertKey, Policy, PolicyKind};

/// Distinct experts used by one layer in one graph evaluation.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Visit {
    pub layer: u16,
    pub experts: Vec<u16>,
    /// How many tokens of the evaluation chose each expert; empty if every count is one.
    pub counts: Vec<u32>,
    /// The router's score of every expert of the layer; empty if it was not recorded.
    pub scores: Vec<f32>,
}

impl Visit {
    /// Tokens of the evaluation, if every token chooses `per_token` experts.
    fn tokens(&self, per_token: u32) -> u32 {
        if self.counts.is_empty() {
            1
        } else {
            (self.counts.iter().sum::<u32>() / per_token).max(1)
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct Trace {
    /// Experts of the whole model, used or not. 0 in old traces, which do not say.
    pub experts: usize,
    pub visits: Vec<Visit>,
    /// Index of a visit and a label for what starts there, such as a conversation.
    pub marks: Vec<(usize, String)>,
    /// First visit and tokens of each evaluation. They make the text readable: a trace is as private
    /// as the text that it was recorded from.
    pub batches: Vec<(usize, Vec<i32>)>,
}

impl Trace {
    /// One visit per line: `layer:e1,e2*3,...`, where `*3` means that three tokens chose the expert,
    /// then `|s0,s1,...` if router scores were recorded. `# experts N` is the size of the model and
    /// `# mark LABEL` the start of a part. `@t1,t2,...` are the tokens of the evaluation that follows.
    pub fn write(&self, mut w: impl Write) -> io::Result<()> {
        if self.experts > 0 {
            writeln!(w, "# experts {}", self.experts)?;
        }
        let mut marks = self.marks.iter().peekable();
        let mut batches = self.batches.iter().peekable();
        for (i, v) in self.visits.iter().enumerate() {
            while let Some((_, label)) = marks.next_if(|m| m.0 <= i) {
                writeln!(w, "# mark {label}")?;
            }
            while let Some((_, tokens)) = batches.next_if(|b| b.0 <= i) {
                let t: Vec<String> = tokens.iter().map(i32::to_string).collect();
                writeln!(w, "@{}", t.join(","))?;
            }
            let count = |j: usize| v.counts.get(j).copied().unwrap_or(1);
            let e: Vec<String> = v
                .experts
                .iter()
                .enumerate()
                .map(|(j, e)| match count(j) {
                    1 => e.to_string(),
                    n => format!("{e}*{n}"),
                })
                .collect();
            write!(w, "{}:{}", v.layer, e.join(","))?;
            if !v.scores.is_empty() {
                let s: Vec<String> = v.scores.iter().map(|s| format!("{s:.4e}")).collect();
                write!(w, "|{}", s.join(","))?;
            }
            writeln!(w)?;
        }
        Ok(())
    }

    pub fn read(r: impl BufRead) -> io::Result<Self> {
        let bad = |line: &str| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("bad trace line `{line}`"),
            )
        };
        let mut out = Self::default();
        for line in r.lines() {
            let line = line?;
            if let Some(note) = line.strip_prefix('#') {
                match note.trim().split_once(' ') {
                    Some(("experts", n)) => out.experts = n.parse().map_err(|_| bad(&line))?,
                    Some(("mark", label)) => out.marks.push((out.visits.len(), label.into())),
                    _ => {}
                }
                continue;
            }
            if let Some(tokens) = line.strip_prefix('@') {
                let tokens: Result<_, _> = tokens.split(',').map(str::parse).collect();
                out.batches
                    .push((out.visits.len(), tokens.map_err(|_| bad(&line))?));
                continue;
            }
            let (layer, rest) = line.split_once(':').ok_or_else(|| bad(&line))?;
            let (experts, scores) = rest.split_once('|').unwrap_or((rest, ""));
            let (mut ids, mut counts) = (Vec::new(), Vec::new());
            for item in experts.split(',') {
                let (e, n) = item.split_once('*').unwrap_or((item, "1"));
                ids.push(e.parse().map_err(|_| bad(&line))?);
                counts.push(n.parse().map_err(|_| bad(&line))?);
            }
            if counts.iter().all(|&n| n == 1) {
                counts.clear();
            }
            out.visits.push(Visit {
                layer: layer.parse().map_err(|_| bad(&line))?,
                experts: ids,
                counts,
                scores: scores
                    .split(',')
                    .filter(|s| !s.is_empty())
                    .map(|s| s.parse().map_err(|_| bad(&line)))
                    .collect::<io::Result<_>>()?,
            });
        }
        Ok(out)
    }

    /// Experts that a full cache would hold: all of the model, or, for old traces, those that occur.
    pub fn capacity(&self) -> usize {
        self.experts.max(self.distinct_experts())
    }

    /// Experts that each token uses in a layer. A constant of the model, read off the smallest visit.
    fn per_token(&self) -> u32 {
        let sizes = self.visits.iter().map(|v| v.experts.len());
        sizes.min().unwrap_or(1).max(1) as u32
    }

    /// Layers in the order in which they run, each with the largest number of experts that a layer has.
    fn shape(&self) -> Vec<(u16, usize)> {
        let mut layers: Vec<u16> = self.visits.iter().map(|v| v.layer).collect();
        layers.sort_unstable();
        layers.dedup();
        let seen = self.visits.iter().flat_map(|v| &v.experts).max();
        let width =
            (self.experts / layers.len().max(1)).max(seen.map_or(0, |&e| usize::from(e) + 1));
        layers.into_iter().map(|l| (l, width)).collect()
    }

    pub fn distinct_experts(&self) -> usize {
        self.keys().map(|(_, k)| k).collect::<HashSet<_>>().len()
    }

    fn keys(&self) -> impl Iterator<Item = (usize, ExpertKey)> + '_ {
        self.visits.iter().enumerate().flat_map(|(i, v)| {
            v.experts.iter().map(move |&expert| {
                (
                    i,
                    ExpertKey {
                        layer: v.layer,
                        expert,
                    },
                )
            })
        })
    }
}

#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct SimResult {
    pub lookups: u64,
    pub hits: u64,
}

impl SimResult {
    pub fn hit_rate(&self) -> f64 {
        self.hits as f64 / self.lookups.max(1) as f64
    }
}

/// Replay `trace` with room for `slots` experts. Lookups in the first `warmup` visits train the
/// policy but are not counted.
pub fn simulate(trace: &Trace, kind: PolicyKind, slots: usize, warmup: usize) -> SimResult {
    let shape = trace.shape();
    let width = shape.first().map_or(0, |s| s.1);
    let per_token = trace.per_token();
    let mut policy = Policy::new(kind, &shape);
    let mut resident: HashSet<ExpertKey> = HashSet::new();
    let mut layer_use: HashMap<u16, u64> = HashMap::new();
    let mut out = SimResult::default();
    for (i, v) in trace.visits.iter().enumerate() {
        policy.visit(v.layer, width, &v.experts, &v.counts, v.tokens(per_token));
        let need: HashSet<ExpertKey> = v
            .experts
            .iter()
            .map(|&expert| ExpertKey {
                layer: v.layer,
                expert,
            })
            .collect();
        let missing: Vec<_> = need.difference(&resident).copied().collect();
        if i >= warmup {
            out.lookups += need.len() as u64;
            out.hits += (need.len() - missing.len()) as u64;
        }
        let over = (resident.len() + missing.len()).saturating_sub(slots) as u64;
        let candidates = resident.difference(&need).map(|&k| (k, 1));
        for (k, _) in policy.victims(candidates, &layer_use, over) {
            resident.remove(&k);
            *layer_use.entry(k.layer).or_default() -= 1;
        }
        for k in missing {
            resident.insert(k);
            *layer_use.entry(k.layer).or_default() += 1;
        }
    }
    out
}

/// Belady's optimal policy: evict the expert whose next use is furthest away. No online policy can
/// do better, so this shows how much is left to gain.
pub fn simulate_optimal(trace: &Trace, slots: usize, warmup: usize) -> SimResult {
    let mut uses: HashMap<ExpertKey, Vec<usize>> = HashMap::new();
    for (i, k) in trace.keys() {
        uses.entry(k).or_default().push(i);
    }
    let next_use = |k: &ExpertKey, now: usize| {
        let u = &uses[k];
        u.get(u.partition_point(|&x| x <= now))
            .copied()
            .unwrap_or(usize::MAX)
    };
    let mut resident: HashSet<ExpertKey> = HashSet::new();
    let mut out = SimResult::default();
    for (i, v) in trace.visits.iter().enumerate() {
        let need: HashSet<ExpertKey> = v
            .experts
            .iter()
            .map(|&expert| ExpertKey {
                layer: v.layer,
                expert,
            })
            .collect();
        let hits = need.intersection(&resident).count();
        if i >= warmup {
            out.lookups += need.len() as u64;
            out.hits += hits as u64;
        }
        let over = (resident.len() + need.len() - hits).saturating_sub(slots);
        if over > 0 {
            let mut c: Vec<_> = resident
                .difference(&need)
                .map(|k| (next_use(k, i), *k))
                .collect();
            c.sort_unstable_by(|a, b| b.cmp(a));
            for (_, k) in c.into_iter().take(over) {
                resident.remove(&k);
            }
        }
        resident.extend(need);
    }
    out
}

/// How well the experts of a visit can be guessed one layer ahead.
#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct PredictionResult {
    /// Share of used experts among the guesses (guess count = experts used).
    pub recall_all: f64,
    /// Share of cache misses that a prefetcher would have caught.
    pub recall_misses: f64,
}

/// Predict each visit from the experts of the previous layer, using co-activation counts learned
/// online, and measure how many of the misses of a `slots`-sized cache it would cover.
pub fn simulate_prediction(
    trace: &Trace,
    kind: PolicyKind,
    slots: usize,
    warmup: usize,
) -> PredictionResult {
    let mut co: HashMap<(ExpertKey, u16), u32> = HashMap::new();
    let shape = trace.shape();
    let width = shape.first().map_or(0, |s| s.1);
    let per_token = trace.per_token();
    let mut policy = Policy::new(kind, &shape);
    let mut resident: HashSet<ExpertKey> = HashSet::new();
    let mut layer_use: HashMap<u16, u64> = HashMap::new();
    let (mut used, mut found, mut misses, mut covered) = (0u64, 0u64, 0u64, 0u64);
    let n_experts = trace.keys().map(|(_, k)| k.expert).max().unwrap_or(0) + 1;
    for (i, v) in trace.visits.iter().enumerate() {
        let need: HashSet<u16> = v.experts.iter().copied().collect();
        let key = |expert| ExpertKey {
            layer: v.layer,
            expert,
        };
        let previous = i
            .checked_sub(1)
            .map(|p| &trace.visits[p])
            .filter(|p| v.layer > 0 && p.layer + 1 == v.layer);
        if let Some(p) = previous {
            let votes = |e: u16| -> u32 {
                p.experts
                    .iter()
                    .filter_map(|&pe| {
                        co.get(&(
                            ExpertKey {
                                layer: p.layer,
                                expert: pe,
                            },
                            e,
                        ))
                    })
                    .sum()
            };
            let mut ranked: Vec<(u32, u16)> = (0..n_experts).map(|e| (votes(e), e)).collect();
            ranked.sort_unstable_by(|a, b| b.cmp(a));
            let all: HashSet<u16> = ranked.iter().take(need.len()).map(|x| x.1).collect();
            // A prefetcher only spends reads on experts that are not resident.
            let absent: HashSet<u16> = ranked
                .iter()
                .map(|x| x.1)
                .filter(|&e| !resident.contains(&key(e)))
                .take(
                    need.iter()
                        .filter(|&&e| !resident.contains(&key(e)))
                        .count(),
                )
                .collect();
            if i >= warmup {
                used += need.len() as u64;
                found += need.intersection(&all).count() as u64;
                for &e in need.iter().filter(|&&e| !resident.contains(&key(e))) {
                    misses += 1;
                    covered += u64::from(absent.contains(&e));
                }
            }
            for &pe in &p.experts {
                for &e in &need {
                    *co.entry((
                        ExpertKey {
                            layer: p.layer,
                            expert: pe,
                        },
                        e,
                    ))
                    .or_default() += 1;
                }
            }
        }
        policy.visit(v.layer, width, &v.experts, &v.counts, v.tokens(per_token));
        let missing: Vec<_> = need
            .iter()
            .map(|&e| key(e))
            .filter(|k| !resident.contains(k))
            .collect();
        let over = (resident.len() + missing.len()).saturating_sub(slots) as u64;
        let candidates: Vec<_> = resident
            .iter()
            .filter(|k| k.layer != v.layer || !need.contains(&k.expert))
            .map(|&k| (k, 1))
            .collect();
        for (k, _) in policy.victims(candidates.into_iter(), &layer_use, over) {
            resident.remove(&k);
            *layer_use.entry(k.layer).or_default() -= 1;
        }
        for k in missing {
            resident.insert(k);
            *layer_use.entry(k.layer).or_default() += 1;
        }
    }
    PredictionResult {
        recall_all: found as f64 / used.max(1) as f64,
        recall_misses: covered as f64 / misses.max(1) as f64,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two layers, a skewed pseudo-random choice of 2 of 8 experts.
    fn trace() -> Trace {
        let mut x = 88_172_645_463_325_252u64;
        let mut next = |n: u64| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x % n
        };
        let visits = (0..2000)
            .map(|i| {
                let a = next(8).min(next(8)) as u16;
                let b = (a + 1 + next(7) as u16) % 8;
                Visit {
                    layer: i % 2,
                    experts: vec![a, b],
                    counts: if i % 3 == 0 { vec![1, 4] } else { Vec::new() },
                    scores: vec![0.5, 0.25],
                }
            })
            .collect();
        Trace {
            experts: 24,
            visits,
            marks: vec![(0, "first part".into()), (700, "second".into())],
            batches: vec![(0, vec![5]), (2, vec![7, 8])],
        }
    }

    #[test]
    fn optimal_is_an_upper_bound_and_grows_with_slots() {
        let t = trace();
        let mut last = 0.0;
        for slots in [2, 4, 8, 12] {
            let best = simulate_optimal(&t, slots, 100).hit_rate();
            assert!(best >= last);
            last = best;
            for p in PolicyKind::ALL {
                let r = simulate(&t, p, slots, 100).hit_rate();
                assert!(r <= best + 1e-9, "{} beats optimal", p.name());
            }
        }
        assert_eq!(simulate(&t, PolicyKind::Lru, 16, 100).hit_rate(), 1.0);
    }

    #[test]
    fn traces_round_trip() {
        let t = trace();
        let mut b = Vec::new();
        t.write(&mut b).unwrap();
        let r = Trace::read(&b[..]).unwrap();
        assert_eq!(
            (&r.visits, &r.marks, &r.batches, r.experts),
            (&t.visits, &t.marks, &t.batches, t.experts)
        );
        assert_eq!((t.distinct_experts(), t.capacity()), (16, 24));
        // The format before 2026-12-28 had only visits.
        assert_eq!(Trace::read(&b"0:1,2\n"[..]).unwrap().capacity(), 2);
        assert!(Trace::read(&b"1;2"[..]).is_err());
    }

    #[test]
    fn a_deterministic_transition_is_predicted() {
        let visits = (0..400u16)
            .map(|i| Visit {
                layer: i % 2,
                experts: vec![(i / 2) % 4],
                ..Default::default()
            })
            .collect();
        let t = Trace {
            visits,
            ..Default::default()
        };
        let r = simulate_prediction(&t, PolicyKind::Lru, 2, 100);
        assert!(r.recall_all > 0.99, "{r:?}");
    }
}
