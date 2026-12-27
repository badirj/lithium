use std::path::Path;

use lithium_core::{Engine, Error, Request};
use serde::{Deserialize, Serialize};

use crate::{Summary, options, prompt};

/// Thread counts that were measured to work best for one model on this device.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Tuned {
    /// Hardware and Lithium version the result is valid for.
    pub fingerprint: String,
    pub threads: u32,
    pub threads_batch: u32,
    pub decode_tok_s: f64,
    pub prefill_tok_s: f64,
}

impl Tuned {
    pub fn load(path: &Path, fingerprint: &str) -> Option<Self> {
        let t: Self = serde_json::from_slice(&std::fs::read(path).ok()?).ok()?;
        (t.fingerprint == fingerprint).then_some(t)
    }
    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        if let Some(d) = path.parent() {
            std::fs::create_dir_all(d)?;
        }
        std::fs::write(path, serde_json::to_vec_pretty(self)?)
    }
    /// Fill in what the caller left open.
    pub fn apply(&self, req: &mut Request) {
        if req.threads.is_none() {
            req.threads = Some(self.threads);
            req.threads_batch = req.threads_batch.or(Some(self.threads_batch));
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct Trial {
    pub threads: u32,
    pub decode_tok_s: Summary,
    pub prefill_tok_s: Summary,
}

/// Fewest threads whose speed is within 3 % of the best. The rest of the gain would cost more
/// energy and heat than it is worth, and small differences are noise.
fn pick(trials: &[Trial], f: impl Fn(&Trial) -> f64) -> (u32, f64) {
    let best = trials.iter().map(&f).fold(0.0, f64::max);
    trials
        .iter()
        .filter(|t| f(t) >= best * 0.97)
        .min_by_key(|t| t.threads)
        .map_or((1, 0.0), |t| (t.threads, f(t)))
}

/// Try thread counts on a loaded model. Rounds are interleaved, so that a slow drift of the machine
/// does not favour the candidate that happened to run first.
pub fn tune(
    engine: &Engine,
    reference: &str,
    req: &Request,
    rounds: u32,
) -> Result<(Tuned, Vec<Trial>), Error> {
    let cpu = &engine.hardware().cpu;
    let mut candidates = vec![
        cpu.performance_cores().div_ceil(2),
        cpu.performance_cores().saturating_sub(1),
        cpu.performance_cores(),
        cpu.physical,
        cpu.logical,
    ];
    candidates.retain(|&n| n > 0);
    candidates.sort_unstable();
    candidates.dedup();

    let model = engine.load(reference, req)?;
    let mut session = model.session()?;
    let p = prompt(&model, 128, 0)?;
    session.generate_tokens(&p, &options(8), &mut |_| true)?;
    let mut samples = vec![(Vec::new(), Vec::new()); candidates.len()];
    for _ in 0..rounds.max(1) {
        for (i, &n) in candidates.iter().enumerate() {
            session.set_threads(n, n);
            session.reset();
            let s = session
                .generate_tokens(&p, &options(24), &mut |_| true)?
                .stats;
            samples[i].0.push(s.decode_tok_s());
            samples[i].1.push(s.prefill_tok_s());
        }
    }
    let trials: Vec<Trial> = candidates
        .iter()
        .zip(samples)
        .map(|(&threads, (d, p))| Trial {
            threads,
            decode_tok_s: Summary::new(d),
            prefill_tok_s: Summary::new(p),
        })
        .collect();
    let (threads, decode_tok_s) = pick(&trials, |t| t.decode_tok_s.median);
    let (threads_batch, prefill_tok_s) = pick(&trials, |t| t.prefill_tok_s.median);
    Ok((
        Tuned {
            fingerprint: engine.hardware().fingerprint(),
            threads,
            threads_batch,
            decode_tok_s,
            prefill_tok_s,
        },
        trials,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefers_fewer_threads_within_noise() {
        let t = |threads, v: f64| Trial {
            threads,
            decode_tok_s: Summary::new(vec![v]),
            prefill_tok_s: Summary::default(),
        };
        let trials = [t(3, 80.0), t(5, 98.0), t(6, 100.0), t(12, 70.0)];
        assert_eq!(pick(&trials, |t| t.decode_tok_s.median), (5, 98.0));
    }
}
