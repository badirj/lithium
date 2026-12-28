//! When will an expert be used again?
//!
//! Layers run in a fixed order, so the time until a layer runs again is known. Whether it then chooses
//! a certain expert is a guess, and a good guess mixes what happened in the last few tokens with what
//! has been usual for a long time. This one adds up the log odds of the use rates over several
//! half-lives.
//!
//! The weights are constants. They were learned online on Granite 3.1 1B, and a version that goes on
//! learning while the model runs was not better on other models: see docs/research/adaptive-cache.md.

/// Half-lives in tokens, and the weight of each use rate.
const RATES: [(f64, f64); N] = [(1.0, 0.12), (16.0, 0.23), (64.0, 0.34), (256.0, 0.20)];
const N: usize = 4;

pub(crate) struct Forecast {
    /// Use rate per half-life, not yet divided by `mass`.
    rates: Vec<[f64; N]>,
    /// Weight of all visits so far, per layer.
    mass: Vec<[f64; N]>,
}

impl Forecast {
    pub fn new(shape: &[(u16, usize)]) -> Self {
        Self {
            rates: vec![[0.0; N]; shape.iter().map(|s| s.1).sum()],
            mass: vec![[0.0; N]; shape.len()],
        }
    }

    /// Learn from one visit of the layer with number `layer`, whose experts start at `first`. Writes for
    /// each expert of the layer minus the expected wait after its next visit, in layer steps.
    ///
    /// A batch of tokens counts as that many visits, each with the average use. `counts` says how many
    /// of the tokens chose each expert; empty means one each.
    pub fn visit(
        &mut self,
        layer: usize,
        first: usize,
        experts: &[u16],
        counts: &[u32],
        tokens: u32,
        wait: &mut [f64],
    ) {
        let layers = self.mass.len() as f64;
        let tokens = f64::from(tokens);
        let rates = &mut self.rates[first..first + wait.len()];
        let mass = &mut self.mass[layer];
        for (h, (half_life, _)) in RATES.into_iter().enumerate() {
            let decay = 0.5f64.powf(1.0 / half_life);
            let keep = decay.powf(tokens);
            let added = (1.0 - keep) / (1.0 - decay);
            mass[h] = mass[h] * keep + added;
            rates.iter_mut().for_each(|r| r[h] *= keep);
            for (i, &e) in experts.iter().enumerate() {
                let count = counts.get(i).copied().unwrap_or(1);
                rates[usize::from(e)][h] += added * f64::from(count) / tokens;
            }
        }
        for (wait, rate) in wait.iter_mut().zip(rates) {
            let odds = |h: usize| RATES[h].1 * log_odds(rate[h] / mass[h].max(1.0));
            let chance = 1.0 / (1.0 + (-(0..N).map(odds).sum::<f64>()).exp());
            *wait = -layers * (1.0 - chance) / chance;
        }
    }
}

fn log_odds(p: f64) -> f64 {
    let p = p.clamp(0.002, 0.998);
    (p / (1.0 - p)).ln()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two layers. In the first, expert 0 is used always, 1 every second time, 2 never.
    #[test]
    fn orders_experts_by_their_real_use() {
        let mut f = Forecast::new(&[(0, 3), (1, 3)]);
        let mut wait = [0.0; 3];
        for i in 0..200 {
            let used: &[u16] = if i % 2 == 0 { &[0, 1] } else { &[0] };
            f.visit(1, 3, &[0], &[], 1, &mut wait);
            f.visit(0, 0, used, &[], 1, &mut wait);
        }
        assert!(wait[0] > wait[1] && wait[1] > wait[2], "{wait:?}");
        assert!(wait.iter().all(|w| w.is_finite() && *w <= 0.0), "{wait:?}");
    }

    #[test]
    fn a_batch_counts_as_many_tokens() {
        let mut batch = Forecast::new(&[(0, 2)]);
        let mut single = Forecast::new(&[(0, 2)]);
        let (mut a, mut b) = ([0.0; 2], [0.0; 2]);
        batch.visit(0, 0, &[0, 1], &[10, 10], 10, &mut a);
        (0..10).for_each(|_| single.visit(0, 0, &[0, 1], &[], 1, &mut b));
        assert!((a[0] - b[0]).abs() < 1e-9, "{a:?} {b:?}");
        batch.visit(0, 0, &[0, 1], &[1, 9], 10, &mut a);
        assert!(a[0] < a[1], "{a:?}");
    }
}
