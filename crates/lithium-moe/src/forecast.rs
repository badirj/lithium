//! When will an expert be used again?
//!
//! Layers run in a fixed order, so the time until a layer runs again is known. Whether it then chooses
//! a certain expert is a guess, and a good guess mixes what happened in the last few tokens with what
//! has been usual for a long time. This one adds up the log odds of the use rates over several
//! half-lives. The weights are constants: learning them while the model runs was not better.
//!
//! What does adapt is whether prompts count. Usually the experts of a prompt say a lot about those of
//! the answer, but not for every model and language. So there are two forecasts, with and without prompts.
//! Every visit of a layer shows for all of its experts, cached or not, which forecast was closer, and
//! the better one of late decides.
//!
//! See docs/research/adaptive-cache.md for the experiments.

/// Half-lives in tokens, and the weight of each use rate.
const RATES: [(f64, f64); N] = [(1.0, 0.12), (16.0, 0.23), (64.0, 0.34), (256.0, 0.20)];
const N: usize = 4;
/// Layer visits after which an old comparison of the two forecasts counts half.
const MEMORY: f64 = 2000.0;

/// A visit of one layer.
pub(crate) struct Visit<'a> {
    pub layer: usize,
    /// Where the experts of the layer start in arrays over all layers, and their number.
    pub first: usize,
    pub width: usize,
    /// Used experts in ascending order.
    pub experts: &'a [u16],
    /// How many tokens chose each of them; empty means one each.
    pub counts: &'a [u32],
    pub tokens: u32,
}

pub(crate) struct Forecast {
    with_prompts: Rates,
    without_prompts: Rates,
    /// Decayed difference of the log losses. Not negative: learning from prompts was no worse.
    lead: f64,
}

impl Forecast {
    pub fn new(shape: &[(u16, usize)]) -> Self {
        Self {
            with_prompts: Rates::new(shape),
            without_prompts: Rates::new(shape),
            lead: 0.0,
        }
    }

    pub fn visit(&mut self, v: &Visit) {
        self.lead *= 0.5f64.powf(1.0 / MEMORY);
        if v.tokens == 1 {
            self.lead += self.without_prompts.loss(v) - self.with_prompts.loss(v);
            self.without_prompts.learn(v);
        }
        self.with_prompts.learn(v);
    }

    /// Expected wait of an expert after the next visit of its layer, in layer steps.
    pub fn wait(&self, expert: usize) -> f64 {
        let rates = if self.lead >= 0.0 {
            &self.with_prompts
        } else {
            &self.without_prompts
        };
        let chance = rates.chance[expert];
        rates.mass.len() as f64 * (1.0 - chance) / chance
    }
}

struct Rates {
    /// Use rate per half-life, not yet divided by `mass`.
    rates: Vec<[f64; N]>,
    /// Weight of all visits so far, per layer.
    mass: Vec<[f64; N]>,
    /// Estimated chance that the next token uses the expert. Never 0 or 1.
    chance: Vec<f64>,
}

impl Rates {
    fn new(shape: &[(u16, usize)]) -> Self {
        let experts = shape.iter().map(|s| s.1).sum();
        Self {
            rates: vec![[0.0; N]; experts],
            mass: vec![[0.0; N]; shape.len()],
            chance: vec![chance(&[0.0; N], &[0.0; N]); experts],
        }
    }

    /// How surprising a visit with a single token is.
    fn loss(&self, v: &Visit) -> f64 {
        let mut used = v.experts.iter().map(|&e| usize::from(e)).peekable();
        let chance = &self.chance[v.first..v.first + v.width];
        let losses = chance.iter().enumerate().map(|(e, p)| {
            let p = p.clamp(0.002, 0.998);
            let hit = used.next_if_eq(&e).is_some();
            -if hit { p } else { 1.0 - p }.ln()
        });
        losses.sum()
    }

    /// A batch of tokens counts as that many visits, each with the average use.
    fn learn(&mut self, v: &Visit) {
        let range = v.first..v.first + v.width;
        let rates = &mut self.rates[range.clone()];
        let mass = &mut self.mass[v.layer];
        let tokens = f64::from(v.tokens);
        for (h, (half_life, _)) in RATES.into_iter().enumerate() {
            let decay = 0.5f64.powf(1.0 / half_life);
            let keep = decay.powf(tokens);
            let added = (1.0 - keep) / (1.0 - decay);
            mass[h] = mass[h] * keep + added;
            rates.iter_mut().for_each(|r| r[h] *= keep);
            for (i, &e) in v.experts.iter().enumerate() {
                let count = v.counts.get(i).copied().unwrap_or(1);
                rates[usize::from(e)][h] += added * f64::from(count) / tokens;
            }
        }
        for (c, rate) in self.chance[range].iter_mut().zip(rates) {
            *c = chance(rate, mass);
        }
    }
}

fn chance(rate: &[f64; N], mass: &[f64; N]) -> f64 {
    let log_odds = |h: usize| {
        let p = (rate[h] / mass[h].max(1.0)).clamp(0.002, 0.998);
        RATES[h].1 * (p / (1.0 - p)).ln()
    };
    1.0 / (1.0 + (-(0..N).map(log_odds).sum::<f64>()).exp())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn visit<'a>(experts: &'a [u16], counts: &'a [u32], tokens: u32) -> Visit<'a> {
        Visit {
            layer: 0,
            first: 0,
            width: 3,
            experts,
            counts,
            tokens,
        }
    }

    #[test]
    fn orders_experts_by_their_real_use() {
        let mut f = Forecast::new(&[(0, 3), (1, 3)]);
        for i in 0..200 {
            let used: &[u16] = if i % 2 == 0 { &[0, 1] } else { &[0] };
            f.visit(&visit(used, &[], 1));
        }
        assert!(f.wait(0) < f.wait(1) && f.wait(1) < f.wait(2));
        assert!((0..3).all(|e| f.wait(e).is_finite() && f.wait(e) >= 0.0));
    }

    #[test]
    fn a_batch_counts_as_many_tokens() {
        let mut batch = Forecast::new(&[(0, 3)]);
        let mut single = Forecast::new(&[(0, 3)]);
        batch.visit(&visit(&[0, 1], &[10, 10], 10));
        (0..10).for_each(|_| single.visit(&visit(&[0, 1], &[], 1)));
        assert!((batch.wait(0) - single.wait(0)).abs() < 1e-9);
        batch.visit(&visit(&[0, 1], &[1, 9], 10));
        assert!(batch.wait(0) > batch.wait(1));
    }

    #[test]
    fn stops_believing_prompts_that_mislead() {
        let mut f = Forecast::new(&[(0, 3)]);
        for _ in 0..20 {
            f.visit(&visit(&[2], &[50], 50));
            (0..5).for_each(|_| f.visit(&visit(&[0], &[], 1)));
        }
        f.visit(&visit(&[2], &[50], 50));
        assert!(f.lead < 0.0 && f.wait(0) < f.wait(2));
    }
}
