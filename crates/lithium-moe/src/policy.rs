use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use crate::forecast::{Forecast, Visit};

/// Expert `expert` of layer `layer`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct ExpertKey {
    pub layer: u16,
    pub expert: u16,
}

/// Which resident expert to evict. `Layer*` variants first pick the layer that is furthest above
/// its equal share of the cache and then a victim inside it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum PolicyKind {
    /// Least recently used.
    Lru,
    /// Least frequently used since the start.
    Lfu,
    /// Lowest exponentially decayed use rate: frequency that forgets.
    Lfru,
    /// Longest expected time until the next use. The chance of a use is learned while the model runs.
    Forecast,
    LayerLru,
    LayerLfru,
}

impl PolicyKind {
    pub const ALL: [Self; 6] = [
        Self::Lru,
        Self::Lfu,
        Self::Lfru,
        Self::Forecast,
        Self::LayerLru,
        Self::LayerLfru,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::Lru => "lru",
            Self::Lfu => "lfu",
            Self::Lfru => "lfru",
            Self::Forecast => "forecast",
            Self::LayerLru => "layer-lru",
            Self::LayerLfru => "layer-lfru",
        }
    }

    fn per_layer(self) -> bool {
        matches!(self, Self::LayerLru | Self::LayerLfru)
    }
}

impl std::str::FromStr for PolicyKind {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        Self::ALL
            .into_iter()
            .find(|p| p.name() == s)
            .ok_or_else(|| format!("unknown cache policy `{s}`"))
    }
}

/// Usage history and victim selection, shared by the live store and the simulator. History is
/// kept for evicted experts too, so an expert that returns is not treated as new.
pub(crate) struct Policy {
    kind: PolicyKind,
    /// Index of each layer and of its first expert in the arrays below.
    layers: HashMap<u16, (usize, usize)>,
    /// Per expert: what decides about eviction, as of the last visit of its layer. See `score`.
    value: Vec<f64>,
    /// Decayed use rate, only for `Lfru`.
    rate: Vec<f64>,
    /// Only for `Forecast`.
    forecast: Forecast,
    /// Counts used experts, for the order of last use.
    tick: u64,
    /// Index of the layer that was visited last.
    current: usize,
}

/// Half of the weight of LFRU's use rate is on the last 16 visits of the layer.
const LFRU_HALF_LIFE: f64 = 16.0;

impl Policy {
    /// `shape` lists the layers with experts in the order in which they run, and their experts.
    pub fn new(kind: PolicyKind, shape: &[(u16, usize)]) -> Self {
        let mut layers = HashMap::new();
        let mut total = 0;
        for (index, &(layer, experts)) in shape.iter().enumerate() {
            layers.insert(layer, (index, total));
            total += experts;
        }
        Self {
            kind,
            layers,
            // Never used: evicted before everything else.
            value: vec![f64::NEG_INFINITY; total],
            rate: vec![0.0; total],
            forecast: Forecast::new(if kind == PolicyKind::Forecast {
                shape
            } else {
                &[]
            }),
            tick: 0,
            current: 0,
        }
    }

    /// `counts` says how many tokens of the evaluation chose each of `experts`; empty means one each.
    /// `width` is the number of experts of the layer and `tokens` the size of the evaluation.
    pub fn visit(
        &mut self,
        layer: u16,
        width: usize,
        experts: &[u16],
        counts: &[u32],
        tokens: u32,
    ) {
        let Some(&(index, first)) = self.layers.get(&layer) else {
            return;
        };
        self.current = index;
        let used = experts.iter().map(|&e| first + usize::from(e));
        match self.kind {
            PolicyKind::Lru | PolicyKind::LayerLru => {
                for k in used {
                    self.tick += 1;
                    self.value[k] = self.tick as f64;
                }
            }
            PolicyKind::Lfu => used.for_each(|k| self.value[k] = self.value[k].max(0.0) + 1.0),
            PolicyKind::Lfru | PolicyKind::LayerLfru => {
                let keep = 0.5f64.powf(1.0 / LFRU_HALF_LIFE);
                let all = first..first + width;
                self.rate[all.clone()].iter_mut().for_each(|r| *r *= keep);
                used.for_each(|k| self.rate[k] += 1.0);
                self.value[all.clone()].copy_from_slice(&self.rate[all]);
            }
            PolicyKind::Forecast => {
                self.forecast.visit(&Visit {
                    layer: index,
                    first,
                    width,
                    experts,
                    counts,
                    tokens,
                });
            }
        }
    }

    /// Lower scores are evicted first.
    fn score(&self, key: ExpertKey) -> f64 {
        let Some(&(index, first)) = self.layers.get(&key.layer) else {
            return f64::NEG_INFINITY;
        };
        let expert = first + usize::from(key.expert);
        if self.kind != PolicyKind::Forecast {
            return self.value[expert];
        }
        // Layer steps until the layer runs again, and then until the expert is wanted.
        let n = self.layers.len();
        let ahead = match (index + n - self.current) % n {
            0 => n,
            d => d,
        };
        -(ahead as f64 + self.forecast.wait(expert))
    }

    /// Choose experts to evict until at least `need` units are free. `resident` yields (key, size);
    /// pinned experts must already be left out of it, and `layer_use` still includes them.
    pub fn victims(
        &self,
        resident: impl Iterator<Item = (ExpertKey, u64)>,
        layer_use: &HashMap<u16, u64>,
        need: u64,
    ) -> Vec<(ExpertKey, u64)> {
        if need == 0 {
            return Vec::new();
        }
        let mut c: Vec<_> = resident.map(|(k, b)| (self.score(k), k, b)).collect();
        let order = |a: &(f64, ExpertKey, u64), b: &(f64, ExpertKey, u64)| {
            a.0.total_cmp(&b.0).then(a.1.cmp(&b.1))
        };
        let mut out = Vec::new();
        let mut freed = 0;
        if !self.kind.per_layer() {
            // Usually a few of thousands are needed: find them first and sort only those.
            let smallest = c.iter().map(|x| x.2).min().unwrap_or(1).max(1);
            let most = need.div_ceil(smallest) as usize;
            if most < c.len() {
                c.select_nth_unstable_by(most - 1, order);
                c.truncate(most);
            }
            c.sort_unstable_by(order);
            for (_, k, b) in c {
                if freed >= need {
                    break;
                }
                freed += b;
                out.push((k, b));
            }
            return out;
        }
        c.sort_unstable_by(order);
        let mut by_layer: HashMap<u16, std::collections::VecDeque<(ExpertKey, u64)>> =
            HashMap::new();
        for (_, k, b) in c {
            by_layer.entry(k.layer).or_default().push_back((k, b));
        }
        let mut in_use = layer_use.clone();
        while freed < need {
            let fullest = by_layer
                .iter()
                .filter(|(_, q)| !q.is_empty())
                .map(|(l, _)| (in_use.get(l).copied().unwrap_or(0), *l))
                .max();
            let Some((_, layer)) = fullest else { break };
            let (k, b) = by_layer
                .get_mut(&layer)
                .and_then(|q| q.pop_front())
                .expect("layer has a candidate");
            if let Some(u) = in_use.get_mut(&layer) {
                *u = u.saturating_sub(b);
            }
            freed += b;
            out.push((k, b));
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn k(layer: u16, expert: u16) -> ExpertKey {
        ExpertKey { layer, expert }
    }

    fn first_victim(
        kind: PolicyKind,
        visits: &[(u16, &[u16])],
        resident: &[ExpertKey],
    ) -> ExpertKey {
        let mut p = Policy::new(kind, &[(0, 16), (1, 16)]);
        for (l, e) in visits {
            p.visit(*l, 16, e, &[], 1);
        }
        let mut layer_use = HashMap::new();
        for r in resident {
            *layer_use.entry(r.layer).or_default() += 1;
        }
        p.victims(resident.iter().map(|&r| (r, 1)), &layer_use, 1)[0].0
    }

    #[test]
    fn policies_pick_different_victims() {
        // Expert 0 is used often but long ago, expert 1 once and recently.
        let mut v: Vec<(u16, &[u16])> = vec![(0, &[0]); 5];
        v.extend([(0u16, &[9u16] as &[u16]); 60]);
        v.push((0, &[1]));
        let r = [k(0, 0), k(0, 1)];
        assert_eq!(first_victim(PolicyKind::Lru, &v, &r), k(0, 0));
        assert_eq!(first_victim(PolicyKind::Lfu, &v, &r), k(0, 1));
        assert_eq!(first_victim(PolicyKind::Lfru, &v, &r), k(0, 0));
    }

    #[test]
    fn layer_policy_evicts_from_the_fullest_layer() {
        let v: [(u16, &[u16]); 2] = [(0, &[0]), (1, &[0, 1])];
        let r = [k(0, 0), k(1, 0), k(1, 1)];
        assert_eq!(first_victim(PolicyKind::Lru, &v, &r), k(0, 0));
        assert_eq!(first_victim(PolicyKind::LayerLru, &v, &r), k(1, 0));
    }
}
