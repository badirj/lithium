use std::collections::HashMap;

use serde::{Deserialize, Serialize};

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
    LayerLru,
    LayerLfru,
}

impl PolicyKind {
    pub const ALL: [Self; 5] = [
        Self::Lru,
        Self::Lfu,
        Self::Lfru,
        Self::LayerLru,
        Self::LayerLfru,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::Lru => "lru",
            Self::Lfu => "lfu",
            Self::Lfru => "lfru",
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

#[derive(Clone, Copy, Default)]
struct Usage {
    count: u64,
    /// Decayed use rate as of layer visit `seen`.
    rate: f64,
    /// Visit of the own layer at which the expert was last used.
    seen: u64,
    /// Global order of the last use.
    tick: u64,
}

/// Usage history and victim selection, shared by the live store and the simulator. History is
/// kept for evicted experts too, so an expert that returns is not treated as new.
pub(crate) struct Policy {
    kind: PolicyKind,
    decay: f64,
    usage: HashMap<ExpertKey, Usage>,
    visits: HashMap<u16, u64>,
    tick: u64,
}

impl Policy {
    pub fn new(kind: PolicyKind) -> Self {
        Self {
            kind,
            // Half of the weight is on the last 16 visits of the layer.
            decay: 0.5f64.powf(1.0 / 16.0),
            usage: HashMap::new(),
            visits: HashMap::new(),
            tick: 0,
        }
    }

    pub fn visit(&mut self, layer: u16, experts: &[u16]) {
        let v = self.visits.entry(layer).or_default();
        *v += 1;
        for &expert in experts {
            self.tick += 1;
            let u = self.usage.entry(ExpertKey { layer, expert }).or_default();
            u.rate = u.rate * self.decay.powf((*v - u.seen) as f64) + 1.0;
            u.count += 1;
            u.seen = *v;
            u.tick = self.tick;
        }
    }

    /// Lower scores are evicted first.
    fn score(&self, key: ExpertKey) -> f64 {
        let Some(u) = self.usage.get(&key) else {
            return -1.0;
        };
        match self.kind {
            PolicyKind::Lru | PolicyKind::LayerLru => u.tick as f64,
            PolicyKind::Lfu => u.count as f64,
            PolicyKind::Lfru | PolicyKind::LayerLfru => {
                let v = self.visits.get(&key.layer).copied().unwrap_or(0);
                u.rate * self.decay.powf((v - u.seen) as f64)
            }
        }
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
        c.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        let mut out = Vec::new();
        let mut freed = 0;
        if !self.kind.per_layer() {
            for (_, k, b) in c {
                if freed >= need {
                    break;
                }
                freed += b;
                out.push((k, b));
            }
            return out;
        }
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
        let mut p = Policy::new(kind);
        for (l, e) in visits {
            p.visit(*l, e);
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
