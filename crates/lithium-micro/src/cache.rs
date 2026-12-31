//! A few experts in memory.

/// Which expert leaves when a new one needs its place?
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Eviction {
    /// The one that was not used for the longest time.
    Lru,
    /// The one whose next use is probably the furthest away. Layers run in a fixed order, so that the time
    /// until a layer runs again is known; how often it chooses an expert is counted.
    Forecast,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Stats {
    pub hits: u64,
    pub misses: u64,
}

/// Expert that is needed now, and those that this layer needs after it.
pub(crate) struct Next<'a> {
    pub layer: usize,
    pub chosen: &'a [(usize, f32)],
}

/// Use rates forget half of the past in 16 and in 256 tokens.
const KEEP: [f32; 2] = [0.957_603_3, 0.997_296_1];
const EMPTY: u32 = u32::MAX;

pub(crate) struct Cache<'a> {
    eviction: Eviction,
    layers: usize,
    experts: usize,
    size: usize,
    bytes: &'a mut [u8],
    /// Two use rates for each expert.
    rates: &'a mut [f32],
    /// What a rate would be if every token used the expert.
    mass: [f32; 2],
    owner: &'a mut [u32],
    last_use: &'a mut [u32],
    clock: u32,
    pub stats: Stats,
}

impl<'a> Cache<'a> {
    pub fn floats(layers: usize, experts: usize) -> usize {
        2 * layers * experts
    }

    pub fn words(slots: usize) -> usize {
        2 * slots
    }

    pub fn new(
        eviction: Eviction,
        [layers, experts, size]: [usize; 3],
        bytes: &'a mut [u8],
        rates: &'a mut [f32],
        words: &'a mut [u32],
    ) -> Self {
        rates.fill(0.0);
        let (owner, last_use) = words.split_at_mut(words.len() / 2);
        owner.fill(EMPTY);
        last_use.fill(0);
        Self {
            eviction,
            layers,
            experts,
            size,
            bytes,
            rates,
            mass: [0.0; 2],
            owner,
            last_use,
            clock: 0,
            stats: Stats::default(),
        }
    }

    /// Count which experts a layer chose.
    pub fn visit(&mut self, layer: usize, chosen: &[(usize, f32)]) {
        if layer == 0 {
            for (m, keep) in self.mass.iter_mut().zip(KEEP) {
                *m = *m * keep + 1.0;
            }
        }
        let rates = &mut self.rates[2 * layer * self.experts..][..2 * self.experts];
        for r in rates.as_chunks_mut::<2>().0 {
            r[0] *= KEEP[0];
            r[1] *= KEEP[1];
        }
        for &(e, _) in chosen {
            rates[2 * e] += 1.0;
            rates[2 * e + 1] += 1.0;
        }
    }

    /// Bytes of an expert, read with `read` if they are not in memory.
    pub fn get<E>(
        &mut self,
        expert: usize,
        next: &Next,
        read: impl FnOnce(&mut [u8]) -> Result<(), E>,
    ) -> Result<&[u8], E> {
        let key = (next.layer * self.experts + expert) as u32;
        self.clock += 1;
        let slot = match self.owner.iter().position(|&o| o == key) {
            Some(slot) => {
                self.stats.hits += 1;
                slot
            }
            None => {
                self.stats.misses += 1;
                let slot = self.victim(next);
                // If reading fails, the slot must not count as filled.
                self.owner[slot] = EMPTY;
                read(&mut self.bytes[slot * self.size..][..self.size])?;
                self.owner[slot] = key;
                slot
            }
        };
        self.last_use[slot] = self.clock;
        Ok(&self.bytes[slot * self.size..][..self.size])
    }

    fn victim(&self, next: &Next) -> usize {
        let mut worst = (0, f32::MIN);
        for (slot, &owner) in self.owner.iter().enumerate() {
            if owner == EMPTY {
                return slot;
            }
            let wait = match self.eviction {
                Eviction::Lru => (self.clock - self.last_use[slot]) as f32,
                Eviction::Forecast => self.wait(owner as usize, next),
            };
            if wait > worst.1 {
                worst = (slot, wait);
            }
        }
        worst.0
    }

    /// Expected number of layers until an expert is used.
    fn wait(&self, key: usize, next: &Next) -> f32 {
        let (layer, expert) = (key / self.experts, key % self.experts);
        if layer == next.layer && next.chosen.iter().any(|c| c.0 == expert) {
            return 0.0;
        }
        let ahead = (layer + self.layers - next.layer - 1) % self.layers + 1;
        let rate = |i: usize| self.rates[2 * key + i] / self.mass[i].max(1.0);
        let chance = (0.5 * (rate(0) + rate(1))).max(0.001);
        ahead as f32 + self.layers as f32 * (1.0 - chance) / chance
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(eviction: Eviction, slots: usize) -> Stats {
        const SIZE: usize = 3;
        let (mut bytes, mut rates, mut words) = ([0; 24], [0.0; 32], [0; 16]);
        let mut cache = Cache::new(
            eviction,
            [2, 8, SIZE],
            &mut bytes[..slots * SIZE],
            &mut rates,
            &mut words[..Cache::words(slots)],
        );
        for step in 0..200usize {
            for layer in 0..2 {
                // Expert 1 is always needed, the other one changes.
                let chosen = [(1, 1.0), (2 + step * 5 % 6, 1.0)];
                cache.visit(layer, &chosen);
                for i in 0..2 {
                    let next = Next {
                        layer,
                        chosen: &chosen[i..],
                    };
                    let e = chosen[i].0;
                    let want = [(layer * 8 + e) as u8; SIZE];
                    let read = |into: &mut [u8]| {
                        into.copy_from_slice(&want);
                        Ok::<(), ()>(())
                    };
                    assert_eq!(cache.get(e, &next, read).unwrap(), want);
                }
            }
        }
        cache.stats
    }

    #[test]
    fn the_right_bytes_come_back_with_any_number_of_slots() {
        for eviction in [Eviction::Lru, Eviction::Forecast] {
            for slots in 1..=8 {
                let s = run(eviction, slots);
                assert_eq!(s.hits + s.misses, 800);
            }
        }
    }

    #[test]
    fn a_forecast_keeps_what_is_always_needed() {
        assert_eq!(run(Eviction::Lru, 3).hits, 0);
        assert!(run(Eviction::Forecast, 3).hits > 380);
    }

    #[test]
    fn a_failed_read_is_not_an_expert() {
        let (mut bytes, mut rates, mut words) = ([0; 4], [0.0; 4], [0; 2]);
        let shape = [1, 2, 4];
        let mut cache = Cache::new(Eviction::Lru, shape, &mut bytes, &mut rates, &mut words);
        let next = Next {
            layer: 0,
            chosen: &[(0, 1.0)],
        };
        assert_eq!(cache.get(0, &next, |_| Err(7)), Err(7));
        cache.get(0, &next, |_| Ok::<(), ()>(())).unwrap();
        assert_eq!(cache.stats.misses, 2);
    }
}
