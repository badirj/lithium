use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use serde::Serialize;

/// What a reservation is used for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryKind {
    Weights,
    KvCache,
    Compute,
    ExpertCache,
    Other,
}

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
#[error(
    "memory budget exceeded: {label} needs {requested} bytes, {available} of {limit} bytes are free"
)]
pub struct BudgetError {
    pub label: String,
    pub requested: u64,
    pub available: u64,
    pub limit: u64,
}

#[derive(Default)]
struct State {
    limit: u64,
    used: u64,
    peak: u64,
    by_kind: BTreeMap<MemoryKind, u64>,
}

/// A shared, thread-safe ledger. Cloning gives another handle to the same budget, which is how
/// several loaded models share one RAM limit.
#[derive(Clone, Default)]
pub struct MemoryBudget(Arc<Mutex<State>>);

#[derive(Clone, Debug, Serialize)]
pub struct BudgetSnapshot {
    pub limit: u64,
    pub used: u64,
    pub peak: u64,
    pub by_kind: BTreeMap<MemoryKind, u64>,
}

impl BudgetSnapshot {
    pub fn available(&self) -> u64 {
        self.limit.saturating_sub(self.used)
    }
}

impl MemoryBudget {
    pub fn new(limit: u64) -> Self {
        Self(Arc::new(Mutex::new(State {
            limit,
            ..State::default()
        })))
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        // Each update leaves the ledger consistent before it can panic, so poisoning is harmless.
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub fn reserve(
        &self,
        kind: MemoryKind,
        label: impl Into<String>,
        bytes: u64,
    ) -> Result<Reservation, BudgetError> {
        let mut s = self.lock();
        let available = s.limit.saturating_sub(s.used);
        if bytes > available {
            return Err(BudgetError {
                label: label.into(),
                requested: bytes,
                available,
                limit: s.limit,
            });
        }
        s.used += bytes;
        s.peak = s.peak.max(s.used);
        *s.by_kind.entry(kind).or_default() += bytes;
        drop(s);
        Ok(Reservation {
            budget: self.clone(),
            kind,
            label: label.into(),
            bytes,
        })
    }

    /// Change the limit, for example after a memory-pressure event. Existing reservations stay
    /// valid; a limit below current use only blocks new ones.
    pub fn set_limit(&self, limit: u64) {
        self.lock().limit = limit;
    }

    pub fn snapshot(&self) -> BudgetSnapshot {
        let s = self.lock();
        BudgetSnapshot {
            limit: s.limit,
            used: s.used,
            peak: s.peak,
            by_kind: s.by_kind.clone(),
        }
    }
}

/// Budget held by one allocation. Dropping it returns the bytes.
pub struct Reservation {
    budget: MemoryBudget,
    kind: MemoryKind,
    label: String,
    bytes: u64,
}

impl Reservation {
    pub fn bytes(&self) -> u64 {
        self.bytes
    }
    pub fn label(&self) -> &str {
        &self.label
    }
    pub fn kind(&self) -> MemoryKind {
        self.kind
    }
}

impl std::fmt::Debug for Reservation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Reservation({} = {} bytes)", self.label, self.bytes)
    }
}

impl Drop for Reservation {
    fn drop(&mut self) {
        let mut s = self.budget.lock();
        s.used = s.used.saturating_sub(self.bytes);
        if let Some(k) = s.by_kind.get_mut(&self.kind) {
            *k = k.saturating_sub(self.bytes);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reservations_are_returned_on_drop() {
        let b = MemoryBudget::new(100);
        let a = b.reserve(MemoryKind::Weights, "a", 60).unwrap();
        let err = b.reserve(MemoryKind::KvCache, "b", 50).unwrap_err();
        assert_eq!((err.requested, err.available), (50, 40));
        drop(a);
        let _b = b.reserve(MemoryKind::KvCache, "b", 50).unwrap();
        let snap = b.snapshot();
        assert_eq!((snap.used, snap.peak, snap.available()), (50, 60, 50));
        assert_eq!(snap.by_kind[&MemoryKind::Weights], 0);
    }

    #[test]
    fn lowering_the_limit_blocks_only_new_reservations() {
        let b = MemoryBudget::new(100);
        let _a = b.reserve(MemoryKind::Weights, "a", 60).unwrap();
        b.set_limit(50);
        assert!(b.reserve(MemoryKind::Other, "x", 1).is_err());
        assert_eq!(b.snapshot().used, 60);
    }

    #[test]
    fn concurrent_reservations_never_exceed_the_limit() {
        let b = MemoryBudget::new(1000);
        std::thread::scope(|s| {
            for _ in 0..8 {
                s.spawn(|| {
                    for _ in 0..500 {
                        let _r = b.reserve(MemoryKind::Other, "t", 300);
                    }
                });
            }
        });
        let snap = b.snapshot();
        assert_eq!(snap.used, 0);
        assert!(snap.peak <= 1000);
    }
}
