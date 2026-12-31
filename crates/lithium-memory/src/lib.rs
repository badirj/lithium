//! Memory budgets and process memory statistics.
//!
//! Every large allocation in Lithium (weights, KV cache, compute buffers, expert cache) is first
//! reserved in a [`MemoryBudget`]. Reservations are RAII values, so a failed load gives its share
//! back without explicit cleanup.

mod budget;
mod os;
mod sampler;

pub use budget::{BudgetError, BudgetSnapshot, MemoryBudget, MemoryKind, Reservation};
pub use os::{ProcessMemory, SystemMemory, process_memory, system_memory, unreclaimable};
pub use sampler::{MemorySampler, MemoryTrace};

use serde::Serialize;

/// How close the system is to running out of memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PressureLevel {
    Normal,
    Warning,
    Critical,
}

impl PressureLevel {
    /// Classify by the share of memory still available to this process.
    pub fn from_system(mem: &SystemMemory) -> Self {
        if mem.total == 0 {
            return Self::Normal;
        }
        match mem.available as f64 / mem.total as f64 {
            r if r < 0.05 => Self::Critical,
            r if r < 0.12 => Self::Warning,
            _ => Self::Normal,
        }
    }
}

/// Format a byte count for people, in binary units.
pub fn format_bytes(bytes: u64) -> String {
    const MIB: f64 = 1024.0 * 1024.0;
    let b = bytes as f64;
    if b >= 1024.0 * MIB {
        format!("{:.2} GiB", b / (1024.0 * MIB))
    } else if b >= MIB {
        format!("{:.1} MiB", b / MIB)
    } else {
        format!("{:.1} KiB", b / 1024.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pressure_thresholds() {
        let at = |available| {
            PressureLevel::from_system(&SystemMemory {
                total: 100,
                available,
            })
        };
        assert_eq!(at(4), PressureLevel::Critical);
        assert_eq!(at(10), PressureLevel::Warning);
        assert_eq!(at(50), PressureLevel::Normal);
    }

    #[test]
    fn formats_units() {
        assert_eq!(format_bytes(512), "0.5 KiB");
        assert_eq!(format_bytes(3 << 20), "3.0 MiB");
        assert_eq!(format_bytes(3 << 30), "3.00 GiB");
    }
}
