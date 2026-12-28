//! What the machine is, and what it measurably does.
//!
//! [`HardwareInfo`] is read from the OS in milliseconds. [`HardwareProfile`] adds measurements
//! that take a few seconds, so it is stored and reused until the hardware or Lithium changes.

mod cpu;
mod energy;
mod measure;
mod power;

use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

pub use cpu::{CoreCluster, CpuInfo};
pub use energy::{Energy, EnergyMeter, EnergySpan};
use lithium_memory::SystemMemory;
pub use measure::{MemoryBandwidth, measure_memory_bandwidth};
pub use power::{BatteryState, PowerState, ThermalState, power_state};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HardwareInfo {
    pub os: String,
    pub arch: String,
    pub cpu: CpuInfo,
    pub memory_total: u64,
}

impl HardwareInfo {
    pub fn detect() -> Self {
        Self {
            os: std::env::consts::OS.to_owned(),
            arch: std::env::consts::ARCH.to_owned(),
            cpu: cpu::detect(),
            memory_total: lithium_memory::system_memory().map_or(0, |m| m.total),
        }
    }

    /// Changes when a stored profile no longer describes this machine or this Lithium version.
    pub fn fingerprint(&self) -> String {
        format!(
            "{}|{}|{}|{}|{}|{}",
            env!("CARGO_PKG_VERSION"),
            self.os,
            self.arch,
            self.cpu.name,
            self.cpu.logical,
            self.memory_total >> 28,
        )
    }

    /// Error text if the CPU lacks instructions that this build uses unconditionally.
    pub fn unsupported_reason(&self) -> Option<String> {
        // Must match what lithium-llama's build.rs compiles for.
        let needed: &[&str] = if cfg!(all(target_arch = "x86_64", target_os = "android")) {
            &["sse4.2"]
        } else if cfg!(target_arch = "x86_64") {
            &["avx2", "fma", "f16c", "bmi2"]
        } else if cfg!(all(target_arch = "aarch64", not(target_vendor = "apple"))) {
            &["dotprod", "fp16"]
        } else {
            &[]
        };
        let missing: Vec<&str> = needed
            .iter()
            .copied()
            .filter(|f| !self.cpu.has(f))
            .collect();
        (!missing.is_empty()).then(|| {
            format!(
                "this build needs CPU features that `{}` lacks: {}",
                self.cpu.name,
                missing.join(", ")
            )
        })
    }
}

/// Measured profile of a device.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HardwareProfile {
    pub fingerprint: String,
    pub created_unix: u64,
    pub info: HardwareInfo,
    pub memory: MemoryBandwidth,
}

#[derive(Debug, thiserror::Error)]
pub enum ProfileError {
    #[error("cannot access hardware profile: {0}")]
    Io(#[from] std::io::Error),
    #[error("hardware profile is corrupt: {0}")]
    Json(#[from] serde_json::Error),
}

impl HardwareProfile {
    /// Run the microbenchmarks. Takes about two seconds and uses 256 MiB.
    pub fn measure() -> Self {
        let info = HardwareInfo::detect();
        Self {
            fingerprint: info.fingerprint(),
            created_unix: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |d| d.as_secs()),
            memory: measure_memory_bandwidth(&info.cpu),
            info,
        }
    }

    /// Stored profile, or None if there is none for this machine and version.
    pub fn load(path: &Path) -> Result<Option<Self>, ProfileError> {
        let text = match std::fs::read_to_string(path) {
            Ok(t) => t,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(e.into()),
        };
        let p: Self = serde_json::from_str(&text)?;
        Ok((p.fingerprint == HardwareInfo::detect().fingerprint()).then_some(p))
    }

    pub fn save(&self, path: &Path) -> Result<(), ProfileError> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        std::fs::write(path, serde_json::to_vec_pretty(self)?)?;
        Ok(())
    }

    /// The stored profile, or a new one that is then stored. A damaged file is replaced.
    pub fn load_or_measure(path: &Path) -> Result<Self, ProfileError> {
        if let Ok(Some(p)) = Self::load(path) {
            return Ok(p);
        }
        let p = Self::measure();
        p.save(path)?;
        Ok(p)
    }
}

/// Current memory of the machine; see [`lithium_memory::system_memory`].
pub fn memory_now() -> SystemMemory {
    lithium_memory::system_memory().unwrap_or_default()
}
