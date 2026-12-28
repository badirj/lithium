//! Energy counters of the machine, where an ordinary program may read them.
//!
//! Two sources, both from Linux's sysfs and therefore also on Android:
//! - `rapl`: Intel's and AMD's own counters for the processor package and, if present, DRAM. Many
//!   distributions let only root read them.
//! - `battery`: current times voltage of a discharging battery, sampled. It covers the whole
//!   device, screen and radio included, so compare it with an idle measurement.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use serde::Serialize;

const SAMPLE: Duration = Duration::from_millis(100);

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Energy {
    /// `rapl` or `battery`.
    pub source: &'static str,
    pub joules: f64,
    pub seconds: f64,
}

impl Energy {
    pub fn watts(&self) -> f64 {
        self.joules / self.seconds.max(1e-9)
    }
}

#[derive(Clone, Debug)]
enum Source {
    /// (counter in microjoules, value at which it wraps around)
    Rapl(Vec<(PathBuf, u64)>),
    Battery(PathBuf),
}

/// A source that was readable when it was detected.
#[derive(Clone, Debug)]
pub struct EnergyMeter(Source);

/// A running measurement.
pub struct EnergySpan {
    meter: EnergyMeter,
    begin: Instant,
    counters: Vec<u64>,
    sampler: Option<(Arc<AtomicBool>, JoinHandle<Option<f64>>)>,
}

fn number(p: &Path) -> Option<i64> {
    fs::read_to_string(p).ok()?.trim().parse().ok()
}

fn children(dir: &Path) -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .collect();
    v.sort();
    v
}

fn text(p: &Path) -> String {
    fs::read_to_string(p)
        .map(|s| s.trim().to_owned())
        .unwrap_or_default()
}

/// Watts drawn from a battery, or None while it is charging or unreadable.
fn battery_watts(dir: &Path) -> Option<f64> {
    if text(&dir.join("status")) != "Discharging" {
        return None;
    }
    let mut amps = number(&dir.join("current_now"))?.unsigned_abs() as f64 / 1e6;
    // The kernel documents microamperes, but some phones report milliamperes. No running device
    // draws less than 10 mA, and none draws 10 kA.
    if amps < 0.01 {
        amps *= 1e3;
    }
    Some(amps * number(&dir.join("voltage_now"))? as f64 / 1e6)
}

impl EnergyMeter {
    /// None if the machine has no counter that this process may read now.
    pub fn detect() -> Option<Self> {
        Self::detect_in(Path::new("/sys/class"))
    }

    fn detect_in(class: &Path) -> Option<Self> {
        let rapl: Vec<(PathBuf, u64)> = children(&class.join("powercap"))
            .into_iter()
            .filter(|d| {
                // Cores and graphics are parts of the package, so counting them would count twice.
                let name = text(&d.join("name"));
                name.starts_with("package-") || name == "dram"
            })
            .filter_map(|d| {
                let counter = d.join("energy_uj");
                number(&counter)?;
                let range = number(&d.join("max_energy_range_uj"))?;
                Some((counter, u64::try_from(range).ok()?))
            })
            .collect();
        if !rapl.is_empty() {
            return Some(Self(Source::Rapl(rapl)));
        }
        children(&class.join("power_supply"))
            .into_iter()
            .find(|d| text(&d.join("type")) == "Battery" && battery_watts(d).is_some())
            .map(|d| Self(Source::Battery(d)))
    }

    pub fn source(&self) -> &'static str {
        match self.0 {
            Source::Rapl(_) => "rapl",
            Source::Battery(_) => "battery",
        }
    }

    pub fn start(&self) -> EnergySpan {
        let mut span = EnergySpan {
            meter: self.clone(),
            begin: Instant::now(),
            counters: Vec::new(),
            sampler: None,
        };
        match &self.0 {
            Source::Rapl(c) => span.counters = read_counters(c).unwrap_or_default(),
            Source::Battery(dir) => {
                let (stop, dir) = (Arc::new(AtomicBool::new(false)), dir.clone());
                let flag = stop.clone();
                let thread = std::thread::spawn(move || {
                    let mut joules = 0.0;
                    let (mut before, mut at) = (battery_watts(&dir)?, Instant::now());
                    loop {
                        let last = flag.load(Ordering::Acquire);
                        let (watts, now) = (battery_watts(&dir)?, Instant::now());
                        joules += (before + watts) / 2.0 * (now - at).as_secs_f64();
                        (before, at) = (watts, now);
                        if last {
                            return Some(joules);
                        }
                        std::thread::park_timeout(SAMPLE);
                    }
                });
                span.sampler = Some((stop, thread));
            }
        }
        span
    }
}

fn read_counters(c: &[(PathBuf, u64)]) -> Option<Vec<u64>> {
    c.iter()
        .map(|(p, _)| number(p).and_then(|v| u64::try_from(v).ok()))
        .collect()
}

impl EnergySpan {
    /// None if the source failed on the way, for example because a charger was connected.
    pub fn stop(mut self) -> Option<Energy> {
        let joules = match &self.meter.0 {
            Source::Rapl(c) => {
                let end = read_counters(c)?;
                if self.counters.len() != end.len() {
                    return None;
                }
                let uj: u64 = c
                    .iter()
                    .zip(self.counters.iter().zip(&end))
                    .map(|((_, range), (&a, &b))| if b >= a { b - a } else { range - a + b })
                    .sum();
                uj as f64 / 1e6
            }
            Source::Battery(_) => {
                let (stop, thread) = self.sampler.take()?;
                stop.store(true, Ordering::Release);
                thread.thread().unpark();
                thread.join().ok()??
            }
        };
        Some(Energy {
            source: self.meter.source(),
            joules,
            seconds: self.begin.elapsed().as_secs_f64(),
        })
    }
}

impl Drop for EnergySpan {
    fn drop(&mut self) {
        if let Some((stop, thread)) = self.sampler.take() {
            stop.store(true, Ordering::Release);
            thread.thread().unpark();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write(root: &Path, files: &[(&str, &str)]) {
        for (name, value) in files {
            let p = root.join(name);
            fs::create_dir_all(p.parent().unwrap()).unwrap();
            fs::write(p, value).unwrap();
        }
    }

    #[test]
    fn rapl_adds_package_and_dram_and_survives_a_wrap() {
        let d = tempfile::tempdir().unwrap();
        write(
            d.path(),
            &[
                ("powercap/r0/name", "package-0\n"),
                ("powercap/r0/energy_uj", "9000000\n"),
                ("powercap/r0/max_energy_range_uj", "10000000\n"),
                ("powercap/r0-0/name", "core\n"),
                ("powercap/r0-0/energy_uj", "0\n"),
                ("powercap/r0-0/max_energy_range_uj", "10000000\n"),
                ("powercap/r0-1/name", "dram\n"),
                ("powercap/r0-1/energy_uj", "100\n"),
                ("powercap/r0-1/max_energy_range_uj", "10000000\n"),
            ],
        );
        let m = EnergyMeter::detect_in(d.path()).unwrap();
        let span = m.start();
        write(
            d.path(),
            &[
                ("powercap/r0/energy_uj", "1000000\n"),
                ("powercap/r0-0/energy_uj", "7000000\n"),
                ("powercap/r0-1/energy_uj", "500100\n"),
            ],
        );
        let e = span.stop().unwrap();
        assert_eq!((e.source, e.joules), ("rapl", 2.5));
    }

    #[test]
    fn battery_integrates_power_in_either_unit() {
        // 1.25 A at 4 V, as microamperes with a sign and as milliamperes.
        for current in ["-1250000", "1250"] {
            let d = tempfile::tempdir().unwrap();
            write(
                d.path(),
                &[
                    ("power_supply/usb/type", "USB"),
                    ("power_supply/battery/type", "Battery"),
                    ("power_supply/battery/status", "Discharging"),
                    ("power_supply/battery/current_now", current),
                    ("power_supply/battery/voltage_now", "4000000"),
                ],
            );
            let m = EnergyMeter::detect_in(d.path()).unwrap();
            let span = m.start();
            std::thread::sleep(Duration::from_millis(60));
            let e = span.stop().unwrap();
            assert!((e.watts() - 5.0).abs() < 0.5, "{e:?}");
            // A charger falsifies the reading.
            let span = m.start();
            std::thread::sleep(Duration::from_millis(20));
            write(d.path(), &[("power_supply/battery/status", "Charging")]);
            assert_eq!(span.stop(), None);
            assert!(EnergyMeter::detect_in(d.path()).is_none());
        }
    }
}
