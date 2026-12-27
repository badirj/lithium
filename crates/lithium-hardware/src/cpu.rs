use serde::{Deserialize, Serialize};

/// Cores of the same kind, fastest cluster first.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CoreCluster {
    pub cores: u32,
    /// 0 if the OS does not report it.
    pub max_mhz: u32,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CpuInfo {
    pub name: String,
    pub physical: u32,
    pub logical: u32,
    pub clusters: Vec<CoreCluster>,
    /// Instruction set extensions relevant to inference.
    pub features: Vec<String>,
}

impl CpuInfo {
    pub fn has(&self, feature: &str) -> bool {
        self.features.iter().any(|f| f == feature)
    }

    /// Cores worth using for compute: everything except clusters far slower than the fastest one.
    /// All threads wait for the slowest, so a few efficiency cores can cost more than they add.
    pub fn performance_cores(&self) -> u32 {
        let Some(top) = self.clusters.first() else {
            return self.physical;
        };
        if top.max_mhz == 0 {
            return top.cores;
        }
        self.clusters
            .iter()
            .filter(|c| c.max_mhz * 10 >= top.max_mhz * 7)
            .map(|c| c.cores)
            .sum()
    }
}

pub fn detect() -> CpuInfo {
    let logical = std::thread::available_parallelism().map_or(1, |n| n.get() as u32);
    let mut info = os::detect(logical);
    info.features = features();
    if info.clusters.is_empty() {
        info.clusters = vec![CoreCluster {
            cores: info.physical,
            max_mhz: 0,
        }];
    }
    info
}

macro_rules! detected {
    ($mac:ident: $($name:tt)*) => {
        [$(($name, std::arch::$mac!($name))),*]
            .into_iter()
            .filter(|(_, on)| *on)
            .map(|(n, _)| n.to_owned())
            .collect()
    };
}

#[cfg(target_arch = "x86_64")]
fn features() -> Vec<String> {
    detected!(is_x86_feature_detected: "sse4.2" "avx" "f16c" "fma" "bmi2" "avx2" "avxvnni" "avx512f" "avx512vnni")
}

#[cfg(target_arch = "aarch64")]
fn features() -> Vec<String> {
    detected!(is_aarch64_feature_detected: "neon" "fp16" "dotprod" "i8mm" "bf16" "sve" "sve2" "sme")
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
fn features() -> Vec<String> {
    Vec::new()
}

#[cfg(any(target_os = "linux", target_os = "android"))]
mod os {
    use super::{CoreCluster, CpuInfo};
    use std::collections::{BTreeMap, BTreeSet};
    use std::fs::read_to_string;

    pub fn detect(logical: u32) -> CpuInfo {
        let read = |cpu: u32, f: &str| {
            read_to_string(format!("/sys/devices/system/cpu/cpu{cpu}/{f}"))
                .ok()
                .map(|s| s.trim().to_owned())
        };
        // Threads of one physical core list the same siblings.
        let mut cores: BTreeMap<String, u32> = BTreeMap::new();
        let present = std::fs::read_dir("/sys/devices/system/cpu").map_or(logical, |d| {
            d.flatten()
                .filter_map(|e| {
                    e.file_name()
                        .to_str()?
                        .strip_prefix("cpu")?
                        .parse::<u32>()
                        .ok()
                })
                .max()
                .map_or(logical, |m| m + 1)
        });
        for cpu in 0..present {
            let siblings = read(cpu, "topology/thread_siblings_list").unwrap_or(cpu.to_string());
            let khz = read(cpu, "cpufreq/cpuinfo_max_freq")
                .and_then(|s| s.parse::<u32>().ok())
                .unwrap_or(0);
            cores.insert(siblings, khz / 1000);
        }
        let speeds: BTreeSet<u32> = cores.values().copied().collect();
        let clusters = speeds
            .into_iter()
            .rev()
            .map(|max_mhz| CoreCluster {
                max_mhz,
                cores: cores.values().filter(|&&m| m == max_mhz).count() as u32,
            })
            .collect();
        let cpuinfo = read_to_string("/proc/cpuinfo").unwrap_or_default();
        let field = |k: &str| {
            cpuinfo
                .lines()
                .find(|l| l.starts_with(k))
                .and_then(|l| l.split_once(':'))
                .map(|x| x.1.trim().to_owned())
        };
        CpuInfo {
            name: field("model name")
                .or_else(|| field("Hardware"))
                .or_else(soc_name)
                .unwrap_or_else(|| "unknown CPU".into()),
            physical: (cores.len() as u32).clamp(1, logical.max(1)),
            logical,
            clusters,
            features: vec![],
        }
    }

    #[cfg(target_os = "android")]
    fn soc_name() -> Option<String> {
        let mut buf = [0u8; 92]; // PROP_VALUE_MAX
        // SAFETY: the buffer has the size that the API requires.
        let n = unsafe {
            libc::__system_property_get(c"ro.soc.model".as_ptr(), buf.as_mut_ptr().cast())
        };
        (n > 0).then(|| String::from_utf8_lossy(&buf[..n as usize]).into_owned())
    }

    #[cfg(not(target_os = "android"))]
    fn soc_name() -> Option<String> {
        None
    }
}

#[cfg(target_vendor = "apple")]
mod os {
    use super::{CoreCluster, CpuInfo};
    use std::ffi::CString;

    fn sysctl(name: &str) -> Option<Vec<u8>> {
        let name = CString::new(name).ok()?;
        let mut buf = vec![0u8; 256];
        let mut len = buf.len();
        // SAFETY: `buf` and `len` describe a writable buffer.
        let rc = unsafe {
            libc::sysctlbyname(
                name.as_ptr(),
                buf.as_mut_ptr().cast(),
                &mut len,
                std::ptr::null_mut(),
                0,
            )
        };
        buf.truncate(len);
        (rc == 0).then_some(buf)
    }

    fn number(name: &str) -> Option<u32> {
        let b = sysctl(name)?;
        Some(u32::from_ne_bytes(b.get(..4)?.try_into().ok()?))
    }

    pub fn detect(logical: u32) -> CpuInfo {
        // perflevel0 is the fastest cluster. Clock speeds are not published on Apple silicon.
        let clusters = (0..number("hw.nperflevels").unwrap_or(0))
            .filter_map(|i| number(&format!("hw.perflevel{i}.physicalcpu")))
            .map(|cores| CoreCluster { cores, max_mhz: 0 })
            .collect();
        CpuInfo {
            name: sysctl("machdep.cpu.brand_string")
                .map(|b| {
                    String::from_utf8_lossy(&b)
                        .trim_end_matches('\0')
                        .to_owned()
                })
                .unwrap_or_else(|| "Apple silicon".into()),
            physical: number("hw.physicalcpu").unwrap_or(logical),
            logical,
            clusters,
            features: vec![],
        }
    }
}

#[cfg(windows)]
mod os {
    use super::{CoreCluster, CpuInfo};
    use std::collections::BTreeMap;
    use windows_sys::Win32::System::Registry::{
        HKEY_LOCAL_MACHINE, RRF_RT_REG_DWORD, RRF_RT_REG_SZ, RegGetValueW,
    };
    use windows_sys::Win32::System::SystemInformation::{
        GetLogicalProcessorInformationEx, RelationProcessorCore,
        SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX,
    };

    /// Physical cores per efficiency class.
    fn cores() -> BTreeMap<u8, u32> {
        let mut out = BTreeMap::new();
        let mut len = 0;
        // SAFETY: a null buffer with length 0 asks for the required size.
        unsafe {
            GetLogicalProcessorInformationEx(RelationProcessorCore, std::ptr::null_mut(), &mut len);
        }
        let mut buf = vec![0u64; (len as usize).div_ceil(8)];
        // SAFETY: the buffer is 8-byte aligned and at least `len` bytes long.
        let ok = unsafe {
            GetLogicalProcessorInformationEx(
                RelationProcessorCore,
                buf.as_mut_ptr().cast(),
                &mut len,
            )
        };
        if ok == 0 {
            return out;
        }
        let mut at = 0usize;
        while at < len as usize {
            // SAFETY: records are 8-byte aligned, start at `at` and give their own size.
            let (class, size) = unsafe {
                let r = buf
                    .as_ptr()
                    .cast::<u8>()
                    .add(at)
                    .cast::<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>();
                ((*r).Anonymous.Processor.EfficiencyClass, (*r).Size)
            };
            if size == 0 {
                break;
            }
            *out.entry(class).or_default() += 1;
            at += size as usize;
        }
        out
    }

    fn registry(value: &str, flags: u32, buf: &mut [u16]) -> bool {
        let w = |s: &str| -> Vec<u16> { s.encode_utf16().chain([0]).collect() };
        let mut len = std::mem::size_of_val(buf) as u32;
        // SAFETY: strings are NUL-terminated; `len` is the size of `buf` in bytes.
        let rc = unsafe {
            RegGetValueW(
                HKEY_LOCAL_MACHINE,
                w(r"HARDWARE\DESCRIPTION\System\CentralProcessor\0").as_ptr(),
                w(value).as_ptr(),
                flags,
                std::ptr::null_mut(),
                buf.as_mut_ptr().cast(),
                &mut len,
            )
        };
        rc == 0
    }

    pub fn detect(logical: u32) -> CpuInfo {
        let mut name = [0u16; 128];
        let name = if registry("ProcessorNameString", RRF_RT_REG_SZ, &mut name) {
            let n = name.iter().position(|&c| c == 0).unwrap_or(name.len());
            String::from_utf16_lossy(&name[..n]).trim().to_owned()
        } else {
            "unknown CPU".to_owned()
        };
        let mut mhz = [0u16; 2];
        let mhz = if registry("~MHz", RRF_RT_REG_DWORD, &mut mhz) {
            u32::from(mhz[0]) | u32::from(mhz[1]) << 16
        } else {
            0
        };
        let classes = cores();
        let physical = classes.values().sum::<u32>().clamp(1, logical.max(1));
        // Windows reports classes but not their clock, so MHz is only known for uniform CPUs.
        let clusters = classes
            .values()
            .rev()
            .map(|&cores| CoreCluster {
                cores,
                max_mhz: if classes.len() == 1 { mhz } else { 0 },
            })
            .collect();
        CpuInfo {
            name,
            physical,
            logical,
            clusters,
            features: vec![],
        }
    }
}

#[cfg(not(any(
    windows,
    target_os = "linux",
    target_os = "android",
    target_vendor = "apple"
)))]
mod os {
    pub fn detect(logical: u32) -> super::CpuInfo {
        super::CpuInfo {
            name: "unknown CPU".into(),
            physical: logical,
            logical,
            clusters: vec![],
            features: vec![],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_this_machine() {
        let c = detect();
        assert!(c.physical >= 1 && c.physical <= c.logical, "{c:?}");
        assert!(!c.name.is_empty());
        assert!((1..=c.physical).contains(&c.performance_cores()), "{c:?}");
    }

    #[test]
    fn slow_clusters_are_not_performance_cores() {
        let phone = CpuInfo {
            name: "phone".into(),
            physical: 8,
            logical: 8,
            clusters: [(1, 3300), (3, 3000), (4, 2000)]
                .map(|(cores, max_mhz)| CoreCluster { cores, max_mhz })
                .to_vec(),
            features: vec![],
        };
        assert_eq!(phone.performance_cores(), 4);
    }
}
