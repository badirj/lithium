use serde::Serialize;

/// Memory used by this process.
#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct ProcessMemory {
    /// Resident set, including resident pages of mapped files.
    pub rss: u64,
    /// Highest resident set since the process started.
    pub peak_rss: u64,
    /// Memory that cannot be dropped without swapping. On macOS this is the physical footprint,
    /// the number the system uses for its limits.
    pub private: u64,
}

/// Physical memory of the machine, or of the container if it has a lower limit.
#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct SystemMemory {
    pub total: u64,
    /// Memory that can be used without pushing the system into swap.
    pub available: u64,
}

pub fn process_memory() -> Option<ProcessMemory> {
    imp::process_memory()
}

pub fn system_memory() -> Option<SystemMemory> {
    imp::system_memory()
}

#[cfg(windows)]
mod imp {
    use super::{ProcessMemory, SystemMemory};
    use windows_sys::Win32::System::ProcessStatus::{
        K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS, PROCESS_MEMORY_COUNTERS_EX,
    };
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    pub fn process_memory() -> Option<ProcessMemory> {
        // SAFETY: an all-zero value is valid for this plain C struct.
        let mut c: PROCESS_MEMORY_COUNTERS_EX = unsafe { std::mem::zeroed() };
        c.cb = size_of::<PROCESS_MEMORY_COUNTERS_EX>() as u32;
        // SAFETY: the pointer and size describe `c`; EX extends the base struct by design.
        let ok = unsafe {
            K32GetProcessMemoryInfo(
                GetCurrentProcess(),
                (&raw mut c).cast::<PROCESS_MEMORY_COUNTERS>(),
                c.cb,
            )
        };
        (ok != 0).then_some(ProcessMemory {
            rss: c.WorkingSetSize as u64,
            peak_rss: c.PeakWorkingSetSize as u64,
            private: c.PrivateUsage as u64,
        })
    }

    pub fn system_memory() -> Option<SystemMemory> {
        // SAFETY: an all-zero value is valid for this plain C struct.
        let mut s: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
        s.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
        // SAFETY: `s` is writable and dwLength is set as the API requires.
        let ok = unsafe { GlobalMemoryStatusEx(&mut s) };
        (ok != 0).then_some(SystemMemory {
            total: s.ullTotalPhys,
            available: s.ullAvailPhys,
        })
    }
}

#[cfg(any(target_os = "linux", target_os = "android"))]
mod imp {
    use super::{ProcessMemory, SystemMemory};
    use std::fs::read_to_string;

    pub(super) fn field(text: &str, key: &str) -> Option<u64> {
        let line = text.lines().find_map(|l| l.strip_prefix(key))?;
        let kib: u64 = line
            .trim_start_matches(':')
            .split_whitespace()
            .next()?
            .parse()
            .ok()?;
        Some(kib * 1024)
    }

    pub fn process_memory() -> Option<ProcessMemory> {
        let t = read_to_string("/proc/self/status").ok()?;
        Some(ProcessMemory {
            rss: field(&t, "VmRSS")?,
            peak_rss: field(&t, "VmHWM")?,
            private: field(&t, "RssAnon")?,
        })
    }

    pub fn system_memory() -> Option<SystemMemory> {
        let t = read_to_string("/proc/meminfo").ok()?;
        let mut m = SystemMemory {
            total: field(&t, "MemTotal")?,
            available: field(&t, "MemAvailable")?,
        };
        let cgroup = |f: &str| -> Option<u64> {
            read_to_string(format!("/sys/fs/cgroup/{f}"))
                .ok()?
                .trim()
                .parse()
                .ok()
        };
        if let (Some(max), Some(cur)) = (cgroup("memory.max"), cgroup("memory.current")) {
            m.total = m.total.min(max);
            m.available = m.available.min(max.saturating_sub(cur));
        }
        Some(m)
    }

    #[cfg(test)]
    mod tests {
        #[test]
        fn parses_proc_fields() {
            let t = "VmPeak:\t  10 kB\nVmRSS:\t   2 kB\n";
            assert_eq!(super::field(t, "VmRSS"), Some(2048));
            assert_eq!(super::field(t, "VmHWM"), None);
        }
    }
}

#[cfg(target_vendor = "apple")]
mod imp {
    use super::{ProcessMemory, SystemMemory};

    #[cfg(target_os = "macos")]
    pub fn process_memory() -> Option<ProcessMemory> {
        // SAFETY: an all-zero value is valid for this plain C struct.
        let mut r: libc::rusage_info_v4 = unsafe { std::mem::zeroed() };
        // SAFETY: the flavor matches the struct that the pointer refers to.
        let rc = unsafe {
            libc::proc_pid_rusage(
                libc::getpid(),
                libc::RUSAGE_INFO_V4,
                (&raw mut r).cast::<libc::rusage_info_t>(),
            )
        };
        (rc == 0).then_some(ProcessMemory {
            rss: r.ri_resident_size,
            peak_rss: max_rss()?,
            private: r.ri_phys_footprint,
        })
    }

    /// proc_pid_rusage is not public API on iOS, so only the lifetime peak is reported there.
    #[cfg(not(target_os = "macos"))]
    pub fn process_memory() -> Option<ProcessMemory> {
        let peak = max_rss()?;
        Some(ProcessMemory {
            rss: peak,
            peak_rss: peak,
            private: peak,
        })
    }

    fn max_rss() -> Option<u64> {
        // SAFETY: an all-zero value is valid for this plain C struct.
        let mut u: libc::rusage = unsafe { std::mem::zeroed() };
        // SAFETY: `u` is writable.
        let rc = unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut u) };
        (rc == 0).then_some(u.ru_maxrss as u64) // bytes on Apple systems
    }

    fn sysctl_u64(name: &std::ffi::CStr) -> Option<u64> {
        let mut v = 0u64;
        let mut len = size_of::<u64>();
        // SAFETY: `v` and `len` describe a writable 8-byte buffer.
        let rc = unsafe {
            libc::sysctlbyname(
                name.as_ptr(),
                (&raw mut v).cast(),
                &mut len,
                std::ptr::null_mut(),
                0,
            )
        };
        (rc == 0).then_some(v)
    }

    #[cfg(target_os = "macos")]
    fn available() -> Option<u64> {
        // The kernel's own estimate of memory that is free or can be reclaimed, in percent.
        let percent = sysctl_u64(c"kern.memorystatus_level")? as u32 as u64;
        Some(sysctl_u64(c"hw.memsize")? / 100 * percent.min(100))
    }

    #[cfg(not(target_os = "macos"))]
    fn available() -> Option<u64> {
        unsafe extern "C" {
            fn os_proc_available_memory() -> usize;
        }
        // SAFETY: takes no arguments and is available since iOS 13.
        Some(unsafe { os_proc_available_memory() } as u64)
    }

    pub fn system_memory() -> Option<SystemMemory> {
        Some(SystemMemory {
            total: sysctl_u64(c"hw.memsize")?,
            available: available()?,
        })
    }
}

#[cfg(not(any(
    windows,
    target_os = "linux",
    target_os = "android",
    target_vendor = "apple"
)))]
mod imp {
    pub fn process_memory() -> Option<super::ProcessMemory> {
        None
    }
    pub fn system_memory() -> Option<super::SystemMemory> {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reports_plausible_numbers() {
        let p = process_memory().expect("process memory");
        assert!(p.rss > 100 << 10 && p.peak_rss >= p.rss / 2, "{p:?}");
        let s = system_memory().expect("system memory");
        assert!(s.total > 256 << 20 && s.available <= s.total, "{s:?}");
    }
}
