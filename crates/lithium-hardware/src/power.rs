use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ThermalState {
    /// The platform gives no reading. Not the same as cool.
    #[default]
    Unknown,
    Nominal,
    Fair,
    Serious,
    Critical,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct BatteryState {
    pub percent: Option<u8>,
    pub charging: bool,
}

/// Power and heat at this moment. `battery` is None on machines without one.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PowerState {
    pub battery: Option<BatteryState>,
    pub thermal: ThermalState,
}

pub fn power_state() -> PowerState {
    os::power_state()
}

#[cfg(windows)]
mod os {
    use super::{BatteryState, PowerState, ThermalState};
    use windows_sys::Win32::System::Power::{GetSystemPowerStatus, SYSTEM_POWER_STATUS};

    pub fn power_state() -> PowerState {
        // SAFETY: an all-zero value is valid for this plain C struct.
        let mut s: SYSTEM_POWER_STATUS = unsafe { std::mem::zeroed() };
        // SAFETY: `s` is writable.
        let ok = unsafe { GetSystemPowerStatus(&mut s) } != 0;
        // Flag 128: no battery. 255: unknown.
        let present = ok && s.BatteryFlag != 255 && s.BatteryFlag & 128 == 0;
        PowerState {
            battery: present.then_some(BatteryState {
                percent: (s.BatteryLifePercent <= 100).then_some(s.BatteryLifePercent),
                charging: s.ACLineStatus == 1,
            }),
            // Windows has no unprivileged thermal API.
            thermal: ThermalState::Unknown,
        }
    }
}

#[cfg(any(target_os = "linux", target_os = "android"))]
mod os {
    use super::{BatteryState, PowerState, ThermalState};
    use std::fs::{read_dir, read_to_string};

    pub fn power_state() -> PowerState {
        let read = |p: std::path::PathBuf| read_to_string(p).ok().map(|s| s.trim().to_owned());
        let battery = read_dir("/sys/class/power_supply")
            .into_iter()
            .flatten()
            .flatten()
            .map(|e| e.path())
            .find(|p| read(p.join("type")).as_deref() == Some("Battery"))
            .map(|p| BatteryState {
                percent: read(p.join("capacity")).and_then(|s| s.parse().ok()),
                charging: matches!(
                    read(p.join("status")).as_deref(),
                    Some("Charging" | "Full" | "Not charging")
                ),
            });
        PowerState {
            battery,
            thermal: thermal(),
        }
    }

    #[cfg(target_os = "android")]
    fn thermal() -> ThermalState {
        use std::sync::OnceLock;
        // The NDK thermal API exists from Android 11 (API 30); Lithium supports API 28, so the
        // functions are looked up at run time.
        type Acquire = unsafe extern "C" fn() -> *mut libc::c_void;
        type Status = unsafe extern "C" fn(*mut libc::c_void) -> i32;
        static API: OnceLock<Option<(usize, Status)>> = OnceLock::new();
        let api = API.get_or_init(|| {
            // SAFETY: the symbols, if present, have the documented signatures. The manager is
            // process-wide and never released.
            unsafe {
                let lib = libc::dlopen(c"libandroid.so".as_ptr(), libc::RTLD_NOW);
                if lib.is_null() {
                    return None;
                }
                let acquire = libc::dlsym(lib, c"AThermal_acquireManager".as_ptr());
                let status = libc::dlsym(lib, c"AThermal_getCurrentThermalStatus".as_ptr());
                if acquire.is_null() || status.is_null() {
                    return None;
                }
                let acquire: Acquire = std::mem::transmute(acquire);
                let status: Status = std::mem::transmute(status);
                let manager = acquire();
                (!manager.is_null()).then_some((manager as usize, status))
            }
        });
        // SAFETY: the manager is valid for the lifetime of the process.
        match api.map(|(m, status)| unsafe { status(m as *mut libc::c_void) }) {
            Some(0) => ThermalState::Nominal,
            Some(1 | 2) => ThermalState::Fair,
            Some(3) => ThermalState::Serious,
            Some(4..) => ThermalState::Critical,
            _ => ThermalState::Unknown,
        }
    }

    #[cfg(not(target_os = "android"))]
    fn thermal() -> ThermalState {
        // Trip points differ per machine, so a bare temperature cannot be classified.
        ThermalState::Unknown
    }
}

#[cfg(target_vendor = "apple")]
mod os {
    use super::{PowerState, ThermalState};
    use std::ffi::{c_char, c_void};

    #[link(name = "objc")]
    unsafe extern "C" {
        fn objc_getClass(name: *const c_char) -> *mut c_void;
        fn sel_registerName(name: *const c_char) -> *mut c_void;
        fn objc_msgSend();
    }
    #[link(name = "Foundation", kind = "framework")]
    unsafe extern "C" {}

    /// `NSProcessInfo.processInfo.thermalState`. Battery state needs UIKit or IOKit and is left to
    /// the application.
    pub fn power_state() -> PowerState {
        // SAFETY: both messages take no arguments and return a pointer and an NSInteger, which is
        // what objc_msgSend is cast to. The class exists on every Apple platform.
        let state = unsafe {
            let object: unsafe extern "C" fn(*mut c_void, *mut c_void) -> *mut c_void =
                std::mem::transmute(objc_msgSend as *const ());
            let integer: unsafe extern "C" fn(*mut c_void, *mut c_void) -> isize =
                std::mem::transmute(objc_msgSend as *const ());
            let info = object(
                objc_getClass(c"NSProcessInfo".as_ptr()),
                sel_registerName(c"processInfo".as_ptr()),
            );
            integer(info, sel_registerName(c"thermalState".as_ptr()))
        };
        PowerState {
            battery: None,
            thermal: match state {
                0 => ThermalState::Nominal,
                1 => ThermalState::Fair,
                2 => ThermalState::Serious,
                3 => ThermalState::Critical,
                _ => ThermalState::Unknown,
            },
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
    pub fn power_state() -> super::PowerState {
        super::PowerState::default()
    }
}
