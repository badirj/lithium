use std::fs::File;
use std::io;
use std::path::Path;

/// Part of a file as read-only memory. The OS reads a page when it is first used, without reading
/// ahead, and can drop it again.
#[cfg(unix)]
pub struct MappedRange {
    base: *mut libc::c_void,
    mapped: usize,
    skip: usize,
}

#[cfg(unix)]
impl MappedRange {
    /// The range must not be empty and must lie inside the file.
    pub fn open(path: &Path, offset: u64, len: u64) -> io::Result<Self> {
        use std::os::fd::AsRawFd;
        let file = File::open(path)?;
        let inside = offset
            .checked_add(len)
            .is_some_and(|end| end <= file.metadata().map_or(0, |m| m.len()));
        if len == 0 || !inside {
            return Err(io::ErrorKind::InvalidInput.into());
        }
        // SAFETY: sysconf has no preconditions.
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) }.max(1) as u64;
        let skip = offset % page;
        let mapped = usize::try_from(skip + len).map_err(io::Error::other)?;
        let start = libc::off_t::try_from(offset - skip).map_err(io::Error::other)?;
        // SAFETY: creates a new mapping. It stays valid after the file is closed.
        let base = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                mapped,
                libc::PROT_READ,
                libc::MAP_SHARED,
                file.as_raw_fd(),
                start,
            )
        };
        if base == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        // Only advice: without it the OS reads more than is needed.
        // SAFETY: the range was mapped above.
        unsafe { libc::madvise(base, mapped, libc::MADV_RANDOM) };
        Ok(Self {
            base,
            mapped,
            skip: skip as usize,
        })
    }

    pub fn as_ptr(&self) -> *const u8 {
        // SAFETY: `skip` is smaller than the mapping.
        unsafe { self.base.cast::<u8>().add(self.skip) }
    }
}

#[cfg(unix)]
impl Drop for MappedRange {
    fn drop(&mut self) {
        // SAFETY: mapped in `open` with the same length.
        unsafe { libc::munmap(self.base, self.mapped) };
    }
}

// SAFETY: the memory is only read, and the mapping belongs to this value.
#[cfg(unix)]
unsafe impl Send for MappedRange {}
// SAFETY: as above.
#[cfg(unix)]
unsafe impl Sync for MappedRange {}

/// Not available on this platform. [`crate::Gguf::lookup_tensor`] finds nothing to map there.
#[cfg(not(unix))]
pub struct MappedRange(std::convert::Infallible);

#[cfg(not(unix))]
impl MappedRange {
    pub fn open(path: &Path, _: u64, _: u64) -> io::Result<Self> {
        File::open(path)?;
        Err(io::ErrorKind::Unsupported.into())
    }
    pub fn as_ptr(&self) -> *const u8 {
        match self.0 {}
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    #[test]
    fn maps_exactly_the_range() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("f");
        let data: Vec<u8> = (0..100_000u32).map(|i| (i % 251) as u8).collect();
        std::fs::write(&p, &data).unwrap();
        for (at, len) in [(0, 10), (32, 70_000), (40_000, 60_000)] {
            let m = MappedRange::open(&p, at as u64, len as u64).unwrap();
            // SAFETY: the mapping is `len` bytes long.
            let got = unsafe { std::slice::from_raw_parts(m.as_ptr(), len) };
            assert_eq!(got, &data[at..at + len]);
        }
        assert!(MappedRange::open(&p, 99_999, 2).is_err());
        assert!(MappedRange::open(&p, 5, 0).is_err());
        assert!(MappedRange::open(&p, u64::MAX, 2).is_err());
    }
}
