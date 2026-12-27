use std::io;

/// Page size used for commit and decommit. A multiple of the real page size on every supported
/// platform (Apple silicon and some Android devices use 16 KiB pages).
pub const PAGE: usize = 16384;

/// A reserved range of address space without memory behind it. Pages are committed and decommitted
/// explicitly. Touching a decommitted page crashes the process instead of silently reading zeros,
/// because a crash is better than wrong model output.
pub struct Arena {
    base: *mut u8,
    size: usize,
}

// SAFETY: Arena is an address range; synchronising access to its contents is up to the user.
unsafe impl Send for Arena {}
// SAFETY: as above, all methods taking &self are plain system calls that are thread-safe.
unsafe impl Sync for Arena {}

impl Arena {
    pub fn reserve(size: usize) -> io::Result<Self> {
        let size = size.max(1).next_multiple_of(PAGE);
        let base = os::reserve(size)?;
        Ok(Self { base, size })
    }

    pub fn base(&self) -> *mut u8 {
        self.base
    }
    pub fn size(&self) -> usize {
        self.size
    }

    fn check(&self, offset: usize, len: usize) {
        assert!(
            offset.is_multiple_of(PAGE)
                && len.is_multiple_of(PAGE)
                && offset.checked_add(len).is_some_and(|e| e <= self.size),
            "arena range {offset}+{len} is invalid"
        );
    }

    /// Back the range with memory. Committing a committed page keeps its contents.
    pub fn commit(&self, offset: usize, len: usize) -> io::Result<()> {
        self.check(offset, len);
        // SAFETY: the range was just checked to lie inside the reservation.
        unsafe { os::commit(self.base.add(offset), len) }
    }

    /// Return the memory of the range to the OS. Its contents are lost.
    pub fn decommit(&self, offset: usize, len: usize) -> io::Result<()> {
        self.check(offset, len);
        // SAFETY: the range was just checked to lie inside the reservation.
        unsafe { os::decommit(self.base.add(offset), len) }
    }
}

impl Drop for Arena {
    fn drop(&mut self) {
        // SAFETY: base and size come from os::reserve and are released once.
        unsafe { os::release(self.base, self.size) }
    }
}

#[cfg(windows)]
mod os {
    use std::io;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_DECOMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE,
        VirtualAlloc, VirtualFree,
    };

    pub fn reserve(size: usize) -> io::Result<*mut u8> {
        // SAFETY: reserves fresh address space; no existing memory is affected.
        let p = unsafe { VirtualAlloc(std::ptr::null(), size, MEM_RESERVE, PAGE_NOACCESS) };
        if p.is_null() {
            return Err(io::Error::last_os_error());
        }
        Ok(p.cast())
    }
    pub unsafe fn commit(p: *mut u8, len: usize) -> io::Result<()> {
        // SAFETY: the caller guarantees that the range is inside a reservation.
        let r = unsafe { VirtualAlloc(p.cast(), len, MEM_COMMIT, PAGE_READWRITE) };
        if r.is_null() {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }
    pub unsafe fn decommit(p: *mut u8, len: usize) -> io::Result<()> {
        // SAFETY: the caller guarantees that the range is inside a reservation.
        if unsafe { VirtualFree(p.cast(), len, MEM_DECOMMIT) } == 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }
    pub unsafe fn release(p: *mut u8, _: usize) {
        // SAFETY: the caller passes the base of a reservation.
        unsafe { VirtualFree(p.cast(), 0, MEM_RELEASE) };
    }
}

#[cfg(unix)]
mod os {
    use std::io;

    fn check(rc: i32) -> io::Result<()> {
        if rc == 0 {
            Ok(())
        } else {
            Err(io::Error::last_os_error())
        }
    }

    pub fn reserve(size: usize) -> io::Result<*mut u8> {
        // MAP_NORESERVE: address space only, so overcommit accounting does not count it.
        // SAFETY: creates a new mapping; no existing memory is affected.
        let p = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                size,
                libc::PROT_NONE,
                libc::MAP_PRIVATE | libc::MAP_ANON | libc::MAP_NORESERVE,
                -1,
                0,
            )
        };
        if p == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        Ok(p.cast())
    }
    pub unsafe fn commit(p: *mut u8, len: usize) -> io::Result<()> {
        // SAFETY: the caller guarantees that the range is inside a reservation.
        check(unsafe { libc::mprotect(p.cast(), len, libc::PROT_READ | libc::PROT_WRITE) })
    }
    /// Replacing the mapping frees the pages at once on every Unix. madvise(MADV_DONTNEED) does
    /// that on Linux only.
    pub unsafe fn decommit(p: *mut u8, len: usize) -> io::Result<()> {
        // SAFETY: MAP_FIXED replaces only pages inside the caller's reservation.
        let r = unsafe {
            libc::mmap(
                p.cast(),
                len,
                libc::PROT_NONE,
                libc::MAP_PRIVATE | libc::MAP_ANON | libc::MAP_NORESERVE | libc::MAP_FIXED,
                -1,
                0,
            )
        };
        if r == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }
    pub unsafe fn release(p: *mut u8, size: usize) {
        // SAFETY: the caller passes a whole reservation.
        unsafe { libc::munmap(p.cast(), size) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn commit_keeps_and_decommit_clears() {
        let a = Arena::reserve(PAGE * 4).unwrap();
        a.commit(PAGE, PAGE).unwrap();
        // SAFETY: the page was committed above.
        unsafe { a.base().add(PAGE).write(7) };
        a.commit(PAGE, PAGE * 2).unwrap();
        // SAFETY: still committed.
        assert_eq!(unsafe { a.base().add(PAGE).read() }, 7);
        a.decommit(PAGE, PAGE).unwrap();
        a.commit(PAGE, PAGE).unwrap();
        // SAFETY: committed again.
        assert_eq!(unsafe { a.base().add(PAGE).read() }, 0);
    }

    #[test]
    #[should_panic(expected = "invalid")]
    fn rejects_ranges_outside_the_arena() {
        let _ = Arena::reserve(PAGE).unwrap().commit(PAGE, PAGE);
    }
}
