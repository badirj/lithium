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

/// The whole pages inside a range: their start and size.
pub fn whole_pages(start: *mut u8, len: usize) -> (*mut u8, usize) {
    let skip = start.align_offset(PAGE);
    (
        start.wrapping_add(skip),
        len.saturating_sub(skip) / PAGE * PAGE,
    )
}

/// Hand the memory of a range back to the OS while the range stays usable: it can be read, with
/// undefined contents, and written, which takes new memory. Only whole pages are given back.
///
/// # Safety
/// The range must be private memory of this process that nobody uses during the call.
pub unsafe fn discard(start: *mut u8, len: usize) -> io::Result<()> {
    match whole_pages(start, len) {
        (_, 0) => Ok(()),
        // SAFETY: the pages are inside the caller's range.
        (start, len) => unsafe { os::discard(start, len) },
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
        DiscardVirtualMemory, MEM_COMMIT, MEM_DECOMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS,
        PAGE_READWRITE, VirtualAlloc, VirtualFree,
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
    pub unsafe fn discard(p: *mut u8, len: usize) -> io::Result<()> {
        // SAFETY: the caller guarantees that nobody needs the contents.
        match unsafe { DiscardVirtualMemory(p.cast(), len) } {
            0 => Ok(()),
            e => Err(io::Error::from_raw_os_error(e as i32)),
        }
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
    unsafe fn replace(p: *mut u8, len: usize, access: i32) -> io::Result<()> {
        // SAFETY: MAP_FIXED replaces only pages inside the caller's range.
        let r = unsafe {
            libc::mmap(
                p.cast(),
                len,
                access,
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
    pub unsafe fn decommit(p: *mut u8, len: usize) -> io::Result<()> {
        // SAFETY: the range is inside the caller's reservation.
        unsafe { replace(p, len, libc::PROT_NONE) }
    }
    /// The memory may belong to an allocator, so its mapping stays as it is where that is possible.
    pub unsafe fn discard(p: *mut u8, len: usize) -> io::Result<()> {
        // SAFETY: the caller guarantees that nobody needs the contents.
        #[cfg(not(target_vendor = "apple"))]
        return check(unsafe { libc::madvise(p.cast(), len, libc::MADV_DONTNEED) });
        // SAFETY: as above.
        #[cfg(target_vendor = "apple")]
        unsafe {
            replace(p, len, libc::PROT_READ | libc::PROT_WRITE)
        }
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
    fn discarded_memory_stays_usable_and_its_neighbours_keep_their_contents() {
        let mut v = vec![7u8; 5 * PAGE];
        let (start, len) = (100, 4 * PAGE);
        let pages = whole_pages(v[start..].as_mut_ptr(), len).1;
        assert!(pages == 3 * PAGE || pages == 4 * PAGE, "{pages}");
        assert_eq!(whole_pages(v[1..].as_mut_ptr(), 5).1, 0);
        // SAFETY: the range is inside `v`, which nobody else uses.
        unsafe { discard(v[start..].as_mut_ptr(), len) }.unwrap();
        assert!(v[..start].iter().chain(&v[start + len..]).all(|&b| b == 7));
        v.fill(9);
        assert!(v.iter().all(|&b| b == 9));
    }

    #[test]
    #[should_panic(expected = "invalid")]
    fn rejects_ranges_outside_the_arena() {
        let _ = Arena::reserve(PAGE).unwrap().commit(PAGE, PAGE);
    }
}
