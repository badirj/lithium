use std::fs::{File, OpenOptions};
use std::io;
use std::path::Path;

/// Offsets, lengths and addresses of direct reads are multiples of this.
pub const DIRECT_ALIGN: usize = 4096;

/// A file read at explicit offsets, bypassing the OS file cache where the platform allows it.
///
/// Bypassing matters twice: cached pages would silently use memory outside the budget, and a
/// benchmark would measure RAM instead of storage.
pub struct DirectFile {
    file: File,
    len: u64,
    direct: bool,
}

impl DirectFile {
    pub fn open(path: &Path) -> io::Result<Self> {
        match Self::open_direct(path) {
            Ok(file) => Self::new(file, true),
            // tmpfs and some network and FUSE file systems refuse direct I/O.
            Err(_) => Self::new(File::open(path)?, false),
        }
    }

    fn new(file: File, direct: bool) -> io::Result<Self> {
        let len = file.metadata()?.len();
        Ok(Self { file, len, direct })
    }

    #[cfg(windows)]
    fn open_direct(path: &Path) -> io::Result<File> {
        use std::os::windows::fs::OpenOptionsExt;
        const FILE_FLAG_NO_BUFFERING: u32 = 0x2000_0000;
        OpenOptions::new()
            .read(true)
            .custom_flags(FILE_FLAG_NO_BUFFERING)
            .open(path)
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    fn open_direct(path: &Path) -> io::Result<File> {
        use std::os::unix::fs::OpenOptionsExt;
        OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_DIRECT)
            .open(path)
    }

    #[cfg(target_vendor = "apple")]
    fn open_direct(path: &Path) -> io::Result<File> {
        use std::os::fd::AsRawFd;
        let file = OpenOptions::new().read(true).open(path)?;
        // SAFETY: the descriptor is open for the duration of the call.
        if unsafe { libc::fcntl(file.as_raw_fd(), libc::F_NOCACHE, 1) } == -1 {
            return Err(io::Error::last_os_error());
        }
        Ok(file)
    }

    #[cfg(not(any(
        windows,
        target_os = "linux",
        target_os = "android",
        target_vendor = "apple"
    )))]
    fn open_direct(_: &Path) -> io::Result<File> {
        Err(io::ErrorKind::Unsupported.into())
    }

    pub fn len(&self) -> u64 {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    /// Whether reads bypass the OS file cache.
    pub fn is_direct(&self) -> bool {
        self.direct
    }

    fn read_at(&self, buf: &mut [u8], offset: u64) -> io::Result<usize> {
        #[cfg(windows)]
        return std::os::windows::fs::FileExt::seek_read(&self.file, buf, offset);
        #[cfg(unix)]
        return std::os::unix::fs::FileExt::read_at(&self.file, buf, offset);
    }

    /// Fill `buf` from `offset`. Address, length and offset must be aligned to [`DIRECT_ALIGN`].
    /// The buffer may extend past the end of the file; the rest is then left untouched. Starting there is
    /// an error.
    pub fn read_aligned(&self, buf: &mut [u8], offset: u64) -> io::Result<()> {
        let a = DIRECT_ALIGN;
        if !(buf.as_ptr().addr() | buf.len() | offset as usize).is_multiple_of(a) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "direct read is not aligned",
            ));
        }
        if offset >= self.len && !buf.is_empty() {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        let want = (buf.len() as u64).min(self.len.saturating_sub(offset)) as usize;
        let mut done = 0;
        while done < want {
            match self.read_at(&mut buf[done..], offset + done as u64) {
                Ok(0) => return Err(io::ErrorKind::UnexpectedEof.into()),
                Ok(n) => done += n,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(e) => return Err(e),
            }
            // A short read can only be continued from an aligned position.
            if done < want {
                done -= done % a;
            }
        }
        Ok(())
    }
}

/// Heap memory aligned for direct I/O.
pub struct AlignedBuf {
    ptr: std::ptr::NonNull<u8>,
    layout: std::alloc::Layout,
}

impl AlignedBuf {
    /// `len` is rounded up to a multiple of [`DIRECT_ALIGN`].
    pub fn new(len: usize) -> Self {
        let len = len.max(1).next_multiple_of(DIRECT_ALIGN);
        let layout = std::alloc::Layout::from_size_align(len, DIRECT_ALIGN).expect("valid layout");
        // SAFETY: the layout has a non-zero size.
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        let Some(ptr) = std::ptr::NonNull::new(ptr) else {
            std::alloc::handle_alloc_error(layout)
        };
        Self { ptr, layout }
    }
}

impl std::ops::Deref for AlignedBuf {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        // SAFETY: the allocation is initialised, `layout.size()` long and owned by self.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.layout.size()) }
    }
}

impl std::ops::DerefMut for AlignedBuf {
    fn deref_mut(&mut self) -> &mut [u8] {
        // SAFETY: as in deref, and `&mut self` makes the access unique.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.layout.size()) }
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        // SAFETY: allocated in `new` with the same layout.
        unsafe { std::alloc::dealloc(self.ptr.as_ptr(), self.layout) }
    }
}

// SAFETY: AlignedBuf owns its allocation exclusively, like Vec<u8>.
unsafe impl Send for AlignedBuf {}
// SAFETY: shared access only allows reads.
unsafe impl Sync for AlignedBuf {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_across_the_end_of_the_file() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("f");
        let data: Vec<u8> = (0..10_000u32).map(|i| i as u8).collect();
        std::fs::write(&p, &data).unwrap();
        let f = DirectFile::open(&p).unwrap();
        let mut b = AlignedBuf::new(8192);
        f.read_aligned(&mut b, 4096).unwrap();
        assert_eq!(&b[..10_000 - 4096], &data[4096..]);
        assert!(b[10_000 - 4096..].iter().all(|&x| x == 0));
        assert!(f.read_aligned(&mut b[..100], 0).is_err());
        assert!(f.read_aligned(&mut b, 12_288).is_err());
    }
}
