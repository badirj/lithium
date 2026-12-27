use std::io;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::{AlignedBuf, DirectFile, ReadPool};

/// Measured read performance of the storage that holds one file.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StorageProfile {
    pub sequential_mb_s: f64,
    /// 256 KiB reads at random offsets, roughly one expert tensor, one at a time.
    pub random_256k_qd1_mb_s: f64,
    /// The same with [`Self::queue_depth`] reads in flight.
    pub random_256k_parallel_mb_s: f64,
    pub random_4k_latency_us: f64,
    pub queue_depth: usize,
    /// False if the OS file cache could not be bypassed; the numbers then describe RAM.
    pub direct: bool,
}

const SEQ_BLOCK: usize = 4 << 20;
const RND_BLOCK: usize = 256 << 10;

/// Measure read speed on an existing file of at least 64 MiB. Reads at most about 450 MiB and
/// writes nothing.
pub fn probe_storage(path: &Path, queue_depth: usize) -> io::Result<StorageProfile> {
    let file = Arc::new(DirectFile::open(path)?);
    if file.len() < 64 << 20 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "storage probe needs a file of at least 64 MiB",
        ));
    }
    let mb_s = |bytes: usize, t: Instant| bytes as f64 / 1e6 / t.elapsed().as_secs_f64();
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    let mut offset = |block: usize| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed % (file.len() / block as u64) * block as u64
    };

    let blocks = (file.len() as usize / SEQ_BLOCK).min(48);
    let mut buf = AlignedBuf::new(SEQ_BLOCK);
    let t = Instant::now();
    for i in 0..blocks {
        file.read_aligned(&mut buf, (i * SEQ_BLOCK) as u64)?;
    }
    let sequential_mb_s = mb_s(blocks * SEQ_BLOCK, t);

    let n = 256;
    let t = Instant::now();
    for _ in 0..n {
        file.read_aligned(&mut buf[..RND_BLOCK], offset(RND_BLOCK))?;
    }
    let random_256k_qd1_mb_s = mb_s(n * RND_BLOCK, t);

    let pool = ReadPool::new(queue_depth);
    let jobs: Vec<_> = (0..queue_depth)
        .map(|_| {
            let offsets: Vec<u64> = (0..512 / queue_depth).map(|_| offset(RND_BLOCK)).collect();
            let file = file.clone();
            move || -> io::Result<usize> {
                let mut buf = AlignedBuf::new(RND_BLOCK);
                for o in &offsets {
                    file.read_aligned(&mut buf, *o)?;
                }
                Ok(offsets.len() * RND_BLOCK)
            }
        })
        .collect();
    let t = Instant::now();
    let bytes = pool.run_all(jobs).into_iter().sum::<io::Result<usize>>()?;
    let random_256k_parallel_mb_s = mb_s(bytes, t);

    let n = 256;
    let t = Instant::now();
    for _ in 0..n {
        file.read_aligned(&mut buf[..4096], offset(4096))?;
    }
    Ok(StorageProfile {
        sequential_mb_s,
        random_256k_qd1_mb_s,
        random_256k_parallel_mb_s,
        random_4k_latency_us: t.elapsed().as_secs_f64() * 1e6 / f64::from(n),
        queue_depth,
        direct: file.is_direct(),
    })
}
