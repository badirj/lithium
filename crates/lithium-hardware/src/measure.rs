use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::CpuInfo;

/// Sustained sequential read bandwidth of main memory. Token generation is limited by it, because
/// every weight is read once per token.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MemoryBandwidth {
    pub single_thread_gb_s: f64,
    pub peak_gb_s: f64,
    /// Thread count at which bandwidth stops growing by more than 5 %.
    pub saturating_threads: u32,
}

const TOTAL_BYTES: usize = 256 << 20;

/// Best of several passes over a buffer far larger than the caches, for 1 to `physical` threads.
pub fn measure_memory_bandwidth(cpu: &CpuInfo) -> MemoryBandwidth {
    let data = vec![1u64; TOTAL_BYTES / 8];
    let mut best = MemoryBandwidth {
        single_thread_gb_s: 0.0,
        peak_gb_s: 0.0,
        saturating_threads: 1,
    };
    for threads in 1..=cpu.physical {
        let gb_s = (0..3).map(|_| pass(&data, threads)).fold(0.0, f64::max);
        if threads == 1 {
            best.single_thread_gb_s = gb_s;
        }
        if gb_s > best.peak_gb_s * 1.05 {
            best.saturating_threads = threads;
        }
        best.peak_gb_s = best.peak_gb_s.max(gb_s);
    }
    best
}

fn pass(data: &[u64], threads: u32) -> f64 {
    let barrier = std::sync::Barrier::new(threads as usize + 1);
    let elapsed = std::thread::scope(|s| {
        for part in data.chunks(data.len().div_ceil(threads as usize)) {
            let barrier = &barrier;
            s.spawn(move || {
                barrier.wait();
                let mut sum = [0u64; 8];
                for c in part.as_chunks::<8>().0 {
                    for (a, b) in sum.iter_mut().zip(c) {
                        *a = a.wrapping_add(*b);
                    }
                }
                std::hint::black_box(sum);
                barrier.wait();
            });
        }
        barrier.wait();
        let t = Instant::now();
        barrier.wait();
        t.elapsed()
    });
    std::mem::size_of_val(data) as f64 / 1e9 / elapsed.as_secs_f64()
}
