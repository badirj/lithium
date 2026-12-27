use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::JoinHandle;
use std::time::Duration;

use serde::Serialize;

use crate::process_memory;

/// Resident memory observed while a [`MemorySampler`] was running.
#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct MemoryTrace {
    pub samples: u64,
    pub start_rss: u64,
    pub peak_rss: u64,
    pub average_rss: u64,
    pub peak_private: u64,
}

/// Samples resident memory on a background thread. The OS-reported peak covers the whole process
/// lifetime, so a per-run peak has to be sampled.
pub struct MemorySampler {
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<MemoryTrace>>,
}

impl MemorySampler {
    pub fn start(interval: Duration) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let flag = stop.clone();
        let thread = std::thread::spawn(move || {
            let mut t = MemoryTrace {
                start_rss: process_memory().map_or(0, |m| m.rss),
                ..Default::default()
            };
            let mut sum = 0u128;
            loop {
                // Read the flag first so that one sample is always taken after stop is requested.
                let last = flag.load(Ordering::Acquire);
                if let Some(m) = process_memory() {
                    t.samples += 1;
                    sum += u128::from(m.rss);
                    t.peak_rss = t.peak_rss.max(m.rss);
                    t.peak_private = t.peak_private.max(m.private);
                }
                if last {
                    break;
                }
                std::thread::park_timeout(interval);
            }
            t.average_rss = (sum / u128::from(t.samples.max(1))) as u64;
            t
        });
        Self {
            stop,
            thread: Some(thread),
        }
    }

    pub fn stop(mut self) -> MemoryTrace {
        self.finish()
    }

    fn finish(&mut self) -> MemoryTrace {
        self.stop.store(true, Ordering::Release);
        match self.thread.take() {
            Some(t) => {
                t.thread().unpark();
                t.join().unwrap_or_default()
            }
            None => MemoryTrace::default(),
        }
    }
}

impl Drop for MemorySampler {
    fn drop(&mut self) {
        self.finish();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sees_an_allocation() {
        let s = MemorySampler::start(Duration::from_millis(2));
        std::thread::sleep(Duration::from_millis(20));
        let v = std::hint::black_box(vec![1u8; 64 << 20]);
        std::thread::sleep(Duration::from_millis(20));
        drop(v);
        let t = s.stop();
        assert!(t.samples > 1);
        assert!(t.peak_rss >= t.start_rss + (48 << 20), "{t:?}");
    }
}
