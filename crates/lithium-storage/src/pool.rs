use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::JoinHandle;

type Job = Box<dyn FnOnce() + Send>;

/// A few threads that issue blocking reads in parallel. Storage needs a queue depth above one to
/// reach its bandwidth; the queue is bounded so that a burst cannot pile up unbounded work.
pub struct ReadPool {
    tx: Option<SyncSender<Job>>,
    threads: Vec<JoinHandle<()>>,
}

impl ReadPool {
    pub fn new(threads: usize) -> Self {
        let threads = threads.max(1);
        let (tx, rx) = sync_channel::<Job>(threads * 4);
        let rx: Arc<Mutex<Receiver<Job>>> = Arc::new(Mutex::new(rx));
        let threads = (0..threads)
            .map(|i| {
                let rx = rx.clone();
                std::thread::Builder::new()
                    .name(format!("lithium-io-{i}"))
                    .spawn(move || {
                        loop {
                            let job = rx.lock().unwrap_or_else(PoisonError::into_inner).recv();
                            match job {
                                Ok(job) => job(),
                                Err(_) => return,
                            }
                        }
                    })
                    .expect("spawn I/O thread")
            })
            .collect();
        Self {
            tx: Some(tx),
            threads,
        }
    }

    pub fn threads(&self) -> usize {
        self.threads.len()
    }

    /// Run all jobs on the pool and wait for them. Results keep the order of `jobs`.
    pub fn run_all<T, F>(&self, jobs: Vec<F>) -> Vec<T>
    where
        T: Send + 'static,
        F: FnOnce() -> T + Send + 'static,
    {
        let n = jobs.len();
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let tx = self.tx.as_ref().expect("pool is running");
        for (i, job) in jobs.into_iter().enumerate() {
            let done = done_tx.clone();
            let boxed: Job = Box::new(move || {
                let _ = done.send((i, job()));
            });
            tx.send(boxed).expect("I/O threads are alive");
        }
        drop(done_tx);
        let mut out: Vec<Option<T>> = (0..n).map(|_| None).collect();
        for (i, v) in done_rx {
            out[i] = Some(v);
        }
        out.into_iter()
            .map(|v| v.expect("I/O job panicked"))
            .collect()
    }
}

impl Drop for ReadPool {
    fn drop(&mut self) {
        self.tx = None;
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_order_beyond_the_queue_bound() {
        let p = ReadPool::new(3);
        let out = p.run_all((0..100).map(|i| move || i * 2).collect());
        assert_eq!(out, (0..100).map(|i| i * 2).collect::<Vec<_>>());
    }
}
