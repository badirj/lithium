//! Conversations on disk, so that an application can continue one after a restart without reading it
//! again.
//!
//! The backend writes its state first. A JSON trailer follows, then its length, a checksum of everything
//! before, and a magic number. The state is raw memory of the backend, so a file is only read back if
//! the checksum, the model, the backend version and the type of the KV cache are the same.

use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use lithium_backend::{ChatMessage, KvType};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{Error, Result};

const MAGIC: &[u8; 8] = b"LITHIUM2";
/// Files of version 0.2 have a plain SHA-256.
const OLD_MAGIC: &[u8; 8] = b"LITHIUM1";
const CHUNK: u64 = 256 << 10;
/// Length of the trailer, checksum and magic number.
const TAIL: usize = 8 + 32 + 8;
const MAX_TRAILER: u64 = 64 << 20;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct Trailer {
    pub key: Key,
    pub tokens: usize,
    pub history: Vec<ChatMessage>,
}

/// What must agree before the state of a backend can be loaded.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct Key {
    /// See [`fingerprint`].
    pub model: String,
    pub backend: String,
    pub kv_type: KvType,
}

fn error(e: impl std::fmt::Display) -> Error {
    Error::SavedSession(e.to_string())
}

/// Tell model files apart without reading gigabytes: a hash of the size, the start with the metadata,
/// and samples from the whole file. Other weights differ nearly everywhere.
pub(crate) fn fingerprint(model: &Path) -> Result<String> {
    const START: u64 = 1 << 20;
    const SAMPLES: u64 = 64;
    let mut f = File::open(model).map_err(error)?;
    let len = f.metadata().map_err(error)?.len();
    let mut hash = Sha256::new();
    hash.update(len.to_le_bytes());
    let parts = (1..=SAMPLES).map(|i| (len / SAMPLES * i).saturating_sub(4096));
    for (at, size) in std::iter::once((0, START)).chain(parts.map(|at| (at, 4096))) {
        f.seek(SeekFrom::Start(at)).map_err(error)?;
        std::io::copy(&mut (&mut f).take(size), &mut hash).map_err(error)?;
    }
    Ok(format!("{:x}", hash.finalize()))
}

fn digest(f: &mut File, len: u64) -> std::io::Result<[u8; 32]> {
    f.seek(SeekFrom::Start(0))?;
    let mut hash = Sha256::new();
    if std::io::copy(&mut f.take(len), &mut hash)? != len {
        return Err(std::io::ErrorKind::UnexpectedEof.into());
    }
    Ok(hash.finalize().into())
}

/// SHA-256 of the SHA-256 of all chunks. Several threads share the work, because processors without
/// instructions for it need 0.1 s for 30 MB, and somebody waits for the first word of an answer.
fn chunked_digest(path: &Path, len: u64) -> std::io::Result<[u8; 32]> {
    let sums = Mutex::new(vec![[0u8; 32]; len.div_ceil(CHUNK) as usize]);
    let next = AtomicU64::new(0);
    let work = || -> std::io::Result<()> {
        let mut f = File::open(path)?;
        let mut buffer = vec![0; CHUNK.min(len) as usize];
        loop {
            let at = next.fetch_add(CHUNK, Ordering::Relaxed);
            if at >= len {
                return Ok(());
            }
            let part = &mut buffer[..CHUNK.min(len - at) as usize];
            f.seek(SeekFrom::Start(at))?;
            f.read_exact(part)?;
            let sum = Sha256::digest(part).into();
            sums.lock().expect("no panics above")[(at / CHUNK) as usize] = sum;
        }
    };
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(4));
    std::thread::scope(|s| {
        let others: Vec<_> = (1..threads).map(|_| s.spawn(work)).collect();
        let mut result = work();
        for t in others {
            result = result.and(t.join().expect("no panics above"));
        }
        result
    })?;
    let mut all = Sha256::new();
    for s in sums.into_inner().expect("no panics above") {
        all.update(s);
    }
    Ok(all.finalize().into())
}

/// Create the file with `write_state`, complete it and move it to `path`. An older file at `path` stays
/// intact until then.
pub(crate) fn write(
    path: &Path,
    trailer: &Trailer,
    write_state: impl FnOnce(&Path) -> Result<()>,
) -> Result<()> {
    let mut name = path
        .file_name()
        .ok_or_else(|| error("not a file name"))?
        .to_owned();
    name.push(".part");
    let part = PathBuf::from(path).with_file_name(name);
    let done = write_state(&part).and_then(|()| {
        let mut f = OpenOptions::new().append(true).open(&part).map_err(error)?;
        let json = serde_json::to_vec(trailer).map_err(error)?;
        f.write_all(&json).map_err(error)?;
        f.write_all(&(json.len() as u64).to_le_bytes())
            .map_err(error)?;
        let len = f.metadata().map_err(error)?.len();
        let sum = chunked_digest(&part, len).map_err(error)?;
        f.write_all(&sum)
            .and_then(|()| f.write_all(MAGIC))
            .map_err(error)?;
        f.sync_all().map_err(error)?;
        drop(f);
        std::fs::rename(&part, path).map_err(error)
    });
    if done.is_err() {
        // Nothing to remove if the backend did not create it.
        let _ = std::fs::remove_file(&part);
    }
    done
}

/// Check the whole file and return its trailer.
pub(crate) fn read(path: &Path) -> Result<Trailer> {
    let mut f = File::open(path).map_err(error)?;
    let len = f.metadata().map_err(error)?.len();
    let mut tail = [0; TAIL];
    if len < TAIL as u64 {
        return Err(error("not a saved session"));
    }
    f.seek(SeekFrom::Start(len - TAIL as u64)).map_err(error)?;
    f.read_exact(&mut tail).map_err(error)?;
    let sum = match &tail[40..] {
        m if m == MAGIC => chunked_digest(path, len - 40),
        m if m == OLD_MAGIC => digest(&mut f, len - 40),
        _ => return Err(error("not a saved session, or an incomplete one")),
    };
    let size = u64::from_le_bytes(tail[..8].try_into().expect("8 bytes"));
    if sum.map_err(error)? != tail[8..40] {
        return Err(error("the file is damaged"));
    }
    let start = (len - TAIL as u64)
        .checked_sub(size)
        .filter(|_| size <= MAX_TRAILER)
        .ok_or_else(|| error("the file is damaged"))?;
    let mut json = vec![0; size as usize];
    f.seek(SeekFrom::Start(start)).map_err(error)?;
    f.read_exact(&mut json).map_err(error)?;
    serde_json::from_slice(&json).map_err(error)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn trailer() -> Trailer {
        Trailer {
            key: Key {
                model: "abc".into(),
                backend: "b1".into(),
                kv_type: KvType::Q8,
            },
            tokens: 3,
            history: vec![ChatMessage {
                role: "user".into(),
                content: "Grüße, \"dünya\"".into(),
            }],
        }
    }

    #[test]
    fn every_damage_is_noticed() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("chat.session");
        let state = |p: &Path| std::fs::write(p, b"state of the backend").map_err(error);
        write(&path, &trailer(), state).unwrap();
        assert_eq!(read(&path).unwrap(), trailer());
        let good = std::fs::read(&path).unwrap();
        let mut bad = good.clone();
        for i in 0..good.len() {
            bad[i] ^= 0x10;
            std::fs::write(&path, &bad).unwrap();
            assert!(read(&path).is_err(), "byte {i}");
            bad[i] = good[i];
            std::fs::write(&path, &good[..i]).unwrap();
            assert!(read(&path).is_err(), "length {i}");
        }
    }

    #[test]
    fn chunks_and_old_files() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("chat.session");
        for size in [CHUNK - 1, CHUNK, 5 * CHUNK + 3] {
            let data: Vec<u8> = (0..size).map(|i| (i / 7) as u8).collect();
            write(&path, &trailer(), |p| {
                std::fs::write(p, &data).map_err(error)
            })
            .unwrap();
            assert_eq!(read(&path).unwrap(), trailer());
            let mut bad = std::fs::read(&path).unwrap();
            let at = bad.len() - 100;
            bad[at] ^= 1;
            std::fs::write(&path, &bad).unwrap();
            assert!(read(&path).is_err());
        }
        // As version 0.2 wrote it.
        let mut old = b"state".to_vec();
        let json = serde_json::to_vec(&trailer()).unwrap();
        old.extend(&json);
        old.extend((json.len() as u64).to_le_bytes());
        old.extend(Sha256::digest(&old));
        old.extend(OLD_MAGIC);
        std::fs::write(&path, &old).unwrap();
        assert_eq!(read(&path).unwrap(), trailer());
        old[0] ^= 1;
        std::fs::write(&path, &old).unwrap();
        assert!(read(&path).is_err());
    }

    #[test]
    fn a_failed_save_keeps_the_old_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("chat.session");
        write(&path, &trailer(), |p| {
            std::fs::write(p, b"1").map_err(error)
        })
        .unwrap();
        let failed = write(&path, &trailer(), |p| {
            std::fs::write(p, b"half").map_err(error)?;
            Err(error("disk full"))
        });
        assert!(failed.is_err());
        assert_eq!(read(&path).unwrap(), trailer());
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);
    }
}
