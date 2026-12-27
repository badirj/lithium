use std::io::{self, Read, Seek, SeekFrom};

use crate::Registry;

/// Size of one HTTP range request. Large enough for most GGUF headers in two or three requests.
const CHUNK: u64 = 4 << 20;

/// A remote file read through HTTP range requests, keeping the last chunk.
pub struct RangeReader<'a> {
    registry: &'a Registry,
    url: String,
    size: u64,
    pos: u64,
    start: u64,
    chunk: Vec<u8>,
}

impl<'a> RangeReader<'a> {
    pub fn new(registry: &'a Registry, url: String, size: u64) -> Self {
        Self {
            registry,
            url,
            size,
            pos: 0,
            start: 0,
            chunk: Vec::new(),
        }
    }

    fn fill(&mut self) -> io::Result<()> {
        let end = (self.pos + CHUNK).min(self.size);
        let req = self
            .registry
            .get(&self.url)
            .set("Range", &format!("bytes={}-{}", self.pos, end - 1));
        let resp = self
            .registry
            .call(&self.url, req)
            .map_err(io::Error::other)?;
        if resp.status() != 206 {
            return Err(io::Error::other("server does not support range requests"));
        }
        self.chunk.clear();
        resp.into_reader()
            .take(end - self.pos)
            .read_to_end(&mut self.chunk)?;
        self.start = self.pos;
        Ok(())
    }
}

impl Read for RangeReader<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if self.pos >= self.size || buf.is_empty() {
            return Ok(0);
        }
        if self.pos < self.start || self.pos >= self.start + self.chunk.len() as u64 {
            self.fill()?;
        }
        let rest = &self.chunk[(self.pos - self.start) as usize..];
        let n = rest.len().min(buf.len());
        buf[..n].copy_from_slice(&rest[..n]);
        self.pos += n as u64;
        Ok(n)
    }
}

impl Seek for RangeReader<'_> {
    fn seek(&mut self, to: SeekFrom) -> io::Result<u64> {
        let new = match to {
            SeekFrom::Start(n) => Some(n),
            SeekFrom::Current(d) => self.pos.checked_add_signed(d),
            SeekFrom::End(d) => self.size.checked_add_signed(d),
        };
        self.pos = new.ok_or(io::ErrorKind::InvalidInput)?;
        Ok(self.pos)
    }
}
