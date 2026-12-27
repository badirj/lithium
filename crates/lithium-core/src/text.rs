/// Turns token bytes into text. A character can be split over several tokens, and a stop string
/// over several pieces, so output is held back until it is certain.
pub struct TextStream {
    bytes: Vec<u8>,
    pending: String,
    stops: Vec<String>,
    pub stopped: bool,
}

impl TextStream {
    pub fn new(stops: &[String]) -> Self {
        Self {
            bytes: Vec::new(),
            pending: String::new(),
            stops: stops.iter().filter(|s| !s.is_empty()).cloned().collect(),
            stopped: false,
        }
    }

    /// Add token bytes and return the text that can be shown now.
    pub fn push(&mut self, bytes: &[u8]) -> String {
        if self.stopped {
            return String::new();
        }
        self.bytes.extend_from_slice(bytes);
        self.decode(false);
        if let Some(at) = self.stops.iter().filter_map(|s| self.pending.find(s)).min() {
            self.stopped = true;
            self.pending.truncate(at);
            return std::mem::take(&mut self.pending);
        }
        // Keep the longest tail that could be the beginning of a stop string.
        let hold = self
            .stops
            .iter()
            .flat_map(|s| s.char_indices().skip(1).map(|(i, _)| &s[..i]))
            .filter(|prefix| self.pending.ends_with(prefix))
            .map(str::len)
            .max()
            .unwrap_or(0);
        let tail = self.pending.split_off(self.pending.len() - hold);
        std::mem::replace(&mut self.pending, tail)
    }

    /// Text that was held back, once no more tokens follow.
    pub fn finish(&mut self) -> String {
        if self.stopped {
            return String::new();
        }
        self.decode(true);
        std::mem::take(&mut self.pending)
    }

    fn decode(&mut self, last: bool) {
        loop {
            match std::str::from_utf8(&self.bytes) {
                Ok(s) => {
                    self.pending.push_str(s);
                    self.bytes.clear();
                    return;
                }
                Err(e) => {
                    let valid = e.valid_up_to();
                    let good = String::from_utf8_lossy(&self.bytes[..valid]).into_owned();
                    self.pending.push_str(&good);
                    let bad = match e.error_len() {
                        Some(n) => n,
                        None if last => self.bytes.len() - valid,
                        None => {
                            self.bytes.drain(..valid);
                            return;
                        }
                    };
                    self.pending.push(char::REPLACEMENT_CHARACTER);
                    self.bytes.drain(..valid + bad);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn joins_split_characters() {
        let mut t = TextStream::new(&[]);
        let b = "ağ😀".as_bytes();
        let out: String = b.iter().map(|x| t.push(&[*x])).collect();
        assert_eq!(out, "ağ😀");
        assert_eq!(t.push(&b[1..2]), "");
        assert_eq!(t.finish(), "\u{fffd}");
    }

    #[test]
    fn invalid_bytes_do_not_block_the_stream() {
        let mut t = TextStream::new(&[]);
        assert_eq!(t.push(b"a\xffb"), "a\u{fffd}b");
    }

    #[test]
    fn stops_across_pieces_and_releases_false_alarms() {
        let mut t = TextStream::new(&["</end>".into(), "ü!".into()]);
        assert_eq!(t.push(b"hi </e"), "hi ");
        assert_eq!(t.push(b"x"), "</ex");
        assert_eq!(t.push("ü".as_bytes()), "");
        assert_eq!(t.push(b"."), "ü.");
        assert_eq!(t.push(b"a</en"), "a");
        assert_eq!(t.push(b"d>zzz"), "");
        assert!(t.stopped);
        assert_eq!(t.finish(), "");
    }
}
