//! Text to tokens and back, for the small vocabularies of such models.

/// The text of every token: a length and that many bytes each. Tokens 3 to 258 are single bytes.
/// Of the others, a lower number means that the token is merged earlier.
#[derive(Clone, Copy)]
pub struct Pieces<'a>(&'a [u8]);

const BYTES: u32 = 3;
const MERGED: u32 = BYTES + 256;

impl<'a> Pieces<'a> {
    pub(crate) fn new(bytes: &'a [u8]) -> Self {
        Self(bytes)
    }

    pub fn iter(&self) -> impl Iterator<Item = &'a [u8]> + use<'a> {
        let mut rest = self.0;
        core::iter::from_fn(move || {
            let (&n, tail) = rest.split_first()?;
            let (piece, tail) = tail.split_at_checked(usize::from(n))?;
            rest = tail;
            Some(piece)
        })
    }

    /// Text of a token; empty for control tokens and tokens that do not exist.
    pub fn text(&self, token: u32) -> &'a [u8] {
        self.iter().nth(token as usize).unwrap_or(&[])
    }

    fn find(&self, a: &[u8], b: &[u8]) -> Option<u32> {
        let same = |p: &[u8]| p.len() == a.len() + b.len() && p.starts_with(a) && p.ends_with(b);
        let at = self.iter().skip(MERGED as usize).position(same)?;
        Some(MERGED + at as u32)
    }

    /// Tokens of a text that begins a story. Returns their number, or `None` if they do not fit.
    pub fn encode(&self, text: &str, into: &mut [u32]) -> Option<usize> {
        *into.first_mut()? = 1;
        let mut n = 1;
        let mut push = |token| {
            *into.get_mut(n)? = token;
            n += 1;
            Some(())
        };
        let mut utf8 = [0; 4];
        for c in core::iter::once(' ').chain(text.chars()) {
            let c = c.encode_utf8(&mut utf8).as_bytes();
            match self.find(c, &[]) {
                Some(token) => push(token)?,
                None => c.iter().try_for_each(|&b| push(BYTES + u32::from(b)))?,
            }
        }
        loop {
            let mut best: Option<(u32, usize)> = None;
            for i in 1..n - 1 {
                let (a, b) = (into[i], into[i + 1]);
                if a >= MERGED
                    && b >= MERGED
                    && let Some(token) = self.find(self.text(a), self.text(b))
                    && best.is_none_or(|(t, _)| token < t)
                {
                    best = Some((token, i));
                }
            }
            let Some((token, i)) = best else {
                return Some(n);
            };
            into[i] = token;
            into.copy_within(i + 2..n, i + 1);
            n -= 1;
        }
    }
}
