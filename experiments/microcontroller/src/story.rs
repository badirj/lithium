//! The same story on a chip and on a PC.

use core::fmt::{self, Write};

use lithium_micro::{Error, Eviction, Flash, Memory, Model, Stats, best};

pub const CONTEXT: usize = 256;
const TOKENS: usize = 128;

pub struct Outcome {
    pub tokens: usize,
    /// Hash of all logits.
    pub check: u64,
    pub stats: Stats,
}

pub fn tell<F: Flash>(
    flash: F,
    memory: Memory,
    slots: usize,
    out: &mut impl Write,
) -> Result<Outcome, Error<F::Error>> {
    let mut model = Model::new(flash, memory, CONTEXT, slots, Eviction::Forecast)?;
    let mut table = [0; 4096];
    let pieces = model.pieces(&mut table)?;
    let mut ids = [0; 64];
    let n = (pieces.encode("Once upon a time, a little robot", &mut ids)).ok_or(Error::BadToken)?;
    let (mut token, mut check, mut tokens) = (0, 0u64, 0);
    for i in 0..TOKENS {
        let next = ids[..n].get(i).copied().unwrap_or(token);
        if i > 0 && next < 3 {
            break;
        }
        let _ = write!(out, "{}", Text(pieces.text(next)));
        let logits = model.step(next)?;
        for l in logits {
            check = (check ^ u64::from(l.to_bits())).wrapping_mul(0x100_0000_01b3);
        }
        token = best(logits);
        tokens += 1;
    }
    let _ = writeln!(out);
    Ok(Outcome {
        tokens,
        check,
        stats: model.stats(),
    })
}

struct Text<'a>(&'a [u8]);

impl fmt::Display for Text<'_> {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        self.0
            .utf8_chunks()
            .try_for_each(|c| f.write_str(c.valid()))
    }
}
