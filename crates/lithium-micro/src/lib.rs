//! Experiment: a mixture-of-experts language model on a microcontroller.
//!
//! The weights stay in flash. Memory holds the small part that every token needs, the KV cache and a few
//! experts. There is no allocator, no operating system and no unsafe code: the caller lends three
//! slices, and [`Header::needs`] says how long they must be.
//!
//! Every result is the same on every processor: integer sums, IEEE arithmetic in a fixed order and
//! `libm`. A test on a PC therefore says what a chip will compute, but not how fast.
//!
//! See docs/research/microcontrollers.md. The files are made by scripts/micro/convert.py.
#![no_std]
#![forbid(unsafe_code)]

mod cache;
mod tensor;
mod text;

use cache::{Cache, Next};
pub use cache::{Eviction, Stats};
use tensor::{Matrix, float, quantize};
pub use text::Pieces;

/// Where the model is. On a chip this is flash, mapped or read through a driver.
pub trait Flash {
    type Error;
    fn read(&mut self, offset: u32, into: &mut [u8]) -> Result<(), Self::Error>;
}

/// Flash that is mapped into the address space.
impl Flash for &[u8] {
    type Error = ();
    fn read(&mut self, offset: u32, into: &mut [u8]) -> Result<(), ()> {
        let from = offset as usize;
        let part = self.get(from..from + into.len()).ok_or(())?;
        into.copy_from_slice(part);
        Ok(())
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum Error<E> {
    Flash(E),
    /// Not a file of this version, or its numbers contradict each other.
    BadFile,
    /// A lent slice is shorter than [`Header::needs`] says.
    TooLittleMemory,
    /// The context is full, or the token does not exist.
    BadToken,
}

/// Lengths of the three slices to lend.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Needs {
    pub bytes: usize,
    pub floats: usize,
    pub words: usize,
}

impl Needs {
    pub fn total_bytes(&self) -> usize {
        self.bytes + 4 * (self.floats + self.words)
    }
}

pub struct Memory<'a> {
    pub bytes: &'a mut [u8],
    pub floats: &'a mut [f32],
    pub words: &'a mut [u32],
}

/// Shape of a model.
#[derive(Debug, Clone, Copy)]
pub struct Header {
    pub width: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub hidden: usize,
    pub vocabulary: usize,
    /// Longest context that the model was trained for.
    pub context: usize,
    pub experts: usize,
    pub experts_used: usize,
    pub expert_bits: usize,
    /// Everything that each token needs, right behind the header.
    core_bytes: usize,
    /// Text of the tokens, behind the core.
    text_bytes: usize,
    /// First expert.
    experts_at: usize,
}

const HEADER: usize = 64;
const MAGIC: u32 = u32::from_le_bytes(*b"LMIC");
/// Weights that share a scale.
const GROUP: usize = 64;
const MAX_USED: usize = 4;
const MAX_GROUPS: usize = 16;

impl Header {
    pub fn read<F: Flash>(flash: &mut F) -> Result<Self, Error<F::Error>> {
        let mut raw = [0; HEADER];
        flash.read(0, &mut raw).map_err(Error::Flash)?;
        let mut n = [0usize; HEADER / 4];
        for (n, b) in n.iter_mut().zip(raw.as_chunks::<4>().0) {
            *n = u32::from_le_bytes(*b) as usize;
        }
        let h = Self {
            width: n[2],
            layers: n[3],
            heads: n[4],
            kv_heads: n[5],
            hidden: n[6],
            vocabulary: n[7],
            context: n[8],
            experts: n[9],
            experts_used: n[10],
            expert_bits: n[11],
            core_bytes: n[12],
            text_bytes: n[13],
            experts_at: n[14],
        };
        let small = [h.width, h.layers, h.heads, h.kv_heads, h.hidden, h.context];
        let good = n[0] == MAGIC as usize
            && n[1] == 1
            && small.iter().all(|&v| (1..=4096).contains(&v))
            && (2..=65536).contains(&h.vocabulary)
            && (1..=4096).contains(&h.experts)
            && h.width.is_multiple_of(GROUP)
            && h.hidden.is_multiple_of(GROUP)
            && h.width.is_multiple_of(2 * h.heads)
            && h.heads.is_multiple_of(h.kv_heads)
            // One scale for the keys of a token, and room for the scales of an input.
            && h.kv_width() <= GROUP
            && h.width.max(h.hidden) <= GROUP * MAX_GROUPS
            && (1..=MAX_USED.min(h.experts)).contains(&h.experts_used)
            && matches!(h.expert_bits, 4 | 8)
            && h.core_bytes == h.core().end
            && h.text_bytes < 1 << 20
            && h.experts_at >= HEADER + h.core_bytes + h.text_bytes
            && (h.layers * h.experts)
                .checked_mul(h.expert_bytes())
                .and_then(|b| b.checked_add(h.experts_at))
                .is_some_and(|end| u32::try_from(end).is_ok());
        if good { Ok(h) } else { Err(Error::BadFile) }
    }

    /// What one expert takes in flash and in memory.
    pub fn expert_bytes(&self) -> usize {
        3 * Matrix::bytes(self.hidden, self.width, self.expert_bits)
    }

    /// Keys or values of one token in one layer.
    fn kv_width(&self) -> usize {
        self.width / self.heads * self.kv_heads
    }

    /// Slices to lend for `context` tokens and `slots` experts in memory.
    pub fn needs(&self, context: usize, slots: usize) -> Needs {
        Needs {
            bytes: self.core_bytes
                + self.layers * context * 2 * self.kv_width()
                + slots * self.expert_bytes()
                + self.width.max(self.hidden),
            floats: self.layers * context * 2
                + 3 * self.width
                + 2 * self.kv_width()
                + 2 * self.hidden
                + self.vocabulary.max(self.experts)
                + Cache::floats(self.layers, self.experts),
            words: Cache::words(slots),
        }
    }

    fn core(&self) -> Core {
        let mut at = 0;
        let mut matrix = |rows, columns| {
            let m = Matrix {
                at,
                rows,
                columns,
                bits: 8,
            };
            at += Matrix::bytes(rows, columns, 8);
            m
        };
        let kv = self.kv_width();
        let layer = [
            matrix(self.width, self.width),
            matrix(kv, self.width),
            matrix(kv, self.width),
            matrix(self.width, self.width),
            matrix(self.experts, self.width),
        ];
        let layer_bytes = at;
        at *= self.layers;
        let embedding = Matrix {
            at,
            rows: self.vocabulary,
            columns: self.width,
            bits: 8,
        };
        let norms = at + Matrix::bytes(self.vocabulary, self.width, 8);
        Core {
            layer,
            layer_bytes,
            embedding,
            norms,
            end: norms + (2 * self.layers + 1) * self.width * 4,
        }
    }
}

/// Where everything is in the core.
#[derive(Clone, Copy)]
struct Core {
    /// Query, key, value, output and router of the first layer.
    layer: [Matrix; 5],
    layer_bytes: usize,
    embedding: Matrix,
    /// Two for each layer, then the last one.
    norms: usize,
    end: usize,
}

pub struct Model<'a, F> {
    header: Header,
    core: Core,
    flash: F,
    cache: Cache<'a>,
    weights: &'a mut [u8],
    /// Keys and values as 8-bit numbers with one scale for each vector.
    kv: &'a mut [u8],
    kv_scales: &'a mut [f32],
    /// Input of a matrix as 8-bit numbers.
    input: &'a mut [u8],
    x: &'a mut [f32],
    h: &'a mut [f32],
    y: &'a mut [f32],
    k: &'a mut [f32],
    v: &'a mut [f32],
    a: &'a mut [f32],
    b: &'a mut [f32],
    logits: &'a mut [f32],
    context: usize,
    used: usize,
}

fn take<'a, T>(from: &mut &'a mut [T], n: usize) -> Option<&'a mut [T]> {
    core::mem::take(from)
        .split_at_mut_checked(n)
        .map(|(a, rest)| {
            *from = rest;
            a
        })
}

impl<'a, F: Flash> Model<'a, F> {
    /// Reads the part of the model that every token needs. `slots` experts stay in memory.
    pub fn new(
        mut flash: F,
        memory: Memory<'a>,
        context: usize,
        slots: usize,
        eviction: Eviction,
    ) -> Result<Self, Error<F::Error>> {
        let header = Header::read(&mut flash)?;
        let h = &header;
        let slots = slots.min(h.layers * h.experts);
        let context = context.min(h.context);
        if slots == 0 || context == 0 {
            return Err(Error::TooLittleMemory);
        }
        let Memory {
            mut bytes,
            mut floats,
            words,
        } = memory;
        let (b, f) = (&mut bytes, &mut floats);
        let kv = h.layers * context * 2;
        let model = (|| {
            Some(Self {
                core: h.core(),
                weights: take(b, h.core_bytes)?,
                kv: take(b, kv * h.kv_width())?,
                input: take(b, h.width.max(h.hidden))?,
                kv_scales: take(f, kv)?,
                x: take(f, h.width)?,
                h: take(f, h.width)?,
                y: take(f, h.width)?,
                k: take(f, h.kv_width())?,
                v: take(f, h.kv_width())?,
                a: take(f, h.hidden)?,
                b: take(f, h.hidden)?,
                logits: take(f, h.vocabulary.max(h.experts))?,
                cache: Cache::new(
                    eviction,
                    [h.layers, h.experts, h.expert_bytes()],
                    take(b, slots * h.expert_bytes())?,
                    take(f, Cache::floats(h.layers, h.experts))?,
                    words.get_mut(..Cache::words(slots))?,
                ),
                flash,
                context,
                used: 0,
                header,
            })
        })();
        let mut model = model.ok_or(Error::TooLittleMemory)?;
        (model.flash)
            .read(HEADER as u32, model.weights)
            .map_err(Error::Flash)?;
        Ok(model)
    }

    pub fn header(&self) -> &Header {
        &self.header
    }

    /// Tokens in the context.
    pub fn used(&self) -> usize {
        self.used
    }

    pub fn stats(&self) -> Stats {
        self.cache.stats
    }

    /// Forget the context. The experts stay in memory.
    pub fn clear(&mut self) {
        self.used = 0;
    }

    /// Text of the tokens, for as long as `buffer` lives.
    pub fn pieces<'b>(&mut self, buffer: &'b mut [u8]) -> Result<Pieces<'b>, Error<F::Error>> {
        let buffer = (buffer.get_mut(..self.header.text_bytes)).ok_or(Error::TooLittleMemory)?;
        let at = HEADER + self.header.core_bytes;
        self.flash.read(at as u32, buffer).map_err(Error::Flash)?;
        Ok(Pieces::new(buffer))
    }

    /// Append a token. Returns the logits of the next one.
    pub fn step(&mut self, token: u32) -> Result<&[f32], Error<F::Error>> {
        let token = token as usize;
        if token >= self.header.vocabulary || self.used >= self.context {
            return Err(Error::BadToken);
        }
        self.core.embedding.row(self.weights, token, self.x);
        for layer in 0..self.header.layers {
            self.attend(layer);
            self.think(layer)?;
        }
        self.used += 1;
        self.normalize(2 * self.header.layers, true);
        let scales = quantize(self.x, self.input);
        let logits = &mut self.logits[..self.header.vocabulary];
        (self.core.embedding).multiply(self.weights, self.input, scales, logits);
        Ok(logits)
    }

    /// RMS norm from `x` to `h`, or in place.
    fn normalize(&mut self, which: usize, in_place: bool) {
        let n = self.x.len();
        let mean = self.x.iter().map(|v| v * v).sum::<f32>() / n as f32;
        let scale = 1.0 / libm::sqrtf(mean + 1e-5);
        let at = self.core.norms + which * n * 4;
        for i in 0..n {
            let v = self.x[i] * scale * float(self.weights, at + 4 * i);
            if in_place {
                self.x[i] = v
            } else {
                self.h[i] = v
            }
        }
    }

    fn matrix(&self, layer: usize, which: usize) -> Matrix {
        let mut m = self.core.layer[which];
        m.at += layer * self.core.layer_bytes;
        m
    }

    fn attend(&mut self, layer: usize) {
        let Header {
            width,
            heads,
            kv_heads,
            ..
        } = self.header;
        let (size, kv) = (width / heads, self.header.kv_width());
        self.normalize(2 * layer, false);
        let scale = quantize(self.h, self.input);
        let [query, key, value, output] = [0, 1, 2, 3].map(|i| self.matrix(layer, i));
        query.multiply(self.weights, self.input, scale, self.y);
        key.multiply(self.weights, self.input, scale, self.k);
        value.multiply(self.weights, self.input, scale, self.v);
        for i in 0..size / 2 {
            let speed = libm::expf(-9.210_340_4 * (2 * i) as f32 / size as f32);
            let angle = self.used as f32 * speed;
            let (sin, cos) = (libm::sinf(angle), libm::cosf(angle));
            for head in self
                .y
                .chunks_exact_mut(size)
                .chain(self.k.chunks_exact_mut(size))
            {
                let (r, j) = (head[2 * i], head[2 * i + 1]);
                head[2 * i] = r * cos - j * sin;
                head[2 * i + 1] = r * sin + j * cos;
            }
        }
        let first = layer * self.context * 2;
        for (part, from) in [&*self.k, &*self.v].into_iter().enumerate() {
            let i = first + part * self.context + self.used;
            self.kv_scales[i] = quantize(from, &mut self.kv[i * kv..][..kv])[0];
        }
        let tokens = self.used + 1;
        self.h.fill(0.0);
        for head in 0..heads {
            let shift = head * kv_heads / heads * size;
            let q = &self.y[head * size..][..size];
            let stored = |part: usize, t: usize| {
                let i = first + part * self.context + t;
                (&self.kv[i * kv + shift..][..size], self.kv_scales[i])
            };
            let root = 1.0 / libm::sqrtf(size as f32);
            let score = |t: usize| {
                let (k, scale) = stored(0, t);
                let dot: f32 = q.iter().zip(k).map(|(q, &k)| q * f32::from(k as i8)).sum();
                dot * scale * root
            };
            let highest = (0..tokens).map(score).fold(f32::MIN, f32::max);
            let mut sum = 0.0;
            let out = &mut self.h[head * size..][..size];
            for t in 0..tokens {
                let weight = libm::expf(score(t) - highest);
                sum += weight;
                let (v, scale) = stored(1, t);
                for (o, &v) in out.iter_mut().zip(v) {
                    *o += weight * scale * f32::from(v as i8);
                }
            }
            out.iter_mut().for_each(|o| *o /= sum);
        }
        let scale = quantize(self.h, self.input);
        output.multiply(self.weights, self.input, scale, self.y);
        self.x.iter_mut().zip(&*self.y).for_each(|(x, y)| *x += y);
    }

    /// The mixture of experts of a layer.
    fn think(&mut self, layer: usize) -> Result<(), Error<F::Error>> {
        let Header {
            width,
            hidden,
            experts,
            experts_used,
            expert_bits,
            ..
        } = self.header;
        self.normalize(2 * layer + 1, false);
        let scale = quantize(self.h, self.input);
        let router = self.matrix(layer, 4);
        let scores = &mut self.logits[..experts];
        router.multiply(self.weights, self.input, scale, scores);
        let mut chosen = [(0usize, 0f32); MAX_USED];
        let chosen = &mut chosen[..experts_used];
        for slot in chosen.iter_mut() {
            let mut best = 0;
            for e in 1..experts {
                if scores[e] > scores[best] {
                    best = e;
                }
            }
            *slot = (best, scores[best]);
            scores[best] = f32::NEG_INFINITY;
        }
        let highest = chosen[0].1;
        chosen
            .iter_mut()
            .for_each(|c| c.1 = libm::expf(c.1 - highest));
        let sum: f32 = chosen.iter().map(|c| c.1).sum();

        let part = Matrix::bytes(hidden, width, expert_bits);
        let matrix = |i, rows, columns| Matrix {
            at: i * part,
            rows,
            columns,
            bits: expert_bits,
        };
        let (gate, up, down) = (
            matrix(0, hidden, width),
            matrix(1, hidden, width),
            matrix(2, width, hidden),
        );
        self.cache.visit(layer, chosen);
        for (i, &(expert, weight)) in chosen.iter().enumerate() {
            let next = Next {
                layer,
                chosen: &chosen[i..],
            };
            let at =
                self.header.experts_at + (layer * experts + expert) * self.header.expert_bytes();
            let weights = (self.cache)
                .get(expert, &next, |into| self.flash.read(at as u32, into))
                .map_err(Error::Flash)?;
            // The first expert changed the input.
            let scale = quantize(self.h, self.input);
            gate.multiply(weights, self.input, scale, self.a);
            up.multiply(weights, self.input, scale, self.b);
            for (a, b) in self.a.iter_mut().zip(&*self.b) {
                *a = *a / (1.0 + libm::expf(-*a)) * b;
            }
            let scale = quantize(self.a, self.input);
            down.multiply(weights, self.input, scale, self.y);
            let weight = weight / sum;
            self.x
                .iter_mut()
                .zip(&*self.y)
                .for_each(|(x, y)| *x += weight * y);
        }
        Ok(())
    }
}

/// The most likely token.
pub fn best(logits: &[f32]) -> u32 {
    let mut best = 0;
    for (i, l) in logits.iter().enumerate() {
        if *l > logits[best] {
            best = i;
        }
    }
    best as u32
}
