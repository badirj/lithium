//! Matrices with 8 or 4 bits for each weight, times a vector with 8 bits for each number.

use crate::{GROUP, MAX_GROUPS};

/// Scales of an input vector, one for each group.
pub(crate) type Scales = [f32; MAX_GROUPS];

/// A matrix in a byte array: first one scale for each group, then the weights, row by row.
#[derive(Clone, Copy)]
pub(crate) struct Matrix {
    pub at: usize,
    pub rows: usize,
    pub columns: usize,
    pub bits: usize,
}

pub(crate) fn float(bytes: &[u8], at: usize) -> f32 {
    f32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
}

pub(crate) fn dequantize(from: &[u8], scale: f32, into: &mut [f32]) {
    for (x, &v) in into.iter_mut().zip(from) {
        *x = scale * f32::from(v as i8);
    }
}

/// Every group gets a scale of its own, so that one large number does not blur all others.
pub(crate) fn quantize(from: &[f32], into: &mut [u8]) -> Scales {
    let mut scales = [0.0; MAX_GROUPS];
    let groups = from.chunks(GROUP).zip(into.chunks_mut(GROUP));
    for ((from, into), scale) in groups.zip(&mut scales) {
        let largest = from.iter().fold(0f32, |m, v| m.max(v.abs()));
        if largest == 0.0 {
            into.fill(0);
            continue;
        }
        *scale = largest / 127.0;
        let inverse = 127.0 / largest;
        for (i, v) in into.iter_mut().zip(from) {
            // Rounds half away from zero, as an integer operation that every chip has.
            let v = v * inverse;
            *i = (if v < 0.0 { v - 0.5 } else { v + 0.5 }) as i32 as i8 as u8;
        }
    }
    scales
}

impl Matrix {
    pub fn bytes(rows: usize, columns: usize, bits: usize) -> usize {
        rows * columns / GROUP * (4 + GROUP * bits / 8)
    }

    fn weights(&self) -> usize {
        self.at + self.rows * self.columns / GROUP * 4
    }

    /// One row of an 8-bit matrix as numbers.
    pub fn row(&self, bytes: &[u8], row: usize, into: &mut [f32]) {
        let groups = self.columns / GROUP;
        for (g, into) in into.as_chunks_mut::<GROUP>().0.iter_mut().enumerate() {
            let i = row * groups + g;
            let from = &bytes[self.weights() + i * GROUP..][..GROUP];
            dequantize(from, float(bytes, self.at + 4 * i), into);
        }
    }

    pub fn multiply(&self, bytes: &[u8], input: &[u8], scales: Scales, into: &mut [f32]) {
        let groups = self.columns / GROUP;
        let size = GROUP * self.bits / 8;
        let mut weights = bytes[self.weights()..].chunks_exact(size);
        let mut at = self.at;
        for y in &mut into[..self.rows] {
            *y = 0.0;
            for (x, scale) in input.as_chunks::<GROUP>().0.iter().zip(scales).take(groups) {
                let Some(w) = weights.next() else { return };
                let dot = if self.bits == 8 {
                    dot8(w, x)
                } else {
                    dot4(w, x)
                };
                *y += dot as f32 * (float(bytes, at) * scale);
                at += 4;
            }
        }
    }
}

fn dot8(w: &[u8], x: &[u8]) -> i32 {
    let pairs = w.iter().zip(x);
    pairs
        .map(|(&w, &x)| i32::from(w as i8) * i32::from(x as i8))
        .sum()
}

/// The first half of the group is in the low halves of the bytes, the second in the high ones.
fn dot4(w: &[u8], x: &[u8]) -> i32 {
    let (low, high) = x.split_at(GROUP / 2);
    let mut sum = 0;
    for ((&w, &a), &b) in w.iter().zip(low).zip(high) {
        sum += i32::from((w << 4) as i8 >> 4) * i32::from(a as i8);
        sum += i32::from(w as i8 >> 4) * i32::from(b as i8);
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn four_bits_give_the_same_sum_as_eight() {
        let weight = |i: usize| (i * 5 % 15) as i8 - 7;
        let mut packed = [0u8; GROUP / 2];
        let mut plain = [0u8; GROUP];
        let mut x = [0u8; GROUP];
        for i in 0..GROUP {
            plain[i] = weight(i) as u8;
            x[i] = (i * 37 % 255) as u8;
        }
        for (i, p) in packed.iter_mut().enumerate() {
            *p = (weight(i) as u8 & 15) | ((weight(i + GROUP / 2) as u8) << 4);
        }
        assert_eq!(dot4(&packed, &x), dot8(&plain, &x));
    }

    #[test]
    fn quantized_numbers_stay_close() {
        let mut from = [0f32; 2 * GROUP];
        for (i, v) in from.iter_mut().enumerate() {
            *v = (i as f32 - 40.0) * if i < GROUP { 0.01 } else { 3.0 };
        }
        let mut bytes = [0; 2 * GROUP];
        let scales = quantize(&from, &mut bytes);
        for (i, v) in from.iter().enumerate() {
            let back = f32::from(bytes[i] as i8) * scales[i / GROUP];
            assert!((back - v).abs() <= 0.51 * scales[i / GROUP]);
        }
    }
}
