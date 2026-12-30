//! Search without a second model: BM25 over sequences of four letters.
//!
//! Whole words fail in languages that build long words. With Turkish questions, four letters found the right
//! passage first in 79 % of the cases and words in 66 % (docs/research/document-questions.md).

use std::collections::HashMap;

use unicode_normalization::{UnicodeNormalization, char::is_combining_mark};

const N: usize = 4;
const K: f32 = 1.2;
const B: f32 = 0.75;

#[derive(Default)]
pub struct Index {
    /// For each sequence, the texts that contain it and how often.
    postings: HashMap<[char; N], Vec<(u32, f32)>>,
    lengths: Vec<f32>,
}

impl Index {
    pub fn new<'a>(texts: impl IntoIterator<Item = &'a str>) -> Self {
        let mut s = Self::default();
        for (i, text) in texts.into_iter().enumerate() {
            let mut counts: HashMap<[char; N], f32> = HashMap::new();
            let mut n = 0.0;
            grams(text, &mut |g| {
                *counts.entry(g).or_default() += 1.0;
                n += 1.0;
            });
            for (g, c) in counts {
                s.postings.entry(g).or_default().push((i as u32, c));
            }
            s.lengths.push(n);
        }
        s
    }

    /// The texts that fit the question, best first, with their scores.
    pub fn search(&self, question: &str) -> Vec<(usize, f32)> {
        let total = self.lengths.len() as f32;
        let mean = self.lengths.iter().sum::<f32>() / total.max(1.0);
        let mut query = Vec::new();
        grams(question, &mut |g| query.push(g));
        query.sort_unstable();
        query.dedup();
        let mut scores = vec![0.0f32; self.lengths.len()];
        for p in query.iter().filter_map(|g| self.postings.get(g)) {
            let df = p.len() as f32;
            let idf = (1.0 + (total - df + 0.5) / (df + 0.5)).ln();
            for &(i, c) in p {
                let long = 1.0 - B + B * self.lengths[i as usize] / mean;
                scores[i as usize] += idf * c * (K + 1.0) / (c + K * long);
            }
        }
        let mut out: Vec<_> = scores
            .into_iter()
            .enumerate()
            .filter(|&(_, s)| s > 0.0)
            .collect();
        out.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        out
    }
}

/// Sequences of four characters inside words, which are framed by spaces. Case, accents and the dots of
/// the Turkish i do not count, because people leave them out when they type.
fn grams(text: &str, f: &mut dyn FnMut([char; N])) {
    let mut word: Vec<char> = vec![' '];
    let folded = text
        .nfkd()
        .filter(|c| !is_combining_mark(*c))
        .flat_map(char::to_lowercase)
        .filter(|c| !is_combining_mark(*c))
        .map(|c| if c == 'ı' { 'i' } else { c })
        .chain([' ']);
    for c in folded {
        if c.is_alphanumeric() || c == '_' {
            word.push(c);
            continue;
        }
        if word.len() > 1 {
            word.push(' ');
            if word.len() < N {
                word.resize(N, ' ');
            }
            for w in word.windows(N) {
                f([w[0], w[1], w[2], w[3]]);
            }
        }
        word.truncate(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_inflected_words_without_accents() {
        let i = Index::new([
            "Kiracı, depozitoyu sözleşme imzalanırken öder.",
            "Kiralananın ısıtma giderleri eşit paylaşılır.",
            "İHBAR SÜRESİ üç aydır.",
        ]);
        assert_eq!(i.search("sozlesmenin depozitosu ne kadar?")[0].0, 0);
        assert_eq!(i.search("ISITMA GİDERİNİ kim öder?")[0].0, 1);
        assert_eq!(i.search("ihbar süreleri")[0].0, 2);
        assert!(i.search("xyzw").is_empty());
        assert!(Index::new([]).search("a").is_empty());
    }

    /// Prints how often the right passage comes first, for the files of Belebele
    /// (`BELEBELE=directory cargo test -p lithium-documents --release belebele -- --nocapture`).
    #[test]
    fn belebele() {
        let Some(dir) = std::env::var_os("BELEBELE") else {
            return;
        };
        for l in ["eng", "tur", "deu"] {
            let path = std::path::Path::new(&dir).join(format!("{l}_Latn.jsonl"));
            let rows: Vec<serde_json::Value> = std::fs::read_to_string(path)
                .unwrap()
                .lines()
                .map(|l| serde_json::from_str(l).unwrap())
                .collect();
            let text = |r: &serde_json::Value, k: &str| r[k].as_str().unwrap().to_owned();
            let mut passages: Vec<_> = rows.iter().map(|r| text(r, "flores_passage")).collect();
            passages.sort();
            passages.dedup();
            let index = Index::new(passages.iter().map(String::as_str));
            // Questions with odd positions were used to choose the method.
            let test: Vec<_> = rows.iter().step_by(2).collect();
            let hits = |k: usize| {
                let right = test.iter().filter(|r| {
                    let found = index.search(&text(r, "question"));
                    let p = text(r, "flores_passage");
                    found.iter().take(k).any(|&(i, _)| passages[i] == p)
                });
                100.0 * right.count() as f64 / test.len() as f64
            };
            println!(
                "{l}: first {:.1} %, in the first three {:.1} %",
                hits(1),
                hits(3)
            );
        }
    }
}
