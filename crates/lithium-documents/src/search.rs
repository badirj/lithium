//! Search without a second model: BM25 over sequences of four letters.
//!
//! Whole words fail in languages that build long words. With Turkish questions, four letters found the right
//! passage first in 79 % of the cases and words in 66 % (docs/research/document-questions.md).
//!
//! Each text is also searched in short windows. In a section of a contract, the one sentence with the answer
//! drowns in the others. A text's score is the sum of its own and its best window's.

use std::collections::HashMap;

use unicode_normalization::{UnicodeNormalization, char::is_combining_mark};

use crate::split::{paragraphs, pieces};

const N: usize = 4;
const K: f32 = 1.2;
/// How much long texts lose, for whole texts and for windows.
const B: f32 = 0.75;
const B_WINDOW: f32 = 0.3;
/// Of windows against whole texts. More helps with contracts and harms with short passages.
const WEIGHT: f32 = 0.5;
/// Longest window in characters, about 60 tokens of English.
const WINDOW: usize = 260;

#[derive(Default)]
pub struct Index {
    texts: Postings,
    windows: Postings,
    /// The text of each window.
    of: Vec<usize>,
}

impl Index {
    pub fn new<'a>(texts: impl IntoIterator<Item = &'a str>) -> Self {
        let mut s = Self::default();
        for (i, text) in texts.into_iter().enumerate() {
            s.texts.add(text);
            for w in windows(text) {
                s.windows.add(&w);
                s.of.push(i);
            }
        }
        s
    }

    /// The texts that fit the question, best first, with their scores.
    pub fn search(&self, question: &str) -> Vec<(usize, f32)> {
        let mut query = Vec::new();
        grams(question, &mut |g| query.push(g));
        query.sort_unstable();
        query.dedup();
        let whole = self.texts.scores(&query, B);
        let mut best = vec![0.0f32; whole.len()];
        for (&i, s) in self.of.iter().zip(self.windows.scores(&query, B_WINDOW)) {
            best[i] = best[i].max(s);
        }
        let max = |v: &[f32]| v.iter().copied().fold(f32::MIN_POSITIVE, f32::max);
        let (a, b) = (max(&whole), max(&best));
        let mut out: Vec<_> = whole
            .iter()
            .zip(&best)
            .map(|(x, y)| x / a + WEIGHT * y / b)
            .enumerate()
            .filter(|&(_, s)| s > 0.0)
            .collect();
        out.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        out
    }
}

#[derive(Default)]
struct Postings {
    /// For each sequence, the texts that contain it and how often.
    of: HashMap<[char; N], Vec<(u32, f32)>>,
    lengths: Vec<f32>,
}

impl Postings {
    fn add(&mut self, text: &str) {
        let mut counts: HashMap<[char; N], f32> = HashMap::new();
        let mut n = 0.0;
        grams(text, &mut |g| {
            *counts.entry(g).or_default() += 1.0;
            n += 1.0;
        });
        for (g, c) in counts {
            let i = self.lengths.len() as u32;
            self.of.entry(g).or_default().push((i, c));
        }
        self.lengths.push(n);
    }

    /// BM25 of every text for different sequences.
    fn scores(&self, query: &[[char; N]], b: f32) -> Vec<f32> {
        let total = self.lengths.len() as f32;
        let mean = self.lengths.iter().sum::<f32>() / total.max(1.0);
        let mut scores = vec![0.0f32; self.lengths.len()];
        for p in query.iter().filter_map(|g| self.of.get(g)) {
            let df = p.len() as f32;
            let idf = (1.0 + (total - df + 0.5) / (df + 0.5)).ln();
            for &(i, c) in p {
                let long = 1.0 - b + b * self.lengths[i as usize] / mean;
                scores[i as usize] += idf * c * (K + 1.0) / (c + K * long);
            }
        }
        scores
    }
}

/// Neighbouring paragraphs or parts of them, together at most [`WINDOW`] long if possible.
fn windows(text: &str) -> Vec<String> {
    let mut out: Vec<(String, usize)> = Vec::new();
    for p in paragraphs(text) {
        pieces(
            &p,
            WINDOW,
            &|s| s.chars().count(),
            &mut |s, n| match out.last_mut() {
                Some((w, used)) if *used + n <= WINDOW => {
                    w.push('\n');
                    w.push_str(&s);
                    *used += n;
                }
                _ => out.push((s, n)),
            },
        );
    }
    out.into_iter().map(|w| w.0).collect()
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
        assert!(Index::new(["", "a"]).search("b").is_empty());
        assert!(Index::new([]).search("a").is_empty());
    }

    #[test]
    fn one_sentence_in_a_long_section_counts() {
        let filler = "The tenant keeps the rooms clean and pays for the damage. ".repeat(6);
        let words = ["rent", "month", "day", "due"];
        let mut texts = vec![
            words.map(|w| format!("{filler}\n\nA {w}.\n\n")).concat(),
            format!("{filler}\n\nThe rent is due on the third day of the month.\n\n{filler}"),
        ];
        texts[1] += &filler.repeat(6);
        texts.extend((0..6).map(|i| format!("{filler} Clause {i} is about the garden.")));
        let i = Index::new(texts.iter().map(String::as_str));
        let question = "On which day of the month is the rent due?";
        let mut query = Vec::new();
        grams(question, &mut |g| query.push(g));
        query.sort_unstable();
        query.dedup();
        let whole = i.texts.scores(&query, B);
        assert!(whole[0] > whole[1], "the case needs windows");
        assert_eq!(i.search(question)[0].0, 1);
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

    /// Prints how often a section with a place that lawyers marked is among the first ones, for the contracts of
    /// CUAD (`CUAD=directory with test.json cargo test -p lithium-documents --release cuad -- --nocapture`).
    #[test]
    fn cuad() {
        let Some(dir) = std::env::var_os("CUAD") else {
            return;
        };
        let read = |p: std::path::PathBuf| -> serde_json::Value {
            serde_json::from_slice(&std::fs::read(p).unwrap()).unwrap()
        };
        let here = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let asked = read(here.join("../../scripts/contract_questions.json"));
        let data = read(std::path::Path::new(&dir).join("test.json"));
        let letters = |s: &str| -> Vec<char> { s.chars().filter(|c| !c.is_whitespace()).collect() };
        let has = |a: &[char], b: &[char]| a.windows(b.len()).any(|w| w == b);
        let (mut total, mut contracts, mut found) = (0, 0, [0; 4]);
        for d in data["data"].as_array().unwrap() {
            let p = &d["paragraphs"][0];
            let page = crate::Page {
                number: None,
                text: p["context"].as_str().unwrap().to_owned(),
            };
            // About as many characters as a token has in these texts.
            let sections = crate::split(&[page], 700, &|s| s.chars().count() * 10 / 43);
            if sections.len() < 6 {
                continue;
            }
            contracts += 1;
            let index = Index::new(sections.iter().map(|s| s.text.as_str()));
            let texts: Vec<_> = sections.iter().map(|s| letters(&s.text)).collect();
            for q in p["qas"].as_array().unwrap() {
                let kind = q["id"].as_str().unwrap().rsplit("__").next().unwrap();
                let Some(question) = asked["cuad"]["questions"][kind].as_str() else {
                    continue;
                };
                // A long place counts when 60 letters of it are in the section.
                let places: Vec<Vec<char>> = (q["answers"].as_array().unwrap().iter())
                    .map(|a| letters(a["text"].as_str().unwrap()))
                    .collect();
                let right = |i: usize| {
                    places.iter().any(|p| {
                        has(&texts[i], p)
                            || p.windows(60).step_by(20).any(|part| has(&texts[i], part))
                    })
                };
                if places.is_empty() || !(0..texts.len()).any(right) {
                    continue;
                }
                total += 1;
                let hits = index.search(question);
                for (n, k) in found.iter_mut().zip([1, 3, 6, 8]) {
                    *n += usize::from(hits.iter().take(k).any(|h| right(h.0)));
                }
            }
        }
        let share = found.map(|n| (1000.0 * n as f64 / total as f64).round() / 10.0);
        println!(
            "{contracts} contracts, {total} questions, among the first 1, 3, 6, 8: {share:?} %"
        );
    }
}
