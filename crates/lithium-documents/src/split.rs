//! Sections: pieces of a document that a model reads at once.

use serde::{Deserialize, Serialize};

use crate::Page;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Section {
    /// Pages on which it begins and ends.
    pub pages: Option<(u32, u32)>,
    pub text: String,
}

/// Split at paragraphs into sections of at most `limit`, as measured by `size` (tokens, usually). A short
/// last paragraph is repeated at the start of the next section, so that a sentence keeps its context.
pub fn split(pages: &[Page], limit: usize, size: &dyn Fn(&str) -> usize) -> Vec<Section> {
    let mut parts: Vec<(Option<u32>, String, usize)> = Vec::new();
    for page in pages {
        for p in paragraphs(&page.text) {
            pieces(&p, limit, size, &mut |s, n| parts.push((page.number, s, n)));
        }
    }
    let mut out = Vec::new();
    let mut from = 0;
    while from < parts.len() {
        let (mut to, mut used) = (from, 0);
        // One more for the empty line between paragraphs.
        while to < parts.len() && (to == from || used + parts[to].2 < limit) {
            used += parts[to].2 + 1;
            to += 1;
        }
        let part = &parts[from..to];
        out.push(Section {
            pages: part[0].0.zip(part[part.len() - 1].0),
            text: part
                .iter()
                .map(|p| p.1.as_str())
                .collect::<Vec<_>>()
                .join("\n\n"),
        });
        if to == parts.len() {
            break;
        }
        let repeat = to - from > 1
            && parts[to - 1].2 <= limit / 6
            && parts[to - 1].2 + 1 + parts[to].2 < limit;
        from = if repeat { to - 1 } else { to };
    }
    out
}

/// Text between empty lines, without the line breaks that only fit a page's width.
pub(crate) fn paragraphs(text: &str) -> Vec<String> {
    let mut out = vec![String::new()];
    for line in text.lines() {
        let line = line.trim();
        let last = out.last_mut().expect("never empty");
        if line.is_empty() {
            if !last.is_empty() {
                out.push(String::new());
            }
        } else {
            if !last.is_empty() {
                last.push('\n');
            }
            last.push_str(line);
        }
    }
    out.retain(|p| !p.is_empty());
    out
}

/// Halve a paragraph at line ends, sentence ends or spaces until every piece fits.
pub(crate) fn pieces(
    s: &str,
    limit: usize,
    size: &dyn Fn(&str) -> usize,
    push: &mut dyn FnMut(String, usize),
) {
    let n = size(s);
    if n < limit || s.chars().nth(1).is_none() {
        return push(s.to_owned(), n);
    }
    let middle = s.len() / 2;
    let nearest = |f: &dyn Fn(char, char) -> bool| {
        let mut before = ' ';
        s.char_indices()
            .filter(|&(_, c)| f(std::mem::replace(&mut before, c), c))
            .map(|(i, _)| i)
            .filter(|&i| i > s.len() / 8 && i < s.len() - s.len() / 8)
            .min_by_key(|i| i.abs_diff(middle))
    };
    let at = nearest(&|_, c| c == '\n')
        .or_else(|| nearest(&|a, c| c == ' ' && matches!(a, '.' | '!' | '?' | ';')))
        .or_else(|| nearest(&|_, c| c == ' '))
        .unwrap_or_else(|| s.ceil_char_boundary(middle));
    let (a, b) = s.split_at(at);
    for half in [a.trim(), b.trim()] {
        if !half.is_empty() {
            pieces(half, limit, size, push);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn words(s: &str) -> usize {
        s.split_whitespace().count()
    }

    #[test]
    fn nothing_is_lost_and_everything_fits() {
        let text: String = (0..400)
            .map(|i| format!("w{i}{}", [" ", ". ", "\n", "\n\n"][(i * 7 % 13) % 4]))
            .collect();
        let pages: Vec<Page> = (1..4)
            .map(|n| Page {
                number: Some(n),
                text: text.clone(),
            })
            .collect();
        for limit in [5, 20, 100, 5000] {
            let s = split(&pages, limit, &words);
            assert!(s.iter().all(|s| words(&s.text) <= limit), "{limit}");
            for i in 0..400 {
                let w = format!("w{i}");
                let n = s
                    .iter()
                    .flat_map(|s| s.text.split_whitespace())
                    .filter(|x| x.trim_end_matches('.') == w)
                    .count();
                assert!(n >= 3, "{w} {n} times with {limit}");
            }
            assert_eq!(s[0].pages.unwrap().0, 1);
            assert_eq!(s[s.len() - 1].pages.unwrap().1, 3);
        }
    }

    #[test]
    fn text_without_spaces() {
        let pages = [Page {
            number: None,
            text: "契約".repeat(300),
        }];
        let s = split(&pages, 50, &|s| s.chars().count());
        assert_eq!(
            s.iter()
                .map(|s| s.text.chars().filter(|c| !c.is_whitespace()).count())
                .sum::<usize>(),
            600
        );
        assert!(split(&[], 50, &words).is_empty());
    }
}
