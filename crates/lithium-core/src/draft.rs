//! Drafting tokens from the text itself, without a second model.
//!
//! Answers often repeat pieces of their prompt or of themselves: names, code, quotations. When the
//! last tokens occurred before, the tokens that followed them then are a guess for what comes now.
//! The model checks a whole guess in one evaluation. Every token is still sampled from the model's
//! own logits, so a wrong guess costs time and never changes the distribution of the output.

use std::collections::HashMap;
use std::time::Duration;

use lithium_backend::Token;

/// Longest and shortest context that is looked up.
const ORDERS: [usize; 2] = [3, 2];
/// So many equal tokens before the guess mean that the answer copies a passage. Then the guess has full
/// length at once.
const COPY: usize = 16;
const LONGEST_COPY: usize = 128;
/// Rounds before the gate judges.
const TRIAL: u32 = 4;
const FIRST_PAUSE: u32 = 16;
const LONGEST_PAUSE: u32 = 512;

/// Proposes tokens and stops proposing while that does not pay.
pub(crate) struct Drafter {
    max: usize,
    /// Current draft length: grows when everything is accepted, shrinks when nothing is.
    len: usize,
    text: Vec<Token>,
    /// Equal tokens that a copy needs now: more after a copy that ended early.
    copy: usize,
    /// Whether the latest guess was a copy.
    copying: bool,
    /// Where the token after the latest guess's passage is, moved along with the text.
    follow: Option<usize>,
    /// Where the token after the latest occurrence of a context is. One table per order.
    seen: [HashMap<[Token; 3], usize>; 2],
    /// Smoothed time of an evaluation without a draft, in seconds.
    plain: Option<f64>,
    /// Smoothed time saved per round, in seconds.
    saved: f64,
    rounds: u32,
    /// Tokens to go without drafting.
    pause: u32,
    next_pause: u32,
}

fn key(context: &[Token]) -> [Token; 3] {
    let mut k = [-1; 3];
    k[..context.len()].copy_from_slice(context);
    k
}

impl Drafter {
    pub fn new(max: usize, text: &[Token]) -> Self {
        let mut d = Self {
            max,
            len: max.min(2),
            text: Vec::with_capacity(text.len() + 256),
            copy: COPY,
            copying: false,
            follow: None,
            seen: Default::default(),
            plain: None,
            saved: 0.0,
            rounds: 0,
            pause: 0,
            next_pause: FIRST_PAUSE,
        };
        if max > 0 {
            text.iter().for_each(|&t| d.push(t));
        }
        d
    }

    /// Add a token of the text.
    pub fn push(&mut self, token: Token) {
        if self.max == 0 {
            return;
        }
        // The contexts that end just before `token` are now followed by something.
        let end = self.text.len();
        for (table, n) in self.seen.iter_mut().zip(ORDERS) {
            if end >= n {
                table.insert(key(&self.text[end - n..]), end);
            }
        }
        self.follow = self
            .follow
            .filter(|&at| self.text[at] == token)
            .map(|at| at + 1);
        self.text.push(token);
    }

    /// How many tokens before `at` equal the last tokens of the text, at most [`LONGEST_COPY`].
    fn matching(&self, at: usize) -> usize {
        let before = self.text[..at].iter().rev();
        before
            .zip(self.text.iter().rev())
            .take(LONGEST_COPY)
            .take_while(|(a, b)| a == b)
            .count()
    }

    /// Guess what follows the text, at most `room` tokens. Empty if there is no guess.
    pub fn propose(&mut self, room: usize) -> Vec<Token> {
        if self.pause > 0 {
            self.pause -= 1;
            return Vec::new();
        }
        // Without a reference time the gate could not judge.
        if self.max == 0 || self.plain.is_none() {
            return Vec::new();
        }
        let end = self.text.len();
        let at = self
            .seen
            .iter()
            .zip(ORDERS)
            .filter(|(_, n)| end >= *n)
            .find_map(|(table, n)| table.get(&key(&self.text[end - n..])));
        // The passage that is being copied beats a later place with the same three tokens.
        let found = [at.copied(), self.follow]
            .into_iter()
            .flatten()
            .map(|at| (self.matching(at), at))
            .max();
        let Some((matching, at)) = found else {
            return Vec::new();
        };
        self.follow = Some(at);
        self.copying = matching >= self.copy;
        let len = if self.copying { self.max } else { self.len };
        self.text[at..(at + len.min(room)).min(end)].to_vec()
    }

    /// Report an evaluation: how long it took, how many tokens were drafted and how many of them
    /// were right.
    pub fn record(&mut self, took: Duration, drafted: usize, accepted: usize) {
        let took = took.as_secs_f64();
        let smooth = |old: f64, new: f64| old + 0.2 * (new - old);
        if drafted == 0 {
            self.plain = Some(self.plain.map_or(took, |p| smooth(p, took)));
            return;
        }
        let plain = self.plain.unwrap_or(took);
        // Each accepted token saves one plain evaluation.
        let saved = (accepted + 1) as f64 * plain - took;
        self.saved = smooth(self.saved, saved);
        self.rounds += 1;
        if self.copying {
            self.copy = if accepted * 2 >= drafted {
                COPY
            } else {
                (self.copy * 2).min(LONGEST_COPY)
            };
        }
        if accepted == drafted {
            self.len = (self.len * 2).min(self.max);
        } else if accepted == 0 {
            self.len = (self.len / 2).max(1);
        }
        if self.saved > 0.0 {
            self.next_pause = FIRST_PAUSE;
        } else if self.rounds >= TRIAL {
            self.pause = self.next_pause;
            self.next_pause = (self.next_pause * 2).min(LONGEST_PAUSE);
            (self.rounds, self.saved) = (0, 0.0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MS: Duration = Duration::from_millis(1);

    fn ready(max: usize, text: &[Token]) -> Drafter {
        let mut d = Drafter::new(max, text);
        d.record(10 * MS, 0, 0);
        d
    }

    #[test]
    fn proposes_what_followed_the_same_context() {
        let mut d = ready(8, &[1, 2, 3, 4, 5, 6, 9, 1, 2, 3]);
        assert_eq!(d.propose(8), [4, 5], "starts with two tokens");
        d.record(10 * MS, 2, 2);
        assert_eq!(d.propose(8), [4, 5, 6, 9], "doubles after success");
        assert_eq!(d.propose(1), [4], "respects the room");
        d.record(10 * MS, 4, 0);
        d.record(10 * MS, 2, 0);
        assert_eq!(d.propose(8), [4], "shrinks after failures");
    }

    #[test]
    fn prefers_the_longer_context_and_the_latest_place() {
        let mut d = ready(2, &[1, 2, 3, 7, 8, 5, 2, 3, 9, 9, 1, 2, 3]);
        assert_eq!(d.propose(2), [7, 8]);
        let mut d = ready(2, &[2, 3, 7, 7, 2, 3, 9, 9, 6, 2, 3]);
        assert_eq!(d.propose(2), [9, 9]);
    }

    #[test]
    fn copies_a_long_passage_at_full_length() {
        let passage: Vec<Token> = (100..160).collect();
        let mut text = passage.clone();
        text.push(1);
        text.extend(&passage[..15]);
        let mut d = ready(32, &text);
        assert_eq!(
            d.propose(32),
            passage[15..17],
            "15 equal tokens are not enough"
        );
        d.push(115);
        assert_eq!(d.propose(32), passage[16..48]);
        d.record(20 * MS, 32, 3);
        (116..119).for_each(|t| d.push(t));
        assert!(
            d.propose(32).len() < 32,
            "a poor copy asks for a longer match"
        );
        (119..132).for_each(|t| d.push(t));
        assert_eq!(d.propose(20), passage[32..52], "32 equal tokens are enough");
    }

    #[test]
    fn follows_the_passage_and_not_the_latest_place() {
        // 2 3 4 occurs in both passages, but the answer copies the first one.
        let mut d = ready(2, &[9, 8, 1, 2, 3, 4, 5, 6, 7, 2, 3, 4, 7, 7, 9, 8, 1]);
        assert_eq!(d.propose(2), [2, 3]);
        (2..5).for_each(|t| d.push(t));
        assert_eq!(d.propose(2), [5, 6]);
    }

    #[test]
    fn stays_silent_without_a_match_or_a_reference() {
        assert!(ready(4, &[1, 2, 3, 4]).propose(4).is_empty());
        assert!(ready(4, &[1]).propose(4).is_empty());
        assert!(ready(0, &[1, 1, 1, 1, 1]).propose(4).is_empty());
        assert!(Drafter::new(4, &[1, 1, 1, 1, 1]).propose(4).is_empty());
    }

    #[test]
    fn pauses_longer_each_time_it_loses() {
        let mut d = ready(4, &[1, 1, 1, 1, 1]);
        let silent = |d: &mut Drafter| {
            for _ in 0..TRIAL {
                assert!(!d.propose(4).is_empty());
                d.record(20 * MS, 1, 0);
            }
            (0..).take_while(|_| d.propose(4).is_empty()).count() as u32
        };
        assert_eq!(silent(&mut d), FIRST_PAUSE);
        assert_eq!(silent(&mut d), 2 * FIRST_PAUSE);
        // A cheap and correct draft pays, so the gate stays open.
        for _ in 0..50 {
            assert!(!d.propose(4).is_empty());
            d.record(12 * MS, 2, 2);
        }
    }
}
