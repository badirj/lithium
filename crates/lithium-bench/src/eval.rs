//! Quality measurements: how well a model predicts a text, and how often it picks the right answer.

use lithium_core::backend::{Model, Session, SessionConfig, Token};
use lithium_core::{Engine, Error, Request};
use serde::{Deserialize, Serialize};

/// How well a text was predicted.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct TextScore {
    /// Predicted tokens.
    pub tokens: u32,
    /// Bytes of the predicted tokens.
    pub bytes: u64,
    pub perplexity: f64,
    /// Unlike perplexity, comparable between models with different vocabularies.
    pub bits_per_byte: f64,
}

/// One line of a question file.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Question {
    pub question: String,
    pub choices: Vec<String>,
    /// Index of the right choice.
    pub answer: usize,
}

#[derive(Clone, Debug, Serialize)]
pub struct ChoiceScore {
    pub questions: u32,
    pub correct: u32,
    /// One entry per question. With the same questions, two models can be compared pair by pair,
    /// which needs far fewer questions than comparing two accuracies.
    pub right: Vec<bool>,
}

impl ChoiceScore {
    pub fn accuracy(&self) -> f64 {
        f64::from(self.correct) / f64::from(self.questions.max(1))
    }
    /// Half the width of the 95 % interval (normal approximation).
    pub fn margin(&self) -> f64 {
        let p = self.accuracy();
        1.96 * (p * (1.0 - p) / f64::from(self.questions.max(1))).sqrt()
    }
}

/// Negative log-probability of `next` in nats.
fn surprise(logits: &[f32], next: Token) -> f64 {
    let max = logits.iter().copied().fold(f32::MIN, f32::max);
    let sum: f64 = logits.iter().map(|&x| f64::from(x - max).exp()).sum();
    sum.ln() - f64::from(logits[next as usize] - max)
}

fn session(m: &std::sync::Arc<dyn Model>, cfg: &SessionConfig) -> Result<Box<dyn Session>, Error> {
    let mut cfg = cfg.clone();
    cfg.max_outputs = cfg.micro_batch;
    Ok(m.clone().new_session(&cfg, Default::default())?)
}

pub(crate) fn score_tokens(
    model: &std::sync::Arc<dyn Model>,
    cfg: &SessionConfig,
    ids: &[Token],
) -> Result<TextScore, Error> {
    let mut s = session(model, cfg)?;
    let (mut nats, mut tokens, mut bytes) = (0.0f64, 0u32, 0u64);
    for window in ids.chunks(cfg.context as usize) {
        s.truncate(0);
        for (c, chunk) in window.chunks(cfg.micro_batch as usize).enumerate() {
            let pos = c * cfg.micro_batch as usize;
            s.decode(chunk, pos as u32, true)?;
            for i in 0..chunk.len() {
                let Some(&next) = window.get(pos + i + 1) else {
                    break;
                };
                nats += surprise(s.logits(i).expect("logits were requested"), next);
                tokens += 1;
                bytes += model.token_bytes(next).len() as u64;
            }
        }
    }
    Ok(TextScore {
        tokens,
        bytes,
        perplexity: (nats / f64::from(tokens.max(1))).exp(),
        bits_per_byte: nats / std::f64::consts::LN_2 / bytes.max(1) as f64,
    })
}

/// Predict the first `limit` tokens of `text`, in independent windows of one context.
pub fn score_text(
    engine: &Engine,
    reference: &str,
    req: &Request,
    text: &str,
    limit: usize,
) -> Result<TextScore, Error> {
    let model = engine.load(reference, req)?;
    let mut ids = model.backend().tokenize(text, true)?;
    ids.truncate(limit);
    score_tokens(model.backend(), &model.plan().session, &ids)
}

/// Ask multiple-choice questions. The choices are listed as A, B, C and so on, and the answer is the
/// letter that the model finds most likely next. It writes nothing, so each question costs one
/// evaluation of its text.
pub fn score_choices(
    engine: &Engine,
    reference: &str,
    req: &Request,
    questions: &[Question],
    progress: &mut dyn FnMut(usize),
) -> Result<ChoiceScore, Error> {
    let loaded = engine.load(reference, req)?;
    let model = loaded.backend();
    let cfg = &loaded.plan().session;
    let mut s = model.clone().new_session(cfg, Default::default())?;
    let mut right = Vec::with_capacity(questions.len());
    for (n, q) in questions.iter().enumerate() {
        let mut text = format!("{}\n", q.question.trim());
        for (letter, choice) in ('A'..='Z').zip(&q.choices) {
            text += &format!("{letter}. {}\n", choice.trim());
        }
        let ids = model.tokenize(&(text + "Answer:"), true)?;
        s.truncate(0);
        let mut last = 0;
        for (i, chunk) in ids.chunks(cfg.batch as usize).enumerate() {
            s.decode(chunk, i as u32 * cfg.batch, false)?;
            last = chunk.len() - 1;
        }
        let logits = s.logits(last).expect("the last token has logits");
        let mut best = (f32::NEG_INFINITY, usize::MAX);
        for (c, letter) in ('A'..='Z').take(q.choices.len()).enumerate() {
            if let [id] = model.tokenize(&format!(" {letter}"), false)?[..] {
                let l = logits[id as usize];
                if l > best.0 {
                    best = (l, c);
                }
            }
        }
        right.push(best.1 == q.answer);
        progress(n + 1);
    }
    Ok(ChoiceScore {
        questions: right.len() as u32,
        correct: right.iter().filter(|&&r| r).count() as u32,
        right,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn surprise_is_the_negative_log_probability() {
        // Softmax of ln 1, ln 3 is 1/4, 3/4; adding a constant changes nothing
        // beyond the precision of f32 near 100.
        let l = [100.0, 100.0 + 3f32.ln()];
        assert!((surprise(&l, 0) - 4f64.ln()).abs() < 1e-5);
        assert!((surprise(&l, 1) - (4.0f64 / 3.0).ln()).abs() < 1e-5);
    }

    #[test]
    fn margin_shrinks_with_the_number_of_questions() {
        let s = |n: u32| ChoiceScore {
            questions: n,
            correct: n / 2,
            right: Vec::new(),
        };
        assert!((s(100).margin() - 0.098).abs() < 1e-3);
        assert!(s(400).margin() < s(100).margin());
    }
}
