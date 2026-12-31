//! What does it cost to evaluate several tokens at once, and does it change the logits?
use std::time::Instant;

use lithium_backend::{Backend, CancelToken, KvType, LoadConfig, LoadMode, SessionConfig, Token};

const START: usize = 100;

fn main() {
    let path = std::env::args()
        .nth(1)
        .expect("usage: batches MODEL.gguf [threads]");
    let threads = std::env::args().nth(2).map_or(4, |t| t.parse().unwrap());
    let cfg = SessionConfig {
        context: 1024,
        batch: 512,
        micro_batch: 512,
        threads,
        threads_batch: threads,
        poll: 0,
        kv_type: KvType::F16,
        embeddings: false,
        max_outputs: 9,
        reserved: 0,
        process_limit: None,
    };
    for repack in [true, false] {
        let load = LoadConfig {
            gpu_layers: 0,
            load_mode: LoadMode::Read,
            repack,
            expert_store: None,
        };
        let m = lithium_llama::LlamaBackend::new()
            .load(path.as_ref(), &load, &mut |_| true)
            .unwrap();
        let text = "The harbour master keeps a log of every vessel that enters. ".repeat(20);
        let ids = m.tokenize(&text, true).unwrap();
        // Logits after eight more tokens, evaluated `step` at a time, each time followed by
        // `rejected` tokens that are taken back.
        let logits = |step: usize, rejected: &[Token]| {
            let mut s = m.clone().new_session(&cfg, CancelToken::default()).unwrap();
            s.decode(&ids[..START], 0, false).unwrap();
            let (mut pos, mut out) = (START, Vec::new());
            for c in ids[START..START + 8].chunks(step) {
                s.decode(&[c, rejected].concat(), pos as u32, true).unwrap();
                pos += c.len();
                out = s.logits(c.len() - 1).unwrap().to_vec();
                assert!(s.truncate(pos as u32));
            }
            out
        };
        let one = logits(1, &[]);
        let differs = |other: &[f32]| {
            let d = one.iter().zip(other).map(|(a, b)| (a - b).abs());
            d.fold(0f32, f32::max)
        };
        println!("repack: {repack}. Largest change of a logit against one token at a time:");
        for step in [1, 2, 4, 8] {
            println!("  {step} at a time: {:.3}", differs(&logits(step, &[])));
        }
        println!(
            "  1 and 3 rejected: {:.3}",
            differs(&logits(1, &[11, 12, 13]))
        );
        let mut s = m.clone().new_session(&cfg, CancelToken::default()).unwrap();
        s.decode(&ids[..START], 0, false).unwrap();
        println!("Median time:");
        for n in [1, 2, 3, 5, 9] {
            let mut ms: Vec<f64> = (0..15)
                .map(|_| {
                    let t = Instant::now();
                    s.decode(&ids[START..START + n], START as u32, true)
                        .unwrap();
                    s.sample().unwrap();
                    s.truncate(START as u32);
                    t.elapsed().as_secs_f64() * 1e3
                })
                .collect();
            ms.sort_by(f64::total_cmp);
            println!("  {n} tokens: {:.1} ms", ms[ms.len() / 2]);
        }
    }
}
