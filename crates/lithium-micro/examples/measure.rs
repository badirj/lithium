//! How good is a model in this engine, how much memory does it need and how much does it read?
//!
//!     cargo run --release -p lithium-micro --example measure -- model.lmic stories.txt [--stories 60]
//!         [--slots 1,4,16] [--out result.json]
//!
//! Prints one line of JSON for each number of experts in memory. `check` is a hash of all logits: it must
//! not depend on the memory. The time per token is the time of this computer and says nothing about a chip.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::time::Instant;

use lithium_micro::{Eviction, Flash, Header, Memory, Model, best};

struct Disk(File);

impl Flash for Disk {
    type Error = std::io::Error;
    fn read(&mut self, offset: u32, into: &mut [u8]) -> std::io::Result<()> {
        self.0.seek(SeekFrom::Start(u64::from(offset)))?;
        self.0.read_exact(into)
    }
}

fn log_probability(logits: &[f32], token: u32) -> f64 {
    let highest = logits.iter().copied().fold(f32::MIN, f32::max);
    let sum: f64 = logits.iter().map(|l| f64::from(l - highest).exp()).sum();
    f64::from(logits[token as usize] - highest) - sum.ln()
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let option = |name: &str| {
        let at = args.iter().position(|a| a == name)?;
        args.get(at + 1).cloned()
    };
    let [path, texts] = &args[..2] else {
        panic!("model and texts are missing")
    };
    let count: usize = option("--stories").map_or(60, |n| n.parse().unwrap());
    let text = String::from_utf8_lossy(&std::fs::read(texts).unwrap()).into_owned();
    let stories: Vec<&str> = (text.split("<|endoftext|>").skip(1))
        .map(str::trim)
        .filter(|s| s.chars().count() > 300)
        .take(count)
        .collect();
    let open = || Disk(File::open(path).unwrap());
    let h = Header::read(&mut open()).unwrap();
    let all = h.layers * h.experts;
    let slots: Vec<usize> = option("--slots")
        .unwrap_or_else(|| "1,4,10,20,40,80,160,320,640".into())
        .split(',')
        .map(|s| s.parse().unwrap())
        .filter(|&s| s <= all)
        .collect();
    let ids: Vec<Vec<u32>> = {
        let needs = h.needs(1, 1);
        let (mut bytes, mut floats, mut words) = (
            vec![0; needs.bytes],
            vec![0.0; needs.floats],
            vec![0; needs.words],
        );
        let memory = Memory {
            bytes: &mut bytes,
            floats: &mut floats,
            words: &mut words,
        };
        let mut model = Model::new(open(), memory, 1, 1, Eviction::Lru).unwrap();
        let mut table = vec![0; 1 << 20];
        let pieces = model.pieces(&mut table).unwrap();
        let encode = |story: &&str| {
            let mut ids = vec![0; 4 * story.len() + 8];
            let n = pieces.encode(story, &mut ids).unwrap().min(h.context);
            ids.truncate(n);
            ids
        };
        stories.iter().map(encode).collect()
    };
    let mut lines = Vec::new();
    for &slots in &slots {
        for eviction in [Eviction::Lru, Eviction::Forecast] {
            if (slots == 1 || slots == all) && eviction == Eviction::Lru {
                continue;
            }
            let needs = h.needs(h.context, slots);
            let (mut bytes, mut floats, mut words) = (
                vec![0; needs.bytes],
                vec![0.0; needs.floats],
                vec![0; needs.words],
            );
            let memory = Memory {
                bytes: &mut bytes,
                floats: &mut floats,
                words: &mut words,
            };
            let mut table = vec![0; 1 << 20];
            let mut model = Model::new(open(), memory, h.context, slots, eviction).unwrap();
            let pieces = model.pieces(&mut table).unwrap();
            let (mut loss, mut tokens, mut size, mut check) = (0.0, 0u64, 0usize, 0u64);
            let started = Instant::now();
            for ids in &ids {
                model.clear();
                for pair in ids.windows(2) {
                    let logits = model.step(pair[0]).unwrap();
                    loss -= log_probability(logits, pair[1]);
                    for l in logits {
                        check = (check ^ u64::from(l.to_bits())).wrapping_mul(0x100_0000_01b3);
                    }
                    tokens += 1;
                    size += pieces.text(pair[1]).len();
                }
                // The first token begins with a space that is not in the text.
                size -= 1;
            }
            let seconds = started.elapsed().as_secs_f64();
            let stats = model.stats();
            lines.push(format!(
                "{{\"slots\": {slots}, \"eviction\": \"{eviction:?}\", \"memory_bytes\": {}, \
                 \"bits_per_byte\": {:.4}, \"tokens\": {tokens}, \"hit_rate\": {:.4}, \
                 \"flash_bytes_per_token\": {:.0}, \"ms_per_token_on_this_computer\": {:.3}, \"check\": \"{check:016x}\"}}",
                needs.total_bytes(),
                loss / size as f64 / std::f64::consts::LN_2,
                stats.hits as f64 / (stats.hits + stats.misses) as f64,
                (stats.misses as usize * h.expert_bytes()) as f64 / tokens as f64,
                seconds * 1000.0 / tokens as f64,
            ));
            println!("{}", lines.last().unwrap());
        }
    }
    let needs = h.needs(h.context, 4);
    let (mut bytes, mut floats, mut words) = (
        vec![0; needs.bytes],
        vec![0.0; needs.floats],
        vec![0; needs.words],
    );
    let memory = Memory {
        bytes: &mut bytes,
        floats: &mut floats,
        words: &mut words,
    };
    let mut model = Model::new(open(), memory, h.context, 4, Eviction::Forecast).unwrap();
    let mut table = vec![0; 1 << 20];
    let pieces = model.pieces(&mut table).unwrap();
    let mut ids = [0; 64];
    let n = pieces
        .encode("Once upon a time, a little robot", &mut ids)
        .unwrap();
    let mut story = Vec::new();
    let mut token = 0;
    for i in 0..160 {
        let next = ids[..n].get(i).copied().unwrap_or(token);
        if i > 0 && next < 3 {
            break;
        }
        story.extend_from_slice(pieces.text(next));
        token = best(model.step(next).unwrap());
    }
    let story = String::from_utf8_lossy(&story).trim().to_owned();
    println!("{story}");
    if let Some(out) = option("--out") {
        let file = std::path::Path::new(path)
            .file_name()
            .unwrap()
            .to_string_lossy();
        let rows = lines.join(",\n    ");
        std::fs::write(
            out,
            format!(
                "{{\"model\": {file:?}, \"experts\": {}, \"layers\": {}, \"expert_bytes\": {}, \"context\": {}, \
                 \"file_bytes\": {}, \"system\": \"{} {}\",\n  \"story\": {story:?},\n  \"rows\": [\n    {rows}\n  ]}}\n",
                h.experts, h.layers, h.expert_bytes(), h.context,
                std::fs::metadata(path).unwrap().len(), std::env::consts::OS, std::env::consts::ARCH,
            ),
        )
        .unwrap();
    }
}
