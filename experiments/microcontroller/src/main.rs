//! lithium-micro without an operating system. See README.md.
#![cfg_attr(target_os = "none", no_std, no_main)]

#[cfg(target_os = "none")]
mod chip;
mod story;

/// On a PC: the same story, to compare.
#[cfg(not(target_os = "none"))]
fn main() {
    let path = std::env::args().nth(1).expect("a model file");
    let file = std::fs::read(path).expect("a readable model file");
    let mut flash = file.as_slice();
    let header = lithium_micro::Header::read(&mut flash).expect("a model of this version");
    let needs = header.needs(story::CONTEXT, 7);
    let (mut bytes, mut floats, mut words) = (
        vec![0; needs.bytes],
        vec![0.0; needs.floats],
        vec![0; needs.words],
    );
    let memory = lithium_micro::Memory {
        bytes: &mut bytes,
        floats: &mut floats,
        words: &mut words,
    };
    let mut text = String::new();
    let outcome = story::tell(flash, memory, 7, &mut text).expect("a story");
    println!(
        "{text}{{\"tokens\": {}, \"check\": \"{:016x}\"}}",
        outcome.tokens, outcome.check
    );
}
