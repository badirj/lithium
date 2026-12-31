//! The linker enforces the memory of the chip: code, data and stack must fit in MICRO_RAM_KIB.

fn main() {
    println!("cargo::rerun-if-env-changed=MICRO_RAM_KIB");
    if std::env::var("CARGO_CFG_TARGET_OS").unwrap() != "none" {
        return;
    }
    let ram: u32 = std::env::var("MICRO_RAM_KIB").map_or(320, |v| v.parse().unwrap());
    let script = format!(
        "ENTRY(_start)
MEMORY {{ RAM (rwx) : ORIGIN = 0x80000000, LENGTH = {ram}K }}
SECTIONS {{
  .text : {{ KEEP(*(.start)) *(.text .text.*) }} > RAM
  .rodata : ALIGN(16) {{ *(.rodata .rodata.* .srodata .srodata.*) }} > RAM
  .data : ALIGN(16) {{ *(.data .data.* .sdata .sdata.*) }} > RAM
  .bss (NOLOAD) : ALIGN(16) {{ *(.bss .bss.* .sbss .sbss.* COMMON) }} > RAM
  _end = ALIGN(., 16);
  _top = ORIGIN(RAM) + LENGTH(RAM);
  /DISCARD/ : {{ *(.eh_frame .eh_frame_hdr) }}
}}
"
    );
    let out = std::env::var("OUT_DIR").unwrap();
    std::fs::write(format!("{out}/chip.x"), script).unwrap();
    println!("cargo::rustc-link-arg=-T{out}/chip.x");
}
