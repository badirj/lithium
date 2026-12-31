//! QEMU's `virt` machine: one RV32IMFC core, a serial port and nothing else.
//! The model lies where QEMU loaded it, as in mapped flash.

use core::arch::{asm, global_asm};
use core::fmt::{self, Write};
use core::slice;

use lithium_micro::{Header, Memory};

use crate::story::{CONTEXT, tell};

const FLASH: *const u8 = 0x8800_0000 as *const u8;
const FLASH_BYTES: usize = 32 << 20;
const STACK: usize = 12 << 10;
const PAINT: u32 = 0xC0DE_C0DE;

// Switch the floating point unit on, set the stack and start.
global_asm!(
    ".section .start, \"ax\"",
    ".globl _start",
    "_start:",
    "li t0, 0x2000",
    "csrs mstatus, t0",
    "la t0, trap",
    "csrw mtvec, t0",
    "la sp, _top",
    "j main",
    ".align 2",
    "trap: j failed",
);

unsafe extern "C" {
    static mut _end: u8;
    static mut _top: u8;
}

struct Serial;

impl Write for Serial {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        for b in s.bytes() {
            // SAFETY: the transmit register of the serial port of this machine.
            unsafe { (0x1000_0000 as *mut u8).write_volatile(b) };
        }
        Ok(())
    }
}

fn exit(good: bool) -> ! {
    let code = if good { 0x5555 } else { 0x1_3333 };
    // SAFETY: the test device of this machine; the write ends QEMU.
    unsafe { (0x10_0000 as *mut u32).write_volatile(code) };
    loop {
        core::hint::spin_loop();
    }
}

#[unsafe(no_mangle)]
extern "C" fn failed() -> ! {
    let (cause, at): (u32, u32);
    // SAFETY: reads two registers.
    unsafe { asm!("csrr {}, mcause", "csrr {}, mepc", out(reg) cause, out(reg) at) };
    let _ = writeln!(Serial, "trap {cause} at {at:#x}");
    exit(false)
}

#[panic_handler]
fn panic(info: &core::panic::PanicInfo) -> ! {
    let _ = writeln!(Serial, "{info}");
    exit(false)
}

/// Executed instructions. QEMU counts them with `-icount`.
fn instructions() -> u64 {
    let (low, high): (u32, u32);
    // SAFETY: reads two registers. The upper half does not change within these few instructions, except once
    // in four thousand million, and then the printed number is obviously wrong.
    unsafe { asm!("csrr {}, minstreth", "csrr {}, minstret", out(reg) high, out(reg) low) };
    u64::from(high) << 32 | u64::from(low)
}

#[unsafe(no_mangle)]
extern "C" fn main() -> ! {
    let end = &raw mut _end as usize;
    let top = &raw mut _top as usize;
    let free = top - STACK - end;
    // SAFETY: nothing else uses the memory between the program and its stack. Zeros are valid numbers.
    let memory = unsafe {
        slice::from_raw_parts_mut(end as *mut u32, free / 4).fill(0);
        // Leave the part of the stack that this function uses now.
        let below = &raw const free as usize - 256;
        let stack = (top - STACK) as *mut u32;
        for i in 0..(below - (top - STACK)) / 4 {
            stack.add(i).write_volatile(PAINT);
        }
        end as *mut u8
    };
    // SAFETY: QEMU loaded the model there; the rest reads as zero.
    let mut flash = unsafe { slice::from_raw_parts(FLASH, FLASH_BYTES) };
    let Ok(header) = Header::read(&mut flash) else {
        panic!("no model")
    };
    let fits = |&slots: &usize| header.needs(CONTEXT, slots).total_bytes() <= free;
    let most = header.layers * header.experts;
    let Some(slots) = (1..=most).take_while(fits).last() else {
        panic!("the model needs more memory")
    };
    let needs = header.needs(CONTEXT, slots);
    // SAFETY: three parts of the free memory, which do not overlap; the first two are aligned.
    let lent = unsafe {
        let words = memory.add(4 * needs.floats);
        Memory {
            floats: slice::from_raw_parts_mut(memory.cast(), needs.floats),
            words: slice::from_raw_parts_mut(words.cast(), needs.words),
            bytes: slice::from_raw_parts_mut(words.add(4 * needs.words), needs.bytes),
        }
    };
    let started = instructions();
    let Ok(outcome) = tell(flash, lent, slots, &mut Serial) else {
        panic!("the model failed")
    };
    let spent = instructions() - started;
    // SAFETY: reads the stack area of this program.
    let untouched = (0..STACK / 4)
        .take_while(|&i| unsafe { ((top - STACK) as *const u32).add(i).read_volatile() } == PAINT)
        .count();
    let _ = writeln!(
        Serial,
        "{{\"ram_bytes\": {}, \"program_bytes\": {}, \"model_memory_bytes\": {}, \"stack_bytes\": {}, \
         \"slots\": {slots}, \"tokens\": {}, \"hits\": {}, \"misses\": {}, \"expert_bytes\": {}, \
         \"instructions_per_token\": {}, \"check\": \"{:016x}\"}}",
        top - 0x8000_0000,
        end - 0x8000_0000,
        needs.total_bytes(),
        STACK - 4 * untouched,
        outcome.tokens,
        outcome.stats.hits,
        outcome.stats.misses,
        header.expert_bytes(),
        spent / outcome.tokens as u64,
        outcome.check,
    );
    exit(true)
}
