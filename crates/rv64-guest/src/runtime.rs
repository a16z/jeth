use crate::block_allocator::BlockAllocator;
use core::{
    alloc::Layout,
    arch::{asm, global_asm},
    mem::{size_of, MaybeUninit},
    panic::PanicInfo,
    ptr::{addr_of_mut, write_volatile},
};
use critical_section::{Impl, RawRestoreState};
use jeth_core::{decode_container, recover_block, validate_recovered};

include!(concat!(env!("OUT_DIR"), "/block_layout.rs"));

const _: () = assert!(
    OUTPUT_SIZE >= 72 + size_of::<u64>(),
    "block output needs room for root, hash, gas and phase"
);
const PHASE: usize = OUTPUT_START + OUTPUT_SIZE - size_of::<u64>();
extern "C" {
    // The linker supplies the base and the runtime maps this writable region.
    static mut __stack_top: [MaybeUninit<u8>; HEAP_CAPACITY];
}

#[global_allocator]
static ALLOCATOR: BlockAllocator = BlockAllocator::new();

global_asm!(
    ".section .text.start,\"ax\",@progbits",
    ".option norvc",
    ".option norelax",
    ".globl _start",
    "_start:",
    "lla sp, __stack_top",
    "andi sp, sp, -16",
    "lla gp, __global_pointer$",
    "call guest_main",
    "ebreak",
    "1: jal zero, 1b",
);

#[no_mangle]
extern "C" fn guest_main() -> ! {
    // SAFETY: the harness maps the declared heap capacity above the linker-defined stack top.
    unsafe { ALLOCATOR.init(addr_of_mut!(__stack_top).cast(), HEAP_CAPACITY) };
    crate::crypto::install();

    // SAFETY: the harness maps this immutable input aperture for the entire run.
    let stream = unsafe { core::slice::from_raw_parts(ADVICE_START as *const u8, ADVICE_LENGTH) };
    let (bytes, _) = postcard::take_from_bytes::<&[u8]>(stream).expect("input framing");
    phase(1);
    let input = decode_container(bytes).expect("JEF input");
    let expected_root = input.block.header.state_root;
    phase(2);
    let recovered = recover_block(input.block, input.signers).expect("signatures");
    phase(3);
    let result = validate_recovered(recovered, input.witness).expect("state root and consensus");
    crate::crypto::finish_secp_batch();
    jeth_core::advice::bls_hints::assert_exhausted();
    jeth_core::advice::kzg_witnesses::assert_exhausted();
    #[cfg(feature = "xbigint")]
    crate::div_mulmod::assert_hints_exhausted();
    // SAFETY: the host reserves space for the output.
    unsafe {
        for (i, byte) in expected_root
            .iter()
            .chain(result.block_hash.iter())
            .enumerate()
        {
            write_volatile((OUTPUT_START + i) as *mut u8, *byte);
        }
        write_volatile((OUTPUT_START + 64) as *mut u64, result.gas_used);
        phase(0);
    }
    // SAFETY: the verified-output path terminates at jolt.success.
    unsafe { asm!(".insn i 0x5b, 3, x0, x0, 0", options(nomem, nostack)) };
    loop {}
}
fn phase(id: u64) {
    // SAFETY: the final output word is reserved for phase transitions.
    unsafe { write_volatile(PHASE as *mut u64, id) };
}
#[no_mangle]
pub unsafe extern "C" fn jeth_phase_start(pointer: *const u8, length: usize) {
    // SAFETY: jeth-core supplies a valid static phase label.
    let label = unsafe { core::slice::from_raw_parts(pointer, length) };
    phase(match label {
        b"witness_reveal" => 4,
        b"post_root" => 5,
        _ => 3,
    });
}
#[no_mangle]
pub extern "C" fn jeth_phase_end(_pointer: *const u8, _length: usize) {
    phase(3);
}

struct SingleHart;
critical_section::set_impl!(SingleHart);
// SAFETY: execution has one hart, no interrupts, and no reentrant callbacks.
unsafe impl Impl for SingleHart {
    unsafe fn acquire() -> RawRestoreState {}
    unsafe fn release(_: RawRestoreState) {}
}
#[panic_handler]
fn panic(_info: &PanicInfo<'_>) -> ! {
    // SAFETY: ebreak signals guest failure.
    unsafe { asm!("ebreak", options(nomem, nostack)) };
    loop {}
}
#[alloc_error_handler]
fn allocation_error(_layout: Layout) -> ! {
    panic!("guest heap exhausted")
}
