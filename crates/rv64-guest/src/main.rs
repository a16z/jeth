#![cfg_attr(target_arch = "riscv64", no_std, no_main, feature(alloc_error_handler))]

#[cfg(target_arch = "riscv64")]
mod runtime;

#[cfg(any(target_arch = "riscv64", test))]
mod block_allocator;

#[cfg(target_arch = "riscv64")]
extern crate alloc;
#[cfg(any(target_arch = "riscv64", test))]
mod crypto;
#[cfg(all(any(target_arch = "riscv64", test), feature = "xbigint"))]
mod div_mulmod;
#[cfg(any(all(target_arch = "riscv64", feature = "custom0-keccak"), test))]
mod keccak;
#[cfg(any(target_arch = "riscv64", test))]
mod mem;
#[cfg(any(target_arch = "riscv64", test))]
mod word;

#[cfg(not(target_arch = "riscv64"))]
fn main() {}
