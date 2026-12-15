//! Loads and stores of 1, 2, 4 and 8 bytes at `p + OFF`, at any alignment:
//! Zicclsm makes each one instruction. On riscv64 they are `asm!`, so LLVM neither
//! turns a loop of them into a `memcpy` or `memset` call (`mem.rs` defines
//! those symbols with them) nor merges them, and `OFF` is the instruction's
//! immediate. Elsewhere they are unaligned reads and writes, for host tests.

macro_rules! width {
    ($load:ident, $store:ident, $ld:literal, $sd:literal, $t:ty) => {
        #[inline(always)]
        pub(crate) unsafe fn $load<const OFF: usize>(p: *const u8) -> u64 {
            #[cfg(target_arch = "riscv64")]
            {
                let v;
                // SAFETY: the caller passes a readable range at `p + OFF`.
                unsafe {
                    core::arch::asm!(
                        concat!($ld, " {v}, {off}({p})"),
                        p = in(reg) p,
                        off = const OFF,
                        v = out(reg) v,
                        options(nostack, pure, readonly, preserves_flags)
                    )
                };
                v
            }
            #[cfg(not(target_arch = "riscv64"))]
            // SAFETY: as on riscv64.
            u64::from(<$t>::from_le_bytes(unsafe {
                p.add(OFF).cast::<[u8; size_of::<$t>()]>().read_unaligned()
            }))
        }

        #[inline(always)]
        pub(crate) unsafe fn $store<const OFF: usize>(p: *mut u8, v: u64) {
            #[cfg(target_arch = "riscv64")]
            // SAFETY: the caller passes a writable range at `p + OFF`.
            unsafe {
                core::arch::asm!(
                    concat!($sd, " {v}, {off}({p})"),
                    p = in(reg) p,
                    off = const OFF,
                    v = in(reg) v,
                    options(nostack, preserves_flags)
                )
            };
            #[cfg(not(target_arch = "riscv64"))]
            // SAFETY: as on riscv64.
            unsafe {
                p.add(OFF)
                    .cast::<[u8; size_of::<$t>()]>()
                    .write_unaligned((v as $t).to_le_bytes())
            };
        }
    };
}

width!(load, store, "ld", "sd", u64);
width!(load4, store4, "lwu", "sw", u32);
width!(load2, store2, "lhu", "sh", u16);
width!(load1, store1, "lbu", "sb", u8);
