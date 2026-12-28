//! Loads and stores of 1, 2, 4 and 8 bytes at `p + OFF`, at any alignment:
//! Zicclsm makes each one row. On riscv64 they are `asm!`, so LLVM neither
//! turns a loop of them into a `memcpy` or `memset` call (`mem.rs` defines
//! those symbols with them) nor merges them, and `OFF` is the instruction's
//! immediate. Elsewhere they are unaligned reads and writes, for host tests.

macro_rules! load_width {
    ($load:ident, $ld:literal, $t:ty) => {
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
    };
}

macro_rules! store_width {
    ($store:ident, $sd:literal, $t:ty) => {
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

macro_rules! width_neg {
    ($load_neg:ident, $store_neg:ident, $ld:literal, $sd:literal, $t:ty) => {
        #[inline(always)]
        pub(crate) unsafe fn $load_neg<const OFF: usize>(p: *const u8) -> u64 {
            #[cfg(target_arch = "riscv64")]
            {
                let v;
                // SAFETY: the caller passes a readable range at `p - OFF`.
                unsafe {
                    core::arch::asm!(
                        concat!($ld, " {v}, -{off}({p})"),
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
                p.sub(OFF).cast::<[u8; size_of::<$t>()]>().read_unaligned()
            }))
        }

        #[inline(always)]
        pub(crate) unsafe fn $store_neg<const OFF: usize>(p: *mut u8, v: u64) {
            #[cfg(target_arch = "riscv64")]
            // SAFETY: the caller passes a writable range at `p - OFF`.
            unsafe {
                core::arch::asm!(
                    concat!($sd, " {v}, -{off}({p})"),
                    p = in(reg) p,
                    off = const OFF,
                    v = in(reg) v,
                    options(nostack, preserves_flags)
                )
            };
            #[cfg(not(target_arch = "riscv64"))]
            // SAFETY: as on riscv64.
            unsafe {
                p.sub(OFF)
                    .cast::<[u8; size_of::<$t>()]>()
                    .write_unaligned((v as $t).to_le_bytes())
            };
        }
    };
}

load_width!(load, "ld", u64);
store_width!(store, "sd", u64);
load_width!(load4, "lwu", u32);
load_width!(load2, "lhu", u16);
load_width!(load1, "lbu", u8);
store_width!(store1, "sb", u8);
width_neg!(load_neg, store_neg, "ld", "sd", u64);

#[cfg(any(test, not(target_arch = "riscv64")))]
store_width!(store4, "sw", u32);
#[cfg(any(test, not(target_arch = "riscv64")))]
store_width!(store2, "sh", u16);
#[cfg(any(test, not(target_arch = "riscv64")))]
width_neg!(load4_neg, store4_neg, "lwu", "sw", u32);
#[cfg(any(test, not(target_arch = "riscv64")))]
width_neg!(load2_neg, store2_neg, "lhu", "sh", u16);
