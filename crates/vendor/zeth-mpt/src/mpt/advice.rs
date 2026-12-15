//! Crate-local advice plumbing for the arena encoder.
//!
//! Same two-pass contract as jeth-core's `advice.rs` (the `compute_advice`
//! cfg must resolve in the DEFINING crate, so zeth-mpt carries its own copy):
//! pass 1 runs the body and writes the value to the byte-FIFO tape; the
//! proven ELF reads it back; native builds run the body directly. Every
//! consumed value is sealed locally at its consumption site.
//!
//! On the bare-metal riscv64 guest, the macros call the `jeth_advice_*`
//! hooks that jeth-core exports over the jolt SDK
//! (`crates/core/src/advice.rs`), so this crate has no dependency on a jolt
//! checkout and builds standalone.

#[cfg(all(target_arch = "riscv64", target_os = "none", not(feature = "portable")))]
extern "C" {
    pub(super) fn jeth_advice_write_u64(value: u64);
    pub(super) fn jeth_advice_read_u64() -> u64;
    pub(super) fn jeth_advice_assert_eq_u64(left: u64, right: u64);
}

#[cfg(all(
    feature = "native-advice",
    not(all(target_arch = "riscv64", target_os = "none"))
))]
extern "C" {
    pub(super) fn jeth_advice_write_u64(value: u64);
}

/// One u64 of untrusted advice; `$body` is compiled out of the proven ELF.
macro_rules! advice_u64 {
    ($body:expr) => {{
        #[cfg(all(
            target_arch = "riscv64",
            target_os = "none",
            not(feature = "portable"),
            feature = "compute_advice"
        ))]
        {
            let v: u64 = $body;
            // SAFETY: single-hart guest; the hook only appends to the tape.
            unsafe { $crate::mpt::advice::jeth_advice_write_u64(v) };
            v
        }
        #[cfg(all(
            target_arch = "riscv64",
            target_os = "none",
            not(feature = "portable"),
            not(feature = "compute_advice")
        ))]
        {
            // SAFETY: single-hart guest; the hook only reads the tape.
            unsafe { $crate::mpt::advice::jeth_advice_read_u64() }
        }
        #[cfg(not(all(target_arch = "riscv64", target_os = "none", not(feature = "portable"))))]
        {
            let value: u64 = $body;
            #[cfg(feature = "native-advice")]
            // SAFETY: jeth-core exports this hook; it appends to a thread-local
            // tape only while a native recording scope is active.
            unsafe {
                $crate::mpt::advice::jeth_advice_write_u64(value);
            }
            value
        }
    }};
}

/// 1-row `VirtualAssertEQ` on the Jolt guest, `assert_eq!` natively.
macro_rules! advice_assert_eq {
    ($a:expr, $b:expr) => {{
        #[cfg(all(target_arch = "riscv64", target_os = "none", not(feature = "portable")))]
        {
            // SAFETY: the hook is a pure assertion on two register values.
            unsafe { $crate::mpt::advice::jeth_advice_assert_eq_u64($a, $b) }
        }
        #[cfg(not(all(target_arch = "riscv64", target_os = "none", not(feature = "portable"))))]
        {
            assert_eq!($a, $b)
        }
    }};
}

pub(super) use {advice_assert_eq, advice_u64};
