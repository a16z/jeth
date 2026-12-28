//! secp256k1 recovery and verification. Both backends take Ethereum's
//! conventions: any `s` in `[1, n)` and recovery ids 0 to 3, with ids 2 and 3
//! lifting `R.x = r + n`.

#[cfg(any(not(all(target_arch = "riscv64", feature = "xbigint")), test))]
mod software;
#[cfg(feature = "xbigint")]
mod xbigint;

#[cfg(not(all(target_arch = "riscv64", feature = "xbigint")))]
pub(super) use software::recover;
#[cfg(not(feature = "xbigint"))]
pub(super) use software::verify;
#[cfg(feature = "xbigint")]
pub(super) use xbigint::verify;

#[cfg(all(test, feature = "xbigint"))]
mod tests;
