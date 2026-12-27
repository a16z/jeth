//! BN254 on Xbigint slot 4: canonical `Fp`, G1 addition/multiplication, and
//! optimal Ate pairing with prepared G2 caching.

mod fq;
pub(super) mod g1;
pub(super) mod pairing;
mod pairing_generator;

#[cfg(test)]
mod field_tests;
#[cfg(test)]
mod precompile_tests;
