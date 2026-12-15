//! BN254 on the Xbigint base-field words: G1 addition and multiplication here, and the
//! pairing through the patched `ark-ff` base field.

pub(super) mod g1;

#[cfg(test)]
mod field_tests;
#[cfg(test)]
mod precompile_tests;
