use core::ops::{Deref, DerefMut};

/// Four little-endian `u64` limbs, aligned to 32 bytes.
#[repr(C, align(32))]
#[derive(Clone, Copy, Debug, Default, Eq)]
pub struct U256(pub [u64; 4]);

/// Compares limbs. A derived comparison of `[u64; 4]` compiles to a byte-wise
/// `memcmp` call on RV64IM, about 200 cycles for equal values.
impl PartialEq for U256 {
    fn eq(&self, other: &Self) -> bool {
        self.0
            .iter()
            .zip(&other.0)
            .fold(0, |difference, (a, b)| difference | (a ^ b))
            == 0
    }
}

impl Deref for U256 {
    type Target = [u64; 4];

    fn deref(&self) -> &[u64; 4] {
        &self.0
    }
}

impl DerefMut for U256 {
    fn deref_mut(&mut self) -> &mut [u64; 4] {
        &mut self.0
    }
}

impl U256 {
    /// Reads a big-endian 32-byte integer.
    pub fn from_be_bytes(bytes: &[u8; 32]) -> Self {
        let limb = |i: usize| {
            let mut word = [0; 8];
            word.copy_from_slice(&bytes[24 - 8 * i..32 - 8 * i]);
            u64::from_be_bytes(word)
        };
        Self([limb(0), limb(1), limb(2), limb(3)])
    }

    /// Writes the big-endian 32-byte form.
    pub fn to_be_bytes(&self) -> [u8; 32] {
        let mut bytes = [0; 32];
        for (i, limb) in self.0.iter().enumerate() {
            bytes[24 - 8 * i..32 - 8 * i].copy_from_slice(&limb.to_be_bytes());
        }
        bytes
    }
}

/// The secp256k1 base field prime `2^256 − 2^32 − 977`.
pub const P: U256 = U256([
    0xffff_fffe_ffff_fc2f,
    0xffff_ffff_ffff_ffff,
    0xffff_ffff_ffff_ffff,
    0xffff_ffff_ffff_ffff,
]);
/// The secp256k1 group order.
pub const N: U256 = U256([
    0xbfd2_5e8c_d036_4141,
    0xbaae_dce6_af48_a03b,
    0xffff_ffff_ffff_fffe,
    0xffff_ffff_ffff_ffff,
]);
pub const ZERO: U256 = U256([0; 4]);
pub const ONE: U256 = U256([1, 0, 0, 0]);
/// `2^256 − P`.
pub(super) const C: u64 = 0x1_0000_03d1;
pub(super) const P_COMPLEMENT: [u64; 1] = [C];
/// `2^256 − N`.
pub(super) const N_COMPLEMENT: [u64; 3] = [0x402d_a173_2fc9_bebf, 0x4551_2319_50b7_5fc4, 1];

pub(super) fn lt(a: &U256, b: &U256) -> bool {
    sub4(a, b).1
}

pub(super) fn add4(a: &U256, b: &U256) -> (U256, bool) {
    let mut sum = ZERO;
    let mut carry = false;
    for i in 0..4 {
        let (s, c1) = a[i].overflowing_add(b[i]);
        let (s, c2) = s.overflowing_add(u64::from(carry));
        sum[i] = s;
        carry = c1 | c2;
    }
    (sum, carry)
}

pub(super) fn sub4(a: &U256, b: &U256) -> (U256, bool) {
    let mut difference = ZERO;
    let mut borrow = false;
    for i in 0..4 {
        let (d, b1) = a[i].overflowing_sub(b[i]);
        let (d, b2) = d.overflowing_sub(u64::from(borrow));
        difference[i] = d;
        borrow = b1 | b2;
    }
    (difference, borrow)
}

/// `a mod m` for any `a < 2^256`, since both moduli exceed `2^255`.
pub(super) fn canonical(a: &U256, m: &U256) -> U256 {
    let (reduced, borrow) = sub4(a, m);
    if borrow {
        *a
    } else {
        reduced
    }
}

/// `a + b mod m` for `a, b < m`.
pub(super) fn add_mod(a: &U256, b: &U256, m: &U256) -> U256 {
    let (sum, carry) = add4(a, b);
    let (reduced, borrow) = sub4(&sum, m);
    if carry || !borrow {
        reduced
    } else {
        sum
    }
}

/// `a − b mod m` for `a, b < m`.
pub(super) fn sub_mod(a: &U256, b: &U256, m: &U256) -> U256 {
    let (difference, borrow) = sub4(a, b);
    if borrow {
        add4(&difference, m).0
    } else {
        difference
    }
}

/// `a mod P` for any `a < 2^256`. The top three limbs of `P` are all ones,
/// so `a ≥ P` exactly when those of `a` are too and its low limb is at least
/// `P`'s; then `a − P` is the excess of that limb.
pub(super) fn canonical_p(a: &U256) -> U256 {
    if a[1] & a[2] & a[3] == u64::MAX && a[0] >= P[0] {
        U256([a[0] - P[0], 0, 0, 0])
    } else {
        *a
    }
}

/// `a + b mod P` for `a, b < P`.
#[inline(always)]
pub(super) fn add_p(a: &U256, b: &U256) -> U256 {
    let (sum, carry) = add4(a, b);
    if carry {
        // `a + b − P = sum + C`, which is below `P`.
        add4(&sum, &U256([C, 0, 0, 0])).0
    } else {
        canonical_p(&sum)
    }
}

/// `a − b mod P` for `a, b < P`.
#[inline(always)]
pub(super) fn sub_p(a: &U256, b: &U256) -> U256 {
    let (difference, borrow) = sub4(a, b);
    if borrow {
        // `a − b + P = difference − C`, which is positive.
        sub4(&difference, &U256([C, 0, 0, 0])).0
    } else {
        difference
    }
}

pub(super) fn mul_wide(a: &U256, b: &U256) -> [u64; 8] {
    let mut product = [0; 8];
    for i in 0..4 {
        let mut carry = 0;
        for j in 0..4 {
            let t = u128::from(a[i]) * u128::from(b[j])
                + u128::from(product[i + j])
                + u128::from(carry);
            product[i + j] = t as u64;
            carry = (t >> 64) as u64;
        }
        product[i + 4] = carry;
    }
    product
}

/// `round(k·g / 2^384)` for the GLV rounding constants, which are below `2^256`.
pub(super) fn mul_shift_384(k: &U256, g: &U256) -> U256 {
    let product = mul_wide(k, g);
    let rounded =
        (u128::from(product[6]) | u128::from(product[7]) << 64) + u128::from(product[5] >> 63);
    U256([rounded as u64, (rounded >> 64) as u64, 0, 0])
}

/// Reduces `wide < 2^512` modulo `m = 2^256 − c` by folding the high half
/// `h·2^256 ≡ h·c` until it vanishes, then subtracting `m` at most once.
pub(super) fn reduce<const C: usize>(mut wide: [u64; 8], c: &[u64; C], m: &U256) -> U256 {
    // Testing the limbs one by one avoids a byte-wise `memcmp` call.
    while wide[4..].iter().any(|&limb| limb != 0) {
        let mut folded = [wide[0], wide[1], wide[2], wide[3], 0, 0, 0, 0];
        for i in 0..4 {
            let high = wide[4 + i];
            if high == 0 {
                continue;
            }
            let mut carry = 0;
            for (j, &cj) in c.iter().enumerate() {
                let t = u128::from(high) * u128::from(cj)
                    + u128::from(folded[i + j])
                    + u128::from(carry);
                folded[i + j] = t as u64;
                carry = (t >> 64) as u64;
            }
            let mut k = i + C;
            while carry != 0 && k < 8 {
                let (sum, overflow) = folded[k].overflowing_add(carry);
                folded[k] = sum;
                carry = u64::from(overflow);
                k += 1;
            }
        }
        wide = folded;
    }
    canonical(&U256([wide[0], wide[1], wide[2], wide[3]]), m)
}

#[cfg(test)]
mod tests {
    use super::*;
    use num_bigint::BigUint;

    fn big(a: &U256) -> BigUint {
        let digits: Vec<u32> = a
            .iter()
            .flat_map(|&limb| [limb as u32, (limb >> 32) as u32])
            .collect();
        BigUint::from_slice(&digits)
    }

    /// Values below `P` at the carry and reduction boundaries of the
    /// specialised field operations, then pseudorandom ones.
    fn values() -> Vec<U256> {
        let max = u64::MAX;
        let mut values = vec![
            ZERO,
            ONE,
            U256([2, 0, 0, 0]),
            U256([C, 0, 0, 0]),
            U256([P[0] - 1, max, max, max]),
            U256([P[0] - 2, max, max, max]),
            U256([P[0] - C, max, max, max]),
            U256([0, max, max, max]),
            U256([max, max, max, max >> 1]),
            U256([0, 0, 0, 1 << 63]),
            U256([max, max, max, max >> 2]),
            U256([0, 0, 0, 1 << 62]),
            U256([max, max, max, (1 << 63) + (1 << 62) - 1]),
            U256([0, 0, 0, (1 << 63) + (1 << 62)]),
            U256([0x5555_5555_5555_5555; 4]),
            U256([
                0x5555_5555_5555_5556,
                0x5555_5555_5555_5555,
                0x5555_5555_5555_5555,
                0x5555_5555_5555_5555,
            ]),
            U256([0xaaaa_aaaa_aaaa_aaaa; 4]),
            U256([
                0xaaaa_aaaa_aaaa_aaab,
                0xaaaa_aaaa_aaaa_aaaa,
                0xaaaa_aaaa_aaaa_aaaa,
                0xaaaa_aaaa_aaaa_aaaa,
            ]),
        ];
        // `(P ± 1)/2`, `P/3` and `P/4` rounded both ways.
        for divisor in [2_u32, 3, 4] {
            let quotient = (big(&P) / divisor).to_u64_digits();
            let quotient = U256(core::array::from_fn(|i| quotient[i]));
            values.extend([quotient, add4(&quotient, &ONE).0]);
        }
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = || {
            // splitmix64.
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };
        values.extend((0..300).map(|_| canonical_p(&U256(core::array::from_fn(|_| next())))));
        values
    }

    #[test]
    fn specialised_base_field_operations_match_num_bigint() {
        let p = big(&P);
        let values = values();
        assert!(values.iter().all(|value| big(value) < p));
        for a in &values {
            for b in &values {
                assert_eq!(big(&add_p(a, b)), (big(a) + big(b)) % &p, "{a:?} {b:?}");
                assert_eq!(
                    big(&sub_p(a, b)),
                    (big(a) + &p - big(b)) % &p,
                    "{a:?} {b:?}"
                );
            }
        }
        let max = u64::MAX;
        for a in [
            P,
            add4(&P, &ONE).0,
            U256([max; 4]),
            U256([P[0] - 1, max, max, max]),
            U256([max, max, max - 1, max]),
        ] {
            assert_eq!(big(&canonical_p(&a)), big(&a) % &p, "{a:?}");
        }
    }

    #[test]
    fn modular_operations_match_num_bigint_at_boundaries() {
        let max = U256([u64::MAX; 4]);
        for (modulus, complement) in [(P, &P_COMPLEMENT[..]), (N, &N_COMPLEMENT[..])] {
            let m = big(&modulus);
            let values = [
                ZERO,
                ONE,
                U256([2, 0, 0, 0]),
                sub4(&modulus, &ONE).0,
                modulus,
                add4(&modulus, &ONE).0,
                max,
            ];
            for a in values {
                let ca = canonical(&a, &modulus);
                assert_eq!(big(&ca), big(&a) % &m);
                for b in values {
                    let cb = canonical(&b, &modulus);
                    let wide = mul_wide(&a, &b);
                    let product = if complement.len() == 1 {
                        reduce(wide, &P_COMPLEMENT, &modulus)
                    } else {
                        reduce(wide, &N_COMPLEMENT, &modulus)
                    };
                    assert_eq!(big(&product), big(&a) * big(&b) % &m);
                    assert_eq!(big(&add_mod(&ca, &cb, &modulus)), (big(&a) + big(&b)) % &m);
                    assert_eq!(
                        big(&sub_mod(&ca, &cb, &modulus)),
                        (big(&ca) + &m - big(&cb)) % &m
                    );
                }
            }
        }
    }
}
