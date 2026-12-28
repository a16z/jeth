//! EIP-4844 point evaluation with precomputed G2 lines, fast G1 subgroup/MSM,
//! and host-supplied pairing residue witnesses.
//!
//! REVM checks `e(C − [y]G₁, −G₂) · e(π, [τ]G₂ − [z]G₂) = 1`. By bilinearity
//! the same equation is
//!
//! `e(C − [y]G₁ + [z]π, −G₂) · e(π, [τ]G₂) = 1`,
//!
//! whose G2 arguments are constants shipped in `g2-prepared.bin` (eliminating
//! runtime `G2Prepared::from` setup). Both compressed G1 inputs are subgroup
//! checked with a direct 64-bit `|x|` ladder (Scott, ePrint 2021/1130 §6),
//! `[z]π − [y]G₁` runs in a single 4-way 128-bit GLV width-5 wNAF loop, and
//! when the JEF container supplies a residue witness (ePrint 2024/640) the
//! guest verifies it completely instead of running the full final
//! exponentiation. Any invalid witness aborts the guest.

use ark_bls12_381::{g1, Fq, Fq12, Fq2, Fr, G1Affine, G1Projective};
use ark_ec::{scalar_mul::glv::GLVConfig, AffineRepr, CurveGroup, PrimeGroup};
use ark_ff::{AdditiveGroup, BigInt, Field, One, PrimeField, Zero};
use ark_serialize::CanonicalDeserialize;
use jeth_core::advice::{
    kzg_witnesses::{self, check_witness},
    KzgWitness,
};
use revm_precompile::{primitives::OnceLock, PrecompileHalt};

use super::bls12_381::{
    msm::batch_normalize_g1,
    pairing::{final_exponentiation, flush_line, fq12_square_in_place, push_line, Line014},
    subgroup::{g1_double_in_place, is_in_g1_subgroup},
};

const ABS_X: u64 = 0xd201_0000_0001_0000;
const COEFFICIENTS: usize = 68;
const POINT_BYTES: usize = COEFFICIENTS * 3 * 2 * 6 * 8;
const COEFF_WORDS: usize = 3 * 2 * 6;
const POINT_WORDS: usize = POINT_BYTES / 8;

// Decode the checked-in little-endian G2 line table at compile time so guest
// loads are 8-byte aligned words without runtime G2 preparation.
static G2_DATA: [u64; 2 * POINT_BYTES / 8] = {
    let bytes = include_bytes!("../../../core/src/kzg/g2-prepared.bin");
    let mut words = [0; 2 * POINT_BYTES / 8];
    let mut i = 0;
    while i < words.len() {
        let j = 8 * i;
        words[i] = u64::from_le_bytes([
            bytes[j],
            bytes[j + 1],
            bytes[j + 2],
            bytes[j + 3],
            bytes[j + 4],
            bytes[j + 5],
            bytes[j + 6],
            bytes[j + 7],
        ]);
        i += 1;
    }
    words
};

/// wNAF window width for the 4-way 128-bit GLV Shamir loop.
const W: usize = 5;
/// Odd multiples `1, 3, …, 15` per base point.
const TABLE: usize = 1 << (W - 2);
/// Digits for an unsigned 128-bit GLV half plus the top wNAF carry bit.
const DIGITS: usize = 129;

#[cfg(test)]
fn fixed_points() -> [ark_ec::bls12::G2Prepared<ark_bls12_381::Config>; 2] {
    core::array::from_fn(|point| {
        let mut offset = point * POINT_WORDS;
        let mut field = || {
            let limbs = core::array::from_fn(|_| {
                let limb = G2_DATA[offset];
                offset += 1;
                limb
            });
            Fq::new_unchecked(BigInt(limbs))
        };
        let ell_coeffs: Vec<(Fq2, Fq2, Fq2)> = (0..COEFFICIENTS)
            .map(|_| {
                let a = Fq2::new(field(), field());
                let b = Fq2::new(field(), field());
                let c = Fq2::new(field(), field());
                (a, b, c)
            })
            .collect();
        ark_ec::bls12::G2Prepared {
            ell_coeffs,
            infinity: false,
        }
    })
}

#[inline(always)]
fn read_g2_fq(off: usize) -> Fq {
    Fq::new_unchecked(BigInt([
        G2_DATA[off],
        G2_DATA[off + 1],
        G2_DATA[off + 2],
        G2_DATA[off + 3],
        G2_DATA[off + 4],
        G2_DATA[off + 5],
    ]))
}

#[inline]
#[expect(
    clippy::op_ref,
    reason = "avoid 48-byte by-value Fq copies across RV64 field asm calls"
)]
fn read_g2_line(point: usize, idx: usize, p: &G1Affine) -> Line014 {
    let base = point * POINT_WORDS + idx * COEFF_WORDS;
    let c0 = Fq2::new(read_g2_fq(base), read_g2_fq(base + 6));
    let c1 = Fq2::new(&read_g2_fq(base + 12) * &p.x, &read_g2_fq(base + 18) * &p.x);
    let c2 = Fq2::new(&read_g2_fq(base + 24) * &p.y, &read_g2_fq(base + 30) * &p.y);
    (c0, c1, c2)
}

/// Evaluates `e(lhs, -G2) * e(proof, [tau]G2)` directly from `G2_DATA` with
/// fused 2-line sparse products (`mul_014_by_014` + `mul_by_01245`), matching
/// `Bls12_381::multi_miller_loop` bit-for-bit without allocating line tables.
fn kzg_multi_miller_loop(lhs: G1Affine, proof: G1Affine) -> Fq12 {
    if lhs.infinity && proof.infinity {
        return Fq12::ONE;
    }
    let mut f: Option<Fq12> = None;
    let mut pending: Option<Line014> = None;
    let mut idx = 0usize;

    for bit in (0..63).rev() {
        if let Some(acc) = f.as_mut() {
            fq12_square_in_place(acc);
        }
        if !lhs.infinity {
            push_line(&mut f, &mut pending, read_g2_line(0, idx, &lhs));
        }
        if !proof.infinity {
            push_line(&mut f, &mut pending, read_g2_line(1, idx, &proof));
        }
        idx += 1;
        if ((ABS_X >> bit) & 1) != 0 {
            if !lhs.infinity {
                push_line(&mut f, &mut pending, read_g2_line(0, idx, &lhs));
            }
            if !proof.infinity {
                push_line(&mut f, &mut pending, read_g2_line(1, idx, &proof));
            }
            idx += 1;
        }
        flush_line(&mut f, &mut pending);
    }

    let mut out = f.unwrap_or(Fq12::ONE);
    out.conjugate_in_place();
    out
}

/// Precomputed affine odd multiples `[1, 3, …, 15]·G₁` and their endomorphism
/// images, normalized once per block with a single batch inversion.
fn g1_gen_tables() -> &'static ([G1Affine; TABLE], [G1Affine; TABLE]) {
    static TABLES: OnceLock<([G1Affine; TABLE], [G1Affine; TABLE])> = OnceLock::new();
    TABLES.get_or_init(|| {
        let g = G1Projective::generator();
        let twice = g.double();
        let mut proj = [g; TABLE];
        for i in 1..TABLE {
            proj[i] = proj[i - 1] + twice;
        }
        let affine_vec = G1Projective::normalize_batch(&proj);
        let base: [G1Affine; TABLE] = core::array::from_fn(|i| affine_vec[i]);
        let endo: [G1Affine; TABLE] =
            core::array::from_fn(|i| g1::Config::endomorphism_affine(&base[i]));
        (base, endo)
    })
}

pub(crate) fn verify(
    z: &[u8; 32],
    y: &[u8; 32],
    commitment: &[u8; 48],
    proof: &[u8; 48],
) -> Result<(), PrecompileHalt> {
    if verify_bool(z, y, commitment, proof) {
        Ok(())
    } else {
        Err(PrecompileHalt::BlobVerifyKzgProofFailed)
    }
}

fn verify_bool(z: &[u8; 32], y: &[u8; 32], commitment: &[u8; 48], proof: &[u8; 48]) -> bool {
    let Some(commitment) = read_g1(commitment) else {
        return false;
    };
    let Some(proof) = read_g1(proof) else {
        return false;
    };
    let (Some(z), Some(y)) = (canonical(z), canonical(y)) else {
        return false;
    };
    let lhs = linear_combination(commitment, proof, z, y);
    let f = kzg_multi_miller_loop(lhs, proof);
    check_pairing(&f, kzg_witnesses::next())
}

/// Verifies `f` via a host-supplied ePrint 2024/640 residue witness when one is
/// present, falling back to full final exponentiation when no witness is given
/// or `available == 0`. Any invalid witness aborts the guest so a prover cannot
/// forge a failed precompile on a valid KZG opening.
fn check_pairing(f: &Fq12, supplied: Option<KzgWitness>) -> bool {
    let Some(witness) = supplied else {
        return final_exponentiation(*f).is_some_and(|out| out.is_one());
    };
    assert!(witness.available <= 1, "pairing witness flag");
    if witness.available == 0 {
        return final_exponentiation(*f).is_some_and(|out| out.is_one());
    }
    let mut canonical_limbs = true;
    let coefficients = witness.limbs.map(|words| {
        let coefficient = Fq::from_bigint(BigInt(words));
        canonical_limbs &= coefficient.is_some();
        coefficient.unwrap_or_default()
    });
    assert!(canonical_limbs, "canonical pairing witness coefficient");
    let w = Fq12::from_base_prime_field_elems(coefficients);
    assert!(
        w.is_some_and(|w| check_witness(f, &w)),
        "invalid pairing residue witness"
    );
    true
}

/// Compressed G1 deserialization with Scott's fast subgroup check
/// (ePrint 2021/1130 §6): `[-|x|²]P == phi(P)`.
fn read_g1(bytes: &[u8; 48]) -> Option<G1Affine> {
    let point = G1Affine::deserialize_compressed_unchecked(&bytes[..]).ok()?;
    is_in_g1_subgroup(&point).then_some(point)
}

/// Writes the signed width-`W` NAF of a GLV half `< 2^128` into `digits` (LSB first).
///
/// For the pinned `ark-bls12-381` 0.5.0 basis `((x², 1), (-1, x² - 1))` with
/// `x² < 2^127.44` and `0 <= k < r = x^4 - x^2 + 1`, `GLVConfig::scalar_decomposition`
/// yields `beta_2 = 0`, `|k_1| <= x² / 2 + 1 < 2^127`, and `|k_2| <= x² - 1 < 2^128`,
/// so limbs 2 and 3 of both halves are always zero.
fn signed_wnaf(positive: bool, scalar: Fr, digits: &mut [i8; DIGITS]) {
    let limbs = scalar.into_bigint().0;
    assert_eq!(
        limbs[2] | limbs[3],
        0,
        "BLS12-381 GLV half exceeds 128 bits"
    );
    let k = u128::from(limbs[0]) | (u128::from(limbs[1]) << 64);
    let bits = |position: usize, count: usize| -> i32 {
        if position >= 128 {
            0
        } else {
            ((k >> position) & ((1u128 << count) - 1)) as i32
        }
    };
    let mut carry = 0i32;
    let mut bit = 0usize;
    while bit < DIGITS {
        if bits(bit, 1) == carry {
            bit += 1;
            continue;
        }
        let now = W.min(DIGITS - bit);
        let mut word = bits(bit, now) + carry;
        carry = (word >> (W - 1)) & 1;
        word -= carry << W;
        digits[bit] = (if positive { word } else { -word }) as i8;
        bit += now;
    }
}

/// Computes `commitment + [z]·proof − [y]·G₁` in one 4-way 128-bit GLV wNAF loop.
fn linear_combination(commitment: G1Affine, proof: G1Affine, z: Fr, y: Fr) -> G1Affine {
    let has_proof = !proof.infinity && !z.is_zero();
    let has_gen = !y.is_zero();
    if !has_proof && !has_gen {
        return commitment;
    }

    let mut d_p0 = [0i8; DIGITS];
    let mut d_p1 = [0i8; DIGITS];
    let mut d_g0 = [0i8; DIGITS];
    let mut d_g1 = [0i8; DIGITS];

    if has_proof {
        let ((s0, k0), (s1, k1)) = g1::Config::scalar_decomposition(z);
        signed_wnaf(s0, k0, &mut d_p0);
        signed_wnaf(s1, k1, &mut d_p1);
    }
    if has_gen {
        let ((s0, k0), (s1, k1)) = g1::Config::scalar_decomposition(-y);
        signed_wnaf(s0, k0, &mut d_g0);
        signed_wnaf(s1, k1, &mut d_g1);
    }

    let (proof_odd, endo_proof_odd) = if has_proof {
        let p = proof.into_group();
        let twice = p.double();
        let mut proj_odd = [G1Projective::zero(); TABLE - 1];
        let mut cur = twice + proof;
        proj_odd[0] = cur;
        for slot in &mut proj_odd[1..] {
            cur += twice;
            *slot = cur;
        }
        let norm = batch_normalize_g1(&proj_odd);
        let base: [G1Affine; TABLE] =
            core::array::from_fn(|i| if i == 0 { proof } else { norm[i - 1] });
        let endo: [G1Affine; TABLE] =
            core::array::from_fn(|i| g1::Config::endomorphism_affine(&base[i]));
        (Some(base), Some(endo))
    } else {
        (None, None)
    };
    let (gen_odd, endo_gen_odd) = if has_gen {
        let (base, endo) = g1_gen_tables();
        (Some(base), Some(endo))
    } else {
        (None, None)
    };

    let mut acc = G1Projective::zero();
    for i in (0..DIGITS).rev() {
        if !acc.is_zero() {
            g1_double_in_place(&mut acc);
        }
        if let (Some(odd), Some(endo)) = (&proof_odd, &endo_proof_odd) {
            let digit = d_p0[i];
            if digit != 0 {
                let idx = (digit.unsigned_abs() >> 1) as usize;
                if digit > 0 {
                    acc += odd[idx];
                } else {
                    acc -= odd[idx];
                }
            }
            let digit = d_p1[i];
            if digit != 0 {
                let idx = (digit.unsigned_abs() >> 1) as usize;
                if digit > 0 {
                    acc += endo[idx];
                } else {
                    acc -= endo[idx];
                }
            }
        }
        if let (Some(base), Some(endo)) = (gen_odd, endo_gen_odd) {
            let digit = d_g0[i];
            if digit != 0 {
                let idx = (digit.unsigned_abs() >> 1) as usize;
                if digit > 0 {
                    acc += base[idx];
                } else {
                    acc -= base[idx];
                }
            }
            let digit = d_g1[i];
            if digit != 0 {
                let idx = (digit.unsigned_abs() >> 1) as usize;
                if digit > 0 {
                    acc += endo[idx];
                } else {
                    acc -= endo[idx];
                }
            }
        }
    }

    acc += commitment;
    acc.into_affine()
}

/// A big-endian scalar below `r`. REVM reduces it and compares the round trip
/// with the input, which accepts exactly these values.
fn canonical(bytes: &[u8; 32]) -> Option<Fr> {
    let limbs = core::array::from_fn(|i| {
        let start = 24 - 8 * i;
        u64::from_be_bytes(bytes[start..start + 8].try_into().unwrap())
    });
    Fr::from_bigint(BigInt::new(limbs))
}

#[cfg(test)]
mod tests;
