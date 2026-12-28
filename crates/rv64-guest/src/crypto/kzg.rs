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
//! checked via `hints::is_in_g1_subgroup` (`[|x| + 1]Q == P` on `tag == 1`,
//! Scott's endomorphism check on `tag == 0`), `[z]π − [y]G₁` runs in a single
//! 4-way 128-bit GLV width-5 wNAF loop, and on `riscv64` the JEF container
//! supplies a mandatory pairing witness (`FLAG_KZG_WITNESSES` for `e == 1`,
//! `FLAG_BLS_HINTS` for `e != 1`) with zero fallback to final exponentiation.
//! Any missing or invalid witness aborts the guest.

use ark_bls12_381::{g1, Fq, Fq12, Fq2, Fr, G1Affine, G1Projective};
use ark_ec::{scalar_mul::glv::GLVConfig, short_weierstrass::SWCurveConfig, AffineRepr};
#[cfg(not(target_arch = "riscv64"))]
use ark_ff::One;
use ark_ff::{AdditiveGroup, BigInt, Field, PrimeField, Zero};
use jeth_core::advice::{bls_hints::is_lex_largest_fq, kzg_witnesses, KzgWitness};
use revm_precompile::PrecompileHalt;

#[cfg(not(target_arch = "riscv64"))]
use super::bls12_381::pairing::final_exponentiation;
use super::bls12_381::{
    codec::{is_zero_48, read_fq},
    hints,
    pairing::{flush_line, fq12_square_in_place, push_line, Line014},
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

const fn g1_aff_mont(x: [u64; 6], y: [u64; 6]) -> G1Affine {
    G1Affine::new_unchecked(Fq::new_unchecked(BigInt(x)), Fq::new_unchecked(BigInt(y)))
}

/// Precomputed affine odd multiples `[1, 3, …, 15]·G₁` in Montgomery limbs.
static G1_GEN_BASE: [G1Affine; TABLE] = [
    g1_aff_mont(
        [
            0x5cb3_8790_fd53_0c16,
            0x7817_fc67_9976_fff5,
            0x154f_95c7_143b_a1c1,
            0xf0ae_6acd_f3d0_e747,
            0xedce_6ecc_21db_f440,
            0x1201_7741_9e0b_fb75,
        ],
        [
            0xbaac_93d5_0ce7_2271,
            0x8c22_631a_7918_fd8e,
            0xdd59_5f13_5707_25ce,
            0x51ac_5829_5040_5194,
            0x0e1c_8c3f_ad00_59c0,
            0x0bbc_3efc_5008_a26a,
        ],
    ),
    g1_aff_mont(
        [
            0xce80_364b_3ee0_9382,
            0x7e4e_721b_3a6e_0766,
            0xcf25_9a9e_f74a_07e0,
            0x73d0_b400_52ff_79d0,
            0x6c6b_6546_b30b_edba,
            0x10be_1306_4157_08a0,
        ],
        [
            0xf17a_411f_150c_5168,
            0xd691_5159_0093_dd51,
            0xad71_0783_f1ae_7249,
            0xe123_a127_d3eb_6169,
            0x2dc6_f6f5_3c9c_21a1,
            0x1638_9a58_d0a1_5a39,
        ],
    ),
    g1_aff_mont(
        [
            0x6c3a_ea95_6edc_0d65,
            0xb031_cca2_d46d_20db,
            0x89f3_afc4_4b4f_d7f2,
            0x0593_bb36_cbf5_d7d2,
            0xfa0c_d241_53cb_8d71,
            0x0bef_b962_052d_5be4,
        ],
        [
            0xafc4_3ba2_7a23_863c,
            0x39ff_5eb5_d2a4_f6b9,
            0xf978_a25d_58dd_4102,
            0x83af_773c_28f5_fce6,
            0x7906_a800_fc34_3bbb,
            0x149a_008e_9c02_17f8,
        ],
    ),
    g1_aff_mont(
        [
            0xbf6f_80fa_d984_9c75,
            0x0182_9825_4a48_192d,
            0xa858_8f92_35e2_e40d,
            0x5508_d390_e218_ff49,
            0xf29c_6756_cc2d_d13a,
            0x0d30_56fc_0db4_365f,
        ],
        [
            0x94ce_eaaf_2517_3e97,
            0xed6b_86ac_4a43_7cb8,
            0xa158_f28b_5eff_937f,
            0x4869_c5dd_a756_bdfe,
            0x54b1_5b24_176e_e9d2,
            0x092a_b1a7_57dc_00ed,
        ],
    ),
    g1_aff_mont(
        [
            0x7a2c_80ec_3289_fbfb,
            0x6168_ecd3_11aa_e712,
            0x95c5_473c_e056_fae2,
            0x7830_3ccb_2447_1267,
            0xc11d_1a84_6e21_3bdb,
            0x139f_7415_f9a3_eafb,
        ],
        [
            0x581e_9917_e0aa_274d,
            0x57b8_b553_45ac_cb55,
            0x1863_1dc5_48b6_68e8,
            0x0142_fcd9_5cdc_9d61,
            0x495c_8c27_65b9_293e,
            0x06a7_ede1_3e25_df26,
        ],
    ),
    g1_aff_mont(
        [
            0xb1ac_7cf0_99fc_51b2,
            0x7f1c_b3f7_7c4b_af15,
            0xb42e_7355_fe55_acd5,
            0xa9af_7cdb_471c_6718,
            0xabde_0908_4ec0_06dd,
            0x11ed_146b_a301_3e0d,
        ],
        [
            0xc9c2_22fe_d687_fd36,
            0x3d5d_3a74_f41b_0938,
            0x9556_0ac8_6d6b_2410,
            0x9d93_247e_7233_1aac,
            0xfe8e_ad7d_f8f6_b29c,
            0x1206_6233_1f75_4831,
        ],
    ),
    g1_aff_mont(
        [
            0x8a16_8440_c71c_832e,
            0x74bc_b6ad_405d_87c3,
            0x9b95_0211_ac94_a9bb,
            0x2d63_a72f_0c28_c875,
            0x9204_dc80_94a3_3b24,
            0x07ed_7ad1_4770_cb04,
        ],
        [
            0xbfc3_40b7_cf44_9f11,
            0x4571_54a9_ede0_7a9e,
            0x0952_2293_8277_bb0b,
            0x7658_c988_5f56_51a8,
            0x9de2_68bb_7fff_9885,
            0x0d8c_30af_3199_a4e5,
        ],
    ),
    g1_aff_mont(
        [
            0x4bd9_3ae8_e899_3ea9,
            0x219f_0055_3ccb_5556,
            0xc840_f941_c2f3_4ffd,
            0x0e0f_44d9_9e02_4f83,
            0x094f_1ad1_98b7_c7c2,
            0x126e_dcd2_b55f_d85d,
        ],
        [
            0xcad0_eb9d_5da4_e2b9,
            0x4aab_596f_385d_bd02,
            0x8eca_abbc_a553_150e,
            0xced1_0bff_f2f8_ab9e,
            0x56ab_7031_208f_0870,
            0x137a_1b3a_c667_8365,
        ],
    ),
];

/// Precomputed endomorphism images `phi([1, 3, …, 15]·G₁)` in Montgomery limbs.
static G1_GEN_ENDO: [G1Affine; TABLE] = [
    g1_aff_mont(
        [
            0x0bd6_e46c_87cb_18f5,
            0x4280_3136_f512_d18d,
            0xa1ad_eba5_d205_57ea,
            0xeaf3_743b_01de_11e0,
            0x5eed_ecd6_4578_239f,
            0x0058_d44c_6014_3eca,
        ],
        [
            0xbaac_93d5_0ce7_2271,
            0x8c22_631a_7918_fd8e,
            0xdd59_5f13_5707_25ce,
            0x51ac_5829_5040_5194,
            0x0e1c_8c3f_ad00_59c0,
            0x0bbc_3efc_5008_a26a,
        ],
    ),
    g1_aff_mont(
        [
            0x3377_4e5f_f180_5e3c,
            0xf338_ca11_1640_3497,
            0x210d_5fe5_3e86_a0fb,
            0x29df_46b0_3638_10c3,
            0xfac1_2524_585b_612f,
            0x176a_6e77_8f3f_b65f,
        ],
        [
            0xf17a_411f_150c_5168,
            0xd691_5159_0093_dd51,
            0xad71_0783_f1ae_7249,
            0xe123_a127_d3eb_6169,
            0x2dc6_f6f5_3c9c_21a1,
            0x1638_9a58_d0a1_5a39,
        ],
    ),
    g1_aff_mont(
        [
            0xffda_d44b_3c6b_4edf,
            0x52d8_b116_83c1_0e3d,
            0xe6ab_519d_b839_2469,
            0xabde_e682_9a18_17d1,
            0x9383_d06c_9e8c_d2dc,
            0x045b_eed8_6ef9_dbc2,
        ],
        [
            0xafc4_3ba2_7a23_863c,
            0x39ff_5eb5_d2a4_f6b9,
            0xf978_a25d_58dd_4102,
            0x83af_773c_28f5_fce6,
            0x7906_a800_fc34_3bbb,
            0x149a_008e_9c02_17f8,
        ],
    ),
    g1_aff_mont(
        [
            0x7a94_d640_61fa_39cc,
            0xc204_e8a5_e5e7_9deb,
            0xbedc_94d3_0b43_dd90,
            0x2a11_2158_d362_d27b,
            0x6f92_9b1a_91bd_1ade,
            0x0ff8_197c_0bb2_f495,
        ],
        [
            0x94ce_eaaf_2517_3e97,
            0xed6b_86ac_4a43_7cb8,
            0xa158_f28b_5eff_937f,
            0x4869_c5dd_a756_bdfe,
            0x54b1_5b24_176e_e9d2,
            0x092a_b1a7_57dc_00ed,
        ],
    ),
    g1_aff_mont(
        [
            0x2dc5_16ae_570a_9396,
            0x4d7a_791f_0fbe_67dd,
            0x6b81_5070_cc9b_176c,
            0x11b2_9980_fddd_4263,
            0x1fea_6a2c_d0c8_5639,
            0x17f0_cbab_944d_813b,
        ],
        [
            0x581e_9917_e0aa_274d,
            0x57b8_b553_45ac_cb55,
            0x1863_1dc5_48b6_68e8,
            0x0142_fcd9_5cdc_9d61,
            0x495c_8c27_65b9_293e,
            0x06a7_ede1_3e25_df26,
        ],
    ),
    g1_aff_mont(
        [
            0xd9f6_869f_a7be_558b,
            0xcd11_d360_6d4a_4e3d,
            0x5dee_1ebd_696a_76cf,
            0x899e_91d2_da85_b7d8,
            0xe02a_9b0a_ddf2_ddfd,
            0x05b4_92c6_55e8_04cb,
        ],
        [
            0xc9c2_22fe_d687_fd36,
            0x3d5d_3a74_f41b_0938,
            0x9556_0ac8_6d6b_2410,
            0x9d93_247e_7233_1aac,
            0xfe8e_ad7d_f8f6_b29c,
            0x1206_6233_1f75_4831,
        ],
    ),
    g1_aff_mont(
        [
            0x2bfd_2b8d_bcdf_a731,
            0x414e_397c_c0e7_0f72,
            0xfdcd_5d1d_af1f_7333,
            0x2c2b_43ad_5e94_97a2,
            0x59ec_9438_3142_4a2a,
            0x0a90_4f33_bce4_e5df,
        ],
        [
            0xbfc3_40b7_cf44_9f11,
            0x4571_54a9_ede0_7a9e,
            0x0952_2293_8277_bb0b,
            0x7658_c988_5f56_51a8,
            0x9de2_68bb_7fff_9885,
            0x0d8c_30af_3199_a4e5,
        ],
    ),
    g1_aff_mont(
        [
            0x7391_0e0d_0460_d039,
            0x2750_7e08_c511_9d58,
            0xdaf0_4999_3422_7aad,
            0x8e51_fcff_3185_7091,
            0xf5e9_360a_1862_d443,
            0x081d_f663_49f9_897b,
        ],
        [
            0xcad0_eb9d_5da4_e2b9,
            0x4aab_596f_385d_bd02,
            0x8eca_abbc_a553_150e,
            0xced1_0bff_f2f8_ab9e,
            0x56ab_7031_208f_0870,
            0x137a_1b3a_c667_8365,
        ],
    ),
];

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

/// Verifies `f` via a host-supplied ePrint 2024/640 residue witness (`available == 1`)
/// or a non-one `G_T` witness from `FLAG_BLS_HINTS` (`available == 0`). On `riscv64`,
/// missing or invalid witnesses abort with zero fallback to final exponentiation.
fn check_pairing(f: &Fq12, supplied: Option<KzgWitness>) -> bool {
    let hinted = hints::use_hints();
    let Some(witness) = supplied else {
        assert!(!hinted, "missing KZG pairing witness");
        #[cfg(not(target_arch = "riscv64"))]
        return final_exponentiation(*f).is_some_and(|out| out.is_one());
        #[cfg(target_arch = "riscv64")]
        return false;
    };
    assert!(witness.available <= 1, "pairing witness flag");
    if witness.available == 0 {
        if hinted {
            if f.is_zero() {
                return false;
            }
            hints::check_pairing_residue_non_one(f);
            return false;
        }
        #[cfg(not(target_arch = "riscv64"))]
        return final_exponentiation(*f).is_some_and(|out| out.is_one());
        #[cfg(target_arch = "riscv64")]
        return false;
    }
    let mut canonical_limbs = true;
    let coefficients = witness.limbs.map(|words| {
        let coefficient = Fq::from_bigint(BigInt(words));
        canonical_limbs &= coefficient.is_some();
        coefficient.unwrap_or_default()
    });
    assert!(canonical_limbs, "canonical pairing witness coefficient");
    let w_opt = Fq12::from_base_prime_field_elems(coefficients);
    assert!(w_opt.is_some(), "invalid pairing residue witness");
    let w = w_opt.unwrap_or_default();
    hints::check_pairing_residue_one(f, &w);
    true
}

/// Compressed G1 deserialization (Zcash / EIP-4844 wire format) using hinted `Fq`
/// square root and hinted G1 subgroup check.
fn read_g1(bytes: &[u8; 48]) -> Option<G1Affine> {
    let flags = bytes[0] & 0xe0;
    let is_compressed = (flags & 0x80) != 0;
    let is_infinity = (flags & 0x40) != 0;
    let is_largest = (flags & 0x20) != 0;
    if !is_compressed || (is_infinity && is_largest) {
        return None;
    }
    let mut x_bytes = *bytes;
    x_bytes[0] &= 0x1f;
    if is_infinity {
        return is_zero_48(&x_bytes).then_some(G1Affine::zero());
    }
    let x = read_fq(&x_bytes).ok()?;
    let rhs = x.square() * x + g1::Config::COEFF_B;
    let mut y = hints::fq_sqrt(&rhs)?;
    if !y.is_zero() && is_lex_largest_fq(&y) != is_largest {
        y = -y;
    }
    let point = G1Affine::new_unchecked(x, y);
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
        let norm: [G1Affine; TABLE - 1] =
            core::array::from_fn(|i| hints::g1_into_affine(&proj_odd[i]));
        let base: [G1Affine; TABLE] =
            core::array::from_fn(|i| if i == 0 { proof } else { norm[i - 1] });
        let endo: [G1Affine; TABLE] =
            core::array::from_fn(|i| g1::Config::endomorphism_affine(&base[i]));
        (Some(base), Some(endo))
    } else {
        (None, None)
    };
    let (gen_odd, endo_gen_odd) = if has_gen {
        (Some(&G1_GEN_BASE), Some(&G1_GEN_ENDO))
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
    hints::g1_into_affine(&acc)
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
