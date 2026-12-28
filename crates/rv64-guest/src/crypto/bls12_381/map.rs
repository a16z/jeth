use ark_bls12_381::{g1, g2, Fq, Fq2, G1Projective, G2Projective};
use ark_ec::{
    hashing::curve_maps::{swu::SWUConfig, wb::WBConfig},
    short_weierstrass::SWCurveConfig,
};
#[cfg(not(target_arch = "riscv64"))]
use ark_ff::{bls12_381_sw::fq_pow_p_minus_3_div_4, AdditiveGroup, MontFp};
use ark_ff::{Field, PrimeField, Zero};
use revm_precompile::PrecompileHalt;

use super::codec::{encode_g1, encode_g2, read_fq, read_fq2};
use super::hints::{fq2_sqrt_ratio_swu, fq_sqrt_ratio_swu, g1_into_affine, g2_into_affine};
use super::subgroup::{
    g2_double_in_place, mul_by_abs_x_g1_proj, mul_by_abs_x_g2_proj, psi2_g2_proj, psi_g2_proj,
};

/// `sqrt(-11)` in BLS12-381 `Fq` for RFC 9380 `sqrt_ratio_3mod4` with `Z = 11`.
#[cfg(not(target_arch = "riscv64"))]
const SQRT_NEG_11: Fq = MontFp!(
    "674008237974212438248723729577393239183484355108025529917084410198223800758598092373770506194640977045288353413059"
);

/// `sqrt(-5)` in BLS12-381 `Fq` for `Fq2` SWU non-square scaling (`N(Z) = N(-2 - u) = 5`).
#[cfg(not(target_arch = "riscv64"))]
const SQRT_NEG_5: Fq = MontFp!(
    "3754115229487400743760384662840082984744650971178826659753975400945528899667118516813924993650507119217982417812692"
);

#[inline]
fn parity_fq(x: &Fq) -> bool {
    (x.into_bigint().0[0] & 1) != 0
}

#[inline]
fn parity_fq2(x: &Fq2) -> bool {
    if !x.c0.is_zero() {
        parity_fq(&x.c0)
    } else {
        parity_fq(&x.c1)
    }
}

/// Computes `(is_qr, y)` where `y^2 * v == u` if `u / v` is a square in `Fq`,
/// else `y^2 * v == -u` (`p = 3 mod 4`).
#[cfg(not(target_arch = "riscv64"))]
#[inline]
fn fq_sqrt_ratio_neg1(u: &Fq, v: &Fq) -> (bool, Fq) {
    let tv2 = *u * *v;
    let tv1 = v.square() * tv2;
    let y = fq_pow_p_minus_3_div_4(&tv1) * tv2;
    (y.square() * *v == *u, y)
}

/// RFC 9380 `sqrt_ratio_3mod4(u, v)` for G1 SWU (`Z = 11`): returns `(true, sqrt(u/v))`
/// when `u/v` is a square, else `(false, sqrt(11 * u / v))`, in one `(p - 3) / 4`
/// exponentiation and zero inversions.
#[cfg(not(target_arch = "riscv64"))]
#[inline(never)]
pub(crate) fn fq_sqrt_ratio_swu_unhinted(u: &Fq, v: &Fq) -> (bool, Fq) {
    let (is_qr, y) = fq_sqrt_ratio_neg1(u, v);
    if is_qr {
        (true, y)
    } else {
        (false, y * SQRT_NEG_11)
    }
}

/// Returns `(true, sqrt(u/v))` when `u/v` is a square in `Fq2`, else
/// `(false, sqrt(Z * u / v))` for `Z = -(2 + u)`, in at most two `Fq` `(p - 3) / 4`
/// exponentiations and one `Fq` inverse.
#[cfg(not(target_arch = "riscv64"))]
#[inline(never)]
pub(crate) fn fq2_sqrt_ratio_swu_unhinted(u: &Fq2, v: &Fq2) -> (bool, Fq2) {
    let mut v_conj = *v;
    v_conj.conjugate_in_place();
    let t = *u * v_conj;
    let nv = v.c0.square() + v.c1.square();
    if t.c1.is_zero() {
        if t.c0.is_zero() {
            return (true, Fq2::ZERO);
        }
        let (ok, s) = fq_sqrt_ratio_neg1(&t.c0, &nv);
        return (
            true,
            if ok {
                Fq2::new(s, Fq::ZERO)
            } else {
                Fq2::new(Fq::ZERO, s)
            },
        );
    }

    let nt = t.c0.square() + t.c1.square();
    let s_cand = fq_pow_p_minus_3_div_4(&nt) * nt;
    let (is_qr, w, s) = if s_cand.square() == nt {
        (true, t, s_cand)
    } else {
        let z = <g2::Config as WBConfig>::IsogenousCurve::ZETA;
        let w = z * t;
        if w.c1.is_zero() {
            let (ok, sr) = fq_sqrt_ratio_neg1(&w.c0, &nv);
            return (
                false,
                if ok {
                    Fq2::new(sr, Fq::ZERO)
                } else {
                    Fq2::new(Fq::ZERO, sr)
                },
            );
        }
        (false, w, s_cand * SQRT_NEG_5)
    };

    let num_delta = w.c0 + s;
    let den_delta = nv.double();
    let (ok, c0) = fq_sqrt_ratio_neg1(&num_delta, &den_delta);
    let Some(inv) = (den_delta * c0).inverse() else {
        return (is_qr, Fq2::ZERO);
    };
    let other = w.c1 * inv;
    let y = if ok {
        Fq2::new(c0, other)
    } else {
        Fq2::new(other, c0)
    };
    (is_qr, y)
}

/// Evaluates `sum_{i=0..=deg} coeffs[i] * x^i * z^(deg - i)` using `sum_of_products::<2>`.
fn eval_proj_fq(coeffs: &[Fq], x: Fq, z_pows: &[Fq]) -> Fq {
    let deg = coeffs.len() - 1;
    let mut acc = coeffs[deg];
    for i in (0..deg).rev() {
        acc = Fq::sum_of_products(&[acc, coeffs[i]], &[x, z_pows[deg - i]]);
    }
    acc
}

/// Evaluates a monic homogeneous polynomial (`coeffs[deg] == 1`) in `Fq`.
fn eval_proj_fq_monic(coeffs: &[Fq], x: Fq, z_pows: &[Fq]) -> Fq {
    let deg = coeffs.len() - 1;
    let mut acc = x + coeffs[deg - 1] * z_pows[1];
    for i in (0..deg - 1).rev() {
        acc = Fq::sum_of_products(&[acc, coeffs[i]], &[x, z_pows[deg - i]]);
    }
    acc
}

/// Evaluates `sum_{i=0..=deg} coeffs[i] * x^i * z^(deg - i)` in `Fq2`.
#[expect(
    clippy::op_ref,
    reason = "avoid 96-byte by-value Fq2 copies across RV64 field asm calls"
)]
fn eval_proj_fq2(coeffs: &[Fq2], x: &Fq2, z_pows: &[Fq2]) -> Fq2 {
    let deg = coeffs.len() - 1;
    let mut acc = coeffs[deg];
    for i in (0..deg).rev() {
        acc *= x;
        acc += &coeffs[i] * &z_pows[deg - i];
    }
    acc
}

/// Evaluates a monic homogeneous polynomial (`coeffs[deg] == 1`) in `Fq2`.
#[expect(
    clippy::op_ref,
    reason = "avoid 96-byte by-value Fq2 copies across RV64 field asm calls"
)]
fn eval_proj_fq2_monic(coeffs: &[Fq2], x: &Fq2, z_pows: &[Fq2]) -> Fq2 {
    let deg = coeffs.len() - 1;
    let mut acc = x + &coeffs[deg - 1] * &z_pows[1];
    for i in (0..deg - 1).rev() {
        acc *= x;
        acc += &coeffs[i] * &z_pows[deg - i];
    }
    acc
}

pub(crate) fn map_fp_to_g1(fp_bytes: &[u8; 48]) -> Result<[u8; 96], PrecompileHalt> {
    let u = read_fq(fp_bytes)?;

    type Iso = <g1::Config as WBConfig>::IsogenousCurve;
    let a = Iso::COEFF_A;
    let b = Iso::COEFF_B;
    let zeta = Iso::ZETA;

    let zeta_u2 = zeta * u.square();
    let ta = zeta_u2.square() + zeta_u2;
    let num_x1 = b * (ta + Fq::ONE);
    let div = a * if ta.is_zero() { zeta } else { -ta };

    let div2 = div.square();
    let div3 = div2 * div;
    let num_gx1 = (num_x1.square() + a * div2) * num_x1 + b * div3;

    let (is_qr, y1) = fq_sqrt_ratio_swu(&num_gx1, &div3);
    let (num_x, mut y) = if is_qr {
        (num_x1, y1)
    } else {
        (zeta_u2 * num_x1, zeta_u2 * u * y1)
    };
    if parity_fq(&y) != parity_fq(&u) {
        y = -y;
    }

    // Homogeneous 11-isogeny directly into Jacobian coordinates (0 inversions).
    let mut z_pows = [Fq::ONE; 16];
    z_pows[1] = div;
    for i in 2..16 {
        z_pows[i] = z_pows[i - 1] * div;
    }
    let iso = &g1::Config::ISOGENY_MAP;
    let nx = eval_proj_fq(iso.x_map_numerator, num_x, &z_pows);
    let dx = eval_proj_fq_monic(iso.x_map_denominator, num_x, &z_pows);
    let ny = eval_proj_fq(iso.y_map_numerator, num_x, &z_pows);
    let dy = eval_proj_fq_monic(iso.y_map_denominator, num_x, &z_pows);

    let dx_scaled = div * dx;
    let z = dx_scaled * dy;
    let p_proj = if z.is_zero() {
        G1Projective::zero()
    } else {
        let dy2 = dy.square();
        let dx_dy2 = dx_scaled * dy2;
        G1Projective::new_unchecked(nx * dx_dy2, (y * ny) * dx_scaled.square() * dx_dy2, z)
    };

    // Effective cofactor clearing in G1: [1 - x]P = [|x| + 1]P.
    let mut cleared = mul_by_abs_x_g1_proj(&p_proj);
    cleared += &p_proj;
    Ok(encode_g1(&g1_into_affine(&cleared)))
}

pub(crate) fn map_fp2_to_g2(fp2_bytes: ([u8; 48], [u8; 48])) -> Result<[u8; 192], PrecompileHalt> {
    let u = read_fq2(&fp2_bytes.0, &fp2_bytes.1)?;

    type Iso = <g2::Config as WBConfig>::IsogenousCurve;
    let a = Iso::COEFF_A;
    let b = Iso::COEFF_B;
    let zeta = Iso::ZETA;

    let zeta_u2 = zeta * u.square();
    let ta = zeta_u2.square() + zeta_u2;
    let num_x1 = b * (ta + Fq2::ONE);
    let div = a * if ta.is_zero() { zeta } else { -ta };

    let div2 = div.square();
    let div3 = div2 * div;
    let num_gx1 = (num_x1.square() + a * div2) * num_x1 + b * div3;

    let (is_qr, y1) = fq2_sqrt_ratio_swu(&num_gx1, &div3);
    let (num_x, mut y) = if is_qr {
        (num_x1, y1)
    } else {
        (zeta_u2 * num_x1, zeta_u2 * u * y1)
    };
    if parity_fq2(&y) != parity_fq2(&u) {
        y = -y;
    }

    // Homogeneous 3-isogeny directly into Jacobian coordinates (0 inversions).
    let z_pows = [Fq2::ONE, div, div2, div3];
    let iso = &g2::Config::ISOGENY_MAP;
    let nx = eval_proj_fq2(iso.x_map_numerator, &num_x, &z_pows);
    let dx = eval_proj_fq2_monic(iso.x_map_denominator, &num_x, &z_pows);
    let ny = eval_proj_fq2(iso.y_map_numerator, &num_x, &z_pows);
    let dy = eval_proj_fq2_monic(iso.y_map_denominator, &num_x, &z_pows);

    let dx_scaled = div * dx;
    let z = dx_scaled * dy;
    let p_proj = if z.is_zero() {
        G2Projective::zero()
    } else {
        let dy2 = dy.square();
        let dx_dy2 = dx_scaled * dy2;
        G2Projective::new_unchecked(nx * dx_dy2, (y * ny) * dx_scaled.square() * dx_dy2, z)
    };

    // Budroni-Pintore G2 cofactor clearing (ePrint 2017/419 §4.1) directly in projective coords:
    // [x^2 - x - 1]P + [x - 1]psi(P) + psi^2(2P).
    let x_p = -mul_by_abs_x_g2_proj(&p_proj);
    let psi_p = psi_g2_proj(&p_proj);
    let mut two_p = p_proj;
    g2_double_in_place(&mut two_p);
    let mut acc = psi2_g2_proj(&two_p);
    let mut tmp = x_p;
    tmp += &psi_p;
    let tmp2 = -mul_by_abs_x_g2_proj(&tmp);
    acc += &tmp2;
    acc -= &x_p;
    acc -= &psi_p;
    acc -= &p_proj;
    Ok(encode_g2(&g2_into_affine(&acc)))
}
