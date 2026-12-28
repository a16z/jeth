//! Guest-side verifiers for untrusted BLS12-381 hints (`FLAG_BLS_HINTS`).
//!
//! On `riscv64`, every verifier strictly consumes from `jeth_core::advice::bls_hints`
//! with zero fallback: EOF, non-canonical limbs, bad flags, or a failed algebraic
//! relation all abort the guest. Native tests default to the unhinted path so
//! existing reference tests run without hints and opt into hinted execution via
//! [`HintModeGuard`].

use ark_bls12_381::{g1, Fq, Fq12, Fq2, G1Affine, G1Projective, G2Affine, G2Projective};
#[cfg(not(target_arch = "riscv64"))]
use ark_ec::CurveGroup;
use ark_ec::{short_weierstrass::SWCurveConfig, AffineRepr};
use ark_ff::{AdditiveGroup, Field, One, Zero};
use jeth_core::advice::bls_hints;

use super::pairing;
use super::subgroup::{
    is_in_g1_subgroup_unhinted, mul_by_abs_x_g1_affine, proj_eq_affine_g1, proj_eq_affine_g2,
};

#[cfg(all(not(target_arch = "riscv64"), test))]
std::thread_local! {
    static USE_BLS_HINTS: core::cell::Cell<bool> = const { core::cell::Cell::new(false) };
}

#[cfg(all(not(target_arch = "riscv64"), test))]
pub(crate) struct HintModeGuard {
    prev: bool,
}

#[cfg(all(not(target_arch = "riscv64"), test))]
impl HintModeGuard {
    pub(crate) fn enable() -> Self {
        let prev = USE_BLS_HINTS.with(|flag| flag.replace(true));
        Self { prev }
    }
}

#[cfg(all(not(target_arch = "riscv64"), test))]
impl Drop for HintModeGuard {
    fn drop(&mut self) {
        USE_BLS_HINTS.with(|flag| flag.set(self.prev));
    }
}

#[inline(always)]
pub(crate) fn use_hints() -> bool {
    #[cfg(target_arch = "riscv64")]
    {
        true
    }
    #[cfg(all(not(target_arch = "riscv64"), test))]
    {
        USE_BLS_HINTS.with(core::cell::Cell::get)
    }
    #[cfg(all(not(target_arch = "riscv64"), not(test)))]
    {
        false
    }
}

/// Verified `Fq` inverse: zero returns `None` without a hint; nonzero reads
/// canonical `inv < p` and asserts `a * inv == 1`.
#[cfg(test)]
#[inline]
pub(crate) fn fq_inv_mont(a: &Fq) -> Option<Fq> {
    if a.is_zero() {
        return None;
    }
    #[cfg(not(target_arch = "riscv64"))]
    if !use_hints() {
        return a.inverse();
    }
    let inv = bls_hints::pop_fq();
    assert_eq!(*a * inv, Fq::ONE, "invalid BLS12-381 Fq inverse hint");
    Some(inv)
}

/// Verified `Fq` quotient `num / den`: zero `den` returns `None` without a hint;
/// nonzero reads canonical `q < p` and asserts `q * den == num`.
#[inline]
pub(crate) fn fq_div(num: &Fq, den: &Fq) -> Option<Fq> {
    if den.is_zero() {
        return None;
    }
    #[cfg(not(target_arch = "riscv64"))]
    if !use_hints() {
        return den.inverse().map(|inv| *num * inv);
    }
    let q = bls_hints::pop_fq();
    assert_eq!(q * *den, *num, "invalid BLS12-381 Fq quotient hint");
    Some(q)
}

/// Verified `Fq2` inverse: zero returns `None` without a hint; nonzero reads
/// canonical `inv` and asserts `a * inv == 1`.
#[cfg(test)]
#[inline]
pub(crate) fn fq2_inv(a: &Fq2) -> Option<Fq2> {
    if a.is_zero() {
        return None;
    }
    #[cfg(not(target_arch = "riscv64"))]
    if !use_hints() {
        return a.inverse();
    }
    let inv = bls_hints::pop_fq2();
    assert_eq!(*a * inv, Fq2::ONE, "invalid BLS12-381 Fq2 inverse hint");
    Some(inv)
}

/// Verified `Fq2` quotient `num / den`: zero `den` returns `None` without a hint;
/// nonzero reads canonical `q` and asserts `q * den == num`.
#[inline]
pub(crate) fn fq2_div(num: &Fq2, den: &Fq2) -> Option<Fq2> {
    if den.is_zero() {
        return None;
    }
    #[cfg(not(target_arch = "riscv64"))]
    if !use_hints() {
        return den.inverse().map(|inv| *num * inv);
    }
    let q = bls_hints::pop_fq2();
    assert_eq!(q * *den, *num, "invalid BLS12-381 Fq2 quotient hint");
    Some(q)
}

/// Verified `Fq` square root: zero returns `Some(0)` without a hint; nonzero reads
/// `(is_qr, y)` and asserts `y^2 == x` (`is_qr == 1`) or `y^2 == 11 * x` (`is_qr == 0`).
#[inline]
pub(crate) fn fq_sqrt(x: &Fq) -> Option<Fq> {
    if x.is_zero() {
        return Some(Fq::ZERO);
    }
    #[cfg(not(target_arch = "riscv64"))]
    if !use_hints() {
        return ark_ff::bls12_381_sw::fq_sqrt(x);
    }
    let is_qr = bls_hints::pop_word();
    assert!(is_qr <= 1, "invalid BLS12-381 Fq sqrt flag");
    let y = bls_hints::pop_fq();
    if is_qr == 1 {
        assert_eq!(y.square(), *x, "invalid BLS12-381 Fq sqrt hint");
        Some(y)
    } else {
        assert_eq!(
            y.square(),
            bls_hints::mul_fq_by_11(x),
            "invalid BLS12-381 Fq non-square hint"
        );
        None
    }
}

/// Verified `Fq2` square root: zero returns `Some(0)` without a hint; nonzero reads
/// `(is_qr, y)` and asserts `y^2 == x` (`is_qr == 1`) or `y^2 == -(2 + u) * x` (`is_qr == 0`).
#[cfg(test)]
pub(crate) fn fq2_sqrt(x: &Fq2) -> Option<Fq2> {
    if x.is_zero() {
        return Some(Fq2::ZERO);
    }
    if !use_hints() {
        return ark_ff::bls12_381_sw::fq2_sqrt(x);
    }
    let is_qr = bls_hints::pop_word();
    assert!(is_qr <= 1, "invalid BLS12-381 Fq2 sqrt flag");
    let y = bls_hints::pop_fq2();
    if is_qr == 1 {
        assert_eq!(y.square(), *x, "invalid BLS12-381 Fq2 sqrt hint");
        Some(y)
    } else {
        assert_eq!(
            y.square(),
            bls_hints::mul_fq2_by_swu_z(x),
            "invalid BLS12-381 Fq2 non-square hint"
        );
        None
    }
}

/// Verified RFC 9380 `sqrt_ratio_3mod4(u, v)` for G1 SWU (`Z = 11`).
#[inline]
pub(crate) fn fq_sqrt_ratio_swu(u: &Fq, v: &Fq) -> (bool, Fq) {
    if v.is_zero() {
        return (false, Fq::ZERO);
    }
    if u.is_zero() {
        return (true, Fq::ZERO);
    }
    #[cfg(not(target_arch = "riscv64"))]
    if !use_hints() {
        return super::map::fq_sqrt_ratio_swu_unhinted(u, v);
    }
    let is_qr = bls_hints::pop_word();
    assert!(is_qr <= 1, "invalid BLS12-381 Fq sqrt_ratio flag");
    let y = bls_hints::pop_fq();
    let lhs = y.square() * *v;
    if is_qr == 1 {
        assert_eq!(lhs, *u, "invalid BLS12-381 Fq sqrt_ratio hint");
        (true, y)
    } else {
        assert_eq!(
            lhs,
            bls_hints::mul_fq_by_11(u),
            "invalid BLS12-381 Fq sqrt_ratio non-square hint"
        );
        (false, y)
    }
}

/// Verified RFC 9380 `sqrt_ratio(u, v)` for G2 SWU (`Z = -(2 + u)`).
#[inline]
pub(crate) fn fq2_sqrt_ratio_swu(u: &Fq2, v: &Fq2) -> (bool, Fq2) {
    if v.is_zero() {
        return (false, Fq2::ZERO);
    }
    if u.is_zero() {
        return (true, Fq2::ZERO);
    }
    #[cfg(not(target_arch = "riscv64"))]
    if !use_hints() {
        return super::map::fq2_sqrt_ratio_swu_unhinted(u, v);
    }
    let is_qr = bls_hints::pop_word();
    assert!(is_qr <= 1, "invalid BLS12-381 Fq2 sqrt_ratio flag");
    let y = bls_hints::pop_fq2();
    let lhs = y.square() * *v;
    if is_qr == 1 {
        assert_eq!(lhs, *u, "invalid BLS12-381 Fq2 sqrt_ratio hint");
        (true, y)
    } else {
        assert_eq!(
            lhs,
            bls_hints::mul_fq2_by_swu_z(u),
            "invalid BLS12-381 Fq2 sqrt_ratio non-square hint"
        );
        (false, y)
    }
}

/// Verified Jacobian-to-affine normalization for G1 (`p.x == x * p.z^2`, `p.y == y * p.z^3`).
#[inline]
pub(crate) fn g1_into_affine(p: &G1Projective) -> G1Affine {
    if p.is_zero() {
        return G1Affine::zero();
    }
    #[cfg(not(target_arch = "riscv64"))]
    if !use_hints() {
        return p.into_affine();
    }
    let aff = G1Affine::new_unchecked(bls_hints::pop_fq(), bls_hints::pop_fq());
    assert!(
        proj_eq_affine_g1(p, &aff),
        "invalid BLS12-381 G1 affine hint"
    );
    aff
}

/// Verified Jacobian-to-affine normalization for G2 (`p.x == x * p.z^2`, `p.y == y * p.z^3`).
#[inline]
pub(crate) fn g2_into_affine(p: &G2Projective) -> G2Affine {
    if p.is_zero() {
        return G2Affine::zero();
    }
    #[cfg(not(target_arch = "riscv64"))]
    if !use_hints() {
        return p.into_affine();
    }
    let aff = G2Affine::new_unchecked(bls_hints::pop_fq2(), bls_hints::pop_fq2());
    assert!(
        proj_eq_affine_g2(p, &aff),
        "invalid BLS12-381 G2 affine hint"
    );
    aff
}

/// Verified G1 subgroup check for an on-curve point `p`:
/// - `tag == 1`: pops on-curve `Q` and asserts `[|x| + 1] Q == P`, proving `P in G1`
///   because `(|x| + 1) * r` annihilates `E(Fq)`.
/// - `tag == 0`: runs the unhinted Scott check and asserts `!in_g1`, rejecting false negatives.
#[inline]
pub(crate) fn is_in_g1_subgroup(p: &G1Affine) -> bool {
    if p.infinity {
        return true;
    }
    #[cfg(not(target_arch = "riscv64"))]
    if !use_hints() {
        return is_in_g1_subgroup_unhinted(p);
    }
    let in_subgroup = bls_hints::pop_word();
    assert!(in_subgroup <= 1, "invalid BLS12-381 G1 subgroup flag");
    if in_subgroup == 1 {
        let qx = bls_hints::pop_fq();
        let qy = bls_hints::pop_fq();
        assert_eq!(
            qy.square(),
            qx.square() * qx + g1::Config::COEFF_B,
            "BLS12-381 G1 subgroup witness not on curve"
        );
        let q = G1Affine::new_unchecked(qx, qy);
        let mut cleared = mul_by_abs_x_g1_affine(&q);
        cleared += &q;
        assert!(
            proj_eq_affine_g1(&cleared, p),
            "invalid BLS12-381 G1 subgroup witness"
        );
        true
    } else {
        assert!(
            !is_in_g1_subgroup_unhinted(p),
            "false negative BLS12-381 G1 subgroup hint"
        );
        false
    }
}

#[inline]
fn fq12_conj(mut x: Fq12) -> Fq12 {
    x.conjugate_in_place();
    x
}

/// Verify an ePrint 2024/640 pairing residue witness `w` proving `final_exp(f) == 1`:
/// `f != 0`, `w in G_{Phi_6}`, and `w^(p - x) * h == h^(p^6)` for `h = f^(p^2 + 1)`.
pub(crate) fn check_pairing_residue_one(f: &Fq12, w: &Fq12) {
    assert!(
        !f.is_zero()
            && !w.is_zero()
            && pairing::fq12_mul(&w.frobenius_map(4), w) == w.frobenius_map(2),
        "invalid pairing residue witness"
    );
    let h = pairing::fq12_mul(&f.frobenius_map(2), f);
    let w_px = pairing::fq12_mul(&w.frobenius_map(1), &pairing::exp_by_abs_x(w));
    assert_eq!(
        pairing::fq12_mul(&w_px, &h),
        fq12_conj(h),
        "invalid pairing residue witness"
    );
}

/// Verify a non-one pairing witness `(u, w)` from `bls_hints` proving `final_exp(f) != 1`:
/// `u in G_T \ {1}` (`u in G_{Phi_6} \ {1}` with `u^|x| == u^(-p)`), `w in G_{Phi_6}`,
/// and `w^(p - x) * u * h == h^(p^6)` for `h = f^(p^2 + 1)`.
pub(crate) fn check_pairing_residue_non_one(f: &Fq12) {
    assert!(
        !f.is_zero(),
        "non-one pairing witness for zero Miller output"
    );
    let u = bls_hints::pop_fq12();
    assert!(
        !u.is_zero()
            && !u.is_one()
            && pairing::fq12_mul(&u.frobenius_map(4), &u) == u.frobenius_map(2),
        "invalid non-one pairing subgroup witness"
    );
    assert_eq!(
        pairing::exp_by_abs_x(&u),
        fq12_conj(u.frobenius_map(1)),
        "invalid non-one pairing G_T witness"
    );
    let w = bls_hints::pop_fq12();
    assert!(
        !w.is_zero() && pairing::fq12_mul(&w.frobenius_map(4), &w) == w.frobenius_map(2),
        "invalid non-one pairing residue witness"
    );
    let h = pairing::fq12_mul(&f.frobenius_map(2), f);
    let w_px = pairing::fq12_mul(&w.frobenius_map(1), &pairing::exp_by_abs_x(&w));
    let uh = pairing::fq12_mul(&u, &h);
    assert_eq!(
        pairing::fq12_mul(&w_px, &uh),
        fq12_conj(h),
        "invalid non-one pairing residue witness"
    );
}

/// Verified EIP-2537 `0x0f` pairing check from Miller loop output `f`.
pub(crate) fn check_pairing_0x0f(f: &Fq12) -> bool {
    #[cfg(not(target_arch = "riscv64"))]
    if !use_hints() {
        return pairing::final_exponentiation(*f).is_some_and(|out| out.is_one());
    }
    if f.is_zero() {
        return false;
    }
    let is_one = bls_hints::pop_word();
    assert!(is_one <= 1, "invalid BLS12-381 pairing flag");
    if is_one == 1 {
        let w = bls_hints::pop_fq12();
        check_pairing_residue_one(f, &w);
        true
    } else {
        check_pairing_residue_non_one(f);
        false
    }
}
