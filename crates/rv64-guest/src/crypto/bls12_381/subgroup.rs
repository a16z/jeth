use ark_bls12_381::{g1, Fq, Fq2, G1Affine, G1Projective, G2Affine, G2Projective};
use ark_ec::AffineRepr;
use ark_ff::{AdditiveGroup, Field, MontFp, Zero};

/// `1 / (u + 1)^((p - 1) / 3)` has `c0 = 0`; only `c1` is nonzero.
const PSI_X_C1: Fq = MontFp!(
    "4002409555221667392624310435006688643935503118305586438271171395842971157480381377015405980053539358417135540939437"
);

/// `1 / (u + 1)^((p - 1) / 2)`.
const PSI_Y: Fq2 = Fq2::new(
    MontFp!(
        "2973677408986561043442465346520108879172042883009249989176415018091420807192182638567116318576472649347015917690530"
    ),
    MontFp!(
        "1028732146235106349975324479215795277384839936929757896155643118032610843298655225875571310552543014690878354869257"
    ),
);

/// `(u + 1)^((1 - p^2) / 3)` has `c1 = 0`; only `c0` is nonzero.
const PSI2_X_C0: Fq = MontFp!(
    "4002409555221667392624310435006688643935503118305586438271171395842971157480381377015405980053539358417135540939436"
);

/// `PSI_X_C1 * PSI2_X_C0` for single-step `psi^3`.
const PSI3_X_C1: Fq = MontFp!(
    "4002409555221667393417789825735904156556882819939007885332058136124031650490837864442687629129015664037894272559786"
);

#[inline]
pub(crate) fn phi_g1_affine(p: &G1Affine) -> G1Affine {
    if p.infinity {
        return *p;
    }
    G1Affine::new_unchecked(p.x * g1::BETA, p.y)
}

#[inline]
pub(crate) fn neg_phi_g1_affine(p: &G1Affine) -> G1Affine {
    if p.infinity {
        return *p;
    }
    G1Affine::new_unchecked(p.x * g1::BETA, -p.y)
}

#[inline]
pub(crate) fn psi_g2_affine(p: &G2Affine) -> G2Affine {
    if p.infinity {
        return *p;
    }
    let y = Fq2::new(p.y.c0, -p.y.c1);
    G2Affine::new_unchecked(Fq2::new(PSI_X_C1 * p.x.c1, PSI_X_C1 * p.x.c0), y * PSI_Y)
}

#[inline]
pub(crate) fn neg_psi_g2_affine(p: &G2Affine) -> G2Affine {
    if p.infinity {
        return *p;
    }
    let y = Fq2::new(p.y.c0, -p.y.c1);
    G2Affine::new_unchecked(Fq2::new(PSI_X_C1 * p.x.c1, PSI_X_C1 * p.x.c0), -(y * PSI_Y))
}

#[inline]
pub(crate) fn psi2_g2_affine(p: &G2Affine) -> G2Affine {
    if p.infinity {
        return *p;
    }
    G2Affine::new_unchecked(Fq2::new(p.x.c0 * PSI2_X_C0, p.x.c1 * PSI2_X_C0), -p.y)
}

#[inline]
pub(crate) fn neg_psi3_g2_affine(p: &G2Affine) -> G2Affine {
    if p.infinity {
        return *p;
    }
    let y = Fq2::new(p.y.c0, -p.y.c1);
    // psi^3(x, y) = ((0, PSI3_X_C1) * x^p, -PSI_Y * y^p), so -psi^3 uses +PSI_Y.
    G2Affine::new_unchecked(Fq2::new(PSI3_X_C1 * p.x.c1, PSI3_X_C1 * p.x.c0), y * PSI_Y)
}

#[inline]
pub(crate) fn psi_g2_proj(p: &G2Projective) -> G2Projective {
    if p.is_zero() {
        return *p;
    }
    let y = Fq2::new(p.y.c0, -p.y.c1);
    let z = Fq2::new(p.z.c0, -p.z.c1);
    G2Projective::new_unchecked(Fq2::new(PSI_X_C1 * p.x.c1, PSI_X_C1 * p.x.c0), y * PSI_Y, z)
}

#[inline]
pub(crate) fn psi2_g2_proj(p: &G2Projective) -> G2Projective {
    if p.is_zero() {
        return *p;
    }
    G2Projective::new_unchecked(Fq2::new(p.x.c0 * PSI2_X_C0, p.x.c1 * PSI2_X_C0), -p.y, p.z)
}

/// In-place Jacobian doubling on BLS12-381 G1 (`a = 0`, `3M + 4S`).
/// Preserves infinity (`z == 0` implies `2 * y * z == 0`) without a branch.
#[inline]
#[expect(
    clippy::op_ref,
    reason = "avoid 48-byte by-value Fq copies across RV64 field asm calls"
)]
pub(crate) fn g1_double_in_place(p: &mut G1Projective) {
    let a = p.x.square();
    let b = p.y.square();
    let mut c = b.square();
    let mut d = &p.x * &b;
    d.double_in_place().double_in_place();
    p.z *= &p.y;
    p.z.double_in_place();
    let mut e = a.double();
    e += &a;
    p.x = e.square();
    p.x -= &d;
    p.x -= &d;
    c.double_in_place().double_in_place().double_in_place();
    d -= &p.x;
    p.y = &e * &d;
    p.y -= &c;
}

/// In-place Jacobian doubling on BLS12-381 G2 (`a = 0`, EFD `dbl-2009-l`, `2M + 5S`).
/// Preserves infinity (`z == 0` implies `2 * y * z == 0`) without a branch.
#[inline]
#[expect(
    clippy::op_ref,
    reason = "avoid 96-byte by-value Fq2 copies across RV64 field asm calls"
)]
pub(crate) fn g2_double_in_place(p: &mut G2Projective) {
    let a = p.x.square();
    let b = p.y.square();
    let mut c = b.square();
    let mut d = &p.x + &b;
    d.square_in_place();
    d -= &a;
    d -= &c;
    d.double_in_place();
    p.z *= &p.y;
    p.z.double_in_place();
    let mut e = a.double();
    e += &a;
    p.x = e.square();
    p.x -= &d;
    p.x -= &d;
    c.double_in_place().double_in_place().double_in_place();
    d -= &p.x;
    p.y = &e * &d;
    p.y -= &c;
}

/// `[|x|] * p` for `|x| = 0xd201_0000_0001_0000` (63 doublings, 5 mixed adds).
pub(crate) fn mul_by_abs_x_g1_affine(p: &G1Affine) -> G1Projective {
    let mut acc = p.into_group();
    g1_double_in_place(&mut acc);
    acc += p;
    for _ in 0..2 {
        g1_double_in_place(&mut acc);
    }
    acc += p;
    for _ in 0..3 {
        g1_double_in_place(&mut acc);
    }
    acc += p;
    for _ in 0..9 {
        g1_double_in_place(&mut acc);
    }
    acc += p;
    for _ in 0..32 {
        g1_double_in_place(&mut acc);
    }
    acc += p;
    for _ in 0..16 {
        g1_double_in_place(&mut acc);
    }
    acc
}

/// `[|x|] * p` for `|x| = 0xd201_0000_0001_0000` (63 doublings, 5 adds).
pub(crate) fn mul_by_abs_x_g1_proj(p: &G1Projective) -> G1Projective {
    let mut acc = *p;
    g1_double_in_place(&mut acc);
    acc += p;
    for _ in 0..2 {
        g1_double_in_place(&mut acc);
    }
    acc += p;
    for _ in 0..3 {
        g1_double_in_place(&mut acc);
    }
    acc += p;
    for _ in 0..9 {
        g1_double_in_place(&mut acc);
    }
    acc += p;
    for _ in 0..32 {
        g1_double_in_place(&mut acc);
    }
    acc += p;
    for _ in 0..16 {
        g1_double_in_place(&mut acc);
    }
    acc
}

/// `[|x|] * p` in G2 for `|x| = 0xd201_0000_0001_0000` (63 doublings, 5 mixed adds).
pub(crate) fn mul_by_abs_x_g2_affine(p: &G2Affine) -> G2Projective {
    let mut acc = p.into_group();
    g2_double_in_place(&mut acc);
    acc += p;
    for _ in 0..2 {
        g2_double_in_place(&mut acc);
    }
    acc += p;
    for _ in 0..3 {
        g2_double_in_place(&mut acc);
    }
    acc += p;
    for _ in 0..9 {
        g2_double_in_place(&mut acc);
    }
    acc += p;
    for _ in 0..32 {
        g2_double_in_place(&mut acc);
    }
    acc += p;
    for _ in 0..16 {
        g2_double_in_place(&mut acc);
    }
    acc
}

/// `[|x|] * p` in G2 for `|x| = 0xd201_0000_0001_0000` (63 doublings, 5 adds).
pub(crate) fn mul_by_abs_x_g2_proj(p: &G2Projective) -> G2Projective {
    let mut acc = *p;
    g2_double_in_place(&mut acc);
    acc += p;
    for _ in 0..2 {
        g2_double_in_place(&mut acc);
    }
    acc += p;
    for _ in 0..3 {
        g2_double_in_place(&mut acc);
    }
    acc += p;
    for _ in 0..9 {
        g2_double_in_place(&mut acc);
    }
    acc += p;
    for _ in 0..32 {
        g2_double_in_place(&mut acc);
    }
    acc += p;
    for _ in 0..16 {
        g2_double_in_place(&mut acc);
    }
    acc
}

#[inline]
pub(crate) fn proj_eq_affine_g1(proj: &G1Projective, aff: &G1Affine) -> bool {
    if proj.is_zero() {
        return aff.infinity;
    }
    if aff.infinity {
        return false;
    }
    let z2 = proj.z.square();
    if proj.x != aff.x * z2 {
        return false;
    }
    proj.y == aff.y * (z2 * proj.z)
}

#[inline]
pub(crate) fn proj_eq_affine_g2(proj: &G2Projective, aff: &G2Affine) -> bool {
    if proj.is_zero() {
        return aff.infinity;
    }
    if aff.infinity {
        return false;
    }
    let z2 = proj.z.square();
    if proj.x != aff.x * z2 {
        return false;
    }
    proj.y == aff.y * (z2 * proj.z)
}

/// Fast G1 subgroup check (Scott, ePrint 2021/1130 §6): `[-|x|^2]P == phi(P)`.
/// Because `phi^2 + phi + 1 = 0` on `E(Fp)`, `[-|x|^2]P = phi(P)` implies
/// `[|x|^4 - |x|^2 + 1]P = [r]P = O`, so the kernel on `E(Fp)` is exactly `G1`.
pub(crate) fn is_in_g1_subgroup_unhinted(p: &G1Affine) -> bool {
    if p.infinity {
        return true;
    }
    let xp = mul_by_abs_x_g1_affine(p);
    let neg_x2_p = -mul_by_abs_x_g1_proj(&xp);
    let phi_p = phi_g1_affine(p);
    proj_eq_affine_g1(&neg_x2_p, &phi_p)
}

pub(crate) fn is_in_g1_subgroup(p: &G1Affine) -> bool {
    super::hints::is_in_g1_subgroup(p)
}

/// Scott's fast G2 subgroup check (ePrint 2021/1130 §4): `[-|x|]Q == psi(Q)`.
pub(crate) fn is_in_g2_subgroup(p: &G2Affine) -> bool {
    if p.infinity {
        return true;
    }
    let neg_xp = -mul_by_abs_x_g2_affine(p);
    let psi_p = psi_g2_affine(p);
    proj_eq_affine_g2(&neg_xp, &psi_p)
}
