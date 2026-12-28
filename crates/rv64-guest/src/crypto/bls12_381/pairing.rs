#[cfg(target_arch = "riscv64")]
use alloc::vec::Vec;

use ark_bls12_381::{Fq, Fq12, Fq2, Fq6, G1Affine, G2Affine};
use ark_ff::{AdditiveGroup, CyclotomicMultSubgroup, Field, MontFp, PrimeField, Zero};
use revm_precompile::{
    bls12_381::{G1Point, G2Point},
    PrecompileHalt,
};

use super::codec::{is_zero_48, read_g1, read_g2};
use super::hints::{check_pairing_0x0f, fq2_div};

const ABS_X: u64 = 0xd201_0000_0001_0000;
const FQ_MODULUS: [u64; 6] = Fq::MODULUS.0;

/// `3 * COEFF_B = (12, 12)` for step 0 of G2 Miller doubling (`z == 1`).
const THREE_B: Fq2 = Fq2::new(MontFp!("12"), MontFp!("12"));
/// `9 * COEFF_B = (36, 36)` for step 0 (`z == 1`).
const NINE_B: Fq2 = Fq2::new(MontFp!("36"), MontFp!("36"));
/// `3 * (3 * COEFF_B)^2 = (0, 864)` for step 0 (`z == 1`).
const THREE_E_SQ_Z1: Fq2 = Fq2::new(Fq::ZERO, MontFp!("864"));

pub(crate) type Line014 = (Fq2, Fq2, Fq2);

pub(crate) struct Line01245 {
    d0: Fq2,
    d1: Fq2,
    d2: Fq2,
    d4: Fq2,
    d5: Fq2,
}

#[derive(Clone, Copy)]
struct G2MillerState {
    x: Fq2,
    y: Fq2,
    z: Fq2,
}

#[inline]
fn halve_fq(a: &mut Fq) {
    let limbs = &mut a.0 .0;
    if (limbs[0] & 1) != 0 {
        let mut carry = 0u64;
        for i in 0..6 {
            let (s1, c1) = limbs[i].overflowing_add(FQ_MODULUS[i]);
            let (s2, c2) = s1.overflowing_add(carry);
            limbs[i] = s2;
            carry = u64::from(c1) + u64::from(c2);
        }
    }
    for i in 0..5 {
        limbs[i] = (limbs[i] >> 1) | (limbs[i + 1] << 63);
    }
    limbs[5] >>= 1;
}

#[inline]
fn halve_fq2(a: &mut Fq2) {
    halve_fq(&mut a.c0);
    halve_fq(&mut a.c1);
}

#[inline]
#[expect(
    clippy::op_ref,
    reason = "avoid 48-byte by-value Fq copies across RV64 field asm calls"
)]
fn mul_fq2_by_nr(a: &Fq2) -> Fq2 {
    Fq2::new(&a.c0 - &a.c1, &a.c0 + &a.c1)
}

#[inline]
#[expect(
    clippy::op_ref,
    reason = "avoid 48-byte by-value Fq copies across RV64 field asm calls"
)]
fn mul_fq2_by_nr_in_place(a: &mut Fq2) {
    let c0 = &a.c0 - &a.c1;
    a.c1 += &a.c0;
    a.c0 = c0;
}

/// Computes `3 * COEFF_B * c = 12 * (1 + u) * c` without any `Fq2` multiplication.
#[inline]
fn mul_by_3b_g2(c: &Fq2) -> Fq2 {
    let mut t = c.double();
    t += c;
    let mut e = mul_fq2_by_nr(&t);
    e.double_in_place().double_in_place();
    e
}

impl G2MillerState {
    #[inline]
    fn from_affine(q: &G2Affine) -> Self {
        Self {
            x: q.x,
            y: q.y,
            z: Fq2::ONE,
        }
    }

    /// First doubling step where `self.z == 1`.
    #[expect(
        clippy::op_ref,
        reason = "avoid 96-byte by-value Fq2 copies across RV64 field asm calls"
    )]
    fn double_step_z1(&mut self, p: &G1Affine) -> Line014 {
        let mut a = &self.x * &self.y;
        halve_fq2(&mut a);
        let b = self.y.square();
        let mut g = &b + &NINE_B;
        halve_fq2(&mut g);
        let h = self.y.double();
        let i = &THREE_B - &b;
        let j = self.x.square();

        let b_minus_9b = &b - &NINE_B;
        self.x = &a * &b_minus_9b;
        self.y = g.square();
        self.y -= &THREE_E_SQ_Z1;
        self.z = &b * &h;

        let mut c1 = j.double();
        c1 += &j;
        c1.mul_assign_by_fp(&p.x);
        let mut c2 = h;
        c2.neg_in_place();
        c2.mul_assign_by_fp(&p.y);
        (i, c1, c2)
    }

    #[expect(
        clippy::op_ref,
        reason = "avoid 96-byte by-value Fq2 copies across RV64 field asm calls"
    )]
    fn double_step(&mut self, p: &G1Affine) -> Line014 {
        let mut a = &self.x * &self.y;
        halve_fq2(&mut a);
        let b = self.y.square();
        let c = self.z.square();
        let e = mul_by_3b_g2(&c);
        let mut f = e.double();
        f += &e;
        let mut g = &b + &f;
        halve_fq2(&mut g);
        let mut h = &self.y + &self.z;
        h.square_in_place();
        h -= &b;
        h -= &c;
        let i = &e - &b;
        let j = self.x.square();
        let e_sq = e.square();

        let b_minus_f = &b - &f;
        self.x = &a * &b_minus_f;
        self.y = g.square();
        self.y -= &e_sq;
        let two_e_sq = e_sq.double();
        self.y -= &two_e_sq;
        self.z = &b * &h;

        let mut c1 = j.double();
        c1 += &j;
        c1.mul_assign_by_fp(&p.x);
        let mut c2 = h;
        c2.neg_in_place();
        c2.mul_assign_by_fp(&p.y);
        (i, c1, c2)
    }

    #[expect(
        clippy::op_ref,
        reason = "avoid 96-byte by-value Fq2 copies across RV64 field asm calls"
    )]
    fn add_step(&mut self, q: &G2Affine, p: &G1Affine) -> Line014 {
        let mut theta = &q.y * &self.z;
        theta.neg_in_place();
        theta += &self.y;
        let mut lambda = &q.x * &self.z;
        lambda.neg_in_place();
        lambda += &self.x;
        let c = theta.square();
        let d = lambda.square();
        let e = &lambda * &d;
        let f = &self.z * &c;
        let g = &self.x * &d;
        let mut h = &e + &f;
        let two_g = g.double();
        h -= &two_g;
        self.x = &lambda * &h;
        let g_minus_h = &g - &h;
        let e_y = &e * &self.y;
        self.y = &theta * &g_minus_h;
        self.y -= &e_y;
        self.z *= &e;
        let mut j = &theta * &q.x;
        let lq_y = &lambda * &q.y;
        j -= &lq_y;

        let mut c1 = theta;
        c1.neg_in_place();
        c1.mul_assign_by_fp(&p.x);
        let mut c2 = lambda;
        c2.mul_assign_by_fp(&p.y);
        (j, c1, c2)
    }
}

/// Product of two sparse `014` lines into a `01245` element (6 `Fq2` muls).
#[inline]
pub(crate) fn mul_014_by_014(a: &Line014, b: &Line014) -> Line01245 {
    let (a0, a1, a4) = a;
    let (b0, b1, b4) = b;
    let t0 = a0 * b0;
    let t1 = a1 * b1;
    let t4 = a4 * b4;
    let mut d0 = mul_fq2_by_nr(&t4);
    d0 += &t0;

    let mut d1 = a0 + a1;
    let sb01 = b0 + b1;
    d1 *= &sb01;
    d1 -= &t0;
    d1 -= &t1;

    let mut d4 = a0 + a4;
    let sb04 = b0 + b4;
    d4 *= &sb04;
    d4 -= &t0;
    d4 -= &t4;

    let mut d5 = a1 + a4;
    let sb14 = b1 + b4;
    d5 *= &sb14;
    d5 -= &t1;
    d5 -= &t4;

    Line01245 {
        d0,
        d1,
        d2: t1,
        d4,
        d5,
    }
}

/// Multiplies `Fq6` by `(b0, b1, b2)` directly into `out` without building a temporary `Fq6`.
#[inline]
#[expect(
    clippy::op_ref,
    reason = "avoid 96-byte by-value Fq2 copies across RV64 field asm calls"
)]
fn fq6_mul_by_012_into(out: &mut Fq6, a: &Fq6, b0: &Fq2, b1: &Fq2, b2: &Fq2) {
    #[cfg(target_arch = "riscv64")]
    {
        let out_refs = [
            &mut out.c0.c0.0 .0,
            &mut out.c0.c1.0 .0,
            &mut out.c1.c0.0 .0,
            &mut out.c1.c1.0 .0,
            &mut out.c2.c0.0 .0,
            &mut out.c2.c1.0 .0,
        ];
        let a_refs = [
            &a.c0.c0.0 .0,
            &a.c0.c1.0 .0,
            &a.c1.c0.0 .0,
            &a.c1.c1.0 .0,
            &a.c2.c0.0 .0,
            &a.c2.c1.0 .0,
        ];
        let b_refs = [
            &b0.c0.0 .0,
            &b0.c1.0 .0,
            &b1.c0.0 .0,
            &b1.c1.0 .0,
            &b2.c0.0 .0,
            &b2.c1.0 .0,
        ];
        ark_ff::bls12_381_sw::rv64::fq6_mul(out_refs, a_refs, b_refs);
        return;
    }
    #[cfg(not(target_arch = "riscv64"))]
    {
        let ad = &a.c0 * b0;
        let be = &a.c1 * b1;
        let mut cf = &a.c2 * b2;

        let mut c0 = &a.c1 + &a.c2;
        let s1 = b1 + b2;
        c0 *= &s1;
        c0 -= &be;
        c0 -= &cf;
        mul_fq2_by_nr_in_place(&mut c0);
        c0 += &ad;

        let mut c2 = &a.c0 + &a.c2;
        let s2 = b0 + b2;
        c2 *= &s2;
        c2 -= &ad;
        c2 += &be;
        c2 -= &cf;

        let mut c1 = &a.c0 + &a.c1;
        let s3 = b0 + b1;
        c1 *= &s3;
        c1 -= &ad;
        c1 -= &be;
        mul_fq2_by_nr_in_place(&mut cf);
        c1 += &cf;

        out.c0 = c0;
        out.c1 = c1;
        out.c2 = c2;
    }
}

/// Multiplies `Fq6` by `(0, d4, d5)` in 5 `Fq2` muls.
#[inline]
#[expect(
    clippy::op_ref,
    reason = "avoid 96-byte by-value Fq2 copies across RV64 field asm calls"
)]
fn fq6_mul_by_12(x: &Fq6, d4: &Fq2, d5: &Fq2) -> Fq6 {
    #[cfg(target_arch = "riscv64")]
    {
        let mut out = Fq6::ZERO;
        let out_refs = [
            &mut out.c0.c0.0 .0,
            &mut out.c0.c1.0 .0,
            &mut out.c1.c0.0 .0,
            &mut out.c1.c1.0 .0,
            &mut out.c2.c0.0 .0,
            &mut out.c2.c1.0 .0,
        ];
        let a_refs = [
            &x.c0.c0.0 .0,
            &x.c0.c1.0 .0,
            &x.c1.c0.0 .0,
            &x.c1.c1.0 .0,
            &x.c2.c0.0 .0,
            &x.c2.c1.0 .0,
        ];
        let b12_refs = [&d4.c0.0 .0, &d4.c1.0 .0, &d5.c0.0 .0, &d5.c1.0 .0];
        ark_ff::bls12_381_sw::rv64::fq6_mul_by_12(out_refs, a_refs, b12_refs);
        out
    }
    #[cfg(not(target_arch = "riscv64"))]
    {
        let p1 = &x.c1 * d4;
        let p2 = &x.c2 * d5;
        let mut c0 = &x.c1 + &x.c2;
        let sd = d4 + d5;
        c0 *= &sd;
        c0 -= &p1;
        c0 -= &p2;
        mul_fq2_by_nr_in_place(&mut c0);
        let mut c1 = &x.c0 * d4;
        c1 += &mul_fq2_by_nr(&p2);
        let mut c2 = &x.c0 * d5;
        c2 += &p1;
        Fq6::new(c0, c1, c2)
    }
}

/// Multiplies `Fq6` by `(b0, b1, 0)` directly into `out`.
#[inline]
#[expect(
    clippy::op_ref,
    reason = "avoid 96-byte by-value Fq2 copies across RV64 field asm calls"
)]
fn fq6_mul_by_01_into(out: &mut Fq6, a: &Fq6, b0: &Fq2, b1: &Fq2) {
    #[cfg(target_arch = "riscv64")]
    {
        let out_refs = [
            &mut out.c0.c0.0 .0,
            &mut out.c0.c1.0 .0,
            &mut out.c1.c0.0 .0,
            &mut out.c1.c1.0 .0,
            &mut out.c2.c0.0 .0,
            &mut out.c2.c1.0 .0,
        ];
        let a_refs = [
            &a.c0.c0.0 .0,
            &a.c0.c1.0 .0,
            &a.c1.c0.0 .0,
            &a.c1.c1.0 .0,
            &a.c2.c0.0 .0,
            &a.c2.c1.0 .0,
        ];
        let b01_refs = [&b0.c0.0 .0, &b0.c1.0 .0, &b1.c0.0 .0, &b1.c1.0 .0];
        ark_ff::bls12_381_sw::rv64::fq6_mul_by_01(out_refs, a_refs, b01_refs);
        return;
    }
    #[cfg(not(target_arch = "riscv64"))]
    {
        let ad = &a.c0 * b0;
        let be = &a.c1 * b1;
        let p21 = &a.c2 * b1;
        let p20 = &a.c2 * b0;
        let mut c0 = mul_fq2_by_nr(&p21);
        c0 += &ad;
        let mut c1 = &a.c0 + &a.c1;
        let sb = b0 + b1;
        c1 *= &sb;
        c1 -= &ad;
        c1 -= &be;
        let c2 = &p20 + &be;
        out.c0 = c0;
        out.c1 = c1;
        out.c2 = c2;
    }
}

/// Karatsuba `Fq12` multiplication backed by lazy-reduced `Fq6` multiplication.
#[inline]
#[expect(
    clippy::op_ref,
    reason = "avoid 96-288 byte by-value Fq2/Fq6 copies across RV64 field asm calls"
)]
pub(crate) fn fq12_mul(a: &Fq12, b: &Fq12) -> Fq12 {
    let mut aa = Fq6::ZERO;
    let mut bb = Fq6::ZERO;
    let mut cc = Fq6::ZERO;
    fq6_mul_by_012_into(&mut aa, &a.c0, &b.c0.c0, &b.c0.c1, &b.c0.c2);
    fq6_mul_by_012_into(&mut bb, &a.c1, &b.c1.c0, &b.c1.c1, &b.c1.c2);
    let sa = &a.c0 + &a.c1;
    let sb = &b.c0 + &b.c1;
    fq6_mul_by_012_into(&mut cc, &sa, &sb.c0, &sb.c1, &sb.c2);
    cc -= &aa;
    cc -= &bb;
    let mut c0_c0 = mul_fq2_by_nr(&bb.c2);
    c0_c0 += &aa.c0;
    let c0_c1 = &bb.c0 + &aa.c1;
    let c0_c2 = &bb.c1 + &aa.c2;
    Fq12::new(Fq6::new(c0_c0, c0_c1, c0_c2), cc)
}

/// Sparse `Fq12` multiplication by `(c0, c1, 0, 0, c4, 0)` backed by lazy `Fq6` mul_by_01.
#[inline]
#[expect(
    clippy::op_ref,
    reason = "avoid 96-288 byte by-value Fq2/Fq6 copies across RV64 field asm calls"
)]
fn fq12_mul_by_014(f: &mut Fq12, c0: &Fq2, c1: &Fq2, c4: &Fq2) {
    let mut aa = Fq6::ZERO;
    fq6_mul_by_01_into(&mut aa, &f.c0, c0, c1);
    let bb = Fq6::new(
        mul_fq2_by_nr(&(&f.c1.c2 * c4)),
        &f.c1.c0 * c4,
        &f.c1.c1 * c4,
    );
    let s0 = &f.c0 + &f.c1;
    let c14 = c1 + c4;
    fq6_mul_by_01_into(&mut f.c1, &s0, c0, &c14);
    f.c1 -= &aa;
    f.c1 -= &bb;
    f.c0.c0 = mul_fq2_by_nr(&bb.c2);
    f.c0.c0 += &aa.c0;
    f.c0.c1 = &bb.c0 + &aa.c1;
    f.c0.c2 = &bb.c1 + &aa.c2;
}

/// Complex squaring in `Fq12` without intermediate `Fq6` copies.
#[inline]
#[expect(
    clippy::op_ref,
    reason = "avoid 96-288 byte by-value Fq2/Fq6 copies across RV64 field asm calls"
)]
pub(crate) fn fq12_square_in_place(f: &mut Fq12) {
    let mut ab = Fq6::ZERO;
    fq6_mul_by_012_into(&mut ab, &f.c0, &f.c1.c0, &f.c1.c1, &f.c1.c2);
    let s0 = &f.c0 + &f.c1;
    let mut s1_c0 = mul_fq2_by_nr(&f.c1.c2);
    s1_c0 += &f.c0.c0;
    let s1_c1 = &f.c0.c1 + &f.c1.c0;
    let s1_c2 = &f.c0.c2 + &f.c1.c1;
    fq6_mul_by_012_into(&mut f.c0, &s0, &s1_c0, &s1_c1, &s1_c2);
    f.c0 -= &ab;
    f.c0.c0 -= &mul_fq2_by_nr(&ab.c2);
    f.c0.c1 -= &ab.c0;
    f.c0.c2 -= &ab.c1;
    f.c1.c0 = ab.c0.double();
    f.c1.c1 = ab.c1.double();
    f.c1.c2 = ab.c2.double();
}

/// Multiplies `f` by a `01245` element in 17 `Fq2` muls (23 `Fq2` muls total for
/// two lines, saving 3 `Fq2` muls per pair vs two `mul_by_014` calls).
#[inline]
#[expect(
    clippy::op_ref,
    reason = "avoid 96-288 byte by-value Fq2/Fq6 copies across RV64 field asm calls"
)]
pub(crate) fn mul_by_01245(f: &mut Fq12, d: &Line01245) {
    let mut aa = Fq6::ZERO;
    fq6_mul_by_012_into(&mut aa, &f.c0, &d.d0, &d.d1, &d.d2);
    let bb = fq6_mul_by_12(&f.c1, &d.d4, &d.d5);
    let s0 = &f.c0 + &f.c1;
    let d14 = &d.d1 + &d.d4;
    let d25 = &d.d2 + &d.d5;
    fq6_mul_by_012_into(&mut f.c1, &s0, &d.d0, &d14, &d25);
    f.c1 -= &aa;
    f.c1 -= &bb;
    f.c0.c0 = mul_fq2_by_nr(&bb.c2);
    f.c0.c0 += &aa.c0;
    f.c0.c1 = &bb.c0 + &aa.c1;
    f.c0.c2 = &bb.c1 + &aa.c2;
}

#[inline]
pub(crate) fn push_line(f: &mut Option<Fq12>, pending: &mut Option<Line014>, line: Line014) {
    if let Some(prev) = pending.take() {
        let prod = mul_014_by_014(&prev, &line);
        if let Some(acc) = f.as_mut() {
            mul_by_01245(acc, &prod);
        } else {
            *f = Some(Fq12::new(
                Fq6::new(prod.d0, prod.d1, prod.d2),
                Fq6::new(Fq2::ZERO, prod.d4, prod.d5),
            ));
        }
    } else {
        *pending = Some(line);
    }
}

#[inline]
pub(crate) fn flush_line(f: &mut Option<Fq12>, pending: &mut Option<Line014>) {
    if let Some((c0, c1, c4)) = pending.take() {
        if let Some(acc) = f.as_mut() {
            fq12_mul_by_014(acc, &c0, &c1, &c4);
        } else {
            *f = Some(Fq12::new(
                Fq6::new(c0, c1, Fq2::ZERO),
                Fq6::new(Fq2::ZERO, c4, Fq2::ZERO),
            ));
        }
    }
}

/// Single-pass on-the-fly multi-Miller loop for BLS12-381.
pub(crate) fn multi_miller_loop(pairs: &[(G1Affine, G2Affine)]) -> Fq12 {
    if pairs.is_empty() {
        return Fq12::ONE;
    }
    let mut r_states: Vec<G2MillerState> = pairs
        .iter()
        .map(|(_, q)| G2MillerState::from_affine(q))
        .collect();

    let mut f: Option<Fq12> = None;
    let mut pending: Option<Line014> = None;

    // Bit 62 of |x| = 0xd201_0000_0001_0000 is 1; f starts at 1 so skip squaring.
    for (r, (p, q)) in r_states.iter_mut().zip(pairs.iter()) {
        let l_dbl = r.double_step_z1(p);
        push_line(&mut f, &mut pending, l_dbl);
        let l_add = r.add_step(q, p);
        push_line(&mut f, &mut pending, l_add);
    }
    flush_line(&mut f, &mut pending);

    for bit in (0..62).rev() {
        if let Some(acc) = f.as_mut() {
            fq12_square_in_place(acc);
        }
        let bit_set = ((ABS_X >> bit) & 1) != 0;
        for (r, (p, q)) in r_states.iter_mut().zip(pairs.iter()) {
            let l_dbl = r.double_step(p);
            push_line(&mut f, &mut pending, l_dbl);
            if bit_set {
                let l_add = r.add_step(q, p);
                push_line(&mut f, &mut pending, l_add);
            }
        }
        flush_line(&mut f, &mut pending);
    }

    let mut out = f.unwrap_or(Fq12::ONE);
    out.conjugate_in_place();
    out
}

/// Karabina compressed cyclotomic squaring (ePrint 2010/542 §3.2) for `n`
/// consecutive squarings using 6 `Fq2::square` (12 `Fq` muls) per squaring
/// plus one `Fq2` quotient (`fq2_div`) on decompression. Falls back to
/// Granger-Scott if decompression encounters the degenerate `g2 == g3 == 0`
/// subspace.
#[expect(
    clippy::op_ref,
    reason = "avoid 96-byte by-value Fq2 copies across RV64 field asm calls"
)]
fn karabina_square_n(x: &mut Fq12, n: usize) {
    let mut g2 = x.c1.c0;
    let mut g3 = x.c0.c2;
    let mut g4 = x.c0.c1;
    let mut g5 = x.c1.c2;

    for _ in 0..n {
        let s2 = g2.square();
        let s3 = g3.square();
        let mut t2 = mul_fq2_by_nr(&s3);
        t2 += &s2;
        let mut t3 = &g2 + &g3;
        t3.square_in_place();
        t3 -= &s2;
        t3 -= &s3;

        let s4 = g4.square();
        let s5 = g5.square();
        let mut t4 = mul_fq2_by_nr(&s5);
        t4 += &s4;
        let mut t5 = &g4 + &g5;
        t5.square_in_place();
        t5 -= &s4;
        t5 -= &s5;

        mul_fq2_by_nr_in_place(&mut t5);
        g2 += &t5;
        g2.double_in_place();
        g2 += &t5;

        g3.neg_in_place();
        g3 += &t4;
        g3.double_in_place();
        g3 += &t4;

        g4.neg_in_place();
        g4 += &t2;
        g4.double_in_place();
        g4 += &t2;

        g5 += &t3;
        g5.double_in_place();
        g5 += &t3;
    }

    let g1 = if !g2.is_zero() {
        let g4_sq = g4.square();
        let g5_sq = g5.square();
        let mut num = mul_fq2_by_nr(&g5_sq);
        num += &g4_sq;
        let two_g4_sq = g4_sq.double();
        num += &two_g4_sq;
        let two_g3 = g3.double();
        num -= &two_g3;
        let mut den = g2;
        den.double_in_place().double_in_place();
        let Some(g1) = fq2_div(&num, &den) else {
            for _ in 0..n {
                x.cyclotomic_square_in_place();
            }
            return;
        };
        g1
    } else if !g3.is_zero() {
        let mut num = &g4 * &g5;
        num.double_in_place();
        let Some(g1) = fq2_div(&num, &g3) else {
            for _ in 0..n {
                x.cyclotomic_square_in_place();
            }
            return;
        };
        g1
    } else {
        for _ in 0..n {
            x.cyclotomic_square_in_place();
        }
        return;
    };

    let g3_g4 = &g3 * &g4;
    let mut t = g1.square();
    t.double_in_place();
    let g2_g5 = &g2 * &g5;
    t += &g2_g5;
    t -= &g3_g4;
    let two_g3_g4 = g3_g4.double();
    t -= &two_g3_g4;
    mul_fq2_by_nr_in_place(&mut t);
    t.c0 += &Fq::ONE;

    x.c0.c0 = t;
    x.c0.c1 = g4;
    x.c0.c2 = g3;
    x.c1.c0 = g2;
    x.c1.c1 = g1;
    x.c1.c2 = g5;
}

/// Computes `f^|x|` in the cyclotomic subgroup for `|x| = 0xd201_0000_0001_0000`
/// using Karabina compressed squaring.
pub(crate) fn exp_by_abs_x(f: &Fq12) -> Fq12 {
    let mut acc = *f;
    acc.cyclotomic_square_in_place();
    acc = fq12_mul(&acc, f);
    for _ in 0..2 {
        acc.cyclotomic_square_in_place();
    }
    acc = fq12_mul(&acc, f);
    for _ in 0..3 {
        acc.cyclotomic_square_in_place();
    }
    acc = fq12_mul(&acc, f);
    karabina_square_n(&mut acc, 9);
    acc = fq12_mul(&acc, f);
    karabina_square_n(&mut acc, 32);
    acc = fq12_mul(&acc, f);
    karabina_square_n(&mut acc, 16);
    acc
}

/// Computes `f^x = conj(f^|x|)` in the cyclotomic subgroup for
/// `|x| = 0xd201_0000_0001_0000`.
#[cfg(not(target_arch = "riscv64"))]
fn exp_by_x(f: &Fq12) -> Fq12 {
    let mut acc = exp_by_abs_x(f);
    acc.conjugate_in_place();
    acc
}

/// BLS12-381 final exponentiation (ePrint 2020/875) with Karabina compressed
/// cyclotomic squaring.
#[cfg(not(target_arch = "riscv64"))]
pub(crate) fn final_exponentiation(f: Fq12) -> Option<Fq12> {
    let mut f1 = f;
    f1.conjugate_in_place();
    let f2 = f.inverse()?;
    let mut r = f1 * f2;
    let f2 = r;
    r.frobenius_map_in_place(2);
    r *= f2;

    let y0 = r.cyclotomic_square();
    let mut y1 = exp_by_x(&r);
    let mut y2 = r;
    y2.conjugate_in_place();
    y1 *= y2;
    y2 = exp_by_x(&y1);
    y1.conjugate_in_place();
    y1 *= y2;
    y2 = exp_by_x(&y1);
    y1.frobenius_map_in_place(1);
    y1 *= y2;
    r *= y0;
    let y0 = exp_by_x(&y1);
    y2 = exp_by_x(&y0);
    let mut y0 = y1;
    y0.frobenius_map_in_place(2);
    y1.conjugate_in_place();
    y1 *= y2;
    y1 *= y0;
    r *= y1;
    Some(r)
}

pub(crate) fn pairing_check(pairs: &[(G1Point, G2Point)]) -> Result<bool, PrecompileHalt> {
    if pairs.is_empty() {
        return Ok(true);
    }

    let mut parsed = Vec::with_capacity(pairs.len());
    for ((g1_x, g1_y), (g2_x0, g2_x1, g2_y0, g2_y1)) in pairs {
        let g1_zero = is_zero_48(g1_x) && is_zero_48(g1_y);
        let g2_zero =
            is_zero_48(g2_x0) && is_zero_48(g2_x1) && is_zero_48(g2_y0) && is_zero_48(g2_y1);

        if g1_zero || g2_zero {
            if !g1_zero {
                let _ = read_g1(g1_x, g1_y)?;
            }
            if !g2_zero {
                let _ = read_g2(g2_x0, g2_x1, g2_y0, g2_y1)?;
            }
            continue;
        }

        let p = read_g1(g1_x, g1_y)?;
        let q = read_g2(g2_x0, g2_x1, g2_y0, g2_y1)?;
        parsed.push((p, q));
    }

    if parsed.is_empty() {
        return Ok(true);
    }

    let f = multi_miller_loop(&parsed);
    Ok(check_pairing_0x0f(&f))
}
