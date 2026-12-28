#[cfg(target_arch = "riscv64")]
use alloc::vec;
#[cfg(target_arch = "riscv64")]
use alloc::vec::Vec;

use ark_bls12_381::{Fq, Fq2, G1Affine, G1Projective, G2Affine, G2Projective};
use ark_ec::{AffineRepr, CurveGroup};
use ark_ff::{AdditiveGroup, Field, Zero};
use revm_precompile::{
    bls12_381::{G1PointScalar, G2PointScalar},
    PrecompileHalt,
};

use super::codec::{encode_g1, encode_g2, read_g1, read_g2, read_scalar_mod_r};
use super::subgroup::{
    g1_double_in_place, g2_double_in_place, neg_phi_g1_affine, neg_psi3_g2_affine,
    neg_psi_g2_affine, psi2_g2_affine,
};

const ABS_X: u64 = 0xd201_0000_0001_0000;
const WNAF_TABLE: usize = 4; // odd multiples [1, 3, 5, 7]
const G1_DIGITS: usize = 129;
const G2_DIGITS: usize = 65;

/// Divides a 256-bit little-endian integer by `d`, returning `(quotient, remainder)`.
#[inline]
fn divmod_u256_by_u64(k: [u64; 4], d: u64) -> ([u64; 4], u64) {
    let d128 = u128::from(d);
    let mut q = [0u64; 4];
    let mut rem = 0u128;
    for i in (0..4).rev() {
        let num = (rem << 64) | u128::from(k[i]);
        q[i] = (num / d128) as u64;
        rem = num % d128;
    }
    (q, rem as u64)
}

/// Decomposes `k < r` as `k = rem + q * |x|^2` with `0 <= rem, q < |x|^2 < 2^128`.
/// Since `phi(P) = [-|x|^2]P`, `[k]P = [rem]P + [q](-phi(P))`.
#[inline]
pub(crate) fn decompose_g1_glv(k: [u64; 4]) -> (u128, u128) {
    let (q1, r0) = divmod_u256_by_u64(k, ABS_X);
    let (q2, r1) = divmod_u256_by_u64(q1, ABS_X);
    let rem = u128::from(r1) * u128::from(ABS_X) + u128::from(r0);
    let q = u128::from(q2[0]) | (u128::from(q2[1]) << 64);
    (rem, q)
}

/// Decomposes `k < r` in base `|x|` as `k = c0 + c1*|x| + c2*|x|^2 + c3*|x|^3`
/// with `0 <= c_i < |x| < 2^64`.
/// Since `psi(Q) = [-|x|]Q`, `[k]Q = c0*Q + c1*(-psi(Q)) + c2*(psi^2(Q)) + c3*(-psi^3(Q))`.
#[inline]
pub(crate) fn decompose_g2_gls(k: [u64; 4]) -> [u64; 4] {
    let (q1, c0) = divmod_u256_by_u64(k, ABS_X);
    let (q2, c1) = divmod_u256_by_u64(q1, ABS_X);
    let (q3, c2) = divmod_u256_by_u64(q2, ABS_X);
    [c0, c1, c2, q3[0]]
}

/// Width-4 signed NAF of `k < 2^128 - 2^126`, digits in `{-7, -5, -3, -1, 0, 1, 3, 5, 7}`.
fn wnaf4_u128(mut k: u128) -> [i8; G1_DIGITS] {
    let mut out = [0i8; G1_DIGITS];
    let mut i = 0;
    while k > 0 {
        if (k & 1) != 0 {
            let mut d = (k & 0xf) as i8;
            if d >= 8 {
                d -= 16;
                k = (k >> 4) + 1;
            } else {
                k >>= 4;
            }
            out[i] = d;
            i += 4;
        } else {
            k >>= 1;
            i += 1;
        }
    }
    out
}

/// Width-4 signed NAF of `k < 2^64 - 2^61`, digits in `{-7, -5, -3, -1, 0, 1, 3, 5, 7}`.
fn wnaf4_u64(mut k: u64) -> [i8; G2_DIGITS] {
    let mut out = [0i8; G2_DIGITS];
    let mut i = 0;
    while k > 0 {
        if (k & 1) != 0 {
            let mut d = (k & 0xf) as i8;
            if d >= 8 {
                d -= 16;
                k = (k >> 4) + 1;
            } else {
                k >>= 4;
            }
            out[i] = d;
            i += 4;
        } else {
            k >>= 1;
            i += 1;
        }
    }
    out
}

/// Normalizes a slice of projective G1 points in one Montgomery batch inversion.
pub(crate) fn batch_normalize_g1(pts: &[G1Projective]) -> Vec<G1Affine> {
    let n = pts.len();
    let mut prods = Vec::with_capacity(n);
    let mut acc = Fq::ONE;
    for p in pts {
        prods.push(acc);
        if !p.z.is_zero() {
            acc *= p.z;
        }
    }
    let mut inv = acc.inverse().unwrap_or(Fq::ZERO);
    let mut out = vec![G1Affine::zero(); n];
    for i in (0..n).rev() {
        let p = &pts[i];
        if !p.z.is_zero() {
            let z_inv = inv * prods[i];
            inv *= p.z;
            let z2 = z_inv.square();
            out[i] = G1Affine::new_unchecked(p.x * z2, p.y * z2 * z_inv);
        }
    }
    out
}

/// Normalizes a slice of projective G2 points in one Montgomery batch inversion.
fn batch_normalize_g2(pts: &[G2Projective]) -> Vec<G2Affine> {
    let n = pts.len();
    let mut prods = Vec::with_capacity(n);
    let mut acc = Fq2::ONE;
    for p in pts {
        prods.push(acc);
        if !p.z.is_zero() {
            acc *= p.z;
        }
    }
    let mut inv = acc.inverse().unwrap_or(Fq2::ZERO);
    let mut out = vec![G2Affine::zero(); n];
    for i in (0..n).rev() {
        let p = &pts[i];
        if !p.z.is_zero() {
            let z_inv = inv * prods[i];
            inv *= p.z;
            let z2 = z_inv.square();
            out[i] = G2Affine::new_unchecked(p.x * z2, p.y * z2 * z_inv);
        }
    }
    out
}

/// Multi-stream 2-way GLV wNAF-4 for G1 (`1 <= k <= 64`).
fn g1_msm_wnaf(points: &[G1Affine], scalars: &[[u64; 4]]) -> G1Projective {
    let k = points.len();
    let mut proj_odd = Vec::with_capacity(3 * k);
    for p in points {
        let mut p2 = p.into_group();
        g1_double_in_place(&mut p2);
        let p3 = p2 + p;
        let mut p5 = p3;
        p5 += &p2;
        let mut p7 = p5;
        p7 += &p2;
        proj_odd.push(p3);
        proj_odd.push(p5);
        proj_odd.push(p7);
    }
    let aff_odd = batch_normalize_g1(&proj_odd);

    let mut tables: Vec<[G1Affine; WNAF_TABLE]> = Vec::with_capacity(2 * k);
    let mut digits: Vec<[i8; G1_DIGITS]> = Vec::with_capacity(2 * k);
    let mut top_bit = 0usize;

    for i in 0..k {
        let (k0, k1) = decompose_g1_glv(scalars[i]);
        let base = [
            points[i],
            aff_odd[3 * i],
            aff_odd[3 * i + 1],
            aff_odd[3 * i + 2],
        ];
        if k0 != 0 {
            let d0 = wnaf4_u128(k0);
            for b in (top_bit..G1_DIGITS).rev() {
                if d0[b] != 0 {
                    top_bit = b + 1;
                    break;
                }
            }
            tables.push(base);
            digits.push(d0);
        }
        if k1 != 0 {
            let d1 = wnaf4_u128(k1);
            for b in (top_bit..G1_DIGITS).rev() {
                if d1[b] != 0 {
                    top_bit = b + 1;
                    break;
                }
            }
            tables.push(base.map(|pt| neg_phi_g1_affine(&pt)));
            digits.push(d1);
        }
    }

    let mut acc = G1Projective::zero();
    for bit in (0..top_bit).rev() {
        if !acc.is_zero() {
            g1_double_in_place(&mut acc);
        }
        for s in 0..tables.len() {
            let d = digits[s][bit];
            if d != 0 {
                let idx = (d.unsigned_abs() >> 1) as usize;
                let pt = &tables[s][idx];
                if acc.is_zero() {
                    acc = G1Projective::new_unchecked(
                        pt.x,
                        if d > 0 { pt.y } else { -pt.y },
                        Fq::ONE,
                    );
                } else if d > 0 {
                    acc += pt;
                } else {
                    acc -= pt;
                }
            }
        }
    }
    acc
}

/// Multi-stream 4-way GLS wNAF-4 for G2 (`1 <= k <= 32`).
fn g2_msm_wnaf(points: &[G2Affine], scalars: &[[u64; 4]]) -> G2Projective {
    let k = points.len();
    let mut proj_odd = Vec::with_capacity(3 * k);
    for p in points {
        let mut p2 = p.into_group();
        g2_double_in_place(&mut p2);
        let p3 = p2 + p;
        let mut p5 = p3;
        p5 += &p2;
        let mut p7 = p5;
        p7 += &p2;
        proj_odd.push(p3);
        proj_odd.push(p5);
        proj_odd.push(p7);
    }
    let aff_odd = batch_normalize_g2(&proj_odd);

    let mut tables: Vec<[G2Affine; WNAF_TABLE]> = Vec::with_capacity(4 * k);
    let mut digits: Vec<[i8; G2_DIGITS]> = Vec::with_capacity(4 * k);
    let mut top_bit = 0usize;

    for i in 0..k {
        let cs = decompose_g2_gls(scalars[i]);
        let base = [
            points[i],
            aff_odd[3 * i],
            aff_odd[3 * i + 1],
            aff_odd[3 * i + 2],
        ];
        for (lane, &c) in cs.iter().enumerate() {
            if c == 0 {
                continue;
            }
            let d = wnaf4_u64(c);
            for b in (top_bit..G2_DIGITS).rev() {
                if d[b] != 0 {
                    top_bit = b + 1;
                    break;
                }
            }
            let tbl = match lane {
                0 => base,
                1 => base.map(|pt| neg_psi_g2_affine(&pt)),
                2 => base.map(|pt| psi2_g2_affine(&pt)),
                _ => base.map(|pt| neg_psi3_g2_affine(&pt)),
            };
            tables.push(tbl);
            digits.push(d);
        }
    }

    let mut acc = G2Projective::zero();
    for bit in (0..top_bit).rev() {
        if !acc.is_zero() {
            g2_double_in_place(&mut acc);
        }
        for s in 0..tables.len() {
            let d = digits[s][bit];
            if d != 0 {
                let idx = (d.unsigned_abs() >> 1) as usize;
                let pt = &tables[s][idx];
                if acc.is_zero() {
                    acc = G2Projective::new_unchecked(
                        pt.x,
                        if d > 0 { pt.y } else { -pt.y },
                        Fq2::ONE,
                    );
                } else if d > 0 {
                    acc += pt;
                } else {
                    acc -= pt;
                }
            }
        }
    }
    acc
}

#[inline]
fn add_signed_g1(bucket: &mut G1Projective, p: &G1Affine, neg: bool) {
    if bucket.is_zero() {
        bucket.x = p.x;
        bucket.y = if neg { -p.y } else { p.y };
        bucket.z = Fq::ONE;
    } else if neg {
        *bucket -= p;
    } else {
        *bucket += p;
    }
}

#[inline]
fn add_signed_g2(bucket: &mut G2Projective, p: &G2Affine, neg: bool) {
    if bucket.is_zero() {
        bucket.x = p.x;
        bucket.y = if neg { -p.y } else { p.y };
        bucket.z = Fq2::ONE;
    } else if neg {
        *bucket -= p;
    } else {
        *bucket += p;
    }
}

/// Signed-digit GLV Pippenger for G1 (`k > 64`).
fn g1_msm_pippenger(points: &[G1Affine], scalars: &[[u64; 4]]) -> G1Projective {
    let k = points.len();
    let c: usize = if k <= 192 {
        6
    } else if k <= 512 {
        7
    } else {
        8
    };
    let half = 1u128 << (c - 1);
    let mask = (1u128 << c) - 1;
    let num_buckets = 1usize << (c - 1);

    let mut terms: Vec<(G1Affine, u128)> = Vec::with_capacity(2 * k);
    for i in 0..k {
        let (k0, k1) = decompose_g1_glv(scalars[i]);
        if k0 != 0 {
            terms.push((points[i], k0));
        }
        if k1 != 0 {
            terms.push((neg_phi_g1_affine(&points[i]), k1));
        }
    }

    let mut buckets = vec![G1Projective::zero(); num_buckets];
    let mut window_sums: Vec<G1Projective> = Vec::with_capacity(128 / c + 2);

    loop {
        let mut any_left = false;
        let mut any_hit = false;
        for (pt, sc) in &mut terms {
            if *sc == 0 {
                continue;
            }
            let raw = *sc & mask;
            *sc >>= c;
            if raw > half {
                *sc += 1;
                let idx = ((1u128 << c) - raw - 1) as usize;
                add_signed_g1(&mut buckets[idx], pt, true);
                any_hit = true;
            } else if raw > 0 {
                let idx = (raw - 1) as usize;
                add_signed_g1(&mut buckets[idx], pt, false);
                any_hit = true;
            }
            if *sc != 0 {
                any_left = true;
            }
        }

        if any_hit {
            let mut running = G1Projective::zero();
            let mut sum = G1Projective::zero();
            for bucket in buckets.iter_mut().rev() {
                if !bucket.is_zero() {
                    if running.is_zero() {
                        running = *bucket;
                    } else {
                        running += &*bucket;
                    }
                    bucket.z = Fq::ZERO;
                }
                if !running.is_zero() {
                    if sum.is_zero() {
                        sum = running;
                    } else {
                        sum += &running;
                    }
                }
            }
            window_sums.push(sum);
        } else {
            window_sums.push(G1Projective::zero());
        }

        if !any_left {
            break;
        }
    }

    let mut acc = G1Projective::zero();
    for w_sum in window_sums.iter().rev() {
        if !acc.is_zero() {
            for _ in 0..c {
                g1_double_in_place(&mut acc);
            }
        }
        if !w_sum.is_zero() {
            if acc.is_zero() {
                acc = *w_sum;
            } else {
                acc += w_sum;
            }
        }
    }
    acc
}

/// Signed-digit GLS Pippenger for G2 (`k > 32`).
fn g2_msm_pippenger(points: &[G2Affine], scalars: &[[u64; 4]]) -> G2Projective {
    let k = points.len();
    let c: usize = if k <= 160 {
        6
    } else if k <= 512 {
        7
    } else {
        8
    };
    let half = 1u64 << (c - 1);
    let mask = (1u64 << c) - 1;
    let num_buckets = 1usize << (c - 1);

    let mut terms: Vec<(G2Affine, u64)> = Vec::with_capacity(4 * k);
    for i in 0..k {
        let cs = decompose_g2_gls(scalars[i]);
        if cs[0] != 0 {
            terms.push((points[i], cs[0]));
        }
        if cs[1] != 0 {
            terms.push((neg_psi_g2_affine(&points[i]), cs[1]));
        }
        if cs[2] != 0 {
            terms.push((psi2_g2_affine(&points[i]), cs[2]));
        }
        if cs[3] != 0 {
            terms.push((neg_psi3_g2_affine(&points[i]), cs[3]));
        }
    }

    let mut buckets = vec![G2Projective::zero(); num_buckets];
    let mut window_sums: Vec<G2Projective> = Vec::with_capacity(64 / c + 2);

    loop {
        let mut any_left = false;
        let mut any_hit = false;
        for (pt, sc) in &mut terms {
            if *sc == 0 {
                continue;
            }
            let raw = *sc & mask;
            *sc >>= c;
            if raw > half {
                *sc += 1;
                let idx = ((1u64 << c) - raw - 1) as usize;
                add_signed_g2(&mut buckets[idx], pt, true);
                any_hit = true;
            } else if raw > 0 {
                let idx = (raw - 1) as usize;
                add_signed_g2(&mut buckets[idx], pt, false);
                any_hit = true;
            }
            if *sc != 0 {
                any_left = true;
            }
        }

        if any_hit {
            let mut running = G2Projective::zero();
            let mut sum = G2Projective::zero();
            for bucket in buckets.iter_mut().rev() {
                if !bucket.is_zero() {
                    if running.is_zero() {
                        running = *bucket;
                    } else {
                        running += &*bucket;
                    }
                    bucket.z = Fq2::ZERO;
                }
                if !running.is_zero() {
                    if sum.is_zero() {
                        sum = running;
                    } else {
                        sum += &running;
                    }
                }
            }
            window_sums.push(sum);
        } else {
            window_sums.push(G2Projective::zero());
        }

        if !any_left {
            break;
        }
    }

    let mut acc = G2Projective::zero();
    for w_sum in window_sums.iter().rev() {
        if !acc.is_zero() {
            for _ in 0..c {
                g2_double_in_place(&mut acc);
            }
        }
        if !w_sum.is_zero() {
            if acc.is_zero() {
                acc = *w_sum;
            } else {
                acc += w_sum;
            }
        }
    }
    acc
}

pub(crate) fn g1_msm(
    pairs: &mut dyn Iterator<Item = Result<G1PointScalar, PrecompileHalt>>,
) -> Result<[u8; 96], PrecompileHalt> {
    let (lower, _) = pairs.size_hint();
    let mut points = Vec::with_capacity(lower);
    let mut scalars = Vec::with_capacity(lower);

    for pair in pairs {
        let ((x, y), scalar_bytes) = pair?;
        // EIP-2537: validate point (canonical, on-curve, subgroup) before skipping zero scalar.
        let point = read_g1(&x, &y)?;
        if point.infinity {
            continue;
        }
        let scalar = read_scalar_mod_r(&scalar_bytes);
        if (scalar[0] | scalar[1] | scalar[2] | scalar[3]) == 0 {
            continue;
        }
        points.push(point);
        scalars.push(scalar);
    }

    if points.is_empty() {
        return Ok([0u8; 96]);
    }

    let acc = if points.len() <= 64 {
        g1_msm_wnaf(&points, &scalars)
    } else {
        g1_msm_pippenger(&points, &scalars)
    };
    Ok(encode_g1(&acc.into_affine()))
}

pub(crate) fn g2_msm(
    pairs: &mut dyn Iterator<Item = Result<G2PointScalar, PrecompileHalt>>,
) -> Result<[u8; 192], PrecompileHalt> {
    let (lower, _) = pairs.size_hint();
    let mut points = Vec::with_capacity(lower);
    let mut scalars = Vec::with_capacity(lower);

    for pair in pairs {
        let ((x0, x1, y0, y1), scalar_bytes) = pair?;
        // EIP-2537: validate point (canonical, on-curve, subgroup) before skipping zero scalar.
        let point = read_g2(&x0, &x1, &y0, &y1)?;
        if point.infinity {
            continue;
        }
        let scalar = read_scalar_mod_r(&scalar_bytes);
        if (scalar[0] | scalar[1] | scalar[2] | scalar[3]) == 0 {
            continue;
        }
        points.push(point);
        scalars.push(scalar);
    }

    if points.is_empty() {
        return Ok([0u8; 192]);
    }

    let acc = if points.len() <= 32 {
        g2_msm_wnaf(&points, &scalars)
    } else {
        g2_msm_pippenger(&points, &scalars)
    };
    Ok(encode_g2(&acc.into_affine()))
}
