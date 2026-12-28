//! Batched secp256k1 ECDSA verification over affine points.
//!
//! Each item asserts `Q_i = r_i⁻¹·(s_i·R_i − z_i·G)` where `R_i` is the unique
//! curve point with `R_i.x = r_i + (v_i >> 1)·N < P` and `R_i.y mod 2 = v_i & 1`.
//! Dividing by `s_i ∈ [1, N)` rewrites the check as
//! `R_i − (r_i·s_i⁻¹)·Q_i − (z_i·s_i⁻¹)·G = ∞`, so a 128-bit Fiat-Shamir
//! challenge `λ_i ∈ [0, 2^128)` weights `R_i` directly (one MSM term instead
//! of two GLV halves) while only deduplicated keys `Q_j` and `G` are GLV-split.

use crate::arithmetic::{add4, add_mod, add_p, lt_n, lt_p};
use crate::curve::{Affine, Ctx, BETA, G_LAMBDA_X, G_ODD};
use crate::{Backend, Modulus, N, U256, ZERO};
use alloc::vec;
use alloc::vec::Vec;
use core::mem::MaybeUninit;

/// One signature recovery claim verified by [`verify_batch`].
#[derive(Clone, Copy, Debug)]
pub struct BatchItem {
    /// The message hash as a big-endian integer; may exceed `N`.
    pub z: U256,
    pub r: U256,
    pub s: U256,
    /// Recovery id `v ∈ [0, 3]`: bit 0 is `R.y`'s parity, bit 1 selects `R.x = r + N`.
    pub v: u8,
    /// Hinted ordinate `R.y` for the nonce point `R`, checked on-curve with parity `v & 1`.
    pub r_y: U256,
    /// Claimed uncompressed public key `(Q.x, Q.y)`, or `None` to verify `s·R − z·G = ∞`.
    /// Callers checking transaction signatures must always pass `Some`.
    pub key: Option<[U256; 2]>,
}

/// A [`BatchItem`] whose scalar bounds, hinted `R`, and optional `Q` have been
/// validated on secp256k1. Private fields force construction through [`Self::new`].
#[derive(Clone, Copy, Debug)]
pub struct VerifiedBatchItem {
    z: U256,
    r: U256,
    s: U256,
    nonce: Affine,
    key: Option<Affine>,
}

impl VerifiedBatchItem {
    /// Validates scalar bounds, hinted `R_y` parity and curve membership, and
    /// optional `Q` curve membership.
    pub fn new<B: Backend>(backend: &mut B, item: &BatchItem) -> Option<Self> {
        let mut f = Ctx { backend };
        let x = check_recovery_range(&item.r, &item.s, item.v)?;
        let nonce = lift_nonce(&mut f, x, item.v, &item.r_y)?;
        let key = match item.key {
            Some(ref coords) => Some(parse_key(&mut f, coords)?),
            None => None,
        };
        Some(Self {
            z: item.z,
            r: item.r,
            s: item.s,
            nonce,
            key,
        })
    }
}

/// Checks cheap recovery range bounds (`v ≤ 3`, `1 ≤ r < N`, `1 ≤ s < N`, and
/// `R.x = r + (v >> 1)·N < P`), returning `R.x` on success.
pub fn check_recovery_range(r: &U256, s: &U256, v: u8) -> Option<U256> {
    if v > 3 || r.is_zero() || !lt_n(r) || s.is_zero() || !lt_n(s) {
        return None;
    }
    if v >= 2 {
        let (x, carry) = add4(r, &N);
        if carry || !lt_p(&x) {
            return None;
        }
        Some(x)
    } else {
        Some(*r)
    }
}

/// Verifies that `α = x³ + 7 mod P` is a quadratic non-residue via a witness
/// `root_y` satisfying `0 < root_y < P` and `root_y² + α ≡ 0 (mod P)`.
///
/// Because `P ≡ 3 (mod 4)`, `-1` is a non-residue mod `P`, so `α ≡ -root_y²`
/// with `root_y ≠ 0` holds iff `α` is strictly a non-residue (rejecting curve
/// points and `α = 0`).
pub fn check_non_residue<B: Backend>(backend: &mut B, x: &U256, root_y: &U256) -> bool {
    if !lt_p(x) || root_y.is_zero() || !lt_p(root_y) {
        return false;
    }
    let mut f = Ctx { backend };
    let alpha = f.curve_rhs(x);
    let mut y2 = MaybeUninit::<U256>::uninit();
    let y2 = f.backend.mul_into(Modulus::Base, root_y, root_y, &mut y2);
    add_p(y2, &alpha).is_zero()
}

/// Verifies every item in `items` against its claimed public key (or infinity when
/// `key` is `None`).
///
/// Rejects any item with `v > 3`, `r` or `s` outside `[1, N)`, `R.x ≥ P`, invalid
/// or mismatched `r_y`, a key coordinate `≥ P` or off the curve (including `(0, 0)`),
/// or a mismatched key, recovery id, or message. High `s` is accepted here; callers
/// enforcing EIP-2 bound `s` before calling.
///
/// `hash` must be a 256-bit cryptographic hash (Keccak-256 in the guest) used
/// to derive the Fiat-Shamir batch challenges; soundness error is at most
/// `2⁻¹²⁸`.
pub fn verify_batch<B: Backend>(
    backend: &mut B,
    items: &[BatchItem],
    hash: impl FnMut(&[u8]) -> [u8; 32],
) -> bool {
    if items.is_empty() {
        return true;
    }
    let mut checked = Vec::with_capacity(items.len());
    for item in items {
        let Some(verified) = VerifiedBatchItem::new(backend, item) else {
            return false;
        };
        checked.push(verified);
    }
    verify_checked_batch(backend, &checked, hash)
}

/// Runs the Fiat-Shamir MSM over pre-validated [`VerifiedBatchItem`]s.
///
/// Each `Some(Q)` item verifies `R_i − (r_i·s_i⁻¹)·Q_i − (z_i·s_i⁻¹)·G = ∞`;
/// each `None` item verifies `R_i − (z_i·s_i⁻¹)·G = ∞`.
pub fn verify_checked_batch<B: Backend>(
    backend: &mut B,
    items: &[VerifiedBatchItem],
    mut hash: impl FnMut(&[u8]) -> [u8; 32],
) -> bool {
    if items.is_empty() {
        return true;
    }
    let mut f = Ctx { backend };

    const TRANSCRIPT_DOMAIN: &[u8] = b"jeth/secp256k1-xbigint/batch/v1/tuples";
    const CHALLENGE_DOMAIN: &[u8] = b"jeth/secp256k1-xbigint/batch/v1/chal";

    let header_len = TRANSCRIPT_DOMAIN.len() + 8;
    let mut transcript = vec![0u8; header_len + 224 * items.len()];
    transcript[..TRANSCRIPT_DOMAIN.len()].copy_from_slice(TRANSCRIPT_DOMAIN);
    transcript[TRANSCRIPT_DOMAIN.len()..header_len]
        .copy_from_slice(&(items.len() as u64).to_le_bytes());

    let (records, _) = transcript[header_len..].as_chunks_mut::<224>();
    for (item, record) in items.iter().zip(records) {
        write_u256_le(&mut record[0..32], &item.nonce.x);
        write_u256_le(&mut record[32..64], &item.nonce.y);
        write_u256_le(&mut record[64..96], &item.z);
        write_u256_le(&mut record[96..128], &item.r);
        write_u256_le(&mut record[128..160], &item.s);
        // `(0, 0)` is off secp256k1, so `None` transcript records are disjoint from every `Some`.
        let (kx, ky) = match item.key {
            Some(ref key) => (&key.x, &key.y),
            None => (&ZERO, &ZERO),
        };
        write_u256_le(&mut record[160..192], kx);
        write_u256_le(&mut record[192..224], ky);
    }

    let digest = hash(&transcript);
    drop(transcript);

    let mut chal_buf = [0u8; CHALLENGE_DOMAIN.len() + 40];
    chal_buf[..CHALLENGE_DOMAIN.len()].copy_from_slice(CHALLENGE_DOMAIN);
    chal_buf[CHALLENGE_DOMAIN.len()..CHALLENGE_DOMAIN.len() + 32].copy_from_slice(&digest);
    let mut chal_pair = [0u128; 2];

    let mut key_index = KeyIndex::new(items.len());
    let mut unique_keys: Vec<(U256, Affine)> = Vec::with_capacity(items.len());
    let mut raw_terms: Vec<RawTerm> = Vec::with_capacity(3 * items.len() + 2);
    let mut g_sum = ZERO;

    let mut s_inv = MaybeUninit::<U256>::uninit();
    let mut lam_s_inv = MaybeUninit::<U256>::uninit();
    let mut coeff = MaybeUninit::<U256>::uninit();

    for (i, item) in items.iter().enumerate() {
        if i & 1 == 0 {
            let block = (i >> 1) as u64;
            chal_buf[CHALLENGE_DOMAIN.len() + 32..].copy_from_slice(&block.to_le_bytes());
            let h = hash(&chal_buf);
            let lo: [u8; 16] = core::array::from_fn(|k| h[k]);
            let hi: [u8; 16] = core::array::from_fn(|k| h[16 + k]);
            chal_pair = [u128::from_le_bytes(lo), u128::from_le_bytes(hi)];
        }
        let lambda = chal_pair[i & 1];
        if lambda == 0 {
            continue;
        }
        raw_terms.push(RawTerm {
            scalar: lambda,
            point: item.nonce,
        });

        let lam_u256 = U256::from_u128(lambda);
        let s_inv = f.backend.inv_into(Modulus::Order, &item.s, &mut s_inv);
        let lam_s_inv = f
            .backend
            .mul_into(Modulus::Order, &lam_u256, s_inv, &mut lam_s_inv);
        if let Some(key) = item.key {
            let q_coeff = f
                .backend
                .mul_into(Modulus::Order, lam_s_inv, &item.r, &mut coeff);
            match key_index.find_or_insert(&unique_keys, &key, unique_keys.len()) {
                Some(slot) => unique_keys[slot].0 = add_mod(&unique_keys[slot].0, q_coeff, &N),
                None => unique_keys.push((*q_coeff, key)),
            }
        }
        let g_coeff = f
            .backend
            .mul_into(Modulus::Order, lam_s_inv, &item.z, &mut coeff);
        g_sum = add_mod(&g_sum, g_coeff, &N);
    }

    // Subtract `q_sum·Q` and `g_sum·G`, so positive GLV halves negate `y`.
    for (q_sum, key) in unique_keys {
        if q_sum.is_zero() {
            continue;
        }
        let Some([k1, k2]) = f.split(&q_sum) else {
            return false;
        };
        if k1.magnitude != 0 {
            let point = if !k1.negative {
                Affine {
                    x: key.x,
                    y: f.fneg_nonzero(&key.y),
                }
            } else {
                key
            };
            raw_terms.push(RawTerm {
                scalar: k1.magnitude,
                point,
            });
        }
        if k2.magnitude != 0 {
            let lx = f.fmul(&BETA, &key.x);
            let y = if !k2.negative {
                f.fneg_nonzero(&key.y)
            } else {
                key.y
            };
            raw_terms.push(RawTerm {
                scalar: k2.magnitude,
                point: Affine { x: lx, y },
            });
        }
    }

    if !g_sum.is_zero() {
        let Some([g1, g2]) = f.split(&g_sum) else {
            return false;
        };
        let g = G_ODD[0];
        if g1.magnitude != 0 {
            let y = if !g1.negative {
                f.fneg_nonzero(&g.y)
            } else {
                g.y
            };
            raw_terms.push(RawTerm {
                scalar: g1.magnitude,
                point: Affine { x: g.x, y },
            });
        }
        if g2.magnitude != 0 {
            let y = if !g2.negative {
                f.fneg_nonzero(&g.y)
            } else {
                g.y
            };
            raw_terms.push(RawTerm {
                scalar: g2.magnitude,
                point: Affine {
                    x: G_LAMBDA_X[0],
                    y,
                },
            });
        }
    }

    pippenger(&mut f, &raw_terms)
}

fn parse_key<B: Backend>(f: &mut Ctx<'_, B>, key: &[U256; 2]) -> Option<Affine> {
    let [x, y] = *key;
    if !lt_p(&x) || y.is_zero() || !lt_p(&y) {
        return None;
    }
    let rhs = f.curve_rhs(&x);
    let mut y2 = MaybeUninit::<U256>::uninit();
    let y2 = f.backend.mul_into(Modulus::Base, &y, &y, &mut y2);
    (*y2 == rhs).then_some(Affine { x, y })
}

fn lift_nonce<B: Backend>(f: &mut Ctx<'_, B>, x: U256, v: u8, r_y: &U256) -> Option<Affine> {
    if r_y.is_zero() || !lt_p(r_y) || (r_y[0] & 1) != u64::from(v & 1) {
        return None;
    }
    let alpha = f.curve_rhs(&x);
    let mut y2 = MaybeUninit::<U256>::uninit();
    let y2 = f.backend.mul_into(Modulus::Base, r_y, r_y, &mut y2);
    (*y2 == alpha).then_some(Affine { x, y: *r_y })
}

#[inline(always)]
fn write_u256_le(dst: &mut [u8], value: &U256) {
    dst[0..8].copy_from_slice(&value.0[0].to_le_bytes());
    dst[8..16].copy_from_slice(&value.0[1].to_le_bytes());
    dst[16..24].copy_from_slice(&value.0[2].to_le_bytes());
    dst[24..32].copy_from_slice(&value.0[3].to_le_bytes());
}

/// Open-addressed deduplication table on `key.x[0]`, verifying full `(x, y)`
/// equality on hit. Overflow past `PROBE_LIMIT` leaves a duplicate as a
/// separate MSM term (costs rows, never soundness).
struct KeyIndex {
    slots: Vec<u32>,
    mask: usize,
}

impl KeyIndex {
    const EMPTY: u32 = u32::MAX;
    const PROBE_LIMIT: usize = 8;

    fn new(items: usize) -> Self {
        let capacity = (2 * items).next_power_of_two().max(16);
        Self {
            slots: vec![Self::EMPTY; capacity],
            mask: capacity - 1,
        }
    }

    fn find_or_insert(
        &mut self,
        unique_keys: &[(U256, Affine)],
        key: &Affine,
        index: usize,
    ) -> Option<usize> {
        let mut slot = (key.x[0] as usize) & self.mask;
        for _ in 0..Self::PROBE_LIMIT {
            let held = self.slots[slot];
            if held == Self::EMPTY {
                self.slots[slot] = index as u32;
                return None;
            }
            let held_key = &unique_keys[held as usize].1;
            if held_key.x == key.x && held_key.y == key.y {
                return Some(held as usize);
            }
            slot = (slot + 1) & self.mask;
        }
        None
    }
}

struct RawTerm {
    scalar: u128,
    point: Affine,
}

/// Pre-biased 128-bit MSM term carrying both signs of `y` so negative window
/// digits avoid a field negation on every window.
struct Term {
    x: U256,
    y: U256,
    neg_y: U256,
    biased_lo: u64,
    biased_hi: u64,
    top: u16,
}

fn window_width(terms: usize) -> usize {
    (3usize..=11)
        .min_by_key(|&width| {
            let lower = 128 / width;
            let top_bits = 128 - lower * width;
            let half = 1usize << (width - 1);
            let top_buckets = 1usize << top_bits;
            let lower_n = terms - (terms >> width);
            let top_n = if top_bits == 0 {
                terms >> 1
            } else {
                terms - (terms >> top_bits)
            };
            let top_cost = if top_buckets == 1 {
                top_n.saturating_sub(1)
            } else {
                top_n + top_buckets - 1
            };
            let doublings = lower * width;
            lower * (lower_n + half - 1) + top_cost + (doublings * 9) / 8
        })
        .unwrap_or(7)
}

#[inline(always)]
fn add_to_bucket<B: Backend>(
    f: &mut Ctx<'_, B>,
    buckets: &mut [Affine],
    live_mask: &mut [u64],
    idx: usize,
    x: &U256,
    y: &U256,
) {
    let word = idx >> 6;
    let bit = 1u64 << (idx & 63);
    if (live_mask[word] & bit) != 0 {
        if !f.add(&mut buckets[idx], x, y) {
            live_mask[word] &= !bit;
        }
    } else {
        buckets[idx] = Affine { x: *x, y: *y };
        live_mask[word] |= bit;
    }
}

/// Returns whether `Σ raw_terms[i].scalar · raw_terms[i].point == ∞`.
#[inline(never)]
fn pippenger<B: Backend>(f: &mut Ctx<'_, B>, raw_terms: &[RawTerm]) -> bool {
    if raw_terms.is_empty() {
        return true;
    }
    let width = window_width(raw_terms.len());
    pippenger_with_width(f, raw_terms, width).is_none()
}

/// Signed-window Pippenger MSM over 128-bit positive scalars.
///
/// Adding `2^(w-1)` to each of the `lower = ⌊128 / w⌋` lower windows recodes
/// every lower digit into `[-2^(w-1), 2^(w-1))`, halving the bucket count to
/// `half = 2^(w-1)`. The remaining `top_bits = 128 - lower·w` bits plus the
/// carry form a non-negative top digit in `0..=2^top_bits ≤ half`.
#[inline(never)]
fn pippenger_with_width<B: Backend>(
    f: &mut Ctx<'_, B>,
    raw_terms: &[RawTerm],
    width: usize,
) -> Option<Affine> {
    let lower = 128 / width;
    let top_shift = lower * width;
    let top_bits = 128 - top_shift;
    let half = 1usize << (width - 1);
    let mask = (1usize << width) - 1;
    let bias = (0..lower).fold(0u128, |acc, i| acc | (half as u128) << (width * i));

    let mut terms = Vec::with_capacity(raw_terms.len());
    for raw in raw_terms {
        if raw.scalar == 0 {
            continue;
        }
        let (biased, overflow) = raw.scalar.overflowing_add(bias);
        let top = if top_bits == 0 {
            u16::from(overflow)
        } else {
            ((biased >> top_shift) as u16) | (u16::from(overflow) << top_bits)
        };
        let neg_y = f.fneg_nonzero(&raw.point.y);
        terms.push(Term {
            x: raw.point.x,
            y: raw.point.y,
            neg_y,
            biased_lo: biased as u64,
            biased_hi: (biased >> 64) as u64,
            top,
        });
    }
    if terms.is_empty() {
        return None;
    }

    let mut buckets = vec![Affine { x: ZERO, y: ZERO }; half];
    let mut live_mask = vec![0u64; half.div_ceil(64)];
    let mut result = Affine { x: ZERO, y: ZERO };
    let mut res_finite = false;

    let top_live = 1usize << top_bits;
    for term in &terms {
        if term.top != 0 {
            let idx = usize::from(term.top) - 1;
            add_to_bucket(f, &mut buckets, &mut live_mask, idx, &term.x, &term.y);
        }
    }
    reduce_buckets(
        f,
        &buckets[..top_live],
        &live_mask,
        &mut result,
        &mut res_finite,
    );

    for window in (0..lower).rev() {
        if res_finite {
            for _ in 0..width {
                f.double(&mut result);
            }
        }
        live_mask.fill(0);
        let shift = window * width;
        if shift + width <= 64 {
            for term in &terms {
                let raw = ((term.biased_lo >> shift) as usize) & mask;
                let signed = raw.wrapping_sub(half);
                if signed != 0 {
                    let (idx, y) = if (signed as isize) > 0 {
                        (signed - 1, &term.y)
                    } else {
                        (signed.wrapping_neg() - 1, &term.neg_y)
                    };
                    add_to_bucket(f, &mut buckets, &mut live_mask, idx, &term.x, y);
                }
            }
        } else if shift >= 64 {
            let hi_shift = shift - 64;
            for term in &terms {
                let raw = ((term.biased_hi >> hi_shift) as usize) & mask;
                let signed = raw.wrapping_sub(half);
                if signed != 0 {
                    let (idx, y) = if (signed as isize) > 0 {
                        (signed - 1, &term.y)
                    } else {
                        (signed.wrapping_neg() - 1, &term.neg_y)
                    };
                    add_to_bucket(f, &mut buckets, &mut live_mask, idx, &term.x, y);
                }
            }
        } else {
            let hi_lshift = 64 - shift;
            for term in &terms {
                let word = (term.biased_lo >> shift) | (term.biased_hi << hi_lshift);
                let raw = (word as usize) & mask;
                let signed = raw.wrapping_sub(half);
                if signed != 0 {
                    let (idx, y) = if (signed as isize) > 0 {
                        (signed - 1, &term.y)
                    } else {
                        (signed.wrapping_neg() - 1, &term.neg_y)
                    };
                    add_to_bucket(f, &mut buckets, &mut live_mask, idx, &term.x, y);
                }
            }
        }
        reduce_buckets(f, &buckets, &live_mask, &mut result, &mut res_finite);
    }

    res_finite.then_some(result)
}

#[inline(always)]
fn reduce_buckets<B: Backend>(
    f: &mut Ctx<'_, B>,
    buckets: &[Affine],
    live_mask: &[u64],
    result: &mut Affine,
    res_finite: &mut bool,
) {
    let mut sum = Affine { x: ZERO, y: ZERO };
    let mut sum_finite = false;
    for (idx, bucket) in buckets.iter().enumerate().rev() {
        if (live_mask[idx >> 6] >> (idx & 63)) & 1 != 0 {
            if sum_finite {
                sum_finite = f.add(&mut sum, &bucket.x, &bucket.y);
            } else {
                sum = *bucket;
                sum_finite = true;
            }
        }
        if sum_finite {
            if *res_finite {
                *res_finite = f.add(result, &sum.x, &sum.y);
            } else {
                *result = sum;
                *res_finite = true;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arithmetic::{add_mod, canonical, sub4, sub_mod};
    use crate::{Software, ONE, P};

    /// Pure-Rust Keccak-256 (rate 136 bytes, 0x01 padding) for host tests.
    fn keccak256(input: &[u8]) -> [u8; 32] {
        const RC: [u64; 24] = [
            0x0000_0000_0000_0001,
            0x0000_0000_0000_8082,
            0x8000_0000_0000_808a,
            0x8000_0000_8000_8000,
            0x0000_0000_0000_808b,
            0x0000_0000_8000_0001,
            0x8000_0000_8000_8081,
            0x8000_0000_0000_8009,
            0x0000_0000_0000_008a,
            0x0000_0000_0000_0088,
            0x0000_0000_8000_8009,
            0x0000_0000_8000_000a,
            0x0000_0000_8000_808b,
            0x8000_0000_0000_008b,
            0x8000_0000_0000_8089,
            0x8000_0000_0000_8003,
            0x8000_0000_0000_8002,
            0x8000_0000_0000_0080,
            0x0000_0000_0000_800a,
            0x8000_0000_8000_000a,
            0x8000_0000_8000_8081,
            0x8000_0000_0000_8080,
            0x0000_0000_8000_0001,
            0x8000_0000_8000_8008,
        ];
        const RHO: [u32; 24] = [
            1, 3, 6, 10, 15, 21, 28, 36, 45, 55, 2, 14, 27, 41, 56, 8, 25, 43, 62, 18, 39, 61, 20,
            44,
        ];
        const PI: [usize; 24] = [
            10, 7, 11, 17, 18, 3, 5, 16, 8, 21, 24, 4, 15, 23, 19, 13, 12, 2, 20, 14, 22, 9, 6, 1,
        ];

        fn keccak_f(a: &mut [u64; 25]) {
            for &rc in &RC {
                let mut c = [0u64; 5];
                for (x, slot) in c.iter_mut().enumerate() {
                    *slot = a[x] ^ a[x + 5] ^ a[x + 10] ^ a[x + 15] ^ a[x + 20];
                }
                for x in 0..5 {
                    let d = c[(x + 4) % 5] ^ c[(x + 1) % 5].rotate_left(1);
                    for y in (0..25).step_by(5) {
                        a[x + y] ^= d;
                    }
                }
                let mut t = a[1];
                for (&j, &r) in PI.iter().zip(&RHO) {
                    let next = a[j];
                    a[j] = t.rotate_left(r);
                    t = next;
                }
                for y in (0..25).step_by(5) {
                    let row = [a[y], a[y + 1], a[y + 2], a[y + 3], a[y + 4]];
                    for (x, &v) in row.iter().enumerate() {
                        a[y + x] = v ^ ((!row[(x + 1) % 5]) & row[(x + 2) % 5]);
                    }
                }
                a[0] ^= rc;
            }
        }

        let mut state = [0u64; 25];
        let (chunks, rem) = input.as_chunks::<136>();
        for chunk in chunks {
            for (slot, word) in state.iter_mut().zip(chunk.as_chunks::<8>().0) {
                *slot ^= u64::from_le_bytes(*word);
            }
            keccak_f(&mut state);
        }
        let mut block = [0u8; 136];
        block[..rem.len()].copy_from_slice(rem);
        block[rem.len()] ^= 0x01;
        block[135] ^= 0x80;
        for (slot, word) in state.iter_mut().zip(block.as_chunks::<8>().0) {
            *slot ^= u64::from_le_bytes(*word);
        }
        keccak_f(&mut state);
        let mut out = [0u8; 32];
        for (dst, &word) in out.as_chunks_mut::<8>().0.iter_mut().zip(&state) {
            *dst = word.to_le_bytes();
        }
        out
    }

    fn splitmix(state: &mut u64) -> u64 {
        *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn rand_scalar(state: &mut u64) -> U256 {
        loop {
            let v = canonical(&U256(core::array::from_fn(|_| splitmix(state))), &N);
            if !v.is_zero() {
                return v;
            }
        }
    }

    fn scalar_mul_g(k: &U256) -> Affine {
        let mut backend = Software;
        let mut f = Ctx {
            backend: &mut backend,
        };
        f.double_mul(k, &ZERO, &G_ODD[0]).unwrap().unwrap()
    }

    fn make_item(privkey: &U256, nonce_k: &U256, z: U256) -> BatchItem {
        let mut backend = Software;
        let q = scalar_mul_g(privkey);
        let r_pt = scalar_mul_g(nonce_k);
        let high_x = !lt_n(&r_pt.x);
        let r = canonical(&r_pt.x, &N);
        let v = ((r_pt.y[0] & 1) as u8) | if high_x { 2 } else { 0 };
        let k_inv = backend.inv(Modulus::Order, nonce_k);
        let rd = backend.mul(Modulus::Order, &r, privkey);
        let z_mod = canonical(&z, &N);
        let rhs = add_mod(&z_mod, &rd, &N);
        let s = backend.mul(Modulus::Order, &k_inv, &rhs);
        BatchItem {
            z,
            r,
            s,
            v,
            r_y: r_pt.y,
            key: Some([q.x, q.y]),
        }
    }

    #[test]
    fn verify_batch_accepts_empty_single_multi_repeated_and_edge_cases() {
        let mut backend = Software;
        assert!(verify_batch(&mut backend, &[], keccak256));

        let mut rng = 0x1234_5678_9abc_def0_u64;
        let d0 = rand_scalar(&mut rng);
        let d1 = rand_scalar(&mut rng);
        // Key `-Q0` shares `Q0.x` with opposite `y`, exercising full `(x, y)` key dedup.
        let d_neg = sub_mod(&ZERO, &d0, &N);

        let item0 = make_item(&d0, &rand_scalar(&mut rng), rand_scalar(&mut rng));
        assert!(verify_batch(&mut backend, &[item0], keccak256));

        let z_above_n = add4(&N, &U256([42, 0, 0, 0])).0;
        let item_above_n = make_item(&d0, &rand_scalar(&mut rng), z_above_n);
        let item_zero_z = make_item(&d1, &rand_scalar(&mut rng), ZERO);
        let item_neg_key = make_item(&d_neg, &rand_scalar(&mut rng), rand_scalar(&mut rng));
        assert_eq!(item0.key.unwrap()[0], item_neg_key.key.unwrap()[0]);
        assert_ne!(item0.key.unwrap()[1], item_neg_key.key.unwrap()[1]);

        // `r = s = 2`, `z = 0`, `v = 2` (`R.x = N + 2 < P`, even `R.y`) satisfies `r⁻¹·(s·R − z·G) = R`.
        let r_v2 = U256([2, 0, 0, 0]);
        let r_y_v2 = U256([
            0xc6af_9bb9_cd96_2a5c,
            0x2715_3254_788d_d974,
            0xcfda_3434_1568_bf11,
            0xc94e_559d_1488_3e68,
        ]);
        let item_v2 = BatchItem {
            z: ZERO,
            r: r_v2,
            s: r_v2,
            v: 2,
            r_y: r_y_v2,
            key: Some([add4(&N, &r_v2).0, r_y_v2]),
        };

        let mut item_high_s = item0;
        item_high_s.s = sub_mod(&ZERO, &item0.s, &N);
        item_high_s.v ^= 1;
        item_high_s.r_y = sub4(&P, &item0.r_y).0;

        // `R = G`, `s = 1`, `z = 1` gives `s·R − z·G = ∞`, accepted with `key: None`.
        let g = G_ODD[0];
        let item_inf = BatchItem {
            z: ONE,
            r: g.x,
            s: ONE,
            v: (g.y[0] & 1) as u8,
            r_y: g.y,
            key: None,
        };
        assert!(verify_batch(&mut backend, &[item_inf], keccak256));

        let mut batch = vec![
            item0,
            item_above_n,
            item_zero_z,
            item_neg_key,
            item_v2,
            item_high_s,
            item_inf,
        ];
        assert!(verify_batch(&mut backend, &batch, keccak256));
        for _ in 0..6 {
            batch.push(make_item(
                &d0,
                &rand_scalar(&mut rng),
                rand_scalar(&mut rng),
            ));
        }
        assert!(verify_batch(&mut backend, &batch, keccak256));
    }

    #[test]
    fn verify_batch_rejects_every_invalid_signature_class() {
        let mut backend = Software;
        let mut rng = 0xfeed_face_cafe_beef_u64;
        let d0 = rand_scalar(&mut rng);
        let d1 = rand_scalar(&mut rng);
        let valid0 = make_item(&d0, &rand_scalar(&mut rng), rand_scalar(&mut rng));
        let filler: Vec<BatchItem> = (0..8)
            .map(|_| make_item(&d1, &rand_scalar(&mut rng), rand_scalar(&mut rng)))
            .collect();

        let check_rejected = |bad: BatchItem, label: &str| {
            let mut b = Software;
            assert!(!verify_batch(&mut b, &[bad], keccak256), "single: {label}");
            let mut large = Vec::with_capacity(filler.len() + 2);
            large.push(valid0);
            large.push(bad);
            large.extend_from_slice(&filler);
            assert!(!verify_batch(&mut b, &large, keccak256), "batch: {label}");
        };

        let mut bad = valid0;
        bad.v ^= 1;
        check_rejected(bad, "flipped parity with old r_y");

        let mut bad = valid0;
        bad.v ^= 1;
        bad.r_y = sub4(&P, &valid0.r_y).0;
        check_rejected(bad, "flipped parity with negated r_y");

        let mut bad = valid0;
        bad.r_y = sub4(&P, &valid0.r_y).0;
        check_rejected(bad, "negated r_y without parity flip");

        let mut bad = valid0;
        bad.r_y.0[0] ^= 2;
        check_rejected(bad, "off-curve r_y preserving parity");

        let mut bad = valid0;
        bad.r_y = P;
        check_rejected(bad, "non-canonical r_y == P");

        let mut bad = valid0;
        bad.r_y = ZERO;
        check_rejected(bad, "zero r_y");

        // Opposite-parity recovery key: `r·d' ≡ s·(−k) − z ≡ −r·d0 − 2·z (mod N)`.
        let r_inv = backend.inv(Modulus::Order, &valid0.r);
        let two_z = add_mod(&valid0.z, &valid0.z, &N);
        let shift = backend.mul(Modulus::Order, &two_z, &r_inv);
        let d_other = sub_mod(&ZERO, &add_mod(&d0, &shift, &N), &N);
        let other_pt = scalar_mul_g(&d_other);
        let mut bad = valid0;
        bad.key = Some([other_pt.x, other_pt.y]);
        check_rejected(bad, "compact-valid key for opposite parity");

        for v in [4u8, 5, 27, 28, 255] {
            let mut bad = valid0;
            bad.v = v;
            check_rejected(bad, "v > 3");
        }

        let n_plus_1 = add4(&N, &ONE).0;
        let max = U256([u64::MAX; 4]);
        for bad_val in [ZERO, N, n_plus_1, max] {
            let mut bad_r = valid0;
            bad_r.r = bad_val;
            check_rejected(bad_r, "r out of range");
            let mut bad_s = valid0;
            bad_s.s = bad_val;
            check_rejected(bad_s, "s out of range");
        }

        let mut bad = valid0;
        bad.s = sub_mod(&ZERO, &valid0.s, &N);
        check_rejected(bad, "negated s without parity flip");

        let mut bad = valid0;
        bad.r = sub4(&P, &N).0;
        bad.v = 2;
        check_rejected(bad, "r + N == P");

        // `x = 5` is a known non-residue (`5³ + 7` has no square root mod `P`).
        let mut bad = valid0;
        bad.r = U256([5, 0, 0, 0]);
        check_rejected(bad, "non-residue r");

        // `R = G`, `s = 1`, `z = 1` gives `s·R − z·G = ∞`, rejected when claiming a key.
        let g = G_ODD[0];
        let bad_inf = BatchItem {
            z: ONE,
            r: g.x,
            s: ONE,
            v: (g.y[0] & 1) as u8,
            r_y: g.y,
            key: Some([g.x, g.y]),
        };
        check_rejected(bad_inf, "recovered point at infinity with Some key");

        let mut bad_claim_inf = valid0;
        bad_claim_inf.key = None;
        check_rejected(bad_claim_inf, "valid signature claiming infinity");

        let mut bad = valid0;
        bad.key = Some([ZERO, ZERO]);
        check_rejected(bad, "zero key");

        let valid_key = valid0.key.unwrap();
        let mut bad = valid0;
        bad.key = Some([valid_key[0], add4(&valid_key[1], &ONE).0]);
        check_rejected(bad, "off-curve key");

        let mut bad = valid0;
        bad.key = Some([P, valid_key[1]]);
        check_rejected(bad, "key.x == P");
        let mut bad = valid0;
        bad.key = Some([valid_key[0], P]);
        check_rejected(bad, "key.y == P");

        let mut bad = valid0;
        bad.key = Some([valid_key[0], sub4(&P, &valid_key[1]).0]);
        check_rejected(bad, "negated key");

        let mut bad = valid0;
        bad.z.0[0] ^= 1;
        check_rejected(bad, "wrong message");
    }

    #[test]
    fn check_non_residue_accepts_non_residues_and_rejects_invalid_witnesses() {
        let mut backend = Software;
        // `x = 5`: `5^3 + 7 = 132` is a non-residue mod `P`, so `-132 mod P` is a square.
        let x_nr = U256([5, 0, 0, 0]);
        let neg_alpha = {
            let mut f = Ctx {
                backend: &mut backend,
            };
            let alpha = f.curve_rhs(&x_nr);
            f.fneg_nonzero(&alpha)
        };
        let root_y = {
            let mut f = Ctx {
                backend: &mut backend,
            };
            f.fsqrt(&neg_alpha).unwrap()
        };
        assert!(check_non_residue(&mut backend, &x_nr, &root_y));
        assert!(!check_non_residue(&mut backend, &x_nr, &ZERO));
        assert!(!check_non_residue(&mut backend, &x_nr, &P));
        assert!(!check_non_residue(
            &mut backend,
            &x_nr,
            &add4(&root_y, &ONE).0
        ));
        assert!(!check_non_residue(&mut backend, &P, &root_y));

        // Generator `G.x` is a quadratic residue (`G.y^2 = G.x^3 + 7`); no `root_y` works.
        let g = G_ODD[0];
        assert!(!check_non_residue(&mut backend, &g.x, &g.y));
        assert!(!check_non_residue(&mut backend, &g.x, &root_y));
        assert!(!check_non_residue(&mut backend, &g.x, &ZERO));
    }

    #[test]
    fn pippenger_matches_direct_scalar_mul_across_all_widths() {
        let mut backend = Software;
        let mut rng = 0x0102_0304_0506_0708_u64;

        let mut scalars: Vec<u128> = vec![
            1,
            2,
            3,
            7,
            8,
            15,
            16,
            127,
            128,
            255,
            256,
            (1u128 << 63) - 1,
            1u128 << 63,
            (1u128 << 64) - 1,
            1u128 << 64,
            (1u128 << 64) + 1,
            (1u128 << 127) - 1,
            1u128 << 127,
            u128::MAX - 1,
            u128::MAX,
        ];
        for _ in 0..16 {
            let lo = u128::from(splitmix(&mut rng));
            let hi = u128::from(splitmix(&mut rng));
            scalars.push(lo | (hi << 64));
        }

        let mut raw_terms = Vec::new();
        let mut expected_scalar = ZERO;
        for s in scalars {
            let p_scalar = rand_scalar(&mut rng);
            let pt = scalar_mul_g(&p_scalar);
            let s_u256 = U256::from_u128(s);
            let contrib = backend.mul(Modulus::Order, &s_u256, &p_scalar);
            expected_scalar = add_mod(&expected_scalar, &contrib, &N);
            raw_terms.push(RawTerm {
                scalar: s,
                point: pt,
            });
        }

        let p_cancel = scalar_mul_g(&rand_scalar(&mut rng));
        let neg_p_cancel = Affine {
            x: p_cancel.x,
            y: sub4(&P, &p_cancel.y).0,
        };
        let cancel_s = 0x8080_8080_8080_8080_8080_8080_8080_8080_u128;
        raw_terms.push(RawTerm {
            scalar: cancel_s,
            point: p_cancel,
        });
        raw_terms.push(RawTerm {
            scalar: cancel_s,
            point: neg_p_cancel,
        });

        let expected = if expected_scalar.is_zero() {
            None
        } else {
            Some(scalar_mul_g(&expected_scalar))
        };

        for width in 3..=11 {
            let mut f = Ctx {
                backend: &mut backend,
            };
            let got = pippenger_with_width(&mut f, &raw_terms, width);
            match (got, expected) {
                (Some(a), Some(b)) => {
                    assert_eq!(a.x, b.x, "x mismatch at width {width}");
                    assert_eq!(a.y, b.y, "y mismatch at width {width}");
                }
                (None, None) => {}
                _ => panic!("infinity mismatch at width {width}"),
            }
        }
    }
}
