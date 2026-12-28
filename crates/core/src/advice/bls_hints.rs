#![expect(
    clippy::inline_always,
    reason = "Hot guest BLS hint-stream and limb helpers must inline into rv64-guest hooks."
)]

//! Untrusted BLS12-381 hints (field quotients, square roots, SWU square-root ratios,
//! Jacobian-to-affine normalizations, G1 subgroup preimages, and pairing residues),
//! carried in JEF containers under `FLAG_BLS_HINTS`.
//!
//! All `Fq` values in this stream are stored as canonical Montgomery limbs
//! (`[u64; 6] < FQ_MODULUS`). The guest range-checks every limb array before use
//! and aborts on EOF or any failed check with zero fallback.

use alloc::vec::Vec;
use ark_bls12_381::{Fq, Fq12, Fq2, Fq6};
use ark_ff::{AdditiveGroup, BigInt, PrimeField};

use crate::advice::div_hints::{HintSection, HintSegment};

/// BLS12-381 base field modulus `p`, little-endian 64-bit limbs.
pub const FQ_MODULUS: [u64; 6] = Fq::MODULUS.0;

/// `(p - 1) / 2` in canonical integer form; `y_int > HALF_P` iff `y` is the
/// lexicographically largest of `{y, -y}` (Zcash / EIP-4844 compressed G1 sign rule).
pub const HALF_P: [u64; 6] = [
    0xdcff_7fff_ffff_d555,
    0x0f55_ffff_58a9_ffff,
    0xb398_6950_7b58_7b12,
    0xb23b_a5c2_79c2_895f,
    0x258d_d3db_21a5_d66b,
    0x0d00_88f5_1cbf_f34d,
];

/// `(|x| + 1)^(-1) mod r` where `|x| = 0xd201_0000_0001_0000` and `r` is the BLS12-381
/// subgroup order. Used by the host to compute `Q = [(|x| + 1)^(-1) mod r] P` so the
/// guest verifies `P in G1` via `[|x| + 1] Q == P`.
#[cfg(not(all(target_arch = "riscv64", target_os = "none")))]
pub const G1_SUBGROUP_COFACTOR_INV: [u64; 4] = [
    0xffff_0000_0000_0001,
    0x1400_4801_89fd_0000,
    0xa5e8_0b39_939e_d335,
    0x73ed_a753_299d_7d47,
];

/// `(3k)^(-1) mod r` where `k = (p^4 - p^2 + 1) / r` and `Bls12_381::final_exponentiation`
/// raises the easy-part output `g` to `3k` (ePrint 2020/875). Used by the host to compute
/// `u = (final_exp(f))^((3k)^(-1) mod r)` in `G_T \ {1}` so `(g * u^(-1))^k == 1`.
#[cfg(not(all(target_arch = "riscv64", target_os = "none")))]
pub const PAIRING_3K_INV_MOD_R: [u64; 4] = [
    0xf233_18b7_0f0b_b4c6,
    0x1c92_548a_eb73_5931,
    0x5f09_cddf_349e_c827,
    0x703a_c271_6554_f8bf,
];

struct HintStream {
    ptr: *const u64,
    end: *const u64,
    section: HintSection,
    seg_idx: usize,
    rem_reps: usize,
}

impl HintStream {
    const fn new() -> Self {
        Self {
            ptr: core::ptr::null(),
            end: core::ptr::null(),
            section: HintSection {
                pool: Vec::new(),
                segments: Vec::new(),
            },
            seg_idx: 0,
            rem_reps: 0,
        }
    }
}

#[cfg(not(all(target_arch = "riscv64", target_os = "none")))]
extern crate std;

#[repr(C)]
struct BareMetalStream {
    borrowed: core::cell::Cell<bool>,
    inner: core::cell::UnsafeCell<HintStream>,
}

impl BareMetalStream {
    const fn new() -> Self {
        Self {
            borrowed: core::cell::Cell::new(false),
            inner: core::cell::UnsafeCell::new(HintStream::new()),
        }
    }

    #[inline(always)]
    fn with_mut<T>(&self, f: impl FnOnce(&mut HintStream) -> T) -> T {
        assert!(!self.borrowed.get(), "reentrant bls hint stream borrow");
        self.borrowed.set(true);
        struct Reset<'a>(&'a core::cell::Cell<bool>);
        impl Drop for Reset<'_> {
            #[inline(always)]
            fn drop(&mut self) {
                self.0.set(false);
            }
        }
        let _reset = Reset(&self.borrowed);
        // SAFETY: `self.borrowed` prevents reentrant access until `_reset` drops;
        // bare-metal RV64 is single-hart with no interrupts and hosted builds keep
        // `STREAM` thread-local.
        unsafe { f(&mut *self.inner.get()) }
    }
}

#[cfg(not(all(target_arch = "riscv64", target_os = "none")))]
std::thread_local! {
    static STREAM: BareMetalStream = const { BareMetalStream::new() };
}

#[cfg(all(target_arch = "riscv64", target_os = "none"))]
// SAFETY: Bare-metal RV64 is single-hart with no threads or interrupts;
// `BareMetalStream::with_mut` enforces exclusive access dynamically via `borrowed`.
unsafe impl Sync for BareMetalStream {}

#[cfg(all(target_arch = "riscv64", target_os = "none"))]
static STREAM: BareMetalStream = BareMetalStream::new();

#[inline(always)]
fn with_stream<T>(f: impl FnOnce(&mut HintStream) -> T) -> T {
    #[cfg(not(all(target_arch = "riscv64", target_os = "none")))]
    {
        STREAM.with(|stream| stream.with_mut(f))
    }
    #[cfg(all(target_arch = "riscv64", target_os = "none"))]
    {
        STREAM.with_mut(f)
    }
}

pub(crate) fn load_section(section: HintSection) {
    let _old = with_stream(|stream| {
        let old = core::mem::replace(&mut stream.section, section);
        if let Some(&first) = stream.section.segments.first() {
            let base = stream.section.pool.as_ptr();
            // SAFETY: `container::read_hint_section` and `HintSection::from_flat`
            // enforce `first.start + first.len <= pool.len()` and `first.reps >= 1`.
            unsafe {
                stream.ptr = base.add(first.start);
                stream.end = base.add(first.start + first.len);
            }
            stream.seg_idx = 0;
            stream.rem_reps = first.reps - 1;
        } else {
            stream.ptr = core::ptr::null();
            stream.end = core::ptr::null();
            stream.seg_idx = 0;
            stream.rem_reps = 0;
        }
        old
    });
}

/// Replace the queued BLS12-381 hints for the upcoming block run.
pub fn load(words: Vec<u64>) {
    load_section(HintSection::from_flat(words));
}

#[cold]
#[inline(never)]
fn refill_segment(stream: &mut HintStream) {
    if stream.rem_reps > 0 {
        stream.rem_reps -= 1;
        let seg = stream.section.segments[stream.seg_idx];
        let base = stream.section.pool.as_ptr();
        // SAFETY: `load_section` / container validation enforces `start + len <= pool.len()`.
        unsafe {
            stream.ptr = base.add(seg.start);
            stream.end = base.add(seg.start + seg.len);
        }
        return;
    }
    let next_idx = stream.seg_idx + 1;
    assert!(
        next_idx < stream.section.segments.len(),
        "bls hint stream EOF"
    );
    let seg: HintSegment = stream.section.segments[next_idx];
    stream.seg_idx = next_idx;
    stream.rem_reps = seg.reps - 1;
    let base = stream.section.pool.as_ptr();
    // SAFETY: `load_section` / container validation enforces `start + len <= pool.len()`.
    unsafe {
        stream.ptr = base.add(seg.start);
        stream.end = base.add(seg.start + seg.len);
    }
}

#[cold]
#[inline(never)]
fn fill_words_slow(stream: &mut HintStream, dst: &mut [core::mem::MaybeUninit<u64>]) {
    for slot in dst {
        if stream.ptr == stream.end {
            refill_segment(stream);
        }
        // SAFETY: `refill_segment` guarantees `stream.ptr < stream.end <= pool_end`.
        unsafe {
            slot.write(*stream.ptr);
            stream.ptr = stream.ptr.add(1);
        }
    }
}

/// Pop `count` (`1 <= count <= MAX`) consecutive hint words and pass them to `f`.
/// Aborts on invalid `count`, reentrant stream access, or EOF.
#[inline(always)]
pub fn with_popped_slice<const MAX: usize, R>(count: usize, f: impl FnOnce(&[u64]) -> R) -> R {
    assert!(count > 0 && count <= MAX, "invalid bls hint pop count");
    with_stream(|stream| {
        let mut buf = [core::mem::MaybeUninit::<u64>::uninit(); MAX];
        let ptr = stream.ptr;
        let avail_words = (stream.end.addr() - ptr.addr()) / core::mem::size_of::<u64>();
        let data_ptr = if avail_words >= count {
            // SAFETY: `1 <= count <= MAX` and `avail_words >= count` guarantee
            // `ptr..ptr + count` lies within the live pool slice while exclusive
            // stream access prevents `stream.section.pool` from being mutated.
            unsafe {
                stream.ptr = ptr.add(count);
            }
            ptr
        } else {
            fill_words_slow(stream, &mut buf[..count]);
            buf.as_ptr().cast::<u64>()
        };
        // SAFETY: Both branches produce `count` initialized `u64`s live across `f`.
        let words = unsafe { core::slice::from_raw_parts(data_ptr, count) };
        f(words)
    })
}

/// Pop one `u64` hint word, aborting on EOF.
#[inline(always)]
pub fn pop_word() -> u64 {
    with_popped_slice::<1, u64>(1, |w| w[0])
}

/// Pop `N` (`N >= 1`) consecutive `u64` hint words, aborting on `N == 0` or EOF.
#[inline(always)]
pub fn pop_words<const N: usize>() -> [u64; N] {
    with_popped_slice::<N, [u64; N]>(N, |w| {
        // SAFETY: `with_popped_slice` yields a slice of length `N`.
        unsafe { *w.as_ptr().cast::<[u64; N]>() }
    })
}

/// Return whether every loaded hint word has been consumed.
pub fn is_exhausted() -> bool {
    with_stream(|stream| {
        stream.ptr == stream.end
            && stream.rem_reps == 0
            && (stream.section.segments.is_empty()
                || stream.seg_idx + 1 == stream.section.segments.len())
    })
}

/// Abort if any hint word remains unconsumed.
pub fn assert_exhausted() {
    assert!(is_exhausted(), "unconsumed bls hints remaining");
}

/// Number of unconsumed logical hint words remaining in the stream.
pub fn remaining() -> u64 {
    with_stream(|stream| {
        if stream.section.segments.is_empty() {
            return 0;
        }
        let cur = stream.section.segments[stream.seg_idx];
        let mut total =
            ((stream.end.addr() - stream.ptr.addr()) / core::mem::size_of::<u64>()) as u64;
        total = total.saturating_add((stream.rem_reps as u64).saturating_mul(cur.len as u64));
        for seg in &stream.section.segments[stream.seg_idx + 1..] {
            total = total.saturating_add((seg.reps as u64).saturating_mul(seg.len as u64));
        }
        total
    })
}

/// Returns whether `limbs < FQ_MODULUS` (canonical representative in `[0, p)`).
#[inline(always)]
pub fn is_canonical_fq(limbs: &[u64; 6]) -> bool {
    let mut i = 6;
    while i > 0 {
        i -= 1;
        if limbs[i] != FQ_MODULUS[i] {
            return limbs[i] < FQ_MODULUS[i];
        }
    }
    false
}

/// Returns whether `y.into_bigint() > (p - 1) / 2` (lexicographically largest root).
#[inline]
pub fn is_lex_largest_fq(y: &Fq) -> bool {
    let limbs = y.into_bigint().0;
    let mut i = 6;
    while i > 0 {
        i -= 1;
        if limbs[i] != HALF_P[i] {
            return limbs[i] > HALF_P[i];
        }
    }
    false
}

/// Pop one canonical Montgomery-form `Fq` element (`6` words), aborting on EOF or `>= p`.
#[inline]
pub fn pop_fq() -> Fq {
    let limbs = pop_words::<6>();
    assert!(is_canonical_fq(&limbs), "non-canonical BLS12-381 Fq hint");
    Fq::new_unchecked(BigInt(limbs))
}

/// Pop one canonical Montgomery-form `Fq2` element (`12` words: `c0`, `c1`).
#[inline]
pub fn pop_fq2() -> Fq2 {
    Fq2::new(pop_fq(), pop_fq())
}

/// Pop one canonical Montgomery-form `Fq12` element (`72` words in base-field element order).
#[inline]
pub fn pop_fq12() -> Fq12 {
    let c0 = Fq6::new(pop_fq2(), pop_fq2(), pop_fq2());
    let c1 = Fq6::new(pop_fq2(), pop_fq2(), pop_fq2());
    Fq12::new(c0, c1)
}

/// Computes `11 * x` in `Fq` using doublings and additions (`Z = 11` for G1 SWU).
#[inline]
pub fn mul_fq_by_11(x: &Fq) -> Fq {
    let x2 = x.double();
    let x4 = x2.double();
    let mut out = x4.double();
    out += &x2;
    out += x;
    out
}

/// Computes `-(2 + u) * x` in `Fq2 = Fq[u]/(u^2 + 1)` without multiplications
/// (`Z = -(2 + u)` for G2 SWU).
#[inline]
#[expect(
    clippy::op_ref,
    reason = "avoid 48-byte by-value Fq copies across RV64 field asm calls"
)]
pub fn mul_fq2_by_swu_z(x: &Fq2) -> Fq2 {
    let two_c0 = x.c0.double();
    let two_c1 = x.c1.double();
    let c0 = &x.c1 - &two_c0;
    let mut c1 = &x.c0 + &two_c1;
    c1.neg_in_place();
    Fq2::new(c0, c1)
}

#[cfg(not(all(target_arch = "riscv64", target_os = "none")))]
mod host_emit {
    use super::{
        is_lex_largest_fq, mul_fq2_by_swu_z, mul_fq_by_11, std, G1_SUBGROUP_COFACTOR_INV,
        PAIRING_3K_INV_MOD_R,
    };
    use crate::advice::kzg_witnesses::{self, ABS_X, ROOT_EXP};
    use alloc::vec::Vec;
    use ark_bls12_381::{
        g1, g2, Bls12_381, Fq, Fq12, Fq2, Fr, G1Affine, G1Projective, G2Affine, G2Projective,
    };
    use ark_ec::{
        hashing::curve_maps::{
            swu::SWUConfig,
            wb::{WBConfig, WBMap},
        },
        hashing::map_to_curve_hasher::MapToCurve,
        pairing::{MillerLoopOutput, Pairing},
        short_weierstrass::SWCurveConfig,
        AffineRepr, CurveGroup, VariableBaseMSM,
    };
    use ark_ff::{AdditiveGroup, BigInt, CyclotomicMultSubgroup, Field, One, PrimeField, Zero};
    use ark_serialize::CanonicalDeserialize;
    use reth_evm::revm::precompile::{
        bls12_381_const::{
            DISCOUNT_TABLE_G1_MSM, DISCOUNT_TABLE_G2_MSM, FP_LENGTH, FP_PAD_BY,
            G1_ADD_BASE_GAS_FEE, G1_ADD_INPUT_LENGTH, G1_MSM_BASE_GAS_FEE, G1_MSM_INPUT_LENGTH,
            G2_ADD_BASE_GAS_FEE, G2_ADD_INPUT_LENGTH, G2_MSM_BASE_GAS_FEE, G2_MSM_INPUT_LENGTH,
            MAP_FP2_TO_G2_BASE_GAS_FEE, MAP_FP_TO_G1_BASE_GAS_FEE, PADDED_FP2_LENGTH,
            PADDED_FP_LENGTH, PADDED_G1_LENGTH, PADDED_G2_LENGTH, PAIRING_INPUT_LENGTH,
            PAIRING_MULTIPLIER_BASE, PAIRING_OFFSET_BASE, TRUSTED_SETUP_TAU_G2_BYTES,
        },
        bls12_381_utils::msm_required_gas,
        kzg_point_evaluation::{self, kzg_to_versioned_hash},
    };

    const FR_MODULUS: [u64; 4] = Fr::MODULUS.0;

    #[inline]
    pub fn push_fq(x: &Fq, out: &mut Vec<u64>) {
        out.extend_from_slice(&x.0 .0);
    }

    #[inline]
    pub fn push_fq2(x: &Fq2, out: &mut Vec<u64>) {
        push_fq(&x.c0, out);
        push_fq(&x.c1, out);
    }

    #[inline]
    pub fn push_fq12(x: &Fq12, out: &mut Vec<u64>) {
        push_fq2(&x.c0.c0, out);
        push_fq2(&x.c0.c1, out);
        push_fq2(&x.c0.c2, out);
        push_fq2(&x.c1.c0, out);
        push_fq2(&x.c1.c1, out);
        push_fq2(&x.c1.c2, out);
    }

    /// Push `a^(-1)` (6 words) when `a != 0`; pushes nothing for `a == 0`.
    pub fn push_fq_inv(a: &Fq, out: &mut Vec<u64>) {
        if let Some(inv) = a.inverse() {
            push_fq(&inv, out);
        }
    }

    /// Push `num / den` (6 words) when `den != 0`; pushes nothing for `den == 0`.
    pub fn push_fq_div(num: &Fq, den: &Fq, out: &mut Vec<u64>) {
        if let Some(inv) = den.inverse() {
            push_fq(&(*num * inv), out);
        }
    }

    /// Push `a^(-1)` (12 words) when `a != 0`; pushes nothing for `a == 0`.
    pub fn push_fq2_inv(a: &Fq2, out: &mut Vec<u64>) {
        if let Some(inv) = a.inverse() {
            push_fq2(&inv, out);
        }
    }

    /// Push `num / den` (12 words) when `den != 0`; pushes nothing for `den == 0`.
    pub fn push_fq2_div(num: &Fq2, den: &Fq2, out: &mut Vec<u64>) {
        if let Some(inv) = den.inverse() {
            push_fq2(&(*num * inv), out);
        }
    }

    /// Push `(is_qr, y)` (7 words) for nonzero `x`, where `y^2 == x` if `is_qr` else
    /// `y^2 == 11 * x`. Returns `Some(y)` when `x` is a square (including `x == 0`,
    /// which emits 0 words), else `None`.
    pub fn push_fq_sqrt(x: &Fq, out: &mut Vec<u64>) -> Option<Fq> {
        if x.is_zero() {
            return Some(Fq::ZERO);
        }
        if let Some(y) = x.sqrt() {
            out.push(1);
            push_fq(&y, out);
            Some(y)
        } else {
            let root = mul_fq_by_11(x).sqrt();
            assert!(
                root.is_some(),
                "11 is a quadratic non-residue in BLS12-381 Fq"
            );
            let y = root.unwrap_or_default();
            out.push(0);
            push_fq(&y, out);
            None
        }
    }

    /// Push `(is_qr, y)` (13 words) for nonzero `x`, where `y^2 == x` if `is_qr` else
    /// `y^2 == -(2 + u) * x`. Returns `Some(y)` when `x` is a square (including `x == 0`,
    /// which emits 0 words), else `None`.
    pub fn push_fq2_sqrt(x: &Fq2, out: &mut Vec<u64>) -> Option<Fq2> {
        if x.is_zero() {
            return Some(Fq2::ZERO);
        }
        if let Some(y) = x.sqrt() {
            out.push(1);
            push_fq2(&y, out);
            Some(y)
        } else {
            let root = mul_fq2_by_swu_z(x).sqrt();
            assert!(
                root.is_some(),
                "-(2 + u) is a quadratic non-residue in BLS12-381 Fq2"
            );
            let y = root.unwrap_or_default();
            out.push(0);
            push_fq2(&y, out);
            None
        }
    }

    /// Push `(is_qr, y)` (7 words) for `u != 0 && v != 0`, where `y^2 * v == u` if `is_qr`
    /// else `y^2 * v == 11 * u`. Emits 0 words if `u == 0` or `v == 0`.
    pub fn push_fq_sqrt_ratio_swu(u: &Fq, v: &Fq, out: &mut Vec<u64>) -> (bool, Fq) {
        if v.is_zero() {
            return (false, Fq::ZERO);
        }
        if u.is_zero() {
            return (true, Fq::ZERO);
        }
        let v_inv_opt = v.inverse();
        assert!(v_inv_opt.is_some(), "v is nonzero");
        let ratio = *u * v_inv_opt.unwrap_or_default();
        if let Some(y) = ratio.sqrt() {
            out.push(1);
            push_fq(&y, out);
            (true, y)
        } else {
            let root = mul_fq_by_11(&ratio).sqrt();
            assert!(
                root.is_some(),
                "11 is a quadratic non-residue in BLS12-381 Fq"
            );
            let y = root.unwrap_or_default();
            out.push(0);
            push_fq(&y, out);
            (false, y)
        }
    }

    /// Push `(is_qr, y)` (13 words) for `u != 0 && v != 0`, where `y^2 * v == u` if `is_qr`
    /// else `y^2 * v == -(2 + u) * u`. Emits 0 words if `u == 0` or `v == 0`.
    pub fn push_fq2_sqrt_ratio_swu(u: &Fq2, v: &Fq2, out: &mut Vec<u64>) -> (bool, Fq2) {
        if v.is_zero() {
            return (false, Fq2::ZERO);
        }
        if u.is_zero() {
            return (true, Fq2::ZERO);
        }
        let v_inv_opt = v.inverse();
        assert!(v_inv_opt.is_some(), "v is nonzero");
        let ratio = *u * v_inv_opt.unwrap_or_default();
        if let Some(y) = ratio.sqrt() {
            out.push(1);
            push_fq2(&y, out);
            (true, y)
        } else {
            let root = mul_fq2_by_swu_z(&ratio).sqrt();
            assert!(
                root.is_some(),
                "-(2 + u) is a quadratic non-residue in BLS12-381 Fq2"
            );
            let y = root.unwrap_or_default();
            out.push(0);
            push_fq2(&y, out);
            (false, y)
        }
    }

    /// Push affine `(x, y)` (12 words) when `!p.is_zero()`; emits 0 words for infinity.
    pub fn push_g1_into_affine(p: &G1Projective, out: &mut Vec<u64>) {
        if p.is_zero() {
            return;
        }
        let aff = p.into_affine();
        push_fq(&aff.x, out);
        push_fq(&aff.y, out);
    }

    /// Push affine `(x, y)` (24 words) when `!p.is_zero()`; emits 0 words for infinity.
    pub fn push_g2_into_affine(p: &G2Projective, out: &mut Vec<u64>) {
        if p.is_zero() {
            return;
        }
        let aff = p.into_affine();
        push_fq2(&aff.x, out);
        push_fq2(&aff.y, out);
    }

    /// Push G1 subgroup membership witness for a finite on-curve point `p`:
    /// - if `p in G1`: pushes `1` + `Q = [(|x| + 1)^(-1) mod r] p` (13 words) and returns `true`;
    /// - else: pushes `0` (1 word) and returns `false`.
    ///
    /// Emits 0 words and returns `true` for infinity.
    pub fn push_g1_subgroup_witness(p: &G1Affine, out: &mut Vec<u64>) -> bool {
        if p.infinity {
            return true;
        }
        if p.is_in_correct_subgroup_assuming_on_curve() {
            let q = p.mul_bigint(G1_SUBGROUP_COFACTOR_INV).into_affine();
            out.push(1);
            push_fq(&q.x, out);
            push_fq(&q.y, out);
            true
        } else {
            out.push(0);
            false
        }
    }

    #[inline]
    fn mul_fq2_by_nr(a: &Fq2) -> Fq2 {
        Fq2::new(a.c0 - a.c1, a.c0 + a.c1)
    }

    fn record_karabina_square_n(x: &mut Fq12, n: usize, out: &mut Vec<u64>) {
        let mut g2 = x.c1.c0;
        let mut g3 = x.c0.c2;
        let mut g4 = x.c0.c1;
        let mut g5 = x.c1.c2;

        for _ in 0..n {
            let s2 = g2.square();
            let s3 = g3.square();
            let t2 = mul_fq2_by_nr(&s3) + s2;
            let t3 = (g2 + g3).square() - s2 - s3;

            let s4 = g4.square();
            let s5 = g5.square();
            let t4 = mul_fq2_by_nr(&s5) + s4;
            let t5 = mul_fq2_by_nr(&((g4 + g5).square() - s4 - s5));

            g2 = (g2 + t5).double() + t5;
            g3 = (t4 - g3).double() + t4;
            g4 = (t2 - g4).double() + t2;
            g5 = (g5 + t3).double() + t3;
        }

        let g1 = if !g2.is_zero() {
            let g4_sq = g4.square();
            let g5_sq = g5.square();
            let num = mul_fq2_by_nr(&g5_sq) + g4_sq + g4_sq.double() - g3.double();
            let den = g2.double().double();
            let inv_opt = den.inverse();
            assert!(inv_opt.is_some(), "4 * g2 is nonzero");
            let q = num * inv_opt.unwrap_or_default();
            push_fq2(&q, out);
            q
        } else if !g3.is_zero() {
            let num = (g4 * g5).double();
            let inv_opt = g3.inverse();
            assert!(inv_opt.is_some(), "g3 is nonzero");
            let q = num * inv_opt.unwrap_or_default();
            push_fq2(&q, out);
            q
        } else {
            for _ in 0..n {
                x.cyclotomic_square_in_place();
            }
            return;
        };

        let g3_g4 = g3 * g4;
        let mut t = mul_fq2_by_nr(&(g1.square().double() + g2 * g5 - g3_g4 - g3_g4.double()));
        t.c0 += Fq::ONE;

        x.c0.c0 = t;
        x.c0.c1 = g4;
        x.c0.c2 = g3;
        x.c1.c0 = g2;
        x.c1.c1 = g1;
        x.c1.c2 = g5;
    }

    /// Record the Karabina decompression `Fq2` quotients consumed by guest
    /// `pairing::exp_by_abs_x(f)` (at most 36 words; 0 when degenerate).
    pub fn record_karabina_exp_by_abs_x(f: &Fq12, out: &mut Vec<u64>) {
        let mut acc = *f;
        acc.cyclotomic_square_in_place();
        acc *= f;
        for _ in 0..2 {
            acc.cyclotomic_square_in_place();
        }
        acc *= f;
        for _ in 0..3 {
            acc.cyclotomic_square_in_place();
        }
        acc *= f;
        record_karabina_square_n(&mut acc, 9, out);
        acc *= f;
        record_karabina_square_n(&mut acc, 32, out);
        acc *= f;
        record_karabina_square_n(&mut acc, 16, out);
    }

    #[inline]
    fn fq12_conj(mut x: Fq12) -> Fq12 {
        x.conjugate_in_place();
        x
    }

    /// Compute `(u, w)` witnessing `final_exponentiation(miller) != 1` for nonzero `miller`:
    /// `u in G_T \ {1}` and `w in G_{Phi_6}` satisfying `w^(p - x) * u * h == h^(p^6)`.
    pub fn compute_non_one_witness(miller: &Fq12) -> Option<(Fq12, Fq12)> {
        let miller_inv = miller.inverse()?;
        let conj_quot = miller.frobenius_map(6) * miller_inv;
        let easy = conj_quot.frobenius_map(2) * conj_quot;
        let final_out = Bls12_381::final_exponentiation(MillerLoopOutput(*miller))?.0;
        if final_out.is_one() {
            return None;
        }
        let gt_part = final_out.cyclotomic_exp(PAIRING_3K_INV_MOD_R);
        let easy_rem = easy * fq12_conj(gt_part);
        let root = easy_rem.cyclotomic_exp(ROOT_EXP);

        let frob_prod = miller.frobenius_map(2) * *miller;
        let valid = !gt_part.is_zero()
            && !gt_part.is_one()
            && gt_part.frobenius_map(4) * gt_part == gt_part.frobenius_map(2)
            && gt_part.cyclotomic_exp([ABS_X]) == fq12_conj(gt_part.frobenius_map(1))
            && !root.is_zero()
            && root.frobenius_map(4) * root == root.frobenius_map(2)
            && root.frobenius_map(1) * root.cyclotomic_exp([ABS_X]) * gt_part * frob_prod
                == fq12_conj(frob_prod);
        valid.then_some((gt_part, root))
    }

    /// Push a non-one pairing witness (`u`, Karabina hints for `u`, `w`, Karabina hints for `w`).
    pub fn push_pairing_non_one_witness(f: &Fq12, out: &mut Vec<u64>) {
        if f.is_zero() {
            return;
        }
        let witness = compute_non_one_witness(f);
        assert!(
            witness.is_some(),
            "non-one pairing witness requested for trivial or zero Miller output"
        );
        let (u, w) = witness.unwrap_or((Fq12::ZERO, Fq12::ZERO));
        push_fq12(&u, out);
        record_karabina_exp_by_abs_x(&u, out);
        push_fq12(&w, out);
        record_karabina_exp_by_abs_x(&w, out);
    }

    /// Push the EIP-2537 `0x0f` pairing witness for Miller loop output `f`.
    /// Emits 0 words when `f == 0`; otherwise `1 + w + karabina(w)` or `0 + u + karabina(u) + w + karabina(w)`.
    pub fn push_pairing_0x0f_witness(f: &Fq12, out: &mut Vec<u64>) {
        if f.is_zero() {
            return;
        }
        if let Some(w) = kzg_witnesses::compute_root(f) {
            out.push(1);
            push_fq12(&w, out);
            record_karabina_exp_by_abs_x(&w, out);
        } else {
            out.push(0);
            push_pairing_non_one_witness(f, out);
        }
    }

    fn remove_fp_padding(input: &[u8]) -> Option<&[u8; FP_LENGTH]> {
        if input.len() != PADDED_FP_LENGTH {
            return None;
        }
        let (padding, unpadded) = input.split_at(FP_PAD_BY);
        if padding.iter().any(|&b| b != 0) {
            return None;
        }
        unpadded.try_into().ok()
    }

    fn remove_g1_padding(input: &[u8]) -> Option<[&[u8; FP_LENGTH]; 2]> {
        if input.len() != PADDED_G1_LENGTH {
            return None;
        }
        Some([
            remove_fp_padding(&input[..PADDED_FP_LENGTH])?,
            remove_fp_padding(&input[PADDED_FP_LENGTH..PADDED_G1_LENGTH])?,
        ])
    }

    fn remove_g2_padding(input: &[u8]) -> Option<[&[u8; FP_LENGTH]; 4]> {
        if input.len() != PADDED_G2_LENGTH {
            return None;
        }
        Some([
            remove_fp_padding(&input[..PADDED_FP_LENGTH])?,
            remove_fp_padding(&input[PADDED_FP_LENGTH..2 * PADDED_FP_LENGTH])?,
            remove_fp_padding(&input[2 * PADDED_FP_LENGTH..3 * PADDED_FP_LENGTH])?,
            remove_fp_padding(&input[3 * PADDED_FP_LENGTH..PADDED_G2_LENGTH])?,
        ])
    }

    fn read_fq_bytes(bytes: &[u8; 48]) -> Option<Fq> {
        let chunks = bytes.as_chunks::<8>().0;
        let limbs = core::array::from_fn(|i| u64::from_be_bytes(chunks[5 - i]));
        if (limbs[0] | limbs[1] | limbs[2] | limbs[3] | limbs[4] | limbs[5]) == 0 {
            return Some(Fq::ZERO);
        }
        Fq::from_bigint(BigInt(limbs))
    }

    fn read_g1_no_subgroup(x: &[u8; 48], y: &[u8; 48]) -> Option<G1Affine> {
        let px = read_fq_bytes(x)?;
        let py = read_fq_bytes(y)?;
        if px.is_zero() && py.is_zero() {
            return Some(G1Affine::zero());
        }
        if py.square() != px.square() * px + g1::Config::COEFF_B {
            return None;
        }
        Some(G1Affine::new_unchecked(px, py))
    }

    fn read_g2_no_subgroup(
        x0: &[u8; 48],
        x1: &[u8; 48],
        y0: &[u8; 48],
        y1: &[u8; 48],
    ) -> Option<G2Affine> {
        let x = Fq2::new(read_fq_bytes(x0)?, read_fq_bytes(x1)?);
        let y = Fq2::new(read_fq_bytes(y0)?, read_fq_bytes(y1)?);
        if x.is_zero() && y.is_zero() {
            return Some(G2Affine::zero());
        }
        if y.square() != x.square() * x + g2::Config::COEFF_B {
            return None;
        }
        Some(G2Affine::new_unchecked(x, y))
    }

    fn read_scalar_mod_r(bytes: &[u8; 32]) -> [u64; 4] {
        let chunks = bytes.as_chunks::<8>().0;
        let mut k = core::array::from_fn(|i| u64::from_be_bytes(chunks[3 - i]));
        for _ in 0..2 {
            let mut ge = true;
            let mut i = 4;
            while i > 0 {
                i -= 1;
                if k[i] != FR_MODULUS[i] {
                    ge = k[i] > FR_MODULUS[i];
                    break;
                }
            }
            if ge {
                let mut borrow = 0u64;
                for j in 0..4 {
                    let (d1, b1) = k[j].overflowing_sub(FR_MODULUS[j]);
                    let (d2, b2) = d1.overflowing_sub(borrow);
                    k[j] = d2;
                    borrow = u64::from(b1) + u64::from(b2);
                }
            } else {
                break;
            }
        }
        k
    }

    fn canonical_fr(bytes: &[u8; 32]) -> Option<Fr> {
        let chunks = bytes.as_chunks::<8>().0;
        let limbs = core::array::from_fn(|i| u64::from_be_bytes(chunks[3 - i]));
        Fr::from_bigint(BigInt(limbs))
    }

    type Prepared = <Bls12_381 as Pairing>::G2Prepared;

    fn kzg_fixed_points() -> Option<&'static [Prepared; 2]> {
        static PREPARED: std::sync::OnceLock<Option<[Prepared; 2]>> = std::sync::OnceLock::new();
        PREPARED
            .get_or_init(|| {
                let tau = G2Affine::deserialize_compressed(&TRUSTED_SETUP_TAU_G2_BYTES[..]).ok()?;
                Some([(-G2Affine::generator()).into(), tau.into()])
            })
            .as_ref()
    }

    fn record_read_g1_compressed(bytes: &[u8; 48], out: &mut Vec<u64>) -> Option<G1Affine> {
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
            return x_bytes.iter().all(|&b| b == 0).then_some(G1Affine::zero());
        }
        let x = read_fq_bytes(&x_bytes)?;
        let rhs = x.square() * x + g1::Config::COEFF_B;
        let mut y = push_fq_sqrt(&rhs, out)?;
        if !y.is_zero() && is_lex_largest_fq(&y) != is_largest {
            y = -y;
        }
        let point = G1Affine::new_unchecked(x, y);
        push_g1_subgroup_witness(&point, out).then_some(point)
    }

    /// Record all BLS hints for one EIP-4844 `0x0a` point-evaluation call.
    pub fn record_kzg_input(input: &[u8], gas_limit: u64, out: &mut Vec<u64>) {
        if gas_limit < kzg_point_evaluation::GAS_COST || input.len() != 192 {
            return;
        }
        let versioned_hash = &input[..32];
        let Ok(commitment_bytes): Result<&[u8; 48], _> = input[96..144].try_into() else {
            return;
        };
        if kzg_to_versioned_hash(commitment_bytes) != versioned_hash {
            return;
        }
        let Ok(z_bytes): Result<&[u8; 32], _> = input[32..64].try_into() else {
            return;
        };
        let Ok(y_bytes): Result<&[u8; 32], _> = input[64..96].try_into() else {
            return;
        };
        let Ok(proof_bytes): Result<&[u8; 48], _> = input[144..192].try_into() else {
            return;
        };

        let Some(commitment) = record_read_g1_compressed(commitment_bytes, out) else {
            return;
        };
        let Some(proof) = record_read_g1_compressed(proof_bytes, out) else {
            return;
        };
        let (Some(z), Some(y)) = (canonical_fr(z_bytes), canonical_fr(y_bytes)) else {
            return;
        };

        let has_proof = !proof.infinity && !z.is_zero();
        let has_gen = !y.is_zero();
        if has_proof {
            let p = proof.into_group();
            let twice = p.double();
            let mut cur = twice + proof;
            push_g1_into_affine(&cur, out);
            for _ in 1..7 {
                cur += twice;
                push_g1_into_affine(&cur, out);
            }
        }
        let lhs = if !has_proof && !has_gen {
            commitment
        } else {
            let acc = commitment.into_group() + proof.mul_bigint(z.into_bigint())
                - G1Affine::generator().mul_bigint(y.into_bigint());
            push_g1_into_affine(&acc, out);
            acc.into_affine()
        };

        let Some([neg_g2, tau_g2]) = kzg_fixed_points() else {
            return;
        };
        let f = if lhs.infinity && proof.infinity {
            Fq12::ONE
        } else {
            Bls12_381::multi_miller_loop([lhs, proof], [neg_g2.clone(), tau_g2.clone()]).0
        };

        if let Some(w) = kzg_witnesses::compute_root(&f) {
            record_karabina_exp_by_abs_x(&w, out);
        } else if !f.is_zero() {
            push_pairing_non_one_witness(&f, out);
        }
    }

    /// Record all BLS hints for one EIP-2537 `0x0b` G1ADD call.
    pub fn record_g1_add_input(input: &[u8], gas_limit: u64, out: &mut Vec<u64>) {
        if G1_ADD_BASE_GAS_FEE > gas_limit || input.len() != G1_ADD_INPUT_LENGTH {
            return;
        }
        let Some([ax, ay]) = remove_g1_padding(&input[..PADDED_G1_LENGTH]) else {
            return;
        };
        let Some([bx, by]) = remove_g1_padding(&input[PADDED_G1_LENGTH..]) else {
            return;
        };
        let Some(p1) = read_g1_no_subgroup(ax, ay) else {
            return;
        };
        let Some(p2) = read_g1_no_subgroup(bx, by) else {
            return;
        };
        if p1.infinity || p2.infinity {
            return;
        }
        if p1.x == p2.x {
            if p1.y != p2.y || p1.y.is_zero() {
                return;
            }
            let x2 = p1.x.square();
            let num = x2.double() + x2;
            push_fq_div(&num, &p1.y.double(), out);
        } else {
            push_fq_div(&(p2.y - p1.y), &(p2.x - p1.x), out);
        }
    }

    /// Record all BLS hints for one EIP-2537 `0x0c` G1MSM call.
    pub fn record_g1_msm_input(input: &[u8], gas_limit: u64, out: &mut Vec<u64>) {
        let len = input.len();
        if len == 0 || !len.is_multiple_of(G1_MSM_INPUT_LENGTH) {
            return;
        }
        let k = len / G1_MSM_INPUT_LENGTH;
        if msm_required_gas(k, &DISCOUNT_TABLE_G1_MSM, G1_MSM_BASE_GAS_FEE) > gas_limit {
            return;
        }
        let mut points = Vec::with_capacity(k);
        let mut scalars = Vec::with_capacity(k);
        for i in 0..k {
            let start = i * G1_MSM_INPUT_LENGTH;
            let Some([x, y]) = remove_g1_padding(&input[start..start + PADDED_G1_LENGTH]) else {
                return;
            };
            let Ok(scalar_bytes): Result<&[u8; 32], _> =
                input[start + PADDED_G1_LENGTH..start + G1_MSM_INPUT_LENGTH].try_into()
            else {
                return;
            };
            let Some(point) = read_g1_no_subgroup(x, y) else {
                return;
            };
            if !point.infinity && !push_g1_subgroup_witness(&point, out) {
                return;
            }
            if point.infinity {
                continue;
            }
            let scalar = read_scalar_mod_r(scalar_bytes);
            if (scalar[0] | scalar[1] | scalar[2] | scalar[3]) == 0 {
                continue;
            }
            let Some(fr) = Fr::from_bigint(BigInt(scalar)) else {
                return;
            };
            points.push(point);
            scalars.push(fr);
        }
        if points.is_empty() {
            return;
        }
        if points.len() <= 64 {
            for p in &points {
                let p2 = p.into_group().double();
                let p3 = p2 + *p;
                let p5 = p3 + p2;
                let p7 = p5 + p2;
                push_g1_into_affine(&p3, out);
                push_g1_into_affine(&p5, out);
                push_g1_into_affine(&p7, out);
            }
        }
        let acc = G1Projective::msm_unchecked(&points, &scalars);
        push_g1_into_affine(&acc, out);
    }

    /// Record all BLS hints for one EIP-2537 `0x0d` G2ADD call.
    pub fn record_g2_add_input(input: &[u8], gas_limit: u64, out: &mut Vec<u64>) {
        if G2_ADD_BASE_GAS_FEE > gas_limit || input.len() != G2_ADD_INPUT_LENGTH {
            return;
        }
        let Some([ax0, ax1, ay0, ay1]) = remove_g2_padding(&input[..PADDED_G2_LENGTH]) else {
            return;
        };
        let Some([bx0, bx1, by0, by1]) = remove_g2_padding(&input[PADDED_G2_LENGTH..]) else {
            return;
        };
        let Some(p1) = read_g2_no_subgroup(ax0, ax1, ay0, ay1) else {
            return;
        };
        let Some(p2) = read_g2_no_subgroup(bx0, bx1, by0, by1) else {
            return;
        };
        if p1.infinity || p2.infinity {
            return;
        }
        if p1.x == p2.x {
            if p1.y != p2.y || p1.y.is_zero() {
                return;
            }
            let x2 = p1.x.square();
            let num = x2.double() + x2;
            push_fq2_div(&num, &p1.y.double(), out);
        } else {
            push_fq2_div(&(p2.y - p1.y), &(p2.x - p1.x), out);
        }
    }

    /// Record all BLS hints for one EIP-2537 `0x0e` G2MSM call.
    pub fn record_g2_msm_input(input: &[u8], gas_limit: u64, out: &mut Vec<u64>) {
        let len = input.len();
        if len == 0 || !len.is_multiple_of(G2_MSM_INPUT_LENGTH) {
            return;
        }
        let k = len / G2_MSM_INPUT_LENGTH;
        if msm_required_gas(k, &DISCOUNT_TABLE_G2_MSM, G2_MSM_BASE_GAS_FEE) > gas_limit {
            return;
        }
        let mut points = Vec::with_capacity(k);
        let mut scalars = Vec::with_capacity(k);
        for i in 0..k {
            let start = i * G2_MSM_INPUT_LENGTH;
            let Some([x0, x1, y0, y1]) = remove_g2_padding(&input[start..start + PADDED_G2_LENGTH])
            else {
                return;
            };
            let Ok(scalar_bytes): Result<&[u8; 32], _> =
                input[start + PADDED_G2_LENGTH..start + G2_MSM_INPUT_LENGTH].try_into()
            else {
                return;
            };
            let Some(point) = read_g2_no_subgroup(x0, x1, y0, y1) else {
                return;
            };
            if !point.infinity && !point.is_in_correct_subgroup_assuming_on_curve() {
                return;
            }
            if point.infinity {
                continue;
            }
            let scalar = read_scalar_mod_r(scalar_bytes);
            if (scalar[0] | scalar[1] | scalar[2] | scalar[3]) == 0 {
                continue;
            }
            let Some(fr) = Fr::from_bigint(BigInt(scalar)) else {
                return;
            };
            points.push(point);
            scalars.push(fr);
        }
        if points.is_empty() {
            return;
        }
        if points.len() <= 32 {
            for p in &points {
                let p2 = p.into_group().double();
                let p3 = p2 + *p;
                let p5 = p3 + p2;
                let p7 = p5 + p2;
                push_g2_into_affine(&p3, out);
                push_g2_into_affine(&p5, out);
                push_g2_into_affine(&p7, out);
            }
        }
        let acc = G2Projective::msm_unchecked(&points, &scalars);
        push_g2_into_affine(&acc, out);
    }

    /// Record all BLS hints for one EIP-2537 `0x0f` PAIRING call.
    pub fn record_pairing_input(input: &[u8], gas_limit: u64, out: &mut Vec<u64>) {
        let len = input.len();
        if len == 0 || !len.is_multiple_of(PAIRING_INPUT_LENGTH) {
            return;
        }
        let k = len / PAIRING_INPUT_LENGTH;
        let required_gas = u64::try_from(k)
            .ok()
            .and_then(|n| n.checked_mul(PAIRING_MULTIPLIER_BASE))
            .and_then(|g| g.checked_add(PAIRING_OFFSET_BASE));
        if required_gas.is_none_or(|g| g > gas_limit) {
            return;
        }
        // REVM checks all pair padding eagerly before invoking `bls12_381_pairing_check`.
        let mut unpadded = Vec::with_capacity(k);
        for i in 0..k {
            let base = i * PAIRING_INPUT_LENGTH;
            let Some(g1) = remove_g1_padding(&input[base..base + PADDED_G1_LENGTH]) else {
                return;
            };
            let Some(g2) =
                remove_g2_padding(&input[base + PADDED_G1_LENGTH..base + PAIRING_INPUT_LENGTH])
            else {
                return;
            };
            unpadded.push((g1, g2));
        }

        let mut g1s = Vec::with_capacity(k);
        let mut g2s = Vec::with_capacity(k);
        for ([gx, gy], [qx0, qx1, qy0, qy1]) in unpadded {
            let g1_zero = gx.iter().all(|&b| b == 0) && gy.iter().all(|&b| b == 0);
            let g2_zero = qx0.iter().all(|&b| b == 0)
                && qx1.iter().all(|&b| b == 0)
                && qy0.iter().all(|&b| b == 0)
                && qy1.iter().all(|&b| b == 0);
            if g1_zero || g2_zero {
                if !g1_zero {
                    let Some(p) = read_g1_no_subgroup(gx, gy) else {
                        return;
                    };
                    if !push_g1_subgroup_witness(&p, out) {
                        return;
                    }
                }
                if !g2_zero {
                    let Some(q) = read_g2_no_subgroup(qx0, qx1, qy0, qy1) else {
                        return;
                    };
                    if !q.is_in_correct_subgroup_assuming_on_curve() {
                        return;
                    }
                }
                continue;
            }
            let Some(p) = read_g1_no_subgroup(gx, gy) else {
                return;
            };
            if !push_g1_subgroup_witness(&p, out) {
                return;
            }
            let Some(q) = read_g2_no_subgroup(qx0, qx1, qy0, qy1) else {
                return;
            };
            if !q.is_in_correct_subgroup_assuming_on_curve() {
                return;
            }
            g1s.push(p);
            g2s.push(q);
        }

        if g1s.is_empty() {
            return;
        }
        let f = Bls12_381::multi_miller_loop(&g1s, &g2s).0;
        push_pairing_0x0f_witness(&f, out);
    }

    fn eval_poly<F: Field>(coeffs: &[F], x: F) -> F {
        let mut acc = F::ZERO;
        for &c in coeffs.iter().rev() {
            acc = acc * x + c;
        }
        acc
    }

    /// Record all BLS hints for one EIP-2537 `0x10` MAP_FP_TO_G1 call.
    pub fn record_map_fp_to_g1_input(input: &[u8], gas_limit: u64, out: &mut Vec<u64>) {
        if MAP_FP_TO_G1_BASE_GAS_FEE > gas_limit || input.len() != PADDED_FP_LENGTH {
            return;
        }
        let Some(fp_bytes) = remove_fp_padding(input) else {
            return;
        };
        let Some(u) = read_fq_bytes(fp_bytes) else {
            return;
        };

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
        let (is_qr, _) = push_fq_sqrt_ratio_swu(&num_gx1, &div3, out);

        // Mirror `map::map_fp_to_g1`: at an isogeny pole the guest yields infinity
        // and skips affine normalization, whereas arkworks `WBMap` leaves zero
        // denominators uninverted and returns off-curve `(0, 0)`.
        let num_x = if is_qr { num_x1 } else { zeta_u2 * num_x1 };
        let Some(div_inv) = div.inverse() else {
            return;
        };
        let x_swu = num_x * div_inv;
        let iso = &g1::Config::ISOGENY_MAP;
        if eval_poly(iso.x_map_denominator, x_swu).is_zero()
            || eval_poly(iso.y_map_denominator, x_swu).is_zero()
        {
            return;
        }

        let Ok(mapped) = WBMap::<g1::Config>::map_to_curve(u) else {
            return;
        };
        if mapped.is_zero() || !mapped.is_on_curve() {
            return;
        }
        let cleared = mapped.mul_bigint([ABS_X]) + mapped;
        push_g1_into_affine(&cleared, out);
    }

    /// Record all BLS hints for one EIP-2537 `0x11` MAP_FP2_TO_G2 call.
    pub fn record_map_fp2_to_g2_input(input: &[u8], gas_limit: u64, out: &mut Vec<u64>) {
        if MAP_FP2_TO_G2_BASE_GAS_FEE > gas_limit || input.len() != PADDED_FP2_LENGTH {
            return;
        }
        let Some(c0) = remove_fp_padding(&input[..PADDED_FP_LENGTH]) else {
            return;
        };
        let Some(c1) = remove_fp_padding(&input[PADDED_FP_LENGTH..PADDED_FP2_LENGTH]) else {
            return;
        };
        let (Some(u0), Some(u1)) = (read_fq_bytes(c0), read_fq_bytes(c1)) else {
            return;
        };
        let u = Fq2::new(u0, u1);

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
        let (is_qr, _) = push_fq2_sqrt_ratio_swu(&num_gx1, &div3, out);

        let num_x = if is_qr { num_x1 } else { zeta_u2 * num_x1 };
        let Some(div_inv) = div.inverse() else {
            return;
        };
        let x_swu = num_x * div_inv;
        let iso = &g2::Config::ISOGENY_MAP;
        if eval_poly(iso.x_map_denominator, x_swu).is_zero()
            || eval_poly(iso.y_map_denominator, x_swu).is_zero()
        {
            return;
        }

        let Ok(mapped) = WBMap::<g2::Config>::map_to_curve(u) else {
            return;
        };
        if mapped.is_zero() || !mapped.is_on_curve() {
            return;
        }
        let cleared = mapped.clear_cofactor().into_group();
        push_g2_into_affine(&cleared, out);
    }
}

#[cfg(not(all(target_arch = "riscv64", target_os = "none")))]
pub use host_emit::{
    compute_non_one_witness, push_fq, push_fq12, push_fq2, push_fq2_div, push_fq2_inv,
    push_fq2_sqrt, push_fq2_sqrt_ratio_swu, push_fq_div, push_fq_inv, push_fq_sqrt,
    push_fq_sqrt_ratio_swu, push_g1_into_affine, push_g1_subgroup_witness, push_g2_into_affine,
    push_pairing_0x0f_witness, push_pairing_non_one_witness, record_g1_add_input,
    record_g1_msm_input, record_g2_add_input, record_g2_msm_input, record_karabina_exp_by_abs_x,
    record_kzg_input, record_map_fp2_to_g2_input, record_map_fp_to_g1_input, record_pairing_input,
};

#[cfg(all(feature = "std", not(all(target_arch = "riscv64", target_os = "none"))))]
pub use host::compute_for_block;

#[cfg(all(feature = "std", not(all(target_arch = "riscv64", target_os = "none"))))]
mod host {
    use super::host_emit::{
        record_g1_add_input, record_g1_msm_input, record_g2_add_input, record_g2_msm_input,
        record_kzg_input, record_map_fp2_to_g2_input, record_map_fp_to_g1_input,
        record_pairing_input,
    };
    use alloc::vec::Vec;
    use alloy_primitives::{Address, Bytes};
    use reth_ethereum_primitives::Block;
    use reth_evm::revm::{
        context_interface::ContextTr,
        interpreter::{interpreter::EthInterpreter, CallInputs, CallOutcome},
        precompile::{
            bls12_381_const::{
                G1_ADD_ADDRESS, G1_MSM_ADDRESS, G2_ADD_ADDRESS, G2_MSM_ADDRESS,
                MAP_FP2_TO_G2_ADDRESS, MAP_FP_TO_G1_ADDRESS, PAIRING_ADDRESS,
            },
            kzg_point_evaluation,
        },
        Inspector,
    };
    use stateless::{
        validation::StatelessValidationError, ExecutionWitness, UncompressedPublicKey,
    };

    fn is_tracked_precompile(addr: Address) -> bool {
        matches!(
            addr,
            kzg_point_evaluation::ADDRESS
                | G1_ADD_ADDRESS
                | G1_MSM_ADDRESS
                | G2_ADD_ADDRESS
                | G2_MSM_ADDRESS
                | PAIRING_ADDRESS
                | MAP_FP_TO_G1_ADDRESS
                | MAP_FP2_TO_G2_ADDRESS
        )
    }

    struct BlsHintCollector {
        pending: Vec<Option<(Address, u64, Bytes)>>,
        hints: Vec<u64>,
    }

    impl<CTX> Inspector<CTX, EthInterpreter> for BlsHintCollector
    where
        CTX: ContextTr,
    {
        fn call(&mut self, context: &mut CTX, inputs: &mut CallInputs) -> Option<CallOutcome> {
            let captured = is_tracked_precompile(inputs.bytecode_address).then(|| {
                (
                    inputs.bytecode_address,
                    inputs.gas_limit,
                    inputs.input.bytes(context),
                )
            });
            self.pending.push(captured);
            None
        }

        fn call_end(&mut self, _context: &mut CTX, inputs: &CallInputs, outcome: &mut CallOutcome) {
            let Some(Some((addr, gas_limit, input))) = self.pending.pop() else {
                return;
            };
            if !outcome.was_precompile_called || inputs.bytecode_address != addr {
                return;
            }
            match addr {
                kzg_point_evaluation::ADDRESS => {
                    record_kzg_input(&input, gas_limit, &mut self.hints);
                }
                G1_ADD_ADDRESS => record_g1_add_input(&input, gas_limit, &mut self.hints),
                G1_MSM_ADDRESS => record_g1_msm_input(&input, gas_limit, &mut self.hints),
                G2_ADD_ADDRESS => record_g2_add_input(&input, gas_limit, &mut self.hints),
                G2_MSM_ADDRESS => record_g2_msm_input(&input, gas_limit, &mut self.hints),
                PAIRING_ADDRESS => record_pairing_input(&input, gas_limit, &mut self.hints),
                MAP_FP_TO_G1_ADDRESS => {
                    record_map_fp_to_g1_input(&input, gas_limit, &mut self.hints);
                }
                MAP_FP2_TO_G2_ADDRESS => {
                    record_map_fp2_to_g2_input(&input, gas_limit, &mut self.hints);
                }
                _ => {}
            }
        }
    }

    /// Execute `block` natively over `witness` under `chain_spec` and return the
    /// logical BLS12-381 hint word stream in exact guest execution order.
    pub fn compute_for_block(
        block: &Block,
        signers: &[UncompressedPublicKey],
        witness: &ExecutionWitness,
        chain_spec: &crate::ChainSpec,
    ) -> Result<Vec<u64>, StatelessValidationError> {
        let mut collector = BlsHintCollector {
            pending: Vec::new(),
            hints: Vec::new(),
        };
        crate::advice::run_block_with_inspector(
            block,
            signers,
            witness,
            chain_spec,
            &mut collector,
        )?;
        Ok(collector.hints)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;
    use ark_bls12_381::{g1, g2, Bls12_381, Fr, G1Affine, G1Projective, G2Projective};
    use ark_ec::{
        hashing::curve_maps::{swu::SWUConfig, wb::WBConfig},
        pairing::{MillerLoopOutput, Pairing},
        AffineRepr, CurveGroup, PrimeGroup,
    };
    use ark_ff::{Field, One, Zero};

    // keep: (x) stream boundary, segment repetition, EOF abort, and exact-consumption enforcement for BLS hints and KZG witnesses
    #[test]
    fn stream_pops_and_aborts_on_eof() {
        use crate::advice::{kzg_witnesses, KzgWitness};

        load(vec![10, 20, 30, 40]);
        assert_eq!(remaining(), 4);
        assert_eq!(pop_word(), 10);
        assert!(!is_exhausted());
        assert!(std::panic::catch_unwind(assert_exhausted).is_err());
        assert_eq!(pop_words::<3>(), [20, 30, 40]);
        assert_exhausted();
        assert_eq!(remaining(), 0);
        assert!(std::panic::catch_unwind(pop_word).is_err());

        let sec = HintSection {
            pool: vec![7, 8, 9],
            segments: vec![
                HintSegment {
                    start: 0,
                    len: 2,
                    reps: 2,
                },
                HintSegment {
                    start: 2,
                    len: 1,
                    reps: 1,
                },
            ],
        };
        load_section(sec);
        assert_eq!(remaining(), 5);
        assert_eq!(pop_words::<2>(), [7, 8]);
        assert!(!is_exhausted());
        assert!(std::panic::catch_unwind(assert_exhausted).is_err());
        assert_eq!(pop_words::<2>(), [7, 8]);
        assert!(!is_exhausted());
        assert!(std::panic::catch_unwind(assert_exhausted).is_err());
        assert_eq!(pop_word(), 9);
        assert_exhausted();

        kzg_witnesses::load(Vec::new());
        kzg_witnesses::assert_exhausted();
        kzg_witnesses::load(vec![KzgWitness::absent(), KzgWitness::root([[1; 6]; 12])]);
        assert!(!kzg_witnesses::is_exhausted());
        assert!(std::panic::catch_unwind(kzg_witnesses::assert_exhausted).is_err());
        assert!(kzg_witnesses::next().is_some());
        assert!(!kzg_witnesses::is_exhausted());
        assert!(std::panic::catch_unwind(kzg_witnesses::assert_exhausted).is_err());
        assert!(kzg_witnesses::next().is_some());
        kzg_witnesses::assert_exhausted();
    }

    // keep: (x) canonical Fq range checks and arkworks-oracle verification of non-residue scaling, non-one witness order, and G1 subgroup preimage
    #[test]
    fn canonical_checks_non_residue_mul_and_pairing_witnesses() {
        assert!(is_canonical_fq(&[0; 6]));
        let mut p_minus_1 = FQ_MODULUS;
        p_minus_1[0] -= 1;
        assert!(is_canonical_fq(&p_minus_1));
        assert!(!is_canonical_fq(&FQ_MODULUS));
        assert!(!is_canonical_fq(&[u64::MAX; 6]));

        let x_fq = Fq::from(123_456_789_u64);
        assert_eq!(
            mul_fq_by_11(&x_fq),
            x_fq * <g1::Config as WBConfig>::IsogenousCurve::ZETA
        );
        let x_fq2 = Fq2::new(Fq::from(19u64), Fq::from(37u64));
        assert_eq!(
            mul_fq2_by_swu_z(&x_fq2),
            x_fq2 * <g2::Config as WBConfig>::IsogenousCurve::ZETA
        );

        let g1_pt = (G1Projective::generator() * Fr::from(7u64)).into_affine();
        let g2_pt = (G2Projective::generator() * Fr::from(11u64)).into_affine();
        let f_non_one = Bls12_381::multi_miller_loop([g1_pt], [g2_pt]).0;
        assert!(
            !Bls12_381::final_exponentiation(MillerLoopOutput(f_non_one))
                .expect("final exp")
                .0
                .is_one()
        );
        let (u, w) = compute_non_one_witness(&f_non_one).expect("non-one witness");
        assert!(!u.is_one());
        assert_eq!(u.pow(Fr::MODULUS), Fq12::ONE);
        let h = f_non_one.frobenius_map(2) * f_non_one;
        assert_eq!(
            w.frobenius_map(1) * w.pow([crate::advice::kzg_witnesses::ABS_X]) * u * h,
            h.frobenius_map(6)
        );

        let f_one = Bls12_381::multi_miller_loop([g1_pt, -g1_pt], [g2_pt, g2_pt]).0;
        assert!(Bls12_381::final_exponentiation(MillerLoopOutput(f_one))
            .expect("trivial final exp")
            .0
            .is_one());
        assert!(compute_non_one_witness(&f_one).is_none());

        let mut words = Vec::new();
        assert!(push_g1_subgroup_witness(&g1_pt, &mut words));
        load(words);
        assert_eq!(pop_word(), 1);
        let q = G1Affine::new_unchecked(pop_fq(), pop_fq());
        assert_exhausted();
        assert!(q.is_on_curve());
        assert!(q.mul_bigint(Fr::MODULUS).is_zero());
        let reconstructed = (q.mul_bigint([crate::advice::kzg_witnesses::ABS_X]) + q).into_affine();
        assert_eq!(reconstructed, g1_pt);
    }
}
