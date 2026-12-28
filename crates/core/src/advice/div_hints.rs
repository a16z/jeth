#![expect(
    clippy::inline_always,
    reason = "Hot guest hint-stream and limb helpers must inline into rv64-guest hooks."
)]

//! Untrusted EVM division-family hints (`DIV`, `SDIV`, `MOD`, `SMOD`, `ADDMOD`,
//! `MULMOD`), carried in JEF containers under `FLAG_DIV_HINTS`.
//!
//! Host and guest share the exact unhinted fast-path predicates below so the
//! logical `u64` stream carries no per-op tags. Every popped hint word is verified
//! locally in `crates/rv64-guest/src/div_mulmod.rs` with zero fallback.

use alloc::vec;
use alloc::vec::Vec;

/// Two's-complement minimum signed 256-bit integer (`-2^255`).
pub const MIN_NEGATIVE_LIMBS: [u64; 4] = [0, 0, 0, 1u64 << 63];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct HintSegment {
    pub(crate) start: usize,
    pub(crate) len: usize,
    pub(crate) reps: usize,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct HintSection {
    pub(crate) pool: Vec<u64>,
    pub(crate) segments: Vec<HintSegment>,
}

impl HintSection {
    pub(crate) fn from_flat(words: Vec<u64>) -> Self {
        if words.is_empty() {
            return Self::default();
        }
        let len = words.len();
        Self {
            pool: words,
            segments: vec![HintSegment {
                start: 0,
                len,
                reps: 1,
            }],
        }
    }
}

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
        assert!(!self.borrowed.get(), "reentrant div hint stream borrow");
        self.borrowed.set(true);
        struct Reset<'a>(&'a core::cell::Cell<bool>);
        impl Drop for Reset<'_> {
            #[inline(always)]
            fn drop(&mut self) {
                self.0.set(false);
            }
        }
        let _reset = Reset(&self.borrowed);
        // SAFETY: `self.borrowed` prevents any re-entrant access (`load_section`,
        // `with_popped_slice`, `is_exhausted`, `remaining`) until `_reset` drops
        // after `f` returns; bare-metal RV64 is single-hart with no interrupts and
        // hosted builds keep `STREAM` thread-local.
        unsafe { f(&mut *self.inner.get()) }
    }
}

#[cfg(not(all(target_arch = "riscv64", target_os = "none")))]
std::thread_local! {
    static STREAM: BareMetalStream = const { BareMetalStream::new() };
}

#[cfg(all(target_arch = "riscv64", target_os = "none"))]
// SAFETY: The bare-metal RV64 guest is single-hart with no threads or interrupts;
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
            // SAFETY: `container::read_div_hints` and `HintSection::from_flat` enforce
            // `first.start + first.len <= pool.len()` and `first.reps >= 1`.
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

/// Replace the queued division hints for the upcoming block run.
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
        "div hint stream EOF"
    );
    let seg = stream.section.segments[next_idx];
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

/// Pop `count` (`1 <= count <= MAX`) consecutive hint words and pass them as a
/// slice to `f`, holding exclusive access to the stream for the duration of `f`.
/// Aborts on invalid `count`, re-entrant stream access, or EOF.
#[inline(always)]
pub fn with_popped_slice<const MAX: usize, R>(count: usize, f: impl FnOnce(&[u64]) -> R) -> R {
    assert!(count > 0 && count <= MAX, "invalid div hint pop count");
    with_stream(|stream| {
        let mut buf = [core::mem::MaybeUninit::<u64>::uninit(); MAX];
        let ptr = stream.ptr;
        let avail_words = (stream.end.addr() - ptr.addr()) / core::mem::size_of::<u64>();
        let data_ptr = if avail_words >= count {
            // SAFETY: `1 <= count <= MAX` and `avail_words >= count` guarantee
            // `ptr..ptr + count` lies within the live pool slice, `stream.ptr` is
            // advanced before forming the slice, and exclusive stream access prevents
            // `load_section` from mutating or dropping `stream.section.pool` during `f`.
            unsafe {
                stream.ptr = ptr.add(count);
            }
            ptr
        } else {
            fill_words_slow(stream, &mut buf[..count]);
            buf.as_ptr().cast::<u64>()
        };
        // SAFETY: Both branches produce `count` initialized `u64`s live across `f`
        // (either in `stream.section.pool` while exclusive stream access is held,
        // or in `buf`).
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
    assert!(is_exhausted(), "unconsumed div hints remaining");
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

/// Index `k in 0..=3` of the highest nonzero limb of nonzero `x`.
#[inline(always)]
pub fn top_limb(x: &[u64; 4]) -> usize {
    if x[3] != 0 {
        3
    } else if x[2] != 0 {
        2
    } else {
        usize::from(x[1] != 0)
    }
}

#[inline(always)]
pub fn is_zero(x: &[u64; 4]) -> bool {
    (x[0] | x[1] | x[2] | x[3]) == 0
}

#[inline(always)]
pub fn is_one_limb(x: &[u64; 4]) -> bool {
    (x[1] | x[2] | x[3]) == 0
}

#[inline(always)]
pub fn is_one(x: &[u64; 4]) -> bool {
    x[0] == 1 && is_one_limb(x)
}

#[inline(always)]
pub fn eq_limbs(a: &[u64; 4], b: &[u64; 4]) -> bool {
    ((a[0] ^ b[0]) | (a[1] ^ b[1]) | (a[2] ^ b[2]) | (a[3] ^ b[3])) == 0
}

#[inline(always)]
pub fn lt_limbs(a: &[u64; 4], b: &[u64; 4]) -> bool {
    if a[3] != b[3] {
        return a[3] < b[3];
    }
    if a[2] != b[2] {
        return a[2] < b[2];
    }
    if a[1] != b[1] {
        return a[1] < b[1];
    }
    a[0] < b[0]
}

#[inline(always)]
pub fn add4(a: &[u64; 4], b: &[u64; 4]) -> ([u64; 4], bool) {
    let (l0, c0) = a[0].overflowing_add(b[0]);
    let (t1, c1a) = a[1].overflowing_add(b[1]);
    let (l1, c1b) = t1.overflowing_add(u64::from(c0));
    let c1 = c1a | c1b;
    let (t2, c2a) = a[2].overflowing_add(b[2]);
    let (l2, c2b) = t2.overflowing_add(u64::from(c1));
    let c2 = c2a | c2b;
    let (t3, c3a) = a[3].overflowing_add(b[3]);
    let (l3, c3b) = t3.overflowing_add(u64::from(c2));
    ([l0, l1, l2, l3], c3a | c3b)
}

#[inline(always)]
pub fn sub4(a: &[u64; 4], b: &[u64; 4]) -> ([u64; 4], bool) {
    let (l0, b0) = a[0].overflowing_sub(b[0]);
    let (t1, b1a) = a[1].overflowing_sub(b[1]);
    let (l1, b1b) = t1.overflowing_sub(u64::from(b0));
    let b1 = b1a | b1b;
    let (t2, b2a) = a[2].overflowing_sub(b[2]);
    let (l2, b2b) = t2.overflowing_sub(u64::from(b1));
    let b2 = b2a | b2b;
    let (t3, b3a) = a[3].overflowing_sub(b[3]);
    let (l3, b3b) = t3.overflowing_sub(u64::from(b2));
    ([l0, l1, l2, l3], b3a | b3b)
}

/// Exact `x * y` for 4-limb `x` and 1-limb `y`, returning `(low_4_limbs, limb_4)`.
#[inline(always)]
pub fn mul_4x1(x: &[u64; 4], y: u64) -> ([u64; 4], u64) {
    let y = u128::from(y);
    let t0 = u128::from(x[0]) * y;
    let t1 = u128::from(x[1]) * y + (t0 >> 64);
    let t2 = u128::from(x[2]) * y + (t1 >> 64);
    let t3 = u128::from(x[3]) * y + (t2 >> 64);
    (
        [t0 as u64, t1 as u64, t2 as u64, t3 as u64],
        (t3 >> 64) as u64,
    )
}

/// Exact `x * y` for 3-limb `x` and 2-limb `y`, returning `(low_4_limbs, limb_4)`.
///
/// Row-by-row accumulation keeps every intermediate `<= (2^64 - 1)^2 + 2*(2^64 - 1) = 2^128 - 1`.
#[inline(always)]
pub fn mul_3x2(x: [u64; 3], y: [u64; 2]) -> ([u64; 4], u64) {
    let y0 = u128::from(y[0]);
    let r0 = u128::from(x[0]) * y0;
    let r1 = u128::from(x[1]) * y0 + (r0 >> 64);
    let r2 = u128::from(x[2]) * y0 + (r1 >> 64);
    let p0 = r0 as u64;
    let p1_init = r1 as u64;
    let p2_init = r2 as u64;
    let p3_init = (r2 >> 64) as u64;

    let y1 = u128::from(y[1]);
    let s1 = u128::from(x[0]) * y1 + u128::from(p1_init);
    let s2 = u128::from(x[1]) * y1 + u128::from(p2_init) + (s1 >> 64);
    let s3 = u128::from(x[2]) * y1 + u128::from(p3_init) + (s2 >> 64);
    ([p0, s1 as u64, s2 as u64, s3 as u64], (s3 >> 64) as u64)
}

/// Unhinted fast paths shared by `DIV`, `SDIV`, `MOD`, and `SMOD` (after sign
/// normalization for signed opcodes). Returns `Some((q, r))` when zero hint
/// words are emitted/consumed.
#[inline(always)]
pub fn div_rem_fast(a: &[u64; 4], b: &[u64; 4]) -> Option<([u64; 4], [u64; 4])> {
    if is_one_limb(b) {
        let b0 = b[0];
        if b0 == 0 {
            return Some(([0; 4], [0; 4]));
        }
        if b0 == 1 {
            return Some((*a, [0; 4]));
        }
        if is_one_limb(a) {
            return Some(([a[0] / b0, 0, 0, 0], [a[0] % b0, 0, 0, 0]));
        }
        return None;
    }
    if lt_limbs(a, b) {
        return Some(([0; 4], *a));
    }
    None
}

/// Result of [`addmod_fast`]: either the exact remainder (0 hint words) or the
/// precomputed `(a + b) mod 2^256` and carry bit for the hinted path.
pub enum AddModFast {
    Done([u64; 4]),
    Hinted { sum: [u64; 4], carry: bool },
}

/// Unhinted fast paths for `ADDMOD`, shared between host collector and guest.
#[inline(always)]
pub fn addmod_fast(a: &[u64; 4], b: &[u64; 4], m: &[u64; 4]) -> AddModFast {
    if is_one_limb(m) {
        let m0 = m[0];
        if m0 <= 1 {
            return AddModFast::Done([0; 4]);
        }
        if is_one_limb(a) && is_one_limb(b) {
            let (s0, c0) = a[0].overflowing_add(b[0]);
            let r0 = if c0 {
                let ra = a[0] % m0;
                let rb = b[0] % m0;
                let (sr, cr) = ra.overflowing_add(rb);
                if cr || sr >= m0 {
                    sr.wrapping_sub(m0)
                } else {
                    sr
                }
            } else {
                s0 % m0
            };
            return AddModFast::Done([r0, 0, 0, 0]);
        }
    }
    let (sum, carry) = add4(a, b);
    if carry {
        // When `a + b = 2^256 + sum` and `sum < m`, `diff = 2^256 + sum - m`.
        let (diff, borrow) = sub4(&sum, m);
        if borrow && lt_limbs(&diff, m) {
            return AddModFast::Done(diff);
        }
    } else {
        if lt_limbs(&sum, m) {
            return AddModFast::Done(sum);
        }
        let (diff, _) = sub4(&sum, m);
        if lt_limbs(&diff, m) {
            return AddModFast::Done(diff);
        }
    }
    AddModFast::Hinted { sum, carry }
}

/// Unhinted fast paths for `MULMOD`, shared between host collector and guest.
#[inline(always)]
pub fn mulmod_fast(a: &[u64; 4], b: &[u64; 4], m: &[u64; 4]) -> Option<[u64; 4]> {
    if is_one_limb(m) {
        let m0 = m[0];
        if m0 <= 1 || is_zero(a) || is_zero(b) {
            return Some([0; 4]);
        }
        if is_one_limb(a) && is_one_limb(b) {
            let prod = u128::from(a[0]) * u128::from(b[0]);
            let r0 = if (prod >> 64) == 0 {
                (prod as u64) % m0
            } else {
                (prod % u128::from(m0)) as u64
            };
            return Some([r0, 0, 0, 0]);
        }
        return None;
    }
    if (a[3] == 0 && (a[0] | a[1] | a[2]) == 0) || (b[3] == 0 && (b[0] | b[1] | b[2]) == 0) {
        return Some([0; 4]);
    }
    None
}

#[inline(always)]
fn neg_limbs(x: &[u64; 4]) -> [u64; 4] {
    let (l0, b0) = 0u64.overflowing_sub(x[0]);
    let (t1, b1a) = 0u64.overflowing_sub(x[1]);
    let (l1, b1b) = t1.overflowing_sub(u64::from(b0));
    let b1 = b1a | b1b;
    let (t2, b2a) = 0u64.overflowing_sub(x[2]);
    let (l2, b2b) = t2.overflowing_sub(u64::from(b1));
    let b2 = b2a | b2b;
    let l3 = 0u64.wrapping_sub(x[3]).wrapping_sub(u64::from(b2));
    [l0, l1, l2, l3]
}

#[inline(always)]
fn abs_limbs(x: &[u64; 4]) -> [u64; 4] {
    if (x[3] >> 63) != 0 {
        neg_limbs(x)
    } else {
        *x
    }
}

/// Mirror `revm-interpreter`'s `i256_div` pre-division guards: returns `None`
/// when `i256_div` returns before invoking unsigned division.
#[inline(always)]
pub fn i256_div_to_unsigned(first: &[u64; 4], second: &[u64; 4]) -> Option<([u64; 4], [u64; 4])> {
    if is_zero(second) {
        return None;
    }
    let b = abs_limbs(second);
    let a = abs_limbs(first);
    if eq_limbs(&a, &MIN_NEGATIVE_LIMBS) && is_one(&b) {
        return None;
    }
    Some((a, b))
}

/// Mirror `revm-interpreter`'s `i256_mod` pre-remainder guards: returns `None`
/// when `i256_mod` returns before invoking unsigned remainder.
#[inline(always)]
pub fn i256_mod_to_unsigned(first: &[u64; 4], second: &[u64; 4]) -> Option<([u64; 4], [u64; 4])> {
    if is_zero(first) || is_zero(second) {
        return None;
    }
    Some((abs_limbs(first), abs_limbs(second)))
}

#[cfg(not(all(target_arch = "riscv64", target_os = "none")))]
pub fn push_div_rem_hints(a: &[u64; 4], b: &[u64; 4], out: &mut Vec<u64>) {
    use alloy_primitives::U256;
    if div_rem_fast(a, b).is_some() {
        return;
    }
    let top = top_limb(b);
    let quot = U256::from_limbs(*a) / U256::from_limbs(*b);
    let q_limbs = quot.as_limbs();
    let count = 4 - top;
    debug_assert!(q_limbs[count..].iter().all(|&w| w == 0));
    out.extend_from_slice(&q_limbs[..count]);
}

#[cfg(not(all(target_arch = "riscv64", target_os = "none")))]
pub fn push_sdiv_hints(first: &[u64; 4], second: &[u64; 4], out: &mut Vec<u64>) {
    if let Some((a, b)) = i256_div_to_unsigned(first, second) {
        push_div_rem_hints(&a, &b, out);
    }
}

#[cfg(not(all(target_arch = "riscv64", target_os = "none")))]
pub fn push_smod_hints(first: &[u64; 4], second: &[u64; 4], out: &mut Vec<u64>) {
    if let Some((a, b)) = i256_mod_to_unsigned(first, second) {
        push_div_rem_hints(&a, &b, out);
    }
}

#[cfg(not(all(target_arch = "riscv64", target_os = "none")))]
pub fn push_addmod_hints(a: &[u64; 4], b: &[u64; 4], m: &[u64; 4], out: &mut Vec<u64>) {
    use alloy_primitives::{U256, U512};
    if let AddModFast::Done(_) = addmod_fast(a, b, m) {
        return;
    }
    let top = top_limb(m);
    let sum = U512::from(U256::from_limbs(*a)) + U512::from(U256::from_limbs(*b));
    let quot = sum / U512::from(U256::from_limbs(*m));
    let q_limbs = quot.as_limbs();
    if top == 0 {
        debug_assert_eq!(q_limbs[4] | q_limbs[5] | q_limbs[6] | q_limbs[7], 0);
        out.extend_from_slice(&q_limbs[..4]);
    } else {
        let count = 4 - top;
        debug_assert!(q_limbs[count] <= 1);
        debug_assert!(q_limbs[count + 1..].iter().all(|&w| w == 0));
        out.extend_from_slice(&q_limbs[..count]);
        out.push(q_limbs[count]);
    }
}

#[cfg(not(all(target_arch = "riscv64", target_os = "none")))]
pub fn push_mulmod_hints(a: &[u64; 4], b: &[u64; 4], m: &[u64; 4], out: &mut Vec<u64>) {
    use alloy_primitives::{U256, U512};
    if mulmod_fast(a, b, m).is_some() {
        return;
    }
    let top = top_limb(m);
    let m_u = U256::from_limbs(*m);
    let a_eff = if !lt_limbs(a, m) && !lt_limbs(b, m) {
        let (q_a, a_rem) = U256::from_limbs(*a).div_rem(m_u);
        let qa_limbs = q_a.as_limbs();
        let count = 4 - top;
        debug_assert!(qa_limbs[count..].iter().all(|&w| w == 0));
        out.extend_from_slice(&qa_limbs[..count]);
        *a_rem.as_limbs()
    } else {
        *a
    };
    let product: U512 = U256::from_limbs(a_eff).widening_mul(U256::from_limbs(*b));
    let (quot, rem) = product.div_rem(U512::from(m_u));
    let q_limbs = quot.as_limbs();
    let r_limbs = rem.as_limbs();
    debug_assert_eq!(q_limbs[4] | q_limbs[5] | q_limbs[6] | q_limbs[7], 0);
    debug_assert!(r_limbs[top + 1..].iter().all(|&w| w == 0));
    out.extend_from_slice(&q_limbs[..4]);
    out.extend_from_slice(&r_limbs[..=top]);
}

#[cfg(feature = "std")]
fn hash_slice_det(slice: &[u64]) -> u64 {
    let mut h = 0x9e37_79b9_7f4a_7c15u64 ^ (slice.len() as u64);
    for &w in slice {
        h = h.rotate_left(17) ^ w.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    }
    h
}

#[cfg(feature = "std")]
fn intern_pool_slice(
    pool: &mut Vec<u64>,
    dedup: &mut alloc::collections::BTreeMap<(usize, u64), Vec<usize>>,
    slice: &[u64],
) -> usize {
    let key = (slice.len(), hash_slice_det(slice));
    if let Some(starts) = dedup.get(&key) {
        for &cand in starts {
            if &pool[cand..cand + slice.len()] == slice {
                return cand;
            }
        }
    }
    let start = pool.len();
    pool.extend_from_slice(slice);
    dedup.entry(key).or_default().push(start);
    start
}

#[cfg(feature = "std")]
fn emit_short_compressed(
    slice: &[u64],
    pool: &mut Vec<u64>,
    dedup: &mut alloc::collections::BTreeMap<(usize, u64), Vec<usize>>,
    segments: &mut Vec<HintSegment>,
) {
    const MIN_SAVE_WORDS: usize = 8;
    let mut lit_start = 0usize;
    let mut i = 0usize;
    while i < slice.len() {
        let mut matched: Option<(usize, usize, usize, usize)> = None;
        for period in 1..=8 {
            if i >= lit_start + period
                && i + period <= slice.len()
                && slice[i] == slice[i - period]
                && slice[i - period..i] == slice[i..i + period]
            {
                let prev = i - period;
                let mut reps = 2usize;
                let mut end = i + period;
                while end + period <= slice.len()
                    && slice[end..end + period] == slice[prev..prev + period]
                {
                    reps += 1;
                    end += period;
                }
                if (reps - 1) * period >= MIN_SAVE_WORDS {
                    matched = Some((prev, period, reps, end));
                    break;
                }
            }
        }
        if let Some((prev, period, reps, mut end)) = matched {
            let tail = slice[prev..prev + period]
                .iter()
                .zip(&slice[end..])
                .take_while(|(a, b)| a == b)
                .count();
            if prev > lit_start {
                let start = intern_pool_slice(pool, dedup, &slice[lit_start..prev]);
                segments.push(HintSegment {
                    start,
                    len: prev - lit_start,
                    reps: 1,
                });
            }
            let pat_start = intern_pool_slice(pool, dedup, &slice[prev..prev + period]);
            segments.push(HintSegment {
                start: pat_start,
                len: period,
                reps,
            });
            if tail >= 4 {
                segments.push(HintSegment {
                    start: pat_start,
                    len: tail,
                    reps: 1,
                });
                end += tail;
            }
            lit_start = end;
            i = end;
            continue;
        }
        i += 1;
    }
    if lit_start < slice.len() {
        let start = intern_pool_slice(pool, dedup, &slice[lit_start..]);
        segments.push(HintSegment {
            start,
            len: slice.len() - lit_start,
            reps: 1,
        });
    }
}

/// Deterministically encode `words` into the single `FLAG_DIV_HINTS` segment
/// representation (`pool` + `(start, len, reps)` triples).
///
/// Outer periods (`9..=MAX_PERIOD`) are matched before short periods (`1..=8`)
/// so inner short runs (such as nine repeated `1`s inside a 751-word loop) do
/// not split a larger outer repetition, and emitted pool spans are deduplicated
/// deterministically across segments. Incompressible streams fall back to a
/// single literal segment `(0, words.len(), 1)`.
#[cfg(feature = "std")]
pub(crate) fn encode_segments(words: &[u64]) -> HintSection {
    const MAX_PERIOD: usize = 262_144;
    const MIN_SAVE_WORDS: usize = 8;
    if words.len() < 16 {
        return HintSection::from_flat(words.to_vec());
    }

    let mut anchors: alloy_primitives::map::HashMap<u64, ([usize; 4], usize)> =
        alloy_primitives::map::HashMap::default();
    let mut pool = Vec::new();
    let mut dedup = alloc::collections::BTreeMap::new();
    let mut segments = Vec::new();
    let mut lit_start = 0usize;
    let mut i = 0usize;

    while i < words.len() {
        let mut matched: Option<(usize, usize)> = None;

        if i + 8 <= words.len() {
            let mut key = 0x9e37_79b9_7f4a_7c15u64;
            for &w in &words[i..i + 8] {
                key = key.rotate_left(17) ^ w.wrapping_mul(0xbf58_476d_1ce4_e5b9);
            }
            if let Some(&(slots, count)) = anchors.get(&key) {
                let check_count = count.min(4);
                for back in 0..check_count {
                    let prev = slots[(count - 1 - back) & 3];
                    if prev < lit_start {
                        continue;
                    }
                    let period = i - prev;
                    if !(9..=MAX_PERIOD).contains(&period) || i + period > words.len() {
                        continue;
                    }
                    if words[prev] == words[i]
                        && words[prev + period - 1] == words[i + period - 1]
                        && words[prev + period / 2] == words[i + period / 2]
                        && words[prev..prev + period] == words[i..i + period]
                    {
                        matched = Some((prev, period));
                        break;
                    }
                }
            }
            let entry = anchors.entry(key).or_insert(([0; 4], 0));
            entry.0[entry.1 & 3] = i;
            entry.1 += 1;
        }

        if let Some((prev, mut period)) = matched {
            let mut reps = 2usize;
            let mut end = i + period;
            while end + period <= words.len()
                && words[end..end + period] == words[prev..prev + period]
            {
                reps += 1;
                end += period;
            }
            // Fold a pattern that is itself a repetition of a smaller period `d <= 8`,
            // then extend across any trailing full copies of `d`.
            for d in 1..=8 {
                if period.is_multiple_of(d)
                    && words[prev + d..prev + period] == words[prev..prev + period - d]
                {
                    reps *= period / d;
                    period = d;
                    while end + period <= words.len()
                        && words[end..end + period] == words[prev..prev + period]
                    {
                        reps += 1;
                        end += period;
                    }
                    break;
                }
            }
            let tail = words[prev..prev + period]
                .iter()
                .zip(&words[end..])
                .take_while(|(a, b)| a == b)
                .count();
            let saved = (reps - 1) * period + if tail >= 4 { tail - 3 } else { 0 };
            if saved >= MIN_SAVE_WORDS {
                if prev > lit_start {
                    emit_short_compressed(
                        &words[lit_start..prev],
                        &mut pool,
                        &mut dedup,
                        &mut segments,
                    );
                }
                let pat_start =
                    intern_pool_slice(&mut pool, &mut dedup, &words[prev..prev + period]);
                segments.push(HintSegment {
                    start: pat_start,
                    len: period,
                    reps,
                });
                if tail >= 4 {
                    segments.push(HintSegment {
                        start: pat_start,
                        len: tail,
                        reps: 1,
                    });
                    end += tail;
                }
                lit_start = end;
                i = end;
                continue;
            }
        }
        i += 1;
    }

    if lit_start < words.len() {
        emit_short_compressed(&words[lit_start..], &mut pool, &mut dedup, &mut segments);
    }

    let compressed_words = pool.len() + 3 * segments.len();
    let single_literal_words = words.len() + 3;
    if compressed_words < single_literal_words {
        HintSection { pool, segments }
    } else {
        HintSection::from_flat(words.to_vec())
    }
}

#[cfg(all(feature = "std", not(all(target_arch = "riscv64", target_os = "none"))))]
pub use host::{compute_for_block, DivHintCollector};

#[cfg(all(feature = "std", not(all(target_arch = "riscv64", target_os = "none"))))]
mod host {
    use super::{
        push_addmod_hints, push_div_rem_hints, push_mulmod_hints, push_sdiv_hints, push_smod_hints,
    };
    use alloc::vec::Vec;
    use alloy_primitives::U256;
    use reth_ethereum_primitives::Block;
    use reth_evm::revm::{
        context_interface::ContextTr,
        interpreter::{
            interpreter::EthInterpreter,
            interpreter_types::{Jumps, LoopControl},
            Interpreter,
        },
        Inspector,
    };
    use revm_bytecode::opcode;
    use stateless::{
        validation::StatelessValidationError, ExecutionWitness, UncompressedPublicKey,
    };

    #[derive(Clone, Copy)]
    enum PendingOp {
        Div(U256, U256),
        Sdiv(U256, U256),
        Mod(U256, U256),
        Smod(U256, U256),
        AddMod(U256, U256, U256),
        MulMod(U256, U256, U256),
    }

    /// `revm::Inspector` that records EVM division-family hints in exact guest
    /// execution order, emitting nothing when an instruction halts on OOG or
    /// stack underflow.
    #[derive(Default)]
    pub struct DivHintCollector {
        pending: Option<PendingOp>,
        words: Vec<u64>,
    }

    impl DivHintCollector {
        pub fn into_words(self) -> Vec<u64> {
            self.words
        }

        pub fn words(&self) -> &[u64] {
            &self.words
        }
    }

    impl<CTX> Inspector<CTX, EthInterpreter> for DivHintCollector
    where
        CTX: ContextTr,
    {
        fn step(&mut self, interp: &mut Interpreter<EthInterpreter>, _context: &mut CTX) {
            self.pending = None;
            let op = interp.bytecode.opcode();
            if !(opcode::DIV..=opcode::MULMOD).contains(&op) {
                return;
            }
            let data = interp.stack.data();
            let len = data.len();
            self.pending = match op {
                opcode::DIV if len >= 2 => Some(PendingOp::Div(data[len - 1], data[len - 2])),
                opcode::SDIV if len >= 2 => Some(PendingOp::Sdiv(data[len - 1], data[len - 2])),
                opcode::MOD if len >= 2 => Some(PendingOp::Mod(data[len - 1], data[len - 2])),
                opcode::SMOD if len >= 2 => Some(PendingOp::Smod(data[len - 1], data[len - 2])),
                opcode::ADDMOD if len >= 3 => Some(PendingOp::AddMod(
                    data[len - 1],
                    data[len - 2],
                    data[len - 3],
                )),
                opcode::MULMOD if len >= 3 => Some(PendingOp::MulMod(
                    data[len - 1],
                    data[len - 2],
                    data[len - 3],
                )),
                _ => None,
            };
        }

        fn step_end(&mut self, interp: &mut Interpreter<EthInterpreter>, _context: &mut CTX) {
            let Some(pending) = self.pending.take() else {
                return;
            };
            if !interp.bytecode.is_not_end() {
                return;
            }
            match pending {
                PendingOp::Div(a, b) | PendingOp::Mod(a, b) => {
                    push_div_rem_hints(a.as_limbs(), b.as_limbs(), &mut self.words);
                }
                PendingOp::Sdiv(a, b) => {
                    push_sdiv_hints(a.as_limbs(), b.as_limbs(), &mut self.words);
                }
                PendingOp::Smod(a, b) => {
                    push_smod_hints(a.as_limbs(), b.as_limbs(), &mut self.words);
                }
                PendingOp::AddMod(a, b, m) => {
                    push_addmod_hints(a.as_limbs(), b.as_limbs(), m.as_limbs(), &mut self.words);
                }
                PendingOp::MulMod(a, b, m) => {
                    push_mulmod_hints(a.as_limbs(), b.as_limbs(), m.as_limbs(), &mut self.words);
                }
            }
        }
    }

    /// Execute `block` natively over `witness` under `chain_spec` and collect
    /// the `FLAG_DIV_HINTS` stream in guest execution order.
    pub fn compute_for_block(
        block: &Block,
        signers: &[UncompressedPublicKey],
        witness: &ExecutionWitness,
        chain_spec: &crate::ChainSpec,
    ) -> Result<Vec<u64>, StatelessValidationError> {
        let mut collector = DivHintCollector::default();
        crate::advice::run_block_with_inspector(
            block,
            signers,
            witness,
            chain_spec,
            &mut collector,
        )?;
        Ok(collector.into_words())
    }
}

#[cfg(test)]
#[cfg(feature = "std")]
mod tests {
    use super::*;
    use alloy_primitives::{address, Bytes, U256};
    use reth_evm::revm::{
        context::TxEnv, database::InMemoryDB, primitives::TxKind, state::AccountInfo, Context,
        InspectEvm, MainBuilder, MainContext,
    };
    use revm_bytecode::Bytecode;

    fn run_code(code: Vec<u8>, gas_limit: u64) -> Vec<u64> {
        let target = address!("0x1000000000000000000000000000000000000001");
        let caller = address!("0x2000000000000000000000000000000000000002");
        let mut db = InMemoryDB::default();
        db.insert_account_info(
            target,
            AccountInfo::default().with_code(Bytecode::new_raw(Bytes::from(code))),
        );
        db.insert_account_info(
            caller,
            AccountInfo {
                balance: U256::from(10u128.pow(18)),
                ..Default::default()
            },
        );
        let mut collector = DivHintCollector::default();
        let mut evm = Context::mainnet()
            .with_db(db)
            .build_mainnet_with_inspector(&mut collector);
        let tx = TxEnv::builder()
            .caller(caller)
            .kind(TxKind::Call(target))
            .gas_limit(gas_limit)
            .build()
            .unwrap();
        let _ = evm.inspect_tx(tx).unwrap();
        collector.into_words()
    }

    fn push32(bytes: [u8; 32], out: &mut Vec<u8>) {
        out.push(0x7f);
        out.extend_from_slice(&bytes);
    }

    #[test]
    fn inspector_emits_zero_hints_on_oog_and_stack_underflow() {
        let mut underflow_div = Vec::new();
        push32([0x11; 32], &mut underflow_div);
        underflow_div.push(0x04);
        assert!(run_code(underflow_div, 100_000).is_empty());

        let mut underflow_mulmod = Vec::new();
        push32([0x22; 32], &mut underflow_mulmod);
        push32([0x33; 32], &mut underflow_mulmod);
        underflow_mulmod.push(0x09);
        assert!(run_code(underflow_mulmod, 100_000).is_empty());

        let mut div_code = Vec::new();
        push32([0x01; 32], &mut div_code);
        push32([0x80; 32], &mut div_code);
        div_code.push(0x04);
        assert!(!run_code(div_code.clone(), 30_000).is_empty());
        // 21_000 intrinsic + 6 (two PUSH32) + 4 leaves 4 gas for DIV (needs 5).
        assert!(run_code(div_code, 21_010).is_empty());

        let mut mulmod_code = Vec::new();
        push32([0x02; 32], &mut mulmod_code);
        push32([0x55; 32], &mut mulmod_code);
        push32([0xaa; 32], &mut mulmod_code);
        mulmod_code.push(0x09);
        assert!(!run_code(mulmod_code.clone(), 30_000).is_empty());
        // 21_000 intrinsic + 9 (three PUSH32) + 7 leaves 7 gas for MULMOD (needs 8).
        assert!(run_code(mulmod_code, 21_016).is_empty());
    }

    #[test]
    fn segment_codec_round_trips_periodic_and_mixed_streams() {
        let mut words = vec![101, 202, 303];
        let body: Vec<u64> = (0..50).map(|i| 0x1000 + i * 17).collect();
        for _ in 0..12 {
            words.extend_from_slice(&body);
        }
        words.extend_from_slice(&body[..19]);
        words.extend_from_slice(&[999, 888]);

        let section = encode_segments(&words);
        assert!(section.pool.len() < words.len());
        load_section(section);
        assert_eq!(remaining(), words.len() as u64);
        let mut decoded = Vec::with_capacity(words.len());
        let mut idx = 0;
        while idx + 4 <= words.len() {
            decoded.extend_from_slice(&pop_words::<4>());
            idx += 4;
        }
        while idx < words.len() {
            decoded.push(pop_word());
            idx += 1;
        }
        assert_eq!(decoded, words);
        assert_exhausted();
        assert_eq!(remaining(), 0);
    }

    #[test]
    fn encoder_compresses_outer_loop_containing_inner_short_run() {
        let mut loop_body: Vec<u64> = (0..742).map(|i| 0x10_0000 + i * 13).collect();
        loop_body.extend_from_slice(&[1u64; 9]);
        let mut words = vec![77, 88];
        for _ in 0..40 {
            words.extend_from_slice(&loop_body);
        }
        words.extend_from_slice(&loop_body[..123]);

        let section = encode_segments(&words);
        assert_eq!(section, encode_segments(&words));
        assert!(section.pool.len() <= loop_body.len() + 16);
        load_section(section);
        let decoded: Vec<u64> = (0..words.len()).map(|_| pop_word()).collect();
        assert_eq!(decoded, words);
        assert_exhausted();
    }

    #[test]
    fn stream_bounds_reentrancy_and_pending_exhaustion() {
        use std::panic::{catch_unwind, AssertUnwindSafe};

        load(Vec::new());
        assert!(catch_unwind(AssertUnwindSafe(|| {
            let _ = pop_words::<0>();
        }))
        .is_err());
        assert!(catch_unwind(AssertUnwindSafe(|| {
            with_popped_slice::<1, ()>(0, |_| {});
        }))
        .is_err());
        assert!(catch_unwind(AssertUnwindSafe(|| {
            with_popped_slice::<1, ()>(1usize << 61, |_| {});
        }))
        .is_err());

        // Exercise `BareMetalStream::with_mut` on the thread-local instance: nested
        // `load` and nested `pop_word` must each panic, unwind cleanly, and leave the
        // second word readable before exhaustion.
        load(vec![0xdead_beef, 0xcafe_babe]);
        assert!(catch_unwind(AssertUnwindSafe(|| {
            with_popped_slice::<1, ()>(1, |w| {
                assert_eq!(w, &[0xdead_beef]);
                load(Vec::new());
            });
        }))
        .is_err());
        assert_eq!(pop_word(), 0xcafe_babe);
        assert_exhausted();

        load(vec![0x1111_2222, 0x3333_4444]);
        assert!(catch_unwind(AssertUnwindSafe(|| {
            with_popped_slice::<1, ()>(1, |w| {
                assert_eq!(w, &[0x1111_2222]);
                let _ = pop_word();
            });
        }))
        .is_err());
        assert_eq!(pop_word(), 0x3333_4444);
        assert_exhausted();

        // Pending repetition after consuming one full span must fail `assert_exhausted()`.
        load_section(HintSection {
            pool: vec![11, 22],
            segments: vec![HintSegment {
                start: 0,
                len: 2,
                reps: 2,
            }],
        });
        assert_eq!(pop_words::<2>(), [11, 22]);
        assert!(!is_exhausted());
        assert!(catch_unwind(AssertUnwindSafe(assert_exhausted)).is_err());
        assert_eq!(pop_words::<2>(), [11, 22]);
        assert_exhausted();

        // Pending next segment after consuming one full span must fail `assert_exhausted()`.
        load_section(HintSection {
            pool: vec![33, 44],
            segments: vec![
                HintSegment {
                    start: 0,
                    len: 2,
                    reps: 1,
                },
                HintSegment {
                    start: 0,
                    len: 2,
                    reps: 1,
                },
            ],
        });
        assert_eq!(pop_words::<2>(), [33, 44]);
        assert!(!is_exhausted());
        assert!(catch_unwind(AssertUnwindSafe(assert_exhausted)).is_err());
        assert_eq!(pop_words::<2>(), [33, 44]);
        assert_exhausted();
    }
}
