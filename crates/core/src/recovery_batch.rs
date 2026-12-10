//! Deferred recovery equations; no validation output may precede `verify`.

mod word_point;

use word_point::{add_assign_any, add_finite, Point, WordField};

use crate::advice::advice_u64;
use crate::crypto::{prepare_recovery, N};
use alloc::vec::Vec;
use alloy_primitives::{keccak256, Address, Signature, B256, U256};
use jolt_inlines_secp256k1::{Secp256k1Fr, Secp256k1Point, Secp256k1PointExt};

#[derive(Clone)]
pub(crate) struct Equation {
    pub(crate) nonce: Secp256k1Point,
    pub(crate) message: [u8; 32],
    pub(crate) r: Secp256k1Fr,
    pub(crate) s: Secp256k1Fr,
    pub(crate) key: Secp256k1Point,
}

#[derive(Default)]
struct Batch {
    equations: Vec<Equation>,
}

#[cfg(not(target_arch = "riscv64"))]
extern crate std;
#[cfg(not(target_arch = "riscv64"))]
std::thread_local! {
    static BATCH: core::cell::RefCell<Batch> = core::cell::RefCell::default();
}
#[cfg(target_arch = "riscv64")]
static mut BATCH: Batch = Batch {
    equations: Vec::new(),
};

fn with_batch<T>(f: impl FnOnce(&mut Batch) -> T) -> T {
    #[cfg(not(target_arch = "riscv64"))]
    {
        BATCH.with_borrow_mut(f)
    }
    #[cfg(target_arch = "riscv64")]
    // SAFETY: the guest has one hart, no interrupts, and no reentrant batch access.
    unsafe {
        f(&mut *core::ptr::addr_of_mut!(BATCH))
    }
}

/// Room taken when the first equation of a batch arrives. The size is not
/// part of any result: a batch with more equations grows as a vector does.
const FIRST_ROOM: usize = 512;

fn defer(equation: Equation) {
    with_batch(|batch| {
        if batch.equations.capacity() == 0 {
            batch.equations.reserve_exact(FIRST_ROOM);
        }
        batch.equations.push(equation);
    });
}

pub(crate) fn scalar(bytes: [u8; 32]) -> Secp256k1Fr {
    let mut value = U256::from_be_bytes(bytes);
    if value >= N {
        value -= N;
    }
    let Ok(scalar) = Secp256k1Fr::from_u64_arr(value.as_limbs()) else {
        unreachable!("n > 2^255, so one subtraction reduces any 256-bit value below n")
    };
    scalar
}

fn address(key: &Secp256k1Point) -> Option<[u8; 32]> {
    if key.is_infinity() {
        return None;
    }
    let mut bytes = [0; 64];
    bytes[..32].copy_from_slice(&U256::from_limbs(key.x().e()).to_be_bytes::<32>());
    bytes[32..].copy_from_slice(&U256::from_limbs(key.y().e()).to_be_bytes::<32>());
    let mut hash = keccak256(bytes).0;
    hash[..12].fill(0);
    Some(hash)
}

pub(crate) fn recover(sig: &[u8; 64], recid: u8, message: &[u8; 32]) -> Option<[u8; 32]> {
    let mut equation = prepare_recovery(sig, recid, message)?;
    #[cfg(any(feature = "compute_advice", not(target_arch = "riscv64")))]
    let limbs = crate::crypto::recover_point(&equation).to_u64_arr();
    let mut advised = [0; 8];
    for (i, limb) in advised.iter_mut().enumerate() {
        *limb = advice_u64!(limbs[i]);
        let _ = i;
    }
    // (0,0) is the unique failure sentinel; its equation is checked too.
    let key = Secp256k1Point::from_u64_arr(&advised);
    assert!(key.is_ok(), "recovery advice on curve");
    let Ok(key) = key else { unreachable!() };
    equation.key = key;
    let result = address(&equation.key);
    defer(equation);
    result
}

pub(crate) fn verify_pubkey(vk: &[u8; 65], sig: &Signature, message: B256) -> Option<Address> {
    if vk[0] != 4 {
        return None;
    }
    let mut limbs = [0; 8];
    limbs[..4].copy_from_slice(U256::from_be_slice(&vk[1..33]).as_limbs());
    limbs[4..].copy_from_slice(U256::from_be_slice(&vk[33..]).as_limbs());
    let key = Secp256k1Point::from_u64_arr(&limbs).ok()?;
    if key.is_infinity() {
        return None;
    }
    let mut sig_bytes = [0; 64];
    sig_bytes[..32].copy_from_slice(&sig.r().to_be_bytes::<32>());
    sig_bytes[32..].copy_from_slice(&sig.s().to_be_bytes::<32>());
    let mut equation = prepare_recovery(&sig_bytes, u8::from(sig.v()), &message.0)?;
    equation.key = key;
    let sender = Address::from_slice(&keccak256(&vk[1..])[12..]);
    defer(equation);
    Some(sender)
}

/// Checks every deferred recovery before a successful validation result exists.
/// A panic, including a forged failure claim, cannot produce a proof.
pub fn verify() {
    #[cfg(feature = "challenge-self-test")]
    challenge_self_test();
    #[cfg(target_arch = "riscv64")]
    jolt::start_cycle_tracking("recovery_batch");
    with_batch(|batch| {
        batch.verify();
        batch.equations.clear();
    });
    #[cfg(target_arch = "riscv64")]
    jolt::end_cycle_tracking("recovery_batch");
}

/// A byte string built eight bytes at a time and hashed in one shot.
///
/// `words` holds the finished bytes as little-endian words. `pending` holds
/// the next `count < 8` bytes in its low bytes; its other bytes are zero.
struct WordWriter {
    words: Vec<u64>,
    pending: u64,
    count: usize,
}

impl WordWriter {
    fn with_capacity(bytes: usize) -> Self {
        Self {
            words: Vec::with_capacity(bytes.div_ceil(8)),
            pending: 0,
            count: 0,
        }
    }

    /// Appends the eight little-endian bytes of `word`.
    #[inline]
    fn word(&mut self, word: u64) {
        let shift = 8 * self.count;
        self.words.push(self.pending | word << shift);
        // Keeps the top `count` bytes of `word`; two shifts stay in range at `shift == 0`.
        self.pending = (word >> 1) >> (63 - shift);
    }

    /// Appends one byte.
    #[inline]
    fn byte(&mut self, byte: u8) {
        self.pending |= u64::from(byte) << (8 * self.count);
        self.count += 1;
        if self.count == 8 {
            self.words.push(self.pending);
            self.pending = 0;
            self.count = 0;
        }
    }

    /// Keccak-256 of the bytes appended so far.
    fn digest(mut self) -> B256 {
        let len = 8 * self.words.len() + self.count;
        if self.count != 0 {
            self.words.push(self.pending);
        }
        if cfg!(target_endian = "little") {
            // SAFETY: `words` owns at least `len` initialized bytes, `u8` has
            // alignment one, and on a little-endian target the memory of a
            // word is its little-endian byte string.
            keccak256(unsafe { core::slice::from_raw_parts(self.words.as_ptr().cast::<u8>(), len) })
        } else {
            let mut bytes = Vec::with_capacity(8 * self.words.len());
            for word in &self.words {
                bytes.extend_from_slice(&word.to_le_bytes());
            }
            keccak256(&bytes[..len])
        }
    }
}

/// The four little-endian words of `bytes`, in order.
#[inline]
fn le_words(bytes: &[u8; 32]) -> [u64; 4] {
    let words = core::ptr::from_ref(bytes).cast::<[u64; 4]>();
    if cfg!(target_endian = "little") && words as usize & 7 == 0 {
        // SAFETY: the pointer is aligned for `u64` by the test above, covers
        // the 32 readable bytes of `bytes`, and every bit pattern is a `u64`.
        return unsafe { words.read() };
    }
    core::array::from_fn(|i| {
        let mut word = [0; 8];
        word.copy_from_slice(&bytes[8 * i..8 * i + 8]);
        u64::from_le_bytes(word)
    })
}

impl Batch {
    /// Digest of every equation of the batch, in order.
    ///
    /// A point is absorbed as its abscissa and the parity of its ordinate. On
    /// the curve that pair fixes the point: the two ordinates of an abscissa
    /// are opposite and of different parity, and none is zero because the
    /// group order is odd. The failure sentinel (0, 0) is the only accepted
    /// key with abscissa zero, since 7 is not a square in the base field.
    /// Every nonce and every key is checked on the curve before it enters the
    /// batch. `r` is not absorbed: `prepare_recovery` sets the nonce abscissa
    /// to `r` or `r + n`, so the abscissa fixes `r`.
    fn transcript(&self) -> B256 {
        const DOMAIN: &[u8] = b"jeth/recovery-batch/v2/tuples";
        // One-shot keccak uses the guest inline; alloy's streaming hasher does not.
        // The byte string is the same as before; it is only built by words.
        let mut bytes = WordWriter::with_capacity(DOMAIN.len() + 8 + 129 * self.equations.len());
        for &byte in DOMAIN {
            bytes.byte(byte);
        }
        bytes.word(self.equations.len() as u64);
        for equation in &self.equations {
            for limb in equation.nonce.x().e() {
                bytes.word(limb);
            }
            for word in le_words(&equation.message) {
                bytes.word(word);
            }
            for limb in equation.s.e() {
                bytes.word(limb);
            }
            for limb in equation.key.x().e() {
                bytes.word(limb);
            }
            let nonce_odd = equation.nonce.y().e()[0] & 1;
            let key_odd = equation.key.y().e()[0] & 1;
            bytes.byte((nonce_odd | key_odd << 1) as u8);
        }
        bytes.digest()
    }

    fn verify(&self) {
        if self.equations.is_empty() {
            return;
        }
        let digest = self.transcript();
        let mut terms = Vec::with_capacity(2 * self.equations.len() + 1);
        let mut keys = KeyIndex::new(self.equations.len());
        let mut generator_scalar = Secp256k1Fr::zero();
        let mut block = [0; 25];
        for (index, equation) in self.equations.iter().enumerate() {
            if index.is_multiple_of(4) {
                block = challenge_block(&digest, (index / 4) as u64);
            }
            let lambda = challenge_from(&block, index % 4);
            terms.push((lambda.mul(&equation.s), equation.nonce.clone()));
            // Equations sharing a key point (one sender, several signatures)
            // share one term carrying the sum of their scalars: the verified
            // sum Σ λ_i(s_i R_i − r_i Q_i) − (Σ λ_i z_i) G is the same, and the
            // transcript above already commits to every equation.
            let key_scalar = lambda.mul(&equation.r).neg();
            match keys.find_or_insert(&terms, &equation.key, terms.len()) {
                Some(term) => terms[term].0 = terms[term].0.add(&key_scalar),
                None => terms.push((key_scalar, equation.key.clone())),
            }
            generator_scalar = generator_scalar.sub(&lambda.mul(&scalar(equation.message)));
        }
        terms.push((generator_scalar, Secp256k1Point::generator()));
        #[cfg(target_arch = "riscv64")]
        jolt::start_cycle_tracking("recovery_msm");
        assert!(sums_to_infinity(&terms), "invalid recovery batch");
        #[cfg(target_arch = "riscv64")]
        jolt::end_cycle_tracking("recovery_msm");
    }
}

/// Term index of each distinct key point, open-addressed on the low word of
/// the key's x-coordinate (a hash-like value for honest keys). Merging is an
/// optimization only — a probe that runs past `PROBE_LIMIT` occupied slots
/// leaves the key as its own term — so a colliding batch costs rows, never
/// soundness.
struct KeyIndex {
    slots: Vec<u32>,
    mask: usize,
}

impl KeyIndex {
    const EMPTY: u32 = u32::MAX;
    const PROBE_LIMIT: usize = 8;

    fn new(equations: usize) -> Self {
        let capacity = (2 * equations).next_power_of_two().max(16);
        Self {
            slots: alloc::vec![Self::EMPTY; capacity],
            mask: capacity - 1,
        }
    }

    fn find_or_insert(
        &mut self,
        terms: &[(Secp256k1Fr, Secp256k1Point)],
        key: &Secp256k1Point,
        index: usize,
    ) -> Option<usize> {
        let mut slot = key.x().e()[0] as usize & self.mask;
        for _ in 0..Self::PROBE_LIMIT {
            let held = self.slots[slot];
            if held == Self::EMPTY {
                self.slots[slot] = index as u32;
                return None;
            }
            let held_key = &terms[held as usize].1;
            if held_key.x() == key.x() && held_key.y() == key.y() {
                return Some(held as usize);
            }
            slot = (slot + 1) & self.mask;
        }
        None
    }
}

const CHALLENGE_DOMAIN: &[u8; 32] = b"jeth/recovery-batch/v2/challenge";

/// Keccak-f[1600] on 25 lanes: the guest binary's inline.
#[cfg(target_arch = "riscv64")]
fn keccak_f1600(state: &mut [u64; 25]) {
    extern "C" {
        fn jeth_keccak_f1600(state: *mut u64);
    }
    // SAFETY: the hook reads and writes exactly the 25 aligned lanes it is given.
    unsafe { jeth_keccak_f1600(state.as_mut_ptr()) }
}

/// Keccak-f[1600] on 25 lanes: portable form for native builds.
#[cfg(not(target_arch = "riscv64"))]
fn keccak_f1600(state: &mut [u64; 25]) {
    keccak_f1600_plain(state);
}

/// Keccak-f[1600] on 25 lanes in plain Rust: the native permutation, and the
/// reference of [`challenge_self_test`] on the guest.
#[cfg(any(not(target_arch = "riscv64"), feature = "challenge-self-test"))]
fn keccak_f1600_plain(state: &mut [u64; 25]) {
    const ROUND: [u64; 24] = [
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
    const ROTATION: [u32; 24] = [
        1, 3, 6, 10, 15, 21, 28, 36, 45, 55, 2, 14, 27, 41, 56, 8, 25, 43, 62, 18, 39, 61, 20, 44,
    ];
    const LANE: [usize; 24] = [
        10, 7, 11, 17, 18, 3, 5, 16, 8, 21, 24, 4, 15, 23, 19, 13, 12, 2, 20, 14, 22, 9, 6, 1,
    ];
    for constant in ROUND {
        let mut parity = [0u64; 5];
        for (x, column) in parity.iter_mut().enumerate() {
            *column = state[x] ^ state[x + 5] ^ state[x + 10] ^ state[x + 15] ^ state[x + 20];
        }
        for x in 0..5 {
            let correction = parity[(x + 4) % 5] ^ parity[(x + 1) % 5].rotate_left(1);
            for y in 0..5 {
                state[x + 5 * y] ^= correction;
            }
        }
        let mut carried = state[1];
        for (lane, rotation) in LANE.into_iter().zip(ROTATION) {
            let next = state[lane];
            state[lane] = carried.rotate_left(rotation);
            carried = next;
        }
        for y in 0..5 {
            let mut row = [0u64; 5];
            row.copy_from_slice(&state[5 * y..5 * y + 5]);
            for (x, lane) in row.iter().enumerate() {
                state[5 * y + x] = lane ^ (!row[(x + 1) % 5] & row[(x + 2) % 5]);
            }
        }
        state[0] ^= constant;
    }
}

/// The sponge state that carries the challenges 4 * `block` to 4 * `block` + 3.
///
/// It is Keccak-f[1600] of the one padded rate block of the 72-byte message
/// domain, transcript digest, block number (rate 136 bytes, the padding of
/// Keccak-256). The first sixteen rate lanes are read as four challenges of
/// four lanes each; the first of them is Keccak-256 of the message. All
/// sixteen lanes are output of one sponge with a 512-bit capacity, so each
/// challenge is 256 bits of a random oracle on the transcript digest, as when
/// every challenge had a hash of its own.
fn challenge_block(digest: &B256, block: u64) -> [u64; 25] {
    let mut bytes = [0u8; 72];
    bytes[..32].copy_from_slice(CHALLENGE_DOMAIN);
    bytes[32..64].copy_from_slice(digest.as_slice());
    bytes[64..].copy_from_slice(&block.to_le_bytes());
    let mut state = [0u64; 25];
    for (lane, chunk) in state.iter_mut().zip(bytes.chunks_exact(8)) {
        let mut word = [0u8; 8];
        word.copy_from_slice(chunk);
        *lane = u64::from_le_bytes(word);
    }
    // Padding: 0x01 after the message (byte 72), 0x80 in the last rate byte (135).
    state[9] = 0x01;
    state[16] = 0x80 << 56;
    keccak_f1600(&mut state);
    state
}

/// Challenge `slot` (0 to 3) of a state from [`challenge_block`].
fn challenge_from(state: &[u64; 25], slot: usize) -> Secp256k1Fr {
    let mut bytes = [0u8; 32];
    for (chunk, lane) in bytes
        .chunks_exact_mut(8)
        .zip(&state[4 * slot..4 * slot + 4])
    {
        chunk.copy_from_slice(&lane.to_le_bytes());
    }
    scalar(bytes)
}

/// Known-answer check of the challenge path this binary runs.
///
/// An honest batch verifies under any challenge function, so no row count and
/// no public output can tell a wrong permutation hook from the right one. For
/// four (digest, block) pairs this takes the state of [`challenge_block`] (on
/// the guest: through the `jeth_keccak_f1600` hook) and compares its sixteen
/// challenge lanes, and the four challenges [`challenge_from`] reads from
/// them, with a reference that pads the 72-byte message byte by byte and runs
/// the plain Rust permutation. Three lanes of the reference are pinned to the
/// values of an independent implementation. Panics on any difference.
#[cfg(any(test, feature = "challenge-self-test"))]
pub fn challenge_self_test() {
    for (fill, block) in [(0x11u8, 1u64), (0x00, 0), (0xa5, 79), (0xff, u64::MAX)] {
        let digest = B256::repeat_byte(fill);
        let state = challenge_block(&digest, block);
        let mut padded = [0u8; 200];
        padded[..32].copy_from_slice(CHALLENGE_DOMAIN);
        padded[32..64].copy_from_slice(digest.as_slice());
        padded[64..72].copy_from_slice(&block.to_le_bytes());
        padded[72] = 0x01;
        padded[135] = 0x80;
        let mut reference = [0u64; 25];
        for (lane, chunk) in reference.iter_mut().zip(padded.chunks_exact(8)) {
            let mut word = [0u8; 8];
            word.copy_from_slice(chunk);
            *lane = u64::from_le_bytes(word);
        }
        keccak_f1600_plain(&mut reference);
        if fill == 0x11 {
            assert!(
                reference[0] == 0xa074_0afc_d42e_0cc2
                    && reference[4] == 0x5bc8_fe04_d7d7_c406
                    && reference[15] == 0x8e26_ea3f_634b_cb76,
                "the plain permutation misses its known answer"
            );
        }
        assert!(
            state[..16] == reference[..16],
            "challenge lanes differ from the plain permutation"
        );
        for slot in 0..4 {
            let mut bytes = [0u8; 32];
            for (chunk, lane) in bytes
                .chunks_exact_mut(8)
                .zip(&reference[4 * slot..4 * slot + 4])
            {
                chunk.copy_from_slice(&lane.to_le_bytes());
            }
            assert!(
                challenge_from(&state, slot).e() == scalar(bytes).e(),
                "a challenge differs from the plain permutation"
            );
        }
    }
}

#[cfg(test)]
#[test]
fn challenge_self_test_passes_natively() {
    challenge_self_test();
}

#[cfg(test)]
fn challenge(digest: B256, index: usize) -> Secp256k1Fr {
    challenge_from(&challenge_block(&digest, (index / 4) as u64), index % 4)
}

/// One GLV half of a term: the biased 128-bit magnitude, its unsigned top
/// window digit, and the point in both signs so a negative digit costs a
/// select instead of a field negation per window.
struct Term {
    biased: u128,
    top: usize,
    point: Point,
    negated: Point,
}

/// Affine additions of the window method on `points` GLV halves. A bucket's
/// first insertion is a copy; it cancels the corresponding running-sum
/// addition in this estimate, leaving one weighted-result addition per live
/// bucket.
fn window_cost(points: usize, width: usize) -> usize {
    let windows = 128usize.div_ceil(width);
    let lower = windows - 1;
    let top_bits = 128 - lower * width;
    let lower_points = points - (points >> width);
    let top_points = points - (points >> top_bits);
    lower * (lower_points + (1 << (width - 1))) + top_points + (1 << top_bits) + lower * width
}

/// Minimize the affine addition work after the GLV split.
fn window_width(terms: usize) -> usize {
    (4usize..=12)
        .min_by_key(|&width| window_cost(2 * terms, width))
        .unwrap()
}

/// GLV halves of `terms`: magnitudes below 2^128 and the points that carry
/// their signs. A half whose point is infinity gets the scalar zero.
fn glv_halves(terms: &[(Secp256k1Fr, Secp256k1Point)]) -> (Vec<u128>, Vec<Point>) {
    let mut scalars = Vec::with_capacity(2 * terms.len());
    let mut points = Vec::with_capacity(2 * terms.len());
    for (scalar, point) in terms {
        let [k1, k2] = scalar.glv_decompose();
        for ((negative, magnitude), point) in [(k1, point.clone()), (k2, point.endomorphism())] {
            let point = Point::new_unchecked(WordField(point.x()), WordField(point.y()));
            scalars.push(if point.is_infinity() { 0 } else { magnitude });
            points.push(if negative { point.neg() } else { point });
        }
    }
    (scalars, points)
}

/// Longest chain worth advising for `terms` terms: fifteen sixteenths of the
/// window method's additions, since a chain step carries a few more rows.
#[cfg(any(feature = "compute_advice", not(target_arch = "riscv64")))]
fn chain_limit(terms: usize) -> usize {
    (15 * window_cost(2 * terms, window_width(terms))).div_ceil(16)
}

/// Steps of a subtraction chain over `scalars` (Bos and Coster: the largest
/// scalar minus the second largest), one word a step, or nothing when the
/// chain would reach `limit` steps. Fewer than two nonzero scalars need no
/// step.
#[cfg(any(feature = "compute_advice", not(target_arch = "riscv64")))]
fn chain_plan(scalars: &[u128], limit: usize) -> Vec<u64> {
    let mut heap: alloc::collections::BinaryHeap<(u128, u32)> = scalars
        .iter()
        .enumerate()
        .filter(|&(_, &scalar)| scalar != 0)
        .map(|(index, &scalar)| (scalar, index as u32))
        .collect();
    let mut plan = Vec::new();
    while let Some((largest, from)) = heap.pop() {
        let Some(&(second, into)) = heap.peek() else {
            break;
        };
        if plan.len() >= limit {
            return Vec::new();
        }
        plan.push(u64::from(from) | u64::from(into) << 32);
        if largest != second {
            heap.push((largest - second, from));
        }
    }
    plan
}

/// One chain step, `from` in the low half of `word` and `into` in the high
/// half: `from` keeps the difference of the two scalars and `into` takes the
/// sum of the two points. With s_from >= s_into and from != into,
/// (s_from - s_into)·P_from + s_into·(P_into + P_from) equals
/// s_from·P_from + s_into·P_into, so Σ s·P does not change. An index out of
/// range panics at the slice.
fn chain_step(scalars: &mut [u128], points: &mut [Point], word: u64) {
    let from = word as u32 as usize;
    let into = (word >> 32) as usize;
    assert!(from != into, "recovery chain pair");
    let (moved, kept) = (scalars[from], scalars[into]);
    assert!(moved >= kept, "recovery chain order");
    scalars[from] = moved - kept;
    let [target, source] = points
        .get_disjoint_mut([into, from])
        .expect("recovery chain indices");
    add_assign_any(target, source);
}

/// Whether Σ scalar·point over `terms` is the point at infinity.
///
/// The advice is a list of chain steps. Every step keeps Σ s·P over the GLV
/// halves (`chain_step`), whatever the list, and the result is accepted only
/// when every half ends with a zero scalar or the point at infinity, which
/// makes the sum infinity. The list therefore decides the cost and nothing
/// else. An honest list ends that way: its last half has a nonzero scalar
/// below 2^128, less than the group order, so its point must be infinity when
/// the sum is. An empty list selects the window method.
fn sums_to_infinity(terms: &[(Secp256k1Fr, Secp256k1Point)]) -> bool {
    #[cfg(any(feature = "compute_advice", not(target_arch = "riscv64")))]
    let plan = chain_plan(&glv_halves(terms).0, chain_limit(terms.len()));
    let steps = advice_u64!(plan.len() as u64);
    if steps == 0 {
        return pippenger(terms).is_infinity();
    }
    let (mut scalars, mut points) = glv_halves(terms);
    for step in 0..steps {
        let word = advice_u64!(plan[step as usize]);
        let _ = step;
        chain_step(&mut scalars, &mut points, word);
    }
    scalars
        .iter()
        .zip(&points)
        .all(|(&scalar, point)| scalar == 0 || point.is_infinity())
}

/// Pippenger MSM over the GLV-split terms with signed window digits.
///
/// Adding 2^(w-1) to every window below the top one and then subtracting it
/// per digit recodes each `w`-bit digit into [-2^(w-1), 2^(w-1)) exactly
/// (the carries are absorbed by the bias addition), so a window's buckets
/// span 1..=2^(w-1) and its reduction chain halves. The top window keeps its
/// unsigned digit plus the bias carry, which is at most 2^(128 - top_shift)
/// (2^w for w = 8, 4 for w = 7), so no extra window is needed.
#[inline(never)]
fn pippenger(terms: &[(Secp256k1Fr, Secp256k1Point)]) -> Secp256k1Point {
    match window_width(terms.len()) {
        4 => pippenger_width::<4>(terms),
        5 => pippenger_width::<5>(terms),
        6 => pippenger_width::<6>(terms),
        7 => pippenger_width::<7>(terms),
        8 => pippenger_width::<8>(terms),
        9 => pippenger_width::<9>(terms),
        10 => pippenger_width::<10>(terms),
        11 => pippenger_width::<11>(terms),
        12 => pippenger_width::<12>(terms),
        _ => unreachable!("window model only considers widths 4 through 12"),
    }
}

fn pippenger_width<const WIDTH: usize>(terms: &[(Secp256k1Fr, Secp256k1Point)]) -> Secp256k1Point {
    let width = WIDTH;
    let windows = 128usize.div_ceil(width);
    let half = 1usize << (width - 1);
    let top_shift = width * (windows - 1);
    let bias = (0..windows - 1).fold(0u128, |bias, i| bias | (half as u128) << (width * i));
    let mut split = Vec::with_capacity(2 * terms.len());
    let mut push = |(negative, scalar): (bool, u128), point: Secp256k1Point| {
        let point = Point::new_unchecked(WordField(point.x()), WordField(point.y()));
        if point.is_infinity() {
            return;
        }
        let point = if negative { point.neg() } else { point };
        let (biased, overflow) = scalar.overflowing_add(bias);
        split.push(Term {
            biased,
            top: (biased >> top_shift) as usize | usize::from(overflow) << (128 - top_shift),
            negated: point.neg(),
            point,
        });
    };
    for (scalar, point) in terms {
        let [k1, k2] = scalar.glv_decompose();
        push(k1, point.clone());
        push(k2, point.endomorphism());
    }
    let mut buckets = alloc::vec![Point::infinity(); (1 << width) + 1];
    let mut result = Point::infinity();
    for window in (0..windows).rev() {
        for _ in 0..width {
            result = result.double();
        }
        let top = window == windows - 1;
        let live = if top { 1 << (128 - top_shift) } else { half };
        buckets[1..=live].fill(Point::infinity());
        if top {
            for term in &split {
                if term.top != 0 {
                    buckets[term.top] = add_finite(&buckets[term.top], &term.point);
                }
            }
        } else {
            let shift = window * width;
            for term in &split {
                let digit =
                    ((term.biased >> shift) as usize & ((1 << width) - 1)).wrapping_sub(half);
                if digit != 0 {
                    let (index, point) = if (digit as isize) > 0 {
                        (digit, &term.point)
                    } else {
                        (digit.wrapping_neg(), &term.negated)
                    };
                    buckets[index] = add_finite(&buckets[index], point);
                }
            }
        }
        let mut sum = Point::infinity();
        for bucket in buckets[1..=live].iter().rev() {
            sum = sum.add(bucket);
            result = result.add(&sum);
        }
    }
    Secp256k1Point::new_unchecked(result.x().0, result.y().0)
}

#[cfg(test)]
mod tests;
