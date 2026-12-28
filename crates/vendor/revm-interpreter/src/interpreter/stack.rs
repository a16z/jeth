use crate::InstructionResult;
use core::{
    fmt,
    hash::{Hash, Hasher},
    ptr::NonNull,
};
use primitives::U256;
use std::{
    alloc::{alloc, dealloc, handle_alloc_error, Layout},
    vec::Vec,
};

use super::StackTr;

/// EVM interpreter stack limit.
pub const STACK_LIMIT: usize = 1024;

const WORD_SIZE: usize = core::mem::size_of::<U256>();

const STACK_LAYOUT: Layout = match Layout::from_size_align(
    STACK_LIMIT * WORD_SIZE,
    core::mem::align_of::<U256>(),
) {
    Ok(layout) => layout,
    Err(_) => unreachable!(),
};

/// EVM stack backed by a raw pointer triple (`base <= top <= end`) over a fixed
/// `[STACK_LIMIT]`-word allocation.
pub struct Stack {
    /// Next free slot; equals `base` when empty and `end` when full.
    top: *mut U256,
    /// Allocation base, or a dangling aligned pointer for [`Stack::invalid`].
    base: *mut U256,
    /// Exclusive allocation end (`base + STACK_LIMIT`), or `base` for [`Stack::invalid`].
    end: *mut U256,
}

// SAFETY: `Stack` uniquely owns its heap buffer of `Copy` `U256` values.
unsafe impl Send for Stack {}
// SAFETY: Shared references only read initialized `U256` elements without interior mutability.
unsafe impl Sync for Stack {}

impl Drop for Stack {
    #[inline]
    fn drop(&mut self) {
        if self.base != self.end {
            // SAFETY: `self.base` was allocated with `STACK_LAYOUT` in `Stack::new`.
            unsafe { dealloc(self.base.cast::<u8>(), STACK_LAYOUT) };
        }
    }
}

impl fmt::Debug for Stack {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Stack").field("data", &self.data()).finish()
    }
}

impl PartialEq for Stack {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.data() == other.data()
    }
}

impl Eq for Stack {}

impl Hash for Stack {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.data().hash(state);
    }
}

#[cfg(feature = "serde")]
impl serde::Serialize for Stack {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let mut s = serializer.serialize_struct("Stack", 1)?;
        s.serialize_field("data", self.data())?;
        s.end()
    }
}

impl fmt::Display for Stack {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("[")?;
        for (i, x) in self.data().iter().enumerate() {
            if i > 0 {
                f.write_str(", ")?;
            }
            write!(f, "{x}")?;
        }
        f.write_str("]")
    }
}

impl Default for Stack {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl Clone for Stack {
    fn clone(&self) -> Self {
        let mut new_stack = Self::new();
        let len = self.len();
        if len > 0 {
            // SAFETY: `len <= STACK_LIMIT` initialized words live at `self.base`, disjoint from `new_stack.base`.
            unsafe {
                core::ptr::copy_nonoverlapping(self.base, new_stack.base, len);
                new_stack.top = new_stack.base.add(len);
            }
        }
        new_stack
    }
}

impl StackTr for Stack {
    #[cfg(feature = "push-jump-fusion")]
    #[inline(always)]
    fn can_elide_test_result(&self) -> bool {
        true
    }

    #[cfg(feature = "push-jump-fusion")]
    #[inline(always)]
    fn can_elide_push_pop(&self) -> bool {
        self.top != self.end
    }

    #[cfg(feature = "push-jump-fusion")]
    #[inline(always)]
    unsafe fn discard_unchecked(&mut self, n: usize) {
        debug_assert!(self.len() >= n);
        self.top = self.top.sub(n);
    }

    #[inline(always)]
    fn len(&self) -> usize {
        self.len()
    }

    #[inline(always)]
    fn has_items(&self, n: usize) -> bool {
        self.has_items(n)
    }

    #[inline(always)]
    fn data(&self) -> &[U256] {
        self.data()
    }

    #[inline(always)]
    fn clear(&mut self) {
        self.clear();
    }

    #[inline(always)]
    fn popn<const N: usize>(&mut self) -> Option<[U256; N]> {
        if !self.has_items(N) {
            return None;
        }
        // SAFETY: Stack depth is checked above.
        Some(unsafe { self.popn::<N>() })
    }

    #[inline(always)]
    fn popn_top<const POPN: usize>(&mut self) -> Option<([U256; POPN], &mut U256)> {
        if !self.has_items(POPN + 1) {
            return None;
        }
        // SAFETY: Stack depth is checked above.
        Some(unsafe { self.popn_top::<POPN>() })
    }

    #[inline(always)]
    unsafe fn popn_top_unchecked<const POPN: usize>(&mut self) -> ([U256; POPN], &mut U256) {
        self.popn_top::<POPN>()
    }

    #[inline(always)]
    unsafe fn peek_unchecked(&self, n: usize) -> &U256 {
        &*self.top.sub(1 + n)
    }

    #[inline(always)]
    fn exchange(&mut self, n: usize, m: usize) -> bool {
        self.exchange(n, m)
    }

    #[inline(always)]
    fn dup(&mut self, n: usize) -> bool {
        self.dup(n)
    }

    #[inline(always)]
    fn push(&mut self, value: U256) -> bool {
        self.push(value)
    }

    #[inline]
    fn push_slice(&mut self, slice: &[u8]) -> bool {
        self.push_slice_(slice)
    }

    #[inline(always)]
    fn stack_witness() -> Option<crate::interpreter_types::TypeWitness<Self, Stack>> {
        Some(crate::interpreter_types::TypeWitness::REFL)
    }
}

impl Stack {
    /// Returns `(top, base, end)` for register-carried dispatch when the stack holds
    /// a valid heap allocation whose base address cannot wrap under `sp.wrapping_sub(17)`.
    #[cfg(any(
        test,
        all(
            target_arch = "riscv64",
            target_os = "none",
            feature = "push-jump-fusion",
            not(feature = "jolt-byte-swap")
        )
    ))]
    #[inline(always)]
    pub(crate) fn raw_ptrs(&mut self) -> Option<(*mut U256, *mut U256, *mut U256)> {
        let top = self.top;
        let base = self.base;
        let end = self.end;
        // Reject `Stack::invalid()` (dangling `base == end`) and any address too
        // low for non-wrapping `sp.wrapping_sub(K)` (`K <= 17`) underflow checks.
        if base == end || (base as usize) < 17 * WORD_SIZE {
            return None;
        }
        Some((top, base, end))
    }

    /// Updates `top` after register-carried dispatch.
    ///
    /// # Safety
    ///
    /// Caller must ensure `self.base <= top <= self.end` and all words in
    /// `[self.base, top)` are initialized.
    #[cfg(any(
        test,
        all(
            target_arch = "riscv64",
            target_os = "none",
            feature = "push-jump-fusion",
            not(feature = "jolt-byte-swap")
        )
    ))]
    #[inline(always)]
    pub(crate) unsafe fn set_raw_top(&mut self, top: *mut U256) {
        debug_assert!(self.base <= top && top <= self.end);
        self.top = top;
    }
    /// Instantiate a new stack with the [default stack limit][STACK_LIMIT].
    #[inline]
    pub fn new() -> Self {
        // SAFETY: `STACK_LAYOUT` has non-zero size (`STACK_LIMIT * 32`).
        let base = unsafe { alloc(STACK_LAYOUT) }.cast::<U256>();
        if base.is_null() {
            handle_alloc_error(STACK_LAYOUT);
        }
        // SAFETY: allocation holds `STACK_LIMIT` elements.
        let end = unsafe { base.add(STACK_LIMIT) };
        Self {
            top: base,
            base,
            end,
        }
    }

    /// Instantiate a new invalid Stack.
    #[inline]
    pub fn invalid() -> Self {
        let p = NonNull::<U256>::dangling().as_ptr();
        Self {
            top: p,
            base: p,
            end: p,
        }
    }

    /// Returns the allocated capacity in words (`STACK_LIMIT` or `0` for [`Self::invalid`]).
    #[inline(always)]
    pub fn capacity(&self) -> usize {
        if self.base == self.end {
            0
        } else {
            STACK_LIMIT
        }
    }

    #[inline(always)]
    pub(crate) fn byte_len(&self) -> usize {
        self.top as usize - self.base as usize
    }

    #[inline(always)]
    pub(crate) fn spare_bytes(&self) -> usize {
        self.end as usize - self.top as usize
    }

    /// Guarantees that at least `n` initialized elements lie in `[base, top)` so
    /// unchecked reads, pops, and discards stay in bounds.
    #[inline(always)]
    pub(crate) fn has_items(&self, n: usize) -> bool {
        if n == 0 {
            true
        } else if n == 1 {
            self.top != self.base
        } else {
            self.byte_len() >= n.saturating_mul(WORD_SIZE)
        }
    }

    /// Returns the length of the stack in words.
    #[inline(always)]
    pub fn len(&self) -> usize {
        // SAFETY: `base <= top` within the same allocation (or equal for `invalid`).
        unsafe { self.top.offset_from_unsigned(self.base) }
    }

    /// Returns whether the stack is empty.
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.top == self.base
    }

    /// Clears the stack without deallocating.
    #[inline(always)]
    pub fn clear(&mut self) {
        self.top = self.base;
    }

    /// Returns a slice of the active stack elements.
    #[inline(always)]
    pub fn data(&self) -> &[U256] {
        // SAFETY: `self.base` is non-null and aligned, with `self.len()` initialized words.
        unsafe { core::slice::from_raw_parts(self.base, self.len()) }
    }

    /// Returns a mutable slice of the active stack elements.
    #[inline(always)]
    pub fn data_mut(&mut self) -> &mut [U256] {
        // SAFETY: `self.base` is non-null and aligned, with `self.len()` initialized words.
        unsafe { core::slice::from_raw_parts_mut(self.base, self.len()) }
    }

    /// Consumes the stack and returns its elements in a `Vec`.
    #[inline]
    pub fn into_data(self) -> Vec<U256> {
        self.data().to_vec()
    }

    /// Removes the topmost element from the stack and returns it, or `StackUnderflow` if it is
    /// empty.
    #[inline(always)]
    #[cfg_attr(debug_assertions, track_caller)]
    pub fn pop(&mut self) -> Result<U256, InstructionResult> {
        if primitives::hints_util::unlikely(self.top == self.base) {
            Err(InstructionResult::StackUnderflow)
        } else {
            // SAFETY: `top > base` checked above.
            unsafe {
                let ptr = self.top.sub(1);
                self.top = ptr;
                Ok(ptr.read())
            }
        }
    }

    /// Removes the topmost element from the stack and returns it.
    ///
    /// # Safety
    ///
    /// The caller is responsible for checking the length of the stack.
    #[inline(always)]
    #[cfg_attr(debug_assertions, track_caller)]
    pub unsafe fn pop_unsafe(&mut self) -> U256 {
        debug_assert!(self.top > self.base);
        let ptr = self.top.sub(1);
        self.top = ptr;
        ptr.read()
    }

    /// Peeks the top of the stack.
    ///
    /// # Safety
    ///
    /// The caller is responsible for checking the length of the stack.
    #[inline(always)]
    #[cfg_attr(debug_assertions, track_caller)]
    pub unsafe fn top_unsafe(&mut self) -> &mut U256 {
        debug_assert!(self.top > self.base);
        &mut *self.top.sub(1)
    }

    /// Pops `N` values from the stack.
    ///
    /// # Safety
    ///
    /// The caller is responsible for checking the length of the stack.
    #[inline(always)]
    #[cfg_attr(debug_assertions, track_caller)]
    pub unsafe fn popn<const N: usize>(&mut self) -> [U256; N] {
        debug_assert!(self.len() >= N);
        let top = self.top;
        self.top = top.sub(N);
        core::array::from_fn(|i| top.sub(i + 1).read())
    }

    /// Pops `N` values from the stack and returns the top of the stack.
    ///
    /// # Safety
    ///
    /// The caller is responsible for checking the length of the stack.
    #[inline(always)]
    #[cfg_attr(debug_assertions, track_caller)]
    pub unsafe fn popn_top<const POPN: usize>(&mut self) -> ([U256; POPN], &mut U256) {
        debug_assert!(self.len() > POPN);
        let top = self.top;
        let new_top = top.sub(POPN);
        self.top = new_top;
        let result = core::array::from_fn(|i| top.sub(i + 1).read());
        (result, &mut *new_top.sub(1))
    }

    /// Push a new value onto the stack.
    ///
    /// If it will exceed the stack limit, returns false and leaves the stack
    /// unchanged.
    #[inline(always)]
    #[must_use]
    #[cfg_attr(debug_assertions, track_caller)]
    pub fn push(&mut self, value: U256) -> bool {
        let top = self.top;
        if top == self.end {
            return false;
        }
        // SAFETY: `top < end`, so `top` is in bounds of the allocation.
        unsafe {
            top.write(value);
            self.top = top.add(1);
        }
        true
    }

    /// Peek a value at given index for the stack, where the top of
    /// the stack is at index `0`. If the index is too large,
    /// `StackError::Underflow` is returned.
    #[inline]
    pub fn peek(&self, no_from_top: usize) -> Result<U256, InstructionResult> {
        if self.has_items(no_from_top.saturating_add(1)) {
            // SAFETY: depth checked above.
            Ok(unsafe { self.top.sub(1 + no_from_top).read() })
        } else {
            Err(InstructionResult::StackUnderflow)
        }
    }

    /// Duplicates the `N`th value from the top of the stack.
    ///
    /// # Panics
    ///
    /// Panics if `n` is 0.
    #[inline(always)]
    #[must_use]
    #[cfg_attr(debug_assertions, track_caller)]
    pub fn dup(&mut self, n: usize) -> bool {
        assume!(n > 0, "attempted to dup 0");
        let top = self.top;
        if top == self.end || !self.has_items(n) {
            false
        } else {
            // SAFETY: Check for out of bounds is done above and it makes this safe to do.
            unsafe {
                let src = top.sub(n).cast::<u64>();
                let dst = top.cast::<u64>();
                for i in 0..U256::LIMBS {
                    dst.add(i).write(src.add(i).read());
                }
                self.top = top.add(1);
            }
            true
        }
    }

    /// Swaps the topmost value with the `N`th value from the top.
    ///
    /// # Panics
    ///
    /// Panics if `n` is 0.
    #[inline(always)]
    #[cfg_attr(debug_assertions, track_caller)]
    pub fn swap(&mut self, n: usize) -> bool {
        self.exchange(0, n)
    }

    /// Exchange two values on the stack.
    ///
    /// `n` is the first index, and the second index is calculated as `n + m`.
    ///
    /// # Panics
    ///
    /// Panics if `m` is zero.
    #[inline(always)]
    #[cfg_attr(debug_assertions, track_caller)]
    pub fn exchange(&mut self, n: usize, m: usize) -> bool {
        assume!(m > 0, "overlapping exchange");
        let n_m_index = n + m;
        if !self.has_items(n_m_index.saturating_add(1)) {
            return false;
        }
        // SAFETY: `n` and `n_m` are checked to be within bounds, and they don't overlap;
        // `U256` is `repr(transparent)` over `[u64; LIMBS]`, so the limb pointers are valid.
        unsafe {
            // jeth patch: `ptr::swap_nonoverlapping` performs an UNTYPED
            // byte-granularity swap, which LLVM lowers to per-byte loads/stores
            // on riscv64 without unaligned-scalar-mem — ~128 byte ops per swap,
            // and Jolt expands each sub-word access into a multi-row virtual
            // sequence. Swapping limb by limb through registers compiles
            // to 8 ld + 8 sd; a whole-word `read` temporary left a dead 32-byte
            // stack frame (2 rows) on every SWAP.
            let top = self.top;
            let a = top.sub(1 + n).cast::<u64>();
            let b = top.sub(1 + n_m_index).cast::<u64>();
            for i in 0..U256::LIMBS {
                let (x, y) = (a.add(i).read(), b.add(i).read());
                a.add(i).write(y);
                b.add(i).write(x);
            }
        }
        true
    }

    /// Pushes an arbitrary length slice of bytes onto the stack, padding the last word with zeros
    /// if necessary.
    #[inline]
    pub fn push_slice(&mut self, slice: &[u8]) -> Result<(), InstructionResult> {
        if self.push_slice_(slice) {
            Ok(())
        } else {
            Err(InstructionResult::StackOverflow)
        }
    }

    /// Pushes an arbitrary length slice of bytes onto the stack, padding the last word with zeros
    /// if necessary.
    #[inline]
    fn push_slice_(&mut self, slice: &[u8]) -> bool {
        if slice.is_empty() {
            return true;
        }

        let n_words = slice.len().div_ceil(32);
        if self.spare_bytes() < n_words.saturating_mul(WORD_SIZE) {
            return false;
        }

        // SAFETY: Capacity checked above.
        unsafe {
            let dst = self.top.cast::<u64>();
            self.top = self.top.add(n_words);

            let mut i = 0;

            // Write full words
            let words = slice.chunks_exact(32);
            let partial_last_word = words.remainder();
            for word in words {
                // Note: We unroll `U256::from_be_bytes` here to write directly into the buffer,
                // instead of creating a 32 byte array on the stack and then copying it over.
                for l in word.rchunks_exact(8) {
                    dst.add(i).write(u64::from_be_bytes(l.try_into().unwrap()));
                    i += 1;
                }
            }

            if partial_last_word.is_empty() {
                return true;
            }

            // Write limbs of partial last word
            let limbs = partial_last_word.rchunks_exact(8);
            let partial_last_limb = limbs.remainder();
            for l in limbs {
                dst.add(i).write(u64::from_be_bytes(l.try_into().unwrap()));
                i += 1;
            }

            // Write partial last limb by padding with zeros
            if !partial_last_limb.is_empty() {
                let mut tmp = [0u8; 8];
                tmp[8 - partial_last_limb.len()..].copy_from_slice(partial_last_limb);
                dst.add(i).write(u64::from_be_bytes(tmp));
                i += 1;
            }

            debug_assert_eq!(i.div_ceil(4), n_words, "wrote too much");

            // Zero out upper bytes of last word
            let m = i % 4; // 32 / 8
            if m != 0 {
                dst.add(i).write_bytes(0, 4 - m);
            }
        }

        true
    }

    /// Set a value at given index for the stack, where the top of the
    /// stack is at index `0`. If the index is too large,
    /// `StackError::Underflow` is returned.
    #[inline]
    pub fn set(&mut self, no_from_top: usize, val: U256) -> Result<(), InstructionResult> {
        if self.has_items(no_from_top.saturating_add(1)) {
            // SAFETY: depth checked above.
            unsafe { self.top.sub(1 + no_from_top).write(val) };
            Ok(())
        } else {
            Err(InstructionResult::StackUnderflow)
        }
    }
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for Stack {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(serde::Deserialize)]
        struct StackSerde {
            data: Vec<U256>,
        }

        let stack = StackSerde::deserialize(deserializer)?;
        if stack.data.len() > STACK_LIMIT {
            return Err(serde::de::Error::custom(std::format!(
                "stack size exceeds limit: {} > {}",
                stack.data.len(),
                STACK_LIMIT
            )));
        }
        let mut out = Self::new();
        let len = stack.data.len();
        if len > 0 {
            // SAFETY: `len <= STACK_LIMIT` and `out.base` has capacity `STACK_LIMIT`.
            unsafe {
                core::ptr::copy_nonoverlapping(stack.data.as_ptr(), out.base, len);
                out.top = out.base.add(len);
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(f: impl FnOnce(&mut Stack)) {
        let mut stack = Stack::new();
        for _ in 0..STACK_LIMIT {
            assert!(stack.push(U256::MAX));
        }
        stack.clear();
        f(&mut stack);
    }

    #[test]
    fn push_slices() {
        // No-op
        run(|stack| {
            stack.push_slice(b"").unwrap();
            assert!(stack.is_empty());
        });

        // One word
        run(|stack| {
            stack.push_slice(&[42]).unwrap();
            assert_eq!(stack.data(), &[U256::from(42)]);
        });

        let n = 0x1111_2222_3333_4444_5555_6666_7777_8888_u128;
        run(|stack| {
            stack.push_slice(&n.to_be_bytes()).unwrap();
            assert_eq!(stack.data(), &[U256::from(n)]);
        });

        // More than one word
        run(|stack| {
            let b = [U256::from(n).to_be_bytes::<32>(); 2].concat();
            stack.push_slice(&b).unwrap();
            assert_eq!(stack.data(), &[U256::from(n); 2]);
        });

        run(|stack| {
            let b = [&[0; 32][..], &[42u8]].concat();
            stack.push_slice(&b).unwrap();
            assert_eq!(stack.data(), &[U256::ZERO, U256::from(42)]);
        });

        run(|stack| {
            let b = [&[0; 32][..], &n.to_be_bytes()].concat();
            stack.push_slice(&b).unwrap();
            assert_eq!(stack.data(), &[U256::ZERO, U256::from(n)]);
        });

        run(|stack| {
            let b = [&[0; 64][..], &n.to_be_bytes()].concat();
            stack.push_slice(&b).unwrap();
            assert_eq!(stack.data(), &[U256::ZERO, U256::ZERO, U256::from(n)]);
        });
    }

    #[test]
    fn stack_clone() {
        // Test cloning an empty stack
        let empty_stack = Stack::new();
        let cloned_empty = empty_stack.clone();
        assert_eq!(empty_stack, cloned_empty);
        assert_eq!(cloned_empty.len(), 0);
        assert_eq!(cloned_empty.capacity(), STACK_LIMIT);

        // Test cloning a partially filled stack
        let mut partial_stack = Stack::new();
        for i in 0..10 {
            assert!(partial_stack.push(U256::from(i)));
        }
        let mut cloned_partial = partial_stack.clone();
        assert_eq!(partial_stack, cloned_partial);
        assert_eq!(cloned_partial.len(), 10);
        assert_eq!(cloned_partial.capacity(), STACK_LIMIT);

        // Test that modifying the clone doesn't affect the original
        assert!(cloned_partial.push(U256::from(100)));
        assert_ne!(partial_stack, cloned_partial);
        assert_eq!(partial_stack.len(), 10);
        assert_eq!(cloned_partial.len(), 11);

        // Test cloning a full stack
        let mut full_stack = Stack::new();
        for i in 0..STACK_LIMIT {
            assert!(full_stack.push(U256::from(i)));
        }
        let mut cloned_full = full_stack.clone();
        assert_eq!(full_stack, cloned_full);
        assert_eq!(cloned_full.len(), STACK_LIMIT);
        assert_eq!(cloned_full.capacity(), STACK_LIMIT);

        // Test push to the full original or cloned stack should return StackOverflow
        assert!(!full_stack.push(U256::from(100)));
        assert!(!cloned_full.push(U256::from(100)));
    }
}
