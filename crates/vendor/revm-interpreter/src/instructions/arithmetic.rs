use super::i256::{i256_div, i256_mod};
use crate::Ip;
use crate::{
    interpreter_types::{InterpreterTypes, StackTr},
    InstructionContext,
};
use context_interface::Host;
use primitives::U256;

// The popped addend commonly fits in one limb (offsets and small constants). It
// is then added into the low limb of the word under it where that word lies: the
// three high limbs of that word are read and written only when a carry leaves
// the limb below them, and a carry out of the top limb is dropped, as addition
// modulo 2^256 requires. Every other addend takes the full-width path.
#[inline(always)]
pub(super) fn add_word(a: U256, b: &mut U256) {
    let x = a.as_limbs();
    if (x[1] | x[2] | x[3]) == 0 {
        // SAFETY: 256 bits fill four limbs, so every limb value is a valid word.
        let y = unsafe { b.as_limbs_mut() };
        let (low, carry) = y[0].overflowing_add(x[0]);
        y[0] = low;
        if carry {
            for limb in &mut y[1..] {
                let (sum, overflow) = limb.overflowing_add(1);
                *limb = sum;
                if !overflow {
                    break;
                }
            }
        }
    } else {
        *b = a.wrapping_add(*b);
    }
}

// SUB leaves `a - b` in the place of `b`, the word under the popped `a`. The
// subtrahend commonly fits in one limb (small constants, offsets). The low limb
// is then one subtraction, the three high limbs of the result are those of `a`,
// and a borrow, when the low limb needs one, is taken from them a limb at a time;
// a borrow out of the top limb is dropped, as subtraction modulo 2^256 requires.
// Every other subtrahend takes the full-width path.
#[inline(always)]
pub(super) fn sub_word(a: U256, b: &mut U256) {
    let wide = {
        let y = b.as_limbs();
        (y[1] | y[2] | y[3]) != 0
    };
    if wide {
        *b = a.wrapping_sub(*b);
        return;
    }
    let x = a.as_limbs();
    // SAFETY: 256 bits fill four limbs, so every limb value is a valid word.
    let y = unsafe { b.as_limbs_mut() };
    let (low, borrow) = x[0].overflowing_sub(y[0]);
    y[0] = low;
    y[1] = x[1];
    y[2] = x[2];
    y[3] = x[3];
    if borrow {
        for limb in &mut y[1..] {
            let (difference, underflow) = limb.overflowing_sub(1);
            *limb = difference;
            if !underflow {
                break;
            }
        }
    }
}

// Two one-limb operands have an exact two-limb product.
#[inline(always)]
pub(super) fn mul_word(a: U256, b: U256) -> U256 {
    let x = a.as_limbs();
    let y = b.as_limbs();
    if (x[1] | x[2] | x[3] | y[1] | y[2] | y[3]) == 0 {
        let product = (x[0] as u128) * (y[0] as u128);
        U256::from_limbs([product as u64, (product >> 64) as u64, 0, 0])
    } else if (x[1] | x[2] | x[3]) == 0 {
        mul_by_word(b, x[0])
    } else if (y[1] | y[2] | y[3]) == 0 {
        mul_by_word(a, y[0])
    } else {
        a.wrapping_mul(b)
    }
}

// Each product plus its incoming carry fits in u128. The final high carry
// is discarded, exactly as required by multiplication modulo 2^256.
#[inline(always)]
fn mul_by_word(value: U256, word: u64) -> U256 {
    let a = value.as_limbs();
    let p0 = (a[0] as u128) * (word as u128);
    let p1 = (a[1] as u128) * (word as u128) + (p0 >> 64);
    let p2 = (a[2] as u128) * (word as u128) + (p1 >> 64);
    let p3 = a[3].wrapping_mul(word).wrapping_add((p2 >> 64) as u64);
    U256::from_limbs([p0 as u64, p1 as u64, p2 as u64, p3])
}

// Division by zero is an EVM zero result. For two one-limb operands the
// quotient is also one limb. Wider operands use checked advice when enabled,
// and the ordinary U256 algorithm otherwise.
#[inline(always)]
pub(super) fn div_word(a: U256, b: &mut U256) {
    if b.is_zero() {
        return;
    }
    let x = a.as_limbs();
    let y = b.as_limbs();
    if (x[1] | x[2] | x[3] | y[1] | y[2] | y[3]) == 0 {
        *b = U256::from(x[0] / y[0]);
    } else {
        #[cfg(feature = "bigint-inline")]
        // SAFETY: the local input and mutable output are disjoint aligned U256s.
        unsafe {
            jeth_div_rem(a.as_limbs().as_ptr(), b.as_limbs_mut().as_mut_ptr(), 0);
        }
        #[cfg(not(feature = "bigint-inline"))]
        {
            *b = a.wrapping_div(*b);
        }
    }
}

#[inline(always)]
pub(super) fn rem_word(a: U256, b: &mut U256) {
    if b.is_zero() {
        return;
    }
    let x = a.as_limbs();
    let y = b.as_limbs();
    if (x[1] | x[2] | x[3] | y[1] | y[2] | y[3]) == 0 {
        *b = U256::from(x[0] % y[0]);
    } else {
        #[cfg(feature = "bigint-inline")]
        // SAFETY: the local input and mutable output are disjoint aligned U256s.
        unsafe {
            jeth_div_rem(a.as_limbs().as_ptr(), b.as_limbs_mut().as_mut_ptr(), 1);
        }
        #[cfg(not(feature = "bigint-inline"))]
        {
            *b = a.wrapping_rem(*b);
        }
    }
}

/// Implements the ADD instruction - adds two values from stack.
pub fn add<WIRE: InterpreterTypes, H: ?Sized>(
    ip: Ip,
    context: InstructionContext<'_, H, WIRE>,
) -> Ip {
    super::cached::add::<false, _, _>(ip, context, &mut 0, None).into_ip()
}

/// Implements the MUL instruction - multiplies two values from stack.
#[inline(always)]
pub fn mul<WIRE: InterpreterTypes, H: ?Sized>(
    ip: Ip,
    context: InstructionContext<'_, H, WIRE>,
) -> Ip {
    super::cached::mul::<false, _, _>(ip, context, &mut 0, None).into_ip()
}

/// Implements the SUB instruction - subtracts two values from stack.
pub fn sub<WIRE: InterpreterTypes, H: ?Sized>(
    ip: Ip,
    context: InstructionContext<'_, H, WIRE>,
) -> Ip {
    super::cached::sub::<false, _, _>(ip, context, &mut 0, None).into_ip()
}

/// Implements the DIV instruction - divides two values from stack.
#[inline(always)]
pub fn div<WIRE: InterpreterTypes, H: ?Sized>(
    ip: Ip,
    context: InstructionContext<'_, H, WIRE>,
) -> Ip {
    super::cached::div::<false, _, _>(ip, context, &mut 0, None).into_ip()
}

/// Implements the SDIV instruction.
///
/// Performs signed division of two values from stack.
pub fn sdiv<WIRE: InterpreterTypes, H: ?Sized>(
    ip: Ip,
    context: InstructionContext<'_, H, WIRE>,
) -> Ip {
    static_gas!(context.interpreter, SDIV);
    popn_top!([op1], op2, context.interpreter);
    *op2 = i256_div(op1, *op2);
    ip
}

/// Implements the MOD instruction.
///
/// Pops two values from stack and pushes the remainder of their division.
pub fn rem<WIRE: InterpreterTypes, H: ?Sized>(
    ip: Ip,
    context: InstructionContext<'_, H, WIRE>,
) -> Ip {
    static_gas!(context.interpreter, MOD);
    popn_top!([op1], op2, context.interpreter);
    rem_word(op1, op2);
    ip
}

/// Implements the SMOD instruction.
///
/// Performs signed modulo of two values from stack.
pub fn smod<WIRE: InterpreterTypes, H: ?Sized>(
    ip: Ip,
    context: InstructionContext<'_, H, WIRE>,
) -> Ip {
    static_gas!(context.interpreter, SMOD);
    popn_top!([op1], op2, context.interpreter);
    *op2 = i256_mod(op1, *op2);
    ip
}

/// Implements the ADDMOD instruction.
///
/// Pops three values from stack and pushes (a + b) % n.
pub fn addmod<WIRE: InterpreterTypes, H: ?Sized>(
    ip: Ip,
    context: InstructionContext<'_, H, WIRE>,
) -> Ip {
    static_gas!(context.interpreter, ADDMOD);
    popn_top!([op1, op2], op3, context.interpreter);
    *op3 = op1.add_mod(op2, *op3);
    ip
}

/// Implements the MULMOD instruction.
///
/// Pops three values from stack and pushes (a * b) % n.
pub fn mulmod<WIRE: InterpreterTypes, H: ?Sized>(
    ip: Ip,
    context: InstructionContext<'_, H, WIRE>,
) -> Ip {
    static_gas!(context.interpreter, MULMOD);
    popn_top!([op1, op2], op3, context.interpreter);
    mul_mod(&op1, &op2, op3);
    ip
}

#[cfg(feature = "bigint-inline")]
unsafe extern "C" {
    /// Checked unsigned quotient (remainder=0) or remainder (remainder=1).
    /// Signed callers compute magnitudes and signs without trusting advice.
    fn jeth_div_rem(a: *const u64, b: *mut u64, remainder: u64);
    /// jeth guest hook: `(a * b) % m` via the Jolt BIGINT256_MUL inline, the
    /// remainder written over `m` (zero when `m` is zero).
    fn jeth_mul_mod(a: *const u64, b: *const u64, m: *mut u64);
}

#[cfg(feature = "bigint-inline")]
#[inline(always)]
fn mul_mod(a: &U256, b: &U256, m: &mut U256) {
    // SAFETY: `U256` is `repr(transparent)` over `[u64; 4]`; the hook reads
    // 32 bytes from `a` and `b` and rewrites `m` in place.
    unsafe {
        jeth_mul_mod(
            a.as_limbs().as_ptr(),
            b.as_limbs().as_ptr(),
            m.as_limbs_mut().as_mut_ptr(),
        )
    }
}

#[cfg(not(feature = "bigint-inline"))]
#[inline(always)]
fn mul_mod(a: &U256, b: &U256, m: &mut U256) {
    *m = a.mul_mod(*b, *m);
}

/// Implements the EXP instruction - exponentiates two values from stack.
pub fn exp<WIRE: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    context: InstructionContext<'_, H, WIRE>,
) -> Ip {
    static_gas!(context.interpreter, EXP);
    popn_top!([op1], op2, context.interpreter);
    gas!(
        context.interpreter,
        context.host.gas_params().exp_cost(*op2)
    );
    *op2 = op1.pow(*op2);
    ip
}

/// Implements the `SIGNEXTEND` opcode as defined in the Ethereum Yellow Paper.
///
/// In the yellow paper `SIGNEXTEND` is defined to take two inputs, we will call them
/// `x` and `y`, and produce one output.
///
/// The first `t` bits of the output (numbering from the left, starting from 0) are
/// equal to the `t`-th bit of `y`, where `t` is equal to `256 - 8(x + 1)`.
///
/// The remaining bits of the output are equal to the corresponding bits of `y`.
///
/// **Note**: If `x >= 32` then the output is equal to `y` since `t <= 0`.
///
/// To efficiently implement this algorithm in the case `x < 32` we do the following.
///
/// Let `b` be equal to the `t`-th bit of `y` and let `s = 255 - t = 8x + 7`
/// (this is effectively the same index as `t`, but numbering the bits from the
/// right instead of the left).
///
/// We can create a bit mask which is all zeros up to and including the `t`-th bit,
/// and all ones afterwards by computing the quantity `2^s - 1`.
///
/// We can use this mask to compute the output depending on the value of `b`.
///
/// If `b == 1` then the yellow paper says the output should be all ones up to
/// and including the `t`-th bit, followed by the remaining bits of `y`; this is equal to
/// `y | !mask` where `|` is the bitwise `OR` and `!` is bitwise negation.
///
/// Similarly, if `b == 0` then the yellow paper says the output should start with all zeros,
/// then end with bits from `b`; this is equal to `y & mask` where `&` is bitwise `AND`.
#[inline(always)]
pub fn signextend<WIRE: InterpreterTypes, H: ?Sized>(
    ip: Ip,
    context: InstructionContext<'_, H, WIRE>,
) -> Ip {
    static_gas!(context.interpreter, SIGNEXTEND);
    popn_top!([ext], x, context.interpreter);
    // For 31 we also don't need to do anything.
    if ext < U256::from(31) {
        let ext = ext.as_limbs()[0];
        let bit_index = (8 * ext + 7) as usize;
        let bit = x.bit(bit_index);
        let mask = (U256::from(1) << bit_index) - U256::from(1);
        *x = if bit { *x | !mask } else { *x & mask };
    }
    ip
}

#[cfg(test)]
mod small_word_tests {
    use super::{add_word, div_word, mul_word, sub_word};
    use primitives::U256;

    #[test]
    fn small_arithmetic_matches_full_width() {
        let mut values = vec![U256::ZERO, U256::from(1), U256::from(u64::MAX), U256::MAX];
        for limb in 0..4 {
            for x in [1, u64::MAX] {
                let mut words = [0; 4];
                words[limb] = x;
                values.push(U256::from_limbs(words));
            }
        }
        for &a in &values {
            for &b in &values {
                assert_eq!(
                    {
                        let mut result = b;
                        add_word(a, &mut result);
                        result
                    },
                    a.wrapping_add(b)
                );
                assert_eq!(mul_word(a, b), a.wrapping_mul(b));
                assert_eq!(
                    {
                        let mut result = b;
                        div_word(a, &mut result);
                        result
                    },
                    if b.is_zero() {
                        U256::ZERO
                    } else {
                        a.wrapping_div(b)
                    }
                );
            }
        }
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        for _ in 0..128 {
            let mut next = || {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                state
            };
            let a = U256::from_limbs(core::array::from_fn(|_| next()));
            let b = U256::from_limbs(core::array::from_fn(|_| next()));
            for (a, b) in [
                (a, b),
                (U256::from(a.as_limbs()[0]), U256::from(b.as_limbs()[0])),
                (a, U256::from(b.as_limbs()[0])),
                (U256::from(a.as_limbs()[0]), b),
            ] {
                assert_eq!(
                    {
                        let mut result = b;
                        add_word(a, &mut result);
                        result
                    },
                    a.wrapping_add(b)
                );
                assert_eq!(mul_word(a, b), a.wrapping_mul(b));
                assert_eq!(
                    {
                        let mut result = b;
                        div_word(a, &mut result);
                        result
                    },
                    if b.is_zero() {
                        U256::ZERO
                    } else {
                        a.wrapping_div(b)
                    }
                );
            }
        }
    }

    #[test]
    fn one_limb_addend_carries_as_far_as_full_width_addition() {
        let ones = u64::MAX;
        // Words whose low limbs are all ones, so a carry runs through 0, 1, 2 or 3 of the
        // limbs above the low one, stops at a limb that is not all ones, or leaves the word.
        let words = [
            [ones, 0, 0, 0],
            [ones, 5, 0, 0],
            [ones, ones, 0, 0],
            [ones, ones, 7, 0],
            [ones, ones, ones, 0],
            [ones, ones, ones, 9],
            [ones, ones, ones, ones],
            [ones - 1, ones, ones, ones],
            [1, ones, ones, ones],
            [ones, 0, ones, ones],
            [0, 0, 0, 0],
            [0, ones, ones, ones],
        ];
        let addends = [0, 1, 2, ones - 1, ones];
        for limbs in words {
            for addend in addends {
                let a = U256::from(addend);
                let b = U256::from_limbs(limbs);
                let mut result = b;
                add_word(a, &mut result);
                assert_eq!(result, a.wrapping_add(b), "{addend:#x} + {limbs:x?}");
                // The wide operand on top takes the full-width path to the same sum.
                let mut swapped = a;
                add_word(b, &mut swapped);
                assert_eq!(swapped, result, "{limbs:x?} + {addend:#x}");
            }
        }
    }

    #[test]
    fn one_limb_subtrahend_borrows_as_far_as_full_width_subtraction() {
        let ones = u64::MAX;
        // Minuends whose low limbs are zero, so a borrow runs through 0, 1, 2 or 3 of the
        // limbs above the low one, stops at a limb that is not zero, or leaves the word.
        let words = [
            [0, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
            [0, 0, 0, ones],
            [0, 0, 1 << 32, 0],
            [0, ones, 0, 0],
            [5, 0, 0, 0],
            [5, 0, 0, 9],
            [1, 0, 0, 1],
            [ones, 0, 0, 0],
            [ones, ones, ones, ones],
        ];
        let subtrahends = [0, 1, 2, 5, 6, ones - 1, ones];
        for limbs in words {
            for subtrahend in subtrahends {
                let a = U256::from_limbs(limbs);
                let b = U256::from(subtrahend);
                let mut result = b;
                sub_word(a, &mut result);
                assert_eq!(result, a.wrapping_sub(b), "{limbs:x?} - {subtrahend:#x}");
                // With the operands exchanged a wide word underneath takes the
                // full-width path.
                let mut swapped = a;
                sub_word(b, &mut swapped);
                assert_eq!(swapped, b.wrapping_sub(a), "{subtrahend:#x} - {limbs:x?}");
            }
        }
        let mut state = 0x6a09_e667_f3bc_c908u64;
        for _ in 0..256 {
            let mut next = || {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                state
            };
            let a = U256::from_limbs(core::array::from_fn(|_| next()));
            let b = U256::from_limbs(core::array::from_fn(|_| next()));
            for (a, b) in [
                (a, b),
                (U256::from(a.as_limbs()[0]), U256::from(b.as_limbs()[0])),
                (a, U256::from(b.as_limbs()[0])),
                (U256::from(a.as_limbs()[0]), b),
            ] {
                let mut result = b;
                sub_word(a, &mut result);
                assert_eq!(result, a.wrapping_sub(b));
            }
        }
    }
}
