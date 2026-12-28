use super::i256::{i256_div, i256_mod};
use crate::Ip;
use crate::{
    interpreter_types::{InterpreterTypes, StackTr},
    InstructionContext,
};
use context_interface::Host;
use primitives::U256;

#[inline(always)]
pub(super) fn add_word(a: U256, b: U256) -> U256 {
    let x = a.as_limbs();
    let y = b.as_limbs();
    if (x[1] | x[2] | x[3] | y[1] | y[2] | y[3]) == 0 {
        let (low, carry) = x[0].overflowing_add(y[0]);
        U256::from_limbs([low, carry as u64, 0, 0])
    } else {
        a.wrapping_add(b)
    }
}

#[inline(always)]
pub(super) fn sub_word(a: U256, b: U256) -> U256 {
    let x = a.as_limbs();
    let y = b.as_limbs();
    if (x[1] | x[2] | x[3] | y[1] | y[2] | y[3]) == 0 && x[0] >= y[0] {
        U256::from_limbs([x[0] - y[0], 0, 0, 0])
    } else {
        let (l0, b0) = x[0].overflowing_sub(y[0]);
        let (t1, b1a) = x[1].overflowing_sub(y[1]);
        let (l1, b1b) = t1.overflowing_sub(b0 as u64);
        let b1 = b1a | b1b;
        let (t2, b2a) = x[2].overflowing_sub(y[2]);
        let (l2, b2b) = t2.overflowing_sub(b1 as u64);
        let b2 = b2a | b2b;
        let l3 = x[3].wrapping_sub(y[3]).wrapping_sub(b2 as u64);
        U256::from_limbs([l0, l1, l2, l3])
    }
}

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
// quotient is also one limb; retain the ordinary U256 algorithm otherwise.
#[cfg(not(all(target_arch = "riscv64", feature = "div-hints")))]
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
        *b = a.wrapping_div(*b);
    }
}

#[cfg(all(target_arch = "riscv64", feature = "div-hints"))]
#[inline(always)]
pub(super) fn div_word(a: U256, b: &mut U256) {
    div_word_ref(&a, b);
}

#[cfg(not(all(target_arch = "riscv64", feature = "div-hints")))]
#[inline(always)]
pub(super) fn rem_word(a: &U256, b: &mut U256) {
    if !b.is_zero() {
        *b = a.wrapping_rem(*b);
    }
}

#[cfg(all(target_arch = "riscv64", feature = "div-hints"))]
#[inline(always)]
pub(super) fn rem_word(a: &U256, b: &mut U256) {
    // SAFETY: `U256` is `repr(transparent)` over `[u64; 4]`; the hook reads
    // 32 bytes from `a` and `b` and rewrites `b` in place.
    unsafe { jeth_rem_u256(a.as_limbs().as_ptr(), b.as_limbs_mut().as_mut_ptr()) }
}

#[cfg(not(all(target_arch = "riscv64", feature = "div-hints")))]
#[inline(always)]
pub(super) fn div_word_ref(a: &U256, b: &mut U256) {
    div_word(*a, b);
}

#[cfg(all(target_arch = "riscv64", feature = "div-hints"))]
#[inline(always)]
pub(super) fn div_word_ref(a: &U256, b: &mut U256) {
    // SAFETY: `U256` is `repr(transparent)` over `[u64; 4]`; the hook reads
    // 32 bytes from `a` and `b` and rewrites `b` in place.
    unsafe { jeth_div_u256(a.as_limbs().as_ptr(), b.as_limbs_mut().as_mut_ptr()) }
}

/// Implements the ADD instruction - adds two values from stack.
pub fn add<WIRE: InterpreterTypes, H: ?Sized>(
    ip: Ip,
    context: InstructionContext<'_, H, WIRE>,
) -> Ip {
    let mut interpreter = context.into_interpreter();
    static_gas!(interpreter, ADD);
    popn_top!([op1], op2, interpreter);
    *op2 = add_word(op1, *op2);
    ip
}

/// Implements the MUL instruction - multiplies two values from stack.
pub fn mul<WIRE: InterpreterTypes, H: ?Sized>(
    ip: Ip,
    context: InstructionContext<'_, H, WIRE>,
) -> Ip {
    let mut interpreter = context.into_interpreter();
    static_gas!(interpreter, MUL);
    popn_top!([op1], op2, interpreter);
    *op2 = mul_word(op1, *op2);
    ip
}

/// Implements the SUB instruction - subtracts two values from stack.
pub fn sub<WIRE: InterpreterTypes, H: ?Sized>(
    ip: Ip,
    context: InstructionContext<'_, H, WIRE>,
) -> Ip {
    let mut interpreter = context.into_interpreter();
    static_gas!(interpreter, SUB);
    popn_top!([op1], op2, interpreter);
    *op2 = sub_word(op1, *op2);
    ip
}

/// Implements the DIV instruction - divides two values from stack.
pub fn div<WIRE: InterpreterTypes, H: ?Sized>(
    ip: Ip,
    context: InstructionContext<'_, H, WIRE>,
) -> Ip {
    let mut interpreter = context.into_interpreter();
    static_gas!(interpreter, DIV);
    popn_top!([op1], op2, interpreter);
    div_word_ref(&op1, op2);
    ip
}

/// Implements the SDIV instruction.
///
/// Performs signed division of two values from stack.
pub fn sdiv<WIRE: InterpreterTypes, H: ?Sized>(
    ip: Ip,
    context: InstructionContext<'_, H, WIRE>,
) -> Ip {
    let mut interpreter = context.into_interpreter();
    static_gas!(interpreter, SDIV);
    popn_top!([op1], op2, interpreter);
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
    let mut interpreter = context.into_interpreter();
    static_gas!(interpreter, MOD);
    popn_top!([op1], op2, interpreter);
    rem_word(&op1, op2);
    ip
}

/// Implements the SMOD instruction.
///
/// Performs signed modulo of two values from stack.
pub fn smod<WIRE: InterpreterTypes, H: ?Sized>(
    ip: Ip,
    context: InstructionContext<'_, H, WIRE>,
) -> Ip {
    let mut interpreter = context.into_interpreter();
    static_gas!(interpreter, SMOD);
    popn_top!([op1], op2, interpreter);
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
    let mut interpreter = context.into_interpreter();
    static_gas!(interpreter, ADDMOD);
    popn_top!([op1, op2], op3, interpreter);
    add_mod(&op1, &op2, op3);
    ip
}

/// Implements the MULMOD instruction.
///
/// Pops three values from stack and pushes (a * b) % n.
pub fn mulmod<WIRE: InterpreterTypes, H: ?Sized>(
    ip: Ip,
    context: InstructionContext<'_, H, WIRE>,
) -> Ip {
    let mut interpreter = context.into_interpreter();
    static_gas!(interpreter, MULMOD);
    popn_top!([op1, op2], op3, interpreter);
    mul_mod(&op1, &op2, op3);
    ip
}

#[cfg(all(target_arch = "riscv64", feature = "div-hints"))]
unsafe extern "C" {
    fn jeth_div_u256(a: *const u64, b: *mut u64);
    fn jeth_rem_u256(a: *const u64, b: *mut u64);
    fn jeth_add_mod_u256(a: *const u64, b: *const u64, m: *mut u64);
    fn jeth_mul_mod_u256(a: *const u64, b: *const u64, m: *mut u64);
}

#[cfg(all(target_arch = "riscv64", feature = "div-hints"))]
#[inline(always)]
pub(super) fn add_mod(a: &U256, b: &U256, m: &mut U256) {
    // SAFETY: `U256` is `repr(transparent)` over `[u64; 4]`; the hook reads
    // 32 bytes from `a`, `b`, and `m` and rewrites `m` in place.
    unsafe {
        jeth_add_mod_u256(
            a.as_limbs().as_ptr(),
            b.as_limbs().as_ptr(),
            m.as_limbs_mut().as_mut_ptr(),
        )
    }
}

#[cfg(not(all(target_arch = "riscv64", feature = "div-hints")))]
#[inline(always)]
pub(super) fn add_mod(a: &U256, b: &U256, m: &mut U256) {
    *m = a.add_mod(*b, *m);
}

#[cfg(all(
    feature = "bigint-inline",
    not(all(target_arch = "riscv64", feature = "div-hints"))
))]
unsafe extern "C" {
    /// jeth hook, defined in jeth-core's `bigint.rs`: `(a * b) % m`, the
    /// remainder written over `m` (zero when `m` is zero).
    fn jeth_mul_mod(a: *const u64, b: *const u64, m: *mut u64);
}

#[cfg(all(target_arch = "riscv64", feature = "div-hints"))]
#[inline(always)]
pub(super) fn mul_mod(a: &U256, b: &U256, m: &mut U256) {
    // SAFETY: `U256` is `repr(transparent)` over `[u64; 4]`; the hook reads
    // 32 bytes from `a`, `b`, and `m` and rewrites `m` in place.
    unsafe {
        jeth_mul_mod_u256(
            a.as_limbs().as_ptr(),
            b.as_limbs().as_ptr(),
            m.as_limbs_mut().as_mut_ptr(),
        )
    }
}

#[cfg(all(
    feature = "bigint-inline",
    not(all(target_arch = "riscv64", feature = "div-hints"))
))]
#[inline(always)]
pub(super) fn mul_mod(a: &U256, b: &U256, m: &mut U256) {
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

#[cfg(not(any(
    feature = "bigint-inline",
    all(target_arch = "riscv64", feature = "div-hints")
)))]
#[inline(always)]
pub(super) fn mul_mod(a: &U256, b: &U256, m: &mut U256) {
    *m = a.mul_mod(*b, *m);
}

/// Implements the EXP instruction - exponentiates two values from stack.
pub fn exp<WIRE: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    context: InstructionContext<'_, H, WIRE>,
) -> Ip {
    let (mut interpreter, host) = context.split();
    static_gas!(interpreter, EXP);
    popn_top!([op1], op2, interpreter);
    gas!(interpreter, host.gas_params().exp_cost(*op2));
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
pub fn signextend<WIRE: InterpreterTypes, H: ?Sized>(
    ip: Ip,
    context: InstructionContext<'_, H, WIRE>,
) -> Ip {
    let mut interpreter = context.into_interpreter();
    static_gas!(interpreter, SIGNEXTEND);
    popn_top!([ext], x, interpreter);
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
                assert_eq!(add_word(a, b), a.wrapping_add(b));
                assert_eq!(sub_word(a, b), a.wrapping_sub(b));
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
                assert_eq!(add_word(a, b), a.wrapping_add(b));
                assert_eq!(sub_word(a, b), a.wrapping_sub(b));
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
}
