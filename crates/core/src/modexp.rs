//! Stack-allocated 64-bit modular exponentiation (`MODEXP`, precompile `0x05`).
//!
//! Operands up to the EIP-7823 Osaka limit (1024 bytes, 128 `u64` limbs) run on
//! fixed-capacity stack buffers tiered by size (`<= 4`, `<= 36`, `<= 128` limbs);
//! oversized inputs fall back to heap buffers running the same slice kernels.

use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;

/// Maximum limb count handled on the stack (128 * 8 = 1024 bytes, EIP-7823 limit).
const MAX_STACK_LIMBS: usize = 128;
/// Mid-tier stack capacity (36 * 8 = 288 bytes) avoiding 1 KiB zeroing on 256..288-byte inputs.
const MID_STACK_LIMBS: usize = 36;
/// Limb count above which equal-length multiplication uses subtractive Karatsuba.
const KARATSUBA_MUL_THRESHOLD: usize = 20;
/// Limb count above which squaring uses subtractive Karatsuba.
const KARATSUBA_SQ_THRESHOLD: usize = 24;
/// Scratch limbs for 1-level Karatsuba at `MID_STACK_LIMBS` (`4 * 18 + 1 = 73`).
const KARATSUBA_MID_SCRATCH: usize = 96;
/// Scratch limbs for recursive Karatsuba at `MAX_STACK_LIMBS` (`4*(64 + 32 + 16) + 1 = 449`).
const KARATSUBA_MAX_SCRATCH: usize = 512;

/// Computes `base^exp mod modulus` for big-endian byte inputs:
/// - `modulus == 0` returns an empty `Vec`.
/// - Zero results with `modulus != 0` return `vec![0]`.
/// - Nonzero results return minimal big-endian bytes without leading zero bytes.
pub fn modexp(base: &[u8], exp: &[u8], modulus: &[u8]) -> Vec<u8> {
    let m_bytes = strip_leading_zeros(modulus);
    if m_bytes.is_empty() {
        return Vec::new();
    }
    if m_bytes.len() == 1 && m_bytes[0] == 1 {
        return vec![0];
    }
    let e_bytes = strip_leading_zeros(exp);
    if e_bytes.is_empty() {
        return vec![1];
    }
    let b_bytes = strip_leading_zeros(base);
    if b_bytes.is_empty() {
        return vec![0];
    }
    if b_bytes.len() == 1 && b_bytes[0] == 1 {
        return vec![1];
    }

    let m_len = m_bytes.len().div_ceil(8);
    let b_len = b_bytes.len().div_ceil(8);
    if m_len <= 4 && b_len <= 4 {
        return modexp_u256(b_bytes, e_bytes, m_bytes, b_len, m_len);
    }
    if m_len <= MID_STACK_LIMBS && b_len <= MID_STACK_LIMBS {
        return modexp_stack_tier::<
            MID_STACK_LIMBS,
            { 2 * MID_STACK_LIMBS + 1 },
            KARATSUBA_MID_SCRATCH,
        >(b_bytes, e_bytes, m_bytes, b_len, m_len);
    }
    if m_len <= MAX_STACK_LIMBS && b_len <= MAX_STACK_LIMBS {
        return modexp_stack_tier::<
            MAX_STACK_LIMBS,
            { 2 * MAX_STACK_LIMBS + 1 },
            KARATSUBA_MAX_SCRATCH,
        >(b_bytes, e_bytes, m_bytes, b_len, m_len);
    }

    let mut m_buf = vec![0u64; m_len];
    let mut b_buf = vec![0u64; b_len];
    be_bytes_to_limbs(m_bytes, &mut m_buf);
    be_bytes_to_limbs(b_bytes, &mut b_buf);
    let mut out = vec![0u64; m_len];
    let out_len = modexp_limbs_heap(&b_buf, e_bytes, &m_buf, &mut out);
    limbs_to_be_bytes(&out[..out_len])
}

#[inline]
fn strip_leading_zeros(bytes: &[u8]) -> &[u8] {
    let first = bytes.iter().position(|&b| b != 0).unwrap_or(bytes.len());
    &bytes[first..]
}

fn be_bytes_to_limbs(bytes: &[u8], out: &mut [u64]) {
    let rem = bytes.len() & 7;
    let full = bytes.len() >> 3;
    if rem != 0 {
        let mut buf = [0u8; 8];
        buf[8 - rem..].copy_from_slice(&bytes[..rem]);
        out[full] = u64::from_be_bytes(buf);
    }
    #[cfg(target_arch = "riscv64")]
    if full > 0 {
        assert!(out.len() >= full && bytes.len() >= rem + full * 8);
        let m8 = 0x00ff_00ff_00ff_00ffu64;
        let m16 = 0x0000_ffff_0000_ffffu64;
        // SAFETY: `bytes[rem..rem + full * 8]` and `out[..full]` are live non-overlapping buffers;
        // the RV64 guest enables `+unaligned-scalar-mem`, so unaligned 8-byte `ld` is valid.
        unsafe {
            let mut src = bytes.as_ptr().add(rem);
            let end = src.add(full * 8);
            let mut dst = out.as_mut_ptr().add(full - 1);
            core::arch::asm!(
                "2:",
                "ld   {x}, 0({src})",
                "srli {t}, {x}, 8",
                "and  {t}, {t}, {m8}",
                "and  {x}, {x}, {m8}",
                "slli {x}, {x}, 8",
                "or   {x}, {x}, {t}",
                "srli {t}, {x}, 16",
                "and  {t}, {t}, {m16}",
                "and  {x}, {x}, {m16}",
                "slli {x}, {x}, 16",
                "or   {x}, {x}, {t}",
                "srli {t}, {x}, 32",
                "slli {x}, {x}, 32",
                "or   {x}, {x}, {t}",
                "sd   {x}, 0({dst})",
                "addi {src}, {src}, 8",
                "addi {dst}, {dst}, -8",
                "bne  {src}, {end}, 2b",
                src = inout(reg) src,
                end = in(reg) end,
                dst = inout(reg) dst,
                m8 = in(reg) m8,
                m16 = in(reg) m16,
                x = out(reg) _,
                t = out(reg) _,
                options(nostack),
            );
            let _ = (src, dst);
        }
        return;
    }
    #[cfg(not(target_arch = "riscv64"))]
    for (slot, chunk) in out[..full]
        .iter_mut()
        .rev()
        .zip(bytes[rem..].as_chunks::<8>().0.iter())
    {
        *slot = u64::from_be_bytes(*chunk);
    }
}

fn limbs_to_be_bytes(limbs: &[u64]) -> Vec<u8> {
    let len = trim_limbs(limbs);
    if len == 0 {
        return vec![0];
    }
    let top = limbs[len - 1].to_be_bytes();
    let top_skip = (limbs[len - 1].leading_zeros() / 8) as usize;
    let top_len = 8 - top_skip;
    let full = len - 1;
    let total = full * 8 + top_len;
    let mut out = vec![0u8; total];
    out[..top_len].copy_from_slice(&top[top_skip..]);
    #[cfg(target_arch = "riscv64")]
    if full > 0 {
        let m8 = 0x00ff_00ff_00ff_00ffu64;
        let m16 = 0x0000_ffff_0000_ffffu64;
        // SAFETY: `limbs[..full]` and `out[top_len..top_len + full * 8]` are live non-overlapping
        // buffers; the RV64 guest enables `+unaligned-scalar-mem`, so unaligned 8-byte `sd` is valid.
        unsafe {
            let mut src = limbs.as_ptr().add(full - 1);
            let mut dst = out.as_mut_ptr().add(top_len);
            let end = dst.add(full * 8);
            core::arch::asm!(
                "2:",
                "ld   {x}, 0({src})",
                "srli {t}, {x}, 8",
                "and  {t}, {t}, {m8}",
                "and  {x}, {x}, {m8}",
                "slli {x}, {x}, 8",
                "or   {x}, {x}, {t}",
                "srli {t}, {x}, 16",
                "and  {t}, {t}, {m16}",
                "and  {x}, {x}, {m16}",
                "slli {x}, {x}, 16",
                "or   {x}, {x}, {t}",
                "srli {t}, {x}, 32",
                "slli {x}, {x}, 32",
                "or   {x}, {x}, {t}",
                "sd   {x}, 0({dst})",
                "addi {src}, {src}, -8",
                "addi {dst}, {dst}, 8",
                "bne  {dst}, {end}, 2b",
                src = inout(reg) src,
                dst = inout(reg) dst,
                end = in(reg) end,
                m8 = in(reg) m8,
                m16 = in(reg) m16,
                x = out(reg) _,
                t = out(reg) _,
                options(nostack),
            );
            let _ = (src, dst);
        }
        return out;
    }
    #[cfg(not(target_arch = "riscv64"))]
    for (dst, &limb) in out[top_len..]
        .as_chunks_mut::<8>()
        .0
        .iter_mut()
        .zip(limbs[..full].iter().rev())
    {
        *dst = limb.to_be_bytes();
    }
    out
}

#[inline]
fn trim_limbs(limbs: &[u64]) -> usize {
    let mut n = limbs.len();
    while n > 0 && limbs[n - 1] == 0 {
        n -= 1;
    }
    n
}

#[inline]
fn cmp_same_len(lhs: &[u64], rhs: &[u64]) -> Ordering {
    for i in (0..lhs.len()).rev() {
        if lhs[i] != rhs[i] {
            return lhs[i].cmp(&rhs[i]);
        }
    }
    Ordering::Equal
}

#[inline]
fn add_same_len(dst: &mut [u64], rhs: &[u64]) -> u64 {
    let n = dst.len();
    let dst = &mut dst[..n];
    let rhs = &rhs[..n];
    let mut carry = 0u64;
    for i in 0..n {
        let (s1, c1) = dst[i].overflowing_add(rhs[i]);
        let (s2, c2) = s1.overflowing_add(carry);
        dst[i] = s2;
        carry = u64::from(c1) + u64::from(c2);
    }
    carry
}

#[inline]
fn add_into(dst: &mut [u64], lhs: &[u64], rhs: &[u64]) -> u64 {
    let n = dst.len();
    let dst = &mut dst[..n];
    let lhs = &lhs[..n];
    let rhs = &rhs[..n];
    let mut carry = 0u64;
    for i in 0..n {
        let (s1, c1) = lhs[i].overflowing_add(rhs[i]);
        let (s2, c2) = s1.overflowing_add(carry);
        dst[i] = s2;
        carry = u64::from(c1) + u64::from(c2);
    }
    carry
}

#[inline]
fn sub_same_len(dst: &mut [u64], rhs: &[u64]) -> u64 {
    let n = dst.len();
    let dst = &mut dst[..n];
    let rhs = &rhs[..n];
    let mut borrow = 0u64;
    for i in 0..n {
        let (d1, b1) = dst[i].overflowing_sub(rhs[i]);
        let (d2, b2) = d1.overflowing_sub(borrow);
        dst[i] = d2;
        borrow = u64::from(b1) + u64::from(b2);
    }
    borrow
}

#[inline]
fn propagate_carry(slice: &mut [u64], mut carry: u64) -> u64 {
    for limb in slice {
        if carry == 0 {
            return 0;
        }
        let (sum, c) = limb.overflowing_add(carry);
        *limb = sum;
        carry = u64::from(c);
    }
    carry
}

/// Requires `0 <= shift < 64` (enforced by callers using `leading_zeros` / `trailing_zeros` on nonzero limbs).
#[inline]
fn shl_limbs(src: &[u64], dst: &mut [u64], shift: u32) -> u64 {
    let n = src.len();
    let src = &src[..n];
    let dst = &mut dst[..n];
    if shift == 0 {
        dst.copy_from_slice(src);
        return 0;
    }
    let inv = 64 - shift;
    let mut carry = 0u64;
    for i in 0..n {
        let word = src[i];
        dst[i] = (word << shift) | carry;
        carry = word >> inv;
    }
    carry
}

/// Requires `0 <= shift < 64`.
#[inline]
fn shr_limbs(src: &[u64], dst: &mut [u64], shift: u32) {
    let n = src.len();
    let src = &src[..n];
    let dst = &mut dst[..n];
    if shift == 0 {
        dst.copy_from_slice(src);
        return;
    }
    let inv = 64 - shift;
    let mut carry = 0u64;
    for i in (0..n).rev() {
        let word = src[i];
        dst[i] = (word >> shift) | carry;
        carry = word << inv;
    }
}

#[inline]
fn addmul_1(dst: &mut [u64], src: &[u64], mul: u64) -> u64 {
    let n = src.len();
    let dst = &mut dst[..n];
    let src = &src[..n];
    let m = u128::from(mul);
    let mut carry = 0u64;
    for i in 0..n {
        let wide = u128::from(dst[i]) + u128::from(src[i]) * m + u128::from(carry);
        dst[i] = wide as u64;
        carry = (wide >> 64) as u64;
    }
    carry
}

#[inline]
fn addmul_2(dst: &mut [u64], src: &[u64], m0: u64, m1: u64) -> (u64, u64) {
    let n = src.len();
    let dst = &mut dst[..n];
    let src = &src[..n];
    let b0 = u128::from(m0);
    let b1 = u128::from(m1);
    let mut c0 = 0u64;
    let mut c1 = 0u64;
    for i in 0..n {
        let ai = u128::from(src[i]);
        let p0 = ai * b0 + u128::from(dst[i]) + u128::from(c0);
        dst[i] = p0 as u64;
        let p1 = ai * b1 + u128::from(c1) + (p0 >> 64);
        c0 = p1 as u64;
        c1 = (p1 >> 64) as u64;
    }
    (c0, c1)
}

/// Computes `dst[..n] += src[..n] * (m0 + m1*B + m2*B^2 + m3*B^3)`, returning the 4-limb carry
/// `[c0, c1, c2, c3]` aligned to `dst[n..n+4]`.
///
/// Each intermediate sum `src[i] * m_j + c_j + carry_in <= (B - 1)^2 + 2*(B - 1) = B^2 - 1`,
/// so carry propagation never overflows `u64`.
#[cfg(not(target_arch = "riscv64"))]
#[inline]
fn addmul_4(dst: &mut [u64], src: &[u64], m0: u64, m1: u64, m2: u64, m3: u64) -> [u64; 4] {
    let n = src.len();
    let dst = &mut dst[..n];
    let src = &src[..n];
    let b0 = u128::from(m0);
    let b1 = u128::from(m1);
    let b2 = u128::from(m2);
    let b3 = u128::from(m3);
    let mut c0 = 0u64;
    let mut c1 = 0u64;
    let mut c2 = 0u64;
    let mut c3 = 0u64;
    for i in 0..n {
        let ai = u128::from(src[i]);
        let p0 = ai * b0 + u128::from(dst[i]) + u128::from(c0);
        dst[i] = p0 as u64;
        let p1 = ai * b1 + u128::from(c1) + (p0 >> 64);
        c0 = p1 as u64;
        let p2 = ai * b2 + u128::from(c2) + (p1 >> 64);
        c1 = p2 as u64;
        let p3 = ai * b3 + u128::from(c3) + (p2 >> 64);
        c2 = p3 as u64;
        c3 = (p3 >> 64) as u64;
    }
    [c0, c1, c2, c3]
}

/// RV64IM 2x-unrolled 4-limb multiply-add (9.125 instructions per 64x64 product).
#[cfg(target_arch = "riscv64")]
#[inline(never)]
fn addmul_4(dst: &mut [u64], src: &[u64], m0: u64, m1: u64, m2: u64, m3: u64) -> [u64; 4] {
    let len = src.len();
    assert!(dst.len() >= len);
    if len == 0 {
        return [0; 4];
    }
    let mut dst_ptr = dst.as_mut_ptr();
    let mut src_ptr = src.as_ptr();
    let mut rem = len;
    let mut c0 = 0u64;
    let mut c1 = 0u64;
    let mut c2 = 0u64;
    let mut c3 = 0u64;
    // SAFETY: `dst` and `src` are valid non-overlapping slices of length at least `len`;
    // the loop accesses strictly `0..len` elements and uses only RV64IM instructions.
    unsafe {
        core::arch::asm!(
            "andi {k}, {rem}, 1",
            "beqz {k}, 2f",
            "ld {a}, 0({src})",
            "ld {d}, 0({dst})",
            "mul {lo}, {a}, {m0}",
            "mulhu {hi}, {a}, {m0}",
            "add {s}, {d}, {c0}",
            "sltu {k}, {s}, {d}",
            "add {d}, {s}, {lo}",
            "sltu {s}, {d}, {s}",
            "sd {d}, 0({dst})",
            "add {hi}, {hi}, {k}",
            "add {hi}, {hi}, {s}",
            "mul {lo}, {a}, {m1}",
            "mulhu {d}, {a}, {m1}",
            "add {s}, {lo}, {c1}",
            "sltu {k}, {s}, {lo}",
            "add {c0}, {s}, {hi}",
            "sltu {s}, {c0}, {s}",
            "add {d}, {d}, {k}",
            "add {hi}, {d}, {s}",
            "mul {lo}, {a}, {m2}",
            "mulhu {d}, {a}, {m2}",
            "add {s}, {lo}, {c2}",
            "sltu {k}, {s}, {lo}",
            "add {c1}, {s}, {hi}",
            "sltu {s}, {c1}, {s}",
            "add {d}, {d}, {k}",
            "add {hi}, {d}, {s}",
            "mul {lo}, {a}, {m3}",
            "mulhu {d}, {a}, {m3}",
            "add {s}, {lo}, {c3}",
            "sltu {k}, {s}, {lo}",
            "add {c2}, {s}, {hi}",
            "sltu {s}, {c2}, {s}",
            "add {d}, {d}, {k}",
            "add {c3}, {d}, {s}",
            "addi {src}, {src}, 8",
            "addi {dst}, {dst}, 8",
            "addi {rem}, {rem}, -1",
            "2:",
            "beqz {rem}, 4f",
            "slli {k}, {rem}, 3",
            "add {rem}, {src}, {k}",
            "3:",
            "ld {a}, 0({src})",
            "ld {d}, 0({dst})",
            "mul {lo}, {a}, {m0}",
            "mulhu {hi}, {a}, {m0}",
            "add {s}, {d}, {c0}",
            "sltu {k}, {s}, {d}",
            "add {d}, {s}, {lo}",
            "sltu {s}, {d}, {s}",
            "sd {d}, 0({dst})",
            "add {hi}, {hi}, {k}",
            "add {hi}, {hi}, {s}",
            "mul {lo}, {a}, {m1}",
            "mulhu {d}, {a}, {m1}",
            "add {s}, {lo}, {c1}",
            "sltu {k}, {s}, {lo}",
            "add {c0}, {s}, {hi}",
            "sltu {s}, {c0}, {s}",
            "add {d}, {d}, {k}",
            "add {hi}, {d}, {s}",
            "mul {lo}, {a}, {m2}",
            "mulhu {d}, {a}, {m2}",
            "add {s}, {lo}, {c2}",
            "sltu {k}, {s}, {lo}",
            "add {c1}, {s}, {hi}",
            "sltu {s}, {c1}, {s}",
            "add {d}, {d}, {k}",
            "add {hi}, {d}, {s}",
            "mul {lo}, {a}, {m3}",
            "mulhu {d}, {a}, {m3}",
            "add {s}, {lo}, {c3}",
            "sltu {k}, {s}, {lo}",
            "add {c2}, {s}, {hi}",
            "sltu {s}, {c2}, {s}",
            "add {d}, {d}, {k}",
            "add {c3}, {d}, {s}",
            "ld {a}, 8({src})",
            "ld {d}, 8({dst})",
            "mul {lo}, {a}, {m0}",
            "mulhu {hi}, {a}, {m0}",
            "add {s}, {d}, {c0}",
            "sltu {k}, {s}, {d}",
            "add {d}, {s}, {lo}",
            "sltu {s}, {d}, {s}",
            "sd {d}, 8({dst})",
            "add {hi}, {hi}, {k}",
            "add {hi}, {hi}, {s}",
            "mul {lo}, {a}, {m1}",
            "mulhu {d}, {a}, {m1}",
            "add {s}, {lo}, {c1}",
            "sltu {k}, {s}, {lo}",
            "add {c0}, {s}, {hi}",
            "sltu {s}, {c0}, {s}",
            "add {d}, {d}, {k}",
            "add {hi}, {d}, {s}",
            "mul {lo}, {a}, {m2}",
            "mulhu {d}, {a}, {m2}",
            "add {s}, {lo}, {c2}",
            "sltu {k}, {s}, {lo}",
            "add {c1}, {s}, {hi}",
            "sltu {s}, {c1}, {s}",
            "add {d}, {d}, {k}",
            "add {hi}, {d}, {s}",
            "mul {lo}, {a}, {m3}",
            "mulhu {d}, {a}, {m3}",
            "add {s}, {lo}, {c3}",
            "sltu {k}, {s}, {lo}",
            "add {c2}, {s}, {hi}",
            "sltu {s}, {c2}, {s}",
            "add {d}, {d}, {k}",
            "add {c3}, {d}, {s}",
            "addi {src}, {src}, 16",
            "addi {dst}, {dst}, 16",
            "bne {src}, {rem}, 3b",
            "4:",
            src = inout(reg) src_ptr,
            dst = inout(reg) dst_ptr,
            rem = inout(reg) rem,
            m0 = in(reg) m0,
            m1 = in(reg) m1,
            m2 = in(reg) m2,
            m3 = in(reg) m3,
            c0 = inout(reg) c0,
            c1 = inout(reg) c1,
            c2 = inout(reg) c2,
            c3 = inout(reg) c3,
            a = out(reg) _,
            d = out(reg) _,
            lo = out(reg) _,
            hi = out(reg) _,
            s = out(reg) _,
            k = out(reg) _,
            options(nostack),
        );
    }
    let _ = (src_ptr, dst_ptr, rem);
    [c0, c1, c2, c3]
}

/// Computes `dst[..n] -= src[..n] * mul`, returning the borrow limb out.
#[inline]
fn submul_1(dst: &mut [u64], src: &[u64], mul: u64) -> u64 {
    let n = src.len();
    let dst = &mut dst[..n];
    let src = &src[..n];
    let m = u128::from(mul);
    let mut borrow = 0u64;
    for i in 0..n {
        let prod = u128::from(src[i]) * m + u128::from(borrow);
        let sub_lo = prod as u64;
        let sub_hi = (prod >> 64) as u64;
        let (diff, b) = dst[i].overflowing_sub(sub_lo);
        dst[i] = diff;
        borrow = sub_hi + u64::from(b);
    }
    borrow
}

/// Computes `dst[..n] -= src[..n] * (q0 + q1*B + q2*B^2 + q3*B^3)`, returning the 4-limb borrow
/// `[b0, b1, b2, b3]` aligned to `dst[n..n+4]`.
///
/// The borrow out of step 0 satisfies `brw0 * B = src[i]*q0 + b0 - dst[i] + diff <= B^2 - 1`,
/// so `brw0 <= B - 1` and every subsequent step fits in `u128` without overflow.
#[cfg(not(target_arch = "riscv64"))]
#[inline]
fn submul_4(dst: &mut [u64], src: &[u64], q0: u64, q1: u64, q2: u64, q3: u64) -> [u64; 4] {
    let n = src.len();
    let dst = &mut dst[..n];
    let src = &src[..n];
    let m0 = u128::from(q0);
    let m1 = u128::from(q1);
    let m2 = u128::from(q2);
    let m3 = u128::from(q3);
    let mut b0 = 0u64;
    let mut b1 = 0u64;
    let mut b2 = 0u64;
    let mut b3 = 0u64;
    for i in 0..n {
        let ai = u128::from(src[i]);
        let p0 = ai * m0 + u128::from(b0);
        let (diff, sub_b) = dst[i].overflowing_sub(p0 as u64);
        dst[i] = diff;
        let brw0 = (p0 >> 64) + u128::from(sub_b);
        let p1 = ai * m1 + u128::from(b1) + brw0;
        b0 = p1 as u64;
        let p2 = ai * m2 + u128::from(b2) + (p1 >> 64);
        b1 = p2 as u64;
        let p3 = ai * m3 + u128::from(b3) + (p2 >> 64);
        b2 = p3 as u64;
        b3 = (p3 >> 64) as u64;
    }
    [b0, b1, b2, b3]
}

/// RV64IM 2x-unrolled 4-limb multiply-subtract (9.125 instructions per 64x64 product).
#[cfg(target_arch = "riscv64")]
#[inline(never)]
fn submul_4(dst: &mut [u64], src: &[u64], q0: u64, q1: u64, q2: u64, q3: u64) -> [u64; 4] {
    let len = src.len();
    assert!(dst.len() >= len);
    if len == 0 {
        return [0; 4];
    }
    let mut dst_ptr = dst.as_mut_ptr();
    let mut src_ptr = src.as_ptr();
    let mut rem = len;
    let mut b0 = 0u64;
    let mut b1 = 0u64;
    let mut b2 = 0u64;
    let mut b3 = 0u64;
    // SAFETY: `dst` and `src` are valid non-overlapping slices of length at least `len`;
    // the loop accesses strictly `0..len` elements and uses only RV64IM instructions.
    unsafe {
        core::arch::asm!(
            "andi {k}, {rem}, 1",
            "beqz {k}, 2f",
            "ld {a}, 0({src})",
            "ld {d}, 0({dst})",
            "mul {lo}, {a}, {q0}",
            "mulhu {hi}, {a}, {q0}",
            "add {s}, {lo}, {b0}",
            "sltu {k}, {s}, {lo}",
            "sub {lo}, {d}, {s}",
            "sltu {s}, {d}, {s}",
            "sd {lo}, 0({dst})",
            "add {hi}, {hi}, {k}",
            "add {hi}, {hi}, {s}",
            "mul {lo}, {a}, {q1}",
            "mulhu {d}, {a}, {q1}",
            "add {s}, {lo}, {b1}",
            "sltu {k}, {s}, {lo}",
            "add {b0}, {s}, {hi}",
            "sltu {s}, {b0}, {s}",
            "add {d}, {d}, {k}",
            "add {hi}, {d}, {s}",
            "mul {lo}, {a}, {q2}",
            "mulhu {d}, {a}, {q2}",
            "add {s}, {lo}, {b2}",
            "sltu {k}, {s}, {lo}",
            "add {b1}, {s}, {hi}",
            "sltu {s}, {b1}, {s}",
            "add {d}, {d}, {k}",
            "add {hi}, {d}, {s}",
            "mul {lo}, {a}, {q3}",
            "mulhu {d}, {a}, {q3}",
            "add {s}, {lo}, {b3}",
            "sltu {k}, {s}, {lo}",
            "add {b2}, {s}, {hi}",
            "sltu {s}, {b2}, {s}",
            "add {d}, {d}, {k}",
            "add {b3}, {d}, {s}",
            "addi {src}, {src}, 8",
            "addi {dst}, {dst}, 8",
            "addi {rem}, {rem}, -1",
            "2:",
            "beqz {rem}, 4f",
            "slli {k}, {rem}, 3",
            "add {rem}, {src}, {k}",
            "3:",
            "ld {a}, 0({src})",
            "ld {d}, 0({dst})",
            "mul {lo}, {a}, {q0}",
            "mulhu {hi}, {a}, {q0}",
            "add {s}, {lo}, {b0}",
            "sltu {k}, {s}, {lo}",
            "sub {lo}, {d}, {s}",
            "sltu {s}, {d}, {s}",
            "sd {lo}, 0({dst})",
            "add {hi}, {hi}, {k}",
            "add {hi}, {hi}, {s}",
            "mul {lo}, {a}, {q1}",
            "mulhu {d}, {a}, {q1}",
            "add {s}, {lo}, {b1}",
            "sltu {k}, {s}, {lo}",
            "add {b0}, {s}, {hi}",
            "sltu {s}, {b0}, {s}",
            "add {d}, {d}, {k}",
            "add {hi}, {d}, {s}",
            "mul {lo}, {a}, {q2}",
            "mulhu {d}, {a}, {q2}",
            "add {s}, {lo}, {b2}",
            "sltu {k}, {s}, {lo}",
            "add {b1}, {s}, {hi}",
            "sltu {s}, {b1}, {s}",
            "add {d}, {d}, {k}",
            "add {hi}, {d}, {s}",
            "mul {lo}, {a}, {q3}",
            "mulhu {d}, {a}, {q3}",
            "add {s}, {lo}, {b3}",
            "sltu {k}, {s}, {lo}",
            "add {b2}, {s}, {hi}",
            "sltu {s}, {b2}, {s}",
            "add {d}, {d}, {k}",
            "add {b3}, {d}, {s}",
            "ld {a}, 8({src})",
            "ld {d}, 8({dst})",
            "mul {lo}, {a}, {q0}",
            "mulhu {hi}, {a}, {q0}",
            "add {s}, {lo}, {b0}",
            "sltu {k}, {s}, {lo}",
            "sub {lo}, {d}, {s}",
            "sltu {s}, {d}, {s}",
            "sd {lo}, 8({dst})",
            "add {hi}, {hi}, {k}",
            "add {hi}, {hi}, {s}",
            "mul {lo}, {a}, {q1}",
            "mulhu {d}, {a}, {q1}",
            "add {s}, {lo}, {b1}",
            "sltu {k}, {s}, {lo}",
            "add {b0}, {s}, {hi}",
            "sltu {s}, {b0}, {s}",
            "add {d}, {d}, {k}",
            "add {hi}, {d}, {s}",
            "mul {lo}, {a}, {q2}",
            "mulhu {d}, {a}, {q2}",
            "add {s}, {lo}, {b2}",
            "sltu {k}, {s}, {lo}",
            "add {b1}, {s}, {hi}",
            "sltu {s}, {b1}, {s}",
            "add {d}, {d}, {k}",
            "add {hi}, {d}, {s}",
            "mul {lo}, {a}, {q3}",
            "mulhu {d}, {a}, {q3}",
            "add {s}, {lo}, {b3}",
            "sltu {k}, {s}, {lo}",
            "add {b2}, {s}, {hi}",
            "sltu {s}, {b2}, {s}",
            "add {d}, {d}, {k}",
            "add {b3}, {d}, {s}",
            "addi {src}, {src}, 16",
            "addi {dst}, {dst}, 16",
            "bne {src}, {rem}, 3b",
            "4:",
            src = inout(reg) src_ptr,
            dst = inout(reg) dst_ptr,
            rem = inout(reg) rem,
            q0 = in(reg) q0,
            q1 = in(reg) q1,
            q2 = in(reg) q2,
            q3 = in(reg) q3,
            b0 = inout(reg) b0,
            b1 = inout(reg) b1,
            b2 = inout(reg) b2,
            b3 = inout(reg) b3,
            a = out(reg) _,
            d = out(reg) _,
            lo = out(reg) _,
            hi = out(reg) _,
            s = out(reg) _,
            k = out(reg) _,
            options(nostack),
        );
    }
    let _ = (src_ptr, dst_ptr, rem);
    [b0, b1, b2, b3]
}

/// Full product `out[..a.len() + b.len()] = a * b`. Overwrites `out`.
fn schoolbook_mul(out: &mut [u64], a: &[u64], b: &[u64]) {
    let na = a.len();
    let nb = b.len();
    out[..na + nb].fill(0);
    let mut idx = 0;
    while idx + 4 <= nb {
        let carries = addmul_4(
            &mut out[idx..idx + na],
            a,
            b[idx],
            b[idx + 1],
            b[idx + 2],
            b[idx + 3],
        );
        out[idx + na..idx + na + 4].copy_from_slice(&carries);
        idx += 4;
    }
    while idx + 2 <= nb {
        let (c0, c1) = addmul_2(&mut out[idx..idx + na], a, b[idx], b[idx + 1]);
        out[idx + na] = c0;
        out[idx + na + 1] = c1;
        idx += 2;
    }
    if idx < nb {
        out[idx + na] = addmul_1(&mut out[idx..idx + na], a, b[idx]);
    }
}

/// Low-half product `out[..n] = (lhs * rhs) mod 2^(64*n)`. Overwrites `out[..n]`.
fn low_mul(out: &mut [u64], lhs: &[u64], rhs: &[u64], n: usize) {
    let out = &mut out[..n];
    out.fill(0);
    let na = lhs.len().min(n);
    let nb = rhs.len().min(n);
    let mut idx = 0;
    while idx + 4 <= nb {
        let avail = n - idx;
        let take = na.min(avail);
        let carries = addmul_4(
            &mut out[idx..idx + take],
            &lhs[..take],
            rhs[idx],
            rhs[idx + 1],
            rhs[idx + 2],
            rhs[idx + 3],
        );
        let rem_tail = (avail - take).min(4);
        out[idx + take..idx + take + rem_tail].copy_from_slice(&carries[..rem_tail]);
        idx += 4;
    }
    while idx + 2 <= nb {
        let avail = n - idx;
        let take = na.min(avail);
        let (c0, c1) = addmul_2(
            &mut out[idx..idx + take],
            &lhs[..take],
            rhs[idx],
            rhs[idx + 1],
        );
        if take < avail {
            out[idx + take] = c0;
            if take + 1 < avail {
                out[idx + take + 1] = c1;
            }
        }
        idx += 2;
    }
    if idx < nb {
        let avail = n - idx;
        let take = na.min(avail);
        let carry = addmul_1(&mut out[idx..idx + take], &lhs[..take], rhs[idx]);
        if take < avail {
            out[idx + take] = carry;
        }
    }
}

/// Fused doubling (`out <<= 1`) and diagonal-square addition (`out[2*i..2*i+2] += a[i]^2`)
/// for `schoolbook_sq`.
#[cfg(not(target_arch = "riscv64"))]
#[inline]
fn double_and_add_diag(out: &mut [u64], a: &[u64]) {
    let n = a.len();
    let mut sh = 0u64;
    let mut dc = 0u64;
    for i in 0..n {
        let w0 = out[2 * i];
        let w1 = out[2 * i + 1];
        let d0 = (w0 << 1) | sh;
        let d1 = (w1 << 1) | (w0 >> 63);
        sh = w1 >> 63;

        let ai = u128::from(a[i]);
        let sq = ai * ai;
        // lo(ai^2) % 4 <= 1 and hi(ai^2) <= B - 2 prevent u64 overflow.
        let lo = (sq as u64) + dc;
        let hi = (sq >> 64) as u64;
        let (s0, c0) = d0.overflowing_add(lo);
        out[2 * i] = s0;
        let (s1, c1) = d1.overflowing_add(hi + u64::from(c0));
        out[2 * i + 1] = s1;
        dc = u64::from(c1);
    }
}

/// RV64IM fused doubling + diagonal-square pass (22 instructions per limb).
#[cfg(target_arch = "riscv64")]
#[inline]
fn double_and_add_diag(out: &mut [u64], a: &[u64]) {
    let n = a.len();
    assert!(out.len() >= 2 * n);
    if n == 0 {
        return;
    }
    let mut a_ptr = a.as_ptr();
    let mut out_ptr = out.as_mut_ptr();
    let mut sh = 0u64;
    let mut dc = 0u64;
    // SAFETY: `a[..n]` and `out[..2*n]` are valid non-overlapping slices; the loop accesses
    // strictly `0..n` of `a` and `0..2*n` of `out` using only RV64IM instructions.
    unsafe {
        let end = a_ptr.add(n);
        core::arch::asm!(
            "2:",
            "ld    {ai}, 0({a})",
            "ld    {w0}, 0({out})",
            "ld    {w1}, 8({out})",
            "srli  {k},  {w0}, 63",
            "slli  {w0}, {w0}, 1",
            "or    {w0}, {w0}, {sh}",
            "srli  {sh}, {w1}, 63",
            "slli  {w1}, {w1}, 1",
            "or    {w1}, {w1}, {k}",
            "mul   {lo}, {ai}, {ai}",
            "mulhu {hi}, {ai}, {ai}",
            "add   {lo}, {lo}, {dc}",
            "add   {w0}, {w0}, {lo}",
            "sltu  {k},  {w0}, {lo}",
            "add   {hi}, {hi}, {k}",
            "add   {w1}, {w1}, {hi}",
            "sltu  {dc}, {w1}, {hi}",
            "sd    {w0}, 0({out})",
            "sd    {w1}, 8({out})",
            "addi  {a},   {a},   8",
            "addi  {out}, {out}, 16",
            "bne   {a},   {end}, 2b",
            a = inout(reg) a_ptr,
            end = in(reg) end,
            out = inout(reg) out_ptr,
            sh = inout(reg) sh,
            dc = inout(reg) dc,
            ai = out(reg) _,
            w0 = out(reg) _,
            w1 = out(reg) _,
            lo = out(reg) _,
            hi = out(reg) _,
            k = out(reg) _,
            options(nostack),
        );
    }
    let _ = (a_ptr, out_ptr, sh, dc);
}

/// Full square `out[..2*a.len()] = a^2`. Overwrites `out`.
fn schoolbook_sq(out: &mut [u64], a: &[u64]) {
    let n = a.len();
    let out = &mut out[..2 * n];
    out.fill(0);
    let mut idx = 0;
    while idx + 4 <= n {
        if idx + 4 < n {
            let tail = &a[idx + 4..n];
            let carries = addmul_4(
                &mut out[2 * idx + 4..idx + n],
                tail,
                a[idx],
                a[idx + 1],
                a[idx + 2],
                a[idx + 3],
            );
            // Total accumulated strictly-upper sum before block `idx` is `< B^(idx + n)`,
            // so `out[idx + n..idx + n + 4]` is zero.
            out[idx + n..idx + n + 4].copy_from_slice(&carries);
        }

        // 6-product local upper triangle on a[idx..idx+4].
        let a0 = u128::from(a[idx]);
        let a1 = u128::from(a[idx + 1]);
        let a2 = u128::from(a[idx + 2]);
        let a3 = u128::from(a[idx + 3]);
        let p01 = a0 * a1;
        let p02 = a0 * a2 + (p01 >> 64);
        let p03 = a0 * a3 + (p02 >> 64);
        let p12 = a1 * a2 + u128::from(p03 as u64);
        let p13 = a1 * a3 + (p03 >> 64) + (p12 >> 64);
        let p23 = a2 * a3 + (p13 >> 64);
        let tri = [
            p01 as u64,
            p02 as u64,
            p12 as u64,
            p13 as u64,
            p23 as u64,
            (p23 >> 64) as u64,
        ];
        let carry = add_same_len(&mut out[2 * idx + 1..2 * idx + 7], &tri);
        propagate_carry(&mut out[2 * idx + 7..], carry);
        idx += 4;
    }
    while idx + 1 < n {
        let rest = &a[idx + 1..n];
        let carry = addmul_1(&mut out[2 * idx + 1..idx + n], rest, a[idx]);
        propagate_carry(&mut out[idx + n..], carry);
        idx += 1;
    }
    double_and_add_diag(out, a);
}

/// Computes `|lhs - rhs|` into `out[..lhs.len()]` where `rhs.len() <= lhs.len()`,
/// returning `true` when `lhs < rhs`.
fn abs_diff_limbs(lhs: &[u64], rhs: &[u64], out: &mut [u64]) -> bool {
    let n = lhs.len();
    let m = rhs.len();
    let mut cmp = Ordering::Equal;
    for &limb in lhs[m..n].iter().rev() {
        if limb != 0 {
            cmp = Ordering::Greater;
            break;
        }
    }
    if cmp == Ordering::Equal {
        for i in (0..m).rev() {
            if lhs[i] != rhs[i] {
                cmp = lhs[i].cmp(&rhs[i]);
                break;
            }
        }
    }
    if cmp == Ordering::Less {
        let mut borrow = 0u64;
        for i in 0..m {
            let (d1, b1) = rhs[i].overflowing_sub(lhs[i]);
            let (d2, b2) = d1.overflowing_sub(borrow);
            out[i] = d2;
            borrow = u64::from(b1) + u64::from(b2);
        }
        out[m..n].fill(0);
        true
    } else {
        let mut borrow = 0u64;
        for i in 0..m {
            let (d1, b1) = lhs[i].overflowing_sub(rhs[i]);
            let (d2, b2) = d1.overflowing_sub(borrow);
            out[i] = d2;
            borrow = u64::from(b1) + u64::from(b2);
        }
        for i in m..n {
            let (d, b) = lhs[i].overflowing_sub(borrow);
            out[i] = d;
            borrow = u64::from(b);
        }
        false
    }
}

/// Equal-length multiplication `out[..2*n] = a[..n] * b[..n]` using subtractive Karatsuba.
fn karatsuba_mul(out: &mut [u64], a: &[u64], b: &[u64], scratch: &mut [u64]) {
    let n = a.len();
    if n < KARATSUBA_MUL_THRESHOLD {
        schoolbook_mul(out, a, b);
        return;
    }
    let lo = n / 2;
    let hi = n - lo;
    let (a0, a1) = a.split_at(lo);
    let (b0, b1) = b.split_at(lo);

    let (z0, z2) = out[..2 * n].split_at_mut(2 * lo);
    karatsuba_mul(z0, a0, b0, scratch);
    karatsuba_mul(z2, a1, b1, scratch);

    let (p, rest) = scratch.split_at_mut(2 * hi);
    let (da, rest) = rest.split_at_mut(hi);
    let (db, sub_scratch) = rest.split_at_mut(hi);
    let neg_a = abs_diff_limbs(a1, a0, da);
    let neg_b = abs_diff_limbs(b1, b0, db);
    karatsuba_mul(p, da, db, sub_scratch);

    let mid_len = 2 * hi + 1;
    let (p, mid_buf) = scratch.split_at_mut(2 * hi);
    let mid = &mut mid_buf[..mid_len];
    let c0 = add_into(&mut mid[..2 * lo], &out[..2 * lo], &out[2 * lo..4 * lo]);
    mid[2 * lo..2 * hi].copy_from_slice(&out[4 * lo..2 * n]);
    mid[2 * hi] = 0;
    propagate_carry(&mut mid[2 * lo..], c0);

    if neg_a == neg_b {
        let b_out = sub_same_len(&mut mid[..2 * hi], p);
        mid[2 * hi] = mid[2 * hi].wrapping_sub(b_out);
    } else {
        let c_out = add_same_len(&mut mid[..2 * hi], p);
        mid[2 * hi] += c_out;
    }

    let c_add = add_same_len(&mut out[lo..lo + mid_len], mid);
    propagate_carry(&mut out[lo + mid_len..2 * n], c_add);
}

/// Squaring `out[..2*n] = a[..n]^2` using subtractive Karatsuba.
fn karatsuba_sq(out: &mut [u64], a: &[u64], scratch: &mut [u64]) {
    let n = a.len();
    if n < KARATSUBA_SQ_THRESHOLD {
        schoolbook_sq(out, a);
        return;
    }
    let lo = n / 2;
    let hi = n - lo;
    let (a0, a1) = a.split_at(lo);

    let (z0, z2) = out[..2 * n].split_at_mut(2 * lo);
    karatsuba_sq(z0, a0, scratch);
    karatsuba_sq(z2, a1, scratch);

    let (p, rest) = scratch.split_at_mut(2 * hi);
    let (da, sub_scratch) = rest.split_at_mut(hi);
    let _ = abs_diff_limbs(a1, a0, da);
    karatsuba_sq(p, da, sub_scratch);

    let mid_len = 2 * hi + 1;
    let (p, mid_buf) = scratch.split_at_mut(2 * hi);
    let mid = &mut mid_buf[..mid_len];
    let c0 = add_into(&mut mid[..2 * lo], &out[..2 * lo], &out[2 * lo..4 * lo]);
    mid[2 * lo..2 * hi].copy_from_slice(&out[4 * lo..2 * n]);
    mid[2 * hi] = 0;
    propagate_carry(&mut mid[2 * lo..], c0);
    let b_out = sub_same_len(&mut mid[..2 * hi], p);
    mid[2 * hi] = mid[2 * hi].wrapping_sub(b_out);

    let c_add = add_same_len(&mut out[lo..lo + mid_len], mid);
    propagate_carry(&mut out[lo + mid_len..2 * n], c_add);
}

/// Exact Möller-Granlund reciprocal `floor((2^128 - 1) / d) - 2^64` for normalized `d >= 2^63`,
/// computed without software 128-bit division.
#[inline]
fn reciprocal_word(d: u64) -> u64 {
    debug_assert!(d >= (1u64 << 63));
    let d_hi = (d >> 32) + 1;
    let x0 = u64::MAX / d_hi;
    let dx0 = u128::from(d) * u128::from(x0);
    let t = (1u128 << 96) - dx0;
    let x1 = (u128::from(x0) << 32) + ((u128::from(x0) * t) >> 64);
    let mut v = x1.saturating_sub(1u128 << 64).min(u128::from(u64::MAX)) as u64;

    let target = (u128::from(!d) << 64) | u128::from(u64::MAX);
    let d128 = u128::from(d);
    let mut prod = u128::from(v) * d128;
    while prod > target {
        v -= 1;
        prod -= d128;
    }
    while target - prod >= d128 {
        v += 1;
        prod += d128;
    }
    v
}

/// Exact 2-by-1 division `(u1 * 2^64 + u0) / d` for normalized `d >= 2^63` and `u1 < d`
/// (Möller-Granlund, "Improved Division by Invariant Integers", Algorithm 4).
#[inline]
fn div_2by1(u1: u64, u0: u64, d: u64, v: u64) -> (u64, u64) {
    let q = u128::from(v) * u128::from(u1) + ((u128::from(u1) << 64) | u128::from(u0));
    let mut q1 = ((q >> 64) as u64).wrapping_add(1);
    let q0 = q as u64;
    let mut r = u0.wrapping_sub(q1.wrapping_mul(d));
    if r > q0 {
        q1 = q1.wrapping_sub(1);
        r = r.wrapping_add(d);
    }
    if r >= d {
        q1 = q1.wrapping_add(1);
        r = r.wrapping_sub(d);
    }
    (q1, r)
}

/// Single Knuth Algorithm D trial-quotient estimate for `(u2, u1, u0)` against `(d1, d0)`.
#[inline]
fn trial_quotient(u2: u64, u1: u64, u0: u64, d1: u64, d0: u64, recip: u64) -> u64 {
    let (mut q_hat, mut r_hat, check_refine) = if u2 >= d1 {
        let (sum, ov) = u1.overflowing_add(d1);
        (u64::MAX, sum, !ov)
    } else {
        let (q, r) = div_2by1(u2, u1, d1, recip);
        (q, r, true)
    };
    if check_refine {
        while u128::from(q_hat) * u128::from(d0) > ((u128::from(r_hat) << 64) | u128::from(u0)) {
            q_hat -= 1;
            let (nr, ov) = r_hat.overflowing_add(d1);
            r_hat = nr;
            if ov {
                break;
            }
        }
    }
    q_hat
}

/// Precomputes the 5-limb reciprocal `floor((B^10 - 1) / m_top) - B^5` for normalized `m_top`
/// (`m_top[4] >= 2^63`), used by `rem_normalized_core` for `O(1)` 4-limb quotient estimation.
fn compute_top_recip_5(m_top: &[u64; 5], recip: u64) -> [u64; 5] {
    let d1 = m_top[4];
    let d0 = m_top[3];
    let mut rem = [u64::MAX; 10];
    let _ = sub_same_len(&mut rem[5..10], m_top);
    let mut v = [0u64; 5];
    for step in (0..5).rev() {
        let u2 = rem[step + 5];
        let qh = trial_quotient(u2, rem[step + 4], rem[step + 3], d1, d0, recip);
        if qh != 0 {
            let brw = submul_1(&mut rem[step..step + 5], m_top, qh);
            if brw > u2 {
                let _ = add_same_len(&mut rem[step..step + 5], m_top);
                v[step] = qh - 1;
            } else {
                v[step] = qh;
            }
        }
        rem[step + 5] = 0;
    }
    v
}

#[inline]
fn add_prod_col(acc: &mut u128, top: &mut u64, a: u64, b: u64) {
    let (sum, ov) = acc.overflowing_add(u128::from(a) * u128::from(b));
    *acc = sum;
    *top += u64::from(ov);
}

/// Estimates 4 quotient limbs `q_est = floor((w * (B^5 + v_top)) / B^6)` in 15 products.
/// Satisfies `q_true - 1 <= q_est <= q_true + 1` (and equals `q_true` with probability `> 1 - 10*2^-64`).
#[inline]
fn estimate_q4(w: &[u64; 5], m_top: &[u64; 5], v: &[u64; 5]) -> [u64; 4] {
    if cmp_same_len(w, m_top) == Ordering::Less {
        let mut acc = 0u128;
        let mut top = 0u64;
        add_prod_col(&mut acc, &mut top, w[0], v[4]);
        add_prod_col(&mut acc, &mut top, w[1], v[3]);
        add_prod_col(&mut acc, &mut top, w[2], v[2]);
        add_prod_col(&mut acc, &mut top, w[3], v[1]);
        add_prod_col(&mut acc, &mut top, w[4], v[0]);

        acc = ((acc >> 64) | (u128::from(top) << 64)) + u128::from(w[0]);
        top = 0;
        add_prod_col(&mut acc, &mut top, w[1], v[4]);
        add_prod_col(&mut acc, &mut top, w[2], v[3]);
        add_prod_col(&mut acc, &mut top, w[3], v[2]);
        add_prod_col(&mut acc, &mut top, w[4], v[1]);

        acc = ((acc >> 64) | (u128::from(top) << 64)) + u128::from(w[1]);
        top = 0;
        add_prod_col(&mut acc, &mut top, w[2], v[4]);
        add_prod_col(&mut acc, &mut top, w[3], v[3]);
        add_prod_col(&mut acc, &mut top, w[4], v[2]);
        let q0 = acc as u64;

        acc = ((acc >> 64) | (u128::from(top) << 64)) + u128::from(w[2]);
        top = 0;
        add_prod_col(&mut acc, &mut top, w[3], v[4]);
        add_prod_col(&mut acc, &mut top, w[4], v[3]);
        let q1 = acc as u64;

        acc = ((acc >> 64) | (u128::from(top) << 64)) + u128::from(w[3]);
        // `w < m_top` implies `w * (B^5 + v) < B^10`, so column 8 cannot overflow `u128`
        // and `q3 = w[4] + (acc >> 64)` fits in `u64`.
        acc += u128::from(w[4]) * u128::from(v[4]);
        let q2 = acc as u64;
        let q3 = w[4] + (acc >> 64) as u64;
        [q0, q1, q2, q3]
    } else {
        [u64::MAX; 4]
    }
}

/// Single-step 4-limb by 4-limb reduction `u %= m` for `u >= m` and `m[3] != 0`.
#[inline]
fn rem_4by4(u: &mut [u64; 4], m: &[u64; 4]) {
    let mut d = *u;
    let _ = sub_same_len(&mut d, m);
    if cmp_same_len(&d, m) == Ordering::Less {
        *u = d;
        return;
    }
    // Since `u >= 2*m` and `u < 2^256`, `m[3] < 2^63` so `shift >= 1`.
    let shift = m[3].leading_zeros();
    let inv = 64 - shift;
    let d1 = (m[3] << shift) | (m[2] >> inv);
    let d0 = (m[2] << shift) | (m[1] >> inv);
    let u4 = u[3] >> inv;
    let u3 = (u[3] << shift) | (u[2] >> inv);
    let u2 = (u[2] << shift) | (u[1] >> inv);
    let q_hat = trial_quotient(u4, u3, u2, d1, d0, reciprocal_word(d1));
    let brw = submul_1(u, m, q_hat);
    if brw != 0 {
        let _ = add_same_len(u, m);
    }
}

/// Reduces `u[..u_len]` modulo `m[..m_len]` in place, stripping trailing zero limbs of `m`.
fn rem_in_place(u: &mut [u64], m: &[u64], m_norm_buf: &mut [u64], u_norm_buf: &mut [u64]) {
    let m_len = trim_limbs(m);
    let u_len = trim_limbs(u);
    if u_len < m_len {
        return;
    }
    if u_len == m_len && cmp_same_len(&u[..m_len], &m[..m_len]) == Ordering::Less {
        return;
    }
    let tz_limbs = m[..m_len].iter().take_while(|&&x| x == 0).count();
    let m_eff = &m[tz_limbs..m_len];
    let ne = m_eff.len();
    let u_eff = &mut u[tz_limbs..u_len];
    let u_eff_len = u_eff.len();

    let shift = m_eff[ne - 1].leading_zeros();
    let m_norm = &mut m_norm_buf[..ne];
    let _ = shl_limbs(m_eff, m_norm, shift);
    let recip = reciprocal_word(m_norm[ne - 1]);
    let v_top_storage;
    let v_top = if ne >= 6 && u_eff_len >= ne + 8 {
        let m_top: [u64; 5] = [
            m_norm[ne - 5],
            m_norm[ne - 4],
            m_norm[ne - 3],
            m_norm[ne - 2],
            m_norm[ne - 1],
        ];
        v_top_storage = compute_top_recip_5(&m_top, recip);
        Some(&v_top_storage)
    } else {
        None
    };
    rem_normalized_core(u_eff, u_eff_len, m_norm, shift, recip, v_top, u_norm_buf);
}

/// Core Knuth Algorithm D reduction using a pre-normalized modulus `m_norm` (`m_norm[ne-1] >= 2^63`).
/// When `v_top` is provided (`ne >= 6`), estimates 4 quotient limbs in 15 products via `estimate_q4`
/// and applies one `submul_4` pass per block.
fn rem_normalized_core(
    u_eff: &mut [u64],
    u_eff_len: usize,
    m_norm: &[u64],
    shift: u32,
    recip: u64,
    v_top: Option<&[u64; 5]>,
    u_norm_buf: &mut [u64],
) {
    let ne = m_norm.len();
    if u_eff_len < ne {
        return;
    }
    if ne == 1 {
        let d = m_norm[0];
        let mut rem = shl_limbs(&u_eff[..u_eff_len], &mut u_norm_buf[..u_eff_len], shift);
        for i in (0..u_eff_len).rev() {
            let (_, r) = div_2by1(rem, u_norm_buf[i], d, recip);
            rem = r;
        }
        u_eff[..u_eff_len].fill(0);
        u_eff[0] = rem >> shift;
        return;
    }

    let u_norm = &mut u_norm_buf[..=u_eff_len];
    u_norm[u_eff_len] = shl_limbs(&u_eff[..u_eff_len], &mut u_norm[..u_eff_len], shift);

    let d1 = m_norm[ne - 1];
    let d0 = m_norm[ne - 2];

    let single_step = |u_norm: &mut [u64], pos: usize| {
        let u2 = u_norm[pos + ne];
        let q_hat = trial_quotient(
            u2,
            u_norm[pos + ne - 1],
            u_norm[pos + ne - 2],
            d1,
            d0,
            recip,
        );
        if q_hat != 0 {
            let borrow = submul_1(&mut u_norm[pos..pos + ne], m_norm, q_hat);
            if borrow > u2 {
                let _ = add_same_len(&mut u_norm[pos..pos + ne], m_norm);
            }
        }
        u_norm[pos + ne] = 0;
    };

    // Always run the top step first so u_norm[u_eff_len] == 0 and u_norm[u_eff_len - ne..u_eff_len] < m_norm.
    let mut rem_q = u_eff_len - ne;
    single_step(u_norm, rem_q);

    if let Some(v) = v_top {
        if ne >= 6 && rem_q >= 4 {
            let m_top: [u64; 5] = [
                m_norm[ne - 5],
                m_norm[ne - 4],
                m_norm[ne - 3],
                m_norm[ne - 2],
                m_norm[ne - 1],
            ];
            while rem_q >= 4 {
                let base = rem_q - 4;
                let w: [u64; 5] = [
                    u_norm[base + ne - 1],
                    u_norm[base + ne],
                    u_norm[base + ne + 1],
                    u_norm[base + ne + 2],
                    u_norm[base + ne + 3],
                ];
                let q_block = estimate_q4(&w, &m_top, v);
                if q_block == [0; 4] {
                    while u_norm[base + ne] != 0
                        || cmp_same_len(&u_norm[base..base + ne], m_norm) != Ordering::Less
                    {
                        let b_sub = sub_same_len(&mut u_norm[base..base + ne], m_norm);
                        u_norm[base + ne] = u_norm[base + ne].wrapping_sub(b_sub);
                    }
                } else {
                    let brw = submul_4(
                        &mut u_norm[base..base + ne],
                        m_norm,
                        q_block[0],
                        q_block[1],
                        q_block[2],
                        q_block[3],
                    );
                    let top_borrow = sub_same_len(&mut u_norm[base + ne..base + ne + 4], &brw);
                    if top_borrow == 0 {
                        while u_norm[base + ne] != 0
                            || cmp_same_len(&u_norm[base..base + ne], m_norm) != Ordering::Less
                        {
                            let b_sub = sub_same_len(&mut u_norm[base..base + ne], m_norm);
                            u_norm[base + ne] = u_norm[base + ne].wrapping_sub(b_sub);
                        }
                    } else {
                        let mut neg = u_norm[base + ne].wrapping_neg();
                        while neg > 0 {
                            let carry = add_same_len(&mut u_norm[base..base + ne], m_norm);
                            neg -= carry;
                        }
                        u_norm[base + ne..base + ne + 4].fill(0);
                    }
                }
                rem_q = base;
            }
        }
    }

    while rem_q > 0 {
        rem_q -= 1;
        single_step(u_norm, rem_q);
    }

    shr_limbs(&u_norm[..ne], &mut u_eff[..ne], shift);
    u_eff[ne..u_eff_len].fill(0);
}

/// Computes `x^-1 mod 2^64` for odd `x` via 5 Newton-Hensel steps.
#[inline]
const fn inv_mod_2_64(x: u64) -> u64 {
    let mut inv = x;
    inv = inv.wrapping_mul(2u64.wrapping_sub(x.wrapping_mul(inv)));
    inv = inv.wrapping_mul(2u64.wrapping_sub(x.wrapping_mul(inv)));
    inv = inv.wrapping_mul(2u64.wrapping_sub(x.wrapping_mul(inv)));
    inv = inv.wrapping_mul(2u64.wrapping_sub(x.wrapping_mul(inv)));
    inv = inv.wrapping_mul(2u64.wrapping_sub(x.wrapping_mul(inv)));
    inv
}

/// Computes `-m^-1 mod 2^128` for odd `m = m0 + m1 * 2^64`.
#[inline]
fn neg_inv_mod_2_128(m0: u64, m1: u64) -> u128 {
    let inv64 = u128::from(inv_mod_2_64(m0));
    let m128 = u128::from(m0) | (u128::from(m1) << 64);
    let inv128 = inv64.wrapping_mul(2u128.wrapping_sub(m128.wrapping_mul(inv64)));
    inv128.wrapping_neg()
}

/// Newton-Hensel lifting: computes `out[..limbs] = odd^-1 mod 2^(64*limbs)` for odd `odd`.
fn inv_mod_pow2_limbs(odd: &[u64], limbs: usize, out: &mut [u64], scratch: &mut [u64]) {
    let out = &mut out[..limbs];
    out.fill(0);
    out[0] = inv_mod_2_64(odd[0]);
    let mut prec = 1usize;
    while prec < limbs {
        let next_p = (2 * prec).min(limbs);
        let diff_len = next_p - prec;
        let (prod, delta) = scratch.split_at_mut(next_p);
        let odd_slice = &odd[..odd.len().min(next_p)];
        low_mul(prod, odd_slice, &out[..prec], next_p);
        let err = &prod[prec..next_p];
        low_mul(delta, err, &out[..prec.min(diff_len)], diff_len);
        let mut borrow = 0u64;
        for idx in 0..diff_len {
            let (neg1, b1) = 0u64.overflowing_sub(delta[idx]);
            let (neg2, b2) = neg1.overflowing_sub(borrow);
            out[prec + idx] = neg2;
            borrow = u64::from(b1) + u64::from(b2);
        }
        prec = next_p;
    }
}

/// Reads `len` bits (`1 <= len <= 8`) starting at LSB-indexed `start_bit` from big-endian `exp`.
#[inline]
fn read_exp_bits(exp: &[u8], start_bit: usize, len: usize) -> usize {
    let n = exp.len();
    let byte_from_end = start_bit >> 3;
    let bit_off = start_bit & 7;
    let mut val = usize::from(exp[n - 1 - byte_from_end]) >> bit_off;
    if bit_off + len > 8 {
        val |= usize::from(exp[n - 2 - byte_from_end]) << (8 - bit_off);
    }
    val & ((1usize << len) - 1)
}

#[inline]
fn exp_bit_at(exp: &[u8], bit_pos: usize) -> u8 {
    let n = exp.len();
    (exp[n - 1 - (bit_pos >> 3)] >> (bit_pos & 7)) & 1
}

#[inline]
fn exp_bit_len(exp: &[u8]) -> usize {
    (exp.len() - 1) * 8 + (8 - exp[0].leading_zeros() as usize)
}

/// Decodes a `<= 16`-byte big-endian exponent into a `u128` for register-speed window extraction.
#[inline]
fn exp_to_u128(exp: &[u8]) -> u128 {
    let mut val = 0u128;
    for &byte in exp {
        val = (val << 8) | u128::from(byte);
    }
    val
}

#[inline]
const fn sliding_window_width(total_bits: usize, max_w: usize) -> usize {
    let w = if total_bits <= 24 {
        2
    } else if total_bits <= 64 {
        3
    } else if total_bits <= 200 {
        4
    } else {
        5
    };
    if w < max_w {
        w
    } else {
        max_w
    }
}

/// Single-limb odd Montgomery multiplication: `lhs * rhs * 2^-64 mod modulus` for `lhs, rhs < modulus`.
#[inline]
fn mont_mul_1(lhs: u64, rhs: u64, modulus: u64, n_prime: u64) -> u64 {
    let prod = u128::from(lhs) * u128::from(rhs);
    let p_lo = prod as u64;
    let p_hi = (prod >> 64) as u64;
    let quot = p_lo.wrapping_mul(n_prime);
    let qm_hi = ((u128::from(quot) * u128::from(modulus)) >> 64) as u64;
    let carry = u64::from(p_lo != 0);
    let (sum, ov) = p_hi.overflowing_add(qm_hi + carry);
    if ov || sum >= modulus {
        sum.wrapping_sub(modulus)
    } else {
        sum
    }
}

/// Single-limb odd modular exponentiation (`modulus >= 3` odd, `base < modulus`, `exp > 0`).
fn modexp_odd_1(base: u64, exp: &[u8], modulus: u64) -> u64 {
    let n_prime = inv_mod_2_64(modulus).wrapping_neg();
    let a_bar = ((u128::from(base) << 64) % u128::from(modulus)) as u64;
    let total_bits = exp_bit_len(exp);
    let w = sliding_window_width(total_bits, 5);
    let mut table = [0u64; 16];
    table[0] = a_bar;
    let mut filled = 0usize;
    let mut a2 = 0u64;
    let ensure = |idx: usize, filled: &mut usize, a2: &mut u64, table: &mut [u64; 16]| {
        if idx > *filled {
            if *filled == 0 {
                *a2 = mont_mul_1(table[0], table[0], modulus, n_prime);
            }
            for k in (*filled + 1)..=idx {
                table[k] = mont_mul_1(table[k - 1], *a2, modulus, n_prime);
            }
            *filled = idx;
        }
    };

    let mut rem = total_bits;
    let len0 = w.min(rem);
    let val0 = read_exp_bits(exp, rem - len0, len0);
    let tz0 = val0.trailing_zeros() as usize;
    let idx0 = (val0 >> tz0) >> 1;
    ensure(idx0, &mut filled, &mut a2, &mut table);
    let mut acc = table[idx0];
    rem -= len0 - tz0;

    while rem > 0 {
        if exp_bit_at(exp, rem - 1) == 0 {
            acc = mont_mul_1(acc, acc, modulus, n_prime);
            rem -= 1;
        } else {
            let len = w.min(rem);
            let val = read_exp_bits(exp, rem - len, len);
            let tz = val.trailing_zeros() as usize;
            let used = len - tz;
            for _ in 0..used {
                acc = mont_mul_1(acc, acc, modulus, n_prime);
            }
            let idx = (val >> tz) >> 1;
            ensure(idx, &mut filled, &mut a2, &mut table);
            acc = mont_mul_1(acc, table[idx], modulus, n_prime);
            rem -= used;
        }
    }
    mont_mul_1(acc, 1, modulus, n_prime)
}

/// Fixed-size CIOS Montgomery multiplication for small odd moduli (`N in {2, 3, 4}`).
#[inline]
fn mont_mul_fixed<const N: usize>(
    lhs: &[u64; N],
    rhs: &[u64; N],
    modulus: &[u64; N],
    n_prime: u64,
) -> [u64; N] {
    let mut acc = [0u64; N];
    let mut acc_hi = 0u64;
    for &rhs_limb in rhs {
        let bi = u128::from(rhs_limb);
        let mut carry = 0u64;
        for j in 0..N {
            let wide = u128::from(acc[j]) + u128::from(lhs[j]) * bi + u128::from(carry);
            acc[j] = wide as u64;
            carry = (wide >> 64) as u64;
        }
        let (s_hi, ov1) = acc_hi.overflowing_add(carry);
        let acc_top = u64::from(ov1);

        let quot = acc[0].wrapping_mul(n_prime);
        let q128 = u128::from(quot);
        let mut c_red = (((q128 * u128::from(modulus[0])) >> 64) as u64) + u64::from(acc[0] != 0);
        for j in 1..N {
            let wide = u128::from(acc[j]) + q128 * u128::from(modulus[j]) + u128::from(c_red);
            acc[j - 1] = wide as u64;
            c_red = (wide >> 64) as u64;
        }
        let (s_last, ov2) = s_hi.overflowing_add(c_red);
        acc[N - 1] = s_last;
        acc_hi = acc_top + u64::from(ov2);
    }
    if acc_hi != 0 || cmp_same_len(&acc, modulus) != Ordering::Less {
        let _ = sub_same_len(&mut acc, modulus);
    }
    acc
}

/// Fixed-size Montgomery squaring for small odd moduli (`N in {2, 3, 4}`).
#[inline]
fn mont_sq_fixed<const N: usize>(val: &[u64; N], modulus: &[u64; N], n_prime: u64) -> [u64; N] {
    let mut prod = [0u64; 8];
    let n2 = 2 * N;
    for i in 0..N - 1 {
        let ai = u128::from(val[i]);
        let mut carry = 0u64;
        for j in i + 1..N {
            let wide = u128::from(prod[i + j]) + ai * u128::from(val[j]) + u128::from(carry);
            prod[i + j] = wide as u64;
            carry = (wide >> 64) as u64;
        }
        prod[i + N] = carry;
    }
    let mut sh = 0u64;
    for limb in &mut prod[1..n2] {
        let w = *limb;
        *limb = (w << 1) | sh;
        sh = w >> 63;
    }
    let mut dc = 0u64;
    for i in 0..N {
        let ai = u128::from(val[i]);
        let sq = ai * ai;
        let lo = (sq as u64) + dc;
        let hi = (sq >> 64) as u64;
        let (s0, c0) = prod[2 * i].overflowing_add(lo);
        prod[2 * i] = s0;
        let (s1, c1) = prod[2 * i + 1].overflowing_add(hi + u64::from(c0));
        prod[2 * i + 1] = s1;
        dc = u64::from(c1);
    }

    let mut top_carry = 0u64;
    for i in 0..N {
        let quot = prod[i].wrapping_mul(n_prime);
        let q128 = u128::from(quot);
        let mut carry = (((q128 * u128::from(modulus[0])) >> 64) as u64) + u64::from(prod[i] != 0);
        for j in 1..N {
            let wide = u128::from(prod[i + j]) + q128 * u128::from(modulus[j]) + u128::from(carry);
            prod[i + j] = wide as u64;
            carry = (wide >> 64) as u64;
        }
        let (s1, ov1) = prod[i + N].overflowing_add(carry);
        let (s2, ov2) = s1.overflowing_add(top_carry);
        prod[i + N] = s2;
        top_carry = u64::from(ov1) + u64::from(ov2);
    }

    let mut out = [0u64; N];
    out.copy_from_slice(&prod[N..n2]);
    if top_carry != 0 || cmp_same_len(&out, modulus) != Ordering::Less {
        let _ = sub_same_len(&mut out, modulus);
    }
    out
}

/// Converts `val` out of Montgomery form for fixed `N` limbs (`REDC(val)`).
#[inline]
fn mont_from_fixed<const N: usize>(val: &[u64; N], modulus: &[u64; N], n_prime: u64) -> [u64; N] {
    let mut acc = *val;
    for _ in 0..N {
        let quot = acc[0].wrapping_mul(n_prime);
        let q128 = u128::from(quot);
        let mut carry = (((q128 * u128::from(modulus[0])) >> 64) as u64) + u64::from(acc[0] != 0);
        for j in 1..N {
            let wide = u128::from(acc[j]) + q128 * u128::from(modulus[j]) + u128::from(carry);
            acc[j - 1] = wide as u64;
            carry = (wide >> 64) as u64;
        }
        acc[N - 1] = carry;
    }
    if cmp_same_len(&acc, modulus) != Ordering::Less {
        let _ = sub_same_len(&mut acc, modulus);
    }
    acc
}

/// Maps a 1..=5-bit non-zero window value `val` to `(trailing_zeros, odd_table_index)`,
/// avoiding software De Bruijn `trailing_zeros()` on RV64IM.
const ODD_WIN_LUT: [(u8, u8); 32] = [
    (0, 0),
    (0, 0),
    (1, 0),
    (0, 1),
    (2, 0),
    (0, 2),
    (1, 1),
    (0, 3),
    (3, 0),
    (0, 4),
    (1, 2),
    (0, 5),
    (2, 1),
    (0, 6),
    (1, 3),
    (0, 7),
    (4, 0),
    (0, 8),
    (1, 4),
    (0, 9),
    (2, 2),
    (0, 10),
    (1, 5),
    (0, 11),
    (3, 1),
    (0, 12),
    (1, 6),
    (0, 13),
    (2, 3),
    (0, 14),
    (1, 7),
    (0, 15),
];

struct MontSchedule4<'a> {
    max_idx: usize,
    first_idx: usize,
    steps: &'a [u16],
    do_from: bool,
}

#[cfg(not(target_arch = "riscv64"))]
fn mont_exec_4(
    acc: &mut [u64; 4],
    table: &mut [[u64; 4]; 16],
    sched: &MontSchedule4<'_>,
    modulus: &[u64; 4],
    n_prime: u64,
) {
    if sched.max_idx > 0 {
        let a2 = mont_sq_fixed(&table[0], modulus, n_prime);
        for k in 1..=sched.max_idx {
            table[k] = mont_mul_fixed(&table[k - 1], &a2, modulus, n_prime);
        }
    }
    if sched.first_idx < 16 {
        *acc = table[sched.first_idx];
    }
    for &step in sched.steps {
        let sq_count = usize::from(step >> 5);
        let tag = usize::from(step & 31);
        for _ in 0..sq_count {
            *acc = mont_sq_fixed(acc, modulus, n_prime);
        }
        if tag != 0 {
            *acc = mont_mul_fixed(acc, &table[tag - 1], modulus, n_prime);
        }
    }
    if sched.do_from {
        *acc = mont_from_fixed(acc, modulus, n_prime);
    }
}

/// Control block passed by pointer into the single-frame RV64IM 4-limb Montgomery executors.
/// Field offsets are hardcoded in the inline assembly and checked below.
#[cfg(target_arch = "riscv64")]
#[repr(C)]
struct MontCtx4 {
    table: *mut [u64; 4],
    steps: *const u16,
    steps_end: *const u16,
    max_idx: usize,
    first_idx: usize,
    ret_pc: usize,
    a2: [u64; 4],
    do_from: usize,
    tbl_cur: usize,
    tbl_end: usize,
}

#[cfg(target_arch = "riscv64")]
const _: () = {
    assert!(core::mem::offset_of!(MontCtx4, table) == 0);
    assert!(core::mem::offset_of!(MontCtx4, steps) == 8);
    assert!(core::mem::offset_of!(MontCtx4, steps_end) == 16);
    assert!(core::mem::offset_of!(MontCtx4, max_idx) == 24);
    assert!(core::mem::offset_of!(MontCtx4, first_idx) == 32);
    assert!(core::mem::offset_of!(MontCtx4, ret_pc) == 40);
    assert!(core::mem::offset_of!(MontCtx4, a2) == 48);
    assert!(core::mem::offset_of!(MontCtx4, do_from) == 80);
    assert!(core::mem::offset_of!(MontCtx4, tbl_cur) == 88);
    assert!(core::mem::offset_of!(MontCtx4, tbl_end) == 96);
};

#[cfg(target_arch = "riscv64")]
#[inline]
fn mont_exec_4(
    acc: &mut [u64; 4],
    table: &mut [[u64; 4]; 16],
    sched: &MontSchedule4<'_>,
    modulus: &[u64; 4],
    n_prime: u64,
) {
    // Walter (1999): when `4 * m < 2^256` (`m[3] < 2^62`), operands stay `< 2*m < 2^255`
    // and intermediate CIOS accumulators stay `< 3*m < (3/4)*2^256`, so all squarings and
    // multiplications run with zero intermediate subtractions or 5th-limb carries; only the
    // final REDC reduces modulo `m`.
    if modulus[3] < (1u64 << 62) {
        mont_exec_4_walter(acc, table, sched, modulus, n_prime);
    } else {
        mont_exec_4_full(acc, table, sched, modulus, n_prime);
    }
}

#[cfg(target_arch = "riscv64")]
#[inline(never)]
fn mont_exec_4_walter(
    acc: &mut [u64; 4],
    table: &mut [[u64; 4]; 16],
    sched: &MontSchedule4<'_>,
    modulus: &[u64; 4],
    n_prime: u64,
) {
    debug_assert!(modulus[3] < (1u64 << 62));
    debug_assert!(sched.max_idx < 16);
    let mut ctx = MontCtx4 {
        table: table.as_mut_ptr(),
        steps: sched.steps.as_ptr(),
        // SAFETY: `sched.steps.len()` is the exact length of the live `steps` slice.
        steps_end: unsafe { sched.steps.as_ptr().add(sched.steps.len()) },
        max_idx: sched.max_idx,
        first_idx: sched.first_idx,
        ret_pc: 0,
        a2: [0u64; 4],
        do_from: usize::from(sched.do_from),
        tbl_cur: 0,
        tbl_end: 0,
    };
    let mut a0 = acc[0];
    let mut a1 = acc[1];
    let mut a2 = acc[2];
    let mut a3 = acc[3];
    let m0 = modulus[0];
    let m1 = modulus[1];
    let m2 = modulus[2];
    let m3 = modulus[3];
    let ctx_ptr = &mut ctx as *mut MontCtx4;
    // SAFETY: `ctx`, `table[0..16]`, and `steps` are live for the duration of the call;
    // every schedule tag is in `0..=16` and `max_idx < 16`, so all accesses stay in bounds;
    // all instructions are RV64IM.
    unsafe {
        core::arch::asm!(
            "ld    {s}, 24({ctx})",
            "beqz  {s}, 4f",
            "ld    {k}, 0({ctx})",
            "ld    {a0}, 0({k})",
            "ld    {a1}, 8({k})",
            "ld    {a2}, 16({k})",
            "ld    {a3}, 24({k})",
            "li    {cnt}, 1",
            "jal   {k}, 10f",
            "sd    {a0}, 48({ctx})",
            "sd    {a1}, 56({ctx})",
            "sd    {a2}, 64({ctx})",
            "sd    {a3}, 72({ctx})",
            "ld    {k}, 0({ctx})",
            "ld    {a0}, 0({k})",
            "ld    {a1}, 8({k})",
            "ld    {a2}, 16({k})",
            "ld    {a3}, 24({k})",
            "addi  {s}, {k}, 32",
            "sd    {s}, 88({ctx})",
            "ld    {lo}, 24({ctx})",
            "slli  {lo}, {lo}, 5",
            "add   {lo}, {s}, {lo}",
            "sd    {lo}, 96({ctx})",
            "2:",
            "addi  {cnt}, {ctx}, 48",
            "jal   {k}, 20f",
            "ld    {s}, 88({ctx})",
            "sd    {a0}, 0({s})",
            "sd    {a1}, 8({s})",
            "sd    {a2}, 16({s})",
            "sd    {a3}, 24({s})",
            "addi  {s}, {s}, 32",
            "sd    {s}, 88({ctx})",
            "ld    {k}, 96({ctx})",
            "bne   {s}, {k}, 2b",
            "4:",
            "ld    {s}, 32({ctx})",
            "li    {k}, 16",
            "bgeu  {s}, {k}, 5f",
            "slli  {s}, {s}, 5",
            "ld    {k}, 0({ctx})",
            "add   {s}, {k}, {s}",
            "ld    {a0}, 0({s})",
            "ld    {a1}, 8({s})",
            "ld    {a2}, 16({s})",
            "ld    {a3}, 24({s})",
            "5:",
            "ld    {s}, 8({ctx})",
            "ld    {k}, 16({ctx})",
            "beq   {s}, {k}, 8f",
            "lhu   {k}, 0({s})",
            "addi  {s}, {s}, 2",
            "sd    {s}, 8({ctx})",
            "srli  {cnt}, {k}, 5",
            "andi  {s}, {k}, 31",
            "sd    {s}, 32({ctx})",
            "beqz  {cnt}, 6f",
            "jal   {k}, 10f",
            "6:",
            "ld    {s}, 32({ctx})",
            "beqz  {s}, 5b",
            "addi  {s}, {s}, -1",
            "slli  {s}, {s}, 5",
            "ld    {k}, 0({ctx})",
            "add   {cnt}, {k}, {s}",
            "jal   {k}, 20f",
            "j     5b",
            "8:",
            "ld    {k}, 80({ctx})",
            "beqz  {k}, 99f",
            "li    {cnt}, 4",
            "40:",
            "mul   {p1}, {a0}, {np}",
            "mulhu {c},  {p1}, {m0}",
            "snez  {k},  {a0}",
            "add   {c},  {c},  {k}",
            "mul   {lo}, {p1}, {m1}",
            "mulhu {hi}, {p1}, {m1}",
            "add   {s},  {lo}, {c}",
            "sltu  {k},  {s},  {lo}",
            "add   {a0}, {a1}, {s}",
            "sltu  {s},  {a0}, {s}",
            "add   {hi}, {hi}, {k}",
            "add   {c},  {hi}, {s}",
            "mul   {lo}, {p1}, {m2}",
            "mulhu {hi}, {p1}, {m2}",
            "add   {s},  {lo}, {c}",
            "sltu  {k},  {s},  {lo}",
            "add   {a1}, {a2}, {s}",
            "sltu  {s},  {a1}, {s}",
            "add   {hi}, {hi}, {k}",
            "add   {c},  {hi}, {s}",
            "mul   {lo}, {p1}, {m3}",
            "mulhu {hi}, {p1}, {m3}",
            "add   {s},  {lo}, {c}",
            "sltu  {k},  {s},  {lo}",
            "add   {a2}, {a3}, {s}",
            "sltu  {s},  {a2}, {s}",
            "add   {hi}, {hi}, {k}",
            "add   {a3}, {hi}, {s}",
            "addi  {cnt}, {cnt}, -1",
            "bnez  {cnt}, 40b",
            "bltu  {a3}, {m3}, 99f",
            "bne   {a3}, {m3}, 41f",
            "bltu  {a2}, {m2}, 99f",
            "bne   {a2}, {m2}, 41f",
            "bltu  {a1}, {m1}, 99f",
            "bne   {a1}, {m1}, 41f",
            "bltu  {a0}, {m0}, 99f",
            "41:",
            "sltu  {c},  {a0}, {m0}",
            "sub   {a0}, {a0}, {m0}",
            "sub   {s},  {a1}, {m1}",
            "sltu  {k},  {a1}, {m1}",
            "sltu  {lo}, {s},  {c}",
            "sub   {a1}, {s},  {c}",
            "add   {c},  {k},  {lo}",
            "sub   {s},  {a2}, {m2}",
            "sltu  {k},  {a2}, {m2}",
            "sltu  {lo}, {s},  {c}",
            "sub   {a2}, {s},  {c}",
            "add   {c},  {k},  {lo}",
            "sub   {s},  {a3}, {m3}",
            "sub   {a3}, {s},  {c}",
            "j     99f",

            // Subroutine 10: cnt >= 1 Walter Montgomery squarings on a0..a3 (no cond sub).
            "10:",
            "sd    {k}, 40({ctx})",
            "11:",
            "mul   {p1}, {a0}, {a1}",
            "mulhu {c},  {a0}, {a1}",
            "mul   {lo}, {a0}, {a2}",
            "mulhu {hi}, {a0}, {a2}",
            "add   {p2}, {lo}, {c}",
            "sltu  {k},  {p2}, {lo}",
            "add   {c},  {hi}, {k}",
            "mul   {lo}, {a0}, {a3}",
            "mulhu {hi}, {a0}, {a3}",
            "add   {p3}, {lo}, {c}",
            "sltu  {k},  {p3}, {lo}",
            "add   {p4}, {hi}, {k}",
            "mul   {lo}, {a1}, {a2}",
            "mulhu {c},  {a1}, {a2}",
            "add   {p3}, {p3}, {lo}",
            "sltu  {k},  {p3}, {lo}",
            "add   {c},  {c},  {k}",
            "mul   {lo}, {a1}, {a3}",
            "mulhu {hi}, {a1}, {a3}",
            "add   {s},  {lo}, {c}",
            "sltu  {k},  {s},  {lo}",
            "add   {p4}, {p4}, {s}",
            "sltu  {s},  {p4}, {s}",
            "add   {hi}, {hi}, {k}",
            "add   {p5}, {hi}, {s}",
            "mul   {lo}, {a2}, {a3}",
            "mulhu {hi}, {a2}, {a3}",
            "add   {p5}, {p5}, {lo}",
            "sltu  {k},  {p5}, {lo}",
            "add   {p6}, {hi}, {k}",
            "srli  {p7}, {p6}, 63",
            "slli  {p6}, {p6}, 1",
            "srli  {k},  {p5}, 63",
            "or    {p6}, {p6}, {k}",
            "slli  {p5}, {p5}, 1",
            "srli  {k},  {p4}, 63",
            "or    {p5}, {p5}, {k}",
            "slli  {p4}, {p4}, 1",
            "srli  {k},  {p3}, 63",
            "or    {p4}, {p4}, {k}",
            "slli  {p3}, {p3}, 1",
            "srli  {k},  {p2}, 63",
            "or    {p3}, {p3}, {k}",
            "slli  {p2}, {p2}, 1",
            "srli  {k},  {p1}, 63",
            "or    {p2}, {p2}, {k}",
            "slli  {p1}, {p1}, 1",
            "mulhu {hi}, {a0}, {a0}",
            "mul   {a0}, {a0}, {a0}",
            "add   {p1}, {p1}, {hi}",
            "sltu  {c},  {p1}, {hi}",
            "mul   {lo}, {a1}, {a1}",
            "mulhu {hi}, {a1}, {a1}",
            "add   {lo}, {lo}, {c}",
            "add   {p2}, {p2}, {lo}",
            "sltu  {k},  {p2}, {lo}",
            "add   {hi}, {hi}, {k}",
            "add   {p3}, {p3}, {hi}",
            "sltu  {c},  {p3}, {hi}",
            "mul   {lo}, {a2}, {a2}",
            "mulhu {hi}, {a2}, {a2}",
            "add   {lo}, {lo}, {c}",
            "add   {p4}, {p4}, {lo}",
            "sltu  {k},  {p4}, {lo}",
            "add   {hi}, {hi}, {k}",
            "add   {p5}, {p5}, {hi}",
            "sltu  {c},  {p5}, {hi}",
            "mul   {lo}, {a3}, {a3}",
            "mulhu {hi}, {a3}, {a3}",
            "add   {lo}, {lo}, {c}",
            "add   {p6}, {p6}, {lo}",
            "sltu  {k},  {p6}, {lo}",
            "add   {hi}, {hi}, {k}",
            "add   {p7}, {p7}, {hi}",
            // REDC round 0..3: Walter's bound guarantees final result < 2*m < R/2.
            "mul   {a1}, {a0}, {np}",
            "mulhu {c},  {a1}, {m0}",
            "snez  {k},  {a0}",
            "add   {c},  {c},  {k}",
            "mul   {lo}, {a1}, {m1}",
            "mulhu {hi}, {a1}, {m1}",
            "add   {s},  {lo}, {c}",
            "sltu  {k},  {s},  {lo}",
            "add   {p1}, {p1}, {s}",
            "sltu  {s},  {p1}, {s}",
            "add   {hi}, {hi}, {k}",
            "add   {c},  {hi}, {s}",
            "mul   {lo}, {a1}, {m2}",
            "mulhu {hi}, {a1}, {m2}",
            "add   {s},  {lo}, {c}",
            "sltu  {k},  {s},  {lo}",
            "add   {p2}, {p2}, {s}",
            "sltu  {s},  {p2}, {s}",
            "add   {hi}, {hi}, {k}",
            "add   {c},  {hi}, {s}",
            "mul   {lo}, {a1}, {m3}",
            "mulhu {hi}, {a1}, {m3}",
            "add   {s},  {lo}, {c}",
            "sltu  {k},  {s},  {lo}",
            "add   {p3}, {p3}, {s}",
            "sltu  {s},  {p3}, {s}",
            "add   {hi}, {hi}, {k}",
            "add   {c},  {hi}, {s}",
            "add   {p4}, {p4}, {c}",
            "sltu  {a2}, {p4}, {c}",
            "mul   {a1}, {p1}, {np}",
            "mulhu {c},  {a1}, {m0}",
            "snez  {k},  {p1}",
            "add   {c},  {c},  {k}",
            "mul   {lo}, {a1}, {m1}",
            "mulhu {hi}, {a1}, {m1}",
            "add   {s},  {lo}, {c}",
            "sltu  {k},  {s},  {lo}",
            "add   {p2}, {p2}, {s}",
            "sltu  {s},  {p2}, {s}",
            "add   {hi}, {hi}, {k}",
            "add   {c},  {hi}, {s}",
            "mul   {lo}, {a1}, {m2}",
            "mulhu {hi}, {a1}, {m2}",
            "add   {s},  {lo}, {c}",
            "sltu  {k},  {s},  {lo}",
            "add   {p3}, {p3}, {s}",
            "sltu  {s},  {p3}, {s}",
            "add   {hi}, {hi}, {k}",
            "add   {c},  {hi}, {s}",
            "mul   {lo}, {a1}, {m3}",
            "mulhu {hi}, {a1}, {m3}",
            "add   {s},  {lo}, {c}",
            "sltu  {k},  {s},  {lo}",
            "add   {p4}, {p4}, {s}",
            "sltu  {s},  {p4}, {s}",
            "add   {hi}, {hi}, {k}",
            "add   {c},  {hi}, {s}",
            "add   {s},  {p5}, {c}",
            "sltu  {k},  {s},  {c}",
            "add   {p5}, {s},  {a2}",
            "sltu  {s},  {p5}, {a2}",
            "add   {a2}, {k},  {s}",
            "mul   {a1}, {p2}, {np}",
            "mulhu {c},  {a1}, {m0}",
            "snez  {k},  {p2}",
            "add   {c},  {c},  {k}",
            "mul   {lo}, {a1}, {m1}",
            "mulhu {hi}, {a1}, {m1}",
            "add   {s},  {lo}, {c}",
            "sltu  {k},  {s},  {lo}",
            "add   {p3}, {p3}, {s}",
            "sltu  {s},  {p3}, {s}",
            "add   {hi}, {hi}, {k}",
            "add   {c},  {hi}, {s}",
            "mul   {lo}, {a1}, {m2}",
            "mulhu {hi}, {a1}, {m2}",
            "add   {s},  {lo}, {c}",
            "sltu  {k},  {s},  {lo}",
            "add   {p4}, {p4}, {s}",
            "sltu  {s},  {p4}, {s}",
            "add   {hi}, {hi}, {k}",
            "add   {c},  {hi}, {s}",
            "mul   {lo}, {a1}, {m3}",
            "mulhu {hi}, {a1}, {m3}",
            "add   {s},  {lo}, {c}",
            "sltu  {k},  {s},  {lo}",
            "add   {p5}, {p5}, {s}",
            "sltu  {s},  {p5}, {s}",
            "add   {hi}, {hi}, {k}",
            "add   {c},  {hi}, {s}",
            "add   {s},  {p6}, {c}",
            "sltu  {k},  {s},  {c}",
            "add   {p6}, {s},  {a2}",
            "sltu  {s},  {p6}, {a2}",
            "add   {a2}, {k},  {s}",
            "mul   {a1}, {p3}, {np}",
            "mulhu {c},  {a1}, {m0}",
            "snez  {k},  {p3}",
            "add   {c},  {c},  {k}",
            "mul   {lo}, {a1}, {m1}",
            "mulhu {hi}, {a1}, {m1}",
            "add   {s},  {lo}, {c}",
            "sltu  {k},  {s},  {lo}",
            "add   {a0}, {p4}, {s}",
            "sltu  {s},  {a0}, {s}",
            "add   {hi}, {hi}, {k}",
            "add   {c},  {hi}, {s}",
            "mul   {lo}, {a1}, {m2}",
            "mulhu {hi}, {a1}, {m2}",
            "add   {s},  {lo}, {c}",
            "sltu  {k},  {s},  {lo}",
            "add   {p5}, {p5}, {s}",
            "sltu  {s},  {p5}, {s}",
            "add   {hi}, {hi}, {k}",
            "add   {c},  {hi}, {s}",
            "mul   {lo}, {a1}, {m3}",
            "mulhu {hi}, {a1}, {m3}",
            "add   {s},  {lo}, {c}",
            "sltu  {k},  {s},  {lo}",
            "add   {p6}, {p6}, {s}",
            "sltu  {s},  {p6}, {s}",
            "add   {hi}, {hi}, {k}",
            "add   {c},  {hi}, {s}",
            "add   {a3}, {p7}, {c}",
            "add   {a3}, {a3}, {a2}",
            "mv    {a1}, {p5}",
            "mv    {a2}, {p6}",
            "addi  {cnt}, {cnt}, -1",
            "bnez  {cnt}, 11b",
            "ld    {k}, 40({ctx})",
            "jr    {k}",

            // Subroutine 20: Walter CIOS Montgomery multiply a0..a3 *= *(cnt) (no p5 carry, no cond sub).
            "20:",
            "sd    {k}, 40({ctx})",
            "ld    {p7}, 0({cnt})",
            "mul   {p1}, {a0}, {p7}",
            "mulhu {c},  {a0}, {p7}",
            "mul   {lo}, {a1}, {p7}",
            "mulhu {hi}, {a1}, {p7}",
            "add   {p2}, {lo}, {c}",
            "sltu  {k},  {p2}, {lo}",
            "add   {c},  {hi}, {k}",
            "mul   {lo}, {a2}, {p7}",
            "mulhu {hi}, {a2}, {p7}",
            "add   {p3}, {lo}, {c}",
            "sltu  {k},  {p3}, {lo}",
            "add   {c},  {hi}, {k}",
            "mul   {lo}, {a3}, {p7}",
            "mulhu {hi}, {a3}, {p7}",
            "add   {p4}, {lo}, {c}",
            "sltu  {k},  {p4}, {lo}",
            "add   {p5}, {hi}, {k}",
            "mul   {p7}, {p1}, {np}",
            "mulhu {c},  {p7}, {m0}",
            "snez  {k},  {p1}",
            "add   {c},  {c},  {k}",
            "mul   {lo}, {p7}, {m1}",
            "mulhu {hi}, {p7}, {m1}",
            "add   {s},  {lo}, {c}",
            "sltu  {k},  {s},  {lo}",
            "add   {p1}, {p2}, {s}",
            "sltu  {s},  {p1}, {s}",
            "add   {hi}, {hi}, {k}",
            "add   {c},  {hi}, {s}",
            "mul   {lo}, {p7}, {m2}",
            "mulhu {hi}, {p7}, {m2}",
            "add   {s},  {lo}, {c}",
            "sltu  {k},  {s},  {lo}",
            "add   {p2}, {p3}, {s}",
            "sltu  {s},  {p2}, {s}",
            "add   {hi}, {hi}, {k}",
            "add   {c},  {hi}, {s}",
            "mul   {lo}, {p7}, {m3}",
            "mulhu {hi}, {p7}, {m3}",
            "add   {s},  {lo}, {c}",
            "sltu  {k},  {s},  {lo}",
            "add   {p3}, {p4}, {s}",
            "sltu  {s},  {p3}, {s}",
            "add   {hi}, {hi}, {k}",
            "add   {c},  {hi}, {s}",
            "add   {p4}, {p5}, {c}",
            "ld    {p7}, 8({cnt})",
            "mul   {lo}, {a0}, {p7}",
            "mulhu {c},  {a0}, {p7}",
            "add   {p1}, {p1}, {lo}",
            "sltu  {k},  {p1}, {lo}",
            "add   {c},  {c},  {k}",
            "mul   {lo}, {a1}, {p7}",
            "mulhu {hi}, {a1}, {p7}",
            "add   {s},  {lo}, {c}",
            "sltu  {k},  {s},  {lo}",
            "add   {p2}, {p2}, {s}",
            "sltu  {s},  {p2}, {s}",
            "add   {hi}, {hi}, {k}",
            "add   {c},  {hi}, {s}",
            "mul   {lo}, {a2}, {p7}",
            "mulhu {hi}, {a2}, {p7}",
            "add   {s},  {lo}, {c}",
            "sltu  {k},  {s},  {lo}",
            "add   {p3}, {p3}, {s}",
            "sltu  {s},  {p3}, {s}",
            "add   {hi}, {hi}, {k}",
            "add   {c},  {hi}, {s}",
            "mul   {lo}, {a3}, {p7}",
            "mulhu {hi}, {a3}, {p7}",
            "add   {s},  {lo}, {c}",
            "sltu  {k},  {s},  {lo}",
            "add   {p4}, {p4}, {s}",
            "sltu  {s},  {p4}, {s}",
            "add   {hi}, {hi}, {k}",
            "add   {p5}, {hi}, {s}",
            "mul   {p7}, {p1}, {np}",
            "mulhu {c},  {p7}, {m0}",
            "snez  {k},  {p1}",
            "add   {c},  {c},  {k}",
            "mul   {lo}, {p7}, {m1}",
            "mulhu {hi}, {p7}, {m1}",
            "add   {s},  {lo}, {c}",
            "sltu  {k},  {s},  {lo}",
            "add   {p1}, {p2}, {s}",
            "sltu  {s},  {p1}, {s}",
            "add   {hi}, {hi}, {k}",
            "add   {c},  {hi}, {s}",
            "mul   {lo}, {p7}, {m2}",
            "mulhu {hi}, {p7}, {m2}",
            "add   {s},  {lo}, {c}",
            "sltu  {k},  {s},  {lo}",
            "add   {p2}, {p3}, {s}",
            "sltu  {s},  {p2}, {s}",
            "add   {hi}, {hi}, {k}",
            "add   {c},  {hi}, {s}",
            "mul   {lo}, {p7}, {m3}",
            "mulhu {hi}, {p7}, {m3}",
            "add   {s},  {lo}, {c}",
            "sltu  {k},  {s},  {lo}",
            "add   {p3}, {p4}, {s}",
            "sltu  {s},  {p3}, {s}",
            "add   {hi}, {hi}, {k}",
            "add   {c},  {hi}, {s}",
            "add   {p4}, {p5}, {c}",
            "ld    {p7}, 16({cnt})",
            "mul   {lo}, {a0}, {p7}",
            "mulhu {c},  {a0}, {p7}",
            "add   {p1}, {p1}, {lo}",
            "sltu  {k},  {p1}, {lo}",
            "add   {c},  {c},  {k}",
            "mul   {lo}, {a1}, {p7}",
            "mulhu {hi}, {a1}, {p7}",
            "add   {s},  {lo}, {c}",
            "sltu  {k},  {s},  {lo}",
            "add   {p2}, {p2}, {s}",
            "sltu  {s},  {p2}, {s}",
            "add   {hi}, {hi}, {k}",
            "add   {c},  {hi}, {s}",
            "mul   {lo}, {a2}, {p7}",
            "mulhu {hi}, {a2}, {p7}",
            "add   {s},  {lo}, {c}",
            "sltu  {k},  {s},  {lo}",
            "add   {p3}, {p3}, {s}",
            "sltu  {s},  {p3}, {s}",
            "add   {hi}, {hi}, {k}",
            "add   {c},  {hi}, {s}",
            "mul   {lo}, {a3}, {p7}",
            "mulhu {hi}, {a3}, {p7}",
            "add   {s},  {lo}, {c}",
            "sltu  {k},  {s},  {lo}",
            "add   {p4}, {p4}, {s}",
            "sltu  {s},  {p4}, {s}",
            "add   {hi}, {hi}, {k}",
            "add   {p5}, {hi}, {s}",
            "mul   {p7}, {p1}, {np}",
            "mulhu {c},  {p7}, {m0}",
            "snez  {k},  {p1}",
            "add   {c},  {c},  {k}",
            "mul   {lo}, {p7}, {m1}",
            "mulhu {hi}, {p7}, {m1}",
            "add   {s},  {lo}, {c}",
            "sltu  {k},  {s},  {lo}",
            "add   {p1}, {p2}, {s}",
            "sltu  {s},  {p1}, {s}",
            "add   {hi}, {hi}, {k}",
            "add   {c},  {hi}, {s}",
            "mul   {lo}, {p7}, {m2}",
            "mulhu {hi}, {p7}, {m2}",
            "add   {s},  {lo}, {c}",
            "sltu  {k},  {s},  {lo}",
            "add   {p2}, {p3}, {s}",
            "sltu  {s},  {p2}, {s}",
            "add   {hi}, {hi}, {k}",
            "add   {c},  {hi}, {s}",
            "mul   {lo}, {p7}, {m3}",
            "mulhu {hi}, {p7}, {m3}",
            "add   {s},  {lo}, {c}",
            "sltu  {k},  {s},  {lo}",
            "add   {p3}, {p4}, {s}",
            "sltu  {s},  {p3}, {s}",
            "add   {hi}, {hi}, {k}",
            "add   {c},  {hi}, {s}",
            "add   {p4}, {p5}, {c}",
            "ld    {p7}, 24({cnt})",
            "mul   {lo}, {a0}, {p7}",
            "mulhu {c},  {a0}, {p7}",
            "add   {p1}, {p1}, {lo}",
            "sltu  {k},  {p1}, {lo}",
            "add   {c},  {c},  {k}",
            "mul   {lo}, {a1}, {p7}",
            "mulhu {hi}, {a1}, {p7}",
            "add   {s},  {lo}, {c}",
            "sltu  {k},  {s},  {lo}",
            "add   {p2}, {p2}, {s}",
            "sltu  {s},  {p2}, {s}",
            "add   {hi}, {hi}, {k}",
            "add   {c},  {hi}, {s}",
            "mul   {lo}, {a2}, {p7}",
            "mulhu {hi}, {a2}, {p7}",
            "add   {s},  {lo}, {c}",
            "sltu  {k},  {s},  {lo}",
            "add   {p3}, {p3}, {s}",
            "sltu  {s},  {p3}, {s}",
            "add   {hi}, {hi}, {k}",
            "add   {c},  {hi}, {s}",
            "mul   {lo}, {a3}, {p7}",
            "mulhu {hi}, {a3}, {p7}",
            "add   {s},  {lo}, {c}",
            "sltu  {k},  {s},  {lo}",
            "add   {p4}, {p4}, {s}",
            "sltu  {s},  {p4}, {s}",
            "add   {hi}, {hi}, {k}",
            "add   {p5}, {hi}, {s}",
            "mul   {p7}, {p1}, {np}",
            "mulhu {c},  {p7}, {m0}",
            "snez  {k},  {p1}",
            "add   {c},  {c},  {k}",
            "mul   {lo}, {p7}, {m1}",
            "mulhu {hi}, {p7}, {m1}",
            "add   {s},  {lo}, {c}",
            "sltu  {k},  {s},  {lo}",
            "add   {a0}, {p2}, {s}",
            "sltu  {s},  {a0}, {s}",
            "add   {hi}, {hi}, {k}",
            "add   {c},  {hi}, {s}",
            "mul   {lo}, {p7}, {m2}",
            "mulhu {hi}, {p7}, {m2}",
            "add   {s},  {lo}, {c}",
            "sltu  {k},  {s},  {lo}",
            "add   {a1}, {p3}, {s}",
            "sltu  {s},  {a1}, {s}",
            "add   {hi}, {hi}, {k}",
            "add   {c},  {hi}, {s}",
            "mul   {lo}, {p7}, {m3}",
            "mulhu {hi}, {p7}, {m3}",
            "add   {s},  {lo}, {c}",
            "sltu  {k},  {s},  {lo}",
            "add   {a2}, {p4}, {s}",
            "sltu  {s},  {a2}, {s}",
            "add   {hi}, {hi}, {k}",
            "add   {c},  {hi}, {s}",
            "add   {a3}, {p5}, {c}",
            "ld    {k}, 40({ctx})",
            "jr    {k}",

            "99:",
            a0 = inout(reg) a0,
            a1 = inout(reg) a1,
            a2 = inout(reg) a2,
            a3 = inout(reg) a3,
            m0 = in(reg) m0,
            m1 = in(reg) m1,
            m2 = in(reg) m2,
            m3 = in(reg) m3,
            np = in(reg) n_prime,
            ctx = in(reg) ctx_ptr,
            cnt = out(reg) _,
            p1 = out(reg) _,
            p2 = out(reg) _,
            p3 = out(reg) _,
            p4 = out(reg) _,
            p5 = out(reg) _,
            p6 = out(reg) _,
            p7 = out(reg) _,
            lo = out(reg) _,
            hi = out(reg) _,
            c = out(reg) _,
            s = out(reg) _,
            k = out(reg) _,
            options(nostack),
        );
    }
    acc[0] = a0;
    acc[1] = a1;
    acc[2] = a2;
    acc[3] = a3;
}

#[cfg(target_arch = "riscv64")]
#[inline(never)]
fn mont_exec_4_full(
    acc: &mut [u64; 4],
    table: &mut [[u64; 4]; 16],
    sched: &MontSchedule4<'_>,
    modulus: &[u64; 4],
    n_prime: u64,
) {
    debug_assert!(sched.max_idx < 16);
    let mut ctx = MontCtx4 {
        table: table.as_mut_ptr(),
        steps: sched.steps.as_ptr(),
        // SAFETY: `sched.steps.len()` is the exact length of the live `steps` slice.
        steps_end: unsafe { sched.steps.as_ptr().add(sched.steps.len()) },
        max_idx: sched.max_idx,
        first_idx: sched.first_idx,
        ret_pc: 0,
        a2: [0u64; 4],
        do_from: usize::from(sched.do_from),
        tbl_cur: 0,
        tbl_end: 0,
    };
    let mut a0 = acc[0];
    let mut a1 = acc[1];
    let mut a2 = acc[2];
    let mut a3 = acc[3];
    let m0 = modulus[0];
    let m1 = modulus[1];
    let m2 = modulus[2];
    let m3 = modulus[3];
    let ctx_ptr = &mut ctx as *mut MontCtx4;
    // SAFETY: `ctx`, `table[0..16]`, and `steps` are live for the duration of the call;
    // every schedule tag is in `0..=16` and `max_idx < 16`, so all accesses stay in bounds;
    // all instructions are RV64IM.
    unsafe {
        core::arch::asm!(
            "ld    {s}, 24({ctx})",
            "beqz  {s}, 4f",
            "ld    {k}, 0({ctx})",
            "ld    {a0}, 0({k})",
            "ld    {a1}, 8({k})",
            "ld    {a2}, 16({k})",
            "ld    {a3}, 24({k})",
            "li    {cnt}, 1",
            "jal   {k}, 10f",
            "sd    {a0}, 48({ctx})",
            "sd    {a1}, 56({ctx})",
            "sd    {a2}, 64({ctx})",
            "sd    {a3}, 72({ctx})",
            "ld    {k}, 0({ctx})",
            "ld    {a0}, 0({k})",
            "ld    {a1}, 8({k})",
            "ld    {a2}, 16({k})",
            "ld    {a3}, 24({k})",
            "addi  {s}, {k}, 32",
            "sd    {s}, 88({ctx})",
            "ld    {lo}, 24({ctx})",
            "slli  {lo}, {lo}, 5",
            "add   {lo}, {s}, {lo}",
            "sd    {lo}, 96({ctx})",
            "2:",
            "addi  {cnt}, {ctx}, 48",
            "jal   {k}, 20f",
            "ld    {s}, 88({ctx})",
            "sd    {a0}, 0({s})",
            "sd    {a1}, 8({s})",
            "sd    {a2}, 16({s})",
            "sd    {a3}, 24({s})",
            "addi  {s}, {s}, 32",
            "sd    {s}, 88({ctx})",
            "ld    {k}, 96({ctx})",
            "bne   {s}, {k}, 2b",
            "4:",
            "ld    {s}, 32({ctx})",
            "li    {k}, 16",
            "bgeu  {s}, {k}, 5f",
            "slli  {s}, {s}, 5",
            "ld    {k}, 0({ctx})",
            "add   {s}, {k}, {s}",
            "ld    {a0}, 0({s})",
            "ld    {a1}, 8({s})",
            "ld    {a2}, 16({s})",
            "ld    {a3}, 24({s})",
            "5:",
            "ld    {s}, 8({ctx})",
            "ld    {k}, 16({ctx})",
            "beq   {s}, {k}, 8f",
            "lhu   {k}, 0({s})",
            "addi  {s}, {s}, 2",
            "sd    {s}, 8({ctx})",
            "srli  {cnt}, {k}, 5",
            "andi  {s}, {k}, 31",
            "sd    {s}, 32({ctx})",
            "beqz  {cnt}, 6f",
            "jal   {k}, 10f",
            "6:",
            "ld    {s}, 32({ctx})",
            "beqz  {s}, 5b",
            "addi  {s}, {s}, -1",
            "slli  {s}, {s}, 5",
            "ld    {k}, 0({ctx})",
            "add   {cnt}, {k}, {s}",
            "jal   {k}, 20f",
            "j     5b",
            "8:",
            "ld    {k}, 80({ctx})",
            "beqz  {k}, 99f",
            "li    {cnt}, 4",
            "40:",
            "mul   {p1}, {a0}, {np}",
            "mulhu {c},  {p1}, {m0}",
            "snez  {k},  {a0}",
            "add   {c},  {c},  {k}",
            "mul   {lo}, {p1}, {m1}",
            "mulhu {hi}, {p1}, {m1}",
            "add   {s},  {lo}, {c}",
            "sltu  {k},  {s},  {lo}",
            "add   {a0}, {a1}, {s}",
            "sltu  {s},  {a0}, {s}",
            "add   {hi}, {hi}, {k}",
            "add   {c},  {hi}, {s}",
            "mul   {lo}, {p1}, {m2}",
            "mulhu {hi}, {p1}, {m2}",
            "add   {s},  {lo}, {c}",
            "sltu  {k},  {s},  {lo}",
            "add   {a1}, {a2}, {s}",
            "sltu  {s},  {a1}, {s}",
            "add   {hi}, {hi}, {k}",
            "add   {c},  {hi}, {s}",
            "mul   {lo}, {p1}, {m3}",
            "mulhu {hi}, {p1}, {m3}",
            "add   {s},  {lo}, {c}",
            "sltu  {k},  {s},  {lo}",
            "add   {a2}, {a3}, {s}",
            "sltu  {s},  {a2}, {s}",
            "add   {hi}, {hi}, {k}",
            "add   {a3}, {hi}, {s}",
            "addi  {cnt}, {cnt}, -1",
            "bnez  {cnt}, 40b",
            "bltu  {a3}, {m3}, 99f",
            "bne   {a3}, {m3}, 41f",
            "bltu  {a2}, {m2}, 99f",
            "bne   {a2}, {m2}, 41f",
            "bltu  {a1}, {m1}, 99f",
            "bne   {a1}, {m1}, 41f",
            "bltu  {a0}, {m0}, 99f",
            "41:",
            "sltu  {c},  {a0}, {m0}",
            "sub   {a0}, {a0}, {m0}",
            "sub   {s},  {a1}, {m1}",
            "sltu  {k},  {a1}, {m1}",
            "sltu  {lo}, {s},  {c}",
            "sub   {a1}, {s},  {c}",
            "add   {c},  {k},  {lo}",
            "sub   {s},  {a2}, {m2}",
            "sltu  {k},  {a2}, {m2}",
            "sltu  {lo}, {s},  {c}",
            "sub   {a2}, {s},  {c}",
            "add   {c},  {k},  {lo}",
            "sub   {s},  {a3}, {m3}",
            "sub   {a3}, {s},  {c}",
            "j     99f",

            // Subroutine 10: cnt >= 1 full-range Montgomery squarings on a0..a3.
            "10:",
            "sd    {k}, 40({ctx})",
            "11:",
            "mul   {p1}, {a0}, {a1}",
            "mulhu {c},  {a0}, {a1}",
            "mul   {lo}, {a0}, {a2}",
            "mulhu {hi}, {a0}, {a2}",
            "add   {p2}, {lo}, {c}",
            "sltu  {k},  {p2}, {lo}",
            "add   {c},  {hi}, {k}",
            "mul   {lo}, {a0}, {a3}",
            "mulhu {hi}, {a0}, {a3}",
            "add   {p3}, {lo}, {c}",
            "sltu  {k},  {p3}, {lo}",
            "add   {p4}, {hi}, {k}",
            "mul   {lo}, {a1}, {a2}",
            "mulhu {c},  {a1}, {a2}",
            "add   {p3}, {p3}, {lo}",
            "sltu  {k},  {p3}, {lo}",
            "add   {c},  {c},  {k}",
            "mul   {lo}, {a1}, {a3}",
            "mulhu {hi}, {a1}, {a3}",
            "add   {s},  {lo}, {c}",
            "sltu  {k},  {s},  {lo}",
            "add   {p4}, {p4}, {s}",
            "sltu  {s},  {p4}, {s}",
            "add   {hi}, {hi}, {k}",
            "add   {p5}, {hi}, {s}",
            "mul   {lo}, {a2}, {a3}",
            "mulhu {hi}, {a2}, {a3}",
            "add   {p5}, {p5}, {lo}",
            "sltu  {k},  {p5}, {lo}",
            "add   {p6}, {hi}, {k}",
            "srli  {p7}, {p6}, 63",
            "slli  {p6}, {p6}, 1",
            "srli  {k},  {p5}, 63",
            "or    {p6}, {p6}, {k}",
            "slli  {p5}, {p5}, 1",
            "srli  {k},  {p4}, 63",
            "or    {p5}, {p5}, {k}",
            "slli  {p4}, {p4}, 1",
            "srli  {k},  {p3}, 63",
            "or    {p4}, {p4}, {k}",
            "slli  {p3}, {p3}, 1",
            "srli  {k},  {p2}, 63",
            "or    {p3}, {p3}, {k}",
            "slli  {p2}, {p2}, 1",
            "srli  {k},  {p1}, 63",
            "or    {p2}, {p2}, {k}",
            "slli  {p1}, {p1}, 1",
            "mulhu {hi}, {a0}, {a0}",
            "mul   {a0}, {a0}, {a0}",
            "add   {p1}, {p1}, {hi}",
            "sltu  {c},  {p1}, {hi}",
            "mul   {lo}, {a1}, {a1}",
            "mulhu {hi}, {a1}, {a1}",
            "add   {lo}, {lo}, {c}",
            "add   {p2}, {p2}, {lo}",
            "sltu  {k},  {p2}, {lo}",
            "add   {hi}, {hi}, {k}",
            "add   {p3}, {p3}, {hi}",
            "sltu  {c},  {p3}, {hi}",
            "mul   {lo}, {a2}, {a2}",
            "mulhu {hi}, {a2}, {a2}",
            "add   {lo}, {lo}, {c}",
            "add   {p4}, {p4}, {lo}",
            "sltu  {k},  {p4}, {lo}",
            "add   {hi}, {hi}, {k}",
            "add   {p5}, {p5}, {hi}",
            "sltu  {c},  {p5}, {hi}",
            "mul   {lo}, {a3}, {a3}",
            "mulhu {hi}, {a3}, {a3}",
            "add   {lo}, {lo}, {c}",
            "add   {p6}, {p6}, {lo}",
            "sltu  {k},  {p6}, {lo}",
            "add   {hi}, {hi}, {k}",
            "add   {p7}, {p7}, {hi}",
            "mul   {a1}, {a0}, {np}",
            "mulhu {c},  {a1}, {m0}",
            "snez  {k},  {a0}",
            "add   {c},  {c},  {k}",
            "mul   {lo}, {a1}, {m1}",
            "mulhu {hi}, {a1}, {m1}",
            "add   {s},  {lo}, {c}",
            "sltu  {k},  {s},  {lo}",
            "add   {p1}, {p1}, {s}",
            "sltu  {s},  {p1}, {s}",
            "add   {hi}, {hi}, {k}",
            "add   {c},  {hi}, {s}",
            "mul   {lo}, {a1}, {m2}",
            "mulhu {hi}, {a1}, {m2}",
            "add   {s},  {lo}, {c}",
            "sltu  {k},  {s},  {lo}",
            "add   {p2}, {p2}, {s}",
            "sltu  {s},  {p2}, {s}",
            "add   {hi}, {hi}, {k}",
            "add   {c},  {hi}, {s}",
            "mul   {lo}, {a1}, {m3}",
            "mulhu {hi}, {a1}, {m3}",
            "add   {s},  {lo}, {c}",
            "sltu  {k},  {s},  {lo}",
            "add   {p3}, {p3}, {s}",
            "sltu  {s},  {p3}, {s}",
            "add   {hi}, {hi}, {k}",
            "add   {c},  {hi}, {s}",
            "add   {p4}, {p4}, {c}",
            "sltu  {a2}, {p4}, {c}",
            "mul   {a1}, {p1}, {np}",
            "mulhu {c},  {a1}, {m0}",
            "snez  {k},  {p1}",
            "add   {c},  {c},  {k}",
            "mul   {lo}, {a1}, {m1}",
            "mulhu {hi}, {a1}, {m1}",
            "add   {s},  {lo}, {c}",
            "sltu  {k},  {s},  {lo}",
            "add   {p2}, {p2}, {s}",
            "sltu  {s},  {p2}, {s}",
            "add   {hi}, {hi}, {k}",
            "add   {c},  {hi}, {s}",
            "mul   {lo}, {a1}, {m2}",
            "mulhu {hi}, {a1}, {m2}",
            "add   {s},  {lo}, {c}",
            "sltu  {k},  {s},  {lo}",
            "add   {p3}, {p3}, {s}",
            "sltu  {s},  {p3}, {s}",
            "add   {hi}, {hi}, {k}",
            "add   {c},  {hi}, {s}",
            "mul   {lo}, {a1}, {m3}",
            "mulhu {hi}, {a1}, {m3}",
            "add   {s},  {lo}, {c}",
            "sltu  {k},  {s},  {lo}",
            "add   {p4}, {p4}, {s}",
            "sltu  {s},  {p4}, {s}",
            "add   {hi}, {hi}, {k}",
            "add   {c},  {hi}, {s}",
            "add   {s},  {p5}, {c}",
            "sltu  {k},  {s},  {c}",
            "add   {p5}, {s},  {a2}",
            "sltu  {s},  {p5}, {a2}",
            "add   {a2}, {k},  {s}",
            "mul   {a1}, {p2}, {np}",
            "mulhu {c},  {a1}, {m0}",
            "snez  {k},  {p2}",
            "add   {c},  {c},  {k}",
            "mul   {lo}, {a1}, {m1}",
            "mulhu {hi}, {a1}, {m1}",
            "add   {s},  {lo}, {c}",
            "sltu  {k},  {s},  {lo}",
            "add   {p3}, {p3}, {s}",
            "sltu  {s},  {p3}, {s}",
            "add   {hi}, {hi}, {k}",
            "add   {c},  {hi}, {s}",
            "mul   {lo}, {a1}, {m2}",
            "mulhu {hi}, {a1}, {m2}",
            "add   {s},  {lo}, {c}",
            "sltu  {k},  {s},  {lo}",
            "add   {p4}, {p4}, {s}",
            "sltu  {s},  {p4}, {s}",
            "add   {hi}, {hi}, {k}",
            "add   {c},  {hi}, {s}",
            "mul   {lo}, {a1}, {m3}",
            "mulhu {hi}, {a1}, {m3}",
            "add   {s},  {lo}, {c}",
            "sltu  {k},  {s},  {lo}",
            "add   {p5}, {p5}, {s}",
            "sltu  {s},  {p5}, {s}",
            "add   {hi}, {hi}, {k}",
            "add   {c},  {hi}, {s}",
            "add   {s},  {p6}, {c}",
            "sltu  {k},  {s},  {c}",
            "add   {p6}, {s},  {a2}",
            "sltu  {s},  {p6}, {a2}",
            "add   {a2}, {k},  {s}",
            "mul   {a1}, {p3}, {np}",
            "mulhu {c},  {a1}, {m0}",
            "snez  {k},  {p3}",
            "add   {c},  {c},  {k}",
            "mul   {lo}, {a1}, {m1}",
            "mulhu {hi}, {a1}, {m1}",
            "add   {s},  {lo}, {c}",
            "sltu  {k},  {s},  {lo}",
            "add   {p4}, {p4}, {s}",
            "sltu  {s},  {p4}, {s}",
            "add   {hi}, {hi}, {k}",
            "add   {c},  {hi}, {s}",
            "mul   {lo}, {a1}, {m2}",
            "mulhu {hi}, {a1}, {m2}",
            "add   {s},  {lo}, {c}",
            "sltu  {k},  {s},  {lo}",
            "add   {p5}, {p5}, {s}",
            "sltu  {s},  {p5}, {s}",
            "add   {hi}, {hi}, {k}",
            "add   {c},  {hi}, {s}",
            "mul   {lo}, {a1}, {m3}",
            "mulhu {hi}, {a1}, {m3}",
            "add   {s},  {lo}, {c}",
            "sltu  {k},  {s},  {lo}",
            "add   {p6}, {p6}, {s}",
            "sltu  {s},  {p6}, {s}",
            "add   {hi}, {hi}, {k}",
            "add   {c},  {hi}, {s}",
            "add   {s},  {p7}, {c}",
            "sltu  {k},  {s},  {c}",
            "add   {p7}, {s},  {a2}",
            "sltu  {s},  {p7}, {a2}",
            "add   {a2}, {k},  {s}",
            "bnez  {a2}, 12f",
            "bltu  {p7}, {m3}, 13f",
            "bne   {p7}, {m3}, 12f",
            "bltu  {p6}, {m2}, 13f",
            "bne   {p6}, {m2}, 12f",
            "bltu  {p5}, {m1}, 13f",
            "bne   {p5}, {m1}, 12f",
            "bltu  {p4}, {m0}, 13f",
            "12:",
            "sltu  {c},  {p4}, {m0}",
            "sub   {p4}, {p4}, {m0}",
            "sub   {s},  {p5}, {m1}",
            "sltu  {k},  {p5}, {m1}",
            "sltu  {lo}, {s},  {c}",
            "sub   {p5}, {s},  {c}",
            "add   {c},  {k},  {lo}",
            "sub   {s},  {p6}, {m2}",
            "sltu  {k},  {p6}, {m2}",
            "sltu  {lo}, {s},  {c}",
            "sub   {p6}, {s},  {c}",
            "add   {c},  {k},  {lo}",
            "sub   {s},  {p7}, {m3}",
            "sub   {p7}, {s},  {c}",
            "13:",
            "mv    {a0}, {p4}",
            "mv    {a1}, {p5}",
            "mv    {a2}, {p6}",
            "mv    {a3}, {p7}",
            "addi  {cnt}, {cnt}, -1",
            "bnez  {cnt}, 11b",
            "ld    {k}, 40({ctx})",
            "jr    {k}",

            // Subroutine 20: full-range CIOS Montgomery multiply a0..a3 *= *(cnt).
            "20:",
            "sd    {k}, 40({ctx})",
            "ld    {p7}, 0({cnt})",
            "mul   {p1}, {a0}, {p7}",
            "mulhu {c},  {a0}, {p7}",
            "mul   {lo}, {a1}, {p7}",
            "mulhu {hi}, {a1}, {p7}",
            "add   {p2}, {lo}, {c}",
            "sltu  {k},  {p2}, {lo}",
            "add   {c},  {hi}, {k}",
            "mul   {lo}, {a2}, {p7}",
            "mulhu {hi}, {a2}, {p7}",
            "add   {p3}, {lo}, {c}",
            "sltu  {k},  {p3}, {lo}",
            "add   {c},  {hi}, {k}",
            "mul   {lo}, {a3}, {p7}",
            "mulhu {hi}, {a3}, {p7}",
            "add   {p4}, {lo}, {c}",
            "sltu  {k},  {p4}, {lo}",
            "add   {p5}, {hi}, {k}",
            "mul   {p7}, {p1}, {np}",
            "mulhu {c},  {p7}, {m0}",
            "snez  {k},  {p1}",
            "add   {c},  {c},  {k}",
            "mul   {lo}, {p7}, {m1}",
            "mulhu {hi}, {p7}, {m1}",
            "add   {s},  {lo}, {c}",
            "sltu  {k},  {s},  {lo}",
            "add   {p1}, {p2}, {s}",
            "sltu  {s},  {p1}, {s}",
            "add   {hi}, {hi}, {k}",
            "add   {c},  {hi}, {s}",
            "mul   {lo}, {p7}, {m2}",
            "mulhu {hi}, {p7}, {m2}",
            "add   {s},  {lo}, {c}",
            "sltu  {k},  {s},  {lo}",
            "add   {p2}, {p3}, {s}",
            "sltu  {s},  {p2}, {s}",
            "add   {hi}, {hi}, {k}",
            "add   {c},  {hi}, {s}",
            "mul   {lo}, {p7}, {m3}",
            "mulhu {hi}, {p7}, {m3}",
            "add   {s},  {lo}, {c}",
            "sltu  {k},  {s},  {lo}",
            "add   {p3}, {p4}, {s}",
            "sltu  {s},  {p3}, {s}",
            "add   {hi}, {hi}, {k}",
            "add   {c},  {hi}, {s}",
            "add   {p4}, {p5}, {c}",
            "sltu  {p5}, {p4}, {c}",
            "ld    {p7}, 8({cnt})",
            "mul   {lo}, {a0}, {p7}",
            "mulhu {c},  {a0}, {p7}",
            "add   {p1}, {p1}, {lo}",
            "sltu  {k},  {p1}, {lo}",
            "add   {c},  {c},  {k}",
            "mul   {lo}, {a1}, {p7}",
            "mulhu {hi}, {a1}, {p7}",
            "add   {s},  {lo}, {c}",
            "sltu  {k},  {s},  {lo}",
            "add   {p2}, {p2}, {s}",
            "sltu  {s},  {p2}, {s}",
            "add   {hi}, {hi}, {k}",
            "add   {c},  {hi}, {s}",
            "mul   {lo}, {a2}, {p7}",
            "mulhu {hi}, {a2}, {p7}",
            "add   {s},  {lo}, {c}",
            "sltu  {k},  {s},  {lo}",
            "add   {p3}, {p3}, {s}",
            "sltu  {s},  {p3}, {s}",
            "add   {hi}, {hi}, {k}",
            "add   {c},  {hi}, {s}",
            "mul   {lo}, {a3}, {p7}",
            "mulhu {hi}, {a3}, {p7}",
            "add   {s},  {lo}, {c}",
            "sltu  {k},  {s},  {lo}",
            "add   {p4}, {p4}, {s}",
            "sltu  {s},  {p4}, {s}",
            "add   {hi}, {hi}, {k}",
            "add   {c},  {hi}, {s}",
            "add   {p5}, {p5}, {c}",
            "sltu  {p6}, {p5}, {c}",
            "mul   {p7}, {p1}, {np}",
            "mulhu {c},  {p7}, {m0}",
            "snez  {k},  {p1}",
            "add   {c},  {c},  {k}",
            "mul   {lo}, {p7}, {m1}",
            "mulhu {hi}, {p7}, {m1}",
            "add   {s},  {lo}, {c}",
            "sltu  {k},  {s},  {lo}",
            "add   {p1}, {p2}, {s}",
            "sltu  {s},  {p1}, {s}",
            "add   {hi}, {hi}, {k}",
            "add   {c},  {hi}, {s}",
            "mul   {lo}, {p7}, {m2}",
            "mulhu {hi}, {p7}, {m2}",
            "add   {s},  {lo}, {c}",
            "sltu  {k},  {s},  {lo}",
            "add   {p2}, {p3}, {s}",
            "sltu  {s},  {p2}, {s}",
            "add   {hi}, {hi}, {k}",
            "add   {c},  {hi}, {s}",
            "mul   {lo}, {p7}, {m3}",
            "mulhu {hi}, {p7}, {m3}",
            "add   {s},  {lo}, {c}",
            "sltu  {k},  {s},  {lo}",
            "add   {p3}, {p4}, {s}",
            "sltu  {s},  {p3}, {s}",
            "add   {hi}, {hi}, {k}",
            "add   {c},  {hi}, {s}",
            "add   {p4}, {p5}, {c}",
            "sltu  {k},  {p4}, {c}",
            "add   {p5}, {p6}, {k}",
            "ld    {p7}, 16({cnt})",
            "mul   {lo}, {a0}, {p7}",
            "mulhu {c},  {a0}, {p7}",
            "add   {p1}, {p1}, {lo}",
            "sltu  {k},  {p1}, {lo}",
            "add   {c},  {c},  {k}",
            "mul   {lo}, {a1}, {p7}",
            "mulhu {hi}, {a1}, {p7}",
            "add   {s},  {lo}, {c}",
            "sltu  {k},  {s},  {lo}",
            "add   {p2}, {p2}, {s}",
            "sltu  {s},  {p2}, {s}",
            "add   {hi}, {hi}, {k}",
            "add   {c},  {hi}, {s}",
            "mul   {lo}, {a2}, {p7}",
            "mulhu {hi}, {a2}, {p7}",
            "add   {s},  {lo}, {c}",
            "sltu  {k},  {s},  {lo}",
            "add   {p3}, {p3}, {s}",
            "sltu  {s},  {p3}, {s}",
            "add   {hi}, {hi}, {k}",
            "add   {c},  {hi}, {s}",
            "mul   {lo}, {a3}, {p7}",
            "mulhu {hi}, {a3}, {p7}",
            "add   {s},  {lo}, {c}",
            "sltu  {k},  {s},  {lo}",
            "add   {p4}, {p4}, {s}",
            "sltu  {s},  {p4}, {s}",
            "add   {hi}, {hi}, {k}",
            "add   {c},  {hi}, {s}",
            "add   {p5}, {p5}, {c}",
            "sltu  {p6}, {p5}, {c}",
            "mul   {p7}, {p1}, {np}",
            "mulhu {c},  {p7}, {m0}",
            "snez  {k},  {p1}",
            "add   {c},  {c},  {k}",
            "mul   {lo}, {p7}, {m1}",
            "mulhu {hi}, {p7}, {m1}",
            "add   {s},  {lo}, {c}",
            "sltu  {k},  {s},  {lo}",
            "add   {p1}, {p2}, {s}",
            "sltu  {s},  {p1}, {s}",
            "add   {hi}, {hi}, {k}",
            "add   {c},  {hi}, {s}",
            "mul   {lo}, {p7}, {m2}",
            "mulhu {hi}, {p7}, {m2}",
            "add   {s},  {lo}, {c}",
            "sltu  {k},  {s},  {lo}",
            "add   {p2}, {p3}, {s}",
            "sltu  {s},  {p2}, {s}",
            "add   {hi}, {hi}, {k}",
            "add   {c},  {hi}, {s}",
            "mul   {lo}, {p7}, {m3}",
            "mulhu {hi}, {p7}, {m3}",
            "add   {s},  {lo}, {c}",
            "sltu  {k},  {s},  {lo}",
            "add   {p3}, {p4}, {s}",
            "sltu  {s},  {p3}, {s}",
            "add   {hi}, {hi}, {k}",
            "add   {c},  {hi}, {s}",
            "add   {p4}, {p5}, {c}",
            "sltu  {k},  {p4}, {c}",
            "add   {p5}, {p6}, {k}",
            "ld    {p7}, 24({cnt})",
            "mul   {lo}, {a0}, {p7}",
            "mulhu {c},  {a0}, {p7}",
            "add   {p1}, {p1}, {lo}",
            "sltu  {k},  {p1}, {lo}",
            "add   {c},  {c},  {k}",
            "mul   {lo}, {a1}, {p7}",
            "mulhu {hi}, {a1}, {p7}",
            "add   {s},  {lo}, {c}",
            "sltu  {k},  {s},  {lo}",
            "add   {p2}, {p2}, {s}",
            "sltu  {s},  {p2}, {s}",
            "add   {hi}, {hi}, {k}",
            "add   {c},  {hi}, {s}",
            "mul   {lo}, {a2}, {p7}",
            "mulhu {hi}, {a2}, {p7}",
            "add   {s},  {lo}, {c}",
            "sltu  {k},  {s},  {lo}",
            "add   {p3}, {p3}, {s}",
            "sltu  {s},  {p3}, {s}",
            "add   {hi}, {hi}, {k}",
            "add   {c},  {hi}, {s}",
            "mul   {lo}, {a3}, {p7}",
            "mulhu {hi}, {a3}, {p7}",
            "add   {s},  {lo}, {c}",
            "sltu  {k},  {s},  {lo}",
            "add   {p4}, {p4}, {s}",
            "sltu  {s},  {p4}, {s}",
            "add   {hi}, {hi}, {k}",
            "add   {c},  {hi}, {s}",
            "add   {p5}, {p5}, {c}",
            "sltu  {p6}, {p5}, {c}",
            "mul   {p7}, {p1}, {np}",
            "mulhu {c},  {p7}, {m0}",
            "snez  {k},  {p1}",
            "add   {c},  {c},  {k}",
            "mul   {lo}, {p7}, {m1}",
            "mulhu {hi}, {p7}, {m1}",
            "add   {s},  {lo}, {c}",
            "sltu  {k},  {s},  {lo}",
            "add   {a0}, {p2}, {s}",
            "sltu  {s},  {a0}, {s}",
            "add   {hi}, {hi}, {k}",
            "add   {c},  {hi}, {s}",
            "mul   {lo}, {p7}, {m2}",
            "mulhu {hi}, {p7}, {m2}",
            "add   {s},  {lo}, {c}",
            "sltu  {k},  {s},  {lo}",
            "add   {a1}, {p3}, {s}",
            "sltu  {s},  {a1}, {s}",
            "add   {hi}, {hi}, {k}",
            "add   {c},  {hi}, {s}",
            "mul   {lo}, {p7}, {m3}",
            "mulhu {hi}, {p7}, {m3}",
            "add   {s},  {lo}, {c}",
            "sltu  {k},  {s},  {lo}",
            "add   {a2}, {p4}, {s}",
            "sltu  {s},  {a2}, {s}",
            "add   {hi}, {hi}, {k}",
            "add   {c},  {hi}, {s}",
            "add   {a3}, {p5}, {c}",
            "sltu  {k},  {a3}, {c}",
            "add   {p5}, {p6}, {k}",
            "bnez  {p5}, 21f",
            "bltu  {a3}, {m3}, 22f",
            "bne   {a3}, {m3}, 21f",
            "bltu  {a2}, {m2}, 22f",
            "bne   {a2}, {m2}, 21f",
            "bltu  {a1}, {m1}, 22f",
            "bne   {a1}, {m1}, 21f",
            "bltu  {a0}, {m0}, 22f",
            "21:",
            "sltu  {c},  {a0}, {m0}",
            "sub   {a0}, {a0}, {m0}",
            "sub   {s},  {a1}, {m1}",
            "sltu  {k},  {a1}, {m1}",
            "sltu  {lo}, {s},  {c}",
            "sub   {a1}, {s},  {c}",
            "add   {c},  {k},  {lo}",
            "sub   {s},  {a2}, {m2}",
            "sltu  {k},  {a2}, {m2}",
            "sltu  {lo}, {s},  {c}",
            "sub   {a2}, {s},  {c}",
            "add   {c},  {k},  {lo}",
            "sub   {s},  {a3}, {m3}",
            "sub   {a3}, {s},  {c}",
            "22:",
            "ld    {k}, 40({ctx})",
            "jr    {k}",

            "99:",
            a0 = inout(reg) a0,
            a1 = inout(reg) a1,
            a2 = inout(reg) a2,
            a3 = inout(reg) a3,
            m0 = in(reg) m0,
            m1 = in(reg) m1,
            m2 = in(reg) m2,
            m3 = in(reg) m3,
            np = in(reg) n_prime,
            ctx = in(reg) ctx_ptr,
            cnt = out(reg) _,
            p1 = out(reg) _,
            p2 = out(reg) _,
            p3 = out(reg) _,
            p4 = out(reg) _,
            p5 = out(reg) _,
            p6 = out(reg) _,
            p7 = out(reg) _,
            lo = out(reg) _,
            hi = out(reg) _,
            c = out(reg) _,
            s = out(reg) _,
            k = out(reg) _,
            options(nostack),
        );
    }
    acc[0] = a0;
    acc[1] = a1;
    acc[2] = a2;
    acc[3] = a3;
}

/// Computes `(base * 2^256) mod modulus` for `base < modulus` with 4-limb `modulus` (`modulus[3] != 0`).
#[inline]
fn to_mont_4(base: &[u64; 4], modulus: &[u64; 4]) -> [u64; 4] {
    let shift = modulus[3].leading_zeros();
    let m_norm = if shift == 0 {
        *modulus
    } else {
        let inv = 64 - shift;
        [
            modulus[0] << shift,
            (modulus[1] << shift) | (modulus[0] >> inv),
            (modulus[2] << shift) | (modulus[1] >> inv),
            (modulus[3] << shift) | (modulus[2] >> inv),
        ]
    };
    let mut u = [0u64; 9];
    if shift == 0 {
        u[4..8].copy_from_slice(base);
    } else {
        let inv = 64 - shift;
        u[4] = base[0] << shift;
        u[5] = (base[1] << shift) | (base[0] >> inv);
        u[6] = (base[2] << shift) | (base[1] >> inv);
        u[7] = (base[3] << shift) | (base[2] >> inv);
        u[8] = base[3] >> inv;
    }
    let d1 = m_norm[3];
    let d0 = m_norm[2];
    let recip = reciprocal_word(d1);
    for j in (0..4).rev() {
        let u2 = u[j + 4];
        let q_hat = trial_quotient(u2, u[j + 3], u[j + 2], d1, d0, recip);
        if q_hat != 0 {
            let q128 = u128::from(q_hat);
            let mut brw = 0u64;
            for k in 0..4 {
                let prod = u128::from(m_norm[k]) * q128 + u128::from(brw);
                let (diff, sub_b) = u[j + k].overflowing_sub(prod as u64);
                u[j + k] = diff;
                brw = ((prod >> 64) as u64) + u64::from(sub_b);
            }
            if brw > u2 {
                let mut carry = 0u64;
                for k in 0..4 {
                    let (s1, c1) = u[j + k].overflowing_add(m_norm[k]);
                    let (s2, c2) = s1.overflowing_add(carry);
                    u[j + k] = s2;
                    carry = u64::from(c1) + u64::from(c2);
                }
            }
        }
        u[j + 4] = 0;
    }
    if shift == 0 {
        [u[0], u[1], u[2], u[3]]
    } else {
        let inv = 64 - shift;
        [
            (u[0] >> shift) | (u[1] << inv),
            (u[1] >> shift) | (u[2] << inv),
            (u[2] >> shift) | (u[3] << inv),
            u[3] >> shift,
        ]
    }
}

/// 4-limb odd modular exponentiation using a single-frame schedule executor (`mont_exec_4`)
/// and a `u64` / `u128` LUT-driven sliding-window scanner.
fn modexp_odd_4(base: &[u64; 4], exp: &[u8], modulus: &[u64; 4]) -> [u64; 4] {
    let n_prime = inv_mod_2_64(modulus[0]).wrapping_neg();
    let mut table = [[0u64; 4]; 16];
    table[0] = to_mont_4(base, modulus);
    let total_bits = exp_bit_len(exp);
    let w = sliding_window_width(total_bits, 5);
    let mut acc = [0u64; 4];

    if exp.len() <= 8 {
        let mut exp_u = 0u64;
        for &byte in exp {
            exp_u = (exp_u << 8) | u64::from(byte);
        }
        let mut rem = total_bits;
        let len0 = w.min(rem);
        let val0 = ((exp_u >> (rem - len0)) as usize) & ((1usize << len0) - 1);
        let (tz0, idx0) = ODD_WIN_LUT[val0];
        let first_idx = usize::from(idx0);
        let mut max_idx = first_idx;
        rem -= len0 - usize::from(tz0);

        let mut steps = [0u16; 64];
        let mut n_steps = 0usize;
        while rem > 0 {
            let mut zeros = 0usize;
            while zeros < rem && ((exp_u >> (rem - 1 - zeros)) & 1) == 0 {
                zeros += 1;
            }
            rem -= zeros;
            if rem == 0 {
                steps[n_steps] = (zeros as u16) << 5;
                n_steps += 1;
            } else {
                let len = w.min(rem);
                let val = ((exp_u >> (rem - len)) as usize) & ((1usize << len) - 1);
                let (tz, idx_u8) = ODD_WIN_LUT[val];
                let used = len - usize::from(tz);
                let idx = usize::from(idx_u8);
                if idx > max_idx {
                    max_idx = idx;
                }
                steps[n_steps] = (((zeros + used) as u16) << 5) | ((idx + 1) as u16);
                n_steps += 1;
                rem -= used;
            }
        }
        let sched = MontSchedule4 {
            max_idx,
            first_idx,
            steps: &steps[..n_steps],
            do_from: true,
        };
        mont_exec_4(&mut acc, &mut table, &sched, modulus, n_prime);
        return acc;
    }

    if exp.len() <= 16 {
        let exp_u = exp_to_u128(exp);
        let exp_lo = exp_u as u64;
        let mut rem = total_bits;
        let len0 = w.min(rem);
        let val0 = ((exp_u >> (rem - len0)) as usize) & ((1usize << len0) - 1);
        let (tz0, idx0) = ODD_WIN_LUT[val0];
        let first_idx = usize::from(idx0);
        let mut max_idx = first_idx;
        rem -= len0 - usize::from(tz0);

        let mut steps = [0u16; 128];
        let mut n_steps = 0usize;
        while rem > 0 {
            let mut zeros = 0usize;
            while zeros < rem {
                let bit = if rem - 1 - zeros < 64 {
                    (exp_lo >> (rem - 1 - zeros)) & 1
                } else {
                    ((exp_u >> (rem - 1 - zeros)) & 1) as u64
                };
                if bit != 0 {
                    break;
                }
                zeros += 1;
            }
            rem -= zeros;
            if rem == 0 {
                steps[n_steps] = (zeros as u16) << 5;
                n_steps += 1;
            } else {
                let len = w.min(rem);
                let val = if rem <= 64 {
                    ((exp_lo >> (rem - len)) as usize) & ((1usize << len) - 1)
                } else {
                    ((exp_u >> (rem - len)) as usize) & ((1usize << len) - 1)
                };
                let (tz, idx_u8) = ODD_WIN_LUT[val];
                let used = len - usize::from(tz);
                let idx = usize::from(idx_u8);
                if idx > max_idx {
                    max_idx = idx;
                }
                steps[n_steps] = (((zeros + used) as u16) << 5) | ((idx + 1) as u16);
                n_steps += 1;
                rem -= used;
            }
        }
        let sched = MontSchedule4 {
            max_idx,
            first_idx,
            steps: &steps[..n_steps],
            do_from: true,
        };
        mont_exec_4(&mut acc, &mut table, &sched, modulus, n_prime);
        return acc;
    }

    let mut rem = total_bits;
    let len0 = w.min(rem);
    let val0 = read_exp_bits(exp, rem - len0, len0);
    let (tz0, idx0) = ODD_WIN_LUT[val0];
    let mut first_idx = usize::from(idx0);
    let mut max_idx = first_idx;
    rem -= len0 - usize::from(tz0);

    let full_table_max = (1usize << (w - 1)) - 1;
    let mut chunk_zero = true;
    let mut steps = [0u16; 256];
    let mut n_steps = 0usize;

    loop {
        while rem > 0 && n_steps < steps.len() {
            let mut zeros = 0usize;
            while zeros < rem && zeros < 2000 && exp_bit_at(exp, rem - 1 - zeros) == 0 {
                zeros += 1;
            }
            rem -= zeros;
            if rem == 0 || (zeros == 2000 && exp_bit_at(exp, rem - 1) == 0) {
                steps[n_steps] = (zeros as u16) << 5;
                n_steps += 1;
            } else {
                let len = w.min(rem);
                let val = read_exp_bits(exp, rem - len, len);
                let (tz, idx_u8) = ODD_WIN_LUT[val];
                let used = len - usize::from(tz);
                let idx = usize::from(idx_u8);
                if idx > max_idx {
                    max_idx = idx;
                }
                steps[n_steps] = (((zeros + used) as u16) << 5) | ((idx + 1) as u16);
                n_steps += 1;
                rem -= used;
            }
        }
        let is_last = rem == 0;
        let build_max = if chunk_zero {
            if is_last {
                max_idx
            } else {
                full_table_max
            }
        } else {
            0
        };
        let sched = MontSchedule4 {
            max_idx: build_max,
            first_idx,
            steps: &steps[..n_steps],
            do_from: is_last,
        };
        mont_exec_4(&mut acc, &mut table, &sched, modulus, n_prime);
        if is_last {
            return acc;
        }
        chunk_zero = false;
        first_idx = 16;
        n_steps = 0;
    }
}

/// Fixed-width (`N in {2, 3}`) odd modular exponentiation with lazy sliding-window table fill.
fn modexp_odd_fixed<const N: usize>(base: &[u64; N], exp: &[u8], m: &[u64; N]) -> [u64; N] {
    let n_prime = inv_mod_2_64(m[0]).wrapping_neg();
    let mut wide = [0u64; 9];
    wide[N..2 * N].copy_from_slice(base);
    let mut m_norm = [0u64; 4];
    let mut u_norm = [0u64; 10];
    rem_in_place(
        &mut wide[..2 * N],
        m,
        &mut m_norm[..N],
        &mut u_norm[..=(2 * N)],
    );
    let mut a_bar = [0u64; N];
    a_bar.copy_from_slice(&wide[..N]);

    let total_bits = exp_bit_len(exp);
    let w = sliding_window_width(total_bits, 5);
    let mut table = [[0u64; N]; 16];
    table[0] = a_bar;
    let mut filled = 0usize;
    let mut a2 = [0u64; N];
    let ensure = |idx: usize, filled: &mut usize, a2: &mut [u64; N], table: &mut [[u64; N]; 16]| {
        if idx > *filled {
            if *filled == 0 {
                *a2 = mont_sq_fixed(&table[0], m, n_prime);
            }
            for k in (*filled + 1)..=idx {
                table[k] = mont_mul_fixed(&table[k - 1], a2, m, n_prime);
            }
            *filled = idx;
        }
    };

    let mut rem = total_bits;
    let len0 = w.min(rem);
    let val0 = read_exp_bits(exp, rem - len0, len0);
    let tz0 = val0.trailing_zeros() as usize;
    let idx0 = (val0 >> tz0) >> 1;
    ensure(idx0, &mut filled, &mut a2, &mut table);
    let mut acc = table[idx0];
    rem -= len0 - tz0;

    while rem > 0 {
        if exp_bit_at(exp, rem - 1) == 0 {
            acc = mont_sq_fixed(&acc, m, n_prime);
            rem -= 1;
        } else {
            let len = w.min(rem);
            let val = read_exp_bits(exp, rem - len, len);
            let tz = val.trailing_zeros() as usize;
            let used = len - tz;
            for _ in 0..used {
                acc = mont_sq_fixed(&acc, m, n_prime);
            }
            let idx = (val >> tz) >> 1;
            ensure(idx, &mut filled, &mut a2, &mut table);
            acc = mont_mul_fixed(&acc, &table[idx], m, n_prime);
            rem -= used;
        }
    }
    mont_from_fixed(&acc, m, n_prime)
}

/// 2-limb Montgomery REDC: computes `out[..n] = acc[..2*n] * 2^(-64*n) mod modulus[..n]`
/// given `acc[2*n] == 0`, `acc < modulus * 2^(64*n)`, and `n_prime_2 = -modulus^-1 mod 2^128`.
fn mont_redc_2(acc: &mut [u64], modulus: &[u64], n_prime_2: u128, out: &mut [u64]) {
    let n = modulus.len();
    let acc = &mut acc[..=(2 * n)];
    let mut idx = 0;
    while idx + 2 <= n {
        let t_lo = u128::from(acc[idx]) | (u128::from(acc[idx + 1]) << 64);
        let quot = t_lo.wrapping_mul(n_prime_2);
        let (c0, c1) = addmul_2(
            &mut acc[idx..idx + n],
            modulus,
            quot as u64,
            (quot >> 64) as u64,
        );
        let (s0, k0) = acc[idx + n].overflowing_add(c0);
        acc[idx + n] = s0;
        let (s1, k1a) = acc[idx + n + 1].overflowing_add(c1);
        let (s1, k1b) = s1.overflowing_add(u64::from(k0));
        acc[idx + n + 1] = s1;
        let carry = u64::from(k1a) + u64::from(k1b);
        if carry != 0 {
            propagate_carry(&mut acc[idx + n + 2..], carry);
        }
        idx += 2;
    }
    if idx < n {
        let quot = acc[idx].wrapping_mul(n_prime_2 as u64);
        let carry = addmul_1(&mut acc[idx..idx + n], modulus, quot);
        propagate_carry(&mut acc[idx + n..], carry);
    }
    out[..n].copy_from_slice(&acc[n..2 * n]);
    if acc[2 * n] != 0 || cmp_same_len(&out[..n], modulus) != Ordering::Less {
        let _ = sub_same_len(&mut out[..n], modulus);
    }
}

/// General stack-allocated Montgomery exponentiation for odd `m` with `5 <= n <= MAX_STACK_LIMBS`.
#[inline(never)]
fn modexp_odd_stack(base: &[u64], exp: &[u8], m: &[u64], out: &mut [u64]) {
    let n = m.len();
    let n_prime_2 = neg_inv_mod_2_128(m[0], m[1]);

    let mut prod = [0u64; 2 * MAX_STACK_LIMBS + 1];
    prod[n..2 * n].copy_from_slice(&base[..n]);
    {
        let mut m_norm = [0u64; MAX_STACK_LIMBS];
        let mut u_norm = [0u64; 2 * MAX_STACK_LIMBS + 1];
        rem_in_place(
            &mut prod[..2 * n],
            m,
            &mut m_norm[..n],
            &mut u_norm[..=(2 * n)],
        );
    }
    let mut a_bar = [0u64; MAX_STACK_LIMBS];
    a_bar[..n].copy_from_slice(&prod[..n]);

    let total_bits = exp_bit_len(exp);
    let w = sliding_window_width(total_bits, 5);
    let mut table = [0u64; 16 * MAX_STACK_LIMBS];
    table[..n].copy_from_slice(&a_bar[..n]);
    let mut filled = 0usize;
    let mut a2 = [0u64; MAX_STACK_LIMBS];
    let mut k_scratch = [0u64; KARATSUBA_MAX_SCRATCH];

    let ensure = |idx: usize,
                  filled: &mut usize,
                  a2: &mut [u64; MAX_STACK_LIMBS],
                  table: &mut [u64; 16 * MAX_STACK_LIMBS],
                  prod: &mut [u64; 2 * MAX_STACK_LIMBS + 1],
                  k_scratch: &mut [u64; KARATSUBA_MAX_SCRATCH]| {
        if idx > *filled {
            if *filled == 0 {
                karatsuba_sq(&mut prod[..2 * n], &table[..n], k_scratch);
                prod[2 * n] = 0;
                mont_redc_2(prod, m, n_prime_2, &mut a2[..n]);
            }
            for k in (*filled + 1)..=idx {
                let (prev_part, next_part) = table.split_at_mut(k * n);
                let prev = &prev_part[(k - 1) * n..k * n];
                karatsuba_mul(&mut prod[..2 * n], prev, &a2[..n], k_scratch);
                prod[2 * n] = 0;
                mont_redc_2(prod, m, n_prime_2, &mut next_part[..n]);
            }
            *filled = idx;
        }
    };

    let mut acc = [0u64; MAX_STACK_LIMBS];
    let mut tmp = [0u64; MAX_STACK_LIMBS];
    let mut rem = total_bits;
    let len0 = w.min(rem);
    let val0 = read_exp_bits(exp, rem - len0, len0);
    let tz0 = val0.trailing_zeros() as usize;
    let idx0 = (val0 >> tz0) >> 1;
    ensure(
        idx0,
        &mut filled,
        &mut a2,
        &mut table,
        &mut prod,
        &mut k_scratch,
    );
    acc[..n].copy_from_slice(&table[idx0 * n..(idx0 + 1) * n]);
    rem -= len0 - tz0;

    while rem > 0 {
        if exp_bit_at(exp, rem - 1) == 0 {
            karatsuba_sq(&mut prod[..2 * n], &acc[..n], &mut k_scratch);
            prod[2 * n] = 0;
            mont_redc_2(&mut prod, m, n_prime_2, &mut tmp[..n]);
            acc[..n].copy_from_slice(&tmp[..n]);
            rem -= 1;
        } else {
            let len = w.min(rem);
            let val = read_exp_bits(exp, rem - len, len);
            let tz = val.trailing_zeros() as usize;
            let used = len - tz;
            for _ in 0..used {
                karatsuba_sq(&mut prod[..2 * n], &acc[..n], &mut k_scratch);
                prod[2 * n] = 0;
                mont_redc_2(&mut prod, m, n_prime_2, &mut tmp[..n]);
                acc[..n].copy_from_slice(&tmp[..n]);
            }
            let idx = (val >> tz) >> 1;
            ensure(
                idx,
                &mut filled,
                &mut a2,
                &mut table,
                &mut prod,
                &mut k_scratch,
            );
            karatsuba_mul(
                &mut prod[..2 * n],
                &acc[..n],
                &table[idx * n..(idx + 1) * n],
                &mut k_scratch,
            );
            prod[2 * n] = 0;
            mont_redc_2(&mut prod, m, n_prime_2, &mut tmp[..n]);
            acc[..n].copy_from_slice(&tmp[..n]);
            rem -= used;
        }
    }

    prod[..n].copy_from_slice(&acc[..n]);
    prod[n..=(2 * n)].fill(0);
    mont_redc_2(&mut prod, m, n_prime_2, out);
}

/// Direct square-and-multiply for small exponents (`1 <= exp_val <= 16`) without Montgomery setup
/// or even/odd CRT splitting. Works for both odd and even moduli.
#[inline(never)]
fn modexp_small_exp_tier<const CAP: usize, const TWO_CAP_P1: usize, const SCRATCH: usize>(
    base: &[u64],
    exp_val: u64,
    m: &[u64],
    out: &mut [u64],
) -> usize {
    let n = m.len();
    let mut acc = [0u64; CAP];
    let mut prod = [0u64; TWO_CAP_P1];
    let mut k_scratch = [0u64; SCRATCH];

    let tz_limbs = m.iter().take_while(|&&x| x == 0).count();
    let m_eff = &m[tz_limbs..];
    let ne = m_eff.len();
    let shift = m_eff[ne - 1].leading_zeros();
    let mut m_norm = [0u64; CAP];
    let _ = shl_limbs(m_eff, &mut m_norm[..ne], shift);
    let recip = reciprocal_word(m_norm[ne - 1]);
    let v_top_storage;
    let v_top = if ne >= 6 {
        let m_top: [u64; 5] = [
            m_norm[ne - 5],
            m_norm[ne - 4],
            m_norm[ne - 3],
            m_norm[ne - 2],
            m_norm[ne - 1],
        ];
        v_top_storage = compute_top_recip_5(&m_top, recip);
        Some(&v_top_storage)
    } else {
        None
    };
    let mut u_norm = [0u64; TWO_CAP_P1];

    let reduce = |buf: &mut [u64], u_norm: &mut [u64]| {
        let u_len = trim_limbs(buf);
        if u_len < n || (u_len == n && cmp_same_len(&buf[..n], m) == Ordering::Less) {
            return;
        }
        let u_eff_len = u_len - tz_limbs;
        rem_normalized_core(
            &mut buf[tz_limbs..u_len],
            u_eff_len,
            &m_norm[..ne],
            shift,
            recip,
            v_top,
            u_norm,
        );
    };

    let b_len = trim_limbs(base);
    acc[..b_len].copy_from_slice(&base[..b_len]);
    let mut acc_len = b_len;
    let bit_len = 64 - exp_val.leading_zeros();
    for bit in (0..bit_len - 1).rev() {
        let sq_len = 2 * acc_len;
        karatsuba_sq(&mut prod[..sq_len], &acc[..acc_len], &mut k_scratch);
        reduce(&mut prod[..sq_len], &mut u_norm);
        acc_len = trim_limbs(&prod[..sq_len.min(n)]);
        if acc_len == 0 {
            return 0;
        }
        acc[..acc_len].copy_from_slice(&prod[..acc_len]);

        if (exp_val >> bit) & 1 == 1 {
            let mul_len = acc_len + b_len;
            if acc_len == b_len {
                karatsuba_mul(
                    &mut prod[..mul_len],
                    &acc[..acc_len],
                    &base[..b_len],
                    &mut k_scratch,
                );
            } else {
                schoolbook_mul(&mut prod[..mul_len], &acc[..acc_len], &base[..b_len]);
            }
            reduce(&mut prod[..mul_len], &mut u_norm);
            acc_len = trim_limbs(&prod[..mul_len.min(n)]);
            if acc_len == 0 {
                return 0;
            }
            acc[..acc_len].copy_from_slice(&prod[..acc_len]);
        }
    }
    out[..acc_len].copy_from_slice(&acc[..acc_len]);
    acc_len
}

/// Computes `base^exp mod 2^k` (`k >= 1`, `s = ceil(k/64) <= MAX_STACK_LIMBS`) into `out[..s]`.
#[inline(never)]
fn modexp_pow2_stack(base: &[u64], exp: &[u8], k: usize, out: &mut [u64]) {
    let s = k.div_ceil(64);
    let top_bits = k & 63;
    let top_mask = if top_bits == 0 {
        u64::MAX
    } else {
        (1u64 << top_bits) - 1
    };
    let out = &mut out[..s];
    out.fill(0);

    let mut b = [0u64; MAX_STACK_LIMBS];
    let copy_len = base.len().min(s);
    b[..copy_len].copy_from_slice(&base[..copy_len]);
    b[s - 1] &= top_mask;

    if k == 1 {
        out[0] = b[0] & 1;
        return;
    }

    if b[0] & 1 == 0 {
        let b_len = trim_limbs(&b[..s]);
        if b_len == 0 {
            return;
        }
        let tz_limbs = b[..b_len].iter().take_while(|&&x| x == 0).count();
        let tz_bits = tz_limbs * 64 + b[tz_limbs].trailing_zeros() as usize;
        let needed = k.div_ceil(tz_bits);
        if exp_ge_usize(exp, needed) {
            return;
        }
    }

    // Carmichael's theorem: lambda(2^k) = 2^(k-2) for k >= 3 (and 2 for k = 2).
    let mut eff_exp_buf = [0u8; MAX_STACK_LIMBS * 8];
    let eff_exp: &[u8] = if b[0] & 1 == 1 {
        let keep_bits = if k == 2 { 1 } else { k - 2 };
        let keep_bytes = keep_bits.div_ceil(8);
        if exp.len() >= keep_bytes {
            let tail = &exp[exp.len() - keep_bytes..];
            eff_exp_buf[..keep_bytes].copy_from_slice(tail);
            let rem_bits = keep_bits & 7;
            if rem_bits != 0 {
                eff_exp_buf[0] &= (1u8 << rem_bits) - 1;
            }
            strip_leading_zeros(&eff_exp_buf[..keep_bytes])
        } else {
            exp
        }
    } else {
        exp
    };
    if eff_exp.is_empty() {
        out[0] = 1;
        return;
    }

    if s == 1 {
        out[0] = pow_mod_pow2_u64(b[0], eff_exp, top_mask);
        return;
    }

    let total_bits = exp_bit_len(eff_exp);
    let w = sliding_window_width(total_bits, 4);
    let mut table = [0u64; 8 * MAX_STACK_LIMBS];
    table[..s].copy_from_slice(&b[..s]);
    let mut filled = 0usize;
    let mut b2 = [0u64; MAX_STACK_LIMBS];
    let ensure = |idx: usize,
                  filled: &mut usize,
                  b2: &mut [u64; MAX_STACK_LIMBS],
                  table: &mut [u64; 8 * MAX_STACK_LIMBS]| {
        if idx > *filled {
            if *filled == 0 {
                low_mul(&mut b2[..s], &table[..s], &table[..s], s);
            }
            for step in (*filled + 1)..=idx {
                let (prev_part, next_part) = table.split_at_mut(step * s);
                low_mul(
                    &mut next_part[..s],
                    &prev_part[(step - 1) * s..step * s],
                    &b2[..s],
                    s,
                );
            }
            *filled = idx;
        }
    };

    let mut acc = [0u64; MAX_STACK_LIMBS];
    let mut tmp = [0u64; MAX_STACK_LIMBS];
    let mut rem = total_bits;
    let len0 = w.min(rem);
    let val0 = read_exp_bits(eff_exp, rem - len0, len0);
    let tz0 = val0.trailing_zeros() as usize;
    let idx0 = (val0 >> tz0) >> 1;
    ensure(idx0, &mut filled, &mut b2, &mut table);
    acc[..s].copy_from_slice(&table[idx0 * s..(idx0 + 1) * s]);
    rem -= len0 - tz0;

    while rem > 0 {
        if exp_bit_at(eff_exp, rem - 1) == 0 {
            low_mul(&mut tmp, &acc[..s], &acc[..s], s);
            acc[..s].copy_from_slice(&tmp[..s]);
            rem -= 1;
        } else {
            let len = w.min(rem);
            let val = read_exp_bits(eff_exp, rem - len, len);
            let tz = val.trailing_zeros() as usize;
            let used = len - tz;
            for _ in 0..used {
                low_mul(&mut tmp, &acc[..s], &acc[..s], s);
                acc[..s].copy_from_slice(&tmp[..s]);
            }
            let idx = (val >> tz) >> 1;
            ensure(idx, &mut filled, &mut b2, &mut table);
            low_mul(&mut tmp, &acc[..s], &table[idx * s..(idx + 1) * s], s);
            acc[..s].copy_from_slice(&tmp[..s]);
            rem -= used;
        }
    }

    acc[s - 1] &= top_mask;
    out.copy_from_slice(&acc[..s]);
}

#[inline]
fn pow_mod_pow2_u64(base: u64, exp: &[u8], mask: u64) -> u64 {
    let total_bits = exp_bit_len(exp);
    let mut acc = base;
    for bit in (0..total_bits - 1).rev() {
        acc = acc.wrapping_mul(acc);
        if exp_bit_at(exp, bit) == 1 {
            acc = acc.wrapping_mul(base);
        }
    }
    acc & mask
}

#[inline]
fn pow_mod_pow2_u64_fast(base: u64, exp: &[u8], pow2_bits: usize) -> u64 {
    let mask = if pow2_bits == 64 {
        u64::MAX
    } else {
        (1u64 << pow2_bits) - 1
    };
    let b = base & mask;
    if pow2_bits == 1 {
        return b;
    }
    if b & 1 == 0 {
        if b == 0 {
            return 0;
        }
        let tz = b.trailing_zeros() as usize;
        if exp_ge_usize(exp, pow2_bits.div_ceil(tz)) {
            return 0;
        }
        return pow_mod_pow2_u64(b, exp, mask);
    }
    // Carmichael's theorem: odd bases mod 2^k have order dividing 2^max(k - 2, 1).
    let keep_bits = if pow2_bits == 2 { 1 } else { pow2_bits - 2 };
    let take_bytes = keep_bits.div_ceil(8).min(exp.len());
    let mut exp_u = 0u64;
    for &byte in &exp[exp.len() - take_bytes..] {
        exp_u = (exp_u << 8) | u64::from(byte);
    }
    if keep_bits < 64 {
        exp_u &= (1u64 << keep_bits) - 1;
    }
    if exp_u == 0 {
        return 1;
    }
    // Right-to-left scan avoids software `leading_zeros` on RV64IM.
    let mut acc = 1u64;
    let mut cur = b;
    while exp_u > 1 {
        if exp_u & 1 != 0 {
            acc = acc.wrapping_mul(cur);
        }
        cur = cur.wrapping_mul(cur);
        exp_u >>= 1;
    }
    acc.wrapping_mul(cur) & mask
}

#[inline]
fn exp_ge_usize(exp: &[u8], target: usize) -> bool {
    if exp.len() > core::mem::size_of::<usize>() {
        return true;
    }
    let mut val = 0usize;
    for &b in exp {
        val = (val << 8) | usize::from(b);
    }
    val >= target
}

/// Requires non-empty `exp` with no leading zero bytes; returns `Some(val)` when `val <= 16`.
#[inline]
fn small_exp_u64(exp: &[u8]) -> Option<u64> {
    if exp.len() == 1 && exp[0] <= 16 {
        Some(u64::from(exp[0]))
    } else {
        None
    }
}

/// Dispatches stack-allocated odd modular exponentiation for `odd` (`odd[0] & 1 == 1`, `odd >= 3`)
/// with already-reduced `base` (`base < odd`).
fn modexp_odd_dispatch(base: &[u64], exp: &[u8], odd: &[u64], out: &mut [u64]) -> usize {
    let n = odd.len();
    out[..n].fill(0);
    let b_len = trim_limbs(base);
    if b_len == 0 {
        return 0;
    }
    if b_len == 1 && base[0] == 1 {
        out[0] = 1;
        return 1;
    }
    match n {
        1 => {
            out[0] = modexp_odd_1(base[0], exp, odd[0]);
            usize::from(out[0] != 0)
        }
        2 => {
            let b = [base[0], base[1]];
            let m = [odd[0], odd[1]];
            let res = modexp_odd_fixed::<2>(&b, exp, &m);
            out[..2].copy_from_slice(&res);
            trim_limbs(&out[..2])
        }
        3 => {
            let b = [base[0], base[1], base[2]];
            let m = [odd[0], odd[1], odd[2]];
            let res = modexp_odd_fixed::<3>(&b, exp, &m);
            out[..3].copy_from_slice(&res);
            trim_limbs(&out[..3])
        }
        4 => {
            let b = [base[0], base[1], base[2], base[3]];
            let m = [odd[0], odd[1], odd[2], odd[3]];
            let res = modexp_odd_4(&b, exp, &m);
            out[..4].copy_from_slice(&res);
            trim_limbs(&out[..4])
        }
        _ => {
            modexp_odd_stack(base, exp, odd, &mut out[..n]);
            trim_limbs(&out[..n])
        }
    }
}

/// Dedicated zero-`memset` fast path for `<= 32`-byte bases and moduli (`<= 4` limbs).
fn modexp_u256(b_bytes: &[u8], exp: &[u8], m_bytes: &[u8], b_len: usize, m_len: usize) -> Vec<u8> {
    let mut m_arr = [0u64; 4];
    let mut b_arr = [0u64; 4];
    be_bytes_to_limbs(m_bytes, &mut m_arr[..m_len]);
    be_bytes_to_limbs(b_bytes, &mut b_arr[..b_len]);
    let modulus = &m_arr[..m_len];

    if b_len == 4 && m_len == 4 {
        if cmp_same_len(&b_arr, &m_arr) != Ordering::Less {
            rem_4by4(&mut b_arr, &m_arr);
        }
    } else if b_len > m_len
        || (b_len == m_len && cmp_same_len(&b_arr[..m_len], modulus) != Ordering::Less)
    {
        let mut m_norm = [0u64; 4];
        let mut u_norm = [0u64; 5];
        rem_in_place(
            &mut b_arr[..b_len],
            modulus,
            &mut m_norm[..m_len],
            &mut u_norm[..=b_len],
        );
    }
    let rb_len = trim_limbs(&b_arr[..m_len]);
    if rb_len == 0 {
        return vec![0];
    }
    if rb_len == 1 && b_arr[0] == 1 {
        return vec![1];
    }
    if exp.len() == 1 && exp[0] == 1 {
        return limbs_to_be_bytes(&b_arr[..rb_len]);
    }

    let mut out = [0u64; 4];
    if let Some(exp_val) = small_exp_u64(exp) {
        if m_len >= 2 || exp_val <= 2 {
            let out_len = modexp_small_exp_tier::<4, 9, 16>(
                &b_arr[..m_len],
                exp_val,
                modulus,
                &mut out[..m_len],
            );
            return limbs_to_be_bytes(&out[..out_len]);
        }
    }

    if modulus[0] & 1 == 1 {
        let out_len = modexp_odd_dispatch(&b_arr[..m_len], exp, modulus, &mut out[..m_len]);
        return limbs_to_be_bytes(&out[..out_len]);
    }

    let tz_limbs = modulus.iter().take_while(|&&x| x == 0).count();
    let tz_sub = modulus[tz_limbs].trailing_zeros();
    let pow2_bits = tz_limbs * 64 + tz_sub as usize;

    let mut odd = [0u64; 4];
    let raw_odd_len = m_len - tz_limbs;
    shr_limbs(&modulus[tz_limbs..m_len], &mut odd[..raw_odd_len], tz_sub);
    let odd_len = trim_limbs(&odd[..raw_odd_len]);

    if odd_len == 1 && odd[0] == 1 {
        if pow2_bits <= 64 {
            out[0] = pow_mod_pow2_u64_fast(b_arr[0], exp, pow2_bits);
            return limbs_to_be_bytes(&out[..usize::from(out[0] != 0)]);
        }
        modexp_pow2_stack(&b_arr[..rb_len], exp, pow2_bits, &mut out[..m_len]);
        return limbs_to_be_bytes(&out[..m_len]);
    }

    let mut b_odd = [0u64; 4];
    b_odd[..rb_len].copy_from_slice(&b_arr[..rb_len]);
    if rb_len == 4 && odd_len == 4 {
        if cmp_same_len(&b_odd, &odd) != Ordering::Less {
            rem_4by4(&mut b_odd, &odd);
        }
    } else if rb_len > odd_len
        || (rb_len == odd_len && cmp_same_len(&b_odd[..odd_len], &odd[..odd_len]) != Ordering::Less)
    {
        let mut m_norm = [0u64; 4];
        let mut u_norm = [0u64; 5];
        rem_in_place(
            &mut b_odd[..rb_len],
            &odd[..odd_len],
            &mut m_norm[..odd_len],
            &mut u_norm[..=rb_len],
        );
    }
    let mut x1 = [0u64; 4];
    let x1_len = modexp_odd_dispatch(&b_odd[..odd_len], exp, &odd[..odd_len], &mut x1[..odd_len]);

    if pow2_bits == 1 {
        out[..x1_len].copy_from_slice(&x1[..x1_len]);
        let x2 = b_arr[0] & 1;
        if (out[0] & 1) != x2 {
            let carry = add_same_len(&mut out[..odd_len], &odd[..odd_len]);
            if odd_len < m_len {
                out[odd_len] = carry;
            }
        }
        return limbs_to_be_bytes(&out[..m_len]);
    }

    if pow2_bits <= 64 {
        let x2_word = pow_mod_pow2_u64_fast(b_arr[0], exp, pow2_bits);
        let mask = if pow2_bits == 64 {
            u64::MAX
        } else {
            (1u64 << pow2_bits) - 1
        };
        let odd_inv = inv_mod_2_64(odd[0]);
        let crt_coeff = x2_word.wrapping_sub(x1[0]).wrapping_mul(odd_inv) & mask;
        out[..x1_len].copy_from_slice(&x1[..x1_len]);
        if crt_coeff != 0 {
            let carry = addmul_1(&mut out[..odd_len], &odd[..odd_len], crt_coeff);
            if odd_len < m_len {
                propagate_carry(&mut out[odd_len..m_len], carry);
            }
        }
        return limbs_to_be_bytes(&out[..m_len]);
    }

    let pow2_limbs = pow2_bits.div_ceil(64);
    let top_bits = pow2_bits & 63;
    let top_mask = if top_bits == 0 {
        u64::MAX
    } else {
        (1u64 << top_bits) - 1
    };
    let mut x2 = [0u64; 4];
    modexp_pow2_stack(&b_arr[..rb_len], exp, pow2_bits, &mut x2[..pow2_limbs]);

    let mut odd_inv = [0u64; 4];
    let mut inv_scratch = [0u64; 8];
    inv_mod_pow2_limbs(
        &odd[..odd_len],
        pow2_limbs,
        &mut odd_inv[..pow2_limbs],
        &mut inv_scratch,
    );

    let mut diff = [0u64; 4];
    let mut borrow = 0u64;
    for idx in 0..pow2_limbs {
        let x1_i = if idx < x1_len { x1[idx] } else { 0 };
        let (d1, b1) = x2[idx].overflowing_sub(x1_i);
        let (d2, b2) = d1.overflowing_sub(borrow);
        diff[idx] = d2;
        borrow = u64::from(b1) + u64::from(b2);
    }
    diff[pow2_limbs - 1] &= top_mask;

    let mut crt_coeff = [0u64; 4];
    low_mul(
        &mut crt_coeff[..pow2_limbs],
        &diff[..pow2_limbs],
        &odd_inv[..pow2_limbs],
        pow2_limbs,
    );
    crt_coeff[pow2_limbs - 1] &= top_mask;
    let crt_len = trim_limbs(&crt_coeff[..pow2_limbs]);

    if crt_len > 0 {
        low_mul(
            &mut out[..m_len],
            &odd[..odd_len],
            &crt_coeff[..crt_len],
            m_len,
        );
    }
    if x1_len > 0 {
        let carry = add_same_len(&mut out[..x1_len], &x1[..x1_len]);
        if x1_len < m_len {
            propagate_carry(&mut out[x1_len..m_len], carry);
        }
    }
    limbs_to_be_bytes(&out[..m_len])
}

fn modexp_stack_tier<const CAP: usize, const TWO_CAP_P1: usize, const SCRATCH: usize>(
    b_bytes: &[u8],
    exp: &[u8],
    m_bytes: &[u8],
    b_len: usize,
    m_len: usize,
) -> Vec<u8> {
    let mut m_buf = [0u64; CAP];
    let mut b_buf = [0u64; CAP];
    be_bytes_to_limbs(m_bytes, &mut m_buf[..m_len]);
    be_bytes_to_limbs(b_bytes, &mut b_buf[..b_len]);
    let mut out = [0u64; CAP];
    let out_len = modexp_limbs_tier::<CAP, TWO_CAP_P1, SCRATCH>(
        &mut b_buf,
        b_len,
        exp,
        &m_buf[..m_len],
        &mut out[..m_len],
    );
    limbs_to_be_bytes(&out[..out_len])
}

fn modexp_limbs_tier<const CAP: usize, const TWO_CAP_P1: usize, const SCRATCH: usize>(
    b_red: &mut [u64; CAP],
    b_len_in: usize,
    exp: &[u8],
    modulus: &[u64],
    out: &mut [u64],
) -> usize {
    let n = modulus.len();
    let b_len = trim_limbs(&b_red[..b_len_in]);
    if b_len > n || (b_len == n && cmp_same_len(&b_red[..n], modulus) != Ordering::Less) {
        let mut m_norm = [0u64; CAP];
        let mut u_norm = [0u64; TWO_CAP_P1];
        rem_in_place(
            &mut b_red[..b_len],
            modulus,
            &mut m_norm[..n],
            &mut u_norm[..=b_len],
        );
    }
    let rb_len = trim_limbs(&b_red[..n]);
    if rb_len == 0 {
        return 0;
    }
    if rb_len == 1 && b_red[0] == 1 {
        out[0] = 1;
        return 1;
    }
    if exp.len() == 1 && exp[0] == 1 {
        out[..rb_len].copy_from_slice(&b_red[..rb_len]);
        return rb_len;
    }

    if let Some(exp_val) = small_exp_u64(exp) {
        if n >= 2 || exp_val <= 2 {
            return modexp_small_exp_tier::<CAP, TWO_CAP_P1, SCRATCH>(
                &b_red[..n],
                exp_val,
                modulus,
                out,
            );
        }
    }

    if modulus[0] & 1 == 1 {
        return modexp_odd_dispatch(&b_red[..n], exp, modulus, out);
    }

    let tz_limbs = modulus.iter().take_while(|&&x| x == 0).count();
    let tz_sub = modulus[tz_limbs].trailing_zeros();
    let pow2_bits = tz_limbs * 64 + tz_sub as usize;

    let mut odd = [0u64; CAP];
    let raw_odd_len = n - tz_limbs;
    shr_limbs(&modulus[tz_limbs..n], &mut odd[..raw_odd_len], tz_sub);
    let odd_len = trim_limbs(&odd[..raw_odd_len]);

    if odd_len == 1 && odd[0] == 1 {
        modexp_pow2_stack(&b_red[..rb_len], exp, pow2_bits, out);
        return trim_limbs(&out[..n]);
    }

    let mut b_odd = [0u64; CAP];
    b_odd[..rb_len].copy_from_slice(&b_red[..rb_len]);
    if rb_len > odd_len
        || (rb_len == odd_len && cmp_same_len(&b_odd[..odd_len], &odd[..odd_len]) != Ordering::Less)
    {
        let mut m_norm = [0u64; CAP];
        let mut u_norm = [0u64; TWO_CAP_P1];
        rem_in_place(
            &mut b_odd[..rb_len],
            &odd[..odd_len],
            &mut m_norm[..odd_len],
            &mut u_norm[..=rb_len],
        );
    }
    let mut x1 = [0u64; CAP];
    let x1_len = modexp_odd_dispatch(&b_odd[..odd_len], exp, &odd[..odd_len], &mut x1[..odd_len]);

    if pow2_bits == 1 {
        out[..n].fill(0);
        out[..x1_len].copy_from_slice(&x1[..x1_len]);
        let x2 = b_red[0] & 1;
        if (out[0] & 1) != x2 {
            let carry = add_same_len(&mut out[..odd_len], &odd[..odd_len]);
            if odd_len < n {
                out[odd_len] = carry;
            }
        }
        return trim_limbs(&out[..n]);
    }

    if pow2_bits <= 64 {
        let x2_word = pow_mod_pow2_u64_fast(b_red[0], exp, pow2_bits);
        let mask = if pow2_bits == 64 {
            u64::MAX
        } else {
            (1u64 << pow2_bits) - 1
        };
        let odd_inv = inv_mod_2_64(odd[0]);
        let crt_coeff = x2_word.wrapping_sub(x1[0]).wrapping_mul(odd_inv) & mask;
        out[..n].fill(0);
        out[..x1_len].copy_from_slice(&x1[..x1_len]);
        if crt_coeff != 0 {
            let carry = addmul_1(&mut out[..odd_len], &odd[..odd_len], crt_coeff);
            if odd_len < n {
                propagate_carry(&mut out[odd_len..n], carry);
            }
        }
        return trim_limbs(&out[..n]);
    }

    let pow2_limbs = pow2_bits.div_ceil(64);
    let top_bits = pow2_bits & 63;
    let top_mask = if top_bits == 0 {
        u64::MAX
    } else {
        (1u64 << top_bits) - 1
    };
    let mut x2 = [0u64; CAP];
    modexp_pow2_stack(&b_red[..rb_len], exp, pow2_bits, &mut x2[..pow2_limbs]);

    let mut odd_inv = [0u64; CAP];
    let mut inv_scratch = [0u64; TWO_CAP_P1];
    inv_mod_pow2_limbs(
        &odd[..odd_len],
        pow2_limbs,
        &mut odd_inv[..pow2_limbs],
        &mut inv_scratch,
    );

    let mut diff = [0u64; CAP];
    let mut borrow = 0u64;
    for idx in 0..pow2_limbs {
        let x1_i = if idx < x1_len { x1[idx] } else { 0 };
        let (d1, b1) = x2[idx].overflowing_sub(x1_i);
        let (d2, b2) = d1.overflowing_sub(borrow);
        diff[idx] = d2;
        borrow = u64::from(b1) + u64::from(b2);
    }
    diff[pow2_limbs - 1] &= top_mask;

    let mut crt_coeff = [0u64; CAP];
    low_mul(
        &mut crt_coeff[..pow2_limbs],
        &diff[..pow2_limbs],
        &odd_inv[..pow2_limbs],
        pow2_limbs,
    );
    crt_coeff[pow2_limbs - 1] &= top_mask;
    let crt_len = trim_limbs(&crt_coeff[..pow2_limbs]);

    out[..n].fill(0);
    if crt_len > 0 {
        low_mul(&mut out[..n], &odd[..odd_len], &crt_coeff[..crt_len], n);
    }
    if x1_len > 0 {
        let carry = add_same_len(&mut out[..x1_len], &x1[..x1_len]);
        if x1_len < n {
            propagate_carry(&mut out[x1_len..n], carry);
        }
    }
    trim_limbs(&out[..n])
}

/// Heap-backed path for oversized inputs (`> 1024` bytes, pre-Osaka or direct API callers).
#[inline(never)]
fn modexp_limbs_heap(base: &[u64], exp: &[u8], modulus: &[u64], out: &mut [u64]) -> usize {
    let n = modulus.len();
    let b_len = trim_limbs(base);
    let mut b_red = vec![0u64; b_len.max(n)];
    b_red[..b_len].copy_from_slice(&base[..b_len]);
    if b_len > n || (b_len == n && cmp_same_len(&b_red[..n], modulus) != Ordering::Less) {
        let mut m_norm = vec![0u64; n];
        let mut u_norm = vec![0u64; b_len + 1];
        rem_in_place(&mut b_red[..b_len], modulus, &mut m_norm, &mut u_norm);
    }
    let rb_len = trim_limbs(&b_red[..n]);
    if rb_len == 0 {
        return 0;
    }
    if rb_len == 1 && b_red[0] == 1 {
        out[0] = 1;
        return 1;
    }
    if exp.len() == 1 && exp[0] == 1 {
        out[..rb_len].copy_from_slice(&b_red[..rb_len]);
        return rb_len;
    }
    if n <= MAX_STACK_LIMBS {
        let mut b_buf = [0u64; MAX_STACK_LIMBS];
        b_buf[..rb_len].copy_from_slice(&b_red[..rb_len]);
        return modexp_limbs_tier::<
            MAX_STACK_LIMBS,
            { 2 * MAX_STACK_LIMBS + 1 },
            KARATSUBA_MAX_SCRATCH,
        >(&mut b_buf, rb_len, exp, modulus, out);
    }

    if let Some(exp_val) = small_exp_u64(exp) {
        return modexp_small_exp_heap(&b_red[..n], exp_val, modulus, out);
    }

    if modulus[0] & 1 == 1 {
        modexp_odd_heap(&b_red[..n], exp, modulus, out);
        return trim_limbs(out);
    }

    let tz_limbs = modulus.iter().take_while(|&&x| x == 0).count();
    let tz_sub = modulus[tz_limbs].trailing_zeros();
    let pow2_bits = tz_limbs * 64 + tz_sub as usize;
    let raw_odd_len = n - tz_limbs;
    let mut odd = vec![0u64; raw_odd_len];
    shr_limbs(&modulus[tz_limbs..n], &mut odd, tz_sub);
    let odd_len = trim_limbs(&odd);
    odd.truncate(odd_len);

    if odd_len == 1 && odd[0] == 1 {
        modexp_pow2_heap(&b_red[..rb_len], exp, pow2_bits, out);
        return trim_limbs(out);
    }

    let mut b_odd = vec![0u64; rb_len.max(odd_len)];
    b_odd[..rb_len].copy_from_slice(&b_red[..rb_len]);
    if rb_len > odd_len
        || (rb_len == odd_len && cmp_same_len(&b_odd[..odd_len], &odd) != Ordering::Less)
    {
        let mut m_norm = vec![0u64; odd_len];
        let mut u_norm = vec![0u64; rb_len + 1];
        rem_in_place(&mut b_odd[..rb_len], &odd, &mut m_norm, &mut u_norm);
    }
    let mut x1 = vec![0u64; odd_len];
    let x1_len = if odd_len <= MAX_STACK_LIMBS {
        modexp_odd_dispatch(&b_odd[..odd_len], exp, &odd, &mut x1)
    } else {
        let rb_odd = trim_limbs(&b_odd[..odd_len]);
        if rb_odd == 0 {
            0
        } else if rb_odd == 1 && b_odd[0] == 1 {
            x1[0] = 1;
            1
        } else {
            modexp_odd_heap(&b_odd[..odd_len], exp, &odd, &mut x1);
            trim_limbs(&x1)
        }
    };

    let pow2_limbs = pow2_bits.div_ceil(64);
    let top_bits = pow2_bits & 63;
    let top_mask = if top_bits == 0 {
        u64::MAX
    } else {
        (1u64 << top_bits) - 1
    };
    let mut x2 = vec![0u64; pow2_limbs];
    modexp_pow2_heap(&b_red[..rb_len], exp, pow2_bits, &mut x2);

    let mut odd_inv = vec![0u64; pow2_limbs];
    let mut inv_scratch = vec![0u64; 2 * pow2_limbs];
    inv_mod_pow2_limbs(&odd, pow2_limbs, &mut odd_inv, &mut inv_scratch);

    let mut diff = vec![0u64; pow2_limbs];
    let mut borrow = 0u64;
    for idx in 0..pow2_limbs {
        let x1_i = if idx < x1_len { x1[idx] } else { 0 };
        let (d1, b1) = x2[idx].overflowing_sub(x1_i);
        let (d2, b2) = d1.overflowing_sub(borrow);
        diff[idx] = d2;
        borrow = u64::from(b1) + u64::from(b2);
    }
    diff[pow2_limbs - 1] &= top_mask;

    let mut crt_coeff = vec![0u64; pow2_limbs];
    low_mul(&mut crt_coeff, &diff, &odd_inv, pow2_limbs);
    crt_coeff[pow2_limbs - 1] &= top_mask;
    let crt_len = trim_limbs(&crt_coeff);

    out[..n].fill(0);
    if crt_len > 0 {
        low_mul(&mut out[..n], &odd, &crt_coeff[..crt_len], n);
    }
    if x1_len > 0 {
        let carry = add_same_len(&mut out[..x1_len], &x1[..x1_len]);
        if x1_len < n {
            propagate_carry(&mut out[x1_len..n], carry);
        }
    }
    trim_limbs(&out[..n])
}

fn modexp_small_exp_heap(base: &[u64], exp_val: u64, m: &[u64], out: &mut [u64]) -> usize {
    let n = m.len();
    let tz_limbs = m.iter().take_while(|&&x| x == 0).count();
    let m_eff = &m[tz_limbs..];
    let ne = m_eff.len();
    let shift = m_eff[ne - 1].leading_zeros();
    let mut m_norm = vec![0u64; ne];
    let _ = shl_limbs(m_eff, &mut m_norm, shift);
    let recip = reciprocal_word(m_norm[ne - 1]);
    let v_top_storage;
    let v_top = if ne >= 6 {
        let m_top: [u64; 5] = [
            m_norm[ne - 5],
            m_norm[ne - 4],
            m_norm[ne - 3],
            m_norm[ne - 2],
            m_norm[ne - 1],
        ];
        v_top_storage = compute_top_recip_5(&m_top, recip);
        Some(&v_top_storage)
    } else {
        None
    };
    let mut u_norm = vec![0u64; 2 * n + 1];
    let mut acc = vec![0u64; n];
    let mut prod = vec![0u64; 2 * n];
    let mut k_scratch = vec![0u64; 4 * n + 128];

    let b_len = trim_limbs(base);
    acc[..b_len].copy_from_slice(&base[..b_len]);
    let mut acc_len = b_len;
    let bit_len = 64 - exp_val.leading_zeros();
    for bit in (0..bit_len - 1).rev() {
        let sq_len = 2 * acc_len;
        karatsuba_sq(&mut prod[..sq_len], &acc[..acc_len], &mut k_scratch);
        let u_len = trim_limbs(&prod[..sq_len]);
        if u_len > n || (u_len == n && cmp_same_len(&prod[..n], m) != Ordering::Less) {
            rem_normalized_core(
                &mut prod[tz_limbs..u_len],
                u_len - tz_limbs,
                &m_norm,
                shift,
                recip,
                v_top,
                &mut u_norm,
            );
        }
        acc_len = trim_limbs(&prod[..sq_len.min(n)]);
        acc.fill(0);
        acc[..acc_len].copy_from_slice(&prod[..acc_len]);
        if acc_len == 0 {
            out[..n].fill(0);
            return 0;
        }
        if (exp_val >> bit) & 1 == 1 {
            let mul_len = acc_len + b_len;
            if acc_len == b_len {
                karatsuba_mul(
                    &mut prod[..mul_len],
                    &acc[..acc_len],
                    &base[..b_len],
                    &mut k_scratch,
                );
            } else {
                schoolbook_mul(&mut prod[..mul_len], &acc[..acc_len], &base[..b_len]);
            }
            let u_len = trim_limbs(&prod[..mul_len]);
            if u_len > n || (u_len == n && cmp_same_len(&prod[..n], m) != Ordering::Less) {
                rem_normalized_core(
                    &mut prod[tz_limbs..u_len],
                    u_len - tz_limbs,
                    &m_norm,
                    shift,
                    recip,
                    v_top,
                    &mut u_norm,
                );
            }
            acc_len = trim_limbs(&prod[..mul_len.min(n)]);
            acc.fill(0);
            acc[..acc_len].copy_from_slice(&prod[..acc_len]);
            if acc_len == 0 {
                out[..n].fill(0);
                return 0;
            }
        }
    }
    out[..n].fill(0);
    out[..acc_len].copy_from_slice(&acc[..acc_len]);
    acc_len
}

fn modexp_odd_heap(base: &[u64], exp: &[u8], m: &[u64], out: &mut [u64]) {
    let n = m.len();
    let n_prime_2 = neg_inv_mod_2_128(m[0], m[1]);
    let mut prod = vec![0u64; 2 * n + 1];
    prod[n..2 * n].copy_from_slice(&base[..n]);
    {
        let mut m_norm = vec![0u64; n];
        let mut u_norm = vec![0u64; 2 * n + 1];
        rem_in_place(&mut prod[..2 * n], m, &mut m_norm, &mut u_norm);
    }
    let a_bar = prod[..n].to_vec();
    let total_bits = exp_bit_len(exp);
    let w = sliding_window_width(total_bits, 4);

    let mut table = vec![0u64; (1usize << (w - 1)) * n];
    table[..n].copy_from_slice(&a_bar);
    let mut filled = 0usize;
    let mut a2 = vec![0u64; n];
    let mut k_scratch = vec![0u64; 4 * n + 128];

    let ensure = |idx: usize,
                  filled: &mut usize,
                  a2: &mut [u64],
                  table: &mut [u64],
                  prod: &mut [u64],
                  k_scratch: &mut [u64]| {
        if idx > *filled {
            if *filled == 0 {
                karatsuba_sq(&mut prod[..2 * n], &table[..n], k_scratch);
                prod[2 * n] = 0;
                mont_redc_2(prod, m, n_prime_2, a2);
            }
            for k in (*filled + 1)..=idx {
                let (prev_part, next_part) = table.split_at_mut(k * n);
                karatsuba_mul(
                    &mut prod[..2 * n],
                    &prev_part[(k - 1) * n..k * n],
                    a2,
                    k_scratch,
                );
                prod[2 * n] = 0;
                mont_redc_2(prod, m, n_prime_2, &mut next_part[..n]);
            }
            *filled = idx;
        }
    };

    let mut acc = vec![0u64; n];
    let mut tmp = vec![0u64; n];
    let mut rem = total_bits;
    let len0 = w.min(rem);
    let val0 = read_exp_bits(exp, rem - len0, len0);
    let tz0 = val0.trailing_zeros() as usize;
    let idx0 = (val0 >> tz0) >> 1;
    ensure(
        idx0,
        &mut filled,
        &mut a2,
        &mut table,
        &mut prod,
        &mut k_scratch,
    );
    acc.copy_from_slice(&table[idx0 * n..(idx0 + 1) * n]);
    rem -= len0 - tz0;

    while rem > 0 {
        if exp_bit_at(exp, rem - 1) == 0 {
            karatsuba_sq(&mut prod[..2 * n], &acc, &mut k_scratch);
            prod[2 * n] = 0;
            mont_redc_2(&mut prod, m, n_prime_2, &mut tmp);
            acc.copy_from_slice(&tmp);
            rem -= 1;
        } else {
            let len = w.min(rem);
            let val = read_exp_bits(exp, rem - len, len);
            let tz = val.trailing_zeros() as usize;
            let used = len - tz;
            for _ in 0..used {
                karatsuba_sq(&mut prod[..2 * n], &acc, &mut k_scratch);
                prod[2 * n] = 0;
                mont_redc_2(&mut prod, m, n_prime_2, &mut tmp);
                acc.copy_from_slice(&tmp);
            }
            let idx = (val >> tz) >> 1;
            ensure(
                idx,
                &mut filled,
                &mut a2,
                &mut table,
                &mut prod,
                &mut k_scratch,
            );
            karatsuba_mul(
                &mut prod[..2 * n],
                &acc,
                &table[idx * n..(idx + 1) * n],
                &mut k_scratch,
            );
            prod[2 * n] = 0;
            mont_redc_2(&mut prod, m, n_prime_2, &mut tmp);
            acc.copy_from_slice(&tmp);
            rem -= used;
        }
    }

    prod[..n].copy_from_slice(&acc);
    prod[n..=(2 * n)].fill(0);
    mont_redc_2(&mut prod, m, n_prime_2, out);
}

fn modexp_pow2_heap(base: &[u64], exp: &[u8], k: usize, out: &mut [u64]) {
    let s = k.div_ceil(64);
    let top_bits = k & 63;
    let top_mask = if top_bits == 0 {
        u64::MAX
    } else {
        (1u64 << top_bits) - 1
    };
    let out = &mut out[..s];
    out.fill(0);

    let mut b = vec![0u64; s];
    let copy_len = base.len().min(s);
    b[..copy_len].copy_from_slice(&base[..copy_len]);
    b[s - 1] &= top_mask;

    if k == 1 {
        out[0] = b[0] & 1;
        return;
    }
    if b[0] & 1 == 0 {
        let b_len = trim_limbs(&b);
        if b_len == 0 {
            return;
        }
        let tz_limbs = b[..b_len].iter().take_while(|&&x| x == 0).count();
        let tz_bits = tz_limbs * 64 + b[tz_limbs].trailing_zeros() as usize;
        if exp_ge_usize(exp, k.div_ceil(tz_bits)) {
            return;
        }
    }

    let mut eff_exp_vec = Vec::new();
    let eff_exp: &[u8] = if b[0] & 1 == 1 {
        let keep_bits = if k == 2 { 1 } else { k - 2 };
        let keep_bytes = keep_bits.div_ceil(8);
        if exp.len() >= keep_bytes {
            eff_exp_vec.extend_from_slice(&exp[exp.len() - keep_bytes..]);
            let rem_bits = keep_bits & 7;
            if rem_bits != 0 {
                eff_exp_vec[0] &= (1u8 << rem_bits) - 1;
            }
            strip_leading_zeros(&eff_exp_vec)
        } else {
            exp
        }
    } else {
        exp
    };
    if eff_exp.is_empty() {
        out[0] = 1;
        return;
    }
    if s == 1 {
        out[0] = pow_mod_pow2_u64(b[0], eff_exp, top_mask);
        return;
    }

    let total_bits = exp_bit_len(eff_exp);
    let w = sliding_window_width(total_bits, 4);
    let mut table = vec![0u64; (1usize << (w - 1)) * s];
    table[..s].copy_from_slice(&b);
    let mut filled = 0usize;
    let mut b2 = vec![0u64; s];
    let ensure = |idx: usize, filled: &mut usize, b2: &mut [u64], table: &mut [u64]| {
        if idx > *filled {
            if *filled == 0 {
                low_mul(b2, &table[..s], &table[..s], s);
            }
            for step in (*filled + 1)..=idx {
                let (prev_part, next_part) = table.split_at_mut(step * s);
                low_mul(
                    &mut next_part[..s],
                    &prev_part[(step - 1) * s..step * s],
                    b2,
                    s,
                );
            }
            *filled = idx;
        }
    };

    let mut acc = vec![0u64; s];
    let mut tmp = vec![0u64; s];
    let mut rem = total_bits;
    let len0 = w.min(rem);
    let val0 = read_exp_bits(eff_exp, rem - len0, len0);
    let tz0 = val0.trailing_zeros() as usize;
    let idx0 = (val0 >> tz0) >> 1;
    ensure(idx0, &mut filled, &mut b2, &mut table);
    acc.copy_from_slice(&table[idx0 * s..(idx0 + 1) * s]);
    rem -= len0 - tz0;

    while rem > 0 {
        if exp_bit_at(eff_exp, rem - 1) == 0 {
            low_mul(&mut tmp, &acc, &acc, s);
            acc.copy_from_slice(&tmp);
            rem -= 1;
        } else {
            let len = w.min(rem);
            let val = read_exp_bits(eff_exp, rem - len, len);
            let tz = val.trailing_zeros() as usize;
            let used = len - tz;
            for _ in 0..used {
                low_mul(&mut tmp, &acc, &acc, s);
                acc.copy_from_slice(&tmp);
            }
            let idx = (val >> tz) >> 1;
            ensure(idx, &mut filled, &mut b2, &mut table);
            low_mul(&mut tmp, &acc, &table[idx * s..(idx + 1) * s], s);
            acc.copy_from_slice(&tmp);
            rem -= used;
        }
    }

    acc[s - 1] &= top_mask;
    out.copy_from_slice(&acc);
}

#[cfg(test)]
mod tests;
