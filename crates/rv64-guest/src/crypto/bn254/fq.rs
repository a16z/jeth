//! Canonical BN254 base-field arithmetic on Xbigint slot 4.
//!
//! Operands use 8-byte alignment, which matches the slot 4 `MULMOD`/`INVMOD`
//! port contract and avoids dynamic 32-byte stack realignment.

use core::mem::MaybeUninit;
use revm_precompile::PrecompileHalt;

/// A 256-bit little-endian integer. Field elements satisfy `< Q`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C, align(8))]
pub(super) struct U256(pub(super) [u64; 4]);

pub(super) const ZERO: U256 = U256([0; 4]);
pub(super) const ONE: U256 = U256([1, 0, 0, 0]);
/// The base field prime `q`.
pub(super) const Q: U256 = U256([
    0x3c20_8c16_d87c_fd47,
    0x9781_6a91_6871_ca8d,
    0xb850_45b6_8181_585d,
    0x3064_4e72_e131_a029,
]);
/// The group order `r`.
pub(super) const R: U256 = U256([
    0x43e1_f593_f000_0001,
    0x2833_e848_79b9_7091,
    0xb850_45b6_8181_585d,
    0x3064_4e72_e131_a029,
]);

// Statics rather than consts so slot 4 MULMOD and modular add/sub load a single
// `.rodata` address instead of spilling per-limb literals onto the stack.
static Q_MEM: U256 = Q;
pub(super) static TWO: U256 = U256([2, 0, 0, 0]);
pub(super) static THREE: U256 = U256([3, 0, 0, 0]);
pub(super) static NINE: U256 = U256([9, 0, 0, 0]);
pub(super) static Q_MINUS_1: U256 = U256([
    0x3c20_8c16_d87c_fd46,
    0x9781_6a91_6871_ca8d,
    0xb850_45b6_8181_585d,
    0x3064_4e72_e131_a029,
]);
/// `3/2 mod q`, so doubling slopes `(3/2)·x²/y` avoid a separate factor of 2.
pub(super) static THREE_HALVES: U256 = U256([
    0x9e10_460b_6c3e_7ea5,
    0xcbc0_b548_b438_e546,
    0xdc28_22db_40c0_ac2e,
    0x1832_2739_7098_d014,
]);
/// Primitive cube root of unity mod `q` (`β = 9 + u` Frobenius cube root `c1[2]`).
pub(super) static BETA: U256 = U256([
    0xe4bd_44e5_607c_fd48,
    0xc28f_069f_bb96_6e3d,
    0x5e6d_d9e7_e0ac_ccb0,
    0x3064_4e72_e131_a029,
]);

impl U256 {
    #[inline(always)]
    pub(super) const fn is_zero(&self) -> bool {
        (self.0[0] | self.0[1] | self.0[2] | self.0[3]) == 0
    }
}

#[inline]
pub(super) fn read_words(bytes: &[u8]) -> U256 {
    let chunks = bytes.as_chunks::<8>().0;
    U256([
        u64::from_be_bytes(chunks[3]),
        u64::from_be_bytes(chunks[2]),
        u64::from_be_bytes(chunks[1]),
        u64::from_be_bytes(chunks[0]),
    ])
}

#[inline]
pub(super) fn read_fq(bytes: &[u8]) -> Result<U256, PrecompileHalt> {
    let value = read_words(bytes);
    if !lt(&value, &Q) {
        return Err(PrecompileHalt::Bn254FieldPointNotAMember);
    }
    Ok(value)
}

#[inline]
pub(super) fn write_words(value: &U256, out: &mut [u8]) {
    let chunks = out.as_chunks_mut::<8>().0;
    chunks[0] = value.0[3].to_be_bytes();
    chunks[1] = value.0[2].to_be_bytes();
    chunks[2] = value.0[1].to_be_bytes();
    chunks[3] = value.0[0].to_be_bytes();
}

#[inline(always)]
pub(super) fn lt(a: &U256, b: &U256) -> bool {
    if a.0[3] != b.0[3] {
        return a.0[3] < b.0[3];
    }
    if a.0[2] != b.0[2] {
        return a.0[2] < b.0[2];
    }
    if a.0[1] != b.0[1] {
        return a.0[1] < b.0[1];
    }
    a.0[0] < b.0[0]
}

#[cfg(not(target_arch = "riscv64"))]
#[inline(always)]
pub(super) fn add4(a: &U256, b: &U256) -> U256 {
    let (s0, c0) = a.0[0].overflowing_add(b.0[0]);
    let (s1, c1a) = a.0[1].overflowing_add(b.0[1]);
    let (s1, c1b) = s1.overflowing_add(u64::from(c0));
    let (s2, c2a) = a.0[2].overflowing_add(b.0[2]);
    let (s2, c2b) = s2.overflowing_add(u64::from(c1a | c1b));
    let s3 = a.0[3]
        .wrapping_add(b.0[3])
        .wrapping_add(u64::from(c2a | c2b));
    U256([s0, s1, s2, s3])
}

#[inline(always)]
pub(super) fn sub4(a: &U256, b: &U256) -> (U256, bool) {
    let (d0, b0) = a.0[0].overflowing_sub(b.0[0]);
    let (d1, b1a) = a.0[1].overflowing_sub(b.0[1]);
    let (d1, b1b) = d1.overflowing_sub(u64::from(b0));
    let (d2, b2a) = a.0[2].overflowing_sub(b.0[2]);
    let (d2, b2b) = d2.overflowing_sub(u64::from(b1a | b1b));
    let (d3, b3a) = a.0[3].overflowing_sub(b.0[3]);
    let (d3, b3b) = d3.overflowing_sub(u64::from(b2a | b2b));
    (U256([d0, d1, d2, d3]), b3a | b3b)
}

#[cfg(not(target_arch = "riscv64"))]
#[inline(always)]
fn lt_low3(a: &U256, b: &U256) -> bool {
    if a.0[2] != b.0[2] {
        return a.0[2] < b.0[2];
    }
    if a.0[1] != b.0[1] {
        return a.0[1] < b.0[1];
    }
    a.0[0] < b.0[0]
}

#[cfg(target_arch = "riscv64")]
#[inline(always)]
fn add_q_limbs(a: [u64; 4], b: [u64; 4]) -> [u64; 4] {
    let (mut r0, mut r1, mut r2, mut r3) = (a[0], a[1], a[2], a[3]);
    // SAFETY: reads only immutable static `Q_MEM`, writes no memory, touches no
    // stack, and returns `(a + b) mod q` for `a, b < q` (`2q < 2^255`).
    unsafe {
        core::arch::asm!(
            "add  {r0}, {r0}, {b0}",
            "sltu {c},  {r0}, {b0}",
            "add  {r1}, {r1}, {b1}",
            "sltu {t},  {r1}, {b1}",
            "add  {r1}, {r1}, {c}",
            "sltu {u},  {r1}, {c}",
            "or   {c},  {t},  {u}",
            "add  {r2}, {r2}, {b2}",
            "sltu {t},  {r2}, {b2}",
            "add  {r2}, {r2}, {c}",
            "sltu {u},  {r2}, {c}",
            "or   {c},  {t},  {u}",
            "add  {r3}, {r3}, {b3}",
            "add  {r3}, {r3}, {c}",
            ".option push",
            ".option norelax",
            "1: auipc {q}, %pcrel_hi({q_mem} + 24)",
            "ld   {t}, %pcrel_lo(1b)({q})",
            "bltu {r3}, {t}, 4f",
            "bne  {r3}, {t}, 2f",
            "addi {q}, {q}, %pcrel_lo(1b)",
            "ld   {c}, -8({q})",
            "bltu {r2}, {c}, 4f",
            "bne  {r2}, {c}, 3f",
            "ld   {c}, -16({q})",
            "bltu {r1}, {c}, 4f",
            "bne  {r1}, {c}, 3f",
            "ld   {c}, -24({q})",
            "bltu {r0}, {c}, 4f",
            "j    3f",
            "2: addi {q}, {q}, %pcrel_lo(1b)",
            ".option pop",
            "3:",
            "sub  {r3}, {r3}, {t}",
            "ld   {t}, -24({q})",
            "sltu {c}, {r0}, {t}",
            "sub  {r0}, {r0}, {t}",
            "ld   {t}, -16({q})",
            "sltu {u}, {r1}, {t}",
            "sub  {r1}, {r1}, {t}",
            "sltu {t}, {r1}, {c}",
            "sub  {r1}, {r1}, {c}",
            "or   {c}, {u}, {t}",
            "ld   {t}, -8({q})",
            "sltu {u}, {r2}, {t}",
            "sub  {r2}, {r2}, {t}",
            "sltu {t}, {r2}, {c}",
            "sub  {r2}, {r2}, {c}",
            "or   {c}, {u}, {t}",
            "sub  {r3}, {r3}, {c}",
            "4:",
            r0 = inout(reg) r0,
            r1 = inout(reg) r1,
            r2 = inout(reg) r2,
            r3 = inout(reg) r3,
            b0 = in(reg) b[0],
            b1 = in(reg) b[1],
            b2 = in(reg) b[2],
            b3 = in(reg) b[3],
            c = out(reg) _,
            t = out(reg) _,
            u = out(reg) _,
            q = out(reg) _,
            q_mem = sym Q_MEM,
            options(pure, readonly, nostack),
        );
    }
    [r0, r1, r2, r3]
}

#[cfg(target_arch = "riscv64")]
#[inline(always)]
fn sub_q_limbs(a: [u64; 4], b: [u64; 4]) -> [u64; 4] {
    let (mut r0, mut r1, mut r2, mut r3) = (a[0], a[1], a[2], a[3]);
    // SAFETY: reads only immutable static `Q_MEM`, writes no memory, touches no
    // stack, and returns `(a - b) mod q` for `a, b < q` (`q < 2^254`, so limb 3
    // sign bit is set iff `a < b`).
    unsafe {
        core::arch::asm!(
            "sltu {c},  {r0}, {b0}",
            "sub  {r0}, {r0}, {b0}",
            "sltu {t},  {r1}, {b1}",
            "sub  {r1}, {r1}, {b1}",
            "sltu {u},  {r1}, {c}",
            "sub  {r1}, {r1}, {c}",
            "or   {c},  {t},  {u}",
            "sltu {t},  {r2}, {b2}",
            "sub  {r2}, {r2}, {b2}",
            "sltu {u},  {r2}, {c}",
            "sub  {r2}, {r2}, {c}",
            "or   {c},  {t},  {u}",
            "sub  {r3}, {r3}, {b3}",
            "sub  {r3}, {r3}, {c}",
            "bgez {r3}, 2f",
            ".option push",
            ".option norelax",
            "1: auipc {q}, %pcrel_hi({q_mem})",
            "addi {q}, {q}, %pcrel_lo(1b)",
            ".option pop",
            "ld   {t}, 0({q})",
            "add  {r0}, {r0}, {t}",
            "sltu {c}, {r0}, {t}",
            "ld   {t}, 8({q})",
            "add  {r1}, {r1}, {t}",
            "sltu {u}, {r1}, {t}",
            "add  {r1}, {r1}, {c}",
            "sltu {t}, {r1}, {c}",
            "or   {c}, {u}, {t}",
            "ld   {t}, 16({q})",
            "add  {r2}, {r2}, {t}",
            "sltu {u}, {r2}, {t}",
            "add  {r2}, {r2}, {c}",
            "sltu {t}, {r2}, {c}",
            "or   {c}, {u}, {t}",
            "ld   {t}, 24({q})",
            "add  {r3}, {r3}, {t}",
            "add  {r3}, {r3}, {c}",
            "2:",
            r0 = inout(reg) r0,
            r1 = inout(reg) r1,
            r2 = inout(reg) r2,
            r3 = inout(reg) r3,
            b0 = in(reg) b[0],
            b1 = in(reg) b[1],
            b2 = in(reg) b[2],
            b3 = in(reg) b[3],
            c = out(reg) _,
            t = out(reg) _,
            u = out(reg) _,
            q = out(reg) _,
            q_mem = sym Q_MEM,
            options(pure, readonly, nostack),
        );
    }
    [r0, r1, r2, r3]
}

/// `a − b mod q` for `a, b < q`, written directly into `out`.
#[cfg(target_arch = "riscv64")]
#[inline(never)]
pub(super) fn sub_q_out<'a>(a: &U256, b: &U256, out: &'a mut MaybeUninit<U256>) -> &'a U256 {
    out.write(U256(sub_q_limbs(a.0, b.0)))
}

/// `a − b mod q` for `a, b < q`, written directly into `out`.
#[cfg(not(target_arch = "riscv64"))]
#[inline(never)]
pub(super) fn sub_q_out<'a>(a: &U256, b: &U256, out: &'a mut MaybeUninit<U256>) -> &'a U256 {
    let (difference, borrow) = sub4(a, b);
    let reduced = if borrow {
        add4(&difference, core::hint::black_box(&Q_MEM))
    } else {
        difference
    };
    out.write(reduced)
}

/// `*dst = *lhs − *dst mod q` for `lhs, dst < q`.
#[cfg(target_arch = "riscv64")]
#[inline(never)]
pub(super) fn sub_q_rev_assign(lhs: &U256, dst: &mut U256) {
    dst.0 = sub_q_limbs(lhs.0, dst.0);
}

/// `*dst = *lhs − *dst mod q` for `lhs, dst < q`.
#[cfg(not(target_arch = "riscv64"))]
#[inline(never)]
pub(super) fn sub_q_rev_assign(lhs: &U256, dst: &mut U256) {
    let (difference, borrow) = sub4(lhs, dst);
    *dst = if borrow {
        add4(&difference, core::hint::black_box(&Q_MEM))
    } else {
        difference
    };
}

/// `a + b mod q` for `a, b < q`, written directly into `out`; `2q < 2^255`.
#[cfg(target_arch = "riscv64")]
#[inline(never)]
pub(super) fn add_q_out<'a>(a: &U256, b: &U256, out: &'a mut MaybeUninit<U256>) -> &'a U256 {
    out.write(U256(add_q_limbs(a.0, b.0)))
}

/// `a + b mod q` for `a, b < q`, written directly into `out`; `2q < 2^255`.
#[cfg(not(target_arch = "riscv64"))]
#[inline(never)]
pub(super) fn add_q_out<'a>(a: &U256, b: &U256, out: &'a mut MaybeUninit<U256>) -> &'a U256 {
    let q = core::hint::black_box(&Q_MEM);
    let sum = add4(a, b);
    let reduced = if sum.0[3] < q.0[3] {
        sum
    } else if sum.0[3] > q.0[3] || !lt_low3(&sum, q) {
        sub4(&sum, q).0
    } else {
        sum
    };
    out.write(reduced)
}

/// `a − b mod q` for `a, b < q`.
#[inline(always)]
pub(super) fn sub_q(a: &U256, b: &U256) -> U256 {
    let mut out = MaybeUninit::uninit();
    *sub_q_out(a, b, &mut out)
}

/// `a + b mod q` for `a, b < q`.
#[inline(always)]
pub(super) fn add_q(a: &U256, b: &U256) -> U256 {
    let mut out = MaybeUninit::uninit();
    *add_q_out(a, b, &mut out)
}

/// `2·a mod q` for `a < q` via a 1-row slot 4 `MULMOD`.
#[inline(always)]
pub(super) fn double_q(a: &U256) -> U256 {
    mulmod(a, &TWO)
}

/// `3·a mod q` for `a < q` via a 1-row slot 4 `MULMOD`.
#[inline(always)]
pub(super) fn mul_by_3(a: &U256) -> U256 {
    mulmod(a, &THREE)
}

/// `−a mod q` for `a < q` (including `0`) via a 1-row slot 4 `MULMOD`.
#[inline(always)]
pub(super) fn neg_q(a: &U256) -> U256 {
    mulmod(a, &Q_MINUS_1)
}

#[cfg(target_arch = "riscv64")]
#[inline(always)]
pub(super) fn mulmod_out<'a>(a: &U256, b: &U256, out: &'a mut MaybeUninit<U256>) -> &'a U256 {
    // SAFETY: slot 4 MULMOD reads two live 8-byte-aligned inputs and initializes
    // all four limbs of the aligned output slot.
    unsafe {
        core::arch::asm!(
            ".word 0xc600000b",
            in("a0") a,
            in("a1") b,
            in("a2") out.as_mut_ptr(),
            options(nostack),
        );
        out.assume_init_ref()
    }
}

/// Callers must exclude zero: slot 4 INVMOD halts the trace on a zero divisor.
#[cfg(target_arch = "riscv64")]
#[inline(always)]
pub(super) fn invmod_out<'a>(b: &U256, out: &'a mut MaybeUninit<U256>) -> &'a U256 {
    debug_assert!(!b.is_zero());
    // SAFETY: slot 4 INVMOD reads a nonzero 8-byte-aligned input and initializes
    // all four limbs of the aligned output slot.
    unsafe {
        core::arch::asm!(
            ".word 0xc600100b",
            in("a0") b,
            in("a1") out.as_mut_ptr(),
            options(nostack),
        );
        out.assume_init_ref()
    }
}

#[cfg(not(target_arch = "riscv64"))]
pub(super) fn mulmod_out<'a>(a: &U256, b: &U256, out: &'a mut MaybeUninit<U256>) -> &'a U256 {
    use alloy_primitives::U256 as Wide;
    let q = Wide::from_limbs(Q.0);
    let value = U256(
        *Wide::from_limbs(a.0)
            .mul_mod(Wide::from_limbs(b.0), q)
            .as_limbs(),
    );
    out.write(value)
}

#[cfg(not(target_arch = "riscv64"))]
pub(super) fn invmod_out<'a>(b: &U256, out: &'a mut MaybeUninit<U256>) -> &'a U256 {
    use alloy_primitives::U256 as Wide;
    let q = Wide::from_limbs(Q.0);
    let inverse = Wide::from_limbs(b.0).inv_mod(q).expect("nonzero divisor");
    out.write(U256(*inverse.as_limbs()))
}

#[inline(always)]
pub(super) fn mulmod(a: &U256, b: &U256) -> U256 {
    let mut out = MaybeUninit::uninit();
    *mulmod_out(a, b, &mut out)
}
