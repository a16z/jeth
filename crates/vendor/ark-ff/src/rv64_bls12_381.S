// Hand-written RV64IM assembly for BLS12-381 Fq (381-bit, 6 limbs) and Fq2.
// Targets bare-metal RV64IM (no C, A, Zbb, or F/D extensions).
//
// Modulus p = 0x1a0111ea397fe69a4b1ba7b6434bacd764774b84f38512bf6730d2a0f6b0f6241eabfffeb153ffffb9feffffffffaaab
// INV       = -p^-1 mod 2^64 = 0x89f3fffcfffcfffd
// Because p < 2^381 (top 3 bits of limb 5 are zero), 2p < 2^382 and no-carry
// CIOS works without overflow even for unreduced inputs up to 2p - 1.

.section .rodata.bls12_381_fq, "a"
.p2align 3
.LBLS12_381_FQ_P:
    .quad 0xb9feffffffffaaab
    .quad 0x1eabfffeb153ffff
    .quad 0x6730d2a0f6b0f624
    .quad 0x64774b84f38512bf
    .quad 0x4b1ba7b6434bacd7
    .quad 0x1a0111ea397fe69a
    .quad 0x89f3fffcfffcfffd

.LBLS12_381_FQ_R2:
    .quad 0xf4df1f341c341746
    .quad 0x0a76e6a609d104f1
    .quad 0x8de5476c4c95b6d5
    .quad 0x67eb88a9939d83c0
    .quad 0x9a793e85b519952d
    .quad 0x11988fe592cae3aa

.section .text

// (c_out, r_dst) = x * y
.macro MAC_FIRST r_dst, x, y, c_out
    mul   \r_dst, \x, \y
    mulhu \c_out, \x, \y
.endm

// (c_io, r_dst) = x * y + c_io  (old r_dst is zero)
.macro MAC_ZERO r_dst, x, y, c_io, hi
    mul   \r_dst, \x, \y
    mulhu \hi, \x, \y
    add   \r_dst, \r_dst, \c_io
    sltu  \c_io, \r_dst, \c_io
    add   \c_io, \hi, \c_io
.endm

// (c_out, r_io) = r_io + x * y  (incoming carry is zero)
.macro MAC_NOCARRY r_io, x, y, c_out, lo
    mul   \lo, \x, \y
    mulhu \c_out, \x, \y
    add   \r_io, \r_io, \lo
    sltu  \lo, \r_io, \lo
    add   \c_out, \c_out, \lo
.endm

// (c_io, r_dst) = r_src + x * y + c_io
.macro MAC_CARRY r_dst, r_src, x, y, c_io, lo, hi
    mul   \lo, \x, \y
    mulhu \hi, \x, \y
    add   \lo, \lo, \c_io
    sltu  \c_io, \lo, \c_io
    add   \hi, \hi, \c_io
    add   \r_dst, \r_src, \lo
    sltu  \c_io, \r_dst, \lo
    add   \c_io, \hi, \c_io
.endm

// r[0..5] -= p[0..5] in place (caller guarantees r >= p).
.macro SUB_P_REGS r0, r1, r2, r3, r4, r5, p0, p1, p2, p3, p4, p5, b, tmp
    sltu \b, \r0, \p0
    sub  \r0, \r0, \p0
    sltu \tmp, \r1, \b
    sub  \r1, \r1, \b
    sltu \b, \r1, \p1
    sub  \r1, \r1, \p1
    or   \b, \b, \tmp
    sltu \tmp, \r2, \b
    sub  \r2, \r2, \b
    sltu \b, \r2, \p2
    sub  \r2, \r2, \p2
    or   \b, \b, \tmp
    sltu \tmp, \r3, \b
    sub  \r3, \r3, \b
    sltu \b, \r3, \p3
    sub  \r3, \r3, \p3
    or   \b, \b, \tmp
    sltu \tmp, \r4, \b
    sub  \r4, \r4, \b
    sltu \b, \r4, \p4
    sub  \r4, \r4, \p4
    or   \b, \b, \tmp
    sub  \r5, \r5, \b
    sub  \r5, \r5, \p5
.endm

// If r[0..5] >= p[0..5], subtract p[0..5] in place.
.macro COND_SUB_P_REGS r0, r1, r2, r3, r4, r5, p0, p1, p2, p3, p4, p5, b, tmp, done_lbl
    bltu \r5, \p5, \done_lbl
    bne  \r5, \p5, 9f
    bltu \r4, \p4, \done_lbl
    bne  \r4, \p4, 9f
    bltu \r3, \p3, \done_lbl
    bne  \r3, \p3, 9f
    bltu \r2, \p2, \done_lbl
    bne  \r2, \p2, 9f
    bltu \r1, \p1, \done_lbl
    bne  \r1, \p1, 9f
    bltu \r0, \p0, \done_lbl
9:
    SUB_P_REGS \r0,\r1,\r2,\r3,\r4,\r5, \p0,\p1,\p2,\p3,\p4,\p5, \b, \tmp
\done_lbl:
.endm

// Save / restore s0..s11 at 0(sp)..88(sp).
.macro SAVE_S_REGS
    sd s0,  0(sp)
    sd s1,  8(sp)
    sd s2,  16(sp)
    sd s3,  24(sp)
    sd s4,  32(sp)
    sd s5,  40(sp)
    sd s6,  48(sp)
    sd s7,  56(sp)
    sd s8,  64(sp)
    sd s9,  72(sp)
    sd s10, 80(sp)
    sd s11, 88(sp)
.endm

.macro RESTORE_S_REGS
    ld s0,  0(sp)
    ld s1,  8(sp)
    ld s2,  16(sp)
    ld s3,  24(sp)
    ld s4,  32(sp)
    ld s5,  40(sp)
    ld s6,  48(sp)
    ld s7,  56(sp)
    ld s8,  64(sp)
    ld s9,  72(sp)
    ld s10, 80(sp)
    ld s11, 88(sp)
.endm

// Internal register-ABI helpers (called via `jal t2, ...`, return via `jr t2`).
// jeth_bls12_381_mul6x6:
//   in:  s6..s11 = a[0..5], a0 = &b[0..5]
//   out: s0..s5, a2..a7 = r[0..11] = a * b
//   clobbers: t0, t1, t5, t6
.type jeth_bls12_381_mul6x6, @function
.p2align 2
jeth_bls12_381_mul6x6:
    // i = 0
    ld        t0, 0(a0)
    MAC_FIRST s0, s6,  t0, t1
    MAC_ZERO  s1, s7,  t0, t1, t6
    MAC_ZERO  s2, s8,  t0, t1, t6
    MAC_ZERO  s3, s9,  t0, t1, t6
    MAC_ZERO  s4, s10, t0, t1, t6
    MAC_ZERO  s5, s11, t0, t1, t6
    mv        a2, t1
    // i = 1
    ld          t0, 8(a0)
    MAC_NOCARRY s1, s6,  t0, t1, t5
    MAC_CARRY   s2, s2, s7,  t0, t1, t5, t6
    MAC_CARRY   s3, s3, s8,  t0, t1, t5, t6
    MAC_CARRY   s4, s4, s9,  t0, t1, t5, t6
    MAC_CARRY   s5, s5, s10, t0, t1, t5, t6
    MAC_CARRY   a2, a2, s11, t0, t1, t5, t6
    mv          a3, t1
    // i = 2
    ld          t0, 16(a0)
    MAC_NOCARRY s2, s6,  t0, t1, t5
    MAC_CARRY   s3, s3, s7,  t0, t1, t5, t6
    MAC_CARRY   s4, s4, s8,  t0, t1, t5, t6
    MAC_CARRY   s5, s5, s9,  t0, t1, t5, t6
    MAC_CARRY   a2, a2, s10, t0, t1, t5, t6
    MAC_CARRY   a3, a3, s11, t0, t1, t5, t6
    mv          a4, t1
    // i = 3
    ld          t0, 24(a0)
    MAC_NOCARRY s3, s6,  t0, t1, t5
    MAC_CARRY   s4, s4, s7,  t0, t1, t5, t6
    MAC_CARRY   s5, s5, s8,  t0, t1, t5, t6
    MAC_CARRY   a2, a2, s9,  t0, t1, t5, t6
    MAC_CARRY   a3, a3, s10, t0, t1, t5, t6
    MAC_CARRY   a4, a4, s11, t0, t1, t5, t6
    mv          a5, t1
    // i = 4
    ld          t0, 32(a0)
    MAC_NOCARRY s4, s6,  t0, t1, t5
    MAC_CARRY   s5, s5, s7,  t0, t1, t5, t6
    MAC_CARRY   a2, a2, s8,  t0, t1, t5, t6
    MAC_CARRY   a3, a3, s9,  t0, t1, t5, t6
    MAC_CARRY   a4, a4, s10, t0, t1, t5, t6
    MAC_CARRY   a5, a5, s11, t0, t1, t5, t6
    mv          a6, t1
    // i = 5
    ld          t0, 40(a0)
    MAC_NOCARRY s5, s6,  t0, t1, t5
    MAC_CARRY   a2, a2, s7,  t0, t1, t5, t6
    MAC_CARRY   a3, a3, s8,  t0, t1, t5, t6
    MAC_CARRY   a4, a4, s9,  t0, t1, t5, t6
    MAC_CARRY   a5, a5, s10, t0, t1, t5, t6
    MAC_CARRY   a6, a6, s11, t0, t1, t5, t6
    mv          a7, t1
    jr          t2
.size jeth_bls12_381_mul6x6, . - jeth_bls12_381_mul6x6

// jeth_bls12_381_mul6x6_add:
//   in:  s0..s5, a2..a7 = r[0..11], s6..s11 = a[0..5] (< 2p), a0 = &b[0..5]
//   out: s0..s5, a2..a7 = r[0..11] + a * b  (caller guarantees sum < 2^768)
//   clobbers: t0, t1, t3, t5, t6
.type jeth_bls12_381_mul6x6_add, @function
.p2align 2
jeth_bls12_381_mul6x6_add:
    // i = 0
    ld          t0, 0(a0)
    MAC_NOCARRY s0, s6,  t0, t1, t5
    MAC_CARRY   s1, s1, s7,  t0, t1, t5, t6
    MAC_CARRY   s2, s2, s8,  t0, t1, t5, t6
    MAC_CARRY   s3, s3, s9,  t0, t1, t5, t6
    MAC_CARRY   s4, s4, s10, t0, t1, t5, t6
    MAC_CARRY   s5, s5, s11, t0, t1, t5, t6
    add         a2, a2, t1
    sltu        t3, a2, t1
    // i = 1
    ld          t0, 8(a0)
    MAC_NOCARRY s1, s6,  t0, t1, t5
    MAC_CARRY   s2, s2, s7,  t0, t1, t5, t6
    MAC_CARRY   s3, s3, s8,  t0, t1, t5, t6
    MAC_CARRY   s4, s4, s9,  t0, t1, t5, t6
    MAC_CARRY   s5, s5, s10, t0, t1, t5, t6
    MAC_CARRY   a2, a2, s11, t0, t1, t5, t6
    add         t1, t1, t3
    add         a3, a3, t1
    sltu        t3, a3, t1
    // i = 2
    ld          t0, 16(a0)
    MAC_NOCARRY s2, s6,  t0, t1, t5
    MAC_CARRY   s3, s3, s7,  t0, t1, t5, t6
    MAC_CARRY   s4, s4, s8,  t0, t1, t5, t6
    MAC_CARRY   s5, s5, s9,  t0, t1, t5, t6
    MAC_CARRY   a2, a2, s10, t0, t1, t5, t6
    MAC_CARRY   a3, a3, s11, t0, t1, t5, t6
    add         t1, t1, t3
    add         a4, a4, t1
    sltu        t3, a4, t1
    // i = 3
    ld          t0, 24(a0)
    MAC_NOCARRY s3, s6,  t0, t1, t5
    MAC_CARRY   s4, s4, s7,  t0, t1, t5, t6
    MAC_CARRY   s5, s5, s8,  t0, t1, t5, t6
    MAC_CARRY   a2, a2, s9,  t0, t1, t5, t6
    MAC_CARRY   a3, a3, s10, t0, t1, t5, t6
    MAC_CARRY   a4, a4, s11, t0, t1, t5, t6
    add         t1, t1, t3
    add         a5, a5, t1
    sltu        t3, a5, t1
    // i = 4
    ld          t0, 32(a0)
    MAC_NOCARRY s4, s6,  t0, t1, t5
    MAC_CARRY   s5, s5, s7,  t0, t1, t5, t6
    MAC_CARRY   a2, a2, s8,  t0, t1, t5, t6
    MAC_CARRY   a3, a3, s9,  t0, t1, t5, t6
    MAC_CARRY   a4, a4, s10, t0, t1, t5, t6
    MAC_CARRY   a5, a5, s11, t0, t1, t5, t6
    add         t1, t1, t3
    add         a6, a6, t1
    sltu        t3, a6, t1
    // i = 5
    ld          t0, 40(a0)
    MAC_NOCARRY s5, s6,  t0, t1, t5
    MAC_CARRY   a2, a2, s7,  t0, t1, t5, t6
    MAC_CARRY   a3, a3, s8,  t0, t1, t5, t6
    MAC_CARRY   a4, a4, s9,  t0, t1, t5, t6
    MAC_CARRY   a5, a5, s10, t0, t1, t5, t6
    MAC_CARRY   a6, a6, s11, t0, t1, t5, t6
    add         t1, t1, t3
    add         a7, a7, t1
    jr          t2
.size jeth_bls12_381_mul6x6_add, . - jeth_bls12_381_mul6x6_add

// jeth_bls12_381_mont_red6:
//   in:  s0..s5, a2..a7 = T[0..11] < p * 2^384
//   out: a2..a7 = (T * R^-1) mod p in [0, p)
//   clobbers: s0..s11, t0, t1, t3, t4, t5, t6
.type jeth_bls12_381_mont_red6, @function
.p2align 2
jeth_bls12_381_mont_red6:
    lla t0, .LBLS12_381_FQ_P
    ld  s6,  0(t0)
    ld  s7,  8(t0)
    ld  s8,  16(t0)
    ld  s9,  24(t0)
    ld  s10, 32(t0)
    ld  s11, 40(t0)
    ld  t3,  48(t0)

    // Round 0: eliminate s0
    mul       t0, s0, t3
    mulhu     t4, t0, s6
    snez      t5, s0
    add       t4, t4, t5
    MAC_CARRY s1, s1, t0, s7,  t4, t5, t6
    MAC_CARRY s2, s2, t0, s8,  t4, t5, t6
    MAC_CARRY s3, s3, t0, s9,  t4, t5, t6
    MAC_CARRY s4, s4, t0, s10, t4, t5, t6
    MAC_CARRY s5, s5, t0, s11, t4, t5, t6
    add       a2, a2, t4
    sltu      t1, a2, t4

    // Round 1: eliminate s1 (t4 <= 2^61 + 1, so t4 + t1 cannot overflow)
    mul       t0, s1, t3
    mulhu     t4, t0, s6
    snez      t5, s1
    add       t4, t4, t5
    MAC_CARRY s2, s2, t0, s7,  t4, t5, t6
    MAC_CARRY s3, s3, t0, s8,  t4, t5, t6
    MAC_CARRY s4, s4, t0, s9,  t4, t5, t6
    MAC_CARRY s5, s5, t0, s10, t4, t5, t6
    MAC_CARRY a2, a2, t0, s11, t4, t5, t6
    add       t4, t4, t1
    add       a3, a3, t4
    sltu      t1, a3, t4

    // Round 2: eliminate s2
    mul       t0, s2, t3
    mulhu     t4, t0, s6
    snez      t5, s2
    add       t4, t4, t5
    MAC_CARRY s3, s3, t0, s7,  t4, t5, t6
    MAC_CARRY s4, s4, t0, s8,  t4, t5, t6
    MAC_CARRY s5, s5, t0, s9,  t4, t5, t6
    MAC_CARRY a2, a2, t0, s10, t4, t5, t6
    MAC_CARRY a3, a3, t0, s11, t4, t5, t6
    add       t4, t4, t1
    add       a4, a4, t4
    sltu      t1, a4, t4

    // Round 3: eliminate s3
    mul       t0, s3, t3
    mulhu     t4, t0, s6
    snez      t5, s3
    add       t4, t4, t5
    MAC_CARRY s4, s4, t0, s7,  t4, t5, t6
    MAC_CARRY s5, s5, t0, s8,  t4, t5, t6
    MAC_CARRY a2, a2, t0, s9,  t4, t5, t6
    MAC_CARRY a3, a3, t0, s10, t4, t5, t6
    MAC_CARRY a4, a4, t0, s11, t4, t5, t6
    add       t4, t4, t1
    add       a5, a5, t4
    sltu      t1, a5, t4

    // Round 4: eliminate s4
    mul       t0, s4, t3
    mulhu     t4, t0, s6
    snez      t5, s4
    add       t4, t4, t5
    MAC_CARRY s5, s5, t0, s7,  t4, t5, t6
    MAC_CARRY a2, a2, t0, s8,  t4, t5, t6
    MAC_CARRY a3, a3, t0, s9,  t4, t5, t6
    MAC_CARRY a4, a4, t0, s10, t4, t5, t6
    MAC_CARRY a5, a5, t0, s11, t4, t5, t6
    add       t4, t4, t1
    add       a6, a6, t4
    sltu      t1, a6, t4

    // Round 5: eliminate s5 (final result < 2p < 2^382, no outgoing carry)
    mul       t0, s5, t3
    mulhu     t4, t0, s6
    snez      t5, s5
    add       t4, t4, t5
    MAC_CARRY a2, a2, t0, s7,  t4, t5, t6
    MAC_CARRY a3, a3, t0, s8,  t4, t5, t6
    MAC_CARRY a4, a4, t0, s9,  t4, t5, t6
    MAC_CARRY a5, a5, t0, s10, t4, t5, t6
    MAC_CARRY a6, a6, t0, s11, t4, t5, t6
    add       t4, t4, t1
    add       a7, a7, t4

    COND_SUB_P_REGS a2,a3,a4,a5,a6,a7, s6,s7,s8,s9,s10,s11, t4, t5, .Lmont_red6_done
    jr t2
.size jeth_bls12_381_mont_red6, . - jeth_bls12_381_mont_red6

// void jeth_bls12_381_fq_add(u64 *out, const u64 *a, const u64 *b)  // *out = (*a + *b) mod p
// Supports arbitrary aliasing (out == a, out == b, a == b).
.globl jeth_bls12_381_fq_add
.type  jeth_bls12_381_fq_add, @function
.p2align 2
jeth_bls12_381_fq_add:
    mv   t5, a2

    ld   a2, 0(a1)
    ld   t1, 0(t5)
    add  a2, a2, t1
    sltu t0, a2, t1

    ld   a3, 8(a1)
    ld   t1, 8(t5)
    add  a3, a3, t1
    sltu t4, a3, t1
    add  a3, a3, t0
    sltu t0, a3, t0
    or   t0, t0, t4

    ld   a4, 16(a1)
    ld   t1, 16(t5)
    add  a4, a4, t1
    sltu t4, a4, t1
    add  a4, a4, t0
    sltu t0, a4, t0
    or   t0, t0, t4

    ld   a5, 24(a1)
    ld   t1, 24(t5)
    add  a5, a5, t1
    sltu t4, a5, t1
    add  a5, a5, t0
    sltu t0, a5, t0
    or   t0, t0, t4

    ld   a6, 32(a1)
    ld   t1, 32(t5)
    add  a6, a6, t1
    sltu t4, a6, t1
    add  a6, a6, t0
    sltu t0, a6, t0
    or   t0, t0, t4

    ld   a7, 40(a1)
    ld   t1, 40(t5)
    add  a7, a7, t0
    add  a7, a7, t1

    lla  t2, .LBLS12_381_FQ_P
    ld   t3, 40(t2)
    bltu a7, t3, .Lfq_add_store
    bne  a7, t3, .Lfq_add_sub
    ld   t1, 32(t2)
    bltu a6, t1, .Lfq_add_store
    bne  a6, t1, .Lfq_add_sub
    ld   t1, 24(t2)
    bltu a5, t1, .Lfq_add_store
    bne  a5, t1, .Lfq_add_sub
    ld   t1, 16(t2)
    bltu a4, t1, .Lfq_add_store
    bne  a4, t1, .Lfq_add_sub
    ld   t1, 8(t2)
    bltu a3, t1, .Lfq_add_store
    bne  a3, t1, .Lfq_add_sub
    ld   t1, 0(t2)
    bltu a2, t1, .Lfq_add_store
.Lfq_add_sub:
    ld   t1, 0(t2)
    sltu t0, a2, t1
    sub  a2, a2, t1

    ld   t1, 8(t2)
    sltu t4, a3, t0
    sub  a3, a3, t0
    sltu t0, a3, t1
    sub  a3, a3, t1
    or   t0, t0, t4

    ld   t1, 16(t2)
    sltu t4, a4, t0
    sub  a4, a4, t0
    sltu t0, a4, t1
    sub  a4, a4, t1
    or   t0, t0, t4

    ld   t1, 24(t2)
    sltu t4, a5, t0
    sub  a5, a5, t0
    sltu t0, a5, t1
    sub  a5, a5, t1
    or   t0, t0, t4

    ld   t1, 32(t2)
    sltu t4, a6, t0
    sub  a6, a6, t0
    sltu t0, a6, t1
    sub  a6, a6, t1
    or   t0, t0, t4

    sub  a7, a7, t0
    sub  a7, a7, t3
.Lfq_add_store:
    sd   a2, 0(a0)
    sd   a3, 8(a0)
    sd   a4, 16(a0)
    sd   a5, 24(a0)
    sd   a6, 32(a0)
    sd   a7, 40(a0)
    ret
.size jeth_bls12_381_fq_add, . - jeth_bls12_381_fq_add

// void jeth_bls12_381_fq_sub(u64 *out, const u64 *a, const u64 *b)  // *out = (*a - *b) mod p
// Supports arbitrary aliasing (out == a, out == b, a == b).
.globl jeth_bls12_381_fq_sub
.type  jeth_bls12_381_fq_sub, @function
.p2align 2
jeth_bls12_381_fq_sub:
    mv   t5, a2

    ld   a2, 0(a1)
    ld   t1, 0(t5)
    sltu t0, a2, t1
    sub  a2, a2, t1

    ld   a3, 8(a1)
    ld   t1, 8(t5)
    sltu t4, a3, t0
    sub  a3, a3, t0
    sltu t0, a3, t1
    sub  a3, a3, t1
    or   t0, t0, t4

    ld   a4, 16(a1)
    ld   t1, 16(t5)
    sltu t4, a4, t0
    sub  a4, a4, t0
    sltu t0, a4, t1
    sub  a4, a4, t1
    or   t0, t0, t4

    ld   a5, 24(a1)
    ld   t1, 24(t5)
    sltu t4, a5, t0
    sub  a5, a5, t0
    sltu t0, a5, t1
    sub  a5, a5, t1
    or   t0, t0, t4

    ld   a6, 32(a1)
    ld   t1, 32(t5)
    sltu t4, a6, t0
    sub  a6, a6, t0
    sltu t0, a6, t1
    sub  a6, a6, t1
    or   t0, t0, t4

    // Since a[5], b[5] < 2^61, a[5] - b[5] - borrow < 0 iff bit 63 is set.
    ld   a7, 40(a1)
    ld   t1, 40(t5)
    sub  a7, a7, t0
    sub  a7, a7, t1
    bgez a7, .Lfq_sub_store

    lla  t2, .LBLS12_381_FQ_P
    ld   t1, 0(t2)
    add  a2, a2, t1
    sltu t0, a2, t1

    ld   t1, 8(t2)
    add  a3, a3, t1
    sltu t4, a3, t1
    add  a3, a3, t0
    sltu t0, a3, t0
    or   t0, t0, t4

    ld   t1, 16(t2)
    add  a4, a4, t1
    sltu t4, a4, t1
    add  a4, a4, t0
    sltu t0, a4, t0
    or   t0, t0, t4

    ld   t1, 24(t2)
    add  a5, a5, t1
    sltu t4, a5, t1
    add  a5, a5, t0
    sltu t0, a5, t0
    or   t0, t0, t4

    ld   t1, 32(t2)
    add  a6, a6, t1
    sltu t4, a6, t1
    add  a6, a6, t0
    sltu t0, a6, t0
    or   t0, t0, t4

    ld   t1, 40(t2)
    add  a7, a7, t0
    add  a7, a7, t1
.Lfq_sub_store:
    sd   a2, 0(a0)
    sd   a3, 8(a0)
    sd   a4, 16(a0)
    sd   a5, 24(a0)
    sd   a6, 32(a0)
    sd   a7, 40(a0)
    ret
.size jeth_bls12_381_fq_sub, . - jeth_bls12_381_fq_sub

// void jeth_bls12_381_fq_double(u64 *out, const u64 *a)  // *out = (2 * *a) mod p
// Supports arbitrary aliasing (out == a).
.globl jeth_bls12_381_fq_double
.type  jeth_bls12_381_fq_double, @function
.p2align 2
jeth_bls12_381_fq_double:
    ld   a2, 0(a1)
    ld   a3, 8(a1)
    ld   a4, 16(a1)
    ld   a5, 24(a1)
    ld   a6, 32(a1)
    ld   a7, 40(a1)

    slli a7, a7, 1
    srli t0, a6, 63
    or   a7, a7, t0
    slli a6, a6, 1
    srli t0, a5, 63
    or   a6, a6, t0
    slli a5, a5, 1
    srli t0, a4, 63
    or   a5, a5, t0
    slli a4, a4, 1
    srli t0, a3, 63
    or   a4, a4, t0
    slli a3, a3, 1
    srli t0, a2, 63
    or   a3, a3, t0
    slli a2, a2, 1

    lla  t2, .LBLS12_381_FQ_P
    ld   t3, 40(t2)
    bltu a7, t3, .Lfq_dbl_store
    bne  a7, t3, .Lfq_dbl_sub
    ld   t1, 32(t2)
    bltu a6, t1, .Lfq_dbl_store
    bne  a6, t1, .Lfq_dbl_sub
    ld   t1, 24(t2)
    bltu a5, t1, .Lfq_dbl_store
    bne  a5, t1, .Lfq_dbl_sub
    ld   t1, 16(t2)
    bltu a4, t1, .Lfq_dbl_store
    bne  a4, t1, .Lfq_dbl_sub
    ld   t1, 8(t2)
    bltu a3, t1, .Lfq_dbl_store
    bne  a3, t1, .Lfq_dbl_sub
    ld   t1, 0(t2)
    bltu a2, t1, .Lfq_dbl_store
.Lfq_dbl_sub:
    ld   t1, 0(t2)
    sltu t0, a2, t1
    sub  a2, a2, t1

    ld   t1, 8(t2)
    sltu t4, a3, t0
    sub  a3, a3, t0
    sltu t0, a3, t1
    sub  a3, a3, t1
    or   t0, t0, t4

    ld   t1, 16(t2)
    sltu t4, a4, t0
    sub  a4, a4, t0
    sltu t0, a4, t1
    sub  a4, a4, t1
    or   t0, t0, t4

    ld   t1, 24(t2)
    sltu t4, a5, t0
    sub  a5, a5, t0
    sltu t0, a5, t1
    sub  a5, a5, t1
    or   t0, t0, t4

    ld   t1, 32(t2)
    sltu t4, a6, t0
    sub  a6, a6, t0
    sltu t0, a6, t1
    sub  a6, a6, t1
    or   t0, t0, t4

    sub  a7, a7, t0
    sub  a7, a7, t3
.Lfq_dbl_store:
    sd   a2, 0(a0)
    sd   a3, 8(a0)
    sd   a4, 16(a0)
    sd   a5, 24(a0)
    sd   a6, 32(a0)
    sd   a7, 40(a0)
    ret
.size jeth_bls12_381_fq_double, . - jeth_bls12_381_fq_double

// void jeth_bls12_381_fq_neg(u64 *out, const u64 *a)  // *out = (-*a) mod p
// Supports arbitrary aliasing (out == a); always writes all 6 limbs of out.
.globl jeth_bls12_381_fq_neg
.type  jeth_bls12_381_fq_neg, @function
.p2align 2
jeth_bls12_381_fq_neg:
    ld   a2, 0(a1)
    ld   a3, 8(a1)
    ld   a4, 16(a1)
    ld   a5, 24(a1)
    ld   a6, 32(a1)
    ld   a7, 40(a1)
    or   t0, a2, a3
    or   t1, a4, a5
    or   t0, t0, t1
    or   t1, a6, a7
    or   t0, t0, t1
    beqz t0, .Lfq_neg_store

    lla  t2, .LBLS12_381_FQ_P
    ld   t1, 0(t2)
    sltu t0, t1, a2
    sub  a2, t1, a2

    ld   t1, 8(t2)
    sltu t4, t1, t0
    sub  t1, t1, t0
    sltu t0, t1, a3
    sub  a3, t1, a3
    or   t0, t0, t4

    ld   t1, 16(t2)
    sltu t4, t1, t0
    sub  t1, t1, t0
    sltu t0, t1, a4
    sub  a4, t1, a4
    or   t0, t0, t4

    ld   t1, 24(t2)
    sltu t4, t1, t0
    sub  t1, t1, t0
    sltu t0, t1, a5
    sub  a5, t1, a5
    or   t0, t0, t4

    ld   t1, 32(t2)
    sltu t4, t1, t0
    sub  t1, t1, t0
    sltu t0, t1, a6
    sub  a6, t1, a6
    or   t0, t0, t4

    ld   t1, 40(t2)
    sub  t1, t1, t0
    sub  a7, t1, a7

.Lfq_neg_store:
    sd   a2, 0(a0)
    sd   a3, 8(a0)
    sd   a4, 16(a0)
    sd   a5, 24(a0)
    sd   a6, 32(a0)
    sd   a7, 40(a0)
    ret
.size jeth_bls12_381_fq_neg, . - jeth_bls12_381_fq_neg

// void jeth_bls12_381_fq_mul(u64 *out, const u64 *a, const u64 *b)
// Zero-spill 6-limb no-carry CIOS Montgomery multiplication.
// Works for arbitrary aliasing (out == a, out == b, a == b) and inputs < 2p.
.globl jeth_bls12_381_fq_mul
.type  jeth_bls12_381_fq_mul, @function
.p2align 2
jeth_bls12_381_fq_mul:
    addi sp, sp, -96
    SAVE_S_REGS

    // Load a[0..5] into s6..s11
    ld   s6,  0(a1)
    ld   s7,  8(a1)
    ld   s8,  16(a1)
    ld   s9,  24(a1)
    ld   s10, 32(a1)
    ld   s11, 40(a1)

    // Load p[0..5] into a3..a7, t0 and INV into a1
    lla  t5, .LBLS12_381_FQ_P
    ld   a3, 0(t5)
    ld   a4, 8(t5)
    ld   a5, 16(t5)
    ld   a6, 24(t5)
    ld   a7, 32(t5)
    ld   t0, 40(t5)
    ld   a1, 48(t5)

    // Round 0 (r[0..5] start at 0)
    ld        t1, 0(a2)
    MAC_FIRST s0, s6,  t1, t3
    MAC_ZERO  s1, s7,  t1, t3, t6
    MAC_ZERO  s2, s8,  t1, t3, t6
    MAC_ZERO  s3, s9,  t1, t3, t6
    MAC_ZERO  s4, s10, t1, t3, t6
    MAC_ZERO  s5, s11, t1, t3, t6
    mul       t2, s0, a1
    mulhu     t4, t2, a3
    snez      t5, s0
    add       t4, t4, t5
    MAC_CARRY s0, s1, t2, a4, t4, t5, t6
    MAC_CARRY s1, s2, t2, a5, t4, t5, t6
    MAC_CARRY s2, s3, t2, a6, t4, t5, t6
    MAC_CARRY s3, s4, t2, a7, t4, t5, t6
    MAC_CARRY s4, s5, t2, t0, t4, t5, t6
    add       s5, t3, t4

    // Rounds 1..5
.macro CIOS_ROUND offset
    ld          t1, \offset(a2)
    MAC_NOCARRY s0, s6, t1, t3, t5
    mul         t2, s0, a1
    mulhu       t4, t2, a3
    snez        t5, s0
    add         t4, t4, t5
    MAC_CARRY   s1, s1, s7,  t1, t3, t5, t6
    MAC_CARRY   s0, s1, t2,  a4, t4, t5, t6
    MAC_CARRY   s2, s2, s8,  t1, t3, t5, t6
    MAC_CARRY   s1, s2, t2,  a5, t4, t5, t6
    MAC_CARRY   s3, s3, s9,  t1, t3, t5, t6
    MAC_CARRY   s2, s3, t2,  a6, t4, t5, t6
    MAC_CARRY   s4, s4, s10, t1, t3, t5, t6
    MAC_CARRY   s3, s4, t2,  a7, t4, t5, t6
    MAC_CARRY   s5, s5, s11, t1, t3, t5, t6
    MAC_CARRY   s4, s5, t2,  t0, t4, t5, t6
    add         s5, t3, t4
.endm
    CIOS_ROUND 8
    CIOS_ROUND 16
    CIOS_ROUND 24
    CIOS_ROUND 32
    CIOS_ROUND 40

    COND_SUB_P_REGS s0,s1,s2,s3,s4,s5, a3,a4,a5,a6,a7,t0, t3, t4, .Lfq_mul_store
    sd   s0, 0(a0)
    sd   s1, 8(a0)
    sd   s2, 16(a0)
    sd   s3, 24(a0)
    sd   s4, 32(a0)
    sd   s5, 40(a0)

    RESTORE_S_REGS
    addi sp, sp, 96
    ret
.size jeth_bls12_381_fq_mul, . - jeth_bls12_381_fq_mul

// void jeth_bls12_381_fq_square(u64 *out, const u64 *a)  // *out = (*a)^2 * R^-1 mod p
// Zero-spill symmetric 21-product squaring + shared .Lmont_red6; supports out == a.
.globl jeth_bls12_381_fq_square
.type  jeth_bls12_381_fq_square, @function
.p2align 2
jeth_bls12_381_fq_square:
    addi sp, sp, -96
    SAVE_S_REGS

    ld s6,  0(a1)
    ld s7,  8(a1)
    ld s8,  16(a1)
    ld s9,  24(a1)
    ld s10, 32(a1)
    ld s11, 40(a1)

    // Off-diagonal upper triangle into s1..s5, a2..a6 (s0 = 0, a7 = top shift bit)
    // i = 0, j = 1..5
    MAC_FIRST s1, s6, s7,  t1
    MAC_ZERO  s2, s6, s8,  t1, t6
    MAC_ZERO  s3, s6, s9,  t1, t6
    MAC_ZERO  s4, s6, s10, t1, t6
    MAC_ZERO  s5, s6, s11, t1, t6
    mv        a2, t1

    // i = 1, j = 2..5
    MAC_NOCARRY s3, s7, s8,  t1, t5
    MAC_CARRY   s4, s4, s7, s9,  t1, t5, t6
    MAC_CARRY   s5, s5, s7, s10, t1, t5, t6
    MAC_CARRY   a2, a2, s7, s11, t1, t5, t6
    mv          a3, t1

    // i = 2, j = 3..5
    MAC_NOCARRY s5, s8, s9,  t1, t5
    MAC_CARRY   a2, a2, s8, s10, t1, t5, t6
    MAC_CARRY   a3, a3, s8, s11, t1, t5, t6
    mv          a4, t1

    // i = 3, j = 4..5
    MAC_NOCARRY a3, s9, s10, t1, t5
    MAC_CARRY   a4, a4, s9, s11, t1, t5, t6
    mv          a5, t1

    // i = 4, j = 5
    MAC_NOCARRY a5, s10, s11, t1, t5
    mv          a6, t1

    // Double off-diagonal r[1..10] into r[1..11]
    srli a7, a6, 63
    slli a6, a6, 1
    srli t5, a5, 63
    or   a6, a6, t5
    slli a5, a5, 1
    srli t5, a4, 63
    or   a5, a5, t5
    slli a4, a4, 1
    srli t5, a3, 63
    or   a4, a4, t5
    slli a3, a3, 1
    srli t5, a2, 63
    or   a3, a3, t5
    slli a2, a2, 1
    srli t5, s5, 63
    or   a2, a2, t5
    slli s5, s5, 1
    srli t5, s4, 63
    or   s5, s5, t5
    slli s4, s4, 1
    srli t5, s3, 63
    or   s4, s4, t5
    slli s3, s3, 1
    srli t5, s2, 63
    or   s3, s3, t5
    slli s2, s2, 1
    srli t5, s1, 63
    or   s2, s2, t5
    slli s1, s1, 1

    // Add diagonal squares a[i]^2
    // i = 0 (r0 was 0)
    mul   s0, s6, s6
    mulhu t5, s6, s6
    add   s1, s1, t5
    sltu  a1, s1, t5

.macro DIAG_SQ r_lo, r_hi, ai
    mul   t5, \ai, \ai
    mulhu t6, \ai, \ai
    add   t5, t5, a1
    sltu  a1, t5, a1
    add   t6, t6, a1
    add   \r_lo, \r_lo, t5
    sltu  a1, \r_lo, t5
    add   t6, t6, a1
    add   \r_hi, \r_hi, t6
    sltu  a1, \r_hi, t6
.endm
    DIAG_SQ s2, s3, s7
    DIAG_SQ s4, s5, s8
    DIAG_SQ a2, a3, s9
    DIAG_SQ a4, a5, s10

    // i = 5 (a5 < 2^61 so a7 cannot overflow)
    mul   t5, s11, s11
    mulhu t6, s11, s11
    add   t5, t5, a1
    sltu  a1, t5, a1
    add   t6, t6, a1
    add   a6, a6, t5
    sltu  a1, a6, t5
    add   t6, t6, a1
    add   a7, a7, t6

    // Montgomery-reduce r[0..11] -> a2..a7 (preserves a0!)
    jal   t2, jeth_bls12_381_mont_red6

    sd    a2, 0(a0)
    sd    a3, 8(a0)
    sd    a4, 16(a0)
    sd    a5, 24(a0)
    sd    a6, 32(a0)
    sd    a7, 40(a0)

    RESTORE_S_REGS
    addi  sp, sp, 96
    ret
.size jeth_bls12_381_fq_square, . - jeth_bls12_381_fq_square

// void jeth_bls12_381_fq_from_mont(u64 *out, const u64 *a)
// Montgomery reduction of a 6-limb element: out = a * R^-1 mod p.
.globl jeth_bls12_381_fq_from_mont
.type  jeth_bls12_381_fq_from_mont, @function
.p2align 2
jeth_bls12_381_fq_from_mont:
    addi sp, sp, -96
    SAVE_S_REGS

    ld   s0, 0(a1)
    ld   s1, 8(a1)
    ld   s2, 16(a1)
    ld   s3, 24(a1)
    ld   s4, 32(a1)
    ld   s5, 40(a1)
    mv   a2, zero
    mv   a3, zero
    mv   a4, zero
    mv   a5, zero
    mv   a6, zero
    mv   a7, zero

    jal  t2, jeth_bls12_381_mont_red6

    sd   a2, 0(a0)
    sd   a3, 8(a0)
    sd   a4, 16(a0)
    sd   a5, 24(a0)
    sd   a6, 32(a0)
    sd   a7, 40(a0)

    RESTORE_S_REGS
    addi sp, sp, 96
    ret
.size jeth_bls12_381_fq_from_mont, . - jeth_bls12_381_fq_from_mont

// void jeth_bls12_381_fq_sop2(u64 *out, const u64 *a_pair, const u64 *b_pair)
// out = (a[0]*b[0] + a[1]*b[1]) * R^-1 mod p.
.globl jeth_bls12_381_fq_sop2
.type  jeth_bls12_381_fq_sop2, @function
.p2align 2
jeth_bls12_381_fq_sop2:
    addi sp, sp, -128
    SAVE_S_REGS
    sd   a0, 96(sp)
    sd   a1, 104(sp)
    sd   a2, 112(sp)

    // Pass 1: r[0..11] = a0 * b0
    ld   s6,  0(a1)
    ld   s7,  8(a1)
    ld   s8,  16(a1)
    ld   s9,  24(a1)
    ld   s10, 32(a1)
    ld   s11, 40(a1)
    mv   a0,  a2
    jal  t2, jeth_bls12_381_mul6x6

    // Pass 2: r[0..11] += a1 * b1
    ld   t0,  104(sp)
    ld   s6,  48(t0)
    ld   s7,  56(t0)
    ld   s8,  64(t0)
    ld   s9,  72(t0)
    ld   s10, 80(t0)
    ld   s11, 88(t0)
    ld   a0,  112(sp)
    addi a0,  a0, 48
    jal  t2, jeth_bls12_381_mul6x6_add

    // Pass 3: Mont-reduce r[0..11] -> a2..a7
    jal  t2, jeth_bls12_381_mont_red6

    ld   a0, 96(sp)
    sd   a2, 0(a0)
    sd   a3, 8(a0)
    sd   a4, 16(a0)
    sd   a5, 24(a0)
    sd   a6, 32(a0)
    sd   a7, 40(a0)

    RESTORE_S_REGS
    addi sp, sp, 128
    ret
.size jeth_bls12_381_fq_sop2, . - jeth_bls12_381_fq_sop2

// void jeth_bls12_381_fq2_mul(u64 *out, const u64 *a, const u64 *b)
// Fused 3-mul Karatsuba over Fq[u]/(u^2 + 1) with lazy 12-limb reduction:
//   P0 = a0*b0, P1 = a1*b1, P2 = (a0+a1)*(b0+b1)  (a0+a1, b0+b1 < 2p fit in 6 limbs)
//   out.c0 = MontRed(P0 - P1 (+ p*2^384 if < 0))
//   out.c1 = MontRed(P2 - (P0 + P1))
// Handles arbitrary aliasing (out == a, out == b, a == b).
.globl jeth_bls12_381_fq2_mul
.type  jeth_bls12_381_fq2_mul, @function
.p2align 2
jeth_bls12_381_fq2_mul:
    addi sp, sp, -320
    SAVE_S_REGS
    sd   a0, 288(sp)
    sd   a1, 296(sp)
    sd   a2, 304(sp)

    // Load a0 into s6..s11 and compute s_a = a0 + a1 (< 2p) into 192(sp)
    ld   s6,  0(a1)
    ld   t1,  48(a1)
    add  t3,  s6, t1
    sltu t0,  t3, t1
    sd   t3,  192(sp)

    ld   s7,  8(a1)
    ld   t1,  56(a1)
    add  t3,  s7, t1
    sltu t4,  t3, t1
    add  t3,  t3, t0
    sltu t0,  t3, t0
    or   t0,  t0, t4
    sd   t3,  200(sp)

    ld   s8,  16(a1)
    ld   t1,  64(a1)
    add  t3,  s8, t1
    sltu t4,  t3, t1
    add  t3,  t3, t0
    sltu t0,  t3, t0
    or   t0,  t0, t4
    sd   t3,  208(sp)

    ld   s9,  24(a1)
    ld   t1,  72(a1)
    add  t3,  s9, t1
    sltu t4,  t3, t1
    add  t3,  t3, t0
    sltu t0,  t3, t0
    or   t0,  t0, t4
    sd   t3,  216(sp)

    ld   s10, 32(a1)
    ld   t1,  80(a1)
    add  t3,  s10, t1
    sltu t4,  t3, t1
    add  t3,  t3, t0
    sltu t0,  t3, t0
    or   t0,  t0, t4
    sd   t3,  224(sp)

    ld   s11, 40(a1)
    ld   t1,  88(a1)
    add  t3,  s11, t0
    add  t3,  t3, t1
    sd   t3,  232(sp)

    // Compute s_b = b0 + b1 (< 2p) into 240(sp)
    ld   t5,  0(a2)
    ld   t1,  48(a2)
    add  t3,  t5, t1
    sltu t0,  t3, t1
    sd   t3,  240(sp)

    ld   t5,  8(a2)
    ld   t1,  56(a2)
    add  t3,  t5, t1
    sltu t4,  t3, t1
    add  t3,  t3, t0
    sltu t0,  t3, t0
    or   t0,  t0, t4
    sd   t3,  248(sp)

    ld   t5,  16(a2)
    ld   t1,  64(a2)
    add  t3,  t5, t1
    sltu t4,  t3, t1
    add  t3,  t3, t0
    sltu t0,  t3, t0
    or   t0,  t0, t4
    sd   t3,  256(sp)

    ld   t5,  24(a2)
    ld   t1,  72(a2)
    add  t3,  t5, t1
    sltu t4,  t3, t1
    add  t3,  t3, t0
    sltu t0,  t3, t0
    or   t0,  t0, t4
    sd   t3,  264(sp)

    ld   t5,  32(a2)
    ld   t1,  80(a2)
    add  t3,  t5, t1
    sltu t4,  t3, t1
    add  t3,  t3, t0
    sltu t0,  t3, t0
    or   t0,  t0, t4
    sd   t3,  272(sp)

    ld   t5,  40(a2)
    ld   t1,  88(a2)
    add  t3,  t5, t0
    add  t3,  t3, t1
    sd   t3,  280(sp)

    // P0 = a0 * b0 (s6..s11 already holds a0) -> store P0[0..11] at 96(sp)
    mv   a0, a2
    jal  t2, jeth_bls12_381_mul6x6
    sd   s0, 96(sp)
    sd   s1, 104(sp)
    sd   s2, 112(sp)
    sd   s3, 120(sp)
    sd   s4, 128(sp)
    sd   s5, 136(sp)
    sd   a2, 144(sp)
    sd   a3, 152(sp)
    sd   a4, 160(sp)
    sd   a5, 168(sp)
    sd   a6, 176(sp)
    sd   a7, 184(sp)

    // P1 = a1 * b1 -> s0..s5, a2..a7
    ld   t0,  296(sp)
    ld   s6,  48(t0)
    ld   s7,  56(t0)
    ld   s8,  64(t0)
    ld   s9,  72(t0)
    ld   s10, 80(t0)
    ld   s11, 88(t0)
    ld   a0,  304(sp)
    addi a0,  a0, 48
    jal  t2, jeth_bls12_381_mul6x6

    // Single pass over P0 at 96(sp) and P1 in s0..s5, a2..a7:
    //   96(sp) <- S = P0 + P1
    //   regs   <- C0 = P0 - P1  (t0 = add carry, t1 = sub borrow)
    ld   t3, 96(sp)
    add  t4, t3, s0
    sltu t0, t4, s0
    sd   t4, 96(sp)
    sltu t1, t3, s0
    sub  s0, t3, s0

.macro FQ2_SUM_DIFF reg, off
    ld   t3, \off(sp)
    // S_i = p0_i + p1_i + carry
    add  t4, t3, \reg
    sltu t5, t4, \reg
    add  t4, t4, t0
    sltu t0, t4, t0
    or   t0, t0, t5
    sd   t4, \off(sp)
    // C0_i = p0_i - p1_i - borrow
    sltu t5, t3, t1
    sub  t4, t3, t1
    sltu t1, t4, \reg
    sub  \reg, t4, \reg
    or   t1, t1, t5
.endm
    FQ2_SUM_DIFF s1, 104
    FQ2_SUM_DIFF s2, 112
    FQ2_SUM_DIFF s3, 120
    FQ2_SUM_DIFF s4, 128
    FQ2_SUM_DIFF s5, 136
    FQ2_SUM_DIFF a2, 144
    FQ2_SUM_DIFF a3, 152
    FQ2_SUM_DIFF a4, 160
    FQ2_SUM_DIFF a5, 168
    FQ2_SUM_DIFF a6, 176

    // Limb 11 (P0 + P1 < 2^763, no add carry; P0 - P1 < 0 iff a7 < 0 signed)
    ld   t3, 184(sp)
    add  t4, t3, a7
    add  t4, t4, t0
    sd   t4, 184(sp)
    sub  t4, t3, t1
    sub  a7, t4, a7
    bgez a7, .Lfq2_c0_red

    // C0 < 0: add p * 2^384 (add p[0..5] to upper limbs a2..a7 mod 2^384)
    lla  t2, .LBLS12_381_FQ_P
    ld   t1, 0(t2)
    add  a2, a2, t1
    sltu t0, a2, t1

    ld   t1, 8(t2)
    add  a3, a3, t1
    sltu t4, a3, t1
    add  a3, a3, t0
    sltu t0, a3, t0
    or   t0, t0, t4

    ld   t1, 16(t2)
    add  a4, a4, t1
    sltu t4, a4, t1
    add  a4, a4, t0
    sltu t0, a4, t0
    or   t0, t0, t4

    ld   t1, 24(t2)
    add  a5, a5, t1
    sltu t4, a5, t1
    add  a5, a5, t0
    sltu t0, a5, t0
    or   t0, t0, t4

    ld   t1, 32(t2)
    add  a6, a6, t1
    sltu t4, a6, t1
    add  a6, a6, t0
    sltu t0, a6, t0
    or   t0, t0, t4

    ld   t1, 40(t2)
    add  a7, a7, t0
    add  a7, a7, t1

.Lfq2_c0_red:
    // Mont-reduce C0 -> out.c0
    jal  t2, jeth_bls12_381_mont_red6
    ld   t0, 288(sp)
    sd   a2, 0(t0)
    sd   a3, 8(t0)
    sd   a4, 16(t0)
    sd   a5, 24(t0)
    sd   a6, 32(t0)
    sd   a7, 40(t0)

    // P2 = s_a * s_b -> s0..s5, a2..a7
    ld   s6,  192(sp)
    ld   s7,  200(sp)
    ld   s8,  208(sp)
    ld   s9,  216(sp)
    ld   s10, 224(sp)
    ld   s11, 232(sp)
    addi a0,  sp, 240
    jal  t2, jeth_bls12_381_mul6x6

    // C1 = P2 - S (>= 0 always, since P2 - S = a0*b1 + a1*b0)
    ld   t3, 96(sp)
    sltu t1, s0, t3
    sub  s0, s0, t3

.macro SUB12_LIMB reg, off
    ld   t3, \off(sp)
    sltu t4, \reg, t1
    sub  \reg, \reg, t1
    sltu t1, \reg, t3
    sub  \reg, \reg, t3
    or   t1, t1, t4
.endm
    SUB12_LIMB s1, 104
    SUB12_LIMB s2, 112
    SUB12_LIMB s3, 120
    SUB12_LIMB s4, 128
    SUB12_LIMB s5, 136
    SUB12_LIMB a2, 144
    SUB12_LIMB a3, 152
    SUB12_LIMB a4, 160
    SUB12_LIMB a5, 168
    SUB12_LIMB a6, 176
    ld   t3, 184(sp)
    sub  a7, a7, t1
    sub  a7, a7, t3

    // Mont-reduce C1 -> out.c1
    jal  t2, jeth_bls12_381_mont_red6
    ld   t0, 288(sp)
    sd   a2, 48(t0)
    sd   a3, 56(t0)
    sd   a4, 64(t0)
    sd   a5, 72(t0)
    sd   a6, 80(t0)
    sd   a7, 88(t0)

    RESTORE_S_REGS
    addi sp, sp, 320
    ret
.size jeth_bls12_381_fq2_mul, . - jeth_bls12_381_fq2_mul

// Internal CIOS core for fq2_square:
//   in:  s6..s11 = a[0..5] (< 2p), a2 = &b[0..5] (< 2p),
//        a3..a7, t0 = p[0..5], a1 = INV
//   out: s0..s5 = (a * b * R^-1) mod p in [0, p)
//   preserves: a0, a1, a3..a7, t0, s6..s11, sp
.type jeth_bls12_381_cios6, @function
.p2align 2
jeth_bls12_381_cios6:
    ld        t1, 0(a2)
    MAC_FIRST s0, s6,  t1, t3
    MAC_ZERO  s1, s7,  t1, t3, t6
    MAC_ZERO  s2, s8,  t1, t3, t6
    MAC_ZERO  s3, s9,  t1, t3, t6
    MAC_ZERO  s4, s10, t1, t3, t6
    MAC_ZERO  s5, s11, t1, t3, t6
    mul       t2, s0, a1
    mulhu     t4, t2, a3
    snez      t5, s0
    add       t4, t4, t5
    MAC_CARRY s0, s1, t2, a4, t4, t5, t6
    MAC_CARRY s1, s2, t2, a5, t4, t5, t6
    MAC_CARRY s2, s3, t2, a6, t4, t5, t6
    MAC_CARRY s3, s4, t2, a7, t4, t5, t6
    MAC_CARRY s4, s5, t2, t0, t4, t5, t6
    add       s5, t3, t4

    CIOS_ROUND 8
    CIOS_ROUND 16
    CIOS_ROUND 24
    CIOS_ROUND 32
    CIOS_ROUND 40

    COND_SUB_P_REGS s0,s1,s2,s3,s4,s5, a3,a4,a5,a6,a7,t0, t3, t4, .Lcios6_done
    ret
.size jeth_bls12_381_cios6, . - jeth_bls12_381_cios6

// void jeth_bls12_381_fq2_square(u64 *out, const u64 *a)
// Squaring over Fq[u]/(u^2 + 1) with single s-reg save and single p/INV load; supports out == a:
//   c1' = c0 * (2 * c1)
//   c0' = (c0 + c1) * (c0 - c1)
.globl jeth_bls12_381_fq2_square
.type  jeth_bls12_381_fq2_square, @function
.p2align 2
jeth_bls12_381_fq2_square:
    addi sp, sp, -256
    SAVE_S_REGS
    sd   ra, 240(sp)

    // Load c0 into s6..s11 (reused directly for c1' = c0 * two_c1).
    ld   s6,  0(a1)
    ld   s7,  8(a1)
    ld   s8,  16(a1)
    ld   s9,  24(a1)
    ld   s10, 32(a1)
    ld   s11, 40(a1)

    // Single pass over c1:
    //   96(sp)..136(sp)  <- s = c0 + c1 (< 2p)
    //   a2..a7           <- d = c0 - c1
    //   192(sp)..232(sp) <- two_c1 = 2 * c1 (< 2p)
    ld   t1, 48(a1)
    slli t3, t1, 1
    srli t5, t1, 63
    sd   t3, 192(sp)
    add  t3, s6, t1
    sltu t0, t3, t1
    sd   t3, 96(sp)
    sltu t2, s6, t1
    sub  a2, s6, t1

.macro FQ2_SQ_STEP c0_reg, d_reg, c1_off, s_off, two_off
    ld   t1, \c1_off(a1)
    slli t3, t1, 1
    or   t3, t3, t5
    srli t5, t1, 63
    sd   t3, \two_off(sp)
    add  t3, \c0_reg, t1
    sltu t4, t3, t1
    add  t3, t3, t0
    sltu t0, t3, t0
    or   t0, t0, t4
    sd   t3, \s_off(sp)
    sltu t4, \c0_reg, t2
    sub  \d_reg, \c0_reg, t2
    sltu t2, \d_reg, t1
    sub  \d_reg, \d_reg, t1
    or   t2, t2, t4
.endm
    FQ2_SQ_STEP s7,  a3, 56, 104, 200
    FQ2_SQ_STEP s8,  a4, 64, 112, 208
    FQ2_SQ_STEP s9,  a5, 72, 120, 216
    FQ2_SQ_STEP s10, a6, 80, 128, 224

    ld   t1, 88(a1)
    slli t3, t1, 1
    or   t3, t3, t5
    sd   t3, 232(sp)
    add  t3, s11, t0
    add  t3, t3, t1
    sd   t3, 136(sp)
    sub  a7, s11, t2
    sub  a7, a7, t1
    bgez a7, .Lfq2_sq_d_store

    lla  t2, .LBLS12_381_FQ_P
    ld   t1, 0(t2)
    add  a2, a2, t1
    sltu t0, a2, t1
    ld   t1, 8(t2)
    add  a3, a3, t1
    sltu t4, a3, t1
    add  a3, a3, t0
    sltu t0, a3, t0
    or   t0, t0, t4
    ld   t1, 16(t2)
    add  a4, a4, t1
    sltu t4, a4, t1
    add  a4, a4, t0
    sltu t0, a4, t0
    or   t0, t0, t4
    ld   t1, 24(t2)
    add  a5, a5, t1
    sltu t4, a5, t1
    add  a5, a5, t0
    sltu t0, a5, t0
    or   t0, t0, t4
    ld   t1, 32(t2)
    add  a6, a6, t1
    sltu t4, a6, t1
    add  a6, a6, t0
    sltu t0, a6, t0
    or   t0, t0, t4
    ld   t1, 40(t2)
    add  a7, a7, t0
    add  a7, a7, t1
.Lfq2_sq_d_store:
    sd   a2, 144(sp)
    sd   a3, 152(sp)
    sd   a4, 160(sp)
    sd   a5, 168(sp)
    sd   a6, 176(sp)
    sd   a7, 184(sp)

    // Load p[0..5] into a3..a7, t0 and INV into a1 once for both multiplies.
    lla  t5, .LBLS12_381_FQ_P
    ld   a3, 0(t5)
    ld   a4, 8(t5)
    ld   a5, 16(t5)
    ld   a6, 24(t5)
    ld   a7, 32(t5)
    ld   t0, 40(t5)
    ld   a1, 48(t5)

    // out->c1 = c0 * two_c1 (s6..s11 already holds c0; a0 preserved by cios6).
    addi a2, sp, 192
    jal  ra, jeth_bls12_381_cios6
    sd   s0, 48(a0)
    sd   s1, 56(a0)
    sd   s2, 64(a0)
    sd   s3, 72(a0)
    sd   s4, 80(a0)
    sd   s5, 88(a0)

    // out->c0 = s * d (p[0..5] and INV still resident in a3..a7, t0, a1).
    ld   s6,  96(sp)
    ld   s7,  104(sp)
    ld   s8,  112(sp)
    ld   s9,  120(sp)
    ld   s10, 128(sp)
    ld   s11, 136(sp)
    addi a2,  sp, 144
    jal  ra, jeth_bls12_381_cios6
    sd   s0, 0(a0)
    sd   s1, 8(a0)
    sd   s2, 16(a0)
    sd   s3, 24(a0)
    sd   s4, 32(a0)
    sd   s5, 40(a0)

    ld   ra, 240(sp)
    RESTORE_S_REGS
    addi sp, sp, 256
    ret
.size jeth_bls12_381_fq2_square, . - jeth_bls12_381_fq2_square

// Internal helpers for Pornin 62-bit binary GCD (jeth_bls12_381_fq_inv_mont).
.type jeth_bls12_381_bit_len, @function
.p2align 2
jeth_bls12_381_bit_len:
    ld   t0, 40(a0)
    li   t3, 320
    bnez t0, .Lbitlen_word
    ld   t0, 32(a0)
    li   t3, 256
    bnez t0, .Lbitlen_word
    ld   t0, 24(a0)
    li   t3, 192
    bnez t0, .Lbitlen_word
    ld   t0, 16(a0)
    li   t3, 128
    bnez t0, .Lbitlen_word
    ld   t0,  8(a0)
    li   t3,  64
    bnez t0, .Lbitlen_word
    ld   t0,  0(a0)
    li   t3,   0
    bnez t0, .Lbitlen_word
    mv   a0, zero
    ret
.Lbitlen_word:
    li   t1, 1
    srli t2, t0, 32
    beqz t2, 1f
    mv   t0, t2
    addi t1, t1, 32
1:
    srli t2, t0, 16
    beqz t2, 2f
    mv   t0, t2
    addi t1, t1, 16
2:
    srli t2, t0, 8
    beqz t2, 3f
    mv   t0, t2
    addi t1, t1, 8
3:
    srli t2, t0, 4
    beqz t2, 4f
    mv   t0, t2
    addi t1, t1, 4
4:
    srli t2, t0, 2
    beqz t2, 5f
    mv   t0, t2
    addi t1, t1, 2
5:
    srli t2, t0, 1
    add  t1, t1, t2
    add  a0, t3, t1
    ret
.size jeth_bls12_381_bit_len, . - jeth_bls12_381_bit_len

.type jeth_bls12_381_extract_top64, @function
.p2align 2
jeth_bls12_381_extract_top64:
    srli t0, a1, 6
    slli t1, t0, 3
    andi t2, a1, 63
    add  t3, a0, t1
    ld   a0, 0(t3)
    beqz t2, 1f
    srl  a0, a0, t2
    li   t4, 5
    bgeu t0, t4, 1f
    ld   t4, 8(t3)
    li   t1, 64
    sub  t1, t1, t2
    sll  t4, t4, t1
    or   a0, a0, t4
1:
    ret
.size jeth_bls12_381_extract_top64, . - jeth_bls12_381_extract_top64

// out[0..5] = |c_pos * x - c_neg * y| >> steps; returns neg (0 or 1) in a0.
//   in: a0=out, a1=x, a2=y, a3=c_pos, a4=c_neg, a5=active (1..=6), a6=steps (1..=62)
//   clobbers: a0..a7, t0..t6, s0..s2
.type jeth_bls12_381_inv_ab_step, @function
.p2align 2
jeth_bls12_381_inv_ab_step:
    addi sp, sp, -64
    mv   s0, zero
    slli s1, a5, 3
    mv   s2, zero
.Linv_ab_loop:
    add   t6, a1, s0
    ld    t4, 0(t6)
    add   t6, a2, s0
    ld    t5, 0(t6)
    mul   t0, a3, t4
    mulhu t1, a3, t4
    mul   t2, a4, t5
    mulhu t3, a4, t5
    sltu  t4, t0, t2
    sub   t0, t0, t2
    sub   t1, t1, t3
    sub   t1, t1, t4
    add   t2, t0, s2
    sltu  t3, t2, t0
    srai  t4, s2, 63
    add   s2, t1, t4
    add   s2, s2, t3
    add   t6, sp, s0
    sd    t2, 0(t6)
    addi  s0, s0, 8
    bltu  s0, s1, .Linv_ab_loop
    add   t6, sp, s1
    sd    s2, 0(t6)

    slti  a7, s2, 0
    beqz  a7, .Linv_ab_shift
    mv    s0, zero
    addi  t5, s1, 8
    mv    t0, zero
.Linv_ab_neg:
    add   t6, sp, s0
    ld    t1, 0(t6)
    snez  t2, t0
    neg   t3, t0
    sltu  t4, t3, t1
    sub   t3, t3, t1
    or    t0, t2, t4
    sd    t3, 0(t6)
    addi  s0, s0, 8
    bltu  s0, t5, .Linv_ab_neg

.Linv_ab_shift:
    li    t5, 64
    sub   t5, t5, a6
    mv    s0, zero
    ld    t1, 0(sp)
.Linv_ab_shr_loop:
    add   t6, sp, s0
    ld    t2, 8(t6)
    srl   t1, t1, a6
    sll   t3, t2, t5
    or    t1, t1, t3
    add   t6, a0, s0
    sd    t1, 0(t6)
    mv    t1, t2
    addi  s0, s0, 8
    bltu  s0, s1, .Linv_ab_shr_loop
    li    t4, 48
    bgeu  s0, t4, .Linv_ab_done
.Linv_ab_zero:
    add   t6, a0, s0
    sd    zero, 0(t6)
    addi  s0, s0, 8
    bltu  s0, t4, .Linv_ab_zero
.Linv_ab_done:
    mv    a0, a7
    addi  sp, sp, 64
    ret
.size jeth_bls12_381_inv_ab_step, . - jeth_bls12_381_inv_ab_step

// out[0..5] = (c_pos * u - c_neg * v) / 2^steps mod p in [0, p).
//   in: a0=out, a1=u, a2=v, a3=c_pos, a4=c_neg, a5=steps (1..=62)
//   clobbers: a6, t0..t6, s0..s11
.type jeth_bls12_381_inv_uv_step, @function
.p2align 2
jeth_bls12_381_inv_uv_step:
    // Limb 0 (carry starts at 0)
    ld    t4, 0(a1)
    ld    t5, 0(a2)
    mul   t0, a3, t4
    mulhu t1, a3, t4
    mul   t2, a4, t5
    mulhu t3, a4, t5
    sltu  t4, t0, t2
    sub   s0, t0, t2
    sub   t1, t1, t3
    sub   a6, t1, t4

.macro INV_UV_LIMB dst, off
    ld    t4, \off(a1)
    ld    t5, \off(a2)
    mul   t0, a3, t4
    mulhu t1, a3, t4
    mul   t2, a4, t5
    mulhu t3, a4, t5
    sltu  t4, t0, t2
    sub   t0, t0, t2
    sub   t1, t1, t3
    sub   t1, t1, t4
    add   \dst, t0, a6
    sltu  t3, \dst, t0
    srai  t4, a6, 63
    add   a6, t1, t4
    add   a6, a6, t3
.endm
    INV_UV_LIMB s1, 8
    INV_UV_LIMB s2, 16
    INV_UV_LIMB s3, 24
    INV_UV_LIMB s4, 32
    INV_UV_LIMB s5, 40

    lla   t2, .LBLS12_381_FQ_P
    ld    s6,  0(t2)
    ld    s7,  8(t2)
    ld    s8,  16(t2)
    ld    s9,  24(t2)
    ld    s10, 32(t2)
    ld    s11, 40(t2)
    ld    t3,  48(t2)

    li    t6, 1
    sll   t6, t6, a5
    addi  t6, t6, -1
    mul   t0, s0, t3
    and   t0, t0, t6
    beqz  t0, .Linv_uv_shift

    MAC_NOCARRY s0, t0, s6, t4, t5
    MAC_CARRY   s1, s1, t0, s7,  t4, t5, t6
    MAC_CARRY   s2, s2, t0, s8,  t4, t5, t6
    MAC_CARRY   s3, s3, t0, s9,  t4, t5, t6
    MAC_CARRY   s4, s4, t0, s10, t4, t5, t6
    MAC_CARRY   s5, s5, t0, s11, t4, t5, t6
    add         a6, a6, t4

.Linv_uv_shift:
    li    t5, 64
    sub   t5, t5, a5
    srl   s0, s0, a5
    sll   t4, s1, t5
    or    s0, s0, t4
    srl   s1, s1, a5
    sll   t4, s2, t5
    or    s1, s1, t4
    srl   s2, s2, a5
    sll   t4, s3, t5
    or    s2, s2, t4
    srl   s3, s3, a5
    sll   t4, s4, t5
    or    s3, s3, t4
    srl   s4, s4, a5
    sll   t4, s5, t5
    or    s4, s4, t4
    srl   s5, s5, a5
    sll   t4, a6, t5
    or    s5, s5, t4

    bgez  s5, .Linv_uv_nonneg
    // Signed res in (-p, 0): add p[0..5] to land in (0, p).
    add   s0, s0, s6
    sltu  t4, s0, s6
    add   s1, s1, s7
    sltu  t5, s1, s7
    add   s1, s1, t4
    sltu  t4, s1, t4
    or    t4, t4, t5
    add   s2, s2, s8
    sltu  t5, s2, s8
    add   s2, s2, t4
    sltu  t4, s2, t4
    or    t4, t4, t5
    add   s3, s3, s9
    sltu  t5, s3, s9
    add   s3, s3, t4
    sltu  t4, s3, t4
    or    t4, t4, t5
    add   s4, s4, s10
    sltu  t5, s4, s10
    add   s4, s4, t4
    sltu  t4, s4, t4
    or    t4, t4, t5
    add   s5, s5, t4
    add   s5, s5, s11
    j     .Linv_uv_store

.Linv_uv_nonneg:
    COND_SUB_P_REGS s0,s1,s2,s3,s4,s5, s6,s7,s8,s9,s10,s11, t4, t5, .Linv_uv_store
    sd    s0, 0(a0)
    sd    s1, 8(a0)
    sd    s2, 16(a0)
    sd    s3, 24(a0)
    sd    s4, 32(a0)
    sd    s5, 40(a0)
    ret
.size jeth_bls12_381_inv_uv_step, . - jeth_bls12_381_inv_uv_step

// u64 jeth_bls12_381_fq_inv_mont(u64 *out, const u64 *a_mont)
// Pornin 62-bit binary GCD modular inversion in Montgomery form (ePrint 2020/972).
// Returns 1 and writes x^-1 * R mod p to *out if *a_mont != 0; else returns 0.
.globl jeth_bls12_381_fq_inv_mont
.type  jeth_bls12_381_fq_inv_mont, @function
.p2align 2
jeth_bls12_381_fq_inv_mont:
    ld   t0, 0(a1)
    ld   t1, 8(a1)
    ld   t2, 16(a1)
    ld   t3, 24(a1)
    ld   t4, 32(a1)
    ld   t5, 40(a1)
    or   t6, t0, t1
    or   a2, t2, t3
    or   t6, t6, a2
    or   a2, t4, t5
    or   t6, t6, a2
    bnez t6, .Linv_nonzero
    mv   a0, zero
    ret

.Linv_nonzero:
    addi sp, sp, -416
    SAVE_S_REGS
    sd   ra, 96(sp)
    sd   a0, 104(sp)

    // a[0..5] at 112(sp) = *a_mont
    sd   t0, 112(sp)
    sd   t1, 120(sp)
    sd   t2, 128(sp)
    sd   t3, 136(sp)
    sd   t4, 144(sp)
    sd   t5, 152(sp)

    // b[0..5] at 160(sp) = p
    lla  a2, .LBLS12_381_FQ_P
    ld   t0, 0(a2)
    ld   t1, 8(a2)
    ld   t2, 16(a2)
    ld   t3, 24(a2)
    ld   t4, 32(a2)
    ld   t5, 40(a2)
    sd   t0, 160(sp)
    sd   t1, 168(sp)
    sd   t2, 176(sp)
    sd   t3, 184(sp)
    sd   t4, 192(sp)
    sd   t5, 200(sp)

    // u[0..5] at 208(sp) = R^2 mod p
    lla  a2, .LBLS12_381_FQ_R2
    ld   t0, 0(a2)
    ld   t1, 8(a2)
    ld   t2, 16(a2)
    ld   t3, 24(a2)
    ld   t4, 32(a2)
    ld   t5, 40(a2)
    sd   t0, 208(sp)
    sd   t1, 216(sp)
    sd   t2, 224(sp)
    sd   t3, 232(sp)
    sd   t4, 240(sp)
    sd   t5, 248(sp)

    // v[0..5] at 256(sp) = 0
    sd   zero, 256(sp)
    sd   zero, 264(sp)
    sd   zero, 272(sp)
    sd   zero, 280(sp)
    sd   zero, 288(sp)
    sd   zero, 296(sp)

.Linv_outer:
    addi a0, sp, 112
    jal  ra, jeth_bls12_381_bit_len
    beqz a0, .Linv_ret_v
    mv   s10, a0            // na

    addi a0, sp, 160
    jal  ra, jeth_bls12_381_bit_len
    beqz a0, .Linv_ret_u
    mv   s11, a0            // nb

    // n = max(na, nb)
    bltu s10, s11, 1f
    mv   s11, s10
1:
    li   t0, 64
    bleu s11, t0, .Linv_exact_setup

    // active = (n + 63) / 64, shift = n - 64
    addi t0, s11, 63
    srli t0, t0, 6
    sd   t0, 392(sp)

    addi s10, s11, -64      // shift = n - 64
    addi a0, sp, 112
    mv   a1, s10
    jal  ra, jeth_bls12_381_extract_top64
    mv   s2, a0             // a_hi
    addi a0, sp, 160
    mv   a1, s10
    jal  ra, jeth_bls12_381_extract_top64
    mv   s3, a0             // b_hi
    ld   s0, 112(sp)        // a_lo
    ld   s1, 160(sp)        // b_lo

    li   s4, 1              // uf0
    mv   s5, zero           // ug0
    mv   s6, zero           // uf1
    li   s7, 1              // ug1
    mv   s8, zero           // steps
    li   s9, 62

.Linv_inner_approx:
    andi t0, s0, 1
    bnez t0, .Linv_a_odd
    srli s0, s0, 1
    srli s2, s2, 1
    slli s6, s6, 1
    slli s7, s7, 1
    addi s8, s8, 1
    bltu s8, s9, .Linv_inner_approx
    j    .Linv_approx_update
.Linv_a_odd:
    andi t0, s1, 1
    bnez t0, .Linv_both_odd
    srli s1, s1, 1
    srli s3, s3, 1
    slli s4, s4, 1
    slli s5, s5, 1
    addi s8, s8, 1
    bltu s8, s9, .Linv_inner_approx
    j    .Linv_approx_update
.Linv_both_odd:
    bltu s2, s3, .Linv_b_gt_a
    sub  s0, s0, s1
    srli s0, s0, 1
    sub  s2, s2, s3
    srli s2, s2, 1
    add  s4, s4, s6
    add  s5, s5, s7
    slli s6, s6, 1
    slli s7, s7, 1
    addi s8, s8, 1
    bltu s8, s9, .Linv_inner_approx
    j    .Linv_approx_update
.Linv_b_gt_a:
    sub  s1, s1, s0
    srli s1, s1, 1
    sub  s3, s3, s2
    srli s3, s3, 1
    add  s6, s6, s4
    add  s7, s7, s5
    slli s4, s4, 1
    slli s5, s5, 1
    addi s8, s8, 1
    bltu s8, s9, .Linv_inner_approx

.Linv_approx_update:
    sd   s4, 352(sp)        // uf0
    sd   s5, 360(sp)        // ug0
    sd   s6, 368(sp)        // uf1
    sd   s7, 376(sp)        // ug1
    sd   s8, 384(sp)        // steps

    // na -> tmp (304(sp))
    addi a0, sp, 304
    addi a1, sp, 112
    addi a2, sp, 160
    mv   a3, s4
    mv   a4, s5
    ld   a5, 392(sp)
    mv   a6, s8
    jal  ra, jeth_bls12_381_inv_ab_step
    sd   a0, 400(sp)        // neg_a

    // nb -> b (160(sp))
    addi a0, sp, 160
    addi a1, sp, 160
    addi a2, sp, 112
    ld   a3, 376(sp)        // ug1
    ld   a4, 368(sp)        // uf1
    ld   a5, 392(sp)
    ld   a6, 384(sp)
    jal  ra, jeth_bls12_381_inv_ab_step
    sd   a0, 408(sp)        // neg_b

    // a = tmp
    ld   t0, 304(sp)
    ld   t1, 312(sp)
    ld   t2, 320(sp)
    ld   t3, 328(sp)
    ld   t4, 336(sp)
    ld   t5, 344(sp)
    sd   t0, 112(sp)
    sd   t1, 120(sp)
    sd   t2, 128(sp)
    sd   t3, 136(sp)
    sd   t4, 144(sp)
    sd   t5, 152(sp)

    // nu -> tmp (304(sp))
    addi a0, sp, 304
    ld   t0, 400(sp)        // neg_a
    ld   a5, 384(sp)        // steps
    bnez t0, .Linv_nu_neg
    addi a1, sp, 208        // u
    addi a2, sp, 256        // v
    ld   a3, 352(sp)        // uf0
    ld   a4, 360(sp)        // ug0
    j    .Linv_nu_call
.Linv_nu_neg:
    addi a1, sp, 256        // v
    addi a2, sp, 208        // u
    ld   a3, 360(sp)        // ug0
    ld   a4, 352(sp)        // uf0
.Linv_nu_call:
    jal  ra, jeth_bls12_381_inv_uv_step

    // nv -> v (256(sp))
    addi a0, sp, 256
    ld   t0, 408(sp)        // neg_b
    ld   a5, 384(sp)        // steps
    bnez t0, .Linv_nv_neg
    addi a1, sp, 256        // v
    addi a2, sp, 208        // u
    ld   a3, 376(sp)        // ug1
    ld   a4, 368(sp)        // uf1
    j    .Linv_nv_call
.Linv_nv_neg:
    addi a1, sp, 208        // u
    addi a2, sp, 256        // v
    ld   a3, 368(sp)        // uf1
    ld   a4, 376(sp)        // ug1
.Linv_nv_call:
    jal  ra, jeth_bls12_381_inv_uv_step

    // u = tmp
    ld   t0, 304(sp)
    ld   t1, 312(sp)
    ld   t2, 320(sp)
    ld   t3, 328(sp)
    ld   t4, 336(sp)
    ld   t5, 344(sp)
    sd   t0, 208(sp)
    sd   t1, 216(sp)
    sd   t2, 224(sp)
    sd   t3, 232(sp)
    sd   t4, 240(sp)
    sd   t5, 248(sp)
    j    .Linv_outer

.Linv_exact_setup:
    ld   s0, 112(sp)        // a_lo
    ld   s1, 160(sp)        // b_lo
    li   s4, 1              // uf0
    mv   s5, zero           // ug0
    mv   s6, zero           // uf1
    li   s7, 1              // ug1
    mv   s8, zero           // steps
    li   s9, 62

.Linv_inner_exact:
    beqz s0, .Linv_exact_ret_nv
    beqz s1, .Linv_exact_ret_nu
    andi t0, s0, 1
    bnez t0, .Linv_ex_a_odd
    srli s0, s0, 1
    slli s6, s6, 1
    slli s7, s7, 1
    addi s8, s8, 1
    bltu s8, s9, .Linv_inner_exact
    j    .Linv_exact_cont
.Linv_ex_a_odd:
    andi t0, s1, 1
    bnez t0, .Linv_ex_both_odd
    srli s1, s1, 1
    slli s4, s4, 1
    slli s5, s5, 1
    addi s8, s8, 1
    bltu s8, s9, .Linv_inner_exact
    j    .Linv_exact_cont
.Linv_ex_both_odd:
    bltu s0, s1, .Linv_ex_b_gt_a
    sub  s0, s0, s1
    srli s0, s0, 1
    add  s4, s4, s6
    add  s5, s5, s7
    slli s6, s6, 1
    slli s7, s7, 1
    addi s8, s8, 1
    bltu s8, s9, .Linv_inner_exact
    j    .Linv_exact_cont
.Linv_ex_b_gt_a:
    sub  s1, s1, s0
    srli s1, s1, 1
    add  s6, s6, s4
    add  s7, s7, s5
    slli s4, s4, 1
    slli s5, s5, 1
    addi s8, s8, 1
    bltu s8, s9, .Linv_inner_exact

.Linv_exact_cont:
    beqz s0, .Linv_exact_ret_nv
    beqz s1, .Linv_exact_ret_nu
    // Rare: 62 steps did not exhaust 64-bit (a, b); update state and continue.
    sd   s0, 112(sp)
    sd   zero, 120(sp)
    sd   zero, 128(sp)
    sd   zero, 136(sp)
    sd   zero, 144(sp)
    sd   zero, 152(sp)
    sd   s1, 160(sp)
    sd   zero, 168(sp)
    sd   zero, 176(sp)
    sd   zero, 184(sp)
    sd   zero, 192(sp)
    sd   zero, 200(sp)
    sd   s6, 368(sp)        // uf1
    sd   s7, 376(sp)        // ug1
    sd   s8, 384(sp)        // steps

    addi a0, sp, 304        // nu -> tmp
    addi a1, sp, 208        // u
    addi a2, sp, 256        // v
    mv   a3, s4             // uf0
    mv   a4, s5             // ug0
    mv   a5, s8             // steps
    jal  ra, jeth_bls12_381_inv_uv_step

    addi a0, sp, 256        // nv -> v
    addi a1, sp, 256        // v
    addi a2, sp, 208        // u
    ld   a3, 376(sp)        // ug1
    ld   a4, 368(sp)        // uf1
    ld   a5, 384(sp)        // steps
    jal  ra, jeth_bls12_381_inv_uv_step

    ld   t0, 304(sp)
    ld   t1, 312(sp)
    ld   t2, 320(sp)
    ld   t3, 328(sp)
    ld   t4, 336(sp)
    ld   t5, 344(sp)
    sd   t0, 208(sp)
    sd   t1, 216(sp)
    sd   t2, 224(sp)
    sd   t3, 232(sp)
    sd   t4, 240(sp)
    sd   t5, 248(sp)
    j    .Linv_outer

.Linv_exact_ret_nv:
    ld   a0, 104(sp)
    addi a1, sp, 256        // v
    addi a2, sp, 208        // u
    mv   a3, s7             // ug1
    mv   a4, s6             // uf1
    mv   a5, s8             // steps
    jal  ra, jeth_bls12_381_inv_uv_step
    j    .Linv_ret_ok

.Linv_exact_ret_nu:
    ld   a0, 104(sp)
    addi a1, sp, 208        // u
    addi a2, sp, 256        // v
    mv   a3, s4             // uf0
    mv   a4, s5             // ug0
    mv   a5, s8             // steps
    jal  ra, jeth_bls12_381_inv_uv_step
    j    .Linv_ret_ok

.Linv_ret_v:
    addi a1, sp, 256
    j    .Linv_copy_ret
.Linv_ret_u:
    addi a1, sp, 208
.Linv_copy_ret:
    ld   a0, 104(sp)
    ld   t0, 0(a1)
    ld   t1, 8(a1)
    ld   t2, 16(a1)
    ld   t3, 24(a1)
    ld   t4, 32(a1)
    ld   t5, 40(a1)
    sd   t0, 0(a0)
    sd   t1, 8(a0)
    sd   t2, 16(a0)
    sd   t3, 24(a0)
    sd   t4, 32(a0)
    sd   t5, 40(a0)
.Linv_ret_ok:
    li   a0, 1
    ld   ra, 96(sp)
    RESTORE_S_REGS
    addi sp, sp, 416
    ret
.size jeth_bls12_381_fq_inv_mont, . - jeth_bls12_381_fq_inv_mont
