#![cfg_attr(target_arch = "riscv64", no_std, no_main, feature(alloc_error_handler))]

#[cfg(not(target_arch = "riscv64"))]
fn main() {}

#[cfg(target_arch = "riscv64")]
mod rv64_selftest {
    use ark_bls12_381::{Fq, Fq2};
    use ark_ff::{
        bls12_381_sw::{self, rv64},
        AdditiveGroup, BigInt, Field, PrimeField, Zero,
    };
    use core::{
        alloc::{GlobalAlloc, Layout},
        arch::{asm, global_asm},
        panic::PanicInfo,
        ptr::write_volatile,
    };

    struct NoAlloc;

    #[global_allocator]
    static ALLOCATOR: NoAlloc = NoAlloc;

    // SAFETY: `bls12_381_selftest` performs no heap allocation; null triggers `alloc_error`.
    unsafe impl GlobalAlloc for NoAlloc {
        unsafe fn alloc(&self, _layout: Layout) -> *mut u8 {
            core::ptr::null_mut()
        }
        unsafe fn dealloc(&self, _ptr: *mut u8, _layout: Layout) {}
    }

    #[alloc_error_handler]
    fn alloc_error(_layout: Layout) -> ! {
        panic!("unexpected allocation in bls12_381_selftest")
    }

    include!(concat!(env!("OUT_DIR"), "/block_layout.rs"));

    const _: usize = ADVICE_START ^ ADVICE_LENGTH ^ HEAP_CAPACITY;
    const PHASE: usize = OUTPUT_START + OUTPUT_SIZE - core::mem::size_of::<u64>();

    const P_LIMBS: [u64; 6] = [
        0xb9fe_ffff_ffff_aaab,
        0x1eab_fffe_b153_ffff,
        0x6730_d2a0_f6b0_f624,
        0x6477_4b84_f385_12bf,
        0x4b1b_a7b6_434b_acd7,
        0x1a01_11ea_397f_e69a,
    ];

    // R^{-1} mod p = (2^384)^{-1} mod p; verified at startup by independent U1024 arithmetic.
    const R_INV_LIMBS: [u64; 6] = [
        0xf4d3_8259_380b_4820,
        0x7fe1_1274_d898_fafb,
        0x343e_a979_1495_6dc8,
        0x1797_ab14_58a8_8de9,
        0xed5e_6427_3c4f_538b,
        0x14fe_c701_e8fb_0ce9,
    ];

    global_asm!(
        ".section .text.start,\"ax\",@progbits",
        ".option norvc",
        ".option norelax",
        ".globl _start",
        "_start:",
        "lla sp, __stack_top",
        "andi sp, sp, -16",
        "lla gp, __global_pointer$",
        "call selftest_main",
        "ebreak",
        "1: jal zero, 1b",
    );

    #[panic_handler]
    fn panic(_info: &PanicInfo<'_>) -> ! {
        // SAFETY: ebreak signals selftest failure to the RV64 emulator.
        unsafe { asm!("ebreak", options(nomem, nostack)) };
        loop {}
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    struct U1024([u64; 16]);

    impl U1024 {
        const ZERO: Self = Self([0; 16]);

        fn from_limbs6(limbs: [u64; 6]) -> Self {
            let mut out = [0u64; 16];
            out[..6].copy_from_slice(&limbs);
            Self(out)
        }

        fn to_limbs6(self) -> [u64; 6] {
            let mut out = [0u64; 6];
            out.copy_from_slice(&self.0[..6]);
            out
        }

        fn ge(self, other: Self) -> bool {
            let mut i = 16;
            while i > 0 {
                i -= 1;
                if self.0[i] != other.0[i] {
                    return self.0[i] > other.0[i];
                }
            }
            true
        }

        fn add(self, other: Self) -> Self {
            let mut out = [0u64; 16];
            let mut carry = 0u128;
            let mut i = 0;
            while i < 16 {
                let s = u128::from(self.0[i]) + u128::from(other.0[i]) + carry;
                out[i] = s as u64;
                carry = s >> 64;
                i += 1;
            }
            Self(out)
        }

        fn sub(self, other: Self) -> Self {
            let mut out = [0u64; 16];
            let mut borrow = 0u64;
            let mut i = 0;
            while i < 16 {
                let (d1, b1) = self.0[i].overflowing_sub(other.0[i]);
                let (d2, b2) = d1.overflowing_sub(borrow);
                out[i] = d2;
                borrow = u64::from(b1) + u64::from(b2);
                i += 1;
            }
            Self(out)
        }

        fn mul6(a: [u64; 6], b: [u64; 6]) -> Self {
            let mut out = [0u64; 16];
            let mut i = 0;
            while i < 6 {
                let mut carry = 0u128;
                let ai = u128::from(a[i]);
                let mut j = 0;
                while j < 6 {
                    let prod = ai * u128::from(b[j]) + u128::from(out[i + j]) + carry;
                    out[i + j] = prod as u64;
                    carry = prod >> 64;
                    j += 1;
                }
                out[i + 6] = carry as u64;
                i += 1;
            }
            Self(out)
        }

        fn shl1(self) -> Self {
            let mut out = [0u64; 16];
            let mut carry = 0u64;
            let mut i = 0;
            while i < 16 {
                out[i] = (self.0[i] << 1) | carry;
                carry = self.0[i] >> 63;
                i += 1;
            }
            Self(out)
        }

        fn rem_p(self) -> [u64; 6] {
            let p = Self::from_limbs6(P_LIMBS);
            let mut rem = Self::ZERO;
            let mut bit = 12 * 64;
            while bit > 0 {
                bit -= 1;
                rem = rem.shl1();
                rem.0[0] |= (self.0[bit / 64] >> (bit % 64)) & 1;
                if rem.ge(p) {
                    rem = rem.sub(p);
                }
            }
            rem.to_limbs6()
        }
    }

    fn limbs_lt_p(a: &[u64; 6]) -> bool {
        let mut i = 6;
        while i > 0 {
            i -= 1;
            if a[i] != P_LIMBS[i] {
                return a[i] < P_LIMBS[i];
            }
        }
        false
    }

    fn add_mod(a: [u64; 6], b: [u64; 6]) -> [u64; 6] {
        let p = U1024::from_limbs6(P_LIMBS);
        let s = U1024::from_limbs6(a).add(U1024::from_limbs6(b));
        if s.ge(p) {
            s.sub(p).to_limbs6()
        } else {
            s.to_limbs6()
        }
    }

    fn sub_mod(a: [u64; 6], b: [u64; 6]) -> [u64; 6] {
        let au = U1024::from_limbs6(a);
        let bu = U1024::from_limbs6(b);
        if au.ge(bu) {
            au.sub(bu).to_limbs6()
        } else {
            au.add(U1024::from_limbs6(P_LIMBS)).sub(bu).to_limbs6()
        }
    }

    fn neg_mod(a: [u64; 6]) -> [u64; 6] {
        if a == [0; 6] {
            [0; 6]
        } else {
            U1024::from_limbs6(P_LIMBS)
                .sub(U1024::from_limbs6(a))
                .to_limbs6()
        }
    }

    fn mul_mod(a: [u64; 6], b: [u64; 6]) -> [u64; 6] {
        U1024::mul6(a, b).rem_p()
    }

    fn mont_mul_ref(a: [u64; 6], b: [u64; 6]) -> [u64; 6] {
        mul_mod(mul_mod(a, b), R_INV_LIMBS)
    }

    fn from_mont_ref(a: [u64; 6]) -> [u64; 6] {
        mul_mod(a, R_INV_LIMBS)
    }

    fn sop2_ref(a0: [u64; 6], a1: [u64; 6], b0: [u64; 6], b1: [u64; 6]) -> [u64; 6] {
        let sum = add_mod(mul_mod(a0, b0), mul_mod(a1, b1));
        mul_mod(sum, R_INV_LIMBS)
    }

    fn fq2_mul_ref(a0: [u64; 6], a1: [u64; 6], b0: [u64; 6], b1: [u64; 6]) -> ([u64; 6], [u64; 6]) {
        let c0 = sub_mod(mont_mul_ref(a0, b0), mont_mul_ref(a1, b1));
        let c1 = add_mod(mont_mul_ref(a0, b1), mont_mul_ref(a1, b0));
        (c0, c1)
    }

    fn fq2_square_ref(a0: [u64; 6], a1: [u64; 6]) -> ([u64; 6], [u64; 6]) {
        let c0 = sub_mod(mont_mul_ref(a0, a0), mont_mul_ref(a1, a1));
        let prod = mont_mul_ref(a0, a1);
        let c1 = add_mod(prod, prod);
        (c0, c1)
    }

    fn fq2_add_ref(a: ([u64; 6], [u64; 6]), b: ([u64; 6], [u64; 6])) -> ([u64; 6], [u64; 6]) {
        (add_mod(a.0, b.0), add_mod(a.1, b.1))
    }

    fn fq2_mul_xi_ref(a: ([u64; 6], [u64; 6])) -> ([u64; 6], [u64; 6]) {
        // xi = 1 + i with i^2 = -1: (a0 + a1*i)(1 + i) = (a0 - a1) + (a0 + a1)*i.
        (sub_mod(a.0, a.1), add_mod(a.0, a.1))
    }

    fn fq6_mul_ref(a: [[u64; 6]; 6], b: [[u64; 6]; 6]) -> [[u64; 6]; 6] {
        let (a0, a1, a2) = ((a[0], a[1]), (a[2], a[3]), (a[4], a[5]));
        let (b0, b1, b2) = ((b[0], b[1]), (b[2], b[3]), (b[4], b[5]));

        let c0 = fq2_add_ref(
            fq2_mul_ref(a0.0, a0.1, b0.0, b0.1),
            fq2_mul_xi_ref(fq2_add_ref(
                fq2_mul_ref(a1.0, a1.1, b2.0, b2.1),
                fq2_mul_ref(a2.0, a2.1, b1.0, b1.1),
            )),
        );
        let c1 = fq2_add_ref(
            fq2_add_ref(
                fq2_mul_ref(a0.0, a0.1, b1.0, b1.1),
                fq2_mul_ref(a1.0, a1.1, b0.0, b0.1),
            ),
            fq2_mul_xi_ref(fq2_mul_ref(a2.0, a2.1, b2.0, b2.1)),
        );
        let c2 = fq2_add_ref(
            fq2_add_ref(
                fq2_mul_ref(a0.0, a0.1, b2.0, b2.1),
                fq2_mul_ref(a1.0, a1.1, b1.0, b1.1),
            ),
            fq2_mul_ref(a2.0, a2.1, b0.0, b0.1),
        );
        [c0.0, c0.1, c1.0, c1.1, c2.0, c2.1]
    }

    fn splitmix64(state: &mut u64) -> u64 {
        *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn rand_reduced_limbs(state: &mut u64) -> [u64; 6] {
        loop {
            let mut limbs = [0u64; 6];
            let mut i = 0;
            while i < 6 {
                limbs[i] = splitmix64(state);
                i += 1;
            }
            limbs[5] &= 0x1fff_ffff_ffff_ffff;
            if limbs_lt_p(&limbs) {
                return limbs;
            }
        }
    }

    fn p_minus_1_div_2() -> [u64; 6] {
        let mut out = P_LIMBS;
        out[0] -= 1;
        let mut i = 0;
        while i < 5 {
            out[i] = (out[i] >> 1) | (out[i + 1] << 63);
            i += 1;
        }
        out[5] >>= 1;
        out
    }

    #[no_mangle]
    extern "C" fn selftest_main() -> ! {
        // Independently derive R = 2^384 mod p and verify R * R_INV == 1 mod p.
        let mut two_384 = U1024::ZERO;
        two_384.0[6] = 1;
        let r_mod_p = two_384.rem_p();
        assert_eq!(Fq::ONE.0 .0, r_mod_p);
        assert_eq!(mul_mod(r_mod_p, R_INV_LIMBS), [1, 0, 0, 0, 0, 0]);

        let p_minus_1 = [
            P_LIMBS[0] - 1,
            P_LIMBS[1],
            P_LIMBS[2],
            P_LIMBS[3],
            P_LIMBS[4],
            P_LIMBS[5],
        ];
        let p_minus_2 = [
            P_LIMBS[0] - 2,
            P_LIMBS[1],
            P_LIMBS[2],
            P_LIMBS[3],
            P_LIMBS[4],
            P_LIMBS[5],
        ];
        let half_p = p_minus_1_div_2();
        let half_p_plus_1 = add_mod(half_p, [1, 0, 0, 0, 0, 0]);

        let mut rng = 0x243f_6a88_85a3_08d3u64;
        let mut fq_words: [[u64; 6]; 32] = [[0; 6]; 32];
        fq_words[0] = [0; 6];
        fq_words[1] = [1, 0, 0, 0, 0, 0];
        fq_words[2] = p_minus_1;
        fq_words[3] = p_minus_2;
        fq_words[4] = r_mod_p;
        fq_words[5] = neg_mod(r_mod_p);
        fq_words[6] = add_mod(r_mod_p, r_mod_p);
        fq_words[7] = half_p;
        fq_words[8] = half_p_plus_1;
        // Long carry chains across limbs 0..5.
        fq_words[9] = [u64::MAX, u64::MAX, u64::MAX, u64::MAX, u64::MAX, 0];
        fq_words[10] = [
            u64::MAX,
            u64::MAX,
            u64::MAX,
            u64::MAX,
            u64::MAX,
            P_LIMBS[5] - 1,
        ];
        // Long borrow chains and top-limb tie-breaks against p.
        fq_words[11] = [0, 0, 0, 0, 0, 1];
        fq_words[12] = [0, 0, 0, 0, 0, P_LIMBS[5]];
        fq_words[13] = [
            P_LIMBS[0],
            P_LIMBS[1],
            P_LIMBS[2],
            P_LIMBS[3],
            P_LIMBS[4] - 1,
            P_LIMBS[5],
        ];
        fq_words[14] = [
            P_LIMBS[0],
            P_LIMBS[1],
            P_LIMBS[2],
            P_LIMBS[3],
            P_LIMBS[4],
            P_LIMBS[5] - 1,
        ];
        fq_words[15] = [
            0x8000_0000_0000_0000,
            0x8000_0000_0000_0000,
            0x8000_0000_0000_0000,
            0x8000_0000_0000_0000,
            0x8000_0000_0000_0000,
            0,
        ];
        let mut idx = 16;
        while idx < 32 {
            fq_words[idx] = rand_reduced_limbs(&mut rng);
            idx += 1;
        }

        // 1. Unary kernels + inversion on all 32 inputs.
        assert!(rv64::fq_inv_mont(&[0; 6]).is_none());
        assert!(bls12_381_sw::fq_inv_mont(&[0; 6]).is_none());
        assert!(Fq::ZERO.inverse().is_none());

        let mut i = 0;
        while i < 32 {
            let a = fq_words[i];
            assert!(limbs_lt_p(&a));
            let fa = Fq::new_unchecked(BigInt(a));

            let exp_dbl = add_mod(a, a);
            let dbl = rv64::fq_double(&a);
            assert!(limbs_lt_p(&dbl));
            assert_eq!(dbl, exp_dbl);
            let mut dbl_ip = a;
            rv64::fq_double_in_place(&mut dbl_ip);
            assert!(limbs_lt_p(&dbl_ip));
            assert_eq!(dbl_ip, exp_dbl);
            let fa_dbl = fa.double();
            assert!(limbs_lt_p(&fa_dbl.0 .0));
            assert_eq!(fa_dbl.0 .0, exp_dbl);
            let mut fa_dbl_ip = fa;
            fa_dbl_ip.double_in_place();
            assert!(limbs_lt_p(&fa_dbl_ip.0 .0));
            assert_eq!(fa_dbl_ip.0 .0, exp_dbl);

            let exp_neg = neg_mod(a);
            let neg = rv64::fq_neg(&a);
            assert!(limbs_lt_p(&neg));
            assert_eq!(neg, exp_neg);
            let mut neg_ip = a;
            rv64::fq_neg_in_place(&mut neg_ip);
            assert!(limbs_lt_p(&neg_ip));
            assert_eq!(neg_ip, exp_neg);
            let fa_neg = -fa;
            assert!(limbs_lt_p(&fa_neg.0 .0));
            assert_eq!(fa_neg.0 .0, exp_neg);
            let mut fa_neg_ip = fa;
            fa_neg_ip.neg_in_place();
            assert!(limbs_lt_p(&fa_neg_ip.0 .0));
            assert_eq!(fa_neg_ip.0 .0, exp_neg);

            let exp_sq = mont_mul_ref(a, a);
            let sq = rv64::fq_square(&a);
            assert!(limbs_lt_p(&sq));
            assert_eq!(sq, exp_sq);
            let mut sq_ip = a;
            rv64::fq_square_in_place(&mut sq_ip);
            assert!(limbs_lt_p(&sq_ip));
            assert_eq!(sq_ip, exp_sq);
            let fa_sq = fa.square();
            assert!(limbs_lt_p(&fa_sq.0 .0));
            assert_eq!(fa_sq.0 .0, exp_sq);
            let mut fa_sq_ip = fa;
            fa_sq_ip.square_in_place();
            assert!(limbs_lt_p(&fa_sq_ip.0 .0));
            assert_eq!(fa_sq_ip.0 .0, exp_sq);

            let exp_fm = from_mont_ref(a);
            let fm = rv64::fq_from_mont(&a);
            assert!(limbs_lt_p(&fm));
            assert_eq!(fm, exp_fm);
            let bi = fa.into_bigint();
            assert!(limbs_lt_p(&bi.0));
            assert_eq!(bi.0, exp_fm);
            let rt = Fq::from_bigint(bi).unwrap();
            assert!(limbs_lt_p(&rt.0 .0));
            assert_eq!(rt.0 .0, a);

            // Identical input pointer aliasing checks.
            let same_add = rv64::fq_add(&a, &a);
            assert!(limbs_lt_p(&same_add));
            assert_eq!(same_add, exp_dbl);
            let same_sub = rv64::fq_sub(&a, &a);
            assert!(limbs_lt_p(&same_sub));
            assert_eq!(same_sub, [0; 6]);
            let same_mul = rv64::fq_mul(&a, &a);
            assert!(limbs_lt_p(&same_mul));
            assert_eq!(same_mul, exp_sq);
            let same_sop = rv64::fq_sop2(&a, &a, &a, &a);
            assert!(limbs_lt_p(&same_sop));
            assert_eq!(same_sop, add_mod(exp_sq, exp_sq));

            if a == [0; 6] {
                assert!(rv64::fq_inv_mont(&a).is_none());
                assert!(fa.inverse().is_none());
            } else {
                let inv = rv64::fq_inv_mont(&a).unwrap();
                assert!(limbs_lt_p(&inv));
                let prod_rv64 = rv64::fq_mul(&a, &inv);
                assert!(limbs_lt_p(&prod_rv64));
                assert_eq!(prod_rv64, r_mod_p);
                assert_eq!(mont_mul_ref(a, inv), r_mod_p);

                let fa_inv = fa.inverse().unwrap();
                assert!(limbs_lt_p(&fa_inv.0 .0));
                assert_eq!(fa_inv.0 .0, inv);
                let fa_prod = fa * fa_inv;
                assert!(limbs_lt_p(&fa_prod.0 .0));
                assert_eq!(fa_prod.0 .0, r_mod_p);
            }

            i += 1;
        }

        // 2. Binary Fq kernels (edge x edge, edge x random, random x random).
        let check_fq_pair = |a: [u64; 6], b: [u64; 6]| {
            let fa = Fq::new_unchecked(BigInt(a));
            let fb = Fq::new_unchecked(BigInt(b));

            let exp_add = add_mod(a, b);
            let add = rv64::fq_add(&a, &b);
            assert!(limbs_lt_p(&add));
            assert_eq!(add, exp_add);
            let mut add_ip = a;
            rv64::fq_add_assign(&mut add_ip, &b);
            assert!(limbs_lt_p(&add_ip));
            assert_eq!(add_ip, exp_add);
            let fa_add = fa + fb;
            assert!(limbs_lt_p(&fa_add.0 .0));
            assert_eq!(fa_add.0 .0, exp_add);
            let mut fa_add_ip = fa;
            fa_add_ip += fb;
            assert!(limbs_lt_p(&fa_add_ip.0 .0));
            assert_eq!(fa_add_ip.0 .0, exp_add);

            let exp_sub = sub_mod(a, b);
            let sub = rv64::fq_sub(&a, &b);
            assert!(limbs_lt_p(&sub));
            assert_eq!(sub, exp_sub);
            let mut sub_ip = a;
            rv64::fq_sub_assign(&mut sub_ip, &b);
            assert!(limbs_lt_p(&sub_ip));
            assert_eq!(sub_ip, exp_sub);
            let fa_sub = fa - fb;
            assert!(limbs_lt_p(&fa_sub.0 .0));
            assert_eq!(fa_sub.0 .0, exp_sub);
            let mut fa_sub_ip = fa;
            fa_sub_ip -= fb;
            assert!(limbs_lt_p(&fa_sub_ip.0 .0));
            assert_eq!(fa_sub_ip.0 .0, exp_sub);

            let exp_mul = mont_mul_ref(a, b);
            let mul = rv64::fq_mul(&a, &b);
            assert!(limbs_lt_p(&mul));
            assert_eq!(mul, exp_mul);
            let mut mul_ip = a;
            rv64::fq_mul_assign(&mut mul_ip, &b);
            assert!(limbs_lt_p(&mul_ip));
            assert_eq!(mul_ip, exp_mul);
            let fa_mul = fa * fb;
            assert!(limbs_lt_p(&fa_mul.0 .0));
            assert_eq!(fa_mul.0 .0, exp_mul);
            let mut fa_mul_ip = fa;
            fa_mul_ip *= fb;
            assert!(limbs_lt_p(&fa_mul_ip.0 .0));
            assert_eq!(fa_mul_ip.0 .0, exp_mul);
        };

        let mut i = 0;
        while i < 16 {
            let mut j = 0;
            while j < 16 {
                check_fq_pair(fq_words[i], fq_words[j]);
                check_fq_pair(fq_words[i], fq_words[16 + j]);
                check_fq_pair(fq_words[16 + i], fq_words[16 + j]);
                j += 1;
            }
            i += 1;
        }

        // 3. Two-term sum_of_products (fq_sop2 + Fq::sum_of_products::<2>).
        let check_sop2 = |a0: [u64; 6], a1: [u64; 6], b0: [u64; 6], b1: [u64; 6]| {
            let exp = sop2_ref(a0, a1, b0, b1);
            let got = rv64::fq_sop2(&a0, &a1, &b0, &b1);
            assert!(limbs_lt_p(&got));
            assert_eq!(got, exp);
            let fa0 = Fq::new_unchecked(BigInt(a0));
            let fa1 = Fq::new_unchecked(BigInt(a1));
            let fb0 = Fq::new_unchecked(BigInt(b0));
            let fb1 = Fq::new_unchecked(BigInt(b1));
            let sop = Fq::sum_of_products(&[fa0, fa1], &[fb0, fb1]);
            assert!(limbs_lt_p(&sop.0 .0));
            assert_eq!(sop.0 .0, exp);
        };
        check_sop2(p_minus_1, p_minus_1, p_minus_1, p_minus_1);
        check_sop2(p_minus_1, [0; 6], p_minus_1, [0; 6]);
        check_sop2([0; 6], p_minus_1, [0; 6], p_minus_1);
        check_sop2(fq_words[9], fq_words[10], fq_words[10], fq_words[9]);
        check_sop2(fq_words[11], fq_words[12], fq_words[13], fq_words[14]);
        let mut k = 0;
        while k < 32 {
            check_sop2(
                fq_words[k],
                fq_words[(k + 7) & 31],
                fq_words[(k + 13) & 31],
                fq_words[(k + 23) & 31],
            );
            k += 1;
        }

        // 4. Fq2 kernels (fq2_mul, fq2_square, in-place, plus Fq2 operators and inverse).
        let fq2_cases: [([u64; 6], [u64; 6]); 16] = [
            ([0; 6], [0; 6]),
            ([1, 0, 0, 0, 0, 0], [0; 6]),
            ([0; 6], [1, 0, 0, 0, 0, 0]),
            (r_mod_p, [0; 6]),
            ([0; 6], r_mod_p),
            (p_minus_1, p_minus_1),
            (p_minus_1, p_minus_2),
            (p_minus_2, p_minus_1),
            ([0; 6], p_minus_1),
            (fq_words[9], p_minus_1),
            (p_minus_1, fq_words[10]),
            (fq_words[11], fq_words[12]),
            (fq_words[16], fq_words[17]),
            (fq_words[18], fq_words[19]),
            (fq_words[20], fq_words[21]),
            (fq_words[22], fq_words[23]),
        ];

        assert!(Fq2::ZERO.inverse().is_none());
        let mut i = 0;
        while i < 16 {
            let (a0, a1) = fq2_cases[i];
            let qa = Fq2::new(Fq::new_unchecked(BigInt(a0)), Fq::new_unchecked(BigInt(a1)));

            let (exp_s0, exp_s1) = fq2_square_ref(a0, a1);
            let (s0, s1) = rv64::fq2_square(&a0, &a1);
            assert!(limbs_lt_p(&s0) && limbs_lt_p(&s1));
            assert_eq!((s0, s1), (exp_s0, exp_s1));
            let (ms0, ms1) = rv64::fq2_mul(&a0, &a1, &a0, &a1);
            assert!(limbs_lt_p(&ms0) && limbs_lt_p(&ms1));
            assert_eq!((ms0, ms1), (exp_s0, exp_s1));
            let (mut s0_ip, mut s1_ip) = (a0, a1);
            rv64::fq2_square_in_place(&mut s0_ip, &mut s1_ip);
            assert!(limbs_lt_p(&s0_ip) && limbs_lt_p(&s1_ip));
            assert_eq!((s0_ip, s1_ip), (exp_s0, exp_s1));
            let qa_sq = qa.square();
            assert!(limbs_lt_p(&qa_sq.c0.0 .0) && limbs_lt_p(&qa_sq.c1.0 .0));
            assert_eq!((qa_sq.c0.0 .0, qa_sq.c1.0 .0), (exp_s0, exp_s1));
            let mut qa_sq_ip = qa;
            qa_sq_ip.square_in_place();
            assert!(limbs_lt_p(&qa_sq_ip.c0.0 .0) && limbs_lt_p(&qa_sq_ip.c1.0 .0));
            assert_eq!((qa_sq_ip.c0.0 .0, qa_sq_ip.c1.0 .0), (exp_s0, exp_s1));

            let qa_dbl = qa.double();
            assert!(limbs_lt_p(&qa_dbl.c0.0 .0) && limbs_lt_p(&qa_dbl.c1.0 .0));
            assert_eq!(
                (qa_dbl.c0.0 .0, qa_dbl.c1.0 .0),
                (add_mod(a0, a0), add_mod(a1, a1))
            );

            if qa.is_zero() {
                assert!(qa.inverse().is_none());
            } else {
                let qinv = qa.inverse().unwrap();
                assert!(limbs_lt_p(&qinv.c0.0 .0) && limbs_lt_p(&qinv.c1.0 .0));
                let prod = qa * qinv;
                assert!(limbs_lt_p(&prod.c0.0 .0) && limbs_lt_p(&prod.c1.0 .0));
                assert_eq!((prod.c0.0 .0, prod.c1.0 .0), (r_mod_p, [0; 6]));
            }

            let mut j = 0;
            while j < 16 {
                let (b0, b1) = fq2_cases[j];
                let qb = Fq2::new(Fq::new_unchecked(BigInt(b0)), Fq::new_unchecked(BigInt(b1)));

                let (exp_m0, exp_m1) = fq2_mul_ref(a0, a1, b0, b1);
                let (m0, m1) = rv64::fq2_mul(&a0, &a1, &b0, &b1);
                assert!(limbs_lt_p(&m0) && limbs_lt_p(&m1));
                assert_eq!((m0, m1), (exp_m0, exp_m1));
                let (mut m0_ip, mut m1_ip) = (a0, a1);
                rv64::fq2_mul_assign(&mut m0_ip, &mut m1_ip, &b0, &b1);
                assert!(limbs_lt_p(&m0_ip) && limbs_lt_p(&m1_ip));
                assert_eq!((m0_ip, m1_ip), (exp_m0, exp_m1));

                let qmul = qa * qb;
                assert!(limbs_lt_p(&qmul.c0.0 .0) && limbs_lt_p(&qmul.c1.0 .0));
                assert_eq!((qmul.c0.0 .0, qmul.c1.0 .0), (exp_m0, exp_m1));
                let mut qmul_ip = qa;
                qmul_ip *= qb;
                assert!(limbs_lt_p(&qmul_ip.c0.0 .0) && limbs_lt_p(&qmul_ip.c1.0 .0));
                assert_eq!((qmul_ip.c0.0 .0, qmul_ip.c1.0 .0), (exp_m0, exp_m1));

                let qadd = qa + qb;
                assert!(limbs_lt_p(&qadd.c0.0 .0) && limbs_lt_p(&qadd.c1.0 .0));
                assert_eq!(
                    (qadd.c0.0 .0, qadd.c1.0 .0),
                    (add_mod(a0, b0), add_mod(a1, b1))
                );
                let qsub = qa - qb;
                assert!(limbs_lt_p(&qsub.c0.0 .0) && limbs_lt_p(&qsub.c1.0 .0));
                assert_eq!(
                    (qsub.c0.0 .0, qsub.c1.0 .0),
                    (sub_mod(a0, b0), sub_mod(a1, b1))
                );

                j += 1;
            }
            i += 1;
        }

        // 5. Fq6 lazy-reduction kernels (fq6_mul, fq6_mul_by_12, fq6_mul_by_01).
        let carry_alt: [u64; 6] = [u64::MAX, 0, u64::MAX, 0, u64::MAX, 0x1a01_11ea_397f_e699];
        let borrow_alt: [u64; 6] = [0, u64::MAX, 0, u64::MAX, 0, 0x1a01_11ea_397f_e699];
        assert!(limbs_lt_p(&carry_alt) && limbs_lt_p(&borrow_alt));

        let check_fq6 = |a: [[u64; 6]; 6], b: [[u64; 6]; 6]| {
            let mut out = [[0u64; 6]; 6];
            let [o0, o1, o2, o3, o4, o5] = &mut out;
            rv64::fq6_mul(
                [o0, o1, o2, o3, o4, o5],
                [&a[0], &a[1], &a[2], &a[3], &a[4], &a[5]],
                [&b[0], &b[1], &b[2], &b[3], &b[4], &b[5]],
            );
            let exp = fq6_mul_ref(a, b);
            let mut lane = 0;
            while lane < 6 {
                assert!(limbs_lt_p(&out[lane]));
                assert_eq!(out[lane], exp[lane]);
                lane += 1;
            }

            let mut out12 = [[0u64; 6]; 6];
            let [o0, o1, o2, o3, o4, o5] = &mut out12;
            rv64::fq6_mul_by_12(
                [o0, o1, o2, o3, o4, o5],
                [&a[0], &a[1], &a[2], &a[3], &a[4], &a[5]],
                [&b[2], &b[3], &b[4], &b[5]],
            );
            let exp12 = fq6_mul_ref(a, [[0; 6], [0; 6], b[2], b[3], b[4], b[5]]);
            let mut lane = 0;
            while lane < 6 {
                assert!(limbs_lt_p(&out12[lane]));
                assert_eq!(out12[lane], exp12[lane]);
                lane += 1;
            }

            let mut out01 = [[0u64; 6]; 6];
            let [o0, o1, o2, o3, o4, o5] = &mut out01;
            rv64::fq6_mul_by_01(
                [o0, o1, o2, o3, o4, o5],
                [&a[0], &a[1], &a[2], &a[3], &a[4], &a[5]],
                [&b[0], &b[1], &b[2], &b[3]],
            );
            let exp01 = fq6_mul_ref(a, [b[0], b[1], b[2], b[3], [0; 6], [0; 6]]);
            let mut lane = 0;
            while lane < 6 {
                assert!(limbs_lt_p(&out01[lane]));
                assert_eq!(out01[lane], exp01[lane]);
                lane += 1;
            }
        };

        let fq6_extremes: [[[u64; 6]; 6]; 10] = [
            [[0; 6]; 6],
            [r_mod_p, [0; 6], [0; 6], [0; 6], [0; 6], [0; 6]],
            [p_minus_1; 6],
            [[0; 6], p_minus_1, [0; 6], p_minus_1, [0; 6], p_minus_1],
            [p_minus_1, [0; 6], p_minus_1, [0; 6], p_minus_1, [0; 6]],
            [[0; 6], p_minus_1, p_minus_1, [0; 6], [0; 6], p_minus_1],
            [
                p_minus_1, p_minus_2, p_minus_2, p_minus_1, p_minus_1, p_minus_2,
            ],
            [
                carry_alt, borrow_alt, carry_alt, borrow_alt, carry_alt, borrow_alt,
            ],
            [
                borrow_alt,
                carry_alt,
                p_minus_1,
                [1, 0, 0, 0, 0, 0],
                carry_alt,
                p_minus_2,
            ],
            [
                fq_words[9],
                fq_words[10],
                fq_words[11],
                fq_words[12],
                fq_words[13],
                fq_words[14],
            ],
        ];
        let mut i = 0;
        while i < fq6_extremes.len() {
            let mut j = 0;
            while j < fq6_extremes.len() {
                check_fq6(fq6_extremes[i], fq6_extremes[j]);
                j += 1;
            }
            i += 1;
        }
        let mut r_idx = 0;
        while r_idx < 16 {
            let a = [
                rand_reduced_limbs(&mut rng),
                rand_reduced_limbs(&mut rng),
                rand_reduced_limbs(&mut rng),
                rand_reduced_limbs(&mut rng),
                rand_reduced_limbs(&mut rng),
                rand_reduced_limbs(&mut rng),
            ];
            let b = [
                rand_reduced_limbs(&mut rng),
                rand_reduced_limbs(&mut rng),
                rand_reduced_limbs(&mut rng),
                rand_reduced_limbs(&mut rng),
                rand_reduced_limbs(&mut rng),
                rand_reduced_limbs(&mut rng),
            ];
            check_fq6(a, b);
            r_idx += 1;
        }

        // SAFETY: the host reserves the output aperture and trailing phase word.
        unsafe {
            write_volatile(OUTPUT_START as *mut u64, 0x424c_5331_3233_3831);
            write_volatile(PHASE as *mut u64, 0);
        }
        // SAFETY: selftest passed; jolt.success signals clean exit to the emulator.
        unsafe { asm!(".insn i 0x5b, 3, x0, x0, 0", options(nomem, nostack)) };
        loop {}
    }
}
