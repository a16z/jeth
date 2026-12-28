// Feature-selected counterpart of MontBackend's FpConfig implementation.
// Keep the stock implementation's source locations fixed: ThinLTO includes
// them in its module hash, even when the final machine code is identical.
// Only multiply, square, sum_of_products and inverse differ from the stock path.
// Rust 1.99.1 also encodes global source-byte offsets in imported inline asm.
// The condensed stock sum_of_products comment balances the added declarations
// across lib.rs, montgomery_backend.rs and quadratic_extension.rs. Keep their
// combined byte length and stock code line positions fixed to reproduce the
// complete feature-off ELF, including ThinLTO symbol names.

#[cfg(all(feature = "xbigint-bn254", any(target_arch = "riscv64", feature = "std")))]
impl<T: MontConfig<N>, const N: usize> MontBackend<T, N> {
    const XBIGINT_BN254_FQ: bool = crate::xbigint_bn254::is_modulus(&T::MODULUS.0);

    #[inline(always)]
    fn xbigint_bn254_active() -> bool {
        Self::XBIGINT_BN254_FQ && crate::xbigint_bn254::enabled()
    }
}

impl<T: MontConfig<N>, const N: usize> FpConfig<N> for MontBackend<T, N> {
    /// The modulus of the field.
    const MODULUS: crate::BigInt<N> = T::MODULUS;

    #[cfg(not(feature = "jolt-bls12-381-inline"))]
    const BLS12_381_FQ_SW: bool = N == 6 && crate::bls12_381_sw::is_modulus(&T::MODULUS.0);

    /// A multiplicative generator of the field.
    /// `Self::GENERATOR` is an element having multiplicative order
    /// `Self::MODULUS - 1`.
    const GENERATOR: Fp<Self, N> = T::GENERATOR;

    /// Additive identity of the field, i.e. the element `e`
    /// such that, for all elements `f` of the field, `e + f = f`.
    const ZERO: Fp<Self, N> = Fp::new_unchecked(BigInt([0u64; N]));

    /// Multiplicative identity of the field, i.e. the element `e`
    /// such that, for all elements `f` of the field, `e * f = f`.
    const ONE: Fp<Self, N> = Fp::new_unchecked(T::R);

    const TWO_ADICITY: u32 = Self::MODULUS.two_adic_valuation();
    const TWO_ADIC_ROOT_OF_UNITY: Fp<Self, N> = T::TWO_ADIC_ROOT_OF_UNITY;
    const SMALL_SUBGROUP_BASE: Option<u32> = T::SMALL_SUBGROUP_BASE;
    const SMALL_SUBGROUP_BASE_ADICITY: Option<u32> = T::SMALL_SUBGROUP_BASE_ADICITY;
    const LARGE_SUBGROUP_ROOT_OF_UNITY: Option<Fp<Self, N>> = T::LARGE_SUBGROUP_ROOT_OF_UNITY;
    const SQRT_PRECOMP: Option<crate::SqrtPrecomputation<Fp<Self, N>>> = T::SQRT_PRECOMP;

    #[inline]
    fn add_assign(a: &mut Fp<Self, N>, b: &Fp<Self, N>) {
        #[cfg(all(target_arch = "riscv64", not(feature = "jolt-bls12-381-inline")))]
        if Self::BLS12_381_FQ_SW && crate::bls12_381_sw::fp_add_assign(a, b) {
            return;
        }
        T::add_assign(a, b)
    }

    #[inline]
    fn sub_assign(a: &mut Fp<Self, N>, b: &Fp<Self, N>) {
        #[cfg(all(target_arch = "riscv64", not(feature = "jolt-bls12-381-inline")))]
        if Self::BLS12_381_FQ_SW && crate::bls12_381_sw::fp_sub_assign(a, b) {
            return;
        }
        T::sub_assign(a, b)
    }

    #[inline]
    fn double_in_place(a: &mut Fp<Self, N>) {
        #[cfg(all(target_arch = "riscv64", not(feature = "jolt-bls12-381-inline")))]
        if Self::BLS12_381_FQ_SW && crate::bls12_381_sw::fp_double_in_place(a) {
            return;
        }
        T::double_in_place(a)
    }

    #[inline]
    fn neg_in_place(a: &mut Fp<Self, N>) {
        #[cfg(all(target_arch = "riscv64", not(feature = "jolt-bls12-381-inline")))]
        if Self::BLS12_381_FQ_SW && crate::bls12_381_sw::fp_neg_in_place(a) {
            return;
        }
        T::neg_in_place(a)
    }

    /// This modular multiplication algorithm uses Montgomery
    /// reduction for efficient implementation. It also additionally
    /// uses the "no-carry optimization" outlined
    /// [here](https://hackmd.io/@zkteam/modular_multiplication) if
    /// `P::MODULUS` has (a) a non-zero MSB, and (b) at least one
    /// zero bit in the rest of the modulus.
    #[inline]
    fn mul_assign(a: &mut Fp<Self, N>, b: &Fp<Self, N>) {
        #[cfg(all(feature = "xbigint-bn254", any(target_arch = "riscv64", feature = "std")))]
        if Self::xbigint_bn254_active() {
            a.0 = crate::xbigint_bn254::mont_mul(&a.0, &b.0);
            return;
        }
        #[cfg(all(
            target_arch = "riscv64",
            feature = "jolt-bn254-inline",
            not(feature = "xbigint-bn254")
        ))]
        if Self::JOLT_BN254_FQ {
            return crate::jolt_bn254::mul_assign(a, b);
        }
        #[cfg(all(target_arch = "riscv64", feature = "jolt-bls12-381-inline"))]
        if Self::JOLT_BLS12_381_FQ {
            return crate::jolt_bls12_381::mul_assign(a, b);
        }
        #[cfg(all(target_arch = "riscv64", not(feature = "jolt-bls12-381-inline")))]
        if Self::BLS12_381_FQ_SW && crate::bls12_381_sw::fp_mul_assign(a, b) {
            return;
        }
        T::mul_assign(a, b)
    }

    #[inline]
    fn sum_of_products<const M: usize>(a: &[Fp<Self, N>; M], b: &[Fp<Self, N>; M]) -> Fp<Self, N> {
        #[cfg(all(feature = "xbigint-bn254", any(target_arch = "riscv64", feature = "std")))]
        if Self::xbigint_bn254_active() {
            return crate::xbigint_bn254::sum_of_products(a, b);
        }
        #[cfg(all(
            target_arch = "riscv64",
            feature = "jolt-bn254-inline",
            not(feature = "xbigint-bn254")
        ))]
        if Self::JOLT_BN254_FQ && M == 2 {
            return crate::jolt_bn254::sum_of_products_2(a, b);
        }
        #[cfg(all(target_arch = "riscv64", feature = "jolt-bls12-381-inline"))]
        if Self::JOLT_BLS12_381_FQ && M == 2 {
            return crate::jolt_bls12_381::sum_of_products_2(a, b);
        }
        #[cfg(all(target_arch = "riscv64", not(feature = "jolt-bls12-381-inline")))]
        if Self::BLS12_381_FQ_SW && M == 2 {
            if let Some(res) = crate::bls12_381_sw::fp_sum_of_products_2(a, b) {
                return res;
            }
        }
        T::sum_of_products(a, b)
    }

    #[inline]
    #[allow(unused_braces, clippy::absurd_extreme_comparisons)]
    fn square_in_place(a: &mut Fp<Self, N>) {
        #[cfg(all(feature = "xbigint-bn254", any(target_arch = "riscv64", feature = "std")))]
        if Self::xbigint_bn254_active() {
            a.0 = crate::xbigint_bn254::mont_mul(&a.0, &a.0);
            return;
        }
        #[cfg(all(target_arch = "riscv64", not(feature = "jolt-bls12-381-inline")))]
        if Self::BLS12_381_FQ_SW && crate::bls12_381_sw::fp_square_in_place(a) {
            return;
        }
        T::square_in_place(a)
    }

    #[inline]
    fn inverse(a: &Fp<Self, N>) -> Option<Fp<Self, N>> {
        #[cfg(all(feature = "xbigint-bn254", any(target_arch = "riscv64", feature = "std")))]
        if Self::xbigint_bn254_active() {
            return crate::xbigint_bn254::mont_inverse(&a.0, &T::R2).map(Fp::new_unchecked);
        }
        #[cfg(not(feature = "jolt-bls12-381-inline"))]
        if Self::BLS12_381_FQ_SW {
            return crate::bls12_381_sw::inverse(a);
        }
        T::inverse(a)
    }

    #[inline]
    fn from_bigint(r: BigInt<N>) -> Option<Fp<Self, N>> {
        T::from_bigint(r)
    }

    #[inline]
    #[allow(clippy::modulo_one)]
    fn into_bigint(a: Fp<Self, N>) -> BigInt<N> {
        #[cfg(all(target_arch = "riscv64", not(feature = "jolt-bls12-381-inline")))]
        if Self::BLS12_381_FQ_SW {
            if let Some(res) = crate::bls12_381_sw::fp_into_bigint(a) {
                return res;
            }
        }
        T::into_bigint(a)
    }
}
