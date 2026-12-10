use crate::aliases;
use core::{fmt, iter, ops, str};
use derive_more::{Deref, DerefMut, From, Index, IndexMut, IntoIterator};
use hex::FromHex;

/// A byte array of fixed length (`[u8; N]`).
///
/// This type allows us to more tightly control serialization, deserialization.
/// rlp encoding, decoding, and other type-level attributes for fixed-length
/// byte arrays.
///
/// Users looking to prevent type-confusion between byte arrays of different
/// lengths should use the [`wrap_fixed_bytes!`](crate::wrap_fixed_bytes) macro
/// to create a new fixed-length byte array type.
#[derive(
    Clone, Copy, Eq, PartialOrd, Ord, Hash, Deref, DerefMut, From, Index, IndexMut, IntoIterator,
)]
#[cfg_attr(
    feature = "arbitrary",
    derive(arbitrary::Arbitrary, proptest_derive::Arbitrary)
)]
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
#[cfg_attr(feature = "diesel", derive(diesel::AsExpression, diesel::FromSqlRow))]
#[cfg_attr(feature = "diesel", diesel(sql_type = diesel::sql_types::Binary))]
#[cfg_attr(
    feature = "rkyv",
    derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)
)]
#[repr(transparent)]
pub struct FixedBytes<const N: usize>(#[into_iterator(owned, ref, ref_mut)] pub [u8; N]);

crate::impl_fb_traits!(FixedBytes<N>, N, const);

impl<const N: usize> PartialEq for FixedBytes<N> {
    #[inline(always)]
    fn eq(&self, other: &Self) -> bool {
        if N != 20 && N != 32 {
            return self.0 == other.0;
        }
        let a = self.0.as_ptr();
        let b = other.0.as_ptr();
        if (a as usize | b as usize) & 7 == 0 {
            for i in 0..N / 8 {
                // SAFETY: the guard proves alignment and every full word lies
                // inside the initialized byte array. Equality ignores byte order.
                unsafe {
                    if a.add(8 * i).cast::<u64>().read() != b.add(8 * i).cast::<u64>().read() {
                        return false;
                    }
                }
            }
            if N == 20 {
                // SAFETY: the final four bytes are in bounds and four-aligned.
                unsafe { a.add(16).cast::<u32>().read() == b.add(16).cast::<u32>().read() }
            } else {
                true
            }
        } else if N == 20 && (a as usize | b as usize) & 3 == 0 {
            // SAFETY: each array holds 20 initialized bytes and the guard
            // proves both pointers are four-aligned.
            unsafe { four_aligned_equality_20(a, b) }
        } else {
            unaligned_equality(&self.0, &other.0)
        }
    }
}

/// Equality of two 20-byte values whose pointers are both four-aligned.
///
/// Each side is read as three little-endian words holding bytes 0..8, 8..16
/// and 16..20, so the result is that of comparing the 20 bytes one by one.
///
/// # Safety
///
/// `a` and `b` must each point to 20 initialized bytes and be four-aligned.
#[inline(never)]
unsafe fn four_aligned_equality_20(a: *const u8, b: *const u8) -> bool {
    // SAFETY: forwarded from the caller.
    let (a0, a1, a2) = unsafe { four_aligned_words_20(a) };
    // SAFETY: forwarded from the caller.
    let (b0, b1, b2) = unsafe { four_aligned_words_20(b) };
    ((a0 ^ b0) | (a1 ^ b1) | (a2 ^ b2)) == 0
}

/// The 20 bytes at `p` as little-endian words: bytes 0..8, bytes 8..16 and,
/// zero-extended, bytes 16..20.
///
/// # Safety
///
/// `p` must point to 20 initialized bytes and be four-aligned.
#[inline(always)]
unsafe fn four_aligned_words_20(p: *const u8) -> (u64, u64, u64) {
    // SAFETY: `p` is four-aligned, so it is either eight-aligned or four past
    // an eight-aligned address. In the first case the doublewords at offsets 0
    // and 8 and the word at offset 16 are aligned. In the second the word at
    // offset 0 and the doublewords at offsets 4 and 12 are aligned. Either
    // way the three reads cover exactly bytes 0..20.
    unsafe {
        if p as usize & 7 == 0 {
            (
                u64::from_le(p.cast::<u64>().read()),
                u64::from_le(p.add(8).cast::<u64>().read()),
                u64::from(u32::from_le(p.add(16).cast::<u32>().read())),
            )
        } else {
            let low = u64::from(u32::from_le(p.cast::<u32>().read()));
            let middle = u64::from_le(p.add(4).cast::<u64>().read());
            let high = u64::from_le(p.add(12).cast::<u64>().read());
            (low | (middle << 32), (middle >> 32) | (high << 32), high >> 32)
        }
    }
}

#[inline(never)]
fn unaligned_equality<const N: usize>(a: &[u8; N], b: &[u8; N]) -> bool {
    debug_assert!(N == 20 || N == 32);
    let mut difference = 0u64;
    let mut offset = 0;
    while offset + 8 <= N {
        // SAFETY: each full chunk is inside the fixed byte arrays.
        unsafe {
            difference |=
                equality_word(a.as_ptr().add(offset), 8) ^ equality_word(b.as_ptr().add(offset), 8);
        }
        offset += 8;
    }
    if offset < N {
        // SAFETY: only Address has a tail here, exactly four bytes.
        unsafe {
            difference |= (equality_word(a.as_ptr().add(offset), 4)
                ^ equality_word(b.as_ptr().add(offset), 4))
                & 0xffff_ffff;
        }
    }
    difference == 0
}

/// The caller owns the next four or eight bytes. Guest loads reuse the
/// containing-word gather used by key hashing; native loads stay in bounds.
#[inline(always)]
unsafe fn equality_word(p: *const u8, n: usize) -> u64 {
    #[cfg(all(target_arch = "riscv64", feature = "map"))]
    {
        // SAFETY: the caller guarantees the live bytes, and Jolt maps their
        // containing words as required by the existing hashing gather.
        unsafe { crate::map::fixed::gather::load_le(p, n) }
    }
    #[cfg(not(all(target_arch = "riscv64", feature = "map")))]
    {
        // SAFETY: read_unaligned requires no alignment and reads exactly n bytes.
        unsafe {
            if n == 8 {
                p.cast::<u64>().read_unaligned().to_le()
            } else {
                u64::from(p.cast::<u32>().read_unaligned().to_le())
            }
        }
    }
}

impl<const N: usize> Default for FixedBytes<N> {
    #[inline]
    fn default() -> Self {
        Self::ZERO
    }
}

impl<const N: usize> Default for &FixedBytes<N> {
    #[inline]
    fn default() -> Self {
        &FixedBytes::ZERO
    }
}

impl<const N: usize> From<&[u8; N]> for FixedBytes<N> {
    #[inline]
    fn from(bytes: &[u8; N]) -> Self {
        Self(*bytes)
    }
}

impl<const N: usize> From<&mut [u8; N]> for FixedBytes<N> {
    #[inline]
    fn from(bytes: &mut [u8; N]) -> Self {
        Self(*bytes)
    }
}

/// Tries to create a `FixedBytes<N>` by copying from a slice `&[u8]`. Succeeds
/// if `slice.len() == N`.
impl<const N: usize> TryFrom<&[u8]> for FixedBytes<N> {
    type Error = core::array::TryFromSliceError;

    #[inline]
    fn try_from(slice: &[u8]) -> Result<Self, Self::Error> {
        <&Self>::try_from(slice).copied()
    }
}

/// Tries to create a `FixedBytes<N>` by copying from a mutable slice `&mut
/// [u8]`. Succeeds if `slice.len() == N`.
impl<const N: usize> TryFrom<&mut [u8]> for FixedBytes<N> {
    type Error = core::array::TryFromSliceError;

    #[inline]
    fn try_from(slice: &mut [u8]) -> Result<Self, Self::Error> {
        Self::try_from(&*slice)
    }
}

/// Tries to create a ref `FixedBytes<N>` by copying from a slice `&[u8]`.
/// Succeeds if `slice.len() == N`.
impl<'a, const N: usize> TryFrom<&'a [u8]> for &'a FixedBytes<N> {
    type Error = core::array::TryFromSliceError;

    #[inline]
    fn try_from(slice: &'a [u8]) -> Result<&'a FixedBytes<N>, Self::Error> {
        // SAFETY: `FixedBytes<N>` is `repr(transparent)` for `[u8; N]`
        <&[u8; N]>::try_from(slice).map(|array_ref| unsafe { core::mem::transmute(array_ref) })
    }
}

/// Tries to create a ref `FixedBytes<N>` by copying from a mutable slice `&mut
/// [u8]`. Succeeds if `slice.len() == N`.
impl<'a, const N: usize> TryFrom<&'a mut [u8]> for &'a mut FixedBytes<N> {
    type Error = core::array::TryFromSliceError;

    #[inline]
    fn try_from(slice: &'a mut [u8]) -> Result<&'a mut FixedBytes<N>, Self::Error> {
        // SAFETY: `FixedBytes<N>` is `repr(transparent)` for `[u8; N]`
        <&mut [u8; N]>::try_from(slice).map(|array_ref| unsafe { core::mem::transmute(array_ref) })
    }
}

// Ideally this would be:
// `impl<const N: usize> From<FixedBytes<N>> for Uint<N * 8>`
// `impl<const N: usize> From<Uint<N / 8>> for FixedBytes<N>`
macro_rules! fixed_bytes_uint_conversions {
    ($($int:ty => $fb:ty),* $(,)?) => {$(
        impl From<$int> for $fb {
            /// Converts a fixed-width unsigned integer into a fixed byte array
            /// by interpreting the bytes as big-endian.
            #[inline]
            fn from(value: $int) -> Self {
                Self(value.to_be_bytes())
            }
        }

        impl From<$fb> for $int {
            /// Converts a fixed byte array into a fixed-width unsigned integer
            /// by interpreting the bytes as big-endian.
            #[inline]
            fn from(value: $fb) -> Self {
                Self::from_be_bytes(value.0)
            }
        }

        const _: () = assert!(<$int>::BITS as usize == <$fb>::len_bytes() * 8);
    )*};
}

fixed_bytes_uint_conversions! {
    u8            => aliases::B8,
    aliases::U8   => aliases::B8,
    i8            => aliases::B8,
    aliases::I8   => aliases::B8,

    u16           => aliases::B16,
    aliases::U16  => aliases::B16,
    i16           => aliases::B16,
    aliases::I16  => aliases::B16,

    u32           => aliases::B32,
    aliases::U32  => aliases::B32,
    i32           => aliases::B32,
    aliases::I32  => aliases::B32,

    u64           => aliases::B64,
    aliases::U64  => aliases::B64,
    i64           => aliases::B64,
    aliases::I64  => aliases::B64,

    u128          => aliases::B128,
    aliases::U128 => aliases::B128,
    i128          => aliases::B128,
    aliases::I128 => aliases::B128,

    aliases::U160 => aliases::B160,
    aliases::I160 => aliases::B160,

    aliases::U256 => aliases::B256,
    aliases::I256 => aliases::B256,

    aliases::U512 => aliases::B512,
    aliases::I512 => aliases::B512,

}

impl<const N: usize> From<FixedBytes<N>> for [u8; N] {
    #[inline]
    fn from(s: FixedBytes<N>) -> Self {
        s.0
    }
}

impl<const N: usize> AsRef<[u8; N]> for FixedBytes<N> {
    #[inline]
    fn as_ref(&self) -> &[u8; N] {
        &self.0
    }
}

impl<const N: usize> AsMut<[u8; N]> for FixedBytes<N> {
    #[inline]
    fn as_mut(&mut self) -> &mut [u8; N] {
        &mut self.0
    }
}

impl<const N: usize> AsRef<[u8]> for FixedBytes<N> {
    #[inline]
    fn as_ref(&self) -> &[u8] {
        &self.0
    }
}

impl<const N: usize> AsMut<[u8]> for FixedBytes<N> {
    #[inline]
    fn as_mut(&mut self) -> &mut [u8] {
        &mut self.0
    }
}

impl<const N: usize> fmt::Debug for FixedBytes<N> {
    #[inline]
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.fmt_hex::<false>(f, true)
    }
}

impl<const N: usize> fmt::Display for FixedBytes<N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // If the alternate flag is NOT set, we write the full hex.
        if N <= 4 || !f.alternate() {
            return self.fmt_hex::<false>(f, true);
        }

        // If the alternate flag is set, we use middle-out compression.
        const SEP_LEN: usize = '…'.len_utf8();
        let mut buf = [0; 2 + 4 + SEP_LEN + 4];
        buf[0] = b'0';
        buf[1] = b'x';
        hex::encode_to_slice(&self.0[0..2], &mut buf[2..6]).unwrap();
        '…'.encode_utf8(&mut buf[6..]);
        hex::encode_to_slice(&self.0[N - 2..N], &mut buf[6 + SEP_LEN..]).unwrap();

        // SAFETY: always valid UTF-8
        f.write_str(unsafe { str::from_utf8_unchecked(&buf) })
    }
}

impl<const N: usize> fmt::LowerHex for FixedBytes<N> {
    #[inline]
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.fmt_hex::<false>(f, f.alternate())
    }
}

impl<const N: usize> fmt::UpperHex for FixedBytes<N> {
    #[inline]
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.fmt_hex::<true>(f, f.alternate())
    }
}

impl<const N: usize> ops::BitAndAssign for FixedBytes<N> {
    #[inline]
    fn bitand_assign(&mut self, rhs: Self) {
        *self &= &rhs;
    }
}

impl<const N: usize> ops::BitOrAssign for FixedBytes<N> {
    #[inline]
    fn bitor_assign(&mut self, rhs: Self) {
        *self |= &rhs;
    }
}

impl<const N: usize> ops::BitXorAssign for FixedBytes<N> {
    #[inline]
    fn bitxor_assign(&mut self, rhs: Self) {
        *self ^= &rhs;
    }
}

impl<const N: usize> ops::BitAndAssign<&Self> for FixedBytes<N> {
    #[inline]
    fn bitand_assign(&mut self, rhs: &Self) {
        iter::zip(self, rhs).for_each(|(a, b)| *a &= *b);
    }
}

impl<const N: usize> ops::BitOrAssign<&Self> for FixedBytes<N> {
    #[inline]
    fn bitor_assign(&mut self, rhs: &Self) {
        iter::zip(self, rhs).for_each(|(a, b)| *a |= *b);
    }
}

impl<const N: usize> ops::BitXorAssign<&Self> for FixedBytes<N> {
    #[inline]
    fn bitxor_assign(&mut self, rhs: &Self) {
        iter::zip(self, rhs).for_each(|(a, b)| *a ^= *b);
    }
}

impl<const N: usize> ops::BitAnd for FixedBytes<N> {
    type Output = Self;

    #[inline]
    fn bitand(mut self, rhs: Self) -> Self::Output {
        self &= &rhs;
        self
    }
}

impl<const N: usize> ops::BitOr for FixedBytes<N> {
    type Output = Self;

    #[inline]
    fn bitor(mut self, rhs: Self) -> Self::Output {
        self |= &rhs;
        self
    }
}

impl<const N: usize> ops::BitXor for FixedBytes<N> {
    type Output = Self;

    #[inline]
    fn bitxor(mut self, rhs: Self) -> Self::Output {
        self ^= &rhs;
        self
    }
}

impl<const N: usize> ops::BitAnd<&Self> for FixedBytes<N> {
    type Output = Self;

    #[inline]
    fn bitand(mut self, rhs: &Self) -> Self::Output {
        self &= rhs;
        self
    }
}

impl<const N: usize> ops::BitOr<&Self> for FixedBytes<N> {
    type Output = Self;

    #[inline]
    fn bitor(mut self, rhs: &Self) -> Self::Output {
        self |= rhs;
        self
    }
}

impl<const N: usize> ops::BitXor<&Self> for FixedBytes<N> {
    type Output = Self;

    #[inline]
    fn bitxor(mut self, rhs: &Self) -> Self::Output {
        self ^= rhs;
        self
    }
}

impl<const N: usize> ops::Not for FixedBytes<N> {
    type Output = Self;

    #[inline]
    fn not(mut self) -> Self::Output {
        self.iter_mut().for_each(|byte| *byte = !*byte);
        self
    }
}

impl<const N: usize> str::FromStr for FixedBytes<N> {
    type Err = hex::FromHexError;

    #[inline]
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::from_hex(s)
    }
}

#[cfg(feature = "rand")]
impl<const N: usize> rand::distr::Distribution<FixedBytes<N>> for rand::distr::StandardUniform {
    #[inline]
    fn sample<R: rand::Rng + ?Sized>(&self, rng: &mut R) -> FixedBytes<N> {
        FixedBytes::random_with(rng)
    }
}

impl<const N: usize> FixedBytes<N> {
    /// Array of Zero bytes.
    pub const ZERO: Self = Self([0u8; N]);

    /// Wraps the given byte array in [`FixedBytes`].
    #[inline]
    pub const fn new(bytes: [u8; N]) -> Self {
        Self(bytes)
    }

    /// Creates a new [`FixedBytes`] with the last byte set to `x`.
    #[inline]
    pub const fn with_last_byte(x: u8) -> Self {
        let mut bytes = [0u8; N];
        if N > 0 {
            bytes[N - 1] = x;
        }
        Self(bytes)
    }

    /// Creates a new [`FixedBytes`] where all bytes are set to `byte`.
    #[inline]
    pub const fn repeat_byte(byte: u8) -> Self {
        Self([byte; N])
    }

    /// Returns the size of this byte array (`N`).
    #[inline(always)]
    pub const fn len_bytes() -> usize {
        N
    }

    /// Creates a new [`FixedBytes`] with the default cryptographic random number generator.
    ///
    /// This is `rand::thread_rng` if the "rand" and "std" features are enabled, otherwise
    /// it uses `getrandom::getrandom`. Both are cryptographically secure.
    #[cfg(feature = "getrandom")]
    #[inline]
    #[track_caller]
    pub fn random() -> Self {
        let mut bytes = Self::ZERO;
        bytes.randomize();
        bytes
    }

    /// Tries to create a new [`FixedBytes`] with the default cryptographic random number
    /// generator.
    ///
    /// See [`random`](Self::random) for more details.
    #[cfg(feature = "getrandom")]
    #[inline]
    pub fn try_random() -> Result<Self, getrandom::Error> {
        let mut bytes = Self::ZERO;
        bytes.try_randomize()?;
        Ok(bytes)
    }

    /// Creates a new [`FixedBytes`] with the given random number generator.
    ///
    /// See [`random`](Self::random) for more details.
    #[cfg(feature = "rand")]
    #[inline]
    #[doc(alias = "random_using")]
    pub fn random_with<R: rand::RngCore + ?Sized>(rng: &mut R) -> Self {
        let mut bytes = Self::ZERO;
        bytes.randomize_with(rng);
        bytes
    }

    /// Tries to create a new [`FixedBytes`] with the given random number generator.
    #[cfg(feature = "rand")]
    #[inline]
    pub fn try_random_with<R: rand::TryRngCore + ?Sized>(rng: &mut R) -> Result<Self, R::Error> {
        let mut bytes = Self::ZERO;
        bytes.try_randomize_with(rng)?;
        Ok(bytes)
    }

    /// Fills this [`FixedBytes`] with the default cryptographic random number generator.
    ///
    /// See [`random`](Self::random) for more details.
    #[cfg(feature = "getrandom")]
    #[inline]
    #[track_caller]
    pub fn randomize(&mut self) {
        self.try_randomize()
            .unwrap_or_else(|e| panic!("failed to fill with random bytes: {e}"));
    }

    /// Tries to fill this [`FixedBytes`] with the default cryptographic random number
    /// generator.
    ///
    /// See [`random`](Self::random) for more details.
    #[inline]
    #[cfg(feature = "getrandom")]
    pub fn try_randomize(&mut self) -> Result<(), getrandom::Error> {
        #[cfg(all(feature = "rand", feature = "std"))]
        {
            self.randomize_with(&mut rand::rng());
            Ok(())
        }
        #[cfg(not(all(feature = "rand", feature = "std")))]
        {
            getrandom::fill(&mut self.0)
        }
    }

    /// Fills this [`FixedBytes`] with the given random number generator.
    #[cfg(feature = "rand")]
    #[inline]
    #[doc(alias = "randomize_using")]
    pub fn randomize_with<R: rand::RngCore + ?Sized>(&mut self, rng: &mut R) {
        rng.fill_bytes(&mut self.0);
    }

    /// Tries to fill this [`FixedBytes`] with the given random number generator.
    #[inline]
    #[cfg(feature = "rand")]
    pub fn try_randomize_with<R: rand::TryRngCore + ?Sized>(
        &mut self,
        rng: &mut R,
    ) -> Result<(), R::Error> {
        rng.try_fill_bytes(&mut self.0)
    }

    /// Concatenate two `FixedBytes`.
    ///
    /// Due to constraints in the language, the user must specify the value of
    /// the output size `Z`.
    ///
    /// # Panics
    ///
    /// Panics if `Z` is not equal to `N + M`.
    pub const fn concat_const<const M: usize, const Z: usize>(
        self,
        other: FixedBytes<M>,
    ) -> FixedBytes<Z> {
        assert!(
            N + M == Z,
            "Output size `Z` must equal the sum of the input sizes `N` and `M`"
        );

        let mut result = [0u8; Z];
        let mut i = 0;
        while i < Z {
            result[i] = if i >= N { other.0[i - N] } else { self.0[i] };
            i += 1;
        }
        FixedBytes(result)
    }

    /// Create a new [`FixedBytes`] from the given slice `src`.
    ///
    /// For a fallible version, use the `TryFrom<&[u8]>` implementation.
    ///
    /// # Note
    ///
    /// The given bytes are interpreted in big endian order.
    ///
    /// # Panics
    ///
    /// If the length of `src` and the number of bytes in `Self` do not match.
    #[inline]
    #[track_caller]
    pub fn from_slice(src: &[u8]) -> Self {
        match Self::try_from(src) {
            Ok(x) => x,
            Err(_) => panic!(
                "cannot convert a slice of length {} to FixedBytes<{N}>",
                src.len()
            ),
        }
    }

    /// Create a new [`FixedBytes`] from the given slice `src`, left-padding it
    /// with zeroes if necessary.
    ///
    /// # Note
    ///
    /// The given bytes are interpreted in big endian order.
    ///
    /// # Panics
    ///
    /// Panics if `src.len() > N`.
    #[inline]
    #[track_caller]
    pub fn left_padding_from(value: &[u8]) -> Self {
        let len = value.len();
        assert!(
            len <= N,
            "slice is too large. Expected <={N} bytes, got {len}"
        );
        let mut bytes = Self::ZERO;
        bytes[N - len..].copy_from_slice(value);
        bytes
    }

    /// Create a new [`FixedBytes`] from the given slice `src`, right-padding it
    /// with zeroes if necessary.
    ///
    /// # Note
    ///
    /// The given bytes are interpreted in big endian order.
    ///
    /// # Panics
    ///
    /// Panics if `src.len() > N`.
    #[inline]
    #[track_caller]
    pub fn right_padding_from(value: &[u8]) -> Self {
        let len = value.len();
        assert!(
            len <= N,
            "slice is too large. Expected <={N} bytes, got {len}"
        );
        let mut bytes = Self::ZERO;
        bytes[..len].copy_from_slice(value);
        bytes
    }

    /// Returns a slice containing the entire array. Equivalent to `&s[..]`.
    #[inline]
    pub const fn as_slice(&self) -> &[u8] {
        &self.0
    }

    /// Returns a mutable slice containing the entire array. Equivalent to
    /// `&mut s[..]`.
    #[inline]
    pub const fn as_mut_slice(&mut self) -> &mut [u8] {
        &mut self.0
    }

    /// Returns `true` if all bits set in `self` are also set in `b`.
    #[inline]
    pub fn covers(&self, other: &Self) -> bool {
        iter::zip(self, other).fold(0, |acc, (a, b)| acc | (b & !a)) == 0
    }

    /// Returns `true` if all bits set in `self` are also set in `b`.
    pub const fn const_covers(self, other: Self) -> bool {
        // (self & other) == other
        other.const_eq(&self.bit_and(other))
    }

    /// Compile-time equality. NOT constant-time equality.
    pub const fn const_eq(&self, other: &Self) -> bool {
        let mut i = 0;
        while i < N {
            if self.0[i] != other.0[i] {
                return false;
            }
            i += 1;
        }
        true
    }

    /// Returns `true` if no bits are set.
    #[inline]
    pub fn is_zero(&self) -> bool {
        *self == Self::ZERO
    }

    /// Returns `true` if no bits are set.
    #[inline]
    pub const fn const_is_zero(&self) -> bool {
        self.const_eq(&Self::ZERO)
    }

    /// Computes the bitwise AND of two `FixedBytes`.
    pub const fn bit_and(self, rhs: Self) -> Self {
        let mut ret = Self::ZERO;
        let mut i = 0;
        while i < N {
            ret.0[i] = self.0[i] & rhs.0[i];
            i += 1;
        }
        ret
    }

    /// Computes the bitwise OR of two `FixedBytes`.
    pub const fn bit_or(self, rhs: Self) -> Self {
        let mut ret = Self::ZERO;
        let mut i = 0;
        while i < N {
            ret.0[i] = self.0[i] | rhs.0[i];
            i += 1;
        }
        ret
    }

    /// Computes the bitwise XOR of two `FixedBytes`.
    pub const fn bit_xor(self, rhs: Self) -> Self {
        let mut ret = Self::ZERO;
        let mut i = 0;
        while i < N {
            ret.0[i] = self.0[i] ^ rhs.0[i];
            i += 1;
        }
        ret
    }

    fn fmt_hex<const UPPER: bool>(&self, f: &mut fmt::Formatter<'_>, prefix: bool) -> fmt::Result {
        let mut buf = hex::Buffer::<N, true>::new();
        let s = if UPPER {
            buf.format_upper(self)
        } else {
            buf.format(self)
        };
        // SAFETY: The buffer is guaranteed to be at least 2 bytes in length.
        f.write_str(unsafe { s.get_unchecked((!prefix as usize) * 2..) })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn word_equality_handles_every_alignment() {
        fn check<const N: usize>() {
            let mut rng = 0x914e_6c2a_31f0_992bu64;
            for aoff in 0..8 {
                for boff in 0..8 {
                    let mut a = [0u8; 80];
                    let mut b = [0u8; 80];
                    for i in 0..N {
                        rng ^= rng << 13;
                        rng ^= rng >> 7;
                        rng ^= rng << 17;
                        a[aoff + i] = rng as u8;
                        b[boff + i] = rng as u8;
                    }
                    for mismatch in 0..=N {
                        if mismatch < N {
                            b[boff + mismatch] ^= 0x80;
                        }
                        // SAFETY: FixedBytes is transparent over an alignment-one
                        // byte array. Both complete arrays fit inside their buffers.
                        let (left, right) = unsafe {
                            (
                                &*a.as_ptr().add(aoff).cast::<FixedBytes<N>>(),
                                &*b.as_ptr().add(boff).cast::<FixedBytes<N>>(),
                            )
                        };
                        let reference = left.0.iter().zip(&right.0).all(|(x, y)| x == y);
                        assert_eq!(left == right, reference);
                        if mismatch < N {
                            b[boff + mismatch] ^= 0x80;
                        }
                    }
                }
            }
        }
        check::<20>();
        check::<32>();
    }

    #[test]
    fn word_equality_matches_byte_reference() {
        fn check<const N: usize>() {
            let mut rng = 0x42d9_a173_6fe5_b029u64;
            for _ in 0..128 {
                let mut a = [0u8; N];
                for byte in &mut a {
                    rng ^= rng << 13;
                    rng ^= rng >> 7;
                    rng ^= rng << 17;
                    *byte = rng as u8;
                }
                for index in 0..=N {
                    let mut b = a;
                    if index < N {
                        b[index] ^= 1;
                    }
                    assert_eq!(
                        FixedBytes(a) == FixedBytes(b),
                        a.iter().zip(&b).all(|(x, y)| x == y)
                    );
                }
            }
        }
        check::<0>();
        check::<1>();
        check::<20>();
        check::<32>();
        check::<33>();
    }

    #[test]
    fn four_aligned_equality_matches_byte_reference() {
        #[repr(align(8))]
        struct Words([u8; 32]);

        for aoff in [0, 4] {
            for boff in [0, 4] {
                let mut a = Words([0x3c; 32]);
                let mut b = Words([0xc3; 32]);
                for i in 0..20 {
                    let value = (i as u8).wrapping_mul(41).wrapping_add(5);
                    a.0[aoff + i] = value;
                    b.0[boff + i] = value;
                }
                for index in 0..=20 {
                    for bit in 0..8 {
                        if index < 20 {
                            b.0[boff + index] ^= 1 << bit;
                        }
                        // SAFETY: FixedBytes is transparent over an alignment-one
                        // byte array. Both complete arrays fit inside their buffers.
                        let (left, right) = unsafe {
                            (
                                &*a.0.as_ptr().add(aoff).cast::<FixedBytes<20>>(),
                                &*b.0.as_ptr().add(boff).cast::<FixedBytes<20>>(),
                            )
                        };
                        assert_eq!(left == right, index == 20, "{aoff} {boff} {index} {bit}");
                        assert_eq!(right == left, index == 20, "{boff} {aoff} {index} {bit}");
                        if index < 20 {
                            b.0[boff + index] ^= 1 << bit;
                        }
                    }
                }
            }
        }
    }

    macro_rules! test_fmt {
        ($($fmt:literal, $hex:literal => $expected:literal;)+) => {$(
            assert_eq!(
                format!($fmt, fixed_bytes!($hex)),
                $expected
            );
        )+};
    }

    #[test]
    fn concat_const() {
        const A: FixedBytes<2> = fixed_bytes!("0x0123");
        const B: FixedBytes<2> = fixed_bytes!("0x4567");
        const EXPECTED: FixedBytes<4> = fixed_bytes!("0x01234567");
        const ACTUAL: FixedBytes<4> = A.concat_const(B);

        assert_eq!(ACTUAL, EXPECTED);
    }

    #[test]
    fn display() {
        test_fmt! {
            "{}", "0123456789abcdef" => "0x0123456789abcdef";
            "{:#}", "0123" => "0x0123";
            "{:#}", "01234567" => "0x01234567";
            "{:#}", "0123456789" => "0x0123…6789";
        }
    }

    #[test]
    fn debug() {
        test_fmt! {
            "{:?}", "0123456789abcdef" => "0x0123456789abcdef";
            "{:#?}", "0123456789abcdef" => "0x0123456789abcdef";
        }
    }

    #[test]
    fn lower_hex() {
        test_fmt! {
            "{:x}", "0123456789abcdef" => "0123456789abcdef";
            "{:#x}", "0123456789abcdef" => "0x0123456789abcdef";
        }
    }

    #[test]
    fn upper_hex() {
        test_fmt! {
            "{:X}", "0123456789abcdef" => "0123456789ABCDEF";
            "{:#X}", "0123456789abcdef" => "0x0123456789ABCDEF";
        }
    }

    #[test]
    fn left_padding_from() {
        assert_eq!(
            FixedBytes::<4>::left_padding_from(&[0x01, 0x23]),
            fixed_bytes!("0x00000123")
        );

        assert_eq!(
            FixedBytes::<4>::left_padding_from(&[0x01, 0x23, 0x45, 0x67]),
            fixed_bytes!("0x01234567")
        );
    }

    #[test]
    #[should_panic(expected = "slice is too large. Expected <=4 bytes, got 5")]
    fn left_padding_from_too_large() {
        FixedBytes::<4>::left_padding_from(&[0x01, 0x23, 0x45, 0x67, 0x89]);
    }

    #[test]
    fn right_padding_from() {
        assert_eq!(
            FixedBytes::<4>::right_padding_from(&[0x01, 0x23]),
            fixed_bytes!("0x01230000")
        );

        assert_eq!(
            FixedBytes::<4>::right_padding_from(&[0x01, 0x23, 0x45, 0x67]),
            fixed_bytes!("0x01234567")
        );
    }

    #[test]
    #[should_panic(expected = "slice is too large. Expected <=4 bytes, got 5")]
    fn right_padding_from_too_large() {
        FixedBytes::<4>::right_padding_from(&[0x01, 0x23, 0x45, 0x67, 0x89]);
    }
}
