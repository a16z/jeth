//! `memcpy`, `memmove`, `memset`, `memcmp` and `bcmp` on 8-byte words. Under Zicclsm an
//! unaligned load or store is one instruction, so each call touches exactly its
//! byte range: a run of at least 8 bytes takes one unaligned word at each end,
//! which may overlap the aligned middle, and the middle loops store to aligned
//! destination words. `compiler_builtins` copies byte by byte below 16 bytes
//! and shifts words together when source and destination alignments differ.

use crate::word::{load, load1, load2, load4, store, store1, store2, store4};

/// Bytes from `p` to the next 8-byte boundary, 0 if `p` is aligned.
#[inline(always)]
fn to_boundary(p: *const u8) -> usize {
    (p as usize).wrapping_neg() & 7
}

/// Copies `n` bytes between non-overlapping ranges.
#[inline(always)]
pub(crate) unsafe fn copy(dst: *mut u8, src: *const u8, n: usize) {
    // SAFETY (whole body): `dst` and `src` are valid for `n` bytes and do not
    // overlap, so every access below stays inside them and later loads read
    // bytes no earlier store has changed.
    unsafe {
        if n < 8 {
            if n >= 4 {
                let (head, tail) = (load4::<0>(src), load4::<0>(src.add(n - 4)));
                store4::<0>(dst, head);
                store4::<0>(dst.add(n - 4), tail);
            } else if n >= 2 {
                let (head, tail) = (load2::<0>(src), load2::<0>(src.add(n - 2)));
                store2::<0>(dst, head);
                store2::<0>(dst.add(n - 2), tail);
            } else if n == 1 {
                store1::<0>(dst, load1::<0>(src));
            }
            return;
        }
        let skip = to_boundary(dst);
        if skip != 0 {
            store::<0>(dst, load::<0>(src));
        }
        let (mut d, mut s) = (dst.add(skip), src.add(skip));
        let body = n - skip;
        for _ in 0..body / 32 {
            let (a, b, c, e) = (load::<0>(s), load::<8>(s), load::<16>(s), load::<24>(s));
            store::<0>(d, a);
            store::<8>(d, b);
            store::<16>(d, c);
            store::<24>(d, e);
            (d, s) = (d.add(32), s.add(32));
        }
        for _ in 0..body % 32 / 8 {
            store::<0>(d, load::<0>(s));
            (d, s) = (d.add(8), s.add(8));
        }
        if !body.is_multiple_of(8) {
            store::<0>(dst.add(n - 8), load::<0>(src.add(n - 8)));
        }
    }
}

/// Fills `n` bytes at `dst` with `byte`.
#[inline(always)]
pub(crate) unsafe fn fill(dst: *mut u8, byte: u8, n: usize) {
    let v = u64::from(byte) * 0x0101_0101_0101_0101;
    // SAFETY (whole body): `dst` is valid for `n` bytes.
    unsafe {
        if n < 8 {
            if n >= 4 {
                store4::<0>(dst, v);
                store4::<0>(dst.add(n - 4), v);
            } else if n >= 2 {
                store2::<0>(dst, v);
                store2::<0>(dst.add(n - 2), v);
            } else if n == 1 {
                store1::<0>(dst, v);
            }
            return;
        }
        let skip = to_boundary(dst);
        if skip != 0 {
            store::<0>(dst, v);
        }
        let mut d = dst.add(skip);
        let body = n - skip;
        for _ in 0..body / 32 {
            store::<0>(d, v);
            store::<8>(d, v);
            store::<16>(d, v);
            store::<24>(d, v);
            d = d.add(32);
        }
        for _ in 0..body % 32 / 8 {
            store::<0>(d, v);
            d = d.add(8);
        }
        if !body.is_multiple_of(8) {
            store::<0>(dst.add(n - 8), v);
        }
    }
}

/// Copies `n` bytes between ranges that may overlap. Each step reads its
/// word or byte before writing it, and the write never lands on source bytes
/// a later step still reads: forward when `dst` precedes `src`, backward
/// otherwise.
#[inline(always)]
pub(crate) unsafe fn copy_overlapping(dst: *mut u8, src: *const u8, n: usize) {
    if (dst as usize).wrapping_sub(src as usize) >= n
        && (src as usize).wrapping_sub(dst as usize) >= n
    {
        // SAFETY: the ranges are disjoint.
        return unsafe { copy(dst, src, n) };
    }
    // SAFETY (whole body): both ranges are valid for `n` bytes.
    unsafe {
        if (dst as usize) < (src as usize) {
            let (mut d, mut s) = (dst, src);
            for _ in 0..n / 8 {
                store::<0>(d, load::<0>(s));
                (d, s) = (d.add(8), s.add(8));
            }
            for _ in 0..n % 8 {
                store1::<0>(d, load1::<0>(s));
                (d, s) = (d.add(1), s.add(1));
            }
        } else {
            let (mut d, mut s) = (dst.add(n), src.add(n));
            for _ in 0..n / 8 {
                (d, s) = (d.sub(8), s.sub(8));
                store::<0>(d, load::<0>(s));
            }
            for _ in 0..n % 8 {
                (d, s) = (d.sub(1), s.sub(1));
                store1::<0>(d, load1::<0>(s));
            }
        }
    }
}

/// The first byte difference within an 8-byte window, as `memcmp` reports it.
#[inline(never)]
unsafe fn window_order(a: *const u8, b: *const u8) -> i32 {
    for i in 0..8 {
        // SAFETY: the caller passes two readable 8-byte windows.
        let (x, y) = unsafe { (load1::<0>(a.add(i)), load1::<0>(b.add(i))) };
        if x != y {
            return x as i32 - y as i32;
        }
    }
    0
}

/// `memcmp` over `n` bytes. Overlapping the last window with the previous
/// one is safe: its first difference is still the first difference overall.
#[inline(always)]
pub(crate) unsafe fn compare(a: *const u8, b: *const u8, n: usize) -> i32 {
    // SAFETY (whole body): `a` and `b` are readable for `n` bytes.
    unsafe {
        if n < 8 {
            for i in 0..n {
                let (x, y) = (load1::<0>(a.add(i)), load1::<0>(b.add(i)));
                if x != y {
                    return x as i32 - y as i32;
                }
            }
            return 0;
        }
        let (mut p, mut q) = (a, b);
        for _ in 0..n / 8 {
            if load::<0>(p) != load::<0>(q) {
                return window_order(p, q);
            }
            (p, q) = (p.add(8), q.add(8));
        }
        if !n.is_multiple_of(8) && load::<0>(a.add(n - 8)) != load::<0>(b.add(n - 8)) {
            return window_order(a.add(n - 8), b.add(n - 8));
        }
        0
    }
}

/// Zero exactly when the `n` bytes at `a` and `b` are equal.
#[inline(always)]
pub(crate) unsafe fn differ(a: *const u8, b: *const u8, n: usize) -> u64 {
    // SAFETY (whole body): `a` and `b` are readable for `n` bytes.
    unsafe {
        if n < 8 {
            return if n >= 4 {
                (load4::<0>(a) ^ load4::<0>(b))
                    | (load4::<0>(a.add(n - 4)) ^ load4::<0>(b.add(n - 4)))
            } else if n >= 2 {
                (load2::<0>(a) ^ load2::<0>(b))
                    | (load2::<0>(a.add(n - 2)) ^ load2::<0>(b.add(n - 2)))
            } else if n == 1 {
                load1::<0>(a) ^ load1::<0>(b)
            } else {
                0
            };
        }
        let (mut p, mut q) = (a, b);
        for _ in 0..n / 8 {
            let d = load::<0>(p) ^ load::<0>(q);
            if d != 0 {
                return d;
            }
            (p, q) = (p.add(8), q.add(8));
        }
        if !n.is_multiple_of(8) {
            return load::<0>(a.add(n - 8)) ^ load::<0>(b.add(n - 8));
        }
        0
    }
}

#[cfg(target_arch = "riscv64")]
mod symbols {
    use core::ffi::c_void;

    // SAFETY (all five): the C contracts of these functions are the
    // preconditions of the functions they call.
    #[no_mangle]
    unsafe extern "C" fn memcpy(dst: *mut c_void, src: *const c_void, n: usize) -> *mut c_void {
        unsafe { super::copy(dst.cast(), src.cast(), n) };
        dst
    }

    #[no_mangle]
    unsafe extern "C" fn memmove(dst: *mut c_void, src: *const c_void, n: usize) -> *mut c_void {
        unsafe { super::copy_overlapping(dst.cast(), src.cast(), n) };
        dst
    }

    #[no_mangle]
    unsafe extern "C" fn memset(dst: *mut c_void, byte: i32, n: usize) -> *mut c_void {
        unsafe { super::fill(dst.cast(), byte as u8, n) };
        dst
    }

    #[no_mangle]
    unsafe extern "C" fn memcmp(a: *const c_void, b: *const c_void, n: usize) -> i32 {
        unsafe { super::compare(a.cast(), b.cast(), n) }
    }

    #[no_mangle]
    unsafe extern "C" fn bcmp(a: *const c_void, b: *const c_void, n: usize) -> i32 {
        i32::from(unsafe { super::differ(a.cast(), b.cast(), n) } != 0)
    }
}

#[cfg(test)]
mod tests;
