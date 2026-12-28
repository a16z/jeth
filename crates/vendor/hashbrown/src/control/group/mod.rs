// TESTING NOTE:
//
// Because this module uses `cfg(..)` to select an implementation, it will not
// be linted without being run on targets that actually load each of these
// modules. Be sure to edit `ci/tools.sh` to add in the necessary cfgs if you
// change these, so that your implementation gets properly linted.

cfg_if! {
    // Use the SSE2 implementation if possible: it allows us to scan 16 buckets
    // at once instead of 8. We don't bother with AVX since it would require
    // runtime dispatch and wouldn't gain us much anyways: the probability of
    // finding a match drops off drastically after the first few buckets.
    //
    // I attempted an implementation on ARM using NEON instructions, but it
    // turns out that most NEON instructions have multi-cycle latency, which in
    // the end outweighs any gains over the generic implementation.
    if #[cfg(all(
        target_feature = "sse2",
        any(target_arch = "x86", target_arch = "x86_64"),
        not(miri),
    ))] {
        mod sse2;
        use sse2 as imp;
    } else if #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        // NEON intrinsics are currently broken on big-endian targets.
        // See https://github.com/rust-lang/stdarch/issues/1484.
        target_endian = "little",
        not(miri),
    ))] {
        mod neon;
        use neon as imp;
    } else if #[cfg(all(
        feature = "nightly",
        target_arch = "loongarch64",
        target_feature = "lsx",
        not(miri),
    ))] {
        mod lsx;
        use lsx as imp;
    } else {
        mod generic;
        use generic as imp;
    }
}
pub(crate) use self::imp::Group;
pub(super) use self::imp::{BITMASK_ITER_MASK, BITMASK_STRIDE, BitMaskWord, NonZeroBitMaskWord};

#[cfg(all(test, unix, not(miri)))]
mod page_boundary_tests {
    use super::super::Tag;
    use super::Group;
    use core::ptr;

    #[test]
    fn group_load_does_not_overread_guard_page() {
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) as usize };
        assert!(page >= Group::WIDTH * 2);
        let mem = unsafe {
            libc::mmap(
                ptr::null_mut(),
                page * 2,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        assert_ne!(mem, libc::MAP_FAILED);
        let guard = unsafe { mem.cast::<u8>().add(page) };
        assert_eq!(unsafe { libc::mprotect(guard.cast(), page, libc::PROT_NONE) }, 0);

        let base = mem.cast::<u8>();
        let start = page - Group::WIDTH * 2;
        for i in start..page {
            unsafe { base.add(i).write(((i & 0x7f) as u8) | 0x01) };
        }

        for back in Group::WIDTH..=Group::WIDTH * 2 {
            let p = unsafe { base.add(page - back) };
            let g = unsafe { Group::load(p.cast::<Tag>()) };
            let first_tag = Tag(unsafe { *p });
            let matches = g.match_tag(first_tag);
            assert!(matches.any_bit_set(), "back={back}");
        }

        assert_eq!(unsafe { libc::munmap(mem, page * 2) }, 0);
    }
}
