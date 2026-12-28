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
        // SAFETY: `sysconf(_SC_PAGESIZE)` has no preconditions and takes a valid constant.
        let page_raw = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        assert!(page_raw > 0);
        let page = usize::try_from(page_raw).unwrap();
        assert!(page >= Group::WIDTH * 2);
        // SAFETY: Anonymous private mapping of `page * 2` bytes with `PROT_READ | PROT_WRITE`;
        // checked for `MAP_FAILED` below and unmapped before the test returns.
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
        // SAFETY: `mem` is a valid mapping of `page * 2` bytes, so `mem + page` is in-bounds
        // and page-aligned.
        let guard = unsafe { mem.cast::<u8>().add(page) };
        // SAFETY: `guard..guard + page` is the second mapped page; setting `PROT_NONE` turns
        // any over-read past `mem + page` into a fault while keeping `mem..mem + page` RW.
        assert_eq!(
            unsafe { libc::mprotect(guard.cast(), page, libc::PROT_NONE) },
            0
        );

        let base = mem.cast::<u8>();
        let start = page - Group::WIDTH * 2;
        for i in start..page {
            let tag = ((i - start) + 1) as u8;
            // SAFETY: `start <= i < page` lies strictly inside the writable first page.
            unsafe { base.add(i).write(tag) };
        }

        for back in Group::WIDTH..=Group::WIDTH * 2 {
            // SAFETY: `page - back` is in `start..=page - Group::WIDTH`, inside the first page.
            let p = unsafe { base.add(page - back) };
            // SAFETY: `p..p + Group::WIDTH` is readable and initialized inside the first page.
            let g = unsafe { Group::load(p.cast::<Tag>()) };
            for lane in 0..Group::WIDTH {
                let expected = Tag(((page - back - start + lane) + 1) as u8);
                assert_eq!(
                    g.match_tag(expected).lowest_set_bit(),
                    Some(lane),
                    "back={back} lane={lane}"
                );
            }
            assert!(!g.match_tag(Tag(0x7f)).any_bit_set(), "back={back}");
        }

        // SAFETY: `mem` was mapped above with length `page * 2` and no references remain live.
        assert_eq!(unsafe { libc::munmap(mem, page * 2) }, 0);
    }
}
