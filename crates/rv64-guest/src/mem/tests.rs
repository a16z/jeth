use super::{compare, copy, copy_overlapping, differ, fill};

const LENGTHS: [usize; 24] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 15, 16, 17, 20, 23, 24, 31, 32, 33, 40, 63, 64, 129,
];

const LARGE_LENGTHS: [usize; 12] = [
    511, 512, 513, 519, 520, 1023, 1024, 1025, 1031, 1032, 2048, 2055,
];

fn pattern(seed: u8, len: usize) -> Vec<u8> {
    (0..len)
        .map(|i| (i as u8).wrapping_mul(31).wrapping_add(seed))
        .collect()
}

#[test]
fn copy_and_fill_write_exactly_their_range() {
    for n in (0..=300).chain(LARGE_LENGTHS) {
        for dst_at in 0..8 {
            for src_at in 0..8 {
                let src = pattern(7, src_at + n + 8);
                let mut dst = pattern(91, dst_at + n + 8);
                let mut expected = dst.clone();
                expected[dst_at..dst_at + n].copy_from_slice(&src[src_at..src_at + n]);
                // SAFETY: both ranges lie inside their own vectors.
                unsafe { copy(dst.as_mut_ptr().add(dst_at), src.as_ptr().add(src_at), n) };
                assert_eq!(dst, expected, "copy n={n} dst+{dst_at} src+{src_at}");
            }
            for byte in [0u8, 0xa5] {
                let mut dst = pattern(91, dst_at + n + 8);
                let mut expected = dst.clone();
                expected[dst_at..dst_at + n].fill(byte);
                // SAFETY: the range lies inside the vector.
                unsafe { fill(dst.as_mut_ptr().add(dst_at), byte, n) };
                assert_eq!(dst, expected, "fill n={n} byte={byte:#x} dst+{dst_at}");
            }
        }
    }
}

#[test]
fn overlapping_copy_matches_copy_within() {
    for n in 0..=300 {
        for src_at in 0..8 {
            for dst_at in 0..8 {
                let mut buf = pattern(3, n + 16);
                let mut expected = buf.clone();
                expected.copy_within(src_at..src_at + n, dst_at);
                let p = buf.as_mut_ptr();
                // SAFETY: both ranges lie inside `buf`.
                unsafe { copy_overlapping(p.add(dst_at), p.add(src_at), n) };
                assert_eq!(buf, expected, "move n={n} dst+{dst_at} src+{src_at}");
            }
            let disjoint_dst = src_at + n + (src_at & 3);
            let mut buf = pattern(11, disjoint_dst + n + 8);
            let mut expected = buf.clone();
            expected.copy_within(src_at..src_at + n, disjoint_dst);
            let p = buf.as_mut_ptr();
            // SAFETY: both ranges lie inside `buf`.
            unsafe { copy_overlapping(p.add(disjoint_dst), p.add(src_at), n) };
            assert_eq!(buf, expected, "disjoint move n={n} src+{src_at}");
        }
    }
    for n in LENGTHS.into_iter().chain([300, 512, 1024]) {
        for src_at in 0..20 {
            for dst_at in 0..20 {
                let mut buf = pattern(3, n + 20);
                let mut expected = buf.clone();
                expected.copy_within(src_at..src_at + n, dst_at);
                let p = buf.as_mut_ptr();
                // SAFETY: both ranges lie inside `buf`.
                unsafe { copy_overlapping(p.add(dst_at), p.add(src_at), n) };
                assert_eq!(buf, expected, "move n={n} dst+{dst_at} src+{src_at}");
            }
        }
    }
}

#[test]
fn compare_orders_like_slices() {
    for n in LENGTHS {
        for a_at in 0..8 {
            for b_at in [0, 3, 7] {
                let a = pattern(5, a_at + n);
                let base = pattern(5, b_at + n);
                // Equal ranges, then one byte changed at each position.
                let mut cases = vec![base.clone()];
                for k in 0..n {
                    for delta in [1u8, 255] {
                        let mut b = base.clone();
                        b[b_at + k] = b[b_at + k].wrapping_add(delta);
                        cases.push(b);
                    }
                }
                for b in cases {
                    let (x, y) = (&a[a_at..a_at + n], &b[b_at..b_at + n]);
                    // SAFETY: both ranges lie inside their own vectors.
                    let (order, diff) = unsafe {
                        (
                            compare(x.as_ptr(), y.as_ptr(), n),
                            differ(x.as_ptr(), y.as_ptr(), n),
                        )
                    };
                    assert_eq!(order.cmp(&0), x.cmp(y), "compare n={n} {x:?} {y:?}");
                    assert_eq!(diff == 0, x == y, "differ n={n}");
                    if order != 0 {
                        let k = x.iter().zip(y).position(|(p, q)| p != q).unwrap();
                        assert_eq!(order, i32::from(x[k]) - i32::from(y[k]));
                    }
                }
            }
        }
    }
}
