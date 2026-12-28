//! EIP-152 BLAKE2b `F` compression with the 10-round message schedule unrolled.
//!
//! Specification: EIP-152 / RFC 7693 §3.2. `SIGMA` cycles with period 10, so
//! full 10-round blocks run in a loop with constant offsets into `m`, followed
//! by the remaining `rounds % 10` rounds.

const IV: [u64; 8] = [
    0x6a09_e667_f3bc_c908,
    0xbb67_ae85_84ca_a73b,
    0x3c6e_f372_fe94_f82b,
    0xa54f_f53a_5f1d_36f1,
    0x510e_527f_ade6_82d1,
    0x9b05_688c_2b3e_6c1f,
    0x1f83_d9ab_fb41_bd6b,
    0x5be0_cd19_137e_2179,
];

macro_rules! g {
    ($a:ident, $b:ident, $c:ident, $d:ident, $x:expr, $y:expr) => {
        $a = $a.wrapping_add($b).wrapping_add($x);
        $d = ($d ^ $a).rotate_right(32);
        $c = $c.wrapping_add($d);
        $b = ($b ^ $c).rotate_right(24);
        $a = $a.wrapping_add($b).wrapping_add($y);
        $d = ($d ^ $a).rotate_right(16);
        $c = $c.wrapping_add($d);
        $b = ($b ^ $c).rotate_right(63);
    };
}

macro_rules! round {
    (
        $v0:ident, $v1:ident, $v2:ident, $v3:ident,
        $v4:ident, $v5:ident, $v6:ident, $v7:ident,
        $v8:ident, $v9:ident, $v10:ident, $v11:ident,
        $v12:ident, $v13:ident, $v14:ident, $v15:ident;
        $m:ident;
        [$s0:literal, $s1:literal, $s2:literal, $s3:literal,
         $s4:literal, $s5:literal, $s6:literal, $s7:literal,
         $s8:literal, $s9:literal, $s10:literal, $s11:literal,
         $s12:literal, $s13:literal, $s14:literal, $s15:literal]
    ) => {
        g!($v0, $v4, $v8, $v12, $m[$s0], $m[$s1]);
        g!($v1, $v5, $v9, $v13, $m[$s2], $m[$s3]);
        g!($v2, $v6, $v10, $v14, $m[$s4], $m[$s5]);
        g!($v3, $v7, $v11, $v15, $m[$s6], $m[$s7]);
        g!($v0, $v5, $v10, $v15, $m[$s8], $m[$s9]);
        g!($v1, $v6, $v11, $v12, $m[$s10], $m[$s11]);
        g!($v2, $v7, $v8, $v13, $m[$s12], $m[$s13]);
        g!($v3, $v4, $v9, $v14, $m[$s14], $m[$s15]);
    };
}

#[inline(never)]
pub(crate) fn compress(rounds: u32, h: &mut [u64; 8], m: &[u64; 16], t: &[u64; 2], f: bool) {
    let mut v0 = h[0];
    let mut v1 = h[1];
    let mut v2 = h[2];
    let mut v3 = h[3];
    let mut v4 = h[4];
    let mut v5 = h[5];
    let mut v6 = h[6];
    let mut v7 = h[7];
    let mut v8 = IV[0];
    let mut v9 = IV[1];
    let mut v10 = IV[2];
    let mut v11 = IV[3];
    let mut v12 = IV[4] ^ t[0];
    let mut v13 = IV[5] ^ t[1];
    let mut v14 = if f { !IV[6] } else { IV[6] };
    let mut v15 = IV[7];

    let mut rem = rounds;
    while rem >= 10 {
        round!(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15; m; [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]);
        round!(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15; m; [14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3]);
        round!(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15; m; [11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4]);
        round!(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15; m; [7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8]);
        round!(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15; m; [9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13]);
        round!(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15; m; [2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9]);
        round!(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15; m; [12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11]);
        round!(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15; m; [13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10]);
        round!(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15; m; [6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5]);
        round!(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15; m; [10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0]);
        rem -= 10;
    }

    'tail: {
        if rem == 0 {
            break 'tail;
        }
        round!(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15; m; [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]);
        if rem == 1 {
            break 'tail;
        }
        round!(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15; m; [14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3]);
        if rem == 2 {
            break 'tail;
        }
        round!(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15; m; [11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4]);
        if rem == 3 {
            break 'tail;
        }
        round!(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15; m; [7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8]);
        if rem == 4 {
            break 'tail;
        }
        round!(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15; m; [9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13]);
        if rem == 5 {
            break 'tail;
        }
        round!(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15; m; [2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9]);
        if rem == 6 {
            break 'tail;
        }
        round!(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15; m; [12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11]);
        if rem == 7 {
            break 'tail;
        }
        round!(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15; m; [13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10]);
        if rem == 8 {
            break 'tail;
        }
        round!(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15; m; [6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5]);
    }

    h[0] ^= v0 ^ v8;
    h[1] ^= v1 ^ v9;
    h[2] ^= v2 ^ v10;
    h[3] ^= v3 ^ v11;
    h[4] ^= v4 ^ v12;
    h[5] ^= v5 ^ v13;
    h[6] ^= v6 ^ v14;
    h[7] ^= v7 ^ v15;
}

#[cfg(test)]
mod tests;
