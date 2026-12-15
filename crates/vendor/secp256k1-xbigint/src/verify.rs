use crate::arithmetic::{canonical, lt};
use crate::{Affine, Backend, Ctx, Modulus, Phase, Signature, N, P, U256, ZERO};

/// Whether `(r, s)` is an ECDSA signature of the hash `z` under the public
/// key `(x, y)`; `v` is ignored. Rejects `r` or `s` outside `[1, N)`, a key
/// coordinate at least `P`, a key off the curve, and `u1·G + u2·Q = ∞` for
/// `u1 = z/s`, `u2 = r/s`. Accepts high `s`: `(r, s)` and `(r, N − s)` verify
/// together. The scalar inverse has `s ∈ [1, N)`.
pub fn verify<B: Backend>(backend: &mut B, key: &[U256; 2], signature: &Signature) -> bool {
    let Signature { z, r, s, .. } = *signature;
    let [x, y] = *key;
    if r == ZERO || !lt(&r, &N) || s == ZERO || !lt(&s, &N) || !lt(&x, &P) || !lt(&y, &P) {
        return false;
    }
    let mut f = Ctx { backend };
    let alpha = f.curve_rhs(&x);
    if f.fmul(&y, &y) != alpha {
        return false;
    }

    f.phase(Phase::ScalarInverse);
    let s_inv = f.backend.inv(Modulus::Order, &s);
    f.phase(Phase::Split);
    let u1 = f.backend.mul(Modulus::Order, &z, &s_inv);
    let u2 = f.backend.mul(Modulus::Order, &r, &s_inv);
    match f.double_mul(&u1, &u2, &Affine { x, y }) {
        Some(Some(q)) => canonical(&q.x, &N) == r,
        _ => false,
    }
}
