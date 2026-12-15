use ark_bn254::{Fq, Fr};
use ark_ff::{
    with_xbigint_bn254_model, AdditiveGroup, BigInt, BigInteger, Field, PrimeField, Zero,
};

fn check_field_operations(a: [Fq; 2], b: [Fq; 2]) {
    let evaluate = || {
        (
            a[0] * b[0],
            a[1].square(),
            Fq::sum_of_products(&a, &b),
            a[0].inverse(),
            Fq::sum_of_products::<0>(&[], &[]),
            Fq::sum_of_products(&[a[0]], &[b[0]]),
        )
    };
    let stock = evaluate();
    let (model, counts) = with_xbigint_bn254_model(evaluate);
    assert_eq!(model, stock);
    let nonzero = usize::from(!a[0].is_zero());
    assert_eq!(counts.mulmod, 9 + nonzero);
    assert_eq!(counts.invmod, nonzero);
}

#[test]
fn bn254_field_word_model_matches_arkworks() {
    let mut highest_raw = Fq::MODULUS;
    highest_raw.sub_with_borrow(&BigInt::from(1u64));
    let edges = [
        Fq::ZERO,
        Fq::ONE,
        -Fq::ONE,
        Fq::new_unchecked(BigInt::from(1u64)),
        Fq::new_unchecked(highest_raw),
    ];
    for a in edges {
        for b in edges {
            check_field_operations([a, b], [b, -a]);
            check_field_operations([a, a], [b, b]);
        }
    }

    let mut state = 0x7c1d_ba5a_6f49_c8d3u64;
    let mut sample = || {
        let mut bytes = [0; 32];
        for word in bytes.as_chunks_mut::<8>().0 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            *word = state.to_le_bytes();
        }
        Fq::from_le_bytes_mod_order(&bytes)
    };
    for _ in 0..4096 {
        check_field_operations([sample(), sample()], [sample(), sample()]);
    }
}

#[test]
fn bn254_field_word_model_does_not_intercept_the_scalar_field() {
    let a = Fr::from(9u64);
    let evaluate = || {
        (
            a * a,
            a.square(),
            Fr::sum_of_products(&[a, a], &[a, a]),
            a.inverse(),
        )
    };
    let (model, counts) = with_xbigint_bn254_model(evaluate);
    assert_eq!(model, evaluate());
    assert_eq!(counts.mulmod, 0);
    assert_eq!(counts.invmod, 0);
}
