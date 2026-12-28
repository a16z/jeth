//! Host-supplied secp256k1 hints carried in JEF under `FLAG_SECP_HINTS`.
//!
//! Each transaction carries its nonce ordinate `R.y`; each in-range `ecrecover`
//! (`0x01`) or EIP-7702 call carries a tagged record (`NonResidue`, `Infinity`,
//! or `Valid`) in exact execution order. The guest checks every coordinate and
//! parity locally and proves all `R`/`Q` relations in one block-wide batch.

use alloc::vec::Vec;

pub const TAG_NON_RESIDUE: u64 = 0;
pub const TAG_INFINITY: u64 = 1;
pub const TAG_VALID: u64 = 2;

/// One tagged hint for an in-range `ecrecover` (`0x01`) or EIP-7702 recovery.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EcrecoverHint {
    /// Witness `root_y` with `0 < root_y < P` and `root_y² + (x³ + 7) ≡ 0 (mod P)`.
    NonResidue([u64; 4]),
    /// Hinted `R.y` for `s·R − z·G = ∞`.
    Infinity([u64; 4]),
    /// Hinted `R.y` and claimed uncompressed key `(Q.x, Q.y)`.
    Valid {
        r_y: [u64; 4],
        q_x: [u64; 4],
        q_y: [u64; 4],
    },
}

/// Decoded `FLAG_SECP_HINTS` section: per-transaction `R.y` values followed by
/// execution-ordered `ecrecover` / EIP-7702 hints.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SecpHints {
    pub tx_r_y: Vec<[u64; 4]>,
    pub ecrecover: Vec<EcrecoverHint>,
}

impl SecpHints {
    pub fn is_empty(&self) -> bool {
        self.tx_r_y.is_empty() && self.ecrecover.is_empty()
    }
}

struct Queue {
    tx_r_y: Vec<[u64; 4]>,
    tx_taken: bool,
    ecrecover: Vec<EcrecoverHint>,
    ec_cursor: usize,
}

impl Queue {
    const fn new() -> Self {
        Self {
            tx_r_y: Vec::new(),
            tx_taken: false,
            ecrecover: Vec::new(),
            ec_cursor: 0,
        }
    }
}

#[cfg(not(all(target_arch = "riscv64", target_os = "none")))]
extern crate std;

#[cfg(not(all(target_arch = "riscv64", target_os = "none")))]
std::thread_local! {
    static QUEUE: core::cell::RefCell<Queue> = const { core::cell::RefCell::new(Queue::new()) };
}

#[cfg(all(target_arch = "riscv64", target_os = "none"))]
static mut QUEUE: Queue = Queue::new();

fn with_queue<T>(f: impl FnOnce(&mut Queue) -> T) -> T {
    #[cfg(not(all(target_arch = "riscv64", target_os = "none")))]
    {
        QUEUE.with_borrow_mut(f)
    }
    #[cfg(all(target_arch = "riscv64", target_os = "none"))]
    // SAFETY: the bare-metal guest has one hart, no interrupts, and no reentrant access.
    unsafe {
        f(&mut *core::ptr::addr_of_mut!(QUEUE))
    }
}

/// Replaces the active secp256k1 hint queue for the upcoming block run.
pub fn load(hints: SecpHints) {
    with_queue(|queue| {
        queue.tx_r_y = hints.tx_r_y;
        queue.tx_taken = false;
        queue.ecrecover = hints.ecrecover;
        queue.ec_cursor = 0;
    });
}

pub(crate) fn load_section(hints: SecpHints) {
    load(hints);
}

pub fn clear() {
    load(SecpHints::default());
}

/// Takes the transaction `R.y` hints once, returning `None` if already taken or
/// if the count does not match `expected`.
pub fn take_tx_r_y(expected: usize) -> Option<Vec<[u64; 4]>> {
    with_queue(|queue| {
        if queue.tx_taken || queue.tx_r_y.len() != expected {
            return None;
        }
        queue.tx_taken = true;
        Some(core::mem::take(&mut queue.tx_r_y))
    })
}

/// Pops the next queued `ecrecover` / EIP-7702 hint in execution order.
pub fn next_ecrecover() -> Option<EcrecoverHint> {
    with_queue(|queue| {
        let hint = queue.ecrecover.get(queue.ec_cursor).copied()?;
        queue.ec_cursor += 1;
        Some(hint)
    })
}

/// Returns whether both transaction and `ecrecover` hint sequences have been
/// completely consumed.
pub fn is_exhausted() -> bool {
    with_queue(|queue| queue.tx_r_y.is_empty() && queue.ec_cursor == queue.ecrecover.len())
}

#[cfg(not(all(target_arch = "riscv64", target_os = "none")))]
pub use math::{compute_ecrecover_hint, compute_nonce_y};

#[cfg(not(all(target_arch = "riscv64", target_os = "none")))]
mod math {
    use super::EcrecoverHint;
    use alloy_primitives::U256;

    const SECP_P: U256 = U256::from_limbs([
        0xffff_fffe_ffff_fc2f,
        0xffff_ffff_ffff_ffff,
        0xffff_ffff_ffff_ffff,
        0xffff_ffff_ffff_ffff,
    ]);
    const SECP_N: U256 = U256::from_limbs([
        0xbfd2_5e8c_d036_4141,
        0xbaae_dce6_af48_a03b,
        0xffff_ffff_ffff_fffe,
        0xffff_ffff_ffff_ffff,
    ]);
    /// `(SECP_P + 1) / 4`; since `P ≡ 3 (mod 4)`, `a^SQRT_EXP mod P` is a square root when `a` is a residue.
    const SQRT_EXP: U256 = U256::from_limbs([
        0xffff_ffff_bfff_ff0c,
        0xffff_ffff_ffff_ffff,
        0xffff_ffff_ffff_ffff,
        0x3fff_ffff_ffff_ffff,
    ]);
    const G_X: U256 = U256::from_limbs([
        0x59f2_815b_16f8_1798,
        0x029b_fcdb_2dce_28d9,
        0x55a0_6295_ce87_0b07,
        0x79be_667e_f9dc_bbac,
    ]);
    const G_Y: U256 = U256::from_limbs([
        0x9c47_d08f_fb10_d4b8,
        0xfd17_b448_a685_5419,
        0x5da4_fbfc_0e11_08a8,
        0x483a_da77_26a3_c465,
    ]);

    fn sub_mod_p(a: U256, b: U256) -> U256 {
        if a >= b {
            a - b
        } else {
            SECP_P - (b - a)
        }
    }

    fn pow_mod_p(mut base: U256, exp: U256) -> U256 {
        let mut acc = U256::from(1u64);
        for bit in 0..256 {
            if exp.bit(bit) {
                acc = acc.mul_mod(base, SECP_P);
            }
            base = base.mul_mod(base, SECP_P);
        }
        acc
    }

    fn sqrt_mod_p(alpha: U256) -> Option<U256> {
        let root = pow_mod_p(alpha, SQRT_EXP);
        (root.mul_mod(root, SECP_P) == alpha).then_some(root)
    }

    fn curve_rhs(x: U256) -> U256 {
        let x2 = x.mul_mod(x, SECP_P);
        let x3 = x2.mul_mod(x, SECP_P);
        x3.add_mod(U256::from(7u64), SECP_P)
    }

    type AffinePoint = Option<(U256, U256)>;

    fn point_double((x, y): (U256, U256)) -> AffinePoint {
        if y.is_zero() {
            return None;
        }
        let x2 = x.mul_mod(x, SECP_P);
        let num = x2.mul_mod(U256::from(3u64), SECP_P);
        let den = y.add_mod(y, SECP_P);
        let slope = num.mul_mod(den.inv_mod(SECP_P)?, SECP_P);
        let s2 = slope.mul_mod(slope, SECP_P);
        let two_x = x.add_mod(x, SECP_P);
        let x3 = sub_mod_p(s2, two_x);
        let y3 = sub_mod_p(slope.mul_mod(sub_mod_p(x, x3), SECP_P), y);
        Some((x3, y3))
    }

    fn point_add(a: AffinePoint, b: AffinePoint) -> AffinePoint {
        match (a, b) {
            (None, q) => q,
            (p, None) => p,
            (Some((x1, y1)), Some((x2, y2))) => {
                if x1 == x2 {
                    if y1 == y2 {
                        point_double((x1, y1))
                    } else {
                        None
                    }
                } else {
                    let dy = sub_mod_p(y2, y1);
                    let dx = sub_mod_p(x2, x1);
                    let slope = dy.mul_mod(dx.inv_mod(SECP_P)?, SECP_P);
                    let s2 = slope.mul_mod(slope, SECP_P);
                    let x3 = sub_mod_p(sub_mod_p(s2, x1), x2);
                    let y3 = sub_mod_p(slope.mul_mod(sub_mod_p(x1, x3), SECP_P), y1);
                    Some((x3, y3))
                }
            }
        }
    }

    /// Computes `u1·G + u2·r_pt` using Shamir's trick for `u1, u2 < N`.
    fn double_scalar_mul(u1: U256, u2: U256, r_pt: (U256, U256)) -> AffinePoint {
        let g = (G_X, G_Y);
        let g_plus_r = point_add(Some(g), Some(r_pt));
        let mut acc: AffinePoint = None;
        for bit in (0..256).rev() {
            if let Some(p) = acc {
                acc = point_double(p);
            }
            match (u1.bit(bit), u2.bit(bit)) {
                (false, false) => {}
                (true, false) => acc = point_add(acc, Some(g)),
                (false, true) => acc = point_add(acc, Some(r_pt)),
                (true, true) => acc = point_add(acc, g_plus_r),
            }
        }
        acc
    }

    fn lift_x(r: U256, v: u8) -> Option<U256> {
        if v > 3 || r.is_zero() || r >= SECP_N {
            return None;
        }
        if v >= 2 {
            let (x, overflow) = r.overflowing_add(SECP_N);
            if overflow || x >= SECP_P {
                return None;
            }
            Some(x)
        } else {
            Some(r)
        }
    }

    /// Computes the nonce ordinate `R.y` for `(r, v)` with `v ∈ [0, 3]` and `1 ≤ r < N`.
    pub fn compute_nonce_y(r: U256, v: u8) -> Option<[u64; 4]> {
        let x = lift_x(r, v)?;
        let alpha = curve_rhs(x);
        let mut y = sqrt_mod_p(alpha)?;
        if y.is_zero() {
            return None;
        }
        if (y.as_limbs()[0] & 1) != u64::from(v & 1) {
            y = SECP_P - y;
        }
        Some(*y.as_limbs())
    }

    /// Computes the [`EcrecoverHint`] for an ECDSA recovery input, returning `None`
    /// when cheap range checks (`recid ≤ 3`, `1 ≤ r < N`, `1 ≤ s < N`, `R.x < P`) reject
    /// the call before the guest pops a hint. High `s` is preserved with raw `recid & 1`.
    pub fn compute_ecrecover_hint(
        msg: &[u8; 32],
        r: U256,
        s: U256,
        recid: u8,
    ) -> Option<EcrecoverHint> {
        if s.is_zero() || s >= SECP_N {
            return None;
        }
        let r_x = lift_x(r, recid)?;
        let alpha = curve_rhs(r_x);
        let Some(mut r_y) = sqrt_mod_p(alpha) else {
            let neg_alpha = SECP_P - alpha;
            let root_y = pow_mod_p(neg_alpha, SQRT_EXP);
            debug_assert!(!root_y.is_zero());
            debug_assert_eq!(
                root_y.mul_mod(root_y, SECP_P).add_mod(alpha, SECP_P),
                U256::ZERO
            );
            return Some(EcrecoverHint::NonResidue(*root_y.as_limbs()));
        };
        if (r_y.as_limbs()[0] & 1) != u64::from(recid & 1) {
            r_y = SECP_P - r_y;
        }
        let r_inv = r.inv_mod(SECP_N)?;
        let msg_scalar = U256::from_be_bytes(*msg) % SECP_N;
        let zr = msg_scalar.mul_mod(r_inv, SECP_N);
        let u1 = if zr.is_zero() {
            U256::ZERO
        } else {
            SECP_N - zr
        };
        let u2 = s.mul_mod(r_inv, SECP_N);
        match double_scalar_mul(u1, u2, (r_x, r_y)) {
            None => Some(EcrecoverHint::Infinity(*r_y.as_limbs())),
            Some((q_x, q_y)) => Some(EcrecoverHint::Valid {
                r_y: *r_y.as_limbs(),
                q_x: *q_x.as_limbs(),
                q_y: *q_y.as_limbs(),
            }),
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use k256::ecdsa::{RecoveryId, Signature as K256Sig, SigningKey, VerifyingKey};
        use k256::elliptic_curve::PrimeField;

        fn splitmix(state: &mut u64) -> u64 {
            *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = *state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }

        fn rand_bytes(state: &mut u64) -> [u8; 32] {
            let mut out = [0u8; 32];
            for chunk in out.chunks_exact_mut(8) {
                chunk.copy_from_slice(&splitmix(state).to_be_bytes());
            }
            out
        }

        #[test]
        fn compute_ecrecover_hint_matches_k256_across_outcomes() {
            assert_eq!(
                compute_ecrecover_hint(&[0; 32], U256::ZERO, U256::from(1u64), 0),
                None
            );
            assert_eq!(
                compute_ecrecover_hint(&[0; 32], U256::from(1u64), U256::ZERO, 0),
                None
            );
            assert_eq!(
                compute_ecrecover_hint(&[0; 32], SECP_N, U256::from(1u64), 0),
                None
            );
            assert_eq!(
                compute_ecrecover_hint(&[0; 32], U256::from(1u64), SECP_N, 0),
                None
            );
            assert_eq!(
                compute_ecrecover_hint(&[0; 32], U256::from(1u64), U256::from(1u64), 4),
                None
            );
            assert_eq!(
                compute_ecrecover_hint(&[0; 32], SECP_P - SECP_N, U256::from(1u64), 2),
                None
            );

            // Non-residue: x = 5 has no curve point (`5^3 + 7 = 132` is a non-residue mod P).
            let nr = compute_ecrecover_hint(&[0; 32], U256::from(5u64), U256::from(1u64), 0)
                .expect("non-residue hint");
            match nr {
                EcrecoverHint::NonResidue(root_limbs) => {
                    let root = U256::from_limbs(root_limbs);
                    assert!(!root.is_zero() && root < SECP_P);
                    let alpha = curve_rhs(U256::from(5u64));
                    assert_eq!(
                        root.mul_mod(root, SECP_P).add_mod(alpha, SECP_P),
                        U256::ZERO
                    );
                }
                other => panic!("expected NonResidue, got {other:?}"),
            }

            // Infinity: R = G, s = 1, z = 1 => s·R - z·G = ∞.
            let mut one_msg = [0u8; 32];
            one_msg[31] = 1;
            let inf = compute_ecrecover_hint(
                &one_msg,
                G_X,
                U256::from(1u64),
                (G_Y.as_limbs()[0] & 1) as u8,
            )
            .expect("infinity hint");
            assert_eq!(inf, EcrecoverHint::Infinity(*G_Y.as_limbs()));

            // v = 2 (`R.x = N + 2 < P`): r = s = 2, z = 0 => Q = R.
            let v2 = compute_ecrecover_hint(&[0; 32], U256::from(2u64), U256::from(2u64), 2)
                .expect("v=2 hint");
            match v2 {
                EcrecoverHint::Valid { r_y, q_x, q_y } => {
                    assert_eq!(r_y[0] & 1, 0);
                    assert_eq!(U256::from_limbs(q_x), SECP_N + U256::from(2u64));
                    assert_eq!(q_y, r_y);
                }
                other => panic!("expected Valid for v=2, got {other:?}"),
            }

            let mut rng = 0x517c_c1b7_2722_0a95_u64;
            for _ in 0..32 {
                let Ok(signer) = SigningKey::from_slice(&rand_bytes(&mut rng)) else {
                    continue;
                };
                let msg = rand_bytes(&mut rng);
                let (sig, id) = signer.sign_prehash_recoverable(&msg);
                let (r_sc, s_sc) = sig.split_scalars();
                let r = U256::from_be_bytes::<32>(r_sc.to_repr().into());
                let s = U256::from_be_bytes::<32>(s_sc.to_repr().into());
                let v = id.to_byte();

                let expected_pt = signer.verifying_key().to_sec1_point(false);
                let expected_x = *U256::from_be_slice(&expected_pt.as_bytes()[1..33]).as_limbs();
                let expected_y = *U256::from_be_slice(&expected_pt.as_bytes()[33..65]).as_limbs();

                match compute_ecrecover_hint(&msg, r, s, v).unwrap() {
                    EcrecoverHint::Valid { r_y, q_x, q_y } => {
                        assert_eq!(r_y, compute_nonce_y(r, v).unwrap());
                        assert_eq!(q_x, expected_x);
                        assert_eq!(q_y, expected_y);
                    }
                    other => panic!("expected Valid, got {other:?}"),
                }

                // High-s with unflipped `v` must use `r_y` of raw `v & 1`, NOT normalize `s`.
                // `k256`'s `recover_from_prehash` rejects high-s, so normalize `(s, v)` only in
                // the k256 oracle (`(-s)(-R) = s·R` gives the identical recovered key `Q`).
                let high_s = SECP_N - s;
                let norm_sig =
                    K256Sig::from_scalars(r.to_be_bytes::<32>(), s.to_be_bytes::<32>()).unwrap();
                let expected_high = VerifyingKey::recover_from_prehash(
                    &msg,
                    &norm_sig,
                    RecoveryId::try_from(v ^ 1).unwrap(),
                )
                .unwrap()
                .to_sec1_point(false);
                match compute_ecrecover_hint(&msg, r, high_s, v).unwrap() {
                    EcrecoverHint::Valid { r_y, q_x, q_y } => {
                        assert_eq!(r_y[0] & 1, u64::from(v & 1));
                        assert_eq!(
                            q_x,
                            *U256::from_be_slice(&expected_high.as_bytes()[1..33]).as_limbs()
                        );
                        assert_eq!(
                            q_y,
                            *U256::from_be_slice(&expected_high.as_bytes()[33..65]).as_limbs()
                        );
                    }
                    other => panic!("expected Valid for high-s, got {other:?}"),
                }
            }
        }
    }
}

#[cfg(all(feature = "std", not(all(target_arch = "riscv64", target_os = "none"))))]
pub use host::compute_for_block;

#[cfg(all(feature = "std", not(all(target_arch = "riscv64", target_os = "none"))))]
mod host {
    use super::{compute_ecrecover_hint, compute_nonce_y, EcrecoverHint, SecpHints};
    use alloc::{rc::Rc, string::ToString, sync::Arc, vec::Vec};
    use alloy_consensus::{BlockHeader, Header, Transaction};
    use alloy_primitives::{keccak256, Address, Bytes, U256};
    use core::cell::RefCell;
    use reth_chainspec::{EthChainSpec, EthereumHardforks};
    use reth_ethereum_primitives::{Block, TxType};
    use reth_evm::{
        execute::BlockExecutor,
        revm::{
            context_interface::ContextTr,
            database::State,
            interpreter::{interpreter::EthInterpreter, CallInputs, CallOutcome},
            Inspector,
        },
        ConfigureEvm,
    };
    use reth_primitives_traits::SealedHeader;
    use stateless::{
        validation::StatelessValidationError, ExecutionWitness, UncompressedPublicKey,
    };

    use crate::validation::{
        compute_ancestor_hashes, validate_block_consensus, WitnessDatabase,
        BLOCKHASH_ANCESTOR_LIMIT,
    };

    const ECRECOVER_ADDRESS: Address =
        Address::new([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]);
    const ECRECOVER_GAS_COST: u64 = 3_000;

    fn hint_for_precompile_input(input: &[u8]) -> Option<EcrecoverHint> {
        let mut padded = [0u8; 128];
        let copy_len = input.len().min(128);
        padded[..copy_len].copy_from_slice(&input[..copy_len]);
        // Mirror `revm_precompile::secp256k1::ec_recover_run` prechecks.
        if !(padded[32..63].iter().all(|&b| b == 0) && matches!(padded[63], 27 | 28)) {
            return None;
        }
        let msg: [u8; 32] = padded[0..32].try_into().ok()?;
        let recid = padded[63] - 27;
        let r = U256::from_be_slice(&padded[64..96]);
        let s = U256::from_be_slice(&padded[96..128]);
        compute_ecrecover_hint(&msg, r, s, recid)
    }

    struct SecpCollector {
        pending: Vec<Option<Bytes>>,
        hints: Rc<RefCell<Vec<EcrecoverHint>>>,
    }

    impl<CTX> Inspector<CTX, EthInterpreter> for SecpCollector
    where
        CTX: ContextTr,
    {
        fn call(&mut self, context: &mut CTX, inputs: &mut CallInputs) -> Option<CallOutcome> {
            let captured = (inputs.bytecode_address == ECRECOVER_ADDRESS
                && inputs.gas_limit >= ECRECOVER_GAS_COST)
                .then(|| inputs.input.bytes(context));
            self.pending.push(captured);
            None
        }

        fn call_end(&mut self, _context: &mut CTX, inputs: &CallInputs, outcome: &mut CallOutcome) {
            let Some(Some(input)) = self.pending.pop() else {
                return;
            };
            if !outcome.was_precompile_called || inputs.bytecode_address != ECRECOVER_ADDRESS {
                return;
            }
            if let Some(hint) = hint_for_precompile_input(&input) {
                self.hints.borrow_mut().push(hint);
            }
        }
    }

    fn exec_error(e: impl ToString) -> StatelessValidationError {
        StatelessValidationError::StatelessExecutionFailed(e.to_string())
    }

    /// Executes `block` natively under `chain_spec` over `witness` and returns
    /// every transaction `R.y` plus every in-range `ecrecover` (`0x01`) and
    /// EIP-7702 hint in guest execution order.
    pub fn compute_for_block(
        block: &Block,
        signers: &[UncompressedPublicKey],
        witness: &ExecutionWitness,
        chain_spec: &crate::ChainSpec,
    ) -> Result<SecpHints, StatelessValidationError> {
        if chain_spec.is_homestead_active_at_block(block.header.number) {
            for tx in &block.body.transactions {
                if tx.signature().s() > alloy_consensus::crypto::SECP256K1N_HALF {
                    return Err(StatelessValidationError::HomesteadSignatureNotNormalized);
                }
            }
        }
        let current_block = crate::recover_block(block.clone(), signers.to_vec())?;
        let mut tx_r_y = Vec::with_capacity(block.body.transactions.len());
        for tx in &block.body.transactions {
            let sig = tx.signature();
            let r_y = compute_nonce_y(sig.r(), u8::from(sig.v()))
                .ok_or(StatelessValidationError::SignerRecovery)?;
            tx_r_y.push(r_y);
        }

        let spec_chain_id = U256::from(chain_spec.chain().id());
        let chain_spec = Arc::new(chain_spec.clone());
        let evm_config = crate::EthEvmConfig::new(chain_spec.clone());

        let mut ancestor_headers: Vec<_> = witness
            .headers
            .iter()
            .map(|bytes| {
                let hash = keccak256(bytes);
                alloy_rlp::decode_exact::<Header>(bytes)
                    .map(|h| SealedHeader::new(h, hash))
                    .map_err(|_| StatelessValidationError::HeaderDeserializationFailed)
            })
            .collect::<Result<_, _>>()?;
        ancestor_headers.sort_by_key(|header| header.number());
        let count = ancestor_headers.len();
        if count > BLOCKHASH_ANCESTOR_LIMIT {
            return Err(StatelessValidationError::AncestorHeaderLimitExceeded {
                count,
                limit: BLOCKHASH_ANCESTOR_LIMIT,
            });
        }
        let ancestor_hashes = compute_ancestor_hashes(&current_block, &ancestor_headers)?;
        let parent = ancestor_headers
            .last()
            .ok_or(StatelessValidationError::MissingAncestorHeader)?;
        validate_block_consensus(chain_spec, &current_block, parent)?;

        let (trie, bytecode) = crate::Trie::new_with_codes(witness, parent.state_root)?;
        let db = WitnessDatabase::new(&trie, bytecode, ancestor_hashes);
        let mut state = State::builder().with_database(db).build();

        let ecrecover = Rc::new(RefCell::new(Vec::new()));
        let mut collector = SecpCollector {
            pending: Vec::new(),
            hints: Rc::clone(&ecrecover),
        };
        let evm_env = evm_config
            .evm_env(current_block.sealed_block().header())
            .map_err(exec_error)?;
        let evm = evm_config.evm_with_env_and_inspector(&mut state, evm_env, &mut collector);
        let ctx = evm_config
            .context_for_block(current_block.sealed_block())
            .map_err(exec_error)?;
        let mut executor = evm_config.create_executor(evm, ctx);
        executor.apply_pre_execution_changes().map_err(exec_error)?;
        for tx in current_block.transactions_recovered() {
            // Mirror `revm_handler::pre_execution::apply_auth_list` and
            // `alloy_eip7702::SignedAuthorization::recover_authority` prechecks:
            // authorities recover in pre-execution before the tx's EVM calls run.
            if tx.tx_type() == TxType::Eip7702 {
                for auth in tx.authorization_list().into_iter().flatten() {
                    if !auth.chain_id().is_zero() && *auth.chain_id() != spec_chain_id {
                        continue;
                    }
                    if auth.nonce() == u64::MAX {
                        continue;
                    }
                    if auth.y_parity() > 1 || auth.s() > alloy_consensus::crypto::SECP256K1N_HALF {
                        continue;
                    }
                    let msg = auth.inner().signature_hash().0;
                    if let Some(hint) =
                        compute_ecrecover_hint(&msg, auth.r(), auth.s(), auth.y_parity())
                    {
                        ecrecover.borrow_mut().push(hint);
                    }
                }
            }
            executor.execute_transaction(tx).map_err(exec_error)?;
        }
        executor
            .apply_post_execution_changes()
            .map_err(exec_error)?;
        drop(collector);

        let ecrecover = match Rc::try_unwrap(ecrecover) {
            Ok(cell) => cell.into_inner(),
            Err(shared) => shared.borrow().clone(),
        };
        Ok(SecpHints { tx_r_y, ecrecover })
    }
}
