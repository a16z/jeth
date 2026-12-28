//! Hand-rolled untrusted-advice plumbing.
//!
//! Deliberately NOT `#[jolt::advice]`: the macro's proven-pass read goes
//! through the Pod `AdviceTapeIO` machinery (`new_from_advice_tape` →
//! `read_slice` alignment arithmetic); the resolver hot path wants the bare
//! `ADVICE_LD`. Semantics are identical — pass 1 (`compute_advice` feature)
//! runs the body and appends the value to the byte FIFO tape; the proven pass
//! skips the body and reads the tape in call order.
//!
//! Build matrix:
//! - riscv64 + `advice-tape` + `compute_advice`: body runs, value written to tape.
//! - riscv64 + `advice-tape`, no `compute_advice`: 1-row `ADVICE_LD` read.
//! - `portable`: body runs directly on every target, including with `advice-tape`.
//! - riscv64 without `portable` or `advice-tape`: rejected at compile time.
//! - native: body runs directly. With `native-advice`, an explicit recording
//!   scope also collects the words; otherwise execution remains tape-free.
//!
//! Every consumed advice value MUST be locally verified at its consumption
//! site: the header state root is prover-chosen, so the final root comparison
//! verifies nothing about advice.

/// One u64 of untrusted advice. `$body` must be an expression evaluating to
/// `u64`; it is compiled OUT of the proven ELF entirely (so it may reference
/// pass-1-only state, e.g. a digest index map behind
/// `#[cfg(feature = "compute_advice")]`).
macro_rules! advice_u64 {
    ($body:expr) => {{
        #[cfg(all(
            target_arch = "riscv64",
            feature = "advice-tape",
            not(feature = "portable"),
            feature = "compute_advice"
        ))]
        {
            let v: u64 = $body;
            jolt::AdviceWriter::get().write_u64(v);
            v
        }
        #[cfg(all(
            target_arch = "riscv64",
            feature = "advice-tape",
            not(feature = "portable"),
            not(feature = "compute_advice")
        ))]
        {
            jolt::AdviceReader::get().read_u64()
        }
        #[cfg(not(all(
            target_arch = "riscv64",
            feature = "advice-tape",
            not(feature = "portable")
        )))]
        {
            let value: u64 = $body;
            #[cfg(feature = "native-advice")]
            $crate::advice::native::write_word(value);
            value
        }
    }};
}

/// `check_advice_eq!` on riscv64 (1-row `VirtualAssertEQ`; failure panics the
/// tracer — honest-prover bug ⇒ crash, never an invalid proof), `assert_eq!`
/// natively. Both operands must fit in registers.
macro_rules! advice_assert_eq {
    ($a:expr, $b:expr) => {{
        #[cfg(all(
            target_arch = "riscv64",
            feature = "advice-tape",
            not(feature = "portable")
        ))]
        {
            jolt::check_advice_eq!($a, $b)
        }
        #[cfg(not(all(
            target_arch = "riscv64",
            feature = "advice-tape",
            not(feature = "portable")
        )))]
        {
            assert_eq!($a, $b)
        }
    }};
}

pub(crate) use {advice_assert_eq, advice_u64};

#[cfg(all(feature = "native-advice", not(target_arch = "riscv64")))]
pub mod native {
    //! Collect the native execution's untrusted advice in guest FIFO order.
    extern crate std;
    use alloc::vec::Vec;
    use core::cell::RefCell;

    std::thread_local! {
        static TAPE: RefCell<Option<Vec<u8>>> = const { RefCell::new(None) };
    }

    struct Reset;

    impl Drop for Reset {
        fn drop(&mut self) {
            TAPE.with_borrow_mut(|slot| *slot = None);
        }
    }

    /// Record one execution on this thread. Reject nesting and discard partial
    /// advice if the closure unwinds.
    pub fn record<T>(run: impl FnOnce() -> T) -> Result<(T, Vec<u8>), &'static str> {
        TAPE.with_borrow_mut(|slot| {
            if slot.is_some() {
                return Err("native advice recording cannot be nested");
            }
            *slot = Some(Vec::new());
            Ok(())
        })?;
        let _reset = Reset;
        let result = run();
        let tape = TAPE
            .with_borrow_mut(Option::take)
            .ok_or("native advice recording scope was lost")?;
        Ok((result, tape))
    }

    pub(crate) fn write_word(value: u64) {
        TAPE.with_borrow_mut(|slot| {
            if let Some(tape) = slot {
                tape.extend_from_slice(&value.to_le_bytes());
            }
        });
    }

    #[no_mangle]
    pub extern "C" fn jeth_advice_write_u64(value: u64) {
        write_word(value);
    }

    #[cfg(test)]
    mod tests {
        use super::{record, std, write_word};

        #[test]
        fn records_fifo_words_and_leaves_unselected_execution_alone() {
            write_word(99);
            let (value, tape) = record(|| {
                write_word(0x0102_0304_0506_0708);
                super::jeth_advice_write_u64(17);
                42
            })
            .expect("record");
            assert_eq!(value, 42);
            let expected: alloc::vec::Vec<_> = [0x0102_0304_0506_0708u64, 17]
                .into_iter()
                .flat_map(u64::to_le_bytes)
                .collect();
            assert_eq!(tape, expected);
            assert!(record(|| ()).expect("next recording").1.is_empty());
        }

        #[test]
        fn nesting_does_not_replace_the_outer_tape() {
            let ((), tape) = record(|| {
                write_word(1);
                assert!(record(|| write_word(99)).is_err());
                write_word(2);
            })
            .expect("outer recording");
            assert_eq!(tape.len(), 16);
            assert_eq!(&tape[8..], &2u64.to_le_bytes());
        }

        #[test]
        fn concurrent_recordings_keep_separate_tapes() {
            let ((), outer) = record(|| {
                write_word(1);
                let other = std::thread::spawn(|| record(|| write_word(2)).expect("worker record"))
                    .join()
                    .expect("worker joins");
                assert_eq!(other.1, 2u64.to_le_bytes());
                write_word(3);
            })
            .expect("outer record");
            assert_eq!(outer.len(), 16);
            assert_eq!(&outer[..8], &1u64.to_le_bytes());
            assert_eq!(&outer[8..], &3u64.to_le_bytes());
        }

        #[test]
        fn unwinding_discards_partial_advice() {
            let result = std::panic::catch_unwind(|| {
                let _ = record(|| {
                    write_word(123);
                    panic!("test unwind");
                });
            });
            assert!(result.is_err());
            let ((), tape) = record(|| write_word(7)).expect("record after unwind");
            assert_eq!(tape, 7u64.to_le_bytes());
        }

        #[test]
        fn advice_smoke_records_the_sentinel_word() {
            let ((), tape) = record(crate::advice::advice_smoke).expect("record");
            assert_eq!(tape, [0x31, 0x76, 0x64, 0x61, 0x68, 0x74, 0x65, 0x6a]);
        }

        #[test]
        fn trie_hashing_records_the_node_payload_length() {
            let mut trie = zeth_mpt::CachedTrie::default();
            trie.insert([0xab], [1, 2, 3]);
            let (_, tape) = record(|| trie.hash()).expect("record");
            // RLP payload of the one leaf: path `82 20 ab`, value `83 01 02 03`.
            assert_eq!(tape, [7, 0, 0, 0, 0, 0, 0, 0]);
        }
    }
}

/// Tape hooks for the vendored zeth-mpt (`crates/vendor/zeth-mpt/src/mpt/advice.rs`),
/// which carries no jolt dependency of its own: the intrinsics the macros above
/// use, exported as C symbols and marked for inlining so LTO can fold them into
/// the zeth-mpt call sites. Gated like the macros, so a compute/proven feature
/// mismatch between the two crates fails to link instead of misreading the tape.
#[cfg(all(
    target_arch = "riscv64",
    feature = "advice-tape",
    not(feature = "portable")
))]
mod hooks {
    #[cfg(feature = "compute_advice")]
    #[no_mangle]
    #[inline(always)]
    pub extern "C" fn jeth_advice_write_u64(value: u64) {
        jolt::AdviceWriter::get().write_u64(value);
    }

    #[cfg(not(feature = "compute_advice"))]
    #[no_mangle]
    #[inline(always)]
    pub extern "C" fn jeth_advice_read_u64() -> u64 {
        jolt::AdviceReader::get().read_u64()
    }

    #[no_mangle]
    #[inline(always)]
    pub extern "C" fn jeth_advice_assert_eq_u64(left: u64, right: u64) {
        jolt::check_advice_eq!(left, right)
    }
}

/// Tape-alignment sentinel — the first advice value of every run (~6 proven
/// rows). Turns "forgot to thread the tape / mismatched ELF pair" into an
/// instant, unambiguous panic instead of a misaligned-tape heisenbug later.
pub fn advice_smoke() {
    const SENTINEL: u64 = 0x6a65_7468_6164_7631;
    let v = advice_u64!(SENTINEL);
    advice_assert_eq!(v, SENTINEL);
}

/// Host-supplied BLS12-381 pairing residue witness for one KZG point evaluation
/// (ePrint 2024/640), carried in the JEF container under `FLAG_KZG_WITNESSES`.
///
/// The guest verifies canonical limbs, cyclotomic-subgroup membership, and the
/// root identity locally, aborting on any invalid witness.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KzgWitness {
    /// `0`: absent (guest runs full final exponentiation); `1`: `limbs` holds `w`.
    pub available: u64,
    pub limbs: [[u64; 6]; 12],
}

impl KzgWitness {
    pub const fn absent() -> Self {
        Self {
            available: 0,
            limbs: [[0; 6]; 12],
        }
    }

    pub const fn root(limbs: [[u64; 6]; 12]) -> Self {
        Self {
            available: 1,
            limbs,
        }
    }
}

pub mod bls_hints;
pub mod div_hints;

#[cfg(all(feature = "std", not(all(target_arch = "riscv64", target_os = "none"))))]
pub(crate) use inspect_block::run_block_with_inspector;

#[cfg(all(feature = "std", not(all(target_arch = "riscv64", target_os = "none"))))]
mod inspect_block {
    use alloc::{string::ToString, sync::Arc, vec::Vec};
    use alloy_consensus::{BlockHeader, Header};
    use alloy_primitives::{keccak256, Address, Bytes};
    use core::ops::{Deref, DerefMut};
    use reth_ethereum_primitives::Block;
    use reth_evm::{
        eth::{EthBlockExecutor, EthEvmContext},
        execute::BlockExecutor,
        precompiles::PrecompilesMap,
        revm::{
            context::{BlockEnv, CfgEnv, Evm as RevmEvm, TxEnv},
            context_interface::result::{EVMError, HaltReason, ResultAndState},
            database::State,
            handler::{instructions::EthInstructions, EthFrame},
            interpreter::interpreter::EthInterpreter,
            primitives::hardfork::SpecId,
            Context, InspectEvm, InspectSystemCallEvm, Inspector,
        },
        ConfigureEvm, Evm, EvmEnv,
    };
    use reth_evm_ethereum::RethReceiptBuilder;
    use reth_primitives_traits::SealedHeader;
    use stateless::{
        validation::StatelessValidationError, ExecutionWitness, UncompressedPublicKey,
    };

    use crate::validation::{
        compute_ancestor_hashes, validate_block_consensus, WitnessDatabase,
        BLOCKHASH_ANCESTOR_LIMIT,
    };

    /// Wraps `RevmEvm` so both regular transactions and EIP-4788/2935/7002/7251
    /// system calls drive the `Inspector`, matching guest opcode order.
    struct SystemInspectingEvm<DB: reth_evm::Database, I> {
        inner: RevmEvm<
            EthEvmContext<DB>,
            I,
            EthInstructions<EthInterpreter, EthEvmContext<DB>>,
            PrecompilesMap,
            EthFrame,
        >,
    }

    impl<DB: reth_evm::Database, I> Deref for SystemInspectingEvm<DB, I> {
        type Target = EthEvmContext<DB>;

        fn deref(&self) -> &Self::Target {
            &self.inner.ctx
        }
    }

    impl<DB: reth_evm::Database, I> DerefMut for SystemInspectingEvm<DB, I> {
        fn deref_mut(&mut self) -> &mut Self::Target {
            &mut self.inner.ctx
        }
    }

    impl<DB, I> Evm for SystemInspectingEvm<DB, I>
    where
        DB: reth_evm::Database,
        I: Inspector<EthEvmContext<DB>>,
    {
        type DB = DB;
        type Tx = TxEnv;
        type Error = EVMError<DB::Error>;
        type HaltReason = HaltReason;
        type Spec = SpecId;
        type BlockEnv = BlockEnv;
        type Precompiles = PrecompilesMap;
        type Inspector = I;

        fn block(&self) -> &Self::BlockEnv {
            &self.block
        }

        fn cfg_env(&self) -> &CfgEnv<Self::Spec> {
            &self.cfg
        }

        fn chain_id(&self) -> u64 {
            self.cfg.chain_id
        }

        fn transact_raw(
            &mut self,
            tx: Self::Tx,
        ) -> Result<ResultAndState<Self::HaltReason>, Self::Error> {
            self.inner.inspect_tx(tx)
        }

        fn transact_system_call(
            &mut self,
            caller: Address,
            contract: Address,
            data: Bytes,
        ) -> Result<ResultAndState<Self::HaltReason>, Self::Error> {
            self.inner
                .inspect_system_call_with_caller(caller, contract, data)
        }

        fn finish(self) -> (Self::DB, EvmEnv<Self::Spec>) {
            let Context {
                block: block_env,
                cfg: cfg_env,
                journaled_state,
                ..
            } = self.inner.ctx;
            (journaled_state.database, EvmEnv { block_env, cfg_env })
        }

        fn set_inspector_enabled(&mut self, _enabled: bool) {}

        fn components(&self) -> (&Self::DB, &Self::Inspector, &Self::Precompiles) {
            (
                &self.inner.ctx.journaled_state.database,
                &self.inner.inspector,
                &self.inner.precompiles,
            )
        }

        fn components_mut(
            &mut self,
        ) -> (&mut Self::DB, &mut Self::Inspector, &mut Self::Precompiles) {
            (
                &mut self.inner.ctx.journaled_state.database,
                &mut self.inner.inspector,
                &mut self.inner.precompiles,
            )
        }
    }

    fn exec_error(e: impl ToString) -> StatelessValidationError {
        StatelessValidationError::StatelessExecutionFailed(e.to_string())
    }

    pub(crate) fn run_block_with_inspector<I>(
        block: &Block,
        signers: &[UncompressedPublicKey],
        witness: &ExecutionWitness,
        chain_spec: &crate::ChainSpec,
        inspector: &mut I,
    ) -> Result<(), StatelessValidationError>
    where
        for<'a> I: Inspector<
            EthEvmContext<&'a mut State<WitnessDatabase<'a, crate::Trie>>>,
            EthInterpreter,
        >,
    {
        let current_block = crate::recover_block(block.clone(), signers.to_vec())?;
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
        validate_block_consensus(chain_spec.clone(), &current_block, parent)?;

        let (trie, bytecode) = crate::Trie::new_with_codes(witness, parent.state_root)?;
        let db = WitnessDatabase::new(&trie, bytecode, ancestor_hashes);
        let mut state = State::builder().with_database(db).build();

        let evm_env = evm_config
            .evm_env(current_block.sealed_block().header())
            .map_err(exec_error)?;
        let evm = evm_config.evm_with_env_and_inspector(&mut state, evm_env, inspector);
        let ctx = evm_config
            .context_for_block(current_block.sealed_block())
            .map_err(exec_error)?;
        let mut executor = EthBlockExecutor::new(
            SystemInspectingEvm {
                inner: evm.into_inner(),
            },
            ctx,
            chain_spec,
            RethReceiptBuilder::default(),
        );
        executor.apply_pre_execution_changes().map_err(exec_error)?;
        for tx in current_block.transactions_recovered() {
            executor.execute_transaction(tx).map_err(exec_error)?;
        }
        executor
            .apply_post_execution_changes()
            .map_err(exec_error)?;
        Ok(())
    }
}

/// Queue and ePrint 2024/640 math for KZG pairing residue witnesses.
pub mod kzg_witnesses {
    use super::KzgWitness;
    use alloc::vec::Vec;
    use ark_bls12_381::Fq12;
    use ark_ff::{CyclotomicMultSubgroup, Field, Zero};

    /// `|x|` for BLS12-381 (`x = -0xd201_0000_0001_0000`).
    pub const ABS_X: u64 = 0xd201_0000_0001_0000;

    /// `(p - x)^(-1) mod ((p^4 - p^2 + 1) / r)`, little-endian u64 limbs.
    #[cfg(not(all(target_arch = "riscv64", target_os = "none")))]
    pub const ROOT_EXP: [u64; 20] = [
        0x4e66_2c16_110d_608f,
        0x8eab_f4a0_ee70_4cf4,
        0xd202_a25a_d907_82e2,
        0x1b66_a57f_35d9_f0ec,
        0x66bd_bb50_b060_7859,
        0x4bb7_cd94_0d0c_c31f,
        0x7946_d556_9dae_71bf,
        0x97e7_f89f_e8df_5a3b,
        0xc974_6bae_7613_02cd,
        0xfece_ee86_62eb_4f03,
        0xc9cb_0b92_4938_8683,
        0x2a41_3c3b_ea14_db86,
        0xbd48_8612_3d0c_55ee,
        0x2efb_4449_ca27_6299,
        0x4365_5ffc_898e_b627,
        0xfd80_c269_2316_f41c,
        0x5bef_97df_d768_416f,
        0xfe04_2a65_9057_bbfa,
        0x551a_96cd_4a6f_0f8e,
        0x000c_b0ed_eef3_2edd,
    ];

    #[derive(Default)]
    pub(crate) struct WitnessSection {
        pub(crate) available: Vec<u8>,
        pub(crate) roots: Vec<[[u64; 6]; 12]>,
    }

    struct Queue {
        section: WitnessSection,
        cursor: usize,
        root_cursor: usize,
    }

    impl Queue {
        const fn new() -> Self {
            Self {
                section: WitnessSection {
                    available: Vec::new(),
                    roots: Vec::new(),
                },
                cursor: 0,
                root_cursor: 0,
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

    pub(crate) fn load_section(section: WitnessSection) {
        with_queue(|queue| {
            queue.section = section;
            queue.cursor = 0;
            queue.root_cursor = 0;
        });
    }

    /// Replace the queued KZG witnesses for the upcoming block run.
    pub fn load(entries: Vec<KzgWitness>) {
        let mut available = Vec::with_capacity(entries.len());
        let mut roots = Vec::new();
        for entry in entries {
            match entry.available {
                0 => available.push(0),
                1 => {
                    available.push(1);
                    roots.push(entry.limbs);
                }
                _ => available.push(2),
            }
        }
        load_section(WitnessSection { available, roots });
    }

    /// Pop the next queued KZG witness in call order, or `None` when none remain.
    pub fn next() -> Option<KzgWitness> {
        with_queue(|queue| {
            let available = *queue.section.available.get(queue.cursor)?;
            queue.cursor += 1;
            if available == 1 {
                let limbs = queue.section.roots.get(queue.root_cursor).copied()?;
                queue.root_cursor += 1;
                Some(KzgWitness::root(limbs))
            } else {
                Some(KzgWitness {
                    available: u64::from(available),
                    limbs: [[0; 6]; 12],
                })
            }
        })
    }

    /// Return whether every queued KZG witness entry has been consumed.
    pub fn is_exhausted() -> bool {
        with_queue(|queue| {
            queue.cursor == queue.section.available.len()
                && queue.root_cursor == queue.section.roots.len()
        })
    }

    /// Abort if any queued KZG witness entry remains unconsumed.
    pub fn assert_exhausted() {
        assert!(is_exhausted(), "unconsumed kzg witnesses remaining");
    }

    /// Verify that `w` lies in the order-`(p^4 - p^2 + 1)` cyclotomic subgroup and
    /// satisfies `w^(p - x) * h == h^(p^6)` for `h = f^(p^2 + 1)`, which holds
    /// iff `f` has trivial BLS12-381 final exponentiation.
    pub fn check_witness(f: &Fq12, w: &Fq12) -> bool {
        // For nonzero w, w^(p^4) * w == w^(p^2) is equivalent to w^(p^4 - p^2 + 1) = 1.
        if w.is_zero() || w.frobenius_map(4) * w != w.frobenius_map(2) || f.is_zero() {
            return false;
        }
        let h = f.frobenius_map(2) * f;
        w.frobenius_map(1) * w.cyclotomic_exp([ABS_X]) * h == h.frobenius_map(6)
    }

    #[cfg(not(all(target_arch = "riscv64", target_os = "none")))]
    pub fn compute_root(f: &Fq12) -> Option<Fq12> {
        let a = f.frobenius_map(6) * f.inverse()?;
        let g = a.frobenius_map(2) * a;
        let w = g.cyclotomic_exp(ROOT_EXP);
        check_witness(f, &w).then_some(w)
    }

    #[cfg(not(all(target_arch = "riscv64", target_os = "none")))]
    pub fn to_limbs(w: &Fq12) -> [[u64; 6]; 12] {
        use ark_ff::PrimeField;
        let mut limbs = [[0; 6]; 12];
        for (dst, coefficient) in limbs.iter_mut().zip(w.to_base_prime_field_elements()) {
            *dst = coefficient.into_bigint().0;
        }
        limbs
    }

    #[cfg(not(all(target_arch = "riscv64", target_os = "none")))]
    pub fn witness_for_miller_output(f: &Fq12) -> KzgWitness {
        compute_root(f).map_or_else(KzgWitness::absent, |w| KzgWitness::root(to_limbs(&w)))
    }

    #[cfg(all(feature = "std", not(all(target_arch = "riscv64", target_os = "none"))))]
    pub use host::{compute_for_block, compute_for_block_with_spec};

    #[cfg(all(feature = "std", not(all(target_arch = "riscv64", target_os = "none"))))]
    mod host {
        use super::{std, witness_for_miller_output, KzgWitness};
        use alloc::vec::Vec;
        use alloy_primitives::Bytes;
        use ark_bls12_381::{Bls12_381, Fr, G1Affine, G2Affine};
        use ark_ec::{pairing::Pairing, AffineRepr, CurveGroup};
        use ark_ff::{BigInt, PrimeField};
        use ark_serialize::CanonicalDeserialize;
        use reth_ethereum_primitives::Block;
        use reth_evm::revm::{
            context_interface::ContextTr,
            interpreter::{interpreter::EthInterpreter, CallInputs, CallOutcome},
            precompile::{
                bls12_381_const::TRUSTED_SETUP_TAU_G2_BYTES,
                kzg_point_evaluation::{self, kzg_to_versioned_hash},
            },
            Inspector,
        };
        use stateless::{
            validation::StatelessValidationError, ExecutionWitness, UncompressedPublicKey,
        };

        type Prepared = <Bls12_381 as Pairing>::G2Prepared;

        fn fixed_points() -> Option<&'static [Prepared; 2]> {
            static PREPARED: std::sync::OnceLock<Option<[Prepared; 2]>> =
                std::sync::OnceLock::new();
            PREPARED
                .get_or_init(|| {
                    let tau =
                        G2Affine::deserialize_compressed(&TRUSTED_SETUP_TAU_G2_BYTES[..]).ok()?;
                    Some([(-G2Affine::generator()).into(), tau.into()])
                })
                .as_ref()
        }

        fn canonical_fr(bytes: &[u8; 32]) -> Option<Fr> {
            let mut limbs = [0u64; 4];
            for (dst, chunk) in limbs.iter_mut().rev().zip(bytes.as_chunks::<8>().0) {
                *dst = u64::from_be_bytes(*chunk);
            }
            Fr::from_bigint(BigInt::new(limbs))
        }

        fn witness_for_kzg_input(input: &[u8]) -> Option<KzgWitness> {
            if input.len() != 192 {
                return None;
            }
            let versioned_hash = &input[..32];
            let commitment_bytes = &input[96..144];
            if kzg_to_versioned_hash(commitment_bytes) != versioned_hash {
                return None;
            }
            let z_bytes: &[u8; 32] = input[32..64].try_into().ok()?;
            let y_bytes: &[u8; 32] = input[64..96].try_into().ok()?;
            let proof_bytes = &input[144..192];

            // Match the guest's parsing order: only calls that reach the pairing
            // check consume a witness entry.
            let commitment = G1Affine::deserialize_compressed(commitment_bytes).ok()?;
            let proof = G1Affine::deserialize_compressed(proof_bytes).ok()?;
            let z = canonical_fr(z_bytes)?;
            let y = canonical_fr(y_bytes)?;

            let lhs = (commitment.into_group() + proof.mul_bigint(z.into_bigint())
                - G1Affine::generator().mul_bigint(y.into_bigint()))
            .into_affine();
            let [neg_g2, tau_g2] = fixed_points()?;
            let f = Bls12_381::multi_miller_loop([lhs, proof], [neg_g2.clone(), tau_g2.clone()]).0;
            Some(witness_for_miller_output(&f))
        }

        struct KzgCollector {
            pending: Vec<Option<Bytes>>,
            witnesses: Vec<KzgWitness>,
        }

        impl<CTX> Inspector<CTX, EthInterpreter> for KzgCollector
        where
            CTX: ContextTr,
        {
            fn call(&mut self, context: &mut CTX, inputs: &mut CallInputs) -> Option<CallOutcome> {
                let captured = (inputs.bytecode_address == kzg_point_evaluation::ADDRESS
                    && inputs.gas_limit >= kzg_point_evaluation::GAS_COST
                    && inputs.input.len() == 192)
                    .then(|| inputs.input.bytes(context));
                self.pending.push(captured);
                None
            }

            fn call_end(
                &mut self,
                _context: &mut CTX,
                inputs: &CallInputs,
                outcome: &mut CallOutcome,
            ) {
                let Some(Some(input)) = self.pending.pop() else {
                    return;
                };
                if !outcome.was_precompile_called
                    || inputs.bytecode_address != kzg_point_evaluation::ADDRESS
                {
                    return;
                }
                if let Some(witness) = witness_for_kzg_input(&input) {
                    self.witnesses.push(witness);
                }
            }
        }

        /// Execute `block` natively over the unfiltered `witness` under `chain_spec`
        /// and return one [`KzgWitness`] per EIP-4844 point-evaluation call that
        /// reaches the pairing check, in guest execution order.
        pub fn compute_for_block_with_spec(
            block: &Block,
            signers: &[UncompressedPublicKey],
            witness: &ExecutionWitness,
            chain_spec: &crate::ChainSpec,
        ) -> Result<Vec<KzgWitness>, StatelessValidationError> {
            let mut collector = KzgCollector {
                pending: Vec::new(),
                witnesses: Vec::new(),
            };
            crate::advice::run_block_with_inspector(
                block,
                signers,
                witness,
                chain_spec,
                &mut collector,
            )?;
            Ok(collector.witnesses)
        }

        /// Execute `block` natively over the unfiltered `witness` on mainnet and
        /// return one [`KzgWitness`] per EIP-4844 point-evaluation call that
        /// reaches the pairing check, in guest execution order.
        pub fn compute_for_block(
            block: &Block,
            signers: &[UncompressedPublicKey],
            witness: &ExecutionWitness,
        ) -> Result<Vec<KzgWitness>, StatelessValidationError> {
            compute_for_block_with_spec(block, signers, witness, &crate::mainnet_spec())
        }
    }
}
