use crate::{CallInput, InstructionResult, InterpreterAction};
use core::{
    cell::Ref,
    ops::{Deref, Range},
};
use primitives::{hardfork::SpecId, Address, Bytes, B256, U256};

/// Instruction pointer threaded through the run loop in a register.
///
/// An instruction receives the pointer to the byte after its opcode and returns the pointer
/// to the next opcode. A null pointer means the frame halted or yielded: an
/// [`InterpreterAction`] has been set (`Interpreter::halt*` / `Interpreter::set_action_at`)
/// and the loop stops. Those helpers produce the null; an instruction returns it directly, or
/// returns its own null after a helper it called has already halted the frame (the call/create
/// range and gas helpers, `Interpreter::resize_memory`).
pub type Ip = *const u8;

/// Trait for fetching inputs of the call.
pub trait InputsTr {
    /// Returns target address of the call.
    fn target_address(&self) -> Address;
    /// Returns bytecode address of the call. For DELEGATECALL this address will be different from target address.
    /// And if initcode is called this address will be [`None`].
    fn bytecode_address(&self) -> Option<&Address>;
    /// Returns caller address of the call.
    fn caller_address(&self) -> Address;
    /// Returns input of the call.
    fn input(&self) -> &CallInput;
    /// Returns call value of the call.
    fn call_value(&self) -> U256;
}

/// Trait needed for legacy bytecode.
///
/// Used in [`bytecode::opcode::CODECOPY`] and [`bytecode::opcode::CODESIZE`] opcodes.
pub trait LegacyBytecode {
    /// Returns current bytecode original length. Used in [`bytecode::opcode::CODESIZE`] opcode.
    fn bytecode_len(&self) -> usize;
    /// Returns current bytecode original slice. Used in [`bytecode::opcode::CODECOPY`] opcode.
    fn bytecode_slice(&self) -> &[u8];
}

/// Trait for Interpreter to be able to jump
pub trait Jumps {
    /// Absolute jumps require checking for overflow and if target is a jump destination
    /// from jump table.
    fn absolute_jump(&mut self, offset: usize);
    /// Check legacy jump destination from jump table.
    fn is_valid_legacy_jump(&mut self, offset: usize) -> bool;
    /// Returns current program counter.
    fn pc(&self) -> usize;
    /// Returns instruction opcode.
    fn opcode(&self) -> u8;
    /// Returns the persisted instruction pointer (where a frame starts or resumes).
    fn ip(&self) -> Ip;
    /// Persists the instruction pointer (where a yielding frame resumes).
    fn set_ip(&mut self, ip: Ip);
    /// Pointer to the instruction at `offset`, already validated with
    /// [`is_valid_legacy_jump`](Self::is_valid_legacy_jump).
    fn jump_target(&self, offset: usize) -> Ip;
    /// Program counter of `ip`.
    fn pc_of(&self, ip: Ip) -> usize;
}

/// Zero-sized type-equality witness guaranteeing `A` and `B` are the same type.
///
/// Only constructible via the crate-private `Self::REFL`, so external safe trait
/// implementations can never forge a witness for a concrete type.
#[doc(hidden)]
pub struct TypeWitness<A, B>(core::marker::PhantomData<(*mut A, *mut B)>);

impl<A, B> core::fmt::Debug for TypeWitness<A, B> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("TypeWitness")
    }
}

impl<A, B> Clone for TypeWitness<A, B> {
    #[inline(always)]
    fn clone(&self) -> Self {
        *self
    }
}

impl<A, B> Copy for TypeWitness<A, B> {}

impl<T> TypeWitness<T, T> {
    pub(crate) const REFL: Self = Self(core::marker::PhantomData);
}

impl<A, B> TypeWitness<A, B> {
    #[inline(always)]
    pub(crate) fn as_ref(self, value: &A) -> &B {
        // SAFETY: `TypeWitness<A, B>` has a private field and is only constructible
        // via `TypeWitness::<T, T>::REFL` (invariant in both parameters), so `A == B`.
        unsafe { &*core::ptr::from_ref(value).cast::<B>() }
    }

    #[cfg(any(
        test,
        all(
            target_arch = "riscv64",
            target_os = "none",
            feature = "push-jump-fusion",
            not(feature = "jolt-byte-swap")
        )
    ))]
    #[inline(always)]
    pub(crate) fn as_mut(self, value: &mut A) -> &mut B {
        // SAFETY: `TypeWitness<A, B>` has a private field and is only constructible
        // via `TypeWitness::<T, T>::REFL` (invariant in both parameters), so `A == B`.
        unsafe { &mut *core::ptr::from_mut(value).cast::<B>() }
    }
}

/// Trait for Interpreter memory operations.
pub trait MemoryTr {
    /// Sets memory data at given offset from data with a given data_offset and len.
    ///
    /// # Panics
    ///
    /// Panics if range is out of scope of allocated memory.
    fn set_data(&mut self, memory_offset: usize, data_offset: usize, len: usize, data: &[u8]);

    /// Inner clone part of memory from global context to local context.
    /// This is used to clone calldata to memory.
    ///
    /// # Panics
    ///
    /// Panics if range is out of scope of allocated memory.
    fn set_data_from_global(
        &mut self,
        memory_offset: usize,
        data_offset: usize,
        len: usize,
        data_range: Range<usize>,
    );

    /// Memory slice with global range. This range
    ///
    /// # Panics
    ///
    /// Panics if range is out of scope of allocated memory.
    fn global_slice(&self, range: Range<usize>) -> Ref<'_, [u8]>;

    /// Offset of local context of memory.
    fn local_memory_offset(&self) -> usize;

    /// Sets memory data at given offset.
    ///
    /// # Panics
    ///
    /// Panics if range is out of scope of allocated memory.
    fn set(&mut self, memory_offset: usize, data: &[u8]);

    /// Returns memory size.
    fn size(&self) -> usize;

    /// Copies memory data from source to destination.
    ///
    /// # Panics
    /// Panics if range is out of scope of allocated memory.
    fn copy(&mut self, destination: usize, source: usize, len: usize);

    /// Memory slice with range
    ///
    /// # Panics
    ///
    /// Panics if range is out of scope of allocated memory.
    fn slice(&self, range: Range<usize>) -> Ref<'_, [u8]>;

    /// Memory slice len
    ///
    /// Uses [`slice`][MemoryTr::slice] internally.
    fn slice_len(&self, offset: usize, len: usize) -> impl Deref<Target = [u8]> + '_ {
        self.slice(offset..offset + len)
    }

    /// Reads the 32-byte big-endian word at `offset` (MLOAD).
    ///
    /// # Panics
    ///
    /// Panics if `offset + 32` is out of scope of allocated memory.
    fn get_u256(&self, offset: usize) -> U256 {
        U256::try_from_be_slice(&self.slice_len(offset, 32)).unwrap()
    }

    /// Reads the 32-byte big-endian word at global `offset` (CALLDATALOAD on shared buffer).
    #[inline]
    fn get_u256_global(&self, offset: usize) -> U256 {
        U256::try_from_be_slice(&self.global_slice(offset..offset + 32)).unwrap()
    }

    /// Writes `value` as a 32-byte big-endian word at `offset` (MSTORE).
    ///
    /// # Panics
    ///
    /// Panics if `offset + 32` is out of scope of allocated memory.
    fn set_u256(&mut self, offset: usize, value: U256) {
        self.set(offset, &value.to_be_bytes::<32>());
    }

    /// Returns a type-equality witness for concrete [`crate::SharedMemory`].
    #[doc(hidden)]
    #[inline(always)]
    fn memory_witness() -> Option<TypeWitness<Self, crate::SharedMemory>>
    where
        Self: Sized,
    {
        None
    }

    /// Resizes memory to new size
    ///
    /// # Note
    ///
    /// It checks if the memory allocation fits under gas cap.
    fn resize(&mut self, new_size: usize) -> bool;

    /// Returns `true` if the `new_size` for the current context memory will
    /// make the shared buffer length exceed the `memory_limit`.
    #[cfg(feature = "memory_limit")]
    fn limit_reached(&self, offset: usize, len: usize) -> bool;
}

/// Functions needed for Interpreter Stack operations.
pub trait StackTr {
    /// Whether comparing the top operands and then popping the result can
    /// instead pop the original operands without observable stack side effects.
    /// Custom stacks retain their original operations unless they opt in.
    #[cfg(feature = "push-jump-fusion")]
    fn can_elide_test_result(&self) -> bool {
        false
    }

    /// Returns true only when a push would succeed and immediately popping that
    /// value has no effect on the observable stack state.
    /// Custom stacks keep their original operations unless they opt in.
    #[cfg(feature = "push-jump-fusion")]
    fn can_elide_push_pop(&self) -> bool {
        false
    }

    /// Discards the top `n` items without checking stack depth.
    ///
    /// # Safety
    ///
    /// Caller must ensure `self.has_items(n)`.
    #[cfg(feature = "push-jump-fusion")]
    #[inline]
    unsafe fn discard_unchecked(&mut self, n: usize) {
        for _ in 0..n {
            let _ = self.pop();
        }
    }

    /// Returns stack length.
    fn len(&self) -> usize;

    /// Returns `true` when at least `n` initialized elements sit on the stack,
    /// satisfying the depth precondition for unchecked peeks, pops, and discards.
    #[inline]
    fn has_items(&self, n: usize) -> bool {
        self.len() >= n
    }

    /// Returns stack content.
    fn data(&self) -> &[U256];

    /// Returns `true` if stack is empty.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Clears the stack.
    fn clear(&mut self);

    /// Pushes values to the stack.
    ///
    /// Returns `true` if push was successful, `false` if stack overflow.
    ///
    /// # Note
    /// Error is internally set in interpreter.
    #[must_use]
    fn push(&mut self, value: U256) -> bool;

    /// Pushes slice to the stack.
    ///
    /// Returns `true` if push was successful, `false` if stack overflow.
    ///
    /// # Note
    /// Error is internally set in interpreter.
    fn push_slice(&mut self, slice: &[u8]) -> bool;

    /// Pushes B256 value to the stack.
    ///
    /// Internally converts B256 to U256 and then calls [`StackTr::push`].
    #[must_use]
    fn push_b256(&mut self, value: B256) -> bool {
        self.push(value.into())
    }

    /// Pops value from the stack.
    #[must_use]
    fn popn<const N: usize>(&mut self) -> Option<[U256; N]>;

    /// Pop N values from the stack and return top value.
    #[must_use]
    fn popn_top<const POPN: usize>(&mut self) -> Option<([U256; POPN], &mut U256)>;

    /// Pops `POPN` values and returns a mutable reference to the new top without bounds checks.
    ///
    /// # Safety
    ///
    /// Caller must ensure `self.has_items(POPN + 1)`.
    #[inline]
    unsafe fn popn_top_unchecked<const POPN: usize>(&mut self) -> ([U256; POPN], &mut U256) {
        self.popn_top().expect("stack underflow")
    }

    /// Peeks the `n`-th item from the top (0 = top) without bounds checks.
    ///
    /// # Safety
    ///
    /// Caller must ensure `self.has_items(n + 1)`.
    #[inline]
    unsafe fn peek_unchecked(&self, n: usize) -> &U256 {
        let data = self.data();
        let idx = data.len().checked_sub(1 + n).expect("stack underflow");
        &data[idx]
    }

    /// Returns top value from the stack.
    #[must_use]
    fn top(&mut self) -> Option<&mut U256> {
        self.popn_top().map(|([], top)| top)
    }

    /// Pops one value from the stack.
    #[must_use]
    fn pop(&mut self) -> Option<U256> {
        self.popn::<1>().map(|[value]| value)
    }

    /// Pops address from the stack.
    ///
    /// Internally call [`StackTr::pop`] and converts [`U256`] into [`Address`].
    #[must_use]
    fn pop_address(&mut self) -> Option<Address> {
        self.pop().map(|value| Address::from(value.to_be_bytes()))
    }

    /// Exchanges two values on the stack.
    ///
    /// Indexes are based from the top of the stack.
    /// `n` is the first index, and the second index is calculated as `n + m`.
    ///
    /// Returns `true` if swap was successful, `false` if stack underflow.
    #[must_use]
    fn exchange(&mut self, n: usize, m: usize) -> bool;

    /// Duplicates the `N`th value from the top of the stack.
    ///
    /// Index is based from the top of the stack.
    ///
    /// Returns `true` if duplicate was successful, `false` if stack underflow.
    #[must_use]
    fn dup(&mut self, n: usize) -> bool;

    /// Returns a type-equality witness for concrete [`crate::Stack`].
    #[doc(hidden)]
    #[inline(always)]
    fn stack_witness() -> Option<TypeWitness<Self, crate::Stack>>
    where
        Self: Sized,
    {
        None
    }
}

/// Returns return data.
pub trait ReturnData {
    /// Returns return data.
    fn buffer(&self) -> &Bytes;

    /// Sets return buffer.
    fn set_buffer(&mut self, bytes: Bytes);

    /// Clears return buffer.
    fn clear(&mut self) {
        self.set_buffer(Bytes::new());
    }
}

/// Trait controls execution of the loop.
///
/// The run loop itself stops on the null [`Ip`] returned by the instruction that set the
/// action; these methods serve single-stepping callers such as inspectors.
pub trait LoopControl {
    /// Returns `true` while no action is set.
    fn is_not_end(&self) -> bool;
    /// Is end of the loop.
    #[inline]
    fn is_end(&self) -> bool {
        !self.is_not_end()
    }
    /// Set return action.
    fn set_action(&mut self, action: InterpreterAction);
    /// Returns the current action.
    fn action(&mut self) -> &mut Option<InterpreterAction>;
    /// Returns instruction result
    #[inline]
    fn instruction_result(&mut self) -> Option<InstructionResult> {
        self.action()
            .as_ref()
            .and_then(|action| action.instruction_result())
    }
}

/// Runtime flags that control interpreter execution behavior.
pub trait RuntimeFlag {
    /// Returns true if the current execution context is static (read-only).
    fn is_static(&self) -> bool;
    /// Returns the current EVM specification ID.
    fn spec_id(&self) -> SpecId;
}

/// Trait for interpreter execution.
pub trait Interp {
    /// The instruction type.
    type Instruction;
    /// The action type returned after execution.
    type Action;

    /// Runs the interpreter with the given instruction table.
    fn run(&mut self, instructions: &[Self::Instruction; 256]) -> Self::Action;
}

/// Trait defining the component types used by an interpreter implementation.
pub trait InterpreterTypes {
    /// Stack implementation type.
    type Stack: StackTr;
    /// Memory implementation type.
    type Memory: MemoryTr;
    /// Bytecode implementation type.
    type Bytecode: Jumps + LoopControl + LegacyBytecode;
    /// Return data implementation type.
    type ReturnData: ReturnData;
    /// Input data implementation type.
    type Input: InputsTr;
    /// Runtime flags implementation type.
    type RuntimeFlag: RuntimeFlag;
    /// Extended functionality type.
    type Extend;
    /// Output type for execution results.
    type Output;
}
