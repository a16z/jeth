use crate::{Interpreter, InterpreterTypes};
use core::marker::PhantomData;

/// Context passed to instruction implementations containing the interpreter and host.
///
/// Represented as a single pointer to the interpreter; the host pointer lives on `Interpreter`
/// while `run_plain`, `step`, or `with_host` is active so dispatch passes only `(ip, interpreter)`.
#[repr(transparent)]
pub struct InstructionContext<'a, H: ?Sized, ITy: InterpreterTypes> {
    /// Reference to the interpreter containing execution state (stack, memory, gas, etc).
    pub interpreter: &'a mut Interpreter<ITy>,
    _host: PhantomData<&'a mut H>,
}

impl<'a, H: ?Sized, ITy: InterpreterTypes> InstructionContext<'a, H, ITy> {
    /// Wraps an interpreter whose active host pointer is already installed.
    ///
    /// # Safety
    /// `interpreter.host` must hold a live, non-aliasing `*mut H` valid for `'a`.
    #[inline(always)]
    pub(crate) unsafe fn from_installed(interpreter: &'a mut Interpreter<ITy>) -> Self {
        Self {
            interpreter,
            _host: PhantomData,
        }
    }

    /// Reborrows the context for a nested instruction call.
    #[inline(always)]
    pub fn reborrow(&mut self) -> InstructionContext<'_, H, ITy> {
        InstructionContext {
            interpreter: &mut *self.interpreter,
            _host: PhantomData,
        }
    }

    /// Splits the context into disjoint mutable references to the interpreter and host.
    #[inline(always)]
    pub fn split(self) -> (&'a mut Interpreter<ITy>, &'a mut H) {
        // SAFETY: `InstructionContext` is only constructed while `interpreter.host` holds a
        // live, non-aliasing `*mut H` valid for `'a`.
        let host = unsafe { &mut *self.interpreter.host.as_ptr::<H>() };
        (self.interpreter, host)
    }

    /// Borrows both the interpreter and host mutably without consuming the context.
    #[inline(always)]
    pub fn split_mut(&mut self) -> (&mut Interpreter<ITy>, &mut H) {
        // SAFETY: `InstructionContext` is only constructed while `interpreter.host` holds a
        // live, non-aliasing `*mut H` valid for the borrow duration.
        let host = unsafe { &mut *self.interpreter.host.as_ptr::<H>() };
        (&mut *self.interpreter, host)
    }
}

impl<H: ?Sized, ITy: InterpreterTypes> std::fmt::Debug for InstructionContext<'_, H, ITy> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("InstructionContext")
            .field("host", &"<host>")
            .field("interpreter", &"<interpreter>")
            .finish()
    }
}
