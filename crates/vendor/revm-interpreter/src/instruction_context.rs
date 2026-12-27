use crate::{Interpreter, InterpreterMut, InterpreterTypes};
use core::marker::PhantomData;

/// Context passed to instruction implementations containing the interpreter and host.
///
/// Represented as a single pointer to the interpreter; the active host pointer is installed on
/// [`Interpreter`] for the duration of `run_plain`, `step`, or `with_host`. Because every accessor
/// returns [`InterpreterMut`] (borrowing only the public execution fields, never `&mut Interpreter`),
/// safe code cannot replace or swap the enclosing interpreter or its scoped host slot.
#[repr(transparent)]
pub struct InstructionContext<'a, H: ?Sized, ITy: InterpreterTypes> {
    interpreter: &'a mut Interpreter<ITy>,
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

    /// Borrows the interpreter's execution fields mutably.
    #[inline(always)]
    pub fn interpreter(&mut self) -> InterpreterMut<'_, ITy> {
        self.interpreter.as_mut_parts()
    }

    /// Consumes the context and returns a mutable view of the interpreter's execution fields.
    #[inline(always)]
    pub fn into_interpreter(self) -> InterpreterMut<'a, ITy> {
        self.interpreter.as_mut_parts()
    }

    /// Reborrows the context for a nested instruction call.
    #[inline(always)]
    pub fn reborrow(&mut self) -> InstructionContext<'_, H, ITy> {
        InstructionContext {
            interpreter: &mut *self.interpreter,
            _host: PhantomData,
        }
    }

    /// Splits the context into disjoint mutable views of the interpreter's fields and the host.
    #[inline(always)]
    pub fn split(self) -> (InterpreterMut<'a, ITy>, &'a mut H) {
        // SAFETY: `InstructionContext` is only constructed while `interpreter.host` holds a
        // live, non-aliasing `*mut H` valid for `'a`, and `InterpreterMut` cannot access `host`.
        let host = unsafe { &mut *self.interpreter.host.as_ptr::<H>() };
        (self.interpreter.as_mut_parts(), host)
    }

    /// Borrows both the interpreter's fields and the host mutably without consuming the context.
    #[inline(always)]
    pub fn split_mut(&mut self) -> (InterpreterMut<'_, ITy>, &mut H) {
        // SAFETY: `InstructionContext` is only constructed while `interpreter.host` holds a
        // live, non-aliasing `*mut H` valid for the borrow duration, and `InterpreterMut`
        // cannot access `host`.
        let host = unsafe { &mut *self.interpreter.host.as_ptr::<H>() };
        (self.interpreter.as_mut_parts(), host)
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
