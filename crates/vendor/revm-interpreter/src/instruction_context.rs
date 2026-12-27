use crate::{Interpreter, InterpreterTypes};
use core::{marker::PhantomData, mem::ManuallyDrop, ptr::NonNull};

#[repr(C)]
pub(crate) struct DispatchContext<H: ?Sized, ITy: InterpreterTypes> {
    pub(crate) interpreter: Interpreter<ITy>,
    pub(crate) host: *mut H,
}

/// Moves an [`Interpreter`] into a stack-allocated [`DispatchContext`] alongside a typed
/// host pointer for the duration of a dispatch call, writing it back unconditionally on drop.
/// Keeping `host` outside `Interpreter` prevents safe code from corrupting the host borrow
/// by replacing or swapping the interpreter.
pub(crate) struct DispatchScope<'a, H: ?Sized, ITy: InterpreterTypes> {
    dst: *mut Interpreter<ITy>,
    ctx: ManuallyDrop<DispatchContext<H, ITy>>,
    _borrow: PhantomData<(&'a mut Interpreter<ITy>, &'a mut H)>,
}

impl<'a, H: ?Sized, ITy: InterpreterTypes> DispatchScope<'a, H, ITy> {
    #[inline(always)]
    pub(crate) fn run<R>(
        interpreter: &'a mut Interpreter<ITy>,
        host: &'a mut H,
        f: impl FnOnce(NonNull<DispatchContext<H, ITy>>) -> R,
    ) -> R {
        let dst: *mut Interpreter<ITy> = interpreter;
        // SAFETY: `dst` is exclusively borrowed for `'a`; `Drop` writes `ctx.interpreter`
        // back to `dst` before returning or unwinding, and `scope` never escapes this function.
        let moved = unsafe { core::ptr::read(dst) };
        let mut scope = Self {
            dst,
            ctx: ManuallyDrop::new(DispatchContext {
                interpreter: moved,
                host: host as *mut H,
            }),
            _borrow: PhantomData,
        };
        let ctx_ptr = NonNull::from(&mut *scope.ctx);
        f(ctx_ptr)
    }
}

impl<H: ?Sized, ITy: InterpreterTypes> Drop for DispatchScope<'_, H, ITy> {
    #[inline(always)]
    fn drop(&mut self) {
        // SAFETY: `self.ctx` was initialized in `run` and is wrapped in `ManuallyDrop`, so
        // moving `interpreter` back into `self.dst` restores `*self.dst` without double-drop.
        unsafe {
            let interpreter = core::ptr::read(&raw const (*self.ctx).interpreter);
            core::ptr::write(self.dst, interpreter);
        }
    }
}

/// Context passed to instruction implementations containing the interpreter and host.
///
/// Represented as a single pointer to a scoped [`DispatchContext`] so dispatch passes only
/// `(ip, ctx)` while keeping the typed host pointer separate from the replaceable interpreter.
#[repr(transparent)]
pub struct InstructionContext<'a, H: ?Sized, ITy: InterpreterTypes> {
    ctx: NonNull<DispatchContext<H, ITy>>,
    _marker: PhantomData<(&'a mut Interpreter<ITy>, &'a mut H)>,
}

impl<'a, H: ?Sized, ITy: InterpreterTypes> InstructionContext<'a, H, ITy> {
    /// Wraps a pointer to an active [`DispatchContext`].
    ///
    /// # Safety
    /// `ctx` must point to a live [`DispatchContext`] whose `interpreter` and `host`
    /// fields are exclusively accessible for `'a`.
    #[inline(always)]
    pub(crate) unsafe fn from_ptr(ctx: NonNull<DispatchContext<H, ITy>>) -> Self {
        Self {
            ctx,
            _marker: PhantomData,
        }
    }

    /// Borrows the interpreter mutably.
    #[inline(always)]
    pub fn interpreter(&mut self) -> &mut Interpreter<ITy> {
        // SAFETY: `ctx` is live and uniquely accessible for the borrow duration.
        unsafe { &mut (*self.ctx.as_ptr()).interpreter }
    }

    /// Consumes the context and returns the mutable interpreter reference.
    #[inline(always)]
    pub fn into_interpreter(self) -> &'a mut Interpreter<ITy> {
        // SAFETY: `ctx` is live and uniquely accessible for `'a`.
        unsafe { &mut (*self.ctx.as_ptr()).interpreter }
    }

    /// Reborrows the context for a nested instruction call.
    #[inline(always)]
    pub fn reborrow(&mut self) -> InstructionContext<'_, H, ITy> {
        InstructionContext {
            ctx: self.ctx,
            _marker: PhantomData,
        }
    }

    /// Splits the context into disjoint mutable references to the interpreter and host.
    #[inline(always)]
    pub fn split(self) -> (&'a mut Interpreter<ITy>, &'a mut H) {
        // SAFETY: `interpreter` and `*host` are disjoint live objects owned by the
        // enclosing `DispatchScope` for `'a`.
        unsafe {
            let ptr = self.ctx.as_ptr();
            let host = (*ptr).host;
            (&mut (*ptr).interpreter, &mut *host)
        }
    }

    /// Borrows both the interpreter and host mutably without consuming the context.
    #[inline(always)]
    pub fn split_mut(&mut self) -> (&mut Interpreter<ITy>, &mut H) {
        // SAFETY: `interpreter` and `*host` are disjoint live objects uniquely accessible
        // for the borrow duration.
        unsafe {
            let ptr = self.ctx.as_ptr();
            let host = (*ptr).host;
            (&mut (*ptr).interpreter, &mut *host)
        }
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
