//! The plans that ran (feature `trace-plans`, off by default; #59, design in #52,
//! `kernel-selection.md` §5.6, proposed in this trial).
//!
//! [`record`] runs a closure and returns, with its result, every plan a primitive ran on the
//! calling thread meanwhile, in order. A primitive records its plan once per call, on the thread
//! that called it: the members of its team record nothing. Without the feature this module and
//! its thread-local are not compiled, and the primitives record nothing.
//!
//! The harness and the probes read the path, the team width and the tile grid from here
//! instead of from a debugger. The kernel of each tile is the backend's choice and is not
//! recorded ([`crate::kernels`], "Plans").
//!
//! ```
//! use colmat_core::kernels::GemmPath;
//! use colmat_core::linalg::matmul::matmul;
//! use colmat_core::trace::{TracedPlan, record};
//! use colmat_core::{Accum, Mat, Par};
//!
//! let a = Mat::<f64>::zeros(4, 4);
//! let mut c = Mat::<f64>::zeros(4, 4);
//! let ((), plans) = record(|| matmul(&mut c, Accum::Replace, &a, &a, 1.0, Par::Seq));
//! let [TracedPlan::Gemm(plan)] = plans[..] else { panic!("{plans:?}") };
//! assert_eq!(plan.path(), GemmPath::NanoGemm);
//! assert_eq!(plan.width(), 1);
//! ```

use crate::kernels::GemmPlan;
use alloc::vec::Vec;
use core::cell::RefCell;

/// One plan that ran.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum TracedPlan {
	/// A matrix product ([`crate::kernels::Gemm`]).
	Gemm(GemmPlan),
}

std::thread_local! {
	/// The plans of the innermost [`record`] running on this thread; `None` outside one.
	static LOG: RefCell<Option<Vec<TracedPlan>>> = const { RefCell::new(None) };
}

/// Runs `f`, and returns its result with the plans that ran on this thread meanwhile. A
/// [`record`] inside `f` returns the plans of its own closure, and they are counted in this one
/// too.
pub fn record<R>(f: impl FnOnce() -> R) -> (R, Vec<TracedPlan>) {
	/// Ends the innermost record: puts `outer` back, with this record's plans appended, and
	/// returns them.
	fn end(outer: Option<Vec<TracedPlan>>) -> Vec<TracedPlan> {
		LOG.with(|log| {
			let mut log = log.borrow_mut();
			let mine = log.take().unwrap_or_default();
			let mut outer = outer;
			if let Some(outer) = &mut outer {
				outer.extend_from_slice(&mine);
			}
			*log = outer;
			mine
		})
	}
	/// Ends the record when `f` panics, so that the outer one is not lost.
	struct Guard(Option<Option<Vec<TracedPlan>>>);
	impl Drop for Guard {
		fn drop(&mut self) {
			if let Some(outer) = self.0.take() {
				end(outer);
			}
		}
	}
	let outer = LOG.with(|log| log.borrow_mut().replace(Vec::new()));
	let mut guard = Guard(Some(outer));
	let out = f();
	let plans = end(guard.0.take().unwrap());
	(out, plans)
}

/// Records `plan` in the innermost [`record`] of this thread, if one is running. Allocates only
/// then.
#[inline]
pub(crate) fn note(plan: TracedPlan) {
	// `try_with`: nothing to record into while the thread's locals are torn down
	let _ = LOG.try_with(|log| {
		if let Some(log) = log.borrow_mut().as_mut() {
			log.push(plan);
		}
	});
}
