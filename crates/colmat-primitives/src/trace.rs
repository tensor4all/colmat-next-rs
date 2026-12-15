//! The plans that ran (feature `trace-plans`, off by default; #59, design in #52,
//! `kernel-selection.md` §5.6, proposed in this trial).
//!
//! [`record`] runs a closure and returns, with its result, every plan a primitive ran on the
//! calling thread meanwhile, in order. A backend records its plan once per call ([`note`]), on
//! the thread that called it: the members of its team record nothing. Without the feature this
//! module and its thread-local are not compiled, and nothing is recorded.
//!
//! A plan's type is its backend's own, so a [`TracedPlan`] holds it type-erased: read it with
//! [`TracedPlan::plan`] and the backend's plan type, or print it (`{:?}`). The harness and the
//! probes read the path, the team width and the tile grid from here instead of from a debugger.
//! Moved from `colmat-core` (#60, step 2).
//!
//! ```
//! use colmat_primitives::GenericBackend;
//! use colmat_primitives::matmul::matmul;
//! use colmat_primitives::split::TilePlan;
//! use colmat_primitives::trace::{Primitive, record};
//! use colmat_base::{Accum, Mat, Par};
//!
//! let a = Mat::<f64>::zeros(4, 4);
//! let mut c = Mat::<f64>::zeros(4, 4);
//! let product = || matmul(&GenericBackend, &mut c, Accum::Replace, &a, &a, 1.0, Par::Seq);
//! let ((), plans) = record(product);
//! assert_eq!(plans.len(), 1);
//! assert_eq!(plans[0].primitive(), Primitive::Gemm);
//! let plan: &TilePlan = plans[0].plan().unwrap();
//! assert_eq!(plan.width(), 1);
//! ```

use alloc::sync::Arc;
use alloc::vec::Vec;
use core::any::Any;
use core::cell::RefCell;
use core::fmt::Debug;

/// The primitive a [`TracedPlan`] is a plan of.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Primitive {
	/// The matrix product ([`Backend::gemm_run`](crate::Backend::gemm_run)).
	Gemm,
	/// The triangular-output product ([`Backend::gemmt_run`](crate::Backend::gemmt_run)).
	Gemmt,
	/// The triangular solve ([`Backend::trsm_run`](crate::Backend::trsm_run)).
	Trsm,
	/// The leaf of the Cholesky factorization
	/// ([`Backend::potrf_leaf_run`](crate::Backend::potrf_leaf_run)).
	PotrfLeaf,
	/// The row transpositions of the LU factorization
	/// ([`Backend::swap_rows_run`](crate::Backend::swap_rows_run)).
	SwapRows,
	/// The leaf of the LU factorization ([`Backend::lu_leaf_run`](crate::Backend::lu_leaf_run)).
	LuLeaf,
	/// The Cholesky factorization driver (`colmat_lapack::cholesky::llt_in_place`).
	Llt,
	/// The LU factorization driver (`colmat_lapack::lu::lu_in_place`).
	Lu,
}

/// A plan a backend can record: any `Debug` value with no borrows.
pub trait TracePlan: Any + Debug + Send + Sync {}

impl<P: Any + Debug + Send + Sync> TracePlan for P {}

/// One plan that ran: its primitive, and the plan, type-erased.
#[derive(Clone)]
pub struct TracedPlan {
	primitive: Primitive,
	plan: Arc<dyn TracePlan>,
}

impl TracedPlan {
	/// The primitive that ran.
	#[inline]
	pub fn primitive(&self) -> Primitive {
		self.primitive
	}

	/// The plan, when it is a `P`: the plan type of the backend that ran it.
	#[inline]
	pub fn plan<P: 'static>(&self) -> Option<&P> {
		let plan: &dyn Any = &*self.plan;
		plan.downcast_ref()
	}
}

impl Debug for TracedPlan {
	fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
		f.debug_struct("TracedPlan")
			.field("primitive", &self.primitive)
			.field("plan", &self.plan)
			.finish()
	}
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

/// Records `plan` of `primitive` in the innermost [`record`] of this thread, if one is
/// running. Allocates only then. A backend calls it once per call, from the calling thread,
/// before it runs.
#[inline]
pub fn note<P: TracePlan + Clone>(primitive: Primitive, plan: &P) {
	// `try_with`: nothing to record into while the thread's locals are torn down
	let _ = LOG.try_with(|log| {
		if let Some(log) = log.borrow_mut().as_mut() {
			log.push(TracedPlan {
				primitive,
				plan: Arc::new(plan.clone()),
			});
		}
	});
}
