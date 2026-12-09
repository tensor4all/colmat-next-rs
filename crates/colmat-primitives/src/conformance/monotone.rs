//! The monotone scratch of [`Backend`] (#83): a plan's scratch does not fall, class by class,
//! as its call grows, nor grow as its `Par` narrows. A driver sizes the stack of many calls by
//! one query at their largest shape and widest `Par`, so a backend whose scratch fell as a call
//! grew would hand such a driver a stack too small for a smaller call.

use super::Scalar;
use crate::ParShape;
use crate::backend::{
	Backend, GemmCall, GemmtCall, LuLeafCall, PotrfLeafCall, SwapRowsCall,
	TrsmCall,
};
use alloc::vec::Vec;
use colmat_base::workspace::ScratchReq;

/// Whether every class of `big` holds the same class of `small`.
fn covers(big: ScratchReq, small: ScratchReq) -> bool {
	big.holds(&small)
}

/// The shapes from the widest down: teams of 8, 5, 4, 3 and 2 with the host's dispatch costs,
/// and `Seq`, each the narrowing of the one before.
fn pars() -> Vec<ParShape> {
	#[cfg(feature = "threadteam")]
	let teams = [8, 5, 4, 3, 2].into_iter().map(ParShape::team);
	#[cfg(not(feature = "threadteam"))]
	let teams = core::iter::empty();
	teams.chain([ParShape::Seq]).collect()
}

/// Sizes that cross the boundaries of the backends of this repository: the `nano-gemm` range,
/// the recursions' bases and chunks (4, 16, 64, 128), the leaf widths, the depth split of the
/// matrix-vector product (1024). Under Miri, a few.
fn sizes() -> &'static [usize] {
	if cfg!(miri) {
		&[1, 5, 17, 65]
	} else {
		&[
			1, 2, 3, 4, 5, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 100, 127,
			128, 129, 257, 1023, 1024, 1100,
		]
	}
}

/// Checks that `scratch(dims, par)` covers `scratch` of every call one size smaller in one of
/// its dimensions on the same `par`, and of the same call on the next narrower `par`.
#[track_caller]
fn monotone<const D: usize>(
	what: &str,
	scratch: &mut dyn FnMut([usize; D], ParShape) -> ScratchReq,
) {
	let sizes = sizes();
	let pars = pars();
	let mut idx = [0usize; D];
	loop {
		let dims = idx.map(|i| sizes[i]);
		for (p, &par) in pars.iter().enumerate() {
			let here = scratch(dims, par);
			for d in 0..D {
				if idx[d] > 0 {
					let mut less = dims;
					less[d] = sizes[idx[d] - 1];
					let there = scratch(less, par);
					assert!(
						covers(here, there),
						"{what} {dims:?} on {par:?}: {here:?} does not hold {less:?}'s {there:?}"
					);
				}
			}
			if let Some(&narrow) = pars.get(p + 1) {
				let there = scratch(dims, narrow);
				assert!(
					covers(here, there),
					"{what} {dims:?} on {par:?}: {here:?} does not hold {narrow:?}'s {there:?}"
				);
			}
		}
		// the next index, the last dimension fastest
		let mut d = D;
		loop {
			if d == 0 {
				return;
			}
			d -= 1;
			idx[d] += 1;
			if idx[d] < sizes.len() {
				break;
			}
			idx[d] = 0;
		}
	}
}

/// The scratch of the products, triangular products, solves, row swaps and (column-major)
/// leaves is
/// monotone in the call's dimensions and does not grow as the `Par` narrows
/// ([`Backend::gemm_scratch`], #83).
///
/// # Panics
///
/// When a scratch falls as its call grows, or grows as its `Par` narrows.
#[track_caller]
pub fn scratch_is_monotone<T: Scalar, B: Backend<T>>(backend: &B) {
	monotone::<3>("gemm", &mut |[m, n, k], par| {
		let plan = backend.gemm_plan(GemmCall::new(m, n, k), par);
		backend.gemm_scratch(&plan, backend.gemm_estimate(&plan).width)
	});
	for strict in [false, true] {
		monotone::<2>("gemmt", &mut |[n, k], par| {
			backend.gemmt_scratch(
				&backend.gemmt_plan(GemmtCall::new(n, k, strict), par),
			)
		});
	}
	// contiguous rows at a column stride that aliases L1 sets, and rows of one stride
	for (rs, cs) in [(1isize, 4096isize), (1, 1000), (4096, 1)] {
		monotone::<2>("trsm", &mut |[n, k], par| {
			backend.trsm_scratch(
				&backend.trsm_plan(TrsmCall::new(n, k, false, rs, cs), par),
			)
		});
	}
	monotone::<3>("swap rows", &mut |[m, n, len], par| {
		let len = Ord::min(len, m);
		backend.swap_rows_scratch(
			&backend.swap_rows_plan(SwapRowsCall::new(m, n, len, 1, 4096), par),
		)
	});
	monotone::<1>("potrf leaf", &mut |[n], par| {
		backend.potrf_leaf_scratch(
			&backend.potrf_leaf_plan(PotrfLeafCall::new(n, 1, 4096), par),
		)
	});
	monotone::<2>("lu leaf", &mut |[m, w], par| {
		backend.lu_leaf_scratch(
			&backend.lu_leaf_plan(LuLeafCall::new(m, w, 0, w, 1, 4096), par),
		)
	});
}
