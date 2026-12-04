//! The plan scratch of the triangular solve on a backend whose product asks a large fixed
//! scratch per tile, as `t4a-private-gemm-x86` does (about twice the L3 size per tile, whatever
//! the shape): the flat split of many right-hand sides must not multiply it beyond the members
//! that can run at once (#72).
#![cfg(feature = "threadteam")]

use colmat_base::{Accum, Conj, MatMut, MatRef, Par, ParShape};
use colmat_primitives::GenericBackend;
use colmat_primitives::backend::{
	Backend, Estimate, GemmCall, GemmtCall, LuLeafCall, PotrfLeafCall,
	SwapRowsCall, TrsmCall,
};
use colmat_primitives::gemmt::RecursivePlan;
use colmat_primitives::lu::LuLeafPlan;
use colmat_primitives::potrf::{
	LeafInfo, LeafPlan, NonPositivePivot, Regularization,
};
use colmat_primitives::split::TilePlan;
use colmat_primitives::swap::SwapPlan;
use colmat_primitives::trsm::{
	SolvePlan, Triangular, solve_scratch, trsm_scratch,
};
use dyn_stack::{MemStack, StackReq};

/// The scratch of one tile of a product on [`TileStack`].
const PER_TILE: usize = 64 << 20;

/// [`GenericBackend`]'s plans, with a product that asks [`PER_TILE`] bytes per tile of its
/// team. It is only queried: its runs are not called.
struct TileStack;

impl Backend<f64> for TileStack {
	type GemmPlan = TilePlan;

	fn gemm_plan(&self, call: GemmCall, par: ParShape) -> TilePlan {
		<GenericBackend as Backend<f64>>::gemm_plan(&GenericBackend, call, par)
	}

	fn gemm_scratch(&self, plan: &TilePlan) -> StackReq {
		StackReq::new::<u8>(PER_TILE * self.gemm_estimate(plan).width)
	}

	fn gemm_estimate(&self, plan: &TilePlan) -> Estimate {
		<GenericBackend as Backend<f64>>::gemm_estimate(&GenericBackend, plan)
	}

	fn gemm_run(
		&self,
		_: &TilePlan,
		_: MatMut<'_, f64, usize, usize>,
		_: Accum,
		_: MatRef<'_, f64, usize, usize>,
		_: Conj,
		_: MatRef<'_, f64, usize, usize>,
		_: Conj,
		_: &f64,
		_: Par<'_>,
		_: &mut MemStack,
	) {
		unreachable!("only queried")
	}

	type GemmtPlan = RecursivePlan;

	fn gemmt_plan(&self, call: GemmtCall, par: ParShape) -> RecursivePlan {
		<GenericBackend as Backend<f64>>::gemmt_plan(&GenericBackend, call, par)
	}

	fn gemmt_scratch(&self, _: &RecursivePlan) -> StackReq {
		unreachable!("only the solve is queried")
	}

	fn gemmt_estimate(&self, plan: &RecursivePlan) -> Estimate {
		<GenericBackend as Backend<f64>>::gemmt_estimate(&GenericBackend, plan)
	}

	fn gemmt_run(
		&self,
		_: &RecursivePlan,
		_: MatMut<'_, f64, usize, usize>,
		_: Accum,
		_: MatRef<'_, f64, usize, usize>,
		_: Conj,
		_: MatRef<'_, f64, usize, usize>,
		_: Conj,
		_: &f64,
		_: Par<'_>,
		_: &mut MemStack,
	) {
		unreachable!("only queried")
	}

	type TrsmPlan = SolvePlan;

	fn trsm_plan(&self, call: TrsmCall, par: ParShape) -> SolvePlan {
		<GenericBackend as Backend<f64>>::trsm_plan(&GenericBackend, call, par)
	}

	fn trsm_scratch(&self, plan: &SolvePlan) -> StackReq {
		solve_scratch::<f64, _>(self, plan)
	}

	fn trsm_estimate(&self, plan: &SolvePlan) -> Estimate {
		plan.estimate()
	}

	fn trsm_run(
		&self,
		_: &SolvePlan,
		_: MatRef<'_, f64, usize, usize>,
		_: Conj,
		_: MatMut<'_, f64, usize, usize>,
		_: Par<'_>,
		_: &mut MemStack,
	) {
		unreachable!("only queried")
	}

	type PotrfLeafPlan = LeafPlan;

	fn potrf_leaf_plan(&self, call: PotrfLeafCall, par: ParShape) -> LeafPlan {
		<GenericBackend as Backend<f64>>::potrf_leaf_plan(
			&GenericBackend,
			call,
			par,
		)
	}

	fn potrf_leaf_scratch(&self, _: &LeafPlan) -> StackReq {
		unreachable!("only the solve is queried")
	}

	fn potrf_leaf_estimate(&self, plan: &LeafPlan) -> Estimate {
		plan.estimate()
	}

	fn potrf_leaf_run(
		&self,
		_: &LeafPlan,
		_: MatMut<'_, f64, usize, usize>,
		_: Regularization<f64>,
		_: Par<'_>,
		_: &mut MemStack,
	) -> Result<LeafInfo, NonPositivePivot> {
		unreachable!("only queried")
	}

	type SwapRowsPlan = SwapPlan;

	fn swap_rows_plan(&self, call: SwapRowsCall, par: ParShape) -> SwapPlan {
		<GenericBackend as Backend<f64>>::swap_rows_plan(
			&GenericBackend,
			call,
			par,
		)
	}

	fn swap_rows_scratch(&self, _: &SwapPlan) -> StackReq {
		unreachable!("only the solve is queried")
	}

	fn swap_rows_estimate(&self, plan: &SwapPlan) -> Estimate {
		plan.estimate()
	}

	fn swap_rows_run(
		&self,
		_: &SwapPlan,
		_: MatMut<'_, f64, usize, usize>,
		_: &[usize],
		_: Par<'_>,
		_: &mut MemStack,
	) {
		unreachable!("only queried")
	}

	type LuLeafPlan = LuLeafPlan;

	fn lu_leaf_plan(&self, call: LuLeafCall, par: ParShape) -> LuLeafPlan {
		<GenericBackend as Backend<f64>>::lu_leaf_plan(
			&GenericBackend,
			call,
			par,
		)
	}

	fn lu_leaf_scratch(&self, _: &LuLeafPlan) -> StackReq {
		unreachable!("only the solve is queried")
	}

	fn lu_leaf_estimate(&self, plan: &LuLeafPlan) -> Estimate {
		plan.estimate()
	}

	fn lu_leaf_run(
		&self,
		_: &LuLeafPlan,
		_: MatMut<'_, f64, usize, usize>,
		_: usize,
		_: usize,
		_: &mut [usize],
		_: Par<'_>,
		_: &mut MemStack,
	) -> usize {
		unreachable!("only queried")
	}
}

/// On a team of `w`, at most `w` products run at once. The plan cuts the stack ahead of the run,
/// so where a split hands its parts unequal widths (an odd halving, or an even fork of `w` over
/// `parts` that does not divide it), every part reserves for the widest one: at most
/// `parts·ceil(w / parts)` tiles per level. Over nested splits that stays within `2·(w - 1)` for
/// `w >= 2` (`R(w) = max over parts of parts·R(ceil(w / parts))`, `R(1) = 1`); it is reached on
/// x86-64 hosts, whose cost model splits `130 x 300` on 6 into five jobs of widths 2, 1, 1, 1, 1
/// (10 tiles). The check takes `2·w`. Before #72 the flat split reserved, in each job and at
/// every level of a nested split, a part for every width up to `w`: 32 tiles for `64 x 2000` on
/// a team of 2.
#[test]
fn the_flat_split_reserves_tiles_for_its_members_only() {
	for (n, k) in [
		(64usize, 2000usize),
		(100, 600),
		(130, 300),
		(256, 128),
		(16, 4000),
	] {
		for w in 1..=8usize {
			let par = if w == 1 {
				ParShape::Seq
			} else {
				ParShape::team(w)
			};
			let bytes = trsm_scratch::<f64, _>(
				&TileStack,
				Triangular::Lower,
				n,
				k,
				(1, n as isize),
				par,
			)
			.unaligned_bytes_required();
			let tiles = bytes.div_ceil(PER_TILE);
			assert!(
				tiles <= 2 * w,
				"{n}x{k} on {w}: {tiles} tiles of product scratch reserved"
			);
		}
	}
}
