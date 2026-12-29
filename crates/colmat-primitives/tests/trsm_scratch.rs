//! The plan scratch of the triangular solve on a backend whose product asks a large fixed
//! scratch per tile, as `t4a-private-gemm-x86` does (about twice the L3 size per tile, whatever
//! the shape): the flat split of many right-hand sides must not multiply it beyond the members
//! that can run at once (#72).
#![cfg(feature = "threadteam")]

use colmat_base::workspace::ScratchReq;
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

	fn gemm_scratch(&self, _: &TilePlan, _: usize) -> ScratchReq {
		ScratchReq::per_member(StackReq::new::<u8>(PER_TILE))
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

	fn gemmt_scratch(&self, _: &RecursivePlan) -> ScratchReq {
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

	fn trsm_scratch(&self, plan: &SolvePlan) -> ScratchReq {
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

	fn potrf_leaf_scratch(&self, _: &LeafPlan) -> ScratchReq {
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

	fn swap_rows_scratch(&self, _: &SwapPlan) -> ScratchReq {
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

	fn lu_leaf_scratch(&self, _: &LuLeafPlan) -> ScratchReq {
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

/// On a team of `w`, at most `w` products run at once, and each participant runs its tiles in its
/// own `per_member` slot (#79): the caller-backed stack of the solve holds `w` tiles, plus the
/// staging buffers and the parts' `shared` regions, which are small beside a tile. Before #72
/// the flat split reserved, in each job and at every level of a nested split, a part for every
/// width up to `w` (32 tiles for `64 x 2000` on a team of 2); from #72 to #79, at most `2·w`
/// tiles, every part of an uneven split reserving for the widest one.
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
			let req = trsm_scratch::<f64, _>(
				&TileStack,
				Triangular::Lower,
				n,
				k,
				(1, n as isize),
				par,
			);
			let bytes = req.caller_backed(w).size_bytes();
			let tiles = bytes.div_ceil(PER_TILE);
			assert!(
				tiles <= w + 1,
				"{n}x{k} on {w}: {tiles} tiles of product scratch reserved"
			);
			// the tiles are `per_member`, the rest small
			assert!(
				req.shared.size_bytes() < PER_TILE,
				"{n}x{k} on {w}: {:?}",
				req
			);
		}
	}
}

/// A kernel that asks a large fixed `per_member` and finds its own memory on a team (as
/// `t4a-private-gemm-x86` does) brings nothing into what the entry asks the team's workspace
/// for: `width x 64 MiB` would be over the default cap (#79 stage 2).
#[test]
fn a_large_caller_side_slot_is_not_asked_of_the_workspace() {
	use colmat_base::utils::team::with_team;
	for w in [2usize, 4, 8] {
		for (n, k) in [(40usize, 30usize), (64, 2000), (300, 80)] {
			with_team(w, |mut par| {
				let shape = par.shape();
				assert!(shape.has_workspace());
				let req = trsm_scratch::<f64, _>(
					&TileStack,
					Triangular::Lower,
					n,
					k,
					(1, n as isize),
					shape,
				);
				assert!(req.per_member.size_bytes() >= PER_TILE);
				assert_eq!(
					req.workspace,
					colmat_base::workspace::WorkspaceScratch::EMPTY
				);
				colmat_base::workspace::reserve_workspace(&mut par, &req);
			});
		}
	}
}
