//! The team split of a product: the tools a backend uses to run a product on a team by
//! splitting its output into tiles ([`TilePlan`], [`split_product`]).
//!
//! The width is the widest one the product's serial time pays for on the team it is given
//! ([`TilePlan::split`]), decided from the [`ParShape`] alone, and the grid is the one that packs
//! the least operand per participant ([`tile_grid`]). Both backends of this repository use them;
//! another backend may, or may plan its own split.
//!
//! Moved from `colmat-core`'s `linalg/matmul/generic.rs` (#60, step 2), where #59 introduced the
//! plan; the split itself follows colmat-rs's `gemm_tiled` (`faer/src/linalg/matmul/mod.rs` at
//! `71337cdc`; MIT, faer's notice in `LICENSE-faer`).
//!
//! [`tile_grid`]: colmat_base::utils::partition::tile_grid

use crate::backend::{Estimate, GemmCall};
use colmat_base::mat::{MatMut, MatRef};
use colmat_base::utils::thread::Producer;
use colmat_base::workspace::{
	CallerBacked, ScratchReq, WorkspaceScratch, region_bytes,
};
use colmat_base::{Par, ParShape};
use colmat_traits::ComplexField;
use dyn_stack::{MemStack, StackReq};

/// A product's split over a team: the call and the parallelism it was made for, the serial
/// nanoseconds per multiply-add, the team width, and the tile grid. One tile and width 1 on one
/// thread.
///
/// The serial time is computed when asked for ([`TilePlan::serial`]), not with the plan: a
/// driver that only sizes or runs a plan on one thread does not pay for it (#83).
///
/// A backend embeds it in its plan, and runs the plan with [`split_product`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TilePlan {
	call: GemmCall,
	par: ParShape,
	/// `ns_per_mac`, as its bits: the plan stays `Eq`
	ns_per_mac: u64,
	width: usize,
	tile: (usize, usize),
	grid: (usize, usize),
}

impl TilePlan {
	/// The plan of a product that runs on one thread whatever `par` is, at `ns_per_mac`
	/// serial nanoseconds per multiply-add.
	#[inline]
	pub fn single(call: GemmCall, par: ParShape, ns_per_mac: f64) -> Self {
		Self {
			call,
			par,
			ns_per_mac: ns_per_mac.to_bits(),
			width: 1,
			tile: (call.m, call.n),
			grid: (1, 1),
		}
	}

	/// The plan of a product that [`split_product`] runs: the width its serial time
	/// (`ns_per_mac` per multiply-add) pays for on `par`, and the tile grid at that width.
	pub fn split(call: GemmCall, par: ParShape, ns_per_mac: f64) -> Self {
		let mut plan = Self::single(call, par, ns_per_mac);
		if par.degree() < 2 {
			return plan;
		}
		let width = split_width(par, plan.serial());
		let (rh, cw, nrow, ncol) = split_tiles(call.m, call.n, width);
		plan.width = if nrow * ncol == 1 { 1 } else { width };
		plan.tile = (rh, cw);
		plan.grid = (nrow, ncol);
		plan
	}

	/// The call the plan was made for.
	#[inline]
	pub fn call(&self) -> GemmCall {
		self.call
	}

	/// The parallelism the plan was made for: a run must have a `Par` of this shape.
	#[inline]
	pub fn par(&self) -> ParShape {
		self.par
	}

	/// The product's time on one thread.
	#[inline]
	pub fn serial(&self) -> core::time::Duration {
		let GemmCall { m, n, k, .. } = self.call;
		colmat_base::utils::cost::serial_time(
			m.saturating_mul(n).saturating_mul(k),
			f64::from_bits(self.ns_per_mac),
		)
	}

	/// The team width the product runs at: 1 on one thread.
	#[inline]
	pub fn width(&self) -> usize {
		self.width
	}

	/// The rows and columns of a full tile of the team split; `(m, n)` for one tile.
	#[inline]
	pub fn tile(&self) -> (usize, usize) {
		self.tile
	}

	/// The tile rows and tile columns of the team split; `(1, 1)` for one tile.
	#[inline]
	pub fn grid(&self) -> (usize, usize) {
		self.grid
	}

	/// The participants that run a tile: the width, or fewer when the grid has fewer tiles to
	/// deal than it has participants (a column of tiles on a sub-team of `w` keeps at most
	/// `min(w, tile rows)` of them busy). 1 on one tile.
	#[inline]
	pub fn members(&self) -> usize {
		let (nrow, ncol) = self.grid;
		if nrow * ncol == 1 {
			1
		} else if ncol == 1 {
			nrow.min(self.width)
		} else if nrow == 1 {
			ncol.min(self.width)
		} else {
			self.width.min(ncol.min(self.width).saturating_mul(nrow))
		}
	}

	/// The serial time, and the participants that run a tile ([`TilePlan::members`]): at most
	/// the width.
	#[inline]
	pub fn estimate(&self) -> Estimate {
		Estimate::new(self.serial(), self.members())
	}

	/// Panics, before anything is written, when the views are not of the plan's call or `par`
	/// is not of the plan's parallelism (#59): a stack sized for this plan may be too small
	/// for any other.
	#[track_caller]
	pub fn check<T>(
		&self,
		dst: &MatMut<'_, T, usize, usize>,
		lhs: &MatRef<'_, T, usize, usize>,
		rhs: &MatRef<'_, T, usize, usize>,
		par: &Par<'_>,
	) {
		crate::probe_hooks::note_plan_check();
		let GemmCall { m, n, k } = self.call;
		equator::assert!(all(
			dst.nrows() == m,
			dst.ncols() == n,
			lhs.nrows() == m,
			lhs.ncols() == k,
			rhs.nrows() == k,
			rhs.ncols() == n,
			par.shape() == self.par,
		));
	}
}

/// The width a product of serial time `estimate` runs at on a `Par` of shape `par`: the widest
/// width in `2..=degree` at which one section pays, or 1 when none does. The same decision as
/// [`par_width_time`](colmat_base::utils::cost::par_width_time) with one section, which `main` took
/// at run time from the `Par` (#59): a `ParShape` carries the degree and the dispatch costs of
/// the team it was taken from, which is all that decision reads.
fn split_width(par: ParShape, estimate: core::time::Duration) -> usize {
	let degree = par.degree();
	// the same cheap rejection as `par_width_time` (the cheapest width of the same cost table)
	if degree < 2
		|| !colmat_base::utils::cost::pays_at(
			estimate,
			1,
			par.min_dispatch_cost(),
		) {
		return 1;
	}
	(2..=degree)
		.rev()
		.find(|&w| {
			par.pays(estimate, 1, core::num::NonZeroUsize::new(w).unwrap())
		})
		.unwrap_or(1)
}

/// The tiles of [`split_product`] at `width`: the row height and column width of a tile, and
/// the number of tile rows and columns; one tile covering `dst` below two participants.
pub fn split_tiles(
	m: usize,
	n: usize,
	width: usize,
) -> (usize, usize, usize, usize) {
	use colmat_base::utils::partition::{COL_GRAIN, ROW_GRAIN, tile_grid};
	let (pm, pn) = tile_grid(m, n, width.max(1));
	if width < 2 || pm * pn <= 1 {
		return (m, n, 1, 1);
	}
	let rh = m.div_ceil(pm).next_multiple_of(ROW_GRAIN).min(m);
	let cw = n.div_ceil(pn).next_multiple_of(COL_GRAIN).min(n);
	(rh, cw, m.div_ceil(rh), n.div_ceil(cw))
}

/// The largest request of one tile under `plan`: every tile shape of the grid (the full tiles,
/// and the last row and column, which may be shorter).
fn largest_tile_req(
	plan: &TilePlan,
	tile_req: impl Fn(usize, usize) -> StackReq,
) -> StackReq {
	let GemmCall { m, n, .. } = plan.call;
	let ((rh, cw), (nrow, ncol)) = (plan.tile, plan.grid);
	if nrow * ncol == 1 {
		return tile_req(m, n);
	}
	let (rl, cl) = (m - (nrow - 1) * rh, n - (ncol - 1) * cw);
	let mut req = tile_req(rh, cw);
	for (r, c) in [(rl, cw), (rh, cl), (rl, cl)] {
		if (r, c) != (rh, cw) {
			req = req.or(tile_req(r, c));
		}
	}
	req
}

/// The scratch of [`split_product`] under `plan`, when one call of `seq` on an `r x c` tile
/// takes `tile_req(r, c)`: `per_member`, the largest request over the grid's tile shapes. A
/// participant runs its tiles one after the other in its own slot, so the request does not grow
/// with the number of tiles (#79; before it, one part per tile, #72).
pub fn split_product_scratch(
	plan: &TilePlan,
	tile_req: impl Fn(usize, usize) -> StackReq,
) -> ScratchReq {
	let req = largest_tile_req(plan, tile_req);
	let scratch = ScratchReq::per_member(req);
	match plan.par.workspace() {
		Some(ws) => scratch
			.with_workspace(WorkspaceScratch::per_member(ws.slot_for(req))),
		None => scratch,
	}
}

/// Runs a product as `plan` says: on one thread, `seq(dst, lhs, rhs)`; on a team of
/// `plan.width()`, `seq` on each tile of the plan's grid over `dst` ([`tile_grid`]: the grid
/// that packs the least operand per participant, with edges on [`ROW_GRAIN`]/[`COL_GRAIN`], as
/// colmat-rs's `gemm_tiled`). The columns of the grid are dealt to sub-teams, each of which
/// deals its rows. The depth is never split.
///
/// `stack` holds the caller-backed [`split_product_scratch`] at [`TilePlan::members`], the
/// plan's estimate width: the participant that walks a block of tiles runs each in its own
/// `per_member` slot. On a team with a workspace the slot is the participant's own of the
/// workspace instead ([`ScratchReq::workspace`], #79 stage 2), made ready on the whole team
/// before any tile runs. The caller's stack serves when the slot does not fit the cap of the
/// workspace ([`TeamWorkspace::fits`](colmat_base::TeamWorkspace::fits)): decided from the sizes,
/// before anything is reserved, and temporary. One tile alone takes the caller's too.
///
/// [`tile_grid`]: colmat_base::utils::partition::tile_grid
/// [`ROW_GRAIN`]: colmat_base::utils::partition::ROW_GRAIN
/// [`COL_GRAIN`]: colmat_base::utils::partition::COL_GRAIN
#[allow(clippy::too_many_arguments)]
pub fn split_product<T: ComplexField>(
	plan: &TilePlan,
	dst: MatMut<'_, T, usize, usize>,
	lhs: MatRef<'_, T, usize, usize>,
	rhs: MatRef<'_, T, usize, usize>,
	par: Par<'_>,
	tile_req: impl Fn(usize, usize) -> StackReq,
	stack: &mut MemStack,
	seq: impl Sync
	+ Fn(
		MatMut<'_, T, usize, usize>,
		MatRef<'_, T, usize, usize>,
		MatRef<'_, T, usize, usize>,
		&mut MemStack,
	),
) {
	use colmat_base::utils::thread::for_each_with_scratch;
	let ((rh, cw), (nrow, ncol)) = (plan.tile, plan.grid);
	// the slots, taken before any tile runs, so a short stack panics before `dst` is written
	let req = split_product_scratch(plan, &tile_req);
	let slots = CallerBacked::split(stack, &req, plan.members());
	let slot = slots.slot_bytes;
	if nrow * ncol == 1 {
		let (one, _) = slots.members.split_at_mut(slot);
		return seq(dst, lhs, rhs, MemStack::new(one));
	}
	let workspace = region_bytes(req.per_member) != 0
		&& plan
			.par
			.workspace()
			.is_some_and(|ws| ws.fits(req.per_member));
	if plan.par.has_workspace() && region_bytes(req.per_member) != 0 {
		crate::probe_hooks::note_split_slots(workspace);
	}
	// one tile: on the participant's slot of the workspace, or on `stack`, its slot of the
	// caller's
	let tile = |dst: MatMut<'_, T, usize, usize>,
	            lhs: MatRef<'_, T, usize, usize>,
	            rhs: MatRef<'_, T, usize, usize>,
	            par: Par<'_>,
	            stack: &mut MemStack| {
		#[cfg(feature = "threadteam")]
		if workspace {
			return colmat_base::workspace::with_member_slot(
				par,
				req.per_member,
				|slot| seq(dst, lhs, rhs, slot),
			);
		}
		let _ = (par, workspace);
		seq(dst, lhs, rhs, stack)
	};
	colmat_base::utils::thread::with_width(par, plan.width, |mut par| {
		// before any tile runs, so a refused reservation panics before `dst` is written
		if workspace {
			colmat_base::workspace::reserve_workspace(&mut par, &req);
		}
		if ncol == 1 {
			for_each_with_scratch(
				par,
				nrow,
				dst.par_row_chunks_mut(rh).zip_eq(lhs.par_row_chunks(rh)),
				slots.members,
				|_| slot,
				|(dst, lhs), par, stack| tile(dst, lhs, rhs, par, stack),
			)
		} else if nrow == 1 {
			for_each_with_scratch(
				par,
				ncol,
				dst.par_col_chunks_mut(cw).zip_eq(rhs.par_col_chunks(cw)),
				slots.members,
				|_| slot,
				|(dst, rhs), par, stack| tile(dst, lhs, rhs, par, stack),
			)
		} else {
			// a column of tiles on a sub-team of `w` gets `min(w, nrow)` slots, one per
			// participant that walks a block of its rows: at most `plan.members()` in all
			for_each_with_scratch(
				par,
				ncol,
				dst.par_col_chunks_mut(cw).zip_eq(rhs.par_col_chunks(cw)),
				slots.members,
				|w| slot * w.min(nrow),
				|(dst, rhs), par, stack| {
					let w = par.degree().min(nrow);
					let (part, _) = stack.make_uninit::<u8>(slot * w);
					for_each_with_scratch(
						par,
						nrow,
						dst.par_row_chunks_mut(rh)
							.zip_eq(lhs.par_row_chunks(rh)),
						part,
						|_| slot,
						|(dst, lhs), par, stack| {
							tile(dst, lhs, rhs, par, stack)
						},
					)
				},
			)
		}
	})
}
