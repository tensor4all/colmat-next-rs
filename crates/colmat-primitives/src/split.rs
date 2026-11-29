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
use colmat_base::{Par, ParShape};
use colmat_traits::ComplexField;
use dyn_stack::{MemStack, StackReq};

/// A product's split over a team: the call and the parallelism it was made for, its serial
/// time, the team width, and the tile grid. One tile and width 1 on one thread.
///
/// A backend embeds it in its plan, and runs the plan with [`split_product`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TilePlan {
	call: GemmCall,
	par: ParShape,
	serial: core::time::Duration,
	width: usize,
	tile: (usize, usize),
	grid: (usize, usize),
}

impl TilePlan {
	/// The plan of a product that runs on one thread whatever `par` is, at `ns_per_mac`
	/// serial nanoseconds per multiply-add.
	pub fn single(call: GemmCall, par: ParShape, ns_per_mac: f64) -> Self {
		let macs = call.m.saturating_mul(call.n).saturating_mul(call.k);
		Self {
			call,
			par,
			serial: colmat_base::utils::cost::serial_time(macs, ns_per_mac),
			width: 1,
			tile: (call.m, call.n),
			grid: (1, 1),
		}
	}

	/// The plan of a product that [`split_product`] runs: the width its serial time
	/// (`ns_per_mac` per multiply-add) pays for on `par`, and the tile grid at that width.
	pub fn split(call: GemmCall, par: ParShape, ns_per_mac: f64) -> Self {
		let mut plan = Self::single(call, par, ns_per_mac);
		let width = split_width(par, plan.serial);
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
		self.serial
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

	/// The serial time and the width.
	#[inline]
	pub fn estimate(&self) -> Estimate {
		Estimate::new(self.serial, self.width)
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

/// The bytes one tile's part of the stack takes under `plan` (every tile shape of the grid
/// fits, wherever its part starts), and the number of tiles; `(0, tiles)` when `tile_req` is
/// empty for every shape.
fn split_part_bytes(
	plan: &TilePlan,
	tile_req: impl Fn(usize, usize) -> StackReq,
) -> (usize, usize) {
	let GemmCall { m, n, .. } = plan.call;
	let ((rh, cw), (nrow, ncol)) = (plan.tile, plan.grid);
	let tiles = nrow * ncol;
	if tiles == 1 {
		return (0, 1);
	}
	// the tile shapes: full ones, and the last row and column, which may be shorter
	let (rl, cl) = (m - (nrow - 1) * rh, n - (ncol - 1) * cw);
	let mut req = tile_req(rh, cw);
	for (r, c) in [(rl, cw), (rh, cl), (rl, cl)] {
		if (r, c) != (rh, cw) {
			req = req.or(tile_req(r, c));
		}
	}
	if req.size_bytes() == 0 {
		return (0, tiles);
	}
	// a part starts anywhere in the stack: count the alignment in
	let bytes = req.unaligned_bytes_required().next_multiple_of(64);
	(bytes, tiles)
}

/// The scratch of [`split_product`] under `plan`, when one call of `seq` on an `r x c` tile
/// takes `tile_req(r, c)`: the whole product's on one tile, one part per tile otherwise.
pub fn split_product_scratch(
	plan: &TilePlan,
	tile_req: impl Fn(usize, usize) -> StackReq,
) -> StackReq {
	if plan.grid == (1, 1) {
		return tile_req(plan.call.m, plan.call.n);
	}
	let (bytes, tiles) = split_part_bytes(plan, tile_req);
	StackReq::new::<u8>(bytes.saturating_mul(tiles))
}

/// Runs a product as `plan` says: on one thread, `seq(dst, lhs, rhs)`; on a team of
/// `plan.width()`, `seq` on each tile of the plan's grid over `dst` ([`tile_grid`]: the grid
/// that packs the least operand per participant, with edges on [`ROW_GRAIN`]/[`COL_GRAIN`], as
/// colmat-rs's `gemm_tiled`). The columns of the grid are dealt to sub-teams, each of which
/// deals its rows. The depth is never split.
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
	use colmat_base::utils::thread::{for_each, for_each_with_par};
	let ((rh, cw), (nrow, ncol)) = (plan.tile, plan.grid);
	if nrow * ncol == 1 {
		return seq(dst, lhs, rhs, stack);
	}
	// one part of the stack per tile, in the order of the tiles (column-major over the grid),
	// each large enough for every tile shape; taken before any tile runs, so a short stack
	// panics before `dst` is written
	let (bytes, tiles) = split_part_bytes(plan, &tile_req);
	let (parts, _) = stack.make_aligned_uninit::<u8>(bytes * tiles, 1);
	colmat_base::utils::thread::with_width(par, plan.width, |par| {
		let parts = StackParts {
			buf: parts,
			bytes,
			len: tiles,
		};
		if ncol == 1 {
			for_each(
				par,
				nrow,
				dst.par_row_chunks_mut(rh)
					.zip_eq(lhs.par_row_chunks(rh))
					.zip_eq(parts),
				|((dst, lhs), part)| seq(dst, lhs, rhs, MemStack::new(part)),
			)
		} else if nrow == 1 {
			for_each(
				par,
				ncol,
				dst.par_col_chunks_mut(cw)
					.zip_eq(rhs.par_col_chunks(cw))
					.zip_eq(parts),
				|((dst, rhs), part)| seq(dst, lhs, rhs, MemStack::new(part)),
			)
		} else {
			let col_parts = StackParts {
				buf: parts.buf,
				bytes: bytes * nrow,
				len: ncol,
			};
			for_each_with_par(
				par,
				ncol,
				dst.par_col_chunks_mut(cw)
					.zip_eq(rhs.par_col_chunks(cw))
					.zip_eq(col_parts),
				|((dst, rhs), col_part), par| {
					let parts = StackParts {
						buf: col_part,
						bytes,
						len: nrow,
					};
					for_each(
						par,
						nrow,
						dst.par_row_chunks_mut(rh)
							.zip_eq(lhs.par_row_chunks(rh))
							.zip_eq(parts),
						|((dst, lhs), part)| {
							seq(dst, lhs, rhs, MemStack::new(part))
						},
					)
				},
			)
		}
	})
}

/// `len` consecutive parts of `bytes` bytes of a stack buffer, dealt out with the tiles of
/// [`split_product`] (a part of no bytes when the tiles take no scratch).
struct StackParts<'a> {
	buf: &'a mut [core::mem::MaybeUninit<u8>],
	bytes: usize,
	len: usize,
}

impl<'a> Producer for StackParts<'a> {
	type Item = &'a mut [core::mem::MaybeUninit<u8>];
	type IntoIter = StackPartsIter<'a>;

	#[inline]
	fn len(&self) -> usize {
		self.len
	}

	#[inline]
	fn split_at(self, index: usize) -> (Self, Self) {
		equator::assert!(index <= self.len);
		let (a, b) = self.buf.split_at_mut(index * self.bytes);
		(
			StackParts {
				buf: a,
				bytes: self.bytes,
				len: index,
			},
			StackParts {
				buf: b,
				bytes: self.bytes,
				len: self.len - index,
			},
		)
	}

	#[inline]
	fn into_items(self) -> Self::IntoIter {
		StackPartsIter(self)
	}
}

/// The parts of a [`StackParts`], in order.
struct StackPartsIter<'a>(StackParts<'a>);

impl<'a> Iterator for StackPartsIter<'a> {
	type Item = &'a mut [core::mem::MaybeUninit<u8>];

	#[inline]
	fn next(&mut self) -> Option<Self::Item> {
		if self.0.len == 0 {
			return None;
		}
		let buf = core::mem::take(&mut self.0.buf);
		let (part, rest) = buf.split_at_mut(self.0.bytes);
		self.0.buf = rest;
		self.0.len -= 1;
		Some(part)
	}
}
