//! The product as `main` ran it before #59, kept for the tests only: the team width decided at
//! run time from the `Par` (`par_width_time`), and the scratch sized for every width the
//! product may run at. Copied from `generic.rs` and `native.rs` at `c0fad2e`, with the host
//! probe read through `packed_path` and the rate through `native_ns_per_mac`, which are the same
//! values. The tests compare the planned product with this one bit for bit, and the plan's
//! scratch with this one's (`tests.rs`, "Plans"). The provenance of those files applies: ported
//! from colmat-rs (MIT, faer's notice in `LICENSE-faer`).

use super::*;
use crate::utils::thread::Producer;
use colmat_primitives::generic::{gemm_generic_seq, generic_ns_per_mac};
use colmat_primitives::split::split_tiles;

/// `gemm_generic` on `main`: [`split_product`] over [`gemm_generic_seq`].
#[allow(clippy::too_many_arguments)]
pub(super) fn generic_gemm<T: ComplexField>(
	dst: MatMut<'_, T, usize, usize>,
	accum: Accum,
	lhs: MatRef<'_, T, usize, usize>,
	conj_lhs: Conj,
	rhs: MatRef<'_, T, usize, usize>,
	conj_rhs: Conj,
	alpha: &T,
	par: Par<'_>,
) {
	split_product(
		dst,
		lhs,
		rhs,
		par,
		generic_ns_per_mac::<T>(),
		|_, _| StackReq::EMPTY,
		MemStack::new(&mut []),
		|dst, lhs, rhs, _| {
			gemm_generic_seq(dst, accum, lhs, conj_lhs, rhs, conj_rhs, alpha)
		},
	)
}

/// The width [`split_product`] runs a product of serial time `estimate` at, on a team of
/// `par`: 1 when no width pays, otherwise one of `2..=degree` (the query side cannot know
/// which, so [`split_product_scratch`] covers them all).
fn split_widths(
	par: ParShape,
	estimate: core::time::Duration,
) -> core::ops::RangeInclusive<usize> {
	let degree = par.degree();
	// the same rejection as `par_width_time` (the cheapest width of the same cost table)
	if degree < 2
		|| !crate::utils::cost::pays_at(estimate, 1, par.min_dispatch_cost())
	{
		return 1..=1;
	}
	1..=degree
}

/// The bytes one tile's part of the stack takes at `width` (every tile shape of the grid
/// fits, wherever its part starts), and the number of tiles; `(0, tiles)` when `tile_req` is
/// empty for every shape.
fn split_part_bytes(
	m: usize,
	n: usize,
	width: usize,
	mut tile_req: impl FnMut(usize, usize) -> StackReq,
) -> (usize, usize) {
	let (rh, cw, nrow, ncol) = split_tiles(m, n, width);
	let tiles = nrow * ncol;
	if tiles == 1 {
		return (0, 1);
	}
	// the tile shapes: full ones, and the last row and column, which may be shorter
	let (rl, cl) = (m - (nrow - 1) * rh, n - (ncol - 1) * cw);
	let mut req = tile_req(rh, cw);
	for (r, c) in [(rl, cw), (rh, cl), (rl, cl)] {
		req = req.or(tile_req(r, c));
	}
	if req.size_bytes() == 0 {
		return (0, tiles);
	}
	// a part starts anywhere in the stack: count the alignment in
	let bytes = req.unaligned_bytes_required().next_multiple_of(64);
	(bytes, tiles)
}

/// The scratch of [`split_product`] for an `m x n` product of depth `k` on `par`, when one
/// call of `seq` on an `r x c` tile takes `tile_req(r, c)`: the larger of the whole product
/// on one thread and one part per tile at every width the product may run at.
fn split_product_scratch(
	m: usize,
	n: usize,
	k: usize,
	par: ParShape,
	ns_per_mac: f64,
	tile_req: impl Fn(usize, usize) -> StackReq,
) -> StackReq {
	let macs = m.saturating_mul(n).saturating_mul(k);
	let estimate = crate::utils::cost::serial_time(macs, ns_per_mac);
	// One evaluation of `tile_req` per distinct tile shape over all the widths: the grids of
	// neighbouring widths often share their tiles, and a request is not cheap (#34). The
	// shapes past the cache's size are evaluated each time.
	let mut seen = [(0usize, 0usize, StackReq::EMPTY); 32];
	let mut len = 0;
	let mut cached = |r: usize, c: usize| {
		if let Some(&(_, _, req)) =
			seen[..len].iter().find(|&&(sr, sc, _)| (sr, sc) == (r, c))
		{
			return req;
		}
		let req = tile_req(r, c);
		if len < seen.len() {
			seen[len] = (r, c, req);
			len += 1;
		}
		req
	};
	let mut req = cached(m, n);
	for width in split_widths(par, estimate) {
		let (bytes, tiles) = split_part_bytes(m, n, width, &mut cached);
		if bytes != 0 {
			req = req.or(StackReq::new::<u8>(bytes.saturating_mul(tiles)));
		}
	}
	req
}

/// Runs a product on the width of `par` that its serial time (`ns_per_mac` per multiply-add)
/// pays for: on one thread, `seq(dst, lhs, rhs)`; on a team, `seq` on each tile of a grid over
/// `dst` ([`tile_grid`]: the grid that packs the least operand per participant, with edges on
/// [`ROW_GRAIN`]/[`COL_GRAIN`], as colmat-rs's `gemm_tiled`). The columns of the grid are dealt
/// to sub-teams, each of which deals its rows. The depth is never split, so every element is
/// computed as on one thread.
#[allow(clippy::too_many_arguments)]
fn split_product<T: ComplexField>(
	dst: MatMut<'_, T, usize, usize>,
	lhs: MatRef<'_, T, usize, usize>,
	rhs: MatRef<'_, T, usize, usize>,
	par: Par<'_>,
	ns_per_mac: f64,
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
	use crate::utils::thread::{for_each, for_each_with_par};
	let (m, n) = dst.shape();
	let k = lhs.ncols();
	let macs = m.saturating_mul(n).saturating_mul(k);
	let width = crate::utils::cost::par_width_time(
		&par,
		crate::utils::cost::serial_time(macs, ns_per_mac),
		1,
	);
	crate::utils::thread::with_width(par, width, |par| {
		let width = if matches!(par, Par::Seq) {
			1
		} else {
			par.degree()
		};
		let (rh, cw, nrow, ncol) = split_tiles(m, n, width);
		if nrow * ncol == 1 {
			return seq(dst, lhs, rhs, stack);
		}
		// one part of the stack per tile, in the order of the tiles (column-major over the
		// grid), each large enough for every tile shape
		let (bytes, tiles) = split_part_bytes(m, n, width, &tile_req);
		let (parts, _) = stack.make_aligned_uninit::<u8>(bytes * tiles, 1);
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

/// `Gemm::gemm_scratch` of a native type on `main`.
pub(super) fn native_scratch<T: Native>(
	m: usize,
	n: usize,
	k: usize,
	par: ParShape,
) -> StackReq {
	if cfg!(miri)
		|| m.saturating_mul(n).saturating_mul(k) <= NANO_GEMM_THRESHOLD
	{
		return StackReq::EMPTY;
	}
	let ns = native_ns_per_mac::<T>();
	// The host probe (#55) runs once per process. Its SME and cache probes call `sysctl` on
	// macOS, which allocates: run it here, in the query, so that the product that follows
	// allocates nothing even when it is the first of the process. `t4a-gemm` reads the same
	// cached answers. After the first call this is one atomic load.
	let _ = crate::host::info();
	#[cfg(all(target_arch = "x86_64", feature = "std"))]
	if let Some(instr) = x86_instr(packed_path()) {
		return split_product_scratch(m, n, k, par, ns, |r, c| {
			x86_req(T::DTYPE, instr, r, c, k)
		});
	}
	split_product_scratch(m, n, k, par, ns, |r, c| {
		gemm::gemm_scratch::<T>(r, c, k, gemm::Parallelism::None)
	})
}

/// `Gemm::gemm` (with `Some(stack)`) and `Gemm::gemm_alloc` (with `None`) of a native
/// type: `nano-gemm`, or one packed call per tile of the team split.
#[allow(clippy::too_many_arguments)]
pub(super) fn native_gemm<T: Native>(
	dst: MatMut<'_, T, usize, usize>,
	accum: Accum,
	lhs: MatRef<'_, T, usize, usize>,
	conj_lhs: Conj,
	rhs: MatRef<'_, T, usize, usize>,
	conj_rhs: Conj,
	alpha: &T,
	par: Par<'_>,
	stack: Option<&mut MemStack>,
) {
	if cfg!(miri) {
		return generic_gemm(
			dst, accum, lhs, conj_lhs, rhs, conj_rhs, alpha, par,
		);
	}
	let (m, n) = dst.shape();
	let k = lhs.ncols();
	if m.saturating_mul(n).saturating_mul(k) <= NANO_GEMM_THRESHOLD {
		return T::nano(dst, accum, lhs, conj_lhs, rhs, conj_rhs, alpha);
	}
	let alpha = *alpha;
	let ns = native_ns_per_mac::<T>();
	// the allocating entries split an empty stack: no tile takes a part of it
	let from_stack = stack.is_some();
	let mut empty = [];
	let stack = match stack {
		Some(stack) => stack,
		None => MemStack::new(&mut empty),
	};
	#[cfg(all(target_arch = "x86_64", feature = "std"))]
	if let Some(instr) = x86_instr(packed_path()) {
		let tile_req = |r, c| {
			if from_stack {
				x86_req(T::DTYPE, instr, r, c, k)
			} else {
				StackReq::EMPTY
			}
		};
		return split_product(
			dst,
			lhs,
			rhs,
			par,
			ns,
			tile_req,
			stack,
			|dst, lhs, rhs, stack| {
				x86_tile(
					instr,
					false,
					dst,
					accum,
					lhs,
					conj_lhs,
					rhs,
					conj_rhs,
					&alpha,
					from_stack.then_some(stack),
				)
			},
		);
	}
	let tile_req = |r, c| {
		if from_stack {
			gemm::gemm_scratch::<T>(r, c, k, gemm::Parallelism::None)
		} else {
			StackReq::EMPTY
		}
	};
	split_product(
		dst,
		lhs,
		rhs,
		par,
		ns,
		tile_req,
		stack,
		|dst, lhs, rhs, stack| {
			t4a_tile(
				dst,
				accum,
				lhs,
				conj_lhs,
				rhs,
				conj_rhs,
				alpha,
				from_stack.then_some(stack),
			)
		},
	)
}

/// `len` consecutive parts of `bytes` bytes of a stack buffer, dealt out with the tiles of
/// [`split_product`]: `main`'s, now private to `colmat-primitives`'s `split.rs`.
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
