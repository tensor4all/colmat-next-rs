//! Strided test buffers shared by the layout-exhaustive tests (#14, #16).
//!
//! A [`Strided`] owns a buffer and describes an `m x n` view of it with
//! strides `(rs, cs)`; the slots that the view does not cover hold a padding
//! value, so a test can check that an operation wrote nowhere else.

use crate::internal_prelude::*;
use alloc::vec;
use alloc::vec::Vec;

/// The strides of the 16 layouts the exhaustive tests visit: column-major
/// and row-major, with unit or doubled inner stride, each axis forward or
/// reversed. For every one, distinct `(i, j)` map to distinct offsets.
pub fn layouts(m: usize, n: usize) -> Vec<(isize, isize)> {
	let mut out = Vec::new();
	for inner in [1isize, 2] {
		for s1 in [1isize, -1] {
			for s2 in [1isize, -1] {
				out.push((s1 * inner, s2 * inner * m.max(1) as isize));
				out.push((s2 * inner * n.max(1) as isize, s1 * inner));
			}
		}
	}
	out
}

/// The widths of the checks that run on teams: 1 (`Par::Seq`) to 8.
///
/// Under `cfg(coverage)`, which only `cargo llvm-cov` sets, 1, 2, 3 and 8: the members of a team
/// contend on the shared coverage counters, and that job asks only whether a line runs (#37).
/// This is the one place that drops widths; every other build checks all of them.
pub fn team_widths() -> impl Iterator<Item = usize> {
	(1..=8).filter(|w| !cfg!(coverage) || matches!(w, 1 | 2 | 3 | 8))
}

/// An `m x n` view over an owned buffer, with strides `(rs, cs)`.
pub struct Strided<T> {
	buf: Vec<T>,
	base: usize,
	pub m: usize,
	pub n: usize,
	rs: isize,
	cs: isize,
	pad: T,
}

impl<T: Copy + PartialEq + core::fmt::Debug> Strided<T> {
	/// A buffer just large enough for the view, every slot `pad` except the
	/// view's elements, which are `fill(i, j)`.
	pub fn new(
		m: usize,
		n: usize,
		(rs, cs): (isize, isize),
		pad: T,
		fill: impl Fn(usize, usize) -> T,
	) -> Self {
		let span = |len: usize, s: isize| (len.max(1) - 1) as isize * s;
		let lo = span(m, rs).min(0) + span(n, cs).min(0);
		let hi = span(m, rs).max(0) + span(n, cs).max(0);
		let mut this = Self {
			buf: vec![pad; (hi - lo + 1) as usize],
			base: (-lo) as usize,
			m,
			n,
			rs,
			cs,
			pad,
		};
		for j in 0..n {
			for i in 0..m {
				let k = this.offset(i, j);
				this.buf[k] = fill(i, j);
			}
		}
		this
	}

	fn offset(&self, i: usize, j: usize) -> usize {
		(self.base as isize + i as isize * self.rs + j as isize * self.cs)
			as usize
	}

	/// The element `(i, j)`, read from the buffer, not through a view.
	pub fn get(&self, i: usize, j: usize) -> T {
		self.buf[self.offset(i, j)]
	}

	pub fn view(&self) -> MatRef<'_, T> {
		// SAFETY: the buffer holds every offset `base + i * rs + j * cs` for
		// `i < m`, `j < n` (`new` sized it from their extremes), its pointer
		// is non-null, and the view borrows `self` for its lifetime.
		unsafe {
			MatRef::from_raw_parts(
				self.buf.as_ptr().add(self.base),
				self.m,
				self.n,
				self.rs,
				self.cs,
			)
		}
	}

	pub fn view_mut(&mut self) -> MatMut<'_, T> {
		// SAFETY: as in `view`; in addition, distinct `(i, j)` map to
		// distinct offsets (every stride pair of `layouts`, and every
		// padded pair the tests use, has this property), and the view
		// borrows `self` mutably.
		unsafe {
			MatMut::from_raw_parts_mut(
				self.buf.as_mut_ptr().add(self.base),
				self.m,
				self.n,
				self.rs,
				self.cs,
			)
		}
	}

	/// The whole buffer, padding included, for the tests of
	/// [`assert_padding_untouched`](Self::assert_padding_untouched).
	#[cfg(test)]
	pub(crate) fn slots_mut(&mut self) -> &mut [T] {
		&mut self.buf
	}

	/// The view's slots as runs `[start, end)` of consecutive slots, in
	/// increasing order. When the lines along the axis of the smaller stride
	/// do not overlap each other's span (every layout of [`layouts`], and
	/// padded ones), they are walked in order; otherwise the offsets are
	/// sorted.
	fn runs_in_order(&self) -> Vec<(usize, usize)> {
		let mut offsets = Vec::new();
		let mut runs: Vec<(usize, usize)> = Vec::new();
		let push =
			|runs: &mut Vec<(usize, usize)>, start: usize, len: usize| {
				match runs.last_mut() {
					Some(last) if last.1 == start => last.1 += len,
					_ => runs.push((start, start + len)),
				}
			};
		let ((li, si), (lo, so)) =
			if self.rs.unsigned_abs() <= self.cs.unsigned_abs() {
				((self.m, self.rs), (self.n, self.cs))
			} else {
				((self.n, self.cs), (self.m, self.rs))
			};
		if li * lo == 0 {
			return runs;
		}
		let span = (li - 1) * si.unsigned_abs();
		if lo == 1 || span < so.unsigned_abs() {
			// each line from its lowest slot, the lines in increasing order
			let step = si.unsigned_abs();
			for o in 0..lo {
				let o = if so < 0 { lo - 1 - o } else { o };
				let first = (self.base as isize + o as isize * so) as usize
					- if si < 0 { span } else { 0 };
				if step == 1 {
					push(&mut runs, first, li);
				} else {
					for i in 0..li {
						push(&mut runs, first + i * step, 1);
					}
				}
			}
		} else {
			for j in 0..self.n {
				for i in 0..self.m {
					offsets.push(self.offset(i, j));
				}
			}
			offsets.sort_unstable();
			for k in offsets {
				push(&mut runs, k, 1);
			}
		}
		runs
	}

	/// Panics if a slot outside the view no longer holds the padding value.
	#[track_caller]
	pub fn assert_padding_untouched(&self, context: &str) {
		// The view's slots in increasing runs: the padding is the gaps between
		// them and the buffer's ends. Distinct `(i, j)` map to distinct
		// offsets (see `view_mut`).
		let mut start = 0;
		for (lo, hi) in self
			.runs_in_order()
			.into_iter()
			.chain([(self.buf.len(), self.buf.len())])
		{
			core::assert!(
				start <= lo,
				"{context}: two elements of the view share a slot"
			);
			if let Some(k) = self.buf[start..lo]
				.iter()
				.position(|slot| *slot != self.pad)
			{
				let k = start + k;
				assert_eq!(
					self.buf[k], self.pad,
					"{context}: slot {k} outside the view was written"
				);
			}
			start = hi;
		}
	}
}
