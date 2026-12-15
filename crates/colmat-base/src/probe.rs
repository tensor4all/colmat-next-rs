//! The team dispatches of the calling thread (feature `probe-counters`, off by default; #100,
//! proposed in this trial).
//!
//! Each split of a team into children and each run of a team region counts one dispatch on the
//! thread that makes it. `colmat_primitives::probe` reads this counter next to its own; without
//! the feature this module is not compiled and the hooks compile to nothing.

use core::cell::Cell;

std::thread_local! {
	static DISPATCHES: Cell<u64> = const { Cell::new(0) };
}

/// The team dispatches made on this thread so far.
#[inline]
pub fn dispatches() -> u64 {
	DISPATCHES.try_with(Cell::get).unwrap_or(0)
}

/// Counts one team dispatch on this thread.
#[inline]
pub(crate) fn note_dispatch() {
	let _ = DISPATCHES.try_with(|n| n.set(n.get() + 1));
}
