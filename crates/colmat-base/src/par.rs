//! The parallelism token [`Par`] and its shape [`ParShape`].
//!
//! # Provenance
//!
//! Ported from colmat-rs `faer/src/lib.rs` at `71337cdc` (lines 1016-1194:
//! `Par`, `ParShape` and their methods). Changed: one feature, `threadteam`,
//! gates the parallel route (colmat-rs had `rayon` and `threadteam`); the
//! doctests name this crate. faer's MIT notice: `LICENSE-faer`.

#[cfg(feature = "threadteam")]
use core::num::NonZeroUsize;

use crate::workspace::{REGION_ALIGN, StackReq, region_bytes};

/// determines the parallelization configuration, and carries the right to execute with it
///
/// `Par` is neither `Copy` nor `Clone`: a `Team` owns exclusive authority over reserved
/// threads, so a duplicate could hand the same threads to two concurrent children. Every
/// function that runs work takes `Par` by value; a caller that needs another phase lends the
/// parallelism with [`Par::reborrow`], and concurrent children are created by splitting
/// (see [`crate::utils::thread::split`]), never by copying. Queries that only need the size
/// (workspace requirements, thresholds) use [`ParShape`] or [`Par::degree`].
///
/// ```
/// use colmat_base::{Par, ParShape};
/// // sizes are plain values
/// fn is_copy<T: Copy>() {}
/// is_copy::<ParShape>();
/// // phases lend, they do not copy
/// fn phase(_: Par<'_>) {}
/// let mut par = Par::Seq;
/// phase(par.reborrow());
/// phase(par);
/// ```
///
/// Not `Copy`:
///
/// ```compile_fail
/// fn is_copy<T: Copy>() {}
/// is_copy::<colmat_base::Par<'static>>();
/// ```
///
/// Not `Clone`:
///
/// ```compile_fail
/// fn is_clone<T: Clone>() {}
/// is_clone::<colmat_base::Par<'static>>();
/// ```
///
/// A phase that takes the parallelism consumes it:
///
/// ```compile_fail
/// fn phase(_: colmat_base::Par<'_>) {}
/// let par = colmat_base::Par::Seq;
/// phase(par);
/// phase(par);
/// ```
///
/// Concurrent children cannot both use the parent:
///
/// ```compile_fail
/// fn phase(_: colmat_base::Par<'_>) {}
/// let par = colmat_base::Par::Seq;
/// colmat_base::utils::thread::join_raw(|_| phase(par), |_| phase(par), colmat_base::Par::Seq);
/// ```
///
/// A nested child cannot also take its borrowed parent:
///
/// ```compile_fail,E0505
/// use colmat_base::Par;
///
/// fn nested_work(_child: Par<'_>, _parent: Par<'_>) {}
///
/// fn main() {
///     let mut parent = Par::Seq;
///     let child = parent.reborrow();
///     nested_work(child, parent);
/// }
/// ```
#[derive(Debug)]
pub enum Par<'team> {
	/// sequential, non portable across different platforms
	Seq,
	/// parallelized on the reserved members of a threadteam team. The value is the exclusive
	/// authority over them for as long as it lives; the number of participants is the size of the
	/// team. This is the only parallel route: see [`crate::utils::team::with_team`].
	#[cfg(feature = "threadteam")]
	Team(threadteam::TeamExec<'team>),
	/// owns the lifetime when the parallel route is not compiled (no `threadteam` feature): a
	/// build without it has no way to make a team, so this variant is never constructed
	#[cfg(not(feature = "threadteam"))]
	#[doc(hidden)]
	__Lifetime(
		core::convert::Infallible,
		core::marker::PhantomData<&'team ()>,
	),
}

/// the shape of a [`Par`]: which kind of parallelism and how many threads, without the
/// right to run anything. `Copy`, so workspace queries and thresholds can use it freely; it
/// cannot be passed to any function that executes work.
#[allow(clippy::large_enum_variant)] // public enum shape; boxing a variant would change the API
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ParShape {
	/// sequential
	Seq,
	/// a threadteam team of this many participants, with the dispatch costs of the pool it
	/// belongs to (see [`ParShape::dispatch_cost`]), and what the workspace of its token offers:
	/// the token of a reserved [`Team`](threadteam::Team) has one, that of a plain pool section
	/// has not (`None`; #79)
	#[cfg(feature = "threadteam")]
	Team(
		NonZeroUsize,
		threadteam::DispatchCosts,
		Option<TeamWorkspace>,
	),
}

/// What the workspace of a team offers a participant, as part of a [`ParShape`] (#79 stage 2,
/// proposed in this trial). The parts of a team have the same one.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct TeamWorkspace {
	member_limit: usize,
}

impl TeamWorkspace {
	/// A workspace in which every participant of the team can hold a slot of `member_limit`
	/// bytes at once.
	#[inline]
	pub const fn new(member_limit: usize) -> Self {
		Self { member_limit }
	}

	/// The bytes of the largest slot that every participant of the team can hold at once.
	#[inline]
	pub const fn member_limit(self) -> usize {
		self.member_limit
	}

	/// Whether every participant can hold a slot for `req` at once. A part whose request does
	/// not fit runs on the caller's stack, which holds it on every route: a temporary exception,
	/// until the kernels share a pack per L3 domain. Such a part loses the placement of its
	/// memory; `colmat_primitives::probe` counts them.
	#[inline]
	pub const fn fits(self, req: StackReq) -> bool {
		region_bytes(req) <= self.member_limit
	}

	/// The slot to reserve for parts that ask for `bound` at most: `bound`, or the largest slot
	/// when some of them do not [fit](Self::fits).
	#[inline]
	pub const fn slot_for(self, bound: StackReq) -> StackReq {
		if self.fits(bound) {
			bound
		} else {
			let bytes = self.member_limit - self.member_limit % REGION_ALIGN;
			if bytes == 0 {
				StackReq::EMPTY
			} else {
				StackReq::new_aligned::<u8>(bytes, REGION_ALIGN)
			}
		}
	}
}

impl ParShape {
	/// sequential
	#[inline]
	pub const fn seq() -> Self {
		Self::Seq
	}

	/// `Team(nthreads)` with the host default dispatch costs and no workspace, zero treated as
	/// one. A query with it asks for the larger stack: it also serves the parts that would find
	/// their memory in a workspace. The shape of a token is [`Par::shape`].
	#[cfg(feature = "threadteam")]
	#[inline]
	pub fn team(nthreads: usize) -> Self {
		Self::Team(
			NonZeroUsize::new(nthreads.max(1)).unwrap(),
			threadteam::DispatchCosts::host_default(),
			None,
		)
	}

	/// This shape on a token with `workspace`, or without one; `Seq` stays `Seq`.
	#[inline]
	pub fn with_workspace(self, workspace: Option<TeamWorkspace>) -> Self {
		let _ = workspace;
		match self {
			Self::Seq => Self::Seq,
			#[cfg(feature = "threadteam")]
			Self::Team(n, costs, _) => Self::Team(n, costs, workspace),
		}
	}

	/// What the workspace of the token offers; `None` without one, and for `Seq`.
	/// The parts of a team have the same.
	#[inline]
	pub fn workspace(self) -> Option<TeamWorkspace> {
		match self {
			Self::Seq => None,
			#[cfg(feature = "threadteam")]
			Self::Team(_, _, workspace) => workspace,
		}
	}

	/// Whether the token this shape was taken from has a workspace.
	#[inline]
	pub fn has_workspace(self) -> bool {
		self.workspace().is_some()
	}

	/// the number of threads that should ideally execute an operation of this shape
	#[inline]
	pub fn degree(self) -> usize {
		match self {
			Self::Seq => 1,
			#[cfg(feature = "threadteam")]
			Self::Team(n, ..) => n.get(),
		}
	}

	/// The shape of the part of a `Par` of this shape that
	/// [`with_width`](crate::utils::thread::with_width) hands a region of `width`: `Seq` when
	/// `width` or the degree is below two, this shape when `width` is the degree or more, and
	/// otherwise a team of `width` with the same dispatch costs and workspace. A driver sizes the
	/// scratch of such a region with it (#88).
	#[inline]
	pub fn narrowed(self, width: usize) -> Self {
		if width < 2 || self.degree() < 2 {
			return Self::Seq;
		}
		if width >= self.degree() {
			return self;
		}
		match self {
			Self::Seq => Self::Seq,
			#[cfg(feature = "threadteam")]
			Self::Team(_, costs, workspace) => {
				Self::Team(NonZeroUsize::new(width).unwrap(), costs, workspace)
			},
		}
	}
}

impl Par<'_> {
	/// lends the parallelism for one phase. The parent is exclusively borrowed and unusable
	/// while the lent value lives, so a phase sequence never holds the authority twice.
	#[inline]
	pub fn reborrow(&mut self) -> Par<'_> {
		match self {
			Par::Seq => Par::Seq,
			#[cfg(feature = "threadteam")]
			Par::Team(team) => Par::Team(team.reborrow()),
			#[cfg(not(feature = "threadteam"))]
			Par::__Lifetime(x, _) => match *x {},
		}
	}

	/// the shape of this parallelism, without the right to execute with it
	#[inline]
	pub fn shape(&self) -> ParShape {
		match self {
			Par::Seq => ParShape::Seq,
			#[cfg(feature = "threadteam")]
			Par::Team(team) => ParShape::Team(
				team.size(),
				team.dispatch_costs(),
				team.workspace_member_limit().map(TeamWorkspace::new),
			),
			#[cfg(not(feature = "threadteam"))]
			Par::__Lifetime(x, _) => match *x {},
		}
	}

	/// the number of threads that should ideally execute an operation with the
	/// given parallelism
	#[inline]
	pub fn degree(&self) -> usize {
		match self {
			Par::Seq => 1,
			#[cfg(feature = "threadteam")]
			Par::Team(team) => team.size().get(),
			#[cfg(not(feature = "threadteam"))]
			Par::__Lifetime(x, _) => match *x {},
		}
	}
}
