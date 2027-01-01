//! The slots a team's workspace gives its participants ([`reserve_workspace`],
//! [`with_member_slot`]; #79 stage 2, proposed in this trial).
//!
//! The workspace belongs to the [`Team`](threadteam::Team), not to a call: see "What stays after
//! the call" at [`reserve_workspace`].

#[cfg(feature = "threadteam")]
use super::{MemStack, StackReq, WorkspaceScratch};
use super::{ScratchReq, region_bytes};
use crate::Par;

/// The layout of `req` in a team's workspace: [`region_bytes`] of each class, on a cache line.
#[cfg(feature = "threadteam")]
fn layouts(req: WorkspaceScratch) -> threadteam::WorkspaceReq {
	let layout = |req| {
		core::alloc::Layout::from_size_align(
			region_bytes(req),
			super::REGION_ALIGN,
		)
		.expect("the workspace request overflows")
	};
	threadteam::WorkspaceReq {
		per_member: layout(req.per_member),
		per_domain: (region_bytes(req.per_domain) != 0)
			.then(|| layout(req.per_domain)),
	}
}

/// Makes the workspace of `par`'s team hold [`ScratchReq::workspace`] of `req`, each slot grown by
/// its own participant. An invocation calls it at its entry with a bound on what its parts take,
/// so that a workspace that is too small is found before any output is written; the parts then
/// find their slots ready ([`with_member_slot`]).
///
/// Nothing on `Par::Seq`, on a token without a workspace, and for an empty request. Once the
/// slots are large enough it dispatches nothing and allocates nothing.
///
/// # What stays after the call
///
/// The slots stay with the team after the invocation, so that the next one finds them ready:
/// they are not freed when it returns. An invocation whose bound is over the
/// [`member_limit`](crate::TeamWorkspace::member_limit) reserves slots of that limit for the parts
/// that do fit, and so **leaves the workspace filled up to its cap**. A large LU does this: with
/// the default cap of threadteam (at least 100 MiB), up to that much memory stays with the team.
///
/// The owner of the [`Team`](threadteam::Team) decides how much that is and when it goes back:
///
/// - [`Team::clear_workspace`](threadteam::Team::clear_workspace) frees every slot and keeps the
///   cap; the next invocation makes its slots again;
/// - [`Team::set_workspace_limit`](threadteam::Team::set_workspace_limit), or
///   [`PoolBuilder::workspace_limit`](threadteam::PoolBuilder::workspace_limit) before the team is
///   made, sets the cap. After lowering it, clear the workspace as well: a slot made under the
///   larger cap may take the room of another;
/// - [`Team::workspace_stats`](threadteam::Team::workspace_stats) reports the bytes held and the
///   cap;
/// - dropping the team, or turning it back into its pool, frees everything.
///
/// # Panics
///
/// When the team cannot hold the request or the OS refuses the memory
/// ([`WorkspaceError`](threadteam::WorkspaceError)). A request within the
/// [`member_limit`](crate::TeamWorkspace::member_limit) of the shape is over the cap only while
/// the caller holds a reservation of its own around the call.
#[track_caller]
pub fn reserve_workspace(par: &mut Par<'_>, req: &ScratchReq) {
	if region_bytes(req.workspace.per_member) == 0
		&& region_bytes(req.workspace.per_domain) == 0
	{
		return;
	}
	match par {
		Par::Seq => {},
		#[cfg(feature = "threadteam")]
		Par::Team(team) => {
			if !team.has_workspace() {
				return;
			}
			let grown = team
				.reserve(&layouts(req.workspace))
				.and_then(|mut slots| slots.ensure());
			if let Err(error) = grown {
				panic!("the team's workspace cannot hold the scratch: {error}");
			}
		},
		#[cfg(not(feature = "threadteam"))]
		Par::__Lifetime(x, _) => match *x {},
	}
}

/// Runs `f` on the calling thread with its own slot of the workspace of `par`'s team, of
/// [`region_bytes`] of `req` bytes. The other participants of `par` stay parked.
///
/// `f` cannot take a second slot while it holds this one: the call consumes `par`, and `f` gets
/// no token of its own. That is why [`ScratchReq::and`] takes the larger slot and not the sum.
///
/// ```compile_fail,E0382
/// use colmat_base::Par;
/// use colmat_base::workspace::{StackReq, with_member_slot};
/// fn nested(mut par: Par<'_>) {
///     let slot = StackReq::new::<u8>(64);
///     with_member_slot(par, slot, |_| with_member_slot(par.reborrow(), slot, |_| {}));
/// }
/// ```
///
/// # Panics
///
/// When `par` has no workspace ([`ParShape::has_workspace`](crate::ParShape::has_workspace)),
/// and as [`reserve_workspace`], before `f` runs.
#[cfg(feature = "threadteam")]
#[track_caller]
pub fn with_member_slot(
	par: Par<'_>,
	req: StackReq,
	f: impl FnOnce(&mut MemStack),
) {
	/// The closure, taken once.
	struct Once<F>(core::cell::UnsafeCell<Option<F>>);
	// SAFETY: the split below has the single child `0` of one participant, led by the calling
	// thread, and the section of that child runs its body once, on that thread: the cell is
	// never accessed from another thread and `F` does not cross one.
	unsafe impl<F> Sync for Once<F> {}
	impl<F> Once<F> {
		// a method, so that the closure captures the whole `Once` and not its field
		fn get(&self) -> *mut Option<F> {
			self.0.get()
		}
	}
	let Par::Team(team) = par else {
		panic!("a sequential `Par` has no workspace")
	};
	let once = Once(core::cell::UnsafeCell::new(Some(f)));
	let req = layouts(WorkspaceScratch::per_member(req));
	team.split(&[1], |_, mut child| {
		let ran = child.reserve(&req).and_then(|mut slot| {
			slot.run_with(|_, workspace| {
				// SAFETY: see `Once`: the only access to the cell
				let f =
					unsafe { (*once.get()).take() }.expect("one participant");
				f(MemStack::new(workspace.member_scratch()))
			})
		});
		if let Err(error) = ran {
			panic!("the team's workspace cannot hold the scratch: {error}");
		}
	})
	.expect("a team has a participant");
}
