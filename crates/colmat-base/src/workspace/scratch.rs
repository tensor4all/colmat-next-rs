//! The scratch of one invocation in three classes ([`ScratchReq`], #79 stage 1).
//!
//! Specified in `tensor4all-meta` `docs/design/numa-workspace-v1.md` §6.1 and §6.3; the names
//! and the composition rules were agreed in #79 (proposed in this trial, maintainer decision of
//! 2026-12-07).

use super::{MemStack, StackReq};
use core::mem::MaybeUninit;

/// The alignment of every region the caller-backed route carves: a cache line, so that the
/// slots of two participants never share one.
pub const REGION_ALIGN: usize = 64;

/// The bytes a region that starts on [`REGION_ALIGN`] needs to hold `req`, a multiple of
/// [`REGION_ALIGN`]: its size, the padding an alignment above [`REGION_ALIGN`] may cost, rounded
/// up. `usize::MAX` when `req` overflowed.
///
/// ```
/// use colmat_base::workspace::{StackReq, region_bytes};
/// assert_eq!(region_bytes(StackReq::EMPTY), 0);
/// assert_eq!(region_bytes(StackReq::new::<f64>(3)), 64);
/// assert_eq!(region_bytes(StackReq::new_aligned::<f64>(16, 128)), 192);
/// ```
pub const fn region_bytes(req: StackReq) -> usize {
	let align = req.align_bytes();
	if align == 0 {
		return usize::MAX;
	}
	let size = req.size_bytes();
	if size == 0 {
		return 0;
	}
	let pad = align.saturating_sub(REGION_ALIGN);
	match size.checked_add(pad) {
		Some(x) => match x.checked_next_multiple_of(REGION_ALIGN) {
			Some(x) => x,
			None => usize::MAX,
		},
		None => usize::MAX,
	}
}

/// A request of `bytes` bytes on [`REGION_ALIGN`]; [`StackReq::OVERFLOW`] for `usize::MAX`.
const fn bytes_req(bytes: usize) -> StackReq {
	if bytes == usize::MAX {
		StackReq::OVERFLOW
	} else if bytes == 0 {
		StackReq::EMPTY
	} else {
		StackReq::new_aligned::<u8>(bytes, REGION_ALIGN)
	}
}

/// The scratch of one invocation of a primitive or a driver, in three classes (spec §6.1):
///
/// - [`shared`](Self::shared): once per invocation, from the driver (the caller's stack);
/// - [`per_domain`](Self::per_domain): once per L3 domain. Non-empty only for GEMM on a
///   team-driven kernel, so empty everywhere in stage 1;
/// - [`per_member`](Self::per_member): once per participant that runs the invocation, the
///   leader included.
///
/// The backends' queries (`Backend::*_scratch` in `colmat-primitives`) and the drivers' return
/// it. On one thread and on a team borrowed from a plain pool, the caller's stack supplies all
/// three ([`ScratchReq::caller_backed`], spec §6.3).
///
/// ```
/// use colmat_base::workspace::{ScratchReq, StackReq};
/// let req = ScratchReq::new(
///     StackReq::new::<f64>(100),
///     StackReq::EMPTY,
///     StackReq::new::<f64>(8),
/// );
/// // 800 bytes rounded up to the 64-byte regions, then one 64-byte slot per participant
/// assert_eq!(req.caller_backed(4).size_bytes(), 832 + 4 * 64);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct ScratchReq {
	/// Once per invocation, from the driver (the caller's stack).
	pub shared: StackReq,
	/// Once per L3 domain: non-empty only for GEMM on a team-driven kernel, so empty in stage 1.
	pub per_domain: StackReq,
	/// Once per participant that runs the invocation, the leader included.
	pub per_member: StackReq,
	/// What the parts of the invocation that keep a team token with a workspace take from that
	/// workspace instead (#79 stage 2, proposed in this trial). It is no part of the caller's
	/// stack, which still holds `per_member` for the parts on `Par::Seq` and for a part whose
	/// slot does not fit; [`reserve_workspace`](super::reserve_workspace) asks the team for it.
	/// Empty on every other route, and for a kernel that finds its own memory on a team.
	pub workspace: WorkspaceScratch,
}

/// What an invocation takes from the workspace of its team ([`ScratchReq::workspace`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WorkspaceScratch {
	/// Once per L3 domain, shared by its participants. No kernel asks for it yet.
	pub per_domain: StackReq,
	/// Once per participant.
	pub per_member: StackReq,
}

impl WorkspaceScratch {
	/// Nothing.
	pub const EMPTY: Self = Self {
		per_domain: StackReq::EMPTY,
		per_member: StackReq::EMPTY,
	};

	/// `req` once per participant.
	#[inline]
	pub const fn per_member(req: StackReq) -> Self {
		Self {
			per_domain: StackReq::EMPTY,
			per_member: req,
		}
	}

	/// The larger of the two in each class.
	#[inline]
	pub const fn or(self, other: Self) -> Self {
		Self {
			per_domain: or1(self.per_domain, other.per_domain),
			per_member: or1(self.per_member, other.per_member),
		}
	}
}

impl Default for ScratchReq {
	#[inline]
	fn default() -> Self {
		Self::EMPTY
	}
}

impl ScratchReq {
	/// No scratch in any class.
	pub const EMPTY: Self = Self {
		shared: StackReq::EMPTY,
		per_domain: StackReq::EMPTY,
		per_member: StackReq::EMPTY,
		workspace: WorkspaceScratch::EMPTY,
	};

	/// The request of the three classes, and nothing from the team's workspace.
	#[inline]
	pub const fn new(
		shared: StackReq,
		per_domain: StackReq,
		per_member: StackReq,
	) -> Self {
		Self {
			shared,
			per_domain,
			per_member,
			workspace: WorkspaceScratch::EMPTY,
		}
	}

	/// This request, with [`workspace`](Self::workspace) at least `req` as well.
	#[inline]
	pub const fn with_workspace(mut self, req: WorkspaceScratch) -> Self {
		self.workspace = self.workspace.or(req);
		self
	}

	/// `req` once per invocation, and nothing in the other classes.
	#[inline]
	pub const fn shared(req: StackReq) -> Self {
		Self::new(req, StackReq::EMPTY, StackReq::EMPTY)
	}

	/// `req` once per participant, and nothing in the other classes.
	#[inline]
	pub const fn per_member(req: StackReq) -> Self {
		Self::new(StackReq::EMPTY, StackReq::EMPTY, req)
	}

	/// The bytes of the caller-backed route on `width` participants (spec §6.3): the
	/// [`region_bytes`] of `shared`, then of `per_domain` once (the participants as one domain),
	/// then of `per_member` once per participant. `usize::MAX` on overflow.
	pub const fn caller_backed_bytes(&self, width: usize) -> usize {
		let shared = region_bytes(self.shared);
		let domain = region_bytes(self.per_domain);
		let member = region_bytes(self.per_member);
		let members = match member.checked_mul(width) {
			Some(x) => x,
			None => return usize::MAX,
		};
		match shared.checked_add(domain) {
			Some(x) => match x.checked_add(members) {
				Some(x) => x,
				None => usize::MAX,
			},
			None => usize::MAX,
		}
	}

	/// The stack the caller-backed route takes on `width` participants (spec §6.3): `shared`,
	/// then `per_domain` once (the participants as one domain), then `per_member` once per
	/// participant, each in a region of its own on a 64-byte boundary ([`region_bytes`]).
	///
	/// A stack that holds it serves the invocation on any `Par` of at most `width`
	/// participants; the backends' runs take it at their plan's estimate width.
	#[inline]
	pub const fn caller_backed(&self, width: usize) -> StackReq {
		bytes_req(self.caller_backed_bytes(width))
	}

	/// Two steps one after the other, with the memory reused: each class the larger of the two.
	///
	/// A request with nothing in a class leaves the other's unchanged there; otherwise the class
	/// becomes a region of [`region_bytes`], so that a run can carve it wherever its region
	/// starts.
	#[inline]
	pub const fn or(self, other: Self) -> Self {
		Self::new(
			or1(self.shared, other.shared),
			or1(self.per_domain, other.per_domain),
			or1(self.per_member, other.per_member),
		)
		.with_workspace(self.workspace)
		.with_workspace(other.workspace)
	}

	/// Two buffers alive at once in the same invocation: each class laid out side by side, the
	/// first in front, each in a region of its own ([`region_bytes`]).
	///
	/// [`workspace`](Self::workspace) is the larger of the two, not their sum: a participant holds
	/// one slot of the workspace at a time. [`with_member_slot`](super::with_member_slot) consumes
	/// the `Par` and hands its closure a stack only, so what runs on a slot has no token to take
	/// a second one from.
	#[inline]
	pub const fn and(self, other: Self) -> Self {
		const fn and1(a: StackReq, b: StackReq) -> StackReq {
			if is_empty(a) {
				return b;
			}
			if is_empty(b) {
				return a;
			}
			let (x, y) = (region_bytes(a), region_bytes(b));
			match x.checked_add(y) {
				Some(s) => bytes_req(s),
				None => StackReq::OVERFLOW,
			}
		}
		Self::new(
			and1(self.shared, other.shared),
			and1(self.per_domain, other.per_domain),
			and1(self.per_member, other.per_member),
		)
		.with_workspace(self.workspace)
		.with_workspace(other.workspace)
	}

	/// Whether a stack laid out for `self` holds `other`, class by class: each class of `self`
	/// is a region at least as large as the same class of `other` ([`region_bytes`]). A
	/// driver's bound holds the request of each plan it runs (#83).
	#[inline]
	pub const fn holds(&self, other: &Self) -> bool {
		region_bytes(self.shared) >= region_bytes(other.shared)
			&& region_bytes(self.per_domain) >= region_bytes(other.per_domain)
			&& region_bytes(self.per_member) >= region_bytes(other.per_member)
			&& region_bytes(self.workspace.per_domain)
				>= region_bytes(other.workspace.per_domain)
			&& region_bytes(self.workspace.per_member)
				>= region_bytes(other.workspace.per_member)
	}
}

/// The larger of two requests; as a region of [`region_bytes`] when neither is empty.
const fn or1(a: StackReq, b: StackReq) -> StackReq {
	if is_empty(a) {
		return b;
	}
	if is_empty(b) {
		return a;
	}
	let (x, y) = (region_bytes(a), region_bytes(b));
	bytes_req(if x > y { x } else { y })
}

/// Whether `req` takes no memory (and did not overflow).
const fn is_empty(req: StackReq) -> bool {
	req.size_bytes() == 0 && req.align_bytes() != 0
}

/// Takes a region of `bytes` bytes on [`REGION_ALIGN`] from the front of `stack`, as its own
/// stack, and returns it with the rest.
///
/// The carving step of the caller-backed route: a part of an invocation that holds a request
/// `req` takes `carve(stack, region_bytes(req))`.
///
/// # Panics
///
/// When `stack` cannot hold the region.
#[track_caller]
#[inline]
pub fn carve(
	stack: &mut MemStack,
	bytes: usize,
) -> (&mut MemStack, &mut MemStack) {
	let (front, rest) = take_region(stack, bytes);
	(MemStack::new(front), rest)
}

/// Takes `bytes` bytes on [`REGION_ALIGN`] from the front of `stack`, and returns them with the
/// rest; nothing, and no alignment, for zero bytes (an empty stack holds an empty region).
///
/// # Panics
///
/// When `stack` cannot hold the region.
#[track_caller]
#[inline]
pub fn take_region(
	stack: &mut MemStack,
	bytes: usize,
) -> (&mut [MaybeUninit<u8>], &mut MemStack) {
	if bytes == 0 {
		return (&mut [], stack);
	}
	stack.make_aligned_uninit::<u8>(bytes, REGION_ALIGN)
}

/// The caller-backed stack of one invocation, cut into its classes ([`CallerBacked::split`]).
pub struct CallerBacked<'a> {
	/// The region of `shared`.
	pub shared: &'a mut MemStack,
	/// The region of `per_domain`, once.
	pub per_domain: &'a mut MemStack,
	/// The `width` slots of `per_member`, one after the other, each of
	/// [`slot_bytes`](Self::slot_bytes).
	pub members: &'a mut [MaybeUninit<u8>],
	/// The bytes of one slot of `per_member`: [`region_bytes`] of it.
	pub slot_bytes: usize,
}

impl<'a> CallerBacked<'a> {
	/// Cuts the front of `stack` into the classes of `req` on `width` participants, in the order
	/// of [`ScratchReq::caller_backed`].
	///
	/// # Panics
	///
	/// When `stack` cannot hold `req.caller_backed(width)`.
	#[track_caller]
	pub fn split(
		stack: &'a mut MemStack,
		req: &ScratchReq,
		width: usize,
	) -> Self {
		let total = req.caller_backed_bytes(width);
		equator::assert!(
			total != usize::MAX,
			"the caller-backed scratch overflows"
		);
		let (region, _) = take_region(stack, total);
		let (shared, rest) = region.split_at_mut(region_bytes(req.shared));
		let (domain, members) = rest.split_at_mut(region_bytes(req.per_domain));
		Self {
			shared: MemStack::new(shared),
			per_domain: MemStack::new(domain),
			members,
			slot_bytes: region_bytes(req.per_member),
		}
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn region_bytes_round_up_and_count_the_extra_alignment() {
		assert_eq!(region_bytes(StackReq::EMPTY), 0);
		assert_eq!(region_bytes(StackReq::new::<u8>(1)), 64);
		assert_eq!(region_bytes(StackReq::new::<u8>(64)), 64);
		assert_eq!(region_bytes(StackReq::new::<u8>(65)), 128);
		assert_eq!(region_bytes(StackReq::new_aligned::<u8>(1, 64)), 64);
		// a 4 KiB alignment may cost up to 4096 - 64 bytes from a 64-byte boundary
		assert_eq!(region_bytes(StackReq::new_aligned::<u8>(1, 4096)), 4096);
		assert_eq!(region_bytes(StackReq::OVERFLOW), usize::MAX);
	}

	#[test]
	fn caller_backed_lays_out_the_classes_by_region() {
		let req = ScratchReq::new(
			StackReq::new::<f64>(100),
			StackReq::new::<u8>(1),
			StackReq::new::<f64>(9),
		);
		// 832 + 64 + width * 128
		assert_eq!(req.caller_backed_bytes(1), 1024);
		assert_eq!(req.caller_backed_bytes(3), 832 + 64 + 3 * 128);
		assert_eq!(req.caller_backed(3).align_bytes(), REGION_ALIGN);
		assert_eq!(req.caller_backed(0).size_bytes(), 832 + 64);
		assert_eq!(ScratchReq::EMPTY.caller_backed(8), StackReq::EMPTY);
		let huge = ScratchReq::per_member(StackReq::new::<u8>(usize::MAX / 2));
		assert_eq!(huge.caller_backed(4), StackReq::OVERFLOW);
	}

	#[test]
	fn or_and_compose_each_class_on_its_own() {
		let a = ScratchReq::new(
			StackReq::new::<f64>(10),
			StackReq::EMPTY,
			StackReq::new::<f64>(20),
		);
		let b = ScratchReq::new(
			StackReq::new::<f64>(30),
			StackReq::EMPTY,
			StackReq::new::<f64>(1),
		);
		let or = a.or(b);
		assert_eq!(region_bytes(or.shared), 256);
		assert_eq!(or.per_domain, StackReq::EMPTY);
		assert_eq!(region_bytes(or.per_member), 192);
		let and = a.and(b);
		assert_eq!(region_bytes(and.shared), 128 + 256);
		assert_eq!(region_bytes(and.per_member), 192 + 64);
		// an empty side leaves the other unchanged, alignment included
		let staged = StackReq::new_aligned::<f64>(5, 128);
		let leaf = ScratchReq::per_member(staged);
		assert_eq!(leaf.or(ScratchReq::EMPTY), leaf);
		assert_eq!(ScratchReq::EMPTY.and(leaf), leaf);
		assert_eq!(leaf.per_member.align_bytes(), 128);
	}

	#[test]
	fn caller_backed_of_composed_children_covers_their_regions() {
		// two children at once on widths 3 and 2 of a team of 5: the parent's request (shared
		// added, per_member the larger) covers the two regions laid out one after the other
		let a = ScratchReq::new(
			StackReq::new::<f64>(7),
			StackReq::EMPTY,
			StackReq::new::<f64>(40),
		);
		let b = ScratchReq::new(
			StackReq::new::<f64>(70),
			StackReq::EMPTY,
			StackReq::new::<f64>(3),
		);
		let parent = ScratchReq::new(
			ScratchReq::shared(a.shared)
				.and(ScratchReq::shared(b.shared))
				.shared,
			StackReq::EMPTY,
			ScratchReq::per_member(a.per_member)
				.or(ScratchReq::per_member(b.per_member))
				.per_member,
		);
		assert!(
			a.caller_backed_bytes(3) + b.caller_backed_bytes(2)
				<= parent.caller_backed_bytes(5)
		);
	}

	#[test]
	fn split_cuts_the_classes_in_order() {
		let req = ScratchReq::new(
			StackReq::new::<u8>(65),
			StackReq::EMPTY,
			StackReq::new::<u8>(10),
		);
		let mut buf = super::super::MemBuffer::new(req.caller_backed(3));
		let stack = MemStack::new(&mut buf);
		let parts = CallerBacked::split(stack, &req, 3);
		assert_eq!(parts.slot_bytes, 64);
		assert_eq!(parts.members.len(), 3 * 64);
		assert_eq!(parts.members.as_ptr() as usize % REGION_ALIGN, 0);
		assert!(parts.shared.can_hold(StackReq::new::<u8>(65)));
		assert!(parts.per_domain.can_hold(StackReq::EMPTY));
	}

	#[test]
	#[should_panic]
	fn split_rejects_a_short_stack() {
		let req = ScratchReq::per_member(StackReq::new::<u8>(64));
		let mut buf = super::super::MemBuffer::new(req.caller_backed(2));
		let stack = MemStack::new(&mut buf);
		let _ = CallerBacked::split(stack, &req, 3);
	}
}
