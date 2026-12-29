//! The native backend ([`NativeBackend`]) and its plan.

use colmat_base::mat::{MatMut, MatRef};
use colmat_base::workspace::{ScratchReq, WorkspaceScratch};
use colmat_base::{Accum, Conj, Par, ParShape, c32, c64};
use colmat_primitives::gemmt::{
	RecursivePlan, recursive_scratch, run_recursive, run_recursive_prechecked,
};
use colmat_primitives::generic::{generic_ns_per_mac, run_generic};
use colmat_primitives::lu::{LuLeafPlan, lu_leaf_scratch, run_lu_leaf};
use colmat_primitives::potrf::{
	LeafInfo, LeafPlan, NonPositivePivot, Regularization, leaf_scratch,
	run_leaf,
};
use colmat_primitives::probe_hooks::{self as probe, Op};
use colmat_primitives::split::{TilePlan, split_product};
use colmat_primitives::swap::{SwapPlan, run_swap};
use colmat_primitives::trsm::{
	SolvePlan, run_solve, run_solve_prechecked, solve_scratch,
};
use colmat_primitives::{
	Backend, Estimate, GemmCall, GemmtCall, LuLeafCall, PotrfLeafCall,
	SwapRowsCall, TrsmCall,
};
use colmat_traits::ComplexField;
use dyn_stack::{MemStack, StackReq};

/// The native backend: the kernels colmat-rs uses for `f32`, `f64`, `c32` and `c64`. It
/// implements [`Backend`] for those four types only.
///
/// - A product of at most `16^3` multiply-adds runs `nano-gemm`'s unrolled kernels, which take
///   any strides and allocate nothing.
/// - A larger one runs a packed kernel, one call per participant with no parallelism of its own
///   (a team splits the output first, [`split_product`]): `t4a-private-gemm-x86` on x86-64 with
///   AVX2 and FMA or AVX-512F, `t4a-gemm` everywhere else (NEON on aarch64, and SME on Apple M4
///   and later with the `apple-sme` feature, both selected by `t4a-gemm` at run time).
/// - Under Miri, which cannot run their assembly and intrinsics, the generic kernels stand in.
/// - The triangular solve ([`Backend::trsm_run`]) runs the recursion of
///   [`colmat_primitives::trsm`] over these products, and its plans stage a right-hand side whose
///   column stride crowds one L1 set (`kernel-selection.md` §12 row 16). There is no native
///   solve kernel: colmat-rs has none either.
/// - The Cholesky leaf ([`Backend::potrf_leaf_run`]) runs the kernel of
///   [`colmat_primitives::potrf`], colmat-rs's SIMD leaf, and its plans stage a leaf of order at
///   most 64 that is not column-major into a buffer of the plan's scratch (colmat-rs#192).
/// - The row transpositions ([`Backend::swap_rows_run`]) run the kernel of
///   [`colmat_primitives::swap`], as the generic backend does: a swap moves bits only.
/// - The LU leaf ([`Backend::lu_leaf_run`]) runs colmat-rs's SIMD leaf for `f32` and `f64` on a
///   column-major panel and the scalar leaf of [`colmat_primitives::lu`] otherwise, and its plans
///   stage a row-major panel into a column-major buffer of the plan's scratch (#78).
///
/// # Allocation
///
/// Both packed kernels have two entries (#34), and each run method of [`Backend`] takes one:
///
/// - [`Backend::gemm_run`] calls their `gemm_with_stack` entries, with the packing memory taken from
///   the caller's stack: one slot per participant that runs a tile of the plan's team split,
///   each [`Backend::gemm_scratch`]'s bound on the whole product, which holds the request of
///   every tile (#83). The exact request is not monotone in the shape (`t4a-gemm`, `f32` at
///   `k = 4096`: `4 x 156` asks 5.50 MiB and `4 x 176` asks 5.25 MiB), so the bound is
///   `t4a-gemm`'s `gemm_scratch_bound`. On x86-64, `t4a-private-gemm-x86` asks for its
///   L3-sized buffers whatever the shape, about twice the L3 size per tile
///   (`gemm_stack_bytes`).
/// - [`Backend::gemm_run_alloc`] calls their allocating entries, which keep the packing memory in
///   thread-locals: `t4a-gemm` allocates an L2-sized buffer on a thread's first call and a pack
///   buffer for every product above that size; `t4a-private-gemm-x86` allocates L3-sized
///   buffers on a thread's first call. The allocating entries of the product
///   ([`matmul`](colmat_primitives::matmul::matmul),
///   [`matmul_with_conj`](colmat_primitives::matmul::matmul_with_conj)) take this one,
///   so a small product does not pay for sizing and allocating a stack on every call, and the
///   x86-64 request above never reaches a per-call allocation.
///
/// Each impl names its concrete type, so a pointer is only ever handed to the kernel of the type
/// it points to: nothing is reinterpreted (debts K1, K2 of the design record; colmat-rs chose
/// these kernels through `IS_NATIVE_*` and `transmute_copy`, `faer/src/linalg/matmul/mod.rs` at
/// `71337cdc`, lines 1396-1595, whose calls are ported here; MIT, faer's notice in
/// `LICENSE-faer`).
///
/// It holds no state: the `tuning` override (§5.6) lives in `colmat_primitives::tuning`, and
/// the selection tables of #52 (§6) are not built yet.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct NativeBackend;

/// The kernel family a [`GemmPlan`] runs: the backend, not the kernel of each tile (see the
/// [crate documentation](crate), "Plans").
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum GemmPath {
	/// The generic kernels of `colmat-primitives` (under Miri).
	Generic,
	/// `nano-gemm`'s unrolled kernels, for a product of at most `16^3` multiply-adds.
	NanoGemm,
	/// `t4a-gemm`, which chooses NEON or SME (Apple M4 and later) itself.
	T4aGemm,
	/// `t4a-private-gemm-x86` with AVX2 and FMA.
	X86Avx2,
	/// `t4a-private-gemm-x86` with AVX-512F.
	X86Avx512,
}

/// The plan of [`NativeBackend`]'s matrix product: the path, and the team split
/// ([`TilePlan`]: the call and parallelism it was made for, the width and the tile grid).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GemmPlan {
	path: GemmPath,
	tiles: TilePlan,
	/// [`Backend::gemm_scratch`]: computed with the plan, in O(1) (#83).
	scratch: ScratchReq,
}

impl GemmPlan {
	/// The call the plan was made for.
	#[inline]
	pub fn call(&self) -> GemmCall {
		self.tiles.call()
	}

	/// The parallelism the plan was made for: a run must have a `Par` of this shape.
	#[inline]
	pub fn par(&self) -> ParShape {
		self.tiles.par()
	}

	/// The kernel family.
	#[inline]
	pub fn path(&self) -> GemmPath {
		self.path
	}

	/// The team split.
	#[inline]
	pub fn tiles(&self) -> TilePlan {
		self.tiles
	}

	/// The team width the product runs at: 1 on one thread.
	#[inline]
	pub fn width(&self) -> usize {
		self.tiles.width()
	}

	/// The rows and columns of a full tile of the team split; `(m, n)` for one tile.
	#[inline]
	pub fn tile(&self) -> (usize, usize) {
		self.tiles.tile()
	}

	/// The tile rows and tile columns of the team split; `(1, 1)` for one tile.
	#[inline]
	pub fn grid(&self) -> (usize, usize) {
		self.tiles.grid()
	}
}

/// The kernel family a [`GemmtPlan`] runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum GemmtPath {
	/// The recursion of `colmat-primitives` (`gemmt::run_recursive`) over this backend's
	/// product: every host but x86-64 with AVX2 and FMA or AVX-512F, and under Miri.
	Recursive,
	/// `t4a-private-gemm-x86` into the triangle (`DstKind::Lower`), with AVX2 and FMA.
	X86Avx2,
	/// `t4a-private-gemm-x86` into the triangle, with AVX-512F.
	X86Avx512,
}

/// The plan of [`NativeBackend`]'s triangular-output product: the path, the recursion's plan
/// (the call, the parallelism and the serial time; its width for the recursion), and, for the
/// x86-64 kernel, the number of column ranges of equal area the triangle is cut into on a team
/// (1 on one thread).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GemmtPlan {
	path: GemmtPath,
	recursive: RecursivePlan,
	parts: usize,
}

impl GemmtPlan {
	/// The call the plan was made for.
	#[inline]
	pub fn call(&self) -> GemmtCall {
		self.recursive.call()
	}

	/// The parallelism the plan was made for: a run must have a `Par` of this shape.
	#[inline]
	pub fn par(&self) -> ParShape {
		self.recursive.par()
	}

	/// The kernel family.
	#[inline]
	pub fn path(&self) -> GemmtPath {
		self.path
	}

	/// The team width the product runs at: 1 on one thread.
	#[inline]
	pub fn width(&self) -> usize {
		self.estimate().width
	}

	/// The recursion's plan, when the plan runs the recursion of `colmat-primitives`.
	#[inline]
	pub fn recursive(&self) -> Option<RecursivePlan> {
		(self.path == GemmtPath::Recursive).then_some(self.recursive)
	}

	/// For the x86-64 kernel, the column ranges of equal area the triangle is cut into, one
	/// per participant; 1 on one thread and on the recursion.
	#[inline]
	pub fn parts(&self) -> usize {
		self.parts
	}

	fn estimate(&self) -> Estimate {
		match self.path {
			GemmtPath::Recursive => self.recursive.estimate(),
			_ => Estimate::new(self.recursive.estimate().serial, self.parts),
		}
	}
}

/// Products of at most this many multiply-adds run `nano-gemm` (colmat-rs's threshold).
const NANO_GEMM_THRESHOLD: usize = 16 * 16 * 16;

mod lu;
// only the team tests compare with it
#[cfg(all(test, feature = "threadteam", not(miri)))]
mod main_path;
#[cfg(test)]
mod tests;

/// The packed path of this host: `t4a-private-gemm-x86` with the x86-64 kernel
/// [`colmat_base::host::info`] names (decided once per process, #55), `t4a-gemm` otherwise.
pub(crate) fn packed_path() -> GemmPath {
	#[cfg(all(target_arch = "x86_64", feature = "std"))]
	{
		use colmat_base::host::X86Kernel;
		match colmat_base::host::info().x86_kernel() {
			X86Kernel::Avx512 => return GemmPath::X86Avx512,
			X86Kernel::Avx2 => return GemmPath::X86Avx2,
			X86Kernel::None => {},
		}
	}
	GemmPath::T4aGemm
}

/// The instruction set of `t4a-private-gemm-x86` for an x86 path.
#[cfg(all(target_arch = "x86_64", feature = "std"))]
fn x86_instr(path: GemmPath) -> Option<private_gemm_x86::InstrSet> {
	use private_gemm_x86::InstrSet;
	match path {
		GemmPath::X86Avx512 => Some(InstrSet::Avx512),
		GemmPath::X86Avx2 => Some(InstrSet::Avx256),
		_ => None,
	}
}

/// The scratch of one `t4a-private-gemm-x86` call on an `r x c` tile of depth `k`: its
/// [`gemm_stack_bytes`](private_gemm_x86::gemm_stack_bytes), which already counts the bytes
/// the kernel skips to align its pages, so any start will do.
#[cfg(all(target_arch = "x86_64", feature = "std"))]
fn x86_req(
	dtype: private_gemm_x86::DType,
	instr: private_gemm_x86::InstrSet,
	r: usize,
	c: usize,
	k: usize,
) -> StackReq {
	StackReq::new::<u8>(private_gemm_x86::gemm_stack_bytes(
		dtype, instr, r, c, k,
	))
}

macro_rules! native {
	($($ty:ty => $nano:ident, $dtype:ident, $zero:expr, $one:expr;)*) => {$(
		impl Backend<$ty> for NativeBackend {
			type GemmPlan = GemmPlan;

			#[inline]
			fn gemm_plan(&self, call: GemmCall, par: ParShape) -> GemmPlan {
				probe::note_plan(Op::Gemm);
				native_plan::<$ty>(call, par)
			}

			/// The packing memory of one packed call on the whole product, per participant: a
			/// bound monotone in the shape, computed with the plan; empty for the `nano-gemm`
			/// range and under Miri.
			#[inline]
			fn gemm_scratch(&self, plan: &GemmPlan, _: usize) -> ScratchReq {
				probe::note_scratch(Op::Gemm);
				plan.scratch
			}

			#[inline]
			fn gemm_estimate(&self, plan: &GemmPlan) -> Estimate {
				plan.tiles.estimate()
			}

			/// The packed kernels' `*_with_stack` entries, with their memory from `stack`.
			///
			/// The stack check is the carving of the tiles' slots from the plan's stored
			/// bound (#83): no query is repeated, so [`Backend::gemm_run_prechecked`] runs
			/// this method's body, with the stack only asserted under `debug_assertions`.
			fn gemm_run(
				&self,
				plan: &GemmPlan,
				dst: MatMut<'_, $ty, usize, usize>,
				accum: Accum,
				lhs: MatRef<'_, $ty, usize, usize>,
				conj_lhs: Conj,
				rhs: MatRef<'_, $ty, usize, usize>,
				conj_rhs: Conj,
				alpha: &$ty,
				par: Par<'_>,
				stack: &mut MemStack,
			) {
				probe::note_run(Op::Gemm);
				native_run(plan, dst, accum, lhs, conj_lhs, rhs, conj_rhs, alpha, par, Some(stack))
			}

			/// [`Backend::gemm_run`]: the carving there already reads only the plan's
			/// bound, so nothing is skipped; with `debug_assertions` the stack is asserted to
			/// hold that bound at the plan's width, before `dst` is written (#98 review).
			fn gemm_run_prechecked(
				&self,
				plan: &GemmPlan,
				dst: MatMut<'_, $ty, usize, usize>,
				accum: Accum,
				lhs: MatRef<'_, $ty, usize, usize>,
				conj_lhs: Conj,
				rhs: MatRef<'_, $ty, usize, usize>,
				conj_rhs: Conj,
				alpha: &$ty,
				par: Par<'_>,
				stack: &mut MemStack,
			) {
				probe::note_run(Op::Gemm);
				probe::note_prechecked(Op::Gemm);
				debug_assert!(
					stack.can_hold(plan.scratch.caller_backed(plan.tiles.estimate().width))
				);
				native_run(plan, dst, accum, lhs, conj_lhs, rhs, conj_rhs, alpha, par, Some(stack))
			}

			/// The packed kernels' allocating entries, with their memory in thread-locals
			/// ([`NativeBackend`], "Allocation").
			fn gemm_run_alloc(
				&self,
				plan: &GemmPlan,
				dst: MatMut<'_, $ty, usize, usize>,
				accum: Accum,
				lhs: MatRef<'_, $ty, usize, usize>,
				conj_lhs: Conj,
				rhs: MatRef<'_, $ty, usize, usize>,
				conj_rhs: Conj,
				alpha: &$ty,
				par: Par<'_>,
			) {
				probe::note_run(Op::Gemm);
				native_run(plan, dst, accum, lhs, conj_lhs, rhs, conj_rhs, alpha, par, None)
			}

			type GemmtPlan = GemmtPlan;

			#[inline]
			fn gemmt_plan(&self, call: GemmtCall, par: ParShape) -> GemmtPlan {
				probe::note_plan(Op::Gemmt);
				native_gemmt_plan::<$ty>(call, par)
			}

			/// The recursion's products, or the packing memory of one `t4a-private-gemm-x86`
			/// call per part of the triangle.
			fn gemmt_scratch(&self, plan: &GemmtPlan) -> ScratchReq {
				probe::note_scratch(Op::Gemmt);
				native_gemmt_scratch::<$ty>(plan)
			}

			#[inline]
			fn gemmt_estimate(&self, plan: &GemmtPlan) -> Estimate {
				plan.estimate()
			}

			fn gemmt_run(
				&self,
				plan: &GemmtPlan,
				dst: MatMut<'_, $ty, usize, usize>,
				accum: Accum,
				lhs: MatRef<'_, $ty, usize, usize>,
				conj_lhs: Conj,
				rhs: MatRef<'_, $ty, usize, usize>,
				conj_rhs: Conj,
				alpha: &$ty,
				par: Par<'_>,
				stack: &mut MemStack,
			) {
				probe::note_run(Op::Gemmt);
				native_gemmt_run(plan, dst, accum, lhs, conj_lhs, rhs, conj_rhs, alpha, par, Some(stack), false)
			}

			/// The recursion without its stack check: the caller checked the plan's bound
			/// (#83). The x86-64 kernel keeps its own check.
			fn gemmt_run_prechecked(
				&self,
				plan: &GemmtPlan,
				dst: MatMut<'_, $ty, usize, usize>,
				accum: Accum,
				lhs: MatRef<'_, $ty, usize, usize>,
				conj_lhs: Conj,
				rhs: MatRef<'_, $ty, usize, usize>,
				conj_rhs: Conj,
				alpha: &$ty,
				par: Par<'_>,
				stack: &mut MemStack,
			) {
				probe::note_run(Op::Gemmt);
				probe::note_prechecked(Op::Gemmt);
				native_gemmt_run(plan, dst, accum, lhs, conj_lhs, rhs, conj_rhs, alpha, par, Some(stack), true)
			}

			/// The recursion's products and the x86-64 kernel with their allocating entries
			/// (their thread-locals).
			fn gemmt_run_alloc(
				&self,
				plan: &GemmtPlan,
				dst: MatMut<'_, $ty, usize, usize>,
				accum: Accum,
				lhs: MatRef<'_, $ty, usize, usize>,
				conj_lhs: Conj,
				rhs: MatRef<'_, $ty, usize, usize>,
				conj_rhs: Conj,
				alpha: &$ty,
				par: Par<'_>,
			) {
				probe::note_run(Op::Gemmt);
				native_gemmt_run(plan, dst, accum, lhs, conj_lhs, rhs, conj_rhs, alpha, par, None, false)
			}

			type TrsmPlan = SolvePlan;

			/// The recursion of `colmat_primitives::trsm` over this backend's product, staging
			/// a right-hand side whose column stride aliases L1 sets (§12 row 16).
			#[inline]
			fn trsm_plan(&self, call: TrsmCall, par: ParShape) -> SolvePlan {
				probe::note_plan(Op::Trsm);
				#[cfg(feature = "tuning")]
				let stage = match colmat_primitives::tuning::current().trsm {
					Some(colmat_primitives::tuning::TrsmKernel::InPlace) => false,
					Some(colmat_primitives::tuning::TrsmKernel::Staged) | None => true,
				};
				#[cfg(not(feature = "tuning"))]
				let stage = true;
				SolvePlan::new::<$ty>(call, par, native_ns_per_mac::<$ty>(), stage)
			}

			/// The products of the recursion and its staging buffers.
			fn trsm_scratch(&self, plan: &SolvePlan) -> ScratchReq {
				probe::note_scratch(Op::Trsm);
				solve_scratch::<$ty, _>(self, plan)
			}

			#[inline]
			fn trsm_estimate(&self, plan: &SolvePlan) -> Estimate {
				plan.estimate()
			}

			fn trsm_run(
				&self,
				plan: &SolvePlan,
				tri: MatRef<'_, $ty, usize, usize>,
				conj_tri: Conj,
				rhs: MatMut<'_, $ty, usize, usize>,
				par: Par<'_>,
				stack: &mut MemStack,
			) {
				probe::note_run(Op::Trsm);
				plan.check(&tri, &rhs, &par);
				#[cfg(feature = "trace-plans")]
				colmat_primitives::trace::note(colmat_primitives::trace::Primitive::Trsm, plan);
				run_solve(self, plan, tri, conj_tri, rhs, par, stack)
			}

			/// The recursion without its stack check: the caller checked the plan's bound
			/// (#83).
			fn trsm_run_prechecked(
				&self,
				plan: &SolvePlan,
				tri: MatRef<'_, $ty, usize, usize>,
				conj_tri: Conj,
				rhs: MatMut<'_, $ty, usize, usize>,
				par: Par<'_>,
				stack: &mut MemStack,
			) {
				probe::note_run(Op::Trsm);
				probe::note_prechecked(Op::Trsm);
				plan.check(&tri, &rhs, &par);
				#[cfg(feature = "trace-plans")]
				colmat_primitives::trace::note(colmat_primitives::trace::Primitive::Trsm, plan);
				run_solve_prechecked(self, plan, tri, conj_tri, rhs, par, stack)
			}

			type PotrfLeafPlan = LeafPlan;

			/// The leaf's kernel of `colmat_primitives::potrf`, staging a leaf of order at most
			/// 64 that is not column-major into a buffer of the plan's scratch (colmat-rs#192).
			#[inline]
			fn potrf_leaf_plan(&self, call: PotrfLeafCall, par: ParShape) -> LeafPlan {
				probe::note_plan(Op::PotrfLeaf);
				#[cfg(feature = "tuning")]
				{
					LeafPlan::with_forced_kernel(
						call,
						par,
						native_ns_per_mac::<$ty>(),
						true,
						colmat_primitives::tuning::current().potrf_leaf,
					)
				}
				#[cfg(not(feature = "tuning"))]
				{
					LeafPlan::new(call, par, native_ns_per_mac::<$ty>(), true)
				}
			}

			/// The square roots of the pivots and the staging buffer.
			fn potrf_leaf_scratch(&self, plan: &LeafPlan) -> ScratchReq {
				probe::note_scratch(Op::PotrfLeaf);
				leaf_scratch::<$ty>(plan)
			}

			#[inline]
			fn potrf_leaf_estimate(&self, plan: &LeafPlan) -> Estimate {
				plan.estimate()
			}

			fn potrf_leaf_run(
				&self,
				plan: &LeafPlan,
				a: MatMut<'_, $ty, usize, usize>,
				regularization: Regularization<<$ty as ComplexField>::Real>,
				par: Par<'_>,
				stack: &mut MemStack,
			) -> Result<LeafInfo, NonPositivePivot> {
				probe::note_run(Op::PotrfLeaf);
				plan.check(&a, &par);
				#[cfg(feature = "trace-plans")]
				colmat_primitives::trace::note(
					colmat_primitives::trace::Primitive::PotrfLeaf,
					plan,
				);
				run_leaf(plan, a, regularization, stack)
			}

			type SwapRowsPlan = SwapPlan;

			/// The kernel of `colmat_primitives::swap`, as the generic backend runs it: a swap
			/// moves bits, and colmat-rs has no other kernel for it.
			#[inline]
			fn swap_rows_plan(&self, call: SwapRowsCall, par: ParShape) -> SwapPlan {
				probe::note_plan(Op::SwapRows);
				#[cfg(feature = "tuning")]
				let _ = colmat_primitives::tuning::current();
				SwapPlan::new(
					call,
					par,
					colmat_base::utils::cost::rate::lu_swap().of::<$ty>(),
				)
			}

			/// Empty: a swap moves elements in place.
			#[inline]
			fn swap_rows_scratch(&self, _: &SwapPlan) -> ScratchReq {
				probe::note_scratch(Op::SwapRows);
				ScratchReq::EMPTY
			}

			#[inline]
			fn swap_rows_estimate(&self, plan: &SwapPlan) -> Estimate {
				plan.estimate()
			}

			fn swap_rows_run(
				&self,
				plan: &SwapPlan,
				mat: MatMut<'_, $ty, usize, usize>,
				trans: &[usize],
				par: Par<'_>,
				_: &mut MemStack,
			) {
				probe::note_run(Op::SwapRows);
				plan.check(&mat, trans, &par);
				#[cfg(feature = "trace-plans")]
				colmat_primitives::trace::note(
					colmat_primitives::trace::Primitive::SwapRows,
					plan,
				);
				run_swap(plan, mat, trans, par)
			}

			type LuLeafPlan = LuLeafPlan;

			/// colmat-rs's leaves: the SIMD leaf for `f32` and `f64` on a column-major panel,
			/// the scalar leaf otherwise; a row-major panel is staged into a column-major buffer
			/// of the plan's scratch.
			#[inline]
			fn lu_leaf_plan(&self, call: LuLeafCall, par: ParShape) -> LuLeafPlan {
				probe::note_plan(Op::LuLeaf);
				#[cfg(feature = "tuning")]
				{
					LuLeafPlan::with_kernel(
						call,
						par,
						native_ns_per_mac::<$ty>(),
						true,
						<$ty as lu::ColMajorLeaf>::HAS_SIMD,
						colmat_primitives::tuning::current().lu_leaf,
					)
				}
				#[cfg(not(feature = "tuning"))]
				{
					LuLeafPlan::new(call, par, native_ns_per_mac::<$ty>(), true)
				}
			}

			/// The staging buffer of a row-major panel.
			fn lu_leaf_scratch(&self, plan: &LuLeafPlan) -> ScratchReq {
				probe::note_scratch(Op::LuLeaf);
				lu_leaf_scratch::<$ty>(plan)
			}

			#[inline]
			fn lu_leaf_estimate(&self, plan: &LuLeafPlan) -> Estimate {
				plan.estimate()
			}

			fn lu_leaf_run(
				&self,
				plan: &LuLeafPlan,
				a: MatMut<'_, $ty, usize, usize>,
				start: usize,
				end: usize,
				trans: &mut [usize],
				par: Par<'_>,
				stack: &mut MemStack,
			) -> usize {
				probe::note_run(Op::LuLeaf);
				plan.check(&a, start, end, trans, &par);
				#[cfg(feature = "trace-plans")]
				colmat_primitives::trace::note(
					colmat_primitives::trace::Primitive::LuLeaf,
					plan,
				);
				#[cfg(feature = "tuning")]
				let col_major: fn(
					MatMut<'_, $ty, usize, usize, colmat_base::ContiguousFwd>,
					usize,
					usize,
					&mut [usize],
				) -> usize = if plan.kernel()
					== colmat_primitives::tuning::LuLeafKernel::Scalar
				{
					lu::scalar_col_major_leaf::<$ty>
				} else {
					<$ty as lu::ColMajorLeaf>::col_major_leaf
				};
				#[cfg(not(feature = "tuning"))]
				let col_major = <$ty as lu::ColMajorLeaf>::col_major_leaf;
				run_lu_leaf(
					plan,
					a,
					start,
					end,
					trans,
					stack,
					col_major,
				)
			}
		}

		impl Native for $ty {
			const ONE: Self = $one;
			#[cfg(all(target_arch = "x86_64", feature = "std"))]
			const DTYPE: private_gemm_x86::DType = private_gemm_x86::DType::$dtype;

			#[inline]
			fn nano(
				dst: MatMut<'_, $ty, usize, usize>,
				accum: Accum,
				lhs: MatRef<'_, $ty, usize, usize>,
				conj_lhs: Conj,
				rhs: MatRef<'_, $ty, usize, usize>,
				conj_rhs: Conj,
				alpha: &$ty,
			) {
				let (m, n) = dst.shape();
				// `nano-gemm` computes `dst ← a·dst + b·lhs·rhs`; `a = 0` for `Replace`, which
				// it does not read then (the reference tests start `dst` as NaN).
				let a: $ty = match accum {
					Accum::Replace => $zero,
					Accum::Add => $one,
				};
				// SAFETY: the views give `m x n`, `m x k` and `k x n` matrices of `$ty`, each valid
				// at every in-bounds index with its strides (view invariant), and `dst` is a
				// unique view, so it overlaps neither operand. `execute_*` reads and writes
				// exactly those elements (`nano-gemm` 0.2.2, `planless`).
				unsafe {
					nano_gemm::planless::$nano(
						m,
						n,
						lhs.ncols(),
						dst.as_ptr_mut(),
						dst.row_stride(),
						dst.col_stride(),
						lhs.as_ptr(),
						lhs.row_stride(),
						lhs.col_stride(),
						rhs.as_ptr(),
						rhs.row_stride(),
						rhs.col_stride(),
						a,
						*alpha,
						conj_lhs.is_conj(),
						conj_rhs.is_conj(),
					)
				}
			}
		}
	)*};
}

/// [`Backend::gemm_plan`] of a native type: the generic kernels under Miri, `nano-gemm` up to
/// `16^3` multiply-adds, the packed path of this host ([`packed_path`]) above, split over the
/// width the product pays for.
fn native_plan<T: Native>(call: GemmCall, par: ParShape) -> GemmPlan {
	let ns = native_ns_per_mac::<T>();
	#[cfg(feature = "tuning")]
	if let Some(forced) = colmat_primitives::tuning::current().gemm {
		return forced_gemm_plan::<T>(forced, call, par, ns);
	}
	if cfg!(miri) {
		return GemmPlan {
			path: GemmPath::Generic,
			tiles: TilePlan::split(call, par, generic_ns_per_mac::<T>()),
			scratch: ScratchReq::EMPTY,
		};
	}
	let macs = call.m.saturating_mul(call.n).saturating_mul(call.k);
	if macs <= NANO_GEMM_THRESHOLD {
		return GemmPlan {
			path: GemmPath::NanoGemm,
			tiles: TilePlan::single(call, par, ns),
			scratch: ScratchReq::EMPTY,
		};
	}
	// The host probe (#55) runs once per process. Its SME and cache probes call `sysctl` on
	// macOS, which allocates: run it here, in the plan (and so in the scratch query), so that
	// the product that follows allocates nothing even when it is the first of the process.
	// `t4a-gemm` reads the same cached answers. After the first call this is one atomic load.
	let _ = colmat_base::host::info();
	let path = packed_path();
	GemmPlan {
		path,
		tiles: TilePlan::split(call, par, ns),
		scratch: native_scratch::<T>(path, call, par),
	}
}

/// [`native_plan`] with a forced kernel override from `COLMAT_FORCE_KERNEL` (`tuning` feature).
#[cfg(feature = "tuning")]
fn forced_gemm_plan<T: Native>(
	forced: colmat_primitives::tuning::GemmKernel,
	call: GemmCall,
	par: ParShape,
	ns: f64,
) -> GemmPlan {
	use colmat_primitives::tuning::GemmKernel;
	match forced {
		GemmKernel::Generic => GemmPlan {
			path: GemmPath::Generic,
			tiles: TilePlan::split(call, par, generic_ns_per_mac::<T>()),
			scratch: ScratchReq::EMPTY,
		},
		GemmKernel::NanoGemm => {
			if cfg!(miri) {
				panic!("gemm:nano_gemm cannot run under Miri");
			}
			GemmPlan {
				path: GemmPath::NanoGemm,
				tiles: TilePlan::single(call, par, ns),
				scratch: ScratchReq::EMPTY,
			}
		},
		GemmKernel::T4aGemm => {
			if cfg!(miri) {
				panic!("gemm:t4a_gemm cannot run under Miri");
			}
			let _ = colmat_base::host::info();
			GemmPlan {
				path: GemmPath::T4aGemm,
				tiles: TilePlan::split(call, par, ns),
				scratch: native_scratch::<T>(GemmPath::T4aGemm, call, par),
			}
		},
		GemmKernel::X86Avx2 => {
			let host = colmat_base::host::info();
			assert!(
				cfg!(all(target_arch = "x86_64", feature = "std"))
					&& !cfg!(miri) && host.avx2_fma,
				"gemm:x86_avx2 is not supported on this host",
			);
			GemmPlan {
				path: GemmPath::X86Avx2,
				tiles: TilePlan::split(call, par, ns),
				scratch: native_scratch::<T>(GemmPath::X86Avx2, call, par),
			}
		},
		GemmKernel::X86Avx512 => {
			let host = colmat_base::host::info();
			assert!(
				cfg!(all(target_arch = "x86_64", feature = "std"))
					&& !cfg!(miri) && host.avx512f,
				"gemm:x86_avx512 is not supported on this host",
			);
			GemmPlan {
				path: GemmPath::X86Avx512,
				tiles: TilePlan::split(call, par, ns),
				scratch: native_scratch::<T>(GemmPath::X86Avx512, call, par),
			}
		},
	}
}

/// Serial nanoseconds per multiply-add of a native `T`, for the cost model.
#[inline]
fn native_ns_per_mac<T: Native>() -> f64 {
	colmat_base::utils::cost::rate::gemm_mac().of::<T>()
}

/// [`Backend::gemm_scratch`] of a native type on the packed path `path`: the packing memory of
/// one packed call, as `per_member`, for the whole `m x n x k` call. A participant runs its tiles
/// one after the other in its slot and every tile is at most `m x n`, so this holds the largest
/// tile's request
/// ([`split_product_scratch`](colmat_primitives::split::split_product_scratch)) whatever the team split.
///
/// It is an upper bound, monotone in `m`, `n` and `k` and independent of the team
/// ([`Backend::gemm_scratch`]): `t4a-gemm`'s [`gemm_scratch_bound`](gemm::gemm_scratch_bound), or
/// `t4a-private-gemm-x86`'s request, which does not depend on the shape of a non-empty product.
fn native_scratch<T: Native>(
	path: GemmPath,
	call: GemmCall,
	par: ParShape,
) -> ScratchReq {
	let GemmCall { m, n, k, .. } = call;
	match path {
		// the allocating entry on a team with a workspace (#79 stage 2, decision 3)
		#[cfg(all(target_arch = "x86_64", feature = "std"))]
		GemmPath::X86Avx2 | GemmPath::X86Avx512 if par.has_workspace() => {
			ScratchReq::EMPTY
		},
		#[cfg(all(target_arch = "x86_64", feature = "std"))]
		GemmPath::X86Avx2 | GemmPath::X86Avx512 => ScratchReq::per_member(x86_req(
			T::DTYPE,
			x86_instr(path).unwrap(),
			m,
			n,
			k,
		)),
		GemmPath::T4aGemm => {
			let req =
				gemm::gemm_scratch_bound::<T>(m, n, k, gemm::Parallelism::None);
			let scratch = ScratchReq::per_member(req);
			match par.workspace() {
				Some(ws) => scratch.with_workspace(
					WorkspaceScratch::per_member(ws.slot_for(req)),
				),
				None => scratch,
			}
		},
		_ => ScratchReq::EMPTY,
	}
}

/// [`Backend::gemm_run`] (with `Some(stack)`) and [`Backend::gemm_run_alloc`] (with `None`) of a native
/// type: as `plan` says, `nano-gemm`, the generic kernels, or one packed call per tile of the
/// team split.
#[allow(clippy::too_many_arguments)]
fn native_run<T: Native>(
	plan: &GemmPlan,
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
	plan.tiles.check(&dst, &lhs, &rhs, &par);
	#[cfg(feature = "trace-plans")]
	colmat_primitives::trace::note(
		colmat_primitives::trace::Primitive::Gemm,
		plan,
	);
	let alpha_ref = alpha;
	let alpha = *alpha;
	// the allocating entries split an empty stack: no tile takes a part of it
	let from_stack = stack.is_some();
	let mut empty = [];
	let stack = match stack {
		Some(stack) => stack,
		None => MemStack::new(&mut empty),
	};
	match plan.path {
		GemmPath::Generic => run_generic(
			&plan.tiles,
			dst,
			accum,
			lhs,
			conj_lhs,
			rhs,
			conj_rhs,
			alpha_ref,
			par,
		),
		GemmPath::NanoGemm => {
			T::nano(dst, accum, lhs, conj_lhs, rhs, conj_rhs, alpha_ref)
		},
		#[cfg(all(target_arch = "x86_64", feature = "std"))]
		GemmPath::X86Avx2 | GemmPath::X86Avx512 => {
			let instr = x86_instr(plan.path).unwrap();
			// on a team with a workspace the kernel finds its own memory (`native_scratch`)
			let from_stack = from_stack && !plan.tiles.par().has_workspace();
			// every tile's slot is the plan's bound, which holds the tile's own request:
			// carved from the plan's bound, never from the stack's capacity, so a larger
			// stack (a driver's remainder) cannot change the tiling or the bits (#98 review)
			let tile_req = |_, _| {
				if from_stack {
					plan.scratch.per_member
				} else {
					StackReq::EMPTY
				}
			};
			split_product(
				&plan.tiles,
				dst,
				lhs,
				rhs,
				par,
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
			)
		},
		GemmPath::T4aGemm => {
			// every tile's slot is the plan's bound, which holds the tile's own request: a
			// stack sized by `gemm_scratch` is the one the run splits (#83); carved from the
			// plan's bound, never from the stack's capacity, so a larger stack cannot change
			// the tiling or the bits (#98 review)
			let tile_req = |_, _| {
				if from_stack {
					plan.scratch.per_member
				} else {
					StackReq::EMPTY
				}
			};
			split_product(
				&plan.tiles,
				dst,
				lhs,
				rhs,
				par,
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
		},
		// a native plan is made by `native_plan` only, which names `t4a-private-gemm-x86` on
		// x86-64 with `std` only
		#[cfg(not(all(target_arch = "x86_64", feature = "std")))]
		GemmPath::X86Avx2 | GemmPath::X86Avx512 => {
			unreachable!("{:?} is not a native path on this target", plan.path)
		},
	}
}

/// [`Backend::gemmt_plan`] of a native type: `t4a-private-gemm-x86` into the triangle on
/// x86-64 with AVX2 and FMA or AVX-512F (the packed path of the product, [`packed_path`]),
/// the recursion of `colmat-primitives` over this backend's product elsewhere and under Miri.
fn native_gemmt_plan<T: Native>(call: GemmtCall, par: ParShape) -> GemmtPlan {
	let recursive =
		RecursivePlan::new::<T>(call, par, native_ns_per_mac::<T>());
	#[cfg(feature = "tuning")]
	if let Some(forced) = colmat_primitives::tuning::current().gemmt {
		return forced_gemmt_plan::<T>(forced, call, par, recursive);
	}
	#[allow(unused_mut)]
	let mut plan = GemmtPlan {
		path: GemmtPath::Recursive,
		recursive,
		parts: 1,
	};
	#[cfg(all(target_arch = "x86_64", feature = "std"))]
	if !cfg!(miri) {
		let path = match packed_path() {
			GemmPath::X86Avx512 => Some(GemmtPath::X86Avx512),
			GemmPath::X86Avx2 => Some(GemmtPath::X86Avx2),
			_ => None,
		};
		if let Some(path) = path {
			let (m, n) = x86_gemmt_dims(call);
			plan.path = path;
			plan.parts = x86_gemmt_parts::<T>(par, m, n, call.k);
		}
	}
	plan
}

/// [`native_gemmt_plan`] with a forced kernel override from `COLMAT_FORCE_KERNEL`
/// (`tuning` feature).
#[cfg(feature = "tuning")]
fn forced_gemmt_plan<T: Native>(
	forced: colmat_primitives::tuning::GemmtKernel,
	call: GemmtCall,
	par: ParShape,
	recursive: RecursivePlan,
) -> GemmtPlan {
	use colmat_primitives::tuning::GemmtKernel;
	match forced {
		GemmtKernel::Recursive => GemmtPlan {
			path: GemmtPath::Recursive,
			recursive,
			parts: 1,
		},
		GemmtKernel::X86Avx2 | GemmtKernel::X86Avx512 => {
			#[cfg(all(target_arch = "x86_64", feature = "std"))]
			{
				let host = colmat_base::host::info();
				let (path, supported) = match forced {
					GemmtKernel::X86Avx2 => {
						(GemmtPath::X86Avx2, !cfg!(miri) && host.avx2_fma)
					},
					GemmtKernel::X86Avx512 => {
						(GemmtPath::X86Avx512, !cfg!(miri) && host.avx512f)
					},
					GemmtKernel::Recursive => unreachable!(),
				};
				assert!(
					supported,
					"gemmt:{} is not supported on this host",
					forced.as_str(),
				);
				let (m, n) = x86_gemmt_dims(call);
				GemmtPlan {
					path,
					recursive,
					parts: x86_gemmt_parts::<T>(par, m, n, call.k),
				}
			}
			#[cfg(not(all(target_arch = "x86_64", feature = "std")))]
			{
				let _ = (call, par, recursive);
				panic!(
					"gemmt:{} is not supported on this target",
					forced.as_str(),
				);
			}
		},
	}
}

/// The rows and columns the x86-64 kernel computes into: `dst` without its first row for a
/// strict triangle, so that the kernel's lower triangle (`i >= j`) is the strict one.
#[cfg(all(target_arch = "x86_64", feature = "std"))]
fn x86_gemmt_dims(call: GemmtCall) -> (usize, usize) {
	let rows = if call.strict {
		call.n.saturating_sub(1)
	} else {
		call.n
	};
	(rows, call.n)
}

/// The column ranges of equal area an `m x n` lower part of depth `k` is cut into on `par`:
/// colmat-rs's `kernel_width` (the widest width at which two sections pay, from the shape),
/// capped by `lower_area_parts(m, n, 8)` so that every part has a strip of its own; 1 when no
/// width pays.
#[cfg(all(target_arch = "x86_64", feature = "std"))]
fn x86_gemmt_parts<T: Native>(
	par: ParShape,
	m: usize,
	n: usize,
	k: usize,
) -> usize {
	use colmat_base::utils::cost::{pays_at, serial_time};
	let degree = par.degree();
	let estimate = serial_time(
		m.saturating_mul(n).saturating_mul(k) / 2,
		native_ns_per_mac::<T>(),
	);
	if degree < 2 || !pays_at(estimate, 2, par.min_dispatch_cost()) {
		return 1;
	}
	let width = (2..=degree)
		.rev()
		.find(|&w| {
			par.pays(estimate, 2, core::num::NonZeroUsize::new(w).unwrap())
		})
		.unwrap_or(1);
	if width == 1 {
		return 1;
	}
	colmat_base::utils::partition::lower_area_parts(m, n, 8).min(width)
}

/// The bytes of one part's packing memory under an x86-64 `plan` (every part fits), with the
/// rows and columns of the lower part; 0 for an empty product.
#[cfg(all(target_arch = "x86_64", feature = "std"))]
fn x86_gemmt_part_bytes<T: Native>(plan: &GemmtPlan) -> usize {
	use colmat_base::utils::partition::lower_area_split;
	let instr = x86_instr(match plan.path {
		GemmtPath::X86Avx512 => GemmPath::X86Avx512,
		_ => GemmPath::X86Avx2,
	})
	.unwrap();
	let call = plan.call();
	let (m, n) = x86_gemmt_dims(call);
	if m == 0 || n == 0 || call.k == 0 {
		return 0;
	}
	if plan.parts <= 1 {
		return x86_req(T::DTYPE, instr, m, n, call.k).size_bytes();
	}
	(0..plan.parts)
		.map(|i| {
			let c0 = lower_area_split(m, n, i, plan.parts, 8);
			let c1 = lower_area_split(m, n, i + 1, plan.parts, 8);
			if c0 == c1 || c0 >= m {
				0
			} else {
				x86_req(T::DTYPE, instr, m - c0, c1 - c0, call.k).size_bytes()
			}
		})
		.max()
		.unwrap_or(0)
}

/// [`Backend::gemmt_scratch`] of a native type.
fn native_gemmt_scratch<T: Native>(plan: &GemmtPlan) -> ScratchReq
where
	NativeBackend: Backend<T>,
{
	match plan.path {
		GemmtPath::Recursive => {
			recursive_scratch::<T, _>(&NativeBackend, &plan.recursive)
		},
		// The allocating entry on a team with a workspace (#79 stage 2, decision 3). The bound
		// stays that of the recursion, which a smaller call may take.
		#[cfg(all(target_arch = "x86_64", feature = "std"))]
		GemmtPath::X86Avx2 | GemmtPath::X86Avx512
			if plan.par().has_workspace() =>
		{
			recursive_scratch::<T, _>(&NativeBackend, &plan.recursive)
		},
		#[cfg(all(target_arch = "x86_64", feature = "std"))]
		GemmtPath::X86Avx2 | GemmtPath::X86Avx512 => ScratchReq::per_member(
			StackReq::new::<u8>(x86_gemmt_part_bytes::<T>(plan)),
		),
		#[cfg(not(all(target_arch = "x86_64", feature = "std")))]
		GemmtPath::X86Avx2 | GemmtPath::X86Avx512 => {
			unreachable!("{:?} is not a native path on this target", plan.path)
		},
	}
}

/// [`Backend::gemmt_run`] (with `Some(stack)`) and [`Backend::gemmt_run_alloc`] (with `None`)
/// of a native type.
#[allow(clippy::too_many_arguments)]
fn native_gemmt_run<T: Native>(
	plan: &GemmtPlan,
	dst: MatMut<'_, T, usize, usize>,
	accum: Accum,
	lhs: MatRef<'_, T, usize, usize>,
	conj_lhs: Conj,
	rhs: MatRef<'_, T, usize, usize>,
	conj_rhs: Conj,
	alpha: &T,
	par: Par<'_>,
	stack: Option<&mut MemStack>,
	prechecked: bool,
) where
	NativeBackend: Backend<T>,
{
	colmat_primitives::gemmt::check_call(
		plan.call(),
		plan.par(),
		&dst,
		&lhs,
		&rhs,
		&par,
	);
	#[cfg(feature = "trace-plans")]
	colmat_primitives::trace::note(
		colmat_primitives::trace::Primitive::Gemmt,
		plan,
	);
	match plan.path {
		// the caller checked the stack against the plan's bound (#83)
		GemmtPath::Recursive if prechecked => run_recursive_prechecked(
			&NativeBackend,
			&plan.recursive,
			dst,
			accum,
			lhs,
			conj_lhs,
			rhs,
			conj_rhs,
			alpha,
			par,
			stack,
		),
		GemmtPath::Recursive => run_recursive(
			&NativeBackend,
			&plan.recursive,
			dst,
			accum,
			lhs,
			conj_lhs,
			rhs,
			conj_rhs,
			alpha,
			par,
			stack,
		),
		#[cfg(all(target_arch = "x86_64", feature = "std"))]
		GemmtPath::X86Avx2 | GemmtPath::X86Avx512 => {
			let call = plan.call();
			if call.n == 0 || call.k == 0 {
				// the driver never passes these; the recursion handles them
				return run_recursive(
					&NativeBackend,
					&plan.recursive,
					dst,
					accum,
					lhs,
					conj_lhs,
					rhs,
					conj_rhs,
					alpha,
					par,
					stack,
				);
			}
			// on a team with a workspace the kernel finds its own memory; the stack is still
			// the plan's, checked before `dst` is written
			let stack = if plan.par().has_workspace() {
				if let Some(stack) = stack {
					let req = native_gemmt_scratch::<T>(plan);
					equator::assert!(
						stack
							.can_hold(req.caller_backed(plan.estimate().width))
					);
				}
				None
			} else {
				stack
			};
			x86_gemmt_run(
				plan, dst, accum, lhs, conj_lhs, rhs, conj_rhs, alpha, par,
				stack,
			)
		},
		#[cfg(not(all(target_arch = "x86_64", feature = "std")))]
		GemmtPath::X86Avx2 | GemmtPath::X86Avx512 => {
			unreachable!("{:?} is not a native path on this target", plan.path)
		},
	}
}

/// A pointer shared by the parts of a team section, each of which reaches a disjoint range
/// through it.
#[cfg(all(target_arch = "x86_64", feature = "std", feature = "threadteam"))]
#[derive(Clone, Copy)]
struct SharedPtr<T>(*mut T);

// SAFETY: the parts of a section that share it reach disjoint elements through it (see its
// uses), and the pointee outlives the section.
#[cfg(all(target_arch = "x86_64", feature = "std", feature = "threadteam"))]
unsafe impl<T> Send for SharedPtr<T> {}
// SAFETY: as for `Send`.
#[cfg(all(target_arch = "x86_64", feature = "std", feature = "threadteam"))]
unsafe impl<T> Sync for SharedPtr<T> {}

#[cfg(all(target_arch = "x86_64", feature = "std", feature = "threadteam"))]
impl<T> SharedPtr<T> {
	#[inline]
	fn get(self) -> *mut T {
		self.0
	}
}

/// The x86-64 kernel into the lower triangle, as `plan` says: one call on one thread, or, on
/// a team, one sequential call per column range of equal area, each on its trapezoid (rows
/// `c0..m`, columns `c0..c1`), as colmat-rs does (OpenBLAS `syrk_thread`; §12 row 30). With
/// `Some(stack)` each part takes its packing memory from its own part of `stack`.
///
/// Ported from colmat-rs `faer/src/linalg/matmul/triangular.rs` at `45a5be2`, the x86-64 branch
/// of `mat_x_mat_into_lower_impl_unchecked` (lines 653-860; MIT, faer's notice in
/// `LICENSE-faer`). Changed in this trial (#66): the width and the parts are the plan's, made
/// from the `ParShape`; the packing memory may come from the caller's stack; the kernel's own
/// team parallelism (`gemm_with` on a fork), which colmat-rs took only when the area split was
/// switched off for a probe, is not ported.
#[cfg(all(target_arch = "x86_64", feature = "std"))]
#[allow(clippy::too_many_arguments)]
fn x86_gemmt_run<T: Native>(
	plan: &GemmtPlan,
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
	let instr = x86_instr(match plan.path {
		GemmtPath::X86Avx512 => GemmPath::X86Avx512,
		_ => GemmPath::X86Avx2,
	})
	.unwrap();
	let call = plan.call();
	let (dst, lhs) = if call.strict {
		let rows = call.n - 1;
		(dst.subrows_mut(1, rows), lhs.subrows(1, rows))
	} else {
		(dst, lhs)
	};
	let m = dst.nrows();
	if m == 0 {
		return;
	}
	// one `per_member` slot per part: the parts run at once, part `i` on participant `i`
	let req = ScratchReq::per_member(StackReq::new::<u8>(
		x86_gemmt_part_bytes::<T>(plan),
	));
	let slots = stack.map(|stack| {
		colmat_base::workspace::CallerBacked::split(
			stack,
			&req,
			plan.parts.max(1),
		)
	});
	if plan.parts <= 1 {
		let _ = par;
		return x86_tile(
			instr,
			true,
			dst,
			accum,
			lhs,
			conj_lhs,
			rhs,
			conj_rhs,
			alpha,
			slots.map(|slots| MemStack::new(slots.members)),
		);
	}
	#[cfg(feature = "threadteam")]
	{
		use colmat_base::utils::partition::lower_area_split;
		let Par::Team(team) = par else {
			unreachable!("a plan of several parts is made for a team")
		};
		let (n, k) = (dst.ncols(), call.k);
		let parts = plan.parts;
		let (buf, bytes) = match slots {
			Some(slots) => (
				Some(SharedPtr(slots.members.as_mut_ptr())),
				slots.slot_bytes,
			),
			None => (None, 0),
		};
		let (drs, dcs) = (dst.row_stride(), dst.col_stride());
		let (lrs, lcs) = (lhs.row_stride(), lhs.col_stride());
		let (rrs, rcs) = (rhs.row_stride(), rhs.col_stride());
		let dptr = SharedPtr(dst.as_ptr_mut());
		let lptr = SharedPtr(lhs.as_ptr() as *mut T);
		let rptr = SharedPtr(rhs.as_ptr() as *mut T);
		colmat_base::utils::team::run(team, parts, &|i, parts| {
			let c0 = lower_area_split(m, n, i, parts, 8);
			let c1 = lower_area_split(m, n, i + 1, parts, 8);
			if c0 == c1 || c0 >= m {
				return;
			}
			// SAFETY: `c0 < m` and `c0 < c1 <= n`, so the trapezoid (rows `c0..m`, columns
			// `c0..c1` of `dst`, rows `c0..m` of `lhs`, columns `c0..c1` of `rhs`) lies inside
			// the views, whose elements are valid at every in-bounds index with their strides.
			// The parts are disjoint column ranges of `dst` (`lower_area_split` is
			// nondecreasing), `dst` was borrowed mutably for the section, and `lhs` and `rhs`
			// are only read. Each part's packing memory is its own `per_member` slot, `bytes`
			// of the slots taken from `stack` for the section (`CallerBacked::split` at
			// `parts`, so `i < parts` slots fit).
			unsafe {
				let dst = MatMut::<T, usize, usize>::from_raw_parts_mut(
					dptr.get().wrapping_offset(c0 as isize * (drs + dcs)),
					m - c0,
					c1 - c0,
					drs,
					dcs,
				);
				let lhs = MatRef::<T, usize, usize>::from_raw_parts(
					lptr.get().wrapping_offset(c0 as isize * lrs),
					m - c0,
					k,
					lrs,
					lcs,
				);
				let rhs = MatRef::<T, usize, usize>::from_raw_parts(
					rptr.get().wrapping_offset(c0 as isize * rcs),
					k,
					c1 - c0,
					rrs,
					rcs,
				);
				let stack = buf.map(|buf| {
					MemStack::new(core::slice::from_raw_parts_mut(
						buf.get().add(i * bytes),
						bytes,
					))
				});
				x86_tile(
					instr, true, dst, accum, lhs, conj_lhs, rhs, conj_rhs,
					alpha, stack,
				)
			}
		});
	}
	#[cfg(not(feature = "threadteam"))]
	unreachable!("a plan of several parts is made for a team")
}

/// One `t4a-gemm` call on one thread: `gemm_with_stack` with `Some(stack)`, `gemm` (its
/// thread-locals) with `None`.
#[allow(clippy::too_many_arguments)]
fn t4a_tile<T: Native>(
	dst: MatMut<'_, T, usize, usize>,
	accum: Accum,
	lhs: MatRef<'_, T, usize, usize>,
	conj_lhs: Conj,
	rhs: MatRef<'_, T, usize, usize>,
	conj_rhs: Conj,
	alpha: T,
	stack: Option<&mut MemStack>,
) {
	let (m, n) = dst.shape();
	let k = lhs.ncols();
	let (dst_ptr, dst_cs, dst_rs) =
		(dst.as_ptr_mut(), dst.col_stride(), dst.row_stride());
	let (lhs_ptr, lhs_cs, lhs_rs) =
		(lhs.as_ptr(), lhs.col_stride(), lhs.row_stride());
	let (rhs_ptr, rhs_cs, rhs_rs) =
		(rhs.as_ptr(), rhs.col_stride(), rhs.row_stride());
	let read_dst = accum == Accum::Add;
	let (conj_lhs, conj_rhs) = (conj_lhs.is_conj(), conj_rhs.is_conj());
	// SAFETY: the views give `m x n`, `m x k` and `k x n` matrices of `T`, each valid at every
	// in-bounds index with its strides (view invariant), and `dst` is a unique view, so it
	// overlaps neither operand. `t4a-gemm` dispatches on `T`, one of the four types it
	// implements; it takes the column stride before the row stride, computes
	// `dst ← a·dst + b·lhs·rhs` and does not read `dst` when `read_dst` is false; no
	// parallelism of its own. `gemm_with_stack` takes its packing memory from `stack` (and
	// panics, before writing `dst`, if that is short).
	unsafe {
		match stack {
			Some(stack) => gemm::gemm_with_stack(
				m,
				n,
				k,
				dst_ptr,
				dst_cs,
				dst_rs,
				read_dst,
				lhs_ptr,
				lhs_cs,
				lhs_rs,
				rhs_ptr,
				rhs_cs,
				rhs_rs,
				T::ONE,
				alpha,
				false,
				conj_lhs,
				conj_rhs,
				gemm::Parallelism::None,
				stack,
			),
			None => gemm::gemm(
				m,
				n,
				k,
				dst_ptr,
				dst_cs,
				dst_rs,
				read_dst,
				lhs_ptr,
				lhs_cs,
				lhs_rs,
				rhs_ptr,
				rhs_cs,
				rhs_rs,
				T::ONE,
				alpha,
				false,
				conj_lhs,
				conj_rhs,
				gemm::Parallelism::None,
			),
		}
	}
}

/// One `t4a-private-gemm-x86` call on one thread: `gemm_with_stack` with `Some(stack)`,
/// `gemm` (its thread-locals) with `None`; into the lower triangle of `dst` (`i >= j`) only
/// when `lower`.
#[cfg(all(target_arch = "x86_64", feature = "std"))]
#[allow(clippy::too_many_arguments)]
fn x86_tile<T: Native>(
	instr: private_gemm_x86::InstrSet,
	lower: bool,
	dst: MatMut<'_, T, usize, usize>,
	accum: Accum,
	lhs: MatRef<'_, T, usize, usize>,
	conj_lhs: Conj,
	rhs: MatRef<'_, T, usize, usize>,
	conj_rhs: Conj,
	alpha: &T,
	stack: Option<&mut MemStack>,
) {
	use private_gemm_x86::{
		Accum as XAccum, DstKind, IType, gemm, gemm_stack_bytes,
		gemm_with_stack,
	};
	let (m, n) = dst.shape();
	let k = lhs.ncols();
	let accum = match accum {
		Accum::Replace => XAccum::Replace,
		Accum::Add => XAccum::Add,
	};
	let (dst_ptr, dst_rs, dst_cs) = (
		dst.as_ptr_mut() as *mut (),
		dst.row_stride(),
		dst.col_stride(),
	);
	let (lhs_ptr, lhs_rs, lhs_cs) = (
		lhs.as_ptr() as *const (),
		lhs.row_stride(),
		lhs.col_stride(),
	);
	let (rhs_ptr, rhs_rs, rhs_cs) = (
		rhs.as_ptr() as *const (),
		rhs.row_stride(),
		rhs.col_stride(),
	);
	let (conj_lhs, conj_rhs) = (conj_lhs.is_conj(), conj_rhs.is_conj());
	let alpha = alpha as *const T as *const ();
	// the lower triangle `i >= j` of `dst` only, or all of it
	let kind = if lower { DstKind::Lower } else { DstKind::Full };
	// SAFETY: the views give `m x n`, `m x k` and `k x n` matrices of `T`, valid at every
	// in-bounds index with their strides (view invariant; strides are in elements, as the
	// kernel takes them); `dst` is a unique view, so it overlaps neither operand; the index and
	// diagonal pointers are core::ptr::null(), which selects the product without them; with
	// `DstKind::Lower` the kernel reads and writes the entries `i >= j` of `dst` only, which
	// lie inside it whatever its shape (colmat-rs passes rectangular parts the same way);
	// `instr` was detected on this host; `alpha` points to a `T`, the type `T::DTYPE` names; one thread.
	// `gemm_with_stack` takes `gemm_stack_bytes` bytes of `stack`, which already count the
	// bytes it skips to align its pages (so any start will do).
	unsafe {
		match stack {
			Some(stack) => {
				let bytes = gemm_stack_bytes(T::DTYPE, instr, m, n, k);
				let (stack, _) = stack.make_aligned_uninit::<u8>(bytes, 1);
				gemm_with_stack(
					T::DTYPE,
					IType::U64,
					instr,
					m,
					n,
					k,
					dst_ptr,
					dst_rs,
					dst_cs,
					core::ptr::null(),
					core::ptr::null(),
					kind,
					accum,
					lhs_ptr,
					lhs_rs,
					lhs_cs,
					conj_lhs,
					core::ptr::null(),
					0,
					rhs_ptr,
					rhs_rs,
					rhs_cs,
					conj_rhs,
					alpha,
					stack,
				)
			},
			None => gemm(
				T::DTYPE,
				IType::U64,
				instr,
				m,
				n,
				k,
				dst_ptr,
				dst_rs,
				dst_cs,
				core::ptr::null(),
				core::ptr::null(),
				kind,
				accum,
				lhs_ptr,
				lhs_rs,
				lhs_cs,
				conj_lhs,
				core::ptr::null(),
				0,
				rhs_ptr,
				rhs_rs,
				rhs_cs,
				conj_rhs,
				alpha,
				1,
			),
		}
	}
}

/// A native type: its `nano-gemm` call and the constants its packed kernels take.
pub(crate) trait Native: ComplexField + Copy + 'static {
	/// The factor `1` of `dst ← 1·dst + α·lhs·rhs`.
	const ONE: Self;
	/// The type's tag for `t4a-private-gemm-x86`.
	#[cfg(all(target_arch = "x86_64", feature = "std"))]
	const DTYPE: private_gemm_x86::DType;

	#[allow(clippy::too_many_arguments)]
	fn nano(
		dst: MatMut<'_, Self, usize, usize>,
		accum: Accum,
		lhs: MatRef<'_, Self, usize, usize>,
		conj_lhs: Conj,
		rhs: MatRef<'_, Self, usize, usize>,
		conj_rhs: Conj,
		alpha: &Self,
	);
}

native! {
	f64 => execute_f64, F64, 0.0, 1.0;
	f32 => execute_f32, F32, 0.0, 1.0;
	c64 => execute_c64, C64, c64::new(0.0, 0.0), c64::new(1.0, 0.0);
	c32 => execute_c32, C32, c32::new(0.0, 0.0), c32::new(1.0, 0.0);
}
