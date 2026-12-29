//! The workspace contract (#20): once the destination, the team and the scratch are supplied,
//! the call allocates nothing, on any thread (design document §11, "Workspace checks").
//!
//! A counting global allocator counts the allocations of the participating threads: the test's
//! own thread and the members of the team, which are marked once the team is formed. (Counting
//! every thread of the process is not reliable: the test harness's own thread allocates at
//! times.) Each check builds its inputs and its team first, then counts across the call only, at
//! first use and on repeated calls of growing shape.

use colmat_core::layout::copy_across_layouts;
use colmat_core::linalg::gemmt::{Triangle, gemmt_scratch, gemmt_with_scratch};
use colmat_core::linalg::matmul::{matmul_scratch, matmul_with_scratch};
use colmat_core::linalg::trsm::{Triangular, trsm_scratch, trsm_with_scratch};
use colmat_core::perm::{
	Perm, permute_cols_in_place, permute_rows_in_place,
	permute_rows_in_place_scratch,
};
use colmat_core::utils::thread::for_each;
use colmat_core::workspace::{MemBuffer, MemStack, StackReq, temp_mat_scratch};
use colmat_core::{Accum, Conj, Mat, Par, c64};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

struct Counting;

static COUNTING: AtomicBool = AtomicBool::new(false);
static ALLOCS: AtomicUsize = AtomicUsize::new(0);

std::thread_local! {
	/// Whether this thread takes part in the counted calls. Const-initialised and without drop
	/// glue, so reading it from the allocator neither allocates nor fails during thread exit.
	static PARTICIPANT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn counts_here() -> bool {
	COUNTING.load(Ordering::Relaxed)
		&& PARTICIPANT.try_with(|p| p.get()).unwrap_or(false)
}

// SAFETY: every method forwards to `System` with the caller's arguments unchanged; the counter
// is a side effect that touches no memory the allocator hands out.
unsafe impl GlobalAlloc for Counting {
	unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
		if counts_here() {
			ALLOCS.fetch_add(1, Ordering::Relaxed);
		}
		// SAFETY: forwarded under the caller's contract.
		unsafe { System.alloc(layout) }
	}

	unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
		// SAFETY: forwarded under the caller's contract.
		unsafe { System.dealloc(ptr, layout) }
	}

	unsafe fn realloc(
		&self,
		ptr: *mut u8,
		layout: Layout,
		new_size: usize,
	) -> *mut u8 {
		if counts_here() {
			ALLOCS.fetch_add(1, Ordering::Relaxed);
		}
		// SAFETY: forwarded under the caller's contract.
		unsafe { System.realloc(ptr, layout, new_size) }
	}
}

#[global_allocator]
static GLOBAL: Counting = Counting;

/// The allocations, on every thread, while `f` runs.
fn allocations(f: impl FnOnce()) -> usize {
	ALLOCS.store(0, Ordering::Relaxed);
	COUNTING.store(true, Ordering::SeqCst);
	f();
	COUNTING.store(false, Ordering::SeqCst);
	ALLOCS.load(Ordering::Relaxed)
}

fn perm(n: usize) -> Perm<usize> {
	let fwd: Vec<usize> = (0..n).rev().collect();
	let inv = fwd.clone();
	Perm::new_checked(fwd.into_boxed_slice(), inv.into_boxed_slice(), n)
}

fn check(mut par: Par<'_>) {
	let degree = par.degree();
	// shapes in growing order: first use, then larger ones on the same buffer
	let shapes = [(17usize, 9usize), (64, 64), (130, 70), (130, 70)];
	let (mmax, nmax) = (130, 70);
	let req = StackReq::any_of(&[
		permute_rows_in_place_scratch::<usize, f64>(mmax, nmax),
		temp_mat_scratch::<f64>(mmax, nmax),
	]);
	let mut buf = MemBuffer::new(req);
	for (m, n) in shapes {
		let src = Mat::from_fn(m, n, |i, j| (i * 1000 + j) as f64);
		let mut dst = Mat::<f64>::zeros(n, m);
		let mut a = src.clone();
		let (pm, pn) = (perm(m), perm(n));

		let k = allocations(|| {
			copy_across_layouts(
				dst.as_mut().transpose_mut(),
				src.as_ref(),
				par.reborrow(),
			)
		});
		assert_eq!(k, 0, "copy {m}x{n} on {degree}");
		assert!(dst.transpose() == src.as_ref());

		let k = allocations(|| {
			let chunks = a.as_mut().par_col_chunks_mut(8);
			for_each(par.reborrow(), degree, chunks, |mut c| {
				for j in 0..c.ncols() {
					for i in 0..c.nrows() {
						c[(i, j)] *= 2.0;
					}
				}
			})
		});
		assert_eq!(k, 0, "chunks {m}x{n} on {degree}");

		let k = allocations(|| {
			permute_rows_in_place(
				a.as_mut(),
				pm.as_ref(),
				MemStack::new(&mut buf),
			);
			permute_cols_in_place(
				a.as_mut(),
				pn.as_ref(),
				MemStack::new(&mut buf),
			);
		});
		assert_eq!(k, 0, "permutations {m}x{n}");
		assert!(a[(0, 0)] == 2.0 * src[(m - 1, n - 1)]);
	}
	check_matmul::<f64>(par.reborrow(), |i| i as f64);
	check_matmul::<f32>(par.reborrow(), |i| i as f32);
	check_matmul::<c64>(par, |i| c64::new(i as f64, 1.0 - i as f64));
}

/// The paths of the matrix product (#23) that allocate nothing from the first call: the
/// driver's matrix-vector (both layouts) and rank-one kernels, and `nano-gemm` for small
/// products. The operands are laid out so that each shape takes the path it names.
fn check_matmul<T: colmat_core::DefaultBackend + Copy>(
	mut par: Par<'_>,
	v: impl Fn(usize) -> T,
) {
	let degree = par.degree();
	// (m, n, k, lhs row-major): `nano-gemm`; column-major matrix-vector; row-major
	// matrix-vector (a row `dst` times a column-major `rhs`); rank one; and the column-major
	// matrix-vector product whose depth a team splits, with its partial sums in the scratch
	// (#28; larger than 8 MiB for every scalar here, not run under Miri)
	let shapes = [
		(17usize, 9usize, 13usize, false),
		(300, 1, 200, false),
		(300, 1, 200, true),
		(1, 300, 200, false),
		(300, 200, 1, false),
		(2100, 1, 1024, false),
	];
	for (m, n, k, lhs_row_major) in shapes {
		if cfg!(miri) && m * k > 1 << 20 {
			continue;
		}
		let a = Mat::from_fn(m, k, |i, j| v(i + 3 * j));
		let at = Mat::from_fn(k, m, |j, i| v(i + 3 * j));
		let b = Mat::from_fn(k, n, |i, j| v(2 * i + j));
		// a `1 x n` destination is the transpose of an `n x 1` column, so it is contiguous
		let mut c = Mat::from_fn(m, n, |i, j| v(i + j));
		let mut ct = Mat::from_fn(n, m, |j, i| v(i + j));
		let mut buf = MemBuffer::new(
			matmul_scratch::<T>(m, n, k, par.shape())
				.caller_backed(par.degree()),
		);
		for accum in [Accum::Replace, Accum::Add] {
			let lhs = if lhs_row_major {
				at.as_ref().transpose()
			} else {
				a.as_ref()
			};
			let lhs = if m == 1 { at.as_ref().transpose() } else { lhs };
			let dst = if m == 1 {
				ct.as_mut().transpose_mut()
			} else {
				c.as_mut()
			};
			let n_alloc = allocations(|| {
				matmul_with_scratch(
					dst,
					accum,
					lhs,
					Conj::No,
					b.as_ref(),
					Conj::Yes,
					v(2),
					par.reborrow(),
					MemStack::new(&mut buf),
				)
			});
			assert_eq!(
				n_alloc,
				0,
				"matmul {} {m}x{n}x{k} {accum:?} on {degree}",
				core::any::type_name::<T>()
			);
		}
	}
}

/// The packed native products, `t4a-gemm` (and `t4a-private-gemm-x86` on x86-64). They take
/// their packing memory from the stack (#34), so nothing is allocated, from a thread's first
/// call on (`first_call`) or after one warm-up of the shape on every participant.
fn check_native_matmul(mut par: Par<'_>, first_call: bool) {
	let degree = par.degree();
	// below L2 for the pack on every host this runs on (a 130 x 90 lhs block is 94 KB), and
	// above it (a 700 x 500 lhs is 2.8 MB, with a pack that `t4a-gemm` used to allocate on
	// every call)
	let shapes = [(130usize, 70usize, 90usize), (64, 200, 64), (700, 600, 500)];
	for (m, n, k) in shapes {
		let a = Mat::from_fn(m, k, |i, j| (i + 3 * j) as f64);
		let b = Mat::from_fn(k, n, |i, j| (2 * i + j) as f64);
		let mut c = Mat::<f64>::zeros(m, n);
		let mut buf = MemBuffer::new(
			matmul_scratch::<f64>(m, n, k, par.shape())
				.caller_backed(par.degree()),
		);
		let mut run = |par: Par<'_>| {
			matmul_with_scratch(
				c.as_mut(),
				Accum::Replace,
				a.as_ref(),
				Conj::No,
				b.as_ref(),
				Conj::No,
				2.0,
				par,
				MemStack::new(&mut buf),
			)
		};
		if !first_call {
			run(par.reborrow());
		}
		let n_alloc = allocations(|| run(par.reborrow()));
		assert_eq!(
			n_alloc, 0,
			"native matmul f64 {m}x{n}x{k} on {degree}, first call: {first_call}"
		);
	}
}

/// The triangular-output product on the native backend (#66): its recursion over the packed
/// products on aarch64, and `t4a-private-gemm-x86` into the triangle, cut by area on a team, on
/// x86-64. Every product of the recursion, and every part of the area split, takes its packing
/// memory from the stack, so nothing is allocated from a thread's first call on.
fn check_native_gemmt(mut par: Par<'_>) {
	let degree = par.degree();
	// a triangle computed whole, one the recursion halves a few times, and one large enough for
	// a team to pay
	let shapes = [(9usize, 13usize), (70, 33), (400, 300)];
	for (n, k) in shapes {
		let a = Mat::from_fn(n, k, |i, j| (i + 3 * j) as f64);
		let mut c = Mat::<f64>::zeros(n, n);
		for triangle in [Triangle::Lower, Triangle::StrictUpper] {
			let mut buf = MemBuffer::new(
				gemmt_scratch::<f64>(n, k, triangle.is_strict(), par.shape())
					.caller_backed(par.degree()),
			);
			let n_alloc = allocations(|| {
				gemmt_with_scratch(
					c.as_mut(),
					triangle,
					Accum::Add,
					a.as_ref(),
					Conj::No,
					a.as_ref().transpose(),
					Conj::No,
					2.0,
					par.reborrow(),
					MemStack::new(&mut buf),
				)
			});
			assert_eq!(
				n_alloc, 0,
				"native gemmt f64 {n}x{n}x{k} {triangle:?} on {degree}"
			);
		}
	}
}

fn check_native_trsm(mut par: Par<'_>) {
	let degree = par.degree();
	// a solve the recursion cuts, one whose columns are 4 KiB apart (staged), one with many
	// right-hand sides (the column split) and one of an order above 128
	let shapes = [
		(40usize, 30usize, 40usize),
		(40, 30, 512),
		(100, 600, 100),
		(300, 80, 300),
	];
	for (n, k, ld) in shapes {
		let a = Mat::from_fn(n, n, |i, j| {
			if i == j {
				2.0
			} else {
				(i + 3 * j) as f64 / (4 * n * n) as f64
			}
		});
		let mut b = Mat::from_fn(ld, k, |i, j| (i + 2 * j) as f64);
		for triangular in [Triangular::Lower, Triangular::UnitUpper] {
			let mut buf = MemBuffer::new(
				trsm_scratch::<f64>(
					triangular,
					n,
					k,
					(1, ld as isize),
					par.shape(),
				)
				.caller_backed(par.degree()),
			);
			let n_alloc = allocations(|| {
				trsm_with_scratch(
					a.as_ref(),
					triangular,
					Conj::No,
					b.as_mut().subrows_mut(0, n),
					par.reborrow(),
					MemStack::new(&mut buf),
				)
			});
			assert_eq!(
				n_alloc, 0,
				"native trsm f64 {n}x{k} (ld {ld}) {triangular:?} on {degree}"
			);
		}
	}
}

/// Runs `f` on `Par::Seq` and on marked teams of 2 and 4, each on fresh threads (a new thread
/// for `Seq`, a new pool for a team), so that nothing a previous check warmed up is reused. A
/// team without a workspace is counted from its very first call. A team with one has made one
/// product before: its first call sets up the tables of the workspace
/// (`the_first_call_on_a_workspace_allocates_its_tables_only`), and every later call, of any
/// shape and kind, allocates nothing (#79).
fn on_fresh_threads(f: fn(Par<'_>)) {
	let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
	std::thread::spawn(move || {
		PARTICIPANT.with(|p| p.set(true));
		f(Par::Seq)
	})
	.join()
	.unwrap();
	#[cfg(feature = "threadteam")]
	for width in [2usize, 4] {
		std::thread::spawn(move || {
			PARTICIPANT.with(|p| p.set(true));
			with_marked_pool(width, f)
		})
		.join()
		.unwrap();
		std::thread::spawn(move || {
			PARTICIPANT.with(|p| p.set(true));
			with_marked_team(width, |mut par| {
				native_product(par.reborrow(), 700, 600, 500);
				f(par)
			})
		})
		.join()
		.unwrap();
	}
}

/// The tests of this file count on shared counters: one at a time.
static TURN: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// The host probe (#55) runs once per process; every later read allocates nothing, on a thread
/// that has not read it before.
#[test]
fn host_info_allocates_nothing_after_the_first_call() {
	let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
	let first = *colmat_core::host::info();
	std::thread::spawn(move || {
		PARTICIPANT.with(|p| p.set(true));
		let n_alloc = allocations(|| {
			for _ in 0..4 {
				assert_eq!(
					*std::hint::black_box(colmat_core::host::info()),
					first
				);
			}
		});
		assert_eq!(n_alloc, 0, "host::info allocated after its first call");
	})
	.join()
	.unwrap();
}

#[test]
fn native_matmul_allocates_nothing_after_a_warm_up() {
	on_fresh_threads(|par| check_native_matmul(par, false));
}

#[test]
fn native_matmul_allocates_nothing_from_the_first_call() {
	on_fresh_threads(|par| check_native_matmul(par, true));
}

#[test]
fn native_gemmt_allocates_nothing_from_the_first_call() {
	on_fresh_threads(check_native_gemmt);
}

#[test]
fn native_trsm_allocates_nothing_from_the_first_call() {
	on_fresh_threads(check_native_trsm);
}

/// The native Cholesky leaf with a stack of its plan's scratch, column-major and row-major (the
/// staged path), with and without regularization.
fn check_native_potrf_leaf(mut par: Par<'_>) {
	use colmat_core::potrf::Regularization;
	use colmat_core::{Backend, NativeBackend, PotrfLeafCall};
	let degree = par.degree();
	for n in [9usize, 32, 64, 65] {
		let m = Mat::from_fn(n, n, |i, j| if i == j { 2.0 } else { 0.01 });
		let ones = Mat::from_fn(n, n, |_, _| 1.0f64);
		for (values, reg) in [
			(&m, Regularization::default()),
			(&ones, Regularization::new(1e-3, 1e-2)),
		] {
			for row_major in [false, true] {
				let mut a = if row_major {
					values.transpose().to_owned()
				} else {
					values.clone()
				};
				let mut view = a.as_mut();
				if row_major {
					view = view.transpose_mut();
				}
				let view = view.as_dyn_stride_mut();
				let call =
					PotrfLeafCall::new(n, view.row_stride(), view.col_stride());
				let plan = Backend::<f64>::potrf_leaf_plan(
					&NativeBackend,
					call,
					par.shape(),
				);
				let mut buf = MemBuffer::new(
					Backend::<f64>::potrf_leaf_scratch(&NativeBackend, &plan)
						.caller_backed(1),
				);
				let n_alloc = allocations(|| {
					Backend::<f64>::potrf_leaf_run(
						&NativeBackend,
						&plan,
						view,
						reg,
						par.reborrow(),
						MemStack::new(&mut buf),
					)
					.unwrap();
				});
				assert_eq!(
					n_alloc, 0,
					"native potrf_leaf f64 {n} row-major {row_major} {reg:?} on {degree}"
				);
			}
		}
	}
}

#[test]
fn native_potrf_leaf_allocates_nothing_from_the_first_call() {
	on_fresh_threads(check_native_potrf_leaf);
}

/// The native row transpositions with a stack of their plan's (empty) scratch, column-major,
/// row-major and with the rows reversed (a negative row stride), the columns split over the
/// team.
fn check_native_swap_rows(mut par: Par<'_>) {
	use colmat_core::{Backend, NativeBackend, SwapRowsCall};
	let degree = par.degree();
	let (m, n) = (64usize, 40usize);
	let trans: Vec<usize> = (0..m).map(|j| (7 * j + 3) % (m - j)).collect();
	let values = Mat::from_fn(m, n, |i, j| (i + 100 * j) as f64);
	for layout in ["column-major", "row-major", "reversed rows"] {
		let mut a = if layout == "row-major" {
			values.transpose().to_owned()
		} else {
			values.clone()
		};
		let view = match layout {
			"row-major" => a.as_mut().transpose_mut().as_dyn_stride_mut(),
			"reversed rows" => {
				a.as_mut().reverse_rows_mut().as_dyn_stride_mut()
			},
			_ => a.as_mut().as_dyn_stride_mut(),
		};
		let call = SwapRowsCall::new(
			m,
			n,
			trans.len(),
			view.row_stride(),
			view.col_stride(),
		);
		let plan =
			Backend::<f64>::swap_rows_plan(&NativeBackend, call, par.shape());
		let mut buf = MemBuffer::new(
			Backend::<f64>::swap_rows_scratch(&NativeBackend, &plan)
				.caller_backed(par.degree()),
		);
		let n_alloc = allocations(|| {
			Backend::<f64>::swap_rows_run(
				&NativeBackend,
				&plan,
				view,
				&trans,
				par.reborrow(),
				MemStack::new(&mut buf),
			)
		});
		assert_eq!(n_alloc, 0, "native swap_rows f64 {layout} on {degree}");
	}
}

#[test]
fn native_swap_rows_allocates_nothing_from_the_first_call() {
	on_fresh_threads(check_native_swap_rows);
}

/// The native LU leaf with a stack of its plan's scratch, column-major (the SIMD leaf of `f64`
/// and the scalar leaf of `c64`) and row-major (the staged panel), with columns on both sides of
/// the panel. The leaf runs on the calling thread, on any `par`.
fn check_native_lu_leaf(mut par: Par<'_>) {
	use colmat_core::{Backend, LuLeafCall, NativeBackend};
	let degree = par.degree();
	let (m, n, start, end) = (70usize, 16usize, 3usize, 11usize);
	let value = |i: usize, j: usize| ((i * 7 + j * 13) % 17) as f64 - 8.0;
	macro_rules! check {
		($ty:ty, $values:expr) => {{
			let values: Mat<$ty> = $values;
			let mut trans = vec![0usize; end - start];
			for row_major in [false, true] {
				let mut a = if row_major {
					values.transpose().to_owned()
				} else {
					values.clone()
				};
				let view = if row_major {
					a.as_mut().transpose_mut().as_dyn_stride_mut()
				} else {
					a.as_mut().as_dyn_stride_mut()
				};
				let call = LuLeafCall::new(
					m,
					n,
					start,
					end,
					view.row_stride(),
					view.col_stride(),
				);
				let plan = Backend::<$ty>::lu_leaf_plan(
					&NativeBackend,
					call,
					par.shape(),
				);
				let mut buf = MemBuffer::new(
					Backend::<$ty>::lu_leaf_scratch(&NativeBackend, &plan)
						.caller_backed(1),
				);
				let n_alloc = allocations(|| {
					Backend::<$ty>::lu_leaf_run(
						&NativeBackend,
						&plan,
						view,
						start,
						end,
						&mut trans,
						par.reborrow(),
						MemStack::new(&mut buf),
					);
				});
				assert_eq!(
					n_alloc,
					0,
					"native lu_leaf {} row-major {row_major} on {degree}",
					stringify!($ty)
				);
			}
		}};
	}
	check!(f64, Mat::from_fn(m, n, value));
	check!(
		c64,
		Mat::from_fn(m, n, |i, j| c64::new(value(i, j), (i % 5) as f64))
	);
}

#[test]
fn native_lu_leaf_allocates_nothing_from_the_first_call() {
	on_fresh_threads(check_native_lu_leaf);
}

/// The Cholesky driver of `colmat-lapack` (#75) on the native backend, with a stack of its
/// scratch: the factorization (through the recursion) and the solve.
fn check_native_llt(mut par: Par<'_>) {
	use colmat_core::NativeBackend;
	use colmat_lapack::cholesky::{
		LltRegularization, llt_in_place, llt_in_place_scratch,
		llt_solve_in_place, llt_solve_in_place_scratch,
	};
	let degree = par.degree();
	for n in [40usize, 129, 300] {
		let m = Mat::from_fn(n, n, |i, j| {
			if i == j {
				2.0
			} else {
				(i + 3 * j) as f64 / (4 * n * n) as f64
			}
		});
		let mut l = m.clone();
		let mut buf = MemBuffer::new(
			llt_in_place_scratch::<f64, _>(
				&NativeBackend,
				n,
				l.col_stride(),
				par.shape(),
			)
			.caller_backed(par.degree()),
		);
		let n_alloc = allocations(|| {
			llt_in_place(
				&NativeBackend,
				l.as_mut().as_dyn_stride_mut(),
				LltRegularization::default(),
				par.reborrow(),
				MemStack::new(&mut buf),
			)
			.unwrap();
		});
		assert_eq!(n_alloc, 0, "native llt f64 {n} on {degree}");
		let mut x = Mat::from_fn(n, 7, |i, j| (i + j) as f64);
		let mut buf = MemBuffer::new(
			llt_solve_in_place_scratch::<f64, _>(
				&NativeBackend,
				n,
				7,
				(1, x.col_stride()),
				par.shape(),
			)
			.caller_backed(par.degree()),
		);
		let n_alloc = allocations(|| {
			llt_solve_in_place(
				&NativeBackend,
				l.as_ref().as_dyn_stride(),
				x.as_mut().as_dyn_stride_mut(),
				par.reborrow(),
				MemStack::new(&mut buf),
			)
		});
		assert_eq!(n_alloc, 0, "native llt solve f64 {n} on {degree}");
	}
}

#[test]
fn native_llt_allocates_nothing_from_the_first_call() {
	on_fresh_threads(check_native_llt);
}

/// The LU driver of `colmat-lapack` (#88) on the native backend, with a stack of its scratch:
/// the factorization (the recursion, the concurrent chunks of the trailing update and, where it
/// pays, the look-ahead) and the solve.
fn check_native_lu(mut par: Par<'_>) {
	use colmat_core::NativeBackend;
	use colmat_lapack::lu::{
		lu_in_place, lu_in_place_scratch, lu_solve_in_place,
		lu_solve_in_place_scratch,
	};
	let degree = par.degree();
	for n in [40usize, 129, 300, 513] {
		let mut a = Mat::from_fn(n, n, |i, j| {
			((i * 7 + j * 13 + i * j) % 23) as f64 - 11.0
		});
		let mut perm = vec![0usize; n];
		let mut perm_inv = vec![0usize; n];
		let mut buf = MemBuffer::new(
			lu_in_place_scratch::<f64, _>(
				&NativeBackend,
				n,
				n,
				a.col_stride(),
				par.shape(),
			)
			.caller_backed(par.degree()),
		);
		let n_alloc = allocations(|| {
			lu_in_place(
				&NativeBackend,
				a.as_mut().as_dyn_stride_mut(),
				&mut perm,
				&mut perm_inv,
				par.reborrow(),
				MemStack::new(&mut buf),
			);
		});
		assert_eq!(n_alloc, 0, "native lu f64 {n} on {degree}");
		let p = colmat_core::perm::PermRef::new_checked(&perm, &perm_inv, n);
		let mut x = Mat::from_fn(n, 7, |i, j| (i + j) as f64);
		let mut buf = MemBuffer::new(
			lu_solve_in_place_scratch::<usize, f64, _>(
				&NativeBackend,
				n,
				7,
				(1, x.col_stride()),
				par.shape(),
			)
			.caller_backed(par.degree()),
		);
		let n_alloc = allocations(|| {
			lu_solve_in_place(
				&NativeBackend,
				a.as_ref().as_dyn_stride(),
				p,
				x.as_mut().as_dyn_stride_mut(),
				par.reborrow(),
				MemStack::new(&mut buf),
			)
		});
		assert_eq!(n_alloc, 0, "native lu solve f64 {n} on {degree}");
	}
}

#[test]
fn native_lu_allocates_nothing_from_the_first_call() {
	on_fresh_threads(check_native_lu);
}

/// Runs `f` on a team of `width` participants, with a workspace, whose members are marked as
/// participating.
#[cfg(feature = "threadteam")]
fn with_marked_team(width: usize, f: impl FnOnce(Par<'_>)) {
	let team = marked_pool(width).into_team(width).expect("an idle pool");
	team.exec(width)
		.team(|team| on_marked(team, width, true, f))
		.expect("a team token");
}

/// As [`with_marked_team`], on a section of a plain pool: a team without a workspace.
#[cfg(feature = "threadteam")]
fn with_marked_pool(width: usize, f: impl FnOnce(Par<'_>)) {
	let pool = marked_pool(width);
	threadteam::Exec::new(&pool, width)
		.expect("a budget within the pool")
		.team(|team| on_marked(team, width, false, f))
		.expect("a team token");
}

#[cfg(feature = "threadteam")]
fn marked_pool(width: usize) -> threadteam::Pool {
	threadteam::Pool::builder()
		.threads(width)
		.acquire_timeout(std::time::Duration::from_secs(30))
		.build()
		.expect("a pool")
}

/// Marks the members of `team`, runs `f`, and unmarks them.
#[cfg(feature = "threadteam")]
fn on_marked(
	mut team: threadteam::TeamExec<'_>,
	width: usize,
	workspace: bool,
	f: impl FnOnce(Par<'_>),
) {
	assert_eq!(team.has_workspace(), workspace);
	// Mark the threads of the team, not every worker of the pool: the caller is a
	// participant, so one of the `width` workers is spare. It allocates when it first goes
	// to sleep in Rayon (on Apple targets `std` boxes the pthread mutex and condvar lazily,
	// 64 and 48 bytes), at a moment that depends on the load of the host (#41).
	let marked = AtomicUsize::new(0);
	team.reborrow().run(|_, _| {
		PARTICIPANT.with(|p| p.set(true));
		marked.fetch_add(1, Ordering::Relaxed);
	});
	assert_eq!(marked.load(Ordering::Relaxed), width);
	// threadteam (0.7) resolves the placement of every child region a split or fork makes,
	// and caches it: a miss allocates the entry once per distinct input, a hit allocates
	// nothing. That is a pool's set-up, not something a call does; resolve every child a
	// call can make first.
	warm_placements(team.reborrow());
	f(Par::Team(team.reborrow()));
	// The threads outlive the team: unmark them, or one that first goes to sleep once the
	// team is released is counted in the next team's calls.
	team.run(|_, _| PARTICIPANT.with(|p| p.set(false)));
}

/// One product on the native backend that every member of `par` takes a part of; returns the
/// allocations of the call.
#[cfg(feature = "threadteam")]
fn native_product(par: Par<'_>, m: usize, n: usize, k: usize) -> usize {
	let a = Mat::from_fn(m, k, |i, j| (i + 3 * j) as f64);
	let b = Mat::from_fn(k, n, |i, j| (2 * i + j) as f64);
	let mut c = Mat::<f64>::zeros(m, n);
	let mut buf = MemBuffer::new(
		matmul_scratch::<f64>(m, n, k, par.shape()).caller_backed(par.degree()),
	);
	allocations(|| {
		matmul_with_scratch(
			c.as_mut(),
			Accum::Replace,
			a.as_ref(),
			Conj::No,
			b.as_ref(),
			Conj::No,
			2.0,
			par,
			MemStack::new(&mut buf),
		)
	})
}

/// The first call on a new team with a workspace allocates the tables of the workspace: a few
/// allocations, whose number does not depend on the size of the product (the slots themselves
/// are pages of the OS). The second call, and a larger one after it, allocate nothing (#79).
///
/// On x86-64 the kernel takes no slots yet: on such a team it finds its own memory, in buffers of
/// each thread that grow with the first larger product. There only a repeated call allocates
/// nothing.
#[cfg(feature = "threadteam")]
#[test]
#[cfg_attr(miri, ignore = "large products")]
fn the_first_call_on_a_workspace_allocates_its_tables_only() {
	let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
	for width in [2usize, 4] {
		let first = |m, n, k| {
			std::thread::spawn(move || {
				PARTICIPANT.with(|p| p.set(true));
				let mut first = 0;
				with_marked_team(width, |mut par| {
					first = native_product(par.reborrow(), m, n, k);
					assert_eq!(native_product(par.reborrow(), m, n, k), 0);
					let larger = native_product(par.reborrow(), m + 200, n, k);
					if !cfg!(target_arch = "x86_64") {
						assert_eq!(larger, 0);
					}
					assert_eq!(native_product(par, m + 200, n, k), 0);
				});
				first
			})
			.join()
			.unwrap()
		};
		let (small, large) = (first(300, 280, 200), first(700, 600, 500));
		if !cfg!(target_arch = "x86_64") {
			assert_eq!(small, large, "on {width}");
			assert!(small <= 2 * width, "{small} allocations on {width}");
		}
		eprintln!("first call on {width}: {small} allocations");
	}
}

/// Resolves the placement of every child region `team` and its descendants can make, so that
/// a counted call finds each one in threadteam's caches.
///
/// An unplaced region's children are keyed by their width alone (threadteam's `Placer::unknown`).
/// A placed region keeps its children by `(start, share)`, and each child keeps its own children
/// in turn (threadteam's `Derive::Child`): on Linux, where the root scope pins by default
/// (`[ProcBind::Auto, ProcBind::Close]`), every such child is a separate entry. A child is
/// resolved only when it splits in turn, so every child here splits, down to children of one.
/// A child as wide as its parent splits once and is not walked again.
#[cfg(feature = "threadteam")]
fn warm_placements(team: threadteam::TeamExec<'_>) {
	fn walk(mut team: threadteam::TeamExec<'_>) {
		let size = team.size().get();
		for start in 0..size {
			for share in 1..=size - start {
				let sizes = [start, share];
				let sizes = if start == 0 { &sizes[1..] } else { &sizes[..] };
				let last = sizes.len() - 1;
				team.reborrow()
					.split(sizes, |c, child| {
						// only the last child is the one at `start..start + share`
						if c == last && share < size {
							walk(child);
						} else if c == last {
							child
								.split(&[1], |_, _| {})
								.expect("a child of one");
						}
					})
					.expect("children within the team's width");
			}
		}
	}
	walk(team)
}

#[test]
fn supplied_destination_team_and_scratch_allocate_nothing() {
	let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
	PARTICIPANT.with(|p| p.set(true));
	// the counter sees an allocation on this thread
	assert_eq!(allocations(|| drop(std::hint::black_box(vec![1u8; 10]))), 1);
	check(Par::Seq);
	#[cfg(feature = "threadteam")]
	for width in [2usize, 4] {
		with_marked_team(width, |mut par| {
			assert_eq!(par.degree(), width);
			// the counter sees an allocation on every member
			let Par::Team(team) = par.reborrow() else {
				unreachable!()
			};
			let k = allocations(|| {
				team.run(|_, _| drop(std::hint::black_box(vec![1u8; 10])))
			});
			assert_eq!(k, width);
			check(par)
		});
	}
}
