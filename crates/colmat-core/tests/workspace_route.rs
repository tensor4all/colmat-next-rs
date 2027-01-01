//! The team route's workspace slots (#79 stage 2): the same bits as on a plain-pool team, and a
//! workspace that is too small found before any output is written.
#![cfg(feature = "threadteam")]

use colmat_base::workspace::{MemBuffer, MemStack};
use colmat_base::{Accum, Conj, Mat, Par};
use colmat_kernels::NativeBackend;
use colmat_lapack::cholesky::{llt_in_place, llt_in_place_scratch};
use colmat_lapack::lu::{lu_in_place, lu_in_place_scratch};
use colmat_primitives::matmul::{matmul_scratch, matmul_with_scratch};
use colmat_primitives::potrf::Regularization;
use colmat_primitives::trsm::{Triangular, trsm_scratch, trsm_with_scratch};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::time::Duration;
use threadteam::{Exec, Pool};

fn pool(width: usize, limit: usize) -> Pool {
	Pool::builder()
		.threads(width)
		.acquire_timeout(Duration::from_secs(30))
		.workspace_limit(limit)
		.build()
		.unwrap()
}

/// `f` on a team with a workspace of at most `limit` bytes; what the workspace holds after.
fn on_workspace(width: usize, limit: usize, f: impl FnOnce(Par<'_>)) -> usize {
	let team = pool(width, limit).into_team(width).expect("an idle pool");
	team.exec(width)
		.team(|team| {
			let par = Par::Team(team);
			assert!(par.shape().has_workspace());
			f(par)
		})
		.unwrap();
	team.workspace_stats().retained_bytes
}

/// `f` on a plain-pool team: the caller-backed route.
fn on_plain(width: usize, f: impl FnOnce(Par<'_>)) {
	let pool = pool(width, usize::MAX);
	Exec::new(&pool, width)
		.unwrap()
		.team(|team| {
			let par = Par::Team(team);
			assert!(!par.shape().has_workspace());
			f(par)
		})
		.unwrap();
}

fn entry(i: usize, j: usize) -> f64 {
	((i * 7919 + j * 104729 + i * j) % 1009) as f64 / 1009.0 - 0.5
}

const N: usize = 400;

/// An invocation, on the matrix it overwrites.
type Invocation = fn(&mut Mat<f64>, Par<'_>);

/// The four invocations that take slots.
fn invocations() -> [(&'static str, Invocation); 4] {
	fn gemm(c: &mut Mat<f64>, par: Par<'_>) {
		let a = Mat::from_fn(N, N, entry);
		let req =
			matmul_scratch::<f64, _>(&NativeBackend, N, N, N, par.shape());
		let mut buf = MemBuffer::new(req.caller_backed(par.degree()));
		matmul_with_scratch(
			&NativeBackend,
			c.as_mut(),
			Accum::Add,
			a.as_ref(),
			Conj::No,
			a.as_ref().transpose(),
			Conj::No,
			1.0,
			par,
			MemStack::new(&mut buf),
		);
	}
	fn trsm(c: &mut Mat<f64>, par: Par<'_>) {
		let l =
			Mat::from_fn(
				N,
				N,
				|i, j| if i == j { 4.0 } else { entry(i, j) / 100.0 },
			);
		let strides = (c.as_ref().row_stride(), c.as_ref().col_stride());
		let req = trsm_scratch::<f64, _>(
			&NativeBackend,
			Triangular::Lower,
			N,
			N,
			strides,
			par.shape(),
		);
		let mut buf = MemBuffer::new(req.caller_backed(par.degree()));
		trsm_with_scratch(
			&NativeBackend,
			l.as_ref(),
			Triangular::Lower,
			Conj::No,
			c.as_mut(),
			par,
			MemStack::new(&mut buf),
		);
	}
	fn llt(c: &mut Mat<f64>, par: Par<'_>) {
		let cs = c.as_ref().col_stride();
		let req =
			llt_in_place_scratch::<f64, _>(&NativeBackend, N, cs, par.shape());
		let mut buf = MemBuffer::new(req.caller_backed(par.degree()));
		llt_in_place(
			&NativeBackend,
			c.as_mut(),
			Regularization::default(),
			par,
			MemStack::new(&mut buf),
		)
		.unwrap();
	}
	fn lu(c: &mut Mat<f64>, par: Par<'_>) {
		let cs = c.as_ref().col_stride();
		let req = lu_in_place_scratch::<f64, _>(
			&NativeBackend,
			N,
			N,
			cs,
			par.shape(),
		);
		let mut buf = MemBuffer::new(req.caller_backed(par.degree()));
		let (mut p, mut q) = (vec![0usize; N], vec![0usize; N]);
		lu_in_place(
			&NativeBackend,
			c.as_mut(),
			&mut p,
			&mut q,
			par,
			MemStack::new(&mut buf),
		);
	}
	[("gemm", gemm), ("trsm", trsm), ("llt", llt), ("lu", lu)]
}

fn start() -> Mat<f64> {
	Mat::from_fn(N, N, |i, j| {
		if i == j {
			N as f64
		} else {
			entry(i.min(j), i.max(j))
		}
	})
}

#[test]
fn both_team_routes_give_the_same_bits() {
	for (name, run) in invocations() {
		for width in [2usize, 3, 8] {
			let (mut plain, mut workspace) = (start(), start());
			on_plain(width, |par| run(&mut plain, par));
			let held =
				on_workspace(width, usize::MAX, |par| run(&mut workspace, par));
			assert!(plain != start(), "{name} did nothing");
			assert!(plain == workspace, "{name} on {width}");
			// the aarch64 packed path takes its slots there; the x86-64 one finds its own memory
			if cfg!(target_arch = "aarch64") && !cfg!(miri) {
				assert!(held > 0, "{name} on {width}: the workspace is unused");
			}
		}
	}
}

/// Over the cap the tiles take the caller's stack: the same bits, nothing retained (#79).
#[test]
fn slots_over_the_cap_come_from_the_callers_stack() {
	for (name, run) in invocations() {
		for width in [2usize, 4] {
			let (mut plain, mut over) = (start(), start());
			on_plain(width, |par| run(&mut plain, par));
			// less than a page per participant: no slot fits
			let held = on_workspace(width, 1, |par| run(&mut over, par));
			assert!(plain == over, "{name} on {width}");
			assert_eq!(held, 0, "{name} on {width}");
		}
	}
}

/// A cap that holds the slots of some parts and not of others.
#[test]
fn a_cap_between_the_slots_gives_the_same_bits() {
	for (name, run) in invocations() {
		for limit in [1usize << 20, 4 << 20, 16 << 20] {
			let (mut plain, mut some) = (start(), start());
			on_plain(4, |par| run(&mut plain, par));
			let held = on_workspace(4, limit, |par| run(&mut some, par));
			assert!(plain == some, "{name} under {limit}");
			assert!(held <= limit, "{name} under {limit}: {held}");
		}
	}
}

/// An LU whose bound does not fit leaves the workspace filled up to its cap, and
/// `Team::clear_workspace` gives the memory back; the next call makes its slots again, with the
/// same bits (#79).
#[test]
#[cfg_attr(
	not(target_arch = "aarch64"),
	ignore = "x86-64 finds its own memory on a team"
)]
#[cfg_attr(miri, ignore = "the generic kernels take no slots")]
fn an_lu_over_the_cap_fills_the_workspace_until_it_is_cleared() {
	let limit = 8 << 20;
	let [.., (_, lu)] = invocations();
	let mut team = pool(4, limit).into_team(4).expect("an idle pool");
	let factor = |team: &threadteam::Team| {
		let mut out = start();
		team.exec(4)
			.team(|token| {
				let par = Par::Team(token);
				let shape = par.shape();
				let bound = lu_in_place_scratch::<f64, _>(
					&NativeBackend,
					N,
					N,
					out.as_ref().col_stride(),
					shape,
				);
				let ws = shape.workspace().unwrap();
				assert!(!ws.fits(bound.per_member), "the bound fits the cap");
				lu(&mut out, par)
			})
			.unwrap();
		out
	};
	let first = factor(&team);
	assert_eq!(team.workspace_stats().retained_bytes, limit);
	team.clear_workspace();
	assert_eq!(team.workspace_stats().retained_bytes, 0);
	assert_eq!(team.workspace_stats().limit, limit);
	assert!(factor(&team) == first);
	assert_eq!(team.workspace_stats().retained_bytes, limit);
}

/// A slot that fits the cap but not beside a reservation the caller holds: a panic at entry,
/// before any output is written.
#[test]
#[cfg_attr(
	not(target_arch = "aarch64"),
	ignore = "x86-64 finds its own memory on a team"
)]
fn a_refused_reservation_panics_before_the_output_is_written() {
	let limit = 64 << 20;
	for (name, run) in invocations() {
		let mut out = start();
		let shared = std::sync::Mutex::new(&mut out);
		let team = pool(4, limit).into_team(4).expect("an idle pool");
		team.exec(4)
			.team(|mut team| {
				let all = threadteam::WorkspaceReq {
					per_member: std::alloc::Layout::from_size_align(
						limit / 4,
						64,
					)
					.unwrap(),
					per_domain: None,
				};
				let mut held = team.reserve(&all).unwrap();
				held.ensure().unwrap();
				held.split(&[4], |_, child| {
					let mut out = shared.lock().unwrap();
					let r = catch_unwind(AssertUnwindSafe(|| {
						run(&mut out, Par::Team(child))
					}));
					assert!(r.is_err(), "{name}: no panic");
				})
				.unwrap();
			})
			.unwrap();
		assert!(out == start(), "{name}: the output is written");
	}
}
