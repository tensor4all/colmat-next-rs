//! F2 of the per-call fixed cost (#100; tensor4all-meta `docs/design/colmat-benchmark-probes.md`,
//! class F2; proposed in this trial): the time of one call of each primitive on `NativeBackend`,
//! at tiny shapes on one thread, split into its parts. Prints one JSON record per line, in the
//! schema of the design §4 (extending `colmat-tune/1`).
//!
//! The parts of a primitive `p` of order `s`:
//!
//! - `plan`: `p_plan`;
//! - `scratch`: `p_scratch` of that plan;
//! - `check`: the entry's stack check (`MemStack::can_hold` of the caller-backed scratch);
//! - `run`: the backend's run on a built plan, prechecked where the backend has it, as a driver
//!   calls it below its entry (the plan check, the dispatch and the kernel);
//! - `nested`: `plan` then `run`, what a driver pays per call below its entry (#96, #98);
//! - `entry`: the public entry with a caller's stack (`matmul_with_scratch`, `trsm_with_scratch`,
//!   `gemmt_with_scratch`) or the allocating one (`swap_rows`, `lu_leaf`, `potrf_leaf`);
//! - `glue`: `entry` less `plan`, `scratch`, `check` and `run`, derived, not timed.
//!
//! The kernel is not taken out: at `s = 1` the run is almost all glue, and the growth with `s`
//! shows the kernel. The tiny shapes, rather than a backend whose kernels return at once
//! (design §9), keep the entries comparable with colmat-rs's (`probes/f2/colmat-rs`).
//!
//! The operands are identities, so that no repetition meets subnormals: the solve and the leaf
//! leave them as they were, and the swaps permute their rows.
//!
//! The Cholesky and LU drivers (`llt`, `lu`) at the orders `DRIVER_ORDERS` are printed too, as
//! `entry`, `plan` (`LltPlan::new`, `LuPlan::new`), `with_plan` (`*_in_place_with_plan` on a plan
//! built once, #83 step 3 (c)) and `saved` (`entry` less `with_plan`, the median of the paired
//! differences of interleaved repetitions): colmat-rs has no public LU leaf, so its
//! `lu_in_place` is what `lu` is compared with, and the drivers' times are what
//! `probes/f2/predict.sh` sets the prediction against; `probes/f2/paired.sh` tables the pairs.
//! With `F2_COUNTS=1` and `--features probe-counters`, the example prints the drivers' counts
//! instead (`"part":"counts"`) and times nothing: the counters stay out of the timed build.
//!
//! Each part is timed as `REPS` repetitions of a loop of calls sized to about `TARGET` each;
//! a record holds the median, the quartiles and the minimum of the repetitions' times per call.
//! Run it on an idle host, one run at a time: `cargo run --release -p colmat-core --example
//! f2_per_call`. With `--features probe-counters`, each `entry` and `nested` record also holds
//! the counts of one call.

use colmat_base::workspace::ScratchReq;
use colmat_core::{Accum, Conj, Mat, NativeBackend, Par, ParShape, c64};
use colmat_lapack::cholesky::{LltPlan, llt_in_place, llt_in_place_with_plan};
use colmat_lapack::lu::{LuPlan, lu_in_place, lu_in_place_with_plan};
use colmat_primitives::backend::{
	Backend, GemmCall, GemmtCall, LuLeafCall, PotrfLeafCall, SwapRowsCall,
	TrsmCall,
};
use colmat_primitives::gemmt::{Triangle, gemmt_with_scratch};
use colmat_primitives::lu::lu_leaf;
use colmat_primitives::matmul::matmul_with_scratch;
use colmat_primitives::potrf::potrf_leaf;
use colmat_primitives::swap::swap_rows;
use colmat_primitives::trsm::{Triangular, trsm_with_scratch};
use colmat_traits::ComplexField;
use core::hint::black_box;
use dyn_stack::{MemBuffer, MemStack};
use std::time::{Duration, Instant};

/// The orders.
const ORDERS: [usize; 6] = [1, 2, 4, 8, 16, 32];
/// The repetitions of a part.
const REPS: usize = 21;
/// The time of one repetition.
const TARGET: Duration = Duration::from_millis(2);

/// The times per call of the repetitions of a part, in nanoseconds, sorted.
struct Sample {
	per_call: Vec<f64>,
	calls: u64,
}

impl Sample {
	fn at(&self, q: f64) -> f64 {
		let i = q * (self.per_call.len() - 1) as f64;
		let (lo, hi) = (i.floor() as usize, i.ceil() as usize);
		self.per_call[lo]
			+ (self.per_call[hi] - self.per_call[lo]) * (i - lo as f64)
	}

	fn median(&self) -> f64 {
		self.at(0.5)
	}
}

/// The calls of one repetition of `f`, from a warm-up.
fn calls_per_rep(f: &mut impl FnMut()) -> u64 {
	let mut iters = 1u64;
	loop {
		let start = Instant::now();
		for _ in 0..iters {
			f();
		}
		let took = start.elapsed();
		if took >= TARGET / 4 {
			let per = took.as_secs_f64() / iters as f64;
			return ((TARGET.as_secs_f64() / per) as u64).max(1);
		}
		// a call that does nothing (`swap_rows` at order 1) must not double forever
		if iters >= 1 << 30 {
			return iters;
		}
		iters *= 2;
	}
}

/// The time per call of one repetition of `iters` calls of `f`, in nanoseconds.
fn one_rep(f: &mut impl FnMut(), iters: u64) -> f64 {
	let start = Instant::now();
	for _ in 0..iters {
		f();
	}
	start.elapsed().as_nanos() as f64 / iters as f64
}

fn sample(mut per_call: Vec<f64>, calls: u64) -> Sample {
	per_call.sort_by(f64::total_cmp);
	Sample { per_call, calls }
}

/// Times `f`: the calls of one repetition are found once, from a warm-up.
fn time(mut f: impl FnMut()) -> Sample {
	let iters = calls_per_rep(&mut f);
	let per_call = (0..REPS).map(|_| one_rep(&mut f, iters)).collect();
	sample(per_call, iters * REPS as u64)
}

/// Times `f` and `g` with their repetitions interleaved, the first of each pair alternating, and
/// the paired difference `f - g` of each pair.
fn time_pair(
	mut f: impl FnMut(),
	mut g: impl FnMut(),
) -> (Sample, Sample, Sample) {
	let iters = calls_per_rep(&mut f);
	// the same number of calls for both, after a warm-up of `g`
	let _ = calls_per_rep(&mut g);
	let (mut fs, mut gs, mut ds) = (vec![], vec![], vec![]);
	for i in 0..REPS {
		let (tf, tg);
		if i % 2 == 0 {
			tf = one_rep(&mut f, iters);
			tg = one_rep(&mut g, iters);
		} else {
			tg = one_rep(&mut g, iters);
			tf = one_rep(&mut f, iters);
		}
		fs.push(tf);
		gs.push(tg);
		ds.push(tf - tg);
	}
	let calls = iters * REPS as u64;
	(sample(fs, calls), sample(gs, calls), sample(ds, calls))
}

/// What does not change between the records of a run.
struct Run {
	host: String,
	revision: String,
	/// Prints nothing: the warm-up pass.
	silent: bool,
}

impl Run {
	fn new() -> Self {
		let info = colmat_base::host::info();
		let host = format!(
			r#"{{"arch":"{}","os":"{}","class":"{:?}","neon":{},"avx2_fma":{},"avx512f":{},"sme_f64":{}}}"#,
			std::env::consts::ARCH,
			std::env::consts::OS,
			info.class,
			info.neon,
			info.avx2_fma,
			info.avx512f,
			info.sme_f64,
		);
		// set by the caller (`git rev-parse HEAD`); the example does not run git
		let revision = std::env::var("F2_REVISION").unwrap_or_default();
		Self {
			host,
			revision,
			silent: false,
		}
	}

	#[allow(clippy::too_many_arguments)]
	fn print(
		&self,
		primitive: &str,
		dtype: &str,
		(m, n, k): (usize, usize, usize),
		part: &str,
		timing: Option<&Sample>,
		median_ns: f64,
		counts: Option<String>,
	) {
		if self.silent {
			return;
		}
		let mut line = format!(
			r#"{{"schema":"colmat-tune/1","class":"F","probe":"F2","library":"colmat-next-rs","revision":"{}","host":{},"primitive":"{primitive}","dtype":"{dtype}","m":{m},"n":{n},"k":{k},"layout_class":"col_major","width":1,"part":"{part}","median_ns":{median_ns:.2}"#,
			self.revision, self.host,
		);
		if let Some(t) = timing {
			let reps: Vec<String> =
				t.per_call.iter().map(|x| format!("{x:.2}")).collect();
			line += &format!(
				r#","q1_ns":{:.2},"q3_ns":{:.2},"min_ns":{:.2},"rep_ns":[{}],"samples":{},"order":"sequential""#,
				t.at(0.25),
				t.at(0.75),
				t.per_call[0],
				reps.join(","),
				t.calls,
			);
		}
		if let Some(c) = counts {
			line += &format!(r#","counters":{c}"#);
		}
		line.push('}');
		println!("{line}");
	}

	/// The records of one primitive at one shape: the timed parts, then `glue`.
	#[allow(clippy::too_many_arguments)]
	fn record(
		&self,
		primitive: &str,
		dtype: &str,
		shape: (usize, usize, usize),
		plan: Sample,
		scratch: Sample,
		check: Sample,
		run: Sample,
		nested: (Sample, Option<String>),
		entry: (Sample, Option<String>),
	) {
		let p = |part, s: &Sample, c| {
			self.print(primitive, dtype, shape, part, Some(s), s.median(), c)
		};
		p("plan", &plan, None);
		p("scratch", &scratch, None);
		p("check", &check, None);
		p("run", &run, None);
		p("nested", &nested.0, nested.1);
		p("entry", &entry.0, entry.1);
		let glue = entry.0.median()
			- plan.median()
			- scratch.median()
			- check.median()
			- run.median();
		self.print(primitive, dtype, shape, "glue", None, glue, None);
	}
}

/// The counts of one call of `f`, as JSON, with `probe-counters`.
#[cfg(feature = "probe-counters")]
fn counts(f: impl FnOnce()) -> Option<String> {
	use colmat_primitives::probe::PerPrimitive;
	let per = |p: PerPrimitive| {
		format!(
			r#"{{"gemm":{},"gemmt":{},"trsm":{},"potrf_leaf":{},"swap_rows":{},"lu_leaf":{}}}"#,
			p.gemm, p.gemmt, p.trsm, p.potrf_leaf, p.swap_rows, p.lu_leaf
		)
	};
	let ((), c) = colmat_primitives::probe::record(f);
	Some(format!(
		r#"{{"plans":{},"scratch_queries":{},"runs":{},"prechecked_runs":{},"stack_checks":{},"plan_checks":{},"driver_plans":{},"dispatches":{}}}"#,
		per(c.plans),
		per(c.scratch_queries),
		per(c.runs),
		per(c.prechecked_runs),
		c.stack_checks,
		c.plan_checks,
		c.driver_plans,
		c.dispatches,
	))
}

#[cfg(not(feature = "probe-counters"))]
fn counts(f: impl FnOnce()) -> Option<String> {
	let _ = f;
	None
}

fn identity<T: ComplexField>(s: usize) -> Mat<T> {
	Mat::from_fn(s, s, |i, j| {
		if i == j {
			T::one_impl()
		} else {
			T::zero_impl()
		}
	})
}

fn stack_check(req: ScratchReq, stack: &MemStack) -> Sample {
	time(|| {
		black_box(black_box(stack).can_hold(black_box(req).caller_backed(1)));
	})
}

fn gemm<T: ComplexField>(run: &Run, dtype: &str, s: usize)
where
	NativeBackend: Backend<T>,
{
	let b = NativeBackend;
	let a = identity::<T>(s);
	let mut c = identity::<T>(s);
	let call = GemmCall::new(s, s, s);
	let p = b.gemm_plan(black_box(call), ParShape::Seq);
	let req = b.gemm_scratch(&p, 1);
	let mut mem = MemBuffer::new(req.caller_backed(1));
	let plan = time(|| {
		black_box(b.gemm_plan(black_box(call), ParShape::Seq));
	});
	let scratch = time(|| {
		black_box(b.gemm_scratch(black_box(&p), 1));
	});
	let check = stack_check(req, MemStack::new(&mut mem));
	let one = T::one_impl();
	let run_once = |c: &mut Mat<T>, mem: &mut MemBuffer, p: &_| {
		b.gemm_run_prechecked(
			p,
			c.as_mut(),
			Accum::Replace,
			a.as_ref(),
			Conj::No,
			a.as_ref(),
			Conj::No,
			&one,
			Par::Seq,
			MemStack::new(mem),
		)
	};
	let runs = time(|| run_once(&mut c, &mut mem, black_box(&p)));
	let nested_once = |c: &mut Mat<T>, mem: &mut MemBuffer| {
		let p = b.gemm_plan(black_box(call), ParShape::Seq);
		run_once(c, mem, &p)
	};
	let nested = time(|| nested_once(&mut c, &mut mem));
	let nested_counts = counts(|| nested_once(&mut c, &mut mem));
	let entry_once = |c: &mut Mat<T>, mem: &mut MemBuffer| {
		matmul_with_scratch(
			&b,
			c.as_mut(),
			Accum::Replace,
			a.as_ref(),
			Conj::No,
			a.as_ref(),
			Conj::No,
			T::one_impl(),
			Par::Seq,
			MemStack::new(mem),
		)
	};
	let entry = time(|| entry_once(&mut c, &mut mem));
	let entry_counts = counts(|| entry_once(&mut c, &mut mem));
	run.record(
		"gemm",
		dtype,
		(s, s, s),
		plan,
		scratch,
		check,
		runs,
		(nested, nested_counts),
		(entry, entry_counts),
	);
}

fn gemmt<T: ComplexField>(run: &Run, dtype: &str, s: usize)
where
	NativeBackend: Backend<T>,
{
	let b = NativeBackend;
	let a = identity::<T>(s);
	let mut c = identity::<T>(s);
	let call = GemmtCall::new(s, s, false);
	let p = b.gemmt_plan(black_box(call), ParShape::Seq);
	let req = b.gemmt_scratch(&p);
	let mut mem = MemBuffer::new(req.caller_backed(1));
	let plan = time(|| {
		black_box(b.gemmt_plan(black_box(call), ParShape::Seq));
	});
	let scratch = time(|| {
		black_box(b.gemmt_scratch(black_box(&p)));
	});
	let check = stack_check(req, MemStack::new(&mut mem));
	let one = T::one_impl();
	let run_once = |c: &mut Mat<T>, mem: &mut MemBuffer, p: &_| {
		b.gemmt_run_prechecked(
			p,
			c.as_mut(),
			Accum::Replace,
			a.as_ref(),
			Conj::No,
			a.as_ref(),
			Conj::No,
			&one,
			Par::Seq,
			MemStack::new(mem),
		)
	};
	let runs = time(|| run_once(&mut c, &mut mem, black_box(&p)));
	let nested_once = |c: &mut Mat<T>, mem: &mut MemBuffer| {
		let p = b.gemmt_plan(black_box(call), ParShape::Seq);
		run_once(c, mem, &p)
	};
	let nested = time(|| nested_once(&mut c, &mut mem));
	let nested_counts = counts(|| nested_once(&mut c, &mut mem));
	let entry_once = |c: &mut Mat<T>, mem: &mut MemBuffer| {
		gemmt_with_scratch(
			&b,
			c.as_mut(),
			Triangle::Lower,
			Accum::Replace,
			a.as_ref(),
			Conj::No,
			a.as_ref(),
			Conj::No,
			T::one_impl(),
			Par::Seq,
			MemStack::new(mem),
		)
	};
	let entry = time(|| entry_once(&mut c, &mut mem));
	let entry_counts = counts(|| entry_once(&mut c, &mut mem));
	run.record(
		"gemmt",
		dtype,
		(s, s, s),
		plan,
		scratch,
		check,
		runs,
		(nested, nested_counts),
		(entry, entry_counts),
	);
}

fn trsm<T: ComplexField>(run: &Run, dtype: &str, s: usize)
where
	NativeBackend: Backend<T>,
{
	let b = NativeBackend;
	let l = identity::<T>(s);
	let mut x = identity::<T>(s);
	let call = TrsmCall::new(s, s, false, 1, x.col_stride());
	let p = b.trsm_plan(black_box(call), ParShape::Seq);
	let req = b.trsm_scratch(&p);
	let mut mem = MemBuffer::new(req.caller_backed(1));
	let plan = time(|| {
		black_box(b.trsm_plan(black_box(call), ParShape::Seq));
	});
	let scratch = time(|| {
		black_box(b.trsm_scratch(black_box(&p)));
	});
	let check = stack_check(req, MemStack::new(&mut mem));
	let run_once = |x: &mut Mat<T>, mem: &mut MemBuffer, p: &_| {
		b.trsm_run_prechecked(
			p,
			l.as_ref(),
			Conj::No,
			x.as_mut(),
			Par::Seq,
			MemStack::new(mem),
		)
	};
	let runs = time(|| run_once(&mut x, &mut mem, black_box(&p)));
	let nested_once = |x: &mut Mat<T>, mem: &mut MemBuffer| {
		let p = b.trsm_plan(black_box(call), ParShape::Seq);
		run_once(x, mem, &p)
	};
	let nested = time(|| nested_once(&mut x, &mut mem));
	let nested_counts = counts(|| nested_once(&mut x, &mut mem));
	let entry_once = |x: &mut Mat<T>, mem: &mut MemBuffer| {
		trsm_with_scratch(
			&b,
			l.as_ref(),
			Triangular::Lower,
			Conj::No,
			x.as_mut(),
			Par::Seq,
			MemStack::new(mem),
		)
	};
	let entry = time(|| entry_once(&mut x, &mut mem));
	let entry_counts = counts(|| entry_once(&mut x, &mut mem));
	run.record(
		"trsm",
		dtype,
		(s, s, s),
		plan,
		scratch,
		check,
		runs,
		(nested, nested_counts),
		(entry, entry_counts),
	);
}

fn swap<T: ComplexField>(run: &Run, dtype: &str, s: usize)
where
	NativeBackend: Backend<T>,
{
	let b = NativeBackend;
	let mut a = identity::<T>(s);
	// row `j` with row `j + 1`, the last with itself: `probes/f2/colmat-rs` makes the same swaps
	let trans: Vec<usize> = (0..s).map(|j| usize::from(j + 1 < s)).collect();
	let call = SwapRowsCall::new(s, s, s, 1, a.col_stride());
	let p = b.swap_rows_plan(black_box(call), ParShape::Seq);
	let req = b.swap_rows_scratch(&p);
	let mut mem = MemBuffer::new(req.caller_backed(1));
	let plan = time(|| {
		black_box(b.swap_rows_plan(black_box(call), ParShape::Seq));
	});
	let scratch = time(|| {
		black_box(b.swap_rows_scratch(black_box(&p)));
	});
	let check = stack_check(req, MemStack::new(&mut mem));
	let run_once = |a: &mut Mat<T>, mem: &mut MemBuffer, p: &_| {
		b.swap_rows_run(p, a.as_mut(), &trans, Par::Seq, MemStack::new(mem))
	};
	let runs = time(|| run_once(&mut a, &mut mem, black_box(&p)));
	let nested_once = |a: &mut Mat<T>, mem: &mut MemBuffer| {
		let p = b.swap_rows_plan(black_box(call), ParShape::Seq);
		run_once(a, mem, &p)
	};
	let nested = time(|| nested_once(&mut a, &mut mem));
	let nested_counts = counts(|| nested_once(&mut a, &mut mem));
	let entry_once =
		|a: &mut Mat<T>| swap_rows(&b, a.as_mut(), &trans, Par::Seq);
	let entry = time(|| entry_once(&mut a));
	let entry_counts = counts(|| entry_once(&mut a));
	run.record(
		"swap_rows",
		dtype,
		(s, s, s),
		plan,
		scratch,
		check,
		runs,
		(nested, nested_counts),
		(entry, entry_counts),
	);
}

fn leaf<T: ComplexField>(run: &Run, dtype: &str, s: usize)
where
	NativeBackend: Backend<T>,
{
	let b = NativeBackend;
	// the identity is its own LU factorization, with no transposition
	let mut a = identity::<T>(s);
	let mut trans = vec![0usize; s];
	let call = LuLeafCall::new(s, s, 0, s, 1, a.col_stride());
	let p = b.lu_leaf_plan(black_box(call), ParShape::Seq);
	let req = b.lu_leaf_scratch(&p);
	let mut mem = MemBuffer::new(req.caller_backed(1));
	let plan = time(|| {
		black_box(b.lu_leaf_plan(black_box(call), ParShape::Seq));
	});
	let scratch = time(|| {
		black_box(b.lu_leaf_scratch(black_box(&p)));
	});
	let check = stack_check(req, MemStack::new(&mut mem));
	let run_once =
		|a: &mut Mat<T>, t: &mut [usize], mem: &mut MemBuffer, p: &_| {
			black_box(b.lu_leaf_run(
				p,
				a.as_mut(),
				0,
				s,
				t,
				Par::Seq,
				MemStack::new(mem),
			));
		};
	let runs = time(|| run_once(&mut a, &mut trans, &mut mem, black_box(&p)));
	let nested_once = |a: &mut Mat<T>, t: &mut [usize], mem: &mut MemBuffer| {
		let p = b.lu_leaf_plan(black_box(call), ParShape::Seq);
		run_once(a, t, mem, &p)
	};
	let nested = time(|| nested_once(&mut a, &mut trans, &mut mem));
	let nested_counts = counts(|| nested_once(&mut a, &mut trans, &mut mem));
	let entry_once = |a: &mut Mat<T>, t: &mut [usize]| {
		black_box(lu_leaf(&b, a.as_mut(), 0, s, t));
	};
	let entry = time(|| entry_once(&mut a, &mut trans));
	let entry_counts = counts(|| entry_once(&mut a, &mut trans));
	assert!(
		trans.iter().all(|&t| t == 0),
		"the identity needs no transposition"
	);
	run.record(
		"lu_leaf",
		dtype,
		(s, s, s),
		plan,
		scratch,
		check,
		runs,
		(nested, nested_counts),
		(entry, entry_counts),
	);
}

fn potrf<T: ComplexField>(run: &Run, dtype: &str, s: usize)
where
	NativeBackend: Backend<T>,
{
	let b = NativeBackend;
	// the identity is its own Cholesky factor
	let mut a = identity::<T>(s);
	let call = PotrfLeafCall::new(s, 1, a.col_stride());
	let p = b.potrf_leaf_plan(call, ParShape::Seq);
	let req = b.potrf_leaf_scratch(&p);
	let mut mem = MemBuffer::new(req.caller_backed(1));
	let plan = time(|| {
		black_box(b.potrf_leaf_plan(black_box(call), ParShape::Seq));
	});
	let scratch = time(|| {
		black_box(b.potrf_leaf_scratch(black_box(&p)));
	});
	let check = stack_check(req, MemStack::new(&mut mem));
	let run_once = |a: &mut Mat<T>, mem: &mut MemBuffer, p: &_| {
		black_box(b.potrf_leaf_run(
			p,
			a.as_mut(),
			Default::default(),
			Par::Seq,
			MemStack::new(mem),
		))
		.expect("positive definite");
	};
	let runs = time(|| run_once(&mut a, &mut mem, black_box(&p)));
	let nested_once = |a: &mut Mat<T>, mem: &mut MemBuffer| {
		let p = b.potrf_leaf_plan(black_box(call), ParShape::Seq);
		run_once(a, mem, &p)
	};
	let nested = time(|| nested_once(&mut a, &mut mem));
	let nested_counts = counts(|| nested_once(&mut a, &mut mem));
	let entry_once = |a: &mut Mat<T>| {
		black_box(potrf_leaf(&b, a.as_mut(), Default::default()))
			.expect("positive definite");
	};
	let entry = time(|| entry_once(&mut a));
	let entry_counts = counts(|| entry_once(&mut a));
	run.record(
		"potrf_leaf",
		dtype,
		(s, s, s),
		plan,
		scratch,
		check,
		runs,
		(nested, nested_counts),
		(entry, entry_counts),
	);
}

/// The orders of the drivers: the tiny orders of the primitives, then those of the #83 table
/// where the fixed cost still shows.
const DRIVER_ORDERS: [usize; 10] = [1, 2, 4, 8, 16, 32, 64, 128, 192, 256];

/// The Cholesky (`llt`) and LU (`lu`) drivers of `colmat-lapack` on an identity of order `s`
/// (its own factor, with no transposition). With `counts_only`, one call of the entry is counted
/// and nothing is timed.
fn drivers<T: ComplexField>(run: &Run, dtype: &str, s: usize, counts_only: bool)
where
	NativeBackend: Backend<T>,
{
	let b = NativeBackend;
	let shape = (s, s, s);
	let parts = |driver: &str, plan: Sample, pair: (Sample, Sample, Sample)| {
		let (entry, with_plan, saved) = pair;
		for (part, t) in [
			("plan", &plan),
			("entry", &entry),
			("with_plan", &with_plan),
			("saved", &saved),
		] {
			run.print(driver, dtype, shape, part, Some(t), t.median(), None);
		}
	};

	// both paths on the same matrix and stack, so that only the path differs
	let a = core::cell::RefCell::new(identity::<T>(s));
	let cs = a.borrow().col_stride();
	// one stack sized for both drivers, from their own scratch bounds (#106)
	let llt_req = colmat_lapack::cholesky::llt_in_place_scratch::<
		T,
		NativeBackend,
	>(&b, s, cs, ParShape::Seq);
	let lu_req = colmat_lapack::lu::lu_in_place_scratch::<T, NativeBackend>(
		&b,
		s,
		s,
		cs,
		ParShape::Seq,
	);
	let mem = core::cell::RefCell::new(MemBuffer::new(
		llt_req.caller_backed(1).or(lu_req.caller_backed(1)),
	));
	let llt_once = || {
		black_box(llt_in_place(
			&b,
			a.borrow_mut().as_mut(),
			Default::default(),
			Par::Seq,
			MemStack::new(&mut mem.borrow_mut()),
		))
		.expect("the identity is positive definite");
	};
	if counts_only {
		run.print("llt", dtype, shape, "counts", None, 0.0, counts(llt_once));
	} else {
		let new = || {
			LltPlan::new::<T, _>(&b, black_box(s), black_box(cs), ParShape::Seq)
		};
		let plan = new();
		let with_plan = || {
			black_box(llt_in_place_with_plan(
				&b,
				black_box(&plan),
				a.borrow_mut().as_mut(),
				Default::default(),
				Par::Seq,
				MemStack::new(&mut mem.borrow_mut()),
			))
			.expect("the identity is positive definite");
		};
		let build = time(|| {
			black_box(new());
		});
		parts("llt", build, time_pair(llt_once, with_plan));
	}

	let perms = core::cell::RefCell::new((vec![0usize; s], vec![0usize; s]));
	let lu_once = || {
		let (perm, perm_inv) = &mut *perms.borrow_mut();
		black_box(lu_in_place(
			&b,
			a.borrow_mut().as_mut(),
			perm,
			perm_inv,
			Par::Seq,
			MemStack::new(&mut mem.borrow_mut()),
		));
	};
	if counts_only {
		run.print("lu", dtype, shape, "counts", None, 0.0, counts(lu_once));
	} else {
		let new = || {
			LuPlan::new::<T, _>(
				&b,
				black_box(s),
				black_box(s),
				black_box(cs),
				ParShape::Seq,
			)
		};
		let plan = new();
		let with_plan = || {
			let (perm, perm_inv) = &mut *perms.borrow_mut();
			black_box(lu_in_place_with_plan(
				&b,
				black_box(&plan),
				a.borrow_mut().as_mut(),
				perm,
				perm_inv,
				Par::Seq,
				MemStack::new(&mut mem.borrow_mut()),
			));
		};
		let build = time(|| {
			black_box(new());
		});
		parts("lu", build, time_pair(lu_once, with_plan));
	}
}

fn all<T: ComplexField>(run: &Run, dtype: &str)
where
	NativeBackend: Backend<T>,
{
	for s in ORDERS {
		gemm::<T>(run, dtype, s);
		gemmt::<T>(run, dtype, s);
		trsm::<T>(run, dtype, s);
		swap::<T>(run, dtype, s);
		leaf::<T>(run, dtype, s);
		potrf::<T>(run, dtype, s);
	}
	for s in DRIVER_ORDERS {
		drivers::<T>(run, dtype, s, false);
	}
}

fn main() {
	let run = Run::new();
	// `F2_COUNTS=1` with `probe-counters`: the drivers' counts, for `probes/f2/predict.sh`
	if std::env::var_os("F2_COUNTS").is_some() {
		if !cfg!(feature = "probe-counters") {
			eprintln!("F2_COUNTS needs --features probe-counters");
			std::process::exit(2);
		}
		for s in DRIVER_ORDERS {
			drivers::<f64>(&run, "f64", s, true);
			drivers::<c64>(&run, "c64", s, true);
		}
		return;
	}
	// one untimed pass, so that the first records do not pay for cold code and pages
	{
		let quiet = Run {
			host: String::new(),
			revision: String::new(),
			silent: true,
		};
		all::<f64>(&quiet, "f64");
		all::<c64>(&quiet, "c64");
	}
	all::<f64>(&run, "f64");
	all::<c64>(&run, "c64");
}
