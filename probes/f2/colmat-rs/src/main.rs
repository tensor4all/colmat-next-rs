//! The colmat-rs side of F2 (#100): the time of one call of colmat-rs's public entries that match
//! the primitives `crates/colmat-core/examples/f2_per_call.rs` times, at the same tiny orders on
//! one thread, with the same operands and the same timing. Prints the `entry` records of that
//! example's schema, with `"library":"colmat-rs"`. Keep `ORDERS`, `DRIVER_ORDERS`, `REPS`, `TARGET`, `time` and
//! the operands in step with it.
//!
//! - `gemm`: `linalg::matmul::matmul`;
//! - `gemmt`: `linalg::matmul::triangular::matmul` on the lower triangle of `dst`;
//! - `trsm`: `linalg::triangular_solve::solve_lower_triangular_in_place`;
//! - `swap_rows`: `perm::swap_rows_idx` of row `j` with row `j + 1`, for each `j` (colmat-rs has
//!   no entry for a sequence of transpositions; its LU applies them inside the leaf);
//! - `llt` and `lu`, at `DRIVER_ORDERS`: `linalg::cholesky::llt::factor::cholesky_in_place` and
//!   `linalg::lu::partial_pivoting::factor::lu_in_place` (colmat-rs has no public LU leaf).

use colmat::c64;
use colmat::dyn_stack::{MemBuffer, MemStack, StackReq};
use colmat::linalg::cholesky::llt::factor::cholesky_in_place;
use colmat::linalg::lu::partial_pivoting::factor::lu_in_place;
use colmat::linalg::matmul::matmul;
use colmat::linalg::matmul::triangular::{
	BlockStructure, matmul as triangular_matmul,
};
use colmat::linalg::triangular_solve::solve_lower_triangular_in_place;
use colmat::perm::swap_rows_idx;
use colmat::traits::ComplexField;
use colmat::{Accum, Mat, Par};
use core::hint::black_box;
use std::time::{Duration, Instant};

const ORDERS: [usize; 6] = [1, 2, 4, 8, 16, 32];
const DRIVER_ORDERS: [usize; 10] = [1, 2, 4, 8, 16, 32, 64, 128, 192, 256];
const REPS: usize = 21;
const TARGET: Duration = Duration::from_millis(2);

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
}

fn time(mut f: impl FnMut()) -> Sample {
	let mut iters = 1u64;
	loop {
		let start = Instant::now();
		for _ in 0..iters {
			f();
		}
		let took = start.elapsed();
		if took >= TARGET / 4 {
			let per = took.as_secs_f64() / iters as f64;
			iters = ((TARGET.as_secs_f64() / per) as u64).max(1);
			break;
		}
		// a call that does nothing (`swap_rows` at order 1) must not double forever
		if iters >= 1 << 30 {
			break;
		}
		iters *= 2;
	}
	let mut per_call: Vec<f64> = (0..REPS)
		.map(|_| {
			let start = Instant::now();
			for _ in 0..iters {
				f();
			}
			start.elapsed().as_nanos() as f64 / iters as f64
		})
		.collect();
	per_call.sort_by(f64::total_cmp);
	Sample {
		per_call,
		calls: iters * REPS as u64,
	}
}

fn print(
	silent: bool,
	revision: &str,
	primitive: &str,
	dtype: &str,
	s: usize,
	t: &Sample,
) {
	if silent {
		return;
	}
	let reps: Vec<String> =
		t.per_call.iter().map(|x| format!("{x:.2}")).collect();
	println!(
		r#"{{"schema":"colmat-tune/1","class":"F","probe":"F2","library":"colmat-rs","revision":"{revision}","host":{{"arch":"{}","os":"{}"}},"primitive":"{primitive}","dtype":"{dtype}","m":{s},"n":{s},"k":{s},"layout_class":"col_major","width":1,"part":"entry","median_ns":{:.2},"q1_ns":{:.2},"q3_ns":{:.2},"min_ns":{:.2},"rep_ns":[{}],"samples":{},"order":"sequential"}}"#,
		std::env::consts::ARCH,
		std::env::consts::OS,
		t.at(0.5),
		t.at(0.25),
		t.at(0.75),
		t.per_call[0],
		reps.join(","),
		t.calls,
	);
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

fn all<T: ComplexField>(silent: bool, revision: &str, dtype: &str) {
	for s in ORDERS {
		let a = identity::<T>(s);
		let mut c = identity::<T>(s);
		let t = time(|| {
			matmul(
				c.as_mut(),
				Accum::Replace,
				a.as_ref(),
				a.as_ref(),
				T::one_impl(),
				Par::Seq,
			)
		});
		print(silent, revision, "gemm", dtype, s, &t);

		let t = time(|| {
			triangular_matmul(
				c.as_mut(),
				BlockStructure::TriangularLower,
				Accum::Replace,
				a.as_ref(),
				BlockStructure::Rectangular,
				a.as_ref(),
				BlockStructure::Rectangular,
				T::one_impl(),
				Par::Seq,
			)
		});
		print(silent, revision, "gemmt", dtype, s, &t);

		let mut x = identity::<T>(s);
		let t = time(|| {
			solve_lower_triangular_in_place(a.as_ref(), x.as_mut(), Par::Seq)
		});
		print(silent, revision, "trsm", dtype, s, &t);

		let mut m = identity::<T>(s);
		let t = time(|| {
			for j in 0..s.saturating_sub(1) {
				swap_rows_idx(m.as_mut(), j, j + 1);
			}
		});
		print(silent, revision, "swap_rows", dtype, s, &t);
	}
	for s in DRIVER_ORDERS {
		let mut a = identity::<T>(s);
		let mut mem = MemBuffer::new(StackReq::new_aligned::<u8>(4 << 20, 128));
		let t = time(|| {
			black_box(cholesky_in_place(
				a.as_mut(),
				Default::default(),
				Par::Seq,
				MemStack::new(&mut mem),
				Default::default(),
			))
			.expect("the identity is positive definite");
		});
		print(silent, revision, "llt", dtype, s, &t);

		let mut l = identity::<T>(s);
		let mut perm = vec![0usize; s];
		let mut perm_inv = vec![0usize; s];
		let t = time(|| {
			black_box(lu_in_place(
				l.as_mut(),
				&mut perm,
				&mut perm_inv,
				Par::Seq,
				MemStack::new(&mut mem),
				Default::default(),
			));
		});
		print(silent, revision, "lu", dtype, s, &t);
	}
}

fn main() {
	let revision = std::env::var("F2_REVISION").unwrap_or_default();
	// one untimed pass, as the example of this repository
	all::<f64>(true, &revision, "f64");
	all::<c64>(true, &revision, "c64");
	all::<f64>(false, &revision, "f64");
	all::<c64>(false, &revision, "c64");
}
