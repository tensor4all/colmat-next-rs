//! Facade smoke test for `colmat_core::tuning` + `colmat_core::trace`: an S2 GEMM sweep
//! across size buckets from one binary (#101).
#![cfg(all(feature = "tuning", feature = "trace-plans"))]

use colmat_core::linalg::matmul::matmul;
use colmat_core::trace::{Primitive, record};
use colmat_core::tuning::{GemmKernel, TuningConfig, with_config};
use colmat_core::{Accum, GemmPath, GemmPlan, Mat, Par};

#[test]
fn tuning_s2_gemm_sweep_through_core_facade() {
	let buckets: &[(usize, usize, usize)] = if cfg!(miri) {
		&[(4, 4, 4)]
	} else {
		&[(4, 4, 4), (24, 24, 24)]
	};
	let mut candidates = vec![(GemmKernel::Generic, GemmPath::Generic)];
	if !cfg!(miri) {
		candidates.push((GemmKernel::NanoGemm, GemmPath::NanoGemm));
		candidates.push((GemmKernel::T4aGemm, GemmPath::T4aGemm));
	}
	for &(m, n, k) in buckets {
		let a = Mat::<f64>::from_fn(m, k, |i, j| ((i + 2 * j) % 11) as f64);
		let b = Mat::<f64>::from_fn(k, n, |i, j| ((3 * i + j) % 13) as f64);
		let mut baseline = Mat::<f64>::zeros(m, n);
		with_config(TuningConfig::default(), || {
			matmul(&mut baseline, Accum::Replace, &a, &b, 1.0, Par::Seq);
		});
		for &(kern, want_path) in &candidates {
			let mut c = Mat::<f64>::zeros(m, n);
			let ((), plans) = with_config(
				TuningConfig {
					gemm: Some(kern),
					..TuningConfig::default()
				},
				|| {
					record(|| {
						matmul(&mut c, Accum::Replace, &a, &b, 1.0, Par::Seq);
					})
				},
			);
			assert_eq!(plans.len(), 1);
			assert_eq!(plans[0].primitive(), Primitive::Gemm);
			assert_eq!(plans[0].plan::<GemmPlan>().unwrap().path(), want_path);
			for j in 0..n {
				for i in 0..m {
					assert!((c[(i, j)] - baseline[(i, j)]).abs() < 1e-11);
				}
			}
		}
	}
}
