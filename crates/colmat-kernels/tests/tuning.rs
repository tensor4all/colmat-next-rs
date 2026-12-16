//! Integration tests for `COLMAT_FORCE_KERNEL` on [`NativeBackend`] (#101): set, unset,
//! invalid env vars, `trace-plans` visibility, and numerical agreement on fixed inputs.
#![cfg(all(feature = "tuning", feature = "trace-plans"))]

use colmat_base::{Accum, Conj, Mat, Par, ParShape, c64};
use colmat_kernels::{GemmPath, GemmPlan, GemmtPath, GemmtPlan, NativeBackend};
use colmat_primitives::gemmt::{
	Triangle, gemmt, gemmt_scratch, gemmt_with_scratch,
};
use colmat_primitives::lu::{LuLeafPlan, lu_leaf};
use colmat_primitives::matmul::{matmul, matmul_scratch, matmul_with_scratch};
use colmat_primitives::potrf::{LeafPlan, Regularization, potrf_leaf};
use colmat_primitives::trace::{Primitive, record};
use colmat_primitives::trsm::{SolvePlan, Triangular, trsm};
use colmat_primitives::tuning::{
	ENV_FORCE_KERNEL, GemmKernel, GemmtKernel, LuLeafKernel, PotrfLeafKernel,
	SwapRowsKernel, TrsmKernel, TuningConfig, with_config,
};
use colmat_primitives::{Backend, GenericBackend, SwapRowsCall};
use dyn_stack::{MemBuffer, MemStack};

fn fixed_mat(m: usize, n: usize, seed: usize) -> Mat<f64> {
	Mat::from_fn(m, n, |i, j| {
		(((i * 7 + j * 13 + seed * 3) % 29) as f64 - 14.0) / 14.0
	})
}

fn reference_gemm(a: &Mat<f64>, b: &Mat<f64>, alpha: f64) -> Mat<f64> {
	let mut c = Mat::<f64>::zeros(a.nrows(), b.ncols());
	matmul(
		&GenericBackend,
		&mut c,
		Accum::Replace,
		a,
		b,
		alpha,
		Par::Seq,
	);
	c
}

fn max_abs_diff(a: &Mat<f64>, b: &Mat<f64>) -> f64 {
	let mut best = 0.0f64;
	for j in 0..a.ncols() {
		for i in 0..a.nrows() {
			best = best.max((a[(i, j)] - b[(i, j)]).abs());
		}
	}
	best
}

fn max_lower_abs_diff(a: &Mat<f64>, b: &Mat<f64>) -> f64 {
	let mut best = 0.0f64;
	for j in 0..a.ncols() {
		for i in j..a.nrows() {
			best = best.max((a[(i, j)] - b[(i, j)]).abs());
		}
	}
	best
}

/// S2 probe: force every host-supported GEMM kernel on both a small shape (`<= 16^3`) and a
/// medium shape (`> 16^3`), verifying exact `GemmPath` in `trace-plans` and exact numerical
/// agreement on fixed inputs for both `matmul_with_scratch` and `matmul`.
#[test]
fn tuning_gemm_forced_kernels_and_unset_default() {
	let host = colmat_base::host::info();
	let default_packed = if cfg!(miri) {
		GemmPath::Generic
	} else if cfg!(target_arch = "x86_64") && host.avx512f {
		GemmPath::X86Avx512
	} else if cfg!(target_arch = "x86_64") && host.avx2_fma {
		GemmPath::X86Avx2
	} else {
		GemmPath::T4aGemm
	};
	let default_small = if cfg!(miri) {
		GemmPath::Generic
	} else {
		GemmPath::NanoGemm
	};

	let shapes = [(4usize, 4usize, 4usize), (32, 32, 32)];
	for &(m, n, k) in &shapes {
		let a = fixed_mat(m, k, 1);
		let b = fixed_mat(k, n, 2);
		let want = reference_gemm(&a, &b, 1.25);

		// Unset: existing default behaviour unchanged
		let want_default = if m * n * k <= 16 * 16 * 16 {
			default_small
		} else {
			default_packed
		};
		let mut c = Mat::<f64>::zeros(m, n);
		let ((), plans) = with_config(TuningConfig::default(), || {
			record(|| {
				matmul(
					&NativeBackend,
					&mut c,
					Accum::Replace,
					&a,
					&b,
					1.25,
					Par::Seq,
				)
			})
		});
		assert_eq!(plans.len(), 1);
		assert_eq!(plans[0].primitive(), Primitive::Gemm);
		assert_eq!(plans[0].plan::<GemmPlan>().unwrap().path(), want_default);
		assert!(max_abs_diff(&c, &want) < 1e-12);

		// Every candidate supported on this host
		let mut candidates = vec![(GemmKernel::Generic, GemmPath::Generic)];
		if !cfg!(miri) {
			candidates.push((GemmKernel::NanoGemm, GemmPath::NanoGemm));
			candidates.push((GemmKernel::T4aGemm, GemmPath::T4aGemm));
			if cfg!(target_arch = "x86_64") && host.avx2_fma {
				candidates.push((GemmKernel::X86Avx2, GemmPath::X86Avx2));
			}
			if cfg!(target_arch = "x86_64") && host.avx512f {
				candidates.push((GemmKernel::X86Avx512, GemmPath::X86Avx512));
			}
		}

		for (kern, expected_path) in candidates {
			let cfg = TuningConfig {
				gemm: Some(kern),
				..TuningConfig::default()
			};
			// Both allocating entry and stack entry
			for stacked in [false, true] {
				let mut out = Mat::<f64>::zeros(m, n);
				let ((), plans) = with_config(cfg, || {
					if stacked {
						let mut buf = MemBuffer::new(
							matmul_scratch::<f64, _>(
								&NativeBackend,
								m,
								n,
								k,
								ParShape::Seq,
							)
							.caller_backed(1),
						);
						record(|| {
							matmul_with_scratch(
								&NativeBackend,
								&mut out,
								Accum::Replace,
								&a,
								Conj::No,
								&b,
								Conj::No,
								1.25,
								Par::Seq,
								MemStack::new(&mut buf),
							)
						})
					} else {
						record(|| {
							matmul(
								&NativeBackend,
								&mut out,
								Accum::Replace,
								&a,
								&b,
								1.25,
								Par::Seq,
							)
						})
					}
				});
				assert_eq!(plans.len(), 1);
				assert_eq!(plans[0].primitive(), Primitive::Gemm);
				let plan = plans[0].plan::<GemmPlan>().unwrap();
				assert_eq!(
					plan.path(),
					expected_path,
					"{m}x{n}x{k} stacked={stacked} forced={kern:?}"
				);
				assert!(
					max_abs_diff(&out, &want) < 1e-12,
					"{m}x{n}x{k} stacked={stacked} forced={kern:?}"
				);
			}
		}
	}
}

/// Forced GEMMT kernels (`recursive`, `x86_avx2`, `x86_avx512`) and combined `gemmt` + `gemm`
/// override, verified through `trace-plans` and fixed-input numerical comparison.
#[test]
fn tuning_gemmt_forced_kernels_and_unset_default() {
	let host = colmat_base::host::info();
	let (n, k) = (32usize, 16usize);
	let a = fixed_mat(n, k, 3);
	let b = fixed_mat(k, n, 4);
	let mut want = Mat::<f64>::zeros(n, n);
	gemmt(
		&GenericBackend,
		&mut want,
		Triangle::Lower,
		Accum::Replace,
		&a,
		&b,
		1.0,
		Par::Seq,
	);

	let default_path = if cfg!(miri) {
		GemmtPath::Recursive
	} else if cfg!(target_arch = "x86_64") && host.avx512f {
		GemmtPath::X86Avx512
	} else if cfg!(target_arch = "x86_64") && host.avx2_fma {
		GemmtPath::X86Avx2
	} else {
		GemmtPath::Recursive
	};

	// Unset: default path unchanged
	let mut c = Mat::<f64>::zeros(n, n);
	let ((), plans) = with_config(TuningConfig::default(), || {
		record(|| {
			gemmt(
				&NativeBackend,
				&mut c,
				Triangle::Lower,
				Accum::Replace,
				&a,
				&b,
				1.0,
				Par::Seq,
			)
		})
	});
	assert_eq!(plans[0].primitive(), Primitive::Gemmt);
	assert_eq!(plans[0].plan::<GemmtPlan>().unwrap().path(), default_path);
	assert!(max_lower_abs_diff(&c, &want) < 1e-12);

	// Forced Recursive + forced Gemm Generic: nested GEMM calls use Generic too
	let cfg = TuningConfig {
		gemm: Some(GemmKernel::Generic),
		gemmt: Some(GemmtKernel::Recursive),
		..TuningConfig::default()
	};
	let mut out = Mat::<f64>::zeros(n, n);
	let ((), plans) = with_config(cfg, || {
		let mut buf = MemBuffer::new(
			gemmt_scratch::<f64, _>(&NativeBackend, n, k, false, ParShape::Seq)
				.caller_backed(1),
		);
		record(|| {
			gemmt_with_scratch(
				&NativeBackend,
				&mut out,
				Triangle::Lower,
				Accum::Replace,
				&a,
				Conj::No,
				&b,
				Conj::No,
				1.0,
				Par::Seq,
				MemStack::new(&mut buf),
			)
		})
	});
	assert_eq!(plans[0].primitive(), Primitive::Gemmt);
	assert_eq!(
		plans[0].plan::<GemmtPlan>().unwrap().path(),
		GemmtPath::Recursive
	);
	assert!(plans.len() > 1);
	for p in &plans[1..] {
		assert_eq!(p.primitive(), Primitive::Gemm);
		assert_eq!(p.plan::<GemmPlan>().unwrap().path(), GemmPath::Generic);
	}
	assert!(max_lower_abs_diff(&out, &want) < 1e-12);

	if !cfg!(miri) && cfg!(target_arch = "x86_64") && host.avx2_fma {
		let mut out = Mat::<f64>::zeros(n, n);
		let ((), plans) = with_config(
			TuningConfig {
				gemmt: Some(GemmtKernel::X86Avx2),
				..TuningConfig::default()
			},
			|| {
				record(|| {
					gemmt(
						&NativeBackend,
						&mut out,
						Triangle::Lower,
						Accum::Replace,
						&a,
						&b,
						1.0,
						Par::Seq,
					)
				})
			},
		);
		assert_eq!(plans.len(), 1);
		assert_eq!(
			plans[0].plan::<GemmtPlan>().unwrap().path(),
			GemmtPath::X86Avx2
		);
		assert!(max_lower_abs_diff(&out, &want) < 1e-12);
	}
}

/// Forced `trsm`, `potrf_leaf`, `lu_leaf`, and `swap_rows` overrides on `NativeBackend`.
#[test]
fn tuning_trsm_potrf_lu_and_swap_overrides() {
	// trsm: aliased 4 KiB stride (ld = 512 f64) stages by default, disabled by InPlace
	let (n, k, ld) = (32usize, 32usize, 512usize);
	let tri = Mat::<f64>::from_fn(n, n, |i, j| {
		if i == j {
			3.0
		} else if i > j {
			0.02 * ((i + j) % 7) as f64
		} else {
			0.0
		}
	});
	let rhs_init = Mat::<f64>::from_fn(ld, k, |i, j| (i + 3 * j) as f64 * 0.1);
	let run_trsm = |cfg: TuningConfig| {
		let mut x = rhs_init.clone();
		let ((), plans) = with_config(cfg, || {
			record(|| {
				trsm(
					&NativeBackend,
					&tri,
					Triangular::Lower,
					x.as_mut().subrows_mut(0, n),
					Par::Seq,
				)
			})
		});
		let plan = *plans[0].plan::<SolvePlan>().unwrap();
		(plan, x.as_ref().subrows(0, n).to_owned())
	};
	let (p_def, x_def) = run_trsm(TuningConfig::default());
	let (p_in_place, x_in_place) = run_trsm(TuningConfig {
		trsm: Some(TrsmKernel::InPlace),
		..TuningConfig::default()
	});
	let (p_staged, x_staged) = run_trsm(TuningConfig {
		trsm: Some(TrsmKernel::Staged),
		..TuningConfig::default()
	});
	assert!(p_def.stages());
	assert!(!p_in_place.stages());
	assert!(p_staged.stages());
	assert_eq!(x_def, x_in_place);
	assert_eq!(x_def, x_staged);

	// potrf_leaf: default Simd vs forced Scalar on fixed SPD matrix
	let spd = Mat::<f64>::from_fn(16, 16, |i, j| {
		if i == j {
			20.0 + i as f64
		} else {
			0.05 / (1 + i.abs_diff(j)) as f64
		}
	});
	let run_potrf = |cfg: TuningConfig| {
		let mut a = spd.clone();
		let (res, plans) = with_config(cfg, || {
			record(|| {
				potrf_leaf(
					&NativeBackend,
					a.as_mut().as_dyn_stride_mut(),
					Regularization::default(),
				)
			})
		});
		res.unwrap();
		let plan = *plans[0].plan::<LeafPlan>().unwrap();
		(plan, a)
	};
	let (pl_def, l_def) = run_potrf(TuningConfig::default());
	let (pl_scalar, l_scalar) = run_potrf(TuningConfig {
		potrf_leaf: Some(PotrfLeafKernel::Scalar),
		..TuningConfig::default()
	});
	assert_eq!(pl_def.kernel(), PotrfLeafKernel::Simd);
	assert_eq!(pl_scalar.kernel(), PotrfLeafKernel::Scalar);
	assert!(max_lower_abs_diff(&l_def, &l_scalar) < 1e-13);

	// lu_leaf: f64 defaults to Simd, forced Scalar matches bit-for-bit; c64 stays Scalar
	let mat = fixed_mat(20, 8, 5);
	let run_lu_leaf = |cfg: TuningConfig| {
		let mut a = mat.clone();
		let mut trans = vec![0usize; 8];
		let (count, plans) = with_config(cfg, || {
			record(|| {
				lu_leaf(
					&NativeBackend,
					a.as_mut().as_dyn_stride_mut(),
					0,
					8,
					&mut trans,
				)
			})
		});
		let plan = *plans[0].plan::<LuLeafPlan>().unwrap();
		(plan, count, trans, a)
	};
	let (lu_def, c_def, t_def, a_def) = run_lu_leaf(TuningConfig::default());
	let (lu_sc, c_sc, t_sc, a_sc) = run_lu_leaf(TuningConfig {
		lu_leaf: Some(LuLeafKernel::Scalar),
		..TuningConfig::default()
	});
	assert_eq!(lu_def.kernel(), LuLeafKernel::Simd);
	assert_eq!(lu_sc.kernel(), LuLeafKernel::Scalar);
	assert_eq!(c_def, c_sc);
	assert_eq!(t_def, t_sc);
	assert_eq!(a_def, a_sc);

	let mut cmat = Mat::<c64>::from_fn(12, 4, |i, j| {
		c64::new((i + 2 * j) as f64, (i as f64) - (j as f64))
	});
	let mut ctrans = vec![0usize; 4];
	let (_, cplans) = with_config(
		TuningConfig {
			lu_leaf: Some(LuLeafKernel::Simd),
			..TuningConfig::default()
		},
		|| {
			record(|| {
				lu_leaf(
					&NativeBackend,
					cmat.as_mut().as_dyn_stride_mut(),
					0,
					4,
					&mut ctrans,
				)
			})
		},
	);
	assert_eq!(
		cplans[0].plan::<LuLeafPlan>().unwrap().kernel(),
		LuLeafKernel::Scalar
	);

	// swap_rows: Default kernel accepted
	let mut smat = fixed_mat(8, 4, 9);
	let trans = [2usize, 1, 0, 3];
	let ((), splans) = with_config(
		TuningConfig {
			swap_rows: Some(SwapRowsKernel::Default),
			..TuningConfig::default()
		},
		|| {
			let call = SwapRowsCall::new(8, 4, 4, 1, smat.col_stride());
			let plan = Backend::<f64>::swap_rows_plan(
				&NativeBackend,
				call,
				ParShape::Seq,
			);
			let mut empty = [];
			record(|| {
				Backend::<f64>::swap_rows_run(
					&NativeBackend,
					&plan,
					smat.as_mut().as_dyn_stride_mut(),
					&trans,
					Par::Seq,
					MemStack::new(&mut empty),
				)
			})
		},
	);
	assert_eq!(splans.len(), 1);
	assert_eq!(splans[0].primitive(), Primitive::SwapRows);
}

/// Child-process helper driven by `tuning_env_var_end_to_end` to exercise real OS environment
/// variables through the single `OnceLock` entry point without mutating env vars in-process.
#[cfg(not(miri))]
#[test]
#[ignore = "child harness invoked by tuning_env_var_end_to_end"]
fn tuning_env_child() {
	let mode = std::env::var("COLMAT_TEST_MODE").expect("COLMAT_TEST_MODE");
	let a = fixed_mat(24, 24, 11);
	let b = fixed_mat(24, 24, 12);
	let mut c = Mat::<f64>::zeros(24, 24);
	let ((), plans) = record(|| {
		matmul(
			&NativeBackend,
			&mut c,
			Accum::Replace,
			&a,
			&b,
			1.0,
			Par::Seq,
		);
	});
	let gemm_path = plans[0].plan::<GemmPlan>().unwrap().path();
	match mode.as_str() {
		"unset" => {
			let host = colmat_base::host::info();
			let want = if cfg!(target_arch = "x86_64") && host.avx512f {
				GemmPath::X86Avx512
			} else if cfg!(target_arch = "x86_64") && host.avx2_fma {
				GemmPath::X86Avx2
			} else {
				GemmPath::T4aGemm
			};
			assert_eq!(gemm_path, want);
		},
		"set" => {
			assert_eq!(gemm_path, GemmPath::T4aGemm);
			let mut g = Mat::<f64>::zeros(24, 24);
			let ((), gplans) = record(|| {
				gemmt(
					&NativeBackend,
					&mut g,
					Triangle::Lower,
					Accum::Replace,
					&a,
					&b,
					1.0,
					Par::Seq,
				);
			});
			assert_eq!(
				gplans[0].plan::<GemmtPlan>().unwrap().path(),
				GemmtPath::Recursive
			);
			assert!(gplans[1..].iter().all(|p| {
				p.plan::<GemmPlan>().unwrap().path() == GemmPath::T4aGemm
			}));
		},
		"invalid" => {
			panic!("invalid env var should have panicked during matmul")
		},
		other => panic!("unexpected mode {other}"),
	}
}

/// End-to-end test of real OS environment variables (`COLMAT_FORCE_KERNEL`) for unset, valid
/// set, and invalid values via child processes.
#[cfg(not(miri))]
#[test]
fn tuning_env_var_end_to_end() {
	let exe = std::env::current_exe().unwrap();
	let run_child = |mode: &str, force: Option<&str>| {
		let mut cmd = std::process::Command::new(&exe);
		cmd.args(["--exact", "tuning_env_child", "--ignored", "--nocapture"])
			.env("COLMAT_TEST_MODE", mode)
			.env_remove(ENV_FORCE_KERNEL)
			.env_remove("COLMAT_LLT_LEAF")
			.env_remove("COLMAT_LLT_BLOCK")
			.env_remove("COLMAT_LU_LEAF")
			.env_remove("COLMAT_LU_LOOKAHEAD_PANEL")
			.env_remove("COLMAT_LU_LOOKAHEAD_MIN_WIDTH");
		if let Some(val) = force {
			cmd.env(ENV_FORCE_KERNEL, val);
		}
		cmd.output().unwrap()
	};

	let unset = run_child("unset", None);
	assert!(
		unset.status.success(),
		"unset failed:\nstdout: {}\nstderr: {}",
		String::from_utf8_lossy(&unset.stdout),
		String::from_utf8_lossy(&unset.stderr),
	);

	let set = run_child("set", Some("gemm:t4a_gemm,gemmt:recursive"));
	assert!(
		set.status.success(),
		"set failed:\nstdout: {}\nstderr: {}",
		String::from_utf8_lossy(&set.stdout),
		String::from_utf8_lossy(&set.stderr),
	);

	let invalid = run_child("invalid", Some("gemm:not_a_kernel"));
	assert!(
		!invalid.status.success(),
		"invalid value was silently ignored"
	);
	let combined = format!(
		"{}{}",
		String::from_utf8_lossy(&invalid.stdout),
		String::from_utf8_lossy(&invalid.stderr),
	);
	assert!(
		combined.contains(ENV_FORCE_KERNEL)
			&& combined.contains("unknown kernel 'not_a_kernel'"),
		"missing diagnostic for invalid COLMAT_FORCE_KERNEL:\n{combined}"
	);
}
