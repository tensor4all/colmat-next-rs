use super::*;
use alloc::string::ToString;

const X86_AVX512: HostCaps = HostCaps {
	x86_64: true,
	avx2_fma: true,
	avx512f: true,
	miri: false,
};

const X86_AVX2_ONLY: HostCaps = HostCaps {
	x86_64: true,
	avx2_fma: true,
	avx512f: false,
	miri: false,
};

const X86_SCALAR: HostCaps = HostCaps {
	x86_64: true,
	avx2_fma: false,
	avx512f: false,
	miri: false,
};

const AARCH64: HostCaps = HostCaps {
	x86_64: false,
	avx2_fma: false,
	avx512f: false,
	miri: false,
};

const MIRI_HOST: HostCaps = HostCaps {
	x86_64: true,
	avx2_fma: true,
	avx512f: true,
	miri: true,
};

fn parse_pairs(
	pairs: &[(&str, &str)],
	caps: HostCaps,
) -> Result<TuningConfig, TuningError> {
	TuningConfig::parse_with(
		|var| {
			Ok(pairs
				.iter()
				.find(|&&(k, _)| k == var)
				.map(|&(_, v)| v.to_string()))
		},
		caps,
	)
}

#[test]
fn tuning_unset_returns_default_config() {
	let cfg = parse_pairs(&[], X86_AVX512).unwrap();
	assert_eq!(cfg, TuningConfig::default());
	assert_eq!(cfg.gemm, None);
	assert_eq!(cfg.gemmt, None);
	assert_eq!(cfg.trsm, None);
	assert_eq!(cfg.potrf_leaf, None);
	assert_eq!(cfg.swap_rows, None);
	assert_eq!(cfg.lu_leaf, None);
	assert_eq!(cfg.llt_leaf, None);
	assert_eq!(cfg.llt_block, None);
	assert_eq!(cfg.lu_leaf_width, None);
	assert_eq!(cfg.lu_lookahead_panel, None);
	assert_eq!(cfg.lu_lookahead_min_width, None);
}

#[test]
fn tuning_parses_all_valid_single_and_combined_overrides() {
	for (raw, want) in [
		("gemm:generic", GemmKernel::Generic),
		("gemm:nano_gemm", GemmKernel::NanoGemm),
		("gemm:t4a_gemm", GemmKernel::T4aGemm),
		("gemm:x86_avx2", GemmKernel::X86Avx2),
		("gemm:x86_avx512", GemmKernel::X86Avx512),
	] {
		let cfg = parse_pairs(&[(ENV_FORCE_KERNEL, raw)], X86_AVX512).unwrap();
		assert_eq!(cfg.gemm, Some(want), "input {raw}");
		assert_eq!(want.to_string(), want.as_str());
	}

	for (raw, want) in [
		("gemmt:recursive", GemmtKernel::Recursive),
		("gemmt:x86_avx2", GemmtKernel::X86Avx2),
		("gemmt:x86_avx512", GemmtKernel::X86Avx512),
	] {
		let cfg = parse_pairs(&[(ENV_FORCE_KERNEL, raw)], X86_AVX512).unwrap();
		assert_eq!(cfg.gemmt, Some(want), "input {raw}");
		assert_eq!(want.to_string(), want.as_str());
	}

	for (raw, want) in [
		("trsm:staged", TrsmKernel::Staged),
		("trsm:in_place", TrsmKernel::InPlace),
	] {
		let cfg = parse_pairs(&[(ENV_FORCE_KERNEL, raw)], AARCH64).unwrap();
		assert_eq!(cfg.trsm, Some(want), "input {raw}");
		assert_eq!(want.to_string(), want.as_str());
	}

	for (raw, want) in [
		("potrf_leaf:simd", PotrfLeafKernel::Simd),
		("potrf_leaf:scalar", PotrfLeafKernel::Scalar),
	] {
		let cfg = parse_pairs(&[(ENV_FORCE_KERNEL, raw)], AARCH64).unwrap();
		assert_eq!(cfg.potrf_leaf, Some(want), "input {raw}");
		assert_eq!(want.to_string(), want.as_str());
	}

	let cfg = parse_pairs(&[(ENV_FORCE_KERNEL, "swap_rows:default")], AARCH64)
		.unwrap();
	assert_eq!(cfg.swap_rows, Some(SwapRowsKernel::Default));
	assert_eq!(SwapRowsKernel::Default.to_string(), "default");

	for (raw, want) in [
		("lu_leaf:simd", LuLeafKernel::Simd),
		("lu_leaf:scalar", LuLeafKernel::Scalar),
	] {
		let cfg = parse_pairs(&[(ENV_FORCE_KERNEL, raw)], AARCH64).unwrap();
		assert_eq!(cfg.lu_leaf, Some(want), "input {raw}");
		assert_eq!(want.to_string(), want.as_str());
	}

	// All env vars set together
	let cfg = parse_pairs(
		&[
			(
				ENV_FORCE_KERNEL,
				"gemm:t4a_gemm,gemmt:recursive,trsm:in_place,potrf_leaf:scalar,swap_rows:default,lu_leaf:scalar",
			),
			(ENV_LLT_LEAF, "16"),
			(ENV_LLT_BLOCK, "48"),
			(ENV_LU_LEAF, "12"),
			(ENV_LU_LOOKAHEAD_PANEL, "32"),
			(ENV_LU_LOOKAHEAD_MIN_WIDTH, "6"),
		],
		AARCH64,
	)
	.unwrap();
	assert_eq!(
		cfg,
		TuningConfig {
			gemm: Some(GemmKernel::T4aGemm),
			gemmt: Some(GemmtKernel::Recursive),
			trsm: Some(TrsmKernel::InPlace),
			potrf_leaf: Some(PotrfLeafKernel::Scalar),
			swap_rows: Some(SwapRowsKernel::Default),
			lu_leaf: Some(LuLeafKernel::Scalar),
			llt_leaf: NonZeroUsize::new(16),
			llt_block: NonZeroUsize::new(48),
			lu_leaf_width: NonZeroUsize::new(12),
			lu_lookahead_panel: Some(32),
			lu_lookahead_min_width: NonZeroUsize::new(6),
		}
	);

	// Zero disables LU look-ahead; minimum width 2 is allowed
	let cfg = parse_pairs(
		&[
			(ENV_LU_LOOKAHEAD_PANEL, "0"),
			(ENV_LU_LOOKAHEAD_MIN_WIDTH, "2"),
		],
		AARCH64,
	)
	.unwrap();
	assert_eq!(cfg.lu_lookahead_panel, Some(0));
	assert_eq!(cfg.lu_lookahead_min_width, NonZeroUsize::new(2));
}

#[test]
fn tuning_rejects_invalid_force_kernel_values() {
	assert_eq!(
		parse_pairs(&[(ENV_FORCE_KERNEL, "")], X86_AVX512),
		Err(TuningError::EmptyValue {
			var: ENV_FORCE_KERNEL,
		})
	);

	for bad in [
		"gemm",
		":generic",
		"gemm:",
		"gemm:generic:extra",
		"gemm:generic,",
		",gemm:generic",
		"gemm:generic,bad",
	] {
		let err =
			parse_pairs(&[(ENV_FORCE_KERNEL, bad)], X86_AVX512).expect_err(bad);
		assert!(
			matches!(
				err,
				TuningError::MalformedEntry {
					var: ENV_FORCE_KERNEL,
					..
				}
			),
			"input {bad}: got {err:?}"
		);
		assert!(err.to_string().contains(ENV_FORCE_KERNEL));
	}

	for bad_prim in ["foo", "GEMM", "llt"] {
		let input = alloc::format!("{bad_prim}:generic");
		assert_eq!(
			parse_pairs(&[(ENV_FORCE_KERNEL, &input)], X86_AVX512),
			Err(TuningError::UnknownPrimitive {
				var: ENV_FORCE_KERNEL,
				primitive: bad_prim.into(),
			})
		);
	}

	for (prim, bad_kern, accepted) in [
		(
			"gemm",
			"avx512",
			"generic, nano_gemm, t4a_gemm, x86_avx2, x86_avx512",
		),
		(
			"gemm",
			"GENERIC",
			"generic, nano_gemm, t4a_gemm, x86_avx2, x86_avx512",
		),
		("gemmt", "nano_gemm", "recursive, x86_avx2, x86_avx512"),
		("trsm", "default", "staged, in_place"),
		("potrf_leaf", "generic", "simd, scalar"),
		("swap_rows", "simd", "default"),
		("lu_leaf", "generic", "simd, scalar"),
	] {
		let input = alloc::format!("{prim}:{bad_kern}");
		let err = parse_pairs(&[(ENV_FORCE_KERNEL, &input)], X86_AVX512)
			.expect_err(&input);
		assert_eq!(
			err,
			TuningError::UnknownKernel {
				var: ENV_FORCE_KERNEL,
				primitive: prim,
				kernel: bad_kern.into(),
			}
		);
		let msg = err.to_string();
		assert!(msg.contains(bad_kern), "{msg}");
		assert!(
			msg.contains(&alloc::format!("expected one of: {accepted}")),
			"{input}: diagnostic must name the accepted values: {msg}"
		);
	}

	assert_eq!(
		parse_pairs(
			&[(ENV_FORCE_KERNEL, "gemm:generic,gemm:t4a_gemm")],
			X86_AVX512
		),
		Err(TuningError::DuplicatePrimitive {
			var: ENV_FORCE_KERNEL,
			primitive: "gemm",
		})
	);
	assert_eq!(
		parse_pairs(
			&[(ENV_FORCE_KERNEL, "gemmt:recursive,gemmt:x86_avx2")],
			X86_AVX512
		),
		Err(TuningError::DuplicatePrimitive {
			var: ENV_FORCE_KERNEL,
			primitive: "gemmt",
		})
	);
	assert_eq!(
		parse_pairs(
			&[(ENV_FORCE_KERNEL, "trsm:staged,trsm:in_place")],
			X86_AVX512
		),
		Err(TuningError::DuplicatePrimitive {
			var: ENV_FORCE_KERNEL,
			primitive: "trsm",
		})
	);
	assert_eq!(
		parse_pairs(
			&[(ENV_FORCE_KERNEL, "potrf_leaf:simd,potrf_leaf:scalar")],
			X86_AVX512
		),
		Err(TuningError::DuplicatePrimitive {
			var: ENV_FORCE_KERNEL,
			primitive: "potrf_leaf",
		})
	);
	assert_eq!(
		parse_pairs(
			&[(ENV_FORCE_KERNEL, "swap_rows:default,swap_rows:default")],
			X86_AVX512
		),
		Err(TuningError::DuplicatePrimitive {
			var: ENV_FORCE_KERNEL,
			primitive: "swap_rows",
		})
	);
	assert_eq!(
		parse_pairs(
			&[(ENV_FORCE_KERNEL, "lu_leaf:simd,lu_leaf:scalar")],
			X86_AVX512
		),
		Err(TuningError::DuplicatePrimitive {
			var: ENV_FORCE_KERNEL,
			primitive: "lu_leaf",
		})
	);
}

#[test]
fn tuning_rejects_kernels_unsupported_on_host() {
	// AVX-512 on AVX2-only host
	for (raw, prim, kern) in [
		("gemm:x86_avx512", "gemm", "x86_avx512"),
		("gemmt:x86_avx512", "gemmt", "x86_avx512"),
	] {
		let err = parse_pairs(&[(ENV_FORCE_KERNEL, raw)], X86_AVX2_ONLY)
			.expect_err(raw);
		assert!(
			matches!(
				err,
				TuningError::UnsupportedKernel {
					primitive,
					kernel,
					..
				} if primitive == prim && kernel == kern
			),
			"{raw}: {err:?}"
		);
	}
	// AVX2 succeeds on AVX2-only host
	assert_eq!(
		parse_pairs(&[(ENV_FORCE_KERNEL, "gemm:x86_avx2")], X86_AVX2_ONLY)
			.unwrap()
			.gemm,
		Some(GemmKernel::X86Avx2)
	);
	// AVX2 fails on scalar x86 and on aarch64
	for caps in [X86_SCALAR, AARCH64] {
		for raw in [
			"gemm:x86_avx2",
			"gemm:x86_avx512",
			"gemmt:x86_avx2",
			"gemmt:x86_avx512",
		] {
			let err =
				parse_pairs(&[(ENV_FORCE_KERNEL, raw)], caps).expect_err(raw);
			assert!(
				matches!(err, TuningError::UnsupportedKernel { .. }),
				"{raw} on {caps:?}: {err:?}"
			);
		}
	}
	// Under Miri, native kernels are rejected while generic/recursive succeed
	for raw in [
		"gemm:nano_gemm",
		"gemm:t4a_gemm",
		"gemm:x86_avx2",
		"gemm:x86_avx512",
		"gemmt:x86_avx2",
		"gemmt:x86_avx512",
	] {
		let err =
			parse_pairs(&[(ENV_FORCE_KERNEL, raw)], MIRI_HOST).expect_err(raw);
		assert!(
			matches!(err, TuningError::UnsupportedKernel { .. }),
			"{raw} under Miri: {err:?}"
		);
	}
	let miri_ok = parse_pairs(
		&[(ENV_FORCE_KERNEL, "gemm:generic,gemmt:recursive")],
		MIRI_HOST,
	)
	.unwrap();
	assert_eq!(miri_ok.gemm, Some(GemmKernel::Generic));
	assert_eq!(miri_ok.gemmt, Some(GemmtKernel::Recursive));
}

#[test]
fn tuning_rejects_invalid_driver_constant_values() {
	for var in [ENV_LLT_LEAF, ENV_LLT_BLOCK, ENV_LU_LEAF] {
		assert_eq!(
			parse_pairs(&[(var, "")], AARCH64),
			Err(TuningError::EmptyValue { var })
		);
		for bad in [
			"0",
			"-1",
			"abc",
			" 16",
			"16 ",
			"16.5",
			"99999999999999999999999999999999",
		] {
			let err = parse_pairs(&[(var, bad)], AARCH64).expect_err(bad);
			assert!(
				matches!(err, TuningError::InvalidInt { var: v, .. } if v == var),
				"{var}={bad}: {err:?}"
			);
			assert!(err.to_string().contains(var));
		}
	}

	assert_eq!(
		parse_pairs(&[(ENV_LU_LOOKAHEAD_PANEL, "")], AARCH64),
		Err(TuningError::EmptyValue {
			var: ENV_LU_LOOKAHEAD_PANEL,
		})
	);
	for bad in ["-1", "off", "64 "] {
		assert!(matches!(
			parse_pairs(&[(ENV_LU_LOOKAHEAD_PANEL, bad)], AARCH64),
			Err(TuningError::InvalidInt {
				var: ENV_LU_LOOKAHEAD_PANEL,
				..
			})
		));
	}

	assert_eq!(
		parse_pairs(&[(ENV_LU_LOOKAHEAD_MIN_WIDTH, "")], AARCH64),
		Err(TuningError::EmptyValue {
			var: ENV_LU_LOOKAHEAD_MIN_WIDTH,
		})
	);
	for bad in ["0", "1", "-2", "two", "4 "] {
		assert!(matches!(
			parse_pairs(&[(ENV_LU_LOOKAHEAD_MIN_WIDTH, bad)], AARCH64),
			Err(TuningError::InvalidInt {
				var: ENV_LU_LOOKAHEAD_MIN_WIDTH,
				..
			})
		));
	}

	// Non-UTF-8 error propagated verbatim
	let err = TuningConfig::parse_with(
		|var| {
			if var == ENV_LLT_BLOCK {
				Err(TuningError::InvalidUnicode { var })
			} else {
				Ok(None)
			}
		},
		AARCH64,
	)
	.unwrap_err();
	assert_eq!(err, TuningError::InvalidUnicode { var: ENV_LLT_BLOCK });
	assert!(err.to_string().contains("UTF-8"));
}

#[test]
fn tuning_with_config_scopes_nests_and_restores_on_panic() {
	let outer = TuningConfig {
		gemm: Some(GemmKernel::Generic),
		llt_block: NonZeroUsize::new(32),
		..TuningConfig::default()
	};
	let inner = TuningConfig {
		gemmt: Some(GemmtKernel::Recursive),
		lu_leaf_width: NonZeroUsize::new(16),
		..TuningConfig::default()
	};

	with_config(outer, || {
		assert_eq!(current(), outer);
		with_config(inner, || {
			assert_eq!(current(), inner);
		});
		assert_eq!(current(), outer);

		let panicked = std::panic::catch_unwind(|| {
			with_config(inner, || {
				assert_eq!(current(), inner);
				panic!("deliberate unwind");
			});
		});
		assert!(panicked.is_err());
		assert_eq!(current(), outer);
	});
}

#[test]
fn tuning_with_config_rejects_invalid_programmatic_config() {
	let bad = TuningConfig {
		lu_lookahead_min_width: NonZeroUsize::new(1),
		..TuningConfig::default()
	};
	assert!(bad.validate(AARCH64).is_err());
	let panicked = std::panic::catch_unwind(|| {
		with_config(bad, || {});
	});
	assert!(panicked.is_err());
}

#[test]
fn tuning_potrf_and_lu_leaf_plans_record_forced_kernel() {
	use crate::backend::{LuLeafCall, PotrfLeafCall};
	use crate::lu::LuLeafPlan;
	use crate::potrf::{LeafPlan, Regularization, leaf_scratch, run_leaf};
	use colmat_base::{Mat, ParShape};
	use dyn_stack::{MemBuffer, MemStack};

	// potrf_leaf: column-major default is Simd, forced Scalar disables staging and runs scalar_leaf
	let call = PotrfLeafCall::new(8, 1, 8);
	let simd_plan = LeafPlan::with_forced_kernel(
		call,
		ParShape::Seq,
		1.0,
		true,
		Some(PotrfLeafKernel::Simd),
	);
	let scalar_plan = LeafPlan::with_forced_kernel(
		call,
		ParShape::Seq,
		1.0,
		true,
		Some(PotrfLeafKernel::Scalar),
	);
	assert_eq!(simd_plan.kernel(), PotrfLeafKernel::Simd);
	assert_eq!(scalar_plan.kernel(), PotrfLeafKernel::Scalar);
	assert!(!scalar_plan.stages());

	// Fixed SPD matrix: both kernels compute accurate L with L*L^T = A
	let orig = Mat::<f64>::from_fn(8, 8, |i, j| {
		if i == j {
			10.0 + i as f64
		} else {
			0.1 / (1 + i.abs_diff(j)) as f64
		}
	});
	let mut a_simd = orig.clone();
	let mut a_scalar = orig.clone();
	let mut buf1 =
		MemBuffer::new(leaf_scratch::<f64>(&simd_plan).caller_backed(1));
	let mut buf2 =
		MemBuffer::new(leaf_scratch::<f64>(&scalar_plan).caller_backed(1));
	run_leaf(
		&simd_plan,
		a_simd.as_mut().as_dyn_stride_mut(),
		Regularization::default(),
		MemStack::new(&mut buf1),
	)
	.unwrap();
	run_leaf(
		&scalar_plan,
		a_scalar.as_mut().as_dyn_stride_mut(),
		Regularization::default(),
		MemStack::new(&mut buf2),
	)
	.unwrap();
	for j in 0..8 {
		for i in j..8 {
			assert!(
				(a_simd[(i, j)] - a_scalar[(i, j)]).abs() < 1e-14,
				"({i}, {j}): {} vs {}",
				a_simd[(i, j)],
				a_scalar[(i, j)]
			);
		}
	}

	// Row-major potrf_leaf: Simd stages (n <= 64), Scalar does not stage
	let rm_call = PotrfLeafCall::new(8, 8, 1);
	let rm_simd = LeafPlan::with_forced_kernel(
		rm_call,
		ParShape::Seq,
		1.0,
		true,
		Some(PotrfLeafKernel::Simd),
	);
	let rm_scalar = LeafPlan::with_forced_kernel(
		rm_call,
		ParShape::Seq,
		1.0,
		true,
		Some(PotrfLeafKernel::Scalar),
	);
	assert!(rm_simd.stages());
	assert_eq!(rm_simd.kernel(), PotrfLeafKernel::Simd);
	assert!(!rm_scalar.stages());
	assert_eq!(rm_scalar.kernel(), PotrfLeafKernel::Scalar);

	// lu_leaf: records Simd when has_simd, Scalar when forced Scalar or !has_simd
	let lu_call = LuLeafCall::new(16, 8, 0, 8, 1, 16);
	let lu_simd = LuLeafPlan::with_kernel(
		lu_call,
		ParShape::Seq,
		1.0,
		true,
		true,
		Some(LuLeafKernel::Simd),
	);
	let lu_scalar = LuLeafPlan::with_kernel(
		lu_call,
		ParShape::Seq,
		1.0,
		true,
		true,
		Some(LuLeafKernel::Scalar),
	);
	let lu_cplx = LuLeafPlan::with_kernel(
		lu_call,
		ParShape::Seq,
		1.0,
		true,
		false,
		Some(LuLeafKernel::Simd),
	);
	assert_eq!(lu_simd.kernel(), LuLeafKernel::Simd);
	assert_eq!(lu_scalar.kernel(), LuLeafKernel::Scalar);
	assert_eq!(lu_cplx.kernel(), LuLeafKernel::Scalar);
}

#[test]
fn tuning_generic_backend_honors_leaf_overrides_and_rejects_other_gemm() {
	use crate::GenericBackend;
	use crate::backend::{Backend, GemmCall, LuLeafCall, PotrfLeafCall};
	use colmat_base::ParShape;

	let potrf_call = PotrfLeafCall::new(8, 1, 8);
	let lu_call = LuLeafCall::new(16, 8, 0, 8, 16, 1);
	let scalar_cfg = TuningConfig {
		potrf_leaf: Some(PotrfLeafKernel::Scalar),
		lu_leaf: Some(LuLeafKernel::Scalar),
		..TuningConfig::default()
	};
	with_config(scalar_cfg, || {
		let potrf = <GenericBackend as Backend<f64>>::potrf_leaf_plan(
			&GenericBackend,
			potrf_call,
			ParShape::Seq,
		);
		assert_eq!(potrf.kernel(), PotrfLeafKernel::Scalar);
		let lu = <GenericBackend as Backend<f64>>::lu_leaf_plan(
			&GenericBackend,
			lu_call,
			ParShape::Seq,
		);
		assert_eq!(lu.kernel(), LuLeafKernel::Scalar);
	});

	let bad = TuningConfig {
		gemm: Some(GemmKernel::T4aGemm),
		..TuningConfig::default()
	};
	let panicked = std::panic::catch_unwind(|| {
		with_config(bad, || {
			let _ = <GenericBackend as Backend<f64>>::gemm_plan(
				&GenericBackend,
				GemmCall::new(4, 4, 4),
				ParShape::Seq,
			);
		});
	});
	assert!(panicked.is_err());
}
