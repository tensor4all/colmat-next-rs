//! Integration tests for run-time driver constant overrides (`COLMAT_LLT_LEAF`,
//! `COLMAT_LLT_BLOCK`, `COLMAT_LU_LEAF`, `COLMAT_LU_LOOKAHEAD_PANEL`,
//! `COLMAT_LU_LOOKAHEAD_MIN_WIDTH`) and `trace-plans` visibility (#101).
#![cfg(all(feature = "tuning", feature = "trace-plans"))]

use colmat_base::{Mat, Par, ParShape};
use colmat_lapack::cholesky::{
	LltBlocking, LltPlan, LltRegularization, llt_in_place,
	llt_in_place_scratch, llt_in_place_scratch_walk, llt_in_place_with_plan,
};
use colmat_lapack::lu::{
	LuPlan, leaf_width, lu_in_place, lu_in_place_scratch,
	lu_in_place_scratch_walk, lu_in_place_with_plan,
};
use colmat_primitives::GenericBackend;
use colmat_primitives::lu::LuLeafPlan;
use colmat_primitives::potrf::LeafPlan;
use colmat_primitives::trace::{Primitive, record};
use colmat_primitives::trsm::SolvePlan;
use colmat_primitives::tuning::{
	ENV_FORCE_KERNEL, ENV_LLT_BLOCK, ENV_LLT_LEAF, ENV_LU_LEAF,
	ENV_LU_LOOKAHEAD_MIN_WIDTH, ENV_LU_LOOKAHEAD_PANEL, TuningConfig,
	with_config,
};
use core::num::NonZeroUsize;
use dyn_stack::{MemBuffer, MemStack};

fn fixed_spd(n: usize) -> Mat<f64> {
	Mat::from_fn(n, n, |i, j| {
		if i == j {
			(n as f64) + 2.0 + (i % 7) as f64 * 0.25
		} else {
			0.1 / (1 + i.abs_diff(j)) as f64
		}
	})
}

fn fixed_general(m: usize, n: usize) -> Mat<f64> {
	Mat::from_fn(m, n, |i, j| {
		(((i * 11 + j * 17 + i * j * 3) % 31) as f64 - 15.0) / 15.0
			+ if i == j { 2.0 } else { 0.0 }
	})
}

fn llt_residual(orig: &Mat<f64>, l: &Mat<f64>) -> f64 {
	let n = orig.nrows();
	let mut max_err = 0.0f64;
	for j in 0..n {
		for i in j..n {
			let mut acc = 0.0;
			for k in 0..=j {
				acc += l[(i, k)] * l[(j, k)];
			}
			max_err = max_err.max((acc - orig[(i, j)]).abs());
		}
	}
	max_err
}

fn lu_residual(orig: &Mat<f64>, lu: &Mat<f64>, fwd: &[usize]) -> f64 {
	let (m, n) = (orig.nrows(), orig.ncols());
	let size = m.min(n);
	let mut max_err = 0.0f64;
	for j in 0..n {
		for i in 0..m {
			let mut acc = 0.0;
			for k in 0..=i.min(j).min(size - 1) {
				let l = if i == k { 1.0 } else { lu[(i, k)] };
				acc += l * lu[(k, j)];
			}
			max_err = max_err.max((acc - orig[(fwd[i], j)]).abs());
		}
	}
	max_err
}

/// D probe: sweep `(leaf, block)` overrides for LLT from one binary, asserting exact
/// `LltPlan::blocking()`, exact leaf and panel block widths in `trace-plans`, scratch bound
/// soundness, and numerical accuracy on a fixed SPD matrix.
#[test]
fn tuning_llt_block_and_leaf_sweep_and_unset_default() {
	let n = if cfg!(miri) { 24usize } else { 96usize };
	let orig = fixed_spd(n);

	// Unset: defaults unchanged
	with_config(TuningConfig::default(), || {
		let b64 = LltBlocking::of::<f64>();
		assert_eq!((b64.leaf, b64.block), (32, 64));
		let b32 = LltBlocking::of::<f32>();
		assert_eq!((b32.leaf, b32.block), (64, 128));
	});

	let mut l_default = orig.clone();
	let (res, default_plans) = with_config(TuningConfig::default(), || {
		let mut buf = MemBuffer::new(
			llt_in_place_scratch::<f64, _>(
				&GenericBackend,
				n,
				l_default.col_stride(),
				ParShape::Seq,
			)
			.caller_backed(1),
		);
		record(|| {
			llt_in_place(
				&GenericBackend,
				l_default.as_mut().as_dyn_stride_mut(),
				LltRegularization::default(),
				Par::Seq,
				MemStack::new(&mut buf),
			)
		})
	});
	res.unwrap();
	assert_eq!(default_plans[0].primitive(), Primitive::Llt);
	let plan0 = default_plans[0].plan::<LltPlan>().unwrap();
	assert_eq!((plan0.blocking().leaf, plan0.blocking().block), (32, 64));
	assert!(llt_residual(&orig, &l_default) < 1e-12);

	let sweep: &[(usize, usize)] = if cfg!(miri) {
		&[(4, 8), (8, 16)]
	} else {
		&[(8, 16), (16, 32), (32, 64), (16, 16), (64, 32)]
	};
	for &(leaf, block) in sweep {
		let cfg = TuningConfig {
			llt_leaf: NonZeroUsize::new(leaf),
			llt_block: NonZeroUsize::new(block),
			..TuningConfig::default()
		};
		let mut l = orig.clone();
		let (res, plans) = with_config(cfg, || {
			let b = LltBlocking::of::<f64>();
			assert_eq!((b.leaf, b.block), (leaf, block));
			let bound = llt_in_place_scratch::<f64, _>(
				&GenericBackend,
				n,
				l.col_stride(),
				ParShape::Seq,
			);
			let walk = llt_in_place_scratch_walk::<f64, _>(
				&GenericBackend,
				n,
				l.col_stride(),
				ParShape::Seq,
			);
			assert!(bound.holds(&walk), "({leaf}, {block}): bound < walk");
			let mut buf = MemBuffer::new(bound.caller_backed(1));
			record(|| {
				llt_in_place(
					&GenericBackend,
					l.as_mut().as_dyn_stride_mut(),
					LltRegularization::default(),
					Par::Seq,
					MemStack::new(&mut buf),
				)
			})
		});
		res.unwrap();
		assert_eq!(plans[0].primitive(), Primitive::Llt);
		let traced = plans[0].plan::<LltPlan>().unwrap();
		assert_eq!(
			(traced.blocking().leaf, traced.blocking().block),
			(leaf, block),
			"trace must report the overridden blocking"
		);

		let leaf_orders: Vec<usize> = plans
			.iter()
			.filter(|p| p.primitive() == Primitive::PotrfLeaf)
			.map(|p| p.plan::<LeafPlan>().unwrap().call().n)
			.collect();
		assert!(!leaf_orders.is_empty());
		assert!(
			leaf_orders.iter().all(|&m| m <= leaf),
			"({leaf}, {block}): leaf orders {leaf_orders:?} exceeded leaf"
		);

		let trsm_orders: Vec<usize> = plans
			.iter()
			.filter(|p| p.primitive() == Primitive::Trsm)
			.map(|p| p.plan::<SolvePlan>().unwrap().call().n)
			.collect();
		if n > leaf {
			let expected_top_block = Ord::min(n.next_power_of_two() / 2, block);
			assert!(
				trsm_orders.contains(&expected_top_block),
				"({leaf}, {block}): expected top-level trsm order {expected_top_block} in {trsm_orders:?}"
			);
			assert!(
				trsm_orders.iter().all(|&m| m <= expected_top_block),
				"({leaf}, {block}): trsm orders {trsm_orders:?} exceeded {expected_top_block}"
			);
		}
		assert!(
			llt_residual(&orig, &l) < 1e-12,
			"({leaf}, {block}): residual too large"
		);
	}
}

/// D probe: sweep `COLMAT_LU_LEAF`, `COLMAT_LU_LOOKAHEAD_PANEL`, and
/// `COLMAT_LU_LOOKAHEAD_MIN_WIDTH` on a fixed matrix, verifying exact `LuPlan` and `LuLeafPlan`
/// widths in `trace-plans`, scratch bound soundness, and exact factorization accuracy.
#[test]
fn tuning_lu_driver_constants_and_unset_default() {
	let n = if cfg!(miri) { 16usize } else { 64usize };
	let orig = fixed_general(n, n);

	// Unset: defaults unchanged
	with_config(TuningConfig::default(), || {
		assert_eq!(leaf_width::<f64>(), 8);
		assert_eq!(leaf_width::<f32>(), 16);
		let plan = LuPlan::new::<f64, _>(
			&GenericBackend,
			n,
			n,
			orig.col_stride(),
			ParShape::Seq,
		);
		assert_eq!(plan.leaf_width(), 8);
		assert_eq!(plan.lookahead_panel(), 64);
		assert_eq!(plan.lookahead_min_width(), 4);
	});

	let sweep: &[usize] = if cfg!(miri) {
		&[4, 8, 16]
	} else {
		&[4, 8, 16, 32]
	};
	for &leaf in sweep {
		let cfg = TuningConfig {
			lu_leaf_width: NonZeroUsize::new(leaf),
			lu_lookahead_panel: Some(0),
			lu_lookahead_min_width: NonZeroUsize::new(6),
			..TuningConfig::default()
		};
		let mut a = orig.clone();
		let mut perm = vec![0usize; n];
		let mut perm_inv = vec![0usize; n];
		let ((_, p), plans) = with_config(cfg, || {
			assert_eq!(leaf_width::<f64>(), leaf);
			let bound = lu_in_place_scratch::<f64, _>(
				&GenericBackend,
				n,
				n,
				a.col_stride(),
				ParShape::Seq,
			);
			let walk = lu_in_place_scratch_walk::<f64, _>(
				&GenericBackend,
				n,
				n,
				a.col_stride(),
				ParShape::Seq,
				&Default::default(),
			);
			assert!(bound.holds(&walk), "leaf={leaf}: bound < walk");
			let mut buf = MemBuffer::new(bound.caller_backed(1));
			record(|| {
				lu_in_place(
					&GenericBackend,
					a.as_mut().as_dyn_stride_mut(),
					&mut perm,
					&mut perm_inv,
					Par::Seq,
					MemStack::new(&mut buf),
				)
			})
		});
		assert_eq!(plans[0].primitive(), Primitive::Lu);
		let traced = plans[0].plan::<LuPlan>().unwrap();
		assert_eq!(traced.leaf_width(), leaf);
		assert_eq!(traced.lookahead_panel(), 0);
		assert_eq!(traced.lookahead_min_width(), 6);

		let leaf_widths: Vec<usize> = plans
			.iter()
			.filter(|p| p.primitive() == Primitive::LuLeaf)
			.map(|p| {
				let c = p.plan::<LuLeafPlan>().unwrap().call();
				c.end - c.start
			})
			.collect();
		assert_eq!(
			leaf_widths.len(),
			n / leaf,
			"leaf={leaf}: expected {} leaves of width {leaf}, got {leaf_widths:?}",
			n / leaf
		);
		assert!(
			leaf_widths.iter().all(|&w| w == leaf),
			"leaf={leaf}: got {leaf_widths:?}"
		);

		let (fwd, _) = p.arrays();
		assert!(
			lu_residual(&orig, &a, fwd) < 1e-11,
			"leaf={leaf}: LU residual too large"
		);
	}
}

/// On a team of 4, verify that `COLMAT_LU_LOOKAHEAD_PANEL=0` and
/// `COLMAT_LU_LOOKAHEAD_MIN_WIDTH=8` suppress look-ahead while the default runs it.
#[cfg(all(feature = "threadteam", not(miri)))]
#[test]
fn tuning_lu_lookahead_overrides_on_team() {
	use colmat_base::utils::team::with_team;
	use colmat_lapack::lu::{LuParams, lu_in_place_with};
	use core::sync::atomic::{AtomicUsize, Ordering};

	static RAN_DEFAULT: AtomicUsize = AtomicUsize::new(0);
	static RAN_PANEL_ZERO: AtomicUsize = AtomicUsize::new(0);
	static RAN_MIN_WIDTH_8: AtomicUsize = AtomicUsize::new(0);

	let n = 256usize;
	let orig = fixed_general(n, n);
	let run = |cfg: TuningConfig, counter: &'static AtomicUsize| {
		counter.store(0, Ordering::Relaxed);
		let params = LuParams {
			lookahead_off: false,
			lookahead_ran: Some(counter),
		};
		with_team(4, |par| {
			let mut a = orig.clone();
			let mut perm = vec![0usize; n];
			let mut perm_inv = vec![0usize; n];
			with_config(cfg, || {
				let req = lu_in_place_scratch::<f64, _>(
					&GenericBackend,
					n,
					n,
					a.col_stride(),
					par.shape(),
				);
				let mut buf = MemBuffer::new(req.caller_backed(par.degree()));
				lu_in_place_with(
					&GenericBackend,
					a.as_mut().as_dyn_stride_mut(),
					&mut perm,
					&mut perm_inv,
					par,
					MemStack::new(&mut buf),
					&params,
				);
			});
		});
		counter.load(Ordering::Relaxed)
	};

	let default_hits = run(TuningConfig::default(), &RAN_DEFAULT);
	assert!(
		default_hits > 0,
		"expected look-ahead to run at 256x256 on team of 4"
	);
	let panel_zero_hits = run(
		TuningConfig {
			lu_lookahead_panel: Some(0),
			..TuningConfig::default()
		},
		&RAN_PANEL_ZERO,
	);
	assert_eq!(panel_zero_hits, 0);
	let min_width_8_hits = run(
		TuningConfig {
			lu_lookahead_min_width: NonZeroUsize::new(8),
			..TuningConfig::default()
		},
		&RAN_MIN_WIDTH_8,
	);
	assert_eq!(min_width_8_hits, 0);
}

/// Child-process helper driven by `tuning_driver_env_vars_end_to_end` to verify real OS env
/// vars (`COLMAT_LLT_LEAF`, `COLMAT_LLT_BLOCK`, `COLMAT_LU_LEAF`, `COLMAT_LU_LOOKAHEAD_PANEL`,
/// `COLMAT_LU_LOOKAHEAD_MIN_WIDTH`) for unset, set, and invalid values.
#[cfg(not(miri))]
#[test]
#[ignore = "child harness invoked by tuning_driver_env_vars_end_to_end"]
fn tuning_driver_env_child() {
	let mode = std::env::var("COLMAT_TEST_MODE").expect("COLMAT_TEST_MODE");
	let n = 64usize;
	let mut spd = fixed_spd(n);
	let mut buf = MemBuffer::new(
		llt_in_place_scratch::<f64, _>(
			&GenericBackend,
			n,
			spd.col_stride(),
			ParShape::Seq,
		)
		.caller_backed(1),
	);
	let (res, llt_plans) = record(|| {
		llt_in_place(
			&GenericBackend,
			spd.as_mut().as_dyn_stride_mut(),
			LltRegularization::default(),
			Par::Seq,
			MemStack::new(&mut buf),
		)
	});
	res.unwrap();
	let llt_blocking = llt_plans[0].plan::<LltPlan>().unwrap().blocking();

	let mut mat = fixed_general(n, n);
	let mut perm = vec![0usize; n];
	let mut perm_inv = vec![0usize; n];
	let mut lbuf = MemBuffer::new(
		lu_in_place_scratch::<f64, _>(
			&GenericBackend,
			n,
			n,
			mat.col_stride(),
			ParShape::Seq,
		)
		.caller_backed(1),
	);
	let (_, lu_plans) = record(|| {
		lu_in_place(
			&GenericBackend,
			mat.as_mut().as_dyn_stride_mut(),
			&mut perm,
			&mut perm_inv,
			Par::Seq,
			MemStack::new(&mut lbuf),
		)
	});
	let lu_plan = *lu_plans[0].plan::<LuPlan>().unwrap();

	match mode.as_str() {
		"unset" => {
			assert_eq!((llt_blocking.leaf, llt_blocking.block), (32, 64));
			assert_eq!(lu_plan.leaf_width(), 8);
			assert_eq!(lu_plan.lookahead_panel(), 64);
			assert_eq!(lu_plan.lookahead_min_width(), 4);
		},
		"set" => {
			assert_eq!((llt_blocking.leaf, llt_blocking.block), (16, 32));
			assert_eq!(lu_plan.leaf_width(), 16);
			assert_eq!(lu_plan.lookahead_panel(), 0);
			assert_eq!(lu_plan.lookahead_min_width(), 6);
		},
		other => panic!("unexpected mode {other}"),
	}
}

#[cfg(not(miri))]
#[test]
fn tuning_driver_env_vars_end_to_end() {
	let exe = std::env::current_exe().unwrap();
	let run_child = |mode: &str, envs: &[(&str, &str)]| {
		let mut cmd = std::process::Command::new(&exe);
		cmd.args([
			"--exact",
			"tuning_driver_env_child",
			"--ignored",
			"--nocapture",
		])
		.env("COLMAT_TEST_MODE", mode)
		.env_remove(ENV_FORCE_KERNEL)
		.env_remove(ENV_LLT_LEAF)
		.env_remove(ENV_LLT_BLOCK)
		.env_remove(ENV_LU_LEAF)
		.env_remove(ENV_LU_LOOKAHEAD_PANEL)
		.env_remove(ENV_LU_LOOKAHEAD_MIN_WIDTH);
		for &(k, v) in envs {
			cmd.env(k, v);
		}
		cmd.output().unwrap()
	};

	let unset = run_child("unset", &[]);
	assert!(
		unset.status.success(),
		"unset failed:\nstdout: {}\nstderr: {}",
		String::from_utf8_lossy(&unset.stdout),
		String::from_utf8_lossy(&unset.stderr),
	);

	let set = run_child(
		"set",
		&[
			(ENV_LLT_LEAF, "16"),
			(ENV_LLT_BLOCK, "32"),
			(ENV_LU_LEAF, "16"),
			(ENV_LU_LOOKAHEAD_PANEL, "0"),
			(ENV_LU_LOOKAHEAD_MIN_WIDTH, "6"),
		],
	);
	assert!(
		set.status.success(),
		"set failed:\nstdout: {}\nstderr: {}",
		String::from_utf8_lossy(&set.stdout),
		String::from_utf8_lossy(&set.stderr),
	);

	for (var, bad, expected_substr) in [
		(ENV_LLT_BLOCK, "0", "must be a positive integer (>= 1)"),
		(ENV_LLT_LEAF, "abc", "must be a positive integer (>= 1)"),
		(ENV_LU_LEAF, "", "empty value"),
		(ENV_LU_LOOKAHEAD_MIN_WIDTH, "1", "must be an integer >= 2"),
	] {
		let out = run_child("unset", &[(var, bad)]);
		assert!(
			!out.status.success(),
			"invalid {var}={bad:?} was silently ignored"
		);
		let combined = format!(
			"{}{}",
			String::from_utf8_lossy(&out.stdout),
			String::from_utf8_lossy(&out.stderr),
		);
		assert!(
			combined.contains(var) && combined.contains(expected_substr),
			"{var}={bad:?} missing expected diagnostic ({expected_substr}):\n{combined}"
		);
	}
}

#[test]
fn tuning_reused_plans_reject_a_changed_config_before_writing() {
	let n = 16usize;
	let spd = fixed_spd(n);
	// Build both plans under the default configuration.
	let (llt_plan, lu_plan) = with_config(TuningConfig::default(), || {
		(
			LltPlan::new::<f64, _>(
				&GenericBackend,
				n,
				spd.col_stride(),
				ParShape::Seq,
			),
			LuPlan::new::<f64, _>(
				&GenericBackend,
				n,
				n,
				spd.col_stride(),
				ParShape::Seq,
			),
		)
	});
	let changed = TuningConfig {
		llt_leaf: NonZeroUsize::new(16),
		lu_leaf_width: NonZeroUsize::new(16),
		..TuningConfig::default()
	};

	let mut a_llt = spd.clone();
	let mut buf = MemBuffer::new(llt_plan.scratch().caller_backed(1));
	let panicked =
		std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
			with_config(changed, || {
				let _ = llt_in_place_with_plan(
					&GenericBackend,
					&llt_plan,
					a_llt.as_mut().as_dyn_stride_mut(),
					LltRegularization::default(),
					Par::Seq,
					MemStack::new(&mut buf),
				);
			});
		}));
	assert!(panicked.is_err());
	for j in 0..n {
		for i in 0..n {
			assert_eq!(a_llt[(i, j)], spd[(i, j)]);
		}
	}

	let general = fixed_general(n, n);
	let mut a_lu = general.clone();
	let mut perm = vec![0usize; n];
	let mut perm_inv = vec![0usize; n];
	let mut buf = MemBuffer::new(lu_plan.scratch().caller_backed(1));
	let panicked =
		std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
			with_config(changed, || {
				let _ = lu_in_place_with_plan(
					&GenericBackend,
					&lu_plan,
					a_lu.as_mut().as_dyn_stride_mut(),
					&mut perm,
					&mut perm_inv,
					Par::Seq,
					MemStack::new(&mut buf),
				);
			});
		}));
	assert!(panicked.is_err());
	for j in 0..n {
		for i in 0..n {
			assert_eq!(a_lu[(i, j)], general[(i, j)]);
		}
	}
}
