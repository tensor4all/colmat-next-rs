//! Prints a hash of the bits of this repository's LU factor and permutation (`colmat-lapack`, on
//! `NativeBackend`) for each case of the parity check with colmat-rs (#88): `parity/lu/check.sh`
//! compares these lines with those of `parity/lu/colmat-rs`. Keep `value`, `hash` and the cases
//! in step with that crate's `src/main.rs`.

use colmat_core::{Mat, NativeBackend, Par};
use colmat_lapack::lu::{lu_in_place, lu_in_place_scratch};
use colmat_traits::ComplexField;
use dyn_stack::{MemBuffer, MemStack};

/// A fixed matrix whose entries are spread over `[-1, 1]` by a hash of `(i, j)`, so that most
/// columns need a row swap.
fn value(i: usize, j: usize, _n: usize) -> f64 {
	let mut h = (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
		^ (j as u64).wrapping_mul(0xc2b2_ae3d_27d4_eb4f);
	h ^= h >> 29;
	h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
	h ^= h >> 32;
	((h % 2001) as f64 - 1000.0) / 1000.0
}

/// FNV-1a over a sequence of bits.
fn hash(bits: impl Iterator<Item = u64>) -> u64 {
	let mut x = 0xcbf2_9ce4_8422_2325_u64;
	for b in bits {
		x ^= b;
		x = x.wrapping_mul(0x0100_0000_01b3);
	}
	x
}

/// The factor of `a` in place; returns the permutation and the transposition count.
fn factor<T: ComplexField>(a: &mut Mat<T>, par: Par<'_>) -> (Vec<u64>, usize)
where
	NativeBackend: colmat_core::Backend<T>,
{
	let n = a.nrows();
	let mut perm = vec![0usize; n];
	let mut perm_inv = vec![0usize; n];
	let mut mem = MemBuffer::new(
		lu_in_place_scratch::<T, _>(
			&NativeBackend,
			n,
			n,
			a.col_stride(),
			par.shape(),
		)
		.caller_backed(par.degree()),
	);
	let (info, _) = lu_in_place(
		&NativeBackend,
		a.as_mut().as_dyn_stride_mut(),
		&mut perm,
		&mut perm_inv,
		par,
		MemStack::new(&mut mem),
	);
	(
		perm.iter().map(|&p| p as u64).collect(),
		info.transposition_count,
	)
}

fn on_width(width: usize, f: impl FnOnce(Par<'_>)) {
	if width == 1 {
		f(Par::Seq)
	} else {
		colmat_core::utils::team::with_team(width, f)
	}
}

fn main() {
	for n in [256usize, 512, 1024] {
		let all = move |j: usize| (0..n).map(move |i| (i, j));
		for width in [1usize, 4] {
			let mut a = Mat::<f64>::from_fn(n, n, |i, j| value(i, j, n));
			let mut r = (Vec::new(), 0);
			on_width(width, |par| r = factor(&mut a, par));
			let h = hash(
				(0..n)
					.flat_map(all)
					.map(|(i, j)| a[(i, j)].to_bits())
					.chain(r.0),
			);
			println!("f64 n={n} width={width} {h:016x} transpositions={}", r.1);
			let mut a = Mat::<f32>::from_fn(n, n, |i, j| value(i, j, n) as f32);
			let mut r = (Vec::new(), 0);
			on_width(width, |par| r = factor(&mut a, par));
			let h = hash(
				(0..n)
					.flat_map(all)
					.map(|(i, j)| a[(i, j)].to_bits() as u64)
					.chain(r.0),
			);
			println!("f32 n={n} width={width} {h:016x} transpositions={}", r.1);
		}
	}
}
