//! Prints a hash of the bits of this repository's LLT factor (`colmat-lapack`, on `NativeBackend`)
//! for each case of the parity check with colmat-rs (#75): `parity/llt/check.sh` compares these
//! lines with those of `parity/llt/colmat-rs`. Keep `value`, `hash` and the cases in step with
//! that crate's `src/main.rs`.

use colmat_core::{Mat, NativeBackend, Par};
use colmat_lapack::cholesky::{
	LltRegularization, llt_in_place, llt_in_place_scratch,
};
use colmat_traits::ComplexField;
use dyn_stack::{MemBuffer, MemStack};

/// The lower triangle of a fixed, diagonally dominant symmetric matrix of order `n`.
fn value(i: usize, j: usize, n: usize) -> f64 {
	let (i, j) = if i >= j { (i, j) } else { (j, i) };
	if i == j {
		1.5 + (i % 5) as f64 / 10.0
	} else {
		((i * 7 + j * 13) % 17) as f64 / (17 * n) as f64
	}
}

/// FNV-1a over the bits of the lower triangle, column by column.
fn hash(bits: impl Iterator<Item = u64>) -> u64 {
	let mut x = 0xcbf2_9ce4_8422_2325_u64;
	for b in bits {
		x ^= b;
		x = x.wrapping_mul(0x0100_0000_01b3);
	}
	x
}

fn factor<T: ComplexField>(a: &mut Mat<T>, par: Par<'_>)
where
	NativeBackend: colmat_core::Backend<T>,
{
	let n = a.nrows();
	let mut mem = MemBuffer::new(
		llt_in_place_scratch::<T, _>(
			&NativeBackend,
			n,
			a.col_stride(),
			par.shape(),
		)
		.caller_backed(par.degree()),
	);
	llt_in_place(
		&NativeBackend,
		a.as_mut().as_dyn_stride_mut(),
		LltRegularization::default(),
		par,
		MemStack::new(&mut mem),
	)
	.unwrap();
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
		let lower = move |j: usize| (j..n).map(move |i| (i, j));
		for width in [1usize, 4] {
			let mut a = Mat::<f64>::from_fn(n, n, |i, j| value(i, j, n));
			on_width(width, |par| factor(&mut a, par));
			let h =
				hash((0..n).flat_map(lower).map(|(i, j)| a[(i, j)].to_bits()));
			println!("f64 n={n} width={width} {h:016x}");
			let mut a = Mat::<f32>::from_fn(n, n, |i, j| value(i, j, n) as f32);
			on_width(width, |par| factor(&mut a, par));
			let h = hash(
				(0..n)
					.flat_map(lower)
					.map(|(i, j)| a[(i, j)].to_bits() as u64),
			);
			println!("f32 n={n} width={width} {h:016x}");
		}
	}
}
