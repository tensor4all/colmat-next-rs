//! Prints a hash of the bits of colmat-rs's LLT factor for each case of the parity check (#75).
//! `crates/colmat-core/examples/llt_parity.rs` prints the same lines for this repository's driver;
//! `../check.sh` compares them. Keep `value`, `hash` and the cases in step with that file.

use colmat::dyn_stack::{MemBuffer, MemStack};
use colmat::linalg::cholesky::llt::factor::{cholesky_in_place, cholesky_in_place_scratch};
use colmat::{Mat, Par};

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

fn factor<T: colmat::traits::ComplexField>(a: &mut Mat<T>, par: Par<'_>) {
	let n = a.nrows();
	let mut mem = MemBuffer::new(cholesky_in_place_scratch::<T>(n, par.shape(), Default::default()));
	cholesky_in_place(a.as_mut(), Default::default(), par, MemStack::new(&mut mem), Default::default())
		.unwrap();
}

fn on_width(width: usize, f: impl FnOnce(Par<'_>)) {
	if width == 1 { f(Par::Seq) } else { colmat::team::with_team(width, f) }
}

fn main() {
	for n in [256usize, 512, 1024] {
		for width in [1usize, 4] {
			let mut a = Mat::<f64>::from_fn(n, n, |i, j| value(i, j, n));
			on_width(width, |par| factor(&mut a, par));
			let h = hash((0..n).flat_map(|j| (j..n).map(move |i| (i, j))).map(|(i, j)| a[(i, j)].to_bits()));
			println!("f64 n={n} width={width} {h:016x}");
			let mut a = Mat::<f32>::from_fn(n, n, |i, j| value(i, j, n) as f32);
			on_width(width, |par| factor(&mut a, par));
			let h = hash((0..n).flat_map(|j| (j..n).map(move |i| (i, j))).map(|(i, j)| a[(i, j)].to_bits() as u64));
			println!("f32 n={n} width={width} {h:016x}");
		}
	}
}
