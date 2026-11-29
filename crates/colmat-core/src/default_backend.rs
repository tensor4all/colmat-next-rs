//! The default backend of a scalar ([`DefaultBackend`]).

use colmat_kernels::NativeBackend;
use colmat_primitives::Backend;
use colmat_traits::{ComplexField, c32, c64};

/// A scalar with a default backend: the one the entries of [`crate::linalg::matmul`] run on.
///
/// Proposed in this trial (#60, step 2); how the facade picks the default backend of a scalar is
/// an open question of #60 (`docs/design/kernel-selection.md` §11.7). Implemented here for `f32`,
/// `f64`, `c32` and `c64`, on [`NativeBackend`]. Another scalar implements it in its own crate
/// (a `colmat-xprec` type, say), or calls the entries of
/// [`colmat_primitives::matmul`] with a backend, such as
/// [`GenericBackend`](colmat_primitives::GenericBackend).
pub trait DefaultBackend: ComplexField {
	/// The backend.
	type Backend: Backend<Self> + 'static;

	/// The backend the default entries run on.
	fn default_backend() -> &'static Self::Backend;
}

macro_rules! native {
	($($ty:ty),*) => {$(
		impl DefaultBackend for $ty {
			type Backend = NativeBackend;

			#[inline]
			fn default_backend() -> &'static NativeBackend {
				&NativeBackend
			}
		}
	)*};
}

native!(f32, f64, c32, c64);
