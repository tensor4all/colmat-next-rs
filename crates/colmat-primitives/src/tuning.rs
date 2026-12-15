//! Run-time overrides of kernel selection (`COLMAT_FORCE_KERNEL`) and driver constants
//! (feature `tuning`, off by default; #101, `docs/design/kernel-selection.md` §5.6 and §11.11,
//! proposed in this trial).
//!
//! All tuning environment variables are parsed once through a single entry point
//! ([`TuningConfig::from_env`], cached in a process-wide `OnceLock` on the first call to
//! [`current`]). Invalid values — unknown primitives or kernels, duplicate entries,
//! kernels unsupported on the running host, empty strings, non-UTF-8 bytes, or out-of-range
//! integers — are reported as [`TuningError`] (and panic on automatic initialization in
//! [`current`]), never silently ignored. When an environment variable is unset, the existing
//! compile-time/host-probed default applies unchanged.
//!
//! # Environment variables
//!
//! | Variable | Syntax / Domain | Default when unset |
//! |---|---|---|
//! | `COLMAT_FORCE_KERNEL` | Comma-separated `<primitive>:<kernel>` entries (`gemm`: `generic`, `nano_gemm`, `t4a_gemm`, `x86_avx2`, `x86_avx512`; `gemmt`: `recursive`, `x86_avx2`, `x86_avx512`; `trsm`: `staged`, `in_place`; `potrf_leaf`: `simd`, `scalar`; `swap_rows`: `default`; `lu_leaf`: `simd`, `scalar`) | Backend default |
//! | `COLMAT_LLT_LEAF` | Positive integer (`>= 1`) | 32 (`f64`/`c64`), 64 (other) |
//! | `COLMAT_LLT_BLOCK` | Positive integer (`>= 1`) | 64 (`f64`/`c64`), 128 (other) |
//! | `COLMAT_LU_LEAF` | Positive integer (`>= 1`) | 8 (`f64`/`c64`), 16 (other) |
//! | `COLMAT_LU_LOOKAHEAD_PANEL` | Non-negative integer (`0` disables look-ahead) | 64 |
//! | `COLMAT_LU_LOOKAHEAD_MIN_WIDTH` | Integer `>= 2` | 4 |
//!
//! For single-binary sweeps and isolated unit tests, [`with_config`] installs a thread-local
//! override for the duration of a closure without mutating the process environment.
//!
//! ```
//! use colmat_primitives::tuning::{
//!     ENV_FORCE_KERNEL, ENV_LLT_BLOCK, GemmKernel, HostCaps, TuningConfig,
//! };
//! use core::num::NonZeroUsize;
//!
//! let caps = HostCaps {
//!     x86_64: true,
//!     avx2_fma: true,
//!     avx512f: false,
//!     miri: false,
//! };
//! let cfg = TuningConfig::parse_with(
//!     |var| match var {
//!         ENV_FORCE_KERNEL => Ok(Some("gemm:t4a_gemm".into())),
//!         ENV_LLT_BLOCK => Ok(Some("32".into())),
//!         _ => Ok(None),
//!     },
//!     caps,
//! )
//! .unwrap();
//! assert_eq!(cfg.gemm, Some(GemmKernel::T4aGemm));
//! assert_eq!(cfg.llt_block, NonZeroUsize::new(32));
//! assert_eq!(cfg.llt_leaf, None);
//! ```

use alloc::string::String;
use core::cell::Cell;
use core::fmt;
use core::num::NonZeroUsize;
use std::sync::OnceLock;

/// Environment variable overriding primitive kernel selection (`<primitive>:<kernel>`).
pub const ENV_FORCE_KERNEL: &str = "COLMAT_FORCE_KERNEL";
/// Environment variable overriding the Cholesky leaf width (`LltBlocking::leaf`).
pub const ENV_LLT_LEAF: &str = "COLMAT_LLT_LEAF";
/// Environment variable overriding the Cholesky outer block width (`LltBlocking::block`).
pub const ENV_LLT_BLOCK: &str = "COLMAT_LLT_BLOCK";
/// Environment variable overriding the LU leaf width (`colmat_lapack::lu::leaf_width`).
pub const ENV_LU_LEAF: &str = "COLMAT_LU_LEAF";
/// Environment variable overriding the LU look-ahead panel width (`0` disables look-ahead).
pub const ENV_LU_LOOKAHEAD_PANEL: &str = "COLMAT_LU_LOOKAHEAD_PANEL";
/// Environment variable overriding the minimum team width for LU look-ahead (`>= 2`).
pub const ENV_LU_LOOKAHEAD_MIN_WIDTH: &str = "COLMAT_LU_LOOKAHEAD_MIN_WIDTH";

/// Forced kernel candidate for `gemm` (`COLMAT_FORCE_KERNEL=gemm:<kernel>`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GemmKernel {
	/// The generic kernels of `colmat-primitives`.
	Generic,
	/// `nano-gemm`'s unrolled kernels.
	NanoGemm,
	/// `t4a-gemm`'s packed kernels.
	T4aGemm,
	/// `t4a-private-gemm-x86` with AVX2 and FMA (x86-64 only).
	X86Avx2,
	/// `t4a-private-gemm-x86` with AVX-512F (x86-64 only).
	X86Avx512,
}

impl GemmKernel {
	/// The canonical string name accepted in `COLMAT_FORCE_KERNEL`.
	#[inline]
	pub const fn as_str(self) -> &'static str {
		match self {
			Self::Generic => "generic",
			Self::NanoGemm => "nano_gemm",
			Self::T4aGemm => "t4a_gemm",
			Self::X86Avx2 => "x86_avx2",
			Self::X86Avx512 => "x86_avx512",
		}
	}

	fn parse(s: &str) -> Option<Self> {
		match s {
			"generic" => Some(Self::Generic),
			"nano_gemm" => Some(Self::NanoGemm),
			"t4a_gemm" => Some(Self::T4aGemm),
			"x86_avx2" => Some(Self::X86Avx2),
			"x86_avx512" => Some(Self::X86Avx512),
			_ => None,
		}
	}
}

impl fmt::Display for GemmKernel {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		f.write_str(self.as_str())
	}
}

/// Forced kernel candidate for `gemmt` (`COLMAT_FORCE_KERNEL=gemmt:<kernel>`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GemmtKernel {
	/// The recursive triangular product of `colmat-primitives`.
	Recursive,
	/// `t4a-private-gemm-x86` into the lower triangle with AVX2 and FMA (x86-64 only).
	X86Avx2,
	/// `t4a-private-gemm-x86` into the lower triangle with AVX-512F (x86-64 only).
	X86Avx512,
}

impl GemmtKernel {
	/// The canonical string name accepted in `COLMAT_FORCE_KERNEL`.
	#[inline]
	pub const fn as_str(self) -> &'static str {
		match self {
			Self::Recursive => "recursive",
			Self::X86Avx2 => "x86_avx2",
			Self::X86Avx512 => "x86_avx512",
		}
	}

	fn parse(s: &str) -> Option<Self> {
		match s {
			"recursive" => Some(Self::Recursive),
			"x86_avx2" => Some(Self::X86Avx2),
			"x86_avx512" => Some(Self::X86Avx512),
			_ => None,
		}
	}
}

impl fmt::Display for GemmtKernel {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		f.write_str(self.as_str())
	}
}

/// Forced strategy for `trsm` (`COLMAT_FORCE_KERNEL=trsm:<kernel>`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TrsmKernel {
	/// Stage right-hand sides whose column stride aliases L1 sets (`SolvePlan::stages() == true`).
	Staged,
	/// Solve in place without staging (`SolvePlan::stages() == false`).
	InPlace,
}

impl TrsmKernel {
	/// The canonical string name accepted in `COLMAT_FORCE_KERNEL`.
	#[inline]
	pub const fn as_str(self) -> &'static str {
		match self {
			Self::Staged => "staged",
			Self::InPlace => "in_place",
		}
	}

	fn parse(s: &str) -> Option<Self> {
		match s {
			"staged" => Some(Self::Staged),
			"in_place" => Some(Self::InPlace),
			_ => None,
		}
	}
}

impl fmt::Display for TrsmKernel {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		f.write_str(self.as_str())
	}
}

/// Forced kernel candidate for `potrf_leaf` (`COLMAT_FORCE_KERNEL=potrf_leaf:<kernel>`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PotrfLeafKernel {
	/// The SIMD row-batch Cholesky leaf (staging non-column-major leaves up to `MAX_STAGED`).
	Simd,
	/// The scalar Cholesky leaf on the matrix as given (no staging).
	Scalar,
}

impl PotrfLeafKernel {
	/// The canonical string name accepted in `COLMAT_FORCE_KERNEL`.
	#[inline]
	pub const fn as_str(self) -> &'static str {
		match self {
			Self::Simd => "simd",
			Self::Scalar => "scalar",
		}
	}

	fn parse(s: &str) -> Option<Self> {
		match s {
			"simd" => Some(Self::Simd),
			"scalar" => Some(Self::Scalar),
			_ => None,
		}
	}
}

impl fmt::Display for PotrfLeafKernel {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		f.write_str(self.as_str())
	}
}

/// Forced kernel candidate for `swap_rows` (`COLMAT_FORCE_KERNEL=swap_rows:<kernel>`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SwapRowsKernel {
	/// The single bit-moving row-swap kernel of `colmat-primitives`.
	Default,
}

impl SwapRowsKernel {
	/// The canonical string name accepted in `COLMAT_FORCE_KERNEL`.
	#[inline]
	pub const fn as_str(self) -> &'static str {
		match self {
			Self::Default => "default",
		}
	}

	fn parse(s: &str) -> Option<Self> {
		match s {
			"default" => Some(Self::Default),
			_ => None,
		}
	}
}

impl fmt::Display for SwapRowsKernel {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		f.write_str(self.as_str())
	}
}

/// Forced kernel candidate for `lu_leaf` (`COLMAT_FORCE_KERNEL=lu_leaf:<kernel>`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LuLeafKernel {
	/// The SIMD LU leaf for `f32`/`f64` (falling back to scalar for complex types).
	Simd,
	/// The scalar LU leaf on the matrix as given (no staging).
	Scalar,
}

impl LuLeafKernel {
	/// The canonical string name accepted in `COLMAT_FORCE_KERNEL`.
	#[inline]
	pub const fn as_str(self) -> &'static str {
		match self {
			Self::Simd => "simd",
			Self::Scalar => "scalar",
		}
	}

	fn parse(s: &str) -> Option<Self> {
		match s {
			"simd" => Some(Self::Simd),
			"scalar" => Some(Self::Scalar),
			_ => None,
		}
	}
}

impl fmt::Display for LuLeafKernel {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		f.write_str(self.as_str())
	}
}

/// Host capabilities used to validate forced kernel overrides.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct HostCaps {
	/// Target architecture is `x86_64`.
	pub x86_64: bool,
	/// Host supports AVX2 and FMA.
	pub avx2_fma: bool,
	/// Host supports AVX-512F.
	pub avx512f: bool,
	/// Running under Miri (native assembly / intrinsics unavailable).
	pub miri: bool,
}

impl HostCaps {
	/// Capabilities of the running host, from [`colmat_base::host::info`].
	#[inline]
	pub fn current() -> Self {
		let info = colmat_base::host::info();
		Self {
			x86_64: cfg!(target_arch = "x86_64"),
			avx2_fma: info.avx2_fma,
			avx512f: info.avx512f,
			miri: cfg!(miri),
		}
	}
}

/// Why parsing or validating a [`TuningConfig`] failed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TuningError {
	/// An environment variable contained non-UTF-8 bytes.
	InvalidUnicode {
		/// Name of the offending environment variable.
		var: &'static str,
	},
	/// An environment variable was set to an empty string.
	EmptyValue {
		/// Name of the offending environment variable.
		var: &'static str,
	},
	/// An entry in `COLMAT_FORCE_KERNEL` did not have `<primitive>:<kernel>` form.
	MalformedEntry {
		/// Name of the offending environment variable.
		var: &'static str,
		/// The malformed token.
		entry: String,
	},
	/// Unknown primitive name in `COLMAT_FORCE_KERNEL`.
	UnknownPrimitive {
		/// Name of the offending environment variable.
		var: &'static str,
		/// The unrecognized primitive name.
		primitive: String,
	},
	/// Unknown kernel name for a known primitive in `COLMAT_FORCE_KERNEL`.
	UnknownKernel {
		/// Name of the offending environment variable.
		var: &'static str,
		/// The primitive name.
		primitive: &'static str,
		/// The unrecognized kernel name.
		kernel: String,
	},
	/// A primitive appeared more than once in `COLMAT_FORCE_KERNEL`.
	DuplicatePrimitive {
		/// Name of the offending environment variable.
		var: &'static str,
		/// The duplicated primitive name.
		primitive: &'static str,
	},
	/// A syntactically valid kernel override is not supported on the host.
	UnsupportedKernel {
		/// The primitive name.
		primitive: &'static str,
		/// The requested kernel name.
		kernel: &'static str,
		/// Why this host cannot run it.
		reason: &'static str,
	},
	/// An integer tuning variable could not be parsed or was outside its valid domain.
	InvalidInt {
		/// Name of the offending environment variable.
		var: &'static str,
		/// The offending string value.
		value: String,
		/// Description of the expected domain.
		reason: &'static str,
	},
}

impl fmt::Display for TuningError {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		match self {
			Self::InvalidUnicode { var } => {
				write!(f, "{var}: value is not valid UTF-8")
			},
			Self::EmptyValue { var } => {
				write!(
					f,
					"{var}: empty value (unset the variable to use the default)"
				)
			},
			Self::MalformedEntry { var, entry } => {
				write!(
					f,
					"{var}: malformed entry '{entry}' (expected '<primitive>:<kernel>')"
				)
			},
			Self::UnknownPrimitive { var, primitive } => {
				write!(
					f,
					"{var}: unknown primitive '{primitive}' (expected one of: gemm, gemmt, trsm, potrf_leaf, swap_rows, lu_leaf)"
				)
			},
			Self::UnknownKernel {
				var,
				primitive,
				kernel,
			} => {
				let allowed = match *primitive {
					"gemm" => {
						"generic, nano_gemm, t4a_gemm, x86_avx2, x86_avx512"
					},
					"gemmt" => "recursive, x86_avx2, x86_avx512",
					"trsm" => "staged, in_place",
					"potrf_leaf" => "simd, scalar",
					"swap_rows" => "default",
					"lu_leaf" => "simd, scalar",
					_ => "",
				};
				write!(
					f,
					"{var}: unknown kernel '{kernel}' for primitive '{primitive}' (expected one of: {allowed})"
				)
			},
			Self::DuplicatePrimitive { var, primitive } => {
				write!(
					f,
					"{var}: duplicate override for primitive '{primitive}'"
				)
			},
			Self::UnsupportedKernel {
				primitive,
				kernel,
				reason,
			} => {
				write!(
					f,
					"forced kernel '{primitive}:{kernel}' is not supported on this host: {reason}"
				)
			},
			Self::InvalidInt { var, value, reason } => {
				write!(f, "{var}: invalid value '{value}': {reason}")
			},
		}
	}
}

impl core::error::Error for TuningError {}

/// Parsed run-time tuning overrides for primitives and drivers.
///
/// Every field is `None` by default, meaning the existing default behaviour is unchanged.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TuningConfig {
	/// Forced kernel for `gemm`.
	pub gemm: Option<GemmKernel>,
	/// Forced kernel for `gemmt`.
	pub gemmt: Option<GemmtKernel>,
	/// Forced strategy for `trsm`.
	pub trsm: Option<TrsmKernel>,
	/// Forced kernel for `potrf_leaf`.
	pub potrf_leaf: Option<PotrfLeafKernel>,
	/// Forced kernel for `swap_rows`.
	pub swap_rows: Option<SwapRowsKernel>,
	/// Forced kernel for `lu_leaf`.
	pub lu_leaf: Option<LuLeafKernel>,
	/// Override for the Cholesky leaf width (`COLMAT_LLT_LEAF`).
	pub llt_leaf: Option<NonZeroUsize>,
	/// Override for the Cholesky outer block width (`COLMAT_LLT_BLOCK`).
	pub llt_block: Option<NonZeroUsize>,
	/// Override for the LU leaf width (`COLMAT_LU_LEAF`).
	pub lu_leaf_width: Option<NonZeroUsize>,
	/// Override for the LU look-ahead panel width (`COLMAT_LU_LOOKAHEAD_PANEL`; `0` disables).
	pub lu_lookahead_panel: Option<usize>,
	/// Override for the LU look-ahead minimum team width (`COLMAT_LU_LOOKAHEAD_MIN_WIDTH`, `>= 2`).
	pub lu_lookahead_min_width: Option<NonZeroUsize>,
}

impl TuningConfig {
	/// Parses all tuning environment variables from the current process environment and
	/// validates them against [`HostCaps::current`].
	pub fn from_env() -> Result<Self, TuningError> {
		Self::parse_with(read_env, HostCaps::current())
	}

	/// Parses all tuning variables from `get` and validates them against `caps`.
	///
	/// `get(var)` returns `Ok(None)` when `var` is unset, `Ok(Some(val))` when set, or
	/// `Err(TuningError::InvalidUnicode { var })` when non-UTF-8.
	pub fn parse_with<F>(
		mut get: F,
		caps: HostCaps,
	) -> Result<Self, TuningError>
	where
		F: FnMut(&'static str) -> Result<Option<String>, TuningError>,
	{
		let mut cfg = Self::default();
		if let Some(raw) = get(ENV_FORCE_KERNEL)? {
			parse_force_kernel(&raw, &mut cfg)?;
		}
		if let Some(raw) = get(ENV_LLT_LEAF)? {
			cfg.llt_leaf = Some(parse_positive_usize(ENV_LLT_LEAF, &raw)?);
		}
		if let Some(raw) = get(ENV_LLT_BLOCK)? {
			cfg.llt_block = Some(parse_positive_usize(ENV_LLT_BLOCK, &raw)?);
		}
		if let Some(raw) = get(ENV_LU_LEAF)? {
			cfg.lu_leaf_width = Some(parse_positive_usize(ENV_LU_LEAF, &raw)?);
		}
		if let Some(raw) = get(ENV_LU_LOOKAHEAD_PANEL)? {
			cfg.lu_lookahead_panel =
				Some(parse_nonneg_usize(ENV_LU_LOOKAHEAD_PANEL, &raw)?);
		}
		if let Some(raw) = get(ENV_LU_LOOKAHEAD_MIN_WIDTH)? {
			cfg.lu_lookahead_min_width =
				Some(parse_min_usize(ENV_LU_LOOKAHEAD_MIN_WIDTH, &raw, 2)?);
		}
		cfg.validate(caps)?;
		Ok(cfg)
	}

	/// Validates that all configured overrides are valid and supported on a host with `caps`.
	pub fn validate(&self, caps: HostCaps) -> Result<(), TuningError> {
		if let Some(kernel) = self.gemm {
			validate_gemm_kernel(kernel, caps)?;
		}
		if let Some(kernel) = self.gemmt {
			validate_gemmt_kernel(kernel, caps)?;
		}
		if let Some(width) = self.lu_lookahead_min_width
			&& width.get() < 2
		{
			return Err(TuningError::InvalidInt {
				var: ENV_LU_LOOKAHEAD_MIN_WIDTH,
				value: alloc::format!("{}", width.get()),
				reason: "must be an integer >= 2",
			});
		}
		Ok(())
	}
}

fn read_env(var: &'static str) -> Result<Option<String>, TuningError> {
	match std::env::var(var) {
		Ok(val) => Ok(Some(val)),
		Err(std::env::VarError::NotPresent) => Ok(None),
		Err(std::env::VarError::NotUnicode(_)) => {
			Err(TuningError::InvalidUnicode { var })
		},
	}
}

fn parse_force_kernel(
	raw: &str,
	cfg: &mut TuningConfig,
) -> Result<(), TuningError> {
	if raw.is_empty() {
		return Err(TuningError::EmptyValue {
			var: ENV_FORCE_KERNEL,
		});
	}
	for entry in raw.split(',') {
		let Some((prim, kern)) = entry.split_once(':') else {
			return Err(TuningError::MalformedEntry {
				var: ENV_FORCE_KERNEL,
				entry: entry.into(),
			});
		};
		if prim.is_empty() || kern.is_empty() || kern.contains(':') {
			return Err(TuningError::MalformedEntry {
				var: ENV_FORCE_KERNEL,
				entry: entry.into(),
			});
		}
		match prim {
			"gemm" => {
				if cfg.gemm.is_some() {
					return Err(TuningError::DuplicatePrimitive {
						var: ENV_FORCE_KERNEL,
						primitive: "gemm",
					});
				}
				let parsed = GemmKernel::parse(kern).ok_or_else(|| {
					TuningError::UnknownKernel {
						var: ENV_FORCE_KERNEL,
						primitive: "gemm",
						kernel: kern.into(),
					}
				})?;
				cfg.gemm = Some(parsed);
			},
			"gemmt" => {
				if cfg.gemmt.is_some() {
					return Err(TuningError::DuplicatePrimitive {
						var: ENV_FORCE_KERNEL,
						primitive: "gemmt",
					});
				}
				let parsed = GemmtKernel::parse(kern).ok_or_else(|| {
					TuningError::UnknownKernel {
						var: ENV_FORCE_KERNEL,
						primitive: "gemmt",
						kernel: kern.into(),
					}
				})?;
				cfg.gemmt = Some(parsed);
			},
			"trsm" => {
				if cfg.trsm.is_some() {
					return Err(TuningError::DuplicatePrimitive {
						var: ENV_FORCE_KERNEL,
						primitive: "trsm",
					});
				}
				let parsed = TrsmKernel::parse(kern).ok_or_else(|| {
					TuningError::UnknownKernel {
						var: ENV_FORCE_KERNEL,
						primitive: "trsm",
						kernel: kern.into(),
					}
				})?;
				cfg.trsm = Some(parsed);
			},
			"potrf_leaf" => {
				if cfg.potrf_leaf.is_some() {
					return Err(TuningError::DuplicatePrimitive {
						var: ENV_FORCE_KERNEL,
						primitive: "potrf_leaf",
					});
				}
				let parsed = PotrfLeafKernel::parse(kern).ok_or_else(|| {
					TuningError::UnknownKernel {
						var: ENV_FORCE_KERNEL,
						primitive: "potrf_leaf",
						kernel: kern.into(),
					}
				})?;
				cfg.potrf_leaf = Some(parsed);
			},
			"swap_rows" => {
				if cfg.swap_rows.is_some() {
					return Err(TuningError::DuplicatePrimitive {
						var: ENV_FORCE_KERNEL,
						primitive: "swap_rows",
					});
				}
				let parsed = SwapRowsKernel::parse(kern).ok_or_else(|| {
					TuningError::UnknownKernel {
						var: ENV_FORCE_KERNEL,
						primitive: "swap_rows",
						kernel: kern.into(),
					}
				})?;
				cfg.swap_rows = Some(parsed);
			},
			"lu_leaf" => {
				if cfg.lu_leaf.is_some() {
					return Err(TuningError::DuplicatePrimitive {
						var: ENV_FORCE_KERNEL,
						primitive: "lu_leaf",
					});
				}
				let parsed = LuLeafKernel::parse(kern).ok_or_else(|| {
					TuningError::UnknownKernel {
						var: ENV_FORCE_KERNEL,
						primitive: "lu_leaf",
						kernel: kern.into(),
					}
				})?;
				cfg.lu_leaf = Some(parsed);
			},
			_ => {
				return Err(TuningError::UnknownPrimitive {
					var: ENV_FORCE_KERNEL,
					primitive: prim.into(),
				});
			},
		}
	}
	Ok(())
}

fn parse_nonneg_usize(
	var: &'static str,
	raw: &str,
) -> Result<usize, TuningError> {
	if raw.is_empty() {
		return Err(TuningError::EmptyValue { var });
	}
	raw.parse::<usize>().map_err(|_| TuningError::InvalidInt {
		var,
		value: raw.into(),
		reason: "must be a non-negative integer",
	})
}

fn parse_positive_usize(
	var: &'static str,
	raw: &str,
) -> Result<NonZeroUsize, TuningError> {
	if raw.is_empty() {
		return Err(TuningError::EmptyValue { var });
	}
	let n = raw.parse::<usize>().map_err(|_| TuningError::InvalidInt {
		var,
		value: raw.into(),
		reason: "must be a positive integer (>= 1)",
	})?;
	NonZeroUsize::new(n).ok_or_else(|| TuningError::InvalidInt {
		var,
		value: raw.into(),
		reason: "must be a positive integer (>= 1)",
	})
}

fn parse_min_usize(
	var: &'static str,
	raw: &str,
	min: usize,
) -> Result<NonZeroUsize, TuningError> {
	if raw.is_empty() {
		return Err(TuningError::EmptyValue { var });
	}
	let reason = "must be an integer >= 2";
	let n = raw.parse::<usize>().map_err(|_| TuningError::InvalidInt {
		var,
		value: raw.into(),
		reason,
	})?;
	if n < min {
		return Err(TuningError::InvalidInt {
			var,
			value: raw.into(),
			reason,
		});
	}
	Ok(NonZeroUsize::new(n).expect("n >= 2 is non-zero"))
}

fn validate_gemm_kernel(
	kernel: GemmKernel,
	caps: HostCaps,
) -> Result<(), TuningError> {
	match kernel {
		GemmKernel::Generic => Ok(()),
		GemmKernel::NanoGemm | GemmKernel::T4aGemm => {
			if caps.miri {
				Err(TuningError::UnsupportedKernel {
					primitive: "gemm",
					kernel: kernel.as_str(),
					reason: "native kernels cannot run under Miri",
				})
			} else {
				Ok(())
			}
		},
		GemmKernel::X86Avx2 => {
			if caps.miri {
				Err(TuningError::UnsupportedKernel {
					primitive: "gemm",
					kernel: kernel.as_str(),
					reason: "native kernels cannot run under Miri",
				})
			} else if !caps.x86_64 {
				Err(TuningError::UnsupportedKernel {
					primitive: "gemm",
					kernel: kernel.as_str(),
					reason: "requires x86_64 target",
				})
			} else if !caps.avx2_fma {
				Err(TuningError::UnsupportedKernel {
					primitive: "gemm",
					kernel: kernel.as_str(),
					reason: "AVX2+FMA is not available on this host",
				})
			} else {
				Ok(())
			}
		},
		GemmKernel::X86Avx512 => {
			if caps.miri {
				Err(TuningError::UnsupportedKernel {
					primitive: "gemm",
					kernel: kernel.as_str(),
					reason: "native kernels cannot run under Miri",
				})
			} else if !caps.x86_64 {
				Err(TuningError::UnsupportedKernel {
					primitive: "gemm",
					kernel: kernel.as_str(),
					reason: "requires x86_64 target",
				})
			} else if !caps.avx512f {
				Err(TuningError::UnsupportedKernel {
					primitive: "gemm",
					kernel: kernel.as_str(),
					reason: "AVX-512F is not available on this host",
				})
			} else {
				Ok(())
			}
		},
	}
}

fn validate_gemmt_kernel(
	kernel: GemmtKernel,
	caps: HostCaps,
) -> Result<(), TuningError> {
	match kernel {
		GemmtKernel::Recursive => Ok(()),
		GemmtKernel::X86Avx2 => {
			if caps.miri {
				Err(TuningError::UnsupportedKernel {
					primitive: "gemmt",
					kernel: kernel.as_str(),
					reason: "native kernels cannot run under Miri",
				})
			} else if !caps.x86_64 {
				Err(TuningError::UnsupportedKernel {
					primitive: "gemmt",
					kernel: kernel.as_str(),
					reason: "requires x86_64 target",
				})
			} else if !caps.avx2_fma {
				Err(TuningError::UnsupportedKernel {
					primitive: "gemmt",
					kernel: kernel.as_str(),
					reason: "AVX2+FMA is not available on this host",
				})
			} else {
				Ok(())
			}
		},
		GemmtKernel::X86Avx512 => {
			if caps.miri {
				Err(TuningError::UnsupportedKernel {
					primitive: "gemmt",
					kernel: kernel.as_str(),
					reason: "native kernels cannot run under Miri",
				})
			} else if !caps.x86_64 {
				Err(TuningError::UnsupportedKernel {
					primitive: "gemmt",
					kernel: kernel.as_str(),
					reason: "requires x86_64 target",
				})
			} else if !caps.avx512f {
				Err(TuningError::UnsupportedKernel {
					primitive: "gemmt",
					kernel: kernel.as_str(),
					reason: "AVX-512F is not available on this host",
				})
			} else {
				Ok(())
			}
		},
	}
}

std::thread_local! {
	/// Scoped override active on the calling thread (`with_config`); `None` outside one.
	static SCOPED: Cell<Option<TuningConfig>> = const { Cell::new(None) };
}

/// Process-wide configuration parsed once from environment variables.
static ENV: OnceLock<TuningConfig> = OnceLock::new();

/// Returns the active [`TuningConfig`] for the calling thread: the innermost [`with_config`]
/// override if active, or the process-wide configuration parsed once from the environment.
///
/// # Panics
///
/// On the first process-wide read (outside [`with_config`]), panics with the [`TuningError`]
/// message if any tuning environment variable is invalid or unsupported on this host.
#[inline]
pub fn current() -> TuningConfig {
	if let Ok(Some(cfg)) = SCOPED.try_with(Cell::get) {
		return cfg;
	}
	*ENV.get_or_init(|| {
		TuningConfig::from_env().unwrap_or_else(|err| {
			panic!("invalid colmat tuning configuration: {err}");
		})
	})
}

/// Runs `f` with `config` active on the calling thread, restoring the previous thread-local
/// override when `f` returns or unwinds.
///
/// Environment variables apply process-wide across all threads (including team members);
/// `with_config` is thread-local (like [`crate::trace::record`]), intended for isolated tests
/// and single-thread sweeps inside one binary.
///
/// # Panics
///
/// When `config` is invalid or names a kernel unsupported on this host
/// ([`TuningConfig::validate`]).
pub fn with_config<R>(config: TuningConfig, f: impl FnOnce() -> R) -> R {
	config.validate(HostCaps::current()).unwrap_or_else(|err| {
		panic!("invalid colmat tuning configuration: {err}");
	});
	struct Guard(Option<TuningConfig>);
	impl Drop for Guard {
		fn drop(&mut self) {
			let _ = SCOPED.try_with(|slot| slot.set(self.0));
		}
	}
	let prev = SCOPED.with(|slot| slot.replace(Some(config)));
	let _guard = Guard(prev);
	f()
}

#[cfg(test)]
mod tests;
