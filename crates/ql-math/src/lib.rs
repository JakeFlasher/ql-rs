#![feature(min_specialization, portable_simd)]
mod copula_ev;
mod copula_tangent;
pub mod copulas;
pub mod distributions;
pub mod interpolation;
pub mod quadrature;
pub mod solvers;
pub mod tridiagonal;
pub use copulas::*;
pub use distributions::*;
pub use interpolation::*;
pub use quadrature::{cos_put_vk_phasor_unscaled, cos_put_vk_zero_unscaled};
pub use solvers::*;
pub use tridiagonal::*;

pub mod brownian_bridge;
pub mod philox;
pub use philox::PhiloxRng;
pub mod sample_moments;

pub mod mvn_expm_aaa;
pub use mvn_expm_aaa::*;

pub mod optimization;
pub use optimization::*;

pub mod interpolation_ext;
pub use interpolation_ext::*;

pub mod quadrature_ode;
pub use quadrature_ode::*;

pub mod solvers_opt_ext;
pub use solvers_opt_ext::*;

pub mod copulas_stats_ext;
pub use copulas_stats_ext::*;

pub mod ou_moments;

pub mod gaussian_envelope;
pub use gaussian_envelope::*;

pub mod scaled_math;

pub mod cir_affine;
pub use cir_affine::*;

pub mod convex_monotone;
pub use convex_monotone::*;

// Keep user-supplied sizes fallible before evaluating a callback.
fn checked_buffer<T, E>(capacity: usize, error: E) -> Result<Vec<T>, E> {
    let mut buffer = Vec::new();
    buffer.try_reserve_exact(capacity).map_err(|_| error)?;
    Ok(buffer)
}
