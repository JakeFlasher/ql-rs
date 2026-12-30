//! Multivariate probability, matrix exponential and rational approximation kernels.
//!
//! Normal and Student rectangles use marginal or bivariate formulas and
//! quadrature when at most two coordinates remain. Larger rectangles use
//! Genz separation of variables with shifted Halton draws. For remote
//! boxes, the integrator can shift conditional normals and integrate the
//! Student radial density on a log scale.
//!
//! The QMC budget is fixed. Check convergence of prices and sensitivities
//! by varying the draw count and seed. Derivatives hold the proposal fixed
//! and include the likelihood ratio for changes of variable.

mod aaa;
mod matrix_exp;
mod qmc;
mod rectangle;

pub use crate::distributions::student_t_cdf;
pub use aaa::{AaaRationalApproximant, aaa_rational_approximation};
pub use matrix_exp::{expm_frechet1, expm_frechet2, expm_pade13, expm_real};
pub use qmc::{MvnQmcConfig, try_halton_bases};
pub use rectangle::{
    bivariate_lognormal_rectangle_cdf, bivariate_student_t_cdf, mvn_rectangle_cdf,
    mvt_rectangle_cdf,
};
use std::fmt;

#[derive(Clone, Debug, PartialEq)]
pub enum MvnExpmAaaError {
    InvalidDimension,
    InvalidBounds,
    NonSpdCorrelation,
    NonFiniteInput,
    ConvergenceFailed,
}
impl fmt::Display for MvnExpmAaaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDimension => f.write_str("invalid matrix or probability dimension"),
            Self::InvalidBounds => f.write_str("lower bound must be below upper bound"),
            Self::NonSpdCorrelation => f.write_str("correlation matrix is not positive definite"),
            Self::NonFiniteInput => f.write_str("non-finite input"),
            Self::ConvergenceFailed => f.write_str("numerical iteration did not converge"),
        }
    }
}
impl std::error::Error for MvnExpmAaaError {}
