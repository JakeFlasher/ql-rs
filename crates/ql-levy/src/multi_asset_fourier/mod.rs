//! Multivariate factor-subordinated Lévy processes and Hurd–Zhou (2010) 2D Fourier / 2D-FFT
//! spread & exchange option pricing.
//!
//! Implements:
//! - Ballotta & Bonfiglioli (2016) linear factor Lévy models composing any [`crate::LevyModel`] into
//!   correlated multi-asset log-return processes with exact risk-neutral drift compensators,
//!   analytical pairwise covariances/correlations, and strip-certified joint characteristic
//!   functions.
//! - Hurd & Zhou (2010), *A Fourier Transform Method for Spread Option Pricing*, SIAM J. Financial
//!   Math. 1(1), 142–157: generic `<T: Real>` complex Lanczos $\ln\Gamma(z)$ with overflow-safe
//!   reflection, high-order graded 2D Gauss–Legendre pricing, $O(N^2 \log N)$ 2D radix-2 FFT grid
//!   valuation (bilinear & bicubic Lagrange lookup), and exact 1D Esscher–Lewis Margrabe
//!   reduction at $K = 0$.
//! - 1D Implicit Function Theorem (IFT) implied correlation and implied spread-volatility
//!   inversion supporting `f64`, `Dual`, `Dual2`, and `TapeVar` with zero-leak tape rollback.

mod complex_gamma;
mod factor_process;
mod gaussian_conditional;
mod gaussian_spread;
mod hurd_zhou_and_implied;

pub use complex_gamma::{
    complex_ln_gamma, hurd_zhou_log_payoff_transform, hurd_zhou_payoff_transform,
};
pub use factor_process::{
    FactorLevyProcess2D, GridInterpolation, HurdZhouFftConfig, HurdZhouFftGrid, HurdZhouQuadConfig,
    LevyComponent, MarginalCumulants, MultiAssetFactorLevy, SpreadOptionSpec,
};
pub use hurd_zhou_and_implied::{
    kirk_spread_approximation, margrabe_black_scholes_price, price_exchange_levy_margrabe,
    price_spread_hurd_zhou, price_spread_hurd_zhou_fft_grid, try_implied_correlation_spread,
    try_implied_spread_vol,
};

use complex_gamma::{Cx, validate_hurd_zhou_contour};
use factor_process::pricing_unit_cumulants;
use gaussian_conditional::{
    BsSpreadRates, ConditionalBsMoments, SeedWindow, apply_spread_parity, bs_small_cond_term,
    build_bs_spread_nodes, build_graded_edges, conditional_bs_spread_quad,
    gaussian_conditional_spread_price_exact, is_pure_gaussian, push_gl16_panel, spread_intrinsic,
};
pub(crate) use gaussian_conditional::{build_halfline_gl16, norm_cdf_diff_small};
use gaussian_spread::GaussianSingularGap;
use hurd_zhou_and_implied::gaussian_log_ratio_variance;

/// Positive half of 16-point Gauss–Legendre nodes on $[-1, 1]$.
const GL16_HALF_NODES: [f64; 8] = [
    0.095_012_509_837_637_44,
    0.281_603_550_779_258_9,
    0.458_016_777_657_227_4,
    0.617_876_244_402_643_8,
    0.755_404_408_355_003,
    0.865_631_202_387_831_8,
    0.944_575_023_073_232_6,
    0.989_400_934_991_649_9,
];

/// Positive half of 16-point Gauss–Legendre weights on $[-1, 1]$.
const GL16_HALF_WEIGHTS: [f64; 8] = [
    0.189_450_610_455_068_47,
    0.182_603_415_044_923_6,
    0.169_156_519_395_002_56,
    0.149_595_988_816_576_82,
    0.124_628_971_255_533_95,
    0.095_158_511_682_492_9,
    0.062_253_523_938_647_78,
    0.027_152_459_411_754_058,
];
