//! Curve-fitted hybrid Monte Carlo adapters for convertible bonds.
//!
//! Hybrid and SLV transitions feed the shared resolved-event LSMC rollback.
//! Conditional hybrid valuations reuse an immutable time-zero calibration.

use crate::afv::LocalVarianceGrid;
use crate::errors::CbPricingError;
use crate::lsmc::{
    CbPriceReport, LsmcConfig, LsmcDynamics, LsmcModelStep, LsmcSamplingMethod, lsmc_time_grid,
    price_lsmc_cb_with_dynamics,
};
use crate::market::ConvertibleMarketSnapshot;
use crate::resolve::ResolvedConvertibleBond;
pub use crate::state::EventStateKey;
use ql_ad::ScaledJetCoeff;
use ql_math::PhiloxRng;
use ql_models::{CalibratedSlvModel, HullWhite1F};
use ql_xva::{ChebyshevTensor2D, ChebyshevTensor3D};

/// Flattened Hull--White/positive log-hazard model parameters.
///
/// Keeping the Hull--White parameters as scalar fields (rather than embedding
/// a generic AD value) makes the type stable on the wire and lets callers use
/// [`HullWhite1F`] at the numerical boundary through [`Self::hull_white`].
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct HwHazardCbModel {
    pub rate_mean_reversion: f64,
    pub rate_volatility: f64,
    pub hazard_mean_reversion: f64,
    pub hazard_log_volatility: f64,
    pub equity_rate_correlation: f64,
    pub equity_hazard_correlation: f64,
    pub rate_hazard_correlation: f64,
    pub default_stock_jump_fraction: f64,
}

impl Default for HwHazardCbModel {
    fn default() -> Self {
        Self {
            rate_mean_reversion: 0.03,
            rate_volatility: 0.01,
            hazard_mean_reversion: 0.5,
            hazard_log_volatility: 0.2,
            equity_rate_correlation: 0.0,
            equity_hazard_correlation: 0.0,
            rate_hazard_correlation: 0.0,
            default_stock_jump_fraction: 1.0,
        }
    }
}

impl HwHazardCbModel {
    /// Construct the serializable model from a Hull--White factor and the
    /// remaining hybrid parameters.
    #[must_use]
    pub fn from_hull_white(
        hw: HullWhite1F<f64>,
        hazard_mean_reversion: f64,
        hazard_log_volatility: f64,
        equity_rate_correlation: f64,
        equity_hazard_correlation: f64,
        rate_hazard_correlation: f64,
        default_stock_jump_fraction: f64,
    ) -> Self {
        Self {
            rate_mean_reversion: hw.a,
            rate_volatility: hw.sigma,
            hazard_mean_reversion,
            hazard_log_volatility,
            equity_rate_correlation,
            equity_hazard_correlation,
            rate_hazard_correlation,
            default_stock_jump_fraction,
        }
    }

    #[must_use]
    pub fn hull_white(&self) -> HullWhite1F<f64> {
        HullWhite1F {
            a: self.rate_mean_reversion,
            sigma: self.rate_volatility,
        }
    }

    /// Validate scalar domains and positive-semidefiniteness of the three
    /// Brownian drivers `(stock, rate, hazard)`.
    pub fn validate(&self) -> Result<(), CbPricingError> {
        let nonnegative = [
            (self.rate_mean_reversion, "rate mean reversion"),
            (self.rate_volatility, "rate volatility"),
            (self.hazard_mean_reversion, "hazard mean reversion"),
            (self.hazard_log_volatility, "hazard log volatility"),
        ];
        if nonnegative
            .iter()
            .any(|(value, _)| !value.is_finite() || *value < 0.0)
        {
            return Err(CbPricingError::InvalidRequest(
                "hybrid mean-reversions and volatilities must be finite and non-negative".into(),
            ));
        }
        let correlations = [
            self.equity_rate_correlation,
            self.equity_hazard_correlation,
            self.rate_hazard_correlation,
        ];
        if correlations
            .iter()
            .any(|value| !value.is_finite() || !(-1.0..=1.0).contains(value))
        {
            return Err(CbPricingError::InvalidRequest(
                "hybrid correlations must be finite and in [-1, 1]".into(),
            ));
        }
        if !self.default_stock_jump_fraction.is_finite()
            || !(0.0..=1.0).contains(&self.default_stock_jump_fraction)
        {
            return Err(CbPricingError::InvalidRequest(
                "default stock jump fraction must be finite and in [0, 1]".into(),
            ));
        }
        let sr = self.equity_rate_correlation;
        let sh = self.equity_hazard_correlation;
        let rh = self.rate_hazard_correlation;
        let determinant = 1.0 + 2.0 * sr * sh * rh - sr * sr - sh * sh - rh * rh;
        if !determinant.is_finite() || determinant < -1e-12 {
            return Err(CbPricingError::InvalidRequest(
                "hybrid Brownian correlation matrix is not positive semidefinite".into(),
            ));
        }
        Ok(())
    }
}

#[inline]
fn invalid(message: impl Into<String>) -> CbPricingError {
    CbPricingError::InvalidRequest(message.into())
}

/// Stable `B_c(h) = (1-exp(-c h))/c`, including the analytic `c -> 0` limit.
#[must_use]
pub fn hw_b_kernel(c: f64, h: f64) -> f64 {
    if !c.is_finite() || !h.is_finite() || h < 0.0 {
        return f64::NAN;
    }
    let x = c * h;
    if x.abs() < 1e-4 {
        h * (1.0 - x * 0.5 + x * x / 6.0 - x * x * x / 24.0 + x.powi(4) / 120.0)
    } else {
        -(-x).exp_m1() / c
    }
}

// Keep the clock and volatilities separate until after the products when
// the raw OU moments (up to sigma² h³) could overflow or underflow.
fn wide_ou_scale(x: f64) -> bool {
    x != 0.0 && !(1e-50..=1e50).contains(&x.abs())
}

fn scaled_b_sum(a: f64, b: f64, h: f64) -> ScaledJetCoeff {
    let wide = ScaledJetCoeff::from_f64;
    let x = a * h + b * h;
    if x <= 0.5 {
        wide(h) * ql_math::ou_moments::decay_ratio(x)
    } else {
        wide(-(-x).exp_m1()) / (wide(a) + wide(b))
    }
}

// B, integral of B, and integral of B², for nonnegative reversion.
fn scaled_ou_loadings(a: f64, h: f64) -> [ScaledJetCoeff; 3] {
    let t = ScaledJetCoeff::from_f64(h);
    let b = scaled_b_sum(a, 0.0, h);
    let x = a * h;
    let e = if x <= 0.5 {
        t * t * ql_math::ou_moments::decay_moment2(x)
    } else {
        (t - b) / a
    };
    let c = if x <= 2.0 {
        t * t * t * ql_math::ou_moments::integrated_decay_square(x)
    } else {
        (t - b * 2.0 + scaled_b_sum(a, a, h)) / a / a
    };
    [b, e, c]
}

fn scaled_ou_cross(a: f64, b: f64, h: f64) -> ScaledJetCoeff {
    let wide = ScaledJetCoeff::from_f64;
    if a * h + b * h <= 1.0 {
        wide(h) * h * ql_math::ou_moments::exponential_b(b * h, a * h, 1.0)
    } else {
        // Integration by parts avoids subtracting two nearly equal loadings.
        (scaled_b_sum(b, 0.0, h) - scaled_b_sum(a, 0.0, h) * (-b * h).exp()) / (wide(a) + wide(b))
    }
}

/// Integrated OU covariance kernel `C_a(h)`.
#[must_use]
pub fn hw_c_kernel(a: f64, h: f64) -> f64 {
    if !a.is_finite() || !h.is_finite() || h < 0.0 {
        return f64::NAN;
    }
    if a >= 0.0 && (wide_ou_scale(a) || wide_ou_scale(h)) {
        return scaled_ou_loadings(a, h)[2].to_f64();
    }
    let x = a * h;
    if x.abs() <= 2.0 {
        ql_math::ou_moments::integrated_decay_square(x) * h * h * h
    } else {
        // Keep the horizon dimensional when h^3 or a^2 would overflow.
        (h - 2.0 * hw_b_kernel(a, h) + hw_b_kernel(2.0 * a, h)) / a / a
    }
}

/// Integrated OU/stock Brownian covariance kernel `E_a(h)`.
#[must_use]
pub fn hw_e_kernel(a: f64, h: f64) -> f64 {
    if !a.is_finite() || !h.is_finite() || h < 0.0 {
        return f64::NAN;
    }
    if a >= 0.0 && (wide_ou_scale(a) || wide_ou_scale(h)) {
        return scaled_ou_loadings(a, h)[1].to_f64();
    }
    let x = a * h;
    if x.abs() <= 0.5 {
        ql_math::ou_moments::decay_moment2(x) * h * h
    } else {
        (h - hw_b_kernel(a, h)) / a
    }
}

/// Cross OU covariance `D_(a,b) = integral_0^h exp(-b u) B_a(u) du`.
#[must_use]
pub fn hw_d_kernel(a: f64, b: f64, h: f64) -> f64 {
    if !a.is_finite() || !b.is_finite() || !h.is_finite() || h < 0.0 {
        return f64::NAN;
    }
    if a >= 0.0 && b >= 0.0 && [a, b, h].into_iter().any(wide_ou_scale) {
        return scaled_ou_cross(a, b, h).to_f64();
    }
    if b * h > 745.0 && (a + b) * h > 745.0 {
        return 1.0 / b / (a + b);
    }
    ql_math::ou_moments::exponential_b(b, a, h)
}

/// Conditional mean and exact innovation covariance for
/// `(Z_(k+1), I_Z, Y_(k+1), Delta W_S)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HwGaussianStep {
    pub mean: [f64; 4],
    pub covariance: [[f64; 4]; 4],
}

#[allow(clippy::too_many_arguments)]
pub fn hw_gaussian_step(
    a: f64,
    sigma_r: f64,
    b: f64,
    sigma_h: f64,
    rho_sr: f64,
    rho_sh: f64,
    rho_rh: f64,
    h: f64,
    z: f64,
    y: f64,
) -> Result<HwGaussianStep, CbPricingError> {
    if !a.is_finite()
        || !b.is_finite()
        || !sigma_r.is_finite()
        || !sigma_h.is_finite()
        || !h.is_finite()
        || h <= 0.0
        || a < 0.0
        || b < 0.0
        || sigma_r < 0.0
        || sigma_h < 0.0
        || !z.is_finite()
        || !y.is_finite()
        || [rho_sr, rho_sh, rho_rh]
            .iter()
            .any(|rho| !rho.is_finite() || !(-1.0..=1.0).contains(rho))
    {
        return Err(invalid("invalid hybrid Gaussian step parameters"));
    }
    let determinant =
        1.0 + 2.0 * rho_sr * rho_sh * rho_rh - rho_sr * rho_sr - rho_sh * rho_sh - rho_rh * rho_rh;
    if determinant < -1e-12 {
        return Err(invalid("hybrid Brownian correlation matrix is not PSD"));
    }
    let br = hw_b_kernel(a, h);
    let bh = hw_b_kernel(b, h);
    let decay = |rate: f64, value: f64| {
        let exponent = -rate * h;
        if exponent < f64::MIN_POSITIVE.ln() {
            ScaledJetCoeff::from_log_product(value, exponent).to_f64()
        } else {
            exponent.exp() * value
        }
    };
    let mean = [decay(a, z), br * z, decay(b, y), 0.0];
    let [
        rate_var,
        integral_var,
        hazard_var,
        rate_integral,
        rate_hazard,
        integral_hazard,
        rate_stock,
        integral_stock,
        hazard_stock,
    ] = if [a, b, sigma_r, sigma_h, h, rho_sr, rho_sh, rho_rh]
        .into_iter()
        .any(wide_ou_scale)
    {
        let wide = ScaledJetCoeff::from_f64;
        let [br, er, cr] = scaled_ou_loadings(a, h);
        let bh = scaled_b_sum(b, 0.0, h);
        let (sr, sh) = (wide(sigma_r), wide(sigma_h));
        [
            sr * sr * scaled_b_sum(a, a, h),
            sr * sr * cr,
            sh * sh * scaled_b_sum(b, b, h),
            sr * sr * br * br * 0.5,
            sr * sh * scaled_b_sum(a, b, h) * rho_rh,
            sr * sh * scaled_ou_cross(a, b, h) * rho_rh,
            sr * br * rho_sr,
            sr * er * rho_sr,
            sh * bh * rho_sh,
        ]
        .map(ScaledJetCoeff::to_f64)
    } else {
        [
            sigma_r * sigma_r * hw_b_kernel(2.0 * a, h),
            sigma_r * sigma_r * hw_c_kernel(a, h),
            sigma_h * sigma_h * hw_b_kernel(2.0 * b, h),
            0.5 * sigma_r * sigma_r * br.powi(2),
            rho_rh * sigma_r * sigma_h * hw_b_kernel(a + b, h),
            rho_rh * sigma_r * sigma_h * hw_d_kernel(a, b, h),
            rho_sr * sigma_r * br,
            rho_sr * sigma_r * hw_e_kernel(a, h),
            rho_sh * sigma_h * bh,
        ]
    };
    let covariance = [
        [rate_var, rate_integral, rate_hazard, rate_stock],
        [rate_integral, integral_var, integral_hazard, integral_stock],
        [rate_hazard, integral_hazard, hazard_var, hazard_stock],
        [rate_stock, integral_stock, hazard_stock, h],
    ];
    if covariance
        .iter()
        .flatten()
        .chain(&mean)
        .any(|value| !value.is_finite())
    {
        return Err(CbPricingError::NonFiniteResult);
    }
    Ok(HwGaussianStep { mean, covariance })
}

/// Rank-tolerant eigendecomposition factor `L` such that `L L^T = covariance`.
/// Small negative round-off eigenvalues are clipped to zero; no artificial
/// noise is added for singular inputs.
pub fn factor_psd_covariance(covariance: [[f64; 4]; 4]) -> Result<[[f64; 4]; 4], CbPricingError> {
    let factor = jacobi_factor(covariance)?;
    // A tolerance relative to the largest variance alone can erase a small
    // short-rate or hazard factor. Retry in correlation units only when needed.
    let scales: [f64; 4] = std::array::from_fn(|i| covariance[i][i].sqrt());
    let mut retry = false;
    for i in 0..4 {
        for j in 0..4 {
            if !scales[i].is_finite()
                || ((scales[i] == 0.0 || scales[j] == 0.0) && covariance[i][j] != 0.0)
            {
                return Err(invalid("hybrid innovation covariance is not PSD"));
            }
            let actual: f64 = (0..4).map(|k| factor[i][k] * factor[j][k]).sum();
            retry |= (actual - covariance[i][j]).abs() > 1e-10 * scales[i] * scales[j];
        }
    }
    if !retry {
        return Ok(factor);
    }
    let correlation = std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            if scales[i] == 0.0 || scales[j] == 0.0 {
                0.0
            } else {
                covariance[i][j] / scales[i] / scales[j]
            }
        })
    });
    let mut scaled = jacobi_factor(correlation)?;
    for (row, scale) in scaled.iter_mut().zip(scales) {
        for x in row {
            *x *= scale;
        }
    }
    Ok(scaled)
}

fn jacobi_factor(covariance: [[f64; 4]; 4]) -> Result<[[f64; 4]; 4], CbPricingError> {
    let mut a = covariance;
    let mut vectors = [[0.0; 4]; 4];
    for (i, row) in vectors.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    if a.iter().flatten().any(|x| !x.is_finite()) {
        return Err(CbPricingError::NonFiniteResult);
    }
    let scale = a.iter().flatten().map(|x| x.abs()).fold(0.0, f64::max);
    if scale == 0.0 {
        return Ok([[0.0; 4]; 4]);
    }
    if (0..4).any(|i| ((i + 1)..4).any(|j| (a[i][j] - a[j][i]).abs() / scale > 1e-12)) {
        return Err(invalid("innovation covariance must be symmetric"));
    }
    for i in 0..4 {
        for j in i..4 {
            let value = 0.5 * (a[i][j] / scale) + 0.5 * (a[j][i] / scale);
            a[i][j] = value;
            a[j][i] = value;
        }
    }
    for _ in 0..64 {
        let largest = (0..4)
            .flat_map(|i| (i + 1..4).map(move |j| (i, j)))
            .map(|(i, j)| a[i][j].abs())
            .fold(0.0, f64::max);
        if largest <= 1e-15 {
            break;
        }
        for p in 0..4 {
            for q in p + 1..4 {
                if a[p][q].abs() <= 1e-16 {
                    continue;
                }
                let tau = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
                let t = tau.signum() / (tau.abs() + tau.hypot(1.0));
                let c = 1.0 / t.hypot(1.0);
                let s = t * c;
                let apq = a[p][q];
                a[p][p] -= t * apq;
                a[q][q] += t * apq;
                a[p][q] = 0.0;
                a[q][p] = 0.0;
                for k in 0..4 {
                    if k != p && k != q {
                        let (akp, akq) = (a[k][p], a[k][q]);
                        a[k][p] = c * akp - s * akq;
                        a[p][k] = a[k][p];
                        a[k][q] = s * akp + c * akq;
                        a[q][k] = a[k][q];
                    }
                    let (vkp, vkq) = (vectors[k][p], vectors[k][q]);
                    vectors[k][p] = c * vkp - s * vkq;
                    vectors[k][q] = s * vkp + c * vkq;
                }
            }
        }
    }
    let mut result = [[0.0; 4]; 4];
    for i in 0..4 {
        let eigenvalue = a[i][i];
        if eigenvalue < -1e-11 {
            return Err(invalid("hybrid innovation covariance is not PSD"));
        }
        let root = if eigenvalue <= 1e-14 {
            0.0
        } else {
            eigenvalue.sqrt() * scale.sqrt()
        };
        for row in 0..4 {
            result[row][i] = vectors[row][i] * root;
        }
    }
    for i in 0..4 {
        for j in 0..4 {
            let reconstructed: f64 = (0..4).map(|k| result[i][k] * result[j][k]).sum();
            if !reconstructed.is_finite()
                || (reconstructed - covariance[i][j]).abs() / scale > 1e-10
            {
                return Err(invalid("hybrid covariance reconstruction failed"));
            }
        }
    }
    Ok(result)
}

/// Exact discrete compensator for a fractional default stock jump.
#[must_use]
pub fn default_jump_compensator(lambda_step: f64, jump_fraction: f64) -> f64 {
    if !lambda_step.is_finite() || lambda_step < 0.0 || !(0.0..=1.0).contains(&jump_fraction) {
        return f64::NAN;
    }
    let eta = jump_fraction;
    if eta == 0.0 || lambda_step == 0.0 {
        0.0
    } else if eta == 1.0 {
        lambda_step
    } else if eta > 0.5 && lambda_step > std::f64::consts::LN_2 {
        -((1.0 - eta) + eta * (-lambda_step).exp()).ln()
    } else {
        -(eta * (-lambda_step).exp_m1()).ln_1p()
    }
}

/// Calibration-coordinate forward used by the SLV smile lookup.  Cash
/// dividends are carried to the query date and stock borrow is integrated with
/// a midpoint rule; importantly, conversion-price state is never consulted.
pub fn calibration_forward(
    market: &ConvertibleMarketSnapshot,
    time: f64,
) -> Result<f64, CbPricingError> {
    market
        .validate_for_pricing()
        .map_err(CbPricingError::Market)?;
    calibration_forward_validated(market, time)
}

fn calibration_forward_validated(
    market: &ConvertibleMarketSnapshot,
    time: f64,
) -> Result<f64, CbPricingError> {
    if !time.is_finite() || time < 0.0 {
        return Err(invalid("SLV forward time must be finite and non-negative"));
    }
    let discount = market.discount_factor(time);
    if !discount.is_finite() || discount <= 0.0 {
        return Err(invalid(
            "SLV forward discount factor must be finite and positive",
        ));
    }
    let borrow_integral = integrate_borrow(market, 0.0, time)?;
    let mut forward = market.spot * (-borrow_integral).exp() / discount;
    for dividend in &market.dividends {
        let dividend_time = (dividend.date - market.valuation_date) as f64 / 365.0;
        if dividend_time > 0.0 && dividend_time <= time + 1e-12 {
            let dividend_discount = market.discount_factor(dividend_time);
            let carry_after = integrate_borrow(market, dividend_time, time)?;
            forward -= dividend.amount * dividend_discount / discount * (-carry_after).exp();
        }
    }
    if !forward.is_finite() || forward <= 0.0 {
        return Err(invalid(
            "SLV calibration forward is not finite and positive",
        ));
    }
    Ok(forward)
}

pub(crate) fn integrate_borrow(
    market: &ConvertibleMarketSnapshot,
    left: f64,
    right: f64,
) -> Result<f64, CbPricingError> {
    if !left.is_finite() || !right.is_finite() || left < 0.0 || right < left {
        return Err(invalid("invalid borrow interval"));
    }
    let mut integral = 0.0;
    let mut l = left;
    if let Some(curve) = &market.borrow_curve {
        for r in curve
            .times
            .iter()
            .copied()
            .filter(|t| *t > left && *t < right)
            .chain(std::iter::once(right))
        {
            integral += 0.5
                * (r - l)
                * (market.borrow_rate(l).map_err(CbPricingError::Market)?
                    + market.borrow_rate(r).map_err(CbPricingError::Market)?);
            l = r;
        }
    }
    Ok(integral)
}

/// Exact pillar overlap, without dividing two possibly underflowed survivals.
pub(crate) fn integrate_hazard(market: &ConvertibleMarketSnapshot, left: f64, right: f64) -> f64 {
    let Some(curve) = &market.credit_curve else {
        return 0.0;
    };
    let mut start: f64 = 0.0;
    let mut mass = 0.0;
    for (&end, &hazard) in curve.pillar_times.iter().zip(&curve.hazard_rates) {
        mass += (right.min(end) - left.max(start)).max(0.0) * hazard;
        start = end;
        if start >= right {
            return mass;
        }
    }
    mass + (right - left.max(start)).max(0.0) * curve.hazard_rates.last().copied().unwrap_or(0.0)
}

/// Calendar-time leverage in log-forward moneyness, with constant tails.
/// Negative or nonfinite times use the first slice. This unchecked helper
/// substitutes one for each invalid slice value before interpolating.
pub fn interpolate_slv_leverage(
    slv: &CalibratedSlvModel<f64>,
    time: f64,
    log_forward_moneyness: f64,
) -> f64 {
    let Some(first) = slv.slices.first() else {
        return 1.0;
    };
    let eval = |i: usize| {
        let value = slv.slices[i].eval(log_forward_moneyness);
        if value.is_finite() && value > 0.0 {
            value
        } else {
            1.0
        }
    };
    if !time.is_finite() || time <= first.time {
        return eval(0);
    }
    let last = slv.slices.len() - 1;
    if time >= slv.slices[last].time {
        return eval(last);
    }
    let hi = slv.slices.partition_point(|s| s.time < time);
    let lo = hi.saturating_sub(1);
    let left = slv.slices[lo].time;
    let width = (slv.slices[hi].time - left).max(f64::from_bits(1));
    let weight = ((time - left) / width).clamp(0.0, 1.0);
    eval(lo) * (1.0 - weight) + eval(hi) * weight
}

fn validate_slv_inputs(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &LsmcConfig,
    slv: &CalibratedSlvModel<f64>,
) -> Result<(), CbPricingError> {
    market
        .validate_for_pricing()
        .map_err(CbPricingError::Market)?;
    contract.validate_market_identity(market)?;
    if config.num_paths == 0 || config.steps_per_year == 0 {
        return Err(invalid("LSMC path and time-step counts must be positive"));
    }
    if !slv.heston.is_valid()
        || !slv.mixing_fraction.is_finite()
        || !(0.0..=1.0).contains(&slv.mixing_fraction)
    {
        return Err(invalid("SLV Heston parameters are outside their domain"));
    }
    for slice in &slv.slices {
        if !slice.time.is_finite()
            || slice.time < 0.0
            || slice.log_moneyness_grid.is_empty()
            || slice.log_moneyness_grid.len() != slice.leverage.len()
            || slice.log_moneyness_grid.iter().any(|x| !x.is_finite())
            || slice.leverage.iter().any(|x| !x.is_finite() || *x <= 0.0)
            || slice
                .log_moneyness_grid
                .windows(2)
                .any(|window| window[0] >= window[1])
        {
            return Err(invalid(
                "SLV leverage slices must be finite, positive and ordered",
            ));
        }
    }
    if slv
        .slices
        .windows(2)
        .any(|window| window[0].time >= window[1].time)
    {
        return Err(invalid("SLV leverage slice times must be strictly ordered"));
    }
    Ok(())
}

/// SLV paths with the shared resolved-event American exercise policy.
pub fn price_lsmc_cb_with_slv(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &LsmcConfig,
    slv: &CalibratedSlvModel<f64>,
) -> Result<CbPriceReport, CbPricingError> {
    validate_slv_inputs(contract, market, config, slv)?;
    validate_dynamics_config(market, config)?;
    let times = lsmc_time_grid(contract, market, config)?;
    let mut intervals = Vec::with_capacity(times.len().saturating_sub(1));
    for pair in times.windows(2) {
        let (left, right) = (pair[0], pair[1]);
        let dt = right - left;
        intervals.push(SlvInterval {
            left,
            dt,
            forward: calibration_forward_validated(market, left)?,
            rate: market.instantaneous_rate(left, right),
            borrow: integrate_borrow(market, left, right)? / dt,
            hazard: integrate_hazard(market, left, right) / dt,
        });
    }
    price_lsmc_cb_with_dynamics(
        contract,
        market,
        config,
        &SlvDynamics {
            slv,
            times,
            intervals,
            equity_loss: contract.spec.spec.default_terms.equity_loss,
        },
    )
}

/// Curve-consistent deterministic shift for one integrated Hull--White step.
pub fn hw_discount_shift(
    model: &HwHazardCbModel,
    market: &ConvertibleMarketSnapshot,
    left_time: f64,
    right_time: f64,
) -> Result<f64, CbPricingError> {
    model.validate()?;
    market
        .validate_for_pricing()
        .map_err(CbPricingError::Market)?;
    if !left_time.is_finite()
        || !right_time.is_finite()
        || left_time < 0.0
        || right_time <= left_time
    {
        return Err(invalid(
            "Hull--White step times must be strictly increasing",
        ));
    }
    discount_shift(model, market, left_time, right_time)
}

fn discount_shift(
    model: &HwHazardCbModel,
    market: &ConvertibleMarketSnapshot,
    left_time: f64,
    right_time: f64,
) -> Result<f64, CbPricingError> {
    let left_discount = market.discount_factor(left_time);
    let right_discount = market.discount_factor(right_time);
    if !left_discount.is_finite()
        || !right_discount.is_finite()
        || left_discount <= 0.0
        || right_discount <= 0.0
    {
        return Err(invalid(
            "discount curve factors must be finite and positive",
        ));
    }
    // B(t+u) = B(t) + exp(-a t) B(u). Integrate its square on this
    // interval to avoid cancellation between two long-horizon variances.
    let a = model.rate_mean_reversion;
    let dt = right_time - left_time;
    let sigma = model.rate_volatility;
    let adjustment = if sigma == 0.0 {
        0.0
    } else if [a, left_time, dt, sigma].into_iter().any(wide_ou_scale) {
        let b = scaled_b_sum(a, 0.0, left_time);
        let e = ScaledJetCoeff::from_log_product(1.0, -a * left_time);
        let [_, integral, square] = scaled_ou_loadings(a, dt);
        let variance = b * b * dt + b * e * integral * 2.0 + e * e * square;
        (variance * sigma * sigma * 0.5).to_f64()
    } else {
        let b = hw_b_kernel(a, left_time);
        let e = (-a * left_time).exp();
        let variance = b * b * dt + 2. * b * e * hw_e_kernel(a, dt) + e * e * hw_c_kernel(a, dt);
        0.5 * sigma.powi(2) * variance
    };
    let shift = -ql_math::scaled_math::log_ratio(right_discount, left_discount) + adjustment;
    if !shift.is_finite() {
        return Err(CbPricingError::NonFiniteResult);
    }
    Ok(shift)
}

/// Immutable time-zero model calibration. Conditional queries never refit its
/// survival scales or replace its curves with shocked time-zero curves.
#[derive(Clone, Debug)]
pub struct PreparedHybridCbModel {
    contract: ResolvedConvertibleBond,
    market: ConvertibleMarketSnapshot,
    model: HwHazardCbModel,
    times: Vec<f64>,
    survival_scales: Vec<f64>,
    calibration_iterations: Vec<usize>,
    parallel_hazard_scale_tangents: Vec<f64>,
    intervals: Vec<HybridInterval>,
    steps_per_year: usize,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HybridCbConditionalState {
    /// Absolute ACT/365 time; the resolved contract must use its containing date.
    pub horizon_time: f64,
    pub log_spot: f64,
    pub rate_z: f64,
    pub hazard_y: f64,
}

fn validate_dynamics_config(
    market: &ConvertibleMarketSnapshot,
    config: &LsmcConfig,
) -> Result<(), CbPricingError> {
    if market.cross_currency.is_some()
        || market.equity_smile.is_some()
        || config.jdcev.is_some()
        || config.daily_stock_price_limit_pct.is_some()
        || config.sampling_method != LsmcSamplingMethod::PhiloxAntithetic
    {
        return Err(CbPricingError::UnsupportedClause(
            "hybrid/SLV requires single-currency Philox paths without a competing smile, JDCEV or price-limit law".into(),
        ));
    }
    config.validate_path_controls()
}

#[derive(Clone, Debug)]
struct HybridInterval {
    left: f64,
    dt: f64,
    rate_decay: f64,
    hazard_decay: f64,
    b_rate: f64,
    phi: f64,
    right_rate_shift: f64,
    borrow: f64,
    hazard_scale: f64,
    factor: [[f64; 4]; 4],
}

fn hybrid_interval(
    model: &HwHazardCbModel,
    market: &ConvertibleMarketSnapshot,
    left: f64,
    right: f64,
) -> Result<HybridInterval, CbPricingError> {
    let dt = right - left;
    let covariance = hw_gaussian_step(
        model.rate_mean_reversion,
        model.rate_volatility,
        model.hazard_mean_reversion,
        model.hazard_log_volatility,
        model.equity_rate_correlation,
        model.equity_hazard_correlation,
        model.rate_hazard_correlation,
        dt,
        0.0,
        0.0,
    )?
    .covariance;
    let phi = discount_shift(model, market, left, right)?;
    Ok(HybridInterval {
        left,
        dt,
        rate_decay: (-model.rate_mean_reversion * dt).exp(),
        hazard_decay: (-model.hazard_mean_reversion * dt).exp(),
        b_rate: hw_b_kernel(model.rate_mean_reversion, dt),
        phi,
        right_rate_shift: market
            .forward_view(crate::market::CurveExtrapolation::FlatForward)
            .instantaneous_forward(right, right)?
            + 0.5
                * model.rate_volatility.powi(2)
                * hw_b_kernel(model.rate_mean_reversion, right).powi(2),
        borrow: integrate_borrow(market, left, right)?,
        hazard_scale: 0.0,
        factor: factor_psd_covariance(covariance)?,
    })
}

// An absolute survival residual loses at least half the mantissa when the
// smaller branch is below sqrt(epsilon). Fit that branch directly.
pub(crate) const SMALL_PROBABILITY: f64 = 1.5e-8;

pub(crate) fn bisect_hazard(
    mut hi: f64,
    residual: impl Fn(f64) -> f64,
) -> Result<f64, CbPricingError> {
    let mut lo = 0.0;
    while hi.is_finite() && hi > 0.0 && residual(hi) > 0.0 {
        lo = hi;
        hi *= 2.0;
    }
    if !hi.is_finite() || hi <= 0.0 {
        return Err(CbPricingError::NonFiniteResult);
    }
    for _ in 0..100 {
        let mid = lo + 0.5 * (hi - lo);
        if mid == lo || mid == hi {
            break;
        }
        if residual(mid) > 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Ok(lo + 0.5 * (hi - lo))
}

// Fit the interval loss conditional on survival at the previous observation.
// Relative weights also work when all absolute survival weights underflow.
pub(crate) fn fit_conditional_loss(
    weights: &[f64],
    masses: &[f64],
    hazard: f64,
) -> Result<f64, CbPricingError> {
    let sum = weights.iter().sum::<f64>();
    let mean = weights
        .iter()
        .zip(masses)
        .map(|(w, m)| w / sum * m)
        .sum::<f64>();
    let loss = -(-hazard).exp_m1();
    bisect_hazard(hazard / mean, |scale| {
        weights
            .iter()
            .zip(masses)
            .map(|(w, m)| w * (loss + (-scale * m).exp_m1()))
            .sum::<f64>()
    })
}

fn fit_hazard_scale(
    log_weights: &[f64],
    masses: &[f64],
    hazard: f64,
    log_target: f64,
    hi: f64,
) -> Result<f64, CbPricingError> {
    if !log_target.is_finite() {
        return Err(CbPricingError::NonFiniteResult);
    }
    if hazard == 0.0 {
        return Ok(0.0);
    }
    if hazard < 1.0 && (log_target + hazard).exp() * -(-hazard).exp_m1() < SMALL_PROBABILITY {
        let max = log_weights
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        let weights: Vec<_> = log_weights.iter().map(|w| (w - max).exp()).collect();
        return fit_conditional_loss(&weights, masses, hazard);
    }
    bisect_hazard(hi, |scale| {
        let max = log_weights
            .iter()
            .zip(masses)
            .map(|(w, m)| w - scale * m)
            .fold(f64::NEG_INFINITY, f64::max);
        if max == f64::NEG_INFINITY {
            return max;
        }
        max + (log_weights
            .iter()
            .zip(masses)
            .map(|(w, m)| (w - scale * m - max).exp())
            .sum::<f64>()
            / masses.len() as f64)
            .ln()
            - log_target
    })
}

pub fn prepare_hybrid_cb_model(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    model: &HwHazardCbModel,
    config: &LsmcConfig,
) -> Result<PreparedHybridCbModel, CbPricingError> {
    model.validate()?;
    market
        .validate_for_pricing()
        .map_err(CbPricingError::Market)?;
    validate_dynamics_config(market, config)?;
    contract.validate_market_identity(market)?;
    let times = lsmc_time_grid(contract, market, config)?;
    let mut intervals = times
        .windows(2)
        .map(|p| hybrid_interval(model, market, p[0], p[1]))
        .collect::<Result<Vec<_>, _>>()?;
    // Independent calibration stream; the reported valuation SE is conditional
    // on these frozen scales, not an estimate of calibration uncertainty.
    let count = if intervals.is_empty() || model.hazard_log_volatility == 0.0 {
        0
    } else {
        config.num_paths.clamp(256, 4096)
    };
    let rng = PhiloxRng::new(config.seed ^ 0xA57C_19D3_EB62_804F);
    let mut ys = vec![0.0; count];
    let mut weights = vec![1.0; count];
    let mut log_weights = vec![0.0_f64; count];
    let mut masses = vec![0.0; count];
    let mut scales = Vec::with_capacity(intervals.len());
    let mut scale_tangents = Vec::with_capacity(intervals.len());
    let mut cumulative_tangents = vec![0.0; count];
    let mut calibration_iterations = Vec::with_capacity(intervals.len());
    for (step, interval) in intervals.iter_mut().enumerate() {
        let target = market_survival(market, times[step + 1])?;
        let left = market_survival(market, times[step])?;
        if target < 0.0 || target > left + 1e-12 {
            return Err(invalid(
                "hybrid survival targets must be nonnegative and non-increasing",
            ));
        }
        let hazard = integrate_hazard(market, times[step], times[step + 1]);
        if model.hazard_log_volatility == 0.0 {
            // The OU factor remains at zero, so the exact scale is the
            // cell-average hazard with unit parallel-shift derivative.
            interval.hazard_scale = hazard / interval.dt;
            if !interval.hazard_scale.is_finite() {
                return Err(CbPricingError::NonFiniteResult);
            }
            scales.push(interval.hazard_scale);
            scale_tangents.push(1.0);
            calibration_iterations.push(0);
            continue;
        }
        for path in 0..count {
            let normals = rng.normal4((path / 2) as u64, step as u32);
            let sign = if path % 2 == 0 { 1.0 } else { -1.0 };
            let shock = (0..4)
                .map(|c| interval.factor[2][c] * normals[c] * sign)
                .sum::<f64>();
            let next = interval.hazard_decay * ys[path] + shock;
            masses[path] = 0.5 * interval.dt * (f64::exp(ys[path]) + next.exp());
            ys[path] = next;
        }
        if masses.iter().any(|m| !m.is_finite() || *m < 0.0) {
            return Err(CbPricingError::NonFiniteResult);
        }
        let residual = |scale: f64| {
            let mut value = 0.0;
            let mut derivative = 0.0;
            for (&w, &m) in weights.iter().zip(&masses) {
                let contribution = w * (-scale * m).exp();
                value += contribution;
                derivative -= m * contribution;
            }
            (value / count as f64 - target, derivative / count as f64)
        };
        let mut iterations = 0;
        let scale = if hazard == 0.0 {
            0.0
        } else if target < SMALL_PROBABILITY || left * -(-hazard).exp_m1() < SMALL_PROBABILITY {
            fit_hazard_scale(
                &log_weights,
                &masses,
                hazard,
                -integrate_hazard(market, 0.0, times[step + 1]),
                (hazard / interval.dt).max(1.0),
            )?
        } else {
            let mut lo = 0.0;
            let mut hi = 1.0;
            while residual(hi).0 > 0.0 && hi < 1e12 {
                hi *= 2.0;
            }
            if residual(hi).0 > 0.0 || residual(lo).0 < 0.0 {
                return Err(invalid("cannot bracket survival calibration"));
            }
            let mut c = 0.5 * (lo + hi);
            for _ in 0..128 {
                iterations += 1;
                let (f, df) = residual(c);
                if f.abs() <= 2e-14 {
                    break;
                }
                if f > 0.0 {
                    lo = c;
                } else {
                    hi = c;
                }
                let newton = c - f / df;
                c = if df.abs() > 1e-18 && newton.is_finite() && newton > lo && newton < hi {
                    newton
                } else {
                    0.5 * (lo + hi)
                };
            }
            c
        };
        if residual(scale).0.abs() > 1e-13 {
            return Err(invalid("survival calibration failed residual tolerance"));
        }
        let tangent = calibrated_scale_tangent(
            &log_weights,
            &masses,
            &cumulative_tangents,
            scale,
            times[step + 1],
        )?;
        for (d, m) in cumulative_tangents.iter_mut().zip(&masses) {
            *d += tangent * m;
        }
        scale_tangents.push(tangent);
        for ((w, log_w), m) in weights.iter_mut().zip(&mut log_weights).zip(&masses) {
            *w *= (-scale * m).exp();
            *log_w -= scale * m;
        }
        interval.hazard_scale = scale;
        scales.push(scale);
        calibration_iterations.push(iterations);
    }
    Ok(PreparedHybridCbModel {
        contract: contract.clone(),
        market: market.clone(),
        model: *model,
        times,
        survival_scales: scales,
        calibration_iterations,
        parallel_hazard_scale_tangents: scale_tangents,
        intervals,
        steps_per_year: config.steps_per_year,
    })
}

/// Three-factor AMC, including the valuation-date exercise obstacle.
pub fn price_hybrid_amc_cb(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    model: &HwHazardCbModel,
    local_variance: Option<&LocalVarianceGrid>,
    config: &LsmcConfig,
) -> Result<CbPriceReport, CbPricingError> {
    let prepared = prepare_hybrid_cb_model(contract, market, model, config)?;
    price_hybrid_amc_cb_conditioned(
        contract,
        &prepared,
        HybridCbConditionalState {
            horizon_time: 0.0,
            log_spot: market.spot.ln(),
            rate_z: 0.0,
            hazard_y: 0.0,
        },
        local_variance,
        config,
    )
}

/// The caller supplies a contract resolved/replayed at the horizon, including
/// its actual rolling observation history. Factor coordinates do not replace it.
pub fn price_hybrid_amc_cb_conditioned(
    horizon_contract: &ResolvedConvertibleBond,
    prepared_model: &PreparedHybridCbModel,
    state: HybridCbConditionalState,
    local_variance: Option<&LocalVarianceGrid>,
    config: &LsmcConfig,
) -> Result<CbPriceReport, CbPricingError> {
    let prepared = prepared_model;
    let calendar_offset = state.horizon_time
        - (horizon_contract.valuation_date - prepared.contract.valuation_date) as f64 / 365.0;
    if [
        state.horizon_time,
        state.log_spot,
        state.rate_z,
        state.hazard_y,
    ]
    .iter()
    .any(|v| !v.is_finite())
        || state.horizon_time < 0.0
        || (!horizon_contract.closed_lifecycle()
            && state.horizon_time > prepared.times.last().copied().unwrap_or(0.0) + 1e-12)
        || !state.log_spot.exp().is_finite()
        || state.log_spot.exp() <= 0.0
        || calendar_offset < -1e-12
        || calendar_offset >= 1.0 / 365.0 - 1e-12
        || horizon_contract.calendar != prepared.contract.calendar
        || horizon_contract.spec != prepared.contract.spec
    {
        return Err(invalid(
            "conditional factors, horizon or immutable contract do not match the prepared model",
        ));
    }
    if let Some(grid) = local_variance {
        grid.validate()?;
    }
    validate_dynamics_config(&prepared.market, config)?;
    if config.steps_per_year != prepared.steps_per_year {
        return Err(invalid(
            "conditional valuation must retain the prepared time-grid resolution",
        ));
    }
    let mut market = prepared.market.clone();
    market.valuation_date = horizon_contract.valuation_date;
    market.spot = state.log_spot.exp();
    market
        .dividends
        .retain(|d| d.date > horizon_contract.valuation_date);
    // The shared engine needs horizon-relative discount/carry metadata. Model
    // transitions below still use the original absolute-time curves and scales.
    if let Some(surface) = &mut market.equity_surface {
        surface.valuation_date = market.valuation_date;
        surface.spot = market.spot;
    }
    if horizon_contract.closed_lifecycle() {
        // No remaining transitions. Reuse the canonical validation and
        // settled diagnostics without extrapolating the calibration curves.
        return crate::lsmc::price_lsmc_cb(horizon_contract, &market, config);
    }
    if state.horizon_time > 0.0 {
        let t = state.horizon_time;
        let original = &prepared.market;
        let rebase_nodes = |nodes: &[f64]| {
            let mut shifted = nodes
                .iter()
                .filter_map(|x| (*x > t + 1e-12).then_some(*x - t))
                .collect::<Vec<_>>();
            if shifted.is_empty() {
                shifted.push(1.0);
            }
            shifted
        };
        market.discount_curve.reference_date = market.valuation_date;
        market.discount_curve.times = rebase_nodes(&original.discount_curve.times);
        market.discount_curve.discounts = market
            .discount_curve
            .times
            .iter()
            .map(|u| original.discount_factor(t + u) / original.discount_factor(t))
            .collect();
        if let Some(credit) = &mut market.credit_curve {
            credit.reference_date = market.valuation_date;
            credit.pillar_times =
                rebase_nodes(&original.credit_curve.as_ref().unwrap().pillar_times);
            credit.hazard_rates = credit
                .pillar_times
                .iter()
                .map(|u| original.hazard_rate(t + u))
                .collect();
        }
        if let Some(borrow) = &mut market.borrow_curve {
            borrow.times = rebase_nodes(&original.borrow_curve.as_ref().unwrap().times);
            borrow.times.insert(0, 0.0);
            borrow.values = borrow
                .times
                .iter()
                .map(|u| original.borrow_rate(t + u).map_err(CbPricingError::Market))
                .collect::<Result<Vec<_>, _>>()?;
        }
    }
    let mut times = vec![0.0];
    times.extend(
        prepared
            .times
            .iter()
            .filter_map(|t| (*t > state.horizon_time + 1e-12).then_some(*t - state.horizon_time)),
    );
    let mut intervals = Vec::with_capacity(times.len().saturating_sub(1));
    for pair in times.windows(2) {
        let left = state.horizon_time + pair[0];
        let right = state.horizon_time + pair[1];
        let index = prepared
            .times
            .partition_point(|t| *t <= left + 1e-12)
            .saturating_sub(1);
        if let Some(cached) = prepared.intervals.get(index)
            && (cached.left - left).abs() < 1e-12
            && (cached.dt - (right - left)).abs() < 1e-12
        {
            intervals.push(cached.clone());
        } else {
            let mut interval = hybrid_interval(&prepared.model, &prepared.market, left, right)?;
            let mut mass = 0.0;
            for k in index..prepared.survival_scales.len() {
                if prepared.times[k] >= right {
                    break;
                }
                mass += (right.min(prepared.times[k + 1]) - left.max(prepared.times[k])).max(0.0)
                    * prepared.survival_scales[k];
            }
            interval.hazard_scale = mass / interval.dt;
            intervals.push(interval);
        }
    }
    // Shared legal rollback uses path-specific discount factors and model
    // states, including at root. No canonical price/report is run first.
    let dynamics = HybridDynamics {
        prepared,
        state,
        calendar_offset: if calendar_offset.abs() < 1e-12 {
            0.0
        } else {
            calendar_offset
        },
        times,
        intervals,
        local_variance,
        capture: None,
        factor_tail: config.antithetic_control_variate,
    };
    price_lsmc_cb_with_dynamics(horizon_contract, &market, config, &dynamics)
}

fn market_survival(market: &ConvertibleMarketSnapshot, time: f64) -> Result<f64, CbPricingError> {
    let q = market.survival_probability(time);
    if !q.is_finite() || q < 0.0 || q > 1.0 {
        return Err(invalid("invalid market survival"));
    }
    Ok(q)
}

struct HybridDynamics<'a> {
    prepared: &'a PreparedHybridCbModel,
    state: HybridCbConditionalState,
    calendar_offset: f64,
    times: Vec<f64>,
    intervals: Vec<HybridInterval>,
    local_variance: Option<&'a LocalVarianceGrid>,
    capture: Option<&'a SurfaceCapture<'a>>,
    factor_tail: bool,
}

impl LsmcDynamics for HybridDynamics<'_> {
    fn time_grid(&self) -> &[f64] {
        &self.times
    }
    fn calendar_time_offset(&self) -> f64 {
        self.calendar_offset
    }
    fn initial_step(&self) -> LsmcModelStep {
        let t = self.state.horizon_time;
        LsmcModelStep {
            factors: [self.state.rate_z, self.state.hazard_y],
            discount: 1.0,
            hazard_integral: 0.0,
            log_return: 0.0,
            sigma: self
                .prepared
                .market
                .equity_surface
                .as_ref()
                .map_or(0.0, |s| s.flat_volatility),
            rate: self
                .prepared
                .market
                .forward_view(crate::market::CurveExtrapolation::FlatForward)
                .instantaneous_forward(t, t)
                .expect("prepared point-forward domain")
                + self.state.rate_z
                + 0.5
                    * self.prepared.model.rate_volatility.powi(2)
                    * hw_b_kernel(self.prepared.model.rate_mean_reversion, t).powi(2),
            hazard: self.intervals.first().map_or(0.0, |i| i.hazard_scale)
                * self.state.hazard_y.exp(),
        }
    }
    fn equity_loss(&self) -> f64 {
        self.prepared.model.default_stock_jump_fraction
    }
    fn label(&self) -> &'static str {
        "hybrid-amc-logS-z-y"
    }
    fn capture_requested(&self, time: f64) -> bool {
        self.capture
            .is_some_and(|c| c.request.horizons.iter().any(|h| h.horizon_time == time))
    }
    fn capture_continuation(
        &self,
        time: f64,
        coordinates: &[[f64; 3]],
        values: &[f64],
        floors: &[f64],
        path_indices: &[usize],
        conversion_ratio: Option<f64>,
    ) -> Result<(), CbPricingError> {
        if let Some(capture) = self.capture {
            capture.fit(
                time,
                coordinates,
                values,
                floors,
                path_indices,
                conversion_ratio,
            )?;
        }
        Ok(())
    }

    fn needs_factor_tail(&self) -> bool {
        self.factor_tail || self.capture.is_some()
    }

    fn risk_free_discount(&self, time: f64) -> Option<f64> {
        if time == 0.0 {
            return Some(1.0);
        }
        let t = self.state.horizon_time;
        let m = self.prepared.model;
        let phi = discount_shift(&m, &self.prepared.market, t, t + time).ok()?;
        Some(
            (-phi - hw_b_kernel(m.rate_mean_reversion, time) * self.state.rate_z
                + 0.5 * m.rate_volatility.powi(2) * hw_c_kernel(m.rate_mean_reversion, time))
            .exp(),
        )
    }

    fn step(
        &self,
        index: usize,
        spot: f64,
        factors: [f64; 2],
        normals: [f64; 4],
    ) -> Result<LsmcModelStep, CbPricingError> {
        let i = &self.intervals[index];
        let mut innovation = [0.0; 4];
        for (r, value) in innovation.iter_mut().enumerate() {
            *value = (0..4).map(|c| i.factor[r][c] * normals[c]).sum();
        }
        let z = i.rate_decay * factors[0] + innovation[0];
        let y = i.hazard_decay * factors[1] + innovation[2];
        let rate_integral = i.phi + i.b_rate * factors[0] + innovation[1];
        let lambda = i.hazard_scale * 0.5 * i.dt * (factors[1].exp() + y.exp());
        let variance = self.local_variance.map_or_else(
            || {
                self.prepared
                    .market
                    .equity_surface
                    .as_ref()
                    .map_or(0.0, |s| s.flat_volatility.powi(2))
            },
            |grid| grid.variance_at_validated(i.left, spot),
        );
        let sigma = variance.sqrt();
        let log_return = rate_integral - i.borrow - 0.5 * variance * i.dt
            + sigma * innovation[3]
            + default_jump_compensator(lambda, self.equity_loss());
        if [z, y, rate_integral, lambda, log_return]
            .iter()
            .any(|v| !v.is_finite())
        {
            return Err(CbPricingError::NonFiniteResult);
        }
        Ok(LsmcModelStep {
            factors: [z, y],
            discount: (-rate_integral).exp(),
            hazard_integral: lambda,
            log_return,
            sigma,
            rate: i.right_rate_shift + z,
            hazard: i.hazard_scale * y.exp(),
        })
    }
}

struct SlvInterval {
    left: f64,
    dt: f64,
    forward: f64,
    rate: f64,
    borrow: f64,
    hazard: f64,
}
struct SlvDynamics<'a> {
    slv: &'a CalibratedSlvModel<f64>,
    times: Vec<f64>,
    intervals: Vec<SlvInterval>,
    equity_loss: f64,
}
impl LsmcDynamics for SlvDynamics<'_> {
    fn time_grid(&self) -> &[f64] {
        &self.times
    }
    fn initial_step(&self) -> LsmcModelStep {
        LsmcModelStep {
            factors: [self.slv.heston.v0, 0.0],
            discount: 1.0,
            hazard_integral: 0.0,
            log_return: 0.0,
            sigma: self.slv.heston.v0.sqrt() * self.slv.leverage_at_time(0.0, 0.0),
            rate: self.intervals.first().map_or(0.0, |i| i.rate),
            hazard: self.intervals.first().map_or(0.0, |i| i.hazard),
        }
    }
    fn equity_loss(&self) -> f64 {
        self.equity_loss
    }
    fn label(&self) -> &'static str {
        "slv-amc-logS-v"
    }
    fn step(
        &self,
        index: usize,
        spot: f64,
        factors: [f64; 2],
        normals: [f64; 4],
    ) -> Result<LsmcModelStep, CbPricingError> {
        let i = &self.intervals[index];
        let h = self.slv.heston;
        let v = factors[0].max(0.0);
        let moneyness = (spot / i.forward).ln().clamp(f64::MIN, f64::MAX);
        if !moneyness.is_finite() {
            return Err(CbPricingError::NonFiniteResult);
        }
        let sigma = self.slv.leverage_at_time(i.left, moneyness) * v.sqrt();
        let zv = h.rho * normals[0] + (1.0 - h.rho * h.rho).max(0.0).sqrt() * normals[1];
        let next = (v
            + h.kappa * (h.theta - v) * i.dt
            + self.slv.mixing_fraction * h.sigma_v * (v * i.dt).sqrt() * zv)
            .max(0.0);
        let lambda = i.hazard * i.dt;
        Ok(LsmcModelStep {
            factors: [next, 0.0],
            discount: (-i.rate * i.dt).exp(),
            hazard_integral: lambda,
            log_return: (i.rate - i.borrow - 0.5 * sigma * sigma) * i.dt
                + sigma * i.dt.sqrt() * normals[0]
                + default_jump_compensator(lambda, self.equity_loss),
            sigma,
            rate: i.rate,
            hazard: i.hazard,
        })
    }
}

/// Conditional exposure slice in `(log spot, rate factor)` at a fixed hazard
/// factor and legal event state.
#[derive(Clone, Debug, PartialEq)]
pub struct HybridCbChebyshevSlice {
    pub horizon_time: f64,
    pub conditioned_hazard_y: f64,
    pub hazard_y_tolerance: f64,
    pub event_state_key: EventStateKey,
    pub log_spot_bounds: (f64, f64),
    pub rate_z_bounds: (f64, f64),
    pub degree: usize,
    pub tensor: ChebyshevTensor2D,
    pub max_held_out_abs_error: f64,
}

fn valid_bounds(bounds: (f64, f64), collapsed_ok: bool) -> bool {
    (bounds.1 - bounds.0).is_finite()
        && (bounds.0 < bounds.1 || (collapsed_ok && bounds.0 == bounds.1))
}

/// Fit a conditional Chebyshev tensor from a direct conditional evaluator.
/// The evaluator receives physical `(log_spot, rate_z)` coordinates; the
/// hazard coordinate and event-state key are stored as conditioning metadata.
pub trait HybridCbEvaluatorValue {
    fn into_hybrid_result(self) -> Result<f64, CbPricingError>;
}

impl HybridCbEvaluatorValue for f64 {
    fn into_hybrid_result(self) -> Result<f64, CbPricingError> {
        Ok(self)
    }
}

impl HybridCbEvaluatorValue for Result<f64, CbPricingError> {
    fn into_hybrid_result(self) -> Result<f64, CbPricingError> {
        self
    }
}

#[allow(clippy::too_many_arguments)]
pub fn fit_hybrid_cb_chebyshev_slice<F, V>(
    horizon_time: f64,
    conditioned_hazard_y: f64,
    hazard_y_tolerance: f64,
    event_state_key: EventStateKey,
    log_spot_bounds: (f64, f64),
    rate_z_bounds: (f64, f64),
    degree: usize,
    evaluator: F,
) -> Result<HybridCbChebyshevSlice, CbPricingError>
where
    F: Fn(f64, f64) -> V,
    V: HybridCbEvaluatorValue,
{
    if !horizon_time.is_finite()
        || horizon_time < 0.0
        || !conditioned_hazard_y.is_finite()
        || !hazard_y_tolerance.is_finite()
        || hazard_y_tolerance < 0.0
        || !valid_bounds(log_spot_bounds, false)
        || !valid_bounds(rate_z_bounds, true)
    {
        return Err(invalid("invalid conditional Chebyshev slice domain"));
    }
    let node_count = degree
        .checked_add(1)
        .and_then(|nodes| nodes.checked_mul(nodes))
        .ok_or_else(|| {
            CbPricingError::ResourceLimit("conditional Chebyshev grid overflows".into())
        })?;
    if node_count > 1_000_000 {
        return Err(CbPricingError::ResourceLimit(
            "conditional Chebyshev grid exceeds configured safety bound".into(),
        ));
    }
    let collapsed_rate = (rate_z_bounds.0 - rate_z_bounds.1).abs() <= 1e-14;
    if collapsed_rate && rate_z_bounds.0.abs() > 1e-12 {
        return Err(invalid(
            "a collapsed rate-factor axis must be degenerate at rate_z = 0",
        ));
    }
    let tensor_rate_bounds = if collapsed_rate {
        (rate_z_bounds.0 - 1e-10, rate_z_bounds.0 + 1e-10)
    } else {
        rate_z_bounds
    };
    let error = std::cell::RefCell::new(None);
    let tensor = ChebyshevTensor2D::from_fn(
        log_spot_bounds.0,
        log_spot_bounds.1,
        tensor_rate_bounds.0,
        tensor_rate_bounds.1,
        degree,
        |log_spot, mut rate_z| {
            if error.borrow().is_some() {
                return 0.0;
            }
            if collapsed_rate {
                rate_z = rate_z_bounds.0;
            }
            match evaluator(log_spot, rate_z).into_hybrid_result() {
                Ok(value) if value.is_finite() => value,
                Ok(_) => {
                    *error.borrow_mut() = Some(CbPricingError::NonFiniteResult);
                    0.0
                }
                Err(err) => {
                    *error.borrow_mut() = Some(err);
                    0.0
                }
            }
        },
    );
    if let Some(err) = error.into_inner() {
        return Err(err);
    }
    if tensor
        .coeffs
        .iter()
        .flatten()
        .any(|coefficient| !coefficient.is_finite())
    {
        return Err(CbPricingError::NonFiniteResult);
    }
    let mut max_error: f64 = 0.0;
    // Held-out Chebyshev midpoints are deliberately distinct from the node set.
    let checks = degree.clamp(1, 4);
    for i in 0..checks {
        let wx = (i as f64 + 0.37) / checks as f64;
        let log_spot = log_spot_bounds.0 + wx * (log_spot_bounds.1 - log_spot_bounds.0);
        for j in 0..checks {
            let wy = (j as f64 + 0.61) / checks as f64;
            let rate_z = if collapsed_rate {
                rate_z_bounds.0
            } else {
                rate_z_bounds.0 + wy * (rate_z_bounds.1 - rate_z_bounds.0)
            };
            let direct = evaluator(log_spot, rate_z).into_hybrid_result()?;
            if !direct.is_finite() {
                return Err(CbPricingError::NonFiniteResult);
            }
            let approx =
                tensor.eval_barycentric(log_spot, if collapsed_rate { 0.0 } else { rate_z });
            if !approx.is_finite() {
                return Err(CbPricingError::NonFiniteResult);
            }
            max_error = max_error.max((approx - direct).abs());
        }
    }
    Ok(HybridCbChebyshevSlice {
        horizon_time,
        conditioned_hazard_y,
        hazard_y_tolerance,
        event_state_key,
        log_spot_bounds,
        rate_z_bounds,
        degree,
        tensor,
        max_held_out_abs_error: max_error,
    })
}

impl HybridCbChebyshevSlice {
    /// Evaluate the slice or invoke the supplied direct conditional fallback.
    /// A fallback is selected for every context/domain/coefficient mismatch and
    /// is reported with `used_fallback = true`. The default absolute error tolerance is 0.01.
    pub fn eval_or_fallback<F>(
        &self,
        log_spot: f64,
        rate_z: f64,
        hazard_y: f64,
        event_state: &EventStateKey,
        fallback: F,
    ) -> Result<(f64, bool), CbPricingError>
    where
        F: FnOnce() -> Result<f64, CbPricingError>,
    {
        self.eval_at_horizon_or_fallback(
            self.horizon_time,
            log_spot,
            rate_z,
            hazard_y,
            event_state,
            1e-2,
            fallback,
        )
    }

    /// Held-out error is a diagnostic, not a global bound. Keep slices owned by
    /// one immutable pricing context; event-state equality alone is insufficient.
    #[allow(clippy::too_many_arguments)]
    pub fn eval_at_horizon_or_fallback<F>(
        &self,
        horizon_time: f64,
        log_spot: f64,
        rate_z: f64,
        hazard_y: f64,
        event_state: &EventStateKey,
        max_error_tolerance: f64,
        fallback: F,
    ) -> Result<(f64, bool), CbPricingError>
    where
        F: FnOnce() -> Result<f64, CbPricingError>,
    {
        let fallback = || {
            let value = fallback()?;
            if !value.is_finite() {
                return Err(CbPricingError::NonFiniteResult);
            }
            Ok((value, true))
        };
        let collapsed_rate = (self.rate_z_bounds.0 - self.rate_z_bounds.1).abs() <= 1e-14;
        let close = |left: f64, right: f64| {
            (left - right).abs() <= 1e-12 * left.abs().max(right.abs()).max(1.0)
        };
        let expected_nodes = self.degree.checked_add(1);
        let expected_rate_bounds = if collapsed_rate {
            (self.rate_z_bounds.0 - 1e-10, self.rate_z_bounds.0 + 1e-10)
        } else {
            self.rate_z_bounds
        };
        let metadata_valid = horizon_time.is_finite()
            && close(horizon_time, self.horizon_time)
            && max_error_tolerance.is_finite()
            && max_error_tolerance >= 0.0
            && self.max_held_out_abs_error.is_finite()
            && self.max_held_out_abs_error >= 0.0
            && self.max_held_out_abs_error <= max_error_tolerance
            && self.horizon_time.is_finite()
            && self.horizon_time >= 0.0
            && self.conditioned_hazard_y.is_finite()
            && self.hazard_y_tolerance.is_finite()
            && self.hazard_y_tolerance >= 0.0
            && valid_bounds(self.log_spot_bounds, false)
            && valid_bounds(self.rate_z_bounds, true)
            && (!collapsed_rate || self.rate_z_bounds.0.abs() <= 1e-12)
            && self.tensor.x.a.is_finite()
            && self.tensor.x.b.is_finite()
            && self.tensor.y.a.is_finite()
            && self.tensor.y.b.is_finite()
            && close(self.tensor.x.a, self.log_spot_bounds.0)
            && close(self.tensor.x.b, self.log_spot_bounds.1)
            && close(self.tensor.y.a, expected_rate_bounds.0)
            && close(self.tensor.y.b, expected_rate_bounds.1)
            && expected_nodes.is_some_and(|nodes| {
                self.tensor.x.nodes.len() == nodes && self.tensor.y.nodes.len() == nodes
            });
        // The tensor checks all shapes, nodes and coefficients before interpolation.
        let inside = metadata_valid
            && log_spot.is_finite()
            && rate_z.is_finite()
            && hazard_y.is_finite()
            && event_state == &self.event_state_key
            && (hazard_y - self.conditioned_hazard_y).abs() <= self.hazard_y_tolerance
            && log_spot >= self.log_spot_bounds.0
            && log_spot <= self.log_spot_bounds.1
            && ((collapsed_rate && (rate_z - self.rate_z_bounds.0).abs() <= 1e-12)
                || (!collapsed_rate
                    && rate_z >= self.rate_z_bounds.0
                    && rate_z <= self.rate_z_bounds.1));
        if !inside {
            return fallback();
        }
        let value = self
            .tensor
            .eval_barycentric(log_spot, if collapsed_rate { 0.0 } else { rate_z });
        if !value.is_finite() {
            return fallback();
        }
        Ok((value, false))
    }
}

/// Post-event slice. Zero-degree Greeks are interpolation derivatives only.
#[derive(Clone, Debug)]
pub struct HybridCbChebyshevSlice3D {
    horizon_time: f64,
    event_state_key: EventStateKey,
    tensor: ChebyshevTensor3D,
    pub max_held_out_abs_error: f64,
    conversion_ratio: Option<f64>,
    nonnegative: bool,
    independent_axes: [bool; 3],
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HybridCb3DEval {
    pub value: f64,
    pub delta: f64,
    pub gamma: f64,
    pub dv_dz: f64,
    pub dv_dy: f64,
    pub d2v_dsdz: f64,
    pub d2v_dsdy: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HybridCbGradientBranch {
    Continuation,
    Conversion,
    Zero,
    Tie,
}

/// Spatial derivatives in [log spot, rate state z, log hazard state y], not quote Greeks.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HybridCb3DValueGradient {
    pub value: f64,
    pub gradient: [f64; 3],
    pub branch: HybridCbGradientBranch,
    pub identified_axes: [bool; 3],
}

impl HybridCb3DValueGradient {
    /// Local state-to-market chain rule. Collapsed axes and zero hazard cannot identify these Greeks.
    pub fn market_gradient(
        &self,
        spot: f64,
        dz_dr: f64,
        hazard: f64,
    ) -> Result<[f64; 3], CbPricingError> {
        if !spot.is_finite()
            || spot <= 0.0
            || !hazard.is_finite()
            || hazard <= 0.0
            || !dz_dr.is_finite()
            || self.identified_axes.contains(&false)
        {
            return Err(invalid(
                "market gradient requires identified axes, positive spot/hazard and finite dz/dr",
            ));
        }
        let result = [
            self.gradient[0] / spot,
            self.gradient[1] * dz_dr,
            self.gradient[2] / hazard,
        ];
        if result.iter().any(|x| !x.is_finite()) {
            return Err(CbPricingError::NonFiniteResult);
        }
        Ok(result)
    }
}

/// Frozen pricing-map jet; these are spatial, not recalibrated parameter derivatives.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HybridCb3DValueGradientHessian {
    pub value: f64,
    pub gradient: [f64; 3],
    pub hessian_upper: [f64; 6],
    pub branch: HybridCbGradientBranch,
    pub identified_axes: [bool; 3],
}
impl HybridCb3DValueGradientHessian {
    /// Market axes [S, r, h], with affine z(r) and h = c exp(y).
    /// No absolute-hazard derivative is fabricated when h is zero.
    pub fn market_jet(
        &self,
        spot: f64,
        dz_dr: f64,
        hazard: f64,
    ) -> Result<ql_xva::ChebyshevJet3D, CbPricingError> {
        let gradient = HybridCb3DValueGradient {
            value: self.value,
            gradient: self.gradient,
            branch: self.branch,
            identified_axes: self.identified_axes,
        }
        .market_gradient(spot, dz_dr, hazard)?;
        let h = self.hessian_upper;
        let out = ql_xva::ChebyshevJet3D {
            value: self.value,
            gradient,
            hessian_upper: [
                (h[0] - self.gradient[0]) / spot / spot,
                h[1] * dz_dr / spot,
                h[2] / spot / hazard,
                h[3] * dz_dr * dz_dr,
                h[4] * dz_dr / hazard,
                (h[5] - self.gradient[2]) / hazard / hazard,
            ],
        };
        if !out.value.is_finite() || out.hessian_upper.iter().any(|x| !x.is_finite()) {
            return Err(CbPricingError::NonFiniteResult);
        }
        Ok(out)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HybridCb3DJetOrder3 {
    pub jet: ql_xva::ChebyshevJet3DOrder3,
    pub branch: HybridCbGradientBranch,
    pub identified_axes: [bool; 3],
}
impl HybridCb3DJetOrder3 {
    pub fn market_jet(
        &self,
        spot: f64,
        dz_dr: f64,
        hazard: f64,
    ) -> Result<ql_xva::ChebyshevJet3DOrder3, CbPricingError> {
        let j = self.jet;
        let lower = HybridCb3DValueGradientHessian {
            value: j.value,
            gradient: j.gradient,
            hessian_upper: j.hessian_upper,
            branch: self.branch,
            identified_axes: self.identified_axes,
        }
        .market_jet(spot, dz_dr, hazard)?;
        let t = j.third_upper;
        let h = j.hessian_upper;
        let g = j.gradient;
        let a = dz_dr;
        let out = ql_xva::ChebyshevJet3DOrder3 {
            value: lower.value,
            gradient: lower.gradient,
            hessian_upper: lower.hessian_upper,
            third_upper: [
                ((t[0] - h[0]) - 2.0 * (h[0] - g[0])) / spot / spot / spot,
                (t[1] - h[1]) / spot / spot * a,
                (t[2] - h[2]) / spot / spot / hazard,
                t[3] / spot * a * a,
                t[4] / spot / hazard * a,
                (t[5] - h[2]) / spot / hazard / hazard,
                t[6] * a * a * a,
                t[7] / hazard * a * a,
                (t[8] - h[4]) / hazard / hazard * a,
                ((t[9] - h[5]) - 2.0 * (h[5] - g[2])) / hazard / hazard / hazard,
            ],
        };
        if out.third_upper.iter().any(|x| !x.is_finite()) {
            return Err(CbPricingError::NonFiniteResult);
        }
        Ok(out)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HybridCbSurfaceValueGradientEval {
    pub value: HybridCb3DValueGradient,
    pub floor: HybridCb3DValueGradient,
}

pub fn fit_hybrid_cb_chebyshev_slice_3d<F, V>(
    horizon_time: f64,
    event_state_key: EventStateKey,
    bounds: [(f64, f64); 3],
    degrees: [usize; 3],
    evaluator: F,
) -> Result<HybridCbChebyshevSlice3D, CbPricingError>
where
    F: Fn(f64, f64, f64) -> V,
    V: HybridCbEvaluatorValue,
{
    if !horizon_time.is_finite()
        || horizon_time < 0.0
        || bounds[0].0.exp() <= 0.0
        || !bounds[0].1.exp().is_finite()
    {
        return Err(invalid("invalid 3D slice horizon/spot domain"));
    }
    let [nx, nz, ny] = degrees;
    let nodes = ChebyshevTensor3D::nodes(nx, nz, ny, bounds).map_err(invalid)?;
    let mut values = Vec::new();
    for &x in &nodes[0] {
        for &z in &nodes[1] {
            for &y in &nodes[2] {
                values.push(evaluator(x, z, y).into_hybrid_result()?);
            }
        }
    }
    let tensor = ChebyshevTensor3D::from_values(nx, nz, ny, bounds, values).map_err(invalid)?;
    let mut max_error: f64 = 0.0;
    // Independent interior coordinates in all three axes, not Lobatto nodes.
    for i in 0..3 {
        for j in 0..3 {
            for k in 0..3 {
                let coord: [f64; 3] = std::array::from_fn(|d| {
                    let fraction = ([i, j, k][d] as f64 + [0.31, 0.53, 0.73][d]) / 3.0;
                    bounds[d].0 + fraction * (bounds[d].1 - bounds[d].0)
                });
                let direct = evaluator(coord[0], coord[1], coord[2]).into_hybrid_result()?;
                let approx = tensor.eval(coord[0], coord[1], coord[2]);
                if !direct.is_finite() || !approx.is_finite() {
                    return Err(CbPricingError::NonFiniteResult);
                }
                max_error = max_error.max((approx - direct).abs());
            }
        }
    }
    Ok(HybridCbChebyshevSlice3D {
        horizon_time,
        event_state_key,
        tensor,
        max_held_out_abs_error: max_error,
        conversion_ratio: None,
        nonnegative: false,
        independent_axes: [false; 3],
    })
}

impl HybridCbChebyshevSlice3D {
    pub fn horizon_time(&self) -> f64 {
        self.horizon_time
    }
    pub fn event_state_key(&self) -> &EventStateKey {
        &self.event_state_key
    }
    pub fn tensor(&self) -> &ChebyshevTensor3D {
        &self.tensor
    }

    fn check_state(
        &self,
        state: HybridCbConditionalState,
        key: &EventStateKey,
    ) -> Result<(), CbPricingError> {
        if state.horizon_time != self.horizon_time
            || key != &self.event_state_key
            || !self
                .tensor
                .contains(state.log_spot, state.rate_z, state.hazard_y)
        {
            return Err(invalid("3D slice horizon, event state or domain mismatch"));
        }
        Ok(())
    }

    // Each packed derivative order starts with its pure log-spot
    // derivative. Every order of R exp(x) equals the conversion value.
    fn apply_obstacles(
        &self,
        log_spot: f64,
        value: &mut f64,
        orders: &mut [&mut [f64]],
    ) -> Result<(HybridCbGradientBranch, [bool; 3]), CbPricingError> {
        let mut branch = HybridCbGradientBranch::Continuation;
        let mut identified =
            std::array::from_fn(|i| self.tensor.degrees()[i] != 0 || self.independent_axes[i]);
        let mut apply = |floor, active| {
            if *value == floor {
                branch = HybridCbGradientBranch::Tie;
            } else if *value < floor {
                *value = floor;
                branch = active;
                identified = [true; 3];
                for order in orders.iter_mut() {
                    order.fill(0.);
                    order[0] = floor;
                }
            }
        };
        if self.nonnegative {
            apply(0., HybridCbGradientBranch::Zero);
        }
        if let Some(ratio) = self.conversion_ratio {
            apply(ratio * log_spot.exp(), HybridCbGradientBranch::Conversion);
        }
        if !value.is_finite()
            || orders
                .iter()
                .any(|order| order.iter().any(|x| !x.is_finite()))
        {
            return Err(CbPricingError::NonFiniteResult);
        }
        Ok((branch, identified))
    }

    /// Value-only query with the same legal/domain checks and exact obstacles as `eval`.
    pub fn eval_value(
        &self,
        state: HybridCbConditionalState,
        key: &EventStateKey,
    ) -> Result<f64, CbPricingError> {
        self.check_state(state, key)?;
        let mut value =
            self.tensor
                .eval_value_clenshaw(state.log_spot, state.rate_z, state.hazard_y);
        if !value.is_finite() {
            return Err(CbPricingError::NonFiniteResult);
        }
        if self.nonnegative {
            value = value.max(0.0);
        }
        if let Some(ratio) = self.conversion_ratio {
            value = value.max(ratio * state.log_spot.exp());
        }
        if !value.is_finite() {
            return Err(CbPricingError::NonFiniteResult);
        }
        Ok(value)
    }

    /// Same strict domain and obstacle branches as the scalar query. Ties retain the incoming branch derivative.
    pub fn eval_value_gradient(
        &self,
        state: HybridCbConditionalState,
        key: &EventStateKey,
    ) -> Result<HybridCb3DValueGradient, CbPricingError> {
        self.check_state(state, key)?;
        let mut v = self
            .tensor
            .eval_clenshaw([state.log_spot, state.rate_z, state.hazard_y]);
        let (branch, identified_axes) =
            self.apply_obstacles(state.log_spot, &mut v.value, &mut [&mut v.gradient])?;
        Ok(HybridCb3DValueGradient {
            value: v.value,
            gradient: v.gradient,
            branch,
            identified_axes,
        })
    }

    pub fn eval_jet3_clenshaw(
        &self,
        state: HybridCbConditionalState,
        key: &EventStateKey,
    ) -> Result<HybridCb3DJetOrder3, CbPricingError> {
        self.check_state(state, key)?;
        let mut jet =
            self.tensor
                .eval_jet3_clenshaw([state.log_spot, state.rate_z, state.hazard_y]);
        let (branch, identified_axes) = self.apply_obstacles(
            state.log_spot,
            &mut jet.value,
            &mut [
                &mut jet.gradient,
                &mut jet.hessian_upper,
                &mut jet.third_upper,
            ],
        )?;
        Ok(HybridCb3DJetOrder3 {
            jet,
            branch,
            identified_axes,
        })
    }

    pub fn eval_value_gradient_hessian(
        &self,
        state: HybridCbConditionalState,
        key: &EventStateKey,
    ) -> Result<HybridCb3DValueGradientHessian, CbPricingError> {
        self.check_state(state, key)?;
        let mut v = self
            .tensor
            .eval_jet_clenshaw([state.log_spot, state.rate_z, state.hazard_y]);
        let (branch, identified_axes) = self.apply_obstacles(
            state.log_spot,
            &mut v.value,
            &mut [&mut v.gradient, &mut v.hessian_upper],
        )?;
        Ok(HybridCb3DValueGradientHessian {
            value: v.value,
            gradient: v.gradient,
            hessian_upper: v.hessian_upper,
            branch,
            identified_axes,
        })
    }

    /// Exact stored horizon and event key required; no clipping, fallback or MC.
    pub fn eval(
        &self,
        state: HybridCbConditionalState,
        key: &EventStateKey,
    ) -> Result<HybridCb3DEval, CbPricingError> {
        self.check_state(state, key)?;
        let v = self
            .tensor
            .eval_with_derivatives(state.log_spot, state.rate_z, state.hazard_y);
        if [
            v.value, v.dv_dx, v.d2v_dx2, v.dv_dz, v.dv_dy, v.d2v_dxz, v.d2v_dxy,
        ]
        .iter()
        .any(|x| !x.is_finite())
        {
            return Err(CbPricingError::NonFiniteResult);
        }
        let spot = state.log_spot.exp();
        let mut result = HybridCb3DEval {
            value: v.value,
            delta: v.dv_dx / spot,
            gamma: (v.d2v_dx2 - v.dv_dx) / spot / spot,
            dv_dz: v.dv_dz,
            dv_dy: v.dv_dy,
            d2v_dsdz: v.d2v_dxz / spot,
            d2v_dsdy: v.d2v_dxy / spot,
        };
        if self.nonnegative && result.value < 0.0 {
            result = HybridCb3DEval {
                value: 0.0,
                delta: 0.0,
                gamma: 0.0,
                dv_dz: 0.0,
                dv_dy: 0.0,
                d2v_dsdz: 0.0,
                d2v_dsdy: 0.0,
            };
        }
        if let Some(ratio) = self.conversion_ratio
            && ratio * spot > result.value
        {
            result = HybridCb3DEval {
                value: ratio * spot,
                delta: ratio,
                gamma: 0.0,
                dv_dz: 0.0,
                dv_dy: 0.0,
                d2v_dsdz: 0.0,
                d2v_dsdy: 0.0,
            };
        }
        if [
            result.value,
            result.delta,
            result.gamma,
            result.dv_dz,
            result.dv_dy,
            result.d2v_dsdz,
            result.d2v_dsdy,
        ]
        .iter()
        .any(|v| !v.is_finite())
        {
            return Err(CbPricingError::NonFiniteResult);
        }
        Ok(result)
    }
}

/// Full exogenous path, including the tail after sampled default. Discount and
/// survival are from the supplied horizon. Legal settlement is not simulated.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HybridCbPathPoint {
    pub state: HybridCbConditionalState,
    pub discount: f64,
    pub survival: f64,
    /// Sampled Cox default only; dated legal termination is caller-owned.
    pub defaulted: bool,
}

impl PreparedHybridCbModel {
    fn surface_contract(&self, time: f64) -> Result<ResolvedConvertibleBond, CbPricingError> {
        let c = &self.contract;
        let date = c
            .valuation_date
            .add_days((time * 365.0 + 1e-10).floor() as i32);
        crate::resolve_contract(c.spec.clone(), &c.calendar, date, None)
    }

    fn validate_surface_config(&self, cfg: &LsmcConfig) -> Result<(), CbPricingError> {
        validate_dynamics_config(&self.market, cfg)?;
        if cfg.steps_per_year != self.steps_per_year
            || cfg.enable_auto_downward_reset
            || cfg.endogenous_reset.is_some()
            || cfg.face_value_delisting.is_some()
            || cfg.daily_suspension_probability.is_some()
            || cfg.dilution.is_some()
            || cfg.mandatory_terms.is_some()
        {
            return Err(CbPricingError::UnsupportedClause(
                "surface requires the prepared grid and deterministic vanilla conversion terms"
                    .into(),
            ));
        }
        Ok(())
    }

    /// Same issuer law on the common horizon; bond maturities and payoffs may differ.
    pub fn validate_issuer_compatibility(&self, other: &Self) -> Result<(), CbPricingError> {
        let a = &self.market;
        let b = &other.market;
        let end = self.times.last().unwrap().min(*other.times.last().unwrap());
        let mut boundaries: Vec<_> = self
            .times
            .iter()
            .chain(&other.times)
            .copied()
            .filter(|t| *t <= end)
            .collect();
        for m in [a, b] {
            if let Some(c) = &m.credit_curve {
                boundaries.extend(c.pillar_times.iter().copied().filter(|t| *t < end));
            }
        }
        boundaries.sort_by(f64::total_cmp);
        boundaries.dedup();
        let mismatch = a.valuation_date != b.valuation_date
            || a.currency != b.currency
            || a.discount_curve != b.discount_curve
            || a.credit_recovery
                .unwrap_or(self.contract.spec.spec.default_terms.recovery_rate)
                != b.credit_recovery
                    .unwrap_or(other.contract.spec.spec.default_terms.recovery_rate)
            || self.contract.spec.spec.default_terms.policy
                != other.contract.spec.spec.default_terms.policy
            || self.contract.spec.spec.default_terms.accrued_coupon
                != other.contract.spec.spec.default_terms.accrued_coupon
            || self.contract.spec.spec.default_terms.default_date
                != other.contract.spec.spec.default_terms.default_date
            || a.credit_curve.as_ref().map(|c| c.reference_date)
                != b.credit_curve.as_ref().map(|c| c.reference_date)
            || !financial_near(
                self.model.hazard_mean_reversion,
                other.model.hazard_mean_reversion,
            )
            || !financial_near(
                self.model.hazard_log_volatility,
                other.model.hazard_log_volatility,
            )
            || !financial_near(
                self.model.rate_mean_reversion,
                other.model.rate_mean_reversion,
            )
            || !financial_near(self.model.rate_volatility, other.model.rate_volatility)
            || !financial_near(
                self.model.rate_hazard_correlation,
                other.model.rate_hazard_correlation,
            )
            || boundaries.windows(2).any(|w| {
                let t = w[0] + 0.5 * (w[1] - w[0]);
                !financial_near(a.hazard_rate(t), b.hazard_rate(t))
                    || !financial_near(self.hazard_scale_at(t), other.hazard_scale_at(t))
            });
        if mismatch {
            Err(invalid(
                "conflicting prepared issuer credit, recovery or hazard dynamics",
            ))
        } else {
            Ok(())
        }
    }

    pub fn contract(&self) -> &ResolvedConvertibleBond {
        &self.contract
    }
    pub fn market(&self) -> &ConvertibleMarketSnapshot {
        &self.market
    }
    pub fn model(&self) -> &HwHazardCbModel {
        &self.model
    }
    pub fn times(&self) -> &[f64] {
        &self.times
    }
    pub fn survival_scales(&self) -> &[f64] {
        &self.survival_scales
    }
    pub fn steps_per_year(&self) -> usize {
        self.steps_per_year
    }

    /// Frozen piecewise intensity scale at absolute time. Shared grids may
    /// refine a calibrated cell without replacing its time-zero scale law.
    pub fn hazard_scale_at(&self, time: f64) -> f64 {
        if !time.is_finite() || time < 0.0 {
            return f64::NAN;
        }
        let index = self.times.partition_point(|t| *t <= time).saturating_sub(1);
        self.survival_scales.get(index).copied().unwrap_or(0.0)
    }
    /// Safeguarded Newton iterations by cell. Direct and bisection solves use zero.
    pub fn calibration_iterations(&self) -> &[usize] {
        &self.calibration_iterations
    }

    /// Reuses the prepared four-innovation transition and absolute-grid antithetic RNG addresses.
    /// `log_spot` is the alive (pre-default-jump) shadow stock; a defaulted
    /// point is not a live equity/CB claim. Corporate-action spot maps require
    /// legal replay and are rejected here. No optional local-variance override.
    pub fn sample_path_trajectory(
        &self,
        state: HybridCbConditionalState,
        seed: u64,
        path: usize,
    ) -> Result<Vec<HybridCbPathPoint>, CbPricingError> {
        if !self.contract.spec.spec.corporate_actions.is_empty() {
            return Err(CbPricingError::UnsupportedClause(
                "trajectory requires external corporate-action replay".into(),
            ));
        }
        let first = self
            .times
            .binary_search_by(|t| t.total_cmp(&state.horizon_time))
            .map_err(|_| invalid("trajectory horizon must be on the prepared grid"))?;
        if [state.log_spot, state.rate_z, state.hazard_y]
            .iter()
            .any(|x| !x.is_finite())
            || !state.log_spot.exp().is_finite()
            || state.log_spot.exp() <= 0.0
        {
            return Err(invalid("invalid trajectory initial state"));
        }
        let dynamics = HybridDynamics {
            prepared: self,
            state,
            calendar_offset: 0.0,
            times: self.times.clone(),
            intervals: self.intervals.clone(),
            local_variance: None,
            capture: None,
            factor_tail: true,
        };
        let mut result = vec![HybridCbPathPoint {
            state,
            discount: 1.0,
            survival: 1.0,
            defaulted: false,
        }];
        let rng = PhiloxRng::new(seed);
        for i in first..self.intervals.len() {
            let previous = *result.last().unwrap();
            let mut normals = rng.normal4((path / 2) as u64, (i + 1) as u32);
            if path % 2 == 1 {
                normals.iter_mut().for_each(|v| *v = -*v);
            }
            let step = dynamics.step(
                i,
                // No local-variance override: spot is unused by this transition.
                previous.state.log_spot.min(700.0).exp(),
                [previous.state.rate_z, previous.state.hazard_y],
                normals,
            )?;
            let survival = previous.survival * (-step.hazard_integral).exp();
            let mut log_spot = previous.state.log_spot + step.log_return;
            let mut spot = log_spot.exp();
            for dividend in &self.market.dividends {
                let time = (dividend.date - self.market.valuation_date) as f64 / 365.0;
                if time > self.times[i] + 1e-12 && time <= self.times[i + 1] + 1e-12 {
                    if spot.is_finite() {
                        spot = (spot - dividend.amount).max(1e-12);
                    } else {
                        log_spot += (-dividend.amount * (-log_spot).exp()).ln_1p();
                    }
                }
            }
            if spot.is_finite() {
                log_spot = spot.ln();
            }
            // Retain finite log-factor tails even when the alive shadow stock
            // exceeds f64 cash range. A zero-survival horizon never prices it.
            if !log_spot.is_finite() {
                return Err(CbPricingError::NonFiniteResult);
            }
            let discount = previous.discount * step.discount;
            if !discount.is_finite() || !survival.is_finite() {
                return Err(CbPricingError::NonFiniteResult);
            }
            result.push(HybridCbPathPoint {
                state: HybridCbConditionalState {
                    horizon_time: self.times[i + 1],
                    log_spot,
                    rate_z: step.factors[0],
                    hazard_y: step.factors[1],
                },
                discount,
                survival,
                defaulted: previous.defaulted
                    || rng.uniform4((path / 2) as u64, (i as u32 + 1).wrapping_add(0x4000))[1]
                        < -(-step.hazard_integral).exp_m1(),
            });
        }
        Ok(result)
    }
}

/// For an alive, unexercised bond the surface is ex-cashflow/dividend and
/// includes the current conversion obstacle. At maturity it is settled (zero),
/// not the cum-redemption payoff or a pending settlement claim.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HybridCbEventSide {
    PreEvent,
    PostEvent,
}

#[derive(Clone, Debug)]
pub struct HybridCbHorizonRequest {
    /// Must already belong to the immutable prepared grid.
    pub horizon_time: f64,
    pub bounds: [(f64, f64); 3],
    pub degrees: [usize; 3],
}

#[derive(Clone, Debug)]
pub struct HybridCbSurfaceRequest {
    pub horizons: Vec<HybridCbHorizonRequest>,
    /// One training simulation/rollback; out-of-sample policy resimulation is
    /// not supported here. Whole antithetic clusters are held out for diagnostics.
    pub config: LsmcConfig,
}

#[derive(Clone, Debug)]
pub struct HybridCbHorizonSlice {
    pub value: HybridCbChebyshevSlice3D,
    /// Straight cash-bond floor, independent of spot. This is an asset-swap
    /// floor only when the swap uses this same cash/recovery convention.
    pub floor: HybridCbChebyshevSlice3D,
    pub event_side: HybridCbEventSide,
    pub training_samples: usize,
    pub held_out_samples: usize,
    /// Against noisy held-out continuation targets, not an absolute price or
    /// policy-error certificate. Tensor interpolation error is reported separately.
    pub held_out_value_rmse: f64,
    pub held_out_floor_rmse: f64,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HybridCbSurfaceDiagnostics {
    pub training_paths: usize,
    pub training_rollbacks: usize,
    /// Channel projection solves; excludes the LSMC exercise-policy fits.
    pub regression_solves: usize,
    pub conditional_amc_calls: usize,
    pub legal_states: usize,
    pub stored_coefficients: usize,
    pub tensor_nodes: usize,
    pub tensor_checks: usize,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HybridCbSurfaceEval {
    pub value: HybridCb3DEval,
    pub floor: HybridCb3DEval,
}

/// Regression-derived approximation from one captured AMC rollback. No pricing
/// engine, RNG or prepared model is retained: queries only evaluate two tensors
/// and the exact conversion obstacle. There is no interpolation across time.
#[derive(Clone, Debug)]
pub struct HybridCbChebyshevSurface {
    slices: Vec<HybridCbHorizonSlice>,
    diagnostics: HybridCbSurfaceDiagnostics,
    provenance: HybridSurfaceProvenance,
}

// Typed immutable inputs, not a fingerprint or a retained pricing engine.
#[derive(Clone, Debug)]
struct HybridSurfaceProvenance {
    contract: ResolvedConvertibleBond,
    market: ConvertibleMarketSnapshot,
    model: HwHazardCbModel,
    times: Vec<f64>,
    survival_scales: Vec<f64>,
    steps_per_year: usize,
}

fn financial_near(a: f64, b: f64) -> bool {
    a.is_finite() && b.is_finite() && (a - b).abs() <= 1e-12 * a.abs().max(b.abs()).max(1.0)
}

fn financial_slice_near(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(&x, &y)| financial_near(x, y))
}

fn hybrid_parameters(m: &HwHazardCbModel) -> [f64; 8] {
    [
        m.rate_mean_reversion,
        m.rate_volatility,
        m.hazard_mean_reversion,
        m.hazard_log_volatility,
        m.equity_rate_correlation,
        m.equity_hazard_correlation,
        m.rate_hazard_correlation,
        m.default_stock_jump_fraction,
    ]
}

impl HybridCbChebyshevSurface {
    fn patch_contract(
        &self,
        prepared: &PreparedHybridCbModel,
        time: f64,
    ) -> Result<ResolvedConvertibleBond, CbPricingError> {
        self.validate_prepared_model(prepared)?;
        if time >= *prepared.times.last().unwrap()
            || prepared
                .times
                .binary_search_by(|x| x.total_cmp(&time))
                .is_err()
        {
            return Err(invalid("risk patch requires a live prepared-grid horizon"));
        }
        prepared.surface_contract(time)
    }

    /// Prepare or replace a live-grid horizon with a conditioned local pricing patch. Preparation
    /// costs (including held-out checks) are explicit; queries never launch an AMC or clamp.
    pub fn with_conditioned_risk_patch(
        &self,
        prepared: &PreparedHybridCbModel,
        horizon_time: f64,
        bounds: [(f64, f64); 3],
        degrees: [usize; 3],
        config: &LsmcConfig,
    ) -> Result<Self, CbPricingError> {
        let canonical = self.patch_contract(prepared, horizon_time)?;
        prepared.validate_surface_config(config)?;
        if degrees.iter().any(|n| *n < 2) {
            return Err(invalid(
                "conditioned risk patches require at least quadratic identified axes",
            ));
        }
        // The key describes the contractual ledger. The post-event mark excludes
        // cash already paid on the horizon, just like the captured continuation.
        let key = canonical.event_state_key(&canonical.calendar);
        let c = &prepared.contract;
        let rolled =
            crate::try_roll_cb_lifecycle(c, canonical.valuation_date - c.valuation_date, None)?
                .contract;
        let eval = |x, z, y| {
            price_hybrid_amc_cb_conditioned(
                &rolled,
                prepared,
                HybridCbConditionalState {
                    horizon_time,
                    log_spot: x,
                    rate_z: z,
                    hazard_y: y,
                },
                None,
                config,
            )
        };
        let value = fit_hybrid_cb_chebyshev_slice_3d(
            horizon_time,
            key.clone(),
            bounds,
            degrees,
            |x, z, y| eval(x, z, y).map(|r| r.total_price),
        )?;
        let mut floor = fit_hybrid_cb_chebyshev_slice_3d(
            horizon_time,
            key,
            bounds,
            [0, degrees[1], degrees[2]],
            |x, z, y| eval(x, z, y).map(|r| r.bond_floor),
        )?;
        floor.independent_axes[0] = true;
        let mut out = self.insert_risk_patch(&canonical, value, floor)?;
        out.diagnostics.conditional_amc_calls +=
            (degrees[0] + 1) * (degrees[1] + 1) * (degrees[2] + 1)
                + (degrees[1] + 1) * (degrees[2] + 1)
                + 54;
        Ok(out)
    }

    /// Explicit backend-supplied local pricing/risk channel. The caller owns the
    /// backend approximation error; typed provenance, event side and axes are checked here.
    pub fn with_local_risk_patch(
        &self,
        prepared: &PreparedHybridCbModel,
        value: HybridCbChebyshevSlice3D,
        floor: HybridCbChebyshevSlice3D,
    ) -> Result<Self, CbPricingError> {
        let canonical = self.patch_contract(prepared, value.horizon_time)?;
        self.insert_risk_patch(&canonical, value, floor)
    }

    fn insert_risk_patch(
        &self,
        rolled: &ResolvedConvertibleBond,
        mut value: HybridCbChebyshevSlice3D,
        mut floor: HybridCbChebyshevSlice3D,
    ) -> Result<Self, CbPricingError> {
        let time = value.horizon_time;
        let key = rolled.event_state_key(&rolled.calendar);
        if floor.horizon_time != time
            || value.event_state_key != key
            || floor.event_state_key != key
            || value.tensor.degrees().contains(&0)
            || floor.tensor.degrees()[1..].contains(&0)
            || value.tensor.bounds() != floor.tensor.bounds()
        {
            return Err(invalid(
                "risk patch has unidentified axes or incompatible legal/domain state",
            ));
        }
        value.conversion_ratio = rolled
            .conversion_is_available(rolled.valuation_date)
            .then_some(rolled.state.conversion_ratio);
        value.nonnegative = true;
        floor.nonnegative = true;
        floor.independent_axes[0] = floor.tensor.degrees()[0] == 0;
        let mut out = self.clone();
        if let Some(i) = out.slices.iter().position(|s| s.value.horizon_time == time) {
            let old = out.slices.remove(i);
            out.diagnostics.stored_coefficients -=
                old.value.tensor.coefficient_count() + old.floor.tensor.coefficient_count();
        }
        out.diagnostics.stored_coefficients +=
            value.tensor.coefficient_count() + floor.tensor.coefficient_count();
        if out.diagnostics.stored_coefficients > 1_000_000 || out.slices.len() >= 512 {
            return Err(invalid("local risk surface exceeds storage limit"));
        }
        out.diagnostics.tensor_nodes +=
            value.tensor.coefficient_count() + floor.tensor.coefficient_count();
        out.diagnostics.tensor_checks += 54;
        out.diagnostics.legal_states = out.slices.len() + 1;
        out.slices.push(HybridCbHorizonSlice {
            value,
            floor,
            event_side: HybridCbEventSide::PostEvent,
            training_samples: 0,
            held_out_samples: 0,
            held_out_value_rmse: 0.0,
            held_out_floor_rmse: 0.0,
        });
        out.slices
            .sort_by(|a, b| a.value.horizon_time.total_cmp(&b.value.horizon_time));
        Ok(out)
    }

    /// Financial scalars use |a-b| <= 1e-12 max(1,|a|,|b|). Contract/legal state,
    /// grid, optional-curve presence, dates and identifiers must match exactly.
    pub fn validate_prepared_model(
        &self,
        prepared: &PreparedHybridCbModel,
    ) -> Result<(), CbPricingError> {
        let p = &self.provenance;
        let a = &p.market;
        let b = &prepared.market;
        let mut normalized = a.clone();
        let mut matches = financial_near(a.spot, b.spot)
            && financial_slice_near(&a.discount_curve.times, &b.discount_curve.times)
            && financial_slice_near(&a.discount_curve.discounts, &b.discount_curve.discounts);
        normalized.spot = b.spot;
        normalized
            .discount_curve
            .times
            .clone_from(&b.discount_curve.times);
        normalized
            .discount_curve
            .discounts
            .clone_from(&b.discount_curve.discounts);
        if let (Some(x), Some(y)) = (&mut normalized.credit_curve, &b.credit_curve) {
            matches &= financial_slice_near(&x.pillar_times, &y.pillar_times)
                && financial_slice_near(&x.hazard_rates, &y.hazard_rates);
            x.pillar_times.clone_from(&y.pillar_times);
            x.hazard_rates.clone_from(&y.hazard_rates);
        }
        if let (Some(x), Some(y)) = (&mut normalized.borrow_curve, &b.borrow_curve) {
            matches &= financial_slice_near(&x.times, &y.times)
                && financial_slice_near(&x.values, &y.values);
            x.times.clone_from(&y.times);
            x.values.clone_from(&y.values);
        }
        if let (Some(x), Some(y)) = (&mut normalized.credit_recovery, b.credit_recovery) {
            matches &= financial_near(*x, y);
            *x = y;
        }
        if let (Some(x), Some(y)) = (&mut normalized.equity_surface, &b.equity_surface) {
            matches &= financial_near(x.spot, y.spot)
                && financial_near(x.flat_volatility, y.flat_volatility);
            x.spot = y.spot;
            x.flat_volatility = y.flat_volatility;
        }
        if normalized.dividends.len() == b.dividends.len() {
            for (x, y) in normalized.dividends.iter_mut().zip(&b.dividends) {
                matches &= financial_near(x.amount, y.amount);
                x.amount = y.amount;
            }
        }
        if !matches
            || normalized != *b
            || p.contract != prepared.contract
            || !financial_slice_near(
                &hybrid_parameters(&p.model),
                &hybrid_parameters(&prepared.model),
            )
            || p.times != prepared.times
            || p.steps_per_year != prepared.steps_per_year
            || !financial_slice_near(&p.survival_scales, &prepared.survival_scales)
        {
            return Err(invalid(
                "surface financial provenance does not match prepared model",
            ));
        }
        Ok(())
    }

    fn post_event_slice(
        &self,
        time: f64,
        side: HybridCbEventSide,
    ) -> Result<&HybridCbHorizonSlice, CbPricingError> {
        if side != HybridCbEventSide::PostEvent {
            return Err(invalid("surface only supports post-event queries"));
        }
        self.slices
            .binary_search_by(|s| s.value.horizon_time.total_cmp(&time))
            .map(|index| &self.slices[index])
            .map_err(|_| invalid("surface horizon was not captured"))
    }

    pub fn eval_values_at_horizon(
        &self,
        state: HybridCbConditionalState,
        key: &EventStateKey,
        side: HybridCbEventSide,
    ) -> Result<(f64, f64), CbPricingError> {
        let slice = self.post_event_slice(state.horizon_time, side)?;
        Ok((
            slice.value.eval_value(state, key)?,
            slice.floor.eval_value(state, key)?,
        ))
    }
    pub fn eval_jets3_at_horizon(
        &self,
        state: HybridCbConditionalState,
        key: &EventStateKey,
        side: HybridCbEventSide,
    ) -> Result<(HybridCb3DJetOrder3, HybridCb3DJetOrder3), CbPricingError> {
        let slice = self.post_event_slice(state.horizon_time, side)?;
        Ok((
            slice.value.eval_jet3_clenshaw(state, key)?,
            slice.floor.eval_jet3_clenshaw(state, key)?,
        ))
    }

    pub fn eval_value_gradients_at_horizon(
        &self,
        state: HybridCbConditionalState,
        key: &EventStateKey,
        side: HybridCbEventSide,
    ) -> Result<HybridCbSurfaceValueGradientEval, CbPricingError> {
        let slice = self.post_event_slice(state.horizon_time, side)?;
        Ok(HybridCbSurfaceValueGradientEval {
            value: slice.value.eval_value_gradient(state, key)?,
            floor: slice.floor.eval_value_gradient(state, key)?,
        })
    }

    pub fn slices(&self) -> &[HybridCbHorizonSlice] {
        &self.slices
    }
    pub fn diagnostics(&self) -> &HybridCbSurfaceDiagnostics {
        &self.diagnostics
    }

    pub fn eval(
        &self,
        state: HybridCbConditionalState,
        key: &EventStateKey,
        side: HybridCbEventSide,
    ) -> Result<HybridCbSurfaceEval, CbPricingError> {
        let slice = self.post_event_slice(state.horizon_time, side)?;
        Ok(HybridCbSurfaceEval {
            value: slice.value.eval(state, key)?,
            floor: slice.floor.eval(state, key)?,
        })
    }
}

struct SurfaceCapture<'a> {
    prepared: &'a PreparedHybridCbModel,
    request: &'a HybridCbSurfaceRequest,
    slices: std::cell::RefCell<Vec<HybridCbHorizonSlice>>,
}

impl SurfaceCapture<'_> {
    fn key(&self, time: f64) -> Result<EventStateKey, CbPricingError> {
        let rolled = self.prepared.surface_contract(time)?;
        Ok(rolled.event_state_key(&rolled.calendar))
    }

    fn fit(
        &self,
        time: f64,
        coordinates: &[[f64; 3]],
        values: &[f64],
        floors: &[f64],
        path_indices: &[usize],
        conversion_ratio: Option<f64>,
    ) -> Result<(), CbPricingError> {
        let request = self
            .request
            .horizons
            .iter()
            .find(|h| h.horizon_time == time)
            .ok_or_else(|| invalid("unrequested surface capture"))?;
        if coordinates.len() < 80 {
            return Err(invalid(
                "insufficient surviving paths for surface regression",
            ));
        }
        let n = coordinates.len() as f64;
        let means: [f64; 3] =
            std::array::from_fn(|d| coordinates.iter().map(|x| x[d]).sum::<f64>() / n);
        let scales: [f64; 3] = std::array::from_fn(|d| {
            (coordinates
                .iter()
                .map(|x| (x[d] - means[d]).powi(2))
                .sum::<f64>()
                / n)
                .sqrt()
        });
        for d in 0..3 {
            let (lo, hi) = request.bounds[d];
            let min = coordinates
                .iter()
                .map(|x| x[d])
                .fold(f64::INFINITY, f64::min);
            let max = coordinates
                .iter()
                .map(|x| x[d])
                .fold(f64::NEG_INFINITY, f64::max);
            let tolerance = 1e-12 * means[d].abs().max(1.0);
            if lo < min - tolerance
                || hi > max + tolerance
                || (scales[d] <= tolerance && (lo != hi || (lo - means[d]).abs() > tolerance))
            {
                return Err(invalid("surface domain exceeds observed factor coverage"));
            }
        }
        // A rectangular domain may not vary along a direction absent from a
        // singular joint cloud, even when every marginal has positive variance.
        let mut row_space: Vec<[f64; 3]> = Vec::new();
        for i in 0..3 {
            let mut row: [f64; 3] = std::array::from_fn(|j| {
                if scales[i] <= 1e-12 || scales[j] <= 1e-12 {
                    0.0
                } else {
                    coordinates
                        .iter()
                        .map(|c| (c[i] - means[i]) * (c[j] - means[j]))
                        .sum::<f64>()
                        / (n * scales[i] * scales[j])
                }
            });
            for b in &row_space {
                let dot = (0..3).map(|j| row[j] * b[j]).sum::<f64>();
                for j in 0..3 {
                    row[j] -= dot * b[j];
                }
            }
            let norm = row.iter().map(|v| v * v).sum::<f64>().sqrt();
            if norm > 1e-8 {
                row_space.push(row.map(|v| v / norm));
            }
        }
        for d in 0..3 {
            if request.bounds[d].0 != request.bounds[d].1
                && 1.0 - row_space.iter().map(|b| b[d] * b[d]).sum::<f64>() > 1e-8
            {
                return Err(invalid(
                    "surface domain varies outside the joint factor cloud's rank",
                ));
            }
        }
        // Marginal bounds alone also admit unvisited tails. Require local joint
        // support at nodes and rectangle corners, including degree-zero axes.
        let [nx, nz, ny] = request.degrees;
        let mut nodes = ChebyshevTensor3D::nodes(nx, nz, ny, request.bounds).map_err(invalid)?;
        for (d, axis) in nodes.iter_mut().enumerate() {
            if request.degrees[d] == 0 && request.bounds[d].0 != request.bounds[d].1 {
                axis.extend([request.bounds[d].0, request.bounds[d].1]);
            }
        }
        for &x in &nodes[0] {
            for &z in &nodes[1] {
                for &y in &nodes[2] {
                    let point = [x, z, y];
                    let nearby = coordinates
                        .iter()
                        .filter(|c| {
                            (0..3)
                                .filter(|d| scales[*d] > 1e-12)
                                .map(|d| ((c[d] - point[d]) / scales[d]).powi(2))
                                .sum::<f64>()
                                <= 1.0
                        })
                        .take(8)
                        .count();
                    if nearby < 8 {
                        return Err(invalid(
                            "surface tensor node has insufficient joint path coverage",
                        ));
                    }
                }
            }
        }
        let log_k = self.prepared.contract.state.conversion_price.ln();
        let basis = |c: [f64; 3], floor: bool| {
            crate::lsmc::hybrid_continuation_basis(
                if floor { 0.0 } else { c[0] - log_k },
                c[1],
                c[2],
            )
        };
        let degree = match self.request.config.basis_degree {
            0 => 1,
            1 => 4,
            2 => 10,
            _ => 17,
        };
        let train = path_indices.iter().filter(|p| (*p / 2) % 5 != 0).count();
        let held_out = coordinates.len() - train;
        if train < 64 || held_out < 8 {
            return Err(invalid("insufficient independent surface holdout clusters"));
        }
        let fit = |targets: &[f64], floor: bool| -> Result<([f64; 20], f64), CbPricingError> {
            let mut gram = [[0.0; 20]; 20];
            let mut rhs = [0.0; 20];
            let mut squared_weight = 0.0;
            for (i, c) in coordinates.iter().enumerate() {
                if (path_indices[i] / 2) % 5 == 0 {
                    continue;
                }
                let b = basis(*c, floor);
                // Localize the convertible projection to its requested spot
                // region: a global cubic fitted to far-tail terminal payoffs
                // biases an otherwise well-covered near-strike continuation.
                let (lo, hi) = request.bounds[0];
                let weight = if floor || lo == hi {
                    1.0
                } else {
                    (-0.5 * ((c[0] - (lo + 0.5 * (hi - lo))) / (0.5 * (hi - lo))).powi(2)).exp()
                };
                squared_weight += weight * weight;
                for j in 0..degree {
                    rhs[j] += weight * b[j] * targets[i];
                    for k in 0..degree {
                        gram[j][k] += weight * b[j] * b[k];
                    }
                }
            }
            if gram[0][0].powi(2) < 32.0 * squared_weight || squared_weight == 0.0 {
                return Err(invalid(
                    "insufficient effective paths for local surface regression",
                ));
            }
            if !crate::lsmc::solve_scaled_stack(&gram, &mut rhs, degree) {
                return Err(invalid("surface continuation regression is rank deficient"));
            }
            let squared = coordinates
                .iter()
                .enumerate()
                .filter(|(i, _)| (path_indices[*i] / 2) % 5 == 0)
                .map(|(i, c)| {
                    let b = basis(*c, floor);
                    let predicted = (0..degree).map(|k| rhs[k] * b[k]).sum::<f64>();
                    (predicted - targets[i]).powi(2)
                })
                .sum::<f64>();
            if rhs.iter().any(|x| !x.is_finite()) || !squared.is_finite() {
                return Err(CbPricingError::NonFiniteResult);
            }
            Ok((rhs, (squared / held_out as f64).sqrt()))
        };
        let (v, value_rmse) = fit(values, false)?;
        let (f, floor_rmse) = fit(floors, true)?;
        let eval = |coef: &[f64; 20], c: [f64; 3], floor: bool| {
            let b = basis(c, floor);
            (0..degree).map(|i| coef[i] * b[i]).sum::<f64>()
        };
        let key = self.key(time)?;
        let mut value = fit_hybrid_cb_chebyshev_slice_3d(
            time,
            key.clone(),
            request.bounds,
            request.degrees,
            |x, z, y| eval(&v, [x, z, y], false),
        )?;
        value.conversion_ratio = conversion_ratio;
        value.nonnegative = true;
        let mut floor =
            fit_hybrid_cb_chebyshev_slice_3d(time, key, request.bounds, [0, nz, ny], |x, z, y| {
                eval(&f, [x, z, y], true)
            })?;
        floor.nonnegative = true;
        floor.independent_axes[0] = true;
        self.slices.borrow_mut().push(HybridCbHorizonSlice {
            value,
            floor,
            event_side: HybridCbEventSide::PostEvent,
            training_samples: train,
            held_out_samples: held_out,
            held_out_value_rmse: value_rmse,
            held_out_floor_rmse: floor_rmse,
        });
        Ok(())
    }
}

/// One shared forward simulation/backward captured-continuation pass, not MC at
/// tensor nodes. Admits immediate-settlement vanilla conversion with deterministic
/// legal state and cash recovery only. Triggers, notices, resets, corporate actions
/// and collateral/settlement state require a future state-indexed backend.
///
/// Fits cost the AMC rollback, worst-case O(N*sum M) joint-coverage checks,
/// and O(sum M*(nx+nz+ny)) tensor transforms;
/// storage/query cost is O(sum M)/O(M). Regression/policy and tail-coverage errors
/// are distinct from the held-out interpolation errors. Root domains must collapse
/// to the initial state; maturity is post-settlement zero.
pub fn fit_hybrid_cb_chebyshev_surface(
    prepared: &PreparedHybridCbModel,
    request: &HybridCbSurfaceRequest,
) -> Result<HybridCbChebyshevSurface, CbPricingError> {
    let s = &prepared.contract.spec.spec;
    let cfg = &request.config;
    prepared.validate_surface_config(cfg)?;
    if cfg.out_of_sample_evaluation
        || !s.issuer_calls.is_empty()
        || !s.holder_puts.is_empty()
        || !s.resets.is_empty()
        || !s.corporate_actions.is_empty()
        || s.make_whole.is_some()
        || s.default_terms.default_date.is_some()
        || !s.default_terms.policy.deterministic_supported()
        || prepared.model.default_stock_jump_fraction != 1.0
        || s.credit_support.secured
        || s.credit_support.guarantor.is_some()
        || s.conversion.mandatory_conversion_date.is_some()
        || s.conversion.settlement_lag_days != 0
        || s.conversion_settlement.settlement_lag_days != 0
        || s.conversion.accrued_interest
        || s.conversion_settlement.accrued_interest_on_conversion
        || !s.conversion.fractional_cash_in_lieu
        || !s.conversion_settlement.fractional_cash_in_lieu
        || prepared
            .contract
            .events_on(prepared.contract.valuation_date)
            .iter()
            .any(|e| e.cash_amount != 0.0)
    {
        return Err(CbPricingError::UnsupportedClause("captured surface requires deterministic legal state, immediate conversion, cash recovery and one training rollback".into()));
    }
    let fresh = prepared.surface_contract(0.0)?;
    if fresh.state != prepared.contract.state || fresh.event_book != prepared.contract.event_book {
        return Err(CbPricingError::UnsupportedClause(
            "captured surface cannot replace historical state, events or exercise priority".into(),
        ));
    }
    if request.horizons.is_empty() || request.horizons.len() > 512 {
        return Err(invalid("surface requires 1..=512 horizons"));
    }
    let maturity = *prepared
        .times
        .last()
        .ok_or_else(|| invalid("empty prepared grid"))?;
    let root = [prepared.market.spot.ln(), 0.0, 0.0];
    let mut horizons = request.horizons.iter().collect::<Vec<_>>();
    horizons.sort_by(|a, b| a.horizon_time.total_cmp(&b.horizon_time));
    let mut stored = 0usize;
    let mut work = 0usize;
    for (i, h) in horizons.iter().enumerate() {
        if !h.horizon_time.is_finite()
            || h.horizon_time < 0.0
            || h.horizon_time > maturity
            || prepared
                .times
                .binary_search_by(|t| t.total_cmp(&h.horizon_time))
                .is_err()
            || (i > 0 && horizons[i - 1].horizon_time == h.horizon_time)
        {
            return Err(invalid(
                "surface horizons must be distinct members of the prepared grid",
            ));
        }
        let [nx, nz, ny] = h.degrees;
        ChebyshevTensor3D::nodes(nx, nz, ny, h.bounds).map_err(invalid)?;
        if h.bounds[0].0.exp() <= 0.0 || !h.bounds[0].1.exp().is_finite() {
            return Err(invalid("invalid surface spot domain"));
        }
        if h.horizon_time == 0.0
            && (h.degrees != [0; 3] || (0..3).any(|d| h.bounds[d] != (root[d], root[d])))
        {
            return Err(invalid("one training pass identifies only the scalar root"));
        }
        let count = (nx + 2) * (nz + 1) * (ny + 1); // V plus the spot-independent F channel.
        stored = stored
            .checked_add(count)
            .ok_or_else(|| invalid("surface size overflow"))?;
        let capture_work = if h.horizon_time > 0.0 && h.horizon_time < maturity {
            cfg.num_paths
                .checked_mul(count + 800)
                .ok_or_else(|| invalid("surface work overflow"))?
        } else {
            0
        };
        work = work
            .checked_add(count * (nx + nz + ny + 3))
            .and_then(|w| w.checked_add(capture_work))
            .ok_or_else(|| invalid("surface work overflow"))?;
        if stored > 1_000_000 || work > 128_000_000 {
            return Err(CbPricingError::ResourceLimit(
                "surface tensor storage/transform bound exceeded".into(),
            ));
        }
    }
    let capture = SurfaceCapture {
        prepared,
        request,
        slices: std::cell::RefCell::new(Vec::new()),
    };
    let dynamics = HybridDynamics {
        prepared,
        state: HybridCbConditionalState {
            horizon_time: 0.0,
            log_spot: root[0],
            rate_z: 0.0,
            hazard_y: 0.0,
        },
        calendar_offset: 0.0,
        times: prepared.times.clone(),
        intervals: prepared.intervals.clone(),
        local_variance: None,
        capture: Some(&capture),
        factor_tail: true,
    };
    let report = price_lsmc_cb_with_dynamics(&prepared.contract, &prepared.market, cfg, &dynamics)?;
    for h in &horizons {
        if h.horizon_time != 0.0 && h.horizon_time != maturity {
            continue;
        }
        let key = capture.key(h.horizon_time)?;
        let value = if h.horizon_time == 0.0 {
            report.total_price
        } else {
            0.0
        };
        let floor = if h.horizon_time == 0.0 {
            report.bond_floor
        } else {
            0.0
        };
        capture.slices.borrow_mut().push(HybridCbHorizonSlice {
            value: fit_hybrid_cb_chebyshev_slice_3d(
                h.horizon_time,
                key.clone(),
                h.bounds,
                h.degrees,
                |_, _, _| value,
            )?,
            floor: fit_hybrid_cb_chebyshev_slice_3d(
                h.horizon_time,
                key,
                h.bounds,
                [0, h.degrees[1], h.degrees[2]],
                |_, _, _| floor,
            )?,
            event_side: HybridCbEventSide::PostEvent,
            training_samples: cfg.num_paths,
            held_out_samples: 0,
            held_out_value_rmse: 0.0,
            held_out_floor_rmse: 0.0,
        });
    }
    let mut slices = capture.slices.into_inner();
    slices.sort_by(|a, b| a.value.horizon_time.total_cmp(&b.value.horizon_time));
    if slices.len() != horizons.len() {
        return Err(invalid("not all requested horizons were captured"));
    }
    let interior = horizons
        .iter()
        .filter(|h| h.horizon_time > 0.0 && h.horizon_time < maturity)
        .count();
    Ok(HybridCbChebyshevSurface {
        provenance: HybridSurfaceProvenance {
            contract: prepared.contract.clone(),
            market: prepared.market.clone(),
            model: prepared.model,
            times: prepared.times.clone(),
            survival_scales: prepared.survival_scales.clone(),
            steps_per_year: prepared.steps_per_year,
        },
        diagnostics: HybridCbSurfaceDiagnostics {
            training_paths: cfg.num_paths,
            training_rollbacks: 1,
            regression_solves: 2 * interior,
            conditional_amc_calls: 0,
            legal_states: slices.len(),
            stored_coefficients: stored,
            tensor_nodes: stored,
            tensor_checks: 54 * slices.len(),
        },
        slices,
    })
}

/// One equity law in a joint simulation. Entities must be supplied in stable ID order.
#[derive(Clone, Debug)]
pub struct HybridCbJointEquity<'a> {
    pub prepared: &'a PreparedHybridCbModel,
    pub issuer_index: usize,
    pub loadings: Vec<f64>,
}

#[derive(Clone, Debug)]
pub struct HybridCbJointIssuer<'a> {
    pub prepared: &'a PreparedHybridCbModel,
    pub loadings: Vec<f64>,
}

#[derive(Clone, Debug)]
pub struct HybridCbJointCounterparty {
    pub base_hazard: f64,
    pub mean_reversion: f64,
    pub log_volatility: f64,
    pub loadings: Vec<f64>,
}

#[derive(Clone, Debug)]
pub struct HybridCbJointPoint {
    pub discount: f64,
    pub equity_states: Vec<HybridCbConditionalState>,
    pub issuer_defaulted: Vec<bool>,
    /// Integrated counterparty intensity over the cell ending at this point.
    pub counterparty_hazard_integral: f64,
    /// Canonically ordered routing counterparties; the scalar selects one legal set.
    pub counterparty_hazard_integrals: Vec<f64>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HybridCbRiskDirection {
    InitialLogSpot { equity_index: usize },
    EquityFlatVolatility { equity_index: usize },
    DomesticParallelZeroRate,
    IssuerParallelHazard { issuer_index: usize },
    CounterpartyBaseHazard,
}

#[derive(Clone, Debug, PartialEq)]
pub struct HybridCbPathTangents {
    pub equity_coordinates: Vec<[f64; 3]>,
    /// Initial-log-spot curvature through cash dividends (other law curvatures are not exposed).
    pub equity_log_spot_second: Vec<f64>,
    pub log_discount: f64,
    /// Cell integral derivative, not cumulative.
    pub counterparty_hazard_integral: f64,
    /// Cumulative likelihood score, with each issuer counted once through its first default.
    pub issuer_default_score: f64,
    pub at_dividend_kink: bool,
    pub counterparty_hazard_integrals: Vec<f64>,
}

#[derive(Clone, Debug)]
pub struct HybridCbJointPathWithTangents {
    pub points: Vec<HybridCbJointPoint>,
    /// Node-major, then caller direction order. Actions/default outcomes are held fixed.
    pub tangents: Vec<Vec<HybridCbPathTangents>>,
}

#[derive(Clone, Debug)]
pub struct HybridCbCreditPoint {
    pub counterparty_intensities: Vec<f64>,
}
#[derive(Clone, Debug)]
pub struct HybridCbJointPathWithCreditStates {
    pub path: HybridCbJointPathWithTangents,
    pub credit: Vec<HybridCbCreditPoint>,
}

/// Exact joint Gaussian innovations; financial transitions stay in the hybrid backend.
/// The common grid includes every prepared boundary; extra dates refine the
/// same frozen intensity-scale law with the existing trapezoidal OU quadrature.
/// Additional dates after maturity are permitted for collateral close-out.
#[derive(Clone, Debug)]
pub struct HybridCbJointSampler<'a> {
    times: Vec<f64>,
    issuers: Vec<HybridCbJointIssuer<'a>>,
    equities: Vec<HybridCbJointEquity<'a>>,
    counterparties: Vec<HybridCbJointCounterparty>,
    counterparty_index: usize,
    factors: Vec<Vec<Vec<f64>>>,
    cp_scales: Vec<Vec<f64>>,
    cp_scale_tangents: Vec<Vec<f64>>,
    issuer_scales: Vec<Vec<f64>>,
    issuer_scale_tangents: Vec<Vec<f64>>,
    rate_shifts: Vec<f64>,
}

fn loading_dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn joint_covariance_factor(c: &[Vec<f64>]) -> Result<Vec<Vec<f64>>, CbPricingError> {
    let n = c.len();
    let scales: Vec<_> = (0..n).map(|i| c[i][i].max(0.0).sqrt()).collect();
    let mut l = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..=i {
            if scales[i] == 0.0 || scales[j] == 0.0 {
                continue;
            }
            let residual =
                c[i][j] / scales[i] / scales[j] - (0..j).map(|k| l[i][k] * l[j][k]).sum::<f64>();
            if !residual.is_finite() {
                return Err(CbPricingError::NonFiniteResult);
            }
            if i == j {
                if residual < -1e-10 {
                    return Err(invalid("joint Gaussian covariance is not PSD"));
                }
                l[i][j] = residual.max(0.0).sqrt();
            } else if l[j][j] > 1e-12 {
                l[i][j] = residual / l[j][j];
            } else if residual.abs() > 1e-10 {
                return Err(invalid("inconsistent singular joint covariance"));
            }
        }
    }
    for i in 0..n {
        for x in &mut l[i] {
            *x *= scales[i];
        }
    }
    Ok(l)
}

// Implicit derivative of a log-survival calibration, with log-sum-exp weights.
fn calibrated_scale_tangent(
    log_weights: &[f64],
    masses: &[f64],
    previous: &[f64],
    scale: f64,
    time: f64,
) -> Result<f64, CbPricingError> {
    let max = log_weights
        .iter()
        .zip(masses)
        .map(|(w, m)| w - scale * m)
        .fold(f64::NEG_INFINITY, f64::max);
    let mut numerator = 0.0;
    let mut denominator = 0.0;
    for ((w, m), prior) in log_weights.iter().zip(masses).zip(previous) {
        let weight = (w - scale * m - max).exp();
        numerator += weight * (time - prior);
        denominator += weight * m;
    }
    let tangent = numerator / denominator;
    if !tangent.is_finite() {
        return Err(CbPricingError::NonFiniteResult);
    }
    Ok(tangent)
}

// Weighted log-survival calibration, including finite hazards whose survival underflows.
fn joint_cp_scales(
    times: &[f64],
    cp: &HybridCbJointCounterparty,
    seed: u64,
) -> Result<(Vec<f64>, Vec<f64>), CbPricingError> {
    if cp.log_volatility == 0.0 {
        return Ok((
            vec![cp.base_hazard; times.len() - 1],
            vec![1.0; times.len() - 1],
        ));
    }
    let count = 2048;
    let rng = PhiloxRng::new(seed ^ 0x4350_4341_4c49_4252);
    let mut y = vec![0.0_f64; count];
    let mut log_weight = vec![0.0_f64; count];
    let mut result = Vec::with_capacity(times.len() - 1);
    let mut tangents = Vec::with_capacity(times.len() - 1);
    let mut previous = vec![0.0; count];
    for (k, cell) in times.windows(2).enumerate() {
        let dt = cell[1] - cell[0];
        let decay = (-cp.mean_reversion * dt).exp();
        let vol = cp.log_volatility * hw_b_kernel(2.0 * cp.mean_reversion, dt).sqrt();
        let mut mass = Vec::with_capacity(count);
        for (p, old) in y.iter_mut().enumerate() {
            let z = rng.normal4((p / 2) as u64, k as u32)[0] * if p % 2 == 0 { 1.0 } else { -1.0 };
            let next = decay * *old + vol * z;
            mass.push(0.5 * dt * (old.exp() + next.exp()));
            *old = next;
        }
        if mass.iter().any(|x| !x.is_finite()) {
            return Err(CbPricingError::NonFiniteResult);
        }
        let scale = fit_hazard_scale(
            &log_weight,
            &mass,
            cp.base_hazard * dt,
            -cp.base_hazard * cell[1],
            cp.base_hazard.max(1.0),
        )?;
        let tangent = calibrated_scale_tangent(&log_weight, &mass, &previous, scale, cell[1])?;
        for ((w, d), m) in log_weight.iter_mut().zip(&mut previous).zip(mass) {
            *w -= scale * m;
            *d += tangent * m;
        }
        result.push(scale);
        tangents.push(tangent);
    }
    Ok((result, tangents))
}

impl<'a> HybridCbJointSampler<'a> {
    pub fn new(
        times: &[f64],
        rate_loadings: &[f64],
        issuers: Vec<HybridCbJointIssuer<'a>>,
        equities: Vec<HybridCbJointEquity<'a>>,
        counterparty: HybridCbJointCounterparty,
        seed: u64,
    ) -> Result<Self, CbPricingError> {
        Self::new_routing(
            times,
            rate_loadings,
            issuers,
            equities,
            vec![counterparty],
            seed,
        )
    }

    /// One canonical Gaussian law and one issuer threshold per path for every destination.
    pub fn new_routing(
        times: &[f64],
        rate_loadings: &[f64],
        issuers: Vec<HybridCbJointIssuer<'a>>,
        equities: Vec<HybridCbJointEquity<'a>>,
        counterparties: Vec<HybridCbJointCounterparty>,
        seed: u64,
    ) -> Result<Self, CbPricingError> {
        if times.len() < 2
            || times[0] != 0.0
            || times.iter().any(|t| !t.is_finite())
            || times.windows(2).any(|w| w[0] >= w[1])
            || issuers.is_empty()
            || equities.is_empty()
            || counterparties.is_empty()
            || issuers.len() + equities.len() + counterparties.len() > 128
        {
            return Err(invalid("invalid joint hybrid grid/entity counts"));
        }
        let dimension = rate_loadings.len();
        for l in std::iter::once(rate_loadings)
            .chain(issuers.iter().map(|i| i.loadings.as_slice()))
            .chain(equities.iter().map(|e| e.loadings.as_slice()))
            .chain(counterparties.iter().map(|c| c.loadings.as_slice()))
        {
            if l.len() != dimension
                || l.iter().any(|x| !x.is_finite())
                || loading_dot(l, l) > 1.0 + 1e-12
            {
                return Err(invalid(
                    "factor loadings require one dimension and norm <= 1",
                ));
            }
        }
        if counterparties.iter().any(|c| {
            [c.base_hazard, c.mean_reversion, c.log_volatility]
                .iter()
                .any(|x| !x.is_finite() || *x < 0.0)
        }) {
            return Err(invalid("invalid counterparty hazard dynamics"));
        }
        let base = equities[0].prepared;
        let model = base.model;
        for equity in &equities {
            let issuer = issuers
                .get(equity.issuer_index)
                .ok_or_else(|| invalid("invalid equity issuer index"))?;
            equity
                .prepared
                .validate_issuer_compatibility(issuer.prepared)?;
            if issuer.prepared.times.last() < equity.prepared.times.last() {
                return Err(invalid("issuer representative must cover its equities"));
            }
        }
        let mut issuer_scales = Vec::new();
        let mut issuer_scale_tangents = Vec::new();
        for issuer in &issuers {
            let p = issuer.prepared;
            let mut scales = Vec::new();
            let mut tangents = Vec::new();
            for cell in times.windows(2) {
                let k = p.times.partition_point(|t| *t <= cell[0]).saturating_sub(1);
                if cell[0] >= *p.times.last().unwrap() {
                    scales.push(0.0);
                    tangents.push(0.0);
                    continue;
                }
                if p.times[k + 1] < cell[1] {
                    return Err(invalid("joint grid omits a calibrated issuer boundary"));
                }
                scales.push(p.survival_scales[k]);
                tangents.push(p.parallel_hazard_scale_tangents[k]);
            }
            issuer_scales.push(scales);
            issuer_scale_tangents.push(tangents);
        }
        for equity in &equities {
            let p = equity.prepared;
            // Each equity has its own dividend and settlement dates. Its issuer
            // representative need not have those dates on the calibration grid.
            for &t in p.times.iter().take_while(|t| **t <= times[times.len() - 1]) {
                let k = times.partition_point(|u| *u < t - 1e-12);
                if times[k] > t + 1e-12 {
                    return Err(invalid("joint grid omits a prepared equity boundary"));
                }
            }
            let h = &issuers[equity.issuer_index];
            if p.market.valuation_date != base.market.valuation_date
                || p.market.currency != base.market.currency
                || p.market.discount_curve != base.market.discount_curve
                || !financial_near(p.model.rate_mean_reversion, model.rate_mean_reversion)
                || !financial_near(p.model.rate_volatility, model.rate_volatility)
                || !financial_near(
                    loading_dot(&equity.loadings, rate_loadings),
                    p.model.equity_rate_correlation,
                )
                || !financial_near(
                    loading_dot(&h.loadings, rate_loadings),
                    p.model.rate_hazard_correlation,
                )
                || !financial_near(
                    loading_dot(&equity.loadings, &h.loadings),
                    p.model.equity_hazard_correlation,
                )
            {
                return Err(invalid(
                    "incompatible domestic model or hybrid loading correlations",
                ));
            }
        }
        let nh = issuers.len() + counterparties.len();
        let n = 2 + nh + equities.len();
        let hazard: Vec<_> = issuers
            .iter()
            .map(|i| {
                (
                    i.prepared.model.hazard_mean_reversion,
                    i.prepared.model.hazard_log_volatility,
                    i.loadings.as_slice(),
                )
            })
            .chain(
                counterparties
                    .iter()
                    .map(|c| (c.mean_reversion, c.log_volatility, c.loadings.as_slice())),
            )
            .collect();
        let mut factors = Vec::new();
        let mut rate_shifts = Vec::new();
        for cell in times.windows(2) {
            let dt = cell[1] - cell[0];
            let a = model.rate_mean_reversion;
            let sr = model.rate_volatility;
            let mut c = vec![vec![0.0; n]; n];
            let rate = hw_gaussian_step(a, sr, 0.0, 0.0, 0.0, 0.0, 0.0, dt, 0.0, 0.0)?;
            for i in 0..2 {
                for j in 0..2 {
                    c[i][j] = rate.covariance[i][j];
                }
            }
            for (i, &(b, sh, l)) in hazard.iter().enumerate() {
                c[2 + i][0] = loading_dot(l, rate_loadings) * sr * sh * hw_b_kernel(a + b, dt);
                c[2 + i][1] = loading_dot(l, rate_loadings) * sr * sh * hw_d_kernel(a, b, dt);
                for (j, &(bj, sj, lj)) in hazard.iter().enumerate().take(i + 1) {
                    c[2 + i][2 + j] = (if i == j { 1.0 } else { loading_dot(l, lj) })
                        * sh
                        * sj
                        * hw_b_kernel(b + bj, dt);
                }
            }
            for (i, e) in equities.iter().enumerate() {
                let r = 2 + nh + i;
                c[r][0] = loading_dot(&e.loadings, rate_loadings) * sr * hw_b_kernel(a, dt);
                c[r][1] = loading_dot(&e.loadings, rate_loadings) * sr * hw_e_kernel(a, dt);
                for (j, &(b, sh, l)) in hazard.iter().enumerate() {
                    c[r][2 + j] = loading_dot(&e.loadings, l) * sh * hw_b_kernel(b, dt);
                }
                for (j, ej) in equities.iter().enumerate().take(i + 1) {
                    c[r][2 + nh + j] = (if i == j {
                        1.0
                    } else {
                        loading_dot(&e.loadings, &ej.loadings)
                    }) * dt;
                }
            }
            for i in 0..n {
                for j in 0..i {
                    c[j][i] = c[i][j];
                }
            }
            factors.push(joint_covariance_factor(&c)?);
            rate_shifts.push(discount_shift(&model, &base.market, cell[0], cell[1])?);
        }
        let mut cp_scales = Vec::new();
        let mut cp_scale_tangents = Vec::new();
        for c in &counterparties {
            let (scales, tangents) = joint_cp_scales(times, c, seed)?;
            cp_scales.push(scales);
            cp_scale_tangents.push(tangents);
        }
        Ok(Self {
            times: times.to_vec(),
            issuers,
            equities,
            counterparties,
            counterparty_index: 0,
            factors,
            cp_scales,
            cp_scale_tangents,
            issuer_scales,
            issuer_scale_tangents,
            rate_shifts,
        })
    }

    pub fn for_counterparty(&self, index: usize) -> Result<Self, CbPricingError> {
        if index >= self.counterparties.len() {
            return Err(invalid("unknown routing counterparty"));
        }
        let mut out = self.clone();
        out.counterparty_index = index;
        Ok(out)
    }

    pub fn sample_path(
        &self,
        seed: u64,
        path: usize,
    ) -> Result<Vec<HybridCbJointPoint>, CbPricingError> {
        Ok(self.sample_path_with_tangents(seed, path, &[])?.points)
    }

    /// Fixed Gaussian law; parallel shifts differentiate the prepared survival calibration once.
    /// Issuer scores are expectation derivatives, not derivatives of sampled default indicators.
    pub fn sample_path_with_tangents(
        &self,
        seed: u64,
        path: usize,
        directions: &[HybridCbRiskDirection],
    ) -> Result<HybridCbJointPathWithTangents, CbPricingError> {
        self.sample_path_internal(seed, path, directions, None)
    }
    pub fn sample_path_with_credit_states(
        &self,
        seed: u64,
        path: usize,
        directions: &[HybridCbRiskDirection],
    ) -> Result<HybridCbJointPathWithCreditStates, CbPricingError> {
        let mut credit = Vec::with_capacity(self.times.len());
        let path = self.sample_path_internal(seed, path, directions, Some(&mut credit))?;
        Ok(HybridCbJointPathWithCreditStates { path, credit })
    }
    fn sample_path_internal(
        &self,
        seed: u64,
        path: usize,
        directions: &[HybridCbRiskDirection],
        mut credit: Option<&mut Vec<HybridCbCreditPoint>>,
    ) -> Result<HybridCbJointPathWithTangents, CbPricingError> {
        if directions.len() > 256
            || directions
                .len()
                .checked_mul(self.times.len())
                .and_then(|n| {
                    n.checked_mul(4 * self.equities.len() + self.counterparties.len() + 5)
                })
                .is_none_or(|n| n > 16_000_000)
        {
            return Err(invalid("hybrid tangent workspace exceeds resource bound"));
        }
        for d in directions {
            match *d {
                HybridCbRiskDirection::InitialLogSpot { equity_index }
                | HybridCbRiskDirection::EquityFlatVolatility { equity_index }
                    if equity_index >= self.equities.len() =>
                {
                    return Err(invalid("invalid tangent equity index"));
                }
                HybridCbRiskDirection::IssuerParallelHazard { issuer_index } => {
                    let issuer = self
                        .issuers
                        .get(issuer_index)
                        .ok_or_else(|| invalid("invalid tangent issuer index"))?;
                    if self.times.windows(2).enumerate().any(|(k, w)| {
                        w[0] < *issuer.prepared.times.last().unwrap()
                            && self.issuer_scales[issuer_index][k] == 0.0
                    }) {
                        return Err(CbPricingError::UnsupportedClause("zero issuer hazard changes default support; conditional enumeration is required".into()));
                    }
                }
                _ => {}
            }
        }
        let rng = PhiloxRng::new(seed);
        let sign = if path % 2 == 0 { 1.0 } else { -1.0 };
        let ni = self.issuers.len();
        let nh = ni + self.counterparties.len();
        let cp_index = self.counterparty_index;
        let model = self.equities[0].prepared.model;
        let mut ys = vec![0.0_f64; nh];
        let mut cumulative = vec![0.0; ni];
        let thresholds: Vec<_> = (0..ni)
            .map(|i| {
                let u = rng.uniform4((path / 2) as u64, 0x8000_0000 + i as u32)[0];
                -(if path % 2 == 0 { u } else { 1.0 - u })
                    .max(f64::MIN_POSITIVE)
                    .ln()
            })
            .collect();
        let mut z = 0.0;
        let mut result = vec![HybridCbJointPoint {
            discount: 1.0,
            equity_states: self
                .equities
                .iter()
                .map(|e| HybridCbConditionalState {
                    horizon_time: 0.0,
                    log_spot: e.prepared.market.spot.ln(),
                    rate_z: 0.0,
                    hazard_y: 0.0,
                })
                .collect(),
            issuer_defaulted: vec![false; ni],
            counterparty_hazard_integral: 0.0,
            counterparty_hazard_integrals: vec![0.0; self.counterparties.len()],
        }];
        let mut tangents = vec![
            directions
                .iter()
                .map(|direction| HybridCbPathTangents {
                    equity_coordinates: (0..self.equities.len())
                        .map(|i| {
                            [
                                if *direction
                                    == (HybridCbRiskDirection::InitialLogSpot { equity_index: i })
                                {
                                    1.0
                                } else {
                                    0.0
                                },
                                0.0,
                                0.0,
                            ]
                        })
                        .collect(),
                    equity_log_spot_second: vec![0.0; self.equities.len()],
                    log_discount: 0.0,
                    counterparty_hazard_integral: 0.0,
                    issuer_default_score: 0.0,
                    at_dividend_kink: false,
                    counterparty_hazard_integrals: vec![0.0; self.counterparties.len()],
                })
                .collect::<Vec<_>>(),
        ];
        if let Some(rows) = credit.as_mut() {
            rows.push(HybridCbCreditPoint {
                counterparty_intensities: self.cp_scales.iter().map(|s| s[0]).collect(),
            });
        }
        for (k, cell) in self.times.windows(2).enumerate() {
            let dt = cell[1] - cell[0];
            let f = &self.factors[k];
            let normals: Vec<_> = (0..f.len())
                .map(|i| {
                    rng.normal4(
                        (path / 2) as u64,
                        (k as u32).wrapping_mul(64).wrapping_add((i / 4) as u32),
                    )[i % 4]
                        * sign
                })
                .collect();
            let noise: Vec<_> = f
                .iter()
                .map(|row| row.iter().zip(&normals).map(|(a, b)| a * b).sum::<f64>())
                .collect();
            let integral =
                self.rate_shifts[k] + hw_b_kernel(model.rate_mean_reversion, dt) * z + noise[1];
            z = (-model.rate_mean_reversion * dt).exp() * z + noise[0];
            let mut masses = vec![0.0; nh];
            let mut unit_masses = vec![0.0; nh];
            for i in 0..nh {
                let (b, scale) = if i < ni {
                    (
                        self.issuers[i].prepared.model.hazard_mean_reversion,
                        self.issuer_scales[i][k],
                    )
                } else {
                    (
                        self.counterparties[i - ni].mean_reversion,
                        self.cp_scales[i - ni][k],
                    )
                };
                let next = (-b * dt).exp() * ys[i] + noise[2 + i];
                unit_masses[i] = 0.5 * dt * (ys[i].exp() + next.exp());
                masses[i] = if scale == 0.0 {
                    0.0
                } else {
                    0.5 * dt * scale * (ys[i].exp() + next.exp())
                };
                ys[i] = next;
                if i < ni {
                    cumulative[i] += masses[i];
                }
            }
            if let Some(rows) = credit.as_mut() {
                let observed: Vec<_> = self
                    .cp_scales
                    .iter()
                    .enumerate()
                    .map(|(i, s)| s[(k + 1).min(s.len() - 1)] * ys[ni + i].exp())
                    .collect();
                if observed.iter().any(|v| !v.is_finite()) {
                    return Err(CbPricingError::NonFiniteResult);
                }
                rows.push(HybridCbCreditPoint {
                    counterparty_intensities: observed,
                });
            }
            let previous = result.last().unwrap();
            let mut next_tangents = tangents.last().unwrap().clone();
            for (lane, direction) in next_tangents.iter_mut().zip(directions) {
                if *direction == HybridCbRiskDirection::DomesticParallelZeroRate {
                    lane.log_discount -= dt;
                }
                lane.counterparty_hazard_integral =
                    if *direction == HybridCbRiskDirection::CounterpartyBaseHazard {
                        self.cp_scale_tangents[cp_index][k] * unit_masses[ni + cp_index]
                    } else {
                        0.0
                    };
                lane.counterparty_hazard_integrals = (0..self.counterparties.len())
                    .map(|c| {
                        if *direction == HybridCbRiskDirection::CounterpartyBaseHazard {
                            self.cp_scale_tangents[c][k] * unit_masses[ni + c]
                        } else {
                            0.0
                        }
                    })
                    .collect();
                if let HybridCbRiskDirection::IssuerParallelHazard { issuer_index: i } = *direction
                    && !previous.issuer_defaulted[i]
                {
                    let derivative = self.issuer_scale_tangents[i][k] * unit_masses[i];
                    lane.issuer_default_score += if cumulative[i] >= thresholds[i] {
                        derivative * (-masses[i]).exp() / -(-masses[i]).exp_m1()
                    } else {
                        -derivative
                    };
                }
            }
            let mut states = Vec::with_capacity(self.equities.len());
            for (i, e) in self.equities.iter().enumerate() {
                let p = e.prepared;
                let sigma = p
                    .market
                    .equity_surface
                    .as_ref()
                    .map_or(0.0, |s| s.flat_volatility);
                let defaulted = cumulative[e.issuer_index] >= thresholds[e.issuer_index];
                let mut x = previous.equity_states[i].log_spot;
                if !defaulted && cell[0] < *p.times.last().unwrap() {
                    x += integral
                        - integrate_borrow(&p.market, cell[0], cell[1])?
                        - 0.5 * sigma * sigma * dt
                        + sigma * noise[2 + nh + i]
                        + default_jump_compensator(
                            masses[e.issuer_index],
                            p.model.default_stock_jump_fraction,
                        );
                    for (lane, direction) in next_tangents.iter_mut().zip(directions) {
                        if *direction == HybridCbRiskDirection::DomesticParallelZeroRate {
                            lane.equity_coordinates[i][0] += dt;
                        }
                        if *direction
                            == (HybridCbRiskDirection::EquityFlatVolatility { equity_index: i })
                        {
                            lane.equity_coordinates[i][0] += -sigma * dt + noise[2 + nh + i];
                        }
                        if *direction
                            == (HybridCbRiskDirection::IssuerParallelHazard {
                                issuer_index: e.issuer_index,
                            })
                        {
                            let eta = p.model.default_stock_jump_fraction;
                            let q = (-masses[e.issuer_index]).exp();
                            let gl = if eta == 1.0 {
                                1.0
                            } else {
                                eta * q / (1.0 - eta + eta * q)
                            };
                            lane.equity_coordinates[i][0] += gl
                                * self.issuer_scale_tangents[e.issuer_index][k]
                                * unit_masses[e.issuer_index];
                        }
                    }
                    for d in &p.market.dividends {
                        let time = (d.date - p.market.valuation_date) as f64 / 365.0;
                        if time > cell[0] + 1e-12 && time <= cell[1] + 1e-12 {
                            let spot = x.exp();
                            let cash = spot - d.amount;
                            for lane in &mut next_tangents {
                                lane.at_dividend_kink |= cash == 1e-12;
                                let a = if cash > 1e-12 { spot / cash } else { 0.0 };
                                lane.equity_log_spot_second[i] = a * lane.equity_log_spot_second[i]
                                    + a * (1.0 - a) * lane.equity_coordinates[i][0].powi(2);
                                lane.equity_coordinates[i][0] *= a;
                            }
                            x = cash.max(1e-12).ln();
                        }
                    }
                    if !x.exp().is_finite() || x.exp() <= 0.0 {
                        return Err(CbPricingError::NonFiniteResult);
                    }
                }
                states.push(HybridCbConditionalState {
                    horizon_time: cell[1],
                    log_spot: x,
                    rate_z: z,
                    hazard_y: ys[e.issuer_index],
                });
            }
            let discount = previous.discount * (-integral).exp();
            if !discount.is_finite() || discount <= 0.0 || masses.iter().any(|m| !m.is_finite()) {
                return Err(CbPricingError::NonFiniteResult);
            }
            if next_tangents.iter().any(|t| {
                !t.log_discount.is_finite()
                    || !t.counterparty_hazard_integral.is_finite()
                    || !t.issuer_default_score.is_finite()
                    || t.counterparty_hazard_integrals
                        .iter()
                        .chain(&t.equity_log_spot_second)
                        .any(|x| !x.is_finite())
                    || t.equity_coordinates
                        .iter()
                        .flatten()
                        .any(|x| !x.is_finite())
            }) {
                return Err(CbPricingError::NonFiniteResult);
            }
            tangents.push(next_tangents);
            result.push(HybridCbJointPoint {
                discount,
                equity_states: states,
                issuer_defaulted: cumulative
                    .iter()
                    .zip(&thresholds)
                    .map(|(m, t)| m >= t)
                    .collect(),
                counterparty_hazard_integral: masses[ni + cp_index],
                counterparty_hazard_integrals: masses[ni..].to_vec(),
            });
        }
        Ok(HybridCbJointPathWithTangents {
            points: result,
            tangents,
        })
    }
}

/// Fixed-node response of the continuation coefficients, without price obstacles.
#[derive(Clone, Debug, PartialEq)]
pub struct HybridCbCoefficientResponsePatch {
    horizon_time: f64,
    event_state_key: EventStateKey,
    tensor: ChebyshevTensor3D,
    pub source: ParameterResponseSource,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParameterResponseSource {
    AnalyticCoefficientTangents,
    FiniteDifferenceBumpedSurrogate,
    FrozenSurfaceMap,
}
impl HybridCbCoefficientResponsePatch {
    pub fn from_analytic_response(
        reference: &HybridCbChebyshevSlice3D,
        response: impl FnMut(f64, f64, f64) -> f64,
    ) -> Result<Self, CbPricingError> {
        let [nx, nz, ny] = reference.tensor.degrees();
        let tensor = ChebyshevTensor3D::fit(nx, nz, ny, reference.tensor.bounds(), response)
            .map_err(invalid)?;
        Ok(Self {
            horizon_time: reference.horizon_time,
            event_state_key: reference.event_state_key.clone(),
            tensor,
            source: ParameterResponseSource::AnalyticCoefficientTangents,
        })
    }
    /// This is a finite-difference map, not an analytic pricing response.
    pub fn from_bumped_surrogates(
        down: &HybridCbChebyshevSlice3D,
        up: &HybridCbChebyshevSlice3D,
        half_step: f64,
    ) -> Result<Self, CbPricingError> {
        if !half_step.is_finite()
            || half_step <= 0.0
            || !(2.0 * half_step).is_finite()
            || down.horizon_time != up.horizon_time
            || down.event_state_key != up.event_state_key
            || down.tensor.bounds() != up.tensor.bounds()
            || down.tensor.degrees() != up.tensor.degrees()
        {
            return Err(invalid(
                "response bumps require identical fixed geometry/legal state and positive step",
            ));
        }
        let mut result = Self::from_analytic_response(down, |x, z, y| {
            (up.tensor.eval_value_clenshaw(x, z, y) - down.tensor.eval_value_clenshaw(x, z, y))
                / (2.0 * half_step)
        })?;
        result.source = ParameterResponseSource::FiniteDifferenceBumpedSurrogate;
        Ok(result)
    }
    pub fn horizon_time(&self) -> f64 {
        self.horizon_time
    }
    pub fn event_state_key(&self) -> &EventStateKey {
        &self.event_state_key
    }
    pub fn evaluate(
        &self,
        state: HybridCbConditionalState,
        key: &EventStateKey,
    ) -> Result<ql_xva::ChebyshevJet3D, CbPricingError> {
        if state.horizon_time != self.horizon_time
            || key != &self.event_state_key
            || !self
                .tensor
                .contains(state.log_spot, state.rate_z, state.hazard_y)
        {
            return Err(invalid(
                "coefficient response horizon, legal state or domain mismatch",
            ));
        }
        let jet = self
            .tensor
            .eval_jet_clenshaw([state.log_spot, state.rate_z, state.hazard_y]);
        if std::iter::once(&jet.value)
            .chain(&jet.gradient)
            .chain(&jet.hessian_upper)
            .any(|x| !x.is_finite())
        {
            return Err(CbPricingError::NonFiniteResult);
        }
        Ok(jet)
    }
}
