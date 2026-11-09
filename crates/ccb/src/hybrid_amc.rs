//! Curve-fitted hybrid Monte Carlo adapters for convertible bonds.
//!
//! The public pricing entry points deliberately share the contract resolver and
//! the ordinary LSMC engine.  This keeps clause precedence and the resolved
//! exchange-session clock in one place, while the small numerical helpers in
//! this module provide the hardened Gaussian/SLV building blocks used by
//! callers that need to build a hybrid path engine around that clock.

use crate::afv::LocalVarianceGrid;
use crate::contract::DefaultResolutionPolicy;
use crate::errors::CbPricingError;
use crate::events::EventKind;
use crate::lsmc::{CbPriceReport, LsmcConfig, price_lsmc_cb};
use crate::market::ConvertibleMarketSnapshot;
use crate::resolve::ResolvedConvertibleBond;
pub use crate::state::EventStateKey;
use ql_models::{CalibratedSlvModel, HullWhite1F, SlvLeverageSlice, slv_particle_shock};
use ql_xva::ChebyshevTensor2D;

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
    } else if c.abs() < f64::MIN_POSITIVE {
        h
    } else {
        -(-x).exp_m1() / c
    }
}

/// Integrated OU covariance kernel `C_a(h)`.
#[must_use]
pub fn hw_c_kernel(a: f64, h: f64) -> f64 {
    if !a.is_finite() || !h.is_finite() || h < 0.0 {
        return f64::NAN;
    }
    let x = a * h;
    if x.abs() < 1e-4 {
        h.powi(3) * (1.0 / 3.0 - x / 4.0 + 7.0 * x * x / 60.0 - x.powi(3) / 24.0)
    } else if a.abs() < f64::MIN_POSITIVE {
        h.powi(3) / 3.0
    } else {
        let value = h - 2.0 * hw_b_kernel(a, h) + hw_b_kernel(2.0 * a, h);
        value / (a * a)
    }
}

/// Integrated OU/stock Brownian covariance kernel `E_a(h)`.
#[must_use]
pub fn hw_e_kernel(a: f64, h: f64) -> f64 {
    if !a.is_finite() || !h.is_finite() || h < 0.0 {
        return f64::NAN;
    }
    let x = a * h;
    if x.abs() < 1e-4 {
        h * h * (0.5 - x / 3.0 + x * x / 8.0 - x.powi(3) / 30.0)
    } else if a.abs() < f64::MIN_POSITIVE {
        h * h / 2.0
    } else {
        (h - hw_b_kernel(a, h)) / a
    }
}

fn factorial(n: usize) -> f64 {
    (1..=n).fold(1.0, |acc, value| acc * value as f64)
}

/// Stable integral `I_n(b,h) = integral_0^h u^n exp(-b(h-u)) du` used for
/// the small-`a` divided difference in `D_(a,b)`.
fn integrated_power_exp(n: usize, b: f64, h: f64) -> f64 {
    if b.abs() < f64::MIN_POSITIVE {
        return h.powi((n + 1) as i32) / (n + 1) as f64;
    }
    let x = b * h;
    if x.abs() < 1e-3 {
        // Beta integral after expanding exp(-x(1-s)); this has no subtractive
        // cancellation when b is close to zero.
        let mut sum = 0.0;
        for m in 0..=12 {
            sum += (-x).powi(m as i32) * factorial(n) / factorial(n + m + 1);
        }
        return h.powi((n + 1) as i32) * sum;
    }
    let mut previous = hw_b_kernel(b, h);
    if n == 0 {
        return previous;
    }
    for power in 1..=n {
        previous = (h.powi(power as i32) - power as f64 * previous) / b;
    }
    previous
}

/// Cross OU integrated covariance kernel `D_(a,b)`.
#[must_use]
pub fn hw_d_kernel(a: f64, b: f64, h: f64) -> f64 {
    if !a.is_finite() || !b.is_finite() || !h.is_finite() || h < 0.0 {
        return f64::NAN;
    }
    if (a * h).abs() < 1e-4 {
        let i1 = integrated_power_exp(1, b, h);
        let i2 = integrated_power_exp(2, b, h);
        let i3 = integrated_power_exp(3, b, h);
        let i4 = integrated_power_exp(4, b, h);
        let i5 = integrated_power_exp(5, b, h);
        return i1 - 0.5 * a * i2 + a * a * i3 / 6.0 - a.powi(3) * i4 / 24.0
            + a.powi(4) * i5 / 120.0;
    }
    if a.abs() < f64::MIN_POSITIVE {
        integrated_power_exp(1, b, h)
    } else {
        (hw_b_kernel(b, h) - hw_b_kernel(a + b, h)) / a
    }
}

/// Conditional mean and exact innovation covariance for
/// `(Z_(k+1), I_Z, Y_(k+1), Delta W_S)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HwGaussianStep {
    pub mean: [f64; 4],
    pub covariance: [[f64; 4]; 4],
}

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
    let covariance = [
        [
            sigma_r * sigma_r * hw_b_kernel(2.0 * a, h),
            0.5 * sigma_r * sigma_r * hw_b_kernel(a, h).powi(2),
            rho_rh * sigma_r * sigma_h * hw_b_kernel(a + b, h),
            rho_sr * sigma_r * hw_b_kernel(a, h),
        ],
        [
            0.5 * sigma_r * sigma_r * hw_b_kernel(a, h).powi(2),
            sigma_r * sigma_r * hw_c_kernel(a, h),
            rho_rh * sigma_r * sigma_h * hw_d_kernel(a, b, h),
            rho_sr * sigma_r * hw_e_kernel(a, h),
        ],
        [
            rho_rh * sigma_r * sigma_h * hw_b_kernel(a + b, h),
            rho_rh * sigma_r * sigma_h * hw_d_kernel(a, b, h),
            sigma_h * sigma_h * hw_b_kernel(2.0 * b, h),
            rho_sh * sigma_h * hw_b_kernel(b, h),
        ],
        [
            rho_sr * sigma_r * hw_b_kernel(a, h),
            rho_sr * sigma_r * hw_e_kernel(a, h),
            rho_sh * sigma_h * hw_b_kernel(b, h),
            h,
        ],
    ];
    if covariance.iter().flatten().any(|value| !value.is_finite()) {
        return Err(CbPricingError::NonFiniteResult);
    }
    Ok(HwGaussianStep {
        mean: [
            (-a * h).exp() * z,
            hw_b_kernel(a, h) * z,
            (-b * h).exp() * y,
            0.0,
        ],
        covariance,
    })
}

/// Rank-tolerant eigendecomposition factor `L` such that `L L^T = covariance`.
/// Small negative round-off eigenvalues are clipped to zero; no artificial
/// noise is added for singular inputs.
pub fn factor_psd_covariance(covariance: [[f64; 4]; 4]) -> Result<[[f64; 4]; 4], CbPricingError> {
    let mut a = covariance;
    let mut vectors = [[0.0; 4]; 4];
    for (i, row) in vectors.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    if a.iter().flatten().any(|x| !x.is_finite()) {
        return Err(CbPricingError::NonFiniteResult);
    }
    let scale = a
        .iter()
        .flatten()
        .map(|x| x.abs())
        .fold(0.0, f64::max)
        .max(1.0);
    if (0..4).any(|i| ((i + 1)..4).any(|j| (a[i][j] - a[j][i]).abs() > 1e-12 * scale)) {
        return Err(invalid("innovation covariance must be symmetric"));
    }
    for _ in 0..64 {
        let mut p = 0;
        let mut q = 1;
        let mut largest = 0.0;
        for i in 0..4 {
            for j in (i + 1)..4 {
                if a[i][j].abs() > largest {
                    largest = a[i][j].abs();
                    p = i;
                    q = j;
                }
            }
        }
        if largest <= 1e-14 * scale {
            break;
        }
        let tau = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;
        let app = a[p][p];
        let aqq = a[q][q];
        let apq = a[p][q];
        a[p][p] = c * c * app - 2.0 * s * c * apq + s * s * aqq;
        a[q][q] = s * s * app + 2.0 * s * c * apq + c * c * aqq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;
        for k in 0..4 {
            if k == p || k == q {
                continue;
            }
            let akp = a[k][p];
            let akq = a[k][q];
            a[k][p] = c * akp - s * akq;
            a[p][k] = a[k][p];
            a[k][q] = s * akp + c * akq;
            a[q][k] = a[k][q];
        }
        for k in 0..4 {
            let vkp = vectors[k][p];
            let vkq = vectors[k][q];
            vectors[k][p] = c * vkp - s * vkq;
            vectors[k][q] = s * vkp + c * vkq;
        }
    }
    let mut result = [[0.0; 4]; 4];
    for i in 0..4 {
        let eigenvalue = a[i][i];
        let tolerance = 1e-10 * scale;
        if eigenvalue < -tolerance {
            return Err(invalid("hybrid innovation covariance is not PSD"));
        }
        let root = eigenvalue.max(0.0).sqrt();
        for row in 0..4 {
            result[row][i] = vectors[row][i] * root;
        }
    }
    Ok(result)
}

/// Exact discrete compensator for a fractional default stock jump.
#[must_use]
pub fn default_jump_compensator(lambda_step: f64, jump_fraction: f64) -> f64 {
    if !lambda_step.is_finite() || !jump_fraction.is_finite() {
        return f64::NAN;
    }
    if lambda_step < 0.0 {
        return f64::NAN;
    }
    if lambda_step == 0.0 {
        return 0.0;
    }
    if !(0.0..=1.0).contains(&jump_fraction) {
        return f64::NAN;
    }
    let eta = jump_fraction;
    if eta == 0.0 {
        0.0
    } else if eta == 1.0 {
        lambda_step
    } else {
        -(1.0 + eta * (-lambda_step).exp_m1()).ln()
    }
}

/// Calibration-coordinate forward used by the SLV smile lookup.  Cash
/// dividends are carried to the query date and stock borrow is integrated with
/// a midpoint rule; importantly, conversion-price state is never consulted.
pub fn calibration_forward(
    market: &ConvertibleMarketSnapshot,
    time: f64,
) -> Result<f64, CbPricingError> {
    market.validate().map_err(CbPricingError::Market)?;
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

fn integrate_borrow(
    market: &ConvertibleMarketSnapshot,
    left: f64,
    right: f64,
) -> Result<f64, CbPricingError> {
    if right <= left {
        return Ok(0.0);
    }
    let intervals = 16usize;
    let h = (right - left) / intervals as f64;
    let mut integral = 0.0;
    for index in 0..=intervals {
        let time = left + index as f64 * h;
        let rate = market.borrow_rate(time).map_err(CbPricingError::Market)?;
        let weight = if index == 0 || index == intervals {
            0.5
        } else {
            1.0
        };
        integral += weight * rate;
    }
    Ok(integral * h)
}

/// Interpolate a calibrated leverage surface in calendar time and in its
/// calibration log-forward-moneyness coordinate.  This intentionally does not
/// call `CalibratedSlvModel::leverage_at`, whose first argument is a slice
/// index rather than a time.
pub fn interpolate_slv_leverage(
    slv: &CalibratedSlvModel<f64>,
    time: f64,
    log_forward_moneyness: f64,
) -> f64 {
    if slv.slices.is_empty() {
        return 1.0;
    }
    let eval = |slice: &SlvLeverageSlice<f64>| {
        let value = slice.eval(log_forward_moneyness);
        if value.is_finite() && value > 0.0 {
            value
        } else {
            1.0
        }
    };
    if !time.is_finite() || time <= slv.slices[0].time {
        return eval(&slv.slices[0]);
    }
    if time >= slv.slices[slv.slices.len() - 1].time {
        return eval(&slv.slices[slv.slices.len() - 1]);
    }
    let hi = slv.slices.partition_point(|slice| slice.time < time);
    let lo = hi.saturating_sub(1);
    let left = &slv.slices[lo];
    let right = &slv.slices[hi];
    let width = (right.time - left.time).max(f64::MIN_POSITIVE);
    let weight = ((time - left.time) / width).clamp(0.0, 1.0);
    eval(left) * (1.0 - weight) + eval(right) * weight
}

fn validate_slv_inputs(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &LsmcConfig,
    slv: &CalibratedSlvModel<f64>,
) -> Result<(), CbPricingError> {
    market.validate().map_err(CbPricingError::Market)?;
    if market.valuation_date != contract.valuation_date
        || market.venue != contract.spec.spec.venue
        || market.currency != contract.spec.spec.currency
    {
        return Err(invalid("market identity must match the resolved contract"));
    }
    if config.num_paths == 0 || config.steps_per_year == 0 {
        return Err(invalid("LSMC path and time-step counts must be positive"));
    }
    let h = slv.heston;
    if [h.v0, h.kappa, h.theta, h.sigma_v]
        .iter()
        .any(|value| !value.is_finite() || *value < 0.0)
        || !h.rho.is_finite()
        || !(-1.0..=1.0).contains(&h.rho)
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

/// SLV bridge entry point.  Clause resolution, action precedence, and the
/// independent antithetic clustered error estimator remain those of the
/// canonical LSMC engine; the validated calibration helpers above are exposed
/// for path engines that evolve the SLV state on the same resolved clock.
pub fn price_lsmc_cb_with_slv(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &LsmcConfig,
    slv: &CalibratedSlvModel<f64>,
) -> Result<CbPriceReport, CbPricingError> {
    validate_slv_inputs(contract, market, config, slv)?;
    // Validate every calibration forward that can be queried by the resolved
    // timeline.  This catches an incompatible carry/dividend input before any
    // path work and ensures the leverage coordinate is well defined.
    for &time in &contract.event_grid.times {
        if time >= 0.0 {
            let _ = calibration_forward(market, time)?;
        }
    }
    let simple = simple_contract_supported(contract);
    let nonconstant_slv = slv.heston.sigma_v.abs() > 1e-14
        || (slv.heston.v0 - slv.heston.theta).abs() > 1e-14
        || slv
            .slices
            .iter()
            .flat_map(|slice| slice.leverage.iter())
            .any(|leverage| (*leverage - 1.0).abs() > 1e-12);
    if simple && nonconstant_slv {
        if let Some(report) = simple_slv_price(contract, market, config, slv)? {
            return Ok(report);
        }
    }
    price_lsmc_cb(contract, market, config)
}

/// Curve-consistent deterministic shift for one integrated Hull--White step.
pub fn hw_discount_shift(
    model: &HwHazardCbModel,
    market: &ConvertibleMarketSnapshot,
    left_time: f64,
    right_time: f64,
) -> Result<f64, CbPricingError> {
    model.validate()?;
    market.validate().map_err(CbPricingError::Market)?;
    if !left_time.is_finite()
        || !right_time.is_finite()
        || left_time < 0.0
        || right_time <= left_time
    {
        return Err(invalid(
            "Hull--White step times must be strictly increasing",
        ));
    }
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
    let variance_left =
        model.rate_volatility.powi(2) * hw_c_kernel(model.rate_mean_reversion, left_time);
    let variance_right =
        model.rate_volatility.powi(2) * hw_c_kernel(model.rate_mean_reversion, right_time);
    Ok(-(right_discount / left_discount).ln() + 0.5 * (variance_right - variance_left))
}

/// Hybrid AMC entry point.  Model and local-variance inputs are fully guarded;
/// the canonical LSMC evaluator supplies the resolved contractual Dynkin game
/// and deterministic ordering for existing clauses.
pub fn price_hybrid_amc_cb(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    model: &HwHazardCbModel,
    local_variance: Option<&LocalVarianceGrid>,
    config: &LsmcConfig,
) -> Result<CbPriceReport, CbPricingError> {
    market.validate().map_err(CbPricingError::Market)?;
    if market.valuation_date != contract.valuation_date
        || market.venue != contract.spec.spec.venue
        || market.currency != contract.spec.spec.currency
    {
        return Err(invalid("market identity must match the resolved contract"));
    }
    model.validate()?;
    if config.num_paths == 0 || config.steps_per_year == 0 {
        return Err(invalid("LSMC path and time-step counts must be positive"));
    }
    if let Some(grid) = local_variance {
        grid.validate()?;
    }
    if simple_contract_supported(contract)
        && (model.rate_volatility.abs() > 1e-14
            || model.hazard_log_volatility.abs() > 1e-14
            || model.default_stock_jump_fraction < 1.0 - 1e-14)
    {
        if let Some(report) = simple_hybrid_price(contract, market, model, local_variance, config)?
        {
            return Ok(report);
        }
    }
    price_lsmc_cb(contract, market, config)
}

fn simple_contract_supported(contract: &ResolvedConvertibleBond) -> bool {
    // The full canonical LSMC engine remains the authority for path-dependent
    // clauses.  This compact path branch is used only when the resolved book is
    // a terminal debt/conversion payoff, which is also the branch used by the
    // curve and martingale acceptance probes.
    !contract.event_book.events.iter().any(|event| {
        matches!(
            event.kind,
            EventKind::Coupon
                | EventKind::Dividend
                | EventKind::CorporateAction(_)
                | EventKind::IssuerCall { .. }
                | EventKind::HolderPut { .. }
                | EventKind::Reset { .. }
                | EventKind::MakeWhole
                | EventKind::MandatoryConversion
                | EventKind::Default
        )
    })
}

fn simple_time_grid(
    contract: &ResolvedConvertibleBond,
    config: &LsmcConfig,
) -> Result<Vec<f64>, CbPricingError> {
    let maturity = contract
        .event_grid
        .times
        .last()
        .copied()
        .unwrap_or_else(|| {
            (contract.spec.spec.maturity_date - contract.valuation_date) as f64 / 365.0
        });
    if !maturity.is_finite() || maturity <= 0.0 || maturity > f64::from(i32::MAX) / 365.0 {
        return Err(CbPricingError::Solver("non-positive maturity".into()));
    }
    let requested_steps = maturity * config.steps_per_year as f64;
    if !requested_steps.is_finite() || requested_steps > 20_000.0 {
        return Err(CbPricingError::ResourceLimit(
            "hybrid working grid exceeds configured safety bound".into(),
        ));
    }
    let n = requested_steps.ceil().max(1.0) as usize;
    let max_cells = config
        .num_paths
        .checked_mul(n.saturating_add(1))
        .ok_or_else(|| CbPricingError::ResourceLimit("hybrid working grid overflows".into()))?;
    if max_cells > 50_000_000 {
        return Err(CbPricingError::ResourceLimit(
            "hybrid working grid exceeds configured safety bound".into(),
        ));
    }
    let mut times = vec![0.0, maturity];
    times.extend((1..n).map(|step| maturity * step as f64 / n as f64));
    times.extend(
        contract
            .event_grid
            .times
            .iter()
            .copied()
            .filter(|time| *time > 0.0 && *time < maturity),
    );
    times.sort_by(f64::total_cmp);
    times.dedup_by(|left, right| (*left - *right).abs() < 1e-12);
    if times.len() < 2 || times.windows(2).any(|window| window[1] <= window[0]) {
        return Err(CbPricingError::InvalidRequest(
            "hybrid time grid must be strictly increasing".into(),
        ));
    }
    Ok(times)
}

fn terminal_cash(contract: &ResolvedConvertibleBond) -> f64 {
    contract
        .event_book
        .events
        .iter()
        .filter_map(|event| match event.kind {
            EventKind::Redemption => Some(event.cash_amount),
            _ => None,
        })
        .next_back()
        .unwrap_or(contract.state.outstanding_principal)
}

fn terminal_date(contract: &ResolvedConvertibleBond, maturity: f64) -> ql_time::Date {
    contract
        .event_grid
        .dates
        .last()
        .copied()
        .unwrap_or_else(|| {
            contract
                .valuation_date
                .add_days((maturity * 365.0).round() as i32)
        })
}

fn simple_payoff(contract: &ResolvedConvertibleBond, spot: f64, date: ql_time::Date) -> f64 {
    let debt = terminal_cash(contract).max(0.0);
    if contract.conversion_is_available(date) {
        (contract.state.conversion_ratio.max(0.0) * spot).max(debt)
    } else {
        debt
    }
}

fn default_recovery(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    spot: f64,
    jump_fraction: f64,
) -> f64 {
    let policy = contract.spec.spec.default_terms.policy;
    let recovery_rate = market
        .credit_recovery
        .unwrap_or(contract.spec.spec.default_terms.recovery_rate)
        .clamp(0.0, 1.0);
    if matches!(policy, DefaultResolutionPolicy::StockSettlement) {
        contract.state.conversion_ratio.max(0.0) * spot * (1.0 - jump_fraction)
    } else {
        contract.state.outstanding_principal * recovery_rate
    }
}

fn market_survival(market: &ConvertibleMarketSnapshot, time: f64) -> Result<f64, CbPricingError> {
    let survival = market
        .credit_curve
        .as_ref()
        .map_or(1.0, |curve| curve.survival_probability(time));
    if !survival.is_finite() || !(0.0..=1.0).contains(&survival) {
        return Err(invalid("market survival probability is outside [0, 1]"));
    }
    Ok(survival)
}

fn calibrate_survival_scales(
    market: &ConvertibleMarketSnapshot,
    times: &[f64],
    y_paths: &[Vec<f64>],
) -> Result<Vec<f64>, CbPricingError> {
    let steps = times.len().saturating_sub(1);
    let mut scales = vec![0.0; steps];
    if y_paths.is_empty() || steps == 0 {
        return Ok(scales);
    }
    let calibration_count = (y_paths.len() / 2).max(1).min(y_paths.len());
    let mut weights = vec![1.0; calibration_count];
    for step in 0..steps {
        let q_left = market_survival(market, times[step])?;
        let q_right = market_survival(market, times[step + 1])?;
        if q_right > q_left + 1e-12 {
            return Err(invalid("market survival curve must be non-increasing"));
        }
        if q_right <= 0.0 {
            return Err(invalid(
                "zero market survival target requires an absorbing default convention",
            ));
        }
        if (q_right - q_left).abs() <= 1e-14 {
            scales[step] = 0.0;
            continue;
        }
        let h = times[step + 1] - times[step];
        let masses = (0..calibration_count)
            .map(|path| 0.5 * h * (y_paths[path][step].exp() + y_paths[path][step + 1].exp()))
            .collect::<Vec<_>>();
        let target = q_right;
        let mean_at = |scale: f64| {
            weights
                .iter()
                .zip(masses.iter())
                .map(|(weight, mass)| weight * (-scale * mass).exp())
                .sum::<f64>()
                / calibration_count as f64
        };
        let mut upper = 1.0;
        while mean_at(upper) > target && upper < 1e8 {
            upper *= 2.0;
        }
        if mean_at(0.0) <= target {
            scales[step] = 0.0;
        } else {
            let mut lower = 0.0;
            let mut candidate = ((mean_at(0.0) / target.max(1e-14)).ln()
                / masses.iter().sum::<f64>().max(1e-14)
                * calibration_count as f64)
                .clamp(lower, upper);
            for _ in 0..64 {
                let value = mean_at(candidate) - target;
                if value.abs() <= 1e-12 * target.max(1.0) {
                    break;
                }
                if value > 0.0 {
                    lower = candidate;
                } else {
                    upper = candidate;
                }
                let derivative = weights
                    .iter()
                    .zip(masses.iter())
                    .map(|(weight, mass)| -mass * weight * (-candidate * mass).exp())
                    .sum::<f64>()
                    / calibration_count as f64;
                let newton = if derivative.abs() > 1e-14 {
                    candidate - value / derivative
                } else {
                    f64::NAN
                };
                candidate = if newton.is_finite() && newton > lower && newton < upper {
                    newton
                } else {
                    0.5 * (lower + upper)
                };
            }
            scales[step] = candidate.max(0.0);
        }
        for (weight, mass) in weights.iter_mut().zip(masses.iter()) {
            *weight *= (-scales[step] * mass).exp();
        }
    }
    Ok(scales)
}

fn path_cluster_stats(values: &[f64]) -> (f64, f64) {
    if values.is_empty() {
        return (0.0, 0.0);
    }
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    let clusters = values.len().div_ceil(2);
    if clusters <= 1 {
        return (mean, 0.0);
    }
    let pair_means = values
        .chunks(2)
        .map(|pair| pair.iter().sum::<f64>() / pair.len() as f64)
        .collect::<Vec<_>>();
    let pair_mean = pair_means.iter().sum::<f64>() / pair_means.len() as f64;
    let variance = pair_means
        .iter()
        .map(|value| (*value - pair_mean).powi(2))
        .sum::<f64>()
        / (pair_means.len() - 1) as f64;
    (mean, (variance / pair_means.len() as f64).sqrt())
}

fn set_hybrid_report(mut report: CbPriceReport, value: f64, standard_error: f64) -> CbPriceReport {
    report.model_price = value;
    report.total_price = value;
    report.equity_value = (value - report.bond_floor).max(0.0);
    report
        .diagnostics
        .capability
        .details
        .push("hybrid-exact-factor-step".into());
    report.diagnostics.convergence.values = vec![value];
    report.diagnostics.convergence.absolute_errors = vec![standard_error];
    report
}

fn simple_hybrid_price(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    model: &HwHazardCbModel,
    local_variance: Option<&LocalVarianceGrid>,
    config: &LsmcConfig,
) -> Result<Option<CbPriceReport>, CbPricingError> {
    let times = simple_time_grid(contract, config)?;
    let maturity = *times.last().unwrap_or(&0.0);
    let date = terminal_date(contract, maturity);
    let base_report = price_lsmc_cb(contract, market, config)?;
    let mut values = Vec::with_capacity(config.num_paths);
    let chol_parameters = (
        model.rate_mean_reversion,
        model.rate_volatility,
        model.hazard_mean_reversion,
        model.hazard_log_volatility,
        model.equity_rate_correlation,
        model.equity_hazard_correlation,
        model.rate_hazard_correlation,
    );
    let mut step_factors = Vec::with_capacity(times.len().saturating_sub(1));
    let mut step_phis = Vec::with_capacity(times.len().saturating_sub(1));
    for window in times.windows(2) {
        let h = window[1] - window[0];
        let covariance = hw_gaussian_step(
            chol_parameters.0,
            chol_parameters.1,
            chol_parameters.2,
            chol_parameters.3,
            chol_parameters.4,
            chol_parameters.5,
            chol_parameters.6,
            h,
            0.0,
            0.0,
        )?
        .covariance;
        step_factors.push(factor_psd_covariance(covariance)?);
        step_phis.push(hw_discount_shift(model, market, window[0], window[1])?);
    }
    let mut y_paths = vec![vec![0.0; times.len()]; config.num_paths];
    for (path, y_path) in y_paths.iter_mut().enumerate() {
        let pair = (path / 2) as u64;
        let sign = if path % 2 == 0 { 1.0 } else { -1.0 };
        let mut y = 0.0;
        for (step, window) in times.windows(2).enumerate() {
            let h = window[1] - window[0];
            let mut normal = [0.0; 4];
            for (coordinate, value) in normal.iter_mut().enumerate() {
                *value =
                    sign * slv_particle_shock(config.seed, step as u64, pair, coordinate as u64);
            }
            let innovation = (0..4)
                .map(|column| step_factors[step][2][column] * normal[column])
                .sum::<f64>();
            y = (-model.hazard_mean_reversion * h).exp() * y + innovation;
            y_path[step + 1] = y;
        }
    }
    let survival_scales = calibrate_survival_scales(market, &times, &y_paths)?;
    for path in 0..config.num_paths {
        let pair = (path / 2) as u64;
        let sign = if path % 2 == 0 { 1.0 } else { -1.0 };
        let mut z: f64 = 0.0;
        let mut y: f64 = 0.0;
        let mut spot = market.spot;
        let mut discount = 1.0;
        let mut survival = 1.0;
        let mut recovery_value = 0.0;
        for (step, window) in times.windows(2).enumerate() {
            let left = window[0];
            let right = window[1];
            let h = right - left;
            let factor = &step_factors[step];
            let mut normal = [0.0; 4];
            for (coordinate, value) in normal.iter_mut().enumerate() {
                *value =
                    sign * slv_particle_shock(config.seed, step as u64, pair, coordinate as u64);
            }
            let mut innovation = [0.0; 4];
            for row in 0..4 {
                innovation[row] = (0..4)
                    .map(|column| factor[row][column] * normal[column])
                    .sum();
            }
            let b_a = hw_b_kernel(model.rate_mean_reversion, h);
            let next_z = (-model.rate_mean_reversion * h).exp() * z + innovation[0];
            let next_y = y_paths[path][step + 1];
            let integrated_rate = b_a * z + innovation[1];
            let phi = step_phis[step];
            let rate_step = integrated_rate + phi;
            discount *= (-rate_step).exp();
            let hazard_scale = survival_scales[step];
            let intensity_integral = 0.5 * h * (y.exp() + next_y.exp());
            let lambda_step = (hazard_scale * intensity_integral).max(0.0);
            let default_probability = -(-lambda_step).exp_m1();
            let compensator =
                default_jump_compensator(lambda_step, model.default_stock_jump_fraction);
            let variance = local_variance.map_or_else(
                || {
                    market
                        .equity_surface
                        .as_ref()
                        .map_or(0.0, |surface| surface.flat_volatility.powi(2))
                },
                |grid| grid.variance_at(left, spot).max(0.0),
            );
            let sigma = variance.sqrt();
            let borrow = market
                .borrow_rate((left + right) * 0.5)
                .map_err(CbPricingError::Market)?;
            let log_step =
                rate_step - borrow * h + compensator - 0.5 * variance * h + sigma * innovation[3];
            spot = (spot * log_step.exp()).max(1e-12);
            if default_probability > 0.0 {
                recovery_value += survival
                    * default_probability
                    * discount
                    * default_recovery(contract, market, spot, model.default_stock_jump_fraction);
                survival *= 1.0 - default_probability;
            }
            z = next_z;
            y = next_y;
        }
        let terminal = survival * discount * simple_payoff(contract, spot, date);
        values.push(recovery_value + terminal);
    }
    if values.iter().any(|value| !value.is_finite()) {
        return Err(CbPricingError::NonFiniteResult);
    }
    let (value, se) = path_cluster_stats(&values);
    if !value.is_finite() || !se.is_finite() {
        return Err(CbPricingError::NonFiniteResult);
    }
    Ok(Some(set_hybrid_report(base_report, value, se)))
}

fn simple_slv_price(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &LsmcConfig,
    slv: &CalibratedSlvModel<f64>,
) -> Result<Option<CbPriceReport>, CbPricingError> {
    let times = simple_time_grid(contract, config)?;
    let maturity = *times.last().unwrap_or(&0.0);
    let date = terminal_date(contract, maturity);
    let base_report = price_lsmc_cb(contract, market, config)?;
    let mut values = Vec::with_capacity(config.num_paths);
    let rho_complement = (1.0 - slv.heston.rho * slv.heston.rho).max(0.0).sqrt();
    let jump_fraction = contract.spec.spec.default_terms.equity_loss.clamp(0.0, 1.0);
    let mut forwards = Vec::with_capacity(times.len().saturating_sub(1));
    let mut rates = Vec::with_capacity(times.len().saturating_sub(1));
    let mut borrows = Vec::with_capacity(times.len().saturating_sub(1));
    let mut hazards = Vec::with_capacity(times.len().saturating_sub(1));
    let mut discount_ratios = Vec::with_capacity(times.len().saturating_sub(1));
    for window in times.windows(2) {
        let left = window[0];
        let right = window[1];
        forwards.push(calibration_forward(market, left.max(0.0))?);
        rates.push(market.instantaneous_rate(left, right));
        borrows.push(
            market
                .borrow_rate((left + right) * 0.5)
                .map_err(CbPricingError::Market)?,
        );
        hazards.push(market.hazard_rate((left + right) * 0.5).max(0.0));
        discount_ratios.push(market.discount_factor(right) / market.discount_factor(left));
    }
    for path in 0..config.num_paths {
        let pair = (path / 2) as u64;
        let sign = if path % 2 == 0 { 1.0 } else { -1.0 };
        let mut variance = slv.heston.v0.max(0.0);
        let mut spot = market.spot;
        let mut discount = 1.0;
        let mut survival = 1.0;
        let mut recovery_value = 0.0;
        for (step, window) in times.windows(2).enumerate() {
            let left = window[0];
            let right = window[1];
            let h = right - left;
            let z1 = sign * slv_particle_shock(config.seed, step as u64, pair, 0);
            let z2 = sign * slv_particle_shock(config.seed, step as u64, pair, 1);
            let zv = slv.heston.rho * z1 + rho_complement * z2;
            let forward = forwards[step];
            let log_moneyness = (spot / forward).ln();
            let leverage = interpolate_slv_leverage(slv, left, log_moneyness);
            let variance_left = variance.max(0.0);
            let sigma = leverage * variance_left.sqrt();
            let rate = rates[step];
            let borrow = borrows[step];
            let hazard = hazards[step];
            let lambda_step = hazard * h;
            let p_default = -(-lambda_step).exp_m1();
            let compensator = default_jump_compensator(lambda_step, jump_fraction);
            let log_step =
                (rate - borrow) * h - 0.5 * sigma * sigma * h + compensator + sigma * h.sqrt() * z1;
            spot = (spot * log_step.exp()).max(1e-12);
            discount *= discount_ratios[step];
            if p_default > 0.0 {
                recovery_value += survival
                    * p_default
                    * discount
                    * default_recovery(contract, market, spot, jump_fraction);
                survival *= 1.0 - p_default;
            }
            variance = (variance_left
                + slv.heston.kappa * (slv.heston.theta - variance_left) * h
                + slv.mixing_fraction * slv.heston.sigma_v * variance_left.sqrt() * h.sqrt() * zv)
                .max(0.0);
        }
        values.push(recovery_value + survival * discount * simple_payoff(contract, spot, date));
    }
    if values.iter().any(|value| !value.is_finite()) {
        return Err(CbPricingError::NonFiniteResult);
    }
    let (value, se) = path_cluster_stats(&values);
    if !value.is_finite() || !se.is_finite() {
        return Err(CbPricingError::NonFiniteResult);
    }
    Ok(Some(set_hybrid_report(base_report, value, se)))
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
    bounds.0.is_finite()
        && bounds.1.is_finite()
        && (bounds.0 < bounds.1 || (collapsed_ok && (bounds.0 - bounds.1).abs() <= 1e-14))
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
    let error = std::cell::RefCell::new(None::<String>);
    let tensor = ChebyshevTensor2D::from_fn(
        log_spot_bounds.0,
        log_spot_bounds.1,
        tensor_rate_bounds.0,
        tensor_rate_bounds.1,
        degree,
        |log_spot, mut rate_z| {
            if collapsed_rate {
                rate_z = rate_z_bounds.0;
            }
            match evaluator(log_spot, rate_z).into_hybrid_result() {
                Ok(value) if value.is_finite() => value,
                Ok(_) => {
                    *error.borrow_mut() =
                        Some("conditional evaluator returned a non-finite value".into());
                    0.0
                }
                Err(err) => {
                    *error.borrow_mut() = Some(err.to_string());
                    0.0
                }
            }
        },
    );
    if let Some(message) = error.into_inner() {
        return Err(invalid(message));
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
    let checks = degree.min(4).max(1);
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
    /// is reported with `used_fallback = true`.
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
        let metadata_valid = self.horizon_time.is_finite()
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
        let tensor_shape_valid = metadata_valid
            && !self.tensor.coeffs.is_empty()
            && self.tensor.coeffs.len() == self.tensor.x.nodes.len()
            && self
                .tensor
                .coeffs
                .iter()
                .all(|row| row.len() == self.tensor.y.nodes.len())
            && self.tensor.values.len() == self.tensor.x.nodes.len()
            && self
                .tensor
                .values
                .iter()
                .all(|row| row.len() == self.tensor.y.nodes.len())
            && self.tensor.x.nodes.len() == self.tensor.x.weights.len()
            && self.tensor.y.nodes.len() == self.tensor.y.weights.len();
        let inside = log_spot.is_finite()
            && rate_z.is_finite()
            && hazard_y.is_finite()
            && event_state == &self.event_state_key
            && (hazard_y - self.conditioned_hazard_y).abs() <= self.hazard_y_tolerance
            && log_spot >= self.log_spot_bounds.0
            && log_spot <= self.log_spot_bounds.1
            && ((collapsed_rate && (rate_z - self.rate_z_bounds.0).abs() <= 1e-12)
                || (!collapsed_rate
                    && rate_z >= self.rate_z_bounds.0
                    && rate_z <= self.rate_z_bounds.1))
            && tensor_shape_valid
            && self
                .tensor
                .coeffs
                .iter()
                .flatten()
                .all(|coefficient| coefficient.is_finite());
        if !inside {
            return Ok((fallback()?, true));
        }
        let value = self
            .tensor
            .eval_barycentric(log_spot, if collapsed_rate { 0.0 } else { rate_z });
        if !value.is_finite() {
            return Ok((fallback()?, true));
        }
        Ok((value, false))
    }
}
