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
use ql_math::PhiloxRng;
use ql_models::{CalibratedSlvModel, HullWhite1F, SlvLeverageSlice};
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
    if x.abs() <= 1e-2 {
        h.powi(3)
            * (1.0 / 3.0 - x / 4.0 + 7.0 * x * x / 60.0 - x.powi(3) / 24.0
                + 31.0 * x.powi(4) / 2520.0
                - x.powi(5) / 320.0)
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
        h * h * (0.5 - x / 6.0 + x * x / 24.0 - x.powi(3) / 120.0 + x.powi(4) / 720.0)
    } else if a.abs() < f64::MIN_POSITIVE {
        h * h / 2.0
    } else {
        (h - hw_b_kernel(a, h)) / a
    }
}

/// `J_n = integral_0^h u^n exp(-b*u) du` without cancellation near b = 0.
fn integrated_power_exp(n: usize, b: f64, h: f64) -> f64 {
    let x = b * h;
    if x.abs() <= 1e-3 {
        let mut term = 1.0;
        let mut sum = 1.0 / (n + 1) as f64;
        for m in 1..=12 {
            term *= -x / m as f64;
            sum += term / (n + m + 1) as f64;
        }
        return h.powi((n + 1) as i32) * sum;
    }
    let mut previous = hw_b_kernel(b, h);
    for power in 1..=n {
        previous = (power as f64 * previous - h.powi(power as i32) * (-x).exp()) / b;
    }
    previous
}

/// Cross OU integrated covariance kernel `D_(a,b)`.
#[must_use]
pub fn hw_d_kernel(a: f64, b: f64, h: f64) -> f64 {
    if !a.is_finite() || !b.is_finite() || !h.is_finite() || h < 0.0 {
        return f64::NAN;
    }
    if (a * h).abs() <= 1e-4 {
        let i1 = integrated_power_exp(1, b, h);
        let i2 = integrated_power_exp(2, b, h);
        let i3 = integrated_power_exp(3, b, h);
        let i4 = integrated_power_exp(4, b, h);
        return i1 - 0.5 * a * i2 + a * a * i3 / 6.0 - a.powi(3) * i4 / 24.0;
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
    market
        .validate_for_pricing()
        .map_err(CbPricingError::Market)?;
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
            hazard: -(market_survival(market, right)? / market_survival(market, left)?).ln() / dt,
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

/// Immutable time-zero model calibration. Conditional queries never refit its
/// survival scales or replace its curves with shocked time-zero curves.
#[derive(Clone, Debug)]
pub struct PreparedHybridCbModel {
    contract: ResolvedConvertibleBond,
    market: ConvertibleMarketSnapshot,
    model: HwHazardCbModel,
    times: Vec<f64>,
    survival_scales: Vec<f64>,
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
    if config.num_paths == 0 || config.steps_per_year == 0 || config.basis_degree > 12 {
        return Err(invalid("invalid AMC path/grid/basis parameters"));
    }
    Ok(())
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
    let phi = -(market.discount_factor(right) / market.discount_factor(left)).ln()
        + 0.5
            * model.rate_volatility.powi(2)
            * (hw_c_kernel(model.rate_mean_reversion, right)
                - hw_c_kernel(model.rate_mean_reversion, left));
    if !phi.is_finite() {
        return Err(CbPricingError::NonFiniteResult);
    }
    Ok(HybridInterval {
        left,
        dt,
        rate_decay: (-model.rate_mean_reversion * dt).exp(),
        hazard_decay: (-model.hazard_mean_reversion * dt).exp(),
        b_rate: hw_b_kernel(model.rate_mean_reversion, dt),
        phi,
        right_rate_shift: market.instantaneous_rate(right, right + 1e-6)
            + 0.5
                * model.rate_volatility.powi(2)
                * hw_b_kernel(model.rate_mean_reversion, right).powi(2),
        borrow: integrate_borrow(market, left, right)?,
        hazard_scale: 0.0,
        factor: factor_psd_covariance(covariance)?,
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
    if market.valuation_date != contract.valuation_date
        || market.venue != contract.spec.spec.venue
        || market.currency != contract.spec.spec.currency
    {
        return Err(invalid("market identity must match the resolved contract"));
    }
    let times = lsmc_time_grid(contract, market, config)?;
    let mut intervals = times
        .windows(2)
        .map(|p| hybrid_interval(model, market, p[0], p[1]))
        .collect::<Result<Vec<_>, _>>()?;
    // Independent calibration stream; the reported valuation SE is conditional
    // on these frozen scales, not an estimate of calibration uncertainty.
    let count = config.num_paths.clamp(256, 4096);
    let rng = PhiloxRng::new(config.seed ^ 0xA57C_19D3_EB62_804F);
    let mut ys = vec![0.0; count];
    let mut weights = vec![1.0; count];
    let mut masses = vec![0.0; count];
    let mut scales = Vec::with_capacity(intervals.len());
    for (step, interval) in intervals.iter_mut().enumerate() {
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
        let target = market_survival(market, times[step + 1])?;
        let left = market_survival(market, times[step])?;
        if target <= 0.0 || target > left + 1e-12 {
            return Err(invalid(
                "hybrid survival targets must be positive and non-increasing",
            ));
        }
        let mean_at = |scale: f64| {
            weights
                .iter()
                .zip(&masses)
                .map(|(w, m)| w * (-scale * m).exp())
                .sum::<f64>()
                / count as f64
        };
        let scale = if (target - left).abs() <= 1e-14 {
            0.0
        } else {
            let mut lo = 0.0;
            let mut hi = 1.0;
            while mean_at(hi) > target && hi < 1e12 {
                hi *= 2.0;
            }
            if mean_at(hi) > target {
                return Err(invalid("cannot bracket survival calibration"));
            }
            for _ in 0..64 {
                let mid = 0.5 * (lo + hi);
                if mean_at(mid) > target {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            0.5 * (lo + hi)
        };
        for (w, m) in weights.iter_mut().zip(&masses) {
            *w *= (-scale * m).exp();
        }
        interval.hazard_scale = scale;
        scales.push(scale);
    }
    Ok(PreparedHybridCbModel {
        contract: contract.clone(),
        market: market.clone(),
        model: *model,
        times,
        survival_scales: scales,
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
        || state.horizon_time > prepared.times.last().copied().unwrap_or(0.0) + 1e-12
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
    // The shared engine needs horizon-relative discount/carry metadata. Model
    // transitions below still use the original absolute-time curves and scales.
    if let Some(surface) = &mut market.equity_surface {
        surface.valuation_date = market.valuation_date;
        surface.spot = market.spot;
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
    };
    price_lsmc_cb_with_dynamics(horizon_contract, &market, config, &dynamics)
}

fn market_survival(market: &ConvertibleMarketSnapshot, time: f64) -> Result<f64, CbPricingError> {
    let q = market.survival_probability(time);
    if !q.is_finite() || q <= 0.0 || q > 1.0 {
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
            rate: self.prepared.market.instantaneous_rate(t, t + 1e-6)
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
            |grid| grid.variance_at(i.left, spot),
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
            sigma: self.slv.heston.v0.sqrt() * interpolate_slv_leverage(self.slv, 0.0, 0.0),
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
        let sigma = interpolate_slv_leverage(self.slv, i.left, (spot / i.forward).ln()) * v.sqrt();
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
