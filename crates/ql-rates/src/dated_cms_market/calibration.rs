//! Least-squares calibration of mean reversion and SABR $(\beta, \nu, \rho)$
//! parameters to `DatedCmsMarket` swap spreads and CMS cap/floor prices.

use super::{CmsMarketError, CmsMarketPricer, CmsMarketSheet, DatedCmsMarket};
use crate::{
    CmsError, DatedSabrSwaptionCube, DatedSwapIndexMarket, DatedSwaptionSmileCube,
    DatedSwaptionVolMatrix, OptionletModel, SabrCubeFit, SwaptionVolQuery, SwaptionVolQuote,
};
use nalgebra::{DMatrix, DVector};
use ql_ad::{Dual, Real, TapeScope};
use ql_curves::{IndexFixings, TodayFixing, YieldTermStructure};
use ql_instruments::IndexMarket;
use ql_math::{LbfgsbConfig, brent_solve, levenberg_marquardt, minimize_lbfgsb};
use ql_time::DayCounter;
use ql_vol::{AdSabrSmile, normal_sabr_vol};

/// QuantLib `CmsMarketCalibration::betaTransformInverse`: $\sqrt{-\ln \beta}$.
pub fn cms_beta_transform_inverse(beta: f64) -> f64 {
    (-beta.ln()).sqrt()
}

/// QuantLib `CmsMarketCalibration::betaTransformDirect`: $\operatorname{clamp}(e^{-y^2}, 10^{-6}, 0.999999)$.
pub fn cms_beta_transform_direct(y: f64) -> f64 {
    let raw = if y.abs() < 10.0 { (-y * y).exp() } else { 0.0 };
    raw.clamp(1e-6, 0.999_999)
}

/// QuantLib `CmsMarketCalibration::reversionTransformInverse`: $a^2$.
pub fn cms_reversion_transform_inverse(reversion: f64) -> f64 {
    reversion * reversion
}

/// QuantLib `CmsMarketCalibration::reversionTransformDirect`: $\sqrt{\max(y, 0)}$.
pub fn cms_reversion_transform_direct(y: f64) -> f64 {
    y.max(0.0).sqrt()
}

/// Calibration target residual selection matching QuantLib `CmsMarketCalibration::CalibrationType`
/// plus joint spread/price + CMS cap/floor calibration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CmsCalibrationType {
    OnSpread,
    OnPrice,
    OnForwardCmsPrice,
    OnSpreadAndCapFloor,
    OnPriceAndCapFloor,
}

impl CmsCalibrationType {
    fn includes_caps(self) -> bool {
        matches!(self, Self::OnSpreadAndCapFloor | Self::OnPriceAndCapFloor)
    }
}

/// Optimizer selection for bounded nonlinear least-squares CMS calibration.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CmsOptimizerMethod {
    Lbfgsb,
    LevenbergMarquardt,
    #[default]
    HybridLbfgsbLm,
}

/// Fixed or bounded free scalar parameter specification.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CmsParamSpec {
    Fixed(f64),
    Free {
        initial: f64,
        lower: f64,
        upper: f64,
    },
}

impl CmsParamSpec {
    fn initial(self) -> f64 {
        match self {
            Self::Fixed(v) | Self::Free { initial: v, .. } => v,
        }
    }
    pub fn validate(self, hard_lo: f64, hard_hi: f64) -> Result<(), CmsMarketError> {
        match self {
            Self::Fixed(v) => {
                if !v.is_finite() || v < hard_lo || v > hard_hi {
                    return Err(CmsMarketError::InvalidParameters);
                }
            }
            Self::Free {
                initial,
                lower,
                upper,
            } => {
                if ![initial, lower, upper].iter().all(|x| x.is_finite())
                    || lower < hard_lo
                    || upper > hard_hi
                    || lower >= upper
                    || initial < lower
                    || initial > upper
                {
                    return Err(CmsMarketError::InvalidParameters);
                }
            }
        }
        Ok(())
    }
}

/// Per-swap-tenor SABR $(\beta, \nu, \rho)$ parameter specification (with $\alpha$
/// solved automatically to match the ATM swaption volatility matrix).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CmsTenorSabrSpec {
    pub beta: CmsParamSpec,
    pub nu: CmsParamSpec,
    pub rho: CmsParamSpec,
}

impl Default for CmsTenorSabrSpec {
    fn default() -> Self {
        Self {
            beta: CmsParamSpec::Free {
                initial: 0.5,
                lower: 1e-3,
                upper: 0.999,
            },
            nu: CmsParamSpec::Fixed(0.35),
            rho: CmsParamSpec::Fixed(-0.20),
        }
    }
}

/// Calibration configuration for `DatedCmsMarket`.
#[derive(Clone, Debug)]
pub struct CmsCalibrationConfig {
    pub calibration_type: CmsCalibrationType,
    pub method: CmsOptimizerMethod,
    pub max_iterations: usize,
    /// Solver tolerance after common residual scaling. Pure cash objectives
    /// are expressed per unit notional. Reports use the original quote units.
    pub tolerance: f64,
    /// Relative singular-value threshold `s_min / s_max` required for parameter identifiability.
    pub rank_tolerance: f64,
}

impl Default for CmsCalibrationConfig {
    fn default() -> Self {
        Self {
            calibration_type: CmsCalibrationType::OnSpread,
            method: CmsOptimizerMethod::HybridLbfgsbLm,
            max_iterations: 200,
            tolerance: 1e-10,
            rank_tolerance: 1e-6,
        }
    }
}

/// Calibrated $(\beta, \nu, \rho)$ triple for one CMS swap-index column.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CalibratedTenorSabr {
    pub beta: f64,
    pub nu: f64,
    pub rho: f64,
}

/// Result of direct ATM-anchored SABR $(\beta, \nu, \rho)$ + mean-reversion CMS calibration.
#[derive(Clone, Debug)]
pub struct CmsSabrCalibrationResult {
    pub mean_reversion: f64,
    pub tenor_sabr: Vec<CalibratedTenorSabr>,
    pub sheet: CmsMarketSheet,
    pub weighted_error: f64,
    pub residuals: Vec<f64>,
    pub singular_values: Vec<f64>,
    pub condition_number: f64,
    pub converged: bool,
}

/// Result of QuantLib-style swaption-smile-cube $\beta$ + mean-reversion CMS calibration.
#[derive(Clone, Debug)]
pub struct CmsCubeBetaCalibrationResult {
    pub betas: Vec<f64>,
    pub mean_reversion: f64,
    pub fitted_cubes: Vec<DatedSabrSwaptionCube>,
    pub sheet: CmsMarketSheet,
    pub weighted_error: f64,
    pub residuals: Vec<f64>,
    pub singular_values: Vec<f64>,
    pub condition_number: f64,
}

// x = alpha / F^(1-beta) solves x(c0+c1*x+c2*x²) = target. Stop
// bracketing at the first positive maximum, so a short rising branch
// cannot be skipped by doubling the initial guess.
fn atm_root(c0: f64, c1: f64, c2: f64, target: f64) -> Result<f64, CmsError> {
    if ![c0, c1, c2, target].iter().all(|v| v.is_finite()) || target <= 0. {
        return Err(CmsError::InvalidSmile);
    }
    let value = |x: f64| x * (c0 + x * (c1 + c2 * x)) - target;
    let disc = c1.mul_add(c1, -3. * c0 * c2);
    let mut ceiling = f64::INFINITY;
    if disc > 0. {
        let peak = if c1 < 0. {
            c0 / (disc.sqrt() - c1)
        } else if c2 < 0. {
            (-c1 - disc.sqrt()) / (3. * c2)
        } else {
            0.
        };
        if peak > 0. && peak.is_finite() {
            if value(peak) >= 0. {
                ceiling = peak;
            } else if c2 <= 0. {
                return Err(CmsError::InvalidSmile);
            }
        }
    }
    let mut hi = target.min(ceiling);
    while value(hi) < 0. {
        if hi >= ceiling || !hi.is_finite() {
            return Err(CmsError::InvalidSmile);
        }
        hi = (hi * 2.).min(ceiling);
    }
    let root = brent_solve(value, 0., hi, 0., 200).map_err(|_| CmsError::InvalidSmile)?;
    let slope = c0 + root * (2. * c1 + 3. * c2 * root);
    if root <= 0. || root == ceiling || !slope.is_finite() || slope <= 0. {
        return Err(CmsError::InvalidSmile);
    }
    Ok(root)
}

/// Invert Hagan's ATM SABR equation on its first positive rising branch.
/// Quote sensitivities use the implicit derivative of the same cubic.
/// A constant, unseeded normal beta of zero admits nonpositive forwards
/// and reduces to a linear equation. Singular roots are rejected.
pub fn solve_sabr_alpha_from_atm<T: Real>(
    normal: bool,
    f: T,
    expiry: f64,
    atm_vol: T,
    beta: T,
    nu: T,
    rho: T,
) -> Result<T, CmsError> {
    TapeScope::rollback_on_err(|| {
        let pure_normal = normal && beta.val() == 0.0 && !beta.has_nonzero_derivative_lanes();
        if !f.all_lanes_finite()
            || (!pure_normal && f.val() <= 0.)
            || !expiry.is_finite()
            || expiry <= 0.
            || !atm_vol.all_lanes_finite()
            || atm_vol.val() <= 0.
            || !beta.all_lanes_finite()
            || !(0.0..=1.0).contains(&beta.val())
            || !nu.all_lanes_finite()
            || nu.val() < 0.
            || !rho.all_lanes_finite()
            || rho.val().abs() >= 1.
        {
            return Err(CmsError::InvalidSmile);
        }

        let c0 = T::one() + (T::from_f64(2.) - rho * rho * 3.) * nu * nu * expiry / 24.;
        let alpha = if pure_normal {
            if !c0.all_lanes_finite() || c0.val() <= 0. {
                return Err(CmsError::InvalidSmile);
            }
            atm_vol / c0
        } else {
            let one_minus_beta = T::one() - beta;
            let c1 = rho * beta * nu * (expiry / 4.);
            let c2 = if normal {
                beta * (beta - 2.)
            } else {
                one_minus_beta * one_minus_beta
            } * (expiry / 24.);
            let target = if normal { atm_vol / f } else { atm_vol };
            let root = atm_root(c0.val(), c1.val(), c2.val(), target.val())?;
            let slope = c0.val() + (c1.val() * 2. + c2.val() * (3. * root)) * root;
            let x = ql_ad::try_ift_lift_1d_iterated(root, slope, |x: T| {
                x * (c0 + x * (c1 + c2 * x)) - target
            })
            .map_err(|_| CmsError::InvalidSmile)?;
            x * f.pow(one_minus_beta)
        };
        (alpha.all_lanes_finite() && alpha.val() > 0.)
            .then_some(alpha)
            .ok_or(CmsError::InvalidSmile)
    })
}

// Within one parameter evaluation, all strikes of a CMS coupon share
// one ATM quote and one implicit alpha solve. Start fresh for each AD seed.
fn sabr_lookup<'a, T: Real>(
    matrix: &'a DatedSwaptionVolMatrix<f64>,
    params: &'a [[T; 3]],
) -> impl FnMut(usize, SwaptionVolQuery<T>) -> Result<SwaptionVolQuote<T>, CmsError> + 'a {
    let mut last = None;
    move |col, q| {
        let [beta, nu, rho] = params[col];
        let key = (col, q.exercise, q.swap_length, q.forward);
        let (normal, shift, t, alpha) = match last {
            Some((prior, section)) if prior == key => section,
            _ => {
                let atm = matrix
                    .quote(q.exercise, q.swap_length, 0., true)
                    .map_err(|_| CmsError::InvalidSmile)?;
                let t =
                    matrix
                        .clock()
                        .year_fraction(matrix.reference_date(), q.exercise, None, None);
                if !t.is_finite() || t <= 0. {
                    return Err(CmsError::InvalidDates);
                }
                let (normal, shift) = match atm.model {
                    OptionletModel::Normal => (true, 0.),
                    OptionletModel::ShiftedLognormal { shift } => (false, shift),
                };
                let alpha = solve_sabr_alpha_from_atm(
                    normal,
                    q.forward + shift,
                    t,
                    T::from_f64(atm.volatility),
                    beta,
                    nu,
                    rho,
                )?;
                let section = (normal, shift, T::from_f64(t), alpha);
                last = Some((key, section));
                section
            }
        };
        let f = q.forward + shift;
        let k = q.strike + shift;
        let pure_normal = normal && beta.val() == 0. && !beta.has_nonzero_derivative_lanes();
        if !k.all_lanes_finite() || (!pure_normal && k.val() <= 0.) {
            return Err(CmsError::InvalidSmile);
        }
        let (model, volatility) = if normal {
            (
                OptionletModel::Normal,
                normal_sabr_vol(f, k, t, alpha, beta, rho, nu),
            )
        } else {
            let smile = AdSabrSmile {
                forward: f,
                expiry: t,
                alpha,
                beta,
                rho,
                nu,
            };
            (
                OptionletModel::ShiftedLognormal {
                    shift: T::from_f64(shift),
                },
                smile.vol_with_difference(k, q.forward - q.strike),
            )
        };
        if !volatility.all_lanes_finite() || volatility.val() <= 0. {
            return Err(CmsError::InvalidSmile);
        }
        Ok(SwaptionVolQuote { model, volatility })
    }
}

struct CurveLift<'a, F: YieldTermStructure<f64> + ?Sized>(pub &'a F);

impl<T: Real, F: YieldTermStructure<f64> + ?Sized> YieldTermStructure<T> for CurveLift<'_, F> {
    fn reference_date(&self) -> ql_time::Date {
        self.0.reference_date()
    }
    fn discount_factor(&self, t: f64) -> T {
        T::from_f64(self.0.discount_factor(t))
    }
    fn zero_rate(&self, t: f64) -> T {
        T::from_f64(self.0.zero_rate(t))
    }
    fn instantaneous_forward(&self, t: f64) -> T {
        T::from_f64(self.0.instantaneous_forward(t))
    }
    fn flat_zero_rate(&self) -> Option<T> {
        self.0.flat_zero_rate().map(T::from_f64)
    }
    fn integration_knots(&self) -> &[f64] {
        self.0.integration_knots()
    }
}

#[derive(Clone, Copy)]
enum ParamSlot {
    MeanReversion,
    Beta(usize),
    Nu(usize),
    Rho(usize),
}

#[allow(clippy::too_many_arguments)]
fn build_residual_vector<T: Real>(
    market: &DatedCmsMarket,
    weights: &[Vec<f64>],
    cal_type: CmsCalibrationType,
    float_stats: &[(T, T)],
    mdl_spreads: &[Vec<T>],
    mdl_spot: &[Vec<T>],
    mdl_fwd: &[Vec<T>],
    cap_floor_pvs: &[T],
) -> Result<Vec<T>, CmsMarketError> {
    let n_len = market.swap_lengths.len();
    let n_idx = market.swap_indices.len();
    let mut out = Vec::with_capacity(n_len * n_idx + market.cap_floor_quotes.len());
    for i in 0..n_len {
        let spot = |row: usize, j: usize| {
            let (npv, bps) = float_stats[row];
            super::implied_spot(npv, bps, market.spread_quotes[row][j].mid())
        };
        for j in 0..n_idx {
            let error = match cal_type {
                CmsCalibrationType::OnSpread | CmsCalibrationType::OnSpreadAndCapFloor => {
                    mdl_spreads[i][j] - market.spread_quotes[i][j].mid()
                }
                CmsCalibrationType::OnPrice | CmsCalibrationType::OnPriceAndCapFloor => {
                    mdl_spot[i][j] - spot(i, j)
                }
                CmsCalibrationType::OnForwardCmsPrice => {
                    let prior = if i == 0 { T::zero() } else { spot(i - 1, j) };
                    mdl_fwd[i][j] - (spot(i, j) - prior)
                }
            };
            out.push(error * weights[i][j].sqrt());
        }
    }
    if cal_type.includes_caps() {
        for (pv, q) in cap_floor_pvs.iter().zip(&market.cap_floor_quotes) {
            out.push((*pv - q.market_price) * q.weight.sqrt());
        }
    }
    if !out.iter().all(Real::all_lanes_finite) {
        return Err(CmsMarketError::NoConvergence);
    }
    Ok(out)
}

// Report residuals from the actual scalar quote sheet, in market units.
fn sheet_residuals(
    sheet: &CmsMarketSheet,
    market: &DatedCmsMarket,
    weights: &[Vec<f64>],
    cal_type: CmsCalibrationType,
) -> Result<DVector<f64>, CmsMarketError> {
    let mut residuals = match cal_type {
        CmsCalibrationType::OnSpread | CmsCalibrationType::OnSpreadAndCapFloor => {
            sheet.weighted_spread_errors(weights)?
        }
        CmsCalibrationType::OnPrice | CmsCalibrationType::OnPriceAndCapFloor => {
            sheet.weighted_spot_npv_errors(weights)?
        }
        CmsCalibrationType::OnForwardCmsPrice => sheet.weighted_fwd_npv_errors(weights)?,
    };
    if cal_type.includes_caps() {
        residuals.extend(
            sheet
                .cap_floor_errors
                .iter()
                .zip(&market.cap_floor_quotes)
                .map(|(&err, q)| err * q.weight.sqrt()),
        );
    }
    if !residuals.iter().all(|v| v.is_finite()) {
        return Err(CmsMarketError::NoConvergence);
    }
    Ok(DVector::from_vec(residuals))
}

type LeastSquaresFit = (Vec<f64>, DMatrix<f64>, bool);

fn solve_bounded_least_squares(
    init: &[f64],
    lower: &[f64],
    upper: &[f64],
    n_res: usize,
    cfg: &CmsCalibrationConfig,
    notional: f64,
    evaluate: impl Fn(&[f64]) -> Result<(DVector<f64>, DMatrix<f64>), CmsMarketError>,
) -> Result<LeastSquaresFit, CmsMarketError> {
    let p = init.len();
    let initial = evaluate(init)?;
    // Price residuals and their Jacobian have cash units. Remove the same
    // common unit before either optimizer forms products. Keep the requested
    // relative weighting of price and spread observations in mixed fits.
    let mut unit = match cfg.calibration_type {
        CmsCalibrationType::OnPrice
        | CmsCalibrationType::OnForwardCmsPrice
        | CmsCalibrationType::OnPriceAndCapFloor => notional,
        _ => 1.,
    };
    let peak = initial.0.amax().max(initial.1.amax());
    if peak > 0. && !(1e-8..=1e4).contains(&(peak / unit)) {
        unit = peak;
    }
    let raw = |x: &[f64]| {
        if x == init {
            Ok(initial.clone())
        } else {
            evaluate(x)
        }
    };
    let eval_res_jac = |x: &[f64]| {
        let (mut r, mut j) = raw(x)?;
        if unit != 1. {
            r.unscale_mut(unit);
            j.unscale_mut(unit);
        }
        Ok::<_, CmsMarketError>((r, j))
    };
    let scale = 1e4;
    let s2 = scale * scale;

    let mut x_best = init.to_vec();
    let mut converged = false;

    if matches!(
        cfg.method,
        CmsOptimizerMethod::Lbfgsb | CmsOptimizerMethod::HybridLbfgsbLm
    ) {
        let box_cfg = LbfgsbConfig {
            lower: lower.to_vec(),
            upper: upper.to_vec(),
            max_iterations: cfg.max_iterations,
            projected_gradient_tol: cfg.tolerance.max(1e-12),
            relative_f_tol: 1e-14,
            ..Default::default()
        };
        let mut best = f64::INFINITY;
        let sol = minimize_lbfgsb(init, &box_cfg, |x| {
            let (r, j) = eval_res_jac(x).map_err(|_| ql_math::LbfgsbError::NonFiniteEvaluation)?;
            let obj = 0.5 * s2 * r.dot(&r);
            if obj < best {
                best = obj;
                x_best.copy_from_slice(x);
            }
            let grad = (0..p).map(|k| s2 * j.column(k).dot(&r)).collect();
            Ok((obj, grad))
        });
        match sol {
            Ok(fit) => {
                x_best = fit.solution;
                converged = fit.converged;
            }
            // A rounded step can stall after repricing to machine precision.
            // Retain the best trial for LM without claiming a nonzero fit.
            Err(ql_math::LbfgsbError::LineSearchFailed) if best.is_finite() => {
                converged = (2. * best).sqrt() <= cfg.tolerance;
                if !converged && cfg.method == CmsOptimizerMethod::Lbfgsb {
                    return Err(CmsMarketError::NoConvergence);
                }
            }
            Err(_) => return Err(CmsMarketError::NoConvergence),
        }
    }

    if matches!(
        cfg.method,
        CmsOptimizerMethod::LevenbergMarquardt | CmsOptimizerMethod::HybridLbfgsbLm
    ) {
        let (r_before, _) = eval_res_jac(&x_best)?;
        let sse_before = r_before.dot(&r_before);

        let u0: Vec<f64> = (0..p)
            .map(|k| {
                let frac = ((x_best[k] - lower[k]) / (upper[k] - lower[k])).clamp(1e-8, 1. - 1e-8);
                (frac / (1. - frac)).ln()
            })
            .collect();

        if let Ok(u_sol) = levenberg_marquardt(
            DVector::from_vec(u0),
            |u| {
                let mut x = vec![0.; p];
                let mut dx = vec![0.; p];
                for k in 0..p {
                    let sig = 1. / (1. + (-u[k]).exp());
                    x[k] = lower[k] + (upper[k] - lower[k]) * sig;
                    dx[k] = (upper[k] - lower[k]) * sig * (1. - sig);
                }
                match eval_res_jac(&x) {
                    Ok((r, mut j)) => {
                        for (mut col, d) in j.column_iter_mut().zip(dx) {
                            for v in col.iter_mut() {
                                *v = *v * d * scale;
                            }
                        }
                        (r * scale, j)
                    }
                    Err(_) => (
                        DVector::from_element(n_res, f64::NAN),
                        DMatrix::zeros(n_res, p),
                    ),
                }
            },
            cfg.tolerance,
            cfg.max_iterations,
        ) {
            let x_lm: Vec<f64> = (0..p)
                .map(|k| {
                    let sig = 1. / (1. + (-u_sol[k]).exp());
                    lower[k] + (upper[k] - lower[k]) * sig
                })
                .collect();
            if let Ok((r_after, _)) = eval_res_jac(&x_lm) {
                let sse_after = r_after.dot(&r_after);
                if sse_after.is_finite() && sse_after <= sse_before {
                    x_best = x_lm;
                    converged = true;
                }
            }
        }
    }

    let (r_final, j_final) = raw(&x_best)?;
    // A reparametrized LM step can round away from a zero-residual
    // L-BFGS point. Apply the same root test to the retained point.
    let norm = r_final.iter().fold(0.0_f64, |acc, &v| acc.hypot(v / unit));
    Ok((x_best, j_final, converged || norm <= cfg.tolerance / scale))
}

struct FreeParamPack {
    slots: Vec<ParamSlot>,
    init: Vec<f64>,
    lower: Vec<f64>,
    upper: Vec<f64>,
}

impl FreeParamPack {
    fn new() -> Self {
        Self {
            slots: Vec::new(),
            init: Vec::new(),
            lower: Vec::new(),
            upper: Vec::new(),
        }
    }

    fn push(&mut self, spec: CmsParamSpec, slot: ParamSlot) {
        if let CmsParamSpec::Free {
            initial,
            lower,
            upper,
        } = spec
        {
            self.slots.push(slot);
            self.init.push(initial);
            self.lower.push(lower);
            self.upper.push(upper);
        }
    }
}

fn unpack_sabr<T: Real>(
    rev: CmsParamSpec,
    specs: &[CmsTenorSabrSpec],
    slots: &[ParamSlot],
    values: impl IntoIterator<Item = T>,
) -> (T, Vec<[T; 3]>) {
    let mut rev = T::from_f64(rev.initial());
    let mut params: Vec<_> = specs
        .iter()
        .map(|s| [s.beta, s.nu, s.rho].map(|p| T::from_f64(p.initial())))
        .collect();
    for (&slot, v) in slots.iter().zip(values) {
        match slot {
            ParamSlot::MeanReversion => rev = v,
            ParamSlot::Beta(j) => params[j][0] = v,
            ParamSlot::Nu(j) => params[j][1] = v,
            ParamSlot::Rho(j) => params[j][2] = v,
        }
    }
    (rev, params)
}

fn validate_observation_counts(
    market: &DatedCmsMarket,
    weights: &[Vec<f64>],
    calibration_type: CmsCalibrationType,
    n_params: usize,
) -> Result<usize, CmsMarketError> {
    super::check_weights(
        weights,
        market.swap_lengths.len(),
        market.swap_indices.len(),
    )?;
    let include_cap_floors = calibration_type.includes_caps();
    let n_active_obs = weights.iter().flatten().filter(|&&w| w > 0.).count()
        + if include_cap_floors {
            market
                .cap_floor_quotes
                .iter()
                .filter(|q| q.weight > 0.)
                .count()
        } else {
            0
        };
    if n_params == 0 || n_active_obs < n_params {
        return Err(CmsMarketError::RankDeficient);
    }
    Ok(market.swap_lengths.len() * market.swap_indices.len()
        + if include_cap_floors {
            market.cap_floor_quotes.len()
        } else {
            0
        })
}

fn residual_rms(residuals: &DVector<f64>) -> f64 {
    let peak = residuals.amax();
    if peak == 0. {
        return 0.;
    }
    let sum = residuals.iter().map(|r| (r / peak).powi(2)).sum::<f64>();
    peak * (sum / residuals.len() as f64).sqrt()
}

fn check_jacobian_rank(
    j_sol: DMatrix<f64>,
    p: usize,
    rank_tolerance: f64,
) -> Result<(Vec<f64>, f64), CmsMarketError> {
    if !j_sol.iter().all(|v| v.is_finite()) {
        return Err(CmsMarketError::NoConvergence);
    }
    let sv = j_sol.svd(false, false).singular_values;
    let (s_max, s_min) = (sv[0], sv[p - 1]);
    if !s_max.is_finite() || !s_min.is_finite() || s_max <= 0. || s_min <= rank_tolerance * s_max {
        return Err(CmsMarketError::RankDeficient);
    }
    Ok((sv.iter().copied().collect(), s_max / s_min))
}

/// Calibrate mean reversion and ATM-anchored SABR $(\beta, \nu, \rho)$ parameters
/// to `DatedCmsMarket` swap spreads and/or CMS cap/floor prices using analytical
/// `Dual` AD Jacobians and SVD parameter-identifiability verification.
#[allow(clippy::too_many_arguments)]
pub fn calibrate_cms_sabr_and_reversion<
    Fi: YieldTermStructure<f64> + ?Sized,
    D: YieldTermStructure<f64> + ?Sized,
>(
    market: &DatedCmsMarket,
    atm_vol: &DatedSwaptionVolMatrix<f64>,
    ibor_fixings: &IndexFixings,
    ibor_forward: &Fi,
    ibor_clock: &DayCounter,
    swap_ibor_fixings: &[&IndexFixings],
    swap_ibor_forwards: &[&dyn YieldTermStructure<f64>],
    swap_ibor_clocks: &[&DayCounter],
    discount: &D,
    discount_clock: &DayCounter,
    pricer: &CmsMarketPricer,
    weights: &[Vec<f64>],
    reversion_spec: CmsParamSpec,
    tenor_sabr_specs: &[CmsTenorSabrSpec],
    cfg: &CmsCalibrationConfig,
) -> Result<CmsSabrCalibrationResult, CmsMarketError> {
    let n_idx = market.swap_indices.len();
    let n_len = market.swap_lengths.len();
    if tenor_sabr_specs.len() != n_idx
        || swap_ibor_fixings.len() != n_idx
        || swap_ibor_forwards.len() != n_idx
        || swap_ibor_clocks.len() != n_idx
        || weights.len() != n_len
        || weights.iter().any(|r| r.len() != n_idx)
        || cfg.max_iterations == 0
        || !cfg.tolerance.is_finite()
        || cfg.tolerance <= 0.
        || !cfg.rank_tolerance.is_finite()
        || cfg.rank_tolerance <= 0.
    {
        return Err(CmsMarketError::InvalidParameters);
    }

    reversion_spec.validate(0.0, 10.0)?;
    for s in tenor_sabr_specs {
        s.beta.validate(0.0, 1.0)?;
        s.nu.validate(0.0, 10.0)?;
        s.rho.validate(-0.9999, 0.9999)?;
    }

    if matches!(reversion_spec, CmsParamSpec::Free { .. }) && !pricer.uses_mean_reversion() {
        return Err(CmsMarketError::RankDeficient);
    }

    let mut pack = FreeParamPack::new();
    pack.push(reversion_spec, ParamSlot::MeanReversion);
    for (j, s) in tenor_sabr_specs.iter().enumerate() {
        pack.push(s.beta, ParamSlot::Beta(j));
        pack.push(s.nu, ParamSlot::Nu(j));
        pack.push(s.rho, ParamSlot::Rho(j));
    }

    let p = pack.slots.len();
    let n_res = validate_observation_counts(market, weights, cfg.calibration_type, p)?;
    let FreeParamPack {
        slots,
        init,
        lower,
        upper,
    } = pack;

    let eval_ad = |x: &[f64]| -> Result<(DVector<f64>, DMatrix<f64>), CmsMarketError> {
        const CHUNK: usize = 8;
        let mut r_out = DVector::zeros(n_res);
        let mut j_out = DMatrix::zeros(n_res, p);

        let ibor_lift = CurveLift(ibor_forward);
        let disc_lift = CurveLift(discount);
        let swap_fwd_lifts: Vec<CurveLift<'_, dyn YieldTermStructure<f64>>> =
            swap_ibor_forwards.iter().map(|&c| CurveLift(c)).collect();

        for base in (0..p).step_by(CHUNK) {
            let width = (p - base).min(CHUNK);
            let seeded = x.iter().enumerate().map(|(i, &v)| {
                if (base..base + width).contains(&i) {
                    Dual::<CHUNK>::variable(v, i - base)
                } else {
                    Dual::from_value(v)
                }
            });
            let (mean_rev, params) = unpack_sabr(reversion_spec, tenor_sabr_specs, &slots, seeded);
            let ibor_mkt = IndexMarket {
                as_of: market.as_of,
                history: ibor_fixings,
                policy: Default::default(),
                forward: &ibor_lift,
                curve_clock: ibor_clock,
            };
            let swap_mkts: Vec<DatedSwapIndexMarket<'_, Dual<CHUNK>>> = (0..n_idx)
                .map(|j| DatedSwapIndexMarket {
                    index: &market.swap_indices[j],
                    ibor: IndexMarket {
                        as_of: market.as_of,
                        history: swap_ibor_fixings[j],
                        policy: Default::default(),
                        forward: &swap_fwd_lifts[j],
                        curve_clock: swap_ibor_clocks[j],
                    },
                    discount: &disc_lift,
                    discount_clock,
                    today: TodayFixing::UseIfKnown,
                })
                .collect();

            let (flt, sp, spot, fwd, cf) = market.evaluate_generic(
                &ibor_mkt,
                &swap_mkts,
                &disc_lift,
                discount_clock,
                pricer,
                mean_rev,
                sabr_lookup(atm_vol, &params),
            )?;
            let res_ad = build_residual_vector(
                market,
                weights,
                cfg.calibration_type,
                &flt,
                &sp,
                &spot,
                &fwd,
                &cf,
            )?;
            for (row, z) in res_ad.iter().enumerate() {
                if base == 0 {
                    r_out[row] = z.val;
                }
                for lane in 0..width {
                    j_out[(row, base + lane)] = z.d[lane];
                }
            }
        }
        Ok((r_out, j_out))
    };

    let (x_sol, j_sol, converged) = solve_bounded_least_squares(
        &init,
        &lower,
        &upper,
        n_res,
        cfg,
        market.convention.notional,
        eval_ad,
    )?;

    let (singular_values, condition_number) = check_jacobian_rank(j_sol, p, cfg.rank_tolerance)?;

    let (mean_reversion, params) = unpack_sabr(reversion_spec, tenor_sabr_specs, &slots, x_sol);
    let tenor_sabr: Vec<_> = params
        .iter()
        .map(|&[beta, nu, rho]| CalibratedTenorSabr { beta, nu, rho })
        .collect();

    let ibor_mkt_f64 = IndexMarket {
        as_of: market.as_of,
        history: ibor_fixings,
        policy: Default::default(),
        forward: ibor_forward,
        curve_clock: ibor_clock,
    };
    let disc_f64 = CurveLift(discount);
    let swap_mkts_f64: Vec<DatedSwapIndexMarket<'_, f64>> = (0..n_idx)
        .map(|j| DatedSwapIndexMarket {
            index: &market.swap_indices[j],
            ibor: IndexMarket {
                as_of: market.as_of,
                history: swap_ibor_fixings[j],
                policy: Default::default(),
                forward: swap_ibor_forwards[j],
                curve_clock: swap_ibor_clocks[j],
            },
            discount: &disc_f64,
            discount_clock,
            today: TodayFixing::UseIfKnown,
        })
        .collect();

    let sheet = market.evaluate(
        &ibor_mkt_f64,
        &swap_mkts_f64,
        discount,
        discount_clock,
        pricer,
        mean_reversion,
        sabr_lookup(atm_vol, &params),
    )?;

    let r_sol = sheet_residuals(&sheet, market, weights, cfg.calibration_type)?;
    let weighted_error = residual_rms(&r_sol);
    Ok(CmsSabrCalibrationResult {
        mean_reversion,
        tenor_sabr,
        sheet,
        weighted_error,
        residuals: r_sol.iter().copied().collect(),
        singular_values,
        condition_number,
        converged,
    })
}

/// QuantLib-style `CmsMarketCalibration` against a `DatedSwaptionSmileCube`:
/// calibrates per-swap-tenor $\beta_j \in (0, 1)$ (refitting $(\alpha, \nu, \rho)$
/// across the swaption smile cube at each step) and optional free mean reversion,
/// enforcing full Jacobian rank at the solution.
#[allow(clippy::too_many_arguments)]
pub fn calibrate_cms_cube_beta<
    Fi: YieldTermStructure<f64> + ?Sized,
    D: YieldTermStructure<f64> + ?Sized,
>(
    market: &DatedCmsMarket,
    smile_cube: &DatedSwaptionSmileCube<f64>,
    short_swap_market: &DatedSwapIndexMarket<'_, f64>,
    long_swap_market: &DatedSwapIndexMarket<'_, f64>,
    sabr_fit_template: &SabrCubeFit,
    ibor_market: &IndexMarket<'_, Fi>,
    swap_markets: &[DatedSwapIndexMarket<'_, f64>],
    discount: &D,
    discount_clock: &DayCounter,
    pricer: &CmsMarketPricer,
    weights: &[Vec<f64>],
    beta_specs: &[CmsParamSpec],
    reversion_spec: CmsParamSpec,
    cfg: &CmsCalibrationConfig,
) -> Result<CmsCubeBetaCalibrationResult, CmsMarketError> {
    let n_idx = market.swap_indices.len();
    let n_len = market.swap_lengths.len();
    if beta_specs.len() != n_idx
        || swap_markets.len() != n_idx
        || weights.len() != n_len
        || weights.iter().any(|r| r.len() != n_idx)
        || cfg.max_iterations == 0
        || !cfg.tolerance.is_finite()
        || cfg.tolerance <= 0.
        || !cfg.rank_tolerance.is_finite()
        || cfg.rank_tolerance <= 0.
    {
        return Err(CmsMarketError::InvalidParameters);
    }
    reversion_spec.validate(0.0, 10.0)?;
    for &b in beta_specs {
        b.validate(1e-4, 0.9999)?;
    }
    if matches!(reversion_spec, CmsParamSpec::Free { .. }) && !pricer.uses_mean_reversion() {
        return Err(CmsMarketError::RankDeficient);
    }

    let mut pack = FreeParamPack::new();
    for (j, &b) in beta_specs.iter().enumerate() {
        pack.push(b, ParamSlot::Beta(j));
    }
    pack.push(reversion_spec, ParamSlot::MeanReversion);

    let p = pack.slots.len();
    let n_res = validate_observation_counts(market, weights, cfg.calibration_type, p)?;
    let FreeParamPack {
        slots,
        init,
        lower,
        upper,
    } = pack;

    let unpack = |x: &[f64]| -> (Vec<f64>, f64) {
        let mut betas: Vec<_> = beta_specs.iter().map(|p| p.initial()).collect();
        let mut rev = reversion_spec.initial();
        for (&slot, &val) in slots.iter().zip(x) {
            match slot {
                ParamSlot::Beta(j) => betas[j] = val,
                ParamSlot::MeanReversion => rev = val,
                _ => {}
            }
        }
        (betas, rev)
    };

    let fit_cube = |beta| {
        let mut cfg = sabr_fit_template.clone();
        cfg.beta = beta;
        DatedSabrSwaptionCube::fit(smile_cube, short_swap_market, long_swap_market, &cfg)
    };
    let fit_all = |betas: &[f64]| {
        betas
            .iter()
            .copied()
            .map(fit_cube)
            .collect::<Result<Vec<_>, _>>()
    };
    let eval_point = |cubes: &[DatedSabrSwaptionCube],
                      rev: f64|
     -> Result<(DVector<f64>, CmsMarketSheet), CmsMarketError> {
        let sheet = market.evaluate(
            ibor_market,
            swap_markets,
            discount,
            discount_clock,
            pricer,
            rev,
            |col, q| {
                cubes[col]
                    .quote_for_swaption(q, true)
                    .map_err(|_| CmsError::InvalidSmile)
            },
        )?;
        let residuals = sheet_residuals(&sheet, market, weights, cfg.calibration_type)?;
        Ok((residuals, sheet))
    };

    let eval_res_jac = |x: &[f64]| -> Result<(DVector<f64>, DMatrix<f64>), CmsMarketError> {
        let (betas, rev) = unpack(x);
        let mut cubes = fit_all(&betas)?;
        let (r0, _) = eval_point(&cubes, rev)?;
        let mut jac = DMatrix::zeros(n_res, p);
        let eps = 1e-5;
        for k in 0..p {
            let h = eps * (upper[k] - lower[k]).clamp(1e-2, 1.0);
            let xp = (x[k] + h).min(upper[k]);
            let xm = (x[k] - h).max(lower[k]);
            let span = xp - xm;
            if span <= 0. {
                return Err(CmsMarketError::InvalidParameters);
            }
            // The smile fit is independent of mean reversion. A beta bump
            // affects only its own swap tenor, so refit just that column.
            let mut trial = |v: f64| -> Result<DVector<f64>, CmsMarketError> {
                if v == x[k] {
                    return Ok(r0.clone());
                }
                if let ParamSlot::Beta(j) = slots[k] {
                    let original = std::mem::replace(&mut cubes[j], fit_cube(v)?);
                    let (r, _) = eval_point(&cubes, rev)?;
                    cubes[j] = original;
                    Ok(r)
                } else {
                    Ok(eval_point(&cubes, v)?.0)
                }
            };
            let rp = trial(xp)?;
            let rm = trial(xm)?;
            for row in 0..n_res {
                jac[(row, k)] = (rp[row] - rm[row]) / span;
            }
        }
        Ok((r0, jac))
    };

    let (x_sol, j_sol, converged) = solve_bounded_least_squares(
        &init,
        &lower,
        &upper,
        n_res,
        cfg,
        market.convention.notional,
        eval_res_jac,
    )?;
    if !converged {
        return Err(CmsMarketError::NoConvergence);
    }

    let (singular_values, condition_number) = check_jacobian_rank(j_sol, p, cfg.rank_tolerance)?;

    let (betas, mean_reversion) = unpack(&x_sol);
    let fitted_cubes = fit_all(&betas)?;
    let (r_sol, sheet) = eval_point(&fitted_cubes, mean_reversion)?;
    let weighted_error = residual_rms(&r_sol);

    Ok(CmsCubeBetaCalibrationResult {
        betas,
        mean_reversion,
        fitted_cubes,
        sheet,
        weighted_error,
        residuals: r_sol.iter().copied().collect(),
        singular_values,
        condition_number,
    })
}
