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

/// Solve Hagan's ATM SABR equation for $\alpha > 0$ matching `atm_vol` at `(f, expiry)`,
/// lifting sensitivities to `T` (`Dual`/`Dual2`/`TapeVar`) via exact inversion or two
/// analytical Newton steps. Under `normal == true` with constant unseeded $\beta = 0$,
/// admits all finite $F \in \mathbb{R}$ via the exact linear relation
/// $\alpha = \sigma_{N,\mathrm{ATM}} / (1 + \frac{2 - 3\rho^2}{24}\nu^2 T)$.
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

        if pure_normal {
            let t_r = T::from_f64(expiry);
            let c0 = T::one() + t_r * (T::from_f64(2.) - rho * rho * 3.) * nu * nu / 24.;
            if !c0.all_lanes_finite() || c0.val() <= 0. {
                return Err(CmsError::InvalidSmile);
            }
            let a = atm_vol / c0;
            if !a.all_lanes_finite() || a.val() <= 0. {
                return Err(CmsError::InvalidSmile);
            }
            return Ok(a);
        }

        let fv = f.val();
        let bv = beta.val();
        let nv = nu.val();
        let rv = rho.val();
        let v_atm = atm_vol.val();

        let eval_f64 = |a: f64| -> f64 {
            if a <= 0. {
                return -v_atm;
            }
            let m = fv.powf(1. - bv);
            let c0 = 1. + expiry * (2. - 3. * rv * rv) * nv * nv / 24.;
            let c1 = expiry * rv * bv * nv / (4. * m);
            if normal {
                let scale = fv.powf(bv);
                let c2 = -expiry * bv * (2. - bv) / (24. * m * m);
                scale * a * (c0 + a * (c1 + c2 * a)) - v_atm
            } else {
                let c2 = expiry * (1. - bv) * (1. - bv) / (24. * m * m);
                (a / m) * (c0 + a * (c1 + c2 * a)) - v_atm
            }
        };

        let guess = if normal {
            v_atm / fv.powf(bv)
        } else {
            v_atm * fv.powf(1. - bv)
        };
        if !guess.is_finite() || guess <= 0. {
            return Err(CmsError::InvalidSmile);
        }

        // Bracket positive root closest to `guess`.
        let mut lo = guess * 0.25;
        let mut hi = guess * 2.0;
        let mut bracketed = false;
        for _ in 0..24 {
            let flo = eval_f64(lo);
            let fhi = eval_f64(hi);
            if flo.is_finite() && fhi.is_finite() && flo <= 0. && fhi >= 0. {
                bracketed = true;
                break;
            }
            if fhi < 0. && normal {
                // Normal CEV term has a negative cubic coefficient at huge alpha; scan inward around peak.
                hi *= 1.3;
            } else {
                lo *= 0.5;
                hi *= 2.0;
            }
        }
        let a0 = if bracketed {
            brent_solve(eval_f64, lo, hi, 1e-15, 200).map_err(|_| CmsError::InvalidSmile)?
        } else {
            // Fallback damped scalar Newton from `guess`.
            let mut a = guess;
            for _ in 0..30 {
                let m = fv.powf(1. - bv);
                let c0 = 1. + expiry * (2. - 3. * rv * rv) * nv * nv / 24.;
                let c1 = expiry * rv * bv * nv / (4. * m);
                let (val, der) = if normal {
                    let s = fv.powf(bv);
                    let c2 = -expiry * bv * (2. - bv) / (24. * m * m);
                    (
                        s * a * (c0 + a * (c1 + c2 * a)) - v_atm,
                        s * (c0 + a * (2. * c1 + 3. * c2 * a)),
                    )
                } else {
                    let c2 = expiry * (1. - bv) * (1. - bv) / (24. * m * m);
                    (
                        (a / m) * (c0 + a * (c1 + c2 * a)) - v_atm,
                        (c0 + a * (2. * c1 + 3. * c2 * a)) / m,
                    )
                };
                if !der.is_finite() || der <= 0. {
                    return Err(CmsError::InvalidSmile);
                }
                let next = (a - val / der).max(1e-12);
                if (next - a).abs() <= 1e-15 * a {
                    a = next;
                    break;
                }
                a = next;
            }
            if eval_f64(a).abs() > 1e-10 * v_atm.max(1.) {
                return Err(CmsError::InvalidSmile);
            }
            a
        };

        if !f.has_nonzero_derivative_lanes()
            && !atm_vol.has_nonzero_derivative_lanes()
            && !beta.has_nonzero_derivative_lanes()
            && !nu.has_nonzero_derivative_lanes()
            && !rho.has_nonzero_derivative_lanes()
        {
            return Ok(T::from_f64(a0));
        }

        let one = T::one();
        let t_r = T::from_f64(expiry);
        let m = f.pow(one - beta);
        let c0 = one + t_r * (T::from_f64(2.) - rho * rho * 3.) * nu * nu / 24.;
        let c1 = t_r * rho * beta * nu / (m * 4.);
        let c2 = if normal {
            -t_r * beta * (T::from_f64(2.) - beta) / (m * m * 24.)
        } else {
            t_r * (one - beta) * (one - beta) / (m * m * 24.)
        };
        let scale = if normal { f.pow(beta) } else { one / m };

        let mut a = T::from_f64(a0);
        for _ in 0..2 {
            let g = scale * a * (c0 + a * (c1 + c2 * a)) - atm_vol;
            let dg = scale * (c0 + a * (c1 * 2. + c2 * a * 3.));
            if !dg.all_lanes_finite() || dg.val() <= 0. {
                return Err(CmsError::InvalidSmile);
            }
            a -= g / dg;
        }
        if !a.all_lanes_finite() || a.val() <= 0. {
            return Err(CmsError::InvalidSmile);
        }
        Ok(a)
    })
}

fn eval_sabr_smile_from_atm<T: Real>(
    atm_matrix: &DatedSwaptionVolMatrix<f64>,
    q: SwaptionVolQuery<T>,
    beta: T,
    nu: T,
    rho: T,
) -> Result<SwaptionVolQuote<T>, CmsError> {
    let atm_q = atm_matrix
        .quote(q.exercise, q.swap_length, 0., true)
        .map_err(|_| CmsError::InvalidSmile)?;
    let t = atm_matrix
        .clock()
        .year_fraction(atm_matrix.reference_date(), q.exercise, None, None);
    if !t.is_finite() || t <= 0. {
        return Err(CmsError::InvalidDates);
    }
    let (normal, shift) = match atm_q.model {
        OptionletModel::Normal => (true, 0.),
        OptionletModel::ShiftedLognormal { shift } => (false, shift),
    };
    let pure_normal = normal && beta.val() == 0.0 && !beta.has_nonzero_derivative_lanes();
    let f = q.forward + shift;
    let k = q.strike + shift;
    if !f.all_lanes_finite()
        || !k.all_lanes_finite()
        || (!pure_normal && (f.val() <= 0. || k.val() <= 0.))
    {
        return Err(CmsError::InvalidSmile);
    }
    let alpha =
        solve_sabr_alpha_from_atm(normal, f, t, T::from_f64(atm_q.volatility), beta, nu, rho)?;
    let vol = if normal {
        normal_sabr_vol(f, k, T::from_f64(t), alpha, beta, rho, nu)
    } else {
        AdSabrSmile {
            forward: f,
            expiry: T::from_f64(t),
            alpha,
            beta,
            rho,
            nu,
        }
        .vol(k)
    };
    if !vol.all_lanes_finite() || vol.val() <= 0. {
        return Err(CmsError::InvalidSmile);
    }
    let model = match atm_q.model {
        OptionletModel::Normal => OptionletModel::Normal,
        OptionletModel::ShiftedLognormal { shift } => OptionletModel::ShiftedLognormal {
            shift: T::from_f64(shift),
        },
    };
    Ok(SwaptionVolQuote {
        model,
        volatility: vol,
    })
}

struct CurveLift<'a, F: YieldTermStructure<f64> + ?Sized>(pub &'a F);

impl<F: YieldTermStructure<f64> + ?Sized> YieldTermStructure<f64> for CurveLift<'_, F> {
    fn reference_date(&self) -> ql_time::Date {
        self.0.reference_date()
    }
    fn discount_factor(&self, t: f64) -> f64 {
        self.0.discount_factor(t)
    }
    fn zero_rate(&self, t: f64) -> f64 {
        self.0.zero_rate(t)
    }
    fn instantaneous_forward(&self, t: f64) -> f64 {
        self.0.instantaneous_forward(t)
    }
}

impl<const N: usize, F: YieldTermStructure<f64> + ?Sized> YieldTermStructure<Dual<N>>
    for CurveLift<'_, F>
{
    fn reference_date(&self) -> ql_time::Date {
        self.0.reference_date()
    }
    fn discount_factor(&self, t: f64) -> Dual<N> {
        Dual::from_value(self.0.discount_factor(t))
    }
    fn zero_rate(&self, t: f64) -> Dual<N> {
        Dual::from_value(self.0.zero_rate(t))
    }
    fn instantaneous_forward(&self, t: f64) -> Dual<N> {
        Dual::from_value(self.0.instantaneous_forward(t))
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
    if weights.len() != n_len
        || weights
            .iter()
            .any(|r| r.len() != n_idx || r.iter().any(|&w| !w.is_finite() || w < 0.))
    {
        return Err(CmsMarketError::InvalidMarket);
    }
    let mut out = Vec::with_capacity(n_len * n_idx + market.cap_floor_quotes.len());
    match cal_type {
        CmsCalibrationType::OnSpread | CmsCalibrationType::OnSpreadAndCapFloor => {
            for i in 0..n_len {
                for j in 0..n_idx {
                    let w = weights[i][j].sqrt();
                    let mid = market.spread_quotes[i][j].mid();
                    out.push((mdl_spreads[i][j] - mid) * w);
                }
            }
        }
        CmsCalibrationType::OnPrice | CmsCalibrationType::OnPriceAndCapFloor => {
            for i in 0..n_len {
                for j in 0..n_idx {
                    let w = weights[i][j].sqrt();
                    let mid = market.spread_quotes[i][j].mid();
                    let mkt_spot = -(float_stats[i].0 + float_stats[i].1 * (mid / 1e-4));
                    out.push((mdl_spot[i][j] - mkt_spot) * w);
                }
            }
        }
        CmsCalibrationType::OnForwardCmsPrice => {
            for j in 0..n_idx {
                let mut prev = T::zero();
                let mut mkt_fwd_col = Vec::with_capacity(n_len);
                for i in 0..n_len {
                    let mid = market.spread_quotes[i][j].mid();
                    let mkt_spot = -(float_stats[i].0 + float_stats[i].1 * (mid / 1e-4));
                    mkt_fwd_col.push(mkt_spot - prev);
                    prev = mkt_spot;
                }
                for (i, &mf) in mkt_fwd_col.iter().enumerate() {
                    let w = weights[i][j].sqrt();
                    out.push((mdl_fwd[i][j] - mf) * w);
                }
            }
            // Reorder into row-major `(i, j)` matching `CmsMarket::weightedMeans`.
            let col_major = out;
            out = Vec::with_capacity(col_major.len());
            for i in 0..n_len {
                for j in 0..n_idx {
                    out.push(col_major[j * n_len + i]);
                }
            }
        }
    }
    if matches!(
        cal_type,
        CmsCalibrationType::OnSpreadAndCapFloor | CmsCalibrationType::OnPriceAndCapFloor
    ) {
        for (pv, q) in cap_floor_pvs.iter().zip(&market.cap_floor_quotes) {
            out.push((*pv - q.market_price) * q.weight.sqrt());
        }
    }
    Ok(out)
}

type LeastSquaresFit = (Vec<f64>, DVector<f64>, DMatrix<f64>, bool);

fn solve_bounded_least_squares(
    init: &[f64],
    lower: &[f64],
    upper: &[f64],
    n_res: usize,
    cfg: &CmsCalibrationConfig,
    eval_res_jac: impl Fn(&[f64]) -> Result<(DVector<f64>, DMatrix<f64>), CmsMarketError>,
) -> Result<LeastSquaresFit, CmsMarketError> {
    let p = init.len();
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
        let sol = minimize_lbfgsb(&x_best, &box_cfg, |x| {
            let (r, j) = eval_res_jac(x).map_err(|_| ql_math::LbfgsbError::NonFiniteEvaluation)?;
            let obj = 0.5 * s2 * r.dot(&r);
            let grad = (0..p).map(|k| s2 * j.column(k).dot(&r)).collect();
            Ok((obj, grad))
        })
        .map_err(|_| CmsMarketError::NoConvergence)?;
        x_best = sol.solution;
        converged = sol.converged;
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
                    Ok((r, j)) => {
                        let mut ju = DMatrix::zeros(n_res, p);
                        for col in 0..p {
                            for row in 0..n_res {
                                ju[(row, col)] = j[(row, col)] * dx[col] * scale;
                            }
                        }
                        (r * scale, ju)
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

    let (r_final, j_final) = eval_res_jac(&x_best)?;
    Ok((x_best, r_final, j_final, converged))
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

fn validate_observation_counts(
    market: &DatedCmsMarket,
    weights: &[Vec<f64>],
    calibration_type: CmsCalibrationType,
    n_params: usize,
) -> Result<usize, CmsMarketError> {
    let include_cap_floors = matches!(
        calibration_type,
        CmsCalibrationType::OnSpreadAndCapFloor | CmsCalibrationType::OnPriceAndCapFloor
    );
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

fn check_jacobian_rank(
    j_sol: DMatrix<f64>,
    p: usize,
    rank_tolerance: f64,
) -> Result<(Vec<f64>, f64), CmsMarketError> {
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
            let mut mean_rev = match reversion_spec {
                CmsParamSpec::Fixed(v) => Dual::<CHUNK>::from_value(v),
                CmsParamSpec::Free { .. } => Dual::from_value(0.),
            };
            let mut betas: Vec<Dual<CHUNK>> = tenor_sabr_specs
                .iter()
                .map(|s| match s.beta {
                    CmsParamSpec::Fixed(v) => Dual::from_value(v),
                    CmsParamSpec::Free { .. } => Dual::from_value(0.),
                })
                .collect();
            let mut nus: Vec<Dual<CHUNK>> = tenor_sabr_specs
                .iter()
                .map(|s| match s.nu {
                    CmsParamSpec::Fixed(v) => Dual::from_value(v),
                    CmsParamSpec::Free { .. } => Dual::from_value(0.),
                })
                .collect();
            let mut rhos: Vec<Dual<CHUNK>> = tenor_sabr_specs
                .iter()
                .map(|s| match s.rho {
                    CmsParamSpec::Fixed(v) => Dual::from_value(v),
                    CmsParamSpec::Free { .. } => Dual::from_value(0.),
                })
                .collect();

            for (idx, (&slot, &val)) in slots.iter().zip(x).enumerate() {
                let d = if idx >= base && idx < base + width {
                    Dual::<CHUNK>::variable(val, idx - base)
                } else {
                    Dual::<CHUNK>::from_value(val)
                };
                match slot {
                    ParamSlot::MeanReversion => mean_rev = d,
                    ParamSlot::Beta(j) => betas[j] = d,
                    ParamSlot::Nu(j) => nus[j] = d,
                    ParamSlot::Rho(j) => rhos[j] = d,
                }
            }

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
                |col, q| eval_sabr_smile_from_atm(atm_vol, q, betas[col], nus[col], rhos[col]),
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
                if !z.all_lanes_finite() {
                    return Err(CmsMarketError::NoConvergence);
                }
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

    // Validate initial point first.
    let _ = eval_ad(&init)?;
    let (x_sol, r_sol, j_sol, converged) =
        solve_bounded_least_squares(&init, &lower, &upper, n_res, cfg, eval_ad)?;

    let (singular_values, condition_number) = check_jacobian_rank(j_sol, p, cfg.rank_tolerance)?;

    let mut mean_reversion = match reversion_spec {
        CmsParamSpec::Fixed(v) => v,
        CmsParamSpec::Free { .. } => 0.,
    };
    let mut tenor_sabr: Vec<CalibratedTenorSabr> = tenor_sabr_specs
        .iter()
        .map(|s| CalibratedTenorSabr {
            beta: match s.beta {
                CmsParamSpec::Fixed(v) => v,
                CmsParamSpec::Free { .. } => 0.,
            },
            nu: match s.nu {
                CmsParamSpec::Fixed(v) => v,
                CmsParamSpec::Free { .. } => 0.,
            },
            rho: match s.rho {
                CmsParamSpec::Fixed(v) => v,
                CmsParamSpec::Free { .. } => 0.,
            },
        })
        .collect();

    for (&slot, &val) in slots.iter().zip(&x_sol) {
        match slot {
            ParamSlot::MeanReversion => mean_reversion = val,
            ParamSlot::Beta(j) => tenor_sabr[j].beta = val,
            ParamSlot::Nu(j) => tenor_sabr[j].nu = val,
            ParamSlot::Rho(j) => tenor_sabr[j].rho = val,
        }
    }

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
        |col, q| {
            let p_col = tenor_sabr[col];
            eval_sabr_smile_from_atm(atm_vol, q, p_col.beta, p_col.nu, p_col.rho)
        },
    )?;

    let weighted_error = (r_sol.dot(&r_sol) / n_res as f64).sqrt();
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
        let mut betas: Vec<f64> = beta_specs
            .iter()
            .map(|b| match *b {
                CmsParamSpec::Fixed(v) => v,
                CmsParamSpec::Free { .. } => 0.,
            })
            .collect();
        let mut rev = match reversion_spec {
            CmsParamSpec::Fixed(v) => v,
            CmsParamSpec::Free { .. } => 0.,
        };
        for (&slot, &val) in slots.iter().zip(x) {
            match slot {
                ParamSlot::Beta(j) => betas[j] = val,
                ParamSlot::MeanReversion => rev = val,
                _ => {}
            }
        }
        (betas, rev)
    };

    let eval_point = |x: &[f64]| -> Result<
        (DVector<f64>, Vec<DatedSabrSwaptionCube>, CmsMarketSheet),
        CmsMarketError,
    > {
        let (betas, rev) = unpack(x);
        let mut cubes = Vec::with_capacity(n_idx);
        for &b in &betas {
            let mut fit_cfg = sabr_fit_template.clone();
            fit_cfg.beta = b;
            cubes.push(DatedSabrSwaptionCube::fit(
                smile_cube,
                short_swap_market,
                long_swap_market,
                &fit_cfg,
            )?);
        }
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
        let flt: Vec<(f64, f64)> = sheet
            .spot_float_leg_npv
            .iter()
            .copied()
            .zip(sheet.spot_float_leg_bps.iter().copied())
            .collect();
        let vec_res = build_residual_vector(
            market,
            weights,
            cfg.calibration_type,
            &flt,
            &sheet.mdl_spreads,
            &sheet.mdl_spot_cms_leg_npv,
            &sheet.mdl_fwd_cms_leg_npv,
            &sheet.cap_floor_mdl_prices,
        )?;
        Ok((DVector::from_vec(vec_res), cubes, sheet))
    };

    let eval_res_jac = |x: &[f64]| -> Result<(DVector<f64>, DMatrix<f64>), CmsMarketError> {
        let (r0, _, _) = eval_point(x)?;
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
            let mut x_hi = x.to_vec();
            let mut x_lo = x.to_vec();
            x_hi[k] = xp;
            x_lo[k] = xm;
            let (rp, _, _) = eval_point(&x_hi)?;
            let (rm, _, _) = eval_point(&x_lo)?;
            for row in 0..n_res {
                jac[(row, k)] = (rp[row] - rm[row]) / span;
            }
        }
        Ok((r0, jac))
    };

    let _ = eval_point(&init)?;
    let (x_sol, r_sol, j_sol, _) =
        solve_bounded_least_squares(&init, &lower, &upper, n_res, cfg, eval_res_jac)?;

    let (singular_values, condition_number) = check_jacobian_rank(j_sol, p, cfg.rank_tolerance)?;

    let (betas, mean_reversion) = unpack(&x_sol);
    let (_, fitted_cubes, sheet) = eval_point(&x_sol)?;
    let weighted_error = (r_sol.dot(&r_sol) / n_res as f64).sqrt();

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
