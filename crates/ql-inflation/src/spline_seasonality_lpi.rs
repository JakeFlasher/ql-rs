//! Log-CPI interpolation with endpoint secants and centered interior
//! derivatives. The weighted fit is linear in log levels and log seasonal
//! factors. Sparse annual quotes hold normalized seasonality fixed.

use crate::JarrowYildirimParams;
use nalgebra::{DMatrix, DVector};
use ql_ad::Real;
use ql_math::scaled_math::log_ratio;
use thiserror::Error;

#[derive(Clone, Debug, Error, PartialEq)]
pub enum InflationSplineLpiError {
    #[error("invalid CPI spline/seasonality template: {0}")]
    InvalidTemplate(&'static str),
    #[error("monthly seasonality is rank deficient")]
    RankDeficientSeasonality,
    #[error("inflation solver failed: {0}")]
    SolverFailed(&'static str),
}

/// Inputs for a global CPI spline.  `knot_times` are year fractions and
/// `knot_cpis` are index levels (not rates).  Seasonality is represented by
/// twelve positive multiplicative factors; its log factors are normalized to
/// zero sum by the solver.
#[derive(Clone, Debug, PartialEq)]
pub struct CpiSplineSeasonalityTemplate<T: Real = f64> {
    pub knot_times: Vec<T>,
    pub knot_cpis: Vec<T>,
    pub seasonality: Vec<T>,
    pub sim_lag_months: i32,
    pub obs_lag_months: i32,
    pub seasonality_regularization: T,
}

impl<T: Real> CpiSplineSeasonalityTemplate<T> {
    pub fn new(knot_times: Vec<T>, knot_cpis: Vec<T>) -> Self {
        Self {
            knot_times,
            knot_cpis,
            seasonality: vec![T::one(); 12],
            sim_lag_months: 0,
            obs_lag_months: 0,
            seasonality_regularization: T::from_f64(1e-10),
        }
    }

    pub fn with_seasonality(mut self, factors: Vec<T>) -> Self {
        self.seasonality = factors;
        self
    }

    pub fn with_lags(mut self, sim_lag_months: i32, obs_lag_months: i32) -> Self {
        self.sim_lag_months = sim_lag_months;
        self.obs_lag_months = obs_lag_months;
        self
    }

    /// Evaluate the cubic Hermite spline in log-index space. Clamps flat at the
    /// knot boundaries, preserving positive index levels in stress scenarios.
    pub fn cpi_at(&self, t: T) -> T {
        eval_log_hermite_cpi(&self.knot_times, &self.knot_cpis, t)
    }

    pub fn seasonality_factor(&self, month: usize) -> T {
        self.seasonality
            .get(month % 12)
            .copied()
            .unwrap_or_else(T::one)
    }

    pub fn forward_cpi(&self, t: T, month: usize) -> T {
        self.cpi_at(t) * self.seasonality_factor(month)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InflationCalibrationQuote<T: Real = f64> {
    pub time: T,
    pub cpi: T,
    pub weight: T,
    pub month: usize,
}

impl<T: Real> InflationCalibrationQuote<T> {
    pub fn new(time: T, cpi: T) -> Self {
        Self {
            time,
            cpi,
            weight: T::one(),
            month: 0,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct CalibratedSplineInflationCurve {
    pub knot_times: Vec<f64>,
    pub knot_cpis: Vec<f64>,
    pub seasonality: Vec<f64>,
    pub residuals: Vec<f64>,
    /// Log-quote design in knot and monthly log levels.
    pub quote_jacobian: DMatrix<f64>,
    /// Regularized weighted normal matrix before fixing or constraining seasonality.
    pub quote_hessian: DMatrix<f64>,
    pub sim_lag_months: i32,
    pub obs_lag_months: i32,
}

impl CalibratedSplineInflationCurve {
    pub fn cpi_at(&self, t: f64) -> f64 {
        eval_log_hermite_cpi(&self.knot_times, &self.knot_cpis, t)
    }

    pub fn seasonality_factor(&self, month: usize) -> f64 {
        self.seasonality.get(month % 12).copied().unwrap_or(1.0)
    }
}

pub fn try_solve_global_cpi_spline_curve(
    template: &CpiSplineSeasonalityTemplate<f64>,
    quotes: &[InflationCalibrationQuote<f64>],
) -> Result<CalibratedSplineInflationCurve, InflationSplineLpiError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        validate_template(template)?;
        let n = template.knot_times.len();
        let m = quotes.len();
        for q in quotes {
            if !q.time.all_lanes_finite()
                || !q.cpi.all_lanes_finite()
                || !q.weight.all_lanes_finite()
                || q.cpi <= 0.0
                || q.weight < 0.0
            {
                return Err(InflationSplineLpiError::SolverFailed("non-finite quote"));
            }
        }
        let y0: Vec<f64> = template.knot_cpis.iter().map(|x| x.ln()).collect();
        let mut s0: Vec<f64> = if template.seasonality.len() == 12 {
            template.seasonality.iter().map(|x| x.ln()).collect()
        } else {
            vec![0.0; 12]
        };
        let s0_mean = s0.iter().sum::<f64>() / 12.0;
        for v in &mut s0 {
            *v -= s0_mean;
        }

        // Exact design matrix for log CPI(t) + log S_{month} in knot log-CPIs
        // and 12 log-seasonality factors.
        let mut jac = DMatrix::<f64>::zeros(m, n + 12);
        let mut rhs_res = DVector::<f64>::zeros(m);
        let mut month_mask = 0u16;
        for (row, q) in quotes.iter().enumerate() {
            let basis = hermite_basis(&template.knot_times, q.time);
            jac[(row, basis.anchor)] = 1.;
            for (hi, lo, w) in basis.differences {
                jac[(row, hi)] += w;
                jac[(row, lo)] -= w;
            }
            let mo = q.month % 12;
            jac[(row, n + mo)] = 1.0;
            if q.weight > 0. {
                month_mask |= 1u16 << mo;
            }
            let pred_y: f64 = (0..n).map(|j| jac[(row, j)] * y0[j]).sum();
            rhs_res[row] = (q.cpi.ln() - (pred_y + s0[mo])) * q.weight.sqrt();
        }

        let dim = n + 12;
        let lambda_seas = template.seasonality_regularization.max(1e-10);
        let mut weighted = jac.clone();
        for (mut row, q) in weighted.row_iter_mut().zip(quotes) {
            row *= q.weight.sqrt();
        }
        let mut h = weighted.transpose() * &weighted;
        let rhs = weighted.transpose() * rhs_res;
        for i in 0..dim {
            h[(i, i)] += if i < n { 1e-12 } else { lambda_seas };
        }
        if !h.iter().chain(rhs.iter()).all(|x| x.is_finite()) {
            return Err(InflationSplineLpiError::SolverFailed(
                "non-finite normal equations",
            ));
        }

        let mut y_sol = y0.clone();
        let mut logs = s0;
        if month_mask != 0 {
            let solution = if month_mask.count_ones() == 1 {
                // A single quoted month identifies no seasonal differences.
                h.view((0, 0), (n, n))
                    .into_owned()
                    .lu()
                    .solve(&rhs.rows(0, n))
            } else {
                // The knot penalty anchors the prior. Seasonal levels shrink
                // toward one, subject to the zero-sum log constraint.
                let mut kkt = h.clone().resize(dim + 1, dim + 1, 0.);
                let mut b = rhs.resize_vertically(dim + 1, 0.);
                for (i, &s) in logs.iter().enumerate() {
                    kkt[(n + i, dim)] = 1.;
                    kkt[(dim, n + i)] = 1.;
                    b[n + i] -= lambda_seas * s;
                }
                b[dim] = -logs.iter().sum::<f64>();
                kkt.lu().solve(&b)
            }
            .ok_or(InflationSplineLpiError::SolverFailed(
                "singular spline system",
            ))?;
            if !solution.iter().all(|v| v.is_finite()) {
                return Err(InflationSplineLpiError::SolverFailed(
                    "non-finite spline solution",
                ));
            }
            for (y, delta) in y_sol.iter_mut().zip(solution.iter()) {
                *y += delta;
            }
            for (s, delta) in logs.iter_mut().zip(solution.iter().skip(n)) {
                *s += delta;
            }
            if solution.len() > n {
                let mean = logs.iter().sum::<f64>() / 12.;
                for x in &mut logs {
                    *x -= mean;
                }
            }
        }

        let knot_cpis: Vec<f64> = y_sol
            .iter()
            .enumerate()
            .map(|(i, &y)| {
                if y == y0[i] {
                    template.knot_cpis[i]
                } else {
                    y.exp()
                }
            })
            .collect();
        let seasonality: Vec<f64> = logs.iter().map(|x| x.exp()).collect();
        if knot_cpis.iter().any(|x| !x.is_finite() || *x <= 0.0)
            || seasonality.iter().any(|x| !x.is_finite() || *x <= 0.0)
        {
            return Err(InflationSplineLpiError::SolverFailed(
                "non-finite calibrated curve",
            ));
        }
        let residuals = quotes
            .iter()
            .map(|q| {
                let model_cpi = eval_log_hermite_cpi(&template.knot_times, &knot_cpis, q.time);
                log_ratio(q.cpi, model_cpi) - logs[q.month % 12]
            })
            .collect::<Vec<_>>();
        if residuals.iter().any(|r| !r.is_finite()) {
            return Err(InflationSplineLpiError::SolverFailed(
                "non-finite CPI residual",
            ));
        }
        Ok(CalibratedSplineInflationCurve {
            knot_times: template.knot_times.clone(),
            knot_cpis,
            seasonality,
            residuals,
            quote_jacobian: jac,
            quote_hessian: h,
            sim_lag_months: template.sim_lag_months,
            obs_lag_months: template.obs_lag_months,
        })
    })
}

fn validate_template<T: Real>(
    t: &CpiSplineSeasonalityTemplate<T>,
) -> Result<(), InflationSplineLpiError> {
    if t.knot_times.len() < 2 || t.knot_times.len() != t.knot_cpis.len() {
        return Err(InflationSplineLpiError::InvalidTemplate(
            "at least two matching knots required",
        ));
    }
    if t.knot_times.iter().any(|x| !x.all_lanes_finite())
        || t.knot_cpis
            .iter()
            .any(|x| !x.all_lanes_finite() || x.val() <= 0.0)
        || !t.seasonality_regularization.all_lanes_finite()
        || t.seasonality_regularization.val() < 0.
    {
        return Err(InflationSplineLpiError::InvalidTemplate(
            "invalid knot or seasonality regularization",
        ));
    }
    if t.knot_times.windows(2).any(|w| w[1] <= w[0]) {
        return Err(InflationSplineLpiError::InvalidTemplate(
            "knot times must increase",
        ));
    }
    if !t.seasonality.is_empty() && t.seasonality.len() != 12 {
        return Err(InflationSplineLpiError::InvalidTemplate(
            "seasonality must have twelve months",
        ));
    }
    if t.seasonality
        .iter()
        .any(|x| !x.all_lanes_finite() || x.val() <= 0.0)
    {
        return Err(InflationSplineLpiError::RankDeficientSeasonality);
    }
    Ok(())
}

// Keep the nearest level as an exact anchor. Both the design matrix and
// the active interpolator apply the same three log differences to it.
struct HermiteBasis<T> {
    anchor: usize,
    differences: [(usize, usize, T); 3],
}

fn hermite_basis<T: Real>(times: &[T], t: T) -> HermiteBasis<T> {
    let last = times.len() - 1;
    let i = times
        .partition_point(|x| x.val() < t.val())
        .saturating_sub(1)
        .min(last - 1);
    let j = i + 1;
    let h = times[j] - times[i];
    let left = t.val() - times[i].val() <= times[j].val() - t.val();
    let (anchor, other) = if left { (i, j) } else { (j, i) };
    let delta = t - times[anchor];
    if t.val() < times[0].val()
        || t.val() > times[last].val()
        || (delta.val() == 0. && !delta.has_nonzero_derivative_lanes())
    {
        return HermiteBasis {
            anchor,
            differences: [(anchor, anchor, T::zero()); 3],
        };
    }
    let near = if left { delta / h } else { -delta / h };
    let far = T::one() - near;
    let (u, v) = if left { (near, far) } else { (far, near) };
    let a = i.saturating_sub(1);
    let b = (j + 1).min(last);
    let width_ratio = |lo: usize, hi: usize| {
        if lo == i && hi == j {
            T::one()
        } else {
            h / (times[hi] - times[lo])
        }
    };
    HermiteBasis {
        anchor,
        differences: [
            (other, anchor, near * near * (T::one() + far * 2.)),
            (j, a, u * v * v * width_ratio(a, j)),
            (b, i, -u * u * v * width_ratio(i, b)),
        ],
    }
}

fn eval_log_hermite_cpi<T: Real>(times: &[T], cpis: &[T], t: T) -> T {
    let n = times.len().min(cpis.len());
    if n == 0 {
        return T::one();
    }
    if n == 1 {
        return cpis[0];
    }
    let basis = hermite_basis(&times[..n], t);
    let anchor = cpis[basis.anchor];
    let mut growth = T::zero();
    for (hi, lo, w) in basis.differences {
        if hi != lo {
            growth += w * log_ratio(cpis[hi], cpis[lo]);
        }
    }
    if growth.val().abs() < 700. {
        anchor * growth.exp()
    } else {
        (anchor.ln() + growth).exp()
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SabrJyInflationSmileParams<T: Real = f64> {
    pub alpha: T,
    pub beta: T,
    pub rho: T,
    pub nu: T,
    pub displacement: T,
}

impl<T: Real> Default for SabrJyInflationSmileParams<T> {
    fn default() -> Self {
        Self {
            alpha: T::from_f64(0.01),
            beta: T::from_f64(0.5),
            rho: T::zero(),
            nu: T::from_f64(0.3),
            displacement: T::zero(),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct CompoundedLpiSwapSpec<T: Real = f64> {
    pub payment_times: Vec<T>,
    pub notional: T,
    pub fixed_rate: T,
    pub floor: T,
    pub cap: T,
    pub discount_factors: Vec<T>,
    pub start_month: usize,
}

impl<T: Real> Default for CompoundedLpiSwapSpec<T> {
    fn default() -> Self {
        Self {
            payment_times: Vec::new(),
            notional: T::one(),
            fixed_rate: T::zero(),
            floor: T::zero(),
            cap: T::from_f64(1.0),
            discount_factors: Vec::new(),
            start_month: 0,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct CompoundedLpiSwapReport<T: Real = f64> {
    pub npv: T,
    pub par_rate: T,
    pub coupon_rates: Vec<T>,
    pub terminal_index: T,
    pub discount_adjusted_coupons: Vec<T>,
    pub d_npv_d_alpha: T,
    pub d2_npv_d_alpha2: T,
}

fn valid_times<T: Real>(times: &[T], allow_today: bool) -> bool {
    !times.is_empty()
        && times.iter().all(Real::all_lanes_finite)
        && (times[0].val() > 0. || (allow_today && times[0].val() == 0.))
        && times.windows(2).all(|p| p[0].val() < p[1].val())
}

/// Period growth is collared, adjusted by the bounded alpha/rho convexity
/// proxy, then collared again. Cash coupons use the period's accrual time.
/// Missing discount factors are one. A zero annuity reports a zero par rate.
pub fn try_price_compounded_lpi_swap_jy_sabr<T: Real>(
    curve: &CpiSplineSeasonalityTemplate<T>,
    jy_sabr: &SabrJyInflationSmileParams<T>,
    spec: &CompoundedLpiSwapSpec<T>,
) -> Result<CompoundedLpiSwapReport<T>, InflationSplineLpiError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        validate_template(curve)?;
        if !valid_times(&spec.payment_times, false)
            || !spec.notional.all_lanes_finite()
            || spec.notional.val() < 0.0
            || !spec.floor.all_lanes_finite()
            || !spec.cap.all_lanes_finite()
            || spec.floor > spec.cap
        {
            return Err(InflationSplineLpiError::InvalidTemplate(
                "invalid LPI schedule",
            ));
        }
        if !spec.fixed_rate.all_lanes_finite()
            || spec
                .discount_factors
                .iter()
                .any(|x| !x.all_lanes_finite() || x.val() < 0.0)
            || !jy_sabr.alpha.all_lanes_finite()
            || !jy_sabr.beta.all_lanes_finite()
            || !jy_sabr.rho.all_lanes_finite()
            || !jy_sabr.nu.all_lanes_finite()
            || !jy_sabr.displacement.all_lanes_finite()
            || jy_sabr.alpha.val() < 0.0
            || jy_sabr.beta.val() < 0.0
            || jy_sabr.beta.val() > 1.0
            || jy_sabr.nu.val() < 0.0
            || jy_sabr.rho.val().abs() >= 1.0
        {
            return Err(InflationSplineLpiError::InvalidTemplate(
                "invalid SABR/discount inputs",
            ));
        }
        let mut previous_time = T::zero();
        let mut previous_month = spec.start_month % 12;
        let mut previous = curve.cpi_at(previous_time);
        let mut terminal = previous * curve.seasonality_factor(previous_month);
        let mut floating = T::zero();
        let mut npv = T::zero();
        let mut d_npv_d_alpha = T::zero();
        let mut d2_npv_d_alpha2 = T::zero();
        let mut annuity = T::zero();
        let mut coupons = Vec::with_capacity(spec.payment_times.len());
        let mut discounted = Vec::with_capacity(spec.payment_times.len());
        let two = T::from_f64(2.0);
        for (i, &t) in spec.payment_times.iter().enumerate() {
            let months = if t.val().fract() == 0. {
                0
            } else {
                ((t.val() * 12.).round() as u64 % 12) as usize
            };
            let target_month = (spec.start_month % 12 + months) % 12;
            let cpi = curve.cpi_at(t);
            let (current, base) = if target_month == previous_month {
                (cpi, previous)
            } else {
                (
                    cpi * curve.seasonality_factor(target_month),
                    previous * curve.seasonality_factor(previous_month),
                )
            };
            if !current.all_lanes_finite()
                || !base.all_lanes_finite()
                || current.val() <= 0.
                || base.val() <= 0.
            {
                return Err(InflationSplineLpiError::SolverFailed(
                    "invalid projected CPI",
                ));
            }
            let raw = ((current - base) / base)
                .max_val(spec.floor)
                .min_val(spec.cap);
            let dt = t - previous_time;
            // A first-order SABR/JY convexity correction, with a bounded exponent
            // to keep stressed long-dated quotes finite.
            let c_alpha = dt * (T::one() - jy_sabr.rho * jy_sabr.rho) * T::from_f64(0.5);
            let raw_conv = jy_sabr.alpha * jy_sabr.alpha * c_alpha;
            let conv_clamped = raw_conv.val() >= 2.0;
            let conv = raw_conv.min_val(two);
            let unclamped_coupon = (raw + 1.).mul_add(conv.exp_m1(), raw);
            let coupon = unclamped_coupon.max_val(spec.floor).min_val(spec.cap);
            let df = spec.discount_factors.get(i).copied().unwrap_or_else(T::one);
            let weight = df * dt;
            let amount = spec.notional * weight;
            if !conv_clamped
                && unclamped_coupon.val() > spec.floor.val()
                && unclamped_coupon.val() < spec.cap.val()
            {
                let gross = unclamped_coupon + 1.;
                let two_c = two * c_alpha;
                let d1 = gross * (two_c * jy_sabr.alpha);
                let d2 = gross * two_c * (T::one() + two_c * jy_sabr.alpha * jy_sabr.alpha);
                d_npv_d_alpha += amount * d1;
                d2_npv_d_alpha2 += amount * d2;
            }
            npv += amount * (coupon - spec.fixed_rate);
            annuity += weight;
            floating += weight * coupon;
            terminal *= T::one() + coupon;
            coupons.push(coupon);
            discounted.push(amount * coupon);
            previous_time = t;
            previous_month = target_month;
            previous = cpi;
        }
        let par = if annuity.val() > 0. && spec.notional.val() > 0. {
            floating / annuity
        } else {
            T::zero()
        };
        if ![npv, par, terminal, d_npv_d_alpha, d2_npv_d_alpha2]
            .iter()
            .all(|x| x.all_lanes_finite())
            || coupons.iter().any(|x| !x.all_lanes_finite())
            || discounted.iter().any(|x| !x.all_lanes_finite())
        {
            return Err(InflationSplineLpiError::SolverFailed(
                "non-finite LPI valuation",
            ));
        }
        Ok(CompoundedLpiSwapReport {
            npv,
            par_rate: par,
            coupon_rates: coupons,
            terminal_index: terminal,
            discount_adjusted_coupons: discounted,
            d_npv_d_alpha,
            d2_npv_d_alpha2,
        })
    })
}

#[derive(Clone, Debug, PartialEq)]
pub struct BermudanInflationSwaptionSpec<T: Real = f64> {
    /// Strictly increasing year fractions from valuation. Today is permitted.
    pub exercise_times: Vec<T>,
    /// Strictly increasing positive year fractions through the terminal index date.
    pub payment_times: Vec<T>,
    /// Gross CPI ratio, e.g. 1.02 for 2% cumulative growth.
    pub strike: T,
    pub notional: T,
    pub payer: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct BermudanInflationSwaptionReport<T: Real = f64> {
    /// Maximum undiscounted exercise-date option value.
    pub npv: T,
    /// Earliest maximizing date, or `None` if every exercise value is zero.
    pub exercise_time: Option<T>,
    /// One European value per exercise date, in input order and notional units.
    pub exercise_values: Vec<T>,
    /// CPI level on the final payment date, with the month-zero seasonal factor.
    pub terminal_index: T,
}

/// Best of the undiscounted European values on the exercise-date CPI
/// ratios. The payer receives a Black call on `CPI(t) / CPI(0)`, the receiver
/// a put. Both levels use the same seasonal factor, which cancels. Only
/// `sigma_cpi` enters from the JY parameters. For joint exercise decisions
/// and discounted cash flows use the SV-JY ADI or LSMC engine.
pub fn try_price_bermudan_inflation_swaption_jy<T: Real>(
    curve: &CpiSplineSeasonalityTemplate<T>,
    jy: &JarrowYildirimParams<T>,
    spec: &BermudanInflationSwaptionSpec<T>,
) -> Result<BermudanInflationSwaptionReport<T>, InflationSplineLpiError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        validate_template(curve)?;
        if !valid_times(&spec.exercise_times, true)
            || !valid_times(&spec.payment_times, false)
            || spec.exercise_times.last() > spec.payment_times.last()
            || spec.notional.val() < 0.
            || spec.strike.val() < 0.0
            || !spec.strike.all_lanes_finite()
            || !spec.notional.all_lanes_finite()
            || !jy.sigma_cpi.all_lanes_finite()
            || jy.sigma_cpi.val() < 0.0
        {
            return Err(InflationSplineLpiError::InvalidTemplate(
                "invalid Bermudan inputs",
            ));
        }
        let mut values = Vec::with_capacity(spec.exercise_times.len());
        let base = curve.cpi_at(T::zero());
        for &t in &spec.exercise_times {
            let cpi = curve.cpi_at(t);
            let idx = cpi / base;
            if !idx.all_lanes_finite() || idx.val() <= 0. {
                return Err(InflationSplineLpiError::SolverFailed(
                    "invalid projected CPI ratio",
                ));
            }
            let d = if idx.val() != spec.strike.val()
                && (idx.val() - spec.strike.val()).abs() < 0.5 * idx.val()
            {
                (-spec.strike).mul_add(base, cpi) / base
            } else {
                idx - spec.strike
            };
            values.push(ql_vol::black76_price_with_difference(
                idx,
                spec.strike,
                d,
                jy.sigma_cpi,
                t,
                spec.notional,
                spec.payer,
            ));
        }
        let mut best = T::zero();
        let mut best_time = None;
        for (i, &v) in values.iter().enumerate() {
            if v > best {
                best = v;
                best_time = Some(spec.exercise_times[i]);
            }
        }
        let terminal = curve.forward_cpi(*spec.payment_times.last().unwrap(), 0);
        if !best.all_lanes_finite()
            || !terminal.all_lanes_finite()
            || values.iter().any(|x| !x.all_lanes_finite())
        {
            return Err(InflationSplineLpiError::SolverFailed(
                "non-finite Bermudan inflation valuation",
            ));
        }
        Ok(BermudanInflationSwaptionReport {
            npv: best,
            exercise_time: best_time,
            exercise_values: values,
            terminal_index: terminal,
        })
    })
}

pub type GlobalCpiSplineTemplate<T = f64> = CpiSplineSeasonalityTemplate<T>;
pub type GlobalCpiSplineCurve = CalibratedSplineInflationCurve;
pub type CompoundedLpiReport<T = f64> = CompoundedLpiSwapReport<T>;

pub fn try_solve_global_cpi_spline(
    template: &CpiSplineSeasonalityTemplate<f64>,
    quotes: &[InflationCalibrationQuote<f64>],
) -> Result<CalibratedSplineInflationCurve, InflationSplineLpiError> {
    try_solve_global_cpi_spline_curve(template, quotes)
}

pub fn try_price_compounded_lpi_swap<T: Real>(
    curve: &CpiSplineSeasonalityTemplate<T>,
    jy_sabr: &SabrJyInflationSmileParams<T>,
    spec: &CompoundedLpiSwapSpec<T>,
) -> Result<CompoundedLpiSwapReport<T>, InflationSplineLpiError> {
    try_price_compounded_lpi_swap_jy_sabr(curve, jy_sabr, spec)
}
