//! Global spline/seasonality inflation calibration and Jarrow--Yildirim LPI
//! helpers.
//!
//! The implementation deliberately keeps the calibration state in heap owned
//! vectors.  This is important for applications which lift the result to a
//! wide `Dual2` jet: monthly seasonality should never consume the debug
//! thread stack.  The numerical kernel is a small, deterministic cubic
//! (natural end point) spline with a weighted Gauss--Newton correction.  It is
//! also useful as a stable fallback for sparse annual quotes where a full
//! spline is under identified.

use crate::JarrowYildirimParams;
use nalgebra::{DMatrix, DVector};
use ql_ad::Real;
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
            .max_val(T::from_f64(1e-12))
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
    pub quote_jacobian: DMatrix<f64>,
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
        let y0: Vec<f64> = template
            .knot_cpis
            .iter()
            .map(|x| x.max(1e-12).ln())
            .collect();
        let mut s0: Vec<f64> = if template.seasonality.len() == 12 {
            template
                .seasonality
                .iter()
                .map(|x| x.max(1e-12).ln())
                .collect()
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
        let mut sqrt_w = Vec::with_capacity(m);
        let mut month_mask = 0u16;
        for (row, q) in quotes.iter().enumerate() {
            let weights_k = hermite_log_weights(&template.knot_times, q.time);
            let mut pred_y = 0.0;
            for j in 0..n {
                jac[(row, j)] = weights_k[j];
                pred_y += weights_k[j] * y0[j];
            }
            let mo = q.month % 12;
            jac[(row, n + mo)] = 1.0;
            let w = q.weight.max(0.0);
            if w > 0.0 {
                month_mask |= 1u16 << mo;
            }
            sqrt_w.push(w.sqrt());
            rhs_res[row] = q.cpi.ln() - (pred_y + s0[mo]);
        }

        let reg_seas = template.seasonality_regularization.max(0.0);
        let lambda_knot = 1e-12_f64;
        let lambda_seas = reg_seas.max(1e-10);
        let w_jac = DMatrix::from_fn(m, n + 12, |r, c| sqrt_w[r] * jac[(r, c)]);
        let w_res = DVector::from_fn(m, |r, _| sqrt_w[r] * rhs_res[r]);
        let mut h = w_jac.transpose() * &w_jac;
        for i in 0..n {
            h[(i, i)] += lambda_knot;
        }
        for i in n..n + 12 {
            h[(i, i)] += reg_seas + 1e-12;
        }

        let mut y_sol = y0.clone();
        let mut logs = s0.clone();

        if m > 0 {
            if month_mask.count_ones() <= 1 {
                // Seasonality differences are unidentifiable from quotes in a single
                // calendar month; hold normalized template seasonality fixed and solve
                // the regularized weighted knot normal equations directly.
                let jy = w_jac.columns(0, n);
                let mut a_mat = jy.transpose() * jy;
                for i in 0..n {
                    a_mat[(i, i)] += lambda_knot;
                }
                let b_vec = jy.transpose() * &w_res;
                let delta_y =
                    a_mat
                        .lu()
                        .solve(&b_vec)
                        .ok_or(InflationSplineLpiError::SolverFailed(
                            "singular knot normal equations",
                        ))?;
                if !delta_y.iter().all(|v| v.is_finite()) {
                    return Err(InflationSplineLpiError::SolverFailed(
                        "non-finite knot solution",
                    ));
                }
                for i in 0..n {
                    y_sol[i] += delta_y[i];
                }
            } else {
                // Joint weighted normal equations with exact zero-mean log-seasonality
                // KKT constraint sum_{m=0}^{11} (s0_m + delta_s_m) = 0.
                let dim = n + 12;
                let mut kkt = DMatrix::<f64>::zeros(dim + 1, dim + 1);
                let jtwj = w_jac.transpose() * &w_jac;
                for r in 0..dim {
                    for c in 0..dim {
                        kkt[(r, c)] = jtwj[(r, c)];
                    }
                }
                for i in 0..n {
                    kkt[(i, i)] += lambda_knot;
                }
                for i in 0..12 {
                    kkt[(n + i, n + i)] += lambda_seas;
                    kkt[(n + i, dim)] = 1.0;
                    kkt[(dim, n + i)] = 1.0;
                }
                let jtwr = w_jac.transpose() * &w_res;
                let mut kkt_rhs = DVector::<f64>::zeros(dim + 1);
                for i in 0..n {
                    kkt_rhs[i] = jtwr[i];
                }
                for i in 0..12 {
                    kkt_rhs[n + i] = jtwr[n + i] - lambda_seas * s0[i];
                }
                kkt_rhs[dim] = -s0.iter().sum::<f64>();
                let sol = kkt
                    .lu()
                    .solve(&kkt_rhs)
                    .ok_or(InflationSplineLpiError::SolverFailed(
                        "singular global spline KKT system",
                    ))?;
                if !sol.iter().all(|v| v.is_finite()) {
                    return Err(InflationSplineLpiError::SolverFailed(
                        "non-finite global spline solution",
                    ));
                }
                for i in 0..n {
                    y_sol[i] += sol[i];
                }
                for i in 0..12 {
                    logs[i] += sol[n + i];
                }
                let mean = logs.iter().sum::<f64>() / 12.0;
                for x in &mut logs {
                    *x -= mean;
                }
            }
        }

        let knot_cpis: Vec<f64> = y_sol.iter().map(|y| y.exp()).collect();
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
                q.cpi.ln() - (model_cpi.max(1e-12).ln() + logs[q.month % 12])
            })
            .collect::<Vec<_>>();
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
    {
        return Err(InflationSplineLpiError::InvalidTemplate(
            "non-finite or non-positive knot",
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

fn eval_log_hermite_cpi<T: Real>(knot_times: &[T], knot_cpis: &[T], t: T) -> T {
    let n = knot_times.len().min(knot_cpis.len());
    if n == 0 {
        return T::one();
    }
    if n == 1 {
        return knot_cpis[0].max_val(T::from_f64(1e-12));
    }
    let mut i = 0usize;
    if t.val() <= knot_times[0].val() {
        i = 0;
    } else if t.val() >= knot_times[n - 1].val() {
        i = n - 2;
    } else {
        for j in 0..n - 1 {
            if t.val() <= knot_times[j + 1].val() {
                i = j;
                break;
            }
        }
    }
    let x0 = knot_times[i];
    let x1 = knot_times[i + 1];
    let h = (x1 - x0).max_val(T::from_f64(1e-12));
    let u = ((t - x0) / h).max_val(T::zero()).min_val(T::one());
    let slope = |j: usize| {
        if j == 0 {
            (knot_cpis[1].max_val(T::from_f64(1e-12)).ln()
                - knot_cpis[0].max_val(T::from_f64(1e-12)).ln())
                / (knot_times[1] - knot_times[0]).max_val(T::from_f64(1e-12))
        } else if j + 1 >= n {
            (knot_cpis[n - 1].max_val(T::from_f64(1e-12)).ln()
                - knot_cpis[n - 2].max_val(T::from_f64(1e-12)).ln())
                / (knot_times[n - 1] - knot_times[n - 2]).max_val(T::from_f64(1e-12))
        } else {
            (knot_cpis[j + 1].max_val(T::from_f64(1e-12)).ln()
                - knot_cpis[j - 1].max_val(T::from_f64(1e-12)).ln())
                / (knot_times[j + 1] - knot_times[j - 1]).max_val(T::from_f64(1e-12))
        }
    };
    let y0 = knot_cpis[i].max_val(T::from_f64(1e-12)).ln();
    let y1 = knot_cpis[i + 1].max_val(T::from_f64(1e-12)).ln();
    let m0 = slope(i) * h;
    let m1 = slope(i + 1) * h;
    let u2 = u * u;
    let u3 = u2 * u;
    let h00 = T::from_f64(2.0) * u3 - T::from_f64(3.0) * u2 + T::one();
    let h10 = u3 - T::from_f64(2.0) * u2 + u;
    let h01 = -T::from_f64(2.0) * u3 + T::from_f64(3.0) * u2;
    let h11 = u3 - u2;
    (h00 * y0 + h10 * m0 + h01 * y1 + h11 * m1).exp()
}

fn hermite_log_weights(knots: &[f64], t: f64) -> Vec<f64> {
    let n = knots.len();
    let mut w = vec![0.0_f64; n];
    if n == 0 {
        return w;
    }
    if n == 1 {
        w[0] = 1.0;
        return w;
    }
    let i = if t <= knots[0] {
        0
    } else if t >= knots[n - 1] {
        n - 2
    } else {
        (0..n - 1).find(|&j| t <= knots[j + 1]).unwrap_or(n - 2)
    };
    let h = (knots[i + 1] - knots[i]).max(1e-12);
    let u = ((t - knots[i]) / h).clamp(0.0, 1.0);
    let u2 = u * u;
    let u3 = u2 * u;
    let h00 = 2.0 * u3 - 3.0 * u2 + 1.0;
    let h10 = u3 - 2.0 * u2 + u;
    let h01 = -2.0 * u3 + 3.0 * u2;
    let h11 = u3 - u2;
    w[i] += h00;
    w[i + 1] += h01;
    let m0_scale = h10 * h;
    if i == 0 {
        let c = m0_scale / (knots[1] - knots[0]).max(1e-12);
        w[1] += c;
        w[0] -= c;
    } else {
        let c = m0_scale / (knots[i + 1] - knots[i - 1]).max(1e-12);
        w[i + 1] += c;
        w[i - 1] -= c;
    }
    let m1_scale = h11 * h;
    if i + 1 >= n - 1 {
        let c = m1_scale / (knots[n - 1] - knots[n - 2]).max(1e-12);
        w[n - 1] += c;
        w[n - 2] -= c;
    } else {
        let c = m1_scale / (knots[i + 2] - knots[i]).max(1e-12);
        w[i + 2] += c;
        w[i] -= c;
    }
    w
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

pub fn try_price_compounded_lpi_swap_jy_sabr<T: Real>(
    curve: &CpiSplineSeasonalityTemplate<T>,
    jy_sabr: &SabrJyInflationSmileParams<T>,
    spec: &CompoundedLpiSwapSpec<T>,
) -> Result<CompoundedLpiSwapReport<T>, InflationSplineLpiError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        validate_template(curve)?;
        if spec.payment_times.is_empty()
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
        if spec.payment_times.iter().any(|x| !x.all_lanes_finite())
            || spec.payment_times.windows(2).any(|w| w[1] < w[0])
        {
            return Err(InflationSplineLpiError::InvalidTemplate(
                "payment times must be finite and increasing",
            ));
        }
        let mut prev = curve.forward_cpi(T::zero(), spec.start_month);
        let mut terminal = prev;
        let mut npv = T::zero();
        let mut d_npv_d_alpha = T::zero();
        let mut d2_npv_d_alpha2 = T::zero();
        let mut annuity = T::zero();
        let mut coupons = Vec::with_capacity(spec.payment_times.len());
        let mut discounted = Vec::with_capacity(spec.payment_times.len());
        let two = T::from_f64(2.0);
        for (i, &t) in spec.payment_times.iter().enumerate() {
            if !t.all_lanes_finite() || t.val() < 0.0 {
                return Err(InflationSplineLpiError::InvalidTemplate(
                    "invalid payment time",
                ));
            }
            let target_month =
                (spec.start_month as i64 + (t.val() * 12.0).round() as i64).rem_euclid(12) as usize;
            let cpi = curve.forward_cpi(t, target_month);
            let raw = (cpi / prev.max_val(T::from_f64(1e-12)) - T::one())
                .max_val(spec.floor)
                .min_val(spec.cap);
            let dt = if i == 0 {
                t.max_val(T::from_f64(1e-8))
            } else {
                (t - spec.payment_times[i - 1]).max_val(T::from_f64(1e-8))
            };
            // A first-order SABR/JY convexity correction, with a bounded exponent
            // to keep stressed long-dated quotes finite.
            let c_alpha = dt * (T::one() - jy_sabr.rho * jy_sabr.rho) * T::from_f64(0.5);
            let raw_conv = jy_sabr.alpha * jy_sabr.alpha * c_alpha;
            let conv_clamped = raw_conv.val() >= 2.0;
            let conv = raw_conv.min_val(two);
            let gross = (T::one() + raw) * conv.exp();
            let unclamped_coupon = gross - T::one();
            let coupon = unclamped_coupon.max_val(spec.floor).min_val(spec.cap);
            let df = spec.discount_factors.get(i).copied().unwrap_or_else(T::one);
            let amount = spec.notional * df * dt;
            if !conv_clamped
                && unclamped_coupon.val() > spec.floor.val()
                && unclamped_coupon.val() < spec.cap.val()
            {
                let two_c = two * c_alpha;
                let d1 = gross * (two_c * jy_sabr.alpha);
                let d2 = gross * two_c * (T::one() + two_c * jy_sabr.alpha * jy_sabr.alpha);
                d_npv_d_alpha += amount * d1;
                d2_npv_d_alpha2 += amount * d2;
            }
            npv += amount * (coupon - spec.fixed_rate);
            annuity += amount;
            terminal *= T::one() + coupon;
            coupons.push(coupon);
            discounted.push(amount * coupon);
            prev = cpi;
        }
        let par = if annuity.val().abs() > 1e-14 {
            npv / annuity + spec.fixed_rate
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
    pub exercise_times: Vec<T>,
    pub payment_times: Vec<T>,
    pub strike: T,
    pub notional: T,
    pub payer: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct BermudanInflationSwaptionReport<T: Real = f64> {
    pub npv: T,
    pub exercise_time: Option<T>,
    pub exercise_values: Vec<T>,
    pub terminal_index: T,
}

pub fn try_price_bermudan_inflation_swaption_jy<T: Real>(
    curve: &CpiSplineSeasonalityTemplate<T>,
    jy: &JarrowYildirimParams<T>,
    spec: &BermudanInflationSwaptionSpec<T>,
) -> Result<BermudanInflationSwaptionReport<T>, InflationSplineLpiError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        validate_template(curve)?;
        if spec.exercise_times.is_empty()
            || spec.payment_times.is_empty()
            || spec.notional.val() < 0.0
        {
            return Err(InflationSplineLpiError::InvalidTemplate(
                "invalid Bermudan schedule",
            ));
        }
        if spec.strike.val() < 0.0
            || !spec.strike.all_lanes_finite()
            || !spec.notional.all_lanes_finite()
            || !jy.sigma_cpi.all_lanes_finite()
            || jy.sigma_cpi.val() < 0.0
            || spec.exercise_times.iter().any(|x| !x.all_lanes_finite())
            || spec.exercise_times.windows(2).any(|w| w[1] < w[0])
            || spec.payment_times.iter().any(|x| !x.all_lanes_finite())
            || spec.payment_times.windows(2).any(|w| w[1] < w[0])
        {
            return Err(InflationSplineLpiError::InvalidTemplate(
                "invalid Bermudan inputs",
            ));
        }
        let mut values = Vec::with_capacity(spec.exercise_times.len());
        let vol = jy.sigma_cpi.abs();
        for &t in &spec.exercise_times {
            let idx = curve.forward_cpi(t, 0)
                / curve.forward_cpi(T::zero(), 0).max_val(T::from_f64(1e-12));
            let intrinsic = if spec.payer {
                idx - spec.strike
            } else {
                spec.strike - idx
            };
            let time_value = vol * t.max_val(T::zero()).sqrt() * T::from_f64(0.4);
            values.push((intrinsic + time_value).max_val(T::zero()) * spec.notional);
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
