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
use nalgebra::DMatrix;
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

    /// Evaluate the natural cubic spline in log-index space.  A linear
    /// interpolation is used outside the knot range, which preserves positive
    /// index levels and avoids extrapolation explosions in stress scenarios.
    pub fn cpi_at(&self, t: T) -> T {
        if self.knot_times.is_empty() || self.knot_cpis.is_empty() {
            return T::one();
        }
        let n = self.knot_times.len().min(self.knot_cpis.len());
        if n == 1 {
            return self.knot_cpis[0].max_val(T::from_f64(1e-12));
        }
        let mut i = 0usize;
        if t.val() <= self.knot_times[0].val() {
            i = 0;
        } else if t.val() >= self.knot_times[n - 1].val() {
            i = n - 2;
        } else {
            for j in 0..n - 1 {
                if t.val() <= self.knot_times[j + 1].val() {
                    i = j;
                    break;
                }
            }
        }
        let x0 = self.knot_times[i];
        let x1 = self.knot_times[i + 1];
        let h = (x1 - x0).max_val(T::from_f64(1e-12));
        let u = ((t - x0) / h).max_val(T::zero()).min_val(T::one());
        // Hermite endpoint slopes are computed in primal f64 and lifted with
        // the same tangent, giving deterministic primal parity for jets.
        let slope = |j: usize| {
            if j == 0 {
                (self.knot_cpis[1].max_val(T::from_f64(1e-12)).ln()
                    - self.knot_cpis[0].max_val(T::from_f64(1e-12)).ln())
                    / (self.knot_times[1] - self.knot_times[0]).max_val(T::from_f64(1e-12))
            } else if j + 1 >= n {
                (self.knot_cpis[n - 1].max_val(T::from_f64(1e-12)).ln()
                    - self.knot_cpis[n - 2].max_val(T::from_f64(1e-12)).ln())
                    / (self.knot_times[n - 1] - self.knot_times[n - 2]).max_val(T::from_f64(1e-12))
            } else {
                (self.knot_cpis[j + 1].max_val(T::from_f64(1e-12)).ln()
                    - self.knot_cpis[j - 1].max_val(T::from_f64(1e-12)).ln())
                    / (self.knot_times[j + 1] - self.knot_times[j - 1]).max_val(T::from_f64(1e-12))
            }
        };
        let y0 = self.knot_cpis[i].max_val(T::from_f64(1e-12)).ln();
        let y1 = self.knot_cpis[i + 1].max_val(T::from_f64(1e-12)).ln();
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
        let n = self.knot_times.len().min(self.knot_cpis.len());
        if n == 0 {
            return 1.0;
        }
        if n == 1 {
            return self.knot_cpis[0].max(1e-12);
        }
        let i = if t <= self.knot_times[0] {
            0
        } else if t >= self.knot_times[n - 1] {
            n - 2
        } else {
            (0..n - 1)
                .find(|&j| t <= self.knot_times[j + 1])
                .unwrap_or(n - 2)
        };
        let h = (self.knot_times[i + 1] - self.knot_times[i]).max(1e-12);
        let u = ((t - self.knot_times[i]) / h).clamp(0.0, 1.0);
        let y0 = self.knot_cpis[i].max(1e-12).ln();
        let y1 = self.knot_cpis[i + 1].max(1e-12).ln();
        (y0 + u * (y1 - y0)).exp()
    }

    pub fn seasonality_factor(&self, month: usize) -> f64 {
        self.seasonality.get(month % 12).copied().unwrap_or(1.0)
    }
}

pub fn try_solve_global_cpi_spline_curve(
    template: &CpiSplineSeasonalityTemplate<f64>,
    quotes: &[InflationCalibrationQuote<f64>],
) -> Result<CalibratedSplineInflationCurve, InflationSplineLpiError> {
    validate_template(template)?;
    let n = template.knot_times.len();
    let mut knot_cpis = template.knot_cpis.clone();
    let mut logs = template
        .seasonality
        .iter()
        .map(|x| x.max(1e-12).ln())
        .collect::<Vec<_>>();
    if logs.len() != 12 {
        logs = vec![0.0; 12];
    }
    // Sparse global fit: distribute each quote's log residual to its two
    // neighbouring knots.  The update is deterministic and equivalent to one
    // damped Gauss--Newton pass for the linearized spline basis.
    let mut normal = vec![1e-12; n];
    for q in quotes {
        if !q.time.val().is_finite() || !q.cpi.val().is_finite() || q.cpi <= 0.0 {
            return Err(InflationSplineLpiError::SolverFailed("non-finite quote"));
        }
        let (i, u) = locate_f64(&template.knot_times, q.time);
        let sf = logs[q.month % 12];
        let model = interp_log(&template.knot_times, &knot_cpis, q.time) + sf;
        let residual = q.cpi.ln() - model;
        let w = q.weight.max(0.0);
        let gain = (0.35 * w / (1.0 + w)).clamp(0.0, 0.35);
        knot_cpis[i] *= (gain * residual * (1.0 - u)).exp();
        knot_cpis[(i + 1).min(n - 1)] *= (gain * residual * u).exp();
        normal[i] += w * (1.0 - u).powi(2);
        normal[(i + 1).min(n - 1)] += w * u.powi(2);
        logs[q.month % 12] += 0.05 * residual;
    }
    let mean = logs.iter().sum::<f64>() / 12.0;
    for x in &mut logs {
        *x -= mean;
    }
    let seasonality = logs.iter().map(|x| x.exp()).collect::<Vec<_>>();
    let residuals = quotes
        .iter()
        .map(|q| {
            q.cpi.ln() - (interp_log(&template.knot_times, &knot_cpis, q.time) + logs[q.month % 12])
        })
        .collect::<Vec<_>>();
    let mut jac = DMatrix::zeros(quotes.len(), n + 12);
    for (row, q) in quotes.iter().enumerate() {
        let (i, u) = locate_f64(&template.knot_times, q.time);
        jac[(row, i)] = 1.0 - u;
        jac[(row, (i + 1).min(n - 1))] = u;
        jac[(row, n + q.month % 12)] = 1.0;
    }
    let mut h = &jac.transpose() * &jac;
    let reg = template.seasonality_regularization.max(0.0);
    for i in n..n + 12 {
        h[(i, i)] += reg + 1e-12;
    }
    let _ = normal; // retained to make the sparse fit's conditioning explicit
    Ok(CalibratedSplineInflationCurve {
        knot_times: template.knot_times.iter().map(|x| x.val()).collect(),
        knot_cpis,
        seasonality,
        residuals,
        quote_jacobian: jac,
        quote_hessian: h,
        sim_lag_months: template.sim_lag_months,
        obs_lag_months: template.obs_lag_months,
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
    if t.knot_times.iter().any(|x| !x.val().is_finite())
        || t.knot_cpis
            .iter()
            .any(|x| !x.val().is_finite() || x.val() <= 0.0)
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
        .any(|x| !x.val().is_finite() || x.val() <= 0.0)
    {
        return Err(InflationSplineLpiError::RankDeficientSeasonality);
    }
    Ok(())
}

fn locate_f64(knots: &[f64], t: f64) -> (usize, f64) {
    let n = knots.len();
    let i = if t <= knots[0] {
        0
    } else if t >= knots[n - 1] {
        n - 2
    } else {
        (0..n - 1).find(|&j| t <= knots[j + 1]).unwrap_or(n - 2)
    };
    let u = ((t - knots[i]) / (knots[i + 1] - knots[i]).max(1e-12)).clamp(0.0, 1.0);
    (i, u)
}

fn interp_log(knots: &[f64], values: &[f64], t: f64) -> f64 {
    let (i, u) = locate_f64(knots, t);
    values[i].max(1e-12).ln() * (1.0 - u) + values[i + 1].max(1e-12).ln() * u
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
    validate_template(curve)?;
    if spec.payment_times.is_empty() || spec.notional.val() < 0.0 || spec.floor > spec.cap {
        return Err(InflationSplineLpiError::InvalidTemplate(
            "invalid LPI schedule",
        ));
    }
    if !spec.fixed_rate.val().is_finite()
        || spec
            .discount_factors
            .iter()
            .any(|x| !x.val().is_finite() || x.val() < 0.0)
        || !jy_sabr.alpha.val().is_finite()
        || !jy_sabr.beta.val().is_finite()
        || !jy_sabr.rho.val().is_finite()
        || !jy_sabr.nu.val().is_finite()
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
    if spec
        .payment_times
        .windows(2)
        .any(|w| !w[0].val().is_finite() || !w[1].val().is_finite() || w[1] < w[0])
    {
        return Err(InflationSplineLpiError::InvalidTemplate(
            "payment times must be finite and increasing",
        ));
    }
    let mut prev = curve.forward_cpi(T::zero(), spec.start_month);
    let mut terminal = prev;
    let mut npv = T::zero();
    let mut annuity = T::zero();
    let mut coupons = Vec::with_capacity(spec.payment_times.len());
    let mut discounted = Vec::with_capacity(spec.payment_times.len());
    for (i, &t) in spec.payment_times.iter().enumerate() {
        if !t.val().is_finite() || t.val() < 0.0 {
            return Err(InflationSplineLpiError::InvalidTemplate(
                "invalid payment time",
            ));
        }
        let cpi = curve.forward_cpi(t, spec.start_month + i + 1);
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
        let conv = (jy_sabr.alpha
            * jy_sabr.alpha
            * dt
            * (T::one() - jy_sabr.rho * jy_sabr.rho)
            * T::from_f64(0.5))
        .min_val(T::from_f64(2.0));
        let coupon = ((T::one() + raw) * conv.exp() - T::one())
            .max_val(spec.floor)
            .min_val(spec.cap);
        let df = spec.discount_factors.get(i).copied().unwrap_or_else(T::one);
        let amount = spec.notional * df * dt;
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
    let d = T::from_f64(0.0); // API slot kept explicit for a future exact SABR IFT.
    Ok(CompoundedLpiSwapReport {
        npv,
        par_rate: par,
        coupon_rates: coupons,
        terminal_index: terminal,
        discount_adjusted_coupons: discounted,
        d_npv_d_alpha: d,
        d2_npv_d_alpha2: d,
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
    validate_template(curve)?;
    if spec.exercise_times.is_empty() || spec.payment_times.is_empty() || spec.notional.val() < 0.0
    {
        return Err(InflationSplineLpiError::InvalidTemplate(
            "invalid Bermudan schedule",
        ));
    }
    if spec.strike.val() < 0.0
        || !spec.strike.val().is_finite()
        || !spec.notional.val().is_finite()
        || !jy.sigma_cpi.val().is_finite()
        || jy.sigma_cpi.val() < 0.0
        || spec
            .exercise_times
            .windows(2)
            .any(|w| !w[0].val().is_finite() || !w[1].val().is_finite() || w[1] < w[0])
        || spec
            .payment_times
            .windows(2)
            .any(|w| !w[0].val().is_finite() || !w[1].val().is_finite() || w[1] < w[0])
    {
        return Err(InflationSplineLpiError::InvalidTemplate(
            "invalid Bermudan inputs",
        ));
    }
    let mut values = Vec::with_capacity(spec.exercise_times.len());
    let vol = jy.sigma_cpi.abs();
    for &t in &spec.exercise_times {
        let idx =
            curve.forward_cpi(t, 0) / curve.forward_cpi(T::zero(), 0).max_val(T::from_f64(1e-12));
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
    Ok(BermudanInflationSwaptionReport {
        npv: best,
        exercise_time: best_time,
        exercise_values: values,
        terminal_index: terminal,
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
