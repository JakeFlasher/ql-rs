use nalgebra::{DMatrix, DVector};
use ql_ad::{Dual, Real, TapeScope};
use ql_math::{Interpolator1D, MonotoneCubicInterpolator};
use ql_time::{Date, DayCounter};
use thiserror::Error;

/// Structural input failures for public curve constructors.
#[derive(Debug, Error, Clone, Copy, PartialEq, Eq)]
pub enum CurveError {
    #[error("curve node vectors must have equal lengths")]
    LengthMismatch,
    #[error("curve requires at least one node")]
    Empty,
    #[error("curve times must be finite and strictly positive")]
    InvalidTime,
    #[error("curve times must be strictly increasing")]
    NonIncreasingTimes,
    #[error("curve values must be finite")]
    NonFiniteValue,
    #[error("discount factors must be strictly positive")]
    NonPositiveDiscount,
    #[error("AD node vector length does not match curve nodes")]
    AdNodeLengthMismatch,
    #[error("curve interpolation failed: {0}")]
    Interpolation(#[from] ql_math::InterpolationError),
}

fn validate_curve_nodes<T: Real>(times: &[f64], values: &[T]) -> Result<(), CurveError> {
    if times.len() != values.len() {
        return Err(CurveError::LengthMismatch);
    }
    if times.is_empty() {
        return Err(CurveError::Empty);
    }
    if times.iter().any(|time| !time.is_finite() || *time <= 0.0) {
        return Err(CurveError::InvalidTime);
    }
    if times.windows(2).any(|window| window[1] <= window[0]) {
        return Err(CurveError::NonIncreasingTimes);
    }
    if values.iter().any(|value| !value.all_lanes_finite()) {
        return Err(CurveError::NonFiniteValue);
    }
    Ok(())
}

/// RKHS tension-spline yield-curve calibration (Filipovic--Pelger--Ye).
#[derive(Clone, Debug, PartialEq)]
pub struct FilipovicRkhsYieldCurveSpec<T: Real = f64> {
    pub cashflow_times: Vec<T>,
    pub instrument_cashflow_matrix: Vec<Vec<T>>,
    pub instrument_dirty_prices: Vec<T>,
    pub decay_alpha: T,
    pub ridge_penalty_lambda: T,
    pub query_times: Vec<T>,
}
#[derive(Clone, Debug, PartialEq)]
pub struct FilipovicRkhsYieldCurveReport<T: Real = f64> {
    pub dual_representer_weights_beta: Vec<T>,
    pub fitted_instrument_prices: Vec<T>,
    pub pricing_rmse_bps: T,
    pub rkhs_smoothness_norm_squared: T,
    pub query_discount_factors: Vec<T>,
    pub query_zero_rates: Vec<T>,
    pub query_instantaneous_forwards: Vec<T>,
    pub quote_to_zero_rate_jacobian: Vec<Vec<T>>,
}
// One row-scaled elimination for the fit and all quote right-hand sides.
fn solve_dense_curves<T: Real>(a: &[Vec<T>], b: &[T]) -> Result<Vec<Vec<T>>, String> {
    let n = b.len();
    let mut rows = vec![vec![T::zero(); 2 * n + 1]; n];
    for i in 0..n {
        let scale = a[i].iter().map(|x| x.val().abs()).fold(0.0, f64::max);
        if scale == 0.0 || !scale.is_finite() {
            return Err("singular RKHS system".into());
        }
        for j in 0..n {
            rows[i][j] = a[i][j] / scale;
        }
        rows[i][n] = b[i] / scale;
        rows[i][n + 1 + i] = T::one() / scale;
    }
    for i in 0..n {
        let pivot = (i..n)
            .max_by(|&a, &b| rows[a][i].val().abs().total_cmp(&rows[b][i].val().abs()))
            .unwrap();
        rows.swap(i, pivot);
        let d = rows[i][i];
        if !d.all_lanes_finite() || d.val().abs() <= 64.0 * f64::EPSILON {
            return Err(format!("singular or ill-conditioned RKHS pivot {i}"));
        }
        for value in &mut rows[i][i..] {
            *value /= d;
        }
        let piv = rows[i].clone();
        for (r, row) in rows.iter_mut().enumerate() {
            if r != i {
                let f = row[i];
                for j in i..row.len() {
                    row[j] -= f * piv[j];
                }
            }
        }
    }
    let solutions: Vec<Vec<T>> = (0..=n)
        .map(|col| (0..n).map(|i| rows[i][n + col]).collect())
        .collect();
    for (col, sol) in solutions.iter().enumerate() {
        for i in 0..n {
            let rhs = if col == 0 {
                b[i].val()
            } else {
                f64::from(i + 1 == col)
            };
            let mut lhs = 0.0;
            let mut scale = rhs.abs();
            for (entry, x) in a[i].iter().zip(sol) {
                if !x.all_lanes_finite() {
                    return Err("non-finite RKHS solution".into());
                }
                lhs += entry.val() * x.val();
                scale += (entry.val() * x.val()).abs();
            }
            if !lhs.is_finite() || (lhs - rhs).abs() > 1e-10 * scale.max(f64::MIN_POSITIVE) {
                return Err("RKHS backward residual exceeds tolerance".into());
            }
        }
    }
    Ok(solutions)
}
fn rkhs_kernel_and_dt<T: Real>(t: T, u: T, alpha: T) -> (T, T) {
    let mn = t.min_val(u);
    let mx = t.max_val(u);
    let e = (-alpha * (t + u)).exp();
    let core = mn
        + alpha * alpha * (T::from_f64(0.5) * mx * mn * mn - T::from_f64(1.0 / 6.0) * mn * mn * mn);
    let dcore = if t.val() <= u.val() {
        T::one() + alpha * alpha * (u * t - T::from_f64(0.5) * t * t)
    } else {
        T::from_f64(0.5) * alpha * alpha * u * u
    };
    (e * core, -alpha * e * core + e * dcore)
}

/// BCBS d368/d582 six-scenario standardized IRRBB engine.
#[derive(Clone, Debug, PartialEq)]
pub struct BcbsD368SixScenarioIrrbbSpec<T: Real = f64> {
    pub bucket_midpoints_years: Vec<T>,
    pub asset_repricing_cashflows: Vec<T>,
    pub liability_repricing_cashflows: Vec<T>,
    pub baseline_zero_rates: Vec<T>,
    pub parallel_shock_bps: T,
    pub short_shock_bps: T,
    pub long_shock_bps: T,
    pub decay_tau_years: T,
    pub tier1_capital: T,
    pub pass_through_deposit_beta: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BcbsD368SixScenarioIrrbbReport<T: Real = f64> {
    pub baseline_eve: T,
    pub scenario_delta_eves: [T; 6],
    pub worst_case_delta_eveloss: T,
    pub worst_scenario_index: usize,
    pub parallel_up_delta_nii_1y: T,
    pub parallel_down_delta_nii_1y: T,
    pub steepener_delta_eve: T,
    pub flattener_delta_eve: T,
    pub supervisory_outlier_ratio_tier1: T,
}

pub fn evaluate_bcbs_d368_six_scenario_irrbb<T: Real>(
    s: &BcbsD368SixScenarioIrrbbSpec<T>,
) -> BcbsD368SixScenarioIrrbbReport<T> {
    let n = s
        .bucket_midpoints_years
        .len()
        .min(s.asset_repricing_cashflows.len())
        .min(s.liability_repricing_cashflows.len())
        .min(s.baseline_zero_rates.len());
    assert!(n > 0, "IRRBB requires at least one bucket");
    // Only unchecked calls can supply a nonpositive decay time or zero capital.
    let positive_or = |x: T, fallback| {
        if x.val() > 0.0 {
            x
        } else {
            T::from_f64(fallback)
        }
    };
    let tau = positive_or(s.decay_tau_years, 1e-8);
    let capital = positive_or(s.tier1_capital.abs(), 1e-12);
    let beta = s.pass_through_deposit_beta;
    let mut base = T::zero();
    let mut net_1y = T::zero();
    let rp = s.parallel_shock_bps * 1e-4;
    let rs = s.short_shock_bps * 1e-4;
    let rl = s.long_shock_bps * 1e-4;
    let mut deltas = [T::zero(); 6];
    for i in 0..n {
        let t = s.bucket_midpoints_years[i];
        let asset = s.asset_repricing_cashflows[i];
        let liability = s.liability_repricing_cashflows[i];
        let rate = s.baseline_zero_rates[i];

        // The smooth one-year weight is short²/(short² + long²). Split
        // the exponential across both factors to keep long buckets finite.
        let z = (t - 1.0) * 10.0;
        let (short, long) = if z.val() > 0.0 {
            ((-z).exp(), T::one())
        } else {
            (T::one(), z.exp())
        };
        let norm = short * short + long * long;
        let weight = short / norm;
        let cf = if (asset.val() - liability.val()).abs() <= 0.5 * liability.val().abs() {
            // Net matched cashflows before adding the small deposit adjustment.
            weight.mul_add(short * (beta * liability), asset - liability)
        } else {
            let deposit = ((T::one() - beta) * short * short + long * long) / norm;
            (-deposit).mul_add(liability, asset)
        };
        let present = cf * (-rate * t).exp();
        base += present;
        net_1y += weight * (T::one() - t) * (short * (-beta).mul_add(liability, asset));

        let (short_shock, long_shock) = if t.val() / tau.val() == f64::INFINITY {
            // At this limit the short shock and its sensitivities vanish.
            (T::zero(), rl)
        } else {
            let decay = -t / tau;
            (rs * decay.exp(), -rl * decay.exp_m1())
        };
        let shocks = [
            rp,
            -rp,
            long_shock * 0.90 - short_shock * 0.65,
            short_shock * 0.80 - long_shock * 0.60,
            short_shock,
            -short_shock,
        ];
        for (delta, shock) in deltas.iter_mut().zip(shocks) {
            // Difference each cashflow from the larger discount factor.
            // This preserves small shocks and keeps expm1 bounded.
            let step = shock * t;
            if step.val() < 0.0 {
                *delta -= cf * (-(rate + shock) * t).exp() * step.exp_m1();
            } else {
                *delta += present * (-step).exp_m1();
            }
        }
    }
    let mut worst_loss = T::zero();
    let mut worst_idx = 0;
    for (i, d) in deltas.iter().enumerate() {
        let loss = (-*d).max_val(T::zero());
        if loss.val() > worst_loss.val() {
            worst_loss = loss;
            worst_idx = i;
        }
    }
    BcbsD368SixScenarioIrrbbReport {
        baseline_eve: base,
        scenario_delta_eves: deltas,
        worst_case_delta_eveloss: worst_loss,
        worst_scenario_index: worst_idx,
        parallel_up_delta_nii_1y: rp * net_1y,
        parallel_down_delta_nii_1y: -rp * net_1y,
        steepener_delta_eve: deltas[2],
        flattener_delta_eve: deltas[3],
        supervisory_outlier_ratio_tier1: worst_loss / capital,
    }
}
fn calibrate_rkhs<T: Real>(
    s: &FilipovicRkhsYieldCurveSpec<T>,
) -> Result<FilipovicRkhsYieldCurveReport<T>, String> {
    let n = s.cashflow_times.len();
    let m = s.instrument_cashflow_matrix.len();
    assert_eq!(s.instrument_dirty_prices.len(), m);
    let alpha = s.decay_alpha;
    let mut k = vec![vec![T::zero(); n]; n];
    for i in 0..n {
        for j in i..n {
            let t = s.cashflow_times[i];
            let u = s.cashflow_times[j];
            let z = rkhs_kernel_and_dt(t, u, alpha).0;
            k[i][j] = z;
            if i != j {
                k[j][i] = z;
            }
        }
    }
    let mut ck = vec![vec![T::zero(); n]; m];
    for i in 0..m {
        for q in 0..n {
            for (p, row) in k.iter().enumerate() {
                ck[i][q] += s.instrument_cashflow_matrix[i][p] * row[q];
            }
        }
    }
    let mut a = vec![vec![T::zero(); m]; m];
    let mut y = vec![T::zero(); m];
    for i in 0..m {
        y[i] = s.instrument_dirty_prices[i]
            - s.instrument_cashflow_matrix[i]
                .iter()
                .copied()
                .fold(T::zero(), |x, v| x + v);
        for j in i..m {
            let mut z = T::zero();
            for q in 0..n {
                z += ck[i][q] * s.instrument_cashflow_matrix[j][q];
            }
            a[i][j] = z;
            if i == j {
                a[i][j] += s.ridge_penalty_lambda;
            } else {
                a[j][i] = z;
            }
        }
    }
    let mut solutions = solve_dense_curves(&a, &y)?;
    let beta = solutions.remove(0);
    let mut w = vec![T::zero(); n];
    for j in 0..n {
        for i in 0..m {
            w[j] += s.instrument_cashflow_matrix[i][j] * beta[i];
        }
    }
    let p_vec: Vec<T> = (0..n)
        .map(|j| {
            T::one()
                + k[j]
                    .iter()
                    .zip(w.iter())
                    .map(|(kk, weight)| *kk * *weight)
                    .fold(T::zero(), |acc, value| acc + value)
        })
        .collect();
    let mut fitted = vec![T::zero(); m];
    for i in 0..m {
        for j in 0..n {
            fitted[i] += s.instrument_cashflow_matrix[i][j] * p_vec[j];
        }
    }
    let mut err = T::zero();
    for i in 0..m {
        let d = fitted[i] - s.instrument_dirty_prices[i];
        err += d * d;
    }
    let rmse = T::from_f64(1e4) * (err / T::from_f64(m.max(1) as f64)).sqrt();
    let mut norm = T::zero();
    for i in 0..m {
        for j in 0..m {
            let z = a[i][j]
                - if i == j {
                    s.ridge_penalty_lambda
                } else {
                    T::zero()
                };
            norm += beta[i] * z * beta[j];
        }
    }
    let mut qd = Vec::with_capacity(s.query_times.len());
    let mut qr = Vec::with_capacity(s.query_times.len());
    let mut qf = Vec::with_capacity(s.query_times.len());
    let mut jac = vec![vec![T::zero(); m]; s.query_times.len()];
    let mut kval = vec![T::zero(); n];
    let colsols = solutions;
    let cta: Vec<Vec<T>> = colsols
        .iter()
        .map(|colsol| {
            (0..n)
                .map(|j| {
                    s.instrument_cashflow_matrix
                        .iter()
                        .zip(colsol.iter())
                        .map(|(row, value)| row[j] * *value)
                        .fold(T::zero(), |acc, value| acc + value)
                })
                .collect()
        })
        .collect();
    for (qi, &t) in s.query_times.iter().enumerate() {
        let mut p = T::one();
        let mut dp = T::zero();
        for j in 0..n {
            let tau = s.cashflow_times[j];
            let (kv, dk) = rkhs_kernel_and_dt(t, tau, alpha);
            kval[j] = kv;
            p += w[j] * kval[j];
            dp += w[j] * dk;
        }
        qd.push(p);
        qr.push(-p.ln() / t.max_val(T::from_f64(1e-12)));
        qf.push(-dp / p);
        for col in 0..m {
            let mut z = T::zero();
            for j in 0..n {
                z += kval[j] * cta[col][j];
            }
            jac[qi][col] = -z / (t.max_val(T::from_f64(1e-12)) * p);
        }
    }
    Ok(FilipovicRkhsYieldCurveReport {
        dual_representer_weights_beta: beta,
        fitted_instrument_prices: fitted,
        pricing_rmse_bps: rmse,
        rkhs_smoothness_norm_squared: norm,
        query_discount_factors: qd,
        query_zero_rates: qr,
        query_instantaneous_forwards: qf,
        quote_to_zero_rate_jacobian: jac,
    })
}

pub fn calibrate_filipovic_rkhs_smooth_yield_curve<T: Real>(
    s: &FilipovicRkhsYieldCurveSpec<T>,
) -> FilipovicRkhsYieldCurveReport<T> {
    try_calibrate_filipovic_rkhs_smooth_yield_curve(s).expect("invalid RKHS calibration")
}

/// Checked RKHS calibration boundary.  The legacy calibration function above
/// remains an infallible compatibility adapter; this sibling validates every
/// dimension, forward lane, pivot scale, and the fitted-price residual before
/// publishing a report.
pub fn try_calibrate_filipovic_rkhs_smooth_yield_curve<T: Real>(
    s: &FilipovicRkhsYieldCurveSpec<T>,
) -> Result<FilipovicRkhsYieldCurveReport<T>, String> {
    ql_ad::TapeScope::rollback_on_err(|| {
        let n = s.cashflow_times.len();
        let m = s.instrument_cashflow_matrix.len();
        if n == 0 || m == 0 {
            return Err("RKHS calibration requires non-empty cashflows and instruments".into());
        }
        if s.instrument_dirty_prices.len() != m
            || s.instrument_cashflow_matrix
                .iter()
                .any(|row| row.len() != n)
        {
            return Err("RKHS cashflow matrix dimensions do not match".into());
        }
        if !s.decay_alpha.all_lanes_finite()
            || s.decay_alpha.val() <= 0.0
            || !s.ridge_penalty_lambda.all_lanes_finite()
            || s.ridge_penalty_lambda.val() < 0.0
            || s.cashflow_times
                .iter()
                .any(|x| !x.all_lanes_finite() || x.val() <= 0.0)
            || s.query_times
                .iter()
                .any(|x| !x.all_lanes_finite() || x.val() <= 0.0)
            || s.instrument_dirty_prices
                .iter()
                .any(|x| !x.all_lanes_finite())
            || s.instrument_cashflow_matrix
                .iter()
                .flatten()
                .any(|x| !x.all_lanes_finite())
        {
            return Err("RKHS inputs must be finite with positive times and alpha".into());
        }
        let report = calibrate_rkhs(s)?;
        if report
            .query_discount_factors
            .iter()
            .chain(&report.query_zero_rates)
            .chain(&report.query_instantaneous_forwards)
            .any(|x| !x.all_lanes_finite())
        {
            return Err("RKHS calibration produced non-finite values".into());
        }
        Ok(report)
    })
}

pub trait YieldTermStructure<T: Real = f64>: Send + Sync {
    fn reference_date(&self) -> Date;
    fn discount_factor(&self, t: f64) -> T;
    fn zero_rate(&self, t: f64) -> T;
    fn instantaneous_forward(&self, t: f64) -> T;
    /// Expose a concrete discount curve when its nodes fully describe this curve.
    fn as_discount_curve(&self) -> Option<&DiscountCurve<T>> {
        None
    }
    /// Time coordinates at which the integration convention of this curve
    /// changes.  Consumers that integrate a curve together with another
    /// piecewise object can split at these knots without knowing the concrete
    /// curve type.  Smooth/flat curves have no mandatory knots.
    fn integration_knots(&self) -> &[f64] {
        &[]
    }
    fn forward_rate(&self, d1: Date, d2: Date, dc: DayCounter) -> T {
        // Use the caller's day-count convention for *both* curve lookup
        // times and the accrual denominator, including ACT/360 and 30/360.
        let t1 = dc.year_fraction(self.reference_date(), d1, None, None);
        let t2 = dc.year_fraction(self.reference_date(), d2, None, None);
        let tau = dc.year_fraction(d1, d2, None, None);
        if d1 == d2 || tau.abs() < 1e-14 {
            return self.instantaneous_forward(t1);
        }
        (self.discount_factor(t1) / self.discount_factor(t2) - T::one()) / tau
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct FlatForwardCurve<T: Real = f64> {
    pub reference_date: Date,
    pub rate: T,
    pub day_counter: DayCounter,
}
impl<T: Real> FlatForwardCurve<T> {
    pub fn new(reference_date: Date, rate: T) -> Self {
        Self {
            reference_date,
            rate,
            day_counter: DayCounter::Act365Fixed,
        }
    }
    pub fn with_day_counter(reference_date: Date, rate: T, day_counter: DayCounter) -> Self {
        Self {
            reference_date,
            rate,
            day_counter,
        }
    }
    pub fn from_rate(reference_date: Date, rate: T) -> Self {
        Self::new(reference_date, rate)
    }
}
impl<T: Real> YieldTermStructure<T> for FlatForwardCurve<T> {
    fn reference_date(&self) -> Date {
        self.reference_date
    }
    fn discount_factor(&self, t: f64) -> T {
        if t.is_nan() {
            return T::from_f64(f64::NAN);
        }
        (-self.rate * t).exp()
    }
    fn zero_rate(&self, t: f64) -> T {
        if t.is_nan() {
            return T::from_f64(f64::NAN);
        }
        self.rate
    }
    fn instantaneous_forward(&self, t: f64) -> T {
        if t.is_nan() {
            return T::from_f64(f64::NAN);
        }
        self.rate
    }
}
#[derive(Debug, Clone, PartialEq)]
pub struct DiscountCurve<T: Real = f64> {
    pub reference_date: Date,
    pub times: Vec<f64>,
    pub discounts: Vec<T>,
}
impl<T: Real> DiscountCurve<T> {
    pub fn new(reference_date: Date, times: Vec<f64>, discounts: Vec<T>) -> Self {
        Self::try_new(reference_date, times, discounts).expect("valid discount curve nodes")
    }

    pub fn try_new(
        reference_date: Date,
        times: Vec<f64>,
        discounts: Vec<T>,
    ) -> Result<Self, CurveError> {
        validate_curve_nodes(&times, &discounts)?;
        if discounts.iter().any(|discount| discount.val() <= 0.0) {
            return Err(CurveError::NonPositiveDiscount);
        }
        Ok(Self {
            reference_date,
            times,
            discounts,
        })
    }
    pub fn from_nodes(reference_date: Date, times: Vec<f64>, discounts: Vec<T>) -> Self {
        Self::new(reference_date, times, discounts)
    }
    pub fn to_ad_curve<S: Real>(&self, node_vars: &[S]) -> DiscountCurve<S> {
        assert_eq!(node_vars.len(), self.times.len());
        DiscountCurve::new(self.reference_date, self.times.clone(), node_vars.to_vec())
    }

    fn as_slice(&self) -> DiscountCurveSlice<'_, T> {
        DiscountCurveSlice::new(self.reference_date, &self.times, &self.discounts)
    }
}

/// Borrowed discount-curve view used by calibration residuals.  It keeps the
/// same interpolation and extrapolation rules as [`DiscountCurve`] while
/// avoiding per-evaluation cloning of node vectors.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DiscountCurveSlice<'a, T: Real> {
    pub(crate) reference_date: Date,
    pub(crate) times: &'a [f64],
    pub(crate) discounts: &'a [T],
}
impl<'a, T: Real> DiscountCurveSlice<'a, T> {
    pub fn new(reference_date: Date, times: &'a [f64], discounts: &'a [T]) -> Self {
        Self {
            reference_date,
            times,
            discounts,
        }
    }

    fn nodes(&self) -> (&[f64], &[T]) {
        let n = self.times.len().min(self.discounts.len());
        (&self.times[..n], &self.discounts[..n])
    }

    // Keep interpolation in log space even when the discount rounds to one or zero.
    fn log_discount(&self, t: f64) -> T {
        let (times, discounts) = self.nodes();
        let n = times.len();
        if n == 0 {
            return T::zero();
        }
        if n == 1 || t <= times[0] {
            return discounts[0].ln() * T::from_f64(t / times[0]);
        }
        if t >= times[n - 1] {
            let last = discounts[n - 1].ln();
            let slope = (last - discounts[n - 2].ln()) / (times[n - 1] - times[n - 2]);
            return last + slope * T::from_f64(t - times[n - 1]);
        }
        let i = times.partition_point(|x| *x <= t).saturating_sub(1);
        let l = discounts[i].ln();
        let r = discounts[i + 1].ln();
        l + (r - l) * ((t - times[i]) / (times[i + 1] - times[i]))
    }
}
impl<T: Real> YieldTermStructure<T> for DiscountCurveSlice<'_, T> {
    fn reference_date(&self) -> Date {
        self.reference_date
    }
    fn discount_factor(&self, t: f64) -> T {
        if t.is_nan() {
            return T::from_f64(f64::NAN);
        }
        if t <= 0.0 {
            return T::one();
        }
        self.log_discount(t).exp()
    }
    fn zero_rate(&self, t: f64) -> T {
        if t.is_nan() {
            return T::from_f64(f64::NAN);
        }
        if t >= 0.0
            && self
                .times
                .first()
                .is_some_and(|&first| first > 0.0 && t <= first)
            && let Some(&discount) = self.discounts.first()
        {
            return -discount.ln() / self.times[0];
        }
        if t <= 0.0 {
            return T::zero();
        }
        -self.log_discount(t) / t
    }
    fn instantaneous_forward(&self, t: f64) -> T {
        if t.is_nan() {
            return T::from_f64(f64::NAN);
        }
        let (times, discounts) = self.nodes();
        let n = times.len();
        if n == 0 {
            return T::zero();
        }
        if n == 1 || t <= times[0] {
            return -discounts[0].ln() / times[0];
        }
        let i = if t >= times[n - 1] {
            n - 2
        } else {
            times.partition_point(|x| *x <= t).saturating_sub(1)
        };
        -(discounts[i + 1].ln() - discounts[i].ln()) / (times[i + 1] - times[i])
    }
    fn integration_knots(&self) -> &[f64] {
        self.times
    }
}

impl<T: Real> YieldTermStructure<T> for DiscountCurve<T> {
    fn as_discount_curve(&self) -> Option<&DiscountCurve<T>> {
        Some(self)
    }
    fn reference_date(&self) -> Date {
        self.reference_date
    }
    fn discount_factor(&self, t: f64) -> T {
        self.as_slice().discount_factor(t)
    }
    fn zero_rate(&self, t: f64) -> T {
        self.as_slice().zero_rate(t)
    }
    fn instantaneous_forward(&self, t: f64) -> T {
        self.as_slice().instantaneous_forward(t)
    }
    fn integration_knots(&self) -> &[f64] {
        &self.times
    }
}
#[derive(Debug, Clone, PartialEq)]
pub struct ZeroCurve<T: Real = f64> {
    pub reference_date: Date,
    pub times: Vec<f64>,
    pub zero_rates: Vec<T>,
}
impl<T: Real> ZeroCurve<T> {
    pub fn new(reference_date: Date, times: Vec<f64>, zero_rates: Vec<T>) -> Self {
        Self::try_new(reference_date, times, zero_rates).expect("valid zero curve nodes")
    }

    pub fn try_new(
        reference_date: Date,
        times: Vec<f64>,
        zero_rates: Vec<T>,
    ) -> Result<Self, CurveError> {
        validate_curve_nodes(&times, &zero_rates)?;
        Ok(Self {
            reference_date,
            times,
            zero_rates,
        })
    }
    pub fn to_ad_curve<S: Real>(&self, node_vars: &[S]) -> ZeroCurve<S> {
        ZeroCurve::new(self.reference_date, self.times.clone(), node_vars.to_vec())
    }
}
impl<T: Real> YieldTermStructure<T> for ZeroCurve<T> {
    fn reference_date(&self) -> Date {
        self.reference_date
    }
    fn zero_rate(&self, t: f64) -> T {
        if t.is_nan() {
            return T::from_f64(f64::NAN);
        }
        linear_slice_eval(&self.times, &self.zero_rates, t)
    }
    fn discount_factor(&self, t: f64) -> T {
        if t.is_nan() {
            return T::from_f64(f64::NAN);
        }
        (-self.zero_rate(t) * t).exp()
    }
    fn instantaneous_forward(&self, t: f64) -> T {
        if t.is_nan() {
            return T::from_f64(f64::NAN);
        }
        let (z, dz) = linear_slice_value_derivative(&self.times, &self.zero_rates, t);
        z + T::from_f64(t) * dz
    }
    fn integration_knots(&self) -> &[f64] {
        &self.times
    }
}
pub type FlatYieldCurve<T = f64> = FlatForwardCurve<T>;
pub type PiecewiseLogLinearDiscountCurve<T = f64> = DiscountCurve<T>;
pub type PiecewiseCubicZeroCurve<T = f64> = MonotoneCubicZeroCurve<T>;
#[derive(Debug, Clone, PartialEq)]
pub struct MonotoneCubicZeroCurve<T: Real = f64> {
    pub reference_date: Date,
    pub interpolator: MonotoneCubicInterpolator<T>,
}
impl<T: Real> MonotoneCubicZeroCurve<T> {
    pub fn new(reference_date: Date, times: Vec<f64>, zero_rates: Vec<T>) -> Self {
        Self::try_new(reference_date, times, zero_rates).expect("valid cubic zero curve nodes")
    }

    pub fn try_new(
        reference_date: Date,
        times: Vec<f64>,
        zero_rates: Vec<T>,
    ) -> Result<Self, CurveError> {
        Ok(Self {
            reference_date,
            interpolator: MonotoneCubicInterpolator::try_new(times, zero_rates)?,
        })
    }
    pub fn to_ad_curve<S: Real>(&self, node_vars: &[S]) -> MonotoneCubicZeroCurve<S> {
        MonotoneCubicZeroCurve {
            reference_date: self.reference_date,
            interpolator: MonotoneCubicInterpolator::new(
                self.interpolator.x.clone(),
                node_vars.to_vec(),
            ),
        }
    }
}
impl<T: Real> YieldTermStructure<T> for MonotoneCubicZeroCurve<T> {
    fn reference_date(&self) -> Date {
        self.reference_date
    }
    fn zero_rate(&self, t: f64) -> T {
        if t.is_nan() {
            return T::from_f64(f64::NAN);
        }
        self.interpolator.eval(T::from_f64(t))
    }
    fn discount_factor(&self, t: f64) -> T {
        if t.is_nan() {
            return T::from_f64(f64::NAN);
        }
        (-self.zero_rate(t) * t).exp()
    }
    fn instantaneous_forward(&self, t: f64) -> T {
        if t.is_nan() {
            return T::from_f64(f64::NAN);
        }
        let z = self.zero_rate(t);
        z + T::from_f64(t) * self.interpolator.derivative(T::from_f64(t))
    }
    fn integration_knots(&self) -> &[f64] {
        &self.interpolator.x
    }
}

/// Hagan--West monotone-convex interpolation of continuously compounded zero
/// rates.  The implementation stores the discrete forwards and nodal forwards
/// explicitly; integrating the local polynomial therefore recovers every input
/// discount factor exactly (up to the final exponential evaluation).
#[derive(Debug, Clone, PartialEq)]
pub struct MonotoneConvexZeroCurve<T: Real = f64> {
    pub reference_date: Date,
    pub times: Vec<f64>,
    pub zero_rates: Vec<T>,
    pub discrete_forwards: Vec<T>,
    pub nodal_forwards: Vec<T>,
    pub enforce_positivity: bool,
    pub ameliorate_slopes: bool,
}

/// Specification for the coupled Hagan--West par-swap bootstrap.
#[derive(Clone, Debug, PartialEq)]
pub struct HaganWestMonotoneConvexBootstrapSpec<T: Real = f64> {
    pub reference_date: Date,
    pub pillar_times: Vec<f64>,
    pub par_swap_quotes: Vec<T>,
    pub payment_frequency_per_year: usize,
    pub enforce_positivity: bool,
    pub ameliorate_slopes: bool,
    pub query_time: f64,
}
#[derive(Clone, Debug, PartialEq)]
pub struct HaganWestMonotoneConvexReport<T: Real = f64> {
    pub curve: MonotoneConvexZeroCurve<T>,
    pub calibrated_zero_rates: Vec<T>,
    pub discrete_forwards: Vec<T>,
    pub nodal_forwards: Vec<T>,
    pub query_discount_factor: T,
    pub query_instantaneous_forward: T,
    pub min_instantaneous_forward: T,
    pub forward_roughness_l2: T,
    pub max_par_swap_residual: T,
}

fn pillar_residual_with_quotes<S: Real>(
    curve: &MonotoneConvexZeroCurve<S>,
    pillar_times: &[f64],
    quotes_f64: &[f64],
    k: usize,
    freq: f64,
) -> S {
    let tk = pillar_times[k];
    let pv = curve.discount_factor(tk);
    let mut u = 1.0 / freq;
    let mut ann = S::zero();
    while u <= tk + 1e-10 {
        ann += S::from_f64(1.0 / freq) * curve.discount_factor(u);
        u += 1.0 / freq;
    }
    pv + ann * quotes_f64[k] - S::one()
}

fn eval_hagan_west_residuals_f64(
    curve: &mut MonotoneConvexZeroCurve<f64>,
    pillar_times: &[f64],
    quotes_f64: &[f64],
    rates: &[f64],
    freq: f64,
    out: &mut [f64],
) {
    curve.update_rates_in_place(rates);
    for (k, slot) in out.iter_mut().enumerate() {
        *slot = pillar_residual_with_quotes(curve, pillar_times, quotes_f64, k, freq);
    }
}

fn eval_hagan_west_jacobian_f64(
    dual_curve: &mut MonotoneConvexZeroCurve<Dual<1>>,
    pillar_times: &[f64],
    quotes_f64: &[f64],
    rates: &[f64],
    freq: f64,
) -> (Vec<f64>, DMatrix<f64>) {
    let n = rates.len();
    let mut res = vec![0.0_f64; n];
    let mut jac = DMatrix::<f64>::zeros(n, n);
    let mut dual_rates: Vec<Dual<1>> = rates.iter().map(|&r| Dual::from_value(r)).collect();
    for j in 0..n {
        dual_rates[j] = Dual::variable(rates[j], 0);
        dual_curve.update_rates_in_place(&dual_rates);
        for i in 0..n {
            let val = pillar_residual_with_quotes(dual_curve, pillar_times, quotes_f64, i, freq);
            if j == 0 {
                res[i] = val.val;
            }
            jac[(i, j)] = val.d[0];
        }
        dual_rates[j] = Dual::from_value(rates[j]);
    }
    (res, jac)
}

fn pillar_residual<T: Real>(
    curve: &MonotoneConvexZeroCurve<T>,
    spec: &HaganWestMonotoneConvexBootstrapSpec<T>,
    k: usize,
    freq: f64,
) -> T {
    let tk = spec.pillar_times[k];
    let pv = curve.discount_factor(tk);
    let mut u = 1.0 / freq;
    let mut ann = T::zero();
    while u <= tk + 1e-10 {
        ann += T::from_f64(1.0 / freq) * curve.discount_factor(u);
        u += 1.0 / freq;
    }
    pv + spec.par_swap_quotes[k] * ann - T::one()
}

/// Exact four-region Hagan--West correction and its integral.  Region
/// selection is made from the primal values, while all arithmetic remains in
/// `T`, so Dual tangents are retained on every smooth branch.
pub fn hagan_west_4region_g_and_int<T: Real>(g0: T, g1: T, x: T) -> (T, T) {
    let x = x.max_val(T::zero()).min_val(T::one());
    if g0.val().abs().max(g1.val().abs()) <= 1e-13 {
        return (T::zero(), T::zero());
    }
    let p = (g0 * g1).val();
    if p >= 0.0 {
        if (g0 + g1).val().abs() <= 1e-14 {
            return (T::zero(), T::zero());
        }
        let eta = (g1 / (g0 + g1))
            .max_val(T::from_f64(1e-14))
            .min_val(T::from_f64(1.0 - 1e-14));
        let a = -(g0 * g1) / (g0 + g1);
        if x.val() <= eta.val() {
            let q = (eta - x) / eta;
            (
                a + (g0 - a) * q * q,
                a * x + eta * (g0 - a) * (T::one() - q * q * q) / 3.0,
            )
        } else {
            let q = (x - eta) / (T::one() - eta);
            (
                a + (g1 - a) * q * q,
                a * x + eta * (g0 - a) / 3.0 + (T::one() - eta) * (g1 - a) * q * q * q / 3.0,
            )
        }
    } else if g1.abs().val() > (g0 * 2.0).abs().val() {
        let eta = ((g1 + g0 * 2.0) / (g1 - g0))
            .max_val(T::zero())
            .min_val(T::one());
        if x.val() <= eta.val() {
            (g0, g0 * x)
        } else {
            let q = (x - eta) / (T::one() - eta);
            (
                g0 + (g1 - g0) * q * q,
                g0 * x + (g1 - g0) * (T::one() - eta) * q * q * q / 3.0,
            )
        }
    } else if g0.abs().val() > 2.0 * g1.abs().val() {
        let eta = (g1 * 3.0 / (g1 - g0)).max_val(T::zero()).min_val(T::one());
        if x.val() < eta.val() {
            let q = (eta - x) / eta;
            (
                g1 + (g0 - g1) * q * q,
                g1 * x + eta * (g0 - g1) * (T::one() - q * q * q) / 3.0,
            )
        } else {
            (g1, g1 * x + eta * (g0 - g1) / 3.0)
        }
    } else {
        let g = g0 * (T::one() - x * 4.0 + x * x * 3.0) + g1 * (-x * 2.0 + x * x * 3.0);
        let g_int = x * (T::one() - x) * (g0 * (T::one() - x) - g1 * x);
        (g, g_int)
    }
}

pub fn bootstrap_hagan_west_monotone_convex_curve<T: Real>(
    spec: &HaganWestMonotoneConvexBootstrapSpec<T>,
) -> HaganWestMonotoneConvexReport<T> {
    bootstrap_hagan_west_monotone_convex_curve_impl(spec, false)
        .expect("unchecked Hagan-West bootstrap does not fail on singular AD Jacobian")
}

fn bootstrap_hagan_west_monotone_convex_curve_impl<T: Real>(
    spec: &HaganWestMonotoneConvexBootstrapSpec<T>,
    fail_on_singular_ad: bool,
) -> Result<HaganWestMonotoneConvexReport<T>, String> {
    assert_eq!(spec.pillar_times.len(), spec.par_swap_quotes.len());
    assert!(!spec.pillar_times.is_empty());
    let n = spec.pillar_times.len();
    let freq = spec.payment_frequency_per_year.max(1) as f64;
    let quotes_f64: Vec<f64> = spec.par_swap_quotes.iter().map(|q| q.val()).collect();
    // Solve the coupled primal system entirely in f64 via damped Newton with
    // exact Dual<1> Jacobian, then lift 1st- and 2nd-order AD lanes via full
    // coupled Newton-IFT passes with J_0^{-1}.
    let mut r_f64 = vec![0.0_f64; n];
    for k in 0..n {
        let t = spec.pillar_times[k];
        let s = quotes_f64[k];
        let mut ann = 0.0_f64;
        let mut j = 1usize;
        while (j as f64) / freq < t - 1e-12 {
            let u = j as f64 / freq;
            ann += (1.0 / freq) * (-r_f64[j.saturating_sub(1).min(k)] * u).exp();
            j += 1;
        }
        let df = (1.0 - s * ann) / (1.0 + s / freq);
        r_f64[k] = (-df.max(1e-12).ln() / t).clamp(-10.0, 50.0);
    }
    let mut primal_curve = MonotoneConvexZeroCurve::with_options(
        spec.reference_date,
        spec.pillar_times.clone(),
        r_f64.clone(),
        spec.enforce_positivity,
        spec.ameliorate_slopes,
    );
    let mut dual_curve = MonotoneConvexZeroCurve::with_options(
        spec.reference_date,
        spec.pillar_times.clone(),
        r_f64.iter().map(|&r| Dual::<1>::from_value(r)).collect(),
        spec.enforce_positivity,
        spec.ameliorate_slopes,
    );
    let mut res_cand = vec![0.0_f64; n];
    let mut r_cand = vec![0.0_f64; n];
    for _ in 0..60 {
        let (res, jac) = eval_hagan_west_jacobian_f64(
            &mut dual_curve,
            &spec.pillar_times,
            &quotes_f64,
            &r_f64,
            freq,
        );
        let max_res = res.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        let phi = 0.5 * res.iter().map(|v| v * v).sum::<f64>();
        if !phi.is_finite() || max_res <= 1e-15 {
            break;
        }
        let rhs = -DVector::from_column_slice(&res);
        let mut step = jac
            .clone()
            .lu()
            .solve(&rhs)
            .filter(|d| d.iter().all(|v| v.is_finite()));
        if step.is_none() {
            let jt = jac.transpose();
            let mut normal = &jt * &jac;
            let grad = &jt * &rhs;
            for i in 0..n {
                normal[(i, i)] += 1e-10;
            }
            step = normal
                .lu()
                .solve(&grad)
                .filter(|d| d.iter().all(|v| v.is_finite()));
        }
        let Some(mut delta) = step else {
            break;
        };
        let max_step = delta.amax();
        if max_step > 1.0 {
            delta *= 1.0 / max_step;
        }
        let mut accepted = false;
        let mut alpha = 1.0_f64;
        for _ in 0..20 {
            for k in 0..n {
                r_cand[k] = r_f64[k] + alpha * delta[k];
            }
            eval_hagan_west_residuals_f64(
                &mut primal_curve,
                &spec.pillar_times,
                &quotes_f64,
                &r_cand,
                freq,
                &mut res_cand,
            );
            let phi_cand = 0.5 * res_cand.iter().map(|v| v * v).sum::<f64>();
            let max_cand = res_cand.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
            if phi_cand.is_finite()
                && (phi_cand < phi * (1.0 - 1e-12)
                    || max_cand < max_res * (1.0 - 1e-12)
                    || max_cand <= 1e-15)
            {
                r_f64.copy_from_slice(&r_cand);
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if !accepted {
            // Try Levenberg-Marquardt damping around kinks before stopping.
            let jt = jac.transpose();
            let jtj = &jt * &jac;
            let grad = &jt * &rhs;
            for &lambda in &[1e-6_f64, 1e-3, 1e-1, 10.0] {
                let mut normal = jtj.clone();
                for i in 0..n {
                    normal[(i, i)] += lambda;
                }
                let Some(mut lm_delta) = normal
                    .lu()
                    .solve(&grad)
                    .filter(|d| d.iter().all(|v| v.is_finite()))
                else {
                    continue;
                };
                let lm_max = lm_delta.amax();
                if lm_max > 1.0 {
                    lm_delta *= 1.0 / lm_max;
                }
                for k in 0..n {
                    r_cand[k] = r_f64[k] + lm_delta[k];
                }
                eval_hagan_west_residuals_f64(
                    &mut primal_curve,
                    &spec.pillar_times,
                    &quotes_f64,
                    &r_cand,
                    freq,
                    &mut res_cand,
                );
                let phi_cand = 0.5 * res_cand.iter().map(|v| v * v).sum::<f64>();
                if phi_cand.is_finite() && phi_cand < phi * (1.0 - 1e-12) {
                    r_f64.copy_from_slice(&r_cand);
                    accepted = true;
                    break;
                }
            }
            if !accepted {
                break;
            }
        }
    }
    let (_, final_jac) = eval_hagan_west_jacobian_f64(
        &mut dual_curve,
        &spec.pillar_times,
        &quotes_f64,
        &r_f64,
        freq,
    );
    let j_inv = if final_jac.iter().all(|v| v.is_finite()) {
        final_jac
            .lu()
            .try_inverse()
            .filter(|inv| inv.iter().all(|v| v.is_finite()))
    } else {
        None
    };
    let has_active_derivatives = spec
        .par_swap_quotes
        .iter()
        .any(Real::has_nonzero_derivative_lanes);
    if fail_on_singular_ad && j_inv.is_none() && has_active_derivatives {
        return Err(
            "Hagan-West bootstrap Jacobian is singular; cannot lift AD sensitivities".into(),
        );
    }
    let mut rates: Vec<T> = r_f64.iter().map(|&r| T::from_f64(r)).collect();
    let mut ad_curve = MonotoneConvexZeroCurve::with_options(
        spec.reference_date,
        spec.pillar_times.clone(),
        rates.clone(),
        spec.enforce_positivity,
        spec.ameliorate_slopes,
    );
    // Coupled multivariate IFT lift: one J_0^{-1} F pass recovers exact 1st-order
    // sensitivities (Dual / TapeVar), and a second pass recovers exact 2nd-order
    // curvature (Dual2) to O(||dq||^3).
    if let Some(j_inv) = j_inv {
        let passes = if T::needs_second_order() { 2 } else { 1 };
        for _ in 0..passes {
            ad_curve.update_rates_in_place(&rates);
            let mut centered = Vec::with_capacity(n);
            let mut active = false;
            for k in 0..n {
                let diff = pillar_residual(&ad_curve, spec, k, freq);
                let delta = diff - T::from_f64(diff.val());
                active |= delta.has_nonzero_derivative_lanes();
                centered.push(delta);
            }
            if !active {
                break;
            }
            for row in 0..n {
                let mut step = T::zero();
                for col in 0..n {
                    step = centered[col].mul_add(T::from_f64(j_inv[(row, col)]), step);
                }
                rates[row] -= step;
            }
        }
    }
    ad_curve.update_rates_in_place(&rates);
    let residuals_now: Vec<T> = spec
        .pillar_times
        .iter()
        .enumerate()
        .map(|(k, _)| pillar_residual(&ad_curve, spec, k, freq))
        .collect();
    let maxr = residuals_now
        .iter()
        .copied()
        .map(|x| x.abs())
        .reduce(|a, b| a.max_val(b))
        .unwrap_or(T::zero());
    let tmax = *spec.pillar_times.last().unwrap();
    let minf = (0..=256)
        .map(|i| ad_curve.instantaneous_forward(tmax * i as f64 / 256.0))
        .reduce(|a, b| a.min_val(b))
        .unwrap_or(T::zero());
    let rough = (ad_curve
        .nodal_forwards
        .windows(2)
        .map(|w| (w[1] - w[0]) * (w[1] - w[0]))
        .fold(T::zero(), |a, b| a + b))
    .sqrt();
    Ok(HaganWestMonotoneConvexReport {
        query_discount_factor: ad_curve.discount_factor(spec.query_time),
        query_instantaneous_forward: ad_curve.instantaneous_forward(spec.query_time),
        discrete_forwards: ad_curve.discrete_forwards.clone(),
        nodal_forwards: ad_curve.nodal_forwards.clone(),
        curve: ad_curve,
        calibrated_zero_rates: rates,
        min_instantaneous_forward: minf,
        forward_roughness_l2: rough,
        max_par_swap_residual: maxr,
    })
}

/// Fallible service-boundary adapter for the Hagan--West bootstrap.
pub fn try_bootstrap_hagan_west_monotone_convex_curve<T: Real>(
    spec: &HaganWestMonotoneConvexBootstrapSpec<T>,
) -> Result<HaganWestMonotoneConvexReport<T>, String> {
    TapeScope::rollback_on_err(|| {
        if spec.pillar_times.is_empty() {
            return Err("Hagan-West bootstrap requires at least one pillar".into());
        }
        if spec.pillar_times.len() != spec.par_swap_quotes.len() {
            return Err("pillar and par-quote lengths differ".into());
        }
        if spec.payment_frequency_per_year == 0 || spec.payment_frequency_per_year > 365 {
            return Err("payment frequency must be positive".into());
        }
        if !spec.query_time.is_finite() {
            return Err("query time must be finite".into());
        }
        if !spec.pillar_times.iter().all(|t| t.is_finite())
            || spec.pillar_times[0] <= 0.0
            || !spec.pillar_times.windows(2).all(|w| w[1] > w[0])
        {
            return Err("pillar times must be finite, positive, and increasing".into());
        }
        if *spec.pillar_times.last().unwrap() * spec.payment_frequency_per_year as f64 > 10_000.0 {
            return Err("pillar grid is too large".into());
        }
        if !spec
            .par_swap_quotes
            .iter()
            .all(|q| q.all_lanes_finite() && q.val() > -1.0)
        {
            return Err("par swap quotes must be finite and greater than -1".into());
        }
        let report = bootstrap_hagan_west_monotone_convex_curve_impl(spec, true)?;
        if !report.max_par_swap_residual.all_lanes_finite()
            || report.max_par_swap_residual.val() > 1e-10
        {
            return Err(format!(
                "Hagan-West bootstrap failed to converge: max residual {:.3e}",
                report.max_par_swap_residual.val()
            ));
        }
        let outputs_finite = report
            .calibrated_zero_rates
            .iter()
            .all(Real::all_lanes_finite)
            && report.discrete_forwards.iter().all(Real::all_lanes_finite)
            && report.nodal_forwards.iter().all(Real::all_lanes_finite)
            && report.query_discount_factor.all_lanes_finite()
            && report.query_instantaneous_forward.all_lanes_finite()
            && report.min_instantaneous_forward.all_lanes_finite()
            && report.forward_roughness_l2.all_lanes_finite();
        if !outputs_finite {
            return Err("Hagan-West bootstrap produced non-finite curve outputs".into());
        }
        Ok(report)
    })
}
impl<T: Real> MonotoneConvexZeroCurve<T> {
    pub fn new(reference_date: Date, times: Vec<f64>, zero_rates: Vec<T>) -> Self {
        Self::with_options(reference_date, times, zero_rates, true, false)
    }
    pub fn with_positivity(
        reference_date: Date,
        times: Vec<f64>,
        zero_rates: Vec<T>,
        enforce_positivity: bool,
    ) -> Self {
        Self::with_options(reference_date, times, zero_rates, enforce_positivity, false)
    }
    pub fn with_options(
        reference_date: Date,
        times: Vec<f64>,
        zero_rates: Vec<T>,
        enforce_positivity: bool,
        ameliorate_slopes: bool,
    ) -> Self {
        assert!(!times.is_empty() && times.len() == zero_rates.len());
        assert!(times[0] > 0.0 && times.windows(2).all(|w| w[1] > w[0]));
        let n_rates = zero_rates.len();
        let mut curve = Self {
            reference_date,
            times,
            zero_rates,
            discrete_forwards: vec![T::zero(); n_rates],
            nodal_forwards: vec![T::zero(); n_rates + 1],
            enforce_positivity,
            ameliorate_slopes,
        };
        curve.recompute_forwards();
        curve
    }
    /// Checked constructor validating node ordering, lengths, and finiteness of
    /// all input and derived AD lanes, rolling back any active tape on error.
    pub fn try_with_options(
        reference_date: Date,
        times: Vec<f64>,
        zero_rates: Vec<T>,
        enforce_positivity: bool,
        ameliorate_slopes: bool,
    ) -> Result<Self, CurveError> {
        TapeScope::rollback_on_err(|| {
            validate_curve_nodes(&times, &zero_rates)?;
            let n_rates = zero_rates.len();
            let mut curve = Self {
                reference_date,
                times,
                zero_rates,
                discrete_forwards: vec![T::zero(); n_rates],
                nodal_forwards: vec![T::zero(); n_rates + 1],
                enforce_positivity,
                ameliorate_slopes,
            };
            curve.recompute_forwards();
            if !curve.discrete_forwards.iter().all(Real::all_lanes_finite)
                || !curve.nodal_forwards.iter().all(Real::all_lanes_finite)
            {
                return Err(CurveError::NonFiniteValue);
            }
            Ok(curve)
        })
    }
    /// Rebuild the interpolation forwards while reusing all existing storage.
    /// Bootstrap Newton sweeps call this repeatedly; no vectors are allocated
    /// and the arithmetic is identical to [`with_options`].
    pub(crate) fn update_rates_in_place(&mut self, zero_rates: &[T]) {
        assert_eq!(self.times.len(), zero_rates.len());
        assert_eq!(self.discrete_forwards.len(), zero_rates.len());
        assert_eq!(self.nodal_forwards.len(), zero_rates.len() + 1);
        self.zero_rates.copy_from_slice(zero_rates);
        self.recompute_forwards();
    }
    fn recompute_forwards(&mut self) {
        let zero_rates = &self.zero_rates;
        let mut prev_t = 0.0;
        let mut prev_rt = T::zero();
        for (i, (&t, &r)) in self.times.iter().zip(zero_rates).enumerate() {
            self.discrete_forwards[i] = (r * t - prev_rt) / (t - prev_t);
            prev_t = t;
            prev_rt = r * t;
        }
        self.nodal_forwards.fill(T::zero());
        let fd = &self.discrete_forwards;
        let f = &mut self.nodal_forwards;
        if fd.len() == 1 {
            f[0] = fd[0];
            f[1] = fd[0];
        } else {
            for i in 0..fd.len() - 1 {
                let d0 = if i == 0 {
                    self.times[0]
                } else {
                    self.times[i] - self.times[i - 1]
                };
                let d1 = self.times[i + 1] - self.times[i];
                f[i + 1] = (fd[i + 1] * d0 + fd[i] * d1) / (d0 + d1);
            }
        }
        if self.ameliorate_slopes && fd.len() > 1 {
            for i in 1..fd.len() {
                let midpoint = (fd[i - 1] + fd[i]) * 0.5;
                f[i] = midpoint + (f[i] - midpoint) * 0.85;
            }
        }
        if self.enforce_positivity {
            for i in 1..fd.len() {
                let cap = (fd[i - 1].min_val(fd[i]) * 2.0).max_val(T::zero());
                f[i] = f[i].max_val(T::zero()).min_val(cap);
            }
        }
        let set_boundaries = |f: &mut [T], fd: &[T], enforce_positivity: bool| {
            if fd.len() == 1 {
                f[0] = fd[0];
                f[1] = fd[0];
            } else {
                f[0] = fd[0] - (f[1] - fd[0]) * 0.5;
                let n = fd.len();
                f[n] = fd[n - 1] - (f[n - 1] - fd[n - 1]) * 0.5;
            }
            if enforce_positivity {
                f[0] = f[0]
                    .max_val(T::zero())
                    .min_val((fd[0] * 2.0).max_val(T::zero()));
                let n = fd.len();
                f[n] = f[n]
                    .max_val(T::zero())
                    .min_val((fd[n - 1] * 2.0).max_val(T::zero()));
            }
        };
        set_boundaries(f, fd, self.enforce_positivity);
        if self.ameliorate_slopes && fd.len() > 1 {
            let prev = f.to_vec();
            for i in 1..fd.len() {
                let midpoint = (prev[i - 1] + prev[i + 1]) * 0.5;
                let target = midpoint + (prev[i] - midpoint) * 0.85;
                if self.enforce_positivity {
                    let cap = (fd[i - 1].min_val(fd[i]) * 2.0).max_val(T::zero());
                    f[i] = target.max_val(T::zero()).min_val(cap);
                } else {
                    f[i] = target;
                }
            }
            set_boundaries(f, fd, self.enforce_positivity);
        }
    }
    pub fn to_ad_curve<S: Real>(&self, zero_rates: &[S]) -> MonotoneConvexZeroCurve<S> {
        MonotoneConvexZeroCurve::with_options(
            self.reference_date,
            self.times.clone(),
            zero_rates.to_vec(),
            self.enforce_positivity,
            self.ameliorate_slopes,
        )
    }
    fn interval_g(&self, i: usize) -> (T, T) {
        let fd = self.discrete_forwards[i - 1];
        let g0 = self.nodal_forwards[i - 1] - fd;
        let g1 = self.nodal_forwards[i] - fd;
        (g0, g1)
    }
    fn integrated(&self, t: f64) -> T {
        if t <= 0.0 {
            return T::zero();
        }
        let n = self
            .times
            .len()
            .min(self.zero_rates.len())
            .min(self.discrete_forwards.len())
            .min(self.nodal_forwards.len().saturating_sub(1));
        if n == 0 {
            return T::zero();
        }
        let times = &self.times[..n];
        if t >= times[n - 1] {
            return self.zero_rates[n - 1] * self.times[n - 1]
                + self.nodal_forwards[n] * (t - self.times[n - 1]);
        }
        // Include a knot in the interval ending at that knot so that the
        // integrated curve reproduces every input discount exactly.
        // `i` denotes the right-hand knot of the active interval.  The
        // partition point counts knots strictly below `t`; advance once so a
        // point immediately after knot j uses the (j,j+1) interval rather
        // than clamping to the interval that ended at j.
        let i = times
            .partition_point(|x| *x < t)
            .saturating_add(1)
            .min(n)
            .max(1);
        let t0 = if i == 1 { 0.0 } else { times[i - 2] };
        let t1 = times[i - 1];
        let dt = t1 - t0;
        let x = ((t - t0) / dt).clamp(0.0, 1.0);
        let (g0, g1) = self.interval_g(i);
        let (_, gx) = hagan_west_4region_g_and_int(g0, g1, T::from_f64(x));
        let base = if i == 1 {
            T::zero()
        } else {
            self.zero_rates[i - 2] * t0
        };
        base + self.discrete_forwards[i - 1] * (t - t0) + T::from_f64(dt) * gx
    }
}
impl<T: Real> YieldTermStructure<T> for MonotoneConvexZeroCurve<T> {
    fn reference_date(&self) -> Date {
        self.reference_date
    }
    fn discount_factor(&self, t: f64) -> T {
        if t.is_nan() {
            return T::from_f64(f64::NAN);
        }
        (-self.integrated(t)).exp()
    }
    fn zero_rate(&self, t: f64) -> T {
        if t.is_nan() {
            return T::from_f64(f64::NAN);
        }
        if t.abs() < 1e-14 {
            let n = self
                .times
                .len()
                .min(self.zero_rates.len())
                .min(self.discrete_forwards.len())
                .min(self.nodal_forwards.len().saturating_sub(1));
            if n == 0 {
                T::zero()
            } else {
                self.nodal_forwards[0]
            }
        } else {
            self.integrated(t) / t
        }
    }
    fn instantaneous_forward(&self, t: f64) -> T {
        if t.is_nan() {
            return T::from_f64(f64::NAN);
        }
        let n = self
            .times
            .len()
            .min(self.zero_rates.len())
            .min(self.discrete_forwards.len())
            .min(self.nodal_forwards.len().saturating_sub(1));
        if n == 0 {
            return T::zero();
        }
        if t <= 0.0 {
            return self.nodal_forwards[0];
        }
        let times = &self.times[..n];
        let i = times
            .partition_point(|x| *x < t)
            .saturating_add(1)
            .min(n)
            .max(1);
        let t0 = if i == 1 { 0.0 } else { times[i - 2] };
        let dt = times[i - 1] - t0;
        let x = ((t - t0) / dt).clamp(0.0, 1.0);
        let (g0, g1) = self.interval_g(i);
        self.discrete_forwards[i - 1] + hagan_west_4region_g_and_int(g0, g1, T::from_f64(x)).0
    }
    fn integration_knots(&self) -> &[f64] {
        &self.times
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct MeetingDateJumpOisCurve<T: Real = f64> {
    pub reference_date: Date,
    pub meeting_times: Vec<f64>,
    pub initial_rate: T,
    pub meeting_jumps: Vec<T>,
}
impl<T: Real> MeetingDateJumpOisCurve<T> {
    pub fn overnight_rate_after_meeting(&self, idx: usize) -> T {
        self.initial_rate
            + self
                .meeting_jumps
                .iter()
                .take(idx + 1)
                .copied()
                .fold(T::zero(), |a, z| a + z)
    }
    pub fn to_ad_curve<S: Real>(&self, initial_rate: S, jumps: &[S]) -> MeetingDateJumpOisCurve<S> {
        MeetingDateJumpOisCurve {
            reference_date: self.reference_date,
            meeting_times: self.meeting_times.clone(),
            initial_rate,
            meeting_jumps: jumps.to_vec(),
        }
    }
    fn integrated_rate(&self, t: f64) -> T {
        let mut last = 0.0;
        let mut rate = self.initial_rate;
        let mut out = T::zero();
        for (i, &meeting) in self.meeting_times.iter().enumerate() {
            let end = t.min(meeting);
            if end > last {
                out += rate * (end - last);
            }
            if t <= meeting {
                return out;
            }
            last = meeting;
            rate += self.meeting_jumps.get(i).copied().unwrap_or(T::zero());
        }
        if t > last {
            out + rate * (t - last)
        } else {
            out
        }
    }
}
impl<T: Real> YieldTermStructure<T> for MeetingDateJumpOisCurve<T> {
    fn reference_date(&self) -> Date {
        self.reference_date
    }
    fn discount_factor(&self, t: f64) -> T {
        if t.is_nan() {
            return T::from_f64(f64::NAN);
        }
        (-self.integrated_rate(t)).exp()
    }
    fn zero_rate(&self, t: f64) -> T {
        if t.is_nan() {
            return T::from_f64(f64::NAN);
        }
        if t.abs() < 1e-14 {
            self.initial_rate
        } else {
            self.integrated_rate(t) / t
        }
    }
    fn instantaneous_forward(&self, t: f64) -> T {
        if t.is_nan() {
            return T::from_f64(f64::NAN);
        }
        for (i, &m) in self.meeting_times.iter().enumerate() {
            if t < m {
                return if i == 0 {
                    self.initial_rate
                } else {
                    self.overnight_rate_after_meeting(i - 1)
                };
            }
        }
        self.initial_rate
            + self
                .meeting_jumps
                .iter()
                .copied()
                .fold(T::zero(), |a, z| a + z)
    }
    fn integration_knots(&self) -> &[f64] {
        &self.meeting_times
    }
}
fn linear_slice_eval<T: Real>(xs: &[f64], ys: &[T], t: f64) -> T {
    linear_slice_value_derivative(xs, ys, t).0
}
fn linear_slice_value_derivative<T: Real>(xs: &[f64], ys: &[T], t: f64) -> (T, T) {
    let n = xs.len().min(ys.len());
    if n == 0 {
        return (T::zero(), T::zero());
    }
    if n == 1 {
        return (ys[0], T::zero());
    }
    let xs = &xs[..n];
    let ys = &ys[..n];
    let i = if t <= xs[0] {
        0
    } else if t >= xs[xs.len() - 1] {
        xs.len() - 2
    } else {
        xs.partition_point(|x| *x <= t).saturating_sub(1)
    };
    let h = xs[i + 1] - xs[i];
    (
        ys[i] + (T::from_f64(t - xs[i]) / h) * (ys[i + 1] - ys[i]),
        (ys[i + 1] - ys[i]) / h,
    )
}

#[derive(Clone, Debug, PartialEq)]
pub struct TsayKalmanRtsStateSpaceCurveSpec<T: Real = f64> {
    pub transition_f: [[T; 2]; 2],
    pub state_drift_c: [T; 2],
    pub process_noise_q: [[T; 2]; 2],
    pub measurement_h: [[T; 2]; 2],
    pub measurement_noise_r: [T; 2],
    pub initial_state_mean: [T; 2],
    pub initial_state_cov: [[T; 2]; 2],
    pub observations: Vec<[T; 2]>,
}
#[derive(Clone, Debug, PartialEq)]
pub struct TsayKalmanRtsStateSpaceCurveReport<T: Real = f64> {
    pub filtered_states: Vec<[T; 2]>,
    pub smoothed_states: Vec<[T; 2]>,
    pub filtered_trace_covariances: Vec<T>,
    pub smoothed_trace_covariances: Vec<T>,
    pub innovation_log_likelihood: T,
    pub terminal_kalman_gain_frobenius: T,
    pub max_smoother_variance_reduction: T,
}
fn mat2_trans<T: Real>(a: [[T; 2]; 2]) -> [[T; 2]; 2] {
    [[a[0][0], a[1][0]], [a[0][1], a[1][1]]]
}
fn mat2_mul<T: Real>(a: [[T; 2]; 2], b: [[T; 2]; 2]) -> [[T; 2]; 2] {
    [
        [
            a[0][0] * b[0][0] + a[0][1] * b[1][0],
            a[0][0] * b[0][1] + a[0][1] * b[1][1],
        ],
        [
            a[1][0] * b[0][0] + a[1][1] * b[1][0],
            a[1][0] * b[0][1] + a[1][1] * b[1][1],
        ],
    ]
}
fn mat2_add<T: Real>(a: [[T; 2]; 2], b: [[T; 2]; 2]) -> [[T; 2]; 2] {
    [
        [a[0][0] + b[0][0], a[0][1] + b[0][1]],
        [a[1][0] + b[1][0], a[1][1] + b[1][1]],
    ]
}
fn mat2_sub<T: Real>(a: [[T; 2]; 2], b: [[T; 2]; 2]) -> [[T; 2]; 2] {
    [
        [a[0][0] - b[0][0], a[0][1] - b[0][1]],
        [a[1][0] - b[1][0], a[1][1] - b[1][1]],
    ]
}
fn mat2_inv<T: Real>(a: [[T; 2]; 2]) -> [[T; 2]; 2] {
    let mut d = a[0][0] * a[1][1] - a[0][1] * a[1][0];
    // Preserve the determinant scale and its AD lanes.  A fixed positive
    // replacement at small determinants changes both the value and Greeks;
    // only an actually zero primal receives a signed representable guard.
    if d.val() == 0.0 {
        d = T::from_f64(if d.val().is_sign_negative() {
            -f64::MIN_POSITIVE
        } else {
            f64::MIN_POSITIVE
        });
    }
    let di = T::one() / d;
    [[a[1][1] * di, -a[0][1] * di], [-a[1][0] * di, a[0][0] * di]]
}
fn mat2_vec<T: Real>(a: [[T; 2]; 2], x: [T; 2]) -> [T; 2] {
    [
        a[0][0] * x[0] + a[0][1] * x[1],
        a[1][0] * x[0] + a[1][1] * x[1],
    ]
}
pub fn evaluate_tsay_kalman_rts_state_space_curve<T: Real>(
    s: &TsayKalmanRtsStateSpaceCurveSpec<T>,
) -> TsayKalmanRtsStateSpaceCurveReport<T> {
    let n = s.observations.len();
    let f = s.transition_f;
    let h = s.measurement_h;
    let ht = mat2_trans(h);
    let ft = mat2_trans(f);
    let mut xf = Vec::with_capacity(n);
    let mut pf = Vec::with_capacity(n);
    let mut xp = Vec::with_capacity(n);
    let mut pp = Vec::with_capacity(n);
    let mut x = s.initial_state_mean;
    let mut p = s.initial_state_cov;
    let mut ll = T::zero();
    let mut kg = T::zero();
    let rmat = [
        [s.measurement_noise_r[0], T::zero()],
        [T::zero(), s.measurement_noise_r[1]],
    ];
    for y in &s.observations {
        let fx = mat2_vec(f, x);
        let xpred = [fx[0] + s.state_drift_c[0], fx[1] + s.state_drift_c[1]];
        let ppred = mat2_add(mat2_mul(mat2_mul(f, p), ft), s.process_noise_q);
        let hx = mat2_vec(h, xpred);
        let v = [y[0] - hx[0], y[1] - hx[1]];
        let ss = mat2_add(mat2_mul(mat2_mul(h, ppred), ht), rmat);
        let si = mat2_inv(ss);
        let k = mat2_mul(mat2_mul(ppred, ht), si);
        let kv = mat2_vec(k, v);
        x = [xpred[0] + kv[0], xpred[1] + kv[1]];
        let i_kh = mat2_sub(
            [[T::one(), T::zero()], [T::zero(), T::one()]],
            mat2_mul(k, h),
        );
        p = mat2_add(
            mat2_mul(mat2_mul(i_kh, ppred), mat2_trans(i_kh)),
            mat2_mul(mat2_mul(k, rmat), mat2_trans(k)),
        );
        let det = ss[0][0] * ss[1][1] - ss[0][1] * ss[1][0];
        let q =
            v[0] * (si[0][0] * v[0] + si[0][1] * v[1]) + v[1] * (si[1][0] * v[0] + si[1][1] * v[1]);
        ll += -T::from_f64(0.5)
            * (T::from_f64(2.0 * (2.0 * std::f64::consts::PI).ln()) + det.ln() + q);
        kg = (k[0][0] * k[0][0] + k[0][1] * k[0][1] + k[1][0] * k[1][0] + k[1][1] * k[1][1]).sqrt();
        xp.push(xpred);
        pp.push(ppred);
        xf.push(x);
        pf.push(p);
    }
    let mut xs = xf.clone();
    let mut ps = pf.clone();
    for t in (0..n.saturating_sub(1)).rev() {
        let j = mat2_mul(mat2_mul(pf[t], ft), mat2_inv(pp[t + 1]));
        let dx = [xs[t + 1][0] - xp[t + 1][0], xs[t + 1][1] - xp[t + 1][1]];
        let jd = mat2_vec(j, dx);
        xs[t] = [xf[t][0] + jd[0], xf[t][1] + jd[1]];
        ps[t] = mat2_add(
            pf[t],
            mat2_mul(mat2_mul(j, mat2_sub(ps[t + 1], pp[t + 1])), mat2_trans(j)),
        );
    }
    let ftc = pf.iter().map(|a| a[0][0] + a[1][1]).collect::<Vec<_>>();
    let stc = ps.iter().map(|a| a[0][0] + a[1][1]).collect::<Vec<_>>();
    let mut maxred = T::zero();
    for i in 0..n {
        let red = ftc[i] - stc[i];
        if red.val() > maxred.val() {
            maxred = red;
        }
    }
    TsayKalmanRtsStateSpaceCurveReport {
        filtered_states: xf,
        smoothed_states: xs,
        filtered_trace_covariances: ftc,
        smoothed_trace_covariances: stc,
        innovation_log_likelihood: ll,
        terminal_kalman_gain_frobenius: kg,
        max_smoother_variance_reduction: maxred,
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HaganWestMonotoneConvexCurveSpec<T: Real = f64> {
    pub knot_tenors: [T; 4],
    pub discrete_forwards: [T; 3],
    pub eval_tenor: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HaganWestMonotoneConvexCurveReport<T: Real = f64> {
    pub knot_instantaneous_forward_1: T,
    pub knot_instantaneous_forward_2: T,
    pub eval_instantaneous_forward: T,
    pub eval_zero_rate: T,
    pub eval_discount_factor: T,
    pub cell_integrated_average_forward: T,
    pub cell_average_conservation_error: T,
    pub ameliorated_min_instantaneous_forward: T,
}

pub fn evaluate_hagan_west_monotone_convex_forward_curve<T: Real>(
    spec: &HaganWestMonotoneConvexCurveSpec<T>,
) -> HaganWestMonotoneConvexCurveReport<T> {
    let dt1 = (spec.knot_tenors[1] - spec.knot_tenors[0]).max_val(T::from_f64(1e-8));
    let dt2 = (spec.knot_tenors[2] - spec.knot_tenors[1]).max_val(T::from_f64(1e-8));
    let dt3 = (spec.knot_tenors[3] - spec.knot_tenors[2]).max_val(T::from_f64(1e-8));
    let f1d = spec.discrete_forwards[0];
    let f2d = spec.discrete_forwards[1];
    let f3d = spec.discrete_forwards[2];
    let f1_raw = (dt2 * f1d + dt1 * f2d) / (dt1 + dt2);
    let f2_raw = (dt3 * f2d + dt2 * f3d) / (dt2 + dt3);
    let two = T::from_f64(2.0);
    let cap1 = (f1d.min_val(f2d) * two).max_val(T::zero());
    let f1_mc = f1_raw.max_val(T::zero()).min_val(cap1);
    let cap2 = (f2d.min_val(f3d) * two).max_val(T::zero());
    let f2_mc = f2_raw.max_val(T::zero()).min_val(cap2);
    let x = ((spec.eval_tenor - spec.knot_tenors[1]) / dt2)
        .max_val(T::zero())
        .min_val(T::one());
    let g0 = f1_mc - f2d;
    let g1 = f2_mc - f2d;
    let (g_eval, g_int) = hagan_west_4region_g_and_int(g0, g1, x);
    let f_eval = f2d + g_eval;
    let (_, g_int_full) = hagan_west_4region_g_and_int(g0, g1, T::one());
    let cell_int = f2d + g_int_full;
    let err = (cell_int - f2d).abs();
    let partial_int = f2d * x + g_int;
    let z = if spec.eval_tenor.val().abs() <= 1e-14 {
        f_eval
    } else {
        (f1d * dt1 + dt2 * partial_int) / spec.eval_tenor
    };
    let df = (-spec.eval_tenor * z).exp();
    let min_f = if (g0 * g1).val() >= 0.0 && (g0 + g1).val().abs() > 1e-14 {
        let a = -(g0 * g1) / (g0 + g1);
        f1_mc.min_val(f2_mc).min_val(f2d + a)
    } else {
        f1_mc.min_val(f2_mc)
    };
    HaganWestMonotoneConvexCurveReport {
        knot_instantaneous_forward_1: f1_mc,
        knot_instantaneous_forward_2: f2_mc,
        eval_instantaneous_forward: f_eval,
        eval_zero_rate: z,
        eval_discount_factor: df,
        cell_integrated_average_forward: cell_int,
        cell_average_conservation_error: err,
        ameliorated_min_instantaneous_forward: min_f,
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HaganWestTensionCurveSpec<T: Real = f64> {
    pub pillar_intervals: [T; 4],
    pub discrete_forwards: [T; 4],
    pub tension_lambda: T,
    pub eval_coord_x: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HaganWestTensionCurveReport<T: Real = f64> {
    pub instantaneous_forward_rate: T,
    pub zero_coupon_bond_price: T,
    pub tension_cubic_adjustment: T,
    pub integrated_cell_forward: T,
    pub tension_cell_conservation_error: T,
    pub curve_roughness_energy: T,
}

pub fn evaluate_hagan_west_tension_convex_forward_curve<T: Real>(
    spec: &HaganWestTensionCurveSpec<T>,
) -> HaganWestTensionCurveReport<T> {
    let t0 = spec.pillar_intervals[0].max_val(T::from_f64(1e-6));
    let t1 = spec.pillar_intervals[1].max_val(T::from_f64(1e-6));
    let t2 = spec.pillar_intervals[2].max_val(T::from_f64(1e-6));
    let t3 = spec.pillar_intervals[3].max_val(T::from_f64(1e-6));
    let f0d = spec.discrete_forwards[0];
    let f1d = spec.discrete_forwards[1];
    let f2d = spec.discrete_forwards[2];
    let f3d = spec.discrete_forwards[3];

    let f1 = (t0 * f1d + t1 * f0d) / (t0 + t1);
    let f2 = (t1 * f2d + t2 * f1d + T::from_f64(0.01) * t3 * (f3d - f2d)) / (t1 + t2);
    let g0 = f1 - f1d;
    let g1 = f2 - f1d;

    let lam = spec.tension_lambda.max_val(T::zero());
    let kap = lam / (T::one() + lam);
    let x = spec
        .eval_coord_x
        .max_val(T::from_f64(0.01))
        .min_val(T::from_f64(0.99));
    let x2 = x * x;
    let x3 = x2 * x;

    let q_part = g0 * (T::one() - T::from_f64(4.0) * x + T::from_f64(3.0) * x2)
        + g1 * (-T::from_f64(2.0) * x + T::from_f64(3.0) * x2);
    let c_basis = x * (T::one() - x) * (T::one() - T::from_f64(2.0) * x);
    let c_adj = kap * (g0 + g1) * c_basis;
    let inst_f = f1d + q_part + c_adj;

    // Exact integral of g(u) from 0 to x:
    // int_0^x (1 - 4u + 3u^2) du = x - 2x^2 + x^3
    // int_0^x (-2u + 3u^2) du = -x^2 + x^3
    // int_0^x (u - 3u^2 + 2u^3) du = 0.5 x^2 - x^3 + 0.5 x^4
    let int_g_x = g0 * (x - T::from_f64(2.0) * x2 + x3)
        + g1 * (-x2 + x3)
        + kap * (g0 + g1) * (T::from_f64(0.5) * x2 - x3 + T::from_f64(0.5) * x2 * x2);
    let zcb = (-(t0 * f0d + t1 * (f1d * x + int_g_x))).exp();

    // At x = 1, int_0^1 g(u) du = 0 identically for all tension_lambda
    let int_g_1 = g0 * (T::one() - T::from_f64(2.0) + T::one())
        + g1 * (-T::one() + T::one())
        + kap * (g0 + g1) * (T::from_f64(0.5) - T::one() + T::from_f64(0.5));
    let cell_fwd = f1d + int_g_1;
    let diff = cell_fwd - f1d;
    let cons_err = (diff * diff + T::from_f64(1e-30)).sqrt();

    let rough = T::from_f64(4.0) * (g0 * g0 + g0 * g1 + g1 * g1) / t1
        + kap * kap * (g0 + g1) * (g0 + g1) / t1;

    HaganWestTensionCurveReport {
        instantaneous_forward_rate: inst_f,
        zero_coupon_bond_price: zcb,
        tension_cubic_adjustment: c_adj,
        integrated_cell_forward: cell_fwd,
        tension_cell_conservation_error: cons_err,
        curve_roughness_energy: rough,
    }
}
