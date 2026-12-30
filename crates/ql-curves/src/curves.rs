use nalgebra::{DMatrix, DVector};
use ql_ad::{Dual, Jet2Term, Real, ScaledJetCoeff, TapeScope};
use ql_math::sample_moments::{OrderedRiskSum, OrderedSum};
use ql_math::scaled_math::{log_ratio, scaled_exp, scaled_ln, scaled_ln_1p};
use ql_math::{Interpolator1D, LinearInterpolator, MonotoneCubicInterpolator};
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

/// Kernel ridge discount fit using the [Filipović–Pelger–Ye cash-flow
/// representation](https://ethz.ch/content/dam/ethz/special-interest/math/risklab-dam/documents/risk-day/risk-day-2021/Filipovic.pdf#page=12).
///
/// The local kernel combines damped Brownian and integrated Brownian
/// covariances. For `l = min(t, u)` and `h = max(t, u)`, it is
/// `exp(-α(t+u)) [l + α² l² (h/2 − l/6)]`. The fitted discount tends
/// to one at long horizons. Instantaneous forwards can jump at cash-flow
/// dates, where the report uses the left derivative.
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
        let (before, tail) = rows.split_at_mut(i);
        let (piv, after) = tail.split_first_mut().unwrap();
        for value in &mut piv[i + 1..] {
            *value /= d;
        }
        for row in before.iter_mut().chain(after) {
            let f = row[i];
            for j in i + 1..row.len() {
                row[j] -= f * piv[j];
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
// K(t,u)/t and the left derivative of K with respect to t. At a tie
// min and max must select different operands, including in the AD lanes.
fn rkhs_kernel_rate_and_dt<T: Real>(t: T, u: T, alpha: T) -> (T, T) {
    let (a, b) = (alpha * t, alpha * u);
    let e = (-a - b).exp();
    let (lo, hi, weight, dcore) = if t.val() <= u.val() {
        (a, b, T::one(), T::one() + a * (b - a * 0.5))
    } else {
        (b, a, u / t, b * b * 0.5)
    };
    let rate = e * (T::one() + lo * (hi * 0.5 - lo / 6.)) * weight;
    (rate, e * dcore - a * rate)
}

/// BCBS d368/d582 six-scenario IRRBB for a single currency.
/// Supply already slotted repricing cash flows, including deposit behaviour.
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
    /// Liability rate pass-through for the one-year NII estimate only.
    pub pass_through_deposit_beta: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BcbsD368SixScenarioIrrbbReport<T: Real = f64> {
    pub baseline_eve: T,
    /// Signed changes from baseline in SRP31.90 scenario order. Losses are negative.
    pub scenario_delta_eves: [T; 6],
    pub worst_case_delta_eveloss: T,
    pub worst_scenario_index: usize,
    pub parallel_up_delta_nii_1y: T,
    pub parallel_down_delta_nii_1y: T,
    pub steepener_delta_eve: T,
    pub flattener_delta_eve: T,
    pub supervisory_outlier_ratio_tier1: T,
}

// Keep the signed cash and its sensitivities representable when the
// exponential alone is outside the normal range.
pub(crate) fn weighted_exp<T: Real>(cash: T, exponent: T) -> T {
    if exponent.val().abs() < 700. || T::has_nested_derivatives() {
        return cash * exponent.exp();
    }
    let df = ScaledJetCoeff::from_log_product(1., exponent.val());
    let pv = df * cash.val();
    T::lift_jet2(
        &[cash, exponent],
        pv.to_f64(),
        &Jet2Term {
            grad: [df, pv],
            hess: [[ScaledJetCoeff::ZERO, df], [df, pv]],
        },
    )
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
    let mut base = OrderedRiskSum::default();
    let mut net_1y = OrderedRiskSum::default();
    let rp = s.parallel_shock_bps * 1e-4;
    let rs = s.short_shock_bps * 1e-4;
    let rl = s.long_shock_bps * 1e-4;
    let mut deltas: [_; 6] = std::array::from_fn(|_| OrderedRiskSum::default());
    for i in 0..n {
        let t = s.bucket_midpoints_years[i];
        let asset = s.asset_repricing_cashflows[i];
        let liability = s.liability_repricing_cashflows[i];
        let rate = s.baseline_zero_rates[i];

        // SRP31.129 nets the supplied repricing flows before discounting.
        let cf = asset - liability;
        let present = weighted_exp(cf, -rate * t);
        base.add(present);
        if t.val() < 1.0 {
            net_1y.add((T::one() - t) * (-beta).mul_add(liability, asset));
        }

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
                delta.add(-weighted_exp(cf, -(rate + shock) * t) * step.exp_m1());
            } else {
                delta.add(present * (-step).exp_m1());
            }
        }
    }
    let deltas = deltas.map(|d| d.value());
    let net_1y = net_1y.value();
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
        baseline_eve: base.value(),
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
fn ordered<T: Real>(terms: impl Iterator<Item = T>) -> T {
    let mut sum = OrderedSum::default();
    for x in terms {
        sum.add(x);
    }
    sum.value()
}

fn calibrate_rkhs<T: Real>(
    s: &FilipovicRkhsYieldCurveSpec<T>,
) -> Result<FilipovicRkhsYieldCurveReport<T>, String> {
    let n = s.cashflow_times.len();
    let m = s.instrument_cashflow_matrix.len();
    let alpha = s.decay_alpha;
    // Before forming C K Cᵀ, remove extreme cash units by a diagonal
    // change of variables. Scale both sides of the ridge term as well.
    let ridge = s.ridge_penalty_lambda;
    let units: Vec<_> = s
        .instrument_cashflow_matrix
        .iter()
        .map(|row| {
            let size = row
                .iter()
                .map(|x| x.val().abs())
                .fold(ridge.val().sqrt(), f64::max);
            if size == 0. || (1e-100..=1e100).contains(&size) {
                1.
            } else {
                f64::from_bits(size.to_bits() & f64::INFINITY.to_bits()).max(f64::MIN_POSITIVE)
            }
        })
        .collect();
    // A zero amount with a live lane is part of the linear system.
    let cash: Vec<Vec<_>> = s
        .instrument_cashflow_matrix
        .iter()
        .zip(&units)
        .map(|(row, &unit)| {
            row.iter()
                .enumerate()
                .filter(|&(_, x)| x.val() != 0. || x.has_nonzero_derivative_lanes())
                .map(|(j, &x)| (j, if unit == 1. { x } else { x / unit }))
                .collect()
        })
        .collect();
    let value = |i: usize, v: &[T]| ordered(cash[i].iter().map(|&(j, x)| x * v[j]));
    let dot = |a: &[T], b: &[T]| ordered(a.iter().zip(b).map(|(&x, &y)| x * y));
    let mut k = vec![vec![T::zero(); n]; n];
    for i in 0..n {
        for j in i..n {
            let t = s.cashflow_times[i];
            let u = s.cashflow_times[j];
            let z = rkhs_kernel_rate_and_dt(t, u, alpha).0 * t;
            k[i][j] = z;
            k[j][i] = z;
        }
    }
    let mut a = vec![vec![T::zero(); m]; m];
    let mut y = vec![T::zero(); m];
    let mut ck = vec![T::zero(); n];
    for i in 0..m {
        let price = s.instrument_dirty_prices[i] / units[i];
        y[i] = ordered(std::iter::once(price).chain(cash[i].iter().map(|&(_, x)| -x)));
        for q in 0..n {
            ck[q] = value(i, &k[q]);
        }
        for j in i..m {
            let z = value(j, &ck);
            a[i][j] = z;
            a[j][i] = z;
        }
        a[i][i] += (ridge / units[i]) / units[i];
    }
    let solutions = solve_dense_curves(&a, &y)?;
    let represent = |v: &[T]| {
        let mut weights = vec![OrderedSum::default(); n];
        for (row, &x) in cash.iter().zip(v) {
            for &(j, c) in row {
                weights[j].add(c * x);
            }
        }
        weights.into_iter().map(|w| w.value()).collect::<Vec<_>>()
    };
    let w = represent(&solutions[0]);
    let changes: Vec<_> = k.iter().map(|row| dot(row, &w)).collect();
    let norm = dot(&w, &changes);
    let mut p_vec: Vec<_> = changes.iter().map(|&d| T::one() + d).collect();
    // With no ridge a single-payment row fixes its own discount exactly.
    // Avoid magnifying cancellation by the unit of an unrelated quote.
    let mut fixed = Vec::new();
    if ridge.val() == 0. && !ridge.has_nonzero_derivative_lanes() {
        for (i, row) in cash.iter().enumerate() {
            if let &[(j, _)] = row.as_slice() {
                p_vec[j] = s.instrument_dirty_prices[i] / s.instrument_cashflow_matrix[i][j];
                fixed.push((i, j));
            }
        }
    }
    let beta: Vec<_> = solutions[0]
        .iter()
        .zip(&units)
        .map(|(&x, &unit)| x / unit)
        .collect();
    // Check the fit independently. Then use P - C D = λβ to keep a
    // small residual and its derivatives in the original quote units.
    let mut fitted = Vec::with_capacity(m);
    for (i, &price) in s.instrument_dirty_prices.iter().enumerate() {
        let residual = ridge * beta[i];
        let model = price - residual;
        let terms = || cash[i].iter().map(|&(j, x)| x.val() * p_vec[j].val());
        let mark = ordered(terms());
        let size = terms().map(f64::abs).sum::<f64>() + price.val().abs() / units[i];
        if !mark.is_finite()
            || (mark - model.val() / units[i]).abs() > 1e-10 * size.max(f64::MIN_POSITIVE)
        {
            return Err("RKHS fitted price residual exceeds tolerance".into());
        }
        fitted.push(if model.val().abs() < 1e-8 * price.val().abs() {
            value(i, &p_vec) * units[i]
        } else {
            model
        });
    }
    let peak = beta.iter().map(|b| b.val().abs()).fold(0., f64::max);
    let scale = if peak > 0. && !(1e-120..=1e120).contains(&peak) {
        peak
    } else {
        1.
    };
    let err = beta.iter().fold(T::zero(), |acc, &b| {
        let scaled = b / scale;
        acc + scaled * scaled
    });
    let rmse = (err / m as f64).sqrt() * (ridge * scale) * 1e4;
    let mut qd = Vec::with_capacity(s.query_times.len());
    let mut qr = Vec::with_capacity(s.query_times.len());
    let mut qf = Vec::with_capacity(s.query_times.len());
    let mut jac = vec![vec![T::zero(); m]; s.query_times.len()];
    let mut kval = vec![T::zero(); n];
    let mut cta = Vec::new();
    for (qi, &t) in s.query_times.iter().enumerate() {
        let mut dp = OrderedSum::default();
        for j in 0..n {
            let (kv, dk) = rkhs_kernel_rate_and_dt(t, s.cashflow_times[j], alpha);
            kval[j] = kv;
            dp.add(w[j] * dk);
        }
        if let Some(&(i, j)) = fixed.iter().find(|&&(_, j)| {
            let u = s.cashflow_times[j];
            t.shares_recorded_node(&u)
                || (t.val() == u.val()
                    && !t.has_nonzero_derivative_lanes()
                    && !u.has_nonzero_derivative_lanes())
        }) {
            let p = p_vec[j];
            qd.push(p);
            qr.push(-p.ln() / t);
            qf.push(-dp.value() / p);
            jac[qi][i] = -(T::one() / s.instrument_dirty_prices[i]) / t;
            continue;
        }
        if cta.is_empty() {
            cta = solutions[1..].iter().map(|sol| represent(sol)).collect();
        }
        // Keep the short-end rate and its Jacobian when D rounds to one.
        let rate = dot(&w, &kval);
        let change = rate * t;
        let p = T::one() + change;
        qd.push(p);
        qr.push(if t.val() < 1e-100 {
            -rate * ql_math::ou_moments::log_ratio(change)
        } else {
            -change.ln_1p() / t
        });
        qf.push(-dp.value() / p);
        for col in 0..m {
            jac[qi][col] = -dot(&kval, &cta[col]) / p / units[col];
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
        if !report.pricing_rmse_bps.all_lanes_finite()
            || !report.rkhs_smoothness_norm_squared.all_lanes_finite()
            || report
                .fitted_instrument_prices
                .iter()
                .chain(&report.dual_representer_weights_beta)
                .chain(&report.query_discount_factors)
                .chain(&report.query_zero_rates)
                .chain(&report.query_instantaneous_forwards)
                .chain(report.quote_to_zero_rate_jacobian.iter().flatten())
                .any(|x| !x.all_lanes_finite())
        {
            return Err("RKHS calibration produced non-finite values".into());
        }
        Ok(report)
    })
}

/// Year fraction for a term structure lookup. The reference date always maps
/// to time zero. For coupon accruals use [`DayCounter::year_fraction`] directly
/// so conventions that include the end date retain their full accrual.
#[inline]
pub fn curve_time(dc: &DayCounter, reference: Date, date: Date) -> f64 {
    if reference == date {
        0.
    } else {
        dc.year_fraction(reference, date, None, None)
    }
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
    /// A single continuously compounded quote, when it defines the entire curve.
    /// Distinct discount nodes can imply equal rounded zero rates and must
    /// retain their own quoted levels.
    fn flat_zero_rate(&self) -> Option<T> {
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
        let t1 = curve_time(&dc, self.reference_date(), d1);
        let t2 = curve_time(&dc, self.reference_date(), d2);
        let tau = dc.year_fraction(d1, d2, None, None);
        if d1 == d2 || tau.abs() < 1e-14 {
            return self.instantaneous_forward(t1);
        }
        let d0 = self.discount_factor(t1);
        let d1 = self.discount_factor(t2);
        discount_growth(self, t1, d0, t2, d1) / tau
    }
}

pub(crate) fn regular_discount<T: Real>(d: T) -> bool {
    d.val().is_normal() && d.all_lanes_finite()
}

pub(crate) fn log_discount_at<T: Real>(
    curve: &(impl YieldTermStructure<T> + ?Sized),
    t: f64,
    df: T,
) -> T {
    // Recover lost range or sensitivities only if the zero rate reproduces the quoted discount.
    if !regular_discount(df) && df.val() >= 0. {
        let log_df = -curve.zero_rate(t) * t;
        if log_df.all_lanes_finite() && log_df.val().exp() == df.val() {
            return log_df;
        }
    }
    df.ln()
}

pub(crate) fn near_unit_discounts<T: Real>(d0: T, d1: T) -> bool {
    (d0.val() - 1.).abs().max((d1.val() - 1.).abs()) <= f64::EPSILON.sqrt()
}

/// Return ln(D(start)/D(end)) using discounts already obtained from `curve`.
/// The times use the curve's clock. Callers remain responsible for validating
/// dates and discounts in their own pricing convention.
pub fn log_discount_ratio<T: Real>(
    curve: &(impl YieldTermStructure<T> + ?Sized),
    start: f64,
    d0: T,
    end: f64,
    d1: T,
) -> T {
    let regular = regular_discount(d0) && regular_discount(d1);
    // Factor out the common flat carry before differencing either the
    // levels or their tangents. The log residuals retain independently
    // seeded discounts, including positive subnormal levels.
    if start != end
        && (!regular || (d0.val() - d1.val()).abs() <= f64::EPSILON.sqrt() * d1.val())
        && d0.val() > 0.
        && d1.val() > 0.
        && (regular || d0.all_lanes_finite() && d1.all_lanes_finite())
        && let Some(rate) = curve.flat_zero_rate()
        && (-rate.val() * start).exp() == d0.val()
        && (-rate.val() * end).exp() == d1.val()
    {
        let residual = |d: T, t: f64| {
            let level = (-rate * t).exp();
            ((d - level) / level).ln_1p()
        };
        return rate * (end - start) + residual(d0, start) - residual(d1, end);
    }
    if !regular {
        return log_discount_at(curve, start, d0) - log_discount_at(curve, end, d1);
    }
    let growth = log_ratio(d0, d1);
    if start == end || !near_unit_discounts(d0, d1) {
        return growth;
    }
    // A sub-ulp yield can disappear from the discount levels. Recover
    // the primal only if both zero rates reproduce the quoted discounts.
    // Keep the actual discount jets, including independent node seeds.
    let precise = TapeScope::probe(|| {
        let rate = |t| {
            if t == 0. {
                0.
            } else {
                curve.zero_rate(t).val()
            }
        };
        let (a, b) = (rate(start), rate(end));
        if (-a * start).exp() == d0.val() && (-b * end).exp() == d1.val() {
            (b - a).mul_add(end, a * (end - start))
        } else {
            growth.val()
        }
    });
    if precise == growth.val() {
        growth
    } else {
        T::from_f64(precise) + (growth - growth.val())
    }
}

/// Unannualized simple accrual `D(start)/D(end) − 1` from curve discounts.
/// As in [`log_discount_ratio`], supply times on the curve's clock. Divide
/// by the index accrual fraction separately if a rate is required.
pub fn discount_growth<T: Real>(
    curve: &(impl YieldTermStructure<T> + ?Sized),
    start: f64,
    d0: T,
    end: f64,
    d1: T,
) -> T {
    if !regular_discount(d0)
        || !regular_discount(d1)
        || near_unit_discounts(d0, d1)
        || (d0.val() - d1.val()).abs() <= f64::EPSILON.sqrt() * d1.val()
            && curve.flat_zero_rate().is_some()
    {
        log_discount_ratio(curve, start, d0, end, d1).exp_m1()
    } else if (d0.val() - d1.val()).abs() <= f64::EPSILON.sqrt() * d1.val() {
        (d0 - d1) / d1
    } else {
        d0 / d1 - T::one()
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
    fn flat_zero_rate(&self) -> Option<T> {
        Some(self.rate)
    }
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
    fn forward_rate(&self, d1: Date, d2: Date, dc: DayCounter) -> T {
        let tau = dc.year_fraction(d1, d2, None, None);
        if d1 == d2 || tau.abs() < 1e-14 {
            return self.instantaneous_forward(curve_time(&dc, self.reference_date, d1));
        }
        // On an additive clock the deposit period is exact even when
        // subtracting two distant discount times would lose precision.
        let dt = if dc.is_linear_in_days() {
            tau
        } else {
            curve_time(&dc, self.reference_date, d2) - curve_time(&dc, self.reference_date, d1)
        };
        (self.rate * dt).exp_m1() / tau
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

    pub(crate) fn frozen<S: Real>(&self) -> DiscountCurve<S> {
        DiscountCurve {
            reference_date: self.reference_date,
            times: self.times.clone(),
            discounts: self
                .discounts
                .iter()
                .map(|x| S::from_f64(x.val()))
                .collect(),
        }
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

    // The short end joins (0,1) to the first pillar. Internal ties
    // use the next interval and the last forward extrapolates flat.
    fn interval(&self, t: f64) -> Option<[(f64, T); 2]> {
        let n = self.times.len().min(self.discounts.len());
        let times = &self.times[..n];
        let first = *times.first()?;
        if n == 1 || t <= first {
            return Some([(0., T::one()), (first, self.discounts[0])]);
        }
        let i = times.partition_point(|&x| x <= t).clamp(1, n - 1);
        Some([
            (times[i - 1], self.discounts[i - 1]),
            (times[i], self.discounts[i]),
        ])
    }

    fn interpolate(&self, t: f64, as_zero: bool) -> T {
        let Some([(a, left), (b, right)]) = self.interval(t) else {
            return if as_zero { T::zero() } else { T::one() };
        };
        if t == a || t == b {
            let level = if t == a { left } else { right };
            return if as_zero { -level.ln() / t } else { level };
        }
        let close_to_unit_crossing = || {
            let (l, r) = (left.val(), right.val());
            let crosses = if t > b {
                (l < r && r < 1.) || (l > r && r > 1.)
            } else {
                (l < 1. && r > 1.) || (l > 1. && r < 1.)
            };
            if !crosses {
                return false;
            }
            let l = l.ln() * ((b - t) / (b - a));
            let r = r.ln() * ((t - a) / (b - a));
            (l + r).abs() <= f64::EPSILON.sqrt() * l.abs().max(r.abs())
        };
        if !T::has_nested_derivatives()
            && (left.val().min(right.val()) < 1e-120
                || left.val().max(right.val()) > 1e120
                || b - a < 1e-120
                || t > 1e120
                || close_to_unit_crossing())
            && left.val() > 0.
            && right.val() > 0.
            && t.is_finite()
        {
            return Self::scaled_interpolation([left, right], a, b, t, as_zero);
        }
        let log_df = if a == 0. {
            right.ln() * T::from_f64(t / b)
        } else if (right.val() - left.val()).abs() <= f64::EPSILON.sqrt() * left.val() {
            // Anchor almost-flat intervals in the original discount units
            // so extrapolation does not magnify rounding of each logarithm.
            let (origin, level) = if t - a < b - t { (a, left) } else { (b, right) };
            let change = log_ratio(right, left) * ((t - origin) / (b - a));
            if !as_zero && change.val().abs() < 0.5 {
                return level * change.exp();
            }
            level.ln() + change
        } else {
            let l = left.ln();
            let r = right.ln();
            // Near a unit terminal quote the whole zero rate can live
            // in the short distance back from the right endpoint.
            if t > b {
                r + (r - l) / (b - a) * T::from_f64(t - b)
            } else if b - t < 1e-5 * (b - a) {
                r + (r - l) * ((t - b) / (b - a))
            } else {
                l + (r - l) * ((t - a) / (b - a))
            }
        };
        if as_zero { -log_df / t } else { log_df.exp() }
    }

    // D = L^u R^v. Its Hessian may be finite even when the Hessian of
    // either log discount is not. Keep weights and powers scaled together.
    fn scaled_interpolation(levels: [T; 2], a: f64, b: f64, t: f64, as_zero: bool) -> T {
        let w = ScaledJetCoeff::from_f64;
        let [l, r] = levels.map(|d| w(d.val()));
        let h = w(b) - w(a);
        let (u, v) = ((w(b) - w(t)) / h, (w(t) - w(a)) / h);
        let log_df = if t > b {
            scaled_ln(r) - u * scaled_ln(r / l)
        } else if (levels[1].val() - levels[0].val()).abs() <= 0.5 * levels[0].val() {
            scaled_ln(l) + v * scaled_ln_1p((r - l) / l)
        } else {
            u * scaled_ln(l) + v * scaled_ln(r)
        };
        let (value, jet) = if as_zero {
            let z = ScaledJetCoeff::ZERO;
            let (u, v) = (-u / t, -v / t);
            (
                -log_df / t,
                Jet2Term {
                    grad: [u / l, v / r],
                    hess: [[-u / l / l, z], [z, -v / r / r]],
                },
            )
        } else {
            let df = scaled_exp(log_df);
            let p = df * u * v;
            let cross = p / l / r;
            (
                df,
                Jet2Term {
                    grad: [df * u / l, df * v / r],
                    hess: [[-p / l / l, cross], [cross, -p / r / r]],
                },
            )
        };
        T::lift_jet2(&levels, value.to_f64(), &jet)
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
        self.interpolate(t, false)
    }
    fn zero_rate(&self, t: f64) -> T {
        if t.is_nan() {
            return T::from_f64(f64::NAN);
        }
        if t >= 0.
            && let Some(&first) = self.times.first()
            && first > 0.
            && (t <= first || self.times.len().min(self.discounts.len()) == 1)
        {
            return self.instantaneous_forward(t);
        }
        if t <= 0. {
            return T::zero();
        }
        self.interpolate(t, true)
    }
    fn instantaneous_forward(&self, t: f64) -> T {
        if t.is_nan() {
            return T::from_f64(f64::NAN);
        }
        let Some([(a, left), (b, right)]) = self.interval(t) else {
            return T::zero();
        };
        -log_ratio(right, left) / (b - a)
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
    fn flat_zero_rate(&self) -> Option<T> {
        match self.zero_rates.as_slice() {
            [rate] => Some(*rate),
            _ => None,
        }
    }
    fn reference_date(&self) -> Date {
        self.reference_date
    }
    fn zero_rate(&self, t: f64) -> T {
        if t.is_nan() {
            return T::from_f64(f64::NAN);
        }
        linear_slice(&self.times, &self.zero_rates, t, 0.).0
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
        let (z, t_dz) = linear_slice(&self.times, &self.zero_rates, t, t);
        z + t_dz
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
/// Payments run forward from time zero with a short final coupon if needed.
/// The checked bootstrap rejects negative forwards when positivity is requested.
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

/// Annuity strictly before maturity and the accrual paid at maturity.
pub(crate) fn fixed_leg_parts<T: Real>(
    maturity: f64,
    freq: f64,
    mut discount: impl FnMut(usize, f64) -> T,
) -> (T, f64) {
    let preceding = ((maturity * freq).ceil() as usize).saturating_sub(1);
    let mut annuity = T::zero();
    for i in 0..preceding {
        annuity += discount(i, (i + 1) as f64 / freq) * (1.0 / freq);
    }
    (annuity, maturity - preceding as f64 / freq)
}

fn pillar_residual<T: Real>(
    curve: &MonotoneConvexZeroCurve<T>,
    k: usize,
    quote: T,
    freq: f64,
) -> T {
    let maturity = curve.times[k];
    let log_df = -curve.zero_rates[k] * maturity;
    let (annuity, last) = fixed_leg_parts(maturity, freq, |_, t| curve.discount_factor(t));
    log_df.exp_m1() + quote * (annuity + log_df.exp() * last)
}

fn eval_hagan_west_residuals_f64(
    curve: &mut MonotoneConvexZeroCurve<f64>,
    quotes_f64: &[f64],
    rates: &[f64],
    freq: f64,
    out: &mut [f64],
) {
    curve.update_rates_in_place(rates);
    for (k, slot) in out.iter_mut().enumerate() {
        *slot = pillar_residual(curve, k, quotes_f64[k], freq);
    }
}

fn eval_hagan_west_jacobian_f64(
    dual_curve: &mut MonotoneConvexZeroCurve<Dual<1>>,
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
            let val = pillar_residual(dual_curve, i, Dual::from_value(quotes_f64[i]), freq);
            if j == 0 {
                res[i] = val.val;
            }
            jac[(i, j)] = val.d[0];
        }
        dual_rates[j] = Dual::from_value(rates[j]);
    }
    (res, jac)
}

const HAGAN_WEST_FLAT_TOLERANCE: f64 = 1e-13;

fn hagan_west_quadratic<T: Real>(g0: T, g1: T, x: T) -> (T, T) {
    let g = g0 * (T::one() - x * 4.0 + x * x * 3.0) + g1 * (-x * 2.0 + x * x * 3.0);
    let g_int = x * (T::one() - x) * (g0 * (T::one() - x) - g1 * x);
    (g, g_int)
}

// Hagan and West (2006), equations 53–56. Compute both lengths directly
// so a very short last section survives a split that rounds to one.
fn hagan_west_extremum<T: Real>(g0: T, g1: T) -> (T, T, T) {
    let left_larger = g0.val().abs() >= g1.val().abs();
    let (small, big) = if left_larger { (g1, g0) } else { (g0, g1) };
    let ratio = small / big;
    let sum = T::one() + ratio;
    let (short, long) = (ratio / sum, T::one() / sum);
    let (left, right) = if left_larger {
        (short, long)
    } else {
        (long, short)
    };
    (left, right, -small / sum)
}

// Quadratic from an endpoint to a horizontal tangent. Its primitive is
// measured from the same endpoint, with opposite sign on the right.
fn hagan_west_section<T: Real>(end: T, level: T, width: T, x: T) -> (T, T) {
    if width.val() == 0. {
        return (end, end * x);
    }
    let u = x / width;
    let q = T::one() - u;
    let g = if u.val() < 0.5 {
        end + (level - end) * u * (T::from_f64(2.) - u)
    } else {
        level + (end - level) * q * q
    };
    (
        g,
        x * (level + (end - level) * ((T::one() + q + q * q) / 3.)),
    )
}

/// Exact four-region Hagan--West correction and its integral.  Region
/// selection is made from the primal values, while all arithmetic remains in
/// `T`, so Dual tangents are retained on every smooth branch.
pub fn hagan_west_4region_g_and_int<T: Real>(g0: T, g1: T, x: T) -> (T, T) {
    let x = x.max_val(T::zero()).min_val(T::one());
    let (a, b) = (g0.val(), g1.val());
    if a.abs().max(b.abs()) <= HAGAN_WEST_FLAT_TOLERANCE {
        return (T::zero(), T::zero());
    }
    let right_section = |level, width| {
        let (g, area) = hagan_west_section(g1, level, width, T::one() - x);
        (g, -area)
    };
    if a == 0. || b == 0. || a.is_sign_negative() == b.is_sign_negative() {
        let (left, right, level) = hagan_west_extremum(g0, g1);
        let on_left = if left.val() <= 0.5 {
            x.val() <= left.val()
        } else {
            1. - x.val() >= right.val()
        };
        if on_left && x.val() != 1. {
            hagan_west_section(g0, level, left, x)
        } else {
            right_section(level, right)
        }
    } else if b.abs() > 2. * a.abs() {
        let ratio = g0 / g1;
        let width = ratio * 3. / (ratio - 1.);
        if 1. - x.val() >= width.val() {
            (g0, g0 * x)
        } else {
            right_section(g0, width)
        }
    } else if a.abs() > 2. * b.abs() {
        let ratio = g1 / g0;
        let width = ratio * 3. / (ratio - 1.);
        if x.val() < width.val() {
            hagan_west_section(g0, g1, width, x)
        } else {
            (g1, g1 * (x - 1.))
        }
    } else {
        hagan_west_quadratic(g0, g1, x)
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
    // Solve in f64 by damped Newton and reuse the Dual<1> Jacobian for quote risk.
    let mut r_f64 = vec![0.0_f64; n];
    for k in 0..n {
        let t = spec.pillar_times[k];
        let s = quotes_f64[k];
        let (ann, last) = fixed_leg_parts(t, freq, |j, u| (-r_f64[j.min(k)] * u).exp());
        let log_df = (-s * ann).ln_1p() - (s * last).ln_1p();
        r_f64[k] = (-log_df.max(1e-12_f64.ln()) / t).clamp(-10.0, 50.0);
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
    let mut final_jac = None;
    for _ in 0..60 {
        let (res, jac) = eval_hagan_west_jacobian_f64(&mut dual_curve, &quotes_f64, &r_f64, freq);
        let max_res = res.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        let phi = 0.5 * res.iter().map(|v| v * v).sum::<f64>();
        if !phi.is_finite() || max_res <= 1e-15 {
            final_jac = Some(jac);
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
    let has_active_derivatives = spec
        .par_swap_quotes
        .iter()
        .any(Real::has_nonzero_derivative_lanes);
    let j_inv = if has_active_derivatives {
        let jac = final_jac.unwrap_or_else(|| {
            eval_hagan_west_jacobian_f64(&mut dual_curve, &quotes_f64, &r_f64, freq).1
        });
        if jac.iter().all(|v| v.is_finite()) {
            jac.lu()
                .try_inverse()
                .filter(|inv| inv.iter().all(|v| v.is_finite()))
        } else {
            None
        }
    } else {
        None
    };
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
    // Each centered correction with the fixed inverse Jacobian recovers one order.
    if let Some(j_inv) = j_inv {
        for _ in 0..T::derivative_order() {
            let mut centered = Vec::with_capacity(n);
            let mut active = false;
            for (k, &quote) in spec.par_swap_quotes.iter().enumerate() {
                let diff = pillar_residual(&ad_curve, k, quote, freq);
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
            ad_curve.update_rates_in_place(&rates);
        }
    }
    let maxr = spec
        .par_swap_quotes
        .iter()
        .enumerate()
        .map(|(k, &quote)| pillar_residual(&ad_curve, k, quote, freq).abs())
        .reduce(|a, b| a.max_val(b))
        .unwrap_or(T::zero());
    let minf = ad_curve.minimum_forward();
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
        if report.query_discount_factor.val() <= 0. {
            return Err("Hagan-West query discount must be positive".into());
        }
        if spec.enforce_positivity && report.min_instantaneous_forward.val() < -1e-14 {
            return Err("Hagan-West quotes require negative forwards".into());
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
    /// Validates nodes, derived AD lanes and any requested forward positivity.
    /// Restores the active tape on error.
    pub fn try_with_options(
        reference_date: Date,
        times: Vec<f64>,
        zero_rates: Vec<T>,
        enforce_positivity: bool,
        ameliorate_slopes: bool,
    ) -> Result<Self, CurveError> {
        TapeScope::rollback_on_err(|| {
            validate_curve_nodes(&times, &zero_rates)?;
            let curve = Self::with_options(
                reference_date,
                times,
                zero_rates,
                enforce_positivity,
                ameliorate_slopes,
            );
            if !curve.discrete_forwards.iter().all(Real::all_lanes_finite)
                || !curve.nodal_forwards.iter().all(Real::all_lanes_finite)
            {
                return Err(CurveError::NonFiniteValue);
            }
            if enforce_positivity && curve.discrete_forwards.iter().any(|f| f.val() < -1e-14) {
                return Err(ql_math::InterpolationError::InvalidParameter.into());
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
        // Factor out the common zero yield before differencing adjacent
        // pillars. Even two distinct r*t values can round to the same level.
        self.discrete_forwards[0] = zero_rates[0];
        for i in 1..self.times.len() {
            let prev = self.times[i - 1];
            let weight = prev / (self.times[i] - prev);
            self.discrete_forwards[i] =
                (zero_rates[i] - zero_rates[i - 1]).mul_add(T::from_f64(weight), zero_rates[i]);
        }
        self.nodal_forwards.fill(T::zero());
        let fd = &self.discrete_forwards;
        let f = &mut self.nodal_forwards;
        for i in 1..fd.len() {
            let d0 = if i == 1 {
                self.times[0]
            } else {
                self.times[i - 1] - self.times[i - 2]
            };
            let d1 = self.times[i] - self.times[i - 1];
            f[i] = if d0 <= d1 {
                fd[i - 1] + (fd[i] - fd[i - 1]) * (d0 / (d0 + d1))
            } else {
                fd[i] + (fd[i - 1] - fd[i]) * (d1 / (d0 + d1))
            };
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
            let mut previous = f[0];
            for i in 1..fd.len() {
                let midpoint = (previous + f[i + 1]) * 0.5;
                previous = f[i];
                let target = midpoint + (previous - midpoint) * 0.85;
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
    fn minimum_forward(&self) -> T {
        let mut min = self.nodal_forwards[0];
        for (&fd, nodes) in self
            .discrete_forwards
            .iter()
            .zip(self.nodal_forwards.windows(2))
        {
            // Only the two positive deviations region has an interior minimum.
            // Its parabolas meet at eta = g1/(g0+g1).
            if nodes[0].val() > fd.val() && nodes[1].val() > fd.val() {
                let g0 = nodes[0] - fd;
                let g1 = nodes[1] - fd;
                let trough = if g0.val().max(g1.val()) <= HAGAN_WEST_FLAT_TOLERANCE {
                    fd
                } else {
                    fd + hagan_west_extremum(g0, g1).2
                };
                min = min.min_val(trough);
            }
            min = min.min_val(nodes[1]);
        }
        min
    }
    fn interval_correction(&self, i: usize, x: f64) -> (T, T) {
        let fd = self.discrete_forwards[i - 1];
        let g0 = self.nodal_forwards[i - 1] - fd;
        let g1 = self.nodal_forwards[i] - fd;
        // Natural endpoints impose g0 = −g1/2 or g1 = −g0/2. Their quadratic
        // correction remains smooth at a flat curve and retains its tangents.
        if (i == 1 || i == self.discrete_forwards.len())
            && (!self.enforce_positivity || fd.val() > 0.)
        {
            hagan_west_quadratic(g0, g1, T::from_f64(x))
        } else {
            hagan_west_4region_g_and_int(g0, g1, T::from_f64(x))
        }
    }
    // One-based right endpoint, zero for an empty or truncated view.
    fn interval(&self, t: f64) -> usize {
        let n = self
            .times
            .len()
            .min(self.zero_rates.len())
            .min(self.discrete_forwards.len())
            .min(self.nodal_forwards.len().saturating_sub(1));
        (self.times[..n].partition_point(|&x| x < t) + 1).min(n)
    }
    // Divide each interval length before applying its rate when the
    // caller asks for a yield. A raw integral may round to zero or infinity.
    fn integrated(&self, t: f64, i: usize, unit: f64) -> T {
        if i == 0 || t <= 0. {
            return T::zero();
        }
        let end = self.times[i - 1];
        if t >= end {
            let at_node = self.zero_rates[i - 1] * (end / unit);
            return if t == end {
                at_node
            } else {
                at_node + self.nodal_forwards[i] * ((t - end) / unit)
            };
        }
        let (start, base) = if i == 1 {
            (0., T::zero())
        } else {
            let start = self.times[i - 2];
            (start, self.zero_rates[i - 2] * (start / unit))
        };
        let dt = end - start;
        let x = (t - start) / dt;
        let length = (t - start) / unit;
        if x < f64::MIN_POSITIVE {
            return base + self.nodal_forwards[i - 1] * length;
        }
        let (_, gx) = self.interval_correction(i, x);
        base + self.discrete_forwards[i - 1] * length + gx * (dt / unit)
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
        (-self.integrated(t, self.interval(t), 1.)).exp()
    }
    fn zero_rate(&self, t: f64) -> T {
        if t.is_nan() {
            return T::from_f64(f64::NAN);
        }
        let i = self.interval(t);
        if t == 0. {
            self.instantaneous_forward(0.)
        } else if i > 0 && t == self.times[i - 1] {
            self.zero_rates[i - 1]
        } else {
            self.integrated(t, i, t)
        }
    }
    fn instantaneous_forward(&self, t: f64) -> T {
        if t.is_nan() {
            return T::from_f64(f64::NAN);
        }
        let i = self.interval(t);
        if i == 0 {
            return T::zero();
        }
        if t <= 0. {
            return self.nodal_forwards[0];
        }
        let end = self.times[i - 1];
        if t >= end {
            return self.nodal_forwards[i];
        }
        let start = if i == 1 { 0. } else { self.times[i - 2] };
        let x = (t - start) / (end - start);
        self.discrete_forwards[i - 1] + self.interval_correction(i, x).0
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
        let mut rate = ql_math::sample_moments::OrderedRiskSum::default();
        rate.add(self.initial_rate);
        for &jump in self.meeting_jumps.iter().take(idx.saturating_add(1)) {
            rate.add(jump);
        }
        rate.value()
    }
    pub fn to_ad_curve<S: Real>(&self, initial_rate: S, jumps: &[S]) -> MeetingDateJumpOisCurve<S> {
        MeetingDateJumpOisCurve {
            reference_date: self.reference_date,
            meeting_times: self.meeting_times.clone(),
            initial_rate,
            meeting_jumps: jumps.to_vec(),
        }
    }
    pub(crate) fn integrated_rate(&self, t: f64) -> T {
        self.rate_integral(t, 1.)
    }

    fn rate_integral(&self, t: f64, unit: f64) -> T {
        if t <= 0. {
            return T::zero();
        }
        let n = self
            .meeting_times
            .partition_point(|&m| m < t)
            .min(self.meeting_jumps.len());
        if n == 0 {
            return self.initial_rate * (t / unit);
        }
        let meetings = self.meeting_times[..n].iter().copied();
        let active = std::iter::once((0., self.initial_rate))
            .chain(meetings.zip(self.meeting_jumps.iter().copied()))
            .filter(|(_, x)| x.has_nonzero_derivative_lanes());
        if active.clone().nth(1).is_none() {
            return self.integrate_segments(t, unit, n, std::convert::identity);
        }
        // Keep the cash in segment order. Each jump's sensitivity spans
        // the entire remaining term, even if the running rate rounds it away.
        let cash = self.integrate_segments(t, unit, n, T::val);
        let end = ScaledJetCoeff::from_f64(t);
        let changes: Vec<_> = active
            .map(|(start, x)| {
                (
                    (end - ScaledJetCoeff::from_f64(start)) / unit,
                    [x - x.val()],
                )
            })
            .collect();
        T::from_f64(cash) + T::sum_products(&changes)
    }

    fn integrate_segments<R: Real>(&self, t: f64, unit: f64, n: usize, read: impl Fn(T) -> R) -> R {
        let jumps = &self.meeting_jumps[..n];
        let mut start = 0.;
        let segments = self.meeting_times[..n]
            .iter()
            .copied()
            .chain([t])
            .map(|end| {
                let span = (end - start) / unit;
                start = end;
                span
            });
        // If the cumulative move cannot exceed half the initial rate,
        // neither the running rate nor its integral can cancel.
        let budget = self.initial_rate.val().abs() * 0.5;
        if jumps.iter().map(|j| j.val().abs()).sum::<f64>() <= budget {
            let mut rate = read(self.initial_rate);
            let mut out = R::zero();
            for (i, dt) in segments.enumerate() {
                if i > 0 {
                    rate += read(jumps[i - 1]);
                }
                out += rate * dt;
            }
            return out;
        }
        let mut rate = OrderedSum::default();
        rate.add(read(self.initial_rate));
        ordered(segments.enumerate().map(|(i, dt)| {
            if i > 0 {
                rate.add(read(jumps[i - 1]));
            }
            rate.value() * dt
        }))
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
        if t == 0. || (t > 0. && self.meeting_times.first().is_none_or(|&m| t <= m)) {
            self.initial_rate
        } else {
            self.rate_integral(t, t)
        }
    }
    fn instantaneous_forward(&self, t: f64) -> T {
        if t.is_nan() {
            return T::from_f64(f64::NAN);
        }
        match self.meeting_times.partition_point(|&m| m <= t) {
            0 => self.initial_rate,
            count => self.overnight_rate_after_meeting(count - 1),
        }
    }
    fn integration_knots(&self) -> &[f64] {
        &self.meeting_times
    }
}
pub(crate) fn linear_slice_value_derivative<T: Real>(xs: &[f64], ys: &[T], t: f64) -> (T, T) {
    linear_slice(xs, ys, t, 1.)
}

// Compute the requested multiple of the slope before rounding it to a scalar.
// A zero multiplier skips the slope, including its operations on a live tape.
fn linear_slice<T: Real>(xs: &[f64], ys: &[T], t: f64, scale: f64) -> (T, T) {
    let n = xs.len().min(ys.len());
    if n < 2 {
        return (if n == 0 { T::zero() } else { ys[0] }, T::zero());
    }
    let i = xs[..n].partition_point(|&x| x <= t).clamp(1, n - 1);
    let h = xs[i] - xs[i - 1];
    let j = if t - xs[i - 1] < xs[i] - t { i - 1 } else { i };
    if t == xs[j] && scale == 0. {
        return (ys[j], T::zero());
    }
    let (a, b) = (ys[i - 1], ys[i]);
    let offset = (t - xs[j]) / h;
    let delta = b.val() - a.val();
    let value = if t == xs[j] {
        ys[j]
    } else if !(offset * delta).is_finite()
        || (ys[j].val() + offset * delta).abs() <= 1e-8 * ys[j].val().abs()
    {
        LinearInterpolator::eval_with(&xs[i - 1..=i], T::from_f64(t), |j| ys[i - 1 + j])
    } else {
        ys[j] + (b - a) * offset
    };
    let slope = if scale == 0. {
        T::zero()
    } else if delta.is_infinite() || !(scale / h).is_normal() {
        let w = ScaledJetCoeff::from_f64(scale) / h;
        T::sum_products(&[(-w, [a]), (w, [b])])
    } else {
        (b - a) * (scale / h)
    };
    (value, slope)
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
// Solve G A = B. Normalize both observation axes before inverting A,
// and use the same determinant and normalized innovations in the likelihood.
fn kalman_gain<T: Real>(
    b: [[T; 2]; 2],
    a: [[T; 2]; 2],
    innovation: Option<[T; 2]>,
) -> ([[T; 2]; 2], T) {
    let scales = [a[0][0], a[1][1]].map(|x| {
        let v = x.val().abs();
        if v > 0. && v.is_finite() && !(1e-64..=1e64).contains(&v) {
            v.sqrt()
        } else {
            1.
        }
    });
    let standardize = |[x, y]: [T; 2]| [x / scales[0], y / scales[1]];
    let mut normal = a.map(standardize);
    for i in 0..2 {
        normal[i] = normal[i].map(|x| x / scales[i]);
    }
    let [[p, q], [r, s]] = normal;
    let det = if (p.val() * s.val() - q.val() * r.val()).abs() < 1e-8 * (p.val() * s.val()).abs() {
        let w = ScaledJetCoeff::from_f64(1.);
        T::sum_products(&[(w, [p, s]), (-w, [q, r])])
    } else {
        p * s - q * r
    };
    let divisor = if det.val() == 0. {
        T::from_f64(f64::MIN_POSITIVE.copysign(det.val()))
    } else {
        det
    };
    let inverse = [[s / divisor, -q / divisor], [-r / divisor, p / divisor]];
    let gain = mat2_mul(b.map(standardize), inverse).map(standardize);
    let likelihood = if let Some(v) = innovation {
        let z = standardize(v);
        let x = mat2_vec(inverse, z);
        let log_det = det.ln() + 2. * (scales[0].ln() + scales[1].ln());
        (log_det + (z[0] * x[0] + z[1] * x[1]) + 2. * std::f64::consts::TAU.ln()) * -0.5
    } else {
        T::zero()
    };
    (gain, likelihood)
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
        let (k, log_density) = kalman_gain(mat2_mul(ppred, ht), ss, Some(v));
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
        ll += log_density;
        kg = (k[0][0] * k[0][0] + k[0][1] * k[0][1] + k[1][0] * k[1][0] + k[1][1] * k[1][1]).sqrt();
        xp.push(xpred);
        pp.push(ppred);
        xf.push(x);
        pf.push(p);
    }
    let mut xs = xf.clone();
    let mut ps = pf.clone();
    for t in (0..n.saturating_sub(1)).rev() {
        let (j, _) = kalman_gain(mat2_mul(pf[t], ft), pp[t + 1], None);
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

// The unchecked reports retain their legacy fallback for malformed spans.
fn positive_interval<T: Real>(dt: T, fallback: f64) -> T {
    if dt.val() > 0. {
        dt
    } else {
        T::from_f64(fallback)
    }
}

pub fn evaluate_hagan_west_monotone_convex_forward_curve<T: Real>(
    spec: &HaganWestMonotoneConvexCurveSpec<T>,
) -> HaganWestMonotoneConvexCurveReport<T> {
    let [a, b, c, d] = spec.knot_tenors;
    let [dt1, dt2, dt3] = [b - a, c - b, d - c].map(|span| positive_interval(span, 1e-8));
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
    let z = if spec.eval_tenor.val() == 0. {
        f_eval
    } else {
        (f1d * dt1 + dt2 * partial_int) / spec.eval_tenor
    };
    let df = (-spec.eval_tenor * z).exp();
    let min_f = if g0.val() > 0. && g1.val() > 0. {
        if g0.val().max(g1.val()) <= HAGAN_WEST_FLAT_TOLERANCE {
            f2d
        } else {
            f2d + hagan_west_extremum(g0, g1).2
        }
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
    /// Integrated square of the instantaneous forward slope over the cell.
    pub curve_roughness_energy: T,
}

pub fn evaluate_hagan_west_tension_convex_forward_curve<T: Real>(
    spec: &HaganWestTensionCurveSpec<T>,
) -> HaganWestTensionCurveReport<T> {
    let [t0, t1, t2, t3] = spec
        .pillar_intervals
        .map(|span| positive_interval(span, 1e-6));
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
    let x = spec.eval_coord_x.max_val(T::zero()).min_val(T::one());
    let bump = kap * (g0 + g1);
    let primitive = |x: T| {
        let (q, integral) = hagan_west_quadratic(g0, g1, x);
        let product = x * (T::one() - x);
        let adjustment = bump * product * (T::one() - x * 2.);
        let area = f1d * x + integral + bump * (product * product * 0.5);
        (f1d + q + adjustment, adjustment, area)
    };
    let (inst_f, c_adj, area) = primitive(x);
    let cell = primitive(T::one()).2;
    let zcb = (-(t0 * f0d + t1 * area)).exp();

    // The cubic derivative 1−6x+6x² is orthogonal to the linear
    // derivative of the quadratic and integrates to 1/5 when squared.
    let rough = ((g0 * g0 + g0 * g1 + g1 * g1) * 4. + bump * bump / 5.) / t1;

    HaganWestTensionCurveReport {
        instantaneous_forward_rate: inst_f,
        zero_coupon_bond_price: zcb,
        tension_cubic_adjustment: c_adj,
        integrated_cell_forward: cell,
        tension_cell_conservation_error: (cell - f1d).abs(),
        curve_roughness_energy: rough,
    }
}
