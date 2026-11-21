use ql_ad::Real;
fn checked_small_solve<T: Real, const N: usize>(
    mut a: [[T; N]; N],
    mut b: [T; N],
) -> Option<[T; N]> {
    for i in 0..N {
        if a[i]
            .iter()
            .chain(std::iter::once(&b[i]))
            .any(|x| !x.all_lanes_finite())
        {
            return None;
        }
        let scale = a[i].iter().map(|x| x.val().abs()).fold(0.0, f64::max);
        if scale == 0.0 {
            return None;
        }
        for value in &mut a[i] {
            *value = *value / scale;
        }
        b[i] = b[i] / scale;
    }
    let (original, rhs) = (a, b);
    for i in 0..N {
        let p = (i..N).max_by(|&r, &q| a[r][i].val().abs().total_cmp(&a[q][i].val().abs()))?;
        a.swap(i, p);
        b.swap(i, p);
        let pivot = a[i][i];
        if !pivot.all_lanes_finite() || pivot.val() == 0.0 {
            return None;
        }
        for value in &mut a[i][i..] {
            *value /= pivot;
        }
        b[i] /= pivot;
        let row = a[i];
        let target = b[i];
        for r in i + 1..N {
            let factor = a[r][i];
            for (value, &coefficient) in a[r][i..].iter_mut().zip(&row[i..]) {
                *value -= factor * coefficient;
            }
            b[r] -= factor * target;
        }
    }
    let mut x = [T::zero(); N];
    for i in (0..N).rev() {
        let mut value = b[i];
        for (&coefficient, &unknown) in a[i][i + 1..].iter().zip(&x[i + 1..]) {
            value -= coefficient * unknown;
        }
        x[i] = value;
    }
    if x.iter().any(|x| !x.all_lanes_finite()) {
        return None;
    }
    for i in 0..N {
        let mut value = -rhs[i];
        let mut scale = rhs[i].val().abs();
        for (&coefficient, &unknown) in original[i].iter().zip(&x) {
            let term = coefficient * unknown;
            value += term;
            scale += term.val().abs();
        }
        if !value.all_lanes_finite() || value.val().abs() > 1e-12 * scale.max(f64::MIN_POSITIVE) {
            return None;
        }
    }
    Some(x)
}

use ql_curves::YieldTermStructure;
use ql_time::{Date, DayCounter};
use thiserror::Error;

#[derive(Debug, Error, Clone, Copy, PartialEq, Eq)]
pub enum NssError {
    #[error("NSS times and rates lengths differ")]
    DimensionMismatch,
    #[error("NSS fit requires at least one observation")]
    EmptyInput,
    #[error("NSS inputs must be finite")]
    NonFiniteInput,
    #[error("NSS maturity pillars must be strictly positive and strictly increasing")]
    InvalidPillars,
    #[error("NSS decay taus must be finite, positive, and distinct")]
    InvalidTaus,
    #[error("NSS least-squares solve failed")]
    SingularSolve,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NelsonSiegelSvensson<T: Real> {
    pub reference_date: Date,
    pub beta0: T,
    pub beta1: T,
    pub beta2: T,
    pub beta3: T,
    pub tau1: T,
    pub tau2: T,
}
impl<T: Real> NelsonSiegelSvensson<T> {
    fn loadings(x: T) -> (T, T) {
        if x.val().abs() < 1.0 {
            // h1 = sum (-x)^n/(n+1)!, h2 = sum -n*(-x)^n/(n+1)!.
            let mut term = T::one();
            let mut h1 = term;
            let mut h2 = T::zero();
            for n in 1..=24 {
                term *= -x / (n + 1) as f64;
                h1 += term;
                h2 -= term * n as f64;
            }
            (h1, h2)
        } else {
            let e = (-x).exp();
            let h1 = (T::one() - e) / x;
            (h1, h1 - e)
        }
    }

    fn loadings_f64(x: f64) -> (f64, f64) {
        NelsonSiegelSvensson::<f64>::loadings(x)
    }
    /// Time jets at zero are right derivatives; negative times retain the flat extension.
    pub fn zero_rate(&self, t: T) -> T {
        if t.val().is_nan() {
            return T::from_f64(f64::NAN);
        }
        if t.val() < 0.0 {
            return self.beta0 + self.beta1;
        }
        let tau1 = self.tau1.max_val(T::from_f64(1e-12));
        let tau2 = self.tau2.max_val(T::from_f64(1e-12));
        let x1 = t / tau1;
        let x2 = t / tau2;
        let (h1, h2) = Self::loadings(x1);
        let (_, h2_2) = Self::loadings(x2);
        self.beta0 + self.beta1 * h1 + self.beta2 * h2 + self.beta3 * h2_2
    }
    pub fn forward_rate(&self, t: T) -> T {
        if t.val().is_nan() {
            return T::from_f64(f64::NAN);
        }
        if t.val() < 0.0 {
            return self.beta0 + self.beta1;
        }
        let tau1 = self.tau1.max_val(T::from_f64(1e-12));
        let tau2 = self.tau2.max_val(T::from_f64(1e-12));
        let x1 = t / tau1;
        let x2 = t / tau2;
        let e1 = (-x1).exp();
        let e2 = (-x2).exp();
        self.beta0 + self.beta1 * e1 + self.beta2 * x1 * e1 + self.beta3 * x2 * e2
    }
    pub fn discount_factor(&self, t: T) -> T {
        if t.val().is_nan() {
            return T::from_f64(f64::NAN);
        }
        if t.val() < 0.0 {
            return T::one();
        }
        (-self.zero_rate(t) * t).exp()
    }
    pub fn try_fit_ols_for_taus(
        times: &[f64],
        rates: &[f64],
        tau1: f64,
        tau2: f64,
    ) -> Result<Self, NssError> {
        use nalgebra::{DMatrix, DVector};

        if times.len() != rates.len() {
            return Err(NssError::DimensionMismatch);
        }
        if times.is_empty() {
            return Err(NssError::EmptyInput);
        }
        if !times.iter().chain(rates.iter()).all(|x| x.is_finite())
            || !tau1.is_finite()
            || !tau2.is_finite()
        {
            return Err(NssError::NonFiniteInput);
        }
        if !(tau1 > 1e-8 && tau2 > 1e-8 && (tau1 - tau2).abs() > 1e-6) {
            return Err(NssError::InvalidTaus);
        }
        if times[0] <= 0.0 || !times.windows(2).all(|w| w[1] > w[0]) {
            return Err(NssError::InvalidPillars);
        }

        let mk = |coeffs: usize, tau: f64| {
            let mut a = DMatrix::zeros(times.len(), coeffs);
            for (i, &t) in times.iter().enumerate() {
                let (h1, h2) = Self::loadings_f64(t / tau);
                a[(i, 0)] = 1.0;
                if coeffs > 1 {
                    a[(i, 1)] = h1;
                }
                if coeffs > 2 {
                    a[(i, 2)] = h2;
                }
            }
            a
        };
        let y = DVector::from_column_slice(rates);
        let solve = |a: DMatrix<f64>| -> Result<DVector<f64>, NssError> {
            let ncols = a.ncols();
            let svd = a.svd(true, true);
            let values = svd.singular_values.as_slice();
            let s_max = values.iter().copied().fold(0.0_f64, f64::max);
            let s_min = values.iter().copied().fold(f64::INFINITY, f64::min);
            let min_threshold = if ncols >= 3 { 1e-8 } else { f64::EPSILON };
            if !s_min.is_finite() || s_min <= min_threshold || (ncols >= 3 && s_max / s_min > 1e4) {
                return Err(NssError::SingularSolve);
            }
            svd.solve(&y, 1e-12).map_err(|_| NssError::SingularSolve)
        };

        let mut beta = [0.0; 4];
        if times.len() == 1 {
            beta[0] = rates[0];
        } else if times.len() == 2 {
            let b = solve(mk(2, tau1))?;
            beta[0] = b[0];
            beta[1] = b[1];
        } else {
            let max_t = *times.last().ok_or(NssError::EmptyInput)?;
            let long_tau = tau1.max(tau2);
            let full_ok = times.len() >= 4 && max_t >= 0.8 * long_tau;
            let fallback = || {
                let short = tau1.min(tau2);
                match solve(mk(3, short)) {
                    Ok(b) => Ok((b, 3)),
                    Err(_) => Ok((solve(mk(2, short))?, 2)),
                }
            };
            let b = if full_ok {
                match solve({
                    let mut a = DMatrix::zeros(times.len(), 4);
                    for (i, &t) in times.iter().enumerate() {
                        let (h1, h2) = Self::loadings_f64(t / tau1);
                        let (_, h2_long) = Self::loadings_f64(t / tau2);
                        a[(i, 0)] = 1.0;
                        a[(i, 1)] = h1;
                        a[(i, 2)] = h2;
                        a[(i, 3)] = h2_long;
                    }
                    a
                }) {
                    Ok(b) => {
                        let lo = rates.iter().copied().fold(f64::INFINITY, f64::min);
                        let hi = rates.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                        let stable = [10.0, 30.0].iter().all(|&t| {
                            let (h1, h2) = Self::loadings_f64(t / tau1);
                            let (_, h2_long) = Self::loadings_f64(t / tau2);
                            let estimate = b[0] + b[1] * h1 + b[2] * h2 + b[3] * h2_long;
                            estimate.is_finite() && estimate >= lo - 0.05 && estimate <= hi + 0.05
                        });
                        if stable { (b, 4) } else { fallback()? }
                    }
                    Err(_) => fallback()?,
                }
            } else {
                fallback()?
            };
            for (i, value) in b.0.iter().copied().enumerate() {
                beta[i] = value;
            }
            if b.1 < 3 {
                beta[2] = 0.0;
            }
            if b.1 < 4 {
                beta[3] = 0.0;
            }
        }
        Ok(Self {
            reference_date: Date(0),
            beta0: T::from_f64(beta[0]),
            beta1: T::from_f64(beta[1]),
            beta2: T::from_f64(beta[2]),
            beta3: T::from_f64(beta[3]),
            tau1: T::from_f64(tau1),
            tau2: T::from_f64(tau2),
        })
    }
    pub fn fit_ols_for_taus(times: &[f64], rates: &[f64], tau1: f64, tau2: f64) -> Self {
        Self::try_fit_ols_for_taus(times, rates, tau1, tau2).expect("valid NSS fit inputs")
    }

    pub fn with_reference_date(mut self, reference_date: Date) -> Self {
        self.reference_date = reference_date;
        self
    }
}

impl<T: Real> YieldTermStructure<T> for NelsonSiegelSvensson<T> {
    fn reference_date(&self) -> Date {
        self.reference_date
    }
    fn discount_factor(&self, t: f64) -> T {
        NelsonSiegelSvensson::discount_factor(self, T::from_f64(t))
    }
    fn zero_rate(&self, t: f64) -> T {
        NelsonSiegelSvensson::zero_rate(self, T::from_f64(t))
    }
    fn instantaneous_forward(&self, t: f64) -> T {
        NelsonSiegelSvensson::forward_rate(self, T::from_f64(t))
    }
    fn forward_rate(&self, d1: Date, d2: Date, dc: DayCounter) -> T {
        let t1 = dc.year_fraction(self.reference_date, d1, None, None);
        let t2 = dc.year_fraction(self.reference_date, d2, None, None);
        let tau = dc.year_fraction(d1, d2, None, None);
        if d1 == d2 || tau.abs() < 1e-14 {
            return self.instantaneous_forward(t1);
        }
        (<Self as YieldTermStructure<T>>::discount_factor(self, t1)
            / <Self as YieldTermStructure<T>>::discount_factor(self, t2)
            - T::one())
            / tau
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct TuckmanKeyRateDurationSpec<T: Real = f64> {
    pub nss_curve: NelsonSiegelSvensson<T>,
    pub cashflow_times: Vec<T>,
    pub cashflow_amounts: Vec<T>,
    pub key_rate_tenors: Vec<T>,
    pub pca_decay_lambda: T,
    pub benchmark_hedge_tenors: [T; 3],
}
#[derive(Clone, Debug, PartialEq)]
pub struct TuckmanKeyRateDurationReport<T: Real = f64> {
    pub dirty_price: T,
    pub effective_duration: T,
    pub effective_convexity: T,
    pub key_rate_durations: Vec<T>,
    pub key_rate_convexities: Vec<T>,
    pub key_rate_diagonal_convexities: Vec<T>,
    pub key_rate_dv01s: Vec<T>,
    pub krd_sum_partition_error: T,
    pub pca_level_exposure: T,
    pub pca_slope_exposure: T,
    pub pca_curvature_exposure: T,
    pub pca_butterfly_hedge_notionals: [T; 3],
    pub hedged_pca_residual_l2: T,
}
fn tuck_tent<T: Real>(t: T, k: usize, tenors: &[T]) -> T {
    let m = tenors.len();
    if m == 0 {
        return T::zero();
    }
    if m == 1 {
        return if t.val() <= tenors[0].val() {
            T::one()
        } else {
            T::zero()
        };
    }
    if k == 0 {
        if t.val() <= tenors[0].val() {
            T::one()
        } else if t.val() < tenors[1].val() {
            (tenors[1] - t) / (tenors[1] - tenors[0])
        } else {
            T::zero()
        }
    } else if k + 1 == m {
        if t.val() <= tenors[m - 2].val() {
            T::zero()
        } else if t.val() < tenors[m - 1].val() {
            (t - tenors[m - 2]) / (tenors[m - 1] - tenors[m - 2])
        } else {
            T::one()
        }
    } else if t.val() <= tenors[k - 1].val() || t.val() >= tenors[k + 1].val() {
        T::zero()
    } else if t.val() <= tenors[k].val() {
        (t - tenors[k - 1]) / (tenors[k] - tenors[k - 1])
    } else {
        (tenors[k + 1] - t) / (tenors[k + 1] - tenors[k])
    }
}
fn solve3<T: Real>(a: [[T; 3]; 3], b: [T; 3]) -> [T; 3] {
    checked_small_solve(a, b).unwrap_or([T::from_f64(f64::NAN); 3])
}
pub fn analyze_tuckman_key_rate_durations_and_pca_hedge<T: Real>(
    s: &TuckmanKeyRateDurationSpec<T>,
) -> TuckmanKeyRateDurationReport<T> {
    let n = s.cashflow_times.len().min(s.cashflow_amounts.len());
    let m = s.key_rate_tenors.len();
    assert!(
        m >= 2
            && s.key_rate_tenors
                .windows(2)
                .all(|w| w[1].val() > w[0].val())
    );
    let mut pv = T::zero();
    let mut d = T::zero();
    let mut c = T::zero();
    let mut kr = vec![T::zero(); m];
    let mut kc = kr.clone();
    let mut kd = kr.clone();
    for i in 0..n {
        let t = s.cashflow_times[i];
        let p = s.cashflow_amounts[i] * (-s.nss_curve.zero_rate(t) * t).exp();
        let tp = t * p;
        let t2p = t * tp;
        pv += p;
        d += tp;
        c += t2p;
        for k in 0..m {
            let w = tuck_tent(t, k, &s.key_rate_tenors);
            kr[k] += tp * w;
            kc[k] += t2p * w;
            kd[k] += t2p * w * w;
        }
    }
    let pv_safe = pv.max_val(T::from_f64(1e-14));
    let effd = d / pv_safe;
    let effc = c / pv_safe;
    let dv: Vec<T> = kr.iter().map(|x| *x * T::from_f64(1e-4)).collect();
    let mut beta = [T::zero(); 3];
    let mut h = [[T::zero(); 3]; 3];
    let benchmark_ph: [T; 3] = s
        .benchmark_hedge_tenors
        .map(|th| (-s.nss_curve.zero_rate(th) * th).exp());
    for k in 0..m {
        let tau = s.key_rate_tenors[k];
        let decay = (-s.pca_decay_lambda * tau).exp();
        let l = [T::one(), decay - 0.5, tau * decay - 0.25];
        for f in 0..3 {
            beta[f] += l[f] * dv[k];
        }
        for j in 0..3 {
            let th = s.benchmark_hedge_tenors[j];
            let ph = benchmark_ph[j];
            let term = T::from_f64(1e-4) * ph * th * tuck_tent(th, k, &s.key_rate_tenors);
            for f in 0..3 {
                h[f][j] += l[f] * term;
            }
        }
    }
    // Normalize columns before elimination: short-tenor DV01 columns can be
    // several orders of magnitude smaller than long-tenor columns.
    let mut hs = h;
    let mut scales = [T::one(); 3];
    for j in 0..3 {
        scales[j] = (0..3)
            .map(|f| h[f][j].abs())
            .fold(T::zero(), |a, b| a.max_val(b))
            .max_val(T::from_f64(1e-14));
        for row in &mut hs {
            row[j] /= scales[j];
        }
    }
    let ys = solve3(hs, [-beta[0], -beta[1], -beta[2]]);
    let hn = [ys[0] / scales[0], ys[1] / scales[1], ys[2] / scales[2]];
    let mut res = T::zero();
    for f in 0..3 {
        let mut x = beta[f];
        for j in 0..3 {
            x += h[f][j] * hn[j];
        }
        res += x * x;
    }
    TuckmanKeyRateDurationReport {
        dirty_price: pv,
        effective_duration: effd,
        effective_convexity: effc,
        key_rate_durations: kr.iter().map(|x| *x / pv_safe).collect(),
        key_rate_convexities: kc.iter().map(|x| *x / pv_safe).collect(),
        key_rate_diagonal_convexities: kd.iter().map(|x| *x / pv_safe).collect(),
        key_rate_dv01s: dv,
        krd_sum_partition_error: (kr.iter().copied().fold(T::zero(), |a, b| a + b) / pv_safe
            - effd)
            .abs(),
        pca_level_exposure: beta[0],
        pca_slope_exposure: beta[1],
        pca_curvature_exposure: beta[2],
        pca_butterfly_hedge_notionals: hn,
        // At an exactly hedged residual the derivative convention is the
        // documented finite zero subgradient; avoid evaluating sqrt(0) on a
        // signed/AD residual that may carry an indeterminate lane.
        hedged_pca_residual_l2: if res.val() == 0.0 {
            T::zero()
        } else {
            res.sqrt()
        },
    }
}
