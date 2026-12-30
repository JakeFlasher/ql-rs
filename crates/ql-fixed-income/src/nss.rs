use crate::fitted_bond_curve::{DecayParameterization::Tau, forward_loadings, svensson_loadings};
use ql_ad::Real;
use ql_curves::YieldTermStructure;
use ql_math::checked_small_solve;
use ql_time::Date;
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
    fn decays(&self) -> (T, T) {
        // Preserve the fallback for invalid decays in this infallible API.
        let tau = |v: T| if v.val() > 0. { v } else { T::from_f64(1e-12) };
        (tau(self.tau1), tau(self.tau2))
    }

    /// Time jets at zero are right derivatives; negative times retain the flat extension.
    pub fn zero_rate(&self, t: T) -> T {
        if t.val().is_nan() {
            return T::from_f64(f64::NAN);
        }
        if t.val() < 0.0 {
            return self.beta0 + self.beta1;
        }
        let (tau1, tau2) = self.decays();
        let (h1, h2) = svensson_loadings(t, tau1);
        let (_, h2_2) = svensson_loadings(t, tau2);
        self.beta0 + self.beta1 * h1 + self.beta2 * h2 + self.beta3 * h2_2
    }
    pub fn forward_rate(&self, t: T) -> T {
        if t.val().is_nan() {
            return T::from_f64(f64::NAN);
        }
        if t.val() < 0.0 {
            return self.beta0 + self.beta1;
        }
        let (tau1, tau2) = self.decays();
        let (e1, h1) = forward_loadings(t, tau1, Tau);
        let (_, h2) = forward_loadings(t, tau2, Tau);
        self.beta0 + self.beta1 * e1 + self.beta2 * h1 + self.beta3 * h2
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

        let curve = |beta: [f64; 4]| Self {
            reference_date: Date(0),
            beta0: T::from_f64(beta[0]),
            beta1: T::from_f64(beta[1]),
            beta2: T::from_f64(beta[2]),
            beta3: T::from_f64(beta[3]),
            tau1: T::from_f64(tau1),
            tau2: T::from_f64(tau2),
        };
        if times.len() == 1 {
            return Ok(curve([rates[0], 0., 0., 0.]));
        }

        // If the second hump is poorly identified, remove its column. The
        // remaining slope and first hump still use the caller's first decay.
        let long_enough = times[times.len() - 1] >= 0.8 * tau1.max(tau2);
        let max_cols = times.len().min(if long_enough { 4 } else { 3 });
        let y = DVector::from_column_slice(rates);
        for cols in (2..=max_cols).rev() {
            let mut a = DMatrix::zeros(times.len(), cols);
            for (i, &t) in times.iter().enumerate() {
                let (slope, hump) = svensson_loadings(t, tau1);
                a[(i, 0)] = 1.;
                a[(i, 1)] = slope;
                if cols >= 3 {
                    a[(i, 2)] = hump;
                }
                if cols == 4 {
                    a[(i, 3)] = svensson_loadings(t, tau2).1;
                }
            }

            let svd = a.svd(true, true);
            let values = &svd.singular_values;
            let s_min = values.min();
            if !s_min.is_finite()
                || s_min <= 1e-12
                || cols >= 3 && (s_min <= 1e-8 || values.max() / s_min > 1e4)
            {
                continue;
            }
            let b = svd.solve(&y, 1e-12).map_err(|_| NssError::SingularSolve)?;
            if b.iter().any(|x| !x.is_finite()) {
                return Err(NssError::SingularSolve);
            }
            if cols == 4 {
                let lo = y.min() - 0.05;
                let hi = y.max() + 0.05;
                let stable = [10., 30.].iter().all(|&t| {
                    let (h1, h2) = svensson_loadings(t, tau1);
                    let h3 = svensson_loadings(t, tau2).1;
                    let estimate = b[0] + b[1] * h1 + b[2] * h2 + b[3] * h3;
                    (lo..=hi).contains(&estimate)
                });
                if !stable {
                    continue;
                }
            }
            let mut beta = [0.; 4];
            beta[..cols].copy_from_slice(b.as_slice());
            return Ok(curve(beta));
        }
        Err(NssError::SingularSolve)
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
    // A power-of-two cash unit keeps the time moments representable
    // without changing ordinary discounting or the currency PV sum.
    let max_cash = s.cashflow_amounts[..n]
        .iter()
        .map(|x| x.val().abs())
        .fold(0., f64::max);
    let unit = if max_cash == 0. {
        1.
    } else {
        f64::from_bits(max_cash.to_bits() & (0x7ff_u64 << 52)).max(f64::MIN_POSITIVE)
    };
    let mut pv = T::zero();
    let mut d = T::zero();
    let mut c = T::zero();
    let mut kr = vec![T::zero(); m];
    let mut kc = kr.clone();
    let mut kd = kr.clone();
    for i in 0..n {
        let t = s.cashflow_times[i];
        let p = (s.cashflow_amounts[i] / unit) * (-s.nss_curve.zero_rate(t) * t).exp();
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
    // Keep the legacy zero-PV convention. A nonzero short position has
    // negative dollar risk but the same duration as its long counterpart.
    let pv_safe = if pv.val() == 0. {
        T::from_f64(1e-14 / unit)
    } else {
        pv
    };
    let effd = d / pv_safe;
    let effc = c / pv_safe;
    let dv: Vec<T> = kr.iter().map(|x| *x * (unit * 1e-4)).collect();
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
    let mut residual = beta;
    for f in 0..3 {
        for j in 0..3 {
            residual[f] += h[f][j] * hn[j];
        }
    }
    let scale = residual.iter().map(|x| x.val().abs()).fold(0., f64::max);
    let hedged_pca_residual_l2 = if residual.iter().all(|x| x.val() == 0.) {
        T::zero() // finite zero subgradient at an exact hedge
    } else {
        residual
            .iter()
            .fold(T::zero(), |sum, &x| {
                let y = x / scale;
                sum + y * y
            })
            .sqrt()
            * scale
    };
    TuckmanKeyRateDurationReport {
        dirty_price: pv * unit,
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
        hedged_pca_residual_l2,
    }
}
