use crate::crif_simm::SIMM_V26_PSI as SIMM_PSI;
use ql_ad::Real;

/// The six ISDA SIMM risk classes (in the ordering used by the v2.6
/// cross-risk-class correlation matrix).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum SimmRiskClass {
    InterestRate = 0,
    CreditQualifying = 1,
    CreditNonQualifying = 2,
    Equity = 3,
    Commodity = 4,
    Fx = 5,
}

impl SimmRiskClass {
    /// Short spelling used by the three-class sensitivity proxy.
    #[allow(non_upper_case_globals)]
    pub const Ir: Self = Self::InterestRate;
}

/// Aggregate class margins using the ISDA SIMM v2.6 cross-risk-class matrix.
/// The input ordering is `[IR, CreditQ, CreditNQ, Equity, Commodity, FX]`.
pub fn compute_isda_simm_6_risk_classes<T: Real>(class_margins: &[T; 6]) -> T {
    if class_margins.iter().any(|x| x.val().is_nan()) {
        return T::from_f64(f64::NAN);
    }
    let positive = class_margins.iter().any(|x| x.val() == f64::INFINITY);
    let negative = class_margins.iter().any(|x| x.val() == f64::NEG_INFINITY);
    if positive || negative {
        return T::from_f64(if positive && negative {
            f64::NAN
        } else {
            f64::INFINITY
        });
    }
    let any_nonfinite_lanes = class_margins.iter().any(|x| !x.all_lanes_finite());
    let scale = class_margins
        .iter()
        .fold(0.0_f64, |s, x| s.max(x.val().abs()));
    if scale == 0.0
        && !any_nonfinite_lanes
        && !class_margins
            .iter()
            .any(|x| x.has_nonzero_derivative_lanes())
    {
        return T::zero();
    }
    if scale > 0. && !(1e-140..=1e140).contains(&scale) {
        return try_compute_isda_simm_6_risk_classes(class_margins)
            .map_or_else(|_| T::from_f64(f64::NAN), |out| out.margin);
    }
    let u = if scale == 0.0 {
        *class_margins
    } else {
        class_margins.map(|x| x / scale)
    };
    let mut total = T::zero();
    for i in 0..6 {
        for j in 0..6 {
            total += T::from_f64(SIMM_PSI[i][j]) * u[i] * u[j];
        }
    }
    let out = if scale == 0.0 {
        total.max_val(T::zero()).sqrt()
    } else {
        total.max_val(T::zero()).sqrt() * scale
    };
    if any_nonfinite_lanes && out.all_lanes_finite() {
        T::from_f64(f64::NAN)
    } else {
        out
    }
}
#[derive(Clone, Debug, PartialEq)]
pub struct SimmBucket<T: Real> {
    pub sensitivities: Vec<T>,
    pub risk_weights: Vec<f64>,
    pub concentration_threshold: f64,
    pub intra_corr: Vec<Vec<f64>>,
}
fn concentration<T: Real>(s: T, threshold: f64, midpoint: bool) -> T {
    let magnitude = s.val().abs();
    if magnitude > threshold {
        if (magnitude / threshold).is_finite() {
            (s.abs() / threshold).sqrt()
        } else {
            s.abs().sqrt() / threshold.sqrt()
        }
    } else if midpoint && magnitude == threshold {
        // Mean of the two one-sided slopes for the compatibility API.
        T::one() + (s.abs() / threshold - T::one()) * 0.25
    } else {
        T::one()
    }
}

// For a concentrated position W = s * sqrt(|s| / threshold) * rw.
// The concentration factor's Hessian can overflow even when W'' fits.
fn weighted_sensitivity<T: Real>(s: T, cr: T, rw: f64, threshold: f64) -> T {
    use ql_ad::ScaledJetCoeff as Wide;
    if rw == 0. {
        return T::zero();
    }
    let x = s.val();
    if x.abs() <= threshold
        || ((1e-140..=1e140).contains(&x.abs())
            && cr.all_lanes_finite()
            && (x * cr.val()).is_normal())
    {
        return s * cr * rw;
    }
    let c = if cr.val().is_finite() {
        Wide::from_f64(cr.val())
    } else {
        Wide::from_f64(x.abs().sqrt()) / threshold.sqrt()
    };
    let factor = c * rw;
    let raw = x * cr.val();
    let cash = if raw.is_normal() {
        raw * rw
    } else {
        (factor * x).to_f64()
    };
    T::lift_jet2_fn(&[s], cash, |_| factor * 1.5, |_, _| factor * 0.75 / x)
}

pub(crate) fn margin_cash_product<T: Real, const N: usize>(factors: [T; N]) -> T {
    let mut cash = 1.;
    let mut normal = true;
    let mut active = false;
    for x in &factors {
        cash *= x.val();
        normal &= cash.is_normal();
        active |= x.has_nonzero_derivative_lanes();
    }
    if normal && !active {
        return T::from_f64(cash);
    }
    if !normal
        && factors
            .iter()
            .any(|x| x.val() == 0. && !x.has_nonzero_derivative_lanes())
        && factors.iter().all(Real::all_lanes_finite)
    {
        return T::zero();
    }
    // Even ordinary cash can have a tiny or huge intermediate tangent.
    let product = T::sum_products(&[(ql_ad::ScaledJetCoeff::from_f64(1.), factors)]);
    if normal {
        T::from_f64(cash) + (product - product.val())
    } else {
        product
    }
}

// Keep each API's concentration floor, tie slope and reduction order.
fn simm_bucket_terms<T: Real>(
    b: &SimmBucket<T>,
    midpoint: bool,
    ratios: &mut Vec<T>,
    weighted: &mut Vec<T>,
) -> Result<(T, T, bool), crate::SaCvaErrorV16> {
    let threshold = if midpoint {
        b.concentration_threshold.max(1e-12)
    } else {
        b.concentration_threshold
    };
    ratios.clear();
    ratios.extend(
        b.sensitivities
            .iter()
            .map(|&s| concentration(s, threshold, midpoint)),
    );
    weighted.clear();
    weighted.extend(
        b.sensitivities
            .iter()
            .zip(&b.risk_weights)
            .zip(ratios.iter())
            .map(|((&s, &rw), &cr)| weighted_sensitivity(s, cr, rw, threshold)),
    );
    let (k, mut kink) = crate::sa_cva::norm_v16(weighted, |i, j| {
        let rho = T::from_f64(b.intra_corr[i][j]);
        if i == j || rho.val() == 0. || ratios[i].val() == ratios[j].val() {
            return rho;
        }
        let lo = ratios[i].min_val(ratios[j]);
        let hi = ratios[i].max_val(ratios[j]);
        if midpoint {
            rho * (lo / hi)
        } else {
            rho * lo / hi
        }
    })?;
    let sum = crate::sa_cva::net_sensitivities(weighted.iter().copied());
    if !midpoint {
        if !sum.all_lanes_finite() {
            return Err(crate::SaCvaErrorV16::Numerical("SIMM sum".into()));
        }
        let n = weighted.len();
        kink |= b.sensitivities.iter().any(|s| s.val().abs() == threshold);
        kink |= (0..n).any(|i| {
            (i + 1..n).any(|j| {
                b.intra_corr[i][j] != 0.0
                    && weighted[i].val() != 0.0
                    && weighted[j].val() != 0.0
                    && ratios[i].val() > 1.0
                    && ratios[i].val() == ratios[j].val()
            })
        });
        if n > 1 && sum.val().abs() == k.val() {
            // With identical unit correlations K = |sum| throughout a neighbourhood.
            kink |= !b.intra_corr.iter().flatten().all(|&rho| rho == 1.)
                || !ratios.windows(2).all(|p| p[0].val() == p[1].val());
        }
    }
    Ok((k, sum, kink))
}

pub fn compute_isda_simm<T: Real>(b: &[SimmBucket<T>], corr: &[Vec<f64>]) -> T {
    assert_eq!(
        corr.len(),
        b.len(),
        "inter-bucket correlation dimension mismatch"
    );
    assert!(corr.iter().all(|row| row.len() == b.len()));
    for x in b {
        assert_eq!(x.sensitivities.len(), x.risk_weights.len());
        assert_eq!(x.intra_corr.len(), x.sensitivities.len());
        assert!(
            x.intra_corr
                .iter()
                .all(|row| row.len() == x.sensitivities.len())
        );
        assert!(x.concentration_threshold.is_finite() && x.concentration_threshold > 0.0);
    }
    let mut ks = Vec::with_capacity(b.len());
    let mut ss = Vec::with_capacity(b.len());
    let mut ratios = Vec::new();
    let mut weighted = Vec::new();
    for x in b {
        let Ok((k, sum, _)) = simm_bucket_terms(x, true, &mut ratios, &mut weighted) else {
            return T::from_f64(f64::NAN);
        };
        ks.push(k);
        ss.push(sum.min_val(k).max_val(-k));
    }
    crate::sa_cva::capped_bucket_norm(&ks, &ss, corr).unwrap_or_else(|_| T::from_f64(f64::NAN))
}

#[derive(Clone, Debug, PartialEq)]
pub struct DynamicSimmMvaSpec<T: Real = f64> {
    pub times: Vec<f64>,
    pub bucket_sensitivities_t0: Vec<T>,
    pub bucket_decay_rates: Vec<T>,
    pub risk_weights: Vec<f64>,
    pub concentration_thresholds: Vec<f64>,
    pub inter_bucket_corr: f64,
    pub scheduled_cashflows: Vec<T>,
    pub mpor_years: f64,
    pub margin_funding_spread: T,
    pub hazard_rate: T,
    pub lgd: T,
    pub discount_rate: T,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DynamicSimmMvaReport<T: Real> {
    pub simm_profile: Vec<T>,
    pub mva: T,
    pub base_mpor_cva: T,
    pub cashflow_spike_cva_increment: T,
    pub total_aps_cva: T,
}

/// Legacy educational dynamic-margin/spike model with positive smoothing floors.
pub fn compute_dynamic_simm_mva_and_spike<T: Real>(
    spec: &DynamicSimmMvaSpec<T>,
) -> DynamicSimmMvaReport<T> {
    let n = spec.times.len().min(spec.scheduled_cashflows.len());
    let nb = spec
        .bucket_sensitivities_t0
        .len()
        .min(spec.bucket_decay_rates.len())
        .min(spec.risk_weights.len())
        .min(spec.concentration_thresholds.len());
    if n == 0 || nb == 0 {
        return DynamicSimmMvaReport {
            simm_profile: Vec::new(),
            mva: T::zero(),
            base_mpor_cva: T::zero(),
            cashflow_spike_cva_increment: T::zero(),
            total_aps_cva: T::zero(),
        };
    }
    let t_max = spec.times[n - 1].max(1e-6);
    let mpor = spec.mpor_years.max(1e-4);
    let q99 = 2.3263478740408408; // \Phi^{-1}(0.99)
    let phi0 = 0.3989422804014327; // \phi(0)
    let mut simm_profile = Vec::with_capacity(n);
    let mut mva = T::zero();
    let mut base_cva = T::zero();
    let mut spike_cva = T::zero();
    let mut prev_t = 0.0;
    let mut ws = Vec::with_capacity(nb);
    let mut crs = Vec::with_capacity(nb);

    for k in 0..n {
        let t = spec.times[k].max(prev_t + 1e-6);
        let dt = t - prev_t;
        let rem_frac = (1.0 - t / (t_max + mpor)).max(0.05);
        ws.clear();
        crs.clear();
        for b in 0..nb {
            let s_bt = spec.bucket_sensitivities_t0[b]
                * (-spec.bucket_decay_rates[b] * t).exp()
                * rem_frac;
            let thr = spec.concentration_thresholds[b].max(1e-12);
            let ratio = (s_bt * s_bt + T::from_f64(1e-12)).sqrt() / thr;
            let sqrt_ratio = ratio.sqrt();
            let diff_cr = sqrt_ratio - T::one();
            let cr = (T::one() + sqrt_ratio + (diff_cr * diff_cr + T::from_f64(1e-6)).sqrt()) * 0.5;
            crs.push(cr);
            ws.push(s_bt * spec.risk_weights[b] * cr);
        }
        let mut im2 = T::zero();
        for a in 0..nb {
            im2 += ws[a] * ws[a];
            for b in (a + 1)..nb {
                let lo = crs[a].min_val(crs[b]);
                let hi = crs[a].max_val(crs[b]).max_val(T::from_f64(1e-12));
                let rho = (lo / hi) * spec.inter_bucket_corr;
                im2 += T::from_f64(2.0) * ws[a] * ws[b] * rho;
            }
        }
        let im_t = im2.max_val(T::from_f64(1e-16)).sqrt();
        simm_profile.push(im_t);

        let df_surv = (-(spec.discount_rate + spec.hazard_rate) * t).exp();
        mva += spec.margin_funding_spread * im_t * df_surv * dt;

        // Andersen-Pykhtin-Sokol (2017): Brownian bridge MPoR sigma = IM_t / q_99
        let sigma_mpor = im_t / q99;
        let epe_base = sigma_mpor * phi0;
        let cf_k = spec.scheduled_cashflows[k];
        // Unpaid cashflow spike over MPoR window adds Bachelier E[(CF_k + sigma_mpor * Z)^+] - E[(sigma_mpor * Z)^+]
        let epe_with_spike =
            crate::bachelier_pos_mean(cf_k, sigma_mpor.max_val(T::from_f64(1e-12)));
        let spike_inc =
            (epe_with_spike - epe_base).max_val(T::zero()) * (mpor / dt.max(mpor)).min(1.0);

        let dp_def = spec.hazard_rate * df_surv * dt;
        base_cva += spec.lgd * epe_base * dp_def;
        spike_cva += spec.lgd * spike_inc * dp_def;
        prev_t = t;
    }

    DynamicSimmMvaReport {
        simm_profile,
        mva,
        base_mpor_cva: base_cva,
        cashflow_spike_cva_increment: spike_cva,
        total_aps_cva: base_cva + spike_cva,
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GregoryBilateralSimmVsCcpMvaSpec<T: Real = f64> {
    pub portfolio_annual_volatility: T,
    pub bilateral_mpor_years: T,
    pub ccp_mpor_years: T,
    pub exposure_decay_kappa: T,
    pub im_funding_spread: T,
    pub cpty_hazard_rate: T,
    pub cpty_lgd: T,
    pub risk_free_rate: T,
    pub ccp_default_fund_contribution: T,
    pub capital_hurdle_rate: T,
    pub maturity_years: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GregoryBilateralSimmVsCcpMvaReport<T: Real = f64> {
    pub bilateral_simm_initial_margin: T,
    pub ccp_initial_margin: T,
    pub mpor_sqrt_scaling_ratio: T,
    pub bilateral_mva_charge: T,
    pub bilateral_residual_mpor_cva: T,
    pub total_bilateral_uncleared_xva: T,
    pub ccp_mva_charge: T,
    pub ccp_default_fund_kva: T,
    pub total_ccp_cleared_xva: T,
    pub central_clearing_xva_savings: T,
}

#[inline]
/// Educational floored compatibility model; use the checked sibling for exact annuities.
pub fn evaluate_gregory_bilateral_simm_vs_ccp_mva<T: Real>(
    spec: &GregoryBilateralSimmVsCcpMvaSpec<T>,
) -> GregoryBilateralSimmVsCcpMvaReport<T> {
    let z99 = T::from_f64(2.326_347_874_040_840_8);
    let tau_b = spec.bilateral_mpor_years.max_val(T::from_f64(1e-6));
    let tau_c = spec.ccp_mpor_years.max_val(T::from_f64(1e-6));
    let sqrt_tau_b = tau_b.sqrt();
    let sqrt_tau_c = tau_c.sqrt();
    let im_b = z99 * spec.portfolio_annual_volatility * sqrt_tau_b;
    let im_c = z99 * spec.portfolio_annual_volatility * sqrt_tau_c;
    let mpor_ratio = (tau_b / tau_c).sqrt();

    let tot_disc = (spec.risk_free_rate + spec.cpty_hazard_rate + spec.exposure_decay_kappa)
        .max_val(T::from_f64(1e-6));
    let mat = spec.maturity_years.max_val(T::from_f64(1e-6));
    let ann = (T::one() - (-tot_disc * mat).exp()) / tot_disc;

    let mva_b = spec.im_funding_spread * im_b * ann;
    let inv_sqrt_2pi = T::from_f64(0.398_942_280_401_432_7);
    let res_cva_b = spec.cpty_lgd
        * spec.cpty_hazard_rate
        * (spec.portfolio_annual_volatility * sqrt_tau_b * inv_sqrt_2pi)
        * ann;
    let tot_b = mva_b + res_cva_b;

    let mva_c = spec.im_funding_spread * im_c * ann;
    let df_kva_c = spec.capital_hurdle_rate * spec.ccp_default_fund_contribution * ann;
    let tot_c = mva_c + df_kva_c;

    GregoryBilateralSimmVsCcpMvaReport {
        bilateral_simm_initial_margin: im_b,
        ccp_initial_margin: im_c,
        mpor_sqrt_scaling_ratio: mpor_ratio,
        bilateral_mva_charge: mva_b,
        bilateral_residual_mpor_cva: res_cva_b,
        total_bilateral_uncleared_xva: tot_b,
        ccp_mva_charge: mva_c,
        ccp_default_fund_kva: df_kva_c,
        total_ccp_cleared_xva: tot_c,
        central_clearing_xva_savings: tot_b - tot_c,
    }
}

/// Caller-supplied, nonregulatory sensitivity-IM factor. Weights already include
/// the declared shock/MPoR units; no additional square-root-of-time is applied.
#[derive(Clone, Debug, PartialEq)]
pub struct SensitivityImFactor {
    pub id: String,
    pub risk_weight: f64,
    pub concentration_threshold: Option<f64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SensitivityImStatus {
    Smooth,
    AtKink,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SensitivityImResult<T: Real> {
    pub margin: T,
    pub status: SensitivityImStatus,
}

/// Validated delta proxy, not a regulatory SIMM parameter set. Concentration is
/// max(1, sqrt(|net sensitivity|/threshold)); correlations are fixed thereafter.
#[derive(Clone, Debug, PartialEq)]
pub struct CheckedSensitivityImModel {
    factors: Vec<SensitivityImFactor>,
    lower: Vec<Vec<f64>>,
    cross_class: Option<Box<CheckedCrossClassImModel>>,
}

/// Scalar storage admitted by the checked IM kernel. Hidden from the financial API.
#[doc(hidden)]
pub trait SensitivityImScalar: Real {
    const LANES: usize;
    const ORDER: usize;
    fn first(self, lane: usize) -> f64;
    fn second(self, i: usize, j: usize) -> f64;
    fn jet(value: f64, first: impl Fn(usize) -> f64, second: impl Fn(usize, usize) -> f64) -> Self;
    fn finite(self) -> bool {
        self.val().is_finite()
            && (0..Self::LANES).all(|i| {
                self.first(i).is_finite()
                    && (Self::ORDER < 2 || (0..Self::LANES).all(|j| self.second(i, j).is_finite()))
            })
    }
}
impl SensitivityImScalar for f64 {
    const LANES: usize = 0;
    const ORDER: usize = 0;
    fn first(self, _: usize) -> f64 {
        0.0
    }
    fn second(self, _: usize, _: usize) -> f64 {
        0.0
    }
    fn jet(value: f64, _: impl Fn(usize) -> f64, _: impl Fn(usize, usize) -> f64) -> Self {
        value
    }
}
impl<const N: usize> SensitivityImScalar for ql_ad::Dual<N> {
    const LANES: usize = N;
    const ORDER: usize = 1;
    fn first(self, i: usize) -> f64 {
        self.d[i]
    }
    fn second(self, _: usize, _: usize) -> f64 {
        0.0
    }
    fn jet(value: f64, first: impl Fn(usize) -> f64, _: impl Fn(usize, usize) -> f64) -> Self {
        Self {
            val: value,
            d: std::array::from_fn(first),
        }
    }
}
impl<const N: usize> SensitivityImScalar for ql_ad::Dual2<N> {
    const LANES: usize = N;
    const ORDER: usize = 2;
    fn first(self, i: usize) -> f64 {
        self.d1[i]
    }
    fn second(self, i: usize, j: usize) -> f64 {
        self.d2[i][j]
    }
    fn jet(value: f64, first: impl Fn(usize) -> f64, second: impl Fn(usize, usize) -> f64) -> Self {
        Self {
            val: value,
            d1: std::array::from_fn(first),
            d2: std::array::from_fn(|i| std::array::from_fn(|j| second(i, j))),
        }
    }
}

// Exact binary64 products occupy bits -2148..2047. Two sign bins leave
// another 156 carry bits, more than a usize-sized input can consume. Round once,
// after cancellation; in particular no common input scale can erase a small hedge.
struct ExactDot {
    positive: [u64; 68],
    negative: [u64; 68],
}
impl ExactDot {
    fn new() -> Self {
        Self {
            positive: [0; 68],
            negative: [0; 68],
        }
    }
    fn add(&mut self, x: f64, y: f64) {
        if x == 0.0 || y == 0.0 {
            return;
        }
        let parts = |x: f64| {
            let b = x.to_bits();
            let e = ((b >> 52) & 2047) as i32;
            (
                (b & ((1u64 << 52) - 1)) | if e == 0 { 0 } else { 1u64 << 52 },
                if e == 0 { -1074 } else { e - 1075 },
            )
        };
        let (a, ae) = parts(x);
        let (b, be) = parts(y);
        let product = u128::from(a) * u128::from(b);
        let shift = (ae + be + 2148) as usize;
        let bins = if x.is_sign_negative() == y.is_sign_negative() {
            &mut self.positive
        } else {
            &mut self.negative
        };
        let mut add_word = |word: u64, shift: usize| {
            let mut i = shift / 64;
            let offset = shift % 64;
            let mut carry = u128::from(word) << offset;
            while carry != 0 {
                carry += u128::from(bins[i]);
                bins[i] = carry as u64;
                carry >>= 64;
                i += 1;
            }
        };
        add_word(product as u64, shift);
        add_word((product >> 64) as u64, shift + 64);
    }
    fn finish(self) -> f64 {
        let negative = self
            .positive
            .iter()
            .rev()
            .cmp(self.negative.iter().rev())
            .is_lt();
        let (mut a, b) = if negative {
            (self.negative, self.positive)
        } else {
            (self.positive, self.negative)
        };
        let mut borrow = false;
        for (a, b) in a.iter_mut().zip(b) {
            let (v, b1) = a.overflowing_sub(b);
            let (v, b2) = v.overflowing_sub(u64::from(borrow));
            *a = v;
            borrow = b1 || b2;
        }
        let Some(last) = a.iter().rposition(|x| *x != 0) else {
            return 0.0;
        };
        let high = last * 64 + 63 - a[last].leading_zeros() as usize;
        let shift = high.saturating_sub(52).max(1074);
        let word = shift / 64;
        let offset = shift % 64;
        let mut q = a[word] >> offset;
        if offset != 0 {
            q |= a[word + 1] << (64 - offset);
        }
        let half = shift - 1;
        let guard = a[half / 64] & (1u64 << (half % 64)) != 0;
        let sticky = a[..half / 64].iter().any(|x| *x != 0)
            || a[half / 64] & ((1u64 << (half % 64)) - 1) != 0;
        q += u64::from(guard && (sticky || q & 1 != 0));
        let sign = u64::from(negative) << 63;
        if q < 1u64 << 52 {
            return f64::from_bits(sign | q);
        }
        let top = 63 - q.leading_zeros() as usize;
        let exponent = (shift + top) as i32 - 2148;
        if exponent > 1023 {
            return f64::from_bits(sign | (2047u64 << 52));
        }
        let significand = q >> (top - 52);
        f64::from_bits(
            sign | (((exponent + 1023) as u64) << 52) | (significand & ((1u64 << 52) - 1)),
        )
    }
}
#[doc(hidden)]
pub fn exact_dot(values: impl IntoIterator<Item = (f64, f64)>) -> f64 {
    let mut terms = values.into_iter().filter(|(x, y)| *x != 0.0 && *y != 0.0);
    let Some((x, y)) = terms.next() else {
        return 0.0;
    };
    if !x.is_finite() || !y.is_finite() {
        return f64::NAN;
    }
    // A lone product needs no summation; IEEE multiplication already rounds it once.
    let Some(second) = terms.next() else {
        return x * y;
    };
    let mut sum = ExactDot::new();
    sum.add(x, y);
    for (x, y) in std::iter::once(second).chain(terms) {
        if !x.is_finite() || !y.is_finite() {
            return f64::NAN;
        }
        sum.add(x, y);
    }
    sum.finish()
}
fn compensated(values: impl IntoIterator<Item = f64>) -> f64 {
    exact_dot(values.into_iter().map(|x| (x, 1.0)))
}

fn binary_parts(x: f64) -> (f64, i32) {
    if x == 0.0 {
        return (x, 0);
    }
    let bits = x.to_bits();
    let e = ((bits >> 52) & 0x7ff) as i32;
    if e == 0 {
        let (m, e) = binary_parts(x * 18014398509481984.0);
        return (m, e - 54);
    }
    (
        f64::from_bits((bits & !(0x7ff_u64 << 52)) | (1022_u64 << 52)),
        e - 1022,
    )
}
// Balance the complete expression, including derivative lanes and divisors.
// No intermediate ratio/concentration must be representable independently.
fn balanced_product(numerator: &[f64], denominator: &[f64]) -> f64 {
    if numerator.contains(&0.0) {
        return 0.0;
    }
    let (mut m, mut e) = (1.0, 0);
    for &x in numerator {
        let (a, b) = binary_parts(x);
        let (c, d) = binary_parts(m * a);
        m = c;
        e += b + d;
    }
    for &x in denominator {
        let (a, b) = binary_parts(x);
        let (c, d) = binary_parts(m / a);
        m = c;
        e += d - b;
    }
    if e > 1024 {
        return m.signum() * f64::INFINITY;
    }
    if e < -1074 {
        return m.signum() * 0.0;
    }
    if e > 1023 {
        return (m * 2.0) * f64::from_bits(2046_u64 << 52);
    }
    if e < -1022 {
        return (m * f64::from_bits(((e + 2045) as u64) << 52)) * f64::from_bits(1_u64 << 52);
    }
    m * f64::from_bits(((e + 1023) as u64) << 52)
}

impl CheckedSensitivityImModel {
    pub fn new(
        factors: Vec<SensitivityImFactor>,
        correlation: &[Vec<f64>],
    ) -> Result<Self, &'static str> {
        let n = factors.len();
        if n == 0 || n > 256 || correlation.len() != n || correlation.iter().any(|r| r.len() != n) {
            return Err("invalid sensitivity IM dimensions");
        }
        let mut ids = std::collections::BTreeSet::new();
        if factors.iter().any(|f| {
            f.id.trim().is_empty()
                || !ids.insert(&f.id)
                || !f.risk_weight.is_finite()
                || f.risk_weight < 0.0
                || f.concentration_threshold
                    .is_some_and(|x| !x.is_finite() || x <= 0.0)
        }) {
            return Err("invalid sensitivity IM factor IDs, weights or concentration thresholds");
        }
        // Roundoff tolerance is proportional to the factorization dimension, not
        // to portfolio size. Zero pivots are admitted only with a zero residual row.
        let tolerance = 64.0 * f64::EPSILON * n as f64;
        if !ql_math::consistent_correlation_loadings(n, |i, j| correlation[i][j]) {
            return Err("IM correlation is not PSD");
        }
        let mut lower = vec![vec![0.0; n]; n];
        for i in 0..n {
            for j in 0..n {
                let v = correlation[i][j];
                if !v.is_finite()
                    || v.abs() > 1.0
                    || (v - correlation[j][i]).abs() > tolerance
                    || (i == j && (v - 1.0).abs() > tolerance)
                {
                    return Err("IM correlation must be symmetric with unit diagonal");
                }
            }
            // Recomputing a perfectly shared loading via a rounded pivot
            // leaves a nonzero margin on an exact hedge.
            if let Some(j) = (0..i).find(|&j| correlation[i][j].abs() == 1.) {
                for k in 0..=j {
                    lower[i][k] = correlation[i][j] * lower[j][k];
                }
                continue;
            }
            for j in 0..=i {
                let residual = 0.5 * (correlation[i][j] + correlation[j][i])
                    - (0..j).map(|k| lower[i][k] * lower[j][k]).sum::<f64>();
                if i == j {
                    if !residual.is_finite() || residual < -tolerance {
                        return Err("IM correlation is not PSD");
                    }
                    lower[i][j] = residual.max(0.0).sqrt();
                } else if lower[j][j] > 0.0 {
                    lower[i][j] = residual / lower[j][j];
                } else if residual.abs() > tolerance {
                    return Err("IM correlation has an inconsistent singular pivot");
                }
            }
        }
        Ok(Self {
            factors,
            lower,
            cross_class: None,
        })
    }

    pub fn factors(&self) -> &[SensitivityImFactor] {
        &self.factors
    }
    pub fn is_homogeneous(&self) -> bool {
        self.factors
            .iter()
            .all(|f| f.concentration_threshold.is_none())
    }

    /// Duplicate input IDs are deliberately netted before weighting/concentration.
    pub fn evaluate<T: SensitivityImScalar>(
        &self,
        sensitivities: &[(&str, T)],
    ) -> Result<SensitivityImResult<T>, &'static str> {
        self.evaluate_netted(&self.net(sensitivities)?)
    }

    fn net<T: SensitivityImScalar>(
        &self,
        sensitivities: &[(&str, T)],
    ) -> Result<Vec<T>, &'static str> {
        let mut groups = vec![Vec::new(); self.factors.len()];
        for &(id, value) in sensitivities {
            let i = self
                .factors
                .iter()
                .position(|f| f.id == id)
                .ok_or("unknown IM factor ID")?;
            if !value.finite() {
                return Err("nonfinite sensitivity");
            }
            groups[i].push(value);
        }
        let net: Vec<T> = groups
            .iter()
            .map(|g| {
                T::jet(
                    compensated(g.iter().map(|x| x.val())),
                    |i| compensated(g.iter().map(|x| x.first(i))),
                    |i, j| compensated(g.iter().map(|x| x.second(i, j))),
                )
            })
            .collect();
        Ok(net)
    }

    /// Input order is the validated factor registry, one net amount per factor.
    pub fn evaluate_netted<T: SensitivityImScalar>(
        &self,
        net: &[T],
    ) -> Result<SensitivityImResult<T>, &'static str> {
        if net.len() != self.factors.len() || net.iter().any(|x| !x.finite()) {
            return Err("invalid net sensitivity vector");
        }
        if let Some(model) = &self.cross_class {
            let result = model.evaluate_netted(net)?;
            return Ok(SensitivityImResult {
                margin: result.margin,
                status: result.status,
            });
        }
        let (weighted, kink) = self.weighted(net);
        let margin = self.norm(&weighted)?;
        Ok(SensitivityImResult {
            margin,
            status: if kink || margin.val() == 0.0 {
                SensitivityImStatus::AtKink
            } else {
                SensitivityImStatus::Smooth
            },
        })
    }

    fn weighted<T: SensitivityImScalar>(&self, net: &[T]) -> (Vec<T>, bool) {
        let mut kink = false;
        let weighted: Vec<_> = net
            .iter()
            .zip(&self.factors)
            .map(|(&s, f)| {
                if f.risk_weight == 0.0 {
                    return T::zero();
                }
                let threshold = f.concentration_threshold;
                kink |= threshold.is_some_and(|t| s.val().abs() == t);
                if let Some(t) = threshold.filter(|t| s.val().abs() > *t) {
                    let root = s.val().abs().sqrt();
                    let divisor = t.sqrt();
                    T::jet(
                        balanced_product(&[s.val(), root, f.risk_weight], &[divisor]),
                        |i| balanced_product(&[1.5, f.risk_weight, root, s.first(i)], &[divisor]),
                        |i, j| {
                            compensated([
                                balanced_product(
                                    &[1.5, f.risk_weight, root, s.second(i, j)],
                                    &[divisor],
                                ),
                                balanced_product(
                                    &[0.75, f.risk_weight, root, s.first(i), s.first(j)],
                                    &[divisor, s.val()],
                                ),
                            ])
                        },
                    )
                } else {
                    s * f.risk_weight
                }
            })
            .collect();
        (weighted, kink)
    }

    /// At an exact hedge ordinary gradients do not exist; the right directional
    /// derivative is this norm, not the zero AD lane chosen by `evaluate_netted`.
    pub fn directional_derivative_at_zero(&self, direction: &[f64]) -> Result<f64, &'static str> {
        if direction.len() != self.factors.len() || direction.iter().any(|x| !x.is_finite()) {
            return Err("invalid IM direction");
        }
        if self.cross_class.is_some() {
            return self
                .directional_derivative_at_nullspace(&vec![0.0; direction.len()], direction);
        }
        self.norm(
            &direction
                .iter()
                .zip(&self.factors)
                .map(|(x, f)| x * f.risk_weight)
                .collect::<Vec<_>>(),
        )
    }

    /// Right derivative at any zero-margin vector, including a nonzero PSD nullspace.
    pub fn directional_derivative_at_nullspace(
        &self,
        net: &[f64],
        direction: &[f64],
    ) -> Result<f64, &'static str> {
        if direction.len() != self.factors.len()
            || direction.iter().any(|x| !x.is_finite())
            || self.evaluate_netted(net)?.margin != 0.0
        {
            return Err("directional IM requires a zero-margin base and finite direction");
        }
        if let Some(cross) = &self.cross_class {
            let mut offset = 0;
            let mut d = [0.0; 3];
            for (r, model) in cross.classes.iter().enumerate() {
                let end = offset + model.factors.len();
                let base = &net[offset..end];
                let direction = &direction[offset..end];
                // A nonzero class can lie at a concentration cutoff while
                // the outer norm is zero. Differentiate its weights one-sidedly.
                let dw = model.weighted_direction(base, direction);
                let jets: Vec<_> = model
                    .weighted(base)
                    .0
                    .into_iter()
                    .zip(&dw)
                    .map(|(val, &d)| ql_ad::Dual::<1> { val, d: [d] })
                    .collect();
                let margin = model.norm(&jets)?;
                d[r] = if margin.val == 0. {
                    model.norm(&dw)?
                } else {
                    margin.d[0]
                };
                offset = end;
            }
            return cross.outer.norm(&d);
        }
        self.norm(&self.weighted_direction(net, direction))
    }

    fn weighted_direction(&self, net: &[f64], direction: &[f64]) -> Vec<f64> {
        net.iter()
            .zip(direction)
            .zip(&self.factors)
            .map(|((&s, &d), f)| {
                if f.risk_weight == 0.0 {
                    return 0.0;
                }
                if let Some(t) = f.concentration_threshold {
                    if s.abs() > t {
                        return balanced_product(
                            &[1.5, d, f.risk_weight, s.abs().sqrt()],
                            &[t.sqrt()],
                        );
                    }
                    if s.abs() == t && s.signum() == d.signum() {
                        return balanced_product(&[1.5, d, f.risk_weight], &[]);
                    }
                }
                balanced_product(&[d, f.risk_weight], &[])
            })
            .collect()
    }

    // At zero the selected norm jet vanishes. Check input directions for
    // both derivative orders before calling the composed margin smooth.
    fn active_nullspace<T: SensitivityImScalar>(&self, inputs: &[T]) -> Result<bool, &'static str> {
        if T::LANES == 0 {
            return Ok(false);
        }
        let mut active = false;
        let base: Vec<_> = inputs.iter().map(|x| x.val()).collect();
        let moves = |direction: Vec<_>| {
            self.norm(&self.weighted_direction(&base, &direction))
                .map(|d| d != 0.)
        };
        for i in 0..T::LANES {
            active |= moves(inputs.iter().map(|x| x.first(i)).collect())?;
            if T::ORDER == 2 {
                for j in 0..T::LANES {
                    active |= moves(inputs.iter().map(|x| x.second(i, j)).collect())?;
                }
            }
        }
        Ok(active)
    }

    fn norm<T: SensitivityImScalar>(&self, weighted: &[T]) -> Result<T, &'static str> {
        if weighted.iter().any(|x| !x.finite()) {
            return Err("weighted sensitivity overflow");
        }
        let project = |lane: &dyn Fn(T) -> f64| -> Vec<f64> {
            (0..weighted.len())
                .map(|j| {
                    exact_dot((j..weighted.len()).map(|i| (lane(weighted[i]), self.lower[i][j])))
                })
                .collect()
        };
        let u = project(&|x| x.val());
        let margin = u.iter().fold(0.0_f64, |s, x| s.hypot(*x));
        if !margin.is_finite() {
            return Err("IM norm jet overflow");
        }
        if margin == 0.0 {
            return Ok(T::zero());
        }
        let e: Vec<_> = u.iter().map(|x| x / margin).collect();
        let du: Vec<_> = (0..T::LANES).map(|a| project(&|x| x.first(a))).collect();
        let dm: Vec<_> = du
            .iter()
            .map(|d| exact_dot(d.iter().copied().zip(e.iter().copied())))
            .collect();
        let result = T::jet(
            margin,
            |a| dm[a],
            |a, b| {
                let second = project(&|x| x.second(a, b));
                let linear = exact_dot(e.iter().copied().zip(second));
                // Exterior products avoid cancellation of parallel squared norms.
                let curvature = compensated((0..weighted.len()).flat_map(|j| {
                    let du = &du;
                    let e = &e;
                    (j + 1..weighted.len()).map(move |k| {
                        let da = exact_dot([(e[j], du[a][k]), (-e[k], du[a][j])]);
                        let db = exact_dot([(e[j], du[b][k]), (-e[k], du[b][j])]);
                        balanced_product(&[da, db], &[margin])
                    })
                }));
                compensated([linear, curvature])
            },
        );
        if !result.finite() {
            return Err("IM norm jet overflow");
        }
        Ok(result)
    }
}

/// Three-class delta proxy; not a complete regulatory SIMM implementation.
#[derive(Clone, Debug, PartialEq)]
pub struct CheckedCrossClassImModel {
    classes: [CheckedSensitivityImModel; 3],
    outer: CheckedSensitivityImModel,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CrossClassImResult<T: Real> {
    pub margin: T,
    pub class_margins: [T; 3],
    pub status: SensitivityImStatus,
    pub non_differentiable: bool,
    pub nullspace: [bool; 3],
    pub concentration_boundary: bool,
    pub outer_nullspace: bool,
}
impl CheckedCrossClassImModel {
    pub const LABEL: &'static str = "SensitivityDeltaProxy";
    pub const CLASSES: [SimmRiskClass; 3] = [
        SimmRiskClass::Ir,
        SimmRiskClass::CreditQualifying,
        SimmRiskClass::Equity,
    ];
    pub fn new(
        classes: [CheckedSensitivityImModel; 3],
        psi: [[f64; 3]; 3],
    ) -> Result<Self, &'static str> {
        if classes.iter().any(|c| c.cross_class.is_some()) {
            return Err("nested cross-class IM is not supported");
        }
        let outer = CheckedSensitivityImModel::new(
            ["IR", "CreditQ", "Equity"]
                .map(|id| SensitivityImFactor {
                    id: id.into(),
                    risk_weight: 1.0,
                    concentration_threshold: None,
                })
                .to_vec(),
            &psi.map(|r| r.to_vec()),
        )?;
        Ok(Self { classes, outer })
    }
    pub fn with_isda_v2_6_correlations(
        classes: [CheckedSensitivityImModel; 3],
    ) -> Result<Self, &'static str> {
        Self::new(
            classes,
            Self::CLASSES.map(|a| Self::CLASSES.map(|b| SIMM_PSI[a as usize][b as usize])),
        )
    }
    pub fn classes(&self) -> &[CheckedSensitivityImModel; 3] {
        &self.classes
    }
    pub fn evaluate<T: SensitivityImScalar>(
        &self,
        inputs: [&[(&str, T)]; 3],
    ) -> Result<CrossClassImResult<T>, &'static str> {
        let mut net = Vec::new();
        for (model, inputs) in self.classes.iter().zip(inputs) {
            net.extend(
                model
                    .net(inputs)
                    .map_err(|_| "invalid cross-class sensitivity")?,
            );
        }
        self.evaluate_netted(&net)
    }
    /// Flattened class-major order: IR, CreditQ, Equity, each in its factor registry order.
    pub fn evaluate_netted<T: SensitivityImScalar>(
        &self,
        net: &[T],
    ) -> Result<CrossClassImResult<T>, &'static str> {
        if net.len() != self.classes.iter().map(|c| c.factors.len()).sum::<usize>()
            || net.iter().any(|x| !x.finite())
        {
            return Err("invalid cross-class sensitivity dimensions");
        }
        let mut offset = 0;
        let mut margins = [T::zero(); 3];
        let mut nullspace = [false; 3];
        let mut boundary = false;
        let mut nondiff = false;
        for (r, model) in self.classes.iter().enumerate() {
            let xs = &net[offset..offset + model.factors.len()];
            offset += xs.len();
            margins[r] = model.evaluate_netted(xs)?.margin;
            nullspace[r] = margins[r].val() == 0.0;
            boundary |= xs.iter().zip(&model.factors).any(|(x, f)| {
                f.risk_weight != 0.0 && f.concentration_threshold == Some(x.val().abs())
            });
            if nullspace[r] {
                nondiff |= model.active_nullspace(xs)?;
            }
        }
        let margin = self.outer.evaluate_netted(&margins)?.margin;
        let outer_nullspace = margin.val() == 0.0;
        if outer_nullspace {
            nondiff |= self.outer.active_nullspace(&margins)?;
        }
        nondiff |= boundary;
        Ok(CrossClassImResult {
            margin,
            class_margins: margins,
            status: if nondiff {
                SensitivityImStatus::AtKink
            } else {
                SensitivityImStatus::Smooth
            },
            non_differentiable: nondiff,
            nullspace,
            concentration_boundary: boundary,
            outer_nullspace,
        })
    }
    /// Adapter for consumers already accepting a checked sensitivity model.
    pub fn into_sensitivity_model(self) -> Result<CheckedSensitivityImModel, &'static str> {
        let factors: Vec<_> = self
            .classes
            .iter()
            .flat_map(|c| c.factors.clone())
            .collect();
        let mut ids = std::collections::BTreeSet::new();
        if factors.iter().any(|f| !ids.insert(&f.id)) {
            return Err("cross-class adapter requires globally unique factor IDs");
        }
        Ok(CheckedSensitivityImModel {
            factors,
            lower: Vec::new(),
            cross_class: Some(Box::new(self)),
        })
    }
}
impl CheckedSensitivityImModel {
    pub fn cross_class_with_isda_v2_6(classes: [Self; 3]) -> Result<Self, &'static str> {
        CheckedCrossClassImModel::with_isda_v2_6_correlations(classes)?.into_sensitivity_model()
    }
    pub fn cross_class(classes: [Self; 3], psi: [[f64; 3]; 3]) -> Result<Self, &'static str> {
        CheckedCrossClassImModel::new(classes, psi)?.into_sensitivity_model()
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SimmDiagnosticsV16<T: Real> {
    pub margin: T,
    pub non_differentiable: bool,
}

pub fn try_compute_isda_simm_6_risk_classes<T: Real>(
    class_margins: &[T; 6],
) -> Result<SimmDiagnosticsV16<T>, crate::SaCvaErrorV16> {
    ql_ad::TapeScope::rollback_on_err(|| {
        let (margin, non_differentiable) =
            crate::sa_cva::norm_v16(class_margins, |i, j| T::from_f64(SIMM_PSI[i][j]))?;
        Ok(SimmDiagnosticsV16 {
            margin,
            non_differentiable,
        })
    })
}

/// Checked supplied-parameter bucket convention, not a full SIMM parameter resolver.
pub fn try_compute_isda_simm<T: Real>(
    buckets: &[SimmBucket<T>],
    corr: &[Vec<f64>],
) -> Result<SimmDiagnosticsV16<T>, crate::SaCvaErrorV16> {
    ql_ad::TapeScope::rollback_on_err(|| {
        use crate::SaCvaErrorV16 as E;
        if corr.len() != buckets.len() {
            return Err(E::InvalidDimension);
        }
        crate::frtb::psd_symmetric(corr, "SIMM outer")
            .map_err(|e| E::InvalidParameter(e.to_string()))?;
        let mut ks = Vec::with_capacity(buckets.len());
        let mut sums = Vec::with_capacity(buckets.len());
        let mut ratios = Vec::new();
        let mut weighted = Vec::new();
        let mut kink = false;
        for b in buckets {
            let n = b.sensitivities.len();
            if b.risk_weights.len() != n || b.intra_corr.len() != n {
                return Err(E::InvalidDimension);
            }
            crate::frtb::psd_symmetric(&b.intra_corr, "SIMM bucket")
                .map_err(|e| E::InvalidParameter(e.to_string()))?;
            if !b.concentration_threshold.is_finite()
                || b.concentration_threshold <= 0.0
                || b.risk_weights.iter().any(|x| !x.is_finite() || *x < 0.0)
            {
                return Err(E::InvalidParameter("SIMM parameters".into()));
            }
            if b.sensitivities.iter().any(|x| !x.all_lanes_finite()) {
                return Err(E::NonFinite("SIMM sensitivity".into()));
            }
            let (k, sum, kink_b) = simm_bucket_terms(b, false, &mut ratios, &mut weighted)?;
            kink |= kink_b;
            ks.push(k);
            sums.push(sum.max_val(-k).min_val(k));
        }
        let n = ks.len();
        let margin = crate::sa_cva::quadratic_norm_v16(
            2 * n,
            |i| if i < n { ks[i] } else { sums[i - n] },
            |i, j| {
                T::from_f64(if i < n && i == j {
                    1.0
                } else if i >= n && j >= n && i != j {
                    corr[i - n][j - n]
                } else {
                    0.0
                })
            },
        )?;
        kink |= margin.val() == 0.0 && n != 0;
        if !margin.all_lanes_finite() {
            return Err(E::Numerical("SIMM norm".into()));
        }
        Ok(SimmDiagnosticsV16 {
            margin,
            non_differentiable: kink,
        })
    })
}

#[inline]
pub fn try_evaluate_gregory_bilateral_simm_vs_ccp_mva<T: Real>(
    spec: &GregoryBilateralSimmVsCcpMvaSpec<T>,
) -> Result<GregoryBilateralSimmVsCcpMvaReport<T>, crate::SaCvaErrorV16> {
    ql_ad::TapeScope::rollback_on_err(|| {
        use crate::SaCvaErrorV16 as E;
        let nonnegative = [
            spec.portfolio_annual_volatility,
            spec.bilateral_mpor_years,
            spec.ccp_mpor_years,
            spec.cpty_hazard_rate,
            spec.cpty_lgd,
            spec.maturity_years,
            spec.ccp_default_fund_contribution,
            spec.capital_hurdle_rate,
        ];
        let signed = [
            spec.risk_free_rate,
            spec.exposure_decay_kappa,
            spec.im_funding_spread,
        ];
        if nonnegative
            .iter()
            .chain(&signed)
            .any(|x| !x.all_lanes_finite())
        {
            return Err(E::NonFinite("MVA inputs".into()));
        }
        if nonnegative.iter().any(|x| x.val() < 0.0)
            || spec.ccp_mpor_years.val() == 0.0
            || spec.cpty_lgd.val() > 1.0
        {
            return Err(E::InvalidParameter("MVA domain".into()));
        }
        let sqrt_b = if spec.bilateral_mpor_years.val() == 0.0 {
            T::zero()
        } else {
            spec.bilateral_mpor_years.sqrt()
        };
        let sqrt_c = spec.ccp_mpor_years.sqrt();
        let im_b = spec.portfolio_annual_volatility * sqrt_b * 2.326_347_874_040_840_8;
        let im_c = spec.portfolio_annual_volatility * sqrt_c * 2.326_347_874_040_840_8;
        let ann = crate::try_discounted_annuity_v16(
            crate::sa_cva::net_sensitivities(
                [
                    spec.risk_free_rate,
                    spec.cpty_hazard_rate,
                    spec.exposure_decay_kappa,
                ]
                .into_iter(),
            ),
            spec.maturity_years,
        )?;
        let mva_b = margin_cash_product([spec.im_funding_spread, im_b, ann]);
        let mva_c = margin_cash_product([spec.im_funding_spread, im_c, ann]);
        let residual = margin_cash_product([
            spec.cpty_lgd,
            spec.cpty_hazard_rate,
            spec.portfolio_annual_volatility,
            sqrt_b,
            T::from_f64(0.398_942_280_401_432_7),
            ann,
        ]);
        let kva = margin_cash_product([
            spec.capital_hurdle_rate,
            spec.ccp_default_fund_contribution,
            ann,
        ]);
        let report = GregoryBilateralSimmVsCcpMvaReport {
            bilateral_simm_initial_margin: im_b,
            ccp_initial_margin: im_c,
            mpor_sqrt_scaling_ratio: sqrt_b / sqrt_c,
            bilateral_mva_charge: mva_b,
            bilateral_residual_mpor_cva: residual,
            total_bilateral_uncleared_xva: mva_b + residual,
            ccp_mva_charge: mva_c,
            ccp_default_fund_kva: kva,
            total_ccp_cleared_xva: mva_c + kva,
            central_clearing_xva_savings: crate::sa_cva::net_sensitivities(
                [mva_b, residual, -mva_c, -kva].into_iter(),
            ),
        };
        if [
            im_b,
            im_c,
            report.mpor_sqrt_scaling_ratio,
            mva_b,
            residual,
            report.total_bilateral_uncleared_xva,
            mva_c,
            kva,
            report.total_ccp_cleared_xva,
            report.central_clearing_xva_savings,
        ]
        .iter()
        .any(|x| !x.all_lanes_finite())
        {
            return Err(E::Numerical("MVA output".into()));
        }
        Ok(report)
    })
}
