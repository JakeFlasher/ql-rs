//! Radix-2 FFT, damped Fourier–COS tranche pricer, and $k$-th-to-default.

use super::{
    BaselineOps, ComplexOps, HResult, HawkesComplex, HawkesContagionError, HawkesContagionParams,
    HawkesJumpDistribution, HawkesRiccatiConfig, HawkesScalar, JumpDistOps, ParamsOps,
    baseline_moments, baseline_transform, build_tau_grid, cash_karp_step, compute_moments_inner,
    linear_b0, log_riccati_multi_horizon, lookup_tau_idx, zero_self_cumulants_multi,
};
use crate::ProtectionSide;
use ql_ad::{Real, TapeScope};
use ql_math::quadrature::gauss_legendre;
use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::{PI, TAU};

// ============================================================================
// 5. Radix-2 FFT, Damped Fourier–COS Tranche Pricer & Exact k-th-to-Default
// ============================================================================

/// In-place iterative Cooley–Tukey radix-2 FFT (`inverse = true` computes $\frac{1}{N}\sum X_j e^{-2\pi i j m/N}$).
fn radix2_fft<S: HawkesScalar>(buf: &mut [HawkesComplex<S>], inverse: bool) {
    let n = buf.len();
    debug_assert!(n.is_power_of_two());
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            buf.swap(i, j);
        }
    }
    let sign = if inverse { -1.0 } else { 1.0 };
    let mut len = 2usize;
    while len <= n {
        let ang = sign * TAU / len as f64;
        let wlen = HawkesComplex::c_new(S::from_f64(ang.cos()), S::from_f64(ang.sin()));
        let half = len >> 1;
        for start in (0..n).step_by(len) {
            let mut w = HawkesComplex::c_one();
            for k in 0..half {
                let u = buf[start + k];
                let v = buf[start + k + half].c_mul(w);
                buf[start + k] = u.c_add(v);
                buf[start + k + half] = u.c_sub(v);
                w = w.c_mul(wlen);
            }
        }
        len <<= 1;
    }
    if inverse {
        let inv_n = 1.0 / n as f64;
        for x in buf.iter_mut() {
            *x = x.c_scale_f64(inv_n);
        }
    }
}

/// Inversion method selector for synthetic CDO tranche expected loss.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HawkesInversionMethod {
    /// Use counts for fixed severities, with damped Fourier–COS for oversized
    /// count grids and other severities. When the first fixed loss exhausts
    /// every requested layer, use the probability of at least one arrival.
    Auto,
    /// Forces damped Fourier–COS inversion of $\mathbb{E}[e^{(-\alpha + i\omega) L_t}]$ with $\alpha > 0$.
    DampedCos,
}

/// Maximum dimensionless damping exponent $\alpha \cdot K_{\max}$ permitted for explicit
/// [`HawkesFourierConfig::damping_alpha`], bounding $\exp(\alpha K)$ ODE-roundoff amplification.
const MAX_DAMPING_EXPONENT: f64 = 16.0;

fn validate_damping_alpha(damping_alpha: Option<f64>, max_strike: f64) -> HResult<()> {
    if let Some(user_alpha) = damping_alpha {
        if !user_alpha.is_finite() || user_alpha <= 0.0 {
            return Err(HawkesContagionError::InvalidInput(
                "damping_alpha must be > 0".into(),
            ));
        }
        let damping_exp = user_alpha * max_strike;
        if !damping_exp.is_finite() || damping_exp > MAX_DAMPING_EXPONENT {
            return Err(HawkesContagionError::InvalidInput(format!(
                "damping_alpha * max_strike ({damping_exp:.4}) exceeds stability bound {MAX_DAMPING_EXPONENT}"
            )));
        }
    }
    Ok(())
}

/// Numerical settings for Fourier tranche and $k$-th-to-default inversion.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HawkesFourierConfig {
    pub riccati: HawkesRiccatiConfig,
    pub method: HawkesInversionMethod,
    pub cos_terms: usize,
    /// Optional explicit damping $\alpha > 0$ (defaults to auto-scaled $\alpha$ with
    /// $\alpha \cdot K_{\max} \le 5.33$). Explicit values must satisfy the dimensionless
    /// stability bound $\alpha \cdot K_{\max} \le 16.0$.
    pub damping_alpha: Option<f64>,
    pub truncation_std_devs: f64,
    /// Lower bound on the numerical count grid, rounded up to a power of two.
    pub min_fft_size: usize,
}

impl HawkesFourierConfig {
    pub(super) fn validate(self) -> HResult<()> {
        self.riccati.validate()?;
        if !self.truncation_std_devs.is_finite() || self.truncation_std_devs < 0. {
            return Err(HawkesContagionError::InvalidInput(
                "invalid Fourier truncation".into(),
            ));
        }
        Ok(())
    }
}

impl Default for HawkesFourierConfig {
    fn default() -> Self {
        Self {
            riccati: HawkesRiccatiConfig::default(),
            method: HawkesInversionMethod::Auto,
            cos_terms: 512,
            damping_alpha: None,
            truncation_std_devs: 14.0,
            min_fft_size: 256,
        }
    }
}

/// Discounting schedule for credit cashflows.
#[derive(Clone, Debug, PartialEq)]
pub enum HawkesDiscountCurve<T = f64> {
    /// Flat continuous risk-free rate $r$ ($D(t) = e^{-r t}$).
    FlatRate(T),
    /// Log-linearly interpolated discount factors at strictly increasing positive pillar times.
    DiscountFactors {
        times: Vec<f64>,
        discount_factors: Vec<T>,
    },
}

impl<T: Copy> HawkesDiscountCurve<T> {
    pub(super) fn map<U>(&self, f: impl Fn(T) -> U) -> HawkesDiscountCurve<U> {
        match self {
            Self::FlatRate(r) => HawkesDiscountCurve::FlatRate(f(*r)),
            Self::DiscountFactors {
                times,
                discount_factors,
            } => HawkesDiscountCurve::DiscountFactors {
                times: times.clone(),
                discount_factors: discount_factors.iter().copied().map(f).collect(),
            },
        }
    }
}

pub(super) trait DiscountOps<S: HawkesScalar> {
    fn validate(&self) -> HResult<()>;
    fn df(&self, t: f64) -> S;
}

impl<S: HawkesScalar> DiscountOps<S> for HawkesDiscountCurve<S> {
    fn validate(&self) -> HResult<()> {
        match self {
            Self::FlatRate(r) if !r.all_lanes_finite() => Err(HawkesContagionError::InvalidInput(
                "discount rate must be finite".into(),
            )),
            Self::DiscountFactors {
                times,
                discount_factors,
            } if times.is_empty()
                || times.len() != discount_factors.len()
                || times.iter().any(|t| !t.is_finite() || *t <= 0.0)
                || times.windows(2).any(|w| w[1] <= w[0])
                || discount_factors
                    .iter()
                    .any(|d| !d.all_lanes_finite() || d.val() <= 0.0) =>
            {
                Err(HawkesContagionError::InvalidInput(
                    "invalid discount factor curve".into(),
                ))
            }
            _ => Ok(()),
        }
    }

    fn df(&self, t: f64) -> S {
        if t <= 0.0 {
            return S::one();
        }
        match self {
            Self::FlatRate(r) => (-*r * t).exp(),
            Self::DiscountFactors {
                times,
                discount_factors,
            } => {
                if t <= times[0] {
                    return (discount_factors[0].ln() * (t / times[0])).exp();
                }
                let last = times.len() - 1;
                if t >= times[last] {
                    return (discount_factors[last].ln() * (t / times[last])).exp();
                }
                let hi = times.partition_point(|&x| x < t);
                let lo = hi - 1;
                let w = (t - times[lo]) / (times[hi] - times[lo]);
                (discount_factors[lo].ln() * (1.0 - w) + discount_factors[hi].ln() * w).exp()
            }
        }
    }
}

const MAX_COUNT_FFT_SIZE: usize = 65_536;

/// Lanczos ($g = 7$) approximation to $\ln\Gamma(a + 1)$ for $a > 0$, exact to $< 10^{-14}$
/// across `f64`, `Dual`, `Dual2`, `TapeVar`, and `Jet1`.
fn ln_gamma_plus_one<S: HawkesScalar>(a: S) -> S {
    const COEFFS: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_9,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    let mut acc = S::from_f64(COEFFS[0]);
    for (j, &c) in COEFFS.iter().enumerate().skip(1) {
        acc += S::from_f64(c) / (a + j as f64);
    }
    let t = a + 7.5;
    S::from_f64(0.5 * TAU.ln()) + (a + 0.5) * t.ln() - t + acc.ln()
}

/// Regularized lower and upper incomplete gamma $(P(a, x), Q(a, x))$ for $a > 0, x \ge 0$,
/// avoiding $1 - Q$ cancellation in the upper tail across all `<S: HawkesScalar>` types.
fn regularized_gamma_pq<S: HawkesScalar>(a: S, x: S) -> (S, S) {
    if x.val() <= 0.0 {
        return (S::zero(), S::one());
    }
    let log_pref = a * x.ln() - x - ln_gamma_plus_one(a);
    if log_pref.val() < -700.0 {
        return if x.val() < a.val() {
            (S::zero(), S::one())
        } else {
            (S::one(), S::zero())
        };
    }
    let pref = log_pref.exp();
    if x.val() < a.val() + 1.0 {
        let mut ap = a;
        let mut term = S::one();
        let mut sum = S::one();
        for _ in 0..2_000 {
            ap += S::one();
            term *= x / ap;
            sum += term;
            if term.val().abs() <= sum.val().abs() * 1e-16 {
                break;
            }
        }
        let p = pref * sum;
        (p, S::one() - p)
    } else {
        const TINY: f64 = 1e-30;
        let mut b = x + 1.0 - a;
        let mut c = S::from_f64(1.0 / TINY);
        let mut d = S::one() / b;
        let mut h = d;
        let min_iters = if a.val() >= 0.5 && (a.val() - a.val().round()).abs() < 1e-2 {
            (a.val().round() as usize).saturating_add(48).min(2_000)
        } else {
            1
        };
        for i in 1..=2_000 {
            let fi = i as f64;
            let an = (a - fi) * fi;
            b += S::from_f64(2.0);
            d = an * d + b;
            if d.val().abs() < TINY {
                d = S::from_f64(TINY);
            }
            c = b + an / c;
            if c.val().abs() < TINY {
                c = S::from_f64(TINY);
            }
            d = S::one() / d;
            let del = d * c;
            h *= del;
            if i >= min_iters && (del.val() - 1.0).abs() <= 1e-16 {
                break;
            }
        }
        let q = a * pref * h;
        (S::one() - q, q)
    }
}

/// Cancellation-free exact tranche expected loss $\mathbb{E}[\min((L - K_A)_+, K_D - K_A)]$
/// for $L \sim \mathrm{Gamma}(a, \beta)$ ($a > 0, \beta > 0, 0 \le K_A < K_D$).
fn gamma_tranche_el<S: HawkesScalar>(a: S, scale: S, ka: S, kd: S) -> S {
    let xa = ka / scale;
    let xd = kd / scale;
    let (pa, qa) = regularized_gamma_pq(a, xa);
    let (pd, qd) = regularized_gamma_pq(a, xd);
    let (pa1, qa1) = regularized_gamma_pq(a + 1.0, xa);
    let (pd1, qd1) = regularized_gamma_pq(a + 1.0, xd);
    let mean = a * scale;
    if xa.val() >= a.val() + 1.0 {
        (mean * qa1 - ka * qa) - (mean * qd1 - kd * qd)
    } else if xd.val() < a.val() + 1.0 {
        (kd - ka) + (ka * pa - mean * pa1) - (kd * pd - mean * pd1)
    } else {
        kd * qd - ka * qa + mean * (pd1 - pa1)
    }
}

/// Smallest integer $k \ge 1$ (for `mean > 0`) such that $\mathbb{P}(\mathrm{Poisson}(\mathrm{mean}) > k) \le \mathrm{tail\_tol}$.
fn poisson_upper_quantile(mean: f64, tail_tol: f64) -> usize {
    if !mean.is_finite() || mean <= 0.0 {
        return 0;
    }
    let tol = tail_tol.clamp(1e-15, 0.5);
    if mean > 1e4 {
        return (mean + 9.0 * mean.sqrt() + 35.0).ceil() as usize;
    }
    let ln_mean = mean.ln();
    let mut k = (mean.floor() as usize).max(1);
    let mut log_p_next = (k + 1) as f64 * ln_mean - mean - ln_gamma_plus_one((k + 1) as f64);
    loop {
        let ratio = mean / (k + 2) as f64;
        if ratio < 1.0 && log_p_next.exp() / (1.0 - ratio) <= tol {
            return k;
        }
        k += 1;
        log_p_next += ln_mean - ((k + 1) as f64).ln();
        if k > 20_000 {
            return k;
        }
    }
}

/// Upper support / tail scale of a single positive jump at `trunc` standard deviations.
fn jump_upper_scale(dist: &HawkesJumpDistribution<f64>, trunc: f64) -> f64 {
    match dist {
        HawkesJumpDistribution::Fixed { loss } => *loss,
        HawkesJumpDistribution::DiscreteTable { losses, .. } => {
            losses.iter().copied().fold(0.0_f64, f64::max)
        }
        HawkesJumpDistribution::Exponential { mean } => (1.0 + trunc) * *mean,
        HawkesJumpDistribution::Gamma { shape, scale } => {
            let k_eff = shape.max(1.0);
            (k_eff + trunc * k_eff.sqrt()) * *scale
        }
    }
}

/// Effective finite-horizon branching ratio $\eta_{\mathrm{eff}}(T) = \eta (1 - e^{-\kappa T})$
/// and conditional single-macro-shock expected default burst scale.
fn conditional_burst_scales(
    p_primal: &HawkesContagionParams<f64>,
    max_t: f64,
    trunc: f64,
) -> (f64, f64, f64) {
    let (mu_l, _) = p_primal.loss_distribution.raw_moments();
    let kappa = p_primal.mean_reversion;
    let eta_full = if kappa > 0.0 {
        p_primal.self_excitation * mu_l / kappa
    } else {
        0.0
    };
    let n_branch = if max_t > 0.0 {
        (eta_full * (-(-kappa * max_t).exp_m1())).clamp(0.0, 0.95)
    } else {
        0.0
    };
    let cluster_mult = 1.0 / (1.0 - n_branch).max(0.05);
    let m_burst = if p_primal.ext_arrival_rate > 0.0 && p_primal.ext_excitation > 0.0 && max_t > 0.0
    {
        let y_hi = jump_upper_scale(&p_primal.ext_shock_distribution, trunc);
        let kappa_eff = (kappa - p_primal.self_excitation * mu_l).max(1e-6);
        let kt = kappa_eff * max_t;
        let int_decay = if kt < 1e-6 {
            max_t * (1.0 - 0.5 * kt)
        } else {
            -(-kt).exp_m1() / kappa_eff
        };
        p_primal.ext_excitation * y_hi * int_decay
    } else {
        0.0
    };
    (n_branch, cluster_mult, m_burst)
}

/// Initial power-of-two grid for unconditional counts and excitation bursts.
/// The terminal first moment detects remaining wrap-around after inversion.
/// Returns `None` if the required lattice size exceeds `MAX_COUNT_FFT_SIZE`.
fn required_count_fft_size(
    p_primal: &HawkesContagionParams<f64>,
    max_t: f64,
    mom: &[f64; 8],
    min_required_count: usize,
    cfg: HawkesFourierConfig,
) -> Option<usize> {
    if min_required_count > MAX_COUNT_FFT_SIZE {
        return None;
    }
    let trunc = cfg.truncation_std_devs.max(14.0);
    let std_n = mom[4].max(0.0).sqrt();
    let mut req_f = mom[1] + trunc * std_n + 48.0;

    let (mu_l, m2_l) = p_primal.loss_distribution.raw_moments();
    let (n_branch, cluster_mult, m_burst) = conditional_burst_scales(p_primal, max_t, trunc);
    if p_primal.self_excitation > 0.0 && max_t > 0.0 {
        let one_m_b = (1.0 - n_branch).max(0.05);
        let var_l = (m2_l - mu_l * mu_l).max(0.0);
        let cv2 = if mu_l > 0.0 {
            var_l / (mu_l * mu_l)
        } else {
            0.0
        };
        let cluster_std =
            ((n_branch + n_branch * n_branch * cv2) / (one_m_b * one_m_b * one_m_b)).sqrt();
        req_f = req_f.max(cluster_mult + trunc * cluster_std + 48.0);
    }
    if m_burst > 0.0 {
        let k_ext = poisson_upper_quantile(p_primal.ext_arrival_rate * max_t, 1e-14) as f64;
        let ext_mean = k_ext * m_burst;
        let ext_req = mom[1] + ext_mean + trunc * ext_mean.sqrt() * cluster_mult + 48.0;
        req_f = req_f.max(ext_req);
    }
    if !req_f.is_finite() || req_f > MAX_COUNT_FFT_SIZE as f64 {
        return None;
    }
    let req_u = (req_f.ceil() as usize)
        .max(min_required_count)
        .max(cfg.min_fft_size.max(64));
    let n_fft = req_u.checked_next_power_of_two()?;
    (n_fft <= MAX_COUNT_FFT_SIZE).then_some(n_fft)
}

/// Per-date Compound-Poisson (or zero-self-excitation PGF) control weights $w_{d,m}$
/// for jump counts $m \in [m_{\mathrm{lo}}, m_{\mathrm{lo}} + w.\mathrm{len}() - 1]$.
pub(super) struct CpDateWeights<S: HawkesScalar> {
    m_lo: usize,
    weights: Vec<S>,
    /// Complement probability mass $1 - p_{0,d} - \sum_m w_{d,m}$.
    rem_mass: S,
}

/// Convolved discrete atoms strictly below the strike cutoff for one jump count $m$,
/// together with the exact pruned probability mass $\ge$ cutoff.
pub(super) struct DiscreteAtomLayer<S: HawkesScalar> {
    atoms: Vec<(S, S)>,
    pruned_prob: S,
}

/// Sparse residual discrete atom from a jump-count layer $m$ that exceeded the full-layer budget.
pub(super) struct SparseDiscreteAtom<S: HawkesScalar> {
    m: usize,
    loss: S,
    prob: S,
}

/// Exact auxiliary Gamma-mixture control terms per date $d$: shifted-scale survival-tilted
/// baseline nodes, shared-scale macro-shock burst nodes, and $O((1-\beta u)^{-1})$ self-excitation terms.
pub(super) struct GammaDateExtra<S: HawkesScalar> {
    tilted_terms: Vec<(S, S, S)>,
    burst_terms: Vec<(S, S)>,
    eps_lo: usize,
    eps_weights: Vec<S>,
}

impl<S: HawkesScalar> GammaDateExtra<S> {
    fn empty() -> Self {
        Self {
            tilted_terms: Vec::new(),
            burst_terms: Vec::new(),
            eps_lo: 1,
            eps_weights: Vec::new(),
        }
    }
}

/// Unified exact Compound-Poisson control variate used by `DampedCos`.
pub(super) enum CosTailControl<S: HawkesScalar> {
    Gamma {
        shape: S,
        scale: S,
        by_date: Vec<CpDateWeights<S>>,
        extra_by_date: Vec<GammaDateExtra<S>>,
    },
    Fixed {
        loss: S,
        by_date: Vec<CpDateWeights<S>>,
    },
    Discrete {
        layers: Vec<DiscreteAtomLayer<S>>,
        sparse_atoms: Vec<SparseDiscreteAtom<S>>,
        by_date: Vec<CpDateWeights<S>>,
        sparse_m_lo: usize,
        sparse_w_by_date: Vec<Vec<S>>,
    },
}

impl<S: HawkesScalar> CosTailControl<S> {
    fn date_weights(&self) -> &[CpDateWeights<S>] {
        match self {
            Self::Gamma { by_date, .. }
            | Self::Fixed { by_date, .. }
            | Self::Discrete { by_date, .. } => by_date,
        }
    }
}

type MultiIdx = Vec<(usize, u16)>;

fn inc_sparse_multi_index(counts: &[(usize, u16)], j: usize) -> MultiIdx {
    let mut out = Vec::with_capacity(counts.len() + 1);
    let mut inserted = false;
    for &(idx, c) in counts {
        if !inserted && j <= idx {
            if j == idx {
                out.push((idx, c + 1));
            } else {
                out.push((j, 1));
                out.push((idx, c));
            }
            inserted = true;
        } else {
            out.push((idx, c));
        }
    }
    if !inserted {
        out.push((j, 1));
    }
    out
}

fn multinomial_coeff_f64(counts: &[(usize, u16)]) -> f64 {
    let (mut coeff, mut running) = (1.0_f64, 0usize);
    for &(_, cnt) in counts {
        for r in 1..=cnt as usize {
            running += 1;
            coeff = coeff * running as f64 / r as f64;
        }
    }
    coeff
}

/// Coalesce a loss-sorted `(loss, prob)` slice into at most `max_buckets` contiguous
/// quantile buckets preserving total mass and first moment in `<S: HawkesScalar>`.
fn coalesce_quantile_buckets<S: HawkesScalar>(
    sorted_atoms: &[(S, S)],
    max_buckets: usize,
) -> Vec<(S, S)> {
    let n = sorted_atoms.len();
    if n <= max_buckets || max_buckets == 0 {
        return sorted_atoms.to_vec();
    }
    let total_p: f64 = sorted_atoms.iter().map(|&(_, p)| p.val().max(0.0)).sum();
    let (mut out, mut cum_p, mut idx) = (Vec::with_capacity(max_buckets), 0.0_f64, 0usize);
    for b in 0..max_buckets {
        if idx >= n {
            break;
        }
        let rem_b = max_buckets - b;
        let thresh = if rem_b <= 1 {
            f64::INFINITY
        } else {
            (total_p - cum_p).max(0.0) / rem_b as f64
        };
        let (mut sp, mut spl, mut bp) = (S::zero(), S::zero(), 0.0_f64);
        while idx < n {
            let (l, p) = sorted_atoms[idx];
            sp += p;
            spl += p * l;
            bp += p.val().max(0.0);
            idx += 1;
            if rem_b > 1 && (bp >= thresh || n - idx < rem_b) {
                break;
            }
        }
        cum_p += bp;
        if sp.val() > 0.0 {
            out.push((spl / sp, sp));
        }
    }
    out
}

/// Composite Gauss–Legendre quadrature for `Gamma(shape, scale)` shocks over $(0, \infty)$,
/// resolving the boundary-layer cut `y_cut` and integrating $[x_{\mathrm{mid}}, \infty)$ via $v = e^{-(x - x_{\mathrm{mid}})}$.
fn gamma_shock_quadrature<S: HawkesScalar>(shape: S, scale: S, y_cut: f64) -> Vec<(S, S)> {
    let (s0, b0) = (shape.val(), scale.val());
    let x_cut = (y_cut / b0.max(1e-30)).max(0.0);
    let x_lo = if s0 > 24.0 {
        (s0 - 12.0 * s0.sqrt()).max(0.0)
    } else {
        0.0
    };
    let x_mid = (s0 + 3.0 * s0.sqrt().max(1.0))
        .max(x_cut * 6.0)
        .max(x_lo + 1.0);
    let mut knots = vec![x_lo, x_mid];
    for &k in &[x_cut * 0.5, x_cut * 2.0, x_cut * 6.0, s0] {
        if k > x_lo + 1e-12 && k < x_mid - 1e-12 {
            knots.push(k);
        }
    }
    knots.sort_by(f64::total_cmp);
    knots.dedup_by(|a, b| (*a - *b).abs() <= 1e-6 * b.max(1.0));
    let gl8 = gauss_legendre(8);
    let ln_gam_p1 = ln_gamma_plus_one(shape);
    let ln_gam = ln_gam_p1 - shape.ln();
    let (mut raw, mut w_tot) = (Vec::with_capacity(knots.len() * 8), S::zero());
    for win in knots.windows(2) {
        let (a, b) = (win[0], win[1]);
        if b <= a {
            continue;
        }
        let (ua, ub, inv_p) = if s0 < 1.0 {
            (a.powf(s0), b.powf(s0), 1.0 / s0)
        } else {
            (a, b, 1.0)
        };
        let (half, mid) = (0.5 * (ub - ua), 0.5 * (ua + ub));
        for (&nx, &nw) in gl8.nodes().iter().zip(gl8.weights().iter()) {
            let x = if s0 < 1.0 {
                (mid + half * nx).powf(inv_p)
            } else {
                mid + half * nx
            };
            if x <= 0.0 {
                continue;
            }
            let log_w = if s0 < 1.0 {
                (shape - s0) * x.ln() - x - ln_gam_p1
            } else {
                (shape - 1.0) * x.ln() - x - ln_gam
            };
            if log_w.val() > -700.0 {
                let w = log_w.exp()
                    * if s0 < 1.0 {
                        shape * (half * nw * inv_p)
                    } else {
                        S::from_f64(half * nw)
                    };
                if w.val() > 1e-16 {
                    w_tot += w;
                    raw.push((scale * x, w));
                }
            }
        }
    }
    for (&nx, &nw) in gl8.nodes().iter().zip(gl8.weights().iter()) {
        let v = 0.5 * (nx + 1.0);
        if v <= 0.0 {
            continue;
        }
        let x = x_mid - v.ln();
        let log_w = (shape - 1.0) * x.ln() - x_mid - ln_gam;
        if log_w.val() > -700.0 {
            let w = log_w.exp() * (0.5 * nw);
            if w.val() > 1e-16 {
                w_tot += w;
                raw.push((scale * x, w));
            }
        }
    }
    if raw.is_empty() || w_tot.val() <= 0.0 {
        return vec![(shape * scale, S::one())];
    }
    raw.into_iter().map(|(y, w)| (y, w / w_tot)).collect()
}

/// Convolve a `DiscreteTable` jump law by sparse multi-index up to `max_m_target` jumps, pruning
/// atoms $\ge \text{max\_strike} + 10^{-12}$. Layer `m = 1` is always exact; for overflowed layers,
/// retains top exact sparse multi-indices when they capture $\ge 90\%$ of `< cutoff` mass, and
/// otherwise falls back to a quantile-coalesced discrete-mixture control variate for that layer.
fn convolve_discrete_layers<S: HawkesScalar>(
    losses: &[S],
    probabilities: &[S],
    max_strike: f64,
    max_m_target: usize,
    max_w_by_m: &[f64],
) -> (Vec<DiscreteAtomLayer<S>>, usize, Vec<SparseDiscreteAtom<S>>) {
    const MAX_DISCRETE_CP_ATOMS: usize = 4_096;
    const MAX_DISCRETE_NONEMPTY_M: usize = 64;
    const MAX_DISCRETE_SPARSE_ATOMS: usize = 128;
    const SPARSE_BEAM_WIDTH: usize = 64;
    const MAX_COARSE_BASE_BUCKETS: usize = 32;
    const MAX_COARSE_TOTAL_ATOMS: usize = 2_048;
    if max_m_target == 0 {
        return (Vec::new(), 0, Vec::new());
    }
    let cutoff = max_strike + 1e-12;
    let r = losses.len();
    let mut sorted_idx: Vec<usize> = (0..r).collect();
    sorted_idx.sort_by(|&a, &b| losses[a].val().total_cmp(&losses[b].val()).then(a.cmp(&b)));
    let min_loss = losses[sorted_idx[0]].val();
    let mut suffix_q = vec![S::zero(); r + 1];
    for pos in (0..r).rev() {
        suffix_q[pos] = suffix_q[pos + 1] + probabilities[sorted_idx[pos]];
    }
    let q_total = suffix_q[0];

    let mut m1_atoms = Vec::new();
    let mut pruned = S::zero();
    for (pos, &j) in sorted_idx.iter().enumerate() {
        if losses[j].val() < cutoff {
            m1_atoms.push((losses[j], probabilities[j]));
        } else {
            pruned += suffix_q[pos];
            break;
        }
    }
    let m1_count = m1_atoms.len();
    let mut layers = Vec::with_capacity(max_m_target.min(MAX_DISCRETE_NONEMPTY_M));
    layers.push(DiscreteAtomLayer {
        atoms: m1_atoms,
        pruned_prob: pruned,
    });
    if max_m_target == 1 {
        return (layers, 1, Vec::new());
    }

    let mut cur_map: BTreeMap<MultiIdx, (S, S)> = BTreeMap::new();
    let mut m_cap = max_m_target;
    let mut overflow_m: Option<usize> = None;

    if m1_count > MAX_DISCRETE_CP_ATOMS {
        m_cap = 1;
        overflow_m = Some(2);
    } else {
        for &j in sorted_idx.iter().take(m1_count) {
            cur_map.insert(vec![(j, 1)], (losses[j], probabilities[j]));
        }
        let mut total_atoms = m1_count;
        for m in 2..=max_m_target {
            if cur_map.is_empty() {
                pruned *= q_total;
                layers.push(DiscreteAtomLayer {
                    atoms: Vec::new(),
                    pruned_prob: pruned,
                });
                continue;
            }
            if m > MAX_DISCRETE_NONEMPTY_M {
                m_cap = m - 1;
                break;
            }
            let budget = MAX_DISCRETE_CP_ATOMS.saturating_sub(total_atoms);
            let mut next_map: BTreeMap<MultiIdx, (S, S)> = BTreeMap::new();
            let mut next_pruned = pruned * q_total;
            let mut overflowed = false;
            for (counts, &(atom_loss, atom_prob)) in &cur_map {
                let al_v = atom_loss.val();
                for (pos, &j) in sorted_idx.iter().enumerate() {
                    if al_v + losses[j].val() < cutoff {
                        let contrib = atom_prob * probabilities[j];
                        let next_counts = inc_sparse_multi_index(counts, j);
                        if let Some(entry) = next_map.get_mut(&next_counts) {
                            entry.1 += contrib;
                        } else if next_map.len() < budget {
                            let sym_loss = next_counts
                                .iter()
                                .fold(S::zero(), |a, &(i, c)| a + losses[i] * c as f64);
                            next_map.insert(next_counts, (sym_loss, contrib));
                        } else {
                            overflowed = true;
                            break;
                        }
                    } else {
                        next_pruned += atom_prob * suffix_q[pos];
                        break;
                    }
                }
                if overflowed {
                    break;
                }
            }
            if overflowed {
                m_cap = m - 1;
                overflow_m = Some(m);
                break;
            }
            total_atoms += next_map.len();
            layers.push(DiscreteAtomLayer {
                atoms: next_map.values().copied().collect(),
                pruned_prob: next_pruned,
            });
            cur_map = next_map;
            pruned = next_pruned;
        }
    }

    let Some(start_m) = overflow_m else {
        return (layers, m_cap, Vec::new());
    };
    let m_hi_limit = max_m_target
        .min(MAX_DISCRETE_NONEMPTY_M)
        .min(((cutoff / min_loss).ceil() as usize).saturating_sub(1));
    if m_hi_limit < start_m {
        return (layers, m_cap, Vec::new());
    }

    let mut base_top: Vec<usize> = (0..r)
        .filter(|&j| losses[j].val() < cutoff && probabilities[j].val() > 0.0)
        .collect();
    base_top.sort_by(|&a, &b| {
        probabilities[b]
            .val()
            .total_cmp(&probabilities[a].val())
            .then(a.cmp(&b))
    });
    if base_top.is_empty() {
        return (layers, m_cap, Vec::new());
    }
    let ext_base = &base_top[..base_top.len().min(SPARSE_BEAM_WIDTH)];

    let mut frontier: Vec<(MultiIdx, f64, f64)> = if cur_map.is_empty() {
        ext_base
            .iter()
            .map(|&j| (vec![(j, 1)], losses[j].val(), probabilities[j].val()))
            .collect()
    } else {
        let mut f: Vec<_> = cur_map
            .into_iter()
            .filter(|(_, (_, p))| p.val() > 0.0)
            .map(|(k, (l, p))| (k, l.val(), p.val()))
            .collect();
        f.sort_by(|a, b| b.2.total_cmp(&a.2).then(a.0.cmp(&b.0)));
        f.truncate(SPARSE_BEAM_WIDTH);
        f
    };

    let base_buckets = coalesce_quantile_buckets(&layers[0].atoms, MAX_COARSE_BASE_BUCKETS);
    let m_coarse_hi = m_hi_limit.min(32);
    let n_coarse_layers = m_coarse_hi.saturating_sub(start_m - 1).max(1);
    let per_layer_cap = (MAX_COARSE_TOTAL_ATOMS / n_coarse_layers).clamp(16, 128);
    let mut cur_coarse: Vec<(S, S)> = if m_cap == 1 {
        base_buckets.clone()
    } else {
        let mut prev = layers[m_cap - 1].atoms.clone();
        prev.sort_by(|a, b| a.0.val().total_cmp(&b.0.val()));
        coalesce_quantile_buckets(&prev, per_layer_cap)
    };

    let mut pool: Vec<(f64, usize, f64, MultiIdx)> = Vec::new();
    let mut coarse_atoms: Vec<SparseDiscreteAtom<S>> = Vec::new();
    for m in start_m..=m_hi_limit {
        let mut next_layer: Vec<(MultiIdx, f64, f64)> = Vec::new();
        if !frontier.is_empty() && min_loss * (m as f64) < cutoff {
            let mut seen: BTreeSet<MultiIdx> = BTreeSet::new();
            for (parent, parent_loss, _) in frontier.iter().take(SPARSE_BEAM_WIDTH) {
                for &j in ext_base {
                    let nl = *parent_loss + losses[j].val();
                    if nl < cutoff {
                        let cand = inc_sparse_multi_index(parent, j);
                        if seen.insert(cand.clone()) {
                            let pv = cand
                                .iter()
                                .fold(multinomial_coeff_f64(&cand), |p, &(i, c)| {
                                    p * probabilities[i].val().powi(c as i32)
                                });
                            if pv > 0.0 {
                                next_layer.push((cand, nl, pv));
                            }
                        }
                    }
                }
            }
            next_layer.sort_by(|a, b| b.2.total_cmp(&a.2).then(a.0.cmp(&b.0)));
            next_layer.truncate(MAX_DISCRETE_SPARSE_ATOMS);
        }
        let exact_mass_m: f64 = next_layer.iter().map(|x| x.2).sum();

        let mut coarse_layer: Vec<(S, S)> = Vec::new();
        let mut coarse_mass_m = 0.0_f64;
        if m <= m_coarse_hi && !cur_coarse.is_empty() {
            let mut pairs = Vec::new();
            for &(la, pa) in &cur_coarse {
                let la_v = la.val();
                for &(lb, pb) in &base_buckets {
                    if la_v + lb.val() < cutoff {
                        pairs.push((la + lb, pa * pb));
                    } else {
                        break;
                    }
                }
            }
            pairs.sort_by(|a, b| a.0.val().total_cmp(&b.0.val()));
            coarse_mass_m = pairs.iter().map(|&(_, p)| p.val().max(0.0)).sum();
            coarse_layer = coalesce_quantile_buckets(&pairs, per_layer_cap);
            cur_coarse = coarse_layer.clone();
        }
        if !coarse_layer.is_empty() && exact_mass_m < 0.90 * coarse_mass_m {
            coarse_atoms.extend(
                coarse_layer
                    .into_iter()
                    .map(|(loss, prob)| SparseDiscreteAtom { m, loss, prob }),
            );
        } else {
            let wm = max_w_by_m.get(m).copied().unwrap_or(0.0);
            for (cand, _, pv) in &next_layer {
                pool.push((wm * *pv, m, *pv, cand.clone()));
            }
        }
        frontier = next_layer;
    }

    pool.sort_by(|a, b| {
        b.0.total_cmp(&a.0)
            .then(a.1.cmp(&b.1))
            .then(b.2.total_cmp(&a.2))
            .then(a.3.cmp(&b.3))
    });
    pool.truncate(MAX_DISCRETE_SPARSE_ATOMS);
    let mut sparse_atoms: Vec<SparseDiscreteAtom<S>> = pool
        .into_iter()
        .map(|(_, m, _, counts)| {
            let mut loss = S::zero();
            let mut prob = S::from_f64(multinomial_coeff_f64(&counts));
            for &(idx, cnt) in &counts {
                loss += losses[idx] * cnt as f64;
                for _ in 0..cnt {
                    prob *= probabilities[idx];
                }
            }
            SparseDiscreteAtom { m, loss, prob }
        })
        .collect();
    sparse_atoms.extend(coarse_atoms);
    (layers, m_cap, sparse_atoms)
}

/// Build per-date exact Compound-Poisson (or zero-self-excitation PGF Taylor) weights.
#[allow(clippy::too_many_arguments)]
fn build_cp_date_weights<S: HawkesScalar>(
    t: f64,
    p0: S,
    log_p0: S,
    lam_base: S,
    c_ext: &[S],
    has_ext: bool,
    m_base: usize,
    m_lo: usize,
    m_hi: usize,
) -> CpDateWeights<S> {
    let lam_eff = -log_p0;
    if t <= 0.0 || m_hi < m_lo {
        let rem_mass = if t <= 0.0 {
            S::zero()
        } else if !has_ext {
            -log_p0.exp_m1()
        } else {
            S::one() - p0
        };
        return CpDateWeights {
            m_lo: 1,
            weights: Vec::new(),
            rem_mass,
        };
    }
    if !has_ext && m_lo == 1 {
        let mut weights = Vec::with_capacity(m_hi);
        let mut w = p0;
        for m in 1..=m_hi {
            w = w * lam_eff / m as f64;
            weights.push(w);
        }
        let rem_mass = if lam_eff.val() < 0.75 * (m_hi + 1) as f64 {
            let (mut rem, mut tail_w) = (S::zero(), w);
            for j in (m_hi + 1)..=(m_hi + 2_000) {
                tail_w = tail_w * lam_eff / j as f64;
                rem += tail_w;
                if j >= m_hi + 28 && tail_w.val() <= rem.val() * 1e-16 {
                    break;
                }
            }
            rem
        } else {
            regularized_gamma_pq(S::from_f64((m_hi + 1) as f64), lam_eff).0
        };
        return CpDateWeights {
            m_lo: 1,
            weights,
            rem_mass,
        };
    }
    let log_pois = |lam: S, ln_lam: S, m: usize| -> S {
        if m == 0 {
            (-lam).exp()
        } else {
            (-lam + ln_lam * m as f64 - ln_gamma_plus_one(m as f64)).exp()
        }
    };
    if !has_ext || m_lo > 1 {
        if has_ext && !c_ext.is_empty() && c_ext[0].val() > -275.0 && lam_base.val() > 1e-12 {
            let r_cap = c_ext.len().saturating_sub(1);
            let mut q = Vec::with_capacity(r_cap + 1);
            let q0 = c_ext[0].exp();
            q.push(q0);
            let mut q_cum = q0.val();
            for n in 1..=r_cap {
                let acc = (1..=n).fold(S::zero(), |a, r| a + c_ext[r] * q[n - r] * r as f64);
                let qn = acc / n as f64;
                q.push(qn);
                q_cum += qn.val();
                if 1.0 - q_cum <= 1e-15 {
                    break;
                }
            }
            let r_used = q.len() - 1;
            let lam_b_v = lam_base.val();
            let j_lo = if lam_b_v > 81.0 {
                (lam_b_v - 9.0 * lam_b_v.sqrt()).floor().max(1.0) as usize
            } else {
                0
            };
            let j_hi = poisson_upper_quantile(lam_b_v, 1e-15).min(j_lo + 400);
            let ln_lb = lam_base.ln();
            let p_base: Vec<S> = (j_lo..=j_hi)
                .map(|j| log_pois(lam_base, ln_lb, j))
                .collect();
            let (out_lo, out_hi) = (j_lo.max(1), (j_hi + r_used).min(j_lo.max(1) + 464));
            let mut weights = Vec::with_capacity(out_hi - out_lo + 1);
            let mut w_sum = S::zero();
            for m in out_lo..=out_hi {
                let acc = (m.saturating_sub(j_hi)..=r_used.min(m - j_lo))
                    .fold(S::zero(), |a, r| a + q[r] * p_base[m - r - j_lo]);
                w_sum += acc;
                weights.push(acc);
            }
            return CpDateWeights {
                m_lo: out_lo,
                weights,
                rem_mass: S::one() - p0 - w_sum,
            };
        }
        let ln_lam = lam_eff.ln();
        let mut weights = Vec::with_capacity(m_hi - m_lo + 1);
        let mut w_sum = S::zero();
        for m in m_lo..=m_hi {
            let w = log_pois(lam_eff, ln_lam, m);
            w_sum += w;
            weights.push(w);
        }
        return CpDateWeights {
            m_lo,
            weights,
            rem_mass: S::one() - p0 - w_sum,
        };
    }

    let r_cap = c_ext.len().saturating_sub(1);
    let mut w_all = Vec::with_capacity(m_hi + 1);
    w_all.push(p0);
    let (mut w_sum, mut cum_p) = (S::zero(), p0.val());
    for m in 1..=m_hi {
        let acc = if r_cap == 0 {
            lam_base * w_all[m - 1]
        } else {
            (1..=m.min(r_cap)).fold(S::zero(), |a, r| {
                a + (if r == 1 {
                    lam_base + c_ext[1]
                } else {
                    c_ext[r]
                }) * w_all[m - r]
                    * r as f64
            })
        };
        let wm = acc / m as f64;
        w_all.push(wm);
        w_sum += wm;
        cum_p += wm.val();
        if m >= m_base && 1.0 - cum_p <= 1e-15 {
            break;
        }
    }
    w_all.remove(0);
    CpDateWeights {
        m_lo: 1,
        weights: w_all,
        rem_mass: S::one() - p0 - w_sum,
    }
}

/// Deterministic zero-contagion baseline intensity $\mu_0(\xi)$ solving $\mu_0' = \kappa(\theta - \mu_0)$.
fn baseline_intensity_at<S: HawkesScalar>(p: &HawkesContagionParams<S>, xi: f64) -> S {
    if xi <= 0.0 {
        return p.initial_intensity;
    }
    let kappa = p.mean_reversion;
    let mut mu = p.initial_intensity * (-kappa * xi).exp();
    for (seg_a, seg_b, theta_r) in p.baseline.segments_up_to(xi) {
        mu -= theta_r * (-kappa * (xi - seg_b)).exp() * (-kappa * (seg_b - seg_a)).exp_m1();
    }
    mu
}

/// Build exact auxiliary Gamma-mixture control terms for `Gamma`/`Exponential` severities under
/// active self-excitation and/or severe exogenous macro-shock bursts, updating `dw.rem_mass` identically.
#[allow(clippy::too_many_arguments)]
fn build_gamma_date_extra<S: HawkesScalar>(
    p: &HawkesContagionParams<S>,
    p_primal: &HawkesContagionParams<f64>,
    t: f64,
    shape: S,
    scale: S,
    p0: S,
    lam_base: S,
    r_cap: usize,
    has_ext: bool,
    dw: &mut CpDateWeights<S>,
) -> GammaDateExtra<S> {
    if t <= 0.0 || (p_primal.self_excitation <= 0.0 && !has_ext) {
        return GammaDateExtra::empty();
    }
    let (kappa, kappa_p) = (p.mean_reversion, p_primal.mean_reversion);
    let gl16 = gauss_legendre(16);
    let (mut extra, mut extra_mass, mut c1_base) = (GammaDateExtra::empty(), S::zero(), S::zero());

    if p_primal.self_excitation > 0.0 {
        let mut pts = vec![0.0, t];
        pts.extend(
            p.baseline
                .knot_times
                .iter()
                .filter(|&&k| k > 0.0 && k < t)
                .map(|&k| t - k),
        );
        if kappa_p > 0.0 {
            for &mult in &[4.0, 36.0] {
                if mult / kappa_p < t {
                    pts.push(mult / kappa_p);
                }
            }
        }
        pts.sort_by(f64::total_cmp);
        pts.dedup_by(|a, b| (*a - *b).abs() <= 1e-12 * t.max(1.0));
        let r_max = p_primal.self_excitation * scale.val() * (-linear_b0(kappa_p, t));
        let alpha_t = if dw.m_lo == 1 && p0.val() > 1e-120 {
            (-(r_max / 3.0).powi(2)).exp()
        } else {
            0.0
        };
        let use_t1 = alpha_t > 1e-12;
        let tilt_w = if use_t1 { alpha_t } else { 0.0 };
        let mut i0 = S::zero();
        for win in pts.windows(2) {
            let (half, mid) = (0.5 * (win[1] - win[0]), 0.5 * (win[0] + win[1]));
            for (&nx, &nw) in gl16.nodes().iter().zip(gl16.weights().iter()) {
                let (tau_q, w_q) = (mid + half * nx, half * nw);
                let (b0_q, mu0_q) = (linear_b0(kappa, tau_q), baseline_intensity_at(p, t - tau_q));
                i0 += mu0_q * (-b0_q) * w_q;
                if use_t1 {
                    let s_q = S::one() - scale * p.self_excitation * b0_q;
                    let tw = p0 * mu0_q * (w_q * tilt_w) * (-shape * s_q.ln()).exp();
                    extra_mass += tw;
                    extra.tilted_terms.push((tw, shape, scale / s_q));
                }
            }
        }
        if use_t1 {
            let sub_w = -p0 * lam_base * tilt_w;
            extra_mass += sub_w;
            extra.tilted_terms.push((sub_w, shape, scale));
        }
        c1_base = shape * scale * p.self_excitation * i0;
        if !dw.weights.is_empty() && c1_base.val() > 0.0 {
            let n_w = dw.weights.len();
            let pair_p0 = dw.m_lo == 1 && p0.val() > 1e-120;
            let include_m1 = pair_p0 && tilt_w < 1.0;
            extra.eps_lo = if include_m1 {
                1
            } else if pair_p0 {
                2
            } else {
                dw.m_lo + 1
            };
            extra.eps_weights.reserve(n_w + 1 + usize::from(include_m1));
            if include_m1 {
                let cw0 = -c1_base * p0 * (1.0 - tilt_w);
                extra_mass += cw0;
                extra.eps_weights.push(cw0);
            }
            for idx in 0..=n_w {
                let w1 = if idx < n_w {
                    dw.weights[idx]
                } else {
                    S::zero()
                };
                let w2 = if idx > 0 {
                    dw.weights[idx - 1]
                } else if pair_p0 {
                    p0
                } else {
                    S::zero()
                };
                let cw = -c1_base * (w1 - w2);
                extra_mass += cw;
                extra.eps_weights.push(cw);
            }
        }
    }

    let ext_rate = if has_ext {
        p_primal.ext_excitation * p_primal.ext_shock_distribution.primal_mean()
    } else {
        0.0
    };
    let ext_burst = ext_rate * (-linear_b0(kappa_p, t));
    if has_ext && ext_burst > 64.0 && shape.val() * ext_burst < 8.0 {
        let p0_sh = (-p.ext_arrival_rate * t).exp();
        let a_max = p_primal.ext_excitation * (-linear_b0(kappa_p, t));
        let y_cut = if a_max > 0.0 {
            (r_cap + 1) as f64 / a_max
        } else {
            0.0
        };
        let y_nodes: Vec<(S, S)> = match &p.ext_shock_distribution {
            HawkesJumpDistribution::Fixed { loss } => vec![(*loss, S::one())],
            HawkesJumpDistribution::DiscreteTable {
                losses,
                probabilities,
            } => {
                let mut pairs: Vec<(S, S)> = losses
                    .iter()
                    .copied()
                    .zip(probabilities.iter().copied())
                    .collect();
                if pairs.len() > 32 {
                    pairs.sort_by(|a, b| a.0.val().total_cmp(&b.0.val()));
                    coalesce_quantile_buckets(&pairs, 32)
                } else {
                    pairs
                }
            }
            HawkesJumpDistribution::Exponential { mean } => {
                gamma_shock_quadrature(S::one(), *mean, y_cut)
            }
            HawkesJumpDistribution::Gamma {
                shape: sy,
                scale: by,
            } => gamma_shock_quadrature(*sy, *by, y_cut),
        };
        let has_self = p_primal.self_excitation > 0.0;
        let eta_kap = if has_self {
            shape * scale * p.self_excitation
        } else {
            S::zero()
        };
        let i1_fn = |tau: f64| -> S {
            let kt = kappa * tau;
            if kt.val().abs() < 1e-4 {
                S::from_f64(0.5 * tau * tau) * (S::one() - kt * (2.0 / 3.0) + kt * kt * 0.25)
            } else {
                (-(-kt).exp_m1() - kt * (-kt).exp()) / (kappa * kappa)
            }
        };
        let r_a = S::from_f64((r_cap + 1) as f64);
        let tail_prob = |mu: S| {
            if r_cap > 0 {
                regularized_gamma_pq(r_a, mu).0
            } else {
                -(-mu).exp_m1()
            }
        };
        let gl8 = gauss_legendre(8);
        for &(y_node, y_w) in &y_nodes {
            let y_rate = (p_primal.ext_excitation * y_node.val()).max(1e-12);
            let t_bl = ((r_cap as f64 + 60.0) / y_rate).min(t);
            let t_mid = (10.0 * t_bl).min(t);
            for &(pa, pb, is_bl) in &[(0.0, t_bl, true), (t_bl, t_mid, false), (t_mid, t, false)] {
                if pb <= pa {
                    continue;
                }
                let (nodes, weights) = if is_bl {
                    (gl16.nodes(), gl16.weights())
                } else {
                    (gl8.nodes(), gl8.weights())
                };
                let (half, mid) = (0.5 * (pb - pa), 0.5 * (pa + pb));
                for (&nx, &nw) in nodes.iter().zip(weights.iter()) {
                    let tau = mid + half * nx;
                    let mu_s = -p.ext_excitation * linear_b0(kappa, tau) * y_node;
                    let p_tail = tail_prob(mu_s);
                    if p_tail.val() > 1e-15 {
                        let (mu_tot, wq) = (
                            lam_base + mu_s,
                            p0_sh * p.ext_arrival_rate * (half * nw) * y_w * p_tail,
                        );
                        extra_mass += wq;
                        if mu_tot.val() > 48.0 {
                            let d_mu = ((mu_tot * 3.0).ln() * 0.5).exp();
                            extra.burst_terms.push((wq / 6.0, (mu_tot - d_mu) * shape));
                            extra.burst_terms.push((wq * (2.0 / 3.0), mu_tot * shape));
                            extra.burst_terms.push((wq / 6.0, (mu_tot + d_mu) * shape));
                        } else {
                            extra.burst_terms.push((wq, mu_tot * shape));
                        }
                        if has_self {
                            let cw =
                                wq * (c1_base + eta_kap * p.ext_excitation * y_node * i1_fn(tau));
                            extra.burst_terms.push((cw, (mu_tot + 2.0) * shape + 1.0));
                            extra.burst_terms.push((-cw, (mu_tot + 1.0) * shape + 1.0));
                        }
                    }
                }
            }
        }
        if p_primal.ext_arrival_rate * t <= 1.0 {
            let gl5 = gauss_legendre(5);
            let mut m1_samples = Vec::with_capacity(y_nodes.len() * 5);
            for &(yv, yw) in &y_nodes {
                for (&x, &w) in gl5.nodes().iter().zip(gl5.weights().iter()) {
                    m1_samples.push((
                        -p.ext_excitation * linear_b0(kappa, 0.5 * t * (x + 1.0)) * yv,
                        yw * (0.5 * w),
                    ));
                }
            }
            m1_samples.sort_by(|a, b| a.0.val().total_cmp(&b.0.val()));
            let m1_q = coalesce_quantile_buckets(&m1_samples, 25);
            let pref2 = p0_sh * (p.ext_arrival_rate * t) * (p.ext_arrival_rate * t);
            for i1 in 0..m1_q.len() {
                for i2 in i1..m1_q.len() {
                    let m12 = m1_q[i1].0 + m1_q[i2].0;
                    let p_tail2 = tail_prob(m12);
                    if p_tail2.val() > 1e-15 {
                        let wq = pref2
                            * m1_q[i1].1
                            * m1_q[i2].1
                            * (if i1 == i2 { 0.5 } else { 1.0 })
                            * p_tail2;
                        extra_mass += wq;
                        extra.burst_terms.push((wq, (lam_base + m12) * shape));
                    }
                }
            }
        }
    }

    dw.rem_mass -= extra_mass;
    extra
}

/// Exact perturbation $\Delta_d(u) = \ln\phi_d(u) - \Lambda_{\mathrm{base}, d}(M_\ell(u) - 1)$
/// when primal `self_excitation == 0` and exogenous shocks are absent. Primal output is
/// identically zero, while AD lanes propagate exact derivatives w.r.t. `self_excitation` at `0`.
fn solve_zero_self_delta<S: HawkesScalar>(
    p: &HawkesContagionParams<S>,
    p_primal: &HawkesContagionParams<f64>,
    horizons: &[f64],
    tau_grid: &[f64],
    u: HawkesComplex<S>,
    m_l: HawkesComplex<S>,
    cfg: HawkesRiccatiConfig,
) -> HResult<Vec<HawkesComplex<S>>> {
    let clock = super::riccati_clock(p_primal.mean_reversion, *tau_grid.last().unwrap(), 0.);
    let p = &*p.on_clock(clock);
    let kappa = p.mean_reversion;
    let kappa_p = kappa.val();
    let m_m1 = m_l.c_sub(HawkesComplex::c_one());
    let b_lin_at = |tau: f64| -> HawkesComplex<S> { m_m1.c_scale(-linear_b0(kappa, tau)) };
    let b_lin_inf = if kappa_p > 0.0 {
        m_m1.c_scale(S::one() / kappa)
    } else {
        HawkesComplex::c_zero()
    };
    let t_eq = if kappa_p > 0.0 {
        36.0 / kappa_p
    } else {
        f64::INFINITY
    };

    let rhs = |tau: f64, st: [S; 2]| -> HResult<[S; 4]> {
        let db = HawkesComplex::c_new(st[0], st[1]);
        let b_tot = b_lin_at(tau).c_add(db);
        let ml_cur = p
            .loss_distribution
            .mgf(u.c_add(b_tot.c_scale(p.self_excitation)))?;
        let d_db = db.c_scale(-kappa).c_add(ml_cur.c_sub(m_l));
        Ok([d_db.re, d_db.im, db.re, db.im])
    };
    let apply_eq = |st: [S; 4], rem: f64| -> HResult<[S; 4]> {
        let mut db = HawkesComplex::c_new(st[0], st[1]);
        for _ in 0..2 {
            let b_tot = b_lin_inf.c_add(db);
            let (ml_cur, dml_cur) = p
                .loss_distribution
                .mgf_and_deriv(u.c_add(b_tot.c_scale(p.self_excitation)))?;
            let f = db.c_scale(-kappa).c_add(ml_cur.c_sub(m_l));
            let df = dml_cur
                .c_scale(p.self_excitation)
                .c_sub(HawkesComplex::c_real(kappa));
            db = db.c_sub(f.c_div(df));
        }
        Ok([db.re, db.im, st[2] + db.re * rem, st[3] + db.im * rem])
    };

    let mut st = [S::zero(); 4];
    let mut db_tab = Vec::with_capacity(tau_grid.len());
    let mut idb_tab = Vec::with_capacity(tau_grid.len());
    db_tab.push(HawkesComplex::c_zero());
    idb_tab.push(HawkesComplex::c_zero());

    for w in tau_grid.windows(2) {
        let t_a = w[0] * clock;
        let duration = (w[1] - w[0]) * clock;
        let span = (t_eq - t_a).max(0.).min(duration);
        if span > 0. {
            let n_sub = ((span * kappa_p.max(0.25) / 0.06).ceil() as usize)
                .min(600)
                .max(cfg.min_steps_per_panel.max(4));
            if n_sub > cfg.max_steps_per_panel {
                return Err(HawkesContagionError::ExplosionOrStripBreach(
                    "COS perturbation exceeded max_steps_per_panel".into(),
                ));
            }
            let h = span / n_sub as f64;
            let mut tau = t_a;
            for _ in 0..n_sub {
                let k1 = rhs(tau, [st[0], st[1]])?;
                st = cash_karp_step(st, k1, h, |c, state| rhs(tau + c * h, state))?[0];
                tau += h;
            }
        }
        if duration > span {
            st = apply_eq(st, duration - span)?;
        }
        db_tab.push(HawkesComplex::c_new(st[0], st[1]));
        idb_tab.push(HawkesComplex::c_new(st[2], st[3]));
        if !p.baseline.is_flat() {
            st[2..].fill(S::zero());
        }
    }

    let integral = baseline_transform(p, tau_grid, &db_tab, idb_tab, clock);
    let mut out = Vec::with_capacity(horizons.len());
    for &t in horizons {
        if t <= 0.0 {
            out.push(HawkesComplex::c_zero());
            continue;
        }
        let it = lookup_tau_idx(tau_grid, t);
        let da_base = integral(t);
        out.push(da_base.c_add(db_tab[it].c_scale(p.initial_intensity)));
    }
    Ok(out)
}

/// Loss-law or damped-COS table shared across tranches and payment dates.
pub(super) enum SharedLossCache<S: HawkesScalar> {
    FixedCounts {
        loss: S,
        pmf_by_date: Vec<Vec<S>>,
    },
    DampedCos {
        b: f64,
        alpha: f64,
        tail_control: CosTailControl<S>,
        re_tilde_phi: Vec<Vec<S>>,
    },
}

impl<S: HawkesScalar> SharedLossCache<S> {
    pub(super) fn build(
        p: &HawkesContagionParams<S>,
        horizons: &[f64],
        max_strike: f64,
        cfg: HawkesFourierConfig,
    ) -> HResult<Self> {
        validate_damping_alpha(cfg.damping_alpha, max_strike)?;
        let p_primal = p.primal();
        let max_t = horizons.iter().copied().fold(0.0_f64, f64::max);
        let mom = compute_moments_inner(&p_primal, max_t, cfg.riccati.enforce_subcritical)?;
        let (e_n, e_l, std_l) = (mom[1], mom[2], mom[5].max(0.0).sqrt());

        if cfg.method == HawkesInversionMethod::Auto
            && let HawkesJumpDistribution::Fixed { loss } = p.loss_distribution
        {
            let counts = if loss.val() >= max_strike {
                // Every requested layer is exhausted on the first arrival.
                // Only this payoff cache may group all positive counts.
                let zero = zero_self_cumulants_multi(p, horizons, 0)?;
                Some(
                    zero.p0_by_date
                        .into_iter()
                        .zip(zero.log_p0_by_date)
                        .map(|(p0, log)| vec![p0, -log.exp_m1()])
                        .collect(),
                )
            } else {
                resolved_count_grid(p, &p_primal, horizons, &mom, 0, cfg)?
            };
            if let Some(pmf_by_date) = counts {
                return Ok(Self::FixedCounts { loss, pmf_by_date });
            }
        }

        // Size a compact exponentially-damped COS domain b on [0, max_strike]:
        // wrap-around from L_t >= b onto [0, max_strike] is attenuated by exp(-2 * alpha * (b - max_strike)).
        let trunc = cfg.truncation_std_devs.max(12.0);
        let (mu_l, m2_l) = p_primal.loss_distribution.raw_moments();
        let (n_branch, cluster_mult, m_burst) = conditional_burst_scales(&p_primal, max_t, trunc);
        let single_jump = jump_upper_scale(&p_primal.loss_distribution, trunc);
        let one_m_b = (1.0 - n_branch).max(0.05);
        let var_l = (m2_l - mu_l * mu_l).max(0.0);
        let cluster_std = ((var_l + n_branch * mu_l * mu_l) / (one_m_b * one_m_b * one_m_b)).sqrt();
        let self_cluster_scale =
            (single_jump * cluster_mult).max(mu_l * cluster_mult + trunc * cluster_std);
        let burst_loss_scale = if m_burst > 0.0 {
            let k_ext = poisson_upper_quantile(p_primal.ext_arrival_rate * max_t, 1e-14) as f64;
            let ext_mean = k_ext * m_burst;
            ext_mean * mu_l + trunc * (ext_mean * m2_l).sqrt() * cluster_mult
        } else {
            0.0
        };
        let cond_loss_scale = self_cluster_scale.max(burst_loss_scale);

        let strike_floor = max_strike.max(1e-4);
        let raw_b = (e_l + trunc * std_l)
            .max(max_strike + cond_loss_scale)
            .max(2.0 * cond_loss_scale)
            .max(1.25 * strike_floor);
        if !raw_b.is_finite() || raw_b <= 0.0 {
            return Err(HawkesContagionError::InvalidInput(
                "non-finite COS truncation domain".into(),
            ));
        }
        let (b, alpha) = if let Some(user_alpha) = cfg.damping_alpha {
            let b_cap = max_strike + (18.0 / user_alpha).max(0.25 * strike_floor);
            let b_eff = raw_b.min(b_cap).max(1.25 * strike_floor);
            (b_eff, user_alpha)
        } else {
            let b_max = 4.0 * strike_floor;
            let b_eff = raw_b.min(b_max);
            let base_alpha = 1.5 / b_eff;
            let alpha_eff = if raw_b > b_eff {
                base_alpha.max(16.0 / (b_eff - max_strike).max(0.1 * strike_floor))
            } else {
                base_alpha
            };
            (b_eff, alpha_eff)
        };
        if !b.is_finite() || b <= 0.0 || !alpha.is_finite() || alpha <= 0.0 {
            return Err(HawkesContagionError::InvalidInput(
                "invalid COS domain or damping_alpha".into(),
            ));
        }

        let has_ext = p.has_external_shocks();
        let gamma_params = match &p_primal.loss_distribution {
            HawkesJumpDistribution::Exponential { mean } => Some((1.0, *mean)),
            HawkesJumpDistribution::Gamma { shape, scale } => Some((*shape, *scale)),
            _ => None,
        };
        let auto_cap = if let Some((shape, _)) = gamma_params
            && (p_primal.self_excitation > 0.0 || has_ext)
        {
            let cap_blend = ((1.5 - shape) / 0.5).clamp(0.0, 1.0);
            4_096 + (4_096.0 * cap_blend).round() as usize
        } else {
            4_096
        };
        let min_t = horizons
            .iter()
            .copied()
            .filter(|&t| t > 0.0)
            .fold(max_t, f64::min);
        let time_scale = if max_t > 0.0 {
            (min_t / max_t).clamp(1e-4, 1.0).sqrt()
        } else {
            1.0
        };
        let min_bw_terms = if let Some((shape, scale)) = gamma_params {
            let base_mult = 12.0 / shape.clamp(1.0, 2.0);
            let mult = if shape < 1.5 && (p_primal.self_excitation > 0.0 || has_ext) {
                let b_lin = ((1.5 - shape) / 1.0).clamp(0.0, 1.0);
                let blend = b_lin * b_lin;
                let target = if p_primal.self_excitation > 0.0 {
                    (48.0 * (1.0 + 3.0 * n_branch / (1.0 - n_branch).max(0.15))).min(200.0)
                } else if m_burst > 64.0 {
                    200.0
                } else {
                    100.0
                };
                base_mult + blend * (target - base_mult)
            } else {
                base_mult
            };
            (mult * b * (1.0 + alpha * scale) / (PI * scale)).ceil() as usize
        } else {
            let min_atom = match &p_primal.loss_distribution {
                HawkesJumpDistribution::Fixed { loss } => *loss,
                HawkesJumpDistribution::DiscreteTable { losses, .. } => losses
                    .iter()
                    .copied()
                    .fold(f64::INFINITY, f64::min)
                    .max(1e-9),
                _ => unreachable!(),
            };
            let min_std = (std_l * time_scale).max(min_atom);
            let smooth_bw = if (e_n >= 16.0 || m_burst > 0.0) && std_l > 0.0 {
                (10.0 * b / (PI * min_std)).ceil() as usize
            } else {
                0
            };
            smooth_bw.max((1280.0 * (b / 0.5).max(1.0).sqrt()).ceil() as usize)
        };
        let mut n_terms = cfg.cos_terms.max(min_bw_terms.clamp(64, auto_cap)).max(64);

        let max_ext_order = if has_ext {
            let mut max_ord = 0usize;
            for &t in horizons {
                if t <= 0.0 {
                    continue;
                }
                let est = baseline_moments(&p_primal, t).1 + p_primal.ext_arrival_rate * t;
                if est <= 275.0 {
                    max_ord = max_ord.max(poisson_upper_quantile(est, 1e-15).max(2));
                }
            }
            let strike_ord = match p_primal.loss_distribution {
                HawkesJumpDistribution::Fixed { loss } => {
                    ((max_strike / loss).ceil() as usize).saturating_add(2)
                }
                HawkesJumpDistribution::DiscreteTable { ref losses, .. } => {
                    let min_a = losses
                        .iter()
                        .copied()
                        .fold(f64::INFINITY, f64::min)
                        .max(1e-9);
                    ((max_strike / min_a).ceil() as usize).saturating_add(2)
                }
                _ => poisson_upper_quantile(e_n.min(40.0), 1e-15),
            };
            max_ord.max(strike_ord).min(64)
        } else {
            0
        };

        let cum = zero_self_cumulants_multi(p, horizons, max_ext_order)?;
        let date_target = |d: usize, t: f64, gamma_shape: Option<f64>| -> (usize, usize, usize) {
            if t <= 0.0 {
                return (0, 1, 0);
            }
            let lam_v = (-cum.log_p0_by_date[d].val()).max(0.0);
            let smooth_skip = lam_v > 250.0 && gamma_shape.is_none_or(|sh| sh * lam_v >= 8.0);
            if cum.p0_by_date[d].val() > 1e-120 && !smooth_skip {
                let mb = poisson_upper_quantile(lam_v, 1e-15).max(2);
                (
                    mb,
                    1,
                    if has_ext {
                        (mb + max_ext_order).min(400)
                    } else {
                        mb.min(400)
                    },
                )
            } else if gamma_shape.is_some_and(|sh| sh * lam_v < 8.0) && lam_v <= 1e4 {
                let lo = (lam_v - 9.0 * lam_v.sqrt()).floor().max(1.0) as usize;
                let hi = poisson_upper_quantile(lam_v, 1e-15).min(lo + 400);
                (hi, lo, hi)
            } else {
                (0, 1, 0)
            }
        };
        let build_weights_all = |ranges: &[(usize, usize, usize)]| -> Vec<CpDateWeights<S>> {
            horizons
                .iter()
                .enumerate()
                .map(|(d, &t)| {
                    let (mb, lo, hi) = ranges[d];
                    build_cp_date_weights(
                        t,
                        cum.p0_by_date[d],
                        cum.log_p0_by_date[d],
                        cum.lam_base_by_date[d],
                        &cum.c_ext_by_date[d],
                        has_ext,
                        mb,
                        lo,
                        hi,
                    )
                })
                .collect()
        };
        let tail_control = match &p.loss_distribution {
            HawkesJumpDistribution::Exponential { mean } => {
                let ranges: Vec<_> = horizons
                    .iter()
                    .enumerate()
                    .map(|(d, &t)| date_target(d, t, Some(1.0)))
                    .collect();
                let mut by_date = build_weights_all(&ranges);
                let extra_by_date = horizons
                    .iter()
                    .enumerate()
                    .map(|(d, &t)| {
                        build_gamma_date_extra(
                            p,
                            &p_primal,
                            t,
                            S::one(),
                            *mean,
                            cum.p0_by_date[d],
                            cum.lam_base_by_date[d],
                            cum.c_ext_by_date[d].len().saturating_sub(1),
                            has_ext,
                            &mut by_date[d],
                        )
                    })
                    .collect();
                CosTailControl::Gamma {
                    shape: S::one(),
                    scale: *mean,
                    by_date,
                    extra_by_date,
                }
            }
            HawkesJumpDistribution::Gamma { shape, scale } => {
                let ranges: Vec<_> = horizons
                    .iter()
                    .enumerate()
                    .map(|(d, &t)| date_target(d, t, Some(shape.val())))
                    .collect();
                let mut by_date = build_weights_all(&ranges);
                let extra_by_date = horizons
                    .iter()
                    .enumerate()
                    .map(|(d, &t)| {
                        build_gamma_date_extra(
                            p,
                            &p_primal,
                            t,
                            *shape,
                            *scale,
                            cum.p0_by_date[d],
                            cum.lam_base_by_date[d],
                            cum.c_ext_by_date[d].len().saturating_sub(1),
                            has_ext,
                            &mut by_date[d],
                        )
                    })
                    .collect();
                CosTailControl::Gamma {
                    shape: *shape,
                    scale: *scale,
                    by_date,
                    extra_by_date,
                }
            }
            HawkesJumpDistribution::Fixed { loss } => {
                let ranges: Vec<_> = horizons
                    .iter()
                    .enumerate()
                    .map(|(d, &t)| date_target(d, t, None))
                    .collect();
                CosTailControl::Fixed {
                    loss: *loss,
                    by_date: build_weights_all(&ranges),
                }
            }
            HawkesJumpDistribution::DiscreteTable {
                losses,
                probabilities,
            } => {
                let ranges: Vec<_> = horizons
                    .iter()
                    .enumerate()
                    .map(|(d, &t)| date_target(d, t, None))
                    .collect();
                let max_m_target = ranges.iter().map(|&(_, _, hi)| hi).max().unwrap_or(0);
                let mut max_w_by_m = vec![0.0_f64; max_m_target.min(64) + 1];
                for (d, &t) in horizons.iter().enumerate() {
                    let (mb, lo, hi) = ranges[d];
                    let hi_rank = hi.min(64);
                    if t > 0.0 && hi_rank >= lo {
                        let c_p: Vec<f64> = cum.c_ext_by_date[d].iter().map(|x| x.val()).collect();
                        let dw_p = build_cp_date_weights(
                            t,
                            cum.p0_by_date[d].val(),
                            cum.log_p0_by_date[d].val(),
                            cum.lam_base_by_date[d].val(),
                            &c_p,
                            has_ext,
                            mb.min(hi_rank),
                            lo,
                            hi_rank,
                        );
                        for (idx, &wm) in dw_p.weights.iter().enumerate() {
                            if let Some(slot) = max_w_by_m.get_mut(dw_p.m_lo + idx) {
                                *slot = slot.max(wm);
                            }
                        }
                    }
                }
                let (layers, m_cap, sparse_atoms) = convolve_discrete_layers(
                    losses,
                    probabilities,
                    max_strike,
                    max_m_target,
                    &max_w_by_m,
                );
                if !sparse_atoms.is_empty() {
                    n_terms = n_terms.max(4_096);
                }
                let sparse_m_lo = m_cap + 1;
                let m_sparse_max = sparse_atoms.iter().map(|a| a.m).max().unwrap_or(m_cap);
                let (mut by_date, mut sparse_w_by_date) = (
                    Vec::with_capacity(horizons.len()),
                    Vec::with_capacity(horizons.len()),
                );
                for (d, &t) in horizons.iter().enumerate() {
                    let (mb, lo, hi) = ranges[d];
                    let hi_full = hi.min(m_cap);
                    let mut dw = build_cp_date_weights(
                        t,
                        cum.p0_by_date[d],
                        cum.log_p0_by_date[d],
                        cum.lam_base_by_date[d],
                        &cum.c_ext_by_date[d],
                        has_ext,
                        mb.min(hi_full),
                        lo,
                        hi_full,
                    );
                    let mut sw = Vec::new();
                    if m_sparse_max > m_cap && t > 0.0 && hi > m_cap {
                        let hi_sp = hi.min(m_sparse_max);
                        if !has_ext {
                            let lam_eff = -cum.log_p0_by_date[d];
                            let mut w = if hi_full > 0 {
                                dw.weights[hi_full - 1]
                            } else {
                                cum.p0_by_date[d]
                            };
                            for m in sparse_m_lo..=hi_sp {
                                w = w * lam_eff / m as f64;
                                sw.push(w);
                            }
                        } else {
                            let dw_all = build_cp_date_weights(
                                t,
                                cum.p0_by_date[d],
                                cum.log_p0_by_date[d],
                                cum.lam_base_by_date[d],
                                &cum.c_ext_by_date[d],
                                true,
                                mb.min(hi_sp),
                                lo,
                                hi_sp,
                            );
                            if dw_all.m_lo == 1 && dw_all.weights.len() > hi_full {
                                sw.extend_from_slice(&dw_all.weights[hi_full..]);
                            }
                        }
                        for atom in &sparse_atoms {
                            if atom.m >= sparse_m_lo
                                && let Some(&wm) = sw.get(atom.m - sparse_m_lo)
                            {
                                dw.rem_mass -= wm * atom.prob;
                            }
                        }
                    }
                    by_date.push(dw);
                    sparse_w_by_date.push(sw);
                }
                CosTailControl::Discrete {
                    layers,
                    sparse_atoms,
                    by_date,
                    sparse_m_lo,
                    sparse_w_by_date,
                }
            }
        };

        let max_m_hi = tail_control
            .date_weights()
            .iter()
            .map(|dw| {
                if dw.weights.is_empty() {
                    0
                } else {
                    dw.m_lo + dw.weights.len() - 1
                }
            })
            .max()
            .unwrap_or(0);
        let (max_eps_m, has_gamma_burst, has_gamma_eps) = match &tail_control {
            CosTailControl::Gamma { extra_by_date, .. } => (
                extra_by_date
                    .iter()
                    .map(|ex| {
                        if ex.eps_weights.is_empty() {
                            0
                        } else {
                            ex.eps_lo + ex.eps_weights.len() - 1
                        }
                    })
                    .max()
                    .unwrap_or(0),
                extra_by_date.iter().any(|ex| !ex.burst_terms.is_empty()),
                extra_by_date.iter().any(|ex| !ex.eps_weights.is_empty()),
            ),
            _ => (0, false, false),
        };
        let m_pow_max = max_m_hi.max(max_eps_m);
        let (sparse_prob_decays, sparse_m_span): (Vec<S>, usize) = match &tail_control {
            CosTailControl::Discrete {
                sparse_atoms,
                sparse_m_lo,
                ..
            } => (
                sparse_atoms
                    .iter()
                    .map(|a| a.prob * (-a.loss * alpha).exp())
                    .collect(),
                sparse_atoms
                    .iter()
                    .map(|a| a.m.saturating_sub(*sparse_m_lo) + 1)
                    .max()
                    .unwrap_or(0),
            ),
            _ => (Vec::new(), 0),
        };
        let tau_grid = build_tau_grid(horizons, &p.baseline.knot_times);
        let mut re_tilde_phi = vec![Vec::new(); horizons.len()];
        for row in &mut re_tilde_phi {
            row.try_reserve_exact(n_terms).map_err(|_| {
                HawkesContagionError::InvalidInput("unrepresentable COS expansion".into())
            })?;
        }
        let (d_omega, exp_v) = (PI / b, HawkesComplex::c_one());
        let pure_zero_self = p_primal.self_excitation == 0.0 && !has_ext;
        let mut m_pow = vec![HawkesComplex::c_one(); m_pow_max + 1];
        let mut sparse_cf_by_m = vec![S::zero(); sparse_m_span];

        for k in 0..n_terms {
            let w = k as f64 * d_omega;
            let u = HawkesComplex::c_new(S::from_f64(-alpha), S::from_f64(w));
            let m_l = if m_pow_max > 0 || pure_zero_self {
                let ml = p.loss_distribution.mgf(u)?;
                let mut pow = HawkesComplex::c_one();
                for slot in m_pow.iter_mut().skip(1) {
                    pow = pow.c_mul(ml);
                    *slot = pow;
                }
                Some(ml)
            } else {
                None
            };
            let (ln_den_gamma, eps_gamma) = if let CosTailControl::Gamma { scale, .. } =
                &tail_control
                && (has_gamma_burst || has_gamma_eps)
            {
                let den = HawkesComplex::c_one().c_sub(u.c_scale(*scale));
                (
                    if has_gamma_burst {
                        Some(den.c_ln_rhp()?)
                    } else {
                        None
                    },
                    if has_gamma_eps {
                        Some(den.c_inv())
                    } else {
                        None
                    },
                )
            } else {
                (None, None)
            };
            if let CosTailControl::Discrete {
                sparse_atoms,
                sparse_m_lo,
                ..
            } = &tail_control
            {
                sparse_cf_by_m.fill(S::zero());
                for (idx, atom) in sparse_atoms.iter().enumerate() {
                    if atom.m >= *sparse_m_lo {
                        sparse_cf_by_m[atom.m - *sparse_m_lo] +=
                            sparse_prob_decays[idx] * (atom.loss * w).cos();
                    }
                }
            }
            let eval_extra_cf = |d_idx: usize| -> HResult<S> {
                match &tail_control {
                    CosTailControl::Gamma { extra_by_date, .. } => {
                        let ex = &extra_by_date[d_idx];
                        let mut acc = S::zero();
                        for &(wq, aq, bq) in &ex.tilted_terms {
                            acc += wq
                                * HawkesComplex::c_one()
                                    .c_sub(u.c_scale(bq))
                                    .c_ln_rhp()?
                                    .c_scale(-aq)
                                    .c_exp()
                                    .re;
                        }
                        if let Some(ln_d) = ln_den_gamma {
                            for &(wq, aq) in &ex.burst_terms {
                                acc += wq * (-ln_d.re * aq).exp() * (ln_d.im * aq).cos();
                            }
                        }
                        if let Some(eps) = eps_gamma
                            && !ex.eps_weights.is_empty()
                        {
                            let (mut re_s, mut im_s) = (S::zero(), S::zero());
                            for (idx, &cw) in ex.eps_weights.iter().enumerate() {
                                let mp = m_pow[ex.eps_lo + idx];
                                re_s += cw * mp.re;
                                im_s += cw * mp.im;
                            }
                            acc += re_s * eps.re - im_s * eps.im;
                        }
                        Ok(acc)
                    }
                    CosTailControl::Discrete {
                        sparse_w_by_date, ..
                    } => {
                        let sw = &sparse_w_by_date[d_idx];
                        Ok(sw
                            .iter()
                            .zip(sparse_cf_by_m.iter())
                            .fold(S::zero(), |a, (&wm, &cf)| a + wm * cf))
                    }
                    CosTailControl::Fixed { .. } => Ok(S::zero()),
                }
            };

            if pure_zero_self {
                let ml = m_l.unwrap();
                let need_delta = p.self_excitation.has_nonzero_derivative_lanes();
                let deltas = if need_delta {
                    solve_zero_self_delta(p, &p_primal, horizons, &tau_grid, u, ml, cfg.riccati)?
                } else {
                    vec![HawkesComplex::c_zero(); horizons.len()]
                };
                let ml_m1 = ml.c_sub(HawkesComplex::c_one());
                for (d_idx, (dw, delta_d)) in
                    tail_control.date_weights().iter().zip(deltas).enumerate()
                {
                    let lam = cum.lam_base_by_date[d_idx];
                    let m_hi = if dw.weights.is_empty() {
                        0
                    } else {
                        dw.m_lo + dw.weights.len() - 1
                    };
                    let ratio = if m_hi > 0 {
                        lam.val() / (m_hi + 1) as f64
                    } else {
                        1.0
                    };
                    let use_rec = dw.m_lo == 1
                        && m_hi > 0
                        && ratio < 0.75
                        && (dw.weights[m_hi - 1].val() * ratio) / (1.0 - ratio) <= 1e-13;
                    let use_expm1 = !use_rec && dw.weights.is_empty() && lam.val() < 0.5;
                    let phi_lin = if need_delta || (!use_rec && !use_expm1) {
                        ml_m1.c_scale(lam).c_exp()
                    } else {
                        HawkesComplex::c_zero()
                    };
                    let delta_re = if need_delta {
                        phi_lin.c_mul(delta_d.c_expm1()).re
                    } else {
                        S::zero()
                    };
                    let cp_tail_re = if use_rec {
                        let mut tail_re = S::zero();
                        let mut term = m_pow[m_hi].c_scale(dw.weights[m_hi - 1]);
                        for m in (m_hi + 1)..=(m_hi + 24) {
                            term = term.c_mul(ml).c_scale(lam / m as f64);
                            tail_re += term.re;
                        }
                        tail_re
                    } else if use_expm1 {
                        cum.p0_by_date[d_idx] * ml.c_scale(lam).c_expm1().re
                    } else {
                        let cp_re = dw
                            .weights
                            .iter()
                            .enumerate()
                            .fold(S::zero(), |a, (i, &wm)| a + wm * m_pow[dw.m_lo + i].re);
                        phi_lin.re - cum.p0_by_date[d_idx] - cp_re
                    };
                    re_tilde_phi[d_idx].push(delta_re + cp_tail_re - eval_extra_cf(d_idx)?);
                }
            } else {
                let vals = log_riccati_multi_horizon(
                    p,
                    &p_primal,
                    horizons,
                    &tau_grid,
                    super::MultiTransform::Fourier(u, exp_v),
                    cfg.riccati,
                )?;
                for (d_idx, (phi, dw)) in vals
                    .into_iter()
                    .zip(tail_control.date_weights())
                    .enumerate()
                {
                    let cp_re = dw
                        .weights
                        .iter()
                        .enumerate()
                        .fold(S::zero(), |a, (i, &wm)| a + wm * m_pow[dw.m_lo + i].re);
                    re_tilde_phi[d_idx].push(
                        phi.c_exp().re - cum.p0_by_date[d_idx] - cp_re - eval_extra_cf(d_idx)?,
                    );
                }
            }
        }
        Ok(Self::DampedCos {
            b,
            alpha,
            tail_control,
            re_tilde_phi,
        })
    }

    /// Evaluate the damped-COS residual put integral $\int_0^K (K - x)\,d\eta_d(x)$.
    fn cos_put(&self, date_idx: usize, strike: S) -> S {
        if strike.val() <= 0.0 {
            return S::zero();
        }
        let Self::DampedCos {
            b,
            alpha,
            re_tilde_phi,
            ..
        } = self
        else {
            unreachable!()
        };
        let row = &re_tilde_phi[date_idx];
        let d_omega = PI / *b;
        let exp_ak = (strike * *alpha).exp();
        let v0 = if (*alpha * strike.val()).abs() < 1e-3 {
            let z = strike * *alpha;
            strike
                * strike
                * (S::from_f64(0.5)
                    + z * (S::from_f64(1.0 / 6.0)
                        + z * (S::from_f64(1.0 / 24.0)
                            + z * (S::from_f64(1.0 / 120.0) + z / 720.0))))
        } else {
            ((strike * *alpha).exp_m1() - strike * *alpha) / (*alpha * *alpha)
        };
        let mut sum = row[0] * v0 * 0.5;
        for (k, &re_phi) in row.iter().enumerate().skip(1) {
            let w = k as f64 * d_omega;
            let wk = strike * w;
            let num_re = exp_ak * wk.cos() - S::one() - strike * *alpha;
            let num_im = exp_ak * wk.sin() - wk;
            let (z2_re, z2_im) = (*alpha * *alpha - w * w, 2.0 * *alpha * w);
            let vk = (num_re * z2_re + num_im * z2_im) / (z2_re * z2_re + z2_im * z2_im);
            sum += re_phi * vk;
        }
        sum * (2.0 / *b)
    }

    pub(super) fn tranche_expected_loss(&self, date_idx: usize, ka: S, kd: S) -> S {
        let width = kd - ka;
        let raw = match self {
            Self::FixedCounts { loss, pmf_by_date } => {
                let pmf = &pmf_by_date[date_idx];
                let mut value = S::zero();
                let mut below = S::zero();
                for (m, &mass) in pmf.iter().enumerate() {
                    let level = *loss * m as f64;
                    if level.val() >= kd.val() {
                        value += width * count_tail(pmf, m, below);
                        break;
                    }
                    below += mass;
                    if level.val() >= ka.val() {
                        value += (level - ka) * mass;
                    }
                }
                value
            }
            Self::DampedCos { tail_control, .. } => {
                let atom_payoff = |l: S| -> S {
                    if l.val() <= ka.val() {
                        S::zero()
                    } else if l.val() < kd.val() {
                        l - ka
                    } else {
                        width
                    }
                };
                let (rem_mass, cp_el) = match tail_control {
                    CosTailControl::Gamma {
                        shape,
                        scale,
                        by_date,
                        extra_by_date,
                    } => {
                        let (dw, ex) = (&by_date[date_idx], &extra_by_date[date_idx]);
                        let mut acc = S::zero();
                        for (i, &wm) in dw.weights.iter().enumerate() {
                            acc += wm
                                * gamma_tranche_el(*shape * (dw.m_lo + i) as f64, *scale, ka, kd);
                        }
                        for &(wq, aq, bq) in &ex.tilted_terms {
                            acc += wq * gamma_tranche_el(aq, bq, ka, kd);
                        }
                        for &(wq, aq) in &ex.burst_terms {
                            acc += wq * gamma_tranche_el(aq, *scale, ka, kd);
                        }
                        for (i, &cw) in ex.eps_weights.iter().enumerate() {
                            acc += cw
                                * gamma_tranche_el(
                                    *shape * (ex.eps_lo + i) as f64 + 1.0,
                                    *scale,
                                    ka,
                                    kd,
                                );
                        }
                        (dw.rem_mass, acc)
                    }
                    CosTailControl::Fixed { loss, by_date } => {
                        let dw = &by_date[date_idx];
                        let acc = dw
                            .weights
                            .iter()
                            .enumerate()
                            .fold(S::zero(), |a, (i, &wm)| {
                                a + wm * atom_payoff(*loss * (dw.m_lo + i) as f64)
                            });
                        (dw.rem_mass, acc)
                    }
                    CosTailControl::Discrete {
                        layers,
                        sparse_atoms,
                        by_date,
                        sparse_m_lo,
                        sparse_w_by_date,
                    } => {
                        let dw = &by_date[date_idx];
                        let mut acc = S::zero();
                        for (i, &wm) in dw.weights.iter().enumerate() {
                            let layer = &layers[dw.m_lo + i - 1];
                            let layer_el = layer
                                .atoms
                                .iter()
                                .fold(layer.pruned_prob * width, |a, &(l, p)| {
                                    a + p * atom_payoff(l)
                                });
                            acc += wm * layer_el;
                        }
                        let sw = &sparse_w_by_date[date_idx];
                        if !sw.is_empty() {
                            for atom in sparse_atoms {
                                if atom.m >= *sparse_m_lo
                                    && let Some(&wm) = sw.get(atom.m - *sparse_m_lo)
                                {
                                    acc += wm * atom.prob * atom_payoff(atom.loss);
                                }
                            }
                        }
                        (dw.rem_mass, acc)
                    }
                };
                rem_mass * width + cp_el + (self.cos_put(date_idx, ka) - self.cos_put(date_idx, kd))
            }
        };
        if raw.all_lanes_finite() {
            raw.max_val(S::zero()).min_val(width)
        } else {
            raw
        }
    }
}

// Avoid subtracting two almost equal survival probabilities for rare claims.
fn count_tail<T: HawkesScalar>(pmf: &[T], k: usize, below: T) -> T {
    if below.val() > 0.5 {
        pmf[k..].iter().copied().fold(T::zero(), |s, p| s + p)
    } else {
        T::one() - below
    }
}

// Fix roundoff only on an accepted full grid, before taking a prefix.
// The zero atom is known without inversion. Balance small negative bins
// against the largest positive-count bin, keeping the original AD lanes.
fn finish_count_grid<S: HawkesScalar>(row: &mut [S], p0: S, log_p0: S, tol: f64) -> HResult<()> {
    row[0] = p0;
    let mut mode = 1;
    let mut removed = 0.;
    let mut sum = 0.;
    for i in 1..row.len() {
        let v = row[i].val();
        if v < 0. {
            removed -= v;
            row[i] -= S::from_f64(v);
        } else {
            sum += v;
            if v > row[mode].val() {
                mode = i;
            }
        }
    }
    let balance = -log_p0.val().exp_m1() - sum;
    if !balance.is_finite()
        || removed > tol
        || balance.abs() > tol
        || row[mode].val() + balance < 0.
    {
        return Err(HawkesContagionError::ConvergenceFailure(
            "unresolved count probability mass".into(),
        ));
    }
    row[mode] += S::from_f64(balance);
    Ok(())
}

// A unit-circle DFT returns C mod n for the true count C. The normalized
// mean deficit equals E[floor(C/n)], which bounds P(C >= n). Counts only
// increase, so the final date controls the entire schedule.
fn resolved_count_grid<S: HawkesScalar>(
    p: &HawkesContagionParams<S>,
    primal: &HawkesContagionParams<f64>,
    dates: &[f64],
    moments: &[f64; 8],
    minimum: usize,
    cfg: HawkesFourierConfig,
) -> HResult<Option<Vec<Vec<S>>>> {
    let mean = moments[1];
    if !mean.is_finite() || !moments[4].is_finite() {
        return Err(HawkesContagionError::NonFiniteResult(
            "non-finite count moments".into(),
        ));
    }
    let Some(mut n) =
        required_count_fft_size(primal, *dates.last().unwrap(), moments, minimum, cfg)
    else {
        return Ok(None);
    };
    // The affine exponent multiplies the Riccati coefficients by the
    // intensity. Budget absolute state error in count-probability units
    // before comparing the inverted mean with the analytical one.
    let mass_tol = cfg.riccati.atol + cfg.riccati.rtol;
    let mut ode = cfg.riccati;
    ode.atol = ode.atol.min(mass_tol / mean.max(1.));
    loop {
        // A rejected grid is a trial. Keep only the accepted AD trace.
        let trial = TapeScope::rollback_on_err(|| {
            let zero = zero_self_cumulants_multi(p, dates, 0).map_err(Some)?;
            let mut rows =
                compute_default_count_pmf_multi(p, primal, dates, n, ode, &zero.log_p0_by_date)
                    .map_err(Some)?;
            if !p.deterministic_intensity() {
                let observed = rows
                    .last()
                    .unwrap()
                    .iter()
                    .enumerate()
                    .fold(0., |s, (i, p)| s + i as f64 * p.val());
                // Compare in probability units at the Riccati solver's
                // absolute and relative tolerances plus FFT roundoff.
                let tol =
                    cfg.riccati.atol + cfg.riccati.rtol * (mean / n as f64) + 64. * f64::EPSILON;
                if !observed.is_finite() {
                    return Err(Some(HawkesContagionError::NonFiniteResult(
                        "non-finite count inversion".into(),
                    )));
                }
                if mean - observed > tol * n as f64 {
                    return Err(None);
                }
                let budget = 8. * mass_tol + 64. * f64::EPSILON * (n as f64).sqrt();
                for ((row, p0), log_p0) in rows
                    .iter_mut()
                    .zip(zero.p0_by_date)
                    .zip(zero.log_p0_by_date)
                {
                    finish_count_grid(row, p0, log_p0, budget).map_err(Some)?;
                }
            }
            Ok(rows)
        });
        match trial {
            Ok(rows) => return Ok(Some(rows)),
            Err(Some(e)) => return Err(e),
            Err(None) if n < MAX_COUNT_FFT_SIZE => n *= 2,
            Err(None) => return Ok(None),
        }
    }
}

fn compute_default_count_pmf_multi<S: HawkesScalar>(
    p: &HawkesContagionParams<S>,
    p_primal: &HawkesContagionParams<f64>,
    horizons: &[f64],
    n_fft: usize,
    cfg: HawkesRiccatiConfig,
    log_p0_by_date: &[S],
) -> HResult<Vec<Vec<S>>> {
    debug_assert!(n_fft.is_power_of_two() && n_fft >= 4);
    if p.deterministic_intensity() {
        // Seed the mode when the zero atom is too small for forward
        // recursion. The mode index is passive even at integer means.
        return Ok(log_p0_by_date
            .iter()
            .copied()
            .map(|log_q| {
                let mean = -log_q;
                let mode = if mean.val() > 700. {
                    (mean.val() as usize).min(n_fft - 1)
                } else {
                    0
                };
                let mut pmf = vec![S::zero(); n_fft];
                pmf[mode] = if mode == 0 {
                    log_q.exp()
                } else {
                    ql_math::poisson_pmf(mode as u64, mean)
                };
                for i in (1..=mode).rev() {
                    pmf[i - 1] = pmf[i] * i as f64 / mean;
                }
                for i in mode + 1..n_fft {
                    pmf[i] = pmf[i - 1] * mean / i as f64;
                }
                pmf
            })
            .collect());
    }
    let half = n_fft / 2;
    let tau_grid = build_tau_grid(horizons, &p.baseline.knot_times);
    let mut spectra = vec![vec![HawkesComplex::c_zero(); n_fft]; horizons.len()];
    let centered: Vec<_> = log_p0_by_date
        .iter()
        .map(|v| v.val() > -std::f64::consts::LN_2)
        .collect();
    for (spec, &center) in spectra.iter_mut().zip(&centered) {
        if !center {
            spec[0] = HawkesComplex::c_one();
        }
    }

    let u_zero = HawkesComplex::c_zero();
    for j in 1..=half {
        let theta = TAU * j as f64 / n_fft as f64;
        let exp_v = if j == half {
            HawkesComplex::c_new(S::from_f64(-1.0), S::zero())
        } else {
            HawkesComplex::c_new(S::from_f64(theta.cos()), S::from_f64(theta.sin()))
        };
        let vals = log_riccati_multi_horizon(
            p,
            p_primal,
            horizons,
            &tau_grid,
            super::MultiTransform::Fourier(u_zero, exp_v),
            cfg,
        )?;
        for (d_idx, log) in vals.into_iter().enumerate() {
            let phi = if centered[d_idx] {
                log.c_expm1()
            } else {
                log.c_exp()
            };
            spectra[d_idx][j] = phi;
            if j < half {
                spectra[d_idx][n_fft - j] = phi.c_conj();
            }
        }
    }
    Ok(spectra
        .into_iter()
        .zip(centered)
        .map(|(mut s, center)| {
            radix2_fft(&mut s, true);
            if center {
                s[0].re += S::one();
            }
            s.into_iter().map(|c| c.re).collect()
        })
        .collect())
}

/// Synthetic CDO tranche contract specification.
#[derive(Clone, Debug, PartialEq)]
pub struct HawkesCdoTrancheSpec<T: Real = f64> {
    pub side: ProtectionSide,
    pub attachment: T,
    pub detachment: T,
    pub tranche_notional: T,
    pub running_spread: T,
    pub upfront_fraction: T,
    pub payment_times: Vec<f64>,
    pub accrual_fractions: Vec<f64>,
    pub discount: HawkesDiscountCurve<T>,
}

/// Valuation outputs for [`price_hawkes_cdo_tranche`].
#[derive(Clone, Debug, PartialEq)]
pub struct HawkesCdoTrancheReport<T: Real = f64> {
    pub protection_leg_pv: T,
    pub fee_leg_pv: T,
    pub running_fee_pv: T,
    pub upfront_pv: T,
    pub risky_annuity: T,
    pub npv: T,
    pub fair_tranche_spread: T,
    pub fair_upfront_fraction: T,
    /// Portfolio-level expected tranche loss $\mathbb{E}[\min((L_{t_k} - K_A)_+, K_D - K_A)]$.
    pub expected_portfolio_tranche_loss_curve: Vec<T>,
    /// Tranche-normalized expected loss fraction $\text{EL}(K_A, K_D; t_k) / (K_D - K_A)$.
    pub expected_tranche_loss_fraction_curve: Vec<T>,
}

pub(super) fn validate_schedule(payment_times: &[f64], accrual_fractions: &[f64]) -> HResult<()> {
    if payment_times.is_empty()
        || payment_times.iter().any(|t| !t.is_finite() || *t <= 0.0)
        || payment_times.windows(2).any(|w| w[1] <= w[0])
    {
        return Err(HawkesContagionError::InvalidInput(
            "payment_times must be strictly increasing > 0".into(),
        ));
    }
    if !accrual_fractions.is_empty()
        && (accrual_fractions.len() != payment_times.len()
            || accrual_fractions
                .iter()
                .any(|a| !a.is_finite() || *a <= 0.0))
    {
        return Err(HawkesContagionError::InvalidInput(
            "invalid accrual_fractions".into(),
        ));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(super) fn price_tranche_from_cache<S: HawkesScalar>(
    cache: &SharedLossCache<S>,
    date_indices: &[usize],
    payment_times: &[f64],
    accrual_fractions: &[f64],
    discount: &HawkesDiscountCurve<S>,
    attachment: S,
    detachment: S,
    tranche_notional: S,
    running_spread: S,
    upfront_fraction: S,
    side: ProtectionSide,
) -> HResult<(S, S, S, S, S, S, S, S, Vec<S>, Vec<S>)> {
    let width = detachment - attachment;
    let mut el_port_curve = Vec::with_capacity(payment_times.len());
    let mut el_frac_curve = Vec::with_capacity(payment_times.len());
    let (mut prot_unit, mut rpv01_unit, mut prev_t, mut prev_el_port, mut prev_frac) =
        (S::zero(), S::zero(), 0.0, S::zero(), S::zero());

    for (j, (&t, &d_idx)) in payment_times.iter().zip(date_indices.iter()).enumerate() {
        let raw_el = cache.tranche_expected_loss(d_idx, attachment, detachment);
        let el_port = if raw_el.all_lanes_finite() {
            raw_el.max_val(prev_el_port)
        } else {
            raw_el
        };
        let el_frac = el_port / width;
        el_port_curve.push(el_port);
        el_frac_curve.push(el_frac);

        prot_unit += discount.df(0.5 * (prev_t + t)) * (el_frac - prev_frac);
        let alpha = accrual_fractions.get(j).copied().unwrap_or(t - prev_t);
        rpv01_unit += discount.df(t) * (S::one() - (prev_frac + el_frac) * 0.5) * alpha;
        prev_t = t;
        prev_el_port = el_port;
        prev_frac = el_frac;
    }

    if !rpv01_unit.all_lanes_finite() || rpv01_unit.val() <= 0. {
        return Err(HawkesContagionError::NonFiniteResult(
            "tranche risky annuity is zero or non-finite".into(),
        ));
    }
    let fair_spread = prot_unit / rpv01_unit;
    let fair_upfront = prot_unit - running_spread * rpv01_unit;
    let prot_pv = tranche_notional * prot_unit;
    let running_pv = tranche_notional * running_spread * rpv01_unit;
    let upfront_pv = tranche_notional * upfront_fraction;
    let fee_pv = running_pv + upfront_pv;
    let net = prot_pv - fee_pv;
    let npv = if side == ProtectionSide::Buyer {
        net
    } else {
        -net
    };
    Ok((
        prot_pv,
        fee_pv,
        running_pv,
        upfront_pv,
        rpv01_unit,
        npv,
        fair_spread,
        fair_upfront,
        el_port_curve,
        el_frac_curve,
    ))
}

/// Price a synthetic CDO tranche under the Hawkes / Dassios–Zhao dynamic contagion model.
pub fn price_hawkes_cdo_tranche<T: Real>(
    params: &HawkesContagionParams<T>,
    spec: &HawkesCdoTrancheSpec<T>,
    cfg: HawkesFourierConfig,
) -> HResult<HawkesCdoTrancheReport<T>> {
    TapeScope::rollback_on_err(|| {
        cfg.validate()?;
        params.validate_inner(cfg.riccati.enforce_subcritical)?;
        validate_schedule(&spec.payment_times, &spec.accrual_fractions)?;
        spec.discount.validate()?;
        if !spec.attachment.all_lanes_finite()
            || !spec.detachment.all_lanes_finite()
            || !spec.tranche_notional.all_lanes_finite()
            || !spec.running_spread.all_lanes_finite()
            || !spec.upfront_fraction.all_lanes_finite()
            || spec.attachment.val() < 0.0
            || spec.detachment.val() <= spec.attachment.val()
            || spec.detachment.val() > 1.0
            || spec.tranche_notional.val() <= 0.0
        {
            return Err(HawkesContagionError::InvalidInput(
                "invalid CDO tranche terms".into(),
            ));
        }
        let cache =
            SharedLossCache::build(params, &spec.payment_times, spec.detachment.val(), cfg)?;
        let indices: Vec<usize> = (0..spec.payment_times.len()).collect();
        let (
            protection_leg_pv,
            fee_leg_pv,
            running_fee_pv,
            upfront_pv,
            risky_annuity,
            npv,
            fair_tranche_spread,
            fair_upfront_fraction,
            expected_portfolio_tranche_loss_curve,
            expected_tranche_loss_fraction_curve,
        ) = price_tranche_from_cache(
            &cache,
            &indices,
            &spec.payment_times,
            &spec.accrual_fractions,
            &spec.discount,
            spec.attachment,
            spec.detachment,
            spec.tranche_notional,
            spec.running_spread,
            spec.upfront_fraction,
            spec.side,
        )?;
        if [
            protection_leg_pv,
            fee_leg_pv,
            running_fee_pv,
            upfront_pv,
            risky_annuity,
            npv,
            fair_tranche_spread,
            fair_upfront_fraction,
        ]
        .iter()
        .chain(&expected_portfolio_tranche_loss_curve)
        .chain(&expected_tranche_loss_fraction_curve)
        .any(|x| !x.all_lanes_finite())
        {
            return Err(HawkesContagionError::NonFiniteResult(
                "non-finite CDO tranche valuation".into(),
            ));
        }
        Ok(HawkesCdoTrancheReport {
            protection_leg_pv,
            fee_leg_pv,
            running_fee_pv,
            upfront_pv,
            risky_annuity,
            npv,
            fair_tranche_spread,
            fair_upfront_fraction,
            expected_portfolio_tranche_loss_curve,
            expected_tranche_loss_fraction_curve,
        })
    })
}

/// Evaluate the capped expected portfolio loss $\mathbb{E}[\min(L_T, 1)]$ at `horizon`.
pub fn hawkes_expected_capped_portfolio_loss<T: Real>(
    params: &HawkesContagionParams<T>,
    horizon: f64,
    cfg: HawkesFourierConfig,
) -> HResult<T> {
    TapeScope::rollback_on_err(|| {
        if !horizon.is_finite() || horizon < 0.0 {
            return Err(HawkesContagionError::InvalidInput(
                "horizon must be finite and >= 0".into(),
            ));
        }
        cfg.validate()?;
        params.validate_inner(cfg.riccati.enforce_subcritical)?;
        validate_damping_alpha(cfg.damping_alpha, 1.0)?;
        if horizon == 0.0 {
            return Ok(T::zero());
        }
        let cache = SharedLossCache::build(params, &[horizon], 1.0, cfg)?;
        let el = cache.tranche_expected_loss(0, T::zero(), T::one());
        if !el.all_lanes_finite() {
            return Err(HawkesContagionError::NonFiniteResult(
                "non-finite capped loss".into(),
            ));
        }
        Ok(el)
    })
}

/// Evaluate expected portfolio tranche losses $\mathbb{E}[\min((L_T - K_A)_+, K_D - K_A)]$
/// for a batch of `(attachment, detachment)` pairs in a single shared ODE sweep.
pub fn hawkes_expected_tranche_losses_batch<T: Real>(
    params: &HawkesContagionParams<T>,
    horizon: f64,
    tranches: &[(T, T)],
    cfg: HawkesFourierConfig,
) -> HResult<Vec<T>> {
    TapeScope::rollback_on_err(|| {
        if !horizon.is_finite() || horizon < 0.0 || tranches.is_empty() {
            return Err(HawkesContagionError::InvalidInput(
                "invalid horizon or empty tranches".into(),
            ));
        }
        let mut max_kd = 0.0_f64;
        for &(ka, kd) in tranches {
            if !ka.all_lanes_finite()
                || !kd.all_lanes_finite()
                || ka.val() < 0.0
                || kd.val() <= ka.val()
            {
                return Err(HawkesContagionError::InvalidInput(
                    "invalid batch tranche bounds".into(),
                ));
            }
            max_kd = max_kd.max(kd.val());
        }
        cfg.validate()?;
        params.validate_inner(cfg.riccati.enforce_subcritical)?;
        validate_damping_alpha(cfg.damping_alpha, max_kd)?;
        if horizon == 0.0 {
            return Ok(vec![T::zero(); tranches.len()]);
        }
        let cache = SharedLossCache::build(params, &[horizon], max_kd, cfg)?;
        let mut out = Vec::with_capacity(tranches.len());
        for &(ka, kd) in tranches {
            let el = cache.tranche_expected_loss(0, ka, kd);
            if !el.all_lanes_finite() {
                return Err(HawkesContagionError::NonFiniteResult(
                    "non-finite batch tranche loss".into(),
                ));
            }
            out.push(el);
        }
        Ok(out)
    })
}

/// Return count probabilities from zero through `max_count`, inclusive.
/// A shorter prefix omits the upper tail and can sum to less than one.
/// Deterministic intensity uses Poisson recursion. Stochastic intensity uses
/// a Fourier grid checked against the analytical mean before truncation.
/// The mean deficit divided by grid size estimates wrap-around at the
/// configured Riccati tolerances. An unresolved grid at 65,536 points
/// returns `InvalidInput`. Very small tails can have large relative errors.
pub fn hawkes_default_count_pmf<T: Real>(
    params: &HawkesContagionParams<T>,
    horizon: f64,
    max_count: usize,
    cfg: HawkesFourierConfig,
) -> HResult<Vec<T>> {
    TapeScope::rollback_on_err(|| {
        if !horizon.is_finite() || horizon < 0.0 {
            return Err(HawkesContagionError::InvalidInput(
                "horizon must be finite and >= 0".into(),
            ));
        }
        if max_count >= MAX_COUNT_FFT_SIZE {
            return Err(HawkesContagionError::InvalidInput(format!(
                "max_count ({max_count}) must be < {MAX_COUNT_FFT_SIZE}"
            )));
        }
        cfg.validate()?;
        params.validate_inner(cfg.riccati.enforce_subcritical)?;
        if horizon == 0.0 {
            let mut v = vec![T::zero(); max_count + 1];
            v[0] = T::one();
            return Ok(v);
        }
        let p_primal = params.primal();
        let mom = compute_moments_inner(&p_primal, horizon, cfg.riccati.enforce_subcritical)?;
        let mut pmf = resolved_count_grid(params, &p_primal, &[horizon], &mom, max_count + 1, cfg)?
            .ok_or_else(|| {
                HawkesContagionError::InvalidInput(format!(
                    "required default-count FFT size exceeds maximum {MAX_COUNT_FFT_SIZE}"
                ))
            })?
            .pop()
            .unwrap();
        pmf.truncate(max_count + 1);
        if pmf.iter().any(|x| !x.all_lanes_finite()) {
            return Err(HawkesContagionError::NonFiniteResult(
                "non-finite default count PMF".into(),
            ));
        }
        Ok(pmf)
    })
}

/// Specification for a $k$-th-to-default credit basket swap.
#[derive(Clone, Debug, PartialEq)]
pub struct HawkesKthToDefaultSpec<T: Real = f64> {
    pub side: ProtectionSide,
    pub default_order_k: usize,
    pub notional: T,
    pub recovery_rate: T,
    pub running_spread: T,
    pub payment_times: Vec<f64>,
    pub accrual_fractions: Vec<f64>,
    pub discount: HawkesDiscountCurve<T>,
}

/// Valuation outputs for [`price_hawkes_kth_to_default`].
#[derive(Clone, Debug, PartialEq)]
pub struct HawkesKthToDefaultReport<T: Real = f64> {
    pub default_order_k: usize,
    pub protection_leg_pv: T,
    pub fee_leg_pv: T,
    pub risky_annuity: T,
    pub npv: T,
    pub fair_spread: T,
    pub survival_curve: Vec<T>,
    /// Full terminal count grid, indexed from zero. Its length can grow to resolve the tail.
    pub terminal_default_count_pmf: Vec<T>,
}

/// Price a $k$-th-to-default swap from the default-count distribution.
pub fn price_hawkes_kth_to_default<T: Real>(
    params: &HawkesContagionParams<T>,
    spec: &HawkesKthToDefaultSpec<T>,
    cfg: HawkesFourierConfig,
) -> HResult<HawkesKthToDefaultReport<T>> {
    TapeScope::rollback_on_err(|| {
        cfg.validate()?;
        params.validate_inner(cfg.riccati.enforce_subcritical)?;
        validate_schedule(&spec.payment_times, &spec.accrual_fractions)?;
        spec.discount.validate()?;
        if spec.default_order_k == 0
            || spec.default_order_k > MAX_COUNT_FFT_SIZE - 16
            || !spec.notional.all_lanes_finite()
            || spec.notional.val() <= 0.0
            || !spec.recovery_rate.all_lanes_finite()
            || !(0.0..1.0).contains(&spec.recovery_rate.val())
            || !spec.running_spread.all_lanes_finite()
        {
            return Err(HawkesContagionError::InvalidInput(
                "invalid k-th-to-default specification".into(),
            ));
        }
        let p_primal = params.primal();
        let max_t = *spec.payment_times.last().unwrap();
        let mom = compute_moments_inner(&p_primal, max_t, cfg.riccati.enforce_subcritical)?;
        let pmf_by_date = resolved_count_grid(
            params, &p_primal, &spec.payment_times, &mom, spec.default_order_k + 16, cfg,
        )?
        .ok_or_else(|| HawkesContagionError::InvalidInput(format!(
            "required default-count FFT size for k-th-to-default exceeds maximum {MAX_COUNT_FFT_SIZE}"
        )))?;

        let mut survival_curve = Vec::with_capacity(spec.payment_times.len());
        let (mut prot_unit, mut rpv01_unit, mut prev_t, mut prev_q) =
            (T::zero(), T::zero(), 0.0, T::one());
        let mut prev_hit = T::zero();
        let lgd = T::one() - spec.recovery_rate;

        for (j, (&t, pmf)) in spec
            .payment_times
            .iter()
            .zip(pmf_by_date.iter())
            .enumerate()
        {
            let q = pmf
                .iter()
                .take(spec.default_order_k)
                .copied()
                .fold(T::zero(), |a, x| a + x);
            let hit = count_tail(pmf, spec.default_order_k, q);
            let q = if q.val() > 0.5 { T::one() - hit } else { q };
            let increment = if prev_q.val() > hit.val() {
                hit - prev_hit
            } else {
                prev_q - q
            };
            prev_hit = hit;
            survival_curve.push(q);
            prot_unit += lgd * spec.discount.df(0.5 * (prev_t + t)) * increment;
            let alpha = spec.accrual_fractions.get(j).copied().unwrap_or(t - prev_t);
            rpv01_unit += spec.discount.df(t) * (prev_q + q) * 0.5 * alpha;
            prev_t = t;
            prev_q = q;
        }
        if !rpv01_unit.all_lanes_finite() || rpv01_unit.val() <= 0. {
            return Err(HawkesContagionError::NonFiniteResult(
                "k-th-to-default risky annuity is zero".into(),
            ));
        }
        let fair_spread = prot_unit / rpv01_unit;
        let protection_leg_pv = spec.notional * prot_unit;
        let fee_leg_pv = spec.notional * spec.running_spread * rpv01_unit;
        let net = protection_leg_pv - fee_leg_pv;
        let npv = if spec.side == ProtectionSide::Buyer {
            net
        } else {
            -net
        };
        let terminal_default_count_pmf = pmf_by_date.into_iter().last().unwrap_or_default();
        if [protection_leg_pv, fee_leg_pv, rpv01_unit, npv, fair_spread]
            .iter()
            .chain(&survival_curve)
            .chain(&terminal_default_count_pmf)
            .any(|x| !x.all_lanes_finite())
        {
            return Err(HawkesContagionError::NonFiniteResult(
                "non-finite k-th-to-default valuation".into(),
            ));
        }
        Ok(HawkesKthToDefaultReport {
            default_order_k: spec.default_order_k,
            protection_leg_pv,
            fee_leg_pv,
            risky_annuity: rpv01_unit,
            npv,
            fair_spread,
            survival_curve,
            terminal_default_count_pmf,
        })
    })
}
