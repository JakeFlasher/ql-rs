//! Exact Ogata thinning Monte Carlo, constituent thinning, contagion WWR-CVA, and IFT calibration.

use super::fourier_cos::{
    DiscountOps, HawkesDiscountCurve, HawkesFourierConfig, SharedLossCache,
    price_tranche_from_cache, validate_schedule,
};
use super::{
    BaselineOps, HResult, HawkesContagionError, HawkesContagionParams, HawkesJumpDistribution,
    HawkesRiccatiConfig, HawkesScalar, Jet1, JumpDistOps, ParamsOps, PiecewiseBaselineIntensity,
    STATE_BLOWUP_LIMIT, adaptive_rk45_panel, build_tau_grid, log_riccati_multi_horizon,
    lookup_tau_idx, march_rk5_panel, zero_self_cumulants_multi,
};
use crate::ProtectionSide;
use nalgebra::{DMatrix, DVector};
use ql_ad::{Dual, Dual2, Real, TapeScope};
use ql_math::PhiloxRng;
use ql_math::quadrature::gauss_legendre;
use ql_math::sample_moments::{AntitheticMean, AntitheticStats, SampleError};

// ============================================================================
// 6. Exact Ogata Thinning MC, Constituent Thinning & Contagion WWR-CVA
// ============================================================================

/// Configuration for the exact Ogata thinning Monte Carlo simulator.
#[derive(Clone, Debug, PartialEq)]
pub struct HawkesMcConfig {
    pub num_paths: usize,
    pub seed: u64,
    pub horizon: f64,
    pub tranches: Vec<(f64, f64)>,
    pub kth_orders: Vec<usize>,
    pub max_events_per_path: usize,
}

impl Default for HawkesMcConfig {
    fn default() -> Self {
        Self {
            num_paths: 20_000,
            seed: 2026_0421,
            horizon: 5.0,
            tranches: Vec::new(),
            kth_orders: Vec::new(),
            max_events_per_path: 200_000,
        }
    }
}

/// Summary statistics returned by [`simulate_hawkes_contagion_mc`].
/// Conditional means are NaN for groups without observations.
#[derive(Clone, Debug, PartialEq)]
pub struct HawkesMcReport {
    pub num_paths: usize,
    pub mean_intensity: f64,
    pub se_intensity: f64,
    pub var_intensity: f64,
    pub mean_default_count: f64,
    pub se_default_count: f64,
    pub var_default_count: f64,
    pub mean_cumulative_loss: f64,
    pub se_cumulative_loss: f64,
    pub var_cumulative_loss: f64,
    pub mean_ext_shock_count: f64,
    pub conditional_intensity_given_default: f64,
    pub conditional_intensity_given_no_default: f64,
    pub tranche_expected_losses: Vec<(f64, f64)>,
    pub kth_survival_probs: Vec<(f64, f64)>,
}

struct PhiloxStream {
    rng: PhiloxRng,
    path: u64,
    step: u32,
    u_buf: [f64; 4],
    u_idx: usize,
    n_buf: [f64; 4],
    n_idx: usize,
}

impl PhiloxStream {
    fn new(seed: u64, path: u64) -> Self {
        Self {
            rng: PhiloxRng::new(seed),
            path,
            step: 0,
            u_buf: [0.0; 4],
            u_idx: 4,
            n_buf: [0.0; 4],
            n_idx: 4,
        }
    }
    #[inline]
    fn next_u01(&mut self) -> f64 {
        if self.u_idx >= 4 {
            self.u_buf = self.rng.uniform4(self.path, self.step);
            self.step = self.step.wrapping_add(1);
            self.u_idx = 0;
        }
        let v = self.u_buf[self.u_idx];
        self.u_idx += 1;
        v
    }
    #[inline]
    fn next_normal(&mut self) -> f64 {
        if self.n_idx >= 4 {
            self.n_buf = self.rng.normal4(self.path, self.step);
            self.step = self.step.wrapping_add(1);
            self.n_idx = 0;
        }
        let v = self.n_buf[self.n_idx];
        self.n_idx += 1;
        v
    }
}

impl HawkesJumpDistribution<f64> {
    fn sample(&self, strm: &mut PhiloxStream) -> f64 {
        match self {
            Self::Fixed { loss } => *loss,
            Self::DiscreteTable {
                losses,
                probabilities,
            } => {
                let u = strm.next_u01();
                let mut cdf = 0.0;
                for (&l, &p) in losses.iter().zip(probabilities.iter()) {
                    cdf += p;
                    if u <= cdf {
                        return l;
                    }
                }
                *losses.last().unwrap_or(&0.0)
            }
            Self::Exponential { mean } => -mean * strm.next_u01().ln(),
            Self::Gamma { shape, scale } => sample_gamma_mt(*shape, *scale, strm),
        }
    }
}

/// Exact Marsaglia–Tsang (2000) Gamma sampler with Ahrens–Dieter boost for shape < 1.
fn sample_gamma_mt(shape: f64, scale: f64, strm: &mut PhiloxStream) -> f64 {
    if shape < 1.0 {
        let g = sample_gamma_mt(shape + 1.0, 1.0, strm);
        return scale * g * strm.next_u01().powf(1.0 / shape);
    }
    let d = shape - 1.0 / 3.0;
    let c = (9.0 * d).sqrt().recip();
    loop {
        let x = strm.next_normal();
        let vr = 1.0 + c * x;
        if vr <= 0.0 {
            continue;
        }
        let v = vr * vr * vr;
        let u = strm.next_u01();
        let x2 = x * x;
        if u < 1.0 - 0.0331 * x2 * x2 || u.ln() < 0.5 * x2 + d * (1.0 - v + v.ln()) {
            return scale * d * v;
        }
    }
}

/// Exact discretization-free Ogata thinning Monte Carlo simulator for $(N_t, L_t, \lambda_t)$.
pub fn simulate_hawkes_contagion_mc(
    params: &HawkesContagionParams<f64>,
    cfg: &HawkesMcConfig,
) -> HResult<HawkesMcReport> {
    params.validate()?;
    if cfg.num_paths == 0
        || !cfg.horizon.is_finite()
        || cfg.horizon < 0.0
        || cfg.kth_orders.contains(&0)
        || cfg
            .tranches
            .iter()
            .any(|&(ka, kd)| !ka.is_finite() || !kd.is_finite() || ka < 0.0 || kd <= ka)
    {
        return Err(HawkesContagionError::InvalidInput(
            "invalid MC configuration".into(),
        ));
    }

    let segs = params.baseline.segments_up_to(cfg.horizon);
    let (kappa, delta_self, rho_ext, delta_ext) = (
        params.mean_reversion,
        params.self_excitation,
        params.ext_arrival_rate,
        params.ext_excitation,
    );
    let sample_error = |err: SampleError| {
        HawkesContagionError::NonFiniteResult(format!("Ogata simulation: {err}"))
    };
    let mut intensity = AntitheticStats::default();
    let mut count = AntitheticStats::default();
    let mut losses = AntitheticStats::default();
    let mut sum_m = 0.;
    let mut lam_def = AntitheticMean::new(false);
    let mut lam_nodef = AntitheticMean::new(false);
    let mut tranches: Vec<_> = (0..cfg.tranches.len())
        .map(|_| AntitheticStats::default())
        .collect();
    let mut k_sum = vec![0.0; cfg.kth_orders.len()];

    for path in 0..cfg.num_paths as u64 {
        let mut strm = PhiloxStream::new(cfg.seed, path);
        let (mut lam, mut n_def, mut m_ext, mut cum_loss, mut proposals) =
            (params.initial_intensity, 0usize, 0usize, 0.0, 0usize);

        for &(seg_a, seg_b, theta_c) in &segs {
            let duration = seg_b - seg_a;
            // Work in local time. Rejected proposals never reset the flow,
            // so deterministic intensity paths are independent of their draws.
            let mut t = 0.;
            let mut last_jump = 0.;
            let mut at_jump = lam;
            let flow = |initial, dt| super::relax_intensity(initial, theta_c, kappa * dt);
            while t < duration {
                let rate_bar = lam.max(theta_c) + rho_ext;
                if !rate_bar.is_finite() {
                    return Err(sample_error(SampleError::NonFinite));
                }
                if rate_bar <= 0.0 {
                    lam = flow(at_jump, duration - last_jump);
                    break;
                }
                proposals += 1;
                if proposals > cfg.max_events_per_path {
                    return Err(HawkesContagionError::PathEventCapExceeded(
                        cfg.max_events_per_path,
                    ));
                }
                let dt = -strm.next_u01().ln() / rate_bar;
                if t + dt >= duration {
                    lam = flow(at_jump, duration - last_jump);
                    break;
                }
                t += dt;
                lam = flow(at_jump, t - last_jump);
                let u_acc = strm.next_u01() * rate_bar;
                let jump = if u_acc < lam {
                    let ell = params.loss_distribution.sample(&mut strm);
                    n_def += 1;
                    cum_loss += ell;
                    delta_self * ell
                } else if u_acc < lam + rho_ext {
                    let y = params.ext_shock_distribution.sample(&mut strm);
                    m_ext += 1;
                    delta_ext * y
                } else {
                    0.
                };
                if jump != 0. {
                    lam += jump;
                    at_jump = lam;
                    last_jump = t;
                }
            }
        }

        intensity.push(lam).map_err(sample_error)?;
        count.push(n_def as f64).map_err(sample_error)?;
        losses.push(cum_loss).map_err(sample_error)?;
        sum_m += m_ext as f64;
        if n_def > 0 {
            lam_def.push(lam);
        } else {
            lam_nodef.push(lam);
        }
        for (samples, &(ka, kd)) in tranches.iter_mut().zip(&cfg.tranches) {
            samples
                .push((cum_loss - ka).max(0.0).min(kd - ka))
                .map_err(sample_error)?;
        }
        for (i, &k) in cfg.kth_orders.iter().enumerate() {
            if n_def < k {
                k_sum[i] += 1.0;
            }
        }
    }

    let n = cfg.num_paths as f64;
    let stats = |samples: AntitheticStats| -> HResult<_> {
        let (mean, se) = samples.finish().map_err(sample_error)?;
        let variance = (n * se) * se;
        if !variance.is_finite() {
            return Err(sample_error(SampleError::Numerical));
        }
        Ok((mean, variance, se))
    };
    let conditional = |s: AntitheticMean<f64>| match s.finish() {
        Err(SampleError::TooFew) => Ok(f64::NAN), // No paths in this group.
        v => v.map_err(sample_error),
    };
    let (mean_intensity, var_intensity, se_intensity) = stats(intensity)?;
    let (mean_default_count, var_default_count, se_default_count) = stats(count)?;
    let (mean_cumulative_loss, var_cumulative_loss, se_cumulative_loss) = stats(losses)?;

    Ok(HawkesMcReport {
        num_paths: cfg.num_paths,
        mean_intensity,
        se_intensity,
        var_intensity,
        mean_default_count,
        se_default_count,
        var_default_count,
        mean_cumulative_loss,
        se_cumulative_loss,
        var_cumulative_loss,
        mean_ext_shock_count: sum_m / n,
        conditional_intensity_given_default: conditional(lam_def)?,
        conditional_intensity_given_no_default: conditional(lam_nodef)?,
        tranche_expected_losses: tranches
            .into_iter()
            .map(AntitheticStats::finish)
            .collect::<Result<_, _>>()
            .map_err(sample_error)?,
        kth_survival_probs: k_sum
            .iter()
            .map(|&s| {
                let p = s / n;
                (p, (p * (1.0 - p) / n).max(0.0).sqrt())
            })
            .collect(),
    })
}

/// Specification for Giesecke–Goldberg top-down constituent random thinning.
#[derive(Clone, Debug, PartialEq)]
pub struct HawkesConstituentThinningSpec<T: Real = f64> {
    pub constituent_weights: Vec<T>,
    pub horizon: f64,
    pub payment_times: Vec<f64>,
    pub recovery_rate: T,
    pub discount: HawkesDiscountCurve<T>,
}

/// Outputs of [`thin_hawkes_to_constituents`].
#[derive(Clone, Debug, PartialEq)]
pub struct HawkesConstituentThinningReport<T: Real = f64> {
    pub normalized_thinning_probs: Vec<T>,
    pub constituent_survival_probs: Vec<T>,
    pub constituent_fair_spreads: Vec<T>,
    pub pairwise_joint_survival: Vec<Vec<T>>,
    pub pairwise_default_correlation: Vec<Vec<T>>,
}

/// Top-down Giesecke–Goldberg random thinning from portfolio Hawkes intensity to individual obligors:
/// $Q_i(T) = \Phi(0, \ln(1 - Z_i), 0; T)$, $Q_{ij}(T) = \Phi(0, \ln(1 - Z_i - Z_j), 0; T)$.
pub fn thin_hawkes_to_constituents<T: Real>(
    params: &HawkesContagionParams<T>,
    spec: &HawkesConstituentThinningSpec<T>,
    cfg: HawkesRiccatiConfig,
) -> HResult<HawkesConstituentThinningReport<T>> {
    TapeScope::rollback_on_err(|| {
        cfg.validate()?;
        params.validate_inner(cfg.enforce_subcritical)?;
        spec.discount.validate()?;
        if spec.constituent_weights.len() < 2
            || !spec.horizon.is_finite()
            || spec.horizon <= 0.0
            || !spec.recovery_rate.all_lanes_finite()
            || !(0.0..1.0).contains(&spec.recovery_rate.val())
            || spec
                .constituent_weights
                .iter()
                .any(|w| !w.all_lanes_finite() || w.val() <= 0.0)
        {
            return Err(HawkesContagionError::InvalidInput(
                "invalid constituent thinning spec".into(),
            ));
        }
        if !spec.payment_times.is_empty() {
            validate_schedule(&spec.payment_times, &[])?;
        }

        let m = spec.constituent_weights.len();
        // A common scale cancels in the probabilities and keeps their sum finite.
        let scale = spec
            .constituent_weights
            .iter()
            .map(|w| w.val())
            .fold(0.0, f64::max);
        let mut z: Vec<T> = spec
            .constituent_weights
            .iter()
            .map(|&w| w / scale)
            .collect();
        let w_sum = z.iter().copied().fold(T::zero(), |a, w| a + w);
        for p in &mut z {
            *p /= w_sum;
            if !p.all_lanes_finite() || p.val() <= 0.0 {
                return Err(HawkesContagionError::NonFiniteResult(
                    "unrepresentable constituent thinning probability".into(),
                ));
            }
        }
        let p_primal = params.primal();

        let terminal = [spec.horizon];
        let terminal_grid = build_tau_grid(&terminal, &params.baseline.knot_times);
        let payment_grid = build_tau_grid(&spec.payment_times, &params.baseline.knot_times);
        let shared = spec
            .payment_times
            .binary_search_by(|t| t.total_cmp(&spec.horizon))
            .ok();
        let poisson = params.deterministic_intensity();
        let log_survival = |prob: T, horizons: &[f64], tau_grid: &[f64]| -> HResult<Vec<T>> {
            let one_m = T::one() - prob;
            if poisson || (one_m.val() <= 0. && !one_m.has_nonzero_derivative_lanes()) {
                let mut logs = zero_self_cumulants_multi(params, horizons, 0)?.log_p0_by_date;
                if poisson {
                    for x in &mut logs {
                        *x *= prob;
                    }
                }
                return Ok(logs);
            }
            Ok(log_riccati_multi_horizon(
                params,
                &p_primal,
                horizons,
                tau_grid,
                super::MultiTransform::Thinned(prob),
                cfg,
            )?
            .into_iter()
            .map(|c| c.re)
            .collect())
        };

        let mut q_i = Vec::with_capacity(m);
        let mut spreads = Vec::new();
        let lgd = T::one() - spec.recovery_rate;
        for &zi in &z {
            let q_curve = if spec.payment_times.is_empty() {
                Vec::new()
            } else {
                log_survival(zi, &spec.payment_times, &payment_grid)?
            };
            q_i.push(if let Some(k) = shared {
                q_curve[k]
            } else {
                log_survival(zi, &terminal, &terminal_grid)?[0]
            });
            if !q_curve.is_empty() {
                let (mut prot, mut rpv01, mut prev_t, mut prev_q) =
                    (T::zero(), T::zero(), 0.0, T::one());
                let mut prev_log = T::zero();
                for (&t, &log_q) in spec.payment_times.iter().zip(q_curve.iter()) {
                    let qt = log_q.exp();
                    let dp = prev_q * (-(log_q - prev_log).exp_m1());
                    prev_log = log_q;
                    prot += lgd * spec.discount.df(0.5 * (prev_t + t)) * dp;
                    rpv01 += spec.discount.df(t) * (prev_q + qt) * 0.5 * (t - prev_t);
                    prev_t = t;
                    prev_q = qt;
                }
                if !rpv01.all_lanes_finite() || rpv01.val() <= 0. {
                    return Err(HawkesContagionError::NonFiniteResult(
                        "constituent risky annuity is zero or non-finite".into(),
                    ));
                }
                spreads.push(prot / rpv01);
            }
        }

        let logs = q_i;
        let q_i: Vec<_> = logs.iter().map(|x| x.exp()).collect();
        let mut q_ij = vec![vec![T::zero(); m]; m];
        let mut rho_ij = vec![vec![T::zero(); m]; m];
        for i in 0..m {
            q_ij[i][i] = q_i[i];
            rho_ij[i][i] = T::one();
            for j in (i + 1)..m {
                let both = if m == 2 { T::one() } else { z[i] + z[j] };
                let sum = logs[i] + logs[j];
                let log_join = if poisson {
                    sum
                } else {
                    log_survival(both, &terminal, &terminal_grid)?[0]
                };
                let q2 = log_join.exp();
                q_ij[i][j] = q2;
                q_ij[j][i] = q2;
                let rho = if poisson || logs[i].val() == 0. || logs[j].val() == 0. {
                    T::zero()
                } else {
                    let (lo, hi) = if z[i].val() < z[j].val() {
                        (i, j)
                    } else {
                        (j, i)
                    };
                    let gap = if z[lo].val() <= f64::EPSILON.sqrt() * z[hi].val() {
                        // L(x) = log E[(1-x)^N]. Resolve L(b+a)-L(b) as
                        // a L'(b+a/2) for a/b below sqrt(eps), where the
                        // midpoint error is second order in the weight ratio.
                        let mid = Jet1::variable(z[hi] + z[lo] * 0.5);
                        let slope = log_riccati_multi_horizon(
                            &params.map(Jet1::constant),
                            &p_primal,
                            &terminal,
                            &terminal_grid,
                            super::MultiTransform::Thinned(mid),
                            cfg,
                        )?[0]
                            .re
                            .dv;
                        logs[lo] - z[lo] * slope
                    } else {
                        sum - log_join
                    };
                    let denom = (-logs[i].exp_m1()).sqrt() * (-logs[j].exp_m1()).sqrt();
                    (log_join - sum * 0.5).exp() * (-gap.exp_m1()) / denom
                };
                rho_ij[i][j] = rho;
                rho_ij[j][i] = rho;
            }
        }
        if q_i
            .iter()
            .chain(&spreads)
            .chain(q_ij.iter().flatten())
            .chain(rho_ij.iter().flatten())
            .any(|x| !x.all_lanes_finite())
        {
            return Err(HawkesContagionError::NonFiniteResult(
                "non-finite constituent thinning output".into(),
            ));
        }
        Ok(HawkesConstituentThinningReport {
            normalized_thinning_probs: z,
            constituent_survival_probs: q_i,
            constituent_fair_spreads: spreads,
            pairwise_joint_survival: q_ij,
            pairwise_default_correlation: rho_ij,
        })
    })
}

/// Specification for Hawkes Contagion Wrong-Way Risk CVA (`price_hawkes_contagion_wwr_cva`).
///
/// Counterparty hazard is $\lambda_t^{\mathrm{cpty}} = h_0 + \beta_{\mathrm{cpty}} \lambda_t$
/// and exposure is $E_t = \mathrm{EPE}(t)\,\frac{\exp(\alpha_\lambda \lambda_t + \alpha_L L_t)}{\mathbb{E}[\exp(\alpha_\lambda \lambda_t + \alpha_L L_t)]}$,
/// keeping marginal $\mathbb{E}\[E_t\] = \mathrm{EPE}(t)$ invariant while isolating pure WWR uplift.
#[derive(Clone, Debug, PartialEq)]
pub struct HawkesContagionWwrCvaSpec<T: Real = f64> {
    pub idiosyncratic_hazard: T,
    pub cpty_contagion_beta: T,
    pub exposure_intensity_coupling: T,
    pub exposure_loss_coupling: T,
    pub recovery_rate: T,
    /// Strictly increasing positive times. The final time is the CVA horizon.
    pub exposure_times: Vec<f64>,
    pub exposure_profile: Vec<T>,
    pub epe_at_zero: T,
    pub discount: HawkesDiscountCurve<T>,
    pub quadrature_order: usize,
}

/// Valuation outputs for [`price_hawkes_contagion_wwr_cva`].
#[derive(Clone, Debug, PartialEq)]
pub struct HawkesContagionWwrCvaReport<T: Real = f64> {
    pub independent_cva: T,
    pub wwr_cva: T,
    pub wwr_uplift: T,
    pub wwr_multiplier: T,
    pub terminal_cpty_survival: T,
    pub terminal_cpty_default_prob: T,
}

#[inline]
fn cva_riccati_tangent_rhs<S: HawkesScalar>(
    p: &HawkesContagionParams<S>,
    theta_c: S,
    u: S,
    q: S,
    st: [S; 4],
) -> HResult<[S; 4]> {
    let [b, _a, bw, _aw] = st;
    if !b.all_lanes_finite()
        || !bw.all_lanes_finite()
        || b.val().abs() > STATE_BLOWUP_LIMIT
        || bw.val().abs() > STATE_BLOWUP_LIMIT
    {
        return Err(HawkesContagionError::ExplosionOrStripBreach(
            "CVA Riccati state blew up".into(),
        ));
    }
    let (ml, dml) = p
        .loss_distribution
        .real_mgf_and_deriv(u + p.self_excitation * b)?;
    let db = -p.mean_reversion * b - q + (ml - S::one());
    let dbw = (-p.mean_reversion + p.self_excitation * dml) * bw;
    let mut da = p.mean_reversion * theta_c * b;
    let mut daw = p.mean_reversion * theta_c * bw;
    if p.has_external_shocks() {
        let (my, dmy) = p
            .ext_shock_distribution
            .real_mgf_and_deriv(p.ext_excitation * b)?;
        da += p.ext_arrival_rate * (my - S::one());
        daw += p.ext_arrival_rate * p.ext_excitation * dmy * bw;
    }
    Ok([db, da, dbw, daw])
}

fn apply_cva_eq_tail<S: HawkesScalar>(
    p: &HawkesContagionParams<S>,
    theta_c: S,
    u: S,
    q: S,
    st: [S; 4],
    rem: f64,
) -> HResult<[S; 4]> {
    let [mut b, mut a, _bw, aw] = st;
    for _ in 0..2 {
        let (ml, dml) = p
            .loss_distribution
            .real_mgf_and_deriv(u + p.self_excitation * b)?;
        let f = -p.mean_reversion * b - q + (ml - S::one());
        let df = -p.mean_reversion + p.self_excitation * dml;
        if !df.all_lanes_finite() || df.val().abs() <= 1e-14 {
            return Err(HawkesContagionError::ExplosionOrStripBreach(
                "singular CVA equilibrium Jacobian".into(),
            ));
        }
        b -= f / df;
        if !b.all_lanes_finite() || b.val().abs() > STATE_BLOWUP_LIMIT {
            return Err(HawkesContagionError::ExplosionOrStripBreach(
                "non-finite CVA equilibrium state".into(),
            ));
        }
    }
    let mut da = p.mean_reversion * theta_c * b;
    if p.has_external_shocks() {
        let (my, _) = p
            .ext_shock_distribution
            .real_mgf_and_deriv(p.ext_excitation * b)?;
        da += p.ext_arrival_rate * (my - S::one());
    }
    if !da.all_lanes_finite() {
        return Err(HawkesContagionError::ExplosionOrStripBreach(
            "non-finite CVA equilibrium drift".into(),
        ));
    }
    a += da * rem;
    Ok([b, a, S::zero(), aw])
}

/// Evaluate $(\log\Psi, \partial_w \log\Psi)$ for $\Psi = \mathbb{E}[e^{u L_t + w \lambda_t - q \int_0^t \lambda_s ds}]$.
fn solve_cva_riccati_and_tangent<S: HawkesScalar>(
    p: &HawkesContagionParams<S>,
    p_primal: &HawkesContagionParams<f64>,
    horizon: f64,
    u: S,
    w: S,
    q: S,
    cfg: HawkesRiccatiConfig,
) -> HResult<(S, S)> {
    if horizon <= 0.0 {
        return Ok((w * p.initial_intensity, p.initial_intensity));
    }
    let clock = super::riccati_clock(p_primal.mean_reversion, horizon, w.val().abs());
    let p = &*p.on_clock(clock);
    let p_primal = &*p_primal.on_clock(clock);
    let w = w * clock;
    let mut st = [w, S::zero(), S::one(), S::zero()];
    let mut st_p = [w.val(), 0.0, 1.0, 0.0];
    let replay = p.needs_replay(&[u, w, q]);
    let (up, qp, w_abs) = (u.val(), q.val(), w.val().abs());
    let mut cva_cfg = cfg;
    cva_cfg.min_steps_per_panel = cfg.min_steps_per_panel.max(2);

    let kappa = p_primal.mean_reversion;
    let j0_scale = p_primal
        .loss_distribution
        .real_mgf_and_deriv(up + p_primal.self_excitation * w.val())
        .map(|(_, dml)| (-kappa + p_primal.self_excitation * dml).abs())
        .unwrap_or(kappa);
    let step_rate = j0_scale.clamp(0.08 * kappa, kappa).max(0.25);
    let h_cap = 0.05 / step_rate;
    let mut tau_start = 0.0;
    for (t_a, t_b, theta_c) in p.baseline.segments_up_to(horizon).into_iter().rev() {
        let len = (t_b - t_a) * clock;
        let tp = theta_c.val();
        let (mesh, next_p) = adaptive_rk45_panel(
            st_p,
            tau_start,
            len,
            h_cap,
            cva_cfg,
            |y| cva_riccati_tangent_rhs(p_primal, tp, up, qp, y),
            |tau_el, y, k1| {
                let [b, _a, bw, _aw] = y;
                let db = k1[0];
                if db.abs() > 1e-13 * kappa * (1.0 + b.abs()) || bw.abs() > 1e-14 * (1.0 + w_abs) {
                    return false;
                }
                let Ok((_, dml)) = p_primal
                    .loss_distribution
                    .real_mgf_and_deriv(up + p_primal.self_excitation * b)
                else {
                    return false;
                };
                let relax_rate = kappa - p_primal.self_excitation * dml;
                if !relax_rate.is_finite() || relax_rate <= 1e-6 * kappa {
                    return false;
                }
                tau_el * relax_rate.min(kappa) >= 45.0
            },
            |y, rem| apply_cva_eq_tail(p_primal, tp, up, qp, y, rem),
        )?;
        st_p = next_p;
        st = march_rk5_panel(
            st,
            &mesh,
            st_p,
            replay,
            |y| cva_riccati_tangent_rhs(p, theta_c, u, q, y),
            |y, rem| apply_cva_eq_tail(p, theta_c, u, q, y, rem),
        )?;
        tau_start += len;
    }

    let [b, a, bw, aw] = st;
    let log_psi = a + b * p.initial_intensity;
    let tangent = (aw + bw * p.initial_intensity) * clock;
    if !log_psi.all_lanes_finite() || !tangent.all_lanes_finite() {
        return Err(HawkesContagionError::ExplosionOrStripBreach(
            "CVA Riccati exponent overflow".into(),
        ));
    }
    Ok((log_psi, tangent))
}

/// Evaluate Hawkes Contagion Wrong-Way Risk CVA via exact Riccati + tangent ODE quadrature,
/// separating independent CVA from contagion WWR uplift.
pub fn price_hawkes_contagion_wwr_cva<T: Real>(
    params: &HawkesContagionParams<T>,
    spec: &HawkesContagionWwrCvaSpec<T>,
    cfg: HawkesRiccatiConfig,
) -> HResult<HawkesContagionWwrCvaReport<T>> {
    TapeScope::rollback_on_err(|| {
        cfg.validate()?;
        params.validate_inner(cfg.enforce_subcritical)?;
        spec.discount.validate()?;
        if !spec.idiosyncratic_hazard.all_lanes_finite()
            || spec.idiosyncratic_hazard.val() < 0.0
            || !spec.cpty_contagion_beta.all_lanes_finite()
            || spec.cpty_contagion_beta.val() < 0.0
            || !spec.exposure_intensity_coupling.all_lanes_finite()
            || !spec.exposure_loss_coupling.all_lanes_finite()
            || !spec.recovery_rate.all_lanes_finite()
            || !(0.0..1.0).contains(&spec.recovery_rate.val())
            || !spec.epe_at_zero.all_lanes_finite()
            || spec.epe_at_zero.val() < 0.0
            || spec.exposure_times.is_empty()
            || spec.exposure_times.len() != spec.exposure_profile.len()
            || spec
                .exposure_times
                .iter()
                .any(|t| !t.is_finite() || *t <= 0.0)
            || spec.exposure_times.windows(2).any(|w| w[1] <= w[0])
            || spec
                .exposure_profile
                .iter()
                .any(|e| !e.all_lanes_finite() || e.val() < 0.0)
        {
            return Err(HawkesContagionError::InvalidInput(
                "invalid Hawkes WWR-CVA spec".into(),
            ));
        }

        let horizon = *spec.exposure_times.last().unwrap();
        let p_primal = params.primal();
        let gl = gauss_legendre(spec.quadrature_order.clamp(8, 32));
        let lgd = T::one() - spec.recovery_rate;
        let (h0, beta, a_lam, a_loss) = (
            spec.idiosyncratic_hazard,
            spec.cpty_contagion_beta,
            spec.exposure_intensity_coupling,
            spec.exposure_loss_coupling,
        );

        let mut knots =
            Vec::with_capacity(spec.exposure_times.len() + params.baseline.knot_times.len() + 1);
        knots.push(0.0);
        knots.extend_from_slice(&spec.exposure_times);
        knots.extend(
            params
                .baseline
                .knot_times
                .iter()
                .copied()
                .filter(|&k| k > 0.0 && k < horizon),
        );
        if let HawkesDiscountCurve::DiscountFactors { times, .. } = &spec.discount {
            knots.extend(times.iter().copied().take_while(|&k| k < horizon));
        }
        knots.sort_by(f64::total_cmp);
        knots.dedup();

        let eval_epe = |t: f64| -> T {
            if t <= 0.0 {
                return spec.epe_at_zero;
            }
            let idx = spec.exposure_times.partition_point(|&x| x < t);
            if idx == 0 {
                let w = t / spec.exposure_times[0];
                spec.epe_at_zero * (1.0 - w) + spec.exposure_profile[0] * w
            } else if idx >= spec.exposure_times.len() {
                *spec.exposure_profile.last().unwrap()
            } else {
                let (t0, t1) = (spec.exposure_times[idx - 1], spec.exposure_times[idx]);
                let w = (t - t0) / (t1 - t0);
                spec.exposure_profile[idx - 1] * (1.0 - w) + spec.exposure_profile[idx] * w
            }
        };

        let (mut cva_indep, mut cva_wwr) = (T::zero(), T::zero());
        let inactive_zero = |x: T| x.val() == 0. && !x.has_nonzero_derivative_lanes();
        let no_tilt = inactive_zero(a_lam) && inactive_zero(a_loss);
        let no_beta = inactive_zero(beta);
        for w_pan in knots.windows(2) {
            let (mid, half) = (w_pan[0].midpoint(w_pan[1]), 0.5 * (w_pan[1] - w_pan[0]));
            let (mut pan_ind, mut pan_wwr) = (T::zero(), T::zero());
            for (&nx, &nw) in gl.nodes().iter().zip(gl.weights().iter()) {
                let t = mid + half * nx;
                let df = spec.discount.df(t);
                let epe = eval_epe(t);
                let solve = |loss, intensity, q| {
                    solve_cva_riccati_and_tangent(params, &p_primal, t, loss, intensity, q, cfg)
                };
                let density = |log_survival: T, hazard: T| {
                    lgd * df * epe * (log_survival - h0 * t).exp() * (h0 + beta * hazard)
                };
                let (log_ind, dlog_ind) = solve(T::zero(), T::zero(), beta)?;
                let f_ind = density(log_ind, dlog_ind);
                pan_ind += f_ind * nw;

                let f_wwr = if no_tilt {
                    f_ind
                } else {
                    // Validate the exposure transform even when beta is zero.
                    let (log_z, _) = solve(a_loss, a_lam, T::zero())?;
                    if no_beta {
                        f_ind
                    } else {
                        let (log_w, dlog_w) = solve(a_loss, a_lam, beta)?;
                        density(log_w - log_z, dlog_w)
                    }
                };
                pan_wwr += f_wwr * nw;
            }
            cva_indep += pan_ind * half;
            cva_wwr += pan_wwr * half;
        }

        let (log_term, _) = solve_cva_riccati_and_tangent(
            params,
            &p_primal,
            horizon,
            T::zero(),
            T::zero(),
            beta,
            cfg,
        )?;
        let log_survival = log_term - h0 * horizon;
        let terminal_cpty_survival = log_survival.exp();
        let terminal_cpty_default_prob = -log_survival.exp_m1();
        let wwr_uplift = cva_wwr - cva_indep;
        let wwr_multiplier = if cva_indep.val() != 0. {
            cva_wwr / cva_indep
        } else {
            T::one()
        };
        if [
            cva_indep,
            cva_wwr,
            wwr_uplift,
            wwr_multiplier,
            terminal_cpty_survival,
            terminal_cpty_default_prob,
        ]
        .iter()
        .any(|x| !x.all_lanes_finite())
        {
            return Err(HawkesContagionError::NonFiniteResult(
                "non-finite Hawkes WWR-CVA".into(),
            ));
        }
        Ok(HawkesContagionWwrCvaReport {
            independent_cva: cva_indep,
            wwr_cva: cva_wwr,
            wwr_uplift,
            wwr_multiplier,
            terminal_cpty_survival,
            terminal_cpty_default_prob,
        })
    })
}

// ============================================================================
// 7. Simultaneous Index + Tranche Calibration via Damped LM & IFT
// ============================================================================

/// Market quote instrument for simultaneous Hawkes–Dassios–Zhao calibration.
#[derive(Clone, Debug, PartialEq)]
pub enum HawkesCalibrationQuote<T = f64> {
    IndexParSpread {
        payment_times: Vec<f64>,
        target_spread: T,
        weight: f64,
    },
    TrancheParSpread {
        attachment: T,
        detachment: T,
        payment_times: Vec<f64>,
        target_spread: T,
        weight: f64,
    },
    TrancheUpfront {
        attachment: T,
        detachment: T,
        payment_times: Vec<f64>,
        running_spread: T,
        target_upfront: T,
        weight: f64,
    },
    TrancheExpectedLoss {
        attachment: T,
        detachment: T,
        maturity: f64,
        target_expected_loss: T,
        weight: f64,
    },
}

impl<T: Copy> HawkesCalibrationQuote<T> {
    fn map<U>(&self, f: impl Fn(T) -> U) -> HawkesCalibrationQuote<U> {
        match self {
            Self::IndexParSpread {
                payment_times,
                target_spread,
                weight,
            } => HawkesCalibrationQuote::IndexParSpread {
                payment_times: payment_times.clone(),
                target_spread: f(*target_spread),
                weight: *weight,
            },
            Self::TrancheParSpread {
                attachment,
                detachment,
                payment_times,
                target_spread,
                weight,
            } => HawkesCalibrationQuote::TrancheParSpread {
                attachment: f(*attachment),
                detachment: f(*detachment),
                payment_times: payment_times.clone(),
                target_spread: f(*target_spread),
                weight: *weight,
            },
            Self::TrancheUpfront {
                attachment,
                detachment,
                payment_times,
                running_spread,
                target_upfront,
                weight,
            } => HawkesCalibrationQuote::TrancheUpfront {
                attachment: f(*attachment),
                detachment: f(*detachment),
                payment_times: payment_times.clone(),
                running_spread: f(*running_spread),
                target_upfront: f(*target_upfront),
                weight: *weight,
            },
            Self::TrancheExpectedLoss {
                attachment,
                detachment,
                maturity,
                target_expected_loss,
                weight,
            } => HawkesCalibrationQuote::TrancheExpectedLoss {
                attachment: f(*attachment),
                detachment: f(*detachment),
                maturity: *maturity,
                target_expected_loss: f(*target_expected_loss),
                weight: *weight,
            },
        }
    }
}

/// Configuration for [`calibrate_hawkes_contagion_tranches`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HawkesCalibrationConfig {
    pub fourier: HawkesFourierConfig,
    /// Calibrate 5 parameters $(\lambda_0, \kappa, \theta, \delta_{\mathrm{self}}, \rho_{\mathrm{ext}})$ when `true`,
    /// or 4 core parameters $(\lambda_0, \kappa, \theta, \delta_{\mathrm{self}})$ when `false`.
    pub calibrate_ext_arrival_rate: bool,
    pub max_iterations: usize,
    pub residual_tol: f64,
    pub grad_tol: f64,
    pub step_tol: f64,
    pub initial_lm_damping: f64,
    pub svd_rcond: f64,
    pub max_branching_ratio: f64,
}

impl Default for HawkesCalibrationConfig {
    fn default() -> Self {
        Self {
            fourier: HawkesFourierConfig::default(),
            calibrate_ext_arrival_rate: false,
            max_iterations: 80,
            residual_tol: 1e-11,
            grad_tol: 1e-11,
            step_tol: 1e-12,
            initial_lm_damping: 1e-3,
            svd_rcond: 1e-11,
            max_branching_ratio: 0.96,
        }
    }
}

/// Calibration outputs lifted with exact `<T: Real>` (`Dual`, `Dual2`, `TapeVar`) sensitivities.
#[derive(Clone, Debug, PartialEq)]
pub struct HawkesCalibrationReport<T: Real = f64> {
    pub calibrated_params: HawkesContagionParams<T>,
    pub model_values: Vec<T>,
    pub residuals: Vec<T>,
    pub rmse: T,
    pub max_abs_error: T,
    pub iterations: usize,
    pub jacobian_condition_number: f64,
}

fn build_shared_quote_dates<S: HawkesScalar>(
    quotes: &[HawkesCalibrationQuote<S>],
) -> HResult<(Vec<f64>, Vec<Vec<usize>>, f64)> {
    if quotes.is_empty() {
        return Err(HawkesContagionError::InvalidInput(
            "calibration requires quotes".into(),
        ));
    }
    let mut all_dates = Vec::new();
    let mut max_kd = 0.0_f64;
    let check_tr = |ka: S, kd: S, w: f64| -> HResult<()> {
        if !ka.all_lanes_finite()
            || !kd.all_lanes_finite()
            || !w.is_finite()
            || w <= 0.0
            || ka.val() < 0.0
            || kd.val() <= ka.val()
            || kd.val() > 1.0 + 1e-12
        {
            return Err(HawkesContagionError::InvalidInput(
                "invalid tranche quote bounds or weight".into(),
            ));
        }
        Ok(())
    };
    for q in quotes {
        match q {
            HawkesCalibrationQuote::IndexParSpread {
                payment_times,
                target_spread,
                weight,
            } => {
                validate_schedule(payment_times, &[])?;
                if !target_spread.all_lanes_finite() || !weight.is_finite() || *weight <= 0.0 {
                    return Err(HawkesContagionError::InvalidInput(
                        "invalid index quote".into(),
                    ));
                }
                all_dates.extend_from_slice(payment_times);
                max_kd = max_kd.max(1.0);
            }
            HawkesCalibrationQuote::TrancheParSpread {
                attachment,
                detachment,
                payment_times,
                target_spread,
                weight,
            } => {
                validate_schedule(payment_times, &[])?;
                check_tr(*attachment, *detachment, *weight)?;
                if !target_spread.all_lanes_finite() {
                    return Err(HawkesContagionError::InvalidInput(
                        "non-finite target spread".into(),
                    ));
                }
                all_dates.extend_from_slice(payment_times);
                max_kd = max_kd.max(detachment.val());
            }
            HawkesCalibrationQuote::TrancheUpfront {
                attachment,
                detachment,
                payment_times,
                running_spread,
                target_upfront,
                weight,
            } => {
                validate_schedule(payment_times, &[])?;
                check_tr(*attachment, *detachment, *weight)?;
                if !running_spread.all_lanes_finite() || !target_upfront.all_lanes_finite() {
                    return Err(HawkesContagionError::InvalidInput(
                        "non-finite upfront quote".into(),
                    ));
                }
                all_dates.extend_from_slice(payment_times);
                max_kd = max_kd.max(detachment.val());
            }
            HawkesCalibrationQuote::TrancheExpectedLoss {
                attachment,
                detachment,
                maturity,
                target_expected_loss,
                weight,
            } => {
                check_tr(*attachment, *detachment, *weight)?;
                if !maturity.is_finite()
                    || *maturity <= 0.0
                    || !target_expected_loss.all_lanes_finite()
                {
                    return Err(HawkesContagionError::InvalidInput(
                        "invalid expected loss quote".into(),
                    ));
                }
                all_dates.push(*maturity);
                max_kd = max_kd.max(detachment.val());
            }
        }
    }
    all_dates.sort_by(f64::total_cmp);
    all_dates.dedup();
    let unique = all_dates;
    let indices = quotes
        .iter()
        .map(|q| match q {
            HawkesCalibrationQuote::IndexParSpread { payment_times, .. }
            | HawkesCalibrationQuote::TrancheParSpread { payment_times, .. }
            | HawkesCalibrationQuote::TrancheUpfront { payment_times, .. } => payment_times
                .iter()
                .map(|&t| lookup_tau_idx(&unique, t))
                .collect(),
            HawkesCalibrationQuote::TrancheExpectedLoss { maturity, .. } => {
                vec![lookup_tau_idx(&unique, *maturity)]
            }
        })
        .collect();
    Ok((unique, indices, max_kd))
}

fn assemble_params_from_phi<S: HawkesScalar>(
    template: &HawkesContagionParams<S>,
    phi: &[S],
    calibrate_ext: bool,
) -> HawkesContagionParams<S> {
    HawkesContagionParams {
        initial_intensity: phi[0],
        mean_reversion: phi[1],
        baseline: PiecewiseBaselineIntensity::constant(phi[2]),
        self_excitation: phi[3],
        loss_distribution: template.loss_distribution.clone(),
        ext_arrival_rate: if calibrate_ext {
            phi[4]
        } else {
            template.ext_arrival_rate
        },
        ext_excitation: template.ext_excitation,
        ext_shock_distribution: template.ext_shock_distribution.clone(),
    }
}

#[allow(clippy::too_many_arguments)]
fn evaluate_calibration_quotes<S: HawkesScalar>(
    template: &HawkesContagionParams<S>,
    phi: &[S],
    quotes: &[HawkesCalibrationQuote<S>],
    shared_dates: &[f64],
    quote_indices: &[Vec<usize>],
    max_kd: f64,
    discount: &HawkesDiscountCurve<S>,
    cfg: HawkesCalibrationConfig,
) -> HResult<(Vec<S>, Vec<S>)> {
    let p = assemble_params_from_phi(template, phi, cfg.calibrate_ext_arrival_rate);
    p.validate_inner(cfg.fourier.riccati.enforce_subcritical)?;
    let cache = SharedLossCache::build(&p, shared_dates, max_kd, cfg.fourier)?;
    let mut model_vals = Vec::with_capacity(quotes.len());
    let mut residuals = Vec::with_capacity(quotes.len());

    for (q, d_idxs) in quotes.iter().zip(quote_indices.iter()) {
        let (mv, tv, w) = match q {
            HawkesCalibrationQuote::IndexParSpread {
                payment_times,
                target_spread,
                weight,
            } => {
                let (_, _, _, _, _, _, s, _, _, _) = price_tranche_from_cache(
                    &cache,
                    d_idxs,
                    payment_times,
                    &[],
                    discount,
                    S::zero(),
                    S::one(),
                    S::one(),
                    S::zero(),
                    S::zero(),
                    ProtectionSide::Buyer,
                )?;
                (s, *target_spread, *weight)
            }
            HawkesCalibrationQuote::TrancheParSpread {
                attachment,
                detachment,
                payment_times,
                target_spread,
                weight,
            } => {
                let (_, _, _, _, _, _, s, _, _, _) = price_tranche_from_cache(
                    &cache,
                    d_idxs,
                    payment_times,
                    &[],
                    discount,
                    *attachment,
                    *detachment,
                    S::one(),
                    S::zero(),
                    S::zero(),
                    ProtectionSide::Buyer,
                )?;
                (s, *target_spread, *weight)
            }
            HawkesCalibrationQuote::TrancheUpfront {
                attachment,
                detachment,
                payment_times,
                running_spread,
                target_upfront,
                weight,
            } => {
                let (_, _, _, _, _, _, _, upf, _, _) = price_tranche_from_cache(
                    &cache,
                    d_idxs,
                    payment_times,
                    &[],
                    discount,
                    *attachment,
                    *detachment,
                    S::one(),
                    *running_spread,
                    S::zero(),
                    ProtectionSide::Buyer,
                )?;
                (upf, *target_upfront, *weight)
            }
            HawkesCalibrationQuote::TrancheExpectedLoss {
                attachment,
                detachment,
                target_expected_loss,
                weight,
                ..
            } => (
                cache.tranche_expected_loss(d_idxs[0], *attachment, *detachment),
                *target_expected_loss,
                *weight,
            ),
        };
        model_vals.push(mv);
        residuals.push((mv - tv) * w);
    }
    Ok((model_vals, residuals))
}

fn is_phi_feasible(phi: &[f64], mu_l: f64, calibrate_ext: bool, max_eta: f64) -> bool {
    phi.iter().all(|x| x.is_finite())
        && phi[0] > 1e-8
        && phi[1] > 1e-5
        && phi[2] > 1e-8
        && phi[3] >= 0.0
        && phi[3] * mu_l < max_eta * phi[1]
        && (!calibrate_ext || phi[4] >= 0.0)
}

fn svd_invert_guarded(h: &DMatrix<f64>, rcond: f64) -> HResult<(DMatrix<f64>, f64)> {
    let p = h.nrows();
    if p != h.ncols() || h.iter().any(|x| !x.is_finite()) {
        return Err(HawkesContagionError::SingularCalibrationJacobian(
            "non-finite or non-square Jacobian".into(),
        ));
    }
    let svd = h.clone().svd(true, true);
    let smax = svd.singular_values.iter().copied().fold(0.0_f64, f64::max);
    let smin = svd
        .singular_values
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    if !smax.is_finite() || smax <= 1e-14 || !smin.is_finite() || smin <= rcond * smax {
        return Err(HawkesContagionError::SingularCalibrationJacobian(format!(
            "singular Jacobian (sigma_min={smin:.3e}, sigma_max={smax:.3e})"
        )));
    }
    let (u, vt) = (
        svd.u.ok_or_else(|| {
            HawkesContagionError::SingularCalibrationJacobian("missing SVD U".into())
        })?,
        svd.v_t.ok_or_else(|| {
            HawkesContagionError::SingularCalibrationJacobian("missing SVD V^T".into())
        })?,
    );
    let mut inv = DMatrix::zeros(p, p);
    for k in 0..p {
        let inv_s = 1.0 / svd.singular_values[k];
        for i in 0..p {
            for j in 0..p {
                inv[(i, j)] += vt[(k, i)] * inv_s * u[(j, k)];
            }
        }
    }
    Ok((inv, smax / smin))
}

/// Calibrate $(\lambda_0, \kappa, \theta, \delta_{\mathrm{self}})$ (and optional $\rho_{\mathrm{ext}}$)
/// to simultaneous index CDS and CDO tranche quotes via damped Levenberg–Marquardt,
/// with SVD-guarded implicit differentiation of the optimality equations.
pub fn calibrate_hawkes_contagion_tranches<T: Real>(
    initial_guess: &HawkesContagionParams<T>,
    quotes: &[HawkesCalibrationQuote<T>],
    discount: &HawkesDiscountCurve<T>,
    cfg: HawkesCalibrationConfig,
) -> HResult<HawkesCalibrationReport<T>> {
    TapeScope::rollback_on_err(|| {
        let p_dim = if cfg.calibrate_ext_arrival_rate { 5 } else { 4 };
        if quotes.len() < p_dim || !initial_guess.baseline.is_flat() {
            return Err(HawkesContagionError::InvalidInput(
                "calibration needs >= p quotes and a flat baseline theta initial guess".into(),
            ));
        }
        cfg.fourier.validate()?;
        initial_guess.validate()?;
        discount.validate()?;
        let (shared_dates, quote_indices, max_kd) = build_shared_quote_dates(quotes)?;

        let tpl_f64 = initial_guess.primal();
        let q_f64: Vec<_> = quotes.iter().map(|q| q.map(|x| x.val())).collect();
        let d_f64 = discount.map(|x| x.val());
        let tpl_d1 = initial_guess.map(|x| Dual::<5>::from_value(x.val()));
        let q_d1: Vec<_> = quotes
            .iter()
            .map(|q| q.map(|x| Dual::<5>::from_value(x.val())))
            .collect();
        let d_d1 = discount.map(|x| Dual::<5>::from_value(x.val()));
        let tpl_d2 = initial_guess.map(|x| Dual2::<5>::from_value(x.val()));
        let q_d2: Vec<_> = quotes
            .iter()
            .map(|q| q.map(|x| Dual2::<5>::from_value(x.val())))
            .collect();
        let d_d2 = discount.map(|x| Dual2::<5>::from_value(x.val()));
        let (mu_l, _) = tpl_f64.loss_distribution.raw_moments();

        let mut phi = if cfg.calibrate_ext_arrival_rate {
            vec![
                tpl_f64.initial_intensity,
                tpl_f64.mean_reversion,
                tpl_f64.baseline.levels[0],
                tpl_f64.self_excitation,
                tpl_f64.ext_arrival_rate,
            ]
        } else {
            vec![
                tpl_f64.initial_intensity,
                tpl_f64.mean_reversion,
                tpl_f64.baseline.levels[0],
                tpl_f64.self_excitation,
            ]
        };
        if !is_phi_feasible(
            &phi,
            mu_l,
            cfg.calibrate_ext_arrival_rate,
            cfg.max_branching_ratio,
        ) {
            return Err(HawkesContagionError::InvalidInput(
                "initial_guess outside feasible subcritical region".into(),
            ));
        }

        let m = quotes.len();
        let mut damping = cfg.initial_lm_damping.max(1e-8);
        let (mut converged, mut iterations) = (false, 0usize);
        let (_, mut r_cur) = evaluate_calibration_quotes(
            &tpl_f64,
            &phi,
            &q_f64,
            &shared_dates,
            &quote_indices,
            max_kd,
            &d_f64,
            cfg,
        )?;
        let mut cost = 0.5 * r_cur.iter().map(|x| x * x).sum::<f64>();

        for iter in 0..cfg.max_iterations {
            iterations = iter + 1;
            let phi_d1: Vec<Dual<5>> = phi
                .iter()
                .enumerate()
                .map(|(k, &v)| Dual::variable(v, k))
                .collect();
            let (_, r_d1) = evaluate_calibration_quotes(
                &tpl_d1,
                &phi_d1,
                &q_d1,
                &shared_dates,
                &quote_indices,
                max_kd,
                &d_d1,
                cfg,
            )?;
            let mut j_mat = DMatrix::zeros(m, p_dim);
            let mut r_vec = DVector::zeros(m);
            for i in 0..m {
                r_vec[i] = Real::val(r_d1[i]);
                for k in 0..p_dim {
                    j_mat[(i, k)] = r_d1[i].d[k];
                }
            }
            let grad = j_mat.transpose() * &r_vec;
            let r_inf = r_vec.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
            let g_inf = grad.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
            if r_inf <= cfg.residual_tol || g_inf <= cfg.grad_tol {
                converged = true;
                break;
            }

            let jtj = j_mat.transpose() * &j_mat;
            let (mut accepted, mut step_norm) = (false, 0.0_f64);
            for _ in 0..16 {
                let mut lhs = jtj.clone();
                for k in 0..p_dim {
                    lhs[(k, k)] += damping * lhs[(k, k)].abs().max(1e-6);
                }
                let Ok(step) = lhs.svd(true, true).solve(&(-&grad), 1e-14) else {
                    damping *= 10.0;
                    continue;
                };
                let phi_try: Vec<f64> = phi.iter().enumerate().map(|(k, &v)| v + step[k]).collect();
                step_norm = step.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
                if !is_phi_feasible(
                    &phi_try,
                    mu_l,
                    cfg.calibrate_ext_arrival_rate,
                    cfg.max_branching_ratio,
                ) {
                    damping *= 5.0;
                    continue;
                }
                if let Ok((_, r_try)) = evaluate_calibration_quotes(
                    &tpl_f64,
                    &phi_try,
                    &q_f64,
                    &shared_dates,
                    &quote_indices,
                    max_kd,
                    &d_f64,
                    cfg,
                ) {
                    let cost_try = 0.5 * r_try.iter().map(|x| x * x).sum::<f64>();
                    if cost_try < cost {
                        phi = phi_try;
                        r_cur = r_try;
                        cost = cost_try;
                        damping = (damping * 0.3).max(1e-12);
                        accepted = true;
                        break;
                    }
                }
                damping = (damping * 5.0).min(1e12);
            }
            if !accepted {
                if g_inf <= cfg.grad_tol.max(1e-8) || r_inf <= cfg.residual_tol.max(1e-7) {
                    converged = true;
                }
                break;
            }
            if step_norm <= cfg.step_tol
                && (r_cur.iter().map(|x| x.abs()).fold(0.0_f64, f64::max)
                    <= cfg.residual_tol.max(1e-6)
                    || g_inf <= cfg.grad_tol.max(1e-8))
            {
                converged = true;
                break;
            }
        }

        // Exact Newton polish on F(phi) = 0 + exact optimality Jacobian H = dF/dphi via Dual2<5>.
        let is_square = m == p_dim;
        let eval_f_and_h = |phi_v: &[f64]| -> HResult<(DVector<f64>, DMatrix<f64>)> {
            let phi_d2: Vec<Dual2<5>> = phi_v
                .iter()
                .enumerate()
                .map(|(k, &v)| Dual2::variable(v, k))
                .collect();
            let (_, r_d2) = evaluate_calibration_quotes(
                &tpl_d2,
                &phi_d2,
                &q_d2,
                &shared_dates,
                &quote_indices,
                max_kd,
                &d_d2,
                cfg,
            )?;
            let mut f_vec = DVector::zeros(p_dim);
            let mut h_mat = DMatrix::zeros(p_dim, p_dim);
            if is_square {
                for i in 0..p_dim {
                    f_vec[i] = Real::val(r_d2[i]);
                    for k in 0..p_dim {
                        h_mat[(i, k)] = r_d2[i].d1[k];
                    }
                }
            } else {
                for k in 0..p_dim {
                    f_vec[k] = (0..m).map(|i| r_d2[i].d1[k] * Real::val(r_d2[i])).sum();
                    for l in 0..p_dim {
                        h_mat[(k, l)] = (0..m)
                            .map(|i| {
                                r_d2[i].d1[k] * r_d2[i].d1[l]
                                    + Real::val(r_d2[i]) * r_d2[i].d2[k][l]
                            })
                            .sum();
                    }
                }
            }
            Ok((f_vec, h_mat))
        };

        let tol_check = if is_square {
            cfg.residual_tol.max(1e-13)
        } else {
            cfg.grad_tol.max(1e-13)
        };
        let polish_budget = if converged {
            6
        } else {
            cfg.max_iterations.saturating_sub(iterations).min(6)
        };
        let (mut f_vec, mut h_opt) = eval_f_and_h(&phi)?;
        let vec_inf_norm = |v: &DVector<f64>| -> f64 {
            if v.iter().any(|x| !x.is_finite()) {
                f64::NAN
            } else {
                v.iter().map(|x| x.abs()).fold(0.0_f64, f64::max)
            }
        };
        let mut f_inf = vec_inf_norm(&f_vec);
        if f_inf.is_finite() && f_inf <= tol_check {
            converged = true;
        }
        for _ in 0..polish_budget {
            if f_inf.is_finite() && f_inf <= 1e-13 {
                converged = true;
                break;
            }
            let Ok((h_inv, _)) = svd_invert_guarded(&h_opt, cfg.svd_rcond) else {
                break;
            };
            let delta = -h_inv * &f_vec;
            let mut improved = false;
            for &alpha in &[1.0_f64, 0.5, 0.25, 0.125] {
                let phi_try: Vec<f64> = phi
                    .iter()
                    .enumerate()
                    .map(|(k, &v)| v + alpha * delta[k])
                    .collect();
                if !is_phi_feasible(
                    &phi_try,
                    mu_l,
                    cfg.calibrate_ext_arrival_rate,
                    cfg.max_branching_ratio,
                ) {
                    continue;
                }
                if let Ok((f_try, h_try)) = eval_f_and_h(&phi_try) {
                    let f_try_inf = vec_inf_norm(&f_try);
                    if f_try_inf.is_finite() && f_try_inf < f_inf {
                        phi = phi_try;
                        f_vec = f_try;
                        h_opt = h_try;
                        f_inf = f_try_inf;
                        if f_inf <= tol_check {
                            converged = true;
                        }
                        improved = true;
                        break;
                    }
                }
            }
            if !improved {
                break;
            }
        }
        if !converged || !f_inf.is_finite() || f_inf > tol_check {
            return Err(HawkesContagionError::ConvergenceFailure(format!(
                "calibration did not converge in {} iterations (||F||_inf={f_inf:.3e}, tol={tol_check:.3e}, cost={cost:.3e})",
                cfg.max_iterations
            )));
        }

        let (h_inv, cond_num) = svd_invert_guarded(&h_opt, cfg.svd_rcond)?;

        // Exact optimality residual F(phi_t; q_t) in <T: Real> (square: r; overdetermined: J_phi^T r via Jet1<T>).
        let tpl_j1 = initial_guess.map(Jet1::constant);
        let q_j1: Vec<_> = quotes.iter().map(|q| q.map(Jet1::constant)).collect();
        let d_j1 = discount.map(Jet1::constant);

        let eval_opt_f = |phi_t: &[T]| -> HResult<Vec<T>> {
            if is_square {
                Ok(evaluate_calibration_quotes(
                    initial_guess,
                    phi_t,
                    quotes,
                    &shared_dates,
                    &quote_indices,
                    max_kd,
                    discount,
                    cfg,
                )?
                .1)
            } else {
                let mut f_out = Vec::with_capacity(p_dim);
                for k in 0..p_dim {
                    let phi_j1: Vec<Jet1<T>> = phi_t
                        .iter()
                        .enumerate()
                        .map(|(j, &v)| {
                            if j == k {
                                Jet1::variable(v)
                            } else {
                                Jet1::constant(v)
                            }
                        })
                        .collect();
                    let (_, rj) = evaluate_calibration_quotes(
                        &tpl_j1,
                        &phi_j1,
                        &q_j1,
                        &shared_dates,
                        &quote_indices,
                        max_kd,
                        &d_j1,
                        cfg,
                    )?;
                    f_out.push(rj.iter().fold(T::zero(), |acc, r| acc + r.dv * r.v));
                }
                Ok(f_out)
            }
        };

        // Center the residual to retain the converged primal. Each fixed
        // inverse-Jacobian step recovers one derivative order.
        let mut phi_lifted: Vec<T> = phi.iter().copied().map(T::from_f64).collect();
        for _ in 0..T::derivative_order() {
            let residual = eval_opt_f(&phi_lifted)?;
            for (i, p) in phi_lifted.iter_mut().enumerate() {
                let step = (0..p_dim).fold(T::zero(), |acc, j| {
                    acc + (residual[j] - residual[j].val()) * h_inv[(i, j)]
                });
                *p -= step;
            }
        }
        if phi_lifted.iter().any(|x| !x.all_lanes_finite()) {
            return Err(HawkesContagionError::NonFiniteResult(
                "non-finite lifted calibration params".into(),
            ));
        }

        let (model_values, residuals) = evaluate_calibration_quotes(
            initial_guess,
            &phi_lifted,
            quotes,
            &shared_dates,
            &quote_indices,
            max_kd,
            discount,
            cfg,
        )?;
        let rmse = (residuals.iter().copied().fold(T::zero(), |a, r| a + r * r)
            / residuals.len() as f64)
            .sqrt();
        let max_abs_error = residuals
            .iter()
            .copied()
            .fold(T::zero(), |a, r| a.max_val(r.abs()));

        Ok(HawkesCalibrationReport {
            calibrated_params: assemble_params_from_phi(
                initial_guess,
                &phi_lifted,
                cfg.calibrate_ext_arrival_rate,
            ),
            model_values,
            residuals,
            rmse,
            max_abs_error,
            iterations,
            jacobian_condition_number: cond_num,
        })
    })
}
