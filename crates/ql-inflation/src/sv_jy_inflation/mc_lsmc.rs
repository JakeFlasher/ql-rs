//! Positivity-Preserving 6-State Smooth-QE Monte Carlo, Bond Martingale Conservation,
//! Compounded & Periodic LPI Pension Swaps, and 2-Pass Out-of-Sample LSMC for SV-JY.

use super::adi_and_mc::{
    SvJyBermudanYyiisSwaption, SvJyBermudanZciisSwaption, SvJyCallableFlooredLinker,
    SvJyLinkerExerciseEvent, SvJyLinkerStrikeType, precompute_yyiis_convexity, yyiis_swap_value_at,
};
use super::calibration::project_cpi_svjy;
use super::{
    SvJyInflationError, SvJyModel, SvJyResult, SvJyRiccatiConfig, ensure, g_factor, pos_finite,
};
use crate::{
    DatedLpiSwap, DatedLpiSwapKind, DatedLpiSwapMcValue, DatedLpiSwapValue, InflationSwapSide,
    Jy3fMarket, MonthlyCpiHistory,
};
use nalgebra::{DMatrix, DVector};
use ql_ad::{Real, TapeScope};
use ql_curves::{CashflowDiscount, YieldTermStructure};
use ql_math::ou_moments::decay_ratio;
use ql_math::{PhiloxRng, brent_solve};
use ql_time::Date;

const MAX_MC_PATHS: usize = 2_000_000;

// ============================================================================
// 4. Positivity-Preserving 6-State Smooth-QE Monte Carlo Engine
// ============================================================================

/// Configuration for the positivity-preserving 6-state Smooth-QE Monte Carlo engine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SvJyMcConfig {
    pub num_paths: usize,
    pub steps_per_year: usize,
    pub seed: u64,
    pub antithetic: bool,
}

impl Default for SvJyMcConfig {
    fn default() -> Self {
        Self {
            num_paths: 16_384,
            steps_per_year: 24,
            seed: 0x5356_4A59_2026_0501,
            antithetic: true,
        }
    }
}

impl SvJyMcConfig {
    fn validate(&self) -> SvJyResult<()> {
        ensure(
            self.num_paths > 0
                && self.num_paths <= MAX_MC_PATHS
                && self.steps_per_year >= 1
                && self.steps_per_year <= 512,
            SvJyInflationError::InvalidGridConfig("invalid MC path count or steps_per_year"),
        )
    }
}

/// 6-state Markovian SV-JY state $(x_n, y_n, x_r, y_r, y_I, V)$ plus log-bank-account $\mathcal{B}$.
#[derive(Clone, Copy, Debug)]
struct SvJyMcState<T: Real> {
    x_n: T,
    y_n: T,
    x_r: T,
    y_r: T,
    y_i: T,
    v: T,
    log_bank: T,
}

impl<T: Real> SvJyMcState<T> {
    fn initial(v0: T) -> Self {
        Self {
            x_n: T::zero(),
            y_n: T::zero(),
            x_r: T::zero(),
            y_r: T::zero(),
            y_i: T::zero(),
            v: v0,
            log_bank: T::zero(),
        }
    }
}

/// Advance one positivity-preserving 6-state Smooth-QE step over `[t_a, t_b]` under $\mathbb{Q}_n$.
fn advance_qe_6state<T: Real>(
    model: &SvJyModel<T>,
    chol_3_given_v: &[[T; 3]; 3],
    t_a: f64,
    t_b: f64,
    st: &mut SvJyMcState<T>,
    z4: [f64; 4],
) {
    let dt = t_b - t_a;
    if dt <= 0.0 {
        return;
    }
    let p = model.params();
    let t_mid = 0.5 * (t_a + t_b);
    let sn = p.sigma_n.at(t_mid);
    let sr = p.sigma_r.at(t_mid);
    let si = p.sigma_i.at(t_mid);

    // 1. Positivity-preserving Andersen (2008) QE transition for V_t -> V_{t+dt},
    //    retaining QE branch parameters for the exact Andersen martingale correction.
    #[derive(Clone, Copy)]
    enum QeBranch<U: Real> {
        Det,
        Quad { a: U, b2: U },
        Exp { p_zero: U, beta: U },
    }
    let v_old = st.v;
    let ev = (-p.kappa_v * dt).exp();
    let phi1_v = decay_ratio(p.kappa_v * dt) * dt;
    let kv_th = p.kappa_v * p.theta_v;
    let m = v_old * ev + kv_th * phi1_v;
    let s2 = (p.xi_v * p.xi_v) * phi1_v * (v_old * ev + kv_th * phi1_v * 0.5);
    let z_v = z4[0];

    let (v_new, qe_branch) = if p.xi_v.val() <= 1e-12
        || s2.val() <= 1e-30 * m.val().max(1e-12).powi(2)
    {
        (m.max_val(T::zero()), QeBranch::Det)
    } else {
        let psi = s2 / (m * m);
        if psi.val() <= 1.5 {
            let two_over_psi = T::from_f64(2.0) / psi;
            let b2 = two_over_psi - T::one() + (two_over_psi * (two_over_psi - T::one())).sqrt();
            let b = b2.max_val(T::zero()).sqrt();
            let a = m / (T::one() + b2);
            let shifted = b + z_v;
            (a * shifted * shifted, QeBranch::Quad { a, b2 })
        } else {
            let p_zero = (psi - T::one()) / (psi + T::one());
            let beta = (T::one() - p_zero) / m;
            let u_v = ql_math::norm_cdf(z_v).clamp(1e-15, 1.0 - 1e-15);
            let vn = if u_v <= p_zero.val() {
                T::zero()
            } else {
                ((T::one() - p_zero) / (1.0 - u_v)).ln() / beta
            };
            (vn, QeBranch::Exp { p_zero, beta })
        }
    };

    // 2. Realized correlated Brownian integrals (zero-mean, exact-variance conditioned on V).
    let v_bar = (v_old + v_new) * 0.5;
    let iv = (v_bar * dt).max_val(T::zero());
    let sqrt_iv = if iv.val() > 0.0 { iv.sqrt() } else { T::zero() };
    let e_iv = ((v_old + m) * (0.5 * dt)).max_val(T::zero());
    let has_qe_scale = s2.val() > 1e-26 && e_iv.val() > 0.0;
    let gamma_v = if has_qe_scale {
        (e_iv / s2).sqrt()
    } else {
        T::zero()
    };
    let dm_v = if has_qe_scale {
        (v_new - m) * gamma_v
    } else {
        sqrt_iv * z_v
    };

    let (z1, z2, z3) = (T::from_f64(z4[1]), T::from_f64(z4[2]), T::from_f64(z4[3]));
    let orth_n = chol_3_given_v[0][0] * z1;
    let orth_r = chol_3_given_v[1][0] * z1 + chol_3_given_v[1][1] * z2;
    let orth_i = chol_3_given_v[2][0] * z1 + chol_3_given_v[2][1] * z2 + chol_3_given_v[2][2] * z3;
    let dm_n = p.corr.rho_nv * dm_v + sqrt_iv * orth_n;
    let dm_r = p.corr.rho_rv * dm_v + sqrt_iv * orth_r;

    // 3. Exact exponential-integrator updates for (y_n, y_r, x_n, x_r, log_bank, y_I).
    let yn_old = st.y_n;
    let yr_old = st.y_r;
    let yn_new = yn_old * (-p.kappa_n * (2.0 * dt)).exp()
        + (sn * sn) * v_bar * (decay_ratio(p.kappa_n * (2.0 * dt)) * dt);
    let yr_new = yr_old * (-p.kappa_r * (2.0 * dt)).exp()
        + (sr * sr) * v_bar * (decay_ratio(p.kappa_r * (2.0 * dt)) * dt);
    let yn_bar = (yn_old + yn_new) * 0.5;
    let yr_bar = (yr_old + yr_new) * 0.5;

    let gn_dt = g_factor(p.kappa_n, dt);
    let gr_dt = g_factor(p.kappa_r, dt);
    let alpha_n = decay_ratio(p.kappa_n * (2.0 * dt)).sqrt();
    let alpha_r = decay_ratio(p.kappa_r * (2.0 * dt)).sqrt();

    let xn_old = st.x_n;
    let xr_old = st.x_r;
    let xn_new = xn_old * (-p.kappa_n * dt).exp() + yn_bar * gn_dt + sn * alpha_n * dm_n;
    let xr_new = xr_old * (-p.kappa_r * dt).exp()
        + (yr_bar - p.corr.rho_ri * sr * si * v_bar) * gr_dt
        + sr * alpha_r * dm_r;

    let int_xn = (xn_old + xn_new) * (0.5 * dt);
    let int_xr = (xr_old + xr_new) * (0.5 * dt);

    // Exact Andersen (2008) martingale-preserving log-CPI step (zero discrete-time drift bias).
    let a_mgf = si * p.corr.rho_iv * gamma_v;
    let ln_mgf =
        if has_qe_scale && (a_mgf.val().abs() > 0.0 || a_mgf.has_nonzero_derivative_lanes()) {
            match qe_branch {
                QeBranch::Det => None,
                QeBranch::Quad { a, b2 } => {
                    let den = T::one() - a * a_mgf * 2.0;
                    (den.val() > 0.05).then(|| (a * b2 * a_mgf) / den - den.ln() * 0.5)
                }
                QeBranch::Exp { p_zero, beta } => {
                    let den = beta - a_mgf;
                    (den.val() > 0.05 * beta.val())
                        .then(|| (p_zero + (T::one() - p_zero) * beta / den).ln())
                }
            }
        } else {
            None
        };
    let yi_new = match ln_mgf {
        Some(lm) => {
            let one_minus_rho2 = T::one() - p.corr.rho_iv * p.corr.rho_iv;
            st.y_i + int_xn - int_xr + (a_mgf * v_new - lm) - (si * si) * one_minus_rho2 * iv * 0.5
                + si * sqrt_iv * orth_i
        }
        None => {
            let dm_i = p.corr.rho_iv * dm_v + sqrt_iv * orth_i;
            st.y_i + int_xn - int_xr - (si * si) * iv * 0.5 + si * dm_i
        }
    };

    st.x_n = xn_new;
    st.y_n = yn_new;
    st.x_r = xr_new;
    st.y_r = yr_new;
    st.y_i = yi_new;
    st.v = v_new;
    st.log_bank += int_xn;
}

fn build_mc_timeline(
    t_max: f64,
    event_times: &[f64],
    breakpoints: &[f64],
    steps_per_year: usize,
) -> Vec<f64> {
    let mut anchors = vec![0.0, t_max];
    for &t in event_times {
        if t > 1e-12 && t < t_max - 1e-12 {
            anchors.push(t);
        }
    }
    for &bp in breakpoints {
        if bp > 1e-12 && bp < t_max - 1e-12 {
            anchors.push(bp);
        }
    }
    anchors.sort_by(f64::total_cmp);
    anchors.dedup_by(|a, b| (*a - *b).abs() <= 1e-11);

    let mut times = vec![0.0];
    for seg in anchors.windows(2) {
        let (ta, tb) = (seg[0], seg[1]);
        let dt = tb - ta;
        if dt <= 1e-12 {
            continue;
        }
        let n_sub = ((dt * steps_per_year as f64).ceil() as usize).max(1);
        for k in 1..=n_sub {
            times.push(ta + dt * (k as f64) / (n_sub as f64));
        }
    }
    times
}

#[inline]
fn locate_time_index(times: &[f64], target: f64) -> usize {
    times
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| (*a - target).abs().total_cmp(&(*b - target).abs()))
        .map_or(0, |(i, _)| i)
}

/// Result of MC discounted nominal & real bond conservation check under $\mathbb{Q}_n$.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SvJyBondConservationReport<T: Real = f64> {
    pub mc_discounted_nominal_bond: T,
    pub exact_nominal_bond: T,
    pub nominal_std_error: f64,
    pub mc_discounted_real_bond_cpi: T,
    pub exact_real_bond_cpi: T,
    pub real_std_error: f64,
    pub effective_paths: usize,
}

/// Verify MC martingale conservation of both $B_n(t)^{-1} P_n(t, T)$ and
/// $B_n(t)^{-1} I(t) P_r(t, T)$ under the 6-state Smooth-QE scheme.
#[allow(clippy::too_many_arguments)]
pub fn verify_mc_bond_conservation<T: Real>(
    model: &SvJyModel<T>,
    t_obs: f64,
    t_bond: f64,
    p0_obs: T,
    p0_bond: T,
    i0: T,
    i_fwd_obs: T,
    i_fwd_bond: T,
    cfg: SvJyMcConfig,
) -> SvJyResult<SvJyBondConservationReport<T>> {
    TapeScope::rollback_on_err(|| {
        cfg.validate()?;
        ensure(
            t_obs.is_finite()
                && t_bond.is_finite()
                && t_obs > 0.0
                && t_bond >= t_obs
                && pos_finite(p0_obs)
                && pos_finite(p0_bond)
                && pos_finite(i0)
                && pos_finite(i_fwd_obs)
                && pos_finite(i_fwd_bond),
            SvJyInflationError::InvalidParameters("invalid bond conservation check inputs"),
        )?;
        let pr0_obs = model.real_discount_factor(p0_obs, i_fwd_obs, i0);
        let pr0_bond = model.real_discount_factor(p0_bond, i_fwd_bond, i0);
        let times = build_mc_timeline(t_obs, &[], model.merged_breakpoints(), cfg.steps_per_year);
        let n_steps = times.len() - 1;
        let chol = model.params().corr.conditional_cholesky_3x3();
        let rng = PhiloxRng::new(cfg.seed);
        let n_samples = if cfg.antithetic {
            cfg.num_paths.div_ceil(2)
        } else {
            cfg.num_paths
        };
        let effective_paths = if cfg.antithetic {
            n_samples * 2
        } else {
            n_samples
        };

        let mut sum_nom = T::zero();
        let mut sum_real = T::zero();
        let (mut m_nom, mut m2_nom) = (0.0_f64, 0.0_f64);
        let (mut m_real, mut m2_real) = (0.0_f64, 0.0_f64);
        let mut z_buf = vec![[0.0_f64; 4]; n_steps];

        let eval_path = |sign: f64, z_buf: &[[f64; 4]]| -> SvJyResult<(T, T)> {
            let mut st = SvJyMcState::initial(model.params().v0);
            for s in 0..n_steps {
                let z = [
                    sign * z_buf[s][0],
                    sign * z_buf[s][1],
                    sign * z_buf[s][2],
                    sign * z_buf[s][3],
                ];
                advance_qe_6state(model, &chol, times[s], times[s + 1], &mut st, z);
            }
            let disc_inv = p0_obs * (-st.log_bank).exp();
            let pn = model.nominal_bond_price(t_obs, t_bond, p0_obs, p0_bond, st.x_n, st.y_n)?;
            let pr = model.real_bond_price(t_obs, t_bond, pr0_obs, pr0_bond, st.x_r, st.y_r)?;
            let cpi = model.cpi_level(i_fwd_obs, st.y_i);
            Ok((disc_inv * pn, disc_inv * cpi * pr))
        };

        for idx_p in 0..n_samples {
            for (s, slot) in z_buf.iter_mut().enumerate() {
                *slot = rng.normal4(idx_p as u64, s as u32);
            }
            let (np, rp) = eval_path(1.0, &z_buf)?;
            let (nom_v, real_v) = if cfg.antithetic {
                let (nn, rn) = eval_path(-1.0, &z_buf)?;
                ((np + nn) * 0.5, (rp + rn) * 0.5)
            } else {
                (np, rp)
            };
            sum_nom += nom_v;
            sum_real += real_v;
            let k = (idx_p + 1) as f64;
            let dn = nom_v.val() - m_nom;
            m_nom += dn / k;
            m2_nom += dn * (nom_v.val() - m_nom);
            let dr = real_v.val() - m_real;
            m_real += dr / k;
            m2_real += dr * (real_v.val() - m_real);
        }
        let inv_n = 1.0 / (n_samples as f64);
        let nominal_std_error = if n_samples > 1 {
            ((m2_nom / ((n_samples - 1) as f64)).max(0.0) * inv_n).sqrt()
        } else {
            0.0
        };
        let real_std_error = if n_samples > 1 {
            ((m2_real / ((n_samples - 1) as f64)).max(0.0) * inv_n).sqrt()
        } else {
            0.0
        };
        Ok(SvJyBondConservationReport {
            mc_discounted_nominal_bond: sum_nom * inv_n,
            exact_nominal_bond: p0_bond,
            nominal_std_error,
            mc_discounted_real_bond_cpi: sum_real * inv_n,
            exact_real_bond_cpi: i0 * pr0_bond,
            real_std_error,
            effective_paths,
        })
    })
}

/// Scalar Monte Carlo estimate with honest standard error.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SvJyMcEstimate<T: Real = f64> {
    pub npv: T,
    pub std_error: f64,
    pub effective_paths: usize,
}

/// 6-state Smooth-QE MC cross-pricer for European ZC CPI caps/floors (`t1 = 0`), YoY optionlets
/// (`0 < t1 < t2`), and European ZCIIS swaptions (`t_expiry <= t_maturity`).
#[allow(clippy::too_many_arguments)]
pub fn price_european_ratio_option_mc<T: Real>(
    model: &SvJyModel<T>,
    notional: T,
    t1: f64,
    t2: f64,
    t_pay: f64,
    p0_pay: T,
    raw_forward_ratio: T,
    strike_ratio: T,
    is_call: bool,
    cfg: SvJyMcConfig,
) -> SvJyResult<SvJyMcEstimate<T>> {
    TapeScope::rollback_on_err(|| {
        cfg.validate()?;
        ensure(
            pos_finite(notional)
                && pos_finite(p0_pay)
                && pos_finite(raw_forward_ratio)
                && strike_ratio.all_lanes_finite()
                && t1.is_finite()
                && t2.is_finite()
                && t_pay.is_finite()
                && t1 >= 0.0
                && t2 >= t1
                && t_pay + 1e-12 >= t2,
            SvJyInflationError::InvalidParameters("invalid MC European option inputs"),
        )?;
        let t_pay_eff = t_pay.max(t2);
        let events = if t1 > 0.0 { vec![t1, t2] } else { vec![t2] };
        let times = build_mc_timeline(
            t_pay_eff,
            &events,
            model.merged_breakpoints(),
            cfg.steps_per_year,
        );
        let n_steps = times.len() - 1;
        let idx1 = if t1 > 0.0 {
            Some(locate_time_index(&times, t1))
        } else {
            None
        };
        let idx2 = locate_time_index(&times, t2);
        let chol = model.params().corr.conditional_cholesky_3x3();
        let rng = PhiloxRng::new(cfg.seed);
        let n_samples = if cfg.antithetic {
            cfg.num_paths.div_ceil(2)
        } else {
            cfg.num_paths
        };
        let effective_paths = if cfg.antithetic {
            n_samples * 2
        } else {
            n_samples
        };

        let mut sum = T::zero();
        let (mut w_mean, mut w_m2) = (0.0_f64, 0.0_f64);
        let mut z_buf = vec![[0.0_f64; 4]; n_steps];

        let run = |sign: f64, z_buf: &[[f64; 4]]| -> T {
            let mut st = SvJyMcState::initial(model.params().v0);
            let mut yi1 = T::zero();
            let mut yi2 = T::zero();
            for s in 0..n_steps {
                let z = [
                    sign * z_buf[s][0],
                    sign * z_buf[s][1],
                    sign * z_buf[s][2],
                    sign * z_buf[s][3],
                ];
                advance_qe_6state(model, &chol, times[s], times[s + 1], &mut st, z);
                if idx1 == Some(s + 1) {
                    yi1 = st.y_i;
                }
                if s + 1 == idx2 {
                    yi2 = st.y_i;
                }
            }
            let ratio = raw_forward_ratio * (yi2 - yi1).exp();
            let payoff = if is_call {
                (ratio - strike_ratio).max_val(T::zero())
            } else {
                (strike_ratio - ratio).max_val(T::zero())
            };
            notional * p0_pay * (-st.log_bank).exp() * payoff
        };

        for idx_p in 0..n_samples {
            for (s, slot) in z_buf.iter_mut().enumerate() {
                *slot = rng.normal4(idx_p as u64, s as u32);
            }
            let p_pos = run(1.0, &z_buf);
            let sample = if cfg.antithetic {
                (p_pos + run(-1.0, &z_buf)) * 0.5
            } else {
                p_pos
            };
            sum += sample;
            let k = (idx_p + 1) as f64;
            let d = sample.val() - w_mean;
            w_mean += d / k;
            w_m2 += d * (sample.val() - w_mean);
        }
        let inv_n = 1.0 / (n_samples as f64);
        let std_error = if n_samples > 1 {
            ((w_m2 / ((n_samples - 1) as f64)).max(0.0) * inv_n).sqrt()
        } else {
            0.0
        };
        Ok(SvJyMcEstimate {
            npv: sum * inv_n,
            std_error,
            effective_paths,
        })
    })
}

// ============================================================================
// 5. Compounded & Periodic LPI Pension Swaps under 6-State Smooth-QE MC
// ============================================================================

/// Payout structure for a continuous-time [`SvJyLpiSwapSpec`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SvJyLpiSwapKind {
    /// Terminal payment $N (L_m - (1 + K)^{T_m})$ at $T_m$.
    ZeroCoupon,
    /// Periodic payments $N \tau_k (L_k - (1 + K)^{T_k})$ at each $T_k$.
    PeriodicCompounded,
}

/// Continuous-time Compounded / Periodic LPI Pension Swap specification.
///
/// $L_0 = 1$, $L_k = L_{k-1}\operatorname{clamp}(I(T_k)/I(T_{k-1}), 1 + f, 1 + c)$,
/// where `floor_rate = None` ($-\infty$) and `cap_rate = None` ($+\infty$) recover the
/// exact uncollared ZCIIS / cumulative CPI limit!
#[derive(Clone, Debug, PartialEq)]
pub struct SvJyLpiSwapSpec<T: Real = f64> {
    pub notional: T,
    pub fixed_rate: T,
    pub kind: SvJyLpiSwapKind,
    pub pay_fixed: bool,
    /// Period end times $0 < T_1 < \dots < T_m$ (start $T_0 = 0$).
    pub period_times: Vec<f64>,
    /// Nominal discount factors $P_n(0, T_k)$ for $k = 1 \dots m$.
    pub nominal_discounts: Vec<T>,
    /// Forward CPI ratios $I_{\mathrm{fwd}}(0, T_k) / I_0$ for $k = 1 \dots m$.
    pub forward_cpi_ratios: Vec<T>,
    /// Annualized collar floor $f > -1$ (`None` => unfloored, $-\infty$).
    pub floor_rate: Option<T>,
    /// Annualized collar cap $c \ge f$ (`None` => uncapped, $+\infty$).
    pub cap_rate: Option<T>,
}

/// Valuation result for a continuous-time LPI pension swap under 6-state Smooth-QE MC.
#[derive(Clone, Debug, PartialEq)]
pub struct SvJyLpiSwapMcValue<T: Real = f64> {
    pub npv: T,
    pub lpi_leg_npv: T,
    pub fixed_leg_npv: T,
    pub fair_fixed_rate: Option<T>,
    pub expected_lpi_indices: Vec<T>,
    pub npv_std_error: f64,
    pub effective_paths: usize,
}

/// Price a continuous-time Compounded or Periodic LPI Pension Swap under live SV-JY forward
/// skew and volatility clustering via positivity-preserving 6-state Smooth-QE MC.
pub fn price_lpi_swap_mc<T: Real>(
    model: &SvJyModel<T>,
    spec: &SvJyLpiSwapSpec<T>,
    cfg: SvJyMcConfig,
) -> SvJyResult<SvJyLpiSwapMcValue<T>> {
    TapeScope::rollback_on_err(|| {
        cfg.validate()?;
        let m = spec.period_times.len();
        ensure(
            m >= 1
                && spec.nominal_discounts.len() == m
                && spec.forward_cpi_ratios.len() == m
                && pos_finite(spec.notional)
                && spec.fixed_rate.all_lanes_finite()
                && spec.fixed_rate.val() > -1.0,
            SvJyInflationError::InvalidParameters("invalid LPI swap terms"),
        )?;
        for k in 0..m {
            ensure(
                spec.period_times[k].is_finite()
                    && spec.period_times[k] > 0.0
                    && (k == 0 || spec.period_times[k] > spec.period_times[k - 1] + 1e-12)
                    && pos_finite(spec.nominal_discounts[k])
                    && pos_finite(spec.forward_cpi_ratios[k]),
                SvJyInflationError::InvalidDates,
            )?;
        }
        let kf = match spec.floor_rate {
            Some(f) => {
                ensure(
                    f.all_lanes_finite() && f.val() > -1.0,
                    SvJyInflationError::InvalidParameters("LPI floor_rate must be finite > -1"),
                )?;
                Some(T::one() + f)
            }
            None => None,
        };
        let kc = match spec.cap_rate {
            Some(c) => {
                ensure(
                    c.all_lanes_finite() && c.val() > -1.0,
                    SvJyInflationError::InvalidParameters("LPI cap_rate must be finite > -1"),
                )?;
                if let Some(f) = spec.floor_rate {
                    ensure(
                        c.val() >= f.val(),
                        SvJyInflationError::InvalidParameters("LPI cap_rate must be >= floor_rate"),
                    )?;
                }
                Some(T::one() + c)
            }
            None => None,
        };

        let t_max = spec.period_times[m - 1];
        let times = build_mc_timeline(
            t_max,
            &spec.period_times,
            model.merged_breakpoints(),
            cfg.steps_per_year,
        );
        let n_steps = times.len() - 1;
        let obs_step_idx: Vec<usize> = spec
            .period_times
            .iter()
            .map(|&t| locate_time_index(&times, t))
            .collect();
        let taus: Vec<f64> = (0..m)
            .map(|k| {
                if k == 0 {
                    spec.period_times[0]
                } else {
                    spec.period_times[k] - spec.period_times[k - 1]
                }
            })
            .collect();

        let chol = model.params().corr.conditional_cholesky_3x3();
        let rng = PhiloxRng::new(cfg.seed);
        let n_samples = if cfg.antithetic {
            cfg.num_paths.div_ceil(2)
        } else {
            cfg.num_paths
        };
        let effective_paths = if cfg.antithetic {
            n_samples * 2
        } else {
            n_samples
        };
        let sign = if spec.pay_fixed { T::one() } else { -T::one() };

        let mut sum_gpv = T::zero();
        let mut sum_lpi = vec![T::zero(); m];
        let (mut w_mean, mut w_m2) = (0.0_f64, 0.0_f64);
        let mut z_buf = vec![[0.0_f64; 4]; n_steps];
        let mut lpi_p = vec![T::zero(); m];
        let mut lpi_n = vec![T::zero(); m];

        let run_path = |z_sign: f64, z_buf: &[[f64; 4]], out_lpi: &mut [T]| -> T {
            let mut st = SvJyMcState::initial(model.params().v0);
            let mut prev_cpi = T::one();
            let mut l_cur = T::one();
            let mut gpv = T::zero();
            let mut cur_p = 0usize;
            for s in 0..n_steps {
                let z = [
                    z_sign * z_buf[s][0],
                    z_sign * z_buf[s][1],
                    z_sign * z_buf[s][2],
                    z_sign * z_buf[s][3],
                ];
                advance_qe_6state(model, &chol, times[s], times[s + 1], &mut st, z);
                while cur_p < m && obs_step_idx[cur_p] == s + 1 {
                    let cpi_k = spec.forward_cpi_ratios[cur_p] * st.y_i.exp();
                    let mut ratio = cpi_k / prev_cpi;
                    if let Some(f) = kf {
                        ratio = ratio.max_val(f);
                    }
                    if let Some(c) = kc {
                        ratio = ratio.min_val(c);
                    }
                    l_cur *= ratio;
                    prev_cpi = cpi_k;
                    let df_path = spec.nominal_discounts[cur_p] * (-st.log_bank).exp();
                    // Exact control variate on the nominal zero-coupon bond (E[e^{-log_bank}] = 1).
                    let cv = kf.map_or(T::one(), |f| f.powf((cur_p + 1) as f64));
                    let disc_lpi = df_path * (l_cur - cv) + spec.nominal_discounts[cur_p] * cv;
                    out_lpi[cur_p] = disc_lpi / spec.nominal_discounts[cur_p];
                    match spec.kind {
                        SvJyLpiSwapKind::ZeroCoupon => {
                            if cur_p + 1 == m {
                                gpv = disc_lpi - spec.nominal_discounts[cur_p];
                            }
                        }
                        SvJyLpiSwapKind::PeriodicCompounded => {
                            gpv += (disc_lpi - spec.nominal_discounts[cur_p]) * taus[cur_p];
                        }
                    }
                    cur_p += 1;
                }
            }
            gpv
        };

        for idx_p in 0..n_samples {
            for (s, slot) in z_buf.iter_mut().enumerate() {
                *slot = rng.normal4(idx_p as u64, s as u32);
            }
            let gp = run_path(1.0, &z_buf, &mut lpi_p);
            let g = if cfg.antithetic {
                let gn = run_path(-1.0, &z_buf, &mut lpi_n);
                for k in 0..m {
                    sum_lpi[k] += (lpi_p[k] + lpi_n[k]) * 0.5;
                }
                (gp + gn) * 0.5
            } else {
                for k in 0..m {
                    sum_lpi[k] += lpi_p[k];
                }
                gp
            };
            sum_gpv += g;
            let pv_v = g.val() * sign.val() * spec.notional.val();
            let k = (idx_p + 1) as f64;
            let d = pv_v - w_mean;
            w_mean += d / k;
            w_m2 += d * (pv_v - w_mean);
        }

        let inv_n = 1.0 / (n_samples as f64);
        let lpi_growth_pv = sum_gpv * inv_n;
        let expected_lpi_indices: Vec<T> = sum_lpi.into_iter().map(|s| s * inv_n).collect();
        let lpi_leg_npv = lpi_growth_pv * (sign * spec.notional);

        let (fixed_leg_npv, fair_fixed_rate) = match spec.kind {
            SvJyLpiSwapKind::ZeroCoupon => {
                let df_m = spec.nominal_discounts[m - 1];
                let fixed_g = (spec.fixed_rate.ln_1p() * t_max).exp_m1();
                let f_npv = df_m * fixed_g * (-sign * spec.notional);
                let growth = lpi_growth_pv / df_m;
                let fair = (growth.val() > -1.0 + 1e-14).then(|| (growth.ln_1p() / t_max).exp_m1());
                (f_npv, fair)
            }
            SvJyLpiSwapKind::PeriodicCompounded => {
                let mut fg = T::zero();
                let mut weights = Vec::with_capacity(m);
                for k in 0..m {
                    let w = spec.nominal_discounts[k] * taus[k];
                    fg += w * (spec.fixed_rate.ln_1p() * spec.period_times[k]).exp_m1();
                    weights.push(w);
                }
                let f_npv = fg * (-sign * spec.notional);
                let fair = solve_periodic_fair_rate(&weights, &spec.period_times, lpi_growth_pv)?;
                (f_npv, fair)
            }
        };

        let npv_std_error = if n_samples > 1 {
            ((w_m2 / ((n_samples - 1) as f64)).max(0.0) * inv_n).sqrt()
        } else {
            0.0
        };
        Ok(SvJyLpiSwapMcValue {
            npv: lpi_leg_npv + fixed_leg_npv,
            lpi_leg_npv,
            fixed_leg_npv,
            fair_fixed_rate,
            expected_lpi_indices,
            npv_std_error,
            effective_paths,
        })
    })
}

fn solve_periodic_fair_rate<T: Real>(
    weights: &[T],
    cum_years: &[f64],
    target: T,
) -> SvJyResult<Option<T>> {
    let w_sum: f64 = weights.iter().map(|w| w.val()).sum();
    if weights.is_empty() || w_sum <= 0.0 || target.val() <= -w_sum + 1e-14 * (1.0 + w_sum) {
        return Ok(None);
    }
    let eval_f = |k: f64| {
        let l = k.ln_1p();
        weights
            .iter()
            .zip(cum_years)
            .map(|(w, &t)| w.val() * (l * t).exp_m1())
            .sum::<f64>()
            - target.val()
    };
    let (mut lo, mut hi) = (-0.999_999_f64, 0.15_f64);
    while eval_f(lo) > 0.0 && lo > -1.0 + 1e-14 {
        lo = 0.5 * (lo - 1.0);
    }
    while eval_f(hi) < 0.0 && hi < 50.0 {
        hi *= 2.0;
    }
    if eval_f(lo) > 0.0 || eval_f(hi) < 0.0 {
        return Ok(None);
    }
    let mut k = T::from_f64(
        brent_solve(eval_f, lo, hi, 1e-14, 200)
            .map_err(|_| SvJyInflationError::NumericalFailure("periodic LPI fair rate solve"))?,
    );
    for _ in 0..(if T::needs_second_order() { 3 } else { 2 }) {
        let (ln1p, opk) = (k.ln_1p(), T::one() + k);
        let (mut f, mut df) = (-target, T::zero());
        for (&w, &t) in weights.iter().zip(cum_years) {
            let g = (ln1p * t).exp_m1();
            f += w * g;
            df += w * ((g + T::one()) * t / opk);
        }
        if df.val().abs() <= 1e-18 {
            break;
        }
        k -= f / df;
    }
    Ok(Some(k))
}

/// Dated bridge: price [`DatedLpiSwap`] under [`SvJyModel`] using 6-state Smooth-QE MC
/// (directly comparable against [`crate::AnalyticJy3fEngine::price_lpi_swap_mc`] in the Gaussian limit).
pub fn price_dated_lpi_swap_mc<T: Real, D: YieldTermStructure<T> + ?Sized>(
    model: &SvJyModel<T>,
    swap: &DatedLpiSwap<T>,
    history: &MonthlyCpiHistory,
    market: &Jy3fMarket<'_, T, D>,
    fixed_rate: T,
    cfg: SvJyMcConfig,
) -> SvJyResult<DatedLpiSwapMcValue<T>> {
    TapeScope::rollback_on_err(|| {
        cfg.validate()?;
        ensure(
            market.as_of == model.params().reference_date
                && market.zero_curve.terms().reference_date == market.as_of
                && market
                    .dates
                    .valid(market.as_of, market.discount.reference_date())
                && fixed_rate.all_lanes_finite()
                && fixed_rate.val() > -1.0,
            SvJyInflationError::InvalidDates,
        )?;
        let lag = model.curve_lag_months(market.zero_curve)?;
        let disc = CashflowDiscount::new(
            market.discount,
            market.discount_clock,
            market.dates.npv_date,
        )?;
        let m_len = swap.periods().len();
        let (kf, kc) = (T::one() + swap.floor_rate(), T::one() + swap.cap_rate());

        #[derive(Clone, Copy)]
        enum ObsPart<U> {
            Fixed(U),
            Future(U, usize),
        }
        #[derive(Clone, Copy)]
        struct ObsSpec<U>(ObsPart<U>, Option<(ObsPart<U>, f64)>);

        let cap_date = |p: crate::DatedLpiPeriod| match swap.kind() {
            DatedLpiSwapKind::ZeroCoupon => swap.periods().last().unwrap().lpi_payment,
            DatedLpiSwapKind::PeriodicCompounded => p.lpi_payment,
        };

        let mut raw_times = Vec::new();
        let mut pay_times = Vec::with_capacity(m_len);
        for &p in swap.periods() {
            let tp = model.yf(cap_date(p)).max(0.0);
            pay_times.push(tp);
            if tp > 0.0 {
                raw_times.push(tp);
            }
        }
        let mut temp_months = Vec::with_capacity(m_len + 1);
        let p0 = swap.periods()[0];
        temp_months.push((
            p0.start_observation.first_month(),
            p0.start_observation.second_month(),
            cap_date(p0),
        ));
        for &p in swap.periods() {
            temp_months.push((
                p.end_observation.first_month(),
                p.end_observation.second_month(),
                cap_date(p),
            ));
        }
        let resolve_part =
            |m: Date, pay: Date, times_acc: &mut Vec<f64>| -> SvJyResult<(Option<T>, f64)> {
                if let Some(h) = swap.index().historical_level(m, market.as_of, history)? {
                    return Ok((Some(T::from_f64(h)), 0.0));
                }
                let tm = model.month_sim_time(m, swap.index(), market.as_of, history, lag, pay)?;
                let i0 = project_cpi_svjy(market.zero_curve, market.seasonality, m)?;
                if tm <= 0.0 {
                    Ok((Some(i0), 0.0))
                } else {
                    times_acc.push(tm);
                    Ok((None, tm))
                }
            };
        let mut resolved_raw = Vec::with_capacity(m_len + 1);
        for &(m1, opt_m2, cap_d) in &temp_months {
            let r1 = resolve_part(m1, cap_d, &mut raw_times)?;
            let r2 = match opt_m2 {
                None => None,
                Some((m2, w)) => Some((resolve_part(m2, cap_d, &mut raw_times)?, m2, w)),
            };
            resolved_raw.push((m1, r1, r2));
        }

        let t_max = raw_times.iter().copied().fold(0.0_f64, f64::max);
        let times = if t_max > 0.0 {
            build_mc_timeline(
                t_max,
                &raw_times,
                model.merged_breakpoints(),
                cfg.steps_per_year,
            )
        } else {
            vec![0.0]
        };
        let n_steps = times.len() - 1;
        let pay_idx: Vec<usize> = pay_times
            .iter()
            .map(|&tp| locate_time_index(&times, tp))
            .collect();

        let mut obs_specs = Vec::with_capacity(m_len + 1);
        for (m1, (fix1, tm1), opt2) in resolved_raw {
            let part1 = match fix1 {
                Some(v) => ObsPart::Fixed(v),
                None => ObsPart::Future(
                    project_cpi_svjy(market.zero_curve, market.seasonality, m1)?,
                    locate_time_index(&times, tm1),
                ),
            };
            let part2 = match opt2 {
                None => None,
                Some(((fix2, tm2), m2, w)) => Some((
                    match fix2 {
                        Some(v) => ObsPart::Fixed(v),
                        None => ObsPart::Future(
                            project_cpi_svjy(market.zero_curve, market.seasonality, m2)?,
                            locate_time_index(&times, tm2),
                        ),
                    },
                    w,
                )),
            };
            obs_specs.push(ObsSpec(part1, part2));
        }

        let mut lpi_dfs = Vec::with_capacity(m_len);
        let mut lpi_ent = Vec::with_capacity(m_len);
        for p in swap.periods() {
            let ent = market.dates.entitled(p.lpi_payment);
            lpi_ent.push(ent);
            lpi_dfs.push(if ent {
                disc.at(p.lpi_payment)?
            } else {
                T::zero()
            });
        }

        let chol = model.params().corr.conditional_cholesky_3x3();
        let rng = PhiloxRng::new(cfg.seed);
        let n_samples = if cfg.antithetic {
            cfg.num_paths.div_ceil(2)
        } else {
            cfg.num_paths
        };
        let effective_paths = if cfg.antithetic {
            n_samples * 2
        } else {
            n_samples
        };
        let sign = match swap.side() {
            InflationSwapSide::PayFixed => T::one(),
            InflationSwapSide::PayInflation => -T::one(),
        };

        let mut sum_gpv = T::zero();
        let mut sum_lpi = vec![T::zero(); m_len];
        let (mut w_mean, mut w_m2) = (0.0_f64, 0.0_f64);
        let mut z_buf = vec![[0.0_f64; 4]; n_steps];
        let mut yi_hist = vec![T::zero(); times.len()];
        let mut lb_hist = vec![T::zero(); times.len()];
        let mut lpi_p = vec![T::zero(); m_len];
        let mut lpi_n = vec![T::zero(); m_len];

        let eval_obs = |os: &ObsSpec<T>, y_arr: &[T]| -> T {
            let ep = |part: ObsPart<T>| match part {
                ObsPart::Fixed(v) => v,
                ObsPart::Future(i0, idx) => i0 * y_arr[idx].exp(),
            };
            let a = ep(os.0);
            match os.1 {
                None => a,
                Some((p2, w)) => (ep(p2) - a).mul_add(T::from_f64(w), a),
            }
        };

        let mut run_path = |z_sign: f64, z_buf: &[[f64; 4]], out_lpi: &mut [T]| -> T {
            let mut st = SvJyMcState::initial(model.params().v0);
            yi_hist[0] = T::zero();
            lb_hist[0] = T::zero();
            for s in 0..n_steps {
                let z = [
                    z_sign * z_buf[s][0],
                    z_sign * z_buf[s][1],
                    z_sign * z_buf[s][2],
                    z_sign * z_buf[s][3],
                ];
                advance_qe_6state(model, &chol, times[s], times[s + 1], &mut st, z);
                yi_hist[s + 1] = st.y_i;
                lb_hist[s + 1] = st.log_bank;
            }
            let mut prev = eval_obs(&obs_specs[0], &yi_hist);
            let (mut l_cur, mut c_cur, mut gpv) = (T::one(), T::one(), T::zero());
            for k in 0..m_len {
                let next = eval_obs(&obs_specs[k + 1], &yi_hist);
                let ratio = (next / prev).max_val(kf).min_val(kc);
                l_cur *= ratio;
                c_cur *= kf;
                prev = next;
                let rn_df = (-lb_hist[pay_idx[k]]).exp();
                let l_adj = rn_df * (l_cur - c_cur) + c_cur;
                out_lpi[k] = l_adj;
                match swap.kind() {
                    DatedLpiSwapKind::ZeroCoupon => {
                        if k + 1 == m_len && lpi_ent[k] {
                            gpv = lpi_dfs[k] * (l_adj - T::one());
                        }
                    }
                    DatedLpiSwapKind::PeriodicCompounded => {
                        if lpi_ent[k] {
                            gpv += lpi_dfs[k]
                                * swap.periods()[k].accrual_fraction
                                * (l_adj - T::one());
                        }
                    }
                }
            }
            gpv
        };

        for idx_p in 0..n_samples {
            for (s, slot) in z_buf.iter_mut().enumerate() {
                *slot = rng.normal4(idx_p as u64, s as u32);
            }
            let gp = run_path(1.0, &z_buf, &mut lpi_p);
            let g = if cfg.antithetic {
                let gn = run_path(-1.0, &z_buf, &mut lpi_n);
                for k in 0..m_len {
                    sum_lpi[k] += (lpi_p[k] + lpi_n[k]) * 0.5;
                }
                (gp + gn) * 0.5
            } else {
                for k in 0..m_len {
                    sum_lpi[k] += lpi_p[k];
                }
                gp
            };
            sum_gpv += g;
            let pv_v = g.val() * sign.val() * swap.notional().val();
            let k = (idx_p + 1) as f64;
            let d = pv_v - w_mean;
            w_mean += d / k;
            w_m2 += d * (pv_v - w_mean);
        }

        let inv_n = 1.0 / (n_samples as f64);
        let lpi_growth_pv = sum_gpv * inv_n;
        let expected_lpi_indices: Vec<T> = sum_lpi.into_iter().map(|s| s * inv_n).collect();
        let lpi_leg_npv = lpi_growth_pv * (sign * swap.notional());

        let (fixed_leg_npv, fair_fixed_rate) = match swap.kind() {
            DatedLpiSwapKind::ZeroCoupon => {
                let last_p = *swap.periods().last().unwrap();
                if market.dates.entitled(last_p.fixed_payment) {
                    let df_f = disc.at(last_p.fixed_payment)?;
                    let f_npv = df_f
                        * (fixed_rate.ln_1p() * swap.total_years()).exp_m1()
                        * (-sign * swap.notional());
                    let growth = lpi_growth_pv / df_f;
                    let fair = (growth.val() > -1.0 + 1e-14)
                        .then(|| (growth.ln_1p() / swap.total_years()).exp_m1());
                    (f_npv, fair)
                } else {
                    (T::zero(), None)
                }
            }
            DatedLpiSwapKind::PeriodicCompounded => {
                let (mut fg, mut fw, mut fy) = (T::zero(), Vec::new(), Vec::new());
                for p in swap.periods() {
                    if market.dates.entitled(p.fixed_payment) {
                        let w = disc.at(p.fixed_payment)? * p.accrual_fraction;
                        fg += w * (fixed_rate.ln_1p() * p.cumulative_years).exp_m1();
                        fw.push(w);
                        fy.push(p.cumulative_years);
                    }
                }
                (
                    fg * (-sign * swap.notional()),
                    solve_periodic_fair_rate(&fw, &fy, lpi_growth_pv)?,
                )
            }
        };

        let npv_std_error = if n_samples > 1 {
            ((w_m2 / ((n_samples - 1) as f64)).max(0.0) * inv_n).sqrt()
        } else {
            0.0
        };
        Ok(DatedLpiSwapMcValue {
            value: DatedLpiSwapValue {
                npv: lpi_leg_npv + fixed_leg_npv,
                fixed_leg_npv,
                lpi_leg_npv,
                fair_fixed_rate,
                expected_lpi_indices,
            },
            npv_std_error,
            effective_paths,
        })
    })
}

// ============================================================================
// 6. 2-Pass Out-of-Sample LSMC Engine (Bermudan ZCIIS, YYIIS & Callable Linkers)
// ============================================================================

/// Configuration for 2-pass out-of-sample Longstaff–Schwartz MC (`Pass 1` training + independent
/// `Pass 2` out-of-sample evaluation with antithetic variates).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SvJyLsmcConfig {
    pub train_paths: usize,
    pub eval_paths: usize,
    pub steps_per_year: usize,
    pub seed: u64,
    pub antithetic: bool,
}

impl Default for SvJyLsmcConfig {
    fn default() -> Self {
        Self {
            train_paths: 8_192,
            eval_paths: 16_384,
            steps_per_year: 24,
            seed: 0x4C53_4D43_5356_4A59,
            antithetic: true,
        }
    }
}

impl SvJyLsmcConfig {
    fn validate(&self) -> SvJyResult<()> {
        ensure(
            self.train_paths >= 64
                && self.train_paths <= MAX_MC_PATHS
                && self.eval_paths >= 64
                && self.eval_paths <= MAX_MC_PATHS
                && self.steps_per_year >= 1
                && self.steps_per_year <= 512,
            SvJyInflationError::InvalidGridConfig("invalid 2-pass LSMC configuration"),
        )
    }
}

/// Fitted standardized polynomial basis regression for a single Bermudan exercise date.
struct LsmcBasisModel {
    means: [f64; 4],
    scales: [f64; 4],
    beta: Vec<f64>,
}

impl LsmcBasisModel {
    /// 12-feature polynomial basis in standardized `(x_n, x_r, y_I, V)` + scaled intrinsic/payoff feature.
    fn features(raw: [f64; 4], extra: f64, means: &[f64; 4], scales: &[f64; 4]) -> [f64; 12] {
        let s0 = (raw[0] - means[0]) / scales[0];
        let s1 = (raw[1] - means[1]) / scales[1];
        let s2 = (raw[2] - means[2]) / scales[2];
        let s3 = (raw[3] - means[3]) / scales[3];
        [
            1.0,
            s0,
            s1,
            s2,
            s3,
            s0 * s0,
            s2 * s2,
            s3 * s3,
            s0 * s2,
            s2 * s3,
            s0 * s3,
            extra,
        ]
    }

    fn fit(raw_states: &[[f64; 4]], extras: &[f64], targets: &[f64], mask: &[bool]) -> Self {
        let mut active = Vec::new();
        for (i, &keep) in mask.iter().enumerate() {
            if keep && targets[i].is_finite() {
                active.push(i);
            }
        }
        if active.len() < 16 {
            active = (0..targets.len())
                .filter(|&i| targets[i].is_finite())
                .collect();
        }
        let n = active.len().max(1);
        let mut means = [0.0; 4];
        for &i in &active {
            for d in 0..4 {
                means[d] += raw_states[i][d];
            }
        }
        for m in &mut means {
            *m /= n as f64;
        }
        let mut scales = [0.0; 4];
        for &i in &active {
            for d in 0..4 {
                let diff = raw_states[i][d] - means[d];
                scales[d] += diff * diff;
            }
        }
        for s in &mut scales {
            let sd = (*s / (n as f64)).sqrt();
            *s = if sd > 1e-12 { sd } else { 1.0 };
        }
        let p = 12usize;
        let mut ata = DMatrix::<f64>::zeros(p, p);
        let mut atb = DVector::<f64>::zeros(p);
        for &i in &active {
            let f = Self::features(raw_states[i], extras[i], &means, &scales);
            let y = targets[i];
            for a in 0..p {
                atb[a] += f[a] * y;
                for b in a..p {
                    ata[(a, b)] += f[a] * f[b];
                }
            }
        }
        for a in 0..p {
            for b in 0..a {
                ata[(a, b)] = ata[(b, a)];
            }
            ata[(a, a)] += 1e-8 * (n as f64);
        }
        let beta = ata
            .svd(true, true)
            .solve(&atb, 1e-10)
            .map(|v| v.as_slice().to_vec())
            .unwrap_or_else(|_| {
                let avg = active.iter().map(|&i| targets[i]).sum::<f64>() / (n as f64);
                let mut b = vec![0.0; p];
                b[0] = avg;
                b
            });
        Self {
            means,
            scales,
            beta,
        }
    }

    #[inline]
    fn predict(&self, raw: [f64; 4], extra: f64) -> f64 {
        let f = Self::features(raw, extra, &self.means, &self.scales);
        f.iter().zip(&self.beta).map(|(a, b)| a * b).sum()
    }
}

/// 2-pass out-of-sample 6-state Smooth-QE LSMC cross-pricer for [`SvJyBermudanZciisSwaption`].
pub fn price_bermudan_zciis_swaption_lsmc(
    model: &SvJyModel<f64>,
    swaption: &SvJyBermudanZciisSwaption<f64>,
    nominal_discounts_at_ex: &[f64],
    forward_cpi_ratios_at_ex: &[f64],
    cfg: SvJyLsmcConfig,
) -> SvJyResult<SvJyMcEstimate<f64>> {
    swaption.validate()?;
    cfg.validate()?;
    let m_ex = swaption.exercise_times.len();
    ensure(
        nominal_discounts_at_ex.len() == m_ex
            && forward_cpi_ratios_at_ex.len() == m_ex
            && nominal_discounts_at_ex.iter().all(|&x| pos_finite(x))
            && forward_cpi_ratios_at_ex.iter().all(|&x| pos_finite(x)),
        SvJyInflationError::InvalidParameters(
            "discount/CPI slices must match exercise_times.len()",
        ),
    )?;
    let t_last = swaption.exercise_times[m_ex - 1];
    let t_mat = swaption.maturity_time;
    let times = build_mc_timeline(
        t_last,
        &swaption.exercise_times,
        model.merged_breakpoints(),
        cfg.steps_per_year,
    );
    let n_steps = times.len() - 1;
    let ex_step_idx: Vec<usize> = swaption
        .exercise_times
        .iter()
        .map(|&t| locate_time_index(&times, t))
        .collect();
    let chol = model.params().corr.conditional_cholesky_3x3();
    let pr0_tm = swaption.discount_factor_tm * swaption.forward_cpi_ratio_tm;

    let exercise_value = |k: usize, st: &SvJyMcState<f64>| -> f64 {
        let tk = swaption.exercise_times[k];
        let p0_k = nominal_discounts_at_ex[k];
        let pr0_k = p0_k * forward_cpi_ratios_at_ex[k];
        let pn = model
            .nominal_bond_price(tk, t_mat, p0_k, swaption.discount_factor_tm, st.x_n, st.y_n)
            .unwrap_or(0.0);
        let pr = model
            .real_bond_price(tk, t_mat, pr0_k, pr0_tm, st.x_r, st.y_r)
            .unwrap_or(0.0);
        let cpi_ratio_t = forward_cpi_ratios_at_ex[k] * st.y_i.exp();
        let zciis_val = cpi_ratio_t * pr - swaption.strike_ratio * pn;
        let signed = if swaption.is_payer {
            zciis_val
        } else {
            -zciis_val
        };
        (swaption.notional * signed).max(0.0)
    };

    // Pass 1: Train continuation models on independent training paths.
    let n_train = cfg.train_paths;
    let mut stored_states = vec![vec![[0.0_f64; 4]; n_train]; m_ex];
    let mut stored_ex = vec![vec![0.0_f64; n_train]; m_ex];
    let mut stored_df = vec![vec![0.0_f64; n_train]; m_ex];
    let rng_train = PhiloxRng::new(cfg.seed);
    let mut z_buf = vec![[0.0_f64; 4]; n_steps];
    for path_i in 0..n_train {
        let pair_id = (path_i / 2) as u64;
        let sign = if cfg.antithetic && path_i % 2 == 1 {
            -1.0
        } else {
            1.0
        };
        if !cfg.antithetic || path_i % 2 == 0 {
            for (s, slot) in z_buf.iter_mut().enumerate() {
                *slot = rng_train.normal4(
                    if cfg.antithetic {
                        pair_id
                    } else {
                        path_i as u64
                    },
                    s as u32,
                );
            }
        }
        let mut st = SvJyMcState::initial(model.params().v0);
        let mut cur_e = 0usize;
        for s in 0..n_steps {
            let z = [
                sign * z_buf[s][0],
                sign * z_buf[s][1],
                sign * z_buf[s][2],
                sign * z_buf[s][3],
            ];
            advance_qe_6state(model, &chol, times[s], times[s + 1], &mut st, z);
            while cur_e < m_ex && ex_step_idx[cur_e] == s + 1 {
                stored_states[cur_e][path_i] = [st.x_n, st.x_r, st.y_i, st.v];
                stored_ex[cur_e][path_i] = exercise_value(cur_e, &st);
                stored_df[cur_e][path_i] = nominal_discounts_at_ex[cur_e] * (-st.log_bank).exp();
                cur_e += 1;
            }
        }
    }

    let mut reg_models: Vec<Option<LsmcBasisModel>> = (0..m_ex).map(|_| None).collect();
    let mut cf_disc: Vec<f64> = (0..n_train)
        .map(|i| stored_df[m_ex - 1][i] * stored_ex[m_ex - 1][i])
        .collect();
    for k in (0..m_ex - 1).rev() {
        let mut targets = vec![0.0_f64; n_train];
        let mut mask = vec![false; n_train];
        let mut extras = vec![0.0_f64; n_train];
        let scale = swaption.notional.max(1.0);
        for i in 0..n_train {
            targets[i] = cf_disc[i] / stored_df[k][i].max(1e-30);
            extras[i] = stored_ex[k][i] / scale;
            mask[i] = stored_ex[k][i] > 0.0;
        }
        let fit = LsmcBasisModel::fit(&stored_states[k], &extras, &targets, &mask);
        for i in 0..n_train {
            if stored_ex[k][i] > 0.0 {
                let cont = fit.predict(stored_states[k][i], extras[i]);
                if stored_ex[k][i] >= cont {
                    cf_disc[i] = stored_df[k][i] * stored_ex[k][i];
                }
            }
        }
        reg_models[k] = Some(fit);
    }

    // Pass 2: Strictly out-of-sample evaluation with independent RNG seed.
    let rng_eval = PhiloxRng::new(cfg.seed ^ 0x9E37_79B9_7F4A_7C15);
    let n_samples = if cfg.antithetic {
        cfg.eval_paths.div_ceil(2)
    } else {
        cfg.eval_paths
    };
    let effective_paths = if cfg.antithetic {
        n_samples * 2
    } else {
        n_samples
    };
    let scale = swaption.notional.max(1.0);
    let (mut w_mean, mut w_m2) = (0.0_f64, 0.0_f64);

    let eval_one = |sign: f64, z_buf: &[[f64; 4]]| -> f64 {
        let mut st = SvJyMcState::initial(model.params().v0);
        let mut cur_e = 0usize;
        for s in 0..n_steps {
            let z = [
                sign * z_buf[s][0],
                sign * z_buf[s][1],
                sign * z_buf[s][2],
                sign * z_buf[s][3],
            ];
            advance_qe_6state(model, &chol, times[s], times[s + 1], &mut st, z);
            while cur_e < m_ex && ex_step_idx[cur_e] == s + 1 {
                let ev = exercise_value(cur_e, &st);
                let df = nominal_discounts_at_ex[cur_e] * (-st.log_bank).exp();
                if cur_e + 1 == m_ex {
                    return df * ev;
                }
                if ev > 0.0 {
                    let cont = reg_models[cur_e].as_ref().map_or(0.0, |m| {
                        m.predict([st.x_n, st.x_r, st.y_i, st.v], ev / scale)
                    });
                    if ev >= cont {
                        return df * ev;
                    }
                }
                cur_e += 1;
            }
        }
        0.0
    };

    for idx_p in 0..n_samples {
        for (s, slot) in z_buf.iter_mut().enumerate() {
            *slot = rng_eval.normal4(idx_p as u64, s as u32);
        }
        let v_pos = eval_one(1.0, &z_buf);
        let val = if cfg.antithetic {
            0.5 * (v_pos + eval_one(-1.0, &z_buf))
        } else {
            v_pos
        };
        let k = (idx_p + 1) as f64;
        let d = val - w_mean;
        w_mean += d / k;
        w_m2 += d * (val - w_mean);
    }
    let std_error = if n_samples > 1 {
        ((w_m2 / ((n_samples - 1) as f64)).max(0.0) / (n_samples as f64)).sqrt()
    } else {
        0.0
    };
    Ok(SvJyMcEstimate {
        npv: w_mean,
        std_error,
        effective_paths,
    })
}

/// 2-pass out-of-sample 6-state Smooth-QE LSMC cross-pricer for [`SvJyCallableFlooredLinker`]
/// (supporting bullet, callable, putable, and callable+putable inflation-linked bonds).
pub fn price_callable_floored_linker_lsmc(
    model: &SvJyModel<f64>,
    linker: &SvJyCallableFlooredLinker<f64>,
    oas: f64,
    cfg: SvJyLsmcConfig,
) -> SvJyResult<SvJyMcEstimate<f64>> {
    linker.validate()?;
    cfg.validate()?;
    ensure(
        oas.is_finite(),
        SvJyInflationError::InvalidParameters("non-finite OAS"),
    )?;
    let t_mat = linker.maturity_time;
    let mut special: Vec<f64> = linker.coupons.iter().map(|c| c.payment_time).collect();
    special.extend(linker.events.iter().map(|e| e.time));
    let times = build_mc_timeline(
        t_mat,
        &special,
        model.merged_breakpoints(),
        cfg.steps_per_year,
    );
    let n_steps = times.len() - 1;
    let chol = model.params().corr.conditional_cholesky_3x3();

    // Sort unique exercise event times.
    let mut ex_times: Vec<f64> = linker.events.iter().map(|e| e.time).collect();
    ex_times.sort_by(f64::total_cmp);
    ex_times.dedup_by(|a, b| (*a - *b).abs() <= 1e-11);
    let m_ex = ex_times.len();
    let ex_step_idx: Vec<usize> = ex_times
        .iter()
        .map(|&t| locate_time_index(&times, t))
        .collect();
    let cpn_step_idx: Vec<usize> = linker
        .coupons
        .iter()
        .map(|c| locate_time_index(&times, c.payment_time))
        .collect();

    // Group call/put events by ex_times index.
    let mut calls_at: Vec<Option<SvJyLinkerExerciseEvent<f64>>> = vec![None; m_ex];
    let mut puts_at: Vec<Option<SvJyLinkerExerciseEvent<f64>>> = vec![None; m_ex];
    for &ev in &linker.events {
        if let Some(pos) = ex_times.iter().position(|&t| (t - ev.time).abs() <= 1e-11) {
            if ev.is_call {
                calls_at[pos] = Some(ev);
            } else {
                puts_at[pos] = Some(ev);
            }
        }
    }

    let event_strike = |ev: SvJyLinkerExerciseEvent<f64>, yi: f64| -> f64 {
        let base = ev.strike_price + ev.accrued_interest;
        match ev.strike_type {
            SvJyLinkerStrikeType::Nominal => base,
            SvJyLinkerStrikeType::Real => base * ev.forward_cpi_ratio * yi.exp(),
        }
    };

    // Pass 1: Training regression at each exercise date (only needed if m_ex > 0).
    let mut reg_models: Vec<LsmcBasisModel> = Vec::with_capacity(m_ex);
    if m_ex > 0 {
        let n_train = cfg.train_paths;
        let mut stored_states = vec![vec![[0.0_f64; 4]; n_train]; m_ex];
        let mut stored_df = vec![vec![0.0_f64; n_train]; m_ex];
        // Coupon PVs discounted to t = 0 occurring in (t_{ex,k}, t_{ex,k+1}].
        let mut cpn_after = vec![vec![0.0_f64; n_train]; m_ex];
        let mut term_pv = vec![0.0_f64; n_train];
        let rng_train = PhiloxRng::new(cfg.seed);
        let mut z_buf = vec![[0.0_f64; 4]; n_steps];

        for path_i in 0..n_train {
            let pair_id = (path_i / 2) as u64;
            let sign = if cfg.antithetic && path_i % 2 == 1 {
                -1.0
            } else {
                1.0
            };
            if !cfg.antithetic || path_i % 2 == 0 {
                for (s, slot) in z_buf.iter_mut().enumerate() {
                    *slot = rng_train.normal4(
                        if cfg.antithetic {
                            pair_id
                        } else {
                            path_i as u64
                        },
                        s as u32,
                    );
                }
            }
            let mut st = SvJyMcState::initial(model.params().v0);
            let mut cur_e = 0usize;
            for s in 0..n_steps {
                let z = [
                    sign * z_buf[s][0],
                    sign * z_buf[s][1],
                    sign * z_buf[s][2],
                    sign * z_buf[s][3],
                ];
                advance_qe_6state(model, &chol, times[s], times[s + 1], &mut st, z);
                let step_i = s + 1;
                let t_cur = times[step_i];
                // Coupons strictly after previous exercise date up to current step.
                for (ci, c) in linker.coupons.iter().enumerate() {
                    if cpn_step_idx[ci] == step_i && cur_e > 0 {
                        let df_c = c.discount_factor * (-oas * t_cur - st.log_bank).exp();
                        let cf = linker.notional
                            * c.real_coupon_rate
                            * c.accrual_fraction
                            * c.forward_cpi_ratio
                            * st.y_i.exp();
                        cpn_after[cur_e - 1][path_i] += df_c * cf;
                    }
                }
                while cur_e < m_ex && ex_step_idx[cur_e] == step_i {
                    stored_states[cur_e][path_i] = [st.x_n, st.x_r, st.y_i, st.v];
                    let ev_df0 = calls_at[cur_e]
                        .or(puts_at[cur_e])
                        .map_or(1.0, |e| e.discount_factor);
                    stored_df[cur_e][path_i] =
                        ev_df0 * (-oas * ex_times[cur_e] - st.log_bank).exp();
                    cur_e += 1;
                }
            }
            let df_m = linker.maturity_discount_factor * (-oas * t_mat - st.log_bank).exp();
            let ratio_m = linker.maturity_forward_cpi_ratio * st.y_i.exp();
            let princ = linker.notional * ratio_m.max(linker.deflation_floor_ratio);
            term_pv[path_i] = df_m * princ;
        }

        let mut cont_disc = term_pv;
        let mut fits: Vec<Option<LsmcBasisModel>> = (0..m_ex).map(|_| None).collect();
        let all_mask = vec![true; n_train];
        for k in (0..m_ex).rev() {
            for i in 0..n_train {
                cont_disc[i] += cpn_after[k][i];
            }
            let mut targets = vec![0.0_f64; n_train];
            let mut extras = vec![0.0_f64; n_train];
            for i in 0..n_train {
                targets[i] = cont_disc[i] / stored_df[k][i].max(1e-30);
                extras[i] = stored_states[k][i][2].exp();
            }
            let fit = LsmcBasisModel::fit(&stored_states[k], &extras, &targets, &all_mask);
            for i in 0..n_train {
                let c_hat = fit.predict(stored_states[k][i], extras[i]);
                let mut exercised_val: Option<f64> = None;
                if let Some(ev) = calls_at[k] {
                    let ks = event_strike(ev, stored_states[k][i][2]);
                    if c_hat > ks {
                        exercised_val = Some(ks);
                    }
                }
                if exercised_val.is_none()
                    && let Some(ev) = puts_at[k]
                {
                    let ks = event_strike(ev, stored_states[k][i][2]);
                    if c_hat < ks {
                        exercised_val = Some(ks);
                    }
                }
                if let Some(val) = exercised_val {
                    cont_disc[i] = stored_df[k][i] * val;
                }
            }
            fits[k] = Some(fit);
        }
        reg_models = fits.into_iter().map(|o| o.unwrap()).collect();
    }

    // Pass 2: Independent out-of-sample pricing pass.
    let rng_eval = PhiloxRng::new(cfg.seed ^ 0xA5A5_5A5A_1357_2468);
    let n_samples = if cfg.antithetic {
        cfg.eval_paths.div_ceil(2)
    } else {
        cfg.eval_paths
    };
    let effective_paths = if cfg.antithetic {
        n_samples * 2
    } else {
        n_samples
    };
    let mut z_buf = vec![[0.0_f64; 4]; n_steps];
    let (mut w_mean, mut w_m2) = (0.0_f64, 0.0_f64);

    let eval_one = |sign: f64, z_buf: &[[f64; 4]]| -> f64 {
        let mut st = SvJyMcState::initial(model.params().v0);
        let mut pv = 0.0_f64;
        let mut cur_e = 0usize;
        for s in 0..n_steps {
            let z = [
                sign * z_buf[s][0],
                sign * z_buf[s][1],
                sign * z_buf[s][2],
                sign * z_buf[s][3],
            ];
            advance_qe_6state(model, &chol, times[s], times[s + 1], &mut st, z);
            let step_i = s + 1;
            let t_cur = times[step_i];
            // Add coupons due at t_cur (holder receives coupon due on exercise date too).
            for (ci, c) in linker.coupons.iter().enumerate() {
                if cpn_step_idx[ci] == step_i {
                    let df_c = c.discount_factor * (-oas * t_cur - st.log_bank).exp();
                    let cf = linker.notional
                        * c.real_coupon_rate
                        * c.accrual_fraction
                        * c.forward_cpi_ratio
                        * st.y_i.exp();
                    pv += df_c * cf;
                }
            }
            while cur_e < m_ex && ex_step_idx[cur_e] == step_i {
                let raw = [st.x_n, st.x_r, st.y_i, st.v];
                let c_hat = reg_models[cur_e].predict(raw, st.y_i.exp());
                let ev_df0 = calls_at[cur_e]
                    .or(puts_at[cur_e])
                    .map_or(1.0, |e| e.discount_factor);
                let df_e = ev_df0 * (-oas * ex_times[cur_e] - st.log_bank).exp();
                if let Some(ev) = calls_at[cur_e] {
                    let ks = event_strike(ev, st.y_i);
                    if c_hat > ks {
                        return pv + df_e * ks;
                    }
                }
                if let Some(ev) = puts_at[cur_e] {
                    let ks = event_strike(ev, st.y_i);
                    if c_hat < ks {
                        return pv + df_e * ks;
                    }
                }
                cur_e += 1;
            }
        }
        let df_m = linker.maturity_discount_factor * (-oas * t_mat - st.log_bank).exp();
        let ratio_m = linker.maturity_forward_cpi_ratio * st.y_i.exp();
        let princ = linker.notional * ratio_m.max(linker.deflation_floor_ratio);
        pv + df_m * princ
    };

    for idx_p in 0..n_samples {
        for (s, slot) in z_buf.iter_mut().enumerate() {
            *slot = rng_eval.normal4(idx_p as u64, s as u32);
        }
        let v_pos = eval_one(1.0, &z_buf);
        let val = if cfg.antithetic {
            0.5 * (v_pos + eval_one(-1.0, &z_buf))
        } else {
            v_pos
        };
        let k = (idx_p + 1) as f64;
        let d = val - w_mean;
        w_mean += d / k;
        w_m2 += d * (val - w_mean);
    }
    let std_error = if n_samples > 1 {
        ((w_m2 / ((n_samples - 1) as f64)).max(0.0) / (n_samples as f64)).sqrt()
    } else {
        0.0
    };
    Ok(SvJyMcEstimate {
        npv: w_mean,
        std_error,
        effective_paths,
    })
}

/// 2-pass out-of-sample 6-state Smooth-QE LSMC cross-pricer for [`SvJyBermudanYyiisSwaption`].
pub fn price_bermudan_yyiis_swaption_lsmc(
    model: &SvJyModel<f64>,
    swaption: &SvJyBermudanYyiisSwaption<f64>,
    cfg: SvJyLsmcConfig,
) -> SvJyResult<SvJyMcEstimate<f64>> {
    swaption.validate()?;
    cfg.validate()?;
    let m_ex = swaption.exercise_period_indices.len();
    let ex_times: Vec<f64> = swaption
        .exercise_period_indices
        .iter()
        .map(|&k| swaption.period_times[k])
        .collect();
    let t_last = ex_times[m_ex - 1];
    let conv_table = precompute_yyiis_convexity(model, swaption, SvJyRiccatiConfig::default())?;
    let times = build_mc_timeline(
        t_last,
        &ex_times,
        model.merged_breakpoints(),
        cfg.steps_per_year,
    );
    let n_steps = times.len() - 1;
    let ex_step_idx: Vec<usize> = ex_times
        .iter()
        .map(|&t| locate_time_index(&times, t))
        .collect();
    let chol = model.params().corr.conditional_cholesky_3x3();
    let scale = swaption.notional.max(1.0);

    let ex_val = |pos: usize, st: &SvJyMcState<f64>| -> f64 {
        let k_idx = swaption.exercise_period_indices[pos];
        yyiis_swap_value_at(
            model,
            swaption,
            k_idx,
            &conv_table[pos],
            st.x_n,
            st.y_n,
            st.x_r,
            st.y_r,
            st.v,
        )
        .unwrap_or(0.0)
        .max(0.0)
    };

    // Pass 1: Training regression.
    let n_train = cfg.train_paths;
    let mut stored_states = vec![vec![[0.0_f64; 4]; n_train]; m_ex];
    let mut stored_ex = vec![vec![0.0_f64; n_train]; m_ex];
    let mut stored_df = vec![vec![0.0_f64; n_train]; m_ex];
    let rng_train = PhiloxRng::new(cfg.seed);
    let mut z_buf = vec![[0.0_f64; 4]; n_steps];
    for path_i in 0..n_train {
        let pair_id = (path_i / 2) as u64;
        let sign = if cfg.antithetic && path_i % 2 == 1 {
            -1.0
        } else {
            1.0
        };
        if !cfg.antithetic || path_i % 2 == 0 {
            for (s, slot) in z_buf.iter_mut().enumerate() {
                *slot = rng_train.normal4(
                    if cfg.antithetic {
                        pair_id
                    } else {
                        path_i as u64
                    },
                    s as u32,
                );
            }
        }
        let mut st = SvJyMcState::initial(model.params().v0);
        let mut cur_e = 0usize;
        for s in 0..n_steps {
            let z = [
                sign * z_buf[s][0],
                sign * z_buf[s][1],
                sign * z_buf[s][2],
                sign * z_buf[s][3],
            ];
            advance_qe_6state(model, &chol, times[s], times[s + 1], &mut st, z);
            while cur_e < m_ex && ex_step_idx[cur_e] == s + 1 {
                let k_idx = swaption.exercise_period_indices[cur_e];
                stored_states[cur_e][path_i] = [st.x_n, st.x_r, st.y_i, st.v];
                stored_ex[cur_e][path_i] = ex_val(cur_e, &st);
                stored_df[cur_e][path_i] = swaption.nominal_discounts[k_idx] * (-st.log_bank).exp();
                cur_e += 1;
            }
        }
    }

    let mut reg_models: Vec<Option<LsmcBasisModel>> = (0..m_ex).map(|_| None).collect();
    let mut cf_disc: Vec<f64> = (0..n_train)
        .map(|i| stored_df[m_ex - 1][i] * stored_ex[m_ex - 1][i])
        .collect();
    for k in (0..m_ex - 1).rev() {
        let mut targets = vec![0.0_f64; n_train];
        let mut mask = vec![false; n_train];
        let mut extras = vec![0.0_f64; n_train];
        for i in 0..n_train {
            targets[i] = cf_disc[i] / stored_df[k][i].max(1e-30);
            extras[i] = stored_ex[k][i] / scale;
            mask[i] = stored_ex[k][i] > 0.0;
        }
        let fit = LsmcBasisModel::fit(&stored_states[k], &extras, &targets, &mask);
        for i in 0..n_train {
            if stored_ex[k][i] > 0.0 {
                let cont = fit.predict(stored_states[k][i], extras[i]);
                if stored_ex[k][i] >= cont {
                    cf_disc[i] = stored_df[k][i] * stored_ex[k][i];
                }
            }
        }
        reg_models[k] = Some(fit);
    }

    // Pass 2: Out-of-sample pricing pass.
    let rng_eval = PhiloxRng::new(cfg.seed ^ 0x517C_C1B7_2722_0A95);
    let n_samples = if cfg.antithetic {
        cfg.eval_paths.div_ceil(2)
    } else {
        cfg.eval_paths
    };
    let effective_paths = if cfg.antithetic {
        n_samples * 2
    } else {
        n_samples
    };
    let (mut w_mean, mut w_m2) = (0.0_f64, 0.0_f64);

    let eval_one = |sign: f64, z_buf: &[[f64; 4]]| -> f64 {
        let mut st = SvJyMcState::initial(model.params().v0);
        let mut cur_e = 0usize;
        for s in 0..n_steps {
            let z = [
                sign * z_buf[s][0],
                sign * z_buf[s][1],
                sign * z_buf[s][2],
                sign * z_buf[s][3],
            ];
            advance_qe_6state(model, &chol, times[s], times[s + 1], &mut st, z);
            while cur_e < m_ex && ex_step_idx[cur_e] == s + 1 {
                let k_idx = swaption.exercise_period_indices[cur_e];
                let ev = ex_val(cur_e, &st);
                let df = swaption.nominal_discounts[k_idx] * (-st.log_bank).exp();
                if cur_e + 1 == m_ex {
                    return df * ev;
                }
                if ev > 0.0 {
                    let cont = reg_models[cur_e].as_ref().map_or(0.0, |m| {
                        m.predict([st.x_n, st.x_r, st.y_i, st.v], ev / scale)
                    });
                    if ev >= cont {
                        return df * ev;
                    }
                }
                cur_e += 1;
            }
        }
        0.0
    };

    for idx_p in 0..n_samples {
        for (s, slot) in z_buf.iter_mut().enumerate() {
            *slot = rng_eval.normal4(idx_p as u64, s as u32);
        }
        let v_pos = eval_one(1.0, &z_buf);
        let val = if cfg.antithetic {
            0.5 * (v_pos + eval_one(-1.0, &z_buf))
        } else {
            v_pos
        };
        let k = (idx_p + 1) as f64;
        let d = val - w_mean;
        w_mean += d / k;
        w_m2 += d * (val - w_mean);
    }
    let std_error = if n_samples > 1 {
        ((w_m2 / ((n_samples - 1) as f64)).max(0.0) / (n_samples as f64)).sqrt()
    } else {
        0.0
    };
    Ok(SvJyMcEstimate {
        npv: w_mean,
        std_error,
        effective_paths,
    })
}
