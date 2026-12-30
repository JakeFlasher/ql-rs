//! Positivity-Preserving 6-State Smooth-QE Monte Carlo, Bond Martingale Conservation,
//! Compounded & Periodic LPI Pension Swaps, and 2-Pass Out-of-Sample LSMC for SV-JY.

use super::adi_and_mc::{
    SvJyBermudanYyiisSwaption, SvJyBermudanZciisSwaption, SvJyCallableFlooredLinker,
    SvJyLinkerCoupon, SvJyLinkerExerciseEvent, SvJyLinkerStrikeType, yyiis_convexity_row,
    yyiis_swap_value_at,
};
use super::calibration::projected_level;
use super::{
    SvJyInflationError, SvJyModel, SvJyResult, all_finite, ensure, g_factor, locate_time_index,
    pos_finite, time_anchors,
};
use crate::dated_jy3f::{LpiFixings, McAverage, average_lpi, draw_signs, sample_counts};
use crate::dated_zciis::{CpiGrowth, CpiProjection};
use crate::{DatedLpiSwap, DatedLpiSwapMcValue, Jy3fError, Jy3fMarket, MonthlyCpiHistory};
use nalgebra::{DMatrix, DVector};
use ql_ad::{Real, TapeScope};
use ql_curves::{CashflowDiscount, YieldTermStructure};
use ql_math::PhiloxRng;
use ql_math::ou_moments::decay_ratio;
use ql_math::sample_moments::{MonteCarloMoments, SampleError};

fn zeroed_grid<T: Default + Clone>(len: usize) -> SvJyResult<Vec<T>> {
    let mut grid = Vec::new();
    grid.try_reserve_exact(len)
        .map_err(|_| SvJyInflationError::InvalidGridConfig("cannot allocate MC grid"))?;
    grid.resize(len, T::default());
    Ok(grid)
}

fn sample_error(_: SampleError) -> SvJyInflationError {
    SvJyInflationError::NumericalFailure("non-finite Monte Carlo statistic")
}

// ============================================================================
// 4. Positivity-Preserving 6-State Smooth-QE Monte Carlo Engine
// ============================================================================

/// Configuration for the positivity-preserving 6-state Smooth-QE Monte Carlo engine.
/// A timeline can use at most 2,000,000 steps including model and event dates.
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
                && self.num_paths <= super::MAX_PATHS_OR_STEPS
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
) -> SvJyResult<()> {
    let dt = t_b - t_a;
    if dt <= 0.0 {
        return Ok(());
    }
    let p = model.params();
    let sn = p.sigma_n.at(t_a);
    let sr = p.sigma_r.at(t_a);
    let si = p.sigma_i.at(t_a);

    // 1. Positivity-preserving Andersen (2008) QE transition for V_t -> V_{t+dt},
    //    retaining QE branch parameters for the exact Andersen martingale correction
    //    and using a smooth small-psi expansion near xi_v -> 0+ to preserve exact d/d(xi_v).
    #[derive(Clone, Copy)]
    enum QeBranch<U: Real> {
        Det,
        SmallPsi { alpha: U },
        Quad { a: U, b2: U },
        Exp { p_zero: U, beta: U },
    }
    let v_old = st.v;
    let ev = (-p.kappa_v * dt).exp();
    let phi1_v = decay_ratio(p.kappa_v * dt) * dt;
    let kv_th = p.kappa_v * p.theta_v;
    let m = v_old * ev + kv_th * phi1_v;
    let c_v = phi1_v * (v_old * ev + kv_th * phi1_v * 0.5);
    let s2 = (p.xi_v * p.xi_v) * c_v;
    let z_v = z4[0];

    let (v_new, qe_branch) = if m.val() <= 1e-14 || c_v.val() <= 1e-30 {
        (m.max_val(T::zero()), QeBranch::Det)
    } else {
        let sigma_v0 = c_v.sqrt();
        let s = p.xi_v * sigma_v0;
        if s.val() <= 1e-3 * m.val() {
            let alpha = s / (m * 4.0);
            let z2m1 = z_v * z_v - 1.0;
            let vn = (m + s * z_v + (s * alpha) * z2m1).max_val(T::zero());
            (vn, QeBranch::SmallPsi { alpha })
        } else {
            let psi = s2 / (m * m);
            if psi.val() <= 1.5 {
                let two_over_psi = T::from_f64(2.0) / psi;
                let b2 =
                    two_over_psi - T::one() + (two_over_psi * (two_over_psi - T::one())).sqrt();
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
        }
    };

    // 2. Realized correlated Brownian integrals (zero-mean, exact-variance conditioned on V).
    let v_bar = (v_old + v_new) * 0.5;
    let iv = (v_bar * dt).max_val(T::zero());
    let sqrt_iv = if iv.val() > 0.0 { iv.sqrt() } else { T::zero() };
    let e_iv = ((v_old + m) * (0.5 * dt)).max_val(T::zero());
    let sqrt_e_iv = if e_iv.val() > 0.0 {
        e_iv.sqrt()
    } else {
        T::zero()
    };
    let (has_qe_scale, gamma_v, dm_v) = match qe_branch {
        QeBranch::SmallPsi { alpha } => {
            let z2m1 = z_v * z_v - 1.0;
            (false, T::zero(), sqrt_e_iv * (alpha * z2m1 + z_v))
        }
        QeBranch::Det => (false, T::zero(), sqrt_iv * z_v),
        QeBranch::Quad { .. } | QeBranch::Exp { .. } => {
            let ok = s2.val() > 1e-26 && e_iv.val() > 0.0;
            if ok {
                let gv = (e_iv / s2).sqrt();
                (true, gv, (v_new - m) * gv)
            } else {
                (false, T::zero(), sqrt_iv * z_v)
            }
        }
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

    // The correction exists only inside the QE exponential moment domain.
    let check_moment = |den: T| {
        ensure(
            pos_finite(den),
            SvJyInflationError::NumericalFailure("QE exponential moment missing, refine time grid"),
        )
    };
    let yi_new = match qe_branch {
        QeBranch::SmallPsi { alpha } => {
            let lam = si * p.corr.rho_iv * sqrt_e_iv;
            let den = T::one() - alpha * lam * 2.0;
            check_moment(den)?;
            let lm = (lam * lam * 0.5) / den - alpha * lam - den.ln() * 0.5;
            let one_minus_rho2 = T::one() - p.corr.rho_iv * p.corr.rho_iv;
            st.y_i + int_xn - int_xr + (si * p.corr.rho_iv * dm_v - lm)
                - (si * si) * one_minus_rho2 * iv * 0.5
                + si * sqrt_iv * orth_i
        }
        _ => {
            let a_mgf = si * p.corr.rho_iv * gamma_v;
            let ln_mgf = if has_qe_scale
                && (a_mgf.val().abs() > 0.0 || a_mgf.has_nonzero_derivative_lanes())
            {
                match qe_branch {
                    QeBranch::Det | QeBranch::SmallPsi { .. } => None,
                    QeBranch::Quad { a, b2 } => {
                        let den = T::one() - a * a_mgf * 2.0;
                        check_moment(den)?;
                        Some((a * b2 * a_mgf) / den - den.ln() * 0.5)
                    }
                    QeBranch::Exp { p_zero, beta } => {
                        let den = beta - a_mgf;
                        check_moment(den)?;
                        Some((p_zero + (T::one() - p_zero) * beta / den).ln())
                    }
                }
            } else {
                None
            };
            match ln_mgf {
                Some(lm) => {
                    let one_minus_rho2 = T::one() - p.corr.rho_iv * p.corr.rho_iv;
                    st.y_i + int_xn - int_xr + (a_mgf * v_new - lm)
                        - (si * si) * one_minus_rho2 * iv * 0.5
                        + si * sqrt_iv * orth_i
                }
                None => {
                    let dm_i = p.corr.rho_iv * dm_v + sqrt_iv * orth_i;
                    st.y_i + int_xn - int_xr - (si * si) * iv * 0.5 + si * dm_i
                }
            }
        }
    };

    st.x_n = xn_new;
    st.y_n = yn_new;
    st.x_r = xr_new;
    st.y_r = yr_new;
    st.y_i = yi_new;
    st.v = v_new;
    st.log_bank += int_xn;
    ensure(
        all_finite(&[xn_new, yn_new, xr_new, yr_new, yi_new, v_new, st.log_bank]),
        SvJyInflationError::NumericalFailure("non-finite SV-JY transition"),
    )
}

fn build_mc_timeline(
    t_max: f64,
    event_times: &[f64],
    breakpoints: &[f64],
    steps_per_year: usize,
) -> SvJyResult<Vec<f64>> {
    let anchors = time_anchors(t_max, event_times, breakpoints);
    let mut times = vec![0.0];
    for seg in anchors.windows(2) {
        let (ta, tb) = (seg[0], seg[1]);
        let dt = tb - ta;
        let n_sub = ((dt * steps_per_year as f64).ceil() as usize).max(1);
        ensure(
            times.len().saturating_add(n_sub) <= super::MAX_PATHS_OR_STEPS + 1,
            SvJyInflationError::InvalidGridConfig("MC timeline exceeds 2,000,000 steps"),
        )?;
        times
            .try_reserve(n_sub)
            .map_err(|_| SvJyInflationError::InvalidGridConfig("cannot allocate MC timeline"))?;
        for k in 1..n_sub {
            times.push(ta + dt * (k as f64) / (n_sub as f64));
        }
        times.push(tb);
    }
    Ok(times)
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
        let times = build_mc_timeline(t_obs, &[], model.merged_breakpoints(), cfg.steps_per_year)?;
        let n_steps = times.len() - 1;
        let chol = model.params().corr.conditional_cholesky_3x3();
        let rng = PhiloxRng::new(cfg.seed);
        let (n_samples, effective_paths) = sample_counts(cfg.num_paths, cfg.antithetic);

        let mut nominal = McAverage::new(cfg.antithetic);
        let mut real = McAverage::new(cfg.antithetic);
        let mut z_buf = zeroed_grid::<[f64; 4]>(n_steps)?;

        let eval_path = |sign: f64, z_buf: &[[f64; 4]]| -> SvJyResult<(T, T)> {
            let mut st = SvJyMcState::initial(model.params().v0);
            for s in 0..n_steps {
                let z = z_buf[s].map(|x| sign * x);
                advance_qe_6state(model, &chol, times[s], times[s + 1], &mut st, z)?;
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
            for &sign in draw_signs(cfg.antithetic) {
                let (np, rp) = eval_path(sign, &z_buf)?;
                nominal.push(np).map_err(sample_error)?;
                real.push(rp).map_err(sample_error)?;
            }
        }
        let (mc_discounted_nominal_bond, nominal_std_error) =
            nominal.finish().map_err(sample_error)?;
        let (mc_discounted_real_bond_cpi, real_std_error) = real.finish().map_err(sample_error)?;
        let exact_real_bond_cpi = i0 * pr0_bond;
        ensure(
            all_finite(&[
                mc_discounted_nominal_bond,
                p0_bond,
                mc_discounted_real_bond_cpi,
                exact_real_bond_cpi,
            ]) && nominal_std_error.is_finite()
                && real_std_error.is_finite(),
            SvJyInflationError::NumericalFailure("non-finite MC bond conservation estimate"),
        )?;
        Ok(SvJyBondConservationReport {
            mc_discounted_nominal_bond,
            exact_nominal_bond: p0_bond,
            nominal_std_error,
            mc_discounted_real_bond_cpi,
            exact_real_bond_cpi,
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

/// 6-state Smooth-QE MC cross-pricer for European CPI ratio options: ZC CPI caps/floors
/// (`t1 = 0`, `t2 = t_obs <= t_pay`) and forward-starting YoY optionlets (`0 < t1 < t2 <= t_pay`).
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
                && super::valid_ratio_times(t1, t2, t_pay),
            SvJyInflationError::InvalidParameters("invalid MC European option inputs"),
        )?;
        let t_pay_eff = t_pay.max(t2);
        let events = if t1 > 0.0 { vec![t1, t2] } else { vec![t2] };
        let times = build_mc_timeline(
            t_pay_eff,
            &events,
            model.merged_breakpoints(),
            cfg.steps_per_year,
        )?;
        let n_steps = times.len() - 1;
        let idx1 = if t1 > 0.0 {
            Some(locate_time_index(&times, t1))
        } else {
            None
        };
        let idx2 = locate_time_index(&times, t2);
        let chol = model.params().corr.conditional_cholesky_3x3();
        let rng = PhiloxRng::new(cfg.seed);
        let (n_samples, effective_paths) = sample_counts(cfg.num_paths, cfg.antithetic);

        let mut pv = McAverage::new(cfg.antithetic);
        let mut z_buf = zeroed_grid::<[f64; 4]>(n_steps)?;

        let run = |sign: f64, z_buf: &[[f64; 4]]| -> SvJyResult<T> {
            let mut st = SvJyMcState::initial(model.params().v0);
            let mut increment = T::zero();
            for s in 0..n_steps {
                let z = z_buf[s].map(|x| sign * x);
                advance_qe_6state(model, &chol, times[s], times[s + 1], &mut st, z)?;
                if idx1 == Some(s + 1) {
                    // y_I only accumulates log returns. The rate and
                    // variance states carry all dependence through reset.
                    st.y_i = T::zero();
                }
                if s + 1 == idx2 {
                    increment = st.y_i;
                }
            }
            let gap = if increment.val().abs() <= 0.5 {
                raw_forward_ratio.mul_add(increment.exp_m1(), raw_forward_ratio - strike_ratio)
            } else {
                raw_forward_ratio * increment.exp() - strike_ratio
            };
            let payoff = (if is_call { gap } else { -gap }).max_val(T::zero());
            Ok(notional * p0_pay * (-st.log_bank).exp() * payoff)
        };

        for idx_p in 0..n_samples {
            for (s, slot) in z_buf.iter_mut().enumerate() {
                *slot = rng.normal4(idx_p as u64, s as u32);
            }
            for &sign in draw_signs(cfg.antithetic) {
                pv.push(run(sign, &z_buf)?).map_err(sample_error)?;
            }
        }
        let (npv, std_error) = pv.finish().map_err(sample_error)?;
        ensure(
            npv.all_lanes_finite() && std_error.is_finite(),
            SvJyInflationError::NumericalFailure("non-finite MC European option estimate"),
        )?;
        Ok(SvJyMcEstimate {
            npv,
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
    /// Absent if there is no representable par rate greater than -1.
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
        if let Some(f) = spec.floor_rate {
            ensure(
                f.all_lanes_finite() && f.val() > -1.0,
                SvJyInflationError::InvalidParameters("LPI floor_rate must be finite > -1"),
            )?;
        }
        if let Some(c) = spec.cap_rate {
            ensure(
                c.all_lanes_finite() && c.val() > -1.0,
                SvJyInflationError::InvalidParameters("LPI cap_rate must be finite > -1"),
            )?;
            ensure(
                spec.floor_rate.is_none_or(|f| c.val() >= f.val()),
                SvJyInflationError::InvalidParameters("LPI cap_rate must be >= floor_rate"),
            )?;
        }
        let floor = CpiGrowth::from_rate(spec.floor_rate.unwrap_or_else(T::zero));

        let t_max = spec.period_times[m - 1];
        let times = build_mc_timeline(
            t_max,
            &spec.period_times,
            model.merged_breakpoints(),
            cfg.steps_per_year,
        )?;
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
        let sign = if spec.pay_fixed { T::one() } else { -T::one() };
        let mut z_buf = zeroed_grid::<[f64; 4]>(n_steps)?;
        let run_path = |z_sign: f64, z_buf: &[[f64; 4]], out_lpi: &mut [T]| -> SvJyResult<T> {
            let mut st = SvJyMcState::initial(model.params().v0);
            let mut prev_cpi = CpiProjection::exact(T::one());
            let mut index = CpiGrowth::from_rate(T::zero());
            let mut control = index;
            let mut gpv = T::zero();
            let mut cur_p = 0usize;
            for s in 0..n_steps {
                let z = z_buf[s].map(|x| z_sign * x);
                advance_qe_6state(model, &chol, times[s], times[s + 1], &mut st, z)?;
                while cur_p < m && obs_step_idx[cur_p] == s + 1 {
                    let fwd = spec.forward_cpi_ratios[cur_p];
                    let cpi_k = CpiProjection::exact(fwd).adjusted(fwd * st.y_i.exp(), st.y_i);
                    index.compound(
                        prev_cpi
                            .growth_to(cpi_k)
                            .collared(spec.floor_rate, spec.cap_rate),
                    );
                    control.compound(floor);
                    prev_cpi = cpi_k;
                    let excess = (-st.log_bank).exp_m1();
                    let net = excess.mul_add(index.net - control.net, index.net);
                    let pv = spec.nominal_discounts[cur_p] * net;
                    out_lpi[cur_p] = excess.mul_add(index.gross - control.gross, index.gross);
                    match spec.kind {
                        SvJyLpiSwapKind::ZeroCoupon if cur_p + 1 == m => gpv = pv,
                        SvJyLpiSwapKind::PeriodicCompounded => gpv += pv * taus[cur_p],
                        _ => {}
                    }
                    cur_p += 1;
                }
            }
            Ok(gpv)
        };

        let (lpi_growth_pv, expected_lpi_indices, se, effective_paths) = average_lpi(
            m,
            cfg.num_paths,
            cfg.antithetic,
            cfg.seed,
            &mut z_buf,
            run_path,
            sample_error,
        )?;
        let npv_std_error = se * spec.notional.val();
        let lpi_leg_npv = lpi_growth_pv * (sign * spec.notional);

        let (fixed_leg_npv, fair_fixed_rate) = match spec.kind {
            SvJyLpiSwapKind::ZeroCoupon => {
                let df_m = spec.nominal_discounts[m - 1];
                let fixed_g = (spec.fixed_rate.ln_1p() * t_max).exp_m1();
                let f_npv = df_m * fixed_g * (-sign * spec.notional);
                let fair = DatedLpiSwap::zero_coupon_lpi_fair_rate(lpi_growth_pv, df_m, t_max);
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
                let fair = DatedLpiSwap::solve_periodic_lpi_fair_rate(
                    &weights,
                    &spec.period_times,
                    lpi_growth_pv,
                )
                .map_err(lpi_error)?;
                (f_npv, fair)
            }
        };

        let npv = lpi_leg_npv + fixed_leg_npv;
        ensure(
            all_finite(&[npv, lpi_leg_npv, fixed_leg_npv])
                && fair_fixed_rate.is_none_or(|x| x.all_lanes_finite())
                && all_finite(&expected_lpi_indices)
                && npv_std_error.is_finite(),
            SvJyInflationError::NumericalFailure("non-finite MC LPI swap estimate"),
        )?;
        Ok(SvJyLpiSwapMcValue {
            npv,
            lpi_leg_npv,
            fixed_leg_npv,
            fair_fixed_rate,
            expected_lpi_indices,
            npv_std_error,
            effective_paths,
        })
    })
}

fn lpi_error(error: Jy3fError) -> SvJyInflationError {
    match error {
        Jy3fError::Discount(e) => e.into(),
        Jy3fError::InvalidParameters => {
            SvJyInflationError::NumericalFailure("invalid LPI valuation or fair rate")
        }
        other => other.into(),
    }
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
        let mut raw_times = Vec::new();
        let mut pay_times = Vec::with_capacity(m_len);
        for &p in swap.periods() {
            let tp = model.yf(swap.cap_date_for(p)).max(0.0);
            pay_times.push(tp);
            if tp > 0.0 {
                raw_times.push(tp);
            }
        }
        let mut obs_specs =
            LpiFixings::resolve(swap, history, market.as_of, &mut raw_times, |m, pay| {
                let tm = model.month_sim_time(m, swap.index(), market.as_of, history, lag, pay)?;
                Ok::<_, SvJyInflationError>((projected_level(market, m)?, tm))
            })?;
        let t_max = raw_times.iter().copied().fold(0.0_f64, f64::max);
        let times = if t_max > 0.0 {
            build_mc_timeline(
                t_max,
                &raw_times,
                model.merged_breakpoints(),
                cfg.steps_per_year,
            )?
        } else {
            vec![0.0]
        };
        let n_steps = times.len() - 1;
        let pay_idx: Vec<usize> = pay_times
            .iter()
            .map(|&tp| locate_time_index(&times, tp))
            .collect();

        obs_specs.locate(|t| locate_time_index(&times, t));
        let weights = swap.lpi_weights(market.dates, &disc)?;
        let chol = model.params().corr.conditional_cholesky_3x3();
        let mut z_buf = zeroed_grid::<[f64; 4]>(n_steps)?;
        let mut yi_hist = vec![T::zero(); times.len()];
        let mut lb_hist = vec![T::zero(); times.len()];
        let run_path = |z_sign: f64, z_buf: &[[f64; 4]], out_lpi: &mut [T]| -> SvJyResult<T> {
            let mut st = SvJyMcState::initial(model.params().v0);
            yi_hist[0] = T::zero();
            lb_hist[0] = T::zero();
            for s in 0..n_steps {
                let z = z_buf[s].map(|x| z_sign * x);
                advance_qe_6state(model, &chol, times[s], times[s + 1], &mut st, z)?;
                yi_hist[s + 1] = st.y_i;
                lb_hist[s + 1] = st.log_bank;
            }
            obs_specs.path_value(swap, &yi_hist, &weights, out_lpi, |k| {
                Ok((-lb_hist[pay_idx[k]]).exp_m1())
            })
        };

        let (lpi_growth_pv, expected_lpi_indices, se, effective_paths) = average_lpi(
            m_len,
            cfg.num_paths,
            cfg.antithetic,
            cfg.seed,
            &mut z_buf,
            run_path,
            sample_error,
        )?;
        let npv_std_error = se * swap.notional().val();
        let value = swap
            .value_from_growth_pv(
                market.dates,
                &disc,
                fixed_rate,
                lpi_growth_pv,
                expected_lpi_indices,
            )
            .map_err(lpi_error)?;
        ensure(
            npv_std_error.is_finite(),
            SvJyInflationError::NumericalFailure("non-finite dated MC LPI swap estimate"),
        )?;
        Ok(DatedLpiSwapMcValue {
            value,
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
/// Each timeline can use at most 2,000,000 steps. The training grid stores six
/// scalars per path and regression date. Including two scalars per cached YYIIS
/// exercise/period coefficient pair, storage is limited to 33,554,432 scalars.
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

#[derive(Clone, Copy, Default)]
struct TrainingPoint {
    state: [f64; 4],
    discount: f64,
    // Exercise payoff for a swaption, subsequent discounted coupons for a linker.
    cash: f64,
}

impl SvJyLsmcConfig {
    fn validate(&self, regression_dates: usize, convexity_pairs: usize) -> SvJyResult<()> {
        const MAX_LSMC_TRAIN_CELLS: usize = 33_554_432;
        ensure(
            self.train_paths >= 64
                && self.train_paths <= super::MAX_PATHS_OR_STEPS
                && self.eval_paths >= 64
                && self.eval_paths <= super::MAX_PATHS_OR_STEPS
                && self.steps_per_year >= 1
                && self.steps_per_year <= 512
                && self
                    .train_paths
                    .checked_mul(regression_dates)
                    .and_then(|n| n.checked_mul(6))
                    .and_then(|n| MAX_LSMC_TRAIN_CELLS.checked_sub(n))
                    .is_some_and(|remaining| convexity_pairs <= remaining / 2),
            SvJyInflationError::InvalidGridConfig("invalid 2-pass LSMC configuration"),
        )
    }

    fn exercise_grid(
        &self,
        model: &SvJyModel<f64>,
        dates: &[f64],
    ) -> SvJyResult<(Vec<f64>, Vec<usize>)> {
        let end = *dates.last().ok_or(SvJyInflationError::InvalidDates)?;
        let times = build_mc_timeline(end, dates, model.merged_breakpoints(), self.steps_per_year)?;
        let steps = dates
            .iter()
            .map(|&t| locate_time_index(&times, t))
            .collect();
        Ok((times, steps))
    }

    fn training_draw(&self, rng: &PhiloxRng, path: usize, draws: &mut [[f64; 4]]) -> f64 {
        if self.antithetic && path % 2 == 1 {
            return -1.;
        }
        let id = if self.antithetic { path / 2 } else { path };
        for (s, slot) in draws.iter_mut().enumerate() {
            *slot = rng.normal4(id as u64, s as u32);
        }
        1.
    }

    fn evaluate(
        &self,
        steps: usize,
        seed_xor: u64,
        path: impl Fn(f64, &[[f64; 4]]) -> SvJyResult<f64>,
    ) -> SvJyResult<SvJyMcEstimate<f64>> {
        let rng = PhiloxRng::new(self.seed ^ seed_xor);
        let (samples, effective_paths) = sample_counts(self.eval_paths, self.antithetic);
        let mut draws = zeroed_grid::<[f64; 4]>(steps)?;
        let mut moments = MonteCarloMoments::default();
        for i in 0..samples {
            for (s, slot) in draws.iter_mut().enumerate() {
                *slot = rng.normal4(i as u64, s as u32);
            }
            let pos = path(1., &draws)?;
            if self.antithetic {
                moments.push_pair(pos, path(-1., &draws)?)
            } else {
                moments.push(pos)
            }
            .map_err(sample_error)?;
        }
        let (mean, std_error) = moments.estimate().map_err(sample_error)?;
        ensure(
            mean.is_finite() && std_error.is_finite(),
            SvJyInflationError::NumericalFailure("non-finite LSMC estimate"),
        )?;
        Ok(SvJyMcEstimate {
            npv: mean,
            std_error,
            effective_paths,
        })
    }
}

/// Fitted standardized polynomial basis regression for a single Bermudan exercise date.
struct LsmcBasisModel {
    means: [f64; 4],
    scales: [f64; 4],
    beta: DVector<f64>,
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

    fn fit(
        row: &[TrainingPoint],
        extras: &[f64],
        targets: &[f64],
        mask: Option<&[bool]>,
    ) -> SvJyResult<Self> {
        ensure(
            all_finite(targets) && all_finite(extras),
            SvJyInflationError::NumericalFailure("non-finite LSMC training cash"),
        )?;
        let mask = mask.filter(|m| m.iter().filter(|&&b| b).take(16).count() == 16);
        let active = || (0..targets.len()).filter(|&i| mask.is_none_or(|m| m[i]));
        let n = active().count();
        let mut means = [0.0; 4];
        for i in active() {
            for d in 0..4 {
                means[d] += row[i].state[d];
            }
        }
        for m in &mut means {
            *m /= n as f64;
        }
        let mut scales = [0.0; 4];
        for i in active() {
            for d in 0..4 {
                let diff = row[i].state[d] - means[d];
                scales[d] += diff * diff;
            }
        }
        ensure(
            all_finite(&means) && all_finite(&scales),
            SvJyInflationError::NumericalFailure("non-finite LSMC training state moments"),
        )?;
        for s in &mut scales {
            let sd = (*s / (n as f64)).sqrt();
            *s = if sd > 1e-12 { sd } else { 1.0 };
        }
        let p = 12usize;
        let mut ata = DMatrix::<f64>::zeros(p, p);
        let mut atb = DVector::<f64>::zeros(p);
        for i in active() {
            let f = Self::features(row[i].state, extras[i], &means, &scales);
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
        ensure(
            all_finite(ata.as_slice()) && all_finite(atb.as_slice()),
            SvJyInflationError::NumericalFailure("non-finite LSMC normal equations"),
        )?;
        let beta = ata
            .svd(true, true)
            .solve(&atb, 1e-10)
            .map_err(|_| SvJyInflationError::NumericalFailure("LSMC regression failed"))?;
        ensure(
            all_finite(beta.as_slice()),
            SvJyInflationError::NumericalFailure("non-finite LSMC coefficients"),
        )?;
        Ok(Self {
            means,
            scales,
            beta,
        })
    }

    #[inline]
    fn predict(&self, raw: [f64; 4], extra: f64) -> SvJyResult<f64> {
        let f = Self::features(raw, extra, &self.means, &self.scales);
        let value: f64 = f.iter().zip(&self.beta).map(|(a, b)| a * b).sum();
        ensure(
            value.is_finite(),
            SvJyInflationError::NumericalFailure("non-finite LSMC continuation"),
        )?;
        Ok(value)
    }
}

/// Shared 2-pass out-of-sample 6-state Smooth-QE LSMC driver for Bermudan inflation swaptions.
fn run_bermudan_swaption_lsmc(
    model: &SvJyModel<f64>,
    (times, ex_step_idx): (Vec<f64>, Vec<usize>),
    ex_nominal_discounts: &[f64],
    notional_scale: f64,
    eval_seed_xor: u64,
    cfg: SvJyLsmcConfig,
    exercise_value: impl Fn(usize, &SvJyMcState<f64>) -> SvJyResult<f64>,
) -> SvJyResult<SvJyMcEstimate<f64>> {
    let m_ex = ex_step_idx.len();
    let n_steps = times.len() - 1;
    let chol = model.params().corr.conditional_cholesky_3x3();
    let scale = notional_scale.max(1.0);

    // The final exercise supplies the payoff directly, so only earlier dates need regression.
    let mut reg_models = Vec::with_capacity(m_ex - 1);
    if m_ex > 1 {
        let n_train = cfg.train_paths;
        let mut training = zeroed_grid::<TrainingPoint>((m_ex - 1) * n_train)?;
        let mut cf_disc = vec![0.0; n_train];
        let rng_train = PhiloxRng::new(cfg.seed);
        let mut z_buf = zeroed_grid::<[f64; 4]>(n_steps)?;
        for path_i in 0..n_train {
            let sign = cfg.training_draw(&rng_train, path_i, &mut z_buf);
            let mut st = SvJyMcState::initial(model.params().v0);
            let mut cur_e = 0usize;
            for s in 0..n_steps {
                let z = z_buf[s].map(|x| sign * x);
                advance_qe_6state(model, &chol, times[s], times[s + 1], &mut st, z)?;
                while cur_e < m_ex && ex_step_idx[cur_e] == s + 1 {
                    let ev = exercise_value(cur_e, &st)?;
                    let df = ex_nominal_discounts[cur_e] * (-st.log_bank).exp();
                    ensure(
                        ev.is_finite() && pos_finite(df) && (df * ev).is_finite(),
                        SvJyInflationError::NumericalFailure(
                            "invalid LSMC training swaption sample",
                        ),
                    )?;
                    if cur_e + 1 == m_ex {
                        cf_disc[path_i] = df * ev;
                    } else {
                        training[cur_e * n_train + path_i] = TrainingPoint {
                            state: [st.x_n, st.x_r, st.y_i, st.v],
                            discount: df,
                            cash: ev,
                        };
                    }
                    cur_e += 1;
                }
            }
        }
        let mut targets = vec![0.0_f64; n_train];
        let mut mask = vec![false; n_train];
        let mut extras = vec![0.0_f64; n_train];
        for row in training.chunks_exact(n_train).rev() {
            for (i, point) in row.iter().enumerate() {
                targets[i] = cf_disc[i] / point.discount;
                extras[i] = point.cash / scale;
                mask[i] = point.cash > 0.;
            }
            let fit = LsmcBasisModel::fit(row, &extras, &targets, Some(&mask))?;
            for (i, point) in row.iter().enumerate() {
                if mask[i] && point.cash >= fit.predict(point.state, extras[i])? {
                    cf_disc[i] = point.discount * point.cash;
                }
            }
            reg_models.push(fit);
        }
        reg_models.reverse();
    }

    cfg.evaluate(n_steps, eval_seed_xor, |sign, z_buf| {
        let mut st = SvJyMcState::initial(model.params().v0);
        let mut cur_e = 0usize;
        for s in 0..n_steps {
            let z = z_buf[s].map(|x| sign * x);
            advance_qe_6state(model, &chol, times[s], times[s + 1], &mut st, z)?;
            while cur_e < m_ex && ex_step_idx[cur_e] == s + 1 {
                let ev = exercise_value(cur_e, &st)?;
                let df = ex_nominal_discounts[cur_e] * (-st.log_bank).exp();
                ensure(
                    ev.is_finite() && pos_finite(df),
                    SvJyInflationError::NumericalFailure("invalid LSMC eval swaption sample"),
                )?;
                if cur_e + 1 == m_ex
                    || (ev > 0.
                        && ev
                            >= reg_models[cur_e]
                                .predict([st.x_n, st.x_r, st.y_i, st.v], ev / scale)?)
                {
                    return Ok(df * ev);
                }
                cur_e += 1;
            }
        }
        Err(SvJyInflationError::InvalidDates)
    })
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
    cfg.validate(swaption.exercise_times.len() - 1, 0)?;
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
    let t_mat = swaption.maturity_time;
    let pr0_tm = swaption.discount_factor_tm * swaption.forward_cpi_ratio_tm;

    run_bermudan_swaption_lsmc(
        model,
        cfg.exercise_grid(model, &swaption.exercise_times)?,
        nominal_discounts_at_ex,
        swaption.notional,
        0x9E37_79B9_7F4A_7C15,
        cfg,
        |k, st| {
            let tk = swaption.exercise_times[k];
            let p0_k = nominal_discounts_at_ex[k];
            let pr0_k = p0_k * forward_cpi_ratios_at_ex[k];
            let pn = model.nominal_bond_price(
                tk,
                t_mat,
                p0_k,
                swaption.discount_factor_tm,
                st.x_n,
                st.y_n,
            )?;
            let pr = model.real_bond_price(tk, t_mat, pr0_k, pr0_tm, st.x_r, st.y_r)?;
            let cpi_ratio_t = forward_cpi_ratios_at_ex[k] * st.y_i.exp();
            let zciis_val = cpi_ratio_t * pr - swaption.strike_ratio * pn;
            let signed = if swaption.is_payer {
                zciis_val
            } else {
                -zciis_val
            };
            let raw = swaption.notional * signed;
            ensure(
                cpi_ratio_t.is_finite() && raw.is_finite(),
                SvJyInflationError::NumericalFailure("non-finite ZCIIS LSMC exercise payoff"),
            )?;
            Ok(raw.max(0.0))
        },
    )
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
    let ex_times = linker.exercise_times();
    let m_ex = ex_times.len();
    cfg.validate(m_ex, 0)?;
    ensure(
        oas.is_finite(),
        SvJyInflationError::InvalidParameters("non-finite OAS"),
    )?;
    let t_mat = linker.maturity_time;
    let mut special: Vec<f64> = linker.coupons.iter().map(|c| c.payment_time).collect();
    special.extend_from_slice(&ex_times);
    let times = build_mc_timeline(
        t_mat,
        &special,
        model.merged_breakpoints(),
        cfg.steps_per_year,
    )?;
    let n_steps = times.len() - 1;
    let chol = model.params().corr.conditional_cholesky_3x3();

    let ex_step_idx: Vec<usize> = ex_times
        .iter()
        .map(|&t| locate_time_index(&times, t))
        .collect();
    let mut coupons: Vec<_> = linker
        .coupons
        .iter()
        .map(|c| (locate_time_index(&times, c.payment_time), c))
        .collect();
    coupons.sort_by_key(|&(step, _)| step);

    // Group call/put events by ex_times index.
    let mut calls_at: Vec<Option<SvJyLinkerExerciseEvent<f64>>> = vec![None; m_ex];
    let mut puts_at: Vec<Option<SvJyLinkerExerciseEvent<f64>>> = vec![None; m_ex];
    for &ev in &linker.events {
        let pos = ex_times.partition_point(|&t| ev.time - t > 1e-11);
        if ev.is_call {
            calls_at[pos] = Some(ev);
        } else {
            puts_at[pos] = Some(ev);
        }
    }

    let coupon_pv = |c: &SvJyLinkerCoupon, step: usize, st: &SvJyMcState<f64>| {
        let df = c.discount_factor * (-oas * times[step] - st.log_bank).exp();
        let cf = linker.notional
            * c.real_coupon_rate
            * c.accrual_fraction
            * c.forward_cpi_ratio
            * st.y_i.exp();
        df * cf
    };
    let principal_pv = |st: &SvJyMcState<f64>| {
        let df = linker.maturity_discount_factor * (-oas * t_mat - st.log_bank).exp();
        let ratio = linker.maturity_forward_cpi_ratio * st.y_i.exp();
        df * (linker.notional * ratio.max(linker.deflation_floor_ratio))
    };
    let event_df = |k: usize, log_bank: f64| -> SvJyResult<f64> {
        let ev = calls_at[k]
            .or(puts_at[k])
            .ok_or(SvJyInflationError::InvalidDates)?;
        let df = ev.discount_factor * (-oas * ex_times[k] - log_bank).exp();
        ensure(
            pos_finite(df),
            SvJyInflationError::NumericalFailure("invalid linker exercise discount"),
        )?;
        Ok(df)
    };
    let exercise = |k: usize, yi: f64, continuation: f64| -> SvJyResult<Option<f64>> {
        for ev in [calls_at[k], puts_at[k]].into_iter().flatten() {
            let base = ev.strike_price + ev.accrued_interest;
            let strike = match ev.strike_type {
                SvJyLinkerStrikeType::Nominal => base,
                SvJyLinkerStrikeType::Real => base * ev.forward_cpi_ratio * yi.exp(),
            };
            ensure(
                pos_finite(strike),
                SvJyInflationError::NumericalFailure("invalid linker exercise price"),
            )?;
            if (ev.is_call && continuation > strike) || (!ev.is_call && continuation < strike) {
                return Ok(Some(strike));
            }
        }
        Ok(None)
    };

    // Pass 1: Training regression at each exercise date (only needed if m_ex > 0).
    let mut reg_models: Vec<LsmcBasisModel> = Vec::with_capacity(m_ex);
    if m_ex > 0 {
        let n_train = cfg.train_paths;
        let mut training = zeroed_grid::<TrainingPoint>(m_ex * n_train)?;
        let mut term_pv = vec![0.0_f64; n_train];
        let rng_train = PhiloxRng::new(cfg.seed);
        let mut z_buf = zeroed_grid::<[f64; 4]>(n_steps)?;

        for path_i in 0..n_train {
            let sign = cfg.training_draw(&rng_train, path_i, &mut z_buf);
            let mut st = SvJyMcState::initial(model.params().v0);
            let mut remaining = coupons.iter().copied().peekable();
            let mut cur_e = 0usize;
            for s in 0..n_steps {
                let z = z_buf[s].map(|x| sign * x);
                advance_qe_6state(model, &chol, times[s], times[s + 1], &mut st, z)?;
                let step_i = s + 1;
                // Coupons on an exercise date still belong to the holder.
                while let Some((_, c)) = remaining.next_if(|&(step, _)| step == step_i) {
                    if cur_e > 0 {
                        training[(cur_e - 1) * n_train + path_i].cash += coupon_pv(c, step_i, &st);
                    }
                }
                while cur_e < m_ex && ex_step_idx[cur_e] == step_i {
                    let point = &mut training[cur_e * n_train + path_i];
                    point.state = [st.x_n, st.x_r, st.y_i, st.v];
                    point.discount = event_df(cur_e, st.log_bank)?;
                    cur_e += 1;
                }
            }
            term_pv[path_i] = principal_pv(&st);
        }

        let mut cont_disc = term_pv;
        let mut targets = vec![0.0_f64; n_train];
        let mut extras = vec![0.0_f64; n_train];
        for (k, row) in training.chunks_exact(n_train).enumerate().rev() {
            for (i, point) in row.iter().enumerate() {
                cont_disc[i] += point.cash;
                targets[i] = cont_disc[i] / point.discount;
                extras[i] = point.state[2].exp();
            }
            let fit = LsmcBasisModel::fit(row, &extras, &targets, None)?;
            for (i, point) in row.iter().enumerate() {
                let c_hat = fit.predict(point.state, extras[i])?;
                if let Some(val) = exercise(k, point.state[2], c_hat)? {
                    cont_disc[i] = point.discount * val;
                }
            }
            reg_models.push(fit);
        }
        reg_models.reverse();
    }

    cfg.evaluate(n_steps, 0xA5A5_5A5A_1357_2468, |sign, z_buf| {
        let mut st = SvJyMcState::initial(model.params().v0);
        let mut pv = 0.0_f64;
        let mut remaining = coupons.iter().copied().peekable();
        let mut cur_e = 0usize;
        for s in 0..n_steps {
            let z = z_buf[s].map(|x| sign * x);
            advance_qe_6state(model, &chol, times[s], times[s + 1], &mut st, z)?;
            let step_i = s + 1;
            while let Some((_, c)) = remaining.next_if(|&(step, _)| step == step_i) {
                pv += coupon_pv(c, step_i, &st);
            }
            while cur_e < m_ex && ex_step_idx[cur_e] == step_i {
                let raw = [st.x_n, st.x_r, st.y_i, st.v];
                let c_hat = reg_models[cur_e].predict(raw, st.y_i.exp())?;
                if let Some(val) = exercise(cur_e, st.y_i, c_hat)? {
                    return Ok(pv + event_df(cur_e, st.log_bank)? * val);
                }
                cur_e += 1;
            }
        }
        Ok(pv + principal_pv(&st))
    })
}

/// 2-pass out-of-sample 6-state Smooth-QE LSMC cross-pricer for [`SvJyBermudanYyiisSwaption`].
pub fn price_bermudan_yyiis_swaption_lsmc(
    model: &SvJyModel<f64>,
    swaption: &SvJyBermudanYyiisSwaption<f64>,
    cfg: SvJyLsmcConfig,
) -> SvJyResult<SvJyMcEstimate<f64>> {
    swaption.validate()?;
    let periods = swaption.period_times.len() - 1;
    let pairs = swaption
        .exercise_period_indices
        .iter()
        .try_fold(0usize, |n, &k| n.checked_add(periods - k))
        .ok_or(SvJyInflationError::InvalidGridConfig(
            "YYIIS coefficient count overflow",
        ))?;
    cfg.validate(swaption.exercise_period_indices.len() - 1, pairs)?;
    let ex_times: Vec<f64> = swaption
        .exercise_period_indices
        .iter()
        .map(|&k| swaption.period_times[k])
        .collect();
    let ex_dfs: Vec<f64> = swaption
        .exercise_period_indices
        .iter()
        .map(|&k| swaption.nominal_discounts[k])
        .collect();
    let grid = cfg.exercise_grid(model, &ex_times)?;
    let conv_table = swaption
        .exercise_period_indices
        .iter()
        .map(|&k| yyiis_convexity_row(model, swaption, k))
        .collect::<SvJyResult<Vec<_>>>()?;

    run_bermudan_swaption_lsmc(
        model,
        grid,
        &ex_dfs,
        swaption.notional,
        0x517C_C1B7_2722_0A95,
        cfg,
        |pos, st| {
            let k_idx = swaption.exercise_period_indices[pos];
            let raw = yyiis_swap_value_at(
                model,
                swaption,
                k_idx,
                &conv_table[pos],
                st.x_n,
                st.y_n,
                st.x_r,
                st.y_r,
                st.v,
            )?;
            ensure(
                raw.is_finite(),
                SvJyInflationError::NumericalFailure("non-finite YYIIS LSMC exercise payoff"),
            )?;
            Ok(raw.max(0.0))
        },
    )
}
