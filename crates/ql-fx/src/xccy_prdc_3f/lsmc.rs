//! 2-Pass Out-of-Sample Longstaff-Schwartz Monte Carlo (LSMC) companion engine
//! using counter-based `PhiloxRng` and frozen-policy Danskin `<T: Real>` AD (`Dual`, `Dual2`, `TapeVar`).
//!
//! - **Stage 1 (Primal `f64`)**: Antithetic path generation and standardized ridge-regularized
//!   quadratic continuation regression on $(1, x_d, x_f, y_S, x_d^2, x_f^2, y_S^2, x_d y_S, x_f y_S, x_d x_f)$
//!   (augmented with $(u_a, u_a^2, u_a y_S)$ when both Bermudan callability and TARN are active).
//! - **Stage 2 (Generic `<T: Real>`)**: Independent, non-overlapping antithetic Philox stream
//!   evaluating the frozen Stage-1 exercise policy for unbiased pricing, unbiased pair standard
//!   error, and smooth pathwise Danskin sensitivities.

use crate::TargetRedemptionStyle;
use crate::xccy_prdc_3f::model::{
    XccyHybrid3fModel, XccyMarketCurves, XccyPrdc3fError, merged_knots,
};
use crate::xccy_prdc_3f::{
    CallableTarnPrdcSpec, PrdcKnockoutTiming, PrecomputedSwapCurve, XccyBermudanSwaptionSpec,
    XccyNotionalSpec, constant_domestic_leg_pv_at, constant_foreign_leg_pv_at,
    constant_xccy_swap_pv_at, mtm_domestic_reset_entry_adj, mtm_domestic_reset_period_pv_at,
    mtm_foreign_reset_entry_adj, mtm_foreign_reset_period_pv_at, prdc_period_coupon_fraction,
};
use nalgebra::{DMatrix, DVector};
use ql_ad::{Real, TapeScope};
use ql_math::ou_moments::{decay_moment2, decay_ratio};
use ql_mc::PhiloxRng;

/// Configuration for the 2-pass out-of-sample LSMC companion pricer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LsmcConfig {
    /// Number of Stage-1 regression training paths (must be even and `>= 32`).
    pub stage1_paths: usize,
    /// Number of Stage-2 out-of-sample pricing paths (must be even and `>= 32`).
    pub stage2_paths: usize,
    /// Minimum time substeps per year for SDE integration (`>= 1`; default `12`).
    pub substeps_per_year: usize,
    /// Base Philox counter-RNG seed (Stage 2 uses an independent derived seed).
    pub seed: u64,
    /// Small non-negative ridge regularization on standardized regression features.
    pub ridge_lambda: f64,
}

impl Default for LsmcConfig {
    fn default() -> Self {
        Self {
            stage1_paths: 8_192,
            stage2_paths: 16_384,
            substeps_per_year: 12,
            seed: 42,
            ridge_lambda: 1e-8,
        }
    }
}

impl LsmcConfig {
    fn validate(&self) -> Result<(), XccyPrdc3fError> {
        const MAX_LSMC_PATHS: usize = 500_000;
        const MAX_SUBSTEPS_PER_YEAR: usize = 512;
        if !(32..=MAX_LSMC_PATHS).contains(&self.stage1_paths)
            || self.stage1_paths % 2 != 0
            || !(32..=MAX_LSMC_PATHS).contains(&self.stage2_paths)
            || self.stage2_paths % 2 != 0
        {
            return Err(XccyPrdc3fError::InvalidInput(
                "LSMC requires even stage1_paths and stage2_paths in [32, 500_000]",
            ));
        }
        if !(1..=MAX_SUBSTEPS_PER_YEAR).contains(&self.substeps_per_year) {
            return Err(XccyPrdc3fError::InvalidInput(
                "LSMC requires substeps_per_year in [1, 512]",
            ));
        }
        if !self.ridge_lambda.is_finite() || self.ridge_lambda < 0.0 {
            return Err(XccyPrdc3fError::InvalidInput(
                "LSMC ridge_lambda must be finite and non-negative",
            ));
        }
        Ok(())
    }
}

/// Out-of-sample Stage-2 LSMC pricing report carrying `<T: Real>` frozen-policy Danskin AD lanes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LsmcReport<T: Real = f64> {
    /// Unbiased Stage-2 present value in domestic currency.
    pub npv: T,
    /// Unbiased Stage-2 antithetic-pair Monte Carlo standard error.
    pub std_error: f64,
    /// Number of Stage-1 paths used to train continuation regressions.
    pub stage1_paths: usize,
    /// Number of Stage-2 out-of-sample paths evaluated.
    pub stage2_paths: usize,
    /// Fraction of Stage-2 paths terminated early (called, knocked out, TARN-capped, or exercised).
    pub early_exercise_probability: f64,
}

// =============================================================================
// Precomputed 3F SDE Simulation Schedule
// =============================================================================

struct SimStep<T: Real> {
    t_lo: f64,
    h: f64,
    sqrt_h: f64,
    ed: T,
    bd: T,
    sd_step: T,
    alpha_d: T,
    dphi_d: T,
    ef: T,
    bf: T,
    sf_step: T,
    sf_mid: T,
    alpha_f: T,
    quanto_int_f: T,
    dphi_f: T,
    sig_fx_base: T,
    fwd_lo: T,
}

struct SimSchedule<T: Real> {
    steps: Vec<SimStep<T>>,
    /// Index in `steps` (0..=steps.len()) reached at each requested event time.
    event_step_indices: Vec<usize>,
    /// Precomputed domestic discount factor $P_d(0, t_e)$ at each event time.
    event_pd: Vec<T>,
    /// Precomputed outright forward FX $F(0, t_e)$ at each event time.
    event_fwd: Vec<T>,
    /// Lower-triangular Cholesky factor $L$ of the 3x3 correlation matrix.
    chol: [[T; 3]; 3],
    rho_for_fx: T,
}

impl<T: Real> SimSchedule<T> {
    fn build(
        model: &XccyHybrid3fModel<T>,
        curves: &XccyMarketCurves<'_, T>,
        event_times: &[f64],
        substeps_per_year: usize,
    ) -> Result<Self, XccyPrdc3fError> {
        let cap_t = event_times.last().copied().unwrap_or(0.0);
        let mut knots = merged_knots(
            &[
                event_times,
                &model.sigma_dom.times,
                &model.sigma_for.times,
                &model.sigma_fx.times,
            ],
            cap_t,
        );
        if knots.is_empty() {
            knots.push(0.0);
        }

        const MAX_SIM_STEPS: usize = 4096;
        let mut grid_times = vec![0.0];
        for w in knots.windows(2) {
            let (ta, tb) = (w[0], w[1]);
            let dt = tb - ta;
            if dt <= 1e-14 {
                continue;
            }
            let n_sub = ((dt * substeps_per_year as f64).ceil() as usize).max(1);
            if grid_times.len().saturating_add(n_sub) > MAX_SIM_STEPS + 1 {
                return Err(XccyPrdc3fError::GridLimitExceeded(
                    "LSMC simulation step count exceeds 4096 cap",
                ));
            }
            for s in 1..=n_sub {
                let t = if s == n_sub {
                    tb
                } else {
                    ta + dt * (s as f64 / n_sub as f64)
                };
                grid_times.push(t);
            }
        }
        model.validate_skew_on_times(curves, &grid_times)?;

        let mut event_step_indices = Vec::with_capacity(event_times.len());
        let mut event_pd = Vec::with_capacity(event_times.len());
        let mut event_fwd = Vec::with_capacity(event_times.len());
        let mut search_from = 0usize;
        for &te in event_times {
            let pos = grid_times[search_from..].partition_point(|&tg| tg < te);
            let cand_hi = (search_from + pos).min(grid_times.len() - 1);
            let cand_lo = cand_hi.saturating_sub(1);
            let idx = if (grid_times[cand_lo] - te).abs() <= (grid_times[cand_hi] - te).abs() {
                cand_lo
            } else {
                cand_hi
            };
            if (grid_times[idx] - te).abs() > 1e-10 {
                return Err(XccyPrdc3fError::InvalidInput(
                    "failed to align LSMC event time to simulation grid",
                ));
            }
            search_from = idx;
            event_step_indices.push(idx);
            event_pd.push(curves.domestic_df(te)?);
            event_fwd.push(model.forward_fx(curves, te)?);
        }

        let mut phi_int_d = Vec::with_capacity(grid_times.len());
        let mut phi_int_f = Vec::with_capacity(grid_times.len());
        for &t in &grid_times {
            phi_int_d.push(XccyHybrid3fModel::integrated_convexity_drift(
                model.a_dom,
                &model.sigma_dom,
                t,
            ));
            phi_int_f.push(XccyHybrid3fModel::integrated_convexity_drift(
                model.a_for,
                &model.sigma_for,
                t,
            ));
        }

        let mut steps = Vec::with_capacity(grid_times.len().saturating_sub(1));
        for s in 0..grid_times.len().saturating_sub(1) {
            let t_lo = grid_times[s];
            let t_hi = grid_times[s + 1];
            let h = t_hi - t_lo;
            let sqrt_h = h.sqrt();
            let t_mid = 0.5 * (t_lo + t_hi);

            let sd_mid = model.sigma_dom.value_at(t_mid);
            let sf_mid = model.sigma_for.value_at(t_mid);
            let sig_fx_base = model.sigma_fx.value_at(t_mid);

            let ed = (-model.a_dom * h).exp();
            let bd = XccyHybrid3fModel::hw_b(model.a_dom, h);
            let sd_step = sd_mid * (decay_ratio(model.a_dom * (2.0 * h)) * h).sqrt();
            let alpha_d = sd_mid * decay_moment2(model.a_dom * h) * (h * sqrt_h);

            let ef = (-model.a_for * h).exp();
            let bf = XccyHybrid3fModel::hw_b(model.a_for, h);
            let sf_step = sf_mid * (decay_ratio(model.a_for * (2.0 * h)) * h).sqrt();
            let alpha_f = sf_mid * decay_moment2(model.a_for * h) * (h * sqrt_h);
            let quanto_int_f = decay_moment2(model.a_for * h) * (h * h);

            let fwd_lo = model.forward_fx(curves, t_lo)?;

            steps.push(SimStep {
                t_lo,
                h,
                sqrt_h,
                ed,
                bd,
                sd_step,
                alpha_d,
                dphi_d: phi_int_d[s + 1] - phi_int_d[s],
                ef,
                bf,
                sf_step,
                sf_mid,
                alpha_f,
                quanto_int_f,
                dphi_f: phi_int_f[s + 1] - phi_int_f[s],
                sig_fx_base,
                fwd_lo,
            });
        }

        Ok(Self {
            steps,
            event_step_indices,
            event_pd,
            event_fwd,
            chol: model.cholesky_3x3(),
            rho_for_fx: model.rho_for_fx,
        })
    }

    /// Advances `(xd, xf, ys, i_d)` across step `s` with standard independent normals `eps`.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn advance_step(
        &self,
        model: &XccyHybrid3fModel<T>,
        s: usize,
        eps: [f64; 3],
        xd: &mut T,
        xf: &mut T,
        ys: &mut T,
        i_d: &mut T,
    ) {
        let st = &self.steps[s];
        let zd = self.chol[0][0] * eps[0];
        let zf = self.chol[1][0] * eps[0] + self.chol[1][1] * eps[1];
        let zs = self.chol[2][0] * eps[0] + self.chol[2][1] * eps[1] + self.chol[2][2] * eps[2];

        let spot_lo = st.fwd_lo * ys.exp();
        let sig_s = st.sig_fx_base * model.fx_skew.multiplier(st.t_lo, spot_lo, st.fwd_lo);
        let q_coeff = self.rho_for_fx * st.sf_mid * sig_s;

        let di_d = st.bd * *xd + st.alpha_d * zd + st.dphi_d;
        let di_f = st.bf * *xf - q_coeff * st.quanto_int_f + st.alpha_f * zf + st.dphi_f;

        *xd = st.ed * *xd + st.sd_step * zd;
        *xf = st.ef * *xf - q_coeff * st.bf + st.sf_step * zf;
        *i_d += di_d;
        *ys += di_d - di_f - (sig_s * sig_s) * (0.5 * st.h) + sig_s * (zs * st.sqrt_h);
    }

    /// Primal `f64` advance for Stage-1 training paths (zero AD overhead).
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn advance_step_f64(
        &self,
        model: &XccyHybrid3fModel<T>,
        s: usize,
        eps: [f64; 3],
        xd: &mut f64,
        xf: &mut f64,
        ys: &mut f64,
        i_d: &mut f64,
    ) {
        let st = &self.steps[s];
        let zd = self.chol[0][0].val() * eps[0];
        let zf = self.chol[1][0].val() * eps[0] + self.chol[1][1].val() * eps[1];
        let zs = self.chol[2][0].val() * eps[0]
            + self.chol[2][1].val() * eps[1]
            + self.chol[2][2].val() * eps[2];

        let fwd_lo = st.fwd_lo.val();
        let spot_lo = fwd_lo * ys.exp();
        let mult = model
            .fx_skew
            .multiplier(st.t_lo, T::from_f64(spot_lo), T::from_f64(fwd_lo))
            .val();
        let sig_s = st.sig_fx_base.val() * mult;
        let q_coeff = self.rho_for_fx.val() * st.sf_mid.val() * sig_s;

        let di_d = st.bd.val() * *xd + st.alpha_d.val() * zd + st.dphi_d.val();
        let di_f = st.bf.val() * *xf - q_coeff * st.quanto_int_f.val()
            + st.alpha_f.val() * zf
            + st.dphi_f.val();

        *xd = st.ed.val() * *xd + st.sd_step.val() * zd;
        *xf = st.ef.val() * *xf - q_coeff * st.bf.val() + st.sf_step.val() * zf;
        *i_d += di_d;
        *ys += di_d - di_f - 0.5 * sig_s * sig_s * st.h + sig_s * st.sqrt_h * zs;
    }
}

// =============================================================================
// Standardized Quadratic Continuation Regression (Primal f64)
// =============================================================================

#[derive(Clone, Debug)]
struct QuadRegression {
    has_tarn: bool,
    mean: [f64; 4],
    inv_std: [f64; 4],
    beta: Vec<f64>,
}

impl QuadRegression {
    fn constant(val: f64, has_tarn: bool) -> Self {
        let n_feat = if has_tarn { 13 } else { 10 };
        let mut beta = vec![0.0; n_feat];
        beta[0] = val;
        Self {
            has_tarn,
            mean: [0.0; 4],
            inv_std: [0.0; 4],
            beta,
        }
    }

    #[inline]
    fn features(&self, xd: f64, xf: f64, ys: f64, ua: f64, out: &mut [f64; 13]) -> usize {
        let x0 = (xd - self.mean[0]) * self.inv_std[0];
        let x1 = (xf - self.mean[1]) * self.inv_std[1];
        let x2 = (ys - self.mean[2]) * self.inv_std[2];
        out[0] = 1.0;
        out[1] = x0;
        out[2] = x1;
        out[3] = x2;
        out[4] = x0 * x0;
        out[5] = x1 * x1;
        out[6] = x2 * x2;
        out[7] = x0 * x2;
        out[8] = x1 * x2;
        out[9] = x0 * x1;
        if self.has_tarn {
            let x3 = (ua - self.mean[3]) * self.inv_std[3];
            out[10] = x3;
            out[11] = x3 * x3;
            out[12] = x3 * x2;
            13
        } else {
            10
        }
    }

    #[inline]
    fn eval(&self, xd: f64, xf: f64, ys: f64, ua: f64) -> f64 {
        let mut phi = [0.0; 13];
        let p = self.features(xd, xf, ys, ua, &mut phi);
        let mut acc = 0.0;
        for j in 0..p {
            acc += self.beta[j] * phi[j];
        }
        acc
    }

    fn fit(states: &[[f64; 4]], targets: &[f64], has_tarn: bool, ridge_lambda: f64) -> Self {
        let n = states.len();
        let p = if has_tarn { 13 } else { 10 };
        if n == 0 {
            return Self::constant(0.0, has_tarn);
        }
        let y_mean = targets.iter().sum::<f64>() / (n as f64);
        if n < p + 4 {
            return Self::constant(y_mean, has_tarn);
        }

        let mut mean = [0.0; 4];
        for s in states {
            for d in 0..4 {
                mean[d] += s[d];
            }
        }
        for m in &mut mean {
            *m /= n as f64;
        }
        let mut var = [0.0; 4];
        for s in states {
            for d in 0..4 {
                let diff = s[d] - mean[d];
                var[d] += diff * diff;
            }
        }
        let mut inv_std = [0.0; 4];
        for d in 0..4 {
            let sd = (var[d] / n as f64).sqrt();
            inv_std[d] = if sd > 1e-12 { 1.0 / sd } else { 0.0 };
        }

        let mut reg = Self {
            has_tarn,
            mean,
            inv_std,
            beta: vec![0.0; p],
        };

        let mut xtx = DMatrix::<f64>::zeros(p, p);
        let mut xty = DVector::<f64>::zeros(p);
        let mut phi = [0.0; 13];
        let inv_n = 1.0 / (n as f64);
        for (s, &y) in states.iter().zip(targets.iter()) {
            reg.features(s[0], s[1], s[2], s[3], &mut phi);
            for a in 0..p {
                xty[a] += phi[a] * y;
                for b in a..p {
                    xtx[(a, b)] += phi[a] * phi[b];
                }
            }
        }
        for a in 0..p {
            xty[a] *= inv_n;
            for b in a..p {
                xtx[(a, b)] *= inv_n;
                if a != b {
                    xtx[(b, a)] = xtx[(a, b)];
                }
            }
        }
        let reg_floor = ridge_lambda.max(1e-12);
        for a in 1..p {
            xtx[(a, a)] += reg_floor;
        }
        if let Some(chol) = xtx.clone().cholesky() {
            let sol = chol.solve(&xty);
            if sol.iter().all(|v| v.is_finite()) {
                reg.beta = sol.as_slice().to_vec();
                return reg;
            }
        }
        if let Some(sol) = xtx.lu().solve(&xty)
            && sol.iter().all(|v| v.is_finite())
        {
            reg.beta = sol.as_slice().to_vec();
            return reg;
        }
        Self::constant(y_mean, has_tarn)
    }
}

/// Computes unbiased Stage-2 antithetic-pair mean (`<T: Real>`) and standard error (`f64`).
fn finalize_antithetic_mean_se<T: Real>(pair_avgs: &[T]) -> Result<(T, f64), XccyPrdc3fError> {
    let m = pair_avgs.len();
    if m == 0 {
        return Err(XccyPrdc3fError::InvalidInput("empty LSMC Stage-2 sample"));
    }
    let mut sum = T::zero();
    for &v in pair_avgs {
        sum += v;
    }
    let mean = sum / (m as f64);
    let mean_v = mean.val();
    let var = if m > 1 {
        let ss: f64 = pair_avgs
            .iter()
            .map(|v| {
                let d = v.val() - mean_v;
                d * d
            })
            .sum();
        ss / ((m * (m - 1)) as f64)
    } else {
        0.0
    };
    let se = var.max(0.0).sqrt();
    if !mean.all_lanes_finite() || !se.is_finite() {
        return Err(XccyPrdc3fError::NonFiniteOutput);
    }
    Ok((mean, se))
}

// =============================================================================
// Public Checked 2-Pass LSMC Pricer: Callable / FX-KO / TARN PRDC
// =============================================================================

/// Prices an Issuer-Callable, FX-KO & TARN-Capped PRDC note or swap under the 3-factor
/// cross-currency hybrid model using 2-pass out-of-sample LSMC (`PhiloxRng`) with frozen-policy
/// Danskin `<T: Real>` AD (`Dual`, `Dual2`, `TapeVar`).
pub fn try_price_callable_tarn_prdc_lsmc<T: Real>(
    model: &XccyHybrid3fModel<T>,
    curves: &XccyMarketCurves<'_, T>,
    spec: &CallableTarnPrdcSpec<T>,
    cfg: &LsmcConfig,
) -> Result<LsmcReport<T>, XccyPrdc3fError> {
    TapeScope::rollback_on_err(|| {
        model.validate()?;
        spec.validate()?;
        cfg.validate()?;

        // Immediate TARN knock-out if already accumulated >= target_cap.
        let funding_offset = spec.funding_initial_offset_with_curves(curves)?;
        if let Some(tarn) = spec.tarn
            && tarn.initial_accumulated.val() >= tarn.target_cap.val()
        {
            let par_now = match spec.funding_leg {
                super::PrdcFundingLeg::DomesticFloating { .. } => funding_offset,
                super::PrdcFundingLeg::OutrightNote { .. } => {
                    spec.notional * spec.principal_redemption_fraction()
                }
            };
            let npv = par_now - funding_offset;
            if !npv.all_lanes_finite() {
                return Err(XccyPrdc3fError::NonFiniteOutput);
            }
            return Ok(LsmcReport {
                npv,
                std_error: 0.0,
                stage1_paths: cfg.stage1_paths,
                stage2_paths: cfg.stage2_paths,
                early_exercise_probability: 1.0,
            });
        }
        if cfg
            .stage1_paths
            .checked_mul(spec.periods.len())
            .is_none_or(|c| c > 50_000_000)
        {
            return Err(XccyPrdc3fError::GridLimitExceeded(
                "LSMC Stage-1 state buffer exceeds 50M elements",
            ));
        }

        let pay_times: Vec<f64> = spec.periods.iter().map(|p| p.payment_time).collect();
        let sim = SimSchedule::build(model, curves, &pay_times, cfg.substeps_per_year)?;

        let n_periods = spec.periods.len();
        let has_any_call = spec
            .periods
            .iter()
            .take(n_periods.saturating_sub(1))
            .any(|p| p.call_price.is_some());
        let has_tarn = spec.tarn.is_some();

        let par_frac = spec.principal_redemption_fraction();
        let spread = spec.funding_spread();
        let notional_v = spec.notional.val();
        let ref_fx = spec.effective_reference_fx(model.spot_fx);
        let s0_v = ref_fx.val();
        let par_v = notional_v * par_frac;

        // -----------------------------------------------------------------
        // Stage 1 (Primal f64): Train continuation regressions on call dates
        // -----------------------------------------------------------------
        let mut regressions: Vec<Option<QuadRegression>> = vec![None; n_periods];
        if has_any_call {
            let n1 = cfg.stage1_paths;
            let pairs1 = n1 / 2;
            let rng1 = PhiloxRng::new(cfg.seed);

            // Per-period path storage for Stage-1 backward induction.
            let mut st_xd = vec![vec![0.0_f64; n1]; n_periods];
            let mut st_xf = vec![vec![0.0_f64; n1]; n_periods];
            let mut st_ys = vec![vec![0.0_f64; n1]; n_periods];
            let mut st_ua_after = vec![vec![0.0_f64; n1]; n_periods];
            let mut st_df = vec![vec![0.0_f64; n1]; n_periods];
            // Non-callable cashflow received AT period k (in t_k currency), and whether path survives past k.
            let mut st_cf_at_k = vec![vec![0.0_f64; n1]; n_periods];
            let mut st_survives_after = vec![vec![false; n1]; n_periods];

            for pair in 0..pairs1 {
                for (anti, sign) in [(0usize, 1.0_f64), (1usize, -1.0_f64)] {
                    let pid = 2 * pair + anti;
                    let (mut xd, mut xf, mut ys, mut i_d) = (0.0, 0.0, 0.0, 0.0);
                    let mut step_cursor = 0usize;
                    let mut alive = true;
                    let mut accum = spec.tarn.map_or(0.0, |t| t.initial_accumulated.val());

                    for k in 0..n_periods {
                        let target_step = sim.event_step_indices[k];
                        while step_cursor < target_step {
                            let z4 = rng1.normal4(pair as u64, step_cursor as u32);
                            let eps = [sign * z4[0], sign * z4[1], sign * z4[2]];
                            sim.advance_step_f64(
                                model,
                                step_cursor,
                                eps,
                                &mut xd,
                                &mut xf,
                                &mut ys,
                                &mut i_d,
                            );
                            step_cursor += 1;
                        }
                        let df_k = sim.event_pd[k].val() * (-i_d).exp();
                        st_xd[k][pid] = xd;
                        st_xf[k][pid] = xf;
                        st_ys[k][pid] = ys;
                        st_df[k][pid] = df_k;

                        if !alive {
                            continue;
                        }
                        let period = &spec.periods[k];
                        let spot = sim.event_fwd[k].val() * ys.exp();
                        let spread_cf = notional_v * spread.val() * period.accrual_factor;
                        let hit_ko = period.fx_knockout_barrier.is_some_and(|b| spot >= b.val());

                        if hit_ko && spec.knockout_timing == PrdcKnockoutTiming::PreCoupon {
                            st_cf_at_k[k][pid] = par_v - spread_cf;
                            alive = false;
                            continue;
                        }

                        let raw = period.foreign_gearing.val() * (spot / s0_v)
                            - period.domestic_gearing.val();
                        let cpn = raw.clamp(period.coupon_floor.val(), period.coupon_cap.val())
                            * period.accrual_factor;

                        if let Some(tarn) = spec.tarn {
                            let c_target = tarn.target_cap.val();
                            let room = (c_target - accum).max(0.0);
                            if cpn >= room - 1e-15 {
                                let final_cpn = match tarn.redemption_style {
                                    TargetRedemptionStyle::ExactCap => room,
                                    TargetRedemptionStyle::FullCoupon => cpn,
                                    TargetRedemptionStyle::ZeroKnockout => 0.0,
                                };
                                st_cf_at_k[k][pid] = notional_v * final_cpn - spread_cf + par_v;
                                st_ua_after[k][pid] = 1.0;
                                alive = false;
                                continue;
                            }
                            accum += cpn;
                            st_ua_after[k][pid] = (accum / c_target).clamp(0.0, 1.0);
                        }

                        if hit_ko && spec.knockout_timing == PrdcKnockoutTiming::PostCoupon {
                            st_cf_at_k[k][pid] = notional_v * cpn - spread_cf + par_v;
                            alive = false;
                            continue;
                        }

                        if k + 1 == n_periods {
                            st_cf_at_k[k][pid] = notional_v * cpn - spread_cf + par_v;
                            alive = false;
                        } else {
                            st_cf_at_k[k][pid] = notional_v * cpn - spread_cf;
                            st_survives_after[k][pid] = true;
                        }
                    }
                }
            }

            // Backward induction for issuer Bermudan callability (issuer minimizes bond value).
            // `rem_t0[pid]` holds discounted future value strictly AFTER current period k.
            let mut rem_t0 = vec![0.0_f64; n1];
            let mut reg_states = Vec::with_capacity(n1);
            let mut reg_targets = Vec::with_capacity(n1);
            for k in (0..n_periods).rev() {
                if k + 1 < n_periods
                    && let Some(call_px) = spec.periods[k].call_price
                {
                    let call_v = notional_v * call_px.val();
                    reg_states.clear();
                    reg_targets.clear();
                    for pid in 0..n1 {
                        if st_survives_after[k][pid] {
                            let cont_at_k = rem_t0[pid] / st_df[k][pid];
                            reg_states.push([
                                st_xd[k][pid],
                                st_xf[k][pid],
                                st_ys[k][pid],
                                st_ua_after[k][pid],
                            ]);
                            reg_targets.push(cont_at_k);
                        }
                    }
                    let reg =
                        QuadRegression::fit(&reg_states, &reg_targets, has_tarn, cfg.ridge_lambda);
                    for pid in 0..n1 {
                        if st_survives_after[k][pid] {
                            let c_hat = reg.eval(
                                st_xd[k][pid],
                                st_xf[k][pid],
                                st_ys[k][pid],
                                st_ua_after[k][pid],
                            );
                            if c_hat > call_v {
                                rem_t0[pid] = st_df[k][pid] * call_v;
                            }
                        }
                    }
                    regressions[k] = Some(reg);
                }
                // Add period-k cashflow into remaining value for periods < k.
                for pid in 0..n1 {
                    rem_t0[pid] += st_df[k][pid] * st_cf_at_k[k][pid];
                }
            }
        }

        // -----------------------------------------------------------------
        // Stage 2 (Generic <T: Real>): Out-of-Sample Frozen-Policy Valuation
        // -----------------------------------------------------------------
        let n2 = cfg.stage2_paths;
        let pairs2 = n2 / 2;
        let rng2 = PhiloxRng::new(cfg.seed ^ 0x9E37_79B9_7F4A_7C15);
        let mut pair_avgs = Vec::with_capacity(pairs2);
        let mut early_terminations = 0usize;
        let par_t = spec.notional * par_frac;

        for pair in 0..pairs2 {
            let mut pair_sum = T::zero();
            for sign in [1.0_f64, -1.0_f64] {
                let (mut xd, mut xf, mut ys, mut i_d) =
                    (T::zero(), T::zero(), T::zero(), T::zero());
                let mut step_cursor = 0usize;
                let mut accum = spec.tarn.map_or(T::zero(), |t| t.initial_accumulated);
                let mut path_pv = T::zero();

                for k in 0..n_periods {
                    let target_step = sim.event_step_indices[k];
                    while step_cursor < target_step {
                        let z4 = rng2.normal4(pair as u64, step_cursor as u32);
                        let eps = [sign * z4[0], sign * z4[1], sign * z4[2]];
                        sim.advance_step(
                            model,
                            step_cursor,
                            eps,
                            &mut xd,
                            &mut xf,
                            &mut ys,
                            &mut i_d,
                        );
                        step_cursor += 1;
                    }

                    let period = &spec.periods[k];
                    let df_k = sim.event_pd[k] * (-i_d).exp();
                    let spot = sim.event_fwd[k] * ys.exp();
                    let spread_cf = spec.notional * spread * period.accrual_factor;

                    let hit_ko = period
                        .fx_knockout_barrier
                        .is_some_and(|b| spot.val() >= b.val());
                    if hit_ko && spec.knockout_timing == PrdcKnockoutTiming::PreCoupon {
                        path_pv += df_k * (par_t - spread_cf);
                        if k + 1 < n_periods {
                            early_terminations += 1;
                        }
                        break;
                    }

                    let cpn = prdc_period_coupon_fraction(period, spot, ref_fx);

                    if let Some(tarn) = spec.tarn {
                        let room = tarn.target_cap - accum;
                        if cpn.val() >= room.val() - 1e-15 {
                            let final_cpn = match tarn.redemption_style {
                                TargetRedemptionStyle::ExactCap => room.max_val(T::zero()),
                                TargetRedemptionStyle::FullCoupon => cpn,
                                TargetRedemptionStyle::ZeroKnockout => T::zero(),
                            };
                            path_pv += df_k * (spec.notional * final_cpn - spread_cf + par_t);
                            if k + 1 < n_periods {
                                early_terminations += 1;
                            }
                            break;
                        }
                        accum += cpn;
                    }

                    if hit_ko && spec.knockout_timing == PrdcKnockoutTiming::PostCoupon {
                        path_pv += df_k * (spec.notional * cpn - spread_cf + par_t);
                        if k + 1 < n_periods {
                            early_terminations += 1;
                        }
                        break;
                    }

                    if k + 1 == n_periods {
                        path_pv += df_k * (spec.notional * cpn - spread_cf + par_t);
                        break;
                    }

                    path_pv += df_k * (spec.notional * cpn - spread_cf);

                    if let Some(call_px) = period.call_price
                        && let Some(ref reg) = regressions[k]
                    {
                        let ua_v = spec
                            .tarn
                            .map_or(0.0, |t| (accum.val() / t.target_cap.val()).clamp(0.0, 1.0));
                        let c_hat = reg.eval(xd.val(), xf.val(), ys.val(), ua_v);
                        if c_hat > notional_v * call_px.val() {
                            path_pv += df_k * (spec.notional * call_px);
                            early_terminations += 1;
                            break;
                        }
                    }
                }
                pair_sum += path_pv;
            }
            pair_avgs.push(pair_sum * 0.5);
        }

        let (raw_npv, std_error) = finalize_antithetic_mean_se(&pair_avgs)?;
        let npv = raw_npv - funding_offset;
        if !npv.all_lanes_finite() {
            return Err(XccyPrdc3fError::NonFiniteOutput);
        }
        Ok(LsmcReport {
            npv,
            std_error,
            stage1_paths: cfg.stage1_paths,
            stage2_paths: cfg.stage2_paths,
            early_exercise_probability: early_terminations as f64 / n2 as f64,
        })
    })
}

// =============================================================================
// Public Checked 2-Pass LSMC Pricer: Constant-Notional & MtM XCCY Bermudan Swaption
// =============================================================================

/// Prices a Constant-Notional or MtM FX-Resetting Cross-Currency Bermudan Swaption under the
/// 3-factor cross-currency hybrid model using 2-pass out-of-sample LSMC (`PhiloxRng`) with
/// frozen-policy Danskin `<T: Real>` AD (`Dual`, `Dual2`, `TapeVar`).
pub fn try_price_xccy_bermudan_swaption_lsmc<T: Real>(
    model: &XccyHybrid3fModel<T>,
    curves: &XccyMarketCurves<'_, T>,
    spec: &XccyBermudanSwaptionSpec<T>,
    cfg: &LsmcConfig,
) -> Result<LsmcReport<T>, XccyPrdc3fError> {
    TapeScope::rollback_on_err(|| {
        model.validate()?;
        spec.validate()?;
        cfg.validate()?;

        let pre = PrecomputedSwapCurve::build(spec, model, curves)?;
        let is_mtm = !matches!(spec.notional, XccyNotionalSpec::Constant { .. });
        let m_periods = spec.periods.len();
        let ex_indices = &spec.exercise_period_indices;
        let n_ex = ex_indices.len();
        let dir_sign = spec.direction.sign();

        // Event times on which states are read:
        // - Constant notional: only the exercise dates t_{k_e}.
        // - MtM notional: all period start dates t_0..t_{M-1} (to accumulate MtM resetting leg).
        let event_times: Vec<f64> = if is_mtm {
            spec.periods.iter().map(|p| p.start_time).collect()
        } else {
            ex_indices
                .iter()
                .map(|&k| spec.periods[k].start_time)
                .collect()
        };
        let sim = SimSchedule::build(model, curves, &event_times, cfg.substeps_per_year)?;

        // -----------------------------------------------------------------
        // Stage 1 (Primal f64): Train exercise/continuation boundary
        // -----------------------------------------------------------------
        let mut regressions: Vec<Option<QuadRegression>> = vec![None; n_ex];
        let need_stage1 = is_mtm || n_ex > 1;
        if need_stage1 {
            let n1 = cfg.stage1_paths;
            let pairs1 = n1 / 2;
            let rng1 = PhiloxRng::new(cfg.seed);

            let n_ev = event_times.len();
            let mut ev_xd = vec![vec![0.0_f64; n1]; n_ev];
            let mut ev_xf = vec![vec![0.0_f64; n1]; n_ev];
            let mut ev_ys = vec![vec![0.0_f64; n1]; n_ev];
            let mut ev_df = vec![vec![0.0_f64; n1]; n_ev];

            for pair in 0..pairs1 {
                for (anti, sign) in [(0usize, 1.0_f64), (1usize, -1.0_f64)] {
                    let pid = 2 * pair + anti;
                    let (mut xd, mut xf, mut ys, mut i_d) = (0.0, 0.0, 0.0, 0.0);
                    let mut step_cursor = 0usize;
                    for ev in 0..n_ev {
                        let target_step = sim.event_step_indices[ev];
                        while step_cursor < target_step {
                            let z4 = rng1.normal4(pair as u64, step_cursor as u32);
                            let eps = [sign * z4[0], sign * z4[1], sign * z4[2]];
                            sim.advance_step_f64(
                                model,
                                step_cursor,
                                eps,
                                &mut xd,
                                &mut xf,
                                &mut ys,
                                &mut i_d,
                            );
                            step_cursor += 1;
                        }
                        ev_xd[ev][pid] = xd;
                        ev_xf[ev][pid] = xf;
                        ev_ys[ev][pid] = ys;
                        ev_df[ev][pid] = sim.event_pd[ev].val() * (-i_d).exp();
                    }
                }
            }

            let mut reg_states = Vec::with_capacity(n1);
            let mut reg_targets = Vec::with_capacity(n1);

            if !is_mtm {
                // Constant notional: exact analytical exercise value at each exercise date e.
                let mut ex_vals = vec![vec![0.0_f64; n1]; n_ex];
                for e in 0..n_ex {
                    let k = ex_indices[e];
                    let fwd_k = sim.event_fwd[e].val();
                    for pid in 0..n1 {
                        let spot = fwd_k * ev_ys[e][pid].exp();
                        let pv = constant_xccy_swap_pv_at(
                            spec,
                            model,
                            &pre,
                            k,
                            T::from_f64(ev_xd[e][pid]),
                            T::from_f64(ev_xf[e][pid]),
                            T::from_f64(spot),
                        )
                        .val();
                        ex_vals[e][pid] = dir_sign * pv;
                    }
                }
                let mut future_pv_t0 = vec![0.0_f64; n1];
                let last_e = n_ex - 1;
                for pid in 0..n1 {
                    future_pv_t0[pid] = ev_df[last_e][pid] * ex_vals[last_e][pid].max(0.0);
                }
                for e in (0..last_e).rev() {
                    reg_states.clear();
                    reg_targets.clear();
                    // Prefer ITM regression (Longstaff-Schwartz); fallback to all paths if too few ITM.
                    let itm_count = ex_vals[e].iter().filter(|&&v| v > 0.0).count();
                    let use_itm_only = itm_count >= 40;
                    for pid in 0..n1 {
                        if !use_itm_only || ex_vals[e][pid] > 0.0 {
                            reg_states.push([ev_xd[e][pid], ev_xf[e][pid], ev_ys[e][pid], 0.0]);
                            reg_targets.push(future_pv_t0[pid] / ev_df[e][pid]);
                        }
                    }
                    let reg =
                        QuadRegression::fit(&reg_states, &reg_targets, false, cfg.ridge_lambda);
                    for pid in 0..n1 {
                        if ex_vals[e][pid] > 0.0 {
                            let c_hat = reg.eval(ev_xd[e][pid], ev_xf[e][pid], ev_ys[e][pid], 0.0);
                            if ex_vals[e][pid] >= c_hat {
                                future_pv_t0[pid] = ev_df[e][pid] * ex_vals[e][pid];
                            }
                        }
                    }
                    regressions[e] = Some(reg);
                }
            } else {
                // MtM FX-resetting notional: compute pathwise realized future discounted MtM leg
                // and regress (Cont - Ex) on Markov state (xd, xf, ys) for zero-foresight decisions.
                let mut mtm_rem_t0 = vec![vec![0.0_f64; n1]; m_periods];
                for j in (0..m_periods).rev() {
                    let fwd_j = sim.event_fwd[j].val();
                    for pid in 0..n1 {
                        let cf_j = match spec.notional {
                            XccyNotionalSpec::MtmForeignReset { domestic_notional } => {
                                mtm_foreign_reset_period_pv_at(
                                    spec,
                                    model,
                                    &pre,
                                    j,
                                    domestic_notional,
                                    T::from_f64(ev_xf[j][pid]),
                                )
                                .val()
                            }
                            XccyNotionalSpec::MtmDomesticReset { foreign_notional } => {
                                let spot = fwd_j * ev_ys[j][pid].exp();
                                mtm_domestic_reset_period_pv_at(
                                    spec,
                                    model,
                                    &pre,
                                    j,
                                    foreign_notional,
                                    T::from_f64(ev_xd[j][pid]),
                                    T::from_f64(spot),
                                )
                                .val()
                            }
                            XccyNotionalSpec::Constant { .. } => 0.0,
                        };
                        let next_sum = if j + 1 < m_periods {
                            mtm_rem_t0[j + 1][pid]
                        } else {
                            0.0
                        };
                        mtm_rem_t0[j][pid] = next_sum + ev_df[j][pid] * cf_j;
                    }
                }

                let mut future_pv_t0 = vec![0.0_f64; n1];
                for e in (0..n_ex).rev() {
                    let k = ex_indices[e];
                    let fwd_k = sim.event_fwd[k].val();
                    reg_states.clear();
                    reg_targets.clear();
                    let mut y_ex_t0 = vec![0.0_f64; n1];
                    for pid in 0..n1 {
                        let df_k = ev_df[k][pid];
                        let swap_t0 = match spec.notional {
                            XccyNotionalSpec::MtmForeignReset { domestic_notional } => {
                                let v_dom = constant_domestic_leg_pv_at(
                                    spec,
                                    model,
                                    &pre,
                                    k,
                                    domestic_notional,
                                    T::from_f64(ev_xd[k][pid]),
                                )
                                .val();
                                let adj_for =
                                    mtm_foreign_reset_entry_adj(spec, domestic_notional).val();
                                df_k * v_dom - (mtm_rem_t0[k][pid] + df_k * adj_for)
                            }
                            XccyNotionalSpec::MtmDomesticReset { foreign_notional } => {
                                let spot = fwd_k * ev_ys[k][pid].exp();
                                let v_for = constant_foreign_leg_pv_at(
                                    spec,
                                    model,
                                    &pre,
                                    k,
                                    foreign_notional,
                                    T::from_f64(ev_xf[k][pid]),
                                    T::from_f64(spot),
                                )
                                .val();
                                let adj_dom = mtm_domestic_reset_entry_adj(
                                    spec,
                                    foreign_notional,
                                    T::from_f64(spot),
                                )
                                .val();
                                (mtm_rem_t0[k][pid] + df_k * adj_dom) - df_k * v_for
                            }
                            XccyNotionalSpec::Constant { .. } => 0.0,
                        };
                        let ex_t0 = dir_sign * swap_t0;
                        y_ex_t0[pid] = ex_t0;
                        reg_states.push([ev_xd[k][pid], ev_xf[k][pid], ev_ys[k][pid], 0.0]);
                        reg_targets.push((future_pv_t0[pid] - ex_t0) / df_k);
                    }
                    let reg =
                        QuadRegression::fit(&reg_states, &reg_targets, false, cfg.ridge_lambda);
                    for pid in 0..n1 {
                        let g_hat = reg.eval(ev_xd[k][pid], ev_xf[k][pid], ev_ys[k][pid], 0.0);
                        if g_hat < 0.0 {
                            future_pv_t0[pid] = y_ex_t0[pid];
                        }
                    }
                    regressions[e] = Some(reg);
                }
            }
        }

        // -----------------------------------------------------------------
        // Stage 2 (Generic <T: Real>): Out-of-Sample Frozen-Policy Valuation
        // -----------------------------------------------------------------
        let n2 = cfg.stage2_paths;
        let pairs2 = n2 / 2;
        let rng2 = PhiloxRng::new(cfg.seed ^ 0x517C_C1B7_2722_0A95);
        let mut pair_avgs = Vec::with_capacity(pairs2);
        let mut exercised_count = 0usize;
        let n_ev = event_times.len();

        let mut path_xd = vec![T::zero(); n_ev];
        let mut path_xf = vec![T::zero(); n_ev];
        let mut path_ys = vec![T::zero(); n_ev];
        let mut path_df = vec![T::zero(); n_ev];

        for pair in 0..pairs2 {
            let mut pair_sum = T::zero();
            for sign in [1.0_f64, -1.0_f64] {
                let (mut xd, mut xf, mut ys, mut i_d) =
                    (T::zero(), T::zero(), T::zero(), T::zero());
                let mut step_cursor = 0usize;
                for ev in 0..n_ev {
                    let target_step = sim.event_step_indices[ev];
                    while step_cursor < target_step {
                        let z4 = rng2.normal4(pair as u64, step_cursor as u32);
                        let eps = [sign * z4[0], sign * z4[1], sign * z4[2]];
                        sim.advance_step(
                            model,
                            step_cursor,
                            eps,
                            &mut xd,
                            &mut xf,
                            &mut ys,
                            &mut i_d,
                        );
                        step_cursor += 1;
                    }
                    path_xd[ev] = xd;
                    path_xf[ev] = xf;
                    path_ys[ev] = ys;
                    path_df[ev] = sim.event_pd[ev] * (-i_d).exp();
                }

                let mut path_pv = T::zero();
                if !is_mtm {
                    for e in 0..n_ex {
                        let k = ex_indices[e];
                        let spot = sim.event_fwd[e] * path_ys[e].exp();
                        let ex = constant_xccy_swap_pv_at(
                            spec, model, &pre, k, path_xd[e], path_xf[e], spot,
                        ) * dir_sign;
                        let do_ex = if e + 1 == n_ex {
                            ex.val() > 0.0
                        } else if let Some(ref reg) = regressions[e] {
                            ex.val() > 0.0
                                && ex.val()
                                    >= reg.eval(
                                        path_xd[e].val(),
                                        path_xf[e].val(),
                                        path_ys[e].val(),
                                        0.0,
                                    )
                        } else {
                            ex.val() > 0.0
                        };
                        if do_ex {
                            path_pv = path_df[e] * ex;
                            exercised_count += 1;
                            break;
                        }
                    }
                } else {
                    // Find frozen-policy exercise date e first, then evaluate only the suffix cashflows!
                    let mut chosen_k: Option<usize> = None;
                    for (e, &k) in ex_indices.iter().enumerate() {
                        if let Some(ref reg) = regressions[e] {
                            let g_hat =
                                reg.eval(path_xd[k].val(), path_xf[k].val(), path_ys[k].val(), 0.0);
                            if g_hat < 0.0 {
                                chosen_k = Some(k);
                                break;
                            }
                        }
                    }
                    if let Some(k) = chosen_k {
                        exercised_count += 1;
                        let mut mtm_sum_t0 = T::zero();
                        for j in k..m_periods {
                            let cf_j = match spec.notional {
                                XccyNotionalSpec::MtmForeignReset { domestic_notional } => {
                                    mtm_foreign_reset_period_pv_at(
                                        spec,
                                        model,
                                        &pre,
                                        j,
                                        domestic_notional,
                                        path_xf[j],
                                    )
                                }
                                XccyNotionalSpec::MtmDomesticReset { foreign_notional } => {
                                    let spot = sim.event_fwd[j] * path_ys[j].exp();
                                    mtm_domestic_reset_period_pv_at(
                                        spec,
                                        model,
                                        &pre,
                                        j,
                                        foreign_notional,
                                        path_xd[j],
                                        spot,
                                    )
                                }
                                XccyNotionalSpec::Constant { .. } => T::zero(),
                            };
                            mtm_sum_t0 += path_df[j] * cf_j;
                        }
                        let df_k = path_df[k];
                        let swap_t0 = match spec.notional {
                            XccyNotionalSpec::MtmForeignReset { domestic_notional } => {
                                let v_dom = constant_domestic_leg_pv_at(
                                    spec,
                                    model,
                                    &pre,
                                    k,
                                    domestic_notional,
                                    path_xd[k],
                                );
                                let adj_for = mtm_foreign_reset_entry_adj(spec, domestic_notional);
                                df_k * v_dom - (mtm_sum_t0 + df_k * adj_for)
                            }
                            XccyNotionalSpec::MtmDomesticReset { foreign_notional } => {
                                let spot = sim.event_fwd[k] * path_ys[k].exp();
                                let v_for = constant_foreign_leg_pv_at(
                                    spec,
                                    model,
                                    &pre,
                                    k,
                                    foreign_notional,
                                    path_xf[k],
                                    spot,
                                );
                                let adj_dom =
                                    mtm_domestic_reset_entry_adj(spec, foreign_notional, spot);
                                (mtm_sum_t0 + df_k * adj_dom) - df_k * v_for
                            }
                            XccyNotionalSpec::Constant { .. } => T::zero(),
                        };
                        path_pv = swap_t0 * dir_sign;
                    }
                }
                pair_sum += path_pv;
            }
            pair_avgs.push(pair_sum * 0.5);
        }

        let (npv, std_error) = finalize_antithetic_mean_se(&pair_avgs)?;
        Ok(LsmcReport {
            npv,
            std_error,
            stage1_paths: cfg.stage1_paths,
            stage2_paths: cfg.stage2_paths,
            early_exercise_probability: exercised_count as f64 / n2 as f64,
        })
    })
}
