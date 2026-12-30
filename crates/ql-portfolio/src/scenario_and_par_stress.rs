//! OREAnalytics-aligned Historical Scenario Generation (`historicalscenariogenerator.hpp`)
//! and Par-to-Zero Stress Scenario Conversion (`parstressscenarioconverter.hpp`).

use ql_ad::{Dual, Dual2, Jet2Term, Real, ScaledJetCoeff, TapeScope};
use ql_credit::SurvivalProbabilityCurve;
use ql_curves::{
    DiscountCurve, GlobalBootstrapOptions, MultiCurveHelper, MultiCurveJet2Evaluator,
    YieldTermStructure,
};
use ql_math::scaled_math::{frexp, log_ratio, scalbn};
use ql_time::Date;
use std::collections::BTreeMap;
use std::sync::Arc;
use thiserror::Error;

use crate::{
    BookMarks, CreditZeroPillarKind, CustomMultiCurveHelperBuilder, CustomParRateEvaluator,
    CustomParStressDescriptor, MultiCurveGroupSpec, MultiCurveInstrument, MultiCurveMarketSnapshot,
    MultiCurvePortfolioDag, MultiCurvePortfolioError, MultiCurveTrade, ParCdsInstrument,
    ParCurveInstrument, ParJacobianRegularization, ParSensitivityError, PnlExplainEngine,
    PnlExplainError, RiskFactorLayout, ZeroToParConverter, apply_hazard_shifts_to_credit_curve,
    apply_zero_shifts_to_curves, build_custom_helper, canonical_f64_bits,
    custom_builder_par_metadata, snapshot_factor_vector, sort_and_measure_tail,
};

/// Errors produced by [`HistoricalScenarioGenerator`] and [`ParStressScenarioConverter`].
#[derive(Debug, Clone, PartialEq, Error)]
pub enum ScenarioStressError {
    #[error("requires at least {0} dated snapshots, got {1}")]
    InsufficientHistory(usize, usize),
    #[error("dates must be strictly increasing at {0}: {1} >= {2}")]
    UnsortedDates(usize, Date, Date),
    #[error("positive value required for {0:?} in {1} (got {2})")]
    NonPositiveValue(ScenarioReturnKind, &'static str, f64),
    #[error("invalid input: {0}")]
    InvalidInput(String),
    #[error("exact re-bootstrap failed for {0}: {1} (residual={2:e})")]
    BootstrapFailed(String, String, f64),
    #[error(transparent)]
    ParSensitivity(#[from] ParSensitivityError),
    #[error(transparent)]
    Portfolio(#[from] MultiCurvePortfolioError),
    #[error(transparent)]
    PnlExplain(#[from] PnlExplainError),
    #[error("credit error: {0}")]
    Credit(String),
}

fn inv(msg: impl Into<String>) -> ScenarioStressError {
    ScenarioStressError::InvalidInput(msg.into())
}

fn req_pos(
    value: f64,
    kind: ScenarioReturnKind,
    ctx: &'static str,
) -> Result<(), ScenarioStressError> {
    (value > 0.0)
        .then_some(())
        .ok_or(ScenarioStressError::NonPositiveValue(kind, ctx, value))
}

// --- Part 1: HistoricalScenarioGenerator ---

/// Return transformation applied between historical observation dates and onto the base market.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ScenarioReturnKind {
    Absolute,
    Relative,
    Log,
}

/// Holding-period window extraction mode over sorted historical dates.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum WindowOverlapMode {
    #[default]
    Overlapping,
    NonOverlapping,
}

/// Per-factor-class [`ScenarioReturnKind`] mapping matching [`RiskFactorLayout`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScenarioReturnConfig {
    pub ir_curves: ScenarioReturnKind,
    pub fx_spots: ScenarioReturnKind,
    pub eq_spots: ScenarioReturnKind,
    pub ir_lgm_alphas: ScenarioReturnKind,
    pub fx_vols: ScenarioReturnKind,
    pub eq_vols: ScenarioReturnKind,
    pub correlations: ScenarioReturnKind,
}

impl Default for ScenarioReturnConfig {
    fn default() -> Self {
        Self {
            ir_curves: ScenarioReturnKind::Absolute,
            correlations: ScenarioReturnKind::Absolute,
            ..Self::uniform(ScenarioReturnKind::Relative)
        }
    }
}

impl ScenarioReturnConfig {
    pub fn uniform(k: ScenarioReturnKind) -> Self {
        Self {
            ir_curves: k,
            fx_spots: k,
            eq_spots: k,
            ir_lgm_alphas: k,
            fx_vols: k,
            eq_vols: k,
            correlations: k,
        }
    }

    pub fn return_kind_for_factor(&self, l: &RiskFactorLayout, i: usize) -> ScenarioReturnKind {
        match i {
            x if x < l.total_curve_quotes => self.ir_curves,
            x if x < l.eq_spot_offset => self.fx_spots,
            x if x < l.ir_lgm_alpha_offset => self.eq_spots,
            x if x < l.fx_vol_offset => self.ir_lgm_alphas,
            x if x < l.eq_vol_offset => self.fx_vols,
            x if x < l.correlation_offset => self.eq_vols,
            _ => self.correlations,
        }
    }
}

/// Configuration for [`HistoricalScenarioGenerator`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HistoricalScenarioConfig {
    pub mpor_steps: usize,
    pub overlap_mode: WindowOverlapMode,
    pub return_config: ScenarioReturnConfig,
    /// Optional Hull–White EWMA decay $\lambda \in (0, 1)$ scaling shocks by $\hat{\sigma}_{\text{current}} / \hat{\sigma}_t$.
    pub ewma_lambda: Option<f64>,
    pub clamp_correlations: bool,
}

impl Default for HistoricalScenarioConfig {
    fn default() -> Self {
        Self {
            mpor_steps: 1,
            overlap_mode: WindowOverlapMode::Overlapping,
            return_config: ScenarioReturnConfig::default(),
            ewma_lambda: None,
            clamp_correlations: true,
        }
    }
}

#[derive(Clone, Debug)]
pub struct DatedMarketSnapshot {
    pub date: Date,
    pub snapshot: MultiCurveMarketSnapshot,
}

#[derive(Clone, Debug)]
pub struct GeneratedHistoricalScenario {
    pub scenario_index: usize,
    pub start_date: Date,
    pub end_date: Date,
    pub snapshot: MultiCurveMarketSnapshot,
    pub raw_returns: Vec<f64>,
    pub vol_scalings: Vec<f64>,
    pub factor_shifts: Vec<f64>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HistoricalScenarioPnlRow {
    pub scenario_index: usize,
    pub start_date: Date,
    pub end_date: Date,
    pub scenario_npv: f64,
    pub full_reval_pnl: f64,
    pub first_order_delta_pnl: f64,
    pub second_order_gamma_pnl: f64,
    pub taylor_pnl: f64,
    pub approximation_error: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TaylorApproximationDiagnostics {
    pub max_abs_error: f64,
    pub mean_abs_error: f64,
    pub rmse: f64,
    pub relative_rmse: Option<f64>,
    pub correlation: Option<f64>,
    pub var_error: f64,
    pub es_error: f64,
    pub max_error_scenario_index: usize,
    pub max_abs_delta_only_error: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct HistoricalSimulationReport {
    pub confidence: f64,
    pub base_npv: f64,
    pub hs_var: f64,
    pub hs_es: f64,
    pub taylor_var: f64,
    pub taylor_es: f64,
    pub scenarios: Vec<HistoricalScenarioPnlRow>,
    pub worst_scenarios: Vec<HistoricalScenarioPnlRow>,
    pub diagnostics: TaylorApproximationDiagnostics,
}

/// Generic `<T: Real>` historical return transform wrapped in [`TapeScope::rollback_on_err`].
pub fn try_historical_return<T: Real>(
    v_start: T,
    v_end: T,
    kind: ScenarioReturnKind,
) -> Result<T, ScenarioStressError> {
    TapeScope::rollback_on_err(|| {
        if !(v_start.all_lanes_finite() && v_end.all_lanes_finite()) {
            return Err(inv("non-finite historical values"));
        }
        if kind != ScenarioReturnKind::Absolute {
            req_pos(v_start.val(), kind, "historical start")?;
            req_pos(v_end.val(), kind, "historical end")?;
        }
        let r = match kind {
            ScenarioReturnKind::Absolute => v_end - v_start,
            ScenarioReturnKind::Relative
                if (v_end.val() - v_start.val()).abs() <= 0.5 * v_start.val() =>
            {
                (v_end - v_start) / v_start
            }
            ScenarioReturnKind::Relative => v_end / v_start - T::one(),
            ScenarioReturnKind::Log => log_ratio(v_end, v_start),
        };
        r.all_lanes_finite()
            .then_some(r)
            .ok_or_else(|| inv("non-finite return"))
    })
}

/// Generic `<T: Real>` application of a volatility-scaled return onto `base`,
/// wrapped in [`TapeScope::rollback_on_err`].
pub fn try_apply_historical_return<T: Real>(
    base: T,
    raw_return: T,
    vol_scale: T,
    kind: ScenarioReturnKind,
) -> Result<T, ScenarioStressError> {
    TapeScope::rollback_on_err(|| {
        if !(base.all_lanes_finite()
            && raw_return.all_lanes_finite()
            && vol_scale.all_lanes_finite())
            || vol_scale.val() < 0.0
        {
            return Err(inv("invalid apply_historical_return inputs"));
        }
        if kind != ScenarioReturnKind::Absolute {
            req_pos(base.val(), kind, "base quote")?;
        }
        let out = match kind {
            ScenarioReturnKind::Absolute => raw_return.mul_add(vol_scale, base),
            ScenarioReturnKind::Relative => {
                req_pos(
                    raw_return.val().mul_add(vol_scale.val(), 1.),
                    kind,
                    "scaled relative multiplier",
                )?;
                let one = ScaledJetCoeff::from_f64(1.);
                T::sum_products(&[
                    (one, [base, T::one(), T::one()]),
                    (one, [base, raw_return, vol_scale]),
                ])
            }
            ScenarioReturnKind::Log => {
                let s = raw_return * vol_scale;
                if s.val().abs() < 0.5 {
                    base.mul_add(s.exp_m1(), base)
                } else if (f64::MIN_POSITIVE.ln()..=f64::MAX.ln()).contains(&s.val()) {
                    base * s.exp()
                } else {
                    (base.ln() + s).exp()
                }
            }
        };
        if !out.all_lanes_finite() {
            return Err(inv("non-finite generated quote"));
        }
        if kind != ScenarioReturnKind::Absolute {
            req_pos(out.val(), kind, "generated quote")?;
        }
        Ok(out)
    })
}

/// Volatility node with independent primal and derivative binary exponents:
/// `sigma = 2^{e_p} * val.val()` (`val.val() in [0.5, 1.0)` when positive) and
/// `d(sigma) = 2^{e_d} * d(val)`, `d^2(sigma) = 2^{e_d} * d^2(val)`.
#[derive(Clone, Copy)]
struct ExpVol<T> {
    val: T,
    e_p: i32,
    e_d: i32,
}

/// Scale-safe RMS `sqrt((1/k) * sum_i x_i^2)` normalized directly by its raw slice maximum
/// so tiny burn-in slices never underflow against later spikes.
fn rms_exp<T: Real>(xs: &[T], raw_max: f64) -> (ExpVol<T>, Option<(usize, f64, f64)>) {
    let k = xs.len();
    if k == 0 || raw_max == 0.0 {
        return (
            ExpVol {
                val: T::zero(),
                e_p: 0,
                e_d: 0,
            },
            None,
        );
    }
    let (s_max, e_max) = frexp(raw_max);
    let k_f = k as f64;
    let mut sum_w2 = 0.0_f64;
    let mut nz_count = 0usize;
    let mut nz_idx = 0usize;
    for (i, x) in xs.iter().enumerate() {
        let v = x.val();
        if v != 0.0 {
            let w = v / raw_max;
            sum_w2 += w * w;
            nz_count += 1;
            nz_idx = i;
        }
    }
    let norm_w = sum_w2.sqrt();
    let inv_sqrt_k = 1.0 / k_f.sqrt();
    let r_raw = s_max * norm_w * inv_sqrt_k;
    let (m_0, ex_r) = frexp(r_raw);
    let e_p0 = e_max + ex_r;

    if nz_count == 1 {
        let v_p = xs[nz_idx].val();
        let sign = v_p.signum();
        let g = sign * inv_sqrt_k;
        let mut out = T::from_f64(m_0);
        if xs[nz_idx].has_nonzero_derivative_lanes() {
            out += (xs[nz_idx] - v_p) * g;
        }
        if T::needs_second_order() {
            let half_inv_k_sigma =
                ScaledJetCoeff::from_f64(0.5 / (k_f * m_0)).scale_exp2(-i64::from(e_p0));
            let mut quad_terms: Vec<(ScaledJetCoeff, [T; 2])> = Vec::new();
            for (i, &x) in xs.iter().enumerate() {
                if i != nz_idx && x.has_nonzero_derivative_lanes() {
                    quad_terms.push((half_inv_k_sigma, [x, x]));
                }
            }
            if !quad_terms.is_empty() {
                out += ql_ad::sum_products(&quad_terms);
            }
        }
        return (
            ExpVol {
                val: out,
                e_p: e_p0,
                e_d: 0,
            },
            Some((nz_idx, sign, inv_sqrt_k)),
        );
    }

    let unit_dir = |v: f64| -> f64 {
        let (mv, ev) = frexp(v);
        scalbn((mv / s_max) / norm_w, ev - e_max)
    };

    let mut out = T::from_f64(m_0);
    let mut p_par = T::zero();
    let mut any_nz_active = false;
    for &x in xs {
        let v = x.val();
        if v != 0.0 && x.has_nonzero_derivative_lanes() {
            let e_i = unit_dir(v);
            if e_i != 0.0 {
                let proj = (x - v) * e_i;
                out += proj * inv_sqrt_k;
                if T::needs_second_order() {
                    p_par += proj;
                    any_nz_active = true;
                }
            }
        }
    }
    if T::needs_second_order() {
        let half_inv_k_sigma =
            ScaledJetCoeff::from_f64(0.5 / (k_f * m_0)).scale_exp2(-i64::from(e_p0));
        let mut quad_terms: Vec<(ScaledJetCoeff, [T; 2])> = Vec::new();
        let mut inactive_e2 = 0.0_f64;
        for &x in xs {
            let v = x.val();
            if v == 0.0 {
                if x.has_nonzero_derivative_lanes() {
                    quad_terms.push((half_inv_k_sigma, [x, x]));
                }
            } else if x.has_nonzero_derivative_lanes() {
                let e_i = unit_dir(v);
                let w_i = if any_nz_active && e_i != 0.0 {
                    (x - v) - p_par * e_i
                } else {
                    x - v
                };
                quad_terms.push((half_inv_k_sigma, [w_i, w_i]));
            } else if any_nz_active {
                let e_i = unit_dir(v);
                inactive_e2 += e_i * e_i;
            }
        }
        if any_nz_active && inactive_e2 > 0.0 {
            let coeff_inact = ScaledJetCoeff::from_f64(0.5 * inactive_e2 / (k_f * m_0))
                .scale_exp2(-i64::from(e_p0));
            quad_terms.push((coeff_inact, [p_par, p_par]));
        }
        if !quad_terms.is_empty() {
            out += ql_ad::sum_products(&quad_terms);
        }
    }
    (
        ExpVol {
            val: out,
            e_p: e_p0,
            e_d: 0,
        },
        None,
    )
}

#[inline]
fn ewma_step_exp<T: Real>(
    vol_t: ExpVol<T>,
    r_t: T,
    lambda: f64,
    sqrt_lam: f64,
    sqrt_one_m: f64,
) -> ExpVol<T> {
    let m_t = vol_t.val.val();
    let rv = r_t.val();
    let a_active = vol_t.val.has_nonzero_derivative_lanes();
    let b_active = r_t.has_nonzero_derivative_lanes();

    if rv == 0.0 {
        let m_raw = m_t * sqrt_lam;
        let (m_next, ex) = frexp(m_raw);
        let e_p_next = vol_t.e_p + ex;
        if !a_active && (!T::needs_second_order() || !b_active) {
            return ExpVol {
                val: T::from_f64(m_next),
                e_p: e_p_next,
                e_d: 0,
            };
        }
        if !T::needs_second_order() || !b_active {
            let w_a = scalbn(sqrt_lam, -ex);
            return ExpVol {
                val: (vol_t.val - m_t) * w_a + m_next,
                e_p: e_p_next,
                e_d: vol_t.e_d + ex,
            };
        }
        let grad_a = if a_active {
            ScaledJetCoeff::from_f64(sqrt_lam).scale_exp2(i64::from(vol_t.e_d))
        } else {
            ScaledJetCoeff::ZERO
        };
        let hess_bb =
            ScaledJetCoeff::from_f64((1.0 - lambda) / m_next).scale_exp2(-i64::from(e_p_next));
        let term = Jet2Term {
            grad: [grad_a, ScaledJetCoeff::ZERO],
            hess: [
                [ScaledJetCoeff::ZERO, ScaledJetCoeff::ZERO],
                [ScaledJetCoeff::ZERO, hess_bb],
            ],
        };
        return ExpVol {
            val: T::lift_jet2(&[vol_t.val, r_t], m_next, &term),
            e_p: e_p_next,
            e_d: 0,
        };
    }

    let a_p = m_t * sqrt_lam;
    let (m_r, er) = frexp(rv);
    let b_p = m_r * sqrt_one_m;
    let ea_tot = vol_t.e_p + frexp(a_p).1;
    let eb_tot = er + frexp(b_p).1;
    let e_hi = ea_tot.max(eb_tot);
    let a_rel = scalbn(a_p, vol_t.e_p - e_hi);
    let b_rel = scalbn(b_p, er - e_hi);
    let r0 = (a_rel * a_rel + b_rel * b_rel).sqrt();
    let (m_next, ex_r) = frexp(r0);
    let e_p_next = e_hi + ex_r;

    if !a_active && !b_active {
        return ExpVol {
            val: T::from_f64(m_next),
            e_p: e_p_next,
            e_d: 0,
        };
    }

    let ga_mant = a_p / r0;
    let e_ga = vol_t.e_p - e_hi;
    let gb_mant = b_p / r0;
    let e_gb = er - e_hi;

    if !T::needs_second_order() {
        let c_a_mant = ga_mant * sqrt_lam;
        let e_ca = vol_t.e_d + e_ga;
        let c_b_mant = gb_mant * sqrt_one_m;
        let e_cb = e_gb;
        let a_eff = (a_active && c_a_mant != 0.0).then(|| e_ca + frexp(c_a_mant).1);
        let b_eff = (b_active && c_b_mant != 0.0).then(|| e_cb + frexp(c_b_mant).1);
        let Some(e_d_next) = (match (a_eff, b_eff) {
            (Some(ea), Some(eb)) => Some(ea.max(eb)),
            (Some(ea), None) => Some(ea),
            (None, Some(eb)) => Some(eb),
            (None, None) => None,
        }) else {
            return ExpVol {
                val: T::from_f64(m_next),
                e_p: e_p_next,
                e_d: 0,
            };
        };
        let mut out = T::from_f64(m_next);
        if a_eff.is_some() {
            let w_a = scalbn(c_a_mant, e_ca - e_d_next);
            if w_a != 0.0 {
                out += (vol_t.val - m_t) * w_a;
            }
        }
        if b_eff.is_some() {
            let w_b = scalbn(c_b_mant, e_cb - e_d_next);
            if w_b != 0.0 {
                out += (r_t - rv) * w_b;
            }
        }
        return ExpVol {
            val: out,
            e_p: e_p_next,
            e_d: e_d_next,
        };
    }

    let e_d64 = i64::from(vol_t.e_d);
    let e_ga64 = i64::from(e_ga);
    let e_gb64 = i64::from(e_gb);
    let e_r64 = i64::from(e_p_next);
    let inv_m = 1.0 / m_next;
    let h_ab = ScaledJetCoeff::from_f64(-(sqrt_lam * sqrt_one_m * ga_mant * gb_mant) * inv_m)
        .scale_exp2(e_ga64 + e_gb64 - e_r64 + e_d64);
    let term = Jet2Term {
        grad: [
            ScaledJetCoeff::from_f64(ga_mant * sqrt_lam).scale_exp2(e_ga64 + e_d64),
            ScaledJetCoeff::from_f64(gb_mant * sqrt_one_m).scale_exp2(e_gb64),
        ],
        hess: [
            [
                ScaledJetCoeff::from_f64((lambda * gb_mant * gb_mant) * inv_m)
                    .scale_exp2(2 * e_gb64 - e_r64 + 2 * e_d64),
                h_ab,
            ],
            [
                h_ab,
                ScaledJetCoeff::from_f64(((1.0 - lambda) * ga_mant * ga_mant) * inv_m)
                    .scale_exp2(2 * e_ga64 - e_r64),
            ],
        ],
    };
    ExpVol {
        val: T::lift_jet2(&[vol_t.val, r_t], m_next, &term),
        e_p: e_p_next,
        e_d: 0,
    }
}

/// Scale-safe `r * (sigma_cur / sigma_t)` over exponent-separated [`ExpVol`] nodes.
fn scale_safe_mul_ratio_exp<T: Real>(
    r: T,
    cur: ExpVol<T>,
    vol: ExpVol<T>,
) -> Result<T, ScenarioStressError> {
    let r_0 = r.val();
    let c_m = cur.val.val();
    let v_m = vol.val.val();
    let de_cv = cur.e_p - vol.e_p;
    let q_c = scalbn(c_m / v_m, de_cv);
    let r_active = r.has_nonzero_derivative_lanes();
    let cur_active = cur.val.has_nonzero_derivative_lanes();
    let v_active = vol.val.has_nonzero_derivative_lanes();

    if r_0 == 0.0 {
        if !r_active {
            return Ok(T::zero());
        }
        if !q_c.is_finite() {
            return Err(inv("non-finite EWMA return"));
        }
        if !T::needs_second_order() || (!cur_active && !v_active) {
            return Ok(r * q_c);
        }
        let ec64 = i64::from(cur.e_p);
        let ev64 = i64::from(vol.e_p);
        let edc64 = i64::from(cur.e_d);
        let edv64 = i64::from(vol.e_d);
        let inv_v = 1.0 / v_m;
        let h_rc = ScaledJetCoeff::from_f64(inv_v).scale_exp2(-ev64 + edc64);
        let h_rv =
            ScaledJetCoeff::from_f64(-c_m * inv_v * inv_v).scale_exp2(ec64 - 2 * ev64 + edv64);
        let term = Jet2Term {
            grad: [
                ScaledJetCoeff::from_f64(c_m * inv_v).scale_exp2(ec64 - ev64),
                ScaledJetCoeff::ZERO,
                ScaledJetCoeff::ZERO,
            ],
            hess: [
                [ScaledJetCoeff::ZERO, h_rc, h_rv],
                [h_rc, ScaledJetCoeff::ZERO, ScaledJetCoeff::ZERO],
                [h_rv, ScaledJetCoeff::ZERO, ScaledJetCoeff::ZERO],
            ],
        };
        return Ok(T::lift_jet2(&[r, cur.val, vol.val], 0.0, &term));
    }

    let (r_m, er) = frexp(r_0);
    let f_0 = scalbn((r_m / v_m) * c_m, er + de_cv);
    if !f_0.is_finite() {
        return Err(inv("non-finite EWMA return"));
    }
    if !r_active && !cur_active && !v_active {
        return Ok(T::from_f64(f_0));
    }

    if !T::needs_second_order() {
        let w_c = scalbn(r_m / v_m, er - vol.e_p + cur.e_d);
        let w_v = scalbn(
            (r_m * c_m) / (v_m * v_m),
            er + cur.e_p - 2 * vol.e_p + vol.e_d,
        );
        if (r_active && !q_c.is_finite())
            || (cur_active && !w_c.is_finite())
            || (v_active && !w_v.is_finite())
        {
            return Err(inv("non-finite EWMA return"));
        }
        let mut out = T::from_f64(f_0);
        if r_active && q_c != 0.0 {
            out += (r - r_0) * q_c;
        }
        if cur_active && w_c != 0.0 {
            out += (cur.val - c_m) * w_c;
        }
        if v_active && w_v != 0.0 {
            out -= (vol.val - v_m) * w_v;
        }
        return Ok(out);
    }

    let er64 = i64::from(er);
    let ec64 = i64::from(cur.e_p);
    let ev64 = i64::from(vol.e_p);
    let edc64 = i64::from(cur.e_d);
    let edv64 = i64::from(vol.e_d);
    let inv_v = 1.0 / v_m;
    let inv_v2 = inv_v * inv_v;
    let inv_v3 = inv_v2 * inv_v;
    let h_rc = ScaledJetCoeff::from_f64(inv_v).scale_exp2(-ev64 + edc64);
    let h_rv = ScaledJetCoeff::from_f64(-c_m * inv_v2).scale_exp2(ec64 - 2 * ev64 + edv64);
    let h_cv = ScaledJetCoeff::from_f64(-r_m * inv_v2).scale_exp2(er64 - 2 * ev64 + edc64 + edv64);
    let term = Jet2Term {
        grad: [
            ScaledJetCoeff::from_f64(c_m * inv_v).scale_exp2(ec64 - ev64),
            ScaledJetCoeff::from_f64(r_m * inv_v).scale_exp2(er64 - ev64 + edc64),
            ScaledJetCoeff::from_f64(-(r_m * c_m) * inv_v2)
                .scale_exp2(er64 + ec64 - 2 * ev64 + edv64),
        ],
        hess: [
            [ScaledJetCoeff::ZERO, h_rc, h_rv],
            [h_rc, ScaledJetCoeff::ZERO, h_cv],
            [
                h_rv,
                h_cv,
                ScaledJetCoeff::from_f64(2.0 * (r_m * c_m) * inv_v3)
                    .scale_exp2(er64 + ec64 - 3 * ev64 + 2 * edv64),
            ],
        ],
    };
    Ok(T::lift_jet2(&[r, cur.val, vol.val], f_0, &term))
}

fn rms_f64(xs: &[f64]) -> f64 {
    if xs.is_empty() {
        return 0.0;
    }
    let max_v = xs.iter().fold(0.0_f64, |acc, &x| acc.max(x.abs()));
    if max_v == 0.0 {
        return 0.0;
    }
    let sum_sq: f64 = xs.iter().map(|&x| (x / max_v).powi(2)).sum();
    max_v * (sum_sq / (xs.len() as f64)).sqrt()
}

type SingleSpikeMeta = Option<(usize, f64, f64, usize)>;

/// Exponent-separated EWMA volatility path returning `(vols, single_spike_meta)` where each
/// entry stores `sigma_t = 2^{e_p} * val.val()` and `d(sigma_t) = 2^{e_d} * d(val)`.
fn ewma_vol_path_with_meta<T: Real>(rets: &[T], lambda: f64) -> (Vec<ExpVol<T>>, SingleSpikeMeta) {
    let m = rets.len();
    let zero_vol = ExpVol {
        val: T::zero(),
        e_p: 0,
        e_d: 0,
    };
    let init_len = m.min(10);
    let init_raw_max = rets[..init_len]
        .iter()
        .fold(0.0_f64, |acc, r| acc.max(r.val().abs()));
    let (vol0, init_single) = if init_raw_max > 0.0 {
        rms_exp(&rets[..init_len], init_raw_max)
    } else {
        let full_raw_max = rets.iter().fold(0.0_f64, |acc, r| acc.max(r.val().abs()));
        if full_raw_max == 0.0 {
            return (vec![zero_vol; m + 1], None);
        }
        let (v0, _) = rms_exp(rets, full_raw_max);
        (v0, None)
    };
    let sqrt_lam = lambda.sqrt();
    let sqrt_one_m = (1.0 - lambda).sqrt();
    let mut vols = Vec::with_capacity(m + 1);
    vols.push(vol0);
    let mut single_meta: SingleSpikeMeta = None;
    let mut sp_coeff_running = init_single.map_or(0.0, |(_, _, c)| c);
    for (t, &rt) in rets.iter().enumerate() {
        if let Some((sp_idx, sp_sign, _)) = init_single {
            if t == sp_idx {
                single_meta = Some((sp_idx, sp_sign, sp_coeff_running, init_len));
            } else if t < sp_idx {
                sp_coeff_running *= sqrt_lam;
            }
        }
        vols.push(ewma_step_exp(vols[t], rt, lambda, sqrt_lam, sqrt_one_m));
    }
    (vols, single_meta)
}

fn ewma_vol_path(rets: &[f64], lambda: f64) -> (f64, Vec<f64>) {
    let scale = rets.iter().fold(0.0_f64, |acc, &r| acc.max(r.abs()));
    if scale == 0.0 {
        return (0.0, vec![0.0; rets.len() + 1]);
    }
    let (vols, _) = ewma_vol_path_with_meta(rets, lambda);
    let (s_norm, e_s) = frexp(scale);
    let combined = vols
        .into_iter()
        .map(|v| scalbn(v.val / s_norm, v.e_p - e_s))
        .collect();
    (scale, combined)
}

/// Hull–White EWMA volatility-scaled 1-step returns $u_t(\hat{\sigma}_{\text{current}}/\hat{\sigma}_t)$
/// and $\hat{\sigma}_{\text{current}}$ over `<T: Real>`, wrapped in [`TapeScope::rollback_on_err`].
pub fn try_ewma_vol_scaled_returns<T: Real>(
    step_returns: &[T],
    lambda: f64,
) -> Result<(Vec<T>, T), ScenarioStressError> {
    TapeScope::rollback_on_err(|| {
        if !lambda.is_finite() || lambda <= 0.0 || lambda >= 1.0 {
            return Err(inv(format!("ewma_lambda {lambda} not in (0, 1)")));
        }
        let m = step_returns.len();
        if m == 0 {
            return Err(ScenarioStressError::InsufficientHistory(2, 1));
        }
        if step_returns.iter().any(|x| !x.all_lanes_finite()) {
            return Err(inv("non-finite EWMA returns"));
        }
        let (vols, single_spike) = ewma_vol_path_with_meta(step_returns, lambda);
        let cur = vols[m];
        let cur_val = scalbn(cur.val.val(), cur.e_p);
        if cur.val.val() <= 0.0 || cur_val <= 0.0 {
            return Ok((vec![T::zero(); m], T::zero()));
        }
        if !cur_val.is_finite() {
            return Err(inv("non-finite EWMA return"));
        }
        let scaled_cur = if cur.val.has_nonzero_derivative_lanes() {
            if !T::needs_second_order() {
                let w_cur = scalbn(1.0, cur.e_d);
                if !w_cur.is_finite() {
                    return Err(inv("non-finite EWMA return"));
                }
                if w_cur != 0.0 {
                    (cur.val - cur.val.val()) * w_cur + cur_val
                } else {
                    T::from_f64(cur_val)
                }
            } else {
                let term = Jet2Term {
                    grad: [ScaledJetCoeff::from_f64(1.0).scale_exp2(i64::from(cur.e_d))],
                    hess: [[ScaledJetCoeff::ZERO]],
                };
                T::lift_jet2(&[cur.val], cur_val, &term)
            }
        } else {
            T::from_f64(cur_val)
        };
        if !scaled_cur.all_lanes_finite() {
            return Err(inv("non-finite EWMA return"));
        }
        let mut scaled = Vec::with_capacity(m);
        for (t, &r) in step_returns.iter().enumerate() {
            if r.val() == 0.0 && vols[t].val.val() <= 0.0 {
                scaled.push(T::zero());
                continue;
            }
            if vols[t].val.val() <= 0.0 {
                return Err(inv("non-finite EWMA return"));
            }
            if let Some((sp_idx, sp_sign, sp_coeff_abs, init_len)) = single_spike
                && t == sp_idx
            {
                let inv_coeff = sp_sign / sp_coeff_abs;
                let mut v = scaled_cur * inv_coeff;
                if T::needs_second_order() {
                    let k_f = init_len as f64;
                    let lam_sp = lambda.powi(sp_idx as i32);
                    let v_m = vols[t].val.val();
                    let c_m = cur.val.val();
                    let de_q = i64::from(cur.e_p) - 2 * i64::from(vols[t].e_p);
                    let mut quad_terms: Vec<(ScaledJetCoeff, [T; 2])> = Vec::new();
                    for (j, &rj) in step_returns[..init_len].iter().enumerate() {
                        if j != sp_idx && rj.has_nonzero_derivative_lanes() {
                            let mut w_j = lam_sp / k_f;
                            if j < sp_idx {
                                w_j += lambda.powi((sp_idx - 1 - j) as i32) * (1.0 - lambda);
                            }
                            let coeff = ScaledJetCoeff::from_f64(
                                -0.5 * sp_sign * c_m * w_j / (sp_coeff_abs * v_m * v_m),
                            )
                            .scale_exp2(de_q);
                            quad_terms.push((coeff, [rj, rj]));
                        }
                    }
                    if !quad_terms.is_empty() {
                        v += ql_ad::sum_products(&quad_terms);
                    }
                }
                if !v.all_lanes_finite() {
                    return Err(inv("non-finite EWMA return"));
                }
                scaled.push(v);
                continue;
            }
            let v = scale_safe_mul_ratio_exp(r, cur, vols[t])?;
            if !v.all_lanes_finite() {
                return Err(inv("non-finite EWMA return"));
            }
            scaled.push(v);
        }
        Ok((scaled, scaled_cur))
    })
}

fn apply_factor_vector(
    base: &MultiCurveMarketSnapshot,
    factors: &[f64],
) -> Result<MultiCurveMarketSnapshot, ScenarioStressError> {
    let mut out = base.clone();
    let mut c = 0usize;
    let mut cp = |dst: &mut [f64]| {
        dst.copy_from_slice(&factors[c..c + dst.len()]);
        c += dst.len();
    };
    out.curve_groups.iter_mut().for_each(|g| cp(&mut g.quotes));
    cp(&mut out.fx_spots);
    cp(&mut out.eq_spots);
    cp(&mut out.ir_lgm_alphas);
    cp(&mut out.fx_vols);
    cp(&mut out.eq_vols);
    cp(&mut out.correlations);
    out.validate()?;
    Ok(out)
}

fn taylor_diagnostics(
    rows: &[HistoricalScenarioPnlRow],
    var_error: f64,
    es_error: f64,
) -> Result<TaylorApproximationDiagnostics, ScenarioStressError> {
    let (mut max_abs_error, mut max_error_scenario_index, mut max_abs_delta_only_error) =
        (0.0, 0, 0.0_f64);
    let (mut full_max, mut taylor_max) = (0.0_f64, 0.0_f64);
    let (mut full_varies, mut taylor_varies) = (false, false);
    for row in rows {
        full_varies |= row.full_reval_pnl != rows[0].full_reval_pnl;
        taylor_varies |= row.taylor_pnl != rows[0].taylor_pnl;
        if row.approximation_error.abs() > max_abs_error {
            max_abs_error = row.approximation_error.abs();
            max_error_scenario_index = row.scenario_index;
        }
        let delta_error = row.full_reval_pnl - row.first_order_delta_pnl;
        max_abs_delta_only_error = max_abs_delta_only_error.max(delta_error.abs());
        full_max = full_max.max(row.full_reval_pnl.abs());
        taylor_max = taylor_max.max(row.taylor_pnl.abs());
    }
    if ![max_abs_error, max_abs_delta_only_error, var_error, es_error]
        .iter()
        .all(|v| v.is_finite())
    {
        return Err(inv("non-finite historical P&L difference"));
    }
    // Binary units keep cash squares and covariance products in range without
    // changing the order or rounding of ordinary sums.
    let [sx, sy, se] = [full_max, taylor_max, max_abs_error]
        .map(|max| scalbn(1., frexp(max).1.clamp(-1022, 1023)));
    let (mut mx, mut my, mut full_sq, mut err_abs, mut err_sq) = (0., 0., 0., 0., 0.);
    for row in rows {
        let x = row.full_reval_pnl / sx;
        let error = row.approximation_error / se;
        mx += x;
        my += row.taylor_pnl / sy;
        full_sq += x * x;
        err_abs += error.abs();
        err_sq += error * error;
    }
    let n = rows.len() as f64;
    let (mx, my) = (mx / n, my / n);
    let (mut cov, mut vx, mut vy) = (0.0, 0.0, 0.0);
    let (mut ex, mut ey) = (0.0, 0.0);
    for row in rows {
        let dx = row.full_reval_pnl / sx - mx;
        let dy = row.taylor_pnl / sy - my;
        ex += dx;
        ey += dy;
        cov += dx * dy;
        vx += dx * dx;
        vy += dy * dy;
    }
    // Correct for the rounding of large sample means relative to small moves.
    cov -= (ex / n) * ey;
    vx = (vx - (ex / n) * ex).max(0.);
    vy = (vy - (ey / n) * ey).max(0.);
    let d = (vx * vy).sqrt();
    let rmse = (err_sq / n).sqrt() * se;
    let rms_full = (full_sq / n).sqrt() * sx;
    let relative_rmse = (rms_full > 1e-15).then(|| rmse / rms_full);
    if relative_rmse.is_some_and(|r| !r.is_finite()) {
        return Err(inv("non-finite relative P&L error"));
    }
    Ok(TaylorApproximationDiagnostics {
        max_abs_error,
        mean_abs_error: (err_abs / n) * se,
        rmse,
        relative_rmse,
        correlation: (full_varies && taylor_varies && d > 1e-15 / (sx * sy))
            .then(|| (cov / d).clamp(-1.0, 1.0)),
        var_error,
        es_error,
        max_error_scenario_index,
        max_abs_delta_only_error,
    })
}

/// Historical scenario generator (`orea/scenario/historicalscenariogenerator.hpp`).
#[derive(Clone, Debug)]
pub struct HistoricalScenarioGenerator {
    base: MultiCurveMarketSnapshot,
    corr_offset: usize,
    base_factors: Vec<f64>,
    dates: Vec<Date>,
    hist_factors: Vec<Vec<f64>>,
    windows: Vec<(usize, usize)>,
    kinds: Vec<ScenarioReturnKind>,
    ewma_vols: Option<Vec<(f64, Vec<f64>)>>,
    config: HistoricalScenarioConfig,
}

impl HistoricalScenarioGenerator {
    /// Each observation supplies levels on the base market's ordered quote grid.
    /// Observation dates may differ. The grid and LGM reversions remain fixed.
    pub fn try_new(
        base: MultiCurveMarketSnapshot,
        dated: &[DatedMarketSnapshot],
        config: HistoricalScenarioConfig,
    ) -> Result<Self, ScenarioStressError> {
        base.validate()?;
        if config.mpor_steps == 0
            || config
                .ewma_lambda
                .is_some_and(|l| !l.is_finite() || l <= 0.0 || l >= 1.0)
        {
            return Err(inv("invalid mpor_steps or ewma_lambda"));
        }
        let required = config
            .mpor_steps
            .checked_add(1)
            .ok_or_else(|| inv("mpor_steps exceeds representable history"))?;
        if dated.len() < required {
            return Err(ScenarioStressError::InsufficientHistory(
                required,
                dated.len(),
            ));
        }
        let layout = base.risk_factor_layout();
        let base_factors = snapshot_factor_vector(&base);
        let kinds: Vec<_> = (0..layout.total_factors)
            .map(|k| config.return_config.return_kind_for_factor(&layout, k))
            .collect();
        let check_vec = |vals: &[f64], ctx: &'static str| -> Result<(), ScenarioStressError> {
            for (&v, &kind) in vals.iter().zip(&kinds) {
                if !v.is_finite() {
                    return Err(inv("non-finite quote"));
                }
                if kind != ScenarioReturnKind::Absolute {
                    req_pos(v, kind, ctx)?;
                }
            }
            Ok(())
        };
        check_vec(&base_factors, "base quote")?;
        let mut dates = Vec::with_capacity(dated.len());
        let mut hist_factors = Vec::with_capacity(dated.len());
        for (i, e) in dated.iter().enumerate() {
            if i > 0 && e.date <= dated[i - 1].date {
                return Err(ScenarioStressError::UnsortedDates(
                    i,
                    dated[i - 1].date,
                    e.date,
                ));
            }
            if e.snapshot.risk_factor_layout() != layout {
                return Err(inv(format!("snapshot {i} layout mismatch")));
            }
            let q = snapshot_factor_vector(&e.snapshot);
            check_vec(&q, "historical quote")?;
            e.snapshot.validate()?;
            if !base.same_quote_definitions(&e.snapshot) {
                return Err(inv(format!(
                    "snapshot {i} curve instruments do not match the base market"
                )));
            }
            if base.ir_lgm_reversions != e.snapshot.ir_lgm_reversions {
                return Err(inv(format!(
                    "snapshot {i} changes LGM reversions outside the risk factors"
                )));
            }
            dates.push(e.date);
            hist_factors.push(q);
        }
        let (n_obs, m) = (dates.len(), config.mpor_steps);
        let step = match config.overlap_mode {
            WindowOverlapMode::Overlapping => 1,
            WindowOverlapMode::NonOverlapping => m,
        };
        let windows = (0..=n_obs - 1 - m)
            .step_by(step)
            .map(|s| (s, s + m))
            .collect();
        let ewma_vols = if let Some(lam) = config.ewma_lambda {
            let mut paths = Vec::with_capacity(kinds.len());
            for (k, &kind) in kinds.iter().enumerate() {
                let mut rets = Vec::with_capacity(n_obs - 1);
                for t in 0..n_obs - 1 {
                    rets.push(try_historical_return(
                        hist_factors[t][k],
                        hist_factors[t + 1][k],
                        kind,
                    )?);
                }
                paths.push(ewma_vol_path(&rets, lam));
            }
            Some(paths)
        } else {
            None
        };
        Ok(Self {
            base,
            corr_offset: layout.correlation_offset,
            base_factors,
            dates,
            hist_factors,
            windows,
            kinds,
            ewma_vols,
            config,
        })
    }

    pub fn num_scenarios(&self) -> usize {
        self.windows.len()
    }
    pub fn ewma_current_vols(&self) -> Option<Vec<f64>> {
        self.ewma_vols.as_ref().map(|vs| {
            vs.iter()
                .map(|(scale, p)| *scale * p.last().copied().unwrap_or(0.0))
                .collect()
        })
    }
    pub fn date_windows(&self) -> Vec<(Date, Date)> {
        self.windows
            .iter()
            .map(|&(s, e)| (self.dates[s], self.dates[e]))
            .collect()
    }

    pub fn generate_scenarios(
        &self,
    ) -> Result<Vec<GeneratedHistoricalScenario>, ScenarioStressError> {
        let nf = self.base_factors.len();
        let mut out = Vec::with_capacity(self.windows.len());
        for (scenario_index, &(si, ei)) in self.windows.iter().enumerate() {
            let (q0, q1) = (&self.hist_factors[si], &self.hist_factors[ei]);
            let (mut raw_returns, mut vol_scalings) =
                (Vec::with_capacity(nf), Vec::with_capacity(nf));
            let (mut vals, mut factor_shifts) = (Vec::with_capacity(nf), Vec::with_capacity(nf));
            for k in 0..nf {
                let r_raw = try_historical_return(q0[k], q1[k], self.kinds[k])?;
                let scale = self.ewma_vols.as_ref().map_or(1.0, |vp| {
                    let (s, ref vols) = vp[k];
                    if s == 0.0 {
                        return 1.0;
                    }
                    let cur = vols.last().copied().unwrap_or(0.0);
                    let sig = rms_f64(&vols[si..ei]);
                    if cur > 0.0 && sig.is_finite() && sig > 0.0 {
                        let ratio = cur / sig;
                        if ratio.is_finite() { ratio } else { 1.0 }
                    } else {
                        1.0
                    }
                });
                let mut v =
                    try_apply_historical_return(self.base_factors[k], r_raw, scale, self.kinds[k])?;
                if k >= self.corr_offset && self.config.clamp_correlations {
                    v = v.clamp(-1.0, 1.0);
                }
                raw_returns.push(r_raw);
                vol_scalings.push(scale);
                vals.push(v);
                factor_shifts.push(v - self.base_factors[k]);
            }
            out.push(GeneratedHistoricalScenario {
                scenario_index,
                start_date: self.dates[si],
                end_date: self.dates[ei],
                snapshot: apply_factor_vector(&self.base, &vals)?,
                raw_returns,
                vol_scalings,
                factor_shifts,
            });
        }
        Ok(out)
    }

    pub fn evaluate_portfolio_pnl(
        &self,
        dag: &mut MultiCurvePortfolioDag,
        trades: &[MultiCurveTrade],
        confidence: f64,
        worst_count: usize,
    ) -> Result<HistoricalSimulationReport, ScenarioStressError> {
        if !confidence.is_finite() || confidence <= 0.5 || confidence >= 1.0 {
            return Err(inv(format!("confidence {confidence} not in (0.5, 1)")));
        }
        let mut generated = self.generate_scenarios()?;
        let base = dag.evaluate_with_quote_hessian(trades, &self.base)?;
        let base_marks = BookMarks::from_cache(dag, trades, base.total_npv)?;
        let taylor_pts = {
            let shifts: Vec<_> = generated
                .iter_mut()
                .map(|s| std::mem::take(&mut s.factor_shifts))
                .collect();
            PnlExplainEngine::new().evaluate_historical_taylor_pnls(&base, &shifts)?
        };
        let mut rows = Vec::with_capacity(generated.len());
        for (s, tp) in generated.into_iter().zip(taylor_pts) {
            let marks = BookMarks::evaluate(dag, trades, &s.snapshot)?;
            let scenario_npv = marks.total;
            let full_reval_pnl = marks.pnl_from(&base_marks);
            let err = full_reval_pnl - tp.total_taylor_pnl;
            if !err.is_finite() {
                return Err(inv("non-finite historical P&L error"));
            }
            rows.push(HistoricalScenarioPnlRow {
                scenario_index: s.scenario_index,
                start_date: s.start_date,
                end_date: s.end_date,
                scenario_npv,
                full_reval_pnl,
                first_order_delta_pnl: tp.first_order_delta_pnl,
                second_order_gamma_pnl: tp.second_order_gamma_pnl,
                taylor_pnl: tp.total_taylor_pnl,
                approximation_error: err,
            });
        }
        let mut ordered: Vec<_> = rows.iter().collect();
        let (hs_var, hs_es) = sort_and_measure_tail(&mut ordered, confidence, |r| r.full_reval_pnl);
        let worst = ordered.iter().take(worst_count).map(|&&row| row).collect();
        let (taylor_var, taylor_es) =
            sort_and_measure_tail(&mut ordered, confidence, |r| r.taylor_pnl);
        let diagnostics = taylor_diagnostics(&rows, hs_var - taylor_var, hs_es - taylor_es)?;
        Ok(HistoricalSimulationReport {
            confidence,
            base_npv: base.total_npv,
            hs_var,
            hs_es,
            taylor_var,
            taylor_es,
            scenarios: rows,
            worst_scenarios: worst,
            diagnostics,
        })
    }
}

// --- Part 2: ParStressScenarioConverter ---

#[derive(Clone, Copy, Debug)]
struct ZeroRatePillarHelper(usize, f64, f64);

impl ZeroRatePillarHelper {
    fn eval<T: Real>(&self, curves: &[DiscountCurve<T>], q: T) -> T {
        curves.get(self.0).map_or(T::from_f64(f64::NAN), |c| {
            c.discount_factor(self.1).ln().neg() / T::from_f64(self.1) - q
        })
    }
}

impl MultiCurveHelper for ZeroRatePillarHelper {
    fn curve_index(&self) -> usize {
        self.0
    }
    fn pillar_time(&self, _: Date) -> f64 {
        self.1
    }
    fn quote_value(&self) -> f64 {
        self.2
    }
    fn residual_curves(&self, c: &[DiscountCurve<f64>]) -> f64 {
        self.eval(c, self.2)
    }
    fn residual_curves_dual(&self, c: &[DiscountCurve<Dual<1>>]) -> Dual<1> {
        self.eval(c, Dual::from_value(self.2))
    }
    fn residual_curves_jet2(&self, c: &[DiscountCurve<Dual2<2>>], q: Dual2<2>) -> Option<Dual2<2>> {
        Some(self.eval(c, q))
    }
    fn boxed_multicurve_jet2(&self) -> Option<MultiCurveJet2Evaluator> {
        let this = *self;
        Some(Arc::new(move |c, q| this.eval(c, q)))
    }
}

const TIKHONOV_FB: ParJacobianRegularization = ParJacobianRegularization::Tikhonov {
    threshold: 1e-4,
    lambda: 1e-4,
};

fn vec_add(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(&x, &y)| x + y).collect()
}
fn vec_sub(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(&x, &y)| x - y).collect()
}
fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .fold(0.0_f64, |m, (&x, &y)| m.max((x - y).abs()))
}
fn with_tikhonov_fb<F>(f: F) -> Result<ZeroToParConverter, ScenarioStressError>
where
    F: Fn(ParJacobianRegularization) -> Result<ZeroToParConverter, ParSensitivityError>,
{
    Ok(f(ParJacobianRegularization::None).or_else(|_| f(TIKHONOV_FB))?)
}

fn zero_rate_group_spec(
    name: &str,
    g_idx: usize,
    curves: &[DiscountCurve<f64>],
) -> MultiCurveGroupSpec {
    let (mut instruments, mut quotes, mut reference_dates) = (Vec::new(), Vec::new(), Vec::new());
    for (ci, curve) in curves.iter().enumerate() {
        reference_dates.push(curve.reference_date);
        for (&t, &p) in curve.times.iter().zip(&curve.discounts) {
            let tag = ((g_idx as u64) << 40) ^ ((ci as u64) << 24) ^ canonical_f64_bits(t);
            let builder: CustomMultiCurveHelperBuilder = Arc::new(move |q| {
                q.is_finite()
                    .then(|| Arc::new(ZeroRatePillarHelper(ci, t, q)) as Arc<dyn MultiCurveHelper>)
                    .ok_or_else(|| "zero-rate quote must be finite".into())
            });
            instruments.push(MultiCurveInstrument::Custom { tag, builder });
            quotes.push(-p.ln() / t);
        }
    }
    MultiCurveGroupSpec {
        name: name.into(),
        num_curves: curves.len(),
        reference_dates,
        instruments,
        quotes,
        options: GlobalBootstrapOptions {
            accuracy: 1e-14,
            ..GlobalBootstrapOptions::default()
        },
    }
}

/// Automatic IFT par-rate evaluator for any [`MultiCurveInstrument::Custom`] builder,
/// solving `builder(q)?.residual_curves(curves) == 0` in quote space, mapping to decimal
/// par-rate space via `par = (q - quote_offset) / quote_scale`, and lifting exact 1st/2nd-order
/// implicit-function sensitivities via `residual_curves_dual` / `residual_curves_jet2`.
struct HelperParRateEvaluator {
    builder: CustomMultiCurveHelperBuilder,
    base_quote: f64,
    quote_scale: f64,
    quote_offset: f64,
}

impl HelperParRateEvaluator {
    fn eval_df_dq(
        &self,
        helper: &dyn MultiCurveHelper,
        curves: &[DiscountCurve<f64>],
        q: f64,
    ) -> Result<f64, String> {
        let curves_d2: Vec<DiscountCurve<Dual2<2>>> = curves
            .iter()
            .map(|c| {
                c.to_ad_curve(
                    &c.discounts
                        .iter()
                        .copied()
                        .map(Dual2::from_value)
                        .collect::<Vec<_>>(),
                )
            })
            .collect();
        let dq = if let Some(jet) = helper.residual_curves_jet2(&curves_d2, Dual2::variable(q, 0)) {
            jet.d1[0]
        } else {
            helper.quote_derivative(curves)
        };
        if !dq.is_finite() || dq.abs() <= 1e-14 {
            return Err(format!("custom IR helper singular quote derivative {dq}"));
        }
        Ok(dq)
    }

    fn solve_quote_f64(&self, curves: &[DiscountCurve<f64>]) -> Result<f64, String> {
        let mut q = self.base_quote;
        let dq_tol = |qv: f64| {
            let par_est = (qv - self.quote_offset) / self.quote_scale;
            (1e-14 * self.quote_scale.abs() * (1.0 + par_est.abs()))
                .max(64.0 * f64::EPSILON * qv.abs())
        };
        for _ in 0..32 {
            let helper = build_custom_helper(&self.builder, q)?;
            let f = helper.residual_curves(curves);
            if !f.is_finite() {
                return Err("custom IR helper returned non-finite residual".into());
            }
            if f == 0.0 {
                return Ok(q);
            }
            let df_dq = self.eval_df_dq(helper.as_ref(), curves, q)?;
            let step = -f / df_dq;
            if !step.is_finite() {
                return Err("custom IR helper Newton step non-finite".into());
            }
            let tol_q = dq_tol(q);
            if step.abs() <= tol_q {
                return Ok(q);
            }
            let res_tol = tol_q * df_dq.abs();
            let mut alpha = 1.0_f64;
            let mut accepted = None;
            for _ in 0..20 {
                let q_cand = q + alpha * step;
                if let Ok(h_cand) = build_custom_helper(&self.builder, q_cand) {
                    let f_cand = h_cand.residual_curves(curves);
                    if f_cand.is_finite()
                        && (f_cand.abs() <= res_tol
                            || f_cand.abs() < (1.0 - 1e-4 * alpha) * f.abs())
                    {
                        accepted = Some((q_cand, f_cand));
                        break;
                    }
                }
                alpha *= 0.5;
            }
            let Some((q_next, f_next)) = accepted else {
                if step.abs() <= 10.0 * tol_q {
                    return Ok(q);
                }
                return Err("custom IR helper par-rate solve stalled".into());
            };
            q = q_next;
            if f_next == 0.0 {
                return Ok(q);
            }
        }
        let helper = build_custom_helper(&self.builder, q)?;
        let f = helper.residual_curves(curves);
        if f.is_finite() {
            if f == 0.0 {
                return Ok(q);
            }
            let df_dq = self.eval_df_dq(helper.as_ref(), curves, q)?;
            if (f / df_dq).abs() <= 10.0 * dq_tol(q) {
                return Ok(q);
            }
        }
        Err(format!(
            "custom IR helper par-rate solve did not converge (res={f:e})"
        ))
    }
}

impl CustomParRateEvaluator for HelperParRateEvaluator {
    fn par_rate_f64(&self, curves: &[DiscountCurve<f64>]) -> Result<f64, String> {
        let q_star = self.solve_quote_f64(curves)?;
        let par = (q_star - self.quote_offset) / self.quote_scale;
        if !par.is_finite() {
            return Err("custom IR helper converted par rate non-finite".into());
        }
        Ok(par)
    }

    fn par_rate_dual1(&self, curves: &[DiscountCurve<Dual<1>>]) -> Result<Dual<1>, String> {
        let primal: Vec<DiscountCurve<f64>> = curves
            .iter()
            .map(|c| c.to_ad_curve(&c.discounts.iter().map(|d| d.val).collect::<Vec<_>>()))
            .collect();
        let q_star = self.solve_quote_f64(&primal)?;
        let helper = build_custom_helper(&self.builder, q_star)?;
        let res_d1 = helper.residual_curves_dual(curves);
        if !res_d1.val.is_finite() || !res_d1.d[0].is_finite() {
            return Err("custom IR helper returned non-finite Dual residual".into());
        }
        let df_dq = self.eval_df_dq(helper.as_ref(), &primal, q_star)?;
        let dq_dtheta = -res_d1.d[0] / df_dq;
        let par_star = (q_star - self.quote_offset) / self.quote_scale;
        let dpar_dtheta = dq_dtheta / self.quote_scale;
        if !par_star.is_finite() || !dpar_dtheta.is_finite() {
            return Err("custom IR helper IFT derivative non-finite".into());
        }
        Ok(Dual {
            val: par_star,
            d: [dpar_dtheta],
        })
    }

    fn par_rate_dual2(
        &self,
        curves: &[DiscountCurve<Dual2<2>>],
    ) -> Option<Result<Dual2<2>, String>> {
        let primal: Vec<DiscountCurve<f64>> = curves
            .iter()
            .map(|c| c.to_ad_curve(&c.discounts.iter().map(|d| d.val).collect::<Vec<_>>()))
            .collect();
        let q_star = match self.solve_quote_f64(&primal) {
            Ok(v) => v,
            Err(e) => return Some(Err(e)),
        };
        let helper = match build_custom_helper(&self.builder, q_star) {
            Ok(h) => h,
            Err(e) => return Some(Err(e)),
        };
        let f_dd = helper.residual_curves_jet2(curves, Dual2::from_value(q_star))?;

        let lift_lane = |lane: usize| -> Vec<DiscountCurve<Dual2<2>>> {
            curves
                .iter()
                .map(|c| {
                    c.to_ad_curve(
                        &c.discounts
                            .iter()
                            .map(|d| Dual2 {
                                val: d.val,
                                d1: [d.d1[lane], 0.0],
                                d2: [[d.d2[lane][lane], 0.0], [0.0, 0.0]],
                            })
                            .collect::<Vec<_>>(),
                    )
                })
                .collect()
        };
        let q_var = Dual2::<2>::variable(q_star, 1);
        let jet0 = helper.residual_curves_jet2(&lift_lane(0), q_var)?;
        let jet1 = helper.residual_curves_jet2(&lift_lane(1), q_var)?;

        let fq = jet0.d1[1];
        if !fq.is_finite() || fq.abs() <= 1e-14 {
            return Some(Err("custom IR helper singular jet2 quote derivative".into()));
        }
        let fqq = jet0.d2[1][1];
        let f0 = f_dd.d1[0];
        let f1 = f_dd.d1[1];
        let f0q = jet0.d2[0][1];
        let f1q = jet1.d2[0][1];
        let q0 = -f0 / fq;
        let q1 = -f1 / fq;
        let q00 = -(f_dd.d2[0][0] + 2.0 * f0q * q0 + fqq * q0 * q0) / fq;
        let q01 = -(f_dd.d2[0][1] + f0q * q1 + f1q * q0 + fqq * q0 * q1) / fq;
        let q11 = -(f_dd.d2[1][1] + 2.0 * f1q * q1 + fqq * q1 * q1) / fq;
        let inv_scale = 1.0 / self.quote_scale;
        let out = Dual2 {
            val: (q_star - self.quote_offset) * inv_scale,
            d1: [q0 * inv_scale, q1 * inv_scale],
            d2: [
                [q00 * inv_scale, q01 * inv_scale],
                [q01 * inv_scale, q11 * inv_scale],
            ],
        };
        if !out.all_lanes_finite() {
            return Some(Err("custom IR helper jet2 IFT non-finite".into()));
        }
        Some(Ok(out))
    }
}

fn map_ir_inst(
    inst: &MultiCurveInstrument,
    base_quote: f64,
    curves: &[DiscountCurve<f64>],
    custom_descriptors: &BTreeMap<u64, CustomParStressDescriptor>,
) -> Result<(ParCurveInstrument, usize, f64, (f64, f64)), ScenarioStressError> {
    use MultiCurveInstrument as M;
    if let M::Custom { tag, builder } = inst {
        if let Some(desc) = custom_descriptors.get(tag) {
            if !desc.quote_scale.is_finite()
                || desc.quote_scale == 0.0
                || !desc.quote_offset.is_finite()
            {
                return Err(inv("invalid custom par-stress quote transform"));
            }
            let c = curves
                .get(desc.pillar_curve_idx)
                .ok_or_else(|| inv("curve_idx out of range"))?;
            let mat = desc
                .curve_day_counter
                .year_fraction(c.reference_date, desc.end, None, None);
            if !mat.is_finite() || mat <= 0.0 {
                return Err(inv("par maturity <= 0"));
            }
            return Ok((
                ParCurveInstrument::custom(
                    *tag,
                    desc.pillar_curve_idx,
                    Arc::clone(&desc.evaluator),
                ),
                desc.pillar_curve_idx,
                mat,
                (desc.quote_scale, desc.quote_offset),
            ));
        }
        let helper = build_custom_helper(builder, base_quote)
            .map_err(|e| inv(format!("custom IR helper build failed: {e}")))?;
        let ci = helper.curve_index();
        let c = curves
            .get(ci)
            .ok_or_else(|| inv("curve_idx out of range"))?;
        let mat = helper.pillar_time(c.reference_date);
        if !mat.is_finite() || mat <= 0.0 {
            return Err(inv("par maturity <= 0"));
        }
        let meta = custom_builder_par_metadata(builder);
        let (quote_scale, quote_offset) = meta
            .as_ref()
            .map_or((1.0, 0.0), |m| (m.quote_scale, m.quote_offset));
        if !quote_scale.is_finite() || quote_scale == 0.0 || !quote_offset.is_finite() {
            return Err(inv("invalid custom par-stress quote transform"));
        }
        let eval: Arc<dyn CustomParRateEvaluator> = match meta.and_then(|m| m.evaluator) {
            Some(direct) => direct,
            None => Arc::new(HelperParRateEvaluator {
                builder: Arc::clone(builder),
                base_quote,
                quote_scale,
                quote_offset,
            }),
        };
        return Ok((
            ParCurveInstrument::custom(*tag, ci, eval),
            ci,
            mat,
            (quote_scale, quote_offset),
        ));
    }
    let (par, ci, end, dc, q_xform) = match inst {
        M::Deposit {
            curve_idx: c,
            start: s,
            end: e,
            day_counter: d,
        } => (
            ParCurveInstrument::deposit(*c, *s, *e, d.clone()),
            *c,
            *e,
            d,
            (1.0, 0.0),
        ),
        M::Fra {
            curve_idx: c,
            fixing_start: s,
            fixing_end: e,
            day_counter: d,
        } => (
            ParCurveInstrument::fra(*c, *s, *e, d.clone()),
            *c,
            *e,
            d,
            (1.0, 0.0),
        ),
        M::OisSwap {
            curve_idx: c,
            start: s,
            end: e,
            frequency: f,
            day_counter: d,
        } => (
            ParCurveInstrument::ois(*c, *s, *e, *f, d.clone()),
            *c,
            *e,
            d,
            (1.0, 0.0),
        ),
        M::DiscountedIrs {
            proj_idx,
            disc_idx,
            pillar_curve_idx,
            start,
            end,
            fixed_frequency,
            fixed_day_counter,
            float_frequency,
            float_day_counter,
            curve_day_counter,
        } => (
            ParCurveInstrument::Irs {
                proj_curve_idx: *proj_idx,
                disc_curve_idx: *disc_idx,
                start: *start,
                end: *end,
                fixed_frequency: *fixed_frequency,
                fixed_day_counter: fixed_day_counter.clone(),
                float_frequency: *float_frequency,
                float_day_counter: float_day_counter.clone(),
                curve_day_counter: curve_day_counter.clone(),
            },
            *pillar_curve_idx,
            *end,
            curve_day_counter.as_ref().unwrap_or(fixed_day_counter),
            (1.0, 0.0),
        ),
        M::TenorBasis {
            pillar_curve_idx,
            curve_a,
            curve_b,
            disc_idx,
            start,
            end,
            freq_a,
            freq_b,
            day_counter_a,
            day_counter_b,
            curve_day_counter,
        } => (
            ParCurveInstrument::TenorBasis {
                curve_a: *curve_a,
                curve_b: *curve_b,
                disc_curve_idx: *disc_idx,
                start: *start,
                end: *end,
                freq_a: *freq_a,
                freq_b: *freq_b,
                day_counter_a: day_counter_a.clone(),
                day_counter_b: day_counter_b.clone(),
                curve_day_counter: curve_day_counter.clone(),
            },
            *pillar_curve_idx,
            *end,
            curve_day_counter,
            (1.0, 0.0),
        ),
        M::OvernightFuture { curve_idx, helper } => (
            ParCurveInstrument::overnight_future(*curve_idx, helper.clone()),
            *curve_idx,
            helper.latest_relevant_date(),
            helper.curve_dc(),
            (-100.0, 100.0),
        ),
        M::XccyBasisFloat {
            pillar_curve_idx,
            proj_curve_idx,
            start,
            end,
            frequency,
            accrual_dc,
            curve_dc,
        } => (
            ParCurveInstrument::XccyBasisFloat {
                disc_curve_idx: *pillar_curve_idx,
                proj_curve_idx: *proj_curve_idx,
                start: *start,
                end: *end,
                frequency: *frequency,
                accrual_dc: accrual_dc.clone(),
                curve_dc: curve_dc.clone(),
            },
            *pillar_curve_idx,
            *end,
            curve_dc,
            (1.0, 0.0),
        ),
        M::Custom { .. } => unreachable!(),
    };
    let c = curves
        .get(ci)
        .ok_or_else(|| inv("curve_idx out of range"))?;
    let mat = dc.year_fraction(c.reference_date, end, None, None);
    if !mat.is_finite() || mat <= 0.0 {
        return Err(inv("par maturity <= 0"));
    }
    Ok((par, ci, mat, q_xform))
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ParShiftKind {
    #[default]
    Absolute,
    Relative,
}

#[derive(Clone, Debug, PartialEq)]
pub enum ParCurveShock {
    Parallel(f64),
    Steepener {
        short_shift: f64,
        long_shift: f64,
    },
    Butterfly {
        wing_shift: f64,
        belly_shift: f64,
        belly_years: f64,
    },
    Twist {
        magnitude: f64,
        pivot_years: f64,
    },
    Custom(Vec<f64>),
}

/// Generic `<T: Real>` par shift vector $\Delta c^{\text{par}}$, wrapped in [`TapeScope::rollback_on_err`].
pub fn try_par_curve_shock_vector<T: Real>(
    shock: &ParCurveShock,
    mats: &[f64],
    base_rates: &[T],
    shift_kind: ParShiftKind,
) -> Result<Vec<T>, ScenarioStressError> {
    TapeScope::rollback_on_err(|| {
        if mats.is_empty()
            || base_rates.len() != mats.len()
            || mats.iter().any(|t| !t.is_finite() || *t <= 0.0)
            || base_rates.iter().any(|r| !r.all_lanes_finite())
        {
            return Err(inv("invalid par shock inputs"));
        }
        let (t_min, t_max) = mats
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &t| {
                (a.min(t), b.max(t))
            });
        let span = t_max - t_min;
        let frac = |num: f64, den: f64| (num / den).clamp(0.0, 1.0);
        let mut out = Vec::with_capacity(mats.len());
        for (i, (&t, &b)) in mats.iter().zip(base_rates).enumerate() {
            let r = match shock {
                ParCurveShock::Parallel(s) if s.is_finite() => *s,
                ParCurveShock::Steepener {
                    short_shift: s0,
                    long_shift: s1,
                } if s0.is_finite() && s1.is_finite() => {
                    let u = if span == 0. {
                        0.5
                    } else {
                        frac(t - t_min, span)
                    };
                    (1.0 - u) * s0 + u * s1
                }
                ParCurveShock::Butterfly {
                    wing_shift: w0,
                    belly_shift: b0,
                    belly_years: by,
                } if w0.is_finite() && b0.is_finite() && by.is_finite() && *by > 0.0 => {
                    let w = if span == 0. || t == *by {
                        1.0
                    } else if t < *by {
                        frac(t - t_min, *by - t_min)
                    } else {
                        frac(t_max - t, t_max - *by)
                    };
                    (1.0 - w) * w0 + w * b0
                }
                ParCurveShock::Twist {
                    magnitude: mag,
                    pivot_years: piv,
                } if mag.is_finite() && piv.is_finite() && *piv > 0.0 => {
                    let radius = (t_max - *piv).abs().max((*piv - t_min).abs());
                    if radius == 0. {
                        0.
                    } else {
                        mag * ((t - *piv) / radius)
                    }
                }
                ParCurveShock::Custom(v) if v.len() == mats.len() && v[i].is_finite() => v[i],
                _ => return Err(inv("invalid par curve shock")),
            };
            let dc = match shift_kind {
                ParShiftKind::Absolute => T::from_f64(r),
                ParShiftKind::Relative => b * T::from_f64(r),
            };
            if !dc.all_lanes_finite() {
                return Err(inv("non-finite par shift"));
            }
            out.push(dc);
        }
        Ok(out)
    })
}

#[derive(Clone, Debug, PartialEq)]
pub struct ParCurveStressEntry {
    pub shock: ParCurveShock,
    pub shift_kind: ParShiftKind,
    pub target_curve_idx: Option<usize>,
}

impl ParCurveStressEntry {
    pub fn new(shock: ParCurveShock, shift_kind: ParShiftKind) -> Self {
        Self {
            shock,
            shift_kind,
            target_curve_idx: None,
        }
    }
    pub fn absolute(shock: ParCurveShock) -> Self {
        Self::new(shock, ParShiftKind::Absolute)
    }
    pub fn relative(shock: ParCurveShock) -> Self {
        Self::new(shock, ParShiftKind::Relative)
    }
    pub fn for_curve(mut self, c: usize) -> Self {
        self.target_curve_idx = Some(c);
        self
    }
}

/// FX spot stress shift (absolute delta or relative fractional shift).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ParSpotShock {
    Absolute(f64),
    Relative(f64),
}

impl ParSpotShock {
    pub fn apply(self, base: f64) -> Result<f64, ScenarioStressError> {
        if !base.is_finite() || base <= 0. {
            return Err(inv(format!("invalid base FX spot {base}")));
        }
        let s = match self {
            Self::Absolute(d) => base + d,
            Self::Relative(r) => base.mul_add(r, base),
        };
        if !s.is_finite() || s <= 0.0 {
            return Err(inv(format!("invalid stressed FX spot {s}")));
        }
        Ok(s)
    }
}

/// Named par stress scenario spanning IR curves, par CDS spreads, and FX spots.
#[derive(Clone, Debug, PartialEq)]
pub struct ParStressScenarioSpec {
    pub name: String,
    pub ir_group_shocks: BTreeMap<usize, ParCurveStressEntry>,
    pub credit_shocks: BTreeMap<String, ParCurveStressEntry>,
    pub fx_spot_shocks: BTreeMap<usize, ParSpotShock>,
}

impl ParStressScenarioSpec {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            ir_group_shocks: BTreeMap::new(),
            credit_shocks: BTreeMap::new(),
            fx_spot_shocks: BTreeMap::new(),
        }
    }
    pub fn with_ir_shock(mut self, g: usize, e: ParCurveStressEntry) -> Self {
        self.ir_group_shocks.insert(g, e);
        self
    }
    pub fn with_ir_parallel(self, g: usize, s: f64) -> Self {
        self.with_ir_shock(g, ParCurveStressEntry::absolute(ParCurveShock::Parallel(s)))
    }
    pub fn with_credit_shock(mut self, name: impl Into<String>, e: ParCurveStressEntry) -> Self {
        self.credit_shocks.insert(name.into(), e);
        self
    }
    pub fn with_credit_parallel(self, name: impl Into<String>, s: f64) -> Self {
        self.with_credit_shock(
            name,
            ParCurveStressEntry::absolute(ParCurveShock::Parallel(s)),
        )
    }
    pub fn with_fx_shock(mut self, fx_idx: usize, shock: ParSpotShock) -> Self {
        self.fx_spot_shocks.insert(fx_idx, shock);
        self
    }
}

#[derive(Clone, Debug)]
pub enum CreditDiscountLink {
    SnapshotCurve {
        curve_group: usize,
        disc_curve_idx: usize,
    },
    Fixed(DiscountCurve<f64>),
}

#[derive(Clone, Debug)]
pub struct ParCreditCurveSpec {
    pub name: String,
    pub base_curve: SurvivalProbabilityCurve<f64>,
    pub discount_link: CreditDiscountLink,
    pub instruments: Vec<ParCdsInstrument>,
    pub pillar_kind: CreditZeroPillarKind,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ParStressConversionConfig {
    pub bootstrap_tolerance: f64,
    pub max_iterations: usize,
    pub regularization: ParJacobianRegularization,
}

impl Default for ParStressConversionConfig {
    fn default() -> Self {
        Self {
            bootstrap_tolerance: 1e-13,
            max_iterations: 50,
            regularization: ParJacobianRegularization::default(),
        }
    }
}

/// Conversion diagnostics for an IR curve group or credit curve (Linearized vs Exact).
#[derive(Clone, Debug, PartialEq)]
pub struct ParCurveConversionResult {
    pub base_par_quotes: Vec<f64>,
    pub par_shifts: Vec<f64>,
    pub target_par_quotes: Vec<f64>,
    pub delta_zero_linearized: Vec<f64>,
    pub delta_zero_exact: Vec<f64>,
    pub linearized_implied_par: Vec<f64>,
    pub exact_implied_par: Vec<f64>,
    pub linearized_max_par_error: f64,
    pub exact_max_par_error: f64,
    pub exact_iterations: usize,
}

#[derive(Clone, Debug)]
pub struct ConvertedStressMarket {
    pub snapshot: MultiCurveMarketSnapshot,
    pub ir_curves: BTreeMap<usize, Vec<DiscountCurve<f64>>>,
    pub credit_curves: BTreeMap<String, SurvivalProbabilityCurve<f64>>,
}

impl ConvertedStressMarket {
    fn disc<'a>(
        &'a self,
        g: usize,
        d: usize,
        fb: &'a DiscountCurve<f64>,
    ) -> &'a DiscountCurve<f64> {
        self.ir_curves.get(&g).and_then(|v| v.get(d)).unwrap_or(fb)
    }
}

#[derive(Clone, Debug)]
pub struct ParStressConversionReport {
    pub scenario_name: String,
    pub linearized: ConvertedStressMarket,
    pub exact: ConvertedStressMarket,
    pub ir_conversions: BTreeMap<usize, ParCurveConversionResult>,
    pub credit_conversions: BTreeMap<String, ParCurveConversionResult>,
    pub fx_spot_shifts: BTreeMap<usize, f64>,
}

#[derive(Clone, Debug)]
pub struct ParStressPnlReport {
    pub scenario_name: String,
    /// Full revaluations use the same zero-curve representation for the
    /// base and both stressed markets. Taylor sensitivities use par quotes.
    pub base_npv: f64,
    pub exact_reval_npv: f64,
    pub exact_reval_pnl: f64,
    pub linearized_reval_npv: f64,
    pub linearized_reval_pnl: f64,
    pub par_delta_pnl: f64,
    pub par_gamma_pnl: f64,
    pub par_taylor_pnl: f64,
    pub par_to_zero_convexity_pnl: f64,
    pub exact_vs_taylor_error: f64,
    pub linearized_vs_exact_rel_diff: Option<f64>,
    pub taylor_vs_exact_rel_diff: Option<f64>,
    pub conversion: ParStressConversionReport,
}

#[derive(Clone, Debug)]
struct PreparedIrGroup {
    name: String,
    base_curves: Vec<DiscountCurve<f64>>,
    par_instruments: Vec<ParCurveInstrument>,
    maturities: Vec<f64>,
    instrument_curve_indices: Vec<usize>,
    quote_transforms: Vec<(f64, f64)>,
    converter: ZeroToParConverter,
}

#[derive(Clone, Debug)]
struct PreparedCreditCurve {
    base_curve: SurvivalProbabilityCurve<f64>,
    discount_link: CreditDiscountLink,
    base_discount: DiscountCurve<f64>,
    instruments: Vec<ParCdsInstrument>,
    pillar_kind: CreditZeroPillarKind,
    converter: ZeroToParConverter,
}

struct NewtonSolution<S> {
    x: Vec<f64>,
    state: S,
    values: Vec<f64>,
    max_err: f64,
    iterations: usize,
}

fn damped_newton_solve<S, F>(
    label: &str,
    mut x: Vec<f64>,
    targets: &[f64],
    cfg: &ParStressConversionConfig,
    cap_weights: Option<&[f64]>,
    mut eval: F,
) -> Result<NewtonSolution<S>, ScenarioStressError>
where
    F: FnMut(&[f64]) -> Result<(ZeroToParConverter, S), ScenarioStressError>,
{
    let (tol, max_iter, non_neg) = (
        cfg.bootstrap_tolerance,
        cfg.max_iterations,
        cap_weights.is_none(),
    );
    let l2 = |v: &[f64]| {
        v.iter()
            .zip(targets)
            .fold(0.0_f64, |norm, (&a, &b)| norm.hypot(a - b))
    };
    let fail = |msg: String, r: f64| ScenarioStressError::BootstrapFailed(label.into(), msg, r);
    let (mut conv, mut state) = eval(&x)?;
    for iter in 0..max_iter {
        let values = conv.base_par_rates().to_vec();
        let max_err = max_abs_diff(&values, targets);
        if max_err <= tol {
            return Ok(NewtonSolution {
                x,
                state,
                values,
                max_err,
                iterations: iter,
            });
        }
        let norm_res = l2(&values);
        let step = conv.convert_par_stress_to_zero_shifts(&vec_sub(targets, &values))?;
        let mut alpha = cap_weights.map_or(1.0, |ws| {
            let mx = step
                .iter()
                .zip(ws)
                .fold(0.0_f64, |m, (&s, &w)| m.max((s * w).abs()));
            if mx > 5.0 { 5.0 / mx } else { 1.0 }
        });
        let mut accepted = None;
        for _ in 0..32 {
            let cand: Vec<f64> = x
                .iter()
                .zip(&step)
                .map(|(&xi, &si)| {
                    if non_neg {
                        (xi + alpha * si).max(0.0)
                    } else {
                        xi + alpha * si
                    }
                })
                .collect();
            if let Ok((nc, ns)) = eval(&cand) {
                let cv = nc.base_par_rates();
                if max_abs_diff(cv, targets) <= tol || l2(cv) < (1.0 - 1e-4 * alpha) * norm_res {
                    accepted = Some((cand, nc, ns));
                    break;
                }
            }
            alpha *= 0.5;
        }
        let Some((nx, nc, ns)) = accepted else {
            return Err(fail("line search stalled".into(), max_err));
        };
        (x, conv, state) = (nx, nc, ns);
    }
    let values = conv.base_par_rates().to_vec();
    let max_err = max_abs_diff(&values, targets);
    if max_err <= tol {
        Ok(NewtonSolution {
            x,
            state,
            values,
            max_err,
            iterations: max_iter,
        })
    } else {
        Err(fail(format!("exceeded {max_iter} iters"), max_err))
    }
}

fn avg_hazards(c: &SurvivalProbabilityCurve<f64>) -> Vec<f64> {
    let (mut out, mut cum, mut prev) = (Vec::with_capacity(c.pillar_times.len()), 0.0, 0.0);
    for (&t, &h) in c.pillar_times.iter().zip(&c.hazard_rates) {
        cum += h * (t - prev);
        out.push(cum / t);
        prev = t;
    }
    out
}

fn finish_conv<S>(
    base_par_quotes: Vec<f64>,
    par_shifts: Vec<f64>,
    delta_zero_linearized: Vec<f64>,
    linearized_implied_par: Vec<f64>,
    delta_zero_exact: Vec<f64>,
    sol: NewtonSolution<S>,
) -> (S, ParCurveConversionResult) {
    let target_par_quotes = vec_add(&base_par_quotes, &par_shifts);
    let linearized_max_par_error = max_abs_diff(&linearized_implied_par, &target_par_quotes);
    let res = ParCurveConversionResult {
        base_par_quotes,
        par_shifts,
        target_par_quotes,
        delta_zero_linearized,
        delta_zero_exact,
        linearized_implied_par,
        exact_implied_par: sol.values,
        linearized_max_par_error,
        exact_max_par_error: sol.max_err,
        exact_iterations: sol.iterations,
    };
    (sol.state, res)
}

/// Par-to-zero stress scenario converter (`orea/engine/parstressscenarioconverter.hpp`).
#[derive(Clone, Debug)]
pub struct ParStressScenarioConverter {
    par_base_snapshot: MultiCurveMarketSnapshot,
    base_zero_snapshot: MultiCurveMarketSnapshot,
    ir_groups: BTreeMap<usize, PreparedIrGroup>,
    credit_curves: BTreeMap<String, PreparedCreditCurve>,
    config: ParStressConversionConfig,
}

impl ParStressScenarioConverter {
    /// Build a converter from a par-quoted [`MultiCurveMarketSnapshot`] and optional credit curves.
    pub fn from_snapshot(
        base_snapshot: MultiCurveMarketSnapshot,
        credit_specs: Vec<ParCreditCurveSpec>,
        config: ParStressConversionConfig,
    ) -> Result<Self, ScenarioStressError> {
        let all: Vec<usize> = (0..base_snapshot.curve_groups.len()).collect();
        Self::try_new(base_snapshot, &all, credit_specs, config)
    }

    /// Build a converter from a par-quoted [`MultiCurveMarketSnapshot`] with explicit
    /// [`CustomParStressDescriptor`] metadata keyed by [`MultiCurveInstrument::Custom`] `tag`.
    pub fn from_snapshot_with_custom_descriptors(
        base_snapshot: MultiCurveMarketSnapshot,
        credit_specs: Vec<ParCreditCurveSpec>,
        custom_descriptors: BTreeMap<u64, CustomParStressDescriptor>,
        config: ParStressConversionConfig,
    ) -> Result<Self, ScenarioStressError> {
        let all: Vec<usize> = (0..base_snapshot.curve_groups.len()).collect();
        Self::try_new_with_custom_descriptors(
            base_snapshot,
            &all,
            credit_specs,
            custom_descriptors,
            config,
        )
    }

    /// Build a converter registering `ir_group_indices` from `base_snapshot` plus `credit_specs`.
    pub fn try_new(
        base_snapshot: MultiCurveMarketSnapshot,
        ir_group_indices: &[usize],
        credit_specs: Vec<ParCreditCurveSpec>,
        config: ParStressConversionConfig,
    ) -> Result<Self, ScenarioStressError> {
        Self::try_new_with_custom_descriptors(
            base_snapshot,
            ir_group_indices,
            credit_specs,
            BTreeMap::new(),
            config,
        )
    }

    /// Build a converter registering `ir_group_indices` from `base_snapshot`, `credit_specs`,
    /// and optional explicit [`CustomParStressDescriptor`] overrides keyed by `Custom::tag`.
    pub fn try_new_with_custom_descriptors(
        base_snapshot: MultiCurveMarketSnapshot,
        ir_group_indices: &[usize],
        credit_specs: Vec<ParCreditCurveSpec>,
        custom_descriptors: BTreeMap<u64, CustomParStressDescriptor>,
        config: ParStressConversionConfig,
    ) -> Result<Self, ScenarioStressError> {
        if !config.bootstrap_tolerance.is_finite()
            || config.bootstrap_tolerance <= 0.0
            || config.bootstrap_tolerance > 1e-11
            || config.max_iterations == 0
        {
            return Err(inv("invalid tolerance or max_iterations"));
        }
        base_snapshot.validate()?;
        let mut dag = MultiCurvePortfolioDag::new();
        dag.evaluate_portfolio(&[], &base_snapshot)?;
        let (mut ir_groups, mut par_base, mut zero_base) =
            (BTreeMap::new(), base_snapshot.clone(), base_snapshot);
        for &g_idx in ir_group_indices {
            if g_idx >= par_base.curve_groups.len() || ir_groups.contains_key(&g_idx) {
                return Err(inv(format!("invalid/duplicate IR group {g_idx}")));
            }
            let curves = dag
                .cached_curve_group(g_idx)
                .ok_or(MultiCurvePortfolioError::CacheUnavailable)?
                .system
                .curves
                .clone();
            let g_spec = &par_base.curve_groups[g_idx];
            let (
                mut par_instruments,
                mut instrument_curve_indices,
                mut maturities,
                mut quote_transforms,
            ) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            for (inst, &base_q) in g_spec.instruments.iter().zip(&g_spec.quotes) {
                let (p, ci, m, qx) = map_ir_inst(inst, base_q, &curves, &custom_descriptors)?;
                par_instruments.push(p);
                instrument_curve_indices.push(ci);
                maturities.push(m);
                quote_transforms.push(qx);
            }
            let converter = ZeroToParConverter::from_discount_curves(
                &curves,
                &par_instruments,
                config.regularization,
            )?;
            let name = g_spec.name.clone();
            zero_base.curve_groups[g_idx] = zero_rate_group_spec(&name, g_idx, &curves);
            par_base.curve_groups[g_idx].quotes = converter
                .base_par_rates()
                .iter()
                .zip(&quote_transforms)
                .map(|(&r, &(q_scale, q_offset))| q_offset + q_scale * r)
                .collect();
            par_base.curve_groups[g_idx].options = GlobalBootstrapOptions {
                accuracy: 1e-14,
                ..GlobalBootstrapOptions::default()
            };
            ir_groups.insert(
                g_idx,
                PreparedIrGroup {
                    name,
                    base_curves: curves,
                    par_instruments,
                    maturities,
                    instrument_curve_indices,
                    quote_transforms,
                    converter,
                },
            );
        }
        let mut credit_curves = BTreeMap::new();
        for cs in credit_specs {
            if credit_curves.contains_key(&cs.name) {
                return Err(inv(format!("duplicate credit '{}'", cs.name)));
            }
            let base_discount = match &cs.discount_link {
                CreditDiscountLink::SnapshotCurve {
                    curve_group: g,
                    disc_curve_idx: d,
                } => dag
                    .cached_curve_group(*g)
                    .and_then(|c| c.system.curves.get(*d))
                    .ok_or_else(|| inv("credit discount link out of range"))?
                    .clone(),
                CreditDiscountLink::Fixed(d) => d.clone(),
            };
            let converter = ZeroToParConverter::from_credit_curve(
                &cs.base_curve,
                &base_discount,
                &cs.instruments,
                cs.pillar_kind,
                config.regularization,
            )?;
            credit_curves.insert(
                cs.name,
                PreparedCreditCurve {
                    base_curve: cs.base_curve,
                    discount_link: cs.discount_link,
                    base_discount,
                    instruments: cs.instruments,
                    pillar_kind: cs.pillar_kind,
                    converter,
                },
            );
        }
        Ok(Self {
            par_base_snapshot: par_base,
            base_zero_snapshot: zero_base,
            ir_groups,
            credit_curves,
            config,
        })
    }

    pub fn par_base_snapshot(&self) -> &MultiCurveMarketSnapshot {
        &self.par_base_snapshot
    }
    pub fn base_zero_snapshot(&self) -> &MultiCurveMarketSnapshot {
        &self.base_zero_snapshot
    }
    pub fn ir_converter(&self, g: usize) -> Option<&ZeroToParConverter> {
        self.ir_groups.get(&g).map(|x| &x.converter)
    }
    pub fn credit_converter(&self, name: &str) -> Option<&ZeroToParConverter> {
        self.credit_curves.get(name).map(|x| &x.converter)
    }

    fn resolve_ir_shifts(
        g: &PreparedIrGroup,
        e: &ParCurveStressEntry,
    ) -> Result<Vec<f64>, ScenarioStressError> {
        let base = g.converter.base_par_rates();
        let Some(tc) = e.target_curve_idx else {
            return try_par_curve_shock_vector(&e.shock, &g.maturities, base, e.shift_kind);
        };
        let (mut idx, mut mats, mut sub) = (Vec::new(), Vec::new(), Vec::new());
        for (i, &c) in g.instrument_curve_indices.iter().enumerate() {
            if c == tc {
                idx.push(i);
                mats.push(g.maturities[i]);
                sub.push(base[i]);
            }
        }
        if idx.is_empty() {
            return Err(inv(format!("no instruments on curve {tc}")));
        }
        let dc = try_par_curve_shock_vector(&e.shock, &mats, &sub, e.shift_kind)?;
        let mut full = vec![0.0; base.len()];
        idx.iter().zip(dc).for_each(|(&i, s)| full[i] = s);
        Ok(full)
    }

    /// Convert `spec` into both Linearized Inverse-Jacobian and Exact Nonlinear Re-Bootstrapped markets.
    pub fn convert_scenario(
        &self,
        spec: &ParStressScenarioSpec,
    ) -> Result<ParStressConversionReport, ScenarioStressError> {
        let fx_len = self.base_zero_snapshot.fx_spots.len();
        if spec
            .ir_group_shocks
            .keys()
            .any(|g| !self.ir_groups.contains_key(g))
            || spec
                .credit_shocks
                .keys()
                .any(|n| !self.credit_curves.contains_key(n))
            || spec.fx_spot_shocks.keys().any(|&f| f >= fx_len)
        {
            return Err(inv("unknown IR group, credit curve, or FX index"));
        }
        let mut linearized = ConvertedStressMarket {
            snapshot: self.base_zero_snapshot.clone(),
            ir_curves: BTreeMap::new(),
            credit_curves: BTreeMap::new(),
        };
        let mut exact = linearized.clone();
        let (mut ir_conversions, mut credit_conversions) = (BTreeMap::new(), BTreeMap::new());
        let mut ir_dz_lin: BTreeMap<usize, Vec<f64>> = BTreeMap::new();
        for (&g_idx, g) in &self.ir_groups {
            let base_pars = g.converter.base_par_rates().to_vec();
            let shifts = spec.ir_group_shocks.get(&g_idx).map_or_else(
                || Ok(vec![0.0; base_pars.len()]),
                |e| Self::resolve_ir_shifts(g, e),
            )?;
            let targets = vec_add(&base_pars, &shifts);
            let dz_lin = g.converter.convert_par_stress_to_zero_shifts(&shifts)?;
            ir_dz_lin.insert(g_idx, dz_lin.clone());
            let lin_curves = apply_zero_shifts_to_curves(&g.base_curves, &dz_lin)?;
            let lin_pars: Vec<f64> = g
                .par_instruments
                .iter()
                .map(|i| i.try_par_rate(&lin_curves))
                .collect::<Result<_, _>>()?;
            let times: Vec<f64> = g
                .base_curves
                .iter()
                .flat_map(|c| &c.times)
                .copied()
                .collect();
            let sol = damped_newton_solve(
                &format!("IR '{}'", g.name),
                dz_lin.clone(),
                &targets,
                &self.config,
                Some(&times),
                |dz| {
                    let cs = apply_zero_shifts_to_curves(&g.base_curves, dz)?;
                    let cv = with_tikhonov_fb(|r| {
                        ZeroToParConverter::from_discount_curves(&cs, &g.par_instruments, r)
                    })?;
                    Ok((cv, cs))
                },
            )?;
            let dz_ex = sol.x.clone();
            let base_z = &self.base_zero_snapshot.curve_groups[g_idx].quotes;
            linearized.snapshot.curve_groups[g_idx].quotes = vec_add(base_z, &dz_lin);
            exact.snapshot.curve_groups[g_idx].quotes = vec_add(base_z, &dz_ex);
            let (ex_curves, res) = finish_conv(base_pars, shifts, dz_lin, lin_pars, dz_ex, sol);
            linearized.ir_curves.insert(g_idx, lin_curves);
            exact.ir_curves.insert(g_idx, ex_curves);
            ir_conversions.insert(g_idx, res);
        }
        let mut fx_spot_shifts = BTreeMap::new();
        for (&fx_idx, &shock) in &spec.fx_spot_shocks {
            let base_spot = self.base_zero_snapshot.fx_spots[fx_idx];
            let stressed = shock.apply(base_spot)?;
            linearized.snapshot.fx_spots[fx_idx] = stressed;
            exact.snapshot.fx_spots[fx_idx] = stressed;
            fx_spot_shifts.insert(fx_idx, stressed - base_spot);
        }
        linearized.snapshot.validate()?;
        exact.snapshot.validate()?;
        for (name, c) in &self.credit_curves {
            let (ld, ed) = match &c.discount_link {
                CreditDiscountLink::SnapshotCurve {
                    curve_group: g,
                    disc_curve_idx: d,
                } => (
                    linearized.disc(*g, *d, &c.base_discount),
                    exact.disc(*g, *d, &c.base_discount),
                ),
                CreditDiscountLink::Fixed(_) => (&c.base_discount, &c.base_discount),
            };
            let base_s = c.converter.base_par_rates().to_vec();
            let mats: Vec<f64> = c
                .instruments
                .iter()
                .map(|i| *i.payment_times.last().unwrap_or(&0.0))
                .collect();
            let shifts = spec.credit_shocks.get(name).map_or_else(
                || Ok(vec![0.0; base_s.len()]),
                |e| try_par_curve_shock_vector(&e.shock, &mats, &base_s, e.shift_kind),
            )?;
            let targets = vec_add(&base_s, &shifts);
            if targets.iter().any(|s| !s.is_finite() || *s < 0.0) {
                return Err(inv(format!("negative target CDS spread on '{name}'")));
            }
            let mut rhs = shifts.clone();
            if let CreditDiscountLink::SnapshotCurve {
                curve_group: g,
                disc_curve_idx: d,
            } = &c.discount_link
                && let (Some(g_spec), Some(dz_grp)) = (self.ir_groups.get(g), ir_dz_lin.get(g))
                && *d < g_spec.base_curves.len()
            {
                let off: usize = g_spec.base_curves[..*d]
                    .iter()
                    .map(|crv| crv.times.len())
                    .sum();
                let base_dc = &g_spec.base_curves[*d];
                let dz_d = &dz_grp[off..off + base_dc.times.len()];
                if dz_d.iter().any(|&z| z != 0.0) {
                    let seed = Dual::<1>::variable(0.0, 0);
                    let dfs_d1: Vec<Dual<1>> = base_dc
                        .times
                        .iter()
                        .zip(&base_dc.discounts)
                        .zip(dz_d)
                        .map(|((&t, &p), &dz)| Dual::<1>::from_f64(p) - seed * (t * p * dz))
                        .collect();
                    let disc_d1 = DiscountCurve::try_new(
                        base_dc.reference_date,
                        base_dc.times.clone(),
                        dfs_d1,
                    )
                    .map_err(|e| ParSensitivityError::Curve(e.to_string()))?;
                    let cred_d0 = SurvivalProbabilityCurve::try_new(
                        c.base_curve.reference_date,
                        c.base_curve.pillar_times.clone(),
                        c.base_curve
                            .hazard_rates
                            .iter()
                            .map(|&h| Dual::<1>::from_f64(h))
                            .collect(),
                    )
                    .map_err(|e| ScenarioStressError::Credit(e.to_string()))?;
                    for (i, inst) in c.instruments.iter().enumerate() {
                        rhs[i] -= inst.try_par_spread(&disc_d1, &cred_d0)?.d[0];
                    }
                }
            }
            let dh_lin = c.converter.convert_par_stress_to_zero_shifts(&rhs)?;
            let lin_curve =
                apply_hazard_shifts_to_credit_curve(&c.base_curve, &dh_lin, c.pillar_kind)?;
            let lin_s: Vec<f64> = c
                .instruments
                .iter()
                .map(|i| i.try_par_spread(ld, &lin_curve))
                .collect::<Result<_, _>>()?;
            let x0: Vec<f64> = lin_curve
                .hazard_rates
                .iter()
                .zip(&targets)
                .map(|(&h, &t)| match (t == 0.0, h > 0.0) {
                    (true, _) => 0.0,
                    (_, true) => h,
                    (_, false) => 1e-8,
                })
                .collect();
            let pk = CreditZeroPillarKind::PiecewiseHazardRate;
            let sol = damped_newton_solve(
                &format!("credit '{name}'"),
                x0,
                &targets,
                &self.config,
                None,
                |lam| {
                    let cr = SurvivalProbabilityCurve::try_new(
                        c.base_curve.reference_date,
                        c.base_curve.pillar_times.clone(),
                        lam.to_vec(),
                    )
                    .map_err(|e| ScenarioStressError::Credit(e.to_string()))?;
                    let cv = with_tikhonov_fb(|r| {
                        ZeroToParConverter::from_credit_curve(&cr, ed, &c.instruments, pk, r)
                    })?;
                    Ok((cv, cr))
                },
            )?;
            let dh_ex = if c.pillar_kind == CreditZeroPillarKind::PiecewiseHazardRate {
                vec_sub(&sol.x, &c.base_curve.hazard_rates)
            } else {
                vec_sub(&avg_hazards(&sol.state), &avg_hazards(&c.base_curve))
            };
            let (ex_curve, res) = finish_conv(base_s, shifts, dh_lin, lin_s, dh_ex, sol);
            linearized.credit_curves.insert(name.clone(), lin_curve);
            exact.credit_curves.insert(name.clone(), ex_curve);
            credit_conversions.insert(name.clone(), res);
        }
        Ok(ParStressConversionReport {
            scenario_name: spec.name.clone(),
            linearized,
            exact,
            ir_conversions,
            credit_conversions,
            fx_spot_shifts,
        })
    }

    pub fn evaluate_stress_pnl(
        &self,
        dag: &mut MultiCurvePortfolioDag,
        trades: &[MultiCurveTrade],
        spec: &ParStressScenarioSpec,
    ) -> Result<ParStressPnlReport, ScenarioStressError> {
        Ok(self
            .evaluate_stress_scenarios(dag, trades, std::slice::from_ref(spec))?
            .remove(0))
    }

    pub fn evaluate_stress_scenarios(
        &self,
        dag: &mut MultiCurvePortfolioDag,
        trades: &[MultiCurveTrade],
        specs: &[ParStressScenarioSpec],
    ) -> Result<Vec<ParStressPnlReport>, ScenarioStressError> {
        let par_base = dag.evaluate_with_quote_hessian(trades, &self.par_base_snapshot)?;
        if specs.is_empty() {
            return Ok(Vec::new());
        }
        let base = BookMarks::evaluate(dag, trades, &self.base_zero_snapshot)?;
        let base_npv = base.total;
        let engine = PnlExplainEngine::new();
        let mut reports = Vec::with_capacity(specs.len());
        for spec in specs {
            let conversion = self.convert_scenario(spec)?;
            let exact = BookMarks::evaluate(dag, trades, &conversion.exact.snapshot)?;
            let linear = BookMarks::evaluate(dag, trades, &conversion.linearized.snapshot)?;
            let (exact_reval_npv, linearized_reval_npv) = (exact.total, linear.total);
            let mut dq = vec![0.0; par_base.layout.total_factors];
            for (&g, c) in &conversion.ir_conversions {
                let range = par_base.layout.curve_quote_range(g);
                let q_xforms = &self.ir_groups[&g].quote_transforms;
                for ((dst, &(q_scale, _)), &shift) in
                    dq[range].iter_mut().zip(q_xforms).zip(&c.par_shifts)
                {
                    *dst = q_scale * shift;
                }
            }
            for (&fx_idx, &shift) in &conversion.fx_spot_shifts {
                dq[par_base.layout.fx_spot_index(fx_idx)] = shift;
            }
            let tp = engine.evaluate_historical_taylor_pnls(&par_base, &[dq])?[0];
            let (ex_pnl, lin_pnl) = (exact.pnl_from(&base), linear.pnl_from(&base));
            let (conv_pnl, err_t, denom) = (
                exact.pnl_from(&linear),
                ex_pnl - tp.total_taylor_pnl,
                ex_pnl.abs(),
            );
            if ![ex_pnl, lin_pnl, conv_pnl, err_t]
                .into_iter()
                .all(f64::is_finite)
            {
                return Err(inv("non-finite par stress P&L"));
            }
            reports.push(ParStressPnlReport {
                scenario_name: spec.name.clone(),
                base_npv,
                exact_reval_npv,
                exact_reval_pnl: ex_pnl,
                linearized_reval_npv,
                linearized_reval_pnl: lin_pnl,
                par_delta_pnl: tp.first_order_delta_pnl,
                par_gamma_pnl: tp.second_order_gamma_pnl,
                par_taylor_pnl: tp.total_taylor_pnl,
                par_to_zero_convexity_pnl: conv_pnl,
                exact_vs_taylor_error: err_t,
                linearized_vs_exact_rel_diff: (denom > 1e-15).then_some(conv_pnl.abs() / denom),
                taylor_vs_exact_rel_diff: (denom > 1e-15).then_some(err_t.abs() / denom),
                conversion,
            });
        }
        Ok(reports)
    }
}
