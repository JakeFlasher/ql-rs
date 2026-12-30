//! State-conditional Cross-Asset Model implied term structures
//! (`CrossAssetImpliedTermStructures`, `CamImpliedYieldCurve`, `CamImpliedSwaptionVol`,
//! `CamImpliedFxVol`, `CamImpliedEqVol`) and closed-form cross-asset LGM equity option
//! pricing (`AnalyticCrossAssetLgmEqEngine`, matching ORE `AnalyticXAssetLgmEquityOptionEngine`
//! plus native, composite, and quanto cross-currency settlement modes).

use super::jy_and_cirpp::{CrCirppComponent, InfJyComponent};
use super::lgm1f::{IrLgm1fParametrization, merge_sorted_knots, price_swaption_with_sqrt_zeta};
use super::{
    CamResult, CrossAssetCurveProvider, CrossAssetError, CrossAssetModel, cfin, check_ccy,
    checked_variance, cpos, cwin,
    fx_eq_com::{avg_piecewise_vol_sq, piecewise_rms, piecewise_variance},
    integrate_avg_clamped_1d, ir_rate_scale, req,
};
use crate::hull_white::{FixedSwaptionLeg, HwBondOptionError};
use ql_ad::{Real, TapeScope, try_ift_lift_1d_iterated};
use ql_curves::YieldTermStructure;
use ql_math::brent_solve;
use ql_time::{Date, DayCounter};
use ql_vol::{black76_undiscounted, implied_black_with_difference, implied_normal_vol};

#[inline]
fn check_fx<T: Real>(m: &CrossAssetModel<T>, j: usize) -> CamResult<()> {
    req(
        j < m.fx.len(),
        CrossAssetError::InvalidComponentIndex {
            index: j,
            count: m.fx.len(),
        },
    )
}
#[inline]
fn check_eq<T: Real>(m: &CrossAssetModel<T>, k: usize) -> CamResult<()> {
    req(
        k < m.eq.len(),
        CrossAssetError::InvalidComponentIndex {
            index: k,
            count: m.eq.len(),
        },
    )
}

fn validate_swap_schedule(t: f64, swap_start: f64, pay: &[f64], acc: &[f64]) -> CamResult<()> {
    cwin(t, swap_start, false, "swap requires 0 <= t <= swap_start")?;
    req(
        !pay.is_empty() && pay.len() == acc.len(),
        CrossAssetError::ParameterLengthMismatch("payment_times and accruals length mismatch"),
    )?;
    req(
        !pay.iter().any(|&p| !p.is_finite() || p <= swap_start)
            && !pay.windows(2).any(|w| w[1] <= w[0]),
        CrossAssetError::InvalidTimeWindow(
            "swap payment_times must be strictly increasing and > swap_start",
        ),
    )?;
    req(
        !acc.iter().any(|&a| !a.is_finite() || a <= 0.0),
        CrossAssetError::NonFiniteInput("swap accruals must be finite and > 0"),
    )
}

/// Internal absolute-time adapter exposing $P_i(t, T \mid z_i(t))$ to `price_swaption_with_sqrt_zeta`.
struct CondAbsCurve<'a, T: Real, C: YieldTermStructure<T>> {
    ir: &'a IrLgm1fParametrization<T>,
    curve: &'a C,
    t: f64,
    z: T,
}

impl<T: Real, C: YieldTermStructure<T>> YieldTermStructure<T> for CondAbsCurve<'_, T, C> {
    fn reference_date(&self) -> Date {
        self.curve.reference_date()
    }
    fn discount_factor(&self, big_t: f64) -> T {
        self.ir.discount_bond(self.curve, self.t, big_t, self.z)
    }
    fn zero_rate(&self, big_t: f64) -> T {
        // This internal adapter uses absolute dates, so its quoted
        // discount must satisfy D(T) = exp(-zero_rate(T) * T).
        if big_t == 0. {
            self.ir.short_rate(self.curve, self.t, self.z)
        } else {
            self.ir
                .conditional_log_growth(self.curve, self.t, self.z, self.t, big_t)
                .unwrap_or_else(|_| T::from_f64(f64::NAN))
                / big_t
        }
    }
    fn instantaneous_forward(&self, big_t: f64) -> T {
        let hp = self.ir.h_prime(big_t);
        self.curve.instantaneous_forward(big_t)
            + hp * self.z
            + self.ir.h(big_t) * hp * self.ir.zeta(self.t)
    }
}

// =============================================================================
// 1. State-Conditional Yield, Swaption Vol, FX Vol, and EQ Vol Structures
// =============================================================================

/// State-conditional swap par rate, annuity, and floating leg PV at horizon $(t, z_i(t))$.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CamImpliedSwapQuote<T: Real = f64> {
    pub par_rate: T,
    pub annuity: T,
    pub floating_leg_pv: T,
}

/// Swaption implied-volatility quoting convention for [`CamImpliedSwaptionVol`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CamImpliedSwaptionVolKind<T: Real = f64> {
    Normal,
    Black,
    ShiftedLognormal { shift: T },
}

/// State-conditional LGM-1F yield curve at horizon `t >= 0` and state `z_i(t)`,
/// implementing [`YieldTermStructure`] in relative tenor $\tau = T - t \ge 0$.
/// Numeric discount factors use relative tenors. The market reference date
/// remains the origin for actual dates. Dated forwards use the supplied
/// day counter for model times and accrual, and return NaN before the horizon.
#[derive(Clone, Copy, Debug)]
pub struct CamImpliedYieldCurve<'a, T: Real, C: YieldTermStructure<T>> {
    ir: &'a IrLgm1fParametrization<T>,
    initial_curve: &'a C,
    horizon: f64,
    state_z: T,
}

impl<'a, T: Real, C: YieldTermStructure<T>> CamImpliedYieldCurve<'a, T, C> {
    /// Constructs a validated conditional LGM-1F yield term structure at `(horizon, state_z)`.
    pub fn try_new(
        ir: &'a IrLgm1fParametrization<T>,
        initial_curve: &'a C,
        horizon: f64,
        state_z: T,
    ) -> CamResult<Self> {
        TapeScope::rollback_on_err(|| {
            cwin(0.0, horizon, false, "horizon t must be finite and >= 0")?;
            cfin(state_z, "LGM1F state z(t)")?;
            cpos(initial_curve.discount_factor(horizon), "P(0, t) > 0")?;
            Ok(Self {
                ir,
                initial_curve,
                horizon,
                state_z,
            })
        })
    }

    /// Updates `(horizon, state_z)` in place (matching ORE `move(t, z)`).
    pub fn move_state(&mut self, horizon: f64, state_z: T) -> CamResult<()> {
        TapeScope::rollback_on_err(|| {
            cwin(0.0, horizon, false, "horizon t must be finite and >= 0")?;
            cfin(state_z, "LGM1F state z(t)")?;
            cpos(self.initial_curve.discount_factor(horizon), "P(0, t) > 0")?;
            (self.horizon, self.state_z) = (horizon, state_z);
            Ok(())
        })
    }

    #[inline]
    pub fn horizon(&self) -> f64 {
        self.horizon
    }
    #[inline]
    pub fn state_z(&self) -> T {
        self.state_z
    }

    /// Conditional zero-coupon discount factor $P(t, T \mid z(t))$ for $T \ge t$.
    pub fn discount_bond(&self, maturity: f64) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            cwin(
                self.horizon,
                maturity,
                false,
                "discount_bond requires 0 <= t <= T",
            )?;
            let p0_t = cpos(
                self.initial_curve.discount_factor(self.horizon),
                "P(0, t) > 0",
            )?;
            let p0_m = cpos(self.initial_curve.discount_factor(maturity), "P(0, T) > 0")?;
            cpos(
                self.ir
                    .bond_from_discounts(self.horizon, maturity, self.state_z, p0_t, p0_m),
                "conditional discount factor > 0",
            )
        })
    }

    /// Conditional instantaneous forward rate $f(t, T \mid z(t))$ for $T \ge t$.
    pub fn conditional_instantaneous_forward(&self, maturity: f64) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            cwin(
                self.horizon,
                maturity,
                false,
                "forward rate requires 0 <= t <= T",
            )?;
            let f0 = cfin(
                self.initial_curve.instantaneous_forward(maturity),
                "f(0, T)",
            )?;
            let hp = self.ir.h_prime(maturity);
            cfin(
                f0 + hp * self.state_z + self.ir.h(maturity) * hp * self.ir.zeta(self.horizon),
                "conditional instantaneous forward",
            )
        })
    }

    /// Conditional simply-compounded forward Ibor rate $L(t; T_1, T_2 \mid z(t))$ ($t \le T_1 < T_2$).
    pub fn forward_ibor_rate(&self, t1: f64, t2: f64, accrual: Option<f64>) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            cwin(self.horizon, t1, false, "Ibor requires 0 <= t <= T1 < T2")?;
            cwin(t1, t2, true, "Ibor requires 0 <= t <= T1 < T2")?;
            let tau = accrual.unwrap_or(t2 - t1);
            req(
                tau.is_finite() && tau > 0.0,
                CrossAssetError::NonFiniteInput("Ibor accrual must be > 0"),
            )?;
            let log_r = self.ir.conditional_log_growth(
                self.initial_curve,
                self.horizon,
                self.state_z,
                t1,
                t2,
            )?;
            cfin(log_r.exp_m1() / tau, "conditional Ibor rate")
        })
    }

    fn floating_leg(&self, t1: f64, t2: f64, p1: T, p2: T) -> CamResult<T> {
        let gap = p1 - p2;
        if gap.val().abs() > 1e-8 * p2.val() {
            return Ok(gap);
        }
        let growth = self.ir.conditional_log_growth(
            self.initial_curve,
            self.horizon,
            self.state_z,
            t1,
            t2,
        )?;
        cfin(p2 * growth.exp_m1(), "conditional floating leg")
    }

    /// Conditional par swap rate, annuity, and floating leg PV at `(t, z(t))`.
    pub fn swap_par_rate_and_annuity(
        &self,
        swap_start: f64,
        payment_times: &[f64],
        accruals: &[f64],
    ) -> CamResult<CamImpliedSwapQuote<T>> {
        TapeScope::rollback_on_err(|| {
            validate_swap_schedule(self.horizon, swap_start, payment_times, accruals)?;
            let p_start = self.discount_bond(swap_start)?;
            let (mut annuity, mut p_end) = (T::zero(), T::zero());
            for (&tp, &tau) in payment_times.iter().zip(accruals) {
                let df = self.discount_bond(tp)?;
                annuity += df * tau;
                p_end = df;
            }
            cpos(annuity, "conditional swap annuity > 0")?;
            let flt = self.floating_leg(
                swap_start,
                payment_times[payment_times.len() - 1],
                p_start,
                p_end,
            )?;
            Ok(CamImpliedSwapQuote {
                par_rate: flt / annuity,
                annuity,
                floating_leg_pv: flt,
            })
        })
    }
}

impl<T: Real, C: YieldTermStructure<T>> YieldTermStructure<T> for CamImpliedYieldCurve<'_, T, C> {
    fn reference_date(&self) -> Date {
        self.initial_curve.reference_date()
    }
    fn discount_factor(&self, tau: f64) -> T {
        if tau <= 0.0 {
            T::one()
        } else {
            self.ir.discount_bond(
                self.initial_curve,
                self.horizon,
                self.horizon + tau,
                self.state_z,
            )
        }
    }
    fn zero_rate(&self, tau: f64) -> T {
        if tau <= 1e-12 {
            self.ir
                .short_rate(self.initial_curve, self.horizon, self.state_z)
        } else {
            let maturity = self.horizon + tau;
            if maturity == self.horizon {
                return self
                    .ir
                    .short_rate(self.initial_curve, self.horizon, self.state_z);
            }
            self.ir
                .conditional_log_growth(
                    self.initial_curve,
                    self.horizon,
                    self.state_z,
                    self.horizon,
                    maturity,
                )
                .unwrap_or_else(|_| T::from_f64(f64::NAN))
                / (maturity - self.horizon)
        }
    }
    fn forward_rate(&self, d1: Date, d2: Date, dc: DayCounter) -> T {
        let time = |date| ql_curves::curve_time(&dc, self.reference_date(), date);
        let (t1, t2) = (time(d1), time(d2));
        if !(t1.is_finite() && t2.is_finite() && t1 >= self.horizon && t2 >= self.horizon) {
            return T::from_f64(f64::NAN);
        }
        let tau = dc.year_fraction(d1, d2, None, None);
        let result = if d1 == d2 || tau.abs() < 1e-14 {
            self.conditional_instantaneous_forward(t1)
        } else {
            TapeScope::rollback_on_err(|| {
                let growth = self.ir.conditional_log_growth(
                    self.initial_curve,
                    self.horizon,
                    self.state_z,
                    t1,
                    t2,
                )?;
                cfin(growth.exp_m1() / tau, "dated conditional forward")
            })
        };
        result.unwrap_or_else(|_| T::from_f64(f64::NAN))
    }
    fn instantaneous_forward(&self, tau: f64) -> T {
        let big_t = self.horizon + tau.max(0.0);
        let hp = self.ir.h_prime(big_t);
        self.initial_curve.instantaneous_forward(big_t)
            + hp * self.state_z
            + self.ir.h(big_t) * hp * self.ir.zeta(self.horizon)
    }
}

/// State-conditional European swaption implied volatility evaluator at `(t, z_i(t))`
/// via Jamshidian decomposition on $P_i(t, \cdot \mid z_i(t))$ and $\zeta_i(T_{\mathrm{exp}}) - \zeta_i(t)$.
#[derive(Clone, Copy, Debug)]
pub struct CamImpliedSwaptionVol<'a, T: Real, C: YieldTermStructure<T>> {
    model: &'a CrossAssetModel<T>,
    ccy_idx: usize,
    initial_curve: &'a C,
    horizon: f64,
    state_z: T,
}

impl<'a, T: Real, C: YieldTermStructure<T>> CamImpliedSwaptionVol<'a, T, C> {
    /// Constructs a validated state-conditional swaption implied volatility evaluator.
    pub fn try_new(
        model: &'a CrossAssetModel<T>,
        ccy_idx: usize,
        initial_curve: &'a C,
        horizon: f64,
        state_z: T,
    ) -> CamResult<Self> {
        TapeScope::rollback_on_err(|| {
            model.validate()?;
            check_ccy(model, ccy_idx)?;
            cwin(0.0, horizon, false, "swaption vol horizon t must be >= 0")?;
            cfin(state_z, "LGM1F state z(t)")?;
            cpos(initial_curve.discount_factor(horizon), "P(0, t) > 0")?;
            Ok(Self {
                model,
                ccy_idx,
                initial_curve,
                horizon,
                state_z,
            })
        })
    }

    /// Updates `(horizon, state_z)` in place.
    pub fn move_state(&mut self, horizon: f64, state_z: T) -> CamResult<()> {
        TapeScope::rollback_on_err(|| {
            cwin(0.0, horizon, false, "swaption vol horizon t must be >= 0")?;
            cfin(state_z, "LGM1F state z(t)")?;
            cpos(self.initial_curve.discount_factor(horizon), "P(0, t) > 0")?;
            (self.horizon, self.state_z) = (horizon, state_z);
            Ok(())
        })
    }

    #[inline]
    pub fn horizon(&self) -> f64 {
        self.horizon
    }
    #[inline]
    pub fn state_z(&self) -> T {
        self.state_z
    }
    #[inline]
    pub fn currency_idx(&self) -> usize {
        self.ccy_idx
    }

    pub fn swap_par_rate_and_annuity(
        &self,
        swap_start: f64,
        payment_times: &[f64],
        accruals: &[f64],
    ) -> CamResult<CamImpliedSwapQuote<T>> {
        TapeScope::rollback_on_err(|| {
            CamImpliedYieldCurve::try_new(
                &self.model.ir[self.ccy_idx],
                self.initial_curve,
                self.horizon,
                self.state_z,
            )?
            .swap_par_rate_and_annuity(swap_start, payment_times, accruals)
        })
    }

    /// Exact conditional Jamshidian European swaption PV at `(t, z_i(t))`.
    pub fn swaption_price(
        &self,
        expiry: f64,
        swap_start: f64,
        payment_times: &[f64],
        accruals: &[f64],
        strike: Option<T>,
        is_payer: bool,
    ) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            cwin(
                self.horizon,
                expiry,
                false,
                "swaption requires 0 <= t <= expiry",
            )?;
            validate_swap_schedule(expiry, swap_start, payment_times, accruals)?;
            let q = self.swap_par_rate_and_annuity(swap_start, payment_times, accruals)?;
            let k = match strike {
                Some(kv) => cfin(kv, "swaption strike")?,
                None => q.par_rate,
            };
            let ir = &self.model.ir[self.ccy_idx];
            let cond = CondAbsCurve {
                ir,
                curve: self.initial_curve,
                t: self.horizon,
                z: self.state_z,
            };
            price_swaption_with_sqrt_zeta(
                ir,
                &cond,
                swap_start,
                payment_times,
                accruals,
                k,
                is_payer,
                ir.sqrt_zeta_increment(self.horizon, expiry),
            )
        })
    }

    fn eval_zero_var_primal(p0: f64, diff: f64, terms: &[(T, T)], dh_max: f64, x: f64) -> f64 {
        let sc = (-dh_max * x).max(0.0);
        if dh_max * x.abs() < 0.25 {
            terms.iter().fold(diff, |acc, &(wm, dhm)| {
                wm.val().mul_add((-dhm.val() * x).exp_m1(), acc)
            }) * (-sc).exp()
        } else {
            terms.iter().fold(-p0 * (-sc).exp(), |acc, &(wm, dhm)| {
                acc + wm.val() * (-dhm.val() * x - sc).exp()
            })
        }
    }

    fn zero_var_jamshidian_root(
        p0: T,
        diff: T,
        terms: &[(T, T)],
        last_accrual: f64,
        k_val: f64,
    ) -> CamResult<T> {
        let sign = diff.val().signum();
        if sign < 0.0 && 1.0 + k_val * last_accrual <= 0.0 {
            return Err(CrossAssetError::CalibrationFailed {
                step: 0,
                reason: "swaption strike below LGM1F swap-rate lower bound",
            });
        }
        let dh_min = terms[0].1.val();
        let dh_max = terms[terms.len() - 1].1.val();
        let f_primal = |x: f64| Self::eval_zero_var_primal(p0.val(), diff.val(), terms, dh_max, x);
        let mut prev = 0.;
        let mut edge = (0.1 / dh_max.max(1e-6)).clamp(1e-6, 1.);
        let bound = (700.0 / dh_min.max(1e-9)).max(edge * 4.0).max(1e6);
        while f_primal(edge * sign) * sign > 0.0 && edge < bound {
            prev = edge;
            edge = (edge * 2.0).min(bound);
        }
        if f_primal(edge * sign) * sign > 0.0 {
            return Err(CrossAssetError::CalibrationFailed {
                step: 0,
                reason: "failed to bracket zero-variance Jamshidian root",
            });
        }
        let a = (prev * sign).min(edge * sign);
        let b = (prev * sign).max(edge * sign);
        let tol = (1e-15 * diff.val().abs().min(1.0)).max(1e-30);
        let root = brent_solve(f_primal, a, b, tol, 200).map_err(|_| {
            CrossAssetError::CalibrationFailed {
                step: 0,
                reason: "zero-variance Jamshidian root solve failed",
            }
        })?;

        let sc = (-dh_max * root).max(0.0);
        let slope = terms.iter().fold(0., |s, &(w, h)| {
            s - w.val() * (-h.val() * root - sc).exp() * h.val()
        });
        let residual = |x: T| {
            if dh_max * root.abs() < 0.25 {
                terms
                    .iter()
                    .fold(diff, |acc, &(wm, dhm)| wm.mul_add((-dhm * x).exp_m1(), acc))
                    * (-sc).exp()
            } else {
                terms.iter().fold(-p0 * (-sc).exp(), |acc, &(wm, dhm)| {
                    acc + wm * (-dhm * x - sc).exp()
                })
            }
        };
        try_ift_lift_1d_iterated(root, slope, residual).map_err(|_| {
            CrossAssetError::CalibrationFailed {
                step: 0,
                reason: "zero-variance Jamshidian IFT lift failed",
            }
        })
    }

    pub fn normal_vol(
        &self,
        expiry: f64,
        swap_start: f64,
        pay: &[f64],
        acc: &[f64],
        strike: Option<T>,
    ) -> CamResult<T> {
        self.implied_vol(
            expiry,
            swap_start,
            pay,
            acc,
            strike,
            CamImpliedSwaptionVolKind::Normal,
        )
    }

    pub fn black_vol(
        &self,
        expiry: f64,
        swap_start: f64,
        pay: &[f64],
        acc: &[f64],
        strike: Option<T>,
    ) -> CamResult<T> {
        self.implied_vol(
            expiry,
            swap_start,
            pay,
            acc,
            strike,
            CamImpliedSwaptionVolKind::Black,
        )
    }

    pub fn shifted_lognormal_vol(
        &self,
        expiry: f64,
        swap_start: f64,
        pay: &[f64],
        acc: &[f64],
        strike: Option<T>,
        shift: T,
    ) -> CamResult<T> {
        self.implied_vol(
            expiry,
            swap_start,
            pay,
            acc,
            strike,
            CamImpliedSwaptionVolKind::ShiftedLognormal { shift },
        )
    }

    /// State-conditional European swaption implied volatility (normal, Black, or shifted-lognormal)
    /// with smooth short-expiry asymptotic limit as $T_{\mathrm{exp}} \to t^+$.
    pub fn implied_vol(
        &self,
        expiry: f64,
        swap_start: f64,
        payment_times: &[f64],
        accruals: &[f64],
        strike: Option<T>,
        kind: CamImpliedSwaptionVolKind<T>,
    ) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            cwin(
                self.horizon,
                expiry,
                false,
                "swaption vol requires 0 <= t <= expiry",
            )?;
            validate_swap_schedule(expiry, swap_start, payment_times, accruals)?;
            let ir = &self.model.ir[self.ccy_idx];
            let yts =
                CamImpliedYieldCurve::try_new(ir, self.initial_curve, self.horizon, self.state_z)?;
            let p0 = yts.discount_bond(swap_start)?;
            let n = payment_times.len();
            let mut legs = Vec::with_capacity(n);
            let (mut annuity, mut p_end) = (T::zero(), T::zero());
            for (&tp, &tau) in payment_times.iter().zip(accruals) {
                let pm = yts.discount_bond(tp)?;
                annuity += pm * tau;
                p_end = pm;
                legs.push((pm, tau, ir.h_increment(swap_start, tp)));
            }
            cpos(annuity, "conditional swap annuity > 0")?;
            let fwd = yts.floating_leg(swap_start, payment_times[n - 1], p0, p_end)? / annuity;
            let k = match strike {
                Some(kv) => cfin(kv, "swaption strike")?,
                None => fwd,
            };
            let shift_opt = match kind {
                CamImpliedSwaptionVolKind::Normal => None,
                CamImpliedSwaptionVolKind::Black => Some(T::zero()),
                CamImpliedSwaptionVolKind::ShiftedLognormal { shift } => {
                    req(
                        shift.all_lanes_finite() && shift.val() >= 0.0,
                        CrossAssetError::NonFiniteInput("swaption shift must be >= 0"),
                    )?;
                    Some(shift)
                }
            };
            if let Some(s) = shift_opt {
                cpos(fwd + s, "shifted forward swap rate > 0")?;
                cpos(k + s, "shifted swap strike > 0")?;
            }

            let dt = expiry - self.horizon;
            let sqrt_dz = ir.sqrt_zeta_increment(self.horizon, expiry);
            if dt > 0. && sqrt_dz.val() > 0. {
                let is_payer = k.val() >= fwd.val();
                let cond = CondAbsCurve {
                    ir,
                    curve: self.initial_curve,
                    t: self.horizon,
                    z: self.state_z,
                };
                let dt_t = T::from_f64(dt);
                // Losing the low bits of a subnormal premium corrupts IV
                // derivatives. Reprice the homogeneous payoff in larger units.
                for scale in [1., 2_f64.powi(256)] {
                    let priced: Result<T, Option<HwBondOptionError>> =
                        TapeScope::rollback_on_err(|| {
                            let leg = FixedSwaptionLeg::sample(
                                &cond,
                                swap_start,
                                payment_times,
                                accruals,
                            )
                            .map_err(Some)?;
                            let mut b = leg
                                .basket(k, is_payer, |a, b| ir.h_increment(a, b) * sqrt_dz)
                                .map_err(Some)?;
                            if scale != 1. {
                                for t in &mut b.terms {
                                    t.pv = t.pv * scale;
                                }
                            }
                            let pv = ql_vol::gaussian_exposure::positive_basket_option(
                                b.terms,
                                b.strike * scale,
                                b.diff * scale,
                                b.is_call,
                            )
                            .map_err(Some)?;
                            let amount = pv / annuity;
                            if pv.val().abs() < f64::MIN_POSITIVE
                                || amount.val().abs() < f64::MIN_POSITIVE
                            {
                                return Err(None);
                            }
                            Ok(amount)
                        });
                    let amount = match priced {
                        Ok(p) => p,
                        Err(None) => continue,
                        Err(Some(err)) => return Err(err.into()),
                    };
                    return match shift_opt {
                        None => implied_normal_vol(fwd * scale, k * scale, dt_t, amount, is_payer)
                            .map(|v| v / scale)
                            .map_err(|_| CrossAssetError::CalibrationFailed {
                                step: 0,
                                reason: "swaption normal vol inversion failed",
                            }),
                        Some(s) => implied_black_with_difference(
                            (fwd + s) * scale,
                            (k + s) * scale,
                            (fwd - k) * scale,
                            dt_t,
                            amount,
                            is_payer,
                        )
                        .map_err(|_| CrossAssetError::CalibrationFailed {
                            step: 0,
                            reason: "swaption shifted-lognormal vol inversion failed",
                        }),
                    };
                }
            }

            // Only zero time, zero variance or true underflow needs the
            // instantaneous limit.
            let alpha_bar = if dt <= 0.0 {
                ir.alpha(self.horizon)
            } else {
                sqrt_dz / dt.sqrt()
            };

            if alpha_bar.val() == 0. && !alpha_bar.has_nonzero_derivative_lanes() {
                return Ok(T::zero());
            }
            let is_atm =
                strike.is_none() || (k.val() - fwd.val()).abs() <= 1e-12 * fwd.val().abs().max(1.);
            if is_atm {
                let (mut a1, mut a2_dh) = (T::zero(), T::zero());
                for &(pm, tau, dhm) in &legs {
                    let pt_dh = pm * tau * dhm;
                    a1 += pt_dh;
                    a2_dh += pt_dh * dhm;
                }
                let (pn, _, dhn) = legs[n - 1];
                let ds_dz = (pn * dhn + fwd * a1) / annuity;
                let dist_over_x = if strike.is_none() {
                    ds_dz
                } else {
                    let d2s_dz2 = (ds_dz * a1 * 2.0 - fwd * a2_dh - pn * dhn * dhn) / annuity;
                    ds_dz + (d2s_dz2 / (ds_dz * 2.0)) * (k - fwd)
                };
                let sig_n = dist_over_x * alpha_bar;
                return Ok(match shift_opt {
                    None => sig_n,
                    Some(s) => sig_n / ((fwd + s + k + s) * 0.5),
                });
            }
            let mut terms = Vec::with_capacity(n);
            for (idx, &(pm, tau, dhm)) in legs.iter().enumerate() {
                let ci = if idx + 1 == n {
                    k * tau + T::one()
                } else {
                    k * tau
                };
                terms.push((ci * pm, dhm));
            }
            let diff = (k - fwd) * annuity;
            let x_star =
                Self::zero_var_jamshidian_root(p0, diff, &terms, accruals[n - 1], k.val())?;
            Ok(match shift_opt {
                None => ((k - fwd) / x_star) * alpha_bar,
                Some(s) => (((k - fwd) / (fwd + s)).ln_1p() / x_star) * alpha_bar,
            })
        })
    }
}

/// Conditional cross-asset FX Black implied volatility over $[t, T]$ integrating domestic LGM,
/// foreign LGM, and FX spot diffusion variance, with smooth $\Delta T \to 0^+$ limit $\sigma_{x,j}(t)$.
#[derive(Clone, Copy, Debug)]
pub struct CamImpliedFxVol<'a, T: Real = f64> {
    model: &'a CrossAssetModel<T>,
    fx_idx: usize,
    horizon: f64,
}

impl<'a, T: Real> CamImpliedFxVol<'a, T> {
    pub fn try_new(model: &'a CrossAssetModel<T>, fx_idx: usize, horizon: f64) -> CamResult<Self> {
        TapeScope::rollback_on_err(|| {
            model.validate()?;
            check_fx(model, fx_idx)?;
            cwin(0.0, horizon, false, "FX vol horizon t must be >= 0")?;
            Ok(Self {
                model,
                fx_idx,
                horizon,
            })
        })
    }

    pub fn move_time(&mut self, horizon: f64) -> CamResult<()> {
        TapeScope::rollback_on_err(|| {
            cwin(0.0, horizon, false, "FX vol horizon t must be >= 0")?;
            self.horizon = horizon;
            Ok(())
        })
    }

    #[inline]
    pub fn horizon(&self) -> f64 {
        self.horizon
    }
    #[inline]
    pub fn fx_idx(&self) -> usize {
        self.fx_idx
    }
    #[inline]
    pub fn spot_vol(&self) -> T {
        self.model.fx[self.fx_idx].sigma(self.horizon)
    }

    fn standalone(&self, maturity: f64) -> bool {
        maturity == self.horizon
            || (self.model.ir[0].is_passive_zero_on(self.horizon, maturity)
                && self.model.ir[self.fx_idx + 1].is_passive_zero_on(self.horizon, maturity))
    }

    /// Time-averaged coupled FX forward variance $V_{\mathrm{FX}}(t, T)/(T - t)$, smooth at $T = t$.
    pub fn average_variance(&self, maturity: f64) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            cwin(
                self.horizon,
                maturity,
                false,
                "FX variance requires 0 <= t <= T",
            )?;
            let ccy = self.fx_idx + 1;
            let (ir0, iri, fx) = (
                &self.model.ir[0],
                &self.model.ir[ccy],
                &self.model.fx[self.fx_idx],
            );
            if self.standalone(maturity) {
                return checked_variance(avg_piecewise_vol_sq(
                    fx.knot_times(),
                    fx.vols(),
                    self.horizon,
                    maturity,
                ));
            }
            let (f0, fi, fx_f) = (
                self.model.ir_factor_idx(0),
                self.model.ir_factor_idx(ccy),
                self.model.fx_factor_idx(self.fx_idx),
            );
            let engine = super::AnalyticCcLgmFxOptionEngine {
                ir_dom: ir0,
                ir_for: iri,
                fx,
                rho_dom_for: self.model.corr[f0][fi],
                rho_dom_fx: self.model.corr[f0][fx_f],
                rho_for_fx: self.model.corr[fi][fx_f],
            };
            if let Some(var) = super::hw_fx_variance(&engine, self.horizon, maturity) {
                return checked_variance(var / (maturity - self.horizon));
            }
            let knots = super::calibration::collect_cc_lgm_fx_knots(ir0, iri, fx.knot_times());
            let rate = super::calibration::max_pair_rate_scale(ir0, iri);
            let avg_fx = avg_piecewise_vol_sq(fx.knot_times(), fx.vols(), self.horizon, maturity);
            let avg_ir = integrate_avg_clamped_1d(
                self.horizon,
                maturity,
                &knots,
                rate,
                engine.ir_adjustment(maturity),
            );
            let tot = avg_fx + avg_ir;
            checked_variance(tot)
        })
    }

    pub fn forward_variance(&self, maturity: f64) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            cwin(
                self.horizon,
                maturity,
                false,
                "FX variance requires 0 <= t <= T",
            )?;
            if self.standalone(maturity) {
                return checked_variance(
                    self.model.fx[self.fx_idx].variance_between(self.horizon, maturity),
                );
            }
            checked_variance(self.average_variance(maturity)? * (maturity - self.horizon))
        })
    }

    /// Conditional Black FX implied volatility with the instantaneous limit at the horizon.
    pub fn implied_vol(&self, maturity: f64) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            cwin(self.horizon, maturity, false, "FX vol requires 0 <= t <= T")?;
            if self.standalone(maturity) {
                let fx = &self.model.fx[self.fx_idx];
                return cfin(
                    piecewise_rms(fx.knot_times(), fx.vols(), self.horizon, maturity),
                    "FX implied volatility",
                );
            }
            let avg = self.average_variance(maturity)?;
            Ok(if avg.val() > 0. {
                avg.sqrt()
            } else {
                T::zero()
            })
        })
    }

    pub fn conditional_forward(
        &self,
        dom_curve: &impl YieldTermStructure<T>,
        for_curve: &impl YieldTermStructure<T>,
        maturity: f64,
        z_dom: T,
        z_for: T,
        log_fx_spot: T,
    ) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            Ok(super::conditional_fx_forward(
                (&self.model.ir[0], dom_curve, z_dom),
                (&self.model.ir[self.fx_idx + 1], for_curve, z_for),
                self.horizon,
                maturity,
                self.model.fx[self.fx_idx].spot0(),
                log_fx_spot,
            )?
            .0
            .level)
        })
    }
}

/// Conditional cross-asset Equity Black implied volatility over $[t, T]$ integrating equity-ccy LGM
/// and equity spot diffusion variance, with smooth $\Delta T \to 0^+$ limit $\sigma_{S,k}(t)$.
#[derive(Clone, Copy, Debug)]
pub struct CamImpliedEqVol<'a, T: Real = f64> {
    model: &'a CrossAssetModel<T>,
    eq_idx: usize,
    horizon: f64,
}

impl<'a, T: Real> CamImpliedEqVol<'a, T> {
    pub fn try_new(model: &'a CrossAssetModel<T>, eq_idx: usize, horizon: f64) -> CamResult<Self> {
        TapeScope::rollback_on_err(|| {
            model.validate()?;
            check_eq(model, eq_idx)?;
            cwin(0.0, horizon, false, "EQ vol horizon t must be >= 0")?;
            Ok(Self {
                model,
                eq_idx,
                horizon,
            })
        })
    }

    pub fn move_time(&mut self, horizon: f64) -> CamResult<()> {
        TapeScope::rollback_on_err(|| {
            cwin(0.0, horizon, false, "EQ vol horizon t must be >= 0")?;
            self.horizon = horizon;
            Ok(())
        })
    }

    #[inline]
    pub fn horizon(&self) -> f64 {
        self.horizon
    }
    #[inline]
    pub fn eq_idx(&self) -> usize {
        self.eq_idx
    }
    #[inline]
    pub fn spot_vol(&self) -> T {
        self.model.eq[self.eq_idx].sigma(self.horizon)
    }

    fn standalone(&self, maturity: f64) -> bool {
        maturity == self.horizon
            || self.model.ir[self.model.eq[self.eq_idx].currency_idx()]
                .is_passive_zero_on(self.horizon, maturity)
    }

    /// Time-averaged coupled equity forward variance $V_{S,k}(t, T)/(T - t)$, smooth at $T = t$.
    pub fn average_variance(&self, maturity: f64) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            cwin(
                self.horizon,
                maturity,
                false,
                "EQ variance requires 0 <= t <= T",
            )?;
            let eq = &self.model.eq[self.eq_idx];
            let (ccy, ir) = (eq.currency_idx(), &self.model.ir[eq.currency_idx()]);
            if self.standalone(maturity) {
                return checked_variance(avg_piecewise_vol_sq(
                    eq.knot_times(),
                    eq.vols(),
                    self.horizon,
                    maturity,
                ));
            }
            let rho = self.model.corr[self.model.ir_factor_idx(ccy)]
                [self.model.eq_factor_idx(self.eq_idx)];
            if let Some(var) = super::hw_asset_variance(
                ir,
                rho,
                self.horizon,
                maturity,
                eq.knot_times(),
                eq.sigma(self.horizon),
            ) {
                return checked_variance(var / (maturity - self.horizon));
            }
            let knots = merge_sorted_knots(ir.knot_times(), eq.knot_times());
            let loading = ir.bond_loading(maturity);
            let avg_eq = avg_piecewise_vol_sq(eq.knot_times(), eq.vols(), self.horizon, maturity);
            let avg_ir =
                integrate_avg_clamped_1d(self.horizon, maturity, &knots, ir_rate_scale(ir), |u| {
                    let gi = loading(u);
                    gi * gi + rho * gi * eq.sigma(u.time) * 2.0
                });
            let tot = avg_eq + avg_ir;
            checked_variance(tot)
        })
    }

    pub fn forward_variance(&self, maturity: f64) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            cwin(
                self.horizon,
                maturity,
                false,
                "EQ variance requires 0 <= t <= T",
            )?;
            if self.standalone(maturity) {
                let eq = &self.model.eq[self.eq_idx];
                return checked_variance(piecewise_variance(
                    eq.knot_times(),
                    eq.vols(),
                    self.horizon,
                    maturity,
                ));
            }
            checked_variance(self.average_variance(maturity)? * (maturity - self.horizon))
        })
    }

    /// Conditional Black equity implied volatility with the instantaneous limit at the horizon.
    pub fn implied_vol(&self, maturity: f64) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            cwin(self.horizon, maturity, false, "EQ vol requires 0 <= t <= T")?;
            if self.standalone(maturity) {
                let eq = &self.model.eq[self.eq_idx];
                return cfin(
                    piecewise_rms(eq.knot_times(), eq.vols(), self.horizon, maturity),
                    "equity implied volatility",
                );
            }
            let avg = self.average_variance(maturity)?;
            Ok(if avg.val() > 0. {
                avg.sqrt()
            } else {
                T::zero()
            })
        })
    }

    pub fn conditional_forward(
        &self,
        eq_ccy_curve: &impl YieldTermStructure<T>,
        maturity: f64,
        z_eq_ccy: T,
        log_eq_spot: T,
    ) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            let eq = &self.model.eq[self.eq_idx];
            cwin(
                self.horizon,
                maturity,
                false,
                "conditional equity requires 0 <= t <= T",
            )?;
            cfin(z_eq_ccy, "equity currency IR state")?;
            let spot = super::conditional_spot(eq.spot0().val(), log_eq_spot)?;
            let growth = self.model.ir[eq.currency_idx()].conditional_log_growth(
                eq_ccy_curve,
                self.horizon,
                z_eq_ccy,
                self.horizon,
                maturity,
            )?;
            cpos((-growth).exp(), "conditional equity discount > 0")?;
            Ok(super::CamForward::new(
                spot,
                growth - eq.dividend_curve().log_growth(self.horizon, maturity)?,
            )?
            .level)
        })
    }
}

// =============================================================================
// 2. Unified State-Conditional Container (`CrossAssetImpliedTermStructures`)
// =============================================================================

/// Unified state-conditional implied term-structure container wrapping [`CrossAssetModel`],
/// optional [`InfJyComponent`] inflation models, and optional [`CrCirppComponent`] credit models.
#[derive(Clone, Debug, PartialEq)]
pub struct CrossAssetImpliedTermStructures<T: Real = f64> {
    model: CrossAssetModel<T>,
    jy_components: Vec<InfJyComponent<T>>,
    cirpp_components: Vec<CrCirppComponent<T>>,
}

impl<T: Real> CrossAssetImpliedTermStructures<T> {
    pub fn try_new(
        model: CrossAssetModel<T>,
        jy_components: Vec<InfJyComponent<T>>,
        cirpp_components: Vec<CrCirppComponent<T>>,
    ) -> CamResult<Self> {
        TapeScope::rollback_on_err(|| {
            model.validate()?;
            Ok(Self {
                model,
                jy_components,
                cirpp_components,
            })
        })
    }

    pub fn from_model(model: CrossAssetModel<T>) -> CamResult<Self> {
        Self::try_new(model, Vec::new(), Vec::new())
    }

    pub fn with_jy(mut self, jy: InfJyComponent<T>) -> Self {
        self.jy_components.push(jy);
        self
    }

    pub fn with_cirpp(mut self, cirpp: CrCirppComponent<T>) -> Self {
        self.cirpp_components.push(cirpp);
        self
    }

    #[inline]
    pub fn model(&self) -> &CrossAssetModel<T> {
        &self.model
    }
    #[inline]
    pub fn jy_components(&self) -> &[InfJyComponent<T>] {
        &self.jy_components
    }
    #[inline]
    pub fn cirpp_components(&self) -> &[CrCirppComponent<T>] {
        &self.cirpp_components
    }

    pub fn yield_curve<'a, C: YieldTermStructure<T>>(
        &'a self,
        ccy_idx: usize,
        initial_curve: &'a C,
        t: f64,
        z_i: T,
    ) -> CamResult<CamImpliedYieldCurve<'a, T, C>> {
        TapeScope::rollback_on_err(|| {
            check_ccy(&self.model, ccy_idx)?;
            CamImpliedYieldCurve::try_new(&self.model.ir[ccy_idx], initial_curve, t, z_i)
        })
    }

    pub fn discount_factor(
        &self,
        ccy_idx: usize,
        initial_curve: &impl YieldTermStructure<T>,
        t: f64,
        t_mat: f64,
        z_i: T,
    ) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            self.yield_curve(ccy_idx, initial_curve, t, z_i)?
                .discount_bond(t_mat)
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_ibor_rate(
        &self,
        ccy_idx: usize,
        initial_curve: &impl YieldTermStructure<T>,
        t: f64,
        t1: f64,
        t2: f64,
        accrual: Option<f64>,
        z_i: T,
    ) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            self.yield_curve(ccy_idx, initial_curve, t, z_i)?
                .forward_ibor_rate(t1, t2, accrual)
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn swap_par_rate_and_annuity(
        &self,
        ccy_idx: usize,
        initial_curve: &impl YieldTermStructure<T>,
        t: f64,
        swap_start: f64,
        payment_times: &[f64],
        accruals: &[f64],
        z_i: T,
    ) -> CamResult<CamImpliedSwapQuote<T>> {
        TapeScope::rollback_on_err(|| {
            self.yield_curve(ccy_idx, initial_curve, t, z_i)?
                .swap_par_rate_and_annuity(swap_start, payment_times, accruals)
        })
    }

    fn jy_at(&self, idx: usize) -> CamResult<&InfJyComponent<T>> {
        self.jy_components
            .get(idx)
            .ok_or(CrossAssetError::InvalidComponentIndex {
                index: idx,
                count: self.jy_components.len(),
            })
    }

    fn cirpp_at(&self, idx: usize) -> CamResult<&CrCirppComponent<T>> {
        self.cirpp_components
            .get(idx)
            .ok_or(CrossAssetError::InvalidComponentIndex {
                index: idx,
                count: self.cirpp_components.len(),
            })
    }

    pub fn jy_real_discount_factor(
        &self,
        jy_idx: usize,
        real_curve: &impl YieldTermStructure<T>,
        t: f64,
        t_mat: f64,
        z_r: T,
    ) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            CamImpliedYieldCurve::try_new(self.jy_at(jy_idx)?.real_ir(), real_curve, t, z_r)?
                .discount_bond(t_mat)
        })
    }

    pub fn jy_spot_cpi(&self, jy_idx: usize, y_cpi: T) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            let jy = self.jy_at(jy_idx)?;
            Ok(jy.cpi_spot(cfin(y_cpi, "JY log-CPI state")?))
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn jy_forward_cpi(
        &self,
        jy_idx: usize,
        nom_curve: &impl YieldTermStructure<T>,
        real_curve: &impl YieldTermStructure<T>,
        t: f64,
        t_mat: f64,
        z_n: T,
        z_r: T,
        spot_cpi: T,
    ) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            let jy = self.jy_at(jy_idx)?;
            cpos(spot_cpi, "JY spot CPI > 0")?;
            let pn = CamImpliedYieldCurve::try_new(jy.nominal_ir(), nom_curve, t, z_n)?
                .discount_bond(t_mat)?;
            let pr = CamImpliedYieldCurve::try_new(jy.real_ir(), real_curve, t, z_r)?
                .discount_bond(t_mat)?;
            Ok(spot_cpi * pr / pn)
        })
    }

    pub fn jy_forward_cpi_from_state(
        &self,
        jy_idx: usize,
        nom_curve: &impl YieldTermStructure<T>,
        real_curve: &impl YieldTermStructure<T>,
        t: f64,
        t_mat: f64,
        state: [T; 3],
    ) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            let spot = self.jy_spot_cpi(jy_idx, state[2])?;
            self.jy_forward_cpi(
                jy_idx, nom_curve, real_curve, t, t_mat, state[0], state[1], spot,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn jy_yoy_ratio(
        &self,
        jy_idx: usize,
        nom_curve: &impl YieldTermStructure<T>,
        real_curve: &impl YieldTermStructure<T>,
        t: f64,
        s: f64,
        t_mat: f64,
        z_n: T,
        z_r: T,
    ) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            self.jy_at(jy_idx)?
                .yoy_forward_ratio(nom_curve, real_curve, t, s, t_mat, [z_n, z_r])
        })
    }

    pub fn cirpp_survival_probability(
        &self,
        cirpp_idx: usize,
        t: f64,
        t_mat: f64,
        y_t: T,
    ) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            self.cirpp_at(cirpp_idx)?
                .survival_probability(t, t_mat, y_t)
        })
    }

    pub fn cirpp_average_hazard_rate(
        &self,
        cirpp_idx: usize,
        t: f64,
        t_mat: f64,
        y_t: T,
    ) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            let c = self.cirpp_at(cirpp_idx)?;
            cwin(t, t_mat, false, "CIR++ hazard requires 0 <= t <= T")?;
            cfin(y_t, "CIR++ state y(t)")?;
            let dt = t_mat - t;
            if dt <= 1e-12 {
                Ok(y_t + c.instantaneous_shift(t)?)
            } else {
                Ok(-c.survival_probability(t, t_mat, y_t)?.ln() / dt)
            }
        })
    }

    pub fn swaption_vol<'a, C: YieldTermStructure<T>>(
        &'a self,
        ccy_idx: usize,
        initial_curve: &'a C,
        t: f64,
        z_i: T,
    ) -> CamResult<CamImpliedSwaptionVol<'a, T, C>> {
        CamImpliedSwaptionVol::try_new(&self.model, ccy_idx, initial_curve, t, z_i)
    }

    pub fn fx_vol(&self, fx_idx: usize, t: f64) -> CamResult<CamImpliedFxVol<'_, T>> {
        CamImpliedFxVol::try_new(&self.model, fx_idx, t)
    }

    pub fn eq_vol(&self, eq_idx: usize, t: f64) -> CamResult<CamImpliedEqVol<'_, T>> {
        CamImpliedEqVol::try_new(&self.model, eq_idx, t)
    }
}

// =============================================================================
// 3. Closed-Form Cross-Asset LGM Equity Option Engine (`AnalyticCrossAssetLgmEqEngine`)
// =============================================================================

/// Cross-currency payoff convention for [`AnalyticCrossAssetLgmEqEngine`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CrossAssetLgmEqPayoffMode<T: Real = f64> {
    /// Payoff in equity ccy $i$, converted at spot FX $X_{i \to d}(t_0)$ into settlement ccy $d$.
    Native,
    /// Composite settlement-ccy payoff on $X_{i \to d}(T) S_k(T)$ with strike in ccy $d$.
    Composite,
    /// Quanto settlement-ccy payoff $\bar{X} \max(\omega(S_k(T) - K_i), 0)$ in ccy $d$.
    Quanto { fx_conversion_rate: T },
}

/// Complete closed-form valuation breakdown returned by [`AnalyticCrossAssetLgmEqEngine`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CrossAssetLgmEqValuation<T: Real = f64> {
    pub price: T,
    pub effective_forward: T,
    pub discount_factor: T,
    pub total_variance: T,
    pub implied_vol: T,
    pub quanto_adjustment: T,
}

/// Closed-form European equity option pricing engine under [`CrossAssetModel`]
/// (matching `QuantExt::AnalyticXAssetLgmEquityOptionEngine` / Lichters–Stamm–Gallagher Eq. 12.18,
/// extended with native, composite, and quanto cross-currency settlement modes).
#[derive(Clone, Debug, PartialEq)]
pub struct AnalyticCrossAssetLgmEqEngine<T: Real = f64> {
    model: CrossAssetModel<T>,
    eq_idx: usize,
    settlement_ccy_idx: usize,
}

impl<T: Real> AnalyticCrossAssetLgmEqEngine<T> {
    pub fn try_new(
        model: CrossAssetModel<T>,
        eq_idx: usize,
        settlement_ccy_idx: usize,
    ) -> CamResult<Self> {
        TapeScope::rollback_on_err(|| {
            model.validate()?;
            check_eq(&model, eq_idx)?;
            check_ccy(&model, settlement_ccy_idx)?;
            Ok(Self {
                model,
                eq_idx,
                settlement_ccy_idx,
            })
        })
    }

    pub fn try_native(model: CrossAssetModel<T>, eq_idx: usize) -> CamResult<Self> {
        TapeScope::rollback_on_err(|| {
            model.validate()?;
            check_eq(&model, eq_idx)?;
            let eq_ccy = model.eq[eq_idx].currency_idx();
            Ok(Self {
                model,
                eq_idx,
                settlement_ccy_idx: eq_ccy,
            })
        })
    }

    #[inline]
    pub fn model(&self) -> &CrossAssetModel<T> {
        &self.model
    }
    #[inline]
    pub fn eq_idx(&self) -> usize {
        self.eq_idx
    }
    #[inline]
    pub fn equity_ccy_idx(&self) -> usize {
        self.model.eq[self.eq_idx].currency_idx()
    }
    #[inline]
    pub fn settlement_ccy_idx(&self) -> usize {
        self.settlement_ccy_idx
    }

    fn push_fx_spot_loadings(&self, u: f64, out: &mut [(usize, T); 4], len: &mut usize) {
        let (i, d) = (self.equity_ccy_idx(), self.settlement_ccy_idx);
        if i != d {
            if i > 0 {
                out[*len] = (
                    self.model.fx_factor_idx(i - 1),
                    self.model.fx[i - 1].sigma(u),
                );
                *len += 1;
            }
            if d > 0 {
                out[*len] = (
                    self.model.fx_factor_idx(d - 1),
                    -self.model.fx[d - 1].sigma(u),
                );
                *len += 1;
            }
        }
    }

    fn fx_forward_loadings(&self, u: f64, g_i: T, g_d: T) -> (usize, [(usize, T); 4]) {
        let (i, d) = (self.equity_ccy_idx(), self.settlement_ccy_idx);
        let mut out = [(0usize, T::zero()); 4];
        if i == d {
            return (0, out);
        }
        let mut len = 0;
        self.push_fx_spot_loadings(u, &mut out, &mut len);
        out[len] = (self.model.ir_factor_idx(d), g_d);
        out[len + 1] = (self.model.ir_factor_idx(i), -g_i);
        (len + 2, out)
    }

    fn composite_forward_loadings(&self, u: f64, g_d: T) -> (usize, [(usize, T); 4]) {
        let d = self.settlement_ccy_idx;
        let mut out = [(0usize, T::zero()); 4];
        out[0] = (
            self.model.eq_factor_idx(self.eq_idx),
            self.model.eq[self.eq_idx].sigma(u),
        );
        let mut len = 1;
        self.push_fx_spot_loadings(u, &mut out, &mut len);
        out[len] = (self.model.ir_factor_idx(d), g_d);
        (len + 1, out)
    }

    // The engine owns an immutable, validated model and equity index.
    fn equity_vol(&self, horizon: f64) -> CamImpliedEqVol<'_, T> {
        CamImpliedEqVol {
            model: &self.model,
            eq_idx: self.eq_idx,
            horizon,
        }
    }

    pub fn average_equity_variance(&self, t0: f64, expiry: f64) -> CamResult<T> {
        self.equity_vol(t0).average_variance(expiry)
    }

    pub fn forward_equity_variance(&self, t0: f64, expiry: f64) -> CamResult<T> {
        self.equity_vol(t0).forward_variance(expiry)
    }

    pub fn average_composite_variance(&self, t0: f64, expiry: f64) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            cwin(
                t0,
                expiry,
                false,
                "composite variance requires 0 <= t0 <= T",
            )?;
            if self.equity_ccy_idx() == self.settlement_ccy_idx {
                return self.average_equity_variance(t0, expiry);
            }
            let loading = self.model.ir[self.settlement_ccy_idx].bond_loading(expiry);
            let v = if expiry == t0 {
                let (len, load) = self.composite_forward_loadings(t0, T::zero());
                super::sparse_inner(&self.model.corr, &load[..len], &load[..len])
            } else {
                let knots = self.model.collect_all_knots();
                let rate = self.model.max_rate_scale();
                integrate_avg_clamped_1d(t0, expiry, &knots, rate, |u| {
                    let (len, load) = self.composite_forward_loadings(u.time, loading(u));
                    super::sparse_inner(&self.model.corr, &load[..len], &load[..len])
                })
            };
            checked_variance(v)
        })
    }

    pub fn composite_variance(&self, t0: f64, expiry: f64) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            cwin(
                t0,
                expiry,
                false,
                "composite variance requires 0 <= t0 <= T",
            )?;
            if self.equity_ccy_idx() == self.settlement_ccy_idx {
                return self.forward_equity_variance(t0, expiry);
            }
            let dt = expiry - t0;
            if dt <= 0.0 {
                Ok(T::zero())
            } else {
                checked_variance(self.average_composite_variance(t0, expiry)? * dt)
            }
        })
    }

    /// Exact quanto covariance $\mathrm{Cov}_{t_0, T}(\ln S_T^{\mathrm{fwd}}, \ln X_{i \to d, T}^{\mathrm{fwd}})$.
    pub fn quanto_covariance(&self, t0: f64, expiry: f64) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            cwin(t0, expiry, false, "quanto covariance requires 0 <= t0 <= T")?;
            let (i, d, dt) = (self.equity_ccy_idx(), self.settlement_ccy_idx, expiry - t0);
            if i == d || dt == 0.0 {
                return Ok(T::zero());
            }
            let (eq, ir_i) = (&self.model.eq[self.eq_idx], &self.model.ir[i]);
            let (gi, gd) = (
                ir_i.bond_loading(expiry),
                self.model.ir[d].bond_loading(expiry),
            );
            let knots = self.model.collect_all_knots();
            let rate = self.model.max_rate_scale();
            let avg = integrate_avg_clamped_1d(t0, expiry, &knots, rate, |u| {
                let g_i = gi(u);
                let s_load = [
                    (self.model.eq_factor_idx(self.eq_idx), eq.sigma(u.time)),
                    (self.model.ir_factor_idx(i), g_i),
                ];
                let (x_len, x_load) = self.fx_forward_loadings(u.time, g_i, gd(u));
                super::sparse_inner(&self.model.corr, &s_load, &x_load[..x_len])
            });
            Ok(avg * dt)
        })
    }

    pub fn implied_volatility(
        &self,
        t0: f64,
        expiry: f64,
        mode: CrossAssetLgmEqPayoffMode<T>,
    ) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            if let CrossAssetLgmEqPayoffMode::Quanto { fx_conversion_rate } = mode {
                cpos(fx_conversion_rate, "quanto fx_conversion_rate > 0")?;
            }
            if matches!(mode, CrossAssetLgmEqPayoffMode::Composite)
                && self.equity_ccy_idx() != self.settlement_ccy_idx
            {
                let avg = self.average_composite_variance(t0, expiry)?;
                Ok(if avg.val() > 0. {
                    avg.sqrt()
                } else {
                    T::zero()
                })
            } else {
                self.equity_vol(t0).implied_vol(expiry)
            }
        })
    }

    /// Closed-form option value on `[t0, expiry]` from explicit forward and discount factor
    /// (matching `QuantExt::AnalyticXAssetLgmEquityOptionEngine::value`).
    pub fn price_from_forward(
        &self,
        t0: f64,
        expiry: f64,
        eq_forward: T,
        discount: T,
        strike: T,
        is_call: bool,
    ) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            cwin(
                t0,
                expiry,
                false,
                "price_from_forward requires 0 <= t0 <= expiry",
            )?;
            cpos(eq_forward, "equity forward > 0")?;
            cpos(discount, "discount factor > 0")?;
            cpos(strike, "option strike > 0")?;
            let dt = expiry - t0;
            let vol = self.equity_vol(t0).implied_vol(expiry)?;
            cfin(
                discount * black76_undiscounted(eq_forward, strike, vol, T::from_f64(dt), is_call),
                "equity option price",
            )
        })
    }

    /// Full conditional European option valuation on `[t0, expiry]` given CAM `state` at `t0`.
    #[allow(clippy::too_many_arguments)]
    pub fn valuation_conditional(
        &self,
        curves: &(impl CrossAssetCurveProvider<T> + ?Sized),
        t0: f64,
        expiry: f64,
        state: &[T],
        strike: T,
        is_call: bool,
        mode: CrossAssetLgmEqPayoffMode<T>,
    ) -> CamResult<CrossAssetLgmEqValuation<T>> {
        TapeScope::rollback_on_err(|| {
            cwin(
                t0,
                expiry,
                false,
                "equity option requires 0 <= t0 <= expiry",
            )?;
            req(
                curves.num_ir_curves() == self.model.num_currencies(),
                CrossAssetError::ComponentCountMismatch("curves count must equal num_currencies"),
            )?;
            req(
                state.len() == self.model.state_dim(),
                CrossAssetError::ParameterLengthMismatch("state length must equal state_dim"),
            )?;
            cpos(strike, "option strike > 0")?;

            let eq = &self.model.eq[self.eq_idx];
            let (i, d, dt) = (eq.currency_idx(), self.settlement_ccy_idx, expiry - t0);
            let spot_eq = super::conditional_spot(
                eq.spot0().val(),
                state[self.model.eq_state_idx(self.eq_idx)],
            )?;
            let z_i = cfin(state[self.model.ir_state_idx(i)], "eq-ccy IR state")?;
            let z_d = cfin(state[self.model.ir_state_idx(d)], "settle-ccy IR state")?;
            let fx_spot = super::cross_fx_spot(i, d, |j| {
                (self.model.fx[j].spot0(), state[self.model.fx_state_idx(j)])
            })?;

            let cond_df = |ccy: usize, zc: T| {
                super::conditional_bond(&self.model.ir[ccy], curves, ccy, t0, expiry, zc)
            };

            let p_i = cond_df(i, z_i)?;
            let p_d = if d == i { p_i } else { cond_df(d, z_d)? };
            let q = eq.dividend_curve().log_growth(t0, expiry)?;
            let vol = self.implied_volatility(t0, expiry, mode)?;
            let total_variance = if vol.val() > 0. {
                let width = vol * dt.sqrt();
                width * width
            } else if matches!(mode, CrossAssetLgmEqPayoffMode::Composite) {
                self.composite_variance(t0, expiry)?
            } else {
                // A zero volatility can still have a nonzero variance Hessian.
                self.forward_equity_variance(t0, expiry)?
            };
            let quanto_log = if matches!(mode, CrossAssetLgmEqPayoffMode::Quanto { .. }) {
                -self.quanto_covariance(t0, expiry)?
            } else {
                T::zero()
            };
            let (fwd, df, q_adj, scale) =
                super::equity_forward(spot_eq, fx_spot, p_i, p_d, q, quanto_log, mode)?;
            let price = fwd.black(strike, vol, T::from_f64(dt), scale * df, is_call);
            Ok(CrossAssetLgmEqValuation {
                price: cfin(price, "equity option price")?,
                effective_forward: fwd.level,
                discount_factor: df,
                total_variance: cfin(total_variance, "equity total variance")?,
                implied_vol: cfin(vol, "equity implied volatility")?,
                quanto_adjustment: q_adj,
            })
        })
    }

    pub fn valuation(
        &self,
        curves: &(impl CrossAssetCurveProvider<T> + ?Sized),
        expiry: f64,
        strike: T,
        is_call: bool,
        mode: CrossAssetLgmEqPayoffMode<T>,
    ) -> CamResult<CrossAssetLgmEqValuation<T>> {
        TapeScope::rollback_on_err(|| {
            let x0 = self.model.initial_state();
            self.valuation_conditional(curves, 0.0, expiry, &x0, strike, is_call, mode)
        })
    }

    pub fn price(
        &self,
        curves: &(impl CrossAssetCurveProvider<T> + ?Sized),
        expiry: f64,
        strike: T,
        is_call: bool,
        mode: CrossAssetLgmEqPayoffMode<T>,
    ) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            Ok(self.valuation(curves, expiry, strike, is_call, mode)?.price)
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn price_conditional(
        &self,
        curves: &(impl CrossAssetCurveProvider<T> + ?Sized),
        t0: f64,
        expiry: f64,
        state: &[T],
        strike: T,
        is_call: bool,
        mode: CrossAssetLgmEqPayoffMode<T>,
    ) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            Ok(self
                .valuation_conditional(curves, t0, expiry, state, strike, is_call, mode)?
                .price)
        })
    }
}
