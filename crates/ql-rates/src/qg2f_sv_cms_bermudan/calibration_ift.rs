//! Equilibrated Levenberg-Marquardt + physical Newton polish + SVD-guarded 1-/2-pass IFT
//! joint calibration to short/long European swaption smiles and CMS-spread correlation quotes.

use super::{
    DualCurveSwapLegs, Jet1, JetCurve, PrimalCurveRef, Qg2fSvError, Qg2fSvModel, Qg2fSvPillar,
    price_qg2f_sv_cms_spread_riccati, price_qg2f_sv_european_swaption_strip,
    validate_swap_schedule,
};
use crate::smile_calibration::{Calibration, PriceJet, bachelier_cash};
use ql_ad::{Dual, Dual2, IftSystemSensitivity, Real, TapeScope};
use ql_curves::YieldTermStructure;

// ---------------------------------------------------------------------------
// 3. Equilibrated LM + 1-/2-Pass SVD-Guarded IFT Joint Calibration
// ---------------------------------------------------------------------------

/// Calibration instrument: European swaption smile quote or CMS-spread correlation option quote.
#[derive(Clone, Debug, PartialEq)]
pub enum Qg2fSvCalibrationInstrument<T: Real = f64> {
    EuropeanSwaption {
        expiry: f64,
        swap_times: Vec<f64>,
        strike: T,
        is_payer: bool,
    },
    CmsSpreadOption {
        fixing_time: f64,
        payment_time: f64,
        accrual_factor: f64,
        swap_times_1: Vec<f64>,
        swap_times_2: Vec<f64>,
        gearing_1: T,
        gearing_2: T,
        margin: T,
        strike: T,
        is_cap: bool,
    },
}

/// Market calibration quote for [`calibrate_qg2f_sv`].
#[derive(Clone, Debug, PartialEq)]
pub struct Qg2fSvCalibrationQuote<T: Real = f64> {
    pub notional: T,
    pub instrument: Qg2fSvCalibrationInstrument<T>,
    pub market_price: T,
    pub weight: f64,
}

impl<T: Real> Qg2fSvCalibrationQuote<T> {
    /// Builds a European swaption quote from a Bachelier normal volatility on dual curves.
    #[allow(clippy::too_many_arguments)]
    pub fn swaption_from_bachelier_vol<
        D: YieldTermStructure<T> + ?Sized,
        F: YieldTermStructure<T> + ?Sized,
    >(
        discount_curve: &D,
        forward_curve: &F,
        notional: T,
        expiry: f64,
        swap_times: Vec<f64>,
        strike: T,
        normal_vol: T,
        weight: f64,
        is_payer: bool,
    ) -> Result<Self, Qg2fSvError> {
        TapeScope::rollback_on_err(|| {
            if !notional.all_lanes_finite()
                || notional.val() <= 0.0
                || !expiry.is_finite()
                || expiry <= 0.0
                || !strike.all_lanes_finite()
                || !normal_vol.all_lanes_finite()
                || normal_vol.val() < 0.0
                || !weight.is_finite()
                || weight <= 0.0
            {
                return Err(Qg2fSvError::InvalidParameter(
                    "invalid inputs in swaption_from_bachelier_vol",
                ));
            }
            validate_swap_schedule(expiry, &swap_times)?;
            let legs = DualCurveSwapLegs::build(discount_curve, forward_curve, &swap_times)?;
            let mut n0 = T::zero();
            let mut a0 = T::zero();
            for k in 0..swap_times.len() {
                n0 += legs.float_coeffs[k] * legs.p0_d[k];
                if legs.annuity_weights[k] > 0.0 {
                    a0 += legs.p0_d[k] * legs.annuity_weights[k];
                }
            }
            let market_price =
                bachelier_cash(notional, n0, a0, strike, normal_vol, expiry, is_payer).ok_or_else(
                    || Qg2fSvError::NumericalFailure("invalid Bachelier swaption quote".into()),
                )?;
            Ok(Self {
                notional,
                instrument: Qg2fSvCalibrationInstrument::EuropeanSwaption {
                    expiry,
                    swap_times,
                    strike,
                    is_payer,
                },
                market_price,
                weight,
            })
        })
    }
}

/// Configuration for [`calibrate_qg2f_sv`].
#[derive(Clone, Debug, PartialEq)]
pub struct Qg2fSvCalibrationConfig<T: Real = f64> {
    pub kappa_1: T,
    pub kappa_2: T,
    pub theta_v: T,
    pub v0: T,
    pub pillar_times: Vec<f64>,
    pub initial_sigma_1: Vec<f64>,
    pub initial_sigma_2: Vec<f64>,
    pub initial_b_11: Vec<f64>,
    pub initial_b_12: Vec<f64>,
    pub initial_b_21: Vec<f64>,
    pub initial_b_22: Vec<f64>,
    pub initial_rho_12: f64,
    pub initial_epsilon_v: f64,
    pub initial_rho_1v: f64,
    pub initial_rho_2v: f64,
    pub calibrate_sigma_1: bool,
    pub calibrate_sigma_2: bool,
    pub calibrate_b_11: bool,
    pub calibrate_b_22: bool,
    pub calibrate_cross_skews: bool,
    pub calibrate_rho_12: bool,
    pub calibrate_epsilon_v: bool,
    pub calibrate_rho_1v: bool,
    pub calibrate_rho_2v: bool,
    pub tol: f64,
    pub max_iter: usize,
}

impl<T: Real> Qg2fSvCalibrationConfig<T> {
    /// Creates a standard configuration calibrating `(sigma_1, sigma_2, rho_12, epsilon_v, rho_1v)`.
    pub fn new(kappa_1: T, kappa_2: T, theta_v: T, pillar_times: Vec<f64>) -> Self {
        let n = pillar_times.len();
        Self {
            kappa_1,
            kappa_2,
            theta_v,
            v0: T::one(),
            pillar_times,
            initial_sigma_1: vec![0.008; n],
            initial_sigma_2: vec![0.008; n],
            initial_b_11: vec![0.0; n],
            initial_b_12: vec![0.0; n],
            initial_b_21: vec![0.0; n],
            initial_b_22: vec![0.0; n],
            initial_rho_12: -0.50,
            initial_epsilon_v: 0.35,
            initial_rho_1v: -0.20,
            initial_rho_2v: -0.10,
            calibrate_sigma_1: true,
            calibrate_sigma_2: true,
            calibrate_b_11: false,
            calibrate_b_22: false,
            calibrate_cross_skews: false,
            calibrate_rho_12: true,
            calibrate_epsilon_v: true,
            calibrate_rho_1v: true,
            calibrate_rho_2v: false,
            tol: 1e-11,
            max_iter: 120,
        }
    }
}

/// Calibrated [`Qg2fSvModel`] lifted into generic `T: Real` via SVD-guarded 1-/2-pass IFT,
/// together with residual diagnostics and [`IftSystemSensitivity`].
#[derive(Clone, Debug, PartialEq)]
pub struct Qg2fSvCalibrationResult<T: Real = f64> {
    pub model: Qg2fSvModel<T>,
    pub rmse: f64,
    pub max_abs_error: f64,
    pub residuals: Vec<T>,
    pub sensitivity: IftSystemSensitivity,
    pub condition_number: f64,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum CalibSlot {
    Sigma1(usize),
    Sigma2(usize),
    B11(usize),
    B22(usize),
    B12(usize),
    B21(usize),
    Rho12,
    EpsilonV,
    Rho1v,
    Rho2v,
}

struct Qg2fCalibLayout {
    n_pillars: usize,
    slots: Vec<CalibSlot>,
    idx_rho_12: Option<usize>,
    idx_rho_1v: Option<usize>,
    idx_rho_2v: Option<usize>,
}

impl Qg2fCalibLayout {
    fn from_config<T: Real>(cfg: &Qg2fSvCalibrationConfig<T>) -> Self {
        let n = cfg.pillar_times.len();
        let mut slots = Vec::new();
        if cfg.calibrate_sigma_1 {
            for k in 0..n {
                slots.push(CalibSlot::Sigma1(k));
            }
        }
        if cfg.calibrate_sigma_2 {
            for k in 0..n {
                slots.push(CalibSlot::Sigma2(k));
            }
        }
        if cfg.calibrate_b_11 {
            for k in 0..n {
                slots.push(CalibSlot::B11(k));
            }
        }
        if cfg.calibrate_b_22 {
            for k in 0..n {
                slots.push(CalibSlot::B22(k));
            }
        }
        if cfg.calibrate_cross_skews {
            for k in 0..n {
                slots.push(CalibSlot::B12(k));
            }
            for k in 0..n {
                slots.push(CalibSlot::B21(k));
            }
        }
        let idx_rho_12 = cfg.calibrate_rho_12.then(|| {
            let i = slots.len();
            slots.push(CalibSlot::Rho12);
            i
        });
        if cfg.calibrate_epsilon_v {
            slots.push(CalibSlot::EpsilonV);
        }
        let idx_rho_1v = cfg.calibrate_rho_1v.then(|| {
            let i = slots.len();
            slots.push(CalibSlot::Rho1v);
            i
        });
        let idx_rho_2v = cfg.calibrate_rho_2v.then(|| {
            let i = slots.len();
            slots.push(CalibSlot::Rho2v);
            i
        });
        Self {
            n_pillars: n,
            slots,
            idx_rho_12,
            idx_rho_1v,
            idx_rho_2v,
        }
    }

    fn dim(&self) -> usize {
        self.slots.len()
    }

    fn initial_phys<T: Real>(&self, cfg: &Qg2fSvCalibrationConfig<T>) -> Vec<f64> {
        self.slots
            .iter()
            .map(|&slot| match slot {
                CalibSlot::Sigma1(k) => cfg.initial_sigma_1[k],
                CalibSlot::Sigma2(k) => cfg.initial_sigma_2[k],
                CalibSlot::B11(k) => cfg.initial_b_11[k],
                CalibSlot::B22(k) => cfg.initial_b_22[k],
                CalibSlot::B12(k) => cfg.initial_b_12[k],
                CalibSlot::B21(k) => cfg.initial_b_21[k],
                CalibSlot::Rho12 => cfg.initial_rho_12,
                CalibSlot::EpsilonV => cfg.initial_epsilon_v,
                CalibSlot::Rho1v => cfg.initial_rho_1v,
                CalibSlot::Rho2v => cfg.initial_rho_2v,
            })
            .collect()
    }

    fn build_model_phys<S: Real, T: Real>(
        &self,
        cfg: &Qg2fSvCalibrationConfig<T>,
        kappa_1: S,
        kappa_2: S,
        theta_v: S,
        v0: S,
        theta: &[S],
    ) -> Qg2fSvModel<S> {
        let mut s1: Vec<S> = cfg
            .initial_sigma_1
            .iter()
            .map(|&v| S::from_f64(v))
            .collect();
        let mut s2: Vec<S> = cfg
            .initial_sigma_2
            .iter()
            .map(|&v| S::from_f64(v))
            .collect();
        let mut b11: Vec<S> = cfg.initial_b_11.iter().map(|&v| S::from_f64(v)).collect();
        let mut b12: Vec<S> = cfg.initial_b_12.iter().map(|&v| S::from_f64(v)).collect();
        let mut b21: Vec<S> = cfg.initial_b_21.iter().map(|&v| S::from_f64(v)).collect();
        let mut b22: Vec<S> = cfg.initial_b_22.iter().map(|&v| S::from_f64(v)).collect();
        let mut rho_12 = S::from_f64(cfg.initial_rho_12);
        let mut eps_v = S::from_f64(cfg.initial_epsilon_v);
        let mut rho_1v = S::from_f64(cfg.initial_rho_1v);
        let mut rho_2v = S::from_f64(cfg.initial_rho_2v);

        for (&slot, &val) in self.slots.iter().zip(theta.iter()) {
            match slot {
                CalibSlot::Sigma1(k) => s1[k] = val,
                CalibSlot::Sigma2(k) => s2[k] = val,
                CalibSlot::B11(k) => b11[k] = val,
                CalibSlot::B22(k) => b22[k] = val,
                CalibSlot::B12(k) => b12[k] = val,
                CalibSlot::B21(k) => b21[k] = val,
                CalibSlot::Rho12 => rho_12 = val,
                CalibSlot::EpsilonV => eps_v = val,
                CalibSlot::Rho1v => rho_1v = val,
                CalibSlot::Rho2v => rho_2v = val,
            }
        }
        let pillars = (0..self.n_pillars)
            .map(|k| Qg2fSvPillar {
                time: cfg.pillar_times[k],
                sigma_1: s1[k],
                sigma_2: s2[k],
                b_11: b11[k],
                b_12: b12[k],
                b_21: b21[k],
                b_22: b22[k],
            })
            .collect();
        Qg2fSvModel {
            kappa_1,
            kappa_2,
            theta_v,
            epsilon_v: eps_v,
            rho_12,
            rho_1v,
            rho_2v,
            v0,
            pillars,
        }
    }

    /// Maps unconstrained LM variables `u` onto strictly feasible physical parameters,
    /// guaranteeing strict $3 \times 3$ positive definiteness of `(rho_12, rho_1v, rho_2v)`
    /// across all combinations of active correlation flags.
    fn u_to_phys<S: Real, T: Real>(&self, cfg: &Qg2fSvCalibrationConfig<T>, u: &[S]) -> Vec<S> {
        const SIGMA_FLOOR: f64 = 1e-7;
        const EPS_FLOOR: f64 = 1e-6;
        const SKEW_BOUND: f64 = 250.0;
        const SKEW_SCALE: f64 = 50.0;
        const RHO_MAX: f64 = 0.985;

        let tanh_s = |x: S| -> S {
            let c = x.max_val(S::from_f64(-8.0)).min_val(S::from_f64(8.0));
            let e2 = (c * 2.0).exp();
            (e2 - 1.0) / (e2 + 1.0)
        };
        let slice_map = |a: S, b: S, u_val: S| -> S {
            let spread = ((S::one() - a * a) * (S::one() - b * b))
                .max_val(S::from_f64(1e-14))
                .sqrt();
            a * b + spread * tanh_s(u_val) * RHO_MAX
        };

        let (rho_12, rho_1v, rho_2v) = if let Some(i12) = self.idx_rho_12 {
            let r1v = self
                .idx_rho_1v
                .map(|i| tanh_s(u[i]) * RHO_MAX)
                .unwrap_or_else(|| S::from_f64(cfg.initial_rho_1v));
            let r2v = self
                .idx_rho_2v
                .map(|i| tanh_s(u[i]) * RHO_MAX)
                .unwrap_or_else(|| S::from_f64(cfg.initial_rho_2v));
            (slice_map(r1v, r2v, u[i12]), r1v, r2v)
        } else if let Some(i2v) = self.idx_rho_2v {
            let r12 = S::from_f64(cfg.initial_rho_12);
            let r1v = self
                .idx_rho_1v
                .map(|i| tanh_s(u[i]) * RHO_MAX)
                .unwrap_or_else(|| S::from_f64(cfg.initial_rho_1v));
            (r12, r1v, slice_map(r12, r1v, u[i2v]))
        } else if let Some(i1v) = self.idx_rho_1v {
            let r12 = S::from_f64(cfg.initial_rho_12);
            let r2v = S::from_f64(cfg.initial_rho_2v);
            (r12, slice_map(r12, r2v, u[i1v]), r2v)
        } else {
            (
                S::from_f64(cfg.initial_rho_12),
                S::from_f64(cfg.initial_rho_1v),
                S::from_f64(cfg.initial_rho_2v),
            )
        };

        self.slots
            .iter()
            .enumerate()
            .map(|(i, &slot)| match slot {
                CalibSlot::Sigma1(_) | CalibSlot::Sigma2(_) => {
                    u[i].max_val(S::from_f64(-20.0))
                        .min_val(S::from_f64(2.0))
                        .exp()
                        + SIGMA_FLOOR
                }
                CalibSlot::B11(_) | CalibSlot::B22(_) | CalibSlot::B12(_) | CalibSlot::B21(_) => {
                    tanh_s(u[i] / SKEW_SCALE) * SKEW_BOUND
                }
                CalibSlot::EpsilonV => {
                    u[i].max_val(S::from_f64(-18.0))
                        .min_val(S::from_f64(3.0))
                        .exp()
                        + EPS_FLOOR
                }
                CalibSlot::Rho1v => rho_1v,
                CalibSlot::Rho2v => rho_2v,
                CalibSlot::Rho12 => rho_12,
            })
            .collect()
    }

    fn phys_to_u<T: Real>(&self, cfg: &Qg2fSvCalibrationConfig<T>, phys: &[f64]) -> Vec<f64> {
        const SIGMA_FLOOR: f64 = 1e-7;
        const EPS_FLOOR: f64 = 1e-6;
        const SKEW_BOUND: f64 = 250.0;
        const SKEW_SCALE: f64 = 50.0;
        const RHO_MAX: f64 = 0.985;

        let rho_12 = self
            .idx_rho_12
            .map(|i| phys[i])
            .unwrap_or(cfg.initial_rho_12);
        let rho_1v = self
            .idx_rho_1v
            .map(|i| phys[i])
            .unwrap_or(cfg.initial_rho_1v);
        let rho_2v = self
            .idx_rho_2v
            .map(|i| phys[i])
            .unwrap_or(cfg.initial_rho_2v);
        let inv_slice = |target: f64, a: f64, b: f64| -> f64 {
            let spread = ((1.0 - a * a) * (1.0 - b * b)).max(1e-14).sqrt();
            ((target - a * b) / (spread * RHO_MAX))
                .clamp(-0.999, 0.999)
                .atanh()
        };

        self.slots
            .iter()
            .enumerate()
            .map(|(i, &slot)| match slot {
                CalibSlot::Sigma1(_) | CalibSlot::Sigma2(_) => {
                    (phys[i] - SIGMA_FLOOR).max(1e-7).ln().clamp(-18.0, 1.5)
                }
                CalibSlot::B11(_) | CalibSlot::B22(_) | CalibSlot::B12(_) | CalibSlot::B21(_) => {
                    SKEW_SCALE * (phys[i] / SKEW_BOUND).clamp(-0.999, 0.999).atanh()
                }
                CalibSlot::EpsilonV => (phys[i] - EPS_FLOOR).max(1e-6).ln().clamp(-16.0, 2.5),
                CalibSlot::Rho12 => inv_slice(rho_12, rho_1v, rho_2v),
                CalibSlot::Rho2v => {
                    if self.idx_rho_12.is_some() {
                        (rho_2v / RHO_MAX).clamp(-0.999, 0.999).atanh()
                    } else {
                        inv_slice(rho_2v, rho_12, rho_1v)
                    }
                }
                CalibSlot::Rho1v => {
                    if self.idx_rho_12.is_some() || self.idx_rho_2v.is_some() {
                        (rho_1v / RHO_MAX).clamp(-0.999, 0.999).atanh()
                    } else {
                        inv_slice(rho_1v, rho_12, rho_2v)
                    }
                }
            })
            .collect()
    }
}

enum GroupedInstrument {
    SwaptionStrip {
        expiry: f64,
        swap_times: Vec<f64>,
        is_payer: bool,
        indices: Vec<usize>,
    },
    CmsSpread {
        idx: usize,
        fixing_time: f64,
        payment_time: f64,
        accrual_factor: f64,
        swap_times_1: Vec<f64>,
        swap_times_2: Vec<f64>,
        is_cap: bool,
    },
}

fn group_calibration_quotes<T: Real>(
    quotes: &[Qg2fSvCalibrationQuote<T>],
) -> Vec<GroupedInstrument> {
    let mut groups: Vec<GroupedInstrument> = Vec::new();
    for (idx, q) in quotes.iter().enumerate() {
        match &q.instrument {
            Qg2fSvCalibrationInstrument::EuropeanSwaption {
                expiry,
                swap_times,
                is_payer,
                ..
            } => {
                if let Some(GroupedInstrument::SwaptionStrip { indices, .. }) =
                    groups.iter_mut().find(|g| match g {
                        GroupedInstrument::SwaptionStrip {
                            expiry: ge,
                            swap_times: gs,
                            is_payer: gp,
                            ..
                        } => gp == is_payer && ge == expiry && gs == swap_times,
                        _ => false,
                    })
                {
                    indices.push(idx);
                } else {
                    groups.push(GroupedInstrument::SwaptionStrip {
                        expiry: *expiry,
                        swap_times: swap_times.clone(),
                        is_payer: *is_payer,
                        indices: vec![idx],
                    });
                }
            }
            Qg2fSvCalibrationInstrument::CmsSpreadOption {
                fixing_time,
                payment_time,
                accrual_factor,
                swap_times_1,
                swap_times_2,
                is_cap,
                ..
            } => {
                groups.push(GroupedInstrument::CmsSpread {
                    idx,
                    fixing_time: *fixing_time,
                    payment_time: *payment_time,
                    accrual_factor: *accrual_factor,
                    swap_times_1: swap_times_1.clone(),
                    swap_times_2: swap_times_2.clone(),
                    is_cap: *is_cap,
                });
            }
        }
    }
    groups
}

struct QuoteScalarParams<S: Real> {
    notional: S,
    strike: S,
    gearing_1: S,
    gearing_2: S,
    margin: S,
}

fn quote_params<S: Real, T: Real>(
    quotes: &[Qg2fSvCalibrationQuote<T>],
    map: impl Fn(T) -> S,
) -> Vec<QuoteScalarParams<S>> {
    quotes
        .iter()
        .map(|q| match &q.instrument {
            Qg2fSvCalibrationInstrument::EuropeanSwaption { strike, .. } => QuoteScalarParams {
                notional: map(q.notional),
                strike: map(*strike),
                gearing_1: S::one(),
                gearing_2: S::zero(),
                margin: S::zero(),
            },
            Qg2fSvCalibrationInstrument::CmsSpreadOption {
                gearing_1,
                gearing_2,
                margin,
                strike,
                ..
            } => QuoteScalarParams {
                notional: map(q.notional),
                strike: map(*strike),
                gearing_1: map(*gearing_1),
                gearing_2: map(*gearing_2),
                margin: map(*margin),
            },
        })
        .collect()
}

fn eval_grouped_calibration_prices<
    S: Real,
    D: YieldTermStructure<S> + ?Sized,
    F: YieldTermStructure<S> + ?Sized,
>(
    model: &Qg2fSvModel<S>,
    discount_curve: &D,
    forward_curve: &F,
    groups: &[GroupedInstrument],
    q_params: &[QuoteScalarParams<S>],
) -> Result<Vec<S>, Qg2fSvError> {
    let mut out = vec![S::zero(); q_params.len()];
    for g in groups {
        match g {
            GroupedInstrument::SwaptionStrip {
                expiry,
                swap_times,
                is_payer,
                indices,
            } => {
                let strikes: Vec<S> = indices.iter().map(|&i| q_params[i].strike).collect();
                let (_, unit_pvs) = price_qg2f_sv_european_swaption_strip(
                    model,
                    discount_curve,
                    forward_curve,
                    S::one(),
                    *expiry,
                    swap_times,
                    &strikes,
                    *is_payer,
                )?;
                for (&qi, pv) in indices.iter().zip(unit_pvs) {
                    out[qi] = q_params[qi].notional * pv;
                }
            }
            GroupedInstrument::CmsSpread {
                idx,
                fixing_time,
                payment_time,
                accrual_factor,
                swap_times_1,
                swap_times_2,
                is_cap,
            } => {
                let qp = &q_params[*idx];
                let rep = price_qg2f_sv_cms_spread_riccati(
                    model,
                    discount_curve,
                    forward_curve,
                    qp.notional,
                    *fixing_time,
                    *payment_time,
                    *accrual_factor,
                    swap_times_1,
                    swap_times_2,
                    qp.gearing_1,
                    qp.gearing_2,
                    qp.margin,
                    qp.strike,
                    *is_cap,
                )?;
                out[*idx] = rep.option_pv;
            }
        }
    }
    Ok(out)
}

/// Jointly calibrates [`Qg2fSvModel`] to short/long European swaption smiles and
/// CMS-spread correlation quotes using equilibrated Levenberg-Marquardt + physical
/// Newton polish, lifting exact 1st- and 2nd-order `<T: Real>` sensitivities
/// (`f64`, `Dual`, `Dual2`, `TapeVar`) via SVD-guarded 1-/2-pass IFT inside
/// [`TapeScope::rollback_on_err`].
pub fn calibrate_qg2f_sv<
    T: Real,
    D: YieldTermStructure<T> + ?Sized,
    F: YieldTermStructure<T> + ?Sized,
>(
    discount_curve: &D,
    forward_curve: &F,
    quotes: &[Qg2fSvCalibrationQuote<T>],
    cfg: &Qg2fSvCalibrationConfig<T>,
) -> Result<Qg2fSvCalibrationResult<T>, Qg2fSvError> {
    TapeScope::rollback_on_err(|| {
        // 1. Validate configuration and quotes.
        let n_p = cfg.pillar_times.len();
        if ![cfg.kappa_1, cfg.kappa_2, cfg.theta_v, cfg.v0]
            .iter()
            .all(Real::all_lanes_finite)
            || cfg.kappa_1.val() <= 0.0
            || cfg.kappa_2.val() <= cfg.kappa_1.val()
            || cfg.theta_v.val() <= 0.0
            || cfg.v0.val() <= 0.0
            || n_p == 0
            || cfg.pillar_times.iter().any(|t| !t.is_finite() || *t <= 0.0)
            || cfg.pillar_times.windows(2).any(|w| w[1] <= w[0])
            || cfg.initial_sigma_1.len() != n_p
            || cfg.initial_sigma_2.len() != n_p
            || cfg.initial_b_11.len() != n_p
            || cfg.initial_b_12.len() != n_p
            || cfg.initial_b_21.len() != n_p
            || cfg.initial_b_22.len() != n_p
            || cfg
                .initial_sigma_1
                .iter()
                .any(|v| !v.is_finite() || *v < 0.0)
            || cfg
                .initial_sigma_2
                .iter()
                .any(|v| !v.is_finite() || *v < 0.0)
            || cfg.initial_b_11.iter().any(|v| !v.is_finite())
            || cfg.initial_b_12.iter().any(|v| !v.is_finite())
            || cfg.initial_b_21.iter().any(|v| !v.is_finite())
            || cfg.initial_b_22.iter().any(|v| !v.is_finite())
            || (0..n_p).any(|k| cfg.initial_sigma_1[k] <= 0.0 && cfg.initial_sigma_2[k] <= 0.0)
            || !cfg.initial_epsilon_v.is_finite()
            || cfg.initial_epsilon_v < 0.0
            || !cfg.initial_rho_12.is_finite()
            || !cfg.initial_rho_1v.is_finite()
            || !cfg.initial_rho_2v.is_finite()
            || !cfg.tol.is_finite()
            || cfg.tol <= 0.0
            || cfg.max_iter == 0
        {
            return Err(Qg2fSvError::InvalidParameter(
                "invalid Qg2fSvCalibrationConfig",
            ));
        }

        let init_det = 1.0 + 2.0 * cfg.initial_rho_12 * cfg.initial_rho_1v * cfg.initial_rho_2v
            - cfg.initial_rho_12 * cfg.initial_rho_12
            - cfg.initial_rho_1v * cfg.initial_rho_1v
            - cfg.initial_rho_2v * cfg.initial_rho_2v;
        if cfg.initial_rho_12.abs() >= 1.0
            || cfg.initial_rho_1v.abs() >= 1.0
            || cfg.initial_rho_2v.abs() >= 1.0
            || init_det <= 0.0
        {
            return Err(Qg2fSvError::NonPsdCorrelation {
                rho_12: cfg.initial_rho_12,
                rho_1v: cfg.initial_rho_1v,
                rho_2v: cfg.initial_rho_2v,
                determinant: init_det,
            });
        }

        let layout = Qg2fCalibLayout::from_config(cfg);
        let p_dim = layout.dim();
        let m_quotes = quotes.len();
        if p_dim == 0 || m_quotes < p_dim {
            return Err(Qg2fSvError::CalibrationFailed(format!(
                "calibrate_qg2f_sv requires active parameters >= 1 and quotes ({m_quotes}) >= parameters ({p_dim})"
            )));
        }

        for q in quotes {
            if !q.notional.all_lanes_finite()
                || q.notional.val() <= 0.0
                || !q.market_price.all_lanes_finite()
                || q.market_price.val() < 0.
                || !q.weight.is_finite()
                || q.weight <= 0.0
            {
                return Err(Qg2fSvError::InvalidParameter(
                    "invalid quote scalar in calibrate_qg2f_sv",
                ));
            }
            match &q.instrument {
                Qg2fSvCalibrationInstrument::EuropeanSwaption {
                    expiry,
                    swap_times,
                    strike,
                    ..
                } => {
                    if !expiry.is_finite() || *expiry <= 0.0 || !strike.all_lanes_finite() {
                        return Err(Qg2fSvError::InvalidParameter(
                            "invalid EuropeanSwaption calibration quote",
                        ));
                    }
                    validate_swap_schedule(*expiry, swap_times)?;
                }
                Qg2fSvCalibrationInstrument::CmsSpreadOption {
                    fixing_time,
                    payment_time,
                    accrual_factor,
                    swap_times_1,
                    swap_times_2,
                    gearing_1,
                    gearing_2,
                    margin,
                    strike,
                    ..
                } => {
                    if !fixing_time.is_finite()
                        || *fixing_time <= 0.0
                        || !payment_time.is_finite()
                        || *payment_time < *fixing_time - 1e-12
                        || !accrual_factor.is_finite()
                        || *accrual_factor <= 0.0
                        || ![*gearing_1, *gearing_2, *margin, *strike]
                            .iter()
                            .all(Real::all_lanes_finite)
                    {
                        return Err(Qg2fSvError::InvalidParameter(
                            "invalid CmsSpreadOption calibration quote",
                        ));
                    }
                    validate_swap_schedule(*fixing_time, swap_times_1)?;
                    validate_swap_schedule(*fixing_time, swap_times_2)?;
                }
            }
        }

        let groups = group_calibration_quotes(quotes);
        let primal_disc = PrimalCurveRef {
            curve: discount_curve,
            _marker: std::marker::PhantomData,
        };
        let primal_fwd = PrimalCurveRef {
            curve: forward_curve,
            _marker: std::marker::PhantomData,
        };
        let k1_0 = cfg.kappa_1.val();
        let k2_0 = cfg.kappa_2.val();
        let th_0 = cfg.theta_v.val();
        let v0_0 = cfg.v0.val();
        let calibration = Calibration::new(
            quotes.iter().map(|q| (q.market_price, q.weight)),
            Qg2fSvError::CalibrationFailed,
        );
        let qp_d8 = quote_params(quotes, |v| Dual::from_value(v.val()));
        let eval_d8 = |theta: &[Dual<8>]| {
            let mdl = layout.build_model_phys(
                cfg,
                Dual::from_value(k1_0),
                Dual::from_value(k2_0),
                Dual::from_value(th_0),
                Dual::from_value(v0_0),
                theta,
            );
            eval_grouped_calibration_prices(&mdl, &primal_disc, &primal_fwd, &groups, &qp_d8)
        };

        // Fit in strictly positive-definite correlation coordinates.
        let init_u = layout.phys_to_u(cfg, &layout.initial_phys(cfg));
        let sol_u = calibration
            .solve(
                init_u,
                |u| eval_d8(&layout.u_to_phys(cfg, u)),
                cfg.tol,
                cfg.max_iter,
            )
            .map_err(|e| Qg2fSvError::CalibrationFailed(format!("LM solver failed: {e}")))?;
        let theta = layout.u_to_phys(cfg, sol_u.as_slice());
        let is_feasible_phys = |th: &[f64]| -> bool {
            if !th.iter().all(|v| v.is_finite()) {
                return false;
            }
            let mdl = layout.build_model_phys(cfg, k1_0, k2_0, th_0, v0_0, th);
            mdl.validate().is_ok()
                && mdl.correlation_determinant() > 1e-6
                && mdl.rho_12.abs() < 0.998
                && mdl.rho_1v.abs() < 0.998
                && mdl.rho_2v.abs() < 0.998
        };

        let qp_d2 = quote_params(quotes, |v| Dual2::from_value(v.val()));
        let fit = calibration.polish::<2>(theta, cfg.tol, is_feasible_phys, eval_d8, |theta| {
            let mdl = layout.build_model_phys(
                cfg,
                Dual2::from_value(k1_0),
                Dual2::from_value(k2_0),
                Dual2::from_value(th_0),
                Dual2::from_value(v0_0),
                theta,
            );
            eval_grouped_calibration_prices(&mdl, &primal_disc, &primal_fwd, &groups, &qp_d2)
        })?;
        let qp_t = quote_params(quotes, std::convert::identity);
        let any_curve_deriv = TapeScope::probe(|| {
            groups.iter().any(|g| match g {
                GroupedInstrument::SwaptionStrip { swap_times, .. } => {
                    swap_times.iter().any(|&ts| {
                        discount_curve
                            .discount_factor(ts)
                            .has_nonzero_derivative_lanes()
                            || forward_curve
                                .discount_factor(ts)
                                .has_nonzero_derivative_lanes()
                    })
                }
                GroupedInstrument::CmsSpread {
                    payment_time,
                    swap_times_1,
                    swap_times_2,
                    ..
                } => {
                    discount_curve
                        .discount_factor(*payment_time)
                        .has_nonzero_derivative_lanes()
                        || swap_times_1.iter().chain(swap_times_2.iter()).any(|&ts| {
                            discount_curve
                                .discount_factor(ts)
                                .has_nonzero_derivative_lanes()
                                || forward_curve
                                    .discount_factor(ts)
                                    .has_nonzero_derivative_lanes()
                        })
                }
            })
        });
        let live_non_market_inputs = cfg.kappa_1.has_nonzero_derivative_lanes()
            || cfg.kappa_2.has_nonzero_derivative_lanes()
            || cfg.theta_v.has_nonzero_derivative_lanes()
            || cfg.v0.has_nonzero_derivative_lanes()
            || any_curve_deriv
            || qp_t.iter().any(|q| {
                q.notional.has_nonzero_derivative_lanes()
                    || q.strike.has_nonzero_derivative_lanes()
                    || q.gearing_1.has_nonzero_derivative_lanes()
                    || q.gearing_2.has_nonzero_derivative_lanes()
                    || q.margin.has_nonzero_derivative_lanes()
            });

        let disc_j1 = JetCurve {
            inner: discount_curve,
            _marker: std::marker::PhantomData,
        };
        let fwd_j1 = JetCurve {
            inner: forward_curve,
            _marker: std::marker::PhantomData,
        };
        let qp_j1 = quote_params(quotes, Jet1::constant);
        let build_live = |params: &[T]| {
            layout.build_model_phys(cfg, cfg.kappa_1, cfg.kappa_2, cfg.theta_v, cfg.v0, params)
        };
        let theta = calibration.lift(
            &fit,
            live_non_market_inputs,
            |params| {
                eval_grouped_calibration_prices(
                    &build_live(params),
                    discount_curve,
                    forward_curve,
                    &groups,
                    &qp_t,
                )
            },
            |params| {
                let mdl = layout.build_model_phys(
                    cfg,
                    Jet1::constant(cfg.kappa_1),
                    Jet1::constant(cfg.kappa_2),
                    Jet1::constant(cfg.theta_v),
                    Jet1::constant(cfg.v0),
                    params,
                );
                eval_grouped_calibration_prices(&mdl, &disc_j1, &fwd_j1, &groups, &qp_j1)
            },
            |params| {
                let v = PriceJet::from_f64;
                let mdl = layout.build_model_phys(cfg, v(k1_0), v(k2_0), v(th_0), v(v0_0), params);
                let qp = quote_params(quotes, |x| v(x.val()));
                eval_grouped_calibration_prices(&mdl, &primal_disc, &primal_fwd, &groups, &qp)
            },
        )?;
        let final_model = build_live(&theta);
        let final_pvs = eval_grouped_calibration_prices(
            &final_model,
            discount_curve,
            forward_curve,
            &groups,
            &qp_t,
        )?;
        let (residuals, rmse, max_abs_error) = calibration.diagnostics(&final_pvs)?;
        Ok(Qg2fSvCalibrationResult {
            model: final_model,
            rmse,
            max_abs_error,
            residuals,
            sensitivity: fit.sensitivity,
            condition_number: fit.condition_number,
        })
    })
}
