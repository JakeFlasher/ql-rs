//! Equilibrated Levenberg-Marquardt + physical Newton polish + SVD-guarded 1-/2-pass IFT
//! joint calibration to short/long European swaption smiles and CMS-spread correlation quotes.

use super::{
    DualCurveSwapLegs, Jet1, JetCurve, PrimalCurveRef, Qg2fSvError, Qg2fSvModel, Qg2fSvPillar,
    price_qg2f_sv_cms_spread_riccati, price_qg2f_sv_european_swaption_strip,
    validate_swap_schedule,
};
use nalgebra::{DMatrix, DVector};
use ql_ad::{Dual, Dual2, IftSystemSensitivity, Real, TapeScope};
use ql_curves::YieldTermStructure;
use ql_math::levenberg_marquardt;
use ql_vol::bachelier_price;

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
            let s0 = n0 / a0;
            let market_price = notional
                * a0
                * bachelier_price(
                    s0,
                    strike,
                    normal_vol,
                    T::from_f64(expiry),
                    T::one(),
                    is_payer,
                );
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
                        } => {
                            *gp == *is_payer
                                && (*ge - *expiry).abs() <= 1e-13
                                && gs.len() == swap_times.len()
                                && gs
                                    .iter()
                                    .zip(swap_times)
                                    .all(|(a, b)| (*a - *b).abs() <= 1e-13)
                        }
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

fn extract_primal_quote_params<S: Real, T: Real>(
    quotes: &[Qg2fSvCalibrationQuote<T>],
) -> Vec<QuoteScalarParams<S>> {
    quotes
        .iter()
        .map(|q| match &q.instrument {
            Qg2fSvCalibrationInstrument::EuropeanSwaption { strike, .. } => QuoteScalarParams {
                notional: S::from_f64(q.notional.val()),
                strike: S::from_f64(strike.val()),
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
                notional: S::from_f64(q.notional.val()),
                strike: S::from_f64(strike.val()),
                gearing_1: S::from_f64(gearing_1.val()),
                gearing_2: S::from_f64(gearing_2.val()),
                margin: S::from_f64(margin.val()),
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

/// Equilibrated SVD-guarded matrix inverse returning `(A^{-1}, cond_number)`.
fn svd_guarded_inverse(mat: &DMatrix<f64>) -> Result<(DMatrix<f64>, f64), Qg2fSvError> {
    let n = mat.nrows();
    if n == 0 || mat.ncols() != n || mat.iter().any(|v| !v.is_finite()) {
        return Err(Qg2fSvError::CalibrationFailed(
            "invalid or non-finite IFT Jacobian matrix".into(),
        ));
    }
    let mut row_scale = vec![1.0; n];
    let mut col_scale = vec![1.0; n];
    let mut scaled = mat.clone();

    let is_sym = (0..n).all(|i| {
        (i + 1..n).all(|j| {
            (mat[(i, j)] - mat[(j, i)]).abs()
                <= 1e-10 * (mat[(i, j)].abs() + mat[(j, i)].abs() + 1e-30)
        })
    });
    if is_sym {
        let max_entry = mat.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        if !max_entry.is_finite() || max_entry <= 1e-30 {
            return Err(Qg2fSvError::CalibrationFailed(
                "singular calibration optimality Jacobian".into(),
            ));
        }
        for i in 0..n {
            let rn = mat.row(i).norm();
            if !rn.is_finite() || rn <= 1e-24 * max_entry {
                return Err(Qg2fSvError::CalibrationFailed(
                    "singular calibration optimality Jacobian".into(),
                ));
            }
            let d = mat[(i, i)].abs().sqrt();
            let s = if d > 1e-30 && d.is_finite() {
                d
            } else {
                rn.sqrt().max(1e-30)
            };
            row_scale[i] = s;
            col_scale[i] = s;
        }
        for i in 0..n {
            for j in 0..n {
                scaled[(i, j)] = mat[(i, j)] / (row_scale[i] * col_scale[j]);
            }
        }
    } else {
        for _ in 0..4 {
            for i in 0..n {
                let rn = scaled.row(i).norm();
                if rn > 1e-30 && rn.is_finite() {
                    row_scale[i] *= rn;
                    for j in 0..n {
                        scaled[(i, j)] /= rn;
                    }
                }
            }
            for j in 0..n {
                let cn = scaled.column(j).norm();
                if cn > 1e-30 && cn.is_finite() {
                    col_scale[j] *= cn;
                    for i in 0..n {
                        scaled[(i, j)] /= cn;
                    }
                }
            }
        }
    }

    let svd = scaled.svd(true, true);
    let s_max = svd.singular_values.iter().copied().fold(0.0_f64, f64::max);
    if !s_max.is_finite() || s_max <= 1e-18 {
        return Err(Qg2fSvError::CalibrationFailed(
            "singular calibration optimality Jacobian".into(),
        ));
    }
    let s_min = svd
        .singular_values
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    let tol = 1e-12 * s_max;
    if !s_min.is_finite() || s_min <= tol {
        return Err(Qg2fSvError::CalibrationFailed(
            "ill-conditioned calibration optimality Jacobian".into(),
        ));
    }
    let cond = s_max / s_min;
    let inv_scaled = svd.pseudo_inverse(tol).map_err(|_| {
        Qg2fSvError::CalibrationFailed("SVD pseudo-inverse failed in 2F-SV IFT".into())
    })?;
    let mut inv = DMatrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            inv[(i, j)] = inv_scaled[(i, j)] / (col_scale[i] * row_scale[j]);
        }
    }
    if inv.iter().any(|v| !v.is_finite()) {
        return Err(Qg2fSvError::CalibrationFailed(
            "non-finite SVD inverse in 2F-SV IFT".into(),
        ));
    }
    Ok((inv, cond))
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
        let prices0: Vec<f64> = quotes.iter().map(|q| q.market_price.val()).collect();
        let weights: Vec<f64> = quotes.iter().map(|q| q.weight).collect();

        let qp_d8 = extract_primal_quote_params::<Dual<8>, _>(quotes);
        let qp_d2 = extract_primal_quote_params::<Dual2<2>, _>(quotes);

        // 2. Safeguarded unconstrained LM in strictly-PSD correlation-elliptope coordinates.
        let init_phys = layout.initial_phys(cfg);
        let init_u = layout.phys_to_u(cfg, &init_phys);
        let sol_u = levenberg_marquardt(
            DVector::from_vec(init_u),
            |u_vec| {
                let mut r_vec = DVector::zeros(m_quotes);
                let mut j_mat = DMatrix::zeros(m_quotes, p_dim);
                for chunk_start in (0..p_dim).step_by(8) {
                    let chunk_len = (p_dim - chunk_start).min(8);
                    let u_d8: Vec<Dual<8>> = (0..p_dim)
                        .map(|idx| {
                            if idx >= chunk_start && idx < chunk_start + chunk_len {
                                Dual::<8>::variable(u_vec[idx], idx - chunk_start)
                            } else {
                                Dual::<8>::from_value(u_vec[idx])
                            }
                        })
                        .collect();
                    let phys_d8 = layout.u_to_phys(cfg, &u_d8);
                    let mdl = layout.build_model_phys(
                        cfg,
                        Dual::from_value(k1_0),
                        Dual::from_value(k2_0),
                        Dual::from_value(th_0),
                        Dual::from_value(v0_0),
                        &phys_d8,
                    );
                    match eval_grouped_calibration_prices(
                        &mdl,
                        &primal_disc,
                        &primal_fwd,
                        &groups,
                        &qp_d8,
                    ) {
                        Ok(pvs) => {
                            for i in 0..m_quotes {
                                if chunk_start == 0 {
                                    r_vec[i] = weights[i] * (pvs[i].val - prices0[i]);
                                }
                                for c in 0..chunk_len {
                                    j_mat[(i, chunk_start + c)] = weights[i] * pvs[i].d[c];
                                }
                            }
                        }
                        Err(_) => {
                            r_vec.fill(f64::NAN);
                            break;
                        }
                    }
                }
                (r_vec, j_mat)
            },
            cfg.tol,
            cfg.max_iter,
        )
        .map_err(|e| Qg2fSvError::CalibrationFailed(format!("LM solver failed: {e}")))?;

        let sol_u_slice: Vec<f64> = sol_u.iter().copied().collect();
        let mut theta_star: Vec<f64> = layout.u_to_phys(cfg, &sol_u_slice);

        // 3. Physical-coordinate equilibrated Gauss-Newton polish.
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

        let eval_phys_primal_and_jac =
            |th: &[f64]| -> Result<(Vec<f64>, DMatrix<f64>), Qg2fSvError> {
                let mut r = vec![0.0; m_quotes];
                let mut jac = DMatrix::zeros(m_quotes, p_dim);
                for chunk_start in (0..p_dim).step_by(8) {
                    let chunk_len = (p_dim - chunk_start).min(8);
                    let params: Vec<Dual<8>> = (0..p_dim)
                        .map(|idx| {
                            if idx >= chunk_start && idx < chunk_start + chunk_len {
                                Dual::<8>::variable(th[idx], idx - chunk_start)
                            } else {
                                Dual::<8>::from_value(th[idx])
                            }
                        })
                        .collect();
                    let mdl = layout.build_model_phys(
                        cfg,
                        Dual::from_value(k1_0),
                        Dual::from_value(k2_0),
                        Dual::from_value(th_0),
                        Dual::from_value(v0_0),
                        &params,
                    );
                    let pvs = eval_grouped_calibration_prices(
                        &mdl,
                        &primal_disc,
                        &primal_fwd,
                        &groups,
                        &qp_d8,
                    )?;
                    for i in 0..m_quotes {
                        if chunk_start == 0 {
                            r[i] = weights[i] * (pvs[i].val - prices0[i]);
                        }
                        for c in 0..chunk_len {
                            jac[(i, chunk_start + c)] = weights[i] * pvs[i].d[c];
                        }
                    }
                }
                Ok((r, jac))
            };

        let equilibrated_grad_norm = |jac: &DMatrix<f64>, r: &[f64]| -> f64 {
            let jt_r = jac.transpose() * DVector::from_column_slice(r);
            let mut acc = 0.0;
            for a in 0..p_dim {
                let col_n = jac.column(a).norm().max(1e-30);
                let g = jt_r[a] / col_n;
                acc += g * g;
            }
            acc.sqrt()
        };

        for _ in 0..12 {
            let (r_cur, jac_cur) = eval_phys_primal_and_jac(&theta_star)?;
            let cost_cur: f64 = r_cur.iter().map(|v| v * v).sum();
            let g_cur = equilibrated_grad_norm(&jac_cur, &r_cur);
            if g_cur <= 1e-14 * (1.0 + cost_cur.sqrt()) {
                break;
            }
            let jt_r = jac_cur.transpose() * DVector::from_column_slice(&r_cur);
            let jtj = jac_cur.transpose() * &jac_cur;
            if let Ok((inv_jtj, _)) = svd_guarded_inverse(&jtj) {
                let step = -inv_jtj * jt_r;
                if step.norm() <= 1e-15 * (1.0 + DVector::from_column_slice(&theta_star).norm()) {
                    break;
                }
                let mut accepted = false;
                let mut alpha_ls = 1.0;
                for _ in 0..6 {
                    let cand: Vec<f64> = theta_star
                        .iter()
                        .enumerate()
                        .map(|(idx, &v)| v + alpha_ls * step[idx])
                        .collect();
                    if is_feasible_phys(&cand)
                        && let Ok((r_cand, jac_cand)) = eval_phys_primal_and_jac(&cand)
                    {
                        let cost_cand: f64 = r_cand.iter().map(|v| v * v).sum();
                        let g_cand = equilibrated_grad_norm(&jac_cand, &r_cand);
                        if cost_cand < cost_cur
                            || (cost_cand <= cost_cur * (1.0 + 1e-10) + 1e-28 && g_cand < g_cur)
                        {
                            theta_star = cand;
                            accepted = true;
                            break;
                        }
                    }
                    alpha_ls *= 0.5;
                }
                if !accepted {
                    break;
                }
            } else {
                break;
            }
        }

        // 4. Exact second-order physical optimality Hessian H_opt & full-Newton polish.
        struct SecondOrderEval {
            res: Vec<f64>,
            jac: Vec<f64>,
            h_opt: Vec<f64>,
            j_q: Vec<f64>,
        }
        let eval_second_order_at = |th: &[f64]| -> Result<SecondOrderEval, Qg2fSvError> {
            let eval_pair = |a_idx: usize, b_idx: usize| -> Result<Vec<Dual2<2>>, Qg2fSvError> {
                let params: Vec<Dual2<2>> = (0..p_dim)
                    .map(|idx| {
                        if idx == a_idx {
                            Dual2::<2>::variable(th[idx], 0)
                        } else if idx == b_idx {
                            Dual2::<2>::variable(th[idx], 1)
                        } else {
                            Dual2::<2>::from_value(th[idx])
                        }
                    })
                    .collect();
                let mdl = layout.build_model_phys(
                    cfg,
                    Dual2::from_value(k1_0),
                    Dual2::from_value(k2_0),
                    Dual2::from_value(th_0),
                    Dual2::from_value(v0_0),
                    &params,
                );
                eval_grouped_calibration_prices(&mdl, &primal_disc, &primal_fwd, &groups, &qp_d2)
            };

            let mut res_p = vec![0.0; m_quotes];
            let mut j_p = vec![0.0; m_quotes * p_dim];
            let mut d2_p = vec![0.0; m_quotes * p_dim * p_dim];
            for a in 0..p_dim {
                let diag_pvs = eval_pair(a, a)?;
                for i in 0..m_quotes {
                    if a == 0 {
                        res_p[i] = weights[i] * (diag_pvs[i].val - prices0[i]);
                    }
                    j_p[i * p_dim + a] = weights[i] * diag_pvs[i].d1[0];
                    d2_p[(i * p_dim + a) * p_dim + a] = weights[i] * diag_pvs[i].d2[0][0];
                }
                for b in (a + 1)..p_dim {
                    let pair_pvs = eval_pair(a, b)?;
                    for i in 0..m_quotes {
                        let h_ab = weights[i] * pair_pvs[i].d2[0][1];
                        d2_p[(i * p_dim + a) * p_dim + b] = h_ab;
                        d2_p[(i * p_dim + b) * p_dim + a] = h_ab;
                    }
                }
            }
            let mut h_opt_s = vec![0.0; p_dim * p_dim];
            let mut j_q_s = vec![0.0; p_dim * m_quotes];
            for a in 0..p_dim {
                for i in 0..m_quotes {
                    j_q_s[a * m_quotes + i] = -weights[i] * j_p[i * p_dim + a];
                }
                for b in 0..p_dim {
                    let mut acc = 0.0;
                    for i in 0..m_quotes {
                        acc += j_p[i * p_dim + a] * j_p[i * p_dim + b]
                            + res_p[i] * d2_p[(i * p_dim + a) * p_dim + b];
                    }
                    h_opt_s[a * p_dim + b] = acc;
                }
            }
            Ok(SecondOrderEval {
                res: res_p,
                jac: j_p,
                h_opt: h_opt_s,
                j_q: j_q_s,
            })
        };

        let mut so = eval_second_order_at(&theta_star)?;
        for _ in 0..6 {
            let jac_mat = DMatrix::from_row_slice(m_quotes, p_dim, &so.jac);
            let g_norm = equilibrated_grad_norm(&jac_mat, &so.res);
            let cost_cur: f64 = so.res.iter().map(|v| v * v).sum();
            let h_mat = DMatrix::from_row_slice(p_dim, p_dim, &so.h_opt);
            let jt_r = jac_mat.transpose() * DVector::from_column_slice(&so.res);
            if let Ok((inv_h, _)) = svd_guarded_inverse(&h_mat) {
                let step = -inv_h * jt_r;
                if step.norm() <= 1e-14 * (1.0 + DVector::from_column_slice(&theta_star).norm()) {
                    break;
                }
                let mut accepted = false;
                let mut alpha_ls = 1.0;
                for _ in 0..4 {
                    let cand: Vec<f64> = theta_star
                        .iter()
                        .enumerate()
                        .map(|(idx, &v)| v + alpha_ls * step[idx])
                        .collect();
                    if is_feasible_phys(&cand)
                        && let Ok(next_so) = eval_second_order_at(&cand)
                    {
                        let jac_next = DMatrix::from_row_slice(m_quotes, p_dim, &next_so.jac);
                        let g_next = equilibrated_grad_norm(&jac_next, &next_so.res);
                        let cost_next: f64 = next_so.res.iter().map(|v| v * v).sum();
                        if g_next < g_norm && cost_next <= cost_cur * (1.0 + 1e-8) + 1e-24 {
                            theta_star = cand;
                            so = next_so;
                            accepted = true;
                            break;
                        }
                    }
                    alpha_ls *= 0.5;
                }
                if accepted {
                    continue;
                }
            }
            break;
        }

        let res_primal = so.res;
        let j_phys = so.jac;
        let h_opt_slice = so.h_opt;
        let j_q_slice = so.j_q;
        let h_opt_mat = DMatrix::from_row_slice(p_dim, p_dim, &h_opt_slice);
        let (inv_h_opt, cond_h) = svd_guarded_inverse(&h_opt_mat)?;

        let r_norm = res_primal.iter().map(|v| v * v).sum::<f64>().sqrt();
        let mkt_norm = (0..m_quotes)
            .map(|i| (weights[i] * prices0[i]).powi(2))
            .sum::<f64>()
            .sqrt()
            .max(1e-12);
        let stat_tol = (cfg.tol * 1e4).clamp(1e-6, 1e-4);
        if r_norm > 1e-9 * mkt_norm {
            for a in 0..p_dim {
                let mut col_sq = 0.0;
                let mut grad = 0.0;
                for i in 0..m_quotes {
                    let j_ia = j_phys[i * p_dim + a];
                    col_sq += j_ia * j_ia;
                    grad += j_ia * res_primal[i];
                }
                let col_norm = col_sq.sqrt();
                if !col_norm.is_finite() || col_norm <= 1e-30 {
                    return Err(Qg2fSvError::CalibrationFailed(
                        "unidentifiable parameter in 2F-SV calibration".into(),
                    ));
                }
                let rel_grad = grad.abs() / (col_norm * r_norm);
                if !rel_grad.is_finite() || rel_grad > stat_tol {
                    return Err(Qg2fSvError::CalibrationFailed(
                        "2F-SV calibration did not reach a physical stationary point".into(),
                    ));
                }
            }
        }

        // Row-equilibrate (H_opt, J_q) for IftSystemSensitivity.
        let mut h_opt_eq = h_opt_slice.clone();
        let mut j_q_eq = j_q_slice.clone();
        for a in 0..p_dim {
            let scale_a = h_opt_slice[a * p_dim + a].abs().sqrt().max(1e-30);
            for b in 0..p_dim {
                h_opt_eq[a * p_dim + b] /= scale_a;
            }
            for i in 0..m_quotes {
                j_q_eq[a * m_quotes + i] /= scale_a;
            }
        }
        let sensitivity =
            IftSystemSensitivity::from_matrices(&h_opt_eq, p_dim, p_dim, &j_q_eq, m_quotes);

        let sq_sum: f64 = res_primal.iter().map(|r| r * r).sum();
        let rmse = (sq_sum / m_quotes as f64).sqrt();
        let max_abs_error = res_primal.iter().map(|r| r.abs()).fold(0.0_f64, f64::max);

        // 5. Generic <T: Real> 1-/2-pass IFT lift onto converged theta_star.
        let qp_t: Vec<QuoteScalarParams<T>> = quotes
            .iter()
            .map(|q| match &q.instrument {
                Qg2fSvCalibrationInstrument::EuropeanSwaption { strike, .. } => QuoteScalarParams {
                    notional: q.notional,
                    strike: *strike,
                    gearing_1: T::one(),
                    gearing_2: T::zero(),
                    margin: T::zero(),
                },
                Qg2fSvCalibrationInstrument::CmsSpreadOption {
                    gearing_1,
                    gearing_2,
                    margin,
                    strike,
                    ..
                } => QuoteScalarParams {
                    notional: q.notional,
                    strike: *strike,
                    gearing_1: *gearing_1,
                    gearing_2: *gearing_2,
                    margin: *margin,
                },
            })
            .collect();

        let any_curve_deriv = groups.iter().any(|g| match g {
            GroupedInstrument::SwaptionStrip { swap_times, .. } => swap_times.iter().any(|&ts| {
                discount_curve
                    .discount_factor(ts)
                    .has_nonzero_derivative_lanes()
                    || forward_curve
                        .discount_factor(ts)
                        .has_nonzero_derivative_lanes()
            }),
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
        });
        let any_input_deriv = cfg.kappa_1.has_nonzero_derivative_lanes()
            || cfg.kappa_2.has_nonzero_derivative_lanes()
            || cfg.theta_v.has_nonzero_derivative_lanes()
            || cfg.v0.has_nonzero_derivative_lanes()
            || any_curve_deriv
            || quotes.iter().enumerate().any(|(i, q)| {
                q.market_price.has_nonzero_derivative_lanes()
                    || qp_t[i].notional.has_nonzero_derivative_lanes()
                    || qp_t[i].strike.has_nonzero_derivative_lanes()
                    || qp_t[i].gearing_1.has_nonzero_derivative_lanes()
                    || qp_t[i].gearing_2.has_nonzero_derivative_lanes()
                    || qp_t[i].margin.has_nonzero_derivative_lanes()
            });

        let mut theta_t: Vec<T> = theta_star.iter().map(|&v| T::from_f64(v)).collect();
        if any_input_deriv {
            let n_passes = if T::needs_second_order() { 2 } else { 1 };
            let use_square_exact = m_quotes == p_dim
                && max_abs_error
                    <= 1e-7 * (1.0 + prices0.iter().map(|v| v.abs()).fold(0.0_f64, f64::max));

            if use_square_exact {
                let j_sq = DMatrix::from_row_slice(p_dim, p_dim, &j_phys);
                let (inv_j_sq, _) = svd_guarded_inverse(&j_sq)?;
                for _ in 0..n_passes {
                    let mdl_t = layout.build_model_phys(
                        cfg,
                        cfg.kappa_1,
                        cfg.kappa_2,
                        cfg.theta_v,
                        cfg.v0,
                        &theta_t,
                    );
                    let pvs_t = eval_grouped_calibration_prices(
                        &mdl_t,
                        discount_curve,
                        forward_curve,
                        &groups,
                        &qp_t,
                    )?;
                    let r_t: Vec<T> = (0..m_quotes)
                        .map(|i| (pvs_t[i] - quotes[i].market_price) * weights[i])
                        .collect();
                    for a in 0..p_dim {
                        let mut corr = T::zero();
                        for i in 0..p_dim {
                            let c = inv_j_sq[(a, i)];
                            if c != 0.0 {
                                corr += (r_t[i] - r_t[i].val()) * c;
                            }
                        }
                        theta_t[a] -= corr;
                    }
                }
            } else {
                let disc_j1 = JetCurve {
                    inner: discount_curve,
                    _marker: std::marker::PhantomData,
                };
                let fwd_j1 = JetCurve {
                    inner: forward_curve,
                    _marker: std::marker::PhantomData,
                };
                let k1_j1 = Jet1::constant(cfg.kappa_1);
                let k2_j1 = Jet1::constant(cfg.kappa_2);
                let th_j1 = Jet1::constant(cfg.theta_v);
                let v0_j1 = Jet1::constant(cfg.v0);
                let qp_j1: Vec<QuoteScalarParams<Jet1<T>>> = qp_t
                    .iter()
                    .map(|p| QuoteScalarParams {
                        notional: Jet1::constant(p.notional),
                        strike: Jet1::constant(p.strike),
                        gearing_1: Jet1::constant(p.gearing_1),
                        gearing_2: Jet1::constant(p.gearing_2),
                        margin: Jet1::constant(p.margin),
                    })
                    .collect();
                for _ in 0..n_passes {
                    let mut g_t = Vec::with_capacity(p_dim);
                    for a in 0..p_dim {
                        let theta_j1: Vec<Jet1<T>> = theta_t
                            .iter()
                            .enumerate()
                            .map(|(b, &v)| {
                                if b == a {
                                    Jet1::variable(v)
                                } else {
                                    Jet1::constant(v)
                                }
                            })
                            .collect();
                        let mdl_j1 =
                            layout.build_model_phys(cfg, k1_j1, k2_j1, th_j1, v0_j1, &theta_j1);
                        let pvs_j1 = eval_grouped_calibration_prices(
                            &mdl_j1, &disc_j1, &fwd_j1, &groups, &qp_j1,
                        )?;
                        let mut acc = T::zero();
                        for i in 0..m_quotes {
                            let r_i = (pvs_j1[i].v - quotes[i].market_price) * weights[i];
                            let dr_ia = pvs_j1[i].dv * weights[i];
                            acc += dr_ia * r_i;
                        }
                        g_t.push(acc);
                    }
                    for a in 0..p_dim {
                        let mut corr = T::zero();
                        for b in 0..p_dim {
                            let c = inv_h_opt[(a, b)];
                            if c != 0.0 {
                                corr += (g_t[b] - g_t[b].val()) * c;
                            }
                        }
                        theta_t[a] -= corr;
                    }
                }
            }
        }

        if theta_t.iter().any(|v| !v.all_lanes_finite()) {
            return Err(Qg2fSvError::CalibrationFailed(
                "non-finite lifted parameter in 2F-SV IFT calibration".into(),
            ));
        }

        let final_model =
            layout.build_model_phys(cfg, cfg.kappa_1, cfg.kappa_2, cfg.theta_v, cfg.v0, &theta_t);
        let final_pvs = eval_grouped_calibration_prices(
            &final_model,
            discount_curve,
            forward_curve,
            &groups,
            &qp_t,
        )?;
        let residuals: Vec<T> = (0..m_quotes)
            .map(|i| (final_pvs[i] - quotes[i].market_price) * weights[i])
            .collect();

        Ok(Qg2fSvCalibrationResult {
            model: final_model,
            rmse,
            max_abs_error,
            residuals,
            sensitivity,
            condition_number: cond_h,
        })
    })
}
