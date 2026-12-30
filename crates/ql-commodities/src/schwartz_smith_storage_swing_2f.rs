//! Generic `<T: Real>` 2-Factor Seasonal Schwartz–Smith (`(\chi_t, \xi_t)`) Gas Storage
//! & Multi-Exercise Swing Engine.
//!
//! - **Market-curve-anchored 2F Schwartz–Smith model** (Schwartz & Smith 2000; Boogert & de Jong
//!   2008, 2011; Chen & Forsyth 2007) with exact variance-drift convexity
//!   $\mathbb{E}^{\mathbb{Q}}\[S_t\] = F_{\mathrm{mkt}}(0, t)$, exact conditional futures
//!   $F(t, T)$, and smooth $\kappa_\chi \to 0$ OU moments via [`ql_math::ou_moments::decay_ratio`].
//! - **2D $(\chi, \xi) \times I$ Hundsdorfer–Verwer ADI PDE + Semi-Lagrangian / Bang-Bang DP**
//!   in variance-normalized coordinates with $C^\infty$ Il'in / Scharfetter–Gummel M-matrix-safe
//!   advection stencils, Rannacher startup, and directional Thomas LU factors shared across all
//!   $N_I$ inventory/volume slices.
//! - **Two-Pass Out-of-Sample Bang-Bang LSMC + Rogers Martingale Dual Upper Bound** (Rogers 2002;
//!   Gyurkó–Hambly–Witte 2011) with [`ql_math::PhiloxRng`] antithetic bivariate Gaussian draws,
//!   Stage-1 quadratic basis `(1, chi, xi, chi^2, chi*xi, xi^2)` regressions, Stage-2 unbiased
//!   out-of-sample primal lower bound with frozen policy for exact Danskin `<T: Real>` AD, and
//!   nested 1-step sub-simulation martingale increments certifying `[primal_lower, dual_upper]`.
//! - **`IftSystemSensitivity` pullback helpers** mapping [`CalibratedSchwartzSmith2F`] quote
//!   sensitivities into 2F storage and swing Greeks.

use nalgebra::{DMatrix, DVector};
use ql_ad::{Dual, Real, TapeScope};
use ql_instruments::OptionType;
use ql_math::PhiloxRng;
use ql_math::ou_moments::decay_ratio;
use ql_math::sample_moments::AntitheticMean;
use thiserror::Error;

use crate::swing_storage::{
    InventoryValue, antithetic_mean_and_se, include_rate_knots, interp_linear, inventory_grid,
    storage_cashflow,
};
use crate::{
    CalibratedSchwartzSmith2F, CommodityFuturesCurve, SchwartzSmith2F, SeasonalParams,
    StorageRatchetPoint,
};

const MAX_STATE_SLICES: usize = 4096;
const MAX_STATE_CELLS: usize = 8_388_608;
const MAX_LSMC_TRAIN_CELLS: usize = 33_554_432;
// Only absorb roundoff from scaling and subtracting the mandatory volume.
const GRID_TOL: f64 = 8. * f64::EPSILON;

/// Typed errors returned by the 2-factor Schwartz–Smith gas storage and swing engines.
#[derive(Clone, Debug, Error, PartialEq)]
pub enum StorageSwing2fError {
    #[error("invalid 2F Schwartz-Smith storage/swing input: {0}")]
    InvalidInput(&'static str),
    #[error("invalid storage ratchet schedule: {0}")]
    InvalidRatchet(&'static str),
    #[error("invalid PDE or Monte Carlo grid configuration: {0}")]
    InvalidGrid(&'static str),
    #[error("infeasible volume or inventory constraint: {0}")]
    InfeasibleConstraint(&'static str),
    #[error("numerical failure in 2F storage/swing solver: {0}")]
    NumericalFailure(&'static str),
}

type Res<U> = Result<U, StorageSwing2fError>;

#[inline]
fn ensure_finite<T: Real>(x: T, msg: &'static str) -> Res<T> {
    if x.all_lanes_finite() {
        Ok(x)
    } else {
        Err(StorageSwing2fError::NumericalFailure(msg))
    }
}

#[inline]
fn ensure_all_finite<T: Real>(vals: &[T], msg: &'static str) -> Res<()> {
    if vals.iter().all(Real::all_lanes_finite) {
        Ok(())
    } else {
        Err(StorageSwing2fError::NumericalFailure(msg))
    }
}

// ============================================================================
// 1. Seasonal 2-Factor Schwartz–Smith Model (<T: Real>)
// ============================================================================

/// Risk-neutral 2-factor Schwartz–Smith parameters anchored to a [`CommodityFuturesCurve`]:
/// $d\chi_t = -\kappa_\chi \chi_t\,dt + \sigma_\chi\,dW_t^\chi$,
/// $d\xi_t = \mu_\xi^*\,dt + \sigma_\xi\,dW_t^\xi$, $\mathrm{Corr}(dW^\chi, dW^\xi) = \rho$.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SchwartzSmith2fParams<T: Real = f64> {
    /// Short-term mean-reversion speed $\kappa_\chi \ge 0$.
    pub kappa_chi: T,
    /// Short-term factor volatility $\sigma_\chi \ge 0$.
    pub sigma_chi: T,
    /// Risk-neutral drift $\mu_\xi^*$ of the equilibrium factor $\xi_t$.
    pub mu_xi_star: T,
    /// Equilibrium factor volatility $\sigma_\xi \ge 0$.
    pub sigma_xi: T,
    /// Instantaneous Brownian correlation $\rho_{\chi\xi} \in (-1, 1)$.
    pub rho: T,
}

/// Exact bivariate Gaussian transition moments for $(\chi_{t+\Delta t}, \xi_{t+\Delta t})$
/// conditional on $(\chi_t, \xi_t)$ over $\Delta t \ge 0$.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BivariateStepMoments<T: Real = f64> {
    pub alpha: T,
    pub std_chi: T,
    pub std_xi: T,
    pub step_corr: T,
    pub step_corr_perp: T,
    pub drift_xi: T,
}

impl<T: Real> SchwartzSmith2fParams<T> {
    /// Extracts dynamics parameters from a [`SchwartzSmith2F`] model.
    pub fn from_schwartz_smith(model: &SchwartzSmith2F<T>) -> Self {
        Self {
            kappa_chi: model.kappa,
            sigma_chi: model.sigma_chi,
            mu_xi_star: model.mu_xi,
            sigma_xi: model.sigma_xi,
            rho: model.rho,
        }
    }

    /// Maps every `<T: Real>` field through `f`.
    pub fn map_real<U: Real>(&self, f: impl Fn(T) -> U) -> SchwartzSmith2fParams<U> {
        SchwartzSmith2fParams {
            kappa_chi: f(self.kappa_chi),
            sigma_chi: f(self.sigma_chi),
            mu_xi_star: f(self.mu_xi_star),
            sigma_xi: f(self.sigma_xi),
            rho: f(self.rho),
        }
    }

    /// Validates parameter domains and finite AD lanes.
    pub fn validate(&self) -> Res<()> {
        let all = [
            self.kappa_chi,
            self.sigma_chi,
            self.mu_xi_star,
            self.sigma_xi,
            self.rho,
        ];
        if !all.iter().all(Real::all_lanes_finite) {
            return Err(StorageSwing2fError::InvalidInput(
                "model parameters must have finite value and derivative lanes",
            ));
        }
        if self.kappa_chi.val() < 0.0 || self.sigma_chi.val() < 0.0 || self.sigma_xi.val() < 0.0 {
            return Err(StorageSwing2fError::InvalidInput(
                "kappa_chi, sigma_chi, and sigma_xi must be non-negative",
            ));
        }
        if !(self.rho.val() > -1.0 && self.rho.val() < 1.0) {
            return Err(StorageSwing2fError::InvalidInput(
                "factor correlation rho must lie strictly inside (-1, 1)",
            ));
        }
        Ok(())
    }

    /// Exact log-spot variance $V_S(0, t) = \mathrm{Var}^{\mathbb{Q}}(\chi_t + \xi_t \mid \mathcal{F}_0)$.
    pub fn log_spot_variance(&self, t: T) -> Res<T> {
        TapeScope::rollback_on_err(|| {
            self.validate()?;
            if !t.all_lanes_finite() || t.val() < 0.0 {
                return Err(StorageSwing2fError::InvalidInput(
                    "time t must be finite and >= 0",
                ));
            }
            ensure_finite(
                self.log_spot_variance_unchecked(t),
                "non-finite log-spot variance",
            )
        })
    }

    #[inline]
    fn log_spot_variance_unchecked(&self, t: T) -> T {
        let two = T::from_f64(2.0);
        let v_chi = self.sigma_chi * self.sigma_chi * t * decay_ratio(two * self.kappa_chi * t);
        let v_xi = self.sigma_xi * self.sigma_xi * t;
        let cov =
            two * self.rho * self.sigma_chi * self.sigma_xi * t * decay_ratio(self.kappa_chi * t);
        (v_chi + v_xi + cov).max_val(T::zero())
    }

    /// Exact log-futures variance $V_F(t, T) = \mathrm{Var}^{\mathbb{Q}}(\ln F(t, T) \mid \mathcal{F}_0)
    /// = V_S(0, T) - V_S(0, T - t)$ for $0 \le t \le T$.
    pub fn log_futures_variance(&self, t_obs: T, t_mat: T) -> Res<T> {
        TapeScope::rollback_on_err(|| {
            self.validate()?;
            if !t_obs.all_lanes_finite()
                || !t_mat.all_lanes_finite()
                || t_obs.val() < 0.0
                || t_mat.val() < t_obs.val()
            {
                return Err(StorageSwing2fError::InvalidInput(
                    "log_futures_variance requires finite 0 <= t_obs <= t_mat",
                ));
            }
            ensure_finite(
                self.log_futures_variance_unchecked(t_obs, t_mat),
                "non-finite log-futures variance",
            )
        })
    }

    #[inline]
    fn log_futures_variance_unchecked(&self, t_obs: T, t_mat: T) -> T {
        let two = T::from_f64(2.0);
        let e = (-self.kappa_chi * (t_mat - t_obs).max_val(T::zero())).exp();
        let v_chi = e
            * e
            * self.sigma_chi
            * self.sigma_chi
            * t_obs
            * decay_ratio(two * self.kappa_chi * t_obs);
        let v_xi = self.sigma_xi * self.sigma_xi * t_obs;
        let cov = two
            * e
            * self.rho
            * self.sigma_chi
            * self.sigma_xi
            * t_obs
            * decay_ratio(self.kappa_chi * t_obs);
        (v_chi + v_xi + cov).max_val(T::zero())
    }

    /// Residual log-spot variance $\mathrm{Var}^{\mathbb{Q}}(\ln S_T \mid \mathcal{F}_t) = V_S(0, T - t)$.
    pub fn residual_spot_variance(&self, t_obs: T, t_mat: T) -> Res<T> {
        TapeScope::rollback_on_err(|| {
            self.validate()?;
            if !t_obs.all_lanes_finite()
                || !t_mat.all_lanes_finite()
                || t_obs.val() < 0.0
                || t_mat.val() < t_obs.val()
            {
                return Err(StorageSwing2fError::InvalidInput(
                    "residual_spot_variance requires finite 0 <= t_obs <= t_mat",
                ));
            }
            let rem = (t_mat - t_obs).max_val(T::zero());
            ensure_finite(
                self.log_spot_variance_unchecked(rem),
                "non-finite residual spot variance",
            )
        })
    }

    /// Market-curve-anchored spot price $S_t = F_{\mathrm{mkt}}(0, t)\exp(\chi_t + (\xi_t - \mu_\xi^* t) - \frac{1}{2}V_S(0, t))$.
    pub fn spot_price(&self, curve: &CommodityFuturesCurve<T>, t: T, chi: T, xi: T) -> Res<T> {
        TapeScope::rollback_on_err(|| {
            self.validate()?;
            if ![t, chi, xi].iter().all(Real::all_lanes_finite) || t.val() < 0.0 {
                return Err(StorageSwing2fError::InvalidInput(
                    "spot_price requires finite t >= 0 and (chi, xi)",
                ));
            }
            let fwd = curve.futures_price(t);
            if !fwd.all_lanes_finite() || fwd.val() <= 0.0 {
                return Err(StorageSwing2fError::InvalidInput(
                    "non-positive or non-finite forward price",
                ));
            }
            let v_s = self.log_spot_variance_unchecked(t);
            let spot = fwd * (chi + (xi - self.mu_xi_star * t) - v_s * T::from_f64(0.5)).exp();
            ensure_finite(spot, "non-finite spot price")
        })
    }

    /// Exact conditional futures price $F(t, T) = \mathbb{E}^{\mathbb{Q}}\[S_T \mid \mathcal{F}_t\]$.
    pub fn conditional_futures_price(
        &self,
        curve: &CommodityFuturesCurve<T>,
        t: T,
        maturity: T,
        chi: T,
        xi: T,
    ) -> Res<T> {
        TapeScope::rollback_on_err(|| {
            self.validate()?;
            if ![t, maturity, chi, xi].iter().all(Real::all_lanes_finite)
                || t.val() < 0.0
                || maturity.val() < t.val()
            {
                return Err(StorageSwing2fError::InvalidInput(
                    "conditional_futures_price requires finite 0 <= t <= maturity and (chi, xi)",
                ));
            }
            let fwd = curve.futures_price(maturity);
            if !fwd.all_lanes_finite() || fwd.val() <= 0.0 {
                return Err(StorageSwing2fError::InvalidInput(
                    "non-positive or non-finite forward price",
                ));
            }
            let e_rem = (-self.kappa_chi * (maturity - t).max_val(T::zero())).exp();
            let v_f = self.log_futures_variance_unchecked(t, maturity);
            let fut =
                fwd * (e_rem * chi + (xi - self.mu_xi_star * t) - v_f * T::from_f64(0.5)).exp();
            ensure_finite(fut, "non-finite conditional futures price")
        })
    }

    /// Exact bivariate Gaussian transition moments over `dt >= 0` (AD-smooth even at $\sigma = 0$ or $\kappa = 0$).
    pub fn bivariate_transition(&self, dt: T) -> Res<BivariateStepMoments<T>> {
        TapeScope::rollback_on_err(|| {
            self.validate()?;
            if !dt.all_lanes_finite() || dt.val() < 0.0 {
                return Err(StorageSwing2fError::InvalidInput(
                    "transition dt must be finite and >= 0",
                ));
            }
            let m = self.bivariate_transition_unchecked(dt);
            ensure_all_finite(
                &[
                    m.alpha,
                    m.std_chi,
                    m.std_xi,
                    m.step_corr,
                    m.step_corr_perp,
                    m.drift_xi,
                ],
                "non-finite bivariate transition moments",
            )?;
            Ok(m)
        })
    }

    #[inline]
    fn bivariate_transition_unchecked(&self, dt: T) -> BivariateStepMoments<T> {
        let kdt = self.kappa_chi * dt;
        let dr1 = decay_ratio(kdt);
        let dr2 = decay_ratio(kdt * T::from_f64(2.0));
        let sqrt_dt = dt.max_val(T::zero()).sqrt();
        let sqrt_dr2 = dr2.max_val(T::from_f64(1e-30)).sqrt();
        let step_corr = self.rho * (dr1 / sqrt_dr2);
        BivariateStepMoments {
            alpha: (-kdt).exp(),
            std_chi: self.sigma_chi * sqrt_dt * sqrt_dr2,
            std_xi: self.sigma_xi * sqrt_dt,
            step_corr,
            step_corr_perp: (T::one() - step_corr * step_corr)
                .max_val(T::from_f64(1e-30))
                .sqrt(),
            drift_xi: self.mu_xi_star * dt,
        }
    }
}

// ============================================================================
// 2. Contract Specifications, Configurations & Reports
// ============================================================================

/// Inventory-dimension continuation interpolation scheme for gas storage DP.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum InventoryInterpolation {
    /// Piecewise-linear interpolation along inventory (preserves concavity & vertex optimum).
    #[default]
    Linear,
    /// Fritsch–Carlson monotone cubic Hermite (PCHIP) interpolation with exact interior root check.
    MonotoneCubic,
}

/// Terminal inventory valuation / penalty rule applied after the final storage decision date.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub enum TerminalInventoryRule<T: Real = f64> {
    /// Zero salvage value and zero penalty (matches 1F [`crate::price_gas_storage`]).
    #[default]
    ZeroSalvage,
    /// Liquidate remaining inventory at $\max((1 - \alpha_{\mathrm{out}}) S_T - c_{\mathrm{out}}, 0) \cdot I_{\mathrm{end}}$.
    LiquidateAtSpot,
    /// Asymmetric fixed + spot-indexed penalty relative to `target_inventory` in `[0, max_capacity]`.
    TargetPenalty {
        target_inventory: f64,
        shortfall_penalty_per_unit: T,
        shortfall_spot_multiplier: T,
        excess_penalty_per_unit: T,
        excess_spot_multiplier: T,
    },
}

impl<T: Real> TerminalInventoryRule<T> {
    pub fn map_real<U: Real>(&self, f: impl Fn(T) -> U) -> TerminalInventoryRule<U> {
        match *self {
            Self::ZeroSalvage => TerminalInventoryRule::ZeroSalvage,
            Self::LiquidateAtSpot => TerminalInventoryRule::LiquidateAtSpot,
            Self::TargetPenalty {
                target_inventory,
                shortfall_penalty_per_unit,
                shortfall_spot_multiplier,
                excess_penalty_per_unit,
                excess_spot_multiplier,
            } => TerminalInventoryRule::TargetPenalty {
                target_inventory,
                shortfall_penalty_per_unit: f(shortfall_penalty_per_unit),
                shortfall_spot_multiplier: f(shortfall_spot_multiplier),
                excess_penalty_per_unit: f(excess_penalty_per_unit),
                excess_spot_multiplier: f(excess_spot_multiplier),
            },
        }
    }
}

/// Natural gas storage contract specification for the 2-factor Schwartz–Smith engine.
#[derive(Clone, Debug, PartialEq)]
pub struct Storage2fSpec<T: Real = f64> {
    pub decision_times: Vec<f64>,
    pub max_capacity: f64,
    pub initial_inventory: f64,
    pub max_injection: f64,
    pub max_withdrawal: f64,
    /// Optional pressure ratchet table sorted by strictly increasing `inventory`.
    pub ratchets: Option<Vec<StorageRatchetPoint>>,
    pub injection_loss: T,
    pub withdrawal_loss: T,
    pub injection_fee: T,
    pub withdrawal_fee: T,
    pub discount_rate: T,
    pub terminal_rule: TerminalInventoryRule<T>,
}

impl<T: Real> Storage2fSpec<T> {
    pub fn map_real<U: Real>(&self, f: impl Fn(T) -> U) -> Storage2fSpec<U> {
        Storage2fSpec {
            decision_times: self.decision_times.clone(),
            max_capacity: self.max_capacity,
            initial_inventory: self.initial_inventory,
            max_injection: self.max_injection,
            max_withdrawal: self.max_withdrawal,
            ratchets: self.ratchets.clone(),
            injection_loss: f(self.injection_loss),
            withdrawal_loss: f(self.withdrawal_loss),
            injection_fee: f(self.injection_fee),
            withdrawal_fee: f(self.withdrawal_fee),
            discount_rate: f(self.discount_rate),
            terminal_rule: self.terminal_rule.map_real(&f),
        }
    }

    pub fn validate(&self) -> Res<()> {
        validate_decision_times(&self.decision_times)?;
        if ![
            self.max_capacity,
            self.initial_inventory,
            self.max_injection,
            self.max_withdrawal,
        ]
        .iter()
        .all(|x| x.is_finite())
            || self.max_capacity <= 0.0
            || self.max_injection < 0.0
            || self.max_withdrawal < 0.0
        {
            return Err(StorageSwing2fError::InvalidInput(
                "require finite max_capacity > 0 and non-negative rate bounds",
            ));
        }
        if self.initial_inventory < 0.0 || self.initial_inventory > self.max_capacity {
            return Err(StorageSwing2fError::InfeasibleConstraint(
                "initial_inventory must lie within [0, max_capacity]",
            ));
        }
        let scalars = [
            self.injection_loss,
            self.withdrawal_loss,
            self.injection_fee,
            self.withdrawal_fee,
            self.discount_rate,
        ];
        if !scalars.iter().all(Real::all_lanes_finite)
            || self.injection_loss.val() < 0.0
            || !(0.0..1.0).contains(&self.withdrawal_loss.val())
            || self.injection_fee.val() < 0.0
            || self.withdrawal_fee.val() < 0.0
        {
            return Err(StorageSwing2fError::InvalidInput(
                "invalid finite storage friction parameters or discount_rate",
            ));
        }
        if let Some(ref ratchets) = self.ratchets
            && (ratchets.len() < 2
                || ratchets.iter().any(|r| {
                    !r.inventory.is_finite()
                        || !r.max_injection.is_finite()
                        || !r.max_withdrawal.is_finite()
                        || r.inventory < 0.0
                        || r.max_injection < 0.0
                        || r.max_withdrawal < 0.0
                })
                || ratchets
                    .windows(2)
                    .any(|w| w[1].inventory <= w[0].inventory))
        {
            return Err(StorageSwing2fError::InvalidRatchet(
                "ratchets require >= 2 finite non-negative points with strictly increasing inventory",
            ));
        }
        if let TerminalInventoryRule::TargetPenalty {
            target_inventory,
            shortfall_penalty_per_unit,
            shortfall_spot_multiplier,
            excess_penalty_per_unit,
            excess_spot_multiplier,
        } = self.terminal_rule
        {
            if !target_inventory.is_finite()
                || !(0.0..=self.max_capacity).contains(&target_inventory)
            {
                return Err(StorageSwing2fError::InfeasibleConstraint(
                    "terminal target_inventory must lie within [0, max_capacity]",
                ));
            }
            let p = [
                shortfall_penalty_per_unit,
                shortfall_spot_multiplier,
                excess_penalty_per_unit,
                excess_spot_multiplier,
            ];
            if !p.iter().all(Real::all_lanes_finite) || p.iter().any(|x| x.val() < 0.0) {
                return Err(StorageSwing2fError::InvalidInput(
                    "terminal penalties and spot multipliers must be finite and non-negative",
                ));
            }
        }
        Ok(())
    }

    #[inline]
    pub fn rates_at_inventory(&self, inv: f64) -> (f64, f64) {
        let Some(ref ratchets) = self.ratchets else {
            return (self.max_injection, self.max_withdrawal);
        };
        if inv <= ratchets[0].inventory {
            return (ratchets[0].max_injection, ratchets[0].max_withdrawal);
        }
        let last = ratchets.len() - 1;
        if inv >= ratchets[last].inventory {
            return (ratchets[last].max_injection, ratchets[last].max_withdrawal);
        }
        let idx = ratchets
            .partition_point(|r| r.inventory <= inv)
            .saturating_sub(1)
            .min(last - 1);
        let (r0, r1) = (ratchets[idx], ratchets[idx + 1]);
        let w = (inv - r0.inventory) / (r1.inventory - r0.inventory);
        (
            r0.max_injection + w * (r1.max_injection - r0.max_injection),
            r0.max_withdrawal + w * (r1.max_withdrawal - r0.max_withdrawal),
        )
    }
}

/// Strike convention for a multi-exercise commodity swing / take-or-pay contract.
#[derive(Clone, Debug, PartialEq)]
pub enum SwingStrike<T: Real = f64> {
    Fixed(T),
    Schedule(Vec<T>),
    /// Dynamically forward-indexed strike $\text{multiplier} \cdot F(t_m, t_m + \text{tenor\_offset}) + \text{spread}$.
    IndexedForward {
        tenor_offset: f64,
        multiplier: T,
        spread: T,
    },
}

impl<T: Real> SwingStrike<T> {
    pub fn map_real<U: Real>(&self, f: impl Fn(T) -> U) -> SwingStrike<U> {
        match self {
            Self::Fixed(k) => SwingStrike::Fixed(f(*k)),
            Self::Schedule(ks) => SwingStrike::Schedule(ks.iter().copied().map(f).collect()),
            Self::IndexedForward {
                tenor_offset,
                multiplier,
                spread,
            } => SwingStrike::IndexedForward {
                tenor_offset: *tenor_offset,
                multiplier: f(*multiplier),
                spread: f(*spread),
            },
        }
    }
}

/// Treatment of unmet global minimum take-or-pay volume $V_{\min}$.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub enum TakeOrPayPenalty<T: Real = f64> {
    /// Hard minimum cumulative volume constraint $V_{\mathrm{end}} \ge V_{\min}$.
    #[default]
    HardConstraint,
    /// Soft make-up penalty $-(\text{fixed\_penalty} + \text{spot\_multiplier}\cdot S_T)\max(V_{\min} - V_{\mathrm{end}}, 0)$.
    LinearShortfall {
        fixed_penalty: T,
        spot_multiplier: T,
    },
}

impl<T: Real> TakeOrPayPenalty<T> {
    pub fn map_real<U: Real>(&self, f: impl Fn(T) -> U) -> TakeOrPayPenalty<U> {
        match *self {
            Self::HardConstraint => TakeOrPayPenalty::HardConstraint,
            Self::LinearShortfall {
                fixed_penalty,
                spot_multiplier,
            } => TakeOrPayPenalty::LinearShortfall {
                fixed_penalty: f(fixed_penalty),
                spot_multiplier: f(spot_multiplier),
            },
        }
    }
}

/// Multi-exercise swing / take-or-pay contract specification for the 2F Schwartz–Smith engine.
#[derive(Clone, Debug, PartialEq)]
pub struct Swing2fSpec<T: Real = f64> {
    pub decision_times: Vec<f64>,
    pub q_min: f64,
    pub q_max: f64,
    pub v_min: f64,
    pub v_max: f64,
    pub strike: SwingStrike<T>,
    pub option_type: OptionType,
    pub discount_rate: T,
    pub take_or_pay_penalty: TakeOrPayPenalty<T>,
}

impl<T: Real> Swing2fSpec<T> {
    pub fn map_real<U: Real>(&self, f: impl Fn(T) -> U) -> Swing2fSpec<U> {
        Swing2fSpec {
            decision_times: self.decision_times.clone(),
            q_min: self.q_min,
            q_max: self.q_max,
            v_min: self.v_min,
            v_max: self.v_max,
            strike: self.strike.map_real(&f),
            option_type: self.option_type,
            discount_rate: f(self.discount_rate),
            take_or_pay_penalty: self.take_or_pay_penalty.map_real(&f),
        }
    }

    pub fn validate(&self) -> Res<()> {
        validate_decision_times(&self.decision_times)?;
        if ![self.q_min, self.q_max, self.v_min, self.v_max]
            .iter()
            .all(|x| x.is_finite())
            || self.q_min < 0.0
            || self.q_max < self.q_min
            || self.v_min < 0.0
            || self.v_max < self.v_min
        {
            return Err(StorageSwing2fError::InvalidInput(
                "require finite 0 <= q_min <= q_max and 0 <= v_min <= v_max",
            ));
        }
        let m = self.decision_times.len() as f64;
        // Compare each bound with its own achievable volume. A loose cap
        // must not make an impossible minimum appear attainable.
        let exceeds = |required: f64, available: f64| {
            !required.is_finite() || required - available > GRID_TOL * required
        };
        if exceeds(m * self.q_min, self.v_max) {
            return Err(StorageSwing2fError::InfeasibleConstraint(
                "M * q_min exceeds global cap v_max",
            ));
        }
        if matches!(self.take_or_pay_penalty, TakeOrPayPenalty::HardConstraint)
            && exceeds(self.v_min, m * self.q_max)
        {
            return Err(StorageSwing2fError::InfeasibleConstraint(
                "hard v_min exceeds M * q_max",
            ));
        }
        if !self.discount_rate.all_lanes_finite() {
            return Err(StorageSwing2fError::InvalidInput(
                "discount_rate must be finite",
            ));
        }
        match &self.strike {
            SwingStrike::Fixed(k) if !k.all_lanes_finite() => {
                return Err(StorageSwing2fError::InvalidInput(
                    "fixed strike must be finite",
                ));
            }
            SwingStrike::Schedule(ks)
                if ks.len() != self.decision_times.len()
                    || !ks.iter().all(Real::all_lanes_finite) =>
            {
                return Err(StorageSwing2fError::InvalidInput("invalid strike schedule"));
            }
            SwingStrike::IndexedForward {
                tenor_offset,
                multiplier,
                spread,
            } if !tenor_offset.is_finite()
                || *tenor_offset < 0.0
                || !multiplier.all_lanes_finite()
                || !spread.all_lanes_finite() =>
            {
                return Err(StorageSwing2fError::InvalidInput(
                    "invalid indexed forward strike",
                ));
            }
            _ => {}
        }
        if let TakeOrPayPenalty::LinearShortfall {
            fixed_penalty,
            spot_multiplier,
        } = self.take_or_pay_penalty
            && (!fixed_penalty.all_lanes_finite()
                || !spot_multiplier.all_lanes_finite()
                || fixed_penalty.val() < 0.0
                || spot_multiplier.val() < 0.0)
        {
            return Err(StorageSwing2fError::InvalidInput(
                "invalid shortfall penalty parameters",
            ));
        }
        Ok(())
    }
}

/// Configuration for the 2D $(\chi, \xi) \times I$ Hundsdorfer–Verwer ADI PDE solver.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pde2fConfig {
    pub n_chi: usize,
    pub n_xi: usize,
    pub steps_per_interval: usize,
    pub theta: f64,
    pub rannacher_steps: usize,
    pub std_devs: f64,
    pub grid_clustering: f64,
    pub inventory_grid_points: usize,
    pub inventory_interpolation: InventoryInterpolation,
    pub volume_substeps_per_step: usize,
}

impl Default for Pde2fConfig {
    fn default() -> Self {
        Self {
            n_chi: 31,
            n_xi: 31,
            steps_per_interval: 4,
            theta: 0.5 + 3.0_f64.sqrt() / 6.0,
            rannacher_steps: 2,
            std_devs: 6.0,
            grid_clustering: 1.2,
            inventory_grid_points: 41,
            inventory_interpolation: InventoryInterpolation::Linear,
            volume_substeps_per_step: 1,
        }
    }
}

impl Pde2fConfig {
    pub fn validate(&self) -> Res<()> {
        const MAX_AXIS: usize = 1025;
        const MAX_STEPS_PER_INTERVAL: usize = 1024;
        const MAX_GRID_PTS: usize = 262_144;
        if !(5..=MAX_AXIS).contains(&self.n_chi)
            || !(5..=MAX_AXIS).contains(&self.n_xi)
            || !(1..=MAX_STEPS_PER_INTERVAL).contains(&self.steps_per_interval)
        {
            return Err(StorageSwing2fError::InvalidGrid(
                "require n_chi, n_xi in [5, 1025] and steps_per_interval in [1, 1024]",
            ));
        }
        if !self.theta.is_finite() || !(0.5..=1.0).contains(&self.theta) {
            return Err(StorageSwing2fError::InvalidGrid(
                "HV-ADI theta must lie in [0.5, 1.0]",
            ));
        }
        if self.rannacher_steps > 16
            || !self.std_devs.is_finite()
            || !(3.0..=12.0).contains(&self.std_devs)
            || !self.grid_clustering.is_finite()
            || !(0.0..=5.0).contains(&self.grid_clustering)
            || !(2..=MAX_STATE_SLICES).contains(&self.inventory_grid_points)
            || !(1..=64).contains(&self.volume_substeps_per_step)
        {
            return Err(StorageSwing2fError::InvalidGrid(
                "invalid PDE grid configuration",
            ));
        }
        let n_pts = self
            .n_chi
            .checked_mul(self.n_xi)
            .filter(|&p| p <= MAX_GRID_PTS)
            .ok_or(StorageSwing2fError::InvalidGrid(
                "PDE 2D grid exceeds 262,144 nodes",
            ))?;
        if n_pts
            .checked_mul(self.inventory_grid_points)
            .is_none_or(|c| c > MAX_STATE_CELLS)
        {
            return Err(StorageSwing2fError::InvalidGrid(
                "PDE state-grid cells exceed 8,388,608 cap",
            ));
        }
        Ok(())
    }
}

/// Configuration for the Two-Pass Out-of-Sample LSMC + Rogers Martingale Dual engine.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lsmc2fConfig {
    pub n_train_paths: usize,
    pub n_eval_paths: usize,
    pub n_dual_paths: usize,
    pub n_inner_dual: usize,
    pub seed: u64,
    pub inventory_grid_points: usize,
    pub inventory_interpolation: InventoryInterpolation,
    pub volume_substeps_per_step: usize,
}

impl Default for Lsmc2fConfig {
    fn default() -> Self {
        Self {
            n_train_paths: 2048,
            n_eval_paths: 4096,
            n_dual_paths: 256,
            n_inner_dual: 64,
            seed: 42,
            inventory_grid_points: 25,
            inventory_interpolation: InventoryInterpolation::Linear,
            volume_substeps_per_step: 1,
        }
    }
}

impl Lsmc2fConfig {
    pub fn validate(&self) -> Res<()> {
        const MAX_PATHS: usize = 500_000;
        const MAX_DUAL_PATHS: usize = 50_000;
        const MAX_INNER_DUAL: usize = 10_000;
        const MAX_DUAL_SAMPLES: usize = 10_000_000;
        if !(16..=MAX_PATHS).contains(&self.n_train_paths)
            || !(2..=MAX_PATHS).contains(&self.n_eval_paths)
            || !(2..=MAX_DUAL_PATHS).contains(&self.n_dual_paths)
            || !(2..=MAX_INNER_DUAL).contains(&self.n_inner_dual)
            || !(2..=MAX_STATE_SLICES).contains(&self.inventory_grid_points)
            || !(1..=64).contains(&self.volume_substeps_per_step)
        {
            return Err(StorageSwing2fError::InvalidGrid(
                "invalid LSMC configuration",
            ));
        }
        if self
            .n_dual_paths
            .checked_mul(self.n_inner_dual)
            .is_none_or(|s| s > MAX_DUAL_SAMPLES)
        {
            return Err(StorageSwing2fError::InvalidGrid(
                "LSMC nested dual samples exceed 10,000,000 cap",
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Storage2fPdeReport<T: Real = f64> {
    pub total_value: T,
    pub intrinsic_value: T,
    pub extrinsic_value: T,
    /// Uniform reporting nodes. The solver also retains the opening
    /// inventory and exercise thresholds between these nodes.
    pub inventory_grid: Vec<f64>,
    pub initial_value_profile: Vec<T>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Swing2fPdeReport<T: Real = f64> {
    pub total_value: T,
    pub intrinsic_value: T,
    pub extrinsic_value: T,
    pub volume_grid: Vec<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Storage2fLsmcReport<T: Real = f64> {
    pub primal_lower: T,
    pub primal_std_error: T,
    pub dual_upper: T,
    pub dual_std_error: T,
    pub duality_gap: T,
    pub intrinsic_value: T,
    pub extrinsic_value: T,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Swing2fLsmcReport<T: Real = f64> {
    pub primal_lower: T,
    pub primal_std_error: T,
    pub dual_upper: T,
    pub dual_std_error: T,
    pub duality_gap: T,
    pub intrinsic_value: T,
    pub extrinsic_value: T,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CalibratedQuoteSensitivityReport {
    pub value: f64,
    pub model_param_grad: [f64; 6],
    pub quote_deltas: Vec<f64>,
    pub futures_quote_deltas: Vec<f64>,
    pub variance_quote_deltas: Vec<f64>,
}

// ============================================================================
// 3. Shared Interpolation, Bellman DP & Deterministic Intrinsic Pricers
// ============================================================================

fn validate_decision_times(times: &[f64]) -> Res<()> {
    if times.is_empty()
        || times.iter().any(|t| !t.is_finite() || *t < 0.0)
        || times.windows(2).any(|w| w[1] <= w[0])
    {
        return Err(StorageSwing2fError::InvalidInput(
            "decision_times must be non-empty, finite, non-negative, and strictly increasing",
        ));
    }
    Ok(())
}

fn validate_curve_at_times<T: Real>(
    curve: &CommodityFuturesCurve<T>,
    times: &[f64],
) -> Res<Vec<T>> {
    let mut fwds = Vec::with_capacity(times.len());
    for &t in times {
        let f = curve.futures_price(T::from_f64(t));
        if !f.all_lanes_finite() || f.val() <= 0.0 {
            return Err(StorageSwing2fError::InvalidInput(
                "futures curve returned non-positive or non-finite forward",
            ));
        }
        fwds.push(f);
    }
    Ok(fwds)
}

fn storage_grid<T: Real>(spec: &Storage2fSpec<T>, points: usize, limit: usize) -> Res<Vec<f64>> {
    let mut anchors = Vec::new();
    if let TerminalInventoryRule::TargetPenalty {
        target_inventory, ..
    } = spec.terminal_rule
    {
        anchors.push(target_inventory);
    }
    let limit = limit.min(MAX_STATE_SLICES);
    if spec.ratchets.is_none() {
        let rates = std::iter::repeat_n(
            (spec.max_injection, spec.max_withdrawal),
            spec.decision_times.len(),
        );
        let budget = limit
            .saturating_sub(points + anchors.len() + 1)
            .min(4 * points);
        include_rate_knots(&mut anchors, spec.max_capacity, rates, budget);
    }
    anchors.push(spec.initial_inventory);
    inventory_grid(spec.max_capacity, points, &anchors, limit).ok_or(
        StorageSwing2fError::InvalidGrid("storage inventory resolution is not representable"),
    )
}

// Opening inventory is explicitly inserted into both physical grids.
fn opening_value<T: Real>(grid: &[f64], values: &[T], opening: f64) -> T {
    values[grid.partition_point(|&x| x < opening)]
}

struct SwingVolumeLattice {
    grid: Vec<f64>,
    q_min: f64,
    dq: f64,
    u_max: f64,
    u_min: f64,
    exact_unit_lattice: bool,
}

impl SwingVolumeLattice {
    fn build<T: Real>(spec: &Swing2fSpec<T>, substeps: usize) -> Res<Self> {
        let m = spec.decision_times.len() as f64;
        let dq = (spec.q_max - spec.q_min).max(0.0);
        let u_max = (m * dq).min((spec.v_max - m * spec.q_min).max(0.0));
        let u_min = (spec.v_min - m * spec.q_min).max(0.0);
        if dq == 0.0 || u_max == 0.0 {
            return Ok(Self {
                grid: vec![0.0],
                q_min: spec.q_min,
                dq,
                u_max: 0.0,
                u_min,
                exact_unit_lattice: true,
            });
        }
        let ratio_max = u_max / dq;
        let tol_max = GRID_TOL * ratio_max.max(1.0);
        let max_is_int = (ratio_max - ratio_max.round()).abs() <= tol_max;
        let ratio_min = u_min / dq;
        let min_is_int = (ratio_min - ratio_min.round()).abs() <= GRID_TOL * ratio_min;
        let step = dq / (substeps as f64);
        let n_intervals = (ratio_max * substeps as f64).ceil().max(1.) as usize;
        if step == 0.0 || n_intervals >= MAX_STATE_SLICES {
            return Err(StorageSwing2fError::InvalidGrid(
                "swing volume lattice exceeds 4096 slices",
            ));
        }
        let m_usize = spec.decision_times.len();
        let dedup_tol = GRID_TOL * u_max;
        let mut raw = Vec::with_capacity(n_intervals + 2 + 2 * (m_usize + 1));
        for k in 0..n_intervals {
            let v = (k as f64) * step;
            if v < u_max - dedup_tol {
                raw.push(v);
            }
        }
        raw.push(u_max);
        // Include exact backward-reachable bang-bang kink & HardConstraint feasibility
        // vertices {u_max - r * dq} and {u_min - r * dq} so fractional global bounds
        // preserve exact continuous-volume bang-bang optimality and a valid Rogers dual.
        for r in 0..=m_usize {
            let rdq = (r as f64) * dq;
            if u_max > rdq {
                raw.push((u_max - rdq).clamp(0.0, u_max));
            }
            if u_min > rdq {
                raw.push((u_min - rdq).clamp(0.0, u_max));
            }
        }
        raw.sort_by(f64::total_cmp);
        let mut grid: Vec<f64> = Vec::with_capacity(raw.len());
        for v in raw {
            // A small positive minimum near zero is still a mandatory take.
            if let Some(&last) = grid.last()
                && (v - last).abs() <= GRID_TOL * v
            {
                continue;
            }
            grid.push(v);
        }
        if let Some(first) = grid.first_mut() {
            *first = 0.0;
        }
        if let Some(last) = grid.last_mut() {
            *last = u_max;
        }
        if grid.len() > MAX_STATE_SLICES {
            return Err(StorageSwing2fError::InvalidGrid(
                "swing volume lattice exceeds 4096 slices",
            ));
        }
        let expected_unit_len = (ratio_max.round() as usize).saturating_add(1);
        Ok(Self {
            exact_unit_lattice: substeps == 1
                && max_is_int
                && min_is_int
                && grid.len() == expected_unit_len,
            grid,
            q_min: spec.q_min,
            dq,
            u_max,
            u_min,
        })
    }
}

/// Generic `<T: Real>` shape-preserving monotone-concave cubic Hermite (PCHIP) interpolator.
///
/// Uses Fritsch–Carlson weighted harmonic tangents on smooth regions and projects any
/// kink-adjacent segment onto the exact concavity/convexity-preserving Hermite cone
/// (`2 m_L + m_R >= 3 delta` and `m_L + 2 m_R <= 3 delta` for concave segments) so sharp
/// storage target-penalty or ratchet corners never produce artificial overshoot bulges.
struct MonotoneCubic1D<'a, T: Real> {
    xs: &'a [f64],
    ys: &'a [T],
    m_left: Vec<T>,
    m_right: Vec<T>,
}

impl<'a, T: Real> MonotoneCubic1D<'a, T> {
    fn new(xs: &'a [f64], ys: &'a [T]) -> Self {
        let n = xs.len();
        if n <= 1 {
            return Self {
                xs,
                ys,
                m_left: Vec::new(),
                m_right: Vec::new(),
            };
        }
        let h: Vec<f64> = (0..(n - 1)).map(|k| xs[k + 1] - xs[k]).collect();
        let delta: Vec<T> = (0..(n - 1))
            .map(|k| (ys[k + 1] - ys[k]) / T::from_f64(h[k]))
            .collect();
        if n == 2 {
            return Self {
                xs,
                ys,
                m_left: vec![delta[0]],
                m_right: vec![delta[0]],
            };
        }
        let mut d = vec![T::zero(); n];
        for k in 1..(n - 1) {
            let (d0, d1) = (delta[k - 1], delta[k]);
            if d0.val() * d1.val() > 0.0 {
                let w1 = T::from_f64(2.0 * h[k] + h[k - 1]);
                let w2 = T::from_f64(h[k] + 2.0 * h[k - 1]);
                d[k] = (w1 + w2) * d0 * d1 / (w1 * d1 + w2 * d0);
            }
        }
        let clamp_end = |h_adj: f64, h_far: f64, d_adj: T, d_far: T| -> T {
            let mut m = (T::from_f64(2.0 * h_adj + h_far) * d_adj - T::from_f64(h_adj) * d_far)
                / T::from_f64(h_adj + h_far);
            if m.val() * d_adj.val() <= 0.0 {
                m = T::zero();
            } else if d_adj.val() * d_far.val() <= 0.0 && m.val().abs() > 3.0 * d_adj.val().abs() {
                m = d_adj * T::from_f64(3.0);
            }
            m
        };
        d[0] = clamp_end(h[0], h[1], delta[0], delta[1]);
        d[n - 1] = clamp_end(h[n - 2], h[n - 3], delta[n - 2], delta[n - 3]);

        // Shape-preserving per-segment projection eliminating kink overshoot humps:
        // on concave segments (m_L >= delta >= m_R), enforce V''(0) <= 0 and V''(1) <= 0;
        // on convex segments (m_L <= delta <= m_R), enforce V''(0) >= 0 and V''(1) >= 0.
        let mut m_left = Vec::with_capacity(n - 1);
        let mut m_right = Vec::with_capacity(n - 1);
        let two = T::from_f64(2.0);
        let three = T::from_f64(3.0);
        for k in 0..(n - 1) {
            let del = delta[k];
            let (mut ml, mut mr) = (d[k], d[k + 1]);
            let (dv, mlv, mrv) = (del.val(), ml.val(), mr.val());
            if mlv >= dv && dv >= mrv {
                if mlv + 2.0 * mrv > 3.0 * dv {
                    ml = three * del - two * mr;
                }
                if 2.0 * ml.val() + mrv < 3.0 * dv {
                    mr = three * del - two * ml;
                }
            } else if mlv <= dv && dv <= mrv {
                if 2.0 * mlv + mrv > 3.0 * dv {
                    mr = three * del - two * ml;
                }
                if mlv + 2.0 * mr.val() < 3.0 * dv {
                    ml = three * del - two * mr;
                }
            } else {
                ml = del;
                mr = del;
            }
            m_left.push(ml);
            m_right.push(mr);
        }
        Self {
            xs,
            ys,
            m_left,
            m_right,
        }
    }

    #[inline]
    fn eval_seg(&self, k: usize, s: T) -> T {
        let hk = T::from_f64(self.xs[k + 1] - self.xs[k]);
        let u = T::one() - s;
        let (s2, u2) = (s * s, u * u);
        (T::one() + s * T::from_f64(2.0)) * u2 * self.ys[k]
            + s * u2 * hk * self.m_left[k]
            + s2 * (T::from_f64(3.0) - s * T::from_f64(2.0)) * self.ys[k + 1]
            + s2 * (s - T::one()) * hk * self.m_right[k]
    }

    #[inline]
    fn eval(&self, x: f64) -> T {
        let n = self.xs.len();
        if n == 1 || x <= self.xs[0] {
            return self.ys[0];
        }
        if x >= self.xs[n - 1] {
            return self.ys[n - 1];
        }
        let k = self
            .xs
            .partition_point(|&v| v <= x)
            .saturating_sub(1)
            .min(n - 2);
        let s = T::from_f64((x - self.xs[k]) / (self.xs[k + 1] - self.xs[k]));
        self.eval_seg(k, s)
    }

    /// Exact quadratic interior local-maximum check on segment `k` for `(s_lo, s_hi)` with linear cash slope.
    fn interior_max_on_segment(
        &self,
        k: usize,
        s_lo: f64,
        s_hi: f64,
        inv: f64,
        slope: T,
    ) -> Option<(T, f64)> {
        if s_hi <= s_lo + 1e-12 {
            return None;
        }
        let hk = T::from_f64(self.xs[k + 1] - self.xs[k]);
        let (y0, y1, m0, m1) = (self.ys[k], self.ys[k + 1], self.m_left[k], self.m_right[k]);
        let a = (y0 - y1) * T::from_f64(6.0) + hk * (m0 + m1) * T::from_f64(3.0);
        let b = (y1 - y0) * T::from_f64(6.0) - hk * (m0 * T::from_f64(2.0) + m1) * T::from_f64(2.0);
        let c = hk * (m0 + slope);
        let scale = a.val().abs().max(b.val().abs()).max(c.val().abs());
        if scale == 0.0 {
            return None;
        }
        let (a, b, c) = (a / scale, b / scale, c / scale);
        let disc = b * b - a * c * 4.0;
        if disc.val() <= 0.0 {
            return None;
        }
        // Only the root with negative curvature is a maximum. Rationalize
        // it for b < 0, including the linear limit a = 0.
        let s_star = if b.val() < 0.0 {
            c * 2.0 / (disc.sqrt() - b)
        } else if a.val() != 0.0 {
            (-b - disc.sqrt()) / (a * 2.0)
        } else {
            return None;
        };
        if !(s_lo < s_star.val() && s_star.val() < s_hi) {
            return None;
        }
        let target_t = T::from_f64(self.xs[k]) + hk * s_star;
        Some((
            self.eval_seg(k, s_star) + slope * (target_t - T::from_f64(inv)),
            target_t.val(),
        ))
    }
}

#[inline]
fn eval_inventory_interp<T: Real>(
    inv_grid: &[f64],
    values: &[T],
    x: f64,
    interp: InventoryInterpolation,
) -> T {
    match interp {
        InventoryInterpolation::Linear => interp_linear(inv_grid, values, x),
        InventoryInterpolation::MonotoneCubic => MonotoneCubic1D::new(inv_grid, values).eval(x),
    }
}

#[inline]
fn storage_unit_prices<T: Real>(spec: &Storage2fSpec<T>, spot: T) -> (T, T) {
    (
        (T::one() + spec.injection_loss) * spot + spec.injection_fee,
        (T::one() - spec.withdrawal_loss) * spot - spec.withdrawal_fee,
    )
}

#[inline]
fn storage_terminal_value<T: Real>(spec: &Storage2fSpec<T>, spot: T, inv: f64) -> T {
    match spec.terminal_rule {
        TerminalInventoryRule::ZeroSalvage => T::zero(),
        TerminalInventoryRule::LiquidateAtSpot => {
            (storage_unit_prices(spec, spot).1 * T::from_f64(inv)).max_val(T::zero())
        }
        TerminalInventoryRule::TargetPenalty {
            target_inventory,
            shortfall_penalty_per_unit,
            shortfall_spot_multiplier,
            excess_penalty_per_unit,
            excess_spot_multiplier,
        } => {
            if inv < target_inventory {
                -(shortfall_penalty_per_unit + shortfall_spot_multiplier * spot)
                    * T::from_f64(target_inventory - inv)
            } else if inv > target_inventory {
                -(excess_penalty_per_unit + excess_spot_multiplier * spot)
                    * T::from_f64(inv - target_inventory)
            } else {
                T::zero()
            }
        }
    }
}

fn optimize_storage_single<T: Real>(
    spec: &Storage2fSpec<T>,
    inv_grid: &[f64],
    cont_values: &[T],
    cubic: Option<&MonotoneCubic1D<'_, T>>,
    inv: f64,
    spot: T,
) -> (T, f64) {
    let (buy, sell) = storage_unit_prices(spec, spot);
    let (q_in, q_out) = spec.rates_at_inventory(inv);
    let lo = (inv - q_out).max(0.0);
    let hi = (inv + q_in).min(spec.max_capacity);
    let eval_c =
        |x: f64| cubic.map_or_else(|| interp_linear(inv_grid, cont_values, x), |c| c.eval(x));

    let mut best_val = eval_c(inv);
    let mut best_target = inv;
    for target in [lo, hi] {
        if target != inv {
            let cand = storage_cashflow(buy, sell, target - inv) + eval_c(target);
            if cand.val() > best_val.val() {
                best_val = cand;
                best_target = target;
            }
        }
    }
    let start_k = inv_grid.partition_point(|&v| v <= lo);
    for (k, &vk) in inv_grid.iter().enumerate().skip(start_k) {
        if vk >= hi {
            break;
        }
        if vk != inv {
            let cand = storage_cashflow(buy, sell, vk - inv) + cont_values[k];
            if cand.val() > best_val.val() {
                best_val = cand;
                best_target = vk;
            }
        }
    }
    if let Some(c) = cubic {
        let k_start = inv_grid
            .partition_point(|&v| v <= lo)
            .saturating_sub(1)
            .min(inv_grid.len().saturating_sub(2));
        for k in k_start..(inv_grid.len() - 1) {
            let (x0, x1) = (inv_grid[k], inv_grid[k + 1]);
            if x0 >= hi {
                break;
            }
            let h = x1 - x0;
            for (seg_lo, seg_hi, slope) in [
                (lo.max(x0), inv.min(x1), -sell),
                (inv.max(x0), hi.min(x1), -buy),
            ] {
                if seg_hi > seg_lo
                    && let Some((cand, tgt)) = c.interior_max_on_segment(
                        k,
                        (seg_lo - x0) / h,
                        (seg_hi - x0) / h,
                        inv,
                        slope,
                    )
                    && cand.val() > best_val.val()
                {
                    best_val = cand;
                    best_target = tgt;
                }
            }
        }
    }
    (best_val, best_target)
}

fn optimize_storage_fiber_real<T: Real>(
    spec: &Storage2fSpec<T>,
    inv_grid: &[f64],
    cont_values: &[T],
    spot: T,
    interp: InventoryInterpolation,
    out_values: &mut [T],
) {
    let cubic = matches!(interp, InventoryInterpolation::MonotoneCubic)
        .then(|| MonotoneCubic1D::new(inv_grid, cont_values));
    for (g, &inv) in inv_grid.iter().enumerate() {
        out_values[g] =
            optimize_storage_single(spec, inv_grid, cont_values, cubic.as_ref(), inv, spot).0;
    }
}

#[inline]
fn swing_unit_payoff<T: Real>(option_type: OptionType, spot: T, strike: T) -> T {
    match option_type {
        OptionType::Call => spot - strike,
        OptionType::Put => strike - spot,
    }
}

#[inline]
fn swing_terminal_penalty<T: Real>(spec: &Swing2fSpec<T>, u_min: f64, u_end: f64, spot: T) -> T {
    match spec.take_or_pay_penalty {
        TakeOrPayPenalty::HardConstraint => T::zero(),
        TakeOrPayPenalty::LinearShortfall {
            fixed_penalty,
            spot_multiplier,
        } => {
            let short = (u_min - u_end).max(0.0);
            if short > 0.0 {
                -(fixed_penalty + spot_multiplier * spot) * T::from_f64(short)
            } else {
                T::zero()
            }
        }
    }
}

#[inline]
fn swing_strike_at<T: Real>(
    model: &SchwartzSmith2fParams<T>,
    curve: &CommodityFuturesCurve<T>,
    spec: &Swing2fSpec<T>,
    m: usize,
    chi: T,
    xi_centered: T,
    indexed_fwds: Option<&[T]>,
) -> T {
    match &spec.strike {
        SwingStrike::Fixed(k) => *k,
        SwingStrike::Schedule(ks) => ks[m],
        SwingStrike::IndexedForward {
            tenor_offset,
            multiplier,
            spread,
        } => {
            let t = T::from_f64(spec.decision_times[m]);
            let t_mat = T::from_f64(spec.decision_times[m] + *tenor_offset);
            let fwd0 = indexed_fwds.map_or_else(|| curve.futures_price(t_mat), |v| v[m]);
            let e_rem = (-model.kappa_chi * T::from_f64(*tenor_offset)).exp();
            let v_f = model.log_futures_variance_unchecked(t, t_mat);
            *multiplier * (fwd0 * (e_rem * chi + xi_centered - v_f * T::from_f64(0.5)).exp())
                + *spread
        }
    }
}

fn optimize_swing_single<T: Real>(
    spec: &Swing2fSpec<T>,
    lattice: &SwingVolumeLattice,
    cont_values: &[T],
    u: f64,
    remaining_after: usize,
    unit_payoff: T,
) -> (T, f64) {
    let hi_dq = lattice.dq.min((lattice.u_max - u).max(0.0));
    let lo_dq = match spec.take_or_pay_penalty {
        TakeOrPayPenalty::HardConstraint => {
            (lattice.u_min - u - (remaining_after as f64) * lattice.dq).clamp(0.0, hi_dq)
        }
        TakeOrPayPenalty::LinearShortfall { .. } => 0.0,
    };
    let (lo_u, hi_u) = (u + lo_dq, u + hi_dq);
    let eval_at = |target_u: f64| {
        unit_payoff * T::from_f64(lattice.q_min + (target_u - u))
            + interp_linear(&lattice.grid, cont_values, target_u)
    };
    let mut best_val = eval_at(lo_u);
    let mut best_u = lo_u;
    if hi_u > lo_u {
        let cand = eval_at(hi_u);
        if cand.val() > best_val.val() {
            best_val = cand;
            best_u = hi_u;
        }
        if !lattice.exact_unit_lattice {
            let start_k = lattice.grid.partition_point(|&v| v <= lo_u);
            for (k, &uk) in lattice.grid.iter().enumerate().skip(start_k) {
                if uk >= hi_u {
                    break;
                }
                let cand = unit_payoff * T::from_f64(lattice.q_min + (uk - u)) + cont_values[k];
                if cand.val() > best_val.val() {
                    best_val = cand;
                    best_u = uk;
                }
            }
        }
    }
    (best_val, best_u)
}

fn optimize_swing_fiber_real<T: Real>(
    spec: &Swing2fSpec<T>,
    lattice: &SwingVolumeLattice,
    cont_values: &[T],
    remaining_after: usize,
    unit_payoff: T,
    out_values: &mut [T],
) {
    if lattice.exact_unit_lattice {
        let n_u = lattice.grid.len();
        let u_min_units = if lattice.dq > 0.0 {
            (lattice.u_min / lattice.dq).round() as usize
        } else {
            0
        };
        let is_hard = matches!(spec.take_or_pay_penalty, TakeOrPayPenalty::HardConstraint);
        for k in 0..n_u {
            let take_min = unit_payoff * T::from_f64(lattice.q_min) + cont_values[k];
            out_values[k] = if k + 1 < n_u {
                let take_max = unit_payoff * T::from_f64(spec.q_max) + cont_values[k + 1];
                if is_hard && k + remaining_after < u_min_units {
                    take_max
                } else {
                    take_min.max_val(take_max)
                }
            } else {
                take_min
            };
        }
        return;
    }
    for (k, &u) in lattice.grid.iter().enumerate() {
        out_values[k] =
            optimize_swing_single(spec, lattice, cont_values, u, remaining_after, unit_payoff).0;
    }
}

fn intrinsic_rollback<T: Real>(
    times: &[f64],
    rate: T,
    mut continuation: Vec<T>,
    mut decide: impl FnMut(usize, &[T], &mut [T]),
) -> Vec<T> {
    let mut current = vec![T::zero(); continuation.len()];
    for m in (0..times.len()).rev() {
        decide(m, &continuation, &mut current);
        let dt = times[m] - if m == 0 { 0.0 } else { times[m - 1] };
        let df = (-rate * T::from_f64(dt)).exp();
        for (next, &value) in continuation.iter_mut().zip(&current) {
            *next = value * df;
        }
    }
    continuation
}

fn eval_storage_intrinsic_profile<T: Real>(
    spec: &Storage2fSpec<T>,
    fwds: &[T],
    inv_grid: &[f64],
    interpolation: InventoryInterpolation,
) -> Vec<T> {
    if spec.ratchets.is_none()
        && !matches!(
            spec.terminal_rule,
            TerminalInventoryRule::TargetPenalty { .. }
        )
    {
        let cap = T::from_f64(spec.max_capacity);
        let rates = (
            T::from_f64(spec.max_injection.min(spec.max_capacity)),
            T::from_f64(spec.max_withdrawal.min(spec.max_capacity)),
        );
        let salvage = storage_terminal_value(spec, fwds[fwds.len() - 1], 1.);
        let mut profile = InventoryValue::new(cap, salvage);
        for m in (0..fwds.len()).rev() {
            let start = if m == 0 {
                0.
            } else {
                spec.decision_times[m - 1]
            };
            let dt = spec.decision_times[m] - start;
            profile.exercise(cap, rates, storage_unit_prices(spec, fwds[m]), true);
            profile.discount((-spec.discount_rate * dt).exp());
        }
        return inv_grid
            .iter()
            .map(|&x| profile.value(T::from_f64(x)))
            .collect();
    }
    let terminal = inv_grid
        .iter()
        .map(|&inv| storage_terminal_value(spec, fwds[fwds.len() - 1], inv))
        .collect();
    intrinsic_rollback(
        &spec.decision_times,
        spec.discount_rate,
        terminal,
        |m, cont, curr| {
            let interp = if m + 1 == fwds.len() {
                InventoryInterpolation::Linear
            } else {
                interpolation
            };
            optimize_storage_fiber_real(spec, inv_grid, cont, fwds[m], interp, curr);
        },
    )
}

/// Deterministic intrinsic gas storage DP on the selected inventory grid along $F_{\mathrm{mkt}}(0, t_m)$.
pub fn price_storage_2f_intrinsic<T: Real>(
    spec: &Storage2fSpec<T>,
    curve: &CommodityFuturesCurve<T>,
    inventory_grid_points: usize,
    interpolation: InventoryInterpolation,
) -> Res<T> {
    TapeScope::rollback_on_err(|| {
        spec.validate()?;
        if !(2..=MAX_STATE_SLICES).contains(&inventory_grid_points) {
            return Err(StorageSwing2fError::InvalidGrid(
                "inventory_grid_points must be in [2, 4096]",
            ));
        }
        let fwds = validate_curve_at_times(curve, &spec.decision_times)?;
        let inv_grid = storage_grid(spec, inventory_grid_points, MAX_STATE_SLICES)?;
        let profile = eval_storage_intrinsic_profile(spec, &fwds, &inv_grid, interpolation);
        ensure_finite(
            opening_value(&inv_grid, &profile, spec.initial_inventory),
            "non-finite intrinsic storage value",
        )
    })
}

fn validate_indexed_fwds<T: Real>(
    spec: &Swing2fSpec<T>,
    curve: &CommodityFuturesCurve<T>,
) -> Res<Option<Vec<T>>> {
    if let SwingStrike::IndexedForward { tenor_offset, .. } = spec.strike {
        let idx_times: Vec<f64> = spec
            .decision_times
            .iter()
            .map(|&t| t + tenor_offset)
            .collect();
        Ok(Some(validate_curve_at_times(curve, &idx_times)?))
    } else {
        Ok(None)
    }
}

fn eval_swing_intrinsic_inner<T: Real>(
    spec: &Swing2fSpec<T>,
    fwds: &[T],
    indexed_fwds: Option<&[T]>,
    lattice: &SwingVolumeLattice,
) -> T {
    let m_len = spec.decision_times.len();
    let terminal = lattice
        .grid
        .iter()
        .map(|&u| swing_terminal_penalty(spec, lattice.u_min, u, fwds[m_len - 1]))
        .collect();
    intrinsic_rollback(
        &spec.decision_times,
        spec.discount_rate,
        terminal,
        |m, cont, curr| {
            let strike = match &spec.strike {
                SwingStrike::Fixed(k) => *k,
                SwingStrike::Schedule(ks) => ks[m],
                SwingStrike::IndexedForward {
                    multiplier, spread, ..
                } => *multiplier * indexed_fwds.expect("validated indexed forwards")[m] + *spread,
            };
            let unit_pay = swing_unit_payoff(spec.option_type, fwds[m], strike);
            optimize_swing_fiber_real(spec, lattice, cont, m_len - 1 - m, unit_pay, curr);
        },
    )[0]
}

/// Computes exact deterministic intrinsic swing value along $F_{\mathrm{mkt}}(0, t_m)$.
pub fn price_swing_2f_intrinsic<T: Real>(
    spec: &Swing2fSpec<T>,
    curve: &CommodityFuturesCurve<T>,
    volume_substeps_per_step: usize,
) -> Res<T> {
    TapeScope::rollback_on_err(|| {
        spec.validate()?;
        if !(1..=64).contains(&volume_substeps_per_step) {
            return Err(StorageSwing2fError::InvalidGrid(
                "volume_substeps_per_step must be in [1, 64]",
            ));
        }
        let fwds = validate_curve_at_times(curve, &spec.decision_times)?;
        let indexed_fwds = validate_indexed_fwds(spec, curve)?;
        let lattice = SwingVolumeLattice::build(spec, volume_substeps_per_step)?;
        ensure_finite(
            eval_swing_intrinsic_inner(spec, &fwds, indexed_fwds.as_deref(), &lattice),
            "non-finite intrinsic swing value",
        )
    })
}

// ============================================================================
// 4. Generic <T: Real> 2D Hundsdorfer–Verwer ADI PDE Engine
// ============================================================================

fn build_dimensionless_grid(n: usize, half_width: f64, clustering: f64) -> Vec<f64> {
    if n == 1 {
        return vec![0.0];
    }
    let denom = (n - 1) as f64;
    let mut grid: Vec<f64> = if clustering <= 1e-12 {
        (0..n)
            .map(|i| half_width * (-1.0 + 2.0 * (i as f64) / denom))
            .collect()
    } else {
        let scale = half_width / clustering.sinh();
        (0..n)
            .map(|i| scale * (clustering * (-1.0 + 2.0 * (i as f64) / denom)).sinh())
            .collect()
    };
    if n % 2 == 1 {
        grid[n / 2] = 0.0;
    }
    grid
}

/// Smooth $C^\infty$ Il'in / Scharfetter–Gummel factor $\psi(z) = z \coth(z) \ge 1$.
#[inline]
fn z_coth_z<T: Real>(z: T) -> T {
    if z.val().abs() <= 0.25 {
        let z2 = z * z;
        let mut p = T::from_f64(2.0 / 93555.0);
        p = T::from_f64(-1.0 / 4725.0) + z2 * p;
        p = T::from_f64(2.0 / 945.0) + z2 * p;
        p = T::from_f64(-1.0 / 45.0) + z2 * p;
        p = T::from_f64(1.0 / 3.0) + z2 * p;
        T::one() + z2 * p
    } else {
        let abs_z = if z.val() >= 0.0 { z } else { -z };
        let neg2z = -abs_z * T::from_f64(2.0);
        abs_z * (T::one() + neg2z.exp()) / (-neg2z.exp_m1())
    }
}

struct FirstDerivStencil {
    low: Vec<f64>,
    diag: Vec<f64>,
    up: Vec<f64>,
}

impl FirstDerivStencil {
    fn from_grid(loc: &[f64]) -> Self {
        let n = loc.len();
        let (mut low, mut diag, mut up) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
        if n <= 1 {
            return Self { low, diag, up };
        }
        let hp0 = loc[1] - loc[0];
        diag[0] = -1.0 / hp0;
        up[0] = 1.0 / hp0;
        for k in 1..(n - 1) {
            let (hm, hp) = (loc[k] - loc[k - 1], loc[k + 1] - loc[k]);
            low[k] = -hp / (hm * (hm + hp));
            diag[k] = (hp - hm) / (hm * hp);
            up[k] = hm / (hp * (hm + hp));
        }
        let hmn = loc[n - 1] - loc[n - 2];
        low[n - 1] = -1.0 / hmn;
        diag[n - 1] = 1.0 / hmn;
        Self { low, diag, up }
    }
}

struct TridiagOp<T: Real> {
    n: usize,
    low: Vec<T>,
    diag: Vec<T>,
    up: Vec<T>,
}

impl<T: Real> TridiagOp<T> {
    fn build_chi_op(loc: &[f64], kappa: T, d_u: T) -> Self {
        let n = loc.len();
        let (mut low, mut diag, mut up) =
            (vec![T::zero(); n], vec![T::zero(); n], vec![T::zero(); n]);
        if n <= 1 {
            return Self { n, low, diag, up };
        }
        up[0] = (-kappa * T::from_f64(loc[0])) / T::from_f64(loc[1] - loc[0]);
        diag[0] = -up[0];
        for k in 1..(n - 1) {
            let (hm, hp) = (loc[k] - loc[k - 1], loc[k + 1] - loc[k]);
            let mu = -kappa * T::from_f64(loc[k]);
            let d_eff = d_u * z_coth_z(mu * T::from_f64(0.5 * hm.max(hp)) / d_u);
            low[k] = mu * T::from_f64(-hp / (hm * (hm + hp)))
                + d_eff * T::from_f64(2.0 / (hm * (hm + hp)));
            up[k] = mu * T::from_f64(hm / (hp * (hm + hp)))
                + d_eff * T::from_f64(2.0 / (hp * (hm + hp)));
            diag[k] = -(low[k] + up[k]);
        }
        low[n - 1] = (kappa * T::from_f64(loc[n - 1])) / T::from_f64(loc[n - 1] - loc[n - 2]);
        diag[n - 1] = -low[n - 1];
        Self { n, low, diag, up }
    }

    fn build_xi_op(loc: &[f64], d_v: T) -> Self {
        let n = loc.len();
        let (mut low, mut diag, mut up) =
            (vec![T::zero(); n], vec![T::zero(); n], vec![T::zero(); n]);
        for k in 1..n.saturating_sub(1) {
            let (hm, hp) = (loc[k] - loc[k - 1], loc[k + 1] - loc[k]);
            low[k] = d_v * T::from_f64(2.0 / (hm * (hm + hp)));
            up[k] = d_v * T::from_f64(2.0 / (hp * (hm + hp)));
            diag[k] = -(low[k] + up[k]);
        }
        Self { n, low, diag, up }
    }

    fn factor_implicit(&self, alpha: T) -> Res<ThomasLu<T>> {
        let n = self.n;
        let (mut mult, mut inv_d, mut upper) =
            (vec![T::zero(); n], vec![T::zero(); n], vec![T::zero(); n]);
        if n == 0 {
            return Ok(ThomasLu {
                n,
                mult,
                inv_d,
                upper,
            });
        }
        let b0 = T::one() - alpha * self.diag[0];
        if !b0.all_lanes_finite() || b0.val().abs() < 1e-30 {
            return Err(StorageSwing2fError::NumericalFailure(
                "singular Thomas pivot",
            ));
        }
        inv_d[0] = T::one() / b0;
        upper[0] = -alpha * self.up[0];
        for i in 1..n {
            let m_i = (-alpha * self.low[i]) * inv_d[i - 1];
            let d_i = (T::one() - alpha * self.diag[i]) - m_i * upper[i - 1];
            if !d_i.all_lanes_finite() || d_i.val().abs() < 1e-30 {
                return Err(StorageSwing2fError::NumericalFailure(
                    "singular Thomas pivot",
                ));
            }
            mult[i] = m_i;
            inv_d[i] = T::one() / d_i;
            upper[i] = -alpha * self.up[i];
        }
        Ok(ThomasLu {
            n,
            mult,
            inv_d,
            upper,
        })
    }
}

struct ThomasLu<T: Real> {
    n: usize,
    mult: Vec<T>,
    inv_d: Vec<T>,
    upper: Vec<T>,
}

impl<T: Real> ThomasLu<T> {
    #[inline]
    fn solve_contiguous(&self, rhs: &[T], out: &mut [T]) {
        if self.n == 0 {
            return;
        }
        out[0] = rhs[0];
        for i in 1..self.n {
            out[i] = rhs[i] - self.mult[i] * out[i - 1];
        }
        out[self.n - 1] *= self.inv_d[self.n - 1];
        for i in (0..(self.n - 1)).rev() {
            out[i] = (out[i] - self.upper[i] * out[i + 1]) * self.inv_d[i];
        }
    }

    #[inline]
    fn solve_strided(&self, rhs: &[T], out: &mut [T], offset: usize, stride: usize) {
        if self.n == 0 {
            return;
        }
        out[offset] = rhs[offset];
        for (i, &mult_i) in self.mult.iter().enumerate().take(self.n).skip(1) {
            let idx = offset + i * stride;
            out[idx] = rhs[idx] - mult_i * out[idx - stride];
        }
        let last = offset + (self.n - 1) * stride;
        out[last] *= self.inv_d[self.n - 1];
        for i in (0..(self.n - 1)).rev() {
            let idx = offset + i * stride;
            out[idx] = (out[idx] - self.upper[i] * out[idx + stride]) * self.inv_d[i];
        }
    }
}

struct Adi2fSolver<T: Real> {
    nu: usize,
    nv: usize,
    u_grid: Vec<f64>,
    v_grid: Vec<f64>,
    s_chi_bar: T,
    s_xi_bar: T,
    d_uv: T,
    du_stencil: FirstDerivStencil,
    dv_stencil: FirstDerivStencil,
    l1: TridiagOp<T>,
    l2: TridiagOp<T>,
    l0_u: Vec<T>,
    l1_u: Vec<T>,
    l2_u: Vec<T>,
    y0: Vec<T>,
    y1: Vec<T>,
    y2: Vec<T>,
    rhs: Vec<T>,
    tmp_dv: Vec<T>,
}

impl<T: Real> Adi2fSolver<T> {
    fn new(model: &SchwartzSmith2fParams<T>, horizon: f64, config: &Pde2fConfig) -> Res<Self> {
        let collapse_xi =
            model.sigma_xi.val() == 0.0 && !model.sigma_xi.has_nonzero_derivative_lanes();
        let nu = config.n_chi;
        let nv = if collapse_xi { 1 } else { config.n_xi };
        let u_grid = build_dimensionless_grid(nu, config.std_devs, config.grid_clustering);
        let t_hor = T::from_f64(horizon);
        let r_chi = decay_ratio(model.kappa_chi * T::from_f64(2.0 * horizon));
        let sqrt_r_chi = r_chi.max_val(T::from_f64(1e-30)).sqrt();
        let sqrt_t = t_hor.sqrt();
        let s_chi_bar = model.sigma_chi * sqrt_t * sqrt_r_chi;
        let s_xi_bar = model.sigma_xi * sqrt_t;
        // Pad the log-equilibrium v-grid by a quantized share-measure margin so the
        // shifted measure center +s_xi_bar keeps >= config.std_devs headroom while
        // preserving an identical primal mesh continuously across sigma_xi = 0+.
        let v_pad = if nv > 1 {
            ((s_xi_bar.val().max(0.0) + 0.25) * 0.5).ceil() * 2.0
        } else {
            0.0
        };
        let v_grid = build_dimensionless_grid(nv, config.std_devs + v_pad, config.grid_clustering);
        let d_u = T::from_f64(0.5) / (t_hor * r_chi);
        let d_v = T::from_f64(0.5) / t_hor;
        let d_uv = if nv <= 1 {
            T::zero()
        } else {
            model.rho / (t_hor * sqrt_r_chi)
        };
        ensure_all_finite(
            &[s_chi_bar, s_xi_bar, d_u, d_v, d_uv],
            "non-finite PDE coefficients",
        )?;
        let du_stencil = FirstDerivStencil::from_grid(&u_grid);
        let dv_stencil = FirstDerivStencil::from_grid(&v_grid);
        let l1 = TridiagOp::build_chi_op(&u_grid, model.kappa_chi, d_u);
        let l2 = TridiagOp::build_xi_op(&v_grid, d_v);
        let n_pts = nu * nv;
        Ok(Self {
            nu,
            nv,
            u_grid,
            v_grid,
            s_chi_bar,
            s_xi_bar,
            d_uv,
            du_stencil,
            dv_stencil,
            l1,
            l2,
            l0_u: vec![T::zero(); n_pts],
            l1_u: vec![T::zero(); n_pts],
            l2_u: vec![T::zero(); n_pts],
            y0: vec![T::zero(); n_pts],
            y1: vec![T::zero(); n_pts],
            y2: vec![T::zero(); n_pts],
            rhs: vec![T::zero(); n_pts],
            tmp_dv: vec![T::zero(); n_pts],
        })
    }

    #[inline]
    fn n_pts(&self) -> usize {
        self.nu * self.nv
    }

    fn apply_l1(nu: usize, nv: usize, l1: &TridiagOp<T>, u: &[T], out: &mut [T]) {
        if nu <= 1 {
            out.fill(T::zero());
            return;
        }
        for j in 0..nv {
            let r = j * nu;
            out[r] = l1.diag[0] * u[r] + l1.up[0] * u[r + 1];
            for i in 1..(nu - 1) {
                out[r + i] =
                    l1.low[i] * u[r + i - 1] + l1.diag[i] * u[r + i] + l1.up[i] * u[r + i + 1];
            }
            out[r + nu - 1] = l1.low[nu - 1] * u[r + nu - 2] + l1.diag[nu - 1] * u[r + nu - 1];
        }
    }

    fn apply_l2(nu: usize, nv: usize, l2: &TridiagOp<T>, u: &[T], out: &mut [T]) {
        if nv <= 2 {
            out.fill(T::zero());
            return;
        }
        out[..nu].fill(T::zero());
        out[(nv - 1) * nu..nv * nu].fill(T::zero());
        for j in 1..(nv - 1) {
            let (lo, dg, hi) = (l2.low[j], l2.diag[j], l2.up[j]);
            let (rm, r0, rp) = ((j - 1) * nu, j * nu, (j + 1) * nu);
            for i in 0..nu {
                out[r0 + i] = lo * u[rm + i] + dg * u[r0 + i] + hi * u[rp + i];
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_l0(
        nu: usize,
        nv: usize,
        d_uv: T,
        du: &FirstDerivStencil,
        dv: &FirstDerivStencil,
        u: &[T],
        tmp_dv: &mut [T],
        out: &mut [T],
    ) {
        if nv <= 2 || nu <= 2 || (d_uv.val() == 0.0 && !d_uv.has_nonzero_derivative_lanes()) {
            out.fill(T::zero());
            return;
        }
        for j in 1..(nv - 1) {
            let (lo, dg, hi) = (
                T::from_f64(dv.low[j]),
                T::from_f64(dv.diag[j]),
                T::from_f64(dv.up[j]),
            );
            let (rm, r0, rp) = ((j - 1) * nu, j * nu, (j + 1) * nu);
            for i in 0..nu {
                tmp_dv[r0 + i] = lo * u[rm + i] + dg * u[r0 + i] + hi * u[rp + i];
            }
        }
        out[..nu].fill(T::zero());
        out[(nv - 1) * nu..nv * nu].fill(T::zero());
        for j in 1..(nv - 1) {
            let r = j * nu;
            out[r] = T::zero();
            out[r + nu - 1] = T::zero();
            for i in 1..(nu - 1) {
                out[r + i] = d_uv
                    * (T::from_f64(du.low[i]) * tmp_dv[r + i - 1]
                        + T::from_f64(du.diag[i]) * tmp_dv[r + i]
                        + T::from_f64(du.up[i]) * tmp_dv[r + i + 1]);
            }
        }
    }

    fn solve_l1_all(nu: usize, nv: usize, lu1: &ThomasLu<T>, rhs: &[T], out: &mut [T]) {
        for j in 0..nv {
            let off = j * nu;
            lu1.solve_contiguous(&rhs[off..off + nu], &mut out[off..off + nu]);
        }
    }

    fn solve_l2_all(nu: usize, nv: usize, lu2: &ThomasLu<T>, rhs: &[T], out: &mut [T]) {
        if nv <= 1 {
            out.copy_from_slice(rhs);
            return;
        }
        for i in 0..nu {
            lu2.solve_strided(rhs, out, i, nu);
        }
    }

    /// Rolls back all $N_I$ slices over `interval_dt > 0` with Rannacher startup + HV-ADI
    /// sharing one pair of directional Thomas LU factors across all slices.
    fn rollback_interval(
        &mut self,
        slices: &mut [Vec<T>],
        interval_dt: f64,
        discount_rate: T,
        config: &Pde2fConfig,
    ) -> Res<()> {
        if interval_dt <= 0.0 || slices.is_empty() {
            return Ok(());
        }
        let dt_f = interval_dt / (config.steps_per_interval as f64);
        let dt = T::from_f64(dt_f);
        let (nu, nv, n_pts) = (self.nu, self.nv, self.n_pts());
        let mut remaining_hv = config.steps_per_interval;

        if config.rannacher_steps > 0 {
            let h = T::from_f64(dt_f / (config.rannacher_steps as f64));
            let (lu1, lu2) = (self.l1.factor_implicit(h)?, self.l2.factor_implicit(h)?);
            for _ in 0..config.rannacher_steps {
                for slice in slices.iter_mut() {
                    Self::apply_l0(
                        nu,
                        nv,
                        self.d_uv,
                        &self.du_stencil,
                        &self.dv_stencil,
                        slice,
                        &mut self.tmp_dv,
                        &mut self.l0_u,
                    );
                    Self::apply_l2(nu, nv, &self.l2, slice, &mut self.l2_u);
                    for idx in 0..n_pts {
                        self.rhs[idx] = slice[idx] + h * (self.l0_u[idx] + self.l2_u[idx]);
                    }
                    Self::solve_l1_all(nu, nv, &lu1, &self.rhs, &mut self.y1);
                    for idx in 0..n_pts {
                        self.rhs[idx] = self.y1[idx] - h * self.l2_u[idx];
                    }
                    Self::solve_l2_all(nu, nv, &lu2, &self.rhs, slice);
                }
            }
            remaining_hv -= 1;
        }

        if remaining_hv > 0 {
            let alpha = T::from_f64(config.theta) * dt;
            let mu_dt = T::from_f64(0.5) * dt;
            let (lu1, lu2) = (
                self.l1.factor_implicit(alpha)?,
                self.l2.factor_implicit(alpha)?,
            );
            for _ in 0..remaining_hv {
                for slice in slices.iter_mut() {
                    Self::apply_l0(
                        nu,
                        nv,
                        self.d_uv,
                        &self.du_stencil,
                        &self.dv_stencil,
                        slice,
                        &mut self.tmp_dv,
                        &mut self.l0_u,
                    );
                    Self::apply_l1(nu, nv, &self.l1, slice, &mut self.l1_u);
                    Self::apply_l2(nu, nv, &self.l2, slice, &mut self.l2_u);
                    for idx in 0..n_pts {
                        let l_tot = self.l0_u[idx] + self.l1_u[idx] + self.l2_u[idx];
                        self.y0[idx] = slice[idx] + dt * l_tot;
                        self.l0_u[idx] = l_tot;
                        self.rhs[idx] = self.y0[idx] - alpha * self.l1_u[idx];
                    }
                    Self::solve_l1_all(nu, nv, &lu1, &self.rhs, &mut self.y1);
                    for idx in 0..n_pts {
                        self.rhs[idx] = self.y1[idx] - alpha * self.l2_u[idx];
                    }
                    Self::solve_l2_all(nu, nv, &lu2, &self.rhs, &mut self.y2);

                    Self::apply_l0(
                        nu,
                        nv,
                        self.d_uv,
                        &self.du_stencil,
                        &self.dv_stencil,
                        &self.y2,
                        &mut self.tmp_dv,
                        &mut self.rhs,
                    );
                    Self::apply_l1(nu, nv, &self.l1, &self.y2, &mut self.l1_u);
                    Self::apply_l2(nu, nv, &self.l2, &self.y2, &mut self.l2_u);
                    for idx in 0..n_pts {
                        let y0_t = self.y0[idx]
                            + mu_dt
                                * (self.rhs[idx] + self.l1_u[idx] + self.l2_u[idx]
                                    - self.l0_u[idx]);
                        self.rhs[idx] = y0_t - alpha * self.l1_u[idx];
                    }
                    Self::solve_l1_all(nu, nv, &lu1, &self.rhs, &mut self.y1);
                    for idx in 0..n_pts {
                        self.rhs[idx] = self.y1[idx] - alpha * self.l2_u[idx];
                    }
                    Self::solve_l2_all(nu, nv, &lu2, &self.rhs, slice);
                }
            }
        }

        let df = (-discount_rate * T::from_f64(interval_dt)).exp();
        for slice in slices.iter_mut() {
            for v in slice.iter_mut() {
                *v *= df;
            }
        }
        Ok(())
    }

    fn eval_at_origin(&self, slice: &[T]) -> T {
        let eval_row = |j: usize| -> T {
            let row = j * self.nu;
            if self.nu % 2 == 1 {
                slice[row + self.nu / 2]
            } else {
                interp_linear(&self.u_grid, &slice[row..row + self.nu], 0.0)
            }
        };
        if self.nv == 1 {
            eval_row(0)
        } else if self.nv % 2 == 1 {
            eval_row(self.nv / 2)
        } else {
            let k = self
                .v_grid
                .partition_point(|&v| v <= 0.0)
                .saturating_sub(1)
                .min(self.nv - 2);
            let w = (0.0 - self.v_grid[k]) / (self.v_grid[k + 1] - self.v_grid[k]);
            eval_row(k) * T::from_f64(1.0 - w) + eval_row(k + 1) * T::from_f64(w)
        }
    }

    fn precompute_exp_factors(&self) -> (Vec<T>, Vec<T>) {
        (
            self.u_grid
                .iter()
                .map(|&u| (self.s_chi_bar * T::from_f64(u)).exp())
                .collect(),
            self.v_grid
                .iter()
                .map(|&v| (self.s_xi_bar * T::from_f64(v)).exp())
                .collect(),
        )
    }
}

#[inline]
fn is_deterministic_shortcut<T: Real>(model: &SchwartzSmith2fParams<T>, horizon: f64) -> bool {
    horizon == 0.0
        || (model.sigma_chi.val() == 0.0
            && model.sigma_xi.val() == 0.0
            && !model.sigma_chi.has_nonzero_derivative_lanes()
            && !model.sigma_xi.has_nonzero_derivative_lanes())
}

/// Shared 2D HV-ADI backward-step PDE driver over any 1D state-fiber Bellman step.
#[allow(clippy::too_many_arguments)]
fn solve_2f_pde_backward<T: Real>(
    model: &SchwartzSmith2fParams<T>,
    fwds: &[T],
    decision_times: &[f64],
    discount_rate: T,
    n_slices: usize,
    eval_all_t0: bool,
    config: &Pde2fConfig,
    init_terminal: impl FnOnce(&Adi2fSolver<T>, &[T], &[T], &mut [Vec<T>]),
    mut step_fiber: impl FnMut(usize, T, f64, f64, T, T, &[T], &mut [T]),
) -> Res<Vec<T>> {
    let m_len = decision_times.len();
    let horizon = decision_times[m_len - 1];
    let mut solver = Adi2fSolver::new(model, horizon, config)?;
    let (exp_u, exp_v) = solver.precompute_exp_factors();
    let (nu, n_pts) = (solver.nu, solver.n_pts());
    if n_pts
        .checked_mul(n_slices)
        .is_none_or(|c| c > MAX_STATE_CELLS)
    {
        return Err(StorageSwing2fError::InvalidGrid(
            "PDE state-grid cells exceed 8,388,608 cap",
        ));
    }
    let mut slices = vec![vec![T::zero(); n_pts]; n_slices];
    init_terminal(&solver, &exp_u, &exp_v, &mut slices);

    let (mut cont_fiber, mut next_fiber) = (vec![T::zero(); n_slices], vec![T::zero(); n_slices]);
    let mut out_t0 = vec![T::zero(); if eval_all_t0 { n_slices } else { 1 }];
    let mut evaluated_t0_origin = false;
    for m in (0..m_len).rev() {
        if m == 0 && decision_times[0] == 0.0 {
            for s in 0..n_slices {
                cont_fiber[s] = solver.eval_at_origin(&slices[s]);
            }
            step_fiber(
                0,
                fwds[0],
                0.0,
                0.0,
                solver.s_chi_bar,
                solver.s_xi_bar,
                &cont_fiber,
                &mut next_fiber,
            );
            if eval_all_t0 {
                out_t0.copy_from_slice(&next_fiber);
            } else {
                out_t0[0] = next_fiber[0];
            }
            evaluated_t0_origin = true;
            break;
        }
        let vs_m = model.log_spot_variance_unchecked(T::from_f64(decision_times[m]));
        let scale_m = fwds[m] * (-vs_m * T::from_f64(0.5)).exp();
        for (j, &ev) in exp_v.iter().enumerate() {
            let (sv, row, v_j) = (scale_m * ev, j * nu, solver.v_grid[j]);
            for (i, &eu) in exp_u.iter().enumerate() {
                let idx = row + i;
                for s in 0..n_slices {
                    cont_fiber[s] = slices[s][idx];
                }
                step_fiber(
                    m,
                    sv * eu,
                    solver.u_grid[i],
                    v_j,
                    solver.s_chi_bar,
                    solver.s_xi_bar,
                    &cont_fiber,
                    &mut next_fiber,
                );
                for s in 0..n_slices {
                    slices[s][idx] = next_fiber[s];
                }
            }
        }
        let interval_dt = decision_times[m] - if m == 0 { 0.0 } else { decision_times[m - 1] };
        if interval_dt > 0.0 {
            solver.rollback_interval(&mut slices, interval_dt, discount_rate, config)?;
        }
    }

    if !evaluated_t0_origin {
        if eval_all_t0 {
            for (s, sl) in slices.iter().enumerate() {
                out_t0[s] = solver.eval_at_origin(sl);
            }
        } else {
            out_t0[0] = solver.eval_at_origin(&slices[0]);
        }
    }
    Ok(out_t0)
}

/// Prices a 2F seasonal Schwartz–Smith gas storage contract via 2D HV-ADI PDE + Inventory DP.
pub fn price_storage_2f_pde<T: Real>(
    model: &SchwartzSmith2fParams<T>,
    curve: &CommodityFuturesCurve<T>,
    spec: &Storage2fSpec<T>,
    config: &Pde2fConfig,
) -> Res<Storage2fPdeReport<T>> {
    TapeScope::rollback_on_err(|| {
        model.validate()?;
        spec.validate()?;
        config.validate()?;
        let fwds = validate_curve_at_times(curve, &spec.decision_times)?;
        let limit = MAX_STATE_CELLS / (config.n_chi * config.n_xi);
        let inv_grid = storage_grid(spec, config.inventory_grid_points, limit)?;
        // Keep the requested uniform reporting grid distinct from the
        // physical states needed to price the actual opening inventory.
        let report = |profile: &[T], total: T, intrinsic: T| {
            let grid = inventory_grid(spec.max_capacity, config.inventory_grid_points, &[], limit)
                .ok_or(StorageSwing2fError::InvalidGrid(
                    "storage reporting grid is not representable",
                ))?;
            let values = grid
                .iter()
                .map(|&x| interp_linear(&inv_grid, profile, x))
                .collect();
            Ok(Storage2fPdeReport {
                total_value: total,
                intrinsic_value: intrinsic,
                extrinsic_value: total - intrinsic,
                inventory_grid: grid,
                initial_value_profile: values,
            })
        };
        let det_profile =
            eval_storage_intrinsic_profile(spec, &fwds, &inv_grid, config.inventory_interpolation);
        let intrinsic_value = opening_value(&inv_grid, &det_profile, spec.initial_inventory);
        let m_len = spec.decision_times.len();
        let horizon = spec.decision_times[m_len - 1];
        if is_deterministic_shortcut(model, horizon) {
            ensure_all_finite(&det_profile, "non-finite deterministic storage profile")?;
            return report(&det_profile, intrinsic_value, intrinsic_value);
        }

        let initial_value_profile = solve_2f_pde_backward(
            model,
            &fwds,
            &spec.decision_times,
            spec.discount_rate,
            inv_grid.len(),
            true,
            config,
            |solver, exp_u, exp_v, slices| {
                let last_scale = fwds[m_len - 1]
                    * (-model.log_spot_variance_unchecked(T::from_f64(horizon)) * T::from_f64(0.5))
                        .exp();
                for (j, &ev) in exp_v.iter().enumerate() {
                    let (sv, row) = (last_scale * ev, j * solver.nu);
                    for (i, &eu) in exp_u.iter().enumerate() {
                        let spot = sv * eu;
                        for (g, &inv) in inv_grid.iter().enumerate() {
                            slices[g][row + i] = storage_terminal_value(spec, spot, inv);
                        }
                    }
                }
            },
            |m, spot, _u_i, _v_j, _s_chi, _s_xi, cont_fiber, next_fiber| {
                let interp = if m + 1 == m_len {
                    InventoryInterpolation::Linear
                } else {
                    config.inventory_interpolation
                };
                optimize_storage_fiber_real(spec, &inv_grid, cont_fiber, spot, interp, next_fiber);
            },
        )?;

        let total_value = opening_value(&inv_grid, &initial_value_profile, spec.initial_inventory);
        let extrinsic_value = total_value - intrinsic_value;
        ensure_all_finite(&initial_value_profile, "non-finite PDE storage profile")?;
        ensure_all_finite(
            &[total_value, intrinsic_value, extrinsic_value],
            "non-finite PDE storage valuation",
        )?;
        report(&initial_value_profile, total_value, intrinsic_value)
    })
}

/// Prices a 2F seasonal Schwartz–Smith multi-exercise swing contract via 2D HV-ADI PDE + Bang-Bang DP.
pub fn price_swing_2f_pde<T: Real>(
    model: &SchwartzSmith2fParams<T>,
    curve: &CommodityFuturesCurve<T>,
    spec: &Swing2fSpec<T>,
    config: &Pde2fConfig,
) -> Res<Swing2fPdeReport<T>> {
    TapeScope::rollback_on_err(|| {
        model.validate()?;
        spec.validate()?;
        config.validate()?;
        let fwds = validate_curve_at_times(curve, &spec.decision_times)?;
        let indexed_fwds = validate_indexed_fwds(spec, curve)?;
        let lattice = SwingVolumeLattice::build(spec, config.volume_substeps_per_step)?;
        let intrinsic_value =
            eval_swing_intrinsic_inner(spec, &fwds, indexed_fwds.as_deref(), &lattice);
        let m_len = spec.decision_times.len();
        let horizon = spec.decision_times[m_len - 1];
        if is_deterministic_shortcut(model, horizon) {
            return Ok(Swing2fPdeReport {
                total_value: intrinsic_value,
                intrinsic_value,
                extrinsic_value: T::zero(),
                volume_grid: lattice.grid,
            });
        }

        let out_t0 = solve_2f_pde_backward(
            model,
            &fwds,
            &spec.decision_times,
            spec.discount_rate,
            lattice.grid.len(),
            false,
            config,
            |solver, exp_u, exp_v, slices| {
                if matches!(
                    spec.take_or_pay_penalty,
                    TakeOrPayPenalty::LinearShortfall { .. }
                ) {
                    let last_scale = fwds[m_len - 1]
                        * (-model.log_spot_variance_unchecked(T::from_f64(horizon))
                            * T::from_f64(0.5))
                        .exp();
                    for (j, &ev) in exp_v.iter().enumerate() {
                        let (sv, row) = (last_scale * ev, j * solver.nu);
                        for (i, &eu) in exp_u.iter().enumerate() {
                            let spot = sv * eu;
                            for (k, &u_val) in lattice.grid.iter().enumerate() {
                                slices[k][row + i] =
                                    swing_terminal_penalty(spec, lattice.u_min, u_val, spot);
                            }
                        }
                    }
                }
            },
            |m, spot, u_i, v_j, s_chi, s_xi, cont_fiber, next_fiber| {
                let chi = if u_i == 0.0 {
                    T::zero()
                } else {
                    s_chi * T::from_f64(u_i)
                };
                let xi_c = if v_j == 0.0 {
                    T::zero()
                } else {
                    s_xi * T::from_f64(v_j)
                };
                let strike =
                    swing_strike_at(model, curve, spec, m, chi, xi_c, indexed_fwds.as_deref());
                let unit_pay = swing_unit_payoff(spec.option_type, spot, strike);
                optimize_swing_fiber_real(
                    spec,
                    &lattice,
                    cont_fiber,
                    m_len - 1 - m,
                    unit_pay,
                    next_fiber,
                );
            },
        )?;

        let total_value = out_t0[0];
        let extrinsic_value = total_value - intrinsic_value;
        ensure_all_finite(
            &[total_value, intrinsic_value, extrinsic_value],
            "non-finite PDE swing valuation",
        )?;
        Ok(Swing2fPdeReport {
            total_value,
            intrinsic_value,
            extrinsic_value,
            volume_grid: lattice.grid,
        })
    })
}

// ============================================================================
// 5. Two-Pass Out-of-Sample Bang-Bang LSMC + Rogers Martingale Dual Upper Bound
// ============================================================================

/// Standardized 6-term quadratic basis `(1, chi, xi, chi^2, chi*xi, xi^2)` continuation model.
#[derive(Clone, Debug)]
struct QuadraticBasisModel {
    mean_chi: f64,
    inv_std_chi: f64,
    mean_xi: f64,
    inv_std_xi: f64,
    n_slices: usize,
    coeffs: Vec<f64>,
}

impl QuadraticBasisModel {
    #[inline]
    fn eval_all_f64(&self, chi: f64, xi: f64, out: &mut [f64]) {
        let (x, y) = (
            (chi - self.mean_chi) * self.inv_std_chi,
            (xi - self.mean_xi) * self.inv_std_xi,
        );
        let b = [1.0, x, y, x * x, x * y, y * y];
        for g in 0..self.n_slices {
            let c = &self.coeffs[g * 6..(g + 1) * 6];
            out[g] =
                c[0] * b[0] + c[1] * b[1] + c[2] * b[2] + c[3] * b[3] + c[4] * b[4] + c[5] * b[5];
        }
    }

    #[inline]
    fn eval_all_real<T: Real>(&self, chi: T, xi: T, out: &mut [T]) {
        let x = (chi - T::from_f64(self.mean_chi)) * T::from_f64(self.inv_std_chi);
        let y = (xi - T::from_f64(self.mean_xi)) * T::from_f64(self.inv_std_xi);
        let b = [T::one(), x, y, x * x, x * y, y * y];
        for g in 0..self.n_slices {
            let c = &self.coeffs[g * 6..(g + 1) * 6];
            out[g] = b[0] * T::from_f64(c[0])
                + b[1] * T::from_f64(c[1])
                + b[2] * T::from_f64(c[2])
                + b[3] * T::from_f64(c[3])
                + b[4] * T::from_f64(c[4])
                + b[5] * T::from_f64(c[5]);
        }
    }

    fn fit(chis: &[f64], xis: &[f64], targets: &[Vec<f64>], n_slices: usize) -> Res<Self> {
        let n = chis.len();
        let inv_n = 1.0 / (n as f64);
        let mean_chi = chis.iter().sum::<f64>() * inv_n;
        let mean_xi = xis.iter().sum::<f64>() * inv_n;
        let var_chi = chis.iter().map(|&c| (c - mean_chi).powi(2)).sum::<f64>() * inv_n;
        let var_xi = xis.iter().map(|&x| (x - mean_xi).powi(2)).sum::<f64>() * inv_n;
        let inv_std_chi = if var_chi > 1e-24 {
            var_chi.sqrt().recip()
        } else {
            0.0
        };
        let inv_std_xi = if var_xi > 1e-24 {
            var_xi.sqrt().recip()
        } else {
            0.0
        };

        let mut ata = DMatrix::<f64>::zeros(6, 6);
        let mut aty = vec![DVector::<f64>::zeros(6); n_slices];
        for p in 0..n {
            let (x, y) = (
                (chis[p] - mean_chi) * inv_std_chi,
                (xis[p] - mean_xi) * inv_std_xi,
            );
            let b = [1.0, x, y, x * x, x * y, y * y];
            for r in 0..6 {
                for c in 0..=r {
                    ata[(r, c)] += b[r] * b[c];
                }
            }
            for (g, &val) in targets[p].iter().enumerate() {
                for r in 0..6 {
                    aty[g][r] += b[r] * val;
                }
            }
        }
        for r in 0..6 {
            for c in (r + 1)..6 {
                ata[(r, c)] = ata[(c, r)];
            }
            ata[(r, r)] += 1e-9 * (n as f64);
        }
        let chol = ata.cholesky().ok_or(StorageSwing2fError::NumericalFailure(
            "singular LSMC Gram matrix",
        ))?;
        let mut coeffs = vec![0.0_f64; n_slices * 6];
        for g in 0..n_slices {
            let beta = chol.solve(&aty[g]);
            if beta.iter().any(|c| !c.is_finite()) {
                return Err(StorageSwing2fError::NumericalFailure(
                    "non-finite LSMC regression coefficients",
                ));
            }
            coeffs[g * 6..(g + 1) * 6].copy_from_slice(beta.as_slice());
        }
        Ok(Self {
            mean_chi,
            inv_std_chi,
            mean_xi,
            inv_std_xi,
            n_slices,
            coeffs,
        })
    }
}

fn path_average<T: Real>(sum: AntitheticMean<T>) -> Res<T> {
    sum.finish_with_reciprocal()
        .map_err(|_| StorageSwing2fError::NumericalFailure("empty path average"))
}

struct StepSchedule<T: Real> {
    transitions: Vec<BivariateStepMoments<T>>,
    spot_scales: Vec<T>,
    step_dfs: Vec<T>,
    cum_dfs: Vec<T>,
}

impl<T: Real> StepSchedule<T> {
    fn build(model: &SchwartzSmith2fParams<T>, fwds: &[T], times: &[f64], rate: T) -> Self {
        let m_len = times.len();
        let (mut transitions, mut spot_scales, mut step_dfs, mut cum_dfs) = (
            Vec::with_capacity(m_len),
            Vec::with_capacity(m_len),
            Vec::with_capacity(m_len),
            Vec::with_capacity(m_len),
        );
        for m in 0..m_len {
            let dt = times[m] - if m == 0 { 0.0 } else { times[m - 1] };
            transitions.push(model.bivariate_transition_unchecked(T::from_f64(dt)));
            let vs = model.log_spot_variance_unchecked(T::from_f64(times[m]));
            spot_scales.push(fwds[m] * (-vs * T::from_f64(0.5)).exp());
            step_dfs.push((-rate * T::from_f64(dt)).exp());
            cum_dfs.push((-rate * T::from_f64(times[m])).exp());
        }
        Self {
            transitions,
            spot_scales,
            step_dfs,
            cum_dfs,
        }
    }
}

#[inline]
fn evolve_bivariate_real<T: Real>(
    tr: &BivariateStepMoments<T>,
    chi: T,
    xi_c: T,
    z1: f64,
    z2: f64,
) -> (T, T) {
    let (z1_t, z2_t) = (T::from_f64(z1), T::from_f64(z2));
    (
        tr.alpha * chi + tr.std_chi * z1_t,
        xi_c + tr.std_xi * (tr.step_corr * z1_t + tr.step_corr_perp * z2_t),
    )
}

struct TrainingPaths {
    chis: Vec<Vec<f64>>,
    xis: Vec<Vec<f64>>,
    spots: Vec<Vec<f64>>,
}

fn simulate_training_paths_f64(
    sched: &StepSchedule<f64>,
    n_train: usize,
    seed: u64,
) -> TrainingPaths {
    let m_len = sched.transitions.len();
    let rng = PhiloxRng::new(seed);
    let (mut chis, mut xis, mut spots) = (
        vec![vec![0.0; n_train]; m_len],
        vec![vec![0.0; n_train]; m_len],
        vec![vec![0.0; n_train]; m_len],
    );
    for p in 0..n_train {
        let (pair, sgn) = ((p / 2) as u64, if p % 2 == 1 { -1.0 } else { 1.0 });
        let (mut chi, mut xi_c) = (0.0, 0.0);
        for m in 0..m_len {
            let z = rng.normal4(pair, m as u32);
            (chi, xi_c) =
                evolve_bivariate_real(&sched.transitions[m], chi, xi_c, sgn * z[0], sgn * z[1]);
            chis[m][p] = chi;
            xis[m][p] = xi_c;
            spots[m][p] = sched.spot_scales[m] * (chi + xi_c).exp();
        }
    }
    TrainingPaths { chis, xis, spots }
}

/// Evaluates an unbiased antithetic nested 1-step conditional expectation
/// $\widehat{\mathbb{E}}\[\tilde{V}_{m+1}(\cdot; X_{m+1}) \mid X_m\]$ over `n_inner` draws.
#[allow(clippy::too_many_arguments)]
fn eval_nested_cond_exp<T: Real>(
    rng: &PhiloxRng,
    tr: &BivariateStepMoments<T>,
    inner_base: u64,
    step_tag: u32,
    n_inner: usize,
    chi_m: T,
    xi_m: T,
    mut eval_one: impl FnMut(T, T, &mut [T]),
    proxy_buf: &mut [T],
    out_expected: &mut [T],
    sums: &mut [AntitheticMean<T>],
) -> Res<()> {
    for k in 0..n_inner {
        let kp = inner_base.wrapping_add((k / 2) as u64);
        let ksgn = if k % 2 == 1 { -1.0 } else { 1.0 };
        let z = rng.normal4(kp, step_tag);
        let (cn, xn) = evolve_bivariate_real(tr, chi_m, xi_m, ksgn * z[0], ksgn * z[1]);
        eval_one(cn, xn, proxy_buf);
        for (acc, &v) in sums.iter_mut().zip(proxy_buf.iter()) {
            acc.push(v);
        }
    }
    for (out, acc) in out_expected.iter_mut().zip(sums) {
        *out = path_average(std::mem::replace(acc, AntitheticMean::new(false)))?;
    }
    Ok(())
}

/// Evaluates an independent zero-mean step-0 control variate
/// $\tilde{V}_0(I_0; X_0) - \widehat{\mathbb{E}}\[\tilde{V}_0(I_0; X_0)\]$.
#[allow(clippy::too_many_arguments)]
fn eval_step0_dual_cv<T: Real>(
    rng: &PhiloxRng,
    tr0: &BivariateStepMoments<T>,
    p: usize,
    n_inner: usize,
    chi0: T,
    xi0: T,
    mut eval_scalar: impl FnMut(T, T) -> T,
) -> Res<T> {
    let v0_real = eval_scalar(chi0, xi0);
    let inner_base0 = ((p as u64) + 1).wrapping_mul((n_inner as u64 / 2).max(1) + 1);
    let mut sum_v0 = AntitheticMean::new(false);
    for k in 0..n_inner {
        let kp = inner_base0.wrapping_add((k / 2) as u64);
        let ksgn = if k % 2 == 1 { -1.0 } else { 1.0 };
        let z = rng.normal4(kp, u32::MAX - 1);
        let (c0, x0) = evolve_bivariate_real(tr0, T::zero(), T::zero(), ksgn * z[0], ksgn * z[1]);
        sum_v0.push(eval_scalar(c0, x0));
    }
    Ok(v0_real - path_average(sum_v0)?)
}

/// Shared contract hook for the 3-stage LSMC + Rogers Martingale Dual driver.
trait Lsmc2fContract<T: Real> {
    fn grid(&self) -> &[f64];
    fn dual_grid(&self) -> &[f64] {
        self.grid()
    }
    fn init_state(&self) -> f64 {
        0.0
    }
    fn terminal_f64(&self, spot: f64, state: f64) -> f64;
    fn terminal_real(&self, spot: T, state: f64) -> T;
    fn train_step_f64(
        &self,
        m: usize,
        pt: (f64, f64, f64),
        cont_f64: &[f64],
        realized_next_p: &[f64],
        out: &mut [f64],
    );
    fn primal_step(&self, m: usize, pt: (T, T, T), state: f64, cont_f64: &[f64]) -> (T, f64);
    fn optimize_fiber(&self, m: usize, pt: (T, T, T), cont: &[T], is_dual: bool, out: &mut [T]);
    fn read_initial(&self, vals: &[T], _is_dual: bool) -> T {
        vals[0]
    }
}

/// Shared 3-stage LSMC + Rogers Martingale Dual engine (exact `PhiloxRng` streams and order).
fn run_lsmc_rogers_2f<T: Real, C: Lsmc2fContract<T>>(
    model: &SchwartzSmith2fParams<T>,
    fwds: &[T],
    decision_times: &[f64],
    discount_rate: T,
    config: &Lsmc2fConfig,
    contract: &C,
    err_msg: &'static str,
) -> Res<(T, T, T, T, T)> {
    let m_len = decision_times.len();
    let (grid, dual_grid) = (contract.grid(), contract.dual_grid());
    let (n_slices, n_dual_slices) = (grid.len(), dual_grid.len());
    let n_train = config.n_train_paths;
    if n_train
        .checked_mul(n_slices)
        .is_none_or(|c| c > MAX_LSMC_TRAIN_CELLS)
        || n_train
            .checked_mul(m_len)
            .is_none_or(|c| c > MAX_LSMC_TRAIN_CELLS)
    {
        return Err(StorageSwing2fError::InvalidGrid(
            "LSMC training path-grid cells exceed 33,554,432 cap",
        ));
    }
    let sched_real = StepSchedule::build(model, fwds, decision_times, discount_rate);
    let model_f = model.map_real(|x| x.val());
    let fwds_f: Vec<f64> = fwds.iter().map(|x| x.val()).collect();
    let sched_f = StepSchedule::build(&model_f, &fwds_f, decision_times, discount_rate.val());

    // Stage 1: Training paths & backward quadratic LSMC regression (f64)
    let TrainingPaths {
        chis: train_chi,
        xis: train_xi,
        spots: train_spot,
    } = simulate_training_paths_f64(&sched_f, n_train, config.seed);
    let mut realized_next = vec![vec![0.0_f64; n_slices]; n_train];
    let mut realized_curr = vec![vec![0.0_f64; n_slices]; n_train];
    let mut models: Vec<Option<QuadraticBasisModel>> = vec![None; m_len];
    let mut cont_buf_f = vec![0.0_f64; n_slices];

    for m in (0..m_len).rev() {
        if m + 1 < m_len {
            let df_next = sched_f.step_dfs[m + 1];
            for row in &mut realized_next {
                for v in row.iter_mut() {
                    *v *= df_next;
                }
            }
            models[m] = Some(QuadraticBasisModel::fit(
                &train_chi[m],
                &train_xi[m],
                &realized_next,
                n_slices,
            )?);
        }
        for p in 0..n_train {
            let pt = (train_chi[m][p], train_xi[m][p], train_spot[m][p]);
            if let Some(ref reg) = models[m] {
                reg.eval_all_f64(pt.0, pt.1, &mut cont_buf_f);
            } else {
                for (g, &s) in grid.iter().enumerate() {
                    cont_buf_f[g] = contract.terminal_f64(pt.2, s);
                }
            }
            contract.train_step_f64(m, pt, &cont_buf_f, &realized_next[p], &mut realized_curr[p]);
        }
        std::mem::swap(&mut realized_next, &mut realized_curr);
    }

    // Stage 2: Unbiased out-of-sample primal lower bound with frozen exercise policy (<T: Real>)
    let rng_eval = PhiloxRng::new(config.seed ^ 0x9E37_79B9_7F4A_7C15_u64);
    let mut primal_samples = Vec::with_capacity(config.n_eval_paths);
    for p in 0..config.n_eval_paths {
        let (pair, sgn) = ((p / 2) as u64, if p % 2 == 1 { -1.0 } else { 1.0 });
        let (mut chi, mut xi_c) = (T::zero(), T::zero());
        let mut state = contract.init_state();
        let (mut path_pv, mut last_spot) = (T::zero(), T::zero());
        for m in 0..m_len {
            let z = rng_eval.normal4(pair, m as u32);
            (chi, xi_c) = evolve_bivariate_real(
                &sched_real.transitions[m],
                chi,
                xi_c,
                sgn * z[0],
                sgn * z[1],
            );
            let spot = sched_real.spot_scales[m] * (chi + xi_c).exp();
            last_spot = spot;
            if let Some(ref reg) = models[m] {
                reg.eval_all_f64(chi.val(), xi_c.val(), &mut cont_buf_f);
            } else {
                for (g, &s) in grid.iter().enumerate() {
                    cont_buf_f[g] = contract.terminal_f64(spot.val(), s);
                }
            }
            let (cf, next_state) = contract.primal_step(m, (chi, xi_c, spot), state, &cont_buf_f);
            path_pv += sched_real.cum_dfs[m] * cf;
            state = next_state;
        }
        path_pv += sched_real.cum_dfs[m_len - 1] * contract.terminal_real(last_spot, state);
        primal_samples.push(path_pv);
    }
    let (primal_lower, primal_std_error) = antithetic_mean_and_se(&primal_samples)
        .map_err(|_| StorageSwing2fError::NumericalFailure(err_msg))?;

    // Stage 3: Rogers / Gyurkó–Hambly–Witte Martingale Dual Upper Bound (<T: Real>)
    let rng_dual_outer = PhiloxRng::new(config.seed ^ 0xBF58_476D_1CE4_E5B9_u64);
    let rng_dual_inner = PhiloxRng::new(config.seed ^ 0x94D0_49BB_1331_11EB_u64);
    let (n_dual, n_inner, has_t0_random) = (
        config.n_dual_paths,
        config.n_inner_dual,
        decision_times[0] > 0.0,
    );
    let [
        mut cont_real,
        mut v_proxy,
        mut v_realized,
        mut v_expected,
        mut dm_coarse,
    ] = std::array::from_fn(|_| vec![T::zero(); n_slices]);
    let [mut pen_cont, mut w_next, mut w_curr] =
        std::array::from_fn(|_| vec![T::zero(); n_dual_slices]);
    let mut sums: Vec<_> = (0..n_slices).map(|_| AntitheticMean::new(false)).collect();
    let refine_dual = dual_grid != grid;

    let eval_proxy = |m: usize, chi: T, xi_c: T, c_buf: &mut [T], out: &mut [T]| {
        let spot = sched_real.spot_scales[m] * (chi + xi_c).exp();
        if let Some(ref reg) = models[m] {
            reg.eval_all_real(chi, xi_c, c_buf);
        } else {
            for (g, &s) in grid.iter().enumerate() {
                c_buf[g] = contract.terminal_real(spot, s);
            }
        }
        contract.optimize_fiber(m, (chi, xi_c, spot), c_buf, false, out);
        let df_m = sched_real.cum_dfs[m];
        for v in out.iter_mut() {
            *v *= df_m;
        }
    };

    let mut dual_samples = Vec::with_capacity(n_dual);
    let [mut path_chi, mut path_xi, mut path_spot] =
        std::array::from_fn(|_| vec![T::zero(); m_len]);

    for p in 0..n_dual {
        let (pair, sgn) = ((p / 2) as u64, if p % 2 == 1 { -1.0 } else { 1.0 });
        let (mut chi, mut xi_c) = (T::zero(), T::zero());
        for m in 0..m_len {
            let z = rng_dual_outer.normal4(pair, m as u32);
            (chi, xi_c) = evolve_bivariate_real(
                &sched_real.transitions[m],
                chi,
                xi_c,
                sgn * z[0],
                sgn * z[1],
            );
            (path_chi[m], path_xi[m], path_spot[m]) =
                (chi, xi_c, sched_real.spot_scales[m] * (chi + xi_c).exp());
        }

        let last_df = sched_real.cum_dfs[m_len - 1];
        for (g, &s) in dual_grid.iter().enumerate() {
            w_next[g] = last_df * contract.terminal_real(path_spot[m_len - 1], s);
        }
        for m in (0..m_len).rev() {
            if m + 1 < m_len {
                eval_proxy(
                    m + 1,
                    path_chi[m + 1],
                    path_xi[m + 1],
                    &mut cont_real,
                    &mut v_realized,
                );
                let inner_base = ((p as u64) * (m_len as u64) + (m as u64))
                    .wrapping_mul((n_inner as u64 / 2).max(1) + 1);
                eval_nested_cond_exp(
                    &rng_dual_inner,
                    &sched_real.transitions[m + 1],
                    inner_base,
                    m as u32,
                    n_inner,
                    path_chi[m],
                    path_xi[m],
                    |cn, xn, buf| eval_proxy(m + 1, cn, xn, &mut cont_real, buf),
                    &mut v_proxy,
                    &mut v_expected,
                    &mut sums,
                )?;
                if refine_dual {
                    for g in 0..n_slices {
                        dm_coarse[g] = v_realized[g] - v_expected[g];
                    }
                    for (g, &s) in dual_grid.iter().enumerate() {
                        pen_cont[g] = w_next[g] - interp_linear(grid, &dm_coarse, s);
                    }
                } else {
                    for g in 0..n_slices {
                        pen_cont[g] = w_next[g] - (v_realized[g] - v_expected[g]);
                    }
                }
            } else {
                pen_cont.copy_from_slice(&w_next);
            }
            let df_m = sched_real.cum_dfs[m];
            let inv_df_m = T::one() / df_m;
            for v in pen_cont.iter_mut() {
                *v *= inv_df_m;
            }
            contract.optimize_fiber(
                m,
                (path_chi[m], path_xi[m], path_spot[m]),
                &pen_cont,
                true,
                &mut w_curr,
            );
            for g in 0..n_dual_slices {
                w_next[g] = w_curr[g] * df_m;
            }
        }

        let mut u0 = contract.read_initial(&w_next, true);
        if has_t0_random {
            u0 -= eval_step0_dual_cv(
                &rng_dual_inner,
                &sched_real.transitions[0],
                p,
                n_inner,
                path_chi[0],
                path_xi[0],
                |c0, x0| {
                    eval_proxy(0, c0, x0, &mut cont_real, &mut v_proxy);
                    contract.read_initial(&v_proxy, false)
                },
            )?;
        }
        dual_samples.push(u0);
    }

    let (dual_upper, dual_std_error) = antithetic_mean_and_se(&dual_samples)
        .map_err(|_| StorageSwing2fError::NumericalFailure(err_msg))?;
    let duality_gap = (dual_upper - primal_lower).max_val(T::zero());
    ensure_all_finite(
        &[
            primal_lower,
            primal_std_error,
            dual_upper,
            dual_std_error,
            duality_gap,
        ],
        err_msg,
    )?;
    Ok((
        primal_lower,
        primal_std_error,
        dual_upper,
        dual_std_error,
        duality_gap,
    ))
}

struct StorageLsmcContract<'a, T: Real> {
    spec: &'a Storage2fSpec<T>,
    spec_f: Storage2fSpec<f64>,
    inv_grid: &'a [f64],
    dual_inv_grid: Vec<f64>,
    interp: InventoryInterpolation,
    m_len: usize,
}

impl<T: Real> Lsmc2fContract<T> for StorageLsmcContract<'_, T> {
    fn grid(&self) -> &[f64] {
        self.inv_grid
    }
    fn dual_grid(&self) -> &[f64] {
        &self.dual_inv_grid
    }
    fn init_state(&self) -> f64 {
        self.spec.initial_inventory
    }
    fn terminal_f64(&self, spot: f64, inv: f64) -> f64 {
        storage_terminal_value(&self.spec_f, spot, inv)
    }
    fn terminal_real(&self, spot: T, inv: f64) -> T {
        storage_terminal_value(self.spec, spot, inv)
    }
    fn train_step_f64(
        &self,
        m: usize,
        (_, _, spot): (f64, f64, f64),
        cont_f64: &[f64],
        realized_next_p: &[f64],
        out: &mut [f64],
    ) {
        let (buy, sell) = storage_unit_prices(&self.spec_f, spot);
        let cubic = (m + 1 < self.m_len
            && matches!(self.interp, InventoryInterpolation::MonotoneCubic))
        .then(|| MonotoneCubic1D::new(self.inv_grid, cont_f64));
        for (g, &inv) in self.inv_grid.iter().enumerate() {
            let (_, target_inv) = optimize_storage_single(
                &self.spec_f,
                self.inv_grid,
                cont_f64,
                cubic.as_ref(),
                inv,
                spot,
            );
            let cont = if m + 1 < self.m_len {
                eval_inventory_interp(self.inv_grid, realized_next_p, target_inv, self.interp)
            } else {
                storage_terminal_value(&self.spec_f, spot, target_inv)
            };
            out[g] = storage_cashflow(buy, sell, target_inv - inv) + cont;
        }
    }
    fn primal_step(
        &self,
        m: usize,
        (_, _, spot): (T, T, T),
        inv: f64,
        cont_f64: &[f64],
    ) -> (T, f64) {
        let cubic = (m + 1 < self.m_len
            && matches!(self.interp, InventoryInterpolation::MonotoneCubic))
        .then(|| MonotoneCubic1D::new(self.inv_grid, cont_f64));
        let (_, target_inv) = optimize_storage_single(
            &self.spec_f,
            self.inv_grid,
            cont_f64,
            cubic.as_ref(),
            inv,
            spot.val(),
        );
        let (buy, sell) = storage_unit_prices(self.spec, spot);
        (storage_cashflow(buy, sell, target_inv - inv), target_inv)
    }
    fn optimize_fiber(
        &self,
        m: usize,
        (_, _, spot): (T, T, T),
        cont: &[T],
        is_dual: bool,
        out: &mut [T],
    ) {
        let (grid, interp) = if is_dual {
            (
                self.dual_inv_grid.as_slice(),
                InventoryInterpolation::Linear,
            )
        } else {
            (self.inv_grid, self.interp)
        };
        let interp = if m + 1 == self.m_len {
            InventoryInterpolation::Linear
        } else {
            interp
        };
        optimize_storage_fiber_real(self.spec, grid, cont, spot, interp, out);
    }
    fn read_initial(&self, vals: &[T], is_dual: bool) -> T {
        let grid = if is_dual {
            &self.dual_inv_grid
        } else {
            self.inv_grid
        };
        opening_value(grid, vals, self.spec.initial_inventory)
    }
}

struct SwingLsmcContract<'a, T: Real> {
    model: &'a SchwartzSmith2fParams<T>,
    model_f: SchwartzSmith2fParams<f64>,
    curve: &'a CommodityFuturesCurve<T>,
    curve_f: CommodityFuturesCurve<f64>,
    spec: &'a Swing2fSpec<T>,
    spec_f: Swing2fSpec<f64>,
    indexed_fwds: Option<&'a [T]>,
    indexed_fwds_f: Option<Vec<f64>>,
    lattice: &'a SwingVolumeLattice,
    m_len: usize,
}

impl<T: Real> Lsmc2fContract<T> for SwingLsmcContract<'_, T> {
    fn grid(&self) -> &[f64] {
        &self.lattice.grid
    }
    fn terminal_f64(&self, spot: f64, u: f64) -> f64 {
        swing_terminal_penalty(&self.spec_f, self.lattice.u_min, u, spot)
    }
    fn terminal_real(&self, spot: T, u: f64) -> T {
        swing_terminal_penalty(self.spec, self.lattice.u_min, u, spot)
    }
    fn train_step_f64(
        &self,
        m: usize,
        (chi, xi, spot): (f64, f64, f64),
        cont_f64: &[f64],
        realized_next_p: &[f64],
        out: &mut [f64],
    ) {
        let strike = swing_strike_at(
            &self.model_f,
            &self.curve_f,
            &self.spec_f,
            m,
            chi,
            xi,
            self.indexed_fwds_f.as_deref(),
        );
        let unit_pay = swing_unit_payoff(self.spec_f.option_type, spot, strike);
        let remaining_after = self.m_len - 1 - m;
        for (k, &u) in self.lattice.grid.iter().enumerate() {
            let (_, next_u) = optimize_swing_single(
                &self.spec_f,
                self.lattice,
                cont_f64,
                u,
                remaining_after,
                unit_pay,
            );
            let cont = if m + 1 < self.m_len {
                interp_linear(&self.lattice.grid, realized_next_p, next_u)
            } else {
                swing_terminal_penalty(&self.spec_f, self.lattice.u_min, next_u, spot)
            };
            out[k] = unit_pay * (self.lattice.q_min + (next_u - u)) + cont;
        }
    }
    fn primal_step(
        &self,
        m: usize,
        (chi, xi, spot): (T, T, T),
        u: f64,
        cont_f64: &[f64],
    ) -> (T, f64) {
        let strike = swing_strike_at(
            self.model,
            self.curve,
            self.spec,
            m,
            chi,
            xi,
            self.indexed_fwds,
        );
        let unit_pay = swing_unit_payoff(self.spec.option_type, spot, strike);
        let (_, next_u) = optimize_swing_single(
            &self.spec_f,
            self.lattice,
            cont_f64,
            u,
            self.m_len - 1 - m,
            unit_pay.val(),
        );
        (
            unit_pay * T::from_f64(self.lattice.q_min + (next_u - u)),
            next_u,
        )
    }
    fn optimize_fiber(
        &self,
        m: usize,
        (chi, xi, spot): (T, T, T),
        cont: &[T],
        _is_dual: bool,
        out: &mut [T],
    ) {
        let strike = swing_strike_at(
            self.model,
            self.curve,
            self.spec,
            m,
            chi,
            xi,
            self.indexed_fwds,
        );
        let unit_pay = swing_unit_payoff(self.spec.option_type, spot, strike);
        optimize_swing_fiber_real(
            self.spec,
            self.lattice,
            cont,
            self.m_len - 1 - m,
            unit_pay,
            out,
        );
    }
}

/// Prices a 2F seasonal Schwartz–Smith gas storage contract via Two-Pass Out-of-Sample Bang-Bang
/// LSMC + Rogers (2002) / Gyurkó–Hambly–Witte (2011) Martingale Dual Upper Bound.
pub fn price_storage_2f_lsmc<T: Real>(
    model: &SchwartzSmith2fParams<T>,
    curve: &CommodityFuturesCurve<T>,
    spec: &Storage2fSpec<T>,
    config: &Lsmc2fConfig,
) -> Res<Storage2fLsmcReport<T>> {
    TapeScope::rollback_on_err(|| {
        model.validate()?;
        spec.validate()?;
        config.validate()?;
        let fwds = validate_curve_at_times(curve, &spec.decision_times)?;
        let limit = (MAX_LSMC_TRAIN_CELLS / config.n_train_paths).max(config.inventory_grid_points);
        let inv_grid = storage_grid(spec, config.inventory_grid_points, limit)?;
        let det_profile =
            eval_storage_intrinsic_profile(spec, &fwds, &inv_grid, config.inventory_interpolation);
        let intrinsic_value = opening_value(&inv_grid, &det_profile, spec.initial_inventory);
        let m_len = spec.decision_times.len();
        if is_deterministic_shortcut(model, spec.decision_times[m_len - 1]) {
            return Ok(Storage2fLsmcReport {
                primal_lower: intrinsic_value,
                primal_std_error: T::zero(),
                dual_upper: intrinsic_value,
                dual_std_error: T::zero(),
                duality_gap: T::zero(),
                intrinsic_value,
                extrinsic_value: T::zero(),
            });
        }

        // Refine the dual inventory grid to reduce interpolation error
        // near kinks. Linear interpolation preserves the zero conditional
        // mean of the martingale increments from the coarse grid.
        let is_zero_vol_primal = model.sigma_chi.val() == 0.0 && model.sigma_xi.val() == 0.0;
        let dual_inv_grid = if is_zero_vol_primal {
            inv_grid.clone()
        } else {
            let n_d = ((inv_grid.len() - 1) * 4 + 1).clamp(201, MAX_STATE_SLICES);
            storage_grid(spec, n_d, MAX_STATE_SLICES)?
        };
        let contract = StorageLsmcContract {
            spec,
            spec_f: spec.map_real(|x| x.val()),
            inv_grid: &inv_grid,
            dual_inv_grid,
            interp: config.inventory_interpolation,
            m_len,
        };
        let (primal_lower, primal_std_error, dual_upper, dual_std_error, duality_gap) =
            run_lsmc_rogers_2f(
                model,
                &fwds,
                &spec.decision_times,
                spec.discount_rate,
                config,
                &contract,
                "non-finite LSMC storage report",
            )?;
        let extrinsic_value = primal_lower - intrinsic_value;
        ensure_all_finite(
            &[intrinsic_value, extrinsic_value],
            "non-finite LSMC storage report",
        )?;
        Ok(Storage2fLsmcReport {
            primal_lower,
            primal_std_error,
            dual_upper,
            dual_std_error,
            duality_gap,
            intrinsic_value,
            extrinsic_value,
        })
    })
}

/// Prices a 2F seasonal Schwartz–Smith multi-exercise swing contract via Two-Pass Out-of-Sample
/// Bang-Bang LSMC + Rogers (2002) / Gyurkó–Hambly–Witte (2011) Martingale Dual Upper Bound.
pub fn price_swing_2f_lsmc<T: Real>(
    model: &SchwartzSmith2fParams<T>,
    curve: &CommodityFuturesCurve<T>,
    spec: &Swing2fSpec<T>,
    config: &Lsmc2fConfig,
) -> Res<Swing2fLsmcReport<T>> {
    TapeScope::rollback_on_err(|| {
        model.validate()?;
        spec.validate()?;
        config.validate()?;
        let fwds = validate_curve_at_times(curve, &spec.decision_times)?;
        let indexed_fwds = validate_indexed_fwds(spec, curve)?;
        let lattice = SwingVolumeLattice::build(spec, config.volume_substeps_per_step)?;
        let intrinsic_value =
            eval_swing_intrinsic_inner(spec, &fwds, indexed_fwds.as_deref(), &lattice);
        let m_len = spec.decision_times.len();
        if is_deterministic_shortcut(model, spec.decision_times[m_len - 1]) {
            return Ok(Swing2fLsmcReport {
                primal_lower: intrinsic_value,
                primal_std_error: T::zero(),
                dual_upper: intrinsic_value,
                dual_std_error: T::zero(),
                duality_gap: T::zero(),
                intrinsic_value,
                extrinsic_value: T::zero(),
            });
        }

        let contract = SwingLsmcContract {
            model,
            model_f: model.map_real(|x| x.val()),
            curve,
            curve_f: CommodityFuturesCurve {
                times: curve.times.iter().map(|x| x.val()).collect(),
                log_base_forwards: curve.log_base_forwards.iter().map(|x| x.val()).collect(),
                seasonal: SeasonalParams {
                    a1: curve.seasonal.a1.val(),
                    b1: curve.seasonal.b1.val(),
                    a2: curve.seasonal.a2.val(),
                    b2: curve.seasonal.b2.val(),
                },
            },
            spec,
            spec_f: spec.map_real(|x| x.val()),
            indexed_fwds: indexed_fwds.as_deref(),
            indexed_fwds_f: indexed_fwds
                .as_ref()
                .map(|v| v.iter().map(|x| x.val()).collect()),
            lattice: &lattice,
            m_len,
        };
        let (primal_lower, primal_std_error, dual_upper, dual_std_error, duality_gap) =
            run_lsmc_rogers_2f(
                model,
                &fwds,
                &spec.decision_times,
                spec.discount_rate,
                config,
                &contract,
                "non-finite LSMC swing report",
            )?;
        let extrinsic_value = primal_lower - intrinsic_value;
        ensure_all_finite(
            &[intrinsic_value, extrinsic_value],
            "non-finite LSMC swing report",
        )?;
        Ok(Swing2fLsmcReport {
            primal_lower,
            primal_std_error,
            dual_upper,
            dual_std_error,
            duality_gap,
            intrinsic_value,
            extrinsic_value,
        })
    })
}

// ============================================================================
// 6. CalibratedSchwartzSmith2F + IftSystemSensitivity Pullback Helpers
// ============================================================================

/// Generic IFT pullback mapping [`CalibratedSchwartzSmith2F`] quote sensitivities into any
/// `<Dual<6>>` 2F storage or swing valuation via [`ql_ad::IftSystemSensitivity::vjp`].
pub fn calibrated_schwartz_smith_ift_pullback<F>(
    calibrated: &CalibratedSchwartzSmith2F,
    pillar_times: &[f64],
    pricer: F,
) -> Res<CalibratedQuoteSensitivityReport>
where
    F: FnOnce(&SchwartzSmith2fParams<Dual<6>>, &CommodityFuturesCurve<Dual<6>>) -> Res<Dual<6>>,
{
    if pillar_times.is_empty() || pillar_times.iter().any(|t| !t.is_finite() || *t < 0.0) {
        return Err(StorageSwing2fError::InvalidInput(
            "pillar_times must be non-empty, finite, and >= 0",
        ));
    }
    let mut times = pillar_times.to_vec();
    times.sort_by(f64::total_cmp);
    times.dedup_by(|a, b| (*a - *b).abs() <= 1e-13);

    let m = calibrated.model;
    let ss_dual = SchwartzSmith2F {
        chi0: Dual::<6>::variable(m.chi0, 0),
        xi0: Dual::<6>::variable(m.xi0, 1),
        kappa: Dual::<6>::variable(m.kappa, 2),
        sigma_chi: Dual::<6>::variable(m.sigma_chi, 3),
        mu_xi: Dual::<6>::from_value(m.mu_xi),
        sigma_xi: Dual::<6>::variable(m.sigma_xi, 4),
        rho: Dual::<6>::variable(m.rho, 5),
    };
    let params_dual = SchwartzSmith2fParams::from_schwartz_smith(&ss_dual);
    params_dual.validate()?;
    let s = &calibrated.sensitivity;
    let expected_quotes = calibrated.market_futures.len() + calibrated.market_variances.len();
    if s.j_theta.nrows() != 6
        || s.j_theta.ncols() != 6
        || s.j_q.nrows() != 6
        || s.j_q.ncols() != expected_quotes
        || s.lu_t.lu_internal().shape() != (6, 6)
    {
        return Err(StorageSwing2fError::InvalidInput(
            "calibrated sensitivity Jacobians/LU must match 6x6 (j_theta, lu_t) and 6xM (j_q)",
        ));
    }
    if s.j_theta.iter().any(|x| !x.is_finite())
        || s.j_q.iter().any(|x| !x.is_finite())
        || s.lu_t.lu_internal().iter().any(|x| !x.is_finite())
    {
        return Err(StorageSwing2fError::NumericalFailure(
            "non-finite calibrated sensitivity Jacobian or LU factor",
        ));
    }

    let mut dual_times = Vec::with_capacity(times.len());
    let mut dual_fwds = Vec::with_capacity(times.len());
    for &t in &times {
        let td = Dual::<6>::from_f64(t);
        let fd = ss_dual.futures_price(td);
        if !fd.all_lanes_finite() || fd.val() <= 0.0 || !fd.ln().all_lanes_finite() {
            return Err(StorageSwing2fError::NumericalFailure(
                "non-positive calibrated futures curve",
            ));
        }
        dual_times.push(td);
        dual_fwds.push(fd);
    }
    let z = Dual::<6>::zero();
    let curve_dual = CommodityFuturesCurve::from_futures_pillars(
        dual_times,
        &dual_fwds,
        SeasonalParams {
            a1: z,
            b1: z,
            a2: z,
            b2: z,
        },
    );
    let val_dual = ensure_finite(
        pricer(&params_dual, &curve_dual)?,
        "non-finite calibrated valuation",
    )?;
    let model_param_grad = val_dual.d;
    let quote_deltas = calibrated.sensitivity.vjp(&model_param_grad);
    if quote_deltas.iter().any(|x| !x.is_finite()) {
        return Err(StorageSwing2fError::NumericalFailure(
            "non-finite IFT quote sensitivities",
        ));
    }
    let n_fut = calibrated.market_futures.len().min(quote_deltas.len());
    Ok(CalibratedQuoteSensitivityReport {
        value: val_dual.val,
        model_param_grad,
        futures_quote_deltas: quote_deltas[..n_fut].to_vec(),
        variance_quote_deltas: quote_deltas[n_fut..].to_vec(),
        quote_deltas,
    })
}

fn swing_pillar_times<T: Real>(spec: &Swing2fSpec<T>) -> Vec<f64> {
    let mut times = spec.decision_times.clone();
    if let SwingStrike::IndexedForward { tenor_offset, .. } = spec.strike {
        times.extend(spec.decision_times.iter().map(|&t| t + tenor_offset));
    }
    times
}

pub fn price_calibrated_storage_2f_pde_with_quote_risk(
    calibrated: &CalibratedSchwartzSmith2F,
    spec: &Storage2fSpec<f64>,
    config: &Pde2fConfig,
) -> Res<CalibratedQuoteSensitivityReport> {
    spec.validate()?;
    config.validate()?;
    let spec_d = spec.map_real(Dual::<6>::from_value);
    calibrated_schwartz_smith_ift_pullback(calibrated, &spec.decision_times, |p, c| {
        Ok(price_storage_2f_pde(p, c, &spec_d, config)?.total_value)
    })
}

pub fn price_calibrated_swing_2f_pde_with_quote_risk(
    calibrated: &CalibratedSchwartzSmith2F,
    spec: &Swing2fSpec<f64>,
    config: &Pde2fConfig,
) -> Res<CalibratedQuoteSensitivityReport> {
    spec.validate()?;
    config.validate()?;
    let spec_d = spec.map_real(Dual::<6>::from_value);
    calibrated_schwartz_smith_ift_pullback(calibrated, &swing_pillar_times(spec), |p, c| {
        Ok(price_swing_2f_pde(p, c, &spec_d, config)?.total_value)
    })
}

pub fn price_calibrated_storage_2f_lsmc_with_quote_risk(
    calibrated: &CalibratedSchwartzSmith2F,
    spec: &Storage2fSpec<f64>,
    config: &Lsmc2fConfig,
) -> Res<CalibratedQuoteSensitivityReport> {
    spec.validate()?;
    config.validate()?;
    let spec_d = spec.map_real(Dual::<6>::from_value);
    calibrated_schwartz_smith_ift_pullback(calibrated, &spec.decision_times, |p, c| {
        Ok(price_storage_2f_lsmc(p, c, &spec_d, config)?.primal_lower)
    })
}

pub fn price_calibrated_swing_2f_lsmc_with_quote_risk(
    calibrated: &CalibratedSchwartzSmith2F,
    spec: &Swing2fSpec<f64>,
    config: &Lsmc2fConfig,
) -> Res<CalibratedQuoteSensitivityReport> {
    spec.validate()?;
    config.validate()?;
    let spec_d = spec.map_real(Dual::<6>::from_value);
    calibrated_schwartz_smith_ift_pullback(calibrated, &swing_pillar_times(spec), |p, c| {
        Ok(price_swing_2f_lsmc(p, c, &spec_d, config)?.primal_lower)
    })
}
