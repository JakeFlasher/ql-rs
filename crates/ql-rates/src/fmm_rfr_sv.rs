//! Multi-Curve Lyashenko--Mercurio (2019) / Lopez-Salas Stochastic-Volatility RFR
//! Forward Market Model (FMM) over generic `<T: Real>` (`f64`, `Dual`, `Dual2`, `TapeVar`).
//!
//! # Mathematical Overview
//!
//! On a tenor grid `0 <= T_0 < T_1 < ... < T_M` with accruals `tau_k = T_{k+1} - T_k > 0`
//! (`k = 0..M`) and next-reset node index `eta(t) = min { j >= 1 : T_j >= t }`:
//!
//! - **Backward-looking OIS forward rate `R_k(t)`** (`[T_k, T_{k+1}]`): decay `gamma_k(t) = 1`
//!   (`t <= T_k`), `((T_{k+1} - t) / tau_k)^{q_k}` (`t in (T_k, T_{k+1})`), `0` (`t >= T_{k+1}`).
//!   The forward-looking rate is `F_k^d(t) = R_k(min(t, T_k))`; the compounded in-arrears fixing
//!   is `R_k(T_{k+1})`.
//! - **Extended OIS ZCBs** (`P^d(t, T) = B_d(t) / B_d(T)` for `t > T`):
//!   `P^d(T_m, T_j) = prod_{k=m}^{j-1} (1 + tau_k R_k(T_m))^{-1}` (`j > m`), `1` (`j == m`),
//!   `prod_{k=j}^{m-1} (1 + tau_k R_k(T_{k+1}))` (`j < m`).
//! - **Multi-curve IBOR/term rate `L_k(t)`**: initialized from `P^f(0, .)`, fixing at `T_k`
//!   with `gamma_k^L(t) = 1_{t < T_k}`, exact `Q^{T_{k+1}}`-martingale under OIS discounting,
//!   with arbitrary OIS/IBOR basis spread `S_k(t) = L_k(t) - R_k(t)`.
//! - **Displaced loadings & stochastic variance**: `phi_k^R(R) = sigma_k^R (R + d_k^R)`,
//!   `phi_k^L(L) = sigma_k^L (L + d_k^L)`, driven by [`FmmSvDynamics::HestonCir`] or
//!   [`FmmSvDynamics::DisplacedSabr`] under the OIS spot measure `Q`, with Girsanov measure
//!   changes depending solely on OIS bond ratios.

use crate::capfloor::RatesError;
use crate::market_model::{accrual_factor, correlation_min_eigenvalue};
use crate::rfr::{
    EffectiveSabrParams, RfrRateType, rfr_effective_variance_time, willems_backward_sabr_params,
};
use crate::smile_calibration::{Calibration, PriceJet};
use crate::sv_cheyette::{ProjectedHeston, ProjectedSegment, cir_exp_mean_gamma2};
use nalgebra::{DMatrix, SymmetricEigen};
use ql_ad::{Dual, Dual2, IftSystemSensitivity, Real, TapeScope};
use ql_curves::{YieldTermStructure, discount_growth};
use ql_math::PhiloxRng;
use ql_math::ou_moments::{
    decay_moment2, decay_ratio, exponential_moments, mean_reverting_average,
};
use ql_math::quadrature::gauss_legendre;
use ql_math::sample_moments::{AntitheticMean, MonteCarloMoments};
use ql_vol::AdSabrSmile;
use ql_vol::black76_with_difference;
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::rc::Rc;

type Jet1<T> = ql_ad::Jet1<T>;

const CORR_TOL: f64 = 1e-10;
const ACCRUAL_RICCATI_SUBSTEPS: usize = 8;

#[inline]
fn invalid(msg: impl Into<String>) -> RatesError {
    RatesError::InvalidInput(msg.into())
}

fn validate_tenors(tenors: &[f64]) -> Result<(), RatesError> {
    if tenors.len() < 2
        || tenors.iter().any(|t| !t.is_finite())
        || tenors[0] < 0.0
        || tenors.windows(2).any(|w| w[1] <= w[0])
    {
        return Err(invalid("invalid tenor_times grid"));
    }
    Ok(())
}

fn curve_df<T: Real, C: YieldTermStructure<T> + ?Sized>(c: &C, t: f64) -> Result<T, RatesError> {
    let d = if t <= 0.0 {
        T::one()
    } else {
        c.discount_factor(t)
    };
    if !d.all_lanes_finite() || d.val() <= 0.0 {
        return Err(invalid("non-positive or non-finite curve discount factor"));
    }
    Ok(d)
}

#[inline]
fn is_pos_finite<T: Real>(x: T) -> bool {
    x.all_lanes_finite() && x.val() > 0.0
}

#[inline]
fn map_slice<A: Copy, B>(xs: &[A], f: fn(A) -> B) -> Vec<B> {
    xs.iter().copied().map(f).collect()
}

// ===========================================================================
// 1. Core Model Types, Correlation Validation & Extended OIS Bond Algebra
// ===========================================================================

/// Stochastic variance / volatility dynamics under the OIS spot measure `Q`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum FmmSvDynamics<T: Real = f64> {
    /// CIR variance `dV_t = kappa_v * (theta_v - V_t) dt + xi_v * sqrt(V_t) dW_t^V`.
    HestonCir {
        v0: T,
        kappa_v: T,
        theta_v: T,
        xi_v: T,
    },
    /// Log-normal SABR volatility scaling `d alpha_t = nu * alpha_t dW_t^V` (`alpha_0 = 1`).
    DisplacedSabr { nu: T },
}

/// Pricing / simulation probability measure.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum FmmMeasure {
    /// OIS terminal forward measure `Q^{T_M}` with numeraire `P^d(t, T_M)`.
    Terminal,
    /// OIS spot / bank-account measure `Q` with numeraire `B_d(t)`.
    Spot,
}

/// Caplet underlying rate convention.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum FmmCapletKind {
    /// OIS / RFR caplet (forward-looking at `T_k` or compounded in-arrears at `T_{k+1}`).
    Ois(RfrRateType),
    /// Multi-curve IBOR/term caplet fixing at `T_k` and discounted on the OIS curve at `T_{k+1}`.
    Ibor,
}

/// Swaption underlying swap convention.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum FmmSwaptionKind {
    /// OIS / RFR swaption (pre-start `BackwardLooking` equals `ForwardLooking` identically).
    Ois(RfrRateType),
    /// Multi-curve IBOR swap discounted on the OIS curve.
    Ibor,
}

/// Multi-curve stochastic-volatility RFR Forward Market Model (Lyashenko--Mercurio / Lopez-Salas).
///
/// The `(2M + 1) x (2M + 1)` correlation matrix is stored row-major in order
/// `[V, R_0, ..., R_{M-1}, L_0, ..., L_{M-1}]`.
#[derive(Clone, Debug, PartialEq)]
pub struct FmmRfrSvModel<T: Real = f64> {
    pub tenor_times: Vec<f64>,
    pub initial_df_t0: T,
    pub initial_ois_forwards: Vec<T>,
    pub initial_ibor_forwards: Vec<T>,
    pub ois_displacements: Vec<T>,
    pub ibor_displacements: Vec<T>,
    pub ois_vols: Vec<T>,
    pub ibor_vols: Vec<T>,
    pub decay_exponents: Vec<f64>,
    pub dynamics: FmmSvDynamics<T>,
    pub correlation: Vec<T>,
}

/// Builds a validated `(2M + 1) x (2M + 1)` PSD correlation matrix in order
/// `[V, R_0..R_{M-1}, L_0..L_{M-1}]`.
pub fn build_fmm_correlation_matrix<T: Real>(
    tenor_times: &[f64],
    ois_corr_decay: f64,
    ois_corr_floor: f64,
    ois_ibor_corr: f64,
    rho_rv: &[T],
    rho_lv: &[T],
) -> Result<Vec<T>, RatesError> {
    TapeScope::rollback_on_err(|| {
        validate_tenors(tenor_times)?;
        let m = tenor_times.len() - 1;
        if rho_rv.len() != m
            || rho_lv.len() != m
            || !ois_corr_decay.is_finite()
            || ois_corr_decay < 0.0
            || !ois_corr_floor.is_finite()
            || !(0.0..=1.0).contains(&ois_corr_floor)
            || !ois_ibor_corr.is_finite()
            || !(-1.0..=1.0).contains(&ois_ibor_corr)
        {
            return Err(invalid("invalid parametric FMM correlation inputs"));
        }
        let dim = 2 * m + 1;
        let mut corr = vec![T::zero(); dim * dim];
        corr[0] = T::one();
        for i in 0..m {
            corr[1 + i] = rho_rv[i];
            corr[(1 + i) * dim] = rho_rv[i];
            corr[1 + m + i] = rho_lv[i];
            corr[(1 + m + i) * dim] = rho_lv[i];
            for j in 0..m {
                let c_rr = if i == j {
                    1.0
                } else {
                    ois_corr_floor
                        + (1.0 - ois_corr_floor)
                            * (-ois_corr_decay * (tenor_times[i] - tenor_times[j]).abs()).exp()
                };
                let c_rl = ois_ibor_corr * c_rr;
                corr[(1 + i) * dim + (1 + j)] = T::from_f64(c_rr);
                corr[(1 + m + i) * dim + (1 + m + j)] = T::from_f64(c_rr);
                corr[(1 + i) * dim + (1 + m + j)] = T::from_f64(c_rl);
                corr[(1 + m + i) * dim + (1 + j)] = T::from_f64(c_rl);
            }
        }
        validate_correlation_matrix(&corr, dim)?;
        Ok(corr)
    })
}

/// Validates that `corr` is a finite, symmetric, unit-diagonal, PSD `dim x dim` matrix.
pub fn validate_correlation_matrix<T: Real>(corr: &[T], dim: usize) -> Result<(), RatesError> {
    if dim == 0 || dim.checked_mul(dim) != Some(corr.len()) {
        return Err(invalid("correlation matrix dimension mismatch"));
    }
    correlation_min_eigenvalue(dim, CORR_TOL, |i, j| corr[i * dim + j])
        .map(|_| ())
        .map_err(invalid)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SwapLeg {
    Ois,
    Ibor,
    Basis,
}

impl<T: Real> FmmRfrSvModel<T> {
    /// Constructs a validated multi-curve SV-FMM from OIS discounting and IBOR forwarding curves.
    #[allow(clippy::too_many_arguments)]
    pub fn from_curves<D, F>(
        tenor_times: Vec<f64>,
        ois_curve: &D,
        ibor_curve: &F,
        ois_displacements: Vec<T>,
        ibor_displacements: Vec<T>,
        ois_vols: Vec<T>,
        ibor_vols: Vec<T>,
        decay_exponents: Vec<f64>,
        dynamics: FmmSvDynamics<T>,
        correlation: Vec<T>,
    ) -> Result<Self, RatesError>
    where
        D: YieldTermStructure<T> + ?Sized,
        F: YieldTermStructure<T> + ?Sized,
    {
        TapeScope::rollback_on_err(|| {
            validate_tenors(&tenor_times)?;
            let m = tenor_times.len() - 1;
            let t0 = tenor_times[0];
            let (mut pd, mut pf) = (curve_df(ois_curve, t0)?, curve_df(ibor_curve, t0)?);
            let df_t0 = pd;
            let (mut r0, mut l0) = (Vec::with_capacity(m), Vec::with_capacity(m));
            for w in tenor_times.windows(2) {
                let (pd1, pf1, tau) = (
                    curve_df(ois_curve, w[1])?,
                    curve_df(ibor_curve, w[1])?,
                    w[1] - w[0],
                );
                r0.push(discount_growth(ois_curve, w[0], pd, w[1], pd1) / tau);
                l0.push(discount_growth(ibor_curve, w[0], pf, w[1], pf1) / tau);
                (pd, pf) = (pd1, pf1);
            }
            let model = Self {
                tenor_times,
                initial_df_t0: df_t0,
                initial_ois_forwards: r0,
                initial_ibor_forwards: l0,
                ois_displacements,
                ibor_displacements,
                ois_vols,
                ibor_vols,
                decay_exponents,
                dynamics,
                correlation,
            };
            model.validate()?;
            Ok(model)
        })
    }

    #[inline]
    pub fn num_periods(&self) -> usize {
        self.tenor_times.len().saturating_sub(1)
    }

    #[inline]
    pub fn tau(&self, period_idx: usize) -> f64 {
        self.tenor_times[period_idx + 1] - self.tenor_times[period_idx]
    }

    /// Next-reset node index `eta(t) = min { j >= 1 : T_j >= t }` (clamped to `M`).
    #[inline]
    pub fn eta_index(&self, t: f64) -> usize {
        let m = self.num_periods();
        (1..=m).find(|&j| self.tenor_times[j] >= t).unwrap_or(m)
    }

    /// Backward-looking OIS accrual decay `gamma_k(t)` for 0-based period `period_idx`.
    #[inline]
    pub fn decay_gamma(&self, period_idx: usize, t: f64) -> f64 {
        let (t0, t1) = (
            self.tenor_times[period_idx],
            self.tenor_times[period_idx + 1],
        );
        if t <= t0 {
            1.0
        } else if t >= t1 {
            0.0
        } else {
            gamma_at(t0, t1, t, self.decay_exponents[period_idx])
        }
    }

    /// Multi-curve IBOR/term fixing indicator `gamma_k^L(t) = 1_{t < T_k}`.
    #[inline]
    pub fn ibor_decay_gamma(&self, period_idx: usize, t: f64) -> f64 {
        if t < self.tenor_times[period_idx] {
            1.0
        } else {
            0.0
        }
    }

    #[inline]
    pub fn corr(&self, i: usize, j: usize) -> T {
        self.correlation[i * (2 * self.num_periods() + 1) + j]
    }
    #[inline]
    pub fn corr_rv(&self, k: usize) -> T {
        self.corr(0, 1 + k)
    }
    #[inline]
    pub fn corr_lv(&self, k: usize) -> T {
        self.corr(0, 1 + self.num_periods() + k)
    }
    #[inline]
    pub fn corr_rr(&self, i: usize, j: usize) -> T {
        self.corr(1 + i, 1 + j)
    }
    #[inline]
    pub fn corr_lr(&self, i: usize, j: usize) -> T {
        self.corr(1 + self.num_periods() + i, 1 + j)
    }
    #[inline]
    pub fn corr_ll(&self, i: usize, j: usize) -> T {
        let m = self.num_periods();
        self.corr(1 + m + i, 1 + m + j)
    }

    /// Validates all tenor, curve, displacement, volatility, stochastic-vol, and PSD inputs.
    pub fn validate(&self) -> Result<(), RatesError> {
        TapeScope::rollback_on_err(|| self.validate_inner())
    }

    fn valid_swaption_interval(&self, start: usize, end: usize, exercise: f64) -> bool {
        start < end
            && end <= self.num_periods()
            && exercise > 0.
            && exercise <= self.tenor_times[start]
    }

    fn validate_inner(&self) -> Result<(), RatesError> {
        validate_tenors(&self.tenor_times)?;
        let m = self.num_periods();
        let lens = [
            self.initial_ois_forwards.len(),
            self.initial_ibor_forwards.len(),
            self.ois_displacements.len(),
            self.ibor_displacements.len(),
            self.ois_vols.len(),
            self.ibor_vols.len(),
            self.decay_exponents.len(),
        ];
        if lens.iter().any(|&n| n != m) || !is_pos_finite(self.initial_df_t0) {
            return Err(invalid("FmmRfrSvModel length or initial_df_t0 invalid"));
        }
        for k in 0..m {
            let (r, l, dr, dl, vr, vl) = (
                self.initial_ois_forwards[k],
                self.initial_ibor_forwards[k],
                self.ois_displacements[k],
                self.ibor_displacements[k],
                self.ois_vols[k],
                self.ibor_vols[k],
            );
            let q = self.decay_exponents[k];
            if [r, l, dr, dl, vr, vl].iter().any(|v| !v.all_lanes_finite())
                || !q.is_finite()
                || q < 0.0
                || !is_pos_finite(r.val().mul_add(self.tau(k), 1.))
                || 1.0 - self.tau(k) * dr.val() < 0.0
                || !is_pos_finite(r.val() + dr.val())
                || !is_pos_finite(l.val() + dl.val())
                || vr.val() < 0.0
                || vl.val() < 0.0
            {
                return Err(invalid("invalid forward, displacement, vol, or decay"));
            }
        }
        match self.dynamics {
            FmmSvDynamics::HestonCir {
                v0,
                kappa_v: kv,
                theta_v: tv,
                xi_v: xi,
            } if !is_pos_finite(v0)
                || !is_pos_finite(tv)
                || !kv.all_lanes_finite()
                || kv.val() < 0.0
                || !xi.all_lanes_finite()
                || xi.val() < 0.0 =>
            {
                return Err(invalid("invalid HestonCir parameters"));
            }
            FmmSvDynamics::DisplacedSabr { nu } if !nu.all_lanes_finite() || nu.val() < 0.0 => {
                return Err(invalid("invalid DisplacedSabr vol-of-vol nu"));
            }
            _ => {}
        }
        let dim = m
            .checked_mul(2)
            .and_then(|v| v.checked_add(1))
            .ok_or_else(|| invalid("FmmRfrSvModel dimension overflow"))?;
        validate_correlation_matrix(&self.correlation, dim)
    }

    /// Initial OIS discount factor `P^d(0, T_{node})` for `node in 0..=M`.
    pub fn initial_ois_df(&self, node: usize) -> Result<T, RatesError> {
        TapeScope::rollback_on_err(|| {
            validate_tenors(&self.tenor_times)?;
            if node > self.num_periods()
                || self.initial_ois_forwards.len() < node
                || !is_pos_finite(self.initial_df_t0)
            {
                return Err(invalid("invalid tenor node or initial_df_t0"));
            }
            let mut df = self.initial_df_t0;
            for k in 0..node {
                let f = accrual_factor(self.initial_ois_forwards[k], self.tau(k));
                if !is_pos_finite(f) {
                    return Err(invalid("non-positive OIS compounding factor"));
                }
                df /= f;
            }
            is_pos_finite(df)
                .then_some(df)
                .ok_or_else(|| invalid("invalid OIS discount factor"))
        })
    }

    /// Initial OIS/IBOR basis spread `S_k(0) = L_k(0) - R_k(0)`.
    pub fn initial_basis_spread(&self, period_idx: usize) -> Result<T, RatesError> {
        TapeScope::rollback_on_err(|| {
            if period_idx >= self.num_periods()
                || period_idx >= self.initial_ois_forwards.len()
                || period_idx >= self.initial_ibor_forwards.len()
            {
                return Err(invalid("period_idx out of bounds"));
            }
            let s = self.initial_ibor_forwards[period_idx] - self.initial_ois_forwards[period_idx];
            if !s.all_lanes_finite() {
                return Err(invalid("non-finite initial basis spread"));
            }
            Ok(s)
        })
    }

    /// Extended OIS zero-coupon bond `P^d(T_{obs_node}, T_{mat_node})` for `obs_node, mat_node in 0..=M`.
    pub fn extended_ois_bond(
        &self,
        state_r: &[T],
        obs_node: usize,
        mat_node: usize,
    ) -> Result<T, RatesError> {
        TapeScope::rollback_on_err(|| {
            validate_tenors(&self.tenor_times)?;
            let m = self.num_periods();
            if state_r.len() != m || obs_node > m || mat_node > m {
                return Err(invalid("invalid state_r or nodes in extended_ois_bond"));
            }
            let (lo, hi, inv) = if mat_node > obs_node {
                (obs_node, mat_node, true)
            } else {
                (mat_node, obs_node, false)
            };
            let mut prod = T::one();
            for (k, &rk) in state_r.iter().enumerate().take(hi).skip(lo) {
                let f = accrual_factor(rk, self.tau(k));
                if !is_pos_finite(f) {
                    return Err(invalid("non-positive bond compounding factor"));
                }
                if inv {
                    prod /= f;
                } else {
                    prod *= f;
                }
            }
            is_pos_finite(prod)
                .then_some(prod)
                .ok_or_else(|| invalid("invalid extended OIS bond"))
        })
    }

    /// Discrete OIS bank account `B_d(T_{node}) = P^d(0, T_0)^{-1} prod_{k=0}^{node-1} (1 + tau_k R_k)`.
    pub fn ois_bank_account_at_node(&self, state_r: &[T], node: usize) -> Result<T, RatesError> {
        TapeScope::rollback_on_err(|| {
            if !is_pos_finite(self.initial_df_t0) {
                return Err(invalid("invalid initial_df_t0"));
            }
            let value = self.extended_ois_bond(state_r, node, 0)? / self.initial_df_t0;
            is_pos_finite(value)
                .then_some(value)
                .ok_or_else(|| invalid("invalid OIS bank account"))
        })
    }

    fn par_swap_inner(
        &self,
        start_idx: usize,
        end_idx: usize,
        leg: SwapLeg,
    ) -> Result<(T, T), RatesError> {
        TapeScope::rollback_on_err(|| {
            if start_idx >= end_idx
                || end_idx > self.num_periods()
                || self.initial_ois_forwards.len() < end_idx
                || (leg != SwapLeg::Ois && self.initial_ibor_forwards.len() < end_idx)
            {
                return Err(invalid("invalid swap period bounds [start_idx, end_idx]"));
            }
            let mut df = self.initial_ois_df(start_idx)?;
            // Weight the actual coupons. A telescoped discount difference
            // can be zero even when every floating coupon is positive.
            let coupon = |k: usize| match leg {
                SwapLeg::Ois => self.initial_ois_forwards[k],
                SwapLeg::Ibor => self.initial_ibor_forwards[k],
                SwapLeg::Basis => self.initial_ibor_forwards[k] - self.initial_ois_forwards[k],
            };
            // Center on the first coupon so a flat leg has no discount risk.
            let first = coupon(start_idx);
            let (mut ann, mut pv) = (T::zero(), T::zero());
            for k in start_idx..end_idx {
                let tau = self.tau(k);
                let f = accrual_factor(self.initial_ois_forwards[k], tau);
                if !is_pos_finite(f) {
                    return Err(invalid("non-positive OIS compounding factor"));
                }
                df /= f;
                let weight = df * tau;
                ann += weight;
                if k > start_idx {
                    pv += weight * (coupon(k) - first);
                }
            }
            let par = if end_idx - start_idx == 1 {
                first
            } else {
                first + pv / ann
            };
            if !par.all_lanes_finite() || !is_pos_finite(ann) || !is_pos_finite(df) {
                return Err(invalid("invalid swap rate or annuity"));
            }
            Ok((par, ann))
        })
    }

    /// Initial OIS par swap rate `S_{a,b}^{OIS}(0)` and OIS annuity `A_{a,b}(0)`.
    pub fn ois_par_swap_rate_and_annuity(
        &self,
        start_idx: usize,
        end_idx: usize,
    ) -> Result<(T, T), RatesError> {
        self.par_swap_inner(start_idx, end_idx, SwapLeg::Ois)
    }

    /// Initial multi-curve IBOR par swap rate `S_{a,b}^{IBOR}(0)` and OIS annuity `A_{a,b}(0)`.
    pub fn ibor_par_swap_rate_and_annuity(
        &self,
        start_idx: usize,
        end_idx: usize,
    ) -> Result<(T, T), RatesError> {
        self.par_swap_inner(start_idx, end_idx, SwapLeg::Ibor)
    }

    /// Fair OIS/IBOR basis spread `S_{a,b}^{IBOR}(0) - S_{a,b}^{OIS}(0)` over `[T_a, T_b]`.
    pub fn fair_ois_ibor_basis_spread(
        &self,
        start_idx: usize,
        end_idx: usize,
    ) -> Result<T, RatesError> {
        Ok(self.par_swap_inner(start_idx, end_idx, SwapLeg::Basis)?.0)
    }

    // Express the CIR scale and rate loadings in reciprocal binary units.
    // Products sigma sqrt(V) and xi / sqrt(V) are invariant under this change.
    fn variance_units(&self) -> (Cow<'_, Self>, f64) {
        if let FmmSvDynamics::HestonCir {
            v0,
            theta_v,
            kappa_v,
            xi_v,
        } = self.dynamics
        {
            let peak = v0.val().max(theta_v.val());
            if !(1e-4..=1e4).contains(&peak) {
                let unit = 2f64.powi((peak.log2() * 0.5).round() as i32);
                let mut m = self.clone();
                m.dynamics = FmmSvDynamics::HestonCir {
                    v0: v0 / unit / unit,
                    theta_v: theta_v / unit / unit,
                    kappa_v,
                    xi_v: xi_v / unit,
                };
                for vol in m.ois_vols.iter_mut().chain(&mut m.ibor_vols) {
                    *vol = *vol * unit;
                }
                return (Cow::Owned(m), unit);
            }
        }
        (Cow::Borrowed(self), 1.)
    }

    fn has_any_derivative_lanes(&self) -> bool {
        let dyn_ad = match self.dynamics {
            FmmSvDynamics::HestonCir {
                v0,
                kappa_v,
                theta_v,
                xi_v,
            } => [v0, kappa_v, theta_v, xi_v]
                .iter()
                .any(Real::has_nonzero_derivative_lanes),
            FmmSvDynamics::DisplacedSabr { nu } => nu.has_nonzero_derivative_lanes(),
        };
        self.initial_df_t0.has_nonzero_derivative_lanes()
            || dyn_ad
            || [
                &self.initial_ois_forwards,
                &self.initial_ibor_forwards,
                &self.ois_displacements,
                &self.ibor_displacements,
                &self.ois_vols,
                &self.ibor_vols,
                &self.correlation,
            ]
            .iter()
            .any(|s| s.iter().any(Real::has_nonzero_derivative_lanes))
    }

    fn map_scalars<U: Real>(&self, f: fn(T) -> U) -> FmmRfrSvModel<U> {
        let dynamics = match self.dynamics {
            FmmSvDynamics::HestonCir {
                v0,
                kappa_v,
                theta_v,
                xi_v,
            } => FmmSvDynamics::HestonCir {
                v0: f(v0),
                kappa_v: f(kappa_v),
                theta_v: f(theta_v),
                xi_v: f(xi_v),
            },
            FmmSvDynamics::DisplacedSabr { nu } => FmmSvDynamics::DisplacedSabr { nu: f(nu) },
        };
        FmmRfrSvModel {
            tenor_times: self.tenor_times.clone(),
            initial_df_t0: f(self.initial_df_t0),
            initial_ois_forwards: map_slice(&self.initial_ois_forwards, f),
            initial_ibor_forwards: map_slice(&self.initial_ibor_forwards, f),
            ois_displacements: map_slice(&self.ois_displacements, f),
            ibor_displacements: map_slice(&self.ibor_displacements, f),
            ois_vols: map_slice(&self.ois_vols, f),
            ibor_vols: map_slice(&self.ibor_vols, f),
            decay_exponents: self.decay_exponents.clone(),
            dynamics,
            correlation: map_slice(&self.correlation, f),
        }
    }
}

// ===========================================================================
// 2. Accrual Moments, Riccati-Lewis, Willems SABR & Exact Jacobian Swaptions
// ===========================================================================

/// Exact sub-step moments `(mean_gamma, mean_gamma_sq, bridge_std)` of
/// `gamma_k(t) = 1` for `t <= period_start`, `((period_end - t) / tau_k)^{q_k}` on
/// `(period_start, period_end)`, and `0` for `t >= period_end`, averaged over `[t_a, t_b]`.
#[inline]
pub fn accrual_decay_moments(
    period_start: f64,
    period_end: f64,
    q: f64,
    t_a: f64,
    t_b: f64,
) -> (f64, f64, f64) {
    if t_a >= period_end {
        return (0.0, 0.0, 0.0);
    }
    if t_b <= period_start {
        return (1.0, 1.0, 0.0);
    }
    let span = t_b - t_a;
    if span <= 0. {
        let tau = period_end - period_start;
        let u = ((period_end - t_a) / tau).clamp(0.0, 1.0);
        let g = if q <= 0.0 { 1.0 } else { u.powf(q) };
        return (g, g * g, 0.0);
    }
    let l_pre = (t_b.min(period_start) - t_a).max(0.0);
    let in_a = t_a.max(period_start);
    let in_b = t_b.min(period_end);
    let l_in = (in_b - in_a).max(0.0);
    let l_post = (t_b - t_a.max(period_end)).max(0.0);
    let in_moments = |a: f64, b: f64| -> (f64, f64, f64) {
        if q <= 0.0 {
            return (1.0, 1.0, 0.0);
        }
        let tau = period_end - period_start;
        let ua = ((period_end - a) / tau).clamp(0.0, 1.0);
        let ub = ((period_end - b) / tau).clamp(0.0, 1.0);
        let d = ((b - a) / (period_end - a)).min(1.);
        if q == 1. {
            return (
                0.5 * (ua + ub),
                (ua * ua + ua * ub + ub * ub) / 3.,
                (b - a) / tau / 12_f64.sqrt(),
            );
        }
        let log_r = (-d).ln_1p();
        let scale = gamma_at(period_start, period_end, a, q);
        // For U uniform on [1-d,1], E[U^p] = (1-(1-d)^(p+1))/(d(p+1)).
        let mean = |p1: f64| -(log_r * p1).exp_m1() / (d * p1);
        let m1 = mean(q + 1.);
        let m2 = if q <= f64::MAX * 0.5 {
            mean(q * 2. + 1.)
        } else {
            -((log_r * q) * 2.).exp_m1() / (d * q) * 0.5
        };
        let bridge = if d == 1. {
            q * m1 * m2.sqrt()
        } else if d < 0.1 && q * d < 0.1 {
            // Integrate the small change in the power instead of losing
            // the entire bridge to cancellation of two near-unit moments.
            let change = |u: f64| (q * (-u * d).ln_1p()).exp_m1();
            let rule = gauss_legendre(8);
            let avg: f64 = rule.unit_interval().map(|(u, w)| w * change(u)).sum();
            rule.unit_interval()
                .map(|(u, w)| w * (change(u) - avg).powi(2))
                .sum::<f64>()
                .sqrt()
        } else if q < 0.1 {
            // (2q+1) Var[U^q] = (q E[U^q])² - (1-d)((1-(1-d)^q)/d)².
            let a = q * m1;
            let b = -(log_r * q).exp_m1() / d * (1. - d).sqrt();
            (a - b).max(0.).sqrt() * ((a + b) / (2. * q + 1.)).sqrt()
        } else {
            (m2 - m1 * m1).max(0.).sqrt()
        };
        (scale * m1, scale * scale * m2, scale * bridge)
    };
    if l_pre == 0. && l_post == 0. {
        return in_moments(in_a, in_b);
    }
    let (g1_in, g2_in, sd_in) = if l_in > 0. {
        in_moments(in_a, in_b)
    } else {
        (0.0, 0.0, 0.0)
    };
    let g1 = (l_pre + l_in * g1_in) / span;
    let g2 = (l_pre + l_in * g2_in) / span;
    let var = (l_pre * (1. - g1).powi(2)
        + l_in * ((g1_in - g1).powi(2) + sd_in * sd_in)
        + l_post * g1 * g1)
        / span;
    (g1, g2, var.sqrt())
}

fn gamma_at(start: f64, end: f64, t: f64, q: f64) -> f64 {
    let tau = end - start;
    if t - start < tau * 0.5 {
        (q * ((start - t) / tau).ln_1p()).exp()
    } else {
        ((end - t) / tau).powf(q)
    }
}

// Integrals of (1-d u)^q and its square against E[V(t)] dt over a
// normalized accrual step. Center at one for narrow decay intervals.
struct AccrualClock<T: Real> {
    mass: T,
    centered: bool,
    first: T,
    second: T,
}

impl<T: Real> AccrualClock<T> {
    fn new(v: T, theta_v: T, x: T, q: f64, d: f64) -> Self {
        let mass = mean_reverting_average(v, theta_v, x);
        if q == 1. {
            // ∫uⁿ(1-exp(-xu)) du = x (E₀ - Eₙ₊₁)/(n+1), n=1,2.
            let e = exponential_moments(x);
            let moment = |n: usize| {
                let p = (n + 1) as f64;
                if x.val() > 0.5 {
                    theta_v / p + (v - theta_v) * e[n]
                } else {
                    v * e[n] + theta_v * (x * ((e[0] - e[n + 1]) / p))
                }
            };
            return Self {
                mass,
                centered: true,
                first: moment(1) * (-d),
                second: moment(2) * d * d,
            };
        }
        let centered = q * d < 0.25;
        let (mut m1, mut m2) = (T::zero(), T::zero());
        let mut add = |u: f64, tail: f64, w: f64| {
            let log = q * if u * d < 0.5 {
                (-d * u).ln_1p()
            } else {
                ((1. - d) + d * tail).ln()
            };
            let h = if centered { log.exp_m1() } else { log.exp() };
            let weight = cir_level(v, theta_v, x * u) * w;
            m1 += weight * h;
            m2 += weight * (h * h);
        };
        // Resolve the initial transient and smooth fractional powers at maturity.
        let stop = (48. / (q * d)).min(1.);
        let tail = if stop == 1. && d > 0.5 { 0.5 } else { stop };
        let first = tail.min(48. / ((q * d) * 2. + x.val()));
        let second = tail.min(48. / x.val());
        let rule = gauss_legendre(32);
        for (lo, hi) in [(0., first), (first, second), (second, tail)] {
            if hi > lo {
                for (u, w) in rule.unit_interval() {
                    let t = lo + (hi - lo) * u;
                    add(t, 1. - t, w * (hi - lo));
                }
            }
        }
        if tail < stop {
            for (s, w) in rule.unit_interval() {
                let r = s.powi(6) * 0.5;
                add(1. - r, r, w * 3. * s.powi(5));
            }
        }
        Self {
            mass,
            centered,
            first: m1,
            second: m2,
        }
    }

    fn square(&self) -> T {
        if self.centered {
            self.mass + self.first * 2. + self.second
        } else {
            self.second
        }
    }

    fn loadings(&self, gamma: f64) -> (T, T, T) {
        let mu = self.first / self.mass;
        let var = self.second / self.mass - mu * mu;
        let sd = if var.val() > 0. {
            var.sqrt() * gamma
        } else {
            T::zero()
        };
        let mean = if self.centered { mu + 1. } else { mu };
        (mean * gamma, self.square() / self.mass * gamma * gamma, sd)
    }
}

fn cir_level<T: Real>(v: T, theta: T, x: T) -> T {
    v * (-x).exp() - theta * (-x).exp_m1()
}

fn constant_variance<T: Real>(v0: T, theta: T, k: T) -> bool {
    (v0.val() == theta.val()
        && !v0.has_nonzero_derivative_lanes()
        && !theta.has_nonzero_derivative_lanes())
        || (k.val() == 0. && !k.has_nonzero_derivative_lanes())
}

// Match both the variance and its covariance with a constant loading
// using E[V(t)] dt as the clock. This is exact for deterministic CIR
// variance and is a common projection for the Fourier and QE paths.
fn accrual_loadings<T: Real>(model: &FmmRfrSvModel<T>, k: usize, a: f64, b: f64) -> (T, T, T) {
    let (start, end, q) = (
        model.tenor_times[k],
        model.tenor_times[k + 1],
        model.decay_exponents[k],
    );
    if let FmmSvDynamics::HestonCir {
        v0,
        theta_v,
        kappa_v,
        ..
    } = model.dynamics
        && a >= start
        && q > 0.
        && !constant_variance(v0, theta_v, kappa_v)
    {
        let v = cir_level(v0, theta_v, kappa_v * a);
        let d = ((b - a) / (end - a)).min(1.);
        let clock = AccrualClock::new(v, theta_v, kappa_v * (b - a), q, d);
        return clock.loadings(gamma_at(start, end, a, q));
    }
    let (g, g2, sd) = accrual_decay_moments(start, end, q, a, b);
    (T::from_f64(g), T::from_f64(g2), T::from_f64(sd))
}

// Integrate the whole deterministic fixing window directly. Dividing by
// the interval variance and multiplying back can cancel all its curvature.
fn fixed_unit_variance<T: Real>(
    model: &FmmRfrSvModel<T>,
    inp: &RateStripInput<'_, T>,
    v0: T,
    theta: T,
    kappa: T,
) -> T {
    if constant_variance(v0, theta, kappa) {
        return v0 * inp.eff_black_time;
    }
    let plain = |t: f64| mean_reverting_average(v0, theta, kappa * t) * t;
    let Some(k) = inp
        .accrual_period
        .filter(|&k| model.decay_exponents[k] > 0.)
    else {
        return plain(inp.t_end);
    };
    let start = model.tenor_times[k];
    let dt = model.tau(k);
    let v = cir_level(v0, theta, kappa * start);
    let acc = AccrualClock::new(v, theta, kappa * dt, model.decay_exponents[k], 1.);
    plain(start) + acc.square() * dt
}

fn build_piecewise_grid(
    tenors: &[f64],
    t_end: f64,
    accrual_period: Option<usize>,
    n_acc_sub: usize,
) -> Vec<f64> {
    let mut grid = vec![0.0, t_end];
    grid.extend(tenors.iter().copied().filter(|&t| t > 0. && t < t_end));
    if let Some(k) = accrual_period {
        let (t0, t1) = (tenors[k].max(0.0), tenors[k + 1].min(t_end));
        if t1 > t0 && n_acc_sub > 1 {
            let dt = (t1 - t0) / n_acc_sub as f64;
            for step in 1..n_acc_sub {
                grid.push(t0 + step as f64 * dt);
            }
        }
    }
    grid.sort_by(f64::total_cmp);
    grid.dedup();
    grid
}

fn frozen_girsanov_v_sum<T: Real>(
    model: &FmmRfrSvModel<T>,
    t_a: f64,
    t_b: f64,
    max_period_idx: usize,
    tail_weights: Option<&[T]>,
) -> T {
    let first = model.eta_index(0.5 * (t_a + t_b)) - 1;
    let mut sum = T::zero();
    for j in first..=max_period_idx {
        let (bar_g, _, _) = accrual_decay_moments(
            model.tenor_times[j],
            model.tenor_times[j + 1],
            model.decay_exponents[j],
            t_a,
            t_b,
        );
        if bar_g == 0.0 {
            continue;
        }
        let tau = model.tau(j);
        let r = model.initial_ois_forwards[j];
        let ratio = model.ois_vols[j] * (r + model.ois_displacements[j]) * (tau * bar_g)
            / accrual_factor(r, tau);
        sum += tail_weights.map(|w| w[j]).unwrap_or_else(T::one) * ratio * model.corr_rv(j);
    }
    sum
}

#[derive(Copy, Clone)]
struct RateStripInput<'a, T: Real> {
    fwd: T,
    disp: T,
    vol: T,
    rho: T,
    strikes: &'a [T],
    t_end: f64,
    eff_black_time: T,
    accrual_period: Option<usize>,
    girs_max_idx: usize,
    tail_weights: Option<&'a [T]>,
    is_call: bool,
}

fn build_heston_segments<T: Real>(
    model: &FmmRfrSvModel<T>,
    kappa_v: T,
    xi_v: T,
    inp: &RateStripInput<'_, T>,
) -> Vec<ProjectedSegment<T>> {
    if inp.t_end <= 0. {
        return Vec::new();
    }
    build_piecewise_grid(
        &model.tenor_times,
        inp.t_end,
        inp.accrual_period,
        ACCRUAL_RICCATI_SUBSTEPS,
    )
    .windows(2)
    .filter_map(|w| {
        let dt = w[1] - w[0];
        if dt <= 0. {
            return None;
        }
        let (decay_rms, rho) = match inp.accrual_period {
            Some(k) => {
                let (g1, g2, _) = accrual_loadings(model, k, w[0], w[1]);
                if g2.val() <= 0. {
                    (T::zero(), T::zero())
                } else {
                    let rms = g2.sqrt();
                    (rms, inp.rho * (g1 / rms))
                }
            }
            None => (T::one(), inp.rho),
        };
        let rho_clamped = if rho.val() > 1.0 {
            T::one()
        } else if rho.val() < -1.0 {
            -T::one()
        } else {
            rho
        };
        let girs = frozen_girsanov_v_sum(model, w[0], w[1], inp.girs_max_idx, inp.tail_weights);
        Some(ProjectedSegment {
            dt,
            sigma_s: decay_rms,
            rho_sv: rho_clamped,
            tilde_theta_v: kappa_v + xi_v * girs,
        })
    })
    .collect()
}

fn piecewise_expected_unit_variance<T: Real>(
    v0: T,
    kappa_theta: T,
    segments: &[ProjectedSegment<T>],
) -> T {
    let (mut v_cur, mut w_unit) = (v0, T::zero());
    for seg in segments {
        let u = seg.tilde_theta_v * seg.dt;
        let v_avg = v_cur * decay_ratio(u) + kappa_theta * (decay_moment2(u) * seg.dt);
        w_unit += v_avg * (seg.sigma_s * seg.sigma_s * seg.dt);
        v_cur = v_cur * (-u).exp() + kappa_theta * (decay_ratio(u) * seg.dt);
    }
    w_unit
}

// Use (Y-Y0)/(Y0*vol) as the state for displaced rate Y. Its loading
// is decay_rms * (1 + vol * state). This keeps the variance correlation
// in the normal limit and permits shifted contours in the far wings.
fn price_heston_strip<T: Real>(
    inp: &RateStripInput<'_, T>,
    model: &ProjectedHeston<'_, T>,
    w_unit: T,
) -> Result<(Vec<T>, Vec<T>), RatesError> {
    let y0 = inp.fwd + inp.disp;

    if !w_unit.all_lanes_finite() || w_unit.val() < 0. {
        return Err(invalid("invalid expected FMM variance"));
    }
    let sig_tot = if w_unit.val() > 0. {
        inp.vol * w_unit.sqrt()
    } else {
        T::zero()
    };
    let stochastic = (model.epsilon_v.val() > 0. || model.epsilon_v.has_nonzero_derivative_lanes())
        && (sig_tot.val() > 0. || sig_tot.has_nonzero_derivative_lanes());
    let mut black = Vec::with_capacity(inp.strikes.len());
    let mut indices = Vec::new();
    let mut strikes = Vec::new();
    for (i, &strike) in inp.strikes.iter().enumerate() {
        let kd = strike + inp.disp;
        let diff = inp.fwd - strike;
        if kd.val() <= 0. {
            black.push(if inp.is_call { diff } else { T::zero() });
            continue;
        }
        black.push(black76_with_difference(
            y0,
            kd,
            diff,
            sig_tot,
            T::one(),
            inp.is_call,
        ));
        if !stochastic {
            continue;
        }
        let k = if diff.val() == 0. && (inp.vol.val() == 0. || !diff.has_nonzero_derivative_lanes())
        {
            T::zero()
        } else if inp.vol.val() > 0. && (diff.val() / y0.val() / inp.vol.val()).is_finite() {
            ql_math::scaled_math::mul_ratio(-diff / y0, T::one(), inp.vol)
        } else {
            continue;
        };
        indices.push(i);
        strikes.push(k);
    }
    let mut prices = black.clone();
    if !indices.is_empty() {
        let pv = model
            .price_strip::<24>(
                T::zero(),
                inp.vol,
                w_unit,
                &strikes,
                inp.is_call,
                [y0, inp.vol],
            )
            .map_err(invalid)?;
        for (i, price) in indices.into_iter().zip(pv) {
            let k = inp.strikes[i];
            let diff = inp.fwd - k;
            let intrinsic = (if inp.is_call { diff } else { -diff }).max_val(T::zero());
            let upper = if inp.is_call { y0 } else { k + inp.disp };
            prices[i] = if price.val() < intrinsic.val() {
                intrinsic
            } else if price.val() > upper.val() {
                upper
            } else {
                price
            };
        }
    }
    Ok((black, prices))
}

#[inline]
fn shifted_lognormal_sabr_vol<T: Real>(
    forward: T,
    strike: T,
    gap: T,
    expiry: T,
    alpha: T,
    rho: T,
    nu: T,
) -> Result<T, RatesError> {
    let rho = rho
        .max_val(T::from_f64(-1. + 1e-14))
        .min_val(T::from_f64(1. - 1e-14));
    let vol = if alpha.val() == 0. {
        // The shared smile requires positive alpha. Retain the fixed ATM
        // right derivative and validate the Hagan factor at the boundary.
        let corr = T::one()
            + expiry
                * (rho * nu * alpha * 0.25 + (T::from_f64(2.) - rho * rho * 3.) * nu * nu / 24.);
        if !is_pos_finite(corr) {
            return Err(invalid("non-positive SABR Hagan correction"));
        }
        if gap.val() == 0. {
            alpha * corr
        } else {
            T::zero()
        }
    } else {
        AdSabrSmile::try_new(forward, expiry, alpha, T::one(), rho, nu)
            .map_err(|_| invalid("invalid displaced SABR smile"))?
            .vol_with_difference(strike, gap)
    };
    (vol.all_lanes_finite() && vol.val() >= 0.)
        .then_some(vol)
        .ok_or_else(|| invalid("invalid SABR implied volatility"))
}

fn sabr_girsanov_vol_scale<T: Real>(
    model: &FmmRfrSvModel<T>,
    nu: T,
    inp: &RateStripInput<'_, T>,
) -> T {
    if inp.t_end <= 0. || (nu.val() == 0.0 && !nu.has_nonzero_derivative_lanes()) {
        return T::one();
    }
    let (mut log_m, mut num, mut den) = (T::zero(), T::zero(), 0.0);
    for w in build_piecewise_grid(&model.tenor_times, inp.t_end, inp.accrual_period, 8).windows(2) {
        let dt = w[1] - w[0];
        if dt <= 0. {
            continue;
        }
        let g2 = inp
            .accrual_period
            .map(|k| {
                accrual_decay_moments(
                    model.tenor_times[k],
                    model.tenor_times[k + 1],
                    model.decay_exponents[k],
                    w[0],
                    w[1],
                )
                .1
            })
            .unwrap_or(1.0);
        let mu =
            -(nu * frozen_girsanov_v_sum(model, w[0], w[1], inp.girs_max_idx, inp.tail_weights));
        num += ((log_m + mu * (0.5 * dt)) * 2.0).exp() * (g2 * dt);
        den += g2 * dt;
        log_m += mu * dt;
    }
    if den <= 0. {
        T::one()
    } else {
        (num / den).sqrt()
    }
}

/// Analytical strike-strip caplet valuation report.
#[derive(Clone, Debug, PartialEq)]
pub struct FmmCapletStripReport<T: Real = f64> {
    pub prices: Vec<T>,
    pub shifted_black_prices: Vec<T>,
    pub effective_sabr: Option<EffectiveSabrParams<T>>,
}

impl<T: Real> FmmCapletStripReport<T> {
    fn scaled(mut self, notional: T, discount: T, tau: f64) -> Result<Self, RatesError> {
        let factor = (notional.val() * discount.val() * tau)
            .is_normal()
            .then(|| notional * discount * tau);
        for p in self.prices.iter_mut().chain(&mut self.shifted_black_prices) {
            *p = if let Some(s) = factor.filter(Real::all_lanes_finite) {
                s * *p
            } else {
                T::sum_products(&[(
                    ql_ad::ScaledJetCoeff::from_f64(tau),
                    [notional, discount, *p],
                )])
            };
            if !p.all_lanes_finite() {
                return Err(invalid("non-finite FMM option value"));
            }
        }
        Ok(self)
    }
}

/// Shared analytical strike-strip pricer for both caplets and projected swaptions.
fn price_sv_rate_strip<T: Real>(
    model: &FmmRfrSvModel<T>,
    inp: &RateStripInput<'_, T>,
) -> Result<FmmCapletStripReport<T>, RatesError> {
    if inp.t_end <= 0. {
        let intr: Vec<T> = inp
            .strikes
            .iter()
            .map(|&k| {
                (if inp.is_call {
                    inp.fwd - k
                } else {
                    k - inp.fwd
                })
                .max_val(T::zero())
            })
            .collect();
        return Ok(FmmCapletStripReport {
            prices: intr.clone(),
            shifted_black_prices: intr,
            effective_sabr: None,
        });
    }
    let (model, unit) = model.variance_units();
    let model = model.as_ref();
    match model.dynamics {
        FmmSvDynamics::HestonCir {
            v0,
            kappa_v,
            theta_v,
            xi_v,
        } => {
            let scaled;
            let inp = if unit == 1. {
                inp
            } else {
                scaled = RateStripInput {
                    vol: inp.vol * unit,
                    ..*inp
                };
                &scaled
            };
            let (segs, w_unit) = if xi_v.val() == 0. && !xi_v.has_nonzero_derivative_lanes() {
                (
                    Vec::new(),
                    fixed_unit_variance(model, inp, v0, theta_v, kappa_v),
                )
            } else {
                let segs = build_heston_segments(model, kappa_v, xi_v, inp);
                let w = piecewise_expected_unit_variance(v0, kappa_v * theta_v, &segs);
                (segs, w)
            };
            let projected = ProjectedHeston {
                v0,
                theta_v: kappa_v * theta_v,
                epsilon_v: xi_v,
                segments: &segs,
            };
            let (bs_u, sv_u) = price_heston_strip(inp, &projected, w_unit)?;
            Ok(FmmCapletStripReport {
                prices: sv_u,
                shifted_black_prices: bs_u,
                effective_sabr: None,
            })
        }
        FmmSvDynamics::DisplacedSabr { nu } => {
            let a0 = inp.vol * sabr_girsanov_vol_scale(model, nu, inp);
            let (eff_sabr, ah, rh, nh, te) = match inp.accrual_period {
                Some(k) => {
                    let e = willems_backward_sabr_params(
                        T::from_f64(model.tenor_times[k]),
                        T::from_f64(model.tenor_times[k + 1]),
                        a0,
                        T::one(),
                        inp.rho,
                        nu,
                        T::from_f64(model.decay_exponents[k]),
                    );
                    (Some(e), e.alpha_hat, e.rho_hat, e.nu_hat, e.exercise_time)
                }
                None => (None, a0, inp.rho, nu, T::from_f64(inp.t_end)),
            };
            if ![a0, ah, rh, nh, te].iter().all(|v| v.all_lanes_finite())
                || ah.val() < 0.0
                || nh.val() < 0.0
                || te.val() < 0.0
            {
                return Err(invalid(
                    "non-finite or invalid effective DisplacedSabr parameters",
                ));
            }
            let y0 = inp.fwd + inp.disp;
            let (mut bs_p, mut sv_p) = (
                Vec::with_capacity(inp.strikes.len()),
                Vec::with_capacity(inp.strikes.len()),
            );
            for &strike in inp.strikes {
                let (kd, diff) = (strike + inp.disp, inp.fwd - strike);
                let (b, s) = if kd.val() <= 0.0 {
                    let ex = if inp.is_call { diff } else { T::zero() };
                    (ex, ex)
                } else {
                    let sv = shifted_lognormal_sabr_vol(y0, kd, diff, te, ah, rh, nh)?;
                    (
                        black76_with_difference(
                            y0,
                            kd,
                            diff,
                            inp.vol,
                            inp.eff_black_time,
                            inp.is_call,
                        ),
                        black76_with_difference(y0, kd, diff, sv, te, inp.is_call),
                    )
                };
                bs_p.push(b);
                sv_p.push(s);
            }
            Ok(FmmCapletStripReport {
                prices: sv_p,
                shifted_black_prices: bs_p,
                effective_sabr: eff_sabr,
            })
        }
    }
}

/// Caplet / floorlet pricing specification.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct FmmCapletSpec<T: Real = f64> {
    pub period_idx: usize,
    pub kind: FmmCapletKind,
    pub notional: T,
    pub strike: T,
    pub is_caplet: bool,
}

/// Analytical caplet valuation report.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct FmmCapletReport<T: Real = f64> {
    pub price: T,
    pub shifted_black_price: T,
    pub forward_rate: T,
    pub discount_factor: T,
    pub effective_variance_time: T,
    pub effective_sabr: Option<EffectiveSabrParams<T>>,
}

/// Prices a strike strip of OIS (forward-looking or in-arrears) or multi-curve IBOR caplets.
pub fn try_price_fmm_caplet_strip<T: Real>(
    model: &FmmRfrSvModel<T>,
    period_idx: usize,
    kind: FmmCapletKind,
    notional: T,
    strikes: &[T],
    is_caplet: bool,
) -> Result<FmmCapletStripReport<T>, RatesError> {
    TapeScope::rollback_on_err(|| {
        Ok(price_caplet_strip_core(model, period_idx, kind, notional, strikes, is_caplet, true)?.0)
    })
}

fn price_caplet_strip_core<T: Real>(
    model: &FmmRfrSvModel<T>,
    k: usize,
    kind: FmmCapletKind,
    notional: T,
    strikes: &[T],
    is_caplet: bool,
    validate: bool,
) -> Result<(FmmCapletStripReport<T>, T, T, T), RatesError> {
    if validate {
        model.validate()?;
    }
    if k >= model.num_periods()
        || !is_pos_finite(notional)
        || strikes.is_empty()
        || strikes.iter().any(|s| !s.all_lanes_finite())
    {
        return Err(invalid("invalid inputs in try_price_fmm_caplet_strip"));
    }
    let (t0, t1) = (model.tenor_times[k], model.tenor_times[k + 1]);
    let df = model.initial_ois_df(k + 1)?;
    let (fwd, disp, vol, rho, acc_p, t_end, te) = match kind {
        FmmCapletKind::Ois(rt) => {
            let bwd = rt == RfrRateType::BackwardLooking;
            (
                model.initial_ois_forwards[k],
                model.ois_displacements[k],
                model.ois_vols[k],
                model.corr_rv(k),
                bwd.then_some(k),
                if bwd { t1 } else { t0 },
                rfr_effective_variance_time(
                    T::from_f64(t0),
                    T::from_f64(t1),
                    T::from_f64(model.decay_exponents[k]),
                    rt,
                ),
            )
        }
        FmmCapletKind::Ibor => (
            model.initial_ibor_forwards[k],
            model.ibor_displacements[k],
            model.ibor_vols[k],
            model.corr_lv(k),
            None,
            t0,
            T::from_f64(t0),
        ),
    };
    let strip = price_sv_rate_strip(
        model,
        &RateStripInput {
            fwd,
            disp,
            vol,
            rho,
            strikes,
            t_end,
            eff_black_time: te,
            accrual_period: acc_p,
            girs_max_idx: k,
            tail_weights: None,
            is_call: is_caplet,
        },
    )?
    .scaled(notional, df, t1 - t0)?;
    if !te.all_lanes_finite() {
        return Err(invalid("non-finite FMM variance time"));
    }
    Ok((strip, fwd, df, te))
}

/// Prices a single OIS (forward-looking or in-arrears) or multi-curve IBOR caplet/floorlet.
pub fn try_price_fmm_caplet<T: Real>(
    model: &FmmRfrSvModel<T>,
    spec: &FmmCapletSpec<T>,
) -> Result<FmmCapletReport<T>, RatesError> {
    TapeScope::rollback_on_err(|| {
        let (strip, forward_rate, discount_factor, effective_variance_time) =
            price_caplet_strip_core(
                model,
                spec.period_idx,
                spec.kind,
                spec.notional,
                &[spec.strike],
                spec.is_caplet,
                true,
            )?;
        Ok(FmmCapletReport {
            price: strip.prices[0],
            shifted_black_price: strip.shifted_black_prices[0],
            forward_rate,
            discount_factor,
            effective_variance_time,
            effective_sabr: strip.effective_sabr,
        })
    })
}

/// Shifted-lognormal Black76 caplet reference in the deterministic variance limit.
/// Integrates the joint variance and accrual clock, using quadrature for general decay powers.
pub fn try_price_fmm_caplet_black76_limit<T: Real>(
    model: &FmmRfrSvModel<T>,
    spec: &FmmCapletSpec<T>,
) -> Result<T, RatesError> {
    TapeScope::rollback_on_err(|| {
        model.validate()?;
        let mut det = model.clone();
        det.dynamics = match det.dynamics {
            FmmSvDynamics::HestonCir {
                v0,
                kappa_v,
                theta_v,
                ..
            } => FmmSvDynamics::HestonCir {
                v0,
                kappa_v,
                theta_v,
                xi_v: T::zero(),
            },
            FmmSvDynamics::DisplacedSabr { .. } => FmmSvDynamics::DisplacedSabr { nu: T::zero() },
        };
        let (strip, ..) = price_caplet_strip_core(
            &det,
            spec.period_idx,
            spec.kind,
            spec.notional,
            &[spec.strike],
            spec.is_caplet,
            false,
        )?;
        Ok(strip.shifted_black_prices[0])
    })
}

/// Swaption pricing specification (`0 < exercise_time <= T_{start_idx}`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct FmmSwaptionSpec<T: Real = f64> {
    pub start_idx: usize,
    pub end_idx: usize,
    pub exercise_time: f64,
    pub kind: FmmSwaptionKind,
    pub notional: T,
    pub strike: T,
    pub is_payer: bool,
}

/// Rebonato / Andersen--Piterbarg exact Jacobian frozen swaption projection diagnostics.
#[derive(Clone, Debug, PartialEq)]
pub struct FmmSwaptionProjection<T: Real = f64> {
    pub par_swap_rate: T,
    pub annuity: T,
    pub effective_displacement: T,
    pub effective_vol: T,
    pub effective_rho_sv: T,
    pub ois_jacobian_weights: Vec<T>,
    pub ibor_jacobian_weights: Vec<T>,
}

/// Analytical swaption valuation report.
#[derive(Clone, Debug, PartialEq)]
pub struct FmmSwaptionReport<T: Real = f64> {
    pub price: T,
    pub shifted_black_price: T,
    pub projection: FmmSwaptionProjection<T>,
}

fn build_fmm_swaption_projection<T: Real>(
    model: &FmmRfrSvModel<T>,
    start_idx: usize,
    end_idx: usize,
    exercise_time: f64,
    kind: FmmSwaptionKind,
    validate_model: bool,
) -> Result<(FmmSwaptionProjection<T>, Vec<T>), RatesError> {
    if validate_model {
        model.validate()?;
    }
    if !model.valid_swaption_interval(start_idx, end_idx, exercise_time) {
        return Err(invalid("invalid swaption schedule or exercise_time"));
    }
    let (n, is_ibor) = (end_idx - start_idx, kind == FmmSwaptionKind::Ibor);
    let (r0, l0) = (&model.initial_ois_forwards, &model.initial_ibor_forwards);
    let (dr, dl) = (&model.ois_displacements, &model.ibor_displacements);
    let (vr, vl) = (&model.ois_vols, &model.ibor_vols);
    if n == 1 {
        // A one-coupon swap is exactly the underlying rate.
        let k = start_idx;
        let annuity = model.initial_ois_df(end_idx)? * model.tau(k);
        if !is_pos_finite(annuity) {
            return Err(invalid("invalid swaption annuity"));
        }
        let (rate, disp, vol, rho, wr, wl) = if is_ibor {
            (l0[k], dl[k], vl[k], model.corr_lv(k), T::zero(), T::one())
        } else {
            (r0[k], dr[k], vr[k], model.corr_rv(k), T::one(), T::zero())
        };
        return Ok((
            FmmSwaptionProjection {
                par_swap_rate: rate,
                annuity,
                effective_displacement: disp,
                effective_vol: vol,
                effective_rho_sv: rho,
                ois_jacobian_weights: vec![wr],
                ibor_jacobian_weights: vec![wl],
            },
            vec![T::one(); end_idx],
        ));
    }
    let df_start = model.initial_ois_df(start_idx)?;
    let (mut rel_dfs, mut d_cur, mut ann_rel) = (Vec::with_capacity(n), T::one(), T::zero());
    for (k, &rk) in r0.iter().enumerate().take(end_idx).skip(start_idx) {
        d_cur /= accrual_factor(rk, model.tau(k));
        rel_dfs.push(d_cur);
        ann_rel += d_cur * model.tau(k);
    }
    let d_end = d_cur;
    let rates = if is_ibor { l0 } else { r0 };
    let first = rates[start_idx];
    let (mut tail_a, mut tail_l) = (vec![T::zero(); n], vec![T::zero(); n]);
    let (mut acc_a, mut acc_l) = (T::zero(), T::zero());
    for l in (0..n).rev() {
        let w = rel_dfs[l] * model.tau(start_idx + l);
        acc_a += w;
        acc_l += w * (rates[start_idx + l] - first);
        (tail_a[l], tail_l[l]) = (acc_a, acc_l);
    }
    let excess = tail_l[0] / ann_rel;
    let par_swap_rate = first + excess;
    let (mut ds_dr, mut ds_dl) = (vec![T::zero(); n], vec![T::zero(); n]);
    let (mut disp_num, mut disp_den) = (T::zero(), T::zero());
    for l in 0..n {
        let k = start_idx + l;
        let tau = model.tau(k);
        let inv_1pr = T::one() / accrual_factor(r0[k], tau);
        if is_ibor {
            ds_dl[l] = rel_dfs[l] * tau / ann_rel;
            ds_dr[l] = (excess * tail_a[l] - tail_l[l]) * tau * inv_1pr / ann_rel;
            disp_num += ds_dl[l] * dl[k];
            disp_den += ds_dl[l];
        } else {
            ds_dr[l] = (d_end + par_swap_rate * tail_a[l]) * tau * inv_1pr / ann_rel;
            disp_num += ds_dr[l] * dr[k];
            disp_den += ds_dr[l];
        }
    }
    let eff_disp = if disp_den.val().abs() > 1e-14 {
        disp_num / disp_den
    } else {
        T::zero()
    };
    let shifted_s0 = par_swap_rate + eff_disp;
    if !is_pos_finite(shifted_s0) {
        return Err(invalid("shifted par swap rate must be positive"));
    }
    let (mut ois_w, mut ibor_w, mut ois_c, mut ibor_c) = (
        vec![T::zero(); n],
        vec![T::zero(); n],
        vec![T::zero(); n],
        vec![T::zero(); n],
    );
    for l in 0..n {
        let k = start_idx + l;
        ois_w[l] = ds_dr[l] * (r0[k] + dr[k]) / shifted_s0;
        ois_c[l] = ois_w[l] * vr[k];
        if is_ibor {
            ibor_w[l] = ds_dl[l] * (l0[k] + dl[k]) / shifted_s0;
            ibor_c[l] = ibor_w[l] * vl[k];
        }
    }
    let peak = ois_c
        .iter()
        .chain(&ibor_c)
        .map(|w| w.val().abs())
        .fold(0., f64::max);
    let scale = if peak > 0. && !(1e-100..=1e100).contains(&peak) {
        for w in ois_c.iter_mut().chain(&mut ibor_c) {
            *w = *w / peak;
        }
        peak
    } else {
        1.
    };
    let (mut var_s, mut cov_sv) = (T::zero(), T::zero());
    for i in 0..n {
        let ki = start_idx + i;
        cov_sv += ois_c[i] * model.corr_rv(ki)
            + if is_ibor {
                ibor_c[i] * model.corr_lv(ki)
            } else {
                T::zero()
            };
        for j in 0..n {
            let kj = start_idx + j;
            var_s += ois_c[i] * ois_c[j] * model.corr_rr(ki, kj);
            if is_ibor {
                var_s += ibor_c[i] * ibor_c[j] * model.corr_ll(ki, kj)
                    + ibor_c[i] * ois_c[j] * model.corr_lr(ki, kj) * 2.0;
            }
        }
    }
    let refined = if peak > 0. && var_s.val() < f64::EPSILON.sqrt() * (peak / scale).powi(2) {
        let index = |i: usize| 1 + start_idx + i % n + (i / n) * model.num_periods();
        crate::market_model::hedge_deviation(
            if is_ibor { 2 * n } else { n },
            |i| if i < n { ois_c[i] } else { ibor_c[i - n] },
            |i, j| model.corr(index(i), index(j)),
        )
    } else {
        None
    };
    let (eff_vol, single_active_rho) = if let Some(v) = refined {
        (v, None)
    } else if var_s.val() > 0. {
        (var_s.sqrt(), None)
    } else if peak > 0. {
        (T::zero(), None)
    } else {
        let mut active: Option<(T, T, T)> = None;
        let mut count = 0usize;
        for l in 0..n {
            let k = start_idx + l;
            if ois_c[l].has_nonzero_derivative_lanes() {
                count += 1;
                active = Some((ois_c[l], ois_w[l], model.corr_rv(k)));
            }
            if is_ibor && ibor_c[l].has_nonzero_derivative_lanes() {
                count += 1;
                active = Some((ibor_c[l], ibor_w[l], model.corr_lv(k)));
            }
        }
        if count == 1
            && let Some((c, w, r_v)) = active
        {
            if w.val() < 0.0 {
                (-c, Some(-r_v))
            } else {
                (c, Some(r_v))
            }
        } else {
            (T::zero(), None)
        }
    };
    let eff_rho = if let Some(r_v) = single_active_rho {
        r_v
    } else if eff_vol.val() > 0. {
        (cov_sv / eff_vol).max_val(-T::one()).min_val(T::one())
    } else {
        T::zero()
    };
    let eff_vol = eff_vol * scale;
    let mut tail_w = vec![T::one(); end_idx];
    for l in 0..n {
        tail_w[start_idx + l] = tail_a[l] / ann_rel;
    }
    let annuity = df_start * ann_rel;
    if !is_pos_finite(annuity)
        || ![par_swap_rate, eff_disp, eff_vol, eff_rho, var_s, cov_sv]
            .iter()
            .all(Real::all_lanes_finite)
        || !tail_w
            .iter()
            .chain(&ois_w)
            .chain(&ibor_w)
            .all(Real::all_lanes_finite)
    {
        return Err(invalid("invalid swaption projection"));
    }
    Ok((
        FmmSwaptionProjection {
            par_swap_rate,
            annuity,
            effective_displacement: eff_disp,
            effective_vol: eff_vol,
            effective_rho_sv: eff_rho,
            ois_jacobian_weights: ois_w,
            ibor_jacobian_weights: ibor_w,
        },
        tail_w,
    ))
}

/// Analytical strike-strip swaption valuation report.
#[derive(Clone, Debug, PartialEq)]
pub struct FmmSwaptionStripReport<T: Real = f64> {
    pub projection: FmmSwaptionProjection<T>,
    pub prices: Vec<T>,
    pub shifted_black_prices: Vec<T>,
}

/// Computes exact Rebonato / Andersen--Piterbarg swaption projection diagnostics.
pub fn try_project_fmm_swaption<T: Real>(
    model: &FmmRfrSvModel<T>,
    start_idx: usize,
    end_idx: usize,
    exercise_time: f64,
    kind: FmmSwaptionKind,
) -> Result<FmmSwaptionProjection<T>, RatesError> {
    TapeScope::rollback_on_err(|| {
        Ok(build_fmm_swaption_projection(model, start_idx, end_idx, exercise_time, kind, true)?.0)
    })
}

/// Prices a strike strip of OIS RFR or multi-curve IBOR swaptions.
#[allow(clippy::too_many_arguments)]
pub fn try_price_fmm_swaption_strip<T: Real>(
    model: &FmmRfrSvModel<T>,
    start_idx: usize,
    end_idx: usize,
    exercise_time: f64,
    kind: FmmSwaptionKind,
    notional: T,
    strikes: &[T],
    is_payer: bool,
) -> Result<FmmSwaptionStripReport<T>, RatesError> {
    TapeScope::rollback_on_err(|| {
        price_swaption_strip_core(
            model,
            start_idx,
            end_idx,
            exercise_time,
            kind,
            notional,
            strikes,
            is_payer,
            true,
        )
    })
}

#[allow(clippy::too_many_arguments)]
fn price_swaption_strip_core<T: Real>(
    model: &FmmRfrSvModel<T>,
    start_idx: usize,
    end_idx: usize,
    exercise_time: f64,
    kind: FmmSwaptionKind,
    notional: T,
    strikes: &[T],
    is_payer: bool,
    validate: bool,
) -> Result<FmmSwaptionStripReport<T>, RatesError> {
    if validate {
        model.validate()?;
    }
    if !is_pos_finite(notional)
        || strikes.is_empty()
        || strikes.iter().any(|k| !k.all_lanes_finite())
    {
        return Err(invalid(
            "invalid notional or strikes in try_price_fmm_swaption_strip",
        ));
    }
    let (projection, tail_w) =
        build_fmm_swaption_projection(model, start_idx, end_idx, exercise_time, kind, false)?;
    let strip = price_sv_rate_strip(
        model,
        &RateStripInput {
            fwd: projection.par_swap_rate,
            disp: projection.effective_displacement,
            vol: projection.effective_vol,
            rho: projection.effective_rho_sv,
            strikes,
            t_end: exercise_time,
            eff_black_time: T::from_f64(exercise_time),
            accrual_period: None,
            girs_max_idx: end_idx - 1,
            tail_weights: Some(&tail_w),
            is_call: is_payer,
        },
    )?
    .scaled(notional, projection.annuity, 1.)?;
    Ok(FmmSwaptionStripReport {
        projection,
        prices: strip.prices,
        shifted_black_prices: strip.shifted_black_prices,
    })
}

/// Prices a single OIS RFR or multi-curve IBOR swaption.
pub fn try_price_fmm_swaption<T: Real>(
    model: &FmmRfrSvModel<T>,
    spec: &FmmSwaptionSpec<T>,
) -> Result<FmmSwaptionReport<T>, RatesError> {
    TapeScope::rollback_on_err(|| {
        let strip = price_swaption_strip_core(
            model,
            spec.start_idx,
            spec.end_idx,
            spec.exercise_time,
            spec.kind,
            spec.notional,
            &[spec.strike],
            spec.is_payer,
            true,
        )?;
        Ok(FmmSwaptionReport {
            price: strip.prices[0],
            shifted_black_price: strip.shifted_black_prices[0],
            projection: strip.projection,
        })
    })
}

/// Multi-curve OIS/IBOR basis swap specification over `[T_{start_idx}, T_{end_idx}]`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct FmmBasisSwapSpec<T: Real = f64> {
    pub start_idx: usize,
    pub end_idx: usize,
    pub notional: T,
    pub spread: T,
    pub receive_ibor: bool,
    pub ois_rate_type: RfrRateType,
}

/// Analytically prices an OIS/IBOR basis swap under OIS discounting.
pub fn try_price_fmm_basis_swap<T: Real>(
    model: &FmmRfrSvModel<T>,
    spec: &FmmBasisSwapSpec<T>,
) -> Result<T, RatesError> {
    TapeScope::rollback_on_err(|| {
        model.validate()?;
        if !spec.notional.all_lanes_finite()
            || spec.notional.val() <= 0.0
            || !spec.spread.all_lanes_finite()
        {
            return Err(invalid(
                "invalid notional or spread in try_price_fmm_basis_swap",
            ));
        }
        let (fair, ann) = model.par_swap_inner(spec.start_idx, spec.end_idx, SwapLeg::Basis)?;
        let diff = fair - spec.spread;
        let out = T::sum_products(&[(
            ql_ad::ScaledJetCoeff::from_f64(1.),
            [
                spec.notional,
                ann,
                if spec.receive_ibor { diff } else { -diff },
            ],
        )]);
        if !out.all_lanes_finite() {
            return Err(invalid("non-finite basis swap price"));
        }
        Ok(out)
    })
}

// ===========================================================================
// 3. Positivity-Preserving <T: Real> Antithetic Monte Carlo Simulator
// ===========================================================================

/// Monte Carlo configuration for multi-curve SV-FMM simulation.
///
/// Displaced SABR uses a shifted lognormal approximation for step-average
/// variance conditional on the two volatility endpoints. The terminal-measure
/// drift is frozen within a step. The accrual bridge is independent of the
/// variance bridge. Refine the time grid to check discretization error.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct FmmMcConfig {
    pub n_paths: usize,
    pub steps_per_year: usize,
    pub min_steps_per_period: usize,
    pub measure: FmmMeasure,
    /// The original rate, volatility and accrual draws keep their Philox
    /// coordinates. SABR now shares an additional variance draw across rates,
    /// so the same seed gives different values from endpoint averaging.
    pub seed: u64,
    pub psi_critical: f64,
    pub psi_blend_half_width: f64,
}

impl Default for FmmMcConfig {
    fn default() -> Self {
        Self {
            n_paths: 8_192,
            steps_per_year: 16,
            min_steps_per_period: 4,
            measure: FmmMeasure::Terminal,
            seed: 42,
            psi_critical: 1.5,
            psi_blend_half_width: 0.25,
        }
    }
}

impl FmmMcConfig {
    fn validate_and_pairs(&self) -> Result<usize, RatesError> {
        if !(2..=100_000_000).contains(&self.n_paths)
            || !(1..=10_000).contains(&self.steps_per_year)
            || !(1..=10_000).contains(&self.min_steps_per_period)
            || !self.psi_critical.is_finite()
            || !self.psi_blend_half_width.is_finite()
            || self.psi_blend_half_width <= 0.0
            || self.psi_critical - self.psi_blend_half_width >= self.psi_critical
            || self.psi_critical - self.psi_blend_half_width <= 1.0 + 1e-6
            || self.psi_critical + self.psi_blend_half_width >= 2.0 - 1e-6
        {
            return Err(invalid("invalid FmmMcConfig"));
        }
        Ok(self.n_paths.div_ceil(2))
    }
}

/// Antithetic Monte Carlo estimator value (`<T: Real>`) and pair-based primal standard error.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct FmmMcEstimate<T: Real = f64> {
    pub value: T,
    pub std_error: f64,
}

/// Martingale verification diagnostics across discounted OIS ZCBs, forward-looking OIS FRAs,
/// in-arrears OIS swaplets, and multi-curve IBOR FRAs.
#[derive(Clone, Debug, PartialEq)]
pub struct FmmMartingaleDiagnostics<T: Real = f64> {
    pub discounted_ois_zcbs: Vec<FmmMcEstimate<T>>,
    pub ois_forward_fras: Vec<FmmMcEstimate<T>>,
    pub ois_in_arrears_swaplets: Vec<FmmMcEstimate<T>>,
    pub ibor_fras: Vec<FmmMcEstimate<T>>,
}

struct PairAccumulator<T: Real> {
    mean: AntitheticMean<T>,
    moments: MonteCarloMoments,
}

impl<T: Real> PairAccumulator<T> {
    fn new() -> Self {
        Self {
            mean: AntitheticMean::new(true),
            moments: MonteCarloMoments::default(),
        }
    }
    fn push_pair(&mut self, pos: T, neg: T) -> Result<(), RatesError> {
        self.moments
            .push_pair(pos.val(), neg.val())
            .map_err(|_| invalid("non-finite FMM sample"))?;
        self.mean.push(pos);
        self.mean.push(neg);
        Ok(())
    }
    fn finish_checked(self) -> Result<FmmMcEstimate<T>, RatesError> {
        let value = self
            .mean
            .finish()
            .map_err(|_| invalid("invalid FMM path mean"))?;
        let std_error = if self.moments.count() == 1 {
            0.
        } else {
            self.moments
                .estimate()
                .map_err(|_| invalid("invalid FMM sampling error"))?
                .1
        };
        if !value.all_lanes_finite() {
            return Err(invalid("non-finite FMM Monte Carlo estimate"));
        }
        Ok(FmmMcEstimate { value, std_error })
    }
}

// All rates see the same variance draw. Conditional on it, the shared
// CIR transition supplies a normalized log factor for each loading.
fn qe_variance_step<T: Real>(
    v: T,
    source: T,
    speed: T,
    xi: T,
    dt: f64,
    cfg: &FmmMcConfig,
    z: f64,
) -> (T, T, impl Fn(T) -> T + use<T>) {
    let u = speed * dt;
    let d1 = decay_ratio(u) * dt;
    // Keep kappa*theta as the drift source. The tilted speed can be zero.
    let initial = v * (-u).exp();
    let m = initial + source * d1;
    let vf = (initial + source * (d1 * 0.5)) * d1;
    let mean = v * decay_ratio(u) + source * (decay_moment2(u) * dt);
    let g = cir_exp_mean_gamma2(u);
    let stochastic =
        (xi.val() > 0. || xi.has_nonzero_derivative_lanes()) && m.val() > 0. && vf.val() > 0.;
    let sd = if stochastic { vf.sqrt() } else { T::zero() };
    let window = [
        cfg.psi_critical - cfg.psi_blend_half_width,
        cfg.psi_critical + cfg.psi_blend_half_width,
    ];
    let draw = move |a| ql_models::smooth_cir_qe_with_blend(m, xi, sd, T::from_f64(z), a, window);
    let next = if stochastic { draw(T::zero()).0 } else { m };
    let avg = if stochastic {
        (T::one() - g) * v + g * next
    } else {
        mean
    };
    let width = if mean.val() > 0. {
        (mean * dt).sqrt()
    } else {
        T::zero()
    };
    let log_factor = move |s: T| {
        if s.val() == 0. && !s.has_nonzero_derivative_lanes() {
            return T::zero();
        }
        let a = s * width;
        if stochastic {
            draw(a / sd - xi * s * s * g * (0.5 * dt)).1
        } else {
            a * (T::from_f64(z) - a * 0.5)
        }
    };
    (next, avg, log_factor)
}

struct FmmCorrelationFactors<T: Real> {
    rho_v: Vec<T>,
    l_orth: Vec<T>,
    n_rates: usize,
    rank: usize,
}

fn factor_fmm_correlation<T: Real>(model: &FmmRfrSvModel<T>) -> FmmCorrelationFactors<T> {
    let n = 2 * model.num_periods();
    let dim = n + 1;
    let rho_v: Vec<T> = (0..n).map(|i| model.correlation[1 + i]).collect();
    let mut schur: Vec<T> = (0..n * n)
        .map(|idx| {
            let (i, j) = (idx / n, idx % n);
            model.correlation[(1 + i) * dim + (1 + j)] - rho_v[i] * rho_v[j]
        })
        .collect();
    let mut cols: Vec<Vec<T>> = Vec::with_capacity(n);
    for _ in 0..n {
        let (bp, bd) = (0..n)
            .map(|i| (i, schur[i * n + i].val()))
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap_or((0, -1.0));
        if bd <= 1e-12 {
            break;
        }
        let piv = schur[bp * n + bp].sqrt();
        let col: Vec<T> = (0..n).map(|i| schur[i * n + bp] / piv).collect();
        for i in 0..n {
            for j in 0..n {
                schur[i * n + j] -= col[i] * col[j];
            }
        }
        cols.push(col);
    }
    let rank = cols.len();
    let l_orth = (0..n * rank)
        .map(|idx| cols[idx % rank][idx / rank])
        .collect();
    FmmCorrelationFactors {
        rho_v,
        l_orth,
        n_rates: n,
        rank,
    }
}

struct SimStepInfo<T: Real> {
    t_a: f64,
    dt: f64,
    first_ois_active: usize,
    accruing_period: Option<usize>,
    bar_gamma: T,
    bar_gamma_sq: T,
    bridge_std: T,
    sabr_moments: Option<Rc<[[T; 2]]>>,
    observation: Option<usize>,
}

fn build_sim_steps<T: Real>(
    model: &FmmRfrSvModel<T>,
    observations: &[f64],
    horizon: f64,
    cfg: &FmmMcConfig,
) -> Result<Vec<SimStepInfo<T>>, RatesError> {
    let tenors = &model.tenor_times;
    let mut pts = vec![0.];
    let mut push_seg = |start: f64, end: f64, min_n: usize| -> Result<(), RatesError> {
        let span = end - start;
        if span > 0. {
            let n_f = (span * cfg.steps_per_year as f64).ceil();
            if !n_f.is_finite() || n_f > 200_000.0 {
                return Err(invalid("too many FMM MC time steps"));
            }
            let n = (n_f as usize).max(min_n);
            if pts.len().saturating_add(n) > 250_000 {
                return Err(invalid("too many FMM MC time steps"));
            }
            for s in 1..n {
                pts.push((start + span * s as f64 / n as f64).min(end));
            }
            // Store contractual endpoints exactly, including adjacent times.
            pts.push(end);
        }
        Ok(())
    };
    push_seg(0., tenors[0].min(horizon), 1)?;
    for tenor in tenors.windows(2).take_while(|w| w[0] < horizon) {
        push_seg(tenor[0], tenor[1].min(horizon), cfg.min_steps_per_period)?;
    }
    pts.extend_from_slice(observations);
    pts.sort_by(f64::total_cmp);
    pts.dedup();
    let sabr_nu = stochastic_sabr_nu(model.dynamics);
    let mut clocks = BTreeMap::new();
    Ok(pts
        .windows(2)
        .map(|w| {
            let dt = w[1] - w[0];
            let first = tenors[1..].partition_point(|&t| t <= w[0]);
            let acc_p = (first < model.num_periods() && w[0] >= tenors[first]).then_some(first);
            let (bg, bg2, bs) = acc_p
                .map(|c| accrual_loadings(model, c, w[0], w[1]))
                .unwrap_or((T::one(), T::one(), T::zero()));
            let sabr_moments = sabr_nu.filter(|nu| nu.val() * dt.sqrt() < 0.5).map(|nu| {
                let clock = clocks
                    .entry(dt.to_bits())
                    .or_insert_with(|| Rc::from(sabr_coefficients(nu * dt.sqrt())));
                Rc::clone(clock)
            });
            SimStepInfo {
                sabr_moments,
                t_a: w[0],
                dt,
                first_ois_active: first,
                accruing_period: acc_p,
                bar_gamma: bg,
                bar_gamma_sq: bg2,
                bridge_std: bs,
                observation: observations.binary_search_by(|t| t.total_cmp(&w[1])).ok(),
            }
        })
        .collect())
}

// Choose a passive origin for narrow distributions. A one-ulp change
// in the live rate can exceed the entire option payoff at the strike.
#[derive(Clone, Copy)]
struct RateCoordinate<T: Real> {
    initial: T,
    shift: T,
    origin: f64,
}

impl<T: Real> RateCoordinate<T> {
    fn new(rate: T, disp: T, vol: T, horizon: f64) -> Self {
        let shifted = rate.val() + disp.val();
        if vol.val() * shifted * horizon.sqrt() < rate.val().abs() * f64::EPSILON.sqrt() {
            Self {
                initial: rate - rate.val(),
                shift: disp + rate.val(),
                origin: rate.val(),
            }
        } else {
            Self {
                initial: rate,
                shift: disp,
                origin: 0.,
            }
        }
    }
    fn level(self, x: T) -> T {
        if self.origin == 0. {
            x
        } else {
            x + self.origin
        }
    }
    fn gap(self, x: T, strike: T) -> T {
        if self.origin == 0. {
            x - strike
        } else {
            x - (strike - self.origin)
        }
    }
}

struct BranchState<T: Real> {
    r: Vec<T>,
    l: Vec<T>,
    sv: T,
    node_r: Vec<Vec<T>>,
    node_l: Vec<Vec<T>>,
}

impl<T: Real> BranchState<T> {
    fn new(m: usize, n_nodes: usize, init_sv: T) -> Self {
        Self {
            r: vec![T::zero(); m],
            l: vec![T::zero(); m],
            sv: init_sv,
            node_r: vec![vec![T::zero(); m]; n_nodes],
            node_l: vec![vec![T::zero(); m]; n_nodes],
        }
    }
    fn reset(&mut self, ctx: &McCtx<'_, T>, init_sv: T, observe_zero: bool) {
        for k in 0..self.r.len() {
            self.r[k] = ctx.r[k].initial;
            self.l[k] = ctx.l[k].initial;
        }
        self.sv = init_sv;
        if observe_zero {
            self.record_node(0);
        }
    }
    #[inline]
    fn record_node(&mut self, node: usize) {
        self.node_r[node].copy_from_slice(&self.r);
        self.node_l[node].copy_from_slice(&self.l);
    }
}

struct SimulatedPathView<'a, T: Real> {
    branch: &'a BranchState<T>,
    df_t0: T,
    df_tm: T,
    measure: FmmMeasure,
    taus: &'a [f64],
    r: &'a [RateCoordinate<T>],
    l: &'a [RateCoordinate<T>],
}

impl<T: Real> SimulatedPathView<'_, T> {
    #[inline]
    fn discounted_bond_at_state(&self, r_at_t: &[T], mat_node: usize) -> T {
        let m = self.taus.len();
        match self.measure {
            FmmMeasure::Terminal => (mat_node..m).fold(self.df_tm, |df, k| {
                df * accrual_factor(self.r[k].level(r_at_t[k]), self.taus[k])
            }),
            FmmMeasure::Spot => (0..mat_node).fold(self.df_t0, |df, k| {
                df / accrual_factor(self.r[k].level(r_at_t[k]), self.taus[k])
            }),
        }
    }
    #[inline]
    fn numeraire_df_at_node(&self, node: usize) -> T {
        self.discounted_bond_at_state(&self.branch.node_r[node], node)
    }
}

struct StepScratch<T: Real> {
    g_pred: Vec<T>,
    g_corr: Vec<T>,
    mu0_r: Vec<T>,
    noise_r: Vec<(T, T, T)>,
}

struct McCtx<'a, T: Real> {
    model: &'a FmmRfrSvModel<T>,
    factors: &'a FmmCorrelationFactors<T>,
    taus: &'a [f64],
    r: &'a [RateCoordinate<T>],
    l: &'a [RateCoordinate<T>],
    cfg: &'a FmmMcConfig,
}

impl<T: Real> SimStepInfo<T> {
    #[inline]
    fn accrual_moments(&self, i: usize) -> (T, T, T) {
        if self.accruing_period == Some(i) {
            (self.bar_gamma, self.bar_gamma_sq, self.bridge_std)
        } else {
            (T::one(), T::one(), T::zero())
        }
    }
}

fn stochastic_sabr_nu<T: Real>(dynamics: FmmSvDynamics<T>) -> Option<T> {
    match dynamics {
        FmmSvDynamics::DisplacedSabr { nu }
            if nu.val() > 0. || nu.has_nonzero_derivative_lanes() =>
        {
            Some(nu)
        }
        _ => None,
    }
}

// Choi, Hu and Kwok, https://arxiv.org/abs/2408.01898, Prop. 2 and Alg. 1.
// With v = nu sqrt(dt) and x = log(alpha_1/alpha_0), the conditional variance
// numerator m2 - cosh(x) m1 - v² m1² vanishes like v⁴ at v=0.
// Expand it jointly in x² and v² before dividing, also for active v=0.
const SABR_ORDER: usize = 22;
type SabrCoefficients = [[f64; SABR_ORDER]; SABR_ORDER];
const SABR_SERIES: [SabrCoefficients; 2] = {
    let mut m = [[0.; SABR_ORDER + 2]; SABR_ORDER + 2];
    let mut a = [[0.; SABR_ORDER]; SABR_ORDER];
    let mut b = a;
    let mut n = 0;
    while n < SABR_ORDER + 2 {
        // m1: degree n, power r of x² has coefficient 1 / ((2n+1)!! 2^r r!).
        m[n][0] = if n == 0 {
            1.
        } else {
            m[n - 1][0] / (2 * n + 1) as f64
        };
        let mut r = 1;
        while r <= n {
            m[n][r] = m[n][r - 1] / (2 * r) as f64;
            r += 1;
        }
        r = 0;
        while r + 2 <= n {
            a[n - 2][r] = m[n - 2][r];
            let mut u = m[n][r] * (1u64 << (2 * n)) as f64;
            let mut j = 0;
            while j <= r {
                u -= m[n - j][r - j] * (2 * j + 1) as f64 * m[j][j];
                let mut k = j;
                while k < n - r + j {
                    u -= m[k][j] * m[n - 1 - k][r - j];
                    k += 1;
                }
                j += 1;
            }
            b[n - 2][r] = u;
            r += 1;
        }
        n += 1;
    }
    [a, b]
};

// The local volatility width depends on the step size, not the path.
// Sum out v² once for all paths carrying the same clock.
fn sabr_coefficients<T: Real>(v: T) -> Vec<[T; 2]> {
    let v2 = v * v;
    (0..SABR_ORDER)
        .map(|r| {
            let eval = |c: &SabrCoefficients| {
                let mut a = T::from_f64(c[SABR_ORDER - 1][r]);
                for i in (r..SABR_ORDER - 1).rev() {
                    a = a * v2 + c[i][r];
                }
                a
            };
            [eval(&SABR_SERIES[0]), eval(&SABR_SERIES[1])]
        })
        .collect()
}

fn sabr_average_variance<T: Real>(v: T, z: T, x: T, draw: f64, coeff: Option<&[[T; 2]]>) -> T {
    if v.val() == 0. && !v.has_nonzero_derivative_lanes() {
        return T::one();
    }
    let v2 = v * v;
    let shift = 5. / 6.;
    let (mean, log_sd) = if let Some(c) = coeff
        && x.val().abs() <= 4.2
    {
        let x2 = x * x;
        let width = x.val().abs();
        let degree = if width < 0.24 {
            7
        } else if width < 0.8 {
            11
        } else if width < 2.1 {
            16
        } else {
            SABR_ORDER - 1
        };
        let [mut m, mut r] = c[degree];
        for pair in c[..degree].iter().rev() {
            m = m * x2 + pair[0];
            r = r * x2 + pair[1];
        }
        let s = r / (m * m * (shift * shift));
        let h = v2 * s;
        let ratio = if h.val() < 1e-4 {
            ql_math::ou_moments::log_ratio(h)
        } else {
            h.ln_1p() / h
        };
        (x.exp() * m, v * (s * ratio).sqrt())
    } else {
        // e^(k x) m_k for k=1,2. Use normal tail ratios when both
        // endpoints are far from zero.
        let m = |a: T| {
            if z.val() < -a.val() - 8. {
                (ql_math::normal_mills_ratio_ad(-z - a)
                    - (z * a * 2.).exp() * ql_math::normal_mills_ratio_ad(-z + a))
                    / (a * 2.)
            } else if z.val() > a.val() + 8. {
                ((z * a * 2.).exp() * ql_math::normal_mills_ratio_ad(z - a)
                    - ql_math::normal_mills_ratio_ad(z + a))
                    / (a * 2.)
            } else {
                let h = z + a;
                ql_math::normal_cdf_increment(z - a, a * 2.)
                    * std::f64::consts::TAU.sqrt()
                    * (h * h * 0.5).exp()
                    / (a * 2.)
            }
        };
        let mean = m(v);
        let second = (m(v * 2.) - ((x * 2.).exp() + 1.) * mean * 0.5) / v2;
        let cv2 = second / (mean * mean) - 1.;
        (mean, (cv2 / (shift * shift)).ln_1p().sqrt())
    };
    mean * ((log_sd * (T::from_f64(draw) - log_sd * 0.5)).exp_m1() * shift + 1.)
}

fn advance_fmm_branch<T: Real>(
    ctx: &McCtx<'_, T>,
    step: &SimStepInfo<T>,
    [z_v, z_bridge, z_avg]: [f64; 3],
    z_orth: &[T],
    st: &mut BranchState<T>,
    ws: &mut StepScratch<T>,
) {
    let (model, taus, cfg, rv) = (ctx.model, ctx.taus, ctx.cfg, &ctx.factors.rho_v);
    let (vr, vl) = (&model.ois_vols, &model.ibor_vols);
    let (m, first) = (taus.len(), step.first_ois_active);
    if first >= m {
        return;
    }
    let (dt, sqrt_dt) = (step.dt, step.dt.sqrt());
    let loading = |i: usize, r: T| {
        vr[i] * (r + ctx.r[i].shift) * taus[i] / accrual_factor(ctx.r[i].level(r), taus[i])
    };
    let log_step = |r: T, d: T, inc: T| {
        if inc.val().abs() <= f64::EPSILON.sqrt() {
            r + (r + d) * inc.exp_m1()
        } else {
            (r + d) * inc.exp() - d
        }
    };
    for j in first..m {
        ws.g_pred[j] = loading(j, st.r[j]);
    }
    let girs_v_sum = match cfg.measure {
        FmmMeasure::Spot => T::zero(),
        FmmMeasure::Terminal => (first..m).fold(T::zero(), |a, j| {
            a + ws.g_pred[j] * rv[j] * step.accrual_moments(j).0
        }),
    };
    let (v_bar, i_v, qe_opt) = match model.dynamics {
        FmmSvDynamics::HestonCir {
            kappa_v: kv,
            theta_v: tv,
            xi_v: xi,
            ..
        } => {
            let (next, avg, log_factor) =
                qe_variance_step(st.sv, kv * tv, kv + xi * girs_v_sum, xi, dt, cfg, z_v);
            st.sv = next;
            (avg, T::zero(), Some(log_factor))
        }
        FmmSvDynamics::DisplacedSabr { nu } => {
            let a0 = st.sv;
            let a_cap = a0 / (T::one() + (a0 / 8.0).powf(4.0)).powf(0.25);
            let mu_a = -(nu * a_cap * girs_v_sum);
            let xm = nu * (sqrt_dt * z_v) - nu * nu * (0.5 * dt);
            let a1 = a0 * (xm + mu_a * dt).exp();
            let v = nu * sqrt_dt;
            let z = T::from_f64(z_v) - v * 0.5 - a_cap * girs_v_sum * sqrt_dt;
            let avg = a0
                * a0
                * sabr_average_variance(v, z, xm + mu_a * dt, z_avg, step.sabr_moments.as_deref());
            let exprel = if xm.val().abs() < 0.02 {
                decay_ratio(-xm)
            } else {
                xm.exp_m1() / xm
            };
            let iv = a0
                * (mu_a * (0.5 * dt)).exp()
                * exprel
                * (T::from_f64(sqrt_dt * z_v) - nu * (0.5 * dt));
            st.sv = a1;
            (avg, iv, None)
        }
    };
    let sqrt_v_dt = if v_bar.val() > 0.0 {
        (v_bar * dt).sqrt()
    } else {
        T::zero()
    };
    let v_dt = v_bar * dt;
    let noise = |i: usize, sig: T, (bg, bg2, br): (T, T, T)| {
        let rho = rv[i];
        let dm = (rho * i_v + sqrt_v_dt * z_orth[i]) * bg + sqrt_v_dt * (br * z_bridge);
        // Under QE only the independent normal and bridge require a
        // Gaussian drift correction. The correlated factor is normalized.
        let (var, factor) = if let Some(log_factor) = &qe_opt {
            (
                (T::one() - rho) * (T::one() + rho) * bg * bg + br * br,
                log_factor(sig * rho * bg),
            )
        } else {
            (bg2, T::zero())
        };
        (sig * sig * (var * 0.5), sig * dm, factor)
    };
    let increment = |mu: T, (half_variance, diffusion, factor): (T, T, T)| {
        (mu - half_variance) * v_dt + diffusion + factor
    };
    let ois_drift = |i: usize, g: &[T]| -> T {
        let (bg, bg2, _) = step.accrual_moments(i);
        let mu = match cfg.measure {
            FmmMeasure::Terminal => {
                ((i + 1)..m).fold(T::zero(), |a, j| a - g[j] * model.corr_rr(i, j) * bg)
            }
            FmmMeasure::Spot => (first..=i).fold(T::zero(), |a, j| {
                let cg = if step.accruing_period == Some(i) && j == i {
                    bg2
                } else {
                    step.accrual_moments(j).0
                };
                a + g[j] * model.corr_rr(i, j) * cg
            }),
        };
        mu * vr[i]
    };
    for i in first..m {
        ws.mu0_r[i] = ois_drift(i, &ws.g_pred);
        ws.noise_r[i] = noise(i, vr[i], step.accrual_moments(i));
        let inc = increment(ws.mu0_r[i], ws.noise_r[i]);
        ws.g_corr[i] = loading(i, log_step(st.r[i], ctx.r[i].shift, inc));
    }
    for i in first..m {
        let mu = (ws.mu0_r[i] + ois_drift(i, &ws.g_corr)) * 0.5;
        let inc = increment(mu, ws.noise_r[i]);
        st.r[i] = log_step(st.r[i], ctx.r[i].shift, inc);
    }
    for i in first..m {
        if step.t_a >= model.tenor_times[i] {
            continue;
        }
        let sig = vl[i];
        let mu_l = match cfg.measure {
            FmmMeasure::Terminal => ((i + 1)..m).fold(T::zero(), |a, j| {
                a - (ws.g_pred[j] + ws.g_corr[j]) * 0.5 * model.corr_lr(i, j)
            }),
            FmmMeasure::Spot => (first..=i).fold(T::zero(), |a, j| {
                a + (ws.g_pred[j] + ws.g_corr[j])
                    * (step.accrual_moments(j).0 * 0.5)
                    * model.corr_lr(i, j)
            }),
        };
        let inc = increment(
            mu_l * sig,
            noise(m + i, sig, (T::one(), T::one(), T::zero())),
        );
        st.l[i] = log_step(st.l[i], ctx.l[i].shift, inc);
    }
}

fn run_antithetic_fmm_paths<T: Real>(
    model: &FmmRfrSvModel<T>,
    cfg: &FmmMcConfig,
    observations: &[f64],
    mut visit_pair: impl FnMut(
        &SimulatedPathView<'_, T>,
        &SimulatedPathView<'_, T>,
    ) -> Result<(), RatesError>,
) -> Result<(), RatesError> {
    let (model, _) = model.variance_units();
    let model = model.as_ref();
    let n_pairs = cfg.validate_and_pairs()?;
    let m = model.num_periods();
    let factors = factor_fmm_correlation(model);
    let horizon = *observations
        .last()
        .ok_or_else(|| invalid("empty FMM observation schedule"))?;
    let steps = build_sim_steps(model, observations, horizon, cfg)?;
    let (df_t0, df_tm) = (model.initial_df_t0, model.initial_ois_df(m)?);
    let taus: Vec<f64> = (0..m).map(|k| model.tau(k)).collect();
    let rng = PhiloxRng::new(cfg.seed);
    let blocks = (2 + factors.rank).div_ceil(4);
    if steps
        .len()
        .checked_mul(blocks)
        .is_none_or(|n| n > u32::MAX as usize)
    {
        return Err(invalid("FMM MC RNG counter overflow"));
    }
    let init_sv = match model.dynamics {
        FmmSvDynamics::HestonCir { v0, .. } => v0,
        FmmSvDynamics::DisplacedSabr { .. } => T::one(),
    };
    let mut pos = BranchState::new(m, observations.len(), init_sv);
    let mut neg = BranchState::new(m, observations.len(), init_sv);
    let mut z_step = vec![0.0_f64; blocks * 4];
    let (mut zo_p, mut zo_n) = (vec![T::zero(); 2 * m], vec![T::zero(); 2 * m]);
    let mut ws = StepScratch {
        g_pred: vec![T::zero(); m],
        g_corr: vec![T::zero(); m],
        mu0_r: vec![T::zero(); m],
        noise_r: vec![(T::zero(), T::zero(), T::zero()); m],
    };
    let r: Vec<_> = (0..m)
        .map(|k| {
            RateCoordinate::new(
                model.initial_ois_forwards[k],
                model.ois_displacements[k],
                model.ois_vols[k],
                model.tenor_times[k + 1],
            )
        })
        .collect();
    let l: Vec<_> = (0..m)
        .map(|k| {
            RateCoordinate::new(
                model.initial_ibor_forwards[k],
                model.ibor_displacements[k],
                model.ibor_vols[k],
                model.tenor_times[k],
            )
        })
        .collect();
    let ctx = McCtx {
        r: &r,
        l: &l,
        model,
        factors: &factors,
        taus: &taus,
        cfg,
    };
    let sabr = stochastic_sabr_nu(model.dynamics).is_some();
    let mut z_avg = [0.; 4];
    for pair_idx in 0..n_pairs {
        pos.reset(&ctx, init_sv, observations[0] == 0.);
        neg.reset(&ctx, init_sv, observations[0] == 0.);
        for (s_idx, step) in steps.iter().enumerate() {
            for blk in 0..blocks {
                z_step[blk * 4..(blk + 1) * 4]
                    .copy_from_slice(&rng.normal4(pair_idx as u64, (s_idx * blocks + blk) as u32));
            }
            for i in 0..factors.n_rates {
                let row = i * factors.rank;
                let acc = (0..factors.rank).fold(T::zero(), |a, r| {
                    a + factors.l_orth[row + r] * z_step[2 + r]
                });
                (zo_p[i], zo_n[i]) = (acc, -acc);
            }
            // Pair indices are below 50,000,000. The high bit reserves a
            // disjoint Philox domain without changing the existing blocks.
            if sabr && s_idx % 4 == 0 {
                z_avg = rng.normal4((pair_idx as u64) | (1 << 63), (s_idx / 4) as u32);
            }
            let z = [z_step[0], z_step[1], z_avg[s_idx % 4]];
            advance_fmm_branch(&ctx, step, z, &zo_p, &mut pos, &mut ws);
            advance_fmm_branch(&ctx, step, z.map(|v| -v), &zo_n, &mut neg, &mut ws);
            for st in [&pos, &neg] {
                if !st.sv.all_lanes_finite()
                    || (step.first_ois_active..m).any(|k| {
                        !st.r[k].all_lanes_finite()
                            || !st.l[k].all_lanes_finite()
                            || !is_pos_finite(
                                (ctx.r[k].origin + st.r[k].val()).mul_add(taus[k], 1.),
                            )
                    })
                {
                    return Err(invalid("invalid simulated rate or gross return"));
                }
            }
            if let Some(node) = step.observation {
                pos.record_node(node);
                neg.record_node(node);
            }
        }
        let view = |branch| SimulatedPathView {
            branch,
            df_t0,
            df_tm,
            measure: cfg.measure,
            r: &r,
            l: &l,
            taus: &taus,
        };
        visit_pair(&view(&pos), &view(&neg))?;
    }
    Ok(())
}

/// Evaluates Monte Carlo martingale diagnostics under Terminal or Spot measure.
pub fn try_fmm_mc_martingale_diagnostics<T: Real>(
    model: &FmmRfrSvModel<T>,
    cfg: &FmmMcConfig,
) -> Result<FmmMartingaleDiagnostics<T>, RatesError> {
    TapeScope::rollback_on_err(|| {
        model.validate()?;
        let m = model.num_periods();
        let mut zcb: Vec<_> = (0..=m).map(|_| PairAccumulator::new()).collect();
        let mut ois_f: Vec<_> = (0..m).map(|_| PairAccumulator::new()).collect();
        let mut ois_a: Vec<_> = (0..m).map(|_| PairAccumulator::new()).collect();
        let mut ibor: Vec<_> = (0..m).map(|_| PairAccumulator::new()).collect();
        run_antithetic_fmm_paths(model, cfg, &model.tenor_times, |p, n| {
            for (node, acc) in zcb.iter_mut().enumerate() {
                acc.push_pair(p.numeraire_df_at_node(node), n.numeraire_df_at_node(node))?;
            }
            for k in 0..m {
                let (dp, dn) = (
                    p.numeraire_df_at_node(k + 1) * p.taus[k],
                    n.numeraire_df_at_node(k + 1) * n.taus[k],
                );
                ois_f[k].push_pair(
                    p.r[k].level(p.branch.node_r[k][k]) * dp,
                    n.r[k].level(n.branch.node_r[k][k]) * dn,
                )?;
                ois_a[k].push_pair(
                    p.r[k].level(p.branch.node_r[k + 1][k]) * dp,
                    n.r[k].level(n.branch.node_r[k + 1][k]) * dn,
                )?;
                ibor[k].push_pair(
                    p.l[k].level(p.branch.node_l[k][k]) * dp,
                    n.l[k].level(n.branch.node_l[k][k]) * dn,
                )?;
            }
            Ok(())
        })?;
        Ok(FmmMartingaleDiagnostics {
            discounted_ois_zcbs: zcb
                .into_iter()
                .map(PairAccumulator::finish_checked)
                .collect::<Result<Vec<_>, _>>()?,
            ois_forward_fras: ois_f
                .into_iter()
                .map(PairAccumulator::finish_checked)
                .collect::<Result<Vec<_>, _>>()?,
            ois_in_arrears_swaplets: ois_a
                .into_iter()
                .map(PairAccumulator::finish_checked)
                .collect::<Result<Vec<_>, _>>()?,
            ibor_fras: ibor
                .into_iter()
                .map(PairAccumulator::finish_checked)
                .collect::<Result<Vec<_>, _>>()?,
        })
    })
}

/// Prices a batch of OIS and multi-curve IBOR caplets via antithetic `<T: Real>` Monte Carlo.
pub fn try_price_fmm_caplets_mc<T: Real>(
    model: &FmmRfrSvModel<T>,
    specs: &[FmmCapletSpec<T>],
    cfg: &FmmMcConfig,
) -> Result<Vec<FmmMcEstimate<T>>, RatesError> {
    TapeScope::rollback_on_err(|| {
        model.validate()?;
        if specs.is_empty() {
            return Err(invalid("caplet specs must be non-empty"));
        }
        let m = model.num_periods();
        let mut end = 0;
        for s in specs {
            if s.period_idx >= m
                || !s.notional.all_lanes_finite()
                || s.notional.val() <= 0.0
                || !s.strike.all_lanes_finite()
            {
                return Err(invalid("invalid caplet spec in MC"));
            }
            end = end.max(s.period_idx + 1);
        }
        let mut accs: Vec<_> = (0..specs.len()).map(|_| PairAccumulator::new()).collect();
        let payoff = |v: &SimulatedPathView<'_, T>, s: &FmmCapletSpec<T>| {
            let k = s.period_idx;
            let diff = match s.kind {
                FmmCapletKind::Ois(RfrRateType::ForwardLooking) => {
                    v.r[k].gap(v.branch.node_r[k][k], s.strike)
                }
                FmmCapletKind::Ois(RfrRateType::BackwardLooking) => {
                    v.r[k].gap(v.branch.node_r[k + 1][k], s.strike)
                }
                FmmCapletKind::Ibor => v.l[k].gap(v.branch.node_l[k][k], s.strike),
            };
            s.notional
                * (if s.is_caplet { diff } else { -diff }).max_val(T::zero())
                * v.taus[k]
                * v.numeraire_df_at_node(k + 1)
        };
        run_antithetic_fmm_paths(model, cfg, &model.tenor_times[..=end], |p, n| {
            for (i, s) in specs.iter().enumerate() {
                accs[i].push_pair(payoff(p, s), payoff(n, s))?;
            }
            Ok(())
        })?;
        accs.into_iter()
            .map(PairAccumulator::finish_checked)
            .collect()
    })
}

fn swap_pv_from_state<T: Real>(
    v: &SimulatedPathView<'_, T>,
    r_ex: &[T],
    l_ex: &[T],
    s: &FmmSwaptionSpec<T>,
) -> T {
    let (rates, coords) = if s.kind == FmmSwaptionKind::Ibor {
        (l_ex, v.l)
    } else {
        (r_ex, v.r)
    };
    (s.start_idx..s.end_idx).fold(T::zero(), |a, k| {
        a + v.discounted_bond_at_state(r_ex, k + 1) * v.taus[k] * coords[k].gap(rates[k], s.strike)
    })
}

/// Prices a batch of OIS RFR and multi-curve IBOR swaptions via antithetic `<T: Real>` Monte Carlo.
pub fn try_price_fmm_swaptions_mc<T: Real>(
    model: &FmmRfrSvModel<T>,
    specs: &[FmmSwaptionSpec<T>],
    cfg: &FmmMcConfig,
) -> Result<Vec<FmmMcEstimate<T>>, RatesError> {
    TapeScope::rollback_on_err(|| {
        model.validate()?;
        if specs.is_empty() {
            return Err(invalid("swaption specs must be non-empty"));
        }
        let mut times = Vec::with_capacity(specs.len());
        for s in specs {
            if !model.valid_swaption_interval(s.start_idx, s.end_idx, s.exercise_time)
                || !is_pos_finite(s.notional)
                || !s.strike.all_lanes_finite()
            {
                return Err(invalid("invalid swaption spec in MC"));
            }
            times.push(s.exercise_time);
        }
        // Store one rate vector per exercise time, then price in caller order.
        times.sort_by(f64::total_cmp);
        times.dedup();
        let indices: Vec<_> = specs
            .iter()
            .map(|s| times.partition_point(|&t| t < s.exercise_time))
            .collect();
        let mut accs: Vec<_> = (0..specs.len()).map(|_| PairAccumulator::new()).collect();
        let payoff = |v: &SimulatedPathView<'_, T>, idx: usize, s: &FmmSwaptionSpec<T>| {
            let pv = swap_pv_from_state(v, &v.branch.node_r[idx], &v.branch.node_l[idx], s);
            s.notional * (if s.is_payer { pv } else { -pv }).max_val(T::zero())
        };
        run_antithetic_fmm_paths(model, cfg, &times, |p, n| {
            for (i, s) in specs.iter().enumerate() {
                let idx = indices[i];
                accs[i].push_pair(payoff(p, idx, s), payoff(n, idx, s))?;
            }
            Ok(())
        })?;
        accs.into_iter()
            .map(PairAccumulator::finish_checked)
            .collect()
    })
}

/// Prices a pre-start OIS swaption by exercising at `T_{start_idx}` and settling realized
/// compounded in-arrears coupons `tau_k (R_k(T_{k+1}) - K)` at `T_{k+1}`.
pub fn try_price_fmm_swaption_realized_in_arrears_mc<T: Real>(
    model: &FmmRfrSvModel<T>,
    spec: &FmmSwaptionSpec<T>,
    cfg: &FmmMcConfig,
) -> Result<FmmMcEstimate<T>, RatesError> {
    TapeScope::rollback_on_err(|| {
        model.validate()?;
        if !model.valid_swaption_interval(spec.start_idx, spec.end_idx, spec.exercise_time)
            || spec.exercise_time != model.tenor_times[spec.start_idx]
            || spec.kind == FmmSwaptionKind::Ibor
            || !is_pos_finite(spec.notional)
            || !spec.strike.all_lanes_finite()
        {
            return Err(invalid(
                "realized in-arrears swaption requires Ois kind and exercise_time == T_{start_idx}",
            ));
        }
        let mut acc = PairAccumulator::new();
        let eval = |v: &SimulatedPathView<'_, T>| {
            let ex_val = swap_pv_from_state(
                v,
                &v.branch.node_r[spec.start_idx],
                &v.branch.node_l[spec.start_idx],
                spec,
            );
            if (spec.is_payer && ex_val.val() <= 0.0) || (!spec.is_payer && ex_val.val() >= 0.0) {
                return T::zero();
            }
            let sum = (spec.start_idx..spec.end_idx).fold(T::zero(), |a, k| {
                let cpn = v.r[k].gap(v.branch.node_r[k + 1][k], spec.strike) * v.taus[k];
                a + (if spec.is_payer { cpn } else { -cpn }) * v.numeraire_df_at_node(k + 1)
            });
            spec.notional * sum
        };
        run_antithetic_fmm_paths(model, cfg, &model.tenor_times[..=spec.end_idx], |p, n| {
            acc.push_pair(eval(p), eval(n))
        })?;
        acc.finish_checked()
    })
}

/// Prices a multi-curve OIS/IBOR basis swap via antithetic `<T: Real>` Monte Carlo.
pub fn try_price_fmm_basis_swap_mc<T: Real>(
    model: &FmmRfrSvModel<T>,
    spec: &FmmBasisSwapSpec<T>,
    cfg: &FmmMcConfig,
) -> Result<FmmMcEstimate<T>, RatesError> {
    TapeScope::rollback_on_err(|| {
        model.validate()?;
        if spec.start_idx >= spec.end_idx
            || spec.end_idx > model.num_periods()
            || !spec.notional.all_lanes_finite()
            || spec.notional.val() <= 0.0
            || !spec.spread.all_lanes_finite()
        {
            return Err(invalid("invalid basis swap spec in MC"));
        }
        let mut acc = PairAccumulator::new();
        let eval = |v: &SimulatedPathView<'_, T>| {
            let pv = (spec.start_idx..spec.end_idx).fold(T::zero(), |a, k| {
                let r_ois = match spec.ois_rate_type {
                    RfrRateType::ForwardLooking => v.branch.node_r[k][k],
                    RfrRateType::BackwardLooking => v.branch.node_r[k + 1][k],
                };
                let l = v.branch.node_l[k][k];
                let diff = if v.r[k].origin == 0. && v.l[k].origin == 0. {
                    (l - r_ois) - spec.spread
                } else {
                    let initial = model.initial_ibor_forwards[k] - model.initial_ois_forwards[k];
                    (initial - spec.spread) + ((l - v.l[k].initial) - (r_ois - v.r[k].initial))
                };
                a + (if spec.receive_ibor { diff } else { -diff })
                    * v.taus[k]
                    * v.numeraire_df_at_node(k + 1)
            });
            spec.notional * pv
        };
        run_antithetic_fmm_paths(model, cfg, &model.tenor_times[..=spec.end_idx], |p, n| {
            acc.push_pair(eval(p), eval(n))
        })?;
        acc.finish_checked()
    })
}

// ===========================================================================
// 4. Smile Calibration (Levenberg-Marquardt + Equilibrated IFT <T: Real> Lift)
// ===========================================================================

/// Instrument type accepted by [`try_calibrate_fmm_rfr_sv`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum FmmCalibrationInstrument {
    OisCaplet {
        period_idx: usize,
        rate_type: RfrRateType,
        is_caplet: bool,
    },
    IborCaplet {
        period_idx: usize,
        is_caplet: bool,
    },
    OisSwaption {
        start_idx: usize,
        end_idx: usize,
        exercise_time: f64,
        rate_type: RfrRateType,
        is_payer: bool,
    },
    IborSwaption {
        start_idx: usize,
        end_idx: usize,
        exercise_time: f64,
        is_payer: bool,
    },
}

/// Market price quote for FMM smile calibration.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct FmmCalibrationQuote<T: Real = f64> {
    pub instrument: FmmCalibrationInstrument,
    pub notional: T,
    pub strike: T,
    pub market_price: T,
    pub weight: f64,
}

/// Configuration for [`try_calibrate_fmm_rfr_sv`].
#[derive(Clone, Debug, PartialEq)]
pub struct FmmCalibrationConfig {
    pub calibrate_ois_vol_indices: Vec<usize>,
    pub calibrate_ibor_vol_indices: Vec<usize>,
    pub calibrate_vol_of_vol: bool,
    pub calibrate_rho_v: bool,
    pub tol: f64,
    pub max_iter: usize,
}

impl FmmCalibrationConfig {
    /// Fits all OIS period vols plus `(vol_of_vol, rho_v)`.
    pub fn all_ois_and_sv(num_periods: usize) -> Self {
        Self {
            calibrate_ois_vol_indices: (0..num_periods).collect(),
            calibrate_ibor_vol_indices: Vec::new(),
            calibrate_vol_of_vol: true,
            calibrate_rho_v: true,
            tol: 1e-11,
            max_iter: 120,
        }
    }
    /// Fits all OIS and IBOR period vols plus `(vol_of_vol, rho_v)`.
    pub fn ois_and_ibor_with_sv(num_periods: usize) -> Self {
        Self {
            calibrate_ibor_vol_indices: (0..num_periods).collect(),
            ..Self::all_ois_and_sv(num_periods)
        }
    }
}

/// Calibrated [`FmmRfrSvModel`] lifted into `<T: Real>` via equilibrated IFT.
#[derive(Clone, Debug, PartialEq)]
pub struct FmmCalibrationResult<T: Real = f64> {
    pub model: FmmRfrSvModel<T>,
    pub rmse: f64,
    pub max_abs_error: f64,
    pub residuals: Vec<T>,
    pub sensitivity: IftSystemSensitivity,
    pub condition_number: f64,
}

fn psd_uniform_rho_bound<T: Real>(model: &FmmRfrSvModel<T>) -> f64 {
    let n = 2 * model.num_periods();
    let dim = n + 1;
    let eig = SymmetricEigen::new(DMatrix::from_fn(n, n, |i, j| {
        model.correlation[(1 + i) * dim + (1 + j)].val()
    }));
    // Generalized Schur complement: [1, rho 1^T; rho 1, C] >= 0 requires 1 in range(C)
    // and rho^2 * 1^T C^+ 1 <= 1.
    for r in 0..n {
        if eig.eigenvalues[r] <= 1e-10 && eig.eigenvectors.column(r).sum().abs() > 1e-10 {
            return 0.0;
        }
    }
    let quad: f64 = (0..n)
        .filter(|&r| eig.eigenvalues[r] > 1e-10)
        .map(|r| eig.eigenvectors.column(r).sum().powi(2) / eig.eigenvalues[r])
        .sum();
    if quad > 0.0 && quad.is_finite() {
        (0.985 / quad.sqrt()).min(0.985)
    } else {
        0.0
    }
}

struct FmmCalibLayout {
    ois_vol_indices: Vec<usize>,
    ibor_vol_indices: Vec<usize>,
    calibrate_vov: bool,
    calibrate_rho: bool,
    rho_bound: f64,
}

impl FmmCalibLayout {
    fn dim(&self) -> usize {
        self.ois_vol_indices.len()
            + self.ibor_vol_indices.len()
            + usize::from(self.calibrate_vov)
            + usize::from(self.calibrate_rho)
    }
    fn is_rho(&self, idx: usize) -> bool {
        self.calibrate_rho && idx + 1 == self.dim()
    }
    fn u_to_phys<S: Real>(&self, u: S, idx: usize) -> S {
        if self.is_rho(idx) {
            u.max_val(S::from_f64(-16.0))
                .min_val(S::from_f64(16.0))
                .tanh()
                * self.rho_bound
        } else {
            u.max_val(S::from_f64(-18.0))
                .min_val(S::from_f64(4.0))
                .exp()
                + 1e-6
        }
    }
    fn init_u(&self, m: &FmmRfrSvModel<f64>) -> Vec<f64> {
        let mut p: Vec<f64> = self
            .ois_vol_indices
            .iter()
            .map(|&k| m.ois_vols[k].max(1e-4))
            .collect();
        p.extend(
            self.ibor_vol_indices
                .iter()
                .map(|&k| m.ibor_vols[k].max(1e-4)),
        );
        if self.calibrate_vov {
            p.push(
                match m.dynamics {
                    FmmSvDynamics::HestonCir { xi_v, .. } => xi_v,
                    FmmSvDynamics::DisplacedSabr { nu } => nu,
                }
                .max(1e-3),
            );
        }
        if self.calibrate_rho {
            p.push(m.corr_rv(0));
        }
        p.iter()
            .enumerate()
            .map(|(i, &v)| {
                if self.is_rho(i) {
                    (v / self.rho_bound).clamp(-0.995, 0.995).atanh()
                } else {
                    (v - 1e-6).max(1e-5).ln().clamp(-14.0, 2.5)
                }
            })
            .collect()
    }
    fn is_feasible(&self, th: &[f64]) -> bool {
        th.iter().enumerate().all(|(i, &v)| {
            v.is_finite()
                && if self.is_rho(i) {
                    v.abs() < self.rho_bound
                } else {
                    v > 1e-7
                }
        })
    }
    fn apply_theta<S: Real>(&self, base: &FmmRfrSvModel<S>, theta: &[S]) -> FmmRfrSvModel<S> {
        let (mut mdl, mut off) = (base.clone(), 0);
        for &k in &self.ois_vol_indices {
            mdl.ois_vols[k] = theta[off];
            off += 1;
        }
        for &k in &self.ibor_vol_indices {
            mdl.ibor_vols[k] = theta[off];
            off += 1;
        }
        if self.calibrate_vov {
            let vov = theta[off];
            off += 1;
            mdl.dynamics = match mdl.dynamics {
                FmmSvDynamics::HestonCir {
                    v0,
                    kappa_v,
                    theta_v,
                    ..
                } => FmmSvDynamics::HestonCir {
                    v0,
                    kappa_v,
                    theta_v,
                    xi_v: vov,
                },
                FmmSvDynamics::DisplacedSabr { .. } => FmmSvDynamics::DisplacedSabr { nu: vov },
            };
        }
        if self.calibrate_rho {
            let (rho, dim) = (theta[off], 2 * mdl.num_periods() + 1);
            for i in 1..dim {
                (mdl.correlation[i], mdl.correlation[i * dim]) = (rho, rho);
            }
        }
        mdl
    }
}

impl FmmCalibrationInstrument {
    fn unit_strip_prices<S: Real>(
        self,
        m: &FmmRfrSvModel<S>,
        ks: &[S],
    ) -> Result<Vec<S>, RatesError> {
        use FmmCalibrationInstrument::*;
        let cap = |k, kind, c| {
            Ok(price_caplet_strip_core(m, k, kind, S::one(), ks, c, false)?
                .0
                .prices)
        };
        let swp = |a, b, t, kind, p| {
            Ok(price_swaption_strip_core(m, a, b, t, kind, S::one(), ks, p, false)?.prices)
        };
        match self {
            OisCaplet {
                period_idx: k,
                rate_type: rt,
                is_caplet: c,
            } => cap(k, FmmCapletKind::Ois(rt), c),
            IborCaplet {
                period_idx: k,
                is_caplet: c,
            } => cap(k, FmmCapletKind::Ibor, c),
            OisSwaption {
                start_idx: a,
                end_idx: b,
                exercise_time: t,
                rate_type: rt,
                is_payer: p,
            } => swp(a, b, t, FmmSwaptionKind::Ois(rt), p),
            IborSwaption {
                start_idx: a,
                end_idx: b,
                exercise_time: t,
                is_payer: p,
            } => swp(a, b, t, FmmSwaptionKind::Ibor, p),
        }
    }
}

type QuoteGroup = (FmmCalibrationInstrument, Vec<usize>);

fn group_quotes<T: Real>(quotes: &[FmmCalibrationQuote<T>]) -> Vec<QuoteGroup> {
    let mut groups: Vec<QuoteGroup> = Vec::new();
    for (i, q) in quotes.iter().enumerate() {
        if let Some((_, indices)) = groups.iter_mut().find(|(inst, _)| *inst == q.instrument) {
            indices.push(i);
        } else {
            groups.push((q.instrument, vec![i]));
        }
    }
    groups
}

// Price each strike strip once and scatter back into caller order.
fn eval_calibration_prices<S: Real>(
    model: &FmmRfrSvModel<S>,
    groups: &[QuoteGroup],
    notionals: &[S],
    strikes: &[S],
) -> Result<Vec<S>, RatesError> {
    let mut prices = vec![S::zero(); strikes.len()];
    for (inst, indices) in groups {
        let ks: Vec<S> = indices.iter().map(|&i| strikes[i]).collect();
        for (&i, unit) in indices.iter().zip(inst.unit_strip_prices(model, &ks)?) {
            prices[i] = notionals[i] * unit;
        }
    }
    Ok(prices)
}

/// Calibrates an [`FmmRfrSvModel`] to OIS caplet, in-arrears caplet, IBOR caplet, and swaption
/// smile quotes via [`ql_math::levenberg_marquardt`] on `f64`, lifting exact `<T: Real>`
/// derivatives via [`IftSystemSensitivity`] inside [`TapeScope::rollback_on_err`].
pub fn try_calibrate_fmm_rfr_sv<T: Real>(
    initial_model: &FmmRfrSvModel<T>,
    quotes: &[FmmCalibrationQuote<T>],
    cfg: &FmmCalibrationConfig,
) -> Result<FmmCalibrationResult<T>, RatesError> {
    TapeScope::rollback_on_err(|| calibrate_fmm_inner(initial_model, quotes, cfg))
}

fn calibrate_fmm_inner<T: Real>(
    init: &FmmRfrSvModel<T>,
    quotes: &[FmmCalibrationQuote<T>],
    cfg: &FmmCalibrationConfig,
) -> Result<FmmCalibrationResult<T>, RatesError> {
    init.validate()?;
    let m = init.num_periods();
    if !cfg.tol.is_finite() || cfg.tol <= 0.0 || cfg.max_iter == 0 {
        return Err(invalid("invalid tol or max_iter in FmmCalibrationConfig"));
    }
    for idxs in [
        &cfg.calibrate_ois_vol_indices,
        &cfg.calibrate_ibor_vol_indices,
    ] {
        if idxs
            .iter()
            .enumerate()
            .any(|(p, &i)| i >= m || idxs[..p].contains(&i))
        {
            return Err(invalid("duplicate or out-of-bounds calibration vol index"));
        }
    }
    let layout = FmmCalibLayout {
        ois_vol_indices: cfg.calibrate_ois_vol_indices.clone(),
        ibor_vol_indices: cfg.calibrate_ibor_vol_indices.clone(),
        calibrate_vov: cfg.calibrate_vol_of_vol,
        calibrate_rho: cfg.calibrate_rho_v,
        rho_bound: psd_uniform_rho_bound(init),
    };
    if layout.calibrate_rho && layout.rho_bound <= 1e-6 {
        return Err(invalid(
            "rate correlation block admits no nonzero uniform SV correlation",
        ));
    }
    let (p_dim, m_q) = (layout.dim(), quotes.len());
    if p_dim == 0 || m_q < p_dim {
        return Err(invalid(
            "insufficient quotes or zero active calibration parameters",
        ));
    }
    if quotes.iter().any(|q| {
        !is_pos_finite(q.notional)
            || !q.strike.all_lanes_finite()
            || !q.market_price.all_lanes_finite()
            || q.market_price.val() < 0.
            || !q.weight.is_finite()
            || q.weight <= 0.0
    }) {
        return Err(invalid("invalid quote in try_calibrate_fmm_rfr_sv"));
    }

    let calibration = Calibration::new(
        quotes.iter().map(|q| (q.market_price, q.weight)),
        RatesError::InvalidInput,
    );
    let groups = group_quotes(quotes);
    let notionals: Vec<T> = quotes.iter().map(|q| q.notional).collect();
    let strikes: Vec<T> = quotes.iter().map(|q| q.strike).collect();
    let base = init.map_scalars(Real::val);
    let base_d8 = base.map_scalars(Dual::<8>::from_value);
    let n_d8 = map_slice(&notionals, |x| Dual::from_value(x.val()));
    let s_d8 = map_slice(&strikes, |x| Dual::from_value(x.val()));
    let eval_d8 = |theta: &[Dual<8>]| {
        eval_calibration_prices(&layout.apply_theta(&base_d8, theta), &groups, &n_d8, &s_d8)
    };
    let sol = calibration
        .solve(
            layout.init_u(&base),
            |u| {
                let theta: Vec<_> = u
                    .iter()
                    .enumerate()
                    .map(|(i, &v)| layout.u_to_phys(v, i))
                    .collect();
                eval_d8(&theta)
            },
            cfg.tol,
            cfg.max_iter,
        )
        .map_err(|e| invalid(format!("FMM LM calibration failed: {e}")))?;
    let theta = sol
        .iter()
        .enumerate()
        .map(|(i, &v)| layout.u_to_phys(v, i))
        .collect();
    let base_d2 = base.map_scalars(Dual2::<8>::from_value);
    let n_d2 = map_slice(&notionals, |x| Dual2::from_value(x.val()));
    let s_d2 = map_slice(&strikes, |x| Dual2::from_value(x.val()));
    let fit = calibration.polish::<8>(
        theta,
        cfg.tol,
        |th| layout.is_feasible(th),
        eval_d8,
        |th| eval_calibration_prices(&layout.apply_theta(&base_d2, th), &groups, &n_d2, &s_d2),
    )?;
    for (i, &v) in fit.theta.iter().enumerate() {
        let interior = v.is_finite()
            && if layout.is_rho(i) {
                v.abs() < 0.998 * layout.rho_bound
            } else {
                v > 2e-6 && v < 50.0
            };
        if !interior {
            return Err(invalid(
                "FMM calibration hit parameter boundary; unconstrained IFT is invalid",
            ));
        }
    }
    let live_non_market_inputs = init.has_any_derivative_lanes()
        || quotes.iter().any(|q| {
            q.strike.has_nonzero_derivative_lanes() || q.notional.has_nonzero_derivative_lanes()
        });
    let base_j1 = init.map_scalars(Jet1::constant);
    let n_j1 = map_slice(&notionals, Jet1::constant);
    let s_j1 = map_slice(&strikes, Jet1::constant);
    let theta = calibration.lift(
        &fit,
        live_non_market_inputs,
        |th| eval_calibration_prices(&layout.apply_theta(init, th), &groups, &notionals, &strikes),
        |th| eval_calibration_prices(&layout.apply_theta(&base_j1, th), &groups, &n_j1, &s_j1),
        |th| {
            let cast = |x: T| PriceJet::from_f64(x.val());
            let model = layout.apply_theta(&init.map_scalars(cast), th);
            eval_calibration_prices(
                &model,
                &groups,
                &map_slice(&notionals, cast),
                &map_slice(&strikes, cast),
            )
        },
    )?;
    let model = layout.apply_theta(init, &theta);
    model.validate()?;
    let pvs = eval_calibration_prices(&model, &groups, &notionals, &strikes)?;
    let (residuals, rmse, max_abs_error) = calibration.diagnostics(&pvs)?;
    Ok(FmmCalibrationResult {
        model,
        rmse,
        max_abs_error,
        residuals,
        sensitivity: fit.sensitivity,
        condition_number: fit.condition_number,
    })
}
