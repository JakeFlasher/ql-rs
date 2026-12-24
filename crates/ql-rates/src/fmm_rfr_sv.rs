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
use crate::rfr::{
    EffectiveSabrParams, RfrRateType, rfr_effective_variance_time, willems_backward_sabr_params,
};
use crate::sv_cheyette_swaption_cms::{Cplx, cplx_decay_ratio, cplx_log1p_over_x};
use nalgebra::{DMatrix, DVector, SymmetricEigen};
use ql_ad::{Dual, Dual2, IftSystemSensitivity, Real, TapeScope};
use ql_curves::YieldTermStructure;
use ql_math::ou_moments::{decay_moment2, decay_ratio};
use ql_math::quadrature::{GaussLegendreRule, gauss_legendre};
use ql_math::{PhiloxRng, levenberg_marquardt};
use ql_vol::black76_with_difference;
use ql_vol::normal_sabr::sabr_z_over_chi;
use std::sync::OnceLock;

type Jet1<T> = crate::jet::Jet1<T, false>;

const CORR_SYM_TOL: f64 = 1e-10;
const CORR_PSD_TOL: f64 = -1e-10;
const ACCRUAL_RICCATI_SUBSTEPS: usize = 8;

#[inline]
fn invalid(msg: impl Into<String>) -> RatesError {
    RatesError::InvalidInput(msg.into())
}

fn gl6_rule() -> &'static GaussLegendreRule {
    static RULE: OnceLock<GaussLegendreRule> = OnceLock::new();
    RULE.get_or_init(|| gauss_legendre(6))
}

fn gl24_rule() -> &'static GaussLegendreRule {
    static RULE: OnceLock<GaussLegendreRule> = OnceLock::new();
    RULE.get_or_init(|| gauss_legendre(24))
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
    let mut primal = DMatrix::zeros(dim, dim);
    for i in 0..dim {
        for j in 0..dim {
            let e = corr[i * dim + j];
            if !e.all_lanes_finite()
                || !(-1.0 - CORR_SYM_TOL..=1.0 + CORR_SYM_TOL).contains(&e.val())
            {
                return Err(invalid("non-finite or out-of-range FMM correlation entry"));
            }
            primal[(i, j)] = e.val();
        }
        if (primal[(i, i)] - 1.0).abs() > CORR_SYM_TOL {
            return Err(invalid("FMM correlation diagonal must equal 1"));
        }
        for j in 0..i {
            if (primal[(i, j)] - primal[(j, i)]).abs() > CORR_SYM_TOL {
                return Err(invalid("FMM correlation matrix must be symmetric"));
            }
            let avg = 0.5 * (primal[(i, j)] + primal[(j, i)]);
            (primal[(i, j)], primal[(j, i)]) = (avg, avg);
        }
    }
    let min_eig = SymmetricEigen::new(primal)
        .eigenvalues
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    if !min_eig.is_finite() || min_eig < CORR_PSD_TOL {
        return Err(invalid(format!(
            "non-PSD correlation (min_eig = {min_eig:.3e})"
        )));
    }
    Ok(())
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
                r0.push((pd / pd1 - T::one()) / tau);
                l0.push((pf / pf1 - T::one()) / tau);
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
            ((t1 - t) / (t1 - t0)).powf(self.decay_exponents[period_idx])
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
                || 1.0 + self.tau(k) * r.val() <= 0.0
                || 1.0 - self.tau(k) * dr.val() < 0.0
                || (r + dr).val() <= 0.0
                || (l + dl).val() <= 0.0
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
                let f = T::one() + self.initial_ois_forwards[k] * self.tau(k);
                if !is_pos_finite(f) {
                    return Err(invalid("non-positive OIS compounding factor"));
                }
                df /= f;
            }
            Ok(df)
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
                let f = T::one() + rk * self.tau(k);
                if !is_pos_finite(f) {
                    return Err(invalid("non-positive bond compounding factor"));
                }
                if inv {
                    prod /= f;
                } else {
                    prod *= f;
                }
            }
            Ok(prod)
        })
    }

    /// Discrete OIS bank account `B_d(T_{node}) = P^d(0, T_0)^{-1} prod_{k=0}^{node-1} (1 + tau_k R_k)`.
    pub fn ois_bank_account_at_node(&self, state_r: &[T], node: usize) -> Result<T, RatesError> {
        TapeScope::rollback_on_err(|| {
            if !is_pos_finite(self.initial_df_t0) {
                return Err(invalid("invalid initial_df_t0"));
            }
            Ok(self.extended_ois_bond(state_r, node, 0)? / self.initial_df_t0)
        })
    }

    fn par_swap_inner(
        &self,
        start_idx: usize,
        end_idx: usize,
        is_ibor: bool,
    ) -> Result<(T, T), RatesError> {
        TapeScope::rollback_on_err(|| {
            validate_tenors(&self.tenor_times)?;
            if start_idx >= end_idx
                || end_idx > self.num_periods()
                || self.initial_ois_forwards.len() < end_idx
                || (is_ibor && self.initial_ibor_forwards.len() < end_idx)
            {
                return Err(invalid("invalid swap period bounds [start_idx, end_idx]"));
            }
            let df_start = self.initial_ois_df(start_idx)?;
            let (mut df, mut ann, mut float_pv) = (df_start, T::zero(), T::zero());
            for k in start_idx..end_idx {
                let tau = self.tau(k);
                let f = T::one() + self.initial_ois_forwards[k] * tau;
                if !is_pos_finite(f) {
                    return Err(invalid("non-positive OIS compounding factor"));
                }
                df /= f;
                ann += df * tau;
                if is_ibor {
                    let lk = self.initial_ibor_forwards[k];
                    if !lk.all_lanes_finite() {
                        return Err(invalid("non-finite IBOR forward"));
                    }
                    float_pv += df * tau * lk;
                }
            }
            let num = if is_ibor { float_pv } else { df_start - df };
            Ok((num / ann, ann))
        })
    }

    /// Initial OIS par swap rate `S_{a,b}^{OIS}(0)` and OIS annuity `A_{a,b}(0)`.
    pub fn ois_par_swap_rate_and_annuity(
        &self,
        start_idx: usize,
        end_idx: usize,
    ) -> Result<(T, T), RatesError> {
        self.par_swap_inner(start_idx, end_idx, false)
    }

    /// Initial multi-curve IBOR par swap rate `S_{a,b}^{IBOR}(0)` and OIS annuity `A_{a,b}(0)`.
    pub fn ibor_par_swap_rate_and_annuity(
        &self,
        start_idx: usize,
        end_idx: usize,
    ) -> Result<(T, T), RatesError> {
        self.par_swap_inner(start_idx, end_idx, true)
    }

    /// Fair OIS/IBOR basis spread `S_{a,b}^{IBOR}(0) - S_{a,b}^{OIS}(0)` over `[T_a, T_b]`.
    pub fn fair_ois_ibor_basis_spread(
        &self,
        start_idx: usize,
        end_idx: usize,
    ) -> Result<T, RatesError> {
        TapeScope::rollback_on_err(|| {
            let (s_ois, _) = self.par_swap_inner(start_idx, end_idx, false)?;
            let (s_ibor, _) = self.par_swap_inner(start_idx, end_idx, true)?;
            Ok(s_ibor - s_ois)
        })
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
    if t_a >= period_end - 1e-15 {
        return (0.0, 0.0, 0.0);
    }
    if t_b <= period_start + 1e-15 {
        return (1.0, 1.0, 0.0);
    }
    let span = t_b - t_a;
    if span <= 1e-15 {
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
        let du = ua - ub;
        if du <= 1e-15 {
            let g = ua.powf(q);
            return (g, g * g, 0.0);
        }
        if (q - 1.0).abs() <= 1e-14 {
            return (
                0.5 * (ua + ub),
                (ua * ua + ua * ub + ub * ub) / 3.0,
                du / 12.0_f64.sqrt(),
            );
        }
        if ua > 0.0 && du <= 0.1 * ua {
            let gl = gl6_rule();
            let (mid, half) = (0.5 * (ua + ub), 0.5 * du);
            let mut vals = [0.0; 6];
            let mut g1 = 0.0;
            for (i, (&x, &w)) in gl.nodes().iter().zip(gl.weights().iter()).enumerate() {
                vals[i] = (mid + half * x).powf(q);
                g1 += 0.5 * w * vals[i];
            }
            let var = gl
                .weights()
                .iter()
                .enumerate()
                .fold(0.0, |acc, (i, &w)| acc + 0.5 * w * (vals[i] - g1).powi(2))
                .max(0.0);
            return (g1, g1 * g1 + var, var.sqrt());
        }
        let g1 = (ua.powf(q + 1.0) - ub.powf(q + 1.0)) / ((q + 1.0) * du);
        let g2 = (ua.powf(2.0 * q + 1.0) - ub.powf(2.0 * q + 1.0)) / ((2.0 * q + 1.0) * du);
        (g1, g2, (g2 - g1 * g1).max(0.0).sqrt())
    };
    if l_pre <= 1e-15 && l_post <= 1e-15 {
        return in_moments(in_a, in_b);
    }
    let (g1_in, g2_in, _) = if l_in > 1e-15 {
        in_moments(in_a, in_b)
    } else {
        (0.0, 0.0, 0.0)
    };
    let g1 = (l_pre + l_in * g1_in) / span;
    let g2 = (l_pre + l_in * g2_in) / span;
    (g1, g2, (g2 - g1 * g1).max(0.0).sqrt())
}

#[derive(Copy, Clone, Debug)]
struct RiccatiSegment<T: Real> {
    dt: f64,
    decay_rms: f64,
    sigma: T,
    rho: T,
    tilde_kappa_v: T,
}

fn build_piecewise_grid(
    tenors: &[f64],
    t_end: f64,
    accrual_period: Option<usize>,
    n_acc_sub: usize,
) -> Vec<f64> {
    let mut grid = vec![0.0, t_end];
    grid.extend(
        tenors
            .iter()
            .copied()
            .filter(|&t| t > 1e-14 && t < t_end - 1e-14),
    );
    if let Some(k) = accrual_period {
        let (t0, t1) = (tenors[k].max(0.0), tenors[k + 1].min(t_end));
        if t1 > t0 + 1e-14 && n_acc_sub > 1 {
            let dt = (t1 - t0) / n_acc_sub as f64;
            for step in 1..n_acc_sub {
                grid.push(t0 + step as f64 * dt);
            }
        }
    }
    grid.sort_by(f64::total_cmp);
    grid.dedup_by(|a, b| (*a - *b).abs() <= 1e-13);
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
            / (T::one() + r * tau);
        sum += tail_weights.map(|w| w[j]).unwrap_or_else(T::one) * ratio * model.corr_rv(j);
    }
    sum
}

#[derive(Copy, Clone)]
struct CirParams<T: Real> {
    v0: T,
    kt: T,
    xi: T,
}

#[derive(Copy, Clone)]
struct RateStripInput<'a, T: Real> {
    fwd: T,
    disp: T,
    vol: T,
    rho: T,
    scale: T,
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
) -> Vec<RiccatiSegment<T>> {
    if inp.t_end <= 1e-15 {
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
        if dt <= 1e-15 {
            return None;
        }
        let (decay_rms, sigma, rho) = match inp.accrual_period {
            Some(k) => {
                let (g1, g2, _) = accrual_decay_moments(
                    model.tenor_times[k],
                    model.tenor_times[k + 1],
                    model.decay_exponents[k],
                    w[0],
                    w[1],
                );
                let rms = g2.sqrt();
                if rms <= 1e-15 {
                    (0.0, T::zero(), T::zero())
                } else {
                    (rms, inp.vol * rms, inp.rho * (g1 / rms))
                }
            }
            None => (1.0, inp.vol, inp.rho),
        };
        let rho_clamped = if rho.val() > 1.0 {
            T::one()
        } else if rho.val() < -1.0 {
            -T::one()
        } else {
            rho
        };
        let girs = frozen_girsanov_v_sum(model, w[0], w[1], inp.girs_max_idx, inp.tail_weights);
        Some(RiccatiSegment {
            dt,
            decay_rms,
            sigma,
            rho: rho_clamped,
            tilde_kappa_v: kappa_v + xi_v * girs,
        })
    })
    .collect()
}

fn piecewise_expected_unit_variance<T: Real>(
    v0: T,
    kappa_theta: T,
    segments: &[RiccatiSegment<T>],
) -> T {
    let (mut v_cur, mut w_unit) = (v0, T::zero());
    for seg in segments {
        let u = seg.tilde_kappa_v * seg.dt;
        let v_avg = v_cur * decay_ratio(u) + kappa_theta * (decay_moment2(u) * seg.dt);
        w_unit += v_avg * (seg.decay_rms * seg.decay_rms * seg.dt);
        v_cur = v_cur * (-u).exp() + kappa_theta * (decay_ratio(u) * seg.dt);
    }
    w_unit
}

/// Exact 2nd-order Riccati ODE step around `(beta, xi^2) -> (0, 0)`, avoiding `0/0` in
/// `sqrt_cut_plane` while preserving exact `Dual`, `Dual2`, and `TapeVar` derivatives at
/// `kappa_v == 0, xi_v == 0`.
#[inline]
fn small_param_riccati_step<T: Real>(
    c_acc: &mut Cplx<T>,
    d_cur: &mut Cplx<T>,
    beta: Cplx<T>,
    gamma: Cplx<T>,
    xi2: T,
    kt: T,
    dt: f64,
) {
    let dt2 = dt * dt;
    let dt3 = dt2 * dt;
    let dt4 = dt2 * dt2;
    let d0 = *d_cur;
    let d0_sq = d0.mul(d0);
    let d0_g = d0.mul(gamma);
    let g_sq = gamma.mul(gamma);
    let i1 = d0.scale_f64(dt).add(gamma.scale_f64(0.5 * dt2));
    let j1 = d0.scale_f64(0.5 * dt2).add(gamma.scale_f64(dt3 / 6.0));
    let i2 = d0_sq
        .scale_f64(dt)
        .add(d0_g.scale_f64(dt2))
        .add(g_sq.scale_f64(dt3 / 3.0));
    let j2 = d0_sq
        .scale_f64(0.5 * dt2)
        .add(d0_g.scale_f64(dt3 / 3.0))
        .add(g_sq.scale_f64(dt4 / 12.0));
    let k1 = d0.scale_f64(dt3 / 6.0).add(gamma.scale_f64(dt4 / 24.0));
    let b2 = beta.mul(beta);
    let d_next = d0
        .add(gamma.scale_f64(dt))
        .sub(beta.mul(i1))
        .add(i2.scale(xi2 * 0.5))
        .add(b2.mul(j1));
    let int_d = i1
        .sub(beta.mul(j1))
        .add(j2.scale(xi2 * 0.5))
        .add(b2.mul(k1));
    *c_acc = c_acc.add(int_d.scale(kt));
    *d_cur = d_next;
}

/// Backward Mikhailov--Nogel (Albrecher little-trap `|g| < 1`) piecewise-constant Riccati step
/// along the Lewis (2001) damped contour `w = u - i / 2`, smooth at `xi_v == 0` and `kappa_v == 0`.
fn eval_lewis_riccati_exponent<T: Real>(
    cir: CirParams<T>,
    segments: &[RiccatiSegment<T>],
    u: f64,
) -> Result<Cplx<T>, RatesError> {
    let xi2 = cir.xi * cir.xi;
    let half_u2q = 0.5 * (u * u + 0.25);
    let (mut c_acc, mut d_cur) = (Cplx::<T>::zero(), Cplx::<T>::zero());
    for seg in segments.iter().rev() {
        let (dt, sig) = (seg.dt, seg.sigma);
        let rxs = seg.rho * cir.xi * sig;
        let beta = Cplx::new(seg.tilde_kappa_v - rxs * 0.5, -rxs * u);
        let gamma = Cplx::from_real(-(sig * sig * half_u2q));
        let disc = beta.mul(beta).sub(gamma.scale(xi2 * 2.0));
        if disc.primal_norm_sq() <= 1e-30 && beta.primal_norm_sq() <= 1e-30 {
            small_param_riccati_step(&mut c_acc, &mut d_cur, beta, gamma, xi2, cir.kt, dt);
            continue;
        }
        let d_root = disc.sqrt_cut_plane();
        let d_dt = d_root.scale_f64(dt);
        let exp_neg_d = Cplx::new(-d_dt.re, -d_dt.im).exp();
        let s_d = cplx_decay_ratio(d_dt).scale_f64(dt);
        let beta_plus_d = beta.add(d_root);
        let r_minus = if beta.re.val() >= 0.0 || xi2.val() <= 1e-16 {
            if beta_plus_d.primal_norm_sq() <= 1e-24 {
                small_param_riccati_step(&mut c_acc, &mut d_cur, beta, gamma, xi2, cir.kt, dt);
                continue;
            }
            gamma.scale_f64(2.0).div(beta_plus_d)
        } else {
            beta.sub(d_root).scale(T::one() / xi2)
        };
        let eta_r = r_minus.sub(d_cur).scale_f64(0.5);
        let w = eta_r.mul(s_d).scale(xi2);
        let denom = Cplx::one().add(w);
        if denom.primal_norm_sq() <= 1e-28 {
            return Err(invalid("singular Riccati denominator in FMM CF"));
        }
        let c_tilde = gamma.sub(r_minus.mul(d_cur).scale(xi2 * 0.5));
        let d_next = d_cur.mul(exp_neg_d).add(c_tilde.mul(s_d)).div(denom);
        let int_d = r_minus
            .scale_f64(dt)
            .sub(eta_r.mul(s_d).scale_f64(2.0).mul(cplx_log1p_over_x(w)));
        c_acc = c_acc.add(int_d.scale(cir.kt));
        d_cur = d_next;
    }
    Ok(c_acc.add(d_cur.scale(cir.v0)))
}

/// Real backward Riccati log-Laplace transform `ln E[exp(-z * W)]` for integrated variance
/// `W = int gamma(t)^2 V_t dt`, used to compute the exact `sigma -> 0+` ATM Heston vega ratio
/// `E[sqrt(W)] / sqrt(E[W])`.
fn cir_integrated_var_log_laplace<T: Real>(
    cir: CirParams<T>,
    segments: &[RiccatiSegment<T>],
    z: f64,
) -> T {
    let xi2 = cir.xi * cir.xi;
    let (mut c_acc, mut d_cur) = (T::zero(), T::zero());
    for seg in segments.iter().rev() {
        let dt = seg.dt;
        let beta = seg.tilde_kappa_v;
        let gamma = T::from_f64(-(z * seg.decay_rms * seg.decay_rms));
        let disc = beta * beta - gamma * (xi2 * 2.0);
        if disc.val() <= 1e-30 && beta.val().abs() <= 1e-15 {
            let dt2 = dt * dt;
            let i1 = d_cur * dt + gamma * (0.5 * dt2);
            c_acc += i1 * cir.kt;
            d_cur += gamma * dt;
            continue;
        }
        let d_root = disc.sqrt();
        let d_dt = d_root * dt;
        let exp_neg_d = (-d_dt).exp();
        let s_d = decay_ratio(d_dt) * dt;
        let beta_plus_d = beta + d_root;
        let r_minus = if beta.val() >= 0.0 || xi2.val() <= 1e-16 {
            (gamma * 2.0) / beta_plus_d
        } else {
            (beta - d_root) / xi2
        };
        let eta_r = (r_minus - d_cur) * 0.5;
        let w = eta_r * s_d * xi2;
        let denom = T::one() + w;
        let c_tilde = gamma - r_minus * d_cur * (xi2 * 0.5);
        let d_next = (d_cur * exp_neg_d + c_tilde * s_d) / denom;
        let log1p_over_x = if w.val().abs() <= 1e-6 {
            T::one() - w * 0.5 + (w * w) / 3.0 - (w * w * w) * 0.25
        } else {
            w.ln_1p() / w
        };
        let int_d = r_minus * dt - eta_r * s_d * 2.0 * log1p_over_x;
        c_acc += int_d * cir.kt;
        d_cur = d_next;
    }
    c_acc + d_cur * cir.v0
}

/// Exact Jensen ratio `E[sqrt(W)] / sqrt(E[W])` via Schilling's Laplace identity for `sqrt(W)`.
fn heston_jensen_sqrt_ratio<T: Real>(
    cir: CirParams<T>,
    segments: &[RiccatiSegment<T>],
    w_unit: T,
) -> T {
    if w_unit.val() <= 0.0 || (cir.xi.val() == 0.0 && !cir.xi.has_nonzero_derivative_lanes()) {
        return T::one();
    }
    let w0 = w_unit.val();
    let gl = gl24_rule();
    let mut integral = T::zero();
    for (&x, &wt) in gl.nodes().iter().zip(gl.weights().iter()) {
        // Map [-1, 1] -> t in (0, 1), s = t / (1 - t) in (0, inf).
        let t = 0.5 * (x + 1.0);
        let omt = 1.0 - t;
        if t <= 1e-14 || omt <= 1e-14 {
            continue;
        }
        let s = t / omt;
        let s2 = s * s;
        let z = s2 / w0;
        let e_sv = cir_integrated_var_log_laplace(cir, segments, z);
        let e_det = -(w_unit * z);
        let diff = if e_det.val() < -700.0 && e_sv.val() < -700.0 {
            T::zero()
        } else if e_det.val() < -500.0 {
            e_sv.exp() - e_det.exp()
        } else {
            (e_sv - e_det).exp_m1() * e_det.exp()
        };
        // ds / s^2 = dt / (s^2 * (1 - t)^2) = dt / t^2, with dt = 0.5 * wt.
        integral += diff * (0.5 * wt / (t * t));
    }
    T::one() - integral * std::f64::consts::FRAC_2_SQRT_PI * 0.5
}

fn build_lewis_panels(u0: f64, u_max: f64, max_k_abs: f64) -> (Vec<(f64, f64)>, f64) {
    let mut max_du = if max_k_abs > 1e-12 {
        (6.0 * std::f64::consts::PI) / 2.0_f64.powi(max_k_abs.log2().ceil() as i32)
    } else {
        f64::INFINITY
    };
    let mut panels = vec![(0.0, u0)];
    let mut u_lo = u0;
    while u_lo < u_max - 1e-12 * u0 {
        let u_hi = (u_lo * 2.0).min(u_max);
        panels.push((u_lo, u_hi));
        u_lo = u_hi;
    }
    let total_sub: usize = panels
        .iter()
        .map(|&(a, b)| {
            if max_du.is_finite() {
                ((b - a) / max_du).ceil().max(1.0) as usize
            } else {
                1
            }
        })
        .sum();
    if total_sub > 512 {
        max_du = (u_max / 512usize.saturating_sub(panels.len()).max(1) as f64).max(max_du);
    }
    (panels, max_du)
}

fn price_heston_lewis_strip<T: Real>(
    inp: &RateStripInput<'_, T>,
    cir: CirParams<T>,
    segments: &[RiccatiSegment<T>],
) -> Result<(Vec<T>, Vec<T>), RatesError> {
    let y0 = inp.fwd + inp.disp;
    let w_unit = piecewise_expected_unit_variance(cir.v0, cir.kt, segments);
    let sig_tot = if w_unit.val() > 0.0 {
        inp.vol * w_unit.sqrt()
    } else {
        T::zero()
    };
    let w_tot = sig_tot * sig_tot;
    let n_k = inp.strikes.len();
    let mut rows: Vec<(T, T, T, bool)> = Vec::with_capacity(n_k);
    let zero_vol_sv_ratio =
        if sig_tot.val() <= 1e-14 && sig_tot.has_nonzero_derivative_lanes() && cir.xi.val() > 0.0 {
            Some(heston_jensen_sqrt_ratio(cir, segments, w_unit))
        } else {
            None
        };
    for &k in inp.strikes {
        let (kd, diff) = (k + inp.disp, inp.fwd - k);
        if kd.val() <= 0.0 {
            let ex = if inp.is_call { diff } else { T::zero() };
            rows.push((ex, T::zero(), T::zero(), false));
            continue;
        }
        let intr = (if inp.is_call { diff } else { -diff }).max_val(T::zero());
        let bs = if sig_tot.val() <= 1e-15 && !sig_tot.has_nonzero_derivative_lanes() {
            intr
        } else {
            black76_with_difference(y0, kd, diff, sig_tot, T::one(), inp.is_call)
        };
        let k_log = (y0 / kd).ln();
        let extreme_wing = k_log.val().abs() > 40.0;
        let act = sig_tot.val() > 1e-14 && !extreme_wing;
        let base_val = if extreme_wing {
            intr
        } else if let Some(ratio) = zero_vol_sv_ratio {
            if diff.val().abs() <= 1e-12 * y0.val().max(1.0) {
                bs * ratio
            } else {
                bs
            }
        } else {
            bs
        };
        rows.push((
            base_val,
            if act { k_log } else { T::zero() },
            if act {
                y0.sqrt() * kd.sqrt()
            } else {
                T::zero()
            },
            act,
        ));
    }
    let bs_u: Vec<T> = rows.iter().map(|r| r.0).collect();
    if !rows.iter().any(|r| r.3) || (cir.xi.val() == 0.0 && !cir.xi.has_nonzero_derivative_lanes())
    {
        if bs_u.iter().any(|u| !u.all_lanes_finite()) {
            return Err(invalid("non-finite Black/SV option value"));
        }
        return Ok((bs_u.clone(), bs_u));
    }
    let u0 = 2.0_f64.powi(
        (1.5 / sig_tot.val().max(1e-14))
            .clamp(0.5, 1e15)
            .log2()
            .round() as i32,
    );
    let u_cap = u0 * 65_536.0;
    let p_cir = CirParams {
        v0: cir.v0.val(),
        kt: cir.kt.val(),
        xi: cir.xi.val(),
    };
    let p_segs: Vec<_> = segments
        .iter()
        .map(|s| RiccatiSegment {
            dt: s.dt,
            decay_rms: s.decay_rms,
            sigma: s.sigma.val(),
            rho: s.rho.val(),
            tilde_kappa_v: s.tilde_kappa_v.val(),
        })
        .collect();
    let mut u_max = u0 * 4.0;
    while u_max < u_cap {
        let e_bs = -0.5 * w_tot.val() * (u_max * u_max + 0.25);
        if e_bs < -40.0 && eval_lewis_riccati_exponent(p_cir, &p_segs, u_max)?.re < -40.0 {
            break;
        }
        u_max *= 2.0;
    }
    let max_k = rows
        .iter()
        .filter(|r| r.3)
        .map(|r| r.1.val().abs())
        .fold(0.0, f64::max);
    let (panels, max_du) = build_lewis_panels(u0, u_max.min(u_cap), max_k);
    let gl = gl24_rule();
    let mut sv_adj = vec![T::zero(); n_k];
    for &(lo, hi) in &panels {
        let span = hi - lo;
        let n_sub = if max_du.is_finite() {
            (span / max_du).ceil().max(1.0) as usize
        } else {
            1
        };
        let (sub_du, half) = (span / n_sub as f64, 0.5 * span / n_sub as f64);
        for sub in 0..n_sub {
            let mid = lo + (sub as f64 + 0.5) * sub_du;
            for (&xi, &wi) in gl.nodes().iter().zip(gl.weights().iter()) {
                let u = mid + half * xi;
                let u2_q = u * u + 0.25;
                let e_bs = -(w_tot * (0.5 * u2_q));
                let e_sv = eval_lewis_riccati_exponent(cir, segments, u)?;
                if e_bs.val() < -700.0 && e_sv.re.val() < -700.0 {
                    continue;
                }
                let phi_diff = if e_bs.val() < -750.0 {
                    e_sv.exp()
                } else if e_bs.val() < -500.0 {
                    e_sv.exp().sub(Cplx::from_real(e_bs.exp()))
                } else {
                    Cplx::new(e_sv.re - e_bs, e_sv.im).expm1().scale(e_bs.exp())
                };
                let coeff = phi_diff.scale_f64((wi * half * std::f64::consts::FRAC_1_PI) / u2_q);
                for (i, r) in rows.iter().enumerate() {
                    if r.3 {
                        let phase = r.1 * u;
                        sv_adj[i] += phase.cos() * coeff.re - phase.sin() * coeff.im;
                    }
                }
            }
        }
    }
    let mut sv_u = Vec::with_capacity(n_k);
    for (i, (&k, r)) in inp.strikes.iter().zip(&rows).enumerate() {
        if !r.3 {
            sv_u.push(r.0);
            continue;
        }
        let intr = (if inp.is_call {
            inp.fwd - k
        } else {
            k - inp.fwd
        })
        .max_val(T::zero());
        let upper = if inp.is_call { y0 } else { k + inp.disp };
        let raw_unit = r.0 - r.2 * sv_adj[i];
        let unit = if raw_unit.val() < intr.val() {
            intr
        } else if raw_unit.val() > upper.val() {
            upper
        } else {
            raw_unit
        };
        if !unit.all_lanes_finite() {
            return Err(invalid("non-finite Lewis option value"));
        }
        sv_u.push(unit);
    }
    Ok((bs_u, sv_u))
}

#[inline]
fn shifted_lognormal_sabr_vol<T: Real>(
    y0: T,
    kd: T,
    expiry: T,
    alpha: T,
    rho: T,
    nu: T,
) -> Result<T, RatesError> {
    let rho_c = rho
        .max_val(T::from_f64(-1.0 + 1e-14))
        .min_val(T::from_f64(1.0 - 1e-14));
    let corr = T::one()
        + expiry
            * (rho_c * nu * alpha * 0.25
                + (T::from_f64(2.0) - rho_c * rho_c * 3.0) * nu * nu / 24.0);
    if !corr.all_lanes_finite() || corr.val() <= 0.0 {
        return Err(invalid("non-positive or non-finite SABR Hagan correction"));
    }
    let log_m = (y0 / kd).ln();
    if alpha.val() <= 0.0 {
        let out = if alpha.val() == 0.0 && log_m.val().abs() <= 1e-15 {
            alpha * corr
        } else {
            T::zero()
        };
        return out
            .all_lanes_finite()
            .then_some(out)
            .ok_or_else(|| invalid("non-finite SABR implied volatility"));
    }
    let sv = if nu.val() * log_m.val().abs() > 1e140 * alpha.val() {
        let abs_lm = log_m.abs();
        let denom_rho = if log_m.val() >= 0.0 {
            T::one() - rho_c
        } else {
            T::one() + rho_c
        };
        let chi_abs = (nu * abs_lm * 2.0).ln() - alpha.ln() - denom_rho.ln();
        if !chi_abs.all_lanes_finite() || chi_abs.val() <= 0.0 {
            return Err(invalid("non-finite extreme-wing SABR implied volatility"));
        }
        (nu * abs_lm / chi_abs) * corr
    } else {
        alpha * sabr_z_over_chi((nu / alpha) * log_m, rho_c) * corr
    };
    if !sv.all_lanes_finite() || sv.val() < 0.0 {
        return Err(invalid("non-finite or negative SABR implied volatility"));
    }
    Ok(sv)
}

fn sabr_girsanov_vol_scale<T: Real>(
    model: &FmmRfrSvModel<T>,
    nu: T,
    inp: &RateStripInput<'_, T>,
) -> T {
    if inp.t_end <= 1e-15 || (nu.val() == 0.0 && !nu.has_nonzero_derivative_lanes()) {
        return T::one();
    }
    let (mut log_m, mut num, mut den) = (T::zero(), T::zero(), 0.0);
    for w in build_piecewise_grid(&model.tenor_times, inp.t_end, inp.accrual_period, 8).windows(2) {
        let dt = w[1] - w[0];
        if dt <= 1e-15 {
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
    if den <= 1e-15 {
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

/// Shared analytical strike-strip pricer for both caplets and projected swaptions.
fn price_sv_rate_strip<T: Real>(
    model: &FmmRfrSvModel<T>,
    inp: &RateStripInput<'_, T>,
) -> Result<FmmCapletStripReport<T>, RatesError> {
    if inp.t_end <= 1e-15 {
        let intr: Vec<T> = inp
            .strikes
            .iter()
            .map(|&k| {
                inp.scale
                    * (if inp.is_call {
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
    match model.dynamics {
        FmmSvDynamics::HestonCir {
            v0,
            kappa_v,
            theta_v,
            xi_v,
        } => {
            let segs = build_heston_segments(model, kappa_v, xi_v, inp);
            let cir = CirParams {
                v0,
                kt: kappa_v * theta_v,
                xi: xi_v,
            };
            let (bs_u, sv_u) = price_heston_lewis_strip(inp, cir, &segs)?;
            Ok(FmmCapletStripReport {
                prices: sv_u.into_iter().map(|u| inp.scale * u).collect(),
                shifted_black_prices: bs_u.into_iter().map(|u| inp.scale * u).collect(),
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
                    let ex = if inp.is_call {
                        inp.scale * diff
                    } else {
                        T::zero()
                    };
                    (ex, ex)
                } else {
                    let sv = shifted_lognormal_sabr_vol(y0, kd, te, ah, rh, nh)?;
                    (
                        inp.scale
                            * black76_with_difference(
                                y0,
                                kd,
                                diff,
                                inp.vol,
                                inp.eff_black_time,
                                inp.is_call,
                            ),
                        inp.scale * black76_with_difference(y0, kd, diff, sv, te, inp.is_call),
                    )
                };
                if !b.all_lanes_finite() || !s.all_lanes_finite() {
                    return Err(invalid("non-finite DisplacedSabr option value"));
                }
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
            scale: notional * df * (t1 - t0),
            strikes,
            t_end,
            eff_black_time: te,
            accrual_period: acc_p,
            girs_max_idx: k,
            tail_weights: None,
            is_call: is_caplet,
        },
    )?;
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

/// Exact shifted-lognormal Black76 caplet reference for the deterministic `xi_v -> 0` / `nu -> 0` limit.
pub fn try_price_fmm_caplet_black76_limit<T: Real>(
    model: &FmmRfrSvModel<T>,
    spec: &FmmCapletSpec<T>,
) -> Result<T, RatesError> {
    TapeScope::rollback_on_err(|| {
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
        Ok(try_price_fmm_caplet(&det, spec)?.shifted_black_price)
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
    if start_idx >= end_idx
        || end_idx > model.num_periods()
        || !exercise_time.is_finite()
        || exercise_time <= 0.0
        || exercise_time > model.tenor_times[start_idx] + 1e-13
    {
        return Err(invalid("invalid swaption schedule or exercise_time"));
    }
    let (n, is_ibor) = (end_idx - start_idx, kind == FmmSwaptionKind::Ibor);
    let (r0, l0) = (&model.initial_ois_forwards, &model.initial_ibor_forwards);
    let (dr, dl) = (&model.ois_displacements, &model.ibor_displacements);
    let (vr, vl) = (&model.ois_vols, &model.ibor_vols);
    let df_start = model.initial_ois_df(start_idx)?;
    let (mut rel_dfs, mut d_cur, mut ann_rel) = (Vec::with_capacity(n), T::one(), T::zero());
    for (k, &rk) in r0.iter().enumerate().take(end_idx).skip(start_idx) {
        d_cur /= T::one() + rk * model.tau(k);
        rel_dfs.push(d_cur);
        ann_rel += d_cur * model.tau(k);
    }
    let d_end = *rel_dfs.last().unwrap();
    let (mut tail_a, mut tail_l) = (vec![T::zero(); n], vec![T::zero(); n]);
    let (mut acc_a, mut acc_l) = (T::zero(), T::zero());
    for l in (0..n).rev() {
        let w = rel_dfs[l] * model.tau(start_idx + l);
        acc_a += w;
        acc_l += w * l0[start_idx + l];
        (tail_a[l], tail_l[l]) = (acc_a, acc_l);
    }
    let par_swap_rate = if is_ibor { tail_l[0] } else { T::one() - d_end } / ann_rel;
    let (mut ds_dr, mut ds_dl) = (vec![T::zero(); n], vec![T::zero(); n]);
    let (mut disp_num, mut disp_den) = (T::zero(), T::zero());
    for l in 0..n {
        let k = start_idx + l;
        let tau = model.tau(k);
        let inv_1pr = T::one() / (T::one() + r0[k] * tau);
        if is_ibor {
            ds_dl[l] = rel_dfs[l] * tau / ann_rel;
            ds_dr[l] = (par_swap_rate * tail_a[l] - tail_l[l]) * tau * inv_1pr / ann_rel;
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
    if shifted_s0.val() <= 0.0 {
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
    let (eff_vol, single_active_rho) = if var_s.val() > 0.0 {
        (var_s.sqrt(), None)
    } else if n == 1 {
        let (c, w, r_v) = if is_ibor {
            (ibor_c[0], ibor_w[0], model.corr_lv(start_idx))
        } else {
            (ois_c[0], ois_w[0], model.corr_rv(start_idx))
        };
        if w.val() < 0.0 {
            (-c, Some(-r_v))
        } else {
            (c, Some(r_v))
        }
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
    } else if n == 1 {
        if is_ibor {
            model.corr_lv(start_idx)
        } else {
            model.corr_rv(start_idx)
        }
    } else if eff_vol.val() > 1e-14 {
        (cov_sv / eff_vol)
            .max_val(T::from_f64(-1.0 + 1e-12))
            .min_val(T::from_f64(1.0 - 1e-12))
    } else {
        T::zero()
    };
    let mut tail_w = vec![T::one(); end_idx];
    for l in 0..n {
        tail_w[start_idx + l] = tail_a[l] / ann_rel;
    }
    Ok((
        FmmSwaptionProjection {
            par_swap_rate,
            annuity: df_start * ann_rel,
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
            scale: notional * projection.annuity,
            strikes,
            t_end: exercise_time,
            eff_black_time: T::from_f64(exercise_time),
            accrual_period: None,
            girs_max_idx: end_idx - 1,
            tail_weights: Some(&tail_w),
            is_call: is_payer,
        },
    )?;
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
        let (s_ois, ann) = model.ois_par_swap_rate_and_annuity(spec.start_idx, spec.end_idx)?;
        let (s_ibor, _) = model.ibor_par_swap_rate_and_annuity(spec.start_idx, spec.end_idx)?;
        let diff = (s_ibor - s_ois) - spec.spread;
        let out = spec.notional * ann * if spec.receive_ibor { diff } else { -diff };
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
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct FmmMcConfig {
    pub n_paths: usize,
    pub steps_per_year: usize,
    pub min_steps_per_period: usize,
    pub measure: FmmMeasure,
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
    sum: T,
    count: usize,
    mean_p: f64,
    m2_p: f64,
}

impl<T: Real> PairAccumulator<T> {
    fn new() -> Self {
        Self {
            sum: T::zero(),
            count: 0,
            mean_p: 0.0,
            m2_p: 0.0,
        }
    }
    #[inline]
    fn push_pair(&mut self, y_pos: T, y_neg: T) {
        let avg = (y_pos + y_neg) * 0.5;
        self.sum += avg;
        self.count += 1;
        let x = avg.val();
        let d = x - self.mean_p;
        self.mean_p += d / self.count as f64;
        self.m2_p += d * (x - self.mean_p);
    }
    fn finish_checked(&self) -> Result<FmmMcEstimate<T>, RatesError> {
        let n = self.count.max(1) as f64;
        let value = self.sum / n;
        let std_error = if self.count > 1 {
            (self.m2_p / (n * (n - 1.0))).max(0.0).sqrt()
        } else {
            0.0
        };
        if !value.all_lanes_finite() || !std_error.is_finite() {
            return Err(invalid("non-finite FMM Monte Carlo estimate"));
        }
        Ok(FmmMcEstimate { value, std_error })
    }
}

#[inline]
fn smooth_pos_c2<T: Real>(x: T, eps: f64) -> T {
    if x.val() <= -eps {
        T::zero()
    } else if x.val() >= eps {
        x
    } else {
        let t = (x + eps) / (2.0 * eps);
        let t2 = t * t;
        t2 * t2 * (T::from_f64(5.0) - t * 6.0 + t2 * 2.0) * eps
    }
}

#[inline]
fn cir_exp_mean_gamma2<T: Real>(u: T) -> T {
    if u.val().abs() < 1e-3 {
        let u2 = u * u;
        T::from_f64(0.5)
            + u * (T::from_f64(1.0 / 12.0) - u2 * (T::from_f64(1.0 / 720.0) - u2 / 30_240.0))
    } else {
        (T::one() - decay_ratio(u)) / (-(-u).exp_m1())
    }
}

struct QeStepOutput<T: Real> {
    v_next: T,
    v_bar: T,
    i_v: T,
    u_gamma2_p1: T,
    gamma1: T,
    gamma2: T,
    m: T,
    sigma_s_sq: T,
    psi: T,
    big_b: T,
    p_exp: T,
    beta_exp: T,
    blend_w: T,
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn smooth_qe_variance_step<T: Real>(
    v_cur: T,
    kappa_theta: T,
    tilde_kappa: T,
    xi_v: T,
    dt: f64,
    psi_c: f64,
    psi_hw: f64,
    z_v: f64,
) -> QeStepOutput<T> {
    let u = tilde_kappa * dt;
    let e_u = (-u).exp();
    let d1 = decay_ratio(u) * dt;
    let m = (v_cur * e_u + kappa_theta * d1).max_val(T::from_f64(1e-16));
    let sigma_s_sq = (v_cur * e_u * d1 + kappa_theta * (d1 * d1 * 0.5)).max_val(T::zero());
    let sigma_s = if sigma_s_sq.val() > 0.0 {
        sigma_s_sq.sqrt()
    } else {
        T::zero()
    };
    let psi = (xi_v * xi_v * sigma_s_sq) / (m * m);
    let gamma2 = cir_exp_mean_gamma2(u);
    let gamma1 = T::one() - gamma2;
    let u_gamma2_p1 = T::one() / decay_ratio(u);

    let (v_quad, dv_q, big_b) = if psi.val() < psi_c + psi_hw {
        let q = (T::from_f64(2.0) - psi).max_val(T::from_f64(1e-12));
        let big_b = q + (q * 2.0).sqrt();
        let den = psi + big_b;
        let sb = big_b.sqrt();
        let vq = (m * big_b + xi_v * sigma_s * sb * (2.0 * z_v) + m * psi * (z_v * z_v)) / den;
        let dv = (sigma_s * sb * (2.0 * z_v) + xi_v * (sigma_s_sq / m) * (z_v * z_v - 1.0)) / den;
        (vq.max_val(T::zero()), dv, big_b)
    } else {
        (T::zero(), T::zero(), T::from_f64(4.0))
    };

    let (v_exp, dv_e, p_exp, beta_exp) = if psi.val() > psi_c - psi_hw {
        let p = (psi - T::one()) / (psi + T::one());
        let omp = (T::one() - p).max_val(T::from_f64(1e-14));
        let beta = omp / m;
        let u_cdf = z_v.norm_cdf().clamp(1e-15, 1.0 - 1e-15);
        let ve = smooth_pos_c2(omp.ln() - (1.0 - u_cdf).ln(), 1e-3) / beta;
        (ve, (ve - m) / xi_v, p, beta)
    } else {
        (T::zero(), T::zero(), T::zero(), T::one())
    };

    let blend_w = psi.smooth_heaviside_c2(T::from_f64(psi_c), psi_hw);
    let omw = T::one() - blend_w;
    let v_next = omw * v_quad + blend_w * v_exp;
    let v_bar = (gamma1 * v_cur + gamma2 * v_next).max_val(T::zero());
    let i_v = u_gamma2_p1 * (omw * dv_q + blend_w * dv_e);
    QeStepOutput {
        v_next,
        v_bar,
        i_v,
        u_gamma2_p1,
        gamma1,
        gamma2,
        m,
        sigma_s_sq,
        psi,
        big_b,
        p_exp,
        beta_exp,
        blend_w,
    }
}

#[inline]
fn qe_martingale_correction<T: Real>(
    qe: &QeStepOutput<T>,
    v_prev: T,
    xi_v: T,
    sgr: T,
    dt: f64,
    psi_c: f64,
    psi_hw: f64,
) -> T {
    if sgr.val() == 0.0 && !sgr.has_nonzero_derivative_lanes() {
        return T::zero();
    }
    let sgr2 = sgr * sgr;
    let a_tilde = sgr * qe.u_gamma2_p1 - xi_v * sgr2 * qe.gamma2 * (0.5 * dt);
    let quad_term = if qe.psi.val() < psi_c + psi_hw {
        let den = qe.psi + qe.big_b;
        let lam = a_tilde * xi_v * qe.sigma_s_sq * 2.0 / (qe.m * den);
        if lam.val() < 0.85 {
            a_tilde * a_tilde * qe.sigma_s_sq * qe.big_b * 2.0 / (den * den * (T::one() - lam))
                - (lam + (-lam).ln_1p()) * 0.5
        } else {
            sgr2 * (qe.m * (0.5 * dt))
        }
    } else {
        T::zero()
    };
    let exp_term = if qe.psi.val() > psi_c - psi_hw {
        let a_phys = a_tilde / xi_v;
        let ratio = a_phys / qe.beta_exp;
        if ratio.val() < 0.85 {
            (qe.p_exp + (T::one() - qe.p_exp) / (T::one() - ratio)).ln() - a_phys * qe.m
        } else {
            sgr2 * (qe.m * (0.5 * dt))
        }
    } else {
        T::zero()
    };
    let mgf_m_am = (T::one() - qe.blend_w) * quad_term + qe.blend_w * exp_term;
    sgr2 * (qe.gamma1 * v_prev + qe.gamma2 * qe.m) * (0.5 * dt) - mgf_m_am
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

struct SimStepInfo {
    t_a: f64,
    dt: f64,
    first_ois_active: usize,
    accruing_period: Option<usize>,
    bar_gamma: f64,
    bar_gamma_sq: f64,
    bridge_std: f64,
    hit_tenor_node: Option<usize>,
    hit_extra_obs: Vec<usize>,
}

fn build_sim_steps(
    tenors: &[f64],
    decay_exponents: &[f64],
    extra_obs: &[f64],
    horizon: f64,
    cfg: &FmmMcConfig,
) -> Result<Vec<SimStepInfo>, RatesError> {
    let m = tenors.len() - 1;
    let (mut pts, mut prev_t) = (vec![0.0], 0.0);
    let mut push_seg = |start: f64, end: f64, min_n: usize| -> Result<(), RatesError> {
        let span = end - start;
        if span > 1e-14 {
            let n_f = (span * cfg.steps_per_year as f64).ceil();
            if !n_f.is_finite() || n_f > 200_000.0 {
                return Err(invalid("too many FMM MC time steps"));
            }
            let n = (n_f as usize).max(min_n);
            if pts.len().saturating_add(n) > 250_000 {
                return Err(invalid("too many FMM MC time steps"));
            }
            for s in 1..=n {
                pts.push(start + span * s as f64 / n as f64);
            }
        }
        Ok(())
    };
    if tenors[0] > 1e-14 {
        let e = tenors[0].min(horizon);
        push_seg(0.0, e, 1)?;
        prev_t = e;
    }
    for k in 0..m {
        if tenors[k] >= horizon - 1e-14 {
            break;
        }
        let e = tenors[k + 1].min(horizon);
        push_seg(prev_t.max(tenors[k]), e, cfg.min_steps_per_period)?;
        prev_t = e;
    }
    pts.extend(
        extra_obs
            .iter()
            .copied()
            .filter(|&t| t > 1e-14 && t <= horizon + 1e-14)
            .map(|t| t.min(horizon)),
    );
    pts.sort_by(f64::total_cmp);
    pts.dedup_by(|a, b| (*a - *b).abs() <= 1e-13);
    Ok(pts
        .windows(2)
        .filter_map(|w| {
            let dt = w[1] - w[0];
            if dt <= 1e-15 {
                return None;
            }
            let t_mid = 0.5 * (w[0] + w[1]);
            let first = (0..m).find(|&k| tenors[k + 1] >= t_mid).unwrap_or(m);
            let acc_p = (first < m && t_mid > tenors[first]).then_some(first);
            let (bg, bg2, bs) = acc_p
                .map(|c| {
                    accrual_decay_moments(tenors[c], tenors[c + 1], decay_exponents[c], w[0], w[1])
                })
                .unwrap_or((1.0, 1.0, 0.0));
            Some(SimStepInfo {
                t_a: w[0],
                dt,
                first_ois_active: first,
                accruing_period: acc_p,
                bar_gamma: bg,
                bar_gamma_sq: bg2,
                bridge_std: bs,
                hit_tenor_node: tenors.iter().position(|&tn| (tn - w[1]).abs() <= 1e-12),
                hit_extra_obs: extra_obs
                    .iter()
                    .enumerate()
                    .filter(|(_, t)| (**t - w[1]).abs() <= 1e-12)
                    .map(|(i, _)| i)
                    .collect(),
            })
        })
        .collect())
}

struct BranchState<T: Real> {
    r: Vec<T>,
    l: Vec<T>,
    sv: T,
    node_r: Vec<Vec<T>>,
    node_l: Vec<Vec<T>>,
    extra_r: Vec<Vec<T>>,
    extra_l: Vec<Vec<T>>,
}

impl<T: Real> BranchState<T> {
    fn new(m: usize, n_extra: usize, init_sv: T) -> Self {
        Self {
            r: vec![T::zero(); m],
            l: vec![T::zero(); m],
            sv: init_sv,
            node_r: vec![vec![T::zero(); m]; m + 1],
            node_l: vec![vec![T::zero(); m]; m + 1],
            extra_r: vec![vec![T::zero(); m]; n_extra],
            extra_l: vec![vec![T::zero(); m]; n_extra],
        }
    }
    fn reset(&mut self, model: &FmmRfrSvModel<T>, init_sv: T, extra_obs: &[f64]) {
        self.r.copy_from_slice(&model.initial_ois_forwards);
        self.l.copy_from_slice(&model.initial_ibor_forwards);
        self.sv = init_sv;
        if model.tenor_times[0] <= 1e-12 {
            self.record_node(0);
        }
        for (i, &t) in extra_obs.iter().enumerate() {
            if t <= 1e-12 {
                self.record_extra(i);
            }
        }
    }
    #[inline]
    fn record_node(&mut self, node: usize) {
        self.node_r[node].copy_from_slice(&self.r);
        self.node_l[node].copy_from_slice(&self.l);
    }
    #[inline]
    fn record_extra(&mut self, idx: usize) {
        self.extra_r[idx].copy_from_slice(&self.r);
        self.extra_l[idx].copy_from_slice(&self.l);
    }
}

struct SimulatedPathView<'a, T: Real> {
    branch: &'a BranchState<T>,
    df_t0: T,
    df_tm: T,
    measure: FmmMeasure,
    taus: &'a [f64],
}

impl<T: Real> SimulatedPathView<'_, T> {
    #[inline]
    fn discounted_bond_at_state(&self, r_at_t: &[T], mat_node: usize) -> T {
        let m = self.taus.len();
        match self.measure {
            FmmMeasure::Terminal => (mat_node..m).fold(self.df_tm, |df, k| {
                df * (T::one() + r_at_t[k] * self.taus[k]).max_val(T::from_f64(1e-6))
            }),
            FmmMeasure::Spot => (0..mat_node).fold(self.df_t0, |df, k| {
                df / (T::one() + r_at_t[k] * self.taus[k]).max_val(T::from_f64(1e-6))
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
    dm_r: Vec<T>,
    dk_r: Vec<T>,
}

struct McCtx<'a, T: Real> {
    model: &'a FmmRfrSvModel<T>,
    factors: &'a FmmCorrelationFactors<T>,
    taus: &'a [f64],
    cfg: &'a FmmMcConfig,
}

impl SimStepInfo {
    #[inline]
    fn accrual_moments(&self, i: usize) -> (f64, f64, f64) {
        if self.accruing_period == Some(i) {
            (self.bar_gamma, self.bar_gamma_sq, self.bridge_std)
        } else {
            (1.0, 1.0, 0.0)
        }
    }
}

fn advance_fmm_branch<T: Real>(
    ctx: &McCtx<'_, T>,
    step: &SimStepInfo,
    z_v: f64,
    z_bridge: f64,
    z_orth: &[T],
    st: &mut BranchState<T>,
    ws: &mut StepScratch<T>,
) {
    let (model, taus, cfg, rv) = (ctx.model, ctx.taus, ctx.cfg, &ctx.factors.rho_v);
    let (vr, dr) = (&model.ois_vols, &model.ois_displacements);
    let (vl, dl) = (&model.ibor_vols, &model.ibor_displacements);
    let (m, first) = (taus.len(), step.first_ois_active);
    if first >= m {
        return;
    }
    let (dt, sqrt_dt) = (step.dt, step.dt.sqrt());
    let loading = |r: T, v: T, d: T, tau: f64| {
        v * (r + d) * tau / (T::one() + r * tau).max_val(T::from_f64(1e-6))
    };
    let log_step = |r: T, d: T, inc: T| (r + d).max_val(T::from_f64(1e-12)) * inc.exp() - d;
    for j in first..m {
        ws.g_pred[j] = loading(st.r[j], vr[j], dr[j], taus[j]);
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
            let vp = st.sv;
            let qe = smooth_qe_variance_step(
                vp,
                kv * tv,
                kv + xi * girs_v_sum,
                xi,
                dt,
                cfg.psi_critical,
                cfg.psi_blend_half_width,
                z_v,
            );
            st.sv = qe.v_next;
            (qe.v_bar, qe.i_v, Some((qe, vp, xi)))
        }
        FmmSvDynamics::DisplacedSabr { nu } => {
            let a0 = st.sv;
            let a_cap = a0 / (T::one() + (a0 / 8.0).powf(4.0)).powf(0.25);
            let mu_a = -(nu * a_cap * girs_v_sum);
            let xm = nu * (sqrt_dt * z_v) - nu * nu * (0.5 * dt);
            let a1 = a0 * (xm + mu_a * dt).exp();
            let exprel = if xm.val().abs() <= 1e-4 {
                T::one() + xm * (T::from_f64(0.5) + xm * (T::from_f64(1.0 / 6.0) + xm / 24.0))
            } else {
                xm.exp_m1() / xm
            };
            let iv = a0
                * (mu_a * (0.5 * dt)).exp()
                * exprel
                * (T::from_f64(sqrt_dt * z_v) - nu * (0.5 * dt));
            st.sv = a1;
            ((a0 * a0 + a1 * a1) * 0.5, iv, None)
        }
    };
    let sqrt_v_dt = if v_bar.val() > 0.0 {
        (v_bar * dt).sqrt()
    } else {
        T::zero()
    };
    let v_dt = v_bar * dt;
    let qe_corr = |sgr: T| {
        qe_opt.as_ref().map_or(T::zero(), |(qe, vp, xi)| {
            qe_martingale_correction(
                qe,
                *vp,
                *xi,
                sgr,
                dt,
                cfg.psi_critical,
                cfg.psi_blend_half_width,
            )
        })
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
        let (sig, (bg, bg2, br)) = (vr[i], step.accrual_moments(i));
        ws.mu0_r[i] = ois_drift(i, &ws.g_pred);
        ws.dm_r[i] = (rv[i] * i_v + sqrt_v_dt * z_orth[i]) * bg + sqrt_v_dt * (br * z_bridge);
        ws.dk_r[i] = qe_corr(sig * rv[i] * bg);
        let inc = (ws.mu0_r[i] - sig * sig * (0.5 * bg2)) * v_dt + sig * ws.dm_r[i] + ws.dk_r[i];
        ws.g_corr[i] = loading(log_step(st.r[i], dr[i], inc), sig, dr[i], taus[i]);
    }
    for i in first..m {
        let (sig, bg2) = (vr[i], step.accrual_moments(i).1);
        let mu = (ws.mu0_r[i] + ois_drift(i, &ws.g_corr)) * 0.5;
        let inc = (mu - sig * sig * (0.5 * bg2)) * v_dt + sig * ws.dm_r[i] + ws.dk_r[i];
        st.r[i] = log_step(st.r[i], dr[i], inc);
    }
    for i in first..m {
        if step.t_a >= model.tenor_times[i] - 1e-14 {
            continue;
        }
        let sig = vl[i];
        let mu_l = match cfg.measure {
            FmmMeasure::Terminal => ((i + 1)..m).fold(T::zero(), |a, j| {
                a - (ws.g_pred[j] + ws.g_corr[j]) * 0.5 * model.corr_lr(i, j)
            }),
            FmmMeasure::Spot => (first..=i).fold(T::zero(), |a, j| {
                a + (ws.g_pred[j] + ws.g_corr[j])
                    * (0.5 * step.accrual_moments(j).0)
                    * model.corr_lr(i, j)
            }),
        };
        let dm = rv[m + i] * i_v + sqrt_v_dt * z_orth[m + i];
        let inc = (mu_l * sig - sig * sig * 0.5) * v_dt + sig * dm + qe_corr(sig * rv[m + i]);
        st.l[i] = log_step(st.l[i], dl[i], inc);
    }
}

fn run_antithetic_fmm_paths<T: Real>(
    model: &FmmRfrSvModel<T>,
    cfg: &FmmMcConfig,
    horizon: f64,
    extra_obs: &[f64],
    mut visit_pair: impl FnMut(&SimulatedPathView<'_, T>, &SimulatedPathView<'_, T>),
) -> Result<(), RatesError> {
    model.validate()?;
    let n_pairs = cfg.validate_and_pairs()?;
    let m = model.num_periods();
    let factors = factor_fmm_correlation(model);
    let steps = build_sim_steps(
        &model.tenor_times,
        &model.decay_exponents,
        extra_obs,
        horizon,
        cfg,
    )?;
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
    let mut pos = BranchState::new(m, extra_obs.len(), init_sv);
    let mut neg = BranchState::new(m, extra_obs.len(), init_sv);
    let mut z_step = vec![0.0_f64; blocks * 4];
    let (mut zo_p, mut zo_n) = (vec![T::zero(); 2 * m], vec![T::zero(); 2 * m]);
    let mut ws = StepScratch {
        g_pred: vec![T::zero(); m],
        g_corr: vec![T::zero(); m],
        mu0_r: vec![T::zero(); m],
        dm_r: vec![T::zero(); m],
        dk_r: vec![T::zero(); m],
    };
    let ctx = McCtx {
        model,
        factors: &factors,
        taus: &taus,
        cfg,
    };
    for pair_idx in 0..n_pairs {
        pos.reset(model, init_sv, extra_obs);
        neg.reset(model, init_sv, extra_obs);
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
            advance_fmm_branch(&ctx, step, z_step[0], z_step[1], &zo_p, &mut pos, &mut ws);
            advance_fmm_branch(&ctx, step, -z_step[0], -z_step[1], &zo_n, &mut neg, &mut ws);
            if let Some(node) = step.hit_tenor_node {
                pos.record_node(node);
                neg.record_node(node);
            }
            for &obs in &step.hit_extra_obs {
                pos.record_extra(obs);
                neg.record_extra(obs);
            }
        }
        let view = |branch| SimulatedPathView {
            branch,
            df_t0,
            df_tm,
            measure: cfg.measure,
            taus: &taus,
        };
        visit_pair(&view(&pos), &view(&neg));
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
        run_antithetic_fmm_paths(model, cfg, model.tenor_times[m], &[], |p, n| {
            for (node, acc) in zcb.iter_mut().enumerate() {
                acc.push_pair(p.numeraire_df_at_node(node), n.numeraire_df_at_node(node));
            }
            for k in 0..m {
                let (dp, dn) = (
                    p.numeraire_df_at_node(k + 1) * p.taus[k],
                    n.numeraire_df_at_node(k + 1) * n.taus[k],
                );
                ois_f[k].push_pair(p.branch.node_r[k][k] * dp, n.branch.node_r[k][k] * dn);
                ois_a[k].push_pair(
                    p.branch.node_r[k + 1][k] * dp,
                    n.branch.node_r[k + 1][k] * dn,
                );
                ibor[k].push_pair(p.branch.node_l[k][k] * dp, n.branch.node_l[k][k] * dn);
            }
        })?;
        Ok(FmmMartingaleDiagnostics {
            discounted_ois_zcbs: zcb
                .iter()
                .map(PairAccumulator::finish_checked)
                .collect::<Result<Vec<_>, _>>()?,
            ois_forward_fras: ois_f
                .iter()
                .map(PairAccumulator::finish_checked)
                .collect::<Result<Vec<_>, _>>()?,
            ois_in_arrears_swaplets: ois_a
                .iter()
                .map(PairAccumulator::finish_checked)
                .collect::<Result<Vec<_>, _>>()?,
            ibor_fras: ibor
                .iter()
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
        let mut horizon = 0.0_f64;
        for s in specs {
            if s.period_idx >= m
                || !s.notional.all_lanes_finite()
                || s.notional.val() <= 0.0
                || !s.strike.all_lanes_finite()
            {
                return Err(invalid("invalid caplet spec in MC"));
            }
            horizon = horizon.max(model.tenor_times[s.period_idx + 1]);
        }
        let mut accs: Vec<_> = (0..specs.len()).map(|_| PairAccumulator::new()).collect();
        let payoff = |v: &SimulatedPathView<'_, T>, s: &FmmCapletSpec<T>| {
            let k = s.period_idx;
            let rate = match s.kind {
                FmmCapletKind::Ois(RfrRateType::ForwardLooking) => v.branch.node_r[k][k],
                FmmCapletKind::Ois(RfrRateType::BackwardLooking) => v.branch.node_r[k + 1][k],
                FmmCapletKind::Ibor => v.branch.node_l[k][k],
            };
            s.notional
                * (if s.is_caplet {
                    rate - s.strike
                } else {
                    s.strike - rate
                })
                .max_val(T::zero())
                * v.taus[k]
                * v.numeraire_df_at_node(k + 1)
        };
        run_antithetic_fmm_paths(model, cfg, horizon, &[], |p, n| {
            for (i, s) in specs.iter().enumerate() {
                accs[i].push_pair(payoff(p, s), payoff(n, s));
            }
        })?;
        accs.iter().map(PairAccumulator::finish_checked).collect()
    })
}

fn swap_pv_from_state<T: Real>(
    v: &SimulatedPathView<'_, T>,
    r_ex: &[T],
    l_ex: &[T],
    s: &FmmSwaptionSpec<T>,
) -> T {
    match s.kind {
        FmmSwaptionKind::Ois(_) => {
            let ann = (s.start_idx..s.end_idx).fold(T::zero(), |a, k| {
                a + v.discounted_bond_at_state(r_ex, k + 1) * v.taus[k]
            });
            (v.discounted_bond_at_state(r_ex, s.start_idx)
                - v.discounted_bond_at_state(r_ex, s.end_idx))
                - s.strike * ann
        }
        FmmSwaptionKind::Ibor => (s.start_idx..s.end_idx).fold(T::zero(), |a, k| {
            a + v.discounted_bond_at_state(r_ex, k + 1) * v.taus[k] * (l_ex[k] - s.strike)
        }),
    }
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
        let m = model.num_periods();
        let (mut extra, mut horizon) = (Vec::with_capacity(specs.len()), 0.0_f64);
        for s in specs {
            if s.start_idx >= s.end_idx
                || s.end_idx > m
                || !s.exercise_time.is_finite()
                || s.exercise_time <= 0.0
                || s.exercise_time > model.tenor_times[s.start_idx] + 1e-13
                || !s.notional.all_lanes_finite()
                || s.notional.val() <= 0.0
                || !s.strike.all_lanes_finite()
            {
                return Err(invalid("invalid swaption spec in MC"));
            }
            extra.push(s.exercise_time);
            horizon = horizon.max(s.exercise_time);
        }
        let mut accs: Vec<_> = (0..specs.len()).map(|_| PairAccumulator::new()).collect();
        let payoff = |v: &SimulatedPathView<'_, T>, idx: usize, s: &FmmSwaptionSpec<T>| {
            let pv = swap_pv_from_state(v, &v.branch.extra_r[idx], &v.branch.extra_l[idx], s);
            s.notional * (if s.is_payer { pv } else { -pv }).max_val(T::zero())
        };
        run_antithetic_fmm_paths(model, cfg, horizon, &extra, |p, n| {
            for (i, s) in specs.iter().enumerate() {
                accs[i].push_pair(payoff(p, i, s), payoff(n, i, s));
            }
        })?;
        accs.iter().map(PairAccumulator::finish_checked).collect()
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
        if spec.start_idx >= spec.end_idx
            || spec.end_idx > model.num_periods()
            || spec.kind == FmmSwaptionKind::Ibor
            || !is_pos_finite(spec.notional)
            || !spec.strike.all_lanes_finite()
            || !spec.exercise_time.is_finite()
            || (spec.exercise_time - model.tenor_times[spec.start_idx]).abs() > 1e-12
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
                let cpn = (v.branch.node_r[k + 1][k] - spec.strike) * v.taus[k];
                a + (if spec.is_payer { cpn } else { -cpn }) * v.numeraire_df_at_node(k + 1)
            });
            spec.notional * sum
        };
        run_antithetic_fmm_paths(model, cfg, model.tenor_times[spec.end_idx], &[], |p, n| {
            acc.push_pair(eval(p), eval(n));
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
                let diff = (v.branch.node_l[k][k] - r_ois) - spec.spread;
                a + (if spec.receive_ibor { diff } else { -diff })
                    * v.taus[k]
                    * v.numeraire_df_at_node(k + 1)
            });
            spec.notional * pv
        };
        run_antithetic_fmm_paths(model, cfg, model.tenor_times[spec.end_idx], &[], |p, n| {
            acc.push_pair(eval(p), eval(n));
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

fn svd_guarded_inverse(mat: &DMatrix<f64>) -> Result<(DMatrix<f64>, f64), RatesError> {
    let n = mat.nrows();
    if n == 0 || mat.ncols() != n || mat.iter().any(|v| !v.is_finite()) {
        return Err(invalid("invalid or non-finite IFT Jacobian"));
    }
    let (mut rs, mut cs, mut sc) = (vec![1.0; n], vec![1.0; n], mat.clone());
    for _ in 0..4 {
        for (i, ri) in rs.iter_mut().enumerate() {
            let rn = sc.row(i).norm();
            if rn > 1e-30 && rn.is_finite() {
                *ri *= rn;
                sc.row_mut(i).scale_mut(1.0 / rn);
            }
        }
        for (j, cj) in cs.iter_mut().enumerate() {
            let cn = sc.column(j).norm();
            if cn > 1e-30 && cn.is_finite() {
                *cj *= cn;
                sc.column_mut(j).scale_mut(1.0 / cn);
            }
        }
    }
    let svd = sc.svd(true, true);
    let s_max = svd.singular_values.iter().copied().fold(0.0_f64, f64::max);
    let s_min = svd
        .singular_values
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    if !s_max.is_finite() || s_max <= 1e-18 || !s_min.is_finite() || s_min <= 1e-12 * s_max {
        return Err(invalid("singular or ill-conditioned FMM IFT Jacobian"));
    }
    let inv_s = svd
        .pseudo_inverse(1e-12 * s_max)
        .map_err(|_| invalid("SVD pseudo-inverse failed"))?;
    let inv = DMatrix::from_fn(n, n, |i, j| inv_s[(i, j)] / (cs[i] * rs[j]));
    if inv.iter().any(|v| !v.is_finite()) {
        return Err(invalid("non-finite SVD inverse in FMM IFT"));
    }
    Ok((inv, s_max / s_min))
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

fn eval_calibration_prices<S: Real>(
    model: &FmmRfrSvModel<S>,
    instruments: &[FmmCalibrationInstrument],
    notionals: &[S],
    strikes: &[S],
) -> Result<Vec<S>, RatesError> {
    let mut groups: Vec<(FmmCalibrationInstrument, Vec<usize>)> = Vec::new();
    for (idx, &inst) in instruments.iter().enumerate() {
        if let Some(g) = groups.iter_mut().find(|(gi, _)| *gi == inst) {
            g.1.push(idx);
        } else {
            groups.push((inst, vec![idx]));
        }
    }
    let mut prices = vec![S::zero(); instruments.len()];
    for (inst, idxs) in groups {
        let gs: Vec<S> = idxs.iter().map(|&i| strikes[i]).collect();
        for (&qi, up) in idxs.iter().zip(inst.unit_strip_prices(model, &gs)?) {
            prices[qi] = notionals[qi] * up;
        }
    }
    Ok(prices)
}

struct CalibContext<'a> {
    layout: &'a FmmCalibLayout,
    instruments: &'a [FmmCalibrationInstrument],
    prices0: &'a [f64],
    weights: &'a [f64],
}

fn eval_jacobian_dual8(
    ctx: &CalibContext<'_>,
    base_d8: &FmmRfrSvModel<Dual<8>>,
    notionals_d8: &[Dual<8>],
    strikes_d8: &[Dual<8>],
    x: &[f64],
    map_param: impl Fn(Dual<8>, usize) -> Dual<8>,
) -> Result<(DVector<f64>, DMatrix<f64>), RatesError> {
    let (m_q, p_dim) = (ctx.instruments.len(), x.len());
    let (mut r_vec, mut j_mat) = (DVector::zeros(m_q), DMatrix::zeros(m_q, p_dim));
    for cs in (0..p_dim).step_by(8) {
        let cl = (p_dim - cs).min(8);
        let params: Vec<Dual<8>> = (0..p_dim)
            .map(|i| {
                let d = if i >= cs && i < cs + cl {
                    Dual::<8>::variable(x[i], i - cs)
                } else {
                    Dual::<8>::from_value(x[i])
                };
                map_param(d, i)
            })
            .collect();
        let pvs = eval_calibration_prices(
            &ctx.layout.apply_theta(base_d8, &params),
            ctx.instruments,
            notionals_d8,
            strikes_d8,
        )?;
        for i in 0..m_q {
            if cs == 0 {
                r_vec[i] = ctx.weights[i] * (pvs[i].val - ctx.prices0[i]);
            }
            for c in 0..cl {
                j_mat[(i, cs + c)] = ctx.weights[i] * pvs[i].d[c];
            }
        }
    }
    Ok((r_vec, j_mat))
}

struct OptimalitySystem {
    res: Vec<f64>,
    h_opt: Vec<f64>,
    j_q: Vec<f64>,
    jac_mat: DMatrix<f64>,
}

fn assemble_opt_system(
    jac_mat: DMatrix<f64>,
    res: Vec<f64>,
    weights: &[f64],
    d2_p: Option<&[f64]>,
) -> OptimalitySystem {
    let (m_q, p_dim) = (jac_mat.nrows(), jac_mat.ncols());
    let (mut h_opt, mut j_q) = (vec![0.0; p_dim * p_dim], vec![0.0; p_dim * m_q]);
    for a in 0..p_dim {
        for i in 0..m_q {
            j_q[a * m_q + i] = -weights[i] * jac_mat[(i, a)];
        }
        for b in 0..p_dim {
            h_opt[a * p_dim + b] = (0..m_q).fold(0.0, |acc, i| {
                let curv = d2_p.map_or(0.0, |d2| res[i] * d2[(i * p_dim + a) * p_dim + b]);
                acc + jac_mat[(i, a)] * jac_mat[(i, b)] + curv
            });
        }
    }
    OptimalitySystem {
        res,
        h_opt,
        j_q,
        jac_mat,
    }
}

fn eval_blocked_second_order(
    ctx: &CalibContext<'_>,
    base_d2: &FmmRfrSvModel<Dual2<8>>,
    notionals_d2: &[Dual2<8>],
    strikes_d2: &[Dual2<8>],
    th: &[f64],
) -> Result<OptimalitySystem, RatesError> {
    let (p_dim, m_q) = (th.len(), ctx.instruments.len());
    let (mut res_p, mut j_mat, mut d2_p) = (
        vec![0.0; m_q],
        DMatrix::zeros(m_q, p_dim),
        vec![0.0; m_q * p_dim * p_dim],
    );
    let blk_sz = if p_dim <= 8 { p_dim } else { 4 };
    let n_blocks = p_dim.div_ceil(blk_sz);
    let mut recorded = false;
    for ba in 0..n_blocks {
        let (a0, al) = (ba * blk_sz, (p_dim - ba * blk_sz).min(blk_sz));
        for bb in ba..n_blocks {
            let (b0, bl, same) = (bb * blk_sz, (p_dim - bb * blk_sz).min(blk_sz), ba == bb);
            let params: Vec<Dual2<8>> = (0..p_dim)
                .map(|i| {
                    if i >= a0 && i < a0 + al {
                        Dual2::<8>::variable(th[i], i - a0)
                    } else if !same && i >= b0 && i < b0 + bl {
                        Dual2::<8>::variable(th[i], al + (i - b0))
                    } else {
                        Dual2::<8>::from_value(th[i])
                    }
                })
                .collect();
            let pvs = eval_calibration_prices(
                &ctx.layout.apply_theta(base_d2, &params),
                ctx.instruments,
                notionals_d2,
                strikes_d2,
            )?;
            for i in 0..m_q {
                if !recorded {
                    res_p[i] = ctx.weights[i] * (pvs[i].val - ctx.prices0[i]);
                }
                for la in 0..al {
                    let a = a0 + la;
                    if same {
                        j_mat[(i, a)] = ctx.weights[i] * pvs[i].d1[la];
                        for lb in 0..al {
                            d2_p[(i * p_dim + a) * p_dim + (a0 + lb)] =
                                ctx.weights[i] * pvs[i].d2[la][lb];
                        }
                    } else {
                        for lb in 0..bl {
                            let (b, hab) = (b0 + lb, ctx.weights[i] * pvs[i].d2[la][al + lb]);
                            d2_p[(i * p_dim + a) * p_dim + b] = hab;
                            d2_p[(i * p_dim + b) * p_dim + a] = hab;
                        }
                    }
                }
            }
            recorded = true;
        }
    }
    Ok(assemble_opt_system(j_mat, res_p, ctx.weights, Some(&d2_p)))
}

fn eq_grad_norm(jac: &DMatrix<f64>, r: &[f64]) -> f64 {
    let jt_r = jac.transpose() * DVector::from_column_slice(r);
    (0..jac.ncols())
        .map(|a| (jt_r[a] / jac.column(a).norm().max(1e-30)).powi(2))
        .sum::<f64>()
        .sqrt()
}

fn backtrack_feasible<S>(
    layout: &FmmCalibLayout,
    theta: &[f64],
    step: &DVector<f64>,
    max_halvings: usize,
    mut eval_accept: impl FnMut(&[f64]) -> Option<S>,
) -> Option<(Vec<f64>, S)> {
    let mut alpha = 1.0;
    for _ in 0..max_halvings {
        let cand: Vec<f64> = theta
            .iter()
            .enumerate()
            .map(|(i, &v)| v + alpha * step[i])
            .collect();
        if layout.is_feasible(&cand)
            && let Some(state) = eval_accept(&cand)
        {
            return Some((cand, state));
        }
        alpha *= 0.5;
    }
    None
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

#[allow(clippy::too_many_arguments)]
fn lift_calibration_ift<T: Real>(
    init: &FmmRfrSvModel<T>,
    layout: &FmmCalibLayout,
    quotes: &[FmmCalibrationQuote<T>],
    insts: &[FmmCalibrationInstrument],
    weights: &[f64],
    theta_star: &[f64],
    so: &OptimalitySystem,
    inv_h: &DMatrix<f64>,
) -> Result<Vec<T>, RatesError> {
    let (p_dim, m_q) = (theta_star.len(), quotes.len());
    let mut theta_t: Vec<T> = theta_star.iter().map(|&v| T::from_f64(v)).collect();
    let any_non_price = init.has_any_derivative_lanes()
        || quotes.iter().any(|q| {
            q.strike.has_nonzero_derivative_lanes() || q.notional.has_nonzero_derivative_lanes()
        });
    let any_price = quotes
        .iter()
        .any(|q| q.market_price.has_nonzero_derivative_lanes());
    if !any_non_price && !any_price {
        return Ok(theta_t);
    }
    if !any_non_price && !T::needs_second_order() {
        let dth_dq = -inv_h * DMatrix::from_row_slice(p_dim, m_q, &so.j_q);
        for a in 0..p_dim {
            for i in 0..m_q {
                let c = dth_dq[(a, i)];
                if c != 0.0 && quotes[i].market_price.has_nonzero_derivative_lanes() {
                    theta_t[a] += (quotes[i].market_price - quotes[i].market_price.val()) * c;
                }
            }
        }
        return Ok(theta_t);
    }
    let base_j1 = init.map_scalars(Jet1::constant);
    let n_j1: Vec<_> = quotes.iter().map(|q| Jet1::constant(q.notional)).collect();
    let s_j1: Vec<_> = quotes.iter().map(|q| Jet1::constant(q.strike)).collect();
    for _ in 0..(if T::needs_second_order() { 2 } else { 1 }) {
        let mut g_t = Vec::with_capacity(p_dim);
        for a in 0..p_dim {
            let th_j1: Vec<_> = theta_t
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
            let pvs = eval_calibration_prices(
                &layout.apply_theta(&base_j1, &th_j1),
                insts,
                &n_j1,
                &s_j1,
            )?;
            g_t.push((0..m_q).fold(T::zero(), |acc, i| {
                acc + (pvs[i].dv * weights[i]) * ((pvs[i].v - quotes[i].market_price) * weights[i])
            }));
        }
        for a in 0..p_dim {
            for b in 0..p_dim {
                if inv_h[(a, b)] != 0.0 {
                    theta_t[a] -= (g_t[b] - g_t[b].val()) * inv_h[(a, b)];
                }
            }
        }
    }
    Ok(theta_t)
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
            || !q.weight.is_finite()
            || q.weight <= 0.0
    }) {
        return Err(invalid("invalid quote in try_calibrate_fmm_rfr_sv"));
    }

    let base0 = init.map_scalars(Real::val);
    let insts: Vec<_> = quotes.iter().map(|q| q.instrument).collect();
    let n0: Vec<f64> = quotes.iter().map(|q| q.notional.val()).collect();
    let s0: Vec<f64> = quotes.iter().map(|q| q.strike.val()).collect();
    let p0: Vec<f64> = quotes.iter().map(|q| q.market_price.val()).collect();
    let weights: Vec<f64> = quotes.iter().map(|q| q.weight).collect();
    let ctx = CalibContext {
        layout: &layout,
        instruments: &insts,
        prices0: &p0,
        weights: &weights,
    };

    let base_d8 = base0.map_scalars(Dual::<8>::from_value);
    let (n_d8, s_d8) = (
        map_slice(&n0, Dual::from_value),
        map_slice(&s0, Dual::from_value),
    );

    // 1. Safeguarded Levenberg-Marquardt in transformed coordinates.
    let sol_u = levenberg_marquardt(
        DVector::from_vec(layout.init_u(&base0)),
        |u| {
            eval_jacobian_dual8(&ctx, &base_d8, &n_d8, &s_d8, u.as_slice(), |d, i| {
                layout.u_to_phys(d, i)
            })
            .unwrap_or_else(|_| {
                (
                    DVector::from_element(m_q, f64::NAN),
                    DMatrix::zeros(m_q, p_dim),
                )
            })
        },
        cfg.tol,
        cfg.max_iter,
    )
    .map_err(|e| invalid(format!("FMM LM calibration failed: {e}")))?;

    let mut theta: Vec<f64> = (0..p_dim).map(|i| layout.u_to_phys(sol_u[i], i)).collect();
    let eval_phys = |th: &[f64]| eval_jacobian_dual8(&ctx, &base_d8, &n_d8, &s_d8, th, |d, _| d);

    // 2. Physical-coordinate Gauss-Newton polish.
    for _ in 0..10 {
        let (r_c, j_c) = eval_phys(&theta)?;
        let (cost_c, g_c) = (r_c.norm_squared(), eq_grad_norm(&j_c, r_c.as_slice()));
        if g_c <= 1e-14 * (1.0 + cost_c.sqrt()) {
            break;
        }
        let Ok((inv_jtj, _)) = svd_guarded_inverse(&(j_c.transpose() * &j_c)) else {
            break;
        };
        let step = -inv_jtj * (j_c.transpose() * &r_c);
        if step.norm() <= 1e-15 * (1.0 + DVector::from_column_slice(&theta).norm()) {
            break;
        }
        let Some((cand, ())) = backtrack_feasible(&layout, &theta, &step, 6, |c| {
            let (rc, jc) = eval_phys(c).ok()?;
            let ok = rc.norm_squared() < cost_c
                || (rc.norm_squared() <= cost_c * (1.0 + 1e-10) + 1e-28
                    && eq_grad_norm(&jc, rc.as_slice()) < g_c);
            ok.then_some(())
        }) else {
            break;
        };
        theta = cand;
    }

    // 3. Optimality Hessian H_opt = J^T J + sum_i r_i H^(i) + Newton polish for non-zero residuals.
    let mkt_norm = (0..m_q)
        .map(|i| (weights[i] * p0[i]).powi(2))
        .sum::<f64>()
        .sqrt()
        .max(1e-12);
    let (r_gn, j_gn) = eval_phys(&theta)?;
    let so = if r_gn.norm() <= 1e-10 * mkt_norm {
        assemble_opt_system(j_gn, r_gn.iter().copied().collect(), &weights, None)
    } else {
        let base_d2 = base0.map_scalars(Dual2::<8>::from_value);
        let (n_d2, s_d2) = (
            map_slice(&n0, Dual2::from_value),
            map_slice(&s0, Dual2::from_value),
        );
        let mut cur = eval_blocked_second_order(&ctx, &base_d2, &n_d2, &s_d2, &theta)?;
        for _ in 0..5 {
            let cost_c: f64 = cur.res.iter().map(|v| v * v).sum();
            let g_c = eq_grad_norm(&cur.jac_mat, &cur.res);
            if g_c <= 1e-13 * (1.0 + cost_c.sqrt()) {
                break;
            }
            let Ok((inv_h, _)) =
                svd_guarded_inverse(&DMatrix::from_row_slice(p_dim, p_dim, &cur.h_opt))
            else {
                break;
            };
            let step = -inv_h * (cur.jac_mat.transpose() * DVector::from_column_slice(&cur.res));
            if step.norm() <= 1e-14 * (1.0 + DVector::from_column_slice(&theta).norm()) {
                break;
            }
            let Some((cand, next)) = backtrack_feasible(&layout, &theta, &step, 4, |c| {
                let n = eval_blocked_second_order(&ctx, &base_d2, &n_d2, &s_d2, c).ok()?;
                let ok = eq_grad_norm(&n.jac_mat, &n.res) < g_c
                    && n.res.iter().map(|v| v * v).sum::<f64>() <= cost_c * (1.0 + 1e-8) + 1e-24;
                ok.then_some(n)
            }) else {
                break;
            };
            (theta, cur) = (cand, next);
        }
        cur
    };

    for (i, &v) in theta.iter().enumerate() {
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
    let r_final_norm = so.res.iter().map(|r| r * r).sum::<f64>().sqrt();
    let g_final = eq_grad_norm(&so.jac_mat, &so.res);
    if !g_final.is_finite() || g_final > 1e-5 * (mkt_norm + r_final_norm).max(1e-12) {
        return Err(invalid(
            "FMM calibration did not converge to an interior stationary optimum",
        ));
    }

    let (inv_h, cond_h) = svd_guarded_inverse(&DMatrix::from_row_slice(p_dim, p_dim, &so.h_opt))?;
    let (mut h_eq, mut jq_eq) = (so.h_opt.clone(), so.j_q.clone());
    for a in 0..p_dim {
        let s = so.h_opt[a * p_dim + a].abs().sqrt().max(1e-30);
        for b in 0..p_dim {
            h_eq[a * p_dim + b] /= s;
        }
        for i in 0..m_q {
            jq_eq[a * m_q + i] /= s;
        }
    }
    let sensitivity = IftSystemSensitivity::from_matrices(&h_eq, p_dim, p_dim, &jq_eq, m_q);
    let rmse = (so.res.iter().map(|r| r * r).sum::<f64>() / m_q as f64).sqrt();
    let max_abs_error = so.res.iter().map(|r| r.abs()).fold(0.0_f64, f64::max);

    // 4. Generic <T: Real> 1-/2-pass IFT lift onto converged theta.
    let theta_t =
        lift_calibration_ift(init, &layout, quotes, &insts, &weights, &theta, &so, &inv_h)?;
    let model = layout.apply_theta(init, &theta_t);
    model.validate()?;
    let n_t: Vec<T> = quotes.iter().map(|q| q.notional).collect();
    let s_t: Vec<T> = quotes.iter().map(|q| q.strike).collect();
    let pvs = eval_calibration_prices(&model, &insts, &n_t, &s_t)?;
    let residuals: Vec<T> = (0..m_q)
        .map(|i| (pvs[i] - quotes[i].market_price) * weights[i])
        .collect();
    if residuals.iter().any(|r| !r.all_lanes_finite()) {
        return Err(invalid("non-finite residuals after FMM IFT lift"));
    }
    Ok(FmmCalibrationResult {
        model,
        rmse,
        max_abs_error,
        residuals,
        sensitivity,
        condition_number: cond_h,
    })
}
