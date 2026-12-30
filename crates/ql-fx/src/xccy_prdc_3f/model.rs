//! 3-Factor Cross-Currency Hybrid Model (`Dom LGM1F/HW1F + For LGM1F/HW1F + Skew/Local-Vol FX`)
//! and exact sequential 3F Gaussian FX step-volatility IFT calibration.
//!
//! Under the domestic spot measure $\mathbb{Q}_d$ (with domestic bank account numeraire
//! $\beta_d(t) = \exp(\int_0^t r_d(u)\,du)$), the state $(x_d(t), x_f(t), y_S(t))$ satisfies
//! - $dx_d = -a_d x_d\,dt + \sigma_d(t)\,dW_d^{\mathbb{Q}_d}$,
//! - $dx_f = \big(-a_f x_f - \rho_{f,S}\sigma_f(t)\sigma_S(t, S_t)\big)\,dt + \sigma_f(t)\,dW_f^{\mathbb{Q}_d}$,
//! - $dy_S = \big(x_d - x_f + \phi_d(t) - \phi_f(t) - \tfrac{1}{2}\sigma_S^2(t, S_t)\big)\,dt + \sigma_S(t, S_t)\,dW_S^{\mathbb{Q}_d}$,
//!
//! where $y_S(t) = \ln(S_t / F(0, t))$ and $F(0, t) = S_0 P_f^{\mathrm{CSA}}(0, t) / P_d(0, t)$.
//! References: Piterbarg (2005), Clark (2011, Ch. 9), Andersen & Piterbarg (2010, Vol. 3 Ch. 16).

use ql_ad::{Real, ScaledJetCoeff, TapeScope, sum_products, try_ift_lift_1d_iterated};
use ql_curves::YieldTermStructure;
use ql_math::ou_moments::{b_difference_parts, decay_moment2, decay_ratio, integrated_b_product};
use thiserror::Error;

/// Typed failure contract for the 3-factor cross-currency hybrid engine.
#[derive(Clone, Debug, Error, PartialEq, Eq)]
pub enum XccyPrdc3fError {
    #[error("invalid 3F XCCY/PRDC input: {0}")]
    InvalidInput(&'static str),
    #[error("invalid 3x3 correlation matrix: {0}")]
    InvalidCorrelation(&'static str),
    #[error("calendar arbitrage or infeasible 3F FX variance: {0}")]
    CalendarArbitrage(&'static str),
    #[error("3F FX volatility calibration failed: {0}")]
    CalibrationFailed(&'static str),
    #[error("3D ADI grid or work cap exceeded: {0}")]
    GridLimitExceeded(&'static str),
    #[error("non-finite 3F XCCY/PRDC output")]
    NonFiniteOutput,
}

/// Multi-curve market snapshot anchoring the 3-factor cross-currency hybrid model.
#[derive(Clone, Copy)]
pub struct XccyMarketCurves<'a, T: Real = f64> {
    /// Domestic OIS / CSA discount curve $P_d(0, t)$.
    pub domestic_discount: &'a dyn YieldTermStructure<T>,
    /// Foreign projection OIS / IBOR curve $P_f^{\mathrm{proj}}(0, t)$.
    pub foreign_projection: &'a dyn YieldTermStructure<T>,
    /// Foreign domestic-CSA-collateralized discount curve $P_f^{\mathrm{CSA}}(0, t)$.
    pub foreign_csa_discount: &'a dyn YieldTermStructure<T>,
}

impl<'a, T: Real> XccyMarketCurves<'a, T> {
    /// Constructs a full three-curve cross-currency market snapshot.
    pub fn new(
        domestic_discount: &'a dyn YieldTermStructure<T>,
        foreign_projection: &'a dyn YieldTermStructure<T>,
        foreign_csa_discount: &'a dyn YieldTermStructure<T>,
    ) -> Self {
        Self {
            domestic_discount,
            foreign_projection,
            foreign_csa_discount,
        }
    }

    /// Convenience constructor when the foreign projection and CSA discount curves coincide.
    pub fn single_foreign_curve(
        domestic_discount: &'a dyn YieldTermStructure<T>,
        foreign_discount: &'a dyn YieldTermStructure<T>,
    ) -> Self {
        Self {
            domestic_discount,
            foreign_projection: foreign_discount,
            foreign_csa_discount: foreign_discount,
        }
    }

    #[inline]
    pub(crate) fn checked_df(
        curve: &dyn YieldTermStructure<T>,
        t: f64,
    ) -> Result<T, XccyPrdc3fError> {
        if !t.is_finite() || t < 0.0 {
            return Err(XccyPrdc3fError::InvalidInput(
                "curve query time must be finite and non-negative",
            ));
        }
        let df = if t == 0.0 {
            T::one()
        } else {
            curve.discount_factor(t)
        };
        if !df.all_lanes_finite() || df.val() <= 0.0 {
            return Err(XccyPrdc3fError::InvalidInput(
                "yield curve returned non-positive or non-finite discount factor",
            ));
        }
        Ok(df)
    }

    #[inline]
    pub fn domestic_df(&self, t: f64) -> Result<T, XccyPrdc3fError> {
        Self::checked_df(self.domestic_discount, t)
    }

    #[inline]
    pub fn foreign_csa_df(&self, t: f64) -> Result<T, XccyPrdc3fError> {
        Self::checked_df(self.foreign_csa_discount, t)
    }

    #[inline]
    pub fn foreign_proj_df(&self, t: f64) -> Result<T, XccyPrdc3fError> {
        Self::checked_df(self.foreign_projection, t)
    }
}

/// Piecewise-constant volatility term structure.
///
/// `values[k]` applies on $(t_{k-1}, t_k]$ with $t_{-1} = 0$ and flat extrapolation
/// of the final pillar beyond `times.last()`.
#[derive(Clone, Debug, PartialEq)]
pub struct PiecewiseVolSchedule<T: Real = f64> {
    pub times: Vec<f64>,
    pub values: Vec<T>,
}

impl<T: Real> PiecewiseVolSchedule<T> {
    /// Creates a flat (constant) volatility schedule.
    pub fn constant(vol: T) -> Self {
        Self {
            times: vec![1.0],
            values: vec![vol],
        }
    }

    /// Creates a piecewise-constant volatility schedule on pillar maturities `times`.
    pub fn new(times: Vec<f64>, values: Vec<T>) -> Self {
        Self { times, values }
    }

    /// Validates monotonicity, finiteness, and non-negativity.
    pub fn validate(&self) -> Result<(), XccyPrdc3fError> {
        if self.times.is_empty() || self.times.len() != self.values.len() {
            return Err(XccyPrdc3fError::InvalidInput(
                "volatility schedule times and values must be non-empty with equal length",
            ));
        }
        if self.times.iter().any(|&t| !t.is_finite() || t <= 0.0)
            || self.times.windows(2).any(|w| w[1] <= w[0])
        {
            return Err(XccyPrdc3fError::InvalidInput(
                "volatility schedule times must be finite, strictly positive, and strictly increasing",
            ));
        }
        if self
            .values
            .iter()
            .any(|v| !v.all_lanes_finite() || v.val() < 0.0)
        {
            return Err(XccyPrdc3fError::InvalidInput(
                "volatility schedule values must be finite and non-negative",
            ));
        }
        Ok(())
    }

    /// Evaluates the piecewise-constant volatility at time $t \ge 0$.
    #[inline]
    pub fn value_at(&self, t: f64) -> T {
        let k = self.times.partition_point(|&tk| tk < t);
        self.values[k.min(self.values.len() - 1)]
    }

    /// True if all primal volatilities are identically zero and carry no AD derivative lanes.
    #[inline]
    pub fn is_identically_zero(&self) -> bool {
        self.values
            .iter()
            .all(|v| v.val() == 0.0 && !v.has_nonzero_derivative_lanes())
    }

    /// Maximum primal volatility across all pillars.
    #[inline]
    pub fn max_val(&self) -> f64 {
        self.values.iter().map(|v| v.val()).fold(0.0, f64::max)
    }

    /// Builds sorted partition points covering $[0, T]$ from this schedule's pillar knots.
    pub(crate) fn partition_to(&self, cap_t: f64) -> Vec<f64> {
        sub_knots(&[&self.times], 0.0, cap_t)
    }
}

/// FX local-volatility / skew specification multiplying the base FX step-vol $\sigma_{\mathrm{base}}(t)$.
#[derive(Clone, Debug, PartialEq)]
pub enum FxSkewSpec<T: Real = f64> {
    /// Flat lognormal FX volatility: $\sigma_S(t, S) = \sigma_{\mathrm{base}}(t)$.
    FlatLognormal,
    /// Displaced-CEV FX skew (Piterbarg 2005; Clark 2011 Ch. 9):
    /// $$\sigma_S(t, S) = \sigma_{\mathrm{base}}(t)\left(\frac{S + \alpha}{F(0, t) + \alpha}\right)^{\beta - 1}$$
    /// clamped smoothly to a wide safe ratio band $[0.05, 20.0]$ in extreme tails.
    DisplacedCev {
        /// CEV elasticity exponent $\beta \in [0, 2]$ ($\beta = 1$ recovers `FlatLognormal`).
        beta: T,
        /// Additive displacement shift $\alpha$ (in spot FX units, with $S_0 + \alpha > 0$).
        shift: T,
    },
    /// Bilinearly interpolated local-volatility multiplier grid $L(t, S) > 0$ such that
    /// $\sigma_S(t, S) = \sigma_{\mathrm{base}}(t) \cdot L(t, S)$.
    /// `values` is stored in time-major order: `values[it * spots.len() + is]`.
    LocalVolGrid {
        times: Vec<f64>,
        spots: Vec<f64>,
        values: Vec<T>,
    },
}

impl<T: Real> FxSkewSpec<T> {
    /// Validates skew parameters against initial spot FX and forward range.
    pub fn validate(&self, spot_fx: T) -> Result<(), XccyPrdc3fError> {
        match self {
            Self::FlatLognormal => Ok(()),
            Self::DisplacedCev { beta, shift } => {
                if !beta.all_lanes_finite() || !shift.all_lanes_finite() {
                    return Err(XccyPrdc3fError::InvalidInput(
                        "DisplacedCev parameters must have finite AD lanes",
                    ));
                }
                if beta.val() < 0.0 || beta.val() > 2.0 {
                    return Err(XccyPrdc3fError::InvalidInput(
                        "DisplacedCev beta must lie in [0, 2]",
                    ));
                }
                if spot_fx.val() + shift.val() <= 0.0 {
                    return Err(XccyPrdc3fError::InvalidInput(
                        "DisplacedCev requires spot_fx + shift > 0",
                    ));
                }
                Ok(())
            }
            Self::LocalVolGrid {
                times,
                spots,
                values,
            } => {
                if times.is_empty() || spots.is_empty() {
                    return Err(XccyPrdc3fError::InvalidInput(
                        "LocalVolGrid requires non-empty times and spots",
                    ));
                }
                if times.iter().any(|&t| !t.is_finite() || t < 0.0)
                    || times.windows(2).any(|w| w[1] <= w[0])
                {
                    return Err(XccyPrdc3fError::InvalidInput(
                        "LocalVolGrid times must be finite, non-negative, and strictly increasing",
                    ));
                }
                if spots.iter().any(|&s| !s.is_finite() || s <= 0.0)
                    || spots.windows(2).any(|w| w[1] <= w[0])
                {
                    return Err(XccyPrdc3fError::InvalidInput(
                        "LocalVolGrid spots must be finite, strictly positive, and strictly increasing",
                    ));
                }
                let expected =
                    times
                        .len()
                        .checked_mul(spots.len())
                        .ok_or(XccyPrdc3fError::InvalidInput(
                            "LocalVolGrid dimensions overflow",
                        ))?;
                if values.len() != expected {
                    return Err(XccyPrdc3fError::InvalidInput(
                        "LocalVolGrid values length must equal times.len() * spots.len()",
                    ));
                }
                if values
                    .iter()
                    .any(|v| !v.all_lanes_finite() || v.val() <= 0.0)
                {
                    return Err(XccyPrdc3fError::InvalidInput(
                        "LocalVolGrid multipliers must be finite and strictly positive",
                    ));
                }
                Ok(())
            }
        }
    }

    /// Projects skew parameters to primal `f64` for zero-AD Stage-1 Monte Carlo simulation.
    pub(crate) fn to_primal_f64(&self) -> FxSkewSpec<f64> {
        match self {
            Self::FlatLognormal => FxSkewSpec::FlatLognormal,
            Self::DisplacedCev { beta, shift } => FxSkewSpec::DisplacedCev {
                beta: beta.val(),
                shift: shift.val(),
            },
            Self::LocalVolGrid {
                times,
                spots,
                values,
            } => FxSkewSpec::LocalVolGrid {
                times: times.clone(),
                spots: spots.clone(),
                values: values.iter().map(|v| v.val()).collect(),
            },
        }
    }

    /// True if the skew multiplier is identically 1 with no derivative lanes.
    #[inline]
    pub fn is_flat(&self) -> bool {
        match self {
            Self::FlatLognormal => true,
            Self::DisplacedCev { beta, .. } => {
                beta.val() == 1.0 && !beta.has_nonzero_derivative_lanes()
            }
            Self::LocalVolGrid { .. } => false,
        }
    }

    /// Evaluates the local FX volatility multiplier $L(t, S)$ in `<T: Real>`.
    #[inline]
    pub fn multiplier(&self, t: f64, spot: T, forward: T) -> T {
        match self {
            Self::FlatLognormal => T::one(),
            Self::DisplacedCev { beta, shift } => {
                if beta.val() == 1.0 && !beta.has_nonzero_derivative_lanes() {
                    return T::one();
                }
                let num = spot + *shift;
                let den = forward + *shift;
                let den_safe = if den.val() <= 1e-8 {
                    T::from_f64(1e-8)
                } else {
                    den
                };
                let ratio = num / den_safe;
                let ratio_clamped = if ratio.val() < 0.05 {
                    T::from_f64(0.05)
                } else if ratio.val() > 20.0 {
                    T::from_f64(20.0)
                } else {
                    ratio
                };
                (ratio_clamped.ln() * (*beta - T::one())).exp()
            }
            Self::LocalVolGrid {
                times,
                spots,
                values,
            } => {
                let ns = spots.len();
                let (it0, it1, wt) = if times.len() == 1 || t <= times[0] {
                    (0, 0, 0.0)
                } else if t >= *times.last().unwrap() {
                    let last = times.len() - 1;
                    (last, last, 0.0)
                } else {
                    let p = times.partition_point(|&tk| tk < t);
                    let i0 = p - 1;
                    let w = (t - times[i0]) / (times[p] - times[i0]);
                    (i0, p, w)
                };
                let sv = spot.val();
                let (is0, is1, ws) = if ns == 1 || sv <= spots[0] {
                    (0, 0, T::zero())
                } else if sv >= spots[ns - 1] {
                    (ns - 1, ns - 1, T::zero())
                } else {
                    let p = spots.partition_point(|&sk| sk < sv);
                    let j0 = p - 1;
                    let w = (spot - T::from_f64(spots[j0])) / (spots[p] - spots[j0]);
                    (j0, p, w)
                };
                let v00 = values[it0 * ns + is0];
                let v01 = values[it0 * ns + is1];
                let v10 = values[it1 * ns + is0];
                let v11 = values[it1 * ns + is1];
                let r0 = v00 + (v01 - v00) * ws;
                let r1 = v10 + (v11 - v10) * ws;
                r0 + (r1 - r0) * wt
            }
        }
    }
}

/// 3-Factor Cross-Currency Hybrid Model (`Dom LGM1F/HW1F + For LGM1F/HW1F + Skew/Local-Vol FX`).
#[derive(Clone, Debug, PartialEq)]
pub struct XccyHybrid3fModel<T: Real = f64> {
    /// Initial spot FX rate $S_0$ (domestic currency per 1 unit of foreign currency).
    pub spot_fx: T,
    /// Domestic HW1F / LGM1F mean reversion $a_d \ge 0$.
    pub a_dom: T,
    /// Domestic HW1F / LGM1F volatility schedule $\sigma_d(t) \ge 0$.
    pub sigma_dom: PiecewiseVolSchedule<T>,
    /// Foreign HW1F / LGM1F mean reversion $a_f \ge 0$.
    pub a_for: T,
    /// Foreign HW1F / LGM1F volatility schedule $\sigma_f(t) \ge 0$.
    pub sigma_for: PiecewiseVolSchedule<T>,
    /// Base FX spot volatility schedule $\sigma_S(t) \ge 0$.
    pub sigma_fx: PiecewiseVolSchedule<T>,
    /// Correlation $\rho_{d,f}$ between domestic and foreign rate Brownian motions.
    pub rho_dom_for: T,
    /// Correlation $\rho_{d,S}$ between domestic rate and FX Brownian motions.
    pub rho_dom_fx: T,
    /// Correlation $\rho_{f,S}$ between foreign rate and FX Brownian motions.
    pub rho_for_fx: T,
    /// FX skew / local-volatility multiplier specification.
    pub fx_skew: FxSkewSpec<T>,
}

impl<T: Real> XccyHybrid3fModel<T> {
    /// Convenience constructor with constant domestic/foreign/FX volatilities.
    #[allow(clippy::too_many_arguments)]
    pub fn constant_vol(
        spot_fx: T,
        a_dom: T,
        sigma_dom: T,
        a_for: T,
        sigma_for: T,
        sigma_fx: T,
        rho_dom_for: T,
        rho_dom_fx: T,
        rho_for_fx: T,
        fx_skew: FxSkewSpec<T>,
    ) -> Self {
        Self {
            spot_fx,
            a_dom,
            sigma_dom: PiecewiseVolSchedule::constant(sigma_dom),
            a_for,
            sigma_for: PiecewiseVolSchedule::constant(sigma_for),
            sigma_fx: PiecewiseVolSchedule::constant(sigma_fx),
            rho_dom_for,
            rho_dom_fx,
            rho_for_fx,
            fx_skew,
        }
    }

    /// Validates all model parameters, $3\times 3$ PSD correlation matrix, and skew domain.
    pub fn validate(&self) -> Result<(), XccyPrdc3fError> {
        let scalars = [
            self.spot_fx,
            self.a_dom,
            self.a_for,
            self.rho_dom_for,
            self.rho_dom_fx,
            self.rho_for_fx,
        ];
        if scalars.iter().any(|x| !x.all_lanes_finite()) {
            return Err(XccyPrdc3fError::InvalidInput(
                "3F XCCY model parameters must have finite AD lanes",
            ));
        }
        if self.spot_fx.val() <= 0.0 || self.a_dom.val() < 0.0 || self.a_for.val() < 0.0 {
            return Err(XccyPrdc3fError::InvalidInput(
                "3F XCCY model requires spot_fx > 0 and non-negative mean reversions",
            ));
        }
        self.sigma_dom.validate()?;
        self.sigma_for.validate()?;
        self.sigma_fx.validate()?;
        validate_corr_3x3(self.rho_dom_for, self.rho_dom_fx, self.rho_for_fx)?;
        self.fx_skew.validate(self.spot_fx)?;
        Ok(())
    }

    /// Hull-White / LGM1F bond loading $B(t, T) = \frac{1 - e^{-a(T - t)}}{a}$.
    #[inline]
    pub fn hw_b(a: T, tau: f64) -> T {
        if tau <= 0.0 {
            T::zero()
        } else {
            decay_ratio(a * tau) * tau
        }
    }

    /// Exact state variance $V(t) = \int_0^t e^{-2 a (t - u)} \sigma(u)^2\,du$.
    pub fn state_variance(a: T, sched: &PiecewiseVolSchedule<T>, t: f64) -> T {
        if t <= 0.0 {
            return T::zero();
        }
        let pts = sched.partition_to(t);
        let mut sum = T::zero();
        for w in pts.windows(2) {
            let (s0, s1) = (w[0], w[1]);
            let tau = s1 - s0;
            let delta = t - s1;
            let sig = sched.value_at(s1);
            let e2 = if delta > 0.0 {
                (-a * (2.0 * delta)).exp()
            } else {
                T::one()
            };
            sum += sig * sig * e2 * (decay_ratio(a * (2.0 * tau)) * tau);
        }
        sum
    }

    /// Exact convexity drift shift $\phi(t) = \int_0^t B_a(u, t) e^{-a(t - u)} \sigma(u)^2\,du$.
    pub fn convexity_drift(a: T, sched: &PiecewiseVolSchedule<T>, t: f64) -> T {
        if t <= 0.0 {
            return T::zero();
        }
        let pts = sched.partition_to(t);
        let mut sum = T::zero();
        for w in pts.windows(2) {
            let (s0, s1) = (w[0], w[1]);
            let tau = s1 - s0;
            let delta = t - s1;
            let sig = sched.value_at(s1);
            let b_tau = Self::hw_b(a, tau);
            let term = if delta > 0.0 {
                let e1 = (-a * delta).exp();
                let b_del = Self::hw_b(a, delta);
                e1 * b_del * b_tau + (e1 * e1) * (b_tau * b_tau) * 0.5
            } else {
                (b_tau * b_tau) * 0.5
            };
            sum += sig * sig * term;
        }
        sum
    }

    /// Exact integrated convexity drift $\Phi(t) = \int_0^t \phi(u)\,du = \frac{1}{2}\int_0^t B_a(u, t)^2 \sigma(u)^2\,du$.
    pub fn integrated_convexity_drift(a: T, sched: &PiecewiseVolSchedule<T>, t: f64) -> T {
        if t <= 0.0 {
            return T::zero();
        }
        let pts = sched.partition_to(t);
        let mut sum = T::zero();
        for w in pts.windows(2) {
            let (s0, s1) = (w[0], w[1]);
            let sig = sched.value_at(s1);
            sum += sig * sig * int_b_product_interval(a, a, s0, s1, t);
        }
        sum * 0.5
    }

    /// Domestic zero-coupon bond price $P_d(t, T; x_d)$ reconstructed from the domestic curve.
    #[inline]
    pub fn domestic_bond(
        &self,
        curves: &XccyMarketCurves<'_, T>,
        t: f64,
        cap_t: f64,
        xd: T,
    ) -> Result<T, XccyPrdc3fError> {
        TapeScope::rollback_on_err(|| {
            if !t.is_finite()
                || !cap_t.is_finite()
                || t < 0.0
                || cap_t < t
                || !xd.all_lanes_finite()
            {
                return Err(XccyPrdc3fError::InvalidInput(
                    "bond reconstruction requires finite 0 <= t <= T and finite state",
                ));
            }
            let p0_t = curves.domestic_df(t)?;
            let p0_cap = curves.domestic_df(cap_t)?;
            let phi_t = Self::convexity_drift(self.a_dom, &self.sigma_dom, t);
            let var_t = Self::state_variance(self.a_dom, &self.sigma_dom, t);
            let out = self.domestic_bond_precomp(p0_t, p0_cap, t, cap_t, phi_t, var_t, xd);
            if !out.all_lanes_finite() {
                return Err(XccyPrdc3fError::NonFiniteOutput);
            }
            Ok(out)
        })
    }

    /// Fast domestic bond reconstruction using precomputed $(P_d(0, t), P_d(0, T), \phi_d(t), V_d(t))$.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn domestic_bond_precomp(
        &self,
        p0_t: T,
        p0_cap: T,
        t: f64,
        cap_t: f64,
        phi_t: T,
        var_t: T,
        xd: T,
    ) -> T {
        let b = Self::hw_b(self.a_dom, cap_t - t);
        (p0_cap / p0_t) * (-b * (xd + phi_t) - (b * b) * var_t * 0.5).exp()
    }

    /// Foreign domestic-CSA zero-coupon bond price $P_f^{\mathrm{CSA}}(t, T; x_f)$.
    #[inline]
    pub fn foreign_csa_bond(
        &self,
        curves: &XccyMarketCurves<'_, T>,
        t: f64,
        cap_t: f64,
        xf: T,
    ) -> Result<T, XccyPrdc3fError> {
        TapeScope::rollback_on_err(|| {
            if !t.is_finite()
                || !cap_t.is_finite()
                || t < 0.0
                || cap_t < t
                || !xf.all_lanes_finite()
            {
                return Err(XccyPrdc3fError::InvalidInput(
                    "bond reconstruction requires finite 0 <= t <= T and finite state",
                ));
            }
            let p0_t = curves.foreign_csa_df(t)?;
            let p0_cap = curves.foreign_csa_df(cap_t)?;
            let phi_t = Self::convexity_drift(self.a_for, &self.sigma_for, t);
            let var_t = Self::state_variance(self.a_for, &self.sigma_for, t);
            let out = self.foreign_csa_bond_precomp(p0_t, p0_cap, t, cap_t, phi_t, var_t, xf);
            if !out.all_lanes_finite() {
                return Err(XccyPrdc3fError::NonFiniteOutput);
            }
            Ok(out)
        })
    }

    /// Fast foreign CSA bond reconstruction using precomputed $(P_f^{\mathrm{CSA}}(0, t), P_f^{\mathrm{CSA}}(0, T), \phi_f(t), V_f(t))$.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn foreign_csa_bond_precomp(
        &self,
        p0_t: T,
        p0_cap: T,
        t: f64,
        cap_t: f64,
        phi_t: T,
        var_t: T,
        xf: T,
    ) -> T {
        let b = Self::hw_b(self.a_for, cap_t - t);
        (p0_cap / p0_t) * (-b * (xf + phi_t) - (b * b) * var_t * 0.5).exp()
    }

    /// Foreign projection-curve bond price $P_f^{\mathrm{proj}}(t, T; x_f)$ with deterministic multi-curve basis ratio.
    #[inline]
    pub fn foreign_proj_bond(
        &self,
        curves: &XccyMarketCurves<'_, T>,
        t: f64,
        cap_t: f64,
        xf: T,
    ) -> Result<T, XccyPrdc3fError> {
        TapeScope::rollback_on_err(|| {
            let p_csa = self.foreign_csa_bond(curves, t, cap_t, xf)?;
            let basis_ratio = (curves.foreign_proj_df(cap_t)? / curves.foreign_proj_df(t)?)
                / (curves.foreign_csa_df(cap_t)? / curves.foreign_csa_df(t)?);
            let out = p_csa * basis_ratio;
            if !out.all_lanes_finite() {
                return Err(XccyPrdc3fError::NonFiniteOutput);
            }
            Ok(out)
        })
    }

    /// Outright FX forward $F(0, t) = S_0 P_f^{\mathrm{CSA}}(0, t) / P_d(0, t)$.
    #[inline]
    pub fn forward_fx(
        &self,
        curves: &XccyMarketCurves<'_, T>,
        t: f64,
    ) -> Result<T, XccyPrdc3fError> {
        TapeScope::rollback_on_err(|| {
            if !t.is_finite()
                || t < 0.0
                || !self.spot_fx.all_lanes_finite()
                || self.spot_fx.val() <= 0.0
            {
                return Err(XccyPrdc3fError::InvalidInput(
                    "forward_fx requires finite t >= 0 and positive spot_fx",
                ));
            }
            let foreign = curves.foreign_csa_df(t)?;
            let out = crate::fx_forward_rate(self.spot_fx, curves.domestic_df(t)?, foreign);
            if !out.all_lanes_finite() || out.val() <= 0.0 {
                return Err(XccyPrdc3fError::NonFiniteOutput);
            }
            Ok(out)
        })
    }

    /// Validates that `DisplacedCev` forward shifts stay strictly positive across all horizon times.
    pub(crate) fn validate_skew_on_times(
        &self,
        curves: &XccyMarketCurves<'_, T>,
        times: &[f64],
    ) -> Result<(), XccyPrdc3fError> {
        if let FxSkewSpec::DisplacedCev { shift, .. } = self.fx_skew {
            for &t in times {
                let fwd = self.forward_fx(curves, t)?;
                if fwd.val() + shift.val() <= 0.0 {
                    return Err(XccyPrdc3fError::InvalidInput(
                        "DisplacedCev requires forward_fx(t) + shift > 0 across horizon",
                    ));
                }
            }
        }
        Ok(())
    }

    /// Evaluates local FX volatility $\sigma_S(t, S) = \sigma_{\mathrm{base}}(t) \cdot L(t, S)$.
    #[inline]
    pub fn local_fx_vol(&self, t: f64, spot: T, forward: T) -> T {
        let base = self.sigma_fx.value_at(t);
        base * self.fx_skew.multiplier(t, spot, forward)
    }

    /// Exact 3-factor Gaussian integrated forward FX log-variance $V_F(T)$ (with flat skew multiplier 1).
    pub fn total_forward_fx_variance(&self, cap_t: f64) -> T {
        if cap_t <= 0.0 {
            return T::zero();
        }
        let knots = merged_knots(
            &[
                &self.sigma_dom.times,
                &self.sigma_for.times,
                &self.sigma_fx.times,
            ],
            cap_t,
        );
        let mut total = T::zero();
        for w in knots.windows(2) {
            let (s0, s1) = (w[0], w[1]);
            total += FxVariance::interval(
                s0,
                s1,
                cap_t,
                self.a_dom,
                self.sigma_dom.value_at(s1),
                self.a_for,
                self.sigma_for.value_at(s1),
                [self.rho_dom_for, self.rho_dom_fx, self.rho_for_fx],
            )
            .value(self.sigma_fx.value_at(s1));
        }
        total
    }

    /// Effective 3F Gaussian FX Black implied volatility $\sigma_{\mathrm{eff}}(T) = \sqrt{V_F(T)/T}$.
    pub fn effective_fx_vol(&self, cap_t: f64) -> T {
        if cap_t <= 0.0 {
            return self.sigma_fx.value_at(0.0);
        }
        if self.sigma_fx.values.len() == 1
            && self.sigma_dom.is_identically_zero()
            && self.sigma_for.is_identically_zero()
        {
            return self.sigma_fx.values[0];
        }
        effective_vol(self.total_forward_fx_variance(cap_t), cap_t)
    }

    /// Lower-triangular Cholesky factor $L$ ($L L^\top = R$) of the $3\times 3$ correlation matrix
    /// ordered as `(dom, for, fx)`. Smooth in `<T: Real>` for interior PD matrices and safe on PSD boundary.
    pub(crate) fn cholesky_3x3(&self) -> [[T; 3]; 3] {
        let rdf = self.rho_dom_for;
        let rds = self.rho_dom_fx;
        let rfs = self.rho_for_fx;
        let residual = |r: T| (T::one() - r) * (T::one() + r);
        let pivot = residual(rdf);
        let (l22, l32, rem) = if pivot.val() > 0. {
            // A small positive pivot can still carry an order-one FX loading.
            let l22 = pivot.sqrt();
            let unit = ScaledJetCoeff::from_f64(1.);
            let num = sum_products(&[(unit, [rfs, T::one()]), (-unit, [rdf, rds])]);
            let det = ql_math::correlation3_determinant(rdf, rds, rfs);
            (l22, num / l22, det / pivot)
        } else {
            (T::zero(), T::zero(), residual(rds))
        };
        let l33 = if rem.val() > 0. {
            rem.sqrt()
        } else {
            T::zero()
        };
        [
            [T::one(), T::zero(), T::zero()],
            [rdf, l22, T::zero()],
            [rds, l32, l33],
        ]
    }
}

/// Validates a $3\times 3$ correlation matrix for unit diagonal, $[-1, 1]$ entries, and PSD determinant.
pub fn validate_corr_3x3<T: Real>(
    rho_dom_for: T,
    rho_dom_fx: T,
    rho_for_fx: T,
) -> Result<(), XccyPrdc3fError> {
    if ![rho_dom_for, rho_dom_fx, rho_for_fx]
        .iter()
        .all(|r| r.all_lanes_finite())
    {
        return Err(XccyPrdc3fError::InvalidCorrelation(
            "correlations must have finite AD lanes",
        ));
    }
    let (rdf, rds, rfs) = (rho_dom_for.val(), rho_dom_fx.val(), rho_for_fx.val());
    if rdf.abs() > 1.0 || rds.abs() > 1.0 || rfs.abs() > 1.0 {
        return Err(XccyPrdc3fError::InvalidCorrelation(
            "correlations must lie in [-1, 1]",
        ));
    }
    if !ql_math::is_psd_correlation3(rdf, rds, rfs) {
        return Err(XccyPrdc3fError::InvalidCorrelation(
            "3x3 correlation matrix is not positive semidefinite",
        ));
    }
    Ok(())
}

/// Exact non-negative, cancellation-free integral $\int_{t_1}^{t_2} B_a(u, T)\,du$.
#[inline]
pub(crate) fn int_b_interval<T: Real>(a: T, t1: f64, t2: f64, cap_t: f64) -> T {
    let tau = t2 - t1;
    if tau <= 0.0 {
        return T::zero();
    }
    let delta2 = (cap_t - t2).max(0.0);
    let m2 = decay_moment2(a * tau) * (tau * tau);
    if delta2 == 0.0 {
        m2
    } else {
        let b_d2 = XccyHybrid3fModel::hw_b(a, delta2);
        let e_d2 = (-a * delta2).exp();
        b_d2 * tau + e_d2 * m2
    }
}

/// Exact non-negative, cancellation-free integral $\int_{t_1}^{t_2} B_a(u, T) B_b(u, T)\,du$.
#[inline]
pub(crate) fn int_b_product_interval<T: Real>(a: T, b: T, t1: f64, t2: f64, cap_t: f64) -> T {
    let tau = t2 - t1;
    if tau <= 0.0 {
        return T::zero();
    }
    let delta2 = (cap_t - t2).max(0.0);
    let ibp = integrated_b_product(a, b, tau);
    if delta2 == 0.0 {
        ibp
    } else {
        let ba = XccyHybrid3fModel::hw_b(a, delta2);
        let bb = XccyHybrid3fModel::hw_b(b, delta2);
        let ea = (-a * delta2).exp();
        let eb = (-b * delta2).exp();
        let ma = decay_moment2(a * tau) * (tau * tau);
        let mb = decay_moment2(b * tau) * (tau * tau);
        (ba * bb) * tau + ba * eb * mb + bb * ea * ma + (ea * eb) * ibp
    }
}

/// Integrated forward variance on one FX step, quadratic in its spot volatility.
/// Bond loadings in the forward are +sigma_d B_d and -sigma_f B_f.
pub(crate) struct FxVariance<T> {
    duration: f64,
    linear: T,
    rates: T,
}

impl<T: Real> FxVariance<T> {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn interval(
        t1: f64,
        t2: f64,
        cap_t: f64,
        a_dom: T,
        sd: T,
        a_for: T,
        sf: T,
        [rdf, rdx, rfx]: [T; 3],
    ) -> Self {
        let id = int_b_interval(a_dom, t1, t2, cap_t);
        let ifor = int_b_interval(a_for, t1, t2, cap_t);
        let idd = int_b_product_interval(a_dom, a_dom, t1, t2, cap_t);
        let iff = int_b_product_interval(a_for, a_for, t1, t2, cap_t);
        let idf = int_b_product_interval(a_dom, a_for, t1, t2, cap_t);
        // Accumulate products before rounding so matched rate hedges cancel.
        let w = ScaledJetCoeff::from_f64(1.);
        let rates = sum_products(&[
            (w, [sd, sd, idd, T::one()]),
            (w, [sf, sf, iff, T::one()]),
            (-w * 2., [rdf, sd, sf, idf]),
        ]);
        let duration = t2 - t1;
        // Even exact product sums cannot recover the reversion spread once
        // the three B integrals round separately. Use the G2 divided difference.
        if rates.val() < 2e-5 * sd.val() * sf.val() * idf.val()
            && (a_dom.val() != a_for.val()
                || a_dom.has_nonzero_derivative_lanes()
                || a_for.has_nonzero_derivative_lanes())
        {
            let exposure = |u| (0., (cap_t - t2) + u);
            let (mean, p, r) = if a_dom.val() < a_for.val() {
                b_difference_parts(a_dom, a_for, sd, sf, duration, exposure)
            } else {
                let (mean, p, r) = b_difference_parts(a_for, a_dom, sf, sd, duration, exposure);
                (-mean, p, r)
            };
            let linear = sum_products(&[
                (w, [rdx + rfx, mean, T::one()]),
                (w, [rdx - rfx, sd, id]),
                (w, [rdx - rfx, sf, ifor]),
            ]);
            return Self {
                duration,
                linear,
                rates: p * p + r + (T::one() - rdf) * sd * sf * idf * 2.,
            };
        }
        Self {
            duration,
            linear: sum_products(&[(w * 2., [rdx, sd, id]), (-w * 2., [rfx, sf, ifor])]),
            rates,
        }
    }

    pub(crate) fn value(&self, sx: T) -> T {
        let unit = ScaledJetCoeff::from_f64(1.);
        sum_products(&[
            (unit * self.duration, [sx, sx]),
            (unit, [self.linear, sx]),
            (unit, [self.rates, T::one()]),
        ])
    }
}

pub(crate) fn effective_vol<T: Real>(variance: T, t: f64) -> T {
    if variance.val() <= 0. {
        T::zero()
    } else {
        (variance / t).sqrt()
    }
}

pub(crate) fn merged_knots(schedules: &[&[f64]], cap_t: f64) -> Vec<f64> {
    sub_knots(schedules, 0.0, cap_t)
}

// =============================================================================
// Exact 3F Gaussian FX Step-Vol Sequential IFT Calibration
// =============================================================================

/// Inputs to sequential 3-factor Gaussian FX step-volatility calibration.
#[derive(Clone, Debug, PartialEq)]
pub struct FxVolCalibrationInput<T: Real = f64> {
    /// Strictly increasing option maturities $0 < T_1 < T_2 < \dots < T_M$.
    pub maturities: Vec<f64>,
    /// Market ATM-forward FX implied volatilities $\sigma_{\mathrm{mkt}}(T_k) > 0$.
    pub atm_implied_vols: Vec<T>,
    /// Domestic HW1F/LGM1F mean reversion $a_d \ge 0$.
    pub a_dom: T,
    /// Domestic HW1F/LGM1F volatility schedule $\sigma_d(t) \ge 0$.
    pub sigma_dom: PiecewiseVolSchedule<T>,
    /// Foreign HW1F/LGM1F mean reversion $a_f \ge 0$.
    pub a_for: T,
    /// Foreign HW1F/LGM1F volatility schedule $\sigma_f(t) \ge 0$.
    pub sigma_for: PiecewiseVolSchedule<T>,
    /// Correlation $\rho_{d,f}$ between domestic and foreign rates.
    pub rho_dom_for: T,
    /// Correlation $\rho_{d,S}$ between domestic rate and FX spot.
    pub rho_dom_fx: T,
    /// Correlation $\rho_{f,S}$ between foreign rate and FX spot.
    pub rho_for_fx: T,
}

/// Output of [`calibrate_3f_xccy_fx_vols`], carrying exact `<T: Real>` IFT sensitivities.
#[derive(Clone, Debug, PartialEq)]
pub struct FxVolCalibrationReport<T: Real = f64> {
    /// Calibrated piecewise-constant FX spot volatility schedule $\sigma_S(t_k)$ with exact AD lanes.
    pub sigma_fx_schedule: PiecewiseVolSchedule<T>,
    /// Re-implied 3F ATM FX volatilities at each calibration maturity.
    pub recovered_atm_vols: Vec<T>,
    /// Maximum absolute primal recovery error $|\sigma_{\mathrm{rec},k} - \sigma_{\mathrm{mkt},k}|$.
    pub max_vol_error: f64,
    /// Exact lower-triangular IFT Jacobian $\partial \sigma_{S,i} / \partial \sigma_{\mathrm{mkt},j}$.
    pub lower_triangular_jacobian: Vec<Vec<f64>>,
}

/// Sequentially calibrates piecewise-constant FX spot volatilities $\sigma_S(t_k)$ to
/// market ATM FX implied volatilities under the 3-factor hybrid model, accounting for
/// domestic/foreign HW/LGM1F IR volatility and IR-FX correlation cross-terms.
///
/// Lifts sensitivities into `<T: Real>` (`Dual`, `Dual2`, `TapeVar`) via exact
/// lower-triangular implicit function theorem (IFT) forward substitution, rejects
/// calendar-arbitrage / infeasible variance inputs, and rolls back active `ArenaTape`
/// state on any error.
pub fn calibrate_3f_xccy_fx_vols<T: Real>(
    input: &FxVolCalibrationInput<T>,
) -> Result<FxVolCalibrationReport<T>, XccyPrdc3fError> {
    TapeScope::rollback_on_err(|| {
        if input.maturities.is_empty() || input.maturities.len() != input.atm_implied_vols.len() {
            return Err(XccyPrdc3fError::InvalidInput(
                "maturities and atm_implied_vols must be non-empty with equal length",
            ));
        }
        if input.maturities.iter().any(|&t| !t.is_finite() || t <= 0.0)
            || input.maturities.windows(2).any(|w| w[1] <= w[0])
        {
            return Err(XccyPrdc3fError::InvalidInput(
                "calibration maturities must be finite, strictly positive, and strictly increasing",
            ));
        }
        if input
            .atm_implied_vols
            .iter()
            .any(|v| !v.all_lanes_finite() || v.val() <= 0.0)
        {
            return Err(XccyPrdc3fError::InvalidInput(
                "market ATM implied volatilities must be finite and strictly positive",
            ));
        }
        if ![
            input.a_dom,
            input.a_for,
            input.rho_dom_for,
            input.rho_dom_fx,
            input.rho_for_fx,
        ]
        .iter()
        .all(|x| x.all_lanes_finite())
            || input.a_dom.val() < 0.0
            || input.a_for.val() < 0.0
        {
            return Err(XccyPrdc3fError::InvalidInput(
                "invalid IR mean-reversion or correlation parameters",
            ));
        }
        input.sigma_dom.validate()?;
        input.sigma_for.validate()?;
        validate_corr_3x3(input.rho_dom_for, input.rho_dom_fx, input.rho_for_fx)?;

        let m = input.maturities.len();
        // Under deterministic interest rates, static ATM-forward total variance must strictly
        // increase with maturity. Under stochastic rates, distinct forward-measure bond-vol
        // loadings allow non-monotone total forward variance in valid 3F models, so rely on
        // the exact 3F step-quadratic feasibility & positive-root checks below.
        if input.sigma_dom.is_identically_zero() && input.sigma_for.is_identically_zero() {
            let mut prev_var = 0.0;
            for k in 0..m {
                let tk = input.maturities[k];
                let vk = input.atm_implied_vols[k].val();
                let total_var = vk * vk * tk;
                if total_var <= prev_var {
                    return Err(XccyPrdc3fError::CalendarArbitrage(
                        "market ATM FX total variance must strictly increase with maturity",
                    ));
                }
                prev_var = total_var;
            }
        }

        let mut sigma_fx_vals: Vec<T> = Vec::with_capacity(m);
        // Track exact lower-triangular IFT system: F_k(sigma_1..k; mkt_k) = 0.
        // J_sigma[k][j] = dF_k / d(sigma_S,j), and dF_k / d(mkt_k) = -2 * mkt_k * T_k.
        let mut j_sigma = vec![0.0; m];
        let mut jac = vec![vec![0.0; m]; m];
        let mut start = 0.;
        let partitions: Vec<_> = input
            .maturities
            .iter()
            .map(|&end| {
                let p = sub_knots(
                    &[&input.sigma_dom.times, &input.sigma_for.times],
                    start,
                    end,
                );
                start = end;
                p
            })
            .collect();

        for (k, &t_k) in input.maturities.iter().enumerate() {
            let target_var = (input.atm_implied_vols[k] * input.atm_implied_vols[k]) * t_k;
            // Each prior step must use the current maturity's bond loadings.
            let step = |knots: &[f64]| {
                let mut v = FxVariance {
                    duration: knots[knots.len() - 1] - knots[0],
                    linear: T::zero(),
                    rates: T::zero(),
                };
                for w in knots.windows(2) {
                    let p = FxVariance::interval(
                        w[0],
                        w[1],
                        t_k,
                        input.a_dom,
                        input.sigma_dom.value_at(w[1]),
                        input.a_for,
                        input.sigma_for.value_at(w[1]),
                        [input.rho_dom_for, input.rho_dom_fx, input.rho_for_fx],
                    );
                    v.linear += p.linear;
                    v.rates += p.rates;
                }
                v
            };
            let mut v_prev = T::zero();
            for (j, &sx) in sigma_fx_vals.iter().enumerate() {
                let p = step(&partitions[j]);
                v_prev += p.value(sx);
                j_sigma[j] = (2. * p.duration).mul_add(sx.val(), p.linear.val());
            }

            let p = step(&partitions[k]);
            let a_coeff = T::from_f64(p.duration);
            let b_coeff = p.linear;
            let c_coeff = v_prev + p.rates - target_var;

            // Primal quadratic solve on the strictly positive-vega branch (F_k'(s*) > 0).
            let (av, bv, cv) = (a_coeff.val(), b_coeff.val(), c_coeff.val());
            let unit = ScaledJetCoeff::from_f64(1.);
            let disc = sum_products(&[(unit, [bv, bv]), (-unit * 4., [av, cv])]);
            if !disc.is_finite() || disc <= 0. {
                return Err(XccyPrdc3fError::CalendarArbitrage(
                    "3F IR variance and prior FX variance exceed market ATM variance on step",
                ));
            }
            let sqrt_disc = disc.sqrt();
            // Numerically stable quadratic root on the positive-slope branch (-b + sqrt(disc)) / (2a).
            let mut s_star = if bv >= 0.0 {
                if cv >= 0.0 {
                    return Err(XccyPrdc3fError::CalendarArbitrage(
                        "no positive 3F FX spot volatility satisfies market variance",
                    ));
                }
                (-2.0 * cv) / (bv + sqrt_disc)
            } else {
                (-bv + sqrt_disc) / (2.0 * av)
            };
            if !s_star.is_finite() || s_star <= 0. {
                return Err(XccyPrdc3fError::CalendarArbitrage(
                    "calibrated 3F FX step volatility is non-positive",
                ));
            }
            // One Newton polish in primal f64 for full 53-bit root accuracy.
            let res_p = av * s_star * s_star + bv * s_star + cv;
            let deriv_p = 2.0 * av * s_star + bv;
            if !deriv_p.is_finite() || deriv_p <= 0. {
                return Err(XccyPrdc3fError::CalibrationFailed(
                    "singular 3F FX step-vol Jacobian",
                ));
            }
            s_star -= res_p / deriv_p;
            if !s_star.is_finite() || s_star <= 0.0 {
                return Err(XccyPrdc3fError::CalendarArbitrage(
                    "polished 3F FX step volatility is non-positive",
                ));
            }

            let diag = 2.0 * av * s_star + bv;
            if !diag.is_finite() || diag <= 0. {
                return Err(XccyPrdc3fError::CalibrationFailed(
                    "singular 3F FX step-vol Jacobian",
                ));
            }
            let s_lifted =
                try_ift_lift_1d_iterated(s_star, diag, |s| a_coeff * s * s + b_coeff * s + c_coeff)
                    .map_err(|_| {
                        XccyPrdc3fError::CalibrationFailed("IFT lift failed for 3F FX step vol")
                    })?;
            sigma_fx_vals.push(s_lifted);

            // Exact lower-triangular primal Jacobian d(sigma_S,k)/d(sigma_mkt,j) via forward sub.
            let rhs_kk = 2.0 * input.atm_implied_vols[k].val() * t_k;
            for q in 0..=k {
                let mut rhs = if q == k { rhs_kk } else { 0.0 };
                for j in q..k {
                    rhs -= j_sigma[j] * jac[j][q];
                }
                jac[k][q] = rhs / diag;
                if !jac[k][q].is_finite() {
                    return Err(XccyPrdc3fError::NonFiniteOutput);
                }
            }
        }

        let schedule = PiecewiseVolSchedule::new(input.maturities.clone(), sigma_fx_vals);
        let temp_model = XccyHybrid3fModel {
            spot_fx: T::one(),
            a_dom: input.a_dom,
            sigma_dom: input.sigma_dom.clone(),
            a_for: input.a_for,
            sigma_for: input.sigma_for.clone(),
            sigma_fx: schedule.clone(),
            rho_dom_for: input.rho_dom_for,
            rho_dom_fx: input.rho_dom_fx,
            rho_for_fx: input.rho_for_fx,
            fx_skew: FxSkewSpec::FlatLognormal,
        };
        let mut recovered = Vec::with_capacity(m);
        let mut max_err = 0.0_f64;
        for (k, &tk) in input.maturities.iter().enumerate() {
            let rec = temp_model.effective_fx_vol(tk);
            if !rec.all_lanes_finite() {
                return Err(XccyPrdc3fError::NonFiniteOutput);
            }
            max_err = max_err.max((rec.val() - input.atm_implied_vols[k].val()).abs());
            recovered.push(rec);
        }

        Ok(FxVolCalibrationReport {
            sigma_fx_schedule: schedule,
            recovered_atm_vols: recovered,
            max_vol_error: max_err,
            lower_triangular_jacobian: jac,
        })
    })
}

pub(super) fn sub_knots(schedules: &[&[f64]], lo: f64, hi: f64) -> Vec<f64> {
    if hi <= lo {
        return vec![lo];
    }
    let mut pts = vec![lo];
    for sched in schedules {
        for &tk in *sched {
            if tk > lo && tk < hi {
                pts.push(tk);
            }
        }
    }
    pts.push(hi);
    pts.sort_by(|a, b| a.total_cmp(b));
    pts.dedup();
    pts
}
