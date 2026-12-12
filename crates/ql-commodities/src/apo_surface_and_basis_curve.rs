//! Commodity Average Price Option (APO) volatility surface (`CommodityApoSurface`),
//! regional/grade basis forward curves (`CommodityBasisPriceCurve`), and sequential
//! average-basis swap bootstrapper (`CommodityAverageBasisPriceCurve`).
//!
//! References:
//! - ORE/QuantExt `qle/termstructures/aposurface.{hpp,cpp}`
//! - ORE/QuantExt `qle/termstructures/commoditybasispricecurve.hpp`
//! - ORE/QuantExt `qle/termstructures/commodityaveragebasispricecurve.hpp`

use crate::futures_curve::CommodityFuturesCurve;
use ql_ad::{Real, TapeScope};
use ql_vol::{StrippedVolSurface, StripperVolModel, black76_with_difference, implied_black_vol};
use thiserror::Error;

const MIN_EXTRAPOLATED_VOL: f64 = 1e-8;
const BOUNDARY_TIME_TOL: f64 = 1e-12;

/// Errors returned by [`CommodityApoSurface`], [`CommodityBasisPriceCurve`], and
/// [`CommodityAverageBasisPriceCurve`].
#[derive(Clone, Debug, Error, PartialEq)]
pub enum CommoditySurfaceBasisError {
    #[error("invalid commodity surface or basis curve input: {0}")]
    InvalidInput(&'static str),
    #[error("non-positive forward price {price} at time {time}")]
    NonPositiveForwardPrice { time: f64, price: f64 },
    #[error("average-basis bootstrap failed at pillar {pillar_index}: {reason}")]
    BootstrapFailed {
        pillar_index: usize,
        reason: &'static str,
    },
    #[error("numerical failure: {0}")]
    NumericalFailure(&'static str),
}

type Res<U> = Result<U, CommoditySurfaceBasisError>;

fn fin<T: Real>(x: T) -> Res<T> {
    if x.all_lanes_finite() {
        Ok(x)
    } else {
        Err(CommoditySurfaceBasisError::NumericalFailure(
            "non-finite scalar encountered",
        ))
    }
}

fn is_pos<T: Real>(x: T) -> bool {
    x.all_lanes_finite() && x.val() > 0.0
}

fn is_nonneg<T: Real>(x: T) -> bool {
    x.all_lanes_finite() && x.val() >= 0.0
}

// ============================================================================
// 1. CommodityApoSurface<T> & CommodityApoSmileSlice<T>
// ============================================================================

/// Single observation inside an APO averaging period.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CommodityApoObservation {
    /// Pricing/fixing time $t_j > 0$ (in years).
    pub fixing_time: f64,
    /// Underlying futures contract maturity $\tau_j \ge t_j$ used for the base forward lookup and
    /// inter-contract correlation $\rho(\tau_j, \tau_k) = \exp(-\beta |\tau_j - \tau_k|)$.
    pub contract_maturity: f64,
    /// Strictly positive averaging weight (normalized across the period during surface build).
    pub weight: f64,
}

impl CommodityApoObservation {
    /// Spot/prompt observation where `contract_maturity == fixing_time`.
    pub fn spot(fixing_time: f64, weight: f64) -> Self {
        Self {
            fixing_time,
            contract_maturity: fixing_time,
            weight,
        }
    }

    /// Futures observation with explicit contract maturity $\tau_j \ge t_j$.
    pub fn future(fixing_time: f64, contract_maturity: f64, weight: f64) -> Self {
        Self {
            fixing_time,
            contract_maturity,
            weight,
        }
    }
}

/// Averaging schedule for a single APO expiry pillar $T_m > 0$.
#[derive(Clone, Debug, PartialEq)]
pub struct CommodityApoPeriod {
    /// APO expiry time $T_m > 0$ (must satisfy $T_m \ge \max_j t_{m,j}$).
    pub expiry: f64,
    /// Non-empty list of averaging observations $\{t_{m,1}, \dots, t_{m,n_m}\}$.
    pub observations: Vec<CommodityApoObservation>,
}

impl CommodityApoPeriod {
    /// Degenerate single-observation period ($n_m = 1$, $t_{m,1} = T_m$), recovering the exact
    /// base futures volatility smile at `expiry`.
    pub fn single(expiry: f64) -> Self {
        Self {
            expiry,
            observations: vec![CommodityApoObservation::spot(expiry, 1.0)],
        }
    }

    /// Equal-weight averaging period over explicit observation times with `contract_maturity = t_j`.
    pub fn uniform(expiry: f64, observation_times: Vec<f64>) -> Self {
        let n = observation_times.len().max(1) as f64;
        let w = 1.0 / n;
        let observations = observation_times
            .into_iter()
            .map(|t| CommodityApoObservation::spot(t, w))
            .collect();
        Self {
            expiry,
            observations,
        }
    }

    /// Period from explicit observations (positive weights normalized automatically on build).
    pub fn from_observations(expiry: f64, observations: Vec<CommodityApoObservation>) -> Self {
        Self {
            expiry,
            observations,
        }
    }
}

/// Strike/moneyness extrapolation rule outside `[m_min, m_max]` on [`CommodityApoSurface`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CommodityApoStrikeExtrapolation {
    Flat,
    Linear,
}

/// Time extrapolation rule beyond the final APO expiry pillar on [`CommodityApoSurface`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CommodityApoTimeExtrapolation {
    FlatVolatility,
    FlatVariance,
}

/// Configuration for [`CommodityApoSurface`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CommodityApoSurfaceConfig<T: Real = f64> {
    /// Exponential inter-contract correlation decay $\beta \ge 0$ in
    /// $\rho(\tau_j, \tau_k) = \exp(-\beta |\tau_j - \tau_k|)$.
    pub decorrelation_beta: T,
    /// Non-negative shifted-lognormal displacement $\delta \ge 0$ (`0` for standard lognormal).
    pub displacement: T,
    pub strike_extrapolation: CommodityApoStrikeExtrapolation,
    pub time_extrapolation: CommodityApoTimeExtrapolation,
}

impl<T: Real> Default for CommodityApoSurfaceConfig<T> {
    fn default() -> Self {
        Self {
            decorrelation_beta: T::zero(),
            displacement: T::zero(),
            strike_extrapolation: CommodityApoStrikeExtrapolation::Flat,
            time_extrapolation: CommodityApoTimeExtrapolation::FlatVolatility,
        }
    }
}

impl<T: Real> CommodityApoSurfaceConfig<T> {
    pub fn with_beta(mut self, decorrelation_beta: T) -> Self {
        self.decorrelation_beta = decorrelation_beta;
        self
    }

    pub fn with_displacement(mut self, displacement: T) -> Self {
        self.displacement = displacement;
        self
    }

    pub fn with_strike_extrapolation(mut self, mode: CommodityApoStrikeExtrapolation) -> Self {
        self.strike_extrapolation = mode;
        self
    }

    pub fn with_time_extrapolation(mut self, mode: CommodityApoTimeExtrapolation) -> Self {
        self.time_extrapolation = mode;
        self
    }

    fn validate(&self) -> Res<()> {
        if !is_nonneg(self.decorrelation_beta) {
            return Err(CommoditySurfaceBasisError::InvalidInput(
                "decorrelation_beta must be finite and >= 0",
            ));
        }
        if !is_nonneg(self.displacement) {
            return Err(CommoditySurfaceBasisError::InvalidInput(
                "displacement must be finite and >= 0",
            ));
        }
        Ok(())
    }
}

/// Single APO expiry smile slice over a shifted forward moneyness grid
/// $m_l = (K + \delta) / (\bar{F}_m + \delta) > 0$.
#[derive(Clone, Debug, PartialEq)]
pub struct CommodityApoSmileSlice<T: Real = f64> {
    pub expiry: f64,
    pub average_forward: T,
    pub discount_factor: T,
    pub moneyness: Vec<f64>,
    pub strikes: Vec<T>,
    pub implied_vols: Vec<T>,
    pub total_variances: Vec<T>,
}

impl<T: Real> CommodityApoSmileSlice<T> {
    /// Interpolated APO implied volatility at shifted forward moneyness
    /// $m = (K + \delta) / (\bar{F}_m + \delta)$.
    pub fn implied_vol_at_moneyness(
        &self,
        moneyness: T,
        strike_extrap: CommodityApoStrikeExtrapolation,
    ) -> Res<T> {
        TapeScope::rollback_on_err(|| {
            if !is_pos(moneyness) {
                return Err(CommoditySurfaceBasisError::InvalidInput(
                    "query moneyness must be finite and > 0",
                ));
            }
            let n = self.moneyness.len();
            if n == 0 || n != self.implied_vols.len() {
                return Err(CommoditySurfaceBasisError::InvalidInput(
                    "APO smile slice is empty or inconsistent",
                ));
            }
            if n == 1 {
                return fin(self.implied_vols[0]);
            }
            let m = moneyness.val();
            if m <= self.moneyness[0] {
                return match strike_extrap {
                    CommodityApoStrikeExtrapolation::Flat => fin(self.implied_vols[0]),
                    CommodityApoStrikeExtrapolation::Linear => {
                        let dm = self.moneyness[1] - self.moneyness[0];
                        let slope = (self.implied_vols[1] - self.implied_vols[0]) / dm;
                        let v = self.implied_vols[0] + slope * (moneyness - self.moneyness[0]);
                        fin(v.max_val(T::from_f64(MIN_EXTRAPOLATED_VOL)))
                    }
                };
            }
            if m >= self.moneyness[n - 1] {
                return match strike_extrap {
                    CommodityApoStrikeExtrapolation::Flat => fin(self.implied_vols[n - 1]),
                    CommodityApoStrikeExtrapolation::Linear => {
                        let dm = self.moneyness[n - 1] - self.moneyness[n - 2];
                        let slope = (self.implied_vols[n - 1] - self.implied_vols[n - 2]) / dm;
                        let v =
                            self.implied_vols[n - 1] + slope * (moneyness - self.moneyness[n - 1]);
                        fin(v.max_val(T::from_f64(MIN_EXTRAPOLATED_VOL)))
                    }
                };
            }
            let idx = self
                .moneyness
                .partition_point(|&x| x <= m)
                .saturating_sub(1)
                .min(n - 2);
            let w =
                (moneyness - self.moneyness[idx]) / (self.moneyness[idx + 1] - self.moneyness[idx]);
            fin(self.implied_vols[idx] + w * (self.implied_vols[idx + 1] - self.implied_vols[idx]))
        })
    }
}

/// Average Price Option implied volatility surface derived via Turnbull–Wakeman two-moment
/// lognormal / shifted-lognormal matching from a base commodity futures volatility surface.
#[derive(Clone, Debug, PartialEq)]
pub struct CommodityApoSurface<T: Real = f64> {
    slices: Vec<CommodityApoSmileSlice<T>>,
    config: CommodityApoSurfaceConfig<T>,
}

impl<T: Real> CommodityApoSurface<T> {
    /// Build an APO volatility surface from averaging schedules, forward moneyness grid,
    /// base forward curve $F(t)$, discount curve $D(t)$, and base futures volatility surface
    /// $\sigma_{\text{fut}}(t, K)$.
    pub fn build<FF, DF, VF>(
        periods: &[CommodityApoPeriod],
        moneyness_grid: &[f64],
        base_forward: FF,
        discount_factor: DF,
        base_vol: VF,
        config: CommodityApoSurfaceConfig<T>,
    ) -> Res<Self>
    where
        FF: Fn(f64) -> Res<T>,
        DF: Fn(f64) -> Res<T>,
        VF: Fn(f64, T) -> Res<T>,
    {
        TapeScope::rollback_on_err(|| {
            config.validate()?;
            if periods.is_empty() {
                return Err(CommoditySurfaceBasisError::InvalidInput(
                    "at least one APO averaging period is required",
                ));
            }
            if moneyness_grid.is_empty()
                || moneyness_grid.iter().any(|&m| !m.is_finite() || m <= 0.0)
                || moneyness_grid.windows(2).any(|w| w[1] <= w[0])
            {
                return Err(CommoditySurfaceBasisError::InvalidInput(
                    "moneyness_grid must be non-empty, finite, > 0, and strictly increasing",
                ));
            }
            for (p_idx, p) in periods.iter().enumerate() {
                if !p.expiry.is_finite() || p.expiry <= 0.0 {
                    return Err(CommoditySurfaceBasisError::InvalidInput(
                        "APO period expiry must be finite and > 0",
                    ));
                }
                if p_idx > 0 && p.expiry <= periods[p_idx - 1].expiry {
                    return Err(CommoditySurfaceBasisError::InvalidInput(
                        "APO period expiries must be strictly increasing",
                    ));
                }
                if p.observations.is_empty() {
                    return Err(CommoditySurfaceBasisError::InvalidInput(
                        "each APO period must contain at least one observation",
                    ));
                }
            }

            let beta = config.decorrelation_beta;
            let disp = config.displacement;
            let mut slices = Vec::with_capacity(periods.len());

            for period in periods {
                let n = period.observations.len();
                let mut w_sum = 0.0_f64;
                for obs in &period.observations {
                    if !obs.fixing_time.is_finite()
                        || !obs.contract_maturity.is_finite()
                        || !obs.weight.is_finite()
                        || obs.fixing_time <= 0.0
                        || obs.fixing_time > period.expiry + BOUNDARY_TIME_TOL
                        || obs.contract_maturity + BOUNDARY_TIME_TOL < obs.fixing_time
                        || obs.weight <= 0.0
                    {
                        return Err(CommoditySurfaceBasisError::InvalidInput(
                            "invalid APO observation fixing time, maturity, or weight",
                        ));
                    }
                    w_sum += obs.weight;
                }
                if !w_sum.is_finite() || w_sum <= 0.0 {
                    return Err(CommoditySurfaceBasisError::InvalidInput(
                        "observation weights must sum to a finite positive value",
                    ));
                }
                let mut shifted_wf = Vec::with_capacity(n);
                let mut avg_fwd = T::zero();
                for obs in &period.observations {
                    let w = obs.weight / w_sum;
                    let f = base_forward(obs.contract_maturity)?;
                    if !f.all_lanes_finite() {
                        return Err(CommoditySurfaceBasisError::NumericalFailure(
                            "non-finite base forward price",
                        ));
                    }
                    let f_sh = f + disp;
                    if !is_pos(f_sh) {
                        return Err(CommoditySurfaceBasisError::NonPositiveForwardPrice {
                            time: obs.contract_maturity,
                            price: f_sh.val(),
                        });
                    }
                    shifted_wf.push(f_sh * w);
                    avg_fwd += f * w;
                }
                let m1 = avg_fwd + disp;
                if !is_pos(m1) {
                    return Err(CommoditySurfaceBasisError::NonPositiveForwardPrice {
                        time: period.expiry,
                        price: m1.val(),
                    });
                }

                let df = discount_factor(period.expiry)?;
                if !is_pos(df) {
                    return Err(CommoditySurfaceBasisError::InvalidInput(
                        "discount factor must be finite and > 0",
                    ));
                }

                // Normalize before forming products so the variance is independent of price units.
                for wf in &mut shifted_wf {
                    *wf /= m1;
                }

                // Only the strict lower triangle is used. Keep active zero-beta sensitivities.
                let mut rho = Vec::new();
                if beta != T::zero() || beta.has_nonzero_derivative_lanes() {
                    rho.reserve(n * (n - 1) / 2);
                    for (i, obs) in period.observations.iter().enumerate() {
                        for prev in &period.observations[..i] {
                            let dt = (obs.contract_maturity - prev.contract_maturity).abs();
                            rho.push((-beta * dt).exp());
                        }
                    }
                }

                let mut obs_vols = Vec::with_capacity(n);
                let mut strikes = Vec::with_capacity(moneyness_grid.len());
                let mut implied_vols = Vec::with_capacity(moneyness_grid.len());
                let mut total_variances = Vec::with_capacity(moneyness_grid.len());

                for &m_lvl in moneyness_grid {
                    let strike = m1 * m_lvl - disp;
                    if !is_pos(strike + disp) {
                        return Err(CommoditySurfaceBasisError::InvalidInput(
                            "shifted strike must be > 0",
                        ));
                    }

                    obs_vols.clear();
                    for obs in &period.observations {
                        let v = base_vol(obs.fixing_time, strike)?;
                        if !is_nonneg(v) {
                            return Err(CommoditySurfaceBasisError::InvalidInput(
                                "base futures volatility must be finite and >= 0",
                            ));
                        }
                        obs_vols.push(v);
                    }

                    // Turnbull-Wakeman two-moment centered variance using exp_m1 / ln_1p.
                    let mut rel_var = T::zero();
                    let mut correlations = rho.iter().copied();
                    for i in 0..n {
                        let ti = period.observations[i].fixing_time;
                        let c_ii = obs_vols[i] * obs_vols[i] * ti;
                        rel_var += shifted_wf[i] * shifted_wf[i] * c_ii.exp_m1();
                        for j in 0..i {
                            let t_min = ti.min(period.observations[j].fixing_time);
                            let corr = correlations.next().unwrap_or_else(T::one);
                            let c_ij = corr * obs_vols[i] * obs_vols[j] * t_min;
                            rel_var += shifted_wf[i] * shifted_wf[j] * c_ij.exp_m1() * 2.0;
                        }
                    }

                    if !rel_var.all_lanes_finite() || rel_var.val() < -1e-10 {
                        return Err(CommoditySurfaceBasisError::NumericalFailure(
                            "Turnbull-Wakeman matched variance is negative or non-finite",
                        ));
                    }
                    let total_var = if rel_var.val() > 0.0 {
                        fin(rel_var.ln_1p())?
                    } else {
                        T::zero()
                    };
                    let sigma = if total_var.val() > 0.0 {
                        fin((total_var / period.expiry).sqrt())?
                    } else {
                        T::zero()
                    };

                    strikes.push(strike);
                    implied_vols.push(sigma);
                    total_variances.push(total_var);
                }

                slices.push(CommodityApoSmileSlice {
                    expiry: period.expiry,
                    average_forward: fin(avg_fwd)?,
                    discount_factor: fin(df)?,
                    moneyness: moneyness_grid.to_vec(),
                    strikes,
                    implied_vols,
                    total_variances,
                });
            }

            Ok(Self { slices, config })
        })
    }

    /// Convenience constructor building an APO surface directly from a base forward curve and a
    /// [`StrippedVolSurface`].
    pub fn from_stripped_vol_surface<DF>(
        periods: &[CommodityApoPeriod],
        moneyness_grid: &[f64],
        base_curve: &CommodityBaseForwardCurve<T>,
        discount_factor: DF,
        vol_surface: &StrippedVolSurface<T>,
        config: CommodityApoSurfaceConfig<T>,
    ) -> Res<Self>
    where
        DF: Fn(f64) -> Res<T>,
    {
        TapeScope::rollback_on_err(|| {
            config.validate()?;
            match vol_surface.vol_model() {
                StripperVolModel::Normal => {
                    return Err(CommoditySurfaceBasisError::InvalidInput(
                        "CommodityApoSurface requires a ShiftedLognormal StrippedVolSurface, not Normal",
                    ));
                }
                StripperVolModel::ShiftedLognormal { displacement } => {
                    if !is_nonneg(displacement) {
                        return Err(CommoditySurfaceBasisError::InvalidInput(
                            "stripped vol surface displacement must be finite and >= 0",
                        ));
                    }
                    let tol = 1e-12
                        * (1.0
                            + displacement
                                .val()
                                .abs()
                                .max(config.displacement.val().abs()));
                    if (displacement.val() - config.displacement.val()).abs() > tol {
                        return Err(CommoditySurfaceBasisError::InvalidInput(
                            "stripped vol surface displacement must match APO surface config displacement",
                        ));
                    }
                }
            }
            base_curve.validate()?;
            Self::build(
                periods,
                moneyness_grid,
                |t| base_curve.price_validated(t),
                discount_factor,
                |t, k| {
                    vol_surface.implied_vol(T::from_f64(t), k).map_err(|_| {
                        CommoditySurfaceBasisError::InvalidInput("base stripped vol lookup failed")
                    })
                },
                config,
            )
        })
    }

    pub fn slices(&self) -> &[CommodityApoSmileSlice<T>] {
        &self.slices
    }

    pub fn slice(&self, index: usize) -> Option<&CommodityApoSmileSlice<T>> {
        self.slices.get(index)
    }

    pub fn config(&self) -> &CommodityApoSurfaceConfig<T> {
        &self.config
    }

    /// Interpolated APO average forward $\bar{F}(t)$ across APO expiries (linear with flat
    /// boundary extrapolation).
    pub fn average_forward(&self, expiry: f64) -> Res<T> {
        TapeScope::rollback_on_err(|| {
            if !expiry.is_finite() || expiry < 0.0 {
                return Err(CommoditySurfaceBasisError::InvalidInput(
                    "query expiry must be finite and >= 0",
                ));
            }
            let m = self.slices.len();
            if expiry <= self.slices[0].expiry {
                return fin(self.slices[0].average_forward);
            }
            if expiry >= self.slices[m - 1].expiry {
                return fin(self.slices[m - 1].average_forward);
            }
            let i = self
                .slices
                .partition_point(|s| s.expiry <= expiry)
                .saturating_sub(1)
                .min(m - 2);
            let s0 = &self.slices[i];
            let s1 = &self.slices[i + 1];
            let alpha = (expiry - s0.expiry) / (s1.expiry - s0.expiry);
            fin(s0.average_forward + (s1.average_forward - s0.average_forward) * alpha)
        })
    }

    /// Log-linearly interpolated discount factor $D(t)$ with $D(0) = 1$.
    pub fn discount_factor(&self, expiry: f64) -> Res<T> {
        TapeScope::rollback_on_err(|| {
            if !expiry.is_finite() || expiry < 0.0 {
                return Err(CommoditySurfaceBasisError::InvalidInput(
                    "query expiry must be finite and >= 0",
                ));
            }
            if expiry == 0.0 {
                return Ok(T::one());
            }
            let m = self.slices.len();
            if expiry <= self.slices[0].expiry {
                let s0 = &self.slices[0];
                return fin((s0.discount_factor.ln() * (expiry / s0.expiry)).exp());
            }
            if expiry >= self.slices[m - 1].expiry {
                let sl = &self.slices[m - 1];
                return fin((sl.discount_factor.ln() * (expiry / sl.expiry)).exp());
            }
            let i = self
                .slices
                .partition_point(|s| s.expiry <= expiry)
                .saturating_sub(1)
                .min(m - 2);
            let s0 = &self.slices[i];
            let s1 = &self.slices[i + 1];
            let alpha = (expiry - s0.expiry) / (s1.expiry - s0.expiry);
            let ln_d0 = s0.discount_factor.ln();
            let ln_d1 = s1.discount_factor.ln();
            fin((ln_d0 + (ln_d1 - ln_d0) * alpha).exp())
        })
    }

    /// Interpolated APO implied volatility at `(expiry, moneyness)` using linear total variance in
    /// time along constant forward moneyness.
    pub fn implied_vol_by_moneyness(&self, expiry: f64, moneyness: T) -> Res<T> {
        TapeScope::rollback_on_err(|| {
            if !expiry.is_finite() || expiry <= 0.0 || !is_pos(moneyness) {
                return Err(CommoditySurfaceBasisError::InvalidInput(
                    "query expiry and moneyness must be finite and > 0",
                ));
            }
            let m = self.slices.len();
            let sx = self.config.strike_extrapolation;
            if expiry <= self.slices[0].expiry {
                return self.slices[0].implied_vol_at_moneyness(moneyness, sx);
            }
            if expiry >= self.slices[m - 1].expiry {
                let v_last = self.slices[m - 1].implied_vol_at_moneyness(moneyness, sx)?;
                return match self.config.time_extrapolation {
                    CommodityApoTimeExtrapolation::FlatVolatility => fin(v_last),
                    CommodityApoTimeExtrapolation::FlatVariance => {
                        fin(v_last * (self.slices[m - 1].expiry / expiry).sqrt())
                    }
                };
            }
            let i = self
                .slices
                .partition_point(|s| s.expiry <= expiry)
                .saturating_sub(1)
                .min(m - 2);
            let s0 = &self.slices[i];
            let s1 = &self.slices[i + 1];
            let v0 = s0.implied_vol_at_moneyness(moneyness, sx)?;
            let v1 = s1.implied_vol_at_moneyness(moneyness, sx)?;
            let w0 = v0 * v0 * s0.expiry;
            let w1 = v1 * v1 * s1.expiry;
            let alpha = (expiry - s0.expiry) / (s1.expiry - s0.expiry);
            let w = w0 + (w1 - w0) * alpha;
            if !w.all_lanes_finite() || w.val() < 0.0 {
                return Err(CommoditySurfaceBasisError::NumericalFailure(
                    "interpolated APO total variance is negative or non-finite",
                ));
            }
            if w.val() == 0.0 {
                Ok(T::zero())
            } else {
                fin((w / expiry).sqrt())
            }
        })
    }

    /// Interpolated APO implied volatility at `(expiry, strike)`.
    pub fn implied_vol(&self, expiry: f64, strike: T) -> Res<T> {
        TapeScope::rollback_on_err(|| {
            let disp = self.config.displacement;
            let k_sh = strike + disp;
            if !is_pos(k_sh) {
                return Err(CommoditySurfaceBasisError::InvalidInput(
                    "shifted query strike must be finite and > 0",
                ));
            }
            let fwd = self.average_forward(expiry)?;
            let f_sh = fwd + disp;
            if !is_pos(f_sh) {
                return Err(CommoditySurfaceBasisError::NonPositiveForwardPrice {
                    time: expiry,
                    price: f_sh.val(),
                });
            }
            self.implied_vol_by_moneyness(expiry, k_sh / f_sh)
        })
    }

    /// Interpolated APO total variance $w(T, K) = \sigma_{\text{APO}}(T, K)^2 T$.
    pub fn total_variance(&self, expiry: f64, strike: T) -> Res<T> {
        TapeScope::rollback_on_err(|| {
            let v = self.implied_vol(expiry, strike)?;
            fin(v * v * expiry)
        })
    }

    /// Moment-matched Black / shifted-Black discounted APO option price at `(expiry, strike)`.
    pub fn price_apo_option(&self, expiry: f64, strike: T, is_call: bool) -> Res<T> {
        TapeScope::rollback_on_err(|| {
            let fwd = self.average_forward(expiry)?;
            let df = self.discount_factor(expiry)?;
            let vol = self.implied_vol(expiry, strike)?;
            let disp = self.config.displacement;
            let f_sh = fwd + disp;
            let k_sh = strike + disp;
            if !is_pos(f_sh) || !is_pos(k_sh) {
                return Err(CommoditySurfaceBasisError::InvalidInput(
                    "shifted forward and strike must be > 0",
                ));
            }
            let undisc = black76_with_difference(
                f_sh,
                k_sh,
                fwd - strike,
                vol,
                T::from_f64(expiry),
                is_call,
            );
            fin(df * undisc)
        })
    }

    /// Equivalent unshifted Black-76 implied volatility of the moment-matched APO price.
    ///
    /// When `displacement == 0`, returns [`Self::implied_vol`] directly; when `displacement > 0`,
    /// prices the OTM shifted-lognormal APO and inverts its unshifted Black implied volatility.
    pub fn unshifted_black_implied_vol(&self, expiry: f64, strike: T) -> Res<T> {
        TapeScope::rollback_on_err(|| {
            if self.config.displacement.val() == 0.0
                && !self.config.displacement.has_nonzero_derivative_lanes()
            {
                return self.implied_vol(expiry, strike);
            }
            let fwd = self.average_forward(expiry)?;
            if !is_pos(fwd) || !is_pos(strike) {
                return Err(CommoditySurfaceBasisError::InvalidInput(
                    "unshifted Black implied vol requires forward > 0 and strike > 0",
                ));
            }
            let vol = self.implied_vol(expiry, strike)?;
            let disp = self.config.displacement;
            let is_call = strike.val() >= fwd.val();
            let undisc = black76_with_difference(
                fwd + disp,
                strike + disp,
                fwd - strike,
                vol,
                T::from_f64(expiry),
                is_call,
            );
            implied_black_vol(fwd, strike, T::from_f64(expiry), undisc, is_call).map_err(|_| {
                CommoditySurfaceBasisError::NumericalFailure(
                    "failed to invert unshifted Black APO implied volatility",
                )
            })
        })
    }
}

// ============================================================================
// 2. Shared Base Forward Curve & Basis Conventions
// ============================================================================

/// Base commodity forward curve underlying [`CommodityBasisPriceCurve`] and
/// [`CommodityAverageBasisPriceCurve`].
#[derive(Clone, Debug, PartialEq)]
pub enum CommodityBaseForwardCurve<T: Real = f64> {
    /// Seasonal/log-linear futures curve from `ql-commodities`.
    Futures(CommodityFuturesCurve<T>),
    /// Piecewise-linear forward pillar curve with flat boundary extrapolation.
    Linear { times: Vec<f64>, prices: Vec<T> },
    /// Flat constant forward price $F_{\text{base}}(t) \equiv F_0$.
    Flat(T),
}

impl<T: Real> CommodityBaseForwardCurve<T> {
    pub fn from_futures_curve(curve: CommodityFuturesCurve<T>) -> Self {
        Self::Futures(curve)
    }

    pub fn linear(times: Vec<f64>, prices: Vec<T>) -> Res<Self> {
        TapeScope::rollback_on_err(|| {
            let curve = Self::Linear { times, prices };
            curve.validate()?;
            Ok(curve)
        })
    }

    pub fn flat(price: T) -> Res<Self> {
        TapeScope::rollback_on_err(|| {
            let curve = Self::Flat(price);
            curve.validate()?;
            Ok(curve)
        })
    }

    fn validate(&self) -> Res<()> {
        match self {
            Self::Futures(c) => {
                if c.times.is_empty() || c.times.len() != c.log_base_forwards.len() {
                    return Err(CommoditySurfaceBasisError::InvalidInput(
                        "base CommodityFuturesCurve must have non-empty matching pillars",
                    ));
                }
                if c.times
                    .iter()
                    .any(|t| !t.all_lanes_finite() || t.val() < 0.0)
                    || c.times.windows(2).any(|w| w[1].val() <= w[0].val())
                    || c.log_base_forwards.iter().any(|x| !x.all_lanes_finite())
                {
                    return Err(CommoditySurfaceBasisError::InvalidInput(
                        "base CommodityFuturesCurve has invalid pillar times or forwards",
                    ));
                }
                Ok(())
            }
            Self::Linear { times, prices } => {
                if times.is_empty() || times.len() != prices.len() {
                    return Err(CommoditySurfaceBasisError::InvalidInput(
                        "base linear curve pillars must be non-empty with matching lengths",
                    ));
                }
                if times.iter().any(|&t| !t.is_finite() || t < 0.0)
                    || times.windows(2).any(|w| w[1] <= w[0])
                    || prices.iter().any(|p| !p.all_lanes_finite())
                {
                    return Err(CommoditySurfaceBasisError::InvalidInput(
                        "base linear curve times must be finite, >= 0, strictly increasing with finite prices",
                    ));
                }
                Ok(())
            }
            Self::Flat(p) => {
                if !p.all_lanes_finite() {
                    return Err(CommoditySurfaceBasisError::InvalidInput(
                        "flat base forward price must be finite",
                    ));
                }
                Ok(())
            }
        }
    }

    fn pillar_times(&self) -> Vec<f64> {
        match self {
            Self::Futures(c) => c.times.iter().map(|t| t.val()).collect(),
            Self::Linear { times, .. } => times.clone(),
            Self::Flat(_) => vec![0.0],
        }
    }

    pub fn price(&self, t: f64) -> Res<T> {
        TapeScope::rollback_on_err(|| {
            self.validate()?;
            self.price_validated(t)
        })
    }

    // Basis curves validate their private base grid once at construction.
    fn price_validated(&self, t: f64) -> Res<T> {
        if !t.is_finite() || t < 0.0 {
            return Err(CommoditySurfaceBasisError::InvalidInput(
                "query time must be finite and >= 0",
            ));
        }
        match self {
            Self::Futures(c) => fin(c.futures_price(T::from_f64(t))),
            Self::Linear { times, prices } => eval_basis_grid(
                times,
                prices,
                CommodityBasisInterpolation::PiecewiseLinear,
                t,
            ),
            Self::Flat(p) => fin(*p),
        }
    }
}

/// Combination rule between base forward curve $F_{\text{base}}(t)$ and basis curve $B(t)$.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CommodityBasisConvention {
    /// Additive spread: $F_{\text{loc}}(t) = F_{\text{base}}(t) + B(t)$ (`add_basis = true`).
    Additive,
    /// Subtractive spread: $F_{\text{loc}}(t) = F_{\text{base}}(t) - B(t)$ (`add_basis = false`).
    Subtractive,
    /// Multiplicative/ratio basis: $F_{\text{loc}}(t) = F_{\text{base}}(t) \cdot B(t)$.
    Multiplicative,
}

impl CommodityBasisConvention {
    pub fn from_add_basis(add_basis: bool) -> Self {
        if add_basis {
            Self::Additive
        } else {
            Self::Subtractive
        }
    }
}

/// Basis curve interpolation mode across pillar times $t_0 < t_1 < \dots < t_{M-1}$.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CommodityBasisInterpolation {
    /// Backward-flat step function: $B(t) = B_0$ for $t \le t_0$, $B(t) = B_k$ for
    /// $t_{k-1} < t \le t_k$, and $B(t) = B_{M-1}$ for $t > t_{M-1}$.
    PiecewiseConstant,
    /// Continuous piecewise-linear interpolation across $(t_k, B_k)$ with flat extrapolation
    /// outside $[t_0, t_{M-1}]$.
    PiecewiseLinear,
}

fn eval_basis_grid<T: Real>(
    times: &[f64],
    values: &[T],
    interpolation: CommodityBasisInterpolation,
    t: f64,
) -> Res<T> {
    if !t.is_finite() || t < 0.0 {
        return Err(CommoditySurfaceBasisError::InvalidInput(
            "query time must be finite and >= 0",
        ));
    }
    let n = times.len();
    if n == 0 || n != values.len() {
        return Err(CommoditySurfaceBasisError::InvalidInput(
            "basis pillar grid is empty or inconsistent",
        ));
    }
    if n == 1 || t <= times[0] {
        return fin(values[0]);
    }
    if t >= times[n - 1] {
        return fin(values[n - 1]);
    }
    match interpolation {
        CommodityBasisInterpolation::PiecewiseConstant => {
            // Right-continuous backward-flat: find smallest k with t <= times[k].
            let idx = times.partition_point(|&x| x < t).min(n - 1);
            fin(values[idx])
        }
        CommodityBasisInterpolation::PiecewiseLinear => {
            let idx = times
                .partition_point(|&x| x <= t)
                .saturating_sub(1)
                .min(n - 2);
            let alpha = (t - times[idx]) / (times[idx + 1] - times[idx]);
            fin(values[idx] + (values[idx + 1] - values[idx]) * alpha)
        }
    }
}

fn combine_base_and_basis<T: Real>(
    base: T,
    basis: T,
    convention: CommodityBasisConvention,
    enforce_positive_price: bool,
    time: f64,
) -> Res<T> {
    let px = match convention {
        CommodityBasisConvention::Additive => base + basis,
        CommodityBasisConvention::Subtractive => base - basis,
        CommodityBasisConvention::Multiplicative => base * basis,
    };
    let px = fin(px)?;
    if enforce_positive_price && px.val() <= 0.0 {
        return Err(CommoditySurfaceBasisError::NonPositiveForwardPrice {
            time,
            price: px.val(),
        });
    }
    Ok(px)
}

// ============================================================================
// 3. CommodityBasisPillar<T> & CommodityBasisPriceCurve<T>
// ============================================================================

/// Single basis quote pillar `(time, basis)` for [`CommodityBasisPriceCurve`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CommodityBasisPillar<T: Real = f64> {
    pub time: f64,
    pub basis: T,
}

impl<T: Real> CommodityBasisPillar<T> {
    pub fn new(time: f64, basis: T) -> Self {
        Self { time, basis }
    }
}

/// Configuration for [`CommodityBasisPriceCurve`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CommodityBasisCurveConfig {
    pub convention: CommodityBasisConvention,
    pub interpolation: CommodityBasisInterpolation,
    pub enforce_positive_price: bool,
}

impl Default for CommodityBasisCurveConfig {
    fn default() -> Self {
        Self {
            convention: CommodityBasisConvention::Additive,
            interpolation: CommodityBasisInterpolation::PiecewiseLinear,
            enforce_positive_price: true,
        }
    }
}

impl CommodityBasisCurveConfig {
    pub fn with_convention(mut self, convention: CommodityBasisConvention) -> Self {
        self.convention = convention;
        self
    }

    pub fn with_add_basis(mut self, add_basis: bool) -> Self {
        self.convention = CommodityBasisConvention::from_add_basis(add_basis);
        self
    }

    pub fn with_interpolation(mut self, interpolation: CommodityBasisInterpolation) -> Self {
        self.interpolation = interpolation;
        self
    }

    pub fn with_enforce_positive_price(mut self, enforce: bool) -> Self {
        self.enforce_positive_price = enforce;
        self
    }
}

/// Regional/grade forward price curve constructed from a base forward curve and basis pillars:
/// - `Additive`: $F_{\text{loc}}(t) = F_{\text{base}}(t) + B(t)$
/// - `Subtractive`: $F_{\text{loc}}(t) = F_{\text{base}}(t) - B(t)$
/// - `Multiplicative`: $F_{\text{loc}}(t) = F_{\text{base}}(t) \cdot B(t)$
#[derive(Clone, Debug, PartialEq)]
pub struct CommodityBasisPriceCurve<T: Real = f64> {
    base_curve: CommodityBaseForwardCurve<T>,
    pillar_times: Vec<f64>,
    pillar_bases: Vec<T>,
    config: CommodityBasisCurveConfig,
}

impl<T: Real> CommodityBasisPriceCurve<T> {
    pub fn new(
        base_curve: CommodityBaseForwardCurve<T>,
        pillars: &[CommodityBasisPillar<T>],
        config: CommodityBasisCurveConfig,
    ) -> Res<Self> {
        TapeScope::rollback_on_err(|| {
            base_curve.validate()?;
            if pillars.is_empty() {
                return Err(CommoditySurfaceBasisError::InvalidInput(
                    "basis curve requires at least one pillar",
                ));
            }
            let mut pillar_times = Vec::with_capacity(pillars.len());
            let mut pillar_bases = Vec::with_capacity(pillars.len());
            for (idx, p) in pillars.iter().enumerate() {
                if !p.time.is_finite() || p.time < 0.0 || !p.basis.all_lanes_finite() {
                    return Err(CommoditySurfaceBasisError::InvalidInput(
                        "basis pillars must have finite non-negative time and finite basis",
                    ));
                }
                if idx > 0 && p.time <= pillars[idx - 1].time {
                    return Err(CommoditySurfaceBasisError::InvalidInput(
                        "basis pillar times must be strictly increasing",
                    ));
                }
                if config.convention == CommodityBasisConvention::Multiplicative
                    && config.enforce_positive_price
                    && p.basis.val() <= 0.0
                {
                    return Err(CommoditySurfaceBasisError::InvalidInput(
                        "multiplicative basis factor must be > 0 when enforcing positive prices",
                    ));
                }
                pillar_times.push(p.time);
                pillar_bases.push(p.basis);
            }

            let curve = Self {
                base_curve,
                pillar_times,
                pillar_bases,
                config,
            };

            if config.enforce_positive_price {
                for &t in &curve.pillar_times {
                    let _ = curve.price(t)?;
                }
                for t in curve.base_curve.pillar_times() {
                    let _ = curve.price(t)?;
                }
            }
            Ok(curve)
        })
    }

    /// Convenience constructor matching ORE's `add_basis: bool` (`true` -> `F_base + B`,
    /// `false` -> `F_base - B`) with piecewise-linear flat-extrapolated basis interpolation.
    pub fn from_add_basis(
        base_curve: CommodityBaseForwardCurve<T>,
        pillars: &[CommodityBasisPillar<T>],
        add_basis: bool,
        enforce_positive_price: bool,
    ) -> Res<Self> {
        Self::new(
            base_curve,
            pillars,
            CommodityBasisCurveConfig::default()
                .with_add_basis(add_basis)
                .with_enforce_positive_price(enforce_positive_price),
        )
    }

    pub fn base_curve(&self) -> &CommodityBaseForwardCurve<T> {
        &self.base_curve
    }

    pub fn pillar_times(&self) -> &[f64] {
        &self.pillar_times
    }

    pub fn pillar_bases(&self) -> &[T] {
        &self.pillar_bases
    }

    pub fn config(&self) -> CommodityBasisCurveConfig {
        self.config
    }

    /// Interpolated basis $B(t)$ with flat boundary extrapolation.
    pub fn basis(&self, t: f64) -> Res<T> {
        TapeScope::rollback_on_err(|| {
            eval_basis_grid(
                &self.pillar_times,
                &self.pillar_bases,
                self.config.interpolation,
                t,
            )
        })
    }

    /// Underlying base forward price $F_{\text{base}}(t)$.
    pub fn base_price(&self, t: f64) -> Res<T> {
        TapeScope::rollback_on_err(|| self.base_curve.price_validated(t))
    }

    /// Outright regional/grade forward price $F_{\text{loc}}(t)$.
    pub fn price(&self, t: f64) -> Res<T> {
        TapeScope::rollback_on_err(|| {
            let f_base = self.base_curve.price_validated(t)?;
            let b = eval_basis_grid(
                &self.pillar_times,
                &self.pillar_bases,
                self.config.interpolation,
                t,
            )?;
            combine_base_and_basis(
                f_base,
                b,
                self.config.convention,
                self.config.enforce_positive_price,
                t,
            )
        })
    }
}

// ============================================================================
// 4. CommodityAverageBasisPillar<T> & CommodityAverageBasisPriceCurve<T>
// ============================================================================

/// Quoted average-basis swap pillar over a settlement window $[s_k, e_k]$.
#[derive(Clone, Debug, PartialEq)]
pub struct CommodityAverageBasisPillar<T: Real = f64> {
    /// Settlement window start time $s_k \ge 0$.
    pub start_time: f64,
    /// Settlement window end time $e_k \ge s_k$ (defines pillar time $t_k = e_k$).
    pub end_time: f64,
    /// Discrete fixing times $\{t_{k,1}, \dots, t_{k,n_k}\} \subset [s_k, e_k]$.
    pub observation_times: Vec<f64>,
    /// Optional positive averaging weights (e.g. discount factors $D(t_{k,j})$); normalized to
    /// sum to `1`. When `None`, uses equal arithmetic weights $1 / n_k$.
    pub weights: Option<Vec<T>>,
    /// Quoted average-basis swap spread $\bar{B}_k$.
    pub quoted_average_basis: T,
}

impl<T: Real> CommodityAverageBasisPillar<T> {
    /// Create a pillar with `num_observations` evenly spaced fixing times
    /// $t_{k,j} = s_k + \frac{j + 1}{n_k}(e_k - s_k) \in (s_k, e_k]$ and equal arithmetic weights.
    pub fn uniform(
        start_time: f64,
        end_time: f64,
        num_observations: usize,
        quoted_average_basis: T,
    ) -> Res<Self> {
        TapeScope::rollback_on_err(|| {
            if !start_time.is_finite()
                || !end_time.is_finite()
                || start_time < 0.0
                || end_time < start_time
                || num_observations == 0
                || !quoted_average_basis.all_lanes_finite()
            {
                return Err(CommoditySurfaceBasisError::InvalidInput(
                    "invalid uniform average-basis pillar specification",
                ));
            }
            let observation_times = if num_observations == 1 || end_time == start_time {
                vec![end_time; num_observations]
            } else {
                let dt = (end_time - start_time) / (num_observations as f64);
                (1..=num_observations)
                    .map(|j| {
                        if j == num_observations {
                            end_time
                        } else {
                            start_time + (j as f64) * dt
                        }
                    })
                    .collect()
            };
            Ok(Self {
                start_time,
                end_time,
                observation_times,
                weights: None,
                quoted_average_basis,
            })
        })
    }

    /// Create a pillar from explicit fixing times with equal arithmetic weights.
    pub fn from_observations(
        start_time: f64,
        end_time: f64,
        observation_times: Vec<f64>,
        quoted_average_basis: T,
    ) -> Self {
        Self {
            start_time,
            end_time,
            observation_times,
            weights: None,
            quoted_average_basis,
        }
    }

    /// Attach positive averaging weights (for example, settlement discount factors $D(t_{k,j})$).
    pub fn with_weights(mut self, weights: Vec<T>) -> Self {
        self.weights = Some(weights);
        self
    }

    /// Alias for [`Self::with_weights`] emphasizing discount-weighted average-basis swaps.
    pub fn with_discount_factors(mut self, discount_factors: Vec<T>) -> Self {
        self.weights = Some(discount_factors);
        self
    }
}

/// Configuration for [`CommodityAverageBasisPriceCurve`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CommodityAverageBasisCurveConfig {
    pub convention: CommodityBasisConvention,
    pub interpolation: CommodityBasisInterpolation,
    pub enforce_positive_price: bool,
}

impl Default for CommodityAverageBasisCurveConfig {
    fn default() -> Self {
        Self {
            convention: CommodityBasisConvention::Additive,
            interpolation: CommodityBasisInterpolation::PiecewiseLinear,
            enforce_positive_price: true,
        }
    }
}

impl CommodityAverageBasisCurveConfig {
    pub fn with_convention(mut self, convention: CommodityBasisConvention) -> Self {
        self.convention = convention;
        self
    }

    pub fn with_add_basis(mut self, add_basis: bool) -> Self {
        self.convention = CommodityBasisConvention::from_add_basis(add_basis);
        self
    }

    pub fn with_interpolation(mut self, interpolation: CommodityBasisInterpolation) -> Self {
        self.interpolation = interpolation;
        self
    }

    pub fn with_enforce_positive_price(mut self, enforce: bool) -> Self {
        self.enforce_positive_price = enforce;
        self
    }
}

/// Sequentially bootstrapped commodity basis forward curve reproducing quoted average-basis swaps.
///
/// Bootstraps piecewise-constant or piecewise-linear basis pillars $B(t_k)$ sequentially over
/// ordered settlement windows $[s_k, e_k]$ so that every swap satisfies
/// $\sum_{j=1}^{n_k} w_{k,j} (F_{\text{loc}}(t_{k,j}) - F_{\text{base}}(t_{k,j})) = \bar{B}_k$
/// (or $F_{\text{base}} - F_{\text{loc}}$ when `Subtractive`).
#[derive(Clone, Debug, PartialEq)]
pub struct CommodityAverageBasisPriceCurve<T: Real = f64> {
    base_curve: CommodityBaseForwardCurve<T>,
    pillar_times: Vec<f64>,
    pillar_bases: Vec<T>,
    config: CommodityAverageBasisCurveConfig,
}

impl<T: Real> CommodityAverageBasisPriceCurve<T> {
    /// Sequentially bootstrap basis pillars $B(t_k)$ to reprice all input average-basis swaps.
    pub fn bootstrap(
        base_curve: CommodityBaseForwardCurve<T>,
        pillars: &[CommodityAverageBasisPillar<T>],
        config: CommodityAverageBasisCurveConfig,
    ) -> Res<Self> {
        TapeScope::rollback_on_err(|| {
            base_curve.validate()?;
            if pillars.is_empty() {
                return Err(CommoditySurfaceBasisError::InvalidInput(
                    "average-basis bootstrap requires at least one swap pillar",
                ));
            }

            let m = pillars.len();
            let mut pillar_times = Vec::with_capacity(m);
            let mut pillar_bases = Vec::with_capacity(m);

            for (k, pillar) in pillars.iter().enumerate() {
                if !pillar.start_time.is_finite()
                    || !pillar.end_time.is_finite()
                    || pillar.start_time < 0.0
                    || pillar.end_time < pillar.start_time
                    || !pillar.quoted_average_basis.all_lanes_finite()
                {
                    return Err(CommoditySurfaceBasisError::InvalidInput(
                        "average-basis pillar has invalid window bounds or quote",
                    ));
                }
                if k > 0 && pillar.end_time <= pillars[k - 1].end_time {
                    return Err(CommoditySurfaceBasisError::InvalidInput(
                        "average-basis pillar end times must be strictly increasing",
                    ));
                }
                if pillar.observation_times.is_empty() {
                    return Err(CommoditySurfaceBasisError::InvalidInput(
                        "average-basis pillar must have at least one observation time",
                    ));
                }
                for &t in &pillar.observation_times {
                    if !t.is_finite() || t < pillar.start_time || t > pillar.end_time {
                        return Err(CommoditySurfaceBasisError::InvalidInput(
                            "observation time lies outside its pillar settlement window [s_k, e_k]",
                        ));
                    }
                }

                let weights = normalize_pillar_weights(
                    pillar.observation_times.len(),
                    pillar.weights.as_deref(),
                )?;
                let prev_end = if k == 0 {
                    f64::NEG_INFINITY
                } else {
                    pillar_times[k - 1]
                };
                let cur_end = pillar.end_time;

                let mut known_sum = T::zero();
                let mut active_coeff = T::zero();

                for (&t_obs, &w) in pillar.observation_times.iter().zip(&weights) {
                    let scale_t = match config.convention {
                        CommodityBasisConvention::Additive
                        | CommodityBasisConvention::Subtractive => T::one(),
                        CommodityBasisConvention::Multiplicative => {
                            let fb = base_curve.price_validated(t_obs)?;
                            if !is_pos(fb) {
                                return Err(CommoditySurfaceBasisError::BootstrapFailed {
                                    pillar_index: k,
                                    reason: "multiplicative bootstrap requires positive base forward",
                                });
                            }
                            fb
                        }
                    };

                    let mut add_known_basis = |b_known: T| match config.convention {
                        CommodityBasisConvention::Additive
                        | CommodityBasisConvention::Subtractive => {
                            known_sum += w * b_known;
                        }
                        CommodityBasisConvention::Multiplicative => {
                            known_sum += w * scale_t * (b_known - T::one());
                        }
                    };

                    if k == 0 {
                        // All observations in window 0 sit at or below e_0, where B(t) = B_0.
                        match config.convention {
                            CommodityBasisConvention::Additive
                            | CommodityBasisConvention::Subtractive => {
                                active_coeff += w;
                            }
                            CommodityBasisConvention::Multiplicative => {
                                known_sum -= w * scale_t;
                                active_coeff += w * scale_t;
                            }
                        }
                    } else if t_obs <= prev_end {
                        let b_known = eval_basis_grid(
                            &pillar_times,
                            &pillar_bases,
                            config.interpolation,
                            t_obs,
                        )?;
                        add_known_basis(b_known);
                    } else {
                        match config.interpolation {
                            CommodityBasisInterpolation::PiecewiseConstant => {
                                match config.convention {
                                    CommodityBasisConvention::Additive
                                    | CommodityBasisConvention::Subtractive => {
                                        active_coeff += w;
                                    }
                                    CommodityBasisConvention::Multiplicative => {
                                        known_sum -= w * scale_t;
                                        active_coeff += w * scale_t;
                                    }
                                }
                            }
                            CommodityBasisInterpolation::PiecewiseLinear => {
                                let alpha =
                                    ((t_obs - prev_end) / (cur_end - prev_end)).clamp(0.0, 1.0);
                                let b_prev = pillar_bases[k - 1];
                                match config.convention {
                                    CommodityBasisConvention::Additive
                                    | CommodityBasisConvention::Subtractive => {
                                        known_sum += w * b_prev * (1.0 - alpha);
                                        active_coeff += w * alpha;
                                    }
                                    CommodityBasisConvention::Multiplicative => {
                                        known_sum +=
                                            w * scale_t * (b_prev * (1.0 - alpha) - T::one());
                                        active_coeff += w * scale_t * alpha;
                                    }
                                }
                            }
                        }
                    }
                }

                if !active_coeff.all_lanes_finite() || active_coeff.val() <= 1e-15 {
                    return Err(CommoditySurfaceBasisError::BootstrapFailed {
                        pillar_index: k,
                        reason: "pillar has no active observation weight beyond previous pillar end",
                    });
                }

                let b_k = fin((pillar.quoted_average_basis - known_sum) / active_coeff)?;
                if config.convention == CommodityBasisConvention::Multiplicative
                    && config.enforce_positive_price
                    && b_k.val() <= 0.0
                {
                    return Err(CommoditySurfaceBasisError::BootstrapFailed {
                        pillar_index: k,
                        reason: "bootstrapped multiplicative basis factor is non-positive",
                    });
                }
                pillar_times.push(cur_end);
                pillar_bases.push(b_k);
            }

            let curve = Self {
                base_curve,
                pillar_times,
                pillar_bases,
                config,
            };

            if config.enforce_positive_price {
                for &t in &curve.pillar_times {
                    let _ = curve.price(t)?;
                }
                for p in pillars {
                    for &t in &p.observation_times {
                        let _ = curve.price(t)?;
                    }
                }
                for t in curve.base_curve.pillar_times() {
                    let _ = curve.price(t)?;
                }
            }
            Ok(curve)
        })
    }

    pub fn base_curve(&self) -> &CommodityBaseForwardCurve<T> {
        &self.base_curve
    }

    pub fn pillar_times(&self) -> &[f64] {
        &self.pillar_times
    }

    pub fn pillar_bases(&self) -> &[T] {
        &self.pillar_bases
    }

    pub fn config(&self) -> CommodityAverageBasisCurveConfig {
        self.config
    }

    /// Outright local forward prices evaluated at each bootstrapped pillar end time.
    pub fn pillar_local_prices(&self) -> Res<Vec<T>> {
        TapeScope::rollback_on_err(|| self.pillar_times.iter().map(|&t| self.price(t)).collect())
    }

    /// Interpolated bootstrapped basis $B(t)$.
    pub fn basis(&self, t: f64) -> Res<T> {
        TapeScope::rollback_on_err(|| {
            eval_basis_grid(
                &self.pillar_times,
                &self.pillar_bases,
                self.config.interpolation,
                t,
            )
        })
    }

    /// Underlying base forward price $F_{\text{base}}(t)$.
    pub fn base_price(&self, t: f64) -> Res<T> {
        TapeScope::rollback_on_err(|| self.base_curve.price_validated(t))
    }

    /// Outright regional/grade forward price $F_{\text{loc}}(t)$.
    pub fn price(&self, t: f64) -> Res<T> {
        TapeScope::rollback_on_err(|| {
            let f_base = self.base_curve.price_validated(t)?;
            let b = eval_basis_grid(
                &self.pillar_times,
                &self.pillar_bases,
                self.config.interpolation,
                t,
            )?;
            combine_base_and_basis(
                f_base,
                b,
                self.config.convention,
                self.config.enforce_positive_price,
                t,
            )
        })
    }

    /// Reprice an average-basis swap over `observation_times` (with optional positive weights
    /// normalized to sum to `1`): computes
    /// $\sum_j w_j (F_{\text{loc}}(t_j) - F_{\text{base}}(t_j))$ for `Additive`/`Multiplicative`
    /// and $\sum_j w_j (F_{\text{base}}(t_j) - F_{\text{loc}}(t_j))$ for `Subtractive`.
    pub fn average_basis_spread(&self, observation_times: &[f64], weights: Option<&[T]>) -> Res<T> {
        TapeScope::rollback_on_err(|| {
            if observation_times.is_empty() {
                return Err(CommoditySurfaceBasisError::InvalidInput(
                    "observation_times must be non-empty",
                ));
            }
            let norm_w = normalize_pillar_weights(observation_times.len(), weights)?;
            let mut sum = T::zero();
            for (&t, &w) in observation_times.iter().zip(&norm_w) {
                let base = self.base_curve.price_validated(t)?;
                let basis = self.basis(t)?;
                // Check the outright, but avoid differencing two nearly equal prices.
                combine_base_and_basis(
                    base,
                    basis,
                    self.config.convention,
                    self.config.enforce_positive_price,
                    t,
                )?;
                let diff = match self.config.convention {
                    CommodityBasisConvention::Additive | CommodityBasisConvention::Subtractive => {
                        basis
                    }
                    CommodityBasisConvention::Multiplicative => base * (basis - T::one()),
                };
                sum += w * diff;
            }
            fin(sum)
        })
    }

    /// Weighted average outright local forward price $\sum_j w_j F_{\text{loc}}(t_j)$.
    pub fn average_local_price(&self, observation_times: &[f64], weights: Option<&[T]>) -> Res<T> {
        TapeScope::rollback_on_err(|| {
            if observation_times.is_empty() {
                return Err(CommoditySurfaceBasisError::InvalidInput(
                    "observation_times must be non-empty",
                ));
            }
            let norm_w = normalize_pillar_weights(observation_times.len(), weights)?;
            let mut sum = T::zero();
            for (&t, &w) in observation_times.iter().zip(&norm_w) {
                sum += w * self.price(t)?;
            }
            fin(sum)
        })
    }

    /// Convert the bootstrapped curve into a [`CommodityBasisPriceCurve`] over the same pillars.
    pub fn to_basis_curve(&self) -> Res<CommodityBasisPriceCurve<T>> {
        let pillars: Vec<CommodityBasisPillar<T>> = self
            .pillar_times
            .iter()
            .zip(&self.pillar_bases)
            .map(|(&t, &b)| CommodityBasisPillar::new(t, b))
            .collect();
        CommodityBasisPriceCurve::new(
            self.base_curve.clone(),
            &pillars,
            CommodityBasisCurveConfig {
                convention: self.config.convention,
                interpolation: self.config.interpolation,
                enforce_positive_price: self.config.enforce_positive_price,
            },
        )
    }
}

fn normalize_pillar_weights<T: Real>(n: usize, weights: Option<&[T]>) -> Res<Vec<T>> {
    match weights {
        None => {
            let w = T::from_f64(1.0 / (n as f64));
            Ok(vec![w; n])
        }
        Some(raw) => {
            if raw.len() != n {
                return Err(CommoditySurfaceBasisError::InvalidInput(
                    "weights length must match observation_times length",
                ));
            }
            let mut sum = T::zero();
            for &w in raw {
                if !is_pos(w) {
                    return Err(CommoditySurfaceBasisError::InvalidInput(
                        "observation weights must be finite and strictly positive",
                    ));
                }
                sum += w;
            }
            if !is_pos(sum) {
                return Err(CommoditySurfaceBasisError::InvalidInput(
                    "sum of observation weights must be finite and > 0",
                ));
            }
            Ok(raw.iter().map(|&w| w / sum).collect())
        }
    }
}
