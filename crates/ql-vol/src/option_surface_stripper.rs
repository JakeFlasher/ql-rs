//! Implied volatility surface stripping from European Call/Put option price slices.
//!
//! Recovers per-expiry forwards $F(T_i)$ and discount factors $D(T_i)$ via put–call parity
//! (either from a known discount factor with near-ATM parity weighting or via joint linear
//! parity regression $C(K_j) - P(K_j) = a_i - b_i K_j$), selects OTM options with ORE-style
//! single-sided fallback, enforces no-arbitrage price bounds, and inverts Shifted-Lognormal
//! (Black-76) or Normal (Bachelier) implied volatilities with safeguarded Halley/Newton primal
//! polishing and exact implicit-function-theorem (IFT) AD lifting.
//!
//! Reference: ORE/QuantExt `qle/termstructures/eqcommoptionsurfacestripper.{hpp,cpp}`.

use crate::black::quoted_time_value;
use crate::implied::{Distribution, Otm};
use crate::piecewise_variance_surface::{linear_segment, total_variance};
use ql_ad::{Real, ScaledJetCoeff as Wide, TapeScope};
use ql_math::scaled_math::mul_ratio;
use std::borrow::Cow;
use thiserror::Error;

const MIN_EXTRAPOLATED_VOL: f64 = 1e-8;
const STRIKE_PAIR_REL_EPS: f64 = 1.0;

/// Errors returned by [`OptionSurfaceStripper`] and [`StrippedVolSurface`].
#[derive(Debug, Clone, Error, PartialEq)]
pub enum OptionSurfaceStripperError {
    #[error("invalid option surface stripper input: {0}")]
    InvalidInput(&'static str),
    #[error(
        "slice at expiry {expiry} has insufficient paired call/put strikes ({found} found, {required} required)"
    )]
    InsufficientPairedStrikes {
        expiry: f64,
        found: usize,
        required: usize,
    },
    #[error(
        "put-call parity regression produced non-positive discount factor {discount_factor} at expiry {expiry}"
    )]
    NonPositiveDiscountFactor { expiry: f64, discount_factor: f64 },
    #[error(
        "put-call parity violation at expiry {expiry}, strike {strike}: residual {residual:.3e} exceeds tolerance {tolerance:.3e}"
    )]
    PutCallParityViolation {
        expiry: f64,
        strike: f64,
        residual: f64,
        tolerance: f64,
    },
    #[error("invalid shifted-lognormal coordinate at expiry {expiry}: shifted value {value} <= 0")]
    InvalidShiftedCoordinate { expiry: f64, value: f64 },
    #[error(
        "no-arbitrage bound violation at expiry {expiry}, strike {strike} (is_call={is_call}): undiscounted price {undiscounted_price} outside ({lower_bound}, {upper_bound})"
    )]
    ArbitrageBoundViolation {
        expiry: f64,
        strike: f64,
        is_call: bool,
        undiscounted_price: f64,
        lower_bound: f64,
        upper_bound: f64,
    },
    #[error(
        "implied volatility inversion failed at expiry {expiry}, strike {strike} (is_call={is_call})"
    )]
    ImpliedVolSolverFailed {
        expiry: f64,
        strike: f64,
        is_call: bool,
    },
    #[error("numerical failure: {0}")]
    NumericalFailure(&'static str),
}

type Res<U> = Result<U, OptionSurfaceStripperError>;

/// Volatility model convention for [`OptionSurfaceStripper`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum StripperVolModel<T: Real = f64> {
    /// Shifted Black-76 lognormal model with displacement $\delta \ge 0$
    /// requiring $F + \delta > 0$ and $K + \delta > 0$.
    ShiftedLognormal { displacement: T },
    /// Bachelier (normal) model supporting arbitrary signed forwards and strikes.
    Normal,
}

impl<T: Real> Default for StripperVolModel<T> {
    fn default() -> Self {
        Self::ShiftedLognormal {
            displacement: T::zero(),
        }
    }
}

/// Tie-breaking rule when both a call and a put quote sit at the ATM forward ($K \approx F$).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StripperAtmTieBreak {
    /// Use the call quote at $K = F$ (matching ORE `QuantExt::createStrikes`).
    PreferCall,
    /// Average the call and put implied volatilities at $K = F$.
    BlendCallPut,
}

/// Time-axis interpolation mode for [`StrippedVolSurface`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StripperTimeInterpolation {
    /// Linear interpolation in total variance $w(T, K) = \sigma(T, K)^2 T$ along expiry $T$.
    LinearVariance,
    /// Direct linear interpolation in implied volatility $\sigma(T, K)$ along expiry $T$.
    BilinearVol,
}

/// Time-axis extrapolation mode beyond the last stripped expiry pillar.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StripperTimeExtrapolation {
    /// Hold implied volatility constant beyond the last pillar expiry.
    FlatVolatility,
    /// Hold total variance $\sigma^2 T$ constant beyond the last pillar expiry.
    FlatVariance,
}

/// Strike-axis extrapolation mode outside `[k_min, k_max]` on each smile slice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StripperStrikeExtrapolation {
    /// Constant boundary implied volatility.
    Flat,
    /// Linear extrapolation from the boundary strike interval, floored strictly positive.
    Linear,
}

/// Side selected for a stripped strike point.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StripperOptionSide {
    Call,
    Put,
    BlendedAtm,
}

/// Configuration for [`OptionSurfaceStripper`] and the resulting [`StrippedVolSurface`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OptionSurfaceStripperConfig<T: Real = f64> {
    pub vol_model: StripperVolModel<T>,
    pub prefer_out_of_the_money: bool,
    pub atm_tie_break: StripperAtmTieBreak,
    pub time_interpolation: StripperTimeInterpolation,
    pub time_extrapolation: StripperTimeExtrapolation,
    pub lower_strike_extrapolation: StripperStrikeExtrapolation,
    pub upper_strike_extrapolation: StripperStrikeExtrapolation,
    /// Relative put–call parity residual tolerance:
    /// $|(C - P) - D(F - K)| \le \text{parity\_tolerance} \cdot \max(1, D \max(|F|, |K|))$.
    pub parity_tolerance: f64,
    /// Tolerance for matching a call strike and put strike as a paired strike.
    pub strike_match_tolerance: f64,
    /// When `discount_factor` is known and multiple paired strikes exist, weight implied forwards
    /// smoothly toward near-ATM strikes using a Gaussian kernel in $(K_j - \bar{F})$.
    pub weight_near_atm_parity: bool,
    pub solver_tolerance: f64,
    pub max_solver_iterations: usize,
}

impl<T: Real> Default for OptionSurfaceStripperConfig<T> {
    fn default() -> Self {
        Self {
            vol_model: StripperVolModel::default(),
            prefer_out_of_the_money: true,
            atm_tie_break: StripperAtmTieBreak::PreferCall,
            time_interpolation: StripperTimeInterpolation::LinearVariance,
            time_extrapolation: StripperTimeExtrapolation::FlatVolatility,
            lower_strike_extrapolation: StripperStrikeExtrapolation::Flat,
            upper_strike_extrapolation: StripperStrikeExtrapolation::Flat,
            parity_tolerance: 1e-4,
            strike_match_tolerance: 1e-10,
            weight_near_atm_parity: true,
            solver_tolerance: 1e-13,
            max_solver_iterations: 64,
        }
    }
}

impl<T: Real> OptionSurfaceStripperConfig<T> {
    pub fn with_vol_model(mut self, vol_model: StripperVolModel<T>) -> Self {
        self.vol_model = vol_model;
        self
    }

    pub fn with_prefer_out_of_the_money(mut self, prefer: bool) -> Self {
        self.prefer_out_of_the_money = prefer;
        self
    }

    pub fn with_atm_tie_break(mut self, tie_break: StripperAtmTieBreak) -> Self {
        self.atm_tie_break = tie_break;
        self
    }

    pub fn with_time_interpolation(mut self, mode: StripperTimeInterpolation) -> Self {
        self.time_interpolation = mode;
        self
    }

    pub fn with_time_extrapolation(mut self, mode: StripperTimeExtrapolation) -> Self {
        self.time_extrapolation = mode;
        self
    }

    pub fn with_strike_extrapolation(
        mut self,
        lower: StripperStrikeExtrapolation,
        upper: StripperStrikeExtrapolation,
    ) -> Self {
        self.lower_strike_extrapolation = lower;
        self.upper_strike_extrapolation = upper;
        self
    }

    pub fn with_parity_tolerance(mut self, tol: f64) -> Self {
        self.parity_tolerance = tol;
        self
    }

    fn validate(&self) -> Res<()> {
        if let StripperVolModel::ShiftedLognormal { displacement } = self.vol_model
            && (!displacement.all_lanes_finite() || displacement.val() < 0.0)
        {
            return Err(OptionSurfaceStripperError::InvalidInput(
                "shifted-lognormal displacement must be finite and >= 0",
            ));
        }
        if !self.parity_tolerance.is_finite() || self.parity_tolerance < 0.0 {
            return Err(OptionSurfaceStripperError::InvalidInput(
                "parity_tolerance must be finite and >= 0",
            ));
        }
        if !self.strike_match_tolerance.is_finite() || self.strike_match_tolerance <= 0.0 {
            return Err(OptionSurfaceStripperError::InvalidInput(
                "strike_match_tolerance must be finite and > 0",
            ));
        }
        if !self.solver_tolerance.is_finite() || self.solver_tolerance <= 0.0 {
            return Err(OptionSurfaceStripperError::InvalidInput(
                "solver_tolerance must be finite and > 0",
            ));
        }
        if self.max_solver_iterations == 0 {
            return Err(OptionSurfaceStripperError::InvalidInput(
                "max_solver_iterations must be > 0",
            ));
        }
        Ok(())
    }
}

/// Quoted European call and put prices at a single expiry slice $T_i > 0$.
#[derive(Clone, Debug, PartialEq)]
pub struct OptionPriceSlice<T: Real = f64> {
    /// Time to expiry $T_i > 0$ (in years).
    pub expiry: T,
    /// Discounted European call quotes `(strike, price)`.
    pub calls: Vec<(T, T)>,
    /// Discounted European put quotes `(strike, price)`.
    pub puts: Vec<(T, T)>,
    /// Optional known discount factor $D(T_i) > 0$. When `None`, inferred from put–call parity.
    pub discount_factor: Option<T>,
    /// Optional known forward price $F(T_i)$. When `None`, inferred from put–call parity.
    pub forward: Option<T>,
}

impl<T: Real> OptionPriceSlice<T> {
    /// Create a slice with unknown forward and discount factor (joint put–call parity regression).
    pub fn from_parity_regression(expiry: T, calls: Vec<(T, T)>, puts: Vec<(T, T)>) -> Self {
        Self {
            expiry,
            calls,
            puts,
            discount_factor: None,
            forward: None,
        }
    }

    /// Create a slice with known discount factor $D(T_i)$ and parity-implied forward $F(T_i)$.
    pub fn with_discount_factor(
        expiry: T,
        discount_factor: T,
        calls: Vec<(T, T)>,
        puts: Vec<(T, T)>,
    ) -> Self {
        Self {
            expiry,
            calls,
            puts,
            discount_factor: Some(discount_factor),
            forward: None,
        }
    }

    /// Create a slice with both known discount factor $D(T_i)$ and known forward $F(T_i)$.
    pub fn with_discount_and_forward(
        expiry: T,
        discount_factor: T,
        forward: T,
        calls: Vec<(T, T)>,
        puts: Vec<(T, T)>,
    ) -> Self {
        Self {
            expiry,
            calls,
            puts,
            discount_factor: Some(discount_factor),
            forward: Some(forward),
        }
    }
}

/// Stripped single-expiry implied volatility smile.
#[derive(Clone, Debug, PartialEq)]
pub struct StrippedSmileSlice<T: Real = f64> {
    pub expiry: T,
    pub forward: T,
    pub discount_factor: T,
    pub strikes: Vec<T>,
    pub implied_vols: Vec<T>,
    pub selected_sides: Vec<StripperOptionSide>,
}

impl<T: Real> StrippedSmileSlice<T> {
    /// Evaluate implied volatility at `strike` using linear strike interpolation and configured
    /// lower/upper strike extrapolation.
    pub fn implied_vol(
        &self,
        strike: T,
        lower_extrap: StripperStrikeExtrapolation,
        upper_extrap: StripperStrikeExtrapolation,
    ) -> Res<T> {
        TapeScope::rollback_on_err(|| {
            if !strike.all_lanes_finite() {
                return Err(OptionSurfaceStripperError::InvalidInput(
                    "query strike must be finite",
                ));
            }
            if self.strikes.is_empty()
                || self.strikes.len() != self.implied_vols.len()
                || self.strikes.iter().any(|k| !k.all_lanes_finite())
                || self.strikes.windows(2).any(|p| p[0].val() >= p[1].val())
                || self
                    .implied_vols
                    .iter()
                    .any(|v| !v.all_lanes_finite() || v.val() < 0.)
            {
                return Err(OptionSurfaceStripperError::InvalidInput(
                    "stripped smile requires sorted, distinct strikes and finite non-negative volatilities",
                ));
            }
            self.interpolate(strike, lower_extrap, upper_extrap)
        })
    }

    // StrippedVolSurface owns immutable, already validated slices.
    fn interpolate(
        &self,
        strike: T,
        lower_extrap: StripperStrikeExtrapolation,
        upper_extrap: StripperStrikeExtrapolation,
    ) -> Res<T> {
        let n = self.strikes.len();
        if n == 1 {
            return fin(self.implied_vols[0]);
        }
        let k = strike.val();
        let extrapolate = |edge: usize, inner: usize, mode| {
            let v = self.implied_vols[edge];
            if mode == StripperStrikeExtrapolation::Flat {
                return fin(v);
            }
            let value = linear_segment(
                strike,
                self.strikes[edge],
                self.strikes[inner],
                v,
                self.implied_vols[inner],
            );
            // A quoted boundary volatility can itself be below the extrapolation floor.
            if k == self.strikes[edge].val() {
                fin(value)
            } else {
                fin(value.max_val(T::from_f64(MIN_EXTRAPOLATED_VOL)))
            }
        };
        if k <= self.strikes[0].val() {
            return extrapolate(0, 1, lower_extrap);
        }
        if k >= self.strikes[n - 1].val() {
            return extrapolate(n - 1, n - 2, upper_extrap);
        }
        let idx = self
            .strikes
            .partition_point(|s| s.val() <= k)
            .saturating_sub(1)
            .min(n - 2);
        fin(linear_segment(
            strike,
            self.strikes[idx],
            self.strikes[idx + 1],
            self.implied_vols[idx],
            self.implied_vols[idx + 1],
        ))
    }
}

/// Two-dimensional stripped implied volatility surface with time/strike interpolation.
#[derive(Clone, Debug, PartialEq)]
pub struct StrippedVolSurface<T: Real = f64> {
    slices: Vec<StrippedSmileSlice<T>>,
    vol_model: StripperVolModel<T>,
    time_interpolation: StripperTimeInterpolation,
    time_extrapolation: StripperTimeExtrapolation,
    lower_strike_extrapolation: StripperStrikeExtrapolation,
    upper_strike_extrapolation: StripperStrikeExtrapolation,
}

impl<T: Real> StrippedVolSurface<T> {
    pub fn slices(&self) -> &[StrippedSmileSlice<T>] {
        &self.slices
    }

    pub fn slice(&self, index: usize) -> Option<&StrippedSmileSlice<T>> {
        self.slices.get(index)
    }

    pub fn expiries(&self) -> Vec<T> {
        self.slices.iter().map(|s| s.expiry).collect()
    }

    pub fn vol_model(&self) -> StripperVolModel<T> {
        self.vol_model
    }

    /// Keep the calibrated surface and interpolation rules, discarding AD lanes.
    pub fn into_primal(self) -> StrippedVolSurface<f64> {
        let slices = self
            .slices
            .into_iter()
            .map(|s| StrippedSmileSlice {
                expiry: s.expiry.val(),
                forward: s.forward.val(),
                discount_factor: s.discount_factor.val(),
                strikes: s.strikes.into_iter().map(Real::val).collect(),
                implied_vols: s.implied_vols.into_iter().map(Real::val).collect(),
                selected_sides: s.selected_sides,
            })
            .collect();
        let vol_model = match self.vol_model {
            StripperVolModel::Normal => StripperVolModel::Normal,
            StripperVolModel::ShiftedLognormal { displacement } => {
                StripperVolModel::ShiftedLognormal {
                    displacement: displacement.val(),
                }
            }
        };
        StrippedVolSurface {
            slices,
            vol_model,
            time_interpolation: self.time_interpolation,
            time_extrapolation: self.time_extrapolation,
            lower_strike_extrapolation: self.lower_strike_extrapolation,
            upper_strike_extrapolation: self.upper_strike_extrapolation,
        }
    }

    // Outside the interpolation interval return just the boundary pillar.
    fn pillars(&self, t: T) -> Res<(&StrippedSmileSlice<T>, Option<&StrippedSmileSlice<T>>)> {
        if !t.all_lanes_finite() || t.val() < 0. || self.slices.is_empty() {
            return Err(OptionSurfaceStripperError::InvalidInput(
                "query expiry must be finite and non-negative on a nonempty surface",
            ));
        }
        let first = &self.slices[0];
        let last = &self.slices[self.slices.len() - 1];
        if t.val() <= first.expiry.val() {
            Ok((first, None))
        } else if t.val() >= last.expiry.val() {
            Ok((last, None))
        } else {
            let hi = self.slices.partition_point(|s| s.expiry.val() <= t.val());
            Ok((&self.slices[hi - 1], Some(&self.slices[hi])))
        }
    }

    /// Interpolated implied volatility $\sigma(T, K)$ across expiry and strike.
    pub fn implied_vol(&self, expiry: T, strike: T) -> Res<T> {
        TapeScope::rollback_on_err(|| {
            let (lo, hi) = self.pillars(expiry)?;
            if expiry.val() == 0. || !strike.all_lanes_finite() {
                return Err(OptionSurfaceStripperError::InvalidInput(
                    "query expiry must be finite > 0 and strike must be finite",
                ));
            }
            check_coordinate(self.vol_model, expiry.val(), strike)?;
            let at = |s: &StrippedSmileSlice<T>| {
                s.interpolate(
                    strike,
                    self.lower_strike_extrapolation,
                    self.upper_strike_extrapolation,
                )
            };
            let v0 = at(lo)?;
            let Some(hi) = hi else {
                if expiry.val() > self.slices[0].expiry.val()
                    && self.time_extrapolation == StripperTimeExtrapolation::FlatVariance
                {
                    return fin(mul_ratio(v0, lo.expiry.sqrt(), expiry.sqrt()));
                }
                return Ok(v0);
            };
            let delta = expiry - lo.expiry;
            if delta.val() == 0. && !delta.has_nonzero_derivative_lanes() {
                return Ok(v0);
            }
            let v1 = at(hi)?;
            match self.time_interpolation {
                StripperTimeInterpolation::BilinearVol => {
                    fin(linear_segment(expiry, lo.expiry, hi.expiry, v0, v1))
                }
                StripperTimeInterpolation::LinearVariance => {
                    let vol = crate::surface::variance_blend(expiry, lo.expiry, hi.expiry, v0, v1);
                    if vol.val() <= 0. {
                        return Err(OptionSurfaceStripperError::NumericalFailure(
                            "interpolated total variance is non-positive",
                        ));
                    }
                    fin(vol)
                }
            }
        })
    }

    /// Interpolated total variance $w(T, K) = \sigma(T, K)^2 T$.
    pub fn total_variance(&self, expiry: T, strike: T) -> Res<T> {
        TapeScope::rollback_on_err(|| {
            let v = self.implied_vol(expiry, strike)?;
            fin(total_variance(v, expiry))
        })
    }

    /// Interpolated forward $F(T)$ across stripped expiry pillars (linear with flat boundary
    /// extrapolation).
    pub fn forward(&self, expiry: T) -> Res<T> {
        TapeScope::rollback_on_err(|| {
            let (lo, hi) = self.pillars(expiry)?;
            let Some(hi) = hi else {
                return Ok(lo.forward);
            };
            fin(linear_segment(
                expiry, lo.expiry, hi.expiry, lo.forward, hi.forward,
            ))
        })
    }

    /// Log-linear discount interpolation from $D(0) = 1$, then flat
    /// continuously compounded zero-rate extrapolation after the last quote.
    pub fn discount_factor(&self, expiry: T) -> Res<T> {
        TapeScope::rollback_on_err(|| {
            let (lo, hi) = self.pillars(expiry)?;
            if expiry.val() == 0. && !expiry.has_nonzero_derivative_lanes() {
                return Ok(T::one());
            }
            if expiry.val() == lo.expiry.val()
                && !(expiry - lo.expiry).has_nonzero_derivative_lanes()
            {
                return Ok(lo.discount_factor);
            }
            let ln_df = if let Some(hi) = hi {
                linear_segment(
                    expiry,
                    lo.expiry,
                    hi.expiry,
                    lo.discount_factor.ln(),
                    hi.discount_factor.ln(),
                )
            } else {
                mul_ratio(lo.discount_factor.ln(), expiry, lo.expiry)
            };
            let d = fin(ln_df.exp())?;
            if d.val() <= 0. {
                return Err(OptionSurfaceStripperError::NonPositiveDiscountFactor {
                    expiry: expiry.val(),
                    discount_factor: d.val(),
                });
            }
            Ok(d)
        })
    }
}

/// Option surface stripper converting Call/Put price matrices into a [`StrippedVolSurface`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OptionSurfaceStripper<T: Real = f64> {
    config: OptionSurfaceStripperConfig<T>,
}

impl<T: Real> Default for OptionSurfaceStripper<T> {
    fn default() -> Self {
        Self {
            config: OptionSurfaceStripperConfig::default(),
        }
    }
}

impl<T: Real> OptionSurfaceStripper<T> {
    pub fn new(config: OptionSurfaceStripperConfig<T>) -> Res<Self> {
        TapeScope::rollback_on_err(|| {
            config.validate()?;
            Ok(Self { config })
        })
    }

    pub fn config(&self) -> &OptionSurfaceStripperConfig<T> {
        &self.config
    }

    /// Convenience one-shot entry point to strip a slice list with the given configuration.
    pub fn strip_slices(
        slices: &[OptionPriceSlice<T>],
        config: OptionSurfaceStripperConfig<T>,
    ) -> Res<StrippedVolSurface<T>> {
        TapeScope::rollback_on_err(|| Self::new(config)?.strip(slices))
    }

    /// Strip a full 2D implied volatility surface from strictly increasing expiry slices.
    pub fn strip(&self, slices: &[OptionPriceSlice<T>]) -> Res<StrippedVolSurface<T>> {
        TapeScope::rollback_on_err(|| {
            self.config.validate()?;
            if slices.is_empty() {
                return Err(OptionSurfaceStripperError::InvalidInput(
                    "at least one option price slice is required",
                ));
            }
            for w in slices.windows(2) {
                if !w[0].expiry.all_lanes_finite()
                    || !w[1].expiry.all_lanes_finite()
                    || w[1].expiry.val() <= w[0].expiry.val()
                {
                    return Err(OptionSurfaceStripperError::InvalidInput(
                        "slice expiries must be finite and strictly increasing",
                    ));
                }
            }
            let mut stripped = Vec::with_capacity(slices.len());
            for slice in slices {
                stripped.push(self.strip_slice_inner(slice)?);
            }
            Ok(StrippedVolSurface {
                slices: stripped,
                vol_model: self.config.vol_model,
                time_interpolation: self.config.time_interpolation,
                time_extrapolation: self.config.time_extrapolation,
                lower_strike_extrapolation: self.config.lower_strike_extrapolation,
                upper_strike_extrapolation: self.config.upper_strike_extrapolation,
            })
        })
    }

    /// Strip a single expiry slice into a [`StrippedSmileSlice`]. All inputs
    /// are screened for finite nonnegative quotes, valid coordinates and
    /// paired parity. Strict inversion bounds apply to selected options.
    pub fn strip_slice(&self, slice: &OptionPriceSlice<T>) -> Res<StrippedSmileSlice<T>> {
        TapeScope::rollback_on_err(|| {
            self.config.validate()?;
            self.strip_slice_inner(slice)
        })
    }

    fn strip_slice_inner(&self, slice: &OptionPriceSlice<T>) -> Res<StrippedSmileSlice<T>> {
        if !slice.expiry.all_lanes_finite() || slice.expiry.val() <= 0.0 {
            return Err(OptionSurfaceStripperError::InvalidInput(
                "slice expiry must be finite and > 0",
            ));
        }
        let expiry_val = slice.expiry.val();
        let calls = validate_and_sort_quotes(&slice.calls, self.config.strike_match_tolerance)?;
        let puts = validate_and_sort_quotes(&slice.puts, self.config.strike_match_tolerance)?;
        if calls.is_empty() && puts.is_empty() {
            return Err(OptionSurfaceStripperError::InvalidInput(
                "option price slice has neither call nor put quotes",
            ));
        }

        for &(k, _) in calls.iter().chain(puts.iter()) {
            check_coordinate(self.config.vol_model, expiry_val, k)?;
        }
        let paired = find_paired_strikes(&calls, &puts, self.config.strike_match_tolerance);
        let (discount_factor, forward) = self.infer_discount_and_forward(
            expiry_val,
            slice.discount_factor,
            slice.forward,
            &paired,
        )?;

        if let StripperVolModel::ShiftedLognormal { displacement } = self.config.vol_model {
            let f_sh = forward + displacement;
            if !f_sh.all_lanes_finite() || f_sh.val() <= 0.0 {
                return Err(OptionSurfaceStripperError::InvalidShiftedCoordinate {
                    expiry: expiry_val,
                    value: f_sh.val(),
                });
            }
        }

        let selected = select_strikes_ore(
            forward.val(),
            &calls,
            &puts,
            self.config.prefer_out_of_the_money,
            self.config.atm_tie_break,
            self.config.strike_match_tolerance,
        );
        if selected.is_empty() {
            return Err(OptionSurfaceStripperError::InvalidInput(
                "no strikes selected from option price slice",
            ));
        }

        let mut strikes = Vec::with_capacity(selected.len());
        let mut implied_vols = Vec::with_capacity(selected.len());
        let mut selected_sides = Vec::with_capacity(selected.len());

        for item in selected {
            let (strike, vol, side) = match item {
                SelectedQuote::Single {
                    strike,
                    price,
                    is_call,
                } => {
                    let vol = self.invert_single_option(
                        forward,
                        strike,
                        slice.expiry,
                        discount_factor,
                        price,
                        is_call,
                    )?;
                    let side = if is_call {
                        StripperOptionSide::Call
                    } else {
                        StripperOptionSide::Put
                    };
                    (strike, vol, side)
                }
                SelectedQuote::BlendAtm {
                    call: (kc, call_price),
                    put: (kp, put_price),
                } => {
                    let vol_c = self.invert_single_option(
                        forward,
                        kc,
                        slice.expiry,
                        discount_factor,
                        call_price,
                        true,
                    )?;
                    let vol_p = self.invert_single_option(
                        forward,
                        kp,
                        slice.expiry,
                        discount_factor,
                        put_price,
                        false,
                    )?;
                    (
                        midpoint(kc, kp),
                        fin(midpoint(vol_c, vol_p))?,
                        StripperOptionSide::BlendedAtm,
                    )
                }
            };
            strikes.push(strike);
            implied_vols.push(vol);
            selected_sides.push(side);
        }

        Ok(StrippedSmileSlice {
            expiry: slice.expiry,
            forward,
            discount_factor,
            strikes,
            implied_vols,
            selected_sides,
        })
    }

    fn infer_discount_and_forward(
        &self,
        expiry_val: f64,
        known_df: Option<T>,
        known_fwd: Option<T>,
        paired: &[(T, T, T)],
    ) -> Res<(T, T)> {
        let (df, fwd) = match (known_df, known_fwd) {
            (Some(d), Some(f)) => {
                if !d.all_lanes_finite() || d.val() <= 0.0 || !f.all_lanes_finite() {
                    return Err(OptionSurfaceStripperError::InvalidInput(
                        "known discount factor must be > 0 and forward must be finite",
                    ));
                }
                (d, f)
            }
            (Some(d), None) => {
                if !d.all_lanes_finite() || d.val() <= 0.0 {
                    return Err(OptionSurfaceStripperError::InvalidInput(
                        "known discount factor must be finite and > 0",
                    ));
                }
                if paired.is_empty() {
                    return Err(OptionSurfaceStripperError::InsufficientPairedStrikes {
                        expiry: expiry_val,
                        found: 0,
                        required: 1,
                    });
                }
                let implied_fwds: Vec<T> =
                    paired.iter().map(|&(k, c, p)| k + (c - p) / d).collect();
                let m = implied_fwds.len();
                let unweighted_mean = implied_fwds
                    .iter()
                    .copied()
                    .fold(T::zero(), |a, x| a + x / (m as f64));
                let fwd = if m == 1 || !self.config.weight_near_atm_parity {
                    unweighted_mean
                } else {
                    // Smooth, AD-differentiable near-ATM Gaussian weights centered at the mean forward.
                    let scale = ((paired.last().unwrap().0 - paired.first().unwrap().0) * 0.35)
                        .max_val(unweighted_mean.abs() * 1e-4)
                        .max_val(T::from_f64(1e-6));
                    // Normalize by the largest Gaussian weight. Neither
                    // far-away strikes nor a change of cash units should
                    // turn a weighted calibration into an equal-weight fit.
                    let nearest = paired
                        .iter()
                        .enumerate()
                        .min_by(|(_, a), (_, b)| {
                            let distance = |k: T| (k.val() - unweighted_mean.val()).abs();
                            distance(a.0).total_cmp(&distance(b.0))
                        })
                        .map_or(0, |(i, _)| i);
                    let k0 = paired[nearest].0;
                    let f0 = implied_fwds[nearest];
                    let u0 = (k0 - unweighted_mean) / scale;
                    let mut w_sum = T::zero();
                    let mut wf_sum = T::zero();
                    for (&(k, _, _), &fi) in paired.iter().zip(&implied_fwds) {
                        let u = (k - unweighted_mean) / scale;
                        let w = ((k0 - k) / scale * (u0 + u) * 0.5).exp();
                        w_sum += w;
                        wf_sum += w * (fi - f0);
                    }
                    f0 + wf_sum / w_sum
                };
                (d, fin(fwd)?)
            }
            (None, forward) => parity_regression(expiry_val, forward, paired)?,
        };

        // Verify put-call parity consistency across all paired strikes.
        let d_val = df.val();
        let f_val = fwd.val();
        for &(k, c, p) in paired {
            let k_val = k.val();
            let level = f_val.abs().max(k_val.abs());
            let scale = 1.0_f64.max(d_val * level);
            let residual = ((c.val() - p.val()) - d_val * (f_val - k_val)).abs();
            let tol = self.config.parity_tolerance * scale;
            let (residual, tol, violated) = if scale.is_finite() && residual.is_finite() {
                (residual, tol, residual > tol)
            } else {
                let w = Wide::from_f64;
                let residual = w(c.val()) - w(p.val()) - (w(f_val) - w(k_val)) * d_val;
                let residual = if residual.hi < 0. {
                    -residual
                } else {
                    residual
                };
                let tol = if scale.is_finite() {
                    w(tol)
                } else {
                    w(level) * d_val * self.config.parity_tolerance
                };
                (residual.to_f64(), tol.to_f64(), (residual - tol).hi > 0.)
            };
            if violated {
                return Err(OptionSurfaceStripperError::PutCallParityViolation {
                    expiry: expiry_val,
                    strike: k_val,
                    residual,
                    tolerance: tol,
                });
            }
        }
        Ok((df, fwd))
    }

    fn invert_single_option(
        &self,
        forward: T,
        strike: T,
        expiry: T,
        discount: T,
        quoted_price: T,
        is_call: bool,
    ) -> Res<T> {
        let f_val = forward.val();
        let k_val = strike.val();
        let t_val = expiry.val();
        let d_val = discount.val();
        let px_val = quoted_price.val();
        let undisc_val = px_val / d_val;
        if !undisc_val.is_finite() && !matches!(self.config.vol_model, StripperVolModel::Normal) {
            return Err(OptionSurfaceStripperError::NumericalFailure(
                "non-finite undiscounted option price",
            ));
        }
        let intrinsic_val = if is_call {
            (f_val - k_val).max(0.0)
        } else {
            (k_val - f_val).max(0.0)
        };
        let diff = forward - strike;
        let (premium, otm_is_call) =
            quoted_time_value(forward, strike, discount, quoted_price, is_call);
        let intrinsic_cash = if intrinsic_val.is_infinite() {
            // A normal gap can overflow while discounted cash still fits.
            let sign = if is_call { 1. } else { -1. };
            ((Wide::from_f64(f_val) - Wide::from_f64(k_val)) * d_val * sign).to_f64()
        } else {
            d_val * intrinsic_val
        };
        let otm_price_val = premium.val() / d_val;
        let above_intrinsic = px_val > intrinsic_cash && premium.val() > 0.;

        let (forward, strike, law) = match self.config.vol_model {
            StripperVolModel::ShiftedLognormal { displacement } => {
                let f_sh = forward + displacement;
                let k_sh = strike + displacement;
                let f_sh_val = f_sh.val();
                let k_sh_val = k_sh.val();
                if !f_sh.all_lanes_finite() || f_sh_val <= 0.0 {
                    return Err(OptionSurfaceStripperError::InvalidShiftedCoordinate {
                        expiry: t_val,
                        value: f_sh_val,
                    });
                }
                if !k_sh.all_lanes_finite() || k_sh_val <= 0.0 {
                    return Err(OptionSurfaceStripperError::InvalidShiftedCoordinate {
                        expiry: t_val,
                        value: k_sh_val,
                    });
                }
                let upper_val = if is_call { f_sh_val } else { k_sh_val };
                if !(above_intrinsic && px_val < d_val * upper_val) {
                    return Err(OptionSurfaceStripperError::ArbitrageBoundViolation {
                        expiry: t_val,
                        strike: k_val,
                        is_call,
                        undiscounted_price: undisc_val,
                        lower_bound: intrinsic_val,
                        upper_bound: upper_val,
                    });
                }

                (f_sh, k_sh, Distribution::Black { gap: diff })
            }
            StripperVolModel::Normal => {
                if !above_intrinsic {
                    return Err(OptionSurfaceStripperError::ArbitrageBoundViolation {
                        expiry: t_val,
                        strike: k_val,
                        is_call,
                        undiscounted_price: undisc_val,
                        lower_bound: intrinsic_val,
                        upper_bound: f64::INFINITY,
                    });
                }

                (forward, strike, Distribution::Normal)
            }
        };
        let quote = Otm {
            forward,
            strike,
            law,
            expiry,
            discount,
            premium,
            call: otm_is_call,
        };
        let failed = || OptionSurfaceStripperError::ImpliedVolSolverFailed {
            expiry: t_val,
            strike: k_val,
            is_call,
        };
        if let StripperVolModel::ShiftedLognormal { displacement } = self.config.vol_model
            && quote.near_black_cap(otm_price_val)
        {
            let gap = Wide::from_f64(f_val) - Wide::from_f64(k_val);
            let cap = Wide::from_f64(f_val.min(k_val)) + Wide::from_f64(displacement.val());
            return quote
                .implied_black_near_cap(quoted_price, is_call, gap, cap)
                .map_err(|_| failed());
        }
        let sigma = quote.primal(0).map_err(|_| failed())?;
        // The scaled inverse already compared unrounded premiums. A unit
        // price rounded to zero or infinity cannot improve this estimate.
        if !otm_price_val.is_normal() {
            return quote.lift(sigma).map_err(|_| failed());
        }
        let sigma = polish_quote(
            quote,
            sigma,
            otm_price_val,
            self.config.solver_tolerance,
            self.config.max_solver_iterations,
        )
        .ok_or_else(failed)?;
        quote.lift(sigma).map_err(|_| failed())
    }
}

fn check_coordinate<T: Real>(model: StripperVolModel<T>, expiry: f64, k: T) -> Res<()> {
    if let StripperVolModel::ShiftedLognormal { displacement } = model {
        let value = k.val() + displacement.val();
        if !value.is_finite() || value <= 0. {
            return Err(OptionSurfaceStripperError::InvalidShiftedCoordinate { expiry, value });
        }
    }
    Ok(())
}

// The unconstrained parity regression is centered on the sample means.
// When F is supplied, use the known point (F,0) in the same slope solve.
fn parity_regression<T: Real>(
    expiry: f64,
    forward: Option<T>,
    paired: &[(T, T, T)],
) -> Res<(T, T)> {
    if forward.is_some_and(|f| !f.all_lanes_finite()) {
        return Err(OptionSurfaceStripperError::InvalidInput(
            "known forward must be finite",
        ));
    }
    let required = if forward.is_some() { 1 } else { 2 };
    let insufficient = || OptionSurfaceStripperError::InsufficientPairedStrikes {
        expiry,
        found: paired.len(),
        required,
    };
    if paired.len() < required {
        return Err(insufficient());
    }
    // Center offsets from one quotation. A mean of adjacent absolute
    // strikes can round to an endpoint and halve the fitted discount.
    let anchor = forward.unwrap_or(paired[0].0);
    let pivot = if forward.is_some() {
        T::zero()
    } else {
        paired[0].1 - paired[0].2
    };
    let (sx, sy) = paired.iter().fold((0_f64, 0_f64), |(sx, sy), &(k, c, p)| {
        (
            sx.max((anchor.val() - k.val()).abs()),
            sy.max((c.val() - p.val() - pivot.val()).abs()),
        )
    });
    if sx == 0. {
        return Err(insufficient());
    }
    // Normalize axes separately so neither a large discount nor an
    // unrepresentable strike span can overflow the covariance.
    let sx = sx.min(f64::MAX);
    let sy = if sy == 0. { sx } else { sy.min(f64::MAX) };
    let offset = |&(k, c, p): &(T, T, T)| {
        (
            scaled_difference(anchor, k, sx),
            scaled_difference(c - p, pivot, sy),
        )
    };
    let (mx, my) = if forward.is_some() {
        (T::zero(), T::zero())
    } else {
        let n = paired.len() as f64;
        let (x, y) = paired
            .iter()
            .map(offset)
            .fold((T::zero(), T::zero()), |(a, b), (x, y)| (a + x, b + y));
        (x / n, y / n)
    };
    let (mut xy, mut xx) = (T::zero(), T::zero());
    for (x, y) in paired.iter().map(offset) {
        let x = x - mx;
        xy += x * (y - my);
        xx += x * x;
    }
    let d = mul_ratio(xy / xx, T::from_f64(sy), T::from_f64(sx));
    if !d.all_lanes_finite() || d.val() <= 0. {
        return Err(OptionSurfaceStripperError::NonPositiveDiscountFactor {
            expiry,
            discount_factor: d.val(),
        });
    }
    let f = forward.unwrap_or_else(|| {
        let offset = T::sum_products(&[
            (Wide::from_f64(1.), [pivot, T::one()]),
            (Wide::from_f64(sy), [my, T::one()]),
            (Wide::from_f64(-sx), [mx, d]),
        ]);
        anchor + offset / d
    });
    Ok((d, fin(f)?))
}

fn scaled_difference<T: Real>(a: T, b: T, scale: f64) -> T {
    if (a.val() - b.val()).is_finite() {
        (a - b) / scale
    } else {
        a / scale - b / scale
    }
}

enum SelectedQuote<T: Real> {
    Single { strike: T, price: T, is_call: bool },
    BlendAtm { call: (T, T), put: (T, T) },
}

fn midpoint<T: Real>(a: T, b: T) -> T {
    if (a.val() + b.val()).is_finite() {
        (a + b) * 0.5
    } else {
        a * 0.5 + b * 0.5
    }
}

fn fin<T: Real>(x: T) -> Res<T> {
    if x.all_lanes_finite() {
        Ok(x)
    } else {
        Err(OptionSurfaceStripperError::NumericalFailure(
            "non-finite scalar encountered",
        ))
    }
}

#[inline]
fn strikes_close(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol * (STRIKE_PAIR_REL_EPS + a.abs().max(b.abs()))
}

fn validate_and_sort_quotes<T: Real>(quotes: &[(T, T)], match_tol: f64) -> Res<Cow<'_, [(T, T)]>> {
    for &(k, p) in quotes {
        if !k.all_lanes_finite() || !p.all_lanes_finite() {
            return Err(OptionSurfaceStripperError::InvalidInput(
                "option strike and price quotes must be finite",
            ));
        }
        if p.val() < 0.0 {
            return Err(OptionSurfaceStripperError::InvalidInput(
                "option price quotes must be non-negative",
            ));
        }
    }
    let mut out = Cow::Borrowed(quotes);
    if !quotes.is_sorted_by(|a, b| a.0.val() <= b.0.val()) {
        out.to_mut()
            .sort_unstable_by(|a, b| a.0.val().total_cmp(&b.0.val()));
    }
    for w in out.windows(2) {
        if strikes_close(w[0].0.val(), w[1].0.val(), match_tol) {
            return Err(OptionSurfaceStripperError::InvalidInput(
                "duplicate strike within a single call or put slice",
            ));
        }
    }
    Ok(out)
}

fn find_paired_strikes<T: Real>(
    calls: &[(T, T)],
    puts: &[(T, T)],
    match_tol: f64,
) -> Vec<(T, T, T)> {
    let mut paired = Vec::new();
    let (mut i, mut j) = (0, 0);
    while i < calls.len() && j < puts.len() {
        let kc = calls[i].0.val();
        let kp = puts[j].0.val();
        if strikes_close(kc, kp, match_tol) {
            let k_mid = midpoint(calls[i].0, puts[j].0);
            paired.push((k_mid, calls[i].1, puts[j].1));
            i += 1;
            j += 1;
        } else if kc < kp {
            i += 1;
        } else {
            j += 1;
        }
    }
    paired
}

fn select_strikes_ore<T: Real>(
    forward: f64,
    calls: &[(T, T)],
    puts: &[(T, T)],
    prefer_otm: bool,
    tie_break: StripperAtmTieBreak,
    match_tol: f64,
) -> Vec<SelectedQuote<T>> {
    let atm_tol = match_tol * (1.0 + forward.abs());
    let (rc, rp) = if prefer_otm {
        (
            &calls[calls.partition_point(|q| q.0.val() < forward - atm_tol)..],
            &puts[..puts.partition_point(|q| q.0.val() <= forward + atm_tol)],
        )
    } else {
        (
            &calls[..calls.partition_point(|q| q.0.val() <= forward + atm_tol)],
            &puts[puts.partition_point(|q| q.0.val() < forward - atm_tol)..],
        )
    };
    // If only one wing is quoted, use its entire side. Keep all quotes if neither wing exists.
    let (calls, puts) = match (rc.is_empty(), rp.is_empty()) {
        (false, false) => (rc, rp),
        (false, true) => (calls, rp),
        (true, false) => (rc, puts),
        (true, true) => (calls, puts),
    };
    let mut out = Vec::with_capacity(calls.len() + puts.len());
    let (mut i, mut j) = (0, 0);
    while i < calls.len() || j < puts.len() {
        match (calls.get(i), puts.get(j)) {
            (Some(&(kc, vc)), Some(&(kp, vp))) => {
                if strikes_close(kc.val(), kp.val(), match_tol) {
                    match tie_break {
                        StripperAtmTieBreak::PreferCall => {
                            out.push(SelectedQuote::Single {
                                strike: kc,
                                price: vc,
                                is_call: true,
                            });
                        }
                        StripperAtmTieBreak::BlendCallPut => {
                            out.push(SelectedQuote::BlendAtm {
                                call: (kc, vc),
                                put: (kp, vp),
                            });
                        }
                    }
                    i += 1;
                    j += 1;
                } else if kc.val() < kp.val() {
                    out.push(SelectedQuote::Single {
                        strike: kc,
                        price: vc,
                        is_call: true,
                    });
                    i += 1;
                } else {
                    out.push(SelectedQuote::Single {
                        strike: kp,
                        price: vp,
                        is_call: false,
                    });
                    j += 1;
                }
            }
            (Some(&(kc, vc)), None) => {
                out.push(SelectedQuote::Single {
                    strike: kc,
                    price: vc,
                    is_call: true,
                });
                i += 1;
            }
            (None, Some(&(kp, vp))) => {
                out.push(SelectedQuote::Single {
                    strike: kp,
                    price: vp,
                    is_call: false,
                });
                j += 1;
            }
            (None, None) => break,
        }
    }
    out
}

fn polish_quote<T: Real>(
    quote: Otm<T>,
    mut sigma: f64,
    target: f64,
    tol: f64,
    max_iter: usize,
) -> Option<f64> {
    let (f, k, t) = (quote.forward.val(), quote.strike.val(), quote.expiry.val());
    let sq = t.sqrt();
    let (initial_hi, scale) = match quote.law {
        Distribution::Black { .. } => (1. / sq.max(1e-2), f.max(k)),
        Distribution::Normal => (
            (target + (f - k).abs()) * 2. / sq.max(1e-4),
            f.abs() + k.abs() + 1.,
        ),
    };
    let price_tol = (tol * target).max(1e-14 * scale).max(1e-15);
    let price_fn = |vol| quote.price(vol);
    let mut g = price_fn(sigma) - target;
    if g.abs() <= price_tol {
        return Some(sigma);
    }

    let mut lo = 0.0_f64;
    let mut hi = sigma;
    if g < 0.0 {
        hi = (sigma * 2.0).max(initial_hi);
        for expansion in 0..=48 {
            if !hi.is_finite() {
                return None;
            }
            if price_fn(hi) >= target {
                break;
            }
            if expansion == 48 {
                return None;
            }
            hi *= 2.0;
        }
    }

    let relaxed_tol = (price_tol * 1e3).max(1e-11 * target.abs());
    for _ in 0..max_iter {
        if g < 0.0 {
            lo = lo.max(sigma);
        } else {
            hi = hi.min(sigma);
        }

        let (vega, curvature) = quote.vega_and_volga_ratio(sigma);

        let candidate = if vega > 1e-30 && vega.is_finite() {
            let newton = g / vega;
            let h_denom = 1.0 - 0.5 * newton * curvature;
            let step = if h_denom.abs() > 0.25 && h_denom.is_finite() {
                newton / h_denom
            } else {
                newton
            };
            sigma - step
        } else {
            0.5 * (lo + hi)
        };

        let next = if candidate > lo && candidate < hi && candidate.is_finite() {
            candidate
        } else {
            0.5 * (lo + hi)
        };
        let delta = (next - sigma).abs();
        sigma = next;
        g = price_fn(sigma) - target;
        let stalled = delta <= 1e-14 * sigma.max(1.0) || (hi - lo) <= 1e-14 * sigma.max(1.0);
        if g.abs() <= price_tol || (stalled && g.abs() <= relaxed_tol) {
            return Some(sigma);
        }
    }

    (sigma.is_finite() && sigma > 0.0 && g.abs() <= relaxed_tol).then_some(sigma)
}
