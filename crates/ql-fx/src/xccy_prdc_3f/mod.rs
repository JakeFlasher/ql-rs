//! 3-Factor Cross-Currency Hybrid (`Dom LGM1F + For LGM1F + Skew/Local-Vol FX`)
//! Callable / FX-KO / TARN PRDC Note and Cross-Currency Bermudan Swaption Engine.
//!
//! Provides:
//! - [`XccyHybrid3fModel`] with multi-curve domestic/foreign CSA anchoring and [`FxSkewSpec`]
//!   (`FlatLognormal`, `DisplacedCev`, `LocalVolGrid`),
//! - [`calibrate_3f_xccy_fx_vols`] exact sequential 3F Gaussian FX step-volatility calibrator
//!   with lower-triangular IFT `<T: Real>` sensitivity lifting and calendar-arbitrage rejection,
//! - 3D `(x_d, x_f, y_S)` Hundsdorfer-Verwer ADI PDE solver ([`try_price_callable_tarn_prdc_adi_3d`],
//!   [`try_price_xccy_bermudan_swaption_adi_3d`]),
//! - 2-pass out-of-sample LSMC companion ([`try_price_callable_tarn_prdc_lsmc`],
//!   [`try_price_xccy_bermudan_swaption_lsmc`]) with `PhiloxRng` and frozen-policy Danskin `<T: Real>` AD.

pub mod adi_3d;
pub mod lsmc;
pub mod model;

pub use adi_3d::{
    Adi3dConfig, Adi3dReport, HV_THETA_2D_L_STABLE, HV_THETA_3D_DEFAULT,
    try_price_callable_tarn_prdc_adi_3d, try_price_xccy_bermudan_swaption_adi_3d,
};
pub use lsmc::{
    LsmcConfig, LsmcReport, try_price_callable_tarn_prdc_lsmc,
    try_price_xccy_bermudan_swaption_lsmc,
};
pub use model::{
    FxSkewSpec, FxVolCalibrationInput, FxVolCalibrationReport, PiecewiseVolSchedule,
    XccyHybrid3fModel, XccyMarketCurves, XccyPrdc3fError, calibrate_3f_xccy_fx_vols,
    validate_corr_3x3,
};

use crate::TargetRedemptionStyle;
use ql_ad::Real;

// =============================================================================
// Institutional Product A: Issuer-Callable, FX-KO & TARN-Capped PRDC Notes
// =============================================================================

/// Funding leg convention for a PRDC note or PRDC swap.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PrdcFundingLeg<T: Real = f64> {
    /// Outright PRDC bond value (PRDC coupons plus optional par principal redemption at maturity
    /// or early call / KO / TARN termination).
    OutrightNote { include_principal: bool },
    /// PRDC swap value: investor receives PRDC coupons and pays domestic floating plus `spread`,
    /// terminating upon issuer call, FX knock-out, or TARN redemption.
    DomesticFloating { spread: T },
}

/// Observation timing for discrete FX knock-out barriers on PRDC coupon dates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrdcKnockoutTiming {
    /// Knock-out checked before paying period coupon (matches `try_price_prdc_note_hybrid`):
    /// if $S_{T_k} \ge B_{\mathrm{KO},k}$, coupon $k$ is forfeited and par redeems immediately.
    PreCoupon,
    /// Coupon $k$ is paid first, then par redeems immediately if $S_{T_k} \ge B_{\mathrm{KO},k}$.
    PostCoupon,
}

/// Target-redemption (TARN) cumulative coupon cap specification for PRDC notes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PrdcTarnSpec<T: Real = f64> {
    /// Cumulative coupon target cap $C_{\mathrm{target}} > 0$ (as a fraction of notional).
    pub target_cap: T,
    /// Coupon fraction already accumulated prior to valuation ($0 \le A_0$).
    pub initial_accumulated: T,
    /// Final-coupon convention when cumulative coupons reach or exceed $C_{\mathrm{target}}$:
    /// `TargetRedemptionStyle::ExactCap` (clipped final coupon), `FullCoupon`, or `ZeroKnockout`.
    pub redemption_style: TargetRedemptionStyle,
}

/// Single coupon / observation period of a PRDC note.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PrdcCouponPeriod<T: Real = f64> {
    /// Period accrual start time $t_k^{\mathrm{start}} \ge 0$.
    pub start_time: f64,
    /// Fixing and payment time $T_k > t_k^{\mathrm{start}}$.
    pub payment_time: f64,
    /// Accrual day-count fraction $\tau_k > 0$.
    pub accrual_factor: f64,
    /// Foreign coupon gearing $g_{f,k} \ge 0$ multiplying $S_{T_k} / S_0$.
    pub foreign_gearing: T,
    /// Domestic coupon deduction $g_{d,k}$.
    pub domestic_gearing: T,
    /// Annualized coupon floor $c_{\min,k}$.
    pub coupon_floor: T,
    /// Annualized coupon cap $c_{\max,k} \ge c_{\min,k}$.
    pub coupon_cap: T,
    /// Optional issuer Bermudan call price $K_{\mathrm{call},k}$ (fraction of notional, e.g. `1.0` for par),
    /// exercisable by the issuer immediately after coupon $k$ is paid.
    pub call_price: Option<T>,
    /// Optional discrete FX knock-out barrier $B_{\mathrm{KO},k} > 0$ ($S_{T_k} \ge B_{\mathrm{KO},k}$ redeems par).
    pub fx_knockout_barrier: Option<T>,
}

/// Full specification of an Issuer-Callable, FX-KO & TARN-Capped PRDC note / swap.
///
/// Coupon rate on period $k$:
/// $$c_k(S_{T_k}) = \tau_k \max\!\big(c_{\min,k},\;\min(c_{\max,k},\;g_{f,k} S_{T_k} / S_{\mathrm{ref}} - g_{d,k})\big),$$
/// where $S_{\mathrm{ref}}$ is `reference_fx.unwrap_or(model.spot_fx)`.
#[derive(Clone, Debug, PartialEq)]
pub struct CallableTarnPrdcSpec<T: Real = f64> {
    /// Domestic notional $N > 0$.
    pub notional: T,
    /// Optional fixed contractual reference FX $S_{\mathrm{ref}} > 0$ for seasoned trades.
    /// When `None` (default at inception), uses the model's `spot_fx`.
    pub reference_fx: Option<T>,
    /// Strictly increasing coupon/observation schedule.
    pub periods: Vec<PrdcCouponPeriod<T>>,
    /// Outright bond vs domestic-floating funding swap convention.
    pub funding_leg: PrdcFundingLeg<T>,
    /// Pre-coupon vs post-coupon FX knock-out timing.
    pub knockout_timing: PrdcKnockoutTiming,
    /// Optional TARN cumulative coupon cap.
    pub tarn: Option<PrdcTarnSpec<T>>,
}

impl<T: Real> CallableTarnPrdcSpec<T> {
    /// Convenience constructor for a uniform PRDC schedule on `coupon_times`.
    #[allow(clippy::too_many_arguments)]
    pub fn uniform(
        notional: T,
        coupon_times: &[f64],
        foreign_gearing: T,
        domestic_gearing: T,
        coupon_floor: T,
        coupon_cap: T,
        first_call_index: Option<usize>,
        call_price: T,
        fx_knockout_barrier: Option<T>,
        funding_leg: PrdcFundingLeg<T>,
        tarn: Option<PrdcTarnSpec<T>>,
    ) -> Self {
        let mut periods = Vec::with_capacity(coupon_times.len());
        let mut prev_t = 0.0;
        let last = coupon_times.len().saturating_sub(1);
        for (idx, &tk) in coupon_times.iter().enumerate() {
            let tau = tk - prev_t;
            let call = first_call_index
                .filter(|&fc| idx >= fc && idx < last)
                .map(|_| call_price);
            periods.push(PrdcCouponPeriod {
                start_time: prev_t,
                payment_time: tk,
                accrual_factor: tau,
                foreign_gearing,
                domestic_gearing,
                coupon_floor,
                coupon_cap,
                call_price: call,
                fx_knockout_barrier,
            });
            prev_t = tk;
        }
        Self {
            notional,
            reference_fx: None,
            periods,
            funding_leg,
            knockout_timing: PrdcKnockoutTiming::PreCoupon,
            tarn,
        }
    }

    pub(crate) fn effective_reference_fx(&self, model_spot_fx: T) -> T {
        self.reference_fx.unwrap_or(model_spot_fx)
    }

    pub(crate) fn validate(&self) -> Result<(), XccyPrdc3fError> {
        if !self.notional.all_lanes_finite() || self.notional.val() <= 0.0 {
            return Err(XccyPrdc3fError::InvalidInput(
                "PRDC notional must be finite and strictly positive",
            ));
        }
        if let Some(s_ref) = self.reference_fx
            && (!s_ref.all_lanes_finite() || s_ref.val() <= 0.0)
        {
            return Err(XccyPrdc3fError::InvalidInput(
                "PRDC reference_fx must be finite and strictly positive",
            ));
        }
        if self.periods.is_empty() {
            return Err(XccyPrdc3fError::InvalidInput(
                "PRDC schedule must contain at least one coupon period",
            ));
        }
        if let PrdcFundingLeg::DomesticFloating { spread } = self.funding_leg
            && !spread.all_lanes_finite()
        {
            return Err(XccyPrdc3fError::InvalidInput(
                "PRDC funding spread must have finite AD lanes",
            ));
        }
        if let Some(tarn) = self.tarn
            && (!tarn.target_cap.all_lanes_finite()
                || !tarn.initial_accumulated.all_lanes_finite()
                || tarn.target_cap.val() <= 0.0
                || tarn.initial_accumulated.val() < 0.0)
        {
            return Err(XccyPrdc3fError::InvalidInput(
                "PRDC TARN requires target_cap > 0 and initial_accumulated >= 0",
            ));
        }
        let is_dom_float = matches!(self.funding_leg, PrdcFundingLeg::DomesticFloating { .. });
        let mut prev_pay = 0.0;
        for (idx, p) in self.periods.iter().enumerate() {
            if !p.start_time.is_finite()
                || !p.payment_time.is_finite()
                || !p.accrual_factor.is_finite()
                || p.start_time < 0.0
                || p.payment_time <= p.start_time
                || p.payment_time <= prev_pay
                || p.accrual_factor <= 0.0
            {
                return Err(XccyPrdc3fError::InvalidInput(
                    "PRDC period times must be finite, positive, and strictly increasing with positive accrual",
                ));
            }
            if is_dom_float && idx > 0 && (p.start_time - prev_pay).abs() > 1e-12 {
                return Err(XccyPrdc3fError::InvalidInput(
                    "DomesticFloating PRDC swap periods must be contiguous (start_time == prev payment_time)",
                ));
            }
            if ![
                p.foreign_gearing,
                p.domestic_gearing,
                p.coupon_floor,
                p.coupon_cap,
            ]
            .iter()
            .all(|x| x.all_lanes_finite())
                || p.foreign_gearing.val() < 0.0
                || p.coupon_cap.val() < p.coupon_floor.val()
            {
                return Err(XccyPrdc3fError::InvalidInput(
                    "PRDC period gearings/caps/floors must be finite with foreign_gearing >= 0 and cap >= floor",
                ));
            }
            if self.tarn.is_some() && p.coupon_floor.val() < 0.0 {
                return Err(XccyPrdc3fError::InvalidInput(
                    "TARN PRDC requires non-negative coupon_floor so accumulated coupons are monotone",
                ));
            }
            if let Some(kp) = p.call_price
                && (!kp.all_lanes_finite() || kp.val() < 0.0)
            {
                return Err(XccyPrdc3fError::InvalidInput(
                    "PRDC call_price must be finite and non-negative",
                ));
            }
            if let Some(ko) = p.fx_knockout_barrier
                && (!ko.all_lanes_finite() || ko.val() <= 0.0)
            {
                return Err(XccyPrdc3fError::InvalidInput(
                    "PRDC fx_knockout_barrier must be finite and strictly positive",
                ));
            }
            prev_pay = p.payment_time;
        }
        Ok(())
    }

    /// Par principal redemption fraction at maturity / KO / TARN termination (as multiple of notional).
    #[inline]
    pub(crate) fn principal_redemption_fraction(&self) -> f64 {
        match self.funding_leg {
            PrdcFundingLeg::OutrightNote { include_principal } => {
                if include_principal {
                    1.0
                } else {
                    0.0
                }
            }
            PrdcFundingLeg::DomesticFloating { .. } => 1.0,
        }
    }

    /// Domestic funding spread deducted per year from each coupon period (0 for outright note).
    #[inline]
    pub(crate) fn funding_spread(&self) -> T {
        match self.funding_leg {
            PrdcFundingLeg::OutrightNote { .. } => T::zero(),
            PrdcFundingLeg::DomesticFloating { spread } => spread,
        }
    }

    /// Initial par offset discounted to $t = 0$ for a funding swap (supports forward-starting schedules).
    #[inline]
    pub(crate) fn funding_initial_offset_with_curves(
        &self,
        curves: &XccyMarketCurves<'_, T>,
    ) -> Result<T, XccyPrdc3fError> {
        match self.funding_leg {
            PrdcFundingLeg::OutrightNote { .. } => Ok(T::zero()),
            PrdcFundingLeg::DomesticFloating { .. } => {
                let t0 = self.periods[0].start_time;
                Ok(self.notional * curves.domestic_df(t0)?)
            }
        }
    }

    /// Returns `Ok(Some(npv))` when TARN accumulation has already reached `target_cap` at $t = 0$.
    pub(crate) fn immediate_tarn_ko_npv(
        &self,
        funding_offset: T,
    ) -> Result<Option<T>, XccyPrdc3fError> {
        if let Some(tarn) = self.tarn
            && tarn.initial_accumulated.val() >= tarn.target_cap.val()
        {
            let par_now = match self.funding_leg {
                PrdcFundingLeg::DomesticFloating { .. } => funding_offset,
                PrdcFundingLeg::OutrightNote { .. } => {
                    self.notional * self.principal_redemption_fraction()
                }
            };
            let npv = par_now - funding_offset;
            if !npv.all_lanes_finite() {
                return Err(XccyPrdc3fError::NonFiniteOutput);
            }
            return Ok(Some(npv));
        }
        Ok(None)
    }
}

impl<U: Real> PrdcCouponPeriod<U> {
    fn coupon<T: Real>(&self, spot: T, reference: T, lift: impl Fn(U) -> T) -> T {
        let raw = lift(self.foreign_gearing) * (spot / reference) - lift(self.domestic_gearing);
        raw.max_val(lift(self.coupon_floor))
            .min_val(lift(self.coupon_cap))
            * self.accrual_factor
    }
}

fn final_coupon<T: Real>(style: TargetRedemptionStyle, coupon: T, room: T) -> T {
    match style {
        TargetRedemptionStyle::ExactCap => room,
        TargetRedemptionStyle::FullCoupon => coupon,
        TargetRedemptionStyle::ZeroKnockout => T::zero(),
    }
}

/// Accumulated coupon fraction along one realized path. Both regression
/// training and policy evaluation must redeem on the same fixing.
#[derive(Clone, Copy)]
struct PrdcPath<T> {
    accumulated: T,
    rounding: f64,
}

impl<T: Real> PrdcPath<T> {
    fn new<U: Real>(spec: &CallableTarnPrdcSpec<U>, lift: impl Fn(U) -> T) -> Self {
        Self {
            accumulated: spec.tarn.map_or(T::zero(), |t| lift(t.initial_accumulated)),
            rounding: 0.,
        }
    }

    fn state<U: Real>(&self, spec: &CallableTarnPrdcSpec<U>) -> f64 {
        spec.tarn.map_or(0., |t| {
            ((self.accumulated.val() + self.rounding) / t.target_cap.val()).clamp(0., 1.)
        })
    }

    /// Paid coupon fraction and whether the note redeems, before any issuer call.
    fn observe<U: Real>(
        &mut self,
        spec: &CallableTarnPrdcSpec<U>,
        k: usize,
        spot: T,
        reference: T,
        lift: impl Fn(U) -> T + Copy,
    ) -> (T, bool) {
        let p = &spec.periods[k];
        let ko = p.fx_knockout_barrier.is_some_and(|h| spot.val() >= h.val());
        if ko && spec.knockout_timing == PrdcKnockoutTiming::PreCoupon {
            return (T::zero(), true);
        }
        let coupon = p.coupon(spot, reference, lift);
        if let Some(tarn) = spec.tarn {
            let prior = self.accumulated;
            let correction = self.rounding;
            let total = crate::tarf::accrue_gain(&mut self.accumulated, &mut self.rounding, coupon);
            if total >= tarn.target_cap.val() {
                let room = (lift(tarn.target_cap) - (prior + correction)).max_val(T::zero());
                return (final_coupon(tarn.redemption_style, coupon, room), true);
            }
        }
        (coupon, ko || k + 1 == spec.periods.len())
    }
}

// =============================================================================
// Institutional Product B: Cross-Currency Bermudan Swaptions
// =============================================================================

/// Coupon leg specification for a cross-currency swap leg.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum XccySwapLeg<T: Real = f64> {
    /// Fixed annual coupon rate $c$.
    Fixed { rate: T },
    /// Floating rate (domestic OIS or foreign projection curve) plus annual `spread`.
    Floating { spread: T },
}

/// Notional structure of the underlying cross-currency swap.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum XccyNotionalSpec<T: Real = f64> {
    /// Constant domestic notional $N_d$ and constant foreign notional $N_f$.
    Constant {
        domestic_notional: T,
        foreign_notional: T,
    },
    /// Mark-to-market FX-resetting foreign notional: domestic notional $N_d$ is constant
    /// and foreign notional resets at each period start $t_j$ to $N_f(t_j) = N_d / S_{t_j}$.
    MtmForeignReset { domestic_notional: T },
    /// Mark-to-market FX-resetting domestic notional: foreign notional $N_f$ is constant
    /// and domestic notional resets at each period start $t_j$ to $N_d(t_j) = N_f S_{t_j}$.
    MtmDomesticReset { foreign_notional: T },
}

/// Swaption exercise direction (right to enter the underlying cross-currency swap).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum XccySwaptionDirection {
    /// Right to enter receiving the domestic leg and paying the foreign leg.
    ReceiveDomesticPayForeign,
    /// Right to enter paying the domestic leg and receiving the foreign leg.
    PayDomesticReceiveForeign,
}

impl XccySwaptionDirection {
    #[inline]
    pub(crate) fn sign(self) -> f64 {
        match self {
            Self::ReceiveDomesticPayForeign => 1.0,
            Self::PayDomesticReceiveForeign => -1.0,
        }
    }
}

/// Single accrual period of the underlying cross-currency swap.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct XccySwapPeriod {
    pub start_time: f64,
    pub end_time: f64,
    pub accrual_factor: f64,
}

/// Full specification of a Constant-Notional or MtM FX-Resetting Cross-Currency Bermudan Swaption.
#[derive(Clone, Debug, PartialEq)]
pub struct XccyBermudanSwaptionSpec<T: Real = f64> {
    /// Constant or MtM FX-resetting notional structure.
    pub notional: XccyNotionalSpec<T>,
    /// Domestic coupon leg (Fixed or Floating + spread).
    pub domestic_leg: XccySwapLeg<T>,
    /// Foreign coupon leg (Fixed or Floating + spread, projected off `foreign_projection`).
    pub foreign_leg: XccySwapLeg<T>,
    /// Receive-domestic/pay-foreign vs pay-domestic/receive-foreign option direction.
    pub direction: XccySwaptionDirection,
    /// Contiguous swap accrual periods $[t_0, t_1], [t_1, t_2], \dots, [t_{M-1}, t_M]$.
    pub periods: Vec<XccySwapPeriod>,
    /// Strictly increasing indices `k` into `periods` on which the swaption may be exercised
    /// at `periods[k].start_time`, entering the swap covering `periods[k..]`.
    pub exercise_period_indices: Vec<usize>,
    /// Whether initial notional is exchanged on the exercise date $t_k$.
    pub exchange_initial_notional: bool,
    /// Whether interim MtM notional reset exchanges occur at period boundaries (for MtM specs).
    pub exchange_interim_notional: bool,
    /// Whether final notional is exchanged at swap maturity $T_M$.
    pub exchange_final_notional: bool,
}

impl<T: Real> XccyBermudanSwaptionSpec<T> {
    /// Convenience constructor for a uniform-period cross-currency Bermudan swaption.
    #[allow(clippy::too_many_arguments)]
    pub fn uniform(
        notional: XccyNotionalSpec<T>,
        domestic_leg: XccySwapLeg<T>,
        foreign_leg: XccySwapLeg<T>,
        direction: XccySwaptionDirection,
        first_start: f64,
        period_length: f64,
        num_periods: usize,
        exercise_period_indices: Vec<usize>,
        exchange_initial_notional: bool,
        exchange_interim_notional: bool,
        exchange_final_notional: bool,
    ) -> Self {
        let periods = (0..num_periods)
            .map(|j| {
                let s = first_start + j as f64 * period_length;
                let e = first_start + (j + 1) as f64 * period_length;
                XccySwapPeriod {
                    start_time: s,
                    end_time: e,
                    accrual_factor: period_length,
                }
            })
            .collect();
        Self {
            notional,
            domestic_leg,
            foreign_leg,
            direction,
            periods,
            exercise_period_indices,
            exchange_initial_notional,
            exchange_interim_notional,
            exchange_final_notional,
        }
    }

    pub(crate) fn validate(&self) -> Result<(), XccyPrdc3fError> {
        match self.notional {
            XccyNotionalSpec::Constant {
                domestic_notional,
                foreign_notional,
            } => {
                if !domestic_notional.all_lanes_finite()
                    || !foreign_notional.all_lanes_finite()
                    || domestic_notional.val() < 0.0
                    || foreign_notional.val() < 0.0
                    || (domestic_notional.val() <= 0.0 && foreign_notional.val() <= 0.0)
                {
                    return Err(XccyPrdc3fError::InvalidInput(
                        "constant XCCY notionals must be finite, non-negative, and not both zero",
                    ));
                }
            }
            XccyNotionalSpec::MtmForeignReset { domestic_notional } => {
                if !domestic_notional.all_lanes_finite() || domestic_notional.val() <= 0.0 {
                    return Err(XccyPrdc3fError::InvalidInput(
                        "MtM foreign-reset domestic notional must be finite and strictly positive",
                    ));
                }
            }
            XccyNotionalSpec::MtmDomesticReset { foreign_notional } => {
                if !foreign_notional.all_lanes_finite() || foreign_notional.val() <= 0.0 {
                    return Err(XccyPrdc3fError::InvalidInput(
                        "MtM domestic-reset foreign notional must be finite and strictly positive",
                    ));
                }
            }
        }
        for leg in [self.domestic_leg, self.foreign_leg] {
            match leg {
                XccySwapLeg::Fixed { rate } => {
                    if !rate.all_lanes_finite() {
                        return Err(XccyPrdc3fError::InvalidInput(
                            "XCCY fixed leg rate must have finite AD lanes",
                        ));
                    }
                }
                XccySwapLeg::Floating { spread } => {
                    if !spread.all_lanes_finite() {
                        return Err(XccyPrdc3fError::InvalidInput(
                            "XCCY floating leg spread must have finite AD lanes",
                        ));
                    }
                }
            }
        }
        if self.periods.is_empty() {
            return Err(XccyPrdc3fError::InvalidInput(
                "XCCY Bermudan swaption must have at least one swap period",
            ));
        }
        for (j, p) in self.periods.iter().enumerate() {
            if !p.start_time.is_finite()
                || !p.end_time.is_finite()
                || !p.accrual_factor.is_finite()
                || p.start_time < 0.0
                || p.end_time <= p.start_time
                || p.accrual_factor <= 0.0
            {
                return Err(XccyPrdc3fError::InvalidInput(
                    "XCCY swap periods must have finite non-negative start < end and positive accrual",
                ));
            }
            if j > 0 && (p.start_time - self.periods[j - 1].end_time).abs() > 1e-12 {
                return Err(XccyPrdc3fError::InvalidInput(
                    "XCCY swap periods must be contiguous",
                ));
            }
        }
        if self.exercise_period_indices.is_empty() {
            return Err(XccyPrdc3fError::InvalidInput(
                "XCCY Bermudan swaption must have at least one exercise date",
            ));
        }
        if self
            .exercise_period_indices
            .iter()
            .any(|&idx| idx >= self.periods.len())
            || self
                .exercise_period_indices
                .windows(2)
                .any(|w| w[1] <= w[0])
        {
            return Err(XccyPrdc3fError::InvalidInput(
                "exercise_period_indices must be strictly increasing valid indices into periods",
            ));
        }
        Ok(())
    }

    pub(crate) fn last_period_start_time(&self) -> f64 {
        self.periods.last().unwrap().start_time
    }
}

// =============================================================================
// Shared Exact Multi-Curve Swap Valuation Primitives (Used by Both ADI & LSMC)
// =============================================================================

/// Precomputed deterministic curve values and OU integrals on swap boundary times $t_0, \dots, t_M$.
pub(crate) struct PrecomputedSwapCurve<T: Real> {
    pub times: Vec<f64>,
    pub pd0: Vec<T>,
    pub pf_csa0: Vec<T>,
    pub phi_d: Vec<T>,
    pub var_d: Vec<T>,
    pub phi_f: Vec<T>,
    pub var_f: Vec<T>,
    /// Multi-curve basis ratio $\beta_j = \frac{P_f^{\mathrm{proj}}(0, t_{j+1})/P_f^{\mathrm{proj}}(0, t_j)}{P_f^{\mathrm{CSA}}(0, t_{j+1})/P_f^{\mathrm{CSA}}(0, t_j)}$ for each period $j$.
    pub for_basis_ratio: Vec<T>,
}

impl<T: Real> PrecomputedSwapCurve<T> {
    pub(crate) fn build(
        spec: &XccyBermudanSwaptionSpec<T>,
        model: &XccyHybrid3fModel<T>,
        curves: &XccyMarketCurves<'_, T>,
    ) -> Result<Self, XccyPrdc3fError> {
        let m = spec.periods.len();
        let mut times = Vec::with_capacity(m + 1);
        times.push(spec.periods[0].start_time);
        for p in &spec.periods {
            times.push(p.end_time);
        }
        let mut pd0 = Vec::with_capacity(m + 1);
        let mut pf_csa0 = Vec::with_capacity(m + 1);
        let mut pf_proj0 = Vec::with_capacity(m + 1);
        let mut phi_d = Vec::with_capacity(m + 1);
        let mut var_d = Vec::with_capacity(m + 1);
        let mut phi_f = Vec::with_capacity(m + 1);
        let mut var_f = Vec::with_capacity(m + 1);
        for &t in &times {
            pd0.push(curves.domestic_df(t)?);
            pf_csa0.push(curves.foreign_csa_df(t)?);
            pf_proj0.push(curves.foreign_proj_df(t)?);
            phi_d.push(XccyHybrid3fModel::convexity_drift(
                model.a_dom,
                &model.sigma_dom,
                t,
            ));
            var_d.push(XccyHybrid3fModel::state_variance(
                model.a_dom,
                &model.sigma_dom,
                t,
            ));
            phi_f.push(XccyHybrid3fModel::convexity_drift(
                model.a_for,
                &model.sigma_for,
                t,
            ));
            var_f.push(XccyHybrid3fModel::state_variance(
                model.a_for,
                &model.sigma_for,
                t,
            ));
        }
        let mut for_basis_ratio = Vec::with_capacity(m);
        for j in 0..m {
            let proj_fwd_df = pf_proj0[j + 1] / pf_proj0[j];
            let csa_fwd_df = pf_csa0[j + 1] / pf_csa0[j];
            for_basis_ratio.push(proj_fwd_df / csa_fwd_df);
        }
        Ok(Self {
            times,
            pd0,
            pf_csa0,
            phi_d,
            var_d,
            phi_f,
            var_f,
            for_basis_ratio,
        })
    }

    #[inline]
    pub(crate) fn pd(
        &self,
        model: &XccyHybrid3fModel<T>,
        idx_t: usize,
        idx_cap: usize,
        xd: T,
    ) -> T {
        if idx_t == idx_cap {
            return T::one();
        }
        model.domestic_bond_precomp(
            self.pd0[idx_t],
            self.pd0[idx_cap],
            self.times[idx_t],
            self.times[idx_cap],
            self.phi_d[idx_t],
            self.var_d[idx_t],
            xd,
        )
    }

    #[inline]
    pub(crate) fn pf_csa(
        &self,
        model: &XccyHybrid3fModel<T>,
        idx_t: usize,
        idx_cap: usize,
        xf: T,
    ) -> T {
        if idx_t == idx_cap {
            return T::one();
        }
        model.foreign_csa_bond_precomp(
            self.pf_csa0[idx_t],
            self.pf_csa0[idx_cap],
            self.times[idx_t],
            self.times[idx_cap],
            self.phi_f[idx_t],
            self.var_f[idx_t],
            xf,
        )
    }
}

/// Exact closed-form PV at $t_k$ of a constant-notional domestic leg (coupons + optional initial/final notional).
pub(crate) fn constant_domestic_leg_pv_at<T: Real>(
    spec: &XccyBermudanSwaptionSpec<T>,
    model: &XccyHybrid3fModel<T>,
    pre: &PrecomputedSwapCurve<T>,
    k: usize,
    notional_d: T,
    xd: T,
) -> T {
    let m = spec.periods.len();
    let p_end = pre.pd(model, k, m, xd);
    let mut pv = match spec.domestic_leg {
        XccySwapLeg::Fixed { rate } => {
            let mut sum = T::zero();
            for (j, p) in spec.periods.iter().enumerate().skip(k) {
                sum += pre.pd(model, k, j + 1, xd) * p.accrual_factor;
            }
            notional_d * rate * sum
        }
        XccySwapLeg::Floating { spread } => {
            let mut sum = T::one() - p_end;
            if spread.val() != 0.0 || spread.has_nonzero_derivative_lanes() {
                let mut ann = T::zero();
                for (j, p) in spec.periods.iter().enumerate().skip(k) {
                    ann += pre.pd(model, k, j + 1, xd) * p.accrual_factor;
                }
                sum += spread * ann;
            }
            notional_d * sum
        }
    };
    if spec.exchange_final_notional {
        pv += notional_d * p_end;
    }
    if spec.exchange_initial_notional {
        pv -= notional_d;
    }
    pv
}

/// Exact closed-form domestic-currency PV at $t_k$ of a constant-notional foreign leg
/// (coupons projected off `foreign_projection` + optional initial/final notional, converted by $S_{t_k}$).
pub(crate) fn constant_foreign_leg_pv_at<T: Real>(
    spec: &XccyBermudanSwaptionSpec<T>,
    model: &XccyHybrid3fModel<T>,
    pre: &PrecomputedSwapCurve<T>,
    k: usize,
    notional_f: T,
    xf: T,
    spot: T,
) -> T {
    let m = spec.periods.len();
    let p_end = pre.pf_csa(model, k, m, xf);
    let mut pv_for = match spec.foreign_leg {
        XccySwapLeg::Fixed { rate } => {
            let mut sum = T::zero();
            for (j, p) in spec.periods.iter().enumerate().skip(k) {
                sum += pre.pf_csa(model, k, j + 1, xf) * p.accrual_factor;
            }
            notional_f * rate * sum
        }
        XccySwapLeg::Floating { spread } => {
            let mut sum = T::zero();
            for j in k..m {
                let p_j = pre.pf_csa(model, k, j, xf);
                let p_jp1 = pre.pf_csa(model, k, j + 1, xf);
                let tau_j = spec.periods[j].accrual_factor;
                sum += p_j / pre.for_basis_ratio[j] - (T::one() - spread * tau_j) * p_jp1;
            }
            notional_f * sum
        }
    };
    if spec.exchange_final_notional {
        pv_for += notional_f * p_end;
    }
    if spec.exchange_initial_notional {
        pv_for -= notional_f;
    }
    spot * pv_for
}

/// Exact closed-form Receive-Domestic minus Pay-Foreign PV at $t_k$ for a `Constant` notional XCCY swap.
pub(crate) fn constant_xccy_swap_pv_at<T: Real>(
    spec: &XccyBermudanSwaptionSpec<T>,
    model: &XccyHybrid3fModel<T>,
    pre: &PrecomputedSwapCurve<T>,
    k: usize,
    xd: T,
    xf: T,
    spot: T,
) -> T {
    match spec.notional {
        XccyNotionalSpec::Constant {
            domestic_notional,
            foreign_notional,
        } => {
            let v_d = constant_domestic_leg_pv_at(spec, model, pre, k, domestic_notional, xd);
            let v_f = constant_foreign_leg_pv_at(spec, model, pre, k, foreign_notional, xf, spot);
            v_d - v_f
        }
        _ => T::zero(),
    }
}

/// For `MtmForeignReset`, the domestic-currency PV at period start $t_j$ of the resetting foreign
/// leg's period-$j$ cashflows (coupon + outflow at $t_{j+1}$ + interior interim inflow at $t_j$).
pub(crate) fn mtm_foreign_reset_period_pv_at<T: Real>(
    spec: &XccyBermudanSwaptionSpec<T>,
    model: &XccyHybrid3fModel<T>,
    pre: &PrecomputedSwapCurve<T>,
    j: usize,
    notional_d: T,
    xf: T,
) -> T {
    let m = spec.periods.len();
    let tau_j = spec.periods[j].accrual_factor;
    let p_f = pre.pf_csa(model, j, j + 1, xf);
    let mut pv = match spec.foreign_leg {
        XccySwapLeg::Fixed { rate } => notional_d * rate * tau_j * p_f,
        XccySwapLeg::Floating { spread } => {
            notional_d * (T::one() / pre.for_basis_ratio[j] - (T::one() - spread * tau_j) * p_f)
        }
    };
    let has_outflow = (j + 1 < m && spec.exchange_interim_notional)
        || (j + 1 == m && spec.exchange_final_notional);
    if has_outflow {
        pv += notional_d * p_f;
    }
    if spec.exchange_interim_notional {
        pv -= notional_d;
    }
    pv
}

/// Entry-date adjustment at $t_k$ converting interior MtM foreign-reset period $k$ to the initial period.
#[inline]
pub(crate) fn mtm_foreign_reset_entry_adj<T: Real>(
    spec: &XccyBermudanSwaptionSpec<T>,
    notional_d: T,
) -> T {
    let mut adj = T::zero();
    if spec.exchange_initial_notional {
        adj -= notional_d;
    }
    if spec.exchange_interim_notional {
        adj += notional_d;
    }
    adj
}

/// For `MtmDomesticReset`, the domestic-currency PV at period start $t_j$ of the resetting domestic
/// leg's period-$j$ cashflows (coupon + inflow at $t_{j+1}$ + interior interim outflow at $t_j$).
pub(crate) fn mtm_domestic_reset_period_pv_at<T: Real>(
    spec: &XccyBermudanSwaptionSpec<T>,
    model: &XccyHybrid3fModel<T>,
    pre: &PrecomputedSwapCurve<T>,
    j: usize,
    notional_f: T,
    xd: T,
    spot: T,
) -> T {
    let m = spec.periods.len();
    let tau_j = spec.periods[j].accrual_factor;
    let p_d = pre.pd(model, j, j + 1, xd);
    let n_dj = notional_f * spot;
    let mut pv = match spec.domestic_leg {
        XccySwapLeg::Fixed { rate } => n_dj * rate * tau_j * p_d,
        XccySwapLeg::Floating { spread } => n_dj * (T::one() - (T::one() - spread * tau_j) * p_d),
    };
    let has_inflow = (j + 1 < m && spec.exchange_interim_notional)
        || (j + 1 == m && spec.exchange_final_notional);
    if has_inflow {
        pv += n_dj * p_d;
    }
    if spec.exchange_interim_notional {
        pv -= n_dj;
    }
    pv
}

/// Entry-date adjustment at $t_k$ converting interior MtM domestic-reset period $k$ to the initial period.
#[inline]
pub(crate) fn mtm_domestic_reset_entry_adj<T: Real>(
    spec: &XccyBermudanSwaptionSpec<T>,
    notional_f: T,
    spot: T,
) -> T {
    let n_dk = notional_f * spot;
    let mut adj = T::zero();
    if spec.exchange_initial_notional {
        adj -= n_dk;
    }
    if spec.exchange_interim_notional {
        adj += n_dk;
    }
    adj
}
