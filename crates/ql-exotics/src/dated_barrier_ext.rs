//! Dated Barrier Option Lifecycles (`DatedBarrierOption`, `DatedDoubleBarrierOption`,
//! `DatedQuantoBarrierOption`) and Extended Analytic Barrier Engines
//! (`SuoWangDoubleBarrierEngine`, `PerturbativeBarrierEngine`,
//! `AnalyticBinaryBarrierEngine`, `AnalyticDoubleBarrierBinaryEngine`)
//! matching QuantLib `156c70ecb`, generic over `T: Real`.

use crate::barrier::{BarrierOptionSpec, MonitoringFrequency, price_barrier_option};
use crate::dated_quanto::QuantoFxQuote;
use crate::digital_american::{
    DigitalAmericanSpec, DigitalAmericanVariant, DigitalPayoffKind, barrier_log_gap,
    discounted_hit, exp_power_times_norm_cdf, exp_power_times_norm_cdf_diff, hit_tail, live_touch,
    live_touch_shifted,
};
use crate::double_barrier::{Corridor, DoubleBarrierType};
use crate::equity_decision_law::log_ratio;
use crate::lookback::intrinsic_payoff;
use ql_ad::{Real, TapeScope};
use ql_instruments::{
    BarrierType, DatedEquityMarket, DatedEquityMarketError, EquityDiscountCurve,
    EquityVarianceCurve, OptionType,
};
use ql_math::bivariate_normal_cdf;
use ql_time::Date;
use ql_vol::{black_scholes_price, black76_price};
use thiserror::Error;

const PI_F64: f64 = std::f64::consts::PI;
const HALF_PI_F64: f64 = std::f64::consts::FRAC_PI_2;
const TWO_PI_F64: f64 = std::f64::consts::TAU;
const SQRT_TWO_F64: f64 = std::f64::consts::SQRT_2;
const SQRT_PI_F64: f64 = 1.772_453_850_905_516;
const SQRT_TWO_PI_F64: f64 = 2.506_628_274_631_000_7;

/// Errors returned by dated barrier contracts and extended analytic barrier engines.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum BarrierEngineError {
    #[error("invalid barrier option terms or market input: {0}")]
    InvalidInput(&'static str),
    #[error("double-barrier binary series did not converge within tolerance")]
    SeriesDidNotConverge,
    #[error(transparent)]
    Market(#[from] DatedEquityMarketError),
}

fn finite_price<T: Real>(value: T) -> Result<T, BarrierEngineError> {
    value
        .all_lanes_finite()
        .then_some(value)
        .ok_or(BarrierEngineError::InvalidInput("non-finite barrier value"))
}

/// Settlement convention for knock-out rebates on dated barrier options.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DatedBarrierRebateTiming {
    /// Knock-out rebate settles on the contract's `payment` date (deferred to expiry/payment).
    #[default]
    AtPayment,
    /// Knock-out rebate settles at hit during live monitoring (with any `expiry -> payment` settlement lag),
    /// while historical prior-hit unpaid rebates (`already_triggered = true`) discount from `payment`.
    AtHit,
}

fn single_barrier_status(kind: BarrierType, spot: f64, barrier: f64) -> (bool, bool) {
    let knock_in = matches!(kind, BarrierType::DownIn | BarrierType::UpIn);
    let breached = match kind {
        BarrierType::DownIn | BarrierType::DownOut => spot <= barrier,
        BarrierType::UpIn | BarrierType::UpOut => spot >= barrier,
    };
    (knock_in, breached)
}

struct BarrierSettlement<T> {
    option_type: OptionType,
    strike: T,
    rebate: T,
    timing: DatedBarrierRebateTiming,
    expiry: Date,
    payment: Date,
    knock_in: bool,
    monitoring: MonitoringFrequency,
}

impl<T: Real> BarrierSettlement<T> {
    fn vanilla(
        &self,
        as_of: Date,
        spot: T,
        df_pay: T,
        market: &DatedEquityMarket<T>,
    ) -> Result<T, BarrierEngineError> {
        if as_of == self.expiry {
            return Ok(df_pay * intrinsic_payoff(spot, self.strike, self.option_type));
        }
        Ok(crate::dated_vanilla(
            market,
            as_of,
            self.expiry,
            spot,
            self.strike,
            df_pay,
            self.option_type,
        )?)
    }

    fn price(
        &self,
        as_of: Date,
        spot: T,
        already_triggered: bool,
        breached_now: bool,
        market: &DatedEquityMarket<T>,
        live: impl FnOnce(T, T, T, T) -> Result<T, BarrierEngineError>,
    ) -> Result<T, BarrierEngineError> {
        if as_of > self.payment {
            return Ok(T::zero());
        }
        let intrinsic = || intrinsic_payoff(spot, self.strike, self.option_type);
        if as_of > self.expiry {
            // After expiry the supplied spot is the fixing. Only the recorded trigger counts.
            let df_pay = market.risk_free.relative_discount(as_of, self.payment)?;
            let amount = if already_triggered == self.knock_in {
                intrinsic()
            } else {
                self.rebate
            };
            return Ok(amount * df_pay);
        }
        let triggered = already_triggered || breached_now;
        if triggered || !self.monitoring.has_future_checks() {
            let df_pay = market.risk_free.relative_discount(as_of, self.payment)?;
            if triggered == self.knock_in {
                return self.vanilla(as_of, spot, df_pay, market);
            }
            let df = if self.timing == DatedBarrierRebateTiming::AtHit
                && breached_now
                && !already_triggered
            {
                market
                    .risk_free
                    .relative_discount(self.expiry, self.payment)?
            } else {
                df_pay
            };
            return Ok(self.rebate * df);
        }
        let df_delay = market
            .risk_free
            .relative_discount(self.expiry, self.payment)?;
        if as_of == self.expiry {
            let amount = if self.knock_in {
                self.rebate
            } else {
                intrinsic()
            };
            return Ok(amount * df_delay);
        }

        let rt = -market.risk_free.log_discount_change(as_of, self.expiry)?;
        let qt = -market.carry.log_discount_change(as_of, self.expiry)?;
        let var = market.variance.variance_increment(as_of, self.expiry)?;
        live(df_delay, rt, qt, var)
    }
}

// A deferred knock-out rebate uses the undiscounted hit probability and the payment discount.
fn deferred_knock_out<T: Real>(
    spec: &BarrierOptionSpec<T>,
    timing: DatedBarrierRebateTiming,
) -> Option<(T, T)> {
    if timing != DatedBarrierRebateTiming::AtPayment
        || !matches!(spec.barrier_type, BarrierType::DownOut | BarrierType::UpOut)
        || (spec.rebate.val() == 0.0 && !spec.rebate.has_nonzero_derivative_lanes())
    {
        return None;
    }
    let survival = price_barrier_option(&BarrierOptionSpec {
        rebate: T::zero(),
        ..*spec
    });
    let width = spec.vol * spec.expiry.sqrt();
    let hit = live_touch_shifted(
        &DigitalAmericanSpec {
            option_type: if spec.barrier_type == BarrierType::DownOut {
                OptionType::Put
            } else {
                OptionType::Call
            },
            payoff: DigitalPayoffKind::CashOrNothing(T::one()),
            variant: DigitalAmericanVariant::KnockInAtExpiry,
            spot: spec.spot,
            strike: spec.barrier,
            rate: T::zero(),
            div_yield: spec.div_yield - spec.rate,
            vol: spec.vol,
            expiry: spec.expiry,
        },
        width,
        spec.monitoring.shift_per_sd(),
    );
    Some((survival, hit))
}

// =============================================================================
// 1. Dated Barrier Lifecycles (`DatedBarrierOption`, `DatedDoubleBarrierOption`, `DatedQuantoBarrierOption`)
// =============================================================================

/// Dated single-barrier option lifecycle over [`DatedEquityMarket`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DatedBarrierOption<T: Real = f64> {
    pub option_type: OptionType,
    pub barrier_type: BarrierType,
    pub strike: T,
    pub barrier: T,
    pub rebate: T,
    pub rebate_timing: DatedBarrierRebateTiming,
    pub monitoring: MonitoringFrequency,
    pub expiry: Date,
    pub payment: Date,
}

impl<T: Real> DatedBarrierOption<T> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        option_type: OptionType,
        barrier_type: BarrierType,
        strike: T,
        barrier: T,
        rebate: T,
        expiry: Date,
        payment: Date,
    ) -> Result<Self, BarrierEngineError> {
        TapeScope::rollback_on_err(|| {
            if ![strike, barrier, rebate]
                .iter()
                .all(|v| v.all_lanes_finite())
                || strike.val() <= 0.0
                || barrier.val() <= 0.0
                || expiry > payment
            {
                return Err(BarrierEngineError::InvalidInput(
                    "invalid DatedBarrierOption strike, barrier, rebate, or dates",
                ));
            }
            Ok(Self {
                option_type,
                barrier_type,
                strike,
                barrier,
                rebate,
                rebate_timing: DatedBarrierRebateTiming::AtPayment,
                monitoring: MonitoringFrequency::Continuous,
                expiry,
                payment,
            })
        })
    }

    pub fn with_rebate_timing(mut self, rebate_timing: DatedBarrierRebateTiming) -> Self {
        self.rebate_timing = rebate_timing;
        self
    }

    pub fn with_monitoring(mut self, monitoring: MonitoringFrequency) -> Self {
        self.monitoring = monitoring;
        self
    }

    /// Price as of `as_of` with current `spot` and historical trigger status `already_triggered`.
    ///
    /// - If `as_of > payment`, returns `0`.
    /// - If `already_triggered` is `true` (or `spot` currently breaches `barrier` at `as_of`):
    ///   knock-in settles to the dated European vanilla PV (with delayed payment discounting to `payment`),
    ///   and knock-out settles to the discounted rebate.
    pub fn price(
        &self,
        as_of: Date,
        spot: T,
        already_triggered: bool,
        market: &DatedEquityMarket<T>,
    ) -> Result<T, BarrierEngineError> {
        TapeScope::rollback_on_err(|| {
            self.price_inner(as_of, spot, already_triggered, market)
                .and_then(finite_price)
        })
    }

    fn price_inner(
        &self,
        as_of: Date,
        spot: T,
        already_triggered: bool,
        market: &DatedEquityMarket<T>,
    ) -> Result<T, BarrierEngineError> {
        if ![spot, self.strike, self.barrier, self.rebate]
            .iter()
            .all(|v| v.all_lanes_finite())
            || spot.val() <= 0.0
            || self.strike.val() <= 0.0
            || self.barrier.val() <= 0.0
            || self.expiry > self.payment
        {
            return Err(BarrierEngineError::InvalidInput(
                "invalid DatedBarrierOption valuation inputs",
            ));
        }
        let (knock_in, breached_now) =
            single_barrier_status(self.barrier_type, spot.val(), self.barrier.val());
        BarrierSettlement {
            option_type: self.option_type,
            strike: self.strike,
            rebate: self.rebate,
            timing: self.rebate_timing,
            expiry: self.expiry,
            payment: self.payment,
            knock_in,
            monitoring: self.monitoring,
        }
        .price(
            as_of,
            spot,
            already_triggered,
            breached_now,
            market,
            |df_delay, rt, qt, var| {
                if var.val() <= 0.0 {
                    return Err(BarrierEngineError::InvalidInput(
                        "positive variance increment required over live barrier life",
                    ));
                }
                let spec = BarrierOptionSpec {
                    option_type: self.option_type,
                    barrier_type: self.barrier_type,
                    spot,
                    strike: self.strike,
                    barrier: self.barrier,
                    rebate: self.rebate,
                    rate: rt,
                    div_yield: qt,
                    vol: var.sqrt(),
                    expiry: T::one(),
                    monitoring: self.monitoring,
                };
                if let Some((survival, hit)) = deferred_knock_out(&spec, self.rebate_timing) {
                    let df_pay = market.risk_free.relative_discount(as_of, self.payment)?;
                    return Ok(survival * df_delay + self.rebate * df_pay * hit);
                }
                Ok(price_barrier_option(&spec) * df_delay)
            },
        )
    }
}

/// Dated double-barrier option lifecycle over [`DatedEquityMarket`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DatedDoubleBarrierOption<T: Real = f64> {
    pub option_type: OptionType,
    pub barrier_type: DoubleBarrierType,
    pub strike: T,
    pub barrier_lo: T,
    pub barrier_hi: T,
    pub rebate: T,
    pub rebate_timing: DatedBarrierRebateTiming,
    pub series_terms: i32,
    pub expiry: Date,
    pub payment: Date,
}

impl<T: Real> DatedDoubleBarrierOption<T> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        option_type: OptionType,
        barrier_type: DoubleBarrierType,
        strike: T,
        barrier_lo: T,
        barrier_hi: T,
        rebate: T,
        expiry: Date,
        payment: Date,
    ) -> Result<Self, BarrierEngineError> {
        TapeScope::rollback_on_err(|| {
            if ![strike, barrier_lo, barrier_hi, rebate]
                .iter()
                .all(|v| v.all_lanes_finite())
                || strike.val() <= 0.0
                || barrier_lo.val() <= 0.0
                || barrier_hi.val() <= barrier_lo.val()
                || expiry > payment
            {
                return Err(BarrierEngineError::InvalidInput(
                    "invalid DatedDoubleBarrierOption parameters or dates",
                ));
            }
            Ok(Self {
                option_type,
                barrier_type,
                strike,
                barrier_lo,
                barrier_hi,
                rebate,
                rebate_timing: DatedBarrierRebateTiming::AtPayment,
                series_terms: 5,
                expiry,
                payment,
            })
        })
    }

    pub fn with_rebate_timing(mut self, rebate_timing: DatedBarrierRebateTiming) -> Self {
        self.rebate_timing = rebate_timing;
        self
    }

    pub fn with_series_terms(mut self, series_terms: i32) -> Self {
        self.series_terms = series_terms.max(1);
        self
    }

    /// Price as of `as_of` with historical trigger status `already_triggered`.
    pub fn price(
        &self,
        as_of: Date,
        spot: T,
        already_triggered: bool,
        market: &DatedEquityMarket<T>,
    ) -> Result<T, BarrierEngineError> {
        TapeScope::rollback_on_err(|| {
            self.price_inner(as_of, spot, already_triggered, market)
                .and_then(finite_price)
        })
    }

    fn price_inner(
        &self,
        as_of: Date,
        spot: T,
        already_triggered: bool,
        market: &DatedEquityMarket<T>,
    ) -> Result<T, BarrierEngineError> {
        if ![
            spot,
            self.strike,
            self.barrier_lo,
            self.barrier_hi,
            self.rebate,
        ]
        .iter()
        .all(|v| v.all_lanes_finite())
            || spot.val() <= 0.0
            || self.strike.val() <= 0.0
            || self.barrier_lo.val() <= 0.0
            || self.barrier_hi.val() <= self.barrier_lo.val()
            || self.expiry > self.payment
        {
            return Err(BarrierEngineError::InvalidInput(
                "invalid DatedDoubleBarrierOption valuation inputs",
            ));
        }
        let is_ki = self.barrier_type == DoubleBarrierType::KnockIn;
        let breached_now =
            spot.val() <= self.barrier_lo.val() || spot.val() >= self.barrier_hi.val();
        BarrierSettlement {
            option_type: self.option_type,
            strike: self.strike,
            rebate: self.rebate,
            timing: self.rebate_timing,
            expiry: self.expiry,
            payment: self.payment,
            knock_in: is_ki,
            monitoring: MonitoringFrequency::Continuous,
        }
        .price(
            as_of,
            spot,
            already_triggered,
            breached_now,
            market,
            |df_delay, rt, qt, var| {
                if var.val() <= 0.0 {
                    return Err(BarrierEngineError::InvalidInput(
                        "positive variance increment required over live double-barrier life",
                    ));
                }
                let vol_eff = var.sqrt();

                let base_opt = crate::double_barrier::price_double_barrier_option(
                    &crate::double_barrier::DoubleBarrierOptionSpec {
                        option_type: self.option_type,
                        barrier_type: self.barrier_type,
                        spot,
                        strike: self.strike,
                        barrier_lo: self.barrier_lo,
                        barrier_hi: self.barrier_hi,
                        rate: rt,
                        div_yield: qt,
                        vol: vol_eff,
                        expiry: T::one(),
                        series_terms: self.series_terms,
                    },
                );

                let has_rebate =
                    self.rebate.val() != 0.0 || self.rebate.has_nonzero_derivative_lanes();
                if !has_rebate {
                    return Ok(base_opt * df_delay);
                }

                let settlement = match (is_ki, self.rebate_timing) {
                    (true, _) => DoubleBarrierBinarySettlement::KnockOutAtExpiry,
                    (false, DatedBarrierRebateTiming::AtHit) => {
                        DoubleBarrierBinarySettlement::OneTouchAtHit
                    }
                    (false, DatedBarrierRebateTiming::AtPayment) => {
                        DoubleBarrierBinarySettlement::KnockInAtExpiry
                    }
                };
                let rebate = AnalyticDoubleBarrierBinaryEngine::default().price_scalar(
                    &DoubleBarrierBinarySpec {
                        payoff_type: BinaryBarrierPayoff::CashOrNothing { cash: self.rebate },
                        settlement,
                        spot,
                        barrier_lo: self.barrier_lo,
                        barrier_hi: self.barrier_hi,
                        rate: rt,
                        div_yield: qt,
                        vol: vol_eff,
                        expiry: T::one(),
                    },
                )?;
                let rebate_pv = rebate * df_delay;
                Ok(base_opt * df_delay + rebate_pv)
            },
        )
    }
}

/// Foreign-equity + domestic-settlement market inputs for [`DatedQuantoBarrierOption`].
#[derive(Clone, Debug)]
pub struct DatedQuantoBarrierMarket<T: Real = f64> {
    pub domestic_risk_free: EquityDiscountCurve<T>,
    pub foreign_risk_free: EquityDiscountCurve<T>,
    pub foreign_carry: EquityDiscountCurve<T>,
    pub equity_variance: EquityVarianceCurve<T>,
    pub fx_variance: EquityVarianceCurve<T>,
    /// Instantaneous correlation with the FX rate in `fx_quote` orientation.
    /// Covariance accrues only where the two variance increments overlap.
    pub equity_fx_correlation: T,
    pub fx_quote: QuantoFxQuote,
}

/// Dated quanto single-barrier option settled in domestic currency at a fixed contractual FX rate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DatedQuantoBarrierOption<T: Real = f64> {
    pub option_type: OptionType,
    pub barrier_type: BarrierType,
    /// Strike in foreign equity currency per share.
    pub strike: T,
    /// Barrier in foreign equity currency per share.
    pub barrier: T,
    /// Rebate in foreign equity currency per share (converted via `fixed_fx_rate * shares`).
    pub rebate: T,
    /// Contractual fixed conversion rate (domestic per foreign if `DomesticPerForeign`, or foreign per domestic).
    pub fixed_fx_rate: T,
    pub fx_quote: QuantoFxQuote,
    pub shares: T,
    pub rebate_timing: DatedBarrierRebateTiming,
    pub monitoring: MonitoringFrequency,
    pub expiry: Date,
    pub payment: Date,
}

impl<T: Real> DatedQuantoBarrierOption<T> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        option_type: OptionType,
        barrier_type: BarrierType,
        strike: T,
        barrier: T,
        rebate: T,
        fixed_fx_rate: T,
        fx_quote: QuantoFxQuote,
        shares: T,
        expiry: Date,
        payment: Date,
    ) -> Result<Self, BarrierEngineError> {
        TapeScope::rollback_on_err(|| {
            if ![strike, barrier, rebate, fixed_fx_rate, shares]
                .iter()
                .all(|v| v.all_lanes_finite())
                || strike.val() <= 0.0
                || barrier.val() <= 0.0
                || fixed_fx_rate.val() <= 0.0
                || shares.val() <= 0.0
                || expiry > payment
            {
                return Err(BarrierEngineError::InvalidInput(
                    "invalid DatedQuantoBarrierOption terms or dates",
                ));
            }
            Ok(Self {
                option_type,
                barrier_type,
                strike,
                barrier,
                rebate,
                fixed_fx_rate,
                fx_quote,
                shares,
                rebate_timing: DatedBarrierRebateTiming::AtPayment,
                monitoring: MonitoringFrequency::Continuous,
                expiry,
                payment,
            })
        })
    }

    pub fn with_rebate_timing(mut self, rebate_timing: DatedBarrierRebateTiming) -> Self {
        self.rebate_timing = rebate_timing;
        self
    }

    pub fn with_monitoring(mut self, monitoring: MonitoringFrequency) -> Self {
        self.monitoring = monitoring;
        self
    }

    /// Price in domestic currency as of `as_of` with foreign equity `spot` and `already_triggered`.
    pub fn price(
        &self,
        as_of: Date,
        spot: T,
        already_triggered: bool,
        market: &DatedQuantoBarrierMarket<T>,
    ) -> Result<T, BarrierEngineError> {
        TapeScope::rollback_on_err(|| {
            self.price_inner(as_of, spot, already_triggered, market)
                .and_then(finite_price)
        })
    }

    fn price_inner(
        &self,
        as_of: Date,
        spot: T,
        already_triggered: bool,
        market: &DatedQuantoBarrierMarket<T>,
    ) -> Result<T, BarrierEngineError> {
        if ![
            spot,
            self.strike,
            self.barrier,
            self.rebate,
            self.fixed_fx_rate,
            self.shares,
            market.equity_fx_correlation,
        ]
        .iter()
        .all(|v| v.all_lanes_finite())
            || spot.val() <= 0.0
            || self.strike.val() <= 0.0
            || self.barrier.val() <= 0.0
            || self.fixed_fx_rate.val() <= 0.0
            || self.shares.val() <= 0.0
            || market.equity_fx_correlation.val().abs() > 1.0
            || self.expiry > self.payment
        {
            return Err(BarrierEngineError::InvalidInput(
                "invalid DatedQuantoBarrierOption valuation inputs",
            ));
        }
        if as_of > self.payment {
            return Ok(T::zero());
        }

        let dom_mult = match self.fx_quote {
            QuantoFxQuote::DomesticPerForeign => self.shares * self.fixed_fx_rate,
            QuantoFxQuote::ForeignPerDomestic => self.shares / self.fixed_fx_rate,
        };
        let quote_sign = match market.fx_quote {
            QuantoFxQuote::DomesticPerForeign => 1.0,
            QuantoFxQuote::ForeignPerDomestic => -1.0,
        };

        let df_dom_pay = market
            .domestic_risk_free
            .relative_discount(as_of, self.payment)?;
        let (is_ki, breached_now) =
            single_barrier_status(self.barrier_type, spot.val(), self.barrier.val());
        if as_of > self.expiry && !already_triggered {
            let amount = if is_ki {
                self.rebate
            } else {
                intrinsic_payoff(spot, self.strike, self.option_type)
            };
            return Ok(dom_mult * (amount * df_dom_pay));
        }
        let foreign_inputs = || -> Result<_, BarrierEngineError> {
            use crate::dated_forward_quanto_vanilla::{
                ForwardQuantoVanillaError, curve_covariance,
            };
            let cov = curve_covariance(
                as_of,
                self.expiry,
                &market.equity_variance,
                &market.fx_variance,
                market.equity_fx_correlation * quote_sign,
            )
            .map_err(|error| match error {
                ForwardQuantoVanillaError::VarianceCurve(e) => BarrierEngineError::Market(e),
                _ => BarrierEngineError::InvalidInput(
                    "undefined equity-FX covariance or sensitivity",
                ),
            })?;
            Ok((
                -market
                    .foreign_risk_free
                    .log_discount_change(as_of, self.expiry)?,
                -market
                    .foreign_carry
                    .log_discount_change(as_of, self.expiry)?,
                market
                    .equity_variance
                    .variance_increment(as_of, self.expiry)?,
                cov,
            ))
        };

        let triggered = already_triggered || breached_now;
        if triggered || !self.monitoring.has_future_checks() {
            if triggered == is_ki {
                if as_of >= self.expiry {
                    let intr = intrinsic_payoff(spot, self.strike, self.option_type);
                    return Ok(dom_mult * intr * df_dom_pay);
                }
                let (r_f_t, q_f_t, v_s, cov) = foreign_inputs()?;
                // Under domestic measure, foreign equity forward is S * exp((r_f - q_f - cov_dom_per_for)*T).
                let unit_pv = crate::vanilla_from_growth(
                    spot,
                    self.strike,
                    r_f_t - q_f_t - cov,
                    v_s,
                    df_dom_pay,
                    self.option_type,
                );
                return Ok(dom_mult * unit_pv);
            }
            let df = if self.rebate_timing == DatedBarrierRebateTiming::AtHit
                && breached_now
                && !already_triggered
            {
                market
                    .domestic_risk_free
                    .relative_discount(self.expiry, self.payment)?
            } else {
                df_dom_pay
            };
            return Ok(dom_mult * (self.rebate * df));
        }

        let df_delay = market
            .domestic_risk_free
            .relative_discount(self.expiry, self.payment)?;
        if as_of == self.expiry {
            let surv = if is_ki {
                self.rebate
            } else {
                intrinsic_payoff(spot, self.strike, self.option_type)
            };
            return Ok(dom_mult * surv * df_delay);
        }

        // Flatten the integrated domestic-measure carry for the barrier approximation.
        let r_d_t = -market
            .domestic_risk_free
            .log_discount_change(as_of, self.expiry)?;
        let (r_f_t, q_f_t, v_s, cov) = foreign_inputs()?;
        if v_s.val() <= 0.0 {
            return Err(BarrierEngineError::InvalidInput(
                "quanto barrier requires positive equity variance and non-negative FX variance",
            ));
        }
        let q_quanto_t = q_f_t + r_d_t - r_f_t + cov;
        let spec = BarrierOptionSpec {
            option_type: self.option_type,
            barrier_type: self.barrier_type,
            spot,
            strike: self.strike,
            barrier: self.barrier,
            rebate: self.rebate,
            rate: r_d_t,
            div_yield: q_quanto_t,
            vol: v_s.sqrt(),
            expiry: T::one(),
            monitoring: self.monitoring,
        };
        if let Some((survival, hit)) = deferred_knock_out(&spec, self.rebate_timing) {
            return Ok(dom_mult * (survival * df_delay + self.rebate * df_dom_pay * hit));
        }
        Ok(dom_mult * price_barrier_option(&spec) * df_delay)
    }
}

// =============================================================================
// 2. SuoWangDoubleBarrierEngine (Wulin Suo & Yong Wang 1997 / Ikeda & Kunitomo 1992)
// =============================================================================

/// Specification for [`SuoWangDoubleBarrierEngine`] supporting curved exponential barriers
/// $L(t) = L_0 e^{\delta_1 t}$ and $U(t) = U_0 e^{\delta_2 t}$.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SuoWangDoubleBarrierSpec<T: Real = f64> {
    pub option_type: OptionType,
    pub barrier_type: DoubleBarrierType,
    pub spot: T,
    pub strike: T,
    pub barrier_lo: T,
    pub barrier_hi: T,
    /// Lower barrier exponential curvature rate $\delta_1$ in $L(t) = L_0 e^{\delta_1 t}$ (`0` for flat).
    pub delta1: T,
    /// Upper barrier exponential curvature rate $\delta_2$ in $U(t) = U_0 e^{\delta_2 t}$ (`0` for flat).
    pub delta2: T,
    pub rebate: T,
    pub rate: T,
    pub div_yield: T,
    pub vol: T,
    pub expiry: T,
}

/// Detailed output of [`SuoWangDoubleBarrierEngine`] matching `suowangdoublebarrierengine.cpp`
/// (`additionalResults["vanilla", "barrierOut", "barrierIn", "rebateIn"]`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SuoWangDoubleBarrierReport<T: Real = f64> {
    pub price: T,
    pub vanilla: T,
    pub barrier_out: T,
    pub barrier_in: T,
    pub rebate_in: T,
}

/// Analytical engine for flat and curved exponential double-barrier options
/// ($L(t) = L_0 e^{\delta_1 t}, U(t) = U_0 e^{\delta_2 t}$, Wulin Suo & Yong Wang 1997 /
/// Ikeda & Kunitomo 1992, `suowangdoublebarrierengine.cpp`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SuoWangDoubleBarrierEngine {
    pub series: i32,
}

impl Default for SuoWangDoubleBarrierEngine {
    fn default() -> Self {
        Self { series: 5 }
    }
}

impl SuoWangDoubleBarrierEngine {
    pub fn new(series: i32) -> Self {
        Self {
            series: series.max(1),
        }
    }

    /// Evaluate the Suo–Wang / Ikeda–Kunitomo double-barrier option and component decomposition.
    pub fn evaluate<T: Real>(
        &self,
        spec: &SuoWangDoubleBarrierSpec<T>,
    ) -> Result<SuoWangDoubleBarrierReport<T>, BarrierEngineError> {
        TapeScope::rollback_on_err(|| self.evaluate_inner(spec))
    }

    /// Return the option NPV directly.
    pub fn price<T: Real>(
        &self,
        spec: &SuoWangDoubleBarrierSpec<T>,
    ) -> Result<T, BarrierEngineError> {
        Ok(self.evaluate(spec)?.price)
    }

    /// Price over [`DatedEquityMarket`] with optional delayed `payment` date (`expiry <= payment`).
    #[allow(clippy::too_many_arguments)]
    pub fn price_dated<T: Real>(
        &self,
        option_type: OptionType,
        barrier_type: DoubleBarrierType,
        spot: T,
        strike: T,
        barrier_lo: T,
        barrier_hi: T,
        delta1: T,
        delta2: T,
        rebate: T,
        as_of: Date,
        expiry: Date,
        payment: Date,
        market: &DatedEquityMarket<T>,
    ) -> Result<T, BarrierEngineError> {
        TapeScope::rollback_on_err(|| {
            if expiry > payment || as_of > expiry {
                return Err(BarrierEngineError::InvalidInput(
                    "invalid date ordering in SuoWangDoubleBarrierEngine::price_dated",
                ));
            }
            let t_years = market
                .variance
                .clock()
                .year_fraction(as_of, expiry, None, None);
            let df_delay = market.risk_free.relative_discount(expiry, payment)?;
            if t_years <= 0.0 {
                let breached = spot.val() <= barrier_lo.val() || spot.val() >= barrier_hi.val();
                let v = match (barrier_type, breached) {
                    (DoubleBarrierType::KnockOut, true) | (DoubleBarrierType::KnockIn, false) => {
                        rebate
                    }
                    (DoubleBarrierType::KnockOut, false) | (DoubleBarrierType::KnockIn, true) => {
                        intrinsic_payoff(spot, strike, option_type)
                    }
                };
                return Ok(v * df_delay);
            }
            let rt = -market.risk_free.log_discount_change(as_of, expiry)?;
            let qt = -market.carry.log_discount_change(as_of, expiry)?;
            let var = market.variance.variance_increment(as_of, expiry)?;
            if var.val() <= 0.0 {
                return Err(BarrierEngineError::InvalidInput(
                    "positive variance required in SuoWangDoubleBarrierEngine::price_dated",
                ));
            }
            let t_t = T::from_f64(t_years);
            let spec = SuoWangDoubleBarrierSpec {
                option_type,
                barrier_type,
                spot,
                strike,
                barrier_lo,
                barrier_hi,
                delta1,
                delta2,
                rebate,
                rate: rt / t_t,
                div_yield: qt / t_t,
                vol: (var / t_t).sqrt(),
                expiry: t_t,
            };
            Ok(self.evaluate_inner(&spec)?.price * df_delay)
        })
    }

    fn evaluate_inner<T: Real>(
        &self,
        spec: &SuoWangDoubleBarrierSpec<T>,
    ) -> Result<SuoWangDoubleBarrierReport<T>, BarrierEngineError> {
        let inputs = [
            spec.spot,
            spec.strike,
            spec.barrier_lo,
            spec.barrier_hi,
            spec.delta1,
            spec.delta2,
            spec.rebate,
            spec.rate,
            spec.div_yield,
            spec.vol,
            spec.expiry,
        ];
        if inputs.iter().any(|v| !v.all_lanes_finite()) {
            return Err(BarrierEngineError::InvalidInput(
                "all Suo-Wang double-barrier inputs must be finite",
            ));
        }
        if spec.spot.val() <= 0.0
            || spec.strike.val() <= 0.0
            || spec.barrier_lo.val() <= 0.0
            || spec.barrier_hi.val() <= spec.barrier_lo.val()
            || spec.vol.val() <= 0.0
            || spec.expiry.val() <= 0.0
        {
            return Err(BarrierEngineError::InvalidInput(
                "Suo-Wang requires spot > 0, strike > 0, 0 < L0 < U0, vol > 0, expiry > 0",
            ));
        }

        if self.series < 1 {
            return Err(BarrierEngineError::InvalidInput(
                "Suo-Wang requires a positive series count",
            ));
        }
        let width = log_ratio(spec.barrier_hi, spec.barrier_lo);
        let end_width = width + (spec.delta2 - spec.delta1) * spec.expiry;
        if end_width.val() <= 0. {
            return Err(BarrierEngineError::InvalidInput(
                "curved double barriers cross before expiry: L0*exp(delta1*T) >= U0*exp(delta2*T)",
            ));
        }
        if spec.spot.val() <= spec.barrier_lo.val() || spec.spot.val() >= spec.barrier_hi.val() {
            return Err(BarrierEngineError::InvalidInput(
                "Suo-Wang double barrier already touched at t = 0",
            ));
        }

        let s = spec.spot;
        let k = spec.strike;
        let l0 = spec.barrier_lo;
        let u0 = spec.barrier_hi;
        let t = spec.expiry;
        let vol = spec.vol;
        let sig2 = vol * vol;
        let std = vol * t.sqrt();
        let b = spec.rate - spec.div_yield;
        let dd = (-spec.rate * t).exp();
        let df = (-spec.div_yield * t).exp();
        let european = black_scholes_price(
            s,
            k,
            vol,
            t,
            spec.rate,
            spec.div_yield,
            spec.option_type.is_call(),
        );

        let european = finite_price(european)?;
        // Intersect the payoff interval with the terminal corridor in
        // log space, so neither the stock scale nor a sub-ulp change in
        // a wall is lost in a squared price or an exponentiated level.
        let log_u_s = log_ratio(u0, s);
        let log_l_s = log_ratio(l0, s);
        let lower = log_l_s + spec.delta1 * t;
        let upper = log_u_s + spec.delta2 * t;
        let cut = log_ratio(k, s);
        let (lo, hi, sign) = if spec.option_type.is_call() {
            (cut.max_val(lower), upper, 1.)
        } else {
            (lower, cut.min_val(upper), -1.)
        };
        let barrier_out = if lo.val() >= hi.val() {
            T::zero()
        } else if -log_l_s.val() + ((b - sig2 * 0.5 - spec.delta1) * t).val().min(0.)
            > 56. * std.val()
            && log_u_s.val() - ((b + sig2 * 0.5 - spec.delta2) * t).val().max(0.) > 56. * std.val()
        {
            european
        } else {
            // The Ikeda–Kunitomo images with ν=−m and νᵣ=m−1 match the
            // flat Suo–Wang summation term by term, even when truncated.
            let delta = spec.delta2 - spec.delta1;
            let drift = b - spec.delta1;
            let x = (b * t - lo) / std;
            let y = (b * t - hi) / std;
            let mut stock = T::zero();
            let mut cash = T::zero();
            for m in -self.series..self.series {
                let direct = -(m as f64);
                let image = m as f64 - 1.;
                let z = width * direct / std;
                let w = (log_l_s - width * image) / std;
                let p = (drift - delta * direct) * t / std;
                let q = (drift + delta * image) * t / std;
                let tilt = delta * t / std * (log_l_s / std) * (2. * direct);
                let mass = |shift: T| {
                    let d = shift + z * 2.;
                    let f = shift + w * 2.;
                    exp_power_times_norm_cdf_diff((p + shift) * z * 2. + tilt, x + d, y + d)
                        - exp_power_times_norm_cdf_diff((q + shift) * w * 2., x + f, y + f)
                };
                stock += mass(std * 0.5);
                cash += mass(std * (-0.5));
            }
            finite_price((s * df * stock - k * dd * cash) * sign)?.max_val(T::zero())
        };

        // Suo & Wang `rebateIn` diagnostic series (`suowangdoublebarrierengine.cpp` lines 113-119):
        let mu_eff = b - (spec.delta1 + spec.delta2) * 0.5 - sig2 * 0.5;
        let sgn = if mu_eff.val() > 0.0 {
            1.0
        } else if mu_eff.val() < 0.0 {
            -1.0
        } else {
            0.0
        };
        let mut rebate_in = T::zero();
        if sgn != 0.0 && (spec.rebate.val() != 0.0 || spec.rebate.has_nonzero_derivative_lanes()) {
            let two_mu_over_sig2 = mu_eff * 2.0 / sig2;
            for n in -self.series..self.series {
                let nf = n as f64;
                let shift = width * (2.0 * nf);
                let v1 = (log_u_s + shift - mu_eff * t) / std;
                let v2 = (log_u_s + shift + mu_eff * t) / std;
                let v3 = (-log_l_s + shift - mu_eff * t) / std;
                let v4 = (-log_l_s + shift + mu_eff * t) / std;

                let term_h = exp_power_times_norm_cdf(two_mu_over_sig2 * (-width * nf), v1 * sgn)
                    - exp_power_times_norm_cdf(two_mu_over_sig2 * log_u_s, -v2 * sgn);
                let term_l = exp_power_times_norm_cdf(two_mu_over_sig2 * log_l_s, -v3 * sgn)
                    - exp_power_times_norm_cdf(two_mu_over_sig2 * (width * nf), v4 * sgn);
                rebate_in += dd * spec.rebate * sgn * (term_h + term_l);
            }
            if !rebate_in.all_lanes_finite() {
                rebate_in = T::zero();
            }
        }

        let barrier_in = (european - barrier_out).max_val(T::zero());
        let price = match spec.barrier_type {
            DoubleBarrierType::KnockOut => barrier_out,
            DoubleBarrierType::KnockIn => barrier_in,
        };
        Ok(SuoWangDoubleBarrierReport {
            price,
            vanilla: european,
            barrier_out,
            barrier_in,
            rebate_in,
        })
    }
}

// =============================================================================
// 3. PerturbativeBarrierEngine (Fatone, Recchioni & Zirilli / QuantLib perturbativebarrieroptionengine.cpp)
// =============================================================================

/// Piecewise-constant term-structure segment `[t_start, t_end]` for [`PerturbativeBarrierEngine`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PerturbativeTermSegment<T: Real = f64> {
    pub t_end: f64,
    pub rate: T,
    pub div_yield: T,
    pub vol: T,
}

/// Perturbative barrier engine configuration (`perturbativebarrieroptionengine.cpp`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PerturbativeBarrierEngine {
    /// Perturbation expansion order (`0`, `1`, or `2`).
    pub order: usize,
    /// If `true`, expands around $\gamma = 0$; if `false` (QuantLib default in test-suite), uses
    /// $\gamma = \frac{\int_0^T (r(u) - q(u))\,du}{\frac{1}{2}\int_0^T \sigma(u)^2\,du}$.
    pub zero_gamma: bool,
    pub npoint: usize,
    pub npoint2: usize,
}

impl Default for PerturbativeBarrierEngine {
    fn default() -> Self {
        Self {
            order: 1,
            zero_gamma: false,
            npoint: 100,
            npoint2: 10,
        }
    }
}

impl PerturbativeBarrierEngine {
    pub fn new(
        order: usize,
        zero_gamma: bool,
        npoint: usize,
        npoint2: usize,
    ) -> Result<Self, BarrierEngineError> {
        if order > 2 || npoint == 0 || npoint2 == 0 {
            return Err(BarrierEngineError::InvalidInput(
                "PerturbativeBarrierEngine requires order <= 2, npoint > 0, and npoint2 > 0",
            ));
        }
        Ok(Self {
            order,
            zero_gamma,
            npoint,
            npoint2,
        })
    }

    /// Price a single-barrier option (`UpOut`, `DownOut`, `UpIn`, `DownIn`; `Call` or `Put`)
    /// under piecewise time-dependent $(r(t), q(t), \sigma(t))$ segments on $[0, T]$.
    pub fn price_segments<T: Real>(
        &self,
        option_type: OptionType,
        barrier_type: BarrierType,
        spot: T,
        strike: T,
        barrier: T,
        segments: &[PerturbativeTermSegment<T>],
    ) -> Result<T, BarrierEngineError> {
        TapeScope::rollback_on_err(|| {
            if self.order > 2 || self.npoint == 0 || self.npoint2 == 0 {
                return Err(BarrierEngineError::InvalidInput(
                    "invalid PerturbativeBarrierEngine configuration",
                ));
            }
            if segments.is_empty()
                || ![spot, strike, barrier].iter().all(|v| v.all_lanes_finite())
                || spot.val() <= 0.0
                || strike.val() <= 0.0
                || barrier.val() <= 0.0
            {
                return Err(BarrierEngineError::InvalidInput(
                    "invalid PerturbativeBarrierEngine inputs",
                ));
            }
            let mut prev_t = 0.0;
            for seg in segments {
                if !seg.t_end.is_finite()
                    || seg.t_end <= prev_t
                    || ![seg.rate, seg.div_yield, seg.vol]
                        .iter()
                        .all(|v| v.all_lanes_finite())
                    || seg.vol.val() <= 0.0
                {
                    return Err(BarrierEngineError::InvalidInput(
                        "invalid PerturbativeTermSegment knots or volatility",
                    ));
                }
                prev_t = seg.t_end;
            }
            let tau_max = prev_t;

            let integr =
                |t1: f64, t2: f64| -> T { integrate_segments(segments, t1, t2, |s| s.rate) };
            let integq =
                |t1: f64, t2: f64| -> T { integrate_segments(segments, t1, t2, |s| s.div_yield) };
            let integs =
                |t1: f64, t2: f64| -> T { integrate_segments(segments, t1, t2, |s| s.vol * s.vol) };
            let rate_at = |t: f64| -> T { eval_segment_at(segments, t, |s| s.rate) };
            let div_at = |t: f64| -> T { eval_segment_at(segments, t, |s| s.div_yield) };
            let sigmaq_at = |t: f64| -> T { eval_segment_at(segments, t, |s| s.vol * s.vol) };

            self.dispatch_all_barriers(
                option_type,
                barrier_type,
                spot,
                strike,
                barrier,
                tau_max,
                &integr,
                &integq,
                &integs,
                &rate_at,
                &div_at,
                &sigmaq_at,
            )
        })
    }

    /// Price a single-barrier option over [`DatedEquityMarket`] between `as_of` and `expiry`
    /// (with optional delayed `payment` date `expiry <= payment`).
    #[allow(clippy::too_many_arguments)]
    pub fn price_dated<T: Real>(
        &self,
        option_type: OptionType,
        barrier_type: BarrierType,
        spot: T,
        strike: T,
        barrier: T,
        as_of: Date,
        expiry: Date,
        payment: Date,
        market: &DatedEquityMarket<T>,
    ) -> Result<T, BarrierEngineError> {
        TapeScope::rollback_on_err(|| {
            if expiry > payment || as_of >= expiry {
                return Err(BarrierEngineError::InvalidInput(
                    "PerturbativeBarrierEngine::price_dated requires as_of < expiry <= payment",
                ));
            }
            let clock = market.variance.clock();
            let mut dates = vec![as_of, expiry];
            for knots in [
                market.risk_free.knot_dates(),
                market.carry.knot_dates(),
                market.variance.knot_dates(),
            ] {
                dates.extend(knots.iter().copied().filter(|d| as_of < *d && *d < expiry));
            }
            dates.sort_unstable();
            dates.dedup();

            let mut segments = Vec::with_capacity(dates.len() - 1);
            for w in dates.windows(2) {
                let (d0, d1) = (w[0], w[1]);
                let t0 = clock.year_fraction(as_of, d0, None, None);
                let t1 = clock.year_fraction(as_of, d1, None, None);
                let dt = t1 - t0;
                if dt <= 0.0 {
                    return Err(BarrierEngineError::InvalidInput(
                        "non-increasing clock in PerturbativeBarrierEngine::price_dated",
                    ));
                }
                let r_seg = -market.risk_free.log_discount_change(d0, d1)? / dt;
                let q_seg = -market.carry.log_discount_change(d0, d1)? / dt;
                let v_seg = market.variance.variance_increment(d0, d1)? / dt;
                if v_seg.val() <= 0.0 {
                    return Err(BarrierEngineError::InvalidInput(
                        "non-positive forward variance in PerturbativeBarrierEngine::price_dated",
                    ));
                }
                segments.push(PerturbativeTermSegment {
                    t_end: t1,
                    rate: r_seg,
                    div_yield: q_seg,
                    vol: v_seg.sqrt(),
                });
            }
            let df_delay = market.risk_free.relative_discount(expiry, payment)?;
            let pv_exp =
                self.price_segments(option_type, barrier_type, spot, strike, barrier, &segments)?;
            Ok(pv_exp * df_delay)
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_all_barriers<T: Real>(
        &self,
        option_type: OptionType,
        barrier_type: BarrierType,
        spot: T,
        strike: T,
        barrier: T,
        tau_max: f64,
        integr: &dyn Fn(f64, f64) -> T,
        integq: &dyn Fn(f64, f64) -> T,
        integs: &dyn Fn(f64, f64) -> T,
        rate_at: &dyn Fn(f64) -> T,
        div_at: &dyn Fn(f64) -> T,
        sigmaq_at: &dyn Fn(f64) -> T,
    ) -> Result<T, BarrierEngineError> {
        let is_down = matches!(barrier_type, BarrierType::DownIn | BarrierType::DownOut);
        let is_ki = matches!(barrier_type, BarrierType::DownIn | BarrierType::UpIn);

        let df_r = (-integr(0.0, tau_max)).exp();
        let df_q = (-integq(0.0, tau_max)).exp();
        let var_tot = integs(0.0, tau_max);
        let vanilla = black76_price(
            spot * (df_q / df_r),
            strike,
            var_tot.sqrt(),
            T::one(),
            df_r,
            option_type.is_call(),
        );

        let breached = if is_down {
            spot.val() <= barrier.val()
        } else {
            spot.val() >= barrier.val()
        };
        if breached {
            return Ok(if is_ki { vanilla } else { T::zero() });
        }

        let igm = i32::from(!self.zero_gamma);

        // Helper pricing Up-and-Out Call/Put on (s0, k, h_up) given (r_int, q_int, r_fn, q_fn).
        let up_out = |is_call: bool,
                      s0: T,
                      k: T,
                      h_up: T,
                      r_int: &dyn Fn(f64, f64) -> T,
                      q_int: &dyn Fn(f64, f64) -> T,
                      r_fn: &dyn Fn(f64) -> T,
                      q_fn: &dyn Fn(f64) -> T|
         -> T {
            let integ_alpha = |t1: f64, t2: f64| r_int(t1, t2) - q_int(t1, t2);
            let alpha_fn = |t: f64| r_fn(t) - q_fn(t);
            if !is_call {
                barrier_upd_generic(
                    k,
                    s0,
                    h_up,
                    0.0,
                    tau_max,
                    self.order,
                    igm,
                    self.npoint,
                    self.npoint2,
                    r_int,
                    &integ_alpha,
                    integs,
                    &alpha_fn,
                    sigmaq_at,
                )
            } else if k.val() >= h_up.val() {
                T::zero()
            } else {
                // On {max_{[0,T]} S_t < H}, S_T < H < 2H - K, so:
                // (S_T - K)^+ = (2H - K - S_T)^+ - 2*(H - S_T)^+ + (K - S_T)^+ identically!
                let p_2h_k = barrier_upd_generic(
                    h_up * 2.0 - k,
                    s0,
                    h_up,
                    0.0,
                    tau_max,
                    self.order,
                    igm,
                    self.npoint,
                    self.npoint2,
                    r_int,
                    &integ_alpha,
                    integs,
                    &alpha_fn,
                    sigmaq_at,
                );
                let p_h = barrier_upd_generic(
                    h_up,
                    s0,
                    h_up,
                    0.0,
                    tau_max,
                    self.order,
                    igm,
                    self.npoint,
                    self.npoint2,
                    r_int,
                    &integ_alpha,
                    integs,
                    &alpha_fn,
                    sigmaq_at,
                );
                let p_k = barrier_upd_generic(
                    k,
                    s0,
                    h_up,
                    0.0,
                    tau_max,
                    self.order,
                    igm,
                    self.npoint,
                    self.npoint2,
                    r_int,
                    &integ_alpha,
                    integs,
                    &alpha_fn,
                    sigmaq_at,
                );
                (p_2h_k - p_h * 2.0 + p_k).max_val(T::zero())
            }
        };

        let ko = if !is_down {
            up_out(
                option_type.is_call(),
                spot,
                strike,
                barrier,
                integr,
                integq,
                rate_at,
                div_at,
            )
        } else {
            // Exact time-dependent share-measure duality:
            // DownOut_{Call/Put}(S0, K, H; r(t), q(t), sigma(t))
            // = (K / S0) * UpOut_{Put/Call}(S0, S0^2 / K, S0^2 / H; q(t), r(t), sigma(t)).
            let s_sq = spot * spot;
            let dual = up_out(
                !option_type.is_call(),
                spot,
                s_sq / strike,
                s_sq / barrier,
                integq,
                integr,
                div_at,
                rate_at,
            );
            (strike / spot * dual).max_val(T::zero())
        };

        if is_ki {
            Ok((vanilla - ko).max_val(T::zero()))
        } else {
            Ok(ko.max_val(T::zero()))
        }
    }
}

fn integrate_segments<T: Real>(
    segments: &[PerturbativeTermSegment<T>],
    t1: f64,
    t2: f64,
    f: impl Fn(&PerturbativeTermSegment<T>) -> T,
) -> T {
    if t2 <= t1 {
        return T::zero();
    }
    let mut acc = T::zero();
    let mut seg_start = 0.0;
    for seg in segments {
        let lo = t1.max(seg_start);
        let hi = t2.min(seg.t_end);
        if hi > lo {
            acc += f(seg) * (hi - lo);
        }
        seg_start = seg.t_end;
    }
    acc
}

fn eval_segment_at<T: Real>(
    segments: &[PerturbativeTermSegment<T>],
    t: f64,
    f: impl Fn(&PerturbativeTermSegment<T>) -> T,
) -> T {
    for seg in segments {
        if t <= seg.t_end {
            return f(seg);
        }
    }
    f(segments.last().unwrap())
}

#[inline]
fn nd2_upper<T: Real>(a: T, b: T, rho: T) -> T {
    // ND2(a, b, rho) in perturbativebarrieroptionengine.cpp = P(X > a, Y > b) = Phi_2(-a, -b; rho).
    bivariate_normal_cdf(-a, -b, rho)
}

#[inline]
fn pert_ff<T: Real>(p: T, tt: T, a: T, b: T, gm: T) -> T {
    let rem = tt - p;
    let aa = -(b * p - b * tt + a) / (rem * 2.0).sqrt();
    let caux = aa.norm_cdf() * (2.0 * SQRT_PI_F64);
    let om_gm = T::one() - gm;
    let quad = (b * b - om_gm * om_gm) * 0.25;
    (-a * b * 0.5 + quad * rem).exp() * caux
}

#[inline]
fn pert_v<T: Real>(p: T, tt: T, a: T, b: T, gm: T) -> T {
    let rem = tt - p;
    let aa = -(p * (a - b) + b * tt) / (p * tt * rem * 2.0).sqrt();
    let caux = aa.norm_cdf();
    let om_gm = T::one() - gm;
    let amb = a - b;
    let den = (amb * amb / (tt * 4.0) + om_gm * om_gm * tt * 0.25).exp() * tt.sqrt();
    caux / den
}

#[inline]
fn pert_llold<T: Real>(p: T, tt: T, a: T, b: T, c: T, gm: T) -> T {
    let rem = tt - p;
    let xx = (-a + b * rem) / (rem * 2.0).sqrt();
    let yy = (-a + b * tt + c) / (tt * 2.0).sqrt();
    let rho = (rem / tt).sqrt();
    let om_gm = T::one() - gm;
    let quad = (b * b - om_gm * om_gm) * 0.25;
    let caux = nd2_upper(-xx, -yy, rho);
    (-a * b * 0.5 + quad * rem).exp() * caux * (2.0 * SQRT_PI_F64)
}

#[inline]
fn pert_dvv<T: Real>(s: T, p: T, tt: T, a: T, b: T, gm: T) -> T {
    let rem_p = tt - p;
    let rem_s = tt - s;
    let xx1 = (a * p + b * rem_p) / (p * tt * rem_p * 2.0).sqrt();
    let om_gm = T::one() - gm;
    let amb = a - b;
    let aa1 = (amb * amb / (tt * 4.0) + om_gm * om_gm * tt * 0.25).exp() * tt.sqrt();
    let caux = -xx1.norm_cdf() / aa1;

    let yy1 = (a * s + b * rem_s) / (s * tt * rem_s * 2.0).sqrt();
    let rho = ((s * rem_p) / (p * rem_s)).sqrt();
    let caux1 = nd2_upper(-xx1, -yy1, rho) / aa1;

    let apb = a + b;
    let aa2 = (apb * apb / (tt * 4.0) + om_gm * om_gm * tt * 0.25).exp() * tt.sqrt();
    let xx2 = (a * p - b * rem_p) / (p * tt * rem_p * 2.0).sqrt();
    let yy2 = (a * s - b * rem_s) / (s * tt * rem_s * 2.0).sqrt();
    let caux2 = nd2_upper(-xx2, -yy2, rho) / aa2;

    (caux + caux1 + caux2) / (2.0 * SQRT_PI_F64)
}

#[inline]
fn pert_dff<T: Real>(s: T, p: T, tt: T, a: T, b: T, gm: T) -> T {
    let rem_p = tt - p;
    let rem_s = tt - s;
    let xx_m = (a - b * rem_p) / (rem_p * 2.0).sqrt();
    let caux = -xx_m.norm_cdf() * (-a * b * 0.5).exp();

    let xx_p = (a + b * rem_p) / (rem_p * 2.0).sqrt();
    let yy_p = (a + b * rem_s) / (rem_s * 2.0).sqrt();
    let rho = (rem_p / rem_s).sqrt();
    let caux1 = (a * b * 0.5).exp() * nd2_upper(-xx_p, -yy_p, rho);

    let yy_m = (a - b * rem_s) / (rem_s * 2.0).sqrt();
    let caux2 = (-a * b * 0.5).exp() * nd2_upper(-xx_m, -yy_m, rho);

    let om_gm = T::one() - gm;
    let aa = ((b * b - om_gm * om_gm) * rem_s * 0.25).exp();
    (caux + caux1 + caux2) * aa
}

#[inline]
fn pert_dll<T: Real>(s: T, p: T, tt: T, a: T, b: T, c: T, gm: T) -> T {
    let rem_p = tt - p;
    let rem_s = tt - s;
    let sr1 = (rem_p / rem_s).sqrt();
    let sr2 = (rem_p / tt).sqrt();
    let sr3 = (rem_s / tt).sqrt();

    let lim1 = [
        (a + b * rem_p) / (rem_p * 2.0).sqrt(),
        (a + b * rem_s) / (rem_s * 2.0).sqrt(),
        (a + b * tt + c) / (tt * 2.0).sqrt(),
    ];
    let caux = (a * b * 0.5).exp() * tvtl_normal(lim1, [sr1, sr2, sr3]);

    let lim2 = [
        (a - b * rem_p) / (rem_p * 2.0).sqrt(),
        (-a + b * rem_s) / (rem_s * 2.0).sqrt(),
        (-a + b * tt + c) / (tt * 2.0).sqrt(),
    ];
    let caux1 = -(-a * b * 0.5).exp() * tvtl_normal(lim2, [-sr1, -sr2, sr3]);

    let om_gm = T::one() - gm;
    let aa = ((b * b - om_gm * om_gm) * rem_s * 0.25).exp();
    (caux + caux1) * aa
}

#[inline]
fn pert_ddff<T: Real>(s: T, p: T, tt: T, a: T, b: T, gm: T) -> T {
    let rem_p = tt - p;
    let rem_s = tt - s;
    let xx_m = (a - b * rem_p) / (rem_p * 2.0).sqrt();
    let c0 = xx_m.norm_cdf() * (-a * b * 0.5).exp();

    let xx_p = (a + b * rem_p) / (rem_p * 2.0).sqrt();
    let yy_p = (a + b * rem_s) / (rem_s * 2.0).sqrt();
    let rho = (rem_p / rem_s).sqrt();
    let c1 = (a * b * 0.5).exp() * nd2_upper(-xx_p, -yy_p, rho);

    let yy_m = (a - b * rem_s) / (rem_s * 2.0).sqrt();
    let c2 = -(-a * b * 0.5).exp() * nd2_upper(-xx_m, -yy_m, rho);

    let caux = b * (c0 + c1 + c2) * 0.5;

    let p_minus_s = p - s;
    let yy_b = b * p_minus_s.sqrt() / SQRT_TWO_F64;
    let denom_p = (rem_p * PI_F64).sqrt() * 2.0;
    let denom_s = (rem_s * PI_F64).sqrt() * 2.0;
    let caux1 = (-xx_p * xx_p * 0.5 + a * b * 0.5).exp() * yy_b.norm_cdf() / denom_p;

    let yy_a = a * p_minus_s.sqrt() / (rem_p * rem_s * 2.0).sqrt();
    let caux2 = (-yy_p * yy_p * 0.5 + a * b * 0.5).exp() * yy_a.norm_cdf() / denom_s;
    let caux3 = -(-xx_m * xx_m * 0.5 - a * b * 0.5).exp() * yy_b.norm_cdf() / denom_p;
    let caux4 = (-yy_m * yy_m * 0.5 - a * b * 0.5).exp() * yy_a.norm_cdf() / denom_s;

    let om_gm = T::one() - gm;
    let aa = ((b * b - om_gm * om_gm) * rem_p * 0.25).exp();
    (caux + caux1 + caux2 + caux3 + caux4) * aa
}

#[inline]
fn pert_derivn3<T: Real>(lim: [T; 3], sr: [T; 3], sig: [T; 3], idx: usize) -> T {
    match idx {
        0 => {
            let aa = (-lim[0] * lim[0] * 0.5).exp();
            let xx = (lim[2] - sr[1] * lim[0]) / sig[1];
            let yy = (lim[1] - sr[0] * lim[0]) / sig[0];
            let rho = (sr[2] - sr[0] * sr[1]) / (sig[0] * sig[1]);
            aa * nd2_upper(-xx, -yy, rho) / SQRT_TWO_PI_F64
        }
        1 => {
            let aa = (-lim[1] * lim[1] * 0.5).exp();
            let xx = (lim[0] - sr[0] * lim[1]) / sig[0];
            let yy = (lim[2] - sr[2] * lim[1]) / sig[2];
            let rho = (sr[1] - sr[0] * sr[2]) / (sig[0] * sig[2]);
            aa * nd2_upper(-xx, -yy, rho) / SQRT_TWO_PI_F64
        }
        _ => {
            let aa = (-lim[2] * lim[2] * 0.5).exp();
            let xx = (lim[0] - sr[1] * lim[2]) / sig[1];
            let yy = (lim[1] - sr[2] * lim[2]) / sig[2];
            let rho = (sr[0] - sr[1] * sr[2]) / (sig[1] * sig[2]);
            aa * nd2_upper(-xx, -yy, rho) / SQRT_TWO_PI_F64
        }
    }
}

#[inline]
fn pert_ddll<T: Real>(s: T, p: T, tt: T, ax: T, bx: T, c: T, gm: T) -> T {
    let rem_p = tt - p;
    let rem_s = tt - s;
    let sr1 = (rem_p / rem_s).sqrt();
    let sr2 = (rem_p / tt).sqrt();
    let sr3 = (rem_s / tt).sqrt();
    let sig = [
        (T::one() - sr1 * sr1).max_val(T::from_f64(1e-30)).sqrt(),
        (T::one() - sr2 * sr2).max_val(T::from_f64(1e-30)).sqrt(),
        (T::one() - sr3 * sr3).max_val(T::from_f64(1e-30)).sqrt(),
    ];

    let lim_a = [
        (ax + bx * rem_p) / (rem_p * 2.0).sqrt(),
        (ax + bx * rem_s) / (rem_s * 2.0).sqrt(),
        (ax + bx * tt + c) / (tt * 2.0).sqrt(),
    ];
    let sr_a = [sr1, sr2, sr3];
    let mut caux = bx * tvtl_normal(lim_a, sr_a) * 0.5;
    caux += pert_derivn3(lim_a, sr_a, sig, 0) / (rem_p * 2.0).sqrt();
    caux += pert_derivn3(lim_a, sr_a, sig, 1) / (rem_s * 2.0).sqrt();
    caux += pert_derivn3(lim_a, sr_a, sig, 2) / (tt * 2.0).sqrt();
    caux *= (ax * bx * 0.5).exp();

    let lim_b = [
        (ax - bx * rem_p) / (rem_p * 2.0).sqrt(),
        (-ax + bx * rem_s) / (rem_s * 2.0).sqrt(),
        (-ax + bx * tt + c) / (tt * 2.0).sqrt(),
    ];
    let sr_b = [-sr1, -sr2, sr3];
    let mut caux1 = bx * tvtl_normal(lim_b, sr_b) * 0.5;
    caux1 -= pert_derivn3(lim_b, sr_b, sig, 0) / (rem_p * 2.0).sqrt();
    caux1 += pert_derivn3(lim_b, sr_b, sig, 1) / (rem_s * 2.0).sqrt();
    caux1 += pert_derivn3(lim_b, sr_b, sig, 2) / (tt * 2.0).sqrt();
    caux1 *= (-ax * bx * 0.5).exp();

    let om_gm = T::one() - gm;
    let aa = ((bx * bx - om_gm * om_gm) * rem_s * 0.25).exp();
    (caux + caux1) * aa
}

#[inline]
fn pert_ddvv<T: Real>(s: T, p: T, tt: T, a: T, b: T, gm: T) -> T {
    let rem_p = tt - p;
    let rem_s = tt - s;
    let amb = a - b;
    let apb = a + b;
    let xx1 = (a * p + b * rem_p) / (p * tt * rem_p * 2.0).sqrt();
    let aa1 = (-amb * amb / (tt * 4.0)).exp() / tt;
    let caux = aa1 * xx1.norm_cdf() * amb * 0.5;

    let yy1 = (a * s + b * rem_s) / (s * tt * rem_s * 2.0).sqrt();
    let rho = ((s * rem_p) / (p * rem_s)).sqrt();
    let caux1 = -aa1 * nd2_upper(-xx1, -yy1, rho) * amb * 0.5;

    let aa2 = (-apb * apb / (tt * 4.0)).exp() / tt;
    let xx2 = (a * p - b * rem_p) / (p * tt * rem_p * 2.0).sqrt();
    let yy2 = (a * s - b * rem_s) / (s * tt * rem_s * 2.0).sqrt();
    let caux2 = -aa2 * nd2_upper(-xx2, -yy2, rho) * apb * 0.5;

    // Matching lines 726-748 of `perturbativebarrieroptionengine.cpp`:
    let p_minus_s = p - s;
    let arg_b = -b * (p_minus_s / (p * s * 2.0).sqrt()).sqrt();
    let aux1 = (p / (tt * rem_p * PI_F64)).sqrt() * arg_b.norm_cdf();
    let caux3 = aux1
        * (-apb * apb / (tt * 4.0)
            - (a * p - b * rem_p) * (a * p - b * rem_p) / (p * tt * rem_p * 4.0))
            .exp()
        * 0.5;
    let caux4 = aux1
        * (-amb * amb / (tt * 4.0)
            - (a * p + b * rem_p) * (a * p + b * rem_p) / (p * tt * rem_p * 4.0))
            .exp()
        * 0.5;

    let arg_a = a * (p_minus_s / (rem_p * rem_s * 2.0).sqrt()).sqrt();
    let aux2 = (s / (tt * rem_s * PI_F64)).sqrt() * arg_a.norm_cdf();
    let caux5 = aux2
        * (-apb * apb / (tt * 4.0)
            - (a * s - b * rem_s) * (a * s - b * rem_s) / (s * tt * rem_s * 4.0))
            .exp()
        * 0.5;
    let caux6 = aux2
        * (-amb * amb / (tt * 4.0)
            - (a * s + b * rem_s) * (a * s + b * rem_s) / (s * tt * rem_s * 4.0))
            .exp()
        * 0.5;

    let om_gm = T::one() - gm;
    let den = (om_gm * om_gm * tt * 0.25).exp() * tt.sqrt() * (2.0 * SQRT_PI_F64);
    (caux + caux1 + caux2 + caux3 + caux4 + caux5 + caux6) / den
}

#[allow(clippy::too_many_arguments)]
fn barrier_upd_generic<T: Real>(
    kprice: T,
    stock: T,
    hbarr: T,
    taumin: f64,
    taumax: f64,
    iord: usize,
    igm: i32,
    npoint: usize,
    npoint2: usize,
    integr: &dyn Fn(f64, f64) -> T,
    integalpha: &dyn Fn(f64, f64) -> T,
    integs: &dyn Fn(f64, f64) -> T,
    alpha: &dyn Fn(f64) -> T,
    sigmaq: &dyn Fn(f64) -> T,
) -> T {
    let sigmat = integs(taumin, taumax);
    let gm = if igm == 1 {
        integalpha(taumin, taumax) / (sigmat * 0.5)
    } else {
        T::zero()
    };

    let raw_xstar = (kprice / hbarr).ln();
    let xstar = if raw_xstar.val() > 0.0 {
        T::zero()
    } else {
        raw_xstar
    };

    let disc = -integr(taumin, taumax);
    let one_minus_gamma = T::one() - gm;
    let one_plus_gamma = T::one() + gm;
    let barrier_factor = hbarr * (one_plus_gamma * xstar * 0.5).exp()
        - kprice * (-one_minus_gamma * xstar * 0.5).exp();

    let s0 = stock / hbarr;
    let x = s0.ln();
    let inv_sqrt_sigmat = T::one() / sigmat.sqrt();
    let half_sigmat = sigmat * 0.5;
    let minus_gamma_num = xstar + one_minus_gamma * half_sigmat;
    let plus_gamma_num = xstar - one_plus_gamma * half_sigmat;
    let scaled_log_s0 = x * inv_sqrt_sigmat;
    let scaled_minus = minus_gamma_num * inv_sqrt_sigmat;
    let scaled_plus = plus_gamma_num * inv_sqrt_sigmat;

    let d1 = scaled_minus - scaled_log_s0;
    let d2 = scaled_minus + scaled_log_s0;
    let d3 = scaled_plus - scaled_log_s0;
    let d4 = scaled_plus + scaled_log_s0;

    let mut v0 = kprice * d1.norm_cdf() - kprice * (one_minus_gamma * x).exp() * d2.norm_cdf();
    v0 += (gm * half_sigmat).exp()
        * (-hbarr * s0 * d3.norm_cdf() + hbarr * (-gm * x).exp() * d4.norm_cdf());
    v0 *= disc.exp();

    if iord == 0 {
        return v0;
    }

    let dt = (taumax - taumin) / npoint as f64;
    let tt = sigmat * 0.5;
    let et = (one_minus_gamma * x * 0.5).exp();

    let mut v1 = T::zero();
    for i in 1..=npoint {
        let tmp = taumin + dt * (2 * i - 1) as f64 * 0.5;
        let p = integs(tmp, taumax) * 0.5;
        let exp_gamma_p = (gm * p).exp();

        let mut v1p = (pert_v(p, tt, x, xstar, gm) + pert_v(p, tt, x, -xstar, gm)
            - pert_v(p, tt, -x, xstar, gm)
            - pert_v(p, tt, -x, -xstar, gm))
            * barrier_factor;

        let b1 = gm - 1.0;
        v1p += kprice
            * one_minus_gamma
            * (pert_llold(p, tt, x, b1, -xstar, gm) - pert_llold(p, tt, -x, b1, -xstar, gm));

        let b2 = -one_plus_gamma;
        v1p -= exp_gamma_p
            * hbarr
            * (pert_llold(p, tt, x, b2, xstar, gm) - pert_llold(p, tt, -x, b2, xstar, gm));

        let b3 = one_plus_gamma;
        v1p += exp_gamma_p
            * hbarr
            * gm
            * (pert_llold(p, tt, x, b3, -xstar, gm) - pert_llold(p, tt, -x, b3, -xstar, gm));

        v1p -= kprice * one_minus_gamma * (pert_ff(p, tt, x, b1, gm) - pert_ff(p, tt, -x, b1, gm));
        v1p -= exp_gamma_p * gm * hbarr * (pert_ff(p, tt, x, b3, gm) - pert_ff(p, tt, -x, b3, gm));

        v1 += (alpha(tmp) - gm * sigmaq(tmp) * 0.5) * v1p;
    }
    v1 = disc.exp() * et * v1 * (dt / (SQRT_PI_F64 * 2.0));

    if iord == 1 {
        return v0 + v1;
    }

    let mut v2 = T::zero();
    for i in 1..=npoint {
        let tmp = taumin + dt * (2 * i - 1) as f64 * 0.5;
        let p = integs(tmp, taumax) * 0.5;
        let dtp = (taumax - tmp) / npoint2 as f64;
        let outer_pert = alpha(tmp) - gm * sigmaq(tmp) * 0.5;
        let mut v2p = T::zero();

        for j in 1..=npoint2 {
            let tmp1 = tmp + dtp * (2 * j - 1) as f64 * 0.5;
            let s = integs(tmp1, taumax) * 0.5;
            let exp_gamma_s = (gm * s).exp();
            let inner_pert = alpha(tmp1) - gm * sigmaq(tmp1) * 0.5;

            let b1 = gm - 1.0;
            let b2 = -one_plus_gamma;
            let b3 = one_plus_gamma;

            let mut v2pp = (pert_dll(s, p, tt, -x, b1, -xstar, gm)
                - pert_dll(s, p, tt, x, b1, -xstar, gm))
                * kprice
                * one_minus_gamma;
            v2pp -= exp_gamma_s
                * hbarr
                * (pert_dll(s, p, tt, -x, b2, xstar, gm) - pert_dll(s, p, tt, x, b2, xstar, gm));
            v2pp += exp_gamma_s
                * gm
                * hbarr
                * (pert_dll(s, p, tt, -x, b3, -xstar, gm) - pert_dll(s, p, tt, x, b3, -xstar, gm));

            let c_dvv = pert_dvv(s, p, tt, -x, xstar, gm) - pert_dvv(s, p, tt, x, xstar, gm)
                + pert_dvv(s, p, tt, -x, -xstar, gm)
                - pert_dvv(s, p, tt, x, -xstar, gm);
            v2pp += barrier_factor * c_dvv;

            v2pp -= one_minus_gamma
                * kprice
                * (pert_dff(s, p, tt, -x, b1, gm) - pert_dff(s, p, tt, x, b1, gm));
            v2pp -= exp_gamma_s
                * gm
                * hbarr
                * (pert_dff(s, p, tt, -x, b3, gm) - pert_dff(s, p, tt, x, b3, gm));

            v2pp *= one_minus_gamma * 0.5;

            v2pp += (-pert_ddll(s, p, tt, -x, b1, -xstar, gm)
                + pert_ddll(s, p, tt, x, b1, -xstar, gm))
                * kprice
                * one_minus_gamma;
            v2pp -= exp_gamma_s
                * hbarr
                * (-pert_ddll(s, p, tt, -x, b2, xstar, gm) + pert_ddll(s, p, tt, x, b2, xstar, gm));
            v2pp += exp_gamma_s
                * gm
                * hbarr
                * (-pert_ddll(s, p, tt, -x, b3, -xstar, gm)
                    + pert_ddll(s, p, tt, x, b3, -xstar, gm));

            // Matching lines 300-303 of `perturbativebarrieroptionengine.cpp`:
            let c_ddvv = -pert_ddvv(s, p, tt, -x, xstar, gm)
                + pert_ddvv(s, p, tt, x, xstar, gm)
                + (-pert_dvv(s, p, tt, -x, -xstar, gm) + pert_dvv(s, p, tt, x, -xstar, gm));
            v2pp += barrier_factor * c_ddvv;

            v2pp -= one_minus_gamma
                * kprice
                * (-pert_ddff(s, p, tt, -x, b1, gm) + pert_ddff(s, p, tt, x, b1, gm));
            v2pp -= exp_gamma_s
                * gm
                * hbarr
                * (-pert_ddff(s, p, tt, -x, b3, gm) + pert_ddff(s, p, tt, x, b3, gm));

            v2p += inner_pert * v2pp;
        }
        v2 += v2p * outer_pert * dtp;
    }
    v2 = disc.exp() * et * v2 * dt;

    v0 + v1 + v2
}

#[inline]
fn asin_real<T: Real>(x: T) -> T {
    let xc = x.max_val(T::from_f64(-1.0)).min_val(T::one());
    if xc.val() >= 1.0 - 1e-15 && !xc.has_nonzero_derivative_lanes() {
        T::from_f64(HALF_PI_F64)
    } else if xc.val() <= -1.0 + 1e-15 && !xc.has_nonzero_derivative_lanes() {
        T::from_f64(-HALF_PI_F64)
    } else {
        let denom = (T::one() - xc * xc).max_val(T::from_f64(1e-30)).sqrt();
        (xc / denom).atan()
    }
}

/// Genz (2004) Plackett-formula trivariate normal CDF $\mathbb{P}(X_1 < h_1, X_2 < h_2, X_3 < h_3)$
/// with correlations `(r12, r13, r23)` generic over `T: Real` (`tvtl` in `perturbativebarrieroptionengine.cpp`).
fn tvtl_normal<T: Real>(limit: [T; 3], sigmarho: [T; 3]) -> T {
    let eps = 1e-12_f64;
    let mut h1 = limit[0];
    let mut h2 = limit[1];
    let mut h3 = limit[2];
    let mut r12 = sigmarho[0];
    let mut r13 = sigmarho[1];
    let mut r23 = sigmarho[2];

    if r12.val().abs() > r13.val().abs() {
        core::mem::swap(&mut h2, &mut h3);
        core::mem::swap(&mut r12, &mut r13);
    }
    if r13.val().abs() > r23.val().abs() {
        core::mem::swap(&mut h1, &mut h2);
        core::mem::swap(&mut r23, &mut r13);
    }

    if h1.val().abs() + h2.val().abs() + h3.val().abs() < eps
        && !h1.has_nonzero_derivative_lanes()
        && !h2.has_nonzero_derivative_lanes()
        && !h3.has_nonzero_derivative_lanes()
    {
        return (T::one()
            + (asin_real(r12) + asin_real(r13) + asin_real(r23)) / T::from_f64(HALF_PI_F64))
            * 0.125;
    }
    if r12.val().abs() + r13.val().abs() < eps
        && !r12.has_nonzero_derivative_lanes()
        && !r13.has_nonzero_derivative_lanes()
    {
        return h1.norm_cdf() * bivariate_normal_cdf(h2, h3, r23);
    }
    if r13.val().abs() + r23.val().abs() < eps
        && !r13.has_nonzero_derivative_lanes()
        && !r23.has_nonzero_derivative_lanes()
    {
        return h3.norm_cdf() * bivariate_normal_cdf(h1, h2, r12);
    }
    if r12.val().abs() + r23.val().abs() < eps
        && !r12.has_nonzero_derivative_lanes()
        && !r23.has_nonzero_derivative_lanes()
    {
        return h2.norm_cdf() * bivariate_normal_cdf(h1, h3, r13);
    }
    if 1.0 - r23.val() < eps {
        return bivariate_normal_cdf(h1, h2.min_val(h3), r12);
    }
    if r23.val() + 1.0 < eps {
        return if h2.val() > -h3.val() {
            bivariate_normal_cdf(h1, h2, r12) - bivariate_normal_cdf(h1, -h3, r12)
        } else {
            T::zero()
        };
    }

    let base = bivariate_normal_cdf(h2, h3, r23) * h1.norm_cdf();
    let rua = asin_real(r12);
    let rub = asin_real(r13);

    let sincs = |x: T| -> (T, T) {
        let diff = T::from_f64(HALF_PI_F64) - x.abs();
        let ee = diff * diff;
        if ee.val() < 5e-5 {
            let sx_abs = T::one() - ee * (T::one() - ee / 12.0) * 0.5;
            let sx = if x.val() > 0.0 { sx_abs } else { -sx_abs };
            let cs = ee * (T::one() - ee * (T::one() - ee * (2.0 / 15.0)) / 3.0);
            (sx, cs)
        } else {
            let sx = x.sin();
            (sx, T::one() - sx * sx)
        }
    };

    let pntgnd = |ba: T, bb: T, bc: T, ra: T, rb: T, r: T, rr: T| -> T {
        let amb = ra - rb;
        let dt = rr * (rr - amb * amb - ra * rb * (T::one() - r) * 2.0);
        if dt.val() <= 0.0 {
            return T::zero();
        }
        let bt = (bc * rr + ba * (r * rb - ra) + bb * (r * ra - rb)) / dt.sqrt();
        let ft = (ba - r * bb) * (ba - r * bb) / rr + bb * bb;
        if bt.val() > -10.0 && ft.val() < 100.0 {
            let mut res = (-ft * 0.5).exp();
            if bt.val() < 10.0 {
                res *= bt.norm_cdf();
            }
            res
        } else {
            T::zero()
        }
    };

    let integrand = |x_f64: f64| -> T {
        let mut res = T::zero();
        let (r12_x, rr2) = sincs(rua * x_f64);
        let (r13_x, rr3) = sincs(rub * x_f64);
        if rua.val().abs() > 0.0 || rua.has_nonzero_derivative_lanes() {
            res += rua * pntgnd(h1, h2, h3, r13_x, r23, r12_x, rr2);
        }
        if rub.val().abs() > 0.0 || rub.has_nonzero_derivative_lanes() {
            res += rub * pntgnd(h1, h3, h2, r12_x, r23, r13_x, rr3);
        }
        res
    };

    let integral = adonet_kronrod_generic(0.0, 1.0, eps, &integrand);
    (base + integral / TWO_PI_F64)
        .max_val(T::zero())
        .min_val(T::one())
}

fn adonet_kronrod_generic<T: Real>(a: f64, b: f64, tol: f64, integrand: &dyn Fn(f64) -> T) -> T {
    const WG: [f64; 6] = [
        0.272_925_086_777_900_7,
        0.055_668_567_116_174_49,
        0.125_580_369_464_904_8,
        0.186_290_210_927_735_2,
        0.233_193_764_591_991_4,
        0.262_804_544_510_247_8,
    ];
    const XGK: [f64; 12] = [
        0.0,
        0.996_369_613_889_542_7,
        0.978_228_658_146_057,
        0.941_677_108_578_068_1,
        0.887_062_599_768_095_3,
        0.816_057_456_656_221_1,
        0.730_152_005_574_049_2,
        0.630_599_520_161_965_1,
        0.519_096_129_206_811_8,
        0.397_944_140_952_377_6,
        0.269_543_155_952_345,
        0.136_113_000_799_361_7,
    ];
    const WGK: [f64; 12] = [
        0.136_577_794_711_118_3,
        0.009_765_441_045_961_29,
        0.027_156_554_682_104_43,
        0.045_829_378_564_426_71,
        0.063_097_424_750_374_84,
        0.078_664_571_932_227_64,
        0.092_953_098_596_900_74,
        0.105_872_074_481_389_4,
        0.116_739_502_461_047_2,
        0.125_158_799_100_319_5,
        0.131_280_684_229_805_7,
        0.135_193_572_799_884_5,
    ];

    let krnrdt = |lo: f64, hi: f64| -> (T, f64) {
        let wid = 0.5 * (hi - lo);
        let cen = 0.5 * (hi + lo);
        let fc0 = integrand(cen);
        let mut resg = fc0.val() * WG[0];
        let mut resk = fc0 * WGK[0];
        for j in 1..=11 {
            let off = wid * XGK[j];
            let f_pair = integrand(cen - off) + integrand(cen + off);
            resk += f_pair * WGK[j];
            if j % 2 == 0 {
                resg += f_pair.val() * WG[j / 2];
            }
        }
        let out = resk * wid;
        let err = (wid * (resk.val() - resg)).abs();
        (out, err)
    };

    let max_panels = 64usize;
    let mut ai = Vec::with_capacity(max_panels);
    let mut bi = Vec::with_capacity(max_panels);
    let mut fi = Vec::with_capacity(max_panels);
    let mut ei = Vec::with_capacity(max_panels);

    let (f0, e0) = krnrdt(a, b);
    ai.push(a);
    bi.push(b);
    fi.push(f0);
    ei.push(e0);

    while 4.0 * ei.iter().map(|&e| e * e).sum::<f64>().sqrt() > tol && ai.len() < max_panels {
        let mut ip = 0;
        for i in 1..ei.len() {
            if ei[i] > ei[ip] {
                ip = i;
            }
        }
        let lo = ai[ip];
        let hi = bi[ip];
        let mid = 0.5 * (lo + hi);
        bi[ip] = mid;
        let (f_left, e_left) = krnrdt(lo, mid);
        let (f_right, e_right) = krnrdt(mid, hi);
        fi[ip] = f_left;
        ei[ip] = e_left;
        ai.push(mid);
        bi.push(hi);
        fi.push(f_right);
        ei.push(e_right);
    }

    fi.into_iter().fold(T::zero(), |acc, v| acc + v)
}

// =============================================================================
// 4. AnalyticBinaryBarrierEngine & AnalyticDoubleBarrierBinaryEngine
// =============================================================================

/// Digital payoff kind for single- and double-barrier binary engines.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BinaryBarrierPayoff<T: Real = f64> {
    CashOrNothing { cash: T },
    AssetOrNothing,
}

impl<T: Real> BinaryBarrierPayoff<T> {
    fn digital(self) -> DigitalPayoffKind<T> {
        match self {
            BinaryBarrierPayoff::CashOrNothing { cash } => DigitalPayoffKind::CashOrNothing(cash),
            BinaryBarrierPayoff::AssetOrNothing => DigitalPayoffKind::AssetOrNothing,
        }
    }
}

/// Settlement timing for [`AnalyticBinaryBarrierEngine`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BinaryBarrierSettlement {
    /// Payoff evaluated and settled at expiry (`analyticbinarybarrierengine.cpp`).
    #[default]
    AtExpiry,
    /// Immediate settlement upon touching the barrier (one-touch / American hit digital).
    AtHit,
}

/// Specification for [`AnalyticBinaryBarrierEngine`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SingleBarrierBinarySpec<T: Real = f64> {
    pub option_type: OptionType,
    pub barrier_type: BarrierType,
    pub payoff_type: BinaryBarrierPayoff<T>,
    pub settlement: BinaryBarrierSettlement,
    pub spot: T,
    pub strike: T,
    pub barrier: T,
    pub rate: T,
    pub div_yield: T,
    pub vol: T,
    pub expiry: T,
}

/// Exact analytical engine for cash-or-nothing and asset-or-nothing single-barrier
/// digital options at hit or expiry (`AnalyticBinaryBarrierEngine`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AnalyticBinaryBarrierEngine;

impl AnalyticBinaryBarrierEngine {
    pub fn price_scalar<T: Real>(
        &self,
        spec: &SingleBarrierBinarySpec<T>,
    ) -> Result<T, BarrierEngineError> {
        TapeScope::rollback_on_err(|| self.price_scalar_inner(spec).and_then(finite_price))
    }

    /// Price over [`DatedEquityMarket`] with optional delayed `payment` date (`expiry <= payment`).
    #[allow(clippy::too_many_arguments)]
    pub fn price_dated<T: Real>(
        &self,
        option_type: OptionType,
        barrier_type: BarrierType,
        payoff_type: BinaryBarrierPayoff<T>,
        settlement: BinaryBarrierSettlement,
        spot: T,
        strike: T,
        barrier: T,
        as_of: Date,
        expiry: Date,
        payment: Date,
        market: &DatedEquityMarket<T>,
    ) -> Result<T, BarrierEngineError> {
        TapeScope::rollback_on_err(|| {
            if expiry > payment || as_of > payment {
                return Err(BarrierEngineError::InvalidInput(
                    "invalid date ordering in AnalyticBinaryBarrierEngine::price_dated",
                ));
            }
            let df_delay = market.risk_free.relative_discount(expiry, payment)?;
            if as_of >= expiry {
                return Err(BarrierEngineError::InvalidInput(
                    "AnalyticBinaryBarrierEngine::price_dated requires as_of < expiry",
                ));
            }
            let rt = -market.risk_free.log_discount_change(as_of, expiry)?;
            let qt = -market.carry.log_discount_change(as_of, expiry)?;
            let var = market.variance.variance_increment(as_of, expiry)?;
            if var.val() < 0.0 {
                return Err(BarrierEngineError::InvalidInput(
                    "negative variance in AnalyticBinaryBarrierEngine::price_dated",
                ));
            }
            let pv = self.price_scalar_inner(&SingleBarrierBinarySpec {
                option_type,
                barrier_type,
                payoff_type,
                settlement,
                spot,
                strike,
                barrier,
                rate: rt,
                div_yield: qt,
                vol: var.sqrt(),
                expiry: T::one(),
            })?;
            finite_price(pv * df_delay)
        })
    }

    fn price_scalar_inner<T: Real>(
        &self,
        spec: &SingleBarrierBinarySpec<T>,
    ) -> Result<T, BarrierEngineError> {
        let cash_val = match spec.payoff_type {
            BinaryBarrierPayoff::CashOrNothing { cash } => cash,
            BinaryBarrierPayoff::AssetOrNothing => T::one(),
        };
        if ![
            spec.spot,
            spec.strike,
            spec.barrier,
            spec.rate,
            spec.div_yield,
            spec.vol,
            spec.expiry,
            cash_val,
        ]
        .iter()
        .all(|v| v.all_lanes_finite())
            || spec.spot.val() <= 0.0
            || spec.strike.val() < 0.0
            || spec.barrier.val() <= 0.0
            || spec.vol.val() < 0.0
            || spec.expiry.val() < 0.0
        {
            return Err(BarrierEngineError::InvalidInput(
                "invalid SingleBarrierBinarySpec inputs",
            ));
        }

        if spec.settlement == BinaryBarrierSettlement::AtHit
            && matches!(spec.barrier_type, BarrierType::DownOut | BarrierType::UpOut)
        {
            return Err(BarrierEngineError::InvalidInput(
                "AtHit single-barrier digital requires Knock-In (DownIn or UpIn) touch barrier",
            ));
        }
        Ok(Self::value(spec, 0.))
    }

    // The contractual level controls the initial breach. A continuity
    // correction enters only in the subsequent log distances.
    pub(crate) fn value<T: Real>(spec: &SingleBarrierBinarySpec<T>, shift_per_sd: f64) -> T {
        use crate::digital_american::discounted_cash;
        let s = spec.spot;
        let h = spec.barrier;
        let (is_ki, breached) = single_barrier_status(spec.barrier_type, s.val(), h.val());
        let down = matches!(
            spec.barrier_type,
            BarrierType::DownIn | BarrierType::DownOut
        );
        let eta = if down { 1. } else { -1. };
        let rt = spec.rate * spec.expiry;
        let qt = spec.div_yield * spec.expiry;
        let carry = (spec.rate - spec.div_yield) * spec.expiry;
        let width = if spec.expiry.val() == 0. {
            T::zero()
        } else {
            spec.vol * spec.expiry.sqrt()
        };
        let log_shift = if shift_per_sd == 0. {
            T::zero()
        } else {
            width * shift_per_sd
        };
        let distance = log_ratio(s, h) * eta + log_shift;
        let deterministic_hit = (distance + carry * eta).val() <= 0.;
        let touch = |variant| {
            live_touch_shifted(
                &DigitalAmericanSpec {
                    option_type: if down {
                        OptionType::Put
                    } else {
                        OptionType::Call
                    },
                    payoff: spec.payoff_type.digital(),
                    variant,
                    spot: s,
                    strike: h,
                    rate: spec.rate,
                    div_yield: spec.div_yield,
                    vol: spec.vol,
                    expiry: spec.expiry,
                },
                width,
                shift_per_sd,
            )
        };
        if spec.settlement == BinaryBarrierSettlement::AtHit {
            let payout = match spec.payoff_type {
                BinaryBarrierPayoff::CashOrNothing { cash } => cash,
                BinaryBarrierPayoff::AssetOrNothing => h,
            };
            if breached {
                return payout;
            }
            if width.val() == 0. {
                return if deterministic_hit {
                    discounted_cash(payout, rt * (distance * eta / carry))
                } else {
                    T::zero()
                };
            }
            return touch(DigitalAmericanVariant::KnockInAtHit);
        }

        let call = spec.option_type.is_call();
        let phi = if call { 1. } else { -1. };
        let (cash, shift) = match spec.payoff_type {
            BinaryBarrierPayoff::CashOrNothing { cash } => (discounted_cash(cash, -rt), -0.5),
            BinaryBarrierPayoff::AssetOrNothing => (discounted_cash(s, -qt), 0.5),
        };
        let log_m = || log_ratio(s, spec.strike);
        if width.val() == 0. {
            let itm = if spec.strike.val() == 0. {
                call
            } else {
                (log_m() + carry).val() * phi > 0.
            };
            return if is_ki == (breached || deterministic_hit) && itm {
                cash
            } else {
                T::zero()
            };
        }
        let drift = carry + width * width * shift;
        let z = if spec.strike.val() == 0. {
            if !call {
                return T::zero();
            }
            None
        } else {
            let gap = barrier_log_gap(
                s,
                spec.strike,
                spec.rate,
                spec.div_yield,
                spec.expiry,
                -log_m(),
            );
            Some((gap / width + width * shift) * phi)
        };
        if breached {
            return if is_ki {
                cash * z.map_or(T::one(), Real::norm_cdf)
            } else {
                T::zero()
            };
        }
        let tail = hit_tail(rt.val().min(qt.val()));
        if z.is_none_or(|v| v.val() > tail) {
            return touch(if is_ki {
                DigitalAmericanVariant::KnockInAtExpiry
            } else {
                DigitalAmericanVariant::KnockOutAtExpiry
            });
        }
        if z.is_some_and(|v| v.val() < -tail) {
            return T::zero();
        }
        let cut = log_ratio(spec.strike, h) * eta + log_shift;
        if cut.val() == 0. && phi != eta {
            return if is_ki {
                cash * z.unwrap().norm_cdf()
            } else {
                T::zero()
            };
        }
        let (_, _, inside, outside) = ql_instruments::single_barrier_probabilities(
            distance,
            drift * eta,
            width,
            cut,
            phi == eta,
        );
        cash * if is_ki { inside } else { outside }
    }
}

/// Double-barrier digital settlement conventions (`analyticdoublebarrierbinaryengine.cpp`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DoubleBarrierBinarySettlement {
    /// Pays at expiry if neither `barrier_lo` nor `barrier_hi` was hit during $[0, T]$ (`DoubleBarrier::KnockOut`).
    KnockOutAtExpiry,
    /// Pays at expiry if at least one of `barrier_lo` or `barrier_hi` was hit during $[0, T]$ (`DoubleBarrier::KnockIn`).
    KnockInAtExpiry,
    /// Knock-in on lower barrier `barrier_lo` (paid immediately at hit), knock-out on upper barrier `barrier_hi` (`DoubleBarrier::KIKO`).
    KikoAtHit,
    /// Knock-out on lower barrier `barrier_lo`, knock-in on upper barrier `barrier_hi` (paid immediately at hit) (`DoubleBarrier::KOKI`).
    KokiAtHit,
    /// Immediate hit digital paid upon touching whichever of `barrier_lo` or `barrier_hi` is hit first (`KIKO + KOKI`).
    OneTouchAtHit,
}

/// Specification for [`AnalyticDoubleBarrierBinaryEngine`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DoubleBarrierBinarySpec<T: Real = f64> {
    pub payoff_type: BinaryBarrierPayoff<T>,
    pub settlement: DoubleBarrierBinarySettlement,
    pub spot: T,
    pub barrier_lo: T,
    pub barrier_hi: T,
    pub rate: T,
    pub div_yield: T,
    pub vol: T,
    pub expiry: T,
}

/// Analytical Fourier-series engine for double-barrier binary options (`AnalyticDoubleBarrierBinaryEngine`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AnalyticDoubleBarrierBinaryEngine {
    pub max_iteration_expiry: usize,
    pub max_iteration_kiko: usize,
    pub required_convergence: f64,
}

impl Default for AnalyticDoubleBarrierBinaryEngine {
    fn default() -> Self {
        Self {
            max_iteration_expiry: 200,
            max_iteration_kiko: 1000,
            required_convergence: 1e-8,
        }
    }
}

impl AnalyticDoubleBarrierBinaryEngine {
    pub fn new(
        max_iteration_expiry: usize,
        max_iteration_kiko: usize,
        required_convergence: f64,
    ) -> Self {
        Self {
            max_iteration_expiry: max_iteration_expiry.max(10),
            max_iteration_kiko: max_iteration_kiko.max(20),
            required_convergence: required_convergence.max(1e-15),
        }
    }

    pub fn price_scalar<T: Real>(
        &self,
        spec: &DoubleBarrierBinarySpec<T>,
    ) -> Result<T, BarrierEngineError> {
        TapeScope::rollback_on_err(|| self.price_scalar_inner(spec).and_then(finite_price))
    }

    /// Price over [`DatedEquityMarket`] with optional delayed `payment` date (`expiry <= payment`).
    #[allow(clippy::too_many_arguments)]
    pub fn price_dated<T: Real>(
        &self,
        payoff_type: BinaryBarrierPayoff<T>,
        settlement: DoubleBarrierBinarySettlement,
        spot: T,
        barrier_lo: T,
        barrier_hi: T,
        as_of: Date,
        expiry: Date,
        payment: Date,
        market: &DatedEquityMarket<T>,
    ) -> Result<T, BarrierEngineError> {
        TapeScope::rollback_on_err(|| {
            if expiry > payment || as_of >= expiry {
                return Err(BarrierEngineError::InvalidInput(
                    "AnalyticDoubleBarrierBinaryEngine::price_dated requires as_of < expiry <= payment",
                ));
            }
            let rt = -market.risk_free.log_discount_change(as_of, expiry)?;
            let qt = -market.carry.log_discount_change(as_of, expiry)?;
            let var = market.variance.variance_increment(as_of, expiry)?;
            let df_delay = market.risk_free.relative_discount(expiry, payment)?;
            if var.val() <= 0.0 {
                return Err(BarrierEngineError::InvalidInput(
                    "positive variance required in AnalyticDoubleBarrierBinaryEngine::price_dated",
                ));
            }
            let pv = self.price_scalar_inner(&DoubleBarrierBinarySpec {
                payoff_type,
                settlement,
                spot,
                barrier_lo,
                barrier_hi,
                rate: rt,
                div_yield: qt,
                vol: var.sqrt(),
                expiry: T::one(),
            })?;
            finite_price(pv * df_delay)
        })
    }

    fn price_scalar_inner<T: Real>(
        &self,
        spec: &DoubleBarrierBinarySpec<T>,
    ) -> Result<T, BarrierEngineError> {
        let cash_in = match spec.payoff_type {
            BinaryBarrierPayoff::CashOrNothing { cash } => cash,
            BinaryBarrierPayoff::AssetOrNothing => T::one(),
        };
        if !self.required_convergence.is_finite()
            || self.required_convergence <= 0.
            || ![
                spec.spot,
                spec.barrier_lo,
                spec.barrier_hi,
                spec.rate,
                spec.div_yield,
                spec.vol,
                spec.expiry,
                cash_in,
            ]
            .iter()
            .all(|v| v.all_lanes_finite())
            || spec.spot.val() <= 0.0
            || spec.barrier_lo.val() <= 0.0
            || spec.barrier_hi.val() <= spec.barrier_lo.val()
            || spec.vol.val() <= 0.0
            || spec.expiry.val() <= 0.0
        {
            return Err(BarrierEngineError::InvalidInput(
                "invalid DoubleBarrierBinarySpec inputs",
            ));
        }

        let s = spec.spot;
        let l = spec.barrier_lo;
        let u = spec.barrier_hi;
        let df_r = (-spec.rate * spec.expiry).exp();
        let df_q = (-spec.div_yield * spec.expiry).exp();

        // Degenerate touched-at-inception cases matching `analyticdoublebarrierbinaryengine.cpp` lines 225-295:
        match spec.settlement {
            DoubleBarrierBinarySettlement::KnockOutAtExpiry => {
                if s.val() <= l.val() || s.val() >= u.val() {
                    return Ok(T::zero());
                }
            }
            DoubleBarrierBinarySettlement::KnockInAtExpiry => {
                if s.val() <= l.val() || s.val() >= u.val() {
                    return Ok(match spec.payoff_type {
                        BinaryBarrierPayoff::CashOrNothing { cash } => cash * df_r,
                        BinaryBarrierPayoff::AssetOrNothing => s * df_q,
                    });
                }
            }
            DoubleBarrierBinarySettlement::KikoAtHit => {
                if s.val() >= u.val() {
                    return Ok(T::zero());
                }
                if s.val() <= l.val() {
                    return Ok(match spec.payoff_type {
                        BinaryBarrierPayoff::CashOrNothing { cash } => cash,
                        BinaryBarrierPayoff::AssetOrNothing => l,
                    });
                }
            }
            DoubleBarrierBinarySettlement::KokiAtHit => {
                if s.val() <= l.val() {
                    return Ok(T::zero());
                }
                if s.val() >= u.val() {
                    return Ok(match spec.payoff_type {
                        BinaryBarrierPayoff::CashOrNothing { cash } => cash,
                        BinaryBarrierPayoff::AssetOrNothing => u,
                    });
                }
            }
            DoubleBarrierBinarySettlement::OneTouchAtHit => {
                if s.val() <= l.val() {
                    return Ok(match spec.payoff_type {
                        BinaryBarrierPayoff::CashOrNothing { cash } => cash,
                        BinaryBarrierPayoff::AssetOrNothing => l,
                    });
                }
                if s.val() >= u.val() {
                    return Ok(match spec.payoff_type {
                        BinaryBarrierPayoff::CashOrNothing { cash } => cash,
                        BinaryBarrierPayoff::AssetOrNothing => u,
                    });
                }
            }
        }

        let width = spec.vol * spec.expiry.sqrt();
        let rt = spec.rate * spec.expiry;

        // A wall beyond the representable tail can be removed entirely.
        // Price the remaining one-touch before standardizing its log gap.
        let (down, up) = (log_ratio(s, l), log_ratio(u, s));
        let at_expiry = matches!(
            spec.settlement,
            DoubleBarrierBinarySettlement::KnockOutAtExpiry
                | DoubleBarrierBinarySettlement::KnockInAtExpiry
        );
        let stock = at_expiry && matches!(spec.payoff_type, BinaryBarrierPayoff::AssetOrNothing);
        let mu = (spec.rate - spec.div_yield) * spec.expiry
            + width * width * if stock { 0.5 } else { -0.5 };
        let tail = hit_tail(if stock {
            (spec.div_yield * spec.expiry).val()
        } else {
            rt.val()
        }) * width.val();
        let lower_far = down.val() + mu.val().min(0.) > tail;
        let upper_far = up.val() - mu.val().max(0.) > tail;
        if lower_far || upper_far {
            let variant = match spec.settlement {
                DoubleBarrierBinarySettlement::KnockOutAtExpiry => {
                    DigitalAmericanVariant::KnockOutAtExpiry
                }
                DoubleBarrierBinarySettlement::KnockInAtExpiry => {
                    DigitalAmericanVariant::KnockInAtExpiry
                }
                DoubleBarrierBinarySettlement::KikoAtHit if lower_far => return Ok(T::zero()),
                DoubleBarrierBinarySettlement::KokiAtHit if upper_far => return Ok(T::zero()),
                _ => DigitalAmericanVariant::KnockInAtHit,
            };
            return Ok(live_touch(
                &DigitalAmericanSpec {
                    option_type: if lower_far {
                        OptionType::Call
                    } else {
                        OptionType::Put
                    },
                    payoff: spec.payoff_type.digital(),
                    variant,
                    spot: s,
                    strike: if lower_far { u } else { l },
                    rate: spec.rate,
                    div_yield: spec.div_yield,
                    vol: spec.vol,
                    expiry: spec.expiry,
                },
                width,
            ));
        }
        if at_expiry {
            let corridor = Corridor::new(s, l, u, width);
            let drift = (spec.rate - spec.div_yield) * spec.expiry / width - width * 0.5;
            let (d, full) = match spec.payoff_type {
                BinaryBarrierPayoff::CashOrNothing { cash } => (drift, cash * df_r),
                BinaryBarrierPayoff::AssetOrNothing => (drift + width, s * df_q),
            };
            let (out, inside, last) =
                corridor.terminal(d, None, self.max_iteration_expiry.saturating_sub(1));
            if !last.is_finite() || last >= self.required_convergence {
                return Err(BarrierEngineError::SeriesDidNotConverge);
            }
            let is_ki = spec.settlement == DoubleBarrierBinarySettlement::KnockInAtExpiry;
            let small_is_in = inside.val() <= out.val();
            let small = if small_is_in { inside } else { out };
            let small = if small.val() < 0. { T::zero() } else { small };
            return Ok(full
                * if is_ki == small_is_in {
                    small
                } else {
                    T::one() - small
                });
        }

        let (low, high) = match spec.payoff_type {
            BinaryBarrierPayoff::CashOrNothing { cash } => (cash, cash),
            BinaryBarrierPayoff::AssetOrNothing => (l, u),
        };
        let exit = |distance: T, other: T, drift: T| {
            self.first_exit(distance / width, other / width, drift / width, rt)
        };
        let mut value = T::zero();
        if spec.settlement != DoubleBarrierBinarySettlement::KokiAtHit {
            value += low * exit(down, up, -mu)?;
        }
        if spec.settlement != DoubleBarrierBinarySettlement::KikoAtHit {
            value += high * exit(up, down, mu)?;
        }
        Ok(value)
    }

    /// Unit payment on first reaching the nearer coordinate origin before
    /// the opposite wall. Drift is measured toward that paying boundary.
    fn first_exit<T: Real>(
        &self,
        x: T,
        opposite: T,
        drift: T,
        rt: T,
    ) -> Result<T, BarrierEngineError> {
        let span = x + opposite;
        let rad = drift * drift + rt * 2.;
        let scaled_rad = rad.val() * span.val() * span.val();
        let mut last = f64::INFINITY;
        let mut value;
        if span.val() < 1. && scaled_rad >= -1. {
            // Sum the perpetuity exactly. Remove the post-expiry flux
            // with an exponentially convergent sine expansion.
            value = if scaled_rad <= 1. {
                // sinh(sqrt(w))/sqrt(w), including the removable root.
                let ratio = |w: T| {
                    let mut p = T::one();
                    for i in (1..=10).rev() {
                        p = T::one() + w * p / ((2 * i) * (2 * i + 1)) as f64;
                    }
                    p
                };
                (drift * x).exp() * (opposite / span) * ratio(rad * opposite * opposite)
                    / ratio(rad * span * span)
            } else {
                let lambda = rad.sqrt();
                let exponent = if drift.val() > 0. {
                    -rt * 2. / (drift + lambda)
                } else {
                    drift - lambda
                };
                (exponent * x).exp() * (-lambda * opposite * 2.).exp_m1()
                    / (-lambda * span * 2.).exp_m1()
            };
            for i in 1..self.max_iteration_kiko {
                let k = T::from_f64(i as f64 * PI_F64) / span;
                if k.val() > 56. {
                    last = 0.;
                    break;
                }
                let factor = k * k + rad;
                let term =
                    (drift * x - factor * 0.5).exp() * (k * x).sin() * k * 2. / (span * factor);
                value -= term;
                last = term.val().abs();
            }
        } else {
            // Differentiate the reflected transition density at the wall.
            // Reweight one-sided hitting times with nonpositive exponents.
            value = discounted_hit(x, drift, rt);
            for i in 1..self.max_iteration_kiko {
                let offset = span * i as f64;
                let rem = span * (i - 1) as f64 + opposite;
                let (toward, u, v) = if drift.val() >= 0. {
                    (drift, -drift * offset * 2., -drift * rem * 2.)
                } else {
                    (-drift, drift * (offset + x) * 2., drift * offset * 2.)
                };
                let a = u.exp() * discounted_hit(offset * 2. + x, toward, rt);
                let b = v.exp() * discounted_hit(rem * 2. + x, toward, rt);
                value += a - b;
                last = a.val().abs() + b.val().abs();
                if last == 0. {
                    break;
                }
            }
        }
        if !last.is_finite() || last >= self.required_convergence {
            return Err(BarrierEngineError::SeriesDidNotConverge);
        }
        Ok(if value.val() < 0. { T::zero() } else { value })
    }
}
