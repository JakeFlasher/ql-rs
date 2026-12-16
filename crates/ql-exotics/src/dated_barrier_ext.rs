//! Dated Barrier Option Lifecycles (`DatedBarrierOption`, `DatedDoubleBarrierOption`,
//! `DatedQuantoBarrierOption`) and Extended Analytic Barrier Engines
//! (`SuoWangDoubleBarrierEngine`, `PerturbativeBarrierEngine`,
//! `AnalyticBinaryBarrierEngine`, `AnalyticDoubleBarrierBinaryEngine`)
//! matching QuantLib `156c70ecb`, generic over `T: Real`.

use crate::barrier::{BarrierOptionSpec, MonitoringFrequency, price_barrier_option};
use crate::dated_quanto::QuantoFxQuote;
use crate::digital_american::{exp_power_times_norm_cdf, exp_power_times_norm_cdf_diff};
use crate::double_barrier::DoubleBarrierType;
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

#[inline]
fn dated_vanilla_pv<T: Real>(
    spot: T,
    strike: T,
    option_type: OptionType,
    as_of: Date,
    expiry: Date,
    payment: Date,
    market: &DatedEquityMarket<T>,
) -> Result<T, BarrierEngineError> {
    let df_pay = market.risk_free.relative_discount(as_of, payment)?;
    if as_of == expiry {
        let intr = if option_type.is_call() {
            (spot - strike).max_val(T::zero())
        } else {
            (strike - spot).max_val(T::zero())
        };
        return Ok(df_pay * intr);
    }
    let df_exp = market.risk_free.relative_discount(as_of, expiry)?;
    let df_q = market.carry.relative_discount(as_of, expiry)?;
    let var = market.variance.variance_increment(as_of, expiry)?;
    let fwd = spot * (df_q / df_exp);
    if var.val() <= 0.0 {
        let intr = if option_type.is_call() {
            (fwd - strike).max_val(T::zero())
        } else {
            (strike - fwd).max_val(T::zero())
        };
        return Ok(df_pay * intr);
    }
    Ok(black76_price(
        fwd,
        strike,
        var.sqrt(),
        T::one(),
        df_pay,
        option_type.is_call(),
    ))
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
        TapeScope::rollback_on_err(|| self.price_inner(as_of, spot, already_triggered, market))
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
        if as_of > self.payment {
            return Ok(T::zero());
        }
        if as_of > self.expiry && !already_triggered {
            // Post-expiry, pre-payment: if never triggered before expiry, knock-in pays rebate on `payment`,
            // while knock-out survived to expiry and requires terminal spot (`spot` supplied as expiry fixing).
            let df_pay = market.risk_free.relative_discount(as_of, self.payment)?;
            let is_ki = matches!(self.barrier_type, BarrierType::DownIn | BarrierType::UpIn);
            return if is_ki {
                Ok(self.rebate * df_pay)
            } else {
                let intr = if self.option_type.is_call() {
                    (spot - self.strike).max_val(T::zero())
                } else {
                    (self.strike - spot).max_val(T::zero())
                };
                Ok(intr * df_pay)
            };
        }

        let is_down = matches!(
            self.barrier_type,
            BarrierType::DownIn | BarrierType::DownOut
        );
        let is_knock_in = matches!(self.barrier_type, BarrierType::DownIn | BarrierType::UpIn);
        let breached_now = if is_down {
            spot.val() <= self.barrier.val()
        } else {
            spot.val() >= self.barrier.val()
        };

        if already_triggered || breached_now {
            if is_knock_in {
                if as_of > self.expiry {
                    let df_pay = market.risk_free.relative_discount(as_of, self.payment)?;
                    let intr = if self.option_type.is_call() {
                        (spot - self.strike).max_val(T::zero())
                    } else {
                        (self.strike - spot).max_val(T::zero())
                    };
                    return Ok(intr * df_pay);
                }
                return dated_vanilla_pv(
                    spot,
                    self.strike,
                    self.option_type,
                    as_of,
                    self.expiry,
                    self.payment,
                    market,
                );
            }
            let df_pay = market.risk_free.relative_discount(as_of, self.payment)?;
            return match self.rebate_timing {
                DatedBarrierRebateTiming::AtPayment => Ok(self.rebate * df_pay),
                DatedBarrierRebateTiming::AtHit => {
                    if already_triggered {
                        Ok(self.rebate * df_pay)
                    } else {
                        let df_delay = market
                            .risk_free
                            .relative_discount(self.expiry, self.payment)?;
                        Ok(self.rebate * df_delay)
                    }
                }
            };
        }

        let df_delay = market
            .risk_free
            .relative_discount(self.expiry, self.payment)?;
        if as_of == self.expiry {
            let surv = if is_knock_in {
                self.rebate
            } else if self.option_type.is_call() {
                (spot - self.strike).max_val(T::zero())
            } else {
                (self.strike - spot).max_val(T::zero())
            };
            return Ok(surv * df_delay);
        }

        let rt = -market.risk_free.log_discount_change(as_of, self.expiry)?;
        let qt = -market.carry.log_discount_change(as_of, self.expiry)?;
        let var = market.variance.variance_increment(as_of, self.expiry)?;
        if var.val() <= 0.0 {
            return Err(BarrierEngineError::InvalidInput(
                "positive variance increment required over live barrier life",
            ));
        }
        let vol_eff = var.sqrt();

        // If KO rebate is deferred to payment (`AtPayment`) rather than paid at hit (`AtHit`),
        // separate survival option value (rebate = 0) + deferred one-touch rebate = R * df_pay * P_Q*(hit),
        // where under zero risk-free rate (r_hit = 0, q_hit = -(rt - qt)), hit probability is exact!
        if !is_knock_in
            && self.rebate_timing == DatedBarrierRebateTiming::AtPayment
            && (self.rebate.val() != 0.0 || self.rebate.has_nonzero_derivative_lanes())
        {
            let ko_zero = price_barrier_option(&BarrierOptionSpec {
                option_type: self.option_type,
                barrier_type: self.barrier_type,
                spot,
                strike: self.strike,
                barrier: self.barrier,
                rebate: T::zero(),
                rate: rt,
                div_yield: qt,
                vol: vol_eff,
                expiry: T::one(),
                monitoring: self.monitoring,
            });
            let eff_h = match self.monitoring {
                MonitoringFrequency::Continuous => self.barrier,
                MonitoringFrequency::Discrete { observations } => {
                    crate::barrier::bgk_adjusted_barrier(
                        spot,
                        self.barrier,
                        vol_eff,
                        T::one(),
                        observations,
                    )
                }
            };
            let hit_prob =
                single_barrier_hit_discount_factor(spot, eff_h, is_down, T::zero(), qt - rt, var);
            let df_pay = market.risk_free.relative_discount(as_of, self.payment)?;
            return Ok(ko_zero * df_delay + self.rebate * df_pay * hit_prob);
        }

        let base = price_barrier_option(&BarrierOptionSpec {
            option_type: self.option_type,
            barrier_type: self.barrier_type,
            spot,
            strike: self.strike,
            barrier: self.barrier,
            rebate: self.rebate,
            rate: rt,
            div_yield: qt,
            vol: vol_eff,
            expiry: T::one(),
            monitoring: self.monitoring,
        });
        Ok(base * df_delay)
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
        TapeScope::rollback_on_err(|| self.price_inner(as_of, spot, already_triggered, market))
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
        if as_of > self.payment {
            return Ok(T::zero());
        }
        let is_ki = self.barrier_type == DoubleBarrierType::KnockIn;
        if as_of > self.expiry && !already_triggered {
            let df_pay = market.risk_free.relative_discount(as_of, self.payment)?;
            return if is_ki {
                Ok(self.rebate * df_pay)
            } else {
                let intr = if self.option_type.is_call() {
                    (spot - self.strike).max_val(T::zero())
                } else {
                    (self.strike - spot).max_val(T::zero())
                };
                Ok(intr * df_pay)
            };
        }

        let breached_now =
            spot.val() <= self.barrier_lo.val() || spot.val() >= self.barrier_hi.val();
        if already_triggered || breached_now {
            if is_ki {
                if as_of > self.expiry {
                    let df_pay = market.risk_free.relative_discount(as_of, self.payment)?;
                    let intr = if self.option_type.is_call() {
                        (spot - self.strike).max_val(T::zero())
                    } else {
                        (self.strike - spot).max_val(T::zero())
                    };
                    return Ok(intr * df_pay);
                }
                return dated_vanilla_pv(
                    spot,
                    self.strike,
                    self.option_type,
                    as_of,
                    self.expiry,
                    self.payment,
                    market,
                );
            }
            let df_pay = market.risk_free.relative_discount(as_of, self.payment)?;
            return match self.rebate_timing {
                DatedBarrierRebateTiming::AtPayment => Ok(self.rebate * df_pay),
                DatedBarrierRebateTiming::AtHit => {
                    if already_triggered {
                        Ok(self.rebate * df_pay)
                    } else {
                        let df_delay = market
                            .risk_free
                            .relative_discount(self.expiry, self.payment)?;
                        Ok(self.rebate * df_delay)
                    }
                }
            };
        }

        let df_delay = market
            .risk_free
            .relative_discount(self.expiry, self.payment)?;
        if as_of == self.expiry {
            let surv = if is_ki {
                self.rebate
            } else if self.option_type.is_call() {
                (spot - self.strike).max_val(T::zero())
            } else {
                (self.strike - spot).max_val(T::zero())
            };
            return Ok(surv * df_delay);
        }

        let rt = -market.risk_free.log_discount_change(as_of, self.expiry)?;
        let qt = -market.carry.log_discount_change(as_of, self.expiry)?;
        let var = market.variance.variance_increment(as_of, self.expiry)?;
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

        let has_rebate = self.rebate.val() != 0.0 || self.rebate.has_nonzero_derivative_lanes();
        if !has_rebate {
            return Ok(base_opt * df_delay);
        }

        // Rebate valuation matching `analyticdoublebarrierengine.cpp` lines 36-68:
        let bin_engine = AnalyticDoubleBarrierBinaryEngine::default();
        let rebate_pv = if is_ki {
            // Knock-in rebate paid at expiry if neither barrier is hit (no-touch).
            let no_touch = bin_engine.price_scalar(&DoubleBarrierBinarySpec {
                payoff_type: BinaryBarrierPayoff::CashOrNothing { cash: self.rebate },
                settlement: DoubleBarrierBinarySettlement::KnockOutAtExpiry,
                spot,
                barrier_lo: self.barrier_lo,
                barrier_hi: self.barrier_hi,
                rate: rt,
                div_yield: qt,
                vol: vol_eff,
                expiry: T::one(),
            })?;
            no_touch * df_delay
        } else {
            match self.rebate_timing {
                DatedBarrierRebateTiming::AtHit => {
                    let touch = bin_engine.price_scalar(&DoubleBarrierBinarySpec {
                        payoff_type: BinaryBarrierPayoff::CashOrNothing { cash: self.rebate },
                        settlement: DoubleBarrierBinarySettlement::OneTouchAtHit,
                        spot,
                        barrier_lo: self.barrier_lo,
                        barrier_hi: self.barrier_hi,
                        rate: rt,
                        div_yield: qt,
                        vol: vol_eff,
                        expiry: T::one(),
                    })?;
                    touch * df_delay
                }
                DatedBarrierRebateTiming::AtPayment => {
                    // Deferred hit rebate paid on `payment`: R * df_pay * (1 - P_Q(no-touch)).
                    let hit_at_exp = bin_engine.price_scalar(&DoubleBarrierBinarySpec {
                        payoff_type: BinaryBarrierPayoff::CashOrNothing { cash: self.rebate },
                        settlement: DoubleBarrierBinarySettlement::KnockInAtExpiry,
                        spot,
                        barrier_lo: self.barrier_lo,
                        barrier_hi: self.barrier_hi,
                        rate: rt,
                        div_yield: qt,
                        vol: vol_eff,
                        expiry: T::one(),
                    })?;
                    hit_at_exp * df_delay
                }
            }
        };

        Ok(base_opt * df_delay + rebate_pv)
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
    /// Correlation between foreign equity and FX rate quoted according to `fx_quote`.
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
        TapeScope::rollback_on_err(|| self.price_inner(as_of, spot, already_triggered, market))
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
        if as_of > self.expiry && !already_triggered {
            let is_ki = matches!(self.barrier_type, BarrierType::DownIn | BarrierType::UpIn);
            let unit = if is_ki {
                self.rebate * df_dom_pay
            } else {
                let intr = if self.option_type.is_call() {
                    (spot - self.strike).max_val(T::zero())
                } else {
                    (self.strike - spot).max_val(T::zero())
                };
                intr * df_dom_pay
            };
            return Ok(dom_mult * unit);
        }

        let is_down = matches!(
            self.barrier_type,
            BarrierType::DownIn | BarrierType::DownOut
        );
        let is_ki = matches!(self.barrier_type, BarrierType::DownIn | BarrierType::UpIn);
        let breached_now = if is_down {
            spot.val() <= self.barrier.val()
        } else {
            spot.val() >= self.barrier.val()
        };

        if already_triggered || breached_now {
            if is_ki {
                if as_of >= self.expiry {
                    let intr = if self.option_type.is_call() {
                        (spot - self.strike).max_val(T::zero())
                    } else {
                        (self.strike - spot).max_val(T::zero())
                    };
                    return Ok(dom_mult * intr * df_dom_pay);
                }
                let r_f_t = -market
                    .foreign_risk_free
                    .log_discount_change(as_of, self.expiry)?;
                let q_f_t = -market
                    .foreign_carry
                    .log_discount_change(as_of, self.expiry)?;
                let v_s = market
                    .equity_variance
                    .variance_increment(as_of, self.expiry)?;
                let v_x = market.fx_variance.variance_increment(as_of, self.expiry)?;
                let cov = market.equity_fx_correlation
                    * (v_s * v_x).max_val(T::zero()).sqrt()
                    * quote_sign;
                // Under domestic measure, foreign equity forward is S * exp((r_f - q_f - cov_dom_per_for)*T).
                let fwd_quanto = spot * (r_f_t - q_f_t - cov).exp();
                let unit_pv = if v_s.val() <= 0.0 {
                    let intr = if self.option_type.is_call() {
                        (fwd_quanto - self.strike).max_val(T::zero())
                    } else {
                        (self.strike - fwd_quanto).max_val(T::zero())
                    };
                    df_dom_pay * intr
                } else {
                    black76_price(
                        fwd_quanto,
                        self.strike,
                        v_s.sqrt(),
                        T::one(),
                        df_dom_pay,
                        self.option_type.is_call(),
                    )
                };
                return Ok(dom_mult * unit_pv);
            }
            let unit_reb = match self.rebate_timing {
                DatedBarrierRebateTiming::AtPayment => self.rebate * df_dom_pay,
                DatedBarrierRebateTiming::AtHit => {
                    if already_triggered {
                        self.rebate * df_dom_pay
                    } else {
                        let df_delay = market
                            .domestic_risk_free
                            .relative_discount(self.expiry, self.payment)?;
                        self.rebate * df_delay
                    }
                }
            };
            return Ok(dom_mult * unit_reb);
        }

        let df_delay = market
            .domestic_risk_free
            .relative_discount(self.expiry, self.payment)?;
        if as_of == self.expiry {
            let surv = if is_ki {
                self.rebate
            } else if self.option_type.is_call() {
                (spot - self.strike).max_val(T::zero())
            } else {
                (self.strike - spot).max_val(T::zero())
            };
            return Ok(dom_mult * surv * df_delay);
        }

        // QuantLib `QuantoTermStructure`: q_quanto * T = q_f * T + r_d * T - r_f * T + sign * rho * sqrt(V_S * V_X).
        let r_d_t = -market
            .domestic_risk_free
            .log_discount_change(as_of, self.expiry)?;
        let r_f_t = -market
            .foreign_risk_free
            .log_discount_change(as_of, self.expiry)?;
        let q_f_t = -market
            .foreign_carry
            .log_discount_change(as_of, self.expiry)?;
        let v_s = market
            .equity_variance
            .variance_increment(as_of, self.expiry)?;
        let v_x = market.fx_variance.variance_increment(as_of, self.expiry)?;
        if v_s.val() <= 0.0 || v_x.val() < 0.0 {
            return Err(BarrierEngineError::InvalidInput(
                "quanto barrier requires positive equity variance and non-negative FX variance",
            ));
        }
        let cov = market.equity_fx_correlation * (v_s * v_x).max_val(T::zero()).sqrt() * quote_sign;
        let q_quanto_t = q_f_t + r_d_t - r_f_t + cov;
        let vol_eff = v_s.sqrt();

        if !is_ki
            && self.rebate_timing == DatedBarrierRebateTiming::AtPayment
            && (self.rebate.val() != 0.0 || self.rebate.has_nonzero_derivative_lanes())
        {
            let ko_zero = price_barrier_option(&BarrierOptionSpec {
                option_type: self.option_type,
                barrier_type: self.barrier_type,
                spot,
                strike: self.strike,
                barrier: self.barrier,
                rebate: T::zero(),
                rate: r_d_t,
                div_yield: q_quanto_t,
                vol: vol_eff,
                expiry: T::one(),
                monitoring: self.monitoring,
            });
            let eff_h = match self.monitoring {
                MonitoringFrequency::Continuous => self.barrier,
                MonitoringFrequency::Discrete { observations } => {
                    crate::barrier::bgk_adjusted_barrier(
                        spot,
                        self.barrier,
                        vol_eff,
                        T::one(),
                        observations,
                    )
                }
            };
            let hit_prob = single_barrier_hit_discount_factor(
                spot,
                eff_h,
                is_down,
                T::zero(),
                q_quanto_t - r_d_t,
                v_s,
            );
            return Ok(dom_mult * (ko_zero * df_delay + self.rebate * df_dom_pay * hit_prob));
        }

        let unit = price_barrier_option(&BarrierOptionSpec {
            option_type: self.option_type,
            barrier_type: self.barrier_type,
            spot,
            strike: self.strike,
            barrier: self.barrier,
            rebate: self.rebate,
            rate: r_d_t,
            div_yield: q_quanto_t,
            vol: vol_eff,
            expiry: T::one(),
            monitoring: self.monitoring,
        });
        Ok(dom_mult * unit * df_delay)
    }
}

/// Evaluates $\mathbb{E}^{\mathbb{Q}}[e^{-r T \cdot (\tau / T)} \mathbf{1}_{\{\tau \le T\}}]$ where
/// $r_t = r T$, $q_t = q T$, and $w = \sigma^2 T$ for a single barrier $H$ (`is_down = true` if $H < S$).
fn single_barrier_hit_discount_factor<T: Real>(
    spot: T,
    barrier: T,
    is_down: bool,
    rt: T,
    qt: T,
    w: T,
) -> T {
    let eta = if is_down { 1.0 } else { -1.0 };
    let st = w.sqrt();
    let mu = (rt - qt) / w - 0.5;
    let log_hs = (barrier / spot).ln();
    let disc = mu * mu * w * w + rt * w * 2.0;
    if disc.val() >= 1e-10 * (w * w).val().max(1e-20) {
        let big_l = disc.sqrt();
        let lam = big_l / w;
        let z = (log_hs / st) * eta;
        let lst = (big_l / st) * eta;
        exp_power_times_norm_cdf((mu + lam) * log_hs, z + lst)
            + exp_power_times_norm_cdf((mu - lam) * log_hs, z - lst)
    } else if disc.val() >= -1e-10 * (w * w).val().max(1e-20) {
        // Smooth removable-singularity series around disc == 0 (e.g. rt == 0 && rt - qt == 0.5 * w).
        let d_norm = disc / (w * w);
        let z = (log_hs / st) * eta;
        let mut even = z.norm_cdf();
        let mut source = st * z.norm_pdf() * eta;
        let mut sum = even;
        for m in 0..14 {
            let odd = (log_hs * even + source) / (2 * m + 1) as f64;
            even = log_hs * odd * d_norm / (2 * m + 2) as f64;
            source = -(source * w * d_norm) / (2 * m + 2) as f64;
            sum += even;
        }
        (mu * log_hs).exp() * sum * 2.0
    } else {
        // Negative discriminant (r < -(r - q - 0.5 * sigma^2)^2 / (2 * sigma^2)): Gauss-Legendre Laplace integral.
        let ell_abs = log_hs.abs();
        let kap = -rt - mu * mu * w * 0.5;
        // Integrate hit density f_tau(u) * exp(-rt * u) for u in (0, 1] via substitution s = sqrt(u) in (0, 1]:
        // \int_0^1 (|ell| / sqrt(2*pi*w*u^3)) * exp(mu*ell - ell^2/(2*w*u) + kap*u) du
        // = \int_0^1 (2*|ell| / (sqrt(2*pi*w)*s^2)) * exp(mu*ell - ell^2/(2*w*s^2) + kap*s^2) ds.
        const GL12_X: [f64; 6] = [
            0.125_233_408_511_468_9,
            0.367_831_498_998_180_2,
            0.587_317_954_286_617_4,
            0.769_902_674_194_304_7,
            0.904_117_256_370_474_9,
            0.981_560_634_246_719_2,
        ];
        const GL12_W: [f64; 6] = [
            0.249_147_045_813_402_8,
            0.233_492_536_538_354_8,
            0.203_167_426_723_065_9,
            0.160_078_328_543_346_2,
            0.106_939_325_995_318_4,
            0.047_175_336_386_511_8,
        ];
        let panels = 16usize;
        let inv_p = 1.0 / panels as f64;
        let mut acc = T::zero();
        let pref = ell_abs * (2.0 / SQRT_TWO_PI_F64) / st;
        for p_idx in 0..panels {
            let a = p_idx as f64 * inv_p;
            let b = (p_idx + 1) as f64 * inv_p;
            let mid = 0.5 * (a + b);
            let half = 0.5 * (b - a);
            for k in 0..6 {
                for sign in [-1.0, 1.0] {
                    let s = mid + sign * half * GL12_X[k];
                    let s2 = s * s;
                    let arg = mu * log_hs - (ell_abs * ell_abs) / (w * (2.0 * s2)) + kap * s2;
                    if arg.val() > -740.0 {
                        acc += arg.exp() * (half * GL12_W[k] / s2);
                    }
                }
            }
        }
        pref * acc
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
                        if option_type.is_call() {
                            (spot - strike).max_val(T::zero())
                        } else {
                            (strike - spot).max_val(T::zero())
                        }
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

        let e_end = spec.barrier_lo * (spec.delta1 * spec.expiry).exp();
        let f_end = spec.barrier_hi * (spec.delta2 * spec.expiry).exp();
        if f_end.val() <= e_end.val() {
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

        let is_flat = spec.delta1.val().abs() <= 1e-15
            && spec.delta2.val().abs() <= 1e-15
            && !spec.delta1.has_nonzero_derivative_lanes()
            && !spec.delta2.has_nonzero_derivative_lanes();

        let barrier_out = if is_flat {
            // Exact QuantLib `suowangdoublebarrierengine.cpp` series (`n in -series..series`).
            let k_up = u0.min_val(k);
            let k_down = l0.max_val(k);
            let mu = b - sig2 * 0.5;
            let drift_plus = (sig2 + mu) * t;
            let two_mu_over_sig2 = mu * 2.0 / sig2;
            let log_l_over_h = (l0 / u0).ln();
            let log_h_over_s = (u0 / s).ln();
            let d_fn = |log_x: T| (log_x + drift_plus) / std;

            let mut acc = T::zero();
            for n in -self.series..self.series {
                let nf = n as f64;
                let shift_2n = log_l_over_h * (2.0 * nf);
                let shift_2nm1 = log_l_over_h * (2.0 * nf - 1.0);
                let d1 = d_fn((s / u0).ln() + shift_2n);
                let d2 = d1 - std;
                let g1 = d_fn(log_h_over_s + shift_2nm1);
                let g2 = g1 - std;
                let h1 = d_fn((s / u0).ln() + shift_2nm1);
                let h2 = h1 - std;
                let k1 = d_fn((l0 / s).ln() + shift_2nm1);
                let k2 = k1 - std;
                let d1_down = d_fn((s / k_down).ln() + shift_2n);
                let d2_down = d1_down - std;
                let d1_up = d_fn((s / k_up).ln() + shift_2n);
                let d2_up = d1_up - std;
                let k1_down = d_fn((u0 * u0 / (k_down * s)).ln() + shift_2n);
                let k2_down = k1_down - std;
                let k1_up = d_fn((u0 * u0 / (k_up * s)).ln() + shift_2n);
                let k2_up = k1_up - std;

                let log_w_outer = two_mu_over_sig2 * (log_l_over_h * nf);
                let log_h_over_s_pow = two_mu_over_sig2 * log_h_over_s;

                if spec.option_type.is_call() {
                    let term =
                        df * s * exp_power_times_norm_cdf_diff(log_w_outer + shift_2n, d1_down, d1)
                            - dd * k * exp_power_times_norm_cdf_diff(log_w_outer, d2_down, d2)
                            - df * (u0 * u0 / s)
                                * exp_power_times_norm_cdf_diff(
                                    log_w_outer + shift_2n + log_h_over_s_pow,
                                    k1_down,
                                    k1,
                                )
                            + dd * k
                                * exp_power_times_norm_cdf_diff(
                                    log_w_outer + log_h_over_s_pow,
                                    k2_down,
                                    k2,
                                );
                    acc += term;
                } else {
                    let term = dd * k * exp_power_times_norm_cdf_diff(log_w_outer, h2, d2_up)
                        - df * s * exp_power_times_norm_cdf_diff(log_w_outer + shift_2n, h1, d1_up)
                        - dd * k
                            * exp_power_times_norm_cdf_diff(
                                log_w_outer + log_h_over_s_pow,
                                g2,
                                k2_up,
                            )
                        + df * (u0 * u0 / s)
                            * exp_power_times_norm_cdf_diff(
                                log_w_outer + shift_2n + log_h_over_s_pow,
                                g1,
                                k1_up,
                            );
                    acc += term;
                }
            }
            acc.max_val(T::zero())
        } else {
            // Ikeda & Kunitomo (1992) / Suo & Wang (1997) curved exponential boundary formula
            // L(t) = L0 * exp(delta1 * t), U(t) = U0 * exp(delta2 * t)
            // (in Ikeda-Kunitomo / Haug 2007 p. 158, delta_upper is U's curvature = spec.delta2
            // and delta_lower is L's curvature = spec.delta1):
            let bsig = (b + sig2 * 0.5) * t / std;
            let log_u_over_l = (u0 / l0).ln();
            let log_l_over_s = (l0 / s).ln();
            let d_hi_minus_lo = spec.delta2 - spec.delta1;

            let mut acc1 = T::zero();
            let mut acc2 = T::zero();
            if spec.option_type.is_call() {
                if k.val() < f_end.val() {
                    let bound = k.max_val(e_end);
                    let base_d1 = (s / bound).ln();
                    let base_d2 = (s / f_end).ln();
                    let base_d3 = (l0 * l0 / (bound * s)).ln();
                    let base_d4 = (l0 * l0 / (f_end * s)).ln();
                    for m in -self.series..self.series {
                        // Align unreflected image (nu = -m) and reflected image (nr = m - 1)
                        // term-by-term with the upper-reflected flat Suo-Wang sum (-series..series),
                        // guaranteeing Dual.val == f64 at delta1 = delta2 = 0 for every series >= 1.
                        let nu = -(m as f64);
                        let nr = (m - 1) as f64;
                        let mu1 = (b - spec.delta1 - d_hi_minus_lo * nu) * 2.0 / sig2 + 1.0;
                        let mu2 = d_hi_minus_lo * (2.0 * nu) / sig2;
                        let mu3 = (b - spec.delta1 + d_hi_minus_lo * nr) * 2.0 / sig2 + 1.0;

                        let shift_u = log_u_over_l * (2.0 * nu);
                        let shift_r = log_u_over_l * (2.0 * nr);
                        let d1 = (base_d1 + shift_u) / std + bsig;
                        let d2 = (base_d2 + shift_u) / std + bsig;
                        let d3 = (base_d3 - shift_r) / std + bsig;
                        let d4 = (base_d4 - shift_r) / std + bsig;

                        let log_refl = log_l_over_s - log_u_over_l * nr;
                        let log_w1a = mu1 * (log_u_over_l * nu) + mu2 * log_l_over_s;
                        let log_w1b = mu3 * log_refl;
                        let log_w2a = (mu1 - 2.0) * (log_u_over_l * nu) + mu2 * log_l_over_s;
                        let log_w2b = (mu3 - 2.0) * log_refl;

                        acc1 += exp_power_times_norm_cdf_diff(log_w1a, d1, d2)
                            - exp_power_times_norm_cdf_diff(log_w1b, d3, d4);
                        acc2 += exp_power_times_norm_cdf_diff(log_w2a, d1 - std, d2 - std)
                            - exp_power_times_norm_cdf_diff(log_w2b, d3 - std, d4 - std);
                    }
                }
                (s * df * acc1 - k * dd * acc2).max_val(T::zero())
            } else {
                if k.val() > e_end.val() {
                    let bound = k.min_val(f_end);
                    let base_y1 = (s / e_end).ln();
                    let base_y2 = (s / bound).ln();
                    let base_y3 = (l0 * l0 / (e_end * s)).ln();
                    let base_y4 = (l0 * l0 / (bound * s)).ln();
                    for m in -self.series..self.series {
                        let nu = -(m as f64);
                        let nr = (m - 1) as f64;
                        let mu1 = (b - spec.delta1 - d_hi_minus_lo * nu) * 2.0 / sig2 + 1.0;
                        let mu2 = d_hi_minus_lo * (2.0 * nu) / sig2;
                        let mu3 = (b - spec.delta1 + d_hi_minus_lo * nr) * 2.0 / sig2 + 1.0;

                        let shift_u = log_u_over_l * (2.0 * nu);
                        let shift_r = log_u_over_l * (2.0 * nr);
                        let y1 = (base_y1 + shift_u) / std + bsig;
                        let y2 = (base_y2 + shift_u) / std + bsig;
                        let y3 = (base_y3 - shift_r) / std + bsig;
                        let y4 = (base_y4 - shift_r) / std + bsig;

                        let log_refl = log_l_over_s - log_u_over_l * nr;
                        let log_w1a = (mu1 - 2.0) * (log_u_over_l * nu) + mu2 * log_l_over_s;
                        let log_w1b = (mu3 - 2.0) * log_refl;
                        let log_w2a = mu1 * (log_u_over_l * nu) + mu2 * log_l_over_s;
                        let log_w2b = mu3 * log_refl;

                        acc1 += exp_power_times_norm_cdf_diff(log_w1a, y1 - std, y2 - std)
                            - exp_power_times_norm_cdf_diff(log_w1b, y3 - std, y4 - std);
                        acc2 += exp_power_times_norm_cdf_diff(log_w2a, y1, y2)
                            - exp_power_times_norm_cdf_diff(log_w2b, y3, y4);
                    }
                }
                (k * dd * acc1 - s * df * acc2).max_val(T::zero())
            }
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
            let log_h_over_l = (u0 / l0).ln();
            let log_l_over_h = -log_h_over_l;
            let two_mu_over_sig2 = mu_eff * 2.0 / sig2;
            let log_u_s = (u0 / s).ln();
            let log_l_s = (l0 / s).ln();
            for n in -self.series..self.series {
                let nf = n as f64;
                let shift = log_h_over_l * (2.0 * nf);
                let v1 = (log_u_s + shift - mu_eff * t) / std;
                let v2 = (log_u_s + shift + mu_eff * t) / std;
                let v3 = (-log_l_s + shift - mu_eff * t) / std;
                let v4 = (-log_l_s + shift + mu_eff * t) / std;

                let term_h =
                    exp_power_times_norm_cdf(two_mu_over_sig2 * (log_l_over_h * nf), v1 * sgn)
                        - exp_power_times_norm_cdf(two_mu_over_sig2 * log_u_s, -v2 * sgn);
                let term_l = exp_power_times_norm_cdf(two_mu_over_sig2 * log_l_s, -v3 * sgn)
                    - exp_power_times_norm_cdf(two_mu_over_sig2 * (log_h_over_l * nf), v4 * sgn);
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
        TapeScope::rollback_on_err(|| self.price_scalar_inner(spec))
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
            Ok(pv * df_delay)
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

        let s = spec.spot;
        let h = spec.barrier;
        let is_down = matches!(
            spec.barrier_type,
            BarrierType::DownIn | BarrierType::DownOut
        );
        let is_ki = matches!(spec.barrier_type, BarrierType::DownIn | BarrierType::UpIn);
        let breached = if is_down {
            s.val() <= h.val()
        } else {
            s.val() >= h.val()
        };

        let rt = spec.rate * spec.expiry;
        let qt = spec.div_yield * spec.expiry;
        let w = spec.vol * spec.vol * spec.expiry;
        let df_r = (-rt).exp();
        let df_q = (-qt).exp();

        if spec.settlement == BinaryBarrierSettlement::AtHit {
            if !is_ki {
                return Err(BarrierEngineError::InvalidInput(
                    "AtHit single-barrier digital requires Knock-In (DownIn or UpIn) touch barrier",
                ));
            }
            let payout_at_hit = match spec.payoff_type {
                BinaryBarrierPayoff::CashOrNothing { cash } => cash,
                // On a continuous path hitting H, S_tau == H identically.
                BinaryBarrierPayoff::AssetOrNothing => h,
            };
            if breached {
                return Ok(payout_at_hit);
            }
            if w.val() <= f64::EPSILON {
                if spec.expiry.val() <= 0.0 {
                    return Ok(T::zero());
                }
                let s_t = s * df_q / df_r;
                let hit_det = if is_down {
                    s_t.val() <= h.val()
                } else {
                    s_t.val() >= h.val()
                };
                if !hit_det {
                    return Ok(T::zero());
                }
                let bt = rt - qt;
                let tau_frac = if bt.val().abs() > f64::EPSILON {
                    (h / s).ln() / bt
                } else {
                    T::zero()
                };
                return Ok(payout_at_hit * (-rt * tau_frac).exp());
            }
            return Ok(payout_at_hit * single_barrier_hit_discount_factor(s, h, is_down, rt, qt, w));
        }

        // `AtExpiry` (`analyticbinarybarrierengine.cpp`):
        let euro_digital = || -> T {
            let phi = if spec.option_type.is_call() {
                1.0
            } else {
                -1.0
            };
            if spec.strike.val() <= 0.0 {
                return match (spec.option_type, spec.payoff_type) {
                    (OptionType::Call, BinaryBarrierPayoff::CashOrNothing { cash }) => df_r * cash,
                    (OptionType::Call, BinaryBarrierPayoff::AssetOrNothing) => df_q * s,
                    (OptionType::Put, _) => T::zero(),
                };
            }
            if w.val() < f64::EPSILON {
                let itm = if spec.option_type.is_call() {
                    (s * df_q / df_r).val() > spec.strike.val()
                } else {
                    (s * df_q / df_r).val() < spec.strike.val()
                };
                if !itm {
                    return T::zero();
                }
                return match spec.payoff_type {
                    BinaryBarrierPayoff::CashOrNothing { cash } => df_r * cash,
                    BinaryBarrierPayoff::AssetOrNothing => df_q * s,
                };
            }
            let st = w.sqrt();
            let d2 = ((s / spec.strike).ln() + rt - qt - w * 0.5) / st;
            let d1 = d2 + st;
            match spec.payoff_type {
                BinaryBarrierPayoff::CashOrNothing { cash } => df_r * cash * (d2 * phi).norm_cdf(),
                BinaryBarrierPayoff::AssetOrNothing => df_q * s * (d1 * phi).norm_cdf(),
            }
        };

        if breached {
            return Ok(if is_ki { euro_digital() } else { T::zero() });
        }

        if w.val() < f64::EPSILON {
            let s_t = s * df_q / df_r;
            let hit_det = if is_down {
                s.val().min(s_t.val()) <= h.val()
            } else {
                s.val().max(s_t.val()) >= h.val()
            };
            return Ok(if is_ki == hit_det {
                euro_digital()
            } else {
                T::zero()
            });
        }

        let x = spec.strike.max_val(T::from_f64(f64::MIN_POSITIVE));
        let eta = if is_down { 1.0 } else { -1.0 };
        let phi = if spec.option_type.is_call() {
            1.0
        } else {
            -1.0
        };

        let (mu, k_scale) = match spec.payoff_type {
            BinaryBarrierPayoff::CashOrNothing { cash } => ((rt - qt) / w - 0.5, df_r * cash),
            BinaryBarrierPayoff::AssetOrNothing => ((rt - qt) / w + 0.5, df_q * s),
        };

        let log_s_x = (s / x).ln();
        let log_s_h = (s / h).ln();
        let log_h_s = -log_s_h;
        let log_h2_sx = (h * h / (s * x)).ln();

        let st = w.sqrt();
        let x1 = (log_s_x / st + mu * st) * phi;
        let x2 = (log_s_h / st + mu * st) * phi;
        let y1 = (log_h2_sx / st + mu * st) * eta;
        let y2 = (log_h_s / st + mu * st) * eta;
        let two_mu_log_hs = mu * 2.0 * log_h_s;
        let (cum_x1, cum_x2, refl_y1, refl_y2) = (
            x1.norm_cdf(),
            x2.norm_cdf(),
            exp_power_times_norm_cdf(two_mu_log_hs, y1),
            exp_power_times_norm_cdf(two_mu_log_hs, y2),
        );

        let strike_ge_barrier = spec.strike.val() >= h.val();
        let alpha = match (
            spec.barrier_type,
            spec.option_type.is_call(),
            strike_ge_barrier,
        ) {
            (BarrierType::DownIn, true, true) => refl_y1,
            (BarrierType::DownIn, true, false) => cum_x1 - cum_x2 + refl_y2,
            (BarrierType::DownIn, false, true) => cum_x2 - refl_y1 + refl_y2,
            (BarrierType::DownIn, false, false) => cum_x1,

            (BarrierType::UpIn, true, true) => cum_x1,
            (BarrierType::UpIn, true, false) => cum_x2 - refl_y1 + refl_y2,
            (BarrierType::UpIn, false, true) => cum_x1 - cum_x2 + refl_y2,
            (BarrierType::UpIn, false, false) => refl_y1,

            (BarrierType::DownOut, true, true) => cum_x1 - refl_y1,
            (BarrierType::DownOut, true, false) => cum_x2 - refl_y2,
            (BarrierType::DownOut, false, true) => cum_x1 - cum_x2 + refl_y1 - refl_y2,
            (BarrierType::DownOut, false, false) => T::zero(),

            (BarrierType::UpOut, true, true) => T::zero(),
            (BarrierType::UpOut, true, false) => cum_x1 - cum_x2 + refl_y1 - refl_y2,
            (BarrierType::UpOut, false, true) => cum_x2 - refl_y2,
            (BarrierType::UpOut, false, false) => cum_x1 - refl_y1,
        };

        Ok((k_scale * alpha).max_val(T::zero()))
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
        TapeScope::rollback_on_err(|| self.price_scalar_inner(spec))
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
            Ok(pv * df_delay)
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
        if ![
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
        let variance = spec.vol * spec.vol * spec.expiry;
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

        let sigmaq = spec.vol * spec.vol;
        let b = spec.rate - spec.div_yield;
        let two_b_over_s2 = b * 2.0 / sigmaq;
        let alpha = -(two_b_over_s2 - 1.0) * 0.5;
        let beta = -(two_b_over_s2 - 1.0) * (two_b_over_s2 - 1.0) * 0.25 - spec.rate * 2.0 / sigmaq;
        let z = (u / l).ln();

        match spec.settlement {
            DoubleBarrierBinarySettlement::KnockOutAtExpiry
            | DoubleBarrierBinarySettlement::KnockInAtExpiry => {
                // Share-measure transformation handles AssetOrNothing at expiry with alpha_eff = alpha - 1!
                let (alpha_eff, weight_lo, weight_hi, full_pv) = match spec.payoff_type {
                    BinaryBarrierPayoff::CashOrNothing { cash } => (alpha, cash, cash, cash * df_r),
                    BinaryBarrierPayoff::AssetOrNothing => (alpha - 1.0, l, u, s * df_q),
                };
                let lo_a = weight_lo * (s / l).pow(alpha);
                let hi_a = weight_hi * (s / u).pow(alpha);
                let common = T::from_f64(2.0 * PI_F64) / (z * z);
                let log_s_l = (s / l).ln();

                let mut tot = T::zero();
                let mut last_term = T::zero();
                for i in 1..self.max_iteration_expiry {
                    let i_f = i as f64;
                    let k_pi_z = T::from_f64(i_f * PI_F64) / z;
                    let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
                    let term1 = (lo_a - hi_a * sign) / (alpha_eff * alpha_eff + k_pi_z * k_pi_z);
                    let term2 = (k_pi_z * log_s_l).sin();
                    let term3 = (-(k_pi_z * k_pi_z - beta) * variance * 0.5).exp();
                    last_term = common * i_f * term1 * term2 * term3;
                    tot += last_term;
                }
                if last_term.val().abs() >= self.required_convergence {
                    return Err(BarrierEngineError::SeriesDidNotConverge);
                }
                let ko = tot.max_val(T::zero());
                if spec.settlement == DoubleBarrierBinarySettlement::KnockOutAtExpiry {
                    Ok(ko)
                } else {
                    Ok((full_pv - ko).max_val(T::zero()))
                }
            }
            DoubleBarrierBinarySettlement::KikoAtHit => {
                let cash_hit = match spec.payoff_type {
                    BinaryBarrierPayoff::CashOrNothing { cash } => cash,
                    BinaryBarrierPayoff::AssetOrNothing => l,
                };
                self.kiko_series(s, l, u, alpha, beta, variance, cash_hit)
            }
            DoubleBarrierBinarySettlement::KokiAtHit => {
                let cash_hit = match spec.payoff_type {
                    BinaryBarrierPayoff::CashOrNothing { cash } => cash,
                    BinaryBarrierPayoff::AssetOrNothing => u,
                };
                // Matching line 142 of `analyticdoublebarrierbinaryengine.cpp`: swap `barrier_lo` and `barrier_hi`.
                self.kiko_series(s, u, l, alpha, beta, variance, cash_hit)
            }
            DoubleBarrierBinarySettlement::OneTouchAtHit => {
                let (c_lo, c_hi) = match spec.payoff_type {
                    BinaryBarrierPayoff::CashOrNothing { cash } => (cash, cash),
                    BinaryBarrierPayoff::AssetOrNothing => (l, u),
                };
                let kiko = self.kiko_series(s, l, u, alpha, beta, variance, c_lo)?;
                let koki = self.kiko_series(s, u, l, alpha, beta, variance, c_hi)?;
                Ok(kiko + koki)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn kiko_series<T: Real>(
        &self,
        spot: T,
        b_in: T,
        b_out: T,
        alpha: T,
        beta: T,
        variance: T,
        cash: T,
    ) -> Result<T, BarrierEngineError> {
        let z = (b_out / b_in).ln();
        let log_s_in = (spot / b_in).ln();
        let mut tot = T::zero();
        let mut last_term = T::zero();
        let scale_outer = cash * (spot / b_in).pow(alpha);

        for i in 1..self.max_iteration_kiko {
            let i_f = i as f64;
            let k_pi_z = T::from_f64(i_f * PI_F64) / z;
            let k2 = k_pi_z * k_pi_z;
            let factor = k2 - beta;
            let half_var = variance * 0.5;
            let fv_half = factor * half_var;
            let one_m_exp_over_factor = if fv_half.val().abs() < 1e-6 {
                half_var
                    * (T::one()
                        - fv_half
                            * (T::from_f64(0.5)
                                - fv_half
                                    * (T::from_f64(1.0 / 6.0)
                                        - fv_half * (T::from_f64(1.0 / 24.0) - fv_half / 120.0))))
            } else {
                -((-fv_half).exp_m1()) / factor
            };
            let term1 = -T::one() + k2 * one_m_exp_over_factor;
            let term2 = (k_pi_z * log_s_in).sin();
            last_term = term1 * term2 * (2.0 / (i_f * PI_F64));
            tot += last_term;
        }
        if (last_term * scale_outer).val().abs() >= self.required_convergence {
            return Err(BarrierEngineError::SeriesDidNotConverge);
        }
        tot += T::one() - log_s_in / z;
        Ok((tot * scale_outer).max_val(T::zero()))
    }
}
