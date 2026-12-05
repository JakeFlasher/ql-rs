//! Dated Floating-Strike and Fixed-Strike Lookback Option Lifecycles
//! (`DatedFloatingLookbackOption`, `DatedFixedLookbackOption`) over [`DatedEquityMarket`],
//! supporting full-period and Heynen–Kat partial-time monitoring windows, realized historical
//! extrema (`realized_min` / `realized_max`), continuous and BGK-discrete monitoring,
//! delayed payment discounting, and generic `T: Real` (`f64`, `Dual`, `Dual2`, `TapeVar`) AD.

use crate::barrier::MonitoringFrequency;
use crate::lookback::{
    price_fixed_lookback_continuous, price_fixed_lookback_discrete,
    price_floating_lookback_continuous, price_floating_lookback_discrete,
};
use crate::partial_lookback_margrabe::{
    ContinuousPartialFixedLookbackSpec, ContinuousPartialFloatingLookbackSpec,
    PartialLookbackMargrabeError, price_continuous_partial_fixed_lookback,
    price_continuous_partial_floating_lookback,
};
use ql_ad::{Real, TapeScope};
use ql_instruments::{DatedEquityMarket, DatedEquityMarketError, OptionType};
use ql_time::Date;
use ql_vol::black76_price;
use thiserror::Error;

/// Errors returned by dated lookback option lifecycles.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum DatedLookbackError {
    #[error("invalid dated lookback terms or market input: {0}")]
    InvalidInput(&'static str),
    #[error("missing realized historical extremum required for seasoned or post-window valuation")]
    MissingRealizedExtremum,
    #[error(transparent)]
    Market(#[from] DatedEquityMarketError),
    #[error(transparent)]
    PartialEngine(#[from] PartialLookbackMargrabeError),
}

/// Realized historical spot extrema observed up to `as_of`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DatedLookbackHistory<T: Real = f64> {
    pub realized_min: Option<T>,
    pub realized_max: Option<T>,
}

impl<T: Real> DatedLookbackHistory<T> {
    pub fn new(realized_min: Option<T>, realized_max: Option<T>) -> Self {
        Self {
            realized_min,
            realized_max,
        }
    }
}

/// Dated floating-strike lookback option lifecycle over [`DatedEquityMarket`].
///
/// - Call pays $(S_{\text{expiry}} - \lambda \cdot M_{\min})^+$ on `payment` ($\lambda \ge 1$).
/// - Put pays $(\lambda \cdot M_{\max} - S_{\text{expiry}})^+$ on `payment` ($0 < \lambda \le 1$).
/// - Optional `monitoring_end` ($t_{\text{end}} \le \text{expiry}$) models a Heynen–Kat partial-time
///   floating lookback; once `as_of >= monitoring_end`, the floating strike locks at
///   $\lambda \cdot M_{\text{realized}}$ and evolves as a dated European vanilla option.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DatedFloatingLookbackOption<T: Real = f64> {
    pub option_type: OptionType,
    pub lambda: T,
    pub monitoring_start: Option<Date>,
    pub monitoring_end: Option<Date>,
    pub monitoring: MonitoringFrequency,
    pub expiry: Date,
    pub payment: Date,
}

impl<T: Real> DatedFloatingLookbackOption<T> {
    pub fn new(
        option_type: OptionType,
        expiry: Date,
        payment: Date,
    ) -> Result<Self, DatedLookbackError> {
        if expiry > payment {
            return Err(DatedLookbackError::InvalidInput(
                "DatedFloatingLookbackOption requires expiry <= payment",
            ));
        }
        Ok(Self {
            option_type,
            lambda: T::one(),
            monitoring_start: None,
            monitoring_end: None,
            monitoring: MonitoringFrequency::Continuous,
            expiry,
            payment,
        })
    }

    pub fn with_lambda(mut self, lambda: T) -> Result<Self, DatedLookbackError> {
        if !lambda.all_lanes_finite()
            || (self.option_type.is_call() && lambda.val() < 1.0)
            || (!self.option_type.is_call() && (lambda.val() <= 0.0 || lambda.val() > 1.0))
        {
            return Err(DatedLookbackError::InvalidInput(
                "invalid fractional multiplier lambda for floating lookback",
            ));
        }
        self.lambda = lambda;
        Ok(self)
    }

    pub fn with_monitoring_window(
        mut self,
        monitoring_start: Option<Date>,
        monitoring_end: Option<Date>,
    ) -> Result<Self, DatedLookbackError> {
        if let Some(end) = monitoring_end
            && end > self.expiry
        {
            return Err(DatedLookbackError::InvalidInput(
                "floating lookback monitoring_end cannot exceed expiry",
            ));
        }
        if let (Some(s), Some(e)) = (monitoring_start, monitoring_end)
            && s > e
        {
            return Err(DatedLookbackError::InvalidInput(
                "floating lookback monitoring_start cannot exceed monitoring_end",
            ));
        }
        if let Some(s) = monitoring_start
            && s > self.expiry
        {
            return Err(DatedLookbackError::InvalidInput(
                "floating lookback monitoring_start cannot exceed expiry",
            ));
        }
        self.monitoring_start = monitoring_start;
        self.monitoring_end = monitoring_end;
        Ok(self)
    }

    pub fn with_monitoring(mut self, monitoring: MonitoringFrequency) -> Self {
        self.monitoring = monitoring;
        self
    }

    /// Price using [`DatedLookbackHistory`] (`realized_min` for calls, `realized_max` for puts).
    pub fn price_with_history(
        &self,
        as_of: Date,
        spot: T,
        history: &DatedLookbackHistory<T>,
        market: &DatedEquityMarket<T>,
    ) -> Result<T, DatedLookbackError> {
        TapeScope::rollback_on_err(|| {
            if let (Some(mn), Some(mx)) = (history.realized_min, history.realized_max)
                && (!mn.all_lanes_finite() || !mx.all_lanes_finite() || mn.val() > mx.val())
            {
                return Err(DatedLookbackError::InvalidInput(
                    "realized_min cannot exceed realized_max",
                ));
            }
            let rel = if self.option_type.is_call() {
                history.realized_min
            } else {
                history.realized_max
            };
            self.price_inner(as_of, spot, rel, market)
        })
    }

    /// Price as of `as_of` with current `spot` and optional realized extremum (`realized_min` for call,
    /// `realized_max` for put).
    pub fn price(
        &self,
        as_of: Date,
        spot: T,
        realized_extremum: Option<T>,
        market: &DatedEquityMarket<T>,
    ) -> Result<T, DatedLookbackError> {
        TapeScope::rollback_on_err(|| self.price_inner(as_of, spot, realized_extremum, market))
    }

    fn price_inner(
        &self,
        as_of: Date,
        spot: T,
        realized_extremum: Option<T>,
        market: &DatedEquityMarket<T>,
    ) -> Result<T, DatedLookbackError> {
        if !spot.all_lanes_finite()
            || !self.lambda.all_lanes_finite()
            || spot.val() <= 0.0
            || self.expiry > self.payment
        {
            return Err(DatedLookbackError::InvalidInput(
                "invalid DatedFloatingLookbackOption spot or dates",
            ));
        }
        if (self.option_type.is_call() && self.lambda.val() < 1.0)
            || (!self.option_type.is_call()
                && (self.lambda.val() <= 0.0 || self.lambda.val() > 1.0))
        {
            return Err(DatedLookbackError::InvalidInput(
                "invalid fractional multiplier lambda for floating lookback",
            ));
        }
        if let Some(m) = realized_extremum
            && (!m.all_lanes_finite() || m.val() <= 0.0)
        {
            return Err(DatedLookbackError::InvalidInput(
                "realized_extremum must be finite and strictly positive",
            ));
        }
        if as_of > self.payment {
            return Ok(T::zero());
        }

        let mon_end = self.monitoring_end.unwrap_or(self.expiry);
        if mon_end > self.expiry {
            return Err(DatedLookbackError::InvalidInput(
                "monitoring_end cannot exceed expiry",
            ));
        }
        if let Some(mon_start) = self.monitoring_start {
            if mon_start > mon_end {
                return Err(DatedLookbackError::InvalidInput(
                    "monitoring_start cannot exceed monitoring_end",
                ));
            }
            if mon_start < as_of && realized_extremum.is_none() {
                return Err(DatedLookbackError::MissingRealizedExtremum);
            }
        }

        let combine_spot = |m_opt: Option<T>| -> T {
            match m_opt {
                Some(m) => {
                    if self.option_type.is_call() {
                        m.min_val(spot)
                    } else {
                        m.max_val(spot)
                    }
                }
                None => spot,
            }
        };

        // Forward-starting floating lookback (`as_of < monitoring_start <= monitoring_end <= expiry`):
        // By martingale scale homogeneity `(S_T - lambda * min_{[t_s, t_e]} S_u)^+ = S_{t_s} (R_T - lambda * min R_u)^+`,
        // discounting `E_{as_of}[(S_{t_s} / S_{as_of}) * V(t_s, S_{as_of})]` cancels `D_r(as_of, t_s)` leaving `D_q(as_of, t_s)`.
        if let Some(mon_start) = self.monitoring_start
            && mon_start > as_of
        {
            let _ = market.risk_free.relative_discount(as_of, mon_start)?;
            let _ = market.variance.variance_increment(as_of, mon_start)?;
            let dq_pre = market.carry.relative_discount(as_of, mon_start)?;
            return Ok(dq_pre * self.price_inner(mon_start, spot, None, market)?);
        }

        // Post-expiry unpaid settlement (`expiry < as_of <= payment`): `spot` is terminal spot S_T.
        if as_of > self.expiry {
            let m_locked = realized_extremum.ok_or(DatedLookbackError::MissingRealizedExtremum)?;
            let df_pay = market.risk_free.relative_discount(as_of, self.payment)?;
            let strike_locked = self.lambda * m_locked;
            let intr = if self.option_type.is_call() {
                (spot - strike_locked).max_val(T::zero())
            } else {
                (strike_locked - spot).max_val(T::zero())
            };
            return Ok(intr * df_pay);
        }

        // At expiry (`as_of == expiry`):
        if as_of == self.expiry {
            let m_final = if self.monitoring_start == Some(self.expiry) {
                spot
            } else if mon_end == self.expiry {
                combine_spot(realized_extremum)
            } else {
                realized_extremum.ok_or(DatedLookbackError::MissingRealizedExtremum)?
            };
            let df_pay = market.risk_free.relative_discount(as_of, self.payment)?;
            let strike_locked = self.lambda * m_final;
            let intr = if self.option_type.is_call() {
                (spot - strike_locked).max_val(T::zero())
            } else {
                (strike_locked - spot).max_val(T::zero())
            };
            return Ok(intr * df_pay);
        }

        // Post-monitoring-window lock-in (`mon_end <= as_of < expiry`):
        // Monitoring has ended, so the strike is fixed at `lambda * eff_extremum` and the
        // residual claim is a dated European vanilla option with delayed payment on `payment`.
        if mon_end <= as_of {
            let m_locked = if mon_end == as_of {
                combine_spot(realized_extremum)
            } else {
                realized_extremum.ok_or(DatedLookbackError::MissingRealizedExtremum)?
            };
            let strike_locked = self.lambda * m_locked;
            let df_pay = market.risk_free.relative_discount(as_of, self.payment)?;
            let df_exp = market.risk_free.relative_discount(as_of, self.expiry)?;
            let df_q = market.carry.relative_discount(as_of, self.expiry)?;
            let var = market.variance.variance_increment(as_of, self.expiry)?;
            let fwd = spot * (df_q / df_exp);
            if var.val() <= 0.0 {
                let intr = if self.option_type.is_call() {
                    (fwd - strike_locked).max_val(T::zero())
                } else {
                    (strike_locked - fwd).max_val(T::zero())
                };
                return Ok(df_pay * intr);
            }
            return Ok(black76_price(
                fwd,
                strike_locked,
                var.sqrt(),
                T::one(),
                df_pay,
                self.option_type.is_call(),
            ));
        }

        // Active lookback monitoring (`as_of < mon_end <= expiry`):
        let eff_ext = combine_spot(realized_extremum);
        let df_delay = market
            .risk_free
            .relative_discount(self.expiry, self.payment)?;
        let rt = -market.risk_free.log_discount_change(as_of, self.expiry)?;
        let qt = -market.carry.log_discount_change(as_of, self.expiry)?;
        let w_tot = market.variance.variance_increment(as_of, self.expiry)?;

        let unit_lambda =
            (self.lambda.val() - 1.0).abs() <= 1e-15 && !self.lambda.has_nonzero_derivative_lanes();
        if (mon_end != self.expiry || !unit_lambda)
            && !matches!(self.monitoring, MonitoringFrequency::Continuous)
        {
            return Err(DatedLookbackError::InvalidInput(
                "partial-time or fractional-lambda floating lookback requires continuous monitoring",
            ));
        }
        if w_tot.val() <= f64::MIN_POSITIVE {
            let df_exp = market.risk_free.relative_discount(as_of, self.expiry)?;
            let df_q = market.carry.relative_discount(as_of, self.expiry)?;
            let fwd_end = spot
                * (market.carry.relative_discount(as_of, mon_end)?
                    / market.risk_free.relative_discount(as_of, mon_end)?);
            let fwd_exp = spot * (df_q / df_exp);
            let m_det = if self.option_type.is_call() {
                eff_ext.min_val(fwd_end)
            } else {
                eff_ext.max_val(fwd_end)
            };
            let intr = if self.option_type.is_call() {
                (fwd_exp - self.lambda * m_det).max_val(T::zero())
            } else {
                (self.lambda * m_det - fwd_exp).max_val(T::zero())
            };
            return Ok(intr * df_exp * df_delay);
        }

        if mon_end == self.expiry && unit_lambda {
            let base = match self.monitoring {
                MonitoringFrequency::Continuous => price_floating_lookback_continuous(
                    spot,
                    eff_ext,
                    rt,
                    qt,
                    w_tot.sqrt(),
                    T::one(),
                    self.option_type,
                ),
                MonitoringFrequency::Discrete { observations } => price_floating_lookback_discrete(
                    spot,
                    eff_ext,
                    rt,
                    qt,
                    w_tot.sqrt(),
                    T::one(),
                    self.option_type,
                    observations,
                ),
            };
            return Ok(base * df_delay);
        }

        let w_end = market.variance.variance_increment(as_of, mon_end)?;
        let t_clock = market
            .variance
            .clock()
            .year_fraction(as_of, self.expiry, None, None)
            .max(1e-8);
        let t_tot = T::from_f64(t_clock);
        let t_1 = t_tot * (w_end / w_tot);

        let base =
            price_continuous_partial_floating_lookback(&ContinuousPartialFloatingLookbackSpec {
                option_type: self.option_type,
                spot,
                minmax: eff_ext,
                lambda: self.lambda,
                lookback_end: t_1,
                expiry: t_tot,
                rate: rt / t_tot,
                div_yield: qt / t_tot,
                vol: (w_tot / t_tot).sqrt(),
            })?;
        Ok(base * df_delay)
    }
}

/// Dated fixed-strike lookback option lifecycle over [`DatedEquityMarket`].
///
/// - Call pays $(M_{\max} - K)^+$ on `payment`.
/// - Put pays $(K - M_{\min})^+$ on `payment`.
/// - Optional future `monitoring_start` ($as\_of < t_{\text{start}} \le \text{expiry}$) models a
///   Heynen–Kat forward-starting partial-time fixed-strike lookback; once `as_of >= monitoring_start`,
///   combines any realized historical extremum (`realized_max` for Call, `realized_min` for Put)
///   with live spot.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DatedFixedLookbackOption<T: Real = f64> {
    pub option_type: OptionType,
    pub strike: T,
    pub monitoring_start: Option<Date>,
    pub monitoring: MonitoringFrequency,
    pub expiry: Date,
    pub payment: Date,
}

impl<T: Real> DatedFixedLookbackOption<T> {
    pub fn new(
        option_type: OptionType,
        strike: T,
        expiry: Date,
        payment: Date,
    ) -> Result<Self, DatedLookbackError> {
        TapeScope::rollback_on_err(|| {
            if !strike.all_lanes_finite()
                || (option_type.is_call() && strike.val() < 0.0)
                || (!option_type.is_call() && strike.val() <= 0.0)
                || expiry > payment
            {
                return Err(DatedLookbackError::InvalidInput(
                    "invalid DatedFixedLookbackOption strike or dates",
                ));
            }
            Ok(Self {
                option_type,
                strike,
                monitoring_start: None,
                monitoring: MonitoringFrequency::Continuous,
                expiry,
                payment,
            })
        })
    }

    pub fn with_monitoring_start(
        mut self,
        monitoring_start: Option<Date>,
    ) -> Result<Self, DatedLookbackError> {
        if let Some(s) = monitoring_start
            && s > self.expiry
        {
            return Err(DatedLookbackError::InvalidInput(
                "fixed lookback monitoring_start cannot exceed expiry",
            ));
        }
        self.monitoring_start = monitoring_start;
        Ok(self)
    }

    pub fn with_monitoring(mut self, monitoring: MonitoringFrequency) -> Self {
        self.monitoring = monitoring;
        self
    }

    /// Price using [`DatedLookbackHistory`] (`realized_max` for calls, `realized_min` for puts).
    pub fn price_with_history(
        &self,
        as_of: Date,
        spot: T,
        history: &DatedLookbackHistory<T>,
        market: &DatedEquityMarket<T>,
    ) -> Result<T, DatedLookbackError> {
        TapeScope::rollback_on_err(|| {
            if let (Some(mn), Some(mx)) = (history.realized_min, history.realized_max)
                && (!mn.all_lanes_finite() || !mx.all_lanes_finite() || mn.val() > mx.val())
            {
                return Err(DatedLookbackError::InvalidInput(
                    "realized_min cannot exceed realized_max",
                ));
            }
            let rel = if self.option_type.is_call() {
                history.realized_max
            } else {
                history.realized_min
            };
            self.price_inner(as_of, spot, rel, market)
        })
    }

    /// Price as of `as_of` with current `spot` and optional realized extremum (`realized_max` for call,
    /// `realized_min` for put).
    pub fn price(
        &self,
        as_of: Date,
        spot: T,
        realized_extremum: Option<T>,
        market: &DatedEquityMarket<T>,
    ) -> Result<T, DatedLookbackError> {
        TapeScope::rollback_on_err(|| self.price_inner(as_of, spot, realized_extremum, market))
    }

    fn price_inner(
        &self,
        as_of: Date,
        spot: T,
        realized_extremum: Option<T>,
        market: &DatedEquityMarket<T>,
    ) -> Result<T, DatedLookbackError> {
        if !spot.all_lanes_finite()
            || !self.strike.all_lanes_finite()
            || spot.val() <= 0.0
            || (self.option_type.is_call() && self.strike.val() < 0.0)
            || (!self.option_type.is_call() && self.strike.val() <= 0.0)
            || self.expiry > self.payment
        {
            return Err(DatedLookbackError::InvalidInput(
                "invalid DatedFixedLookbackOption spot, strike, or dates",
            ));
        }
        if let Some(m) = realized_extremum
            && (!m.all_lanes_finite() || m.val() <= 0.0)
        {
            return Err(DatedLookbackError::InvalidInput(
                "realized_extremum must be finite and strictly positive",
            ));
        }
        if as_of > self.payment {
            return Ok(T::zero());
        }

        let combine_spot = |m_opt: Option<T>| -> T {
            match m_opt {
                Some(m) => {
                    if self.option_type.is_call() {
                        m.max_val(spot)
                    } else {
                        m.min_val(spot)
                    }
                }
                None => spot,
            }
        };

        if as_of > self.expiry {
            let m_locked = realized_extremum.ok_or(DatedLookbackError::MissingRealizedExtremum)?;
            let df_pay = market.risk_free.relative_discount(as_of, self.payment)?;
            let intr = if self.option_type.is_call() {
                (m_locked - self.strike).max_val(T::zero())
            } else {
                (self.strike - m_locked).max_val(T::zero())
            };
            return Ok(intr * df_pay);
        }

        if as_of == self.expiry {
            let m_final = if self.monitoring_start.is_some_and(|s| s < as_of)
                && realized_extremum.is_none()
            {
                return Err(DatedLookbackError::MissingRealizedExtremum);
            } else if self.monitoring_start == Some(self.expiry) {
                spot
            } else {
                combine_spot(realized_extremum)
            };
            let df_pay = market.risk_free.relative_discount(as_of, self.payment)?;
            let intr = if self.option_type.is_call() {
                (m_final - self.strike).max_val(T::zero())
            } else {
                (self.strike - m_final).max_val(T::zero())
            };
            return Ok(intr * df_pay);
        }

        let df_delay = market
            .risk_free
            .relative_discount(self.expiry, self.payment)?;
        let rt = -market.risk_free.log_discount_change(as_of, self.expiry)?;
        let qt = -market.carry.log_discount_change(as_of, self.expiry)?;
        let w_tot = market.variance.variance_increment(as_of, self.expiry)?;

        // Forward-starting partial-time fixed-strike lookback (`as_of < monitoring_start <= expiry`):
        if let Some(mon_start) = self.monitoring_start
            && mon_start > as_of
        {
            if mon_start > self.expiry {
                return Err(DatedLookbackError::InvalidInput(
                    "monitoring_start cannot exceed expiry",
                ));
            }
            if !matches!(self.monitoring, MonitoringFrequency::Continuous) {
                return Err(DatedLookbackError::InvalidInput(
                    "forward-starting partial fixed lookback requires continuous monitoring",
                ));
            }
            if w_tot.val() <= f64::MIN_POSITIVE {
                let df_exp = market.risk_free.relative_discount(as_of, self.expiry)?;
                let df_q = market.carry.relative_discount(as_of, self.expiry)?;
                let fwd_start = spot
                    * (market.carry.relative_discount(as_of, mon_start)?
                        / market.risk_free.relative_discount(as_of, mon_start)?);
                let fwd_exp = spot * (df_q / df_exp);
                let m_det = if self.option_type.is_call() {
                    fwd_start.max_val(fwd_exp)
                } else {
                    fwd_start.min_val(fwd_exp)
                };
                let intr = if self.option_type.is_call() {
                    (m_det - self.strike).max_val(T::zero())
                } else {
                    (self.strike - m_det).max_val(T::zero())
                };
                return Ok(intr * df_exp * df_delay);
            }

            let w_start = market.variance.variance_increment(as_of, mon_start)?;
            let t_clock = market
                .variance
                .clock()
                .year_fraction(as_of, self.expiry, None, None)
                .max(1e-8);
            let t_tot = T::from_f64(t_clock);
            let t_1 = t_tot * (w_start / w_tot);
            let base =
                price_continuous_partial_fixed_lookback(&ContinuousPartialFixedLookbackSpec {
                    option_type: self.option_type,
                    spot,
                    strike: self.strike,
                    lookback_start: t_1,
                    expiry: t_tot,
                    rate: rt / t_tot,
                    div_yield: qt / t_tot,
                    vol: (w_tot / t_tot).sqrt(),
                })?;
            return Ok(base * df_delay);
        }

        // Active monitoring (`monitoring_start.is_none()` or `monitoring_start <= as_of`):
        if self.monitoring_start.is_some_and(|s| s < as_of) && realized_extremum.is_none() {
            return Err(DatedLookbackError::MissingRealizedExtremum);
        }
        let eff_ext = combine_spot(realized_extremum);
        if w_tot.val() <= f64::MIN_POSITIVE {
            let df_pay = market.risk_free.relative_discount(as_of, self.payment)?;
            let dr_mon = market.risk_free.relative_discount(as_of, self.expiry)?;
            let dq_mon = market.carry.relative_discount(as_of, self.expiry)?;
            let fwd_mon_end = spot * (dq_mon / dr_mon);
            let ext_det = if self.option_type.is_call() {
                eff_ext.max_val(fwd_mon_end)
            } else {
                eff_ext.min_val(fwd_mon_end)
            };
            let intr = if self.option_type.is_call() {
                (ext_det - self.strike).max_val(T::zero())
            } else {
                (self.strike - ext_det).max_val(T::zero())
            };
            return Ok(intr * df_pay);
        }

        let base = match self.monitoring {
            MonitoringFrequency::Continuous => price_fixed_lookback_continuous(
                spot,
                eff_ext,
                self.strike,
                rt,
                qt,
                w_tot.sqrt(),
                T::one(),
                self.option_type,
            ),
            MonitoringFrequency::Discrete { observations } => price_fixed_lookback_discrete(
                spot,
                eff_ext,
                self.strike,
                rt,
                qt,
                w_tot.sqrt(),
                T::one(),
                self.option_type,
                observations,
            ),
        };
        Ok(base * df_delay)
    }
}
