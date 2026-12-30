//! Delivered cashflows at each live decision, before choosing a rate model.
use super::{DatedHwSwaption, DatedHwSwaptionError as Error};
use ql_ad::Real;
use ql_curves::{CashflowDiscount, YieldTermStructure, forecast_log_growth};
use ql_instruments::{IndexMarket, SwapType};
use ql_time::{Date, DayCounter};

pub(crate) fn acquired_coupon(c: &ql_instruments::IborCoupon, effective: Date) -> bool {
    c.accrual_start() >= effective
        && ql_curves::SwapValuationDates::at(effective)
            .entitled_coupon(c.payment_date(), c.ex_coupon_date())
}

pub(crate) struct ResolvedExerciseSet<T> {
    pub terminal_time: f64,
    pub terminal_df: T,
    pub rights: Vec<ExerciseEvents<T>>,
}
pub(crate) struct ExerciseEvents<T> {
    pub time: f64,
    pub flows: Vec<ExerciseFlow<T>>,
    pub(super) memory_time: Option<f64>,
}
pub(crate) struct ExerciseFlow<T> {
    pub payment: f64,
    pub discount: T,
    /// Signed non-index cash on this payment date, including known rates.
    pub amount: T,
    pub forecast: Option<ForecastEvent<T>>,
}
pub(crate) struct ForecastEvent<T> {
    pub fixing: f64,
    pub value: f64,
    pub end: f64,
    pub log_growth: T,
    /// Signed coefficient multiplying exp(log deposit growth at fixing) − 1.
    pub multiplier: T,
}

#[derive(Clone, Copy, PartialEq)]
pub(super) enum Fixings {
    Markov,
    Deterministic,
    SingleMemory,
}

impl<T: Real> DatedHwSwaption<T> {
    pub(crate) fn resolve_events<
        F: YieldTermStructure<T> + ?Sized,
        D: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        market: &IndexMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
        model_clock: &DayCounter,
    ) -> Result<Option<ResolvedExerciseSet<T>>, Error> {
        self.events_for_model(
            market,
            discount,
            discount_clock,
            model_clock,
            Fixings::Markov,
        )
    }
    pub(super) fn events_for_model<
        F: YieldTermStructure<T> + ?Sized,
        D: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        market: &IndexMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
        model_clock: &DayCounter,
        policy: Fixings,
    ) -> Result<Option<ResolvedExerciseSet<T>>, Error> {
        let live = &self.rights[self.rights.partition_point(|r| r.notice < market.as_of)..];
        if live.is_empty() {
            return Ok(None);
        }
        let time = |d: Date| {
            let t = ql_curves::curve_time(model_clock, market.as_of, d);
            if d < market.as_of || !t.is_finite() || t < 0. {
                Err(Error::InvalidClock)
            } else {
                Ok(t)
            }
        };
        let mut ds = None;
        let mut df = |date| -> Result<T, Error> {
            let d = match &mut ds {
                Some(d) => d,
                None => ds.insert(CashflowDiscount::new(
                    discount,
                    discount_clock,
                    market.as_of,
                )?),
            };
            Ok(d.at(date)?)
        };
        let nonzero = |v: T| v.val() != 0. || v.has_nonzero_derivative_lanes();
        let mut terminal = market.as_of;
        let notional = self.swap.notional()
            * if self.swap.side() == SwapType::Payer {
                1.
            } else {
                -1.
            };
        let mut rights = Vec::with_capacity(live.len());
        let mut prior_time = 0.;
        let mut prior_notice = None;
        for r in live {
            let t = time(r.notice)?;
            if t < prior_time {
                return Err(Error::InvalidClock);
            }
            let mut remembered = None;
            let mut flows = vec![];
            for p in self
                .swap
                .fixed_leg()
                .iter()
                .filter(|p| p.accrual_start >= r.effective && p.payment_date > r.effective)
            {
                let amount = self.fixed_rate * (-notional * p.fraction);
                if !nonzero(amount) {
                    continue;
                }
                let payment = time(p.payment_date)?;
                if payment < t {
                    return Err(Error::InvalidClock);
                }
                terminal = terminal.max(p.payment_date);
                flows.push(ExerciseFlow {
                    payment,
                    discount: df(p.payment_date)?,
                    amount,
                    forecast: None,
                });
            }
            for c in self
                .swap
                .floating_leg()
                .iter()
                .filter(|c| acquired_coupon(c, r.effective))
            {
                let pay = c.payment_date();
                let payment = time(pay)?;
                if payment < t {
                    return Err(Error::InvalidClock);
                }
                let scale = notional * c.accrual_fraction();
                let mut amount = self.spread * scale;
                let mut forecast = None;
                if self.gearing.val() != 0. || self.gearing.has_nonzero_derivative_lanes() {
                    let fix = c.fixing_date();
                    match c.index().historical_fixing(
                        fix,
                        market.as_of,
                        market.policy,
                        market.history,
                    )? {
                        Some(x) => amount += (self.gearing * x) * scale,
                        None => {
                            if fix < r.notice && (policy == Fixings::Markov || fix < market.as_of) {
                                return Err(Error::UnresolvedBeforeNotice(fix, r.notice));
                            }
                            let (s, e) = (c.fixing_value_date(), c.fixing_end_date());
                            if fix > pay || fix > s || s >= e {
                                return Err(Error::InvalidTerms);
                            }
                            let tau = c.index().day_counter().year_fraction(s, e, None, None);
                            if !tau.is_finite() || tau <= 0. {
                                return Err(Error::InvalidTerms);
                            }
                            let log_growth =
                                forecast_log_growth(s, e, market.forward, market.curve_clock)?;
                            let multiplier = self.gearing * (scale / tau);
                            if policy == Fixings::Deterministic {
                                // Future deposit outcomes coincide with their current
                                // projections; no stochastic past fixing enters the notice.
                                amount += multiplier * log_growth.exp_m1();
                            } else {
                                terminal = terminal.max(e);
                                let (fixing, value, end) = (time(fix)?, time(s)?, time(e)?);
                                if (fix >= r.notice && fixing < t)
                                    || value < fixing
                                    || payment < fixing
                                    || end < value
                                {
                                    return Err(Error::InvalidClock);
                                }
                                if policy == Fixings::SingleMemory && fix < r.notice {
                                    if prior_notice.is_some_and(|d| fix < d)
                                        || remembered.is_some_and(|(d, _)| d != fix)
                                    {
                                        return Err(Error::OverlappingMemory);
                                    }
                                    if fixing < prior_time || fixing > t {
                                        return Err(Error::InvalidClock);
                                    }
                                    // A stored official print cannot have the shortened term of an at-par stub.
                                    if c.index().value_date(fix)? != s
                                        || c.fixing_maturity_date() != e
                                    {
                                        return Err(Error::NonIndexMemory);
                                    }
                                    if market.policy.basis
                                        == ql_curves::FixingBasis::PublicationDate
                                        && c.index().publication_date(fix)? > r.notice
                                    {
                                        return Err(Error::UnresolvedBeforeNotice(fix, r.notice));
                                    }
                                    remembered = Some((fix, fixing));
                                }
                                forecast = Some(ForecastEvent {
                                    fixing,
                                    value,
                                    end,
                                    log_growth,
                                    multiplier,
                                });
                            }
                        }
                    }
                }
                if !nonzero(amount) && forecast.is_none() {
                    continue;
                }
                terminal = terminal.max(pay);
                flows.push(ExerciseFlow {
                    payment,
                    discount: df(pay)?,
                    amount,
                    forecast,
                });
            }
            if !flows.is_empty() {
                rights.push(ExerciseEvents {
                    time: t,
                    flows,
                    memory_time: remembered.map(|(_, t)| t),
                });
                prior_time = t;
                prior_notice = Some(r.notice);
            }
        }
        if rights.is_empty() {
            return Ok(None);
        }
        let terminal_time = time(terminal)?;
        if rights.iter().any(|r| {
            r.time > terminal_time
                || r.flows.iter().any(|f| {
                    f.payment > terminal_time
                        || f.forecast.as_ref().is_some_and(|v| v.end > terminal_time)
                })
        }) {
            return Err(Error::InvalidClock);
        }
        Ok(Some(ResolvedExerciseSet {
            terminal_time,
            terminal_df: df(terminal)?,
            rights,
        }))
    }
}
