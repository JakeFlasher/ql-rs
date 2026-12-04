//! Discrete fixed- and floating-strike geometric Asians on a price index.
use crate::dated_heston_forward_start::log_ratio;
use crate::{DatedForwardStartError, HestonEquityMarket, dated_heston_forward_start::per_unit};
use ql_instruments::{DatedEquityIndex, EquityFixings, EquityReturnType, OptionType};
use ql_models::{
    ForwardStartError, ForwardStartIntegration, GeometricHestonAsian, GeometricHestonAverageStrike,
};
use ql_time::Date;

#[derive(Clone, Debug)]
pub struct DatedGeometricHestonAsian {
    index: DatedEquityIndex,
    fixings: Vec<Date>,
    exercise: Date,
    payment: Date,
    payoff: Payoff,
    notional: f64,
    side: OptionType,
}

#[derive(Clone, Copy, Debug)]
enum Payoff {
    Fixed(f64),
    Floating(f64),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DatedAsianValue {
    pub price: f64,
    /// Expected geometric average per share, absent when settled or the payoff ignores it.
    pub expected_average: Option<f64>,
    pub estimated_error: f64,
    pub evaluations: usize,
}

impl DatedGeometricHestonAsian {
    /// Each fixing entry carries one equal weight; repeating a date gives it
    /// integer multiplicity. Averaging may finish before exercise or payment.
    pub fn new(
        index: DatedEquityIndex,
        fixings: Vec<Date>,
        exercise: Date,
        payment: Date,
        strike: f64,
        notional: f64,
        side: OptionType,
    ) -> Result<Self, DatedForwardStartError> {
        Self::with_payoff(
            index,
            fixings,
            exercise,
            payment,
            Payoff::Fixed(strike),
            notional,
            side,
        )
    }
    fn with_payoff(
        index: DatedEquityIndex,
        fixings: Vec<Date>,
        exercise: Date,
        payment: Date,
        payoff: Payoff,
        notional: f64,
        side: OptionType,
    ) -> Result<Self, DatedForwardStartError> {
        if index.return_type() != EquityReturnType::Price
            || fixings.is_empty()
            || fixings.windows(2).any(|p| p[0] > p[1])
            || fixings[fixings.len() - 1] > exercise
            || exercise > payment
            || fixings.iter().any(|d| !index.is_valid_fixing_date(*d))
            || !match payoff {
                Payoff::Fixed(k) => k.is_finite() && k > 0.,
                Payoff::Floating(k) => {
                    k.is_finite() && k >= 0. && index.is_valid_fixing_date(exercise)
                }
            }
            || !(notional > 0. && notional.is_finite())
        {
            return Err(DatedForwardStartError::InvalidTerms);
        }
        Ok(Self {
            index,
            fixings,
            exercise,
            payment,
            payoff,
            notional,
            side,
        })
    }
    /// Call pays (terminal index − multiplier × geometric average)⁺ on the
    /// payment date; the terminal observation is independent of the fixing list.
    pub fn new_average_strike(
        index: DatedEquityIndex,
        fixings: Vec<Date>,
        exercise: Date,
        payment: Date,
        multiplier: f64,
        notional: f64,
        side: OptionType,
    ) -> Result<Self, DatedForwardStartError> {
        Self::with_payoff(
            index,
            fixings,
            exercise,
            payment,
            Payoff::Floating(multiplier),
            notional,
            side,
        )
    }
    pub fn price(
        &self,
        t: Date,
        market: &HestonEquityMarket<'_>,
        history: &EquityFixings,
        include_payment_today: bool,
        integration: ForwardStartIntegration,
    ) -> Result<DatedAsianValue, DatedForwardStartError> {
        if t > self.payment || (t == self.payment && !include_payment_today) {
            return Ok(DatedAsianValue {
                price: 0.,
                expected_average: None,
                estimated_error: 0.,
                evaluations: 0,
            });
        }
        if history.index() != &self.index {
            return Err(DatedForwardStartError::InvalidTerms);
        }
        if matches!(self.payoff, Payoff::Floating(0.)) {
            let price = if !self.side.is_call() {
                0.
            } else {
                let terminal = if self.exercise <= t {
                    market.observation(t, self.exercise, history)?
                } else {
                    if !(market.spot > 0. && market.spot.is_finite()) {
                        return Err(DatedForwardStartError::InvalidTerms);
                    }
                    market.spot
                        * (market.dividends.relative_discount(t, self.exercise)?
                            / market.funding.relative_discount(t, self.exercise)?)
                };
                self.notional
                    * (terminal
                        * if self.payment == t {
                            1.
                        } else {
                            market.funding.relative_discount(t, self.payment)?
                        })
            };
            if !price.is_finite() {
                return Err(ForwardStartError::Numerical.into());
            }
            return Ok(DatedAsianValue {
                price,
                expected_average: None,
                estimated_error: 0.,
                evaluations: 0,
            });
        }
        let known = self.fixings.partition_point(|&d| d <= t);
        let anchor = match self.payoff {
            Payoff::Fixed(k) => k,
            Payoff::Floating(_) if self.exercise <= t => {
                market.observation(t, self.exercise, history)?
            }
            Payoff::Floating(_) if market.spot.is_finite() && market.spot > 0. => market.spot,
            _ => return Err(DatedForwardStartError::InvalidTerms),
        };
        let mut sum = 0.;
        let mut rem = 0.;
        // Normalize to strike before averaging. A product of perfectly ordinary
        // fixings can overflow, and log(S)−log(K) loses a nearly ATM fixing.
        for &d in &self.fixings[..known] {
            let s = market.observation(t, d, history)?;
            let l = log_ratio(s, anchor);
            let next = sum + l;
            rem += if sum.abs() >= l.abs() {
                (sum - next) + l
            } else {
                (l - next) + sum
            };
            sum = next;
        }
        let log_sum = sum + rem;
        let df = if t == self.payment {
            1.
        } else {
            market.funding.relative_discount(t, self.payment)?
        };
        if known == self.fixings.len()
            && (matches!(self.payoff, Payoff::Fixed(_)) || t >= self.exercise)
        {
            let mean_log = log_sum / known as f64;
            let average = if mean_log.abs() < 0.5 {
                anchor.mul_add(mean_log.exp_m1(), anchor)
            } else {
                (anchor.ln() + mean_log).exp()
            };
            let diff = match self.payoff {
                Payoff::Fixed(_) if mean_log.abs() < 0.5 => anchor * mean_log.exp_m1(),
                Payoff::Fixed(_) => average - anchor,
                Payoff::Floating(k) if mean_log.abs() < 0.5 => {
                    anchor * (-k).mul_add(mean_log.exp_m1(), 1. - k)
                }
                Payoff::Floating(k) => (-k).mul_add(average, anchor),
            };
            let price =
                (if self.side.is_call() { diff } else { -diff }).max(0.) * df * self.notional;
            if !price.is_finite() || !(average.is_finite() && average > 0.) {
                return Err(ForwardStartError::Numerical.into());
            }
            return Ok(DatedAsianValue {
                price,
                expected_average: Some(average),
                estimated_error: 0.,
                evaluations: 0,
            });
        }
        if !(market.spot.is_finite() && market.spot > 0.) {
            return Err(DatedForwardStartError::InvalidTerms);
        }
        let years = |d| market.model_clock.year_fraction(t, d, None, None);
        let remaining = &self.fixings[known..];
        let mut fixing_times = Vec::with_capacity(remaining.len());
        let mut carries = Vec::with_capacity(remaining.len());
        let log_spot_strike = log_ratio(market.spot, anchor);
        for &d in remaining {
            let time = years(d);
            if !time.is_finite() || time <= 0. {
                return Err(DatedForwardStartError::InvalidTerms);
            }
            fixing_times.push(time);
            carries.push(
                log_spot_strike
                    + log_ratio(
                        market.dividends.relative_discount(t, d)?,
                        market.funding.relative_discount(t, d)?,
                    ),
            );
        }
        let scale = anchor * self.notional;
        let cfg = per_unit(integration, scale)?;
        let expiry_time = years(self.exercise);
        let payment_time = years(self.payment);
        let discount_expiry = market.funding.relative_discount(t, self.exercise)?;
        let call = self.side.is_call();
        let v = match self.payoff {
            Payoff::Fixed(_) => GeometricHestonAsian {
                // Fixing forwards and observed log levels are already in strike units.
                spot: 1.,
                strike: 1.,
                expiry_time,
                payment_time,
                discount_expiry,
                discount_payment: df,
                observed_count: known,
                observed_log_sum: log_sum,
                fixing_times: &fixing_times,
                fixing_log_carries: &carries,
            }
            .price(&market.params, call, cfg)?,
            Payoff::Floating(multiplier) => GeometricHestonAverageStrike {
                spot: 1.,
                multiplier,
                terminal_log_carry: log_ratio(
                    market.dividends.relative_discount(t, self.exercise)?,
                    discount_expiry,
                ),
                expiry_time,
                payment_time,
                discount_expiry,
                discount_payment: df,
                observed_count: known,
                observed_log_sum: log_sum,
                fixing_times: &fixing_times,
                fixing_log_carries: &carries,
            }
            .price(&market.params, call, cfg)?,
        };
        let (price, mean, err) = (
            v.price * scale,
            v.mean_average * anchor,
            v.estimated_error * scale,
        );
        if !(price.is_finite() && mean.is_finite() && err.is_finite()) {
            return Err(ForwardStartError::Numerical.into());
        }
        if err
            > integration
                .rel_tolerance
                .mul_add(price.abs(), integration.abs_tolerance)
        {
            return Err(ForwardStartError::NoConvergence.into());
        }
        Ok(DatedAsianValue {
            price,
            expected_average: Some(mean),
            estimated_error: err,
            evaluations: v.evaluations,
        })
    }
}
