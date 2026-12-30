//! Spread of two same-currency swap indices; each marginal is adjusted to
//! the contractual payment date before the joint-law option is priced.
use crate::{
    CmsError, CmsHagan, CmsLinearTsr, CmsPayoff, CmsSpreadError, CmsSpreadIntegration,
    CmsSpreadLaw, CmsSpreadModel, CmsSpreadPayoff, DatedCapFloorStrike as Strike, DatedCmsCoupon,
    DatedCmsTerms, DatedSwapIndex, DatedSwapIndexMarket, SwaptionVolQuery, SwaptionVolQuote,
};
use ql_ad::Real;
use ql_curves::{CashflowDiscount, SwapValuationDates, YieldTermStructure};
use ql_time::{Date, DayCounter};
use ql_vol::OptionletModel;
use thiserror::Error;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CmsDigitalPayout<T: Real = f64> {
    Cash(T),
    Asset,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CmsDigitalMethod {
    Indicator,
    CentralSpread { width: f64 },
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DatedCmsSpreadPayoff<T: Real = f64> {
    Rate(CmsPayoff<T>),
    /// Standalone digital. A covered digital position also holds the underlying coupon.
    Digital {
        strike: T,
        is_call: bool,
        include_atm: bool,
        payout: CmsDigitalPayout<T>,
        method: CmsDigitalMethod,
    },
}
#[derive(Clone, Copy, Debug)]
pub enum CmsMarginalPricer<'a, T: Real = f64> {
    LinearTsr(CmsLinearTsr<'a, T>),
    Hagan(CmsHagan<'a, T>),
}
#[derive(Clone, Copy, Debug)]
pub struct CmsSpreadPricing<'a, T: Real = f64> {
    pub marginals: [CmsMarginalPricer<'a, T>; 2],
    pub correlation: T,
    pub integration: CmsSpreadIntegration,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CmsSpreadFixing<T: Real = f64> {
    pub index_rate: T,
    pub payment_measure_mean: T,
    /// Absent when there is no remaining fixing variance by the dated market convention.
    pub atm: Option<SwaptionVolQuote<T>>,
    pub total_deviation: T,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DatedCmsSpreadCash<T: Real = f64> {
    pub fixings: Option<[CmsSpreadFixing<T>; 2]>,
    pub underlying_rate: Option<T>,
    pub rate: T,
    pub amount: T,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DatedCmsSpreadValue<T: Real = f64> {
    pub cash: Option<DatedCmsSpreadCash<T>>,
    pub npv: T,
}
#[derive(Debug, Error)]
pub enum DatedCmsSpreadError {
    #[error("incompatible CMS spread index conventions, terms or volatility regimes")]
    Incompatible,
    #[error(transparent)]
    Marginal(#[from] CmsError),
    #[error(transparent)]
    Joint(#[from] CmsSpreadError),
}
#[derive(Clone, Debug)]
pub struct DatedCmsSpreadCoupon<T: Real = f64> {
    units: [DatedCmsCoupon<T>; 2],
    ex: Option<Date>,
    notional: f64,
    weights: [T; 2],
    gearing: T,
    spread: T,
    payoff: DatedCmsSpreadPayoff<T>,
}
type Error = DatedCmsSpreadError;
impl<T: Real> DatedCmsSpreadCoupon<T> {
    /// The caller supplies two indices in the same currency, in signed (+,−) order.
    pub fn new(
        indices: [&DatedSwapIndex; 2],
        weights: [T; 2],
        t: DatedCmsTerms<T, DatedCmsSpreadPayoff<T>>,
    ) -> Result<Self, Error> {
        let [a, b] = indices.map(DatedSwapIndex::terms);
        if a.fixing_days != b.fixing_days
            || a.fixing_calendar != b.fixing_calendar
            || a.fixed_leg_clock != b.fixed_leg_clock
            || a.fixed_leg_tenor != b.fixed_leg_tenor
            || a.fixed_leg_convention != b.fixed_leg_convention
            || !weights.into_iter().all(|x| x.all_lanes_finite())
            || weights[0].val() <= 0.
            || weights[1].val() >= 0.
            || !t.gearing.all_lanes_finite()
            || t.gearing.val() == 0. && t.gearing.has_nonzero_derivative_lanes()
            || !t.spread.all_lanes_finite()
        {
            return Err(Error::Incompatible);
        }
        let unit = DatedCmsTerms {
            start: t.start,
            end: t.end,
            payment: t.payment,
            reference_period: t.reference_period,
            ex_coupon: t.ex_coupon,
            day_counter: t.day_counter,
            fixing_days: t.fixing_days,
            fixing_convention: t.fixing_convention,
            in_arrears: t.in_arrears,
            notional: t.notional,
            gearing: T::one(),
            spread: T::zero(),
            payoff: CmsPayoff::Plain,
        };
        match t.payoff {
            DatedCmsSpreadPayoff::Rate(payoff) => {
                if !payoff.valid() {
                    return Err(Error::Incompatible);
                }
            }
            DatedCmsSpreadPayoff::Digital {
                strike,
                payout,
                method,
                ..
            } => {
                if !strike.all_lanes_finite()
                    || matches!(payout,CmsDigitalPayout::Cash(c) if !c.all_lanes_finite())
                    || matches!(method,CmsDigitalMethod::CentralSpread{width} if !width.is_finite()||width<=0.)
                {
                    return Err(Error::Incompatible);
                }
            }
        }
        Ok(Self {
            units: [
                DatedCmsCoupon::new(indices[0], unit.clone())?,
                DatedCmsCoupon::new(indices[1], unit)?,
            ],
            ex: t.ex_coupon,
            weights,
            gearing: t.gearing,
            spread: t.spread,
            notional: t.notional,
            payoff: t.payoff,
        })
    }
    pub fn fixing_date(&self) -> Date {
        self.units[0].fixing_date()
    }
    pub fn payment_date(&self) -> Date {
        self.units[0].payment_date()
    }

    fn report(
        &self,
        fixings: Option<[CmsSpreadFixing<T>; 2]>,
        underlying_rate: Option<T>,
        rate: T,
    ) -> Result<DatedCmsSpreadCash<T>, Error> {
        let amount = rate * self.units[0].accrual_fraction() * self.notional;
        if !rate.all_lanes_finite()
            || !amount.all_lanes_finite()
            || underlying_rate.is_some_and(|x| !x.all_lanes_finite())
        {
            return Err(CmsError::InvalidValue.into());
        }
        Ok(DatedCmsSpreadCash {
            fixings,
            underlying_rate,
            rate,
            amount,
        })
    }
    fn payoff_with(
        &self,
        mean: T,
        known: bool,
        mut option: impl FnMut(T, bool, bool) -> Result<CmsSpreadPayoff<T>, Error>,
    ) -> Result<T, Error> {
        let mut at = |k: T, call: bool, inc: bool| -> Result<CmsSpreadPayoff<T>, Error> {
            if !known {
                return option(k, call, inc);
            }
            let diff = if call { mean - k } else { k - mean };
            if diff.val() == 0. && diff.has_nonzero_derivative_lanes() {
                return Err(CmsSpreadError::UndefinedRisk.into());
            }
            let pay = diff.val() > 0. || inc && diff.val() == 0.;
            Ok(CmsSpreadPayoff {
                mean,
                option_rate: if diff.val() > 0. { diff } else { T::zero() },
                probability: if pay { T::one() } else { T::zero() },
                asset_digital: if pay { mean } else { T::zero() },
            })
        };
        Ok(match self.payoff {
            DatedCmsSpreadPayoff::Rate(CmsPayoff::Plain) => mean,
            DatedCmsSpreadPayoff::Rate(CmsPayoff::Covered(k) | CmsPayoff::Naked(k)) => {
                let opt = match k {
                    Strike::Cap(k) => at(k, true, false)?.option_rate,
                    Strike::Floor(k) => -at(k, false, false)?.option_rate,
                    Strike::Collar { cap, floor } => {
                        at(cap, true, false)?.option_rate - at(floor, false, false)?.option_rate
                    }
                };
                match self.payoff {
                    DatedCmsSpreadPayoff::Rate(CmsPayoff::Covered(_)) => mean - opt,
                    DatedCmsSpreadPayoff::Rate(CmsPayoff::Naked(Strike::Floor(_))) => -opt,
                    _ => opt,
                }
            }
            DatedCmsSpreadPayoff::Digital {
                strike,
                is_call,
                include_atm,
                payout,
                method,
            } => {
                if let CmsDigitalMethod::CentralSpread { width } = method
                    && !known
                {
                    let (l, h) = (strike - width * 0.5, strike + width * 0.5);
                    if l.val() >= strike.val() || h.val() <= strike.val() {
                        return Err(Error::Incompatible);
                    }
                    // Use the OTM option difference. Subtracting two deep-ITM
                    // premiums can lose the whole finite strike gap.
                    let otm_call = strike.val() >= mean.val();
                    let diff = (at(l, otm_call, false)?.option_rate
                        - at(h, otm_call, false)?.option_rate)
                        / (h - l);
                    let p = match (otm_call, is_call) {
                        (true, true) => diff,
                        (true, false) => T::one() - diff,
                        (false, true) => T::one() + diff,
                        (false, false) => -diff,
                    };
                    match payout {
                        CmsDigitalPayout::Cash(c) => c * p,
                        CmsDigitalPayout::Asset => {
                            let exact = at(strike, is_call, false)?;
                            strike.mul_add(p - exact.probability, exact.asset_digital)
                        }
                    }
                } else {
                    let exact = at(strike, is_call, include_atm)?;
                    match payout {
                        CmsDigitalPayout::Cash(c) => c * exact.probability,
                        CmsDigitalPayout::Asset => exact.asset_digital,
                    }
                }
            }
        })
    }
    pub fn cash(
        &self,
        markets: [&DatedSwapIndexMarket<'_, T>; 2],
        cfg: CmsSpreadPricing<'_, T>,
        mut lookup: impl FnMut(usize, SwaptionVolQuery<T>) -> Result<SwaptionVolQuote<T>, CmsError>,
    ) -> Result<DatedCmsSpreadCash<T>, Error> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let fixed = self.gearing.val() == 0.;
            let linear = match self.payoff {
                DatedCmsSpreadPayoff::Rate(CmsPayoff::Covered(st))
                    if let Some(k) = st.common_strike() =>
                {
                    return self.report(None, fixed.then_some(self.spread), k);
                }
                DatedCmsSpreadPayoff::Rate(CmsPayoff::Naked(st)) => st.common_strike(),
                _ => None,
            };
            if fixed {
                let r = if let Some(k) = linear {
                    self.spread - k
                } else {
                    self.payoff_with(self.spread, true, |_, _, _| Err(Error::Incompatible))?
                };
                return self.report(None, Some(self.spread), r);
            }
            if markets[0].ibor.as_of != markets[1].ibor.as_of {
                return Err(Error::Incompatible);
            }
            let fix = self.fixing_date();
            let mut marginal = |i: usize| -> Result<CmsSpreadFixing<T>, Error> {
                let mut atm = None;
                let mut fetch = |q: SwaptionVolQuery<T>| {
                    let x = lookup(i, q)?;
                    if atm.is_none() && q.strike == q.forward {
                        atm = Some(x)
                    }
                    Ok(x)
                };
                let (c, refd, dc) = match cfg.marginals[i] {
                    CmsMarginalPricer::LinearTsr(p) => (
                        self.units[i].cash(markets[i], p, &mut fetch)?,
                        p.vol_reference,
                        p.vol_clock,
                    ),
                    CmsMarginalPricer::Hagan(p) => (
                        self.units[i].cash_hagan(markets[i], p, &mut fetch)?,
                        p.vol_reference,
                        p.vol_clock,
                    ),
                };
                let total_deviation = atm.map_or(T::zero(), |q| {
                    q.volatility * ql_curves::curve_time(dc, refd, fix).sqrt()
                });
                Ok(CmsSpreadFixing {
                    index_rate: c.index_fixing.ok_or(CmsError::InvalidValue)?,
                    payment_measure_mean: c.adjusted_fixing.ok_or(CmsError::InvalidValue)?,
                    atm,
                    total_deviation,
                })
            };
            let components = [marginal(0)?, marginal(1)?];
            let means = components.map(|x| x.payment_measure_mean);
            let mean = self.gearing.mul_add(
                self.weights[0] * means[0] + self.weights[1] * means[1],
                self.spread,
            );
            if let Some(k) = linear {
                // Cap minus floor is the signed spread minus K. Net the
                // contractual cash before the two index legs round together.
                let one = ql_ad::ScaledJetCoeff::from_f64(1.);
                let net = T::sum_products(&[
                    (one, [self.gearing, self.weights[0], means[0]]),
                    (one, [self.gearing, self.weights[1], means[1]]),
                    (one, [self.spread, T::one(), T::one()]),
                    (-one, [k, T::one(), T::one()]),
                ]);
                return self.report(Some(components), Some(mean), net);
            }
            let known = components.iter().all(|c| c.atm.is_none());
            let rate = self.payoff_with(mean, known, |k, is_call, include_atm| {
                let mut normal = None;
                let mut shifts = [T::zero(); 2];
                let weights = self.weights.map(|w| w * self.gearing);
                for (i, c) in components.iter().enumerate() {
                    if let Some(q) = c.atm {
                        let n = match q.model {
                            OptionletModel::Normal => true,
                            OptionletModel::ShiftedLognormal { shift } => {
                                shifts[i] = shift;
                                false
                            }
                        };
                        if normal.is_some_and(|flag| flag != n) {
                            return Err(Error::Incompatible);
                        }
                        normal = Some(n);
                    }
                }
                let model = if normal == Some(false) {
                    CmsSpreadModel::ShiftedLognormal { shifts }
                } else {
                    CmsSpreadModel::Normal
                };
                let p = CmsSpreadLaw {
                    means,
                    annual_vols: components.map(|c| c.total_deviation),
                    weights,
                    spread: self.spread,
                    expiry: 1.,
                    correlation: cfg.correlation,
                    model,
                }
                .price(k, is_call, include_atm, cfg.integration)?;
                Ok(p)
            })?;
            self.report(Some(components), Some(mean), rate)
        })
    }
    pub fn price<D: YieldTermStructure<T> + ?Sized>(
        &self,
        markets: [&DatedSwapIndexMarket<'_, T>; 2],
        cfg: CmsSpreadPricing<'_, T>,
        discount: &D,
        clock: &DayCounter,
        dates: SwapValuationDates,
        lookup: impl FnMut(usize, SwaptionVolQuery<T>) -> Result<SwaptionVolQuote<T>, CmsError>,
    ) -> Result<DatedCmsSpreadValue<T>, Error> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if !dates.valid(markets[0].ibor.as_of, discount.reference_date()) {
                return Err(CmsError::InvalidDates.into());
            }
            let payment = self.payment_date();
            if !dates.entitled_coupon(payment, self.ex) {
                return Ok(DatedCmsSpreadValue {
                    cash: None,
                    npv: T::zero(),
                });
            }
            let cash = self.cash(markets, cfg, lookup)?;
            let df = CashflowDiscount::new(discount, clock, dates.npv_date)
                .and_then(|d| d.at(payment))
                .map_err(CmsError::from)?;
            let npv = cash.amount * df;
            if !npv.all_lanes_finite() {
                return Err(CmsError::InvalidValue.into());
            }
            Ok(DatedCmsSpreadValue {
                cash: Some(cash),
                npv,
            })
        })
    }
}
