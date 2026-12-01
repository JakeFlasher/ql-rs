//! Two-floating-leg (`DatedFloatFloatSwap` & `DatedFloatFloatSwaption`) Bermudan/European
//! swaptions under [`DatedGsrModel`], supporting capped/floored IBOR, CMS, and CMS-spread legs
//! with multi-curve projection and discounting (`Gaussian1dFloatFloatSwaptionEngine`).

use super::grid::{
    GsrGridIntegration, GsrSwaptionGrid, UniformLagrangeSpline, rollback_expectation_at,
};
use super::{DatedNonstandardSwaptionError, ExerciseRebate, GsrProbabilityMode};
use crate::{DatedGsrModel, DatedSwapIndex, DatedSwapIndexMarket};
use ql_ad::Real;
use ql_curves::{CashflowDiscount, RateIndex, SwapValuationDates, TodayFixing, YieldTermStructure};
use ql_instruments::{IndexMarket, SwapPayment, SwapType};
use ql_time::{BusinessDayConvention, Date, DayCounter, Period, Schedule};
use std::sync::Arc;

#[derive(Clone, Debug, PartialEq)]
pub enum FloatFloatIndex<T: Real = f64> {
    Ibor(Arc<RateIndex>),
    Cms(DatedSwapIndex),
    CmsSpread {
        index1: DatedSwapIndex,
        gearing1: T,
        index2: DatedSwapIndex,
        gearing2: T,
    },
}

impl<T: Real> FloatFloatIndex<T> {
    fn fixing_date(&self, accrual_start: Date) -> Result<Date, DatedNonstandardSwaptionError> {
        match self {
            Self::Ibor(idx) => Ok(idx.fixing_date(accrual_start)?),
            Self::Cms(cms) => {
                let lag = cms.terms().fixing_days as i32;
                Ok(cms.fixing_calendar().try_advance(
                    accrual_start,
                    Period::Days(-lag),
                    BusinessDayConvention::Preceding,
                    false,
                )?)
            }
            Self::CmsSpread { index1, .. } => {
                let lag = index1.terms().fixing_days as i32;
                Ok(index1.fixing_calendar().try_advance(
                    accrual_start,
                    Period::Days(-lag),
                    BusinessDayConvention::Preceding,
                    false,
                )?)
            }
        }
    }

    fn valid(&self) -> bool {
        match self {
            Self::Ibor(_) | Self::Cms(_) => true,
            Self::CmsSpread {
                gearing1, gearing2, ..
            } => gearing1.all_lanes_finite() && gearing2.all_lanes_finite(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FloatFloatFlow<T: Real = f64> {
    pub reset_date: Date,
    pub accrual_end: Date,
    pub fixing_date: Date,
    pub payment_date: Date,
    pub accrual_fraction: f64,
    pub notional: f64,
    pub gearing: T,
    pub spread: T,
    pub cap: Option<T>,
    pub floor: Option<T>,
    /// `Some(amount)` when this entry is a principal redemption flow (`isRedemptionFlow`).
    pub redemption: Option<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DatedFloatFloatSwap<T: Real = f64> {
    side: SwapType,
    index1: FloatFloatIndex<T>,
    leg1: Vec<FloatFloatFlow<T>>,
    index2: FloatFloatIndex<T>,
    leg2: Vec<FloatFloatFlow<T>>,
}

#[derive(Clone, Copy, Debug)]
pub struct FloatFloatLegTerms<'a, T: Real = f64> {
    pub schedule: &'a Schedule,
    pub day_counter: &'a DayCounter,
    pub payment: SwapPayment<'a>,
    pub notionals: &'a [f64],
    pub gearings: &'a [T],
    pub spreads: &'a [T],
    pub caps: &'a [Option<T>],
    pub floors: &'a [Option<T>],
}

fn expand_slice<X: Copy>(
    slice: &[X],
    len: usize,
    default: X,
) -> Result<Vec<X>, DatedNonstandardSwaptionError> {
    if slice.is_empty() {
        Ok(vec![default; len])
    } else if slice.len() == 1 {
        Ok(vec![slice[0]; len])
    } else if slice.len() == len {
        Ok(slice.to_vec())
    } else {
        Err(DatedNonstandardSwaptionError::InvalidTerms)
    }
}

fn build_leg_flows<T: Real>(
    index: &FloatFloatIndex<T>,
    terms: FloatFloatLegTerms<'_, T>,
    intermediate_capital_exchange: bool,
    final_capital_exchange: bool,
) -> Result<Vec<FloatFloatFlow<T>>, DatedNonstandardSwaptionError> {
    let dates = &terms.schedule.dates;
    if dates.len() < 2 || !index.valid() {
        return Err(DatedNonstandardSwaptionError::InvalidTerms);
    }
    let n = dates.len() - 1;
    let notionals = expand_slice(terms.notionals, n, 1.0)?;
    let gearings = expand_slice(terms.gearings, n, T::one())?;
    let spreads = expand_slice(terms.spreads, n, T::zero())?;
    let caps = expand_slice(terms.caps, n, None)?;
    let floors = expand_slice(terms.floors, n, None)?;

    let mut out = Vec::with_capacity(n + if intermediate_capital_exchange { n } else { 1 });
    for i in 0..n {
        let s = dates[i];
        let e = dates[i + 1];
        if s >= e || !notionals[i].is_finite() {
            return Err(DatedNonstandardSwaptionError::InvalidTerms);
        }
        if !gearings[i].all_lanes_finite()
            || !spreads[i].all_lanes_finite()
            || caps[i].is_some_and(|c| !c.all_lanes_finite())
            || floors[i].is_some_and(|f| !f.all_lanes_finite())
            || (caps[i].is_some()
                && floors[i].is_some()
                && floors[i].unwrap().val() > caps[i].unwrap().val())
        {
            return Err(DatedNonstandardSwaptionError::InvalidTerms);
        }
        let tau = terms.day_counter.year_fraction(s, e, Some(s), Some(e));
        if !tau.is_finite() || tau <= 0.0 {
            return Err(DatedNonstandardSwaptionError::InvalidTerms);
        }
        let pay = terms.payment.pay(e)?;
        let fix = index.fixing_date(s)?;
        if pay < s || fix > pay {
            return Err(DatedNonstandardSwaptionError::InvalidTerms);
        }
        out.push(FloatFloatFlow {
            reset_date: s,
            accrual_end: e,
            fixing_date: fix,
            payment_date: pay,
            accrual_fraction: tau,
            notional: notionals[i],
            gearing: gearings[i],
            spread: spreads[i],
            cap: caps[i],
            floor: floors[i],
            redemption: None,
        });
        if intermediate_capital_exchange && i + 1 < n {
            let cap_flow = notionals[i] - notionals[i + 1];
            if cap_flow.abs() > 0.0 {
                out.push(FloatFloatFlow {
                    reset_date: s,
                    accrual_end: e,
                    fixing_date: fix,
                    payment_date: pay,
                    accrual_fraction: 0.0,
                    notional: notionals[i],
                    gearing: T::one(),
                    spread: T::zero(),
                    cap: None,
                    floor: None,
                    redemption: Some(cap_flow),
                });
            }
        }
    }
    if final_capital_exchange {
        let last = *out.last().unwrap();
        let last_nom = *notionals.last().unwrap();
        out.push(FloatFloatFlow {
            reset_date: last.reset_date,
            accrual_end: last.accrual_end,
            fixing_date: last.fixing_date,
            payment_date: last.payment_date,
            accrual_fraction: 0.0,
            notional: last_nom,
            gearing: T::one(),
            spread: T::zero(),
            cap: None,
            floor: None,
            redemption: Some(last_nom),
        });
    }
    Ok(out)
}

impl<T: Real> DatedFloatFloatSwap<T> {
    pub fn new(
        side: SwapType,
        index1: FloatFloatIndex<T>,
        leg1: Vec<FloatFloatFlow<T>>,
        index2: FloatFloatIndex<T>,
        leg2: Vec<FloatFloatFlow<T>>,
    ) -> Result<Self, DatedNonstandardSwaptionError> {
        if leg1.is_empty() || leg2.is_empty() || !index1.valid() || !index2.valid() {
            return Err(DatedNonstandardSwaptionError::InvalidTerms);
        }
        for leg in [&leg1, &leg2] {
            for f in leg {
                if f.reset_date > f.payment_date
                    || f.fixing_date > f.payment_date
                    || !f.notional.is_finite()
                    || !f.accrual_fraction.is_finite()
                    || f.accrual_fraction < 0.0
                    || !f.gearing.all_lanes_finite()
                    || !f.spread.all_lanes_finite()
                    || f.cap.is_some_and(|c| !c.all_lanes_finite())
                    || f.floor.is_some_and(|fl| !fl.all_lanes_finite())
                    || f.redemption.is_some_and(|r| !r.is_finite())
                {
                    return Err(DatedNonstandardSwaptionError::InvalidTerms);
                }
            }
        }
        Ok(Self {
            side,
            index1,
            leg1,
            index2,
            leg2,
        })
    }

    pub fn from_schedules(
        side: SwapType,
        index1: FloatFloatIndex<T>,
        terms1: FloatFloatLegTerms<'_, T>,
        index2: FloatFloatIndex<T>,
        terms2: FloatFloatLegTerms<'_, T>,
        intermediate_capital_exchange: bool,
        final_capital_exchange: bool,
    ) -> Result<Self, DatedNonstandardSwaptionError> {
        let leg1 = build_leg_flows(
            &index1,
            terms1,
            intermediate_capital_exchange,
            final_capital_exchange,
        )?;
        let leg2 = build_leg_flows(
            &index2,
            terms2,
            intermediate_capital_exchange,
            final_capital_exchange,
        )?;
        Self::new(side, index1, leg1, index2, leg2)
    }

    pub fn side(&self) -> SwapType {
        self.side
    }
    pub fn index1(&self) -> &FloatFloatIndex<T> {
        &self.index1
    }
    pub fn index2(&self) -> &FloatFloatIndex<T> {
        &self.index2
    }
    pub fn leg1(&self) -> &[FloatFloatFlow<T>] {
        &self.leg1
    }
    pub fn leg2(&self) -> &[FloatFloatFlow<T>] {
        &self.leg2
    }

    pub fn last_payment_date(&self) -> Date {
        let l1 = self.leg1.last().unwrap().payment_date;
        let l2 = self.leg2.last().unwrap().payment_date;
        l1.max(l2)
    }

    /// Deterministic multi-curve NPV and fair spreads (`(npv, leg1_npv, leg2_npv, fair_spread1, fair_spread2)`)
    /// for plain IBOR-vs-IBOR swaps (without caps/floors).
    #[allow(clippy::type_complexity)]
    pub fn price_plain<
        F1: YieldTermStructure<T>,
        F2: YieldTermStructure<T>,
        D: YieldTermStructure<T>,
    >(
        &self,
        market1: &IndexMarket<'_, F1>,
        market2: &IndexMarket<'_, F2>,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
    ) -> Result<(T, T, T, Option<T>, Option<T>), DatedNonstandardSwaptionError> {
        if !dates.valid(market1.as_of, discount.reference_date()) || market1.as_of != market2.as_of
        {
            return Err(DatedNonstandardSwaptionError::InvalidClock);
        }
        let disc = CashflowDiscount::new(discount, discount_clock, dates.npv_date)?;
        let eval_leg = |idx: &FloatFloatIndex<T>,
                        leg: &[FloatFloatFlow<T>],
                        mkt_f: &dyn YieldTermStructure<T>,
                        mkt_clock: &DayCounter,
                        history: &ql_curves::IndexFixings,
                        policy: ql_curves::FixingPolicy|
         -> Result<(T, T), DatedNonstandardSwaptionError> {
            let mut npv = T::zero();
            let mut annuity = T::zero();
            let ibor_mkt = IndexMarket {
                as_of: market1.as_of,
                history,
                policy,
                forward: mkt_f,
                curve_clock: mkt_clock,
            };
            for f in leg {
                if !dates.entitled(f.payment_date) {
                    continue;
                }
                let df = disc.at(f.payment_date)?;
                if let Some(red) = f.redemption {
                    npv += df * red;
                    continue;
                }
                if f.cap.is_some() || f.floor.is_some() {
                    return Err(DatedNonstandardSwaptionError::InvalidTerms);
                }
                let fixing = match idx {
                    FloatFloatIndex::Ibor(r) => {
                        if let Some(h) = r.historical_fixing(
                            f.fixing_date,
                            ibor_mkt.as_of,
                            ibor_mkt.policy,
                            ibor_mkt.history,
                        )? {
                            T::from_f64(h)
                        } else {
                            let v = r.value_date(f.fixing_date)?;
                            let m = r.maturity_date(v)?;
                            let tau = r.day_counter().year_fraction(v, m, None, None);
                            ql_curves::forecast_log_growth(
                                v,
                                m,
                                ibor_mkt.forward,
                                ibor_mkt.curve_clock,
                            )?
                            .exp_m1()
                                / tau
                        }
                    }
                    FloatFloatIndex::Cms(cms) => {
                        let sm = DatedSwapIndexMarket {
                            index: cms,
                            ibor: IndexMarket {
                                as_of: ibor_mkt.as_of,
                                history: ibor_mkt.history,
                                policy: ibor_mkt.policy,
                                forward: mkt_f,
                                curve_clock: mkt_clock,
                            },
                            discount,
                            discount_clock,
                            today: TodayFixing::UseIfKnown,
                        };
                        sm.rate(f.fixing_date, cms.tenor())?
                    }
                    FloatFloatIndex::CmsSpread {
                        index1,
                        gearing1,
                        index2,
                        gearing2,
                    } => {
                        let sm1 = DatedSwapIndexMarket {
                            index: index1,
                            ibor: IndexMarket {
                                as_of: ibor_mkt.as_of,
                                history: ibor_mkt.history,
                                policy: ibor_mkt.policy,
                                forward: mkt_f,
                                curve_clock: mkt_clock,
                            },
                            discount,
                            discount_clock,
                            today: TodayFixing::UseIfKnown,
                        };
                        let sm2 = DatedSwapIndexMarket {
                            index: index2,
                            ibor: IndexMarket {
                                as_of: ibor_mkt.as_of,
                                history: ibor_mkt.history,
                                policy: ibor_mkt.policy,
                                forward: mkt_f,
                                curve_clock: mkt_clock,
                            },
                            discount,
                            discount_clock,
                            today: TodayFixing::UseIfKnown,
                        };
                        *gearing1 * sm1.rate(f.fixing_date, index1.tenor())?
                            + *gearing2 * sm2.rate(f.fixing_date, index2.tenor())?
                    }
                };
                let rate = f.gearing.mul_add(fixing, f.spread);
                let w = df * (f.notional * f.accrual_fraction);
                npv += rate * w;
                annuity += w;
            }
            Ok((npv, annuity))
        };

        let (pv1, ann1) = eval_leg(
            &self.index1,
            &self.leg1,
            market1.forward,
            market1.curve_clock,
            market1.history,
            market1.policy,
        )?;
        let (pv2, ann2) = eval_leg(
            &self.index2,
            &self.leg2,
            market2.forward,
            market2.curve_clock,
            market2.history,
            market2.policy,
        )?;
        // Payer: pay leg 1, receive leg 2.
        let net = if self.side == SwapType::Payer {
            pv2 - pv1
        } else {
            pv1 - pv2
        };
        let s1_current = self
            .leg1
            .iter()
            .find(|f| f.redemption.is_none())
            .map(|f| f.spread)
            .unwrap_or_else(T::zero);
        let s2_current = self
            .leg2
            .iter()
            .find(|f| f.redemption.is_none())
            .map(|f| f.spread)
            .unwrap_or_else(T::zero);
        let sign = if self.side == SwapType::Payer {
            1.0
        } else {
            -1.0
        };
        // Net = sign * (pv2 - pv1); increasing uniform spread1 by ds changes pv1 by ds * ann1,
        // so Net_new = Net - sign * ds * ann1 = 0 => ds = Net / (sign * ann1) = (pv2 - pv1) / ann1!
        let fair1 = (ann1.val().abs() > 0.0).then(|| s1_current + (net * sign) / ann1);
        let fair2 = (ann2.val().abs() > 0.0).then(|| s2_current - (net * sign) / ann2);
        Ok((net, pv1, pv2, fair1, fair2))
    }
}

/// Multi-curve market bundle for valuing [`DatedFloatFloatSwaption`] under [`DatedGsrModel`].
pub struct FloatFloatMarket<'a, T: Real = f64> {
    pub as_of: Date,
    /// Historical fixings for Leg 1's IBOR index (or CMS underlying IBOR).
    pub history1: &'a ql_curves::IndexFixings,
    /// Historical fixings for Leg 2's IBOR index (or CMS underlying IBOR).
    pub history2: &'a ql_curves::IndexFixings,
    pub policy: ql_curves::FixingPolicy,
    /// Forwarding curve and clock for Leg 1's index (and CMS underlying IBOR).
    pub forward1: &'a dyn YieldTermStructure<T>,
    pub forward1_clock: &'a DayCounter,
    /// Optional exogenous swap-index discount curve for Leg 1 CMS (defaults to `discount`).
    pub cms_discount1: Option<(&'a dyn YieldTermStructure<T>, &'a DayCounter)>,
    /// Forwarding curve and clock for Leg 2's index.
    pub forward2: &'a dyn YieldTermStructure<T>,
    pub forward2_clock: &'a DayCounter,
    /// Optional exogenous swap-index discount curve for Leg 2 CMS (defaults to `discount`).
    pub cms_discount2: Option<(&'a dyn YieldTermStructure<T>, &'a DayCounter)>,
    /// Collateral / trade discounting curve and clock.
    pub discount: &'a dyn YieldTermStructure<T>,
    pub discount_clock: &'a DayCounter,
    pub today_cms: TodayFixing,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DatedFloatFloatSwaptionValue<T: Real = f64> {
    pub npv: T,
    /// Model-implied NPV of the underlying float-float swap (matching QuantLib `underlyingValue`).
    pub underlying_npv: T,
    /// Optional exercise probabilities (length = `live_exercises + 1`, last entry = no-call).
    pub probabilities: Option<Vec<T>>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DatedFloatFloatSwaption<T: Real = f64> {
    swap: DatedFloatFloatSwap<T>,
    exercises: Vec<Date>,
    rebates: Option<Vec<ExerciseRebate<T>>>,
    include_todays_exercise: bool,
    oas: Option<T>,
    probabilities: GsrProbabilityMode,
}

impl<T: Real> DatedFloatFloatSwaption<T> {
    pub fn new(
        swap: DatedFloatFloatSwap<T>,
        exercises: Vec<Date>,
    ) -> Result<Self, DatedNonstandardSwaptionError> {
        if exercises.is_empty() || exercises.windows(2).any(|w| w[0] >= w[1]) {
            return Err(DatedNonstandardSwaptionError::InvalidTerms);
        }
        Ok(Self {
            swap,
            exercises,
            rebates: None,
            include_todays_exercise: false,
            oas: None,
            probabilities: GsrProbabilityMode::None,
        })
    }

    pub fn with_rebates(
        mut self,
        rebates: Vec<ExerciseRebate<T>>,
    ) -> Result<Self, DatedNonstandardSwaptionError> {
        if rebates.len() != self.exercises.len()
            || rebates
                .iter()
                .zip(&self.exercises)
                .any(|(r, &ex)| !r.amount.all_lanes_finite() || r.payment_date < ex)
        {
            return Err(DatedNonstandardSwaptionError::InvalidTerms);
        }
        self.rebates = Some(rebates);
        Ok(self)
    }

    pub fn with_include_todays_exercise(mut self, include: bool) -> Self {
        self.include_todays_exercise = include;
        self
    }

    pub fn with_oas(mut self, oas: T) -> Result<Self, DatedNonstandardSwaptionError> {
        if !oas.all_lanes_finite() {
            return Err(DatedNonstandardSwaptionError::InvalidTerms);
        }
        self.oas = Some(oas);
        Ok(self)
    }

    pub fn with_probabilities(mut self, probabilities: GsrProbabilityMode) -> Self {
        self.probabilities = probabilities;
        self
    }

    pub fn swap(&self) -> &DatedFloatFloatSwap<T> {
        &self.swap
    }
    pub fn exercises(&self) -> &[Date] {
        &self.exercises
    }
    pub fn rebates(&self) -> Option<&[ExerciseRebate<T>]> {
        self.rebates.as_deref()
    }
    pub fn oas(&self) -> Option<T> {
        self.oas
    }

    #[allow(clippy::too_many_arguments)]
    fn estimate_index(
        model: &DatedGsrModel<T>,
        index: &FloatFloatIndex<T>,
        fixing_date: Date,
        obs_date: Date,
        z: T,
        as_of: Date,
        history: &ql_curves::IndexFixings,
        policy: ql_curves::FixingPolicy,
        forward_curve: &dyn YieldTermStructure<T>,
        forward_clock: &DayCounter,
        cms_disc: (&dyn YieldTermStructure<T>, &DayCounter),
        today_cms: TodayFixing,
    ) -> Result<T, DatedNonstandardSwaptionError> {
        let ibor_mkt = IndexMarket {
            as_of,
            history,
            policy,
            forward: forward_curve,
            curve_clock: forward_clock,
        };
        match index {
            FloatFloatIndex::Ibor(ibor) => {
                Ok(model.ibor_forward_rate(ibor, &ibor_mkt, fixing_date, obs_date, z)?)
            }
            FloatFloatIndex::Cms(cms) => {
                let sm = DatedSwapIndexMarket {
                    index: cms,
                    ibor: ibor_mkt,
                    discount: cms_disc.0,
                    discount_clock: cms_disc.1,
                    today: today_cms,
                };
                Ok(model.cms_swap_rate(&sm, fixing_date, cms.tenor(), obs_date, z)?)
            }
            FloatFloatIndex::CmsSpread {
                index1,
                gearing1,
                index2,
                gearing2,
            } => {
                let sm1 = DatedSwapIndexMarket {
                    index: index1,
                    ibor: IndexMarket {
                        as_of,
                        history,
                        policy,
                        forward: forward_curve,
                        curve_clock: forward_clock,
                    },
                    discount: cms_disc.0,
                    discount_clock: cms_disc.1,
                    today: today_cms,
                };
                let sm2 = DatedSwapIndexMarket {
                    index: index2,
                    ibor: IndexMarket {
                        as_of,
                        history,
                        policy,
                        forward: forward_curve,
                        curve_clock: forward_clock,
                    },
                    discount: cms_disc.0,
                    discount_clock: cms_disc.1,
                    today: today_cms,
                };
                let r1 = model.cms_swap_rate(&sm1, fixing_date, index1.tenor(), obs_date, z)?;
                let r2 = model.cms_swap_rate(&sm2, fixing_date, index2.tenor(), obs_date, z)?;
                Ok(*gearing1 * r1 + *gearing2 * r2)
            }
        }
    }

    /// Joint rollback valuation `(option_npv, underlying_npv, probabilities)` from `expiry_origin`
    /// conditional on standardized state `y_state`, matching `Gaussian1dFloatFloatSwaptionEngine::npvs`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn npvs_at(
        &self,
        model: &DatedGsrModel<T>,
        market: &FloatFloatMarket<'_, T>,
        grid: GsrSwaptionGrid,
        expiry_origin: Date,
        y_state: T,
        include_exercise_on_origin: bool,
        compute_probs: bool,
    ) -> Result<DatedFloatFloatSwaptionValue<T>, DatedNonstandardSwaptionError> {
        if !grid.valid() || model.has_zero_vol_with_nonzero_derivatives() {
            return Err(DatedNonstandardSwaptionError::InvalidGrid);
        }
        let origin = model.reference_date();
        if market.discount.reference_date() != origin
            || market.forward1.reference_date() != origin
            || market.forward2.reference_date() != origin
            || expiry_origin < origin
        {
            return Err(DatedNonstandardSwaptionError::InvalidClock);
        }

        let cutoff = if include_exercise_on_origin {
            expiry_origin
        } else {
            expiry_origin.add_days(1)
        };
        if self.exercises.last().unwrap() < &cutoff {
            return Ok(DatedFloatFloatSwaptionValue {
                npv: T::zero(),
                underlying_npv: T::zero(),
                probabilities: None,
            });
        }

        let mut events: Vec<Date> = Vec::new();
        events.extend(self.exercises.iter().copied().filter(|&d| d >= cutoff));
        events.extend(
            self.swap
                .leg1
                .iter()
                .map(|f| f.fixing_date)
                .filter(|&d| d >= cutoff),
        );
        events.extend(
            self.swap
                .leg2
                .iter()
                .map(|f| f.fixing_date)
                .filter(|&d| d >= cutoff),
        );
        events.sort();
        events.dedup();

        let is_call = self.swap.side == SwapType::Payer;
        let sign = if is_call { 1.0 } else { -1.0 };
        let n_pts = grid.total_points();
        let step = 2.0 * grid.std_devs / (n_pts - 1) as f64;
        let z_nodes = grid.z_nodes();
        let gh_storage = match grid.integration {
            GsrGridIntegration::GaussHermite { order } => Some(
                ql_math::probabilist_gauss_hermite(order)
                    .map_err(|_| DatedNonstandardSwaptionError::InvalidValue)?,
            ),
            _ => None,
        };
        let gh_ref = gh_storage.as_ref().map(|r| (r.nodes(), r.weights()));

        let disc = CashflowDiscount::new(market.discount, market.discount_clock, origin)?;
        let raw_p0_star = market
            .discount
            .discount_factor(model.forward_measure_time());
        let p0_t_star = if raw_p0_star.all_lanes_finite() && raw_p0_star.val() > 0.0 {
            raw_p0_star
        } else {
            T::one()
        };
        let disc_model_curve =
            CashflowDiscount::new(market.forward1, market.forward1_clock, origin)?;

        let cms_disc1 = market
            .cms_discount1
            .unwrap_or((market.discount, market.discount_clock));
        let cms_disc2 = market
            .cms_discount2
            .unwrap_or((market.discount, market.discount_clock));

        let live_ex_start = self.exercises.partition_point(|&d| d < cutoff);
        let no_ex = self.exercises.len() - live_ex_start;
        let mut ex_idx = no_ex;
        let want_probs = compute_probs && self.probabilities != GsrProbabilityMode::None;

        let mut npv1 = vec![T::zero(); n_pts];
        let mut npv1a = vec![T::zero(); n_pts];
        let mut npvp1: Vec<Vec<T>> = if want_probs {
            vec![vec![T::zero(); n_pts]; no_ex + 1]
        } else {
            Vec::new()
        };

        let mut event1_time: Option<f64> = None;
        let mut idx: isize = events.len() as isize - 1;

        loop {
            let (event0, is_event_date) = if idx < 0 {
                (expiry_origin, false)
            } else {
                let d = events[idx as usize];
                if d == expiry_origin {
                    idx = -1;
                }
                (d, true)
            };
            let event0_time = model.time_from_reference(event0)?;
            let ex_pos = self.exercises.binary_search(&event0).ok();
            let is_exercise = is_event_date && ex_pos.is_some();

            let need_spline = !matches!(grid.integration, GsrGridIntegration::PiecewiseLinear);
            let spline0 = if event1_time.is_some() && need_spline {
                Some(UniformLagrangeSpline::fit(-grid.std_devs, step, &npv1))
            } else {
                None
            };
            let spline0a = if event1_time.is_some() && need_spline {
                Some(UniformLagrangeSpline::fit(-grid.std_devs, step, &npv1a))
            } else {
                None
            };
            let prob_splines: Vec<UniformLagrangeSpline<T>> =
                if want_probs && event1_time.is_some() && need_spline {
                    npvp1
                        .iter()
                        .map(|m| UniformLagrangeSpline::fit(-grid.std_devs, step, m))
                        .collect()
                } else {
                    Vec::new()
                };

            let rollback_z_df = match (event1_time, self.oas) {
                (Some(t1), Some(oas)) => (-oas * (t1 - event0_time)).exp(),
                _ => T::one(),
            };
            let trans = event1_time.and_then(|t1| model.standardized_transition(event0_time, t1));

            let active_nodes = if event0 > expiry_origin { n_pts } else { 1 };
            let mut npv0 = vec![T::zero(); n_pts];
            let mut npv0a = vec![T::zero(); n_pts];
            let mut npvp0: Vec<Vec<T>> = if want_probs {
                vec![vec![T::zero(); n_pts]; no_ex + 1]
            } else {
                Vec::new()
            };

            let p0_event0 = disc.at(event0)?;

            for k in 0..active_nodes {
                let zk_f64 = if event0 > expiry_origin {
                    z_nodes[k]
                } else {
                    y_state.val()
                };
                let zk = if event0 > expiry_origin {
                    T::from_f64(z_nodes[k])
                } else {
                    y_state
                };

                let (mut price, mut price_a) = (T::zero(), T::zero());
                if let Some((rho, sd)) = trans {
                    price = rollback_expectation_at(
                        &npv1,
                        spline0.as_ref(),
                        gh_ref,
                        grid,
                        &z_nodes,
                        rho,
                        sd,
                        zk_f64,
                        is_call,
                    ) * rollback_z_df;
                    price_a = rollback_expectation_at(
                        &npv1a,
                        spline0a.as_ref(),
                        gh_ref,
                        grid,
                        &z_nodes,
                        rho,
                        sd,
                        zk_f64,
                        is_call,
                    ) * rollback_z_df;
                    if want_probs {
                        let z_prob = if event0 > expiry_origin {
                            z_nodes[k]
                        } else {
                            0.0
                        };
                        for m in 0..npvp0.len() {
                            npvp0[m][k] = rollback_expectation_at(
                                &npvp1[m],
                                prob_splines.get(m),
                                gh_ref,
                                grid,
                                &z_nodes,
                                rho,
                                sd,
                                z_prob,
                                is_call,
                            ) * rollback_z_df;
                        }
                    }
                }

                npv0[k] = price;
                npv0a[k] = price_a;

                if is_event_date {
                    let numeraire = model.numeraire(p0_event0, p0_t_star, event0_time, zk);

                    // Leg 1 coupons/redemptions fixing on `event0` (paid by Payer -> subtracted from npv0a).
                    for f in self.swap.leg1.iter().filter(|f| f.fixing_date == event0) {
                        let amount = if let Some(red) = f.redemption {
                            T::from_f64(red)
                        } else {
                            let est = Self::estimate_index(
                                model,
                                &self.swap.index1,
                                f.fixing_date,
                                event0,
                                zk,
                                market.as_of,
                                market.history1,
                                market.policy,
                                market.forward1,
                                market.forward1_clock,
                                cms_disc1,
                                market.today_cms,
                            )?;
                            let mut rate = f.gearing.mul_add(est, f.spread);
                            if let Some(c) = f.cap {
                                rate = rate.min_val(c);
                            }
                            if let Some(fl) = f.floor {
                                rate = rate.max_val(fl);
                            }
                            rate * (f.notional * f.accrual_fraction)
                        };
                        let t_pay = model.time_from_reference(f.payment_date)?;
                        let zb = model.zerobond_standardized(
                            p0_event0,
                            disc.at(f.payment_date)?,
                            event0_time,
                            t_pay,
                            zk,
                        );
                        let z_df = match self.oas {
                            Some(oas) => {
                                let dt = model.model_clock().year_fraction(
                                    event0,
                                    f.payment_date,
                                    None,
                                    None,
                                );
                                (-oas * dt).exp()
                            }
                            None => T::one(),
                        };
                        npv0a[k] -= amount * zb / numeraire * z_df;
                    }

                    // Leg 2 coupons/redemptions fixing on `event0` (received by Payer -> added to npv0a).
                    for f in self.swap.leg2.iter().filter(|f| f.fixing_date == event0) {
                        let amount = if let Some(red) = f.redemption {
                            T::from_f64(red)
                        } else {
                            let est = Self::estimate_index(
                                model,
                                &self.swap.index2,
                                f.fixing_date,
                                event0,
                                zk,
                                market.as_of,
                                market.history2,
                                market.policy,
                                market.forward2,
                                market.forward2_clock,
                                cms_disc2,
                                market.today_cms,
                            )?;
                            let mut rate = f.gearing.mul_add(est, f.spread);
                            if let Some(c) = f.cap {
                                rate = rate.min_val(c);
                            }
                            if let Some(fl) = f.floor {
                                rate = rate.max_val(fl);
                            }
                            rate * (f.notional * f.accrual_fraction)
                        };
                        let t_pay = model.time_from_reference(f.payment_date)?;
                        let zb = model.zerobond_standardized(
                            p0_event0,
                            disc.at(f.payment_date)?,
                            event0_time,
                            t_pay,
                            zk,
                        );
                        let z_df = match self.oas {
                            Some(oas) => {
                                let dt = model.model_clock().year_fraction(
                                    event0,
                                    f.payment_date,
                                    None,
                                    None,
                                );
                                (-oas * dt).exp()
                            }
                            None => T::one(),
                        };
                        npv0a[k] += amount * zb / numeraire * z_df;
                    }

                    if let Some(j_ex) = ex_pos {
                        let rebate_term = if let Some(rebs) = &self.rebates {
                            let r = rebs[j_ex];
                            let t_reb = model.time_from_reference(r.payment_date)?;
                            // Match QuantLib line 624: `rebate * model_->zerobond(rebateDate, event0)` (model curve).
                            let zb_reb = model.zerobond_standardized(
                                disc_model_curve.at(event0)?,
                                disc_model_curve.at(r.payment_date)?,
                                event0_time,
                                t_reb,
                                zk,
                            );
                            let z_df = match self.oas {
                                Some(oas) => {
                                    let dt = model.model_clock().year_fraction(
                                        event0,
                                        r.payment_date,
                                        None,
                                        None,
                                    );
                                    (-oas * dt).exp()
                                }
                                None => T::one(),
                            };
                            r.amount * zb_reb * z_df / numeraire
                        } else {
                            T::zero()
                        };
                        let exercise_value = npv0a[k] * sign + rebate_term;

                        if want_probs {
                            let indicator = match self.probabilities {
                                GsrProbabilityMode::None => T::zero(),
                                GsrProbabilityMode::Naive => T::one(),
                                GsrProbabilityMode::Digital => T::one() / (p0_event0 * numeraire),
                            };
                            if ex_idx == no_ex {
                                npvp0[no_ex][k] = indicator;
                            }
                            if exercise_value.val() >= npv0[k].val() {
                                npvp0[ex_idx - 1][k] = indicator;
                                for slot in &mut npvp0[ex_idx..=no_ex] {
                                    slot[k] = T::zero();
                                }
                            }
                        }

                        npv0[k] = npv0[k].max_val(exercise_value);
                    }
                }
            }

            if is_exercise {
                ex_idx -= 1;
            }
            npv1 = npv0;
            npv1a = npv0a;
            if want_probs {
                npvp1 = npvp0;
            }
            event1_time = Some(event0_time);

            if idx < 0 {
                break;
            }
            idx -= 1;
        }

        let final_time = event1_time.unwrap_or(0.0);
        let p0_origin = disc.at(expiry_origin)?;
        let num_origin = model.numeraire(p0_origin, p0_t_star, final_time, y_state);
        let npv = npv1[0] * num_origin;
        let underlying_npv = npv1a[0] * num_origin * sign;
        if !npv.all_lanes_finite() || !underlying_npv.all_lanes_finite() {
            return Err(DatedNonstandardSwaptionError::InvalidValue);
        }

        let probabilities = if want_probs {
            let scale = match self.probabilities {
                GsrProbabilityMode::Naive => T::one(),
                GsrProbabilityMode::Digital => p0_t_star,
                GsrProbabilityMode::None => T::zero(),
            };
            Some(npvp1.into_iter().map(|v| v[0] * scale).collect())
        } else {
            None
        };

        Ok(DatedFloatFloatSwaptionValue {
            npv,
            underlying_npv,
            probabilities,
        })
    }

    /// Value the Bermudan/European float-float swaption and its model-consistent underlying swap
    /// as of `model.reference_date()`.
    pub fn price(
        &self,
        model: &DatedGsrModel<T>,
        market: &FloatFloatMarket<'_, T>,
        grid: GsrSwaptionGrid,
    ) -> Result<DatedFloatFloatSwaptionValue<T>, DatedNonstandardSwaptionError> {
        let settlement = model.reference_date();
        if !self.include_todays_exercise && self.exercises.last().unwrap() <= &settlement {
            return Ok(DatedFloatFloatSwaptionValue {
                npv: T::zero(),
                underlying_npv: T::zero(),
                probabilities: None,
            });
        }
        self.npvs_at(
            model,
            market,
            grid,
            settlement,
            T::zero(),
            self.include_todays_exercise,
            true,
        )
    }
}
