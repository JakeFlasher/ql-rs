//! Single-payment Brazilian Pre–DI swap: fixed effective annual interest
//! against participation in each business day's overnight DI return.
use super::{
    OvernightConvention, OvernightCoupon, OvernightCouponError, OvernightMarket,
    annual::{self, LogSum},
};
use crate::{B3CdiAccumulator, B3CdiError, B3CdiRounding, SwapType};
use ql_ad::{Real, ScaledJetCoeff as Wide, TapeScope};
use ql_curves::{
    CashflowDiscount, DatedCashflowError, FixingBasis, FixingPolicy, RateIndex, RateIndexError,
    SwapValuationDates, TodayFixing, YieldTermStructure, forecast_log_growth,
};
use ql_time::{Date, DayCounter};
use std::sync::Arc;
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum CdiSwapError {
    #[error("invalid CDI swap terms or valuation dates")]
    Terms,
    #[error("nonpositive daily gross return or unrepresentable cash or risk")]
    Value,
    #[error("an official closing DI is not yet observable for {0:?}")]
    Unpublished(Date),
    #[error(transparent)]
    Coupon(#[from] OvernightCouponError),
    #[error(transparent)]
    Index(#[from] RateIndexError),
    #[error(transparent)]
    Discount(#[from] DatedCashflowError),
    #[error(transparent)]
    Benchmark(#[from] B3CdiError),
}
type Result<T> = std::result::Result<T, CdiSwapError>;
#[derive(Clone, Debug)]
pub struct DatedCdiSwap {
    side: SwapType,
    notional: f64,
    coupon: OvernightCoupon,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CdiSwapValue<T: Real = f64> {
    /// Local interest on each leg, before applying the contractual side.
    pub fixed_interest: T,
    pub floating_interest: T,
    pub net_cash: T,
    pub npv: T,
    /// Break-even annual-effective fixed quote, absent for settled cash
    /// or when annualizing the realized growth rounds to the open floor −1.
    pub fair_fixed_rate: Option<T>,
    pub known_resets: usize,
    pub projected_resets: usize,
}
fn finite<T: Real>(x: T) -> Result<T> {
    x.all_lanes_finite().then_some(x).ok_or(CdiSwapError::Value)
}
fn of(x: f64) -> Wide {
    Wide::from_f64(x)
}
// For log daily DI factor l, log(1 + p*expm1(l)) or its difference
// from l. The latter is evaluated about participation 1, not by subtraction.
fn participated<T: Real>(l: T, w: Wide, p: T, excess: bool) -> Result<(T, Wide)> {
    if p.val() == 1. && !p.has_nonzero_derivative_lanes() {
        return Ok(if excess {
            (T::zero(), Wide::ZERO)
        } else {
            (l, w)
        });
    }
    let (e, g) = annual::factors(w)?;
    let a = of(p.val());
    let one = of(1.);
    let d = if w.to_f64() < -0.5 {
        (one - a) + a * e
    } else {
        one + a * g
    };
    if d.hi <= 0. || !d.hi.is_finite() {
        return Err(CdiSwapError::Value);
    }
    let v = if excess {
        annual::log1p((a - one) * g / e, d / e)
    } else {
        annual::log1p(a * g, d)
    };
    let dl = if excess { (a - one) / d } else { a * e / d };
    let dp = g / d;
    let cross = (e / d) / d;
    let x = T::lift_jet2_fn(
        &[l, p],
        v.to_f64(),
        |i| if i == 0 { dl } else { dp },
        |i, j| match (i, j) {
            (0, 0) => a * (one - a) * cross,
            (1, 1) => -dp * dp,
            _ => cross,
        },
    );
    Ok((finite(x)?, v))
}
impl DatedCdiSwap {
    pub fn new(
        side: SwapType,
        notional: f64,
        start: Date,
        maturity: Date,
        payment: Date,
    ) -> Result<Self> {
        let index = Arc::new(RateIndex::cdi());
        if !notional.is_finite()
            || notional <= 0.
            || !index.is_valid_fixing_date(start)
            || !index.is_valid_fixing_date(maturity)
        {
            return Err(CdiSwapError::Terms);
        }
        let clock = index.day_counter().clone();
        let coupon = OvernightCoupon::resolve(
            index,
            start,
            maturity,
            payment,
            clock,
            OvernightConvention::default(),
        )?;
        Ok(Self {
            side,
            notional,
            coupon,
        })
    }
    pub fn coupon(&self) -> &OvernightCoupon {
        &self.coupon
    }
    pub fn notional(&self) -> f64 {
        self.notional
    }
    pub fn side(&self) -> SwapType {
        self.side
    }
    /// Smooth multi-curve forward mark; participation is a fraction (1 = 100% of daily DI).
    /// Not the cent-rounded CCP invoice or a stochastic convexity adjustment.
    pub fn price<T: Real, F: YieldTermStructure<T> + ?Sized, D: YieldTermStructure<T> + ?Sized>(
        &self,
        market: &OvernightMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
        fixed: T,
        participation: T,
    ) -> Result<CdiSwapValue<T>> {
        TapeScope::rollback_on_err(|| {
            if dates.settlement < market.as_of
                || !fixed.all_lanes_finite()
                || fixed.val() <= -1.
                || !participation.all_lanes_finite()
            {
                return Err(CdiSwapError::Terms);
            }
            let c = &self.coupon;
            if !dates.entitled(c.payment_date()) {
                return Ok(CdiSwapValue {
                    fixed_interest: T::zero(),
                    floating_interest: T::zero(),
                    net_cash: T::zero(),
                    npv: T::zero(),
                    fair_fixed_rate: None,
                    known_resets: 0,
                    projected_resets: 0,
                });
            }
            if !dates.valid(market.as_of, discount.reference_date()) {
                return Err(CdiSwapError::Terms);
            }
            let df = CashflowDiscount::new(discount, discount_clock, dates.npv_date)?
                .at(c.payment_date())?;
            let n = c.resets().len();
            let tau = of(n as f64) / 252.;
            let day_weight = of(1.) / 252.;
            let (lf, pf) = annual::weighted_log(fixed, T::zero(), tau)?;
            let (mut floating, mut relative) = (LogSum::zero(), LogSum::zero());
            let index = c.index();
            let mut known = 0;
            let mut projected = 0;
            if participation.val() == 0. && !participation.has_nonzero_derivative_lanes() {
                relative.add((-lf, -pf));
            } else {
                let telescope =
                    participation.val() == 1. && !participation.has_nonzero_derivative_lanes();
                let mut first = None;
                let flush = |start: &mut Option<Date>,
                             end: Date,
                             flow: &mut LogSum<T>,
                             net: &mut LogSum<T>|
                 -> Result<()> {
                    if let Some(from) = start.take() {
                        let g = forecast_log_growth(from, end, market.forward, market.curve_clock)?;
                        let (lk, k) = annual::weighted_log(
                            fixed,
                            T::zero(),
                            of(f64::from(
                                index.fixing_calendar().business_days_between(from, end),
                            )) / 252.,
                        )?;
                        flow.add((g, of(g.val())));
                        net.add((g - lk, of(g.val()) - k));
                    }
                    Ok(())
                };
                for reset in c.resets() {
                    let o = reset.observation;
                    let mark = index.historical_fixing(
                        o.fixing_date,
                        market.as_of,
                        market.policy,
                        market.history,
                    )?;
                    if mark.is_none() && telescope {
                        first.get_or_insert(o.value_date);
                        projected += 1;
                        continue;
                    }
                    flush(&mut first, o.value_date, &mut floating, &mut relative)?;
                    let (lk, k) = annual::weighted_log(fixed, T::zero(), day_weight)?;
                    let ((l, w), (base_shift, base_w)) = if let Some(rate) = mark {
                        known += 1;
                        let r = T::from_f64(rate);
                        (
                            annual::weighted_log(r, T::zero(), day_weight)?,
                            annual::relative(r, fixed, day_weight)?,
                        )
                    } else {
                        projected += 1;
                        let g = forecast_log_growth(
                            o.value_date,
                            o.maturity_date,
                            market.forward,
                            market.curve_clock,
                        )?;
                        ((g, of(g.val())), (g - lk, of(g.val()) - k))
                    };
                    let paid = participated(l, w, participation, false)?;
                    floating.add(paid);
                    if (participation.val() - 1.).abs() < 0.5 {
                        relative.add((base_shift, base_w));
                        relative.add(participated(l, w, participation, true)?);
                    } else {
                        relative.add((paid.0 - lk, paid.1 - k));
                    }
                }
                flush(&mut first, c.accrual_end(), &mut floating, &mut relative)?;
                debug_assert_eq!(known + projected, n);
            }
            let float_log = floating.get();
            let (ef, ifixed) = annual::factors(pf)?;
            let (ev, ifloat) = annual::factors(floating.wide())?;
            let interest = |x: T, e: Wide, g: Wide| {
                let k = e * self.notional;
                finite(T::lift_jet2_fn(
                    &[x],
                    (g * self.notional).to_f64(),
                    |_| k,
                    |_, _| k,
                ))
            };
            let signed = if self.side == SwapType::Payer {
                self.notional
            } else {
                -self.notional
            };
            let true_net = (if relative.wide().to_f64().abs() < 0.5 {
                ef * annual::factors(relative.wide())?.1
            } else {
                ev - ef
            }) * signed;
            let fwd = ev * signed;
            // Strike is an effective *quote*, not an independent log. Its
            // curvature is τ(τ−1)F/(1+K)², exactly zero at one business year.
            // Fixed and floating risks never create a cross derivative. Use the
            // relative log for primal cash and for its reporting-factor risk.
            let rate_base = of(1.) + of(fixed.val());
            let slope = ef * signed * tau / rate_base;
            let curvature = slope * (tau - of(1.)) / rate_base;
            let cash = |d: T| {
                let k = of(d.val());
                finite(T::lift_jet2_fn(
                    &[fixed, float_log, d],
                    (true_net * k).to_f64(),
                    |i| match i {
                        0 => -slope * k,
                        1 => fwd * k,
                        _ => true_net,
                    },
                    |i, j| match (i.min(j), i.max(j)) {
                        (0, 0) => -curvature * k,
                        (1, 1) => fwd * k,
                        (0, 2) => -slope,
                        (1, 2) => fwd,
                        _ => Wide::ZERO,
                    },
                ))
            };
            let annualized = floating.wide() / tau;
            let (g, a) = annual::factors(annualized)?;
            let fair = if a.to_f64() <= -1. {
                None
            } else {
                Some(finite(T::lift_jet2_fn(
                    &[float_log],
                    a.to_f64(),
                    |_| g / tau,
                    |_, _| g / tau / tau,
                ))?)
            };
            Ok(CdiSwapValue {
                fixed_interest: finite(T::lift_jet2_fn(
                    &[fixed],
                    (ifixed * self.notional).to_f64(),
                    |_| ef * self.notional * tau / rate_base,
                    |_, _| ef * self.notional * tau * (tau - of(1.)) / rate_base / rate_base,
                ))?,
                floating_interest: interest(float_log, ev, ifloat)?,
                net_cash: cash(T::one())?,
                npv: cash(df)?,
                fair_fixed_rate: fair,
                known_resets: known,
                projected_resets: projected,
            })
        })
    }

    /// Exact published floating benchmark in units of 1e-8, not the
    /// projected market mark. The callback supplies official integer bp.
    pub fn published_factor_e8(
        &self,
        as_of: Date,
        policy: FixingPolicy,
        participation_1e4_percent: i64,
        ties: B3CdiRounding,
        mut close: impl FnMut(Date) -> Option<i64>,
    ) -> Result<u128> {
        let c = &self.coupon;
        if c.accrual_start() < Date::from_ymd(1998, 1, 1).expect("constant date") {
            return Err(B3CdiError::Period.into());
        }
        let mut a = B3CdiAccumulator::new(participation_1e4_percent);
        for r in c.resets() {
            let o = r.observation;
            let visible = match policy.basis {
                FixingBasis::FixingDate => o.fixing_date,
                FixingBasis::PublicationDate => o.publication_date,
            };
            if visible > as_of || visible == as_of && policy.today == TodayFixing::Forecast {
                return Err(CdiSwapError::Unpublished(o.fixing_date));
            }
            a.push(close(o.fixing_date).ok_or(B3CdiError::MissingFixing(o.fixing_date))?)?;
        }
        Ok(a.gross_e8_with_ties(ties)?)
    }
}
