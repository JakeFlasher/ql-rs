//! Single-payment equity variance swaps. Sampled squared log returns and
//! continuous quadratic variation are distinct cashflows, including in history.
use ql_ad::{Real, ScaledJetCoeff as Wide, sum_products};
use ql_instruments::{
    DatedEquityIndex, DatedEquityMarketError, EquityDiscountCurve, EquityFixings, EquityReturnType,
    EquityVarianceCurve, SwapValuationDates,
};
use ql_math::scaled_math::{scaled_exp, scaled_ln, scaled_ln_1p};
use ql_models::{HestonMomentError, HestonReturnProjector, PiecewiseTimeDependentHestonModel};
use ql_time::{Date, DayCounter};

#[derive(Clone, Debug)]
pub enum VarianceObservations {
    Continuous {
        start: Date,
        end: Date,
    },
    /// Ordered official observation dates, including the initial denominator.
    Sampled(Vec<Date>),
}
#[derive(Clone, Debug)]
pub enum VarianceAnnualization {
    /// Divide the full-window unnormalized variation by its year fraction.
    Elapsed(DayCounter),
    /// Multiply by observations per year divided by contractual *return* count.
    ReturnsPerYear(f64),
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VarianceTodayClose {
    BookedOnly,
    SpotIfUnpublished,
}
#[derive(Clone, Copy)]
pub enum VarianceHistory<'a, T: Real = f64> {
    None,
    Closes(&'a EquityFixings),
    /// Observed continuous variation over the indicated period, in raw squared-log units.
    QuadraticVariation {
        index: &'a DatedEquityIndex,
        from: Date,
        through: Date,
        variation: T,
    },
}
#[derive(Clone, Copy)]
pub enum VarianceDynamics<'a, T: Real = f64> {
    /// Deterministic instantaneous variance, not an arbitrary strike's quoted smile.
    Deterministic(&'a EquityVarianceCurve<T>),
    /// Time grid from origin. At a later valuation supply the observed raw spot
    /// variance: a spot equity fixing does not determine it.
    Heston {
        model: &'a PiecewiseTimeDependentHestonModel<T>,
        origin: Date,
        clock: &'a DayCounter,
        observed_variance: Option<T>,
    },
}
pub struct VarianceSwapMarket<'a, T: Real = f64> {
    pub history: VarianceHistory<'a, T>,
    pub todays_close: VarianceTodayClose,
    pub spot: Option<T>,
    pub dynamics: Option<VarianceDynamics<'a, T>>,
    /// Funding of the index and its continuous dividend yield. Payment discount
    /// is supplied independently. There are no discrete ex-dividend jumps.
    pub financing: Option<&'a EquityDiscountCurve<T>>,
    pub dividend_yield: Option<&'a EquityDiscountCurve<T>>,
}
#[derive(Debug, thiserror::Error)]
pub enum DatedVarianceSwapError {
    #[error("invalid variance window, units, dates or trade terms")]
    Terms,
    #[error("missing published index observation at {0}")]
    MissingFixing(Date),
    #[error("incorrect history for this index, window or as-of date")]
    History,
    #[error("seasoned continuous variance needs an observed cumulative quadratic variation")]
    MissingVariation,
    #[error("missing live index state or forecast curve")]
    MissingMarket,
    #[error("variance cash or its sensitivities cannot be represented")]
    Numerical,
    #[error(transparent)]
    EquityMarket(#[from] DatedEquityMarketError),
    #[error(transparent)]
    Heston(#[from] HestonMomentError),
}
type Result<T> = std::result::Result<T, DatedVarianceSwapError>;
use DatedVarianceSwapError as ErrKind;
mod quote;
pub use quote::VarianceTradeQuote;
pub mod nonlinear;
pub use nonlinear::*;
#[derive(Clone, Debug)]
pub struct DatedVarianceSwap<T: Real = f64> {
    index: DatedEquityIndex,
    observations: VarianceObservations,
    payment: Date,
    annualizer: Wide,
    quote: VarianceTradeQuote<T>,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DatedVarianceSwapValue<T> {
    pub fixed_variation: T,
    /// Expected raw variation of all unfinished returns, including any
    /// observed initial move inside the current return.
    pub projected_variation: T,
    /// None when the payment is excluded; otherwise the full-window par strike.
    pub fair_variance: Option<T>,
    pub payment_amount: T,
    pub npv: T,
}
type Term<T> = (Wide, [T; 2]);
struct Variations<T> {
    fixed: Vec<Term<T>>,
    projected: Vec<Term<T>>,
    unfinished: Vec<UnfinishedReturn<T>>,
    unit: Wide,
}
pub(super) struct UnfinishedReturn<T> {
    pub from: Date,
    pub to: Date,
    pub log_shift: T,
    pub mean: T,
    pub mean_low: Wide,
    pub variance: T,
}
fn w(x: f64) -> Wide {
    Wide::from_f64(x)
}
fn finite<T: Real>(x: T) -> Result<T> {
    x.all_lanes_finite().then_some(x).ok_or(ErrKind::Numerical)
}
fn positive<T: Real>(x: T) -> Result<T> {
    if x.val() > 0. {
        finite(x)
    } else {
        Err(ErrKind::Terms)
    }
}
// Log of two original positive levels and its unrounded coefficient. Near an
// unchanged fixing avoid a ratio rounded to one; in the wings don't divide f64s.
fn log_move<T: Real>(a: T, b: T) -> Result<(T, Wide)> {
    positive(a)?;
    positive(b)?;
    let x = w(a.val());
    let y = w(b.val());
    let diff = x - y;
    let v = if (a.val() - b.val()).abs() <= 0.5 * b.val() {
        scaled_ln_1p(diff / y)
    } else {
        scaled_ln(x / y)
    };
    let ia = w(1.) / x;
    let ib = w(1.) / y;
    let z = T::lift_jet2_fn(
        &[a, b],
        v.to_f64(),
        |i| if i == 0 { ia } else { -ib },
        |i, j| match (i, j) {
            (0, 0) => -ia * ia,
            (1, 1) => ib * ib,
            _ => Wide::ZERO,
        },
    );
    Ok((finite(z)?, v - w(z.val())))
}
fn square<T: Real>(p: &mut Vec<Term<T>>, z: T, extra: Wide) {
    let one = T::one();
    if !z.has_nonzero_derivative_lanes() {
        let a = w(z.val()) + extra;
        p.push((a * a, [one, one]));
    } else {
        p.push((w(1.), [z, z]));
        if !extra.is_zero() {
            p.push((extra * 2., [z, one]));
            p.push((extra * extra, [one, one]));
        }
    }
}
fn variance_discount_parts<T: Real>(
    discount: &EquityDiscountCurve<T>,
    report: Date,
    pay: Date,
) -> Result<(Wide, T)> {
    let log = if pay == report {
        T::zero()
    } else if pay > report {
        discount.log_discount_change(report, pay)?
    } else {
        -discount.log_discount_change(pay, report)?
    };
    let e = scaled_exp(w(log.val()));
    let scale = w(1.).scale_exp2(e.exp2);
    let z = e.scale_exp2(-e.exp2);
    let df = T::lift_jet2_fn(&[log], z.to_f64(), |_| z, |_, _| z);
    Ok((scale, df))
}
enum Projection<'a, T: Real> {
    Deterministic(&'a EquityVarianceCurve<T>, Wide),
    Heston(HestonReturnProjector<'a, T>, Date, &'a DayCounter),
}

fn heston_state<T: Real>(asof: Date, origin: Date, initial: T, observed: Option<T>) -> Result<T> {
    observed
        .or_else(|| (origin == asof).then_some(initial))
        .ok_or(ErrKind::MissingMarket)
}

impl<'a, T: Real> Projection<'a, T> {
    fn new(asof: Date, spec: Option<VarianceDynamics<'a, T>>, scale: Wide) -> Result<Self> {
        match spec.ok_or(ErrKind::MissingMarket)? {
            VarianceDynamics::Deterministic(c) => Ok(Self::Deterministic(c, scale)),
            VarianceDynamics::Heston {
                model,
                origin,
                clock,
                observed_variance,
            } => {
                if origin > asof || clock.year_fraction(origin, origin, None, None) != 0. {
                    return Err(ErrKind::Terms);
                }
                let v = heston_state(asof, origin, model.v0, observed_variance)?;
                Ok(Self::Heston(
                    HestonReturnProjector::in_moment_units(
                        model,
                        clock.year_fraction(origin, asof, None, None),
                        v,
                        scale,
                    )?,
                    origin,
                    clock,
                ))
            }
        }
    }
    fn window(&mut self, from: Date, to: Date, sampled: bool) -> Result<(T, T)> {
        match self {
            Self::Deterministic(c, scale) => {
                let v = c.weighted_variance_increment(from, to, *scale)?;
                Ok((v, v))
            }
            Self::Heston(m, o, c) => {
                let t = |d| c.year_fraction(*o, d, None, None);
                if sampled {
                    m.advance_to(t(from))?;
                    let k = m.next_return(t(to))?;
                    Ok((k.expected_quadratic_variation, k.log_return_variance))
                } else {
                    Ok((m.expected_integrated_variance(t(from), t(to))?, T::zero()))
                }
            }
        }
    }
}
impl<T: Real> DatedVarianceSwap<T> {
    pub fn new(
        index: DatedEquityIndex,
        observations: VarianceObservations,
        payment: Date,
        annualization: VarianceAnnualization,
        variance_strike: T,
        signed_variance_notional: T,
    ) -> Result<Self> {
        Self::from_quote(
            index,
            observations,
            payment,
            annualization,
            VarianceTradeQuote::Decimal {
                strike: variance_strike,
                signed_notional: signed_variance_notional,
            },
        )
    }
    pub fn from_quote(
        index: DatedEquityIndex,
        observations: VarianceObservations,
        payment: Date,
        annualization: VarianceAnnualization,
        quote: VarianceTradeQuote<T>,
    ) -> Result<Self> {
        quote.validate()?;
        let (start, end, n) = match &observations {
            VarianceObservations::Continuous { start, end } => (*start, *end, 0),
            VarianceObservations::Sampled(v) => {
                if v.len() < 2
                    || v.windows(2).any(|p| p[0] >= p[1])
                    || v.iter().any(|&d| !index.is_valid_fixing_date(d))
                {
                    return Err(ErrKind::Terms);
                }
                (v[0], v[v.len() - 1], v.len() - 1)
            }
        };
        if start >= end || payment < end {
            return Err(ErrKind::Terms);
        }
        let annualizer = match annualization {
            VarianceAnnualization::Elapsed(dc) => {
                let t = dc.year_fraction(start, end, None, None);
                if !t.is_finite() || t <= 0. {
                    return Err(ErrKind::Terms);
                }
                w(1.) / t
            }
            VarianceAnnualization::ReturnsPerYear(r) if n != 0 && r.is_finite() && r > 0. => {
                w(r) / n as f64
            }
            _ => return Err(ErrKind::Terms),
        };
        Ok(Self {
            index,
            observations,
            payment,
            annualizer,
            quote,
        })
    }
    pub fn index(&self) -> &DatedEquityIndex {
        &self.index
    }
    pub fn payment_date(&self) -> Date {
        self.payment
    }
    pub fn observations(&self) -> &VarianceObservations {
        &self.observations
    }
    // A unit variation can round to zero even with representable currency
    // cash. Back off the common binary scale if intermediate risk overflows.
    fn cash_variations(
        &self,
        asof: Date,
        market: &VarianceSwapMarket<'_, T>,
        discount: Wide,
        volatility: bool,
        collect_returns: bool,
    ) -> Result<Variations<T>> {
        let face = self.quote.unit_scale() * self.annualizer;
        let mut power = if volatility {
            // The square root can restore a whole extra binary64 exponent range.
            1022
        } else {
            (face.exp2 - 1).max((face * discount).exp2 - 1).max(0)
        };
        loop {
            match ql_ad::TapeScope::rollback_on_err(|| {
                self.variations(asof, market, w(1.).scale_exp2(power), collect_returns)
            }) {
                Err(
                    ErrKind::Numerical
                    | ErrKind::EquityMarket(_)
                    | ErrKind::Heston(HestonMomentError::Numerical),
                ) if power > 0 => power /= 2,
                v => return v,
            }
        }
    }
    fn variations(
        &self,
        asof: Date,
        market: &VarianceSwapMarket<'_, T>,
        scale: Wide,
        collect_returns: bool,
    ) -> Result<Variations<T>> {
        let zero = T::zero();
        let one = T::one();
        let inv = w(1.) / scale;
        let (mut fixed, mut projected, mut unfinished) = (Vec::new(), Vec::new(), Vec::new());
        match &self.observations {
            VarianceObservations::Continuous { start, end } => {
                if asof > *start {
                    match market.history {
                        VarianceHistory::QuadraticVariation {
                            index,
                            from,
                            through,
                            variation,
                        } if index == &self.index
                            && from == *start
                            && through == asof.min(*end)
                            && variation.all_lanes_finite()
                            && variation.val() >= 0. =>
                        {
                            fixed.push((w(1.), [variation, one]))
                        }
                        VarianceHistory::QuadraticVariation { .. } => return Err(ErrKind::History),
                        _ => return Err(ErrKind::MissingVariation),
                    }
                }
                if asof < *end {
                    let (qv, _) = Projection::new(asof, market.dynamics, scale)?.window(
                        asof.max(*start),
                        *end,
                        false,
                    )?;
                    projected.push((inv, [qv, one]));
                }
            }
            VarianceObservations::Sampled(dates) => {
                let fixing = |d: Date| -> Result<T> {
                    match market.history {
                        VarianceHistory::Closes(h) if h.index() == &self.index => {
                            if let Some(z) = h.get(d) {
                                return Ok(T::from_f64(z));
                            }
                        }
                        VarianceHistory::None => (),
                        _ => return Err(ErrKind::History),
                    }
                    if d == asof
                        && market.todays_close == VarianceTodayClose::SpotIfUnpublished
                        && let Some(s) = market.spot
                    {
                        return positive(s);
                    }
                    Err(ErrKind::MissingFixing(d))
                };
                let mut projection = None;
                for pair in dates.windows(2) {
                    let (a, b) = (pair[0], pair[1]);
                    if b <= asof {
                        let (lr, e) = log_move(fixing(b)?, fixing(a)?)?;
                        square(&mut fixed, lr, e);
                        continue;
                    }
                    let (known, extra) = if a <= asof {
                        let prev = fixing(a)?;
                        let spot = market
                            .spot
                            .or_else(|| (a == asof).then_some(prev))
                            .ok_or(ErrKind::MissingMarket)?;
                        log_move(spot, prev)?
                    } else {
                        (zero, Wide::ZERO)
                    };
                    let from = asof.max(a);
                    if projection.is_none() {
                        projection = Some(Projection::new(asof, market.dynamics, scale)?);
                    }
                    let (qv, var) = projection.as_mut().unwrap().window(from, b, true)?;
                    let (r, q) = match self.index.return_type() {
                        EquityReturnType::ExcessReturn => (zero, zero),
                        kind => {
                            let r = market
                                .financing
                                .ok_or(ErrKind::MissingMarket)?
                                .log_discount_change(from, b)?;
                            let q = if kind == EquityReturnType::Price {
                                market
                                    .dividend_yield
                                    .map(|c| c.log_discount_change(from, b))
                                    .transpose()?
                                    .unwrap_or(zero)
                            } else {
                                zero
                            };
                            (r, q)
                        }
                    };
                    let det_pieces = [
                        (w(1.), [known]),
                        (w(1.), [q]),
                        (w(-1.), [r]),
                        (extra, [one]),
                    ];
                    let log_shift = finite(sum_products(&det_pieces))?;
                    let pieces = [
                        (w(1.), [known]),
                        (w(1.), [q]),
                        (w(-1.), [r]),
                        (-inv * 0.5, [qv]),
                        (extra, [one]),
                    ];
                    let mu = finite(sum_products(&pieces))?;
                    // Recover the low part without first subtracting near-equal log drifts.
                    let scale = w(1.).scale_exp2(if mu.val() == 0. {
                        1074
                    } else {
                        -w(mu.val()).exp2
                    });
                    let mut residual = [(Wide::ZERO, [1.]); 6];
                    for (dst, (k, [f])) in residual.iter_mut().zip(pieces) {
                        *dst = (scale * k, [f.val()]);
                    }
                    residual[5] = (-scale, [mu.val()]);
                    let low = w(sum_products(&residual)) / scale;
                    if collect_returns {
                        unfinished.push(UnfinishedReturn {
                            from,
                            to: b,
                            log_shift,
                            mean: mu,
                            mean_low: low,
                            variance: var,
                        });
                    }
                    projected.push((inv, [var, one]));
                    square(&mut projected, mu, low);
                }
            }
        }
        Ok(Variations {
            fixed,
            projected,
            unfinished,
            unit: inv,
        })
    }
    /// Risk-neutral mark given today's observations and state. A published
    /// as-of close takes priority for fixing the contract; a distinct live
    /// mark changes the uncompleted return, not that published denominator.
    pub fn price(
        &self,
        asof: Date,
        dates: SwapValuationDates,
        discount: &EquityDiscountCurve<T>,
        market: &VarianceSwapMarket<'_, T>,
    ) -> Result<DatedVarianceSwapValue<T>> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let zero = T::zero();
            let one = T::one();
            if !dates.valid(asof, discount.reference_date()) {
                return Err(ErrKind::Terms);
            }
            if !dates.entitled(self.payment) {
                return Ok(DatedVarianceSwapValue {
                    fixed_variation: zero,
                    projected_variation: zero,
                    fair_variance: None,
                    payment_amount: zero,
                    npv: zero,
                });
            }
            let (scale, df) = variance_discount_parts(discount, dates.npv_date, self.payment)?;
            let Variations {
                mut fixed,
                projected,
                ..
            } = self.cash_variations(asof, market, scale * df.val(), false, false)?;
            let fixed_variation = finite(sum_products(&fixed))?;
            let projected_variation = finite(sum_products(&projected))?;
            fixed.extend(projected);
            for (c, _) in &mut fixed {
                *c = *c * self.annualizer;
            }
            let fair = finite(sum_products(&fixed))?;
            let cash = self.quote.amount(&fixed, w(1.), one)?;
            Ok(DatedVarianceSwapValue {
                fixed_variation,
                projected_variation,
                fair_variance: Some(fair),
                payment_amount: cash,
                npv: self.quote.amount(&fixed, scale, df)?,
            })
        })
    }
}

pub mod strip;
pub use strip::*;
