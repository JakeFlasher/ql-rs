//! Two-sided, original-currency quotes on a nested ladder of dated YoY coupons.
//! The live marginal is identified from cash, not from an intersection of interpolants.
mod bounds;
mod global;
mod global_geometry;
use crate::{
    CpiInterpolation, DatedYoyCapFloor, DatedYoyCapFloorError, DatedYoyError, DatedYoyOptionlet,
    DatedYoyStrike, YoyHistory, YoySwapIndex, YoyVolModel,
    yoy_optionlet_stripper::lift_stripped_vol,
};
use bounds::Grid;
pub use global::*;
use ql_ad::{Dual, Real, ScaledJetCoeff as W, TapeScope};
use ql_curves::{CashflowDiscount, DatedCashflowError, SwapValuationDates, YieldTermStructure};
use ql_time::{Date, DayCounter};
use ql_vol::OptionletError;
use std::cmp::Ordering;
use thiserror::Error;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DatedYoyPremium<T: Real = f64> {
    pub strike: f64,
    pub is_cap: bool,
    /// Premium on the template's actual face(s), discounted to the common report date.
    pub pv: T,
}
pub struct DatedYoyQuoteSlice<'a, T: Real = f64> {
    /// Template strikes are replaced with each quoted strike. Coupon economics must be unchanged.
    pub trade: &'a DatedYoyCapFloor<T>,
    pub quotes: &'a [DatedYoyPremium<T>],
    /// Optional extra market information about the row's live fixing(s)
    /// (the single new live fixing in `calibrate_dated_yoy`, or the annuity-weighted
    /// live block forward in `calibrate_global_dated_yoy`), not the whole term's swap par.
    pub selected_forward: Option<T>,
}
/// Support of an integrable marginal law. A shifted-Black quote model also
/// requires a strictly positive shifted rate. Quoted YoY fixings used by the
/// dated trade must be greater than −1, even when testing unbounded normal premiums.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum YoyRateSupport {
    Unbounded,
    AtLeast(f64),
    Above(f64),
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DatedYoyCalibrationOptions {
    pub support: YoyRateSupport,
    /// Absolute monetary tolerance for redundant inputs, roundoff and final trade repricing.
    pub pv_tolerance: f64,
}
impl Default for DatedYoyCalibrationOptions {
    fn default() -> Self {
        Self {
            support: YoyRateSupport::Above(-1.),
            pv_tolerance: 1e-10,
        }
    }
}
/// Rounded endpoints; the flags distinguish attainable values from strict limits.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct YoyForwardBand {
    /// Largest marginal cash defect accepted as input roundoff (currency).
    pub roundoff_pv: f64,
    pub lower: f64,
    pub upper: f64,
    pub lower_attained: bool,
    pub upper_attained: bool,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum YoyForwardSource {
    Parity,
    Selected,
    ShapeBoundary,
    /// Distinct real bounds reconciled at the same quoted binary64 precision.
    RoundedBoundary,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum YoyVolNode<T: Real = f64> {
    Interior(T),
    ZeroBoundary,
    NotIdentified,
}
#[derive(Clone, Debug)]
pub struct DatedYoyFixing<T: Real = f64> {
    pub month: Date,
    pub vol_observation: Date,
    pub forward: T,
    pub source: YoyForwardSource,
    /// Same order as the fit's strike grid. Endpoints are not two-sided implied-vol Greeks.
    pub vols: Vec<YoyVolNode<T>>,
}
#[derive(Clone, Debug)]
pub struct DatedYoyRowFit<T: Real = f64> {
    pub cash_annuity: T,
    pub new_live_annuity: T,
    /// Largest marginal cash shape defect accepted as ordinary numerical roundoff.
    pub shape_roundoff_pv: f64,
    pub par_yoy_rate: Option<T>,
    /// Original cap/floor order and original currency units. On redundant quotes,
    /// pricing risk is conditional on the first shared pair (or supplied forward).
    pub repriced_pvs: Vec<T>,
    pub residuals: Vec<T>,
}
#[derive(Clone, Debug)]
pub struct DatedYoyFit<T: Real = f64> {
    pub strikes: Vec<f64>,
    pub fixings: Vec<DatedYoyFixing<T>>,
    pub rows: Vec<DatedYoyRowFit<T>>,
}
impl<T: Real> DatedYoyFit<T> {
    pub fn forecast(&self, month: Date) -> Result<T, DatedYoyCapFloorError> {
        self.fixings
            .iter()
            .find(|f| f.month == month)
            .map(|f| f.forward)
            .ok_or(DatedYoyCapFloorError::InvalidTerms)
    }
    /// Exact quoted nodes only, with no off-grid smile or slope assumed.
    pub fn vol_node(&self, obs: Date, k: f64) -> Option<YoyVolNode<T>> {
        let i = self
            .strikes
            .binary_search_by(|x| x.total_cmp(&canonical(k)))
            .ok()?;
        self.fixings
            .iter()
            .find(|p| p.vol_observation == obs)?
            .vols
            .get(i)
            .copied()
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum YoyIdentificationLimit {
    /// This terminal row leaves a range of forward means.
    Ambiguous,
    /// Several newly live fixings: only their positive-annuity weighted mean is constrained.
    AggregateOnly,
    /// A later row could further constrain this prefix: not a projection of the full ladder.
    IncompletePrefix,
    /// A mean pinned by active inequalities has no unique unrestricted quote tangent.
    ShapeBoundaryRisk,
    /// A positive real interval is narrower than one reported rate ulp.
    ResolutionLimited,
}
#[derive(Clone, Debug)]
pub enum DatedYoyCalibration<T: Real = f64> {
    Fitted(DatedYoyFit<T>),
    Unresolved {
        prefix: DatedYoyFit<T>,
        row: usize,
        months: Vec<Date>,
        new_live_annuity: T,
        conditional_band: YoyForwardBand,
        reason: YoyIdentificationLimit,
    },
}
#[derive(Debug, Error)]
pub enum DatedYoyCalibrationError {
    #[error("invalid market, dated unit-gearing/zero-spread flat quoted YoY coupon or input quote")]
    InvalidInput,
    #[error("dated coupon ladders do not share an identical original prefix")]
    NonNested,
    #[error("duplicate quote or incomplete common strike union")]
    QuoteGrid,
    #[error("incompatible raw parity or chosen forward")]
    Parity,
    #[error("unattainable marginal price, spread, butterfly or tail")]
    StaticArbitrage,
    #[error("cannot represent the market result or reprice an original premium within tolerance")]
    Numerical,
    #[error(transparent)]
    Trade(#[from] DatedYoyCapFloorError),
    #[error(transparent)]
    Observation(#[from] DatedYoyError),
    #[error(transparent)]
    Discount(#[from] DatedCashflowError),
    #[error(transparent)]
    Optionlet(#[from] OptionletError),
}
use DatedYoyCalibrationError as E;
type R<V> = std::result::Result<V, E>;
fn canonical(x: f64) -> f64 {
    if x == 0. { 0. } else { x }
}
fn w(x: f64) -> W {
    W::from_f64(x)
}
fn cmp(a: W, b: W) -> Ordering {
    if a.hi.is_infinite() || b.hi.is_infinite() {
        a.hi.partial_cmp(&b.hi).unwrap()
    } else {
        (a - b).hi.partial_cmp(&0.).unwrap()
    }
}
#[derive(Clone, Copy, Default)]
struct Pair<T> {
    cap: Option<T>,
    floor: Option<T>,
}

fn effective_support<T: Real>(s: YoyRateSupport, m: YoyVolModel<T>) -> R<YoyRateSupport> {
    use YoyRateSupport::*;
    if matches!(s,AtLeast(x)|Above(x) if !x.is_finite()) {
        return Err(E::InvalidInput);
    }
    let shift = match m {
        YoyVolModel::Bachelier => return Ok(s),
        YoyVolModel::Black => 0.,
        YoyVolModel::ShiftedBlack { shift } => {
            if !shift.all_lanes_finite() || shift.val() < 0. {
                return Err(E::InvalidInput);
            }
            shift.val()
        }
    };
    Ok(match s {
        AtLeast(x) | Above(x) if x > -shift => s,
        _ => Above(-shift),
    })
}
fn detached<T: Real, U: Real>(m: YoyVolModel<T>) -> YoyVolModel<U> {
    match m {
        YoyVolModel::Black => YoyVolModel::Black,
        YoyVolModel::Bachelier => YoyVolModel::Bachelier,
        YoyVolModel::ShiftedBlack { shift } => YoyVolModel::ShiftedBlack {
            shift: U::from_f64(shift.val()),
        },
    }
}
enum Fixing {
    Unknown(Date),
    Error(DatedYoyError),
}
impl From<DatedYoyError> for Fixing {
    fn from(e: DatedYoyError) -> Self {
        Self::Error(e)
    }
}
fn volatile<T: Real>(
    model: YoyVolModel<T>,
    f: T,
    k: f64,
    expiry: f64,
    q: Pair<T>,
    a: T,
    tol: f64,
) -> R<YoyVolNode<T>> {
    let call = k >= f.val();
    let k_t = T::from_f64(k);
    let diff = f - k;
    let cost = if call {
        q.cap.or_else(|| q.floor.map(|x| diff.mul_add(a, x)))
    } else {
        q.floor.or_else(|| q.cap.map(|x| (-diff).mul_add(a, x)))
    }
    .ok_or(E::QuoteGrid)?;
    if !cost.all_lanes_finite() || cost.val() < -tol {
        return Err(E::StaticArbitrage);
    }
    let shifted_zero = match model {
        YoyVolModel::Black => k == 0.,
        YoyVolModel::ShiftedBlack { shift } => k + shift.val() == 0.,
        _ => false,
    };
    if expiry == 0. || shifted_zero {
        return if cost.val().abs() <= tol {
            Ok(YoyVolNode::NotIdentified)
        } else {
            Err(E::StaticArbitrage)
        };
    }
    if cost.val() <= 0. {
        return Ok(YoyVolNode::ZeroBoundary);
    }
    let u = cost / a;
    if !u.all_lanes_finite() || u.val() <= 0. {
        return Err(E::Numerical);
    }
    let root = detached::<T, f64>(model).implied_vol(f.val(), k, expiry, u.val(), call)?;
    let v = detached::<T, Dual<1>>(model).unit_price(
        Dual::from_value(f.val()),
        Dual::from_value(k),
        expiry,
        Dual::variable(root, 0),
        call,
    )?;
    if !v.all_lanes_finite() || v.d[0] <= 0. || root <= 0. {
        return Err(E::Numerical);
    }
    Ok(YoyVolNode::Interior(lift_stripped_vol(
        root,
        v.d[0],
        |vol| Ok(model.unit_price(f, k_t, expiry, vol, call)? - u),
        || E::Numerical,
    )?))
}

struct Book<'a, T: Real, D: ?Sized> {
    date: Date,
    history: YoyHistory<'a>,
    d: &'a D,
    dc: &'a DayCounter,
    dates: SwapValuationDates,
    model: YoyVolModel<T>,
    base: Date,
    vc: &'a DayCounter,
}
impl<T: Real, D: YieldTermStructure<T> + ?Sized> Book<'_, T, D> {
    fn price(
        &self,
        index: &YoySwapIndex,
        rows: &[DatedYoyOptionlet<T>],
        fit: &DatedYoyFit<T>,
        k: f64,
        call: bool,
    ) -> R<T> {
        if rows.is_empty() {
            return Ok(T::zero());
        }
        let strike = if call {
            DatedYoyStrike::Cap(T::from_f64(k))
        } else {
            DatedYoyStrike::Floor(T::from_f64(k))
        };
        let priced = DatedYoyCapFloor::from_optionlets(
            index.clone(),
            CpiInterpolation::Flat,
            rows.iter()
                .map(|r| DatedYoyOptionlet {
                    strikes: strike,
                    ..*r
                })
                .collect(),
        )?
        .price(
            self.date,
            self.history,
            self.d,
            self.dc,
            self.dates,
            self.model,
            self.base,
            self.vc,
            |m| fit.forecast(m),
            None,
            |d, k| match fit.vol_node(d, k.val()) {
                Some(YoyVolNode::Interior(v)) => Ok(v),
                Some(YoyVolNode::ZeroBoundary | YoyVolNode::NotIdentified) => Ok(T::zero()),
                None => Err(OptionletError::InvalidInput),
            },
        )?;
        Ok(priced.npv)
    }
}
struct QuotedRow<T> {
    quotes: Vec<Pair<T>>,
    order: Vec<usize>,
    handles: Vec<usize>,
}
fn resolve_market<T: Real>(
    market: &[DatedYoyQuoteSlice<'_, T>],
    ks: &[f64],
) -> R<Vec<QuotedRow<T>>> {
    let mut before: &[DatedYoyOptionlet<T>] = &[];
    let mut out = Vec::with_capacity(market.len());
    for m in market {
        let index = m.trade.index();
        let rows = m.trade.optionlets();
        if index != market[0].trade.index()
            || !matches!(index, YoySwapIndex::Quoted(_))
            || m.trade.interpolation() != CpiInterpolation::Flat
            || m.selected_forward
                .is_some_and(|x| !x.all_lanes_finite() || x.val() <= -1.)
            || rows.iter().any(|r| {
                r.gearing.val() != 1.
                    || r.spread.val() != 0.
                    || r.gearing.has_nonzero_derivative_lanes()
                    || r.spread.has_nonzero_derivative_lanes()
                    || r.observation.latest_month() != r.observation.first_month()
                    || r.vol_observation_date != r.observation.first_month()
            })
        {
            return Err(E::InvalidInput);
        }
        if rows.len() <= before.len()
            || before.iter().zip(rows).any(|(a, b)| {
                DatedYoyOptionlet {
                    strikes: b.strikes,
                    ..*a
                } != *b
            })
            || rows.windows(2).any(|v| {
                v[0].accrual_end > v[1].accrual_start || v[0].payment_date > v[1].payment_date
            })
        {
            return Err(E::NonNested);
        }

        let mut quotes = vec![Pair::<T>::default(); ks.len()];
        let mut order = vec![];
        let mut handles = vec![];
        for q in m.quotes {
            if !q.pv.all_lanes_finite() || q.pv.val() < 0. || !q.strike.is_finite() {
                return Err(E::InvalidInput);
            }
            let i = ks
                .binary_search_by(|k| k.total_cmp(&canonical(q.strike)))
                .map_err(|_| E::QuoteGrid)?;
            let p = &mut quotes[i];
            if p.cap.is_none() && p.floor.is_none() {
                order.push(i);
            }
            let slot = if q.is_cap { &mut p.cap } else { &mut p.floor };
            if slot.replace(q.pv).is_some() {
                return Err(E::QuoteGrid);
            }
            handles.push(i);
        }
        if order.len() != ks.len() {
            return Err(E::QuoteGrid);
        }
        for r in &rows[before.len()..] {
            if r.observation.latest_month()
                > index
                    .cpi_index()
                    .availability_month(r.payment_date)
                    .map_err(DatedYoyError::from)?
            {
                return Err(E::InvalidInput);
            }
        }
        out.push(QuotedRow {
            quotes,
            order,
            handles,
        });
        before = rows;
    }
    Ok(out)
}

type Observation<T> = (DatedYoyOptionlet<T>, T, Option<T>);
fn observations<T: Real, D: YieldTermStructure<T> + ?Sized>(
    rows: &[DatedYoyOptionlet<T>],
    index: &YoySwapIndex,
    as_of: Date,
    history: YoyHistory<'_>,
    dates: SwapValuationDates,
    d: &CashflowDiscount<'_, T, D>,
) -> R<Vec<Observation<T>>> {
    let mut out = vec![];
    for row in rows {
        if !dates.entitled(row.payment_date) {
            continue;
        }
        if !index.accepts(history) {
            return Err(E::InvalidInput);
        }
        let weight = d.at(row.payment_date)? * (row.notional * row.accrual_fraction);
        if !weight.all_lanes_finite() || weight.val() <= 0. {
            return Err(E::Numerical);
        }
        let rate = match row
            .observation
            .rate::<T, Fixing>(as_of, history, |month| Err(Fixing::Unknown(month)))
        {
            Ok(v) => Some(v),
            Err(Fixing::Unknown(m)) if m == row.observation.first_month() => None,
            Err(Fixing::Unknown(_)) => return Err(E::InvalidInput),
            Err(Fixing::Error(e)) => return Err(e.into()),
        };
        out.push((*row, weight, rate));
    }
    Ok(out)
}

/// Identify each new live annual fixing conditional on the fitted prefix, test
/// its marginal call shape, and reprice every original side on the dated leg.
/// No annual interpolation across missing tenors or strike interpolation into
/// a missing quote is assumed. The first paired strike is the risk anchor;
/// other observed sides are original cash constraints, not independent free vegas.
#[allow(clippy::too_many_arguments)]
pub fn calibrate_dated_yoy<T: Real, D: YieldTermStructure<T> + ?Sized>(
    market: &[DatedYoyQuoteSlice<'_, T>],
    as_of: Date,
    history: YoyHistory<'_>,
    discount: &D,
    discount_clock: &DayCounter,
    dates: SwapValuationDates,
    model: YoyVolModel<T>,
    vol_base_date: Date,
    vol_clock: &DayCounter,
    options: DatedYoyCalibrationOptions,
) -> R<DatedYoyCalibration<T>> {
    calibrate_dated_yoy_impl(
        market,
        as_of,
        history,
        discount,
        discount_clock,
        dates,
        model,
        vol_base_date,
        vol_clock,
        options,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
fn calibrate_dated_yoy_impl<T: Real, D: YieldTermStructure<T> + ?Sized>(
    market: &[DatedYoyQuoteSlice<'_, T>],
    as_of: Date,
    history: YoyHistory<'_>,
    discount: &D,
    discount_clock: &DayCounter,
    dates: SwapValuationDates,
    model: YoyVolModel<T>,
    vol_base_date: Date,
    vol_clock: &DayCounter,
    options: DatedYoyCalibrationOptions,
    distribute_multi_live: bool,
) -> R<DatedYoyCalibration<T>> {
    TapeScope::rollback_on_err(|| {
        if market.is_empty()
            || !dates.valid(as_of, discount.reference_date())
            || !options.pv_tolerance.is_finite()
            || options.pv_tolerance < 0.
        {
            return Err(E::InvalidInput);
        }
        let support = effective_support(options.support, model)?;
        let tol = options.pv_tolerance;
        let book = Book {
            date: as_of,
            history,
            d: discount,
            dc: discount_clock,
            dates,
            model,
            base: vol_base_date,
            vc: vol_clock,
        };
        let d = CashflowDiscount::new(discount, discount_clock, dates.npv_date)?;
        let mut strikes: Vec<_> = market[0]
            .quotes
            .iter()
            .map(|q| canonical(q.strike))
            .collect();
        strikes.sort_by(f64::total_cmp);
        strikes.dedup();
        if strikes.is_empty() {
            return Err(E::QuoteGrid);
        }
        let inputs = resolve_market(market, &strikes)?;
        let mut fit = DatedYoyFit {
            strikes,
            rows: vec![],
            fixings: vec![],
        };
        let n = fit.strikes.len();
        let mut before: &[DatedYoyOptionlet<T>] = &[];
        let mut previous = vec![(T::zero(), T::zero()); n];
        let mut total_a = T::zero();
        let mut floating = T::zero();
        for (j, m) in market.iter().enumerate() {
            let index = m.trade.index();
            let rows = m.trade.optionlets();
            let add = &rows[before.len()..];
            let mut known = Vec::new();
            let mut live = Vec::new();
            let mut a = T::zero();
            for (row, weight, rate) in observations(add, index, as_of, history, dates, &d)? {
                total_a += weight;
                if let Some(v) = rate {
                    known.push(row);
                    floating = v.mul_add(weight, floating);
                } else {
                    let month = row.observation.first_month();
                    if fit.fixings.last().is_some_and(|p| p.month >= month)
                        || live.last().is_some_and(|p: &Date| *p >= month)
                    {
                        return Err(E::NonNested);
                    }
                    a += weight;
                    live.push(month);
                }
            }
            if !a.all_lanes_finite() || !total_a.all_lanes_finite() {
                return Err(E::Numerical);
            }
            let mut prefix = Vec::with_capacity(n);
            for (&k, &(c, p)) in fit.strikes.iter().zip(&previous) {
                prefix.push((
                    c + book.price(index, &known, &fit, k, true)?,
                    p + book.price(index, &known, &fit, k, false)?,
                ));
            }
            let net: Vec<_> = inputs[j]
                .quotes
                .iter()
                .zip(&prefix)
                .map(|(p, (c, f))| Pair {
                    cap: p.cap.map(|v| v - *c),
                    floor: p.floor.map(|v| v - *f),
                })
                .collect();
            if net.iter().any(|q| {
                q.cap
                    .into_iter()
                    .chain(q.floor)
                    .any(|x| !x.all_lanes_finite())
            }) {
                return Err(E::Numerical);
            }
            let mut shape_roundoff_pv = 0.;
            if !distribute_multi_live && live.len() > 1 && m.selected_forward.is_some() {
                return Err(E::InvalidInput);
            }
            if !live.is_empty() {
                let unit: Vec<_> = net
                    .iter()
                    .map(|p| Pair {
                        cap: p.cap.map(|x| w(x.val()) / a.val()),
                        floor: p.floor.map(|x| w(x.val()) / a.val()),
                    })
                    .collect();
                let shape = Grid::new(&fit.strikes, &unit, support);
                let scale = m
                    .quotes
                    .iter()
                    .map(|q| q.pv.val())
                    .chain(prefix.iter().flat_map(|(c, p)| [c.val(), p.val()]))
                    .fold(0., f64::max);
                let eps = w(tol.min(scale * (64. * f64::EPSILON))) / a.val();
                let mut observed = None;
                for &i in &inputs[j].order {
                    if let (Some(c), Some(p)) = (net[i].cap, net[i].floor) {
                        let f = (c - p) / a + fit.strikes[i];
                        if !f.all_lanes_finite() {
                            return Err(E::Numerical);
                        }
                        let anchor = *observed.get_or_insert(f);
                        let discrepancy = (w(anchor.val()) - w(fit.strikes[i])) * a.val()
                            - (w(c.val()) - w(p.val()));
                        if cmp(discrepancy, w(tol)).is_gt() || cmp(discrepancy, -w(tol)).is_lt() {
                            return Err(E::Parity);
                        }
                    }
                }
                if let (Some(f), Some(s)) = (observed, m.selected_forward)
                    && ((f.val() - s.val()) * a.val()).abs() > tol
                {
                    return Err(E::Parity);
                }
                let anchor = observed.or(m.selected_forward);
                let (f, source) = if let Some(f) = anchor {
                    shape.at(f.val(), eps)?;
                    if !distribute_multi_live && live.len() > 1 {
                        let band = if observed.is_some() {
                            YoyForwardBand {
                                roundoff_pv: 0.,
                                lower: f.val(),
                                upper: f.val(),
                                lower_attained: true,
                                upper_attained: true,
                            }
                        } else {
                            shape.band(eps)?.view(a.val())
                        };
                        return Ok(DatedYoyCalibration::Unresolved {
                            prefix: fit,
                            row: j,
                            months: live,
                            new_live_annuity: a,
                            conditional_band: band,
                            reason: if j + 1 < market.len() {
                                YoyIdentificationLimit::IncompletePrefix
                            } else {
                                YoyIdentificationLimit::AggregateOnly
                            },
                        });
                    }
                    (
                        f,
                        if observed.is_some() {
                            YoyForwardSource::Parity
                        } else {
                            YoyForwardSource::Selected
                        },
                    )
                } else {
                    let band = shape.band(eps)?;
                    let rounded = band.lo.v.to_f64() == band.hi.v.to_f64();
                    let tight = band.lo.closed && band.hi.closed && rounded;
                    let active = a.has_nonzero_derivative_lanes()
                        || net.iter().any(|q| {
                            q.cap
                                .into_iter()
                                .chain(q.floor)
                                .any(|x| x.has_nonzero_derivative_lanes())
                        })
                        || matches!(model,YoyVolModel::ShiftedBlack{shift} if shift.has_nonzero_derivative_lanes());
                    if !tight || active || (!distribute_multi_live && live.len() > 1) {
                        let reason = if j + 1 < market.len() {
                            YoyIdentificationLimit::IncompletePrefix
                        } else if live.len() > 1 {
                            YoyIdentificationLimit::AggregateOnly
                        } else if tight {
                            YoyIdentificationLimit::ShapeBoundaryRisk
                        } else if rounded {
                            YoyIdentificationLimit::ResolutionLimited
                        } else {
                            YoyIdentificationLimit::Ambiguous
                        };
                        return Ok(DatedYoyCalibration::Unresolved {
                            prefix: fit,
                            row: j,
                            months: live,
                            new_live_annuity: a,
                            conditional_band: band.view(a.val()),
                            reason,
                        });
                    }
                    (
                        T::from_f64(band.lo.v.to_f64()),
                        if !cmp(band.lo.v, band.hi.v).is_eq() || !band.roundoff.is_zero() {
                            YoyForwardSource::RoundedBoundary
                        } else {
                            YoyForwardSource::ShapeBoundary
                        },
                    )
                };
                shape_roundoff_pv = (shape.at(f.val(), eps)? * a.val()).to_f64();
                if f.val() <= -1. {
                    return Err(E::InvalidInput);
                }
                for &month in &live {
                    let t = if month > vol_base_date {
                        vol_clock.year_fraction(vol_base_date, month, None, None)
                    } else {
                        0.
                    };
                    if !t.is_finite() || t < 0. {
                        return Err(E::InvalidInput);
                    }
                    let vols = fit
                        .strikes
                        .iter()
                        .zip(&net)
                        .map(|(&k, &p)| volatile(model, f, k, t, p, a, tol))
                        .collect::<R<Vec<_>>>()?;
                    fit.fixings.push(DatedYoyFixing {
                        month,
                        vol_observation: month,
                        forward: f,
                        source,
                        vols,
                    });
                }
                floating = f.mul_add(a, floating);
            } else if m.selected_forward.is_some() {
                return Err(E::InvalidInput);
            }
            let mut priced = Vec::with_capacity(n);
            for &k in &fit.strikes {
                priced.push((
                    book.price(index, rows, &fit, k, true)?,
                    book.price(index, rows, &fit, k, false)?,
                ));
            }
            let mut costs = priced.clone();
            let mut repriced_pvs = Vec::with_capacity(m.quotes.len());
            let mut residuals = Vec::with_capacity(m.quotes.len());
            for (q, &i) in m.quotes.iter().zip(&inputs[j].handles) {
                // Subtract original observed currency at the next maturity; a missing
                // side may be filled only by this fitted dated coupon engine.
                let v = if q.is_cap {
                    costs[i].0 = q.pv;
                    priced[i].0
                } else {
                    costs[i].1 = q.pv;
                    priced[i].1
                };
                let e = v - q.pv;
                if !e.all_lanes_finite() || e.val().abs() > tol {
                    return Err(E::Numerical);
                }
                repriced_pvs.push(v);
                residuals.push(e);
            }
            if !floating.all_lanes_finite() {
                return Err(E::Numerical);
            }
            fit.rows.push(DatedYoyRowFit {
                cash_annuity: total_a,
                new_live_annuity: a,
                shape_roundoff_pv,
                par_yoy_rate: (total_a.val() > 0.).then(|| floating / total_a),
                repriced_pvs,
                residuals,
            });
            previous = costs;
            before = rows;
        }
        Ok(DatedYoyCalibration::Fitted(fit))
    })
}
