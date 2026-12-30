//! `OptionletStripper2`: reconcile 1D ATM cap/floor term volatilities onto a
//! stripped 2D optionlet volatility surface via additive spread adjustments.

use crate::dated_optionlet_strip::StripLeg;
use crate::{
    DatedStripPeriod, OptionletError, OptionletModel, OptionletSurfaceError,
    StrippedOptionletSurface,
};
use ql_ad::{ScaledJetCoeff as Wide, sum_products};
use ql_curves::{
    CashflowDiscount, DatedCashflowError, RateIndex, RateIndexError, YieldTermStructure,
};
use ql_instruments::{
    IborCoupon, IborCouponConvention, IborCouponError, IborCouponForecast, IndexMarket,
    OvernightCoupon, OvernightCouponError,
};
use ql_math::{Interpolator1D, LinearInterpolator, try_brent_solve};
use ql_time::{
    BitsetCalendar, BusinessDayConvention, Date, DateGenerationRule, DayCounter, Period,
    ScheduleBuilder, TimeError,
};
use std::ops::Range;
use std::sync::Arc;
use thiserror::Error;

/// Typed errors for `OptionletStripper2` ATM cap/floor reconciliation.
#[derive(Debug, Error)]
pub enum OptionletStripper2Error {
    #[error("expected at least one ATM cap/floor benchmark with increasing optionlet coverage")]
    InvalidBenchmarks,
    #[error("ATM cap/floor benchmark {0} contains no live optionlets")]
    EmptyCapLeg(usize),
    #[error("invalid ATM term volatility or optionlet period at benchmark {0}")]
    InvalidQuote(usize),
    #[error("ATM cap/floor benchmark {0} extends beyond the base optionlet surface")]
    OutOfSurfaceDomain(usize),
    #[error(
        "front-stub ATM cap/floor {0} fixing before the first optionlet node requires at least two nodes"
    )]
    InsufficientNodesForFrontStub(usize),
    #[error("ATM cap/floor price at benchmark {0} is below the minimum nonnegative-vol price")]
    BelowMinimumPrice(usize),
    #[error("failed to bracket or solve volatility spread at benchmark {0}")]
    NoConvergence(usize),
    #[error("conflicting duplicate ATM strikes in knot-insertion mode at benchmark {0}")]
    ConflictingAtmStrike(usize),
    #[error(transparent)]
    Calendar(#[from] TimeError),
    #[error(transparent)]
    Index(#[from] RateIndexError),
    #[error(transparent)]
    Coupon(#[from] IborCouponError),
    #[error(transparent)]
    Overnight(#[from] OvernightCouponError),
    #[error(transparent)]
    Discount(#[from] DatedCashflowError),
    #[error(transparent)]
    Optionlet(#[from] OptionletError),
    #[error(transparent)]
    Surface(#[from] OptionletSurfaceError),
}

/// Strategy for applying solved ATM spread adjustments onto the 2D optionlet grid.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OptionletStripper2Mode {
    /// Solve sequential additive spreads $\Delta \sigma_j$ across intermediate
    /// caplet groups $[c_{j-1}, c_j)$ and shift each group's optionlet smile rows
    /// in parallel with a zero floor at each knot, preserving a rectangular `StrippedOptionletSurface` and
    /// repricing every ATM cap exactly even when ATM strikes coincide.
    #[default]
    PiecewiseGroupSpread,
    /// Upstream QuantLib `OptionletStripper2` mode: solve independent prefix
    /// spreads against the unadjusted surface and insert `(K_ATM_j, vol + spread_j)`
    /// knots into optionlet smiles `0..c_j`. A conflicting value at an existing
    /// strike, including an original market knot, is rejected.
    QuantLibKnotInsert,
}

/// Resolved 1D ATM cap/floor term volatility benchmark leg.
#[derive(Clone, Debug, PartialEq)]
pub struct AtmCapFloorBenchmark {
    pub periods: Vec<DatedStripPeriod>,
    pub atm_term_vol: f64,
}

impl AtmCapFloorBenchmark {
    pub fn new(
        periods: Vec<DatedStripPeriod>,
        atm_term_vol: f64,
    ) -> Result<Self, OptionletStripper2Error> {
        let benchmark = Self {
            periods,
            atm_term_vol,
        };
        benchmark.validate(0)?;
        Ok(benchmark)
    }

    fn validate(&self, j: usize) -> Result<(), OptionletStripper2Error> {
        if self.periods.is_empty() {
            return Err(OptionletStripper2Error::EmptyCapLeg(j));
        }
        if !self.atm_term_vol.is_finite()
            || self.atm_term_vol < 0.
            || self
                .periods
                .iter()
                .enumerate()
                .any(|(i, p)| !p.valid_after(self.periods[..i].last()))
        {
            return Err(OptionletStripper2Error::InvalidQuote(j));
        }
        Ok(())
    }

    /// Build a spot-starting IBOR ATM cap benchmark of length `cap_tenor` (excluding
    /// the first spot-fixed coupon, matching standard IBOR cap market conventions).
    #[allow(clippy::too_many_arguments)]
    pub fn from_ibor_tenor<
        F: YieldTermStructure<f64> + ?Sized,
        D: YieldTermStructure<f64> + ?Sized,
    >(
        as_of: Date,
        vol_reference: Date,
        vol_clock: &DayCounter,
        index: Arc<RateIndex>,
        cap_tenor: Period,
        atm_term_vol: f64,
        payment_lag: u32,
        forecast: IborCouponForecast,
        market: &IndexMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
    ) -> Result<Self, OptionletStripper2Error> {
        if index.is_overnight() || market.as_of != as_of {
            return Err(OptionletStripper2Error::InvalidBenchmarks);
        }
        let lag =
            i32::try_from(payment_lag).map_err(|_| OptionletStripper2Error::InvalidBenchmarks)?;
        let cal = Arc::new(index.fixing_calendar().clone());
        let bdc = index.business_day_convention();
        let spot = index.value_date(cal.try_adjust(as_of, BusinessDayConvention::Following)?)?;
        let end = spot.try_add_period(cap_tenor, false)?;
        if end <= spot {
            return Err(OptionletStripper2Error::EmptyCapLeg(0));
        }
        let sched = ScheduleBuilder::new(spot, end, index.tenor(), cal.clone())
            .convention(bdc)
            .termination_convention(bdc)
            .rule(DateGenerationRule::Backward)
            .end_of_month(false)
            .try_build()?;
        if sched.len() <= 2 {
            // Only the spot-fixed first period exists -> zero live optionlets.
            return Err(OptionletStripper2Error::EmptyCapLeg(0));
        }
        let refs = sched.floating_coupon_reference_periods(index.tenor(), sched.convention)?;
        let disc = CashflowDiscount::new(discount, discount_clock, discount.reference_date())?;
        let mut periods = Vec::with_capacity(sched.len() - 2);
        for (w, r) in sched.dates().windows(2).zip(refs).skip(1) {
            let pay = cal.try_advance(w[1], Period::Days(lag), bdc, false)?;
            let coupon = IborCoupon::resolve(
                index.clone(),
                w[0],
                w[1],
                pay,
                index.day_counter().clone(),
                Some(r),
                IborCouponConvention {
                    forecast,
                    ..Default::default()
                },
            )?;
            let fixing = coupon.fixing_date();
            let expiry = vol_clock.year_fraction(vol_reference, fixing, None, None);
            if fixing <= as_of || fixing <= vol_reference || !expiry.is_finite() || expiry <= 0. {
                return Err(OptionletStripper2Error::InvalidQuote(0));
            }
            periods.push(DatedStripPeriod {
                fixing,
                payment: pay,
                expiry,
                accrual: coupon.accrual_fraction(),
                forward: coupon.value(market, 1., 1., 0.)?.fixing,
                discount: disc.at(pay)?,
            });
        }
        Self::new(periods, atm_term_vol)
    }

    /// Build a compounded overnight ATM cap benchmark starting on `vol_reference`
    /// with coupon frequency `optionlet_frequency`.
    #[allow(clippy::too_many_arguments)]
    pub fn from_overnight_tenor<
        F: YieldTermStructure<f64> + ?Sized,
        D: YieldTermStructure<f64> + ?Sized,
    >(
        vol_reference: Date,
        vol_clock: &DayCounter,
        index: Arc<RateIndex>,
        calendar: Arc<BitsetCalendar>,
        convention: BusinessDayConvention,
        optionlet_frequency: Period,
        cap_tenor: Period,
        atm_term_vol: f64,
        payment_lag: u32,
        market: &IndexMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
    ) -> Result<Self, OptionletStripper2Error> {
        if !index.is_overnight() {
            return Err(OptionletStripper2Error::InvalidBenchmarks);
        }
        let lag =
            i32::try_from(payment_lag).map_err(|_| OptionletStripper2Error::InvalidBenchmarks)?;
        let end = calendar.try_advance(vol_reference, cap_tenor, convention, false)?;
        if end <= vol_reference {
            return Err(OptionletStripper2Error::EmptyCapLeg(0));
        }
        let sched = ScheduleBuilder::new(vol_reference, end, optionlet_frequency, calendar.clone())
            .convention(convention)
            .termination_convention(convention)
            .rule(DateGenerationRule::Forward)
            .end_of_month(false)
            .try_build()?;
        if sched.len() < 2 {
            return Err(OptionletStripper2Error::EmptyCapLeg(0));
        }
        let disc = CashflowDiscount::new(discount, discount_clock, discount.reference_date())?;
        let mut periods = Vec::with_capacity(sched.len() - 1);
        for w in sched.dates().windows(2) {
            let pay = calendar.try_advance(w[1], Period::Days(lag), convention, false)?;
            let coupon = OvernightCoupon::resolve(
                index.clone(),
                w[0],
                w[1],
                pay,
                index.day_counter().clone(),
                Default::default(),
            )?;
            let fixing = coupon
                .resets()
                .last()
                .ok_or(OptionletStripper2Error::EmptyCapLeg(0))?
                .observation
                .fixing_date;
            let expiry = vol_clock.year_fraction(vol_reference, fixing, None, None);
            let (val, all_known) = coupon.value_with_status(market, 1., 1., 0.)?;
            if all_known
                || fixing <= market.as_of
                || fixing <= vol_reference
                || !expiry.is_finite()
                || expiry <= 0.
            {
                return Err(OptionletStripper2Error::InvalidQuote(0));
            }
            periods.push(DatedStripPeriod {
                fixing,
                payment: pay,
                expiry,
                accrual: coupon.accrual_fraction(),
                forward: val.effective_index_rate,
                discount: disc.at(pay)?,
            });
        }
        Self::new(periods, atm_term_vol)
    }

    /// Par swap/cap ATM rate $K_{\text{ATM}} = \frac{\sum \delta_k D_k f_k}{\sum \delta_k D_k}$.
    pub fn atm_strike(&self) -> Result<f64, OptionletStripper2Error> {
        self.validate(0)?;
        self.strike(0)
    }

    fn strike(&self, j: usize) -> Result<f64, OptionletStripper2Error> {
        let weights = self.periods.iter().map(annuity).collect::<Vec<_>>();
        let total = weights.iter().copied().fold(Wide::ZERO, |a, b| a + b);
        let terms = self
            .periods
            .iter()
            .zip(weights)
            .map(|(p, w)| (w / total, [p.forward]))
            .collect::<Vec<_>>();
        let k = sum_products(&terms);
        k.is_finite()
            .then_some(k)
            .ok_or(OptionletStripper2Error::InvalidQuote(j))
    }

    /// Target unit-notional ATM cap price at `atm_strike` under flat `atm_term_vol`.
    pub fn target_price(
        &self,
        model: OptionletModel<f64>,
        atm_strike: f64,
    ) -> Result<f64, OptionletStripper2Error> {
        self.validate(0)?;
        self.cap_pv(model, atm_strike, |_| Ok(self.atm_term_vol))
    }

    fn cap_pv(
        &self,
        model: OptionletModel<f64>,
        strike: f64,
        mut sigma: impl FnMut(Date) -> Result<f64, OptionletStripper2Error>,
    ) -> Result<f64, OptionletStripper2Error> {
        let mut pv = Wide::ZERO;
        for p in &self.periods {
            pv = pv + mark(model, p, strike, sigma(p.fixing)?)?.pv(true);
        }
        checked_price(pv, 0)
    }
}

fn checked_price(pv: Wide, j: usize) -> Result<f64, OptionletStripper2Error> {
    let pv = pv.to_f64();
    (pv.is_finite() && pv >= 0.)
        .then_some(pv)
        .ok_or(OptionletStripper2Error::InvalidQuote(j))
}

fn mark(
    model: OptionletModel,
    p: &DatedStripPeriod,
    strike: f64,
    vol: f64,
) -> Result<StripLeg, OptionletError> {
    StripLeg::new(model, p.forward, strike, p.expiry, annuity(p), vol)
}

fn annuity(p: &DatedStripPeriod) -> Wide {
    Wide::from_f64(p.accrual) * p.discount
}

// A small positive fitted volatility can be less than one ulp of
// the downward spread. Keep the final correction through knot insertion.
#[derive(Clone, Copy)]
struct Shift(f64, f64);
impl Shift {
    fn apply(self, vol: f64) -> f64 {
        (vol + self.0) + self.1
    }
}

fn solve_spread(
    j: usize,
    lower: f64,
    quote: f64,
    mut residual: impl FnMut(Shift) -> Result<f64, OptionletStripper2Error>,
) -> Result<Shift, OptionletStripper2Error> {
    use OptionletStripper2Error::{BelowMinimumPrice, NoConvergence};
    let f0 = residual(Shift(0., 0.))?;
    if f0 == 0. {
        return Ok(Shift(0., 0.));
    }
    let (a, b) = if f0 > 0. {
        if lower >= 0. || residual(Shift(lower, 0.))? > 0. {
            return Err(BelowMinimumPrice(j));
        }
        (lower, 0.)
    } else {
        // A short final payment can require a large annual volatility.
        // Start at the quote so a zero base fits it exactly, even in a tail.
        let mut hi = quote;
        while residual(Shift(hi, 0.))? < 0. {
            if hi == f64::MAX || hi == 0. {
                return Err(NoConvergence(j));
            }
            hi = (hi * 2.).min(f64::MAX);
        }
        (0., hi)
    };
    let root = try_brent_solve(
        |s| residual(Shift(s, 0.)),
        a,
        b,
        0.,
        256,
        |_| NoConvergence(j),
    )?;
    let mut fitted = Shift(root, 0.);
    if root < 0. {
        let f = residual(fitted)?;
        if f != 0. {
            // Recover only the rounding residual left inside Brent's terminal
            // bracket. The active knots may nearly cancel the coarse shift.
            let step = (8. * f64::EPSILON * root.abs()).max(f64::from_bits(1));
            let end = (-step.copysign(f)).clamp(a - root, b - root);
            let opposite = residual(Shift(root, end))?;
            if opposite == 0. || opposite.is_sign_positive() != f.is_sign_positive() {
                fitted.1 = try_brent_solve(
                    |v| residual(Shift(root, v)),
                    end.min(0.),
                    end.max(0.),
                    0.,
                    256,
                    |_| NoConvergence(j),
                )?;
            }
        }
    }
    if residual(fitted)?.abs() > 5e-12 {
        return Err(NoConvergence(j));
    }
    Ok(fitted)
}

type Row = LinearInterpolator<f64>;

#[derive(Debug, Clone)]
enum Smiles {
    Rectangular(StrippedOptionletSurface),
    Inserted {
        rows: Vec<Row>,
        min_strike: f64,
        max_strike: f64,
    },
}

/// Reconciled 2D optionlet volatility surface produced by `OptionletStripper2`.
#[derive(Clone, Debug)]
pub struct OptionletStripper2 {
    model: OptionletModel<f64>,
    reference: Date,
    clock: DayCounter,
    dates: Vec<Date>,
    times: Vec<f64>,
    atm_strikes: Vec<f64>,
    atm_prices: Vec<f64>,
    spreads_vol: Vec<f64>,
    group_ranges: Vec<Range<usize>>,
    smiles: Smiles,
}

impl OptionletStripper2 {
    /// Reconcile `benchmarks` onto `base_surface` under `model` and `mode`.
    /// Coverage includes every node used in time interpolation, including
    /// the upper neighbor of an off-grid last fixing.
    /// `extrapolate_beyond_surface` permits later fixing dates. As in QuantLib,
    /// ATM strike lookups always extend the smile's end intervals.
    pub fn reconcile(
        base_surface: &StrippedOptionletSurface,
        model: OptionletModel<f64>,
        benchmarks: &[AtmCapFloorBenchmark],
        mode: OptionletStripper2Mode,
        extrapolate_beyond_surface: bool,
    ) -> Result<Self, OptionletStripper2Error> {
        use OptionletStripper2Error::*;
        if benchmarks.is_empty() {
            return Err(InvalidBenchmarks);
        }
        let reference = base_surface.reference_date();
        let clock = base_surface.clock().clone();
        let dates = base_surface.dates();
        let times = base_surface.times();
        let strikes = base_surface.strikes();
        let mut rows = base_surface.rows().to_vec();
        let piecewise = mode == OptionletStripper2Mode::PiecewiseGroupSpread;
        let mut start = 0;
        let mut atm_strikes = Vec::with_capacity(benchmarks.len());
        let mut atm_prices = Vec::with_capacity(benchmarks.len());
        let mut spreads_vol = Vec::with_capacity(benchmarks.len());
        let mut group_ranges = Vec::with_capacity(benchmarks.len());
        let mut min_strike = strikes[0];
        let mut max_strike = strikes[strikes.len() - 1];
        for (j, cap) in benchmarks.iter().enumerate() {
            cap.validate(j)?;
            let first = cap.periods[0].fixing;
            let last = cap.periods[cap.periods.len() - 1].fixing;
            if first <= reference {
                return Err(InvalidQuote(j));
            }
            if !extrapolate_beyond_surface && last > dates[dates.len() - 1] {
                return Err(OutOfSurfaceDomain(j));
            }
            let mut end = (dates.partition_point(|&d| d < last) + 1).min(dates.len());
            if first < dates[0] {
                if dates.len() < 2 {
                    return Err(InsufficientNodesForFrontStub(j));
                }
                end = end.max(2);
            }
            if end <= start {
                return Err(InvalidBenchmarks);
            }
            let k = cap.strike(j)?;
            let group = start..end;
            let source = if piecewise {
                &rows[..]
            } else {
                base_surface.rows()
            };
            let base = source[..end].iter().map(|r| r.eval(k)).collect::<Vec<_>>();
            if base.iter().any(|v| !v.is_finite() || *v < 0.) {
                return Err(InvalidQuote(j));
            }
            // A caplet's intrinsic value is independent of the volatility.
            // Compare time values before summing so that even a large
            // intrinsic coupon cannot hide a change on the next fixing.
            let mut options = Vec::with_capacity(cap.periods.len());
            let mut target = Wide::ZERO;
            let mut scale = Wide::ZERO;
            let mut fixed = Wide::ZERO;
            let mut ceiling = Wide::ZERO;
            let mut lower = if piecewise {
                -source[group.clone()]
                    .iter()
                    .flat_map(|r| r.y.iter().copied())
                    .fold(0., f64::max)
            } else {
                -base.iter().copied().fold(f64::INFINITY, f64::min)
            };
            for p in &cap.periods {
                let t = clock.try_year_fraction(reference, p.fixing, None, None)?;
                if t < 0. || (end < times.len() && t > times[end - 1]) {
                    return Err(InvalidQuote(j));
                }
                let mut market = mark(model, p, k, cap.atm_term_vol)?;
                let bv = Row::eval_with(times, t, |i| base[i]);
                if !bv.is_finite() || bv < 0. {
                    return Err(InvalidQuote(j));
                }
                if !piecewise {
                    lower = lower.max(-bv);
                }
                target = target + market.pv(true);
                // A period supported only on earlier groups is independent of
                // this trial spread. Front extrapolation uses the first two rows.
                if start > 0 && t <= times[start - 1] && (t >= times[0] || start >= 2) {
                    fixed = fixed + market.revalue(model, cap.atm_term_vol, bv)?;
                    continue;
                }
                if let OptionletModel::ShiftedLognormal { shift } = model {
                    ceiling = ceiling + annuity(p) * (p.forward.min(k) + shift);
                }
                scale = scale + market.time_value();
                options.push((t, market));
            }
            let target = checked_price(target, j)?;
            // Scale and certify against the premium that is still adjustable.
            scale = scale - fixed;
            if scale.hi < 0. {
                return Err(BelowMinimumPrice(j));
            }
            if matches!(model, OptionletModel::ShiftedLognormal { .. }) && (scale - ceiling).hi > 0.
            {
                return Err(NoConvergence(j));
            }
            if scale.is_zero() {
                scale = cap
                    .periods
                    .iter()
                    .map(annuity)
                    .fold(Wide::ZERO, |a, b| a + b);
            }
            let node = |i: usize, spread: Shift| {
                if !group.contains(&i) {
                    return base[i];
                }
                if !piecewise {
                    return spread.apply(base[i]);
                }
                // Shift, floor, then interpolate, exactly as on the published grid.
                let row = &source[i];
                Row::eval_with(&row.x, k, |h| spread.apply(row.y[h]).max(0.))
            };
            let residual = |spread: Shift| {
                let mut difference = fixed;
                for &(t, mut market) in &options {
                    let sigma = Row::eval_with(times, t, |i| node(i, spread));
                    if !sigma.is_finite() {
                        return Err(InvalidQuote(j));
                    }
                    difference =
                        difference + market.revalue(model, cap.atm_term_vol, sigma.max(0.))?;
                }
                let relative = (difference / scale).to_f64();
                Ok(relative.clamp(-f64::MAX, f64::MAX))
            };
            let spread = solve_spread(j, lower, cap.atm_term_vol, residual)?;
            for &(t, _) in &options {
                if Row::eval_with(times, t, |i| node(i, spread)) < 0. {
                    return Err(BelowMinimumPrice(j));
                }
            }
            if piecewise {
                for row in &mut rows[group.clone()] {
                    for v in &mut row.y {
                        *v = spread.apply(*v).max(0.);
                    }
                }
                start = end;
            } else {
                min_strike = min_strike.min(k);
                max_strike = max_strike.max(k);
                for i in group.clone() {
                    let v = spread.apply(base[i]);
                    if !v.is_finite() || v < 0. {
                        return Err(InvalidQuote(j));
                    }
                    let row = &mut rows[i];
                    let pos = row.x.partition_point(|&s| s < k);
                    if row.x.get(pos) == Some(&k) {
                        if (row.y[pos] - v).abs() > 64. * f64::EPSILON * row.y[pos].max(v) {
                            return Err(ConflictingAtmStrike(j));
                        }
                    } else {
                        row.x.insert(pos, k);
                        row.y.insert(pos, v);
                    }
                }
            }
            spreads_vol.push(spread.0 + spread.1);
            group_ranges.push(group);
            atm_strikes.push(k);
            atm_prices.push(target);
        }
        let smiles = if piecewise {
            Smiles::Rectangular(StrippedOptionletSurface::new(
                reference,
                clock.clone(),
                dates.to_vec(),
                strikes.to_vec(),
                rows.into_iter().map(|r| r.y).collect(),
            )?)
        } else {
            Smiles::Inserted {
                rows,
                min_strike,
                max_strike,
            }
        };
        Ok(Self {
            model,
            reference,
            clock,
            dates: dates.to_vec(),
            times: times.to_vec(),
            atm_strikes,
            atm_prices,
            spreads_vol,
            group_ranges,
            smiles,
        })
    }

    pub fn model(&self) -> OptionletModel<f64> {
        self.model
    }

    pub fn mode(&self) -> OptionletStripper2Mode {
        match self.smiles {
            Smiles::Rectangular(_) => OptionletStripper2Mode::PiecewiseGroupSpread,
            Smiles::Inserted { .. } => OptionletStripper2Mode::QuantLibKnotInsert,
        }
    }

    fn rows(&self) -> &[Row] {
        match &self.smiles {
            Smiles::Rectangular(s) => s.rows(),
            Smiles::Inserted { rows, .. } => rows,
        }
    }

    pub fn reference_date(&self) -> Date {
        self.reference
    }

    pub fn clock(&self) -> &DayCounter {
        &self.clock
    }

    pub fn dates(&self) -> &[Date] {
        &self.dates
    }

    pub fn atm_cap_floor_strikes(&self) -> &[f64] {
        &self.atm_strikes
    }

    pub fn atm_cap_floor_prices(&self) -> &[f64] {
        &self.atm_prices
    }

    /// Rounded additive spread for each benchmark. Use the actual fitted
    /// knots for repricing near zero, where subtracting two quotes can
    /// lose a residual smaller than the spread's rounding unit.
    pub fn spreads_vol(&self) -> &[f64] {
        &self.spreads_vol
    }

    pub fn group_ranges(&self) -> &[Range<usize>] {
        &self.group_ranges
    }

    /// Rectangular `StrippedOptionletSurface` when `mode == PiecewiseGroupSpread`.
    pub fn stripped_surface(&self) -> Option<&StrippedOptionletSurface> {
        match &self.smiles {
            Smiles::Rectangular(s) => Some(s),
            Smiles::Inserted { .. } => None,
        }
    }

    /// Optionlet strike knots for fixing node `i` (includes inserted ATM knots in `QuantLibKnotInsert`).
    pub fn optionlet_strikes(&self, i: usize) -> Option<&[f64]> {
        self.rows().get(i).map(|s| s.x.as_slice())
    }

    /// Optionlet volatilities for fixing node `i`.
    pub fn optionlet_volatilities(&self, i: usize) -> Option<&[f64]> {
        self.rows().get(i).map(|s| s.y.as_slice())
    }

    pub fn volatility(
        &self,
        date: Date,
        strike: f64,
        extrapolate: bool,
    ) -> Result<f64, OptionletSurfaceError> {
        match &self.smiles {
            Smiles::Rectangular(s) => s.volatility(date, strike, extrapolate),
            Smiles::Inserted {
                rows,
                min_strike,
                max_strike,
            } => {
                let t = self.clock.year_fraction(self.reference, date, None, None);
                if date < self.reference
                    || !t.is_finite()
                    || t < 0.
                    || !strike.is_finite()
                    || (!extrapolate
                        && (date > self.dates[self.dates.len() - 1]
                            || t > self.times[self.times.len() - 1]
                            || strike < *min_strike
                            || strike > *max_strike))
                {
                    return Err(OptionletSurfaceError::OutOfRange);
                }
                crate::optionlet_surface::linear_section(&self.times, rows, t, strike)
            }
        }
    }

    /// Reprice an ATM cap benchmark at `strike` on the reconciled optionlet surface.
    pub fn reprice_cap(
        &self,
        benchmark: &AtmCapFloorBenchmark,
        strike: f64,
        extrapolate: bool,
    ) -> Result<f64, OptionletStripper2Error> {
        benchmark.validate(0)?;
        benchmark.cap_pv(self.model, strike, |date| {
            Ok(self.volatility(date, strike, extrapolate)?)
        })
    }
}
