//! `OptionletStripper2`: reconcile 1D ATM cap/floor term volatilities onto a
//! stripped 2D optionlet volatility surface via additive spread adjustments.

use crate::{
    DatedStripPeriod, OptionletError, OptionletModel, OptionletSurfaceError,
    StrippedOptionletSurface,
};
use ql_curves::{
    CashflowDiscount, DatedCashflowError, RateIndex, RateIndexError, YieldTermStructure,
};
use ql_instruments::{
    IborCoupon, IborCouponConvention, IborCouponError, IborCouponForecast, IndexMarket,
    OvernightCoupon, OvernightCouponError,
};
use ql_math::{Interpolator1D, LinearInterpolator, brent_solve};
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
    /// in parallel, preserving a rectangular `StrippedOptionletSurface` and
    /// repricing every ATM cap exactly even when ATM strikes coincide.
    #[default]
    PiecewiseGroupSpread,
    /// Upstream QuantLib `OptionletStripper2` mode: solve independent prefix
    /// spreads against the unadjusted surface and insert `(K_ATM_j, vol + spread_j)`
    /// knots into optionlet smiles `0..c_j` (requires distinct ATM strikes if spreads differ).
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
        if periods.is_empty() {
            return Err(OptionletStripper2Error::EmptyCapLeg(0));
        }
        if !atm_term_vol.is_finite() || atm_term_vol < 0. {
            return Err(OptionletStripper2Error::InvalidQuote(0));
        }
        for (i, p) in periods.iter().enumerate() {
            if p.payment < p.fixing
                || !p.forward.is_finite()
                || ![p.expiry, p.accrual, p.discount]
                    .iter()
                    .all(|v| v.is_finite() && *v > 0.)
                || (i > 0 && periods[i - 1].fixing >= p.fixing)
            {
                return Err(OptionletStripper2Error::InvalidQuote(0));
            }
        }
        Ok(Self {
            periods,
            atm_term_vol,
        })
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
        let end = spot.add_period(cap_tenor, false);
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
        let mut num = 0.;
        let mut den = 0.;
        for p in &self.periods {
            let w = p.accrual * p.discount;
            num = p.forward.mul_add(w, num);
            den += w;
        }
        if !den.is_finite() || den <= 0. || !num.is_finite() {
            return Err(OptionletStripper2Error::InvalidQuote(0));
        }
        Ok(num / den)
    }

    /// Target unit-notional ATM cap price at `atm_strike` under flat `atm_term_vol`.
    pub fn target_price(
        &self,
        model: OptionletModel<f64>,
        atm_strike: f64,
    ) -> Result<f64, OptionletStripper2Error> {
        let mut pv = 0.;
        for p in &self.periods {
            let unit =
                model.unit_price(p.forward, atm_strike, p.expiry, self.atm_term_vol, true)?;
            pv = unit.mul_add(p.accrual * p.discount, pv);
        }
        if !pv.is_finite() || pv < 0. {
            return Err(OptionletStripper2Error::InvalidQuote(0));
        }
        Ok(pv)
    }
}

/// Reconciled 2D optionlet volatility surface produced by `OptionletStripper2`.
#[derive(Clone, Debug)]
pub struct OptionletStripper2 {
    model: OptionletModel<f64>,
    mode: OptionletStripper2Mode,
    reference: Date,
    clock: DayCounter,
    dates: Vec<Date>,
    times: Vec<f64>,
    atm_strikes: Vec<f64>,
    atm_prices: Vec<f64>,
    spreads_vol: Vec<f64>,
    group_ranges: Vec<Range<usize>>,
    rectangular_surface: Option<StrippedOptionletSurface>,
    ragged_smiles: Vec<LinearInterpolator<f64>>,
    min_strike: f64,
    max_strike: f64,
}

impl OptionletStripper2 {
    /// Reconcile `benchmarks` onto `base_surface` under `model` and `mode`.
    pub fn reconcile(
        base_surface: &StrippedOptionletSurface,
        model: OptionletModel<f64>,
        benchmarks: &[AtmCapFloorBenchmark],
        mode: OptionletStripper2Mode,
        extrapolate_beyond_surface: bool,
    ) -> Result<Self, OptionletStripper2Error> {
        if benchmarks.is_empty() {
            return Err(OptionletStripper2Error::InvalidBenchmarks);
        }
        let reference = base_surface.reference_date();
        let clock = base_surface.clock().clone();
        let dates = base_surface.dates().to_vec();
        let times = base_surface.times().to_vec();
        let base_strikes = base_surface.strikes().to_vec();
        let n_nodes = dates.len();

        let mut base_rows = Vec::with_capacity(n_nodes);
        for &d in &dates {
            let mut row = Vec::with_capacity(base_strikes.len());
            for &k in &base_strikes {
                row.push(base_surface.volatility(d, k, true)?);
            }
            base_rows.push(row);
        }

        let mut counts = Vec::with_capacity(benchmarks.len());
        let mut atm_strikes = Vec::with_capacity(benchmarks.len());
        let mut atm_prices = Vec::with_capacity(benchmarks.len());

        for (j, b) in benchmarks.iter().enumerate() {
            if b.periods.is_empty() {
                return Err(OptionletStripper2Error::EmptyCapLeg(j));
            }
            if !b.atm_term_vol.is_finite() || b.atm_term_vol < 0. {
                return Err(OptionletStripper2Error::InvalidQuote(j));
            }
            let first_fix = b.periods[0].fixing;
            let last_fix = b.periods.last().expect("non-empty").fixing;
            if first_fix <= reference {
                return Err(OptionletStripper2Error::InvalidQuote(j));
            }
            if !extrapolate_beyond_surface && last_fix > dates[n_nodes - 1] {
                return Err(OptionletStripper2Error::OutOfSurfaceDomain(j));
            }
            let mut count = dates.partition_point(|&d| d <= last_fix).min(n_nodes);
            if first_fix < dates[0] {
                if n_nodes < 2 {
                    return Err(OptionletStripper2Error::InsufficientNodesForFrontStub(j));
                }
                count = count.max(2);
            }
            if count == 0 {
                return Err(OptionletStripper2Error::EmptyCapLeg(j));
            }
            let k_atm = b
                .atm_strike()
                .map_err(|_| OptionletStripper2Error::InvalidQuote(j))?;
            let p_atm = b
                .target_price(model, k_atm)
                .map_err(|_| OptionletStripper2Error::InvalidQuote(j))?;
            counts.push(count);
            atm_strikes.push(k_atm);
            atm_prices.push(p_atm);
        }

        match mode {
            OptionletStripper2Mode::PiecewiseGroupSpread => {
                for w in counts.windows(2) {
                    if w[1] <= w[0] {
                        return Err(OptionletStripper2Error::InvalidBenchmarks);
                    }
                }
                let mut rows = base_rows;
                let mut spreads_vol = Vec::with_capacity(benchmarks.len());
                let mut group_ranges = Vec::with_capacity(benchmarks.len());
                let mut start_idx = 0usize;

                for (j, b) in benchmarks.iter().enumerate() {
                    let end_idx = counts[j];
                    let k_atm = atm_strikes[j];
                    let target_pv = atm_prices[j];

                    // Base smile evaluation at k_atm across nodes in [start_idx..end_idx].
                    let mut min_group_vol = f64::INFINITY;
                    let mut group_base_at_atm = Vec::with_capacity(end_idx - start_idx);
                    for row in &rows[start_idx..end_idx] {
                        let interp = LinearInterpolator::try_new(base_strikes.clone(), row.clone())
                            .map_err(|_| OptionletStripper2Error::InvalidQuote(j))?;
                        let v = interp.eval(k_atm);
                        min_group_vol = min_group_vol.min(v);
                        group_base_at_atm.push(v);
                    }
                    let mut fixed_at_atm = vec![0.; n_nodes];
                    for i in 0..n_nodes {
                        if i < start_idx || i >= end_idx {
                            let interp =
                                LinearInterpolator::try_new(base_strikes.clone(), rows[i].clone())
                                    .map_err(|_| OptionletStripper2Error::InvalidQuote(j))?;
                            fixed_at_atm[i] = interp.eval(k_atm);
                        }
                    }

                    // Also ensure shifted row strikes stay nonnegative across all strikes if possible,
                    // while allowing full reduction to 0 at k_atm on the active group.
                    let min_row_strike_vol = rows[start_idx..end_idx]
                        .iter()
                        .flatten()
                        .copied()
                        .fold(min_group_vol, f64::min);
                    let min_spread = -min_row_strike_vol.max(0.);

                    let eval_diff = |spread: f64| -> Result<f64, OptionletStripper2Error> {
                        let mut col = fixed_at_atm.clone();
                        for (offset, &base_v) in group_base_at_atm.iter().enumerate() {
                            col[start_idx + offset] = (base_v + spread).max(0.);
                        }
                        let time_interp = LinearInterpolator::try_new(times.clone(), col)
                            .map_err(|_| OptionletStripper2Error::InvalidQuote(j))?;
                        let mut pv = 0.;
                        for p in &b.periods {
                            let t_surf = clock.year_fraction(reference, p.fixing, None, None);
                            let sigma = time_interp.eval(t_surf);
                            if !sigma.is_finite() || sigma < 0. {
                                return Err(OptionletStripper2Error::BelowMinimumPrice(j));
                            }
                            let unit = model.unit_price(p.forward, k_atm, p.expiry, sigma, true)?;
                            pv = unit.mul_add(p.accrual * p.discount, pv);
                        }
                        Ok(pv - target_pv)
                    };

                    let f0 = eval_diff(0.)?;
                    let spread = if f0.abs() <= 1e-14 * (1. + target_pv) {
                        0.
                    } else if f0 > 0. {
                        let lo = -min_group_vol.max(0.);
                        if lo == 0. {
                            return Err(OptionletStripper2Error::BelowMinimumPrice(j));
                        }
                        let f_lo = eval_diff(lo)?;
                        if f_lo > 1e-13 * (1. + target_pv) {
                            return Err(OptionletStripper2Error::BelowMinimumPrice(j));
                        }
                        let s = if f_lo.abs() <= 1e-14 * (1. + target_pv) {
                            lo
                        } else {
                            brent_solve(|x| eval_diff(x).unwrap_or(f64::NAN), lo, 0., 1e-14, 200)
                                .map_err(|_| OptionletStripper2Error::NoConvergence(j))?
                        };
                        if s < min_spread {
                            // Clamp wing knots at zero if an extreme downward ATM shift dips a wing below 0.
                            s
                        } else {
                            s
                        }
                    } else {
                        let mut hi = 0.1;
                        let mut found = false;
                        for _ in 0..16 {
                            if let Ok(f_hi) = eval_diff(hi)
                                && f_hi >= 0.
                            {
                                found = true;
                                break;
                            }
                            hi *= 2.;
                        }
                        if !found {
                            return Err(OptionletStripper2Error::NoConvergence(j));
                        }
                        brent_solve(|x| eval_diff(x).unwrap_or(f64::NAN), 0., hi, 1e-14, 200)
                            .map_err(|_| OptionletStripper2Error::NoConvergence(j))?
                    };

                    for row in &mut rows[start_idx..end_idx] {
                        for v in row.iter_mut() {
                            *v = (*v + spread).max(0.);
                        }
                    }
                    spreads_vol.push(spread);
                    group_ranges.push(start_idx..end_idx);
                    start_idx = end_idx;
                }

                let smiles = rows
                    .iter()
                    .map(|r| {
                        LinearInterpolator::try_new(base_strikes.clone(), r.clone())
                            .map_err(|_| OptionletSurfaceError::InvalidGrid)
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                let surface = StrippedOptionletSurface::new(
                    reference,
                    clock.clone(),
                    dates.clone(),
                    base_strikes.clone(),
                    rows,
                )?;
                Ok(Self {
                    model,
                    mode,
                    reference,
                    clock,
                    dates,
                    times,
                    atm_strikes,
                    atm_prices,
                    spreads_vol,
                    group_ranges,
                    rectangular_surface: Some(surface),
                    ragged_smiles: smiles,
                    min_strike: base_strikes[0],
                    max_strike: *base_strikes.last().expect("non-empty"),
                })
            }

            OptionletStripper2Mode::QuantLibKnotInsert => {
                let mut spreads_vol = Vec::with_capacity(benchmarks.len());
                let mut group_ranges = Vec::with_capacity(benchmarks.len());

                for (j, b) in benchmarks.iter().enumerate() {
                    let k_atm = atm_strikes[j];
                    let target_pv = atm_prices[j];
                    let mut min_base = f64::INFINITY;
                    let mut base_vols = Vec::with_capacity(b.periods.len());
                    for p in &b.periods {
                        let v = base_surface.volatility(p.fixing, k_atm, true)?;
                        min_base = min_base.min(v);
                        base_vols.push(v);
                    }
                    if min_base < 0. || !min_base.is_finite() {
                        return Err(OptionletStripper2Error::InvalidQuote(j));
                    }

                    let eval_diff = |spread: f64| -> Result<f64, OptionletStripper2Error> {
                        let mut pv = 0.;
                        for (p, &bv) in b.periods.iter().zip(&base_vols) {
                            let sigma = bv + spread;
                            if sigma < 0. {
                                return Err(OptionletStripper2Error::BelowMinimumPrice(j));
                            }
                            let unit = model.unit_price(p.forward, k_atm, p.expiry, sigma, true)?;
                            pv = unit.mul_add(p.accrual * p.discount, pv);
                        }
                        Ok(pv - target_pv)
                    };

                    let f0 = eval_diff(0.)?;
                    let spread = if f0.abs() <= 1e-14 * (1. + target_pv) {
                        0.
                    } else if f0 > 0. {
                        if min_base == 0. {
                            return Err(OptionletStripper2Error::BelowMinimumPrice(j));
                        }
                        let lo = -min_base;
                        let f_lo = eval_diff(lo)?;
                        if f_lo > 1e-13 * (1. + target_pv) {
                            return Err(OptionletStripper2Error::BelowMinimumPrice(j));
                        }
                        if f_lo.abs() <= 1e-14 * (1. + target_pv) {
                            lo
                        } else {
                            brent_solve(|x| eval_diff(x).unwrap_or(f64::NAN), lo, 0., 1e-14, 200)
                                .map_err(|_| OptionletStripper2Error::NoConvergence(j))?
                        }
                    } else {
                        let mut hi = 0.1;
                        let mut found = false;
                        for _ in 0..16 {
                            if let Ok(f_hi) = eval_diff(hi)
                                && f_hi >= 0.
                            {
                                found = true;
                                break;
                            }
                            hi *= 2.;
                        }
                        if !found {
                            return Err(OptionletStripper2Error::NoConvergence(j));
                        }
                        brent_solve(|x| eval_diff(x).unwrap_or(f64::NAN), 0., hi, 1e-14, 200)
                            .map_err(|_| OptionletStripper2Error::NoConvergence(j))?
                    };

                    spreads_vol.push(spread);
                    group_ranges.push(0..counts[j]);
                }

                let mut node_strikes = vec![base_strikes.clone(); n_nodes];
                let mut node_vols = base_rows;
                let mut min_k = base_strikes[0];
                let mut max_k = *base_strikes.last().expect("non-empty");

                for j in 0..benchmarks.len() {
                    let k_atm = atm_strikes[j];
                    min_k = min_k.min(k_atm);
                    max_k = max_k.max(k_atm);
                    for i in 0..counts[j] {
                        let unadj = base_surface.volatility_at_time(times[i], k_atm, true)?;
                        let adj = unadj + spreads_vol[j];
                        if !adj.is_finite() || adj < 0. {
                            return Err(OptionletStripper2Error::InvalidQuote(j));
                        }
                        let pos = node_strikes[i].partition_point(|&k| k < k_atm);
                        if pos < node_strikes[i].len()
                            && (node_strikes[i][pos] - k_atm).abs() <= 1e-14
                        {
                            if (node_vols[i][pos] - adj).abs() > 1e-10 {
                                return Err(OptionletStripper2Error::ConflictingAtmStrike(j));
                            }
                            node_vols[i][pos] = adj;
                        } else {
                            node_strikes[i].insert(pos, k_atm);
                            node_vols[i].insert(pos, adj);
                        }
                    }
                }

                let smiles = node_strikes
                    .into_iter()
                    .zip(node_vols)
                    .map(|(ks, vs)| {
                        LinearInterpolator::try_new(ks, vs)
                            .map_err(|_| OptionletSurfaceError::InvalidGrid)
                    })
                    .collect::<Result<Vec<_>, _>>()?;

                Ok(Self {
                    model,
                    mode,
                    reference,
                    clock,
                    dates,
                    times,
                    atm_strikes,
                    atm_prices,
                    spreads_vol,
                    group_ranges,
                    rectangular_surface: None,
                    ragged_smiles: smiles,
                    min_strike: min_k,
                    max_strike: max_k,
                })
            }
        }
    }

    pub fn model(&self) -> OptionletModel<f64> {
        self.model
    }

    pub fn mode(&self) -> OptionletStripper2Mode {
        self.mode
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

    pub fn spreads_vol(&self) -> &[f64] {
        &self.spreads_vol
    }

    pub fn group_ranges(&self) -> &[Range<usize>] {
        &self.group_ranges
    }

    /// Rectangular `StrippedOptionletSurface` when `mode == PiecewiseGroupSpread`.
    pub fn stripped_surface(&self) -> Option<&StrippedOptionletSurface> {
        self.rectangular_surface.as_ref()
    }

    /// Optionlet strike knots for fixing node `i` (includes inserted ATM knots in `QuantLibKnotInsert`).
    pub fn optionlet_strikes(&self, i: usize) -> Option<&[f64]> {
        self.ragged_smiles.get(i).map(|s| s.x.as_slice())
    }

    /// Optionlet volatilities for fixing node `i`.
    pub fn optionlet_volatilities(&self, i: usize) -> Option<&[f64]> {
        self.ragged_smiles.get(i).map(|s| s.y.as_slice())
    }

    pub fn volatility(
        &self,
        date: Date,
        strike: f64,
        extrapolate: bool,
    ) -> Result<f64, OptionletSurfaceError> {
        if let Some(s) = &self.rectangular_surface {
            return s.volatility(date, strike, extrapolate);
        }
        if date < self.reference || (!extrapolate && date > *self.dates.last().expect("non-empty"))
        {
            return Err(OptionletSurfaceError::OutOfRange);
        }
        let t = self.clock.year_fraction(self.reference, date, None, None);
        if !t.is_finite()
            || t < 0.
            || !strike.is_finite()
            || (!extrapolate
                && (t > *self.times.last().expect("non-empty")
                    || strike < self.min_strike
                    || strike > self.max_strike))
        {
            return Err(OptionletSurfaceError::OutOfRange);
        }
        let section: Vec<f64> = self.ragged_smiles.iter().map(|s| s.eval(strike)).collect();
        let vol = LinearInterpolator::try_new(self.times.clone(), section)
            .map_err(|_| OptionletSurfaceError::InvalidVolatility)?
            .eval(t);
        if vol.is_finite() && vol >= 0. {
            Ok(vol)
        } else {
            Err(OptionletSurfaceError::InvalidVolatility)
        }
    }

    /// Reprice an ATM cap benchmark at `strike` on the reconciled optionlet surface.
    pub fn reprice_cap(
        &self,
        benchmark: &AtmCapFloorBenchmark,
        strike: f64,
        extrapolate: bool,
    ) -> Result<f64, OptionletStripper2Error> {
        let mut pv = 0.;
        for p in &benchmark.periods {
            let sigma = self.volatility(p.fixing, strike, extrapolate)?;
            let unit = self
                .model
                .unit_price(p.forward, strike, p.expiry, sigma, true)?;
            pv = unit.mul_add(p.accrual * p.discount, pv);
        }
        Ok(pv)
    }
}
