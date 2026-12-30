//! `DatedCmsMarket` and `CmsMarketCalibration`: spot/forward CMS swap spread
//! matrices, CMS cap/floor quotes across maturities and swap tenors under
//! `CmsLinearTsr` and `CmsHagan`, and checked least-squares calibration of
//! mean reversion and SABR $(\beta, \nu, \rho)$ parameters.

pub mod calibration;
pub use calibration::*;

use crate::{
    CmsError, CmsHagan, CmsLinearTsr, CmsPayoff, CmsRateBounds, DatedCapFloorStrike,
    DatedCmsCoupon, DatedCmsTerms, DatedSwapIndex, DatedSwapIndexMarket, HaganReplication,
    HaganYieldCurve, SwapIndexError, SwaptionCubeError, SwaptionMatrixError, SwaptionVolQuery,
    SwaptionVolQuote,
};
use ql_ad::Real;
use ql_curves::{
    CashflowDiscount, DatedCashflowError, RateIndex, RateIndexError, SwapValuationDates,
    TodayFixing, YieldTermStructure,
};
use ql_instruments::{IborCoupon, IborCouponConvention, IborCouponError, IndexMarket};
use ql_time::{
    BusinessDayConvention, Date, DateGenerationRule, DayCounter, Period, ScheduleBuilder, TimeError,
};
use std::sync::Arc;
use thiserror::Error;

/// Typed errors for `DatedCmsMarket` valuation and calibration.
#[derive(Debug, Error)]
pub enum CmsMarketError {
    #[error("invalid CMS market grid, swap lengths, spreads, or weights")]
    InvalidMarket,
    #[error("invalid CMS cap/floor benchmark quote at index {0}")]
    InvalidCapFloorQuote(usize),
    #[error("invalid calibration parameter bounds or initial guess")]
    InvalidParameters,
    #[error("CMS calibration objective does not locally identify the free parameters at full rank")]
    RankDeficient,
    #[error("CMS market calibration failed to converge within tolerance")]
    NoConvergence,
    #[error(transparent)]
    Calendar(#[from] TimeError),
    #[error(transparent)]
    Index(#[from] RateIndexError),
    #[error(transparent)]
    SwapIndex(#[from] SwapIndexError),
    #[error(transparent)]
    Coupon(#[from] IborCouponError),
    #[error(transparent)]
    Discount(#[from] DatedCashflowError),
    #[error(transparent)]
    Cms(#[from] CmsError),
    #[error(transparent)]
    SwaptionMatrix(#[from] SwaptionMatrixError),
    #[error(transparent)]
    SwaptionCube(#[from] SwaptionCubeError),
    #[error(transparent)]
    SabrCube(#[from] crate::SabrCubeError),
}

/// Bid/ask spread quote over the IBOR funding leg (in annual rate units, e.g. `0.0010` = 10 bps).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CmsBidAskSpread {
    pub bid: f64,
    pub ask: f64,
}

impl CmsBidAskSpread {
    pub fn new(bid: f64, ask: f64) -> Result<Self, CmsMarketError> {
        if !bid.is_finite() || !ask.is_finite() || bid > ask {
            return Err(CmsMarketError::InvalidMarket);
        }
        Ok(Self { bid, ask })
    }

    pub fn mid_only(spread: f64) -> Result<Self, CmsMarketError> {
        Self::new(spread, spread)
    }

    pub fn mid(self) -> f64 {
        self.bid.midpoint(self.ask)
    }
}

/// Dated CMS cap, floor, or collar price quote on `(length_index, swap_index_col)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CmsCapFloorQuote {
    pub length_index: usize,
    pub swap_index_col: usize,
    pub strikes: DatedCapFloorStrike<f64>,
    /// Market NPV on the CMS leg notional. A naked collar is long the cap
    /// and short the floor, so its price may be negative.
    pub market_price: f64,
    pub weight: f64,
}

/// Schedule & accrual conventions for the CMS leg of CMS-vs-IBOR market swaps.
#[derive(Clone, Debug, PartialEq)]
pub struct CmsSwapLegConvention {
    pub cms_tenor: Period,
    pub cms_day_counter: DayCounter,
    pub cms_convention: BusinessDayConvention,
    pub notional: f64,
    pub payment_lag_days: u32,
}

impl Default for CmsSwapLegConvention {
    fn default() -> Self {
        Self {
            cms_tenor: Period::Months(3),
            cms_day_counter: DayCounter::Act360,
            cms_convention: BusinessDayConvention::ModifiedFollowing,
            notional: 1.0,
            payment_lag_days: 0,
        }
    }
}

/// Hagan yield-curve model selector where `NonParallelShifts` binds the calibrated mean reversion.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CmsHaganCurveMode {
    Standard,
    ExactYield,
    ParallelShifts,
    NonParallelShifts,
}

/// CMS coupon pricer model family used across `DatedCmsMarket`.
#[derive(Clone, Debug, PartialEq)]
pub enum CmsMarketPricer {
    LinearTsr {
        vol_reference: Date,
        vol_clock: DayCounter,
        bounds: CmsRateBounds,
        quadrature_order: usize,
    },
    Hagan {
        vol_reference: Date,
        vol_clock: DayCounter,
        yield_curve: CmsHaganCurveMode,
        replication: HaganReplication,
    },
}

impl CmsMarketPricer {
    pub fn uses_mean_reversion(&self) -> bool {
        matches!(
            self,
            Self::LinearTsr { .. }
                | Self::Hagan {
                    yield_curve: CmsHaganCurveMode::NonParallelShifts,
                    ..
                }
        )
    }

    pub fn vol_reference(&self) -> Date {
        match self {
            Self::LinearTsr { vol_reference, .. } | Self::Hagan { vol_reference, .. } => {
                *vol_reference
            }
        }
    }

    pub fn vol_clock(&self) -> &DayCounter {
        match self {
            Self::LinearTsr { vol_clock, .. } | Self::Hagan { vol_clock, .. } => vol_clock,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
struct ResolvedCmsCouponSpec {
    start: Date,
    end: Date,
    payment: Date,
    reference_period: (Date, Date),
}

/// Dated matrix of spot/forward CMS-vs-IBOR swap spreads and optional CMS cap/floor legs.
#[derive(Clone, Debug)]
pub struct DatedCmsMarket {
    as_of: Date,
    spot_date: Date,
    swap_lengths: Vec<Period>,
    swap_tenors: Vec<Period>,
    swap_indices: Vec<DatedSwapIndex>,
    ibor_index: Arc<RateIndex>,
    convention: CmsSwapLegConvention,
    spread_quotes: Vec<Vec<CmsBidAskSpread>>,
    cap_floor_quotes: Vec<CmsCapFloorQuote>,
    spot_float_legs: Vec<Vec<IborCoupon>>,
    spot_cms_specs: Vec<Vec<Vec<ResolvedCmsCouponSpec>>>,
    nested_fwd_legs: Vec<Vec<bool>>,
}

/// Evaluated market vs model quote sheet of a `DatedCmsMarket` (`CmsMarket::browse()` + typed matrices).
#[derive(Clone, Debug, PartialEq)]
pub struct CmsMarketSheet {
    pub n_lengths: usize,
    pub n_tenors: usize,
    pub spot_float_leg_npv: Vec<f64>,
    pub spot_float_leg_bps: Vec<f64>,
    pub mkt_bid_spreads: Vec<Vec<f64>>,
    pub mkt_ask_spreads: Vec<Vec<f64>>,
    pub mkt_spreads: Vec<Vec<f64>>,
    pub mdl_spreads: Vec<Vec<f64>>,
    pub err_spreads: Vec<Vec<f64>>,
    /// Signed leg NPVs matching QuantLib `CmsMarket` (`payCms = true`: CMS legs `< 0`, IBOR leg `> 0`).
    pub mkt_spot_cms_leg_npv: Vec<Vec<f64>>,
    pub mdl_spot_cms_leg_npv: Vec<Vec<f64>>,
    pub err_spot_cms_leg_npv: Vec<Vec<f64>>,
    pub mkt_fwd_cms_leg_npv: Vec<Vec<f64>>,
    pub mdl_fwd_cms_leg_npv: Vec<Vec<f64>>,
    pub err_fwd_cms_leg_npv: Vec<Vec<f64>>,
    pub cap_floor_mkt_prices: Vec<f64>,
    pub cap_floor_mdl_prices: Vec<f64>,
    pub cap_floor_errors: Vec<f64>,
}

fn valid_matrix(rows: &[Vec<f64>], lengths: usize, tenors: usize) -> bool {
    lengths != 0
        && tenors != 0
        && rows.len() == lengths
        && rows
            .iter()
            .all(|r| r.len() == tenors && r.iter().all(|x| x.is_finite()))
}

fn check_weights(
    weights: &[Vec<f64>],
    lengths: usize,
    tenors: usize,
) -> Result<(), CmsMarketError> {
    (valid_matrix(weights, lengths, tenors) && weights.iter().flatten().all(|&x| x >= 0.))
        .then_some(())
        .ok_or(CmsMarketError::InvalidMarket)
}

fn implied_spot<T: Real>(npv: T, bps: T, mid: f64) -> T {
    -(npv + bps * mid / 1e-4)
}

impl CmsMarketSheet {
    fn check_rows(&self, err: &[Vec<f64>], weights: &[Vec<f64>]) -> Result<(), CmsMarketError> {
        if !valid_matrix(err, self.n_lengths, self.n_tenors) {
            return Err(CmsMarketError::InvalidMarket);
        }
        check_weights(weights, self.n_lengths, self.n_tenors)
    }

    fn weighted_rms(&self, err: &[Vec<f64>], weights: &[Vec<f64>]) -> Result<f64, CmsMarketError> {
        self.check_rows(err, weights)?;
        let rows = || weights.iter().flatten().zip(err.iter().flatten());
        let sum = rows().fold(0., |sum, (&w, &e)| (w * e).mul_add(e, sum));
        let n = (self.n_lengths * self.n_tenors) as f64;
        let rms = if (sum / n).is_normal() {
            (sum / n).sqrt()
        } else {
            // Scale before squaring when the unscaled sum leaves normal range.
            let scale = n.sqrt();
            rows().fold(0.0_f64, |norm, (&w, &e)| norm.hypot((w.sqrt() / scale) * e))
        };
        rms.is_finite()
            .then_some(rms)
            .ok_or(CmsMarketError::InvalidMarket)
    }

    fn weighted_vec(
        &self,
        err: &[Vec<f64>],
        weights: &[Vec<f64>],
    ) -> Result<Vec<f64>, CmsMarketError> {
        self.check_rows(err, weights)?;
        weights
            .iter()
            .flatten()
            .zip(err.iter().flatten())
            .map(|(&w, &e)| {
                let v = w.sqrt() * e;
                v.is_finite()
                    .then_some(v)
                    .ok_or(CmsMarketError::InvalidMarket)
            })
            .collect()
    }

    pub fn weighted_spread_error(&self, weights: &[Vec<f64>]) -> Result<f64, CmsMarketError> {
        self.weighted_rms(&self.err_spreads, weights)
    }

    pub fn weighted_spot_npv_error(&self, weights: &[Vec<f64>]) -> Result<f64, CmsMarketError> {
        self.weighted_rms(&self.err_spot_cms_leg_npv, weights)
    }

    pub fn weighted_fwd_npv_error(&self, weights: &[Vec<f64>]) -> Result<f64, CmsMarketError> {
        self.weighted_rms(&self.err_fwd_cms_leg_npv, weights)
    }

    pub fn weighted_spread_errors(&self, weights: &[Vec<f64>]) -> Result<Vec<f64>, CmsMarketError> {
        self.weighted_vec(&self.err_spreads, weights)
    }

    pub fn weighted_spot_npv_errors(
        &self,
        weights: &[Vec<f64>],
    ) -> Result<Vec<f64>, CmsMarketError> {
        self.weighted_vec(&self.err_spot_cms_leg_npv, weights)
    }

    pub fn weighted_fwd_npv_errors(
        &self,
        weights: &[Vec<f64>],
    ) -> Result<Vec<f64>, CmsMarketError> {
        self.weighted_vec(&self.err_fwd_cms_leg_npv, weights)
    }

    /// QuantLib `CmsMarket::browse()` 14-column diagnostic table ordered by `(tenor j, length i)`.
    pub fn browse(&self, swap_tenors: &[Period], swap_lengths: &[Period]) -> Vec<[f64; 14]> {
        let mut rows = Vec::with_capacity(self.n_lengths * self.n_tenors);
        for (j, tenor) in swap_tenors.iter().enumerate().take(self.n_tenors) {
            for (i, len) in swap_lengths.iter().enumerate().take(self.n_lengths) {
                let bid = self.mkt_bid_spreads[i][j];
                let ask = self.mkt_ask_spreads[i][j];
                let mdl = self.mdl_spreads[i][j];
                let out_ba = if mdl > ask {
                    (mdl - ask) * 1e4
                } else if mdl < bid {
                    (bid - mdl) * 1e4
                } else {
                    0.
                };
                rows.push([
                    f64::from(tenor.months()) / 12.,
                    f64::from(len.months()) / 12.,
                    bid * 1e4,
                    ask * 1e4,
                    self.mkt_spreads[i][j] * 1e4,
                    mdl * 1e4,
                    self.err_spreads[i][j] * 1e4,
                    out_ba,
                    self.mkt_spot_cms_leg_npv[i][j],
                    self.mdl_spot_cms_leg_npv[i][j],
                    self.err_spot_cms_leg_npv[i][j],
                    self.mkt_fwd_cms_leg_npv[i][j],
                    self.mdl_fwd_cms_leg_npv[i][j],
                    self.err_fwd_cms_leg_npv[i][j],
                ]);
            }
        }
        rows
    }
}

pub(crate) fn period_months(p: Period) -> Result<i32, CmsMarketError> {
    crate::positive_period_months(p).ok_or(CmsMarketError::InvalidMarket)
}

impl DatedCmsMarket {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        as_of: Date,
        swap_lengths: Vec<Period>,
        swap_indices: Vec<DatedSwapIndex>,
        ibor_index: Arc<RateIndex>,
        spread_quotes: Vec<Vec<CmsBidAskSpread>>,
        cap_floor_quotes: Vec<CmsCapFloorQuote>,
        convention: CmsSwapLegConvention,
    ) -> Result<Self, CmsMarketError> {
        let n_len = swap_lengths.len();
        let n_idx = swap_indices.len();
        if n_len == 0
            || n_idx == 0
            || ibor_index.is_overnight()
            || !convention.notional.is_finite()
            || convention.notional <= 0.
            || spread_quotes.len() != n_len
            || spread_quotes.iter().any(|r| r.len() != n_idx)
        {
            return Err(CmsMarketError::InvalidMarket);
        }
        for quote in spread_quotes.iter().flatten() {
            CmsBidAskSpread::new(quote.bid, quote.ask)?;
        }
        let cms_months = period_months(convention.cms_tenor)?;
        let cms_tenor = Period::Months(cms_months);
        let lag = i32::try_from(convention.payment_lag_days)
            .map_err(|_| CmsMarketError::InvalidMarket)?;

        let mut length_months = Vec::with_capacity(n_len);
        for &p in &swap_lengths {
            let m = period_months(p)?;
            if length_months.last().is_some_and(|&prev| m <= prev) {
                return Err(CmsMarketError::InvalidMarket);
            }
            length_months.push(m);
        }
        let swap_tenors: Vec<Period> = swap_indices.iter().map(|ix| ix.tenor()).collect();

        for (q_idx, q) in cap_floor_quotes.iter().enumerate() {
            if q.length_index >= n_len
                || q.swap_index_col >= n_idx
                || !CmsPayoff::Naked(q.strikes).valid()
                || !q.market_price.is_finite()
                || (q.market_price < 0. && !matches!(q.strikes, DatedCapFloorStrike::Collar { .. }))
                || !q.weight.is_finite()
                || q.weight < 0.
            {
                return Err(CmsMarketError::InvalidCapFloorQuote(q_idx));
            }
        }

        let float_cal = Arc::new(ibor_index.fixing_calendar().clone());
        let float_bdc = ibor_index.business_day_convention();
        let adj_ref = float_cal.try_adjust(as_of, BusinessDayConvention::Following)?;
        let spot_date = ibor_index.value_date(adj_ref)?;

        let ends = length_months
            .into_iter()
            .map(|m| spot_date.try_add_period(Period::Months(m), false))
            .collect::<Result<Vec<_>, _>>()?;
        let mut spot_float_legs = Vec::with_capacity(n_len);
        for &end_date in &ends {
            let sched =
                ScheduleBuilder::new(spot_date, end_date, ibor_index.tenor(), float_cal.clone())
                    .convention(float_bdc)
                    .termination_convention(float_bdc)
                    .rule(DateGenerationRule::Backward)
                    .end_of_month(false)
                    .try_build()?;
            let refs =
                sched.floating_coupon_reference_periods(ibor_index.tenor(), sched.convention)?;
            let mut leg = Vec::with_capacity(refs.len());
            for (w, r) in sched.dates().windows(2).zip(refs) {
                let pay = float_cal.try_advance(w[1], Period::Days(lag), float_bdc, false)?;
                leg.push(IborCoupon::resolve(
                    ibor_index.clone(),
                    w[0],
                    w[1],
                    pay,
                    ibor_index.day_counter().clone(),
                    Some(r),
                    IborCouponConvention::default(),
                )?);
            }
            spot_float_legs.push(leg);
        }

        let build_cms_specs = |start_d: Date, end_d: Date, cal: Arc<ql_time::BitsetCalendar>| {
            let sched = ScheduleBuilder::new(start_d, end_d, cms_tenor, cal.clone())
                .convention(convention.cms_convention)
                .termination_convention(convention.cms_convention)
                .rule(DateGenerationRule::Backward)
                .end_of_month(false)
                .try_build()?;
            let refs =
                sched.floating_coupon_reference_periods(cms_tenor, convention.cms_convention)?;
            let mut specs = Vec::with_capacity(refs.len());
            for (w, r) in sched.dates().windows(2).zip(refs) {
                let pay =
                    cal.try_advance(w[1], Period::Days(lag), convention.cms_convention, false)?;
                specs.push(ResolvedCmsCouponSpec {
                    start: w[0],
                    end: w[1],
                    payment: pay,
                    reference_period: r,
                });
            }
            Ok::<_, CmsMarketError>(specs)
        };

        let mut spot_cms_specs: Vec<Vec<Vec<ResolvedCmsCouponSpec>>> =
            (0..n_len).map(|_| Vec::with_capacity(n_idx)).collect();
        let mut nested_fwd_legs = vec![vec![false; n_idx]; n_len];

        for (j, swap_ix) in swap_indices.iter().enumerate() {
            let cms_cal = Arc::new(swap_ix.fixing_calendar().clone());
            let mut nested = true;
            for (i, &end_d) in ends.iter().enumerate() {
                let spot_s = build_cms_specs(spot_date, end_d, cms_cal.clone())?;
                if i > 0 && nested {
                    let prior = &spot_cms_specs[i - 1][j];
                    let fwd = build_cms_specs(ends[i - 1], end_d, cms_cal.clone())?;
                    nested = spot_s.strip_prefix(prior.as_slice()) == Some(fwd.as_slice());
                }
                nested_fwd_legs[i][j] = nested;
                // Validate coupon construction upfront.
                for spec in &spot_s {
                    let _ = Self::make_coupon::<f64>(swap_ix, &convention, spec, CmsPayoff::Plain)?;
                }
                spot_cms_specs[i].push(spot_s);
            }
        }

        Ok(Self {
            as_of,
            spot_date,
            swap_lengths,
            swap_tenors,
            swap_indices,
            ibor_index,
            convention,
            spread_quotes,
            cap_floor_quotes,
            spot_float_legs,
            spot_cms_specs,
            nested_fwd_legs,
        })
    }

    pub fn as_of(&self) -> Date {
        self.as_of
    }

    pub fn spot_date(&self) -> Date {
        self.spot_date
    }

    pub fn swap_lengths(&self) -> &[Period] {
        &self.swap_lengths
    }

    pub fn swap_tenors(&self) -> &[Period] {
        &self.swap_tenors
    }

    pub fn swap_indices(&self) -> &[DatedSwapIndex] {
        &self.swap_indices
    }

    pub fn ibor_index(&self) -> &Arc<RateIndex> {
        &self.ibor_index
    }

    pub fn spread_quotes(&self) -> &[Vec<CmsBidAskSpread>] {
        &self.spread_quotes
    }

    pub fn cap_floor_quotes(&self) -> &[CmsCapFloorQuote] {
        &self.cap_floor_quotes
    }

    fn make_coupon<T: Real>(
        swap_index: &DatedSwapIndex,
        conv: &CmsSwapLegConvention,
        spec: &ResolvedCmsCouponSpec,
        payoff: CmsPayoff<T>,
    ) -> Result<DatedCmsCoupon<T>, CmsMarketError> {
        Ok(DatedCmsCoupon::new(
            swap_index,
            DatedCmsTerms {
                start: spec.start,
                end: spec.end,
                payment: spec.payment,
                reference_period: Some(spec.reference_period),
                ex_coupon: None,
                day_counter: conv.cms_day_counter.clone(),
                fixing_days: swap_index.terms().fixing_days,
                fixing_convention: BusinessDayConvention::Preceding,
                in_arrears: false,
                notional: conv.notional,
                gearing: T::one(),
                spread: T::zero(),
                payoff,
            },
        )?)
    }

    #[allow(clippy::too_many_arguments)]
    fn price_cms_leg<T: Real, D: YieldTermStructure<T> + ?Sized>(
        swap_index: &DatedSwapIndex,
        swap_market: &DatedSwapIndexMarket<'_, T>,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
        conv: &CmsSwapLegConvention,
        specs: &[ResolvedCmsCouponSpec],
        payoff: CmsPayoff<T>,
        pricer: &CmsMarketPricer,
        mean_reversion: T,
        col: usize,
        lookup: &mut impl FnMut(usize, SwaptionVolQuery<T>) -> Result<SwaptionVolQuote<T>, CmsError>,
    ) -> Result<T, CmsMarketError> {
        let mut total = T::zero();
        for spec in specs {
            let coupon = Self::make_coupon(swap_index, conv, spec, payoff)?;
            let val = match pricer {
                CmsMarketPricer::LinearTsr {
                    vol_reference,
                    vol_clock,
                    bounds,
                    quadrature_order,
                } => coupon.price(
                    swap_market,
                    discount,
                    discount_clock,
                    dates,
                    CmsLinearTsr {
                        vol_reference: *vol_reference,
                        vol_clock,
                        mean_reversion,
                        smile_forward: None,
                        bounds: *bounds,
                        quadrature_order: *quadrature_order,
                    },
                    |q| lookup(col, q),
                )?,
                CmsMarketPricer::Hagan {
                    vol_reference,
                    vol_clock,
                    yield_curve,
                    replication,
                } => {
                    let yc = match yield_curve {
                        CmsHaganCurveMode::Standard => HaganYieldCurve::Standard,
                        CmsHaganCurveMode::ExactYield => HaganYieldCurve::ExactYield,
                        CmsHaganCurveMode::ParallelShifts => HaganYieldCurve::ParallelShifts,
                        CmsHaganCurveMode::NonParallelShifts => {
                            HaganYieldCurve::NonParallelShifts { mean_reversion }
                        }
                    };
                    coupon.price_hagan(
                        swap_market,
                        discount,
                        discount_clock,
                        dates,
                        CmsHagan {
                            yield_curve: yc,
                            replication: *replication,
                            vol_reference: *vol_reference,
                            vol_clock,
                        },
                        |q| lookup(col, q),
                    )?
                }
            };
            total += val.npv;
        }
        total
            .all_lanes_finite()
            .then_some(total)
            .ok_or(CmsMarketError::InvalidMarket)
    }

    /// Evaluate generic `T: Real` model spreads, spot/forward CMS leg PVs, and CMS cap/floor PVs.
    #[allow(clippy::type_complexity, clippy::too_many_arguments)]
    pub(crate) fn evaluate_generic<
        T: Real,
        Fi: YieldTermStructure<T> + ?Sized,
        D: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        ibor_market: &IndexMarket<'_, Fi>,
        swap_markets: &[DatedSwapIndexMarket<'_, T>],
        discount: &D,
        discount_clock: &DayCounter,
        pricer: &CmsMarketPricer,
        mean_reversion: T,
        mut lookup: impl FnMut(usize, SwaptionVolQuery<T>) -> Result<SwaptionVolQuote<T>, CmsError>,
    ) -> Result<(Vec<(T, T)>, Vec<Vec<T>>, Vec<Vec<T>>, Vec<Vec<T>>, Vec<T>), CmsMarketError> {
        let n_len = self.swap_lengths.len();
        let n_idx = self.swap_indices.len();
        if ibor_market.as_of != self.as_of || swap_markets.len() != n_idx {
            return Err(CmsMarketError::InvalidMarket);
        }
        for (j, sm) in swap_markets.iter().enumerate() {
            if sm.index.terms() != self.swap_indices[j].terms() || sm.ibor.as_of != self.as_of {
                return Err(CmsMarketError::InvalidMarket);
            }
        }
        let dref = discount.reference_date();
        let disc = CashflowDiscount::new(discount, discount_clock, dref)?;
        let dates = SwapValuationDates {
            settlement: self.as_of.max(dref),
            ..SwapValuationDates::at(dref)
        };

        let mut float_stats = Vec::with_capacity(n_len);
        for leg in &self.spot_float_legs {
            let mut npv = T::zero();
            let mut bps = T::zero();
            for c in leg {
                if !dates.entitled(c.payment_date()) {
                    continue;
                }
                let df = disc.at(c.payment_date())?;
                let rate = c.value(ibor_market, 1., T::one(), T::zero())?.rate;
                let accrual_notional = c.accrual_fraction() * self.convention.notional;
                npv += rate * accrual_notional * df;
                bps += df * (accrual_notional * 1e-4);
            }
            if !npv.all_lanes_finite() || !bps.all_lanes_finite() || bps.val() <= 0. {
                return Err(CmsMarketError::InvalidMarket);
            }
            float_stats.push((npv, bps));
        }

        let mut mdl_spot = vec![vec![T::zero(); n_idx]; n_len];
        let mut mdl_fwd = vec![vec![T::zero(); n_idx]; n_len];
        let mut mdl_spread = vec![vec![T::zero(); n_idx]; n_len];

        for j in 0..n_idx {
            let mut prev_spot = T::zero();
            for i in 0..n_len {
                // A nested spot leg already contains the preceding leg verbatim.
                // Its suffix is the forward leg. Stubs require a spot repricing.
                let nested = self.nested_fwd_legs[i][j];
                let begin = if nested && i > 0 {
                    self.spot_cms_specs[i - 1][j].len()
                } else {
                    0
                };
                let signed = -Self::price_cms_leg(
                    &self.swap_indices[j],
                    &swap_markets[j],
                    discount,
                    discount_clock,
                    dates,
                    &self.convention,
                    &self.spot_cms_specs[i][j][begin..],
                    CmsPayoff::Plain,
                    pricer,
                    mean_reversion,
                    j,
                    &mut lookup,
                )?;
                let (spot, forward) = if nested {
                    (prev_spot + signed, signed)
                } else {
                    (signed, signed - prev_spot)
                };
                let (flt_npv, flt_bps) = float_stats[i];
                let spread = -((flt_npv + spot) / flt_bps) * 1e-4;
                if ![spot, forward, spread].iter().all(Real::all_lanes_finite) {
                    return Err(CmsMarketError::InvalidMarket);
                }
                mdl_spot[i][j] = spot;
                mdl_fwd[i][j] = forward;
                mdl_spread[i][j] = spread;
                prev_spot = spot;
            }
        }

        let mut cap_floor_pvs = Vec::with_capacity(self.cap_floor_quotes.len());
        for q in &self.cap_floor_quotes {
            let strikes_t = match q.strikes {
                DatedCapFloorStrike::Cap(k) => DatedCapFloorStrike::Cap(T::from_f64(k)),
                DatedCapFloorStrike::Floor(k) => DatedCapFloorStrike::Floor(T::from_f64(k)),
                DatedCapFloorStrike::Collar { cap, floor } => DatedCapFloorStrike::Collar {
                    cap: T::from_f64(cap),
                    floor: T::from_f64(floor),
                },
            };
            let pv = Self::price_cms_leg(
                &self.swap_indices[q.swap_index_col],
                &swap_markets[q.swap_index_col],
                discount,
                discount_clock,
                dates,
                &self.convention,
                &self.spot_cms_specs[q.length_index][q.swap_index_col],
                CmsPayoff::Naked(strikes_t),
                pricer,
                mean_reversion,
                q.swap_index_col,
                &mut lookup,
            )?;
            cap_floor_pvs.push(pv);
        }

        Ok((float_stats, mdl_spread, mdl_spot, mdl_fwd, cap_floor_pvs))
    }

    /// Evaluate the full CMS market quote sheet. Both legs report NPVs at
    /// the discount reference date. Settlement excludes payments on or before
    /// the later of that date and the market valuation date.
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate<Fi: YieldTermStructure<f64> + ?Sized, D: YieldTermStructure<f64> + ?Sized>(
        &self,
        ibor_market: &IndexMarket<'_, Fi>,
        swap_markets: &[DatedSwapIndexMarket<'_, f64>],
        discount: &D,
        discount_clock: &DayCounter,
        pricer: &CmsMarketPricer,
        mean_reversion: f64,
        lookup: impl FnMut(usize, SwaptionVolQuery<f64>) -> Result<SwaptionVolQuote<f64>, CmsError>,
    ) -> Result<CmsMarketSheet, CmsMarketError> {
        let (float_stats, mdl_spreads, mdl_spot_cms_leg_npv, mdl_fwd_cms_leg_npv, cap_floor_mdl) =
            self.evaluate_generic(
                ibor_market,
                swap_markets,
                discount,
                discount_clock,
                pricer,
                mean_reversion,
                lookup,
            )?;

        let n_lengths = self.swap_lengths.len();
        let n_tenors = self.swap_indices.len();
        let spot_float_leg_npv: Vec<f64> = float_stats.iter().map(|p| p.0).collect();
        let spot_float_leg_bps: Vec<f64> = float_stats.iter().map(|p| p.1).collect();

        let mut mkt_bid_spreads = vec![vec![0.; n_tenors]; n_lengths];
        let mut mkt_ask_spreads = vec![vec![0.; n_tenors]; n_lengths];
        let mut mkt_spreads = vec![vec![0.; n_tenors]; n_lengths];
        let mut err_spreads = vec![vec![0.; n_tenors]; n_lengths];
        let mut mkt_spot_cms_leg_npv = vec![vec![0.; n_tenors]; n_lengths];
        let mut err_spot_cms_leg_npv = vec![vec![0.; n_tenors]; n_lengths];
        let mut mkt_fwd_cms_leg_npv = vec![vec![0.; n_tenors]; n_lengths];
        let mut err_fwd_cms_leg_npv = vec![vec![0.; n_tenors]; n_lengths];

        for j in 0..n_tenors {
            let mut mkt_prev = 0.;
            for i in 0..n_lengths {
                let q = self.spread_quotes[i][j];
                let mid = q.mid();
                mkt_bid_spreads[i][j] = q.bid;
                mkt_ask_spreads[i][j] = q.ask;
                mkt_spreads[i][j] = mid;
                err_spreads[i][j] = mdl_spreads[i][j] - mid;

                let mkt_spot = implied_spot(spot_float_leg_npv[i], spot_float_leg_bps[i], mid);
                let mkt_fwd = mkt_spot - mkt_prev;
                mkt_prev = mkt_spot;

                mkt_spot_cms_leg_npv[i][j] = mkt_spot;
                err_spot_cms_leg_npv[i][j] = mdl_spot_cms_leg_npv[i][j] - mkt_spot;

                mkt_fwd_cms_leg_npv[i][j] = mkt_fwd;
                err_fwd_cms_leg_npv[i][j] = mdl_fwd_cms_leg_npv[i][j] - mkt_fwd;
                if ![
                    err_spreads[i][j],
                    err_spot_cms_leg_npv[i][j],
                    err_fwd_cms_leg_npv[i][j],
                ]
                .iter()
                .all(|x| x.is_finite())
                {
                    return Err(CmsMarketError::InvalidMarket);
                }
            }
        }

        let cap_floor_mkt_prices: Vec<f64> = self
            .cap_floor_quotes
            .iter()
            .map(|q| q.market_price)
            .collect();
        let cap_floor_errors: Vec<f64> = cap_floor_mdl
            .iter()
            .zip(&cap_floor_mkt_prices)
            .map(|(m, mkt)| m - mkt)
            .collect();

        if !cap_floor_errors.iter().all(|v| v.is_finite()) {
            return Err(CmsMarketError::InvalidMarket);
        }

        Ok(CmsMarketSheet {
            n_lengths,
            n_tenors,
            spot_float_leg_npv,
            spot_float_leg_bps,
            mkt_bid_spreads,
            mkt_ask_spreads,
            mkt_spreads,
            mdl_spreads,
            err_spreads,
            mkt_spot_cms_leg_npv,
            mdl_spot_cms_leg_npv,
            err_spot_cms_leg_npv,
            mkt_fwd_cms_leg_npv,
            mdl_fwd_cms_leg_npv,
            err_fwd_cms_leg_npv,
            cap_floor_mkt_prices,
            cap_floor_mdl_prices: cap_floor_mdl,
            cap_floor_errors,
        })
    }

    /// Helper to build uniform single-curve `DatedSwapIndexMarket` views for every swap index.
    pub fn single_curve_swap_markets<'a, T: Real>(
        &'a self,
        ibor_fixings: &'a ql_curves::IndexFixings,
        curve: &'a dyn YieldTermStructure<T>,
        curve_clock: &'a DayCounter,
        today: TodayFixing,
    ) -> Vec<DatedSwapIndexMarket<'a, T>> {
        self.swap_indices
            .iter()
            .map(|ix| DatedSwapIndexMarket {
                index: ix,
                ibor: IndexMarket {
                    as_of: self.as_of,
                    history: ibor_fixings,
                    policy: Default::default(),
                    forward: curve,
                    curve_clock,
                },
                discount: curve,
                discount_clock: curve_clock,
                today,
            })
            .collect()
    }
}
