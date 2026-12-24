use ql_ad::{Dual, Real, TapeVar};
use ql_curves::{
    CalibratedCurveSystem, DiscountCurve, DiscountCurveId, DiscountCurveSlice, ForwardIndexId,
    MarketContext, YieldTermStructure,
};
use ql_instruments::{SwapType, VanillaSwapSpec};
use ql_models::{HestonParams, heston_cos_price, try_price_optimal_contour_strip};
use ql_rates::{BermudanSwaption, HullWhiteBermudanTreeEngine, SwaptionSettlement};
use ql_scripting::{BytecodeProgram, OpCode};
use ql_time::{BitsetCalendar, BusinessDayConvention, Date, DayCounter, Frequency, Period};
use rayon::prelude::*;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

const TENORS: [f64; 3] = [1.0, 2.0, 5.0];

/// Structured failures returned by the strict portfolio evaluation API.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum PortfolioError {
    #[error("portfolio trade ids must be unique (duplicate id {0})")]
    DuplicateTradeId(usize),
    #[error("{0}")]
    CurveCalibration(String),
    #[error("curve cache unavailable after calibration")]
    CacheUnavailable,
    #[error("invalid convertible input: {0}")]
    InvalidConvertibleInput(String),
    #[error("portfolio numerical overflow: {0}")]
    Numerical(String),
}

/// Return a stable bit-level representation of an IEEE-754 value for exact
/// dependency comparisons.
///
/// Rust's `f64::to_bits` preserves the sign bit of zero and all NaN payloads,
/// which is useful for bit-level work but not for raw equality: `-0.0` and
/// `0.0` have the same numerical meaning and two NaNs should not create two
/// independent market states.  Keep this helper as the single canonicalisation
/// point used by portfolio dependency comparisons.
#[inline]
pub fn canonical_f64_bits(x: f64) -> u64 {
    if x == 0.0 {
        0.0_f64.to_bits()
    } else if x.is_nan() {
        0x7ff8_0000_0000_0000_u64
    } else {
        x.to_bits()
    }
}

fn same_f64(a: f64, b: f64) -> bool {
    canonical_f64_bits(a) == canonical_f64_bits(b)
}

fn same_heston(a: &HestonParams<f64>, b: &HestonParams<f64>) -> bool {
    same_f64(a.v0, b.v0)
        && same_f64(a.kappa, b.kappa)
        && same_f64(a.theta, b.theta)
        && same_f64(a.sigma_v, b.sigma_v)
        && same_f64(a.rho, b.rho)
}

fn same_curve_snapshot(a: &MarketSnapshot, b: &MarketSnapshot) -> bool {
    a.curve_fingerprint() == b.curve_fingerprint()
}

fn same_curve_prefix(a: &MarketSnapshot, b: &MarketSnapshot, maturity_tenor_idx: usize) -> bool {
    let end = maturity_tenor_idx.min(TENORS.len() - 1);
    a.ref_date == b.ref_date
        && a.ois_quotes[..=end]
            .iter()
            .zip(&b.ois_quotes[..=end])
            .all(|(x, y)| same_f64(*x, *y))
}

/// Compare market snapshots directly, without allocations.
///
/// Market snapshots are used as dependency keys in several long-lived
/// services.  Keeping the comparison bit-canonical makes `-0.0`/`NaN`
/// handling deterministic while the slice walk remains allocation-free.
pub fn same_market_snapshot(a: &MarketSnapshot, b: &MarketSnapshot) -> bool {
    same_curve_snapshot(a, b)
        && a.inflation_quotes.len() == b.inflation_quotes.len()
        && a.inflation_quotes
            .iter()
            .zip(&b.inflation_quotes)
            .all(|((ak, av), (bk, bv))| ak == bk && same_f64(*av, *bv))
        && same_heston(&a.heston_params, &b.heston_params)
        && same_f64(a.eq_spot, b.eq_spot)
        && same_f64(a.eq_vol, b.eq_vol)
}

fn same_market_for_trade(a: &MarketSnapshot, b: &MarketSnapshot, trade: &PortfolioTrade) -> bool {
    match trade {
        PortfolioTrade::IrsSwap { .. } | PortfolioTrade::BermudanSwaption { .. } => {
            same_curve_snapshot(a, b)
        }
        PortfolioTrade::ScriptedNote { .. } => {
            same_curve_snapshot(a, b)
                && same_f64(a.eq_spot, b.eq_spot)
                && same_f64(a.eq_vol, b.eq_vol)
        }
        PortfolioTrade::ConvertibleBond {
            maturity_tenor_idx, ..
        } => {
            same_curve_prefix(a, b, *maturity_tenor_idx)
                && same_f64(a.eq_spot, b.eq_spot)
                && same_f64(a.eq_vol, b.eq_vol)
        }
        PortfolioTrade::HestonEuropeanOption { .. } => {
            same_curve_snapshot(a, b)
                && same_f64(a.eq_spot, b.eq_spot)
                && same_heston(&a.heston_params, &b.heston_params)
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct MarketSnapshot {
    pub ref_date: Date,
    pub ois_quotes: [f64; 3],
    pub fwd_quotes: [f64; 3],
    pub inflation_quotes: Vec<(String, f64)>,
    pub heston_params: HestonParams<f64>,
    pub eq_spot: f64,
    pub eq_vol: f64,
}
impl MarketSnapshot {
    fn curve_fingerprint(&self) -> CurveCacheFingerprint {
        CurveCacheFingerprint {
            ref_date: self.ref_date.0,
            ois_quotes: self.ois_quotes.map(canonical_f64_bits),
            fwd_quotes: self.fwd_quotes.map(canonical_f64_bits),
        }
    }

    fn market_context(&self, ois: DiscountCurve, forward: DiscountCurve) -> MarketContext<f64> {
        MarketContext::new()
            .with_reference_date(self.ref_date)
            .with_discount_curve(DiscountCurveId::USD_SOFR, ois)
            .with_forward_curve(ForwardIndexId::USD_SOFR, forward)
            .with_spot("EQ", self.eq_spot)
            .with_vol("EQ", self.eq_vol)
    }

    /// Display adapter with exponential curves if the quoted swaps cannot be calibrated.
    pub fn to_market_context(&self) -> MarketContext<f64> {
        self.try_to_market_context_typed().unwrap_or_else(|_| {
            let fallback = |quotes: [f64; 3]| {
                let dfs = quotes.into_iter().zip(TENORS).map(|(r, t)| (-r * t).exp());
                DiscountCurve::new(self.ref_date, TENORS.to_vec(), dfs.collect())
            };
            self.market_context(fallback(self.ois_quotes), fallback(self.fwd_quotes))
        })
    }

    /// Materialize a calibrated market context and report failures as text.
    pub fn try_to_market_context(&self) -> Result<MarketContext<f64>, String> {
        self.try_to_market_context_typed()
            .map_err(|error| error.to_string())
    }

    /// Strict typed variant of [`Self::try_to_market_context`].
    pub fn try_to_market_context_typed(&self) -> Result<MarketContext<f64>, PortfolioError> {
        let system = try_build_curve_system_typed(self)?;
        Ok(self.market_context(system.curves[0].clone(), system.curves[1].clone()))
    }
}
#[derive(Clone, Debug, PartialEq)]
pub enum PortfolioTrade {
    IrsSwap {
        id: usize,
        notional: f64,
        fixed_rate: f64,
        maturity_years: usize,
    },
    /// COS mark with contour repricing if the price or sensitivities fail
    /// bounds or change materially under series refinement.
    HestonEuropeanOption {
        id: usize,
        strike: f64,
        expiry: f64,
        is_call: bool,
        notional: f64,
    },
    ScriptedNote {
        id: usize,
        program: BytecodeProgram,
        expiry: f64,
    },
    BermudanSwaption {
        id: usize,
        notional: f64,
        fixed_rate: f64,
        exercise_years: Vec<usize>,
        maturity_years: usize,
        is_payer: bool,
        hw_a: f64,
        hw_sigma: f64,
    },
    /// Annual coupons, 30-day call notice, a 130% parity soft-call trigger and no dividends.
    ConvertibleBond {
        id: usize,
        notional: f64,
        /// Index into the snapshot's 1Y/2Y/5Y tenors; larger indices clamp to 5Y.
        maturity_tenor_idx: usize,
        conversion_ratio: f64,
        coupon_rate: f64,
        credit_spread: f64,
        call_price: Option<f64>,
        put_price: Option<f64>,
        steps: usize,
    },
}

impl PortfolioTrade {
    /// Identifier used for valuation and cache lookups.
    pub fn id(&self) -> usize {
        match self {
            Self::IrsSwap { id, .. }
            | Self::HestonEuropeanOption { id, .. }
            | Self::ScriptedNote { id, .. }
            | Self::BermudanSwaption { id, .. }
            | Self::ConvertibleBond { id, .. } => *id,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct TradeValuation {
    pub id: usize,
    pub npv: f64,
    pub par_dv01: Vec<f64>,
    pub eq_delta: f64,
}
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PortfolioRiskSummary {
    pub total_npv: f64,
    pub total_par_dv01: Vec<f64>,
    pub total_eq_delta: f64,
    pub curve_recomputes: usize,
    pub trade_recomputes: usize,
    /// Per-call counters. The `total_*` fields below are lifetime counters;
    /// all other recompute fields describe only the current evaluation.
    pub last_curve_recomputes: usize,
    pub last_trade_recomputes: usize,
    pub total_curve_recomputes: usize,
    pub total_trade_recomputes: usize,
}

/// Bootstrap the OIS and forwarding curves used by the portfolio dependency
/// graph.  The three pillars are deliberately the contractual 1Y/2Y/5Y
/// maturities represented by the snapshot quote arrays (rather than array
/// indices interpreted as years).
pub fn build_curve_system(s: &MarketSnapshot) -> Arc<CalibratedCurveSystem> {
    try_build_curve_system(s).expect("curve calibration")
}

/// Fallible form of [`build_curve_system`].  Portfolio services should use
/// this form so malformed quotes are reported to the caller instead of being
/// converted into a panic (or, worse, an unconverged valuation).
pub fn try_build_curve_system(s: &MarketSnapshot) -> Result<Arc<CalibratedCurveSystem>, String> {
    try_build_curve_system_typed(s).map_err(|error| error.to_string())
}

/// Strict typed form of [`try_build_curve_system`].
///
/// The `String`-returning function remains as a compatibility adapter for
/// callers that already expose textual diagnostics.
pub fn try_build_curve_system_typed(
    s: &MarketSnapshot,
) -> Result<Arc<CalibratedCurveSystem>, PortfolioError> {
    let reference_date = s.ref_date;
    let calendar = BitsetCalendar::null_calendar();
    let mut ois = Vec::with_capacity(TENORS.len());
    let mut fwd = Vec::with_capacity(TENORS.len());
    for (i, years) in TENORS.into_iter().enumerate() {
        let end = calendar
            .try_advance(
                reference_date,
                Period::Years(years as i32),
                BusinessDayConvention::Unadjusted,
                false,
            )
            .map_err(|e| PortfolioError::CurveCalibration(format!("{years}Y maturity: {e}")))?;
        ois.push(ql_curves::OisSwapInstrument {
            start: reference_date,
            end,
            fixed_rate: s.ois_quotes[i],
            frequency: Frequency::Annual,
            day_counter: DayCounter::Act365Fixed,
        });
        fwd.push(ql_curves::IrsSwapInstrument {
            start: reference_date,
            end,
            fixed_rate: s.fwd_quotes[i],
            frequency: Frequency::Annual,
            day_counter: DayCounter::Act365Fixed,
        });
    }
    let ois_refs: Vec<&dyn ql_curves::SingleCurveHelper> = ois
        .iter()
        .map(|helper| helper as &dyn ql_curves::SingleCurveHelper)
        .collect();
    CalibratedCurveSystem::from_multicurve_helpers(reference_date, &ois_refs, &fwd)
        .map(Arc::new)
        .map_err(|e| PortfolioError::CurveCalibration(format!("curve calibration failed: {e:?}")))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CurveCacheFingerprint {
    ref_date: i32,
    ois_quotes: [u64; 3],
    fwd_quotes: [u64; 3],
}

struct CachedTradeValuation {
    trade: PortfolioTrade,
    market: Arc<MarketSnapshot>,
    valuation: TradeValuation,
}

impl PartialEq for CachedTradeValuation {
    fn eq(&self, other: &Self) -> bool {
        self.trade == other.trade
            && same_market_snapshot(&self.market, &other.market)
            && self.valuation == other.valuation
    }
}

fn curve_views<'a>(
    system: &'a CalibratedCurveSystem,
    parameters: &'a [TapeVar],
) -> [DiscountCurveSlice<'a, TapeVar>; 2] {
    let (ois, fwd) = parameters.split_at(system.ois_pillars);
    let [discount, forward] = [&system.curves[0], &system.curves[1]];
    [
        DiscountCurveSlice::new(discount.reference_date, &discount.times, ois),
        DiscountCurveSlice::new(forward.reference_date, &forward.times, fwd),
    ]
}

fn heston_price(
    params: HestonParams<f64>,
    spot: Dual<2>,
    strike: f64,
    expiry: f64,
    rate: Dual<2>,
    is_call: bool,
) -> Option<Dual<2>> {
    let params = HestonParams {
        v0: Dual::from_f64(params.v0),
        kappa: Dual::from_f64(params.kappa),
        theta: Dual::from_f64(params.theta),
        sigma_v: Dual::from_f64(params.sigma_v),
        rho: Dual::from_f64(params.rho),
    };
    let discounted_strike = strike * (-rate.val * expiry).exp();
    let (long, short, sign) = if is_call {
        (spot.val, discounted_strike, 1.)
    } else {
        (discounted_strike, spot.val, -1.)
    };
    let within_bounds = |price: &Dual<2>| {
        let eps = 64. * f64::EPSILON;
        price.all_lanes_finite()
            && price.val >= (long - short).max(0.) - eps * long
            && price.val <= long * (1. + eps)
            && (-eps..=1. + eps).contains(&(sign * price.d[0]))
    };
    let strike = Dual::from_f64(strike);
    let expiry = Dual::from_f64(expiry);
    let cos = |terms, width| {
        heston_cos_price(
            spot,
            strike,
            expiry,
            rate,
            Dual::zero(),
            &params,
            terms,
            width,
            is_call,
        )
    };
    // Vary both the interval and frequency cutoff. An unresolved series
    // can still give a plausible price while missing most of the delta.
    let coarse = cos(160, 10.);
    if within_bounds(&coarse) {
        let fine = cos(256, 12.);
        let gap = fine - coarse;
        let tol = spot.val * 1e-8;
        if within_bounds(&fine)
            && gap.val.abs() <= tol
            && gap.d[0].abs() <= 1e-8
            && gap.d[1].abs() <= tol * expiry.val.max(1.)
        {
            return Some(fine);
        }
    }
    // Reprice the whole dual so risk stays consistent with PV.
    try_price_optimal_contour_strip(
        &params,
        spot,
        &[strike],
        rate,
        Dual::zero(),
        expiry,
        is_call,
        &Default::default(),
    )
    .ok()?
    .pop()
    .filter(within_bounds)
}

#[derive(Default)]
pub struct PortfolioDag {
    cached_curves: Option<(CurveCacheFingerprint, Arc<CalibratedCurveSystem>)>,
    curve_recomputes: usize,
    cache: BTreeMap<usize, CachedTradeValuation>,
    trade_recomputes: usize,
    /// Lifetime number of curve recalibrations.  Unlike `curve_recomputes`,
    /// this value is never reset and is suitable for service telemetry.
    pub total_curve_recomputes: usize,
    /// Lifetime number of dirty trade valuations.
    pub total_trade_recomputes: usize,
}

impl PartialEq for PortfolioDag {
    fn eq(&self, other: &Self) -> bool {
        let cached_curves_equal = match (&self.cached_curves, &other.cached_curves) {
            (None, None) => true,
            (Some((left, _)), Some((right, _))) => left == right,
            _ => false,
        };
        cached_curves_equal
            && self.curve_recomputes == other.curve_recomputes
            && self.trade_recomputes == other.trade_recomputes
            && self.total_curve_recomputes == other.total_curve_recomputes
            && self.total_trade_recomputes == other.total_trade_recomputes
            && self.cache == other.cache
    }
}

impl PortfolioDag {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn evaluate_portfolio(
        &mut self,
        s: &MarketSnapshot,
        trades: &[PortfolioTrade],
    ) -> PortfolioRiskSummary {
        self.try_evaluate_portfolio(trades, s)
            .unwrap_or_else(|e| panic!("portfolio evaluation failed: {e}"))
    }

    /// Evaluate a portfolio and report duplicate IDs or curve calibration
    /// failures without panicking.  The argument order follows the canonical
    /// workflow (`trades`, then immutable market snapshot); the legacy
    /// `evaluate_portfolio(market, trades)` wrapper remains available.
    pub fn try_evaluate_portfolio(
        &mut self,
        trades: &[PortfolioTrade],
        s: &MarketSnapshot,
    ) -> Result<PortfolioRiskSummary, String> {
        self.try_evaluate_portfolio_typed(trades, s)
            .map_err(|error| error.to_string())
    }

    /// Strict portfolio evaluation with a typed operational error contract.
    ///
    /// This is the preferred service-facing entry point. The legacy
    /// [`Self::try_evaluate_portfolio`] adapter remains available for callers
    /// that require its `String` error type.
    pub fn try_evaluate_portfolio_typed(
        &mut self,
        trades: &[PortfolioTrade],
        s: &MarketSnapshot,
    ) -> Result<PortfolioRiskSummary, PortfolioError> {
        self.evaluate_internal(trades, s, true)
    }

    fn evaluate_internal(
        &mut self,
        trades: &[PortfolioTrade],
        s: &MarketSnapshot,
        reuse: bool,
    ) -> Result<PortfolioRiskSummary, PortfolioError> {
        let mut ids = BTreeSet::new();
        for trade in trades {
            let id = trade.id();
            if !ids.insert(id) {
                return Err(PortfolioError::DuplicateTradeId(id));
            }
        }
        let cached = if reuse {
            self.cached_curve_system(s)
        } else {
            None
        };
        let curve_recomputes = usize::from(cached.is_none());
        let curves = if let Some(curves) = cached {
            curves
        } else {
            try_build_curve_system_typed(s)?
        };
        // Cached contractual terms are finite, so derived equality also handles signed zero.
        let dirty: Vec<_> = trades
            .iter()
            .filter(|t| {
                !reuse
                    || self.cache.get(&t.id()).is_none_or(|entry| {
                        entry.trade != **t || !same_market_for_trade(&entry.market, s, t)
                    })
            })
            .collect();
        // Collect before propagating errors to preserve caller order across workers.
        let mut updates = BTreeMap::new();
        if !dirty.is_empty() {
            let values: Vec<_> = dirty
                .par_iter()
                .map(|t| Self::value_trade(t, s, &curves))
                .collect();
            let market = Arc::new(s.clone());
            for (trade, value) in dirty.into_iter().zip(values) {
                let valuation = value?;
                updates.insert(
                    valuation.id,
                    CachedTradeValuation {
                        trade: trade.clone(),
                        market: Arc::clone(&market),
                        valuation,
                    },
                );
            }
        }
        let mut total_npv = 0.0;
        let mut total_eq_delta = 0.0;
        let mut total_par_dv01 = Vec::new();
        // Sum in portfolio order and keep the live trade cache intact on overflow.
        for trade in trades {
            let id = trade.id();
            let valuation = &updates
                .get(&id)
                .or_else(|| self.cache.get(&id))
                .ok_or(PortfolioError::CacheUnavailable)?
                .valuation;
            let next_npv = total_npv + valuation.npv;
            let next_delta = total_eq_delta + valuation.eq_delta;
            if !next_npv.is_finite() {
                return Err(PortfolioError::Numerical(
                    "aggregated PV is non-finite".to_string(),
                ));
            }
            if !next_delta.is_finite() {
                return Err(PortfolioError::Numerical(
                    "aggregated equity delta is non-finite".to_string(),
                ));
            }
            total_npv = next_npv;
            total_eq_delta = next_delta;
            if total_par_dv01.len() < valuation.par_dv01.len() {
                total_par_dv01.resize(valuation.par_dv01.len(), 0.0);
            }
            for (bucket, value) in valuation.par_dv01.iter().enumerate() {
                let next = total_par_dv01[bucket] + value;
                if !next.is_finite() {
                    return Err(PortfolioError::Numerical(format!(
                        "aggregated rate bucket {bucket} is non-finite"
                    )));
                }
                total_par_dv01[bucket] = next;
            }
        }
        // Publish curves and marks together only after the whole book succeeds.
        self.curve_recomputes = curve_recomputes;
        self.trade_recomputes = updates.len();
        self.cached_curves = Some((s.curve_fingerprint(), curves));
        self.cache.retain(|id, _| ids.contains(id));
        self.cache.extend(updates);
        self.total_curve_recomputes += self.curve_recomputes;
        self.total_trade_recomputes += self.trade_recomputes;
        Ok(PortfolioRiskSummary {
            total_npv,
            total_eq_delta,
            total_par_dv01,
            curve_recomputes: self.curve_recomputes,
            trade_recomputes: self.trade_recomputes,
            last_curve_recomputes: self.curve_recomputes,
            last_trade_recomputes: self.trade_recomputes,
            total_curve_recomputes: self.total_curve_recomputes,
            total_trade_recomputes: self.total_trade_recomputes,
        })
    }

    /// Convenience alias for integrations that mirror the legacy
    /// `evaluate_portfolio(market, trades)` argument order.
    pub fn try_evaluate_portfolio_market_first(
        &mut self,
        s: &MarketSnapshot,
        trades: &[PortfolioTrade],
    ) -> Result<PortfolioRiskSummary, String> {
        self.try_evaluate_portfolio(trades, s)
    }

    /// Remove all cached trade valuations while retaining calibrated curves.
    pub fn clear_cache(&mut self) {
        self.cache.clear();
    }

    /// Remove both curve and trade caches.
    pub fn clear_all_caches(&mut self) {
        self.cached_curves = None;
        self.cache.clear();
    }

    /// Evaluate without consulting previously cached curves or trades.
    pub fn try_evaluate_portfolio_uncached(
        &mut self,
        trades: &[PortfolioTrade],
        s: &MarketSnapshot,
    ) -> Result<PortfolioRiskSummary, String> {
        self.try_evaluate_portfolio_uncached_typed(trades, s)
            .map_err(|error| error.to_string())
    }

    /// Strict typed form of [`Self::try_evaluate_portfolio_uncached`].
    pub fn try_evaluate_portfolio_uncached_typed(
        &mut self,
        trades: &[PortfolioTrade],
        s: &MarketSnapshot,
    ) -> Result<PortfolioRiskSummary, PortfolioError> {
        self.evaluate_internal(trades, s, false)
    }

    /// Share the last successful calibration if its date and curve quotes match.
    pub fn cached_curve_system(
        &self,
        market: &MarketSnapshot,
    ) -> Option<Arc<CalibratedCurveSystem>> {
        let (key, curves) = self.cached_curves.as_ref()?;
        (*key == market.curve_fingerprint()).then(|| Arc::clone(curves))
    }

    /// Number of currently cached (live) trade valuations.
    pub fn cached_trade_count(&self) -> usize {
        self.cache.len()
    }

    /// Last evaluated valuation for a live trade; does not trigger pricing.
    pub fn cached_trade_valuation(&self, id: usize) -> Option<&TradeValuation> {
        self.cache.get(&id).map(|entry| &entry.valuation)
    }

    fn value_trade(
        t: &PortfolioTrade,
        s: &MarketSnapshot,
        curves: &CalibratedCurveSystem,
    ) -> Result<TradeValuation, PortfolioError> {
        let invalid =
            |reason: &str| PortfolioError::Numerical(format!("trade {}: {reason}", t.id()));
        // Equity pricers depend on the curve through one continuous zero rate.
        // Price once with spot and rate tangents, then map the rate risk to quotes.
        let equity_inputs = |expiry: f64| {
            let (rate, risk) = curves
                .value_and_par_dv01(|params| curve_views(curves, params)[0].zero_rate(expiry));
            (
                Dual::<2>::variable(s.eq_spot, 0),
                Dual::<2>::variable(rate, 1),
                risk,
            )
        };
        let equity_value = |price: Dual<2>, mut par_dv01: Vec<f64>| {
            for quote in &mut par_dv01 {
                *quote *= price.d[1];
            }
            TradeValuation {
                id: t.id(),
                npv: price.val,
                eq_delta: price.d[0],
                par_dv01,
            }
        };
        Ok(match t {
            PortfolioTrade::IrsSwap {
                id,
                notional,
                fixed_rate,
                maturity_years,
            } => {
                if !notional.is_finite() || !fixed_rate.is_finite() || *maturity_years == 0 {
                    return Err(invalid("IRS requires finite terms and a positive maturity"));
                }
                let years = i32::try_from(*maturity_years)
                    .map_err(|_| invalid("IRS maturity out of range"))?;
                let calendar = Arc::new(BitsetCalendar::weekend_only());
                let bdc = BusinessDayConvention::Unadjusted;
                let termination_date = calendar
                    .try_advance(s.ref_date, Period::Years(years), bdc, false)
                    .map_err(|err| invalid(&err.to_string()))?;
                let spec = VanillaSwapSpec {
                    effective_date: s.ref_date,
                    termination_date,
                    notional: *notional,
                    fixed_rate_or_coupon: *fixed_rate,
                    fixed_tenor: Period::Years(1),
                    float_tenor: Period::Years(1),
                    calendar,
                    bdc,
                    fixed_dc: DayCounter::Act365Fixed,
                    float_dc: DayCounter::Act365Fixed,
                    swap_type: SwapType::Payer,
                };
                let resolved = spec
                    .try_resolve(s.ref_date)
                    .map_err(|err| invalid(&err.to_string()))?;
                let (npv, dv) = curves.value_and_par_dv01(|params| {
                    let [ois, fwd] = curve_views(curves, params);
                    resolved.npv(&ois, &fwd)
                });
                TradeValuation {
                    id: *id,
                    npv,
                    par_dv01: dv,
                    eq_delta: 0.,
                }
            }
            PortfolioTrade::BermudanSwaption {
                id,
                notional,
                fixed_rate,
                exercise_years,
                maturity_years,
                is_payer,
                hw_a,
                hw_sigma,
            } => {
                if !notional.is_finite()
                    || !fixed_rate.is_finite()
                    || *maturity_years > (Date::MAX.year() - s.ref_date.year()) as usize
                    || exercise_years.is_empty()
                    || exercise_years.iter().any(|year| year >= maturity_years)
                    || !(*hw_a * *maturity_years as f64).is_finite()
                    || !hw_sigma.is_finite()
                    || *hw_sigma < 0.0
                {
                    return Err(invalid("Bermudan schedule or model out of range"));
                }
                let swap = BermudanSwaption {
                    notional: *notional,
                    strike: *fixed_rate,
                    exercise_times: exercise_years.iter().map(|x| *x as f64).collect(),
                    swap_times: (0..=*maturity_years).map(|x| x as f64).collect(),
                    is_payer: *is_payer,
                    settlement: SwaptionSettlement::Physical,
                };
                let (npv, dv) = curves.value_and_par_dv01(|params| {
                    let [ois, fwd] = curve_views(curves, params);
                    HullWhiteBermudanTreeEngine { steps: 60 }.price(
                        &ql_models::HullWhite1F {
                            a: TapeVar::from_f64(*hw_a),
                            sigma: TapeVar::from_f64(*hw_sigma),
                        },
                        &ois,
                        &fwd,
                        &swap,
                    )
                });
                TradeValuation {
                    id: *id,
                    npv,
                    par_dv01: dv,
                    eq_delta: 0.0,
                }
            }
            PortfolioTrade::HestonEuropeanOption {
                strike,
                expiry,
                is_call,
                notional,
                ..
            } => {
                if !strike.is_finite()
                    || *strike < 0.0
                    || !expiry.is_finite()
                    || *expiry < 0.0
                    || !notional.is_finite()
                    || !s.eq_spot.is_finite()
                    || s.eq_spot <= 0.0
                    || !s.heston_params.is_valid()
                {
                    return Err(invalid("invalid Heston option terms or market"));
                }
                let (spot, rate, risk) = equity_inputs(*expiry);
                let price = heston_price(s.heston_params, spot, *strike, *expiry, rate, *is_call)
                    .ok_or_else(|| invalid("invalid Heston price or sensitivity"))?;
                equity_value(price * *notional, risk)
            }
            PortfolioTrade::ConvertibleBond {
                id,
                notional,
                maturity_tenor_idx,
                conversion_ratio,
                coupon_rate,
                credit_spread,
                call_price,
                put_price,
                steps,
            } => {
                let invalid = |message: &str| {
                    PortfolioError::InvalidConvertibleInput(format!("trade {id}: {message}"))
                };
                if !notional.is_finite() || !(1..=4096).contains(steps) {
                    return Err(invalid("invalid notional or step count"));
                }
                if *maturity_tenor_idx >= TENORS.len() {
                    return Err(invalid("maturity tenor index out of range"));
                }
                if !conversion_ratio.is_finite() || *conversion_ratio <= 0.0 {
                    return Err(invalid("invalid conversion ratio"));
                }
                let maturity = TENORS[*maturity_tenor_idx];
                let term_spec = CurveConvertibleTerms {
                    maturity,
                    conversion_ratio: *conversion_ratio,
                    coupon_rate: *coupon_rate,
                    credit_spread: *credit_spread,
                    call_price: *call_price,
                    put_price: *put_price,
                    steps: *steps,
                };
                let ois_dual = F64DiscountCurveView(&curves.curves[0]);
                let spot_dual = Dual::<1>::variable(s.eq_spot, 0);
                let vol_dual = Dual::<1>::from_value(s.eq_vol);
                let unit_price_dual =
                    try_price_convertible_with_curve(&term_spec, spot_dual, vol_dual, &ois_dual)
                        .map_err(|msg| invalid(&msg))?;
                let scale = *notional / 100.0;
                let scaled_dual = unit_price_dual * scale;
                if !unit_price_dual.all_lanes_finite() || !scaled_dual.all_lanes_finite() {
                    return Err(invalid("valuation or scaled risk overflow"));
                }
                let (unit_npv, mut par_dv01) = curves.value_and_par_dv01(|params| {
                    let [ois, _] = curve_views(curves, params);
                    try_price_convertible_with_curve(
                        &term_spec,
                        TapeVar::from_f64(s.eq_spot),
                        TapeVar::from_f64(s.eq_vol),
                        &ois,
                    )
                    .expect("validated convertible bond curve pricing")
                });
                let npv = unit_npv * scale;
                for quote in &mut par_dv01 {
                    *quote *= scale;
                }
                if !npv.is_finite()
                    || !scaled_dual.d[0].is_finite()
                    || par_dv01.iter().any(|x| !x.is_finite())
                {
                    return Err(invalid("valuation or scaled risk overflow"));
                }
                TradeValuation {
                    id: *id,
                    npv,
                    eq_delta: scaled_dual.d[0],
                    par_dv01,
                }
            }
            PortfolioTrade::ScriptedNote {
                id,
                program,
                expiry,
            } => {
                if !expiry.is_finite() || *expiry < 0.0 || !s.eq_spot.is_finite() || s.eq_spot <= 0.
                {
                    return Err(invalid("invalid scripted note expiry or spot"));
                }
                program.validate().map_err(|err| invalid(&err))?;
                if std::alloc::Layout::array::<TapeVar<f64>>(program.num_vars).is_err()
                    || std::alloc::Layout::array::<Dual<1>>(program.num_vars).is_err()
                {
                    return Err(invalid("script variable buffer out of range"));
                }
                let checked = !s.eq_vol.is_nan();
                if checked && (!s.eq_vol.is_finite() || s.eq_vol < 0.0) {
                    return Err(invalid(
                        "GBM parameters must be finite with positive spot and non-negative volatility",
                    ));
                }
                let ois_dual = F64DiscountCurveView(&curves.curves[0]);
                let price_dual = if checked {
                    price_scripted_gbm_with_curve::<Dual<1>, true>(
                        program,
                        Dual::<1>::variable(s.eq_spot, 0),
                        Dual::<1>::from_value(s.eq_vol),
                        &ois_dual,
                        1024,
                        42,
                    )
                    .map_err(|err| invalid(&err))?
                } else {
                    // Legacy snapshots treat NaN volatility payloads as one cache key.
                    price_scripted_gbm_with_curve::<Dual<1>, false>(
                        program,
                        Dual::<1>::variable(s.eq_spot, 0),
                        Dual::<1>::from_value(s.eq_vol),
                        &ois_dual,
                        1024,
                        42,
                    )
                    .map_err(|err| invalid(&err))?
                };
                let (npv, par_dv01) = curves.value_and_par_dv01(|params| {
                    let [ois, _] = curve_views(curves, params);
                    price_scripted_gbm_with_curve::<TapeVar<f64>, false>(
                        program,
                        TapeVar::from_f64(s.eq_spot),
                        TapeVar::from_f64(s.eq_vol),
                        &ois,
                        1024,
                        42,
                    )
                    .expect("validated scripted note curve pricing")
                });
                TradeValuation {
                    id: *id,
                    npv,
                    eq_delta: price_dual.d[0],
                    par_dv01,
                }
            }
        })
    }
}

struct F64DiscountCurveView<'a>(&'a DiscountCurve<f64>);

impl F64DiscountCurveView<'_> {
    #[inline]
    fn discount_factor<T: Real>(&self, t: f64) -> T {
        T::from_f64(self.0.discount_factor(t))
    }
}

trait DiscountTermView<T: Real> {
    fn discount_at(&self, t: f64) -> T;
}

impl<T: Real> DiscountTermView<T> for DiscountCurveSlice<'_, T> {
    #[inline]
    fn discount_at(&self, t: f64) -> T {
        if t == 0.0 {
            T::one()
        } else {
            self.discount_factor(t)
        }
    }
}

impl<T: Real> DiscountTermView<T> for F64DiscountCurveView<'_> {
    #[inline]
    fn discount_at(&self, t: f64) -> T {
        if t == 0.0 {
            T::one()
        } else {
            self.discount_factor(t)
        }
    }
}

#[derive(Clone, Copy)]
struct CurveConvertibleTerms {
    maturity: f64,
    conversion_ratio: f64,
    coupon_rate: f64,
    credit_spread: f64,
    call_price: Option<f64>,
    put_price: Option<f64>,
    steps: usize,
}

#[inline]
fn crr_step_from_carry_dt<T: Real>(carry_dt: T, vol: T, dt: f64) -> Result<(T, T, T), String> {
    let (up, down, p) = if vol.val() == 0.0 || dt == 0.0 {
        let growth = carry_dt.exp();
        (growth, growth, T::from_f64(0.5))
    } else {
        let h = vol * dt.sqrt();
        let up = h.exp();
        let down = T::one() / up;
        (up, down, (carry_dt + h).exp_m1() / (h * 2.0).exp_m1())
    };
    if ![up, down, p].iter().all(Real::all_lanes_finite) || up.val() <= 0.0 || down.val() <= 0.0 {
        return Err("non-finite CRR lattice step".into());
    }
    if !(0.0..=1.0).contains(&p.val()) {
        return Err("CRR probability outside [0, 1], refine the time grid".into());
    }
    Ok((up, down, p))
}

#[inline]
fn notice_conversion_step<T: Real>(spot: T, ratio: T, continuation: (T, T)) -> (T, T) {
    let conversion = spot * ratio;
    if conversion.val() > continuation.0.val() {
        (conversion, T::zero())
    } else {
        continuation
    }
}

#[derive(Clone, Copy)]
struct CurveNoticePiece<T: Real> {
    lower: T,
    coefficients: [T; 4],
}

struct CurveNoticeSurface<T: Real> {
    pieces: Vec<CurveNoticePiece<T>>,
}

impl<T: Real> CurveNoticeSurface<T> {
    fn at(&self, spot: T) -> (T, T) {
        let i = self
            .pieces
            .partition_point(|p| p.lower.val() < spot.val())
            .saturating_sub(1);
        let [a, b, c, d] = self.pieces[i].coefficients;
        (a * spot + b, c * spot + d)
    }

    fn coupon_and_conversion(&mut self, coupon: T, ratio: T) {
        let mut pieces = Vec::with_capacity(self.pieces.len() + 1);
        let mut previous_converted = false;
        for (i, piece) in self.pieces.iter().enumerate() {
            let [a, b, c, d] = piece.coefficients;
            let b = b + coupon;
            let d = d + coupon;
            let upper = self.pieces.get(i + 1).map(|p| p.lower);
            let slope = a - ratio;
            let root = if slope.val() != 0.0 {
                Some(-b / slope)
            } else {
                None
            };
            let root = root.filter(|r| {
                r.val().is_finite()
                    && r.val() > piece.lower.val()
                    && upper.is_none_or(|u| r.val() < u.val())
            });
            let boundaries = [Some(piece.lower), root];
            for (j, lower) in boundaries.into_iter().enumerate() {
                let Some(lower) = lower else { continue };
                let end = if j == 0 { root.or(upper) } else { upper };
                let sample = end.map_or(lower * 2.0 + 1.0, |u| (lower + u) * 0.5);
                let converted = (slope * sample + b).val() < 0.0;
                let coefficients = if converted {
                    [ratio, T::zero(), T::zero(), T::zero()]
                } else {
                    [a, b, c, d]
                };
                if !converted || !previous_converted {
                    pieces.push(CurveNoticePiece {
                        lower,
                        coefficients,
                    });
                }
                previous_converted = converted;
            }
        }
        self.pieces = pieces;
    }

    #[allow(clippy::too_many_arguments)]
    fn build(
        start: f64,
        duration: f64,
        steps: usize,
        call: T,
        ratio: T,
        coupon_rate: f64,
        credit_spread: f64,
        vol: T,
        coupon_times: &[f64],
        ois: &impl DiscountTermView<T>,
    ) -> Result<Self, String> {
        let mut surface = Self {
            pieces: vec![CurveNoticePiece {
                lower: T::zero(),
                coefficients: [T::zero(), call, T::zero(), call],
            }],
        };
        if duration <= 1e-12 {
            surface.coupon_and_conversion(T::zero(), ratio);
            return Ok(surface);
        }
        let end = start + duration;
        let dt = duration / steps as f64;
        let mut coupons = vec![T::zero(); steps + 1];
        let mut prev_c = 0.0;
        for &ct in coupon_times {
            if ct > start + 1e-12 && ct <= end + 1e-12 {
                let k = (((ct - start) / dt).round() as usize).clamp(1, steps);
                coupons[k] += T::from_f64(100.0 * coupon_rate * (ct - prev_c));
            }
            prev_c = ct;
        }
        surface.coupon_and_conversion(coupons[steps], ratio);
        let credit_decay = (-credit_spread * dt).exp();
        for step_idx in (0..steps).rev() {
            let t0 = start + dt * step_idx as f64;
            let t1 = start + dt * (step_idx + 1) as f64;
            let p0 = ois.discount_at(t0);
            let p1 = ois.discount_at(t1);
            if !p0.all_lanes_finite()
                || !p1.all_lanes_finite()
                || p0.val() <= 0.0
                || p1.val() <= 0.0
            {
                return Err("non-finite or non-positive discount factor in notice lattice".into());
            }
            let rf = p1 / p0;
            let credit = rf * credit_decay;
            let carry_dt = (p0 / p1).ln();
            let (u, d, p) = crr_step_from_carry_dt(carry_dt, vol, dt)?;
            let q = T::one() - p;

            let mut boundaries: Vec<_> = surface
                .pieces
                .iter()
                .flat_map(|piece| [piece.lower / u, piece.lower / d])
                .collect();
            boundaries.sort_by(|a, b| a.val().total_cmp(&b.val()));
            boundaries.dedup_by(|a, b| {
                (a.val() - b.val()).abs() <= 16.0 * f64::EPSILON * a.val().abs().max(b.val().abs())
            });
            let mut pieces = Vec::with_capacity(boundaries.len());
            let (mut up_idx, mut dn_idx) = (0, 0);
            for (i, &lower) in boundaries.iter().enumerate() {
                let sample = boundaries
                    .get(i + 1)
                    .map_or(lower * 2.0 + 1.0, |&hi| (lower + hi) * 0.5);
                while up_idx + 1 < surface.pieces.len()
                    && surface.pieces[up_idx + 1].lower.val() < (sample * u).val()
                {
                    up_idx += 1;
                }
                while dn_idx + 1 < surface.pieces.len()
                    && surface.pieces[dn_idx + 1].lower.val() < (sample * d).val()
                {
                    dn_idx += 1;
                }
                let [au, bu, cu, du] = surface.pieces[up_idx].coefficients;
                let [ad, bd, cd, dd] = surface.pieces[dn_idx].coefficients;
                let cash_slope = credit * (p * cu * u + q * cd * d);
                let cash_intercept = credit * (p * du + q * dd);
                pieces.push(CurveNoticePiece {
                    lower,
                    coefficients: [
                        rf * (p * (au - cu) * u + q * (ad - cd) * d) + cash_slope,
                        rf * (p * (bu - du) + q * (bd - dd)) + cash_intercept,
                        cash_slope,
                        cash_intercept,
                    ],
                });
            }
            surface.pieces = pieces;
            surface.coupon_and_conversion(coupons[step_idx], ratio);
        }
        Ok(surface)
    }
}

fn try_price_convertible_with_curve<T: Real>(
    terms: &CurveConvertibleTerms,
    spot: T,
    vol: T,
    ois: &impl DiscountTermView<T>,
) -> Result<T, String> {
    if !spot.all_lanes_finite()
        || spot.val() <= 0.0
        || !vol.all_lanes_finite()
        || vol.val() < 0.0
        || !terms.coupon_rate.is_finite()
        || terms.coupon_rate < 0.0
        || !terms.credit_spread.is_finite()
        || terms.credit_spread < 0.0
        || terms.call_price.is_some_and(|c| !c.is_finite() || c < 0.0)
        || terms.put_price.is_some_and(|p| !p.is_finite() || p < 0.0)
    {
        return Err("invalid convertible bond financial terms".into());
    }
    let steps = terms.steps;
    if std::alloc::Layout::array::<(T, T)>(steps.saturating_add(1)).is_err() {
        return Err("invalid convertible grid size".into());
    }
    let maturity = terms.maturity;
    let trigger = 130.0 / terms.conversion_ratio;
    if !trigger.is_finite() || trigger <= 0.0 {
        return Err("invalid soft-call trigger".into());
    }
    let p_mat = ois.discount_at(maturity);
    if !p_mat.all_lanes_finite() || p_mat.val() <= 0.0 {
        return Err("non-finite or non-positive terminal discount factor".into());
    }
    let cash_scale = 100.0 * (1.0 + terms.coupon_rate * maturity)
        + terms.call_price.unwrap_or(0.0)
        + terms.put_price.unwrap_or(0.0);
    let r_abs = (p_mat.val().ln() / maturity).abs();
    if !(cash_scale * (r_abs * maturity).exp()).is_finite()
        || !((r_abs + terms.credit_spread) * maturity).is_finite()
    {
        return Err("convertible cashflow overflow".into());
    }

    let dt = maturity / steps as f64;
    let coupon_times: Vec<f64> = (1..=maturity as usize).map(|y| y as f64).collect();
    let mut coupons = vec![T::zero(); steps + 1];
    let mut prev_c = 0.0;
    for &ct in &coupon_times {
        let k = ((ct / dt).round() as usize).clamp(1, steps);
        coupons[k] += T::from_f64(100.0 * terms.coupon_rate * (ct - prev_c));
        prev_c = ct;
    }

    // Precompute per-step curve discount factors and risk-neutral CRR step probabilities.
    let mut step_df = Vec::with_capacity(steps);
    let mut step_credit = Vec::with_capacity(steps);
    let mut step_prob = Vec::with_capacity(steps);
    let credit_decay = (-terms.credit_spread * dt).exp();
    let is_det = vol.val() == 0.0;
    let h = vol * dt.sqrt();
    let u_const = h.exp();
    let d_const = T::one() / u_const;

    let mut det_growth = if is_det {
        Vec::with_capacity(steps + 1)
    } else {
        Vec::new()
    };
    if is_det {
        det_growth.push(T::one());
    }
    for k in 0..steps {
        let t0 = dt * k as f64;
        let t1 = dt * (k + 1) as f64;
        let p0 = ois.discount_at(t0);
        let p1 = ois.discount_at(t1);
        if !p0.all_lanes_finite() || !p1.all_lanes_finite() || p0.val() <= 0.0 || p1.val() <= 0.0 {
            return Err("non-finite or non-positive step discount factor".into());
        }
        let rf = p1 / p0;
        let credit = rf * credit_decay;
        let carry_dt = (p0 / p1).ln();
        let (_, _, p_k) = crr_step_from_carry_dt(carry_dt, vol, dt)?;
        step_df.push(rf);
        step_credit.push(credit);
        step_prob.push(p_k);
        if is_det {
            det_growth.push(T::one() / p1);
        }
    }

    let powers: Vec<(T, T)> = if is_det {
        Vec::new()
    } else {
        (0..=steps)
            .map(|k| (u_const.powf(k as f64), d_const.powf(k as f64)))
            .collect()
    };
    let stock = |k: usize, j: usize| -> T {
        if is_det {
            spot * det_growth[k]
        } else {
            spot * powers[k - j].0 * powers[j].1
        }
    };

    let face = T::from_f64(100.0);
    let ratio = T::from_f64(terms.conversion_ratio);
    let mut values = Vec::with_capacity(steps + 1);
    for j in 0..=steps {
        let s_kj = stock(steps, j);
        if !s_kj.all_lanes_finite() {
            return Err("non-finite terminal lattice stock".into());
        }
        let val =
            notice_conversion_step(s_kj, ratio, (face + coupons[steps], face + coupons[steps]));
        if !val.0.all_lanes_finite() || !val.1.all_lanes_finite() {
            return Err("non-finite terminal convertible payoff".into());
        }
        values.push(val);
    }

    let notice_period: f64 = 30.0 / 365.0;
    let call_t = terms.call_price.map(T::from_f64);
    let put_t = terms.put_price.map(T::from_f64);

    for k in (0..steps).rev() {
        let t_k = dt * k as f64;
        let rf = step_df[k];
        let credit = step_credit[k];
        let p = step_prob[k];
        let q = T::one() - p;
        let surface = if let Some(call) = call_t
            && stock(k, 0).val() >= trigger
        {
            let duration = notice_period.min((maturity - t_k).max(0.0));
            Some(CurveNoticeSurface::build(
                t_k,
                duration,
                steps,
                call,
                ratio,
                terms.coupon_rate,
                terms.credit_spread,
                vol,
                &coupon_times,
                ois,
            )?)
        } else {
            None
        };

        for j in 0..=k {
            let s_kj = stock(k, j);
            if !s_kj.all_lanes_finite() {
                return Err("non-finite lattice stock".into());
            }
            let cash = credit * (p * values[j].1 + q * values[j + 1].1);
            let equity =
                rf * (p * (values[j].0 - values[j].1) + q * (values[j + 1].0 - values[j + 1].1));
            let mut value = (cash + equity + coupons[k], cash + coupons[k]);
            if let Some(ref surf) = surface
                && s_kj.val() >= trigger
            {
                let ceiling = surf.at(s_kj);
                if !ceiling.0.all_lanes_finite() || !ceiling.1.all_lanes_finite() {
                    return Err("non-finite notice ceiling".into());
                }
                if ceiling.0.val() < value.0.val() {
                    value = ceiling;
                }
            }
            if let Some(put) = put_t
                && put.val() > value.0.val()
            {
                value = (put, put);
            }
            let value = notice_conversion_step(s_kj, ratio, value);
            if !value.0.all_lanes_finite() || !value.1.all_lanes_finite() {
                return Err("non-finite convertible rollback value".into());
            }
            values[j] = value;
        }
    }
    Ok(values[0].0)
}

fn price_scripted_gbm_with_curve<T: Real, const CHECKED: bool>(
    p: &BytecodeProgram,
    spot: T,
    vol: T,
    ois: &impl DiscountTermView<T>,
    n_paths: usize,
    seed: u64,
) -> Result<T, String> {
    let rng = ql_math::PhiloxRng::new(seed);
    let n = n_paths.max(1);
    let mut sum = T::zero();
    let mut path_weight = 0.5;
    let mut vars = Vec::new();
    if CHECKED {
        vars.try_reserve_exact(p.num_vars)
            .map_err(|_| "GBM variable buffer is too large".to_owned())?;
    }
    vars.resize(p.num_vars, T::zero());
    let mut stack = Vec::with_capacity(16);
    let mut pos = vec![T::zero(); p.times.len()];
    let mut neg = vec![T::zero(); p.times.len()];
    let mut step_terms = Vec::with_capacity(p.times.len());
    let half = T::from_f64(0.5);
    let mut prev = 0.0;
    for &tm in &p.times {
        let dt = tm - prev;
        let drift = if dt == 0.0 {
            T::one()
        } else {
            let p_prev = ois.discount_at(prev);
            let p_curr = ois.discount_at(tm);
            if CHECKED
                && (!p_prev.all_lanes_finite()
                    || !p_curr.all_lanes_finite()
                    || p_prev.val() <= 0.0
                    || p_curr.val() <= 0.0)
            {
                return Err("non-finite or non-positive curve discount factor".into());
            }
            (p_prev / p_curr) * (-half * vol * vol * dt).exp()
        };
        let vol_sqrt_dt = vol * dt.sqrt();
        step_terms.push((drift, vol_sqrt_dt));
        prev = tm;
    }

    let mut discounts = vec![T::one(); p.ops.len()];
    for (pc, op) in p.ops.iter().enumerate() {
        discounts[pc] = match *op {
            OpCode::Pay { discount_time } | OpCode::Autocall { discount_time, .. } => {
                let df = ois.discount_at(discount_time);
                if CHECKED && (!df.all_lanes_finite() || df.val() <= 0.0) {
                    return Err("non-finite or non-positive payment discount factor".into());
                }
                df
            }
            _ => T::one(),
        };
    }

    let mut normals = vec![[0.0; 4]; p.times.len()];
    for block_start in (0..n).step_by(4) {
        let block = (block_start / 4) as u64;
        let normal_count = (n - block_start).min(4);
        for (j, draws) in normals.iter_mut().enumerate() {
            *draws = rng.normal4(block, j as u32);
        }
        for path in block_start..block_start + normal_count {
            let lane = path - block_start;
            let mut sp = spot;
            let mut sn = spot;
            for (j, &(drift, vol_sqrt_dt)) in step_terms.iter().enumerate() {
                let z = T::from_f64(normals[j][lane]);
                let u = (vol_sqrt_dt * z).exp();
                sp *= drift * u;
                sn *= drift / u;
                pos[j] = sp;
                neg[j] = sn;
            }
            let a = eval_bytecode_path_with_discounts::<T, CHECKED>(
                p, &pos, &mut vars, &mut stack, &discounts,
            )?;
            let b = eval_bytecode_path_with_discounts::<T, CHECKED>(
                p, &neg, &mut vars, &mut stack, &discounts,
            )?;
            let pair = a + b;
            let term = if pair.all_lanes_finite() {
                pair * path_weight
            } else {
                a * path_weight + b * path_weight
            };
            let next = sum + term;
            if !next.all_lanes_finite() && sum.all_lanes_finite() && term.all_lanes_finite() {
                sum = sum * 0.5 + term * 0.5;
                path_weight *= 0.5;
            } else {
                sum = next;
            }
        }
    }
    let scale = (path_weight / 0.5) * (n as f64);
    let price = sum / scale;
    if CHECKED && !price.all_lanes_finite() {
        return Err("non-finite scripted note price".into());
    }
    Ok(price)
}

fn eval_bytecode_path_with_discounts<T: Real, const CHECKED: bool>(
    p: &BytecodeProgram,
    spots: &[T],
    vars: &mut [T],
    stack: &mut Vec<T>,
    discounts: &[T],
) -> Result<T, String> {
    vars.fill(T::zero());
    stack.clear();
    let mut pv = T::zero();
    let mut alive = T::one();
    let mut cur = T::zero();
    let pop_bin = |s: &mut Vec<T>, f: fn(T, T) -> T| {
        let b = s.pop().expect("validated bytecode stack");
        let a = s.pop().expect("validated bytecode stack");
        s.push(f(a, b));
    };
    for (pc, op) in p.ops.iter().enumerate() {
        match *op {
            OpCode::BeginStep { step_idx } => cur = spots[step_idx],
            OpCode::LoadConst(x) => stack.push(T::from_f64(x)),
            OpCode::LoadSpot => stack.push(cur),
            OpCode::LoadVar(i) => stack.push(vars[i]),
            OpCode::StoreVar(i) => vars[i] = stack.pop().expect("validated bytecode stack"),
            OpCode::Add => pop_bin(stack, |a, b| a + b),
            OpCode::Sub => pop_bin(stack, |a, b| a - b),
            OpCode::Mul => pop_bin(stack, |a, b| a * b),
            OpCode::Div => pop_bin(stack, |a, b| a / b),
            OpCode::Max => pop_bin(stack, |a, b| a.max_val(b)),
            OpCode::Min => pop_bin(stack, |a, b| a.min_val(b)),
            OpCode::SmoothStep(w) => {
                let th = stack.pop().expect("validated bytecode stack");
                let x = stack.pop().expect("validated bytecode stack");
                stack.push(x.smooth_heaviside(th, w));
            }
            OpCode::Pay { .. } => {
                let a = stack.pop().expect("validated bytecode stack");
                pv += alive * a * discounts[pc];
            }
            OpCode::Autocall {
                barrier,
                half_width,
                ..
            } => {
                let red = stack.pop().expect("validated bytecode stack");
                let x = stack.pop().expect("validated bytecode stack");
                let w = x.smooth_heaviside(T::from_f64(barrier), half_width);
                pv += alive * w * red * discounts[pc];
                alive *= T::one() - w;
            }
        }
        if CHECKED
            && (!pv.all_lanes_finite()
                || !alive.all_lanes_finite()
                || stack.last().is_some_and(|x| !x.all_lanes_finite()))
        {
            return Err(format!("non-finite arithmetic at pc {pc}"));
        }
    }
    Ok(pv)
}
