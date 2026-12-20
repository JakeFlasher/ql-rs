use ql_ad::{Dual, Real, TapeVar};
use ql_curves::{
    DiscountCurve, DiscountCurveId, ForwardIndexId, MarketContext, YieldTermStructure,
};
use ql_instruments::{SwapType, VanillaSwapSpec};
use ql_models::{HestonParams, heston_cos_price};
use ql_rates::{BermudanSwaption, HullWhiteBermudanTreeEngine, SwaptionSettlement};
use ql_scripting::BytecodeProgram;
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

    /// Materialize the snapshot in the shared market-context representation
    /// used by portfolio and pricing services.
    pub fn to_market_context(&self) -> MarketContext<f64> {
        let (ois_curve, fwd_curve) = if let Ok(system) = try_build_curve_system(self) {
            (system.curves[0].clone(), system.curves[1].clone())
        } else {
            let times = TENORS.to_vec();
            let fallback_ois = self
                .ois_quotes
                .iter()
                .zip(times.iter())
                .map(|(&r, &t)| (-r * t).exp())
                .collect();
            let fallback_fwd = self
                .fwd_quotes
                .iter()
                .zip(times.iter())
                .map(|(&r, &t)| (-r * t).exp())
                .collect();
            (
                DiscountCurve::new(self.ref_date, times.clone(), fallback_ois),
                DiscountCurve::new(self.ref_date, times, fallback_fwd),
            )
        };
        MarketContext::new()
            .with_reference_date(self.ref_date)
            .with_discount_curve(DiscountCurveId::USD_SOFR, ois_curve)
            .with_forward_curve(ForwardIndexId::USD_SOFR, fwd_curve)
            .with_spot("EQ", self.eq_spot)
            .with_vol("EQ", self.eq_vol)
    }

    /// Materialize the snapshot without the dashboard fallback path.
    ///
    /// Services that use the context for valuation should prefer this method:
    /// malformed quotes or a failed curve calibration are returned instead of
    /// being silently replaced by exponential discount curves. The existing
    /// [`Self::to_market_context`] method remains the best-effort UI adapter.
    pub fn try_to_market_context(&self) -> Result<MarketContext<f64>, String> {
        self.try_to_market_context_typed()
            .map_err(|error| error.to_string())
    }

    /// Strict typed variant of [`Self::try_to_market_context`].
    pub fn try_to_market_context_typed(&self) -> Result<MarketContext<f64>, PortfolioError> {
        let system = try_build_curve_system_typed(self)?;
        Ok(MarketContext::new()
            .with_reference_date(self.ref_date)
            .with_discount_curve(DiscountCurveId::USD_SOFR, system.curves[0].clone())
            .with_forward_curve(ForwardIndexId::USD_SOFR, system.curves[1].clone())
            .with_spot("EQ", self.eq_spot)
            .with_vol("EQ", self.eq_vol))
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

#[inline]
fn trade_id(trade: &PortfolioTrade) -> usize {
    match trade {
        PortfolioTrade::IrsSwap { id, .. }
        | PortfolioTrade::HestonEuropeanOption { id, .. }
        | PortfolioTrade::ScriptedNote { id, .. }
        | PortfolioTrade::BermudanSwaption { id, .. }
        | PortfolioTrade::ConvertibleBond { id, .. } => *id,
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
pub fn build_curve_system(s: &MarketSnapshot) -> Arc<ql_curves::CalibratedCurveSystem> {
    try_build_curve_system(s).expect("curve calibration")
}

/// Fallible form of [`build_curve_system`].  Portfolio services should use
/// this form so malformed quotes are reported to the caller instead of being
/// converted into a panic (or, worse, an unconverged valuation).
pub fn try_build_curve_system(
    s: &MarketSnapshot,
) -> Result<Arc<ql_curves::CalibratedCurveSystem>, String> {
    try_build_curve_system_typed(s).map_err(|error| error.to_string())
}

/// Strict typed form of [`try_build_curve_system`].
///
/// The `String`-returning function remains as a compatibility adapter for
/// callers that already expose textual diagnostics.
pub fn try_build_curve_system_typed(
    s: &MarketSnapshot,
) -> Result<Arc<ql_curves::CalibratedCurveSystem>, PortfolioError> {
    let reference_date = s.ref_date;
    let mut ois = Vec::with_capacity(3);
    let mut fwd = Vec::with_capacity(3);
    for (years, quote) in TENORS.into_iter().zip(s.ois_quotes) {
        let end = reference_date.add_months(12 * years as i32, false);
        ois.push(ql_curves::OisSwapInstrument {
            start: reference_date,
            end,
            fixed_rate: quote,
            frequency: Frequency::Annual,
            day_counter: DayCounter::Act365Fixed,
        });
    }
    for (years, quote) in TENORS.into_iter().zip(s.fwd_quotes) {
        let end = reference_date.add_months(12 * years as i32, false);
        fwd.push(ql_curves::IrsSwapInstrument {
            start: reference_date,
            end,
            fixed_rate: quote,
            frequency: Frequency::Annual,
            day_counter: DayCounter::Act365Fixed,
        });
    }
    let ois_refs: Vec<&dyn ql_curves::SingleCurveHelper> = ois
        .iter()
        .map(|helper| helper as &dyn ql_curves::SingleCurveHelper)
        .collect();
    ql_curves::CalibratedCurveSystem::from_multicurve_helpers(reference_date, &ois_refs, &fwd)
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

fn heston_price<T: Real>(
    params: HestonParams<f64>,
    spot: T,
    strike: f64,
    expiry: f64,
    rate: T,
    is_call: bool,
) -> T {
    let params = HestonParams {
        v0: T::from_f64(params.v0),
        kappa: T::from_f64(params.kappa),
        theta: T::from_f64(params.theta),
        sigma_v: T::from_f64(params.sigma_v),
        rho: T::from_f64(params.rho),
    };
    heston_cos_price(
        spot,
        T::from_f64(strike),
        T::from_f64(expiry),
        rate,
        T::zero(),
        &params,
        128,
        10.0,
        is_call,
    )
}

#[derive(Default)]
pub struct PortfolioDag {
    cached_curves: Option<(CurveCacheFingerprint, Arc<ql_curves::CalibratedCurveSystem>)>,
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
        // Keep the original infallible API for callers that have already
        // validated their market snapshot.  New services should call
        // `try_evaluate_portfolio`, which returns a typed error instead.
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
        let mut ids = BTreeSet::new();
        for trade in trades {
            let id = trade_id(trade);
            if !ids.insert(id) {
                return Err(PortfolioError::DuplicateTradeId(id));
            }
        }
        // Reset per-call counters before evaluating this portfolio. Lifetime
        // totals remain monotone and update only when work is performed.
        self.trade_recomputes = 0;
        self.curve_recomputes = 0;
        let curve_fingerprint = s.curve_fingerprint();
        let curve_cache_valid = self
            .cached_curves
            .as_ref()
            .is_some_and(|(fingerprint, _)| *fingerprint == curve_fingerprint);
        if !curve_cache_valid {
            let curves = try_build_curve_system_typed(s)?;
            self.cached_curves = Some((curve_fingerprint, curves));
            self.curve_recomputes += 1;
            self.total_curve_recomputes += 1;
        }
        let curves = &self
            .cached_curves
            .as_ref()
            .ok_or(PortfolioError::CacheUnavailable)?
            .1;
        // Cached contractual terms are finite, so derived equality also handles signed zero.
        let dirty: Vec<_> = trades
            .iter()
            .filter(|t| {
                self.cache.get(&trade_id(t)).is_none_or(|entry| {
                    entry.trade != **t || !same_market_for_trade(&entry.market, s, t)
                })
            })
            .collect();
        // Collect before propagating errors to preserve caller order across workers.
        let mut updates = BTreeMap::new();
        if !dirty.is_empty() {
            let values: Vec<_> = dirty
                .par_iter()
                .map(|t| Self::value_trade(t, s, curves))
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
            let id = trade_id(trade);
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
        self.trade_recomputes = updates.len();
        self.cache.retain(|id, _| ids.contains(id));
        self.cache.extend(updates);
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
        self.clear_all_caches();
        self.try_evaluate_portfolio_typed(trades, s)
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
        curves: &ql_curves::CalibratedCurveSystem,
    ) -> Result<TradeValuation, PortfolioError> {
        let invalid =
            |reason: &str| PortfolioError::Numerical(format!("trade {}: {reason}", trade_id(t)));
        let ois = |params: &[TapeVar]| {
            DiscountCurve::new(
                s.ref_date,
                curves.curves[0].times.clone(),
                params[..curves.ois_pillars].to_vec(),
            )
        };
        let fwd = |params: &[TapeVar]| {
            DiscountCurve::new(
                s.ref_date,
                curves.curves[1].times.clone(),
                params[curves.ois_pillars..].to_vec(),
            )
        };
        Ok(match t {
            PortfolioTrade::IrsSwap {
                id,
                notional,
                fixed_rate,
                maturity_years,
            } => {
                if !notional.is_finite() || !fixed_rate.is_finite() {
                    return Err(invalid("non-finite IRS terms"));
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
                let (npv, dv) =
                    curves.value_and_par_dv01(|params| resolved.npv(&ois(params), &fwd(params)));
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
                    || exercise_years.iter().any(|year| year > maturity_years)
                    || !(*hw_a * *maturity_years as f64).is_finite()
                    || !hw_sigma.is_finite()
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
                    HullWhiteBermudanTreeEngine { steps: 60 }.price(
                        &ql_models::HullWhite1F {
                            a: TapeVar::from_f64(*hw_a),
                            sigma: TapeVar::from_f64(*hw_sigma),
                        },
                        &ois(params),
                        &fwd(params),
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
                id,
                strike,
                expiry,
                is_call,
                notional,
            } => {
                if !strike.is_finite() || !expiry.is_finite() || !notional.is_finite() {
                    return Err(invalid("non-finite Heston option terms"));
                }
                let expiry_safe = (*expiry).max(1e-6);
                let (npv, par_dv01) = curves.value_and_par_dv01(|params| {
                    let r = -ois(params).discount_factor(*expiry).ln() / expiry_safe;
                    heston_price(
                        s.heston_params,
                        TapeVar::from_f64(s.eq_spot),
                        *strike,
                        *expiry,
                        r,
                        *is_call,
                    ) * *notional
                });
                let r = -curves.curves[0].discount_factor(*expiry).ln() / expiry_safe;
                let price = heston_price(
                    s.heston_params,
                    Dual::<1>::variable(s.eq_spot, 0),
                    *strike,
                    *expiry,
                    Dual::from_value(r),
                    *is_call,
                );
                TradeValuation {
                    id: *id,
                    npv,
                    par_dv01,
                    eq_delta: *notional * price.d[0],
                }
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
                use ql_fixed_income::{
                    ConvertibleBondSpec, NoticePeriodConvertibleSpec,
                    price_convertible_bond_with_notice,
                };

                let invalid = |message: &str| {
                    PortfolioError::InvalidConvertibleInput(format!("trade {id}: {message}"))
                };
                if !notional.is_finite()
                    || !s.eq_spot.is_finite()
                    || s.eq_spot <= 0.0
                    || !conversion_ratio.is_finite()
                    || *conversion_ratio <= 0.0
                    || !(130.0 / conversion_ratio).is_finite()
                    || [*coupon_rate, *credit_spread, s.eq_vol]
                        .into_iter()
                        .chain(call_price.iter().copied())
                        .chain(put_price.iter().copied())
                        .any(|x| !x.is_finite() || x < 0.0)
                    || !(1..=4096).contains(steps)
                {
                    return Err(invalid("non-finite or out-of-domain terms/market"));
                }
                let maturity = TENORS[(*maturity_tenor_idx).min(TENORS.len() - 1)];
                let (zero_rate, zero_rate_dv01) = curves.value_and_par_dv01(|params| {
                    -ois(params).discount_factor(maturity).ln() / maturity
                });
                let dt = maturity / *steps as f64;
                let growth = (zero_rate * dt).exp();
                let up = (s.eq_vol * dt.sqrt()).exp();
                let probability = (growth - 1.0 / up) / (up - 1.0 / up);
                let notice_dt = (30.0_f64 / 365.0).min(dt) / *steps as f64;
                let notice_up = (s.eq_vol * notice_dt.sqrt()).exp();
                let notice_probability = ((zero_rate * notice_dt).exp() - 1.0 / notice_up)
                    / (notice_up - 1.0 / notice_up);
                let cash_bound = (100.0 * (1.0 + coupon_rate * maturity)
                    + call_price.unwrap_or(0.0)
                    + put_price.unwrap_or(0.0))
                    * (zero_rate.abs() * maturity).exp();
                if !zero_rate.is_finite()
                    || !growth.is_finite()
                    || (s.eq_vol > 0.0
                        && (!(0.0..=1.0).contains(&probability)
                            || (call_price.is_some()
                                && !(0.0..=1.0).contains(&notice_probability))))
                    || !(s.eq_spot
                        * conversion_ratio
                        * (s.eq_vol
                            * ((maturity * *steps as f64).sqrt()
                                + (30.0 / 365.0 * *steps as f64).sqrt())
                            + zero_rate.abs() * maturity)
                            .exp())
                    .is_finite()
                    || !cash_bound.is_finite()
                    || !((zero_rate.abs() + credit_spread) * maturity).is_finite()
                {
                    return Err(invalid(
                        "non-finite lattice or CRR arbitrage; refine the grid",
                    ));
                }
                let spec = NoticePeriodConvertibleSpec {
                    bond: ConvertibleBondSpec {
                        spot: Dual::<2>::variable(s.eq_spot, 0),
                        conversion_ratio: Dual::from_value(*conversion_ratio),
                        face_value: Dual::from_value(100.0),
                        coupon_rate: Dual::from_value(*coupon_rate),
                        coupon_times: (1..=maturity as usize)
                            .map(|year| Dual::from_value(year as f64))
                            .collect(),
                        maturity: Dual::from_value(maturity),
                        rate: Dual::variable(zero_rate, 1),
                        div_yield: Dual::zero(),
                        credit_spread: Dual::from_value(*credit_spread),
                        vol: Dual::from_value(s.eq_vol),
                        call_price: call_price.map(Dual::from_value),
                        put_price: put_price.map(Dual::from_value),
                    },
                    notice_period: Dual::from_value(30.0 / 365.0),
                    soft_call_trigger_spot: Dual::from_value(130.0 / conversion_ratio),
                    dividend_time: None,
                    dividend_amount: Dual::zero(),
                };
                let price = price_convertible_bond_with_notice(&spec, *steps, *steps).0
                    * (*notional / 100.0);
                let par_dv01: Vec<_> = zero_rate_dv01.iter().map(|dz| dz * price.d[1]).collect();
                if !price.val.is_finite() || price.d.iter().chain(&par_dv01).any(|x| !x.is_finite())
                {
                    return Err(invalid("valuation or scaled risk overflow"));
                }
                TradeValuation {
                    id: *id,
                    npv: price.val,
                    // Curve risk is derivative per unit quote, not per basis point.
                    par_dv01,
                    eq_delta: price.d[0],
                }
            }
            PortfolioTrade::ScriptedNote {
                id,
                program,
                expiry,
            } => {
                if !expiry.is_finite() {
                    return Err(invalid("non-finite scripted note expiry"));
                }
                program.validate().map_err(|err| invalid(&err))?;
                if std::alloc::Layout::array::<TapeVar>(program.num_vars).is_err()
                    || std::alloc::Layout::array::<Dual<1>>(program.num_vars).is_err()
                {
                    return Err(invalid("script variable buffer out of range"));
                }
                let engine = ql_scripting::ScriptMcEngine {
                    n_paths: 1024,
                    seed: 42,
                };
                let expiry_safe = (*expiry).max(1e-6);
                let (npv, par_dv01) = curves.value_and_par_dv01(|params| {
                    let r = -ois(params).discount_factor(*expiry).ln() / expiry_safe;
                    engine.price_gbm(
                        program,
                        TapeVar::from_f64(s.eq_spot),
                        TapeVar::from_f64(s.eq_vol),
                        r,
                        TapeVar::zero(),
                    )
                });
                let r = -curves.curves[0].discount_factor(*expiry).ln() / expiry_safe;
                let price = engine.price_gbm(
                    program,
                    Dual::<1>::variable(s.eq_spot, 0),
                    Dual::from_value(s.eq_vol),
                    Dual::from_value(r),
                    Dual::zero(),
                );
                TradeValuation {
                    id: *id,
                    npv,
                    par_dv01,
                    eq_delta: price.d[0],
                }
            }
        })
    }
}
