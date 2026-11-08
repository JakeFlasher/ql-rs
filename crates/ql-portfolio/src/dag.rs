use ql_ad::Real;
use ql_curves::{
    DiscountCurve, DiscountCurveId, ForwardIndexId, MarketContext, YieldTermStructure,
};
use ql_instruments::{ResolvedVanillaSwap, SwapType, VanillaSwapSpec};
use ql_models::{HestonParams, heston_cos_price};
use ql_rates::{BermudanSwaption, HullWhiteBermudanTreeEngine, SwaptionSettlement};
use ql_scripting::{BytecodeProgram, OpCode};
use ql_time::{Date, DayCounter, Frequency};
use rayon::prelude::*;
use std::sync::Arc;

/// Structured failures returned by the strict portfolio evaluation API.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum PortfolioError {
    #[error("portfolio trade ids must be unique (duplicate id {0})")]
    DuplicateTradeId(usize),
    #[error("{0}")]
    CurveCalibration(String),
    #[error("curve cache unavailable after calibration")]
    CacheUnavailable,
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

fn same_opcode(a: &OpCode, b: &OpCode) -> bool {
    match (a, b) {
        (OpCode::BeginStep { step_idx: x }, OpCode::BeginStep { step_idx: y })
        | (OpCode::LoadVar(x), OpCode::LoadVar(y))
        | (OpCode::StoreVar(x), OpCode::StoreVar(y)) => x == y,
        (OpCode::LoadConst(x), OpCode::LoadConst(y))
        | (OpCode::SmoothStep(x), OpCode::SmoothStep(y)) => same_f64(*x, *y),
        (OpCode::Pay { discount_time: x }, OpCode::Pay { discount_time: y }) => same_f64(*x, *y),
        (
            OpCode::Autocall {
                barrier: ab,
                half_width: ah,
                discount_time: ad,
            },
            OpCode::Autocall {
                barrier: bb,
                half_width: bh,
                discount_time: bd,
            },
        ) => same_f64(*ab, *bb) && same_f64(*ah, *bh) && same_f64(*ad, *bd),
        (OpCode::LoadSpot, OpCode::LoadSpot)
        | (OpCode::Add, OpCode::Add)
        | (OpCode::Sub, OpCode::Sub)
        | (OpCode::Mul, OpCode::Mul)
        | (OpCode::Div, OpCode::Div)
        | (OpCode::Max, OpCode::Max)
        | (OpCode::Min, OpCode::Min) => true,
        _ => false,
    }
}

fn same_program(a: &BytecodeProgram, b: &BytecodeProgram) -> bool {
    a.num_vars == b.num_vars
        && a.times.len() == b.times.len()
        && a.times.iter().zip(&b.times).all(|(x, y)| same_f64(*x, *y))
        && a.ops.len() == b.ops.len()
        && a.ops.iter().zip(&b.ops).all(|(x, y)| same_opcode(x, y))
}

fn same_curve_snapshot(a: &MarketSnapshot, b: &MarketSnapshot) -> bool {
    a.ref_date.0 == b.ref_date.0
        && a.ois_quotes
            .iter()
            .zip(b.ois_quotes)
            .all(|(x, y)| same_f64(*x, y))
        && a.fwd_quotes
            .iter()
            .zip(b.fwd_quotes)
            .all(|(x, y)| same_f64(*x, y))
}

/// Compare market snapshots without allocating fingerprints or hashing.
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
        && same_f64(a.heston_params.v0, b.heston_params.v0)
        && same_f64(a.heston_params.kappa, b.heston_params.kappa)
        && same_f64(a.heston_params.theta, b.heston_params.theta)
        && same_f64(a.heston_params.sigma_v, b.heston_params.sigma_v)
        && same_f64(a.heston_params.rho, b.heston_params.rho)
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
        PortfolioTrade::HestonEuropeanOption { .. } => {
            same_curve_snapshot(a, b)
                && same_f64(a.eq_spot, b.eq_spot)
                && same_f64(a.heston_params.v0, b.heston_params.v0)
                && same_f64(a.heston_params.kappa, b.heston_params.kappa)
                && same_f64(a.heston_params.theta, b.heston_params.theta)
                && same_f64(a.heston_params.sigma_v, b.heston_params.sigma_v)
                && same_f64(a.heston_params.rho, b.heston_params.rho)
        }
    }
}

fn same_trade(a: &PortfolioTrade, b: &PortfolioTrade) -> bool {
    match (a, b) {
        (
            PortfolioTrade::IrsSwap {
                id: ai,
                notional: an,
                fixed_rate: ar,
                maturity_years: am,
            },
            PortfolioTrade::IrsSwap {
                id: bi,
                notional: bn,
                fixed_rate: br,
                maturity_years: bm,
            },
        ) => ai == bi && same_f64(*an, *bn) && same_f64(*ar, *br) && am == bm,
        (
            PortfolioTrade::HestonEuropeanOption {
                id: ai,
                strike: ak,
                expiry: ae,
                is_call: ac,
                notional: an,
            },
            PortfolioTrade::HestonEuropeanOption {
                id: bi,
                strike: bk,
                expiry: be,
                is_call: bc,
                notional: bn,
            },
        ) => ai == bi && same_f64(*ak, *bk) && same_f64(*ae, *be) && ac == bc && same_f64(*an, *bn),
        (
            PortfolioTrade::ScriptedNote {
                id: ai,
                program: ap,
                expiry: ae,
            },
            PortfolioTrade::ScriptedNote {
                id: bi,
                program: bp,
                expiry: be,
            },
        ) => ai == bi && same_program(ap, bp) && same_f64(*ae, *be),
        (
            PortfolioTrade::BermudanSwaption {
                id: ai,
                notional: an,
                fixed_rate: ar,
                exercise_years: ax,
                maturity_years: am,
                is_payer: ap,
                hw_a: aa,
                hw_sigma: as_,
            },
            PortfolioTrade::BermudanSwaption {
                id: bi,
                notional: bn,
                fixed_rate: br,
                exercise_years: bx,
                maturity_years: bm,
                is_payer: bp,
                hw_a: ba,
                hw_sigma: bs_,
            },
        ) => {
            ai == bi
                && same_f64(*an, *bn)
                && same_f64(*ar, *br)
                && ax == bx
                && am == bm
                && ap == bp
                && same_f64(*aa, *ba)
                && same_f64(*as_, *bs_)
        }
        _ => false,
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
            let times = vec![1.0, 2.0, 5.0];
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
#[derive(Clone, Debug)]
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
}

#[inline]
fn trade_id(trade: &PortfolioTrade) -> usize {
    match trade {
        PortfolioTrade::IrsSwap { id, .. }
        | PortfolioTrade::HestonEuropeanOption { id, .. }
        | PortfolioTrade::ScriptedNote { id, .. }
        | PortfolioTrade::BermudanSwaption { id, .. } => *id,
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
    for (years, quote) in [1_i32, 2, 5].into_iter().zip(s.ois_quotes) {
        let end = reference_date.add_months(12 * years, false);
        ois.push(ql_curves::OisSwapInstrument {
            start: reference_date,
            end,
            fixed_rate: quote,
            frequency: Frequency::Annual,
            day_counter: DayCounter::Act365Fixed,
        });
    }
    for (years, quote) in [1_i32, 2, 5].into_iter().zip(s.fwd_quotes) {
        let end = reference_date.add_months(12 * years, false);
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

#[derive(Default)]
pub struct PortfolioDag {
    cached_curves: Option<(CurveCacheFingerprint, Arc<ql_curves::CalibratedCurveSystem>)>,
    curve_recomputes: usize,
    cache: Vec<CachedTradeValuation>,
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
            && self.cache.len() == other.cache.len()
            && self.cache.iter().zip(&other.cache).all(|(left, right)| {
                same_trade(&left.trade, &right.trade)
                    && same_market_snapshot(&left.market, &right.market)
                    && left.valuation == right.valuation
            })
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
        for (index, trade) in trades.iter().enumerate() {
            let id = trade_id(trade);
            if trades[..index].iter().any(|prior| trade_id(prior) == id) {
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
            let curves = try_build_curve_system(s).map_err(PortfolioError::CurveCalibration)?;
            self.cached_curves = Some((curve_fingerprint, curves));
            self.curve_recomputes += 1;
            self.total_curve_recomputes += 1;
        }
        let curves = self
            .cached_curves
            .as_ref()
            .ok_or(PortfolioError::CacheUnavailable)?
            .1
            .clone();
        let dirty: Vec<_> = trades
            .iter()
            .filter(|t| {
                let id = trade_id(t);
                self.cache
                    .binary_search_by_key(&id, |entry| entry.valuation.id)
                    .map_or(true, |index| {
                        let entry = &self.cache[index];
                        !same_trade(&entry.trade, t) || !same_market_for_trade(&entry.market, s, t)
                    })
            })
            .collect();
        self.trade_recomputes = dirty.len();
        self.total_trade_recomputes += dirty.len();
        // Evict removed/matured trades before inserting newly valued entries.
        // This is essential for long-lived services where portfolios are
        // replaced incrementally and IDs are not reused.
        self.cache.retain(|entry| {
            trades
                .iter()
                .any(|trade| trade_id(trade) == entry.valuation.id)
        });
        let vals: Vec<_> = dirty
            .par_iter()
            .map(|t| ((*t).clone(), self.value_trade(t, s, &curves)))
            .collect();
        let market_cache = (!vals.is_empty()).then(|| Arc::new(s.clone()));
        for (trade, valuation) in vals {
            let Some(market) = market_cache.as_ref() else {
                continue;
            };
            let entry = CachedTradeValuation {
                trade,
                market: Arc::clone(market),
                valuation,
            };
            if let Some(existing) = self
                .cache
                .iter_mut()
                .find(|cached| cached.valuation.id == entry.valuation.id)
            {
                *existing = entry;
            } else {
                self.cache.push(entry);
            }
        }
        self.cache.sort_unstable_by_key(|entry| entry.valuation.id);
        let mut out = PortfolioRiskSummary {
            // Report the current call and the lifetime counters separately.
            curve_recomputes: self.curve_recomputes,
            trade_recomputes: self.trade_recomputes,
            last_curve_recomputes: self.curve_recomputes,
            last_trade_recomputes: self.trade_recomputes,
            total_curve_recomputes: self.total_curve_recomputes,
            total_trade_recomputes: self.total_trade_recomputes,
            ..Default::default()
        };
        for t in trades {
            let id = trade_id(t);
            if let Ok(index) = self
                .cache
                .binary_search_by_key(&id, |entry| entry.valuation.id)
            {
                let entry = &self.cache[index];
                out.total_npv += entry.valuation.npv;
                out.total_eq_delta += entry.valuation.eq_delta;
                if out.total_par_dv01.len() < entry.valuation.par_dv01.len() {
                    out.total_par_dv01
                        .resize(entry.valuation.par_dv01.len(), 0.);
                }
                for (i, x) in entry.valuation.par_dv01.iter().enumerate() {
                    out.total_par_dv01[i] += x;
                }
            }
        }
        Ok(out)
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
    ///
    /// This is the explicit verification escape hatch for audit-critical
    /// callers that do not want cache keys to influence a valuation result.
    /// Normal scenario processing should keep using the incremental cache.
    pub fn clear_all_caches(&mut self) {
        self.cached_curves = None;
        self.cache.clear();
    }

    /// Evaluate without consulting previously cached curves or trades.
    ///
    /// The numerical engines are unchanged; this method only makes the
    /// verification policy explicit for callers that prefer recomputation to
    /// fingerprint-based invalidation.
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
    fn value_trade(
        &self,
        t: &PortfolioTrade,
        s: &MarketSnapshot,
        curves: &ql_curves::CalibratedCurveSystem,
    ) -> TradeValuation {
        match t {
            PortfolioTrade::IrsSwap {
                id,
                notional,
                fixed_rate,
                maturity_years,
            } => {
                let n = *maturity_years;
                let spec = VanillaSwapSpec {
                    effective_date: s.ref_date,
                    termination_date: s.ref_date.add_months((n as i32).saturating_mul(12), false),
                    notional: *notional,
                    fixed_rate_or_coupon: *fixed_rate,
                    fixed_tenor: ql_time::Period::Years(1),
                    float_tenor: ql_time::Period::Years(1),
                    calendar: Arc::new(ql_time::BitsetCalendar::weekend_only()),
                    bdc: ql_time::BusinessDayConvention::Unadjusted,
                    fixed_dc: DayCounter::Act365Fixed,
                    float_dc: DayCounter::Act365Fixed,
                    swap_type: SwapType::Payer,
                };
                let resolved: ResolvedVanillaSwap = spec.resolve(s.ref_date);
                let (npv, dv) = curves.value_and_par_dv01(|params| {
                    let ois_n = curves.ois_pillars;
                    let ois = ql_curves::DiscountCurve::new(
                        s.ref_date,
                        curves.curves[0].times.clone(),
                        params[..ois_n].to_vec(),
                    );
                    let fwd = ql_curves::DiscountCurve::new(
                        s.ref_date,
                        curves.curves[1].times.clone(),
                        params[ois_n..].to_vec(),
                    );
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
                let ois_n = curves.ois_pillars;
                let swap = BermudanSwaption {
                    notional: *notional,
                    strike: *fixed_rate,
                    exercise_times: exercise_years.iter().map(|x| *x as f64).collect(),
                    swap_times: (0..=*maturity_years).map(|x| x as f64).collect(),
                    is_payer: *is_payer,
                    settlement: SwaptionSettlement::Physical,
                };
                let (npv, dv) = curves.value_and_par_dv01(|params| {
                    let ois = ql_curves::DiscountCurve::new(
                        s.ref_date,
                        curves.curves[0].times.clone(),
                        params[..ois_n].to_vec(),
                    );
                    let fwd = ql_curves::DiscountCurve::new(
                        s.ref_date,
                        curves.curves[1].times.clone(),
                        params[ois_n..].to_vec(),
                    );
                    HullWhiteBermudanTreeEngine { steps: 60 }.price(
                        &ql_models::HullWhite1F {
                            a: ql_ad::TapeVar::from_f64(*hw_a),
                            sigma: ql_ad::TapeVar::from_f64(*hw_sigma),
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
                id,
                strike,
                expiry,
                is_call,
                notional,
            } => {
                let expiry_safe = (*expiry).max(1e-6);
                let (npv, par_dv01) = curves.value_and_par_dv01(|params| {
                    let ois = ql_curves::DiscountCurve::new(
                        s.ref_date,
                        curves.curves[0].times.clone(),
                        params[..curves.ois_pillars].to_vec(),
                    );
                    let r = -ois.discount_factor(*expiry).ln() / expiry_safe;
                    let hp = HestonParams {
                        v0: ql_ad::TapeVar::from_f64(s.heston_params.v0),
                        kappa: ql_ad::TapeVar::from_f64(s.heston_params.kappa),
                        theta: ql_ad::TapeVar::from_f64(s.heston_params.theta),
                        sigma_v: ql_ad::TapeVar::from_f64(s.heston_params.sigma_v),
                        rho: ql_ad::TapeVar::from_f64(s.heston_params.rho),
                    };
                    heston_cos_price(
                        ql_ad::TapeVar::from_f64(s.eq_spot),
                        ql_ad::TapeVar::from_f64(*strike),
                        ql_ad::TapeVar::from_f64(*expiry),
                        r,
                        ql_ad::TapeVar::zero(),
                        &hp,
                        128,
                        10.0,
                        *is_call,
                    ) * *notional
                });
                let spot = ql_ad::Dual::<1>::variable(s.eq_spot, 0);
                let params = HestonParams {
                    v0: ql_ad::Dual::from_value(s.heston_params.v0),
                    kappa: ql_ad::Dual::from_value(s.heston_params.kappa),
                    theta: ql_ad::Dual::from_value(s.heston_params.theta),
                    sigma_v: ql_ad::Dual::from_value(s.heston_params.sigma_v),
                    rho: ql_ad::Dual::from_value(s.heston_params.rho),
                };
                let r = -curves.curves[0].discount_factor(*expiry).ln() / expiry_safe;
                let price = heston_cos_price(
                    spot,
                    ql_ad::Dual::from_value(*strike),
                    ql_ad::Dual::from_value(*expiry),
                    ql_ad::Dual::from_value(r),
                    ql_ad::Dual::zero(),
                    &params,
                    128,
                    10.0,
                    *is_call,
                );
                TradeValuation {
                    id: *id,
                    npv,
                    par_dv01,
                    eq_delta: *notional * price.d[0],
                }
            }
            PortfolioTrade::ScriptedNote {
                id,
                program,
                expiry,
            } => {
                let expiry_safe = (*expiry).max(1e-6);
                let (npv, par_dv01) = curves.value_and_par_dv01(|params| {
                    let ois = ql_curves::DiscountCurve::new(
                        s.ref_date,
                        curves.curves[0].times.clone(),
                        params[..curves.ois_pillars].to_vec(),
                    );
                    let r = -ois.discount_factor(*expiry).ln() / expiry_safe;
                    ql_scripting::ScriptMcEngine {
                        n_paths: 1024,
                        seed: 42,
                    }
                    .price_gbm(
                        program,
                        ql_ad::TapeVar::from_f64(s.eq_spot),
                        ql_ad::TapeVar::from_f64(s.eq_vol),
                        r,
                        ql_ad::TapeVar::zero(),
                    )
                });
                let r = -curves.curves[0].discount_factor(*expiry).ln() / expiry_safe;
                let spot = ql_ad::Dual::<1>::variable(s.eq_spot, 0);
                let price = ql_scripting::ScriptMcEngine {
                    n_paths: 1024,
                    seed: 42,
                }
                .price_gbm(
                    program,
                    spot,
                    ql_ad::Dual::from_value(s.eq_vol),
                    ql_ad::Dual::from_value(r),
                    ql_ad::Dual::zero(),
                );
                TradeValuation {
                    id: *id,
                    npv,
                    par_dv01,
                    eq_delta: price.d[0],
                }
            }
        }
    }
}
