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
        (
            PortfolioTrade::ConvertibleBond {
                id: ai,
                notional: an,
                maturity_tenor_idx: am,
                conversion_ratio: ar,
                coupon_rate: ac,
                credit_spread: as_,
                call_price: aca,
                put_price: ap,
                steps: ast,
            },
            PortfolioTrade::ConvertibleBond {
                id: bi,
                notional: bn,
                maturity_tenor_idx: bm,
                conversion_ratio: br,
                coupon_rate: bc,
                credit_spread: bs,
                call_price: bca,
                put_price: bp,
                steps: bst,
            },
        ) => {
            ai == bi
                && same_f64(*an, *bn)
                && am == bm
                && same_f64(*ar, *br)
                && same_f64(*ac, *bc)
                && same_f64(*as_, *bs)
                && aca == bca
                && ap == bp
                && ast == bst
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
        let vals: Vec<_> = dirty
            .par_iter()
            .map(|t| {
                self.value_trade(t, s, &curves)
                    .map(|value| ((*t).clone(), value))
            })
            .collect::<Vec<_>>()
            .into_iter()
            .collect::<Result<_, _>>()?;
        // Stage the complete ordered result before mutating the cache.  This
        // keeps a previously valid cache intact when an aggregate (rather
        // than an individual trade) overflows.
        let mut staged: Vec<(&PortfolioTrade, TradeValuation)> = Vec::with_capacity(trades.len());
        for trade in trades {
            let id = trade_id(trade);
            if let Some((_, valuation)) = vals.iter().find(|(_, value)| value.id == id) {
                staged.push((trade, valuation.clone()));
            } else if let Ok(index) = self
                .cache
                .binary_search_by_key(&id, |entry| entry.valuation.id)
            {
                staged.push((trade, self.cache[index].valuation.clone()));
            } else {
                return Err(PortfolioError::CacheUnavailable);
            }
        }
        let mut total_npv = 0.0;
        let mut total_eq_delta = 0.0;
        let mut total_par_dv01 = Vec::new();
        for (_, valuation) in &staged {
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
        // Evict removed/matured trades before inserting newly valued entries.
        // This is essential for long-lived services where portfolios are
        // replaced incrementally and IDs are not reused.
        self.cache.retain(|entry| {
            trades
                .iter()
                .any(|trade| trade_id(trade) == entry.valuation.id)
        });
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
        self.trade_recomputes = staged
            .iter()
            .filter(|(trade, _)| {
                dirty
                    .iter()
                    .any(|candidate| trade_id(candidate) == trade_id(trade))
            })
            .count();
        self.total_trade_recomputes += self.trade_recomputes;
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
        out.total_npv = total_npv;
        out.total_eq_delta = total_eq_delta;
        out.total_par_dv01 = total_par_dv01;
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
        self.cache
            .binary_search_by_key(&id, |entry| entry.valuation.id)
            .ok()
            .map(|index| &self.cache[index].valuation)
    }

    fn value_trade(
        &self,
        t: &PortfolioTrade,
        s: &MarketSnapshot,
        curves: &ql_curves::CalibratedCurveSystem,
    ) -> Result<TradeValuation, PortfolioError> {
        Ok(match t {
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
                use ql_ad::Dual;
                use ql_fixed_income::{
                    ConvertibleBondSpec, NoticePeriodConvertibleSpec,
                    price_convertible_bond_with_notice_shout,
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
                    let ois = DiscountCurve::new(
                        s.ref_date,
                        curves.curves[0].times.clone(),
                        params[..curves.ois_pillars].to_vec(),
                    );
                    -ois.discount_factor(maturity).ln() / maturity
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
                let price = price_convertible_bond_with_notice_shout(&spec, *steps, *steps)
                    .total_price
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
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ql_fixed_income::{
        ConvertibleBondSpec, NoticePeriodConvertibleSpec, price_convertible_bond_with_notice_shout,
    };

    fn market() -> MarketSnapshot {
        MarketSnapshot {
            ref_date: Date::from_ymd(2024, 1, 1).unwrap(),
            ois_quotes: [0.02, 0.021, 0.022],
            fwd_quotes: [0.025, 0.026, 0.027],
            inflation_quotes: vec![],
            heston_params: HestonParams {
                v0: 0.04,
                kappa: 1.5,
                theta: 0.04,
                sigma_v: 0.3,
                rho: -0.7,
            },
            eq_spot: 103.0,
            eq_vol: 0.2,
        }
    }

    fn convertible() -> PortfolioTrade {
        PortfolioTrade::ConvertibleBond {
            id: 6,
            notional: 5_000_000.0,
            maturity_tenor_idx: 2,
            conversion_ratio: 1.0,
            coupon_rate: 0.02,
            credit_spread: 0.015,
            call_price: Some(130.0),
            put_price: Some(95.0),
            steps: 24,
        }
    }

    fn notice_spec<T: Real>(spot: T, rate: T) -> NoticePeriodConvertibleSpec<T> {
        NoticePeriodConvertibleSpec {
            bond: ConvertibleBondSpec {
                spot,
                conversion_ratio: T::one(),
                face_value: T::from_f64(100.0),
                coupon_rate: T::from_f64(0.02),
                coupon_times: (1..=5).map(|year| T::from_f64(year as f64)).collect(),
                maturity: T::from_f64(5.0),
                rate,
                div_yield: T::zero(),
                credit_spread: T::from_f64(0.015),
                vol: T::from_f64(0.2),
                call_price: Some(T::from_f64(130.0)),
                put_price: Some(T::from_f64(95.0)),
            },
            notice_period: T::from_f64(30.0 / 365.0),
            soft_call_trigger_spot: T::from_f64(130.0),
            dividend_time: None,
            dividend_amount: T::zero(),
        }
    }

    fn assert_close(actual: f64, expected: f64, tolerance: f64) {
        assert!(
            (actual - expected).abs() <= tolerance * expected.abs().max(1.0),
            "{actual} != {expected} (relative tolerance {tolerance})"
        );
    }

    #[test]
    fn convertible_value_and_risk_match_full_ad_and_repricing() {
        let market = market();
        let trade = convertible();
        let curves = build_curve_system(&market);
        let dag = PortfolioDag::new();
        let value = dag.value_trade(&trade, &market, &curves).unwrap();
        assert_eq!(value.id, 6);
        assert!(value.npv > 5_000_000.0);
        assert!(value.eq_delta > 0.0);
        assert_eq!(value.par_dv01.len(), 6);
        assert!(value.par_dv01[..3].iter().any(|x| x.abs() > 1.0));
        assert!(value.par_dv01[3..].iter().all(|x| x.abs() < 1e-8));

        let (pv, risk) = curves.value_and_par_dv01(|params| {
            let ois = DiscountCurve::new(
                market.ref_date,
                curves.curves[0].times.clone(),
                params[..curves.ois_pillars].to_vec(),
            );
            let rate = -ois.discount_factor(5.0).ln() / 5.0;
            price_convertible_bond_with_notice_shout(
                &notice_spec(ql_ad::TapeVar::from_f64(market.eq_spot), rate),
                24,
                24,
            )
            .total_price
                * 50_000.0
        });
        assert_close(value.npv, pv, 1e-12);
        for (actual, expected) in value.par_dv01.iter().zip(risk) {
            assert_close(*actual, expected, 1e-10);
        }

        let rate = -curves.curves[0].discount_factor(5.0).ln() / 5.0;
        let spot_bump = 1e-3;
        let price = |spot| {
            price_convertible_bond_with_notice_shout(&notice_spec(spot, rate), 24, 24).total_price
                * 50_000.0
        };
        assert_close(value.npv, price(market.eq_spot), 1e-12);
        assert_close(
            value.eq_delta,
            (price(market.eq_spot + spot_bump) - price(market.eq_spot - spot_bump))
                / (2.0 * spot_bump),
            1e-7,
        );
        for pillar in 0..6 {
            let mut up = market.clone();
            let mut down = market.clone();
            let bump = 1e-6;
            if pillar < 3 {
                up.ois_quotes[pillar] += bump;
                down.ois_quotes[pillar] -= bump;
            } else {
                up.fwd_quotes[pillar - 3] += bump;
                down.fwd_quotes[pillar - 3] -= bump;
            }
            let up_pv = dag
                .value_trade(&trade, &up, &build_curve_system(&up))
                .unwrap()
                .npv;
            let down_pv = dag
                .value_trade(&trade, &down, &build_curve_system(&down))
                .unwrap()
                .npv;
            assert_close(
                value.par_dv01[pillar],
                (up_pv - down_pv) / (2.0 * bump),
                1e-4,
            );
        }
    }

    #[test]
    fn convertible_cache_tracks_only_live_market_dependencies() {
        let mut market = market();
        let mut trade = convertible();
        if let PortfolioTrade::ConvertibleBond {
            maturity_tenor_idx, ..
        } = &mut trade
        {
            *maturity_tenor_idx = 0;
        }
        let trades = [trade];
        let mut dag = PortfolioDag::new();
        assert!(dag.cached_trade_valuation(6).is_none());
        for (case, dirty, curves) in [
            (0, 1, 1),
            (1, 0, 0),
            (2, 1, 0),
            (3, 1, 0),
            (4, 1, 1),
            (5, 0, 1),
            (6, 0, 1),
            (7, 0, 0),
            (8, 1, 1),
        ] {
            match case {
                2 => market.eq_spot += 1.0,
                3 => market.eq_vol += 0.01,
                4 => market.ois_quotes[0] += 1e-4,
                5 => market.ois_quotes[2] += 1e-4,
                6 => market.fwd_quotes[0] += 1e-4,
                7 => market.heston_params.v0 += 0.01,
                8 => market.ref_date = market.ref_date.add_days(1),
                _ => {}
            }
            let actual = dag.try_evaluate_portfolio_typed(&trades, &market).unwrap();
            assert_eq!(
                (actual.trade_recomputes, actual.curve_recomputes),
                (dirty, curves)
            );
            let expected = PortfolioDag::new().evaluate_portfolio(&market, &trades);
            assert_close(actual.total_npv, expected.total_npv, 1e-12);
            assert_close(actual.total_eq_delta, expected.total_eq_delta, 1e-12);
            for (a, b) in actual.total_par_dv01.iter().zip(expected.total_par_dv01) {
                assert_close(*a, b, 1e-10);
            }
            assert_eq!(dag.cached_trade_valuation(6).unwrap().npv, actual.total_npv);
        }
        dag.evaluate_portfolio(&market, &[]);
        assert!(dag.cached_trade_valuation(6).is_none());
    }

    #[test]
    fn convertible_term_changes_invalidate_cache_and_maturity_clamps() {
        let market = market();
        let original = convertible();
        let mut dag = PortfolioDag::new();
        for field in 0..9 {
            let base = dag.evaluate_portfolio(&market, std::slice::from_ref(&original));
            let mut changed = original.clone();
            if let PortfolioTrade::ConvertibleBond {
                id,
                notional,
                maturity_tenor_idx,
                conversion_ratio,
                coupon_rate,
                credit_spread,
                call_price,
                put_price,
                steps,
            } = &mut changed
            {
                match field {
                    0 => *id += 1,
                    1 => *notional *= -2.0,
                    2 => *maturity_tenor_idx = 1,
                    3 => *conversion_ratio += 0.01,
                    4 => *coupon_rate += 0.001,
                    5 => *credit_spread += 0.001,
                    6 => *call_price = None,
                    7 => *put_price = None,
                    8 => *steps += 1,
                    _ => unreachable!(),
                }
            }
            assert!(!same_trade(&original, &changed));
            assert!(!same_trade(&changed, &original));
            let trades = [changed];
            let result = dag.evaluate_portfolio(&market, &trades);
            assert_eq!(result.trade_recomputes, 1, "field {field}");
            assert_eq!(result.curve_recomputes, 0);
            if field == 1 {
                assert_eq!(result.total_npv, -2.0 * base.total_npv);
                assert_eq!(result.total_eq_delta, -2.0 * base.total_eq_delta);
                for (a, b) in result.total_par_dv01.iter().zip(base.total_par_dv01) {
                    assert_eq!(*a, -2.0 * b);
                }
            }
            let fresh = PortfolioDag::new().evaluate_portfolio(&market, &trades);
            assert_eq!(result.total_npv, fresh.total_npv);
            assert_eq!(result.total_eq_delta, fresh.total_eq_delta);
            assert_eq!(result.total_par_dv01, fresh.total_par_dv01);
            assert_eq!(dag.evaluate_portfolio(&market, &trades).trade_recomputes, 0);
        }
        let mut clamped = original.clone();
        if let PortfolioTrade::ConvertibleBond {
            maturity_tenor_idx, ..
        } = &mut clamped
        {
            *maturity_tenor_idx = usize::MAX;
        }
        let curves = build_curve_system(&market);
        assert_eq!(
            dag.value_trade(&original, &market, &curves),
            dag.value_trade(&clamped, &market, &curves)
        );
    }
    #[test]
    fn convertible_rejects_nonpositive_and_nonfinite_market_spots() {
        let mut snapshot = market();
        let curves = build_curve_system(&snapshot);
        let trade = convertible();
        for spot in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            snapshot.eq_spot = spot;
            assert!(
                PortfolioDag::new()
                    .value_trade(&trade, &snapshot, &curves)
                    .is_err()
            );
        }
    }
}
