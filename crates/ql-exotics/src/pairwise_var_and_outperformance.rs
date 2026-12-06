//! QuantExt Pairwise / Dispersion Variance Swaps (`DatedPairwiseVarianceSwap`,
//! `AnalyticPairwiseVarianceSwapEngine`, `DispersionSwapSpec`) and Outperformance Options
//! (`DatedOutperformanceOption`, `AnalyticOutperformanceOptionEngine`), generic over `T: Real`.
//!
//! References upstream ORE/QuantExt `pairwisevarianceswap.{hpp,cpp}`,
//! `pairwisevarianceswapengine.{hpp,cpp}`, `outperformanceoption.{hpp,cpp}`, and
//! `analyticoutperformanceoptionengine.{hpp,cpp}`.

use crate::variance_swap::{VarianceSwapStrikeQuote, replicate_variance_swap_fair_strike};
use nalgebra::{DMatrix, Matrix4};
use ql_ad::{Real, TapeScope, ift_lift_1d};
use ql_instruments::{
    CashflowDiscount, DatedCashflowError, DatedEquityMarketError, EquityVarianceCurve, OptionType,
};
use ql_math::quadrature::gauss_legendre;
use ql_math::{brent_solve, probabilist_gauss_hermite};
use ql_models::ql_curves::YieldTermStructure;
use ql_time::{Date, DayCounter};
use ql_vol::{PiecewiseBlackVarianceSurface, PiecewiseSurfaceError, black76_undiscounted};
use thiserror::Error;

const PSD_EIG_TOL: f64 = 1e-10;
const ZERO_VAR_TOL: f64 = 1e-30;
const ONE_MINUS_RHO2_TOL: f64 = 1e-24;

/// Errors returned by pairwise variance swap, dispersion swap, and outperformance option pricers.
#[derive(Clone, Debug, PartialEq, Error)]
pub enum PairwiseVarOutperformanceError {
    #[error("invalid pairwise variance / outperformance input: {0}")]
    InvalidInput(&'static str),
    #[error("missing historical fixing on {0}")]
    MissingFixing(Date),
    #[error("no-arbitrage / PSD correlation violation: {0}")]
    NoArbitrageViolation(&'static str),
    #[error("moving parameters at a deterministic zero-variance kink")]
    DeterministicKink,
    #[error("non-finite valuation result")]
    Numerical,
    #[error(transparent)]
    Discount(#[from] DatedCashflowError),
    #[error(transparent)]
    VarianceCurve(#[from] DatedEquityMarketError),
    #[error(transparent)]
    Surface(#[from] PiecewiseSurfaceError),
}

use PairwiseVarOutperformanceError as ErrKind;
type Result<T> = std::result::Result<T, ErrKind>;

fn inv(m: &'static str) -> ErrKind {
    ErrKind::InvalidInput(m)
}
fn noarb(m: &'static str) -> ErrKind {
    ErrKind::NoArbitrageViolation(m)
}
fn req_all<T: Real>(xs: &[T], ok: fn(f64) -> bool, m: &'static str) -> Result<()> {
    xs.iter()
        .all(|x| x.all_lanes_finite() && ok(x.val()))
        .then_some(())
        .ok_or(inv(m))
}
fn req_finite<T: Real>(xs: &[T], m: &'static str) -> Result<()> {
    req_all(xs, |_| true, m)
}
fn req_pos<T: Real>(xs: &[T], m: &'static str) -> Result<()> {
    req_all(xs, |v| v > 0.0, m)
}
fn req_nonneg<T: Real>(xs: &[T], m: &'static str) -> Result<()> {
    req_all(xs, |v| v >= 0.0, m)
}
fn req_num<T: Real>(xs: &[T]) -> Result<()> {
    xs.iter()
        .all(|v| v.all_lanes_finite())
        .then_some(())
        .ok_or(ErrKind::Numerical)
}
fn safe_sqrt<T: Real>(v: T) -> T {
    if v.val() <= ZERO_VAR_TOL {
        T::zero()
    } else {
        v.sqrt()
    }
}
fn signed_abs<T: Real>(x: T) -> T {
    if x.val() >= 0.0 { x } else { -x }
}

fn surface_fwd_var<T: Real>(
    surf: &PiecewiseBlackVarianceSurface<T>,
    t1: f64,
    t2: f64,
) -> Result<T> {
    let w2 = surf.total_variance_at_log_moneyness(T::from_f64(t2), T::zero())?;
    let w1 = if t1 == 0.0 {
        T::zero()
    } else {
        surf.total_variance_at_log_moneyness(T::from_f64(t1), T::zero())?
    };
    let diff = w2 - w1;
    if !diff.all_lanes_finite() || diff.val() < -1e-12 {
        return Err(inv("negative surface forward variance"));
    }
    let zero_clean = diff.val() <= 0.0 && !diff.has_nonzero_derivative_lanes();
    Ok(if zero_clean { T::zero() } else { diff })
}

// =============================================================================
// 1. DatedPairwiseVarianceSwap & AnalyticPairwiseVarianceSwapEngine
// =============================================================================

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PairwisePosition {
    #[default]
    Long,
    Short,
}

impl PairwisePosition {
    pub fn sign(self) -> f64 {
        match self {
            Self::Long => 1.0,
            Self::Short => -1.0,
        }
    }
}

/// Historical basket return convention for realized accrual pairs `(d_i, d_i^lag)`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PairwiseBasketReturnConvention {
    /// Weighted log-return $r_{b,i} = w_1 r_{1,i} + w_2 r_{2,i}$ (guarantees $\hat{\rho} \in [-1, 1]$).
    #[default]
    WeightedLogReturn,
    /// ORE price-sum basket log-return $\ln((w_1 P_1^{\text{lag}} + w_2 P_2^{\text{lag}}) / (w_1 P_1 + w_2 P_2))$.
    WeightedPriceLogReturn,
}

/// Dated pairwise variance swap (`QuantExt::PairwiseVarianceSwap`) using ORE/ISDA vega-notional
/// conversion $N_{\text{var},k} = \frac{10000\,N_k}{200\,K_{\sigma,k}}$, optional vol-strike
/// cap/floor multipliers, and optional symmetric payoff limit $\pm L(|N_1| + |N_2|)$.
#[derive(Clone, Debug, PartialEq)]
pub struct DatedPairwiseVarianceSwap<T: Real = f64> {
    pub position: PairwisePosition,
    pub strike_1: T,
    pub strike_2: T,
    pub basket_strike: T,
    pub notional_1: T,
    pub notional_2: T,
    pub basket_notional: T,
    pub weight_1: T,
    pub weight_2: T,
    pub cap: Option<T>,
    pub floor: Option<T>,
    pub payoff_limit: Option<T>,
    pub accrual_lag: usize,
    pub annualization_days: f64,
    pub valuation_schedule: Vec<Date>,
    pub lagged_valuation_schedule: Vec<Date>,
    pub settlement_date: Date,
    pub basket_convention: PairwiseBasketReturnConvention,
}

impl<T: Real> DatedPairwiseVarianceSwap<T> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        position: PairwisePosition,
        strike_1: T,
        strike_2: T,
        basket_strike: T,
        notional_1: T,
        notional_2: T,
        basket_notional: T,
        valuation_schedule: Vec<Date>,
        lagged_valuation_schedule: Vec<Date>,
        settlement_date: Date,
    ) -> Result<Self> {
        TapeScope::rollback_on_err(|| {
            let swap = Self {
                position,
                strike_1,
                strike_2,
                basket_strike,
                notional_1,
                notional_2,
                basket_notional,
                weight_1: T::from_f64(0.5),
                weight_2: T::from_f64(0.5),
                cap: None,
                floor: None,
                payoff_limit: None,
                accrual_lag: 1,
                annualization_days: 252.0,
                valuation_schedule,
                lagged_valuation_schedule,
                settlement_date,
                basket_convention: PairwiseBasketReturnConvention::WeightedLogReturn,
            };
            swap.validate()?;
            Ok(swap)
        })
    }

    pub fn with_weights(mut self, w1: T, w2: T) -> Result<Self> {
        (self.weight_1, self.weight_2) = (w1, w2);
        self.validate().map(|()| self)
    }
    pub fn with_cap_floor(mut self, cap: Option<T>, floor: Option<T>) -> Result<Self> {
        (self.cap, self.floor) = (cap, floor);
        self.validate().map(|()| self)
    }
    pub fn with_payoff_limit(mut self, payoff_limit: Option<T>) -> Result<Self> {
        self.payoff_limit = payoff_limit;
        self.validate().map(|()| self)
    }

    pub fn validate(&self) -> Result<()> {
        TapeScope::rollback_on_err(|| {
            let pos = [
                self.strike_1,
                self.strike_2,
                self.basket_strike,
                self.weight_1,
                self.weight_2,
            ];
            req_pos(&pos, "strikes/weights > 0")?;
            req_finite(
                &[self.notional_1, self.notional_2, self.basket_notional],
                "notionals finite",
            )?;
            for opt in [self.floor, self.cap].into_iter().flatten() {
                req_pos(&[opt], "cap/floor > 0")?;
            }
            if let (Some(f), Some(c)) = (self.floor, self.cap)
                && f.val() > c.val()
            {
                return Err(inv("floor cannot exceed cap"));
            }
            if let Some(l) = self.payoff_limit {
                req_pos(&[l], "payoff_limit > 0")?;
                if self.notional_1.val().abs() + self.notional_2.val().abs() <= 0.0 {
                    return Err(inv("payoff_limit requires |N1|+|N2| > 0"));
                }
            }
            let (vs, lvs) = (&self.valuation_schedule, &self.lagged_valuation_schedule);
            let bad_sched = self.accrual_lag == 0
                || !self.annualization_days.is_finite()
                || self.annualization_days <= 0.0
                || vs.is_empty()
                || vs.len() != lvs.len()
                || vs.windows(2).any(|w| w[0] >= w[1])
                || lvs.windows(2).any(|w| w[0] >= w[1])
                || vs.iter().zip(lvs).any(|(&vd, &lvd)| lvd <= vd)
                || self.settlement_date < *lvs.last().unwrap();
            if bad_sched {
                return Err(inv("invalid schedules, lag, or settlement_date"));
            }
            Ok(())
        })
    }

    pub fn price_details<D: YieldTermStructure<T> + ?Sized>(
        &self,
        as_of: Date,
        discount_curve: &D,
        clock: &DayCounter,
        market: &PairwiseVarianceSwapMarket<'_, T>,
    ) -> Result<PairwiseVarianceSwapValuation<T>> {
        AnalyticPairwiseVarianceSwapEngine::price_details(
            self,
            as_of,
            discount_curve,
            clock,
            market,
        )
    }
}

/// Forward annualized variance source for [`AnalyticPairwiseVarianceSwapEngine`].
#[derive(Clone, Copy, Debug)]
pub enum PairwiseForwardVolSource<'a, T: Real = f64> {
    ConstantVol(T),
    VarianceCurve(&'a EquityVarianceCurve<T>),
    AtmVolSurface(&'a PiecewiseBlackVarianceSurface<T>),
    CarrMadanStrip {
        spot: T,
        rate: T,
        div_yield: T,
        cut_strike: T,
        quotes: &'a [VarianceSwapStrikeQuote<T>],
    },
}

impl<'a, T: Real> PairwiseForwardVolSource<'a, T> {
    fn annualized_var_and_vol(
        &self,
        as_of: Date,
        start: Date,
        end: Date,
        clock: &DayCounter,
    ) -> Result<(T, T)> {
        if end <= start || start < as_of {
            return Err(inv("invalid forward variance window"));
        }
        let t1 = clock.year_fraction(as_of, start, None, None);
        let t2 = clock.year_fraction(as_of, end, None, None);
        let tau = t2 - t1;
        if !t1.is_finite() || !t2.is_finite() || tau <= 0.0 {
            return Err(inv("non-positive forward variance tau"));
        }
        match *self {
            Self::ConstantVol(vol) => {
                req_nonneg(&[vol], "constant volatility >= 0")?;
                Ok((vol * vol, vol))
            }
            Self::VarianceCurve(vc) => {
                let var = vc.variance_increment(start, end)? / tau;
                if !var.all_lanes_finite() || var.val() < 0.0 {
                    return Err(ErrKind::Numerical);
                }
                Ok((var, safe_sqrt(var)))
            }
            Self::AtmVolSurface(surf) => {
                let var = surface_fwd_var(surf, t1, t2)? / tau;
                Ok((var, safe_sqrt(var)))
            }
            Self::CarrMadanStrip {
                spot,
                rate,
                div_yield,
                cut_strike,
                quotes,
            } => {
                req_pos(&[spot, cut_strike], "strip spot/cut_strike > 0")?;
                req_finite(&[rate, div_yield], "strip rate/div_yield finite")?;
                if quotes.len() < 2
                    || quotes
                        .windows(2)
                        .any(|w| w[1].strike.val() <= w[0].strike.val())
                {
                    return Err(inv("Carr-Madan needs >= 2 ordered strikes"));
                }
                for q in quotes {
                    req_pos(&[q.strike, q.implied_vol], "strip strikes/vols > 0")?;
                }
                let (var, vol) = replicate_variance_swap_fair_strike(
                    spot,
                    rate,
                    div_yield,
                    T::from_f64(tau),
                    cut_strike,
                    quotes,
                );
                if !var.all_lanes_finite() || !vol.all_lanes_finite() || var.val() < 0.0 {
                    return Err(ErrKind::Numerical);
                }
                Ok((var, vol))
            }
        }
    }
}

/// Market inputs for [`AnalyticPairwiseVarianceSwapEngine`].
#[derive(Clone, Copy)]
pub struct PairwiseVarianceSwapMarket<'a, T: Real = f64> {
    pub forward_vol_1: PairwiseForwardVolSource<'a, T>,
    pub forward_vol_2: PairwiseForwardVolSource<'a, T>,
    pub basket_forward_vol: Option<PairwiseForwardVolSource<'a, T>>,
    pub correlation: T,
    pub fixings_1: &'a [(Date, T)],
    pub fixings_2: &'a [(Date, T)],
    pub spot_1: Option<T>,
    pub spot_2: Option<T>,
}

/// Detailed valuation report for [`DatedPairwiseVarianceSwap`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PairwiseVarianceSwapValuation<T: Real = f64> {
    pub accrued_variance_1: T,
    pub accrued_variance_2: T,
    pub accrued_basket_variance: T,
    pub future_variance_1: T,
    pub future_variance_2: T,
    pub future_basket_variance: T,
    pub variance_1: T,
    pub variance_2: T,
    pub basket_variance: T,
    pub final_variance_1: T,
    pub final_variance_2: T,
    pub final_basket_variance: T,
    pub fair_basket_strike: T,
    pub implied_pairwise_correlation: T,
    pub equity_amount_1: T,
    pub equity_amount_2: T,
    pub equity_amount_basket: T,
    pub pairwise_equity_amount: T,
    pub final_equity_amount: T,
    pub discount_factor: T,
    pub npv: T,
    pub realized_observations: usize,
    pub total_observations: usize,
}

fn build_pairwise_val<T: Real>(
    v: [[T; 3]; 5],
    s: [T; 6],
    obs: (usize, usize),
) -> PairwiseVarianceSwapValuation<T> {
    PairwiseVarianceSwapValuation {
        accrued_variance_1: v[0][0],
        accrued_variance_2: v[0][1],
        accrued_basket_variance: v[0][2],
        future_variance_1: v[1][0],
        future_variance_2: v[1][1],
        future_basket_variance: v[1][2],
        variance_1: v[2][0],
        variance_2: v[2][1],
        basket_variance: v[2][2],
        final_variance_1: v[3][0],
        final_variance_2: v[3][1],
        final_basket_variance: v[3][2],
        fair_basket_strike: s[0],
        implied_pairwise_correlation: s[1],
        equity_amount_1: v[4][0],
        equity_amount_2: v[4][1],
        equity_amount_basket: v[4][2],
        pairwise_equity_amount: s[2],
        final_equity_amount: s[3],
        discount_factor: s[4],
        npv: s[5],
        realized_observations: obs.0,
        total_observations: obs.1,
    }
}

fn lookup_fixing<T: Real>(
    fixings: &[(Date, T)],
    d: Date,
    as_of: Date,
    spot: Option<T>,
) -> Result<T> {
    if let Some(&(_, px)) = fixings.iter().find(|&&(dt, _)| dt == d) {
        req_pos(&[px], "historical fixing > 0")?;
        return Ok(px);
    }
    if d == as_of
        && let Some(s) = spot
    {
        req_pos(&[s], "spot fallback > 0")?;
        return Ok(s);
    }
    Err(ErrKind::MissingFixing(d))
}

/// Analytical pricing engine for [`DatedPairwiseVarianceSwap`] (`QuantExt::PairwiseVarianceSwapEngine`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AnalyticPairwiseVarianceSwapEngine;

impl AnalyticPairwiseVarianceSwapEngine {
    pub fn price_details<T: Real, D: YieldTermStructure<T> + ?Sized>(
        swap: &DatedPairwiseVarianceSwap<T>,
        as_of: Date,
        discount_curve: &D,
        clock: &DayCounter,
        market: &PairwiseVarianceSwapMarket<'_, T>,
    ) -> Result<PairwiseVarianceSwapValuation<T>> {
        TapeScope::rollback_on_err(|| {
            swap.validate()?;
            req_finite(&[market.correlation], "pairwise correlation finite")?;
            if market.correlation.val().abs() > 1.0 {
                return Err(noarb("pairwise correlation outside [-1, 1]"));
            }
            let total_obs = swap.valuation_schedule.len();
            let z = T::zero();
            let z3 = [z; 3];
            if as_of > swap.settlement_date {
                return Ok(build_pairwise_val([z3; 5], [z; 6], (total_obs, total_obs)));
            }
            let df =
                CashflowDiscount::new(discount_curve, clock, as_of)?.at(swap.settlement_date)?;

            let (mut sq, mut realized_obs) = (z3, 0usize);
            for (&vd, &lvd) in swap
                .valuation_schedule
                .iter()
                .zip(&swap.lagged_valuation_schedule)
            {
                if lvd > as_of {
                    continue;
                }
                let p1 = lookup_fixing(market.fixings_1, vd, as_of, market.spot_1)?;
                let lp1 = lookup_fixing(market.fixings_1, lvd, as_of, market.spot_1)?;
                let p2 = lookup_fixing(market.fixings_2, vd, as_of, market.spot_2)?;
                let lp2 = lookup_fixing(market.fixings_2, lvd, as_of, market.spot_2)?;
                let (r1, r2) = ((lp1 / p1).ln(), (lp2 / p2).ln());
                let rb = match swap.basket_convention {
                    PairwiseBasketReturnConvention::WeightedLogReturn => {
                        swap.weight_1 * r1 + swap.weight_2 * r2
                    }
                    PairwiseBasketReturnConvention::WeightedPriceLogReturn => {
                        let num = swap.weight_1 * lp1 + swap.weight_2 * lp2;
                        (num / (swap.weight_1 * p1 + swap.weight_2 * p2)).ln()
                    }
                };
                sq[0] += r1 * r1;
                sq[1] += r2 * r2;
                sq[2] += rb * rb;
                realized_obs += 1;
            }
            let accr = if realized_obs > 0 {
                let s = swap.annualization_days / (swap.accrual_lag as f64 * realized_obs as f64);
                [sq[0] * s, sq[1] * s, sq[2] * s]
            } else {
                z3
            };

            let (fut, fut_v1, fut_v2) = if realized_obs < total_obs {
                let fwd_start = as_of.max(swap.valuation_schedule[0]);
                let fwd_end = *swap.lagged_valuation_schedule.last().unwrap();
                let (fv1, s1) = market
                    .forward_vol_1
                    .annualized_var_and_vol(as_of, fwd_start, fwd_end, clock)?;
                let (fv2, s2) = market
                    .forward_vol_2
                    .annualized_var_and_vol(as_of, fwd_start, fwd_end, clock)?;
                let fvb = if let Some(bsk) = market.basket_forward_vol {
                    let (bv, _) = bsk.annualized_var_and_vol(as_of, fwd_start, fwd_end, clock)?;
                    let u1v = swap.weight_1.val() * s1.val();
                    let u2v = swap.weight_2.val() * s2.val();
                    let (lo, hi) = ((u1v - u2v).powi(2), (u1v + u2v).powi(2));
                    let tol = 1e-9 * (1.0 + hi);
                    if bv.val() < lo - tol || bv.val() > hi + tol {
                        return Err(noarb("basket forward var outside [-1, 1]"));
                    }
                    bv
                } else {
                    let (u1, u2) = (swap.weight_1 * s1, swap.weight_2 * s2);
                    (u1 - u2) * (u1 - u2) + u1 * u2 * (T::one() + market.correlation) * 2.0
                };
                ([fv1, fv2, fvb], s1, s2)
            } else {
                (z3, z, z)
            };

            let accr_w = realized_obs as f64 / total_obs as f64;
            let fut_w = (total_obs - realized_obs) as f64 / total_obs as f64;
            let tot = core::array::from_fn(|i| accr[i] * accr_w + fut[i] * fut_w);
            let (tv1, tv2) = if realized_obs == 0 {
                (fut_v1, fut_v2)
            } else {
                (safe_sqrt(tot[0]), safe_sqrt(tot[1]))
            };
            let denom = swap.weight_1 * swap.weight_2 * tv1 * tv2 * 2.0;
            let rho_hat = if denom.val() <= ZERO_VAR_TOL {
                if realized_obs == total_obs {
                    z
                } else {
                    market.correlation
                }
            } else {
                let (w1_sq, w2_sq) = (swap.weight_1 * swap.weight_1, swap.weight_2 * swap.weight_2);
                (tot[2] - w1_sq * tot[0] - w2_sq * tot[1]) / denom
            };
            if swap.basket_convention == PairwiseBasketReturnConvention::WeightedLogReturn
                && denom.val() > ZERO_VAR_TOL
                && rho_hat.val().abs() > 1.0 + 1e-8
            {
                return Err(noarb("implied pairwise correlation outside [-1, 1]"));
            }
            let fair_bsk_k = safe_sqrt(tot[2]);

            let strikes = [swap.strike_1, swap.strike_2, swap.basket_strike];
            let notionals = [swap.notional_1, swap.notional_2, swap.basket_notional];
            let (mut fin, mut eq) = (z3, z3);
            for i in 0..3 {
                let k_sq = strikes[i] * strikes[i];
                let mut v = tot[i];
                if let Some(f) = swap.floor {
                    v = v.max_val(f * f * k_sq);
                }
                if let Some(c) = swap.cap {
                    v = v.min_val(c * c * k_sq);
                }
                fin[i] = v;
                eq[i] = (notionals[i] * 50.0 / strikes[i]) * (v - k_sq);
            }
            let pw_eq = eq[0] + eq[1] + eq[2];
            let fin_eq = swap.payoff_limit.map_or(pw_eq, |limit| {
                let cap = limit * (signed_abs(swap.notional_1) + signed_abs(swap.notional_2));
                pw_eq.max_val(-cap).min_val(cap)
            });
            let npv = df * fin_eq * swap.position.sign();
            req_num(&[npv, rho_hat, fair_bsk_k])?;
            Ok(build_pairwise_val(
                [accr, fut, tot, fin, eq],
                [fair_bsk_k, rho_hat, pw_eq, fin_eq, df, npv],
                (realized_obs, total_obs),
            ))
        })
    }

    pub fn price<T: Real, D: YieldTermStructure<T> + ?Sized>(
        swap: &DatedPairwiseVarianceSwap<T>,
        as_of: Date,
        discount_curve: &D,
        clock: &DayCounter,
        market: &PairwiseVarianceSwapMarket<'_, T>,
    ) -> Result<T> {
        Ok(Self::price_details(swap, as_of, discount_curve, clock, market)?.npv)
    }
}

// =============================================================================
// 2. General N-Constituent DispersionSwapSpec & Correlation Swap
// =============================================================================

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DispersionPayoffKind {
    #[default]
    VarianceDispersion,
    CorrelationSwap,
}

#[derive(Clone, Debug, PartialEq)]
pub enum DispersionIndexInput<T: Real = f64> {
    IndexVariance(T),
    CorrelationMatrix(Vec<T>),
    Equicorrelation(T),
}

/// General $N$-constituent variance dispersion (`index_var - sum_i w_i var_i`) or correlation
/// swap specification with exact no-arbitrage PSD correlation validation.
#[derive(Clone, Debug, PartialEq)]
pub struct DispersionSwapSpec<T: Real = f64> {
    pub position: PairwisePosition,
    pub payoff_kind: DispersionPayoffKind,
    pub weights: Vec<T>,
    pub constituent_vols: Vec<T>,
    pub index_input: DispersionIndexInput<T>,
    pub strike: T,
    pub notional: T,
    pub discount_factor: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DispersionSwapValuation<T: Real = f64> {
    pub index_variance: T,
    pub weighted_constituent_variance: T,
    pub variance_dispersion: T,
    pub implied_correlation: T,
    pub weighted_average_correlation: Option<T>,
    pub fair_strike: T,
    pub min_psd_eigenvalue: f64,
    pub npv: T,
}

impl<T: Real> DispersionSwapSpec<T> {
    pub fn price_details(&self) -> Result<DispersionSwapValuation<T>> {
        price_dispersion_swap(self)
    }
    pub fn price(&self) -> Result<T> {
        Ok(price_dispersion_swap(self)?.npv)
    }
}

/// Evaluates an $N$-constituent dispersion or correlation swap with exact PSD no-arbitrage checks.
pub fn price_dispersion_swap<T: Real>(
    spec: &DispersionSwapSpec<T>,
) -> Result<DispersionSwapValuation<T>> {
    TapeScope::rollback_on_err(|| {
        let n = spec.weights.len();
        if n < 2 || spec.constituent_vols.len() != n {
            return Err(inv("dispersion swap requires N >= 2 matching vectors"));
        }
        req_finite(&[spec.strike], "strike finite")?;
        req_pos(&[spec.notional, spec.discount_factor], "notional/df > 0")?;
        req_pos(&spec.weights, "weights > 0")?;
        req_nonneg(&spec.constituent_vols, "constituent vols >= 0")?;

        let u: Vec<T> = spec
            .weights
            .iter()
            .zip(&spec.constituent_vols)
            .map(|(&w, &s)| w * s)
            .collect();
        let sum_u = u.iter().copied().fold(T::zero(), |a, b| a + b);
        let sum_u2 = u.iter().copied().fold(T::zero(), |a, b| a + b * b);
        let w_const_var = spec
            .weights
            .iter()
            .zip(&spec.constituent_vols)
            .fold(T::zero(), |a, (&w, &s)| a + w * s * s);
        let max_u = u.iter().map(|x| x.val()).fold(0.0_f64, f64::max);
        let mut cross_denom = T::zero();
        for i in 0..n {
            for j in (i + 1)..n {
                cross_denom += u[i] * u[j] * 2.0;
            }
        }
        let upper_var = sum_u.val().powi(2);
        let lower_var = (2.0 * max_u - sum_u.val()).max(0.0).powi(2);

        let (index_variance, implied_correlation, weighted_average_correlation, min_psd_eigenvalue) =
            match &spec.index_input {
                DispersionIndexInput::IndexVariance(v) => {
                    req_nonneg(&[*v], "index variance >= 0")?;
                    let tol = 1e-9 * (1.0 + upper_var);
                    if v.val() < lower_var - tol || v.val() > upper_var + tol {
                        return Err(noarb("index variance outside PSD bounds"));
                    }
                    let rho_hat = if cross_denom.val() <= ZERO_VAR_TOL {
                        T::zero()
                    } else {
                        (*v - sum_u2) / cross_denom
                    };
                    if cross_denom.val() > ZERO_VAR_TOL && rho_hat.val().abs() > 1.0 + 1e-8 {
                        return Err(noarb("implied correlation outside [-1, 1]"));
                    }
                    (
                        *v,
                        rho_hat,
                        None,
                        (v.val() - lower_var).min(upper_var - v.val()),
                    )
                }
                DispersionIndexInput::CorrelationMatrix(mat) => {
                    if mat.len() != n * n {
                        return Err(inv("correlation matrix size != N*N"));
                    }
                    req_finite(mat, "correlation entries finite")?;
                    let (mut cross_cov, mut w_num, mut w_den) = (T::zero(), T::zero(), T::zero());
                    for i in 0..n {
                        if (mat[i * n + i].val() - 1.0).abs() > 1e-12 {
                            return Err(noarb("diagonal must equal 1"));
                        }
                        for j in (i + 1)..n {
                            let (a, b) = (mat[i * n + j], mat[j * n + i]);
                            if (a.val() - b.val()).abs() > 1e-12 || a.val().abs() > 1.0 + 1e-12 {
                                return Err(noarb("non-symmetric/out-of-range corr"));
                            }
                            let cij = (a + b) * 0.5;
                            cross_cov += u[i] * u[j] * cij * 2.0;
                            let wij = spec.weights[i] * spec.weights[j];
                            w_num += wij * cij;
                            w_den += wij;
                        }
                    }
                    let dm = DMatrix::from_fn(n, n, |i, j| {
                        0.5 * (mat[i * n + j].val() + mat[j * n + i].val())
                    });
                    let min_eig = dm.symmetric_eigenvalues().min();
                    if !min_eig.is_finite() || min_eig < -PSD_EIG_TOL {
                        return Err(noarb("correlation matrix is not PSD"));
                    }
                    let rho_hat = if cross_denom.val() <= ZERO_VAR_TOL {
                        T::zero()
                    } else {
                        cross_cov / cross_denom
                    };
                    (sum_u2 + cross_cov, rho_hat, Some(w_num / w_den), min_eig)
                }
                DispersionIndexInput::Equicorrelation(rho) => {
                    req_finite(&[*rho], "equicorrelation finite")?;
                    let min_eig = (1.0 - rho.val()).min(1.0 + (n as f64 - 1.0) * rho.val());
                    if min_eig < -PSD_EIG_TOL {
                        return Err(noarb("equicorrelation below -1/(N-1)"));
                    }
                    (sum_u2 + cross_denom * *rho, *rho, Some(*rho), min_eig)
                }
            };

        let variance_dispersion = index_variance - w_const_var;
        let fair_strike = match spec.payoff_kind {
            DispersionPayoffKind::VarianceDispersion => variance_dispersion,
            DispersionPayoffKind::CorrelationSwap => implied_correlation,
        };
        let npv = spec.discount_factor
            * spec.notional
            * (fair_strike - spec.strike)
            * spec.position.sign();
        req_num(&[npv, index_variance, implied_correlation])?;
        Ok(DispersionSwapValuation {
            index_variance,
            weighted_constituent_variance: w_const_var,
            variance_dispersion,
            implied_correlation,
            weighted_average_correlation,
            fair_strike,
            min_psd_eigenvalue,
            npv,
        })
    })
}

// =============================================================================
// 3. DatedOutperformanceOption & AnalyticOutperformanceOptionEngine
// =============================================================================

/// Cross-currency FX return convention for one leg of [`DatedOutperformanceOption`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum OutperformanceFxAdjustment<T: Real = f64> {
    #[default]
    None,
    /// ORE static initial-price FX conversion (`InitialPriceFXTerms`).
    StaticInitialConversion { fx_spot: T },
    /// Quanto leg: forward acquires $\exp(-\rho_{S,X}\sigma_S\sigma_X T)$, volatility stays $\sigma_S$.
    Quanto {
        fx_spot: T,
        fx_vol: T,
        rho_asset_fx: T,
        scale_initial_by_fx_spot: bool,
    },
    /// Composite leg: $\tilde{S}(T) = S(T)X(T)$ with domestic carry and composite vol
    /// $\sqrt{\sigma_S^2 + \sigma_X^2 + 2\rho_{S,X}\sigma_S\sigma_X}$.
    Composite {
        fx_spot: T,
        fx_vol: T,
        rho_asset_fx: T,
        initial_value_in_foreign_ccy: bool,
    },
}

impl<T: Real> OutperformanceFxAdjustment<T> {
    fn validate(self) -> Result<()> {
        match self {
            Self::None => Ok(()),
            Self::StaticInitialConversion { fx_spot } => req_pos(&[fx_spot], "fx_spot > 0"),
            Self::Quanto {
                fx_spot,
                fx_vol,
                rho_asset_fx,
                ..
            }
            | Self::Composite {
                fx_spot,
                fx_vol,
                rho_asset_fx,
                ..
            } => {
                req_pos(&[fx_spot], "fx_spot > 0")?;
                req_nonneg(&[fx_vol], "fx_vol >= 0")?;
                req_finite(&[rho_asset_fx], "rho_asset_fx finite")?;
                (rho_asset_fx.val().abs() <= 1.0)
                    .then_some(())
                    .ok_or(noarb("rho_asset_fx outside [-1, 1]"))
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OutperformanceCorrelations<T: Real = f64> {
    pub rho_s1_s2: T,
    pub rho_s1_x2: T,
    pub rho_x1_s2: T,
    pub rho_x1_x2: T,
}

impl<T: Real> OutperformanceCorrelations<T> {
    pub fn simple(rho_s1_s2: T) -> Self {
        Self {
            rho_s1_s2,
            rho_s1_x2: T::zero(),
            rho_x1_s2: T::zero(),
            rho_x1_x2: T::zero(),
        }
    }
    pub fn shared_fx(rho_s1_s2: T, rho_s1_x: T, rho_s2_x: T) -> Self {
        Self {
            rho_s1_s2,
            rho_s1_x2: rho_s1_x,
            rho_x1_s2: rho_s2_x,
            rho_x1_x2: T::one(),
        }
    }
}

/// European two-asset outperformance option (`QuantExt::OutperformanceOption`):
/// $N \cdot \mathbf{1}_{\{B_{\text{in}} \le S_2^{\text{eff}}(T) \le B_{\text{out}}\}}
/// \cdot \max\!\bigl(0,\, \eta [S_1^{\text{eff}}(T)/I_1^{\text{eff}} - S_2^{\text{eff}}(T)/I_2^{\text{eff}} - k]\bigr)$.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DatedOutperformanceOption<T: Real = f64> {
    pub option_type: OptionType,
    pub strike_return: T,
    pub initial_value_1: T,
    pub initial_value_2: T,
    pub notional: T,
    pub expiry_date: Date,
    pub payment_date: Date,
    pub knock_in_price: Option<T>,
    pub knock_out_price: Option<T>,
    pub fx_1: OutperformanceFxAdjustment<T>,
    pub fx_2: OutperformanceFxAdjustment<T>,
}

impl<T: Real> DatedOutperformanceOption<T> {
    pub fn new(
        option_type: OptionType,
        strike_return: T,
        initial_value_1: T,
        initial_value_2: T,
        notional: T,
        expiry_date: Date,
    ) -> Result<Self> {
        TapeScope::rollback_on_err(|| {
            let opt = Self {
                option_type,
                strike_return,
                initial_value_1,
                initial_value_2,
                notional,
                expiry_date,
                payment_date: expiry_date,
                knock_in_price: None,
                knock_out_price: None,
                fx_1: OutperformanceFxAdjustment::None,
                fx_2: OutperformanceFxAdjustment::None,
            };
            opt.validate()?;
            Ok(opt)
        })
    }

    pub fn with_payment_date(mut self, payment_date: Date) -> Result<Self> {
        self.payment_date = payment_date;
        self.validate().map(|()| self)
    }
    pub fn with_knock_in_price(mut self, knock_in_price: Option<T>) -> Result<Self> {
        self.knock_in_price = knock_in_price;
        self.validate().map(|()| self)
    }
    pub fn with_knock_out_price(mut self, knock_out_price: Option<T>) -> Result<Self> {
        self.knock_out_price = knock_out_price;
        self.validate().map(|()| self)
    }
    pub fn with_fx_adjustments(
        mut self,
        fx_1: OutperformanceFxAdjustment<T>,
        fx_2: OutperformanceFxAdjustment<T>,
    ) -> Result<Self> {
        (self.fx_1, self.fx_2) = (fx_1, fx_2);
        self.validate().map(|()| self)
    }

    pub fn validate(&self) -> Result<()> {
        TapeScope::rollback_on_err(|| {
            req_finite(&[self.strike_return], "strike_return finite")?;
            let pos = [self.initial_value_1, self.initial_value_2, self.notional];
            req_pos(&pos, "initial values/notional > 0")?;
            if self.payment_date < self.expiry_date {
                return Err(inv("payment_date < expiry_date"));
            }
            for opt in [self.knock_in_price, self.knock_out_price]
                .into_iter()
                .flatten()
            {
                req_pos(&[opt], "barrier price > 0")?;
            }
            if let (Some(ki), Some(ko)) = (self.knock_in_price, self.knock_out_price)
                && ki.val() >= ko.val()
            {
                return Err(inv("knock_in_price must be < knock_out_price"));
            }
            self.fx_1.validate()?;
            self.fx_2.validate()
        })
    }
}

#[derive(Clone, Copy, Debug)]
pub enum OutperformanceVolInput<'a, T: Real = f64> {
    Constant(T),
    VarianceCurve(&'a EquityVarianceCurve<T>),
    VolSurface(&'a PiecewiseBlackVarianceSurface<T>),
}

impl<'a, T: Real> OutperformanceVolInput<'a, T> {
    fn annualized_vol(&self, as_of: Date, expiry: Date, tau: f64) -> Result<T> {
        match *self {
            Self::Constant(vol) => {
                req_nonneg(&[vol], "vol >= 0")?;
                Ok(vol)
            }
            Self::VarianceCurve(vc) => {
                Ok(safe_sqrt(vc.variance_increment(as_of, expiry)?) / tau.sqrt())
            }
            Self::VolSurface(surf) => Ok(safe_sqrt(surface_fwd_var(surf, 0.0, tau)?) / tau.sqrt()),
        }
    }
}

#[derive(Clone, Copy)]
pub struct OutperformanceDatedMarket<'a, T: Real = f64> {
    pub domestic_discount: &'a dyn YieldTermStructure<T>,
    pub asset_1_risk_free: &'a dyn YieldTermStructure<T>,
    pub asset_1_dividend: &'a dyn YieldTermStructure<T>,
    pub asset_2_risk_free: &'a dyn YieldTermStructure<T>,
    pub asset_2_dividend: &'a dyn YieldTermStructure<T>,
    pub spot_1: T,
    pub spot_2: T,
    pub vol_1: OutperformanceVolInput<'a, T>,
    pub vol_2: OutperformanceVolInput<'a, T>,
    pub correlations: OutperformanceCorrelations<T>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OutperformanceScalarMarket<T: Real = f64> {
    pub spot_1: T,
    pub spot_2: T,
    pub rate_dom: T,
    pub rate_1: T,
    pub rate_2: T,
    pub div_1: T,
    pub div_2: T,
    pub vol_1: T,
    pub vol_2: T,
    pub correlations: OutperformanceCorrelations<T>,
    pub expiry: T,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OutperformanceIntegrationMethod {
    #[default]
    Auto,
    Margrabe,
    CompositeGaussLegendre {
        panels: usize,
        order: usize,
    },
    GaussHermite {
        order: usize,
    },
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OutperformanceValuation<T: Real = f64> {
    pub npv: T,
    pub standard_deviation: T,
    pub effective_forward_return_1: T,
    pub effective_forward_return_2: T,
    pub effective_vol_1: T,
    pub effective_vol_2: T,
    pub effective_correlation: T,
    pub discount_factor: T,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AnalyticOutperformanceOptionEngine {
    pub method: OutperformanceIntegrationMethod,
}

impl AnalyticOutperformanceOptionEngine {
    pub fn new(method: OutperformanceIntegrationMethod) -> Self {
        Self { method }
    }
    pub fn margrabe() -> Self {
        Self::new(OutperformanceIntegrationMethod::Margrabe)
    }
    pub fn gauss_legendre(panels: usize, order: usize) -> Self {
        Self::new(OutperformanceIntegrationMethod::CompositeGaussLegendre { panels, order })
    }
    pub fn gauss_hermite(order: usize) -> Self {
        Self::new(OutperformanceIntegrationMethod::GaussHermite { order })
    }

    pub fn price_dated_details<T: Real>(
        &self,
        option: &DatedOutperformanceOption<T>,
        as_of: Date,
        clock: &DayCounter,
        market: &OutperformanceDatedMarket<'_, T>,
    ) -> Result<OutperformanceValuation<T>> {
        TapeScope::rollback_on_err(|| {
            option.validate()?;
            req_pos(&[market.spot_1, market.spot_2], "spots > 0")?;
            validate_correlations(&market.correlations, option.fx_1, option.fx_2)?;
            let z = T::zero();
            if as_of > option.payment_date {
                return Ok(OutperformanceValuation {
                    npv: z,
                    standard_deviation: z,
                    effective_forward_return_1: z,
                    effective_forward_return_2: z,
                    effective_vol_1: z,
                    effective_vol_2: z,
                    effective_correlation: z,
                    discount_factor: z,
                });
            }
            let disc_d = CashflowDiscount::new(market.domestic_discount, clock, as_of)?;
            let df_pay = disc_d.at(option.payment_date)?;
            let one = T::one();
            let (df_exp_d, legs, tau) = if as_of >= option.expiry_date {
                let l = [
                    LegMarket(market.spot_1, one, one, z),
                    LegMarket(market.spot_2, one, one, z),
                ];
                (one, l, z)
            } else {
                let d_exp = option.expiry_date;
                let t = clock.year_fraction(as_of, d_exp, None, None);
                if !t.is_finite() || t <= 0.0 {
                    return Err(inv("non-positive time to expiry"));
                }
                let df_at = |c: &dyn YieldTermStructure<T>| {
                    CashflowDiscount::new(c, clock, as_of)?.at(d_exp)
                };
                let l0 = LegMarket(
                    market.spot_1,
                    df_at(market.asset_1_risk_free)?,
                    df_at(market.asset_1_dividend)?,
                    market.vol_1.annualized_vol(as_of, d_exp, t)?,
                );
                let l1 = LegMarket(
                    market.spot_2,
                    df_at(market.asset_2_risk_free)?,
                    df_at(market.asset_2_dividend)?,
                    market.vol_2.annualized_vol(as_of, d_exp, t)?,
                );
                (disc_d.at(d_exp)?, [l0, l1], T::from_f64(t))
            };
            self.price_from_inputs(option, df_pay, df_exp_d, &legs, market.correlations, tau)
        })
    }

    pub fn price_dated<T: Real>(
        &self,
        option: &DatedOutperformanceOption<T>,
        as_of: Date,
        clock: &DayCounter,
        market: &OutperformanceDatedMarket<'_, T>,
    ) -> Result<T> {
        Ok(self.price_dated_details(option, as_of, clock, market)?.npv)
    }

    pub fn price_scalar_details<T: Real>(
        &self,
        option: &DatedOutperformanceOption<T>,
        market: &OutperformanceScalarMarket<T>,
    ) -> Result<OutperformanceValuation<T>> {
        TapeScope::rollback_on_err(|| {
            option.validate()?;
            req_pos(&[market.spot_1, market.spot_2], "spots > 0")?;
            let r = [
                market.rate_dom,
                market.rate_1,
                market.rate_2,
                market.div_1,
                market.div_2,
            ];
            req_finite(&r, "rates finite")?;
            req_nonneg(
                &[market.vol_1, market.vol_2, market.expiry],
                "vols/expiry >= 0",
            )?;
            validate_correlations(&market.correlations, option.fx_1, option.fx_2)?;
            let tau = market.expiry;
            let df_d = (-market.rate_dom * tau).exp();
            let legs = [
                LegMarket(
                    market.spot_1,
                    (-market.rate_1 * tau).exp(),
                    (-market.div_1 * tau).exp(),
                    market.vol_1,
                ),
                LegMarket(
                    market.spot_2,
                    (-market.rate_2 * tau).exp(),
                    (-market.div_2 * tau).exp(),
                    market.vol_2,
                ),
            ];
            self.price_from_inputs(option, df_d, df_d, &legs, market.correlations, tau)
        })
    }

    pub fn price_scalar<T: Real>(
        &self,
        option: &DatedOutperformanceOption<T>,
        market: &OutperformanceScalarMarket<T>,
    ) -> Result<T> {
        Ok(self.price_scalar_details(option, market)?.npv)
    }

    fn price_from_inputs<T: Real>(
        &self,
        option: &DatedOutperformanceOption<T>,
        df_pay: T,
        df_exp_d: T,
        legs: &[LegMarket<T>; 2],
        corrs: OutperformanceCorrelations<T>,
        tau: T,
    ) -> Result<OutperformanceValuation<T>> {
        let leg1 = resolve_leg(&legs[0], option.initial_value_1, df_exp_d, option.fx_1, tau);
        let leg2 = resolve_leg(&legs[1], option.initial_value_2, df_exp_d, option.fx_2, tau);
        let cov_12 = corrs.rho_s1_s2 * legs[0].3 * legs[1].3
            + corrs.rho_s1_x2 * legs[0].3 * leg2.comp_fx_vol
            + corrs.rho_x1_s2 * leg1.comp_fx_vol * legs[1].3
            + corrs.rho_x1_x2 * leg1.comp_fx_vol * leg2.comp_fx_vol;

        let raw_rho = match (leg1.is_composite, leg2.is_composite) {
            (false, false) => Some(corrs.rho_s1_s2),
            (true, false) if leg1.eff_vol.val() > ZERO_VAR_TOL => Some(
                (corrs.rho_s1_s2 * legs[0].3 + corrs.rho_x1_s2 * leg1.comp_fx_vol) / leg1.eff_vol,
            ),
            (false, true) if leg2.eff_vol.val() > ZERO_VAR_TOL => Some(
                (corrs.rho_s1_s2 * legs[1].3 + corrs.rho_s1_x2 * leg2.comp_fx_vol) / leg2.eff_vol,
            ),
            (true, true) if (leg1.eff_vol * leg2.eff_vol).val() > ZERO_VAR_TOL => {
                Some(cov_12 / (leg1.eff_vol * leg2.eff_vol))
            }
            _ => None,
        };
        let eff_rho = match raw_rho {
            None => T::zero(),
            Some(raw) => {
                if raw.val().abs() > 1.0 + 1e-8 {
                    return Err(noarb("effective corr outside [-1, 1]"));
                }
                if raw.val().abs() > 1.0 && !raw.has_nonzero_derivative_lanes() {
                    T::from_f64(raw.val().signum())
                } else {
                    raw
                }
            }
        };

        let rel_var_rate = if leg1.is_composite || leg2.is_composite {
            let raw = leg1.eff_var_rate + leg2.eff_var_rate - cov_12 * 2.0;
            if raw.val() < 0.0 && raw.val() > -1e-13 && !raw.has_nonzero_derivative_lanes() {
                T::zero()
            } else {
                raw
            }
        } else {
            (leg1.eff_vol - leg2.eff_vol) * (leg1.eff_vol - leg2.eff_vol)
                + leg1.eff_vol * leg2.eff_vol * (T::one() - eff_rho) * 2.0
        };
        let var_rel = rel_var_rate * tau;
        let std_dev = safe_sqrt(var_rel);
        let live = tau.val() > 0.0;
        let st = if live { tau.sqrt() } else { T::zero() };
        let (eff_v1, eff_v2) = if live {
            (leg1.eff_vol, leg2.eff_vol)
        } else {
            (T::zero(), T::zero())
        };
        let norm = NormalizedOutperformance {
            is_call: option.option_type.is_call(),
            f1: leg1.fwd_return,
            f2: leg2.fwd_return,
            k: option.strike_return,
            s1: leg1.eff_vol * st,
            s2: leg2.eff_vol * st,
            rho: eff_rho,
            var_rel,
            b_in: option.knock_in_price.map(|b| b / option.initial_value_2),
            b_out: option.knock_out_price.map(|b| b / option.initial_value_2),
            active_zero_tau: !live && tau.has_nonzero_derivative_lanes(),
        };
        let npv = df_pay * option.notional * price_normalized_outperformance(&norm, self.method)?;
        req_num(&[npv, std_dev, eff_rho])?;
        Ok(OutperformanceValuation {
            npv,
            standard_deviation: std_dev,
            effective_forward_return_1: leg1.fwd_return,
            effective_forward_return_2: leg2.fwd_return,
            effective_vol_1: eff_v1,
            effective_vol_2: eff_v2,
            effective_correlation: eff_rho,
            discount_factor: df_pay,
        })
    }
}

/// `(spot, p_r, p_q, vol_s)` per leg.
struct LegMarket<T: Real>(T, T, T, T);

struct EffectiveLeg<T: Real> {
    fwd_return: T,
    eff_vol: T,
    eff_var_rate: T,
    comp_fx_vol: T,
    is_composite: bool,
}

#[derive(Clone, Copy)]
struct NormalizedOutperformance<T: Real> {
    is_call: bool,
    f1: T,
    f2: T,
    k: T,
    s1: T,
    s2: T,
    rho: T,
    var_rel: T,
    b_in: Option<T>,
    b_out: Option<T>,
    active_zero_tau: bool,
}

fn resolve_leg<T: Real>(
    l: &LegMarket<T>,
    initial: T,
    df_exp_d: T,
    fx: OutperformanceFxAdjustment<T>,
    tau: T,
) -> EffectiveLeg<T> {
    let LegMarket(spot, p_r, p_q, vol_s) = *l;
    if let OutperformanceFxAdjustment::Composite {
        fx_spot,
        fx_vol,
        rho_asset_fx,
        initial_value_in_foreign_ccy,
    } = fx
    {
        let num = if initial_value_in_foreign_ccy {
            spot
        } else {
            spot * fx_spot
        };
        let fwd_return = (num * (p_q / df_exp_d)) / initial;
        let var_rate =
            (vol_s - fx_vol) * (vol_s - fx_vol) + vol_s * fx_vol * (T::one() + rho_asset_fx) * 2.0;
        let eff_vol = if fx_vol.val() == 0.0 && !fx_vol.has_nonzero_derivative_lanes() {
            vol_s
        } else if vol_s.val() == 0.0 && !vol_s.has_nonzero_derivative_lanes() {
            fx_vol
        } else {
            safe_sqrt(var_rate)
        };
        return EffectiveLeg {
            fwd_return,
            eff_vol,
            eff_var_rate: var_rate,
            comp_fx_vol: fx_vol,
            is_composite: true,
        };
    }
    let base_fwd = spot * (p_q / p_r);
    let fwd_return = match fx {
        OutperformanceFxAdjustment::None => base_fwd / initial,
        OutperformanceFxAdjustment::StaticInitialConversion { fx_spot } => {
            base_fwd / (initial * fx_spot)
        }
        OutperformanceFxAdjustment::Quanto {
            fx_spot,
            fx_vol,
            rho_asset_fx,
            scale_initial_by_fx_spot,
        } => {
            let eff_i = if scale_initial_by_fx_spot {
                initial * fx_spot
            } else {
                initial
            };
            (base_fwd * (-rho_asset_fx * vol_s * fx_vol * tau).exp()) / eff_i
        }
        OutperformanceFxAdjustment::Composite { .. } => unreachable!(),
    };
    EffectiveLeg {
        fwd_return,
        eff_vol: vol_s,
        eff_var_rate: vol_s * vol_s,
        comp_fx_vol: T::zero(),
        is_composite: false,
    }
}

fn validate_correlations<T: Real>(
    corrs: &OutperformanceCorrelations<T>,
    fx_1: OutperformanceFxAdjustment<T>,
    fx_2: OutperformanceFxAdjustment<T>,
) -> Result<()> {
    let entries = [
        corrs.rho_s1_s2,
        corrs.rho_s1_x2,
        corrs.rho_x1_s2,
        corrs.rho_x1_x2,
    ];
    req_finite(&entries, "correlation entries finite")?;
    if entries.iter().any(|c| c.val().abs() > 1.0) {
        return Err(noarb("correlations must lie in [-1, 1]"));
    }
    let comp = |fx: OutperformanceFxAdjustment<T>| match fx {
        OutperformanceFxAdjustment::Composite { rho_asset_fx, .. } => Some(rho_asset_fx.val()),
        _ => None,
    };
    let (c1, c2) = (comp(fx_1), comp(fx_2));
    let r12 = corrs.rho_s1_s2.val();
    let r1x1 = c1.unwrap_or(0.0);
    let r2x1 = c1.map_or(0.0, |_| corrs.rho_x1_s2.val());
    let r1x2 = c2.map_or(0.0, |_| corrs.rho_s1_x2.val());
    let r2x2 = c2.unwrap_or(0.0);
    let rx1x2 = c1.and(c2).map_or(0.0, |_| corrs.rho_x1_x2.val());
    let m = Matrix4::new(
        1.0, r12, r1x1, r1x2, r12, 1.0, r2x1, r2x2, r1x1, r2x1, 1.0, rx1x2, r1x2, r2x2, rx1x2, 1.0,
    );
    let min_eig = m.symmetric_eigenvalues().min();
    (min_eig.is_finite() && min_eig >= -PSD_EIG_TOL)
        .then_some(())
        .ok_or(noarb("factor correlation matrix is not PSD"))
}

// =============================================================================
// 4. Core Normalized Outperformance Pricing & Exact Quadrature / Limit Engines
// =============================================================================

fn barrier_z_bounds<T: Real>(
    p: &NormalizedOutperformance<T>,
    half_v2: T,
) -> Result<(Option<T>, Option<T>)> {
    let z_lo = p.b_in.map(|bi| ((bi / p.f2).ln() + half_v2) / p.s2);
    let z_hi = p.b_out.map(|bo| ((bo / p.f2).ln() + half_v2) / p.s2);
    if let (Some(lo), Some(hi)) = (z_lo, z_hi)
        && lo.val() >= hi.val()
    {
        return Err(inv("knock_in_price must be < knock_out_price"));
    }
    Ok((z_lo, z_hi))
}

fn check_det_barriers<T: Real>(
    f2: T,
    b_in: Option<T>,
    b_out: Option<T>,
    extra_active: bool,
) -> Result<bool> {
    for (barrier, is_lower) in [(b_in, true), (b_out, false)] {
        if let Some(b) = barrier {
            let active = extra_active
                || f2.has_nonzero_derivative_lanes()
                || b.has_nonzero_derivative_lanes();
            if (f2.val() - b.val()).abs() <= 1e-12 && active {
                return Err(ErrKind::DeterministicKink);
            }
            if (is_lower && f2.val() < b.val()) || (!is_lower && f2.val() > b.val()) {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

fn eval_deterministic<T: Real>(
    p: &NormalizedOutperformance<T>,
    active_zero_var: bool,
) -> Result<T> {
    let active = active_zero_var || p.active_zero_tau;
    if !check_det_barriers(p.f2, p.b_in, p.b_out, active)? {
        return Ok(T::zero());
    }
    let diff = p.f1 - p.f2 - p.k;
    if diff.val().abs() <= 1e-12 && (active || diff.has_nonzero_derivative_lanes()) {
        return Err(ErrKind::DeterministicKink);
    }
    Ok(if p.is_call {
        diff.max_val(T::zero())
    } else {
        (-diff).max_val(T::zero())
    })
}

fn margrabe_undiscounted<T: Real>(p: &NormalizedOutperformance<T>) -> Result<T> {
    if p.var_rel.val() <= ZERO_VAR_TOL {
        return eval_deterministic(p, p.var_rel.has_nonzero_derivative_lanes());
    }
    Ok(black76_undiscounted(
        p.f1,
        p.f2,
        p.var_rel.sqrt(),
        T::one(),
        p.is_call,
    ))
}

fn price_normalized_outperformance<T: Real>(
    p: &NormalizedOutperformance<T>,
    method: OutperformanceIntegrationMethod,
) -> Result<T> {
    use OutperformanceIntegrationMethod as M;
    let has_barrier = p.b_in.is_some() || p.b_out.is_some();
    match method {
        M::Margrabe => {
            if has_barrier || p.k.val().abs() > 1e-15 || p.k.has_nonzero_derivative_lanes() {
                return Err(inv("Margrabe requires k == 0 and no barriers"));
            }
            return margrabe_undiscounted(p);
        }
        M::CompositeGaussLegendre { panels, order } if panels == 0 || order < 4 => {
            return Err(inv("CompositeGaussLegendre needs panels>=1, order>=4"));
        }
        M::GaussHermite { order } if order < 4 => {
            return Err(inv("GaussHermite requires order >= 4"));
        }
        M::Auto if !has_barrier && p.k.val() == 0.0 && !p.k.has_nonzero_derivative_lanes() => {
            return margrabe_undiscounted(p);
        }
        _ => {}
    }

    if p.s1.val() <= 1e-15 && p.s2.val() <= 1e-15 {
        let act = p.s1.has_nonzero_derivative_lanes() || p.s2.has_nonzero_derivative_lanes();
        return eval_deterministic(p, act);
    }
    let one_minus_rho2 = (T::one() - p.rho) * (T::one() + p.rho);
    if p.s2.val() <= 1e-14 {
        if !check_det_barriers(p.f2, p.b_in, p.b_out, p.s2.has_nonzero_derivative_lanes())? {
            return Ok(T::zero());
        }
        if !p.s2.has_nonzero_derivative_lanes() {
            let h = p.f2 + p.k;
            return Ok(if h.val() <= 0.0 {
                if p.is_call { p.f1 - h } else { T::zero() }
            } else {
                black76_undiscounted(p.f1, h, p.s1, T::one(), p.is_call)
            });
        }
        if one_minus_rho2.val() <= ONE_MINUS_RHO2_TOL {
            if p.rho.has_nonzero_derivative_lanes() {
                return Err(ErrKind::DeterministicKink);
            }
            let swapped = NormalizedOutperformance {
                is_call: !p.is_call,
                f1: p.f2,
                f2: p.f1,
                k: -p.k,
                s1: p.s2,
                s2: p.s1,
                b_in: None,
                b_out: None,
                ..*p
            };
            return price_comonotonic(&swapped);
        }
        let unbounded = NormalizedOutperformance {
            b_in: None,
            b_out: None,
            ..*p
        };
        return integrate_conditional(&unbounded, method);
    }
    if p.s1.val() <= 1e-14 {
        if !has_barrier && one_minus_rho2.val() > ONE_MINUS_RHO2_TOL {
            let swapped = NormalizedOutperformance {
                is_call: !p.is_call,
                f1: p.f2,
                f2: p.f1,
                k: -p.k,
                s1: p.s2,
                s2: p.s1,
                b_in: None,
                b_out: None,
                ..*p
            };
            return integrate_conditional(&swapped, method);
        }
        if p.s1.has_nonzero_derivative_lanes() && one_minus_rho2.val() <= ONE_MINUS_RHO2_TOL {
            if p.rho.has_nonzero_derivative_lanes() {
                return Err(ErrKind::DeterministicKink);
            }
            return price_comonotonic(p);
        }
        return price_zero_vol1_truncated(p);
    }
    if one_minus_rho2.val() <= ONE_MINUS_RHO2_TOL {
        if p.rho.has_nonzero_derivative_lanes() {
            return Err(ErrKind::DeterministicKink);
        }
        return price_comonotonic(p);
    }
    integrate_conditional(p, method)
}

fn price_zero_vol1_truncated<T: Real>(p: &NormalizedOutperformance<T>) -> Result<T> {
    let half_v2 = p.s2 * p.s2 * 0.5;
    let (z_lo, z_hi) = barrier_z_bounds(p, half_v2)?;
    let k2 = p.f1 - p.k;
    let (active_lo, active_hi) = if k2.val() <= 0.0 {
        if p.is_call {
            return Ok(T::zero());
        }
        (z_lo, z_hi)
    } else {
        let z_star = ((k2 / p.f2).ln() + half_v2) / p.s2;
        if p.is_call {
            (z_lo, Some(z_hi.map_or(z_star, |h| h.min_val(z_star))))
        } else {
            (Some(z_lo.map_or(z_star, |l| l.max_val(z_star))), z_hi)
        }
    };
    if let (Some(l), Some(h)) = (active_lo, active_hi)
        && l.val() >= h.val()
    {
        return Ok(T::zero());
    }
    Ok(closed_form_interval(p, p.rho * p.s1, active_lo, active_hi))
}

fn closed_form_interval<T: Real>(
    p: &NormalizedOutperformance<T>,
    a1: T,
    u: Option<T>,
    v: Option<T>,
) -> T {
    let cdf_diff = |shift: T| {
        v.map_or_else(T::one, |hi| (hi - shift).norm_cdf())
            - u.map_or_else(T::zero, |lo| (lo - shift).norm_cdf())
    };
    let val = p.f1 * cdf_diff(a1) - p.f2 * cdf_diff(p.s2) - p.k * cdf_diff(T::zero());
    if p.is_call { val } else { -val }
}

/// Finds all real roots (0, 1, or 2) of $A e^{\alpha z} - B e^{\beta z} - k = 0$ ($A, B, \beta > 0$).
fn find_exp_diff_roots(a: f64, alpha: f64, b: f64, beta: f64, k: f64) -> Vec<f64> {
    if (alpha - beta).abs() <= 1e-14 {
        let diff = a - b;
        return if diff.abs() > 1e-30 && (k / diff) > 0.0 {
            vec![(k / diff).ln() / beta]
        } else {
            Vec::new()
        };
    }
    if k == 0.0 {
        return vec![(b / a).ln() / (alpha - beta)];
    }
    let eval = |z: f64| {
        a * (alpha * z).clamp(-700.0, 700.0).exp() - b * (beta * z).clamp(-700.0, 700.0).exp() - k
    };
    let bracket_side = |anchor: f64, dir: f64, sign: f64| -> Option<f64> {
        let mut span = 1.0;
        while span < 512.0 {
            let x = anchor + dir * span;
            if eval(x) * sign >= 0.0 {
                let (lo, hi) = if dir < 0.0 { (x, anchor) } else { (anchor, x) };
                return brent_solve(eval, lo, hi, 1e-14, 128).ok();
            }
            span *= 2.0;
        }
        None
    };
    if alpha <= 0.0 {
        if alpha < 0.0 || a > k {
            let f0 = eval(0.0);
            if f0 == 0.0 {
                return vec![0.0];
            }
            let r = if f0 > 0.0 {
                bracket_side(0.0, 1.0, -1.0)
            } else {
                bracket_side(0.0, -1.0, 1.0)
            };
            return r.into_iter().collect();
        }
        return Vec::new();
    }
    let z_c = ((beta * b) / (alpha * a)).ln() / (alpha - beta);
    let f_c = eval(z_c);
    let s = if alpha > beta { 1.0 } else { -1.0 };
    let mut roots = Vec::with_capacity(2);
    if f_c * s < 0.0 {
        if (-k) * s > 0.0
            && let Some(r) = bracket_side(z_c, -1.0, s)
        {
            roots.push(r);
        }
        if let Some(r) = bracket_side(z_c, 1.0, s) {
            roots.push(r);
        }
    }
    roots.sort_by(f64::total_cmp);
    roots
}

/// Exact root-split closed-form $\Phi$ pricing at $|\rho| = 1$ with IFT root lifting for `Dual`/`Dual2`.
fn price_comonotonic<T: Real>(p: &NormalizedOutperformance<T>) -> Result<T> {
    let (half_v1, half_v2, a1) = (p.s1 * p.s1 * 0.5, p.s2 * p.s2 * 0.5, p.rho * p.s1);
    let (z_lo, z_hi) = barrier_z_bounds(p, half_v2)?;
    let (a_val, b_val) = (
        p.f1.val() * (-half_v1.val()).exp(),
        p.f2.val() * (-half_v2.val()).exp(),
    );
    let lift_root = |z_star: f64| -> T {
        let z0 = T::from_f64(z_star);
        let t1 = p.f1 * (a1 * z0 - half_v1).exp();
        let t2 = p.f2 * (p.s2 * z0 - half_v2).exp();
        let f_z = a1 * t1 - p.s2 * t2;
        if f_z.val().abs() <= 1e-14 {
            return z0;
        }
        let f_zz = a1.val().powi(2) * t1.val() - p.s2.val().powi(2) * t2.val();
        let resid =
            |z: T| p.f1 * (a1 * z - half_v1).exp() - p.f2 * (p.s2 * z - half_v2).exp() - p.k;
        ift_lift_1d(z_star, resid, f_z, f_zz)
    };
    let mut knots: Vec<Option<T>> = vec![z_lo];
    for r in find_exp_diff_roots(a_val, a1.val(), b_val, p.s2.val(), p.k.val()) {
        if z_lo.is_none_or(|lo| r > lo.val() + 1e-13) && z_hi.is_none_or(|hi| r < hi.val() - 1e-13)
        {
            knots.push(Some(lift_root(r)));
        }
    }
    knots.push(z_hi);

    let mut total = T::zero();
    for pair in knots.windows(2) {
        let (u, v) = (pair[0], pair[1]);
        let z_mid = match (u, v) {
            (Some(lo), Some(hi)) => 0.5 * (lo.val() + hi.val()),
            (Some(lo), None) => lo.val() + 1.0,
            (None, Some(hi)) => hi.val() - 1.0,
            (None, None) => 0.0,
        };
        let f_mid = a_val * (a1.val() * z_mid).clamp(-700.0, 700.0).exp()
            - b_val * (p.s2.val() * z_mid).clamp(-700.0, 700.0).exp()
            - p.k.val();
        if (p.is_call && f_mid > 0.0) || (!p.is_call && f_mid < 0.0) {
            total += closed_form_interval(p, a1, u, v);
        }
    }
    Ok(total)
}

fn integrate_conditional<T: Real>(
    p: &NormalizedOutperformance<T>,
    method: OutperformanceIntegrationMethod,
) -> Result<T> {
    let s1_cond = p.s1 * ((T::one() - p.rho) * (T::one() + p.rho)).sqrt();
    let (half_rho2_v1, half_v2) = (p.rho * p.rho * p.s1 * p.s1 * 0.5, p.s2 * p.s2 * 0.5);
    let cond_payoff = |z: T| -> T {
        let h = p.f2 * (p.s2 * z - half_v2).exp() + p.k;
        let f1_cond = p.f1 * (p.rho * p.s1 * z - half_rho2_v1).exp();
        if h.val() <= 1e-100 * f1_cond.val().max(1.0) {
            if p.is_call { f1_cond - h } else { T::zero() }
        } else {
            black76_undiscounted(f1_cond, h, s1_cond, T::one(), p.is_call)
        }
    };

    let has_barrier = p.b_in.is_some() || p.b_out.is_some();
    if let OutperformanceIntegrationMethod::GaussHermite { order } = method
        && !has_barrier
    {
        let rule = probabilist_gauss_hermite(order).map_err(|_| inv("GaussHermite failed"))?;
        let mut acc = T::zero();
        for (&zi, &wi) in rule.nodes().iter().zip(rule.weights()) {
            acc += cond_payoff(T::from_f64(zi)) * wi;
        }
        return Ok(acc);
    }

    let (base_panels, order) = match method {
        OutperformanceIntegrationMethod::CompositeGaussLegendre { panels, order } => {
            (panels, order)
        }
        _ => (16, 32),
    };
    let (z_lo_opt, z_hi_opt) = barrier_z_bounds(p, half_v2)?;
    let s_shift = p.s1.val().max(p.s2.val()).clamp(0.0, 8.0);
    let lo_cap = z_hi_opt.map_or(-12.0, |hi| (-12.0_f64).min(hi.val() - 12.0));
    let hi_cap = z_lo_opt.map_or(12.0 + s_shift, |lo| (12.0 + s_shift).max(lo.val() + 12.0));
    let (a, b) = (
        z_lo_opt.unwrap_or_else(|| T::from_f64(lo_cap)),
        z_hi_opt.unwrap_or_else(|| T::from_f64(hi_cap)),
    );
    let (a_val, b_val) = (a.val(), b.val());
    let span = b_val - a_val;
    if !span.is_finite() || span <= 0.0 {
        return Ok(T::zero());
    }

    let margin = 1e-4 * span;
    let mut interior = Vec::with_capacity(base_panels + 16);
    let mut push_knot = |knot: f64| {
        if knot.is_finite() && knot > a_val + margin && knot < b_val - margin {
            interior.push(knot);
        }
    };
    for idx in 1..base_panels {
        push_knot(a_val + span * (idx as f64 / base_panels as f64));
    }
    if p.s2.val() > 1e-14 {
        let a_c = p.f1.val() * (-half_rho2_v1.val()).exp();
        let b_c = p.f2.val() * (-half_v2.val()).exp();
        let width = (s1_cond.val() / (p.s2.val() - p.rho.val() * p.s1.val()).abs().max(0.05))
            .clamp(1e-4, 1.0);
        for r in find_exp_diff_roots(a_c, p.rho.val() * p.s1.val(), b_c, p.s2.val(), p.k.val()) {
            for &m in &[-12.0, -4.0, -1.0, 0.0, 1.0, 4.0, 12.0] {
                push_knot(r + m * width);
            }
        }
        if p.k.val() < 0.0 {
            push_knot(((-p.k.val() / p.f2.val()).ln() + half_v2.val()) / p.s2.val());
        }
    }
    interior.sort_by(f64::total_cmp);
    interior.dedup_by(|x, y| (*x - *y).abs() <= 1e-6 * span.max(1.0));

    let rule = gauss_legendre(order);
    let (nodes, weights) = (rule.nodes(), rule.weights());
    let mut total = T::zero();
    for idx in 0..=interior.len() {
        let p_lo = idx.checked_sub(1).map_or(a, |j| T::from_f64(interior[j]));
        let p_hi = interior.get(idx).map_or(b, |&v| T::from_f64(v));
        let (mid, half) = ((p_lo + p_hi) * 0.5, (p_hi - p_lo) * 0.5);
        let active_z = mid.has_nonzero_derivative_lanes() || half.has_nonzero_derivative_lanes();
        let mut panel_sum = T::zero();
        for (&xi, &wi) in nodes.iter().zip(weights) {
            let z = mid + half * xi;
            let phi_z = if active_z {
                z.norm_pdf()
            } else {
                T::from_f64(z.val().norm_pdf())
            };
            panel_sum += cond_payoff(z) * phi_z * wi;
        }
        total += half * panel_sum;
    }
    Ok(total)
}
