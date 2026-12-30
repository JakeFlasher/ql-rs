use ql_ad::{Real, TapeScope};
use ql_math::{sample_moments::AntitheticMean, scaled_math::forward_gap};
use ql_mc::PhiloxRng;
use thiserror::Error;

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum FxTarfError {
    #[error("invalid FX TARF input: {0}")]
    InvalidInput(&'static str),
    #[error("non-finite FX TARF output")]
    NonFiniteOutput,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum FxTarfCapConvention {
    ExactCap,
    FullCouponAtKnockOut,
}
#[derive(Clone, Debug)]
pub struct FxTarfSpec<T: Real> {
    pub notional: T,
    pub spot: T,
    pub strike: T,
    pub r_dom: T,
    pub r_for: T,
    pub vol: T,
    pub fixing_times: Vec<f64>,
    pub target_profit: T,
    pub downside_leverage: T,
    pub is_exporter_call: bool,
    pub cap_convention: FxTarfCapConvention,
    /// Width in FX price units. Zero selects the exact payoff and inclusive target.
    pub smoothing_eps: f64,
}
#[derive(Copy, Clone, Debug)]
pub struct FxTarfValuation<T: Real> {
    pub npv: T,
    pub expected_knockout_time: T,
    pub expected_accumulated_profit: T,
}

// TwoSum preserves the rounding residual even when the new gain exceeds
// the previous balance. Compare the corrected post-credit cash total.
#[inline]
pub(crate) fn accrue_gain<T: Real>(accrued: &mut T, rounding: &mut f64, gain: T) -> f64 {
    let prior = accrued.val();
    *accrued += gain;
    let sum = accrued.val();
    if sum.is_finite() {
        let inc = sum - prior;
        *rounding += (prior - (sum - inc)) + (gain.val() - inc);
    }
    sum + *rounding
}

struct FxStep<T: Real> {
    dt: f64,
    sqrt_dt: f64,
    drift: T,
    df: T,
}

fn fx_steps<T: Real>(times: &[f64], rd: T, rf: T, vol: T) -> Vec<FxStep<T>> {
    let drift = rd - rf - vol * vol * 0.5;
    let mut prev = 0.;
    times
        .iter()
        .map(|&time| {
            let dt = (time - prev).max(0.);
            prev = time;
            FxStep {
                dt,
                sqrt_dt: dt.sqrt(),
                drift: drift * T::from_f64(dt),
                df: (-rd * T::from_f64(time)).exp(),
            }
        })
        .collect()
}

impl<T: Real> FxStep<T> {
    // Keep the cumulative log return to resolve small changes around
    // either a strike or a barrier, including several tiny steps in a row.
    fn advance(&self, spot: T, growth: &mut T, vol: T, z: f64) -> impl Fn(T) -> T {
        *growth += self.drift + vol * T::from_f64(self.sqrt_dt * z);
        let change = *growth;
        let level = crate::black_delta::forward_level(spot, change);
        move |k| forward_gap(spot, k, change, level)
    }
}

// These engines accumulate paths in draw order, including a final singleton.
fn path_mean<T: Real>(mean: AntitheticMean<T>) -> T {
    mean.finish_with_reciprocal().unwrap_or_else(|_| T::zero())
}

/// Checked AD-compatible Monte Carlo FX TARF pricer with tape rollback on error.
pub fn try_price_fx_tarf_mc_ad<T: Real>(
    spec: &FxTarfSpec<T>,
    n_paths: usize,
    seed: u64,
) -> Result<FxTarfValuation<T>, FxTarfError> {
    TapeScope::rollback_on_err(|| {
        if n_paths == 0 {
            return Err(FxTarfError::InvalidInput("n_paths must be positive"));
        }
        if [
            spec.notional,
            spec.spot,
            spec.strike,
            spec.r_dom,
            spec.r_for,
            spec.vol,
            spec.target_profit,
            spec.downside_leverage,
        ]
        .iter()
        .any(|x| !x.all_lanes_finite())
        {
            return Err(FxTarfError::InvalidInput(
                "TARF parameters must have finite AD lanes",
            ));
        }
        if !spec.smoothing_eps.is_finite() || spec.smoothing_eps < 0.0 {
            return Err(FxTarfError::InvalidInput(
                "smoothing_eps must be finite and non-negative",
            ));
        }
        if spec.notional.val() < 0.0
            || spec.spot.val() <= 0.0
            || spec.strike.val() <= 0.0
            || spec.target_profit.val() <= 0.0
            || spec.vol.val() < 0.0
            || spec.downside_leverage.val() < 0.0
        {
            return Err(FxTarfError::InvalidInput(
                "TARF requires positive spot/strike/target_profit and non-negative notional/vol/leverage",
            ));
        }
        if spec.fixing_times.is_empty()
            || spec
                .fixing_times
                .iter()
                .any(|&t| !t.is_finite() || t <= 0.0)
            || spec.fixing_times.windows(2).any(|w| w[1] <= w[0])
        {
            return Err(FxTarfError::InvalidInput(
                "fixing_times must be non-empty, finite, positive, and strictly increasing",
            ));
        }
        let val = price_fx_tarf_mc_ad(spec, n_paths, seed);
        if ![
            val.npv,
            val.expected_knockout_time,
            val.expected_accumulated_profit,
        ]
        .iter()
        .all(|x| x.all_lanes_finite())
        {
            return Err(FxTarfError::NonFiniteOutput);
        }
        Ok(val)
    })
}

pub fn price_fx_tarf_mc_ad<T: Real>(
    spec: &FxTarfSpec<T>,
    n_paths: usize,
    seed: u64,
) -> FxTarfValuation<T> {
    if spec.fixing_times.is_empty() || n_paths == 0 {
        return FxTarfValuation {
            npv: T::zero(),
            expected_knockout_time: T::zero(),
            expected_accumulated_profit: T::zero(),
        };
    }
    let rng = PhiloxRng::new(seed);
    let exact = spec.smoothing_eps == 0.;
    let eps = T::from_f64(if spec.smoothing_eps >= 0. {
        spec.smoothing_eps
    } else {
        1e-6
    });
    // Cancellation-free C^\infty softplus w * ln(1 + exp(u / w)) and its exact
    // derivative sigmoid 1 / (1 + exp(-u / w)), with exponential tail decay and
    // 6x smaller third-derivative curvature than algebraic sqrt smoothing.
    let softplus = |u: T| {
        let t = u / eps;
        if t.val() >= 0.0 {
            u + eps * (-t).exp().ln_1p()
        } else {
            eps * t.exp().ln_1p()
        }
    };
    let sigmoid = |u: T| {
        let t = u / eps;
        if t.val() >= 0.0 {
            T::one() / (T::one() + (-t).exp())
        } else {
            let e = t.exp();
            e / (T::one() + e)
        }
    };
    let eta = T::from_f64(if spec.is_exporter_call { 1. } else { -1. });
    let steps = fx_steps(&spec.fixing_times, spec.r_dom, spec.r_for, spec.vol);
    let mut pv = AntitheticMean::new(false);
    let mut kt = AntitheticMean::new(false);
    let mut ap = AntitheticMean::new(false);
    for p in 0..n_paths {
        let sign = if p % 2 == 0 { 1.0 } else { -1.0 };
        let pair = (p / 2) as u64;
        let mut growth = T::zero();
        let mut acc_raw = T::zero();
        let mut rounding = 0.;
        let mut acc_capped = T::zero();
        let mut path_pv = T::zero();
        let mut knocked = T::zero();
        for (m, step) in steps.iter().enumerate() {
            let z = rng.normal4(pair, m as u32)[0] * sign;
            let gap = step.advance(spec.spot, &mut growth, spec.vol, z);
            let x = eta * gap(spec.strike);
            let room = spec.target_profit - (acc_raw + rounding);
            let (gain, loss, alive) = if exact {
                (x.max_val(T::zero()), (-x).max_val(T::zero()), T::one())
            } else {
                (softplus(x), softplus(-x), sigmoid(room))
            };
            let redeemed =
                exact && accrue_gain(&mut acc_raw, &mut rounding, gain) >= spec.target_profit.val();
            let capped = match spec.cap_convention {
                FxTarfCapConvention::ExactCap if redeemed => gain.min_val(room),
                FxTarfCapConvention::ExactCap if exact => gain,
                // In the linear tail, subtracting two large room values can lose the gain.
                FxTarfCapConvention::ExactCap if room.val() - gain.val() > 40. * eps.val() => gain,
                // Evaluate the log ratio directly when the gain is small.
                FxTarfCapConvention::ExactCap if gain.val() <= eps.val() => {
                    eps * (sigmoid(room - gain) * (gain / eps).exp_m1()).ln_1p()
                }
                FxTarfCapConvention::ExactCap => softplus(room) - softplus(room - gain),
                FxTarfCapConvention::FullCouponAtKnockOut => alive * gain,
            };
            let cf = spec.notional * step.df * (capped - alive * spec.downside_leverage * loss);
            path_pv += cf;
            acc_capped += capped;
            knocked += alive * T::from_f64(step.dt);
            if redeemed {
                break;
            }
            if !exact {
                acc_raw += gain;
            }
        }
        pv.push(path_pv);
        kt.push(knocked);
        ap.push(acc_capped);
    }
    FxTarfValuation {
        npv: path_mean(pv),
        expected_knockout_time: path_mean(kt),
        expected_accumulated_profit: path_mean(ap),
    }
}

#[derive(Clone, Debug)]
pub struct WystupFxStructuredProductSpec<T: Real = f64> {
    pub spot: T,
    pub accumulator_strike: T,
    pub knockout_barrier: T,
    pub downside_gearing: T,
    pub domestic_rate: T,
    pub foreign_rate: T,
    pub volatility: T,
    pub fixing_times: Vec<T>,
    pub guaranteed_fixings: usize,
    pub dcd_conversion_strike: T,
    pub dcd_tenor: T,
}
#[derive(Copy, Clone, Debug)]
pub struct WystupFxStructuredProductReport<T: Real = f64> {
    pub bgk_shifted_barrier: T,
    pub guaranteed_period_npv: T,
    pub ko_protected_strip_npv: T,
    pub total_accumulator_npv: T,
    pub unbarriered_strip_npv: T,
    pub fair_zero_cost_accumulator_strike: T,
    /// Discounted premium per unit of conversion strike, as a fraction.
    pub dcd_embedded_put_premium_pct: T,
    pub dcd_enhanced_yield_rate: T,
    /// Annualized simple yield pickup in basis points.
    pub dcd_yield_pickup_bps: T,
}
struct AccumulatorStrip<'a, T: Real> {
    spec: &'a WystupFxStructuredProductSpec<T>,
    barrier: T,
    is_up: bool,
    smiles: Vec<crate::FxVannaVolgaSmile<T>>,
}
impl<'a, T: Real> AccumulatorStrip<'a, T> {
    fn new(s: &'a WystupFxStructuredProductSpec<T>) -> Self {
        let m = s.fixing_times.len();
        let dt = s.fixing_times.last().copied().unwrap_or(T::one()) / m as f64;
        let beta = T::from_f64(0.5825971579390107);
        let is_up = s.knockout_barrier.val() >= s.spot.val();
        let dir = if is_up { T::one() } else { -T::one() };
        let be = s.knockout_barrier * (dir * beta * s.volatility * dt.sqrt()).exp();
        let smiles: Vec<crate::FxVannaVolgaSmile<T>> = s
            .fixing_times
            .iter()
            .skip(s.guaranteed_fixings)
            .map(|&t| {
                crate::FxVannaVolgaSmile::new(
                    s.spot,
                    s.domestic_rate,
                    s.foreign_rate,
                    t,
                    crate::FxSmileQuote {
                        atm_vol: s.volatility,
                        rr_25d: T::zero(),
                        bf_25d: T::zero(),
                    },
                )
            })
            .collect();
        Self {
            spec: s,
            barrier: be,
            is_up,
            smiles,
        }
    }
    fn unbarriered_fixing(&self, strike: T, t: T) -> T {
        let s = self.spec;
        let price = |is_call| {
            crate::garman_kohlhagen_price(
                s.spot,
                strike,
                s.volatility,
                t,
                s.domestic_rate,
                s.foreign_rate,
                is_call,
            )
        };
        price(true) - s.downside_gearing * price(false)
    }

    fn guaranteed_and_total(&self, strike: T) -> (T, T) {
        let s = self.spec;
        let mut guaranteed = T::zero();
        for &t in s.fixing_times.iter().take(s.guaranteed_fixings) {
            guaranteed += self.unbarriered_fixing(strike, t);
        }
        let mut total = guaranteed;
        for smile in &self.smiles {
            let price =
                |is_call| smile.price_knock_out_barrier(strike, self.barrier, self.is_up, is_call);
            total += price(true) - s.downside_gearing * price(false);
        }
        (guaranteed, total)
    }

    fn value(&self, strike: T) -> T {
        self.guaranteed_and_total(strike).1
    }
}
impl<T: Real> WystupFxStructuredProductSpec<T> {
    fn primal<U: Real>(&self) -> WystupFxStructuredProductSpec<U> {
        WystupFxStructuredProductSpec {
            spot: U::from_f64(self.spot.val()),
            accumulator_strike: U::from_f64(self.accumulator_strike.val()),
            knockout_barrier: U::from_f64(self.knockout_barrier.val()),
            downside_gearing: U::from_f64(self.downside_gearing.val()),
            domestic_rate: U::from_f64(self.domestic_rate.val()),
            foreign_rate: U::from_f64(self.foreign_rate.val()),
            volatility: U::from_f64(self.volatility.val()),
            dcd_conversion_strike: U::from_f64(self.dcd_conversion_strike.val()),
            dcd_tenor: U::from_f64(self.dcd_tenor.val()),
            fixing_times: self
                .fixing_times
                .iter()
                .map(|t| U::from_f64(t.val()))
                .collect(),
            guaranteed_fixings: self.guaranteed_fixings,
        }
    }
}

fn accumulator_fair_strike<T: Real>(
    s: &WystupFxStructuredProductSpec<T>,
    prepared: &AccumulatorStrip<'_, T>,
) -> Result<T, crate::FxError> {
    let scalar_spec = s.primal::<f64>();
    let scalar = AccumulatorStrip::new(&scalar_spec);
    // Express the root in spot units so the stopping tolerance scales
    // with the currency quote.
    let scale = s.spot.val();
    let value = |k: f64| scalar.value(k * scale) / scale;
    let (mut lo, mut hi) = (0.25, 1.75);
    for _ in 0..64 {
        let (a, b) = (value(lo), value(hi));
        if !a.is_finite() || !b.is_finite() {
            return Err(crate::FxError::InvalidQuote);
        }
        if a == 0.0 || b == 0.0 || a.signum() != b.signum() {
            break;
        }
        lo *= 0.5;
        hi *= 2.0;
    }
    let normalized = ql_math::brent_solve(value, lo, hi, 1e-13, 128)
        .map_err(|_| crate::FxError::InvalidQuote)?;
    let root = normalized * scale;
    let residual = value(normalized);
    if !residual.is_finite() || residual.abs() > 1e-10 {
        return Err(crate::FxError::InvalidQuote);
    }
    let jet_spec = s.primal::<ql_ad::Dual<1>>();
    let slope = AccumulatorStrip::new(&jet_spec)
        .value(ql_ad::Dual::variable(root, 0))
        .d[0];
    if !slope.is_finite() || slope.abs() < 1e-14 {
        return Err(crate::FxError::InvalidQuote);
    }
    ql_ad::try_ift_lift_1d_iterated(root, slope, |lifted| {
        let residual = prepared.value(lifted);
        residual - residual.val()
    })
    .map_err(|_| crate::FxError::InvalidQuote)
}

pub fn evaluate_wystup_fx_accumulator_and_dcd<T: Real>(
    s: &WystupFxStructuredProductSpec<T>,
) -> WystupFxStructuredProductReport<T> {
    let m = s.fixing_times.len();
    if m == 0 {
        return WystupFxStructuredProductReport {
            bgk_shifted_barrier: s.knockout_barrier,
            guaranteed_period_npv: T::zero(),
            ko_protected_strip_npv: T::zero(),
            total_accumulator_npv: T::zero(),
            unbarriered_strip_npv: T::zero(),
            fair_zero_cost_accumulator_strike: s.accumulator_strike,
            dcd_embedded_put_premium_pct: T::zero(),
            dcd_enhanced_yield_rate: s.domestic_rate,
            dcd_yield_pickup_bps: T::zero(),
        };
    }
    let prepared = AccumulatorStrip::new(s);
    let kf = accumulator_fair_strike(s, &prepared).unwrap_or_else(|_| T::from_f64(f64::NAN));
    let (guar, total) = prepared.guaranteed_and_total(s.accumulator_strike);
    let mut unbar = guar;
    for &t in s.fixing_times.iter().skip(s.guaranteed_fixings) {
        unbar += prepared.unbarriered_fixing(s.accumulator_strike, t);
    }
    let ko = total - guar;
    let put = crate::garman_kohlhagen_price(
        s.spot,
        s.dcd_conversion_strike,
        s.volatility,
        s.dcd_tenor,
        s.domestic_rate,
        s.foreign_rate,
        false,
    );
    let prem = put / s.dcd_conversion_strike;
    let tenor = if s.dcd_tenor.val() > 0. {
        s.dcd_tenor
    } else {
        T::from_f64(1e-12)
    };
    let pickup = (s.domestic_rate * s.dcd_tenor).exp() * prem / tenor;
    WystupFxStructuredProductReport {
        bgk_shifted_barrier: prepared.barrier,
        guaranteed_period_npv: guar,
        ko_protected_strip_npv: ko,
        total_accumulator_npv: total,
        unbarriered_strip_npv: unbar,
        fair_zero_cost_accumulator_strike: kf,
        dcd_embedded_put_premium_pct: prem,
        dcd_enhanced_yield_rate: s.domestic_rate + pickup,
        dcd_yield_pickup_bps: T::from_f64(10000.0) * pickup,
    }
}

struct PivotPoint<T: Real> {
    z: T,
    w: T,
    gain: T,
    loss: T,
}
pub(super) struct TargetDate<T: Real> {
    pub growth: T,
    pub width: T,
    pub df: T,
    pub alpha: T,
    pub beta: T,
}

// One strike for a target forward, or two strikes switching at the pivot.
struct TargetPayoff<T: Real> {
    spot: T,
    strike: T,
    pivot_high: Option<(T, T)>,
    upside: T,
    downside: T,
    cash_offset: f64,
}

impl<T: Real> TargetPayoff<T> {
    fn intrinsic(&self, growth: T) -> (T, T, T) {
        let s = crate::black_delta::forward_level(self.spot, growth);
        let gap = |k: T| forward_gap(self.spot, k, growth, s);
        let x = match self.pivot_high {
            Some((pivot, high)) if gap(pivot).val() >= 0. => -gap(high),
            _ => gap(self.strike),
        };
        if x.val() > 0. {
            (x * self.upside, T::zero(), T::one())
        } else {
            (T::zero(), -x * self.downside, T::zero())
        }
    }
}

// A single fixing is a pair of truncated call/put gains and two outer
// vanilla losses. A cash cap clips both gains before the pivot.
fn pivot_strip<T: Real>(
    p: &WystupPivotTarfCorridorSpec<T>,
    growth: T,
    width: T,
    limit: Option<T>,
) -> (T, T, T, T) {
    use crate::lsv_tarf_cross::lognormal_moments_t as interval;
    let f = crate::black_delta::forward_level(p.spot, growth);
    let (a, b) = (p.strike_low, p.strike_high);
    let mean =
        |k: T| ql_math::scaled_math::forward_log_ratio(p.spot, k, growth) - width * width * 0.5;
    let (lo, hi) = (mean(a), mean(b));
    let zl = ql_math::scaled_math::log_ratio(p.strike_pivot, a);
    let zh = ql_math::scaled_math::log_ratio(p.strike_pivot, b);
    let (mut l, mut h) = (zl, zh);
    let mut reached = T::zero();
    let mut payout = T::zero();
    if let Some(cap) = limit {
        let d = cap / p.upside_gearing;
        if d.val() < p.strike_pivot.val() - a.val() {
            l = (d / a).ln_1p();
            reached += interval(lo, width, Some(l), Some(zl)).0;
        }
        if d.val() < b.val() - p.strike_pivot.val() {
            h = (-d / b).ln_1p();
            reached += interval(hi, width, Some(zh), Some(h)).0;
        }
        payout = cap * reached;
    }
    let (pl, gl) = interval(lo, width, Some(T::zero()), Some(l));
    let (ph, gh) = interval(hi, width, Some(h), Some(T::zero()));
    let vanilla = |k, call| {
        ql_vol::black76_with_difference(
            f,
            k,
            forward_gap(p.spot, k, growth, f),
            width,
            T::one(),
            call,
        )
    };
    let loss = vanilla(a, false) + vanilla(b, true);
    (
        p.upside_gearing * (a * gl - b * gh) + payout,
        p.downside_gearing * loss,
        pl + ph + reached,
        reached,
    )
}

const TARGET_TAIL: f64 = 8.5;

// Integrate in standard Brownian coordinates. Split at every strike and
// redemption threshold so that a quadrature panel has one cashflow rule.
fn pivot_sites<T: Real>(
    p: &TargetPayoff<T>,
    date: &TargetDate<T>,
    cap: T,
    m: usize,
    cash: CashRange<T>,
    step: f64,
) -> Vec<PivotPoint<T>> {
    let sd = date.width;
    // Include both the cash and share-measure mass.
    let mut cuts = vec![T::from_f64(-TARGET_TAIL), sd + TARGET_TAIL];
    let mut add = |s: T, delta: T| {
        if s.val() + delta.val() <= 0. {
            return;
        }
        let log = if delta.val().abs() <= s.val() * 1e-8 {
            ql_math::scaled_math::forward_log_ratio(p.spot, s, date.growth) - (delta / s).ln_1p()
        } else {
            ql_math::scaled_math::forward_log_ratio(p.spot, s + delta, date.growth)
        };
        let z = sd * 0.5 - log / sd;
        if z.val() > -TARGET_TAIL && z.val() < TARGET_TAIL + sd.val() {
            cuts.push(z);
        }
    };
    add(p.strike, T::zero());
    if let Some((pivot, high)) = p.pivot_high {
        add(pivot, T::zero());
        add(high, T::zero());
    }
    for j in 0..=m {
        let d = cash.room(cap, j, m) / p.upside;
        if let Some((pivot, high)) = p.pivot_high {
            if d.val() < pivot.val() - p.strike.val() {
                add(p.strike, d);
            }
            if d.val() < high.val() - pivot.val() {
                add(high, -d);
            }
        } else {
            add(p.strike, d);
        }
    }
    cuts.sort_by(|x, y| x.val().total_cmp(&y.val()));
    let mut row = Vec::new();
    let mut insert = |z: T, w: T| {
        let (gain, loss, _) = p.intrinsic(date.growth + sd * (z - sd * 0.5));
        row.push(PivotPoint { z, w, gain, loss });
    };
    let gl = ql_math::quadrature::gauss_legendre(8);
    let small = ql_math::quadrature::gauss_legendre(3);
    let step = step.max(0.25);
    for pair in cuts.windows(2) {
        let size = pair[1] - pair[0];
        if size.val() <= 0. {
            continue;
        }
        let n = (size.val() / (3. * step)).ceil().clamp(1., 64.) as usize;
        let half = size / (2 * n) as f64;
        let rule = if size.val() < 0.5 * step { &small } else { &gl };
        for k in 0..n {
            let mid = pair[0] + half * (2 * k + 1) as f64;
            for (&z, &w) in rule.nodes().iter().zip(rule.weights()) {
                insert(mid + half * z, half * w);
            }
        }
    }
    row
}

// If consecutive fixing times are too close to resolve the transition
// density on the Gaussian grid, integrate the linear basis exactly.
fn narrow_weights<T: Real>(dst: &[PivotPoint<T>], mean: T, sd: T, w: &mut [T]) {
    let mut cdf = T::zero();
    let mut pdf = T::zero();
    w.fill(T::zero());
    let last = dst.len() - 1;
    for (i, p) in dst.iter().enumerate() {
        let z = (p.z - mean) / sd;
        if z.val() <= -10. {
            continue;
        }
        let (next, norm) = if z.val() >= 10. {
            (T::one(), T::zero())
        } else {
            (z.norm_cdf(), z.norm_pdf())
        };
        let mass = next - cdf;
        if i == 0 {
            w[0] = mass;
        } else if mass.val() > 0. {
            let left = dst[i - 1].z;
            let moment = (mean - left) * mass + sd * (pdf - norm);
            let r = (moment / (p.z - left)).max_val(T::zero()).min_val(mass);
            w[i - 1] += mass - r;
            w[i] += r;
        }
        cdf = next;
        pdf = norm;
        if z.val() >= 10. {
            break;
        }
    }
    w[last] += T::one() - cdf;
}

fn live_mass<T: Real>(p: &T) -> bool {
    T::has_nested_derivatives() || p.val() != 0. || p.has_nonzero_derivative_lanes()
}

// Conditional on the previous standardized Brownian level, the
// next observation has mean alpha * z and deviation beta.
fn pivot_transfer<T: Real>(
    src: &[PivotPoint<T>],
    probs: &[T],
    dst: &[PivotPoint<T>],
    date: &TargetDate<T>,
    n: usize,
) -> Vec<T> {
    let mut tmp = vec![T::zero(); dst.len() * n];
    let mut w = vec![T::zero(); dst.len()];
    let inv = T::one() / date.beta;
    for (prev, row) in src.iter().zip(probs.chunks_exact(n)) {
        let Some(start) = row.iter().position(live_mass) else {
            continue;
        };
        let end = row.iter().rposition(live_mass).unwrap() + 1;
        let mean = prev.z * date.alpha;
        let mut sum = T::zero();
        for (i, p) in dst.iter().enumerate() {
            let z = (p.z - mean) * inv;
            w[i] = if z.val().abs() > 10. {
                T::zero()
            } else {
                z.norm_pdf() * p.w
            };
            sum += w[i];
        }
        if sum.val() <= 0.
            || (date.beta.val() < 0.25 && (sum.val() / date.beta.val() - 1.).abs() > 1e-5)
        {
            narrow_weights(dst, mean, date.beta, &mut w);
            sum = T::one();
        }
        let norm = T::one() / sum;
        for (d, &q) in tmp.chunks_exact_mut(n).zip(&w) {
            if !live_mass(&q) {
                continue;
            }
            let scale = q * norm;
            for j in start..end {
                d[j] += row[j] * scale;
            }
        }
    }
    tmp
}

// Accrued gain is the second state. Restrict its support to reachable
// balances, especially when fixings are almost deterministic. A live
// position at the cap knot denotes its left limit and can still owe losses.
#[derive(Clone, Copy)]
struct CashRange<T: Real> {
    lo: T,
    hi: T,
}
impl<T: Real> CashRange<T> {
    fn room(&self, cap: T, j: usize, m: usize) -> T {
        (cap - self.hi) + (self.hi - self.lo) * (j as f64 / m as f64)
    }
}

fn pivot_coupon<T: Real>(
    points: &[PivotPoint<T>],
    cap: T,
    m: usize,
    post: &mut [T],
    cash: &mut CashRange<T>,
    split: bool,
) -> (T, T) {
    let mut loss = T::zero();
    let mut total = T::zero();
    let mut next = vec![T::zero(); m + 1];
    let (min, max) = points.iter().fold((cap, T::zero()), |(lo, hi), p| {
        (lo.min_val(p.gain), hi.max_val(p.gain))
    });
    let new = CashRange {
        lo: (cash.lo + min).min_val(cap),
        hi: if split || min.val() > 0. || max.val() == 0. {
            (cash.hi + max).min_val(cap)
        } else {
            cap
        },
    };
    let width = new.hi - new.lo;
    let stretch = if width.val() > 0. {
        (cash.hi - cash.lo) / width
    } else {
        T::zero()
    };
    let room: Vec<_> = (0..=m).map(|j| cash.room(cap, m - j, m)).collect();
    for (pt, row) in points.iter().zip(post.chunks_exact_mut(m + 1)) {
        let coupon = if split { pt.gain } else { pt.gain - pt.loss };
        let shift = if width.val() > 0. {
            (pt.gain - min) / width * (m as f64)
        } else {
            T::zero()
        };
        next.fill(T::zero());
        for (j, &prob) in row.iter().enumerate() {
            if !live_mass(&prob) {
                continue;
            }
            if pt.gain.val() > 0. && pt.gain.val() >= room[j].val() {
                total += prob * room[j];
            } else {
                total += prob * coupon;
                if split {
                    loss += prob * pt.loss;
                }
                let u = shift + stretch * (j as f64);
                let k = (u.val() as usize).min(m - 1);
                let weight = (u - k as f64).max_val(T::zero()).min_val(T::one());
                next[k] += prob * (T::one() - weight);
                next[k + 1] += prob * weight;
            }
        }
        row.copy_from_slice(&next);
    }
    *cash = new;
    (total, loss)
}

struct TargetLaw<T: Real> {
    pv: T,
    loss_pv: T,
    cash: T,
    survival: Vec<T>,
}

fn target_law<T: Real>(
    s: &TargetPayoff<T>,
    dates: &[TargetDate<T>],
    cap: T,
    m: usize,
) -> TargetLaw<T> {
    let mut src = vec![PivotPoint {
        z: T::zero(),
        w: T::one(),
        gain: T::zero(),
        loss: T::zero(),
    }];
    let mut probs = vec![T::zero(); m + 1];
    probs[0] = T::one();
    let mut price = T::zero();
    let split = s.pivot_high.is_none();
    let mut loss_pv = T::zero();
    let mut paid = T::zero();
    let mut surv = Vec::with_capacity(dates.len() + 1);
    let mut cash = CashRange {
        lo: T::zero(),
        hi: T::zero(),
    };
    for (i, date) in dates.iter().enumerate() {
        surv.push(probs.iter().fold(T::zero(), |a, &x| a + x));
        let remaining = if s.cash_offset > 0. {
            let room = T::from_f64(-s.cash_offset).mul_add(T::from_f64((i + 1) as f64), cap);
            if room.val() <= 0. {
                // Every live path redeems now. Earlier exits paid exactly the cap.
                price += (cap - paid) * date.df;
                paid = cap;
                surv.resize(dates.len(), T::zero());
                probs.fill(T::zero());
                break;
            }
            room
        } else {
            cap
        };
        if date.beta.val() > 0. {
            let step = dates
                .get(i + 1)
                .map_or(1., |d| d.beta.val())
                .min(date.beta.val());
            let range = if i == 0 {
                CashRange {
                    lo: T::zero(),
                    hi: remaining,
                }
            } else {
                cash
            };
            let dst = pivot_sites(s, date, remaining, m, range, step);
            probs = pivot_transfer(&src, &probs, &dst, date, m + 1);
            src = dst;
        }
        let (mut amount, loss) = pivot_coupon(&src, remaining, m, &mut probs, &mut cash, split);
        if s.cash_offset > 0. {
            amount += surv[i] * s.cash_offset;
        }
        price += amount * date.df;
        if split {
            paid += amount;
            loss_pv += loss * date.df;
        }
    }
    if split {
        surv.push(probs.iter().fold(T::zero(), |a, &x| a + x));
    }
    TargetLaw {
        pv: price,
        loss_pv,
        cash: paid,
        survival: surv,
    }
}

// The leading cash-grid error is quadratic. Extrapolate the two
// nested resolutions and keep the surviving mass nonincreasing.
fn target_grid<T: Real>(payoff: &TargetPayoff<T>, dates: &[TargetDate<T>], cap: T) -> TargetLaw<T> {
    let mut fine = target_law(payoff, dates, cap, 16);
    let coarse = target_law(payoff, dates, cap, 8);
    let extrapolate = |x: T, y: T| x + (x - y) / 3.;
    fine.pv = extrapolate(fine.pv, coarse.pv);
    if payoff.pivot_high.is_none() {
        fine.cash = extrapolate(fine.cash, coarse.cash);
        fine.loss_pv = extrapolate(fine.loss_pv, coarse.loss_pv);
    }
    let mut last = T::one();
    for (p, q) in fine.survival.iter_mut().zip(coarse.survival) {
        *p = extrapolate(*p, q).max_val(T::zero()).min_val(last);
        last = *p;
    }
    fine
}

pub(super) struct TargetCash<T: Real> {
    pub gain: T,
    pub gain_pv: T,
    pub loss_pv: T,
    pub active: T,
    pub terminal: T,
}

pub(super) fn call_target_grid<T: Real>(
    spot: T,
    strike: T,
    downside: T,
    dates: &[TargetDate<T>],
    cap: T,
) -> Option<TargetCash<T>> {
    // Redemption requires at least one coupon >= cap/count. Use the
    // exact vanilla strip if even the share-measure tail cannot reach it
    // anywhere in the quadrature domain.
    let level = strike.val() + cap.val() / dates.len() as f64;
    if dates.iter().all(|d| {
        let w = d.width.val();
        ql_math::scaled_math::forward_log_ratio(spot.val(), level, d.growth.val())
            < -w * (TARGET_TAIL + w * 0.5)
    }) {
        return None;
    }
    // When every site is in the money, keep only the random remainder
    // in the cash grid. Tiny positive variance must still split a target
    // lying exactly on the deterministic cumulative gain.
    let low = dates.iter().fold(0_f64, |lo, d| {
        let w = d.width.val();
        lo.min(d.growth.val() - w * (TARGET_TAIL + w * 0.5))
    });
    let floor = crate::black_delta::forward_level(spot.val(), low).next_down();
    let shift = floor - strike.val();
    let cash_offset = if shift > 0. && floor - shift == strike.val() {
        shift
    } else {
        0.
    };
    let payoff = TargetPayoff {
        spot,
        strike: strike + cash_offset,
        pivot_high: None,
        upside: T::one(),
        downside,
        cash_offset,
    };
    let mut result = target_grid(&payoff, dates, cap);
    let terminal = result.survival.pop().unwrap();
    Some(TargetCash {
        gain: result.cash,
        gain_pv: result.pv,
        loss_pv: result.loss_pv,
        active: result.survival.into_iter().fold(T::zero(), |a, p| a + p),
        terminal,
    })
}

/// Buy at the lower strike below the pivot, sell at the upper strike on
/// or above it. Positive intrinsic earns upside gearing. Both outer tails
/// incur downside gearing. Cash is per unit of base currency, paid at each
/// fixing. Accumulate undiscounted gains and cap the redemption coupon
/// exactly. The client NPV and the strip minus client difference are signed.
///
/// Distinct stochastic observations use Gaussian quadrature for the joint
/// law of log spot and accrued cash. The latter is interpolated on two
/// nested grids. Treat probabilities and prices near the cap as estimates.
pub fn evaluate_wystup_pivot_tarf_and_corridor_strip<T: Real>(
    s: &WystupPivotTarfCorridorSpec<T>,
) -> WystupPivotTarfCorridorReport<T> {
    let n = s.fixing_times.len();
    let payoff = TargetPayoff {
        spot: s.spot,
        strike: s.strike_low,
        pivot_high: Some((s.strike_pivot, s.strike_high)),
        upside: s.upside_gearing,
        downside: s.downside_gearing,
        cash_offset: 0.,
    };
    let mut first_gain = T::zero();
    let mut first_loss = T::zero();
    let mut surv = Vec::with_capacity(n);
    let mut corr = Vec::with_capacity(n);
    let mut strip = T::zero();
    let mut gain_strip = T::zero();
    let mut loss_strip = T::zero();
    let mut max_df = T::zero();
    let mut client = T::zero();
    let carry = s.domestic_rate - s.foreign_rate;
    let max_gain =
        (s.strike_pivot - s.strike_low).max_val(s.strike_high - s.strike_pivot) * s.upside_gearing;
    let mut accrued = T::zero();
    let mut rounding = 0.;
    let mut live = s.target_redemption_cap.val() > 0.;
    let mut dates = Vec::with_capacity(n);
    let mut prev = T::zero();
    for (j, &t) in s.fixing_times.iter().enumerate() {
        let growth = carry * t;
        let width = if t.val() > 0. {
            s.volatility.abs() * t.sqrt()
        } else {
            T::zero()
        };
        let (g, l, inside) = if width.val() == 0. {
            payoff.intrinsic(growth)
        } else {
            let (g, l, p, _) = pivot_strip(s, growth, width, None);
            (g, l, p)
        };
        let df = (-s.domestic_rate * t).exp();
        corr.push(inside.max_val(T::zero()).min_val(T::one()));
        if j == 0 {
            first_gain = g;
            first_loss = l;
        }
        strip += (g - l) * df;
        gain_strip += g * df;
        loss_strip += l * df;
        max_df = max_df.max_val(df);
        if !live {
            surv.push(T::zero());
            continue;
        }
        if width.val() == 0. {
            surv.push(T::one());
            let room = s.target_redemption_cap - (accrued + rounding);
            live = accrue_gain(&mut accrued, &mut rounding, g) < s.target_redemption_cap.val();
            client += ((if live { g } else { room }) - l) * df;
        } else {
            let beta = if t.val() > prev.val() {
                ((t - prev) / t).sqrt()
            } else {
                T::zero()
            };
            let alpha = if prev.val() > 0. {
                (prev / t).sqrt()
            } else {
                T::zero()
            };
            dates.push(TargetDate {
                growth,
                width,
                df,
                alpha,
                beta,
            });
        }
        prev = t;
    }
    if !dates.is_empty() {
        let cap = s.target_redemption_cap - (accrued + rounding);
        if cap.val() >= max_gain.val() * dates.len() as f64 {
            client = strip;
            surv.resize(n, T::one());
        } else if dates[1..].iter().all(|d| d.beta.val() == 0.) {
            // Repeated fixings see one draw. After i observations the
            // accumulated payoff is i times min(gain, cash_cap / i).
            let mut paid = T::zero();
            let mut prob = T::one();
            for (i, d) in dates.iter().enumerate() {
                surv.push(prob);
                let count = (i + 1) as f64;
                let (g, l, _, hit) = pivot_strip(s, d.growth, d.width, Some(cap / count));
                let cumulative = g * count;
                client += (cumulative - paid - l) * d.df;
                paid = cumulative;
                prob = (T::one() - hit).max_val(T::zero()).min_val(prob);
            }
        } else {
            let law = target_grid(&payoff, &dates, cap);
            client += law.pv;
            // Extrapolation can otherwise exceed the cash attainable
            // from all gains or incur more than all losses.
            let upper = gain_strip.min_val(s.target_redemption_cap * max_df);
            client = client.min_val(upper).max_val(-loss_strip);
            surv.extend(law.survival);
        }
    }
    let active = surv.iter().fold(T::zero(), |a, &p| a + p);
    WystupPivotTarfCorridorReport {
        single_fixing_expected_pivot_gain: first_gain,
        single_fixing_expected_tail_loss: first_loss,
        fixing_survival_probabilities: surv,
        expected_active_fixings: active,
        pivot_tarf_client_npv: client,
        unbarriered_pivot_strip_npv: strip,
        target_knockout_giveup_value: strip - client,
        corridor_in_range_probabilities: corr,
    }
}

/// FX levels and cash are quoted in domestic currency per unit of foreign
/// currency. Rates are continuously compounded. Supply nondecreasing
/// fixing times in years and nonnegative gearing on each side.
#[derive(Clone, Debug)]
pub struct WystupPivotTarfCorridorSpec<T: Real = f64> {
    pub spot: T,
    pub strike_low: T,
    pub strike_pivot: T,
    pub strike_high: T,
    pub downside_gearing: T,
    pub upside_gearing: T,
    /// Undiscounted positive cash. A zero target starts redeemed.
    pub target_redemption_cap: T,
    pub domestic_rate: T,
    pub foreign_rate: T,
    pub volatility: T,
    pub fixing_times: Vec<T>,
}
#[derive(Clone, Debug)]
pub struct WystupPivotTarfCorridorReport<T: Real = f64> {
    /// Uncapped, undiscounted favorable amount at the first fixing.
    pub single_fixing_expected_pivot_gain: T,
    /// Undiscounted magnitude of adverse cash at the first fixing.
    pub single_fixing_expected_tail_loss: T,
    /// Probability of being active immediately before each fixing.
    pub fixing_survival_probabilities: Vec<T>,
    pub expected_active_fixings: T,
    pub pivot_tarf_client_npv: T,
    pub unbarriered_pivot_strip_npv: T,
    pub target_knockout_giveup_value: T,
    /// Unconditional probabilities of fixing strictly inside the strikes.
    pub corridor_in_range_probabilities: Vec<T>,
}

#[derive(Clone, Debug)]
pub struct FxAccumulatorSpec<T: Real = f64> {
    pub base_notional_per_fixing: T,
    pub spot: T,
    pub strike: T,
    pub knockout_barrier: T,
    pub r_dom: T,
    pub r_for: T,
    pub vol: T,
    pub fixing_times: Vec<f64>,
    /// Pay both gain and loss on these initial observations, even after
    /// a barrier touch. A touch cancels all subsequent unguaranteed fixings.
    pub guaranteed_fixings: usize,
    pub downside_gearing: T,
    pub is_accumulator: bool,
    /// Width in FX price units for both the barrier and payoff. Zero
    /// gives exact cash and a knockout on an inclusive barrier touch.
    pub smoothing_eps: f64,
}

#[derive(Copy, Clone, Debug)]
pub struct FxAccumulatorValuation<T: Real> {
    pub npv: T,
    pub expected_active_fixings: T,
    pub no_knockout_strip_npv: T,
}

pub fn price_fx_accumulator_strip_no_ko<T: Real>(spec: &FxAccumulatorSpec<T>) -> T {
    let mut sum = T::zero();
    for &t in &spec.fixing_times {
        if t < 0.0 {
            continue;
        }
        let t_t = T::from_f64(t);
        let price = |call| {
            crate::garman_kohlhagen_price(
                spec.spot,
                spec.strike,
                spec.vol,
                t_t,
                spec.r_dom,
                spec.r_for,
                call,
            )
        };
        let (c, p) = (price(true), price(false));
        let unit = if spec.is_accumulator {
            c - spec.downside_gearing * p
        } else {
            p - spec.downside_gearing * c
        };
        sum += spec.base_notional_per_fixing * unit;
    }
    sum
}

pub fn price_fx_accumulator_mc_ad<T: Real>(
    spec: &FxAccumulatorSpec<T>,
    n_paths: usize,
    seed: u64,
) -> FxAccumulatorValuation<T> {
    let no_ko = price_fx_accumulator_strip_no_ko(spec);
    if spec.fixing_times.is_empty() || n_paths == 0 {
        return FxAccumulatorValuation {
            npv: T::zero(),
            expected_active_fixings: T::zero(),
            no_knockout_strip_npv: no_ko,
        };
    }
    let rng = PhiloxRng::new(seed);
    let eps = spec.smoothing_eps.max(0.);
    let steps = fx_steps(&spec.fixing_times, spec.r_dom, spec.r_for, spec.vol);
    let omega = if spec.is_accumulator { 1. } else { -1. };
    let mut sum_pv = AntitheticMean::new(false);
    let mut sum_active = AntitheticMean::new(false);
    for p in 0..n_paths {
        let sign = if p % 2 == 0 { 1.0 } else { -1.0 };
        let pair = (p / 2) as u64;
        let mut growth = T::zero();
        let mut alive = T::one();
        let mut path_pv = T::zero();
        let mut path_active = T::zero();

        for (m, step) in steps.iter().enumerate() {
            let z = rng.normal4(pair, m as u32)[0] * sign;
            let gap = step.advance(spec.spot, &mut growth, spec.vol, z);
            let x = gap(spec.strike) * omega;
            let distance = -gap(spec.knockout_barrier) * omega;
            alive *= ql_ad::smooth_positive_part(distance, eps).1;
            let w_active = if m < spec.guaranteed_fixings {
                T::one()
            } else {
                alive
            };
            let coupon = if eps > 0. {
                ql_ad::smooth_positive_part(x, eps).0
                    - spec.downside_gearing * ql_ad::smooth_positive_part(-x, eps).0
            } else if x.val() >= 0. {
                x
            } else {
                x * spec.downside_gearing
            };
            path_pv += spec.base_notional_per_fixing * step.df * w_active * coupon;
            path_active += w_active;
        }
        sum_pv.push(path_pv);
        sum_active.push(path_active);
    }

    FxAccumulatorValuation {
        npv: path_mean(sum_pv),
        expected_active_fixings: path_mean(sum_active),
        no_knockout_strip_npv: no_ko,
    }
}

/// Checked structured-product boundary, including fair-strike identifiability.
pub fn try_evaluate_wystup_fx_accumulator_and_dcd<T: Real>(
    s: &WystupFxStructuredProductSpec<T>,
) -> Result<WystupFxStructuredProductReport<T>, crate::FxError> {
    if [
        s.spot,
        s.accumulator_strike,
        s.knockout_barrier,
        s.downside_gearing,
        s.domestic_rate,
        s.foreign_rate,
        s.volatility,
        s.dcd_conversion_strike,
        s.dcd_tenor,
    ]
    .iter()
    .any(|x| !x.all_lanes_finite())
        || s.spot.val() <= 0.0
        || s.accumulator_strike.val() <= 0.0
        || s.knockout_barrier.val() <= 0.0
        || s.downside_gearing.val() < 0.0
        || s.volatility.val() <= 0.0
        || s.dcd_conversion_strike.val() <= 0.0
        || s.dcd_tenor.val() <= 0.0
        || s.fixing_times.is_empty()
        || s.fixing_times
            .iter()
            .any(|t| !t.all_lanes_finite() || t.val() <= 0.0)
        || s.fixing_times.windows(2).any(|w| w[1].val() <= w[0].val())
    {
        return Err(crate::FxError::InvalidQuote);
    }
    ql_ad::TapeScope::rollback_on_err(|| {
        let report = evaluate_wystup_fx_accumulator_and_dcd(s);
        if [
            report.bgk_shifted_barrier,
            report.guaranteed_period_npv,
            report.ko_protected_strip_npv,
            report.total_accumulator_npv,
            report.unbarriered_strip_npv,
            report.fair_zero_cost_accumulator_strike,
            report.dcd_embedded_put_premium_pct,
            report.dcd_enhanced_yield_rate,
            report.dcd_yield_pickup_bps,
        ]
        .iter()
        .any(|x| !x.all_lanes_finite())
        {
            return Err(crate::FxError::InvalidQuote);
        }
        Ok(report)
    })
}
