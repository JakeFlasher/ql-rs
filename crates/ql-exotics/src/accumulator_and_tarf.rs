//! Dated Equity/FX/Commodity Accumulators & Decumulators ([`DatedAccumulator`]) and
//! Target Redemption Forwards ([`DatedTarf`]), generic over `T: Real`.
//!
//! References ORE `ored/portfolio/{accumulator,tarf}.{hpp,cpp}`:
//! - [`DatedAccumulator`]: leveraged range-bound accumulation/decumulation with
//!   `guaranteed_fixings`, discrete `UpAndOut`/`DownAndOut` knock-out, seasoned fixings, and
//!   [`KnockOutSettlementTiming`], priced via 1D Markov cubic-spline + Gauss–Hermite/Legendre
//!   backward induction and CRN `<T: Real>` Monte Carlo with optional $C^2$ barrier smoothing.
//! - [`DatedTarf`]: multi-period leveraged forward strip with per-period strike, asymmetric
//!   leverage, optional per-period knock-in or corridor range barrier, cumulative positive gain
//!   tracker, target cap, seasoned fixings, and [`TargetRedemptionCapMode`], priced via 2D
//!   $(S, A)$ Markov bicubic-spline backward quadrature and CRN `<T: Real>` Monte Carlo.

use ql_ad::{Real, TapeScope};
use ql_instruments::{DatedEquityMarket, DatedEquityMarketError};
use ql_math::quadrature::{GaussLegendreRule, gauss_legendre};
use ql_math::sample_moments::{AntitheticMean, AntitheticStats, OrderedSum};
use ql_math::scaled_math::{forward_gap, log_ratio, mul_ratio};
use ql_math::{GaussianQuadratureRule, MathError, PhiloxRng, probabilist_gauss_hermite};
use ql_mc::spot_from_log_return;
use ql_time::Date;
use thiserror::Error;

const Z_CUTOFF: f64 = 8.5;
const MAX_GL_PANEL: f64 = 4.5;

/// Errors returned by [`DatedAccumulator`] and [`DatedTarf`] constructors and pricing engines.
#[derive(Clone, Debug, PartialEq, Error)]
pub enum AccumulatorTarfError {
    #[error("invalid accumulator/TARF terms, dates, or config: {0}")]
    InvalidInput(&'static str),
    #[error("missing historical spot fixing on {0}")]
    MissingFixing(Date),
    #[error("non-finite accumulator/TARF valuation")]
    Numerical,
    #[error(transparent)]
    Market(#[from] DatedEquityMarketError),
    #[error(transparent)]
    Quadrature(#[from] MathError),
}

type Result<T> = std::result::Result<T, AccumulatorTarfError>;
type LogIv<T> = (Option<T>, Option<T>);

/// Monte Carlo valuation output carrying AD derivatives in `price` and primal standard error.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExoticMcValuation<T: Real = f64> {
    pub price: T,
    pub std_error: f64,
    pub num_paths: usize,
}

// =============================================================================
// Shared Validation, Math, Spline, Quadrature, Market-Step, and MC Helpers
// =============================================================================

#[inline]
fn inv(m: &'static str) -> AccumulatorTarfError {
    AccumulatorTarfError::InvalidInput(m)
}
#[inline]
fn req<T: Real>(xs: &[T], pos: bool, m: &'static str) -> Result<()> {
    let ok = xs
        .iter()
        .all(|x| x.all_lanes_finite() && if pos { x.val() > 0.0 } else { x.val() >= 0.0 });
    ok.then_some(()).ok_or_else(|| inv(m))
}
#[inline]
fn check_out<T: Real>(x: T) -> Result<T> {
    x.all_lanes_finite()
        .then_some(x)
        .ok_or(AccumulatorTarfError::Numerical)
}
#[inline]
fn zero_mc<T: Real>(price: T) -> Result<ExoticMcValuation<T>> {
    Ok(ExoticMcValuation {
        price: check_out(price)?,
        std_error: 0.0,
        num_paths: 0,
    })
}
#[inline]
fn check_grid<T: Real>(ns: usize, nu: usize, qp: usize, nstd: f64) -> Result<()> {
    let fits = ns
        .checked_mul(nu)
        .is_some_and(|n| std::alloc::Layout::array::<T>(n).is_ok());
    (ns >= 16 && nu >= 8 && qp >= 8 && nstd.is_finite() && nstd >= 4.0 && fits)
        .then_some(())
        .ok_or_else(|| inv("invalid grid config"))
}

// A fixed mesh in absolute log spot loses small motions twice, first at
// log(S) + dx and then when all moves fall into the same spline cell.
#[derive(Clone, Copy)]
struct SpotGrid<T> {
    base: Option<T>,
    start: T,
    radius: f64,
}

impl<T: Real> SpotGrid<T> {
    fn new(spot: T, bun: &Bundle<T>, nstd: f64) -> Self {
        let reach = bun.min_mu.abs().max(bun.max_mu.abs()) + nstd * bun.total_var.sqrt();
        if reach > 0. && reach < 1. {
            Self {
                base: Some(spot),
                start: T::zero(),
                radius: 2f64.powf(reach.log2().ceil()),
            }
        } else {
            Self {
                base: None,
                start: spot.ln(),
                radius: 0.,
            }
        }
    }

    fn coordinate(self, level: T) -> T {
        self.base
            .map_or_else(|| level.ln(), |s| log_ratio(level, s))
    }

    fn fixing(self, x: T) -> FixingPrice<T> {
        self.base
            .map_or_else(|| x.exp().into(), |s| FixingPrice::from(s).advance(x))
    }

    fn transition(self, spot: T, r: usize, x: T, step: Step<T>) -> Transition<T> {
        if r == 0 {
            Transition {
                start: T::zero(),
                spot: Some(spot),
                step,
            }
        } else {
            Transition {
                start: x,
                spot: self.base,
                step,
            }
        }
    }

    fn bounds(self, bun: &Bundle<T>, lo: f64, hi: f64, nstd: f64) -> (f64, f64) {
        if self.base.is_some() {
            return (-self.radius, self.radius);
        }
        let sigma = bun.total_var.sqrt();
        let spn = nstd * sigma.max(0.15);
        let ylo = (self.start.val() + bun.min_mu - spn).min(lo - 2. * sigma) - 0.25;
        let yhi = (self.start.val() + bun.max_mu + spn).max(hi + 2. * sigma) + 0.25;
        ((ylo * 2.).floor() * 0.5, (yhi * 2.).ceil() * 0.5)
    }
}

// Retain a run of small returns so an at-the-money gap or barrier side
// remains observable even when the absolute price rounds back to its start.
#[derive(Clone, Copy)]
pub(super) struct FixingPrice<T> {
    level: T,
    small_move: Option<(T, T)>,
}

impl<T: Real> From<T> for FixingPrice<T> {
    fn from(level: T) -> Self {
        Self {
            level,
            small_move: None,
        }
    }
}

impl<T: Real> FixingPrice<T> {
    pub(super) fn advance(self, step: T) -> Self {
        if step.val().abs() < 1e-8 {
            let (origin, change) = self
                .small_move
                .map_or((self.level, step), |(s, c)| (s, c + step));
            Self {
                level: spot_from_log_return(origin, change),
                small_move: Some((origin, change)),
            }
        } else {
            spot_from_log_return(self.level, step).into()
        }
    }

    fn gap(self, strike: T) -> T {
        match self.small_move {
            Some((s, change)) => forward_gap(s, strike, change, self.level),
            None => self.level - strike,
        }
    }

    // Around par compare each performance and barrier relative to one.
    // The returned shift applies to every trigger on the observation.
    pub(super) fn performances(
        levels: &[Self],
        out: &mut [T],
        reference: impl Fn(usize) -> f64,
    ) -> f64 {
        let mut min = f64::INFINITY;
        let mut small = false;
        for (i, (price, r)) in levels.iter().zip(out.iter_mut()).enumerate() {
            let base = reference(i);
            *r = if base == 1. {
                price.level
            } else {
                price.level / base
            };
            min = min.min(r.val());
            small |= price.small_move.is_some();
        }
        if small && (min - 1.).abs() < 1e-8 {
            for (i, (price, r)) in levels.iter().zip(out.iter_mut()).enumerate() {
                let base = reference(i);
                *r = price.gap(T::from_f64(base)) / base;
            }
            1.
        } else {
            0.
        }
    }

    fn event(self, barrier: T, up: bool, eps: f64) -> T {
        if eps <= 0. {
            let gap = self.gap(barrier).val();
            let hit = if up { gap >= 0. } else { gap <= 0. };
            return T::from_f64(hit as u8 as f64);
        }
        let diff = self.gap(barrier) / barrier;
        (if up { diff } else { -diff }).smooth_heaviside_c2(T::zero(), eps)
    }

    fn in_range(self, lower: T, upper: T, eps: f64) -> T {
        if lower.val() == 0. {
            return self.event(upper, false, eps);
        }
        if eps <= 0. {
            return self.event(lower, true, 0.) * self.event(upper, false, 0.);
        }
        let lo = self.gap(lower) / lower;
        let hi = self.gap(upper) / upper;
        if lo.val() >= eps {
            return (-hi).smooth_heaviside_c2(T::zero(), eps);
        }
        if hi.val() <= -eps {
            return lo.smooth_heaviside_c2(T::zero(), eps);
        }
        // Both thresholds use one relative perturbation. Integrate the C2
        // beta(3,3) density between them without subtracting nearly equal CDFs.
        let width = (self.level / lower) * ((upper - lower) / upper) * (0.5 / eps);
        let edge = if hi.val() + lo.val() <= 0. { hi } else { -lo };
        let mid = (edge + eps) / eps * 0.5 + width * 0.5;
        let z = mid * (T::one() - mid);
        let h2 = width * width * 0.25;
        width * 30. * (z * z + h2 * (T::from_f64(1. / 3.) - z * 2. + h2 * 0.2))
    }
}

/// Integral of survival up to `u` and its remaining mass. Evaluate the
/// smaller tail directly so both the last coupon and its slope survive.
#[inline]
fn smooth_cap_int<T: Real>(u: T, eps: f64) -> (T, T) {
    debug_assert!(eps > 0.);
    let d = u - 1.;
    if d.val() <= -eps {
        return (u, -d);
    }
    if d.val() >= eps {
        return (T::one(), T::zero());
    }
    let t = (if d.val() < 0. { d } else { -d } + eps) / eps * 0.5;
    let tail = t * t * t * t * (t * (t * 2. - 6.) + 5.) * eps;
    if d.val() < 0. {
        (u - tail, tail - d)
    } else {
        (T::one() - tail, tail)
    }
}

#[inline]
fn cdf_diff<T: Real>(lo: Option<T>, hi: Option<T>) -> T {
    match (lo, hi) {
        (None, None) => T::one(),
        (None, Some(h)) => h.norm_cdf(),
        (Some(l), None) => (-l).norm_cdf(),
        (Some(l), Some(h)) if h.val() <= l.val() => T::zero(),
        (Some(l), Some(h)) if l.val() + h.val() > 0.0 => (-l).norm_cdf() - (-h).norm_cdf(),
        (Some(l), Some(h)) => h.norm_cdf() - l.norm_cdf(),
    }
}

#[inline]
fn intersect_iv<T: Real>((a1, b1): LogIv<T>, (a2, b2): LogIv<T>) -> Option<LogIv<T>> {
    let a = a1
        .zip(a2)
        .map(|(p, q)| if p.val() >= q.val() { p } else { q })
        .or(a1)
        .or(a2);
    let b = b1
        .zip(b2)
        .map(|(p, q)| if p.val() <= q.val() { p } else { q })
        .or(b1)
        .or(b2);
    (!a.zip(b).is_some_and(|(av, bv)| bv.val() <= av.val())).then_some((a, b))
}

fn shift_interval<T: Real>((lo, hi): LogIv<T>, dx: T) -> LogIv<T> {
    (lo.map(|x| x + dx), hi.map(|x| x + dx))
}

fn strike_gap<T: Real>(strike: T, log_moneyness: T) -> T {
    if log_moneyness.val().abs() < 0.125 {
        strike * log_moneyness.exp_m1()
    } else {
        spot_from_log_return(strike, log_moneyness) - strike
    }
}

#[derive(Clone, Copy)]
struct Transition<T: Real> {
    start: T,
    spot: Option<T>,
    step: Step<T>,
}

impl<T: Real> Transition<T> {
    // Analytic intervals are in log(S/K). A small cap or nearby barrier
    // remains distinct even when adding it to an absolute log strike loses it.
    fn mean(self, strike: T) -> T {
        self.spot.map_or_else(
            || self.start - strike.ln(),
            |s| log_ratio(s, strike) + self.start,
        ) + self.step.mu
    }

    fn probability(self, (a, b): LogIv<T>, strike: T) -> T {
        let mean = self.mean(strike);
        let z = |v: T| (v - mean) / self.step.sigma;
        if let (Some(a), Some(b)) = (a, b) {
            let width = (b - a) / self.step.sigma;
            if width.val() * (1. + z(a).val().abs()) < 0.01 {
                return ql_math::normal_cdf_increment(z(a), width);
            }
        }
        cdf_diff(a.map(z), b.map(z))
    }

    // A distant exercise tail can be the entire value at the par strike.
    // Test its distance under both the cash and asset measures.
    fn distant_tail(self, iv: LogIv<T>, strike: T) -> bool {
        let w = 4. * self.step.sigma.val();
        let m = self.start.val()
            + self
                .spot
                .map_or_else(|| -strike.val().ln(), |x| log_ratio(x.val(), strike.val()))
            + self.step.mu.val();
        match iv {
            (Some(h), None) => h.val() > w + (m + self.step.var.val()).max(0.),
            (None, Some(h)) => h.val() < m.min(0.) - w,
            _ => false,
        }
    }

    // Split a two-slope payoff into its forward and one OTM option.
    fn two_slopes(self, strike: T, left: T, right: T) -> T {
        let spot = self.spot.unwrap_or_else(T::one);
        let growth = self.start + self.step.growth;
        let f = spot_from_log_return(spot, growth);
        let gap = forward_gap(spot, strike, growth, f);
        let call = gap.val() < 0.;
        let option = ql_vol::black76_price_with_difference(
            f,
            strike,
            gap,
            self.step.sigma,
            T::one(),
            T::one(),
            call,
        );
        (if call { left } else { right }) * gap + (right - left) * option
    }

    // E[slope (S - K) 1{log(S/K) in (a,b)}]. The shifted normal mass
    // differs by O(sigma), which can disappear in direct subtraction.
    fn linear(self, (a, b): LogIv<T>, slope: T, strike: T) -> T {
        let sig = self.step.sigma;
        let mean = self.mean(strike);
        let z = |v: T| (v - mean) / sig;
        let (lo, hi) = (a.map(z), b.map(z));
        if let (Some(a), Some(b)) = (a, b) {
            let width = b - a;
            let dz = width / sig;
            // Integrate the small payoff across a narrow corridor directly.
            if width.val() < 0.1 && dz.val() * (1. + z(a).val().abs()) < 0.1 {
                let rule = gauss_legendre(8);
                let (xs, ws) = (rule.nodes(), rule.weights());
                let integral = xs.iter().zip(ws).fold(T::zero(), |sum, (&x, &w)| {
                    let y = a + width * ((x + 1.) * 0.5);
                    sum + (strike_gap(strike, y) * z(y).norm_pdf()) * (w * 0.5)
                });
                return slope * (dz * integral);
            }
        }
        let prob = cdf_diff(lo, hi);
        if sig.val() < 1e-5 && mean.val().abs() < 0.125 {
            let shift = |v: T| ql_math::normal_cdf_increment(v, -sig);
            let extra = hi.map_or_else(T::zero, shift) - lo.map_or_else(T::zero, shift);
            let gap = (mean + self.step.var * 0.5).exp_m1();
            return slope * ((gap * (prob + extra) + extra) * strike);
        }
        let f = spot_from_log_return(
            self.spot.unwrap_or_else(T::one),
            self.start + self.step.growth,
        );
        let se = f * cdf_diff(lo.map(|l| l - sig), hi.map(|h| h - sig));
        slope * (se - strike * prob)
    }
}

fn validate_hist<T: Real>(fixings: &[(Date, T)]) -> Result<Vec<(Date, T)>> {
    let mut out = fixings.to_vec();
    for &(_, v) in &out {
        req(&[v], true, "historical fixing must be > 0")?;
    }
    out.sort_by_key(|&(d, _)| d);
    (!out.windows(2).any(|w| w[0].0 == w[1].0))
        .then_some(out)
        .ok_or_else(|| inv("duplicate dates in historical_fixings"))
}

#[inline]
fn resolve_spot<T: Real>(hist: &[(Date, T)], fd: Date, as_of: Date, spot: T) -> Result<T> {
    let f = hist
        .binary_search_by_key(&fd, |&(d, _)| d)
        .ok()
        .map(|i| hist[i].1);
    if fd < as_of {
        f.ok_or(AccumulatorTarfError::MissingFixing(fd))
    } else {
        Ok(f.unwrap_or(spot))
    }
}

// Before the first random fixing, grid interpolation can blur exact barrier
// and redemption ties. Replay that prefix in cash units. MC keeps all future
// steps so the normal assigned to each date and the smoothing stay unchanged.
fn replay_spots<'a, T: Real>(
    as_of: Date,
    spot: T,
    hfix: &[(Date, T)],
    projection: Option<&'a DatedEquityMarket<T>>,
) -> Result<impl FnMut(Date) -> Result<Option<FixingPrice<T>>> + 'a> {
    let hist = validate_hist(hfix)?;
    let (mut from, mut projected) = (as_of, FixingPrice::from(spot));
    Ok(move |fd| {
        if fd <= as_of {
            return resolve_spot(&hist, fd, as_of, spot).map(|s| Some(s.into()));
        }
        let Some(m) = projection else { return Ok(None) };
        let var = TapeScope::probe(|| m.variance.variance_increment(from, fd).map(|v| v.val()))?;
        if var > 0. {
            return Ok(None);
        }
        projected = projected.advance(build_step(from, fd, m)?.mu);
        check_out(projected.level)?;
        from = fd;
        Ok(Some(projected))
    })
}

fn validate_dates(dates: impl Iterator<Item = (Date, Date)>) -> Result<()> {
    let mut prev: Option<(Date, Date)> = None;
    for (fd, sd) in dates {
        if fd > sd || prev.is_some_and(|(pf, ps)| fd <= pf || sd < ps) {
            return Err(inv("invalid fixing/settlement date ordering"));
        }
        prev = Some((fd, sd));
    }
    prev.map(|_| ())
        .ok_or_else(|| inv("schedule must be non-empty"))
}

#[derive(Clone, Copy)]
struct Step<T: Real> {
    df_step: T,
    growth: T,
    mu: T,
    var: T,
    sigma: T,
}

fn build_step<T: Real>(d0: Date, d1: Date, m: &DatedEquityMarket<T>) -> Result<Step<T>> {
    let lr = m.risk_free.log_discount_change(d0, d1)?;
    let lq = m.carry.log_discount_change(d0, d1)?;
    let var = m.variance.variance_increment(d0, d1)?;
    let sigma = if var.val() <= 0. {
        T::zero()
    } else {
        var.sqrt()
    };
    Ok(Step {
        df_step: lr.exp(),
        growth: lq - lr,
        mu: lq - lr - var * 0.5,
        var,
        sigma,
    })
}

#[derive(Default)]
struct Bundle<T: Real> {
    steps: Vec<Step<T>>,
    df_pay: Vec<T>,
    df_pay_0: Vec<T>,
    df_ko: Vec<T>,
    df_ko_0: Vec<T>,
    total_var: f64,
    min_mu: f64,
    max_mu: f64,
    max_asset_mu: f64,
}

#[derive(Clone, Copy)]
struct Observation<T> {
    index: usize,
    shift: T,
    df: T,
}

impl<T: Real> Bundle<T> {
    // Replay has removed the deterministic prefix. Each random move and
    // all subsequent zero-variance observations share one integration axis.
    fn blocks(&self) -> impl Iterator<Item = std::ops::Range<usize>> + '_ {
        let mut end = self.steps.len();
        (0..end)
            .rev()
            .filter(|&i| self.steps[i].sigma.val() > 0.)
            .map(move |i| i..std::mem::replace(&mut end, i))
    }

    fn single_move(&self) -> bool {
        self.steps[1..].iter().all(|s| s.sigma.val() == 0.)
    }

    fn observations(
        &self,
        block: std::ops::Range<usize>,
    ) -> impl Iterator<Item = Observation<T>> + '_ {
        let first = block.start;
        let (mut shift, mut df) = (T::zero(), T::one());
        block.map(move |index| {
            if index > first {
                shift += self.steps[index].growth;
                df *= self.steps[index].df_step;
            }
            Observation { index, shift, df }
        })
    }
}

fn build_bundle<T: Real>(
    as_of: Date,
    dates: impl Iterator<Item = (Date, Date, Option<Date>)>,
    m: &DatedEquityMarket<T>,
) -> Result<Bundle<T>> {
    let mut b = Bundle::default();
    let mut prev = as_of;
    let mut cm = 0.0_f64;
    for (fd, sd, ko) in dates {
        let st = build_step(prev, fd, m)?;
        b.total_var += st.var.val().max(0.0);
        cm += st.mu.val();
        b.min_mu = b.min_mu.min(cm);
        b.max_mu = b.max_mu.max(cm);
        // Under the asset measure, the log-return mean shifts by its
        // accumulated variance. A rare knockout can remove most of E[S].
        b.max_asset_mu = b.max_asset_mu.max(cm + b.total_var);
        b.steps.push(st);
        b.df_pay.push(m.risk_free.relative_discount(fd, sd)?);
        b.df_pay_0.push(m.risk_free.relative_discount(as_of, sd)?);
        if let Some(kd) = ko {
            b.df_ko.push(m.risk_free.relative_discount(fd, kd)?);
            b.df_ko_0.push(m.risk_free.relative_discount(as_of, kd)?);
        }
        prev = fd;
    }
    Ok(b)
}

#[allow(clippy::too_many_arguments)]
fn strip_pv<T: Real, F>(
    as_of: Date,
    spot: T,
    hist: &[(Date, T)],
    m: &DatedEquityMarket<T>,
    items: &[F],
    dates: impl Fn(&F) -> (Date, Date),
    spot_pay: impl Fn(&F, FixingPrice<T>) -> T,
    fwd_pay: impl Fn(&F, Transition<T>) -> T,
) -> Result<T> {
    let mut total = OrderedSum::<T>::default();
    for it in items {
        let (fd, sd) = dates(it);
        if sd < as_of {
            if fd < as_of {
                let _ = resolve_spot(hist, fd, as_of, spot)?;
            }
            continue;
        }
        let pay = if fd <= as_of {
            spot_pay(it, resolve_spot(hist, fd, as_of, spot)?.into())
        } else {
            let st = build_step(as_of, fd, m)?;
            if st.sigma.val() == 0. {
                spot_pay(it, FixingPrice::from(spot).advance(st.mu))
            } else {
                fwd_pay(
                    it,
                    Transition {
                        start: T::zero(),
                        spot: Some(spot),
                        step: st,
                    },
                )
            }
        };
        total.add(m.risk_free.relative_discount(as_of, sd)? * pay);
    }
    Ok(total.value())
}

struct Quad {
    gh: GaussianQuadratureRule,
    gl: GaussLegendreRule,
}

impl Quad {
    fn new(qp: usize) -> Result<Self> {
        Ok(Self {
            gh: probabilist_gauss_hermite(qp)?,
            gl: gauss_legendre(qp.clamp(12, 32)),
        })
    }

    fn exp<T: Real>(
        &self,
        mean: T,
        sig: T,
        (a, b): LogIv<T>,
        split: Option<T>,
        mut f: impl FnMut(T) -> T,
    ) -> T {
        debug_assert!(sig.val() > 0.);
        let inv_s = T::one() / sig;
        let zl = a.map(|v| (v - mean) * inv_s);
        let zh = b.map(|v| (v - mean) * inv_s);
        if zl.is_some_and(|z| z.val() >= Z_CUTOFF) || zh.is_some_and(|z| z.val() <= -Z_CUTOFF) {
            return T::zero();
        }
        let za_o = zl.filter(|z| z.val() > -Z_CUTOFF);
        let zb_o = zh.filter(|z| z.val() < Z_CUTOFF);
        let za = za_o.unwrap_or(T::from_f64(-Z_CUTOFF));
        let zb = zb_o.unwrap_or(T::from_f64(Z_CUTOFF));
        if zb.val() <= za.val() {
            return T::zero();
        }
        let zsp = split
            .map(|sy| (sy - mean) * inv_s)
            .filter(|z| z.val() > za.val() && z.val() < zb.val());
        if za_o.is_none() && zb_o.is_none() && zsp.is_none() {
            let (xs, ws) = (self.gh.nodes(), self.gh.weights());
            return xs
                .iter()
                .zip(ws)
                .fold(T::zero(), |acc, (&z, &w)| acc + f(mean + sig * z) * w);
        }
        let (gx, gw) = (self.gl.nodes(), self.gl.weights());
        let segs = match zsp {
            Some(zs) => [(za, zs), (zs, zb)],
            None => [(za, zb), (zb, zb)],
        };
        let mut total = T::zero();
        for (lo, hi) in segs {
            let w = hi.val() - lo.val();
            if w <= 0.0 {
                continue;
            }
            let ns = (w / MAX_GL_PANEL).ceil().clamp(1.0, 8.0) as usize;
            let dz = (hi - lo) * (1.0 / ns as f64);
            let half = dz * 0.5;
            let mut sum = T::zero();
            for s in 0..ns {
                let mid = lo + dz * (s as f64) + half;
                for (&xi, &wi) in gx.iter().zip(gw) {
                    let z = mid + half * xi;
                    sum += f(mean + sig * z) * z.norm_pdf() * wi;
                }
            }
            total += sum * half;
        }
        total
    }
}

struct Spline1D {
    scale: f64,
    offs: Vec<f64>,
    h: Vec<f64>,
    cp: Vec<f64>,
    id: Vec<f64>,
}

impl Spline1D {
    fn new(offs: Vec<f64>) -> Self {
        // Compute curvatures in units of the grid width on a small mesh.
        let scale = offs[offs.len() - 1].min(1.);
        let h: Vec<_> = offs.windows(2).map(|w| (w[1] - w[0]) / scale).collect();
        let m = offs.len().saturating_sub(2);
        let mut cp = vec![0.0; m];
        let mut id = vec![0.0; m];
        for k in 0..m {
            let b = 2.0 * (h[k] + h[k + 1]);
            id[k] = 1.0 / if k == 0 { b } else { b - h[k] * cp[k - 1] };
            if k + 1 < m {
                cp[k] = h[k + 1] * id[k];
            }
        }
        Self {
            scale,
            offs,
            h,
            cp,
            id,
        }
    }

    fn solve_m<T: Real>(&self, v: &[T], out: &mut [T]) {
        let n = self.offs.len();
        out[0] = T::zero();
        out[n - 1] = T::zero();
        let m = n.saturating_sub(2);
        for k in 0..m {
            let i = k + 1;
            let rhs = ((v[i + 1] - v[i]) / self.h[i] - (v[i] - v[i - 1]) / self.h[i - 1]) * 6.0;
            let num = if k == 0 {
                rhs
            } else {
                rhs - out[i - 1] * self.h[i - 1]
            };
            out[i] = num * self.id[k];
        }
        for k in (0..m.saturating_sub(1)).rev() {
            out[k + 1] -= out[k + 2] * self.cp[k];
        }
    }

    #[inline]
    fn weights<T: Real>(&self, s: T) -> (usize, [T; 4]) {
        let last = self.offs.len() - 1;
        let sv = s.val();
        if sv <= self.offs[0] {
            return (0, [T::one(), T::zero(), T::zero(), T::zero()]);
        }
        if sv >= self.offs[last] {
            return (last - 1, [T::zero(), T::one(), T::zero(), T::zero()]);
        }
        let i = self
            .offs
            .partition_point(|&o| o <= sv)
            .saturating_sub(1)
            .min(last - 1);
        let b = (s - T::from_f64(self.offs[i])) / (self.h[i] * self.scale);
        let a = T::one() - b;
        let c = self.h[i] * self.h[i] / 6.0;
        (i, [a, b, (a * a * a - a) * c, (b * b * b - b) * c])
    }

    #[inline]
    fn eval_fn<T: Real>(&self, s: T, stretch: T, exp: bool, vm: impl Fn(usize) -> (T, T)) -> T {
        let l = self.offs.len() - 1;
        let sv = s.val();
        if sv <= self.offs[0] || sv >= self.offs[l] {
            let left = sv <= self.offs[0];
            let vb = vm(if left { 0 } else { l }).0;
            if !exp {
                return vb;
            }
            let dy = s - T::from_f64(if left { self.offs[0] } else { self.offs[l] });
            let sl = if left {
                let (v1, m1) = vm(1);
                (v1 - vb) / self.h[0] - m1 * (self.h[0] / 6.0)
            } else {
                let (vp, mp) = vm(l - 1);
                (vb - vp) / self.h[l - 1] + mp * (self.h[l - 1] / 6.0)
            };
            return vb + sl * ((dy * stretch).exp_m1() / self.scale / stretch);
        }
        let (i, w) = self.weights(s);
        let ((v0, m0), (v1, m1)) = (vm(i), vm(i + 1));
        w[0] * v0 + w[1] * v1 + w[2] * m0 + w[3] * m1
    }

    #[inline]
    fn eval<T: Real>(&self, org: T, stretch: T, vals: &[T], m: &[T], y: T, exp: bool) -> T {
        self.eval_fn((y - org) / stretch, stretch, exp, |i| (vals[i], m[i]))
    }
}

struct Bicubic2D<'a, T: Real> {
    yg: &'a Spline1D,
    ug: &'a Spline1D,
    yo: T,
    vals: Vec<T>,
    my: Vec<T>,
    mu: Vec<T>,
    myu: Vec<T>,
}

impl<'a, T: Real> Bicubic2D<'a, T> {
    fn new(yg: &'a Spline1D, ug: &'a Spline1D, yo: T, vals: Vec<T>) -> Self {
        let (ny, nu) = (yg.offs.len(), ug.offs.len());
        let [mut my, mut mu, mut myu] = core::array::from_fn(|_| vec![T::zero(); ny * nu]);
        let [mut cin, mut cout] = core::array::from_fn(|_| vec![T::zero(); ny]);
        for m in 0..nu {
            (0..ny).for_each(|i| cin[i] = vals[i * nu + m]);
            yg.solve_m(&cin, &mut cout);
            (0..ny).for_each(|i| my[i * nu + m] = cout[i]);
        }
        for i in 0..ny {
            let r = i * nu;
            ug.solve_m(&vals[r..r + nu], &mut mu[r..r + nu]);
            ug.solve_m(&my[r..r + nu], &mut myu[r..r + nu]);
        }
        Self {
            yg,
            ug,
            yo,
            vals,
            my,
            mu,
            myu,
        }
    }

    #[inline]
    fn eval(&self, y: T, u: T) -> T {
        let (nu, (m, wu)) = (self.ug.offs.len(), self.ug.weights(u));
        let r = |a: &[T], d: &[T], i: usize| {
            let k = i * nu + m;
            wu[0] * a[k] + wu[1] * a[k + 1] + wu[2] * d[k] + wu[3] * d[k + 1]
        };
        self.yg.eval_fn(y - self.yo, T::one(), true, |i| {
            (r(&self.vals, &self.mu, i), r(&self.my, &self.myu, i))
        })
    }

    #[inline]
    fn eval_u(&self, y: T, m: usize) -> T {
        let nu = self.ug.offs.len();
        self.yg.eval_fn(y - self.yo, T::one(), true, |i| {
            (self.vals[i * nu + m], self.my[i * nu + m])
        })
    }
}

fn clustered_offs(n: usize, w: f64, pow: f64, right: bool) -> Vec<f64> {
    let mut o: Vec<f64> = (0..n)
        .map(|i| {
            let t = i as f64 / (n - 1) as f64;
            w * if right {
                1.0 - (1.0 - t).powf(pow)
            } else {
                t.powf(pow)
            }
        })
        .collect();
    (o[0], o[n - 1]) = (0.0, w);
    o
}

fn check_mc(np: usize, eps: &[f64]) -> Result<()> {
    let ok = np > 0
        && eps
            .iter()
            .all(|&e| e.is_finite() && (0.0..1.0).contains(&e));
    ok.then_some(()).ok_or_else(|| inv("invalid MC config"))
}

fn run_mc<T: Real>(
    dim: usize,
    cfg: (usize, u64, bool),
    mut sim: impl FnMut(&[f64], f64) -> T,
) -> Result<ExoticMcValuation<T>> {
    let (np, seed, anti) = cfg;
    let anti = anti && np > 1;
    let (rng, ng) = (PhiloxRng::new(seed), if anti { np.div_ceil(2) } else { np });
    let mut z = vec![0.0; dim];
    let mut sum = AntitheticMean::new(anti);
    let mut stats = AntitheticStats::new(anti);
    let numerical = |_| AccumulatorTarfError::Numerical;
    for g in 0..ng {
        for (step, ch) in z.chunks_mut(4).enumerate() {
            ch.copy_from_slice(&rng.normal4(g as u64, step as u32)[..ch.len()]);
        }
        let mut observe = |sign| -> Result<()> {
            let payoff = sim(&z, sign);
            stats.push(payoff.val()).map_err(numerical)?;
            sum.push(payoff);
            Ok(())
        };
        observe(1.)?;
        if anti && g < np / 2 {
            observe(-1.)?;
        }
    }
    let (_, std_error) = stats.finish().map_err(numerical)?;
    Ok(ExoticMcValuation {
        price: check_out(sum.finish().map_err(numerical)?)?,
        std_error,
        num_paths: np,
    })
}

// =============================================================================
// 1. Dated Equity / FX / Commodity Accumulators & Decumulators
// =============================================================================

/// Product direction: Accumulator (`+1`, buys at strike, `UpAndOut`) vs Decumulator (`-1`, sells, `DownAndOut`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AccumulatorKind {
    #[default]
    Accumulator,
    Decumulator,
}
impl AccumulatorKind {
    #[inline]
    pub fn sign(self) -> f64 {
        if self == Self::Accumulator { 1.0 } else { -1.0 }
    }
}

/// Valuation perspective for [`DatedAccumulator`]: client (`Long`, `+1`) vs dealer (`Short`, `-1`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AccumulatorPosition {
    #[default]
    Long,
    Short,
}
impl AccumulatorPosition {
    #[inline]
    pub fn sign(self) -> f64 {
        if self == Self::Long { 1.0 } else { -1.0 }
    }
}

/// Settlement convention when a [`DatedAccumulator`] hits its discrete knock-out barrier.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum KnockOutSettlementTiming {
    #[default]
    PeriodEnd,
    ImmediateAtKnockOut {
        include_ko_fixing: bool,
    },
}

/// Single fixing-date specification in a [`DatedAccumulator`] schedule.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AccumulatorFixing<T: Real = f64> {
    pub fixing_date: Date,
    pub settlement_date: Date,
    pub ko_settlement_date: Date,
    pub strike: T,
    pub base_qty: T,
    pub geared_qty: T,
}

impl<T: Real> AccumulatorFixing<T> {
    pub fn new(
        fixing_date: Date,
        settlement_date: Date,
        strike: T,
        base_qty: T,
        geared_qty: T,
    ) -> Self {
        Self {
            fixing_date,
            settlement_date,
            ko_settlement_date: fixing_date,
            strike,
            base_qty,
            geared_qty,
        }
    }
    pub fn with_ko_settlement_date(mut self, ko_settlement_date: Date) -> Self {
        self.ko_settlement_date = ko_settlement_date;
        self
    }
    #[inline]
    fn payoff(&self, kind: AccumulatorKind, spot: FixingPrice<T>) -> T {
        let s = spot.gap(self.strike) * kind.sign();
        self.base_qty * s.max_val(T::zero()) - self.geared_qty * (-s).max_val(T::zero())
    }
}

/// Configuration for the 1D Markov log-spot grid + Gauss–Hermite backward induction engine.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AccumulatorGridConfig {
    pub num_spot_nodes: usize,
    pub quad_points: usize,
    pub num_std_devs: f64,
}
impl Default for AccumulatorGridConfig {
    fn default() -> Self {
        Self {
            num_spot_nodes: 96,
            quad_points: 16,
            num_std_devs: 8.0,
        }
    }
}

/// Configuration for the common-random-number `<T: Real>` Monte Carlo accumulator engine.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AccumulatorMcConfig {
    pub num_paths: usize,
    pub seed: u64,
    pub antithetic: bool,
    pub barrier_smoothing_eps: f64,
}
impl Default for AccumulatorMcConfig {
    fn default() -> Self {
        Self {
            num_paths: 50_000,
            seed: 42,
            antithetic: true,
            barrier_smoothing_eps: 0.0,
        }
    }
}

/// Dated Equity / FX / Commodity Accumulator or Decumulator contract over [`DatedEquityMarket`].
#[derive(Clone, Debug, PartialEq)]
pub struct DatedAccumulator<T: Real = f64> {
    pub kind: AccumulatorKind,
    pub position: AccumulatorPosition,
    pub fixings: Vec<AccumulatorFixing<T>>,
    pub knock_out_barrier: Option<T>,
    pub guaranteed_fixings: usize,
    pub ko_settlement_timing: KnockOutSettlementTiming,
}

// Keep the low part when settling a partially accrued period into another
// cash sum. A subsequent fixing can cancel the principal.
fn settle<T: Real>(pv: &mut OrderedSum<T>, cash: OrderedSum<T>, df: T) {
    let (principal, low) = cash.split_value();
    pv.add(principal * df);
    if low.val() != 0. || low.has_nonzero_derivative_lanes() {
        pv.add(low * df);
    }
}

type AccState<T> = (usize, bool, OrderedSum<T>, OrderedSum<T>, bool);

impl<T: Real> DatedAccumulator<T> {
    pub fn new(
        kind: AccumulatorKind,
        position: AccumulatorPosition,
        fixings: Vec<AccumulatorFixing<T>>,
        knock_out_barrier: Option<T>,
        guaranteed_fixings: usize,
        ko_settlement_timing: KnockOutSettlementTiming,
    ) -> Result<Self> {
        TapeScope::rollback_on_err(|| {
            let c = Self {
                kind,
                position,
                fixings,
                knock_out_barrier,
                guaranteed_fixings,
                ko_settlement_timing,
            };
            c.validate()?;
            Ok(c)
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn uniform(
        kind: AccumulatorKind,
        position: AccumulatorPosition,
        schedule: &[(Date, Date)],
        strike: T,
        base_qty: T,
        geared_qty: T,
        knock_out_barrier: Option<T>,
        guaranteed_fixings: usize,
        ko_settlement_timing: KnockOutSettlementTiming,
    ) -> Result<Self> {
        let fx = schedule
            .iter()
            .map(|&(f, s)| AccumulatorFixing::new(f, s, strike, base_qty, geared_qty))
            .collect();
        Self::new(
            kind,
            position,
            fx,
            knock_out_barrier,
            guaranteed_fixings,
            ko_settlement_timing,
        )
    }

    pub fn validate(&self) -> Result<()> {
        TapeScope::rollback_on_err(|| {
            validate_dates(
                self.fixings
                    .iter()
                    .map(|f| (f.fixing_date, f.settlement_date)),
            )?;
            if self.guaranteed_fixings > self.fixings.len() {
                return Err(inv("guaranteed_fixings exceeds fixings"));
            }
            if let Some(h) = self.knock_out_barrier {
                req(&[h], true, "knock_out_barrier must be > 0")?;
            }
            for f in &self.fixings {
                req(&[f.strike], true, "strike must be > 0")?;
                req(&[f.base_qty, f.geared_qty], false, "qty < 0")?;
                if f.fixing_date > f.ko_settlement_date || f.ko_settlement_date > f.settlement_date
                {
                    return Err(inv("invalid ko_settlement_date ordering"));
                }
            }
            Ok(())
        })
    }

    #[inline]
    fn bar_on(&self, i: usize) -> bool {
        self.knock_out_barrier.is_some() && i >= self.guaranteed_fixings
    }

    fn knocked_out(&self, i: usize, spot: FixingPrice<T>) -> bool {
        i >= self.guaranteed_fixings
            && self.knock_out_barrier.is_some_and(|h| {
                spot.event(h, self.kind == AccumulatorKind::Accumulator, 0.)
                    .val()
                    != 0.
            })
    }

    #[inline]
    fn p_end(&self, i: usize) -> bool {
        i + 1 == self.fixings.len()
            || self.fixings[i + 1].settlement_date > self.fixings[i].settlement_date
    }

    fn exp_pay(&self, fix: &AccumulatorFixing<T>, law: Transition<T>, iv: LogIv<T>) -> T {
        let k = T::zero();
        let sgn = self.kind.sign();
        let (ql, qh) = match self.kind {
            AccumulatorKind::Accumulator => (fix.geared_qty, fix.base_qty),
            AccumulatorKind::Decumulator => (fix.base_qty, fix.geared_qty),
        };
        if iv.0.is_none() && iv.1.is_none() {
            return law.two_slopes(fix.strike, ql, qh) * sgn;
        }
        if law.distant_tail((iv.1, iv.0), fix.strike) {
            let piece = if iv.0.is_none() { qh } else { ql };
            return (law.two_slopes(fix.strike, ql, qh)
                - law.linear((iv.1, iv.0), piece, fix.strike))
                * sgn;
        }
        let leg = |sub: Option<LogIv<T>>, q: T| {
            sub.map_or(T::zero(), |s| law.linear(s, q * sgn, fix.strike))
        };
        leg(intersect_iv(iv, (None, Some(k))), ql) + leg(intersect_iv(iv, (Some(k), None)), qh)
    }

    fn strip(
        &self,
        d: Date,
        s: T,
        h: &[(Date, T)],
        i: usize,
        m: &DatedEquityMarket<T>,
    ) -> Result<T> {
        strip_pv(
            d,
            s,
            h,
            m,
            &self.fixings[i..],
            |f| (f.fixing_date, f.settlement_date),
            |f, x| f.payoff(self.kind, x),
            |f, law| self.exp_pay(f, law, (None, None)),
        )
    }

    fn replay(
        &self,
        as_of: Date,
        spot: T,
        hfix: &[(Date, T)],
        m: &DatedEquityMarket<T>,
        project: bool,
    ) -> Result<AccState<T>> {
        let mut next_spot = replay_spots(as_of, spot, hfix, project.then_some(m))?;
        let (mut fpv, mut acc, mut has, mut first) = (
            OrderedSum::default(),
            OrderedSum::default(),
            false,
            self.fixings.len(),
        );
        let df = |d: Date| m.risk_free.relative_discount(as_of, d);
        for (j, fix) in self.fixings.iter().enumerate() {
            let Some(sf) = next_spot(fix.fixing_date)? else {
                first = j;
                break;
            };
            if self.knocked_out(j, sf) {
                match self.ko_settlement_timing {
                    KnockOutSettlementTiming::PeriodEnd if fix.settlement_date >= as_of && has => {
                        settle(&mut fpv, acc, df(fix.settlement_date)?);
                    }
                    KnockOutSettlementTiming::ImmediateAtKnockOut { include_ko_fixing }
                        if fix.ko_settlement_date >= as_of && (has || include_ko_fixing) =>
                    {
                        if include_ko_fixing {
                            acc.add(fix.payoff(self.kind, sf));
                        }
                        settle(&mut fpv, acc, df(fix.ko_settlement_date)?);
                    }
                    _ => {}
                }
                return Ok((self.fixings.len(), true, fpv, OrderedSum::default(), false));
            }
            acc.add(fix.payoff(self.kind, sf));
            has = true;
            if self.p_end(j) {
                if fix.settlement_date >= as_of {
                    settle(&mut fpv, acc, df(fix.settlement_date)?);
                }
                (acc, has) = (OrderedSum::default(), false);
            }
        }
        let open = has
            && first > 0
            && first < self.fixings.len()
            && self.fixings[first].settlement_date == self.fixings[first - 1].settlement_date;
        if open && self.ko_settlement_timing == KnockOutSettlementTiming::PeriodEnd {
            let sd = self.fixings[first - 1].settlement_date;
            if sd >= as_of {
                settle(&mut fpv, acc, df(sd)?);
            }
            return Ok((first, false, fpv, OrderedSum::default(), false));
        }
        Ok((
            first,
            false,
            fpv,
            if open { acc } else { OrderedSum::default() },
            open,
        ))
    }

    fn sim(&self, spot: T, st: &AccState<T>, bun: &Bundle<T>, z: &[f64], sz: f64, eps: f64) -> T {
        let (mut s, mut alive, mut pv, mut acc) = (FixingPrice::from(spot), T::one(), st.2, st.3);
        let up = self.kind == AccumulatorKind::Accumulator;
        for (r, &step) in bun.steps.iter().enumerate() {
            let idx = st.0 + r;
            let fix = &self.fixings[idx];
            s = s.advance(step.mu + step.sigma * (sz * z[r]));
            let (p_ko, survival) = if self.bar_on(idx) {
                let h = self.knock_out_barrier.unwrap();
                let hit = s.event(h, up, eps);
                let survival = if eps > 0. && hit.val() > 0.5 {
                    s.event(h, !up, eps)
                } else {
                    T::one() - hit
                };
                (hit, survival)
            } else {
                (T::zero(), T::one())
            };
            if survival.val() == 0. && !survival.has_nonzero_derivative_lanes() {
                if let KnockOutSettlementTiming::ImmediateAtKnockOut { include_ko_fixing } =
                    self.ko_settlement_timing
                {
                    settle(&mut pv, acc, bun.df_ko_0[r]);
                    if include_ko_fixing {
                        pv.add(alive * bun.df_ko_0[r] * fix.payoff(self.kind, s));
                    }
                }
                break;
            }
            let pi = fix.payoff(self.kind, s);
            let surv_w = alive * survival;
            match self.ko_settlement_timing {
                KnockOutSettlementTiming::PeriodEnd => pv.add(surv_w * bun.df_pay_0[r] * pi),
                KnockOutSettlementTiming::ImmediateAtKnockOut { include_ko_fixing } => {
                    settle(&mut pv, acc, p_ko * bun.df_ko_0[r]);
                    if include_ko_fixing {
                        pv.add((alive * p_ko) * bun.df_ko_0[r] * pi);
                    }
                    if survival.val() != 1. || survival.has_nonzero_derivative_lanes() {
                        let prior = std::mem::take(&mut acc);
                        settle(&mut acc, prior, survival);
                    }
                    acc.add(surv_w * pi);
                    if self.p_end(idx) {
                        settle(&mut pv, acc, bun.df_pay_0[r]);
                        acc = OrderedSum::default();
                    }
                }
            }
            alive = surv_w;
        }
        pv.value() * self.position.sign()
    }

    // Work in log(S_first / barrier). Intersect survival regions before
    // integration to avoid fitting a spline across a digital jump. The second
    // result discounts any outstanding cash from the preceding observations.
    fn expected_block(
        &self,
        first: usize,
        rows: &[Observation<T>],
        b: &Bundle<T>,
        law: Transition<T>,
        has_open: bool,
        continuation: impl FnOnce(LogIv<T>, &[Observation<T>], bool) -> (T, T),
    ) -> (T, T) {
        let barrier = self.knock_out_barrier.unwrap();
        let up = self.kind == AccumulatorKind::Accumulator;
        let mut period = 0;
        let (mut pv, mut open) = (OrderedSum::default(), OrderedSum::default());
        let mut live = (None, None);
        for (i, &Observation { index, shift, df }) in rows.iter().enumerate() {
            let mut pay = |iv: LogIv<T>, end: usize, discount: T| {
                if has_open && period == 0 {
                    open.add(discount * law.probability(iv, barrier));
                }
                let mut cash = OrderedSum::default();
                for row in &rows[period..end] {
                    let fix = &self.fixings[first + row.index];
                    let observation = Transition {
                        start: law.start + row.shift,
                        ..law
                    };
                    let offset = log_ratio(barrier, fix.strike) + row.shift;
                    cash.add(self.exp_pay(fix, observation, shift_interval(iv, offset)));
                }
                settle(&mut pv, cash, discount);
            };
            if self.bar_on(first + index) {
                let below = (None, Some(-shift));
                let above = (Some(-shift), None);
                let (survive, ko) = if up { (below, above) } else { (above, below) };
                if let KnockOutSettlementTiming::ImmediateAtKnockOut { include_ko_fixing } =
                    self.ko_settlement_timing
                    && let Some(iv) = intersect_iv(live, ko)
                {
                    pay(iv, i + usize::from(include_ko_fixing), df * b.df_ko[index]);
                }
                live = intersect_iv(live, survive).unwrap();
            }
            if self.p_end(first + index)
                || self.ko_settlement_timing == KnockOutSettlementTiming::PeriodEnd
            {
                pay(live, i + 1, df * b.df_pay[index]);
                period = i + 1;
            }
        }
        let (rest, ob) = continuation(live, &rows[period..], has_open && period == 0);
        pv.add(rest);
        open.add(ob);
        (
            law.step.df_step * pv.value(),
            law.step.df_step * open.value(),
        )
    }

    /// Exact closed-form strip valuation ignoring the knock-out barrier.
    pub fn price_no_knockout_strip(
        &self,
        as_of: Date,
        spot: T,
        historical_fixings: &[(Date, T)],
        market: &DatedEquityMarket<T>,
    ) -> Result<T> {
        TapeScope::rollback_on_err(|| {
            self.validate()?;
            req(&[spot], true, "spot must be > 0")?;
            let hist = validate_hist(historical_fixings)?;
            check_out(self.strip(as_of, spot, &hist, 0, market)? * self.position.sign())
        })
    }

    /// 1D Markov log-spot cubic-spline + Gauss–Hermite / Gauss–Legendre backward induction.
    pub fn price_markov_grid(
        &self,
        as_of: Date,
        spot: T,
        historical_fixings: &[(Date, T)],
        market: &DatedEquityMarket<T>,
        config: &AccumulatorGridConfig,
    ) -> Result<T> {
        TapeScope::rollback_on_err(|| {
            let c = config;
            self.validate()?;
            req(&[spot], true, "spot must be > 0")?;
            check_grid::<T>(c.num_spot_nodes, 8, c.quad_points, c.num_std_devs)?;
            let st = self.replay(as_of, spot, historical_fixings, market, true)?;
            let (first, ko, mut fixed_pv, open_acc, has_open) = st;
            if ko || first >= self.fixings.len() {
                return check_out(fixed_pv.value() * self.position.sign());
            }
            let mut finish = |(cash, open_df)| {
                if has_open {
                    settle(&mut fixed_pv, open_acc, open_df);
                }
                fixed_pv.add(cash);
                check_out(fixed_pv.value() * self.position.sign())
            };
            let rem = self.fixings.len() - first;
            let dates = self.fixings[first..]
                .iter()
                .map(|f| (f.fixing_date, f.settlement_date, Some(f.ko_settlement_date)));
            let bun = build_bundle(as_of, dates, market)?;
            let has_bar = (first..self.fixings.len()).any(|j| self.bar_on(j));
            let axis = SpotGrid::new(spot, &bun, c.num_std_devs);
            let ln_s0 = axis.start;
            let sig_t = bun.total_var.sqrt();
            let up = self.kind == AccumulatorKind::Accumulator;
            let s0v = ln_s0.val();
            let ln_h = self.knock_out_barrier.map(|h| axis.coordinate(h));
            if has_bar && bun.single_move() {
                let law = axis.transition(spot, 0, ln_s0, bun.steps[0]);
                let rows: Vec<_> = bun.observations(0..rem).collect();
                return finish(self.expected_block(
                    first,
                    &rows,
                    &bun,
                    law,
                    has_open,
                    |_, _, _| (T::zero(), T::zero()),
                ));
            }
            let far = ln_h.is_none_or(|lh| {
                if up {
                    lh.val() > s0v + bun.max_asset_mu + Z_CUTOFF * sig_t
                } else {
                    lh.val() < s0v + bun.min_mu - Z_CUTOFF * sig_t
                }
            });
            if !has_bar || far {
                return finish((
                    self.strip(as_of, spot, &[], first, market)?,
                    bun.df_pay_0[0],
                ));
            }
            let ln_h = ln_h.unwrap();
            let hv = ln_h.val();
            let (f_lo, f_hi) = self.fixings[first..].iter().fold((hv, hv), |(lo, hi), f| {
                let lk = f.strike.val().ln();
                (lo.min(lk), hi.max(lk))
            });
            let (qr, ns) = (Quad::new(c.quad_points)?, c.num_spot_nodes);
            let (ylo, yhi) = axis.bounds(&bun, f_lo, f_hi, c.num_std_devs);
            let fg = Spline1D::new(clustered_offs(ns, yhi - ylo, 1.0, false));
            let fo = T::from_f64(ylo);
            // The relative grid follows the active barrier or the volatility
            // floor. Express its physical width as a stretch of the primal
            // spline so generation, interpolation and extrapolation agree.
            let span = if up {
                ln_h - ylo
            } else {
                T::from_f64(yhi) - ln_h
            };
            let width = if axis.base.is_none() {
                T::from_f64((span.val().max(2. * sig_t) * 2.).ceil() * 0.5)
            } else if span.val() >= 2. * sig_t {
                span
            } else {
                bun.steps
                    .iter()
                    .filter(|s| s.var.val() > 0.)
                    .fold(T::zero(), |sum, s| sum + s.var)
                    .sqrt()
                    * 2.
            };
            let stretch = width / width.val();
            let kg = Spline1D::new(clustered_offs(ns, width.val(), 1.35, up));
            let ko = if up { ln_h - width } else { ln_h };
            let g_for = |i| {
                if self.bar_on(i) {
                    (&kg, ko, stretch)
                } else {
                    (&fg, fo, T::one())
                }
            };
            let imm = matches!(
                self.ko_settlement_timing,
                KnockOutSettlementTiming::ImmediateAtKnockOut { .. }
            );
            let [mut cv, mut cm, mut bv, mut bm, mut nc, mut nb] =
                core::array::from_fn(|_| vec![T::zero(); ns]);

            let mut rows = Vec::new();
            for block in bun.blocks() {
                let (r, end) = (block.start, block.end - 1);
                let step = bun.steps[r];
                rows.clear();
                rows.extend(bun.observations(block));
                let last = rows.last().unwrap();
                let (gr, org, scale) = g_for(first + end);
                if end + 1 < rem {
                    gr.solve_m(&cv, &mut cm);
                }
                if imm && !self.p_end(first + end) {
                    gr.solve_m(&bv, &mut bm);
                }
                let need_b = imm
                    && if r == 0 {
                        has_open
                    } else {
                        !self.p_end(first + r - 1)
                    };
                let eval = |x: T| {
                    let law = axis.transition(spot, r, x, step);
                    self.expected_block(first, &rows, &bun, law, need_b, |live, pending, open| {
                        if end + 1 == rem {
                            return (T::zero(), T::zero());
                        }
                        let (mean, sig) = (x + step.mu, step.sigma);
                        let iv = shift_interval(live, ln_h);
                        let ec = |y| gr.eval(org, scale, &cv, &cm, y + last.shift, true);
                        let eb = |y| gr.eval(org, scale, &bv, &bm, y + last.shift, false);
                        let mut ev = T::zero();
                        // Cash in this period settles on a later knockout or at
                        // period end. Keep the continuation discount inside E[ ].
                        if pending.is_empty() {
                            ev = qr.exp(mean, sig, iv, None, ec);
                        }
                        for (i, row) in pending.iter().enumerate() {
                            let fix = &self.fixings[first + row.index];
                            let split = axis.coordinate(fix.strike) - row.shift;
                            ev += qr.exp(mean, sig, iv, Some(split), |y| {
                                let cash =
                                    fix.payoff(self.kind, axis.fixing(y + row.shift)) * eb(y);
                                if i == 0 { cash + ec(y) } else { cash }
                            });
                        }
                        let ob = if open {
                            qr.exp(mean, sig, iv, None, eb)
                        } else {
                            T::zero()
                        };
                        (last.df * ev, last.df * ob)
                    })
                };
                if r == 0 {
                    return finish(eval(ln_s0));
                }
                let (gp, op, scale) = g_for(first + r - 1);
                for i in 0..ns {
                    let (ev, eb) = eval(op + scale * gp.offs[i]);
                    nc[i] = ev;
                    if need_b {
                        nb[i] = eb;
                    }
                }
                std::mem::swap(&mut cv, &mut nc);
                if need_b {
                    std::mem::swap(&mut bv, &mut nb);
                }
            }
            unreachable!()
        })
    }

    /// Common-random-number `<T: Real>` Monte Carlo pricer with optional $C^2$ barrier smoothing.
    pub fn price_mc(
        &self,
        as_of: Date,
        spot: T,
        historical_fixings: &[(Date, T)],
        market: &DatedEquityMarket<T>,
        config: &AccumulatorMcConfig,
    ) -> Result<ExoticMcValuation<T>> {
        TapeScope::rollback_on_err(|| {
            let c = config;
            self.validate()?;
            req(&[spot], true, "spot must be > 0")?;
            check_mc(c.num_paths, &[c.barrier_smoothing_eps])?;
            let st = self.replay(as_of, spot, historical_fixings, market, false)?;
            if st.1 || st.0 >= self.fixings.len() {
                return zero_mc(st.2.value() * self.position.sign());
            }
            let dates = self.fixings[st.0..]
                .iter()
                .map(|f| (f.fixing_date, f.settlement_date, Some(f.ko_settlement_date)));
            let bun = build_bundle(as_of, dates, market)?;
            let mc = (c.num_paths, c.seed, c.antithetic);
            run_mc(bun.steps.len(), mc, |z, s| {
                self.sim(spot, &st, &bun, z, s, c.barrier_smoothing_eps)
            })
        })
    }
}

// =============================================================================
// 2. Dated Target Redemption Forward (TARF)
// =============================================================================

/// Client trade direction for [`DatedTarf`]: `Buy` (`+1`, gains if $S > K$) vs `Sell` (`-1`, gains if $S < K$).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TarfDirection {
    #[default]
    Buy,
    Sell,
}
impl TarfDirection {
    #[inline]
    pub fn sign(self) -> f64 {
        if matches!(self, Self::Buy) { 1.0 } else { -1.0 }
    }
}

/// Valuation perspective for [`DatedTarf`]: client (`Long`, `+1`) vs dealer (`Short`, `-1`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TarfPosition {
    #[default]
    Long,
    Short,
}
impl TarfPosition {
    #[inline]
    pub fn sign(self) -> f64 {
        if self == Self::Long { 1.0 } else { -1.0 }
    }
}

/// Final-coupon payout rule when cumulative positive client gain reaches `target_cap`
/// (`Long` dominance: `KnockOutNoFinalPay <= ExactCap <= FullFinalCoupon`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TargetRedemptionCapMode {
    #[default]
    ExactCap,
    FullFinalCoupon,
    KnockOutNoFinalPay,
}

/// Optional per-period European knock-in or corridor range barrier on a [`TarfFixing`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum TarfPeriodBarrier<T: Real = f64> {
    #[default]
    None,
    DownsideKnockIn {
        level: T,
    },
    /// Both endpoints are included. Positive smoothing uses one relative
    /// perturbation of both barriers, so a collapsing interval has zero mass.
    Range {
        lower: T,
        upper: T,
    },
}

/// Single fixing-period specification in a [`DatedTarf`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TarfFixing<T: Real = f64> {
    pub fixing_date: Date,
    pub settlement_date: Date,
    pub strike: T,
    pub notional: T,
    pub upside_leverage: T,
    pub downside_leverage: T,
    pub barrier: TarfPeriodBarrier<T>,
}

impl<T: Real> TarfFixing<T> {
    pub fn new(
        fixing_date: Date,
        settlement_date: Date,
        strike: T,
        notional: T,
        upside_leverage: T,
        downside_leverage: T,
    ) -> Self {
        Self {
            fixing_date,
            settlement_date,
            strike,
            notional,
            upside_leverage,
            downside_leverage,
            barrier: TarfPeriodBarrier::None,
        }
    }
    pub fn with_barrier(mut self, barrier: TarfPeriodBarrier<T>) -> Self {
        self.barrier = barrier;
        self
    }

    #[inline]
    fn raw_payoff(&self, dir: TarfDirection, spot: FixingPrice<T>, eps: f64) -> T {
        let s = spot.gap(self.strike) * dir.sign();
        let (up, dn) = match self.barrier {
            TarfPeriodBarrier::None => (T::one(), T::one()),
            TarfPeriodBarrier::DownsideKnockIn { level } => {
                (T::one(), spot.event(level, dir == TarfDirection::Sell, eps))
            }
            TarfPeriodBarrier::Range { lower, upper } => {
                let w = spot.in_range(lower, upper, eps);
                (w, w)
            }
        };
        self.cash(self.upside_leverage, s.max_val(T::zero()), up)
            - self.cash(self.downside_leverage, (-s).max_val(T::zero()), dn)
    }

    #[inline]
    fn cash(&self, lev: T, gap: T, weight: T) -> T {
        if weight.val() == 0. && !weight.has_nonzero_derivative_lanes() {
            return T::zero();
        }
        let scale = self.notional.val() * lev.val();
        if (scale.is_normal() || lev.val() == 0.) && (scale * gap.val()).is_finite() {
            self.notional * lev * gap * weight
        } else {
            // A finite coupon can have an unrepresentable intermediate scale.
            T::sum_products(&[(
                ql_ad::ScaledJetCoeff::from_f64(1.),
                [self.notional, lev, gap, weight],
            )])
        }
    }

    // Centre a corridor on its nearest edge when the strike is outside.
    // Even adjacent quotes then have distinct log coordinates.
    fn anchor(&self) -> T {
        match self.barrier {
            TarfPeriodBarrier::Range { lower, .. } if self.strike.val() < lower.val() => lower,
            TarfPeriodBarrier::Range { upper, .. } if self.strike.val() > upper.val() => upper,
            _ => self.strike,
        }
    }

    fn leg(&self, law: Transition<T>, iv: LogIv<T>, leverage: T) -> T {
        let anchor = self.anchor();
        let mut gap = law.linear(iv, T::one(), anchor);
        if anchor.val() != self.strike.val() {
            gap += (anchor - self.strike) * law.probability(iv, anchor);
        }
        self.cash(leverage, gap, T::one())
    }

    fn log_ivs(&self, dir: TarfDirection) -> (Option<LogIv<T>>, Option<LogIv<T>>) {
        let anchor = self.anchor();
        let k = if anchor.val() == self.strike.val() {
            T::zero()
        } else {
            log_ratio(self.strike, anchor)
        };
        let buy = dir == TarfDirection::Buy;
        let (lo, hi) = match self.barrier {
            TarfPeriodBarrier::None => (Some((None, Some(k))), Some((Some(k), None))),
            TarfPeriodBarrier::DownsideKnockIn { level } => {
                let b = log_ratio(level, self.strike);
                return if buy {
                    (Some((None, Some(b))), Some((Some(k), None)))
                } else {
                    (Some((Some(b), None)), Some((None, Some(k))))
                };
            }
            TarfPeriodBarrier::Range { lower, upper } => {
                let r = (
                    (lower.val() > 0.0).then(|| log_ratio(lower, anchor)),
                    Some(log_ratio(upper, anchor)),
                );
                (
                    intersect_iv(r, (None, Some(k))),
                    intersect_iv(r, (Some(k), None)),
                )
            }
        };
        if buy { (lo, hi) } else { (hi, lo) }
    }

    fn bounds_gain(&self, dir: TarfDirection, spot: f64, upper_move: f64) -> (f64, f64, f64) {
        let k = self.strike.val();
        let sc = self.notional.val() * self.upside_leverage.val();
        let (mut lo, mut hi, mut top, mut bot) = (k.ln(), k.ln(), f64::INFINITY, 0.0);
        match self.barrier {
            TarfPeriodBarrier::None => {}
            TarfPeriodBarrier::DownsideKnockIn { level } => {
                let b = level.val().ln();
                (lo, hi) = (lo.min(b), hi.max(b));
            }
            TarfPeriodBarrier::Range { lower, upper } => {
                (bot, top) = (lower.val().max(0.0), upper.val());
                lo = if bot > 0.0 { lo.min(bot.ln()) } else { lo };
                hi = hi.max(upper.val().ln());
            }
        }
        let span = if dir == TarfDirection::Buy {
            forward_gap(spot, k, upper_move, spot_from_log_return(spot, upper_move)).min(top - k)
        } else {
            k - bot
        };
        let gain = if sc.is_normal() {
            sc * span.max(0.)
        } else {
            f64::sum_products(&[(
                ql_ad::ScaledJetCoeff::from_f64(1.),
                [
                    self.notional.val(),
                    self.upside_leverage.val(),
                    span.max(0.),
                ],
            )])
        };
        (lo, hi, gain)
    }
}

/// Configuration for the 2D $(S, A)$ Markov state-grid backward quadrature TARF engine.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TarfGridConfig {
    pub num_spot_nodes: usize,
    pub num_accrual_nodes: usize,
    pub quad_points: usize,
    pub num_std_devs: f64,
}
impl Default for TarfGridConfig {
    fn default() -> Self {
        Self {
            num_spot_nodes: 56,
            num_accrual_nodes: 25,
            quad_points: 16,
            num_std_devs: 8.0,
        }
    }
}

/// Configuration for the common-random-number `<T: Real>` Monte Carlo TARF engine.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TarfMcConfig {
    pub num_paths: usize,
    pub seed: u64,
    pub antithetic: bool,
    pub target_smoothing_eps: f64,
    pub barrier_smoothing_eps: f64,
}
impl Default for TarfMcConfig {
    fn default() -> Self {
        Self {
            num_paths: 50_000,
            seed: 42,
            antithetic: true,
            target_smoothing_eps: 0.0,
            barrier_smoothing_eps: 0.0,
        }
    }
}

/// Dated Target Redemption Forward (TARF) contract over [`DatedEquityMarket`].
#[derive(Clone, Debug, PartialEq)]
pub struct DatedTarf<T: Real = f64> {
    pub direction: TarfDirection,
    pub position: TarfPosition,
    pub fixings: Vec<TarfFixing<T>>,
    pub target_cap: T,
    pub initial_accrued_gain: T,
    pub cap_mode: TargetRedemptionCapMode,
}

#[derive(Clone, Copy)]
struct TarfState<T: Real> {
    first: usize,
    accrued: OrderedSum<T>,
    pv: OrderedSum<T>,
}

impl<T: Real> TarfState<T> {
    fn room(&self, target: T) -> T {
        let (sum, low) = self.accrued.split_value();
        (target - sum) - low
    }
}

fn split_cap<T: Real>(
    dir: TarfDirection,
    uiv: LogIv<T>,
    fix: &TarfFixing<T>,
    rem: T,
) -> (Option<LogIv<T>>, Option<LogIv<T>>) {
    if fix.upside_leverage.val() == 0. {
        return (Some(uiv), None);
    }
    let buy = dir == TarfDirection::Buy;
    let k = fix.strike;
    let anchor = fix.anchor();
    let change = if (fix.notional.val() * fix.upside_leverage.val()).is_normal() {
        rem / (fix.notional * fix.upside_leverage)
    } else {
        rem / fix.notional / fix.upside_leverage
    };
    if !buy && change.val() >= k.val() {
        return (Some(uiv), None);
    }
    let gap = (k - anchor) + change * dir.sign();
    let y = Some(if gap.val().abs() <= 0.5 * anchor.val() {
        (gap / anchor).ln_1p()
    } else if change.val() > k.val() {
        log_ratio(change, anchor) + (k / change).ln_1p()
    } else if buy {
        log_ratio(k, anchor) + (change / k).ln_1p()
    } else {
        log_ratio(k - change, anchor)
    });
    let (lo, hi) = (intersect_iv(uiv, (None, y)), intersect_iv(uiv, (y, None)));
    if buy { (lo, hi) } else { (hi, lo) }
}

// Within a block every observation is a deterministic multiple of the
// first. Split only at gain boundaries. A loss never consumes the cap.
struct ProjectedCoupon<T: Real> {
    fixing: TarfFixing<T>,
    shift: T,
    anchor: T,
    gain: Option<LogIv<T>>,
    loss: Option<LogIv<T>>,
    forward: T,
    gap: T,
    df: T,
}

struct TarfBlock<T: Real> {
    coupons: Vec<ProjectedCoupon<T>>,
    cuts: Vec<T>,
    direction: TarfDirection,
    mode: TargetRedemptionCapMode,
    reference: T,
    discount: T,
}

impl<T: Real> TarfBlock<T> {
    fn new(
        trade: &DatedTarf<T>,
        first: usize,
        b: &Bundle<T>,
        block: std::ops::Range<usize>,
    ) -> Self {
        let reference = trade.fixings[first + block.start].anchor();
        let mut cuts = Vec::new();
        let mut coupons = Vec::with_capacity(block.len());
        let mut discount = T::one();
        for Observation { index, shift, df } in b.observations(block) {
            let fixing = trade.fixings[first + index];
            let anchor = log_ratio(fixing.anchor(), reference) - shift;
            let (loss, gain) = fixing.log_ivs(trade.direction);
            let gain = gain.map(|iv| {
                let bounds = shift_interval(iv, anchor);
                cuts.extend([bounds.0, bounds.1].into_iter().flatten());
                bounds
            });
            let forward = spot_from_log_return(reference, shift);
            coupons.push(ProjectedCoupon {
                fixing,
                shift,
                anchor,
                loss,
                gain,
                forward,
                gap: forward_gap(reference, fixing.strike, shift, forward),
                df: df * b.df_pay[index],
            });
            discount = df;
        }
        cuts.sort_by(|x, y| x.val().total_cmp(&y.val()));
        cuts.dedup_by(|a, b| a.val() == b.val());
        Self {
            coupons,
            cuts,
            direction: trade.direction,
            mode: trade.cap_mode,
            reference,
            discount,
        }
    }

    fn expected(
        &self,
        basis: Transition<T>,
        room: T,
        mut continuation: impl FnMut(LogIv<T>, T, T) -> T,
    ) -> T {
        let buy = self.direction == TarfDirection::Buy;
        let sgn = self.direction.sign();
        let mut pv = OrderedSum::default();
        let mut left = None;
        'cell: for right in self.cuts.iter().copied().map(Some).chain([None]) {
            let mut live = (left, right);
            left = right;
            // Accrued gain = intercept + exposure * (exp(log_return) - 1).
            let mut intercept = T::zero();
            let mut exposure = T::zero();
            for c in &self.coupons {
                let fix = c.fixing;
                let law = Transition {
                    start: basis.start + c.shift,
                    ..basis
                };
                if c.gain.is_none_or(|iv| intersect_iv(live, iv).is_none()) {
                    if let Some(iv) = c
                        .loss
                        .and_then(|iv| intersect_iv(iv, shift_interval(live, -c.anchor)))
                    {
                        let scale = fix.downside_leverage * sgn;
                        pv.add(c.df * fix.leg(law, iv, scale));
                    }
                    continue;
                }
                let scale = fix.upside_leverage * sgn;
                let pay = |iv| c.df * fix.leg(law, shift_interval(iv, -c.anchor), scale);
                let next = intercept + fix.cash(scale, c.gap, T::one());
                let slope = exposure + fix.cash(scale, c.forward, T::one());
                let (survive, ko) = if self.coupons.len() == 1 {
                    split_cap(self.direction, live, &fix, room)
                } else if slope.val() == 0. {
                    (Some(live), None)
                } else {
                    let x = (room - next) / slope;
                    if x.val() <= -1. {
                        if buy {
                            (None, Some(live))
                        } else {
                            (Some(live), None)
                        }
                    } else {
                        let bound = Some(x.ln_1p());
                        let low = intersect_iv(live, (None, bound));
                        let high = intersect_iv(live, (bound, None));
                        if buy { (low, high) } else { (high, low) }
                    }
                };
                if let Some(iv) = ko {
                    let cf = match self.mode {
                        TargetRedemptionCapMode::KnockOutNoFinalPay => T::zero(),
                        TargetRedemptionCapMode::FullFinalCoupon => pay(iv),
                        TargetRedemptionCapMode::ExactCap => {
                            let mut remaining =
                                (room - intercept) * basis.probability(iv, self.reference);
                            if exposure.val() != 0. || exposure.has_nonzero_derivative_lanes() {
                                let change = basis.linear(iv, T::one(), self.reference);
                                remaining -= mul_ratio(exposure, change, self.reference);
                            }
                            c.df * remaining
                        }
                    };
                    pv.add(cf);
                }
                let Some(keep) = survive else {
                    continue 'cell;
                };
                pv.add(pay(keep));
                live = keep;
                (intercept, exposure) = (next, slope);
            }
            pv.add(continuation(live, intercept, exposure));
        }
        basis.step.df_step * pv.value()
    }
}

impl<T: Real> DatedTarf<T> {
    pub fn new(
        direction: TarfDirection,
        position: TarfPosition,
        fixings: Vec<TarfFixing<T>>,
        target_cap: T,
        cap_mode: TargetRedemptionCapMode,
    ) -> Result<Self> {
        TapeScope::rollback_on_err(|| {
            let t = Self {
                direction,
                position,
                fixings,
                target_cap,
                initial_accrued_gain: T::zero(),
                cap_mode,
            };
            t.validate()?;
            Ok(t)
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn uniform(
        direction: TarfDirection,
        position: TarfPosition,
        schedule: &[(Date, Date)],
        strike: T,
        notional: T,
        upside_leverage: T,
        downside_leverage: T,
        target_cap: T,
        cap_mode: TargetRedemptionCapMode,
    ) -> Result<Self> {
        let fx = schedule
            .iter()
            .map(|&(f, s)| {
                TarfFixing::new(f, s, strike, notional, upside_leverage, downside_leverage)
            })
            .collect();
        Self::new(direction, position, fx, target_cap, cap_mode)
    }

    pub fn with_initial_accrued_gain(mut self, initial_accrued_gain: T) -> Result<Self> {
        TapeScope::rollback_on_err(|| {
            self.initial_accrued_gain = initial_accrued_gain;
            self.validate()?;
            Ok(self)
        })
    }
    pub fn with_cap_mode(mut self, cap_mode: TargetRedemptionCapMode) -> Self {
        self.cap_mode = cap_mode;
        self
    }

    pub fn validate(&self) -> Result<()> {
        TapeScope::rollback_on_err(|| {
            validate_dates(
                self.fixings
                    .iter()
                    .map(|f| (f.fixing_date, f.settlement_date)),
            )?;
            req(&[self.target_cap], true, "target_cap must be > 0")?;
            req(&[self.initial_accrued_gain], false, "accrued < 0")?;
            let buy = self.direction == TarfDirection::Buy;
            for f in &self.fixings {
                req(&[f.strike, f.notional], true, "strike/notional <= 0")?;
                req(&[f.upside_leverage, f.downside_leverage], false, "lev < 0")?;
                match f.barrier {
                    TarfPeriodBarrier::None => {}
                    TarfPeriodBarrier::DownsideKnockIn { level } => {
                        req(&[level], true, "DownsideKnockIn level <= 0")?;
                        if (buy && level.val() > f.strike.val())
                            || (!buy && level.val() < f.strike.val())
                        {
                            return Err(inv("DownsideKnockIn level on wrong side of strike"));
                        }
                    }
                    TarfPeriodBarrier::Range { lower, upper } => {
                        req(&[lower], false, "Range lower < 0")?;
                        req(&[upper], true, "Range upper <= 0")?;
                        if lower.val() >= upper.val() {
                            return Err(inv("Range requires lower < upper"));
                        }
                    }
                }
            }
            Ok(())
        })
    }

    fn exp_uncapped(&self, fix: &TarfFixing<T>, law: Transition<T>) -> T {
        if matches!(fix.barrier, TarfPeriodBarrier::None) {
            let (mut left, mut right) = (fix.downside_leverage, fix.upside_leverage);
            if self.direction == TarfDirection::Sell {
                std::mem::swap(&mut left, &mut right);
            }
            return law.two_slopes(fix.strike, left, right) * fix.notional * self.direction.sign();
        }
        let (dn_iv, up_iv) = fix.log_ivs(self.direction);
        let sgn = self.direction.sign();
        let leg = |iv: Option<LogIv<T>>, lev: T| {
            iv.map_or(T::zero(), |s| {
                let c1 = lev * sgn;
                fix.leg(law, s, c1)
            })
        };
        leg(dn_iv, fix.downside_leverage) + leg(up_iv, fix.upside_leverage)
    }

    fn cashflow(&self, payoff: T, remaining: T, redeemed: bool) -> T {
        match (redeemed, self.cap_mode) {
            (true, TargetRedemptionCapMode::ExactCap) => remaining,
            (true, TargetRedemptionCapMode::KnockOutNoFinalPay) => T::zero(),
            _ => payoff,
        }
    }

    fn credit(&self, state: &mut TarfState<T>, payoff: T) -> (T, bool) {
        let room = state.room(self.target_cap);
        // An overflowing positive total already determines redemption.
        if (state.accrued.split_value().0.val() + payoff.val()) == f64::INFINITY {
            return (self.cashflow(payoff, room, true), true);
        }
        state.accrued.add(payoff.max_val(T::zero()));
        // Compare before rounding the cumulative gain back onto the target.
        let (sum, low) = state.accrued.split_value();
        let redeemed = self.target_cap.val() - sum.val() <= low.val();
        (self.cashflow(payoff, room, redeemed), redeemed)
    }

    fn strip(
        &self,
        d: Date,
        s: T,
        h: &[(Date, T)],
        i: usize,
        m: &DatedEquityMarket<T>,
    ) -> Result<T> {
        strip_pv(
            d,
            s,
            h,
            m,
            &self.fixings[i..],
            |f| (f.fixing_date, f.settlement_date),
            |f, x| f.raw_payoff(self.direction, x, 0.0),
            |f, law| self.exp_uncapped(f, law),
        )
    }

    fn replay(
        &self,
        as_of: Date,
        spot: T,
        hfix: &[(Date, T)],
        m: &DatedEquityMarket<T>,
        project: bool,
    ) -> Result<TarfState<T>> {
        let mut next_spot = replay_spots(as_of, spot, hfix, project.then_some(m))?;
        let mut state = TarfState {
            first: self.fixings.len(),
            accrued: OrderedSum::default(),
            pv: OrderedSum::default(),
        };
        state.accrued.add(self.initial_accrued_gain);
        if self.initial_accrued_gain.val() >= self.target_cap.val() {
            return Ok(state);
        }
        let df = |d: Date| m.risk_free.relative_discount(as_of, d);
        for (j, fix) in self.fixings.iter().enumerate() {
            let Some(sf) = next_spot(fix.fixing_date)? else {
                state.first = j;
                break;
            };
            let pi = fix.raw_payoff(self.direction, sf, 0.0);
            let (cf, redeemed) = self.credit(&mut state, pi);
            if fix.settlement_date >= as_of {
                state.pv.add(cf * df(fix.settlement_date)?);
            }
            if redeemed {
                break;
            }
        }
        Ok(state)
    }

    #[allow(clippy::too_many_arguments)]
    fn sim(
        &self,
        spot: T,
        mut st: TarfState<T>,
        bun: &Bundle<T>,
        z: &[f64],
        sz: f64,
        t_eps: f64,
        b_eps: f64,
    ) -> T {
        let span = st.room(self.target_cap);
        let inv_s = (t_eps > 0. && span.val().is_normal()).then(|| T::one() / span);
        let (mut s, mut up, mut ap) = (FixingPrice::from(spot), T::zero(), T::one());
        let mut previous = (T::zero(), T::one());
        for (r, &step) in bun.steps.iter().enumerate() {
            let fix = &self.fixings[st.first + r];
            s = s.advance(step.mu + step.sigma * (sz * z[r]));
            let pi = fix.raw_payoff(self.direction, s, b_eps);
            if t_eps == 0. {
                // Compare in cash units. Scaling by the inverse cap can turn
                // an exact redemption into a continuation through roundoff.
                let (cf, redeemed) = self.credit(&mut st, pi);
                st.pv.add(bun.df_pay_0[r] * cf);
                if redeemed {
                    break;
                }
                continue;
            }
            let gain = pi.max_val(T::zero());
            let du = inv_s.map_or_else(|| gain / span, |inv| gain * inv);
            let un = up + du;
            let an = T::one().smooth_heaviside_c2(un, t_eps);
            let stopped = an.val() == 0. && !an.has_nonzero_derivative_lanes();
            if stopped && self.cap_mode == TargetRedemptionCapMode::KnockOutNoFinalPay {
                break;
            }
            let cf = match self.cap_mode {
                TargetRedemptionCapMode::ExactCap => {
                    let next = smooth_cap_int(un, t_eps);
                    let due = if un.val() <= 1. - t_eps {
                        gain
                    } else if du.val() <= f64::EPSILON.sqrt() * t_eps {
                        // A small final coupon can vanish in a difference of antiderivatives.
                        gain * T::one().smooth_heaviside_c2(up + du * 0.5, t_eps)
                    } else if up.val() > 0.5 {
                        span * (previous.1 - next.1)
                    } else {
                        span * (next.0 - previous.0)
                    };
                    previous = next;
                    due + ap * pi.min_val(T::zero())
                }
                TargetRedemptionCapMode::FullFinalCoupon => ap * pi,
                TargetRedemptionCapMode::KnockOutNoFinalPay => an * pi,
            };
            st.pv.add(bun.df_pay_0[r] * cf);
            if stopped {
                break;
            }
            up = un;
            ap = an;
        }
        st.pv.value() * self.position.sign()
    }

    /// Exact closed-form strip valuation ignoring the target cap ($T_{\text{cap}} \to \infty$).
    pub fn price_uncapped_strip(
        &self,
        as_of: Date,
        spot: T,
        historical_fixings: &[(Date, T)],
        market: &DatedEquityMarket<T>,
    ) -> Result<T> {
        TapeScope::rollback_on_err(|| {
            self.validate()?;
            req(&[spot], true, "spot must be > 0")?;
            let hist = validate_hist(historical_fixings)?;
            check_out(self.strip(as_of, spot, &hist, 0, market)? * self.position.sign())
        })
    }

    /// 2D $(S, A)$ Markov state-grid bicubic-spline backward quadrature pricer (`<T: Real>` AD-compatible).
    pub fn price_markov_grid(
        &self,
        as_of: Date,
        spot: T,
        historical_fixings: &[(Date, T)],
        market: &DatedEquityMarket<T>,
        config: &TarfGridConfig,
    ) -> Result<T> {
        TapeScope::rollback_on_err(|| {
            let c = config;
            self.validate()?;
            req(&[spot], true, "spot must be > 0")?;
            check_grid::<T>(
                c.num_spot_nodes,
                c.num_accrual_nodes,
                c.quad_points,
                c.num_std_devs,
            )?;
            let st = self.replay(as_of, spot, historical_fixings, market, true)?;
            let first = st.first;
            let finish = |cash| {
                let mut total = st.pv;
                total.add(cash);
                check_out(total.value() * self.position.sign())
            };
            if first >= self.fixings.len() {
                return finish(T::zero());
            }
            let rem = self.fixings.len() - first;
            let dates = self.fixings[first..]
                .iter()
                .map(|f| (f.fixing_date, f.settlement_date, None));
            let bun = build_bundle(as_of, dates, market)?;
            let axis = SpotGrid::new(spot, &bun, c.num_std_devs);
            let ln_s0 = axis.start;
            let sig_t = bun.total_var.sqrt();
            let cap_span = st.room(self.target_cap);
            if bun.single_move() {
                let law = axis.transition(spot, 0, ln_s0, bun.steps[0]);
                if rem == 1 {
                    let fix = &self.fixings[first];
                    let ko = fix
                        .log_ivs(self.direction)
                        .1
                        .and_then(|iv| split_cap(self.direction, iv, fix, cap_span).1);
                    let full = self.cap_mode == TargetRedemptionCapMode::FullFinalCoupon;
                    if full || ko.is_none_or(|iv| law.distant_tail(iv, fix.anchor())) {
                        let mut cash = self.exp_uncapped(fix, law);
                        if !full && let Some(iv) = ko {
                            cash -= fix.leg(law, iv, fix.upside_leverage * self.direction.sign());
                            if self.cap_mode == TargetRedemptionCapMode::ExactCap {
                                cash += cap_span * law.probability(iv, fix.anchor());
                            }
                        }
                        return finish(bun.df_pay_0[0] * cash);
                    }
                }
                let block = TarfBlock::new(self, first, &bun, 0..rem);
                let pv = block.expected(law, cap_span, |_, _, _| T::zero());
                return finish(pv);
            }
            let upper_move = bun.max_asset_mu + Z_CUTOFF * sig_t;
            let (f_lo, f_hi, max_gain) = self.fixings[first..].iter().fold(
                (f64::INFINITY, f64::NEG_INFINITY, 0.0),
                |(lo, hi, mg), f| {
                    let (fl, fh, g) = f.bounds_gain(self.direction, spot.val(), upper_move);
                    (lo.min(fl), hi.max(fh), mg + g)
                },
            );
            if max_gain < cap_span.val() {
                return finish(self.strip(as_of, spot, &[], first, market)?);
            }

            let qr = Quad::new(c.quad_points)?;
            let (ny, nu) = (c.num_spot_nodes, c.num_accrual_nodes);
            let (ylo, yhi) = axis.bounds(&bun, f_lo, f_hi, c.num_std_devs);
            let yg = Spline1D::new(clustered_offs(ny, yhi - ylo, 1.0, false));
            let yo = T::from_f64(ylo);
            let mut uo: Vec<f64> = (0..nu)
                .map(|k| (std::f64::consts::FRAC_PI_2 * (k as f64 / (nu - 1) as f64)).sin())
                .collect();
            (uo[0], uo[nu - 1]) = (0.0, 1.0);
            let ug = Spline1D::new(uo);
            let nbuf = ny * nu;
            let [mut cont, mut next] = core::array::from_fn(|_| vec![T::zero(); nbuf]);
            let inv_span = cap_span.val().is_normal().then(|| T::one() / cap_span);
            let fraction = |cash: T| inv_span.map_or_else(|| cash / cap_span, |inv| cash * inv);
            for range in bun.blocks() {
                let (r, end) = (range.start, range.end);
                let step = bun.steps[r];
                let block = TarfBlock::new(self, first, &bun, range);
                let sp =
                    (end < rem).then(|| Bicubic2D::new(&yg, &ug, yo, std::mem::take(&mut cont)));
                let last = axis.coordinate(block.reference) + block.coupons.last().unwrap().shift;
                let eval = |x: T, u_m: f64, k: usize| -> T {
                    let law = axis.transition(spot, r, x, step);
                    let rem_cap = cap_span * (1.0 - u_m);
                    block.expected(law, rem_cap, |live, intercept, exposure| {
                        let Some(s2d) = &sp else { return T::zero() };
                        let mean = law.mean(block.reference);
                        let unchanged = [intercept, exposure]
                            .iter()
                            .all(|v| v.val() == 0. && !v.has_nonzero_derivative_lanes());
                        block.discount
                            * qr.exp(mean, step.sigma, live, None, |y| {
                                if unchanged {
                                    s2d.eval_u(last + y, k)
                                } else {
                                    let cash = intercept + exposure * y.exp_m1();
                                    s2d.eval(last + y, T::from_f64(u_m) + fraction(cash))
                                }
                            })
                    })
                };
                if r == 0 {
                    return finish(eval(ln_s0, 0.0, 0));
                }
                for i in 0..ny {
                    let x = yo + T::from_f64(yg.offs[i]);
                    for k in 0..nu {
                        next[i * nu + k] = eval(x, ug.offs[k], k);
                    }
                }
                if let Some(s) = sp {
                    cont = s.vals;
                }
                std::mem::swap(&mut cont, &mut next);
            }
            unreachable!()
        })
    }

    /// Common-random-number `<T: Real>` Monte Carlo pricer for [`DatedTarf`].
    pub fn price_mc(
        &self,
        as_of: Date,
        spot: T,
        historical_fixings: &[(Date, T)],
        market: &DatedEquityMarket<T>,
        config: &TarfMcConfig,
    ) -> Result<ExoticMcValuation<T>> {
        TapeScope::rollback_on_err(|| {
            let c = config;
            self.validate()?;
            req(&[spot], true, "spot must be > 0")?;
            check_mc(
                c.num_paths,
                &[c.target_smoothing_eps, c.barrier_smoothing_eps],
            )?;
            let st = self.replay(as_of, spot, historical_fixings, market, false)?;
            if st.first >= self.fixings.len() {
                return zero_mc(st.pv.value() * self.position.sign());
            }
            let dates = self.fixings[st.first..]
                .iter()
                .map(|f| (f.fixing_date, f.settlement_date, None));
            let bun = build_bundle(as_of, dates, market)?;
            let mc = (c.num_paths, c.seed, c.antithetic);
            run_mc(bun.steps.len(), mc, |z, s| {
                self.sim(
                    spot,
                    st,
                    &bun,
                    z,
                    s,
                    c.target_smoothing_eps,
                    c.barrier_smoothing_eps,
                )
            })
        })
    }
}
