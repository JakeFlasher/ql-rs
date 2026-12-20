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
use ql_math::sample_moments::AntitheticStats;
use ql_math::{GaussianQuadratureRule, MathError, PhiloxRng, probabilist_gauss_hermite};
use ql_time::Date;
use thiserror::Error;

const ZERO_VAR_TOL: f64 = 1e-30;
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
fn check_grid(ns: usize, nu: usize, qp: usize, nstd: f64) -> Result<()> {
    (ns >= 16 && nu >= 8 && qp >= 8 && nstd.is_finite() && nstd >= 4.0)
        .then_some(())
        .ok_or_else(|| inv("invalid grid config"))
}

#[inline]
fn snap_bounds<T: Real>(
    s0v: f64,
    bun: &Bundle<T>,
    f_lo: f64,
    f_hi: f64,
    nstd: f64,
    sig: f64,
) -> (f64, f64) {
    let spn = nstd * sig.max(0.15);
    let lo = (s0v + bun.min_mu - spn).min(f_lo - 2.0 * sig) - 0.25;
    let hi = (s0v + bun.max_mu + spn).max(f_hi + 2.0 * sig) + 0.25;
    ((lo * 2.0).floor() * 0.5, (hi * 2.0).ceil() * 0.5)
}

#[inline]
fn smooth_ge<T: Real>(x: T, thr: T, eps: f64) -> T {
    if eps <= 0.0 {
        T::from_f64((x.val() >= thr.val()) as u8 as f64)
    } else {
        x.smooth_heaviside_c2(thr, eps)
    }
}

/// Exact antiderivative $\Psi(u) = \int_0^u (1 - H_2(s; 1, \epsilon))\,ds$ ($C^3$-smooth for $\epsilon > 0$).
#[inline]
fn smooth_cap_int<T: Real>(u: T, eps: f64) -> T {
    if eps <= 0.0 {
        return u.min_val(T::one());
    }
    let uv = u.val();
    if uv <= 1.0 - eps {
        return u;
    }
    if uv >= 1.0 + eps {
        return T::one();
    }
    let v = (u - T::one()) / eps;
    let v2 = v * v;
    let v4 = v2 * v2;
    let p = T::from_f64(27.0 / 32.0) + v * 0.5 - v2 * (15.0 / 32.0) + v4 * (5.0 / 32.0)
        - (v4 * v2) * (1.0 / 32.0);
    T::from_f64(1.0 - eps) + p * eps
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

#[inline]
fn lognormal_lin<T: Real>(mean: T, sig: T, (a, b): LogIv<T>, c1: T, c0: T) -> T {
    if a.zip(b).is_some_and(|(av, bv)| bv.val() <= av.val()) {
        return T::zero();
    }
    if sig.val() <= ZERO_VAR_TOL {
        let ok = a.is_none_or(|v| mean.val() >= v.val()) && b.is_none_or(|v| mean.val() <= v.val());
        return if ok { c1 * mean.exp() + c0 } else { T::zero() };
    }
    let (inv_s, sh) = (T::one() / sig, sig * sig);
    let prob = cdf_diff(a.map(|v| (v - mean) * inv_s), b.map(|v| (v - mean) * inv_s));
    let se = (mean + sh * 0.5).exp()
        * cdf_diff(
            a.map(|v| (v - mean - sh) * inv_s),
            b.map(|v| (v - mean - sh) * inv_s),
        );
    c1 * se + c0 * prob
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
    mu: T,
    var: T,
    sigma: T,
}

fn build_step<T: Real>(d0: Date, d1: Date, m: &DatedEquityMarket<T>) -> Result<Step<T>> {
    let lr = m.risk_free.log_discount_change(d0, d1)?;
    let lq = m.carry.log_discount_change(d0, d1)?;
    let var = m.variance.variance_increment(d0, d1)?;
    let sigma = if var.val() <= ZERO_VAR_TOL {
        T::zero()
    } else {
        var.sqrt()
    };
    Ok(Step {
        df_step: lr.exp(),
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
    spot_pay: impl Fn(&F, T) -> T,
    fwd_pay: impl Fn(&F, T, T) -> T,
) -> Result<T> {
    let ln_s = spot.ln();
    let mut total = T::zero();
    for it in items {
        let (fd, sd) = dates(it);
        if sd < as_of {
            if fd < as_of {
                let _ = resolve_spot(hist, fd, as_of, spot)?;
            }
            continue;
        }
        let pay = if fd <= as_of {
            spot_pay(it, resolve_spot(hist, fd, as_of, spot)?)
        } else {
            let st = build_step(as_of, fd, m)?;
            fwd_pay(it, ln_s + st.mu, st.sigma)
        };
        total += m.risk_free.relative_discount(as_of, sd)? * pay;
    }
    Ok(total)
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
        if sig.val() <= ZERO_VAR_TOL {
            let ok =
                a.is_none_or(|v| mean.val() >= v.val()) && b.is_none_or(|v| mean.val() <= v.val());
            return if ok { f(mean) } else { T::zero() };
        }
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
    offs: Vec<f64>,
    h: Vec<f64>,
    cp: Vec<f64>,
    id: Vec<f64>,
}

impl Spline1D {
    fn new(offs: Vec<f64>) -> Self {
        let h: Vec<f64> = offs.windows(2).map(|w| w[1] - w[0]).collect();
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
        Self { offs, h, cp, id }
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
        let b = (s - T::from_f64(self.offs[i])) / self.h[i];
        let a = T::one() - b;
        let c = self.h[i] * self.h[i] / 6.0;
        (i, [a, b, (a * a * a - a) * c, (b * b * b - b) * c])
    }

    #[inline]
    fn eval_fn<T: Real>(&self, org: T, y: T, exp: bool, vm: impl Fn(usize) -> (T, T)) -> T {
        let s = y - org;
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
            return vb + sl * (dy.exp() - T::one());
        }
        let (i, w) = self.weights(s);
        let ((v0, m0), (v1, m1)) = (vm(i), vm(i + 1));
        w[0] * v0 + w[1] * v1 + w[2] * m0 + w[3] * m1
    }

    #[inline]
    fn eval<T: Real>(&self, org: T, vals: &[T], m: &[T], y: T, exp: bool) -> T {
        self.eval_fn(org, y, exp, |i| (vals[i], m[i]))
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
        self.yg.eval_fn(self.yo, y, true, |i| {
            (r(&self.vals, &self.mu, i), r(&self.my, &self.myu, i))
        })
    }

    #[inline]
    fn eval_u(&self, y: T, m: usize) -> T {
        let nu = self.ug.offs.len();
        self.yg.eval_fn(self.yo, y, true, |i| {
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
    let (mut z, mut sum) = (vec![0.0; dim], T::zero());
    let mut stats = AntitheticStats::new(anti);
    let numerical = |_| AccumulatorTarfError::Numerical;
    for g in 0..ng {
        for (step, ch) in z.chunks_mut(4).enumerate() {
            ch.copy_from_slice(&rng.normal4(g as u64, step as u32)[..ch.len()]);
        }
        let mut payoff = sim(&z, 1.0);
        stats.push(payoff.val()).map_err(numerical)?;
        if anti && g < np / 2 {
            let other = sim(&z, -1.0);
            stats.push(other.val()).map_err(numerical)?;
            payoff += other;
        }
        // Keep the paired AD sum in pair units, including a half-weight singleton.
        sum += if anti { payoff * 0.5 } else { payoff };
    }
    let weight = if anti { 0.5 } else { 1.0 };
    let (_, std_error) = stats.finish().map_err(numerical)?;
    Ok(ExoticMcValuation {
        price: check_out(sum / (np as f64 * weight))?,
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
    fn payoff(&self, kind: AccumulatorKind, spot: T) -> T {
        let s = (spot - self.strike) * kind.sign();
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

type AccState<T> = (usize, bool, T, T, bool);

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
    #[inline]
    fn p_end(&self, i: usize) -> bool {
        i + 1 == self.fixings.len()
            || self.fixings[i + 1].settlement_date > self.fixings[i].settlement_date
    }

    fn exp_pay(&self, fix: &AccumulatorFixing<T>, mean: T, sig: T, iv: LogIv<T>) -> T {
        let k = fix.strike.ln();
        let sgn = self.kind.sign();
        let (ql, qh) = match self.kind {
            AccumulatorKind::Accumulator => (fix.geared_qty, fix.base_qty),
            AccumulatorKind::Decumulator => (fix.base_qty, fix.geared_qty),
        };
        let leg = |sub: Option<LogIv<T>>, q: T| {
            sub.map_or(T::zero(), |s| {
                lognormal_lin(mean, sig, s, q * sgn, -q * sgn * fix.strike)
            })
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
            |f, mu, sg| self.exp_pay(f, mu, sg, (None, None)),
        )
    }

    fn replay(
        &self,
        as_of: Date,
        spot: T,
        hfix: &[(Date, T)],
        m: &DatedEquityMarket<T>,
    ) -> Result<AccState<T>> {
        let hist = validate_hist(hfix)?;
        let (mut fpv, mut acc, mut has, mut first) =
            (T::zero(), T::zero(), false, self.fixings.len());
        let up = self.kind == AccumulatorKind::Accumulator;
        let df = |d: Date| m.risk_free.relative_discount(as_of, d);
        for (j, fix) in self.fixings.iter().enumerate() {
            if fix.fixing_date > as_of {
                first = j;
                break;
            }
            let sf = resolve_spot(&hist, fix.fixing_date, as_of, spot)?;
            let hit = self.bar_on(j)
                && self.knock_out_barrier.is_some_and(|h| {
                    if up {
                        sf.val() >= h.val()
                    } else {
                        sf.val() <= h.val()
                    }
                });
            if hit {
                match self.ko_settlement_timing {
                    KnockOutSettlementTiming::PeriodEnd if fix.settlement_date >= as_of && has => {
                        fpv += acc * df(fix.settlement_date)?;
                    }
                    KnockOutSettlementTiming::ImmediateAtKnockOut { include_ko_fixing }
                        if fix.ko_settlement_date >= as_of && (has || include_ko_fixing) =>
                    {
                        let tot = if include_ko_fixing {
                            acc + fix.payoff(self.kind, sf)
                        } else {
                            acc
                        };
                        fpv += tot * df(fix.ko_settlement_date)?;
                    }
                    _ => {}
                }
                return Ok((self.fixings.len(), true, fpv, T::zero(), false));
            }
            acc += fix.payoff(self.kind, sf);
            has = true;
            if self.p_end(j) {
                if fix.settlement_date >= as_of {
                    fpv += acc * df(fix.settlement_date)?;
                }
                (acc, has) = (T::zero(), false);
            }
        }
        let open = has
            && first > 0
            && first < self.fixings.len()
            && self.fixings[first].settlement_date == self.fixings[first - 1].settlement_date;
        if open && self.ko_settlement_timing == KnockOutSettlementTiming::PeriodEnd {
            let sd = self.fixings[first - 1].settlement_date;
            if sd >= as_of {
                fpv += acc * df(sd)?;
            }
            return Ok((first, false, fpv, T::zero(), false));
        }
        Ok((first, false, fpv, if open { acc } else { T::zero() }, open))
    }

    fn sim(&self, spot: T, st: &AccState<T>, bun: &Bundle<T>, z: &[f64], sz: f64, eps: f64) -> T {
        let (mut s, mut alive, mut pv, mut acc) = (spot, T::one(), st.2, st.3);
        let up = self.kind == AccumulatorKind::Accumulator;
        for (r, &step) in bun.steps.iter().enumerate() {
            let idx = st.0 + r;
            let fix = &self.fixings[idx];
            s *= (step.mu + step.sigma * (sz * z[r])).exp();
            let pi = fix.payoff(self.kind, s);
            let p_ko = if !self.bar_on(idx) {
                T::zero()
            } else {
                let h = self.knock_out_barrier.unwrap();
                if up {
                    smooth_ge(s / h, T::one(), eps)
                } else {
                    smooth_ge(T::one(), s / h, eps)
                }
            };
            let surv_w = alive * (T::one() - p_ko);
            match self.ko_settlement_timing {
                KnockOutSettlementTiming::PeriodEnd => pv += surv_w * bun.df_pay_0[r] * pi,
                KnockOutSettlementTiming::ImmediateAtKnockOut { include_ko_fixing } => {
                    pv += p_ko * acc * bun.df_ko_0[r];
                    if include_ko_fixing {
                        pv += (alive * p_ko) * bun.df_ko_0[r] * pi;
                    }
                    acc = (T::one() - p_ko) * acc + surv_w * pi;
                    if self.p_end(idx) {
                        pv += acc * bun.df_pay_0[r];
                        acc = T::zero();
                    }
                }
            }
            alive = surv_w;
        }
        pv * self.position.sign()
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

    /// Exact 1D Markov log-spot cubic-spline + Gauss–Hermite / Gauss–Legendre backward induction.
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
            check_grid(c.num_spot_nodes, 8, c.quad_points, c.num_std_devs)?;
            let st = self.replay(as_of, spot, historical_fixings, market)?;
            let (first, ko, fixed_pv, open_acc, has_open) = st;
            if ko || first >= self.fixings.len() {
                return check_out(fixed_pv * self.position.sign());
            }
            let rem = self.fixings.len() - first;
            let dates = self.fixings[first..]
                .iter()
                .map(|f| (f.fixing_date, f.settlement_date, Some(f.ko_settlement_date)));
            let bun = build_bundle(as_of, dates, market)?;
            let has_bar = (first..self.fixings.len()).any(|j| self.bar_on(j));
            if has_bar && bun.total_var <= ZERO_VAR_TOL {
                return check_out(self.sim(spot, &st, &bun, &vec![0.0; rem], 0.0, 0.0));
            }
            let ln_s0 = spot.ln();
            let sig_t = bun.total_var.sqrt();
            let up = self.kind == AccumulatorKind::Accumulator;
            let s0v = ln_s0.val();
            let ln_h = self.knock_out_barrier.map(|h| h.ln());
            let far = ln_h.is_none_or(|lh| {
                if up {
                    lh.val() > s0v + bun.max_mu + Z_CUTOFF * sig_t
                } else {
                    lh.val() < s0v + bun.min_mu - Z_CUTOFF * sig_t
                }
            });
            if !has_bar || far {
                let open_pv = if has_open {
                    open_acc
                        * market
                            .risk_free
                            .relative_discount(as_of, self.fixings[first].settlement_date)?
                } else {
                    T::zero()
                };
                let rest = self.strip(as_of, spot, &[], first, market)?;
                return check_out((fixed_pv + open_pv + rest) * self.position.sign());
            }
            let ln_h = ln_h.unwrap();
            let hv = ln_h.val();
            let (f_lo, f_hi) = self.fixings[first..].iter().fold((hv, hv), |(lo, hi), f| {
                let lk = f.strike.val().ln();
                (lo.min(lk), hi.max(lk))
            });
            let (qr, ns) = (Quad::new(c.quad_points)?, c.num_spot_nodes);
            let (ylo, yhi) = snap_bounds(s0v, &bun, f_lo, f_hi, c.num_std_devs, sig_t);
            let fg = Spline1D::new(clustered_offs(ns, yhi - ylo, 1.0, false));
            let fo = T::from_f64(ylo);
            let w_ko = ((if up { hv - ylo } else { yhi - hv }).max(2.0 * sig_t) * 2.0).ceil() * 0.5;
            let kg = Spline1D::new(clustered_offs(ns, w_ko, 1.35, up));
            let ko = if up { ln_h - T::from_f64(w_ko) } else { ln_h };
            let g_for = |i| if self.bar_on(i) { (&kg, ko) } else { (&fg, fo) };
            let (imm, inc_ko) = match self.ko_settlement_timing {
                KnockOutSettlementTiming::PeriodEnd => (false, false),
                KnockOutSettlementTiming::ImmediateAtKnockOut { include_ko_fixing } => {
                    (true, include_ko_fixing)
                }
            };
            let [mut cv, mut cm, mut bv, mut bm, mut nc, mut nb] =
                core::array::from_fn(|_| vec![T::zero(); ns]);
            let mut bc = Some(bun.df_pay[rem - 1]);

            for r in (0..rem).rev() {
                let ir = first + r;
                let (gr, org) = g_for(ir);
                if r + 1 < rem {
                    gr.solve_m(&cv, &mut cm);
                }
                if bc.is_none() {
                    gr.solve_m(&bv, &mut bm);
                }
                let same_p = r > 0
                    && self.fixings[ir].settlement_date == self.fixings[ir - 1].settlement_date;
                let need_b = imm && if r == 0 { has_open } else { same_p };
                let (act, last) = (self.bar_on(ir), r + 1 == rem);
                let (s_iv, k_iv) = match (act, up) {
                    (false, _) => ((None, None), (None, None)),
                    (true, true) => ((None, Some(ln_h)), (Some(ln_h), None)),
                    (true, false) => ((Some(ln_h), None), (None, Some(ln_h))),
                };
                let (fix, step, df_ko) = (&self.fixings[ir], bun.steps[r], bun.df_ko[r]);
                let ec = |y| gr.eval(org, &cv, &cm, y, true);
                let eb_fn = |y| gr.eval(org, &bv, &bm, y, false);
                let eval = |x: T| -> (T, T) {
                    let (mean, sig) = (x + step.mu, step.sigma);
                    let mut ev = if act && inc_ko {
                        df_ko * self.exp_pay(fix, mean, sig, k_iv)
                    } else {
                        T::zero()
                    };
                    if let Some(b_c) = bc {
                        ev += b_c * self.exp_pay(fix, mean, sig, s_iv);
                        if !last {
                            ev += qr.exp(mean, sig, s_iv, None, ec);
                        }
                    } else {
                        ev += qr.exp(mean, sig, s_iv, Some(fix.strike.ln()), |y| {
                            let p = fix.payoff(self.kind, y.exp()) * eb_fn(y);
                            if last { p } else { p + ec(y) }
                        });
                    }
                    let eb = if !need_b {
                        T::zero()
                    } else {
                        let kb = if act {
                            lognormal_lin(mean, sig, k_iv, T::zero(), df_ko)
                        } else {
                            T::zero()
                        };
                        let sb = match bc {
                            Some(b_c) => lognormal_lin(mean, sig, s_iv, T::zero(), b_c),
                            None => qr.exp(mean, sig, s_iv, None, eb_fn),
                        };
                        kb + sb
                    };
                    (step.df_step * ev, step.df_step * eb)
                };
                if r == 0 {
                    let (pv_f, ob) = eval(ln_s0);
                    let extra = if need_b { open_acc * ob } else { T::zero() };
                    return check_out((fixed_pv + pv_f + extra) * self.position.sign());
                }
                let (gp, op) = g_for(ir - 1);
                for i in 0..ns {
                    let (ev, eb) = eval(op + T::from_f64(gp.offs[i]));
                    nc[i] = ev;
                    if need_b {
                        nb[i] = eb;
                    }
                }
                std::mem::swap(&mut cv, &mut nc);
                if need_b {
                    std::mem::swap(&mut bv, &mut nb);
                    bc = None;
                } else {
                    bc = Some(bun.df_pay[r - 1]);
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
            let st = self.replay(as_of, spot, historical_fixings, market)?;
            if st.1 || st.0 >= self.fixings.len() {
                return zero_mc(st.2 * self.position.sign());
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
    fn raw_payoff(&self, dir: TarfDirection, spot: T, eps: f64) -> T {
        let s = (spot - self.strike) * dir.sign();
        let up = self.notional * self.upside_leverage * s.max_val(T::zero());
        let dn = self.notional * self.downside_leverage * (-s).max_val(T::zero());
        match self.barrier {
            TarfPeriodBarrier::None => up - dn,
            TarfPeriodBarrier::DownsideKnockIn { level } => {
                let ki = if dir == TarfDirection::Buy {
                    smooth_ge(T::one(), spot / level, eps)
                } else {
                    smooth_ge(spot / level, T::one(), eps)
                };
                up - dn * ki
            }
            TarfPeriodBarrier::Range { lower, upper } => {
                let lo = if lower.val() <= 0.0 {
                    T::one()
                } else {
                    smooth_ge(spot / lower, T::one(), eps)
                };
                (up - dn) * lo * smooth_ge(T::one(), spot / upper, eps)
            }
        }
    }

    fn log_ivs(&self, dir: TarfDirection) -> (Option<LogIv<T>>, Option<LogIv<T>>) {
        let (k, buy) = (self.strike.ln(), dir == TarfDirection::Buy);
        let (lo, hi) = match self.barrier {
            TarfPeriodBarrier::None => (Some((None, Some(k))), Some((Some(k), None))),
            TarfPeriodBarrier::DownsideKnockIn { level } => {
                let b = level.ln();
                return if buy {
                    (Some((None, Some(b))), Some((Some(k), None)))
                } else {
                    (Some((Some(b), None)), Some((None, Some(k))))
                };
            }
            TarfPeriodBarrier::Range { lower, upper } => {
                let r = ((lower.val() > 0.0).then(|| lower.ln()), Some(upper.ln()));
                (
                    intersect_iv(r, (None, Some(k))),
                    intersect_iv(r, (Some(k), None)),
                )
            }
        };
        if buy { (lo, hi) } else { (hi, lo) }
    }

    fn bounds_gain(&self, dir: TarfDirection, s_hi: f64) -> (f64, f64, f64) {
        let k = self.strike.val();
        let sc = self.notional.val() * self.upside_leverage.val();
        let (mut lo, mut hi, mut top, mut bot) = (k.ln(), k.ln(), s_hi, 0.0);
        match self.barrier {
            TarfPeriodBarrier::None => {}
            TarfPeriodBarrier::DownsideKnockIn { level } => {
                let b = level.val().ln();
                (lo, hi) = (lo.min(b), hi.max(b));
            }
            TarfPeriodBarrier::Range { lower, upper } => {
                (bot, top) = (lower.val().max(0.0), top.min(upper.val()));
                lo = if bot > 0.0 { lo.min(bot.ln()) } else { lo };
                hi = hi.max(upper.val().ln());
            }
        }
        let span = if dir == TarfDirection::Buy {
            top - k
        } else {
            k - bot
        };
        (lo, hi, sc * span.max(0.0))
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

type TarfState<T> = (usize, bool, T, T);

fn split_cap<T: Real>(
    dir: TarfDirection,
    uiv: LogIv<T>,
    k: T,
    sc: T,
    rem: T,
) -> (Option<LogIv<T>>, Option<LogIv<T>>) {
    if sc.val() <= 0.0 {
        return (Some(uiv), None);
    }
    let buy = dir == TarfDirection::Buy;
    let s_cap = if buy { k + rem / sc } else { k - rem / sc };
    if !buy && s_cap.val() <= 0.0 {
        return (Some(uiv), None);
    }
    let y = Some(s_cap.ln());
    let (lo, hi) = (intersect_iv(uiv, (None, y)), intersect_iv(uiv, (y, None)));
    if buy { (lo, hi) } else { (hi, lo) }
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

    fn exp_uncapped(&self, fix: &TarfFixing<T>, mean: T, sig: T) -> T {
        let (dn_iv, up_iv) = fix.log_ivs(self.direction);
        let sgn = self.direction.sign();
        let leg = |iv: Option<LogIv<T>>, lev: T| {
            iv.map_or(T::zero(), |s| {
                let c1 = fix.notional * lev * sgn;
                lognormal_lin(mean, sig, s, c1, -c1 * fix.strike)
            })
        };
        leg(dn_iv, fix.downside_leverage) + leg(up_iv, fix.upside_leverage)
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
            |f, mu, sg| self.exp_uncapped(f, mu, sg),
        )
    }

    fn replay(
        &self,
        as_of: Date,
        spot: T,
        hfix: &[(Date, T)],
        m: &DatedEquityMarket<T>,
    ) -> Result<TarfState<T>> {
        let hist = validate_hist(hfix)?;
        let mut acc = self.initial_accrued_gain;
        if acc.val() >= self.target_cap.val() {
            return Ok((self.fixings.len(), true, acc, T::zero()));
        }
        let (mut pv, mut first) = (T::zero(), self.fixings.len());
        let df = |d: Date| m.risk_free.relative_discount(as_of, d);
        for (j, fix) in self.fixings.iter().enumerate() {
            if fix.fixing_date > as_of {
                first = j;
                break;
            }
            let sf = resolve_spot(&hist, fix.fixing_date, as_of, spot)?;
            let pi = fix.raw_payoff(self.direction, sf, 0.0);
            let gain = pi.max_val(T::zero());
            let rem = self.target_cap - acc;
            if gain.val() >= rem.val() {
                let cf = match self.cap_mode {
                    TargetRedemptionCapMode::ExactCap => rem,
                    TargetRedemptionCapMode::FullFinalCoupon => pi,
                    TargetRedemptionCapMode::KnockOutNoFinalPay => T::zero(),
                };
                if fix.settlement_date >= as_of {
                    pv += cf * df(fix.settlement_date)?;
                }
                return Ok((self.fixings.len(), true, self.target_cap, pv));
            }
            if fix.settlement_date >= as_of {
                pv += pi * df(fix.settlement_date)?;
            }
            acc += gain;
        }
        Ok((first, false, acc, pv))
    }

    #[allow(clippy::too_many_arguments)]
    fn sim(
        &self,
        spot: T,
        st: &TarfState<T>,
        bun: &Bundle<T>,
        z: &[f64],
        sz: f64,
        t_eps: f64,
        b_eps: f64,
    ) -> T {
        let span = self.target_cap - st.2;
        let inv_s = T::one() / span;
        let (mut s, mut pv, mut up, mut ap, mut pp) = (spot, st.3, T::zero(), T::one(), T::zero());
        for (r, &step) in bun.steps.iter().enumerate() {
            let fix = &self.fixings[st.0 + r];
            s *= (step.mu + step.sigma * (sz * z[r])).exp();
            let pi = fix.raw_payoff(self.direction, s, b_eps);
            let un = up + pi.max_val(T::zero()) * inv_s;
            let an = T::one() - smooth_ge(un, T::one(), t_eps);
            let cf = match self.cap_mode {
                TargetRedemptionCapMode::ExactCap => {
                    let pn = smooth_cap_int(un, t_eps);
                    let p = span * (pn - pp) + ap * pi.min_val(T::zero());
                    pp = pn;
                    p
                }
                TargetRedemptionCapMode::FullFinalCoupon => ap * pi,
                TargetRedemptionCapMode::KnockOutNoFinalPay => an * pi,
            };
            pv += bun.df_pay_0[r] * cf;
            up = un;
            ap = an;
        }
        pv * self.position.sign()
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
            check_grid(
                c.num_spot_nodes,
                c.num_accrual_nodes,
                c.quad_points,
                c.num_std_devs,
            )?;
            let st = self.replay(as_of, spot, historical_fixings, market)?;
            let (first, redeemed, acc0, unsettled_pv) = st;
            if redeemed || first >= self.fixings.len() {
                return check_out(unsettled_pv * self.position.sign());
            }
            let rem = self.fixings.len() - first;
            let dates = self.fixings[first..]
                .iter()
                .map(|f| (f.fixing_date, f.settlement_date, None));
            let bun = build_bundle(as_of, dates, market)?;
            if bun.total_var <= ZERO_VAR_TOL {
                return check_out(self.sim(spot, &st, &bun, &vec![0.0; rem], 0.0, 0.0, 0.0));
            }
            let ln_s0 = spot.ln();
            let sig_t = bun.total_var.sqrt();
            let cap_span = self.target_cap - acc0;
            let s0v = ln_s0.val();
            let s_hi = (s0v + bun.max_mu + Z_CUTOFF * sig_t).exp();
            let (f_lo, f_hi, max_gain) = self.fixings[first..].iter().fold(
                (f64::INFINITY, f64::NEG_INFINITY, 0.0),
                |(lo, hi, mg), f| {
                    let (fl, fh, g) = f.bounds_gain(self.direction, s_hi);
                    (lo.min(fl), hi.max(fh), mg + g)
                },
            );
            if max_gain < cap_span.val() {
                let pv = unsettled_pv + self.strip(as_of, spot, &[], first, market)?;
                return check_out(pv * self.position.sign());
            }

            let qr = Quad::new(c.quad_points)?;
            let (ny, nu) = (c.num_spot_nodes, c.num_accrual_nodes);
            let (ylo, yhi) = snap_bounds(s0v, &bun, f_lo, f_hi, c.num_std_devs, sig_t);
            let yg = Spline1D::new(clustered_offs(ny, yhi - ylo, 1.0, false));
            let yo = T::from_f64(ylo);
            let mut uo: Vec<f64> = (0..nu)
                .map(|k| (std::f64::consts::FRAC_PI_2 * (k as f64 / (nu - 1) as f64)).sin())
                .collect();
            (uo[0], uo[nu - 1]) = (0.0, 1.0);
            let ug = Spline1D::new(uo);
            let nbuf = if rem > 1 { ny * nu } else { 0 };
            let [mut cont, mut next] = core::array::from_fn(|_| vec![T::zero(); nbuf]);
            let (inv_span, sgn) = (T::one() / cap_span, self.direction.sign());

            for r in (0..rem).rev() {
                let (fix, step, df_p) = (&self.fixings[first + r], bun.steps[r], bun.df_pay[r]);
                let sp =
                    (r + 1 < rem).then(|| Bicubic2D::new(&yg, &ug, yo, std::mem::take(&mut cont)));
                let (dn_iv, up_iv) = fix.log_ivs(self.direction);
                let up_sc = fix.notional * fix.upside_leverage;
                let eval = |x: T, u_m: f64, k: usize| -> T {
                    let (mean, sig) = (x + step.mu, step.sigma);
                    let rem_cap = cap_span * (1.0 - u_m);
                    let lin = |iv: LogIv<T>, lev: T| {
                        let c1 = fix.notional * lev * sgn;
                        df_p * lognormal_lin(mean, sig, iv, c1, -c1 * fix.strike)
                    };
                    let mut ev = dn_iv.map_or(T::zero(), |iv| lin(iv, fix.downside_leverage));
                    let (surv_up, ko_up) = up_iv.map_or((None, None), |uiv| {
                        split_cap(self.direction, uiv, fix.strike, up_sc, rem_cap)
                    });
                    if let Some(iv) = surv_up {
                        ev += lin(iv, fix.upside_leverage);
                    }
                    if let Some(iv) = ko_up {
                        ev += match self.cap_mode {
                            TargetRedemptionCapMode::KnockOutNoFinalPay => T::zero(),
                            TargetRedemptionCapMode::ExactCap => {
                                df_p * lognormal_lin(mean, sig, iv, T::zero(), rem_cap)
                            }
                            TargetRedemptionCapMode::FullFinalCoupon => {
                                lin(iv, fix.upside_leverage)
                            }
                        };
                    }
                    if let Some(s2d) = &sp {
                        let mut fix_u =
                            |iv: LogIv<T>| ev += qr.exp(mean, sig, iv, None, |y| s2d.eval_u(y, k));
                        match up_iv {
                            None => fix_u((None, None)),
                            Some((ua, ub)) => {
                                if let Some(a) = ua {
                                    fix_u((None, Some(a)));
                                }
                                if let Some(b) = ub {
                                    fix_u((Some(b), None));
                                }
                            }
                        }
                        if let Some(iv) = surv_up {
                            if up_sc.val() <= 0.0 {
                                fix_u(iv);
                            } else {
                                let ub = T::from_f64(u_m);
                                ev += qr.exp(mean, sig, iv, None, |y| {
                                    let g = up_sc * ((y.exp() - fix.strike) * sgn);
                                    s2d.eval(y, ub + g * inv_span)
                                });
                            }
                        }
                    }
                    step.df_step * ev
                };
                if r == 0 {
                    return check_out((unsettled_pv + eval(ln_s0, 0.0, 0)) * self.position.sign());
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
            let st = self.replay(as_of, spot, historical_fixings, market)?;
            if st.1 || st.0 >= self.fixings.len() {
                return zero_mc(st.3 * self.position.sign());
            }
            let dates = self.fixings[st.0..]
                .iter()
                .map(|f| (f.fixing_date, f.settlement_date, None));
            let bun = build_bundle(as_of, dates, market)?;
            let mc = (c.num_paths, c.seed, c.antithetic);
            run_mc(bun.steps.len(), mc, |z, s| {
                self.sim(
                    spot,
                    &st,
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
