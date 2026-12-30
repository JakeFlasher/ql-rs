//! Survival-damped vanna-volga hedge for a single continuously monitored,
//! zero-rebate FX barrier, under terminal-DF-equivalent constant carry.
use crate::black_delta::log_ratio;
use crate::{FxDeltaError, FxOptionSide, FxVvAnchors, solve3_fx_checked};
use core::fmt::{Display, Formatter};
use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};
use ql_ad::Real;
use ql_vol::black76_price;
use thiserror::Error;

/// Exact truncated 2D Taylor jet in `(ds, dv)` over `<T: Real>` modulo
/// `<ds^2, ds*dv^2, dv^3>`, storing `(v, dv/ds, dv/dv, d^2v/(ds dv), d^2v/dv^2)`.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub(crate) struct BarrierJet<T: Real> {
    pub(crate) v: T,
    pub(crate) ds: T,
    pub(crate) dv: T,
    pub(crate) dsv: T,
    pub(crate) dvv: T,
}

impl<T: Real> BarrierJet<T> {
    #[inline]
    pub(crate) fn constant(v: T) -> Self {
        Self {
            v,
            ds: T::zero(),
            dv: T::zero(),
            dsv: T::zero(),
            dvv: T::zero(),
        }
    }
    #[inline]
    pub(crate) fn var_s(v: T) -> Self {
        Self {
            v,
            ds: T::one(),
            dv: T::zero(),
            dsv: T::zero(),
            dvv: T::zero(),
        }
    }
    #[inline]
    pub(crate) fn var_v(v: T) -> Self {
        Self {
            v,
            ds: T::zero(),
            dv: T::one(),
            dsv: T::zero(),
            dvv: T::zero(),
        }
    }
    #[inline]
    fn unary(self, f0: T, f1: T, f2: T) -> Self {
        Self {
            v: f0,
            ds: f1 * self.ds,
            dv: f1 * self.dv,
            dsv: f1 * self.dsv + f2 * self.ds * self.dv,
            dvv: f1 * self.dvv + f2 * self.dv * self.dv,
        }
    }
    #[inline]
    fn log_jet(self, value: T, level: T) -> Self {
        let ds = self.ds / level;
        let dv = self.dv / level;
        Self {
            v: value,
            ds,
            dv,
            dsv: self.dsv / level - ds * dv,
            dvv: self.dvv / level - dv * dv,
        }
    }
}

impl<T: Real> PartialOrd for BarrierJet<T> {
    fn partial_cmp(&self, other: &Self) -> Option<core::cmp::Ordering> {
        self.v.partial_cmp(&other.v)
    }
}
impl<T: Real> Display for BarrierJet<T> {
    fn fmt(&self, f: &mut Formatter<'_>) -> core::fmt::Result {
        Display::fmt(&self.v, f)
    }
}
impl<T: Real> Neg for BarrierJet<T> {
    type Output = Self;
    fn neg(self) -> Self {
        Self {
            v: -self.v,
            ds: -self.ds,
            dv: -self.dv,
            dsv: -self.dsv,
            dvv: -self.dvv,
        }
    }
}
impl<T: Real> Add for BarrierJet<T> {
    type Output = Self;
    fn add(self, r: Self) -> Self {
        Self {
            v: self.v + r.v,
            ds: self.ds + r.ds,
            dv: self.dv + r.dv,
            dsv: self.dsv + r.dsv,
            dvv: self.dvv + r.dvv,
        }
    }
}
impl<T: Real> Sub for BarrierJet<T> {
    type Output = Self;
    fn sub(self, r: Self) -> Self {
        Self {
            v: self.v - r.v,
            ds: self.ds - r.ds,
            dv: self.dv - r.dv,
            dsv: self.dsv - r.dsv,
            dvv: self.dvv - r.dvv,
        }
    }
}
impl<T: Real> Mul for BarrierJet<T> {
    type Output = Self;
    fn mul(self, r: Self) -> Self {
        Self {
            v: self.v * r.v,
            ds: self.ds * r.v + self.v * r.ds,
            dv: self.dv * r.v + self.v * r.dv,
            dsv: self.dsv * r.v + self.ds * r.dv + self.dv * r.ds + self.v * r.dsv,
            dvv: self.dvv * r.v + self.dv * r.dv * 2.0 + self.v * r.dvv,
        }
    }
}
impl<T: Real> Div for BarrierJet<T> {
    type Output = Self;
    fn div(self, r: Self) -> Self {
        // Differentiate q * r = self to avoid inverse powers of currency levels.
        let v = self.v / r.v;
        let ds = (self.ds - v * r.ds) / r.v;
        let dv = (self.dv - v * r.dv) / r.v;
        let dsv = (self.dsv - ds * r.dv - dv * r.ds - v * r.dsv) / r.v;
        let dvv = (self.dvv - dv * r.dv * 2.0 - v * r.dvv) / r.v;
        Self {
            v,
            ds,
            dv,
            dsv,
            dvv,
        }
    }
}
impl<T: Real> Add<f64> for BarrierJet<T> {
    type Output = Self;
    fn add(self, r: f64) -> Self {
        Self {
            v: self.v + r,
            ..self
        }
    }
}
impl<T: Real> Sub<f64> for BarrierJet<T> {
    type Output = Self;
    fn sub(self, r: f64) -> Self {
        Self {
            v: self.v - r,
            ..self
        }
    }
}
impl<T: Real> Mul<f64> for BarrierJet<T> {
    type Output = Self;
    fn mul(self, r: f64) -> Self {
        Self {
            v: self.v * r,
            ds: self.ds * r,
            dv: self.dv * r,
            dsv: self.dsv * r,
            dvv: self.dvv * r,
        }
    }
}
impl<T: Real> Div<f64> for BarrierJet<T> {
    type Output = Self;
    fn div(self, r: f64) -> Self {
        Self {
            v: self.v / r,
            ds: self.ds / r,
            dv: self.dv / r,
            dsv: self.dsv / r,
            dvv: self.dvv / r,
        }
    }
}
impl<T: Real> AddAssign for BarrierJet<T> {
    fn add_assign(&mut self, r: Self) {
        *self = *self + r;
    }
}
impl<T: Real> SubAssign for BarrierJet<T> {
    fn sub_assign(&mut self, r: Self) {
        *self = *self - r;
    }
}
impl<T: Real> MulAssign for BarrierJet<T> {
    fn mul_assign(&mut self, r: Self) {
        *self = *self * r;
    }
}
impl<T: Real> DivAssign for BarrierJet<T> {
    fn div_assign(&mut self, r: Self) {
        *self = *self / r;
    }
}

impl<T: Real> Real for BarrierJet<T> {
    // A VV hedge differentiates its own spot and volatility sensitivities.
    // Generic second-order local expansions omit these higher mixed terms.
    fn has_nested_derivatives() -> bool {
        true
    }
    fn from_f64(v: f64) -> Self {
        Self::constant(T::from_f64(v))
    }
    fn val(self) -> f64 {
        self.v.val()
    }
    fn all_lanes_finite(&self) -> bool {
        self.v.all_lanes_finite()
            && self.ds.all_lanes_finite()
            && self.dv.all_lanes_finite()
            && self.dsv.all_lanes_finite()
            && self.dvv.all_lanes_finite()
    }
    fn has_nonzero_derivative_lanes(&self) -> bool {
        self.v.has_nonzero_derivative_lanes()
            || self.ds.val() != 0.0
            || self.dv.val() != 0.0
            || self.dsv.val() != 0.0
            || self.dvv.val() != 0.0
            || self.ds.has_nonzero_derivative_lanes()
            || self.dv.has_nonzero_derivative_lanes()
            || self.dsv.has_nonzero_derivative_lanes()
            || self.dvv.has_nonzero_derivative_lanes()
    }
    fn abs(self) -> Self {
        if self.v.val() >= 0.0 { self } else { -self }
    }
    fn sqrt(self) -> Self {
        let r = self.v.sqrt();
        let d1 = T::from_f64(0.5) / r;
        let d2 = -d1 / (self.v * 2.0);
        self.unary(r, d1, d2)
    }
    fn exp(self) -> Self {
        let e = self.v.exp();
        self.unary(e, e, e)
    }
    fn exp_m1(self) -> Self {
        let e0 = self.v.exp_m1();
        let e1 = self.v.exp();
        self.unary(e0, e1, e1)
    }
    fn ln(self) -> Self {
        self.log_jet(self.v.ln(), self.v)
    }
    fn ln_1p(self) -> Self {
        self.log_jet(self.v.ln_1p(), T::one() + self.v)
    }
    fn sin(self) -> Self {
        let (s, c) = (self.v.sin(), self.v.cos());
        self.unary(s, c, -s)
    }
    fn cos(self) -> Self {
        let (s, c) = (self.v.sin(), self.v.cos());
        self.unary(c, -s, -c)
    }
    fn tan(self) -> Self {
        let t = self.v.tan();
        let sec2 = T::one() + t * t;
        self.unary(t, sec2, sec2 * t * 2.0)
    }
    fn atan(self) -> Self {
        let d = T::one() + self.v * self.v;
        let inv = T::one() / d;
        self.unary(self.v.atan(), inv, -self.v * inv * inv * 2.0)
    }
    fn sinh(self) -> Self {
        let (s, c) = (self.v.sinh(), self.v.cosh());
        self.unary(s, c, s)
    }
    fn cosh(self) -> Self {
        let (s, c) = (self.v.sinh(), self.v.cosh());
        self.unary(c, s, c)
    }
    fn tanh(self) -> Self {
        let t = self.v.tanh();
        let sech2 = T::one() - t * t;
        self.unary(t, sech2, -sech2 * t * 2.0)
    }
    fn powf(self, p: f64) -> Self {
        let f0 = self.v.powf(p);
        let f1 = if p == 0.0 {
            T::zero()
        } else {
            self.v.powf(p - 1.0) * p
        };
        let f2 = if p == 0.0 || p == 1.0 {
            T::zero()
        } else {
            self.v.powf(p - 2.0) * (p * (p - 1.0))
        };
        self.unary(f0, f1, f2)
    }
    fn pow(self, p: Self) -> Self {
        (p * self.ln()).exp()
    }
    fn mul_add(self, a: Self, b: Self) -> Self {
        let mut out = self * a + b;
        out.v = self.v.mul_add(a.v, b.v);
        out
    }
    fn erf(self) -> Self {
        let c = T::from_f64(2.0 / std::f64::consts::PI.sqrt()) * (-self.v * self.v).exp();
        self.unary(self.v.erf(), c, -self.v * c * 2.0)
    }
    fn norm_cdf(self) -> Self {
        let p = self.v.norm_pdf();
        self.unary(self.v.norm_cdf(), p, -self.v * p)
    }
    fn norm_pdf(self) -> Self {
        let p = self.v.norm_pdf();
        self.unary(p, -self.v * p, (self.v * self.v - T::one()) * p)
    }
    fn min_val(self, other: Self) -> Self {
        if self.v.val() <= other.v.val() {
            self
        } else {
            other
        }
    }
    fn max_val(self, other: Self) -> Self {
        if self.v.val() >= other.v.val() {
            self
        } else {
            other
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FxBarrierDirection {
    Up,
    Down,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FxBarrierState {
    Live,
    AtOrBeyond,
    PreviouslyHit,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FxBarrierBound {
    /// Even a surviving spot cannot deliver the terminal option payoff.
    Unreachable,
    None,
    Zero,
    Vanilla,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FxVvBarrier<T: Real = f64> {
    pub strike: T,
    pub barrier: T,
    pub direction: FxBarrierDirection,
    pub side: FxOptionSide,
    /// A past touch is not undone if spot has since moved back inside.
    pub already_touched: bool,
    pub foreign_notional: f64,
    /// Optional adapted vanilla PV in domestic currency per unit foreign.
    pub external_vanilla: Option<T>,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FxBarrierHedge<T: Real = f64> {
    pub flat_out: T,
    /// Annual volatility vega, spot/annual-vol vanna and annual-vol volga of the flat out.
    pub barrier_greeks: [T; 3],
    /// Hedge units, in pillar order: put wing, ATM, call wing.
    pub weights: [T; 3],
    /// Wing premium differences against the ATM-vol instruments, in the same order.
    pub pillar_costs: [T; 3],
    pub undamped_correction: T,
    /// Unbounded per-unit knock-out including survival damping and any external-target adaptation.
    pub unbounded_out: T,
    pub bound: FxBarrierBound,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FxVvBarrierValue<T: Real = f64> {
    pub state: FxBarrierState,
    pub forward: T,
    /// Domestic smile PV per unit foreign. Never replaced by the external target.
    pub smile_vanilla: T,
    pub parity_target: T,
    pub survival_probability: T,
    /// Domestic-currency amounts for the specified foreign notional.
    pub knock_in: T,
    pub knock_out: T,
    /// No flat barrier Greeks or hedge system are needed after a touch.
    pub hedge: Option<FxBarrierHedge<T>>,
}
#[derive(Debug, Error)]
pub enum FxVvBarrierError {
    #[error("invalid single FX barrier terms or vanilla target")]
    InvalidTerms,
    #[error("unrepresentable barrier probability, Greek or cash value")]
    Numerical,
    #[error("FX pillar sensitivities do not identify a stable three-instrument hedge")]
    SingularHedge,
    #[error(transparent)]
    Smile(#[from] FxDeltaError),
}
fn finite<T: Real>(x: T) -> Result<T, FxVvBarrierError> {
    x.all_lanes_finite()
        .then_some(x)
        .ok_or(FxVvBarrierError::Numerical)
}

// Phi(-x)/phi(x) for x>8 via Laplace's continued fraction. Forming a large
// image power times a vanishing CDF separately can give inf*0 even at ordinary FX spot.
fn log_mills<T: Real>(x: T) -> T {
    let mut den = x;
    for n in (1..=24).rev() {
        den = x + T::from_f64(n as f64) / den;
    }
    -den.ln()
}

fn unit_integral<T: Real>(
    panels: usize,
    f: impl Fn(T) -> Result<T, FxVvBarrierError>,
) -> Result<T, FxVvBarrierError> {
    let node = |i| T::from_f64(i as f64 / panels as f64);
    let integrand = |x| -> Result<_, FxVvBarrierError> { Ok([f(x)?, T::zero()]) };
    let mut area = T::zero();
    for i in 0..panels {
        area += crate::fx_double_barrier::gauss(&integrand, node(i), node(i + 1))?[0];
    }
    Ok(area)
}

pub(super) fn log_image<T: Real>(z: T, zi: T, exponent: T) -> T {
    exponent + log_mills(-zi) - z * z * 0.5 - 0.5 * std::f64::consts::TAU.ln()
}

// Cumulative probability below x<=h of a Gaussian with drift m, killed
// on crossing upper log barrier h. The second Gaussian is the reflected image.
pub(super) fn killed<T: Real>(x: T, h: T, m: T, sd: T) -> Result<T, FxVvBarrierError> {
    let z = (x - m) / sd;
    let zh = h / sd;
    let zi = z - zh * 2.;
    if zh.val() < 1e-4 && z.val().abs() < 40. && (zh.val() * (m.val() / sd.val())).abs() < 0.125 {
        // The image and direct CDFs can round to the same value as
        // spot approaches the barrier. Integrate their interval first.
        let w = zh * 2.;
        let area = unit_integral(1, |u: T| Ok((z - w * u).norm_pdf()))?;
        let p = w * area - (w * (m / sd)).exp_m1() * zi.norm_cdf();
        if (0.0..=1.0).contains(&p.val()) {
            return finite(p);
        }
    }
    let cdf = z.norm_cdf();
    let log_ratio = if zi.val() < -8. {
        let e = zh * ((x - h) / sd) * 2.;
        if z.val() < -8. {
            e + log_mills(-zi) - log_mills(-z)
        } else {
            log_image(z, zi, e) - cdf.ln()
        }
    } else {
        zh * (m / sd) * 2. + zi.norm_cdf().ln() - cdf.ln()
    };
    // Mathematically image <= original; tolerate rounding of their log ratio at coincidence only.
    if log_ratio.val() > 64. * f64::EPSILON || log_ratio.val().is_nan() {
        return Err(FxVvBarrierError::Numerical);
    }
    let v = finite(cdf * (-log_ratio.min_val(T::zero()).exp_m1()))?;
    if (0.0..=1.0).contains(&v.val()) {
        Ok(v)
    } else {
        Err(FxVvBarrierError::Numerical)
    }
}

// CDF of the reflected Gaussian. Combine the image power and the
// normal tail in logs when their separate values lose range.
fn image_mass<T: Real>(x: T, h: T, m: T, sd: T) -> T {
    let z = (x - m) / sd;
    let zh = h / sd;
    let zi = z - zh * 2.;
    if zi.val() < -8. {
        log_image(z, zi, zh * ((x - h) / sd) * 2.).exp()
    } else {
        (zh * (m / sd) * 2.).exp() * zi.norm_cdf()
    }
}

// Mass between strike and wall. In the upper tail subtract the two
// complementary probabilities before either CDF rounds to one.
fn killed_interval<T: Real>(x: T, h: T, m: T, sd: T, at_h: T) -> Result<T, FxVvBarrierError> {
    if x.val() - m.val() <= 2. * sd.val() || h.val() < 1e-4 * sd.val() {
        return Ok(at_h - killed(x, h, m, sd)?);
    }
    let tail = |u: T| ((m - u) / sd).norm_cdf() + image_mass(u, h, m, sd);
    finite(tail(x) - tail(h))
}

pub(super) fn touched<T: Real>(s: T, h: T, up: bool) -> bool {
    if up {
        s.val() >= h.val()
    } else {
        s.val() <= h.val()
    }
}

// On a short panel next to the wall, integrate the bridge survival with
// the cash or option payoff. Their leading orders are quadratic and cubic.
fn wall_panel<T: Real>(
    gap: T,
    h: T,
    sd: T,
    offset: T,
    scale: T,
    cash: bool,
) -> Result<Option<T>, FxVvBarrierError> {
    let width = gap / sd;
    let distance = h.val() / sd.val();
    let panels = if gap.val() <= 0.125 && width.val() <= 0.125 && distance * width.val() <= 1. {
        1
    } else if (gap.val() <= 1e-5 || distance <= 1e-4)
        && width.val() <= 12.
        && distance * width.val() <= 128.
    {
        // A tiny cash gap can still be several standard deviations wide.
        (width.val() * distance.max(4.)).ceil().max(1.) as usize
    } else {
        return Ok(None);
    };
    let start = offset / sd;
    let rate = h / sd * width * 2.;
    let integral = unit_integral(panels, |x: T| {
        let payoff = if cash { T::one() } else { -(-gap * x).exp_m1() };
        let live = -(-rate * (T::one() - x)).exp_m1();
        Ok((start + width * x).norm_pdf() * payoff * live)
    })?;
    finite(scale * width * integral).map(Some)
}

// A narrow capped payoff is the integral of the surviving cash digital
// over the strike interval. Keep the offset separate even if k+cap == k.
pub(super) fn narrow_call_spread<T: Real>(
    spot: T,
    k: T,
    cap: T,
    growth: T,
    sd: T,
    upper: Option<T>,
) -> Result<(T, T), FxVvBarrierError> {
    let Some(upper) = upper else {
        let f = spot * growth.exp();
        let gap = ql_math::scaled_math::forward_gap(spot, k, growth, f);
        let digital = unit_integral(1, |u: T| {
            let offset = cap * u;
            Ok(ql_vol::black76_digital_with_difference(
                f,
                k + offset,
                gap - offset,
                sd,
                T::one(),
                true,
            ))
        })?;
        return Ok((cap * digital, T::one()));
    };
    let m = growth - sd * sd * 0.5;
    let h = log_ratio(upper, spot);
    let survival = killed(h, h, m, sd)?;
    let log_k = log_ratio(k, spot);
    // At most forty deviations, using four panels per deviation.
    let panels = (4. * (cap.val() / k.val()) / sd.val())
        .ceil()
        .clamp(1., 160.) as usize;
    let integral = unit_integral(panels, |u: T| {
        let offset = cap * u;
        let x = log_k + (offset / k).ln_1p();
        let width = (((upper - k) - offset) / (k + offset)).ln_1p();
        match wall_panel(width, h, sd, x - m, T::one(), true)? {
            Some(p) => Ok(p),
            None => killed_interval(x, h, m, sd, survival),
        }
    })?;
    Ok((cap * integral, survival))
}

#[derive(Clone, Copy)]
pub(super) struct FlatOut<T: Real> {
    pub(super) dd: T,
    pub(super) df: T,
    pub(super) t: T,
    pub(super) k: T,
    pub(super) h: T,
    pub(super) up: bool,
    pub(super) call: bool,
}
impl<T: Real> FlatOut<T> {
    pub(super) fn unreachable(self) -> bool {
        self.call == self.up && touched(self.k, self.h, self.up)
    }
    pub(super) fn price_and_survival(self, s: T, vol: T) -> Result<(T, T), FxVvBarrierError> {
        if touched(s, self.h, self.up) {
            return Ok((T::zero(), T::zero()));
        }
        let eta = if self.up { 1. } else { -1. };
        let ph = if self.call { 1. } else { -1. };
        let sd = vol * self.t.sqrt();
        if !sd.all_lanes_finite() || sd.val() <= 0. {
            return Err(FxVvBarrierError::Numerical);
        }
        let var = sd * sd;
        let drift = log_ratio(self.df, self.dd);
        let h = log_ratio(self.h, s) * eta;
        let m = (drift - var * 0.5) * eta;
        let survival = killed(h, h, m, sd)?;
        if self.unreachable() {
            return Ok((T::zero(), survival));
        }
        let m1 = m + var * eta;
        let stock = s * self.df;
        let bond = self.k * self.dd;
        if self.k.val() == 0. {
            let price = if self.call {
                stock * killed(h, h, m1, sd)? - bond * survival
            } else {
                T::zero()
            };
            return Ok((finite(price)?, survival));
        }
        let k = log_ratio(self.k, s) * eta;
        let mass = |mu: T, at_h: T| -> Result<T, FxVvBarrierError> {
            if self.call == self.up {
                killed_interval(k, h, mu, sd, at_h)
            } else if k.val() >= h.val() {
                Ok(at_h)
            } else {
                killed(k, h, mu, sd)
            }
        };
        if self.call == self.up {
            let gap = log_ratio(self.h, self.k) * eta;
            let (mu, scale) = if self.call { (m1, stock) } else { (m, bond) };
            if let Some(pv) = wall_panel(gap, h, sd, k - mu, scale, false)? {
                return Ok((pv, survival));
            }
        }
        let p0 = mass(m, survival)?;
        let p1 = mass(m1, killed(h, h, m1, sd)?)?;
        let pv = finite((stock.mul_add(p1, -bond * p0)) * ph)?;
        if pv.val() < 0. {
            if pv.val() < -64. * f64::EPSILON * (stock.val() + bond.val()) {
                return Err(FxVvBarrierError::Numerical);
            }
            return Ok((T::zero(), survival));
        }
        Ok((pv, survival))
    }

    // Split a hit into endpoints beyond the wall and the reflected
    // mass back inside it. Work under both the cash and share measures.
    fn hit_and_probability(self, s: T, vol: T) -> (T, T) {
        let eta = if self.up { 1. } else { -1. };
        let sd = vol * self.t.sqrt();
        let k = log_ratio(self.k, s) * eta;
        let h = log_ratio(self.h, s) * eta;
        let mean = (log_ratio(self.df, self.dd) - sd * sd * 0.5) * eta;
        let hit = |m: T| {
            let tail = |x: T| ((m - x) / sd).norm_cdf();
            let touch = tail(h) + image_mass(h, h, m, sd);
            let payoff = if self.call == self.up {
                touch - image_mass(k, h, m, sd)
            } else if k.val() >= h.val() {
                touch - tail(k)
            } else {
                image_mass(k, h, m, sd)
            };
            (payoff, touch)
        };
        let (cash, prob) = hit(mean);
        let (asset, _) = hit(mean + sd * sd * eta);
        let pv = (s * self.df).mul_add(asset, -(self.k * self.dd) * cash);
        (if self.call { pv } else { -pv }, prob)
    }

    // Condition on log spot at the end of monitoring. Orient the log return
    // towards the barrier so surviving endpoints have normal coordinate z < wall.
    pub(super) fn window_price(
        self,
        s: T,
        vol: T,
        start: T,
        end: T,
    ) -> Result<T, FxVvBarrierError> {
        let eta = if self.up { 1. } else { -1. };
        let sd = vol * end.sqrt();
        let carry = log_ratio(self.df, self.dd);
        let half_var = sd * sd * 0.5;
        let h = log_ratio(self.h, s) * eta / sd;
        let wall = h - (carry * (end / self.t) - half_var) * eta / sd;
        let rem = self.t - end;
        let fraction = start / end;
        let duration = (end - start) / end;
        let bridge_sd = if start.val() > 0. && start.val() < end.val() {
            (fraction * duration).sqrt()
        } else {
            T::zero()
        };
        let survival = |z: T| {
            let gap = wall - z;
            if start.val() == end.val() {
                T::one()
            } else if start.val() == 0. {
                -(-h * gap * 2.).exp_m1()
            } else {
                // Integrate the reflection principle over the conditional
                // Gaussian at window start, in units of end-time deviation.
                let x = fraction * gap;
                killed(x, x, -h * duration, bridge_sd).unwrap_or_else(|_| T::from_f64(f64::NAN))
            }
        };

        // Split at the forward strike and resolve narrow layers as the
        // remaining maturity or monitoring duration approaches zero.
        if !wall.val().is_finite() {
            return Err(FxVvBarrierError::Numerical);
        }
        let shift = sd * eta;
        let lower = shift.val().min(0.) - 39.;
        if wall.val() <= lower {
            return Ok(T::zero());
        }
        let upper = wall.min_val(T::from_f64(shift.val().max(0.) + 39.));
        let mut cuts = vec![T::from_f64(lower), upper];
        let mut add = |z: T| {
            if z.val() > lower && z.val() < upper.val() {
                cuts.push(z);
            }
        };
        if self.k.val() > 0. {
            let strike = (log_ratio(self.k, s) - carry + half_var) * eta / sd;
            if rem.val() > 0. {
                let width = (rem.val() / end.val()).sqrt() * 8.;
                for shift in [-width, 0., width] {
                    add(T::from_f64(strike.val() + shift));
                }
            } else {
                // The payoff kink must move for second derivatives.
                add(strike);
            }
        }
        add(T::zero());
        add(T::from_f64(shift.val()));
        if bridge_sd.val() > 0. {
            add(T::from_f64(
                wall.val() - bridge_sd.val() / fraction.val() * 8.,
            ));
        }
        cuts.sort_by(|a, b| a.val().total_cmp(&b.val()));
        cuts.dedup_by(|a, b| a.val() == b.val());
        let stock = s * self.df;
        let bond = self.k * self.dd;
        let tol = stock.val().max(bond.val()) * 1e-14;
        let mut pv = T::zero();
        for pair in cuts.windows(2) {
            let width = pair[1] - pair[0];
            let integral = ql_math::gauss_kronrod_integrate_report_with_relative_tol(
                |x| {
                    let z = pair[0] + width * x;
                    // Shift the normal density towards the stock when the
                    // conditional forward grows. Both exponentials stay bounded.
                    let tilt = shift * z - half_var;
                    let value = if tilt.val() > 0. {
                        black76_price(
                            stock,
                            bond * (-tilt).exp(),
                            vol,
                            rem,
                            (z - shift).norm_pdf(),
                            self.call,
                        )
                    } else {
                        black76_price(stock * tilt.exp(), bond, vol, rem, z.norm_pdf(), self.call)
                    };
                    survival(z) * value * width
                },
                0.,
                1.,
                tol,
                1e-12,
                4095,
            )
            .map_err(|_| FxVvBarrierError::Numerical)?;
            pv += integral.value;
        }
        finite(pv)
    }
}

/// Assemble the survival-damped flat-Greek VV hedge using exact analytic
/// barrier sensitivities `(vega, vanna, volga)` propagated in 2D order-2 jet
/// arithmetic over `<T: Real>`. Pillar strikes stay fixed *inside* the hedge
/// calculation; across market repricings the caller may regenerate them from
/// the chosen FX delta conventions.
pub fn price_fx_vv_barrier<T: Real>(
    a: &FxVvAnchors<T>,
    o: FxVvBarrier<T>,
) -> Result<FxVvBarrierValue<T>, FxVvBarrierError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        if !o.strike.all_lanes_finite()
            || o.strike.val() <= 0.
            || !o.barrier.all_lanes_finite()
            || o.barrier.val() <= 0.
            || !o.foreign_notional.is_finite()
            || o.foreign_notional <= 0.
        {
            return Err(FxVvBarrierError::InvalidTerms);
        }
        let (s, dd, df, t) = (a.spot(), a.domestic_df(), a.foreign_df(), a.expiry());
        let v = a.volatilities()[1];
        let up = o.direction == FxBarrierDirection::Up;
        let call = o.side == FxOptionSide::Call;
        let flat = FlatOut {
            dd,
            df,
            t: T::from_f64(t),
            k: o.strike,
            h: o.barrier,
            up,
            call,
        };
        let (smile, target) = vv_parity_target(a, o.strike, o.side, o.external_vanilla)?;
        let state = if touched(s, o.barrier, up) {
            FxBarrierState::AtOrBeyond
        } else if o.already_touched {
            FxBarrierState::PreviouslyHit
        } else {
            FxBarrierState::Live
        };
        let result = |out: T, hit: T, survival, hedge| -> Result<_, FxVvBarrierError> {
            Ok(FxVvBarrierValue {
                state,
                forward: a.forward(),
                smile_vanilla: smile,
                parity_target: target,
                survival_probability: survival,
                knock_out: finite(out * o.foreign_notional)?,
                knock_in: finite(hit * o.foreign_notional)?,
                hedge,
            })
        };
        if state != FxBarrierState::Live {
            return result(T::zero(), target, T::zero(), None);
        }
        let flat_jet = FlatOut {
            dd: BarrierJet::constant(dd),
            df: BarrierJet::constant(df),
            t: BarrierJet::constant(T::from_f64(t)),
            k: BarrierJet::constant(o.strike),
            h: BarrierJet::constant(o.barrier),
            up,
            call,
        };
        let (price_jet, surv_jet) =
            flat_jet.price_and_survival(BarrierJet::var_s(s), BarrierJet::var_v(v))?;
        let base = price_jet.v;
        let surv = surv_jet.v;
        let greeks = [price_jet.dv, price_jet.dsv, price_jet.dvv];
        let unreachable = flat.unreachable();
        let (weights, costs, adjust) = vv_pillar_hedge(a, greeks, unreachable)?;
        let (out, hit, raw, bound) =
            damped_pair(base, surv, smile, target, adjust, unreachable, || {
                let (hit, touch) = flat.hit_and_probability(s, v);
                let vanilla = black76_price(a.forward(), o.strike, v, T::from_f64(t), dd, call);
                (vanilla, hit, touch)
            })
            .ok_or(FxVvBarrierError::Numerical)?;
        result(
            out,
            hit,
            surv,
            Some(FxBarrierHedge {
                flat_out: base,
                barrier_greeks: greeks,
                weights,
                pillar_costs: costs,
                undamped_correction: adjust,
                unbounded_out: raw,
                bound,
            }),
        )
    })
}

// Evaluate the smaller claim directly. If survival rounds to one,
// the touch term still carries the external-target sensitivity.
pub(crate) fn damped_pair<T: Real>(
    base: T,
    survival: T,
    smile: T,
    target: T,
    adjust: T,
    unreachable: bool,
    complement: impl FnOnce() -> (T, T, T),
) -> Option<(T, T, T, FxBarrierBound)> {
    let correction = adjust + (target - smile);
    let raw = survival.mul_add(correction, base);
    if !raw.all_lanes_finite() {
        return None;
    }
    if unreachable {
        return Some((T::zero(), target, raw, FxBarrierBound::Unreachable));
    }
    if raw.val() <= target.val() * 0.5 {
        return Some(if raw.val() < 0. {
            (T::zero(), target, raw, FxBarrierBound::Zero)
        } else {
            (raw, target - raw, raw, FxBarrierBound::None)
        });
    }
    let (flat, flat_in, touch) = complement();
    let hit = touch.mul_add(correction, flat_in + ((smile - flat) - adjust));
    if !hit.all_lanes_finite() {
        return None;
    }
    Some(if hit.val() < 0. {
        (target, T::zero(), raw, FxBarrierBound::Vanilla)
    } else if hit.val() > target.val() {
        (T::zero(), target, raw, FxBarrierBound::Zero)
    } else {
        (target - hit, hit, raw, FxBarrierBound::None)
    })
}

/// Frozen-strike VV positions, pillar premium costs and undamped hedge value.
pub(crate) fn vv_pillar_hedge<T: Real>(
    a: &FxVvAnchors<T>,
    greeks: [T; 3],
    unreachable: bool,
) -> Result<FxPillarHedge<T>, FxVvBarrierError> {
    let (s, dd, t) = (a.spot(), a.domestic_df(), a.expiry());
    let (f, vols, ks) = (a.forward(), a.volatilities(), a.strikes());
    let asset = finite(s * a.foreign_df())?;
    let v = vols[1];
    let sd = v * t.sqrt();

    let mut mat = [[T::zero(); 4]; 3];
    let mut costs = [T::zero(); 3];
    for i in 0..3 {
        let d1 = log_ratio(f, ks[i]) / sd + sd * 0.5;
        let d2 = d1 - sd;
        let vega = asset * d1.norm_pdf() * t.sqrt();
        mat[0][i] = vega;
        mat[1][i] = -(vega / s) * d2 / sd;
        mat[2][i] = vega * d1 * d2 / v;
        if i != 1 {
            let premium = |vol| black76_price(f, ks[i], vol, T::from_f64(t), dd, i == 2);
            costs[i] = finite(premium(vols[i]) - premium(v))?;
        }
    }
    for i in 0..3 {
        mat[i][3] = greeks[i];
    }
    let weights = if unreachable {
        // The zero position replicates an identically zero knock-out; no
        // inversion or artificial hedge is required in this structural case.
        [T::zero(); 3]
    } else {
        solve3_fx_checked(mat).ok_or(FxVvBarrierError::SingularHedge)?
    };
    let adjust = finite(weights[0].mul_add(costs[0], weights[2] * costs[2]))?;
    Ok((weights, costs, adjust))
}

pub(crate) type FxPillarHedge<T> = ([T; 3], [T; 3], T);

pub(crate) fn vv_parity_target<T: Real>(
    a: &FxVvAnchors<T>,
    k: T,
    side: FxOptionSide,
    external: Option<T>,
) -> Result<(T, T), FxVvBarrierError> {
    let smile = a.vanilla_price(k, side)?;
    let target = external.unwrap_or(smile);
    let asset = finite(a.spot() * a.foreign_df())?;
    let strike = finite(k * a.domestic_df())?;
    let (lower, upper) = if side == FxOptionSide::Call {
        ((asset - strike).val().max(0.), asset.val())
    } else {
        ((strike - asset).val().max(0.), strike.val())
    };
    if !target.all_lanes_finite()
        || target.val() < 0.
        || target.val() < lower - 64. * f64::EPSILON * upper
        || target.val() > upper
    {
        return Err(FxVvBarrierError::InvalidTerms);
    }
    Ok((smile, target))
}
