//! Deterministic operational time (Mbaye–Vrins): H_base(U(t))=H_market(t),
//! λ_calendar(t)=U′(t)Y[U(t)]. This is not a deterministic additive spread.
use super::*;
use ql_math::scaled_math::{scaled_ln, scaled_ln_1p, scaled_sqrt};

/// Which one-sided market hazard determines clock speed at a bucket boundary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AffineClockSide {
    Left,
    Right,
}

#[derive(Clone, Copy)]
struct Target<T> {
    live: T,
    wide: Wide,
}
#[derive(Clone, Debug)]
struct Prior {
    p: CirIntensity<f64>,
    gamma: Wide,
    binf: Wide,
    drift: Wide,
}
fn w(x: f64) -> Wide {
    Wide::from_f64(x)
}
fn abs(x: Wide) -> Wide {
    if x.hi < 0. { -x } else { x }
}
fn passive_zero<T: Real>(x: T) -> bool {
    x.val() == 0. && !x.has_nonzero_derivative_lanes()
}
impl Prior {
    fn new<T: Real>(p: CirIntensity<T>) -> Result<Self> {
        let p = CirIntensity {
            x0: p.x0.val(),
            theta: p.theta.val(),
            kappa: p.kappa.val(),
            sigma: p.sigma.val(),
        };
        let k = w(p.kappa);
        let v = w(p.sigma);
        let drift = k * w(p.theta);
        if p.x0 == 0. && drift.is_zero() {
            return Err(AffineSurvivalError::UnidentifiedClock);
        }
        let g = scaled_sqrt(k * k + v * v * 2.);
        Ok(Self {
            p,
            gamma: g,
            binf: if g.is_zero() {
                Wide::ZERO
            } else {
                w(2.) / (k + g)
            },
            drift,
        })
    }
    fn capped(&self) -> bool {
        self.drift.is_zero() && !self.gamma.is_zero()
    }
    // Twice x0² times B'(U) on the finite-range branch, at B=M/x0.
    fn cap_polynomial(&self, m: Wide) -> Wide {
        let x = w(self.p.x0);
        let v = w(self.p.sigma) * m;
        (x - w(self.p.kappa) * m) * x * 2. - v * v
    }
    fn capped_step(&self, m: Wide, h: Wide) -> Result<f64> {
        let x = w(self.p.x0);
        let k = w(self.p.kappa);
        let v = w(self.p.sigma);
        let v2 = v * v;
        let a = self.cap_polynomial(m);
        // Keep h separate from m: a tiny change on an old clock can matter.
        let b = if v.is_zero() {
            ((x - k * m) - k * h) * x * 2.
        } else if m.is_zero() {
            self.cap_polynomial(h)
        } else {
            a - ((k * x + v2 * m) * 2. + v2 * h) * h
        };
        if a.hi <= 0. || b.hi <= 0. {
            return Err(AffineSurvivalError::ClockRange);
        }
        let den = (k + self.gamma) * x + v2 * m;
        let remain = a / den;
        let z = h / remain;
        let first = if z.to_f64() < 0.5 {
            -scaled_ln_1p(-z)
        } else {
            scaled_ln(remain / (b / (den + v2 * h)))
        };
        let gm = v2 * 2. / (self.gamma + k);
        finite(((first + scaled_ln_1p(gm * h / (x * 2. + gm * m))) / self.gamma).to_f64())
    }
    fn hazard(&self, u: f64) -> (Wide, Wide) {
        let (b, d) = self.p.endpoint(Some(u));
        let x = w(self.p.x0);
        let k = w(self.p.kappa);
        let v = w(self.p.sigma);
        (
            self.drift * b + x * d,
            d * (k * (w(self.p.theta) - x) - v * v * x * b),
        )
    }
    fn integral(&self, t: f64) -> Result<Wide> {
        let rate = self.p.kappa.max(self.p.sigma);
        if rate * t <= 1. {
            Ok(w(t) * w(t) * cir_riccati(self.p.kappa * t, self.p.sigma * t, 1.)?.integral)
        } else {
            let u = rate * t;
            if !u.is_finite() {
                return Err(AffineSurvivalError::Numerical);
            }
            Ok(
                w(cir_riccati(self.p.kappa / rate, self.p.sigma / rate, u)?.integral)
                    / w(rate)
                    / w(rate),
            )
        }
    }
    /// Invert a local base marginal hazard increment, without differencing
    /// absolute clocks or saturated cumulative hazards.
    fn step(&self, s: f64, market_before: Wide, h: Wide) -> Result<f64> {
        let d = self.step_raw(s, market_before, h)?;
        if d == 0. && !h.is_zero() {
            Err(AffineSurvivalError::Numerical)
        } else {
            Ok(d)
        }
    }
    fn step_raw(&self, s: f64, market_before: Wide, h: Wide) -> Result<f64> {
        if h.is_zero() {
            return Ok(0.);
        }
        if self.gamma.is_zero() {
            return finite((h / w(self.p.x0)).to_f64());
        }
        if self.capped() {
            return self.capped_step(market_before, h);
        }
        let (bs, ds) = self.p.endpoint(Some(s));
        let v = w(self.p.sigma);
        let c = v * v * bs * 0.5;
        let x = w(self.p.x0);
        let state_ceiling = x * ds * self.binf / (w(1.) + c * self.binf);
        let residual = |t: f64| -> Result<Wide> {
            let (b, d) = self.p.endpoint(Some(t));
            let u = c * b;
            let g = if u.is_zero() {
                w(1.)
            } else {
                scaled_ln_1p(u) / u
            };
            let drift = self.drift * (self.integral(t)? + b * bs * g);
            let state = if (b / self.binf).to_f64() > 0.75 {
                let tail =
                    state_ceiling * d / ((w(1.) + v * v * b * self.binf * 0.5) * (w(1.) + u));
                (state_ceiling - h) - tail
            } else {
                x * ds * b / (w(1.) + u) - h
            };
            Ok(drift + state)
        };
        let h0 = self.hazard(s).0;
        let guess = if h0.is_zero() {
            scaled_sqrt(h * 2. / self.drift)
        } else {
            // The asymptotic drift keeps a tiny starting hazard from generating
            // an unrepresentably large first bracket on a rising curve.
            let rough = h / (self.drift * self.binf);
            let near = h / h0;
            if (near - rough).hi > 0. { rough } else { near }
        };
        let mut hi = guess.to_f64().max(f64::from_bits(1)).min(f64::MAX);
        let mut lo = 0.;
        let mut rh = residual(hi)?;
        while rh.hi < 0. {
            if hi == f64::MAX {
                return Err(AffineSurvivalError::Numerical);
            }
            lo = hi;
            hi = (2. * hi).min(f64::MAX);
            rh = residual(hi)?;
        }
        let mut t = hi;
        for _ in 0..256 {
            let f = if t == hi { rh } else { residual(t)? };
            if f.is_zero() {
                return Ok(t);
            }
            if f.hi > 0. {
                hi = t;
                rh = f
            } else {
                lo = t;
            }
            if lo.next_up() >= hi {
                return Ok(if (abs(residual(lo)?) - abs(rh)).hi < 0. {
                    lo
                } else {
                    hi
                });
            }
            let slope = self.hazard(s + t).0;
            let nt = if slope.is_zero() {
                f64::NAN
            } else {
                t - (f / slope).to_f64()
            };
            if nt == t {
                let next = if f.hi > 0. {
                    t.next_down()
                } else {
                    t.next_up()
                };
                let other = residual(next)?;
                if other.hi.signum() != f.hi.signum() || other.is_zero() {
                    return Ok(if (abs(other) - abs(f)).hi < 0. {
                        next
                    } else {
                        t
                    });
                }
            }
            t = if nt > lo && nt < hi {
                nt
            } else {
                lo + (hi - lo) * 0.5
            };
        }
        Err(AffineSurvivalError::Numerical)
    }
}

/// Persist only detached pillar roots. Market and prior jets are reconstructed
/// from the implicit equation on each live query, not through bracket iterations.
#[derive(Clone, Debug)]
pub(super) struct TimeChange<T: Real> {
    pub(super) market: SurvivalProbabilityCurve<T>,
    prior: Prior,
    cumulative: Vec<Wide>,
    roots: Vec<f64>,
    // Only installed on an immutable exercise-date copy. No active value or
    // exercise decision is shared between state marks.
    memo: Option<std::sync::Arc<ClockMemo>>,
}
#[derive(Debug)]
struct ClockMemo {
    limit: usize,
    values: std::sync::Mutex<std::collections::BTreeMap<[u64; 7], f64>>,
}
impl<T: Real> TimeChange<T> {
    pub(super) fn new(
        market: SurvivalProbabilityCurve<T>,
        p: CirIntensity<T>,
        tail: AffineTail,
    ) -> Result<Self> {
        market
            .validate_nodes()
            .map_err(|_| AffineSurvivalError::Input)?;
        if p.x0.val() == 0.
            && (p.kappa.val() == 0. || p.theta.val() == 0.)
            && market.hazard_rates.iter().any(|a| a.val() > 0.)
        {
            return Err(AffineSurvivalError::ClockRange);
        }
        let prior = Prior::new(p)?;
        if prior.capped() && tail == AffineTail::Flat {
            let last = *market.hazard_rates.last().unwrap();
            if last.val() > 0. {
                return Err(AffineSurvivalError::ClockRange);
            }
            if last.has_nonzero_derivative_lanes() {
                return Err(AffineSurvivalError::SingularClock);
            }
        }
        let (mut sum, mut left) = (Wide::ZERO, 0.);
        let (mut cumulative, mut roots) = (
            Vec::with_capacity(market.pillar_times.len()),
            Vec::with_capacity(market.pillar_times.len()),
        );
        for (&t, &h) in market.pillar_times.iter().zip(&market.hazard_rates) {
            sum = sum + w(h.val()) * (w(t) - w(left));
            if prior.capped() && prior.cap_polynomial(sum).hi <= 0. {
                return Err(AffineSurvivalError::ClockRange);
            }
            roots.push(prior.step(0., Wide::ZERO, sum)?);
            cumulative.push(sum);
            left = t;
        }
        Ok(Self {
            market,
            prior,
            cumulative,
            roots,
            memo: None,
        })
    }
    pub(super) fn memoize_exercise(&mut self, limit: usize) {
        if limit > 0 {
            self.memo = Some(std::sync::Arc::new(ClockMemo {
                limit,
                values: Default::default(),
            }));
        }
    }
    fn scalar_step(&self, u: f64, m: Wide, h: Wide) -> Result<f64> {
        let Some(memo) = &self.memo else {
            return self.prior.step(u, m, h);
        };
        let key = [
            u.to_bits(),
            m.hi.to_bits(),
            m.lo.to_bits(),
            m.exp2 as u64,
            h.hi.to_bits(),
            h.lo.to_bits(),
            h.exp2 as u64,
        ];
        if let Some(&v) = memo
            .values
            .lock()
            .map_err(|_| AffineSurvivalError::Numerical)?
            .get(&key)
        {
            return Ok(v);
        }
        let result = self.prior.step(u, m, h)?;
        let mut table = memo
            .values
            .lock()
            .map_err(|_| AffineSurvivalError::Numerical)?;
        if table.len() < memo.limit {
            table.insert(key, result);
        }
        Ok(result)
    }
    fn start(&self, t: f64) -> (usize, f64, Wide, f64) {
        let i = self.market.pillar_times.partition_point(|&v| v <= t);
        if i == 0 {
            (i, 0., Wide::ZERO, 0.)
        } else {
            (
                i,
                self.market.pillar_times[i - 1],
                self.cumulative[i - 1],
                self.roots[i - 1],
            )
        }
    }
    fn level(&self, i: usize) -> T {
        self.market.hazard_rates[i.min(self.market.hazard_rates.len() - 1)]
    }
    fn amount(&self, s: f64, t: f64, d: f64) -> Target<T> {
        let amount = market_integral(&self.market, s, t, d);
        Target {
            wide: amount.value,
            live: amount.resolved(),
        }
    }
    fn primal_time(&self, t: f64) -> Result<(f64, Wide)> {
        let (i, s, m, u) = self.start(t);
        if s == t {
            return Ok((u, m));
        }
        let h = w(self.level(i).val()) * (w(t) - w(s));
        let z = if self.prior.capped() {
            self.scalar_step(0., Wide::ZERO, m + h)?
        } else {
            u + self.scalar_step(u, m, h)?
        };
        Ok((finite(z)?, m + h))
    }
    pub(super) fn primal_span(&self, s: f64, t: f64, d: f64) -> Result<f64> {
        if d == 0. {
            return Ok(0.);
        }
        let (u, m) = self.primal_time(s)?;
        let h = bucket_spans(&self.market.pillar_times, s, t, d)
            .fold(Wide::ZERO, |sum, (i, _, dt)| sum + dt * self.level(i).val());
        self.scalar_step(u, m, h)
    }
    fn lift(&self, p: CirIntensity<T>, s: T, h: Target<T>, d: f64, end_market: Wide) -> Result<T> {
        if h.wide.is_zero() && passive_zero(h.live) {
            return Ok(T::zero());
        }
        if ![p.x0, p.kappa, p.theta, p.sigma, s, h.live]
            .iter()
            .any(Real::has_nonzero_derivative_lanes)
        {
            return Ok(T::from_f64(d));
        }
        if passive_zero(p.kappa) && passive_zero(p.sigma) {
            return ratio(h.live, h.wide, T::one(), p.x0, w(p.x0.val()));
        }
        let fixed = T::from_f64(d);
        let end = s + fixed;
        if !end.val().is_finite() {
            return Err(AffineSurvivalError::Numerical);
        }
        let (slope, curvature) = if self.prior.capped() {
            let hv = self.prior.cap_polynomial(end_market) / (w(p.x0.val()) * 2.);
            (
                hv,
                -hv * (w(p.kappa.val())
                    + w(p.sigma.val()) * w(p.sigma.val()) * end_market / w(p.x0.val())),
            )
        } else {
            self.prior.hazard(end.val())
        };
        if slope.is_zero() {
            return Err(AffineSurvivalError::SingularClock);
        }
        let inv = w(1.) / slope;
        if T::derivative_order() > 2 {
            // Replay the local cumulative hazard at the solved clock. Scale
            // before rounding, since even the inverse slope can overflow.
            let rs = cir_riccati(p.kappa, p.sigma, s)?;
            return ql_ad::try_ift_lift_1d_fallible(
                d,
                1.,
                |dt| {
                    let rd = cir_riccati(p.kappa, p.sigma, dt)?;
                    let f = p.base(rd) + rd.b * p.tilted_mean(p.x0, s, rs, rd.b)?;
                    Ok(T::sum_products(&[
                        (inv, [f - f.val()]),
                        (-inv, [h.live - h.live.val()]),
                    ]))
                },
                |_| AffineSurvivalError::Numerical,
            );
        }
        let rd = cir_riccati(p.kappa, p.sigma, fixed)?;
        let rs = cir_riccati(p.kappa, p.sigma, s)?;
        let f = p.base(rd) + rd.b * p.tilted_mean(p.x0, s, rs, rd.b)?;
        let hz = p.mean(end, cir_riccati(p.kappa, p.sigma, end)?, p.x0)?;
        let rr = -curvature * inv * inv * inv;
        let rp = -inv * inv;
        // du=(dH_market−dH_base)/h. Differentiate again at fixed endpoint
        // before contracting all market, prior and starting-clock seed lanes.
        finite(T::lift_jet2_fn(
            &[h.live, f, hz],
            d,
            |i| match i {
                0 => inv,
                1 => -inv,
                _ => Wide::ZERO,
            },
            |i, j| match (i, j) {
                (0, 0) | (1, 1) => rr,
                (0, 1) | (1, 0) => -rr,
                (0, 2) | (2, 0) => rp,
                (1, 2) | (2, 1) => -rp,
                _ => Wide::ZERO,
            },
        ))
    }
    fn time(&self, p: CirIntensity<T>, t: f64) -> Result<T> {
        let (u, m) = self.primal_time(t)?;
        self.lift(p, T::zero(), self.amount(0., t, t), u, m)
    }
    fn step(
        &self,
        p: CirIntensity<T>,
        operational_start: T,
        start: f64,
        t: f64,
        dt: f64,
    ) -> Result<T> {
        let h = self.amount(start, t, dt);
        if h.wide.is_zero() && passive_zero(h.live) {
            return Ok(T::zero());
        }
        let (i, a, m, _) = self.start(start);
        let before = m + w(self.level(i).val()) * (w(start) - w(a));
        let d = self.scalar_step(operational_start.val(), before, h.wide)?;
        self.lift(p, operational_start, h, d, before + h.wide)
    }
    fn market_rate(&self, t: f64, side: AffineClockSide) -> T {
        self.level(self.market.pillar_times.partition_point(|&a| match side {
            AffineClockSide::Left => a < t,
            AffineClockSide::Right => a <= t,
        }))
    }
    fn calibrated_rate(&self, p: CirIntensity<T>, t: f64, u: T) -> Result<(T, Wide)> {
        if self.prior.capped() && (passive_zero(p.kappa) || passive_zero(p.theta)) {
            // Here H_base=x0·B exactly. Do not recover the last tiny
            // forward by re-exponentiating the rounded near-cap root.
            let m = self.amount(0., t, t);
            let den = self.prior.cap_polynomial(m.wide) / (w(p.x0.val()) * 2.);
            let b = ratio(m.live, m.wide, T::one(), p.x0, w(p.x0.val()))?;
            let v = p.sigma * b;
            return Ok((
                with_value(
                    (-p.kappa).mul_add(m.live, p.x0) - (p.x0 * (v * 0.5)) * v,
                    den,
                ),
                den,
            ));
        }
        Ok((
            p.mean(u, cir_riccati(p.kappa, p.sigma, u)?, p.x0)?,
            self.prior.hazard(u.val()).0,
        ))
    }
    fn speed(&self, p: CirIntensity<T>, t: f64, h: T) -> Result<T> {
        if passive_zero(h) {
            return Ok(T::zero());
        }
        if passive_zero(p.kappa) && passive_zero(p.sigma) {
            return ratio(h, w(h.val()), T::one(), p.x0, w(p.x0.val()));
        }
        let u = self.time(p, t)?;
        let (base, den) = self.calibrated_rate(p, t, u)?;
        ratio(h, w(h.val()), T::one(), base, den)
    }
    pub(super) fn evaluate(
        &self,
        p: CirIntensity<T>,
        tail: AffineTail,
        window: [f64; 5],
        cond: AffineCondition<T>,
        need_hazard: bool,
    ) -> Result<(T, T)> {
        let [anchor, s, t, age, d] = window;
        let side = if s == t
            && !(tail == AffineTail::Reject && t == *self.market.pillar_times.last().unwrap())
        {
            AffineClockSide::Right
        } else {
            AffineClockSide::Left
        };
        let hm = self.market_rate(t, side);
        let same = match cond {
            AffineCondition::Alive => true,
            AffineCondition::State(x) => {
                (x.shares_recorded_node(&p.x0) || passive_zero(x - p.x0))
                    && (anchor == 0. || {
                        let h = self.amount(0., anchor, anchor);
                        h.wide.is_zero() && passive_zero(h.live)
                    })
            }
        };
        if same {
            return Ok((-finite(self.amount(s, t, d).live)?, hm));
        }
        let AffineCondition::State(x) = cond else {
            unreachable!()
        };
        if passive_zero(p.kappa) && passive_zero(p.sigma) {
            let h = self.amount(s, t, d);
            return Ok((
                -ratio(h.live, h.wide, x, p.x0, w(p.x0.val()))?,
                if need_hazard {
                    ratio(hm, w(hm.val()), x, p.x0, w(p.x0.val()))?
                } else {
                    T::zero()
                },
            ));
        }
        let ua = self.time(p, anchor)?;
        let since = self.step(p, ua, anchor, s, age)?;
        let us = ua + since;
        let dt = self.step(p, us, s, t, d)?;
        let rd = cir_riccati(p.kappa, p.sigma, dt)?;
        let rc = cir_riccati(p.kappa, p.sigma, since)?;
        let loss = finite(p.base(rd) + rd.b * p.tilted_mean(x, since, rc, rd.b)?)?;
        if loss.val() < 0. {
            return Err(AffineSurvivalError::Numerical);
        }
        if !need_hazard || passive_zero(hm) {
            return Ok((-loss, T::zero()));
        }
        let horizon = since + dt;
        let end = us + dt;
        let local = p.mean(horizon, cir_riccati(p.kappa, p.sigma, horizon)?, x)?;
        let (base, den) = self.calibrated_rate(p, t, end)?;
        let hz = ratio(hm, w(hm.val()), local, base, den)?;
        Ok((-loss, hz))
    }
}
fn ratio<T: Real>(m: T, mv: Wide, x: T, h: T, den: Wide) -> Result<T> {
    if den.hi <= 0. {
        return Err(AffineSurvivalError::SingularClock);
    }
    let a = mv / den;
    let b = w(x.val()) / den;
    let v = a * w(x.val());
    let dh = -v / den;
    if T::derivative_order() > 2 {
        let (dm, dx, dr) = (m - m.val(), x - x.val(), h - h.val());
        let first = T::sum_products(&[
            (b, [dm, T::one()]),
            (a, [dx, T::one()]),
            (w(1.) / den, [dm, dx]),
            (dh, [dr, T::one()]),
        ]);
        let delta = crate::credit_curves::quotient_change(first, dr, den);
        return finite(delta + v.to_f64());
    }
    finite(T::lift_jet2_fn(
        &[m, x, h],
        v.to_f64(),
        |i| [b, a, dh][i],
        |i, j| match (i, j) {
            (0, 1) | (1, 0) => w(1.) / den,
            (0, 2) | (2, 0) => -b / den,
            (1, 2) | (2, 1) => -a / den,
            (2, 2) => -dh * 2. / den,
            _ => Wide::ZERO,
        },
    ))
}
impl<T: Real> DatedAffineSurvival<T> {
    /// Positive time change, with U determined by H_CIR(U)=H_market(t).
    /// These are not refitted CIR parameters or an additive-shift fallback.
    /// A zero market bucket freezes operational time. No finite date may reach
    /// a finite base-hazard ceiling; an unidentifiable all-zero base is rejected.
    pub fn time_changed_market(
        clock: DayCounter,
        cir: CirIntensity<T>,
        market: SurvivalProbabilityCurve<T>,
        tail: AffineTail,
    ) -> Result<Self> {
        cir.validate(&clock)?;
        let origin = market.reference_date;
        Ok(Self {
            origin,
            clock,
            cir,
            tail,
            shift: Shift::TimeChanged(TimeChange::new(market, cir, tail)?),
        })
    }
    fn clock_range(&self, t: f64) -> Result<()> {
        if !t.is_finite()
            || t < 0.
            || self.tail == AffineTail::Reject && t > *self.knot_times().last().unwrap()
        {
            Err(AffineSurvivalError::Range)
        } else {
            Ok(())
        }
    }
    /// Operational years since origin. Supplied and fitted additive shifts use identity time.
    pub fn operational_time(&self, t: f64) -> Result<T> {
        self.clock_range(t)?;
        match &self.shift {
            Shift::TimeChanged(tc) => TapeScope::rollback_on_err(|| tc.time(self.cir, t)),
            _ => Ok(T::from_f64(t)),
        }
    }
    /// Locally inverted elapsed operational years, not a difference of two rounded clocks.
    pub fn operational_span(&self, from: f64, to: f64) -> Result<T> {
        self.operational_span_over(from, to, to - from)
    }

    pub(crate) fn operational_span_over(&self, from: f64, to: f64, elapsed: f64) -> Result<T> {
        self.clock_range(from)?;
        self.clock_range(to)?;
        if from > to {
            return Err(AffineSurvivalError::Range);
        }
        if from == to {
            return Ok(T::zero());
        }
        match &self.shift {
            Shift::TimeChanged(tc) => TapeScope::rollback_on_err(|| {
                tc.step(self.cir, tc.time(self.cir, from)?, from, to, elapsed)
            }),
            _ => Ok(T::from_f64(elapsed)),
        }
    }
    /// One-sided U′ in operational years per model year. At origin both sides
    /// use the first bucket; the right side is undefined at a finite cutoff.
    /// A passive flat market has zero speed. At an onset from x0=0 a positive
    /// hazard requires infinite speed, not an arbitrary finite rate.
    pub fn clock_speed(&self, t: f64, side: AffineClockSide) -> Result<T> {
        self.clock_range(t)?;
        if self.tail == AffineTail::Reject
            && side == AffineClockSide::Right
            && t == *self.knot_times().last().unwrap()
        {
            return Err(AffineSurvivalError::Range);
        }
        match &self.shift {
            Shift::TimeChanged(tc) => {
                TapeScope::rollback_on_err(|| tc.speed(self.cir, t, tc.market_rate(t, side)))
            }
            _ => Ok(T::one()),
        }
    }
}
