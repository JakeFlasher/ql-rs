use super::{
    AffineCdsOptionAccuracy, AffineCdsOptionError as E, AffineCdsOptionValue as Value,
    AffineCondition, Bounds, DatedAffineSurvival, Mark, Marks, Result, Wide, finite,
    measure::{ExerciseLaw, Mixture},
};

fn controls(a: f64, da: f64, m: f64, dm: f64, b: f64, db: f64, h: f64) -> [f64; 6] {
    // Quintic Hermite interpolant in positive Bernstein basis.
    let p = a + h * da / 5.;
    let q = b - h * db / 5.;
    let sum = 3.2 * m - (a + b) / 10. - 0.5 * (p + q);
    let diff = 1.6 * h * dm + 0.5 * (a + 3. * p - 3. * q - b);
    [a, p, (sum - diff) * 0.5, (sum + diff) * 0.5, q, b]
}
struct Calc<'a, 'b> {
    marks: &'a mut Marks<'b>,
    law: Mixture,
    b: &'a Bounds,
    accuracy: AffineCdsOptionAccuracy,
    value: Wide,
    delta: Wide,
    gamma: Wide,
    prob: f64,
    error: f64,
    smooth: bool,
    smooth_delta: bool,
    roots: Vec<f64>,
}
impl Calc<'_, '_> {
    fn record(&mut self, y: f64, v: Mark) -> Result<()> {
        if self.roots.last() == Some(&y) {
            return Ok(());
        }
        self.roots.push(y);
        if y == 0. || v.dy == 0. {
            self.smooth = false;
        } else {
            self.gamma = self.gamma + Wide::from_f64(self.law.bend(y, v.k, v.dy)?);
        }
        Ok(())
    }
    fn root(&mut self, mut a: f64, mut b: f64, mut l: Mark, mut r: Mark) -> Result<(f64, Mark)> {
        if l.v == 0. {
            return Ok((a, l));
        }
        if r.v == 0. {
            return Ok((b, r));
        }
        for _ in 0..180 {
            let (y, p) = if l.v.abs() < r.v.abs() {
                (a, l)
            } else {
                (b, r)
            };
            if a.next_up() >= b {
                return Ok((y, p));
            }
            let new = y - p.v / p.dy;
            let x = if a < new && new < b {
                new
            } else {
                a + (b - a) * 0.5
            };
            let m = self.marks.at(x)?;
            if m.v == 0. {
                return Ok((x, m));
            }
            if m.v.is_sign_positive() == l.v.is_sign_positive() {
                a = x;
                l = m
            } else {
                b = x;
                r = m
            }
        }
        Err(E::Unresolved)
    }
    /// Integrate an in-the-money interval only; the true marks and state
    /// derivatives are evaluated on the *issued* CDS. Each cash term is a
    /// signed weighted sum/integral of A exp(−B y), with the variation bound
    /// computed from the contractual payments. The quintic remainder is at
    /// most sup |V^(6)| h^6 / (6!·432).
    fn holding(&mut self, a: f64, b: f64, l: Mark, r: Mark, depth: u32) -> Result<()> {
        if a == b {
            return Ok(());
        }
        if depth > 64 {
            return Err(E::Unresolved);
        }
        let h = b - a;
        let mass = self.law.mass(a, b)?;
        if mass == 0. {
            return Ok(());
        }
        let error = self.b.variation_on(a, h, 6, false, mass / 311_040.);
        let delta_error = self.b.variation_on(a, h, 6, true, mass / 311_040.);
        let tol = self.accuracy.absolute_tolerance * 0.65 * (h / self.law.hi);
        let x = a + h * 0.5;
        if !(a < x && x < b) {
            return Err(E::Unresolved);
        }
        let mid = self.marks.at(x)?;
        if error > tol || delta_error * 0.01 > tol {
            self.holding(a, x, l, mid, depth + 1)?;
            return self.holding(x, b, mid, r, depth + 1);
        }
        let fw = controls(l.v, l.dy, mid.v, mid.dy, r.v, r.dy, h);
        let dw = controls(l.k, l.ky, mid.k, mid.ky, r.k, r.ky, h);
        let weights = self.law.weights(a, b, mass)?;
        for j in 0..6 {
            self.value = self.value + Wide::from_f64(fw[j]) * weights[j];
            self.delta = self.delta + Wide::from_f64(dw[j]) * weights[j];
        }
        self.prob += mass;
        let local = fw.into_iter().map(f64::abs).fold(0., f64::max);
        self.error += error + 256. * f64::EPSILON * mass * local;
        Ok(())
    }
    fn scan(&mut self, a: f64, b: f64, l: Mark, r: Mark, depth: u32) -> Result<()> {
        if depth > 72 {
            return Err(E::Unresolved);
        }
        let h = b - a;
        let c = self.b.variation_on(a, h, 2, false, 1.);
        let allowance = c / 8.;
        if l.v.min(r.v) > allowance {
            return self.holding(a, b, l, r, 0);
        }
        if l.v.max(r.v) < -allowance {
            return Ok(());
        }
        if (self.b.monotone || c == 0.) && l.v == 0. && r.v == 0. {
            self.smooth = false;
            self.smooth_delta = false;
            return Ok(());
        }
        // If the secant dominates the curvature bound, the mark is monotone
        // throughout this particular interval, not necessarily on all states.
        if self.b.monotone || (r.v - l.v).abs() > c / 2. {
            if l.v != 0. && r.v != 0. && l.v.is_sign_positive() == r.v.is_sign_positive() {
                return if l.v > 0. {
                    self.holding(a, b, l, r, 0)
                } else {
                    Ok(())
                };
            }
            let (y, m) = self.root(a, b, l, r)?;
            if l.v > 0. {
                self.holding(a, y, l, m, 0)?;
            }
            self.record(y, m)?;
            if r.v > 0. {
                self.holding(y, b, m, r, 0)?;
            }
            return Ok(());
        }
        let x = a + h * 0.5;
        if !(a < x && x < b) {
            return Err(E::Unresolved);
        }
        let mid = self.marks.at(x)?;
        self.scan(a, x, l, mid, depth + 1)?;
        self.scan(x, b, mid, r, depth + 1)
    }
}

pub(super) fn price(
    marks: &mut Marks<'_>,
    dist: ExerciseLaw,
    b: &Bounds,
    law: &DatedAffineSurvival,
    e: f64,
    accuracy: AffineCdsOptionAccuracy,
) -> Result<Value> {
    let mut out = Value::empty();
    let mix = match dist {
        ExerciseLaw::Point { state, omitted } => {
            let v = marks.at(state)?;
            out.omitted_probability_bound = omitted;
            out.estimated_error = omitted * b.pay;
            out.knockout_npv = v.v.max(0.);
            out.exercise_probability = f64::from(v.v > 0.);
            out.spread_delta = if v.v == 0. && v.k != 0. {
                None
            } else {
                Some(if v.v > 0. { v.k } else { 0. })
            };
            out.spread_gamma = out.spread_delta.filter(|_| omitted == 0.).map(|_| 0.);
            return Ok(out);
        }
        ExerciseLaw::Random(v) => v,
    };
    let hi = mix.hi;
    let lo = marks.at(0.)?;
    let end = marks.at(hi)?;
    let mut c = Calc {
        marks,
        law: mix,
        b,
        accuracy,
        value: Wide::ZERO,
        delta: Wide::ZERO,
        gamma: Wide::ZERO,
        error: 0.,
        prob: 0.,
        smooth: true,
        smooth_delta: true,
        roots: Vec::new(),
    };
    if c.law.atom > 0. {
        if lo.v > 0. {
            c.value = Wide::from_f64(lo.v) * c.law.atom;
            c.delta = Wide::from_f64(lo.k) * c.law.atom;
            c.prob = c.law.atom;
        }
        if lo.v == 0. && lo.k != 0. {
            c.smooth_delta = false;
            c.smooth = false;
        }
    }
    c.scan(0., hi, lo, end, 0)?;
    let tail = c.law.tail(hi)?;
    c.error += (tail + c.law.missing) * b.pay;
    // Before the first cash/discount event the default-time payoff is
    // continuous. Its oscillation on δ plus the bounded value on survival
    // past δ bounds the possible change beyond the searched state domain.
    let mut known = b.variation == 0.
        || b.monotone
            && match c.marks.opt.side {
                super::ProtectionSide::Buyer => end.v > 0.,
                super::ProtectionSide::Seller => end.v < 0.,
            };
    let mut h = b.earliest;
    for _ in 0..18 {
        if known || h <= 0. {
            break;
        }
        let log =
            law.log_survival_span(e, (e + h).min(b.credit_end), h, AffineCondition::State(hi))?;
        known = end.v.abs() > b.initial_variation * h + 4. * b.pay * log.exp();
        h *= 0.5;
    }
    if known && end.v > 0. {
        c.prob += tail;
    }
    if !known {
        c.smooth = false;
    }
    if c.error > accuracy.absolute_tolerance {
        return Err(E::Unresolved);
    }
    let value = finite(c.value.to_f64())?;
    if value < -c.error {
        return Err(E::Numerical);
    }
    out.omitted_probability_bound = tail + c.law.missing;
    out.knockout_npv = value.max(0.);
    if !(0. ..=1. + 1e-10).contains(&c.prob) {
        return Err(E::Numerical);
    }
    out.exercise_probability = c.prob.min(1.);
    out.spread_delta = if c.smooth_delta {
        Some(finite(c.delta.to_f64())?)
    } else {
        None
    };
    out.spread_gamma = if c.smooth {
        Some(finite(c.gamma.to_f64())?)
    } else {
        None
    };
    out.estimated_error = c.error;
    out.exercise_boundaries = c.roots;
    Ok(out)
}
