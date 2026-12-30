use super::*;
use ql_math::quadrature::gauss_legendre;
#[derive(Copy, Clone)]
struct Domain<T> {
    a: Option<T>,
    b: Option<T>,
}
impl<T: Real> Domain<T> {
    fn section(seg: regions::Section<T>, s: T) -> Result<Self, E> {
        let bound = |x: T| finite(x / s + s * 0.5);
        Ok(Self {
            a: seg.lo.map(bound).transpose()?,
            b: seg.hi.map(bound).transpose()?,
        })
    }

    fn mass(self) -> T {
        match (self.a, self.b) {
            (None, None) => T::one(),
            (Some(a), None) => (-a).norm_cdf(),
            (None, Some(b)) => b.norm_cdf(),
            (Some(a), Some(b)) => {
                let w = b - a;
                let m = a + w * 0.5;
                if w.val() * (1. + m.val().abs()) < 1e-3 {
                    (m.norm_pdf() * w) * (T::one() + ((m * w) * (m * w) - w * w) / 24.)
                } else if a.val() > 0. {
                    (-a).norm_cdf() - (-b).norm_cdf()
                } else {
                    b.norm_cdf() - a.norm_cdf()
                }
            }
        }
    }
    // Map either actual infinite tail to (0,1); finite far-tail intervals use
    // the same relative tail scale rather than an enormous uniform panel.
    fn point(self, t: f64, s: f64) -> (T, T) {
        let right = self.b.is_none() || self.a.is_some_and(|x| x.val() >= s.max(0.) + 3.);
        let left = self.a.is_none() || self.b.is_some_and(|x| x.val() <= s.min(0.) - 3.);
        if right || left {
            let (edge, end, side) = if right {
                (self.a.unwrap(), self.b, 1.)
            } else {
                (self.b.unwrap(), self.a, -1.)
            };
            let scale = 1. / (1. + edge.val().abs().min((edge.val() - s).abs()));
            let ymax = end.map_or(T::one(), |b| {
                let w = (b - edge) * side;
                w / (w + scale)
            });
            let y = ymax * t;
            let rem = T::one() - y;
            (
                edge + y / rem * (side * scale),
                (ymax / rem) * (scale) / rem,
            )
        } else {
            let a = self.a.unwrap();
            let w = self.b.unwrap() - a;
            (a + w * t, w)
        }
    }
    fn raw(self) -> Domain<f64> {
        Domain {
            a: self.a.map(|x| x.val()),
            b: self.b.map(|x| x.val()),
        }
    }
}
impl<T: Real> DecisionVanilla<T> {
    /// Increment over the first European on each region where extension wins.
    /// The caller handles deterministic observations and zero residual variance.
    pub(crate) fn holder_increment(
        self,
        extended: Self,
        fee: T,
        s: T,
        intervals: &mut Vec<(f64, f64)>,
    ) -> Result<T, E> {
        let q = EquityDecisionLaw::HolderExtendible {
            initial: self,
            extended,
            fee,
        }
        .choices(s)?;
        let mut premium = T::zero();
        let spot = |x: T| self.forward.val() * x.val().exp();
        for seg in q.sections()? {
            if seg.pick != Pick::Second {
                continue;
            }
            intervals.push((seg.lo.map_or(0., spot), seg.hi.map_or(f64::INFINITY, spot)));
            let d = Domain::section(seg, s)?;
            premium += q.b.interval(d, s)? - q.a.interval(d, s)?;
        }
        finite(premium)
    }

    /// Value of ±(continuation − fee) on one side of a first-shock cutoff.
    /// The caller selects the side where this payoff is nonnegative.
    pub(crate) fn restricted_payoff(
        self,
        s: T,
        cutoff: T,
        below: bool,
        fee: T,
        is_call: bool,
    ) -> Result<T, E> {
        let sign = if is_call { 1. } else { -1. };
        let d = Domain {
            a: (!below).then_some(cutoff),
            b: below.then_some(cutoff),
        };
        let branch = Branch::from(self, sign, -fee * sign);
        if self.stddev.val() == 0. || self.strike.val() == 0. {
            return branch.interval(d, s);
        }
        TapeScope::rollback_on_err(|| {
            // Joint exercise under the cash and share measures. Keep the
            // independent shock even when the correlation rounds to ±1.
            let total = s.val().hypot(self.stddev.val());
            let sd = crate::volatility_jet(&[s, self.stddev], &[1., 1.], 1., total);
            let direction = if below { 1. } else { -1. };
            let rho = s / sd * (-direction * self.phi());
            let d2 = log_ratio(self.forward, self.strike) / sd - sd * 0.5;
            let joint = |x: T, z: T, y: T| {
                ql_math::scaled_bivariate_normal_cdf(
                    self.discount.ln() + x.ln(),
                    z * direction,
                    y * self.phi(),
                    rho,
                    self.stddev.val() / total,
                )
            };
            let asset = joint(self.forward, cutoff - s, d2 + sd);
            let cash = joint(self.strike, cutoff, d2);
            let premium = fee * d.mass();
            let price = ((asset - cash) * self.phi() - premium) * sign;
            // A small spread of the three legs is better evaluated directly
            // from the conditional Black payoff in the selected region.
            let scale = asset.val().max(cash.val()).max(premium.val());
            (price.all_lanes_finite() && price.val() > 1e-5 * scale)
                .then_some(price)
                .ok_or(E::Numerical)
        })
        .or_else(|_| branch.interval(d, s))
    }
}

impl<T: Real> Branch<T> {
    pub(super) fn whole(mut self, s: T) -> T {
        if let Some(v) = &mut self.v {
            let m = v.stddev.val().max(s.val());
            if m > 0. {
                let a = v.stddev / m;
                let b = s / m;
                v.stddev = (a * a + b * b).sqrt() * m;
            }
        }
        gap(self, Self::zero(), T::zero())
    }
    fn weighted(self, z: T, s: T) -> T {
        let tilted = z - s;
        let near = z.val().abs().min(tilted.val().abs());
        // Both density and share-tilted density are below exp(-1800);
        // even the largest representable cash coefficient cannot rescue either.
        if near > 60. {
            return T::zero();
        }
        let offset = if z.val().abs() < tilted.val().abs() {
            z * z * 0.25
        } else {
            tilted * tilted * 0.25
        };
        let unit = 1. / std::f64::consts::TAU.sqrt();
        let m = (-tilted * tilted * 0.5 + offset).exp() * unit;
        let n = (-z * z * 0.5 + offset).exp() * unit;
        let x = s * (z - s * 0.5);
        let (a, b, tv) = self.parts(x, m, n);
        (scaled_diff(a, -b, x, m, n) + self.cash * n + tv) * (-offset).exp()
    }
    fn gl(self, d: Domain<T>, s: T, num: usize) -> Result<T, E> {
        let rule = gauss_legendre(num);
        let mut val = T::zero();
        for (&x, &w) in rule.nodes().iter().zip(rule.weights()) {
            let (z, j) = d.point((x + 1.) * 0.5, s.val());
            val += self.weighted(z, s) * j * (w * 0.5);
        }
        finite(val)
    }
    fn panel(self, d: Domain<T>, s: T, depth: usize, budget: f64) -> Result<T, E> {
        let low = self.raw().gl(d.raw(), s.val(), 16)?;
        let hi = self.gl(d, s, 32)?;
        if (low - hi.val()).abs() <= budget + 5e-11 * hi.val().abs() + f64::from_bits(8) {
            return Ok(hi);
        }

        let mid = match (d.a, d.b) {
            (Some(a), Some(b)) => a + (b - a) * 0.5,
            _ => d.point(0.5, s.val()).0,
        };
        if d.a.is_some_and(|a| a.val() >= mid.val()) || d.b.is_some_and(|b| b.val() <= mid.val()) {
            return Ok(hi);
        }
        if depth == 0 {
            let finer = self.gl(
                Domain {
                    a: d.a,
                    b: Some(mid),
                },
                s,
                32,
            )? + self.gl(
                Domain {
                    a: Some(mid),
                    b: d.b,
                },
                s,
                32,
            )?;
            if (finer.val() - hi.val()).abs()
                <= budget + 2e-8 * finer.val().abs() + f64::from_bits(8)
            {
                return Ok(finer);
            }
            return Err(E::Numerical);
        }
        Ok(self.panel(
            Domain {
                a: d.a,
                b: Some(mid),
            },
            s,
            depth - 1,
            budget * 0.5,
        )? + self.panel(
            Domain {
                a: Some(mid),
                b: d.b,
            },
            s,
            depth - 1,
            budget * 0.5,
        )?)
    }
    /// In a zero-residual branch there is a genuine intrinsic kink; integrate
    /// the *selected affine pieces* instead of differentiating sampled max().
    fn affine_interval(self, v: DecisionVanilla<T>, d: Domain<T>, s: T) -> Result<T, E> {
        let k = if v.strike.val() == 0. {
            None
        } else {
            Some(log_ratio(v.strike, v.forward) / s + s * 0.5)
        };
        let (lo, hi) = if v.is_call {
            (
                match (d.a, k) {
                    (Some(a), Some(b)) => Some(a.max_val(b)),
                    (a, b) => a.or(b),
                },
                d.b,
            )
        } else {
            if k.is_none() {
                return Ok(self.cash * d.mass());
            }
            (
                d.a,
                match (d.b, k) {
                    (Some(a), Some(b)) => Some(a.min_val(b)),
                    (a, b) => a.or(b),
                },
            )
        };
        let mut value = self.cash * d.mass();
        if !matches!((lo,hi),(Some(a),Some(b)) if a.val()>=b.val()) {
            let mass = Domain { a: lo, b: hi }.mass();
            let moment = Domain {
                a: lo.map(|a| a - s),
                b: hi.map(|b| b - s),
            }
            .mass();
            let payoff = if (v.forward.val() - v.strike.val()).abs() < 0.01 * v.strike.val()
                && s.val() < 0.05
            {
                // Difference of the tilted and untilted probabilities, without subtracting two CDFs near 1.
                let band = |x: Option<T>| {
                    x.map_or(T::zero(), |a| {
                        let m = a - s * 0.5;
                        if s.val() * (1. + m.val().abs()) < 1e-3 {
                            m.norm_pdf() * s * (T::one() + ((m * s) * (m * s) - s * s) / 24.)
                        } else {
                            Domain {
                                a: Some(a - s),
                                b: Some(a),
                            }
                            .mass()
                        }
                    })
                };
                (v.forward - v.strike) * mass + v.forward * (band(lo) - band(hi))
            } else {
                v.forward * moment - v.strike * mass
            };
            value += v.discount * payoff * (v.phi() * self.sign);
        }
        finite(value)
    }
    fn interval(self, d: Domain<T>, s: T) -> Result<T, E> {
        if let Some(v) = self.v
            && (v.stddev.val() == 0. || v.strike.val() == 0.)
        {
            return self.affine_interval(v, d, s);
        }
        let (mut knots, mut lo) = (vec![], d.a);
        let mut add = |x: f64| {
            if x.is_finite()
                && d.a
                    .is_none_or(|a| x - a.val() > 16. * f64::EPSILON * (1. + x.abs()))
                && d.b
                    .is_none_or(|b| b.val() - x > 16. * f64::EPSILON * (1. + x.abs()))
            {
                knots.push(x);
            }
        };
        for c in [0., s.val()] {
            for off in [-10., -6., -3., 0., 3., 6., 10.] {
                add(c + off);
            }
        }
        add(s.val() * 0.5);
        for k in [1., 3., 8., 16., 32., 48., 64.] {
            if let Some(a) = d.a
                && a.val() > s.val() + 3.
            {
                add(a.val() + k / (a.val() - s.val()));
            }
            if let Some(b) = d.b
                && b.val() < -3.
            {
                add(b.val() - k / b.val().abs());
            }
        }
        if let Some(v) = self.v
            && v.strike.val() > 0.
        {
            let middle = log_ratio(v.strike.val(), v.forward.val()) / s.val() + 0.5 * s.val();
            let w = v.stddev.val() / s.val();
            for off in [-10., -5., -2., 0., 2., 5., 10.] {
                add(middle + off * w);
            }
        }
        knots.sort_by(f64::total_cmp);
        knots.dedup();
        let mut pieces = vec![];
        let mut scale = 0.;
        for hi in knots.into_iter().map(|v| Some(T::from_f64(v))).chain([d.b]) {
            let p = Domain { a: lo, b: hi };
            scale += self.raw().gl(p.raw(), s.val(), 16)?.abs();
            pieces.push(p);
            lo = hi;
        }
        let budget = scale * 2e-12 / pieces.len() as f64;
        let mut out = T::zero();
        for p in pieces {
            out += self.panel(p, s, 6, budget)?;
        }
        finite(out)
    }
}
impl<T: Real> Choices<T> {
    pub(super) fn price(self, s: T) -> Result<EquityDecisionExpectation<T>, E> {
        let sections = self.sections()?;
        let mut out = EquityDecisionExpectation {
            value: T::zero(),
            first_probability: T::zero(),
            second_probability: T::zero(),
            lapse_probability: T::zero(),
            indifference_at_atom: false,
        };
        for seg in sections {
            out.indifference_at_atom |= seg.tie;
            let d = Domain::section(seg, s)?;
            let mass = finite(d.mass())?;
            match seg.pick {
                Pick::First => out.first_probability += mass,
                Pick::Second => out.second_probability += mass,
                Pick::Lapse => {
                    out.lapse_probability += mass;
                    continue;
                }
            }
            let branch = self.branch(seg.pick);
            out.value += if d.a.is_none() && d.b.is_none() {
                branch.whole(s)
            } else {
                branch.interval(d, s)?
            };
        }
        finite(out.value)?;
        finite(out.first_probability)?;
        finite(out.second_probability)?;
        finite(out.lapse_probability)?;
        if out.value.val() < 0. {
            Err(E::Numerical)
        } else {
            Ok(out)
        }
    }
}
