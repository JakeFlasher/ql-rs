//! Center small Gaussian exponentials at their *true mean*, including when
//! opposite first-order loadings cancel and the leading random term is quadratic.
use super::{TwoAssetError as E, atom, check};
use ql_ad::{Real, try_ift_lift_1d_iterated};
use ql_math::brent_solve;

pub(super) const MAX_LOAD: f64 = 0.001;
const LIMIT: f64 = 96.;
const N: usize = 18;
fn sum_err(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let z = s - a;
    (s, (a - (s - z)) + (b - z))
}
/// Keep the submitted products' roundoff as well as their summed moneyness.
/// Arithmetic in T still supplies the ordinary linear and quadratic jets.
pub(super) fn gap<T: Real>(a: [T; 2], b: [T; 2], cash: T, k: T, raw: T) -> T {
    let x = a[0].val() * b[0].val();
    let y = a[1].val() * b[1].val();
    if !raw.all_lanes_finite()
        || !(x + y).is_finite()
        || [x, y]
            .iter()
            .enumerate()
            .any(|(i, v)| !v.is_normal() && a[i].val() != 0. && b[i].val() != 0.)
    {
        let w = ql_ad::ScaledJetCoeff::from_f64(1.);
        return T::sum_products(&[
            (w, [a[0], b[0]]),
            (w, [a[1], b[1]]),
            (w, [cash, T::one()]),
            (-w, [k, T::one()]),
        ]);
    }
    let (ab, e) = sum_err(x, y);
    let (mean, e1) = sum_err(ab, cash.val());
    let (d, e2) = sum_err(mean, -k.val());
    let v =
        d + (e + e1 + e2 + a[0].val().mul_add(b[0].val(), -x) + a[1].val().mul_add(b[1].val(), -y));
    if v == raw.val() {
        raw
    } else {
        T::from_f64(v) + (raw - raw.val())
    }
}
/// exp(pz-p²/2)=sum p^n He_n(z)/n!. On the integration domain |p z|<=0.096;
/// the omitted tail is below 1e-33 per unit coefficient. The recurrence
/// combines opposite coefficients *before* multiplying by a Gaussian moment.
pub(super) struct Center<T: Real> {
    c: [T; N + 1],
    powers: [T; N + 1],
}
impl<T: Real> Center<T> {
    pub(super) fn new(a: [T; 2], p: [T; 2], net: T) -> Self {
        let mut c = [T::zero(); N + 1];
        c[0] = net;
        c[1] = if net.val() == a[0].val() + a[1].val() {
            let v = a[0] * p[0] + a[1] * p[1];
            gap(a, p, T::zero(), T::zero(), v)
        } else {
            let one = ql_ad::ScaledJetCoeff::from_f64(1.);
            T::sum_products(&[
                (one, [a[0], p[0]]),
                (-one, [a[0], p[1]]),
                (one, [net, p[1]]),
            ])
        };
        for n in 2..=N {
            let k = n as f64;
            c[n] = (c[n - 1] * ((p[0] + p[1]) / k)) - ((c[n - 2] * p[0]) / k) * (p[1] / (k - 1.));
        }
        // Power coefficients isolate the origin from z²: computing He₂(z)
        // first would round z²−1 to −1 inside a narrow exercise window.
        let mut powers = [T::zero(); N + 1];
        for (k, power) in powers.iter_mut().enumerate().skip(1) {
            let mut mult = 1.;
            for n in (k..=N).step_by(2) {
                *power = c[n].mul_add(T::from_f64(mult), *power);
                mult *= -(((n + 1) * (n + 2)) as f64) / ((n + 2 - k) as f64);
            }
        }
        Self { c, powers }
    }
    pub(super) fn value(&self, z: T, gap: T) -> T {
        // Combine constant terms in descending order *after* adding moneyness.
        let mut b = gap;
        let mut h = -1.;
        for n in (2..=N).step_by(2) {
            b = self.c[n].mul_add(T::from_f64(h), b);
            h *= -((n + 1) as f64);
        }
        let v = self.powers[1..]
            .iter()
            .rev()
            .fold(T::zero(), |v, &a| v.mul_add(z, a));
        v.mul_add(z, b)
    }
    fn derivative(&self, z: T, order: usize) -> T {
        (order..=N).rev().fold(T::zero(), |v, n| {
            v.mul_add(
                z,
                self.powers[n]
                    * if order == 1 {
                        n as f64
                    } else {
                        (n * (n - 1)) as f64
                    },
            )
        })
    }
    fn boundary_moment(&self, z: T) -> T {
        let (mut old, mut h, mut v) = (T::zero(), T::one(), T::zero());
        for (n, &coeff) in self.c.iter().enumerate().skip(1) {
            v = coeff.mul_add(h, v);
            (old, h) = (h, z.mul_add(h, -old * ((n - 1) as f64)));
        }
        v * z.norm_pdf()
    }
}
/// A signed exponential pair has at most one stationary point before truncation.
/// Center both the extremum and the residual; exp(-p²/2) itself may round to one.
pub(super) fn cuts(
    a: [f64; 2],
    p: [f64; 2],
    gap0: f64,
    tilt: f64,
    limit: f64,
    net: f64,
) -> Result<(Vec<f64>, bool, bool), E> {
    let c = Center::new(a, p, net);
    let term = |z: f64| c.value(z, gap0) + (a[0] * (p[0] * (z - p[0] * 0.5)).exp()) * tilt.exp_m1();
    let mut nodes = vec![-limit, limit];
    let (ap, bq) = (a[0] * p[0], a[1] * p[1]);
    if p[0] != p[1] && ap != 0. && bq != 0. && ap.signum() != bq.signum() {
        let log = if c.c[1].abs() < 0.5 * ap.abs() {
            (-c.c[1] / ap).ln_1p()
        } else {
            bq.abs().ln() - ap.abs().ln()
        };
        let x = (p[0] + p[1]) * 0.5 + (log - tilt) / (p[0] - p[1]);
        if x > -limit && x < limit {
            nodes.insert(1, x);
        }
    }
    let first = check(term(-limit))?;
    let mut roots = vec![];
    let mut tangent = false;
    for x in nodes.windows(2) {
        let (l, r) = (x[0], x[1]);
        let (fl, fr) = (check(term(l))?, check(term(r))?);
        if r != limit && fr == 0. {
            tangent = true
        }
        if (fl < 0. && fr > 0.) || (fl > 0. && fr < 0.) {
            roots.push(brent_solve(term, l, r, 0., 240).map_err(|_| E::NoConvergence)?);
        }
    }
    let inside = if first == 0. {
        check(term((nodes[0] + nodes[1]) * 0.5))?
    } else {
        first
    };
    Ok((roots, inside > 0., tangent))
}
pub(super) fn moments<T: Real>(
    factor: &mut super::line::OneFactor<'_, T>,
    mean: T,
    gap: T,
    call: bool,
    at: bool,
    dr: Option<[T; 3]>,
) -> Result<[T; 3], E> {
    let (a, p, sum) = (factor.amounts, factor.loads, factor.net);
    let same = p[0] - p[1];
    if same.val() == 0. && sum.val() == 0. {
        return atom(
            mean,
            gap,
            call,
            at,
            same.has_nonzero_derivative_lanes()
                || sum.has_nonzero_derivative_lanes()
                || dr.is_some(),
        )
        .map(|v| factor.constant(v));
    }
    let ctr = Center::new(a, p, sum);
    if ctr.c[1..].iter().all(|x| x.val() == 0.) && gap.val() == 0. {
        return Err(E::Numerical);
    }
    let (roots, mut positive, tangent) = cuts(
        a.map(Real::val),
        p.map(Real::val),
        gap.val(),
        0.,
        LIMIT,
        sum.val(),
    )?;
    let active = [a[0], a[1], p[0], p[1], gap]
        .iter()
        .any(Real::has_nonzero_derivative_lanes);
    if tangent && (active || dr.is_some()) {
        return Err(E::UndefinedRisk);
    }
    if roots.is_empty() {
        return Ok(factor.constant(if positive == call {
            [if call { gap } else { -gap }, T::one(), mean]
        } else {
            [T::zero(); 3]
        }));
    }
    let mut low = None;
    let mut out = [T::zero(); 3];
    let sign = if call { 1. } else { -1. };
    for r in roots.into_iter().map(Some).chain([None]) {
        let high = if let Some(x) = r {
            let z = T::from_f64(x);
            if active {
                let slope = ql_ad::TapeScope::probe(|| ctr.derivative(z, 1).val());
                Some(
                    try_ift_lift_1d_iterated(x, slope, |z| ctr.value(z, gap))
                        .map_err(|_| E::UndefinedRisk)?,
                )
            } else {
                Some(z)
            }
        } else {
            None
        };
        if let (Some(dr), Some(z)) = (dr, high) {
            let x = [0, 1].map(|i| a[i] * (p[i] * (z - p[i] * 0.5)).exp());
            let deriv = [ctr.derivative(z, 1), ctr.derivative(z, 2)];
            let delta = super::line::correlation_terms(
                x,
                p,
                z,
                [mean - gap, gap - sum],
                dr,
                sign,
                Some(deriv),
            );
            for j in 0..3 {
                out[j] += delta[j];
            }
        }
        if positive == call {
            factor.record(low, high);
            let close = low.zip(high).filter(|&(l, h): &(T, T)| {
                (h.val() - l.val()) * (1. + l.val().abs().max(h.val().abs())) < 0.3
            });
            if let Some((l, h)) = close {
                let rule = ql_math::quadrature::gauss_legendre(8);
                let half = (h - l) * 0.5;
                for (&u, &w) in rule.nodes().iter().zip(rule.weights()) {
                    let z = l + half * (1. + u);
                    let m = half * z.norm_pdf() * w;
                    out[0] += ctr.value(z, gap) * sign * m;
                    out[1] += m;
                    out[2] += ctr.value(z, mean) * m;
                }
            } else {
                let pr = super::line::mass(low, high, T::zero());
                let m = low.map_or(T::zero(), |z| ctr.boundary_moment(z))
                    - high.map_or(T::zero(), |z| ctr.boundary_moment(z));
                out[0] += gap.mul_add(pr, m) * sign;
                out[1] += pr;
                out[2] += mean.mul_add(pr, m);
            }
        }
        low = high;
        positive = !positive;
    }
    Ok(out)
}
