use super::*;
use ql_ad::try_ift_lift_1d;
use ql_math::inv_norm_cdf_f64;
/// A finite logarithmic multiplier boundary. Natural support is unbounded.
#[derive(Copy, Clone, Debug)]
pub(super) struct Section<T> {
    pub lo: Option<T>,
    pub hi: Option<T>,
    pub pick: Pick,
    pub tie: bool,
}
fn asym(a: Branch<f64>, b: Branch<f64>, upper: bool) -> Result<f64, E> {
    let (am, ac) = a.limits(upper);
    let (bm, bc) = b.limits(upper);
    let (m, c) = (finite(am - bm)?, finite((ac - bc) + (a.cash - b.cash))?);
    Ok(if upper {
        if m != 0. { m } else { c }
    } else if c != 0. {
        c
    } else {
        m
    })
}
fn midpoint(a: Option<f64>, b: Option<f64>) -> f64 {
    match (a, b) {
        (None, None) => 0.,
        (Some(x), None) => x + (1. + 0.1 * x.abs()),
        (None, Some(y)) => y - (1. + 0.1 * y.abs()),
        (Some(x), Some(y)) => x + (y - x) * 0.5,
    }
}
fn root<T: Real>(
    a: Branch<T>,
    b: Branch<T>,
    lower: Option<f64>,
    upper: Option<f64>,
) -> Result<Option<T>, E> {
    let (ap, bp) = (a.raw(), b.raw());
    let fun = |x: f64| comparison(ap, bp, x);
    let fl = if let Some(x) = lower {
        fun(x)?
    } else {
        asym(ap, bp, false)?
    };
    let fu = if let Some(x) = upper {
        fun(x)?
    } else {
        asym(ap, bp, true)?
    };
    if fl == 0. || fu == 0. || fl.is_sign_positive() == fu.is_sign_positive() {
        return Ok(None);
    }
    let lo_sign = fl.is_sign_positive();
    let edge = |end: Option<f64>,
                opposite: Option<f64>,
                direction: f64,
                positive: bool|
     -> Result<f64, E> {
        if let Some(y) = end {
            return Ok(y);
        }
        let start = opposite.unwrap_or(0.);
        let mut step = 1.;
        for _ in 0..1100 {
            let x = start + step * direction;
            if !x.is_finite() {
                break;
            }
            let v = fun(x)?;
            if v != 0. && (v > 0.) == positive {
                return Ok(x);
            }
            step *= 2.;
        }
        Err(E::Boundary)
    };
    let mut lo = edge(lower, upper, -1., lo_sign)?;
    let mut hi = edge(upper, lower, 1., !lo_sign)?;
    let mut x = midpoint(Some(lo), Some(hi));
    for _ in 0..1100 {
        x = lo + (hi - lo) * 0.5;
        if x == lo || x == hi {
            break;
        }
        let y = fun(x)?;
        if y == 0. {
            break;
        }
        if (y > 0.) == lo_sign { lo = x } else { hi = x }
    }
    if !x.is_finite() {
        return Err(E::Boundary);
    }
    // Both residual and spatial derivatives are multiplied by the same fixed
    // scale at the root; mixed parameter derivatives therefore survive the IFT.
    let (y, dx, dxx) = chooser_tail(a, b, T::from_f64(x)).unwrap_or_else(|| {
        let m = x.min(0.).exp();
        let (da, d2a) = a.slopes(x, m);
        let (db, d2b) = b.slopes(x, m);
        (gap(a, b, T::from_f64(x)), da - db, d2a - d2b)
    });
    let lifted =
        try_ift_lift_1d(x, |_| y - T::from_f64(y.val()), dx, dxx).map_err(|_| E::Boundary)?;
    Ok(Some(lifted))
}
impl<T: Real> DecisionVanilla<T> {
    /// Logarithmic diffusion multiplier at which the continuation equals the fee.
    pub(crate) fn compound_boundary(self, fee: T) -> Result<T, E> {
        root(Branch::from(self, 1., -fee), Branch::zero(), None, None)?.ok_or(E::Boundary)
    }
}

impl<T: Real> Choices<T> {
    pub(super) fn sections(self) -> Result<Vec<Section<T>>, E> {
        let mut cuts = vec![];
        let mut previous = None;
        for b in [self.a, self.b] {
            if let Some(v) = b.v
                && v.strike.val() > 0.
                && v.stddev.val() == 0.
            {
                if let Some((k, f)) = previous
                    && v.strike.same_value_and_risk(&k)
                    && v.forward.same_value_and_risk(&f)
                {
                    continue;
                }
                previous = Some((v.strike, v.forward));
                cuts.push(log_ratio(v.strike, v.forward));
            }
        }
        if cuts.len() == 2
            && cuts[0].val() == cuts[1].val()
            && !cuts[0].same_value_and_risk(&cuts[1])
        {
            return Err(E::Boundary);
        }
        if self.mode == Mode::Holder {
            let a = self.a.v.unwrap();
            let b = self.b.v.unwrap();
            if b.stddev.val() > 0. && b.strike.val() > 0. {
                let w = (a.discount.val() / b.discount.val()) * (a.forward.val() / b.forward.val());
                if 0. < w && w < 1. {
                    let v = b.stddev.val();
                    let turn = log_ratio(b.strike.val(), b.forward.val())
                        + v * (b.phi() * inv_norm_cdf_f64(w) - 0.5 * v);
                    let t = T::from_f64(finite(turn)?);
                    let g = gap(self.a, self.b, t);
                    let initial = gap(self.a, Branch::zero(), t);
                    if initial.val() > 0.
                        && g.has_nonzero_derivative_lanes()
                        && g.val().abs() <= 8. * f64::EPSILON * initial.val()
                    {
                        return Err(E::Boundary);
                    }
                    cuts.push(t); // numerical monotonicity cut only
                }
            }
        }
        let sort = |c: &mut Vec<T>| {
            c.sort_by(|a, b| a.val().total_cmp(&b.val()));
            c.dedup_by(|a, b| a.val() == b.val());
        };
        sort(&mut cuts);
        if self.mode != Mode::Writer {
            let base = cuts.clone();
            for i in 0..=base.len() {
                let (lo, hi) = (
                    i.checked_sub(1).map(|j| base[j].val()),
                    base.get(i).map(|t| t.val()),
                );
                if let Some(r) = root(self.a, self.b, lo, hi)? {
                    cuts.push(r)
                }
                // The immediate payoff is nonnegative; no second comparison against
                // zero is needed on its ITM side. On its flat side A-B already is -B.
            }
        }
        sort(&mut cuts);
        let mut out: Vec<Section<T>> = vec![];
        for i in 0..=cuts.len() {
            let (lo, hi) = (i.checked_sub(1).map(|j| cuts[j]), cuts.get(i).copied());
            let x = midpoint(lo.map(|t| t.val()), hi.map(|t| t.val()));
            let (pick, tie) = self.pick(x)?;
            if let Some(last) = out.last_mut()
                && last.pick == pick
            {
                last.hi = hi;
                last.tie |= tie;
            } else {
                out.push(Section { lo, hi, pick, tie });
            }
        }
        Ok(out)
    }
}
