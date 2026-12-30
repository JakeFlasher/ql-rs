//! Exercise envelope of separately linearized continuation, call and put
//! values. The intersection knots move with the market; extrapolation is flat.
use crate::DatedCallableBondError as E;
use ql_ad::Real;
#[derive(Clone, Copy)]
pub(super) struct Branches<T> {
    pub cont: T,
    pub put: Option<T>,
    pub call: Option<T>,
}
impl<T: Real> Branches<T> {
    pub fn value(&self) -> T {
        let v = self.put.map_or(self.cont, |p| self.cont.max_val(p));
        self.call.map_or(v, |c| v.min_val(c))
    }
}
struct Cell<T> {
    lo: T,
    hi: T,
    left: T,
    right: T,
}
#[derive(Default)]
pub(super) struct Envelope<T> {
    cells: Vec<Cell<T>>,
}
impl<T: Real> Envelope<T> {
    pub fn is_empty(&self) -> bool {
        self.cells.is_empty()
    }
    pub fn extend(&mut self, a: f64, b: f64, l: Branches<T>, r: Branches<T>) -> Result<(), E> {
        let lerp = |x: T, y: T, u: T| u.mul_add(y - x, x);
        let mut roots = [None, None];
        for (i, (l1, r1)) in [(l.put, r.put), (l.call, r.call)].into_iter().enumerate() {
            if let (Some(lp), Some(rp)) = (l1, r1) {
                let (x, y) = (lp - l.cont, rp - r.cont);
                let tied = |x: T| x.val() == 0. && x.has_nonzero_derivative_lanes();
                // A tie on the entire interval has no transverse derivative.
                // At a single mesh vertex first risk has a limit, but the
                // adjoining linear segments can have different second risks.
                if ((tied(x) || tied(y)) && x.val() == 0. && y.val() == 0.)
                    || T::needs_second_order() && (tied(x) || tied(y))
                {
                    return Err(E::ExerciseKink);
                }
                if x.val() < 0. && y.val() > 0. || x.val() > 0. && y.val() < 0. {
                    roots[i] = Some(x / (x - y));
                }
            }
        }
        if let [Some(x), Some(y)] = roots
            && x.val() > y.val()
        {
            roots.swap(0, 1)
        }
        let position = |v: T| T::from_f64(a) + v * (b - a);
        let mut u = T::zero();
        for v in roots.into_iter().flatten().chain([T::one()]) {
            let (lo, hi) = (position(u), position(v));
            if hi.val() <= lo.val() {
                continue;
            }
            let mid = (u + v) * 0.5;
            let mut active = (l.cont, r.cont);
            if let (Some(x), Some(y)) = (l.put, r.put)
                && lerp(x, y, mid).val() > lerp(l.cont, r.cont, mid).val()
            {
                active = (x, y);
            }
            if let (Some(x), Some(y)) = (l.call, r.call)
                && lerp(x, y, mid).val() < lerp(active.0, active.1, mid).val()
            {
                active = (x, y);
            }
            self.cells.push(Cell {
                lo,
                hi,
                left: lerp(active.0, active.1, u),
                right: lerp(active.0, active.1, v),
            });
            u = v;
        }
        Ok(())
    }
    pub fn expectation(&self, mean: T, sd: T) -> T {
        if sd.val() == 0. {
            let i = self.cells.partition_point(|c| c.hi.val() < mean.val());
            let Some(c) = self.cells.get(i) else {
                return self.cells[i - 1].right;
            };
            if mean.val() <= c.lo.val() {
                return c.left;
            }
            let w = (mean - c.lo) / (c.hi - c.lo);
            return w.mul_add(c.right - c.left, c.left);
        }
        let first = &self.cells[0];
        let mut a = (first.lo - mean) / sd;
        let (mut cdf, mut sf, mut phi) = (a.norm_cdf(), (-a).norm_cdf(), a.norm_pdf());
        let mut value = cdf * first.left;
        for c in &self.cells {
            let w = (c.hi - c.lo) / sd;
            let b = (c.hi - mean) / sd;
            let (cb, sb, pb) = (b.norm_cdf(), (-b).norm_cdf(), b.norm_pdf());
            if w.val() * (1. + a.val().abs().max(b.val().abs())) < 0.10 {
                // Direct local Gaussian moments avoid cancellation on tiny subcells.
                for (u, weight) in [
                    (0.3399810435848563, 0.6521451548625461),
                    (0.8611363115940526, 0.3478548451374538),
                ] {
                    for v in [0.5 - 0.5 * u, 0.5 + 0.5 * u] {
                        value += w
                            * (0.5 * weight)
                            * (a + w * v).norm_pdf()
                            * ((c.right - c.left) * v + c.left);
                    }
                }
            } else {
                let mass = if a.val() >= 0. { sf - sb } else { cb - cdf };
                let right = ((phi - pb - a * mass) / w).max_val(T::zero()).min_val(mass);
                value += c.left * (mass - right) + c.right * right;
            }
            (a, cdf, sf, phi) = (b, cb, sb, pb);
        }
        value + sf * self.cells.last().expect("nonempty envelope").right
    }
}
