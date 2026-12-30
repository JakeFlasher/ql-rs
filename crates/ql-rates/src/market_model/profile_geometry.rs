use super::calibration::{norm, residual_radius};
use thiserror::Error;

#[derive(Clone, Copy, Debug, Error, PartialEq, Eq)]
pub enum ProfileGeometryError {
    #[error("invalid profile dimensions or bounds")]
    InvalidInput,
    #[error("nonnegative profile cannot attain both radii")]
    Infeasible,
    #[error("profile optimality search exhausted its budget")]
    Budget,
    #[error("profile geometry cannot be resolved at this precision")]
    Numerical,
}
type Result<T> = std::result::Result<T, ProfileGeometryError>;

/// Intersect the sphere ||x||²+z²=R² with the cylinder ||x−center||=S,
/// in the original nonnegative slab coordinates. If final_allowed is false, z=0.
#[derive(Clone, Copy, Debug)]
pub struct ProfileGeometry<'a> {
    pub center: &'a [f64],
    pub prior: &'a [f64],
    pub final_prior: f64,
    pub sphere_radius: f64,
    pub cylinder_radius: f64,
    pub final_weight: f64,
    pub final_allowed: bool,
}

#[derive(Clone, Debug)]
pub struct ProfileSolution {
    pub early: Vec<f64>,
    pub final_loading: f64,
    /// ||x−prior||² + final_weight (z−final_prior)².
    pub squared_deformation: f64,
    /// Absolute upper bound on the possible improvement in squared_deformation (to roundoff).
    pub optimality_gap: f64,
}

fn dot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).fold(0., |v, (&a, &b)| a.mul_add(b, v))
}
fn distance(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).fold(0., |r, (&a, &b)| f64::hypot(r, a - b))
}

fn nonnegative(v: f64) -> bool {
    v >= 0. && v.is_finite()
}

fn orthant_extrema(c: &[f64]) -> (f64, f64) {
    let high = |s: f64| {
        let p = c.iter().fold(0., |z, &a| f64::hypot(z, (s * a).max(0.)));
        if p > 0. {
            p
        } else {
            c.iter().map(|&a| s * a).fold(f64::NEG_INFINITY, f64::max)
        }
    };
    (-high(-1.), high(1.))
}

// Maximize s*c·x on the nonnegative unit sphere. Ties use the prior,
// then the first attaining axis (positive coordinates, not arbitrary signs).
fn axis(c: &[f64], u: &[f64], s: f64) -> Vec<f64> {
    let mut x: Vec<_> = c.iter().map(|&a| (s * a).max(0.)).collect();
    let mut r = norm(&x);
    if r == 0. {
        let v = c.iter().map(|&a| s * a).fold(f64::NEG_INFINITY, f64::max);
        if v == 0. {
            for (i, p) in x.iter_mut().enumerate() {
                if c[i] == 0. {
                    *p = u[i];
                }
            }
            r = norm(&x);
        }
        if r == 0. {
            let mut j = c.iter().position(|&a| s * a == v).unwrap();
            for i in j + 1..c.len() {
                if s * c[i] == v && u[i] > u[j] {
                    j = i;
                }
            }
            x[j] = 1.;
            return x;
        }
    }
    if !r.is_normal() {
        let scale = x.iter().copied().fold(0., f64::max);
        for p in &mut x {
            *p /= scale;
        }
        r = norm(&x);
    }
    for p in &mut x {
        *p /= r;
    }
    x
}

fn extreme_points(c: &[f64], u: &[f64], r: f64, free: bool) -> (Vec<f64>, Vec<f64>, f64) {
    let mut a: Vec<_> = c.iter().map(|&v| v.max(0.)).collect();
    let mut b = axis(c, u, -1.);
    // Inside the ball the orthant projection is already the closest
    // point. Normalizing and rescaling can lose a zero cylinder radius.
    let ra = norm(&a);
    if ra > r || (!free && ra < r) {
        a = axis(c, u, 1.);
        for x in &mut a {
            *x *= r;
        }
    }
    for x in &mut b {
        *x *= r;
    }
    if free && distance(&b, c) < norm(c) {
        b.fill(0.);
    }
    let z = if free { residual_radius(r, ra) } else { 0. };
    (a, b, z)
}

// Pair each extreme dot product c·v with its actual perpendicular norm.
// Avoid subtracting squares when the local caplet is nearly deterministic.
pub(super) fn extreme_rays(c: &[f64]) -> [(f64, f64); 2] {
    let (lo, hi) = orthant_extrema(c);
    // With both signs present the extrema are the norms of the two
    // disjoint coordinate sets. Otherwise one ray lies on a single axis.
    if lo <= 0. && hi >= 0. {
        return [(lo, hi), (hi, -lo)];
    }
    let axis = if lo > 0. { lo } else { hi };
    let i = c.iter().position(|&x| x == axis).unwrap();
    let side = c[..i]
        .iter()
        .chain(&c[i + 1..])
        .copied()
        .fold(0., f64::hypot);
    if lo > 0. {
        [(lo, side), (hi, 0.)]
    } else {
        [(lo, 0.), (hi, side)]
    }
}

// Work in the projection plane. Normalizing the optimal direction and
// then measuring its length can reverse the bounds for a very small offset.
fn cylinder_range(c: &[f64], r: f64, free: bool) -> (f64, f64) {
    if r == 0. {
        let d = norm(c);
        return (d, d);
    }
    let [(min, side_min), (max, side_max)] = extreme_rays(c);
    let q = if free { max.clamp(0., r) } else { r };
    let lo = (q - max).hypot(side_max);
    let rim = (r - min).hypot(side_min);
    let hi = if free { rim.max(norm(c)) } else { rim };
    (lo.min(hi), hi.max(lo))
}

/// Smallest and largest attainable cylinder radii at fixed sphere radius.
pub fn profile_cylinder_range(
    center: &[f64],
    sphere_radius: f64,
    final_allowed: bool,
) -> Result<(f64, f64)> {
    if !nonnegative(sphere_radius) || center.iter().any(|a| !a.is_finite()) {
        return Err(ProfileGeometryError::InvalidInput);
    }
    if center.is_empty() {
        return if final_allowed || sphere_radius == 0. {
            Ok((0., 0.))
        } else {
            Err(ProfileGeometryError::Infeasible)
        };
    }
    let (lo, hi) = cylinder_range(center, sphere_radius, final_allowed);
    if lo.is_finite() && hi.is_finite() {
        Ok((lo, hi))
    } else {
        Err(ProfileGeometryError::Numerical)
    }
}

struct Search {
    c: Vec<f64>,
    h: Vec<f64>,
    r: f64,
    s: f64,
    v: f64,
    w: f64,
    wz: f64,
    geom_to_prior: f64,
    free: bool,
    eps: f64,
    tol: f64,
    left: usize,
    best: f64,
    unresolved: f64,
    x: Vec<f64>,
    z: f64,
}
impl Search {
    fn charge(&mut self) -> Result<()> {
        self.left = self
            .left
            .checked_sub(1)
            .ok_or(ProfileGeometryError::Budget)?;
        Ok(())
    }
    // Distances to the offset center use differences of reconstructed coordinates;
    // allow that extra cancellation, but never absorb an entire small radius.
    fn cylinder_roundoff(&self) -> f64 {
        self.eps * (32. * self.s).min(1.)
    }

    fn consider(&mut self, x: &[f64], z: f64) {
        if !nonnegative(z) || (!self.free && z != 0.) || x.iter().any(|&v| !nonnegative(v)) {
            return;
        }
        if (norm(x).hypot(z) - self.r).abs() > self.eps * self.r
            || (distance(x, &self.c) - self.s).abs() > self.cylinder_roundoff()
        {
            return;
        }
        let score = self.w * dot(x, &self.h)
            + (self.wz - self.w) * self.geom_to_prior * dot(x, &self.c)
            + self.wz * self.v * z;
        if score > self.best {
            self.best = score;
            self.x.clear();
            self.x.extend_from_slice(x);
            self.z = z;
        }
    }
    fn height(&self, r: f64) -> f64 {
        if self.free {
            residual_radius(self.r, r)
        } else {
            0.
        }
    }
    fn seed(&mut self, p: ProfileGeometry<'_>, scale: f64) -> Result<bool> {
        // Locate tangencies in the caller's coordinates, as in
        // profile_cylinder_range. Separately scaling S can move an endpoint.
        let (low, high) = cylinder_range(p.center, p.sphere_radius, self.free);
        // Permit only rounding noise in the actual radius, not the optimization tolerance.
        if self.s < low / scale - self.eps || self.s > high / scale + self.eps {
            return Err(ProfileGeometryError::Infeasible);
        }
        let mut l = 0.;
        let mut h = 1.;
        let (mut a, mut b, z) = extreme_points(p.center, &self.h, p.sphere_radius, self.free);
        for v in a.iter_mut().chain(&mut b) {
            *v /= scale;
        }
        self.consider(&a, z / scale);
        self.consider(&b, if norm(&b) == 0. { self.height(0.) } else { 0. });
        // A rounded tangency or chord can miss all admissible points
        // when a single coordinate ULP exceeds the cylinder tolerance.
        let close = 32. * self.s <= 1. && self.cylinder_roundoff() <= f64::EPSILON * self.r;
        if p.cylinder_radius == low
            || p.cylinder_radius == high
            || self.s == distance(&a, &self.c)
            || self.s == distance(&b, &self.c)
        {
            // At maximum distance the origin may tie a point on the rim.
            if self.free && p.cylinder_radius == norm(p.center) {
                self.consider(&vec![0.; self.c.len()], self.r);
            }
            if close && self.s > 0. && !self.best.is_finite() {
                return Ok(false);
            }
            return self
                .best
                .is_finite()
                .then_some(true)
                .ok_or(ProfileGeometryError::Numerical);
        }
        let mut nearest = (f64::INFINITY, Vec::new());
        for _ in 0..64 {
            let t = 0.5 * (l + h);
            let mut x: Vec<_> = a
                .iter()
                .zip(&b)
                .map(|(&u, &v)| (1. - t) * u + t * v)
                .collect();
            if !self.free {
                let d = norm(&x);
                if d > 0. {
                    for v in &mut x {
                        *v = (*v / d) * self.r;
                    }
                }
            }
            let d = distance(&x, &self.c);
            let residual = (d - self.s).abs();
            if residual < nearest.0 {
                nearest = (residual, x);
            }
            if d == self.s {
                break;
            }
            if d < self.s { l = t } else { h = t }
        }
        let z = self.height(norm(&nearest.1));
        self.consider(&nearest.1, z);
        if self.best.is_finite() || close {
            Ok(false)
        } else {
            Err(ProfileGeometryError::Numerical)
        }
    }
    // On a narrow cylinder the analytic maximum can miss by one coordinate
    // ULP. Solve for the smallest displacement, whose rounding has the least
    // first-order effect on the radius for a given absolute coordinate error.
    fn try_nearby_points(&mut self, root: &[f64], bound: f64) -> Result<()> {
        if root.iter().any(|&v| !nonnegative(v)) {
            return Ok(());
        }
        // Above this lower bound all coordinates are multiples of one ULP.
        // In these units the squared distance must round to an integer,
        // allowing for the original tolerance and the successive hypots.
        let tol = self.cylinder_roundoff();
        let least = self.c.iter().copied().fold(f64::INFINITY, f64::min);
        let floor = (least - (self.s + tol)).next_down();
        if floor > 0. && self.s > 0. {
            let units = (self.s / (floor.next_up() - floor)).powi(2);
            let error = tol / self.s + (root.len() as f64 + 2.) * f64::EPSILON;
            if (units - units.round()).abs() > 4. * error * units {
                return Ok(());
            }
        }
        let offset = |i: usize| root[i] - self.c[i];
        let axis = (1..root.len()).fold(0, |j, i| {
            if offset(i).abs() < offset(j).abs() {
                i
            } else {
                j
            }
        });
        let sign = offset(axis);
        let mut x = self.c.clone();
        // Try all single-ULP corrections first, then double the width up to
        // 32768 ULPs. Charge each new point against the caller's budget.
        for width in (0..=15).map(|p| 1_usize << p) {
            let radix = 2 * width + 1;
            let count = (1..root.len()).fold(1_usize, |n, _| n.saturating_mul(radix));
            for trial in 0..count {
                let mut k = trial;
                let mut new_point = width == 1;
                for (i, &v) in root.iter().enumerate() {
                    if i == axis {
                        continue;
                    }
                    // Digits 0,1,2,... encode offsets 0,-1,+1,... .
                    let d = k % radix;
                    k /= radix;
                    new_point |= d > width;
                    let shift = d.div_ceil(2) as i64;
                    let shift = if d.is_multiple_of(2) { shift } else { -shift };
                    x[i] = f64::from_bits(v.abs().to_bits().saturating_add_signed(shift));
                }
                if !new_point {
                    continue;
                }
                self.charge()?;
                x[axis] = self.c[axis];
                let side = distance(&x, &self.c);
                if side <= self.s + tol {
                    x[axis] += residual_radius(self.s, side).copysign(sign);
                    self.consider(&x, self.height(norm(&x)));
                    if self.best + self.tol >= bound {
                        return Ok(());
                    }
                }
            }
        }
        Ok(())
    }

    fn record(&mut self, f: &[usize], xs: impl Iterator<Item = f64>, z: f64) {
        let mut x = vec![0.; self.c.len()];
        for (&j, u) in f.iter().zip(xs) {
            x[j] = u;
        }
        self.consider(&x, z)
    }

    // True means the unrestricted optimum on this face is already bounded by
    // the incumbent, so none of its subfaces need be searched.
    fn face(&mut self, f: &[usize], off: f64) -> Result<bool> {
        self.charge()?;
        if off > self.s + self.eps {
            return Ok(true);
        }
        let sf = residual_radius(self.s, off);
        let c: Vec<_> = f.iter().map(|&i| self.c[i]).collect();
        let h: Vec<_> = f.iter().map(|&i| self.h[i]).collect();
        let alpha = norm(&c);
        if f.is_empty() {
            self.record(f, std::iter::empty(), if self.free { self.r } else { 0. });
            return Ok(true);
        }
        if f.len() == 1 {
            if self.free {
                for v in [c[0] - sf, c[0] + sf] {
                    if v >= 0. && v <= self.r + self.eps {
                        let x = v.min(self.r);
                        self.record(f, std::iter::once(x), self.height(x));
                    }
                }
            } else {
                // There is only one possible nonnegative point on the
                // sphere. Test its distance directly, without c - sf.
                self.record(f, std::iter::once(self.r), 0.);
            }
            return Ok(true);
        }
        if alpha == 0. {
            if sf > self.r + self.eps || (!self.free && (sf - self.r).abs() > self.eps) {
                return Ok(true);
            }
            let ax = axis(&c, &h, 1.);
            self.record(f, ax.iter().map(|v| v * sf), self.height(sf));
            return Ok(true);
        }
        if sf == 0. {
            self.record(f, c.iter().copied(), self.height(alpha));
            return Ok(true);
        }
        let t0 = alpha - sf;
        let outer = alpha + sf;
        if t0.abs() > self.r + self.eps || (!self.free && outer < self.r - self.eps) {
            return Ok(true);
        }
        let close = 32. * sf <= alpha;
        let delta = if self.r >= outer {
            2. * sf
        } else if close {
            // Project the offset from the center directly. Subtracting
            // the rounded endpoint alpha - sf loses part of a small sf.
            (sf + ((self.r - alpha) * (self.r + alpha) - sf * sf) / (2. * alpha)).clamp(0., 2. * sf)
        } else {
            ((self.r - t0.abs()).max(0.) * (self.r + t0.abs()) / (2. * alpha)).min(2. * sf)
        };
        let end_z = if self.free {
            residual_radius(self.r, outer)
        } else {
            0.
        };
        let n: Vec<_> = c.iter().map(|v| v / alpha).collect();
        let par = dot(&n, &h);
        // On a narrow cylinder, normalizing the center first can rotate
        // the tiny perpendicular component by several coordinate ULPs.
        let (direction, multiplier) = if close && (par / alpha).is_finite() {
            (&c, par / alpha)
        } else {
            (&n, par)
        };
        let mut e: Vec<_> = direction
            .iter()
            .zip(&h)
            .map(|(&q, &v)| (-multiplier).mul_add(q, v))
            .collect();
        let p = dot(&n, &e);
        for (v, q) in e.iter_mut().zip(&n) {
            *v -= p * q;
        }
        let amp = norm(&e);
        let tiny = amp <= 32. * f64::EPSILON * norm(&h);
        let mut aligned = !tiny;
        if aligned {
            for x in &mut e {
                *x /= amp;
            }
        } else if close && c.iter().all(|q| *q >= 0.) {
            // A collinear target has no preferred perpendicular direction.
            // Rotate any two axes, putting the negative component on one
            // that stays nonnegative over the entire cylinder.
            let i = (1..c.len()).fold(0, |i, j| if c[j] > c[i] { j } else { i });
            if c[i] >= sf {
                let j = usize::from(i == 0);
                let length = n[i].hypot(n[j]);
                e.fill(0.);
                e[i] = -n[j] / length;
                e[j] = n[i] / length;
                aligned = true;
            }
        }
        let arc = Arc {
            t0,
            delta,
            sf,
            alpha,
            end_z,
            linear: self.w * par + (self.wz - self.w) * self.geom_to_prior * alpha,
            amplitude: self.w * amp,
            vertical: self.wz * self.v,
        };
        let eval = |this: &mut Self, u: f64, sign: f64| -> Result<()> {
            let (t, y, z) = arc.point(u);
            if !aligned {
                let rad = t.hypot(y);
                if rad == 0. {
                    this.record(f, c.iter().map(|_| 0.), z);
                    return Ok(());
                }
                let (low, high) = orthant_extrema(&n);
                let desired = t / rad;
                if desired < low - this.eps || desired > high + this.eps {
                    return Ok(());
                }
                let a = axis(&n, &h, -1.);
                let b = axis(&n, &h, 1.);
                let d = direction_with_dot(&n, &a, &b, desired);
                this.record(f, d.iter().map(|q| rad * q), z);
            } else if close {
                let w = delta.mul_add(u, -sf);
                this.record(
                    f,
                    (0..n.len()).map(|i| c[i] + (n[i] * w + sign * e[i] * y)),
                    z,
                );
            } else {
                this.record(f, n.iter().zip(&e).map(|(v, k)| v * t + sign * k * y), z);
            }
            Ok(())
        };
        // The aligned arc bounds every orientation, even if its maximizer
        // has negative entries. Bisection brackets the maximum of a concave
        // linear-plus-semicircle-plus-square-root score.
        let (mut lo, mut hi) = if self.free { (0., 1.) } else { (1., 1.) };
        eval(self, lo, 1.)?;
        eval(self, hi, 1.)?;
        let mut bounded = false;
        for _ in 0..60 {
            self.charge()?;
            let mid = (lo + hi) * 0.5;
            eval(self, mid, 1.)?;
            let bound = arc.upper(lo, hi, 1.);
            if bound <= self.best + self.tol {
                bounded = true;
                break;
            }
            if mid == lo || mid == hi {
                break;
            }
            if arc.slope(mid) >= 0. {
                lo = mid
            } else {
                hi = mid
            }
        }
        if bounded {
            return Ok(true);
        }
        if close && f.len() == self.c.len() {
            let u = (lo + hi) * 0.5;
            let (_, y, _) = arc.point(u);
            let d = delta.mul_add(u, -sf);
            let root: Vec<_> = (0..n.len()).map(|i| c[i] + (n[i] * d + e[i] * y)).collect();
            let bound = arc.upper(lo, hi, 1.);
            self.try_nearby_points(&root, bound)?;
            if self.best + self.tol >= bound {
                return Ok(true);
            }
        }
        if !self.best.is_finite() {
            return Err(ProfileGeometryError::Numerical);
        }
        // If a nonnegative maximizer has all these coordinates positive, its
        // perpendicular direction must align with the prior; the only negative
        // branch that can be a maximum in its own right is a 2-coordinate face
        // (where the perpendicular sphere consists of two isolated points).
        for sign in [1., -1.] {
            if sign < 0. && (f.len() > 2 || tiny) {
                break;
            }
            let mut intervals = vec![if self.free { (0.0, 1.0) } else { (1.0, 1.0) }];
            while let Some((a, b)) = intervals.pop() {
                self.charge()?;
                if arc.upper(a, b, sign) <= self.best + self.tol {
                    continue;
                }
                let (ta, ya, _) = arc.point(a);
                let (tb, yb, _) = arc.point(b);
                let ya_min = ya.min(yb);
                let ya_max = if delta > 0. && (a..=b).contains(&(sf / delta)) {
                    sf
                } else {
                    ya.max(yb)
                };
                if !tiny
                    && n.iter().zip(&e).any(|(&n, &e)| {
                        (n * ta).max(n * tb) + (sign * e * ya_min).max(sign * e * ya_max)
                            < -self.eps
                    })
                {
                    continue;
                }
                if tiny {
                    // In a collinear score, only t/r and the existence of a
                    // positive direction matter. Bound c·x by its orthant extrema.
                    let (l, h) = orthant_extrema(&n);
                    let ra = ta.hypot(ya);
                    let rb = tb.hypot(yb);
                    if tb < (l * ra).min(l * rb) - self.eps || ta > (h * ra).max(h * rb) + self.eps
                    {
                        continue;
                    }
                }
                let m = 0.5 * (a + b);
                for q in [a, m, b] {
                    eval(self, q, sign)?;
                }
                if arc.upper(a, b, sign) <= self.best + self.tol {
                    continue;
                }
                if b - a <= 8. * f64::EPSILON {
                    // A boundary extremum may be represented exactly on a
                    // smaller support. Keep the upper bound until all faces
                    // have been examined; never mistake exhaustion for a fit.
                    self.unresolved = self.unresolved.max(arc.upper(a, b, sign));
                    continue;
                }
                intervals.push((m, b));
                intervals.push((a, m));
            }
        }
        Ok(false)
    }
}

fn direction_with_dot(n: &[f64], a: &[f64], b: &[f64], target: f64) -> Vec<f64> {
    if target <= dot(n, a) {
        return a.to_vec();
    }
    if target >= dot(n, b) {
        return b.to_vec();
    }
    let (mut l, mut r) = (0., 1.);
    let mut x = vec![0.; n.len()];
    for _ in 0..60 {
        let t = 0.5 * (l + r);
        for ((v, &a), &b) in x.iter_mut().zip(a).zip(b) {
            *v = (1. - t) * a + t * b;
        }
        let d = norm(&x);
        for v in &mut x {
            *v /= d;
        }
        if dot(n, &x) < target {
            l = t;
        } else {
            r = t;
        }
    }
    x
}

struct Arc {
    t0: f64,
    delta: f64,
    sf: f64,
    alpha: f64,
    end_z: f64,
    linear: f64,
    amplitude: f64,
    vertical: f64,
}
impl Arc {
    fn point(&self, u: f64) -> (f64, f64, f64) {
        let s = self.delta * u;
        let y = s.sqrt()
            * ((2. * self.sf - self.delta) + self.delta * (1. - u))
                .max(0.)
                .sqrt();
        let z = self
            .end_z
            .hypot((2. * self.alpha).sqrt() * self.delta.sqrt() * (1. - u).sqrt());
        (self.delta.mul_add(u, self.t0), y, z)
    }
    fn slope(&self, u: f64) -> f64 {
        let (_, y, z) = self.point(u);
        let d1 = if y > 0. {
            self.amplitude * (self.sf - self.delta * u) / y
        } else {
            0.
        };
        let d2 = if z > 0. {
            self.vertical * self.alpha / z
        } else {
            0.
        };
        self.linear + d1 - d2
    }
    fn upper(&self, a: f64, b: f64, sign: f64) -> f64 {
        let m = (a + b) * 0.5;
        let (t, y, z) = self.point(m);
        if a == b {
            return self.linear * t + sign * self.amplitude * y + self.vertical * z;
        }
        let (ta, ya, za) = self.point(a);
        let (tb, yb, _) = self.point(b);
        let ym = if self.delta > 0. && (a..=b).contains(&(self.sf / self.delta)) {
            self.sf
        } else {
            ya.max(yb)
        };
        let bound = (self.linear * ta).max(self.linear * tb)
            + self.vertical * za
            + self.amplitude * if sign > 0. { ym } else { -ya.min(yb) };
        if y == 0. || z == 0. {
            return bound;
        }
        // Tangents bound both concave radicals from above; a chord bounds
        // the negative semicircle from above. Maximize the resulting affine bound.
        let linear_slope = self.delta * (self.linear - self.vertical * self.alpha / z);
        let endpoint = |q, eqy| {
            let yy = if sign > 0. {
                y + (q - m) * self.delta * (self.sf - self.delta * m) / y
            } else {
                -eqy
            };
            self.linear * t + self.vertical * z + (q - m) * linear_slope + self.amplitude * yy
        };
        bound.min(endpoint(a, ya).max(endpoint(b, yb)))
    }
}

/// Global least deformation, with tolerance relative to max input amplitude
/// squared times max(1,final_weight). Radius feasibility is checked separately
/// at floating-point precision. Each face, interval or neighboring coordinate
/// trial consumes work. An unresolved represented point is a numerical error.
pub fn closest_profile(
    p: ProfileGeometry<'_>,
    relative_tolerance: f64,
    max_work: usize,
) -> Result<ProfileSolution> {
    use ProfileGeometryError as E;
    if p.center.len() != p.prior.len()
        || p.center.iter().any(|v| !v.is_finite())
        || p.prior.iter().any(|&v| !nonnegative(v))
        || ![p.sphere_radius, p.cylinder_radius, p.final_prior]
            .into_iter()
            .all(nonnegative)
        || !(p.final_weight > 0.
            && p.final_weight.is_finite()
            && relative_tolerance > 0.
            && relative_tolerance.is_finite())
        || max_work == 0
    {
        return Err(E::InvalidInput);
    }
    let n = p.center.len();
    let scale = p.center.iter().chain(p.prior).fold(
        p.sphere_radius.max(p.cylinder_radius).max(p.final_prior),
        |s, x| s.max(x.abs()),
    );
    let sc = if scale == 0. { 1. } else { scale };
    let dw = p.final_weight.max(1.);
    let geom_scale = p
        .center
        .iter()
        .fold(p.sphere_radius.max(p.cylinder_radius), |s, x| {
            s.max(x.abs())
        });
    // Keep constraint geometry independent of the objective scale: a large
    // prior must not make a tiny radius (or its squared norm) disappear.
    let g = if geom_scale > 0. { geom_scale } else { sc };
    // Scale a narrow cylinder and its prior in exact binary units. Keep
    // the requested objective tolerance in the original amplitude units.
    let unit = |v: f64| f64::from_bits(v.to_bits() & f64::INFINITY.to_bits());
    let (g, target) = if unit(g) > 0. && 32. * p.cylinder_radius <= unit(g) {
        (unit(g), unit(sc))
    } else {
        (g, sc)
    };
    let geom_to_prior = g / target;
    let eps = 32. * f64::EPSILON * (n.max(1) as f64).sqrt();
    let mut s = Search {
        c: p.center.iter().map(|x| x / g).collect(),
        h: p.prior.iter().map(|x| x / target).collect(),
        r: p.sphere_radius / g,
        s: p.cylinder_radius / g,
        v: p.final_prior / target,
        w: 1. / dw,
        wz: p.final_weight / dw,
        geom_to_prior,
        free: p.final_allowed,
        eps,
        tol: (0.5 * relative_tolerance) / geom_to_prior * (sc / target).powi(2),
        left: max_work,
        best: f64::NEG_INFINITY,
        unresolved: f64::NEG_INFINITY,
        x: Vec::new(),
        z: 0.,
    };
    if n == 0 {
        if p.cylinder_radius != 0. || (!p.final_allowed && p.sphere_radius != 0.) {
            return Err(E::Infeasible);
        }
        s.consider(&[], s.r);
    } else {
        if p.prior.iter().all(|v| *v <= p.sphere_radius)
            && (!s.free || p.final_prior <= p.sphere_radius)
        {
            s.consider(
                &p.prior.iter().map(|v| v / g).collect::<Vec<_>>(),
                if s.free { p.final_prior / g } else { 0. },
            );
            if s.best.is_finite() {
                return s.finish(p, g, sc, dw, 0.);
            }
        }
        if n == 1 {
            s.face(&[0], 0.)?;
            if !s.best.is_finite() {
                return Err(E::Infeasible);
            }
            return s.finish(p, g, sc, dw, 0.);
        }
        if s.seed(p, g)? {
            return s.finish(p, g, sc, dw, 0.);
        }
        let score_scale =
            s.r * (s.w * norm(&s.h) + s.wz * s.v + (s.wz - s.w).abs() * geom_to_prior * norm(&s.c));
        // Reserve headroom for the dot products in the improvement bounds.
        let roundoff = (n as f64 + 4.) * 4. * f64::EPSILON * score_scale;
        if s.tol <= roundoff {
            return Err(E::Numerical);
        }
        s.tol -= roundoff;
        // Traverse supports in lexicographic order without an n-bit mask or
        // an exponential stack. The usual interior optimum prunes at the root.
        let mut excluded = Vec::<usize>::new();
        loop {
            let active: Vec<_> = (0..n)
                .filter(|i| excluded.binary_search(i).is_err())
                .collect();
            let off = excluded.iter().fold(0., |v, &i| f64::hypot(v, s.c[i]));
            let pruned = s.face(&active, off)?;
            let child = excluded.last().map_or(0, |i| i + 1);
            if !pruned && child < n {
                excluded.push(child);
                continue;
            }
            loop {
                match excluded.pop() {
                    Some(i) if i + 1 < n => {
                        excluded.push(i + 1);
                        break;
                    }
                    Some(_) => (),
                    None => return s.finish(p, g, sc, dw, relative_tolerance),
                }
            }
        }
    }
    s.finish(p, g, sc, dw, relative_tolerance)
}
impl Search {
    fn finish(
        self,
        p: ProfileGeometry<'_>,
        g: f64,
        sc: f64,
        dw: f64,
        tol: f64,
    ) -> Result<ProfileSolution> {
        let early: Vec<_> = if p.cylinder_radius == 0. {
            p.center.to_vec()
        } else {
            self.x.iter().map(|&v| v * g).collect()
        };
        let final_loading = self.z * g;
        // Check the coordinates we return. Dividing by the geometry
        // scale a second time can erase a positive input radius.
        if early.iter().any(|&v| !nonnegative(v))
            || (norm(&early).hypot(final_loading) - p.sphere_radius).abs()
                > self.eps * p.sphere_radius
            || (distance(&early, p.center) - p.cylinder_radius).abs()
                > self.eps * (32. * p.cylinder_radius).min(g)
        {
            return Err(ProfileGeometryError::Numerical);
        }
        let squared_deformation = distance(&early, p.prior)
            .hypot(p.final_weight.sqrt() * (final_loading - p.final_prior))
            .powi(2);
        let mut optimality_gap = ((sc * tol.sqrt()) * dw.sqrt()).powi(2);
        if tol > 0. && optimality_gap == 0. {
            optimality_gap = f64::from_bits(1);
        }
        if !self.best.is_finite()
            || self.unresolved > self.best + self.tol
            || !squared_deformation.is_finite()
            || !optimality_gap.is_finite()
        {
            return Err(ProfileGeometryError::Numerical);
        }
        Ok(ProfileSolution {
            early,
            final_loading,
            squared_deformation,
            optimality_gap,
        })
    }
}
