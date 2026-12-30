//! Lagrange end conditions and Hyman filtering for one-factor Gaussian state grids.
use crate::dated_markov_functional::MfPayoffExtrapolation;
use ql_ad::Real;
use ql_math::{gaussian_shifted_cubic_integral, solve_tridiagonal};

#[derive(Clone, Debug)]
pub(crate) struct GaussianSpline<T: Real> {
    x: Vec<f64>,
    step: Option<f64>,
    y: Vec<T>,
    a: Vec<T>,
    b: Vec<T>,
    c: Vec<T>,
}

// Newton's cubic through the four end knots, in terms of consecutive
// secants. Reversing both lists gives the derivative at the right end.
fn boundary<T: Real>([u, v, w]: [T; 3], [h, k, l]: [f64; 3]) -> T {
    let a = (v - u) * (h / (h + k));
    let b = (w - v) * (h / (k + l));
    u - a + (b - a) * ((h + k) / (h + k + l))
}

fn same_sign(a: f64, b: f64) -> bool {
    (a > 0. && b > 0.) || (a < 0. && b < 0.)
}

fn filter<T: Real>(slope: &mut [T], sec: &[T], dx: &[f64]) {
    let n = slope.len();
    let limit = |v: T, trend: T, bound: T| {
        if same_sign(v.val(), trend.val()) {
            v.abs().min_val(bound) * v.val().signum()
        } else {
            T::zero()
        }
    };
    slope[0] = limit(slope[0], sec[0], sec[0].abs() * 3.);
    slope[n - 1] = limit(slope[n - 1], sec[n - 2], sec[n - 2].abs() * 3.);
    for i in 1..n - 1 {
        let (left, right) = (sec[i - 1], sec[i]);
        let pm = (left * dx[i] + right * dx[i - 1]) / (dx[i - 1] + dx[i]);
        let mut bound = left.abs().min_val(right.abs()).min_val(pm.abs()) * 3.;
        let change = right.val() - left.val();
        if i > 1 && same_sign(left.val() - sec[i - 2].val(), change) && same_sign(pm.val(), change)
        {
            let pd = (left * (2. * dx[i - 1] + dx[i - 2]) - sec[i - 2] * dx[i - 1])
                / (dx[i - 2] + dx[i - 1]);
            if same_sign(pm.val(), pd.val()) {
                bound = bound.max_val(pm.abs().min_val(pd.abs()) * 1.5);
            }
        }
        if i < n - 2
            && same_sign(change, sec[i + 1].val() - right.val())
            && same_sign(-pm.val(), change)
        {
            let pu = (right * (2. * dx[i] + dx[i + 1]) - sec[i + 1] * dx[i]) / (dx[i] + dx[i + 1]);
            if same_sign(pm.val(), pu.val()) {
                bound = bound.max_val(pm.abs().min_val(pu.abs()) * 1.5);
            }
        }
        slope[i] = limit(slope[i], pm, bound);
    }
}

impl<T: Real> GaussianSpline<T> {
    pub(crate) fn new(x: &[f64], y: &[T], monotonic: bool) -> Self {
        Self::build(x.to_vec(), None, y, monotonic)
    }

    pub(crate) fn fit(x0: f64, h: f64, y: &[T]) -> Self {
        let x = (0..y.len()).map(|i| x0 + i as f64 * h).collect();
        Self::build(x, Some(h), y, true)
    }

    fn build(x: Vec<f64>, step: Option<f64>, y: &[T], monotonic: bool) -> Self {
        let n = x.len();
        assert!(n >= 2 && n == y.len());
        let dx: Vec<_> = x.windows(2).map(|p| step.unwrap_or(p[1] - p[0])).collect();
        let sec: Vec<_> = y
            .windows(2)
            .zip(&dx)
            .map(|(p, &h)| (p[1] - p[0]) / h)
            .collect();
        let mut slope = vec![T::zero(); n];
        if n == 2 {
            slope.fill(sec[0]);
        } else {
            // Normalise the uniform system by h, as in the state-grid rollback.
            let widths = |i| if step.is_some() { 1. } else { dx[i] };
            let mut lo = vec![T::zero(); n - 1];
            let mut di = vec![T::one(); n];
            let mut up = vec![T::zero(); n - 1];
            let mut rhs = vec![T::zero(); n];
            if n == 3 {
                // Three knots use natural end conditions.
                di[0] = T::from_f64(2.);
                up[0] = T::one();
                rhs[0] = sec[0] * 3.;
                lo[n - 2] = T::one();
                di[n - 1] = T::from_f64(2.);
                rhs[n - 1] = sec[n - 2] * 3.;
            } else {
                rhs[0] = boundary([sec[0], sec[1], sec[2]], [dx[0], dx[1], dx[2]]);
                rhs[n - 1] = boundary(
                    [sec[n - 2], sec[n - 3], sec[n - 4]],
                    [dx[n - 2], dx[n - 3], dx[n - 4]],
                );
            }
            for i in 1..n - 1 {
                let (l, r) = (widths(i - 1), widths(i));
                lo[i - 1] = T::from_f64(r);
                di[i] = T::from_f64(2. * (l + r));
                up[i] = T::from_f64(l);
                rhs[i] = (sec[i - 1] * r + sec[i] * l) * 3.;
            }
            solve_tridiagonal(&lo, &di, &up, &rhs, &mut slope, &mut vec![T::zero(); n]);
            if monotonic {
                filter(&mut slope, &sec, &dx);
            }
        }
        let mut b = Vec::with_capacity(n - 1);
        let mut c = Vec::with_capacity(n - 1);
        for i in 0..n - 1 {
            let h = dx[i];
            b.push((sec[i] * 3. - slope[i + 1] - slope[i] * 2.) / h);
            c.push((slope[i + 1] + slope[i] - sec[i] * 2.) / (h * h));
        }
        slope.pop();
        Self {
            x,
            step,
            y: y.to_vec(),
            a: slope,
            b,
            c,
        }
    }

    #[inline]
    fn locate(&self, z: f64) -> usize {
        let i = match self.step {
            Some(h) => ((z - self.x[0]) / h).floor() as usize,
            None => self.x.partition_point(|&v| v <= z).saturating_sub(1),
        };
        i.min(self.x.len() - 2)
    }

    #[inline]
    pub(crate) fn eval(&self, z: T) -> T {
        let j = self.locate(z.val());
        let dz = z - self.x[j];
        self.y[j] + dz * (self.a[j] + dz * (self.b[j] + dz * self.c[j]))
    }

    fn endpoint(&self, z: f64) -> Option<T> {
        let last = self.x.len() - 1;
        if z <= self.x[0] {
            Some(self.y[0])
        } else if z >= self.x[last] {
            Some(self.y[last])
        } else {
            None
        }
    }

    pub(crate) fn eval_flat(&self, z: T) -> T {
        self.endpoint(z.val()).unwrap_or_else(|| self.eval(z))
    }

    pub(crate) fn eval_flat_jet(&self, z: T) -> (T, T, f64) {
        if let Some(value) = self.endpoint(z.val()) {
            return (value, T::zero(), 0.);
        }
        let j = self.locate(z.val());
        let dz = z - self.x[j];
        let value = self.y[j] + dz * (self.a[j] + dz * (self.b[j] + dz * self.c[j]));
        let d1 = self.a[j] + dz * (self.b[j] * 2. + dz * (self.c[j] * 3.));
        let d2 = self.b[j].val() * 2. + dz.val() * (self.c[j].val() * 6.);
        (value, d1, d2)
    }

    fn piece(&self, j: usize, h: f64, lo: f64, hi: f64) -> T {
        gaussian_shifted_cubic_integral(self.c[j], self.b[j], self.a[j], self.y[j], h, lo, hi)
    }

    fn flat(value: T, lo: f64, hi: f64) -> T {
        gaussian_shifted_cubic_integral(T::zero(), T::zero(), T::zero(), value, 0., lo, hi)
    }

    pub(crate) fn interval_or_right_tail(&self, j: usize, mode: MfPayoffExtrapolation) -> T {
        let x = &self.x;
        if j + 1 < x.len() {
            return self.piece(j, x[j], x[j], x[j + 1]);
        }
        match mode {
            MfPayoffExtrapolation::None => T::zero(),
            MfPayoffExtrapolation::Flat => Self::flat(self.y[j], x[j], 100.),
            MfPayoffExtrapolation::Cubic => self.piece(j - 1, x[j - 1], x[j], 100.),
        }
    }

    pub(crate) fn integrate_gaussian(&self, mode: MfPayoffExtrapolation, call: Option<bool>) -> T {
        self.integrate(&self.x, mode, call, self.y.len() - 1)
    }

    pub(crate) fn integrate_swaption(
        &self,
        x: &[f64],
        extrapolate: bool,
        flat: bool,
        call: bool,
    ) -> T {
        let mode = if !extrapolate {
            MfPayoffExtrapolation::None
        } else if flat {
            MfPayoffExtrapolation::Flat
        } else {
            MfPayoffExtrapolation::Cubic
        };
        // QuantLib's Gaussian1d swaption uses the penultimate right flat value.
        self.integrate(x, mode, Some(call), self.y.len() - 2)
    }

    fn integrate(
        &self,
        x: &[f64],
        mode: MfPayoffExtrapolation,
        call: Option<bool>,
        right_flat: usize,
    ) -> T {
        let mut sum = T::zero();
        for (i, p) in x.windows(2).enumerate() {
            sum += self.piece(i, p[0], p[0], p[1]);
        }
        let n = x.len();
        match mode {
            MfPayoffExtrapolation::None => {}
            MfPayoffExtrapolation::Flat => {
                sum += Self::flat(self.y[right_flat], x[n - 1], 100.);
                sum += Self::flat(self.y[0], -100., x[0]);
            }
            MfPayoffExtrapolation::Cubic => {
                if call != Some(false) {
                    sum += self.piece(n - 2, x[n - 2], x[n - 1], 100.);
                }
                if call != Some(true) {
                    sum += self.piece(0, x[0], -100., x[0]);
                }
            }
        }
        sum
    }
}
