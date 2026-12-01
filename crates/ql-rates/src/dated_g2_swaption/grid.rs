//! Successor grid shear diagonalizes the *conditional innovation* covariance.
//! Integrating its bilinear interpolant then needs just two normal integrations.
use super::{DatedG2SwaptionError as Err, G2PlusPlus, G2SwaptionGrid, unit_cov};
use ql_ad::Real;
#[derive(Clone, Copy)]
pub(super) struct Axis {
    pub n: usize,
    lo: f64,
    step: f64,
}
impl Axis {
    fn new(n: usize, width: f64) -> Result<Self, Err> {
        if width == 0. {
            return Ok(Self {
                n: 1,
                lo: 0.,
                step: 0.,
            });
        }
        let step = 2. * width / (n - 1) as f64;
        if !step.is_finite() || step <= 0. {
            return Err(Err::InvalidGrid);
        }
        Ok(Self {
            n,
            lo: -width,
            step,
        })
    }
    pub fn at(self, i: usize) -> f64 {
        self.step.mul_add(i as f64, self.lo)
    }
    // Gaussian expectations of the 1-D linear hat functions, with flat end tails.
    fn weights(self, mu: f64, sd: f64, mut visit: impl FnMut(usize, f64)) {
        if self.n == 1 {
            visit(0, 1.);
            return;
        }
        if sd == 0. {
            let z = ((mu - self.lo) / self.step).clamp(0., (self.n - 1) as f64);
            let i = (z as usize).min(self.n - 2);
            let w = z - i as f64;
            visit(i, 1. - w);
            visit(i + 1, w);
            return;
        }
        let mut a = (self.lo - mu) / sd;
        let tails = |z: f64| {
            let small = (-z.abs()).norm_cdf();
            if z >= 0. {
                (1. - small, small)
            } else {
                (small, 1. - small)
            }
        };
        let (mut cdf, mut sf) = tails(a);
        let mut pdf = a.norm_pdf();
        let mut carry = cdf;
        for i in 0..self.n - 1 {
            let b = (self.at(i + 1) - mu) / sd;
            let (cb, sb) = tails(b);
            let pb = b.norm_pdf();
            let mass = (if a >= 0. { sf - sb } else { cb - cdf }).max(0.);
            let right = (((mu - self.at(i)) * mass + sd * (pdf - pb)) / self.step).clamp(0., mass);
            visit(i, carry + (mass - right));
            carry = right;
            a = b;
            cdf = cb;
            sf = sb;
            pdf = pb;
        }
        visit(self.n - 1, carry + sf);
    }
}
#[derive(Clone, Copy)]
pub(super) struct Plane {
    pub x: Axis,
    pub v: Axis,
    pub shear: f64,
    time: f64,
    innovation: [f64; 2],
}
impl Plane {
    pub fn origin() -> Self {
        let a = Axis {
            n: 1,
            lo: 0.,
            step: 0.,
        };
        Self {
            x: a,
            v: a,
            shear: 0.,
            time: 0.,
            innovation: [0.; 2],
        }
    }
    pub fn at(t: f64, prior: Self, m: &G2PlusPlus<f64>, g: G2SwaptionGrid) -> Result<Self, Err> {
        if t == prior.time {
            return Ok(Self {
                innovation: [0.; 2],
                ..prior
            });
        }
        let d = unit_cov(m, t - prior.time);
        let c = unit_cov(m, t);
        let shear = d[1] / d[0];
        // Conditional residual variance and the current-time marginal variance
        // in that same shear are not interchangeable when the reversions differ.
        let residual = |cov: [f64; 3], k: f64| {
            let v = (-k).mul_add(cov[1], cov[2]);
            if !v.is_finite() || v < -64. * f64::EPSILON * cov[2] {
                Err(Err::InvalidValue)
            } else {
                Ok(v.max(0.))
            }
        };
        let conditional = residual(d, shear)?;
        let kt = c[1] / c[0];
        let marginal = (kt - shear).powi(2).mul_add(c[0], residual(c, kt)?);
        if !shear.is_finite() || !marginal.is_finite() {
            return Err(Err::InvalidValue);
        }
        Ok(Self {
            x: Axis::new(g.x_points, g.std_devs * c[0].sqrt())?,
            v: Axis::new(g.y_points, g.std_devs * marginal.sqrt())?,
            shear,
            time: t,
            innovation: [d[0].sqrt(), conditional.sqrt()],
        })
    }
    pub fn zeros(self) -> Result<Vec<f64>, Err> {
        let n = self.x.n.checked_mul(self.v.n).ok_or(Err::InvalidGrid)?;
        let mut v = Vec::new();
        v.try_reserve_exact(n).map_err(|_| Err::InvalidGrid)?;
        v.resize(n, 0.);
        Ok(v)
    }
    pub fn continuation(
        self,
        end: Self,
        values: &[f64],
        m: &G2PlusPlus<f64>,
    ) -> Result<Vec<f64>, Err> {
        if self.time == end.time {
            return Ok(values.to_vec());
        }
        let dt = end.time - self.time;
        let ax = (-m.a * dt).exp();
        let by = (-m.b * dt).exp();
        let mut out = self.zeros()?;
        let mut slice = vec![0.; end.v.n];
        for (i, row) in out.chunks_exact_mut(self.v.n).enumerate() {
            let x = self.x.at(i);
            let mx = ax * x;
            slice.fill(0.);
            end.x.weights(mx, end.innovation[0], |ix, w| {
                if w != 0. {
                    for (s, &v) in slice
                        .iter_mut()
                        .zip(&values[ix * end.v.n..(ix + 1) * end.v.n])
                    {
                        *s = w.mul_add(v, *s);
                    }
                }
            });
            for (j, value) in row.iter_mut().enumerate() {
                let my = (by.mul_add(self.shear, -end.shear * ax)).mul_add(x, by * self.v.at(j));
                end.v.weights(my, end.innovation[1], |iv, w| {
                    *value = w.mul_add(slice[iv], *value)
                });
                if !value.is_finite() {
                    return Err(Err::InvalidValue);
                }
            }
        }
        Ok(out)
    }
}
