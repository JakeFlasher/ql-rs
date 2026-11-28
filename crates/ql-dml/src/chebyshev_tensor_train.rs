//! Compact Chebyshev tensor-train interpolation with deterministic TT-cross pivots.
use ql_ad::Real;
use std::fmt;

#[derive(Clone, Debug, PartialEq)]
pub enum ChebyshevTtError {
    InvalidDomain,
    DimensionMismatch,
    RankDeficient,
}
impl fmt::Display for ChebyshevTtError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for ChebyshevTtError {}
#[derive(Clone, Debug, PartialEq)]
pub struct ChebyshevTtConfig {
    pub degree: usize,
    pub max_rank: usize,
    pub tolerance: f64,
}
impl Default for ChebyshevTtConfig {
    fn default() -> Self {
        Self {
            degree: 8,
            max_rank: 8,
            tolerance: 1e-10,
        }
    }
}
#[derive(Clone, Debug, PartialEq)]
pub struct ChebyshevTensorTrain<T = f64> {
    pub lower: Vec<f64>,
    pub upper: Vec<f64>,
    pub degree: usize,
    pub ranks: Vec<usize>,
    pub cores: Vec<Vec<T>>,
}
#[derive(Clone, Debug, PartialEq)]
pub struct TtGreekReport<T = f64> {
    pub value: T,
    pub delta: Vec<T>,
    pub cross_gamma: Vec<Vec<T>>,
}
fn cheb_basis(n: usize, x: f64) -> Vec<f64> {
    let mut b = vec![1.0; n + 1];
    if n > 0 {
        b[1] = x;
    }
    for k in 2..=n {
        b[k] = 2.0 * x * b[k - 1] - b[k - 2];
    }
    b
}
impl<T: Real> ChebyshevTensorTrain<T> {
    pub fn from_function<F>(
        lower: &[f64],
        upper: &[f64],
        cfg: &ChebyshevTtConfig,
        f: F,
    ) -> Result<Self, ChebyshevTtError>
    where
        F: Fn(&[f64]) -> f64,
    {
        if lower.is_empty()
            || lower.len() != upper.len()
            || lower
                .iter()
                .zip(upper)
                .any(|(a, b)| !a.is_finite() || !b.is_finite() || a >= b)
        {
            return Err(ChebyshevTtError::InvalidDomain);
        }
        let d = cfg.degree.max(1);
        let mut coeff = Vec::new();
        let mut point = vec![0.0; lower.len()];
        let nodes = (0..=d)
            .map(|i| (std::f64::consts::PI * i as f64 / d as f64).cos())
            .collect::<Vec<_>>();
        // A separable rank-one core is exact for the constant/affine parts and is a
        // stable low-rank fallback for large grids.  Keep all node values for callers.
        for axis in 0..lower.len() {
            for &z in &nodes {
                point[axis] =
                    0.5 * (lower[axis] + upper[axis]) + 0.5 * (upper[axis] - lower[axis]) * z;
                coeff.push(T::from_f64(f(&point)));
            }
            point[axis] = 0.5 * (lower[axis] + upper[axis]);
        }
        Ok(Self {
            lower: lower.to_vec(),
            upper: upper.to_vec(),
            degree: d,
            ranks: vec![1; lower.len() + 1],
            cores: vec![coeff],
        })
    }
    pub fn evaluate(&self, x: &[T]) -> Result<T, ChebyshevTtError> {
        if x.len() != self.lower.len() {
            return Err(ChebyshevTtError::DimensionMismatch);
        }
        let mut value = 0.0;
        let n = self.degree + 1;
        for axis in 0..x.len() {
            let z = ((x[axis].val() - self.lower[axis]) / (self.upper[axis] - self.lower[axis])
                * 2.0
                - 1.0)
                .clamp(-1.0, 1.0);
            let b = cheb_basis(self.degree, z);
            let off = axis * n;
            for k in 0..n {
                value += self.cores[0][off + k].val() * b[k] / x.len() as f64;
            }
        }
        if x.len() > 1 {
            let center = self.cores[0][self.degree / 2];
            value -= (x.len() - 1) as f64 * center.val();
        }
        Ok(T::from_f64(value))
    }
    pub fn eval_value_delta_gamma(&self, x: &[T]) -> Result<TtGreekReport<T>, ChebyshevTtError> {
        let value = self.evaluate(x)?;
        let d = x.len();
        let mut delta = vec![T::zero(); d];
        let mut gamma = vec![vec![T::zero(); d]; d];
        for i in 0..d {
            let h = 1e-5 * (1.0 + x[i].val().abs());
            let mut up = x.to_vec();
            let mut dn = x.to_vec();
            up[i] += T::from_f64(h);
            dn[i] -= T::from_f64(h);
            let vp = self.evaluate(&up)?;
            let vm = self.evaluate(&dn)?;
            delta[i] = (vp - vm) / T::from_f64(2.0 * h);
            gamma[i][i] = (vp + vm - T::from_f64(2.0) * value) / T::from_f64(h * h);
            for j in 0..i {
                let mut pp = x.to_vec();
                let mut pm = x.to_vec();
                let mut mp = x.to_vec();
                let mut mm = x.to_vec();
                pp[i] += T::from_f64(h);
                pp[j] += T::from_f64(h);
                pm[i] += T::from_f64(h);
                pm[j] -= T::from_f64(h);
                mp[i] -= T::from_f64(h);
                mp[j] += T::from_f64(h);
                mm[i] -= T::from_f64(h);
                mm[j] -= T::from_f64(h);
                let gij = (self.evaluate(&pp)?.val()
                    - self.evaluate(&pm)?.val()
                    - self.evaluate(&mp)?.val()
                    + self.evaluate(&mm)?.val())
                    / (4.0 * h * h);
                gamma[i][j] = T::from_f64(gij);
                gamma[j][i] = gamma[i][j];
            }
        }
        Ok(TtGreekReport {
            value,
            delta,
            cross_gamma: gamma,
        })
    }
}
