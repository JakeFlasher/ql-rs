//! Joint default count and discrete portfolio loss at a single horizon. Given
//! the regime, names default independently, each with its own severity law.
use super::{LossSum, TrancheError, checked_strikes, finite};
use ql_ad::{Real, TapeScope};

type Result<T> = std::result::Result<T, TrancheError>;

#[derive(Clone, Debug)]
pub struct ConditionalSeverityName<T: Real = f64> {
    pub default_probability: T,
    /// (loss in integer units of original pool face, relative weight given
    /// default). A loss of zero still counts as a default.
    pub severity: Vec<(usize, T)>,
}
#[derive(Clone, Debug)]
pub struct ConditionalCreditRegime<T: Real = f64> {
    pub weight: T,
    pub names: Vec<ConditionalSeverityName<T>>,
}

#[derive(Clone, Debug)]
pub struct JointDefaultLossLattice<T: Real = f64> {
    unit: f64,
    stride: usize,
    mass: Vec<T>,
}

fn normalized<T: Real>(weights: impl Iterator<Item = T>) -> Result<Vec<T>> {
    let mut v: Vec<_> = weights.collect();
    if v.is_empty() || v.iter().any(|w| !w.all_lanes_finite() || w.val() < 0.) {
        return Err(TrancheError::Domain);
    }
    let largest = v.iter().map(|w| w.val()).fold(0., f64::max);
    if largest == 0. {
        return Err(TrancheError::Domain);
    }
    let mut sum = LossSum::zero();
    for x in &mut v {
        *x = *x / largest;
        sum = sum.add(*x);
    }
    let sum = finite(sum.value())?;
    for x in &mut v {
        *x = finite(*x / sum)?;
    }
    Ok(v)
}

impl<T: Real> JointDefaultLossLattice<T> {
    /// Extract the coefficients of the bivariate probability generating
    /// function. Grid axes are count first and loss second; no rounding
    /// to a coarser severity grid or cyclic Fourier wrapping.
    pub fn new(
        unit: f64,
        regimes: &[ConditionalCreditRegime<T>],
        max_cells: usize,
    ) -> Result<Self> {
        TapeScope::rollback_on_err(|| {
            if !(unit > 0. && unit <= 1.) {
                return Err(TrancheError::Domain);
            }
            let n = regimes.first().ok_or(TrancheError::Shape)?.names.len();
            let weights = normalized(regimes.iter().map(|s| s.weight))?;
            let mut max_loss = 0;
            for s in regimes {
                if s.names.len() != n {
                    return Err(TrancheError::Shape);
                }
                let mut end = 0usize;
                for x in &s.names {
                    if !x.default_probability.all_lanes_finite()
                        || !(0. ..=1.).contains(&x.default_probability.val())
                    {
                        return Err(TrancheError::Domain);
                    }
                    if x.severity.is_empty() || x.severity.windows(2).any(|p| p[0].0 >= p[1].0) {
                        return Err(TrancheError::Shape);
                    }
                    end = end
                        .checked_add(x.severity.last().unwrap().0)
                        .ok_or(TrancheError::Shape)?;
                }
                max_loss = max_loss.max(end);
            }
            let stride = max_loss.checked_add(1).ok_or(TrancheError::Shape)?;
            let size = n
                .checked_add(1)
                .and_then(|v| v.checked_mul(stride))
                .ok_or(TrancheError::Shape)?;
            if size > max_cells || size > isize::MAX as usize / std::mem::size_of::<T>() {
                return Err(TrancheError::Shape);
            }
            if max_loss as f64 * unit > 1. {
                return Err(TrancheError::Domain);
            }
            let mut mass = vec![T::zero(); size];
            let mut grid = vec![T::zero(); size];
            for (regime, weight) in regimes.iter().zip(weights) {
                grid.fill(T::zero());
                grid[0] = T::one();
                let mut end = 0;
                for (j, name) in regime.names.iter().enumerate() {
                    let pd = name.default_probability;
                    let sev = normalized(name.severity.iter().map(|p| p.1))?;
                    let jumps: Vec<_> = name
                        .severity
                        .iter()
                        .zip(sev)
                        .map(|(&(k, _), w)| (k, pd * w))
                        .collect();
                    // Descending count leaves the previous name's coefficients
                    // intact while writing the default branch into the next row.
                    for c in (0..=j).rev() {
                        for k in 0..=end {
                            let i = c * stride + k;
                            let p = grid[i];
                            if p.val() == 0. && !p.has_nonzero_derivative_lanes() {
                                continue;
                            }
                            grid[i] = p * (T::one() - pd);
                            for &(dk, w) in &jumps {
                                let dest = i + stride + dk;
                                grid[dest] = p.mul_add(w, grid[dest]);
                            }
                        }
                    }
                    end += jumps.last().unwrap().0;
                }
                for (m, p) in mass.iter_mut().zip(&grid) {
                    *m = weight.mul_add(*p, *m);
                }
            }
            if mass.iter().any(|p| !p.all_lanes_finite()) {
                return Err(TrancheError::Numerical);
            }
            Ok(Self { unit, stride, mass })
        })
    }

    pub fn names(&self) -> usize {
        self.mass.len() / self.stride - 1
    }
    pub fn loss_unit(&self) -> f64 {
        self.unit
    }
    pub fn max_loss_units(&self) -> usize {
        self.stride - 1
    }
    /// Joint probabilities P(N=count, L=k·unit) indexed by k.
    pub fn count_row(&self, count: usize) -> Option<&[T]> {
        (count <= self.names()).then(|| &self.mass[count * self.stride..(count + 1) * self.stride])
    }
    pub fn loss_probabilities(&self) -> Vec<T> {
        (0..self.stride)
            .map(|k| {
                self.mass[k..]
                    .iter()
                    .step_by(self.stride)
                    .fold(LossSum::zero(), |s, &p| s.add(p))
                    .value()
            })
            .collect()
    }
    pub fn count_probabilities(&self) -> Vec<T> {
        self.mass
            .chunks_exact(self.stride)
            .map(|row| row.iter().fold(LossSum::zero(), |s, &p| s.add(p)).value())
            .collect()
    }
    fn layer(&self, ps: &[T], scale: T, a: T, d: T) -> Result<T> {
        let mut sum = LossSum::zero();
        for (k, &p) in ps.iter().enumerate() {
            if p.val() == 0. && !p.has_nonzero_derivative_lanes() {
                continue;
            }
            // Keep the low part of k·unit if an attachment is beside a
            // lattice point. At original face the physical loss stops at 1.
            let hi = k as f64 * self.unit;
            let rem = self.unit.mul_add(k as f64, -hi);
            let lvl = LossSum {
                hi: T::from_f64(hi),
                lo: T::from_f64(if hi == 1. { rem.min(0.) } else { rem }),
            };
            // Normalize first: the joint expected cash can underflow even
            // when the conditional layer is fully lost.
            sum = sum.add((p / scale) * lvl.layer(a, d)?);
        }
        finite(sum.value())
    }
    /// Expected layer loss in original pool units, not normalized by thickness.
    pub fn expected_layer_loss(&self, a: T, d: T) -> Result<T> {
        TapeScope::rollback_on_err(|| {
            checked_strikes(a, d)?;
            self.layer(&self.loss_probabilities(), T::one(), a, d)
        })
    }
    /// None if the conditioning count has zero representable probability.
    pub fn layer_loss_given_count(&self, count: usize, a: T, d: T) -> Result<Option<T>> {
        TapeScope::rollback_on_err(|| {
            checked_strikes(a, d)?;
            let row = self.count_row(count).ok_or(TrancheError::Shape)?;
            let p = row.iter().fold(LossSum::zero(), |s, &x| s.add(x)).value();
            if p.val() == 0. {
                return Ok(None);
            }
            self.layer(row, p, a, d).map(Some)
        })
    }
}
