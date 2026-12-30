use super::{
    ForwardDynamics, ForwardStep, MarketModelError, TenorCurve, accrual_factor,
    evolution::FactorSum,
    finite,
    mapping::{check_root, convert, scale, shifts},
};
use ql_ad::{Real, ScaledJetCoeff};
use ql_math::scaled_math::scaled_mul_ratio;

type Result<T> = std::result::Result<T, MarketModelError>;

/// Adjacent pairs of selected fine-tenor bond dates define the coarse forwards.
/// Their financial accruals are explicit; neither uniform spacing nor a full
/// partition of the fine curve is required.
#[derive(Clone, Debug)]
pub struct TenorRestriction {
    bonds: Vec<usize>,
    accruals: Vec<f64>,
}

impl TenorRestriction {
    pub fn new(bond_indices: &[usize], coarse_accruals: &[f64]) -> Result<Self> {
        if coarse_accruals.is_empty()
            || bond_indices.len().checked_sub(1) != Some(coarse_accruals.len())
        {
            return Err(MarketModelError::Shape);
        }
        if bond_indices.windows(2).any(|p| p[0] >= p[1]) {
            return Err(MarketModelError::Index);
        }
        if coarse_accruals.iter().any(|d| !d.is_finite() || *d <= 0.0) {
            return Err(MarketModelError::Domain);
        }
        Ok(Self {
            bonds: bond_indices.to_vec(),
            accruals: coarse_accruals.to_vec(),
        })
    }

    /// Fine bond indices, including the final payment boundary.
    pub fn bond_indices(&self) -> &[usize] {
        &self.bonds
    }

    fn check(&self, n: usize) -> Result<()> {
        if self.bonds[self.accruals.len()] > n {
            Err(MarketModelError::Index)
        } else {
            Ok(())
        }
    }

    /// The coarse accrual Δ satisfies 1+ΔG = P(start)/P(end).
    pub fn curve<T: Real>(&self, fine: &TenorCurve<T>) -> Result<TenorCurve<T>> {
        ql_ad::TapeScope::rollback_on_err(|| {
            self.check(fine.forwards().len())?;
            let rates = self
                .bonds
                .windows(2)
                .zip(&self.accruals)
                .map(|(p, &dt)| compound(fine, p[0], p[1], dt, |_, _, _, _, _, _| Ok(())))
                .collect::<Result<Vec<_>>>()?;
            TenorCurve::from_forwards(&self.accruals, &rates)
        })
    }

    /// Push forward live factor directions in their original noise basis.
    /// A coarse fixing has passed if its first fine reset is before `first_alive`;
    /// such rows are zero, not partially recomputed. This is a local coordinate
    /// change, not a model of stochastic tenor basis.
    pub fn factor_root<T: Real>(
        &self,
        fine: &TenorCurve<T>,
        first_alive: usize,
        factors: usize,
        fine_root: &[T],
        fine_units: &ForwardDynamics<T>,
        coarse_units: &ForwardDynamics<T>,
    ) -> Result<Vec<T>> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let n = fine.forwards().len();
            self.check(n)?;
            if first_alive > n {
                return Err(MarketModelError::Index);
            }
            check_root(n, factors, fine_root)?;
            let fd = shifts(fine_units, n)?;
            let cd = shifts(coarse_units, self.accruals.len())?;
            let mut out = vec![T::zero(); self.accruals.len() * factors];
            for (c, p) in self.bonds.windows(2).enumerate() {
                if p[0] < first_alive {
                    continue;
                }
                let delta = self.accruals[c];
                let unit = match cd {
                    Some(shifts) => scale(
                        compound(fine, p[0], p[1], delta, |_, _, _, _, _, _| Ok(()))?,
                        Some(shifts[c]),
                    )?,
                    None => T::one(),
                };
                let mut row = vec![FactorSum::<T>::default(); factors];
                compound(
                    fine,
                    p[0],
                    p[1],
                    delta,
                    |i, x, gross, net, prefix, centered| {
                        let input = scale(fine.forwards()[i], fd.map(|s| s[i]))?;
                        let scaled = convert(input, unit);
                        let tau = fine.accruals()[i];
                        let dt = convert(T::from_f64(tau), T::from_f64(delta));
                        // Product rule: the old direction earns the new gross; the
                        // new direction earns the gross accumulated before this fixing.
                        for (d, &v) in row
                            .iter_mut()
                            .zip(&fine_root[i * factors..(i + 1) * factors])
                        {
                            let v = if (1e-60..=1e60).contains(&(input.val() / unit.val()))
                                && (1e-60..=1e60).contains(&(tau / delta))
                            {
                                dt(scaled(v))
                            } else {
                                scaled_mul_ratio(
                                    v,
                                    input,
                                    unit,
                                    ScaledJetCoeff::from_f64(tau) / delta,
                                )
                            };
                            let old = d.value();
                            if centered {
                                d.add(v);
                                d.add(x.mul_add(old, net * v));
                            } else {
                                *d = FactorSum::default();
                                d.add(old.mul_add(gross, prefix * v));
                            }
                        }
                        Ok(())
                    },
                )?;
                for (d, v) in out[c * factors..(c + 1) * factors].iter_mut().zip(row) {
                    *d = finite(v.value())?;
                }
            }
            Ok(out)
        })
    }

    /// Build a coarse forward step from a fine integrated root, freezing the
    /// local coordinate map at `fine`. The time interval must not cross a
    /// coarse fixing. The new drift is under the specified *coarse* tenor bond.
    /// Returns None when no selected forward remains to be fixed.
    pub fn forward_step<T: Real>(
        &self,
        fine: &TenorCurve<T>,
        step: &ForwardStep<T>,
        coarse_units: ForwardDynamics<T>,
        numeraire: usize,
    ) -> Result<Option<ForwardStep<T>>> {
        ql_ad::TapeScope::rollback_on_err(|| {
            self.check(fine.forwards().len())?;
            if fine.accruals() != step.accruals() {
                return Err(MarketModelError::Shape);
            }
            let m = self.accruals.len();
            if numeraire > m {
                return Err(MarketModelError::Index);
            }
            let alive = self.bonds[..m].partition_point(|&b| b < step.first_alive());
            if alive == m {
                shifts(&coarse_units, m)?;
                return Ok(None);
            }
            let root = self.factor_root(
                fine,
                step.first_alive(),
                step.factors(),
                step.factor_root(),
                step.dynamics(),
                &coarse_units,
            )?;
            ForwardStep::new(
                &self.accruals,
                coarse_units,
                step.factors(),
                &root,
                alive,
                numeraire,
            )
            .map(Some)
        })
    }
}

// Carry the excess return in *rate* units. Near a unit gross, multiply the
// small increments explicitly so opposite tiny fine rates need not net to zero.
fn compound<T: Real>(
    fine: &TenorCurve<T>,
    start: usize,
    end: usize,
    delta: f64,
    mut observe: impl FnMut(usize, T, T, T, T, bool) -> Result<()>,
) -> Result<T> {
    let mut coarse = T::zero();
    let mut peak = 0.0_f64;
    let mut prefix = T::one();
    for i in start..end {
        let f = fine.forwards()[i];
        let tau = fine.accruals()[i];
        let h = convert(T::from_f64(tau), T::from_f64(delta))(f);
        let x = f * tau;
        let g = accrual_factor(f, tau);
        let net = coarse * delta;
        let centered = x.val().abs() <= 0.5 && net.val().abs() <= 0.5;
        observe(i, x, g, net, prefix, centered)?;
        coarse = finite(if centered {
            coarse.mul_add(x, coarse + h)
        } else if net.val() < -0.5 && x.val() > 0.5 {
            // Recover from a nearly total loss without reconstructing the
            // tiny principal from its rounded excess. Keep the gain's +1.
            (fused_residual(prefix, x) + prefix) / delta
        } else if x.val() < -0.5 && net.val() > 0.5 {
            (fused_residual(g, net) + g) / delta
        } else {
            coarse.mul_add(g, h)
        })?;
        peak = peak.max(coarse.val().abs());
        prefix *= g;
    }
    if super::curve::cancelled(coarse, peak) {
        let net = fine.compound(start, end).net;
        return finite((coarse - coarse.val()) + (net / delta).to_f64());
    }
    Ok(coarse)
}

// Some differentiated scalars do not fuse the primal of a multiply-add.
fn fused_residual<T: Real>(a: T, b: T) -> T {
    let v = a.mul_add(b, -T::one());
    let p = a.val().mul_add(b.val(), -1.0);
    if p.is_finite() && v.val() != p {
        (v - v.val()) + p
    } else {
        v
    }
}
