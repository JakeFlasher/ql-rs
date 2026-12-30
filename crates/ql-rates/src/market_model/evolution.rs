use super::{MarketModelError, accrual_factor};
use ql_ad::{Real, ScaledJetCoeff};
use ql_math::scaled_math::scaled_mul_ratio;

#[derive(Clone, Debug, PartialEq)]
pub enum ForwardDynamics<T> {
    /// Absolute (rate-unit) factor loadings.
    Normal,
    /// Relative loadings for Fᵢ + displacementᵢ.
    DisplacedLognormal(Vec<T>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ForwardScheme {
    Euler,
    PredictorCorrector,
}

/// One forward-rate step under the measure associated with tenor bond `numeraire`.
#[derive(Clone, Debug)]
pub struct ForwardStep<T> {
    pub(super) kernel: StepKernel<T>,
}

impl<T: Real> ForwardStep<T> {
    /// Each row of `root` is one forward's factor loading. Its Gram matrix
    /// is the covariance *integrated over the step*, not an annual covariance.
    pub fn new(
        taus: &[f64],
        dynamics: ForwardDynamics<T>,
        factors: usize,
        root: &[T],
        alive: usize,
        numeraire: usize,
    ) -> Result<Self, MarketModelError> {
        Ok(Self {
            kernel: StepKernel::new(taus, dynamics, factors, root, alive, numeraire)?,
        })
    }
    pub fn first_alive(&self) -> usize {
        self.kernel.alive
    }
    pub fn numeraire(&self) -> usize {
        self.kernel.numeraire
    }
    pub fn factors(&self) -> usize {
        self.kernel.factors
    }
    pub fn accruals(&self) -> &[f64] {
        &self.kernel.taus
    }

    pub fn dynamics(&self) -> &ForwardDynamics<T> {
        &self.kernel.dynamics
    }
    /// Row-major square root of the integrated step covariance.
    pub fn factor_root(&self) -> &[T] {
        &self.kernel.root
    }

    /// Bond-measure drift integrated over the step; excludes the log Itô
    /// term. Fixed rows and the rate paid by the numeraire bond have zero drift.
    pub fn drifts(&self, fwds: &[T]) -> Result<Vec<T>, MarketModelError> {
        ql_ad::TapeScope::rollback_on_err(|| self.kernel.forward_drifts(fwds, 0))
    }

    /// Evolve the unfixed rates with one supplied independent standard normal
    /// per factor. The corrector uses the same shock as the predictor.
    pub fn advance(
        &self,
        fwds: &[T],
        normals: &[f64],
        scheme: ForwardScheme,
    ) -> Result<Vec<T>, MarketModelError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            self.kernel.advance(
                fwds,
                normals,
                scheme,
                |f| self.kernel.forward_drifts(f, 0),
                |f| self.kernel.check_forwards(f, 0),
            )
        })
    }
}

// Common loading, Brownian and Itô conventions for forward and swap-rate states.
#[derive(Clone, Debug)]
pub(super) struct StepKernel<T> {
    pub(super) taus: Vec<f64>,
    pub(super) dynamics: ForwardDynamics<T>,
    pub(super) factors: usize,
    pub(super) root: Vec<T>,
    bounded_loadings: bool,
    pub(super) alive: usize,
    pub(super) numeraire: usize,
}

impl<T: Real> StepKernel<T> {
    pub(super) fn new(
        taus: &[f64],
        dynamics: ForwardDynamics<T>,
        factors: usize,
        root: &[T],
        alive: usize,
        numeraire: usize,
    ) -> Result<Self, MarketModelError> {
        let n = taus.len();
        if n == 0 || factors == 0 || n.checked_mul(factors) != Some(root.len()) {
            return Err(MarketModelError::Shape);
        }
        if alive >= n || !(alive..=n).contains(&numeraire) {
            return Err(MarketModelError::Index);
        }
        if let ForwardDynamics::DisplacedLognormal(d) = &dynamics {
            if d.len() != n {
                return Err(MarketModelError::Shape);
            }
            if d.iter().any(|d| !d.all_lanes_finite()) {
                return Err(MarketModelError::Domain);
            }
        }
        if taus.iter().any(|t| !t.is_finite() || *t <= 0.0)
            || root.iter().any(|a| !a.all_lanes_finite())
        {
            return Err(MarketModelError::Domain);
        }
        Ok(Self {
            taus: taus.to_vec(),
            dynamics,
            factors,
            root: root.to_vec(),
            bounded_loadings: root
                .iter()
                .all(|v| v.val() == 0. || (1e-100..=1e100).contains(&v.val().abs())),
            alive,
            numeraire,
        })
    }

    pub(super) fn row(&self, i: usize) -> &[T] {
        &self.root[i * self.factors..(i + 1) * self.factors]
    }

    pub(super) fn diffusion_scale(&self, i: usize, rate: T) -> T {
        match &self.dynamics {
            ForwardDynamics::Normal => T::one(),
            ForwardDynamics::DisplacedLognormal(d) => rate + d[i],
        }
    }

    pub(super) fn check_levels(&self, rates: &[T]) -> Result<(), MarketModelError> {
        if rates.len() != self.taus.len() {
            return Err(MarketModelError::Shape);
        }
        if rates.iter().any(|r| !r.all_lanes_finite()) {
            return Err(MarketModelError::Domain);
        }
        if let ForwardDynamics::DisplacedLognormal(d) = &self.dynamics {
            for (&r, &s) in rates.iter().zip(d).skip(self.alive) {
                let v = r + s;
                if v.val() <= 0.0 {
                    return Err(MarketModelError::Domain);
                }
                if !v.all_lanes_finite() {
                    return Err(MarketModelError::Numerical);
                }
            }
        }
        Ok(())
    }
    pub(super) fn check_forwards(&self, fwds: &[T], first: usize) -> Result<(), MarketModelError> {
        self.check_levels(fwds)?;
        for (&f, &tau) in fwds.iter().zip(&self.taus).skip(first) {
            let gross = accrual_factor(f, tau);
            if gross.val() <= 0.0 {
                return Err(MarketModelError::Domain);
            }
            if !gross.all_lanes_finite() {
                return Err(MarketModelError::Numerical);
            }
        }
        Ok(())
    }
    pub(super) fn forward_drifts(
        &self,
        fwds: &[T],
        first: usize,
    ) -> Result<Vec<T>, MarketModelError> {
        self.check_forwards(fwds, first)?;
        let mut drifts = vec![T::zero(); fwds.len()];
        let mut sum = vec![FactorSum::default(); self.factors];
        // For i < b the drift sums j strictly later than i up to b-1.
        for i in (self.alive..self.numeraire.saturating_sub(1)).rev() {
            self.add_drift_row(i + 1, fwds[i + 1], None, &mut sum);
            drifts[i] = -self.drift_dot(i, &sum);
        }
        // For i >= b the sum includes the rate's own factor row.
        sum.truncate(self.factors);
        sum.fill(FactorSum::default());
        for (i, drift) in drifts.iter_mut().enumerate().skip(self.numeraire) {
            self.add_drift_row(i, fwds[i], None, &mut sum);
            *drift = self.drift_dot(i, &sum);
        }
        if drifts.iter().any(|d| !d.all_lanes_finite()) {
            return Err(MarketModelError::Numerical);
        }
        Ok(drifts)
    }

    #[inline]
    pub(super) fn drift_dot(&self, i: usize, sum: &[FactorSum<T>]) -> T {
        dot(self.row(i), sum.len(), |j| sum[j])
    }

    #[inline]
    pub(super) fn add_drift_row(
        &self,
        i: usize,
        f: T,
        corrected: Option<T>,
        sum: &mut Vec<FactorSum<T>>,
    ) {
        let tau = self.taus[i];
        let weight = |rate: T| {
            let h = self.diffusion_scale(i, rate);
            let gross = accrual_factor(rate, tau);
            let w = (h * tau) / gross;
            (w, h, gross)
        };
        let a = weight(f);
        let b = corrected.map(weight);
        let w = if let Some(b) = b {
            a.0 * 0.5 + b.0 * 0.5
        } else {
            a.0
        };
        let regular = |x: T| x.val().is_normal() && x.all_lanes_finite();
        let simple = regular(a.0) && b.is_none_or(|b| regular(b.0));
        // A bounded immutable root and bounded weight guarantee that all
        // nonzero products are normal. Check once per row in this case.
        if self.bounded_loadings && simple && (1e-100..=1e100).contains(&w.val().abs()) {
            for (s, &v) in sum.iter_mut().zip(self.row(i)) {
                s.add(w * v);
            }
            return;
        }
        for (j, &v) in self.row(i).iter().enumerate() {
            let weighted = |exp: i64| {
                let scale = ScaledJetCoeff::from_f64(tau).scale_exp2(exp);
                let apply = |(_, h, gross)| scaled_mul_ratio(v, h, gross, scale);
                if let Some(b) = b {
                    apply(a) * 0.5 + apply(b) * 0.5
                } else {
                    apply(a)
                }
            };
            let change = if simple { w * v } else { weighted(0) };
            if v.val() == 0. || change.val().is_normal() {
                sum[j].add(change);
            } else {
                // A later row can restore a nonrepresentable weighted factor.
                // Keep small and large products in separate binary units.
                let (block, exp) = if change.val().is_finite() {
                    (1, 1024)
                } else {
                    (2, -1024)
                };
                sum.resize(3 * self.factors, FactorSum::default());
                sum[block * self.factors + j].add(weighted(exp));
            }
        }
    }

    pub(super) fn check_normals(&self, normals: &[f64]) -> Result<(), MarketModelError> {
        if normals.len() != self.factors {
            return Err(MarketModelError::Shape);
        }
        if normals.iter().any(|z| !z.is_finite()) {
            return Err(MarketModelError::Domain);
        }
        Ok(())
    }
    pub(super) fn innovation(&self, i: usize, normals: &[f64]) -> T {
        let row = self.row(i);
        let mut shock = dot(row, row.len(), |j| FactorSum {
            value: T::from_f64(normals[j]),
            low: T::zero(),
        });
        if matches!(self.dynamics, ForwardDynamics::DisplacedLognormal(_)) {
            shock -= row.iter().fold(T::zero(), |s, &a| s + a * a) * 0.5;
        }
        shock
    }
    pub(super) fn updated(&self, i: usize, f: T, change: T) -> T {
        match &self.dynamics {
            ForwardDynamics::Normal => f + change,
            ForwardDynamics::DisplacedLognormal(d) => {
                let shifted = f + d[i];
                if change.val().abs() < 0.5 {
                    // Preserve F when it is small compared with the displacement.
                    shifted.mul_add(change.exp_m1(), f)
                } else if change.val().abs() > 700.0 {
                    // Do not overflow/underflow the exponential before applying its scale.
                    let q = (change * 0.25).exp();
                    shifted * q * q * q * q - d[i]
                } else {
                    shifted * change.exp() - d[i]
                }
            }
        }
    }

    pub(super) fn advance(
        &self,
        rates: &[T],
        normals: &[f64],
        scheme: ForwardScheme,
        drifts: impl Fn(&[T]) -> Result<Vec<T>, MarketModelError>,
        check: impl Fn(&[T]) -> Result<(), MarketModelError>,
    ) -> Result<Vec<T>, MarketModelError> {
        self.check_normals(normals)?;
        let d0 = drifts(rates)?;
        let mut next = rates.to_vec();
        let mut shocks = Vec::with_capacity(rates.len() - self.alive);
        for i in self.alive..rates.len() {
            let shock = self.innovation(i, normals);
            next[i] = self.updated(i, rates[i], shock + d0[i]);
            shocks.push(shock);
        }
        if scheme == ForwardScheme::PredictorCorrector {
            let d1 = drifts(&next)?;
            for (i, shock) in (self.alive..rates.len()).zip(shocks) {
                next[i] = self.updated(i, rates[i], shock + (d0[i] * 0.5 + d1[i] * 0.5));
            }
        }
        check(&next)?;
        Ok(next)
    }
}

// Keep the ordinary reduction order. A nearly hedged factor direction
// needs both product residuals and the terms lost in a partial sum.
#[inline]
fn dot<T: Real>(row: &[T], n: usize, rhs: impl Fn(usize) -> FactorSum<T>) -> T {
    let mut sum = T::zero();
    let mut mass = 0.;
    let mut residual = 0.;
    let mut active = false;
    for (j, &a) in row.iter().enumerate() {
        let x = rhs(j);
        let v = a * x.value;
        sum += v;
        mass += v.val().abs();
        residual += (a.val() * x.low.val()).abs();
        active |= (row.len() > 1 && forward_lanes(v)) || forward_lanes(x.low);
    }
    let lost = n != row.len()
        || (mass > 0. && sum.val().abs() <= 1e-8 * mass)
        || residual > 1e-8 * sum.val().abs()
        || !sum.all_lanes_finite();
    if !lost && !active {
        return sum;
    }
    let wide = wide_dot(row, n, rhs);
    if lost {
        wide
    } else {
        (wide - wide.val()) + sum.val()
    }
}

#[cold]
fn wide_dot<T: Real>(row: &[T], n: usize, rhs: impl Fn(usize) -> FactorSum<T>) -> T {
    let mut terms = Vec::with_capacity(n);
    for j in 0..n {
        let scale = ScaledJetCoeff::from_f64(1.).scale_exp2([0, -1024, 1024][j / row.len()]);
        let a = row[j % row.len()];
        let x = rhs(j);
        terms.push((scale, [a, x.value]));
        if x.low.val() != 0. || x.low.has_nonzero_derivative_lanes() {
            terms.push((scale, [a, x.low]));
        }
    }
    T::sum_products(&terms)
}

// A running tenor sum needs the residual at every reset. Keep it separate
// until cancellation makes it material, in the same factor units.
#[derive(Clone, Copy, Default)]
pub(super) struct FactorSum<T> {
    pub(super) value: T,
    pub(super) low: T,
}

// Tape variables carry symbolic risks. Their local sums need only a
// primal remainder, while forward-mode risks require lane-wise TwoSum.
#[inline]
pub(super) fn forward_lanes<T: Real>(v: T) -> bool {
    v.has_nonzero_derivative_lanes() && !v.shares_recorded_node(&v)
}

impl<T: Real> FactorSum<T> {
    #[inline]
    pub(super) fn add(&mut self, v: T) {
        let s = self.value;
        let next = s + v;
        self.low += if !s.shares_recorded_node(&s) && !v.shares_recorded_node(&v) {
            // The dominant term need not be the same in every risk lane.
            let z = next - s;
            (s - (next - z)) + (v - z)
        } else {
            let (a, b) = if s.val().abs() >= v.val().abs() {
                (s, v)
            } else {
                (v, s)
            };
            T::from_f64((a.val() - next.val()) + b.val())
        };
        self.value = next;
    }
    #[inline]
    pub(super) fn value(&self) -> T {
        if self.low.val().abs() > 1e-8 * self.value.val().abs()
            || self.low.has_nonzero_derivative_lanes()
        {
            self.value + self.low
        } else {
            self.value
        }
    }
}
