use super::{MarketModelError, accrual_factor};
use ql_ad::Real;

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
        let mut sum = vec![T::zero(); self.factors];
        let dot = |i, sum: &[T]| {
            self.row(i)
                .iter()
                .zip(sum)
                .fold(T::zero(), |s, (&a, &b)| s + a * b)
        };
        let add = |i: usize, sum: &mut [T]| {
            let w = self.drift_weight(i, fwds[i]);
            for (s, &a) in sum.iter_mut().zip(self.row(i)) {
                *s += w * a;
            }
        };
        // For i < b the drift sums j strictly later than i up to b-1.
        for i in (self.alive..self.numeraire.saturating_sub(1)).rev() {
            add(i + 1, &mut sum);
            drifts[i] = -dot(i, &sum);
        }
        // For i >= b the sum includes the rate's own factor row.
        sum.fill(T::zero());
        for (i, drift) in drifts.iter_mut().enumerate().skip(self.numeraire) {
            add(i, &mut sum);
            *drift = dot(i, &sum);
        }
        if drifts.iter().any(|d| !d.all_lanes_finite()) {
            return Err(MarketModelError::Numerical);
        }
        Ok(drifts)
    }

    pub(super) fn drift_weight(&self, i: usize, f: T) -> T {
        let h = self.diffusion_scale(i, f);
        let gross = accrual_factor(f, self.taus[i]);
        let numer = h * self.taus[i];
        if numer.all_lanes_finite() {
            numer / gross
        } else {
            (h / gross) * self.taus[i]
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
        let mut shock = row
            .iter()
            .zip(normals)
            .fold(T::zero(), |s, (&a, &z)| s + a * z);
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
