use super::evolution::StepKernel;
use super::{ForwardDynamics, ForwardScheme, MarketModelError, accrual_factor};
use ql_ad::Real;

/// Displaced-lognormal dynamics of par swaps with a fixed maximum tenor span.
#[derive(Clone, Debug)]
pub struct SwapRateStep<T> {
    kernel: StepKernel<T>,
    span: usize,
}

/// Co-terminal swap-rate engine; `new` takes all swaps to the terminal bond.
pub type CoterminalStep<T> = SwapRateStep<T>;

impl<T: Real> SwapRateStep<T> {
    /// Each row of the integrated covariance root is a *relative* factor
    /// loading of Sᵢ + displacementᵢ. Rates i < alive are historical observations.
    pub fn new(
        taus: &[f64],
        displacements: &[T],
        factors: usize,
        root: &[T],
        alive: usize,
        numeraire: usize,
    ) -> Result<Self, MarketModelError> {
        Self::constant_maturity(
            taus,
            displacements,
            factors,
            root,
            alive,
            numeraire,
            taus.len(),
        )
    }

    /// Swap i runs from i to min(i+span, n), with the same relative
    /// factor-loading convention as the co-terminal constructor.
    pub fn constant_maturity(
        taus: &[f64],
        displacements: &[T],
        factors: usize,
        root: &[T],
        alive: usize,
        numeraire: usize,
        span: usize,
    ) -> Result<Self, MarketModelError> {
        if span == 0 {
            return Err(MarketModelError::Shape);
        }
        let dynamics = ForwardDynamics::DisplacedLognormal(displacements.to_vec());
        Ok(Self {
            kernel: StepKernel::new(taus, dynamics, factors, root, alive, numeraire)?,
            span,
        })
    }

    pub fn span(&self) -> usize {
        self.span
    }

    pub fn accruals(&self) -> &[f64] {
        &self.kernel.taus
    }
    pub fn numeraire(&self) -> usize {
        self.kernel.numeraire
    }
    pub fn displacements(&self) -> &[T] {
        match &self.kernel.dynamics {
            ForwardDynamics::DisplacedLognormal(shifts) => shifts,
            ForwardDynamics::Normal => {
                unreachable!("swap-rate steps use relative shifted volatilities")
            }
        }
    }
    /// Row-major relative swap-rate loadings integrated over this interval.
    pub fn factor_root(&self) -> &[T] {
        &self.kernel.root
    }
    pub fn first_alive(&self) -> usize {
        self.kernel.alive
    }
    pub fn factors(&self) -> usize {
        self.kernel.factors
    }

    // Reconstruct only live annuities and bonds, in terminal bond units.
    fn visit(
        &self,
        swaps: &[T],
        mut observe: impl FnMut(usize, usize, T, T),
    ) -> Result<(), MarketModelError> {
        self.kernel.check_levels(swaps)?;
        let n = swaps.len();
        // Co-terminal strips only need the rolling tail, not an array of bonds.
        let mut history = if self.span < n - self.first_alive() {
            vec![T::zero(); n]
        } else {
            vec![]
        };
        let (mut a, mut p) = (T::zero(), T::one());
        for i in (self.first_alive()..n).rev() {
            let end = i.saturating_add(self.span).min(n);
            let principal = if end == n {
                a = p.mul_add(T::from_f64(self.accruals()[i]), a);
                T::one()
            } else {
                // Add this actual strip: subtracting two long tails can lose
                // the entire annuity when the dropped payment is large.
                a = (i..end).rev().fold(T::zero(), |sum, j| {
                    history[j + 1].mul_add(T::from_f64(self.accruals()[j]), sum)
                });
                history[end]
            };
            p = if end == i + 1 {
                principal * accrual_factor(swaps[i], self.accruals()[i])
            } else {
                let v = swaps[i].mul_add(a, principal);
                let exact = swaps[i].val().mul_add(a.val(), principal.val());
                if exact.abs() < 0.5 * principal.val() && v.val() != exact {
                    (v - v.val()) + exact
                } else {
                    v
                }
            };
            if !a.all_lanes_finite() || !p.all_lanes_finite() || a.val() <= 0.0 {
                return Err(MarketModelError::Numerical);
            }
            if p.val() <= 0.0 {
                return Err(MarketModelError::Domain);
            }
            if !history.is_empty() {
                history[i] = p;
            }
            observe(i, end, a, p);
        }
        Ok(())
    }

    /// Excess log-rate drift (without the Itô term) under tenor bond b.
    /// A swap is driftless under its annuity, so changing measure contributes
    /// rowᵢ · [vol(P_b/P_N) − vol(Aᵢ/P_N)].
    pub fn drifts(&self, swaps: &[T]) -> Result<Vec<T>, MarketModelError> {
        ql_ad::TapeScope::rollback_on_err(|| self.drifts_inner(swaps))
    }

    fn drifts_inner(&self, swaps: &[T]) -> Result<Vec<T>, MarketModelError> {
        // A one-coupon swap is exactly one forward. Its drift cannot depend
        // on rates beyond the numeraire/own-payment interval.
        if self.span == 1 {
            return self.kernel.forward_drifts(swaps, self.first_alive());
        }
        let k = self.factors();
        let mut d = vec![T::zero(); swaps.len()];
        let (mut da, mut dp, mut bond_vol) =
            (vec![T::zero(); k], vec![T::zero(); k], vec![T::zero(); k]);
        let n = self.accruals().len();
        let mut history = if self.span < n - self.first_alive() {
            vec![T::zero(); n * k]
        } else {
            vec![]
        };
        self.visit(swaps, |i, end, a, p| {
            let row = self.kernel.row(i);
            let scale = self.kernel.diffusion_scale(i, swaps[i]);
            for j in 0..k {
                // p_i = p_end + S_i A_i. The principal itself carries
                // factor exposure whenever the swap does not end at N.
                if end == n {
                    da[j] += dp[j] * self.accruals()[i];
                } else {
                    da[j] = (i..end).rev().fold(T::zero(), |s, h| {
                        s + history[(h + 1) * k + j] * self.accruals()[h]
                    });
                }
                d[i] -= row[j] * (da[j] / a);
                dp[j] = a * (scale * row[j]) + swaps[i] * da[j];
                if end < n {
                    dp[j] += history[end * k + j];
                }
                if i == self.numeraire() {
                    bond_vol[j] = dp[j] / p;
                }
            }
            if !history.is_empty() {
                history[i * k..(i + 1) * k].copy_from_slice(&dp);
            }
        })?;
        for (i, d) in d.iter_mut().enumerate().skip(self.first_alive()) {
            for (&b, &v) in self.kernel.row(i).iter().zip(&bond_vol) {
                *d += b * v;
            }
            if !d.all_lanes_finite() {
                return Err(MarketModelError::Numerical);
            }
        }
        Ok(d)
    }

    /// Evolve the unfixed swap rates, requiring positive implied live bonds
    /// in both the predicted and the corrected state.
    pub fn advance(
        &self,
        swaps: &[T],
        normals: &[f64],
        scheme: ForwardScheme,
    ) -> Result<Vec<T>, MarketModelError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            self.kernel.advance(
                swaps,
                normals,
                scheme,
                |s| self.drifts_inner(s),
                |s| {
                    if self.span == 1 {
                        self.kernel.check_forwards(s, self.first_alive())
                    } else {
                        self.visit(s, |_, _, _, _| {})
                    }
                },
            )
        })
    }
}
