use super::{ForwardDynamics, ForwardStep, MarketModelError, finite};
use ql_ad::Real;

type Result<T> = std::result::Result<T, MarketModelError>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TerminalForwardScheme {
    /// Trapezoidal drift, using already corrected later forwards.
    IterativePredictorCorrector,
    /// Simultaneous Euler prediction, then drift at the shifted geometric midpoint.
    Balland,
    /// Backward sweep using geometric midpoints of already corrected later rates.
    IterativeBalland,
}

impl<T: Real> ForwardStep<T> {
    /// Advance under the terminal bond measure. Later rates alone determine each
    /// earlier rate's drift, so the iterative corrections take one backward sweep
    /// in O(rates × factors), not a fixed-point iteration. IPC also supports
    /// normal dynamics; the two logarithmic midpoint schemes require F+d > 0.
    pub fn advance_terminal(
        &self,
        fwds: &[T],
        normals: &[f64],
        scheme: TerminalForwardScheme,
    ) -> Result<Vec<T>> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if self.numeraire() != self.accruals().len() {
                return Err(MarketModelError::Domain);
            }
            if scheme == TerminalForwardScheme::Balland {
                return self.advance_balland(fwds, normals);
            }
            if scheme == TerminalForwardScheme::IterativeBalland
                && matches!(self.dynamics(), ForwardDynamics::Normal)
            {
                return Err(MarketModelError::Domain);
            }
            let k = &self.kernel;
            k.check_normals(normals)?;
            k.check_forwards(fwds, 0)?;
            let mut next = fwds.to_vec();
            let mut tail = vec![T::zero(); self.factors()];
            for i in (self.first_alive()..fwds.len()).rev() {
                let row = k.row(i);
                let drift = row
                    .iter()
                    .zip(&tail)
                    .fold(T::zero(), |d, (&a, &b)| d - a * b);
                let change = finite(k.innovation(i, normals) + drift)?;
                next[i] = k.updated(i, fwds[i], change);
                if i == self.first_alive() {
                    break;
                }
                let w = if scheme == TerminalForwardScheme::IterativePredictorCorrector {
                    k.drift_weight(i, fwds[i]) * 0.5 + k.drift_weight(i, next[i]) * 0.5
                } else {
                    k.drift_weight(i, k.updated(i, fwds[i], change * 0.5))
                };
                for (s, &a) in tail.iter_mut().zip(row) {
                    *s += w * a;
                }
            }
            k.check_forwards(&next, 0)?;
            Ok(next)
        })
    }

    /// Noniterative Balland correction, also valid under a nonterminal bond
    /// numeraire. The midpoint is geometric in this interval's shifted
    /// lognormal state: (F_start+d) exp(predicted_log_change/2) − d. It
    /// neither multiplies raw negative forwards nor reuses the time-zero curve.
    pub fn advance_balland(&self, fwds: &[T], normals: &[f64]) -> Result<Vec<T>> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if matches!(self.dynamics(), ForwardDynamics::Normal) {
                return Err(MarketModelError::Domain);
            }
            let k = &self.kernel;
            k.check_normals(normals)?;
            let d0 = k.forward_drifts(fwds, 0)?;
            let mut next = fwds.to_vec();
            let mut shocks = Vec::with_capacity(fwds.len() - self.first_alive());
            for i in self.first_alive()..fwds.len() {
                let shock = k.innovation(i, normals);
                next[i] = k.updated(i, fwds[i], finite(shock + d0[i])?);
                shocks.push(shock);
            }
            k.check_forwards(&next, 0)?;
            for (i, &shock) in (self.first_alive()..fwds.len()).zip(&shocks) {
                next[i] = k.updated(i, fwds[i], (shock + d0[i]) * 0.5);
            }
            let dm = k.forward_drifts(&next, 0)?;
            for (i, shock) in (self.first_alive()..fwds.len()).zip(shocks) {
                next[i] = k.updated(i, fwds[i], finite(shock + dm[i])?);
            }
            k.check_forwards(&next, 0)?;
            Ok(next)
        })
    }
}
