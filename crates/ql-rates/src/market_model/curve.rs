use super::{MarketModelError, accrual_factor, finite, positive};
use ql_ad::Real;

type Result<T> = std::result::Result<T, MarketModelError>;

/// Single-curve tenor state: rate `i` accrues to bond `i+1`. Terminal bond
/// units fix the otherwise arbitrary common scale of the discount factors.
#[derive(Clone, Debug)]
pub struct TenorCurve<T: Real> {
    taus: Vec<f64>,
    forwards: Vec<T>,
    terminal_bonds: Vec<T>,
}

impl<T: Real> TenorCurve<T> {
    pub fn from_forwards(taus: &[f64], forwards: &[T]) -> Result<Self> {
        Self::build(taus, forwards, 1)
    }

    /// The i-th quote is the par rate of the swap from i to the last bond.
    pub fn from_coterminal(taus: &[f64], swaps: &[T]) -> Result<Self> {
        Self::build(taus, swaps, usize::MAX)
    }

    /// Bootstrap forwards from par swaps paying over at most `span` periods
    /// from each reset. Near the end of the grid the maturity is truncated.
    pub fn from_constant_maturity(taus: &[f64], swaps: &[T], span: usize) -> Result<Self> {
        if span == 0 {
            return Err(MarketModelError::Index);
        }
        Self::build(taus, swaps, span)
    }

    fn build(taus: &[f64], quotes: &[T], span: usize) -> Result<Self> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if taus.is_empty() || taus.len() != quotes.len() {
                return Err(MarketModelError::Shape);
            }
            if taus.iter().any(|&v| !v.is_finite() || v <= 0.0)
                || quotes.iter().any(|v| !v.all_lanes_finite())
            {
                return Err(MarketModelError::Domain);
            }
            let n = quotes.len();
            let mut forwards = quotes.to_vec();
            let mut bonds = vec![T::one(); n + 1];
            let mut tail_annuity = T::zero();
            for i in (0..n).rev() {
                if span > 1 {
                    let w = positive(bonds[i + 1] * taus[i])?;
                    let end = i.saturating_add(span).min(n);
                    if end < n {
                        // w_i (F_i - S_i) = Σ_{i<j<end} w_j (S_i - F_j).
                        // Only cash in this swap enters, not the last payment of
                        // the next swap. No subtract-out rolling annuity.
                        let mut rate = quotes[i];
                        for j in i + 1..end {
                            let wj = bonds[j + 1] * taus[j];
                            rate += (quotes[i] - forwards[j]) * wj / w;
                        }
                        forwards[i] = finite(rate)?;
                    } else {
                        if i + 1 < n {
                            // Consecutive co-terminal par equations share the
                            // entire tail. Difference rates, not rounded bonds.
                            forwards[i] =
                                finite(quotes[i] + (quotes[i] - quotes[i + 1]) * tail_annuity / w)?;
                        }
                        if i > n.saturating_sub(span) {
                            tail_annuity = positive(tail_annuity + w)?;
                        }
                    }
                }
                let gross = finite(accrual_factor(forwards[i], taus[i]))?;
                if gross.val() <= 0.0 {
                    return Err(MarketModelError::Domain);
                }
                bonds[i] = positive(bonds[i + 1] * gross)?;
            }
            Ok(Self {
                taus: taus.to_vec(),
                forwards,
                terminal_bonds: bonds,
            })
        })
    }

    pub fn forwards(&self) -> &[T] {
        &self.forwards
    }

    pub fn accruals(&self) -> &[f64] {
        &self.taus
    }

    /// Rates for swaps starting at each index from `first` to the last reset,
    /// all ending at the terminal bond. The returned slice is locally indexed.
    pub fn coterminal_swap_rates(&self, first: usize) -> Result<Vec<T>> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if first >= self.forwards.len() {
                return Err(MarketModelError::Index);
            }
            let mut rates = self.forwards[first..].to_vec();
            let mut annuity = T::zero();
            let mut par = T::zero();
            for (i, dst) in (first..self.forwards.len())
                .rev()
                .zip(rates.iter_mut().rev())
            {
                let weight = positive(self.terminal_bonds[i + 1] * self.taus[i])?;
                let next_annuity = positive(annuity + weight)?;
                par = if i + 1 == self.forwards.len() {
                    self.forwards[i]
                } else {
                    finite(
                        self.forwards[i]
                            .mul_add(weight / next_annuity, par * (annuity / next_annuity)),
                    )?
                };
                *dst = par;
                annuity = next_annuity;
            }
            Ok(rates)
        })
    }

    /// Live suffix of par rates for swaps starting at each reset and paying
    /// up to `span` coupons, truncated at the last tenor date.
    pub fn constant_maturity_swap_rates(&self, first: usize, span: usize) -> Result<Vec<T>> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let n = self.forwards.len();
            if first >= n || span == 0 {
                return Err(MarketModelError::Index);
            }
            if span == 1 {
                return Ok(self.forwards[first..].to_vec());
            }
            let terminal = first.max(n.saturating_sub(span));
            if terminal == first {
                return self.coterminal_swap_rates(first);
            }
            let mut rates = Vec::with_capacity(n - first);
            for i in first..terminal {
                rates.push(self.swap_rate(i, i + span)?);
            }
            rates.extend(self.coterminal_swap_rates(terminal)?);
            Ok(rates)
        })
    }

    /// P(i)/P(j), with both directions and the terminal bond allowed.
    pub fn discount_ratio(&self, i: usize, j: usize) -> Result<T> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let n = self.forwards.len();
            if i > n || j > n {
                return Err(MarketModelError::Index);
            }
            if i == j {
                return Ok(T::one());
            }
            if j == n {
                return Ok(self.terminal_bonds[i]);
            }
            if i == n {
                return positive(T::one() / self.terminal_bonds[j]);
            }
            // Only forwards inside this interval enter the price or its risk.
            let mut p = T::one();
            for k in i.min(j)..i.max(j) {
                let g = self.gross(k);
                p = if i < j { p * g } else { p / g };
            }
            positive(p)
        })
    }

    fn gross(&self, i: usize) -> T {
        accrual_factor(self.forwards[i], self.taus[i])
    }

    fn check_swap(&self, start: usize, end: usize) -> Result<()> {
        if start >= end || end > self.forwards.len() {
            Err(MarketModelError::Index)
        } else {
            Ok(())
        }
    }

    // Fixed coupon weights in the bond units supplied by end_bond.
    fn weights(
        &self,
        start: usize,
        end: usize,
        mut end_bond: T,
    ) -> impl Iterator<Item = (usize, T)> + '_ {
        (start..end).rev().map(move |i| {
            let w = end_bond * self.taus[i];
            if i > start {
                end_bond *= self.gross(i);
            }
            (i, w)
        })
    }

    /// Unit fixed coupon annuity for periods [start,end), divided by P(numeraire).
    pub fn annuity(&self, start: usize, end: usize, numeraire: usize) -> Result<T> {
        ql_ad::TapeScope::rollback_on_err(|| {
            self.check_swap(start, end)?;
            let p = self.discount_ratio(end, numeraire)?;
            positive(
                self.weights(start, end, p)
                    .fold(T::zero(), |a, (_, w)| a + w),
            )
        })
    }

    /// Single-curve par swap rate. A weighted sum avoids subtracting nearly
    /// equal bonds when the forwards are close to zero.
    pub fn swap_rate(&self, start: usize, end: usize) -> Result<T> {
        ql_ad::TapeScope::rollback_on_err(|| {
            self.check_swap(start, end)?;
            if end - start == 1 {
                return Ok(self.forwards[start]);
            }
            let a = self.annuity(start, end, end)?;
            finite(
                self.weights(start, end, T::one())
                    .fold(T::zero(), |s, (i, w)| self.forwards[i].mul_add(w / a, s)),
            )
        })
    }

    /// Derivatives of the par rate with respect to the full input forward
    /// curve (not its logarithm). Entries outside [start,end) are zero.
    pub fn swap_forward_gradient(&self, start: usize, end: usize) -> Result<Vec<T>> {
        ql_ad::TapeScope::rollback_on_err(|| {
            self.check_swap(start, end)?;
            let mut g = vec![T::zero(); self.forwards.len()];
            if end - start == 1 {
                g[start] = T::one();
                return Ok(g);
            }
            let a = self.annuity(start, end, end)?;
            let mut s = T::zero();
            for (i, w) in self.weights(start, end, T::one()) {
                g[i] = w / a;
                s = self.forwards[i].mul_add(g[i], s);
            }
            let mut prefix = T::zero();
            for (i, v) in g.iter_mut().enumerate().take(end).skip(start) {
                let weight = *v;
                // A move in F_i also moves the end-bond weights of payments <= i.
                *v = finite(weight + prefix * self.taus[i] / self.gross(i))?;
                prefix += weight * (self.forwards[i] - s);
            }
            Ok(g)
        })
    }
}
