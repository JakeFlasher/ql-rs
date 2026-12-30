use super::{MarketModelError, accrual_factor, finite, positive};
use ql_ad::{Real, ScaledJetCoeff as Wide};
use ql_math::scaled_math::mul_ratio;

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
                            rate += bootstrap_adjustment(quotes[i] - forwards[j], wj, w);
                        }
                        forwards[i] = finite(rate)?;
                    } else {
                        if i + 1 < n {
                            // Consecutive co-terminal par equations share the
                            // entire tail. Difference rates, not rounded bonds.
                            forwards[i] = finite(
                                quotes[i]
                                    + bootstrap_adjustment(
                                        quotes[i] - quotes[i + 1],
                                        tail_annuity,
                                        w,
                                    ),
                            )?;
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
            let mut wide: Option<Compound> = None;
            let n = self.forwards.len();
            for (i, dst) in (first..n).rev().zip(rates.iter_mut().rev()) {
                let w = finite(self.terminal_bonds[i + 1] * self.taus[i])?;
                let a = positive(annuity + w)?;
                if let Some(net) = &mut wide {
                    net.add(self.forwards[i].val(), self.taus[i]);
                }
                par = if i + 1 == n {
                    if self.stressed(i) {
                        wide = Some(self.compound(i, n));
                    }
                    self.forwards[i]
                } else {
                    let prior = par * (annuity / a);
                    let weight = w / a;
                    let value = self.forwards[i].mul_add(weight, prior);
                    if wide.is_some()
                        || self.stressed(i)
                        || cancelled(value, prior.val().abs())
                        || !weight.val().is_normal()
                    {
                        let cash = wide.get_or_insert_with(|| self.compound(i, n)).net;
                        self.par_from_excess(i, n, a, cash, &mut [])?.0
                    } else {
                        finite(value)?
                    }
                };
                *dst = par;
                annuity = a;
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
                let next = if i < j {
                    p.val() * g.val()
                } else {
                    p.val() / g.val()
                };
                if !next.is_normal() {
                    // Replay in the units already known to fit at construction.
                    // A detached common scale keeps later forward risk out.
                    let base = T::from_f64(self.terminal_bonds[i.max(j)].val());
                    let value = (i.min(j)..i.max(j))
                        .rev()
                        .fold(base, |v, k| v * self.gross(k));
                    return positive(if i < j { value / base } else { base / value });
                }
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

    /// Single-curve par swap rate. Coupon weights avoid subtracting nearly
    /// equal bonds. For a small residual after cancellation, compound the
    /// signed excess explicitly before dividing by the coupon annuity.
    pub fn swap_rate(&self, start: usize, end: usize) -> Result<T> {
        ql_ad::TapeScope::rollback_on_err(|| Ok(self.swap_coefficients(start, end, false)?.0))
    }

    /// Derivatives of the par rate with respect to the full input forward
    /// curve (not its logarithm). Entries outside [start,end) are zero.
    pub fn swap_forward_gradient(&self, start: usize, end: usize) -> Result<Vec<T>> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let (_, a, coeff) = self.swap_coefficients(start, end, true)?;
            let mut g = vec![T::zero(); self.forwards.len()];
            if a.val() == 1. {
                g[start..end].copy_from_slice(&coeff);
            } else {
                for (dst, num) in g[start..end].iter_mut().zip(coeff) {
                    *dst = finite(num / a)?;
                }
            }
            Ok(g)
        })
    }

    // Wide arithmetic applies only to unusual units, very short surviving
    // principal, and signed net cash near the accumulated rounding error.
    fn stressed(&self, i: usize) -> bool {
        let t = self.taus[i];
        !(1e-8..=1e8).contains(&t) || !(-0.75..=3.).contains(&(self.forwards[i].val() * t))
    }

    // Return the price, a common divisor and, when requested, the Jacobian
    // numerators. A unit gradient can round to zero before a large rate shock.
    pub(super) fn swap_coefficients(
        &self,
        start: usize,
        end: usize,
        gradient: bool,
    ) -> Result<(T, T, Vec<T>)> {
        self.check_swap(start, end)?;
        let mut g = if gradient {
            vec![T::one(); end - start]
        } else {
            Vec::new()
        };
        if end - start == 1 {
            return Ok((self.forwards[start], T::one(), g));
        }
        let a = self.annuity(start, end, end)?;
        let mut s = T::zero();
        let mut peak = 0.0_f64;
        let mut wide = false;
        for (i, w) in self.weights(start, end, T::one()) {
            let weight = w / a;
            wide |= self.stressed(i) || !weight.val().is_normal();
            if gradient {
                g[i - start] = weight;
            }
            s = self.forwards[i].mul_add(weight, s);
            peak = peak.max(s.val().abs());
        }
        if !wide && s.all_lanes_finite() && !cancelled(s, peak) {
            let mut prefix = T::zero();
            for (i, v) in (start..end).zip(&mut g) {
                let weight = *v;
                *v = weight + prefix * self.taus[i] / self.gross(i);
                if cancelled(*v, weight.val()) || !v.all_lanes_finite() {
                    wide = true;
                    break;
                }
                prefix += weight * (self.forwards[i] - s);
            }
            if !wide {
                return Ok((finite(s)?, T::one(), g));
            }
        }
        let net = self.compound(start, end).net;
        let (s, divisor) = self.par_from_excess(start, end, a, net, &mut g)?;
        Ok((s, divisor, g))
    }

    pub(super) fn compound(&self, start: usize, end: usize) -> Compound {
        let mut p = Compound::new();
        for i in (start..end).rev() {
            p.add(self.forwards[i].val(), self.taus[i]);
        }
        p
    }

    fn par_from_excess(
        &self,
        start: usize,
        end: usize,
        a: T,
        net: Wide,
        g: &mut [T],
    ) -> Result<(T, T)> {
        let s = (net / a.val()).to_f64();
        let f = &self.forwards[start..end];
        let active = f.iter().any(|f| f.has_nonzero_derivative_lanes());
        if !active && g.is_empty() {
            return Ok((finite(T::from_f64(s))?, T::one()));
        }
        let jet = ParJet::new(f, &self.taus[start..end], net);
        let scale = if jet.0.iter().any(|r| !r.grad.to_f64().is_normal()) {
            a.val()
        } else {
            1.
        };
        if active && T::derivative_order() > 2 {
            let change = jet.variation(f, scale, a.val(), g)?;
            return Ok((finite(T::from_f64(s) + change)?, T::from_f64(scale)));
        }
        let value = T::lift_jet2_fn(f, s, |i| jet.0[i].grad, |i, j| jet.second(i, j));
        for (i, v) in g.iter_mut().enumerate() {
            *v = finite(jet.gradient(f, i, scale))?;
        }
        Ok((finite(value)?, T::from_f64(scale)))
    }
}

fn bootstrap_adjustment<T: Real>(difference: T, tail: T, weight: T) -> T {
    if (difference.val() * tail.val()).is_normal() {
        difference * tail / weight
    } else {
        mul_ratio(difference, tail, weight)
    }
}

pub(super) fn cancelled<T: Real>(value: T, peak: f64) -> bool {
    peak > 0. && value.val().abs() <= 1e-5 * peak
}

// Keep the excess independently near par and the principal independently
// after a loss. A later recovery may need either low part.
pub(super) struct Compound {
    gross: Wide,
    pub(super) net: Wide,
}

impl Compound {
    fn new() -> Self {
        Self {
            gross: Wide::from_f64(1.),
            net: Wide::ZERO,
        }
    }
    fn add(&mut self, rate: f64, tau: f64) {
        let x = Wide::from_f64(rate) * tau;
        let one = Wide::from_f64(1.);
        self.gross = self.gross * (one + x);
        self.net = if self.net.to_f64().abs() <= 0.5 && x.to_f64().abs() <= 0.5 {
            (self.net + x) + self.net * x
        } else {
            self.gross - one
        };
    }
}

// Analytic local derivatives for signed or badly scaled curves. Differentiating
// the quoted Jacobian twice requires one more derivative than pricing the swap.
#[derive(Clone, Copy)]
struct ParRow {
    grad: Wide,
    before: Wide,
    tail: Wide,
    balance: Wide,
}

struct ParJet(Vec<ParRow>);

impl ParJet {
    // Let x_i be a forward displacement and R_i the change in coupon i’s
    // payment bond relative to a fixed pivot. Write S(F+x)−S(F)=N/D.
    // Grouping by the first displaced coupon gives
    //   N = Σ grad_i x_i R_i,    D = 1 + Σ d_i x_i R_i.
    // d_i is the log-annuity slope in pivot bond units. The weighted
    // median makes it the smaller of the two partial annuity loadings.
    fn variation<T: Real>(&self, f: &[T], scale: f64, annuity: f64, g: &mut [T]) -> Result<T> {
        let w = Wide::from_f64;
        // Express the change in annuity units until the final division.
        let unit = w(1.).scale_exp2(w(annuity).exp2);
        let adj = w(scale) / unit;
        let pivot = self.0.partition_point(|r| (r.before - r.tail).hi <= 0.) - 1;
        let x: Vec<_> = f.iter().map(|r| *r - r.val()).collect();
        let gross: Vec<_> = self
            .0
            .iter()
            .zip(&x)
            .map(|(r, &dx)| T::one() + T::sum_products(&[(r.before + r.tail, [dx])]))
            .collect();
        let mut bond = vec![T::one(); f.len()];
        for i in (0..pivot).rev() {
            bond[i] = bond[i + 1] * gross[i + 1];
        }
        for i in pivot + 1..f.len() {
            bond[i] = bond[i - 1] / gross[i];
        }
        let d = |i: usize| {
            if i <= pivot {
                self.0[i].before
            } else {
                -self.0[i].tail
            }
        };
        let mut terms: Vec<_> = (0..f.len()).map(|i| (d(i), [bond[i], x[i]])).collect();
        let divisor = T::sum_products(&terms) + 1.;
        for ((coefficient, _), row) in terms.iter_mut().zip(&self.0) {
            *coefficient = row.grad * unit;
        }
        let change = T::sum_products(&terms) / divisor;
        if !g.is_empty() {
            // Differentiate the same ratio. Earlier payments acquire
            // gross[i] for i≤pivot, later payments its reciprocal for i>pivot.
            let slope = |i: usize, num: T, den: T, basis: T, sign: f64| {
                let row = self.0[i];
                let u = (row.before + row.tail) * adj * sign;
                T::sum_products(&[
                    (row.grad * scale, [basis, T::one()]),
                    (u, [num, T::one()]),
                    (-d(i) * adj, [change, basis]),
                    (-u, [change, den]),
                ])
            };
            let (mut num, mut den) = (T::zero(), T::zero());
            for i in 0..=pivot {
                g[i] = finite(slope(i, num, den, T::one(), 1.) * bond[i] / divisor)?;
                num = T::sum_products(&[
                    (w(1.), [num, gross[i]]),
                    (self.0[i].grad * unit, [x[i], T::one()]),
                ]);
                den = T::sum_products(&[(w(1.), [den, gross[i]]), (d(i), [x[i], T::one()])]);
            }
            let (mut num, mut den) = (T::zero(), T::zero());
            for i in (pivot + 1..f.len()).rev() {
                g[i] = finite(slope(i, num, den, bond[i], -1.) / gross[i] / divisor)?;
                num += T::sum_products(&[terms[i]]);
                den += T::sum_products(&[(d(i), [x[i], bond[i]])]);
            }
        }
        Ok(T::sum_products(&[(w(1.) / unit, [change])]))
    }

    fn new<T: Real>(f: &[T], taus: &[f64], net: Wide) -> Self {
        let one = Wide::from_f64(1.);
        let mut bond = one;
        let mut a = Wide::ZERO;
        let mut terms = Vec::with_capacity(f.len());
        for (&x, &tau) in f.iter().zip(taus).rev() {
            let tau = Wide::from_f64(tau);
            let gross = one + tau * x.val();
            let weight = bond * tau;
            a = a + weight;
            terms.push((tau / gross, weight, a));
            bond = bond * gross;
        }
        let s = net / a;
        let mut prefix = Wide::ZERO;
        terms.reverse();
        // Split u_i=τ_i/G_i by annuity before i and from i. Use the
        // form of A dS/dF_i that adds nonnegative terms for this sign.
        Self(
            terms
                .into_iter()
                .enumerate()
                .map(|(i, (u, weight, tail))| {
                    let k = u / a;
                    let h = if s.hi >= 0. {
                        one + tail * s
                    } else {
                        bond - prefix * s
                    };
                    let before = k * prefix;
                    let mut gap = tail - prefix;
                    if gap.is_zero() && T::needs_second_order() {
                        // Two balanced coupon sums can first differ in the
                        // quadratic excess. Cancel principal separately.
                        let (mut par, mut excess) = (Wide::ZERO, Wide::ZERO);
                        let mut p = Compound::new();
                        for j in (0..f.len()).rev() {
                            let w = if j < i { -taus[j] } else { taus[j] };
                            par = par + Wide::from_f64(w);
                            excess = excess + p.net * w;
                            p.add(f[j].val(), taus[j]);
                        }
                        gap = par + excess;
                    }
                    prefix = prefix + weight;
                    ParRow {
                        grad: k * h,
                        before,
                        tail: k * tail,
                        balance: k * gap,
                    }
                })
                .collect(),
        )
    }

    fn second(&self, i: usize, j: usize) -> Wide {
        let a = self.0[i.min(j)];
        let b = self.0[i.max(j)];
        if i == j {
            -a.grad * a.before * 2.
        } else {
            a.grad * b.tail - b.grad * a.before
        }
    }

    fn third(&self, i: usize, j: usize, k: usize) -> Wide {
        let mut indices = [i, j, k];
        indices.sort_unstable();
        let [i, j, k] = indices;
        let [a, b, c] = indices.map(|i| self.0[i]);
        if i == k {
            a.grad * a.before * a.before * 6.
        } else if i == j || j == k {
            -(self.second(i, k) * b.before + b.grad * a.before * c.tail) * 2.
        } else {
            self.second(i, k) * b.balance - b.grad * a.before * c.tail * 2.
        }
    }

    fn gradient<T: Real>(&self, f: &[T], i: usize, scale: f64) -> T {
        T::lift_jet2_fn(
            f,
            (self.0[i].grad * scale).to_f64(),
            |j| self.second(i, j) * scale,
            |j, k| self.third(i, j, k) * scale,
        )
    }
}
