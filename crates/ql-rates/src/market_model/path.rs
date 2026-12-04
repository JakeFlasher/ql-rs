use super::{ForwardScheme, ForwardStep, MarketModelError, TenorCurve, finite, positive};
use ql_ad::Real;

/// A single path on a discrete tenor. Rates fix at `rate_times[i]` and pay at
/// `rate_times[i+1]`; the financial accrual need not equal their time difference.
#[derive(Clone, Debug)]
pub struct MarketModelPath<'a, T: Real> {
    rate_times: &'a [f64],
    accruals: &'a [f64],
    initial_discount: T,
    curve: TenorCurve<T>,
    time: f64,
    bond: usize,
    // Initial value of the self-financing numeraire divided by current bond holdings.
    unit_pv: T,
}

impl<'a, T: Real> MarketModelPath<'a, T> {
    /// `discount_to_first` is P(0,T₀), not P(0,Tₙ).
    pub fn new(
        rate_times: &'a [f64],
        accruals: &'a [f64],
        forwards: &[T],
        discount_to_first: T,
    ) -> Result<Self, MarketModelError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if rate_times.len().checked_sub(1) != Some(accruals.len()) || accruals.is_empty() {
                return Err(MarketModelError::Shape);
            }
            if rate_times.iter().any(|t| !t.is_finite() || *t < 0.0)
                || rate_times.windows(2).any(|p| p[0] >= p[1])
                || !discount_to_first.all_lanes_finite()
                || discount_to_first.val() <= 0.0
                || (rate_times[0] == 0.0
                    && (discount_to_first.val() != 1.0
                        || discount_to_first.has_nonzero_derivative_lanes()))
            {
                return Err(MarketModelError::Domain);
            }
            Ok(Self {
                rate_times,
                accruals,
                initial_discount: discount_to_first,
                curve: TenorCurve::from_forwards(accruals, forwards)?,
                time: 0.0,
                bond: 0,
                unit_pv: discount_to_first,
            })
        })
    }

    pub fn time(&self) -> f64 {
        self.time
    }
    pub fn accruals(&self) -> &[f64] {
        self.accruals
    }
    pub fn rate_times(&self) -> &[f64] {
        self.rate_times
    }

    /// The entries whose reset dates have passed are recorded fixings.
    pub fn forwards(&self) -> &[T] {
        self.curve.forwards()
    }

    /// Roll into this step's bond at the old observation, then evolve. A step
    /// may end on, but must not cross, a live fixing. Its covariance root
    /// must already be integrated over this interval. Errors leave the path unchanged.
    pub fn advance(
        &mut self,
        end: f64,
        step: &ForwardStep<T>,
        normals: &[f64],
        scheme: ForwardScheme,
    ) -> Result<(), MarketModelError> {
        self.transition(
            end,
            step.accruals(),
            step.first_alive(),
            step.numeraire(),
            |curve| step.advance(curve.forwards(), normals, scheme),
        )
    }

    /// Advance with a terminal-bond backward-sweep or midpoint drift scheme.
    pub fn advance_terminal(
        &mut self,
        end: f64,
        step: &ForwardStep<T>,
        normals: &[f64],
        scheme: super::TerminalForwardScheme,
    ) -> Result<(), MarketModelError> {
        self.transition(
            end,
            step.accruals(),
            step.first_alive(),
            step.numeraire(),
            |curve| step.advance_terminal(curve.forwards(), normals, scheme),
        )
    }

    /// Simultaneous geometric-midpoint drift under the step's chosen bond measure.
    pub fn advance_balland(
        &mut self,
        end: f64,
        step: &ForwardStep<T>,
        normals: &[f64],
    ) -> Result<(), MarketModelError> {
        self.transition(
            end,
            step.accruals(),
            step.first_alive(),
            step.numeraire(),
            |curve| step.advance_balland(curve.forwards(), normals),
        )
    }

    /// Evolve the live co-terminal swap rates instead of the LIBOR forwards.
    /// Previously observed forward fixings are historical cashflow inputs;
    /// they are *not* implicit forwards backed out of frozen old swap rates.
    pub fn advance_coterminal(
        &mut self,
        end: f64,
        step: &super::CoterminalStep<T>,
        normals: &[f64],
        scheme: ForwardScheme,
    ) -> Result<(), MarketModelError> {
        if step.span() < self.accruals.len().saturating_sub(step.first_alive()) {
            return Err(MarketModelError::Index);
        }
        self.advance_swap_rates(end, step, normals, scheme)
    }

    /// Evolve a fixed-span swap strip and record only the forwards newly fixed
    /// on this path. Payments from earlier resets keep their original fixings.
    pub fn advance_swap_rates(
        &mut self,
        end: f64,
        step: &super::SwapRateStep<T>,
        normals: &[f64],
        scheme: ForwardScheme,
    ) -> Result<(), MarketModelError> {
        let first = step.first_alive();
        self.transition(end, step.accruals(), first, step.numeraire(), |curve| {
            if step.span() == 1 {
                return step.advance(curve.forwards(), normals, scheme);
            }
            let mut swaps = vec![T::zero(); first];
            swaps.extend(curve.constant_maturity_swap_rates(first, step.span())?);
            let evolved = step.advance(&swaps, normals, scheme)?;
            let live = TenorCurve::from_constant_maturity(
                &curve.accruals()[first..],
                &evolved[first..],
                step.span(),
            )?;
            let mut forwards = curve.forwards()[..first].to_vec();
            forwards.extend_from_slice(live.forwards());
            Ok(forwards)
        })
    }

    fn transition(
        &mut self,
        end: f64,
        accruals: &[f64],
        first: usize,
        next: usize,
        evolve: impl FnOnce(&TenorCurve<T>) -> Result<Vec<T>, MarketModelError>,
    ) -> Result<(), MarketModelError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if accruals != self.accruals {
                return Err(MarketModelError::Shape);
            }
            let alive = self.rate_times.partition_point(|t| *t <= self.time);
            if !end.is_finite() || end <= self.time {
                return Err(MarketModelError::Domain);
            }
            if alive >= self.accruals.len() || end > self.rate_times[alive] || first != alive {
                return Err(MarketModelError::Index);
            }
            let unit_pv = positive(self.unit_pv * self.curve.discount_ratio(next, self.bond)?)?;
            let f = evolve(&self.curve)?;
            let curve = TenorCurve::from_forwards(self.accruals, &f)?;
            self.curve = curve;
            self.unit_pv = unit_pv;
            self.bond = next;
            self.time = end;
            Ok(())
        })
    }

    fn live(&self, bond: usize) -> Result<(), MarketModelError> {
        match self.rate_times.get(bond) {
            Some(&t) if t >= self.time => Ok(()),
            _ => Err(MarketModelError::Index),
        }
    }

    /// Time-zero path contribution of an amount known now and paid at a tenor
    /// date. Average under the measures used by the steps to obtain a price.
    pub fn cashflow_pv(&self, payment: usize, amount: T) -> Result<T, MarketModelError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            self.live(payment)?;
            if !amount.all_lanes_finite() {
                return Err(MarketModelError::Domain);
            }
            let bond_pv = self.unit_pv * self.curve.discount_ratio(payment, self.bond)?;
            finite(amount * positive(bond_pv)?)
        })
    }

    /// As [`Self::cashflow_pv`], log-linearly interpolating between the two
    /// adjacent **live** tenor bonds. There is no extrapolation: between the
    /// observation and the first live maturity an additional short bond is needed.
    pub fn cashflow_pv_at(&self, payment_time: f64, amount: T) -> Result<T, MarketModelError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if !payment_time.is_finite() || payment_time < self.time || !amount.all_lanes_finite() {
                return Err(MarketModelError::Domain);
            }
            let hi = self.rate_times.partition_point(|t| *t < payment_time);
            if self.rate_times.get(hi) == Some(&payment_time) {
                return self.cashflow_pv(hi, amount);
            }
            if hi == 0 || hi == self.rate_times.len() {
                return Err(MarketModelError::Index);
            }
            let lo = hi - 1;
            self.live(lo)?;
            let width = self.rate_times[hi] - self.rate_times[lo];
            let w = (payment_time - self.rate_times[lo]) / width;
            let f = self.forwards()[lo];
            let x = f * self.accruals[lo];
            let log_gross = if x.val() > -0.5 {
                x.ln_1p()
            } else {
                super::accrual_factor(f, self.accruals[lo]).ln()
            };
            // Use the nearer endpoint; its discount correction stays small.
            let (anchor, distance) = if w <= 0.5 {
                (lo, -w)
            } else {
                (hi, (self.rate_times[hi] - payment_time) / width)
            };
            let bond_pv = self.cashflow_pv(anchor, T::one())? * (log_gross * distance).exp();
            finite(amount * positive(bond_pv)?)
        })
    }

    /// Schlögl simple-interest interpolation: the off-grid bond, in units of
    /// the next tenor bond, is affine in the intervening forward. It uses
    /// that rate's recorded fixing after reset, and deterministic accrual for
    /// the initial stub. Unlike log-discount interpolation this specifies the
    /// short bond even between the observation and the next maturity.
    pub fn simple_interest_cashflow_pv_at(
        &self,
        payment_time: f64,
        amount: T,
    ) -> Result<T, MarketModelError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if !payment_time.is_finite() || payment_time < self.time || !amount.all_lanes_finite() {
                return Err(MarketModelError::Domain);
            }
            let hi = self.rate_times.partition_point(|t| *t < payment_time);
            let right = *self.rate_times.get(hi).ok_or(MarketModelError::Index)?;
            if right == payment_time {
                return self.cashflow_pv(hi, amount);
            }
            let left = if hi == 0 {
                0.0
            } else {
                self.rate_times[hi - 1]
            };
            let width = right - left;
            let elapsed = (payment_time - left) / width;
            let remaining = (right - payment_time) / width;
            let hi_pv = self.cashflow_pv(hi, T::one())?;
            let bond_pv = if hi == 0 {
                // The time-zero cash and T₀ bond are the two initial stub anchors.
                hi_pv * elapsed + (hi_pv / self.initial_discount) * remaining
            } else {
                let f = self.forwards()[hi - 1];
                let tau = self.accruals[hi - 1];
                let gross = super::accrual_factor(f, tau);
                let factor = if gross.val() < 0.5 {
                    gross * remaining + elapsed
                } else {
                    (f * tau).mul_add(T::from_f64(remaining), T::one())
                };
                hi_pv * factor
            };
            finite(amount * positive(bond_pv)?)
        })
    }

    /// Par rate of a live single-curve swap, indices [start,end).
    pub fn swap_rate(&self, start: usize, end: usize) -> Result<T, MarketModelError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            self.live(start)?;
            self.curve.swap_rate(start, end)
        })
    }

    /// Path contribution of unit fixed coupons for the same swap (no principal).
    pub fn annuity_pv(&self, start: usize, end: usize) -> Result<T, MarketModelError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            self.live(start)?;
            positive(self.unit_pv * self.curve.annuity(start, end, self.bond)?)
        })
    }
}
