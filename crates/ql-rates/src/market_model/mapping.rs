use super::evolution::{FactorSum, forward_lanes};
use super::{ForwardDynamics, MarketModelError, TenorCurve, accrual_factor, finite};
use ql_ad::{Real, ScaledJetCoeff};
use ql_math::scaled_math::mul_ratio;

type Result<T> = std::result::Result<T, MarketModelError>;

pub(super) fn check_root<T: Real>(n: usize, k: usize, root: &[T]) -> Result<()> {
    if k == 0 || n.checked_mul(k) != Some(root.len()) {
        Err(MarketModelError::Shape)
    } else if root.iter().any(|x| !x.all_lanes_finite()) {
        Err(MarketModelError::Domain)
    } else {
        Ok(())
    }
}

pub(super) fn shifts<T: Real>(units: &ForwardDynamics<T>, n: usize) -> Result<Option<&[T]>> {
    match units {
        ForwardDynamics::Normal => Ok(None),
        ForwardDynamics::DisplacedLognormal(d) if d.len() != n => Err(MarketModelError::Shape),
        ForwardDynamics::DisplacedLognormal(d) if d.iter().any(|s| !s.all_lanes_finite()) => {
            Err(MarketModelError::Domain)
        }
        ForwardDynamics::DisplacedLognormal(d) => Ok(Some(d)),
    }
}

pub(super) fn scale<T: Real>(rate: T, displacement: Option<T>) -> Result<T> {
    let Some(d) = displacement else {
        return Ok(T::one());
    };
    let x = rate + d;
    if x.val() > 0.0 && x.all_lanes_finite() {
        Ok(x)
    } else {
        Err(MarketModelError::Domain)
    }
}

// Prefer the relative scale: an absolute shock may underflow even if both
// the supplied and requested loadings are ordinary. If the ratio itself
// is unrepresentable, convert the actual shock, not a unit-sized shock.
pub(super) fn convert<T: Real>(from: T, to: T) -> impl Fn(T) -> T {
    let active = from.has_nonzero_derivative_lanes() || to.has_nonzero_derivative_lanes();
    let ratio = if active && (extreme(from) || extreme(to)) {
        None
    } else {
        let q = from / to;
        (q.val().is_normal() && q.all_lanes_finite()).then_some(q)
    };
    move |v| ratio.map_or_else(|| mul_ratio(v, from, to), |r| v * r)
}

impl<T: Real> TenorCurve<T> {
    /// Local factor loading of one par swap from an N×factors row-major
    /// forward root. Normal coordinates are absolute; displaced lognormal
    /// coordinates are relative to the shifted level. The output is absolute
    /// for `None`, relative to S+d for `Some(d)`.
    pub fn swap_factor_root(
        &self,
        start: usize,
        end: usize,
        factors: usize,
        root: &[T],
        forward_units: &ForwardDynamics<T>,
        swap_displacement: Option<T>,
    ) -> Result<Vec<T>> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let n = self.forwards().len();
            check_root(n, factors, root)?;
            let fd = shifts(forward_units, n)?;
            let mut out = vec![T::zero(); factors];
            self.map_strip(start..end, root, fd, swap_displacement, &mut out, None)?;
            Ok(out)
        })
    }

    // A direct Jacobian product for a single swap, or a triangular solve
    // against later forward rows that have already been recovered.
    fn map_strip(
        &self,
        r: std::ops::Range<usize>,
        root: &[T],
        fd: Option<&[T]>,
        sd: Option<T>,
        row: &mut [T],
        later: Option<&[T]>,
    ) -> Result<()> {
        let k = row.len();
        let start = r.start;
        let (s, a, mut c) = self.swap_coefficients(start, r.end, true)?;
        let s_unit = scale(s, sd)?;
        let unit = |i: usize| scale(self.forwards()[i], fd.map(|v| v[i]));
        let (dst, pivot) = if later.is_some() {
            if c[0].val() <= 0. {
                return Err(MarketModelError::Numerical);
            }
            (unit(start)?, std::mem::replace(&mut c[0], a))
        } else {
            (s_unit, a)
        };
        let source = |j: usize, z: usize| match later {
            Some(tail) if j > 0 => -tail[(j - 1) * k + z],
            _ => root[(start + j) * k + z],
        };
        let source_unit = |j| {
            if j == 0 && later.is_some() {
                Ok(s_unit)
            } else {
                unit(start + j)
            }
        };
        let mut wide = extreme(dst) || extreme(pivot) || a.val() != 1.;
        let mut active = false;
        row.fill(T::zero());
        for (j, &g) in c.iter().enumerate() {
            let u = source_unit(j)?;
            if wide || extreme(g) || extreme(u) {
                wide = true;
                continue;
            }
            let apply = convert(u, dst);
            for (z, v) in row.iter_mut().enumerate() {
                let raw = source(j, z);
                let x = apply(raw);
                let next = g.mul_add(x, *v);
                active |= forward_lanes(g) || forward_lanes(x);
                wide |= lost(next, v.val().abs()) || (raw.val() != 0. && !x.val().is_normal());
                *v = next;
            }
        }
        if wide || active {
            // Sum in the original quote units. Combining the common divisor
            // and output rate unit before rounding avoids overflow in either.
            let scale = ScaledJetCoeff::from_f64(1.) / dst.val() / pivot.val();
            let mut terms = Vec::with_capacity(c.len());
            for (j, &g) in c.iter().enumerate() {
                terms.push((scale, [g, source_unit(j)?, T::zero()]));
            }
            for (z, v) in row.iter_mut().enumerate() {
                for (j, (_, term)) in terms.iter_mut().enumerate() {
                    term[2] = source(j, z);
                }
                let exact = with_denominator_risk(
                    with_denominator_risk(T::sum_products(&terms), dst),
                    pivot,
                );
                *v = finite(if wide {
                    exact
                } else {
                    (exact - exact.val()) + v.val() / pivot.val()
                })?;
            }
        } else if later.is_some() {
            for v in row.iter_mut() {
                *v = finite(*v / pivot)?;
            }
        }
        Ok(())
    }

    /// Map an N×factors forward root to co-terminal swap rates at this curve
    /// state, preserving the input's time units. Rows before first_alive are
    /// zero. Freezing this map over a future interval is an approximation.
    pub fn coterminal_factor_root(
        &self,
        first_alive: usize,
        factors: usize,
        forward_root: &[T],
        forward_units: &ForwardDynamics<T>,
        swap_units: &ForwardDynamics<T>,
    ) -> Result<Vec<T>> {
        self.constant_maturity_factor_root(
            first_alive,
            usize::MAX,
            factors,
            forward_root,
            forward_units,
            swap_units,
        )
    }

    /// Inverse of [`Self::coterminal_factor_root`] on the live rows.
    pub fn forward_factor_root(
        &self,
        first_alive: usize,
        factors: usize,
        swap_root: &[T],
        swap_units: &ForwardDynamics<T>,
        forward_units: &ForwardDynamics<T>,
    ) -> Result<Vec<T>> {
        self.constant_maturity_to_forward_factor_root(
            first_alive,
            usize::MAX,
            factors,
            swap_root,
            swap_units,
            forward_units,
        )
    }

    /// Map forward loadings into par swaps paying over at most `span` periods.
    /// The row-major input and output both have N×factors entries.
    pub fn constant_maturity_factor_root(
        &self,
        first_alive: usize,
        span: usize,
        factors: usize,
        forward_root: &[T],
        forward_units: &ForwardDynamics<T>,
        swap_units: &ForwardDynamics<T>,
    ) -> Result<Vec<T>> {
        self.map_swaps(
            first_alive,
            span,
            factors,
            forward_root,
            (forward_units, swap_units),
            false,
        )
    }

    /// Inverse of [`Self::constant_maturity_factor_root`] on the live rows,
    /// using the local swap Jacobian's triangular band.
    pub fn constant_maturity_to_forward_factor_root(
        &self,
        first_alive: usize,
        span: usize,
        factors: usize,
        swap_root: &[T],
        swap_units: &ForwardDynamics<T>,
        forward_units: &ForwardDynamics<T>,
    ) -> Result<Vec<T>> {
        self.map_swaps(
            first_alive,
            span,
            factors,
            swap_root,
            (forward_units, swap_units),
            true,
        )
    }

    fn map_swaps(
        &self,
        first: usize,
        span: usize,
        k: usize,
        root: &[T],
        units: (&ForwardDynamics<T>, &ForwardDynamics<T>),
        inverse: bool,
    ) -> Result<Vec<T>> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let n = self.forwards().len();
            if span == 0 || first >= n {
                return Err(MarketModelError::Index);
            }
            check_root(n, k, root)?;
            let fd = shifts(units.0, n)?;
            let sd = shifts(units.1, n)?;
            let mut out = vec![T::zero(); root.len()];
            if span == 1 || first + 1 == n {
                for i in first..n {
                    let f = self.forwards()[i];
                    let (fu, su) = (scale(f, fd.map(|v| v[i]))?, scale(f, sd.map(|v| v[i]))?);
                    let r = i * k..(i + 1) * k;
                    if std::ptr::eq(units.0, units.1) || fu.same_value_and_risk(&su) {
                        out[r.clone()].copy_from_slice(&root[r]);
                    } else {
                        let apply = if inverse {
                            convert(su, fu)
                        } else {
                            convert(fu, su)
                        };
                        for (dst, &v) in out[r.clone()].iter_mut().zip(&root[r]) {
                            *dst = finite(apply(v))?;
                        }
                    }
                }
                return Ok(out);
            }

            let terminal = first.max(n.saturating_sub(span));
            let swaps = self.coterminal_swap_rates(terminal)?;
            let (mut dp, mut da) = (
                vec![FactorSum::<T>::default(); k],
                vec![FactorSum::<T>::default(); k],
            );
            let mut annuity = T::zero();
            let mut previous_unit = None;
            let mut strips = terminal;
            'live: for i in (terminal..n).rev() {
                let f = self.forwards()[i];
                let s = swaps[i - terminal];
                let tau = self.accruals()[i];
                let gross = accrual_factor(f, tau);
                let weight = self.discount_ratio(i + 1, n)? * tau;
                annuity += weight;
                let f_unit = scale(f, fd.map(|v| v[i]))?;
                let s_unit = scale(s, sd.map(|v| v[i]))?;
                let (src, dst) = if inverse {
                    (s_unit, f_unit)
                } else {
                    (f_unit, s_unit)
                };
                if extreme(src) || extreme(dst) || extreme(weight) || extreme(annuity) {
                    strips = i + 1;
                    break;
                }
                let in_units = convert(src, dst);
                let carry = convert(previous_unit.unwrap_or(dst), dst);
                previous_unit = Some(dst);
                for j in 0..k {
                    let x = in_units(root[i * k + j]);
                    // Differentiate A_i=A_next+τ P_next and both expressions for
                    // P_i: (1+τ F_i)P_next = 1+S_i A_i. Carry dP and dA in the
                    // current output rate units, with the terminal bond fixed.
                    let next_dp = dp[j].map(&carry);
                    let mut ann = da[j].map(&carry);
                    let increment = next_dp.map(|v| v * tau);
                    ann.add_lanes(increment, ann.value + increment.value);
                    da[j] = ann;
                    let propagated = next_dp.map(|v| gross * v);
                    let par = ann.map(|v| s * v);
                    let (u, mut base, offset, den) = if inverse {
                        (annuity, par, propagated, weight)
                    } else {
                        (weight, propagated, par, annuity)
                    };
                    let prior = base.value;
                    let rounded = u.mul_add(x, prior);
                    if forward_lanes(u) || forward_lanes(x) || forward_lanes(prior) {
                        base.add_lanes(
                            FactorSum {
                                value: u * x,
                                low: T::zero(),
                            },
                            rounded,
                        );
                    } else {
                        base.value = rounded;
                    }
                    dp[j] = base;
                    let net = base.projected() - offset.projected();
                    let product = u.val() * x.val();
                    if (root[i * k + j].val() != 0.
                        && (!x.val().is_normal() || !product.is_normal()))
                        || lost(base.value, prior.val().abs())
                        || lost(net, offset.value.val().abs())
                    {
                        // Unscaled dP and dA need not fit even when every
                        // desired loading does. Use the local strip formula.
                        strips = i + 1;
                        break 'live;
                    }
                    out[i * k + j] = finite(if i + 1 == n { x } else { net / den })?;
                }
            }
            // On a flat co-terminal suffix, differentiate the bootstrap
            // in the original quotes. dF_i = dS_i + B_i (dS_i - dS_next).
            // Rounding a converted later forward before subtracting can
            // manufacture a large residual when B_i is large.
            if inverse && strips > terminal {
                let one = ScaledJetCoeff::from_f64(1.);
                let f = self.forwards()[n - 1];
                let (mut bond, mut tail) = (one, ScaledJetCoeff::ZERO);
                for i in (terminal..n).rev() {
                    let r = self.forwards()[i];
                    if r.has_nonzero_derivative_lanes()
                        || r.val() != f.val()
                        || swaps[i - terminal].val() != f.val()
                    {
                        break;
                    }
                    let weight = bond * self.accruals()[i];
                    if i < strips {
                        let j = (i + 1).min(n - 1);
                        let dst = scale(f, fd.map(|v| v[i]))?;
                        let src = scale(f, sd.map(|v| v[i]))?;
                        let next = scale(f, sd.map(|v| v[j]))?;
                        let unit = one / dst.val();
                        let b = unit * tail / weight;
                        for z in 0..k {
                            let x = [root[i * k + z], src];
                            let y = [root[j * k + z], next];
                            let value = T::sum_products(&[(unit, x), (b, x), (-b, y)]);
                            out[i * k + z] = finite(with_denominator_risk(value, dst))?;
                        }
                        strips = i;
                    }
                    tail = tail + weight;
                    bond = bond + weight * f.val();
                }
            }

            // Only cash within each interior swap may contribute to its risk.
            for i in (first..strips).rev() {
                let (head, tail) = out.split_at_mut((i + 1) * k);
                self.map_strip(
                    i..i.saturating_add(span).min(n),
                    root,
                    fd,
                    sd.map(|v| v[i]),
                    &mut head[i * k..],
                    inverse.then_some(tail),
                )?;
            }
            Ok(out)
        })
    }
}

// The wide scale already divides by the level. Apply the derivative to
// the actual loading because a unit reciprocal may have infinite curvature.
fn with_denominator_risk<T: Real>(value: T, d: T) -> T {
    if d.has_nonzero_derivative_lanes() {
        mul_ratio(value, T::from_f64(d.val()), d)
    } else {
        value
    }
}

fn extreme<T: Real>(unit: T) -> bool {
    !(1e-60..=1e60).contains(&unit.val().abs())
}

fn lost<T: Real>(x: T, previous: f64) -> bool {
    super::curve::cancelled(x, previous) || !x.all_lanes_finite()
}

// Transform both pieces of a forward-mode sensitivity as rate units
// change. The normal scalar and tape path keeps its original fused value.
impl<T: Real> FactorSum<T> {
    fn projected(&self) -> T {
        if self.low.has_nonzero_derivative_lanes() {
            self.value + self.low
        } else {
            self.value
        }
    }
    fn map(self, f: impl Fn(T) -> T) -> Self {
        Self {
            value: f(self.value),
            low: if self.low.has_nonzero_derivative_lanes() {
                f(self.low)
            } else {
                T::zero()
            },
        }
    }
    fn add_lanes(&mut self, other: Self, rounded: T) {
        if forward_lanes(self.value)
            || forward_lanes(other.value)
            || other.low.has_nonzero_derivative_lanes()
        {
            self.add(other.value);
            self.low += other.low;
            self.low = self.low - self.low.val();
            self.value = (self.value - self.value.val()) + rounded.val();
        } else {
            self.value = rounded;
        }
    }
}
