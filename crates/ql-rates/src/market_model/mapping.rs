use super::{ForwardDynamics, MarketModelError, TenorCurve, accrual_factor, finite};
use ql_ad::Real;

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
    let r = from / to;
    let use_ratio = r.val().is_normal() && r.all_lanes_finite();
    move |v| if use_ratio { v * r } else { (v * from) / to }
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
            let g = self.swap_forward_gradient(start, end)?;
            let unit = scale(self.swap_rate(start, end)?, swap_displacement)?;
            let mut out = vec![T::zero(); factors];
            for i in start..end {
                let input = scale(self.forwards()[i], fd.map(|v| v[i]))?;
                let in_units = convert(input, unit);
                for (dst, &x) in out.iter_mut().zip(&root[i * factors..(i + 1) * factors]) {
                    *dst = g[i].mul_add(in_units(x), *dst);
                }
            }
            out.into_iter().map(finite).collect()
        })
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
            if span == 1 {
                for i in first..n {
                    let f = self.forwards()[i];
                    let (fu, su) = (scale(f, fd.map(|v| v[i]))?, scale(f, sd.map(|v| v[i]))?);
                    let r = i * k..(i + 1) * k;
                    if std::ptr::eq(units.0, units.1)
                        || (fu.val() == su.val() && !(fu - su).has_nonzero_derivative_lanes())
                    {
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
            let (mut dp, mut da) = (vec![T::zero(); k], vec![T::zero(); k]);
            let mut annuity = T::zero();
            let mut previous_unit = None;
            for i in (terminal..n).rev() {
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
                let in_units = convert(src, dst);
                let carry = convert(previous_unit.unwrap_or(dst), dst);
                previous_unit = Some(dst);
                for j in 0..k {
                    let x = in_units(root[i * k + j]);
                    // Differentiate A_i=A_next+τ P_next and both expressions for
                    // P_i: (1+τ F_i)P_next = 1+S_i A_i. Carry dP and dA in the
                    // current output rate units, with the terminal bond fixed.
                    let next_dp = carry(dp[j]);
                    da[j] = carry(da[j]) + next_dp * tau;
                    out[i * k + j] = finite(if inverse {
                        dp[j] = annuity.mul_add(x, s * da[j]);
                        (dp[j] - gross * next_dp) / weight
                    } else {
                        dp[j] = weight.mul_add(x, gross * next_dp);
                        (dp[j] - s * da[j]) / annuity
                    })?;
                }
            }
            // Interior rows use only rates of this particular swap; shocking a
            // later rate must not alter an earlier strip through a common bond unit.
            for i in (first..terminal).rev() {
                let end = i + span;
                let g = self.swap_forward_gradient(i, end)?;
                let s_unit = scale(self.swap_rate(i, end)?, sd.map(|v| v[i]))?;
                let dst = if inverse {
                    let fu = scale(self.forwards()[i], fd.map(|v| v[i]))?;
                    let apply = convert(s_unit, fu);
                    for z in 0..k {
                        out[i * k + z] = apply(root[i * k + z]);
                    }
                    fu
                } else {
                    s_unit
                };
                for j in i + usize::from(inverse)..end {
                    let apply = convert(scale(self.forwards()[j], fd.map(|v| v[j]))?, dst);
                    for z in 0..k {
                        let x = if inverse {
                            -out[j * k + z]
                        } else {
                            root[j * k + z]
                        };
                        out[i * k + z] = g[j].mul_add(apply(x), out[i * k + z]);
                    }
                }
                if inverse && g[i].val() <= 0.0 {
                    return Err(MarketModelError::Numerical);
                }
                for x in &mut out[i * k..(i + 1) * k] {
                    *x = finite(if inverse { *x / g[i] } else { *x })?;
                }
            }
            Ok(out)
        })
    }
}
