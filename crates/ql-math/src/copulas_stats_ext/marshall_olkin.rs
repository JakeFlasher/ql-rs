//! Mixed common-shock law. C is continuous on u^a=v^b, but its
//! ordinary conditional has a jump there: an a.e. density misses this mass.
use super::{MarshallOlkinCopula, check_param_range, check_unit_prob, clamp_prob_closed};
use crate::{
    MathError,
    copula_ev::{Mode, decay, independent, loss, marker as barrier, wide_log1p},
    scaled_math::{scaled_exp as dd_exp_coeff, scaled_exp_m1, scaled_ln as dd_log_coeff},
};
use ql_ad::{Real, ScaledJetCoeff as W};
use std::cmp::Ordering;
fn w(x: f64) -> W {
    W::from_f64(x)
}
fn neglog(p: f64, upper: bool) -> W {
    if upper {
        -wide_log1p(w(-p))
    } else {
        -dd_log_coeff(w(p))
    }
}

/// The singular conditional location (rounded *up* onto the probability
/// grid) and the true one-sided CDF levels at the mathematical atom.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct MarshallOlkinAtom {
    pub location: f64,
    pub left: f64,
    pub right: f64,
    pub mass: f64,
}
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum MarshallOlkinBranch {
    Independent,
    Below,
    Atom,
    Above,
}
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct MarshallOlkinQuantile {
    pub value: f64,
    pub branch: MarshallOlkinBranch,
}
/// A draw of survival marks; logs remain meaningful if a mark rounds to zero.
/// Both flags set means the shared mark won in both coordinates, not merely
/// that two reported numbers happen to compare equal.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct MarshallOlkinDraw {
    pub u: f64,
    pub v: f64,
    pub log_u: f64,
    pub log_v: f64,
    pub common_drives: [bool; 2],
}

// A binary rational rescaled to odd numerator / 2^k. For an upper marginal
// a very large exact numerator is left out of the optional equality proof.
fn rational(p: f64, upper: bool) -> Option<(u128, u32)> {
    let b = p.to_bits();
    let e = ((b >> 52) & 2047) as i32;
    let mut m = b & ((1_u64 << 52) - 1);
    if e != 0 {
        m |= 1_u64 << 52;
    }
    let z = m.trailing_zeros();
    let k = (1075 - e.max(1) - z as i32) as u32;
    let m = u128::from(m >> z);
    if upper {
        (k < 128).then(|| ((1u128 << k) - m, k))
    } else {
        Some((m, k))
    }
}
fn int_root(n: u128, k: u32) -> Option<u128> {
    if k == 1 || n == 1 {
        return Some(n);
    }
    if k > 128 - n.leading_zeros() {
        return None;
    }
    let (mut l, mut r) = (1, 1u128 << (128 - n.leading_zeros()).div_ceil(k));
    while l <= r {
        let m = l + (r - l) / 2;
        match m.checked_pow(k).map(|p| p.cmp(&n)) {
            Some(Ordering::Equal) => return Some(m),
            Some(Ordering::Less) => l = m + 1,
            _ => r = m - 1,
        }
    }
    None
}
// The two logarithms are exact multiples i,j of the same logarithm if
// their reduced odd numerators are matching powers of the same integer.
fn log_multiplicities(p: f64, q: f64, upper: bool) -> Option<(f64, f64)> {
    let (m, i) = rational(p, upper)?;
    let (n, j) = rational(q, upper)?;
    let (mut x, mut y) = (i, j);
    while y != 0 {
        (x, y) = (y, x % y);
    }
    (int_root(m, i / x)? == int_root(n, j / x)?).then_some((f64::from(i), f64::from(j)))
}
fn exact_power(p: f64, q: f64, a: W, b: W, upper: bool) -> bool {
    if p == q {
        return (a - b).is_zero();
    }
    log_multiplicities(p, q, upper).is_some_and(|(i, j)| (a * i - b * j).is_zero())
}
fn sign(x: W) -> Ordering {
    if x.hi > 0. {
        Ordering::Greater
    } else if x.hi < 0. {
        Ordering::Less
    } else {
        Ordering::Equal
    }
}
fn scale(x: W) -> i64 {
    if x.is_zero() { i64::MIN / 2 } else { x.exp2 }
}
fn resolved(d: W, e: i64) -> Option<Ordering> {
    if e == i64::MIN / 2 {
        Some(Ordering::Equal)
    } else if !d.is_zero() && d.exp2 + 96 >= e {
        Some(sign(d))
    } else {
        None
    }
}
fn log_ratio(p: f64, q: f64) -> W {
    let r = (w(p) - w(q)) / q;
    if r.to_f64().abs() < 0.125 {
        wide_log1p(r)
    } else {
        dd_log_coeff(w(p) / w(q))
    }
}
fn local_terms(p: f64, q: f64, a: W, b: W, upper: bool, x: W) -> (W, W) {
    local_terms_with_difference(p, q, a, b, a - b, upper, x)
}
fn local_terms_with_difference(
    p: f64,
    q: f64,
    a: W,
    b: W,
    difference: W,
    upper: bool,
    x: W,
) -> (W, W) {
    let u = if upper { w(1.) - w(p) } else { w(p) };
    let inc = if upper {
        (w(p) - w(q)) / u
    } else {
        (w(q) - w(p)) / u
    };
    if inc.to_f64().abs() < 0.125 {
        (difference * x, b * wide_log1p(inc))
    } else {
        (a * x, -b * neglog(q, upper))
    }
}
// A close difference of two near-unit logarithms can be smaller than
// the error of either log. Sum *differences* of their positive series.
fn near_one_gap(p: f64, q: f64, a: W, b: W, upper: bool) -> Option<W> {
    let x = if upper { w(p) } else { w(1.) - w(p) };
    let y = if upper { w(q) } else { w(1.) - w(q) };
    if x.to_f64().max(y.to_f64()) > 0.125 {
        return None;
    }
    let (mut u, mut v) = (a * x, b * y);
    let mut sum = W::ZERO;
    let mut err = i64::MIN / 2;
    for i in 1..=64 {
        let z = (u - v) / f64::from(i);
        sum = sum + z;
        err = err.max(scale(z));
        u = u * x;
        v = v * y;
        let tail = scale(u).max(scale(v)) + 2;
        if scale(sum) > tail + 55 && scale(sum) + 96 > err {
            return Some(sum);
        }
    }
    None
}
fn integer_power(p: f64, q: f64, a: W, b: W, upper: bool) -> Option<Ordering> {
    let n = (a / b).to_f64();
    if n.fract() != 0. || !(1. ..=16.).contains(&n) || !(b * n - a).is_zero() {
        return None;
    }
    let (x, y) = if upper {
        (w(1.) - w(p), w(1.) - w(q))
    } else {
        (w(p), w(q))
    };
    let mut k = n as u32;
    let (mut v, mut b) = (w(1.), x);
    while k > 0 {
        if k & 1 != 0 {
            v = v * b;
        }
        b = b * b;
        k >>= 1;
    }
    resolved(y - v, scale(y).max(scale(v)))
}
// Compare a(−log u) and b(−log v). Never compare already rounded powers.
fn order(p: f64, q: f64, a: W, b: W, upper: bool, x: f64, y: f64) -> Result<Ordering, MathError> {
    if p == q {
        return Ok(sign(a - b));
    }
    if a == b {
        return Ok(if a.is_zero() {
            Ordering::Equal
        } else if upper {
            p.total_cmp(&q)
        } else {
            q.total_cmp(&p)
        });
    }
    if a.is_zero() {
        return Ok(Ordering::Less);
    }
    if b.is_zero() {
        return Ok(Ordering::Greater);
    }
    let l = a * x;
    let r = b * y;
    let d = l - r;
    if !d.is_zero() && d.exp2 + 43 > scale(l).max(scale(r)) {
        return Ok(sign(d));
    }
    let (l, r) = local_terms(p, q, a, b, upper, neglog(p, upper));
    let d = l + r;
    if let Some(side) = resolved(d, scale(l).max(scale(r))) {
        return Ok(side);
    }
    if exact_power(p, q, a, b, upper) {
        return Ok(Ordering::Equal);
    }
    near_one_gap(p, q, a, b, upper)
        .map(sign)
        .or_else(|| integer_power(p, q, a, b, upper))
        .or_else(|| integer_power(q, p, b, a, upper).map(Ordering::reverse))
        .ok_or(MathError::Singular)
}
// log H(v|u)−log v on the lower branch. Center the removable linear
// cancellation near x=1 instead of erasing a below-subnormal displacement.
fn left_shift(u: f64, a: W, x: W) -> Result<W, MathError> {
    let ka = w(1.) - a;
    let (l, r) = if a.to_f64() < 0.001 {
        let mut p = w(1.) / 14.;
        for n in (2..14).rev() {
            p = w(1.) / n as f64 + a * p;
        }
        (a * (x - w(1.)), -a * a * p)
    } else {
        (a * x, dd_log_coeff(ka))
    };
    let d = l + r;
    if resolved(d, scale(l).max(scale(r))).is_some() {
        return Ok(d);
    }
    let k = ka.to_f64();
    if k > 0. && k < 1. && (ka - w(k)).is_zero() && exact_power(u, k, a, w(1.), false) {
        Ok(W::ZERO)
    } else {
        Err(MathError::Singular)
    }
}
fn same<T: Real>(x: T, y: T) -> bool {
    x.val() == y.val()
        && ((!x.has_nonzero_derivative_lanes() && !y.has_nonzero_derivative_lanes())
            || x.shares_recorded_node(&y))
}
fn unit(x: f64) -> Result<(), MathError> {
    check_param_range(x, 0., 1.)
}

impl<T: Real> MarshallOlkinCopula<T> {
    /// A finite parameter above 1 keeps the legacy QuantLib expression, which
    /// is not a probability law. `try_cdf` requires two actual shock fractions.
    pub fn cdf(&self, u: T, v: T) -> T {
        if self.a1.val() > 1. || self.a2.val() > 1. {
            if [self.a1, self.a2]
                .iter()
                .any(|a| !a.all_lanes_finite() || a.val() < 0.)
            {
                return T::from_f64(f64::NAN);
            }
            let (Some(u), Some(v)) = (clamp_prob_closed(u), clamp_prob_closed(v)) else {
                return T::from_f64(f64::NAN);
            };
            if u.val() == 0. || v.val() == 0. {
                return T::zero();
            }
            return (v * u.pow(T::one() - self.a1)).min_val(u * v.pow(T::one() - self.a2));
        }
        self.eval(u, v, Mode::Joint, false)
            .unwrap_or_else(|_| T::from_f64(f64::NAN))
    }
    /// Checks the unit-square parameter domain and refuses a non-finite
    /// forward jet or an unproved transverse derivative at the singular curve.
    pub fn try_cdf(&self, u: T, v: T) -> Result<T, MathError> {
        ql_ad::TapeScope::rollback_on_err(|| self.eval(u, v, Mode::Joint, true))
    }
    /// Right-continuous P(V≤v | U=u), defined for interior conditioning marks.
    pub fn conditional_cdf_v_given_u(&self, u: T, v: T) -> T {
        self.eval(u, v, Mode::Conditional, false)
            .unwrap_or_else(|_| T::from_f64(f64::NAN))
    }
    pub fn try_conditional_cdf_v_given_u(&self, u: T, v: T) -> Result<T, MathError> {
        ql_ad::TapeScope::rollback_on_err(|| self.eval(u, v, Mode::Conditional, true))
    }
    /// P(U>1−p, V>1−q) from the supplied upper-marginal probabilities.
    pub fn joint_exceedance(&self, p: T, q: T) -> T {
        self.eval(p, q, Mode::Exceedance, false)
            .unwrap_or_else(|_| T::from_f64(f64::NAN))
    }
    pub fn try_joint_exceedance(&self, p: T, q: T) -> Result<T, MathError> {
        ql_ad::TapeScope::rollback_on_err(|| self.eval(p, q, Mode::Exceedance, true))
    }
    fn validate(&self) -> Result<(), MathError> {
        check_param_range(self.a1, 0., 1.)?;
        check_param_range(self.a2, 0., 1.)
    }
    fn eval(&self, mut p: T, mut q: T, mode: Mode, checked: bool) -> Result<T, MathError> {
        self.validate()?;
        if checked {
            check_unit_prob(p, q)?;
        } else {
            p = clamp_prob_closed(p).ok_or(MathError::NonFiniteEvaluation)?;
            q = clamp_prob_closed(q).ok_or(MathError::NonFiniteEvaluation)?;
        }
        let (a, b) = (self.a1, self.a2);
        let c = p.val();
        let d = q.val();
        if mode == Mode::Conditional && (c == 0. || c == 1.) {
            return Err(MathError::NotBracketed);
        }
        let out = if (a.val() == 0. && !a.has_nonzero_derivative_lanes())
            || (b.val() == 0. && !b.has_nonzero_derivative_lanes())
        {
            independent(p, q, mode)
        } else if c == 0. || d == 0. || c == 1. || d == 1. {
            if mode == Mode::Conditional {
                T::from_f64(d) + barrier(q, checked)?
            } else {
                for (x, y) in [(p, q), (q, p)] {
                    if !x.has_nonzero_derivative_lanes()
                        && (!y.has_nonzero_derivative_lanes() || (y.val() > 0. && y.val() < 1.))
                    {
                        if x.val() == 0. {
                            return Ok(T::zero());
                        }
                        if x.val() == 1. {
                            return Ok(y);
                        }
                    }
                }
                let v = if c == 0. || d == 0. {
                    T::zero()
                } else if c == 1. {
                    q
                } else {
                    p
                };
                v + if c == 0. || c == 1. {
                    barrier(p, checked)?
                } else {
                    T::zero()
                } + if d == 0. || d == 1. {
                    barrier(q, checked)?
                } else {
                    T::zero()
                }
            }
        } else {
            let upper = mode == Mode::Exceedance;
            let (u, v, x, y) = if upper {
                (1. - c, 1. - d, -(-c).ln_1p(), -(-d).ln_1p())
            } else {
                (c, d, -c.ln(), -d.ln())
            };
            let active = [p, q, a, b].iter().any(Real::has_nonzero_derivative_lanes);
            let side = match order(c, d, w(a.val()), w(b.val()), upper, x, y) {
                Ok(s) => s,
                Err(_) if !active && mode != Mode::Conditional => Ordering::Equal,
                Err(e) => return Err(e),
            };
            let (r, s, k, other, xx, uu, vv) = if side == Ordering::Less {
                (p, q, a, b, x, u, v)
            } else {
                (q, p, b, a, y, v, u)
            };
            let dep = k.val() * xx;
            let power = || (-(1. - k.val()) * xx).exp();
            let val = if mode == Mode::Joint {
                // C = uv exp(min(a x,b y)). Add the dependence premium
                // to the product near independence. A log/exp round trip
                // can otherwise put C below uv for small positive loadings.
                let product = c * d;
                let joint = if dep <= 0.5 && product.is_normal() {
                    c.mul_add(d, product * dep.exp_m1())
                } else if dep <= 0.5 {
                    let premium = scaled_exp_m1(w(k.val()) * neglog(r.val(), false));
                    f64::sum_products(&[(w(1.), [c, d]), (premium, [c, d])])
                } else if xx > 4. || !product.is_normal() {
                    let e = (w(1.) - w(k.val())) * neglog(r.val(), false);
                    (w(vv) * dd_exp_coeff(-e)).to_f64()
                } else {
                    vv * power()
                };
                joint.clamp(product, c.min(d))
            } else if mode == Mode::Conditional && side != Ordering::Less {
                dd_exp_coeff(-(w(1.) - w(k.val())) * neglog(r.val(), false)).to_f64()
            } else if mode == Mode::Conditional {
                ((w(1.) - w(k.val()))
                    * dd_exp_coeff(w(k.val()) * neglog(r.val(), false) - neglog(s.val(), false)))
                .to_f64()
                .clamp(0., 1.)
            } else {
                let cv = vv * power();
                if r.val().is_subnormal() {
                    // J = r - (1-s)(1-(1-r)^(1-k)). A quadratic term
                    // below the grid still resolves exact half-unit ties.
                    let (u, v, a) = (r.val(), s.val(), w(k.val()));
                    let b = w(1.) - a;
                    f64::sum_products(&[
                        (a, [u, 1., 1.]),
                        (b, [u, v, 1.]),
                        (-a * b * 0.5, [u, u, 1. - v]),
                    ])
                } else if dep < f64::MIN_POSITIVE && c * d < f64::MIN_POSITIVE {
                    (w(c) * d + w(k.val()) * xx * cv).to_f64()
                } else {
                    c.mul_add(d, cv * (-(-dep).exp_m1()))
                }
                .clamp((c.min(d) - (1. - c.max(d))).max(0.), c.min(d))
            };
            if !active {
                return Ok(T::from_f64(val));
            }
            let x = neglog(r.val(), upper);
            let y = neglog(s.val(), upper);
            let kk = w(k.val());
            let om = w(1.) - kk;
            let e = om * x;
            let pow = decay(e);
            let ir = if upper {
                w(1.) + w(r.val()) / uu
            } else {
                w(1.) / uu
            };
            let is = if upper {
                w(1.) + w(s.val()) / vv
            } else {
                w(1.) / vv
            };
            let cw = if upper { w(1.) - w(s.val()) } else { w(vv) } * pow;
            let gap = w(other.val()) * y - kk * x;
            let logf = (w(1.) - w(other.val())) * y + gap;
            let f = decay(logf);
            let h = om * f;
            let j = e - w(1.);
            let zero = W::ZERO;
            let (g, z) = if mode == Mode::Conditional && side == Ordering::Less {
                let p = f * j;
                (
                    [-kk * h * ir, h * is, p],
                    [
                        kk * (w(1.) + kk) * h * ir * ir,
                        -kk * h * ir * is,
                        f * ir * (kk * 2. - w(1.) - kk * e),
                        zero,
                        p * is,
                        f * x * (e - w(2.)),
                    ],
                )
            } else if mode == Mode::Conditional {
                (
                    [om * pow * ir, zero, pow * x],
                    [
                        -kk * om * pow * ir * ir,
                        zero,
                        pow * ir * j,
                        zero,
                        zero,
                        pow * x * x,
                    ],
                )
            } else {
                let sg = if upper { -1. } else { 1. };
                let (ga, gb) = if upper {
                    (kk + om * loss(logf), loss(e))
                } else {
                    (h, pow)
                };
                (
                    [ga, gb, cw * x],
                    [
                        -kk * h * ir,
                        h * is,
                        f * j * sg,
                        zero,
                        pow * x * sg,
                        cw * x * x,
                    ],
                )
            };
            let out = T::lift_jet2_fn(
                &[r, s, k],
                val,
                |i| g[i],
                |i, j| {
                    z[match (i.min(j), i.max(j)) {
                        (0, 0) => 0,
                        (0, 1) => 1,
                        (0, 2) => 2,
                        (1, 1) => 3,
                        (1, 2) => 4,
                        _ => 5,
                    }]
                },
            );
            if side == Ordering::Equal && !(same(p, q) && same(a, b)) {
                let sign = if upper { 1. } else { -1. };
                let iu = if upper { w(1.) + w(c) / u } else { w(1.) / u };
                let iv = if upper { w(1.) + w(d) / v } else { w(1.) / v };
                let n = T::lift_jet2_fn(
                    &[p, q, a, b],
                    0.,
                    |i| {
                        [
                            w(a.val()) * iu * sign,
                            w(-b.val()) * iv * sign,
                            neglog(c, upper),
                            -neglog(d, upper),
                        ][i]
                    },
                    |i, j| match (i.min(j), i.max(j)) {
                        (0, 0) => w(a.val()) * iu * iu,
                        (1, 1) => w(-b.val()) * iv * iv,
                        (0, 2) => iu * sign,
                        (1, 3) => iv * (-sign),
                        _ => zero,
                    },
                );
                out + barrier(n, checked)?
            } else {
                out
            }
        };
        if checked && !out.all_lanes_finite() {
            Err(MathError::NonFiniteEvaluation)
        } else {
            Ok(out)
        }
    }
    /// Unconditional probability of lying on the common-shock curve.
    pub fn singular_mass(&self) -> T {
        self.mass(false).unwrap_or_else(|_| T::from_f64(f64::NAN))
    }
    pub fn try_singular_mass(&self) -> Result<T, MathError> {
        ql_ad::TapeScope::rollback_on_err(|| self.mass(true))
    }
    fn mass(&self, checked: bool) -> Result<T, MathError> {
        self.validate()?;
        let [a, b] = [self.a1, self.a2];
        let (x, y) = (w(a.val()), w(b.val()));
        let one = w(1.);
        if x.is_zero() && y.is_zero() {
            if !a.has_nonzero_derivative_lanes() || !b.has_nonzero_derivative_lanes() {
                return Ok(T::zero());
            }
            return Ok(barrier(a, checked)? + barrier(b, checked)?);
        }
        let r = one / (x + y - x * y);
        let p = x * r;
        let q = y * r;
        let mut v = (x * q).to_f64();
        if v == 0. && !x.is_zero() && !y.is_zero() {
            v = f64::from_bits(1);
        }
        let o = T::lift_jet2_fn(
            &[a, b],
            v,
            |i| if i == 0 { q * q } else { p * p },
            |i, j| {
                if i != j {
                    p * q * r * 2.
                } else if i == 0 {
                    -q * q * r * (one - y) * 2.
                } else {
                    -p * p * r * (one - x) * 2.
                }
            },
        );
        if checked && !o.all_lanes_finite() {
            Err(MathError::NonFiniteEvaluation)
        } else {
            Ok(o)
        }
    }
}

fn inner(u: f64) -> Result<(), MathError> {
    unit(u)?;
    if u == 0. || u == 1. {
        Err(MathError::NotBracketed)
    } else {
        Ok(())
    }
}
fn least(guess: W, pass: impl Fn(f64) -> Result<bool, MathError>) -> Result<f64, MathError> {
    // Invert on binary thresholds; nearest rounding of a nonrepresentable
    // atom can be on the wrong side of the entire jump.
    let mut v = guess.to_f64().clamp(0., 1.);
    if v == 0. {
        return Ok(f64::from_bits(1));
    }
    let residual = w(v) - guess;
    if !residual.is_zero() && residual.exp2 + 84 > guess.exp2 {
        return Ok(if residual.hi < 0. {
            v.next_up().min(1.)
        } else {
            v
        });
    }
    for _ in 0..3 {
        if pass(v)? {
            let x = v.next_down();
            if x <= 0. || !pass(x)? {
                return Ok(v);
            }
            v = x;
        } else {
            if v == 1. {
                return Err(MathError::NotBracketed);
            }
            v = v.next_up();
        }
    }
    let (mut lo, mut hi) = (0u64, 1.0_f64.to_bits());
    while hi - lo > 1 {
        let m = lo + (hi - lo) / 2;
        if pass(f64::from_bits(m))? {
            hi = m
        } else {
            lo = m;
        }
    }
    Ok(f64::from_bits(hi))
}
impl MarshallOlkinCopula<f64> {
    /// Signed operational time of the first issuer less the second. Inputs
    /// are cumulative default probabilities and nonnegative shock intensities
    /// in units of the private shock rate. An unresolved ordering is singular.
    #[doc(hidden)]
    pub fn operational_clock_difference(
        p: f64,
        q: f64,
        systemic: f64,
        sector_p: f64,
        sector_q: f64,
    ) -> Result<W, MathError> {
        check_unit_prob(p, q)?;
        if p == 1. || q == 1. {
            return Err(MathError::NotBracketed);
        }
        for rate in [systemic, sector_p, sector_q] {
            check_param_range(rate, 0., f64::MAX)?;
        }
        let shared = w(1.) + w(systemic);
        let (a, b) = (shared + w(sector_q), shared + w(sector_p));
        let x = neglog(p, true);
        if p == q {
            return Ok(x * (w(sector_q) - w(sector_p)) / a / b);
        }
        if p == 0. || q == 0. {
            return Ok(x / b - neglog(q, true) / a);
        }
        // (a x − b y)/(ab), retaining the small sector difference even
        // when both total rates round to the same number.
        let diff_rate = w(sector_q) - w(sector_p);
        let (l, r) = local_terms_with_difference(p, q, a, b, diff_rate, true, x);
        let d = l + r;
        let diff = if resolved(d, scale(l).max(scale(r))).is_some() {
            d
        } else if let Some((i, j)) = log_multiplicities(p, q, true) {
            // Cancel dominant terms before adding small intensities. A
            // tiny additional shock can put a contact on either side.
            let mut terms = [
                w(i - j),
                w(systemic) * (i - j),
                w(sector_q) * i,
                -w(sector_p) * j,
            ];
            terms.sort_by_key(|v| std::cmp::Reverse(scale(*v)));
            terms.into_iter().fold(W::ZERO, |s, t| s + t) * x / i
        } else {
            near_one_gap(p, q, a, b, true).ok_or(MathError::Singular)?
        };
        Ok(diff / a / b)
    }

    fn at(&self, u: f64, x: W) -> Result<MarshallOlkinAtom, MathError> {
        let (a, b) = (self.a1, self.a2);
        let k = w(a) * x / b;
        let s = k * (w(1.) - w(b));
        let h = dd_exp_coeff(-s);
        let v = least(dd_exp_coeff(-k), |v| {
            if v == 1. {
                Ok(true)
            } else {
                Ok(order(u, v, w(a), w(b), false, x.to_f64(), -v.ln())? != Ordering::Less)
            }
        })?;
        Ok(MarshallOlkinAtom {
            location: v,
            left: ((w(1.) - w(a)) * h).to_f64(),
            right: h.to_f64(),
            mass: (w(a) * h).to_f64(),
        })
    }
    /// None on an independence axis. Conditional locations are rounded up;
    /// left/right/mass describe the exact-law jump, rounded independently.
    pub fn conditional_atom(&self, u: f64) -> Result<Option<MarshallOlkinAtom>, MathError> {
        self.validate()?;
        inner(u)?;
        if self.a1 == 0. || self.a2 == 0. {
            return Ok(None);
        }
        Ok(Some(self.at(u, neglog(u, false))?))
    }
    /// Least representable threshold attaining `rank` in the exact law,
    /// with Q(0)=0. The mathematical jump includes both plateau endpoints.
    /// An unresolved support comparison is reported rather than guessed.
    pub fn conditional_quantile(
        &self,
        u: f64,
        rank: f64,
    ) -> Result<MarshallOlkinQuantile, MathError> {
        self.validate()?;
        inner(u)?;
        unit(rank)?;
        let (a, b) = (self.a1, self.a2);
        use MarshallOlkinBranch::*;
        let out = |value, branch| Ok(MarshallOlkinQuantile { value, branch });
        if a == 0. || b == 0. {
            return out(rank, Independent);
        }
        if rank == 0. {
            return out(0., Below);
        }
        if rank == 1. && b < 1. {
            return out(1., Above);
        }
        let x = neglog(u, false);
        let y = neglog(rank, false);
        let aa = w(a);
        let bb = w(b);
        let one = w(1.);
        let ka = one - aa;
        let kb = one - bb;
        let (g0, g1) = local_terms(u, rank, aa, bb, false, x);
        let g = g0 + g1;
        let cmp = |w0: W| resolved(g - w0, scale(g0).max(scale(g1)).max(scale(w0)));
        let upper = if b == 1. {
            false
        } else {
            match cmp(aa * bb * x) {
                Some(s) => s == Ordering::Greater,
                None => {
                    order(u, rank, aa * kb, bb, false, x.to_f64(), y.to_f64())? == Ordering::Greater
                }
            }
        };
        let shift = if a == 1. {
            W::ZERO
        } else {
            left_shift(u, aa, x)?
        };
        let (guess, branch) = if upper {
            (dd_exp_coeff(-y / kb), Above)
        } else {
            let below = if a == 1. || (w(rank) - ka).hi >= 0. {
                false
            } else if let Some(s) = cmp(bb * shift) {
                s == Ordering::Less
            } else {
                let inc = (w(rank) - ka) / ka;
                let ratio = w(rank) / ka;
                let h = if inc.to_f64().abs() < 0.125 {
                    -wide_log1p(inc)
                } else {
                    -dd_log_coeff(ratio)
                };
                let l = aa * kb * x;
                let r = bb * h;
                match resolved(l - r, scale(l).max(scale(r))) {
                    Some(o) => o == Ordering::Less,
                    None => {
                        let f = ratio.to_f64();
                        if f <= 0. || f >= 1. || !(w(f) * ka - w(rank)).is_zero() {
                            return Err(MathError::Singular);
                        }
                        order(u, f, aa * kb, bb, false, x.to_f64(), -f.ln())? == Ordering::Less
                    }
                }
            };
            if !below {
                return out(self.at(u, x)?.location, Atom);
            }
            (w(rank) * dd_exp_coeff(-shift), Below)
        };
        let value = least(guess, |v| {
            if v == 1. {
                return Ok(true);
            }
            if v <= 0. {
                return Ok(false);
            }
            let l = log_ratio(v, rank);
            let r = if upper { bb * neglog(v, false) } else { shift };
            if let Some(o) = resolved(l + r, scale(l).max(scale(r))) {
                return Ok(o != Ordering::Less);
            }
            if upper {
                return Ok(order(rank, v, one, kb, false, y.to_f64(), -v.ln())? != Ordering::Less);
            }
            let prod = w(v) * ka;
            let residual = (prod - w(rank)) / rank;
            if residual.to_f64().abs() < 0.125 {
                let a0 = wide_log1p(residual);
                let b0 = aa * x;
                if let Some(o) = resolved(a0 + b0, scale(a0).max(scale(b0))) {
                    return Ok(o != Ordering::Less);
                }
            }
            let f = (w(rank) / ka).to_f64();
            if f > 0. && f < 1. && (ka * w(f) - w(rank)).is_zero() {
                let f2 = (w(v) / f).to_f64();
                if f2 > 0. && f2 < 1. && (w(f2) * f - w(v)).is_zero() {
                    return Ok(
                        order(u, f2, aa, one, false, x.to_f64(), -f2.ln())? != Ordering::Less
                    );
                }
            }
            Err(MathError::Singular)
        })?;
        out(value, branch)
    }
    /// Three independent open uniforms: the two private marks and one shared
    /// mark. A shared breaking tie counts as a winning mark. Identical rounded
    /// private outputs alone never count as a common-source draw. A singular
    /// copula draw gives simultaneous *calendar* defaults only for compatible
    /// marginal hazard clocks; use a single shared time in that case.
    pub fn sample_from_uniforms(
        &self,
        private1: f64,
        private2: f64,
        common: f64,
    ) -> Result<MarshallOlkinDraw, MathError> {
        self.validate()?;
        inner(private1)?;
        inner(private2)?;
        inner(common)?;
        let pick = |p: f64, a: f64| -> Result<(f64, f64, bool), MathError> {
            if a == 0. {
                return Ok((p, p.ln(), false));
            }
            if a == 1. {
                return Ok((common, common.ln(), true));
            }
            let lp = p.ln();
            let lc = common.ln();
            let aa = w(a);
            let shared = order(p, common, aa, w(1.) - aa, false, -lp, -lc)? != Ordering::Less;
            let y = if shared { lc / a } else { lp / (1. - a) };
            Ok((y.exp(), y, shared))
        };
        let (u, log_u, x) = pick(private1, self.a1)?;
        let (v, log_v, y) = pick(private2, self.a2)?;
        Ok(MarshallOlkinDraw {
            u,
            v,
            log_u,
            log_v,
            common_drives: [x, y],
        })
    }
}
