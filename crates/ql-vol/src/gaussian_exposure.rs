//! One-factor options on signed portfolios of exponential cashflows.
use ql_ad::{Real, ScaledJetCoeff, TapeScope, try_ift_lift_1d_iterated};
use ql_math::{brent_solve, normal_cdf_increment, scaled_math::scaled_normal_tail};
use thiserror::Error;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum GaussianExposureError {
    #[error(
        "invalid option/settlement dates, cashflows, Hull-White parameters, or discount factors"
    )]
    InvalidTerms,
    #[error("moving moneyness at a deterministic payoff kink")]
    UndefinedRisk,
    #[error("unrepresentable price or exercise boundary")]
    Numerical,
}
/// A discounted cashflow with value `pv * exp(-vol * z - vol²/2)`
/// when the single Gaussian factor has standard normal law.
#[derive(Clone, Copy)]
pub struct GaussianTerm<T: Real> {
    pub pv: T,
    pub vol: T,
}

impl<T: Real> GaussianTerm<T> {
    fn exponent(&self, z: f64) -> f64 {
        let v = self.vol.val();
        -v * (z + 0.5 * v)
    }
}

#[doc(hidden)]
pub fn net_value<T: Real>(terms: &[GaussianTerm<T>]) -> T {
    let mut net = CashSum::new(T::zero());
    for p in terms {
        net.add(p.pv);
    }
    net.value()
}

fn scale<T: Real>(terms: &[GaussianTerm<T>], z: f64) -> f64 {
    terms
        .iter()
        .filter(|p| p.pv.val() != 0.)
        .map(|p| p.exponent(z))
        .fold(f64::NEG_INFINITY, f64::max)
}

fn residual<T: Real>(terms: &[GaussianTerm<T>], net: f64, z: f64) -> f64 {
    let sc = scale(terms, z);
    if sc.abs() < 0.25 && terms.iter().all(|p| p.exponent(z) > -0.5) {
        terms.iter().fold(net, |sum, p| {
            p.pv.val().mul_add(p.exponent(z).exp_m1(), sum)
        }) * (-sc).exp()
    } else if sc > 680.
        || terms
            .iter()
            .any(|p| p.exponent(z) - sc < -680. && p.pv.val().abs() > 1e100)
    {
        // The largest exponential may belong to a minute cashflow.
        // Scale the payments jointly before rounding the residual.
        let level = terms
            .iter()
            .filter(|t| t.pv.val() != 0.)
            .map(|p| p.pv.val().abs().ln() + p.exponent(z))
            .fold(f64::NEG_INFINITY, f64::max);
        precise_residual(terms, z, level).0
    } else {
        terms
            .iter()
            .filter(|p| p.pv.val() != 0.)
            .fold(0., |sum, p| {
                p.pv.val().mul_add((p.exponent(z) - sc).exp(), sum)
            })
    }
}

fn lift_boundary<T: Real>(
    terms: &[GaussianTerm<T>],
    net: T,
    root: f64,
) -> Result<(T, f64), GaussianExposureError> {
    let sc = scale(terms, root);
    let center = sc.abs() < 0.25 && terms.iter().all(|p| p.exponent(root) > -0.5);
    let slope = terms.iter().fold(0., |s, p| {
        s - p.pv.val() * (p.exponent(root) - sc).exp() * p.vol.val()
    });
    let z = try_ift_lift_1d_iterated(root, slope, |z: T| {
        let value = terms
            .iter()
            .fold(if center { net } else { T::zero() }, |sum, p| {
                let exponent = -p.vol * (z + p.vol * 0.5);
                if center {
                    p.pv.mul_add(exponent.exp_m1(), sum)
                } else {
                    sum + p.pv * (exponent - sc).exp()
                }
            });
        if center { value * (-sc).exp() } else { value }
    })
    .map_err(|_| GaussianExposureError::Numerical)?;
    Ok((z, sc))
}

// At par and small loadings the boundary is -sum(pv v²)/(2 sum(pv v))
// with relative error O(max v²). Even v² itself can round to zero.
fn small_atm_root<T: Real>(terms: &[GaussianTerm<T>], net: f64) -> Option<f64> {
    if net != 0.
        || terms
            .iter()
            .any(|p| p.vol.val().abs() > f64::EPSILON.sqrt())
    {
        return None;
    }
    let (mut first, mut second) = (ScaledJetCoeff::ZERO, ScaledJetCoeff::ZERO);
    for p in terms {
        let w = ScaledJetCoeff::from_f64(p.pv.val()) * p.vol.val();
        first = first + w;
        second = second + w * p.vol.val();
    }
    (!first.is_zero()).then(|| (-second * 0.5 / first).to_f64())
}

// A coupon bond minus a strike is positive to the left of its unique root.
fn single_root<T: Real>(
    terms: &[GaussianTerm<T>],
    net: f64,
) -> Result<Option<f64>, GaussianExposureError> {
    if let Some(root) = small_atm_root(terms, net) {
        return Ok(Some(root));
    }
    let f = |z| residual(terms, net, z);
    let f0 = f(0.);
    let root = if f0 == 0. {
        0.
    } else {
        let sign = f0.signum();
        // Beyond these endpoints each tilted tail is smaller than the ratio
        // of a subnormal PV to the largest finite notional.
        let bound = 56. + terms.iter().map(|p| p.vol.val().abs()).fold(0., f64::max);
        if !bound.is_finite() || !f0.is_finite() {
            return Err(GaussianExposureError::Numerical);
        }
        let mut edge = 1.;
        while f(edge * sign) * sign > 0. {
            if edge >= bound {
                return Ok(None);
            }
            edge = (edge * 2.).min(bound);
        }
        let end = edge * sign;
        brent_solve(f, end.min(0.), end.max(0.), f64::MIN_POSITIVE, 200)
            .map_err(|_| GaussianExposureError::Numerical)?
    };
    Ok(Some(root))
}

#[doc(hidden)]
pub fn single_boundary<T: Real>(
    terms: &[GaussianTerm<T>],
    net: T,
) -> Result<Option<(T, f64)>, GaussianExposureError> {
    single_root(terms, net.val())?
        .map(|z| lift_boundary(terms, net, z))
        .transpose()
}

// Include the strike in compensated accumulation: rounding a coupon sum
// first can spuriously move a deterministic or tiny-volatility ATM kink.
#[doc(hidden)]
#[derive(Clone, Copy)]
pub struct CashSum<T: Real> {
    sum: T,
    err: T,
}
impl<T: Real> CashSum<T> {
    pub fn new(s: T) -> Self {
        Self {
            sum: s,
            err: T::zero(),
        }
    }
    pub fn add(&mut self, x: T) {
        let t = self.sum + x;
        self.err += if self.sum.val().abs() >= x.val().abs() {
            (self.sum - t) + x
        } else {
            (x - t) + self.sum
        };
        self.sum = t;
    }
    pub fn value(self) -> T {
        self.sum + self.err
    }
}

// Signed cashflows can cancel to many digits near neighbouring roots.
// Accumulate both the value and the slope before rounding either one.
fn precise_residual<T: Real>(terms: &[GaussianTerm<T>], z: f64, sc: f64) -> (f64, ScaledJetCoeff) {
    let w = ScaledJetCoeff::from_f64;
    let (mut value, mut slope) = (ScaledJetCoeff::ZERO, ScaledJetCoeff::ZERO);
    for p in terms {
        let v = w(p.vol.val());
        let weight = ql_math::scaled_math::scaled_exp(-v * (w(z) + v * 0.5) - w(sc)) * p.pv.val();
        value = value + weight;
        slope = slope - weight * v;
    }
    (value.to_f64(), slope)
}

// Keep the bracketed primal at its exact node. Through order two a
// stationary correction suffices. Higher orders need the boundary motion.
fn integration_boundary<T: Real>(
    terms: &[GaussianTerm<T>],
    net: T,
    z: f64,
) -> Result<T, GaussianExposureError> {
    if T::derivative_order() > 2 {
        let moving = lift_boundary(terms, net, z)?.0;
        Ok(moving - moving.val() + z)
    } else {
        Ok(T::from_f64(z))
    }
}

// For either positive part the first boundary term vanishes. The second
// is phi(z) * (dV)^2 / |V_z|. Differentiating moving CDFs directly would
// subtract terms of order 1/V_z^3 to recover this much smaller number.
fn boundary_convexity<T: Real>(
    terms: &[GaussianTerm<T>],
    z: f64,
) -> Result<T, GaussianExposureError> {
    let sc = scale(terms, z);
    let w = ScaledJetCoeff::from_f64;
    let mut linear = Vec::new();
    let mut slope = ScaledJetCoeff::ZERO;
    let mut gross = 0.;
    for p in terms {
        let tilt = ScaledJetCoeff::from_log_product(1., p.exponent(z) - sc);
        let amount = tilt * p.pv.val();
        let d = amount * p.vol.val();
        slope = slope - d;
        gross += d.to_f64().abs();
        if p.pv.has_nonzero_derivative_lanes() {
            linear.push((tilt, [p.pv - p.pv.val()]));
        }
        if p.vol.has_nonzero_derivative_lanes() {
            linear.push((-amount * (w(z) + w(p.vol.val())), [p.vol - p.vol.val()]));
        }
    }
    if linear.is_empty() {
        return Ok(T::zero());
    }
    if slope.is_zero() || slope.to_f64().abs() < gross * 1e-5 {
        slope = precise_residual(terms, z, sc).1;
    }
    if slope.is_zero() || !slope.hi.is_finite() {
        return Err(GaussianExposureError::UndefinedRisk);
    }
    let density =
        ScaledJetCoeff::from_log_product(std::f64::consts::TAU.sqrt().recip(), sc - 0.5 * z * z);
    let gamma = density / if slope.hi < 0. { -slope } else { slope };
    // Distribute the exponent between both copies of dV. A raw dV can
    // underflow even when its cross product with the cash delta is normal.
    let k = gamma.exp2.div_euclid(2);
    for (weight, _) in &mut linear {
        *weight = weight.scale_exp2(k);
    }
    let value = T::sum_products(&linear);
    Ok(T::lift_jet2_fn(
        &[value],
        0.,
        |_| ScaledJetCoeff::ZERO,
        |_, _| gamma.scale_exp2(-2 * k),
    ))
}

fn wide_tilt<T: Real>(terms: &[GaussianTerm<T>], z: f64) -> bool {
    z.abs() > 6.
        || terms
            .iter()
            .any(|p| p.vol.val().abs() > 4. || (z + p.vol.val()).abs() > 6.)
}

// Coincident primal loadings can still carry different risks. A genuine
// split of either exchange leg reduces to the original two-term Black law.
fn same_loading<T: Real>(a: T, b: T) -> bool {
    a.val() == b.val()
        && (a.shares_recorded_node(&b)
            || (!a.has_nonzero_derivative_lanes() && !b.has_nonzero_derivative_lanes())
            || TapeScope::probe(|| !(a - b).has_nonzero_derivative_lanes()))
}

fn exchange<T: Real>(terms: &[GaussianTerm<T>]) -> Option<(T, T, T)> {
    // A spread and its fixed coupon may offset within a loading.
    // Group by exposure before assigning the forward and strike signs.
    let first = terms.first()?.vol;
    let second = terms.iter().find(|p| p.vol.val() != first.val())?.vol;
    let mut a = CashSum::new(T::zero());
    let mut b = CashSum::new(T::zero());
    for p in terms {
        if same_loading(p.vol, first) {
            a.add(p.pv);
        } else if same_loading(p.vol, second) {
            b.add(p.pv);
        } else {
            return None;
        }
    }
    let (a, b) = (a.value(), b.value());
    let (f, k) = if a.val() > 0. { (a, -b) } else { (b, -a) };
    (f.val() > 0. && k.val() > 0.).then(|| (f, k, (first - second).abs()))
}

// At fixed boundaries, each payment sees Phi(z+v). Its first two volatility
// partials are phi(z+v) and -(z+v)*phi(z+v). Keep all three contributions
// scaled through the cash sum. In particular a tiny tail can have a large PV.
fn signed_integrals<T: Real>(
    original: &[GaussianTerm<T>],
    terms: &[GaussianTerm<T>],
    pivot: f64,
    roots: &[f64],
    left_positive: bool,
) -> Result<(T, T), GaussianExposureError> {
    let w = ScaledJetCoeff::from_f64;
    let mut parts = Vec::new();
    let mut expanded = Vec::new();
    let mut constant = Vec::with_capacity(terms.len());
    let mut correction = T::zero();
    let mut motion = Vec::new();
    if T::derivative_order() > 2 {
        let net = net_value(terms);
        for &z in roots {
            motion.push(integration_boundary(terms, net, z)? - z);
        }
    } else if T::needs_second_order() {
        for &root in roots {
            correction += boundary_convexity(terms, root)?;
        }
    }
    for (p, source) in terms.iter().zip(original) {
        let shift = w(source.vol.val()) - w(pivot);
        let dv = p.vol - p.vol.val();
        let active = dv.has_nonzero_derivative_lanes();
        let mut sign = if left_positive { 1. } else { -1. };
        let mut at_zero = left_positive;
        for (i, &z) in roots.iter().enumerate() {
            let x = w(z) + shift;
            // For a tiny shift retain Phi(z+v)-Phi(z) separately. It may
            // be hundreds of orders smaller than either probability.
            let small = !shift.is_zero() && shift.to_f64().abs() * (1. + z.abs()) < 1e-5;
            let y = if small { w(z) } else { x };
            let (tail, mut density) = scaled_normal_tail(if y.hi < 0. { -y } else { y });
            let mut add = |amount| parts.push((amount, [p.pv, T::one()]));
            if y.hi < 0. {
                at_zero = !at_zero;
                add(tail * sign);
            } else {
                add(-tail * sign);
            }
            if small {
                let mid = y + shift * 0.5;
                let pdf = |u: ScaledJetCoeff| scaled_normal_tail(if u.hi < 0. { -u } else { u }).1;
                let factor = w(1.) + shift * shift * (mid * mid - w(1.)) / 24.;
                add(pdf(mid) * shift * factor * sign);
                if active || T::derivative_order() > 2 {
                    density = pdf(x);
                }
            }
            if T::derivative_order() > 2 {
                let dz = motion[i];
                // At a root the linear payment-weighted dz terms sum to zero.
                let d = density * sign;
                parts.push((d, [p.pv - p.pv.val(), dz]));
                parts.push((d, [p.pv, dv]));
                // Integrate the series for φ(x+h). Its coefficients
                // satisfy n aₙ = −x aₙ₋₁ − aₙ₋₂. Keep each scaled until
                // the signed payments have been added.
                let h = dv + dz;
                // Keep up to four displacements separate. Even rounding
                // h² first can swamp the fourth derivative of a narrow wing.
                let mut factors = [p.pv, h, T::one(), T::one(), T::one()];
                let (mut prev, mut coeff) = (d, -x * d);
                for n in 2..=T::derivative_order() {
                    if n < factors.len() {
                        factors[n] = h;
                    } else {
                        factors[4] *= h;
                    }
                    expanded.push((coeff / n as f64, factors));
                    (prev, coeff) = (coeff, -(x * coeff + prev) / n as f64);
                }
            } else if active {
                parts.push((density * sign, [p.pv, dv]));
                if T::needs_second_order() {
                    parts.push((-x * density * (0.5 * sign) * p.pv.val(), [dv, dv]));
                }
            }
            sign = -sign;
        }
        constant.push((at_zero, p.pv));
    }
    let n = parts.len();
    let high = expanded.len();
    let mut value = |positive| {
        parts.truncate(n);
        let unit = w(if positive { 1. } else { -1. });
        for &(at_zero, pv) in &constant {
            if at_zero == positive {
                parts.push((unit, [pv, T::one()]));
            }
        }
        if T::derivative_order() > 2 {
            expanded.truncate(high);
            expanded.extend(
                parts
                    .iter()
                    .map(|&(w, [a, b])| (w, [a, b, T::one(), T::one(), T::one()])),
            );
            T::sum_products(&expanded)
        } else {
            T::sum_products(&parts) + correction
        }
    };
    let pair = (value(true), value(false));
    if pair.0.all_lanes_finite()
        && pair.1.all_lanes_finite()
        && pair.0.val() >= 0.
        && pair.1.val() >= 0.
    {
        Ok(pair)
    } else {
        Err(GaussianExposureError::Numerical)
    }
}

// Factoring out exp(-pivot*z) leaves the zero set unchanged. Its derivative
// has one fewer sign change when the pivot borders a change of sign. Rolle's
// theorem then brackets all roots, including two in a narrow exercise region.
fn crossing_points<T: Real>(
    terms: &[GaussianTerm<T>],
    original_net: f64,
) -> Result<(bool, Vec<f64>, bool), GaussianExposureError> {
    use GaussianExposureError::Numerical;
    let mut sorted = terms
        .iter()
        .map(|t| GaussianTerm {
            pv: t.pv.val(),
            vol: t.vol.val(),
        })
        .collect::<Vec<_>>();
    sorted.sort_by(|a, b| a.vol.total_cmp(&b.vol));
    let mut row = Vec::new();
    for group in sorted.chunk_by(|a, b| a.vol == b.vol) {
        let pv = net_value(group);
        if pv != 0. {
            row.push(GaussianTerm {
                pv,
                vol: group[0].vol,
            });
        }
    }
    let atom = row.is_empty();
    let bound = 56. + row.iter().map(|p| p.vol.abs()).fold(0., f64::max);
    let mut levels = Vec::new();
    while let Some(boundary) = row
        .windows(2)
        .position(|w| w[0].pv.is_sign_positive() != w[1].pv.is_sign_positive())
    {
        let pivot = row[boundary].vol;
        let width = row.last().unwrap().vol - row[0].vol;
        let next = row
            .iter()
            .filter(|p| p.vol != pivot)
            .map(|p| GaussianTerm {
                pv: p.pv * ((pivot - p.vol) / width),
                vol: p.vol,
            })
            .collect::<Vec<_>>();
        if next.iter().any(|p| !p.pv.is_finite() || p.pv == 0.) {
            return Err(Numerical);
        }
        levels.push(row);
        row = next;
    }
    let mut left_positive = row.first().is_some_and(|p| p.pv > 0.);
    let mut extrema = Vec::new();
    for (level, row) in levels.into_iter().enumerate().rev() {
        // A coupon smaller than a principal tick may disappear inside one
        // loading group even when the total swap value is well resolved.
        let net = if level == 0 {
            original_net
        } else {
            net_value(&row)
        };
        if extrema.is_empty()
            && let Some(root) = small_atm_root(&row, net)
        {
            left_positive = row.last().unwrap().pv > 0.;
            extrema.push(root);
            continue;
        }
        let precise = !extrema.is_empty();
        let gross = row.iter().map(|p| p.pv.abs()).sum::<f64>();
        let f = |z| {
            let r = residual(&row, net, z);
            if precise && r.abs() < gross * 1e-8 {
                precise_residual(&row, z, scale(&row, z)).0
            } else {
                r
            }
        };
        let mut a = -bound;
        let mut fa = f(a);
        left_positive = fa > 0.;
        let mut roots = Vec::new();
        for b in extrema.into_iter().chain([bound]) {
            let fb = f(b);
            if !fa.is_finite() || !fb.is_finite() {
                return Err(Numerical);
            }
            if fa != 0. && fb != 0. && fa.is_sign_positive() != fb.is_sign_positive() {
                // An ATM boundary can itself be of order volatility.
                // Keep relative accuracy as it approaches zero.
                roots.push(brent_solve(f, a, b, f64::MIN_POSITIVE, 200).map_err(|_| Numerical)?);
            }
            a = b;
            fa = fb;
        }
        extrema = roots;
    }
    Ok((left_positive, extrema, atom))
}

/// A positive basket against a deterministic strike. Supply the discounted
/// difference separately when the final coupon rounds into redemption.
/// Inputs have nonnegative loadings in the strike numeraire.
#[doc(hidden)]
pub fn positive_basket_option<T: Real>(
    mut terms: Vec<GaussianTerm<T>>,
    k: T,
    diff: T,
    is_call: bool,
) -> Result<T, GaussianExposureError> {
    use GaussianExposureError::*;
    TapeScope::rollback_on_err(|| {
        if terms.iter().any(|t| {
            !t.pv.all_lanes_finite()
                || !t.vol.all_lanes_finite()
                || t.pv.val() < 0.
                || t.vol.val() < 0.
        }) {
            return Err(InvalidTerms);
        }
        if !k.all_lanes_finite() || !diff.all_lanes_finite() {
            return Err(Numerical);
        }
        let intrinsic = || {
            if is_call {
                diff.max_val(T::zero())
            } else {
                (-diff).max_val(T::zero())
            }
        };
        if k.val() <= 0.
            || terms.is_empty()
            || terms.iter().all(|t| t.vol.val() == 0. || t.pv.val() == 0.)
        {
            if diff.val() != 0. {
                return Ok(intrinsic());
            }
            if diff.has_nonzero_derivative_lanes()
                || terms.iter().any(|p| {
                    p.pv.val() == 0. && p.pv.has_nonzero_derivative_lanes() && p.vol.val() > 0.
                })
            {
                return Err(UndefinedRisk);
            }
            return Ok(terms.iter().fold(T::zero(), |p, t| t.pv.mul_add(t.vol, p))
                / std::f64::consts::TAU.sqrt());
        }
        if terms[1..].iter().all(|t| same_loading(t.vol, terms[0].vol)) {
            let f = if terms.len() == 1 {
                terms[0].pv
            } else {
                net_value(&terms)
            };
            let value = crate::black76_with_difference(f, k, diff, terms[0].vol, T::one(), is_call);
            return (value.all_lanes_finite() && value.val() >= 0.)
                .then_some(value)
                .ok_or(Numerical);
        }
        terms.push(GaussianTerm {
            pv: -k,
            vol: T::zero(),
        });
        let Some(root) = single_root(&terms, diff.val())? else {
            return Ok(intrinsic());
        };
        if wide_tilt(&terms, root) {
            let extra = diff - net_value(&terms);
            if extra.val() != 0. || extra.has_nonzero_derivative_lanes() {
                terms.push(GaussianTerm {
                    pv: extra,
                    vol: T::zero(),
                });
            }
            let (call, put) = signed_integrals(&terms, &terms, 0., &[root], true)?;
            return Ok(if is_call { call } else { put });
        }
        let z = integration_boundary(&terms, diff, root)?;
        let correction = if T::derivative_order() == 2 {
            boundary_convexity(&terms, root)?
        } else {
            T::zero()
        };
        terms.pop();
        let time_value = terms.iter().fold(T::zero(), |a, p| {
            p.pv.mul_add(normal_cdf_increment(z, p.vol), a)
        });
        let value = if is_call {
            diff.mul_add(z.norm_cdf(), time_value)
        } else {
            (-diff).mul_add((-z).norm_cdf(), time_value)
        } + correction;
        if !value.all_lanes_finite() || value.val() < 0. {
            return Err(Numerical);
        }
        Ok(value)
    })
}

/// Expected positive and negative parts (both unsigned) of a portfolio of
/// signed discounted cashflows driven by the same Gaussian. Each interval
/// integrates a tilted normal CDF. Only the exercise boundaries need a solve.
pub fn gaussian_exposure_pair<T: Real>(
    terms: &[GaussianTerm<T>],
) -> Result<(T, T), GaussianExposureError> {
    exposure_pair(terms, None)
}

/// Unsigned option value and the exercise probability under each term's
/// Gaussian tilt, in input order. For term i the tilt has mean −vol_i
/// and unit variance. Select V>0 with positive=true or V<0 otherwise.
/// Each probability is unsigned, including for a short cashflow.
/// An identically zero portfolio uses half mass on either side.
#[doc(hidden)]
pub fn gaussian_exercise<T: Real>(
    terms: &[GaussianTerm<T>],
    positive: bool,
) -> Result<(T, Vec<T>), GaussianExposureError> {
    let mut probabilities = Vec::with_capacity(terms.len());
    let (a, b) = exposure_pair(terms, Some((positive, &mut probabilities)))?;
    Ok((if positive { a } else { b }, probabilities))
}

fn exposure_pair<T: Real>(
    terms: &[GaussianTerm<T>],
    request: Option<(bool, &mut Vec<T>)>,
) -> Result<(T, T), GaussianExposureError> {
    TapeScope::rollback_on_err(|| {
        if terms
            .iter()
            .any(|p| !p.pv.all_lanes_finite() || !p.vol.all_lanes_finite())
        {
            return Err(GaussianExposureError::InvalidTerms);
        }
        let net = net_value(terms);
        if !net.all_lanes_finite() {
            return Err(GaussianExposureError::Numerical);
        }
        if request.is_none()
            && let Ok((f, k, vol)) = TapeScope::rollback_on_err(|| exchange(terms).ok_or(()))
        {
            let price = |call| crate::black76_with_difference(f, k, net, vol, T::one(), call);
            let (positive, negative) = (price(true), price(false));
            return [positive, negative]
                .iter()
                .all(|v| v.all_lanes_finite() && v.val() >= 0.)
                .then_some((positive, negative))
                .ok_or(GaussianExposureError::Numerical);
        }
        // Changing the numeraire subtracts the same loading from every
        // term. Centre at the largest cashflow so a common tilt cannot
        // move the exercise region into a saturated tail of every CDF.
        let Some(pivot) = terms
            .iter()
            .max_by(|a, b| a.pv.val().abs().total_cmp(&b.pv.val().abs()))
        else {
            return Ok((T::zero(), T::zero()));
        };
        let original = terms;
        let shifted;
        let terms = if pivot.vol.val() == 0. && !pivot.vol.has_nonzero_derivative_lanes() {
            terms
        } else {
            shifted = terms
                .iter()
                .map(|t| GaussianTerm {
                    pv: t.pv,
                    vol: t.vol - pivot.vol,
                })
                .collect::<Vec<_>>();
            shifted.as_slice()
        };
        let (left_positive, roots, atom) = crossing_points(terms, net.val())?;
        if let Some((positive, probabilities)) = request {
            if roots.is_empty() && net.val() == 0. {
                // A zero mean without a crossing requires exact cancellation
                // in each loading. Otherwise a crossing was lost to rounding.
                if !atom {
                    return Err(GaussianExposureError::Numerical);
                }
                probabilities.resize(terms.len(), T::from_f64(0.5));
                return Ok((net * 0.5, net * (-0.5)));
            }
            // Digital sensitivities always include boundary motion. The
            // price can still use the stationary corrections below.
            let mut cuts = Vec::with_capacity(roots.len());
            for &root in &roots {
                let x = if T::derivative_order() == 0 {
                    T::from_f64(root)
                } else {
                    lift_boundary(terms, net, root)?.0
                };
                cuts.push(T::from_f64(root) + (x - x.val()));
            }
            for term in terms {
                let take_left = left_positive == positive;
                let mut mass = if take_left {
                    cuts.first()
                        .map_or_else(T::one, |&z| (z + term.vol).norm_cdf())
                } else {
                    T::zero()
                };
                let start = usize::from(take_left && !cuts.is_empty());
                for bounds in cuts[start..].chunks(2) {
                    mass += if let [a, b] = bounds {
                        normal_cdf_increment(*a + term.vol, *b - *a)
                    } else {
                        (-bounds[0] - term.vol).norm_cdf()
                    };
                }
                if !mass.all_lanes_finite() {
                    return Err(GaussianExposureError::Numerical);
                }
                probabilities.push(mass);
            }
        }
        if roots.len() > 1 || roots.first().is_some_and(|&z| wide_tilt(terms, z)) {
            return signed_integrals(original, terms, pivot.vol.val(), &roots, left_positive);
        }
        let mut at_zero = left_positive;
        let mut time = CashSum::new(T::zero());
        let mut sign = if left_positive { -1. } else { 1. };
        for root in roots {
            let z = integration_boundary(terms, net, root)?;
            let shift = terms.iter().fold(T::zero(), |a, p| {
                p.pv.mul_add(normal_cdf_increment(z, p.vol), a)
            });
            // Sum from the nearer tail. Add the full mean once for the
            // exercise region containing zero to avoid 1 - Phi in a wing.
            let wing = if root < 0. {
                at_zero = !at_zero;
                -net.mul_add(z.norm_cdf(), shift)
            } else {
                net.mul_add((-z).norm_cdf(), -shift)
            };
            time.add(wing * sign);
            if T::derivative_order() == 2 {
                time.add(boundary_convexity(terms, root)?);
            }
            sign = -sign;
        }
        let positive = time.value() + if at_zero { net } else { T::zero() };
        let negative = time.value() - if at_zero { T::zero() } else { net };
        if !positive.all_lanes_finite()
            || !negative.all_lanes_finite()
            || positive.val() < 0.
            || negative.val() < 0.
        {
            return Err(GaussianExposureError::Numerical);
        }
        Ok((positive, negative))
    })
}
