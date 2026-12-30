use crate::{CmsError, quadrature::gauss_legendre};
use ql_ad::Real;
use ql_curves::{YieldTermStructure, discount_growth};
use ql_math::ou_moments::decay_ratio;
use ql_vol::bachelier_price;

/// Integrate in strike offsets from the forward. A single broad wing can
/// miss the entire time value of a narrow smile. Keep the requested tails,
/// splitting off the central ten deviations when the range is much wider.
pub(crate) fn integrate_smile<T: Real, E>(
    rule: &crate::quadrature::GaussLegendreRule,
    lo: T,
    hi: T,
    width: T,
    mut at: impl FnMut(T) -> Result<(T, T), E>,
) -> Result<T, E> {
    if hi.val() <= lo.val() {
        return Ok(T::zero());
    }
    let mut total = T::zero();
    if width.val() == 0.
        && width.has_nonzero_derivative_lanes()
        && T::needs_second_order()
        && lo.val() <= 0.
        && hi.val() >= 0.
    {
        // At fixed ATM the integrated option time value per wing is
        // width²/4 to second order under either normal or displaced Black.
        let wings = if lo.val() < 0. && hi.val() > 0. {
            2.
        } else {
            1.
        };
        total = at(T::zero())?.0 * width * width * (0.25 * wings);
    }
    let wide = width.val() > 0.
        && (hi.val() - lo.val()) > width.val() * (rule.nodes().len() as f64 * 0.5).max(20.);
    let edge = if wide { width * 10. } else { T::zero() };
    let mut a = lo;
    for b in [-edge, T::zero(), edge]
        .into_iter()
        .filter(|b| b.val() < hi.val())
        .chain([hi])
    {
        if b.val() <= a.val() {
            continue;
        }
        let half = (b - a) * 0.5;
        let mut sum = T::zero();
        for (&x, &w) in rule.nodes().iter().zip(rule.weights()) {
            let (factor, option) = at(half.mul_add(T::from_f64(x + 1.), a))?;
            sum += factor * option * w;
        }
        total += half * sum;
        a = b;
    }
    Ok(total)
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct LinearTsrCmsPricer<T: Real> {
    pub mean_reversion: T,
}

// Mapping from annuity measure to payment measure, normalized to
// 1 + slope * (S - forward). Integrate in strike offsets to retain small
// widths next to a much larger forward.
struct LinearTsr<T: Real> {
    forward: T,
    slope: T,
    discount: T,
    expiry: f64,
    width: T,
}
impl<T: Real> LinearTsr<T> {
    fn wing(
        &self,
        call: bool,
        offset: T,
        smile: &impl Fn(T) -> Result<T, CmsError>,
    ) -> Result<T, CmsError> {
        let sign = if call { 1. } else { -1. };
        if self.width.val() == 0. && offset.val() == 0. {
            // Fixed-ATM right limit of the six-sigma flat wing integral.
            let fraction = 1. - 2. * (37. * (-6_f64).norm_cdf() - 6. * 6_f64.norm_pdf());
            return Ok(self.width * self.width * (fraction / 144.));
        }
        let span = self.width - offset * sign;
        if span.val() <= 0. {
            return Ok(T::zero());
        }
        let mut integral = T::zero();
        let rule = gauss_legendre(32);
        for (&x, &weight) in rule.nodes().iter().zip(rule.weights()) {
            let k = offset + span * ((x + 1.) * 0.5 * sign);
            let vol = smile(self.forward + k)?;
            integral +=
                bachelier_price(T::zero(), k, vol, T::from_f64(self.expiry), T::one(), call)
                    * weight;
        }
        Ok(integral * span * 0.5)
    }

    fn adjustment(&self, smile: &impl Fn(T) -> Result<T, CmsError>) -> Result<T, CmsError> {
        let right = self.wing(true, T::zero(), smile)?;
        let left = self.wing(false, T::zero(), smile)?;
        Ok(self.slope * (right + left) * 2.)
    }

    fn optionlet(
        &self,
        strike: T,
        call: bool,
        smile: &impl Fn(T) -> Result<T, CmsError>,
    ) -> Result<T, CmsError> {
        let k = strike - self.forward;
        let otm_call = k.val() >= 0.;
        let vanilla = bachelier_price(
            T::zero(),
            k,
            smile(strike)?,
            T::from_f64(self.expiry),
            T::one(),
            otm_call,
        );
        let sign = if otm_call { 1. } else { -1. };
        // Price the OTM side. Parity splits the ITM integral at the forward
        // and keeps the selected branch smooth even at an active ATM strike.
        let mut rate = (T::one() + self.slope * k) * vanilla
            + self.slope * self.wing(otm_call, k, smile)? * (sign * 2.);
        if call != otm_call {
            rate += (k - self.adjustment(smile)?) * sign;
        }
        Ok(rate * self.discount)
    }
}

impl<T: Real> LinearTsrCmsPricer<T> {
    fn projection<D: YieldTermStructure<T>, F: YieldTermStructure<T>>(
        &self,
        discount: &D,
        projection: &F,
        tfix: f64,
        tpay: f64,
        times: &[f64],
        smile: &impl Fn(T) -> Result<T, CmsError>,
    ) -> Result<LinearTsr<T>, CmsError> {
        let g = |t: f64| {
            let dt = (t - tfix).max(0.);
            decay_ratio(self.mean_reversion * dt) * dt
        };
        let gpay = g(tpay);
        let mut a = T::zero();
        let mut pv = T::zero();
        let mut gx = T::zero();
        let mut shifted = T::zero();
        let mut last = T::zero();
        for w in times.windows(2) {
            let df = discount.discount_factor(w[1]);
            let f0 = projection.discount_factor(w[0]);
            let f1 = projection.discount_factor(w[1]);
            if ![df, f0, f1]
                .iter()
                .all(|d| d.all_lanes_finite() && d.val() > 0.)
            {
                return Err(CmsError::InvalidValue);
            }
            let weight = df * (w[1] - w[0]);
            let g1 = g(w[1]);
            a += weight;
            pv += df * discount_growth(projection, w[0], f0, w[1], f1);
            gx += weight * g1;
            shifted += weight * (g1 - gpay);
            last = df * g1;
        }
        let discount = discount.discount_factor(tpay);
        if ![a, discount]
            .iter()
            .all(|d| d.all_lanes_finite() && d.val() > 0.)
        {
            return Err(CmsError::InvalidValue);
        }
        let forward = pv / a;
        let denom = forward.mul_add(gx, last);
        if !forward.all_lanes_finite() || !denom.all_lanes_finite() || denom.val() == 0. {
            return Err(CmsError::InvalidValue);
        }
        let slope = shifted / denom;
        let width = smile(forward)? * tfix.sqrt() * 6.;
        if !slope.all_lanes_finite() || !width.all_lanes_finite() {
            return Err(CmsError::InvalidValue);
        }
        Ok(LinearTsr {
            forward,
            slope,
            discount,
            expiry: tfix,
            width,
        })
    }

    fn single_curve<C: YieldTermStructure<T>>(
        &self,
        curve: &C,
        tfix: f64,
        tpay: f64,
        times: &[f64],
        option: Option<(T, bool)>,
        smile: impl Fn(T) -> T,
    ) -> T {
        if times.len() < 2 {
            return T::zero();
        }
        let quote = |k| Ok(smile(k));
        ql_ad::TapeScope::rollback_on_err(|| {
            let p = self.projection(curve, curve, tfix, tpay, times, &quote)?;
            let value = match option {
                Some((k, call)) => p.optionlet(k, call, &quote)?,
                None => p.forward + p.adjustment(&quote)?,
            };
            value
                .all_lanes_finite()
                .then_some(value)
                .ok_or(CmsError::InvalidValue)
        })
        .unwrap_or_else(|_| T::from_f64(f64::NAN))
    }
    pub fn cms_caplet_price<C: YieldTermStructure<T>>(
        &self,
        curve: &C,
        tfix: f64,
        tpay: f64,
        times: &[f64],
        strike: T,
        smile: impl Fn(T) -> T,
    ) -> T {
        self.single_curve(curve, tfix, tpay, times, Some((strike, true)), smile)
    }
    pub fn cms_floorlet_price<C: YieldTermStructure<T>>(
        &self,
        curve: &C,
        tfix: f64,
        tpay: f64,
        times: &[f64],
        strike: T,
        smile: impl Fn(T) -> T,
    ) -> T {
        self.single_curve(curve, tfix, tpay, times, Some((strike, false)), smile)
    }
    pub fn cms_swaplet_rate<C: YieldTermStructure<T>>(
        &self,
        curve: &C,
        tfix: f64,
        tpay: f64,
        times: &[f64],
        smile: impl Fn(T) -> T,
    ) -> T {
        self.single_curve(curve, tfix, tpay, times, None, smile)
    }
    /// Dual-curve Linear TSR convexity-adjusted CMS swaplet rate using separate OIS discounting
    /// (`discount_curve`) and multi-curve floating-leg projection (`forward_curve`).
    pub fn convexity_adjusted_rate_dual_curve<
        D: YieldTermStructure<T>,
        F: YieldTermStructure<T>,
    >(
        &self,
        discount_curve: &D,
        forward_curve: &F,
        tfix: f64,
        tpay: f64,
        times: &[f64],
        smile: impl Fn(T) -> T,
    ) -> T {
        self.try_convexity_adjusted_rate_dual_curve(
            discount_curve,
            forward_curve,
            tfix,
            tpay,
            times,
            smile,
        )
        .expect("valid dual-curve CMS swaplet inputs")
    }

    /// Checked dual-curve Linear TSR convexity-adjusted CMS swaplet rate, rolling back any active
    /// AD tape on error.
    pub fn try_convexity_adjusted_rate_dual_curve<
        D: YieldTermStructure<T>,
        F: YieldTermStructure<T>,
    >(
        &self,
        discount_curve: &D,
        forward_curve: &F,
        tfix: f64,
        tpay: f64,
        times: &[f64],
        smile: impl Fn(T) -> T,
    ) -> Result<T, crate::CmsError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if !self.mean_reversion.all_lanes_finite() || self.mean_reversion.val() < 0.0 {
                return Err(crate::CmsError::InvalidValue);
            }
            if !tfix.is_finite()
                || tfix < 0.0
                || !tpay.is_finite()
                || tpay < tfix
                || times.len() < 2
                || !times.iter().all(|t| t.is_finite() && *t >= 0.0)
                || times[0] < tfix
                || !times.windows(2).all(|w| w[1] > w[0])
            {
                return Err(crate::CmsError::InvalidDates);
            }
            let quote = |k| {
                let v = smile(k);
                if v.all_lanes_finite() && v.val() >= 0. {
                    Ok(v)
                } else {
                    Err(CmsError::InvalidSmile)
                }
            };
            let p = self.projection(discount_curve, forward_curve, tfix, tpay, times, &quote)?;
            let rate = p.forward + p.adjustment(&quote)?;
            if !rate.all_lanes_finite() {
                return Err(CmsError::InvalidValue);
            }
            Ok(rate)
        })
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct MarkovFunctionalSwaptionSpec<T: Real = f64> {
    pub expiry: f64,
    pub payment_times: Vec<f64>,
    pub mean_reversion: T,
    pub atm_normal_vol: T,
    pub sabr_rho: T,
    pub sabr_nu: T,
    pub strike: T,
    pub notional: T,
    pub is_payer: bool,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct MarkovFunctionalValuation<T: Real> {
    pub swaption_npv: T,
    pub digital_call_pv: T,
    pub cms_swaplet_rate: T,
    pub forward_swap_rate: T,
    pub annuity: T,
}

#[derive(Clone, Copy)]
struct HermiteRate<T: Real> {
    c2: T,
    c3: T,
}

impl<T: Real> HermiteRate<T> {
    fn state(self, z: T) -> T {
        z + self.c2 * (z * z - 1.) + self.c3 * z * (z * z - 3.)
    }

    // E[H_n(Z+m)] = m^n for Z standard normal.
    fn mean(self, m: T) -> T {
        m * (T::one() + m * (self.c2 + self.c3 * m))
    }

    // Split a possibly nonmonotone smile at its turning points. Each
    // simple crossing contributes one signed Gaussian half-line.
    fn integrate(
        self,
        terms: &[(T, T)],
        sd: T,
        shift: T,
        payer: bool,
        limit: f64,
    ) -> Result<(T, T), ql_math::MathError> {
        let (a, b) = (self.c2.val(), self.c3.val() * 3.);
        let disc = a.mul_add(a, -b * (1. - b));
        let mut cuts = vec![-limit];
        if disc > 0. && b > 0. {
            let q = -a - disc.sqrt().copysign(a);
            let mut turns = [q / b, (1. - b) / q];
            turns.sort_by(f64::total_cmp);
            for z in turns {
                if z.abs() < limit {
                    cuts.push(z);
                }
            }
        }
        cuts.push(limit);
        let f = |z: T| self.state(z) + shift;
        let value = |z: f64| ql_ad::TapeScope::probe(|| f(T::from_f64(z)).val());
        let mut crossings = Vec::with_capacity(3);
        for span in cuts.windows(2) {
            let (lo, hi) = (span[0], span[1]);
            let (l, h) = (value(lo), value(hi));
            if (l < 0. && h > 0.) || (l > 0. && h < 0.) {
                let root = ql_math::brent_solve_ad_analytic(
                    f,
                    |z| {
                        (
                            T::one() + self.c2 * (2. * z) + self.c3 * (3. * (z * z - 1.)),
                            2. * (a + b * z),
                        )
                    },
                    lo,
                    hi,
                    1e-14,
                    128,
                )?;
                crossings.push((root, (h - l).signum()));
            }
        }
        let left_call = crossings
            .first()
            .map_or_else(|| value(0.) > 0., |&(_, d)| d < 0.);
        let right_put = crossings.last().map_or(!left_call, |&(_, d)| d < 0.);
        let mut premium = T::zero();
        let mut digital = T::zero();
        for &(cash, m) in terms {
            if left_call {
                digital += cash;
            }
            if (payer && left_call) || (!payer && right_put) {
                let sign = if payer { 1. } else { -1. };
                premium += cash * (self.mean(m) + shift) * sign;
            }
            // Translate the cubic to Z = z-m. At each root replace the
            // constant term by the root identity. The truncated moments
            // then reduce to the normal option price and its delta.
            let q = self.c2 + self.c3 * m * 3.;
            let l = T::one() + self.c2 * m * 2. + self.c3 * m * m * 3.;
            for &(z, direction) in &crossings {
                let u = z - m;
                let (price, delta, d) = if u.val().abs() <= 8. {
                    let d = cash * (-u).norm_cdf();
                    let delta = if payer { d } else { -cash * u.norm_cdf() };
                    (cash * u.norm_pdf() - u * delta, delta, d)
                } else {
                    let greeks = |pay| {
                        ql_vol::bachelier_greeks(-u, T::zero(), T::one(), T::one(), cash, pay)
                    };
                    let (price, delta, ..) = greeks(payer);
                    (price, delta, if payer { delta } else { greeks(true).1 })
                };
                digital += d * direction;
                premium += ((l + q * u + self.c3 * (u * u - 1.)) * price
                    + (q + self.c3 * u * 2.) * delta)
                    * direction;
            }
        }
        // A double root has zero mass. A moving tangency has a singular
        // density, although the vanilla price and its first derivative exist.
        for &z in &cuts[1..cuts.len() - 1] {
            if value(z) == 0. {
                let gap = f(T::from_f64(z));
                let nan = ql_ad::ScaledJetCoeff::from_f64(f64::NAN);
                premium += T::lift_jet2_fn(
                    &[gap],
                    0.,
                    |_| ql_ad::ScaledJetCoeff::from_f64(0.),
                    |_, _| nan,
                );
                digital += T::lift_jet2_fn(&[gap], 0., |_| nan, |_, _| nan);
            }
        }
        Ok((premium * sd, digital))
    }

    fn quadrature(self, terms: &[(T, T)], sd: T, shift: T, payer: bool, n: usize) -> (T, T) {
        let Ok(rule) = ql_math::probabilist_gauss_hermite(n.clamp(8, 32)) else {
            return (T::from_f64(f64::NAN), T::from_f64(f64::NAN));
        };
        let mut premium = T::zero();
        let mut digital = T::zero();
        for &(cash, m) in terms {
            for (&z, &w) in rule.nodes().iter().zip(rule.weights()) {
                let diff = self.state(m + z) + shift;
                premium += cash * w * (if payer { diff } else { -diff }).max_val(T::zero());
                if diff.val() >= 0. {
                    digital += cash * if diff.val() > 0. { w } else { 0.5 * w };
                }
            }
        }
        (premium * sd, digital)
    }
}

/// One-factor cubic Hermite swap-rate approximation. Deflated coupons form
/// a mixture of shifted standard normals. Integrate the exercise regions by
/// truncated moments, with the requested 8–32 point Gauss–Hermite fallback
/// if a crossing cannot be resolved.
pub fn price_markov_functional_1f<T: Real>(
    spec: &MarkovFunctionalSwaptionSpec<T>,
    curve: &impl YieldTermStructure<T>,
    n_gauss_hermite: usize,
) -> MarkovFunctionalValuation<T> {
    let te = spec.expiry.max(0.);
    let mut annuity = T::zero();
    let mut last = te;
    let mut end_df = T::one();
    let mut terms = Vec::with_capacity(spec.payment_times.len());
    for &t in &spec.payment_times {
        if t <= last {
            continue;
        }
        end_df = curve.discount_factor(t);
        let weight = end_df * (t - last);
        annuity += weight;
        terms.push((t, weight));
        last = t;
    }
    if annuity.val() <= 0. {
        return MarkovFunctionalValuation {
            swaption_npv: T::zero(),
            digital_call_pv: T::zero(),
            cms_swaplet_rate: T::zero(),
            forward_swap_rate: T::zero(),
            annuity: T::zero(),
        };
    }
    let start_df = curve.discount_factor(te);
    let forward = if (start_df.val() - end_df.val()).abs() <= 0.5 * end_df.val() {
        discount_growth(curve, te, start_df, last, end_df) * (end_df / annuity)
    } else {
        (start_df - end_df) / annuity
    };
    let sd = spec.atm_normal_vol * te.sqrt();
    let gap = forward - spec.strike;
    let cash = spec.notional * annuity;
    let v = spec.sabr_nu * te.sqrt();
    let rate = HermiteRate {
        c2: spec.sabr_rho * v * 0.5,
        c3: v * v / 6.,
    };
    let tilt = |t: f64| {
        let dt = last - t;
        sd * (-spec.mean_reversion * (t - te)).exp() * decay_ratio(spec.mean_reversion * dt) * dt
    };
    let mut mean = T::zero();
    let mut mixture = Vec::with_capacity(terms.len());
    for (t, w) in terms {
        let m = tilt(t);
        mean += (w / annuity) * rate.mean(m);
        mixture.push((spec.notional * w, m));
    }
    let terminal_tilt = tilt(te);
    let cms = forward + sd * (rate.mean(terminal_tilt) - mean);
    let atm_vega = sd.val() == 0. && gap.val() == 0. && sd.has_nonzero_derivative_lanes();
    let (price, digital) = if !atm_vega && (sd.val() <= 0. || !(gap.val() / sd.val()).is_finite()) {
        let payoff = if spec.is_payer { gap } else { -gap };
        let digital = if gap.val() > 0. {
            cash
        } else if gap.val() < 0. {
            T::zero()
        } else {
            cash * 0.5
        };
        (cash * payoff.max_val(T::zero()), digital)
    } else {
        let shift = if sd.val() == 0. {
            -mean
        } else {
            gap / sd - mean
        };
        let limit = terminal_tilt.val().abs() + 64.;
        let (pv, digital) = ql_ad::TapeScope::rollback_on_err(|| {
            rate.integrate(&mixture, sd, shift, spec.is_payer, limit)
        })
        .unwrap_or_else(|_| rate.quadrature(&mixture, sd, shift, spec.is_payer, n_gauss_hermite));
        (pv, if sd.val() == 0. { cash * 0.5 } else { digital })
    };
    MarkovFunctionalValuation {
        swaption_npv: price,
        digital_call_pv: digital,
        cms_swaplet_rate: cms,
        forward_swap_rate: forward,
        annuity,
    }
}
