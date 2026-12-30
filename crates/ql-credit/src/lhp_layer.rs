//! Constant-correlation Vasicek LHP layers in original pool units.
use crate::{
    TrancheError as E,
    cdo::vasicek_lhp_closed_form_base_tranche_loss_with_lgd as equity_lgd,
    lhp_risk::{
        conditional_log_mean, cut_probit, factor_cut, lhp_quantile_span, log_add, log_excess,
        log_panel, log_sf, probit,
    },
};
use ql_ad::{Jet2Term, Real, ScaledJetCoeff as Coeff, TapeScope};
use ql_math::quadrature::gauss_legendre;

type Result<T> = std::result::Result<T, E>;
const LOG_N: f64 = 0.918_938_533_204_672_7;
fn lpdf(x: f64) -> f64 {
    (-0.5 * x) * x - LOG_N
}
fn coeff(x: f64, log: f64) -> Coeff {
    if x == 0. || log < -16_384. {
        return Coeff::ZERO;
    }
    if !x.is_finite() || !log.is_finite() {
        return Coeff::from_f64(x * log.exp());
    }
    Coeff::from_log_product(x, log)
}

fn valid<T: Real>(p: T, r: T, rho: T, a: T, d: T) -> bool {
    [p, r, rho, a, d]
        .iter()
        .all(|v| v.all_lanes_finite() && (0. ..=1.).contains(&v.val()))
        && a.val() <= d.val()
}

/// Expected loss in `[attachment, detachment]`, in units of original pool face.
/// Inputs are unit fractions and `rho` is asset correlation. Active risk at a
/// singular endpoint or deterministic cap kink returns `UndefinedRisk`.
pub fn try_gaussian_lhp_expected_tranche_loss<T: Real>(
    pd: T,
    recovery: T,
    rho: T,
    attachment: T,
    detachment: T,
) -> Result<T> {
    TapeScope::rollback_on_err(|| layer(pd, recovery, rho, attachment, detachment, false, 1.))
}
/// The corresponding fraction of layer face. Positive widths are normalized
/// directly, including when the raw pool loss would underflow. An empty,
/// fixed layer has zero loss by convention.
pub fn try_gaussian_lhp_expected_tranche_loss_fraction<T: Real>(
    pd: T,
    recovery: T,
    rho: T,
    attachment: T,
    detachment: T,
) -> Result<T> {
    TapeScope::rollback_on_err(|| layer(pd, recovery, rho, attachment, detachment, true, 1.))
}

// Keep the monetary scale in the integration and its analytic jet. A
// normalized layer probability may itself be smaller than the f64 range.
pub(crate) fn currency<T: Real>(p: T, r: T, rho: T, a: T, d: T, face: T) -> Result<T> {
    if !face.all_lanes_finite() {
        return Err(E::Domain);
    }
    let exp = (((face.val().abs().to_bits() >> 52) as i32) - 1023).max(0);
    let scale = f64::from_bits(((exp + 1023) as u64) << 52);
    TapeScope::rollback_on_err(|| {
        let v = layer(p, r, rho, a, d, false, scale)?;
        // Contract with the original face; a tiny active face lane divided by
        // the scale could vanish before a product or mixed derivative revives it.
        let cash = T::lift_jet2_fn(
            &[v, face],
            v.val() * (face.val() / scale),
            |i| {
                Coeff::from_f64(if i == 0 { face.val() } else { v.val() })
                    .scale_exp2(-i64::from(exp))
            },
            |i, k| {
                if i == k {
                    Coeff::ZERO
                } else {
                    Coeff::from_f64(1.).scale_exp2(-i64::from(exp))
                }
            },
        );
        cash.all_lanes_finite().then_some(cash).ok_or(E::Numerical)
    })
}

fn layer<T: Real>(p: T, r: T, rho: T, a: T, d: T, fraction: bool, scale: f64) -> Result<T> {
    if !valid(p, r, rho, a, d) {
        return Err(E::Domain);
    }
    if a.shares_recorded_node(&d) {
        return Ok(T::zero());
    }
    layer_with_lgd(p, T::one() - r, rho, a, d, fraction, scale)
}

// An input LGD need not survive a round trip through recovery.
pub(crate) fn fraction_with_lgd<T: Real>(p: T, g: T, rho: T, a: T, d: T) -> Result<T> {
    if !valid(p, g, rho, a, d) {
        return Err(E::Domain);
    }
    TapeScope::rollback_on_err(|| layer_with_lgd(p, g, rho, a, d, true, 1.))
}

fn layer_with_lgd<T: Real>(
    p: T,
    g: T,
    rho: T,
    a: T,
    d: T,
    fraction: bool,
    scale: f64,
) -> Result<T> {
    let w = d - a;
    let den = if fraction { w } else { T::from_f64(1. / scale) };
    let checked = |x: T| x.all_lanes_finite().then_some(x).ok_or(E::Numerical);
    if w.val() == 0. {
        return if w.has_nonzero_derivative_lanes() {
            Err(E::UndefinedRisk)
        } else {
            Ok(T::zero())
        };
    }
    if a.val() > g.val() || g.val() == 0. && !g.has_nonzero_derivative_lanes() {
        return Ok(T::zero());
    }
    if a.val() == 0.
        && !a.has_nonzero_derivative_lanes()
        && (d.val() > g.val() || d.val() == g.val() && !(d - g).has_nonzero_derivative_lanes())
    {
        return checked(p * (g / den));
    }
    if g.val() == 0. && g.has_nonzero_derivative_lanes()
        || (p.val() == 0. || p.val() == 1.) && p.has_nonzero_derivative_lanes()
        || (rho.val() == 0. || rho.val() == 1.) && rho.has_nonzero_derivative_lanes()
    {
        return Err(E::UndefinedRisk);
    }
    if p.val() == 0. {
        return Ok(T::zero());
    }
    let cw = w * scale;
    let capped = |x: T| -> Result<T> {
        if x.val() == 0. && x.has_nonzero_derivative_lanes()
            || x.val() == cw.val() && (x - cw).has_nonzero_derivative_lanes()
        {
            return Err(E::UndefinedRisk);
        }
        if x.val() <= 0. {
            Ok(T::zero())
        } else if x.val() >= cw.val() {
            Ok(if fraction { T::one() } else { cw })
        } else {
            checked(if fraction { x / den } else { x })
        }
    };
    if p.val() == 1. || rho.val() == 1. {
        return checked(capped((g - a) * scale)? * p);
    }
    if rho.val() == 0. {
        // A subnormal pool-unit numerator can round onto either clip.
        // Normalize the interior value and its derivatives before rounding.
        if fraction && (w.val() < f64::MIN_POSITIVE || p.val() * g.val() < f64::MIN_POSITIVE) {
            let wide = Coeff::from_f64;
            let n = wide(g.val()) * p.val() - wide(a.val());
            let excess = n - wide(w.val());
            if n.hi < 0. || excess.hi > 0. {
                return Ok(if n.hi < 0. { T::zero() } else { T::one() });
            }
            if n.hi > 0. && excess.hi < 0. {
                let inv = wide(1.) / w.val();
                let q = n * inv;
                let grad = [inv * p.val(), inv * g.val(), -inv, -inv * q];
                return checked(T::lift_jet2_fn(
                    &[g, p, a, w],
                    q.to_f64(),
                    |i| grad[i],
                    |i, j| match (i.min(j), i.max(j)) {
                        (0, 1) => inv,
                        (3, 3) => -grad[3] * inv * 2.,
                        (i, 3) => -grad[i] * inv,
                        _ => Coeff::ZERO,
                    },
                ));
            }
        }
        let z = g * (p * scale) - a * scale;
        let value = g.val().mul_add(p.val() * scale, -a.val() * scale);
        return capped((z - z.val()) + value);
    }
    if (a.val() == g.val() || d.val() == g.val())
        && (rho.val() > 0.5 || rho.val() == 0.5 && p.val() >= 0.5)
        && T::needs_second_order()
        && ((a.val() == g.val() && (a - g).has_nonzero_derivative_lanes())
            || (d.val() == g.val() && (d - g).has_nonzero_derivative_lanes()))
    {
        return Err(E::UndefinedRisk);
    }
    if a.val() >= g.val() {
        return Ok(T::zero());
    }
    if a.val() == 0. && a.has_nonzero_derivative_lanes() {
        return Err(E::UndefinedRisk);
    }
    let b = d.min_val(g);
    // This existing positive bivariate formula also has scaled analytic jets.
    if a.val() == 0.
        && !fraction
        && p.val() > 1e-100
        && b.val() > 1e-100
        && b.val() < g.val() * (1. - 1e-12)
        && (rho.val() > 1e-5 || g.val().mul_add(p.val(), -b.val()).abs() > 1e-4 * g.val())
        && (scale == 1. || p.val().min(b.val() / g.val()) > 1e-80)
    {
        return checked(equity_lgd(p, g, b, rho) * scale);
    }
    let law = Law::new(p.val(), g.val(), rho.val(), a.val(), b.val());
    let la = law.log_average(scale.ln())?;
    let width = b.val() - a.val();
    let ratio = width / den.val();
    let lv = la + width.ln() - den.val().ln();
    let value = if la > -700. {
        la.exp() * ratio
    } else {
        lv.exp()
    };
    if ![p, g, rho, a, d]
        .iter()
        .any(Real::has_nonzero_derivative_lanes)
    {
        return checked(T::from_f64(value));
    }
    let j = law.jet();
    let moving_width = (fraction || g.has_nonzero_derivative_lanes())
        && (a.has_nonzero_derivative_lanes()
            || d.has_nonzero_derivative_lanes()
            || g.has_nonzero_derivative_lanes());
    if d.val() < g.val()
        && (T::derivative_order() > 2 || moving_width)
        && w.val() <= 0.8 * a.val().min(g.val() - d.val())
        && (law.z[1] - law.z[0]).abs() * (1. + law.z[0].abs().max(law.z[1].abs())) <= 6.
        && lhp_quantile_span(law.g, law.lo, law.hi) * (1. + law.b[0].abs().max(law.b[1].abs()))
            <= 2.
    {
        return checked(law.centered(&j, [p, rho, a, d, g], (la, value), fraction, scale.ln()));
    }
    // On a nearly exhausted layer the missing loss, not one minus the
    // rounded occupancy, carries the strike/recovery Greeks.
    let short = law.z[1] < -2. && (T::derivative_order() > 2 || moving_width);
    let (lv, v0) = if short {
        let l = law.log_factor_mean(scale.ln(), true)? + width.ln() - den.val().ln();
        (l, -l.exp())
    } else {
        (lv, value)
    };
    let base = if short && !fraction {
        w * scale
    } else {
        T::from_f64(if short { 1. } else { 0. })
    };
    let xs = [
        p,
        rho,
        a / g,
        if d.val() >= g.val() { T::one() } else { d / g },
        g,
        den,
    ];
    checked(base + lift_layer(xs, &j, short, lv, v0))
}

// Bivariate normal probability on the strip lo < Y < hi in PD units.
// Reflect the PD threshold for a shortfall or the strike for a senior tail.
pub(crate) fn nested_layer<T: Real>(xs: [T; 6], short: bool, value: f64) -> T {
    let [p, rho, lo, hi, g, den] = xs;
    let log_scale = g.ln() - den.ln();
    let senior = !short && (hi.val() == 1. || lo.val() > p.val());
    let a = ql_math::inv_norm_cdf(p);
    let s = (T::one() - rho).sqrt();
    let cap = |k: T| {
        if k.val() == 0. && !senior || k.val() == 1. && senior {
            return T::zero();
        }
        let b = ql_math::inv_norm_cdf(k);
        ql_math::scaled_bivariate_normal_cdf(
            log_scale,
            if short { -a } else { a },
            if senior { -b } else { b },
            if short || senior { -s } else { s },
            rho.val().sqrt(),
        )
    };
    let strip = if short || senior {
        cap(lo) - cap(hi)
    } else {
        cap(hi) - cap(lo)
    };
    T::from_f64(value) + (strip - strip.val())
}

fn lift_layer<T: Real>(xs: [T; 6], j: &Jet, short: bool, lv: f64, v0: f64) -> T {
    if T::derivative_order() > 2 {
        return nested_layer(xs, short, v0);
    }
    let sign = if short { -1. } else { 1. };
    let (lg, lw) = (xs[4].val().ln(), xs[5].val().ln());
    T::lift_jet2_fn(
        &xs,
        v0,
        |i| match i {
            4 => coeff(sign, lv - lg),
            5 => coeff(-sign, lv - lw),
            _ => j.grad_short(i, lg - lw, short),
        },
        |i, k| {
            let (i, k) = (i.min(k), i.max(k));
            match (i, k) {
                (4, 4) => Coeff::ZERO,
                (4, 5) => coeff(-sign, lv - lg - lw),
                (5, 5) => coeff(2. * sign, lv - 2. * lw),
                (_, 4) => j.grad_short(i, -lw, short),
                (_, 5) => -j.grad_short(i, lg - 2. * lw, short),
                _ => j.hess(i, k, lg - lw),
            }
        },
    )
}

// Remaining fraction of [0,d]. A nearly exhausted equity tranche still
// identifies a correlation through this amount when its loss rounds to one.
pub(crate) fn equity_shortfall_fraction<T: Real>(p: T, g: T, rho: T, d: T) -> Result<T> {
    TapeScope::rollback_on_err(|| {
        if !valid(p, g, rho, T::zero(), d) || !(d.val() > 0. && d.val() < g.val()) {
            return Err(E::Domain);
        }
        if p.val() == 0. || p.val() == 1. || rho.val() == 0. || rho.val() == 1. {
            return Ok(T::one() - fraction_with_lgd(p, g, rho, T::zero(), d)?);
        }
        let law = Law::new(p.val(), g.val(), rho.val(), 0., d.val());
        let lv = law.log_factor_mean(0., true)?;
        let value = if [p, g, rho, d]
            .iter()
            .any(Real::has_nonzero_derivative_lanes)
        {
            -lift_layer(
                [p, rho, T::zero(), d / g, g, d],
                &law.jet(),
                true,
                lv,
                -lv.exp(),
            )
        } else {
            T::from_f64(lv.exp())
        };
        value
            .all_lanes_finite()
            .then_some(value)
            .ok_or(E::Numerical)
    })
}

struct Law {
    p: f64,
    g: f64,
    r: f64,
    a: f64,
    v: f64,
    s: f64,
    lo: f64,
    hi: f64,
    b: [f64; 2],
    z: [f64; 2],
}
impl Law {
    fn new(p: f64, g: f64, r: f64, lo: f64, hi: f64) -> Self {
        let a = probit(p);
        let b = [cut_probit(g, lo, 0.), cut_probit(g, hi, 0.)];
        let z = [
            factor_cut(p, a, g, r, lo, 0.),
            factor_cut(p, a, g, r, hi, 0.),
        ];
        Self {
            p,
            g,
            r,
            a,
            v: r.sqrt(),
            s: (1. - r).sqrt(),
            lo,
            hi,
            b,
            z,
        }
    }
    fn log_average(&self, out_scale: f64) -> Result<f64> {
        let w = self.hi - self.lo;
        // Use the ordinary pair of analytic base caps only if their difference
        // is well conditioned. The senior fallback never subtracts two base PVs.
        if self.p > 1e-120 && w > 1e-7 * self.g && (self.lo == 0. || self.r > 1e-8) {
            let h = equity_lgd(self.p, self.g, self.hi, self.r);
            let l = if self.lo == 0. {
                0.
            } else {
                equity_lgd(self.p, self.g, self.lo, self.r)
            };
            if h - l > 0.05 * h && h - l <= w && (h - l).is_normal() {
                return Ok(((h - l) / w).ln());
            }
        }
        let (za, zd) = (self.z[0], self.z[1]);
        if za > 0. && log_sf(za) + out_scale < -756. {
            return Ok(f64::NEG_INFINITY);
        }
        if zd <= -9. {
            return Ok(0.);
        }
        let span = lhp_quantile_span(self.g, self.lo, self.hi);
        if za.is_finite()
            && zd.is_finite()
            && span * (1. + self.b[0].abs().max(self.b[1].abs())) < 0.25
            && (self.s / self.v * span) * (1. + za.abs().max(zd.abs())) < 1.
        {
            // Strike-space quadrature: no rounded (lo+x*w) is passed to the cut.
            let peak = log_sf(za);
            let avg = rule(0., 1., 16, |x| {
                let (k, l) = if x <= 0.5 {
                    (self.lo, x * w)
                } else {
                    (self.hi, -(1. - x) * w)
                };
                (log_sf(factor_cut(self.p, self.a, self.g, self.r, k, l)) - peak).exp()
            });
            return Ok((peak + avg.ln()).min(0.));
        }
        self.log_factor_mean(out_scale, false)
    }
    // Capped mass and monotone conditional ramp; for a shortfall, reflect
    // both normal factors rather than subtracting two saturated moments.
    fn log_factor_mean(&self, out_scale: f64, short: bool) -> Result<f64> {
        let w = self.hi - self.lo;
        let (za, zd, a) = if short {
            (-self.z[1], -self.z[0], -self.a)
        } else {
            (self.z[0], self.z[1], self.a)
        };
        if self.s < 1e-3 {
            let b = if short {
                [-self.b[1], -self.b[0]]
            } else {
                self.b
            };
            return conditional_log_mean(b, a, self.v, self.s, f64::NEG_INFINITY, 0.);
        }
        let mut logsum = log_sf(zd);
        let limit = (2. * (756. + out_scale)).sqrt();
        let l = za.max(-limit);
        let h = zd.min(limit);
        if l < h {
            let mut cuts = vec![l, h];
            for i in -28..=28 {
                let z = (2 * i) as f64;
                if l < z && z < h {
                    cuts.push(z);
                }
                let z = (self.s * z - a) / self.v;
                if l < z && z < h {
                    cuts.push(z);
                }
            }
            cuts.sort_by(f64::total_cmp);
            cuts.dedup();
            for pair in cuts.windows(2) {
                let (l, h) = (pair[0], pair[1]);
                let m = 0.0_f64.clamp(l, h);
                if (h - l).ln() + lpdf(m) + self.log_ramp(h, w, short) + out_scale > -756. {
                    logsum = log_add(
                        logsum,
                        log_panel(&|z| self.log_ramp(z, w, short) + lpdf(z), l, h, 0)?,
                    );
                }
            }
        }
        if logsum <= 2e-12 {
            Ok(logsum.min(0.))
        } else {
            Err(E::Numerical)
        }
    }
    fn log_ramp(&self, z: f64, width: f64, short: bool) -> f64 {
        let (a, b, floor, lo, upper) = if short {
            (-self.a, -self.b[1], -self.z[1], self.g - self.hi, self.hi)
        } else {
            (self.a, self.b[0], self.z[0], self.lo, self.g - self.lo)
        };
        let u = self.v.mul_add(z, a) / self.s;
        let du = (self.v / self.s) * (z - floor);
        if b.is_finite() && du > 0. && du * (1. + b.abs()) < 0.12 {
            let lm = lpdf(b) + du.ln() + self.g.ln() - width.ln();
            let m = b + du * 0.5;
            return (lm - 0.5 * (m + b) * (du * 0.5) + local_mass_correction(m, du).ln()).min(0.);
        }
        if lo == 0. {
            return (self.g.ln() + log_sf(-u) - width.ln()).min(0.);
        }
        let q = if u >= 0. {
            (-self.g).mul_add((-u).norm_cdf(), upper)
        } else {
            self.g.mul_add(u.norm_cdf(), -lo)
        };
        // Preserve the ramp before division. Rounding a subnormal
        // numerator first would introduce jumps inside a smooth panel.
        if q < f64::MIN_POSITIVE {
            return (log_excess(u, self.g, lo, upper) - width.ln()).min(0.);
        }
        (q / width).min(1.).ln()
    }
    // Work in strip-center/half-width coordinates when moving strikes would
    // subtract nearly equal tails. Write Q=∫₀¹ [F(m+hx)+F(m−hx)]/2 dx,
    // where m,h are in conditional-PD units. Integration by parts gives
    // Q_h=h/2 ∫₀¹(1−x²) mean(F'') dx even if Q_h is sub-ulp beside Q_m.
    fn centered<T: Real>(
        &self,
        j: &Jet,
        xs: [T; 5],
        prices: (f64, f64),
        fraction: bool,
        out_scale: f64,
    ) -> T {
        let [p, rho, a, d, g] = xs;
        let width = d - a;
        let w = width.val();
        let m = (a + width * 0.5) / g;
        let h = width / (g * 2.);
        let scale = if fraction { 0. } else { w.ln() + out_scale };
        let (la, value) = prices;
        if T::derivative_order() > 2 {
            // Integrate the tail probability directly across the narrow layer.
            // Keep the compensated factor cut when the strikes are adjacent.
            let alpha = ql_math::inv_norm_cdf(p);
            let v = rho.sqrt();
            let s = (T::one() - rho).sqrt();
            let rule = gauss_legendre(16);
            let mut mean = T::zero();
            for (&x, &weight) in rule.nodes().iter().zip(rule.weights()) {
                let b = if m.val() < 0.5 {
                    ql_math::inv_norm_cdf(m + h * x)
                } else {
                    -ql_math::inv_norm_cdf((g - d) / g + h * (1. - x))
                };
                let z = factor_cut(self.p, self.a, self.g, self.r, self.lo, 0.5 * (1. + x) * w);
                let gap = s * b - alpha;
                let cut = ((gap - gap.val()) + z * self.v) / v;
                mean += (-cut).norm_cdf() * (0.5 * weight);
            }
            let active = if fraction {
                mean
            } else {
                mean * width * out_scale.exp()
            };
            return T::from_f64(value) + (active - active.val());
        }
        let inp = [p, rho, m, h, if fraction { T::one() } else { width }];
        let lg = self.g.ln() - w.ln();
        let mut terms = Vec::with_capacity(17);
        let mut base = Jet2Term::zero();
        for i in 0..2 {
            base.grad[i] = j.grad(i, lg + scale);
            for k in 0..=i {
                base.hess[i][k] = j.hess(i, k, lg + scale);
                base.hess[k][i] = base.hess[i][k];
            }
            if !fraction {
                base.hess[4][i] = j.grad(i, lg + out_scale);
                base.hess[i][4] = base.hess[4][i];
            }
        }
        if !fraction {
            base.grad[4] = coeff(1., la + out_scale);
        }
        terms.push(base);
        let q = gauss_legendre(16);
        let b0 = cut_probit(self.g, self.lo, w * 0.5);
        let (ls, lv) = (self.s.ln(), self.v.ln());
        for (&node, &weight) in q.nodes().iter().zip(q.weights()) {
            let x = (1. + node) * 0.5;
            let weight = (weight * 0.5).ln();
            let step = (1. - x) * 0.5 * w;
            let mut b =
                0.5 * (cut_probit(self.g, self.lo, step) + cut_probit(self.g, self.hi, -step));
            let rb = (0.5 * x * w / self.g) / b0.norm_pdf();
            let db = if rb * (1. + b0.abs()) < 0.003 {
                rb * (1.
                    + ((1. + 2. * b0 * b0) / 6.) * rb * rb
                    + ((7. + 46. * b0 * b0 + 24. * b0.powi(4)) / 120.) * rb.powi(4))
            } else {
                0.5 * (cut_probit(self.g, self.hi, -step) - cut_probit(self.g, self.lo, step))
            };
            let mut z = 0.5
                * (factor_cut(self.p, self.a, self.g, self.r, self.lo, step)
                    + factor_cut(self.p, self.a, self.g, self.r, self.hi, -step));
            if let Some(dm) = self.mean_displacement(x) {
                b = self.a + dm;
                z = self.s * (dm / self.v) - self.a * (self.v / (1. + self.s));
            }
            let dz = self.s * (db / self.v);
            let dy = db / self.v;
            let y = if self.r < 0.5 {
                (z + self.a * self.v) / self.s
            } else {
                (-self.s).mul_add(self.a, b) / self.v
            };
            let log_ratio = 0.5 * ((b - z) * (b + z) + (db - dz) * (db + dz)) + weight;
            let t1 = b * db - z * dz;
            let (c, s) = (t1.cosh(), t1.sinh());
            // Even/odd parts of φ(z)/φ(b), multiplied by z or by
            // 1−szy for the mixed PD and correlation derivatives.
            let (ey, oy) = (1. - self.s * (z * y + dz * dy), -self.s * (z * dy + dz * y));
            let log_curve = log_ratio + ls - lv + LOG_N + 0.5 * (b * b + db * db);
            let t2 = t1 + b * db;
            let (c2, s2) = (t2.cosh(), t2.sinh());
            // Use 1−2ρ directly: squaring sqrt(ρ) independently would
            // manufacture curvature for p=ρ=1/2 (uniform pool loss).
            let dm = if self.r >= 0.1 {
                (2. * self.r - 1.).mul_add(b, self.s * self.a) / self.r
            } else {
                (-self.s / self.v).mul_add(z, b)
            };
            let dd = ((2. * self.r - 1.) / self.v) * (db / self.v);
            let even2 = -(dm * c2 + dd * s2);
            let odd2 = -(dm * s2 + dd * c2);
            let mut term = Jet2Term::zero();
            let gm = |l| coeff(-c, log_ratio + ls - lv + l);
            let gh = |l| {
                coeff(
                    0.5 * (1. - x * x) * even2,
                    log_curve + w.ln() - (2. * self.g).ln() + l,
                )
            };
            term.grad[2] = gm(scale);
            term.grad[3] = gh(scale);
            if !fraction {
                term.hess[2][4] = gm(out_scale);
                term.hess[3][4] = gh(out_scale);
            }
            term.hess[2][2] = coeff(even2, log_curve + scale);
            term.hess[2][3] = coeff(x * odd2, log_curve + scale);
            term.hess[3][3] = coeff(x * x * even2, log_curve + scale);
            let lp = log_ratio + ls - 2. * lv - lpdf(self.a) + scale;
            term.hess[0][2] = coeff(-(z * c + dz * s), lp);
            term.hess[0][3] = coeff(-x * (z * s + dz * c), lp);
            let lr = log_ratio - ls - 3. * lv + scale;
            term.hess[1][2] = coeff(0.5 * (ey * c + oy * s), lr);
            term.hess[1][3] = coeff(0.5 * x * (ey * s + oy * c), lr);
            for i in 0..5 {
                for k in 0..i {
                    term.hess[i][k] = term.hess[k][i];
                }
            }
            terms.push(term);
        }
        T::lift_jet2_terms(&inp, value, &terms)
    }
    // Mean inverse-normal displacement about PD at symmetric points inside
    // the strip. Its curvature can be the leading term when the mean is close.
    fn mean_displacement(&self, x: f64) -> Option<f64> {
        let pdf = self.a.norm_pdf();
        if self.r >= 1e-6 || pdf <= 1e-240 {
            return None;
        }
        let gp = self.g * self.p;
        let residual = (-self.g).mul_add(self.p, gp);
        let w = self.hi - self.lo;
        let m = ((self.lo - gp) + 0.5 * w + residual) / self.g / pdf;
        let h = 0.5 * x * w / self.g / pdf;
        if (m.abs() + h) * (1. + self.a.abs()) >= 1e-5 {
            return None;
        }
        Some(
            m + 0.5 * self.a * (m * m + h * h)
                + ((2. * self.a * self.a + 1.) / 6.) * m * (m * m + 3. * h * h),
        )
    }
    fn jet(&self) -> Jet {
        let (mut y1, mut y2) = (0., 0.);
        for (i, y) in [&mut y1, &mut y2].into_iter().enumerate() {
            *y = if self.b[i].is_infinite() {
                self.b[i]
            } else if self.r < 0.5 {
                (self.z[i] + self.a * self.v) / self.s
            } else {
                (-self.s).mul_add(self.a, self.b[i]) / self.v
            };
        }
        let dy = lhp_quantile_span(self.g, self.lo, self.hi) / self.v;
        let mut mid = 0.5 * y1 + 0.5 * y2;
        if let Some(dm) = self.mean_displacement(1.) {
            mid = (dm + self.a * (self.r / (1. + self.s))) / self.v;
        }
        Jet::new(self, [y1, y2], dy, mid)
    }
}

fn local_mass_correction(m: f64, d: f64) -> f64 {
    let l2 = (m * d).powi(2);
    let d2 = d * d;
    1. + (l2 - d2) / 24.
        + (l2 * l2 - 6. * d2 * l2 + 3. * d2 * d2) / 1920.
        + (l2 * l2 * l2 - 15. * d2 * l2 * l2 + 45. * d2 * d2 * l2 - 15. * d2 * d2 * d2) / 322560.
}
fn rule(l: f64, h: f64, n: usize, f: impl Fn(f64) -> f64) -> f64 {
    let r = gauss_legendre(n);
    let mid = l * 0.5 + h * 0.5;
    let half = 0.5 * (h - l);
    half * r
        .nodes()
        .iter()
        .zip(r.weights())
        .map(|(&x, &w)| w * f(half.mul_add(x, mid)))
        .sum::<f64>()
}
struct Jet {
    a: f64,
    b: [f64; 2],
    z: [f64; 2],
    y: [f64; 2],
    v: f64,
    s: f64,
    log_mass: f64,
    log_phi: f64,
    dm: [f64; 3],
}
impl Jet {
    fn new(l: &Law, y: [f64; 2], dy: f64, mid: f64) -> Self {
        let [a, b] = y;
        let peak = lpdf(a).max(lpdf(b));
        let (dm, log_mass) = if peak < -16000. {
            (
                [0.; 3],
                if a < 0. && b > 0. {
                    0.
                } else {
                    f64::NEG_INFINITY
                },
            )
        } else if mid.is_finite() && dy.is_finite() && dy * (1. + mid.abs()) < 0.12 {
            let d = dy * 0.5;
            let x = mid * d;
            let log_phi = lpdf(mid) - 0.5 * d * d;
            // Relative to the geometric mean of the endpoint densities.
            let x2 = x * x;
            let sinc = 1. + x2 * (1. / 6. + x2 * (1. / 120. + x2 * (1. / 5040. + x2 / 362880.)));
            let cs = x2 * (1. / 3. + x2 * (1. / 30. + x2 * (1. / 840. + x2 / 45360.)));
            let ratio = (log_phi - peak).exp();
            let dm = [
                -dy * mid * sinc,
                dy * ((1. - mid * mid) * sinc + cs),
                dy * mid * ((2. - mid * mid - d * d) * sinc + 2. * cs),
            ]
            .map(|z| z * ratio);
            (
                dm,
                lpdf(mid) + dy.ln() + local_mass_correction(mid, dy).ln(),
            )
        } else {
            let u = if a.is_finite() {
                (lpdf(a) - peak).exp()
            } else {
                0.
            };
            let v = if b.is_finite() {
                (lpdf(b) - peak).exp()
            } else {
                0.
            };
            let delta = if mid.is_finite() && dy.is_finite() {
                let x = -mid * dy;
                if x <= 0. {
                    u * x.exp_m1()
                } else {
                    -v * (-x).exp_m1()
                }
            } else {
                v - u
            };
            let val = |x: f64, w: f64| if w == 0. { 0. } else { x * w };
            // In symmetric strips the even endpoint moments nearly agree.
            // Retain their small antisymmetric part using the quantile contrasts.
            let (m1, m2) = if dy.is_finite() && mid.abs() < 0.25 * dy {
                let d = 0.5 * dy;
                (
                    mid.mul_add(delta, d * (u + v)),
                    (mid * mid + d * d).mul_add(delta, mid * dy * (u + v)),
                )
            } else {
                (val(b, v) - val(a, u), val(b, val(b, v)) - val(a, val(a, u)))
            };
            let (large, small) = if a >= 0. {
                (log_sf(a), log_sf(b))
            } else {
                (log_sf(-b), log_sf(-a))
            };
            let lm = if large == 0. && small == f64::NEG_INFINITY {
                0.
            } else {
                large + (-(small - large).exp_m1()).ln()
            };
            ([delta, m1, m2], lm)
        };
        Self {
            a: l.a,
            b: l.b,
            z: l.z,
            y,
            v: l.v,
            s: l.s,
            dm,
            log_mass,
            log_phi: peak,
        }
    }
    fn grad_short(&self, i: usize, l: f64, short: bool) -> Coeff {
        if short && (i == 2 || i == 3) {
            coeff(if i == 2 { 1. } else { -1. }, log_sf(-self.z[i - 2]) + l)
        } else {
            self.grad(i, l)
        }
    }
    fn grad(&self, i: usize, l: f64) -> Coeff {
        match i {
            0 => coeff(1., self.log_mass + l),
            1 => coeff(
                -0.5 * self.dm[0],
                lpdf(self.a) + self.log_phi - self.s.ln() - self.v.ln() + l,
            ),
            2 | 3 => {
                let k = i - 2;
                coeff(if k == 0 { -1. } else { 1. }, log_sf(self.z[k]) + l)
            }
            _ => Coeff::ZERO,
        }
    }
    fn hess(&self, i: usize, j: usize, l: f64) -> Coeff {
        let (i, j) = (i.min(j), i.max(j));
        let [d0, d1, d2] = self.dm;
        match (i, j) {
            (0, 0) => coeff(
                -d0,
                self.log_phi - lpdf(self.a) + self.s.ln() - self.v.ln() + l,
            ),
            (0, 1) => coeff(
                0.5 * (self.v * self.a * d0 - self.s * d1),
                self.log_phi - self.s.ln() - 2. * self.v.ln() + l,
            ),
            (1, 1) => coeff(
                -0.25
                    * ((self.v * self.v - self.s * self.s) * d0 - self.s * self.v * self.a * d1
                        + self.s * self.s * d2),
                lpdf(self.a) + self.log_phi - 3. * (self.s.ln() + self.v.ln()) + l,
            ),
            (_, 2 | 3) => {
                let k = j - 2;
                let z = self.z[k];
                let sig = if k == 0 { -1. } else { 1. };
                if !z.is_finite() {
                    return Coeff::ZERO;
                }
                match i {
                    0 => coeff(sig, 0.5 * (self.a - z) * (self.a + z) - self.v.ln() + l),
                    1 => coeff(
                        0.5 * sig * self.y[k],
                        lpdf(z) - self.s.ln() - 2. * self.v.ln() + l,
                    ),
                    _ if i == j => coeff(
                        -sig,
                        0.5 * (self.b[k] - z) * (self.b[k] + z) + self.s.ln() - self.v.ln() + l,
                    ),
                    _ => Coeff::ZERO,
                }
            }
            _ => Coeff::ZERO,
        }
    }
}
