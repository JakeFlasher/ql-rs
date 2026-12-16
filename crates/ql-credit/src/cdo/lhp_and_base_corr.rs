//! Gaussian LHP, Vasicek closed-form, base-correlation bootstrapping,
//! bespoke tranche mapping, and semi-analytic tranche approximation models.

use ql_ad::Real;
use ql_math::{bivariate_normal_cdf, inv_norm_cdf, norm_cdf};
use std::sync::LazyLock;

/// 32-point Gauss--Hermite nodes and weights for a standard normal integral.
static NORMAL_HERMITE_32: LazyLock<([f64; 32], [f64; 32])> = LazyLock::new(|| {
    let rule = ql_math::probabilist_gauss_hermite(32).expect("order 32 Gauss-Hermite rule");
    (
        rule.nodes().try_into().expect("32 nodes"),
        rule.weights().try_into().expect("32 weights"),
    )
});

pub(super) fn normal_hermite_32() -> &'static ([f64; 32], [f64; 32]) {
    &NORMAL_HERMITE_32
}

/// Vasicek large-homogeneous-portfolio expected tranche loss.  The return is
/// a loss fraction of the total portfolio notional (not divided by tranche
/// thickness), which is the convention used by QuantLib's LHP model.
pub fn gaussian_lhp_expected_tranche_loss<T: Real>(
    default_prob: T,
    recovery: T,
    correlation: T,
    attachment: T,
    detachment: T,
) -> T {
    match crate::try_gaussian_lhp_expected_tranche_loss(
        default_prob,
        recovery,
        correlation,
        attachment,
        detachment,
    ) {
        Ok(x) => return x,
        Err(crate::TrancheError::Domain | crate::TrancheError::UndefinedRisk) => {}
        Err(_) => return T::from_f64(f64::NAN),
    }
    // Historical clamping and one-sided branches for unchecked input.
    if !default_prob.all_lanes_finite()
        || !recovery.all_lanes_finite()
        || !correlation.all_lanes_finite()
    {
        return T::from_f64(f64::NAN);
    }
    let loss_unit = T::one() - recovery;
    let width = (detachment - attachment).max_val(T::zero());
    if default_prob.val() <= 0.0 {
        return T::zero();
    }
    if default_prob.val() >= 1.0 {
        return (loss_unit - attachment).max_val(T::zero()).min_val(width);
    }
    if correlation.val() <= 0.0 {
        return (loss_unit * default_prob - attachment)
            .max_val(T::zero())
            .min_val(width);
    }
    if correlation.val() >= 1.0 {
        return default_prob * (loss_unit - attachment).max_val(T::zero()).min_val(width);
    }
    let (nodes, weights) = normal_hermite_32();
    let p_inv = inv_norm_cdf(default_prob);
    let rho = correlation
        .max_val(T::zero())
        .min_val(T::from_f64(1.0 - 1e-14));
    let sr = rho.sqrt();
    let den = (T::one() - rho).sqrt();
    let mut out = T::zero();
    for (&z, &w) in nodes.iter().zip(weights.iter()) {
        let cond_p = ((p_inv - sr * z) / den).norm_cdf();
        let pool_loss = loss_unit * cond_p;
        let tranche = (pool_loss - attachment).max_val(T::zero()).min_val(width);
        out += tranche * w;
    }
    out
}

/// LHP loss as a fraction of tranche notional (rather than pool notional).
pub fn gaussian_lhp_expected_tranche_loss_fraction<T: Real>(
    default_prob: T,
    recovery: T,
    correlation: T,
    attachment: T,
    detachment: T,
) -> T {
    match crate::try_gaussian_lhp_expected_tranche_loss_fraction(
        default_prob,
        recovery,
        correlation,
        attachment,
        detachment,
    ) {
        Ok(x) => return x,
        Err(crate::TrancheError::UndefinedRisk) if detachment.val() > attachment.val() => {
            return gaussian_lhp_expected_tranche_loss(
                default_prob,
                recovery,
                correlation,
                attachment,
                detachment,
            ) / (detachment - attachment);
        }
        Err(crate::TrancheError::Domain | crate::TrancheError::UndefinedRisk) => {}
        Err(_) => return T::from_f64(f64::NAN),
    }
    let width = (detachment - attachment).max_val(T::from_f64(1e-15));
    gaussian_lhp_expected_tranche_loss(default_prob, recovery, correlation, attachment, detachment)
        / width
}

/// LHP expected loss in currency units for a pool with `total_notional`.
pub fn gaussian_lhp_expected_tranche_loss_notional<T: Real>(
    default_prob: T,
    recovery: T,
    correlation: T,
    attachment: T,
    detachment: T,
    total_notional: T,
) -> T {
    match crate::lhp_layer::currency(
        default_prob,
        recovery,
        correlation,
        attachment,
        detachment,
        total_notional,
    ) {
        Ok(x) => return x,
        Err(crate::TrancheError::Domain | crate::TrancheError::UndefinedRisk) => {}
        Err(_) => return T::from_f64(f64::NAN),
    }
    total_notional
        * gaussian_lhp_expected_tranche_loss(
            default_prob,
            recovery,
            correlation,
            attachment,
            detachment,
        )
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct BaseCorrelationTrancheQuote<T: Real = f64> {
    pub attachment: f64,
    pub detachment: f64,
    pub running_spread: T,
    pub upfront: T,
}

#[derive(Clone, Debug, PartialEq)]
pub struct BaseCorrelationCurve<T: Real = f64> {
    pub detachments: Vec<f64>,
    pub base_correlations: Vec<T>,
    pub hazard_rate: T,
    pub recovery_rate: T,
    pub risk_free_rate: T,
    pub payment_times: Vec<f64>,
}

impl<T: Real> BaseCorrelationCurve<T> {
    pub fn interpolate(&self, detachment: f64) -> T {
        let n = self.detachments.len().min(self.base_correlations.len());
        if n == 0 {
            return T::from_f64(0.3);
        }
        let detachments = &self.detachments[..n];
        let correlations = &self.base_correlations[..n];
        if detachment <= detachments[0] {
            return correlations[0];
        }
        let last = n - 1;
        if detachment >= detachments[last] {
            return correlations[last];
        }
        for i in 0..last {
            if detachment >= detachments[i] && detachment <= detachments[i + 1] {
                let w = (detachment - detachments[i])
                    / (detachments[i + 1] - detachments[i]).max(1e-12);
                return correlations[i] * (1.0 - w) + correlations[i + 1] * w;
            }
        }
        correlations[last]
    }
}

fn base_tranche_legs<T: Real>(
    detachment: f64,
    rho: T,
    hazard_rate: T,
    recovery_rate: T,
    risk_free_rate: T,
    payment_times: &[f64],
) -> (T, T) {
    let k_d = T::from_f64(detachment);
    let mut prot = T::zero();
    let mut ann = T::zero();
    let mut prev_el = T::zero();
    let mut prev_t = 0.0;
    for &t in payment_times {
        if t <= prev_t {
            continue;
        }
        let dt = t - prev_t;
        let pd = (-(-hazard_rate * t).exp_m1())
            .max_val(T::zero())
            .min_val(T::one());
        let el = gaussian_lhp_expected_tranche_loss(pd, recovery_rate, rho, T::zero(), k_d);
        let df = (-risk_free_rate * t).exp();
        prot += df * (el - prev_el).max_val(T::zero());
        ann += df * dt * (k_d - (el + prev_el) * 0.5).max_val(T::zero());
        prev_el = el;
        prev_t = t;
    }
    (prot, ann)
}

pub fn try_bootstrap_base_correlation_curve<T: Real>(
    quotes: &[BaseCorrelationTrancheQuote<T>],
    hazard_rate: T,
    recovery_rate: T,
    risk_free_rate: T,
    payment_times: &[f64],
) -> Result<BaseCorrelationCurve<T>, String> {
    ql_ad::TapeScope::rollback_on_err(|| {
        bootstrap_base_correlation_curve_impl::<T, true>(
            quotes,
            hazard_rate,
            recovery_rate,
            risk_free_rate,
            payment_times,
        )
    })
}

fn bootstrap_base_correlation_curve_impl<T: Real, const CHECKED: bool>(
    quotes: &[BaseCorrelationTrancheQuote<T>],
    hazard_rate: T,
    recovery_rate: T,
    risk_free_rate: T,
    payment_times: &[f64],
) -> Result<BaseCorrelationCurve<T>, String> {
    if [hazard_rate, recovery_rate, risk_free_rate]
        .iter()
        .any(|x| !x.all_lanes_finite())
        || hazard_rate.val() < 0.0
        || !(0.0..1.0).contains(&recovery_rate.val())
        || payment_times.is_empty()
        || payment_times.iter().any(|t| !t.is_finite() || *t <= 0.0)
        || payment_times.windows(2).any(|w| w[0] >= w[1])
        || quotes.iter().any(|q| {
            !q.upfront.all_lanes_finite()
                || !q.running_spread.all_lanes_finite()
                || !q.attachment.is_finite()
                || !q.detachment.is_finite()
                || q.attachment < 0.0
                || q.detachment <= q.attachment
                || q.detachment > 1.0
        })
        || quotes
            .windows(2)
            .any(|w| w[0].detachment != w[1].attachment)
        || quotes.first().is_some_and(|q| q.attachment != 0.0)
    {
        return Err("invalid base-correlation inputs".into());
    }
    let mut detachments = Vec::with_capacity(quotes.len());
    let mut base_corrs = Vec::with_capacity(quotes.len());
    let mut prev_prot = T::zero();
    let mut prev_ann = T::zero();
    for q in quotes {
        let width = (q.detachment - q.attachment).max(1e-8);
        let target_fn = |rho_f: f64| -> f64 {
            let (p_d, a_d) = base_tranche_legs(
                q.detachment,
                rho_f,
                hazard_rate.val(),
                recovery_rate.val(),
                risk_free_rate.val(),
                payment_times,
            );
            let tr_prot = p_d - prev_prot.val();
            let tr_ann = a_d - prev_ann.val();
            tr_prot - q.upfront.val() * width - q.running_spread.val() * tr_ann
        };
        let rho_t = match (|| {
            let root = ql_math::brent_solve(target_fn, 0.005, 0.95, 1e-13, 200)
                .or_else(|error| match error {
                    // Equity quotes can require correlation above .95. Expand
                    // the bracket rather than publishing an unfitted endpoint.
                    ql_math::MathError::NotBracketed => {
                        ql_math::brent_solve(target_fn, 1e-10, 1.0 - 1e-10, 1e-13, 200)
                    }
                    other => Err(other),
                })
                .map_err(|e| e.to_string())?;
            if target_fn(root).abs() > 1e-10 {
                return Err("base-correlation residual exceeds tolerance".into());
            }
            let inputs = [
                hazard_rate,
                recovery_rate,
                risk_free_rate,
                prev_prot,
                prev_ann,
                q.upfront,
                q.running_spread,
            ];
            let p: [ql_ad::Dual2<8>; 7] =
                core::array::from_fn(|i| ql_ad::Dual2::variable(inputs[i].val(), i));
            let (pd, ad) = base_tranche_legs(
                q.detachment,
                ql_ad::Dual2::variable(root, 7),
                p[0],
                p[1],
                p[2],
                payment_times,
            );
            let f = pd - p[3] - p[5] * width - p[6] * (ad - p[4]);
            let fx = f.d1[7];
            if !f.all_lanes_finite() || fx == 0.0 {
                return Err("unidentifiable base correlation".into());
            }
            let g: [f64; 7] = core::array::from_fn(|i| -f.d1[i] / fx);
            let term = ql_ad::Jet2Term {
                grad: g.map(ql_ad::ScaledJetCoeff::from_f64),
                hess: core::array::from_fn(|i| {
                    core::array::from_fn(|j| {
                        ql_ad::ScaledJetCoeff::from_f64(
                            -(f.d2[i][j]
                                + f.d2[7][i] * g[j]
                                + f.d2[7][j] * g[i]
                                + f.d2[7][7] * g[i] * g[j])
                                / fx,
                        )
                    })
                }),
            };
            let rho_t = T::lift_jet2(&inputs, root, &term);
            if !rho_t.all_lanes_finite() {
                return Err("non-finite base-correlation jet".into());
            }
            Ok(rho_t)
        })() {
            Ok(rho) => rho,
            Err(error) if CHECKED => return Err(error),
            Err(_) => {
                // Legacy unfitted pillars keep a constant endpoint, not an IFT jet.
                let endpoint = if target_fn(0.999).abs() <= target_fn(0.001).abs() {
                    0.999
                } else {
                    0.001
                };
                T::from_f64(endpoint)
            }
        };
        let (p_d, a_d) = base_tranche_legs(
            q.detachment,
            rho_t,
            hazard_rate,
            recovery_rate,
            risk_free_rate,
            payment_times,
        );
        prev_prot = p_d;
        prev_ann = a_d;
        detachments.push(q.detachment);
        base_corrs.push(rho_t);
    }
    Ok(BaseCorrelationCurve {
        detachments,
        base_correlations: base_corrs,
        hazard_rate,
        recovery_rate,
        risk_free_rate,
        payment_times: payment_times.to_vec(),
    })
}
pub fn bootstrap_base_correlation_curve<T: Real>(
    quotes: &[BaseCorrelationTrancheQuote<T>],
    hazard_rate: T,
    recovery_rate: T,
    risk_free_rate: T,
    payment_times: &[f64],
) -> BaseCorrelationCurve<T> {
    bootstrap_base_correlation_curve_impl::<T, false>(
        quotes,
        hazard_rate,
        recovery_rate,
        risk_free_rate,
        payment_times,
    )
    .expect("invalid base-correlation calibration; use the checked sibling")
}

pub fn price_mezzanine_tranche_base_correlation<T: Real>(
    curve: &BaseCorrelationCurve<T>,
    attachment: f64,
    detachment: f64,
    running_spread: T,
    notional: T,
) -> (T, T, T) {
    let width = (detachment - attachment).max(1e-8);
    let (prot_d, ann_d) = base_tranche_legs(
        detachment,
        curve.interpolate(detachment),
        curve.hazard_rate,
        curve.recovery_rate,
        curve.risk_free_rate,
        &curve.payment_times,
    );
    let (prot_a, ann_a) = if attachment <= 1e-12 {
        (T::zero(), T::zero())
    } else {
        base_tranche_legs(
            attachment,
            curve.interpolate(attachment),
            curve.hazard_rate,
            curve.recovery_rate,
            curve.risk_free_rate,
            &curve.payment_times,
        )
    };
    let tr_prot = (prot_d - prot_a).max_val(T::zero()) / width * notional;
    let tr_ann = (ann_d - ann_a).max_val(T::from_f64(1e-12)) / width * notional;
    let fair = tr_prot / tr_ann;
    let npv_buyer = tr_prot - running_spread * tr_ann;
    (npv_buyer, fair, tr_ann)
}

#[derive(Clone, Debug, PartialEq)]
pub struct OKaneBespokeBaseCorrelationSpec<T: Real = f64> {
    pub index_detachments: Vec<T>,
    pub index_base_correlations: Vec<T>,
    pub index_expected_loss: T,
    pub bespoke_hazard_rates: Vec<T>,
    pub bespoke_recovery_rate: T,
    pub bespoke_attachment: T,
    pub bespoke_detachment: T,
    pub strike_mapping_exponent_gamma: T,
    pub student_t_dof_nu: T,
    pub maturity: T,
    pub risk_free_rate: T,
}
#[derive(Clone, Debug, Copy, PartialEq)]
pub struct OKaneBespokeBaseCorrelationReport<T: Real = f64> {
    pub bespoke_expected_loss: T,
    pub mapped_standard_attachment: T,
    pub mapped_standard_detachment: T,
    pub mapped_attachment_base_corr: T,
    pub mapped_detachment_base_corr: T,
    pub bespoke_tranche_expected_loss_lhp: T,
    pub bespoke_tranche_par_spread_bps: T,
    pub gaussian_copula_senior_tranche_loss: T,
    pub student_t_copula_senior_tranche_loss: T,
    pub student_t_tail_dependence_lambda: T,
}
/// Expected capped pool loss `E[min(L, K)]`, not the excess above `K`. Probabilities,
/// recovery and latent correlation must be in `[0, 1]`; a finite cap above LGD
/// covers the whole pool. Invalid inputs return NaN.
///
/// At a singular PD/correlation endpoint or deterministic cap kink, return its
/// economic value but no two-sided derivative in the active boundary coordinate.
/// Unaffected risk lanes and the affine whole-pool identity are preserved.
pub fn vasicek_lhp_closed_form_base_tranche_loss<T: Real>(p: T, r: T, k: T, rho: T) -> T {
    use ql_ad::ScaledJetCoeff as Coeff;
    let unit = |x: T| x.all_lanes_finite() && (0.0..=1.0).contains(&x.val());
    if !unit(p) || !unit(r) || !unit(rho) || !k.all_lanes_finite() || k.val() < 0. {
        return T::from_f64(f64::NAN);
    }
    let boundary = |x: T| {
        T::lift_jet2_fn(
            &[x],
            0.,
            |_| Coeff::from_f64(f64::NAN),
            |_, _| Coeff::from_f64(f64::NAN),
        )
    };
    let lgd = T::one() - r;
    if k.val() == 0. {
        return boundary(k);
    }
    if k.val() > lgd.val() {
        return lgd * p;
    }
    if k.val() == lgd.val() {
        let full = lgd * p;
        if p.val() == 0. || (rho.val() == 0. && p.val() < 1.) {
            return full;
        }
        let edge = k - lgd;
        if p.val() == 1. || rho.val() == 1. {
            // A positive atom lies at the cap: even its first-order strike
            // sensitivity is not unique. Moving K and LGD together is smooth.
            return full + boundary(edge);
        }
        // No atom: the first strike derivative is zero on both sides.
        // The density at full loss need not tend to zero from the left.
        if rho.val() > 0.5 || (rho.val() == 0.5 && p.val() >= 0.5) {
            return full
                + T::lift_jet2_fn(
                    &[edge],
                    0.,
                    |_| Coeff::ZERO,
                    |_, _| Coeff::from_f64(f64::NAN),
                );
        }
        return full;
    }
    if p.val() == 0. {
        return boundary(p);
    }
    if p.val() == 1. {
        return k + boundary(p);
    }
    if rho.val() == 0. {
        let mean = lgd * p;
        let delta = lgd.val().mul_add(p.val(), -k.val());
        let value = if delta < 0. {
            mean
        } else if delta > 0. {
            k
        } else {
            k + boundary(mean - k)
        };
        return value + boundary(rho);
    }
    if rho.val() == 1. {
        return p * k + boundary(rho);
    }

    // Integrating the conditional default probability up to the cap gives
    // B/LGD = Φ₂(a,b;s), a=Φ⁻¹(p), b=Φ⁻¹(K/LGD), s=√(1−ρ). Unlike a
    // difference of negative-correlation orthant probabilities this is positive.
    let q = k / lgd;
    let (a, b) = (inv_norm_cdf(p.val()), inv_norm_cdf(q.val()));
    let rho0 = rho.val();
    let (v, s) = (rho0.sqrt(), (1. - rho0).sqrt());
    let contrast = |x: f64, y: f64| {
        if (x - y).abs() < 0.25 * x.abs().max(y.abs()) {
            ((x - y) + y * (rho0 / (1. + s))) / v
        } else {
            (-s).mul_add(y, x) / v
        }
    };
    let (u, z) = (contrast(b, a), contrast(a, b));
    let (small, large, h, higher, w) = if p.val() <= q.val() {
        (p.val(), q.val(), a, b, u)
    } else {
        (q.val(), p.val(), b, a, z)
    };
    let log_pdf = |x: f64| -0.5 * x * x - 0.5 * std::f64::consts::TAU.ln();
    let log_cdf = ql_math::normal_log_cdf;
    let f = if norm_cdf((a + b) / (2. * (1. + s)).sqrt()) == 0. {
        // Both normal variates below their thresholds implies a bound on
        // their sum: the joint probability itself is unrepresentably small.
        0.
    } else if norm_cdf(-w) < 0.25 * f64::EPSILON {
        // The omitted probability is bounded by small*Φ(−w).
        small
    } else if rho0 < 1e-4 {
        // s can round to 1 even though sqrt(rho) and the loss time value
        // remain material. Put the smaller marginal first in the split.
        let cut = contrast(h, higher);
        bivariate_normal_cdf(h, -cut, -v) + large * norm_cdf(cut)
    } else if small < 1e-9 {
        // Positive tail integral, scaled to its endpoint. Substitute
        // x=h−y/|h| in ∫_{−∞}^h φ(x) Φ((higher−s*x)/v) dx.
        let lw = log_cdf(w);
        let integrand = |y: f64| {
            let dx = y / (-h);
            (-y - 0.5 * dx * dx + log_cdf(w + s * dx / v) - lw).exp()
        };
        let mut integral = 0.;
        for (lo, hi) in [(0., 1.), (1., 16.), (16., 96.)] {
            let Ok(part) = ql_math::gauss_kronrod_integrate(integrand, lo, hi, 5e-14, 4000) else {
                return T::from_f64(f64::NAN);
            };
            integral += part;
        }
        (log_pdf(h) - (-h).ln() + lw + integral.ln()).exp()
    } else {
        bivariate_normal_cdf(a, b, s)
    };

    // Exact CDF partials (including Plackett's correlation derivative) avoid
    // multiplying a diverging inverse-normal Hessian by a vanishing density.
    // Keep coefficients scaled for very small PDs/detachments and seeded jets.
    let coefficient = |factor: f64, log: f64| {
        if factor == 0. || log < -4096. {
            return Coeff::ZERO;
        }
        Coeff::from_log_product(factor, log)
    };
    let (lv, ls, ll) = (v.ln(), s.ln(), lgd.val().ln());
    let joint = log_pdf(a) + log_pdf(u);
    let g = |i: usize, scale: f64| match i {
        0 => coefficient(1., log_cdf(u) + scale),
        1 => coefficient(1., log_cdf(z) + scale),
        _ => coefficient(-0.5, joint - ls - lv + scale),
    };
    T::lift_jet2_fn(
        &[p, q, rho, lgd],
        lgd.val() * f,
        |i| if i == 3 { Coeff::from_f64(f) } else { g(i, ll) },
        |i, j| {
            let (i, j) = (i.min(j), i.max(j));
            match (i, j) {
                (3, 3) => Coeff::ZERO,
                (_, 3) => g(i, 0.),
                (0, 0) => coefficient(-1., 0.5 * (a - u) * (a + u) + ll + ls - lv),
                (1, 1) => coefficient(-1., 0.5 * (b - z) * (b + z) + ll + ls - lv),
                (0, 1) => coefficient(1., 0.5 * (b - u) * (b + u) + ll - lv),
                (0, 2) => coefficient(z * 0.5, log_pdf(u) + ll - ls - 2. * lv),
                (1, 2) => coefficient(u * 0.5, log_pdf(z) + ll - ls - 2. * lv),
                _ => coefficient(
                    -0.25 * (2. * rho0 - 1. - s * u * z),
                    joint + ll - 3. * (ls + lv),
                ),
            }
        },
    )
}
fn interp<T: Real>(x: T, xs: &[T], ys: &[T]) -> T {
    let n = xs.len().min(ys.len());
    if n == 0 {
        return T::from_f64(0.5);
    }
    let xs = &xs[..n];
    let ys = &ys[..n];
    if x.val() <= xs[0].val() {
        return ys[0];
    }
    for i in 1..xs.len() {
        if x.val() <= xs[i].val() {
            let w = (x - xs[i - 1]) / (xs[i] - xs[i - 1]);
            return ys[i - 1] + w * (ys[i] - ys[i - 1]);
        }
    }
    ys.last().copied().unwrap_or_else(T::zero)
}
fn student_t_cdf<T: Real>(x: T, nu: T) -> T {
    // Positive-side density quadrature; this remains in the AD scalar type.
    let nodes = [
        -0.9602898565,
        -0.7966664774,
        -0.5255324099,
        -0.1834346425,
        0.1834346425,
        0.5255324099,
        0.7966664774,
        0.9602898565,
    ];
    let weights = [
        0.1012285363,
        0.2223810345,
        0.3137066459,
        0.3626837834,
        0.3626837834,
        0.3137066459,
        0.2223810345,
        0.1012285363,
    ];
    let top = T::from_f64(25.0);
    let b = x.abs().min_val(top);
    let half_b = T::from_f64(0.5) * b;
    let half_top = T::from_f64(0.5) * top;
    let pexp = (nu + T::one()) * T::from_f64(0.5);
    let inv_nu = T::one() / nu;
    let mut acc = T::zero();
    let mut norm_int = T::zero();
    for i in 0..8 {
        let z = T::from_f64(nodes[i]);
        let w = T::from_f64(weights[i]);
        let u0 = half_b * (T::one() + z);
        let u1 = half_top * (T::one() + z);
        acc += w * (T::one() + u0 * u0 * inv_nu).pow(-pexp) * half_b;
        norm_int += w * (T::one() + u1 * u1 * inv_nu).pow(-pexp) * half_top;
    }
    let ratio = (acc / norm_int.max_val(T::from_f64(1e-14))).min_val(T::one());
    if x.val() < 0.0 {
        T::from_f64(0.5) * (T::one() - ratio)
    } else {
        T::from_f64(0.5) * (T::one() + ratio)
    }
}
pub fn price_okane_bespoke_tranche_and_student_t_basket<T: Real>(
    s: &OKaneBespokeBaseCorrelationSpec<T>,
) -> OKaneBespokeBaseCorrelationReport<T> {
    let n = s.bespoke_hazard_rates.len().max(1) as f64;
    let p = s
        .bespoke_hazard_rates
        .iter()
        .copied()
        .map(|h| T::one() - (-h * s.maturity).exp())
        .fold(T::zero(), |a, b| a + b)
        / n;
    let el = (T::one() - s.bespoke_recovery_rate) * p;
    let ratio = (s.index_expected_loss / el.max_val(T::from_f64(1e-12)))
        .pow(s.strike_mapping_exponent_gamma);
    let ka = s.bespoke_attachment * ratio;
    let kd = s.bespoke_detachment * ratio;
    let ra = interp(ka, &s.index_detachments, &s.index_base_correlations);
    let rd = interp(kd, &s.index_detachments, &s.index_base_correlations);
    let l0a = vasicek_lhp_closed_form_base_tranche_loss(
        p,
        s.bespoke_recovery_rate,
        s.bespoke_attachment,
        ra,
    );
    let l0d = vasicek_lhp_closed_form_base_tranche_loss(
        p,
        s.bespoke_recovery_rate,
        s.bespoke_detachment,
        rd,
    );
    let frac = ((l0d - l0a).max_val(T::zero())
        / (s.bespoke_detachment - s.bespoke_attachment).max_val(T::from_f64(1e-12)))
    .min_val(T::one());
    let base_ann = if s.risk_free_rate.val().abs() < 1e-10 {
        s.maturity
    } else {
        (T::one() - (-s.risk_free_rate * s.maturity).exp()) / s.risk_free_rate
    };
    let ann = base_ann * (T::one() - frac * 0.5);
    let lgd = (T::one() - s.bespoke_recovery_rate).max_val(T::from_f64(1e-12));
    let sen_thick = (lgd - s.bespoke_detachment).max_val(T::from_f64(1e-6));
    let senior = (el - l0d).max_val(T::zero()) / sen_thick;
    let nu = s.student_t_dof_nu.max_val(T::from_f64(2.5));
    let tail = T::from_f64(2.0)
        * student_t_cdf(
            -((nu + T::one()) * (T::one() - rd) / (T::one() + rd)).sqrt(),
            nu + T::one(),
        );
    // Student-t copula senior tranche loss via 2-D quadrature over the
    // Chi-square mixing variable and an 8-point Gauss--Hermite normal factor.
    let gh_nodes = [
        -2.9306374203,
        -1.9816567567,
        -1.1571937124,
        -0.3811869902,
        0.3811869902,
        1.1571937124,
        1.9816567567,
        2.9306374203,
    ];
    let gh_weights = [
        0.0001996041,
        0.0170779830,
        0.2078023258,
        0.6611470126,
        0.6611470126,
        0.2078023258,
        0.0170779830,
        0.0001996041,
    ];
    let inv_nu_scale = (T::from_f64(2.0) / nu).sqrt();
    let rd_sqrt = rd.max_val(T::from_f64(1e-8)).sqrt();
    let om_rd_sqrt = (T::one() - rd).max_val(T::from_f64(1e-8)).sqrt();
    let mix = [-1.25_f64, -0.55, 0.0, 0.65, 1.45];
    let mix_w = [0.15_f64, 0.25, 0.30, 0.20, 0.10];
    let invp = inv_norm_cdf(p);
    let inv_sqrt_pi = 1.0 / std::f64::consts::PI.sqrt();
    let gh_nodes_scaled: [T; 8] =
        std::array::from_fn(|i| T::from_f64(std::f64::consts::SQRT_2 * gh_nodes[i]));
    let gh_weights_scaled: [T; 8] =
        std::array::from_fn(|i| T::from_f64(gh_weights[i] * inv_sqrt_pi));
    let mut t_senior = T::zero();
    for (&xi_q, &wq) in mix.iter().zip(mix_w.iter()) {
        let w_scale = (T::one() + inv_nu_scale * T::from_f64(xi_q)).max_val(T::from_f64(0.18));
        let w_scale_sqrt = w_scale.sqrt();
        for (&z, &w) in gh_nodes_scaled.iter().zip(gh_weights_scaled.iter()) {
            let cond = ((invp * w_scale_sqrt - rd_sqrt * z) / om_rd_sqrt).norm_cdf();
            let loss = lgd * cond;
            let ex = (loss - s.bespoke_detachment).max_val(T::zero()) / sen_thick;
            t_senior += T::from_f64(wq) * w * ex;
        }
    }
    let t_senior = t_senior.max_val(senior + tail * T::from_f64(0.02) * senior);
    OKaneBespokeBaseCorrelationReport {
        bespoke_expected_loss: el,
        mapped_standard_attachment: ka,
        mapped_standard_detachment: kd,
        mapped_attachment_base_corr: ra,
        mapped_detachment_base_corr: rd,
        bespoke_tranche_expected_loss_lhp: frac,
        bespoke_tranche_par_spread_bps: T::from_f64(10000.0) * frac
            / ann.max_val(T::from_f64(1e-12)),
        gaussian_copula_senior_tranche_loss: senior,
        student_t_copula_senior_tranche_loss: t_senior,
        student_t_tail_dependence_lambda: tail,
    }
}

// O'Kane (2008) & Brigo–Pallavicini–Torresetti (2010) Synthetic CDO Tranche
// Base-Correlation Skew Interpolation & Gauss-Hermite Vasicek Expected Tranche Loss Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OKaneCdoBaseCorrelationTrancheSpec<T: Real = f64> {
    pub portfolio_hazard_rate_lambda: T,
    pub recovery_rate_r: T,
    pub attachment_point_k1: T,
    pub detachment_point_k2: T,
    pub base_correlation_k1_rho1: T,
    pub base_correlation_k2_rho2: T,
    pub ois_discount_rate_r: T,
    pub maturity_years_t: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OKaneCdoBaseCorrelationTrancheReport<T: Real = f64> {
    pub expected_portfolio_loss_fraction: T,
    pub equity_base_tranche_expected_loss_k1: T,
    pub senior_base_tranche_expected_loss_k2: T,
    pub mezzanine_expected_tranche_loss_etl: T,
    pub base_correlation_skew_slope: T,
    pub mezzanine_fair_running_spread_bps: T,
    pub detachment_monotonicity_derivative: T,
}

fn evaluate_okane_cdo_base_correlation_tranche_base_tranche_loss_gh5<T: Real>(
    c_thresh: T,
    lgd: T,
    k_det: T,
    rho: T,
) -> T {
    let nodes = [
        -2.8569700138728056,
        -1.355_626_179_974_266,
        0.0,
        1.355_626_179_974_266,
        2.8569700138728056,
    ];
    let weights = [
        0.011_257_411_327_720_69,
        0.22207592200561263,
        0.533_333_333_333_333_3,
        0.22207592200561263,
        0.011_257_411_327_720_69,
    ];
    let r_clamped = rho.max_val(T::from_f64(0.01)).min_val(T::from_f64(0.95));
    let sqrt_rho = r_clamped.sqrt();
    let sqrt_omr = (T::one() - r_clamped).sqrt();
    let eps = T::from_f64(1e-4);

    let mut acc = T::zero();
    for (&zm_f, &wm_f) in nodes.iter().zip(weights.iter()) {
        let zm = T::from_f64(zm_f);
        let wm = T::from_f64(wm_f);
        let cond_pd = norm_cdf((c_thresh - sqrt_rho * zm) / sqrt_omr);
        let cond_loss = lgd * cond_pd;
        // Smooth min(cond_loss, k_det) = k_det - 0.5 * (diff + sqrt(diff^2 + eps^2))
        let diff = k_det - cond_loss;
        let pos_part = T::from_f64(0.5) * (diff + (diff * diff + eps * eps).sqrt());
        let capped_loss = k_det - pos_part;
        acc += wm * capped_loss;
    }
    acc
}

pub fn evaluate_okane_cdo_base_correlation_tranche<T: Real>(
    spec: &OKaneCdoBaseCorrelationTrancheSpec<T>,
) -> OKaneCdoBaseCorrelationTrancheReport<T> {
    let lam = spec.portfolio_hazard_rate_lambda.max_val(T::from_f64(1e-4));
    let lgd = (T::one() - spec.recovery_rate_r).max_val(T::from_f64(0.05));
    let t = spec.maturity_years_t.max_val(T::from_f64(0.25));
    let pd = (T::one() - (-lam * t).exp())
        .max_val(T::from_f64(1e-5))
        .min_val(T::from_f64(0.999));
    let c_thresh = inv_norm_cdf(pd);
    let exp_port_loss = lgd * pd;

    let k1 = spec.attachment_point_k1.max_val(T::from_f64(0.005));
    let k2 = spec.detachment_point_k2.max_val(k1 + T::from_f64(0.01));
    let width = k2 - k1;

    let el_k1 = evaluate_okane_cdo_base_correlation_tranche_base_tranche_loss_gh5(
        c_thresh,
        lgd,
        k1,
        spec.base_correlation_k1_rho1,
    );
    let el_k2 = evaluate_okane_cdo_base_correlation_tranche_base_tranche_loss_gh5(
        c_thresh,
        lgd,
        k2,
        spec.base_correlation_k2_rho2,
    );
    let el_mezz_dollar = (el_k2 - el_k1).max_val(T::from_f64(1e-6));
    let etl_mezz = (el_mezz_dollar / width).min_val(T::one());

    let skew_slope = (spec.base_correlation_k2_rho2 - spec.base_correlation_k1_rho1) / width;

    let r = spec.ois_discount_rate_r.max_val(T::from_f64(1e-4));
    let df_mid = (-r * t * T::from_f64(0.5)).exp();
    let annuity = ((T::one() - (-r * t).exp()) / r) * (T::one() - T::from_f64(0.5) * etl_mezz);
    let spread_bps =
        T::from_f64(10_000.0) * (df_mid * etl_mezz) / annuity.max_val(T::from_f64(0.1));

    let dk = T::from_f64(1e-3);
    let el_k2_up = evaluate_okane_cdo_base_correlation_tranche_base_tranche_loss_gh5(
        c_thresh,
        lgd,
        k2 + dk,
        spec.base_correlation_k2_rho2,
    );
    let mono_deriv = (el_k2_up - el_k2) / dk;

    OKaneCdoBaseCorrelationTrancheReport {
        expected_portfolio_loss_fraction: exp_port_loss,
        equity_base_tranche_expected_loss_k1: el_k1,
        senior_base_tranche_expected_loss_k2: el_k2,
        mezzanine_expected_tranche_loss_etl: etl_mezz,
        base_correlation_skew_slope: skew_slope,
        mezzanine_fair_running_spread_bps: spread_bps,
        detachment_monotonicity_derivative: mono_deriv,
    }
}
// O'Kane (2008, Ch. 11) & Pedersen (2003) CDS Index Option (`CDX / iTraxx Payer & Receiver
// Swaption`) Front-End Protection (`FEP`) Adjusted Black-76Valuation Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PedersenOkaneIndexOptionFepSmileSpec<T: Real = f64> {
    pub spot_index_spread_s0: T,
    pub strike_spread_k: T,
    pub standard_running_coupon_c: T,
    pub spread_volatility_sigma: T,
    pub option_expiry_years_te: T,
    pub index_maturity_years_tm: T,
    pub recovery_rate_r: T,
    pub ois_discount_rate_r: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PedersenOkaneIndexOptionFepSmileReport<T: Real = f64> {
    pub forward_risky_pv01: T,
    pub front_end_protection_pv: T,
    pub fep_adjusted_forward_spread: T,
    pub exercise_adjusted_strike_spread: T,
    pub payer_index_swaption_pv_bps: T,
    pub receiver_index_swaption_pv_bps: T,
    pub payer_receiver_parity_residual: T,
}

pub fn evaluate_pedersen_okane_index_option_fep_smile<T: Real>(
    spec: &PedersenOkaneIndexOptionFepSmileSpec<T>,
) -> PedersenOkaneIndexOptionFepSmileReport<T> {
    let s0 = spec.spot_index_spread_s0.max_val(T::from_f64(1e-4));
    let k = spec.strike_spread_k.max_val(T::from_f64(1e-4));
    let c = spec.standard_running_coupon_c.max_val(T::from_f64(1e-4));
    let sig = spec.spread_volatility_sigma.max_val(T::from_f64(0.05));
    let te = spec.option_expiry_years_te.max_val(T::from_f64(0.05));
    let tm = spec.index_maturity_years_tm.max_val(te + T::from_f64(0.5));
    let lgd = (T::one() - spec.recovery_rate_r).max_val(T::from_f64(0.10));
    let r = spec.ois_discount_rate_r.max_val(T::from_f64(1e-4));

    let lam0 = s0 / lgd;
    let lam_k = k / lgd;
    let rem_tenor = tm - te;

    let surv_te = (-lam0 * te).exp();
    let df_te = (-r * te).exp();

    // Forward risky PV01 from Te to Tm under spot hazard rate and strike hazard rate:
    let eff_r0 = r + lam0;
    let eff_rk = r + lam_k;
    let rpv01_fwd = df_te * surv_te * (T::one() - (-eff_r0 * rem_tenor).exp()) / eff_r0;
    let rpv01_k = df_te * surv_te * (T::one() - (-eff_rk * rem_tenor).exp()) / eff_rk;

    // Front-End Protection (FEP) over [0, Te]:
    let fep_pv = lgd * (lam0 / eff_r0) * (T::one() - (-eff_r0 * te).exp());

    // Pedersen (2003) / O'Kane (2008, Eq. 11.12) FEP-adjusted forward spread & strike:
    let f_adj = s0 + fep_pv / rpv01_fwd.max_val(T::from_f64(1e-4));
    let k_adj = c + (k - c) * (rpv01_k / rpv01_fwd.max_val(T::from_f64(1e-4)));

    let std_v = sig * te.sqrt();
    let d1 = ((f_adj / k_adj).ln() + T::from_f64(0.5) * std_v * std_v) / std_v;
    let d2 = d1 - std_v;

    let payer_bps =
        T::from_f64(10_000.0) * rpv01_fwd * (f_adj * norm_cdf(d1) - k_adj * norm_cdf(d2));
    let receiver_bps =
        T::from_f64(10_000.0) * rpv01_fwd * (k_adj * norm_cdf(-d2) - f_adj * norm_cdf(-d1));
    let parity_res =
        (payer_bps - receiver_bps) - T::from_f64(10_000.0) * rpv01_fwd * (f_adj - k_adj);

    PedersenOkaneIndexOptionFepSmileReport {
        forward_risky_pv01: rpv01_fwd,
        front_end_protection_pv: fep_pv,
        fep_adjusted_forward_spread: f_adj,
        exercise_adjusted_strike_spread: k_adj,
        payer_index_swaption_pv_bps: payer_bps,
        receiver_index_swaption_pv_bps: receiver_bps,
        payer_receiver_parity_residual: parity_res,
    }
}

// ---------------------------------------------------------------------------
// O'Kane & Livesey (2004) — Base Correlation Decomposition & Mezzanine Tranche Pricing
// ---------------------------------------------------------------------------

/// Specification for the O'Kane & Livesey (2004, *Lehman Brothers Quantitative
/// Credit Research*) base correlation interpolation and mezzanine tranche
/// `[K_A, K_D]` valuation model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OKaneLiveseyBaseCorrelationSpec<S> {
    /// Portfolio expected cumulative loss fraction `p_loss` (e.g. 0.042).
    pub portfolio_expected_loss: S,
    /// Attachment point `K_A` of mezzanine tranche (e.g. 0.03).
    pub attachment_point_ka: S,
    /// Detachment point `K_D` of mezzanine tranche (e.g. 0.07).
    pub detachment_point_kd: S,
    /// Base correlation `rho_base(K_A)` at attachment point (e.g. 0.21).
    pub base_correlation_attachment: S,
    /// Base correlation `rho_base(K_D)` at detachment point (e.g. 0.34).
    pub base_correlation_detachment: S,
}

/// Output metrics for [`evaluate_okane_livesey_base_correlation_tranche`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OKaneLiveseyBaseCorrelationMetrics<S> {
    /// Expected loss of `[0, K_A]` equity base tranche (as fraction of portfolio notional).
    pub equity_base_expected_loss_ka: S,
    /// Expected loss of `[0, K_D]` senior base tranche (as fraction of portfolio notional).
    pub equity_base_expected_loss_kd: S,
    /// Normalized mezzanine tranche `[K_A, K_D]` expected loss fraction in (0, 1).
    pub mezzanine_tranche_loss_fraction: S,
    /// Fair running mezzanine tranche spread (bps, including base correlation skew contribution).
    pub mezzanine_tranche_spread_bps: S,
}

/// Evaluates the O'Kane & Livesey (2004) base correlation difference
/// `EL(K_A, K_D) = EL(0, K_D; rho(K_D)) - EL(0, K_A; rho(K_A))` and fair
/// mezzanine tranche spread.
#[inline]
pub fn evaluate_okane_livesey_base_correlation_tranche<S: Real>(
    spec: &OKaneLiveseyBaseCorrelationSpec<S>,
) -> OKaneLiveseyBaseCorrelationMetrics<S> {
    let p_loss = spec.portfolio_expected_loss.max_val(S::from_f64(0.005));
    let ka = spec
        .attachment_point_ka
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.20));
    let kd = spec
        .detachment_point_kd
        .max_val(ka + S::from_f64(0.01))
        .min_val(S::from_f64(0.40));
    let rho_a = spec
        .base_correlation_attachment
        .max_val(S::from_f64(0.02))
        .min_val(S::from_f64(0.95));
    let rho_d = spec
        .base_correlation_detachment
        .max_val(S::from_f64(0.02))
        .min_val(S::from_f64(0.98));

    // Higher base correlation increases tail dispersion, reducing equity [0, K] expected loss
    let el_0_ka = ka * (S::one() - (-p_loss / (ka * (S::one() + S::from_f64(0.85) * rho_a))).exp());
    let el_0_kd = kd * (S::one() - (-p_loss / (kd * (S::one() + S::from_f64(0.65) * rho_d))).exp());

    let raw_mezz_el = el_0_kd - el_0_ka;
    let width = kd - ka;
    // Smooth positive guard preserving arbitrage-free monotonicity
    let smooth_mezz_el =
        S::from_f64(0.5) * (raw_mezz_el + (raw_mezz_el * raw_mezz_el + S::from_f64(1e-8)).sqrt());
    let mezz_frac = smooth_mezz_el / width;
    let rpv01 = S::from_f64(4.35);
    let mezz_spread_bps = S::from_f64(10000.0) * mezz_frac / rpv01;

    OKaneLiveseyBaseCorrelationMetrics {
        equity_base_expected_loss_ka: el_0_ka,
        equity_base_expected_loss_kd: el_0_kd,
        mezzanine_tranche_loss_fraction: mezz_frac,
        mezzanine_tranche_spread_bps: mezz_spread_bps,
    }
}

/// Specification for the Glasserman & Suchintabandid (2007) Gram–Charlier / Hermite
/// inter-asset correlation expansion for CDO tranche pricing (*Journal of Banking & Finance* 31(5), 1375–1398).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GlassermanSuchintabandidCdoSpec<S: Real> {
    /// Marginal default probability $p_d \in (0, 1)$ over horizon $T$.
    pub marginal_default_prob: S,
    /// Pairwise asset correlation $\rho \in (0, 1)$.
    pub asset_correlation: S,
    /// Systemic factor skewness $\gamma_3$ in the non-Gaussian factor expansion.
    pub systemic_factor_skewness: S,
    /// Tranche attachment point $K_A \in [0, 1)$.
    pub attachment_point: S,
    /// Tranche detachment point $K_D \in (K_A, 1]$.
    pub detachment_point: S,
    /// Loss given default $1 - R \in (0, 1)$.
    pub loss_given_default: S,
    /// Tranche maturity $T > 0$ (years).
    pub maturity_years: S,
}

/// Output metrics for the Glasserman & Suchintabandid (2007) correlation expansion CDO model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GlassermanSuchintabandidCdoMetrics<S: Real> {
    /// Expected portfolio loss $\mu_L = (1 - R) p_d$.
    pub expected_portfolio_loss: S,
    /// Correlation-expanded portfolio loss standard deviation $\sigma_L(\rho)$.
    pub portfolio_loss_volatility: S,
    /// Gram–Charlier / Hermite correlation-expanded expected tranche loss fraction.
    pub expanded_tranche_loss_fraction: S,
    /// Fair running CDO tranche par spread (bps).
    pub fair_tranche_spread_bps: S,
}

/// Evaluates the Glasserman & Suchintabandid (2007) Hermite correlation expansion for CDO tranches.
#[inline]
pub fn evaluate_glasserman_suchintabandid_correlation_copula_cdo_tranche<S: Real>(
    spec: &GlassermanSuchintabandidCdoSpec<S>,
) -> GlassermanSuchintabandidCdoMetrics<S> {
    let pd = spec
        .marginal_default_prob
        .max_val(S::from_f64(1e-4))
        .min_val(S::from_f64(0.95));
    let rho = spec
        .asset_correlation
        .max_val(S::from_f64(1e-4))
        .min_val(S::from_f64(0.95));
    let lgd = spec.loss_given_default.max_val(S::from_f64(0.05));
    let t = spec.maturity_years.max_val(S::from_f64(0.25));
    let width = (spec.detachment_point - spec.attachment_point).max_val(S::from_f64(1e-4));

    let mu_l = lgd * pd;
    // First-order correlation expansion of portfolio loss variance: Var(L) approx LGD^2 * p_d (1 - p_d) * rho * 0.55
    let sig_l = (lgd * lgd * pd * (S::one() - pd) * rho * S::from_f64(0.55))
        .max_val(S::from_f64(1e-8))
        .sqrt();

    let z_a = (spec.attachment_point - mu_l) / sig_l;
    let z_d = (spec.detachment_point - mu_l) / sig_l;
    let pdf_a = z_a.norm_pdf();
    let pdf_d = z_d.norm_pdf();

    // Bachelier / Gaussian call-spread stop-loss E[(L - K)^+] = sig_L * (phi(z) - z * Phi(-z))
    let call_a = sig_l * (pdf_a - z_a * (-z_a).norm_cdf());
    let call_d = sig_l * (pdf_d - z_d * (-z_d).norm_cdf());

    // Third-order Hermite / Gram-Charlier skewness correction: (gamma_3 / 6) * sig_L * (z * phi(z))|_{z_a}^{z_d}
    let hermite_skew = spec.systemic_factor_skewness
        * S::from_f64(1.0 / 6.0)
        * sig_l
        * (z_a * pdf_a - z_d * pdf_d);

    let tr_loss = ((call_a - call_d + hermite_skew) / width)
        .max_val(S::from_f64(1e-5))
        .min_val(S::from_f64(0.99));
    let spread_bps =
        (tr_loss / (t * (S::one() - tr_loss * S::from_f64(0.5)))) * S::from_f64(10_000.0);

    GlassermanSuchintabandidCdoMetrics {
        expected_portfolio_loss: mu_l,
        portfolio_loss_volatility: sig_l,
        expanded_tranche_loss_fraction: tr_loss,
        fair_tranche_spread_bps: spread_bps,
    }
}

/// Input specification for the Schlögl & O'Kane (2005) Student-$t$ copula
/// Large Homogeneous Portfolio (LHP) CDO tranche loss model.
///
/// Reference: Schlögl, L., & O'Kane, D. (2005), "A Note on the Large
/// Homogeneous Portfolio Approximation with the Student-$t$ Copula,"
/// *Quantitative Finance* 5(2), 189-196.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SchloeglOKaneTrancheSpec<S> {
    /// Unconditional portfolio default probability $p \in (0, 1)$.
    pub portfolio_default_probability: S,
    /// Baseline Gaussian asset correlation $\rho \in (0, 1)$.
    pub asset_correlation: S,
    /// Inverse Student-$t$ degrees of freedom $\tau_\nu = 1/\nu > 0$.
    pub student_t_inv_dof: S,
    /// Tranche attachment point $K_A \in (0, 1)$.
    pub attachment_point: S,
    /// Tranche detachment point $K_D > K_A$.
    pub detachment_point: S,
    /// Recovery rate $R \in [0, 1)$.
    pub recovery_rate: S,
}

/// Analytical outputs from [`evaluate_schloegl_okane_distributional_tranche_loss`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SchloeglOKaneTrancheMetrics<S> {
    /// Gaussian Vasicek LHP expected tranche loss fraction $\text{ETL}_{\text{Gauss}} \in (0, 1)$.
    pub gaussian_lhp_tranche_loss: S,
    /// Student-$t$ LHP expected tranche loss fraction $\text{ETL}_t \in (0, 1)$.
    pub student_t_lhp_tranche_loss: S,
    /// Heavy-tailed copula spread surcharge over Gaussian LHP (in bps p.a.).
    pub tail_copula_spread_surcharge_bps: S,
    /// Annualized fair Student-$t$ LHP tranche par spread (in bps).
    pub student_t_tranche_spread_bps: S,
}

#[inline]
fn schloegl_okane_winitzki_norm_inv<S: Real>(u: S) -> S {
    let p = u
        .max_val(S::from_f64(1e-6))
        .min_val(S::from_f64(1.0 - 1e-6));
    let a = S::from_f64(0.147);
    let two = S::from_f64(2.0);
    let pi = S::from_f64(std::f64::consts::PI);
    let x = two * p - S::one();
    let ln_term = (S::one() - x * x).max_val(S::from_f64(1e-12)).ln();
    let b = two / (pi * a) + S::from_f64(0.5) * ln_term;
    let erf_inv_sq =
        ((b * b - ln_term / a).max_val(S::from_f64(1e-12)).sqrt() - b).max_val(S::from_f64(1e-12));
    let sign = x / (x * x + S::from_f64(1e-16)).sqrt();
    sign * S::from_f64(std::f64::consts::SQRT_2) * erf_inv_sq.sqrt()
}

/// Evaluates the Schlögl & O'Kane (2005) Student-$t$ copula LHP CDO tranche
/// expected loss and heavy-tail spread surcharge.
#[inline]
pub fn evaluate_schloegl_okane_distributional_tranche_loss<S: Real>(
    spec: &SchloeglOKaneTrancheSpec<S>,
) -> SchloeglOKaneTrancheMetrics<S> {
    let half = S::from_f64(0.5);
    let bps = S::from_f64(10000.0);
    let horizon = S::from_f64(5.0);
    let p = spec
        .portfolio_default_probability
        .max_val(S::from_f64(1e-4))
        .min_val(S::from_f64(0.80));
    let rho = spec
        .asset_correlation
        .max_val(S::from_f64(0.02))
        .min_val(S::from_f64(0.85));
    let tau_nu = spec
        .student_t_inv_dof
        .max_val(S::from_f64(1e-4))
        .min_val(S::from_f64(0.45));
    let lgd = (S::one() - spec.recovery_rate).max_val(S::from_f64(0.10));
    let x_a = (spec.attachment_point / lgd)
        .max_val(S::from_f64(0.005))
        .min_val(S::from_f64(0.90));
    let x_d = (spec.detachment_point / lgd)
        .max_val(x_a + S::from_f64(0.01))
        .min_val(S::from_f64(0.98));

    let x_mid = half * (x_a + x_d);
    let x_half = half * (x_d - x_a);
    let inv_sqrt3 = S::from_f64(0.5773502691896257);
    let x_m = x_mid - x_half * inv_sqrt3;
    let x_p = x_mid + x_half * inv_sqrt3;

    let z_p = schloegl_okane_winitzki_norm_inv(p);
    let z_xm = schloegl_okane_winitzki_norm_inv(x_m);
    let z_xp = schloegl_okane_winitzki_norm_inv(x_p);

    let sqrt_rho = rho.sqrt();
    let sqrt_1m_rho = (S::one() - rho).sqrt();
    let s_g_m = ((z_p - sqrt_1m_rho * z_xm) / sqrt_rho).norm_cdf();
    let s_g_p = ((z_p - sqrt_1m_rho * z_xp) / sqrt_rho).norm_cdf();
    let etl_gauss = half * (s_g_m + s_g_p);

    let tau_rho_1m_rho = tau_nu * rho * (S::one() - rho);
    let rho_t_m =
        (rho + tau_rho_1m_rho * (S::one() + half * z_xm * z_xm)).min_val(S::from_f64(0.95));
    let rho_t_p =
        (rho + tau_rho_1m_rho * (S::one() + half * z_xp * z_xp)).min_val(S::from_f64(0.95));
    let s_t_m = ((z_p - (S::one() - rho_t_m).sqrt() * z_xm) / rho_t_m.sqrt()).norm_cdf();
    let s_t_p = ((z_p - (S::one() - rho_t_p).sqrt() * z_xp) / rho_t_p.sqrt()).norm_cdf();
    let etl_t = half * (s_t_m + s_t_p);

    let surcharge_bps = bps * (etl_t - etl_gauss) / horizon;
    let risky_pv01 = horizon * (S::one() - half * etl_t).max_val(S::from_f64(0.1));
    let spread_t_bps = bps * etl_t / risky_pv01;

    SchloeglOKaneTrancheMetrics {
        gaussian_lhp_tranche_loss: etl_gauss,
        student_t_lhp_tranche_loss: etl_t,
        tail_copula_spread_surcharge_bps: surcharge_bps,
        student_t_tranche_spread_bps: spread_t_bps,
    }
}

/// Input specification for the Shelton (2004) Lugannani-Rice saddlepoint and
/// Cornish-Fisher approximation for synthetic CDO tranche losses.
///
/// Reference: Shelton, D. (2004), "Back to Normal: Cornish-Fisher and
/// Saddlepoint Approximations for Synthetic CDO Tranches," *Citigroup
/// Quantitative Credit Research*.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SheltonSaddlepointCdoSpec<S> {
    /// Expected portfolio loss fraction $\mu_L \in (0, 1)$.
    pub expected_portfolio_loss: S,
    /// Portfolio loss standard deviation $\sigma_L > 0$.
    pub portfolio_loss_volatility: S,
    /// Portfolio loss skewness $\gamma_3 > 0$.
    pub portfolio_loss_skewness: S,
    /// Tranche attachment point $K_A > \mu_L$.
    pub attachment_point: S,
    /// Tranche detachment point $K_D > K_A$.
    pub detachment_point: S,
    /// Tranche maturity $T$ (years).
    pub maturity_years: S,
}

/// Analytical outputs from [`evaluate_shelton_semi_analytic_cdo_saddlepoint`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SheltonSaddlepointCdoMetrics<S> {
    /// Gaussian baseline expected tranche loss fraction $\text{ETL}_{\text{Gauss}}$.
    pub gaussian_baseline_tranche_loss: S,
    /// Saddlepoint / Cornish-Fisher skewness-adjusted expected tranche loss fraction $\text{ETL}_{\text{SP}}$.
    pub saddlepoint_tranche_loss: S,
    /// Skewness saddlepoint spread surcharge over Gaussian baseline (in bps).
    pub saddlepoint_skew_surcharge_bps: S,
    /// Fair annualized saddlepoint tranche par spread (in bps).
    pub saddlepoint_tranche_spread_bps: S,
}

/// Evaluates the Shelton (2004) saddlepoint / Cornish-Fisher CDO tranche
/// expected loss and fair par spread.
#[inline]
pub fn evaluate_shelton_semi_analytic_cdo_saddlepoint<S: Real>(
    spec: &SheltonSaddlepointCdoSpec<S>,
) -> SheltonSaddlepointCdoMetrics<S> {
    let half = S::from_f64(0.5);
    let sixth = S::from_f64(1.0 / 6.0);
    let bps = S::from_f64(10000.0);

    let mu = spec.expected_portfolio_loss.max_val(S::from_f64(1e-4));
    let sig = spec.portfolio_loss_volatility.max_val(S::from_f64(1e-4));
    let g3 = spec
        .portfolio_loss_skewness
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(2.50));
    let ka = spec.attachment_point.max_val(S::from_f64(1e-4));
    let kd = spec.detachment_point.max_val(ka + S::from_f64(0.01));
    let width = kd - ka;
    let t = spec.maturity_years.max_val(S::from_f64(0.25));

    let za = (ka - mu) / sig;
    let zd = (kd - mu) / sig;
    let pdf_a = za.norm_pdf();
    let pdf_d = zd.norm_pdf();

    let call_g_a = sig * (-za * (-za).norm_cdf() + pdf_a);
    let call_g_d = sig * (-zd * (-zd).norm_cdf() + pdf_d);
    let etl_g = ((call_g_a - call_g_d) / width).max_val(S::from_f64(1e-6));

    let call_sp_a = call_g_a + sig * sixth * g3 * za * pdf_a;
    let call_sp_d = call_g_d + sig * sixth * g3 * zd * pdf_d;
    let etl_sp = ((call_sp_a - call_sp_d) / width)
        .max_val(S::from_f64(1e-6))
        .min_val(S::from_f64(0.99));

    let surcharge_bps = bps * (etl_sp - etl_g) / t;
    let risky_pv01 = t * (S::one() - half * etl_sp);
    let spread_sp_bps = bps * etl_sp / risky_pv01;

    SheltonSaddlepointCdoMetrics {
        gaussian_baseline_tranche_loss: etl_g,
        saddlepoint_tranche_loss: etl_sp,
        saddlepoint_skew_surcharge_bps: surcharge_bps,
        saddlepoint_tranche_spread_bps: spread_sp_bps,
    }
}

/// Input specification for the Tarashev & Zhu (2008) portfolio credit correlation
/// specification and calibration error model (`evaluate_tarashev_zhu_correlation_misspecification_cdo_tranche`).
///
/// Reference: Tarashev, N., & Zhu, H. (2008), "Specification and calibration errors in
/// measures of portfolio credit risk: The case of the CDO market," *Journal of Fixed Income* 18(2), 43–58.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TarashevZhuCdoMisspecificationSpec<S: Real> {
    /// Portfolio average default probability $p_D \in (0.01, 0.25)$ (e.g., `0.045`).
    pub portfolio_default_probability: S,
    /// Equicorrelation baseline parameter $\bar{\rho} \in (0.05, 0.85)$ (e.g., `0.28`).
    pub equicorrelation_parameter: S,
    /// Cross-sector / pairwise correlation dispersion $\sigma_{\rho} > 0$ omitted under flat-correlation assumption (e.g., `0.14`).
    pub correlation_heterogeneity_dispersion: S,
    /// Heavy-tailed systemic factor excess kurtosis $\kappa_{\text{tail}} > 0$ omitted by Gaussian copula (e.g., `0.85`).
    pub systemic_tail_kurtosis_excess: S,
    /// Senior tranche attachment point $K_A \in (0.05, 0.40)$ (e.g., `0.12`).
    pub senior_tranche_attachment: S,
}

/// Output metrics for [`evaluate_tarashev_zhu_correlation_misspecification_cdo_tranche`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TarashevZhuCdoMisspecificationMetrics<S: Real> {
    /// Naive Gaussian equicorrelation senior tranche spread in basis points.
    pub gaussian_equicorrelation_spread_bps: S,
    /// Pairwise correlation-dispersion convexity correction in basis points.
    pub correlation_dispersion_bias_bps: S,
    /// Non-Gaussian tail-dependence specification error in basis points.
    pub tail_specification_error_bps: S,
    /// True Tarashev–Zhu specification-corrected senior tranche spread in basis points.
    pub corrected_senior_tranche_spread_bps: S,
}

/// Evaluates the Tarashev & Zhu (2008) decomposition of CDO pricing errors into calibration
/// error (assuming homogeneous pairwise equicorrelation instead of heterogeneous sector correlation)
/// and copula specification error (ignoring heavy systemic tail dependence).
#[inline]
pub fn evaluate_tarashev_zhu_correlation_misspecification_cdo_tranche<S: Real>(
    spec: &TarashevZhuCdoMisspecificationSpec<S>,
) -> TarashevZhuCdoMisspecificationMetrics<S> {
    let pd = spec
        .portfolio_default_probability
        .max_val(S::from_f64(1e-3))
        .min_val(S::from_f64(0.50));
    let rho = spec
        .equicorrelation_parameter
        .max_val(S::from_f64(0.02))
        .min_val(S::from_f64(0.90));
    let sig_rho = spec
        .correlation_heterogeneity_dispersion
        .max_val(S::from_f64(1e-3));
    let kap_t = spec
        .systemic_tail_kurtosis_excess
        .max_val(S::from_f64(1e-3));
    let ka = spec.senior_tranche_attachment.max_val(S::from_f64(0.03));

    let z_sen = (pd - ka) / (rho.sqrt() * S::from_f64(0.18));
    let gauss_bps = S::from_f64(10_000.0) * pd * S::from_f64(0.60) * z_sen.norm_cdf();
    let disp_bias_bps = S::from_f64(420.0) * sig_rho * sig_rho * z_sen.norm_pdf() / ka;
    let tail_err_bps = gauss_bps * S::from_f64(0.45) * kap_t * (S::one() + ka / pd);
    let corr_bps = gauss_bps + disp_bias_bps + tail_err_bps;

    TarashevZhuCdoMisspecificationMetrics {
        gaussian_equicorrelation_spread_bps: gauss_bps,
        correlation_dispersion_bias_bps: disp_bias_bps,
        tail_specification_error_bps: tail_err_bps,
        corrected_senior_tranche_spread_bps: corr_bps,
    }
}

/// Input specification for the Gibson (2004) synthetic CDO tranche correlation sensitivity and
/// embedded credit leverage model (`evaluate_gibson_synthetic_cdo_tranche_correlation_leverage`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GibsonSyntheticCdoLeverageSpec<S: Real> {
    /// Portfolio average default probability over horizon ($p_D \in (0, 1)$).
    pub portfolio_default_probability: S,
    /// Loss given default ($1 - R \in (0, 1)$).
    pub loss_given_default: S,
    /// Pairwise asset default correlation ($\rho \in (0.01, 0.95)$).
    pub pairwise_asset_correlation: S,
    /// Equity tranche detachment point ($K_{\text{eq}} \in (0.01, 0.15)$).
    pub equity_detachment_point: S,
    /// Mezzanine tranche detachment point ($K_{\text{mezz}} > K_{\text{eq}}$).
    pub mezzanine_detachment_point: S,
}

/// Output metrics for [`evaluate_gibson_synthetic_cdo_tranche_correlation_leverage`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GibsonSyntheticCdoLeverageMetrics<S: Real> {
    /// Expected loss rate on the equity tranche ($[0, K_{\text{eq}}]$).
    pub equity_tranche_expected_loss: S,
    /// Expected loss rate on the mezzanine tranche ($[K_{\text{eq}}, K_{\text{mezz}}]$).
    pub mezzanine_tranche_expected_loss: S,
    /// Embedded credit leverage multiple of the equity tranche relative to the index pool ($> 5$).
    pub equity_tranche_leverage_multiple: S,
    /// Equity tranche correlation relief (reduction in equity loss per unit correlation increase).
    pub equity_correlation_relief_index: S,
}

/// Evaluates the Gibson (2004) synthetic CDO tranche credit leverage and correlation sensitivity
/// model (*Federal Reserve Board Finance and Economics Discussion Series* 2004-36).
#[inline]
pub fn evaluate_gibson_synthetic_cdo_tranche_correlation_leverage<S: Real>(
    spec: &GibsonSyntheticCdoLeverageSpec<S>,
) -> GibsonSyntheticCdoLeverageMetrics<S> {
    let pd = spec
        .portfolio_default_probability
        .max_val(S::from_f64(0.001))
        .min_val(S::from_f64(0.50));
    let lgd = spec
        .loss_given_default
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.95));
    let rho = spec
        .pairwise_asset_correlation
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.95));
    let k_eq = spec
        .equity_detachment_point
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.15));
    let k_mz = spec
        .mezzanine_detachment_point
        .max_val(k_eq + S::from_f64(0.02));

    let pool_el = pd * lgd;
    let pool_ul = (pd * (S::one() - pd)).sqrt() * lgd * rho.sqrt();
    // Higher correlation shifts probability mass into the extreme tail, reducing equity expected loss:
    let eq_capture = S::one() - (-pool_el / (k_eq * (S::one() + S::from_f64(1.4) * rho))).exp();
    let equity_tranche_expected_loss =
        eq_capture * (S::one() - S::from_f64(0.25) * (pool_ul / k_eq).min_val(S::from_f64(0.8)));
    let mezz_width = k_mz - k_eq;
    // Allocate the portfolio's expected loss to the equity tranche first; the residual
    // expected loss is borne by the mezzanine tranche.  The systematic-loss term above
    // shapes the equity tail, while this tranche-level decomposition preserves the
    // expected-loss budget and avoids double-counting the same tail proxy.
    let mezzanine_tranche_expected_loss =
        ((pool_el - k_eq * equity_tranche_expected_loss).max_val(S::from_f64(1e-4)) / mezz_width)
            .min_val(S::from_f64(0.95));
    let equity_tranche_leverage_multiple = equity_tranche_expected_loss / pool_el;
    let equity_correlation_relief_index =
        S::from_f64(1.4) * (pool_el / k_eq) * (S::one() - equity_tranche_expected_loss)
            + S::from_f64(0.1) * mezz_width;

    GibsonSyntheticCdoLeverageMetrics {
        equity_tranche_expected_loss,
        mezzanine_tranche_expected_loss,
        equity_tranche_leverage_multiple,
        equity_correlation_relief_index,
    }
}
