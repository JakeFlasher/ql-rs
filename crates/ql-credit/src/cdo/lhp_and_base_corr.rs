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
    /// Linear interpolation with flat extrapolation. An empty or malformed
    /// strip has no implied correlation and returns NaN.
    pub fn interpolate(&self, detachment: f64) -> T {
        interp(
            detachment,
            &self.detachments,
            &self.base_correlations,
            T::from_f64,
        )
    }
}

fn interp<K: Real, T: Real>(x: K, strikes: &[K], values: &[T], lift: impl FnOnce(K) -> T) -> T {
    if strikes.is_empty()
        || strikes.len() != values.len()
        || !x.all_lanes_finite()
        || strikes
            .iter()
            .any(|k| !k.all_lanes_finite() || !(0. < k.val() && k.val() <= 1.))
        || strikes.windows(2).any(|w| w[0].val() >= w[1].val())
        || values
            .iter()
            .any(|v| !v.all_lanes_finite() || !(0. ..=1.).contains(&v.val()))
    {
        return T::from_f64(f64::NAN);
    }
    let i = strikes.partition_point(|k| k.val() < x.val());
    if i == strikes.len() {
        return values[i - 1];
    }
    if i == 0 || x.same_value_and_risk(&strikes[i]) || values[i].same_value_and_risk(&values[i - 1])
    {
        return values[i];
    }
    let w = (x - strikes[i - 1]) / (strikes[i] - strikes[i - 1]);
    values[i - 1] + (values[i] - values[i - 1]) * lift(w)
}

fn layer_legs<T: Real>(
    (attachment, detachment): (f64, f64),
    rho: T,
    hazard_rate: T,
    recovery_rate: T,
    risk_free_rate: T,
    payment_times: &[f64],
) -> Result<(T, T), crate::TrancheError> {
    let (a, d) = (T::from_f64(attachment), T::from_f64(detachment));
    let width = d - a;
    let mut prot = T::zero();
    let mut ann = T::zero();
    let mut prev_el = T::zero();
    let mut prev_t = 0.0;
    for &t in payment_times {
        if !t.is_finite() || t <= prev_t {
            return Err(crate::TrancheError::Date);
        }
        let dt = t - prev_t;
        let pd = -(-hazard_rate * t).exp_m1();
        let el = crate::try_gaussian_lhp_expected_tranche_loss(pd, recovery_rate, rho, a, d)?;
        let df = (-risk_free_rate * t).exp();
        prot += df * (el - prev_el).max_val(T::zero());
        ann += df * dt * (width - (el + prev_el) * 0.5).max_val(T::zero());
        prev_el = el;
        prev_t = t;
    }
    if prot.all_lanes_finite() && ann.all_lanes_finite() {
        Ok((prot, ann))
    } else {
        Err(crate::TrancheError::Numerical)
    }
}

/// Fit contiguous tranches starting at zero, using [O’Kane and Livesey
/// (2004), pp. 8–9](https://www.sfu.ca/~rjones/bus864/readings/OkaneLivesey_Lehman_2004_BaseCorr.pdf#page=8).
/// Upfront is a signed fraction of layer face. Running spreads are annual
/// decimals. Both legs settle at period ends, with premium on the period's
/// average outstanding balance. Each quote must identify an interior
/// correlation with nonzero slope. Errors restore the caller's tape.
pub fn try_bootstrap_base_correlation_curve<T: Real>(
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
        || quotes.is_empty()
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
        || quotes[0].attachment != 0.0
    {
        return Err("invalid base-correlation inputs".into());
    }
    ql_ad::TapeScope::rollback_on_err(|| {
        let mut detachments = Vec::with_capacity(quotes.len());
        let mut base_corrs = Vec::with_capacity(quotes.len());
        let mut prev_prot = T::zero();
        let mut prev_ann = T::zero();
        for q in quotes {
            let width = q.detachment - q.attachment;
            let base = (0., q.detachment);
            let target = |rho: f64| -> Result<f64, String> {
                let (pd, ad) = layer_legs(
                    base,
                    rho,
                    hazard_rate.val(),
                    recovery_rate.val(),
                    risk_free_rate.val(),
                    payment_times,
                )
                .map_err(|e| e.to_string())?;
                let protection = pd - prev_prot.val();
                let annuity = ad - prev_ann.val();
                Ok(
                    (protection - q.upfront.val() * width - q.running_spread.val() * annuity)
                        / width,
                )
            };
            // Search in asin(sqrt(ρ)) to resolve both square-root endpoints.
            // Recover the smaller of ρ and 1−ρ before subtracting.
            let correlation = |angle: f64| {
                if angle <= std::f64::consts::FRAC_PI_4 {
                    angle.sin().powi(2)
                } else {
                    1. - angle.cos().powi(2)
                }
            };
            let angle = ql_math::try_brent_solve(
                |x| target(correlation(x)),
                0.,
                std::f64::consts::FRAC_PI_2,
                0.,
                200,
                |e| e.to_string(),
            )?;
            let root = correlation(angle);
            if root == 0. || root == 1. {
                return Err("unidentifiable base correlation".into());
            }
            let residual = target(root)?;
            if !residual.is_finite() || residual.abs() > 1e-10 {
                return Err("base-correlation residual exceeds tolerance".into());
            }
            let c = ql_ad::Dual::<1>::from_value;
            let (pd, ad) = layer_legs(
                base,
                ql_ad::Dual::variable(root, 0),
                c(hazard_rate.val()),
                c(recovery_rate.val()),
                c(risk_free_rate.val()),
                payment_times,
            )
            .map_err(|e| e.to_string())?;
            let slope = pd.d[0] - q.running_spread.val() * ad.d[0];
            if !slope.is_finite() || slope == 0. {
                return Err("unidentifiable base correlation".into());
            }
            let legs = |rho| {
                layer_legs(
                    base,
                    rho,
                    hazard_rate,
                    recovery_rate,
                    risk_free_rate,
                    payment_times,
                )
            };
            let rho = ql_ad::try_ift_lift_1d_fallible(
                root,
                slope,
                |rho| {
                    let (pd, ad) = legs(rho)?;
                    let error =
                        pd - prev_prot - q.upfront * width - q.running_spread * (ad - prev_ann);
                    Ok(error - error.val())
                },
                |_| crate::TrancheError::Numerical,
            )
            .map_err(|e| e.to_string())?;
            let (pd, ad) = legs(rho).map_err(|e| e.to_string())?;
            if pd.val() < prev_prot.val() || ad.val() <= prev_ann.val() {
                return Err("inconsistent incremental base-correlation legs".into());
            }
            prev_prot = pd;
            prev_ann = ad;
            detachments.push(q.detachment);
            base_corrs.push(rho);
        }
        Ok(BaseCorrelationCurve {
            detachments,
            base_correlations: base_corrs,
            hazard_rate,
            recovery_rate,
            risk_free_rate,
            payment_times: payment_times.to_vec(),
        })
    })
}

/// Fit a base-correlation curve using [`try_bootstrap_base_correlation_curve`].
///
/// # Panics
/// Panics on invalid terms or calibration failure, including an unfittable
/// or unidentified quote. Use the checked sibling to handle errors.
pub fn bootstrap_base_correlation_curve<T: Real>(
    quotes: &[BaseCorrelationTrancheQuote<T>],
    hazard_rate: T,
    recovery_rate: T,
    risk_free_rate: T,
    payment_times: &[f64],
) -> BaseCorrelationCurve<T> {
    try_bootstrap_base_correlation_curve(
        quotes,
        hazard_rate,
        recovery_rate,
        risk_free_rate,
        payment_times,
    )
    .expect("invalid base-correlation calibration; use the checked sibling")
}

/// Protection-buyer value, fair spread and risky annuity. An invalid
/// curve or inconsistent incremental cash flows return NaNs.
pub fn price_mezzanine_tranche_base_correlation<T: Real>(
    curve: &BaseCorrelationCurve<T>,
    attachment: f64,
    detachment: f64,
    running_spread: T,
    notional: T,
) -> (T, T, T) {
    let width = detachment - attachment;
    if width <= 0. {
        return (T::zero(), T::zero(), T::zero());
    }
    ql_ad::TapeScope::rollback_on_err(|| {
        let legs = |a, d, rho| {
            layer_legs(
                (a, d),
                rho,
                curve.hazard_rate,
                curve.recovery_rate,
                curve.risk_free_rate,
                &curve.payment_times,
            )
        };
        let rho_d = curve.interpolate(detachment);
        let rho_a = curve.interpolate(attachment);
        // Flat dependence permits a direct layer. Subtracting nearly equal
        // equity prices loses both protection and annuity for thin layers.
        let (prot, ann) = if attachment <= 0. || rho_d.same_value_and_risk(&rho_a) {
            legs(attachment.max(0.), detachment, rho_d)?
        } else {
            let (pd, ad) = legs(0., detachment, rho_d)?;
            let (pa, aa) = legs(0., attachment, rho_a)?;
            (pd - pa, ad - aa)
        };
        if prot.val() < 0. || ann.val() <= 0. {
            return Err(crate::TrancheError::InconsistentLoss);
        }
        let tr_prot = prot / width * notional;
        let tr_ann = ann / width * notional;
        let fair = crate::cds_option::unit_spread(tr_prot, tr_ann);
        let npv_buyer = tr_prot - running_spread * tr_ann;
        Ok((npv_buyer, fair, tr_ann))
    })
    .unwrap_or_else(|_| {
        let nan = T::from_f64(f64::NAN);
        (nan, nan, nan)
    })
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
    /// Positive degrees of freedom of the common-scale Student copula.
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
    /// Expected loss on [bespoke detachment, LGD] per unit of layer notional.
    pub gaussian_copula_senior_tranche_loss: T,
    /// The same layer and marginal default probability under the Student copula.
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
    let unit = |x: T| x.all_lanes_finite() && (0.0..=1.0).contains(&x.val());
    if !unit(p) || !unit(r) || !unit(rho) || !k.all_lanes_finite() || k.val() < 0. {
        return T::from_f64(f64::NAN);
    }
    vasicek_lhp_closed_form_base_tranche_loss_with_lgd(p, T::one() - r, k, rho)
}

// Both entry points validate inputs before recording any LGD conversion.
pub(crate) fn vasicek_lhp_closed_form_base_tranche_loss_with_lgd<T: Real>(
    p: T,
    lgd: T,
    k: T,
    rho: T,
) -> T {
    use ql_ad::ScaledJetCoeff as Coeff;
    let boundary = |x: T| {
        T::lift_jet2_fn(
            &[x],
            0.,
            |_| Coeff::from_f64(f64::NAN),
            |_, _| Coeff::from_f64(f64::NAN),
        )
    };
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

    if T::derivative_order() > 2 {
        let short = z > 2.;
        let active =
            crate::lhp_layer::nested_layer([p, rho, T::zero(), q, lgd, T::one()], short, 0.);
        let risk = if short { active + k } else { active };
        return T::from_f64(lgd.val() * f) + (risk - risk.val());
    }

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
// Conditional on Y = chi-square(nu) / nu, the common-scale model is a
// Gaussian LHP with threshold c sqrt(Y), where c is the Student quantile.
// In u = sqrt(nu/2) log(Y) the Gamma density is proportional to
// exp(-(nu/2)(Y - 1 - log(Y))). Freeze the change of variable, differentiate
// the weight and divide by its integral to include normalization risk.
fn student_average<T: Real>(
    c: T,
    nu: T,
    rho: T,
    strikes: [Option<T>; 2],
    mut payoff: impl FnMut(T) -> Result<T, crate::TrancheError>,
) -> Result<T, crate::TrancheError> {
    use crate::TrancheError as E;
    let rt = (nu.val() * 0.5).sqrt();
    let mut cuts: Vec<T> = (-4..=4).map(|i| T::from_f64(i as f64 * 3.)).collect();
    if rt < 1. {
        cuts.extend((-4..=4).map(|i| T::from_f64(i as f64 * 3. * rt)));
    }
    // Gamma left tail is exponential for small shape. Cover rare
    // thresholds through the point where |c| sqrt(Y) is order one.
    let z = c.val().abs() / nu.val().sqrt();
    let center = if z > 1e150 {
        2. * rt * z.ln()
    } else {
        rt * (z * z).ln_1p()
    };
    let lower = (center + 12.).max(56. / rt + rt.min(6.));
    if !lower.is_finite() {
        return Err(E::Numerical);
    }
    let stride = 3_f64.max(8. / rt);
    let mut u = 12.;
    while u < lower {
        u += stride;
        cuts.push(T::from_f64(-u));
    }
    if c.val().abs() > 4. {
        for x in [0.25_f64, 1., 2., 4., 8., 12.] {
            let mode = 2. * rt * (x / c.val().abs()).ln();
            if mode < 0. && mode > -lower {
                cuts.push(T::from_f64(mode));
            }
        }
    }
    // Resolve each near-deterministic crossing. At zero correlation the
    // exact moving cut also transports the second boundary derivative.
    if rho.val() < 0.05 && c.val() != 0. {
        for z in strikes.into_iter().flatten() {
            let v = z * (T::one() - rho).sqrt();
            for j in [-9., -3., 0., 3., 9.] {
                let ratio = (v + j * rho.val().sqrt()) / c;
                if ratio.val() > 0. {
                    let t = ratio.ln() * (2. * rt);
                    if t.val() > -lower && t.val() < 12. {
                        cuts.push(t);
                    }
                }
            }
        }
    }
    cuts.sort_by(|x, y| {
        x.val().total_cmp(&y.val()).then_with(|| {
            y.has_nonzero_derivative_lanes()
                .cmp(&x.has_nonzero_derivative_lanes())
        })
    });
    cuts.dedup_by(|x, y| x.val() == y.val());
    let rule = ql_math::quadrature::gauss_legendre(if rt < 1. { 24 } else { 16 });
    let mut value = T::zero();
    let mut norm = T::zero();
    let shape = nu / nu.val();
    for pair in cuts.windows(2) {
        let half = (pair[1] - pair[0]) * 0.5;
        for (&node, &w) in rule.nodes().iter().zip(rule.weights()) {
            let u = pair[0] + half * (1. + node);
            let log_y = u / rt;
            if log_y.val() > 700. {
                continue;
            }
            let dev = u * u * ql_math::ou_moments::decay_moment2(-log_y);
            if dev.val() > 750. {
                continue;
            }
            let mass = (-shape * dev).exp() * half * w;
            norm += mass;
            let x = c * (log_y * 0.5).exp();
            value += mass * payoff(x)?;
        }
    }
    let result = value / norm;
    result
        .all_lanes_finite()
        .then_some(result)
        .ok_or(E::Numerical)
}

fn student_loss_tail<T: Real>(c: T, nu: T, rho: T, z: T) -> Result<T, crate::TrancheError> {
    let s = (T::one() - rho).sqrt();
    let v = rho.sqrt();
    student_average(c, nu, rho, [Some(z), None], |x| {
        Ok(if rho.val() == 0. {
            T::from_f64(f64::from(x.val() > z.val()))
        } else {
            ((x - s * z) / v).norm_cdf()
        })
    })
}

// Invert P(L / LGD > Phi(z)) = 1%. The quadrature transports the moving
// gamma cutoff at rho=0 and the implicit lift records only the final root.
pub(super) fn student_loss_99<T: Real>(p: T, rho: T, nu: T) -> Result<T, crate::TrancheError> {
    use crate::TrancheError as E;
    use ql_ad::Dual;
    if rho.val() == 1. || p.val() == 0. || p.val() == 1. {
        return Ok(T::from_f64(f64::from(p.val() > 0.01)));
    }
    let c = ql_math::student_t_quantile_active(p, nu).map_err(|_| E::Numerical)?;
    if c.val() == 0. && rho.val() == 0. {
        return Ok(T::from_f64(0.5));
    }
    let f = |z| student_loss_tail(c.val(), nu.val(), rho.val(), z).map(|v| v - 0.01);
    if f(-40.)? <= 0. {
        return Ok(T::zero());
    }
    if f(40.)? >= 0. {
        return Ok(T::one());
    }
    let z = ql_math::try_brent_solve(f, -40., 40., 1e-13, 100, |_| E::Numerical)?;
    if ![p, rho, nu].iter().any(T::has_nonzero_derivative_lanes) {
        return Ok(T::from_f64(norm_cdf(z)));
    }
    let d = Dual::<1>::from_value;
    let slope =
        student_loss_tail(d(c.val()), d(nu.val()), d(rho.val()), Dual::variable(z, 0))?.d[0];
    let root = ql_ad::try_ift_lift_1d_fallible(
        z,
        slope,
        |u| student_loss_tail(c, nu, rho, u).map(|v| v - 0.01),
        |_| E::Numerical,
    )?;
    Ok(root.norm_cdf())
}

pub(super) fn student_layer<T: Real>(
    p: T,
    r: T,
    rho: T,
    nu: T,
    a: T,
    d: T,
) -> Result<T, crate::TrancheError> {
    use crate::TrancheError as E;
    use crate::try_gaussian_lhp_expected_tranche_loss_fraction as gaussian;
    if !nu.all_lanes_finite()
        || nu.val() < f64::MIN_POSITIVE
        || ![p, r, rho, a, d]
            .iter()
            .all(|x| x.all_lanes_finite() && (0. ..=1.).contains(&x.val()))
        || a.val() > d.val()
    {
        return Err(E::Domain);
    }
    let g = T::one() - r;
    let width = d - a;
    if p.val() == 0.
        || p.val() == 1.
        || rho.val() == 1.
        || a.val() >= g.val()
        || width.val() == 0.
        || (a.val() == 0. && d.val() >= g.val())
        || p.val() == 0.5 && !p.has_nonzero_derivative_lanes()
    {
        return gaussian(p, r, rho, a, d);
    }
    if rho.val() == 0. && rho.has_nonzero_derivative_lanes() {
        return Err(E::UndefinedRisk);
    }
    let c = ql_math::student_t_quantile_active(p, nu).map_err(|_| E::Numerical)?;
    let cut = |k: T| {
        if k.val() < 0.5 * g.val() {
            inv_norm_cdf(k / g)
        } else {
            -inv_norm_cdf((g - k) / g)
        }
    };
    let lo = (a.val() > 0.).then(|| cut(a));
    let hi = (d.val() < g.val()).then(|| cut(d));
    let s = (T::one() - rho).sqrt();
    let v = rho.val().sqrt();
    let lw = (g / width).ln();
    student_average(c, nu, rho, [lo, hi], |x| {
        if rho.val() == 0. {
            return Ok((x.norm_cdf() * g - a).max_val(T::zero()).min_val(width) / width);
        }
        // A capped loss is Phi2(x,z;s); the senior excess is Phi2(x,-z;-s).
        // Evaluate the smaller orthants, avoiding subtraction from the pool.
        let cap = |z| ql_math::scaled_bivariate_normal_cdf(lw, x, z, s, v);
        let excess = |z: T| ql_math::scaled_bivariate_normal_cdf(lw, x, -z, -s, v);
        Ok(match (lo, hi) {
            (None, Some(h)) => cap(h),
            (Some(l), None) => excess(l),
            (Some(_), Some(_)) if width.val() < 1e-4 * g.val() => {
                if x.val() > 0. {
                    T::one() - gaussian((-x).norm_cdf(), r, rho, g - d, g - a)?
                } else {
                    gaussian(x.norm_cdf(), r, rho, a, d)?
                }
            }
            (Some(l), Some(h)) if h.val() < 0. && x.val() > s.val() * l.val() => cap(h) - cap(l),
            (Some(l), Some(h)) => excess(l) - excess(h),
            (None, None) => x.norm_cdf() * g / width,
        })
    })
}

fn mapped_layer<T: Real>(p: T, r: T, a: T, d: T, ra: T, rd: T) -> (T, T, T) {
    let valid = [p, r, a, d]
        .iter()
        .all(|v| v.all_lanes_finite() && (0. ..=1.).contains(&v.val()))
        && a.val() < d.val();
    // At vanishing PD the probability of reaching a positive strike
    // decays as p^(1/ρ+o(1)). Below that derivative order every positive
    // base cap therefore has the whole pool's jet.
    let sparse = |rho: T| {
        rho.all_lanes_finite()
            && (0. ..=1.).contains(&rho.val())
            && rho.val() * (T::derivative_order() as f64) < 1.
    };
    if valid
        && p.val() == 0.
        && p.has_nonzero_derivative_lanes()
        && (a.val() > 0. || !a.has_nonzero_derivative_lanes())
        && sparse(ra)
        && sparse(rd)
    {
        let pool = (T::one() - r) * p;
        return if a.val() == 0. {
            (T::zero(), pool, pool / d)
        } else {
            (pool, pool, T::zero())
        };
    }
    let low = vasicek_lhp_closed_form_base_tranche_loss(p, r, a, ra);
    let high = vasicek_lhp_closed_form_base_tranche_loss(p, r, d, rd);
    let nan = T::from_f64(f64::NAN);
    let fraction = if !valid {
        nan
    } else if ((p.val() == 0. || p.val() == 1.) && !p.has_nonzero_derivative_lanes())
        || a.val() > 1. - r.val()
        || (a.val() == 0. && !a.has_nonzero_derivative_lanes() && d.val() >= 1. - r.val())
    {
        // Deterministic losses and full coverage do not need a fitted strip.
        crate::try_gaussian_lhp_expected_tranche_loss_fraction(p, r, T::zero(), a, d).unwrap_or(nan)
    } else if ra.same_value_and_risk(&rd) {
        crate::try_gaussian_lhp_expected_tranche_loss_fraction(p, r, rd, a, d).unwrap_or(nan)
    } else {
        // Inconsistent base caps leave the normalized loss undefined.
        let loss = (high - low) / (d - a);
        if (0. ..=1.).contains(&loss.val()) {
            loss
        } else {
            nan
        }
    };
    (low, high, fraction)
}

// Hold the two calibrated strike correlations constant through time.
// A terminal loss may be well defined while an intermediate cashflow
// implies negative protection and therefore no consistent running quote.
fn mapped_spread<T: Real>(t: T, r: T, layer: impl Fn(T) -> T) -> T {
    let nan = T::from_f64(f64::NAN);
    if t.val() <= 0. || !t.all_lanes_finite() || !r.all_lanes_finite() {
        return nan;
    }
    ql_ad::TapeScope::rollback_on_err(|| {
        let (mut previous, mut valid) = (0., true);
        let (_, spread) = super::basket_and_copula::tranche_legs(t, r, |u| {
            let loss = layer(u);
            valid &= loss.all_lanes_finite() && (previous..=1.).contains(&loss.val());
            previous = loss.val();
            loss
        });
        (valid && spread.all_lanes_finite())
            .then_some(spread * 1e4)
            .ok_or(())
    })
    .unwrap_or(nan)
}

/// With exponent one the strike map equates strike divided by expected
/// pool loss, the [normalized-width convention](https://www.risk.net/sites/default/files/import_unmanaged/risk.net/data/risk/pdf/articles/2007/092-095_Risk_1207.pdf#page=4).
/// A fixed zero exponent bypasses the map. A diverging strike reports
/// infinity and uses flat extrapolation. An indeterminate ratio or a
/// missing correlation strip leaves dependent outputs unavailable (NaN).
///
/// The spread uses 20 equal periods and midpoint protection, with fees on
/// each period's average outstanding face. An infeasible loss path has no
/// spread. The senior layer runs from detachment to LGD.
pub fn price_okane_bespoke_tranche_and_student_t_basket<T: Real>(
    s: &OKaneBespokeBaseCorrelationSpec<T>,
) -> OKaneBespokeBaseCorrelationReport<T> {
    let (zero, one, nan) = (T::zero(), T::one(), T::from_f64(f64::NAN));
    let (t, r) = (s.maturity, s.bespoke_recovery_rate);
    let (a, d) = (s.bespoke_attachment, s.bespoke_detachment);
    let (gamma, index) = (s.strike_mapping_exponent_gamma, s.index_expected_loss);
    let rates = &s.bespoke_hazard_rates;
    let valid = !rates.is_empty()
        && rates.iter().all(|h| h.all_lanes_finite() && h.val() >= 0.)
        && t.all_lanes_finite()
        && t.val() >= 0.
        && r.all_lanes_finite()
        && (0. ..=1.).contains(&r.val());
    let probability = |u: T| {
        if !valid {
            return nan;
        }
        rates.iter().fold(zero, |sum, &h| sum - (-h * u).exp_m1()) / rates.len() as f64
    };
    let p = probability(t);
    let g = one - r;
    let el = g * p;
    let map = |k: T| {
        if !k.all_lanes_finite() || !(0. ..=1.).contains(&k.val()) || !gamma.all_lanes_finite() {
            return nan;
        }
        if gamma.val() == 0. && !gamma.has_nonzero_derivative_lanes()
            || k.val() == 0. && !k.has_nonzero_derivative_lanes()
        {
            return k;
        }
        if !valid || !index.all_lanes_finite() || !(0. ..=1.).contains(&index.val()) {
            return nan;
        }
        let no_loss = p.val() == 0. || g.val() == 0.;
        if no_loss || index.val() == 0. {
            if no_loss && index.val() == 0. || gamma.val() == 0. {
                return nan;
            }
            if no_loss == (gamma.val() > 0.) {
                return T::from_f64(f64::INFINITY);
            }
            let ratio = if no_loss {
                (el / index).pow(-gamma)
            } else {
                (index / el).pow(gamma)
            };
            return k * ratio;
        }
        let log_ratio = if el.val().is_normal() {
            ql_math::scaled_math::log_ratio(index, el)
        } else {
            ql_math::scaled_math::log_ratio(index, p) - g.ln()
        };
        let x = gamma * log_ratio;
        if x.val() > 700. && k.val() > 0. {
            (x + k.ln()).exp()
        } else {
            crate::dated_affine_survival::weighted_exp(x, k)
        }
    };
    let (ka, kd) = (map(a), map(d));
    let correlation = |k: T| {
        let strike = if k.val() == f64::INFINITY { one } else { k };
        interp(
            strike,
            &s.index_detachments,
            &s.index_base_correlations,
            std::convert::identity,
        )
    };
    let (ra, rd) = (correlation(ka), correlation(kd));
    let layer = |pd| mapped_layer(pd, r, a, d, ra, rd).2;
    let frac = layer(p);
    let spread = mapped_spread(t, s.risk_free_rate, |u| {
        if u.same_value_and_risk(&t) {
            frac
        } else {
            layer(probability(u))
        }
    });
    let nu = s.student_t_dof_nu;
    let tail = ql_math::student_t_copula_tail(rd, nu).unwrap_or(nan);
    let (senior, t_senior) = if valid
        && (0. ..=1.).contains(&d.val())
        && (d.val() >= g.val() || p.val() == 0. && !p.has_nonzero_derivative_lanes())
    {
        (zero, zero)
    } else {
        let senior =
            crate::try_gaussian_lhp_expected_tranche_loss_fraction(p, r, rd, d, g).unwrap_or(nan);
        let t_senior =
            ql_ad::TapeScope::rollback_on_err(|| student_layer(p, r, rd, nu, d, g)).unwrap_or(nan);
        (senior, t_senior)
    };
    OKaneBespokeBaseCorrelationReport {
        bespoke_expected_loss: el,
        mapped_standard_attachment: ka,
        mapped_standard_detachment: kd,
        mapped_attachment_base_corr: ra,
        mapped_detachment_base_corr: rd,
        bespoke_tranche_expected_loss_lhp: frac,
        bespoke_tranche_par_spread_bps: spread,
        gaussian_copula_senior_tranche_loss: senior,
        student_t_copula_senior_tranche_loss: t_senior,
        student_t_tail_dependence_lambda: tail,
    }
}

// O'Kane (2008) & Brigo–Pallavicini–Torresetti (2010) Synthetic CDO Tranche
// Base-correlation skew and Vasicek expected tranche loss.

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

/// Twenty equal periods, midpoint protection and premiums discounted to
/// each period end on its average balance. The two base correlations are
/// fixed over time. Inconsistent loss paths return NaN for the spread.
/// The fixed-correlation right derivative of the detachment base leg
/// is the probability that the pool loss strictly exceeds the strike.
pub fn evaluate_okane_cdo_base_correlation_tranche<T: Real>(
    spec: &OKaneCdoBaseCorrelationTrancheSpec<T>,
) -> OKaneCdoBaseCorrelationTrancheReport<T> {
    let t = spec.maturity_years_t;
    let (a, d) = (spec.attachment_point_k1, spec.detachment_point_k2);
    let (ra, rd) = (spec.base_correlation_k1_rho1, spec.base_correlation_k2_rho2);
    let p = -(-spec.portfolio_hazard_rate_lambda * t).exp_m1();
    let g = T::one() - spec.recovery_rate_r;
    let (el_k1, el_k2, etl_mezz) = mapped_layer(p, spec.recovery_rate_r, a, d, ra, rd);
    let spread_bps = mapped_spread(t, spec.ois_discount_rate_r, |u| {
        if u.same_value_and_risk(&t) {
            return etl_mezz;
        }
        let pd = -(-spec.portfolio_hazard_rate_lambda * u).exp_m1();
        mapped_layer(pd, spec.recovery_rate_r, a, d, ra, rd).2
    });
    let mono_deriv = if d.val() >= g.val() || p.val() == 0. {
        T::zero()
    } else if rd.val() == 0. {
        T::from_f64(f64::from(g.val().mul_add(p.val(), -d.val()) > 0.))
    } else if rd.val() == 1. || p.val() == 1. {
        p
    } else {
        let b = if d.val() < 0.5 * g.val() {
            inv_norm_cdf(d / g)
        } else {
            -inv_norm_cdf((g - d) / g)
        };
        ((inv_norm_cdf(p) - (T::one() - rd).sqrt() * b) / rd.sqrt()).norm_cdf()
    };
    OKaneCdoBaseCorrelationTrancheReport {
        expected_portfolio_loss_fraction: g * p,
        equity_base_tranche_expected_loss_k1: el_k1,
        senior_base_tranche_expected_loss_k2: el_k2,
        mezzanine_expected_tranche_loss_etl: etl_mezz,
        base_correlation_skew_slope: (rd - ra) / (d - a),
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

/// Flat hazard and continuous premiums. Front-end losses are discounted
/// to their default times. The strike upfront uses the risky annuity at
/// the strike hazard, with the same survival to expiry as the forward.
/// If no premium annuity remains, the spread is undefined but front-end
/// protection still contributes to the option's cash value.
pub fn evaluate_pedersen_okane_index_option_fep_smile<T: Real>(
    spec: &PedersenOkaneIndexOptionFepSmileSpec<T>,
) -> PedersenOkaneIndexOptionFepSmileReport<T> {
    use ql_math::ou_moments::{decay_ratio, exponential_b};
    let s = spec.spot_index_spread_s0;
    let k = spec.strike_spread_k;
    let c = spec.standard_running_coupon_c;
    let te = spec.option_expiry_years_te;
    let tenor = spec.index_maturity_years_tm - te;
    let g = T::one() - spec.recovery_rate_r;
    let r = spec.ois_discount_rate_r;
    let rate = r + s / g;
    let rate_k = r + k / g;
    let mid = decay_ratio(rate * tenor);
    let annuity = (-rate * te).exp() * tenor * mid;
    let fep = s * crate::discounted_annuity(rate, te);
    let forward = if annuity.val() > 0. {
        s + fep / annuity
    } else {
        T::from_f64(f64::NAN)
    };

    // Use the annuity difference around equal spreads. This retains
    // the coupon adjustment even when both annuities round to one.
    let delta = (s - k) / g * tenor;
    let (strike, gap) = if delta.val().abs() <= 0.5 {
        let change = (k - c) * delta * exponential_b(rate_k * tenor, delta, 1.) / mid;
        (k + change, (s - k) - change)
    } else {
        let upfront = (k - c) * decay_ratio(rate_k * tenor) / mid;
        (c + upfront, (s - c) - upfront)
    };
    let cash = s.mul_add(annuity, fep);
    let cost = strike * annuity;
    let difference = gap.mul_add(annuity, fep);
    let option = |payer| {
        ql_vol::black76_price_with_difference(
            cash,
            cost,
            difference,
            spec.spread_volatility_sigma,
            te,
            T::from_f64(1e4),
            payer,
        )
    };
    let payer = option(true);
    let receiver = option(false);
    PedersenOkaneIndexOptionFepSmileReport {
        forward_risky_pv01: annuity,
        front_end_protection_pv: fep,
        fep_adjusted_forward_spread: forward,
        exercise_adjusted_strike_spread: strike,
        payer_index_swaption_pv_bps: payer,
        receiver_index_swaption_pv_bps: receiver,
        payer_receiver_parity_residual: (payer - receiver) - difference * 1e4,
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
    /// Unavailable (NaN) without a loss timeline and payment terms.
    pub mezzanine_tranche_spread_bps: S,
}

/// Evaluates the O'Kane & Livesey (2004) base correlation difference
/// `EL(K_A, K_D) = EL(0, K_D; rho(K_D)) - EL(0, K_A; rho(K_A))`.
/// The Gaussian loss fraction uses unit LGD and p = portfolio expected
/// loss. A terminal loss alone does not determine a running spread.
#[inline]
pub fn evaluate_okane_livesey_base_correlation_tranche<S: Real>(
    spec: &OKaneLiveseyBaseCorrelationSpec<S>,
) -> OKaneLiveseyBaseCorrelationMetrics<S> {
    let (el_0_ka, el_0_kd, mezz_frac) = mapped_layer(
        spec.portfolio_expected_loss,
        S::zero(),
        spec.attachment_point_ka,
        spec.detachment_point_kd,
        spec.base_correlation_attachment,
        spec.base_correlation_detachment,
    );

    OKaneLiveseyBaseCorrelationMetrics {
        equity_base_expected_loss_ka: el_0_ka,
        equity_base_expected_loss_kd: el_0_kd,
        mezzanine_tranche_loss_fraction: mezz_frac,
        mezzanine_tranche_spread_bps: S::from_f64(f64::NAN),
    }
}

/// Homogeneous factor scenario. PD, asset correlation, LGD and strikes
/// are fractions in `[0, 1]` with a positive layer width.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GlassermanSuchintabandidCdoSpec<S: Real> {
    /// Marginal horizon default probability, held fixed through the perturbation.
    pub marginal_default_prob: S,
    pub asset_correlation: S,
    /// Signed standardized third cumulant of the common asset factor.
    pub systemic_factor_skewness: S,
    pub attachment_point: S,
    pub detachment_point: S,
    pub loss_given_default: S,
    /// Years. Only the annualized spread illustration requires this input.
    pub maturity_years: S,
}

/// Gaussian large-pool reference with a first-order systemic skew scenario.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GlassermanSuchintabandidCdoMetrics<S: Real> {
    /// Mean loss as a fraction of pool notional.
    pub expected_portfolio_loss: S,
    /// Square root of the first-order approximation to pool loss variance.
    pub portfolio_loss_volatility: S,
    /// Approximate expected loss as a fraction of layer notional.
    pub expanded_tranche_loss_fraction: S,
    /// Annualized basis points assuming zero rates and linear loss accrual.
    pub fair_tranche_spread_bps: S,
}

fn linear_loss_spread<S: Real>(loss: S, t: S) -> S {
    if t.val() > 0. && t.all_lanes_finite() {
        loss * 1e4 / (t * (S::one() - loss * 0.5))
    } else {
        S::from_f64(f64::NAN)
    }
}

// Gaussian joint default less p², corrected by the first-order change
// in E[L²]. Use Plackett's integral when subtraction loses the covariance
// or the variance itself can underflow before taking its square root.
fn factor_deviation<S: Real>(p: S, rho: S, z: S, skew: S) -> S {
    let b = rho.sqrt();
    let s = (S::one() - rho).sqrt();
    let v = S::one() + rho;
    let adj = skew * b * s * z * (rho + 3.) / (v * v.sqrt() * 3.);
    let limit = p.val().sqrt() * (1. - p.val()).sqrt();
    let (scale, variance) = if rho.val() > 1e-3 && z.val().abs() < 20. {
        let (q, x) = if p.val() <= 0.5 {
            (p, z)
        } else {
            (S::one() - p, -z)
        };
        let base = bivariate_normal_cdf(x, x, rho) - q * q;
        (
            S::one(),
            base + rho * adj * z.norm_pdf() * (s * z / v.sqrt()).norm_pdf(),
        )
    } else {
        // Scale by ρ exp(−z²/(1+ρ))/(2π). In a rare tail substitute
        // r = sin(asin(ρ)(1−u³)) to resolve the upper endpoint.
        let zz = z * z / v;
        let mut sum = S::zero();
        if rho.val() <= 1e-3 {
            for (u, w) in ql_math::quadrature::gauss_legendre(8).unit_interval() {
                let r = rho * u;
                sum +=
                    (-zz * rho * (1. - u) / (S::one() + r)).exp() * w / (S::one() - r * r).sqrt();
            }
        } else {
            let angle = (rho / (s * v.sqrt())).atan();
            for (u, w) in ql_math::quadrature::gauss_legendre(24).unit_interval() {
                for x in [0.5 * u, 0.5 * u + 0.5] {
                    let r = (angle * (1. - x * x * x)).sin();
                    sum += (-zz * (rho - r) / (S::one() + r)).exp() * (1.5 * x * x * w);
                }
            }
            sum *= angle / rho;
        }
        (
            b * (-zz * 0.5).exp() / std::f64::consts::TAU.sqrt(),
            sum + adj,
        )
    };
    if variance.val() >= 0. && scale.val() * variance.val().sqrt() <= limit {
        scale * variance.sqrt()
    } else {
        S::from_f64(f64::NAN)
    }
}

// At strike K, u = Φ⁻¹(K/g), x = (z−s u)/b. Moving the marginal
// default threshold by γ b³(z²−1)/6 gives the survival response
// φ(x)[1−x²+ρ(z²−1)]/6. Average that response over the layer.
fn factor_skew_slope<S: Real>(p: S, g: S, rho: S, z: S, a: S, d: S) -> S {
    let b = rho.sqrt();
    let s = (S::one() - rho).sqrt();
    let width = d - a;
    let cut = |k: S, extra: f64| {
        let lower = k.val() <= g.val() * 0.5;
        let tail = if lower { k } else { g - k };
        let q = inv_norm_cdf(tail / g);
        let u = if lower { q } else { -q };
        let mut gap = z - s * u;
        if rho.val() < 1e-4 {
            let accurate =
                crate::lhp_risk::factor_cut(p.val(), z.val(), g.val(), rho.val(), k.val(), extra);
            gap = (gap - gap.val()) - accurate * b.val();
        }
        (gap / b, q, tail)
    };
    if a.val() > 0.
        && d.val() < g.val()
        && width.val() <= 0.01 * a.val().min(g.val() - d.val())
        && crate::lhp_risk::lhp_quantile_span(g.val(), a.val(), d.val()) < 0.1 * b.val()
    {
        let mut sum = S::zero();
        for (u, w) in ql_math::quadrature::gauss_legendre(8).unit_interval() {
            let k = a + width * u;
            let (x, _, _) = cut(k, (a.val() - k.val()) + width.val() * u);
            if x.val().abs() < 40. {
                sum += x.norm_pdf() * (S::one() - x * x + rho * (z * z - 1.)) * (w / 6.);
            }
        }
        return sum;
    }
    // A primitive of the strike response is −g b s φ(u) φ(x)(x+b z)/6.
    // Use the smaller of K and g−K to scale φ(u) by the true layer width.
    let boundary = |k: S| {
        if k.val() <= 0. || k.val() >= g.val() {
            return S::zero();
        }
        let (x, q, tail) = cut(k, 0.);
        if x.val().abs() >= 40. {
            return S::zero();
        }
        let weight = ql_math::normal_inverse_mills_ratio_ad(q) * (x + b * z) * x.norm_pdf();
        ql_math::scaled_math::mul_ratio(weight, tail, width)
    };
    (boundary(a) - boundary(d)) * b * s / 6.
}

/// Exact Gaussian LHP reference. The optional correction uses the first
/// Edgeworth term for the systemic factor, holding marginal default fixed.
/// This is a local sensitivity scenario, separate from the multifactor
/// Gaussian correlation expansion of Glasserman and Suchintabandid (2007).
/// A skew alone cannot identify a non-Gaussian copula. Invalid probabilities,
/// nonphysical variance or an estimated loss outside `[0, 1]` give NaN
/// for the affected outputs. At a singular endpoint active risk can
/// be unavailable even when the passive price exists.
pub fn evaluate_glasserman_suchintabandid_correlation_copula_cdo_tranche<S: Real>(
    spec: &GlassermanSuchintabandidCdoSpec<S>,
) -> GlassermanSuchintabandidCdoMetrics<S> {
    let p = spec.marginal_default_prob;
    let rho = spec.asset_correlation;
    let g = spec.loss_given_default;
    let a = spec.attachment_point;
    let d = spec.detachment_point;
    let skew = spec.systemic_factor_skewness;
    let nan = S::from_f64(f64::NAN);
    let valid = |x: S| x.all_lanes_finite() && (0.0..=1.0).contains(&x.val());
    let mean = if valid(p) && valid(g) { p * g } else { nan };
    let (sd, loss) = if !valid(p) || !valid(g) || !valid(rho) || !skew.all_lanes_finite() {
        (nan, nan)
    } else {
        let base = if d.val() > a.val() {
            crate::lhp_layer::fraction_with_lgd(p, g, rho, a, d).unwrap_or(nan)
        } else {
            nan
        };
        if g.val() == 0. && !g.has_nonzero_derivative_lanes() {
            (S::zero(), base)
        } else if p.val() == 0. || p.val() == 1. || rho.val() == 0. || rho.val() == 1. {
            let sd = if ((p.val() == 0. || p.val() == 1.) && p.has_nonzero_derivative_lanes())
                || ((rho.val() == 0. || rho.val() == 1.) && rho.has_nonzero_derivative_lanes())
            {
                nan
            } else if rho.val() == 1. && p.val() > 0. && p.val() < 1. {
                g * (p * (S::one() - p)).sqrt()
            } else {
                S::zero()
            };
            (sd, base)
        } else {
            let z = inv_norm_cdf(p);
            let sd = g * factor_deviation(p, rho, z, skew);
            let loss = if !base.val().is_finite()
                || a.val() >= g.val()
                || a.val() == 0. && d.val() >= g.val()
                || skew.val() == 0. && !skew.has_nonzero_derivative_lanes()
            {
                base
            } else if sd.val().is_finite() {
                ql_ad::TapeScope::rollback_on_err(|| {
                    let adjusted = base + skew * factor_skew_slope(p, g, rho, z, a, d);
                    valid(adjusted).then_some(adjusted).ok_or(())
                })
                .unwrap_or(nan)
            } else {
                nan
            };
            (sd, loss)
        }
    };
    let loss = if valid(loss) { loss } else { nan };
    GlassermanSuchintabandidCdoMetrics {
        expected_portfolio_loss: mean,
        portfolio_loss_volatility: sd,
        expanded_tranche_loss_fraction: loss,
        fair_tranche_spread_bps: linear_loss_spread(loss, spec.maturity_years),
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

/// Evaluates the Schlögl & O'Kane (2005) Student-$t$ copula LHP CDO tranche
/// expected loss and signed spread difference. Both spreads assume a five-year
/// horizon and half the terminal loss on average. Zero inverse degrees of
/// freedom selects the Gaussian limit.
#[inline]
pub fn evaluate_schloegl_okane_distributional_tranche_loss<S: Real>(
    spec: &SchloeglOKaneTrancheSpec<S>,
) -> SchloeglOKaneTrancheMetrics<S> {
    let p = spec.portfolio_default_probability;
    let rho = spec.asset_correlation;
    let r = spec.recovery_rate;
    let (a, d) = (spec.attachment_point, spec.detachment_point);
    let tau = spec.student_t_inv_dof;
    let etl_gauss = crate::try_gaussian_lhp_expected_tranche_loss_fraction(p, r, rho, a, d)
        .unwrap_or_else(|_| S::from_f64(f64::NAN));
    let etl_t = if tau.val() == 0. && !tau.has_nonzero_derivative_lanes() {
        etl_gauss
    } else {
        ql_ad::TapeScope::rollback_on_err(|| student_layer(p, r, rho, S::one() / tau, a, d))
            .unwrap_or_else(|_| S::from_f64(f64::NAN))
    };
    let spread = |x: S| x * 2000. / (S::one() - x * 0.5);
    let spread_t_bps = spread(etl_t);
    let surcharge_bps = spread_t_bps - spread(etl_gauss);
    SchloeglOKaneTrancheMetrics {
        gaussian_lhp_tranche_loss: etl_gauss,
        student_t_lhp_tranche_loss: etl_t,
        tail_copula_spread_surcharge_bps: surcharge_bps,
        student_t_tranche_spread_bps: spread_t_bps,
    }
}

/// Moment inputs for a normal stop-loss approximation and its first
/// Edgeworth correction. Losses and strike levels are pool fractions.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SheltonSaddlepointCdoSpec<S> {
    pub expected_portfolio_loss: S,
    pub portfolio_loss_volatility: S,
    /// Signed standardized third central moment. Unused at zero variance.
    pub portfolio_loss_skewness: S,
    pub attachment_point: S,
    pub detachment_point: S,
    /// Years. Only the annualized spread illustration requires this input.
    pub maturity_years: S,
}

/// Moment estimates. Historical saddlepoint field names are retained.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SheltonSaddlepointCdoMetrics<S> {
    /// Expected loss per unit layer face under an unbounded normal proxy.
    pub gaussian_baseline_tranche_loss: S,
    /// Expected layer loss fraction after the first Edgeworth correction.
    pub saddlepoint_tranche_loss: S,
    /// Signed difference between adjusted and normal running quotes, in bp.
    pub saddlepoint_skew_surcharge_bps: S,
    /// Annualized basis points assuming zero rates and linear loss accrual.
    pub saddlepoint_tranche_spread_bps: S,
}

// Average the normal tail and its first skew derivative across the
// strikes. Use the digital directly when the stop-losses would cancel.
fn moment_layer<S: Real>(mu: S, sigma: S, a: S, d: S) -> (S, S) {
    let width = d - a;
    if sigma.val() == 0. {
        let v = if width.val() == 0. {
            if mu.val() > a.val() {
                S::one()
            } else {
                S::zero()
            }
        } else {
            (mu - a).max_val(S::zero()).min_val(width) / width
        };
        return (v, S::zero());
    }
    let za = (a - mu) / sigma;
    let zd = (d - mu) / sigma;
    if za.val() >= 40. {
        return (S::zero(), S::zero());
    }
    if zd.val() <= -40. {
        return (S::one(), S::zero());
    }
    if width.val() * (1. + za.val().abs()) <= 0.25 * sigma.val() {
        let mut baseline = S::zero();
        let mut skew = S::zero();
        let span = width / sigma;
        for (u, w) in ql_math::quadrature::gauss_legendre(8).unit_interval() {
            let z = za + span * u;
            baseline += (-z).norm_cdf() * w;
            skew += (z * z - 1.) * z.norm_pdf() * (w / 6.);
        }
        return (baseline, skew);
    }
    let option =
        |strike, call| ql_vol::bachelier_price(mu, strike, sigma, S::one(), S::one(), call);
    let baseline = if mu.val() <= a.val() {
        (option(a, true) - option(d, true)) / width
    } else if mu.val() >= d.val() {
        S::one() - (option(d, false) - option(a, false)) / width
    } else {
        (mu - a + (option(a, false) - option(d, true))) / width
    };
    let hermite = |z: S| {
        if z.val().abs() < 40. {
            z * z.norm_pdf()
        } else {
            S::zero()
        }
    };
    let skew = (hermite(za) - hermite(zd)) * (sigma / width) / 6.;
    (baseline, skew)
}

/// First-order Edgeworth stop-loss approximation, using the skew term in
/// Reijnen, Albers and Kallenberg (2003). A saddlepoint needs a
/// cumulant generating function, which the three moments do not specify.
/// Use [`crate::SaddlePointLossModel`] for a conditional portfolio law.
///
/// For equal strikes use the strict exceedance probability. For zero
/// variance the layer payoff is deterministic. Require 0 ≤ A ≤ D ≤ 1 and
/// a mean and variance consistent with `[0, 1]`. An invalid input or an
/// expansion outside `[0, 1]` returns NaN in the affected fields.
pub fn evaluate_shelton_semi_analytic_cdo_saddlepoint<S: Real>(
    spec: &SheltonSaddlepointCdoSpec<S>,
) -> SheltonSaddlepointCdoMetrics<S> {
    let mu = spec.expected_portfolio_loss;
    let sigma = spec.portfolio_loss_volatility;
    let g3 = spec.portfolio_loss_skewness;
    let a = spec.attachment_point;
    let d = spec.detachment_point;
    let t = spec.maturity_years;
    let nan = S::from_f64(f64::NAN);
    let (baseline, slope) = if [mu, sigma, a, d]
        .iter()
        .all(|v| v.all_lanes_finite() && (0.0..=1.0).contains(&v.val()))
        && a.val() <= d.val()
        && sigma.val() <= mu.val().sqrt() * (1. - mu.val()).sqrt()
    {
        moment_layer(mu, sigma, a, d)
    } else {
        (nan, nan)
    };
    let change = if sigma.val() == 0. {
        S::zero()
    } else {
        slope * g3
    };
    let adjusted = baseline + change;
    let loss = if (0.0..=1.0).contains(&adjusted.val()) && adjusted.all_lanes_finite() {
        adjusted
    } else {
        nan
    };
    // Difference the two linear-accrual quotes before rounding to bps.
    let spread = linear_loss_spread(loss, t);
    let surcharge = if t.val() > 0. && t.all_lanes_finite() {
        change * 1e4 / (t * (S::one() - baseline * 0.5) * (S::one() - loss * 0.5))
    } else {
        nan
    };
    SheltonSaddlepointCdoMetrics {
        gaussian_baseline_tranche_loss: baseline,
        saddlepoint_tranche_loss: loss,
        saddlepoint_skew_surcharge_bps: surcharge,
        saddlepoint_tranche_spread_bps: spread,
    }
}

/// ASRF baseline inputs. Tarashev and Zhu (2008), *International Journal
/// of Central Banking* 4(2), study specification and calibration errors
/// in portfolio credit risk. The terminal layer here is a separate scenario.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TarashevZhuCdoMisspecificationSpec<S: Real> {
    pub portfolio_default_probability: S,
    pub equicorrelation_parameter: S,
    pub correlation_heterogeneity_dispersion: S,
    pub systemic_tail_kurtosis_excess: S,
    pub senior_tranche_attachment: S,
}

/// Terminal premiums in basis points of original senior layer face.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TarashevZhuCdoMisspecificationMetrics<S: Real> {
    /// One-time Gaussian reference premium. No horizon or coupon dates are supplied.
    pub gaussian_equicorrelation_spread_bps: S,
    /// NaN when the correlation departure cannot be priced.
    pub correlation_dispersion_bias_bps: S,
    /// NaN when the factor distribution cannot be inferred.
    pub tail_specification_error_bps: S,
    /// Unavailable (NaN) when either adjustment is unidentified.
    pub corrected_senior_tranche_spread_bps: S,
}

/// Gaussian LHP with the historical 60% LGD and detachment at 100%.
/// Protection and a certain premium settle on the same terminal date.
/// Zero departures select this reference. Dispersion and excess kurtosis
/// alone cannot identify a sector loading matrix or a heavy-tailed law.
pub fn evaluate_tarashev_zhu_correlation_misspecification_cdo_tranche<S: Real>(
    spec: &TarashevZhuCdoMisspecificationSpec<S>,
) -> TarashevZhuCdoMisspecificationMetrics<S> {
    let p = spec.portfolio_default_probability;
    let rho = spec.equicorrelation_parameter;
    let a = spec.senior_tranche_attachment;
    let nan = S::from_f64(f64::NAN);
    let premium = if a.val() < 1. {
        crate::lhp_layer::fraction_with_lgd(p, S::from_f64(0.6), rho, a, S::one()).unwrap_or(nan)
            * 1e4
    } else {
        nan
    };
    let adjustment = |x: S| {
        if premium.val().is_finite() && x.val() == 0. && !x.has_nonzero_derivative_lanes() {
            S::zero()
        } else {
            nan
        }
    };
    let dispersion = adjustment(spec.correlation_heterogeneity_dispersion);
    let tail = adjustment(spec.systemic_tail_kurtosis_excess);
    TarashevZhuCdoMisspecificationMetrics {
        gaussian_equicorrelation_spread_bps: premium,
        correlation_dispersion_bias_bps: dispersion,
        tail_specification_error_bps: tail,
        corrected_senior_tranche_spread_bps: if dispersion.val() == 0. && tail.val() == 0. {
            premium
        } else {
            nan
        },
    }
}

/// Input specification for the Gibson (2004) synthetic CDO tranche correlation sensitivity and
/// embedded credit leverage model (`evaluate_gibson_synthetic_cdo_tranche_correlation_leverage`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GibsonSyntheticCdoLeverageSpec<S: Real> {
    /// Portfolio average default probability over horizon in `[0, 1]`.
    pub portfolio_default_probability: S,
    /// Loss given default in `[0, 1]`.
    pub loss_given_default: S,
    /// Pairwise latent asset correlation in `[0, 1]`.
    pub pairwise_asset_correlation: S,
    /// Equity detachment in `(0, 1)`, as a fraction of pool face.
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
    /// Embedded credit leverage multiple of the equity tranche relative to the index pool.
    pub equity_tranche_leverage_multiple: S,
    /// Equity tranche correlation relief (reduction in equity loss per unit correlation increase).
    pub equity_correlation_relief_index: S,
}

/// Large homogeneous pool limit of [Gibson (2004), equations 1–2 and 7](https://www.federalreserve.gov/pubs/feds/2004/200436/200436pap.pdf#page=6).
/// Table 5's expected-loss leverage divides equity loss per tranche face
/// by portfolio loss per pool face. Relief is the reduction in normalized
/// equity loss per unit increase in asset correlation. It is infinite
/// at a singular endpoint. At zero loss the leverage takes its limiting
/// value with correlation held fixed. Invalid inputs return NaNs.
pub fn evaluate_gibson_synthetic_cdo_tranche_correlation_leverage<S: Real>(
    spec: &GibsonSyntheticCdoLeverageSpec<S>,
) -> GibsonSyntheticCdoLeverageMetrics<S> {
    let (p, g, rho, k, d) = (
        spec.portfolio_default_probability,
        spec.loss_given_default,
        spec.pairwise_asset_correlation,
        spec.equity_detachment_point,
        spec.mezzanine_detachment_point,
    );
    if !([p, g, rho, k, d].iter().all(Real::all_lanes_finite)
        && [p, g, rho].iter().all(|v| (0. ..=1.).contains(&v.val()))
        && 0. < k.val()
        && k.val() < d.val()
        && d.val() <= 1.)
    {
        let nan = S::from_f64(f64::NAN);
        return GibsonSyntheticCdoLeverageMetrics {
            equity_tranche_expected_loss: nan,
            mezzanine_tranche_expected_loss: nan,
            equity_tranche_leverage_multiple: nan,
            equity_correlation_relief_index: nan,
        };
    }
    let layer = |a: S, d: S| {
        // At independence the loss is deterministic. Off the strikes
        // a small positive correlation has zero effect to every order.
        let gap = |v: S| g.val().mul_add(p.val(), -v.val());
        let value = |p, g, r| {
            crate::lhp_layer::fraction_with_lgd(p, g, r, a, d)
                .unwrap_or_else(|_| S::from_f64(f64::NAN))
        };
        let endpoint = p.val() == 0. || p.val() == 1.;
        if rho.val() == 1. && !rho.has_nonzero_derivative_lanes() {
            p * value(S::one(), g, S::zero())
        } else if rho.val() == 0. && endpoint {
            value(S::one(), g * p, S::zero())
        } else if rho.val() == 0. && gap(a) != 0. && gap(d) != 0.
            || endpoint && !p.has_nonzero_derivative_lanes()
        {
            value(p, g, S::zero())
        } else {
            value(p, g, rho)
        }
    };
    let equity = layer(S::zero(), k);
    let mezz = layer(k, d);
    let leverage = if k.val() >= g.val() || p.val() == 0. && rho.val() < 1. {
        S::one() / k
    } else if rho.val() == 1. {
        S::one() / g
    } else {
        equity / p / g
    };
    let relief = if k.val() >= g.val() || p.val() == 0. || p.val() == 1. {
        S::zero()
    } else if rho.val() == 1. || rho.val() == 0. && g.val().mul_add(p.val(), -k.val()) == 0. {
        S::from_f64(f64::INFINITY)
    } else if rho.val() == 0. {
        S::zero()
    } else {
        let q = if k.val() < 0.5 * g.val() {
            inv_norm_cdf(k / g)
        } else {
            -inv_norm_cdf((g - k) / g)
        };
        let (s, v) = ((S::one() - rho).sqrt(), rho.sqrt());
        let a = inv_norm_cdf(p);
        let x = if rho.val() < 1e-4 {
            // Use the same unrounded strike gap as the layer's correlation
            // derivative. Anchor the numerator before differentiating 1/√ρ.
            let cut =
                crate::lhp_risk::factor_cut(p.val(), a.val(), g.val(), rho.val(), k.val(), 0.);
            let gap = a - q + q * (rho / (S::one() + s));
            ((gap - gap.val()) - cut * v.val()) / v
        } else {
            (a - s * q) / v
        };
        // Plackett's derivative of the bivariate Gaussian base cap.
        ql_math::norm_pdf(x) * ql_math::normal_inverse_mills_ratio_ad(q) / (s * v * 2.)
    };
    GibsonSyntheticCdoLeverageMetrics {
        equity_tranche_expected_loss: equity,
        mezzanine_tranche_expected_loss: mezz,
        equity_tranche_leverage_multiple: leverage,
        equity_correlation_relief_index: relief,
    }
}
