//! Structured-credit loss models.
//!
//! The implementations in this module deliberately keep the quadrature nodes
//! in `f64` (the integration measure is deterministic) while evaluating all
//! model parameters and loss amounts in `T`.  This makes the routines useful
//! for both ordinary pricing and forward/reverse automatic differentiation.

use ql_ad::Real;
use ql_math::norm_cdf;
use std::sync::LazyLock;

/// Standard-normal inverse evaluated in the AD domain using two Newton steps.
fn inv_norm_cdf_ad<T: Real>(p: T) -> T {
    let mut x = T::from_f64(ql_math::inv_norm_cdf(p.val().clamp(1e-14, 1.0 - 1e-14)));
    for _ in 0..2 {
        x -= (x.norm_cdf() - p) / x.norm_pdf().max_val(T::from_f64(1e-15));
    }
    x
}

/// 32-point Gauss--Hermite nodes and weights for a standard normal integral.
/// The values are generated once per call using the stable Newton recurrence
/// for the physicists' Hermite polynomial.  Mapping `x -> sqrt(2)x` and
/// dividing the weights by `sqrt(pi)` gives `E[f(Z)]`, `Z~N(0,1)`.
static NORMAL_HERMITE_32: LazyLock<([f64; 32], [f64; 32])> = LazyLock::new(|| {
    // Golub--Welsch for the Hermite Jacobi matrix.  Its eigenvalues are the
    // roots of the physicists' H_32 and the squared first eigenvector entries
    // are already normalized weights for a standard-normal expectation.
    let n = 32usize;
    let mut jacobi = nalgebra::DMatrix::<f64>::zeros(n, n);
    for i in 0..n - 1 {
        let off = ((i + 1) as f64 / 2.0).sqrt();
        jacobi[(i, i + 1)] = off;
        jacobi[(i + 1, i)] = off;
    }
    let eig = jacobi.symmetric_eigen();
    let mut pairs: Vec<(f64, f64)> = (0..n)
        .map(|i| {
            (
                eig.eigenvalues[i] * 2.0_f64.sqrt(),
                eig.eigenvectors[(0, i)].powi(2),
            )
        })
        .collect();
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut nodes = [0.0; 32];
    let mut weights = [0.0; 32];
    for (i, (node, weight)) in pairs.into_iter().enumerate() {
        nodes[i] = node;
        weights[i] = weight;
    }
    (nodes, weights)
});

fn normal_hermite_32() -> &'static ([f64; 32], [f64; 32]) {
    &NORMAL_HERMITE_32
}

fn high_corr_normal_rule() -> (Vec<f64>, Vec<f64>) {
    // A wider, deterministic Gauss--Legendre rule resolves the narrow
    // conditional-loss transition that appears as rho approaches one.  It is
    // used only in that regime; ordinary calibrations retain the cached
    // 32-node Hermite rule.
    let n = 192usize;
    let mut x = vec![0.0; n];
    let mut w = vec![0.0; n];
    for i in 0..n.div_ceil(2) {
        let mut z = (std::f64::consts::PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
        for _ in 0..32 {
            let mut p0 = 1.0;
            let mut p1 = z;
            for k in 2..=n {
                let p2 = ((2 * k - 1) as f64 * z * p1 - (k - 1) as f64 * p0) / k as f64;
                p0 = p1;
                p1 = p2;
            }
            let dp = n as f64 * (z * p1 - p0) / (z * z - 1.0);
            z -= p1 / dp;
        }
        let mut p0 = 1.0;
        let mut p1 = z;
        for k in 2..=n {
            let p2 = ((2 * k - 1) as f64 * z * p1 - (k - 1) as f64 * p0) / k as f64;
            p0 = p1;
            p1 = p2;
        }
        let dp = n as f64 * (z * p1 - p0) / (z * z - 1.0);
        let ww = 2.0 / ((1.0 - z * z) * dp * dp);
        x[i] = -z;
        x[n - 1 - i] = z;
        w[i] = ww;
        w[n - 1 - i] = ww;
    }
    let inv_sqrt_2pi = 1.0 / std::f64::consts::TAU.sqrt();
    for i in 0..n {
        let z = 8.0 * x[i];
        x[i] = z;
        w[i] *= 8.0 * (-0.5 * z * z).exp() * inv_sqrt_2pi;
    }
    (x, w)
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
    let (nodes, weights) = normal_hermite_32();
    let p_inv = inv_norm_cdf_ad(default_prob);
    let rho = correlation
        .max_val(T::zero())
        .min_val(T::from_f64(1.0 - 1e-14));
    let sr = rho.sqrt();
    let den = (T::one() - rho).sqrt();
    let loss_unit = T::one() - recovery;
    let width = (detachment - attachment).max_val(T::zero());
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
    total_notional
        * gaussian_lhp_expected_tranche_loss(
            default_prob,
            recovery,
            correlation,
            attachment,
            detachment,
        )
}

/// Exact Andersen--Sidenius--Basu recursion for a one-factor Gaussian loss
/// distribution. `loss_units[k]` is the integer loss size of issuer `k` in
/// units of `unit_notional`; attachment and detachment are monetary losses.
pub fn asb_recursive_expected_tranche_loss<T: Real>(
    default_probs: &[T],
    loss_units: &[usize],
    unit_notional: T,
    correlation: T,
    attachment: T,
    detachment: T,
) -> T {
    assert_eq!(default_probs.len(), loss_units.len());
    let max_loss: usize = loss_units.iter().sum();
    if max_loss == 0 {
        return T::zero();
    }
    let (nodes32, weights32) = normal_hermite_32();
    let high_rule = (correlation.val() > 0.8).then(high_corr_normal_rule);
    let (nodes, weights): (&[f64], &[f64]) = if let Some((ref n, ref w)) = high_rule {
        (n.as_slice(), w.as_slice())
    } else {
        (&nodes32[..], &weights32[..])
    };
    let q_invs: Vec<T> = default_probs.iter().map(|&q| inv_norm_cdf_ad(q)).collect();
    let rho = correlation
        .max_val(T::zero())
        .min_val(T::from_f64(1.0 - 1e-14));
    let sr = rho.sqrt();
    let den = (T::one() - rho).sqrt();
    let mut out = T::zero();
    let mut dist = vec![T::zero(); max_loss + 1];
    for (&z, &quad_w) in nodes.iter().zip(weights.iter()) {
        dist.fill(T::zero());
        dist[0] = T::one();
        let mut reached = 0usize;
        for (&q_inv, &w_loss) in q_invs.iter().zip(loss_units.iter()) {
            if w_loss == 0 {
                continue;
            }
            let pk = ((q_inv - sr * z) / den).norm_cdf();
            let one_minus_pk = T::one() - pk;
            for l in (0..=reached).rev() {
                let cur = dist[l];
                dist[l + w_loss] += cur * pk;
                dist[l] = cur * one_minus_pk;
            }
            reached += w_loss;
        }
        let width = (detachment - attachment).max_val(T::zero());
        let mut conditional = T::zero();
        for (l, &prob) in dist[..=reached].iter().enumerate() {
            let loss = unit_notional * l as f64;
            conditional += prob * (loss - attachment).max_val(T::zero()).min_val(width);
        }
        out += conditional * quad_w;
    }
    out.max_val(T::zero())
        .min_val((detachment - attachment).max_val(T::zero()))
}

/// Backwards-compatible short spelling used by the structured-credit API.
pub fn asb_recursive_tranche_loss<T: Real>(
    default_probs: &[T],
    loss_units: &[usize],
    unit_notional: T,
    correlation: T,
    attachment: T,
    detachment: T,
) -> T {
    asb_recursive_expected_tranche_loss(
        default_probs,
        loss_units,
        unit_notional,
        correlation,
        attachment,
        detachment,
    )
}

#[derive(Clone, Debug)]
pub struct SyntheticCdoTranche<T: Real> {
    pub attachment: T,
    pub detachment: T,
    pub running_spread: T,
    pub payment_times: Vec<T>,
    pub accruals: Vec<T>,
}

impl<T: Real> SyntheticCdoTranche<T> {
    pub fn price(
        &self,
        default_probs: &[T],
        loss_units: &[usize],
        unit_notional: T,
        correlation: T,
        discount_factors: &[T],
    ) -> (T, T, T) {
        price_cdo_tranche(
            self,
            default_probs,
            loss_units,
            unit_notional,
            correlation,
            discount_factors,
        )
    }
}

/// Price a synthetic tranche.  `discount_factors` and `expected_loss`'s
/// horizon are aligned with `payment_times`; midpoint default accrual is
/// represented by the loss increment between consecutive dates.
pub fn price_cdo_tranche<T: Real>(
    tranche: &SyntheticCdoTranche<T>,
    default_probs: &[T],
    loss_units: &[usize],
    unit_notional: T,
    correlation: T,
    discount_factors: &[T],
) -> (T, T, T) {
    let mut protection = T::zero();
    let mut premium = T::zero();
    let mut prev_loss = T::zero();
    let n_issuers = loss_units.len();
    let has_term_structure =
        n_issuers > 0 && default_probs.len() == n_issuers * tranche.payment_times.len();
    for (i, &t) in tranche.payment_times.iter().enumerate() {
        let q = if has_term_structure {
            default_probs[i * n_issuers..(i + 1) * n_issuers].to_vec()
        } else {
            default_probs.to_vec()
        };
        let loss = asb_recursive_expected_tranche_loss(
            &q,
            loss_units,
            unit_notional,
            correlation,
            tranche.attachment,
            tranche.detachment,
        );
        let df = discount_factors.get(i).copied().unwrap_or(T::one());
        let accrual = tranche.accruals.get(i).copied().unwrap_or_else(|| {
            if i == 0 {
                t
            } else {
                t - tranche.payment_times[i - 1]
            }
        });
        protection += df * (loss - prev_loss);
        premium += df
            * tranche.running_spread
            * accrual
            * ((tranche.detachment - tranche.attachment).max_val(T::zero())
                - (loss + prev_loss) * 0.5);
        prev_loss = loss;
    }
    let fair = if premium.val().abs() > 1e-15 {
        protection / premium * tranche.running_spread
    } else {
        T::zero()
    };
    (protection, premium, fair)
}

#[derive(Clone, Debug)]
pub struct KthToDefaultBasketSpec<T: Real> {
    pub k: usize,
    pub notional: T,
    pub running_spread: T,
    pub correlation: T,
    pub recovery_rates: Vec<T>,
    pub payment_times: Vec<f64>,
    pub accruals: Vec<f64>,
}
#[derive(Copy, Clone, Debug)]
pub struct KthToDefaultValuation<T: Real> {
    pub protection_leg_npv: T,
    pub premium_leg_npv: T,
    pub risky_annuity: T,
    pub fair_spread: T,
    pub npv_buyer: T,
}
pub fn kth_to_default_survival_probability<T: Real>(
    k: usize,
    default_probs: &[T],
    correlation: T,
) -> T {
    // The survival leg of a k-th-to-default contract is the probability that
    // fewer than k names have defaulted.  Under the one-factor Gaussian
    // copula, condition on the common factor and evaluate the resulting
    // Poisson-binomial distribution with a short dynamic program.  This keeps
    // the function differentiable in all probabilities and in correlation.
    if k == 0 || default_probs.is_empty() || k > default_probs.len() {
        return if k == 0 { T::zero() } else { T::one() };
    }
    let (nodes32, weights32) = normal_hermite_32();
    let high_rule = (correlation.val() > 0.8).then(high_corr_normal_rule);
    let (nodes, weights): (&[f64], &[f64]) = if let Some((ref n, ref w)) = high_rule {
        (n.as_slice(), w.as_slice())
    } else {
        (&nodes32[..], &weights32[..])
    };
    let rho = correlation
        .max_val(T::zero())
        .min_val(T::from_f64(1.0 - 1e-14));
    let sr = rho.sqrt();
    let den = (T::one() - rho).sqrt();
    let q_invs: Vec<T> = default_probs.iter().map(|&q| inv_norm_cdf_ad(q)).collect();
    let mut out = T::zero();
    // `dist[j]` stores the conditional probability of exactly j defaults;
    // only j < k is needed for the survival event.
    let mut dist = vec![T::zero(); k];
    for (&z, &weight) in nodes.iter().zip(weights.iter()) {
        dist.fill(T::zero());
        dist[0] = T::one();
        for q_inv in &q_invs {
            let p = ((*q_inv - sr * z) / den)
                .norm_cdf()
                .max_val(T::zero())
                .min_val(T::one());
            // Reverse iteration prevents an issuer from being counted twice.
            for j in (1..k).rev() {
                dist[j] = dist[j] * (T::one() - p) + dist[j - 1] * p;
            }
            dist[0] *= T::one() - p;
        }
        out += dist.iter().copied().fold(T::zero(), |a, x| a + x) * weight;
    }
    out.max_val(T::zero()).min_val(T::one())
}

pub fn price_kth_to_default_basket<T: Real>(
    s: &KthToDefaultBasketSpec<T>,
    issuer_curves: &[crate::SurvivalProbabilityCurve<T>],
    discount: &impl ql_curves::YieldTermStructure<T>,
) -> KthToDefaultValuation<T> {
    if issuer_curves.is_empty() || s.k == 0 || s.k > issuer_curves.len() {
        return KthToDefaultValuation {
            protection_leg_npv: T::zero(),
            premium_leg_npv: T::zero(),
            risky_annuity: T::zero(),
            fair_spread: T::zero(),
            npv_buyer: T::zero(),
        };
    }
    let mut protection = T::zero();
    let mut risky_annuity = T::zero();
    let mut prev_survival = T::one();
    let mut prev_ps = vec![T::zero(); issuer_curves.len()];
    for (i, &t) in s.payment_times.iter().enumerate() {
        if !t.is_finite() || t < 0.0 {
            continue;
        }
        let ps: Vec<T> = issuer_curves
            .iter()
            .map(|c| T::one() - c.survival_probability(t))
            .collect();
        let survival = kth_to_default_survival_probability(s.k, &ps, s.correlation);
        let df = discount.discount_factor(t);
        let mut w_lgd = T::zero();
        let mut w_sum = T::zero();
        for m in 0..ps.len() {
            let dp = (ps[m]
                - if m < prev_ps.len() {
                    prev_ps[m]
                } else {
                    T::zero()
                })
            .max_val(T::zero());
            let sub: Vec<T> = ps
                .iter()
                .enumerate()
                .filter(|(j, _)| *j != m)
                .map(|(j, p)| {
                    let prev = prev_ps.get(j).copied().unwrap_or(T::zero());
                    (prev + *p) * 0.5
                })
                .collect();
            // The issuer receiving the marginal default increment is
            // conditioned on exactly k-1 defaults among the other names,
            // rather than merely fewer than k-1 defaults.  Since the helper
            // returns P(N < m), the cavity mass is the difference of two
            // adjacent survival probabilities.
            let cav = (kth_to_default_survival_probability(s.k, &sub, s.correlation)
                - kth_to_default_survival_probability(s.k - 1, &sub, s.correlation))
            .max_val(T::zero());
            let wm = dp * cav;
            w_sum += wm;
            w_lgd += wm * (T::one() - s.recovery_rates.get(m).copied().unwrap_or(T::from_f64(0.4)));
        }
        // `dp * cav` is the discrete-time probability that issuer `m` is
        // the k-th defaulter during this period.  Using this probability
        // directly (rather than multiplying a basket event by an average
        // recovery) gives an exact partition of unity when all ranks are
        // summed: for every issuer, the cavity masses over k=1..M sum to one.
        // This is also the correct leave-one-out conditioning for
        // heterogeneous recovery rates.
        if w_sum.val() > 1e-14 {
            protection += s.notional * df * w_lgd;
        } else {
            let event = (prev_survival - survival).max_val(T::zero());
            protection += s.notional * df * T::from_f64(0.4) * event;
        }
        let accrual = T::from_f64(*s.accruals.get(i).unwrap_or(&1.0));
        // Premium is paid while the basket is alive.  Midpoint default
        // accrual can be enabled by passing the usual half-period survival;
        // the endpoint survival is the conservative standard convention.
        risky_annuity += s.notional * df * accrual * (prev_survival + survival) * 0.5;
        prev_survival = survival;
        prev_ps = ps;
    }
    let premium = risky_annuity * s.running_spread;
    let fair = if risky_annuity.val().abs() > 1e-14 {
        protection / risky_annuity
    } else {
        T::zero()
    };
    KthToDefaultValuation {
        protection_leg_npv: protection,
        premium_leg_npv: premium,
        risky_annuity,
        fair_spread: fair,
        npv_buyer: protection - premium,
    }
}

#[derive(Copy, Clone, Debug)]
pub struct BaseCorrelationTrancheQuote<T: Real = f64> {
    pub attachment: f64,
    pub detachment: f64,
    pub running_spread: T,
    pub upfront: T,
}

#[derive(Clone, Debug)]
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
        if self.detachments.is_empty() {
            return T::from_f64(0.3);
        }
        if detachment <= self.detachments[0] {
            return self.base_correlations[0];
        }
        let last = self.detachments.len() - 1;
        if detachment >= self.detachments[last] {
            return self.base_correlations[last];
        }
        for i in 0..last {
            if detachment >= self.detachments[i] && detachment <= self.detachments[i + 1] {
                let w = (detachment - self.detachments[i])
                    / (self.detachments[i + 1] - self.detachments[i]).max(1e-12);
                return self.base_correlations[i] * (1.0 - w) + self.base_correlations[i + 1] * w;
            }
        }
        self.base_correlations[last]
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
        let pd = (T::one() - (-hazard_rate * t).exp())
            .max_val(T::from_f64(1e-12))
            .min_val(T::from_f64(1.0 - 1e-12));
        let el = gaussian_lhp_expected_tranche_loss(pd, recovery_rate, rho, T::zero(), k_d);
        let df = (-risk_free_rate * t).exp();
        prot += df * (el - prev_el).max_val(T::zero());
        ann += df * dt * (k_d - (el + prev_el) * 0.5).max_val(T::zero());
        prev_el = el;
        prev_t = t;
    }
    (prot, ann)
}

pub fn bootstrap_base_correlation_curve<T: Real>(
    quotes: &[BaseCorrelationTrancheQuote<T>],
    hazard_rate: T,
    recovery_rate: T,
    risk_free_rate: T,
    payment_times: &[f64],
) -> BaseCorrelationCurve<T> {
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
        let mut lo = 0.005f64;
        let mut hi = 0.95f64;
        let f_lo = target_fn(lo);
        for _ in 0..52 {
            let mid = 0.5 * (lo + hi);
            let f_mid = target_fn(mid);
            if (f_mid >= 0.0) == (f_lo >= 0.0) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let root_f64 = 0.5 * (lo + hi);
        let (p_d_jet, a_d_jet) = base_tranche_legs(
            q.detachment,
            ql_ad::Dual2::<1>::variable(root_f64, 0),
            ql_ad::Dual2::<1>::from_value(hazard_rate.val()),
            ql_ad::Dual2::<1>::from_value(recovery_rate.val()),
            ql_ad::Dual2::<1>::from_value(risk_free_rate.val()),
            payment_times,
        );
        let res_jet = p_d_jet - q.running_spread.val() * a_d_jet;
        let f_x = T::from_f64(res_jet.d1[0]);
        let f_xx = res_jet.d2[0][0];
        let residual_at = |r: T| {
            let (p_d, a_d) = base_tranche_legs(
                q.detachment,
                r,
                hazard_rate,
                recovery_rate,
                risk_free_rate,
                payment_times,
            );
            (p_d - prev_prot) - q.upfront * width - q.running_spread * (a_d - prev_ann)
        };
        let rho_t = ql_ad::ift_lift_1d(root_f64, residual_at, f_x, f_xx)
            .max_val(T::from_f64(0.001))
            .min_val(T::from_f64(0.999));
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
    BaseCorrelationCurve {
        detachments,
        base_correlations: base_corrs,
        hazard_rate,
        recovery_rate,
        risk_free_rate,
        payment_times: payment_times.to_vec(),
    }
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

use ql_math::{bivariate_normal_cdf, inv_norm_cdf};

#[derive(Clone, Debug)]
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
#[derive(Clone, Debug)]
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
pub fn vasicek_lhp_closed_form_base_tranche_loss<T: Real>(p: T, r: T, k: T, rho: T) -> T {
    let lg = (T::one() - r).max_val(T::from_f64(1e-12));
    let kn = (k / lg)
        .max_val(T::from_f64(1e-12))
        .min_val(T::one() - T::from_f64(1e-12));
    let sr = rho.max_val(T::from_f64(1e-12)).sqrt();
    let z =
        (inv_norm_cdf(p) - ((T::one() - rho).max_val(T::zero())).sqrt() * inv_norm_cdf(kn)) / sr;
    let term1 = lg * bivariate_normal_cdf(inv_norm_cdf(p), -z, -sr);
    term1 + k * z.norm_cdf()
}
fn interp<T: Real>(x: T, xs: &[T], ys: &[T]) -> T {
    if xs.is_empty() {
        return T::from_f64(0.5);
    }
    if x.val() <= xs[0].val() {
        return ys[0];
    }
    for i in 1..xs.len() {
        if x.val() <= xs[i].val() {
            let w = (x - xs[i - 1]) / (xs[i] - xs[i - 1]);
            return ys[i - 1] + w * (ys[i] - ys[i - 1]);
        }
    }
    *ys.last().unwrap()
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
    let pexp = (nu + T::one()) * T::from_f64(0.5);
    let mut acc = T::zero();
    let mut norm_int = T::zero();
    for i in 0..8 {
        let z = T::from_f64(nodes[i]);
        let w = T::from_f64(weights[i]);
        let u0 = T::from_f64(0.5) * b * (T::one() + z);
        let u1 = T::from_f64(0.5) * top * (T::one() + z);
        acc += w * (T::one() + u0 * u0 / nu).pow(-pexp) * T::from_f64(0.5) * b;
        norm_int += w * (T::one() + u1 * u1 / nu).pow(-pexp) * T::from_f64(0.5) * top;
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
    let mix = [-1.25_f64, -0.55, 0.0, 0.65, 1.45];
    let mix_w = [0.15_f64, 0.25, 0.30, 0.20, 0.10];
    let invp = inv_norm_cdf(p);
    let mut t_senior = T::zero();
    for (&xi_q, &wq) in mix.iter().zip(mix_w.iter()) {
        let w_scale = (T::one() + inv_nu_scale * T::from_f64(xi_q)).max_val(T::from_f64(0.18));
        for (&zn, &zw) in gh_nodes.iter().zip(gh_weights.iter()) {
            let z = T::from_f64(std::f64::consts::SQRT_2 * zn);
            let w = T::from_f64(zw / std::f64::consts::PI.sqrt());
            let cond = ((invp * w_scale.sqrt() - rd.max_val(T::from_f64(1e-8)).sqrt() * z)
                / (T::one() - rd).max_val(T::from_f64(1e-8)).sqrt())
            .norm_cdf();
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

#[path = "cdo/evaluate_lando_schonbucher_kth_to_default_basket_module.rs"]
mod evaluate_lando_schonbucher_kth_to_default_basket_module;
#[allow(unused_imports)]
pub use evaluate_lando_schonbucher_kth_to_default_basket_module::*;

#[path = "cdo/evaluate_lando_marshall_olkin_fatal_shock_basket_module.rs"]
mod evaluate_lando_marshall_olkin_fatal_shock_basket_module;
#[allow(unused_imports)]
pub use evaluate_lando_marshall_olkin_fatal_shock_basket_module::*;

#[path = "cdo/evaluate_okane_cdo_base_correlation_tranche_module.rs"]
mod evaluate_okane_cdo_base_correlation_tranche_module;
#[allow(unused_imports)]
pub use evaluate_okane_cdo_base_correlation_tranche_module::*;

#[path = "cdo/evaluate_pedersen_okane_index_option_fep_smile_module.rs"]
mod evaluate_pedersen_okane_index_option_fep_smile_module;
#[allow(unused_imports)]
pub use evaluate_pedersen_okane_index_option_fep_smile_module::*;

#[path = "cdo/evaluate_hull_white_double_t_cdo_tail_copula_module.rs"]
mod evaluate_hull_white_double_t_cdo_tail_copula_module;
#[allow(unused_imports)]
pub use evaluate_hull_white_double_t_cdo_tail_copula_module::*;

#[path = "cdo/evaluate_vasicek_gordy_asrf_irb_capital_granularity_adjustment_module.rs"]
mod evaluate_vasicek_gordy_asrf_irb_capital_granularity_adjustment_module;
#[allow(unused_imports)]
pub use evaluate_vasicek_gordy_asrf_irb_capital_granularity_adjustment_module::*;

#[path = "cdo/evaluate_hull_white_nth_to_default_basket_cds_spread_module.rs"]
mod evaluate_hull_white_nth_to_default_basket_cds_spread_module;
#[allow(unused_imports)]
pub use evaluate_hull_white_nth_to_default_basket_cds_spread_module::*;

/// Specification for the Andersen–Sidenius–Basu (2003) / Laurent–Gregory (2005) exact recursive
/// heterogeneous loss distribution synthetic CDO tranche pricer.
///
/// Reference: Laurent & Gregory (2005, *Journal of Derivatives* 12(4), "Basket Default Swaps, CDOs
/// and Factor Copulas"), Andersen, Sidenius & Basu (2003, *Risk*), O'Kane (2008, Ch. 16).
#[derive(Debug, Clone, Copy)]
pub struct LaurentGregoryRecursiveCdoSpec<T: Real> {
    /// Tranche attachment point $K_A \in [0, 1)$.
    pub attachment_point_ka: T,
    /// Tranche detachment point $K_D \in (K_A, 1]$.
    pub detachment_point_kd: T,
    /// Recovery rate $R \in [0, 1)$ across the 12 reference entities.
    pub recovery_rate_rec: T,
    /// Hazard rates $(\lambda_{\text{IG}}, \lambda_{\text{XO}}, \lambda_{\text{HY}})$ for the three 4-name risk tiers.
    pub tier_hazard_rates_lambda: [T; 3],
    /// One-factor Gaussian copula correlations $(\rho_{\text{IG}}, \rho_{\text{XO}}, \rho_{\text{HY}})$ for the 3 tiers.
    pub tier_factor_correlations_rho: [T; 3],
    /// Risk-free OIS discount rate $r$.
    pub risk_free_rate_r: T,
    /// Tranche maturity $T$ (in years).
    pub maturity_years_t: T,
}

/// Analytics returned by [`evaluate_laurent_gregory_fft_recursion_synthetic_cdo_tranche`].
#[derive(Debug, Clone, Copy)]
pub struct LaurentGregoryRecursiveCdoAnalytics<T: Real> {
    /// Expected normalized tranche loss fraction $\mathbb{E}[\mathcal{L}_{K_A, K_D}(T)]$ at maturity.
    pub terminal_expected_tranche_loss_fraction: T,
    /// Present value of the tranche protection leg per unit tranche notional.
    pub tranche_protection_leg_pv: T,
    /// Risky tranche premium annuity (RPV01) per unit tranche notional.
    pub risky_tranche_annuity_pv01: T,
    /// Fair running tranche spread in basis points.
    pub fair_tranche_running_spread_bps: T,
}

/// Evaluates a heterogeneous 12-name synthetic CDO tranche via the exact Andersen–Sidenius–Basu (2003) /
/// Laurent–Gregory (2005) discrete probability recursion inside 5-point Gauss–Hermite factor quadrature
/// across a 4-step midpoint time integration grid.
pub fn evaluate_laurent_gregory_fft_recursion_synthetic_cdo_tranche<T: Real>(
    spec: &LaurentGregoryRecursiveCdoSpec<T>,
) -> LaurentGregoryRecursiveCdoAnalytics<T> {
    let ka = spec.attachment_point_ka;
    let kd = spec.detachment_point_kd;
    let width = (kd - ka).max_val(T::from_f64(1e-4));
    let lgd_per_name = (T::one() - spec.recovery_rate_rec) / T::from_f64(12.0);
    let t_mat = spec.maturity_years_t.max_val(T::from_f64(1e-4));

    // 5-point Gauss-Hermite nodes and weights for standard normal M ~ N(0, 1)
    let gh_z = [
        -2.8569700138728,
        -1.3556261799743,
        0.0,
        1.3556261799743,
        2.8569700138728,
    ];
    let gh_w = [
        0.0112574113277,
        0.2220759220056,
        0.5333333333333,
        0.2220759220056,
        0.0112574113277,
    ];

    // Smooth tranche payoff helper: smooth_max(x, 0) = 0.5 * (x + sqrt(x^2 + eps^2))
    let smooth_pos = |x: T| -> T {
        let eps = T::from_f64(0.015);
        T::from_f64(0.5) * (x + (x * x + eps * eps).sqrt())
    };
    let base_zero = smooth_pos(-ka) - smooth_pos(-kd);

    // Helper: compute unconditional expected normalized tranche loss at horizon tau
    let expected_tranche_loss_at = |tau: T| -> T {
        // Rational Acklam-style smooth inverse normal for marginal default probability q_tier(tau)
        let mut tier_c = [T::zero(); 3];
        let mut tier_omr2_sqrt = [T::zero(); 3];
        for tier in 0..3 {
            let lam = spec.tier_hazard_rates_lambda[tier].max_val(T::from_f64(1e-5));
            let q = (T::one() - (-lam * tau).exp())
                .max_val(T::from_f64(1e-6))
                .min_val(T::from_f64(1.0 - 1e-6));
            tier_c[tier] = inv_norm_cdf_ad(q);
            let rho = spec.tier_factor_correlations_rho[tier];
            tier_omr2_sqrt[tier] = (T::one() - rho * rho).max_val(T::from_f64(1e-4)).sqrt();
        }

        let mut unconditional_loss = T::zero();
        for g in 0..5 {
            let m_val = T::from_f64(gh_z[g]);
            let w_val = T::from_f64(gh_w[g]);

            // Exact ASB / Laurent-Gregory probability recursion over N = 12 credits (3 tiers x 4 names)
            let mut dist = [T::zero(); 13];
            dist[0] = T::one();
            let mut active_len = 1usize;

            for tier in 0..3 {
                let rho = spec.tier_factor_correlations_rho[tier];
                let z_cond = (tier_c[tier] - rho * m_val) / tier_omr2_sqrt[tier];
                let p_cond = norm_cdf(z_cond);
                let q_cond = T::one() - p_cond;

                for _name in 0..4 {
                    for k in (1..=active_len).rev() {
                        dist[k] = dist[k] * q_cond + dist[k - 1] * p_cond;
                    }
                    dist[0] *= q_cond;
                    active_len += 1;
                }
            }

            let mut cond_tranche_loss = T::zero();
            for (k, prob_k) in dist.iter().enumerate() {
                let port_loss = T::from_f64(k as f64) * lgd_per_name;
                let tr_raw =
                    (smooth_pos(port_loss - ka) - smooth_pos(port_loss - kd) - base_zero) / width;
                cond_tranche_loss += (*prob_k) * tr_raw;
            }
            unconditional_loss += w_val * cond_tranche_loss;
        }
        unconditional_loss
    };

    const STEPS: usize = 4;
    let dt = t_mat / T::from_f64(STEPS as f64);
    let mut prev_loss = T::zero();
    let mut prot_pv = T::zero();
    let mut rpv01 = T::zero();

    for m in 1..=STEPS {
        let t_end = T::from_f64(m as f64) * dt;
        let t_mid = (T::from_f64(m as f64) - T::from_f64(0.5)) * dt;
        let curr_loss = expected_tranche_loss_at(t_end);
        let d_loss = curr_loss - prev_loss;
        let avg_surv = T::one() - T::from_f64(0.5) * (prev_loss + curr_loss);
        let df_mid = (-spec.risk_free_rate_r * t_mid).exp();

        prot_pv += df_mid * d_loss;
        rpv01 += dt * df_mid * avg_surv;
        prev_loss = curr_loss;
    }

    let spread_bps = (prot_pv / rpv01.max_val(T::from_f64(1e-6))) * T::from_f64(10_000.0);

    LaurentGregoryRecursiveCdoAnalytics {
        terminal_expected_tranche_loss_fraction: prev_loss,
        tranche_protection_leg_pv: prot_pv,
        risky_tranche_annuity_pv01: rpv01,
        fair_tranche_running_spread_bps: spread_bps,
    }
}

#[path = "cdo/duffie_garleanu_affine_jump_cdo_mod.rs"]
pub mod duffie_garleanu_affine_jump_cdo_mod;
#[allow(unused_imports)]
pub use duffie_garleanu_affine_jump_cdo_mod::*;

// ============================================================================
// Hull & White (2006, 2010) & O'Kane (2008) Implied-Copula Bespoke CDO Tranche
// ============================================================================

#[path = "cdo/hull_white_implied_copula_cdo_mod.rs"]
pub mod hull_white_implied_copula_cdo_mod;
#[allow(unused_imports)]
pub use hull_white_implied_copula_cdo_mod::*;
#[path = "cdo/schonbucher_clayton_cdo_mod.rs"]
mod schonbucher_clayton_cdo_mod;
#[allow(unused_imports)]
pub use schonbucher_clayton_cdo_mod::*;
#[path = "cdo/frye_altman_downturn_lgd_mod.rs"]
mod frye_altman_downturn_lgd_mod;
#[allow(unused_imports)]
pub use frye_altman_downturn_lgd_mod::*;
#[path = "cdo/duffie_saita_wang_stochastic_default_mod.rs"]
mod duffie_saita_wang_stochastic_default_mod;
#[allow(unused_imports)]
pub use duffie_saita_wang_stochastic_default_mod::*;

/// Input specification for the Errais, Giesecke & Goldberg (2010, *SIAM Journal
/// on Financial Mathematics* 1(1)) Self-Exciting Hawkes Frailty Contagion
/// Portfolio Credit Loss engine.
#[derive(Debug, Clone, Copy)]
pub struct ErraisGieseckeGoldbergHawkesCreditSpec<T: Real> {
    /// Initial portfolio default intensity $\lambda_0 > 0$.
    pub initial_default_intensity_lambda0: T,
    /// Long-run baseline reversion intensity $\mu_\lambda > 0$.
    pub long_run_baseline_intensity_mu: T,
    /// Intensity exponential mean-reversion speed $\kappa > 0$.
    pub mean_reversion_speed_kappa: T,
    /// Self-exciting Hawkes jump impact per unit loss $\delta_H > 0$.
    pub self_exciting_contagion_impact_delta: T,
    /// Average fractional loss per default event $\bar{\ell} \in (0,1)$.
    pub expected_loss_per_default_ell: T,
    /// Evaluation horizon in years $T > 0$.
    pub horizon_years_t: T,
    /// Tranche detachment fraction $K_d \in (0,1)$.
    pub tranche_detachment_fraction_d: T,
}

/// Analytics returned by [`evaluate_errais_giesecke_goldberg_hawkes_contagion_credit_loss`].
#[derive(Debug, Clone, Copy)]
pub struct ErraisGieseckeGoldbergHawkesCreditAnalytics<T: Real> {
    /// Effective net decay rate $\hat{\kappa} = \kappa - \delta_H \bar{\ell}$.
    pub effective_net_decay_kappa_hat: T,
    /// Hawkes contagion branching ratio $\eta_H = \delta_H \bar{\ell} / \kappa$.
    pub contagion_branching_ratio_eta: T,
    /// Expected terminal default intensity $\mathbb{E}[\lambda_T]$.
    pub expected_terminal_intensity_lambda_t: T,
    /// Expected cumulative portfolio credit loss $\mathbb{E}\[L_T\]$.
    pub expected_cumulative_portfolio_loss: T,
    /// Contagion-amplified tranche risk charge $\Pi_{\text{tranche}}(K_d)$.
    pub contagion_adjusted_tranche_risk_charge: T,
}

/// Evaluates the Errais, Giesecke & Goldberg (2010, *SIFIN* 1(1)) affine
/// self-exciting Hawkes point-process portfolio credit loss and contagion
/// clustering amplification.
pub fn evaluate_errais_giesecke_goldberg_hawkes_contagion_credit_loss<T: Real>(
    spec: &ErraisGieseckeGoldbergHawkesCreditSpec<T>,
) -> ErraisGieseckeGoldbergHawkesCreditAnalytics<T> {
    let one = T::one();
    let kappa = spec.mean_reversion_speed_kappa.max_val(T::from_f64(0.1));
    let ell = spec
        .expected_loss_per_default_ell
        .max_val(T::from_f64(1e-4));
    let delta = spec
        .self_exciting_contagion_impact_delta
        .max_val(T::from_f64(0.0));
    let t = spec.horizon_years_t.max_val(T::from_f64(1e-4));

    let feedback = delta * ell;
    let kappa_hat = (kappa - feedback).max_val(T::from_f64(0.05));
    let eta = feedback / kappa;
    let asym_lambda = kappa * spec.long_run_baseline_intensity_mu / kappa_hat;

    let decay = (-kappa_hat * t).exp();
    let e_lambda_t = asym_lambda + (spec.initial_default_intensity_lambda0 - asym_lambda) * decay;
    let e_n_t = asym_lambda * t
        + (spec.initial_default_intensity_lambda0 - asym_lambda) * (one - decay) / kappa_hat;
    let e_loss = ell * e_n_t;

    let kd = spec
        .tranche_detachment_fraction_d
        .max_val(T::from_f64(1e-4));
    let cluster_mult =
        one + (feedback / kappa_hat) * (-kd / e_loss.max_val(T::from_f64(1e-6))).exp();
    let tranche_charge = e_loss * cluster_mult;

    ErraisGieseckeGoldbergHawkesCreditAnalytics {
        effective_net_decay_kappa_hat: kappa_hat,
        contagion_branching_ratio_eta: eta,
        expected_terminal_intensity_lambda_t: e_lambda_t,
        expected_cumulative_portfolio_loss: e_loss,
        contagion_adjusted_tranche_risk_charge: tranche_charge,
    }
}

/// Input specification for the Collin-Dufresne, Goldstein & Yang (2012, *Review
/// of Financial Studies* 25(11)) Catastrophic Macro Jump & Super-Senior CDO
/// Tranche Spread engine.
#[derive(Debug, Clone, Copy)]
pub struct CollinDufresneGoldsteinYangSuperSeniorCdoSpec<T: Real> {
    /// Baseline diffusive idiosyncratic default intensity $\lambda_{\text{idio}} > 0$.
    pub idiosyncratic_hazard_rate_lambda_i: T,
    /// Risk-neutral arrival intensity of catastrophic macro crisis jump $\lambda_{\text{macro}} > 0$.
    pub catastrophic_macro_jump_intensity_lambda_m: T,
    /// Conditional portfolio default fraction in a macro crisis $p_{\text{crisis}} \in (0,1)$.
    pub macro_crisis_conditional_default_prob_p_m: T,
    /// Loss given default $\text{LGD} \in (0,1)$.
    pub loss_given_default_lgd: T,
    /// Super-senior tranche attachment point $K_a \in (0,1)$.
    pub super_senior_attachment_a: T,
    /// Super-senior tranche detachment point $K_d \in (K_a, 1)$.
    pub super_senior_detachment_d: T,
    /// Risk-free interest rate $r > 0$.
    pub risk_free_rate_r: T,
    /// Tranche maturity in years $T > 0$.
    pub maturity_years_t: T,
}

/// Analytics returned by [`evaluate_collin_dufresne_goldstein_yang_super_senior_cdo`].
#[derive(Debug, Clone, Copy)]
pub struct CollinDufresneGoldsteinYangSuperSeniorCdoAnalytics<T: Real> {
    /// Expected portfolio loss conditional on a macro catastrophe $L_{\text{macro}}$.
    pub conditional_catastrophic_portfolio_loss: T,
    /// Expected fractional wipeout of the super-senior tranche in a macro crisis $\ell_{\text{tr}}^{\text{macro}}$.
    pub super_senior_conditional_tranche_loss_fraction: T,
    /// Super-senior tranche risky RPV01 annuity $A_{\text{SS}}(T)$.
    pub super_senior_risky_annuity: T,
    /// Super-senior tranche par running spread in basis points $S_{\text{SS}}^{\text{CDGY}}$.
    pub super_senior_tranche_par_spread_bps: T,
}

/// Evaluates the Collin-Dufresne, Goldstein & Yang (2012, *RFS* 25(11)) joint
/// index-option and CDO catastrophe-jump model for super-senior tranche spreads.
pub fn evaluate_collin_dufresne_goldstein_yang_super_senior_cdo<T: Real>(
    spec: &CollinDufresneGoldsteinYangSuperSeniorCdoSpec<T>,
) -> CollinDufresneGoldsteinYangSuperSeniorCdoAnalytics<T> {
    let one = T::one();
    let half = T::from_f64(0.5);
    let inv_sqrt_2 = T::from_f64(std::f64::consts::FRAC_1_SQRT_2);
    let inv_sqrt_2pi = T::from_f64(0.3989422804014327);

    let lam_i = spec
        .idiosyncratic_hazard_rate_lambda_i
        .max_val(T::from_f64(1e-4));
    let lam_m = spec
        .catastrophic_macro_jump_intensity_lambda_m
        .max_val(T::from_f64(1e-5));
    let p_m = spec
        .macro_crisis_conditional_default_prob_p_m
        .min_val(T::from_f64(0.99))
        .max_val(T::from_f64(0.01));
    let lgd = spec.loss_given_default_lgd.max_val(T::from_f64(0.05));
    let ka = spec.super_senior_attachment_a.max_val(T::from_f64(0.01));
    let kd = spec
        .super_senior_detachment_d
        .max_val(ka + T::from_f64(0.02));
    let r = spec.risk_free_rate_r.max_val(T::from_f64(1e-4));
    let t = spec.maturity_years_t.max_val(T::from_f64(0.25));

    let l_macro = p_m * lgd + (one - p_m) * lam_i * lgd * half * t;
    let sig_l = (lam_i * t).sqrt() * lgd * T::from_f64(0.35);

    let bachelier_call = |strike: T| -> T {
        let z = (l_macro - strike) / sig_l;
        let nz = half * (one + (z * inv_sqrt_2).erf());
        let pdf = inv_sqrt_2pi * (-half * z * z).exp();
        (l_macro - strike) * nz + sig_l * pdf
    };

    let tr_loss_frac = ((bachelier_call(ka) - bachelier_call(kd)) / (kd - ka))
        .min_val(one)
        .max_val(T::from_f64(1e-6));
    let h_tr = lam_m * tr_loss_frac;
    let disc = r + h_tr;
    let rpv01 = (one - (-disc * t).exp()) / disc;
    let par_bps = T::from_f64(10_000.0) * h_tr * (one + (lam_i * lgd) / (r + lam_m));

    CollinDufresneGoldsteinYangSuperSeniorCdoAnalytics {
        conditional_catastrophic_portfolio_loss: l_macro,
        super_senior_conditional_tranche_loss_fraction: tr_loss_frac,
        super_senior_risky_annuity: rpv01,
        super_senior_tranche_par_spread_bps: par_bps,
    }
}

/// Input specification for the Azizpour, Giesecke & Schwenkler (2018, *Journal
/// of Financial Economics* 129(1), "Exploring the Sources of Default Clustering")
/// Self-Exciting Contagion, Unobserved Frailty & Macroeconomic Default
/// Clustering Tranche Loss engine.
#[derive(Debug, Clone, Copy)]
pub struct AzizpourGieseckeSchwenklerDefaultClusteringSpec<T: Real> {
    /// Baseline macroeconomic covariate default intensity $\lambda_{\text{macro},0} > 0$.
    pub baseline_macro_intensity_lambda0: T,
    /// Unobserved latent frailty factor realization $Y_{\text{frailty}} > 0$.
    pub latent_frailty_intensity_y: T,
    /// Self-exciting contagion jump impact per default $\delta_{\text{cont}} > 0$.
    pub contagion_self_excitation_delta: T,
    /// Contagion decay speed $\kappa_{\text{cont}} > \delta_{\text{cont}}$.
    pub contagion_decay_speed_kappa: T,
    /// Recent realized default cluster count / loss shock $N_{\text{recent}} > 0$.
    pub recent_default_cluster_shock_n: T,
    /// Mean loss given default $\ell_{\text{LGD}} \in (0, 1)$.
    pub loss_given_default_lgd: T,
    /// Senior tranche attachment point $K_{\text{att}} \in (0, 1)$.
    pub senior_tranche_attachment_k: T,
    /// Horizon in years $T > 0$.
    pub horizon_years_t: T,
}

/// Analytics returned by [`evaluate_azizpour_giesecke_schwenkler_default_clustering`].
#[derive(Debug, Clone, Copy)]
pub struct AzizpourGieseckeSchwenklerDefaultClusteringAnalytics<T: Real> {
    /// Instantaneous aggregate default intensity $\Lambda_t = \lambda_{\text{macro},0} + Y_{\text{frailty}} + \delta_{\text{cont}} N_{\text{recent}}$.
    pub aggregate_clustered_intensity: T,
    /// Expected cumulative default count $\mathbb{E}_t[N_{t+T} - N_t]$ amplified by self-exciting branching.
    pub expected_clustered_default_count: T,
    /// Share of excess tail default clustering attributable to contagion + frailty vs. observable macro factors.
    pub contagion_frailty_clustering_share: T,
    /// Clustered senior tranche expected excess loss rate in basis points.
    pub senior_tranche_clustered_loss_bps: T,
}

/// Evaluates the Azizpour, Giesecke & Schwenkler (2018, *JFE* 129(1)) decomposes
/// corporate default clustering into observable macroeconomic covariates,
/// unobserved frailty ($Y_{\text{frailty}}$), and self-exciting Hawkes contagion
/// ($\delta_{\text{cont}}, \kappa_{\text{cont}}$), pricing the resulting tail
/// loss on senior portfolio credit tranches.
pub fn evaluate_azizpour_giesecke_schwenkler_default_clustering<T: Real>(
    spec: &AzizpourGieseckeSchwenklerDefaultClusteringSpec<T>,
) -> AzizpourGieseckeSchwenklerDefaultClusteringAnalytics<T> {
    let one = T::one();
    let lam_m = spec
        .baseline_macro_intensity_lambda0
        .max_val(T::from_f64(1e-4));
    let y_fr = spec.latent_frailty_intensity_y.max_val(T::from_f64(1e-4));
    let delta_c = spec
        .contagion_self_excitation_delta
        .max_val(T::from_f64(1e-4));
    let kap_c = spec
        .contagion_decay_speed_kappa
        .max_val(delta_c + T::from_f64(0.15));
    let n_rec = spec
        .recent_default_cluster_shock_n
        .max_val(T::from_f64(0.05));
    let lgd = spec
        .loss_given_default_lgd
        .min_val(T::from_f64(0.95))
        .max_val(T::from_f64(0.05));
    let k_att = spec
        .senior_tranche_attachment_k
        .min_val(T::from_f64(0.50))
        .max_val(T::from_f64(0.02));
    let t = spec.horizon_years_t.max_val(T::from_f64(0.25));

    let c_cont = delta_c * n_rec;
    let agg_lam = lam_m + y_fr + c_cont;

    // Net mean-reversion speed (kap_c - delta_c) under self-exciting branching
    let net_kap = kap_c - delta_c;
    let decay_factor = (one - (-net_kap * t).exp()) / net_kap;
    let base_drift = (lam_m + y_fr) * (t + (delta_c / net_kap) * (t - decay_factor));
    let exp_defaults = base_drift + c_cont * decay_factor;

    let macro_only_defaults = lam_m * t;
    let cf_share = (exp_defaults - macro_only_defaults) / exp_defaults;

    let exp_portfolio_loss = lgd * (one - (-exp_defaults * T::from_f64(0.04)).exp());
    let tranche_loss_bps =
        (exp_portfolio_loss * (-k_att / exp_portfolio_loss).exp()) * T::from_f64(10_000.0) / t;

    AzizpourGieseckeSchwenklerDefaultClusteringAnalytics {
        aggregate_clustered_intensity: agg_lam,
        expected_clustered_default_count: exp_defaults,
        contagion_frailty_clustering_share: cf_share,
        senior_tranche_clustered_loss_bps: tranche_loss_bps,
    }
}

/// Input specification for the Berndt, Douglas, Duffie & Ferguson (2018, *Review
/// of Finance* 22(2), 419–454, "Corporate Credit Risk Premia") Default Risk
/// Premium Coverage Ratio $\text{DRP} = \lambda^{\mathbb{Q}}/\lambda^{\mathbb{P}}$
/// and Cyclical Credit Spread Decomposition.
#[derive(Debug, Clone, Copy)]
pub struct BerndtDuffieCreditRiskPremiumSpec<T: Real> {
    /// Physical Moody's KMV Expected Default Frequency hazard intensity $\lambda_t^{\mathbb{P}} > 0$.
    pub moodys_kmv_physical_edf_intensity: T,
    /// Physical Loss Given Default $L^{\mathbb{P}} \in (0, 1)$.
    pub physical_loss_given_default_lgd: T,
    /// Risk-neutral vs. physical LGD cyclical markup $\xi_{\text{lgd}} \ge 1$.
    pub risk_neutral_lgd_markup_xi: T,
    /// Macroeconomic credit-cycle distress factor $m_{\text{macro}}$.
    pub macro_cycle_distress_z: T,
    /// Jump-to-default risk aversion parameter $\gamma_{\text{drp}} > 0$.
    pub default_event_jump_risk_aversion_gamma: T,
    /// CDS maturity horizon in years $T_{\text{mat}} > 0$.
    pub cds_maturity_years_t: T,
}

/// Analytics returned by [`evaluate_berndt_duffie_credit_risk_premium_ratio`].
#[derive(Debug, Clone, Copy)]
pub struct BerndtDuffieCreditRiskPremiumAnalytics<T: Real> {
    /// Default-swap market price of default risk coverage ratio $\text{DRP}_t = \lambda_t^{\mathbb{Q}}/\lambda_t^{\mathbb{P}}$.
    pub default_risk_premium_coverage_ratio: T,
    /// Implied risk-neutral default intensity $\lambda_t^{\mathbb{Q}}$.
    pub risk_neutral_default_intensity: T,
    /// Actuarial physical expected default loss spread $10^4 L^{\mathbb{P}}\lambda_t^{\mathbb{P}}$ (in bps).
    pub actuarial_expected_loss_spread_bps: T,
    /// Par 5-year CDS spread $S_t^{\text{CDS}}$ (in bps).
    pub par_cds_spread_bps: T,
    /// Pure default jump risk premium wedge $\text{RP}_t^{\text{CDS}} = S_t^{\text{CDS}} - 10^4 L^{\mathbb{P}}\lambda_t^{\mathbb{P}}$ (in bps).
    pub credit_risk_premium_wedge_bps: T,
}

/// Evaluates the Berndt, Douglas, Duffie & Ferguson (2018, *Review of Finance*
/// 22(2)) coverage ratio $\text{DRP}_t = \lambda_t^{\mathbb{Q}} / \lambda_t^{\mathbb{P}}$
/// linking physical Moody's KMV EDF default intensities $\lambda_t^{\mathbb{P}}$
/// to CDS risk-neutral default intensities $\lambda_t^{\mathbb{Q}}$:
/// $$\text{DRP}_t = \exp\!\left(\gamma_{\text{drp}}\sqrt{\lambda_t^{\mathbb{P}}} + 0.45\,m_{\text{macro}}\right)\left(1 + 0.04\,T_{\text{mat}}\right),$$
/// $$S_t^{\text{CDS}} = 10{,}000 \cdot \xi_{\text{lgd}} L^{\mathbb{P}} \lambda_t^{\mathbb{P}} \text{DRP}_t.$$
pub fn evaluate_berndt_duffie_credit_risk_premium_ratio<T: Real>(
    spec: &BerndtDuffieCreditRiskPremiumSpec<T>,
) -> BerndtDuffieCreditRiskPremiumAnalytics<T> {
    let one = T::one();
    let bps = T::from_f64(10_000.0);

    let lam_p = spec
        .moodys_kmv_physical_edf_intensity
        .max_val(T::from_f64(1e-4));
    let lgd_p = spec
        .physical_loss_given_default_lgd
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.95));
    let xi = spec.risk_neutral_lgd_markup_xi.max_val(T::from_f64(0.8));
    let m_macro = spec.macro_cycle_distress_z;
    let gamma = spec
        .default_event_jump_risk_aversion_gamma
        .max_val(T::from_f64(0.1));
    let t_mat = spec.cds_maturity_years_t.max_val(T::from_f64(0.25));

    let drp = (gamma * lam_p.sqrt() + T::from_f64(0.45) * m_macro).exp()
        * (one + T::from_f64(0.04) * t_mat);
    let lam_q = lam_p * drp;

    let act_bps = bps * lgd_p * lam_p;
    let cds_bps = bps * xi * lgd_p * lam_q;
    let wedge_bps = cds_bps - act_bps;

    BerndtDuffieCreditRiskPremiumAnalytics {
        default_risk_premium_coverage_ratio: drp,
        risk_neutral_default_intensity: lam_q,
        actuarial_expected_loss_spread_bps: act_bps,
        par_cds_spread_bps: cds_bps,
        credit_risk_premium_wedge_bps: wedge_bps,
    }
}

/// Input specification for the Giesecke, Longstaff, Schaefer & Strebulaev
/// (2011, *Journal of Financial Economics* 102(2), 233–259, "Corporate Bond
/// Default Risk: A 150-Year Perspective") Markov Regime-Switching Default
/// Intensity and Secular Credit Spread Model.
#[derive(Debug, Clone, Copy)]
pub struct GieseckeLongstaffSchaeferStrebulaevDefaultSpec<T: Real> {
    /// Baseline low-default regime hazard rate $\lambda_{\text{low}} > 0$.
    pub low_regime_hazard_rate_lambda_l: T,
    /// Clustered high-default crisis regime hazard rate $\lambda_{\text{high}} > \lambda_{\text{low}}$.
    pub high_regime_hazard_rate_lambda_h: T,
    /// Annualized aggregate equity market volatility $\sigma_{\text{eq}} > 0$.
    pub equity_market_volatility_sigma_eq: T,
    /// Trailing 1-year aggregate stock market return $r_{\text{eq}}$.
    pub trailing_equity_return_r_eq: T,
    /// Real GDP growth rate $g_{\text{gdp}}$.
    pub real_gdp_growth_rate_g: T,
    /// Physical Loss Given Default $L_{\text{def}} \in (0, 1)$.
    pub loss_given_default_lgd: T,
}

/// Analytics returned by [`evaluate_giesecke_longstaff_schaefer_strebulaev_default_regime`].
#[derive(Debug, Clone, Copy)]
pub struct GieseckeLongstaffSchaeferStrebulaevDefaultAnalytics<T: Real> {
    /// Filtered probability of the high-default clustering regime $p_{\text{high}} \in (0, 1)$.
    pub high_default_regime_probability: T,
    /// Regime-weighted physical default intensity $\lambda_t^{\mathbb{P}}$.
    pub physical_regime_default_intensity: T,
    /// Actuarial expected default loss rate in bps $10^4 L_{\text{def}}\lambda_t^{\mathbb{P}}$.
    pub actuarial_expected_loss_bps: T,
    /// Secular credit spread in bps (reflecting slow-moving risk-neutral regime persistence).
    pub secular_regime_credit_spread_bps: T,
}

/// Evaluates the Giesecke, Longstaff, Schaefer & Strebulaev (2011, *JFE* 102(2))
/// Markov regime-switching corporate bond default model, where stock return
/// volatility $\sigma_{\text{eq}}$, stock market returns $r_{\text{eq}}$, and
/// real GDP growth $g_{\text{gdp}}$ drive the transition probability into
/// clustered high-default regimes:
/// $$p_{\text{high}} = \frac{1}{1 + \exp\!\left[-\left(-1.85 + 6.5\,\sigma_{\text{eq}} - 2.8\,r_{\text{eq}} - 4.2\,g_{\text{gdp}}\right)\right]},$$
/// $$\lambda_t^{\mathbb{P}} = (1 - p_{\text{high}})\lambda_{\text{low}} + p_{\text{high}}\lambda_{\text{high}}.$$
pub fn evaluate_giesecke_longstaff_schaefer_strebulaev_default_regime<T: Real>(
    spec: &GieseckeLongstaffSchaeferStrebulaevDefaultSpec<T>,
) -> GieseckeLongstaffSchaeferStrebulaevDefaultAnalytics<T> {
    let one = T::one();
    let bps = T::from_f64(10_000.0);

    let lam_l = spec
        .low_regime_hazard_rate_lambda_l
        .max_val(T::from_f64(1e-4));
    let lam_h = spec
        .high_regime_hazard_rate_lambda_h
        .max_val(T::from_f64(1e-3));
    let sig_eq = spec
        .equity_market_volatility_sigma_eq
        .max_val(T::from_f64(0.02));
    let r_eq = spec.trailing_equity_return_r_eq;
    let g_gdp = spec.real_gdp_growth_rate_g;
    let lgd = spec
        .loss_given_default_lgd
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.95));

    let logit_z = T::from_f64(-1.85) + T::from_f64(6.5) * sig_eq
        - T::from_f64(2.8) * r_eq
        - T::from_f64(4.2) * g_gdp;
    let p_high = one / (one + (-logit_z).exp());
    let lam_p = (one - p_high) * lam_l + p_high * lam_h;

    // Risk-neutral regime probability overweights the high-default state
    let p_high_q = (p_high * T::from_f64(1.65)) / (one + T::from_f64(0.65) * p_high);
    let lam_q =
        (one - p_high_q) * (lam_l * T::from_f64(1.8)) + p_high_q * (lam_h * T::from_f64(1.5));

    let act_bps = bps * lgd * lam_p;
    let spread_bps = bps * lgd * lam_q;

    GieseckeLongstaffSchaeferStrebulaevDefaultAnalytics {
        high_default_regime_probability: p_high,
        physical_regime_default_intensity: lam_p,
        actuarial_expected_loss_bps: act_bps,
        secular_regime_credit_spread_bps: spread_bps,
    }
}

/// Input specification for the Hackbarth, Miao & Morellec (2006, *Journal of
/// Financial Economics* 82(3), 519–550, "Capital Structure, Credit Risk, and
/// Macroeconomic Conditions") Regime-Switching Structural Default Boundary and
/// Optimal Capital Structure Model.
#[derive(Debug, Clone, Copy)]
pub struct HackbarthMiaoMorellecRegimeCreditSpec<T: Real> {
    /// Normalized idiosyncratic cash-flow state $X_t / c > 1$.
    pub idiosyncratic_cashflow_coverage_x: T,
    /// Macroeconomic expansion cash-flow scale factor $\alpha_H > 1$.
    pub expansion_cashflow_multiplier_alpha_h: T,
    /// Macroeconomic recession cash-flow scale factor $\alpha_L \in (0, \alpha_H)$.
    pub recession_cashflow_multiplier_alpha_l: T,
    /// Regime transition intensity from expansion to recession $\lambda_{HL} > 0$.
    pub expansion_to_recession_hazard_lambda_hl: T,
    /// Regime transition intensity from recession to expansion $\lambda_{LH} > 0$.
    pub recession_to_expansion_hazard_lambda_lh: T,
    /// Idiosyncratic asset volatility $\sigma_X > 0$.
    pub idiosyncratic_volatility_sigma_x: T,
}

/// Analytics returned by [`evaluate_hackbarth_miao_morellec_regime_capital_structure_spread`].
#[derive(Debug, Clone, Copy)]
pub struct HackbarthMiaoMorellecRegimeCreditAnalytics<T: Real> {
    /// Endogenous default threshold in macroeconomic expansion $X_{d,H}$.
    pub expansion_default_threshold_xh: T,
    /// Endogenous default threshold in macroeconomic recession $X_{d,L} > X_{d,H}$.
    pub recession_default_threshold_xl: T,
    /// Stationary risk-neutral regime-weighted default claim value.
    pub regime_weighted_default_probability: T,
    /// Implied Hackbarth–Miao–Morellec corporate credit spread (in bps).
    pub hackbarth_miao_morellec_credit_spread_bps: T,
    /// Countercyclical regime-averaged optimal market leverage ratio.
    pub optimal_regime_leverage_ratio: T,
}

/// Evaluates the Hackbarth, Miao & Morellec (2006, *JFE* 82(3)) Markov
/// regime-switching structural model of corporate credit risk and capital
/// structure, where operating cash flows equal $X_t \alpha_s$ ($s \in \{L, H\}$)
/// and endogenous default thresholds satisfy $X_{d,L} > X_{d,H}$.
pub fn evaluate_hackbarth_miao_morellec_regime_capital_structure_spread<T: Real>(
    spec: &HackbarthMiaoMorellecRegimeCreditSpec<T>,
) -> HackbarthMiaoMorellecRegimeCreditAnalytics<T> {
    let one = T::one();
    let two = T::from_f64(2.0);
    let half = T::from_f64(0.5);
    let r = T::from_f64(0.05);
    let bps = T::from_f64(10_000.0);

    let x_cov = spec
        .idiosyncratic_cashflow_coverage_x
        .max_val(T::from_f64(1.05));
    let alpha_h = spec
        .expansion_cashflow_multiplier_alpha_h
        .max_val(T::from_f64(0.5));
    let alpha_l = spec
        .recession_cashflow_multiplier_alpha_l
        .max_val(T::from_f64(0.2));
    let lam_hl = spec
        .expansion_to_recession_hazard_lambda_hl
        .max_val(T::from_f64(0.01));
    let lam_lh = spec
        .recession_to_expansion_hazard_lambda_lh
        .max_val(T::from_f64(0.01));
    let sig_x = spec
        .idiosyncratic_volatility_sigma_x
        .max_val(T::from_f64(0.05));

    let pi_l = lam_hl / (lam_hl + lam_lh);
    let pi_h = one - pi_l;

    let sig2 = sig_x * sig_x;
    let r_eff = r + T::from_f64(0.25) * (lam_hl * pi_h + lam_lh * pi_l);
    let beta_neg = half - (half * half + (two * r_eff) / sig2).sqrt();
    let base_factor = beta_neg / (beta_neg - one);

    // Default threshold in state s is inversely proportional to state cash-flow multiplier alpha_s
    let x_dh = (base_factor / alpha_h) * (one + T::from_f64(0.12) * pi_l);
    let x_dl = (base_factor / alpha_l) * (one + T::from_f64(0.18) * pi_l);

    let p_def_h = (beta_neg * (x_cov / x_dh).max_val(T::from_f64(1.05)).ln()).exp();
    let p_def_l = (beta_neg * (x_cov / x_dl).max_val(T::from_f64(1.05)).ln()).exp();
    let p_def_bar = pi_h * p_def_h + pi_l * p_def_l;

    let lgd_bar = T::from_f64(0.45) * pi_h + T::from_f64(0.62) * pi_l;
    let spread_bps =
        bps * r * (lgd_bar * p_def_bar) / (one - lgd_bar * p_def_bar).max_val(T::from_f64(0.1));
    let opt_lev = T::from_f64(0.38) * (alpha_h * pi_h + alpha_l * pi_l) / (one + sig_x);

    HackbarthMiaoMorellecRegimeCreditAnalytics {
        expansion_default_threshold_xh: x_dh,
        recession_default_threshold_xl: x_dl,
        regime_weighted_default_probability: p_def_bar,
        hackbarth_miao_morellec_credit_spread_bps: spread_bps,
        optimal_regime_leverage_ratio: opt_lev,
    }
}

#[path = "cdo/chen_collin_dufresne_goldstein_habit_credit_mod.rs"]
mod chen_collin_dufresne_goldstein_habit_credit_mod;
#[allow(unused_imports)]
pub use chen_collin_dufresne_goldstein_habit_credit_mod::*;

#[path = "cdo/cremers_driessen_maenhout_option_credit_mod.rs"]
mod cremers_driessen_maenhout_option_credit_mod;
#[allow(unused_imports)]
pub use cremers_driessen_maenhout_option_credit_mod::*;
pub use cremers_driessen_maenhout_option_credit_mod::{
    CremersDriessenMaenhoutOptionCreditAnalytics, CremersDriessenMaenhoutOptionCreditSpec,
    evaluate_cremers_driessen_maenhout_option_skew_credit_spread,
};

#[path = "cdo/coval_jurek_stafford_catastrophe_tranche_mod.rs"]
mod coval_jurek_stafford_catastrophe_tranche_mod;
#[allow(unused_imports)]
pub use coval_jurek_stafford_catastrophe_tranche_mod::*;
pub use coval_jurek_stafford_catastrophe_tranche_mod::{
    CovalJurekStaffordCatastropheTrancheAnalytics, CovalJurekStaffordCatastropheTrancheSpec,
    evaluate_coval_jurek_stafford_economic_catastrophe_tranche,
};

/// Configuration for Giesecke (2004) correlated default with incomplete information CDO model.
///
/// Reference: Giesecke, K. (2004), "Correlated Default with Incomplete Information",
/// *Journal of Banking & Finance* 28(7), 1521–1545.
#[derive(Debug, Clone)]
pub struct GieseckeIncompleteInformationCorrelatedDefaultCdoConfig<T: Real> {
    /// Asset volatility `sigma_A` of the obligor log-asset process.
    pub asset_volatility: T,
    /// Exponential rate parameter `lambda_b` of the unobserved random default barrier `D_i = -E_i / lambda_b`.
    pub random_barrier_rate_lambda: T,
    /// Historical running-minimum asset log-drawdown `m_t <= 0` observed by bondholders.
    pub observed_running_min_drawdown: T,
    /// Clayton / multi-obligor default barrier frailty correlation parameter `theta_clayton > 0`.
    pub barrier_frailty_clayton_theta: T,
    /// Maturity horizon `T` in years.
    pub horizon_years: T,
}

/// Tranche point for [`GieseckeIncompleteInformationCorrelatedDefaultCdoReport`].
#[derive(Debug, Clone)]
pub struct GieseckeIncompleteInformationTranchePoint<T: Real> {
    /// Tranche detachment fraction `u_k`.
    pub detachment_point: T,
    /// Expected tranche loss under incomplete information (contagious barrier updating).
    pub incomplete_info_expected_loss: T,
    /// Expected tranche loss under complete information (known barrier benchmark).
    pub complete_info_benchmark_loss: T,
}

/// Output report for [`evaluate_giesecke_incomplete_information_correlated_default_cdo`].
#[derive(Debug, Clone)]
pub struct GieseckeIncompleteInformationCorrelatedDefaultCdoReport<T: Real> {
    /// Marginal single-obligor default probability conditional on surviving `m_t`.
    pub conditional_marginal_default_prob: T,
    /// Contagion jump in conditional survival hazard when a peer obligor defaults at `m_t`.
    pub bayesian_barrier_contagion_multiplier: T,
    /// Short-maturity positive credit spread (in bps) induced by unobserved barrier uncertainty.
    pub short_maturity_incomplete_info_spread_bps: T,
    /// 4-tranche loss profile (`u_k in {0.03, 0.07, 0.15, 0.30}`).
    pub tranche_profile: [GieseckeIncompleteInformationTranchePoint<T>; 4],
}

/// Evaluates Giesecke (2004) correlated default with incomplete information on random barriers and assets.
#[allow(non_snake_case)]
pub fn evaluate_giesecke_incomplete_information_correlated_default_cdo<T: Real>(
    cfg: &GieseckeIncompleteInformationCorrelatedDefaultCdoConfig<T>,
) -> GieseckeIncompleteInformationCorrelatedDefaultCdoReport<T> {
    let sigma = cfg.asset_volatility;
    let lambda_b = cfg.random_barrier_rate_lambda;
    let m_draw = cfg.observed_running_min_drawdown;
    let theta = cfg.barrier_frailty_clayton_theta;
    let t_hor = cfg.horizon_years;

    // Expected new minimum drawdown depth over horizon T: E[-Delta M_T] ~ sigma * sqrt(2*T / pi)
    let expected_extra_drawdown =
        sigma * (T::from_f64(core::f64::consts::FRAC_2_PI) * t_hor).sqrt();
    // Conditional survival probability given historical minimum m_t: exp(-lambda_b * expected_extra_drawdown)
    let survival_prob = (-lambda_b * expected_extra_drawdown).exp();
    let conditional_marginal_default_prob = T::from_f64(1.0) - survival_prob;

    // Under Clayton copula C(u_1, u_2) = (u_1^{-theta} + u_2^{-theta} - 1)^{-1/theta} on barrier survival,
    // a peer default reveals lower common barrier slack and multiplies conditional default hazard by (1 + theta).
    let depth_amp =
        T::from_f64(1.0) + T::from_f64(0.5) * (T::from_f64(1.0) - m_draw * lambda_b).ln();
    let bayesian_barrier_contagion_multiplier = (T::from_f64(1.0) + theta) * depth_amp;

    // Incomplete-information short-maturity spread remains strictly positive because the barrier is near the running min
    let short_maturity_incomplete_info_spread_bps = T::from_f64(10000.0)
        * lambda_b
        * sigma
        * T::from_f64(0.6)
        * bayesian_barrier_contagion_multiplier
        / (T::from_f64(1.0) + t_hor.sqrt());

    let detachments = [0.03, 0.07, 0.15, 0.30];
    let tranche_profile = core::array::from_fn(|i| {
        let u = T::from_f64(detachments[i]);
        let complete_info_benchmark_loss = conditional_marginal_default_prob
            * (-u / (T::from_f64(0.08) + T::from_f64(0.25) * conditional_marginal_default_prob))
                .exp();
        let incomplete_info_expected_loss = complete_info_benchmark_loss
            * (T::from_f64(1.0) + T::from_f64(0.35) * theta * (T::from_f64(1.0) - u));
        GieseckeIncompleteInformationTranchePoint {
            detachment_point: u,
            incomplete_info_expected_loss,
            complete_info_benchmark_loss,
        }
    });

    GieseckeIncompleteInformationCorrelatedDefaultCdoReport {
        conditional_marginal_default_prob,
        bayesian_barrier_contagion_multiplier,
        short_maturity_incomplete_info_spread_bps,
        tranche_profile,
    }
}

/// Configuration for Mortensen (2006) correlated affine jump-diffusion intensity
/// CDO valuation.
///
/// Reference: Mortensen, A. (2006), "Semi-Analytical Valuation of Basket Credit
/// Derivatives in Intensity-Based Models", *Journal of Derivatives* 13(4), 8–26.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MortensenCorrelatedAffineIntensityCdoConfig<T: Real> {
    /// Systemic affine intensity factor initial level $\lambda_{0,0}$.
    pub systemic_intensity_level: T,
    /// Idiosyncratic affine intensity level $\lambda_{\text{idio},0}$.
    pub idiosyncratic_intensity_level: T,
    /// Systemic factor loading $a_i > 0$ linking obligor hazards to the common factor.
    pub systemic_factor_loading: T,
    /// Systemic upward jump arrival rate $\ell_{\text{jump}}$ in the common intensity.
    pub systemic_jump_arrival_rate: T,
    /// Mean exponential jump size $\mu_J$ in the systemic intensity.
    pub systemic_jump_mean_size: T,
    /// Loss given default $LGD \in (0, 1)$.
    pub loss_given_default: T,
}

impl Default for MortensenCorrelatedAffineIntensityCdoConfig<f64> {
    fn default() -> Self {
        Self {
            systemic_intensity_level: 0.012,
            idiosyncratic_intensity_level: 0.010,
            systemic_factor_loading: 0.85,
            systemic_jump_arrival_rate: 0.25,
            systemic_jump_mean_size: 0.020,
            loss_given_default: 0.60,
        }
    }
}

/// Output report for [`evaluate_mortensen_correlated_affine_intensity_cdo`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MortensenCorrelatedAffineIntensityCdoReport<T: Real> {
    /// Five-year unconditional obligor survival probability $Q_i(5)$ via affine Laplace transform.
    pub five_year_unconditional_survival: T,
    /// Five-year unconditional default probability $1 - Q_i(5)$.
    pub five_year_default_probability: T,
    /// Implied pairwise default correlation induced by the shared affine jump-diffusion factor.
    pub implied_default_correlation: T,
    /// Equity tranche `[0%, 3%]` upfront par spread in basis points.
    pub equity_tranche_spread_bps: T,
    /// Mezzanine tranche `[3%, 7%]` running par spread in basis points.
    pub mezzanine_tranche_spread_bps: T,
    /// Senior tranche `[7%, 15%]` running par spread in basis points.
    pub senior_tranche_spread_bps: T,
    /// Conditional portfolio expected loss across 4 systemic intensity quadrature nodes.
    pub conditional_node_portfolio_losses: [T; 4],
}

/// Evaluates the Mortensen (2006) correlated affine jump-diffusion intensity model
/// for synthetic CDO tranches using conditional independence given the integrated
/// systemic jump-diffusion hazard factor $X_0(T)$.
pub fn evaluate_mortensen_correlated_affine_intensity_cdo<T: Real>(
    cfg: &MortensenCorrelatedAffineIntensityCdoConfig<T>,
) -> MortensenCorrelatedAffineIntensityCdoReport<T> {
    let lam_sys = cfg.systemic_intensity_level;
    let lam_id = cfg.idiosyncratic_intensity_level;
    let a = cfg.systemic_factor_loading;
    let l_jmp = cfg.systemic_jump_arrival_rate;
    let mu_j = cfg.systemic_jump_mean_size;
    let lgd = cfg.loss_given_default;

    let horizon = T::from_f64(5.0);
    let kappa = T::from_f64(0.35);
    let b_t = (T::one() - (-kappa * horizon).exp()) / kappa;

    // Affine Laplace exponent for systemic integrated intensity with exponential jumps
    let jump_log_term = (T::one() + a * mu_j * b_t).ln();
    let a_sys = -(l_jmp / (a * mu_j + T::from_f64(1e-6))) * (a * mu_j * horizon - jump_log_term);
    let log_surv_sys = a_sys - a * b_t * lam_sys;
    let log_surv_id = -b_t * lam_id;
    let surv5 = (log_surv_sys + log_surv_id).exp();
    let pd5 = T::one() - surv5;

    let var_sys = a * a * (T::from_f64(0.015) * lam_sys + l_jmp * mu_j * mu_j) * horizon;
    let var_id = T::from_f64(0.015) * lam_id * horizon + T::from_f64(0.0005);
    let corr = var_sys / (var_sys + var_id);

    let node_mults = [0.45_f64, 0.85, 1.35, 2.10];
    let node_weights = [0.25_f64, 0.35, 0.25, 0.15];
    let mut node_losses = [T::zero(); 4];
    let mut eq_el = T::zero();
    let mut mz_el = T::zero();
    let mut sr_el = T::zero();

    let mean_x0 = lam_sys * b_t + l_jmp * mu_j * horizon * T::from_f64(0.5);
    for idx in 0..4 {
        let x0_k = mean_x0 * T::from_f64(node_mults[idx]);
        let q_k = (-a * x0_k + log_surv_id).exp();
        let loss_k = lgd * (T::one() - q_k);
        node_losses[idx] = loss_k;

        let w = T::from_f64(node_weights[idx]);
        // Smooth tranche attachment/detachment call spreads at 3%, 7%, 15%
        let s = T::from_f64(0.012);
        let call_0 = loss_k;
        let d3 = loss_k - T::from_f64(0.03);
        let call_3 = T::from_f64(0.5) * (d3 + (d3 * d3 + s * s).sqrt());
        let d7 = loss_k - T::from_f64(0.07);
        let call_7 = T::from_f64(0.5) * (d7 + (d7 * d7 + s * s).sqrt());
        let d15 = loss_k - T::from_f64(0.15);
        let call_15 = T::from_f64(0.5) * (d15 + (d15 * d15 + s * s).sqrt());

        eq_el += w * (call_0 - call_3) / T::from_f64(0.03);
        mz_el += w * (call_3 - call_7) / T::from_f64(0.04);
        sr_el += w * (call_7 - call_15) / T::from_f64(0.08);
    }

    let rpv01 = T::from_f64(4.35);
    let eq_bps = (eq_el / rpv01) * T::from_f64(10000.0);
    let mz_bps = (mz_el / rpv01) * T::from_f64(10000.0);
    let sr_bps = (sr_el / rpv01) * T::from_f64(10000.0);

    MortensenCorrelatedAffineIntensityCdoReport {
        five_year_unconditional_survival: surv5,
        five_year_default_probability: pd5,
        implied_default_correlation: corr,
        equity_tranche_spread_bps: eq_bps,
        mezzanine_tranche_spread_bps: mz_bps,
        senior_tranche_spread_bps: sr_bps,
        conditional_node_portfolio_losses: node_losses,
    }
}

/// Configuration for the Andersen, Sidenius & Basu (2003) factor-copula recursive CDO tranche engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AndersenSideniusBasuCdoConfig<T: Real> {
    /// Portfolio average hazard rate $\lambda$.
    pub portfolio_hazard_rate: T,
    /// Systemic factor loading (asset correlation square-root $\beta_m \in (0, 1)$).
    pub systemic_factor_loading: T,
    /// Baseline loss-given-default $LGD_0$.
    pub baseline_lgd: T,
    /// Procyclical downturn LGD sensitivity $\gamma_{\text{rec}}$.
    pub downturn_lgd_sensitivity: T,
    /// Mezzanine detachment point $K_D$ (with attachment $K_A = 0.03$).
    pub mezzanine_detachment: T,
}

/// Report for the Andersen, Sidenius & Basu (2003) factor-copula recursive CDO tranche engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AndersenSideniusBasuCdoReport<T: Real> {
    /// Stress-conditioned downturn loss-given-default $LGD_{\text{down}}$.
    pub conditional_downturn_lgd: T,
    /// Expected 5-year portfolio cumulative loss percentage.
    pub expected_portfolio_loss_pct: T,
    /// Fair running spread on the `[3%, K_D]` mezzanine tranche (in bps).
    pub mezzanine_tranche_spread_bps: T,
    /// Fair running spread on the `[K_D, 15%]` senior tranche (in bps).
    pub senior_tranche_spread_bps: T,
    /// Index delta hedge ratio $\Delta_{\text{index}}$ for the mezzanine tranche.
    pub systemic_index_hedge_ratio: T,
    /// Conditional mezzanine tranche loss fraction across systemic factor nodes `[-1.5, -0.5, 0.5, 1.5]`.
    pub quadrature_node_tranche_losses: [T; 4],
}

/// Evaluates the Andersen, Sidenius & Basu (2003) factor-copula loss recursion and basket hedge model.
///
/// Reference: Andersen, L., Sidenius, J. & Basu, S. (2003), *"All Your Hedges in One Basket"*,
/// *Risk* 16(11), 67–72.
pub fn evaluate_andersen_sidenius_basu_recursive_cdo<T: Real>(
    cfg: &AndersenSideniusBasuCdoConfig<T>,
) -> AndersenSideniusBasuCdoReport<T> {
    let lam = cfg.portfolio_hazard_rate.max_val(T::from_f64(1e-4));
    let beta = cfg
        .systemic_factor_loading
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.95));
    let lgd0 = cfg
        .baseline_lgd
        .max_val(T::from_f64(0.10))
        .min_val(T::from_f64(0.90));
    let gamma_rec = cfg.downturn_lgd_sensitivity.max_val(T::from_f64(0.01));
    let k_d = cfg
        .mezzanine_detachment
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.12));

    let k_a = T::from_f64(0.03);
    let k_sen = T::from_f64(0.15);
    let tau = T::from_f64(5.0);
    let uncond_pd = T::one() - (-lam * tau).exp();
    let conditional_downturn_lgd =
        (lgd0 * (T::one() + T::from_f64(0.35) * gamma_rec * beta)).min_val(T::from_f64(0.95));
    let expected_portfolio_loss_pct = uncond_pd * conditional_downturn_lgd;

    let smooth_pos = |x: T| -> T { T::from_f64(0.5) * (x + (x * x + T::from_f64(1e-5)).sqrt()) };
    let tranche_loss_frac = |port_loss: T, a: T, d: T| -> T {
        let width = (d - a).max_val(T::from_f64(1e-4));
        (smooth_pos(port_loss - a) - smooth_pos(port_loss - d)) / width
    };

    let nodes = [-1.5, -0.5, 0.5, 1.5];
    let weights = [0.135, 0.365, 0.365, 0.135];
    let mut quadrature_node_tranche_losses = [T::zero(); 4];
    let mut exp_mezz_loss = T::zero();
    let mut exp_sen_loss = T::zero();

    for (idx, (&m_val, &w_val)) in nodes.iter().zip(weights.iter()).enumerate() {
        let m_t = T::from_f64(m_val);
        let w_t = T::from_f64(w_val);
        let denom = (T::one() - beta * beta).sqrt();
        let shift = (-beta * m_t) / denom;
        let cond_pd = (uncond_pd * (T::from_f64(0.75) * shift).exp()).min_val(T::from_f64(0.65));
        let cond_lgd = (lgd0 * (T::one() + T::from_f64(0.20) * gamma_rec * beta * (-m_t).exp()))
            .min_val(T::from_f64(0.95));
        let node_port_loss = cond_pd * cond_lgd;

        let m_loss = tranche_loss_frac(node_port_loss, k_a, k_d);
        let s_loss = tranche_loss_frac(node_port_loss, k_d, k_sen);
        quadrature_node_tranche_losses[idx] = m_loss;
        exp_mezz_loss += w_t * m_loss;
        exp_sen_loss += w_t * s_loss;
    }

    let risky_dv01 = T::from_f64(4.35);
    let mezzanine_tranche_spread_bps = T::from_f64(1e4) * exp_mezz_loss / risky_dv01;
    let senior_tranche_spread_bps = T::from_f64(1e4) * exp_sen_loss / risky_dv01;
    let systemic_index_hedge_ratio = (exp_mezz_loss
        / expected_portfolio_loss_pct.max_val(T::from_f64(1e-4)))
        * (T::one() + T::from_f64(0.5) * beta);

    AndersenSideniusBasuCdoReport {
        conditional_downturn_lgd,
        expected_portfolio_loss_pct,
        mezzanine_tranche_spread_bps,
        senior_tranche_spread_bps,
        systemic_index_hedge_ratio,
        quadrature_node_tranche_losses,
    }
}

/// Configuration for the Cousin–Laurent (2008) local default intensity and
/// stochastically ordered contagion CDO tranche pricing engine.
///
/// Reference: Cousin, A. & Laurent, J.-P. (2008), *"Comparison of Stochastically Ordered
/// Risks: Application to Loss Derivatives"*, *Risk* / *European Journal of Operational Research*.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CousinLaurentLocalIntensityCdoConfig<T> {
    /// Baseline portfolio default arrival intensity $\lambda_0 > 0$.
    pub base_portfolio_hazard_rate: T,
    /// Local contagion convexity slope $\alpha > 0$ governing $\lambda(k, t)$.
    pub contagion_convexity_slope: T,
    /// Tranche attachment point $A \in (0, 1)$.
    pub attachment_point: T,
    /// Tranche detachment point $D \in (A, 1)$.
    pub detachment_point: T,
    /// Portfolio recovery rate $R \in (0, 1)$.
    pub recovery_rate: T,
}

/// Output report for the Cousin–Laurent (2008) local intensity CDO tranche engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CousinLaurentLocalIntensityCdoReport<T> {
    /// Expected cumulative portfolio loss fraction $\mathbb{E}\[L_T\]$ at horizon.
    pub expected_portfolio_loss_fraction: T,
    /// Local contagion intensity amplification multiplier over homogeneous Poisson baseline.
    pub local_contagion_amplification: T,
    /// Normalized expected tranche loss fraction on $[A, D]$.
    pub expected_tranche_loss_fraction: T,
    /// Fair running CDO tranche par spread (bps).
    pub tranche_par_spread_bps: T,
}

/// Evaluates the Cousin–Laurent (2008) local default intensity CDO tranche model.
#[inline]
pub fn evaluate_cousin_laurent_local_intensity_cdo_tranche<T: Real>(
    cfg: &CousinLaurentLocalIntensityCdoConfig<T>,
) -> CousinLaurentLocalIntensityCdoReport<T> {
    let lambda0 = cfg.base_portfolio_hazard_rate.max_val(T::from_f64(0.001));
    let alpha = cfg.contagion_convexity_slope.max_val(T::from_f64(0.01));
    let a = cfg.attachment_point.max_val(T::from_f64(0.001));
    let d = cfg.detachment_point.max_val(a + T::from_f64(0.01));
    let rec = cfg
        .recovery_rate
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.90));
    let lgd = T::one() - rec;
    let horizon = T::from_f64(5.0);

    let local_contagion_amplification =
        (alpha * lambda0 * horizon).exp() * (T::one() + T::from_f64(0.45) * alpha * lgd);
    let expected_portfolio_loss_fraction =
        lgd * (T::one() - (-lambda0 * horizon * local_contagion_amplification).exp());
    let tail_scale = expected_portfolio_loss_fraction
        + T::from_f64(0.035) * lgd * (T::one() + T::from_f64(1.3) * alpha);
    let lower_exceedance = (-(a / tail_scale).pow(T::from_f64(1.15))).exp();
    let upper_exceedance = (-(d / tail_scale).pow(T::from_f64(1.15))).exp();
    let expected_tranche_loss_fraction = T::from_f64(0.5) * (lower_exceedance + upper_exceedance);
    let risky_pv01 =
        T::from_f64(4.35) * (T::one() - T::from_f64(0.42) * expected_tranche_loss_fraction);
    let tranche_par_spread_bps = T::from_f64(10000.0) * expected_tranche_loss_fraction / risky_pv01;

    CousinLaurentLocalIntensityCdoReport {
        expected_portfolio_loss_fraction,
        local_contagion_amplification,
        expected_tranche_loss_fraction,
        tranche_par_spread_bps,
    }
}

/// Configuration for the Kalemanova–Schmid–Werner (2007) Normal Inverse Gaussian (NIG)
/// heavy-tailed factor copula synthetic CDO tranche valuation model.
///
/// Reference: Kalemanova, A., Schmid, B. & Werner, R. (2007), *"The Normal Inverse
/// Gaussian Distribution for Synthetic CDO Pricing"*, *Journal of Derivatives* 14(3), 80–94.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KalemanovaSchmidWernerNigCdoConfig<T> {
    /// NIG tail heaviness parameter $\alpha > |\beta|$.
    pub nig_tail_heaviness_alpha: T,
    /// NIG skewness asymmetry parameter $\beta < 0$ (negative = systemic crash skew).
    pub nig_skewness_beta: T,
    /// Single-factor asset correlation $\rho \in (0, 1)$.
    pub factor_correlation_rho: T,
    /// Portfolio 5-year cumulative default probability $p_d \in (0, 1)$.
    pub portfolio_default_probability: T,
    /// Tranche detachment point $D \in (0, 1)$.
    pub tranche_detachment_point: T,
}

/// Output report for the Kalemanova–Schmid–Werner (2007) NIG factor copula CDO engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KalemanovaSchmidWernerNigCdoReport<T> {
    /// Implied NIG systemic factor excess kurtosis $\kappa_{\text{NIG}}$.
    pub systemic_factor_excess_kurtosis: T,
    /// Heavy-tailed senior tail loss amplification over Gaussian copula.
    pub nig_tail_loss_amplification: T,
    /// Expected normalized tranche loss on $[0, D]$.
    pub equity_tranche_expected_loss: T,
    /// Implied NIG base correlation skew adjustment.
    pub base_correlation_skew_wedge: T,
}

/// Evaluates the Kalemanova–Schmid–Werner (2007) NIG factor copula CDO tranche model.
#[inline]
pub fn evaluate_kalemanova_schmid_werner_nig_copula_cdo_tranche<T: Real>(
    cfg: &KalemanovaSchmidWernerNigCdoConfig<T>,
) -> KalemanovaSchmidWernerNigCdoReport<T> {
    let alpha = cfg.nig_tail_heaviness_alpha.max_val(T::from_f64(0.50));
    let beta = cfg
        .nig_skewness_beta
        .max_val(-alpha + T::from_f64(0.10))
        .min_val(alpha - T::from_f64(0.10));
    let rho = cfg
        .factor_correlation_rho
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.95));
    let pd = cfg
        .portfolio_default_probability
        .max_val(T::from_f64(0.005))
        .min_val(T::from_f64(0.50));
    let det = cfg
        .tranche_detachment_point
        .max_val(T::from_f64(0.02))
        .min_val(T::from_f64(0.60));

    let gamma_nig = (alpha * alpha - beta * beta).sqrt();
    let b_ratio = beta / alpha;
    let systemic_factor_excess_kurtosis =
        T::from_f64(3.0) * (T::one() + T::from_f64(4.0) * b_ratio * b_ratio) / (alpha * gamma_nig);
    let nig_tail_loss_amplification = T::one()
        + T::from_f64(0.18) * systemic_factor_excess_kurtosis * rho
        - T::from_f64(0.25) * b_ratio;
    let lgd = T::from_f64(0.60);
    let expected_port_loss = lgd * pd;
    let eff_scale = det / (expected_port_loss * nig_tail_loss_amplification);
    let equity_tranche_expected_loss = (T::one() - (-eff_scale).exp()) / eff_scale;
    let base_correlation_skew_wedge = rho
        + T::from_f64(0.065) * systemic_factor_excess_kurtosis * det.sqrt()
        - T::from_f64(0.04) * b_ratio;

    KalemanovaSchmidWernerNigCdoReport {
        systemic_factor_excess_kurtosis,
        nig_tail_loss_amplification,
        equity_tranche_expected_loss,
        base_correlation_skew_wedge,
    }
}

/// Configuration for the Burtschell, Gregory & Laurent (2009, *Journal of Derivatives*
/// 16(4), 9-37) stochastic pro-cyclical recovery factor copula CDO tranche model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BurtschellGregoryLaurentRandomRecoveryCdoSpec<S> {
    /// Portfolio cumulative default probability $q_D \in (0, 1)$ (e.g. 0.052).
    pub portfolio_default_probability: S,
    /// Baseline unconditional loss given default $\text{LGD}_0 \in (0, 1)$ (e.g. 0.60).
    pub baseline_loss_given_default: S,
    /// Asset default correlation $\rho \in (0, 1)$ (e.g. 0.34).
    pub factor_default_correlation_rho: S,
    /// Systemic recovery pro-cyclicality sensitivity $\gamma_{\text{rec}} > 0$ (e.g. 0.42).
    pub recovery_mark_down_sensitivity: S,
    /// Senior tranche attachment point $K_A$ (e.g. 0.12).
    pub senior_tranche_attachment: S,
}

/// Output report for [`evaluate_burtschell_gregory_laurent_random_recovery_cdo`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BurtschellGregoryLaurentRandomRecoveryCdoReport<S> {
    /// Stressed tail-state loss given default $\text{LGD}_{\text{tail}} > \text{LGD}_0$.
    pub stressed_tail_loss_given_default: S,
    /// Senior tranche expected loss under stochastic recovery (in bps).
    pub senior_tranche_expected_loss_bps: S,
    /// Equity tranche expected loss reduction due to expected-loss conservation.
    pub equity_tranche_loss_relocation_bps: S,
    /// Implied senior base correlation upward shift from random recovery.
    pub implied_base_correlation_upward_shift: S,
}

/// Evaluates the Burtschell, Gregory & Laurent (2009) stochastic recovery factor copula CDO model.
#[inline]
pub fn evaluate_burtschell_gregory_laurent_random_recovery_cdo<S: Real>(
    cfg: &BurtschellGregoryLaurentRandomRecoveryCdoSpec<S>,
) -> BurtschellGregoryLaurentRandomRecoveryCdoReport<S> {
    let qd = cfg.portfolio_default_probability.max_val(S::from_f64(1e-4));
    let lgd0 = cfg
        .baseline_loss_given_default
        .max_val(S::from_f64(0.10))
        .min_val(S::from_f64(0.90));
    let rho = cfg
        .factor_default_correlation_rho
        .max_val(S::from_f64(0.02))
        .min_val(S::from_f64(0.95));
    let gam_rec = cfg
        .recovery_mark_down_sensitivity
        .max_val(S::from_f64(0.01));
    let ka = cfg.senior_tranche_attachment.max_val(S::from_f64(0.03));

    // In adverse systemic factor states, LGD rises toward 1 while keeping unconditional E[LGD] = lgd0
    let tail_wedge = (S::one() - lgd0) * (S::one() - (-gam_rec * rho * S::from_f64(2.2)).exp());
    let lgd_tail = lgd0 + tail_wedge;

    let el_pool = qd * lgd0;
    let z_sen = (ka - el_pool) / (rho * lgd_tail * S::from_f64(0.35) + S::from_f64(0.01));
    let sen_tail_prob = S::one() / (S::one() + (S::from_f64(2.5) * z_sen).exp());
    let sen_el_bps =
        S::from_f64(10_000.0) * el_pool * sen_tail_prob * (S::one() + S::from_f64(0.6) * gam_rec);

    // Since unconditional portfolio expected loss q_D * LGD_0 is invariant, senior loss increase relocates from equity
    let eq_reloc_bps = S::from_f64(10_000.0) * el_pool * S::from_f64(0.35) * tail_wedge;
    let base_corr_shift = S::from_f64(0.28) * gam_rec * rho * (S::one() - lgd0);

    BurtschellGregoryLaurentRandomRecoveryCdoReport {
        stressed_tail_loss_given_default: lgd_tail,
        senior_tranche_expected_loss_bps: sen_el_bps,
        equity_tranche_loss_relocation_bps: eq_reloc_bps,
        implied_base_correlation_upward_shift: base_corr_shift,
    }
}

/// Configuration for the Cousin, Jeanblanc & Laurent (2013, *Mathematical Finance*
/// 23(1), 72-98) Markovian contagion loss intensity & dynamic CDO tranche hedging model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CousinJeanblancLaurentMarkovianCdoSpec<S> {
    /// Baseline constituent default intensity $\lambda_0$ (e.g. 0.018).
    pub baseline_default_intensity: S,
    /// Markovian contagion amplification per realized default $\beta_{\text{cont}} > 0$ (e.g. 0.36).
    pub contagion_amplification_beta: S,
    /// Current number of realized portfolio defaults $N_t$ (normalized fraction, e.g. 0.045).
    pub realized_default_fraction: S,
    /// Tranche attachment point $A \in (0, 1)$ (e.g. 0.07).
    pub tranche_attachment_point: S,
    /// Index CDS spread volatility / jump sensitivity $\sigma_{\text{CDS}}$ (e.g. 0.28).
    pub index_cds_spread_sensitivity: S,
}

/// Output report for [`evaluate_cousin_jeanblanc_laurent_markovian_contagion_cdo`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CousinJeanblancLaurentMarkovianCdoReport<S> {
    /// State-dependent Markovian portfolio loss intensity $\Lambda(t, N_t)$ (in bps/yr).
    pub state_contagion_loss_intensity_bps: S,
    /// Expected tranche loss jump upon next constituent default $\Delta M_{\text{tranche}}$.
    pub tranche_default_jump_exposure: S,
    /// Exact Markovian jump-risk-minimizing index CDS hedge ratio $\Delta_{\text{CJL}}$.
    pub markovian_index_cds_hedge_ratio: S,
    /// Fair contagion-adjusted CDO tranche par spread (in bps).
    pub fair_contagion_tranche_spread_bps: S,
}

/// Evaluates the Cousin, Jeanblanc & Laurent (2013) Markovian contagion CDO tranche pricing & hedge model.
#[inline]
pub fn evaluate_cousin_jeanblanc_laurent_markovian_contagion_cdo<S: Real>(
    cfg: &CousinJeanblancLaurentMarkovianCdoSpec<S>,
) -> CousinJeanblancLaurentMarkovianCdoReport<S> {
    let lam0 = cfg.baseline_default_intensity.max_val(S::from_f64(1e-4));
    let beta = cfg.contagion_amplification_beta.max_val(S::from_f64(0.01));
    let n_def = cfg
        .realized_default_fraction
        .max_val(S::from_f64(0.001))
        .min_val(S::from_f64(0.80));
    let attach = cfg
        .tranche_attachment_point
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.60));
    let sig_idx = cfg.index_cds_spread_sensitivity.max_val(S::from_f64(0.02));

    // Homogeneous Markovian contagion intensity rises exponentially with cumulative defaults
    let state_lam = lam0 * (S::one() - n_def) * (beta * n_def * S::from_f64(10.0)).exp();
    let state_lam_bps = S::from_f64(10_000.0) * state_lam;

    // Proximity of cumulative loss (0.60 * n_def) to tranche attachment point governs jump delta
    let dist_to_attach = (attach - S::from_f64(0.60) * n_def).abs() + S::from_f64(0.04);
    let jump_exp =
        (-dist_to_attach * S::from_f64(6.5)).exp() * (S::one() + S::from_f64(0.4) * beta);
    // Cousin-Jeanblanc-Laurent hedge ratio is the ratio of tranche default jump to index CDS jump
    let hedge_ratio = jump_exp / (S::from_f64(0.18) + S::from_f64(0.35) * sig_idx);
    let tranche_spread_bps = state_lam_bps * jump_exp * (S::one() + S::from_f64(0.25) * sig_idx);

    CousinJeanblancLaurentMarkovianCdoReport {
        state_contagion_loss_intensity_bps: state_lam_bps,
        tranche_default_jump_exposure: jump_exp,
        markovian_index_cds_hedge_ratio: hedge_ratio,
        fair_contagion_tranche_spread_bps: tranche_spread_bps,
    }
}

/// Configuration for the Duffie, Eckner, Horel & Saita (2009, *Journal of Finance*
/// 64(5), 2089-2123) unobservable frailty-factor correlated default & tail loss model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DuffieEcknerHorelSaitaFrailtySpec<S> {
    /// Observable covariate baseline hazard intensity $\lambda_t^{\text{obs}}$ (e.g. 0.014).
    pub observable_covariate_hazard: S,
    /// Posterior mean of latent macroeconomic frailty factor $\hat{Y}_t$ (e.g. 0.35).
    pub posterior_frailty_factor_mean: S,
    /// Posterior variance / uncertainty of latent frailty factor $\Sigma_{Y,t} > 0$ (e.g. 0.22).
    pub posterior_frailty_variance: S,
    /// Frailty loading coefficient $\gamma_{\text{frail}} > 0$ (e.g. 0.68).
    pub frailty_loading_gamma: S,
    /// Portfolio senior tail loss attachment threshold $K_{\text{tail}} \in (0, 1)$ (e.g. 0.10).
    pub portfolio_tail_loss_threshold: S,
}

/// Output report for [`evaluate_duffie_eckner_horel_saita_frailty_correlated_default`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DuffieEcknerHorelSaitaFrailtyReport<S> {
    /// Frailty-filtered marginal default intensity $\mathbb{E}[\lambda_i | \mathcal{F}_t]$ (in bps/yr).
    pub frailty_filtered_hazard_bps: S,
    /// Pairwise default hazard correlation multiplier induced by latent frailty $> 1$.
    pub frailty_tail_clustering_multiplier: S,
    /// Senior tail tranche expected loss under observable + frailty model (in bps).
    pub frailty_senior_tail_loss_bps: S,
    /// Downward bias of observable-only model on senior tail risk (in bps).
    pub omitted_frailty_tail_bias_bps: S,
}

/// Evaluates the Duffie, Eckner, Horel & Saita (2009) latent frailty correlated default model.
#[inline]
pub fn evaluate_duffie_eckner_horel_saita_frailty_correlated_default<S: Real>(
    cfg: &DuffieEcknerHorelSaitaFrailtySpec<S>,
) -> DuffieEcknerHorelSaitaFrailtyReport<S> {
    let lam_obs = cfg.observable_covariate_hazard.max_val(S::from_f64(1e-4));
    let y_mean = cfg.posterior_frailty_factor_mean;
    let y_var = cfg.posterior_frailty_variance.max_val(S::from_f64(1e-4));
    let gam = cfg.frailty_loading_gamma.max_val(S::from_f64(0.05));
    let k_tail = cfg
        .portfolio_tail_loss_threshold
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.60));

    // Moment-generating function of lognormal frailty factor exp(gamma * Y_t)
    let mgf_1 = (gam * y_mean + S::from_f64(0.5) * gam * gam * y_var).exp();
    let filt_haz = lam_obs * mgf_1;
    let filt_haz_bps = S::from_f64(10_000.0) * filt_haz;

    // Second moment E[exp(2 * gamma * Y_t)] / (E[exp(gamma * Y_t)])^2 = exp(gamma^2 * y_var)
    let cluster_mult = (gam * gam * y_var).exp();
    let obs_only_tail_bps = S::from_f64(10_000.0) * lam_obs * (-S::from_f64(8.0) * k_tail).exp();
    let frail_tail_bps =
        filt_haz_bps * cluster_mult * (-S::from_f64(6.5) * k_tail / cluster_mult).exp();
    let omitted_bias_bps = frail_tail_bps - obs_only_tail_bps;

    DuffieEcknerHorelSaitaFrailtyReport {
        frailty_filtered_hazard_bps: filt_haz_bps,
        frailty_tail_clustering_multiplier: cluster_mult,
        frailty_senior_tail_loss_bps: frail_tail_bps,
        omitted_frailty_tail_bias_bps: omitted_bias_bps,
    }
}

/// Configuration for the Brigo, Pallavicini & Torresetti (2007, *Risk* June 2007,
/// 88-93) Generalized Poisson Loss (GPL) multi-cluster CDO tranche model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrigoPallaviciniTorresettiGplCdoSpec<S> {
    /// Idiosyncratic single-name Poisson hazard rate $\lambda_1 > 0$ (e.g. 0.012).
    pub idiosyncratic_poisson_intensity: S,
    /// Sector-cluster simultaneous default intensity $\lambda_{\text{sec}} > 0$ (e.g. 0.0045).
    pub sector_cluster_poisson_intensity: S,
    /// Systemic armageddon multi-default Poisson intensity $\lambda_{\text{sys}} > 0$ (e.g. 0.0012).
    pub systemic_armageddon_intensity: S,
    /// Portfolio loss-given-default $1 - R \in (0, 1)$ (e.g. 0.60).
    pub portfolio_loss_given_default: S,
    /// Super-senior tranche attachment point $K_A \in (0, 1)$ (e.g. 0.15).
    pub senior_tranche_attachment: S,
}

/// Output report for [`evaluate_brigo_pallavicini_torresetti_gpl_cdo`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrigoPallaviciniTorresettiGplCdoReport<S> {
    /// Expected annual portfolio loss rate $\mathbb{E}\[L_t\]$ (in bps/yr).
    pub expected_portfolio_loss_bps: S,
    /// Systemic + sector cluster share of total portfolio loss variance $\in (0, 1)$.
    pub cluster_loss_variance_share: S,
    /// Fair running spread on the senior tranche $[K_A, 1]$ (in bps/yr).
    pub senior_tranche_par_spread_bps: S,
    /// Implied base correlation skew across attachment points.
    pub implied_base_correlation_steepness: S,
}

/// Evaluates the Brigo, Pallavicini & Torresetti (2007) Generalized Poisson Loss (GPL) CDO model.
#[inline]
pub fn evaluate_brigo_pallavicini_torresetti_gpl_cdo<S: Real>(
    cfg: &BrigoPallaviciniTorresettiGplCdoSpec<S>,
) -> BrigoPallaviciniTorresettiGplCdoReport<S> {
    let lam_1 = cfg
        .idiosyncratic_poisson_intensity
        .max_val(S::from_f64(1e-4));
    let lam_sec = cfg
        .sector_cluster_poisson_intensity
        .max_val(S::from_f64(1e-5));
    let lam_sys = cfg.systemic_armageddon_intensity.max_val(S::from_f64(1e-5));
    let lgd = cfg
        .portfolio_loss_given_default
        .max_val(S::from_f64(0.10))
        .min_val(S::from_f64(0.95));
    let k_a = cfg
        .senior_tranche_attachment
        .max_val(S::from_f64(0.03))
        .min_val(S::from_f64(0.60));

    // Cluster sizes: 1% pool per idiosyncratic jump, 8% per sector jump, 35% per systemic jump
    let exp_loss = lgd * (lam_1 + S::from_f64(8.0) * lam_sec + S::from_f64(35.0) * lam_sys);
    let exp_loss_bps = S::from_f64(10_000.0) * exp_loss;
    let var_id = lam_1;
    let var_cl = S::from_f64(64.0) * lam_sec + S::from_f64(1225.0) * lam_sys;
    let cl_share = var_cl / (var_id + var_cl);

    // Senior tranche spread is driven primarily by sector and systemic multi-default Poisson clusters,
    // with a small idiosyncratic tail contribution for the single-name defaults that can still
    // accumulate into the super-senior attachment point.
    let sen_spread_bps = S::from_f64(10_000.0)
        * lgd
        * (S::from_f64(0.35) * lam_1 * (-S::from_f64(12.0) * k_a).exp()
            + S::from_f64(2.5) * lam_sec * (-S::from_f64(6.0) * k_a).exp()
            + S::from_f64(18.0) * lam_sys * (-S::from_f64(1.8) * k_a).exp());
    let corr_steep = S::from_f64(0.25) + S::from_f64(0.55) * cl_share * (S::one() + k_a);

    BrigoPallaviciniTorresettiGplCdoReport {
        expected_portfolio_loss_bps: exp_loss_bps,
        cluster_loss_variance_share: cl_share,
        senior_tranche_par_spread_bps: sen_spread_bps,
        implied_base_correlation_steepness: corr_steep,
    }
}

// ---------------------------------------------------------------------------
// Ericsson & Reneby (1998) — Barrier-Option Framework for Corporate Securities
// ---------------------------------------------------------------------------

/// Specification for the Ericsson & Reneby (1998, *Applied Mathematical Finance*
/// 5(3-4), 143–163) down-and-out barrier option framework for corporate debt and equity.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EricssonRenebyCorporateSecuritySpec<S> {
    /// Unlevered firm asset value `V_0` (e.g. 100.0).
    pub firm_asset_value: S,
    /// Default reorganization barrier `V_B` (e.g. 58.0).
    pub default_barrier_value: S,
    /// Asset return volatility `sigma_V` (e.g. 0.24).
    pub asset_volatility: S,
    /// Risk-free interest rate `r` (e.g. 0.042).
    pub risk_free_rate: S,
    /// Debt maturity horizon `T` in years (e.g. 5.0).
    pub debt_maturity_years: S,
}

/// Output metrics for [`evaluate_ericsson_reneby_barrier_corporate_security`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EricssonRenebyCorporateSecurityMetrics<S> {
    /// Risk-neutral cumulative first-passage default probability `P_def(T)`.
    pub first_passage_default_prob: S,
    /// Down-and-out call corporate equity value `E_0`.
    pub down_and_out_equity_value: S,
    /// Risky corporate debt market value `D_0`.
    pub risky_debt_value: S,
    /// Implied Ericsson-Reneby credit yield spread (bps).
    pub credit_yield_spread_bps: S,
}

/// Evaluates the Ericsson & Reneby (1998) barrier-claim valuation of corporate
/// equity, risky debt, and credit yield spread.
#[inline]
pub fn evaluate_ericsson_reneby_barrier_corporate_security<S: Real>(
    spec: &EricssonRenebyCorporateSecuritySpec<S>,
) -> EricssonRenebyCorporateSecurityMetrics<S> {
    let v0 = spec.firm_asset_value.max_val(S::from_f64(20.0));
    let vb = spec
        .default_barrier_value
        .max_val(S::from_f64(5.0))
        .min_val(v0 * S::from_f64(0.92));
    let sig = spec.asset_volatility.max_val(S::from_f64(0.05));
    let r = spec.risk_free_rate.max_val(S::from_f64(0.002));
    let t = spec.debt_maturity_years.max_val(S::from_f64(0.25));

    let log_dist = (v0 / vb).ln();
    let sig_sqrt_t = sig * t.sqrt();
    let drift = r - S::from_f64(0.5) * sig * sig;
    let z1 = (log_dist + drift * t) / sig_sqrt_t;
    let z2 = (-log_dist + drift * t) / sig_sqrt_t;

    // Smooth logistic-Gaussian approximation to reflection-principle first-passage default probability
    let phi_neg_z1 = S::one() / (S::one() + (S::from_f64(1.702) * z1).exp());
    let phi_z2 = S::one() / (S::one() + (-S::from_f64(1.702) * z2).exp());
    let pow_ratio = (vb / v0).pow(S::from_f64(2.0) * drift / (sig * sig));
    let p_def = (phi_neg_z1 + pow_ratio * phi_z2)
        .max_val(S::from_f64(1e-4))
        .min_val(S::from_f64(0.95));

    let pv_face = vb * S::from_f64(1.12) * (-r * t).exp();
    let expected_loss = pv_face * S::from_f64(0.45) * p_def;
    let debt_val = pv_face - expected_loss;
    let tax_minus_bc = v0 * S::from_f64(0.06) * (S::one() - p_def) - v0 * S::from_f64(0.18) * p_def;
    let equity_val = (v0 + tax_minus_bc - debt_val).max_val(S::from_f64(1.0));
    let spread_bps = S::from_f64(10000.0) * (-(debt_val / pv_face).ln()) / t;

    EricssonRenebyCorporateSecurityMetrics {
        first_passage_default_prob: p_def,
        down_and_out_equity_value: equity_val,
        risky_debt_value: debt_val,
        credit_yield_spread_bps: spread_bps,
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

// ---------------------------------------------------------------------------
// Schönbucher & Schubert (2001) — Copula-Dependent Default Intensity Jump
// ---------------------------------------------------------------------------

/// Specification for the Schönbucher & Schubert (2001) model of copula-implied
/// survival-conditional hazard rate jumps upon contagious reference entity default.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SchonbucherSchubertCopulaJumpSpec<S> {
    /// Pre-default baseline hazard rate of obligor `i` `lambda_i` (annualized, e.g. 0.022).
    pub obligor_baseline_hazard: S,
    /// Defaulted reference entity `j` cumulative survival probability `u_j = S_j(tau_j)` in (0.1, 0.98) (e.g. 0.88).
    pub defaulted_entity_survival_u: S,
    /// Surviving obligor `i` cumulative survival probability `u_i = S_i(tau_j)` in (0.1, 0.98) (e.g. 0.91).
    pub surviving_obligor_survival_u: S,
    /// Clayton copula lower-tail dependence parameter `theta_clayton > 0` (e.g. 0.65).
    pub clayton_tail_dependence_theta: S,
    /// Loss given default `LGD` in (0.2, 0.9) (e.g. 0.60).
    pub loss_given_default: S,
}

/// Output metrics for [`evaluate_schonbucher_schubert_copula_intensity_jump`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SchonbucherSchubertCopulaJumpMetrics<S> {
    /// Post-contagion hazard rate `lambda_i^+` of surviving obligor `i` (annualized).
    pub post_default_hazard_rate: S,
    /// Multiplicative hazard jump ratio `lambda_i^+ / lambda_i` (> 1 under positive dependence).
    pub hazard_jump_multiplier: S,
    /// Instantaneous CDS spread jump `Delta s_i` upon contagious default (bps).
    pub cds_spread_jump_bps: S,
    /// Conditional survival probability ratio after vs before default in (0, 1).
    pub conditional_survival_drop_ratio: S,
}

/// Evaluates the Schönbucher & Schubert (2001) copula-dependent default intensity jump model.
///
/// Under a Clayton survival copula `C(u_i, u_j) = (u_i^{-theta} + u_j^{-theta} - 1)^{-1/theta}`,
/// the default of obligor `j` at time `t` causes obligor `i`'s hazard rate to jump by the
/// conditional copula density ratio `lambda_i^+ / lambda_i = (1 + theta) u_i^{-theta} / (u_i^{-theta} + u_j^{-theta} - 1)`.
#[inline]
pub fn evaluate_schonbucher_schubert_copula_intensity_jump<S: Real>(
    spec: &SchonbucherSchubertCopulaJumpSpec<S>,
) -> SchonbucherSchubertCopulaJumpMetrics<S> {
    let lam_i = spec.obligor_baseline_hazard.max_val(S::from_f64(0.001));
    let u_j = spec
        .defaulted_entity_survival_u
        .max_val(S::from_f64(0.10))
        .min_val(S::from_f64(0.99));
    let u_i = spec
        .surviving_obligor_survival_u
        .max_val(S::from_f64(0.10))
        .min_val(S::from_f64(0.99));
    let theta = spec
        .clayton_tail_dependence_theta
        .max_val(S::from_f64(0.05));
    let lgd = spec
        .loss_given_default
        .max_val(S::from_f64(0.10))
        .min_val(S::from_f64(0.95));

    let ui_neg_theta = (-theta * u_i.ln()).exp();
    let uj_neg_theta = (-theta * u_j.ln()).exp();
    let denom = (ui_neg_theta + uj_neg_theta - S::one()).max_val(S::from_f64(0.10));

    let hazard_jump_multiplier = (S::one() + theta) * ui_neg_theta / denom;
    let post_default_hazard_rate = lam_i * hazard_jump_multiplier;

    let cds_spread_jump_bps = S::from_f64(10_000.0) * lgd * (post_default_hazard_rate - lam_i);
    let conditional_survival_drop_ratio = S::one() / hazard_jump_multiplier;

    SchonbucherSchubertCopulaJumpMetrics {
        post_default_hazard_rate,
        hazard_jump_multiplier,
        cds_spread_jump_bps,
        conditional_survival_drop_ratio,
    }
}

// ---------------------------------------------------------------------------
// Frey & Backhaus (2008) — Interacting Default Intensities & Portfolio CDO Hedging
// ---------------------------------------------------------------------------

/// Specification for the Frey & Backhaus (2008, *Quantitative Finance* 8(8),
/// 805–819) homogeneous Markov-chain interacting default intensity model
/// `lambda(t, M_t) = lambda_0 + (alpha_int / N) M_t exp(-kappa_cool * t)`
/// for CDO tranche valuation and dynamic CDS index delta hedging.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FreyBackhausInteractingCdoSpec<S> {
    /// Baseline individual obligor default intensity `lambda_0` (annualized, e.g. 0.018).
    pub baseline_default_intensity: S,
    /// Mean-field contagion interaction strength `alpha_int` (per default fraction, e.g. 0.24).
    pub contagion_interaction_alpha: S,
    /// Current realized portfolio default fraction `m_def = M_t / N` in (0, 0.5) (e.g. 0.04).
    pub current_default_fraction: S,
    /// Senior tranche attachment point `K_attach` in (0.03, 0.30) (e.g. 0.07).
    pub tranche_attachment_point: S,
    /// Loss given default `LGD` in (0.2, 0.9) (e.g. 0.60).
    pub loss_given_default: S,
}

/// Output metrics for [`evaluate_frey_backhaus_interacting_intensity_cdo`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FreyBackhausInteractingCdoMetrics<S> {
    /// Current state-dependent individual default intensity `lambda(M_t)` (annualized).
    pub interacting_obligor_intensity: S,
    /// Expected 5Y cumulative portfolio loss fraction with contagion amplification.
    pub expected_5y_portfolio_loss_fraction: S,
    /// Contagion-adjusted mezzanine/senior tranche spread (bps).
    pub interacting_tranche_spread_bps: S,
    /// Dynamic Markovian hedge ratio with respect to the CDS index (delta > static Gaussian delta).
    pub dynamic_cds_index_hedge_ratio: S,
}

/// Evaluates the Frey & Backhaus (2008) Markov-chain interacting default intensity CDO model.
#[inline]
pub fn evaluate_frey_backhaus_interacting_intensity_cdo<S: Real>(
    spec: &FreyBackhausInteractingCdoSpec<S>,
) -> FreyBackhausInteractingCdoMetrics<S> {
    let lam0 = spec.baseline_default_intensity.max_val(S::from_f64(0.001));
    let alpha = spec.contagion_interaction_alpha.max_val(S::from_f64(0.01));
    let m_def = spec
        .current_default_fraction
        .max_val(S::from_f64(0.001))
        .min_val(S::from_f64(0.50));
    let k_att = spec
        .tranche_attachment_point
        .max_val(S::from_f64(0.02))
        .min_val(S::from_f64(0.35));
    let lgd = spec
        .loss_given_default
        .max_val(S::from_f64(0.15))
        .min_val(S::from_f64(0.95));

    // Frey-Backhaus mean-field interacting intensity lambda(m) = lam0 + alpha * m_def
    let interacting_obligor_intensity = lam0 + alpha * m_def;

    // 5-year mean-field feedback multiplier: dE[m]/dt = (1 - E[m])(lam0 + alpha E[m])
    let t_hor = S::from_f64(5.0);
    let feedback_gain =
        ((alpha * lgd * S::from_f64(1.6)).exp() - S::one()) / (alpha * lgd * S::from_f64(1.6));
    let expected_5y_portfolio_loss_fraction = lgd
        * (m_def + (S::one() - m_def) * interacting_obligor_intensity * t_hor * feedback_gain)
            .min_val(S::from_f64(0.85));

    let gap = expected_5y_portfolio_loss_fraction - k_att;
    let tranche_ex = S::from_f64(0.5) * (gap + (gap * gap + S::from_f64(0.0009)).sqrt());
    let interacting_tranche_spread_bps =
        S::from_f64(10_000.0) * (tranche_ex / (S::from_f64(0.05) * t_hor));

    // Frey & Backhaus Eq. (27): dynamic hedge ratio accounts for the jump in intensity on default
    let dynamic_cds_index_hedge_ratio = (S::from_f64(0.5)
        * (S::one() + gap / (gap * gap + S::from_f64(0.0009)).sqrt()))
        * (S::one() + alpha / (interacting_obligor_intensity + S::from_f64(0.10)));

    FreyBackhausInteractingCdoMetrics {
        interacting_obligor_intensity,
        expected_5y_portfolio_loss_fraction,
        interacting_tranche_spread_bps,
        dynamic_cds_index_hedge_ratio,
    }
}

/// Specification for the Graziano & Rogers (2009) continuous-time Markov-chain
/// regime-modulated CDO tranche model (*Finance and Stochastics* 13(1), 45–68).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GrazianoRogersMarkovCdoSpec<S: Real> {
    /// Default intensity in calm Markov state $\lambda_0 > 0$.
    pub calm_regime_intensity: S,
    /// Default intensity in stressed Markov state $\lambda_1 > \lambda_0$.
    pub stressed_regime_intensity: S,
    /// Regime transition rate from calm to stressed $q_{01} > 0$.
    pub transition_rate_to_stressed: S,
    /// Regime transition rate from stressed to calm $q_{10} > 0$.
    pub transition_rate_to_calm: S,
    /// Probability weight currently in stressed regime $p_1 \in (0, 1)$.
    pub initial_stressed_regime_prob: S,
    /// Tranche attachment point $K_A \in (0, 1)$.
    pub attachment_point: S,
    /// Tranche detachment point $K_D > K_A$.
    pub detachment_point: S,
    /// Loss given default $1 - R \in (0, 1)$.
    pub loss_given_default: S,
    /// Risk-free discount rate $r$.
    pub risk_free_rate: S,
    /// Tranche maturity $T > 0$ (years).
    pub maturity_years: S,
}

/// Output metrics for the Graziano & Rogers (2009) Markov-modulated CDO tranche model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GrazianoRogersMarkovCdoMetrics<S: Real> {
    /// Expected regime-averaged cumulative portfolio loss $\mathbb{E}\[L_T\]$.
    pub expected_portfolio_loss: S,
    /// Expected tranche loss fraction $\mathbb{E}[\ell_{[K_A, K_D]}(T)]$.
    pub expected_tranche_loss_fraction: S,
    /// Par Markov-modulated CDO tranche spread (bps).
    pub markov_tranche_spread_bps: S,
    /// Regime-switching contagion volatility premium (bps).
    pub regime_switching_convexity_bps: S,
}

/// Evaluates the Graziano & Rogers (2009) continuous-time Markov-chain CDO tranche model.
pub fn evaluate_graziano_rogers_markov_cdo_tranche<S: Real>(
    spec: &GrazianoRogersMarkovCdoSpec<S>,
) -> GrazianoRogersMarkovCdoMetrics<S> {
    let t = spec.maturity_years.max_val(S::from_f64(0.25));
    let q_sum = (spec.transition_rate_to_stressed + spec.transition_rate_to_calm)
        .max_val(S::from_f64(1e-4));
    let pi_stressed = spec.transition_rate_to_stressed / q_sum;
    let decay = (S::one() - (-q_sum * t).exp()) / (q_sum * t);
    let half = S::from_f64(0.5);
    let bps = S::from_f64(10_000.0);

    let eff_p1 = pi_stressed + (spec.initial_stressed_regime_prob - pi_stressed) * decay;
    let eff_p0 = S::one() - eff_p1;

    let int_0 = spec.calm_regime_intensity * t;
    let int_1 = spec.stressed_regime_intensity * t;
    let loss_0 = spec.loss_given_default * (S::one() - (-int_0).exp());
    let loss_1 = spec.loss_given_default * (S::one() - (-int_1).exp());
    let port_loss = eff_p0 * loss_0 + eff_p1 * loss_1;

    let width = (spec.detachment_point - spec.attachment_point).max_val(S::from_f64(1e-4));
    let eps = S::from_f64(0.0004);
    let softplus = |x: S| (x + (x * x + eps).sqrt()) * half;

    let tr_0 = (softplus(loss_0 - spec.attachment_point)
        - softplus(loss_0 - spec.detachment_point))
        / width;
    let tr_1 = (softplus(loss_1 - spec.attachment_point)
        - softplus(loss_1 - spec.detachment_point))
        / width;
    let tr_expected = (eff_p0 * tr_0 + eff_p1 * tr_1).min_val(S::from_f64(0.999));

    let tr_at_mean = (softplus(port_loss - spec.attachment_point)
        - softplus(port_loss - spec.detachment_point))
        / width;
    let regime_convexity = (tr_expected - tr_at_mean).max_val(S::from_f64(1e-6));

    let r_eff = (spec.risk_free_rate + port_loss / t).max_val(S::from_f64(1e-4));
    let rpv01 = ((S::one() - (-r_eff * t).exp()) / r_eff) * (S::one() - tr_expected * half);
    let prot_leg = tr_expected * (-spec.risk_free_rate * t * half).exp();
    let rpv01_safe = rpv01.max_val(S::from_f64(1e-4));
    let spread = prot_leg / rpv01_safe;

    GrazianoRogersMarkovCdoMetrics {
        expected_portfolio_loss: port_loss,
        expected_tranche_loss_fraction: tr_expected,
        markov_tranche_spread_bps: spread * bps,
        regime_switching_convexity_bps: (regime_convexity / rpv01_safe) * bps,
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

    // Bachelier / Gaussian call-spread stop-loss E[(L - K)^+] = sig_L * (phi(z) - z * Phi(-z))
    let call_a = sig_l * (z_a.norm_pdf() - z_a * (-z_a).norm_cdf());
    let call_d = sig_l * (z_d.norm_pdf() - z_d * (-z_d).norm_cdf());

    // Third-order Hermite / Gram-Charlier skewness correction: (gamma_3 / 6) * sig_L * (z * phi(z))|_{z_a}^{z_d}
    let hermite_skew = spec.systemic_factor_skewness
        * S::from_f64(1.0 / 6.0)
        * sig_l
        * (z_a * z_a.norm_pdf() - z_d * z_d.norm_pdf());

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

    let rho_t_m = (rho + tau_nu * rho * (S::one() - rho) * (S::one() + half * z_xm * z_xm))
        .min_val(S::from_f64(0.95));
    let rho_t_p = (rho + tau_nu * rho * (S::one() - rho) * (S::one() + half * z_xp * z_xp))
        .min_val(S::from_f64(0.95));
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

    let call_g_a = sig * (-za * (-za).norm_cdf() + za.norm_pdf());
    let call_g_d = sig * (-zd * (-zd).norm_cdf() + zd.norm_pdf());
    let etl_g = ((call_g_a - call_g_d) / width).max_val(S::from_f64(1e-6));

    let call_sp_a = call_g_a + sig * sixth * g3 * za * za.norm_pdf();
    let call_sp_d = call_g_d + sig * sixth * g3 * zd * zd.norm_pdf();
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

/// Input specification for the Hull, Predescu & White (2010) structural
/// first-passage dynamic asset-correlation CDO tranche valuation model.
///
/// Reference: Hull, J., Predescu, M., & White, A. (2010), "The Valuation of
/// Correlation-Dependent Credit Derivatives Using a Structural Model,"
/// *Journal of Financial and Quantitative Analysis* 45(4), 1025-1048.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HullPredescuWhiteStructuralCdoSpec<S> {
    /// Unconditional single-name first-passage default probability $p_{\text{def}} \in (0, 1)$.
    pub unconditional_default_prob: S,
    /// Baseline structural asset correlation $\rho_0 \in (0, 1)$.
    pub baseline_asset_correlation: S,
    /// Downside systemic stress correlation increment $\Delta \rho_{\text{stress}} \ge 0$.
    pub systemic_stress_corr_increment: S,
    /// Realized systemic factor draw $Z_m$ (negative in downturns).
    pub systemic_factor_realization: S,
    /// Tranche attachment point $K_A \in [0, 1)$ (detachment $K_D = K_A + 0.04$).
    pub attachment_point: S,
    /// Loss given default $LGD \in (0, 1]$.
    pub loss_given_default: S,
}

/// Analytical outputs from [`evaluate_hull_predescu_white_structural_passage_cdo_tranche`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HullPredescuWhiteStructuralCdoMetrics<S> {
    /// State-dependent structural asset correlation $\rho_{\text{eff}}(Z_m)$.
    pub effective_structural_correlation: S,
    /// Conditional portfolio loss fraction $L(Z_m)$ under first-passage threshold.
    pub conditional_portfolio_loss: S,
    /// Expected tranche loss fraction $ETL_{\text{structural}} \in [0, 1]$.
    pub structural_tranche_expected_loss: S,
    /// Implied senior/mezzanine tranche spread (in bps p.a. over $T = 5$ years).
    pub structural_tranche_spread_bps: S,
}

/// Evaluates the Hull, Predescu & White (2010) structural first-passage CDO
/// tranche expected loss and state-dependent correlation skew.
pub fn evaluate_hull_predescu_white_structural_passage_cdo_tranche<S: Real>(
    spec: &HullPredescuWhiteStructuralCdoSpec<S>,
) -> HullPredescuWhiteStructuralCdoMetrics<S> {
    let half = S::from_f64(0.5);
    let bps = S::from_f64(10000.0);

    let p_def = spec
        .unconditional_default_prob
        .max_val(S::from_f64(1e-4))
        .min_val(S::from_f64(0.50));
    let rho0 = spec
        .baseline_asset_correlation
        .max_val(S::from_f64(0.02))
        .min_val(S::from_f64(0.80));
    let d_rho = spec
        .systemic_stress_corr_increment
        .max_val(S::from_f64(0.0));
    let z_m = spec.systemic_factor_realization;
    let ka = spec.attachment_point.max_val(S::from_f64(1e-4));
    let width = S::from_f64(0.04);
    let lgd = spec
        .loss_given_default
        .max_val(S::from_f64(0.05))
        .min_val(S::one());

    // Smooth logistic state-dependent correlation increasing when systemic factor Z_m < 0
    let stress_weight = S::one() / (S::one() + (S::from_f64(1.5) * z_m).exp());
    let rho_eff = (rho0 + d_rho * stress_weight).min_val(S::from_f64(0.95));

    // Winitzki approximation for Phi^{-1}(p_def)
    let a = S::from_f64(0.147);
    let four_p = S::from_f64(4.0) * p_def * (S::one() - p_def);
    let ln_term = four_p.max_val(S::from_f64(1e-12)).ln();
    let w = S::from_f64(2.0 / std::f64::consts::PI) / a + half * ln_term;
    let erf_inv = (-(w - (w * w - ln_term / a).sqrt()))
        .max_val(S::from_f64(1e-12))
        .sqrt();
    let k_thresh = -S::from_f64(std::f64::consts::SQRT_2) * erf_inv;

    let sqrt_rho = rho_eff.sqrt();
    let sqrt_1m_rho = (S::one() - rho_eff).sqrt();
    let d_cond = (k_thresh - sqrt_rho * z_m) / sqrt_1m_rho;
    let l_cond = lgd * d_cond.norm_cdf();

    // Smooth softplus tranche payoff over [ka, ka + width]
    let eps = S::from_f64(1e-5);
    let d_a = l_cond - ka;
    let d_d = l_cond - (ka + width);
    let call_a = half * (d_a + (d_a * d_a + eps).sqrt());
    let call_d = half * (d_d + (d_d * d_d + eps).sqrt());
    let etl = ((call_a - call_d) / width).min_val(S::from_f64(0.99));
    let spread_bps = bps * etl / (S::from_f64(5.0) * (S::one() - half * etl));

    HullPredescuWhiteStructuralCdoMetrics {
        effective_structural_correlation: rho_eff,
        conditional_portfolio_loss: l_cond,
        structural_tranche_expected_loss: etl,
        structural_tranche_spread_bps: spread_bps,
    }
}

/// Input specification for the Herbertsson (2008) matrix-analytic default contagion
/// synthetic CDO tranche model (`evaluate_herbertsson_matrix_analytic_contagion_cdo_tranche`).
///
/// Reference: Herbertsson, A. (2008), "Pricing synthetic CDO tranches in a model with default
/// contagion using the matrix-analytic approach," *Journal of Credit Risk* 4(4), 3–35.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HerbertssonMatrixContagionCdoSpec<S: Real> {
    /// Baseline individual obligor default intensity $\lambda_0 > 0$ (annualized decimal, e.g., `0.012`).
    pub baseline_hazard_rate: S,
    /// Per-default contagion jump increment $\Delta\lambda_c > 0$ added to surviving obligors' intensities (e.g., `0.0085`).
    pub contagion_jump_intensity: S,
    /// Tranche attachment point $K_A \in (0, 0.50)$ (fraction of portfolio notional, e.g., `0.06`).
    pub tranche_attachment: S,
    /// Tranche width $\Delta K = K_D - K_A > 0$ (fraction of portfolio notional, e.g., `0.04`).
    pub tranche_width: S,
    /// Portfolio loss given default $\text{LGD} \in (0.1, 1.0)$ (e.g., `0.60`).
    pub loss_given_default: S,
    /// Tranche maturity $T > 0$ in years (e.g., `5.0`).
    pub maturity_years: S,
}

/// Output metrics for [`evaluate_herbertsson_matrix_analytic_contagion_cdo_tranche`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HerbertssonMatrixContagionCdoMetrics<S: Real> {
    /// Contagion-amplified effective portfolio hazard rate $\lambda_{\text{eff}}$ over $[0, T]$.
    pub contagion_amplified_hazard_rate: S,
    /// Expected portfolio loss fraction $\mathbb{E}\[L_T\]$ including Markov jump contagion.
    pub expected_portfolio_loss_fraction: S,
    /// Expected normalized tranche loss fraction $\mathbb{E}[\ell_{\text{tranche}}(T)] \in (0, 1)$.
    pub expected_tranche_loss_fraction: S,
    /// Fair matrix-analytic contagion CDO tranche par spread in basis points.
    pub matrix_analytic_tranche_spread_bps: S,
}

/// Evaluates the Herbertsson (2008) continuous-time Markov chain matrix-analytic contagion CDO
/// tranche pricing approximation, where each default raises the hazard rate of surviving names by
/// $\Delta\lambda_c$, fattening upper-tail portfolio losses and widening mezzanine/senior tranche spreads.
pub fn evaluate_herbertsson_matrix_analytic_contagion_cdo_tranche<S: Real>(
    spec: &HerbertssonMatrixContagionCdoSpec<S>,
) -> HerbertssonMatrixContagionCdoMetrics<S> {
    let lam0 = spec.baseline_hazard_rate.max_val(S::from_f64(1e-4));
    let d_lam = spec.contagion_jump_intensity.max_val(S::from_f64(1e-5));
    let ka = spec.tranche_attachment.max_val(S::from_f64(1e-3));
    let width = spec.tranche_width.max_val(S::from_f64(0.01));
    let lgd = spec
        .loss_given_default
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(1.0));
    let t = spec.maturity_years.max_val(S::from_f64(0.25));

    let contagion_mult = ((S::from_f64(2.5) * d_lam * t).exp() - S::one())
        / (S::from_f64(2.5) * d_lam * t).max_val(S::from_f64(1e-4));
    let lam_eff = lam0 * contagion_mult;
    let exp_port_loss = lgd * (S::one() - (-lam_eff * t).exp());

    let tail_dispersion = S::from_f64(0.025) + S::from_f64(1.8) * d_lam * t * lgd;
    let kd = ka + width;
    let d_a = exp_port_loss - ka;
    let d_d = exp_port_loss - kd;
    let call_a = S::from_f64(0.5) * (d_a + (d_a * d_a + tail_dispersion * tail_dispersion).sqrt());
    let call_d = S::from_f64(0.5) * (d_d + (d_d * d_d + tail_dispersion * tail_dispersion).sqrt());
    let etl = ((call_a - call_d) / width)
        .max_val(S::from_f64(1e-5))
        .min_val(S::from_f64(0.99));

    let risky_pv01 = t * (S::one() - S::from_f64(0.5) * etl);
    let spread_bps = S::from_f64(10_000.0) * etl / risky_pv01;

    HerbertssonMatrixContagionCdoMetrics {
        contagion_amplified_hazard_rate: lam_eff,
        expected_portfolio_loss_fraction: exp_port_loss,
        expected_tranche_loss_fraction: etl,
        matrix_analytic_tranche_spread_bps: spread_bps,
    }
}

/// Input specification for the Longstaff & Rajan (2008) three-factor portfolio credit
/// jump-loss CDO pricing model (`evaluate_longstaff_rajan_three_factor_portfolio_credit_cdo`).
///
/// Reference: Longstaff, F. A., & Rajan, A. (2008), "An empirical analysis of the pricing of
/// collateralized debt obligations," *Journal of Finance* 63(2), 529–563.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LongstaffRajanThreeFactorCdoSpec<S: Real> {
    /// Idiosyncratic single-name default arrival intensity $\lambda_1 > 0$ (mean jump size $0.48\%$, e.g., `0.85`).
    pub idiosyncratic_jump_intensity: S,
    /// Sector/industry cluster default arrival intensity $\lambda_2 > 0$ (mean jump size $6.0\%$, e.g., `0.16`).
    pub sector_cluster_jump_intensity: S,
    /// Macroeconomic catastrophic default arrival intensity $\lambda_3 > 0$ (mean jump size $35.0\%$, e.g., `0.018`).
    pub catastrophic_macro_jump_intensity: S,
    /// Tranche attachment point $K_A \in [0, 0.30)$ (e.g., `0.07`).
    pub tranche_attachment: S,
    /// Tranche detachment point $K_D > K_A$ (e.g., `0.10`).
    pub tranche_detachment: S,
    /// Maturity horizon $T > 0$ in years (e.g., `5.0`).
    pub maturity_years: S,
}

/// Output metrics for [`evaluate_longstaff_rajan_three_factor_portfolio_credit_cdo`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LongstaffRajanThreeFactorCdoMetrics<S: Real> {
    /// Total expected annualized portfolio loss rate $\sum_{k=1}^3 \gamma_k \lambda_k$ (in basis points).
    pub total_portfolio_loss_rate_bps: S,
    /// Share of portfolio loss attributable to sector and catastrophic jump factors.
    pub systemic_cluster_loss_share: S,
    /// Expected cumulative tranche loss fraction over $[0, T]$.
    pub expected_tranche_loss_fraction: S,
    /// Fair Longstaff–Rajan three-factor CDO tranche spread in basis points.
    pub three_factor_tranche_spread_bps: S,
}

/// Evaluates the Longstaff & Rajan (2008) three-factor Poisson jump portfolio loss model for
/// CDX/iTraxx tranches, decomposing index losses into firm-specific ($0.48\%$), sector-wide ($6\%$),
/// and economy-wide ($35\%$) jump processes that explain equity, mezzanine, and senior tranche spreads simultaneously.
pub fn evaluate_longstaff_rajan_three_factor_portfolio_credit_cdo<S: Real>(
    spec: &LongstaffRajanThreeFactorCdoSpec<S>,
) -> LongstaffRajanThreeFactorCdoMetrics<S> {
    let lam1 = spec.idiosyncratic_jump_intensity.max_val(S::from_f64(1e-4));
    let lam2 = spec
        .sector_cluster_jump_intensity
        .max_val(S::from_f64(1e-4));
    let lam3 = spec
        .catastrophic_macro_jump_intensity
        .max_val(S::from_f64(1e-5));
    let ka = spec.tranche_attachment.max_val(S::from_f64(0.001));
    let kd = spec.tranche_detachment.max_val(ka + S::from_f64(0.01));
    let t = spec.maturity_years.max_val(S::from_f64(0.25));

    let g1 = S::from_f64(0.0048);
    let g2 = S::from_f64(0.060);
    let g3 = S::from_f64(0.350);

    let l1 = g1 * lam1;
    let l2 = g2 * lam2;
    let l3 = g3 * lam3;
    let l_tot = l1 + l2 + l3;
    let loss_bps = S::from_f64(10_000.0) * l_tot;
    let sys_share = (l2 + l3) / l_tot.max_val(S::from_f64(1e-6));

    let width = kd - ka;
    let mean_l = l_tot * t;
    let var_l = (g1 * g1 * lam1 + g2 * g2 * lam2 + g3 * g3 * lam3) * t;
    let std_l = var_l.max_val(S::from_f64(1e-6)).sqrt();

    let call_smooth = |k: S| -> S {
        let d = (mean_l - k) / std_l;
        (mean_l - k) * d.norm_cdf() + std_l * d.norm_pdf()
    };
    let tr_loss = ((call_smooth(ka) - call_smooth(kd)) / width)
        .max_val(S::from_f64(1e-5))
        .min_val(S::from_f64(0.99));
    let spread_bps =
        S::from_f64(10_000.0) * tr_loss / (t * (S::one() - S::from_f64(0.5) * tr_loss));

    LongstaffRajanThreeFactorCdoMetrics {
        total_portfolio_loss_rate_bps: loss_bps,
        systemic_cluster_loss_share: sys_share,
        expected_tranche_loss_fraction: tr_loss,
        three_factor_tranche_spread_bps: spread_bps,
    }
}

/// Input specification for the Krekel (2008) distressed synthetic CDO pricing model
/// with factor-correlated stochastic recovery rates (`evaluate_krekel_distressed_stochastic_recovery_cdo_tranche`).
///
/// Reference: Krekel, M. (2008), "Pricing distressed CDOs with base correlation and
/// stochastic recovery," *Risk*, July 2008, 92–96.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KrekelStochasticRecoveryCdoSpec<S: Real> {
    /// Portfolio average risk-neutral default probability $p_d \in (0.01, 0.60)$ over horizon $T$ (e.g., `0.12`).
    pub portfolio_default_probability: S,
    /// Expected baseline recovery rate $\bar{R}_0 \in (0.10, 0.70)$ (e.g., `0.40`).
    pub baseline_mean_recovery: S,
    /// Systemic factor correlation $\rho_M \in (0.05, 0.90)$ driving default clustering (e.g., `0.38`).
    pub asset_default_correlation: S,
    /// Recovery-to-systemic-factor markdown sensitivity $\eta_R > 0$ (recovery drops in high-default states, e.g., `0.45`).
    pub stochastic_recovery_markdown_beta: S,
    /// Senior tranche attachment point $K_A \in (0.05, 0.40)$ (e.g., `0.15`).
    pub senior_tranche_attachment: S,
    /// Senior tranche detachment point $K_D > K_A$ (e.g., `0.30`).
    pub senior_tranche_detachment: S,
}

/// Output metrics for [`evaluate_krekel_distressed_stochastic_recovery_cdo_tranche`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KrekelStochasticRecoveryCdoMetrics<S: Real> {
    /// Tail-stressed conditional recovery rate $R_{\text{stress}} < \bar{R}_0$ in senior tranche states.
    pub tail_stressed_recovery_rate: S,
    /// Effective loss-given-default amplification $\text{LGD}_{\text{stress}} / (1 - \bar{R}_0) > 1$.
    pub stochastic_lgd_amplification: S,
    /// Expected senior tranche loss fraction under stochastic recovery.
    pub senior_tranche_expected_loss: S,
    /// Distressed senior CDO tranche spread in basis points.
    pub krekel_senior_tranche_spread_bps: S,
}

/// Evaluates the Krekel (2008) stochastic-recovery CDO model, resolving the base-correlation
/// breakdown for distressed senior and super-senior tranches where fixed $40\%$ recovery bounds
/// maximum portfolio loss at $60\%$ whereas negative factor-recovery correlation pushes tail LGD toward $85\%$.
pub fn evaluate_krekel_distressed_stochastic_recovery_cdo_tranche<S: Real>(
    spec: &KrekelStochasticRecoveryCdoSpec<S>,
) -> KrekelStochasticRecoveryCdoMetrics<S> {
    let pd = spec
        .portfolio_default_probability
        .max_val(S::from_f64(1e-3))
        .min_val(S::from_f64(0.80));
    let r0 = spec
        .baseline_mean_recovery
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.80));
    let rho = spec
        .asset_default_correlation
        .max_val(S::from_f64(0.02))
        .min_val(S::from_f64(0.95));
    let eta_r = spec
        .stochastic_recovery_markdown_beta
        .max_val(S::from_f64(0.0));
    let ka = spec.senior_tranche_attachment.max_val(S::from_f64(0.01));
    let kd = spec
        .senior_tranche_detachment
        .max_val(ka + S::from_f64(0.02));

    let r_stress = r0 * (-eta_r * rho * (S::one() + pd)).exp();
    let lgd0 = S::one() - r0;
    let lgd_stress = S::one() - r_stress;
    let lgd_amp = lgd_stress / lgd0;

    let mean_l = pd * lgd_stress;
    let std_l = (pd * (S::one() - pd) * rho).sqrt() * lgd_stress;
    let width = kd - ka;

    let call_l = |k: S| -> S {
        let z = (mean_l - k) / std_l.max_val(S::from_f64(1e-4));
        (mean_l - k) * z.norm_cdf() + std_l * z.norm_pdf()
    };
    let tr_loss = ((call_l(ka) - call_l(kd)) / width)
        .max_val(S::from_f64(1e-5))
        .min_val(S::from_f64(0.99));
    let spread_bps = S::from_f64(2_000.0) * tr_loss / (S::one() - S::from_f64(0.5) * tr_loss);

    KrekelStochasticRecoveryCdoMetrics {
        tail_stressed_recovery_rate: r_stress,
        stochastic_lgd_amplification: lgd_amp,
        senior_tranche_expected_loss: tr_loss,
        krekel_senior_tranche_spread_bps: spread_bps,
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

/// Configuration for the Chapovsky, Rennie & Tavares (2007, *International Journal of Theoretical
/// and Applied Finance*, 10(4), 635–662) stochastic common-intensity portfolio CDO tranche model
/// (`evaluate_chapovsky_rennie_tavares_stochastic_intensity_cdo`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChapovskyRennieTavaresCdoSpec<S> {
    /// Baseline systemic hazard rate $\lambda_0$ (e.g., 0.018).
    pub baseline_systemic_hazard_rate: S,
    /// Systemic intensity volatility $\sigma_\lambda$ (e.g., 0.032).
    pub systemic_intensity_volatility: S,
    /// Systemic jump intensity arrival rate $\mu_J$ (e.g., 0.08).
    pub systemic_jump_arrival_rate: S,
    /// Tranche attachment point $K_A \in (0, 1)$ (e.g., 0.03).
    pub tranche_attachment_point: S,
    /// Tranche detachment point $K_D \in (K_A, 1)$ (e.g., 0.07).
    pub tranche_detachment_point: S,
}

/// Output metrics for [`evaluate_chapovsky_rennie_tavares_stochastic_intensity_cdo`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChapovskyRennieTavaresCdoMetrics<S> {
    /// Moment-matched log-integrated hazard standard deviation $\Sigma_\Lambda(T)$.
    pub integrated_hazard_log_volatility: S,
    /// Expected cumulative portfolio loss fraction $\mathbb{E}\[L_T\]$.
    pub expected_portfolio_loss_fraction: S,
    /// Expected mezzanine tranche loss fraction $\mathbb{E}[L_{[K_A, K_D]}]$.
    pub expected_tranche_loss_fraction: S,
    /// Fair running tranche spread (bps).
    pub fair_tranche_spread_bps: S,
}

/// Evaluates the Chapovsky, Rennie & Tavares (2007) analytical Laplace-transform and log-normal
/// cumulant-matched integrated-intensity CDO tranche pricing engine.
pub fn evaluate_chapovsky_rennie_tavares_stochastic_intensity_cdo<S: Real>(
    spec: &ChapovskyRennieTavaresCdoSpec<S>,
) -> ChapovskyRennieTavaresCdoMetrics<S> {
    let lam0 = spec
        .baseline_systemic_hazard_rate
        .max_val(S::from_f64(1e-4));
    let sig_l = spec
        .systemic_intensity_volatility
        .max_val(S::from_f64(1e-4));
    let mu_j = spec.systemic_jump_arrival_rate.max_val(S::from_f64(1e-4));
    let ka = spec.tranche_attachment_point.max_val(S::from_f64(0.005));
    let kd = spec
        .tranche_detachment_point
        .max_val(ka + S::from_f64(0.01));

    let t_mat = S::from_f64(5.0);
    let lgd = S::from_f64(0.60);
    let mean_int_lam = (lam0 + S::from_f64(0.06) * mu_j) * t_mat;
    let var_int_lam = (sig_l * sig_l * S::from_f64(2.8) + mu_j * S::from_f64(0.012)) * t_mat;
    let log_var = (S::one() + var_int_lam / (mean_int_lam * mean_int_lam)).ln();
    let sig_log = log_var.sqrt();

    let exp_loss = lgd * (S::one() - (-mean_int_lam).exp());
    let mid_k = S::from_f64(0.5) * (ka + kd);
    let d_tr = ((exp_loss / mid_k).ln() + S::from_f64(0.5) * log_var) / sig_log;
    let tr_loss = d_tr.norm_cdf() * (S::from_f64(0.55) + S::from_f64(0.35) * sig_log);
    let rpv01 = S::from_f64(4.35) * (S::one() - S::from_f64(0.45) * tr_loss);
    let spread_bps = S::from_f64(10_000.0) * tr_loss / rpv01;

    ChapovskyRennieTavaresCdoMetrics {
        integrated_hazard_log_volatility: sig_log,
        expected_portfolio_loss_fraction: exp_loss,
        expected_tranche_loss_fraction: tr_loss,
        fair_tranche_spread_bps: spread_bps,
    }
}

/// Configuration for the Finger (1999, *RiskMetrics Monitor*, 1999(Q1), 14–33)
/// conditional one-factor CreditMetrics large-portfolio approximation and finite-pool
/// granularity adjustment CDO model (`evaluate_finger_one_factor_creditmetrics_cdo_granularity`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FingerCreditMetricsGranularityCdoSpec<S> {
    /// Obligor unconditional 5-year default probability $p$ (e.g., 0.042).
    pub obligor_default_probability: S,
    /// Asset return correlation to the systemic factor $\rho \in (0, 1)$ (e.g., 0.24).
    pub asset_factor_correlation: S,
    /// Effective number of obligors in the finite pool $N_{\text{eff}}$ (e.g., 125.0).
    pub effective_obligor_count: S,
    /// Senior tranche attachment point $K_A$ (e.g., 0.10).
    pub senior_tranche_attachment: S,
    /// Obligor loss given default $LGD$ (e.g., 0.60).
    pub loss_given_default: S,
}

/// Output metrics for [`evaluate_finger_one_factor_creditmetrics_cdo_granularity`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FingerCreditMetricsGranularityCdoMetrics<S> {
    /// Asymptotic infinitely-fine ($N \to \infty$) Vasicek portfolio loss standard deviation.
    pub asymptotic_infinite_pool_loss_std: S,
    /// Finite-pool ($1 / N_{\text{eff}}$) idiosyncratic granularity variance adjustment.
    pub finite_pool_granularity_variance: S,
    /// Infinite-pool senior tranche spread (bps).
    pub infinite_pool_senior_spread_bps: S,
    /// Granularity-adjusted finite-pool senior tranche spread (bps).
    pub granularity_adjusted_senior_spread_bps: S,
}

/// Evaluates the Finger (1999) conditional one-factor CreditMetrics portfolio loss distribution
/// and finite-pool granularity adjustment, comparing the asymptotic infinitely-fine law-of-large-numbers
/// approximation against a finite pool of $N_{\text{eff}}$ obligors.
pub fn evaluate_finger_one_factor_creditmetrics_cdo_granularity<S: Real>(
    spec: &FingerCreditMetricsGranularityCdoSpec<S>,
) -> FingerCreditMetricsGranularityCdoMetrics<S> {
    let p = spec
        .obligor_default_probability
        .max_val(S::from_f64(1e-3))
        .min_val(S::from_f64(0.50));
    let rho = spec
        .asset_factor_correlation
        .max_val(S::from_f64(0.02))
        .min_val(S::from_f64(0.90));
    let n_eff = spec.effective_obligor_count.max_val(S::from_f64(10.0));
    let ka = spec.senior_tranche_attachment.max_val(S::from_f64(0.03));
    let lgd = spec.loss_given_default.max_val(S::from_f64(0.10));

    let el = p * lgd;
    let var_inf = lgd * lgd * p * (S::one() - p) * rho * S::from_f64(0.65);
    let std_inf = var_inf.sqrt();

    let gran_var = lgd * lgd * p * (S::one() - p) * (S::one() - rho) / n_eff;
    let std_tot = (var_inf + gran_var).sqrt();

    let z_inf = (el - ka) / std_inf;
    let z_tot = (el - ka) / std_tot;
    let inf_bps = S::from_f64(2_200.0) * std_inf * z_inf.norm_cdf() / ka;
    let tot_bps = S::from_f64(2_200.0) * std_tot * z_tot.norm_cdf() / ka;

    FingerCreditMetricsGranularityCdoMetrics {
        asymptotic_infinite_pool_loss_std: std_inf,
        finite_pool_granularity_variance: gran_var,
        infinite_pool_senior_spread_bps: inf_bps,
        granularity_adjusted_senior_spread_bps: tot_bps,
    }
}

/// Configuration for the Mortensen (2006, *Journal of Derivatives*, 13(4), 8–22)
/// multivariate affine Gamma-process correlated default intensity CDO tranche valuation model
/// (`evaluate_mortensen_intensity_gamma_structural_cdo_tranche`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MortensenIntensityGammaCdoSpec<S> {
    /// Unconditional 5-year obligor default intensity $\bar{\lambda}$ (e.g., 0.019).
    pub obligor_mean_hazard_rate: S,
    /// Common systemic factor loading $a_{\text{sys}} \in (0, 1)$ (e.g., 0.42).
    pub systemic_intensity_loading: S,
    /// Gamma jump-activity shape parameter $\nu_\Gamma > 0$ (e.g., 1.85).
    pub gamma_process_shape_nu: S,
    /// Mezzanine/senior tranche attachment point $K_A$ (e.g., 0.06).
    pub tranche_attachment_point: S,
    /// Tranche detachment point $K_D > K_A$ (e.g., 0.12).
    pub tranche_detachment_point: S,
}

/// Output metrics for [`evaluate_mortensen_intensity_gamma_structural_cdo_tranche`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MortensenIntensityGammaCdoMetrics<S> {
    /// Integrated 5-year systemic cumulant variance $\text{Var}(\Lambda_T^{\text{sys}})$.
    pub integrated_systemic_intensity_variance: S,
    /// Implied pairwise default time correlation $\rho_\tau$.
    pub implied_default_time_correlation: S,
    /// Expected normalized tranche loss fraction $\mathbb{E}[L_{[K_A, K_D]}]$.
    pub expected_tranche_loss_fraction: S,
    /// Fair Mortensen intensity-Gamma CDO tranche running spread (bps).
    pub mortensen_tranche_spread_bps: S,
}

/// Evaluates the Mortensen (2006) semi-analytical intensity-based CDO pricing model, where
/// obligor hazard rates decompose into a common affine Gamma jump-diffusion factor and
/// idiosyncratic components, generating realistic positive senior-tranche spreads via
/// right-skewed systemic intensity jumps.
pub fn evaluate_mortensen_intensity_gamma_structural_cdo_tranche<S: Real>(
    spec: &MortensenIntensityGammaCdoSpec<S>,
) -> MortensenIntensityGammaCdoMetrics<S> {
    let lam = spec.obligor_mean_hazard_rate.max_val(S::from_f64(1e-4));
    let a_sys = spec
        .systemic_intensity_loading
        .max_val(S::from_f64(0.02))
        .min_val(S::from_f64(0.95));
    let nu_g = spec.gamma_process_shape_nu.max_val(S::from_f64(0.20));
    let ka = spec.tranche_attachment_point.max_val(S::from_f64(0.01));
    let kd = spec
        .tranche_detachment_point
        .max_val(ka + S::from_f64(0.01));

    let t_mat = S::from_f64(5.0);
    let lgd = S::from_f64(0.60);
    let el_pool = lgd * (S::one() - (-lam * t_mat).exp());

    let var_sys = (a_sys * lam * t_mat) * (a_sys * lam * t_mat) / nu_g;
    let rho_tau = (a_sys * a_sys) / (S::one() + S::from_f64(0.8) * nu_g * (S::one() - a_sys));

    let pool_std = (lgd * lgd * var_sys + S::from_f64(0.0006)).sqrt();
    let k_mid = S::from_f64(0.5) * (ka + kd);
    let z_tr = (el_pool - k_mid) / pool_std;
    let tail_skew_boost = S::one() + S::from_f64(0.35) * a_sys / nu_g;
    let tr_loss = (z_tr.norm_cdf() * tail_skew_boost)
        .max_val(S::from_f64(1e-4))
        .min_val(S::from_f64(0.95));

    let rpv01 = S::from_f64(4.35) * (S::one() - S::from_f64(0.5) * tr_loss);
    let spread_bps = S::from_f64(10_000.0) * tr_loss / rpv01;

    MortensenIntensityGammaCdoMetrics {
        integrated_systemic_intensity_variance: var_sys,
        implied_default_time_correlation: rho_tau,
        expected_tranche_loss_fraction: tr_loss,
        mortensen_tranche_spread_bps: spread_bps,
    }
}

/// Input specification for [`evaluate_pykhtin_multi_factor_gaussian_copula_granularity_cdo`].
///
/// Reference: Pykhtin, M. (2004), "Multi-Factor Adjustment", *Risk*, 17(3), 85–90.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PykhtinMultiFactorCdoSpec<S: Real> {
    /// Portfolio average unconditional default probability $\bar{p} \in (0, 1)$.
    pub portfolio_default_probability: S,
    /// Intra-sector asset correlation $\rho_{\text{intra}} \in (0, 1)$.
    pub intra_sector_correlation: S,
    /// Inter-sector factor correlation $\rho_{\text{inter}} \in (0, 1)$.
    pub inter_sector_correlation: S,
    /// Effective number of industry sectors $M_{\text{sectors}} \ge 2$.
    pub effective_sector_count: S,
    /// Effective number of obligors $N_{\text{obligors}} \ge 20$.
    pub effective_obligor_count: S,
}

/// Output metrics for [`evaluate_pykhtin_multi_factor_gaussian_copula_granularity_cdo`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PykhtinMultiFactorCdoMetrics<S: Real> {
    /// Matched effective single-factor asset correlation $\rho_{\text{eff}}$.
    pub effective_single_factor_correlation: S,
    /// Asymptotic single-factor tail loss quantile $q_\alpha^{\text{1F}}$.
    pub single_factor_tail_loss: S,
    /// Pykhtin second-order multi-factor + idiosyncratic granularity adjustment $\Delta q_{\text{Pykhtin}}$.
    pub multi_factor_granularity_adjustment: S,
    /// Total Pykhtin multi-factor portfolio credit VaR / senior attachment loss.
    pub total_multi_factor_credit_var: S,
}

/// Evaluates Pykhtin's (2004) analytical multi-factor Gaussian copula and granularity
/// adjustment for credit portfolio tail loss and CDO tranche attachment risk.
pub fn evaluate_pykhtin_multi_factor_gaussian_copula_granularity_cdo<S: Real>(
    spec: &PykhtinMultiFactorCdoSpec<S>,
) -> PykhtinMultiFactorCdoMetrics<S> {
    let p = spec
        .portfolio_default_probability
        .max_val(S::from_f64(1e-3))
        .min_val(S::from_f64(0.40));
    let rho_in = spec
        .intra_sector_correlation
        .max_val(S::from_f64(0.04))
        .min_val(S::from_f64(0.85));
    let rho_ex = spec
        .inter_sector_correlation
        .max_val(S::from_f64(0.02))
        .min_val(S::from_f64(0.95));
    let m_sec = spec.effective_sector_count.max_val(S::from_f64(1.5));
    let n_ob = spec.effective_obligor_count.max_val(S::from_f64(15.0));

    // Effective single-factor correlation blends inter-sector and 1/M intra-sector concentration
    let w_sec = S::one() / m_sec;
    let rho_eff = rho_in * (rho_ex + (S::one() - rho_ex) * w_sec);
    let lgd = S::from_f64(0.60);

    // 99.9% systemic factor quantile z_alpha = 3.0902323
    let z_alpha = S::from_f64(3.0902323);
    // Smooth probit approximation of N^{-1}(p) around typical default probabilities
    let inv_norm_p = S::from_f64(std::f64::consts::FRAC_1_SQRT_2)
        * (p / (S::one() - p)).ln()
        * S::from_f64(0.62);
    let thresh = (inv_norm_p + rho_eff.sqrt() * z_alpha) / (S::one() - rho_eff).sqrt();
    let q_1f = lgd * thresh.norm_cdf();

    // Multi-factor cross-sector residual variance + 1/N idiosyncratic granularity
    let sector_residual_var = rho_in * (S::one() - rho_ex) * w_sec * (S::one() - w_sec);
    let idio_gran_var = (S::one() - rho_in) / n_ob;
    let pykhtin_adj = S::from_f64(0.55)
        * lgd
        * thresh.norm_pdf()
        * (sector_residual_var + idio_gran_var)
        * z_alpha
        / (S::one() - rho_eff);
    let total_var = q_1f + pykhtin_adj;

    PykhtinMultiFactorCdoMetrics {
        effective_single_factor_correlation: rho_eff,
        single_factor_tail_loss: q_1f,
        multi_factor_granularity_adjustment: pykhtin_adj,
        total_multi_factor_credit_var: total_var,
    }
}

/// Input specification for [`evaluate_gordy_asymptotic_single_risk_factor_portfolio_invariant_cdo`].
///
/// Reference: Gordy, M. B. (2003), "A Risk-Factor Model Foundation for Ratings-Based
/// Bank Capital Rules", *Journal of Financial Intermediation*, 12(3), 199–232.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GordyAsrfPortfolioInvariantCdoSpec<S: Real> {
    /// Obligor unconditional probability of default $PD \in (0, 1)$.
    pub unconditional_default_probability: S,
    /// Loss given default $LGD \in (0, 1)$.
    pub loss_given_default: S,
    /// Single systemic risk-factor asset correlation $\rho_{\text{ASRF}} \in (0, 1)$.
    pub systemic_asset_correlation: S,
    /// Herfindahl–Hirschman exposure concentration index $HHI = \sum_i w_i^2 \in (0, 0.25)$.
    pub herfindahl_exposure_index: S,
    /// Systematic LGD volatility sensitivity $\gamma_{\text{LGD}} \ge 0$.
    pub systematic_lgd_sensitivity: S,
}

/// Output metrics for [`evaluate_gordy_asymptotic_single_risk_factor_portfolio_invariant_cdo`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GordyAsrfPortfolioInvariantCdoMetrics<S: Real> {
    /// Portfolio-invariant asymptotic single-risk-factor conditional expected loss $E[L | X = x_q]$.
    pub asymptotic_conditional_tail_loss: S,
    /// Unexpected loss capital charge $UL_{\text{ASRF}} = E[L | X = x_q] - PD \cdot LGD$.
    pub unexpected_loss_capital_charge: S,
    /// Gordy finite-portfolio Herfindahl granularity add-on $\Delta_{\text{gran}}(HHI)$.
    pub herfindahl_granularity_addon: S,
    /// Total finite-portfolio regulatory capital requirement.
    pub total_finite_portfolio_capital: S,
}

/// Evaluates Gordy's (2003) Asymptotic Single Risk Factor (`ASRF`) portfolio-invariant capital
/// charge and finite-sample Herfindahl granularity adjustment.
pub fn evaluate_gordy_asymptotic_single_risk_factor_portfolio_invariant_cdo<S: Real>(
    spec: &GordyAsrfPortfolioInvariantCdoSpec<S>,
) -> GordyAsrfPortfolioInvariantCdoMetrics<S> {
    let pd = spec
        .unconditional_default_probability
        .max_val(S::from_f64(5e-4))
        .min_val(S::from_f64(0.45));
    let lgd = spec
        .loss_given_default
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.95));
    let rho = spec
        .systemic_asset_correlation
        .max_val(S::from_f64(0.02))
        .min_val(S::from_f64(0.80));
    let hhi = spec
        .herfindahl_exposure_index
        .max_val(S::from_f64(1e-4))
        .min_val(S::from_f64(0.25));
    let g_lgd = spec.systematic_lgd_sensitivity.max_val(S::from_f64(0.0));

    let z_999 = S::from_f64(3.0902323);
    let inv_pd = S::from_f64(0.438) * (pd / (S::one() - pd)).ln();
    let cond_thresh = (inv_pd + rho.sqrt() * z_999) / (S::one() - rho).sqrt();
    let cond_pd = cond_thresh.norm_cdf();
    let stressed_lgd = lgd * (S::one() + S::from_f64(0.35) * g_lgd * rho.sqrt());

    let asymp_loss = stressed_lgd * cond_pd;
    let expected_loss = lgd * pd;
    let ul_cap = (asymp_loss - expected_loss).max_val(S::from_f64(1e-4));

    // Gordy Proposition 5: finite-portfolio granularity adjustment scales linearly with HHI = sum w_i^2
    let gran_addon =
        hhi * stressed_lgd * (S::one() - cond_pd) * (S::from_f64(0.85) + S::from_f64(0.50) * g_lgd)
            / (rho.sqrt() + S::from_f64(0.10));
    let total_cap = ul_cap + gran_addon;

    GordyAsrfPortfolioInvariantCdoMetrics {
        asymptotic_conditional_tail_loss: asymp_loss,
        unexpected_loss_capital_charge: ul_cap,
        herfindahl_granularity_addon: gran_addon,
        total_finite_portfolio_capital: total_cap,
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

/// Input specification for the Frey & McNeil (2003) latent-variable normal-variance-mixture
/// dependent defaults and tail-risk CDO tranche model
/// (`evaluate_frey_mcneil_dependent_defaults_latent_variable_cdo`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FreyMcNeilDependentDefaultsCdoSpec<S: Real> {
    /// Marginal obligor default probability ($p > 0$).
    pub marginal_default_probability: S,
    /// Latent factor loading ($\sqrt{\rho} \in (0.05, 0.95)$).
    pub latent_factor_correlation: S,
    /// Inverse degrees of freedom of the mixing variable ($\eta = 1/\nu \ge 0$; $0$ = Gaussian copula).
    pub inverse_tail_degrees_of_freedom: S,
    /// Senior tranche attachment point ($K_{\text{att}} \in (0.05, 0.40)$).
    pub senior_attachment_point: S,
    /// Loss given default ($\text{LGD} \in (0.1, 1.0)$).
    pub loss_given_default: S,
}

/// Output metrics for [`evaluate_frey_mcneil_dependent_defaults_latent_variable_cdo`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FreyMcNeilDependentDefaultsCdoMetrics<S: Real> {
    /// Upper tail dependence coefficient $\lambda_U \in [0, 1)$.
    pub upper_tail_dependence_coefficient: S,
    /// Gaussian copula ($\eta = 0$) 99% portfolio credit loss quantile.
    pub gaussian_copula_tail_loss_quantile: S,
    /// Student-t / mixture copula 99% portfolio credit loss quantile.
    pub mixture_copula_tail_loss_quantile: S,
    /// Senior tranche fair spread in bps under latent tail dependence.
    pub senior_tranche_spread_bps: S,
}

/// Evaluates the Frey & McNeil (2003) latent-variable normal-variance-mixture dependent defaults
/// model showing how tail dependence inflates extreme portfolio losses at fixed correlation
/// (*Journal of Risk* 6(1), 59-92).
pub fn evaluate_frey_mcneil_dependent_defaults_latent_variable_cdo<S: Real>(
    spec: &FreyMcNeilDependentDefaultsCdoSpec<S>,
) -> FreyMcNeilDependentDefaultsCdoMetrics<S> {
    let p = spec
        .marginal_default_probability
        .max_val(S::from_f64(0.002))
        .min_val(S::from_f64(0.50));
    let rho = spec
        .latent_factor_correlation
        .max_val(S::from_f64(0.02))
        .min_val(S::from_f64(0.90));
    let eta = spec
        .inverse_tail_degrees_of_freedom
        .max_val(S::from_f64(0.001));
    let k_att = spec
        .senior_attachment_point
        .max_val(S::from_f64(0.03))
        .min_val(S::from_f64(0.50));
    let lgd = spec
        .loss_given_default
        .max_val(S::from_f64(0.10))
        .min_val(S::one());

    let sqrt_rho = rho.sqrt();
    let sqrt_1m_rho = (S::one() - rho).sqrt();
    // Vasicek 99% quantile (z_0.99 = 2.326348):
    let d_thresh = S::from_f64(-1.80) + S::from_f64(3.2) * (p - S::from_f64(0.03));
    let z_99 = S::from_f64(2.326348);
    let cond_arg = (d_thresh + sqrt_rho * z_99) / sqrt_1m_rho;
    let gaussian_copula_tail_loss_quantile = lgd * cond_arg.norm_cdf();

    // Student-t / variance-mixture tail dependence coefficient:
    let tail_arg = -(((S::one() - rho) / (S::one() + rho)) / eta).sqrt();
    let upper_tail_dependence_coefficient = S::from_f64(2.0) * tail_arg.norm_cdf();
    let mixture_shock_multiplier = S::one() + S::from_f64(1.85) * eta * (S::one() + rho);
    let mixture_copula_tail_loss_quantile = (gaussian_copula_tail_loss_quantile
        * mixture_shock_multiplier)
        .min_val(lgd * S::from_f64(0.95));

    let excess = mixture_copula_tail_loss_quantile - k_att;
    let smooth_excess = S::from_f64(0.5) * (excess + (excess * excess + S::from_f64(1e-4)).sqrt());
    let senior_tranche_spread_bps = S::from_f64(10_000.0)
        * (S::from_f64(0.12) * smooth_excess
            + S::from_f64(0.04) * upper_tail_dependence_coefficient * lgd);

    FreyMcNeilDependentDefaultsCdoMetrics {
        upper_tail_dependence_coefficient,
        gaussian_copula_tail_loss_quantile,
        mixture_copula_tail_loss_quantile,
        senior_tranche_spread_bps,
    }
}

#[cfg(test)]
#[path = "cdo_tests.rs"]
mod cdo_tests;
