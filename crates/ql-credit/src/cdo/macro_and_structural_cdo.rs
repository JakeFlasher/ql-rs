//! Macroeconomic regime-switching, credit risk-premia, catastrophe tranche,
//! structural barrier/first-passage, and ASRF/IRB granularity CDO models.

use ql_ad::Real;
use ql_instruments::single_barrier_probabilities;
use ql_math::{
    bivariate_normal_cdf, inv_norm_cdf, norm_cdf, norm_pdf, normal_mills_ratio_ad,
    normal_mills_tail_slope,
};

fn conditional_threshold<T: Real>(p: T, rho: T, stress: T) -> T {
    (inv_norm_cdf(p) + rho.sqrt() * stress) / (T::one() - rho).sqrt()
}

// Mehler expansion of Φ₂(x,x;ρ) − Φ(x)² near independence.
// Retain three small powers after differentiating in correlation.
fn local_default_covariance<T: Real>(x: T, rho: T) -> Option<T> {
    if rho.val().abs() * (1. + x.val().powi(2)) >= 1e-5 || !x.val().is_finite() {
        return None;
    }
    let (mut h0, mut h1) = (T::one(), x);
    let (mut power, mut sum) = (rho, rho);
    for k in 1..=T::derivative_order() + 2 {
        power *= rho / (k + 1) as f64;
        sum += power * h1 * h1;
        (h0, h1) = (h1, x * h1 - h0 * k as f64);
    }
    let phi = norm_pdf(x);
    Some(sum * phi * phi)
}

#[derive(Clone, Copy)]
struct SectorRisk<T> {
    share: T,
    sector_variance: T,
    name_variance: T,
}

// After t = sqrt((1-r)/(1+r)) in Plackett’s formula, the covariance
// and its threshold derivative combine into one smooth integral.
// Divide the interval geometrically to resolve the Gaussian tail.
fn sector_correction<T: Real>(x: T, scale: T, residual: T, gap: T) -> T {
    let (minus, plus) = if residual.val() < 0. {
        (T::one() - residual, gap)
    } else {
        (gap, T::one() + residual)
    };
    let k = (minus / plus).sqrt();
    if !x.val().is_finite() || !k.val().is_finite() {
        return T::from_f64(f64::NAN);
    }
    let width = residual * 2. / plus / (T::one() + k); // 1-k near independence
    let args = [x, scale, k, width];
    if !args.iter().any(|a| a.shares_recorded_node(a)) || T::derivative_order() > 2 {
        return integrate_sector(args);
    }
    // Record a single local jet instead of tracing each quadrature node.
    let (value, g, h) = if T::needs_second_order() {
        let v = integrate_sector(std::array::from_fn(|i| {
            ql_ad::Dual2::<4>::variable(args[i].val(), i)
        }));
        (v.val, v.d1, v.d2)
    } else {
        let v = integrate_sector(std::array::from_fn(|i| {
            ql_ad::Dual::<4>::variable(args[i].val(), i)
        }));
        (v.val, v.d, [[0.; 4]; 4])
    };
    T::lift_jet2_fn(
        &args,
        value,
        |i| ql_ad::ScaledJetCoeff::from_f64(g[i]),
        |i, j| ql_ad::ScaledJetCoeff::from_f64(h[i][j]),
    )
}

fn integrate_sector<T: Real>([x, scale, k, width]: [T; 4]) -> T {
    let panel = |left: T, width: T| {
        let mut sum = T::zero();
        let n = if width.val().abs() * (1. + x.val().abs()) < 0.3 {
            8
        } else {
            16
        };
        for (u, w) in ql_math::quadrature::gauss_legendre(n).unit_interval() {
            let t = left + width * u;
            sum += (scale + x * t * t) / (t * t + 1.) * norm_pdf(x * t) * w;
        }
        width * sum
    };
    let mut step = 1. / x.val().abs().max(1.);
    if width.val().abs() <= step {
        return panel(k, width);
    }
    let (mut left, end, sign) = if width.val() > 0. {
        (k, T::one(), 1.)
    } else {
        (T::one(), k, -1.)
    };
    let mut sum = T::zero();
    while left.val() + step < end.val() {
        let next = T::from_f64(left.val() + step);
        sum += panel(left, next - left);
        left = next;
        step *= 2.;
    }
    (sum + panel(left, end - left)) * sign
}

// Pykhtin (2004), eqs. 4, 11-12, with stress increasing into the loss tail.
// The quantile correction is -[phi(z) Var(L|z)/L'(z)]' / (2 phi(z)).
// Pair weights cover distinct names. Same-name pairs have total weight HHI.
fn granularity<T: Real>(x: T, scale: T, hhi: T, variance: T, sectors: Option<SectorRisk<T>>) -> T {
    let single = if x.val().abs() < 1. {
        // The variance is even in x. Keep its odd derivatives small at zero.
        let e = (x * std::f64::consts::FRAC_1_SQRT_2).erf();
        (scale - x) * ((T::one() - e * e) * 0.25 / norm_pdf(x)) + e
    } else {
        let t = x.abs();
        let q = norm_cdf(-t);
        let sign = x.val().signum();
        if t.val() < 4. {
            (scale - x) * (q * (T::one() - q) / norm_pdf(t)) + (T::one() - q * 2.) * sign
        } else {
            // M = Φ(−t)/φ(t). Use −M’(t) for 1−tM(t) to retain
            // the finite correction beyond density underflow.
            let drop = normal_mills_tail_slope(t, t);
            scale * normal_mills_ratio_ad(t) * (T::one() - q) + ((T::one() - q) * drop - q) * sign
        }
    };
    let mut adjustment = hhi * single * 0.5;
    if let Some(SectorRisk {
        share,
        sector_variance,
        name_variance,
    }) = sectors
    {
        // Compute 1−|r| from unshared variance for both same-sector
        // and cross-sector pairs. The difference of rounded correlations
        // can lose the entire residual at either endpoint.
        let other = T::one() - share;
        let sector = sector_variance / variance;
        let same = sector_correction(x, scale, other * sector, name_variance / variance);
        let gap = (name_variance + (other - share) * sector_variance) / variance;
        let cross = sector_correction(x, scale, -share * sector, gap);
        adjustment += (share - hhi) * same;
        adjustment += other * cross;
    }
    adjustment
}

// Independent severity adds H σ² q to the conditional loss variance.
// Its contribution is H σ²/(2 LGD) times [(scale−x) Φ(x)/φ(x) − 1].
fn recovery_granularity<T: Real>(x: T, scale: T, hhi: T, lgd: T, sigma: T) -> T {
    if sigma.val() == 0.
        && (lgd.val() == 0. || !T::needs_second_order() || !sigma.has_nonzero_derivative_lanes())
    {
        return T::zero();
    }
    let half = ql_ad::ScaledJetCoeff::from_f64(0.5);
    let rel = sigma / lgd;
    if x.val() > 20. {
        // Keep the density exponent separate until the exposure and
        // recovery weights have been applied. Φ has rounded to one.
        let z = x.val();
        let delta = x - z;
        let variation = (delta * (delta * 0.5 + z)).exp();
        let w = ql_ad::ScaledJetCoeff::from_log_product(
            0.5 * std::f64::consts::TAU.sqrt(),
            (0.5 * z * z).min(1e6),
        );
        return T::sum_products(&[
            (w, [hhi, sigma, rel, scale - x, variation]),
            (-half, [hhi, sigma, rel, T::one(), T::one()]),
        ]);
    }
    let slope = if x.val() <= -4. {
        scale * normal_mills_ratio_ad(-x) - normal_mills_tail_slope(-x, -x)
    } else {
        (scale - x).mul_add(normal_mills_ratio_ad(-x), -T::one())
    };
    T::sum_products(&[(half, [hhi, sigma, rel, slope])])
}

// Conditional default quantile, excess over PD, and finite-pool loss
// correction. Compute the excess separately for nearly independent pools.
fn asrf_tail<T: Real>(
    p: T,
    rho: T,
    alpha: T,
    hhi: T,
    sectors: Option<SectorRisk<T>>,
    lgd: T,
    sigma: T,
) -> (T, T, T) {
    if p.val() == 0. || p.val() == 1. {
        return (p, T::zero(), T::zero());
    }
    if rho.val() == 0. {
        // The quantile expansion requires a nonzero conditional loss slope.
        let ga = if (lgd.val() == 0. || hhi.val() == 0.) && sectors.is_none() {
            T::zero()
        } else {
            T::from_f64(f64::NAN)
        };
        return (p, T::zero(), ga);
    }
    if rho.val() == 1. {
        let q = crate::GaussianLhpLossLaw::new(p.val(), 0., 1.)
            .and_then(|law| law.quantile(0., 1., alpha.val()))
            .unwrap_or(f64::NAN);
        let q = T::from_f64(q);
        return (q, q - p, T::zero());
    }
    let z = inv_norm_cdf(alpha);
    let base = inv_norm_cdf(p);
    let r = rho.sqrt();
    let variance = sectors.map_or_else(
        || T::one() - rho,
        |b| b.name_variance + (T::one() - b.share) * b.sector_variance,
    );
    let s = variance.sqrt();
    let x = crate::lhp_risk::complementary_threshold(p, alpha, base, z, r, s)
        .unwrap_or_else(|| (base + r * z) / s);
    let (q, excess) = if (x.val() - base.val()).abs() * (1. + base.val().abs()) < 0.001 {
        let step = (base * rho / (T::one() + s) + r * z) / s;
        let small = if base.val() < 0. { p } else { T::one() - p };
        let relative =
            crate::lhp_risk::local_increment(base, step) / normal_mills_ratio_ad(base.abs());
        let increment = small * relative;
        (p + increment, increment)
    } else if p.val() > 0.5 && x.val() > 0. {
        let survival = norm_cdf(-x);
        (T::one() - survival, (T::one() - p) - survival)
    } else {
        let q = norm_cdf(x);
        (q, q - p)
    };
    let ga = if hhi.val() == 0. && !hhi.has_nonzero_derivative_lanes() && sectors.is_none() {
        T::zero()
    } else {
        let scale = z * s / r;
        let correction = lgd * granularity(x, scale, hhi, variance, sectors);
        correction + recovery_granularity(x, scale, hhi, lgd, sigma)
    };
    (q, excess, ga)
}

/// Homogeneous ASRF loss scenario with idiosyncratic recovery risk.
/// Probability, correlation, severity and confidence are fractions.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GordyAsrfGranularitySpec<S: Real = f64> {
    pub default_probability: S,
    pub loss_given_default: S,
    pub asset_correlation: S,
    pub confidence_level: S,
    /// Concentration for the adjustment, the sum of squared exposure weights.
    /// Zero selects the infinitely granular limit.
    pub granularity_adjustment: S,
    /// Standard deviation of recovery conditional on default, independent
    /// across names and independent of the systematic factor.
    pub recovery_volatility: S,
}

impl<S: Real> GordyAsrfGranularitySpec<S> {
    pub fn validate(&self) -> Result<(), &'static str> {
        let values = [
            self.default_probability,
            self.loss_given_default,
            self.asset_correlation,
            self.confidence_level,
            self.granularity_adjustment,
            self.recovery_volatility,
        ];
        if values.iter().any(|x| !x.all_lanes_finite()) {
            return Err("non-finite parameter");
        }
        let [pd, lgd, rho, confidence, hhi, sigma] = values.map(|x| x.val());
        if [pd, lgd, rho, hhi].iter().any(|v| !(0. ..=1.).contains(v))
            || confidence <= 0.
            || confidence >= 1.
            || sigma < 0.
            || sigma > (lgd * (1. - lgd)).sqrt()
        {
            return Err("invalid capital sensitivity inputs");
        }
        if hhi > 0. && pd > 0. && lgd > 0. {
            if pd < 1. && rho == 0. {
                return Err("finite independent pool has no ASRF quantile expansion");
            }
            if sigma > 0. && (pd == 1. || rho == 1.) {
                return Err("recovery quantile needs a distribution at certain or common default");
            }
        }
        Ok(())
    }
}

/// All outputs are fractions of portfolio exposure.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GordyAsrfGranularityMetrics<S: Real = f64> {
    /// Asymptotic loss quantile minus expected loss.
    pub unexpected_capital: S,
    pub expected_loss: S,
    /// Unexpected capital including the signed first-order granularity adjustment.
    pub economic_capital: S,
    /// Adjusted loss quantile, including expected loss.
    pub tail_loss: S,
}

/// [Gordy and Marrone (2010), equations 4 and 11](https://www.federalreserve.gov/pubs/feds/2010/201037/201037pap.pdf#page=5)
/// specialized to a homogeneous default-only portfolio. The expansion
/// assumes small residual risk. A loss outside the portfolio's support
/// signals a failed approximation even if all inputs are admissible.
pub fn try_evaluate_gordy_asrf_granularity<S: Real>(
    spec: &GordyAsrfGranularitySpec<S>,
) -> Result<GordyAsrfGranularityMetrics<S>, crate::TrancheError> {
    use crate::TrancheError;
    spec.validate().map_err(|_| TrancheError::Domain)?;
    ql_ad::TapeScope::rollback_on_err(|| {
        let pd = spec.default_probability;
        let lgd = spec.loss_given_default;
        let (q, excess, adjustment) = asrf_tail(
            pd,
            spec.asset_correlation,
            spec.confidence_level,
            spec.granularity_adjustment,
            None,
            lgd,
            spec.recovery_volatility,
        );
        let expected_loss = lgd * pd;
        let unexpected_capital = lgd * excess;
        let economic_capital = unexpected_capital + adjustment;
        let tail_loss = lgd * q + adjustment;
        let upper = if spec.recovery_volatility.val() == 0. {
            lgd.val()
        } else {
            1.
        };
        if ![
            expected_loss,
            unexpected_capital,
            economic_capital,
            tail_loss,
        ]
        .iter()
        .all(Real::all_lanes_finite)
        {
            return Err(TrancheError::Numerical);
        }
        if !(0. ..=upper).contains(&tail_loss.val()) {
            return Err(TrancheError::InconsistentLoss);
        }
        Ok(GordyAsrfGranularityMetrics {
            unexpected_capital,
            expected_loss,
            economic_capital,
            tail_loss,
        })
    })
}

/// Compatibility wrapper for [`try_evaluate_gordy_asrf_granularity`].
/// Returns NaNs on invalid inputs or an inadmissible expansion.
pub fn evaluate_gordy_asrf_granularity<S: Real>(
    spec: &GordyAsrfGranularitySpec<S>,
) -> GordyAsrfGranularityMetrics<S> {
    try_evaluate_gordy_asrf_granularity(spec).unwrap_or_else(|_| {
        let nan = S::from_f64(f64::NAN);
        GordyAsrfGranularityMetrics {
            unexpected_capital: nan,
            expected_loss: nan,
            economic_capital: nan,
            tail_loss: nan,
        }
    })
}

/// Homogeneous one-year PD, downturn LGD, latent asset correlation, confidence
/// and exposure Herfindahl index in fractions. Effective maturity is in years.
/// The caller resolves the asset class, floors and maturity bounds under CRE32.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VasicekGordyAsrfIrbGranularitySpec<T: Real = f64> {
    pub unconditional_pd: T,
    pub downturn_lgd: T,
    pub asset_correlation_rho: T,
    pub confidence_level_alpha: T,
    pub effective_maturity_years_m: T,
    pub herfindahl_concentration_index_h: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VasicekGordyAsrfIrbGranularityReport<T: Real = f64> {
    pub expected_credit_loss_el: T,
    pub conditional_stressed_default_rate_q: T,
    pub basel_maturity_adjustment_factor: T,
    pub asymptotic_irb_unexpected_loss_capital: T,
    pub finite_pool_granularity_adjustment_ga: T,
    pub total_granularity_adjusted_capital: T,
    /// Scenario density in percent, 100 × 12.5 × (K + GA). CRE31.5 uses K alone.
    pub implied_rwa_density_pct: T,
}

/// Homogeneous Vasicek quantile with the [CRE31.5–6](https://www.bis.org/committees/bcbs/basel-framework/81395/chapter.pdf#page=4)
/// maturity multiplier and a separate signed concentration correction
/// ([Emmer and Tasche, equation 2.16](https://arxiv.org/pdf/cond-mat/0302402#page=8)).
/// The correction assumes small residual loss variance. It is undefined
/// for a finite independent pool. Fractional inputs must lie in `[0, 1]`,
/// confidence strictly inside (0,1), and maturity must be positive.
/// A nonpositive maturity denominator is inadmissible outside M=1.
/// Undefined charges return NaN, including those for defaulted borrowers
/// (CRE31.3 requires a separate best estimate of loss).
pub fn evaluate_vasicek_gordy_asrf_irb_capital_granularity_adjustment<T: Real>(
    spec: &VasicekGordyAsrfIrbGranularitySpec<T>,
) -> VasicekGordyAsrfIrbGranularityReport<T> {
    let pd = spec.unconditional_pd;
    let lgd = spec.downturn_lgd;
    let rho = spec.asset_correlation_rho;
    let alpha = spec.confidence_level_alpha;
    let m = spec.effective_maturity_years_m;
    let h = spec.herfindahl_concentration_index_h;
    let nan = T::from_f64(f64::NAN);
    if ![pd, lgd, rho, h, alpha, m]
        .iter()
        .all(Real::all_lanes_finite)
        || [pd, lgd, rho, h]
            .iter()
            .any(|x| !(0. ..=1.).contains(&x.val()))
        || alpha.val() <= 0.
        || alpha.val() >= 1.
        || m.val() <= 0.
    {
        return VasicekGordyAsrfIrbGranularityReport {
            expected_credit_loss_el: nan,
            conditional_stressed_default_rate_q: nan,
            basel_maturity_adjustment_factor: nan,
            asymptotic_irb_unexpected_loss_capital: nan,
            finite_pool_granularity_adjustment_ga: nan,
            total_granularity_adjusted_capital: nan,
            implied_rwa_density_pct: nan,
        };
    }
    let (q_cond, excess, ga) = asrf_tail(pd, rho, alpha, h, None, lgd, T::zero());
    let el = lgd * pd;
    // At M=1 the multiplier is identically one in PD. At a pole the
    // maturity derivative is undefined, represented by 1^NaN in active M.
    let singular = || if m.val() == 1. { m.powf(f64::NAN) } else { nan };
    let ma = if pd.val() == 1. {
        nan
    } else if m.val() == 1. && !m.has_nonzero_derivative_lanes() {
        T::one()
    } else if pd.val() == 0. {
        singular()
    } else {
        let root = T::from_f64(0.11852) - pd.ln() * 0.05478;
        let b = root * root;
        let denom = T::one() - b * 1.5;
        if denom.val() == 0. || (denom.val() < 0. && m.val() != 1.) {
            singular()
        } else {
            T::one() + (m - 1.) * b / denom
        }
    };
    let k_irb = if pd.val() == 0. {
        T::zero()
    } else {
        lgd * excess * ma
    };

    let k_tot = k_irb + ga;
    let rwa_pct = k_tot * T::from_f64(1250.0);

    VasicekGordyAsrfIrbGranularityReport {
        expected_credit_loss_el: el,
        conditional_stressed_default_rate_q: q_cond,
        basel_maturity_adjustment_factor: ma,
        asymptotic_irb_unexpected_loss_capital: k_irb,
        finite_pool_granularity_adjustment_ga: ga,
        total_granularity_adjusted_capital: k_tot,
        implied_rwa_density_pct: rwa_pct,
    }
}

/// Input specification for the Frye (2000, *Risk* 13(11), *"Depressing Recoveries"*) &
/// Altman, Brady, Resti & Sironi (2005, *Journal of Business* 78(6)) single-factor
/// procyclical downturn LGD and credit portfolio loss model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FryeAltmanDownturnLgdSpec<T: Real> {
    /// Through-the-cycle inverse-normal default threshold $c_{\text{PD}} = \Phi^{-1}(\overline{\text{PD}})$ (e.g., $-2.0537$ for $2\%$ PD).
    pub default_threshold_z_pd: T,
    /// Squared asset loading in [0, 1].
    pub asset_factor_correlation_rho: T,
    /// Through-the-cycle mean recovery in [0, 1].
    pub expected_recovery_rate_mu_r: T,
    /// Nonnegative collateral recovery volatility.
    pub recovery_volatility_sigma_r: T,
    /// Signed systematic loading of recovery in [−1,1].
    pub recovery_factor_loading_q_r: T,
    /// Adverse tail macro realization magnitude $z_{\alpha} = -\Phi^{-1}(1 - \alpha) > 0$ (e.g., $2.3263$ for $99\%$).
    pub adverse_macro_quantile_z_alpha: T,
}

/// Analytics returned by [`evaluate_frye_altman_procyclical_downturn_lgd_credit_loss`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FryeAltmanDownturnLgdAnalytics<T: Real> {
    /// Conditional default probability $\text{PD}(Z = -z_\alpha)$ in the systemic downturn.
    pub conditional_downturn_pd: T,
    /// Conditional Gaussian loss given default, which can exceed par.
    pub conditional_downturn_lgd: T,
    /// Constant-recovery Vasicek portfolio loss at $Z = -z_\alpha$, $(1 - \mu_R)\text{PD}(-z_\alpha)$.
    pub constant_lgd_stressed_loss: T,
    /// Procyclical Frye–Altman stressed portfolio loss $\text{LGD}_{\text{down}}(-z_\alpha)\,\text{PD}(-z_\alpha)$.
    pub procyclical_downturn_stressed_loss: T,
}

/// [Frye (2000), equations (1)–(4)](https://www.chicagofed.org/-/media/publications/risk-management-papers/sr-2000-8-pdf.pdf#page=9).
/// The asset loading is √ρ. Default is strictly below the threshold.
/// Recovery is Gaussian with conditional mean μ−σ q z. This unbounded
/// collateral model can imply negative recovery and loss above par.
pub fn evaluate_frye_altman_procyclical_downturn_lgd_credit_loss<T: Real>(
    spec: &FryeAltmanDownturnLgdSpec<T>,
) -> FryeAltmanDownturnLgdAnalytics<T> {
    let c = spec.default_threshold_z_pd;
    let rho = spec.asset_factor_correlation_rho;
    let z = spec.adverse_macro_quantile_z_alpha;
    let mu = spec.expected_recovery_rate_mu_r;
    let vol = spec.recovery_volatility_sigma_r;
    let loading = spec.recovery_factor_loading_q_r;
    if ![c, rho, z, mu, vol, loading]
        .iter()
        .all(Real::all_lanes_finite)
        || [rho, mu].iter().any(|x| !(0. ..=1.).contains(&x.val()))
        || vol.val() < 0.
        || loading.val().abs() > 1.
    {
        let nan = T::from_f64(f64::NAN);
        return FryeAltmanDownturnLgdAnalytics {
            conditional_downturn_pd: nan,
            conditional_downturn_lgd: nan,
            constant_lgd_stressed_loss: nan,
            procyclical_downturn_stressed_loss: nan,
        };
    }
    let one = T::one();
    let pd = if rho.val() == 1. {
        T::from_f64(f64::from(-z.val() < c.val()))
    } else if rho.val() == 0. && !rho.has_nonzero_derivative_lanes() {
        c.norm_cdf()
    } else {
        ((c + rho.sqrt() * z) / (one - rho).sqrt()).norm_cdf()
    };
    let lgd = (one - mu) + vol * loading * z;
    FryeAltmanDownturnLgdAnalytics {
        conditional_downturn_pd: pd,
        conditional_downturn_lgd: lgd,
        constant_lgd_stressed_loss: (one - mu) * pd,
        procyclical_downturn_stressed_loss: lgd * pd,
    }
}

/// Continuous super-senior protection with a single common default shock.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CollinDufresneGoldsteinYangSuperSeniorCdoSpec<T: Real> {
    /// Annual idiosyncratic hazard.
    pub idiosyncratic_hazard_rate_lambda_i: T,
    /// Annual risk-neutral hazard of the first catastrophe.
    pub catastrophic_macro_jump_intensity_lambda_m: T,
    /// Fraction of surviving obligors defaulting on the shock.
    pub macro_crisis_conditional_default_prob_p_m: T,
    /// Loss fraction in [0, 1].
    pub loss_given_default_lgd: T,
    /// Layer attachment as a fraction of pool notional.
    pub super_senior_attachment_a: T,
    /// Layer detachment above attachment, at most one.
    pub super_senior_detachment_d: T,
    /// Signed continuously compounded annual rate.
    pub risk_free_rate_r: T,
    /// Nonnegative protection horizon in years.
    pub maturity_years_t: T,
}

/// Analytics returned by [`evaluate_collin_dufresne_goldstein_yang_super_senior_cdo`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CollinDufresneGoldsteinYangSuperSeniorCdoAnalytics<T: Real> {
    /// Expected portfolio loss conditional on a macro catastrophe $L_{\text{macro}}$.
    pub conditional_catastrophic_portfolio_loss: T,
    /// Expected fractional wipeout of the super-senior tranche in a macro crisis $\ell_{\text{tr}}^{\text{macro}}$.
    pub super_senior_conditional_tranche_loss_fraction: T,
    /// Discounted outstanding tranche face integrated in years.
    pub super_senior_risky_annuity: T,
    /// Super-senior tranche par running spread in basis points $S_{\text{SS}}^{\text{CDGY}}$.
    pub super_senior_tranche_par_spread_bps: T,
}

/// A single catastrophe in a large homogeneous pool, motivated by
/// [Collin-Dufresne, Goldstein and Yang](https://doi.org/10.1111/j.1540-6261.2012.01779.x).
/// An independent exponential clock defaults a fraction p of survivors
/// once. Idiosyncratic defaults continue at rate λ. At time t, portfolio
/// loss conditional on the shock having arrived is `g[1−(1−p)exp(−λt)]`.
/// Fees accrue continuously on outstanding tranche face. Protection
/// settles as losses occur. The conditional fields describe the shock
/// scenario at T even when its intensity is zero.
pub fn evaluate_collin_dufresne_goldstein_yang_super_senior_cdo<T: Real>(
    spec: &CollinDufresneGoldsteinYangSuperSeniorCdoSpec<T>,
) -> CollinDufresneGoldsteinYangSuperSeniorCdoAnalytics<T> {
    use ql_math::ou_moments::{decay_ratio, exponential_b};
    let idio = spec.idiosyncratic_hazard_rate_lambda_i;
    let shock = spec.catastrophic_macro_jump_intensity_lambda_m;
    let p = spec.macro_crisis_conditional_default_prob_p_m;
    let g = spec.loss_given_default_lgd;
    let a = spec.super_senior_attachment_a;
    let d = spec.super_senior_detachment_d;
    let r = spec.risk_free_rate_r;
    let t = spec.maturity_years_t;
    let nan = T::from_f64(f64::NAN);
    let mut report = CollinDufresneGoldsteinYangSuperSeniorCdoAnalytics {
        conditional_catastrophic_portfolio_loss: nan,
        super_senior_conditional_tranche_loss_fraction: nan,
        super_senior_risky_annuity: nan,
        super_senior_tranche_par_spread_bps: nan,
    };
    if ![idio, shock, p, g, a, d, r, t]
        .iter()
        .all(Real::all_lanes_finite)
        || idio.val() < 0.
        || shock.val() < 0.
        || a.val() < 0.
        || a.val() >= d.val()
        || d.val() > 1.
        || t.val() < 0.
        || [p, g].iter().any(|x| !(0. ..=1.).contains(&x.val()))
    {
        return report;
    }
    let one = T::one();
    let width = d - a;
    let loss = |jump: T| g * (jump - (one - jump) * (-idio * t).exp_m1());
    let terminal = loss(p);
    report.conditional_catastrophic_portfolio_loss = terminal;
    report.super_senior_conditional_tranche_loss_fraction =
        ((terminal - a) / width).max_val(T::zero()).min_val(one);
    if t.val() == 0. {
        report.super_senior_risky_annuity = T::zero();
        return report;
    }
    if g.val() <= a.val() {
        report.super_senior_risky_annuity = crate::discounted_annuity(r, t);
        report.super_senior_tranche_par_spread_bps = T::zero();
        return report;
    }

    // Integrate the outstanding fraction and continuous loss increments
    // on each deterministic path. The balance changes only between
    // attachment and detachment. B(x,y) integrates exp(−xs)(1−exp(−ys))/y.
    let path = |jump: T, discount: T, after_shock: bool| {
        let initial = g * jump;
        let end = loss(jump);
        if initial.val() >= d.val() {
            return (T::zero(), crate::discounted_annuity(discount, t), T::zero());
        }
        if end.val() < a.val() {
            return (crate::discounted_annuity(discount, t), T::zero(), T::zero());
        }
        let first = initial.max_val(a);
        let start = if initial.val() >= a.val() {
            T::zero()
        } else {
            ((a - initial) / (g - a)).ln_1p() / idio
        };
        let duration = if end.val() >= d.val() && d.val() < g.val() {
            ((d - first) / (g - d)).ln_1p() / idio
        } else {
            t - start
        };
        let (x, y) = (discount * duration, idio * duration);
        let change = (g - first) * y / width;
        // Compute both balances directly. Subtracting two almost full
        // annuities can erase a rare catastrophe payment.
        let decrease = change * exponential_b(x, y, 1.);
        let balance = if d.val() >= g.val() {
            (d - g) / width * decay_ratio(x) + (g - first) / width * decay_ratio(x + y)
        } else {
            (d - first) / width * decay_ratio(x) - decrease
        };
        let lost = (first - a) / width * decay_ratio(x) + decrease;
        let df = (-discount * start).exp();
        let annuity = crate::discounted_annuity(discount, start) + df * duration * balance;
        let tail = crate::discounted_annuity(discount, (t - start) - duration);
        let consumed = df * (duration * lost + (-x).exp() * tail);
        let weight = if after_shock {
            let z = shock * duration;
            let first = -shock * start;
            -first.exp_m1() * decay_ratio(x + y) + first.exp() * z * exponential_b(x + y, z, 1.)
        } else {
            decay_ratio(x + y)
        };
        (annuity, consumed, df * change * weight)
    };
    // Before the shock its intensity augments discounting. At the
    // shock pay the difference of the two outstanding balances.
    let (a0, l0, d0) = path(T::zero(), r + shock, false);
    let (a1, l1, _) = path(p, r + shock, false);
    let (after, _, drift) = path(p, r, true);
    let annuity = a0 + (after - a1);
    let protection = d0 + drift + shock * (l1 - l0);
    report.super_senior_risky_annuity = annuity;
    if annuity.val() > 0. {
        report.super_senior_tranche_par_spread_bps = protection / annuity * 10_000.;
    }
    report
}

/// Input specification for the Berndt, Douglas, Duffie & Ferguson (2018, *Review
/// of Finance* 22(2), 419–454, "Corporate Credit Risk Premia") Default Risk
/// Premium Coverage Ratio $\text{DRP} = \lambda^{\mathbb{Q}}/\lambda^{\mathbb{P}}$
/// and Cyclical Credit Spread Decomposition.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BerndtDuffieCreditRiskPremiumSpec<T: Real> {
    /// Annual physical EDF hazard.
    pub moodys_kmv_physical_edf_intensity: T,
    /// Physical loss fraction.
    pub physical_loss_given_default_lgd: T,
    /// Nonnegative LGD multiplier. The resulting loss cannot exceed par.
    pub risk_neutral_lgd_markup_xi: T,
    /// Macroeconomic credit-cycle distress factor $m_{\text{macro}}$.
    pub macro_cycle_distress_z: T,
    /// Nonnegative default risk loading.
    pub default_event_jump_risk_aversion_gamma: T,
    /// CDS maturity horizon in years $T_{\text{mat}} > 0$.
    pub cds_maturity_years_t: T,
}

/// Analytics returned by [`evaluate_berndt_duffie_credit_risk_premium_ratio`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BerndtDuffieCreditRiskPremiumAnalytics<T: Real> {
    /// Default-swap market price of default risk coverage ratio $\text{DRP}_t = \lambda_t^{\mathbb{Q}}/\lambda_t^{\mathbb{P}}$.
    pub default_risk_premium_coverage_ratio: T,
    /// Implied risk-neutral default intensity $\lambda_t^{\mathbb{Q}}$.
    pub risk_neutral_default_intensity: T,
    /// Actuarial physical expected default loss spread $10^4 L^{\mathbb{P}}\lambda_t^{\mathbb{P}}$ (in bps).
    pub actuarial_expected_loss_spread_bps: T,
    /// Par continuous CDS spread $S_t^{\text{CDS}}$ (in bps).
    pub par_cds_spread_bps: T,
    /// Hazard and recovery premium wedge $\text{RP}_t^{\text{CDS}} = S_t^{\text{CDS}} - 10^4 L^{\mathbb{P}}\lambda_t^{\mathbb{P}}$ (in bps).
    pub credit_risk_premium_wedge_bps: T,
}

/// Flat-intensity scenario motivated by [Berndt et al.](https://doi.org/10.1093/rof/rfy002).
/// The specified hazard multiplier is exp(γ√λᴾ + 0.45m) (1 + 0.04T).
/// The two numerical loadings are scenario assumptions. Protection paid
/// at default and continuous premiums give the par rate λQ times LGDQ.
/// At zero physical hazard, the ratio is undefined and both cashflows vanish.
pub fn evaluate_berndt_duffie_credit_risk_premium_ratio<T: Real>(
    spec: &BerndtDuffieCreditRiskPremiumSpec<T>,
) -> BerndtDuffieCreditRiskPremiumAnalytics<T> {
    let hazard = spec.moodys_kmv_physical_edf_intensity;
    let lgd = spec.physical_loss_given_default_lgd;
    let markup = spec.risk_neutral_lgd_markup_xi;
    let distress = spec.macro_cycle_distress_z;
    let gamma = spec.default_event_jump_risk_aversion_gamma;
    let term = spec.cds_maturity_years_t;
    let nan = T::from_f64(f64::NAN);
    if ![hazard, lgd, markup, distress, gamma, term]
        .iter()
        .all(Real::all_lanes_finite)
        || hazard.val() < 0.
        || !(0. ..=1.).contains(&lgd.val())
        || markup.val() < 0.
        || lgd.val() * markup.val() > 1.
        || gamma.val() < 0.
        || term.val() <= 0.
    {
        return BerndtDuffieCreditRiskPremiumAnalytics {
            default_risk_premium_coverage_ratio: nan,
            risk_neutral_default_intensity: nan,
            actuarial_expected_loss_spread_bps: nan,
            par_cds_spread_bps: nan,
            credit_risk_premium_wedge_bps: nan,
        };
    }
    let root = if hazard.val() > 0. {
        hazard.sqrt()
    } else {
        T::zero()
    };
    let log_tilt = gamma * root + distress * 0.45 + (term * 0.04).ln_1p();
    let tilt = log_tilt.exp();
    let physical = lgd * hazard * 10_000.;
    let neutral = hazard * tilt;
    let premium = (markup - T::one()) + markup * log_tilt.exp_m1();
    BerndtDuffieCreditRiskPremiumAnalytics {
        default_risk_premium_coverage_ratio: if hazard.val() > 0. { tilt } else { nan },
        risk_neutral_default_intensity: neutral,
        actuarial_expected_loss_spread_bps: physical,
        par_cds_spread_bps: neutral * lgd * markup * 10_000.,
        credit_risk_premium_wedge_bps: physical * premium,
    }
}

/// Two physical default regimes. Rates and volatility are annualized
/// decimals. The trailing equity return and GDP growth are signed.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GieseckeLongstaffSchaeferStrebulaevDefaultSpec<T: Real> {
    /// Nonnegative low-state hazard.
    pub low_regime_hazard_rate_lambda_l: T,
    /// High-state hazard at least as large as the low-state hazard.
    pub high_regime_hazard_rate_lambda_h: T,
    /// Nonnegative annual market volatility.
    pub equity_market_volatility_sigma_eq: T,
    /// Trailing 1-year aggregate stock market return $r_{\text{eq}}$.
    pub trailing_equity_return_r_eq: T,
    /// Real GDP growth rate $g_{\text{gdp}}$.
    pub real_gdp_growth_rate_g: T,
    /// Loss fraction in [0, 1].
    pub loss_given_default_lgd: T,
}

/// Analytics returned by [`evaluate_giesecke_longstaff_schaefer_strebulaev_default_regime`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GieseckeLongstaffSchaeferStrebulaevDefaultAnalytics<T: Real> {
    /// Scenario probability of the high-default regime $p_{\text{high}} \in (0, 1)$.
    pub high_default_regime_probability: T,
    /// Regime-weighted physical default intensity $\lambda_t^{\mathbb{P}}$.
    pub physical_regime_default_intensity: T,
    /// Actuarial expected default loss rate in bps $10^4 L_{\text{def}}\lambda_t^{\mathbb{P}}$.
    pub actuarial_expected_loss_bps: T,
    /// NaN. Physical hazards alone do not identify a risk-neutral spread.
    pub secular_regime_credit_spread_bps: T,
}

/// Illustrative physical regime mixture motivated by [Giesecke et al.](https://www.anderson.ucla.edu/documents/areas/fac/finance/longstaff_corporate3.10.pdf).
/// The assumed high-state log odds are −1.85 + 6.5σ − 2.8r − 4.2g.
/// The inputs supply no state history or market price of risk.
pub fn evaluate_giesecke_longstaff_schaefer_strebulaev_default_regime<T: Real>(
    spec: &GieseckeLongstaffSchaeferStrebulaevDefaultSpec<T>,
) -> GieseckeLongstaffSchaeferStrebulaevDefaultAnalytics<T> {
    let lo = spec.low_regime_hazard_rate_lambda_l;
    let hi = spec.high_regime_hazard_rate_lambda_h;
    let sigma = spec.equity_market_volatility_sigma_eq;
    let r = spec.trailing_equity_return_r_eq;
    let g = spec.real_gdp_growth_rate_g;
    let lgd = spec.loss_given_default_lgd;
    let nan = T::from_f64(f64::NAN);
    let mut report = GieseckeLongstaffSchaeferStrebulaevDefaultAnalytics {
        high_default_regime_probability: nan,
        physical_regime_default_intensity: nan,
        actuarial_expected_loss_bps: nan,
        secular_regime_credit_spread_bps: nan,
    };
    if ![lo, hi, sigma, r, g, lgd]
        .iter()
        .all(Real::all_lanes_finite)
        || lo.val() < 0.
        || hi.val() < lo.val()
        || sigma.val() < 0.
        || !(0. ..=1.).contains(&lgd.val())
    {
        return report;
    }
    let z = sigma * 6.5 - 1.85 - r * 2.8 - g * 4.2;
    let (a, b) = if z.val() >= 0. {
        ((-z).exp(), T::one())
    } else {
        (T::one(), z.exp())
    };
    let intensity = (a * lo + b * hi) / (a + b);
    report.high_default_regime_probability = b / (a + b);
    report.physical_regime_default_intensity = intensity;
    report.actuarial_expected_loss_bps = intensity * lgd * 10_000.;
    report
}

/// Input specification for the Hackbarth, Miao & Morellec (2006, *Journal of
/// Financial Economics* 82(3), 519–550, "Capital Structure, Credit Risk, and
/// Macroeconomic Conditions") perpetual-debt default scenario.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HackbarthMiaoMorellecRegimeCreditSpec<T: Real> {
    /// Nonnegative cash-flow state X divided by coupon.
    pub idiosyncratic_cashflow_coverage_x: T,
    /// Expansion cash-flow scale at least equal to the recession scale.
    pub expansion_cashflow_multiplier_alpha_h: T,
    /// Positive recession cash-flow scale.
    pub recession_cashflow_multiplier_alpha_l: T,
    /// Annual expansion to recession transition rate.
    pub expansion_to_recession_hazard_lambda_hl: T,
    /// Annual recession to expansion transition rate.
    pub recession_to_expansion_hazard_lambda_lh: T,
    /// Nonnegative coverage volatility.
    pub idiosyncratic_volatility_sigma_x: T,
}

/// Analytics returned by [`evaluate_hackbarth_miao_morellec_regime_capital_structure_spread`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HackbarthMiaoMorellecRegimeCreditAnalytics<T: Real> {
    /// Endogenous default threshold in macroeconomic expansion $X_{d,H}$.
    pub expansion_default_threshold_xh: T,
    /// Recession default threshold, at least the expansion threshold.
    pub recession_default_threshold_xl: T,
    /// Stationary value of a unit claim paid at default, `E[exp(−rτ)]`.
    pub regime_weighted_default_probability: T,
    /// Implied Hackbarth–Miao–Morellec corporate credit spread (in bps).
    pub hackbarth_miao_morellec_credit_spread_bps: T,
    /// NaN. A coupon and default policy alone do not identify optimal leverage.
    pub optimal_regime_leverage_ratio: T,
}

/// Restricted [Hackbarth, Miao and Morellec](https://people.bu.edu/dhackbar/JFE-2006.pdf#page=12),
/// equations (39)–(40). Normalize the perpetual coupon to one. Coverage X
/// is a driftless geometric Brownian motion. Equity receives αᵢ X−1
/// until it stops at zero value and zero slope in each regime. The
/// regime probabilities start stationary. Discount at the illustrative
/// 5% rate. At default the debt loses 45% of its riskless value in
/// expansion or 62% in recession. No tax or issuance policy is supplied,
/// so optimal leverage is unavailable.
pub fn evaluate_hackbarth_miao_morellec_regime_capital_structure_spread<T: Real>(
    spec: &HackbarthMiaoMorellecRegimeCreditSpec<T>,
) -> HackbarthMiaoMorellecRegimeCreditAnalytics<T> {
    let nan = T::from_f64(f64::NAN);
    let empty = HackbarthMiaoMorellecRegimeCreditAnalytics {
        expansion_default_threshold_xh: nan,
        recession_default_threshold_xl: nan,
        regime_weighted_default_probability: nan,
        hackbarth_miao_morellec_credit_spread_bps: nan,
        optimal_regime_leverage_ratio: nan,
    };
    let x = spec.idiosyncratic_cashflow_coverage_x;
    let high = spec.expansion_cashflow_multiplier_alpha_h;
    let low = spec.recession_cashflow_multiplier_alpha_l;
    let a = spec.expansion_to_recession_hazard_lambda_hl;
    let b = spec.recession_to_expansion_hazard_lambda_lh;
    let vol = spec.idiosyncratic_volatility_sigma_x;
    if ![x, high, low, a, b, vol].iter().all(Real::all_lanes_finite)
        || x.val() < 0.
        || low.val() <= 0.
        || high.val() < low.val()
        || a.val() < 0.
        || b.val() < 0.
        || vol.val() < 0.
    {
        return empty;
    }
    ql_ad::TapeScope::rollback_on_err(|| {
        let one = T::one();
        let r = T::from_f64(0.05);
        let switch = a + b;
        let delta = r + a;
        // The two powers solving σ² k(k−1)/2 = discount are −p and 1+p.
        let root = |discount: T| {
            let w = (discount * 2.).sqrt() / vol;
            w * (w / (ql_math::scaled_math::hypot(w, T::from_f64(0.5)) + 0.5))
        };
        if switch.val() == 0. {
            // Without transitions there is no unique stationary law.
            // The default claim remains defined if both states agree.
            let p = if vol.val() == 0. { T::zero() } else { root(r) };
            let base = if vol.val() == 0. { one } else { p / (one + p) };
            let (h, l) = (base / high, base / low);
            let safe = vol.val() == 0. && x.val() > l.val();
            let hit = if x.val() <= h.val() {
                one
            } else if safe {
                T::zero()
            } else if high.val() == low.val() {
                (-p * ql_math::scaled_math::log_ratio(x, h)).exp()
            } else {
                nan
            };
            return Ok(HackbarthMiaoMorellecRegimeCreditAnalytics {
                expansion_default_threshold_xh: h,
                recession_default_threshold_xl: l,
                regime_weighted_default_probability: hit,
                hackbarth_miao_morellec_credit_spread_bps: if safe { T::zero() } else { nan },
                ..empty
            });
        }
        let (ph, pl) = (b / switch, a / switch);
        let (h, l, discounted_hit, loss) = if vol.val() == 0. {
            // In the mixed region the only way to default from expansion
            // is at the next switch, which has transform a/(r+a).
            let h = one / high;
            let l = (r + switch) / (low * delta + b * high);
            let low_hit = if x.val() <= l.val() { one } else { T::zero() };
            let (high_hit, high_loss) = if x.val() <= h.val() {
                (one, T::from_f64(0.45))
            } else {
                let hit = low_hit * a / delta;
                (hit, hit * 0.62)
            };
            (
                h,
                l,
                ph * high_hit + pl * low_hit,
                ph * high_loss + pl * low_hit * 0.62,
            )
        } else {
            let (p, q, u) = (root(r), root(r + switch), root(delta));
            let v = one + u;
            // Above the upper boundary the common and regime-difference
            // powers are −p and −q. In the mixed region they are −u and v.
            let k = ph * (q - p);
            let gap = (one + q) * (high - low) / (r + switch);
            let slope = (one + p) * (ph * high + pl * low) / r - ph * gap;
            let mix = (q - u) / (q + v);
            // Eliminate the growing power by matching x E'−v E. This
            // gives the recession barrier as a function of d=log(l/h).
            let boundary = |d: T| {
                let (du, dv) = (-(-u * d).exp_m1(), -(-v * d).exp_m1());
                let numerator = k * v * du + delta * (q + v) * p / r;
                let denominator = k * u * high * dv + delta * (k * gap + (q + v) * slope);
                let l = numerator / denominator;
                let h = l * (-d).exp();
                // Match x E'+u E. Substitute the first condition to
                // keep small differences when the regime scales coalesce.
                let upper = (one - mix) * delta * gap * l + mix * (v * du - u * high * l * dv);
                let residual = u * dv - v * high * h * du - upper * (-v * d).exp();
                (residual, h, l)
            };
            let (d, h, l) = if high.val() == low.val() {
                let barrier = p / (one + p) / high;
                (T::zero(), barrier, barrier)
            } else {
                // Express the gap in units of the no-switching log gap.
                let scale = ql_math::scaled_math::log_ratio(high.val(), low.val());
                let d = ql_math::brent_solve_ad(|y| boundary(y * scale).0, 0., 2., 1e-14, 100)
                    .map_err(|_| ())?
                    * scale;
                let (_, h, l) = boundary(d);
                (d, h, l)
            };
            // Discount a state-specific amount paid at first passage.
            // Match its value and derivative at l, including jumps into default.
            let claim = |pay_h: f64, pay_l: f64| {
                let (fh, fl) = (T::from_f64(pay_h), T::from_f64(pay_l));
                if x.val() <= h.val() {
                    return ph * fh + pl * fl;
                }
                let jump = a / delta * fl;
                let kappa = p + pl * (q - p);
                let z = (kappa - u) * (-u * d).exp();
                let w = (-v * d).exp();
                let upper =
                    (pl * (q - p) * fl - kappa * jump - z * (fh - jump)) / (v + kappa - z * w);
                let lower = fh - jump - upper * w;
                let mixed = |y: T| jump + lower * (-u * y).exp() + upper * (v * (y - d)).exp();
                if x.val() < l.val() {
                    ph * mixed(ql_math::scaled_math::log_ratio(x, h)) + pl * fl
                } else {
                    (ph * mixed(d) + pl * fl) * (-p * ql_math::scaled_math::log_ratio(x, l)).exp()
                }
            };
            (h, l, claim(1., 1.), claim(0.45, 0.62))
        };
        let spread = r * 10_000. * loss / (one - loss);
        if ![h, l, discounted_hit, spread]
            .iter()
            .all(Real::all_lanes_finite)
        {
            return Err(());
        }
        Ok(HackbarthMiaoMorellecRegimeCreditAnalytics {
            expansion_default_threshold_xh: h,
            recession_default_threshold_xl: l,
            regime_weighted_default_probability: discounted_hit,
            hackbarth_miao_morellec_credit_spread_bps: spread,
            optimal_regime_leverage_ratio: nan,
        })
    })
    .unwrap_or(empty)
}
/// Specification for the Chen, Collin-Dufresne & Goldstein (2009, *Review of
/// Financial Studies* 22(9), 3367–3409) external-habit SDF and countercyclical
/// default boundary model resolving the Baa–Aaa credit spread puzzle.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChenCollinDufresneGoldsteinHabitCreditSpec<T: Real> {
    /// Physical distance-to-default $\text{DD}^{\mathbb{P}}$ (e.g., `2.65`).
    pub physical_distance_to_default: T,
    /// Signed asset-consumption correlation in [−1,1].
    pub asset_consumption_correlation: T,
    /// Campbell–Cochrane habit price-of-risk Sharpe ratio $\theta_{\text{habit}}$ (e.g., `0.52`).
    pub habit_sharpe_ratio: T,
    /// Signed default distance shift per square-root year.
    pub countercyclical_boundary_shift: T,
    /// Loss given default $L_{\text{def}} \in (0, 1)$ (e.g., `0.55`).
    pub loss_given_default: T,
    /// Horizon $T$ in years (e.g., `4.0`).
    pub horizon_years: T,
}

/// Analytics returned by [`evaluate_chen_collin_dufresne_goldstein_habit_credit_puzzle`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChenCollinDufresneGoldsteinHabitCreditAnalytics<T: Real> {
    /// Habit-and-boundary-shifted risk-neutral distance to default $\text{DD}^{\mathbb{Q}}$.
    pub risk_neutral_distance_to_default: T,
    /// Physical actuarial credit spread $s^{\mathbb{P}}$ in basis points.
    pub physical_credit_spread_bps: T,
    /// Habit-adjusted risk-neutral credit spread $s^{\mathbb{Q}}$ in basis points.
    pub habit_risk_neutral_spread_bps: T,
    /// Credit spread puzzle multiplier $s^{\mathbb{Q}} / s^{\mathbb{P}}$.
    pub spread_puzzle_multiplier: T,
}

/// Terminal Gaussian scenario motivated by [Chen et al.](https://doi.org/10.1093/rfs/hhn078).
/// The risk-neutral distance is DD − (ρθ + β)√T. A defaulted zero
/// coupon pays 1−LGD at maturity under both measures. The multiplier is
/// unavailable when the actuarial spread is zero.
pub fn evaluate_chen_collin_dufresne_goldstein_habit_credit_puzzle<T: Real>(
    spec: &ChenCollinDufresneGoldsteinHabitCreditSpec<T>,
) -> ChenCollinDufresneGoldsteinHabitCreditAnalytics<T> {
    let distance = spec.physical_distance_to_default;
    let rho = spec.asset_consumption_correlation;
    let theta = spec.habit_sharpe_ratio;
    let beta = spec.countercyclical_boundary_shift;
    let lgd = spec.loss_given_default;
    let t = spec.horizon_years;
    let nan = T::from_f64(f64::NAN);
    if ![distance, rho, theta, beta, lgd, t]
        .iter()
        .all(Real::all_lanes_finite)
        || rho.val().abs() > 1.
        || !(0. ..=1.).contains(&lgd.val())
        || t.val() <= 0.
    {
        return ChenCollinDufresneGoldsteinHabitCreditAnalytics {
            risk_neutral_distance_to_default: nan,
            physical_credit_spread_bps: nan,
            habit_risk_neutral_spread_bps: nan,
            spread_puzzle_multiplier: nan,
        };
    }
    let shifted = distance - (rho * theta + beta) * t.sqrt();
    let spread = |dd: T| {
        let loss = lgd * norm_cdf(-dd);
        let log_price = if loss.val() <= 0.5 {
            (-loss).ln_1p()
        } else if dd.val() < -35. && lgd.val() == 1. && !lgd.has_nonzero_derivative_lanes() {
            normal_mills_ratio_ad(-dd).ln() - dd * dd * 0.5 - std::f64::consts::TAU.ln() * 0.5
        } else {
            ((T::one() - lgd) + lgd * norm_cdf(dd)).ln()
        };
        -log_price * 10_000. / t
    };
    let physical = spread(distance);
    let neutral = spread(shifted);
    ChenCollinDufresneGoldsteinHabitCreditAnalytics {
        risk_neutral_distance_to_default: shifted,
        physical_credit_spread_bps: physical,
        habit_risk_neutral_spread_bps: neutral,
        spread_puzzle_multiplier: if physical.val() > 0. {
            neutral / physical
        } else {
            nan
        },
    }
}
/// Equity option inputs at matched tenors and moneyness for a firm and
/// a market index. Volatilities and put-minus-ATM skews are decimals.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CremersDriessenMaenhoutOptionCreditSpec<T: Real> {
    /// Individual firm ATM equity implied volatility $\sigma_{\text{ATM}}$ (e.g., `0.31`).
    pub atm_implied_volatility: T,
    /// Individual firm OTM put-minus-ATM implied volatility skew $S_{\text{put}}$ (e.g., `0.075`).
    pub otm_put_volatility_skew: T,
    /// Market-index implied volatility $\sigma_{M}$ (e.g., `0.19`).
    pub market_implied_volatility: T,
    /// Market-index put volatility skew $S_{M}$ (e.g., `0.055`).
    pub market_put_skew: T,
    /// Compatibility input. Leverage is insufficient to identify credit risk.
    pub firm_leverage: T,
    /// Compatibility input. A multiplier does not specify the jump law.
    pub jump_risk_premium_multiplier: T,
}

impl<T: Real> CremersDriessenMaenhoutOptionCreditSpec<T> {
    /// Firm put volatility less index put volatility, in decimal units.
    /// This observed difference needs no leverage or jump-model parameters.
    pub fn firm_minus_market_put_volatility(&self) -> T {
        let [firm, skew, market, index_skew] = [
            self.atm_implied_volatility,
            self.otm_put_volatility_skew,
            self.market_implied_volatility,
            self.market_put_skew,
        ];
        if ![firm, skew, market, index_skew]
            .iter()
            .all(Real::all_lanes_finite)
            || firm.val() < 0.
            || market.val() < 0.
            || firm.val() + skew.val() < 0.
            || market.val() + index_skew.val() < 0.
        {
            return T::from_f64(f64::NAN);
        }
        (firm - market) + (skew - index_skew)
    }
}

/// Legacy credit fields are NaN for these equity-only inputs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CremersDriessenMaenhoutOptionCreditAnalytics<T: Real> {
    pub diffusive_credit_spread_bps: T,
    pub jump_skew_credit_spread_bps: T,
    pub systematic_jump_premium_share: T,
    pub total_option_implied_spread_bps: T,
}

/// [Cremers, Driessen and Maenhout](https://netspar.nl/assets/uploads/driessen05028_revised_oktober_2006.pdf#page=7)
/// calibrate firm-value dynamics, default risk and jump sizes. The two
/// option pairs identify a [volatility difference](CremersDriessenMaenhoutOptionCreditSpec::firm_minus_market_put_volatility)
/// but cannot identify credit components or their share.
pub fn evaluate_cremers_driessen_maenhout_option_skew_credit_spread<T: Real>(
    _spec: &CremersDriessenMaenhoutOptionCreditSpec<T>,
) -> CremersDriessenMaenhoutOptionCreditAnalytics<T> {
    let nan = T::from_f64(f64::NAN);
    CremersDriessenMaenhoutOptionCreditAnalytics {
        diffusive_credit_spread_bps: nan,
        jump_skew_credit_spread_bps: nan,
        systematic_jump_premium_share: nan,
        total_option_implied_spread_bps: nan,
    }
}
/// Specification for the Coval, Jurek & Stafford (2009, *American Economic
/// Review* 99(3), 628–666) "Economic Catastrophe Bonds" model comparing
/// senior CDO tranches against rating-matched single-name corporate bonds
/// and deep OTM index put options.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CovalJurekStaffordCatastropheTrancheSpec<T: Real> {
    /// Physical expected tranche default loss rate $EL^{\mathbb{P}}$ in bps (e.g., `28.0`).
    pub physical_expected_loss_bps: T,
    /// Compatibility input. Crash exposure is specified directly.
    pub asset_pool_correlation: T,
    /// Arrow–Debreu state-price multiplier in deep market crash states $M_{\text{crash}}$ (e.g., `4.6`).
    pub crash_state_price_multiplier: T,
    /// Compatibility input. One option skew cannot recover the state-price curve.
    pub index_put_skew_wedge: T,
    /// Compatibility input. The supplied loss is already tranche-specific.
    pub tranche_attachment_point: T,
}

/// Analytics returned by [`evaluate_coval_jurek_stafford_economic_catastrophe_tranche`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CovalJurekStaffordCatastropheTrancheAnalytics<T: Real> {
    /// One-year actuarial comparison spread in bp.
    pub rating_matched_single_name_spread_bps: T,
    /// One-year crash-state scenario premium in bp.
    pub catastrophe_tranche_fair_spread_bps: T,
    /// Excess systematic catastrophe risk premium over rating-matched bond in bps.
    pub catastrophe_systematic_wedge_bps: T,
    /// State-price multiple of physical expected loss, NaN at zero physical loss.
    pub risk_neutral_to_physical_loss_multiple: T,
}

/// Limiting state-price scenario from the payoff argument of
/// [Coval, Jurek and Stafford](https://stanford.edu/~piazzesi/Reading/Coval2009.pdf#page=6).
/// The comparison bond loses independently of the pricing kernel. All
/// tranche losses occur in crash states with the specified normalized
/// state price. A single annual premium on original face and protection
/// settle together. Neither the loading nor a full state-price curve can
/// be inferred from correlation, attachment and one quoted skew.
pub fn evaluate_coval_jurek_stafford_economic_catastrophe_tranche<T: Real>(
    spec: &CovalJurekStaffordCatastropheTrancheSpec<T>,
) -> CovalJurekStaffordCatastropheTrancheAnalytics<T> {
    let loss = spec.physical_expected_loss_bps;
    let price = spec.crash_state_price_multiplier;
    let nan = T::from_f64(f64::NAN);
    let mut report = CovalJurekStaffordCatastropheTrancheAnalytics {
        rating_matched_single_name_spread_bps: nan,
        catastrophe_tranche_fair_spread_bps: nan,
        catastrophe_systematic_wedge_bps: nan,
        risk_neutral_to_physical_loss_multiple: nan,
    };
    if loss.all_lanes_finite() && (0. ..=10_000.).contains(&loss.val()) {
        report.rating_matched_single_name_spread_bps = loss;
        if price.all_lanes_finite() && price.val() >= 0. && loss.val() * price.val() <= 10_000. {
            report.catastrophe_tranche_fair_spread_bps = loss * price;
            report.catastrophe_systematic_wedge_bps = loss * (price - T::one());
            if loss.val() > 0. {
                report.risk_neutral_to_physical_loss_multiple = price;
            }
        }
    }
    report
}
/// Configuration for Giesecke (2004) correlated default with incomplete information CDO model.
///
/// Reference: Giesecke, K. (2004), "Correlated Default with Incomplete Information",
/// *Journal of Banking & Finance* 28(7), 1521–1545.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GieseckeIncompleteInformationCorrelatedDefaultCdoConfig<T: Real> {
    /// Asset volatility `sigma_A` of the obligor log-asset process.
    pub asset_volatility: T,
    /// Exponential rate parameter `lambda_b` of the unobserved random default barrier `D_i = -E_i / lambda_b`.
    pub random_barrier_rate_lambda: T,
    /// Historical running-minimum asset log-drawdown `m_t <= 0` observed by bondholders.
    pub observed_running_min_drawdown: T,
    /// Clayton dependence parameter. Zero gives independent barriers.
    pub barrier_frailty_clayton_theta: T,
    /// Maturity horizon `T` in years.
    pub horizon_years: T,
}

/// Tranche point for [`GieseckeIncompleteInformationCorrelatedDefaultCdoReport`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GieseckeIncompleteInformationTranchePoint<T: Real> {
    /// Tranche detachment fraction `u_k`.
    pub detachment_point: T,
    /// NaN. The conditional portfolio loss distribution is unspecified.
    pub incomplete_info_expected_loss: T,
    /// NaN. No known default barriers are supplied.
    pub complete_info_benchmark_loss: T,
}

/// Output report for [`evaluate_giesecke_incomplete_information_correlated_default_cdo`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GieseckeIncompleteInformationCorrelatedDefaultCdoReport<T: Real> {
    /// Marginal single-obligor default probability conditional on surviving `m_t`.
    pub conditional_marginal_default_prob: T,
    /// Relative jump in barrier hazard per unit of new drawdown after a peer default.
    pub bayesian_barrier_contagion_multiplier: T,
    /// Zero-recovery annualized zero-coupon yield spread in bp, NaN at expiry.
    pub short_maturity_incomplete_info_spread_bps: T,
    /// 4-tranche loss profile (`u_k in {0.03, 0.07, 0.15, 0.30}`).
    pub tranche_profile: [GieseckeIncompleteInformationTranchePoint<T>; 4],
}

// M(z) − M(z+a). For small positive a, integrate −M′ on the
// short interval so the difference survives even when z+a rounds to z.
fn barrier_mills_drop<T: Real>(z: T, a: T) -> T {
    if z.val() >= 4. && a.val() < z.val() {
        return a * normal_mills_tail_slope(z, z + a);
    }
    if a.val() >= 0.25 {
        return normal_mills_ratio_ad(z) - normal_mills_ratio_ad(z + a);
    }
    let mut sum = T::zero();
    for (node, weight) in ql_math::quadrature::gauss_legendre(8).unit_interval() {
        let x = z + a * node;
        sum += (-x).mul_add(normal_mills_ratio_ad(x), T::one()) * weight;
    }
    a * sum
}

/// [Giesecke (2004), §§4–5](https://kaygiesecke.com/pdfs/import-20261109-paper1.pdf#page=17).
/// Current log asset value is zero and future log changes are driftless
/// Brownian increments. Conditional on the firm's own survival to low m,
/// the exponential barrier lies an independent exponential distance below m.
/// With v = σ√T and z = −m/v, reflection gives the marginal default
/// probability 2φ(z) times the drop in the Gaussian Mills ratio over λv.
///
/// The yield uses the same law under a zero-recovery pricing scenario.
/// Separately, a peer default changes the Clayton posterior survival from
/// a joint CDF ratio to its (1+θ) power (Corollary 5.2). This multiplies
/// the local barrier hazard per unit of new drawdown.
pub fn evaluate_giesecke_incomplete_information_correlated_default_cdo<T: Real>(
    cfg: &GieseckeIncompleteInformationCorrelatedDefaultCdoConfig<T>,
) -> GieseckeIncompleteInformationCorrelatedDefaultCdoReport<T> {
    let sigma = cfg.asset_volatility;
    let rate = cfg.random_barrier_rate_lambda;
    let low = cfg.observed_running_min_drawdown;
    let theta = cfg.barrier_frailty_clayton_theta;
    let t = cfg.horizon_years;
    let nan = T::from_f64(f64::NAN);
    let mut report = GieseckeIncompleteInformationCorrelatedDefaultCdoReport {
        conditional_marginal_default_prob: nan,
        bayesian_barrier_contagion_multiplier: nan,
        short_maturity_incomplete_info_spread_bps: nan,
        tranche_profile: [0.03, 0.07, 0.15, 0.30].map(|u| {
            GieseckeIncompleteInformationTranchePoint {
                detachment_point: T::from_f64(u),
                incomplete_info_expected_loss: nan,
                complete_info_benchmark_loss: nan,
            }
        }),
    };
    if ![sigma, rate, low, theta, t]
        .iter()
        .all(Real::all_lanes_finite)
        || sigma.val() < 0.
        || rate.val() <= 0.
        || low.val() > 0.
        || theta.val() < 0.
        || t.val() < 0.
    {
        return report;
    }
    report.bayesian_barrier_contagion_multiplier = theta + 1.;
    report.conditional_marginal_default_prob = T::zero();
    if t.val() == 0. {
        return report;
    }
    let v = sigma * t.sqrt();
    // Beyond 64 deviations even division by the smallest positive
    // year fraction cannot bring the annualized tail into range.
    if low.val() < -64. * v.val() {
        report.short_maturity_incomplete_info_spread_bps = T::zero();
        return report;
    }
    let z = if v.val() > 0. { -low / v } else { T::zero() };
    let a = rate * v;
    let density = norm_pdf(z) * 2.;
    let drop = barrier_mills_drop(z, a);
    let pd = density * drop;
    report.conditional_marginal_default_prob = pd;
    if z.val() > 35. {
        // Here −log(1−PD) = PD to machine precision. Apply annualization
        // before taking the exponential to keep subnormal probabilities.
        let log_density = -(z * z) * 0.5 - t.ln() + 10_000_f64.ln();
        report.short_maturity_incomplete_info_spread_bps =
            log_density.exp() * std::f64::consts::FRAC_2_PI.sqrt() * drop;
        return report;
    }
    let log_survival = if pd.val() <= 0.5 {
        (-pd).ln_1p()
    } else if z.val() == 0. && a.val().is_infinite() {
        T::from_f64(std::f64::consts::FRAC_2_PI.ln() * 0.5) - rate.ln() - sigma.ln() - t.ln() * 0.5
    } else {
        // Compute survival directly when default is nearly certain.
        ((z * std::f64::consts::FRAC_1_SQRT_2).erf() + density * normal_mills_ratio_ad(z + a)).ln()
    };
    report.short_maturity_incomplete_info_spread_bps = -log_survival * 10_000. / t;
    report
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

/// Continuous lower barrier with zero dividends and face value equal to
/// 1.12 times the barrier. Equity is a down-and-out call struck at face.
/// Debt is priced separately with a 45% loss of face paid at maturity
/// following a barrier hit. These claims need not sum to firm value.
pub fn evaluate_ericsson_reneby_barrier_corporate_security<S: Real>(
    spec: &EricssonRenebyCorporateSecuritySpec<S>,
) -> EricssonRenebyCorporateSecurityMetrics<S> {
    let v0 = spec.firm_asset_value;
    let vb = spec.default_barrier_value;
    let sig = spec.asset_volatility;
    let r = spec.risk_free_rate;
    let t = spec.debt_maturity_years;
    let pv_face = vb * 1.12 * (-r * t).exp();
    let width = sig * t.sqrt();
    let (p_def, equity_val) = if v0.val() <= vb.val() {
        (S::one(), S::zero())
    } else if width.val() == 0. {
        if (v0 / vb).ln().val() + (r * t).val() <= 0. {
            (S::one(), S::zero())
        } else {
            (S::zero(), (v0 - pv_face).max_val(S::zero()))
        }
    } else {
        let x = (v0 / vb).ln();
        let masses = |sign: f64| {
            single_barrier_probabilities(
                x,
                (r + sig * sig * sign) * t,
                width,
                S::from_f64(1.12_f64.ln()),
                true,
            )
        };
        let (hit, _, _, cash) = masses(-0.5);
        let (_, _, _, asset) = masses(0.5);
        (hit, (v0 * asset - pv_face * cash).max_val(S::zero()))
    };
    let loss = p_def * 0.45;
    let debt_val = pv_face * (S::one() - loss);
    let spread_bps = -(-loss).ln_1p() * 10000. / t;

    EricssonRenebyCorporateSecurityMetrics {
        first_passage_default_prob: p_def,
        down_and_out_equity_value: equity_val,
        risky_debt_value: debt_val,
        credit_yield_spread_bps: spread_bps,
    }
}

/// Input specification for the Hull, Predescu & White (2010) structural
/// first-passage asset-correlation CDO tranche valuation model.
///
/// Reference: Hull, J., Predescu, M., & White, A. (2010), "The Valuation of
/// Correlation-Dependent Credit Derivatives Using a Structural Model,"
/// *Journal of Credit Risk* 6(3).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HullPredescuWhiteStructuralCdoSpec<S> {
    /// Five-year single-name first-passage default probability $p_{\text{def}} \in [0, 1]$.
    pub unconditional_default_prob: S,
    /// Baseline structural asset correlation $\rho_0 \in [0, 1]$.
    pub baseline_asset_correlation: S,
    /// Exogenous downside stress correlation increment $\Delta \rho_{\text{stress}} \ge 0$.
    pub systemic_stress_corr_increment: S,
    /// Realized systemic factor draw $Z_m$ (negative in downturns).
    pub systemic_factor_realization: S,
    /// Tranche attachment point $K_A \in [0, 1)$.
    pub attachment_point: S,
    /// Loss given default $LGD \in [0, 1]$.
    pub loss_given_default: S,
}

/// Analytical outputs from [`evaluate_hull_predescu_white_structural_passage_cdo_tranche`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HullPredescuWhiteStructuralCdoMetrics<S> {
    /// Scenario asset correlation ρ₀ + Δρ, at most one.
    pub effective_structural_correlation: S,
    /// Conditional portfolio loss fraction $L(Z_m)$ under first-passage threshold.
    pub conditional_portfolio_loss: S,
    /// Conditional tranche loss fraction $ETL_{\text{structural}} \in [0, 1]$.
    pub structural_tranche_expected_loss: S,
    /// Conditional single-period spread (in bps p.a. over $T = 5$ years).
    pub structural_tranche_spread_bps: S,
}

/// One monitoring interval in [Hull, Predescu & White (2010), sections
/// 2.2–2.3](https://www-2.rotman.utoronto.ca/~hull/downloadablepublications/StructuralModel.pdf#page=10).
/// Calibrate the single discrete barrier to the supplied five-year default
/// probability. The specified stress increment shifts asset correlation
/// for this scenario. The market draw then conditions the Gaussian shock.
///
/// In the homogeneous large-pool limit, clip conditional loss to the
/// layer ending at min(A + 4%, 100%). At zero interest, midperiod default
/// leaves half the fee on the lost face. Invalid inputs return NaNs.
pub fn evaluate_hull_predescu_white_structural_passage_cdo_tranche<S: Real>(
    spec: &HullPredescuWhiteStructuralCdoSpec<S>,
) -> HullPredescuWhiteStructuralCdoMetrics<S> {
    let (p, rho0, increment, z, a, g) = (
        spec.unconditional_default_prob,
        spec.baseline_asset_correlation,
        spec.systemic_stress_corr_increment,
        spec.systemic_factor_realization,
        spec.attachment_point,
        spec.loss_given_default,
    );
    if ![p, rho0, increment, z, a, g]
        .iter()
        .all(S::all_lanes_finite)
        || !(0. ..=1.).contains(&p.val())
        || !(0. ..=1.).contains(&g.val())
        || !(0. ..1.).contains(&a.val())
        || rho0.val() < 0.
        || increment.val() < 0.
        || rho0.val() + increment.val() > 1.
    {
        let nan = S::from_f64(f64::NAN);
        return HullPredescuWhiteStructuralCdoMetrics {
            effective_structural_correlation: nan,
            conditional_portfolio_loss: nan,
            structural_tranche_expected_loss: nan,
            structural_tranche_spread_bps: nan,
        };
    }
    let rho = rho0 + increment;
    let (zero, one) = (S::zero(), S::one());
    let pd = if rho.val() == 0. && !rho.has_nonzero_derivative_lanes() {
        p
    } else if p.val() == 0. || p.val() == 1. {
        S::from_f64(p.val())
    } else if rho.val() == 1. {
        S::from_f64(f64::from(z.val() < inv_norm_cdf(p.val())))
    } else if z.val() == 0. && !z.has_nonzero_derivative_lanes() {
        norm_cdf(inv_norm_cdf(p) / (one - rho).sqrt())
    } else {
        norm_cdf(conditional_threshold(p, rho, -z))
    };
    let loss = g * pd;
    let width = (one - a).min_val(S::from_f64(0.04));
    let layer = ((loss - a) / width).max_val(zero).min_val(one);
    HullPredescuWhiteStructuralCdoMetrics {
        effective_structural_correlation: rho,
        conditional_portfolio_loss: loss,
        structural_tranche_expected_loss: layer,
        structural_tranche_spread_bps: layer * 2000. / (one - layer * 0.5),
    }
}

/// Configuration for the Finger (1999, *RiskMetrics Monitor*, 1999(Q1), 14–33)
/// conditional one-factor CreditMetrics large-portfolio approximation and finite-pool
/// granularity adjustment CDO model (`evaluate_finger_one_factor_creditmetrics_cdo_granularity`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FingerCreditMetricsGranularityCdoSpec<S> {
    /// Obligor unconditional 5-year default probability $p$ (e.g., 0.042).
    pub obligor_default_probability: S,
    /// Common pairwise asset correlation in [0, 1].
    pub asset_factor_correlation: S,
    /// Effective number of obligors in the finite pool $N_{\text{eff}}$ (e.g., 125.0).
    pub effective_obligor_count: S,
    /// Compatibility input. Aggregate loss variance is independent of attachment.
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
    /// NaN. No premium-leg terms or loss history are supplied.
    pub infinite_pool_senior_spread_bps: S,
    /// NaN. A finite-pool variance does not determine a running premium.
    pub granularity_adjusted_senior_spread_bps: S,
}

impl<S: Real> FingerCreditMetricsGranularityCdoSpec<S> {
    fn variances(&self) -> (S, S) {
        let p = self.obligor_default_probability;
        let rho = self.asset_factor_correlation;
        let n = self.effective_obligor_count;
        let lgd = self.loss_given_default;
        if ![p, rho, n, lgd].iter().all(Real::all_lanes_finite)
            || [p, rho, lgd].iter().any(|x| !(0. ..=1.).contains(&x.val()))
            || n.val() < 1.
        {
            let nan = S::from_f64(f64::NAN);
            return (nan, nan);
        }
        // Both variances are invariant under exchanging default and survival.
        let q = p.min_val(S::one() - p);
        let bernoulli = q * (S::one() - q);
        let (covariance, residual) = if rho.val() == 1. {
            (bernoulli, S::zero())
        } else if q.val() == 0. {
            (S::zero(), bernoulli)
        } else {
            let x = inv_norm_cdf(q);
            if let Some(cov) = local_default_covariance(x, rho) {
                (cov, bernoulli - cov)
            } else if rho.val() > 0.75 {
                // One name defaults and the other survives.
                let mixed = bivariate_normal_cdf(x, -x, -rho);
                (bernoulli - mixed, mixed)
            } else {
                let pair = bivariate_normal_cdf(x, x, rho);
                (pair - q * q, q - pair)
            }
        };
        (
            lgd * lgd * covariance.max_val(S::zero()),
            lgd * lgd * residual / n,
        )
    }

    /// Five-year standard deviation of loss per unit pool notional.
    /// Add the common and idiosyncratic variances before the square root
    /// so the correlation derivative survives at independence.
    pub fn finite_pool_loss_std(&self) -> S {
        let (common, residual) = self.variances();
        let variance = common + residual;
        if variance.val() == 0. {
            S::zero()
        } else {
            variance.sqrt()
        }
    }
}

/// Homogeneous CreditMetrics variance split. Two distinct obligors
/// default together with probability Φ₂(Φ⁻¹(p), Φ⁻¹(p), ρ). Same-name
/// pairs have weight 1/N. Maturity losses alone give no senior spread.
pub fn evaluate_finger_one_factor_creditmetrics_cdo_granularity<S: Real>(
    spec: &FingerCreditMetricsGranularityCdoSpec<S>,
) -> FingerCreditMetricsGranularityCdoMetrics<S> {
    let (common, residual) = spec.variances();
    let nan = S::from_f64(f64::NAN);
    FingerCreditMetricsGranularityCdoMetrics {
        asymptotic_infinite_pool_loss_std: if common.val() == 0. {
            S::zero()
        } else {
            common.sqrt()
        },
        finite_pool_granularity_variance: residual,
        infinite_pool_senior_spread_bps: nan,
        granularity_adjusted_senior_spread_bps: nan,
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
    /// Inter-sector factor correlation $\rho_{\text{inter}} \in (0, 1]$.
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

/// Pykhtin (2004) second-order quantile expansion. Assumes homogeneous,
/// equally sized sectors, equally weighted obligors, equicorrelated sector
/// factors and fixed 60% LGD. Effective counts parameterize pair weights.
/// The 99.9% adjustment is signed and assumes a small residual variance.
pub fn evaluate_pykhtin_multi_factor_gaussian_copula_granularity_cdo<S: Real>(
    spec: &PykhtinMultiFactorCdoSpec<S>,
) -> PykhtinMultiFactorCdoMetrics<S> {
    let p = spec.portfolio_default_probability;
    let rho_in = spec.intra_sector_correlation;
    let rho_ex = spec.inter_sector_correlation;
    let w_sec = S::one() / spec.effective_sector_count;
    let hhi = S::one() / spec.effective_obligor_count;
    let rho_eff = rho_in * (rho_ex + (S::one() - rho_ex) * w_sec);
    let lgd = S::from_f64(0.60);
    let sectors = SectorRisk {
        share: w_sec,
        sector_variance: rho_in * (S::one() - rho_ex),
        name_variance: S::one() - rho_in,
    };
    let (q, _, pykhtin_adj) = asrf_tail(
        p,
        rho_eff,
        S::from_f64(0.999),
        hhi,
        Some(sectors),
        lgd,
        S::zero(),
    );
    let q_1f = lgd * q;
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
/// charge and finite-sample Herfindahl quantile correction for homogeneous
/// loans. The 0.35 LGD stress multiplier is a scenario assumption held
/// fixed when differentiating the conditional loss in the expansion.
/// Stressed LGD above par is outside this bounded model and returns NaNs.
#[inline]
pub fn evaluate_gordy_asymptotic_single_risk_factor_portfolio_invariant_cdo<S: Real>(
    spec: &GordyAsrfPortfolioInvariantCdoSpec<S>,
) -> GordyAsrfPortfolioInvariantCdoMetrics<S> {
    let pd = spec.unconditional_default_probability;
    let lgd = spec.loss_given_default;
    let rho = spec.systemic_asset_correlation;
    let hhi = spec.herfindahl_exposure_index;
    let g_lgd = spec.systematic_lgd_sensitivity;
    if ![pd, lgd, rho, hhi, g_lgd]
        .iter()
        .all(Real::all_lanes_finite)
        || [pd, lgd, rho, hhi]
            .iter()
            .any(|x| !(0. ..=1.).contains(&x.val()))
        || g_lgd.val() < 0.
        || lgd.val() * (1. + g_lgd.val() * rho.val().sqrt() * 0.35) > 1.
    {
        let nan = S::from_f64(f64::NAN);
        return GordyAsrfPortfolioInvariantCdoMetrics {
            asymptotic_conditional_tail_loss: nan,
            unexpected_loss_capital_charge: nan,
            herfindahl_granularity_addon: nan,
            total_finite_portfolio_capital: nan,
        };
    }
    let stress = g_lgd * rho.sqrt() * 0.35;
    let stressed_lgd = lgd * (S::one() + stress);
    let (q, excess, gran_addon) = asrf_tail(
        pd,
        rho,
        S::from_f64(0.999),
        hhi,
        None,
        stressed_lgd,
        S::zero(),
    );
    let asymp_loss = stressed_lgd * q;
    let ul_cap = lgd * (excess + stress * q);
    let total_cap = ul_cap + gran_addon;

    GordyAsrfPortfolioInvariantCdoMetrics {
        asymptotic_conditional_tail_loss: asymp_loss,
        unexpected_loss_capital_charge: ul_cap,
        herfindahl_granularity_addon: gran_addon,
        total_finite_portfolio_capital: total_cap,
    }
}
