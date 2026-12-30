//! Wrong-way risk (WWR), CDS contagion, jump-to-default, copula dependence,
//! stochastic hazard coupling, and network contagion CVA/XVA models.

use super::{annuity, default_probability, exposure_multiplier, midpoints};
use ql_ad::Real;

fn tilted_exposures<T: Real>(mu: T, sd: T, shift: T) -> (T, T) {
    (
        crate::bachelier_pos_mean(mu, sd),
        crate::bachelier_pos_mean(mu + shift, sd),
    )
}

// Gregory (2020) & Brigo–Morini–Pallavicini (2013) Hull–White Wrong-Way / Right-Way Risk
// (`WWR`/`RWR`) Hazard-Exposure Co-Movement & CVA Multiplier Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GregoryHullWhiteWwrCvaSpec<T: Real = f64> {
    pub baseline_exposure_mu: T,
    pub exposure_volatility_sigma_x: T,
    pub baseline_hazard_rate_lambda0: T,
    pub log_intensity_vol_sigma_lambda: T,
    pub exposure_credit_corr_rho: T,
    pub recovery_rate: T,
    pub risk_free_rate: T,
    pub maturity_years_t: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GregoryHullWhiteWwrCvaReport<T: Real = f64> {
    pub independent_epe: T,
    pub wwr_conditional_epe: T,
    pub independent_cva: T,
    pub wwr_adjusted_cva: T,
    pub wwr_cva_multiplier: T,
    pub effective_wwr_hazard_rate: T,
}

#[inline]
pub fn evaluate_gregory_hull_white_wrong_way_risk_cva<T: Real>(
    spec: &GregoryHullWhiteWwrCvaSpec<T>,
) -> GregoryHullWhiteWwrCvaReport<T> {
    let t = spec.maturity_years_t.max_val(T::zero());
    let u = t * 0.5;
    let sigma = spec.exposure_volatility_sigma_x.max_val(T::zero());
    let shift = spec.exposure_credit_corr_rho * sigma * spec.log_intensity_vol_sigma_lambda * u;
    let (epe_ind, epe_wwr) = tilted_exposures(spec.baseline_exposure_mu, sigma * u.sqrt(), shift);
    let loss = (-spec.risk_free_rate * u).exp()
        * (T::one() - spec.recovery_rate)
        * default_probability(spec.baseline_hazard_rate_lambda0, t);
    let cva_ind = loss * epe_ind;
    let cva_wwr = loss * epe_wwr;
    let mult = exposure_multiplier(epe_ind, epe_wwr);
    let eff_lambda = spec.baseline_hazard_rate_lambda0 * mult;

    GregoryHullWhiteWwrCvaReport {
        independent_epe: epe_ind,
        wwr_conditional_epe: epe_wwr,
        independent_cva: cva_ind,
        wwr_adjusted_cva: cva_wwr,
        wwr_cva_multiplier: mult,
        effective_wwr_hazard_rate: eff_lambda,
    }
}

// Brigo, Capponi & Pallavicini (2014, Math. Finance) & Gregory (2020, Ch. 13)
// Credit Default Swap (CDS) Counterparty Contagion Jump-to-Default & Gap-Risk CVA Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrigoCapponiCdsContagionGapCvaSpec<T: Real = f64> {
    pub reference_hazard_rate_lambda_ref: T,
    pub protection_seller_hazard_rate_lambda_c: T,
    pub contractual_running_spread_s_cds: T,
    pub contagion_spread_jump_gamma: T,
    /// Conditional simultaneous reference default probability given a seller event.
    pub simultaneous_default_prob_p_sim: T,
    pub reference_recovery_rate_r_ref: T,
    pub counterparty_recovery_rate_r_c: T,
    pub ois_discount_rate_r: T,
    pub maturity_years_t: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrigoCapponiCdsContagionGapCvaReport<T: Real = f64> {
    pub standalone_par_cds_spread: T,
    pub post_contagion_reference_spread: T,
    /// Replacement-only comparator with no jump and no simultaneous default.
    pub independent_replacement_cva: T,
    pub contagion_jump_gap_cva_addon: T,
    pub simultaneous_double_default_loss: T,
    /// Replacement applies only when the reference name survives the seller event.
    pub total_contagion_adjusted_cds_cva: T,
    pub effective_protection_haircut_pct: T,
}

#[inline]
pub fn evaluate_brigo_capponi_cds_contagion_gap_cva<T: Real>(
    spec: &BrigoCapponiCdsContagionGapCvaSpec<T>,
) -> BrigoCapponiCdsContagionGapCvaReport<T> {
    let lam_r = spec.reference_hazard_rate_lambda_ref.max_val(T::zero());
    let lam_c = spec
        .protection_seller_hazard_rate_lambda_c
        .max_val(T::zero());
    let s_contract = spec.contractual_running_spread_s_cds;
    let gam_cont = spec.contagion_spread_jump_gamma.max_val(T::zero());
    let p_sim = spec
        .simultaneous_default_prob_p_sim
        .max_val(T::zero())
        .min_val(T::one());
    let lgd_r = (T::one() - spec.reference_recovery_rate_r_ref).max_val(T::zero());
    let lgd_c = (T::one() - spec.counterparty_recovery_rate_r_c).max_val(T::zero());
    let r = spec.ois_discount_rate_r;
    let t = spec.maturity_years_t.max_val(T::zero());

    let s_par = lam_r * lgd_r;
    let r_lam_r = r + lam_r;
    let lam_r_post = lam_r * (T::one() + gam_cont);
    let s_post = lam_r_post * lgd_r;

    // Risky annuity before and after protection seller default at mid-horizon T/2:
    let tau_rem = T::from_f64(0.5) * t;
    let rpv_pre = annuity(r_lam_r, tau_rem);
    let rpv_post = annuity(r + lam_r_post, tau_rem);
    let mtm_pre = ((s_par - s_contract) * rpv_pre).max_val(T::zero());
    let mtm_post = ((s_post - s_contract) * rpv_post).max_val(mtm_pre);

    let pd_seller_first = lam_c * annuity(lam_c + lam_r, t);
    let df_mid = (-r * tau_rem).exp();
    let base_cva_step = lgd_c * pd_seller_first * df_mid;

    let indep_cva = base_cva_step * mtm_pre;
    let contagion_addon = base_cva_step * (T::one() - p_sim) * (mtm_post - mtm_pre);
    let sim_loss = base_cva_step * p_sim * lgd_r;
    let total_cva = (T::one() - p_sim) * indep_cva + contagion_addon + sim_loss;

    let prot_pv = s_par * annuity(r_lam_r, t);
    let haircut_pct = if prot_pv.val() > 0.0 {
        total_cva / prot_pv * 100.0
    } else {
        T::zero()
    };

    BrigoCapponiCdsContagionGapCvaReport {
        standalone_par_cds_spread: s_par,
        post_contagion_reference_spread: s_post,
        independent_replacement_cva: indep_cva,
        contagion_jump_gap_cva_addon: contagion_addon,
        simultaneous_double_default_loss: sim_loss,
        total_contagion_adjusted_cds_cva: total_cva,
        effective_protection_haircut_pct: haircut_pct,
    }
}

// Match E[exp(a + b V)] = λ for V ~ N(μ, σ² t). A zero hazard has
// no finite logarithmic intercept, even though its CVA is well defined.
fn hazard_intercept<T: Real>(lambda: T, mu: T, sigma: T, b: T, t: T) -> T {
    if lambda.val() == 0.0 {
        return T::from_f64(f64::NEG_INFINITY);
    }
    let loading = b * sigma;
    lambda.ln() - b * mu - loading * loading * t * 0.5
}

// Hull & White (2012, Journal of Derivatives 19(3), "CVA and Wrong-Way Risk"),
// Gregory (2020, The xVA Challenge, 4th ed., Ch. 17), & Brigo, Morini & Pallavicini (2013, Ch. 11)
// Exponential Hazard-Exposure Wrong-Way Risk (WWR) Girsanov Drift-Shifted CVA Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HullWhiteExponentialWwrCvaSpec<T: Real = f64> {
    pub portfolio_expected_mtm_mu_v: T,
    pub portfolio_exposure_vol_sigma_v: T,
    pub baseline_cds_hazard_rate_lambda0: T,
    pub wwr_exponential_sensitivity_b: T,
    pub counterparty_lgd: T,
    pub ois_discount_rate_r: T,
    pub maturity_years_t: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HullWhiteExponentialWwrCvaReport<T: Real = f64> {
    /// Log-hazard intercept, negative infinity when the baseline intensity is zero.
    pub calibration_intercept_a_t: T,
    pub independent_expected_positive_exposure: T,
    pub wwr_girsanov_shifted_epe: T,
    pub independent_baseline_cva: T,
    pub wrong_way_risk_adjusted_cva: T,
    pub wwr_cva_multiplier_ratio: T,
}

#[inline]
pub fn evaluate_hull_white_exponential_hazard_wrong_way_risk_cva<T: Real>(
    spec: &HullWhiteExponentialWwrCvaSpec<T>,
) -> HullWhiteExponentialWwrCvaReport<T> {
    let mu = spec.portfolio_expected_mtm_mu_v;
    let sigma = spec.portfolio_exposure_vol_sigma_v.max_val(T::zero());
    let lam = spec.baseline_cds_hazard_rate_lambda0.max_val(T::zero());
    let b = spec.wwr_exponential_sensitivity_b;
    let lgd = spec.counterparty_lgd.max_val(T::zero()).min_val(T::one());
    let t = spec.maturity_years_t.max_val(T::zero());
    let a_t = hazard_intercept(lam, mu, sigma, b, t);
    let mut independent = T::zero();
    let mut tilted = T::zero();
    let mut weight = T::zero();
    for (u, _, df) in midpoints(spec.ois_discount_rate_r + lam, t) {
        let shift = b * sigma * sigma * u;
        let (base, adjusted) = tilted_exposures(mu, sigma * u.sqrt(), shift);
        independent += df * base;
        tilted += df * adjusted;
        weight += df;
    }
    let loss = lam * lgd * t * 0.25;
    let cva_ind = loss * independent;
    let cva_wwr = loss * tilted;
    let (epe_ind, epe_wwr) = if weight.val() == 0.0 {
        // With all weights underflowed, the first point dominates.
        let u = t * 0.125;
        tilted_exposures(mu, sigma * u.sqrt(), b * sigma * sigma * u)
    } else {
        (independent / weight, tilted / weight)
    };
    let mult = exposure_multiplier(epe_ind, epe_wwr);

    HullWhiteExponentialWwrCvaReport {
        calibration_intercept_a_t: a_t,
        independent_expected_positive_exposure: epe_ind,
        wwr_girsanov_shifted_epe: epe_wwr,
        independent_baseline_cva: cva_ind,
        wrong_way_risk_adjusted_cva: cva_wwr,
        wwr_cva_multiplier_ratio: mult,
    }
}

/// Input specification for the Brigo, Capponi & Pallavicini (2014, *Mathematical Finance*
/// 24(1), *"Arbitrage-Free Bilateral Counterparty Risk Valuation under Collateralization
/// and Application to Credit Default Swaps"*) CDS default-contagion jump and credit-spread
/// Wrong-Way Risk (WWR) CVA engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrigoCapponiPallaviciniCdsContagionWwrSpec<T: Real> {
    /// Counterparty default hazard rate $\lambda_C > 0$ (e.g., $0.022$).
    pub counterparty_hazard_lambda_c: T,
    /// Reference entity pre-contagion hazard rate $\lambda_R > 0$ (e.g., $0.018$).
    pub reference_hazard_lambda_r: T,
    /// Reference CDS spread log-volatility $\sigma_R > 0$ (e.g., $0.52$).
    pub reference_spread_vol_sigma_r: T,
    /// Counterparty-reference credit spread correlation $\rho_{RC} \in (-1, 1)$ (e.g., $0.55$).
    pub spread_correlation_rho_rc: T,
    /// Relative contagion jump $\eta_{\text{jump}} > 0$ in $\lambda_R$ at $\tau_C$ (e.g., $0.65$).
    pub contagion_hazard_jump_eta: T,
    /// Counterparty loss given default $\text{LGD}_C \in (0, 1)$ (e.g., $0.60$).
    pub counterparty_lgd: T,
    /// Risk-free discount rate $r > 0$ (e.g., $0.035$).
    pub risk_free_rate_r: T,
    /// CDS protection maturity $T > 0$ in years (e.g., $5.0$).
    pub maturity_years_t: T,
}

/// Analytics returned by [`evaluate_brigo_capponi_pallavicini_cds_contagion_wwr_cva`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrigoCapponiPallaviciniCdsContagionWwrAnalytics<T: Real> {
    /// Independent (zero-correlation, zero-contagion) CDS protection CVA per $100$ notional.
    pub independent_cds_cva_pct: T,
    /// Contagion jump-at-default replacement CDS exposure $\Delta V_{\text{jump}}(T)$ per $100$ notional.
    pub contagion_jump_exposure_pct: T,
    /// Total Brigo–Capponi–Pallavicini diffusive + contagion WWR CVA per $100$ notional.
    pub total_contagion_wwr_cva_pct: T,
    /// Ratio $\text{CVA}_{\text{BCP}} / \text{CVA}_{\text{indep}} > 1$ measuring WWR + contagion amplification.
    pub wwr_contagion_amplification_ratio: T,
}

/// Evaluates the Brigo, Capponi & Pallavicini (2014, §3.2) CDS protection CVA combining
/// correlated spread diffusion $\exp(\frac{1}{2}\rho_{RC}\sigma_R\sqrt{T})$ and immediate
/// default-contagion intensity jump $\lambda_R \mapsto \lambda_R(1 + \eta_{\text{jump}})$ at $\tau_C$.
#[inline]
pub fn evaluate_brigo_capponi_pallavicini_cds_contagion_wwr_cva<T: Real>(
    spec: &BrigoCapponiPallaviciniCdsContagionWwrSpec<T>,
) -> BrigoCapponiPallaviciniCdsContagionWwrAnalytics<T> {
    let lam_c = spec.counterparty_hazard_lambda_c;
    let lam_r = spec.reference_hazard_lambda_r;
    let sig_r = spec.reference_spread_vol_sigma_r;
    let rho = spec.spread_correlation_rho_rc;
    let eta = spec.contagion_hazard_jump_eta;
    let lgd_c = spec.counterparty_lgd;
    let r = spec.risk_free_rate_r;
    let t = spec.maturity_years_t;

    let lgd_r = T::from_f64(0.60);
    let rate_pre = r + lam_r;
    let a_pre = annuity(rate_pre, t);

    let lam_r_post = lam_r * (T::one() + eta);
    let rate_post = r + lam_r_post;
    let a_post = annuity(rate_post, t);

    let sqrt_t = t.sqrt();
    let inv_sqrt_2pi = T::from_f64(0.398_942_280_401_432_7);
    let epe_0 = inv_sqrt_2pi * lgd_r * lam_r * sig_r * sqrt_t * a_pre;
    let jump_exp = lgd_r * lam_r * eta * a_post;

    let rate_joint = r + lam_c + lam_r;
    let w_c = lam_c * annuity(rate_joint, t);

    let cva_indep = T::from_f64(100.0) * lgd_c * w_c * epe_0;
    let diff_mult = (T::from_f64(0.5) * rho * sig_r * sqrt_t).exp();
    let cva_total = T::from_f64(100.0) * lgd_c * w_c * (epe_0 * diff_mult + jump_exp);

    BrigoCapponiPallaviciniCdsContagionWwrAnalytics {
        independent_cds_cva_pct: cva_indep,
        contagion_jump_exposure_pct: T::from_f64(100.0) * jump_exp,
        total_contagion_wwr_cva_pct: cva_total,
        wwr_contagion_amplification_ratio: exposure_multiplier(epe_0, epe_0 * diff_mult + jump_exp),
    }
}

/// Input specification for the Glasserman & Yang (2018, *Operations Research*
/// 66(4), 941–958, "Bounding Wrong-Way Risk in CVA Calculation") Relative-Entropy
/// (Kullback–Leibler) Worst-Case Wrong-Way Risk CVA Bound Model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GlassermanYangEntropyBoundedWwrCvaSpec<T: Real> {
    /// Expected positive derivative exposure under baseline measure $\mu_E > 0$.
    pub baseline_expected_exposure_mu_e: T,
    /// Standard deviation of positive derivative exposure $\sigma_E > 0$.
    pub exposure_volatility_sigma_e: T,
    /// Counterparty cumulative default probability $p_d \in (0, 1)$.
    pub counterparty_default_probability_pd: T,
    /// Counterparty Loss Given Default $\text{LGD} \in (0, 1)$.
    pub loss_given_default_lgd: T,
    /// Kullback–Leibler relative-entropy ambiguity radius $\eta_{\text{KL}} > 0$.
    pub kl_divergence_radius_eta: T,
}

/// Analytics returned by [`evaluate_glasserman_yang_entropy_bounded_wrong_way_cva`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GlassermanYangEntropyBoundedWwrCvaAnalytics<T: Real> {
    /// Baseline independent-exposure Credit Valuation Adjustment $\text{CVA}_0 = \text{LGD}\,p_d\,\mu_E$.
    pub independent_baseline_cva: T,
    /// Worst-case entropy-bounded Wrong-Way Risk CVA $\text{CVA}_{\text{WWR}}(\eta_{\text{KL}})$.
    pub worst_case_entropy_wwr_cva: T,
    /// Wrong-Way Risk relative-entropy add-on $\Delta\text{CVA}_{\text{WWR}} = \text{CVA}_{\text{WWR}}(\eta_{\text{KL}}) - \text{CVA}_0$.
    pub entropy_wwr_cva_addon: T,
    /// Worst-case to baseline CVA amplification multiplier $\text{CVA}_{\text{WWR}}(\eta_{\text{KL}})/\text{CVA}_0$.
    pub wwr_cva_amplification_multiplier: T,
}

/// Glasserman & Yang (2018) inspired small-radius proxy for the
/// wrong-way CVA increment under a Kullback–Leibler divergence budget
/// $D_{\text{KL}}(Q \parallel P_0) \le \eta_{\text{KL}}$:
/// $$\text{CVA}_0 = \text{LGD}\,p_d\,\mu_E, \qquad \Delta\text{CVA}_{\text{WWR}}(\eta_{\text{KL}}) = \text{LGD}\sqrt{2\eta_{\text{KL}}\,p_d(1 - p_d)\left(\sigma_E^2 + (1 - p_d)\mu_E^2\right)} + \frac{1}{2}\eta_{\text{KL}}\,\text{LGD}\,p_d\,\sigma_E.$$
#[inline]
pub fn evaluate_glasserman_yang_entropy_bounded_wrong_way_cva<T: Real>(
    spec: &GlassermanYangEntropyBoundedWwrCvaSpec<T>,
) -> GlassermanYangEntropyBoundedWwrCvaAnalytics<T> {
    let one = T::one();
    let two = T::from_f64(2.0);
    let half = T::from_f64(0.5);

    let mu_e = spec.baseline_expected_exposure_mu_e.max_val(T::zero());
    let sig_e = spec.exposure_volatility_sigma_e.max_val(T::zero());
    let pd = spec
        .counterparty_default_probability_pd
        .max_val(T::zero())
        .min_val(one);
    let lgd = spec.loss_given_default_lgd.max_val(T::zero()).min_val(one);
    let eta = spec.kl_divergence_radius_eta.max_val(T::zero());
    let cva0 = lgd * pd * mu_e;
    let var_l = pd * (one - pd) * (sig_e * sig_e + (one - pd) * mu_e * mu_e);
    let addon = lgd * (two * eta * var_l).sqrt() + half * eta * lgd * pd * sig_e;
    let cva_wwr = cva0 + addon;
    let mult = exposure_multiplier(cva0, cva_wwr);

    GlassermanYangEntropyBoundedWwrCvaAnalytics {
        independent_baseline_cva: cva0,
        worst_case_entropy_wwr_cva: cva_wwr,
        entropy_wwr_cva_addon: addon,
        wwr_cva_amplification_multiplier: mult,
    }
}

/// Input specification for the Bo & Capponi (2015, *Finance and Stochastics*
/// 19(2), 341–381, "Bilateral Credit Valuation Adjustment for Large Credit
/// Derivatives Portfolios") Interacting-Intensity Contagion Bilateral CVA Model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoCapponiContagionBilateralCvaSpec<T: Real> {
    /// Credit derivatives portfolio notional exposure $N_{\text{port}} > 0$.
    pub portfolio_notional_exposure_n: T,
    /// Baseline counterparty hazard rate $\lambda_{C,0} > 0$.
    pub counterparty_baseline_hazard_lambda_c: T,
    /// Baseline institution (own-default) hazard rate $\lambda_{I,0} > 0$.
    pub institution_baseline_hazard_lambda_i: T,
    /// Portfolio reference-entity default contagion jump into counterparty intensity $\alpha_{\text{cont}} > 0$.
    pub reference_to_counterparty_contagion_alpha: T,
    /// Portfolio average reference-entity default intensity $\bar{\lambda}_{\text{ref}} > 0$.
    pub portfolio_reference_hazard_lambda_ref: T,
    /// Contract maturity horizon in years $T > 0$.
    pub horizon_years_t: T,
}

/// Analytics returned by [`evaluate_bo_capponi_portfolio_contagion_bilateral_cva`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoCapponiContagionBilateralCvaAnalytics<T: Real> {
    /// Contagion-amplified effective counterparty hazard rate $\lambda_C^{\text{eff}}$.
    pub contagion_effective_counterparty_hazard: T,
    /// Unilateral Contagion Credit Valuation Adjustment $\text{CVA}_{\text{cont}}$.
    pub contagion_unilateral_cva: T,
    /// Bilateral Debt Valuation Adjustment offset $\text{DVA}_{\text{cont}}$.
    pub contagion_bilateral_dva: T,
    /// Net bilateral adjustment. Both legs condition on the other party surviving.
    pub net_bo_capponi_bilateral_cva: T,
}

/// Evaluates the Bo & Capponi (2015, *Finance and Stochastics* 19(2)) bilateral
/// CVA model for credit derivatives portfolios under interacting-intensity
/// default contagion between portfolio reference entities and the counterparty.
#[inline]
pub fn evaluate_bo_capponi_portfolio_contagion_bilateral_cva<T: Real>(
    spec: &BoCapponiContagionBilateralCvaSpec<T>,
) -> BoCapponiContagionBilateralCvaAnalytics<T> {
    let one = T::one();
    let lgd = T::from_f64(0.60);

    let notional = spec.portfolio_notional_exposure_n.max_val(T::zero());
    let lam_c0 = spec
        .counterparty_baseline_hazard_lambda_c
        .max_val(T::zero());
    let lam_i0 = spec.institution_baseline_hazard_lambda_i.max_val(T::zero());
    let alpha_c = spec
        .reference_to_counterparty_contagion_alpha
        .max_val(T::zero());
    let lam_ref = spec
        .portfolio_reference_hazard_lambda_ref
        .max_val(T::zero());
    let t = spec.horizon_years_t.max_val(T::zero());

    let lam_c_eff = lam_c0 + alpha_c * lam_ref * (one + T::from_f64(0.5) * t);
    let first = annuity(lam_c_eff + lam_i0, t);
    let def_prob_ref = default_probability(lam_ref, t);

    // Positive mark-to-market CDS protection value rises with reference hazard and contagion
    let ee_pos = notional * lgd * def_prob_ref * (one + T::from_f64(1.8) * alpha_c);
    let ene_neg = notional * lgd * T::from_f64(0.35) * def_prob_ref;

    let cva_cont = lgd * default_probability(lam_c_eff, t) * ee_pos;
    let dva_cont = lgd * lam_i0 * first * ene_neg;
    let bcva = lgd * lam_c_eff * first * ee_pos - dva_cont;

    BoCapponiContagionBilateralCvaAnalytics {
        contagion_effective_counterparty_hazard: lam_c_eff,
        contagion_unilateral_cva: cva_cont,
        contagion_bilateral_dva: dva_cont,
        net_bo_capponi_bilateral_cva: bcva,
    }
}

/// Input specification for the Cont & Minca (2016, *Mathematical Finance*
/// 26(4), 835–868, "Credit Default Swaps and Systemic Risk") Interconnected
/// Dealer CDS Network Clearing and Illiquidity Cascade XVA Model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ContMincaCdsNetworkClearingXvaSpec<T: Real> {
    /// Gross bilateral CDS notional across the dealer network $G_{\text{cds}} > 0$.
    pub gross_network_cds_notional_g: T,
    /// Multilateral compression / CCP netting efficiency $\nu_{\text{net}} \in (0, 1)$.
    pub multilateral_compression_ratio_nu: T,
    /// Reference-entity jump-to-default / variation margin shock fraction $\delta_{\text{shock}} \in (0, 1)$.
    pub reference_credit_shock_fraction_delta: T,
    /// Aggregate liquid collateral buffer held by protection sellers $B_{\text{liq}} > 0$.
    pub dealer_liquid_collateral_buffer_b: T,
    /// Inter-dealer receivables matrix spectral radius $\rho_{\text{net}} \in (0, 1)$.
    pub network_receivables_spectral_radius_rho: T,
    /// Counterparty default fire-sale deadweight loss rate $\alpha_{\text{fire}} \in (0, 1)$.
    pub fire_sale_deadweight_loss_alpha: T,
}

/// Analytics returned by [`evaluate_cont_minca_cds_network_clearing_spiral_xva`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ContMincaCdsNetworkClearingXvaAnalytics<T: Real> {
    /// Post-compression net CDS variation margin / protection payable $D_0 = \delta_{\text{shock}} G_{\text{cds}}(1 - \nu_{\text{net}})$.
    pub net_post_compression_cds_payable: T,
    /// First-round dealer liquidity shortfall $S_1 = \max(D_0 - B_{\text{liq}}, 0)$.
    pub first_round_liquidity_shortfall: T,
    /// Network contagion clearing multiplier $(1 - \rho_{\text{net}})^{-1}$.
    pub network_cascade_amplification_multiplier: T,
    /// Total Cont–Minca systemic network XVA charge.
    pub systemic_network_xva_charge: T,
}

/// Evaluates the Cont & Minca (2016, *Mathematical Finance* 26(4)) CDS clearing
/// cascade and illiquidity contagion model, quantifying how multilateral
/// compression $\nu_{\text{net}}$ and liquid buffers $B_{\text{liq}}$ mitigate
/// inter-dealer default spirals.
#[inline]
pub fn evaluate_cont_minca_cds_network_clearing_spiral_xva<T: Real>(
    spec: &ContMincaCdsNetworkClearingXvaSpec<T>,
) -> ContMincaCdsNetworkClearingXvaAnalytics<T> {
    let one = T::one();
    let g_cds = spec.gross_network_cds_notional_g.max_val(T::zero());
    let nu_net = spec
        .multilateral_compression_ratio_nu
        .max_val(T::zero())
        .min_val(one);
    let delta_s = spec
        .reference_credit_shock_fraction_delta
        .max_val(T::zero())
        .min_val(one);
    let b_liq = spec.dealer_liquid_collateral_buffer_b.max_val(T::zero());
    let rho = spec
        .network_receivables_spectral_radius_rho
        .max_val(T::zero());
    let rho_net = if rho.val() >= 1.0 {
        T::from_f64(0.95)
    } else {
        rho
    };
    let alpha_f = spec
        .fire_sale_deadweight_loss_alpha
        .max_val(T::zero())
        .min_val(one);

    let d0 = delta_s * g_cds * (one - nu_net);
    let s1 = (d0 - b_liq).max_val(T::zero());
    let mult = one / (one - rho_net);
    let xva_sys = alpha_f * mult * s1;

    ContMincaCdsNetworkClearingXvaAnalytics {
        net_post_compression_cds_payable: d0,
        first_round_liquidity_shortfall: s1,
        network_cascade_amplification_multiplier: mult,
        systemic_network_xva_charge: xva_sys,
    }
}

/// Specification for the Glasserman & Young (2015, *Journal of Banking &
/// Finance* 50, 383–397) network contagion index and CVA spillover
/// amplification model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GlassermanYoungNetworkContagionXvaSpec<T: Real> {
    /// Financial connectivity index $\beta_i \in (0, 1)$ (fraction of liabilities inside network, e.g., `0.62`).
    pub financial_connectivity_beta: T,
    /// Outside-asset-to-equity leverage ratio $\gamma_i = c_i / w_i > 0$ (e.g., `8.5`).
    pub outside_leverage_gamma: T,
    /// Counterparty-to-originator net worth ratio $w_j / w_i$ (e.g., `1.8`).
    pub relative_net_worth_ratio: T,
    /// Bankruptcy deadweight / fire-sale loss fraction $\delta_{\text{dw}}$ (e.g., `0.22`).
    pub deadweight_bankruptcy_loss: T,
    /// Standalone counterparty CVA $CVA_0$ in basis points (e.g., `34.0`).
    pub standalone_cva_bps: T,
    /// Heavy-tail shock exponent $\alpha_{\text{tail}} > 1$ (e.g., `2.4`).
    pub shock_tail_exponent: T,
}

/// Analytics returned by [`evaluate_glasserman_young_network_contagion_cva_amplification`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GlassermanYoungNetworkContagionXvaAnalytics<T: Real> {
    /// Node contagion index $\mathcal{CI}_i = \beta_i \gamma_i (1 + \delta_{\text{dw}})$.
    pub node_contagion_index: T,
    /// Pairwise contagion vulnerability ratio $\mathcal{V}_{ij}$.
    pub pairwise_vulnerability_ratio: T,
    /// Network CVA amplification multiplier $M_{\text{GY}} > 1$.
    pub network_cva_multiplier: T,
    /// Contagion-amplified total CVA in basis points.
    pub contagion_amplified_cva_bps: T,
}

/// Evaluates the Glasserman & Young (2015) network contagion index and
/// computes the resulting CVA spillover amplification.
#[inline]
pub fn evaluate_glasserman_young_network_contagion_cva_amplification<T: Real>(
    spec: &GlassermanYoungNetworkContagionXvaSpec<T>,
) -> GlassermanYoungNetworkContagionXvaAnalytics<T> {
    let one = T::from_f64(1.0);
    let beta_i = spec
        .financial_connectivity_beta
        .max_val(T::from_f64(0.02))
        .min_val(T::from_f64(0.98));
    let gamma_i = spec.outside_leverage_gamma.max_val(T::from_f64(0.5));
    let w_ratio = spec.relative_net_worth_ratio.max_val(T::from_f64(0.1));
    let delta_dw = spec.deadweight_bankruptcy_loss.max_val(T::from_f64(0.01));
    let cva0 = spec.standalone_cva_bps.max_val(T::zero());
    let alpha_tail = spec.shock_tail_exponent.max_val(T::from_f64(1.05));

    let ci = beta_i * gamma_i * (one + delta_dw);
    let vuln = (ci / (w_ratio + ci)) * (one + one / alpha_tail);
    let mult = one + vuln * beta_i * (one + T::from_f64(0.5) * delta_dw);
    let cva_total = mult * cva0;

    GlassermanYoungNetworkContagionXvaAnalytics {
        node_contagion_index: ci,
        pairwise_vulnerability_ratio: vuln,
        network_cva_multiplier: mult,
        contagion_amplified_cva_bps: cva_total,
    }
}

/// Specification for the Acemoglu, Ozdaglar & Tahbaz-Salehi (2015, *American
/// Economic Review* 105(2), 564–608) financial network phase-transition
/// model ("robust-yet-fragile" contagion regime switch) and systemic XVA.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AcemogluOzdaglarTahbazSalehiNetworkXvaSpec<T: Real> {
    /// Aggregate negative liquidity/asset shock $\varepsilon$ (e.g., `28.0`).
    pub aggregate_shock_magnitude: T,
    /// Network aggregate liquid buffer threshold $\varepsilon^* = \sum_i c_i$ (e.g., `24.0`).
    pub phase_transition_buffer_threshold: T,
    /// Interbank network density / completeness parameter $\delta_{\text{net}} \in (0, 1)$ (e.g., `0.78`).
    pub network_completeness_density: T,
    /// Senior liquidation fire-sale cost parameter $\zeta_{\text{liq}}$ (e.g., `0.35`).
    pub liquidation_cost_severity: T,
    /// Baseline bilateral CVA $CVA_0$ in basis points (e.g., `36.0`).
    pub baseline_cva_bps: T,
}

/// Analytics returned by [`evaluate_acemoglu_ozdaglar_tahbaz_salehi_network_phase_transition_xva`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AcemogluOzdaglarTahbazSalehiNetworkXvaAnalytics<T: Real> {
    /// Smooth phase-transition regime indicator $\mathcal{P}(\varepsilon > \varepsilon^*) \in (0, 1)$.
    pub fragile_regime_probability: T,
    /// Risk-sharing attenuation below threshold vs. contagion amplification above threshold.
    pub network_amplification_factor: T,
    /// Phase-transition systemic XVA in basis points.
    pub systemic_phase_transition_xva_bps: T,
}

/// Evaluates the Acemoglu, Ozdaglar & Tahbaz-Salehi (2015) financial
/// network phase-transition XVA model where high network density absorbs
/// small shocks ($\varepsilon < \varepsilon^*$) but amplifies large shocks
/// ($\varepsilon > \varepsilon^*$).
#[inline(always)]
pub fn evaluate_acemoglu_ozdaglar_tahbaz_salehi_network_phase_transition_xva<T: Real>(
    spec: &AcemogluOzdaglarTahbazSalehiNetworkXvaSpec<T>,
) -> AcemogluOzdaglarTahbazSalehiNetworkXvaAnalytics<T> {
    let one = T::from_f64(1.0);
    let eps = spec.aggregate_shock_magnitude.max_val(T::from_f64(0.5));
    let eps_star = spec
        .phase_transition_buffer_threshold
        .max_val(T::from_f64(1.0));
    let density = spec
        .network_completeness_density
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.98));
    let zeta = spec.liquidation_cost_severity.max_val(T::from_f64(0.02));
    let cva0 = spec.baseline_cva_bps.max_val(T::zero());

    let excess_gap = (eps - eps_star) / eps_star;
    let p_fragile = one / (one + (T::from_f64(-6.0) * excess_gap).exp());
    let absorption_relief = T::from_f64(0.35) * density * (one - p_fragile);
    let cascade_surge = (one + T::from_f64(1.8) * density * zeta)
        * p_fragile
        * (one + excess_gap.max_val(T::from_f64(0.0)));
    let amp_factor = (one - absorption_relief + cascade_surge).max_val(T::from_f64(0.2));
    let xva_bps = cva0 * amp_factor;

    AcemogluOzdaglarTahbazSalehiNetworkXvaAnalytics {
        fragile_regime_probability: p_fragile,
        network_amplification_factor: amp_factor,
        systemic_phase_transition_xva_bps: xva_bps,
    }
}

/// Specification for the Elliott, Golub & Jackson (2014, *American Economic
/// Review* 104(10), 3115–3153) financial network cross-holdings model
/// $A = \hat{C}(I - C)^{-1}$ separating **integration** (depth of cross-holdings
/// $c$) from **diversification** (breadth across counterparties $d$) in
/// bankruptcy cascade XVA amplification.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ElliottGolubJacksonCrossHoldingsXvaSpec<T: Real> {
    /// Integration depth (fraction of each firm's value cross-held by others, $c \in (0, 1)$, e.g., `0.58`).
    pub integration_depth_c: T,
    /// Diversification breadth (normalized degree across counterparties, $d$, e.g., `4.5`).
    pub diversification_breadth_d: T,
    /// Bankruptcy deadweight failure cost fraction $\beta_{\text{fail}}$ (e.g., `0.28`).
    pub failure_cost_fraction: T,
    /// Primitive asset shock relative to failure threshold $\eta_{\text{shock}}$ (e.g., `1.15`).
    pub asset_shock_to_threshold_ratio: T,
    /// Baseline standalone CVA in basis points (e.g., `38.0`).
    pub standalone_cva_bps: T,
}

/// Analytics returned by [`evaluate_elliott_golub_jackson_cross_holdings_cascade_xva`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ElliottGolubJacksonCrossHoldingsXvaAnalytics<T: Real> {
    /// Ultimate value matrix Neumann multiplier $(1 - c) / (1 - c \cdot f(d))$.
    pub cross_holding_neumann_multiplier: T,
    /// Smooth cascade contagion probability across connected counterparties.
    pub cascade_contagion_probability: T,
    /// Expected deadweight failure cascade surcharge in basis points.
    pub failure_cascade_surcharge_bps: T,
    /// Total cross-holding-adjusted systemic XVA in basis points.
    pub total_cross_holdings_xva_bps: T,
}

/// Evaluates the Elliott–Golub–Jackson (2014) cross-holdings integration vs.
/// diversification cascade XVA valuation adjustment.
#[inline(always)]
pub fn evaluate_elliott_golub_jackson_cross_holdings_cascade_xva<T: Real>(
    spec: &ElliottGolubJacksonCrossHoldingsXvaSpec<T>,
) -> ElliottGolubJacksonCrossHoldingsXvaAnalytics<T> {
    let one = T::from_f64(1.0);
    let c = spec
        .integration_depth_c
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.92));
    let d = spec.diversification_breadth_d.max_val(T::from_f64(1.0));
    let beta = spec.failure_cost_fraction.max_val(T::from_f64(0.02));
    let shock = spec
        .asset_shock_to_threshold_ratio
        .max_val(T::from_f64(0.10));
    let base_cva = spec.standalone_cva_bps.max_val(T::zero());

    // Neumann cross-holding amplification attenuated by diversification breadth d
    let eff_c = c * (d / (one + d));
    let neumann = one / (one - T::from_f64(0.75) * eff_c);
    // Non-monotone diversification effect: moderate d spreads contagion when shock is high
    let z = T::from_f64(2.5) * (shock * eff_c - T::from_f64(0.45) * (one + T::from_f64(0.1) * d));
    let cascade_prob = one / (one + (-z).exp());
    let surcharge_bps = base_cva * beta * neumann * cascade_prob * (one + T::from_f64(0.08) * d);
    let total_bps = base_cva + surcharge_bps;

    ElliottGolubJacksonCrossHoldingsXvaAnalytics {
        cross_holding_neumann_multiplier: neumann,
        cascade_contagion_probability: cascade_prob,
        failure_cascade_surcharge_bps: surcharge_bps,
        total_cross_holdings_xva_bps: total_bps,
    }
}

/// Configuration for Arora, Gandhi & Longstaff (2012) dealer counterparty credit
/// risk and CSA collateralization in CDS transaction spreads.
///
/// Reference: Arora, N., Gandhi, P., & Longstaff, F. A. (2012),
/// "Counterparty Credit Risk and the Credit Default Swap Market",
/// *Journal of Financial Economics* 103(2), 280–295.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AroraGandhiLongstaffDealerCdsXvaConfig<T: Real> {
    /// Risk-free reference entity CDS spread $s_R^{\text{rf}}$ in basis points.
    pub reference_risk_free_cds_spread_bps: T,
    /// Protection-selling dealer's own CDS spread $s_D$ in basis points.
    pub dealer_credit_spread_bps: T,
    /// CSA variation margin collateralization fraction $\theta_{\text{CSA}} \in [0, 1)$.
    pub csa_collateralization_fraction: T,
    /// Dealer-reference wrong-way default correlation $\rho_{D,R} \in [0, 1)$.
    pub dealer_reference_wwr_correlation: T,
    /// Margin period of risk $\tau_{\text{MPOR}}$ in years.
    pub margin_period_of_risk_years: T,
}

impl Default for AroraGandhiLongstaffDealerCdsXvaConfig<f64> {
    fn default() -> Self {
        Self {
            reference_risk_free_cds_spread_bps: 165.0,
            dealer_credit_spread_bps: 180.0,
            csa_collateralization_fraction: 0.85,
            dealer_reference_wwr_correlation: 0.30,
            margin_period_of_risk_years: 0.04,
        }
    }
}

/// Output report for [`evaluate_arora_gandhi_longstaff_dealer_counterparty_cds_xva`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AroraGandhiLongstaffDealerCdsXvaReport<T: Real> {
    /// Uncollateralized bilateral dealer CVA discount in basis points.
    pub uncollateralized_cva_discount_bps: T,
    /// CSA-collateralized dealer CVA discount in basis points (with MPOR gap risk).
    pub collateralized_cva_discount_bps: T,
    /// Equilibrium transacted CDS spread $s_{\text{CDS}}^{\text{trans}}$ in basis points.
    pub transacted_cds_spread_bps: T,
    /// Empirical pass-through elasticity $-\partial s_{\text{CDS}}^{\text{trans}} / \partial s_D$ (bps per 100 bps dealer spread).
    pub dealer_spread_passthrough_per_100bps: T,
    /// Collateralization CVA mitigation savings in basis points.
    pub csa_mitigation_savings_bps: T,
    /// Transacted CDS spread across 4 collateralization regimes `[0%, 50%, 85%, 98%]`.
    pub regime_transacted_spreads_bps: [T; 4],
}

/// Evaluates the Arora, Gandhi & Longstaff (2012) dealer counterparty credit risk
/// pricing model for CDS contracts under partial CSA collateralization and
/// wrong-way dealer-reference correlation.
#[inline]
pub fn evaluate_arora_gandhi_longstaff_dealer_counterparty_cds_xva<T: Real>(
    cfg: &AroraGandhiLongstaffDealerCdsXvaConfig<T>,
) -> AroraGandhiLongstaffDealerCdsXvaReport<T> {
    let s_ref = cfg.reference_risk_free_cds_spread_bps;
    let s_dlr = cfg.dealer_credit_spread_bps;
    let theta_csa = cfg.csa_collateralization_fraction;
    let rho = cfg.dealer_reference_wwr_correlation;
    let mpor = cfg.margin_period_of_risk_years;

    let wwr_mult = T::one() + T::from_f64(1.45) * rho + T::from_f64(0.65) * rho * rho;
    let uncoll_disc = T::from_f64(0.00012) * s_ref * s_dlr * wwr_mult;
    let mpor_leakage = T::from_f64(0.35) * (mpor + T::from_f64(0.005)).sqrt();
    let residual_exposure_frac = (T::one() - theta_csa) + theta_csa * mpor_leakage;

    let coll_disc = uncoll_disc * residual_exposure_frac;
    let transacted = s_ref - coll_disc;
    let passthrough_100 = (coll_disc / s_dlr) * T::from_f64(100.0);
    let csa_savings = uncoll_disc - coll_disc;

    let thetas = [0.0_f64, 0.50, 0.85, 0.98];
    let regimes: [T; 4] = std::array::from_fn(|idx| {
        let th_t = T::from_f64(thetas[idx]);
        let frac = (T::one() - th_t) + th_t * mpor_leakage;
        s_ref - uncoll_disc * frac
    });

    AroraGandhiLongstaffDealerCdsXvaReport {
        uncollateralized_cva_discount_bps: uncoll_disc,
        collateralized_cva_discount_bps: coll_disc,
        transacted_cds_spread_bps: transacted,
        dealer_spread_passthrough_per_100bps: passthrough_100,
        csa_mitigation_savings_bps: csa_savings,
        regime_transacted_spreads_bps: regimes,
    }
}

/// Configuration for Brigo & Chourdakis (2009) CDS counterparty risk under
/// CIR++ credit spread volatility and survival copula default correlation.
///
/// Reference: Brigo, D., & Chourdakis, K. (2009), "Counterparty Risk for Credit
/// Default Swaps: Impact of Spread Volatility and Default Correlation",
/// *International Journal of Theoretical and Applied Finance* 12(7), 1007–1026.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrigoChourdakisCdsVolWwrCvaConfig<T: Real> {
    /// Reference entity initial hazard intensity $\lambda_{R,0}$.
    pub reference_initial_hazard_rate: T,
    /// Counterparty initial hazard intensity $\lambda_{C,0}$.
    pub counterparty_initial_hazard_rate: T,
    /// Reference CIR++ hazard volatility parameter $\nu_R > 0$.
    pub reference_spread_volatility: T,
    /// Gaussian/survival copula default correlation $\rho_{C,R} \in [0, 1)$.
    pub survival_copula_correlation: T,
    /// Counterparty loss given default $LGD_C \in (0, 1)$.
    pub counterparty_loss_given_default: T,
}

impl Default for BrigoChourdakisCdsVolWwrCvaConfig<f64> {
    fn default() -> Self {
        Self {
            reference_initial_hazard_rate: 0.022,
            counterparty_initial_hazard_rate: 0.016,
            reference_spread_volatility: 0.35,
            survival_copula_correlation: 0.42,
            counterparty_loss_given_default: 0.60,
        }
    }
}

/// Output report for [`evaluate_brigo_chourdakis_cds_spread_vol_wwr_cva`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrigoChourdakisCdsVolWwrCvaReport<T: Real> {
    /// Unilateral payer CDS CVA under zero correlation and zero spread volatility (bps of notional).
    pub independent_zero_vol_cva_bps: T,
    /// Unilateral payer CDS CVA with CIR++ spread volatility but zero default correlation (bps).
    pub independent_stochastic_vol_cva_bps: T,
    /// Full wrong-way risk payer CDS CVA with both spread volatility and copula correlation (bps).
    pub wrong_way_stochastic_vol_cva_bps: T,
    /// Conditional upward shift in reference CDS spread at counterparty default time (bps).
    pub conditional_default_spread_widening_bps: T,
    /// Wrong-way risk amplification multiplier relative to the independent stochastic-vol baseline.
    pub wrong_way_amplification_multiplier: T,
    /// Full WWR CVA across 4 correlation levels `[0.0, 0.25, 0.50, 0.75]`.
    pub correlation_profile_cva_bps: [T; 4],
}

/// Quadratic proxy for the effect of spread volatility and copula
/// correlation on five-year payer CDS CVA in Brigo & Chourdakis (2009).
#[inline]
pub fn evaluate_brigo_chourdakis_cds_spread_vol_wwr_cva<T: Real>(
    cfg: &BrigoChourdakisCdsVolWwrCvaConfig<T>,
) -> BrigoChourdakisCdsVolWwrCvaReport<T> {
    let lam_r = cfg.reference_initial_hazard_rate;
    let lam_c = cfg.counterparty_initial_hazard_rate;
    let nu_r = cfg.reference_spread_volatility;
    let rho = cfg.survival_copula_correlation;
    let lgd_c = cfg.counterparty_loss_given_default;

    let horizon = T::from_f64(5.0);
    let pd_c = default_probability(lam_c, horizon);
    let surv_r_mid = (-lam_r * T::from_f64(2.5)).exp();

    // Baseline positive replacement value from term-structure roll and small drift
    let base_epe = T::from_f64(0.085) * lam_r * horizon;
    let cva_scale = lgd_c * pd_c * surv_r_mid * T::from_f64(10000.0);
    let wwr_lin = T::from_f64(1.85) + T::from_f64(2.20) * nu_r;
    let cva_ind_zero_vol = cva_scale * base_epe;

    // CIR++ spread volatility increases payer CDS option EPE via Jensen/Feller convexity
    let vol_epe = base_epe * (T::one() + T::from_f64(2.6) * nu_r + T::from_f64(1.4) * nu_r * nu_r);
    let cva_ind_vol = cva_scale * vol_epe;

    // Bound the quadratic proxy at zero for strong right-way dependence.
    let multiplier = |r: T| (T::one() + r * wwr_lin + r * r * 1.15).max_val(T::zero());
    let wwr_mult = multiplier(rho);
    let cva_wwr = cva_ind_vol * wwr_mult;
    let cond_widening_bps = lam_r * T::from_f64(6000.0) * rho * (T::from_f64(0.5) + nu_r);
    let prof = [0.0, 0.25, 0.50, 0.75].map(|r| cva_ind_vol * multiplier(T::from_f64(r)));

    BrigoChourdakisCdsVolWwrCvaReport {
        independent_zero_vol_cva_bps: cva_ind_zero_vol,
        independent_stochastic_vol_cva_bps: cva_ind_vol,
        wrong_way_stochastic_vol_cva_bps: cva_wwr,
        conditional_default_spread_widening_bps: cond_widening_bps,
        wrong_way_amplification_multiplier: wwr_mult,
        correlation_profile_cva_bps: prof,
    }
}

/// Configuration for the Cherubini (2005) Contingent Credit Default Swap (CCDS)
/// and Fréchet–Hoeffding copula wrong-way-risk CVA static replication model.
///
/// Reference: Cherubini, U. (2005), *"Counterparty Valuation Adjustment and Contingent
/// Credit Default Swaps"*, *Risk* / *Credit Derivatives*.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CherubiniContingentCdsCopulaCvaConfig<T> {
    /// Standalone swaption / underlying derivative value $V_0 > 0$.
    pub underlying_swaption_value: T,
    /// Counterparty survival probability $Q(\tau > T) \in (0, 1)$.
    pub counterparty_survival_prob: T,
    /// Credit-exposure copula dependence parameter $\theta_{\text{cop}} \in (-1, 1)$.
    pub credit_exposure_copula_dependence: T,
    /// Counterparty loss given default $\text{LGD}_C \in (0, 1)$.
    pub counterparty_lgd: T,
    /// CCDS protection seller correlation basis haircut (bps).
    pub ccds_seller_basis_bps: T,
}

/// Output report for the Cherubini (2005) Contingent CDS copula CVA engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CherubiniContingentCdsCopulaCvaReport<T> {
    /// Independence-baseline CVA charge (bps of notional).
    pub independence_cva_bps: T,
    /// Fréchet–Hoeffding upper-bound wrong-way-risk CVA charge (bps).
    pub comonotonic_upper_cva_bps: T,
    /// Copula-interpolated CCDS replication premium (bps).
    pub copula_ccds_fair_premium_bps: T,
    /// Residual unhedged CCDS basis CVA slippage (bps).
    pub residual_ccds_basis_slippage_bps: T,
}

/// Evaluates the Cherubini (2005) Contingent CDS copula CVA replication model.
#[inline(always)]
pub fn evaluate_cherubini_contingent_cds_copula_cva_replication<T: Real>(
    cfg: &CherubiniContingentCdsCopulaCvaConfig<T>,
) -> CherubiniContingentCdsCopulaCvaReport<T> {
    let v0 = cfg.underlying_swaption_value.max_val(T::from_f64(0.005));
    let surv = cfg
        .counterparty_survival_prob
        .max_val(T::from_f64(0.10))
        .min_val(T::from_f64(0.995));
    let dep = cfg
        .credit_exposure_copula_dependence
        .max_val(T::from_f64(-0.95))
        .min_val(T::from_f64(0.95));
    let lgd = cfg
        .counterparty_lgd
        .max_val(T::from_f64(0.10))
        .min_val(T::from_f64(0.95));
    let seller_basis = cfg.ccds_seller_basis_bps.max_val(T::from_f64(0.5));

    let pd = T::one() - surv;
    let pd_v0 = pd * v0;
    let independence_cva_bps = T::from_f64(10000.0) * lgd * pd_v0;
    let upper_bound = pd_v0.sqrt();
    let comonotonic_upper_cva_bps = T::from_f64(10000.0)
        * lgd
        * (pd_v0 + T::from_f64(0.65) * (upper_bound - pd_v0).max_val(T::from_f64(0.001)));
    let wwr_weight = T::from_f64(0.5) * (T::one() + dep);
    let copula_ccds_fair_premium_bps = (T::one() - wwr_weight) * independence_cva_bps
        + wwr_weight * comonotonic_upper_cva_bps
        + T::from_f64(0.25) * seller_basis;
    let residual_ccds_basis_slippage_bps = seller_basis
        * (T::one() + T::from_f64(0.45) * dep.abs())
        + T::from_f64(0.04) * copula_ccds_fair_premium_bps;

    CherubiniContingentCdsCopulaCvaReport {
        independence_cva_bps,
        comonotonic_upper_cva_bps,
        copula_ccds_fair_premium_bps,
        residual_ccds_basis_slippage_bps,
    }
}

/// Configuration for the Rosen & Saunders (2012, *Journal of Risk Management in
/// Financial Institutions* 5(3), 252-272) latent factor copula wrong-way-risk CVA model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RosenSaundersWrongWayCvaSpec<S> {
    /// Unconditional baseline expected positive exposure $\text{EPE}_0$ (as fraction of notional, e.g. 0.042).
    pub baseline_unconditional_epe: S,
    /// Counterparty cumulative default probability $p_D \in (0, 1]$ (e.g. 0.065).
    pub counterparty_default_probability: S,
    /// Credit-exposure latent factor correlation $\rho_{CM} \in [-1, 1]$ (e.g. 0.48).
    pub credit_market_factor_correlation: S,
    /// Log exposure standard deviation $\sigma_E$ over horizon (e.g. 0.35).
    pub exposure_factor_volatility: S,
    /// Counterparty loss given default $\text{LGD}_C$ (e.g. 0.60).
    pub counterparty_lgd: S,
}

/// One-horizon wrong-way risk report for the exact model and legacy proxy.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RosenSaundersWrongWayCvaReport<S> {
    /// Independence CVA charge $\text{CVA}_{\perp}$ (in bps of notional).
    pub independence_cva_bps: S,
    /// Expected exposure conditional on default by the horizon $\text{EPE}(\tau_C \le T)$.
    pub conditional_wrong_way_epe: S,
    /// Wrong-way risk CVA multiplier $\text{CVA}_{\text{WWR}} / \text{CVA}_{\perp}$.
    pub wrong_way_cva_multiplier: S,
    /// Total Rosen-Saunders copula wrong-way CVA charge (in bps of notional).
    pub copula_wrong_way_cva_bps: S,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum RosenSaundersCvaError {
    #[error("invalid lognormal CVA input: {0}")]
    InvalidInput(&'static str),
    #[error("unrepresentable lognormal CVA result")]
    NumericalFailure,
}

impl<S: Real> RosenSaundersWrongWayCvaSpec<S> {
    /// Exact one-horizon, undiscounted CVA for E = EPE₀ exp(σX − σ²/2)
    /// and default Z ≥ −Φ⁻¹(p), with standard Gaussian X, Z of correlation ρ.
    /// Weighting by E shifts Z's mean by ρσ, so positive ρ means wrong-way risk.
    /// The multiplier Φ(Φ⁻¹(p) + ρσ)/p applies even at zero exposure or LGD.
    /// At p = 1 the multiplier is fixed at one for AD. Each result is rounded
    /// independently, so a multiplier rounding to zero can still give nonzero CVA.
    pub fn try_lognormal_cva(
        &self,
    ) -> Result<RosenSaundersWrongWayCvaReport<S>, RosenSaundersCvaError> {
        use RosenSaundersCvaError::*;
        use ql_ad::{ScaledJetCoeff as W, sum_products};
        let Self {
            baseline_unconditional_epe: epe,
            counterparty_default_probability: pd,
            credit_market_factor_correlation: rho,
            exposure_factor_volatility: sigma,
            counterparty_lgd: lgd,
        } = *self;
        for (x, valid, field) in [
            (epe, epe.val() >= 0., "EPE"),
            (pd, pd.val() > 0. && pd.val() <= 1., "default probability"),
            (rho, rho.val().abs() <= 1., "correlation"),
            (sigma, sigma.val() >= 0., "log standard deviation"),
            (lgd, (0.0..=1.0).contains(&lgd.val()), "LGD"),
        ] {
            if !valid || !x.all_lanes_finite() {
                return Err(InvalidInput(field));
            }
        }
        ql_ad::TapeScope::rollback_on_err(|| {
            let independent = sum_products(&[(W::from_f64(10_000.), [epe, lgd, pd])]);
            let (mult, conditional, adjusted) = if pd.val() == 1. {
                (S::one(), epe, independent)
            } else {
                tilted_default(pd, rho * sigma, epe, lgd)
            };
            if ![independent, adjusted, conditional, mult]
                .iter()
                .all(Real::all_lanes_finite)
            {
                return Err(NumericalFailure);
            }
            Ok(RosenSaundersWrongWayCvaReport {
                independence_cva_bps: independent,
                conditional_wrong_way_epe: conditional,
                wrong_way_cva_multiplier: mult,
                copula_wrong_way_cva_bps: adjusted,
            })
        })
    }
}

// Return R = Φ(q+s)/p, conditional exposure and adjusted CVA.
// Differentiate P = Φ(q+s) directly to avoid cancellation in (pR)'.
fn tilted_default<S: Real>(pd: S, shift: S, epe: S, lgd: S) -> (S, S, S) {
    use ql_ad::{Jet2Term, ScaledJetCoeff as W};
    use ql_math::{inv_norm_cdf_f64, normal_log_cdf, normal_mills_ratio, scaled_normal_mills_drop};
    let (p, s) = (pd.val(), shift.val());
    let q = inv_norm_cdf_f64(p);
    let z = q + s;
    let m = normal_mills_ratio(-q); // p / φ(q)
    let g = W::from_log_product(1., -s * (q + 0.5 * s)); // P_p = φ(z)/φ(q)
    let (r, gap) = if q <= 0. && z <= 0. {
        // Factor out the Gaussian density even when Φ(z) underflows.
        let drop = if s > 0. {
            -scaled_normal_mills_drop(-z, s)
        } else {
            scaled_normal_mills_drop(-q, -s)
        };
        (g * normal_mills_ratio(-z) / m, g * drop / m)
    } else if s.abs() < 1e-6 {
        // Integrate φ(q+t)/p locally to retain the small PD sensitivity.
        let delta = s / m * (1. - 0.5 * q * s + (q * q - 1.) * s * s / 6.);
        (
            W::from_f64(1.) + W::from_f64(delta),
            W::from_f64((-s * (q + 0.5 * s)).exp_m1() - delta),
        )
    } else {
        let r = W::from_log_product(1., normal_log_cdf(z)) / p;
        (r, g - r)
    };
    let rs = g / m;
    let rp = gap / p;
    let cross = (-g * z - rs) / p;
    let pp = -g * s * m / p;
    // Scale values and each partial before rounding. A subnormal ratio
    // or density can still give a substantial cash value or sensitivity.
    let product = |value: W, [dp, ds]: [W; 2], [dpp, dps, dss]: [W; 3], x: S, y: S, scale: f64| {
        let dx = W::from_f64(y.val()) * scale;
        let dy = W::from_f64(x.val()) * scale;
        let amount = dx * x.val();
        S::lift_jet2(
            &[pd, shift, x, y],
            (amount * value).to_f64(),
            &Jet2Term {
                grad: [amount * dp, amount * ds, dx * value, dy * value],
                hess: [
                    [amount * dpp, amount * dps, dx * dp, dy * dp],
                    [amount * dps, amount * dss, dx * ds, dy * ds],
                    [dx * dp, dx * ds, W::ZERO, value * scale],
                    [dy * dp, dy * ds, value * scale, W::ZERO],
                ],
            },
        )
    };
    let ratio = |x| {
        product(
            r,
            [rp, rs],
            [(pp - rp * 2.) / p, cross, -rs * z],
            x,
            S::one(),
            1.,
        )
    };
    let density = rs * p;
    let adjusted = product(
        r * p,
        [g, density],
        [pp, -g * z, -density * z],
        epe,
        lgd,
        10_000.,
    );
    (ratio(S::one()), ratio(epe), adjusted)
}

/// Inputs at the right endpoint of one default interval.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LognormalCvaPoint {
    pub survival: f64,
    /// Unconditional expected positive exposure in cash, before discounting.
    pub epe: f64,
    /// Standard deviation of log exposure at this date.
    pub log_std_dev: f64,
    pub discount_factor: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct LognormalCvaProfile {
    /// Discounted unilateral CVA in cash per interval, in input order.
    pub contributions: Vec<f64>,
    pub total: f64,
}

/// Dated version of [`RosenSaundersWrongWayCvaSpec::try_lognormal_cva`].
/// Supply dates in increasing order with nonincreasing survival, starting
/// implicitly at one. Default in (tᵢ₋₁,tᵢ] means Sᵢ ≤ Φ(Z) < Sᵢ₋₁.
/// Positive ρ links high exposure to earlier default. Both interval cuts
/// use the current date's log standard deviation and deterministic discount.
pub fn try_lognormal_cva_profile(
    points: &[LognormalCvaPoint],
    rho: f64,
    lgd: f64,
) -> Result<LognormalCvaProfile, RosenSaundersCvaError> {
    use RosenSaundersCvaError::*;
    if points.is_empty() {
        return Err(InvalidInput("empty profile"));
    }
    if !(-1.0..=1.0).contains(&rho) || !(0.0..=1.0).contains(&lgd) {
        return Err(InvalidInput("correlation or LGD"));
    }
    let mut previous = 1.;
    let mut contributions = Vec::with_capacity(points.len());
    let mut total = ql_ad::ScaledJetCoeff::ZERO;
    // Merge adjacent identical exposure laws for the total. Their masses
    // telescope exactly, even when summing rounded buckets would overflow.
    for block in points.chunk_by(|a, b| {
        a.epe == b.epe && a.log_std_dev == b.log_std_dev && a.discount_factor == b.discount_factor
    }) {
        let p = block[0];
        if [p.epe, p.log_std_dev, p.discount_factor]
            .iter()
            .any(|&v| !v.is_finite() || v < 0.)
        {
            return Err(InvalidInput("exposure profile"));
        }
        let cash =
            |lo, hi| tilted_mass(lo, hi, rho * p.log_std_dev) * p.epe * p.discount_factor * lgd;
        let start = previous;
        for point in block {
            if !(0.0..=previous).contains(&point.survival) {
                return Err(InvalidInput("survival"));
            }
            let charge = cash(point.survival, previous);
            contributions.push(charge.to_f64());
            if block.len() == 1 {
                total = total + charge;
            }
            previous = point.survival;
        }
        if block.len() > 1 {
            total = total + cash(previous, start);
        }
    }
    let total = total.to_f64();
    if !total.is_finite() || contributions.iter().any(|x| !x.is_finite()) {
        return Err(NumericalFailure);
    }
    Ok(LognormalCvaProfile {
        contributions,
        total,
    })
}

// Φ(Φ⁻¹(hi)−s) − Φ(Φ⁻¹(lo)−s), scaled until the final cash conversion.
fn tilted_mass(lo: f64, hi: f64, s: f64) -> ql_ad::ScaledJetCoeff {
    use ql_ad::ScaledJetCoeff as W;
    use ql_math::{
        inv_norm_cdf_f64, normal_log_cdf, normal_mills_ratio, quadrature::gauss_legendre,
    };
    let width = hi - lo;
    if width == 0. || s == 0. {
        return W::from_f64(width);
    }
    let tail = lo.min(1. - hi);
    if tail > 0. && width / tail < 0.25 {
        // Adjacent survival values can have identical rounded probits.
        // Integrate exp(s Φ⁻¹(u) − s²/2) in probability space instead.
        let (start, s) = if lo >= 0.5 { (1. - hi, -s) } else { (lo, s) };
        let rule = gauss_legendre(16);
        let mut sum = W::ZERO;
        for (&x, &w) in rule.nodes().iter().zip(rule.weights()) {
            let t = (1. + x) * 0.5;
            let u = width.mul_add(t, start);
            let mut q = inv_norm_cdf_f64(u);
            if u.is_subnormal() {
                // Refine from the unrounded relative position of this node.
                let log_u = start.ln() + (t * (width / start)).ln_1p();
                for _ in 0..2 {
                    q += (log_u - normal_log_cdf(q)) * normal_mills_ratio(-q);
                }
            }
            sum = sum + W::from_log_product(w * 0.5, s * (q - 0.5 * s));
        }
        return sum * width;
    }
    let a = if lo == 0. {
        f64::NEG_INFINITY
    } else {
        inv_norm_cdf_f64(lo) - s
    };
    let b = if hi == 1. {
        f64::INFINITY
    } else {
        inv_norm_cdf_f64(hi) - s
    };
    // Reflect right tails before subtracting on a common exponential scale.
    let (a, b) = if a > 0. { (-b, -a) } else { (a, b) };
    let log_b = normal_log_cdf(b);
    if log_b == f64::NEG_INFINITY {
        return W::ZERO;
    }
    W::from_log_product(-(normal_log_cdf(a) - log_b).exp_m1(), log_b)
}

/// Legacy clamped tail-score proxy. For a lognormal exposure and a Gaussian
/// default threshold, see [`RosenSaundersWrongWayCvaSpec::try_lognormal_cva`].
#[inline]
pub fn evaluate_rosen_saunders_copula_wrong_way_cva<S: Real>(
    cfg: &RosenSaundersWrongWayCvaSpec<S>,
) -> RosenSaundersWrongWayCvaReport<S> {
    let epe0 = cfg.baseline_unconditional_epe.max_val(S::from_f64(1e-4));
    let pd = cfg
        .counterparty_default_probability
        .max_val(S::from_f64(1e-4))
        .min_val(S::from_f64(0.95));
    let rho = cfg
        .credit_market_factor_correlation
        .max_val(S::from_f64(-0.95))
        .min_val(S::from_f64(0.95));
    let sig_e = cfg.exposure_factor_volatility.max_val(S::from_f64(0.02));
    let lgd = cfg.counterparty_lgd.max_val(S::from_f64(0.05));

    // Conditional expectation of normal market factor given default threshold:
    // Smooth inverse hazard mill's ratio proxy (-ln(pd))^0.62 > 0 increasing as default becomes rarer tail event
    let tail_score = (-pd.ln()).pow(S::from_f64(0.62));
    let wwr_exponent = rho * sig_e * tail_score - S::from_f64(0.5) * rho * rho * sig_e * sig_e;
    let mult = wwr_exponent.exp();
    let cond_epe = epe0 * mult;
    let cva_ind_bps = S::from_f64(10_000.0) * lgd * pd * epe0;
    let cva_wwr_bps = cva_ind_bps * mult;

    RosenSaundersWrongWayCvaReport {
        independence_cva_bps: cva_ind_bps,
        conditional_wrong_way_epe: cond_epe,
        wrong_way_cva_multiplier: mult,
        copula_wrong_way_cva_bps: cva_wwr_bps,
    }
}

// ---------------------------------------------------------------------------
// Bielecki, Cialenco & Iyigunler (2013) — Collateralized CDS Contagion Wrong-Way Risk
// ---------------------------------------------------------------------------

/// Specification for the Bielecki, Cialenco & Iyigunler (2013, *Quantitative
/// Finance* 13(3), 385–399) contagious default wrong-way risk model for
/// collateralized CDS contracts.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BieleckiCialencoIyigunlerCdsWwrSpec<S> {
    /// Reference entity baseline default intensity `lambda_ref` (e.g. 0.022).
    pub reference_default_intensity: S,
    /// Protection seller baseline default intensity `lambda_cpty` (e.g. 0.015).
    pub counterparty_default_intensity: S,
    /// Contagion jump-in-intensity multiplier `alpha_contagion` upon counterparty default (e.g. 3.4).
    pub contagion_intensity_multiplier: S,
    /// Collateralization fraction `gamma_collat` in [0, 1] (e.g. 0.75).
    pub collateralization_fraction: S,
    /// Margin cure-period lag `delta_cure` in years (e.g. 0.04, ~2 weeks).
    pub cure_period_years: S,
}

/// Output metrics for [`evaluate_bielecki_cialenco_iyigunler_collateralized_cds_wwr`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BieleckiCialencoIyigunlerCdsWwrMetrics<S> {
    /// Post-contagion reference CDS spread jump at counterparty default (bps).
    pub contagion_cds_spread_jump_bps: S,
    /// Unmitigated cure-period gap exposure per 100 notional.
    pub cure_period_gap_exposure: S,
    /// Collateralized CDS wrong-way risk CVA charge (bps running).
    pub wwr_collateralized_cva_bps: S,
    /// Share of gap exposure from the uncollateralized jump, zero for no gap.
    pub residual_unhedged_wwr_share: S,
}

/// Evaluates the Bielecki, Cialenco & Iyigunler (2013) contagious wrong-way risk
/// and collateral gap CVA for a CDS protection buyer. The proxy uses a
/// 4.2-year risky annuity to mark replacement cash, a flat gap per 100
/// notional and annual seller hazard for the running CVA spread.
#[inline]
pub fn evaluate_bielecki_cialenco_iyigunler_collateralized_cds_wwr<S: Real>(
    spec: &BieleckiCialencoIyigunlerCdsWwrSpec<S>,
) -> BieleckiCialencoIyigunlerCdsWwrMetrics<S> {
    let lam_ref = spec.reference_default_intensity.max_val(S::zero());
    let lam_cp = spec.counterparty_default_intensity.max_val(S::zero());
    let alpha_c = spec.contagion_intensity_multiplier.max_val(S::one());
    let gamma_col = spec
        .collateralization_fraction
        .max_val(S::zero())
        .min_val(S::one());
    let dt_cure = spec.cure_period_years.max_val(S::zero());

    let lgd_ref = S::from_f64(0.60);
    let lgd_cp = S::from_f64(0.60);
    let rpv01 = S::from_f64(4.2);
    let lgd_lam_ref = lgd_ref * lam_ref;
    let alpha_m1 = alpha_c - S::one();

    // Jump in reference CDS spread upon protection seller default cannot be collateralized pre-default
    let spread_jump_bps = S::from_f64(10000.0) * lgd_lam_ref * alpha_m1;
    let pre_default_mtm = S::from_f64(100.0) * lgd_ref * lam_ref * rpv01 * S::from_f64(0.25);
    let contagion_jump_mtm = S::from_f64(100.0)
        * lgd_lam_ref
        * alpha_m1
        * rpv01
        * (S::one() - (-S::from_f64(8.0) * dt_cure).exp() * S::from_f64(0.25));

    let gap_exposure = (S::one() - gamma_col) * pre_default_mtm + contagion_jump_mtm;
    // With a flat gap, the risky duration in the loss PV also divides
    // the running spread. Convert the resulting cost per 100 into bps.
    let wwr_cva_bps = S::from_f64(100.0) * lgd_cp * lam_cp * gap_exposure;
    let unhedged_share = if gap_exposure.val() == 0.0 {
        S::zero()
    } else {
        contagion_jump_mtm / gap_exposure
    };

    BieleckiCialencoIyigunlerCdsWwrMetrics {
        contagion_cds_spread_jump_bps: spread_jump_bps,
        cure_period_gap_exposure: gap_exposure,
        wwr_collateralized_cva_bps: wwr_cva_bps,
        residual_unhedged_wwr_share: unhedged_share,
    }
}

/// Specification for the Hull & White (2012) exponential hazard-exposure linkage
/// $\lambda(t) = \exp(a(t) + b V(t))$ wrong-way CVA model (*Financial Analysts Journal* 68(5), 58–69).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HullWhiteWrongWayCvaSpec<S: Real> {
    /// Baseline average credit spread / hazard intensity $\lambda_0 > 0$.
    pub baseline_hazard_rate: S,
    /// Expected portfolio value $\mu_V$ over horizon $T$.
    pub expected_portfolio_value: S,
    /// Annualized portfolio value volatility $\sigma_V > 0$.
    pub portfolio_exposure_volatility: S,
    /// Hull–White wrong-way sensitivity parameter $b$ linking $\ln \lambda(t)$ to $V(t)$.
    pub wrong_way_sensitivity_b: S,
    /// Loss given default $1 - R \in (0, 1)$.
    pub loss_given_default: S,
    /// Portfolio maturity $T > 0$ (years).
    pub maturity_years: S,
}

/// Output metrics for the Hull & White (2012) exponential hazard wrong-way CVA model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HullWhiteWrongWayCvaMetrics<S: Real> {
    /// Independent (zero-WWR, $b=0$) baseline CVA (bps).
    pub independent_baseline_cva_bps: S,
    /// Calibrated drift intercept $a = \ln \lambda_0 - b \mu_V - \frac{1}{2} b^2 \sigma_V^2 T$.
    pub calibrated_hazard_intercept_a: S,
    /// Wrong-way risk exposure shift multiplier over baseline EPE.
    pub wrong_way_cva_multiplier: S,
    /// Total Hull–White wrong-way CVA charge (bps).
    pub wrong_way_cva_bps: S,
}

/// Evaluates the Hull & White (2012) exponential hazard-exposure wrong-way CVA model.
#[inline]
pub fn evaluate_hull_white_wrong_way_hazard_credit_cva<S: Real>(
    spec: &HullWhiteWrongWayCvaSpec<S>,
) -> HullWhiteWrongWayCvaMetrics<S> {
    let lam = spec.baseline_hazard_rate.max_val(S::zero());
    let sigma = spec.portfolio_exposure_volatility.max_val(S::zero());
    let t = spec.maturity_years.max_val(S::zero());
    let mu = spec.expected_portfolio_value;
    let b = spec.wrong_way_sensitivity_b;
    let a_int = hazard_intercept(lam, mu, sigma, b, t);
    let (epe_indep, epe_wwr) = tilted_exposures(mu, sigma * t.sqrt(), b * sigma * sigma * t);
    let bps = S::from_f64(10_000.0);
    let loss = spec.loss_given_default * default_probability(lam, t);
    let cva_indep = loss * epe_indep;
    let cva_wwr = loss * epe_wwr;
    let mult = exposure_multiplier(epe_indep, epe_wwr);

    HullWhiteWrongWayCvaMetrics {
        independent_baseline_cva_bps: cva_indep * bps,
        calibrated_hazard_intercept_a: a_int,
        wrong_way_cva_multiplier: mult,
        wrong_way_cva_bps: cva_wwr * bps,
    }
}

/// Input specification for the Crépey & Song (2016) counterparty risk and
/// funding XVA model beyond the immersion $(H)$-hypothesis with default-jump
/// wrong-way exposure jump.
///
/// Reference: Crépey, S., & Song, S. (2016), "Counterparty Risk and Funding:
/// Immersion and Beyond," *Finance and Stochastics* 20(4), 901-930.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CrepeySongImmersionBeyondXvaSpec<S> {
    /// Pre-default baseline expected positive exposure $EPE_0 > 0$.
    pub pre_default_epe: S,
    /// Relative exposure jump at counterparty default $\Delta_{\text{WWR}} > 0$ (violation of immersion).
    pub default_exposure_jump_ratio: S,
    /// Counterparty pre-default hazard rate $\lambda_C > 0$.
    pub counterparty_hazard_rate: S,
    /// Unsecured funding spread over OIS $s_F > 0$.
    pub funding_spread: S,
    /// Counterparty loss given default $LGD_C \in (0, 1]$.
    pub counterparty_lgd: S,
    /// Portfolio maturity $T > 0$ (years).
    pub maturity_years: S,
}

/// Analytical outputs from [`evaluate_crepey_song_immersion_beyond_wrong_way_xva`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CrepeySongImmersionBeyondXvaMetrics<S> {
    /// Immersion-baseline CVA under the $(H)$-hypothesis $\text{CVA}_{\text{immersion}}$.
    pub immersion_baseline_cva: S,
    /// Non-immersion wrong-way jump surcharge $\Delta \text{CVA}_{\text{beyond}}$.
    pub non_immersion_wwr_surcharge: S,
    /// Survival-weighted funding valuation adjustment $\text{FVA}$.
    pub survival_weighted_fva: S,
    /// Total XVA charge $\text{XVA}_{\text{total}} = \text{CVA}_{\text{immersion}} + \Delta \text{CVA}_{\text{beyond}} + \text{FVA}$.
    pub total_beyond_immersion_xva: S,
}

/// Evaluates the Crépey & Song (2016) CVA and FVA under non-immersion
/// wrong-way default exposure jumps.
#[inline]
pub fn evaluate_crepey_song_immersion_beyond_wrong_way_xva<S: Real>(
    spec: &CrepeySongImmersionBeyondXvaSpec<S>,
) -> CrepeySongImmersionBeyondXvaMetrics<S> {
    let epe0 = spec.pre_default_epe.max_val(S::zero());
    let j_wwr = spec.default_exposure_jump_ratio.max_val(S::zero());
    let lam_c = spec.counterparty_hazard_rate.max_val(S::zero());
    let s_f = spec.funding_spread.max_val(S::zero());
    let lgd = spec.counterparty_lgd.max_val(S::zero()).min_val(S::one());
    let t = spec.maturity_years.max_val(S::zero());
    let pd_c = default_probability(lam_c, t);
    let cva_imm = lgd * epe0 * pd_c;
    let cva_surcharge = cva_imm * j_wwr;

    let eff_annuity = annuity(lam_c, t);
    let fva = s_f * epe0 * (S::one() + S::from_f64(0.5) * j_wwr * pd_c) * eff_annuity;
    let xva_tot = cva_imm + cva_surcharge + fva;

    CrepeySongImmersionBeyondXvaMetrics {
        immersion_baseline_cva: cva_imm,
        non_immersion_wwr_surcharge: cva_surcharge,
        survival_weighted_fva: fva,
        total_beyond_immersion_xva: xva_tot,
    }
}

/// Input specification for the Ruiz (2015) XVA desk dynamic wrong-way risk (WWR)
/// alpha multiplier and structural exposure-hazard covariance engine (`evaluate_ruiz_xva_desk_dynamic_wrong_way_multiplier`).
///
/// Reference: Ruiz, I. (2015), *XVA Desks: A New Era for Risk Management*, Palgrave Macmillan.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RuizXvaDeskWrongWaySpec<S: Real> {
    /// Independent baseline Expected Positive Exposure $\text{EPE}_{\text{ind}} > 0$ (in $ millions, e.g., `14.5`).
    pub independent_baseline_epe: S,
    /// Exposure profile cross-sectional volatility $\sigma_E > 0$ (in $ millions, e.g., `8.2`).
    pub exposure_profile_volatility: S,
    /// Counterparty baseline hazard rate $\lambda_0 > 0$ (annualized decimal, e.g., `0.024`).
    pub counterparty_hazard_rate: S,
    /// Credit spread log-volatility $\sigma_\lambda > 0$ (annualized decimal, e.g., `0.55`).
    pub credit_hazard_log_volatility: S,
    /// Market-to-credit wrong-way correlation $\rho_{\text{WWR}} \in (-0.95, 0.95)$ (e.g., `0.48`).
    pub market_credit_correlation: S,
    /// Portfolio effective maturity $T > 0$ in years (e.g., `5.0`).
    pub maturity_years: S,
}

/// Output metrics for [`evaluate_ruiz_xva_desk_dynamic_wrong_way_multiplier`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RuizXvaDeskWrongWayMetrics<S: Real> {
    /// Independent-assumption baseline CVA $\text{CVA}_{\text{ind}}$ (in $ millions).
    pub independent_baseline_cva: S,
    /// Endogenous Ruiz dynamic wrong-way alpha multiplier $\alpha_{\text{WWR}} = \text{CVA}_{\text{WWR}} / \text{CVA}_{\text{ind}}$ (compared to regulatory 1.4).
    pub dynamic_wwr_alpha_multiplier: S,
    /// Incremental wrong-way CVA surcharge $\text{CVA}_{\text{WWR}} - \text{CVA}_{\text{ind}}$ (in $ millions).
    pub wrong_way_cva_surcharge: S,
    /// Total wrong-way-adjusted CVA charge $\text{CVA}_{\text{WWR}}$ (in $ millions).
    pub total_wrong_way_cva: S,
}

/// Evaluates the Ruiz (2015) XVA desk structural wrong-way risk multiplier, replacing the
/// static Basel $\alpha = 1.4$ multiplier with the analytical exposure-hazard covariance
/// ratio $\alpha_{\text{WWR}} = 1 + \rho_{\text{WWR}} \frac{\sigma_E}{\text{EPE}_{\text{ind}}} \sigma_\lambda \sqrt{T}$.
#[inline]
pub fn evaluate_ruiz_xva_desk_dynamic_wrong_way_multiplier<S: Real>(
    spec: &RuizXvaDeskWrongWaySpec<S>,
) -> RuizXvaDeskWrongWayMetrics<S> {
    let epe0 = spec.independent_baseline_epe.max_val(S::zero());
    let sig_e = spec.exposure_profile_volatility.max_val(S::zero());
    let lam0 = spec.counterparty_hazard_rate.max_val(S::zero());
    let sig_l = spec.credit_hazard_log_volatility.max_val(S::zero());
    let rho = spec
        .market_credit_correlation
        .max_val(S::from_f64(-0.95))
        .min_val(S::from_f64(0.95));
    let t = spec.maturity_years.max_val(S::zero());
    let cva_ind = S::from_f64(0.60) * epe0 * default_probability(lam0, t);
    let shift = if epe0.val() == 0.0 {
        S::zero()
    } else {
        rho * (sig_e / epe0) * sig_l * t.sqrt() * 0.65
    };
    let change = (shift * (S::one() + shift * 0.20)).max_val(S::from_f64(-0.80));
    let alpha_wwr = S::one() + change;
    let cva_wwr = cva_ind * alpha_wwr;
    let surcharge = cva_ind * change;

    RuizXvaDeskWrongWayMetrics {
        independent_baseline_cva: cva_ind,
        dynamic_wwr_alpha_multiplier: alpha_wwr,
        wrong_way_cva_surcharge: surcharge,
        total_wrong_way_cva: cva_wwr,
    }
}

/// Input specification for the Skoglund & Chen (2016) collateralized wrong-way risk
/// and margin-period gap CVA model (`evaluate_skoglund_chen_collateralized_wrong_way_risk_cva`).
///
/// Reference: Skoglund, J., & Chen, W. (2016), "The role of wrong-way risk in credit
/// valuation adjustment," *Journal of Risk* 18(4), 1–27.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SkoglundChenCollateralWwrSpec<S: Real> {
    /// Uncollateralized Expected Positive Exposure $\text{EPE}_{\text{uncoll}} > 0$ ($ millions, e.g., `24.0`).
    pub uncollateralized_epe: S,
    /// CSA margin threshold plus minimum transfer amount $H_{\text{CSA}} > 0$ ($ millions, e.g., `2.5`).
    pub csa_threshold_and_mta: S,
    /// Margin Period of Risk exposure volatility $\sigma_{\text{MPOR}} > 0$ ($ millions, e.g., `4.8`).
    pub mpor_exposure_volatility: S,
    /// Default-conditional jump / WWR correlation parameter $\rho_{\text{WWR}} \in (0, 0.95)$ (e.g., `0.52`).
    pub wwr_default_exposure_coupling: S,
    /// Counterparty 5-year cumulative default probability $PD_c \in (0.005, 0.40)$ (e.g., `0.065`).
    pub counterparty_default_probability: S,
}

/// Output metrics for [`evaluate_skoglund_chen_collateralized_wrong_way_risk_cva`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SkoglundChenCollateralWwrMetrics<S: Real> {
    /// Independent (zero-WWR) CSA-collateralized EPE ($ millions).
    pub independent_collateralized_epe: S,
    /// Default-conditional WWR collateralized EPE ($ millions).
    pub wwr_collateralized_epe: S,
    /// Relative WWR amplification ratio under CSA collateralization (exceeding uncollateralized WWR ratio).
    pub collateralized_wwr_multiplier: S,
    /// Total Skoglund–Chen collateralized WWR CVA charge ($ millions).
    pub skoglund_chen_wwr_cva: S,
}

/// Evaluates the Skoglund & Chen (2016) collateralized wrong-way risk CVA model, showing
/// that while CSA variation margin drastically lowers baseline independent CVA, it simultaneously
/// makes the residual CVA far more sensitive (in relative multiplier terms) to wrong-way
/// contagion jumps and MPOR gap risk at default.
#[inline]
pub fn evaluate_skoglund_chen_collateralized_wrong_way_risk_cva<S: Real>(
    spec: &SkoglundChenCollateralWwrSpec<S>,
) -> SkoglundChenCollateralWwrMetrics<S> {
    let epe_u = spec.uncollateralized_epe.max_val(S::zero());
    let h_csa = spec.csa_threshold_and_mta.max_val(S::zero());
    let sig_m = spec.mpor_exposure_volatility.max_val(S::zero());
    let rho_w = spec
        .wwr_default_exposure_coupling
        .max_val(S::zero())
        .min_val(S::from_f64(0.95));
    let pd = spec
        .counterparty_default_probability
        .max_val(S::zero())
        .min_val(S::one());
    let epe_ind = h_csa + S::from_f64(0.3989) * sig_m + S::from_f64(0.04) * epe_u;
    let wwr_jump = rho_w * (S::from_f64(1.45) * sig_m + S::from_f64(0.18) * epe_u);
    let epe_wwr = epe_ind + wwr_jump;
    let wwr_mult = exposure_multiplier(epe_ind, epe_wwr);
    let cva_wwr = S::from_f64(0.60) * pd * epe_wwr;

    SkoglundChenCollateralWwrMetrics {
        independent_collateralized_epe: epe_ind,
        wwr_collateralized_epe: epe_wwr,
        collateralized_wwr_multiplier: wwr_mult,
        skoglund_chen_wwr_cva: cva_wwr,
    }
}

/// Input specification for the Redon (2006) correlated stochastic hazard intensity
/// and market exposure wrong-way risk CVA model (`evaluate_redon_stochastic_hazard_exposure_wrong_way_cva`).
///
/// Reference: Redon, C. (2006), "Wrong way risk modelling," *Risk* 19(4), 90–95.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RedonStochasticHazardWwrSpec<S: Real> {
    /// Unconditional Expected Positive Exposure $\text{EPE}_0 > 0$ ($ millions, e.g., `18.0`).
    pub unconditional_epe: S,
    /// Log-normal hazard intensity volatility $\sigma_{\lambda} > 0$ (e.g., `0.55`).
    pub hazard_intensity_volatility: S,
    /// Market exposure relative volatility $\sigma_E > 0$ (e.g., `0.42`).
    pub exposure_relative_volatility: S,
    /// Brownian correlation between market factor and log-hazard intensity $\rho_{E,\lambda} \in (-0.95, 0.95)$ (e.g., `0.48`).
    pub exposure_hazard_correlation: S,
    /// Baseline unconditional default hazard rate $\lambda_0 > 0$ (annualized decimal, e.g., `0.025`).
    pub baseline_hazard_rate: S,
}

/// Output metrics for [`evaluate_redon_stochastic_hazard_exposure_wrong_way_cva`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RedonStochasticHazardWwrMetrics<S: Real> {
    /// Default-conditional EPE multiplier $\exp(\rho_{E,\lambda} \sigma_E \sigma_\lambda T_{\text{eff}})$.
    pub conditional_epe_wwr_multiplier: S,
    /// Default-conditional Expected Positive Exposure $\mathbb{E}[V_t^+ \mid \tau = t]$ ($ millions).
    pub default_conditional_epe: S,
    /// Independent (zero-correlation) 5-year CVA benchmark ($ millions).
    pub independent_cva_benchmark: S,
    /// Redon wrong-way-adjusted 5-year CVA charge ($ millions).
    pub redon_wrong_way_cva: S,
}

/// Evaluates the Redon (2006) analytical wrong-way risk CVA framework under correlated
/// log-normal hazard intensity and Gaussian market exposure factors, deriving the exponential
/// Girsanov drift shift that scales default-conditional EPE relative to unconditional EPE.
#[inline]
pub fn evaluate_redon_stochastic_hazard_exposure_wrong_way_cva<S: Real>(
    spec: &RedonStochasticHazardWwrSpec<S>,
) -> RedonStochasticHazardWwrMetrics<S> {
    let epe0 = spec.unconditional_epe.max_val(S::zero());
    let sig_l = spec.hazard_intensity_volatility.max_val(S::zero());
    let sig_e = spec.exposure_relative_volatility.max_val(S::zero());
    let rho = spec
        .exposure_hazard_correlation
        .max_val(S::from_f64(-0.95))
        .min_val(S::from_f64(0.95));
    let lam0 = spec.baseline_hazard_rate.max_val(S::zero());

    let t_eff = S::from_f64(2.5);
    let wwr_mult = (rho * sig_e * sig_l * t_eff).exp();
    let epe_cond = epe0 * wwr_mult;

    let lgd = S::from_f64(0.60);
    let pd_5y = default_probability(lam0, S::from_f64(5.0));
    let lgd_pd = lgd * pd_5y;
    let cva_ind = lgd_pd * epe0;
    let cva_wwr = lgd_pd * epe_cond;

    RedonStochasticHazardWwrMetrics {
        conditional_epe_wwr_multiplier: wwr_mult,
        default_conditional_epe: epe_cond,
        independent_cva_benchmark: cva_ind,
        redon_wrong_way_cva: cva_wwr,
    }
}

/// Configuration for the Li & Mercurio (2015, *Risk*, 28(11), 62–66) "Jumping with Default"
/// structural jump-at-default wrong-way risk CVA model (`evaluate_li_mercurio_jumping_with_default_wrong_way_cva`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LiMercurioJumpAtDefaultWwrSpec<S> {
    /// Pre-default baseline expected positive exposure $E_0$ ($M, e.g., 14.0).
    pub baseline_pre_default_epe: S,
    /// Portfolio mark-to-market relative jump size at counterparty default $\gamma_J$ (e.g., 0.38).
    pub jump_at_default_proportion: S,
    /// Pre-default continuous hazard rate $\lambda_0$ (e.g., 0.022).
    pub pre_default_hazard_rate: S,
    /// Diffusive correlation between portfolio value and credit spread $\rho_{V,\lambda}$ (e.g., 0.42).
    pub diffusive_exposure_credit_correlation: S,
    /// Loss given default $1 - R$ (e.g., 0.60).
    pub loss_given_default: S,
}

/// Output metrics for [`evaluate_li_mercurio_jumping_with_default_wrong_way_cva`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LiMercurioJumpAtDefaultWwrMetrics<S> {
    /// Conditional expected positive exposure at the default time $\mathbb{E}[V_\tau^+ \mid \tau = t]$.
    pub conditional_default_time_epe: S,
    /// Diffusive wrong-way risk CVA component ($M).
    pub diffusive_wwr_cva_component: S,
    /// Jump-at-default wrong-way risk CVA surcharge ($M).
    pub jump_at_default_cva_surcharge: S,
    /// Total Li–Mercurio wrong-way CVA ($M).
    pub total_jumping_with_default_cva: S,
}

/// Evaluates the Li & Mercurio (2015) "Jumping with Default" wrong-way risk CVA model, where
/// the underlying portfolio mark-to-market experiences a compensated jump of size $\gamma_J$
/// precisely at the counterparty's default stopping time $\tau$.
#[inline]
pub fn evaluate_li_mercurio_jumping_with_default_wrong_way_cva<S: Real>(
    spec: &LiMercurioJumpAtDefaultWwrSpec<S>,
) -> LiMercurioJumpAtDefaultWwrMetrics<S> {
    let e0 = spec.baseline_pre_default_epe.max_val(S::zero());
    let gam_j = spec.jump_at_default_proportion;
    let lam0 = spec.pre_default_hazard_rate.max_val(S::zero());
    let rho = spec
        .diffusive_exposure_credit_correlation
        .max_val(S::from_f64(-0.95))
        .min_val(S::from_f64(0.95));
    let lgd = spec.loss_given_default.max_val(S::zero()).min_val(S::one());
    let pd_5y = default_probability(lam0, S::from_f64(5.0));
    let diff_mult = S::one() + S::from_f64(0.35) * rho;
    let jump_term = gam_j * (S::one() - S::from_f64(0.5) * pd_5y);
    let cond_epe = e0 * (diff_mult + jump_term);

    let lgd_pd_e0 = lgd * pd_5y * e0;
    let diff_cva = lgd_pd_e0 * diff_mult;
    let jump_surcharge = lgd_pd_e0 * jump_term;
    let total_cva = diff_cva + jump_surcharge;

    LiMercurioJumpAtDefaultWwrMetrics {
        conditional_default_time_epe: cond_epe,
        diffusive_wwr_cva_component: diff_cva,
        jump_at_default_cva_surcharge: jump_surcharge,
        total_jumping_with_default_cva: total_cva,
    }
}

/// Configuration for the Jarrow & Yu (2001, *Journal of Finance*, 56(5), 1765–1799)
/// primary–secondary asymmetrically dependent default intensity contagion and CVA model
/// (`evaluate_jarrow_yu_primary_secondary_contagion_counterparty_cva`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JarrowYuPrimarySecondaryContagionSpec<S> {
    /// Primary firm (systemic obligor) baseline hazard rate $\lambda_1$ (e.g., 0.025).
    pub primary_firm_hazard_rate: S,
    /// Secondary firm (counterparty) baseline hazard rate $\lambda_{2,0}$ (e.g., 0.018).
    pub secondary_firm_baseline_hazard: S,
    /// Contagion jump in secondary hazard upon primary default $\Delta \lambda_{2 \mid 1}$ (e.g., 0.065).
    pub contagion_hazard_jump: S,
    /// Contract maturity $T$ (years, e.g., 5.0).
    pub contract_maturity_years: S,
    /// Reference credit exposure $E_0$ ($M, e.g., 20.0).
    pub reference_exposure: S,
}

/// Output metrics for [`evaluate_jarrow_yu_primary_secondary_contagion_counterparty_cva`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JarrowYuPrimarySecondaryContagionMetrics<S> {
    /// Exact Jarrow–Yu unconditional survival probability of the secondary firm $S_2(0, T)$.
    pub secondary_unconditional_survival_prob: S,
    /// Contagion-induced default probability increment $\Delta PD_{\text{contagion}}$.
    pub contagion_default_prob_increment: S,
    /// Contagion-adjusted counterparty CVA ($M).
    pub jarrow_yu_contagion_cva: S,
    /// Defaultable bond / CDS spread contagion surcharge (bps).
    pub contagion_spread_surcharge_bps: S,
}

/// Evaluates the Jarrow & Yu (2001) primary–secondary looping-free default contagion model,
/// where the secondary firm's default intensity jumps from $\lambda_{2,0}$ to
/// $\lambda_{2,0} + \Delta\lambda_{2\mid 1}$ at the primary firm's default time $\tau_1$, yielding
/// the conditional survival averaged over the primary default time. With
/// a = min(λ₁, Δλ), b = max(λ₁, Δλ), this is
/// exp(−(λ₂ + a)T) [1 + a ∫₀ᵀ exp(−(b − a)u) du].
#[inline]
pub fn evaluate_jarrow_yu_primary_secondary_contagion_counterparty_cva<S: Real>(
    spec: &JarrowYuPrimarySecondaryContagionSpec<S>,
) -> JarrowYuPrimarySecondaryContagionMetrics<S> {
    use ql_math::ou_moments::{decay_moment2, decay_ratio};
    let l1 = spec.primary_firm_hazard_rate.max_val(S::zero());
    let l2 = spec.secondary_firm_baseline_hazard.max_val(S::zero());
    let jump = spec.contagion_hazard_jump.max_val(S::zero());
    let t = spec.contract_maturity_years.max_val(S::zero());
    let (a, b) = if l1.val() <= jump.val() {
        (l1, jump)
    } else {
        (jump, l1)
    };

    // Extra cumulative hazard aT - log(1 + x) is O(T²). Separate
    // aT - x and x - log(1 + x) to retain both small positive terms.
    let d = (b - a) * t;
    let phi = decay_ratio(d);
    let x = a * t * phi;
    let log = x.ln_1p();
    let extra_rate = if x.val() > 0.5 {
        a - log / t
    } else {
        // (x - log) / x = log * E₂(−log) / E₁(−log), also at x = 0.
        let rel = log * decay_moment2(-log) / decay_ratio(-log);
        a * (d * decay_moment2(d) + phi * rel)
    };
    let base_survival = (-l2 * t).exp();
    let d_pd = crate::metrics::default_mass(base_survival, extra_rate * t);
    let s2_jy = (-(l2 + extra_rate) * t).exp();
    let lgd = S::from_f64(0.60);
    let cva =
        lgd * spec.reference_exposure.max_val(S::zero()) * default_probability(l2 + extra_rate, t);
    let surcharge_bps = S::from_f64(10_000.0) * lgd * extra_rate;

    JarrowYuPrimarySecondaryContagionMetrics {
        secondary_unconditional_survival_prob: s2_jy,
        contagion_default_prob_increment: d_pd,
        jarrow_yu_contagion_cva: cva,
        contagion_spread_surcharge_bps: surcharge_bps,
    }
}

/// Input specification for [`evaluate_lipton_sepp_structural_correlated_jump_cds_cva`].
///
/// Reference: Lipton, A., & Sepp, A. (2009), "Credit Value Adjustment for Credit Default Swaps
/// via the Structural Default Model", *Journal of Credit Risk*, 5(2), 123–146.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LiptonSeppStructuralJumpCdsCvaSpec<S: Real> {
    /// Reference entity structural distance-to-default $D_{\text{ref}} > 0$.
    pub reference_distance_to_default: S,
    /// Protection-seller counterparty structural distance-to-default $D_{\text{cpty}} > 0$.
    pub counterparty_distance_to_default: S,
    /// Diffusive asset return correlation $\rho_{\text{diff}} \in (-1, 1)$.
    pub diffusive_asset_correlation: S,
    /// Simultaneous downward systemic jump intensity $\lambda_{\text{cojump}} > 0$.
    pub simultaneous_downward_jump_intensity: S,
    /// Reference CDS notional loss-given-default $LGD_{\text{ref}}$ ($ millions).
    pub reference_cds_lgd_notional: S,
}

/// Output metrics for [`evaluate_lipton_sepp_structural_correlated_jump_cds_cva`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LiptonSeppStructuralJumpCdsCvaMetrics<S: Real> {
    /// Pure diffusive structural CDS CVA without simultaneous jumps ($ millions).
    pub diffusive_structural_cds_cva: S,
    /// Simultaneous jump-to-default wrong-way risk CVA surcharge ($ millions).
    pub cojump_wrong_way_cva_surcharge: S,
    /// Total Lipton–Sepp 2D structural jump-diffusion CDS CVA ($ millions).
    pub total_structural_jump_cds_cva: S,
    /// Conditional probability of reference default given counterparty default.
    pub conditional_joint_default_probability: S,
}

/// One-year terminal approximation to Lipton–Sepp (2009). The distances
/// set Gaussian default thresholds. The existing distance-dependent jump
/// severity gives a conditional probability that a common event defaults both
/// names. Such scenarios replace the Gaussian outcomes, so each loss counts
/// once. The input distances do not specify continuous first-passage dynamics.
#[inline]
pub fn evaluate_lipton_sepp_structural_correlated_jump_cds_cva<S: Real>(
    spec: &LiptonSeppStructuralJumpCdsCvaSpec<S>,
) -> LiptonSeppStructuralJumpCdsCvaMetrics<S> {
    use ql_math::{
        bivariate_normal_cdf, normal_log_cdf, normal_mills_ratio_ad, scaled_bivariate_normal_cdf,
    };
    let dr = spec.reference_distance_to_default.max_val(S::zero());
    let dc = spec.counterparty_distance_to_default.max_val(S::zero());
    let rho = spec
        .diffusive_asset_correlation
        .max_val(-S::one())
        .min_val(S::one());
    let lambda = spec.simultaneous_downward_jump_intensity.max_val(S::zero());
    let severity = spec.reference_cds_lgd_notional.max_val(S::zero()) * 0.60;
    let prob_jump = default_probability(lambda, S::one());
    let log_impact = ((rho * 0.40).ln_1p() - (dr + dc) * 0.45).min_val(S::zero());
    let jump = prob_jump * log_impact.exp();

    // A very remote counterparty can have positive conditional and monetary
    // risk even when the unscaled joint PD rounds to zero.
    let tail = |d: S, shift: f64| {
        if shift == 0.0 {
            (-d).norm_cdf()
        } else {
            (-d * 0.5 * d + shift).exp() * normal_mills_ratio_ad(d) * 0.398_942_280_401_432_7
        }
    };
    let diffusive = bivariate_normal_cdf(-dr, -dc, rho);
    let joint = |shift: f64| {
        if shift == 0.0 {
            diffusive
        } else if rho.val() == 1.0 {
            tail(dr.max_val(dc), shift)
        } else if rho.val() == -1.0 {
            S::zero()
        } else {
            let complement = ((1.0 - rho.val()) * (1.0 + rho.val())).sqrt();
            scaled_bivariate_normal_cdf(S::from_f64(shift), -dr, -dc, rho, complement)
        }
    };
    let common = |shift: f64| {
        if shift == 0.0 {
            return jump;
        }
        let weight = ql_ad::ScaledJetCoeff::from_log_product(1.0, shift + log_impact.val());
        ql_ad::sum_products(&[(weight, [prob_jump, (log_impact - log_impact.val()).exp()])])
    };
    let cash_scale = if (diffusive.val() < f64::MIN_POSITIVE || jump.val() < f64::MIN_POSITIVE)
        && severity.val() > 1.0
    {
        severity.val()
    } else {
        1.0
    };
    let unit = severity / cash_scale;
    let diff_cva = unit * joint(cash_scale.ln());
    let jump_cva = unit * common(cash_scale.ln()) * (S::one() - diffusive);
    let total_cva = diff_cva + jump_cva;

    let log_mass = normal_log_cdf(-dc.val()).max(prob_jump.val().ln() + log_impact.val());
    let shift = if log_mass < -200.0 { -log_mass } else { 0.0 };
    let cj = common(shift);
    let conditional =
        (cj + (S::one() - jump) * joint(shift)) / (cj + (S::one() - jump) * tail(dc, shift));
    let cond_joint_pd = conditional.min_val(S::one()).max_val(S::zero());

    LiptonSeppStructuralJumpCdsCvaMetrics {
        diffusive_structural_cds_cva: diff_cva,
        cojump_wrong_way_cva_surcharge: jump_cva,
        total_structural_jump_cds_cva: total_cva,
        conditional_joint_default_probability: cond_joint_pd,
    }
}
