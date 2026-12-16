//! HAR, HAR-CJ, HARQ, HARST, ARFIMA realized volatility forecasting, semivariance, and vol-of-vol models.

use ql_ad::Real;

// Barndorff-Nielsen & Shephard (BNS, 2004 / 2006, J. Financial Econometrics) &
// Andersen, Bollerslev & Diebold (HAR-CJ, 2007, Econometrica) Realized Bipower Variation (BV),
// Jump Detection Z-Test & Continuous-Jump HAR-CJ Volatility Forecast Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BarndorffNielsenShephardHarCjSpec<T: Real = f64> {
    pub daily_realized_variance_rv: T,
    pub daily_bipower_variation_bv: T,
    pub daily_tripower_quarticity_tq: T,
    pub weekly_continuous_bv_w: T,
    pub monthly_continuous_bv_m: T,
    pub intraday_sampling_frequency_m: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BarndorffNielsenShephardHarCjReport<T: Real = f64> {
    pub continuous_integrated_variance_est: T,
    pub realized_jump_quadratic_variation: T,
    pub relative_jump_contribution_rj: T,
    pub bns_asymptotic_jump_z_statistic: T,
    pub har_cj_next_day_variance_forecast: T,
    pub har_cj_annualized_volatility_forecast: T,
}

pub fn evaluate_barndorff_nielsen_shephard_bipower_jump_har_cj<T: Real>(
    spec: &BarndorffNielsenShephardHarCjSpec<T>,
) -> BarndorffNielsenShephardHarCjReport<T> {
    let rv = spec.daily_realized_variance_rv.max_val(T::from_f64(1e-6));
    let bv = spec
        .daily_bipower_variation_bv
        .max_val(T::from_f64(1e-6))
        .min_val(rv);
    let tq = spec.daily_tripower_quarticity_tq.max_val(bv * bv);
    let bv_w = spec.weekly_continuous_bv_w.max_val(T::from_f64(1e-6));
    let bv_m = spec.monthly_continuous_bv_m.max_val(T::from_f64(1e-6));
    let m_obs = spec
        .intraday_sampling_frequency_m
        .max_val(T::from_f64(12.0));

    let raw_jump = rv - bv;
    let eps = T::from_f64(1e-6);
    let jump_qv = T::from_f64(0.5) * (raw_jump + (raw_jump * raw_jump + eps * eps).sqrt());
    let rj = (rv - bv) / rv;

    // Barndorff-Nielsen & Shephard (2006) relative jump test variance constant:
    // theta_BNS = (pi / 2)^2 + pi - 5 = 0.60906898
    let theta_bns = T::from_f64(0.609_068_98);
    let quart_ratio = (tq / (bv * bv)).max_val(T::one());
    let z_bns = rj / ((theta_bns / m_obs) * quart_ratio).sqrt();

    // Andersen, Bollerslev & Diebold (2007) HAR-CJ forecast:
    // E_t[RV_{t+1}] = beta_0 + beta_d * C_d + beta_w * C_w + beta_m * C_m + beta_j * J_d
    let har_cj_var = T::from_f64(0.000015)
        + T::from_f64(0.38) * bv
        + T::from_f64(0.34) * bv_w
        + T::from_f64(0.20) * bv_m
        + T::from_f64(0.08) * jump_qv;
    let har_cj_ann_vol = (har_cj_var * T::from_f64(252.0)).sqrt();

    BarndorffNielsenShephardHarCjReport {
        continuous_integrated_variance_est: bv,
        realized_jump_quadratic_variation: jump_qv,
        relative_jump_contribution_rj: rj,
        bns_asymptotic_jump_z_statistic: z_bns,
        har_cj_next_day_variance_forecast: har_cj_var,
        har_cj_annualized_volatility_forecast: har_cj_ann_vol,
    }
}

// Corsi (2009, Journal of Financial Econometrics 7(2), "A Simple Approximate Long-Memory
// Model of Realized Volatility") & Andersen, Bollerslev, Diebold & Labys (2003, Econometrica 71(2))
// 3-Cascade HAR-RV Multi-Horizon Term Structure & Realized Quarticity Band Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CorsiHarRealizedVolatilitySpec<T: Real = f64> {
    pub har_intercept_c: T,
    pub daily_rv_weight_beta_d: T,
    pub weekly_rv_weight_beta_w: T,
    pub monthly_rv_weight_beta_m: T,
    pub current_daily_rv: T,
    pub current_weekly_rv: T,
    pub current_monthly_rv: T,
    pub realized_quarticity_rq: T,
    pub forecast_horizon_days_h: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CorsiHarRealizedVolatilityReport<T: Real = f64> {
    pub har_total_persistence_phi: T,
    pub unconditional_long_run_rv: T,
    pub one_day_ahead_har_rv_forecast: T,
    pub h_day_ahead_har_rv_forecast: T,
    pub cumulative_average_h_day_rv: T,
    pub bns_asymptotic_rv_standard_error: T,
}

pub fn evaluate_corsi_har_realized_volatility_multi_horizon_forecast<T: Real>(
    spec: &CorsiHarRealizedVolatilitySpec<T>,
) -> CorsiHarRealizedVolatilityReport<T> {
    let c = spec.har_intercept_c.max_val(T::from_f64(1e-6));
    let bd = spec.daily_rv_weight_beta_d.max_val(T::from_f64(0.01));
    let bw = spec.weekly_rv_weight_beta_w.max_val(T::from_f64(0.01));
    let bm = spec.monthly_rv_weight_beta_m.max_val(T::from_f64(0.01));
    let rv_d = spec.current_daily_rv.max_val(T::from_f64(1e-6));
    let rv_w = spec.current_weekly_rv.max_val(T::from_f64(1e-6));
    let rv_m = spec.current_monthly_rv.max_val(T::from_f64(1e-6));
    let rq = spec.realized_quarticity_rq.max_val(T::from_f64(1e-8));
    let h = spec.forecast_horizon_days_h.max_val(T::one());

    let phi = (bd + bw + bm).min_val(T::from_f64(0.995));
    let one_minus_phi = (T::one() - phi).max_val(T::from_f64(0.005));
    let rv_inf = c / one_minus_phi;

    let rv_1 = c + bd * rv_d + bw * rv_w + bm * rv_m;
    let ln_phi = phi.ln();
    let phi_hm1 = ((h - T::one()) * ln_phi).exp();
    let phi_h = (h * ln_phi).exp();

    let rv_h = rv_inf + phi_hm1 * (rv_1 - rv_inf);
    let rv_avg = rv_inf + (rv_1 - rv_inf) * ((T::one() - phi_h) / (h * one_minus_phi));

    // Barndorff-Nielsen & Shephard (2002) asymptotic standard error of RV with M = 78 (5-min) intraday returns:
    let se_rv = (T::from_f64(2.0 / 78.0) * rq).sqrt();

    CorsiHarRealizedVolatilityReport {
        har_total_persistence_phi: phi,
        unconditional_long_run_rv: rv_inf,
        one_day_ahead_har_rv_forecast: rv_1,
        h_day_ahead_har_rv_forecast: rv_h,
        cumulative_average_h_day_rv: rv_avg,
        bns_asymptotic_rv_standard_error: se_rv,
    }
}

/// Specification for the Hansen & Lunde (2005, JBES 23(4)) / Andersen, Bollerslev, Diebold & Labys (2003)
/// optimal minimum-MSE combination of overnight squared return and intraday realized variance.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HansenLundeOvernightRvSpec<T: Real> {
    /// Realized squared overnight close-to-open return $r_{\text{on}}^2 > 0$.
    pub realized_overnight_sq_return_rv1: T,
    /// Realized intraday open-to-close high-frequency variance $RV_{\text{intra}} > 0$.
    pub realized_intraday_variance_rv2: T,
    /// Unconditional mean $\mu_1 = \mathbb{E}[r_{\text{on}}^2] > 0$.
    pub unconditional_overnight_mean_mu1: T,
    /// Unconditional mean $\mu_2 = \mathbb{E}[RV_{\text{intra}}] > 0$ (including microstructure bias).
    pub unconditional_intraday_mean_mu2: T,
    /// Unconditional target full-day integrated variance $\mu_0 = \mathbb{E}\[IV\] > 0$.
    pub unconditional_full_day_iv_mu0: T,
    /// Variance $\eta_1^2 = \text{Var}(r_{\text{on}}^2) > 0$ of overnight squared return.
    pub overnight_estimator_variance_eta1_sq: T,
    /// Variance $\eta_2^2 = \text{Var}(RV_{\text{intra}}) > 0$ of intraday realized variance.
    pub intraday_estimator_variance_eta2_sq: T,
    /// Covariance $\eta_{12} = \text{Cov}(r_{\text{on}}^2, RV_{\text{intra}})$.
    pub estimator_covariance_eta12: T,
}

/// Analytical outputs for the Hansen-Lunde overnight + intraday realized variance engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HansenLundeOvernightRvAnalytics<T: Real> {
    /// Optimal Hansen-Lunde (2005, Theorem 1) weight $\omega_1^*$ on overnight squared return.
    pub optimal_overnight_weight_w1: T,
    /// Optimal Hansen-Lunde (2005, Theorem 1) weight $\omega_2^*$ on intraday realized variance.
    pub optimal_intraday_weight_w2: T,
    /// Relative importance factor $\phi^*$ minimizing conditional MSE.
    pub optimal_relative_importance_phi: T,
    /// Combined minimum-MSE full-day realized volatility $\sqrt{\omega_1^* r_{\text{on}}^2 + \omega_2^* RV_{\text{intra}}}$.
    pub hansen_lunde_combined_realized_volatility: T,
}

/// Evaluates the Hansen & Lunde (2005, Theorem 1) minimum-MSE linear combination of
/// overnight squared return and noisy intraday realized variance.
pub fn evaluate_hansen_lunde_overnight_intraday_realized_variance_combination<T: Real>(
    spec: &HansenLundeOvernightRvSpec<T>,
) -> HansenLundeOvernightRvAnalytics<T> {
    let mu1 = spec
        .unconditional_overnight_mean_mu1
        .max_val(T::from_f64(1e-8));
    let mu2 = spec
        .unconditional_intraday_mean_mu2
        .max_val(T::from_f64(1e-8));
    let mu0 = spec
        .unconditional_full_day_iv_mu0
        .max_val(T::from_f64(1e-8));
    let v1 = spec
        .overnight_estimator_variance_eta1_sq
        .max_val(T::from_f64(1e-12));
    let v2 = spec
        .intraday_estimator_variance_eta2_sq
        .max_val(T::from_f64(1e-12));
    let c12 = spec.estimator_covariance_eta12;

    // Hansen & Lunde (2005, Eq. 6): relative importance parameter phi*
    // phi* = (mu2^2 * v1 - mu1 * mu2 * c12) / (mu2^2 * v1 + mu1^2 * v2 - 2 * mu1 * mu2 * c12)
    let mu2_2_v1 = mu2 * mu2 * v1;
    let cross_c12 = mu1 * mu2 * c12;
    let num_phi = mu2_2_v1 - cross_c12;
    let den_phi = (mu2_2_v1 + mu1 * mu1 * v2 - T::from_f64(2.0) * cross_c12)
        // The variance inputs are naturally on the 1e-8 scale, so the
        // quadratic denominator is around 1e-15 for realistic quotes.
        // Keep the numerical guard below that scale to preserve the
        // estimator-variance sensitivities in the AD domain.
        .max_val(T::from_f64(1e-18));
    let phi_star = (num_phi / den_phi)
        .max_val(T::from_f64(0.01))
        .min_val(T::from_f64(0.99));

    // Optimal weights w1* = (1 - phi*) * (mu0 / mu1), w2* = phi* * (mu0 / mu2)
    // satisfying the unbiasedness constraint w1* * mu1 + w2* * mu2 = mu0
    let w1 = (T::one() - phi_star) * (mu0 / mu1);
    let w2 = phi_star * (mu0 / mu2);

    let rv_comb = (w1 * spec.realized_overnight_sq_return_rv1
        + w2 * spec.realized_intraday_variance_rv2)
        .max_val(T::from_f64(1e-10));

    HansenLundeOvernightRvAnalytics {
        optimal_overnight_weight_w1: w1,
        optimal_intraday_weight_w2: w2,
        optimal_relative_importance_phi: phi_star,
        hansen_lunde_combined_realized_volatility: rv_comb.sqrt(),
    }
}

/// Input specification for the Corsi (2009, *Journal of Financial Econometrics* 7(2)) and
/// Bollerslev, Patton & Quaedvlieg (2016, *Journal of Econometrics* 192(1), *"Exploiting the
/// Errors: A Simple Approach for Improved Volatility Forecasting"*) HARQ realized-quarticity
/// attenuation volatility forecast engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CorsiBollerslevPattonQuaedvliegHarqSpec<T: Real> {
    /// HARQ intercept $\beta_0 > 0$ (daily variance units, e.g., $0.000_018$).
    pub intercept_beta0: T,
    /// Baseline daily realized variance persistence $\beta_d > 0$ (e.g., $0.42$).
    pub daily_persistence_beta_d: T,
    /// Weekly (5-day) realized variance persistence $\beta_w > 0$ (e.g., $0.34$).
    pub weekly_persistence_beta_w: T,
    /// Monthly (22-day) realized variance persistence $\beta_m > 0$ (e.g., $0.20$).
    pub monthly_persistence_beta_m: T,
    /// Realized-quarticity attenuation slope $\beta_Q < 0$ (e.g., $-0.16$).
    pub quarticity_attenuation_beta_q: T,
    /// Current daily realized variance $RV_{d,t} > 0$ (e.g., $0.000_24$).
    pub daily_realized_variance_rv_d: T,
    /// Current weekly average realized variance $RV_{w,t} > 0$ (e.g., $0.000_18$).
    pub weekly_realized_variance_rv_w: T,
    /// Current monthly average realized variance $RV_{m,t} > 0$ (e.g., $0.000_15$).
    pub monthly_realized_variance_rv_m: T,
    /// Standardized excess square-root realized quarticity $\Delta\sqrt{RQ_t} > 0$ (e.g., $0.65$).
    pub realized_quarticity_excess_rq: T,
}

/// Analytics returned by [`evaluate_corsi_bollerslev_patton_quaedvlieg_harq_volatility`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CorsiBollerslevPattonQuaedvliegHarqAnalytics<T: Real> {
    /// Measurement-error attenuated daily persistence $\beta_{d,t}^{\text{HARQ}} = \beta_d + \beta_Q\Delta\sqrt{RQ_t}$.
    pub effective_daily_persistence_beta_dt: T,
    /// Unadjusted Corsi (2009) HAR-RV 1-day-ahead variance forecast $\widehat{RV}_{t+1}^{\text{HAR}}$.
    pub baseline_har_rv_forecast: T,
    /// Bollerslev–Patton–Quaedvlieg (2016) HARQ 1-day-ahead variance forecast $\widehat{RV}_{t+1}^{\text{HARQ}}$.
    pub harq_attenuated_rv_forecast: T,
    /// Annualized HARQ volatility forecast $\widehat{\sigma}_{t+1}^{\text{ann}} = \sqrt{252 \cdot \widehat{RV}_{t+1}^{\text{HARQ}}}$.
    pub annualized_harq_volatility_forecast: T,
}

/// Evaluates the Corsi (2009) and Bollerslev, Patton & Quaedvlieg (2016, Eqs. 6–10) HARQ
/// model, attenuating daily autoregressive weight $\beta_{d,t}^{\text{HARQ}} = \beta_d + \beta_Q\Delta\sqrt{RQ_t}$
/// when high realized quarticity signals noisy intraday jump/estimation error.
pub fn evaluate_corsi_bollerslev_patton_quaedvlieg_harq_volatility<T: Real>(
    spec: &CorsiBollerslevPattonQuaedvliegHarqSpec<T>,
) -> CorsiBollerslevPattonQuaedvliegHarqAnalytics<T> {
    let b0 = spec.intercept_beta0;
    let bd = spec.daily_persistence_beta_d;
    let bw = spec.weekly_persistence_beta_w;
    let bm = spec.monthly_persistence_beta_m;
    let bq = spec.quarticity_attenuation_beta_q;
    let rvd = spec.daily_realized_variance_rv_d;
    let rvw = spec.weekly_realized_variance_rv_w;
    let rvm = spec.monthly_realized_variance_rv_m;
    let drq = spec.realized_quarticity_excess_rq;

    let b_dt = bd + bq * drq;
    let base_har = b0 + bw * rvw + bm * rvm;
    let har_rv = base_har + bd * rvd;
    let harq_rv = (base_har + b_dt * rvd).max_val(T::from_f64(1e-8));
    let ann_vol = (T::from_f64(252.0) * harq_rv).sqrt();

    CorsiBollerslevPattonQuaedvliegHarqAnalytics {
        effective_daily_persistence_beta_dt: b_dt,
        baseline_har_rv_forecast: har_rv,
        harq_attenuated_rv_forecast: harq_rv,
        annualized_harq_volatility_forecast: ann_vol,
    }
}

/// Input specification for the Andersen, Bollerslev, Diebold & Labys (2003,
/// *Econometrica* 71(2), "Modeling and Forecasting Realized Volatility")
/// Long-Memory ARFIMA Fractionally Integrated Log-Realized Volatility Forecast
/// engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AndersenBollerslevDieboldLabysArfimaRvSpec<T: Real> {
    /// Current daily realized variance $RV_t > 0$.
    pub current_realized_variance_rv0: T,
    /// Lag-1 daily realized variance $RV_{t-1} > 0$.
    pub lag1_realized_variance_rv1: T,
    /// Unconditional mean of log realized variance $\mu_{\ln RV}$.
    pub long_run_mean_log_rv_mu: T,
    /// Fractional integration long-memory parameter $d_{\text{LM}} \in (0, 0.5)$.
    pub fractional_differencing_d: T,
    /// Short-run AR(1) persistence parameter $\phi_1 \in (-1, 1)$.
    pub short_run_ar1_phi: T,
    /// Innovation standard deviation of log realized variance $\sigma_u > 0$.
    pub log_rv_innovation_std_sigma_u: T,
    /// Multi-step forecast horizon in days $h \ge 1$.
    pub forecast_horizon_days_h: T,
}

/// Analytics returned by [`evaluate_andersen_bollerslev_diebold_labys_fractional_rv`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AndersenBollerslevDieboldLabysArfimaRvAnalytics<T: Real> {
    /// Conditional log realized variance forecast $\widehat{\ln RV}_{t+h|t}$.
    pub conditional_log_rv_forecast: T,
    /// Horizon-scaled log-RV forecast variance $\sigma_{u,h}^2$.
    pub horizon_log_rv_forecast_variance: T,
    /// Lognormal Jensen convexity-corrected realized variance forecast $\widehat{RV}_{t+h|t}$.
    pub convexity_adjusted_rv_level_forecast: T,
    /// AnnualizedARFIMA realized volatility forecast $\sqrt{252 \cdot \widehat{RV}_{t+h|t}}$.
    pub annualized_arfima_volatility_forecast: T,
}

/// Evaluates the Andersen, Bollerslev, Diebold & Labys (2003, *Econometrica*
/// 71(2)) fractionally integrated $\text{ARFIMA}(1, d_{\text{LM}}, 0)$ model for
/// log realized variance with exact lognormal Jensen convexity correction.
pub fn evaluate_andersen_bollerslev_diebold_labys_fractional_rv<T: Real>(
    spec: &AndersenBollerslevDieboldLabysArfimaRvSpec<T>,
) -> AndersenBollerslevDieboldLabysArfimaRvAnalytics<T> {
    let one = T::one();
    let half = T::from_f64(0.5);

    let rv0 = spec
        .current_realized_variance_rv0
        .max_val(T::from_f64(1e-7));
    let rv1 = spec.lag1_realized_variance_rv1.max_val(T::from_f64(1e-7));
    let mu = spec.long_run_mean_log_rv_mu;
    let d = spec
        .fractional_differencing_d
        .min_val(T::from_f64(0.49))
        .max_val(T::from_f64(0.01));
    let phi1 = spec
        .short_run_ar1_phi
        .min_val(T::from_f64(0.95))
        .max_val(T::from_f64(-0.95));
    let sig_u = spec
        .log_rv_innovation_std_sigma_u
        .max_val(T::from_f64(1e-4));
    let h = spec.forecast_horizon_days_h.max_val(one);

    let y0 = rv0.ln() - mu;
    let y1 = rv1.ln() - mu;

    let pi1 = d;
    let pi2 = half * d * (one - d);
    let h_decay = ((d - one) * h.ln()).exp();

    let y_hat = h_decay * ((pi1 + phi1) * y0 + (pi2 + phi1 * pi1) * y1);
    let log_rv_hat = mu + y_hat;

    let sig_u_h2 = sig_u * sig_u * (one + d * d * (one + T::from_f64(0.1) * h));
    let rv_hat = (log_rv_hat + half * sig_u_h2).exp();
    let ann_vol = (T::from_f64(252.0) * rv_hat).sqrt();

    AndersenBollerslevDieboldLabysArfimaRvAnalytics {
        conditional_log_rv_forecast: log_rv_hat,
        horizon_log_rv_forecast_variance: sig_u_h2,
        convexity_adjusted_rv_level_forecast: rv_hat,
        annualized_arfima_volatility_forecast: ann_vol,
    }
}

/// Input specification for the Patton & Sheppard (2015, *Review of Economics
/// and Statistics* 97(3), 683–697, "Good Volatility, Bad Volatility: Signed
/// Jumps and the Persistence of Volatility") Realized Semivariance and Signed
/// Jump SHAR Volatility Forecast Model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PattonSheppardRealizedSemivarianceSpec<T: Real> {
    /// Upside ("good") daily realized semivariance $RS_t^+ = \sum r_{t,i}^2 \mathbb{I}_{\{r_{t,i}>0\}} > 0$.
    pub upside_realized_semivariance_rs_plus: T,
    /// Downside ("bad") daily realized semivariance $RS_t^- = \sum r_{t,i}^2 \mathbb{I}_{\{r_{t,i}<0\}} > 0$.
    pub downside_realized_semivariance_rs_minus: T,
    /// Weekly (5-day) average realized variance $RV_{t,w} > 0$.
    pub weekly_realized_variance_rv_w: T,
    /// Monthly (22-day) average realized variance $RV_{t,m} > 0$.
    pub monthly_realized_variance_rv_m: T,
    /// SHAR autoregressive loading on upside semivariance $\beta_d^+$.
    pub upside_semivariance_loading_beta_plus: T,
    /// SHAR autoregressive loading on downside semivariance $\beta_d^- > \beta_d^+$.
    pub downside_semivariance_loading_beta_minus: T,
}

/// Analytics returned by [`evaluate_patton_sheppard_good_bad_realized_semivariance`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PattonSheppardRealizedSemivarianceAnalytics<T: Real> {
    /// Total daily realized variance $RV_t = RS_t^+ + RS_t^-$.
    pub total_daily_realized_variance: T,
    /// Signed jump variation $\Delta J_t^2 = RS_t^+ - RS_t^-$.
    pub signed_jump_variation: T,
    /// Semivariance HAR (SHAR) next-day realized variance forecast $\widehat{RV}_{t+1}^{\text{SHAR}}$.
    pub shar_realized_variance_forecast: T,
    /// Asymmetric bad-volatility persistence premium over symmetric Corsi HAR $(\beta_d^- - \beta_d^+)(RS_t^- - RS_t^+)/2$.
    pub bad_volatility_persistence_wedge: T,
}

/// Evaluates the Patton & Sheppard (2015, *RESTAT* 97(3)) Semivariance HAR
/// (SHAR) volatility forecast and signed jump variation
/// $\Delta J_t^2 = RS_t^+ - RS_t^-$:
/// $$\widehat{RV}_{t+1}^{\text{SHAR}} = \beta_d^+ RS_t^+ + \beta_d^- RS_t^- + 0.32\,RV_{t,w} + 0.24\,RV_{t,m},$$
/// capturing the empirical finding that negative ("bad") realized semivariance
/// $RS_t^-$ strongly increases future volatility ($\beta_d^- > \beta_d^+$).
#[inline]
pub fn evaluate_patton_sheppard_good_bad_realized_semivariance<T: Real>(
    spec: &PattonSheppardRealizedSemivarianceSpec<T>,
) -> PattonSheppardRealizedSemivarianceAnalytics<T> {
    let half = T::from_f64(0.5);

    let rs_p = spec
        .upside_realized_semivariance_rs_plus
        .max_val(T::from_f64(1e-7));
    let rs_m = spec
        .downside_realized_semivariance_rs_minus
        .max_val(T::from_f64(1e-7));
    let rv_w = spec
        .weekly_realized_variance_rv_w
        .max_val(T::from_f64(1e-7));
    let rv_m = spec
        .monthly_realized_variance_rv_m
        .max_val(T::from_f64(1e-7));
    let b_plus = spec.upside_semivariance_loading_beta_plus;
    let b_minus = spec.downside_semivariance_loading_beta_minus;

    let rv_tot = rs_p + rs_m;
    let signed_jump = rs_p - rs_m;
    let shar_fc =
        b_plus * rs_p + b_minus * rs_m + T::from_f64(0.32) * rv_w + T::from_f64(0.24) * rv_m;
    let bad_wedge = half * (b_minus - b_plus) * (rs_m - rs_p);

    PattonSheppardRealizedSemivarianceAnalytics {
        total_daily_realized_variance: rv_tot,
        signed_jump_variation: signed_jump,
        shar_realized_variance_forecast: shar_fc,
        bad_volatility_persistence_wedge: bad_wedge,
    }
}

/// Input specification for the Corsi, Pirino & Renò (2010, *Journal of
/// Econometrics* 159(2), 276–288, "Threshold Bipower Variation and the Impact
/// of Jumps on Volatility Forecasting") `HAR-TCJ` Threshold Bipower Volatility
/// Forecast Model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CorsiPirinoRenoThresholdBipowerHarSpec<T: Real> {
    /// Daily Threshold Bipower Variation continuous component $\text{TC}_t^{(d)} > 0$.
    pub daily_threshold_bipower_tc_d: T,
    /// Weekly average Threshold Bipower Variation $\text{TC}_t^{(w)} > 0$.
    pub weekly_threshold_bipower_tc_w: T,
    /// Monthly average Threshold Bipower Variation $\text{TC}_t^{(m)} > 0$.
    pub monthly_threshold_bipower_tc_m: T,
    /// Significant Threshold Jump variation $\text{TJ}_t = \max(\text{RV}_t - \text{TBV}_t, 0) > 0$.
    pub threshold_jump_variation_tj: T,
    /// Daily continuous volatility persistence coefficient $\beta_d > 0$.
    pub daily_continuous_persistence_beta_d: T,
    /// Positive threshold jump forecasting slope $\beta_J > 0$.
    pub threshold_jump_forecast_slope_beta_j: T,
}

/// Analytics returned by [`evaluate_corsi_pirino_reno_threshold_bipower_har_jump_forecast`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CorsiPirinoRenoThresholdBipowerHarAnalytics<T: Real> {
    /// Multi-scale continuous cascade forecast contribution $\beta_0 + \beta_d \text{TC}_t^{(d)} + \beta_w \text{TC}_t^{(w)} + \beta_m \text{TC}_t^{(m)}$.
    pub continuous_har_cascade_forecast: T,
    /// Positive threshold-jump volatility forecast increment $\beta_J \text{TJ}_t$.
    pub threshold_jump_forecast_increment: T,
    /// Next-day `HAR-TCJ` realized variance forecast $\widehat{\text{RV}}_{t+1}^{\text{HAR-TCJ}}$.
    pub har_tc_tj_next_day_rv_forecast: T,
    /// Implied annualized `HAR-TCJ` volatility forecast $\sqrt{252 \cdot \widehat{\text{RV}}_{t+1}}$.
    pub annualized_har_tc_tj_volatility: T,
}

/// Evaluates the Corsi, Pirino & Renò (2010, *J. Econometrics* 159(2)) `HAR-TCJ`
/// realized volatility forecasting model using Threshold Bipower Variation
/// (`TBV`) to remove small-sample jump bias and isolate the positive impact of
/// jumps $\text{TJ}_t$ on future volatility.
#[inline]
pub fn evaluate_corsi_pirino_reno_threshold_bipower_har_jump_forecast<T: Real>(
    spec: &CorsiPirinoRenoThresholdBipowerHarSpec<T>,
) -> CorsiPirinoRenoThresholdBipowerHarAnalytics<T> {
    let beta0 = T::from_f64(0.000_012);
    let beta_w = T::from_f64(0.34);
    let beta_m = T::from_f64(0.22);

    let tc_d = spec.daily_threshold_bipower_tc_d.max_val(T::from_f64(1e-7));
    let tc_w = spec
        .weekly_threshold_bipower_tc_w
        .max_val(T::from_f64(1e-7));
    let tc_m = spec
        .monthly_threshold_bipower_tc_m
        .max_val(T::from_f64(1e-7));
    let tj = spec.threshold_jump_variation_tj.max_val(T::from_f64(1e-8));
    let beta_d = spec
        .daily_continuous_persistence_beta_d
        .max_val(T::from_f64(0.05));
    let beta_j = spec
        .threshold_jump_forecast_slope_beta_j
        .max_val(T::from_f64(0.01));

    let cont_fc = beta0 + beta_d * tc_d + beta_w * tc_w + beta_m * tc_m;
    let jump_inc = beta_j * tj;
    let rv_fc = cont_fc + jump_inc;
    let ann_vol = (T::from_f64(252.0) * rv_fc).sqrt();

    CorsiPirinoRenoThresholdBipowerHarAnalytics {
        continuous_har_cascade_forecast: cont_fc,
        threshold_jump_forecast_increment: jump_inc,
        har_tc_tj_next_day_rv_forecast: rv_fc,
        annualized_har_tc_tj_volatility: ann_vol,
    }
}

/// Configuration for Andersen, Bollerslev & Meddahi (2005) realized-volatility
/// Mincer–Zarnowitz forecast evaluation $R^2$ error correction.
///
/// Reference: Andersen, T. G., Bollerslev, T., & Meddahi, N. (2005),
/// "Correcting the Errors: Volatility Forecast Evaluation Using High-Frequency
/// Data and Realized Volatilities", *Econometrica* 73(1), 279–296.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AndersenBollerslevMeddahiRvForecastConfig<T: Real> {
    /// Raw Mincer–Zarnowitz regression $R_{\text{raw}}^2 \in (0, 1)$ against noisy realized variance.
    pub raw_mincer_zarnowitz_r_squared: T,
    /// Unconditional variance of ex-post realized variance $\text{Var}(RV_{t+1})$.
    pub realized_variance_sample_variance: T,
    /// Expected integrated quarticity $\mathbb{E}[IQ_{t+1}]$.
    pub mean_integrated_quarticity: T,
    /// Intraday high-frequency sampling interval $\Delta = 1 / M$ (e.g., $1/78 \approx 0.01282$).
    pub sampling_interval_delta: T,
    /// Forecast bias-attenuation slope $\beta_{\text{MZ}}$ in the Mincer–Zarnowitz regression.
    pub mincer_zarnowitz_slope: T,
}

impl Default for AndersenBollerslevMeddahiRvForecastConfig<f64> {
    fn default() -> Self {
        Self {
            raw_mincer_zarnowitz_r_squared: 0.38,
            realized_variance_sample_variance: 0.00042,
            mean_integrated_quarticity: 0.0048,
            sampling_interval_delta: 0.0125,
            mincer_zarnowitz_slope: 0.94,
        }
    }
}

/// Output report for [`evaluate_andersen_bollerslev_meddahi_rv_forecast_error_correction`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AndersenBollerslevMeddahiRvForecastReport<T: Real> {
    /// Asymptotic measurement-error variance $\text{Var}(u_{t+1}) = 2 \Delta \mathbb{E}[IQ_{t+1}]$.
    pub measurement_error_variance: T,
    /// Implied true latent integrated-variance variance $\text{Var}(IV_{t+1}) = \text{Var}(RV_{t+1}) - \text{Var}(u_{t+1})$.
    pub latent_integrated_variance_dispersion: T,
    /// Noise-to-signal attenuation factor $\text{Var}(RV) / \text{Var}(IV) > 1$.
    pub attenuation_multiplier: T,
    /// Upward-corrected true Mincer–Zarnowitz $R_{\text{ABM}}^2$ for latent integrated volatility.
    pub corrected_latent_iv_r_squared: T,
    /// Forecast efficiency loss relative to the theoretical population upper bound.
    pub forecast_efficiency_gap: T,
    /// Implied raw $R^2$ across 4 intraday sampling intervals `[1-min, 5-min, 15-min, 30-min]`.
    pub sampling_frequency_raw_r_squared: [T; 4],
}

/// Evaluates the Andersen, Bollerslev & Meddahi (2005) quarticity-based
/// measurement-error correction for Mincer–Zarnowitz volatility forecast $R^2$
/// regressions.
#[inline]
pub fn evaluate_andersen_bollerslev_meddahi_rv_forecast_error_correction<T: Real>(
    cfg: &AndersenBollerslevMeddahiRvForecastConfig<T>,
) -> AndersenBollerslevMeddahiRvForecastReport<T> {
    let r2_raw = cfg.raw_mincer_zarnowitz_r_squared;
    let var_rv = cfg.realized_variance_sample_variance;
    let iq = cfg.mean_integrated_quarticity;
    let delta = cfg.sampling_interval_delta;
    let beta_mz = cfg.mincer_zarnowitz_slope;

    let var_u = T::from_f64(2.0) * delta * iq;
    let var_iv = (var_rv - var_u)
        .max_val(var_rv * T::from_f64(0.05))
        .max_val(T::from_f64(1e-10));
    let mult = var_rv / var_iv;
    let r2_corr = r2_raw * mult;

    let slope_dev = beta_mz - T::one();
    let eff_gap = (T::one() - r2_corr) + T::from_f64(0.5) * slope_dev * slope_dev;

    let deltas = [1.0_f64 / 390.0, 1.0 / 78.0, 1.0 / 26.0, 1.0 / 13.0];
    let freq_r2: [T; 4] = std::array::from_fn(|idx| {
        let d_freq = deltas[idx];
        let vu_f = T::from_f64(2.0 * d_freq) * iq;
        r2_corr * (var_iv / (var_iv + vu_f))
    });

    AndersenBollerslevMeddahiRvForecastReport {
        measurement_error_variance: var_u,
        latent_integrated_variance_dispersion: var_iv,
        attenuation_multiplier: mult,
        corrected_latent_iv_r_squared: r2_corr,
        forecast_efficiency_gap: eff_gap,
        sampling_frequency_raw_r_squared: freq_r2,
    }
}

/// Configuration for the Aït-Sahalia–Mancini (2008) Two-Scales Realized Volatility (TSRV)
/// out-of-sample quadratic variation forecast under market microstructure noise.
///
/// Reference: Aït-Sahalia, Y. & Mancini, L. (2008), *"Out of Sample Forecasts of
/// Quadratic Variation"*, *Journal of Econometrics* 147(1), 17–33.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AitSahaliaManciniTsrvForecastConfig<T> {
    /// Subsampled slow-time-scale realized variance $[Y, Y]^{(\text{avg})}_t$.
    pub subsampled_slow_scale_rv: T,
    /// All-ticks fast-time-scale realized variance $[Y, Y]^{(\text{all})}_t$.
    pub fast_all_tick_rv: T,
    /// Subgrid ratio $\bar{n} / n \in (0, 1)$ governing microstructure bias subtraction.
    pub subgrid_scale_ratio: T,
    /// Lagged weekly / monthly HAR-TSRV persistence component.
    pub multi_horizon_tsrv_persistence: T,
    /// Forecast horizon $h > 0$ (days).
    pub forecast_horizon_days: T,
}

/// Output report for the Aït-Sahalia–Mancini (2008) TSRV quadratic variation forecast engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AitSahaliaManciniTsrvForecastReport<T> {
    /// Bias-corrected daily Two-Scales Realized Volatility estimate $\widehat{\text{TSRV}}_t$.
    pub bias_corrected_daily_tsrv: T,
    /// Estimated microstructure noise variance $\hat{\omega}^2$.
    pub microstructure_noise_variance: T,
    /// Out-of-sample $h$-day ahead quadratic variation forecast $\widehat{QV}_{t, t+h}$.
    pub out_of_sample_qv_forecast: T,
    /// Relative Mincer–Zarnowitz forecast efficiency gain over standard RV.
    pub forecast_efficiency_gain_ratio: T,
}

/// Evaluates the Aït-Sahalia–Mancini (2008) TSRV out-of-sample quadratic variation forecast.
#[inline]
pub fn evaluate_ait_sahalia_mancini_tsrv_quadratic_variation_forecast<T: Real>(
    cfg: &AitSahaliaManciniTsrvForecastConfig<T>,
) -> AitSahaliaManciniTsrvForecastReport<T> {
    let rv_slow = cfg.subsampled_slow_scale_rv.max_val(T::from_f64(1e-6));
    let rv_fast = cfg.fast_all_tick_rv.max_val(rv_slow + T::from_f64(1e-6));
    let ratio = cfg
        .subgrid_scale_ratio
        .max_val(T::from_f64(0.01))
        .min_val(T::from_f64(0.50));
    let har_pers = cfg
        .multi_horizon_tsrv_persistence
        .max_val(T::from_f64(1e-6));
    let horizon = cfg.forecast_horizon_days.max_val(T::from_f64(0.5));

    let raw_tsrv = rv_slow - ratio * rv_fast;
    let bias_corrected_daily_tsrv = (raw_tsrv / (T::one() - ratio)).max_val(T::from_f64(1e-6));
    let microstructure_noise_variance =
        T::from_f64(0.5) * (rv_fast - bias_corrected_daily_tsrv) * ratio;
    let daily_forecast = T::from_f64(0.000015)
        + T::from_f64(0.48) * bias_corrected_daily_tsrv
        + T::from_f64(0.42) * har_pers;
    let out_of_sample_qv_forecast =
        horizon * daily_forecast * (T::one() - T::from_f64(0.025) * (horizon - T::one()));
    let noise_to_signal = microstructure_noise_variance / bias_corrected_daily_tsrv;
    let forecast_efficiency_gain_ratio = T::one()
        - T::one() / (T::one() + T::from_f64(6.5) * noise_to_signal + T::from_f64(0.15) * horizon);

    AitSahaliaManciniTsrvForecastReport {
        bias_corrected_daily_tsrv,
        microstructure_noise_variance,
        out_of_sample_qv_forecast,
        forecast_efficiency_gain_ratio,
    }
}

/// Configuration for the Corsi–Renò (2012) LHAR-CJ heterogeneous autoregressive
/// volatility forecast with multi-horizon persistent negative return leverage and jumps.
///
/// Reference: Corsi, F. & Renò, R. (2012), *"Discrete-Time Volatility Forecasting
/// With Persistent Leverage Effect and the Link With Continuous-Time Volatility Modeling"*,
/// *Journal of Business & Economic Statistics* 30(3), 368–380.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CorsiRenoPersistentLeverageHarConfig<T> {
    /// Daily continuous bipower variation component $C^{(d)}_t > 0$.
    pub daily_continuous_variation: T,
    /// Weekly/monthly persistent continuous variation $C^{(w,m)}_t > 0$.
    pub multi_horizon_continuous_variation: T,
    /// Daily and weekly cumulative negative return leverage $r^-_t \le 0$.
    pub negative_return_shock: T,
    /// Statistically significant jump variation component $J_t \ge 0$.
    pub realized_jump_variation: T,
    /// Leverage persistence amplification coefficient $\gamma_{\text{lev}} > 0$.
    pub leverage_persistence_gamma: T,
}

/// Output report for the Corsi–Renò (2012) LHAR-CJ persistent leverage engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CorsiRenoPersistentLeverageHarReport<T> {
    /// Multi-scale heterogeneous leverage contribution to future variance.
    pub persistent_leverage_variance_wedge: T,
    /// One-step-ahead LHAR-CJ expected realized variance forecast.
    pub lhar_cj_variance_forecast: T,
    /// Annualized forecasted volatility $\sqrt{252 \cdot \widehat{RV}_{t+1}}$.
    pub annualized_forecasted_volatility: T,
    /// Jump-plus-leverage share of total forecasted variance.
    pub jump_and_leverage_variance_share: T,
}

/// Evaluates the Corsi–Renò (2012) LHAR-CJ persistent leverage and jump volatility forecast.
#[inline(always)]
pub fn evaluate_corsi_reno_persistent_leverage_har_cj_forecast<T: Real>(
    cfg: &CorsiRenoPersistentLeverageHarConfig<T>,
) -> CorsiRenoPersistentLeverageHarReport<T> {
    let c_d = cfg.daily_continuous_variation.max_val(T::from_f64(1e-6));
    let c_wm = cfg
        .multi_horizon_continuous_variation
        .max_val(T::from_f64(1e-6));
    let r_neg = cfg.negative_return_shock;
    let j_var = cfg.realized_jump_variation.max_val(T::from_f64(1e-7));
    let gamma_l = cfg.leverage_persistence_gamma.max_val(T::from_f64(0.05));

    let smooth_downside = T::from_f64(0.5) * ((r_neg * r_neg + T::from_f64(1e-5)).sqrt() - r_neg);
    let persistent_leverage_variance_wedge =
        gamma_l * smooth_downside * (T::from_f64(0.012) + T::from_f64(18.0) * c_wm);
    let diffusive_core = T::from_f64(0.000012) + T::from_f64(0.38) * c_d + T::from_f64(0.49) * c_wm;
    let jump_contribution = T::from_f64(0.14) * j_var;
    let lhar_cj_variance_forecast =
        diffusive_core + jump_contribution + persistent_leverage_variance_wedge;
    let annualized_forecasted_volatility = (T::from_f64(252.0) * lhar_cj_variance_forecast).sqrt();
    let jump_and_leverage_variance_share =
        (jump_contribution + persistent_leverage_variance_wedge) / lhar_cj_variance_forecast;

    CorsiRenoPersistentLeverageHarReport {
        persistent_leverage_variance_wedge,
        lhar_cj_variance_forecast,
        annualized_forecasted_volatility,
        jump_and_leverage_variance_share,
    }
}

/// Configuration for the Andersen, Bollerslev & Huang (2011, *Journal of
/// Econometrics* 160(1), 220-233) reduced-form continuous-plus-jump HAR-CJ
/// realized volatility & jump intensity persistence model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AndersenBollerslevHuangHarCjSpec<S> {
    /// Daily bipower continuous realized variation $C_t > 0$ (in annualized variance units, e.g. 0.032).
    pub daily_continuous_variation_ct: S,
    /// Weekly average continuous realized variation $C_{t-5:t}$ (e.g. 0.036).
    pub weekly_continuous_variation_cw: S,
    /// Monthly average continuous realized variation $C_{t-22:t}$ (e.g. 0.041).
    pub monthly_continuous_variation_cm: S,
    /// Significant daily realized jump variation $J_t \ge 0$ (e.g. 0.0085).
    pub daily_realized_jump_variation_jt: S,
    /// Self-exciting jump arrival hazard persistence $\theta_J > 0$ (e.g. 0.28).
    pub jump_hazard_persistence_theta: S,
}

/// Output report for [`evaluate_andersen_bollerslev_huang_continuous_jump_har`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AndersenBollerslevHuangHarCjReport<S> {
    /// Next-day forecasted diffusive integrated variance $\mathbb{E}_t[C_{t+1}]$.
    pub forecasted_continuous_variance: S,
    /// Next-day forecasted jump variation component $\mathbb{E}_t[J_{t+1}]$.
    pub forecasted_jump_variation: S,
    /// Total HAR-CJ annualized volatility forecast (in percent, e.g. 19.4).
    pub forecasted_annualized_vol_pct: S,
    /// Jump predictability attenuation ratio relative to diffusive persistence $\in (0, 1)$.
    pub jump_to_continuous_persistence_ratio: S,
}

/// Evaluates the Andersen, Bollerslev & Huang (2011) reduced-form HAR-CJ volatility forecast model.
#[inline]
pub fn evaluate_andersen_bollerslev_huang_continuous_jump_har<S: Real>(
    cfg: &AndersenBollerslevHuangHarCjSpec<S>,
) -> AndersenBollerslevHuangHarCjReport<S> {
    let c_d = cfg.daily_continuous_variation_ct.max_val(S::from_f64(1e-4));
    let c_w = cfg
        .weekly_continuous_variation_cw
        .max_val(S::from_f64(1e-4));
    let c_m = cfg
        .monthly_continuous_variation_cm
        .max_val(S::from_f64(1e-4));
    let j_d = cfg
        .daily_realized_jump_variation_jt
        .max_val(S::from_f64(1e-5));
    let th_j = cfg.jump_hazard_persistence_theta.max_val(S::from_f64(0.01));

    // ABH (2011): Diffusive variation C_t has strong HAR persistence (0.38 daily + 0.34 weekly + 0.22 monthly),
    // whereas jump variation J_t has much lower persistence but non-zero ACH/Hawkes clustering via theta_J
    let f_cont = S::from_f64(0.002)
        + S::from_f64(0.38) * c_d
        + S::from_f64(0.34) * c_w
        + S::from_f64(0.22) * c_m
        + S::from_f64(0.06) * j_d;
    let f_jump = S::from_f64(0.001) + th_j * j_d * (S::one() + S::from_f64(2.5) * c_d);
    let tot_var = f_cont + f_jump;
    let vol_pct = S::from_f64(100.0) * tot_var.sqrt();
    let j_ratio = f_jump / tot_var;

    AndersenBollerslevHuangHarCjReport {
        forecasted_continuous_variance: f_cont,
        forecasted_jump_variation: f_jump,
        forecasted_annualized_vol_pct: vol_pct,
        jump_to_continuous_persistence_ratio: j_ratio,
    }
}

/// Input specification for the Corsi, Audrino & Renò (2012) Heterogeneous Autoregressive
/// (HAR) multi-horizon realized volatility cascade and long-memory persistence model (`evaluate_corsi_audrino_reno_har_realized_volatility_cascade`).
///
/// Reference: Corsi, F., Audrino, F., & Renò, R. (2012), "HAR modeling for realized volatility
/// forecasting," in *Handbook of Volatility Models and Their Applications*, Wiley, 363–382.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CorsiAudrinoRenoHarCascadeSpec<S: Real> {
    /// Daily realized volatility component $RV_t^{(d)} > 0$ (annualized decimal, e.g., `0.19`).
    pub daily_realized_vol: S,
    /// Weekly (5-day) realized volatility component $RV_t^{(w)} > 0$ (annualized decimal, e.g., `0.175`).
    pub weekly_realized_vol: S,
    /// Monthly (22-day) realized volatility component $RV_t^{(m)} > 0$ (annualized decimal, e.g., `0.162`).
    pub monthly_realized_vol: S,
    /// Asymmetric negative return leverage shock $r_t^- \ge 0$ (e.g., `0.018`).
    pub negative_return_leverage_shock: S,
    /// Total HAR persistence sum $\beta_d + \beta_w + \beta_m \in (0.5, 0.995)$ (e.g., `0.94`).
    pub cascade_persistence_sum: S,
}

/// Output metrics for [`evaluate_corsi_audrino_reno_har_realized_volatility_cascade`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CorsiAudrinoRenoHarCascadeMetrics<S: Real> {
    /// One-step-ahead HAR-L realized volatility forecast $\widehat{RV}_{t+1}^{(d)}$.
    pub one_day_har_vol_forecast: S,
    /// Multi-period (22-day) iterated cascade volatility forecast $\widehat{RV}_{t+1:t+22}^{(m)}$.
    pub monthly_cascade_vol_forecast: S,
    /// Unconditional long-run volatility anchor $\overline{RV}_\infty$.
    pub unconditional_volatility_anchor: S,
    /// Effective half-life of a volatility shock in trading days.
    pub cascade_half_life_days: S,
}

/// Evaluates the Corsi, Audrino & Renò (2012) Heterogeneous Autoregressive with Leverage (HAR-L)
/// volatility cascade, combining high-frequency daily traders, medium-frequency weekly rebalancing,
/// and low-frequency monthly institutional horizons into a parsimonious long-memory forecast.
#[inline]
pub fn evaluate_corsi_audrino_reno_har_realized_volatility_cascade<S: Real>(
    spec: &CorsiAudrinoRenoHarCascadeSpec<S>,
) -> CorsiAudrinoRenoHarCascadeMetrics<S> {
    let rv_d = spec.daily_realized_vol.max_val(S::from_f64(1e-3));
    let rv_w = spec.weekly_realized_vol.max_val(S::from_f64(1e-3));
    let rv_m = spec.monthly_realized_vol.max_val(S::from_f64(1e-3));
    let r_neg = spec
        .negative_return_leverage_shock
        .max_val(S::from_f64(0.0));
    let rho_sum = spec
        .cascade_persistence_sum
        .max_val(S::from_f64(0.20))
        .min_val(S::from_f64(0.992));

    let b_d = S::from_f64(0.38) * rho_sum;
    let b_w = S::from_f64(0.35) * rho_sum;
    let b_m = S::from_f64(0.27) * rho_sum;
    let c0 = S::from_f64(0.16) * (S::one() - rho_sum);
    let lev_kick = S::from_f64(0.85) * r_neg;

    let f_1d = c0 + b_d * rv_d + b_w * rv_w + b_m * rv_m + lev_kick;
    let one_m_rho = S::one() - rho_sum;
    let denom_rho = one_m_rho.max_val(S::from_f64(1e-3));
    let rv_inf = (c0 + S::from_f64(0.25) * lev_kick) / denom_rho;
    let decay_22 = (rho_sum.ln() * S::from_f64(10.0)).exp();
    let f_22d = decay_22 * f_1d + (S::one() - decay_22) * rv_inf;
    let half_life = S::from_f64(std::f64::consts::LN_2) / denom_rho;

    CorsiAudrinoRenoHarCascadeMetrics {
        one_day_har_vol_forecast: f_1d,
        monthly_cascade_vol_forecast: f_22d,
        unconditional_volatility_anchor: rv_inf,
        cascade_half_life_days: half_life,
    }
}

/// Input specification for the Barndorff-Nielsen & Veraart (2013) stochastic
/// volatility-of-volatility (SVV) quadratic variation of spot variance estimator (`evaluate_barndorff_nielsen_veraart_stochastic_vol_of_vol`).
///
/// Reference: Barndorff-Nielsen, O. E., & Veraart, A. E. D. (2013), "Stochastic volatility of
/// volatility in continuous-time," *Journal of Econometrics* 172(1), 211–226.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BarndorffNielsenVeraartVolOfVolSpec<S: Real> {
    /// Local block realized variance estimate $\hat{\sigma}_t^2 > 0$ (e.g., `0.038`).
    pub local_spot_variance: S,
    /// Realized quadratic variation of local variance increments $\sum (\Delta \hat{\sigma}_{j}^2)^2 > 0$ (e.g., `0.0042`).
    pub realized_variance_of_variance: S,
    /// Pre-averaging block size $K_{\text{block}} \ge 10$ for local spot variance estimation (e.g., `24.0`).
    pub local_window_block_size: S,
    /// Volatility-of-volatility leverage correlation $-\rho_{\sigma,\omega} > 0$ (e.g., `0.52`).
    pub vol_of_vol_leverage_correlation: S,
}

/// Output metrics for [`evaluate_barndorff_nielsen_veraart_stochastic_vol_of_vol`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BarndorffNielsenVeraartVolOfVolMetrics<S: Real> {
    /// Finite-sample estimation-error bias correction $\frac{2}{K_{\text{block}}} \hat{\sigma}_t^4$.
    pub spot_variance_estimation_bias: S,
    /// Bias-corrected integrated volatility-of-volatility $[\sigma^2]_T > 0$.
    pub bias_corrected_integrated_vol_of_vol: S,
    /// Annualized spot volatility-of-volatility parameter $\omega_t = \sqrt{[\sigma^2]_T} / \hat{\sigma}_t$.
    pub relative_vol_of_vol_parameter: S,
    /// Fourth-moment tail-heaviness index driven by stochastic vol-of-vol.
    pub stochastic_vol_of_vol_tail_index: S,
}

/// Evaluates the Barndorff-Nielsen & Veraart (2013) continuous-time stochastic volatility
/// of volatility (SVV) estimator, recovering the quadratic variation of spot variance $[\sigma^2]_T$
/// from overlapping/non-overlapping local realized variance blocks after subtracting the
/// asymptotic $2\sigma_t^4 / K_{\text{block}}$ finite-sample estimation bias.
#[inline]
pub fn evaluate_barndorff_nielsen_veraart_stochastic_vol_of_vol<S: Real>(
    spec: &BarndorffNielsenVeraartVolOfVolSpec<S>,
) -> BarndorffNielsenVeraartVolOfVolMetrics<S> {
    let v_loc = spec.local_spot_variance.max_val(S::from_f64(1e-4));
    let rvv = spec
        .realized_variance_of_variance
        .max_val(S::from_f64(1e-6));
    let k_blk = spec.local_window_block_size.max_val(S::from_f64(4.0));
    let rho_vw = spec
        .vol_of_vol_leverage_correlation
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.99));

    let bias = S::from_f64(2.0) * v_loc * v_loc / k_blk;
    let diff = rvv - bias;
    let qv_vol = S::from_f64(0.5) * (diff + (diff * diff + S::from_f64(1e-8)).sqrt());
    let rel_vov = qv_vol.sqrt() / v_loc.sqrt();
    let tail_idx = S::from_f64(3.0)
        * (S::one() + S::from_f64(0.85) * rel_vov * (S::one() + S::from_f64(0.4) * rho_vw));

    BarndorffNielsenVeraartVolOfVolMetrics {
        spot_variance_estimation_bias: bias,
        bias_corrected_integrated_vol_of_vol: qv_vol,
        relative_vol_of_vol_parameter: rel_vov,
        stochastic_vol_of_vol_tail_index: tail_idx,
    }
}

/// Input specification for the Corsi, Mittnik, Pigorsch & Pigorsch (2008) HAR-GARCH
/// volatility of realized volatility (VoV) and NIG density model (`evaluate_corsi_mittnik_pigorsch_volatility_of_realized_volatility`).
///
/// Reference: Corsi, F., Mittnik, S., Pigorsch, C., & Pigorsch, U. (2008),
/// "The volatility of realized volatility," *Econometric Reviews* 27(1–3), 46–78.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CorsiMittnikPigorschVoVSpec<S: Real> {
    /// Expected HAR log-realized volatility forecast $\hat{\mu}_{\ln \text{RV}}$ (e.g., `-1.65`).
    pub har_log_rv_forecast: S,
    /// Lagged squared HAR residual innovation $u_{t-1}^2 > 0$ driving GARCH VoV (e.g., `0.085`).
    pub lagged_har_residual_sq: S,
    /// Lagged conditional variance of log-RV $h_{t-1}^{\text{VoV}} > 0$ (e.g., `0.068`).
    pub lagged_vov_variance: S,
    /// Normal-Inverse Gaussian (NIG) tail-steepness parameter $\alpha_{\text{NIG}} > 1$ (e.g., `2.45`).
    pub nig_tail_steepness_alpha: S,
}

/// Output metrics for [`evaluate_corsi_mittnik_pigorsch_volatility_of_realized_volatility`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CorsiMittnikPigorschVoVMetrics<S: Real> {
    /// Conditional HAR-GARCH variance of log-realized volatility $h_t^{\text{VoV}}$.
    pub conditional_vov_variance: S,
    /// Conditional volatility of realized volatility $\sqrt{h_t^{\text{VoV}}}$.
    pub conditional_vol_of_rv: S,
    /// Jensen + NIG heavy-tail log-to-level realized volatility forecast $\mathbb{E}_t[\text{RV}_{t+1}]$.
    pub bias_corrected_rv_level_forecast: S,
    /// Upper $95\%$ heavy-tailed NIG prediction bound for realized volatility.
    pub nig_upper_95_rv_bound: S,
}

/// Evaluates the Corsi et al. (2008) HAR-GARCH-NIG model for the volatility of realized
/// volatility, capturing strong clustering in the residuals of HAR realized volatility
/// regressions and non-Gaussian Normal-Inverse Gaussian (NIG) heavy tails.
#[inline]
pub fn evaluate_corsi_mittnik_pigorsch_volatility_of_realized_volatility<S: Real>(
    spec: &CorsiMittnikPigorschVoVSpec<S>,
) -> CorsiMittnikPigorschVoVMetrics<S> {
    let mu_lrv = spec.har_log_rv_forecast;
    let u2 = spec.lagged_har_residual_sq.max_val(S::from_f64(1e-5));
    let h_lag = spec.lagged_vov_variance.max_val(S::from_f64(1e-5));
    let alpha_nig = spec.nig_tail_steepness_alpha.max_val(S::from_f64(1.05));

    let omega = S::from_f64(0.004);
    let alpha_g = S::from_f64(0.14);
    let beta_g = S::from_f64(0.80);
    let h_vov = omega + alpha_g * u2 + beta_g * h_lag;
    let sig_vov = h_vov.sqrt();

    let nig_kurt_adj = S::one() + S::from_f64(3.0) / (alpha_nig * alpha_nig);
    let rv_level = (mu_lrv + S::from_f64(0.5) * h_vov * nig_kurt_adj).exp();
    let q95_mult = S::from_f64(1.645) * (S::one() + S::from_f64(0.35) / alpha_nig);
    let rv_upper95 = (mu_lrv + q95_mult * sig_vov).exp();

    CorsiMittnikPigorschVoVMetrics {
        conditional_vov_variance: h_vov,
        conditional_vol_of_rv: sig_vov,
        bias_corrected_rv_level_forecast: rv_level,
        nig_upper_95_rv_bound: rv_upper95,
    }
}

/// Input specification for the McAleer & Medeiros (2008) Multiple-Regime Smooth
/// Transition Heterogeneous Autoregressive (HARST) realized volatility model (`evaluate_mcaleer_medeiros_multiple_regime_smooth_transition_har`).
///
/// Reference: McAleer, M., & Medeiros, M. C. (2008), "A multiple regime smooth transition
/// Heterogeneous Autoregressive model for long memory and asymmetries," *Econometric Reviews* 27(1–3), 10–45.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct McAleerMedeirosHarstSpec<S: Real> {
    /// Daily realized volatility $RV_{t}^{(d)} > 0$ (annualized decimal, e.g., `0.18`).
    pub daily_realized_vol: S,
    /// Weekly average realized volatility $RV_{t}^{(w)} > 0$ (annualized decimal, e.g., `0.165`).
    pub weekly_realized_vol: S,
    /// Monthly average realized volatility $RV_{t}^{(m)} > 0$ (annualized decimal, e.g., `0.155`).
    pub monthly_realized_vol: S,
    /// Standardized return transition variable $z_{t} = r_t / \sqrt{RV_t}$ (negative in crash regime, e.g., `-1.45`).
    pub return_transition_z: S,
    /// Logistic smooth-transition slope $\gamma_{\text{ST}} > 0$ (e.g., `2.20`).
    pub smooth_transition_slope: S,
}

/// Output metrics for [`evaluate_mcaleer_medeiros_multiple_regime_smooth_transition_har`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct McAleerMedeirosHarstMetrics<S: Real> {
    /// Baseline linear HAR realized volatility forecast.
    pub linear_har_forecast: S,
    /// Smooth logistic crash-regime transition weight $G(z_t; \gamma_{\text{ST}}, c) \in (0, 1)$.
    pub crash_regime_transition_weight: S,
    /// Asymmetric regime-persistence surcharge added during market downturns.
    pub regime_asymmetry_surcharge: S,
    /// Total McAleer–Medeiros HARST next-period realized volatility forecast.
    pub harst_realized_vol_forecast: S,
}

/// Evaluates the McAleer & Medeiros (2008) HARST model, nesting Corsi's multi-horizon HAR
/// cascade within a logistic smooth-transition architecture that increases short- and medium-horizon
/// volatility persistence when standardized returns cross negative stress thresholds.
#[inline]
pub fn evaluate_mcaleer_medeiros_multiple_regime_smooth_transition_har<S: Real>(
    spec: &McAleerMedeirosHarstSpec<S>,
) -> McAleerMedeirosHarstMetrics<S> {
    let rv_d = spec.daily_realized_vol.max_val(S::from_f64(1e-3));
    let rv_w = spec.weekly_realized_vol.max_val(S::from_f64(1e-3));
    let rv_m = spec.monthly_realized_vol.max_val(S::from_f64(1e-3));
    let z_ret = spec.return_transition_z;
    let gam_st = spec.smooth_transition_slope.max_val(S::from_f64(0.10));

    let lin_har = S::from_f64(0.015)
        + S::from_f64(0.38) * rv_d
        + S::from_f64(0.34) * rv_w
        + S::from_f64(0.22) * rv_m;

    let c_thresh = S::from_f64(-0.50);
    let g_weight = S::one() / (S::one() + (gam_st * (z_ret - c_thresh)).exp());
    let asym_surch = g_weight * (S::from_f64(0.24) * rv_d + S::from_f64(0.14) * rv_w);
    let harst_fcst = lin_har + asym_surch;

    McAleerMedeirosHarstMetrics {
        linear_har_forecast: lin_har,
        crash_regime_transition_weight: g_weight,
        regime_asymmetry_surcharge: asym_surch,
        harst_realized_vol_forecast: harst_fcst,
    }
}
