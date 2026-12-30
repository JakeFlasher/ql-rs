//! Forecasts from observed daily summaries. Fixed coefficients are illustrative
//! calibrations. Variance inputs are daily unless explicitly annualized.
//! Invalid inputs and unidentified statistics give NaN in the affected fields.

use super::time_series_and_forecasting::affine_forecast;
use ql_ad::{Dual2, Real, ScaledJetCoeff};
use ql_math::scaled_math::mul_ratio;

fn finite<T: Real>(x: T) -> T {
    admissible(x, true)
}

fn admissible<T: Real>(x: T, valid: bool) -> T {
    if valid && x.all_lanes_finite() {
        x
    } else {
        T::from_f64(f64::NAN)
    }
}

fn nonnegative<T: Real>(x: T) -> T {
    admissible(x, x.val() >= 0.)
}

fn positive_part<T: Real>(x: T) -> T {
    if x.val() < 0. { T::zero() } else { x }
}

fn annualized_vol<T: Real>(variance: T) -> T {
    nonnegative(variance).sqrt() * 252_f64.sqrt()
}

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

/// Use the signed BNS ratio for inference. For the HAR decomposition use
/// positive jump variation without a significance cutoff (Andersen, Bollerslev
/// & Diebold, 2007). The test requires nonzero RV and BV.
pub fn evaluate_barndorff_nielsen_shephard_bipower_jump_har_cj<T: Real>(
    spec: &BarndorffNielsenShephardHarCjSpec<T>,
) -> BarndorffNielsenShephardHarCjReport<T> {
    let rv = nonnegative(spec.daily_realized_variance_rv);
    let bv = nonnegative(spec.daily_bipower_variation_bv);
    let tq = nonnegative(spec.daily_tripower_quarticity_tq);
    let bv_w = nonnegative(spec.weekly_continuous_bv_w);
    let bv_m = nonnegative(spec.monthly_continuous_bv_m);
    let m = spec.intraday_sampling_frequency_m;
    let jump_qv = positive_part(rv - bv);
    let continuous = if rv.val() < bv.val() || !rv.val().is_finite() {
        rv
    } else {
        bv
    };
    let rj = (rv - bv) / admissible(rv, rv.val() > 0.);
    let theta = std::f64::consts::FRAC_PI_2.powi(2) + std::f64::consts::PI - 5.;
    // Rearrange 1/sqrt(max(1, TQ/BV²)) to avoid squaring small BV.
    let z_bns = if bv.val() > 0. && m.val() >= 3. && m.all_lanes_finite() && tq.all_lanes_finite() {
        let scale = if tq.val().sqrt() > bv.val() {
            bv / tq.sqrt()
        } else {
            T::one()
        };
        rj * (m / theta).sqrt() * scale
    } else {
        T::from_f64(f64::NAN)
    };

    let har_cj_var = T::from_f64(0.000015)
        + T::from_f64(0.38) * continuous
        + T::from_f64(0.34) * bv_w
        + T::from_f64(0.20) * bv_m
        + T::from_f64(0.08) * jump_qv;
    let har_cj_ann_vol = annualized_vol(har_cj_var);

    BarndorffNielsenShephardHarCjReport {
        continuous_integrated_variance_est: continuous,
        realized_jump_quadratic_variation: jump_qv,
        relative_jump_contribution_rj: rj,
        bns_asymptotic_jump_z_statistic: z_bns,
        har_cj_next_day_variance_forecast: har_cj_var,
        har_cj_annualized_volatility_forecast: har_cj_ann_vol,
    }
}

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

/// Corsi (2009, Eq. 8) gives the one-day forecast from the three observed
/// averages. Later days use the combined-persistence approximation
/// `rv_j = c + phi * rv_(j−1)` because individual daily lags are unavailable.
pub fn evaluate_corsi_har_realized_volatility_multi_horizon_forecast<T: Real>(
    spec: &CorsiHarRealizedVolatilitySpec<T>,
) -> CorsiHarRealizedVolatilityReport<T> {
    let c = finite(spec.har_intercept_c);
    let bd = finite(spec.daily_rv_weight_beta_d);
    let bw = finite(spec.weekly_rv_weight_beta_w);
    let bm = finite(spec.monthly_rv_weight_beta_m);
    let phi = bd + bw + bm;
    let rv_inf = if !phi.all_lanes_finite() {
        T::from_f64(f64::NAN)
    } else if phi.val().abs() < 1. {
        c / (T::one() - phi)
    } else {
        T::from_f64(f64::INFINITY)
    };
    let rv_1 = c
        + bd * nonnegative(spec.current_daily_rv)
        + bw * nonnegative(spec.current_weekly_rv)
        + bm * nonnegative(spec.current_monthly_rv);
    let h = spec.forecast_horizon_days_h;
    let (rv_h, rv_avg) = if h.val() >= 1.
        && h.all_lanes_finite()
        && (phi.val() > 0. || (h.val().fract() == 0. && !h.has_nonzero_derivative_lanes()))
    {
        affine_forecast(rv_1, c, phi, h)
    } else {
        (T::from_f64(f64::NAN), T::from_f64(f64::NAN))
    };

    // A 390-minute session with five-minute intraday returns.
    let se_rv = nonnegative(spec.realized_quarticity_rq).sqrt() * (2.0_f64 / 78.0).sqrt();

    CorsiHarRealizedVolatilityReport {
        har_total_persistence_phi: phi,
        unconditional_long_run_rv: rv_inf,
        one_day_ahead_har_rv_forecast: rv_1,
        h_day_ahead_har_rv_forecast: rv_h,
        cumulative_average_h_day_rv: rv_avg,
        bns_asymptotic_rv_standard_error: se_rv,
    }
}

/// Specification for the Hansen & Lunde (2005, Journal of Financial Econometrics 3(4)) / Andersen, Bollerslev, Diebold & Labys (2003)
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
/// Weights may have either sign. Identical standardized estimators leave
/// the optimum unidentified, and a negative combined variance has no real volatility.
pub fn evaluate_hansen_lunde_overnight_intraday_realized_variance_combination<T: Real>(
    spec: &HansenLundeOvernightRvSpec<T>,
) -> HansenLundeOvernightRvAnalytics<T> {
    let mu1 = spec.unconditional_overnight_mean_mu1;
    let mu2 = spec.unconditional_intraday_mean_mu2;
    let mu0 = spec.unconditional_full_day_iv_mu0;
    let v1 = nonnegative(spec.overnight_estimator_variance_eta1_sq);
    let v2 = nonnegative(spec.intraday_estimator_variance_eta2_sq);
    let cross = spec.estimator_covariance_eta12;
    let valid = [mu0, mu1, mu2]
        .iter()
        .all(|x| x.val() > 0. && x.all_lanes_finite())
        && cross.all_lanes_finite()
        && cross.val().abs() <= v1.val().sqrt() * v2.val().sqrt() * (1. + 2. * f64::EPSILON);
    if !valid {
        let nan = T::from_f64(f64::NAN);
        return HansenLundeOvernightRvAnalytics {
            optimal_overnight_weight_w1: nan,
            optimal_intraday_weight_w2: nan,
            optimal_relative_importance_phi: nan,
            hansen_lunde_combined_realized_volatility: nan,
        };
    }
    // Adjugate of the covariance matrix times the mean vector. Use one
    // scale for both numerators to avoid squaring extreme means.
    let one = ScaledJetCoeff::from_f64(1.);
    let magnitude = [one * v1.val() * mu2.val(), one * v2.val() * mu1.val()]
        .into_iter()
        .filter(|x| !x.is_zero())
        .map(|x| x.exp2)
        .max()
        .unwrap_or(0);
    let scale = one.scale_exp2(-magnitude);
    let a = T::sum_products(&[(scale, [v2, mu1]), (-scale, [cross, mu2])]);
    let b = T::sum_products(&[(scale, [v1, mu2]), (-scale, [cross, mu1])]);
    let denom = T::sum_products(&[(one, [mu1, a]), (one, [mu2, b])]);
    let denom = admissible(denom, denom.val() > 0.);
    let phi_star = mul_ratio(b, mu2, denom);
    let w1 = mul_ratio(a, mu0, denom);
    let w2 = mul_ratio(b, mu0, denom);
    let rv1 = nonnegative(spec.realized_overnight_sq_return_rv1);
    let rv2 = nonnegative(spec.realized_intraday_variance_rv2);
    let rv_comb = T::sum_products(&[(one, [w1, rv1]), (one, [w2, rv2])]);

    HansenLundeOvernightRvAnalytics {
        optimal_overnight_weight_w1: w1,
        optimal_intraday_weight_w2: w2,
        optimal_relative_importance_phi: phi_star,
        hansen_lunde_combined_realized_volatility: nonnegative(rv_comb).sqrt(),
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
    /// Signed standardized excess square-root realized quarticity $\Delta\sqrt{RQ_t}$ (e.g., $0.65$).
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
/// A negative linear prediction is reported as fitted, with NaN volatility.
pub fn evaluate_corsi_bollerslev_patton_quaedvlieg_harq_volatility<T: Real>(
    spec: &CorsiBollerslevPattonQuaedvliegHarqSpec<T>,
) -> CorsiBollerslevPattonQuaedvliegHarqAnalytics<T> {
    let b0 = finite(spec.intercept_beta0);
    let bd = finite(spec.daily_persistence_beta_d);
    let bw = finite(spec.weekly_persistence_beta_w);
    let bm = finite(spec.monthly_persistence_beta_m);
    let bq = finite(spec.quarticity_attenuation_beta_q);
    let rvd = nonnegative(spec.daily_realized_variance_rv_d);
    let rvw = nonnegative(spec.weekly_realized_variance_rv_w);
    let rvm = nonnegative(spec.monthly_realized_variance_rv_m);
    let drq = finite(spec.realized_quarticity_excess_rq);

    let b_dt = bd + bq * drq;
    let base_har = b0 + bw * rvw + bm * rvm;
    let har_rv = base_har + bd * rvd;
    let harq_rv = base_har + b_dt * rvd;
    let ann_vol = annualized_vol(harq_rv);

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
    /// Fractional integration long-memory parameter $d_{\text{LM}} \in [0, 0.5)$.
    pub fractional_differencing_d: T,
    /// Short-run AR(1) persistence parameter $\phi_1 \in (-1, 1)$.
    pub short_run_ar1_phi: T,
    /// Innovation standard deviation of log realized variance $\sigma_u \ge 0$.
    pub log_rv_innovation_std_sigma_u: T,
    /// Positive integer day count matching the range of `Period::Days(i32)`.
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
    /// Annualized ARFIMA realized volatility forecast $\sqrt{252 \cdot \widehat{RV}_{t+h|t}}$.
    pub annualized_arfima_volatility_forecast: T,
}

// c_j are coefficients of (1−L)^(-d). Convolve with the AR response
// to get ψ_j = c_j + φ ψ_(j−1), then accumulate innovation variance.
fn fractional_response<T: Real>(d: T, phi: T, h: i32) -> [T; 3] {
    let (mut c, mut psi, mut sum) = (T::one(), T::one(), T::zero());
    for j in 1..=h {
        sum += psi * psi;
        c *= (d + f64::from(j - 1)) / f64::from(j);
        psi = phi * psi + c;
    }
    let h = f64::from(h);
    let next_c = c * ((d + h) / (h + 1.));
    [psi, next_c - d * psi, sum]
}

fn arfima_weights<T: Real>(d: T, phi: T, h: i32) -> [T; 3] {
    if d.val() == 0. && !d.has_nonzero_derivative_lanes() {
        let n = f64::from(h);
        let (_, average) = affine_forecast(T::one(), T::zero(), phi * phi, T::from_f64(n));
        return [phi.powf(n), T::zero(), average * n];
    }
    if !d.has_nonzero_derivative_lanes() && !phi.has_nonzero_derivative_lanes() {
        return fractional_response(d.val(), phi.val(), h).map(T::from_f64);
    }
    // Long forecasts need only three tape outputs. Lift the two local
    // parameter sensitivities when they span the requested order.
    if h > 252 && T::derivative_order() <= 2 {
        let local = fractional_response(
            Dual2::<2>::variable(d.val(), 0),
            Dual2::variable(phi.val(), 1),
            h,
        );
        return local.map(|x| {
            T::lift_jet2_fn(
                &[d, phi],
                x.val,
                |i| ScaledJetCoeff::from_f64(x.d1[i]),
                |i, j| ScaledJetCoeff::from_f64(x.d2[i][j]),
            )
        });
    }
    fractional_response(d, phi, h)
}

/// Evaluates the Andersen, Bollerslev, Diebold & Labys (2003, *Econometrica*
/// 71(2)) fractionally integrated $\text{ARFIMA}(1, d_{\text{LM}}, 0)$ model for
/// log realized variance with Gaussian innovations. Observations before
/// the supplied pair are set to the log mean. The impulse response runs
/// one step per day without storing the lag history. A fixed d = 0 reduces
/// to the AR(1) geometric sum.
pub fn evaluate_andersen_bollerslev_diebold_labys_fractional_rv<T: Real>(
    spec: &AndersenBollerslevDieboldLabysArfimaRvSpec<T>,
) -> AndersenBollerslevDieboldLabysArfimaRvAnalytics<T> {
    let rv0 = spec.current_realized_variance_rv0;
    let rv1 = spec.lag1_realized_variance_rv1;
    let mu = finite(spec.long_run_mean_log_rv_mu);
    let d = spec.fractional_differencing_d;
    let phi = spec.short_run_ar1_phi;
    let sigma = spec.log_rv_innovation_std_sigma_u;
    let h = spec.forecast_horizon_days_h;
    let nan = T::from_f64(f64::NAN);
    if !(0.0..0.5).contains(&d.val())
        || phi.val().abs() >= 1.
        || !d.all_lanes_finite()
        || !phi.all_lanes_finite()
        || !(1.0..=f64::from(i32::MAX)).contains(&h.val())
        || h.val().fract() != 0.
        || h.has_nonzero_derivative_lanes()
        || !h.all_lanes_finite()
    {
        return AndersenBollerslevDieboldLabysArfimaRvAnalytics {
            conditional_log_rv_forecast: nan,
            horizon_log_rv_forecast_variance: nan,
            convexity_adjusted_rv_level_forecast: nan,
            annualized_arfima_volatility_forecast: nan,
        };
    }

    let [psi, lag, sum] = arfima_weights(d, phi, h.val() as i32);
    let y0 = admissible(rv0, rv0.val() > 0.).ln() - mu;
    let y1 = admissible(rv1, rv1.val() > 0.).ln() - mu;
    // The two available innovations are y₁ and y₀ − (φ+d)y₁.
    let log_rv_hat = mu + psi * y0 + lag * y1;
    let sig_u_h2 = nonnegative(sigma) * (sigma * sum);
    let log_level = log_rv_hat + sig_u_h2 * 0.5;
    let rv_hat = log_level.exp();
    let ann_vol = (log_level * 0.5).exp() * 252_f64.sqrt();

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

    let rs_p = nonnegative(spec.upside_realized_semivariance_rs_plus);
    let rs_m = nonnegative(spec.downside_realized_semivariance_rs_minus);
    let rv_w = nonnegative(spec.weekly_realized_variance_rv_w);
    let rv_m = nonnegative(spec.monthly_realized_variance_rv_m);
    let b_plus = finite(spec.upside_semivariance_loading_beta_plus);
    let b_minus = finite(spec.downside_semivariance_loading_beta_minus);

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

    let tc_d = nonnegative(spec.daily_threshold_bipower_tc_d);
    let tc_w = nonnegative(spec.weekly_threshold_bipower_tc_w);
    let tc_m = nonnegative(spec.monthly_threshold_bipower_tc_m);
    let tj = nonnegative(spec.threshold_jump_variation_tj);
    let beta_d = nonnegative(spec.daily_continuous_persistence_beta_d);
    let beta_j = nonnegative(spec.threshold_jump_forecast_slope_beta_j);

    let cont_fc = beta0 + beta_d * tc_d + beta_w * tc_w + beta_m * tc_m;
    let jump_inc = beta_j * tj;
    let rv_fc = cont_fc + jump_inc;
    let ann_vol = annualized_vol(rv_fc);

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
    /// Raw Mincer–Zarnowitz regression $R_{\text{raw}}^2 \in \[0, 1\]$ against noisy realized variance.
    pub raw_mincer_zarnowitz_r_squared: T,
    /// Unconditional variance of ex-post realized variance $\text{Var}(RV_{t+1})$.
    pub realized_variance_sample_variance: T,
    /// Expected integrated quarticity $\mathbb{E}[IQ_{t+1}]$.
    pub mean_integrated_quarticity: T,
    /// Intraday high-frequency sampling interval $\Delta = 1 / M$ (e.g., $1/78 \approx 0.01282$).
    pub sampling_interval_delta: T,
    /// Mincer–Zarnowitz slope retained for compatibility. The variance
    /// correction is independent of the fitted slope.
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
    /// Signed estimate of latent integrated-variance dispersion $\text{Var}(IV_{t+1}) = \text{Var}(RV_{t+1}) - \text{Var}(u_{t+1})$.
    pub latent_integrated_variance_dispersion: T,
    /// Noise-to-signal attenuation factor $\text{Var}(RV) / \text{Var}(IV) > 1$.
    pub attenuation_multiplier: T,
    /// Upward-corrected true Mincer–Zarnowitz $R_{\text{ABM}}^2$ for latent integrated volatility.
    pub corrected_latent_iv_r_squared: T,
    /// Signed gap to perfect fit, $1 - R_{\text{ABM}}^2$.
    pub forecast_efficiency_gap: T,
    /// Implied raw $R^2$ across 4 intraday sampling intervals `[1-min, 5-min, 15-min, 30-min]`.
    pub sampling_frequency_raw_r_squared: [T; 4],
}

/// Evaluates the Andersen, Bollerslev & Meddahi (2005) quarticity-based
/// measurement-error correction for Mincer–Zarnowitz volatility forecast $R^2$
/// regressions (Eq. 9). A latent signal indistinguishable from zero at
/// input precision leaves corrected statistics unidentified. For positive
/// signal the sample correction may exceed one.
#[inline]
pub fn evaluate_andersen_bollerslev_meddahi_rv_forecast_error_correction<T: Real>(
    cfg: &AndersenBollerslevMeddahiRvForecastConfig<T>,
) -> AndersenBollerslevMeddahiRvForecastReport<T> {
    let raw = cfg.raw_mincer_zarnowitz_r_squared;
    let r2_raw = admissible(raw, (0.0..=1.).contains(&raw.val()));
    let var_rv = nonnegative(cfg.realized_variance_sample_variance);
    let iq = nonnegative(cfg.mean_integrated_quarticity);
    let delta = cfg.sampling_interval_delta;
    let var_u = admissible(delta, (0.0..=1.).contains(&delta.val())) * 2. * iq;
    let var_iv = var_rv - var_u;
    let signal = admissible(var_iv, var_iv.val() > f64::EPSILON * var_rv.val());
    let mult = var_rv / signal;
    let r2_corr = r2_raw * mult;
    let eff_gap = T::one() - r2_corr;

    // Hold the explained variation fixed across a 390-minute session.
    let freq_r2 = [1., 5., 15., 30.]
        .map(|minutes| mul_ratio(r2_raw, var_rv, signal + iq * (2. * minutes / 390.)));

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
    /// Signed bias-corrected daily Two-Scales Realized Volatility estimate $\widehat{\text{TSRV}}_t$.
    pub bias_corrected_daily_tsrv: T,
    /// NaN. Estimation of per-tick noise variance requires the tick count.
    pub microstructure_noise_variance: T,
    /// Out-of-sample $h$-day ahead quadratic variation forecast $\widehat{QV}_{t, t+h}$.
    pub out_of_sample_qv_forecast: T,
    /// NaN. Comparative forecast efficiency requires out-of-sample observations.
    pub forecast_efficiency_gain_ratio: T,
}

/// Use the finite-sample corrected two-scales estimator. Retain its signed
/// value and use its positive part for forecasting. Hold the supplied
/// weekly/monthly signal fixed and sum the daily HAR forecasts. Fractional
/// days interpolate the geometric sum, with a pro-rated first day.
#[inline]
pub fn evaluate_ait_sahalia_mancini_tsrv_quadratic_variation_forecast<T: Real>(
    cfg: &AitSahaliaManciniTsrvForecastConfig<T>,
) -> AitSahaliaManciniTsrvForecastReport<T> {
    let slow = nonnegative(cfg.subsampled_slow_scale_rv);
    let fast = nonnegative(cfg.fast_all_tick_rv);
    let ratio = cfg.subgrid_scale_ratio;
    let ratio = admissible(ratio, ratio.val() > 0. && ratio.val() < 1.);
    let bias_corrected_daily_tsrv = (-ratio).mul_add(fast, slow) / (T::one() - ratio);
    let intercept = T::from_f64(0.000015) + nonnegative(cfg.multi_horizon_tsrv_persistence) * 0.42;
    let phi = T::from_f64(0.48);
    let first = intercept + phi * positive_part(bias_corrected_daily_tsrv);
    let h = cfg.forecast_horizon_days;
    let horizon = admissible(h, h.val() > 0.);
    let out_of_sample_qv_forecast = if horizon.val() < 1. {
        horizon * first
    } else {
        horizon * affine_forecast(first, intercept, phi, horizon).1
    };

    AitSahaliaManciniTsrvForecastReport {
        bias_corrected_daily_tsrv,
        microstructure_noise_variance: T::from_f64(f64::NAN),
        out_of_sample_qv_forecast,
        forecast_efficiency_gain_ratio: T::from_f64(f64::NAN),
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
    /// Aggregate signed return. Only its negative part contributes to leverage.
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

/// Level-form LHAR-CJ forecast with one aggregate signed return and a
/// state-dependent leverage loading. Only negative returns contribute.
#[inline(always)]
pub fn evaluate_corsi_reno_persistent_leverage_har_cj_forecast<T: Real>(
    cfg: &CorsiRenoPersistentLeverageHarConfig<T>,
) -> CorsiRenoPersistentLeverageHarReport<T> {
    let c_d = nonnegative(cfg.daily_continuous_variation);
    let c_wm = nonnegative(cfg.multi_horizon_continuous_variation);
    let j_var = nonnegative(cfg.realized_jump_variation);
    let gamma_l = nonnegative(cfg.leverage_persistence_gamma);
    let downside = positive_part(-finite(cfg.negative_return_shock));
    let persistent_leverage_variance_wedge =
        gamma_l * downside * (T::from_f64(0.012) + T::from_f64(18.0) * c_wm);
    let diffusive_core = T::from_f64(0.000012) + T::from_f64(0.38) * c_d + T::from_f64(0.49) * c_wm;
    let jump_contribution = T::from_f64(0.14) * j_var;
    let lhar_cj_variance_forecast =
        diffusive_core + jump_contribution + persistent_leverage_variance_wedge;
    let annualized_forecasted_volatility = annualized_vol(lhar_cj_variance_forecast);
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
    /// Daily bipower continuous realized variation $C_t \ge 0$ (in annualized variance units, e.g. 0.032).
    pub daily_continuous_variation_ct: S,
    /// Weekly average continuous realized variation $C_{t-5:t}$ (e.g. 0.036).
    pub weekly_continuous_variation_cw: S,
    /// Monthly average continuous realized variation $C_{t-22:t}$ (e.g. 0.041).
    pub monthly_continuous_variation_cm: S,
    /// Significant daily realized jump variation $J_t \ge 0$ (e.g. 0.0085).
    pub daily_realized_jump_variation_jt: S,
    /// Base loading on lagged jumps $\theta_J \ge 0$ (e.g. 0.28).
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
    /// Conditional own-lag jump slope divided by total continuous HAR persistence.
    pub jump_to_continuous_persistence_ratio: S,
}

/// Reduced-form two-component forecast in annualized variance units.
/// The jump slope depends on daily continuous variation. Jump durations
/// and sizes for a separate hazard model are unavailable.
#[inline]
pub fn evaluate_andersen_bollerslev_huang_continuous_jump_har<S: Real>(
    cfg: &AndersenBollerslevHuangHarCjSpec<S>,
) -> AndersenBollerslevHuangHarCjReport<S> {
    let c_d = nonnegative(cfg.daily_continuous_variation_ct);
    let c_w = nonnegative(cfg.weekly_continuous_variation_cw);
    let c_m = nonnegative(cfg.monthly_continuous_variation_cm);
    let j_d = nonnegative(cfg.daily_realized_jump_variation_jt);
    let th_j = nonnegative(cfg.jump_hazard_persistence_theta);
    let f_cont = S::from_f64(0.002)
        + S::from_f64(0.38) * c_d
        + S::from_f64(0.34) * c_w
        + S::from_f64(0.22) * c_m
        + S::from_f64(0.06) * j_d;
    let jump_slope = th_j * (S::one() + S::from_f64(2.5) * c_d);
    let f_jump = S::from_f64(0.001) + jump_slope * j_d;
    let tot_var = f_cont + f_jump;
    let vol_pct = S::from_f64(100.0) * tot_var.sqrt();
    let j_ratio = jump_slope / (0.38 + 0.34 + 0.22);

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
    /// Total HAR persistence sum $\beta_d + \beta_w + \beta_m \in [0, 1)$ (e.g., `0.94`).
    pub cascade_persistence_sum: S,
}

/// Output metrics for [`evaluate_corsi_audrino_reno_har_realized_volatility_cascade`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CorsiAudrinoRenoHarCascadeMetrics<S: Real> {
    /// One-step-ahead HAR-L realized volatility forecast $\widehat{RV}_{t+1}^{(d)}$.
    pub one_day_har_vol_forecast: S,
    /// Average of 22 iterated daily volatility forecasts $\widehat{RV}_{t+1:t+22}^{(m)}$.
    pub monthly_cascade_vol_forecast: S,
    /// Unconditional long-run volatility anchor $\overline{RV}_\infty$.
    pub unconditional_volatility_anchor: S,
    /// Effective half-life of a volatility shock in trading days.
    pub cascade_half_life_days: S,
}

/// Evaluates the Corsi, Audrino & Renò (2012) Heterogeneous Autoregressive with Leverage (HAR-L)
/// volatility cascade, combining high-frequency daily traders, medium-frequency weekly rebalancing,
/// and low-frequency monthly institutional horizons. Leverage is a one-day
/// shock. Subsequent forecasts use the combined-persistence approximation
/// and the monthly output averages all 22 daily forecasts.
#[inline]
pub fn evaluate_corsi_audrino_reno_har_realized_volatility_cascade<S: Real>(
    spec: &CorsiAudrinoRenoHarCascadeSpec<S>,
) -> CorsiAudrinoRenoHarCascadeMetrics<S> {
    let rv_d = nonnegative(spec.daily_realized_vol);
    let rv_w = nonnegative(spec.weekly_realized_vol);
    let rv_m = nonnegative(spec.monthly_realized_vol);
    let r_neg = nonnegative(spec.negative_return_leverage_shock);
    let rho = spec.cascade_persistence_sum;
    let rho_sum = admissible(rho, (0.0..1.).contains(&rho.val()));

    let b_d = S::from_f64(0.38) * rho_sum;
    let b_w = S::from_f64(0.35) * rho_sum;
    let b_m = S::from_f64(0.27) * rho_sum;
    let rv_inf = S::from_f64(0.16);
    let c0 = rv_inf * (S::one() - rho_sum);
    let lev_kick = S::from_f64(0.85) * r_neg;

    let f_1d = c0 + b_d * rv_d + b_w * rv_w + b_m * rv_m + lev_kick;
    let f_22d = affine_forecast(f_1d, c0, rho_sum, S::from_f64(22.)).1;
    let half_life = if rho_sum.val() == 0. {
        S::zero()
    } else {
        S::from_f64(-std::f64::consts::LN_2) / rho_sum.ln()
    };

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
    /// Squared spot-variance change against a known baseline (e.g., `0.0042`).
    pub realized_variance_of_variance: S,
    /// Effective block size $K_{\text{block}} \ge 10$ for local spot variance estimation (e.g., `24.0`).
    pub local_window_block_size: S,
    /// Retained for compatibility. Correlation does not determine tail moments.
    pub vol_of_vol_leverage_correlation: S,
}

/// Output metrics for [`evaluate_barndorff_nielsen_veraart_stochastic_vol_of_vol`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BarndorffNielsenVeraartVolOfVolMetrics<S: Real> {
    /// Finite-sample estimation-error bias correction $\frac{2}{K_{\text{block}}} \hat{\sigma}_t^4$.
    pub spot_variance_estimation_bias: S,
    /// Signed bias-corrected quadratic variation contribution for this block.
    pub bias_corrected_integrated_vol_of_vol: S,
    /// Block scale $\sqrt{[\sigma^2]_T} / \hat{\sigma}_t$, NaN if the estimate is negative.
    pub relative_vol_of_vol_parameter: S,
    /// NaN. A fourth moment is unavailable from a single quadratic variation.
    pub stochastic_vol_of_vol_tail_index: S,
}

/// Subtract the Gaussian estimation variance of one noisy spot-variance
/// estimate. A full multi-block correction requires the local quarticities
/// and overlap structure (Vetter, 2015, Eq. 2.5).
#[inline]
pub fn evaluate_barndorff_nielsen_veraart_stochastic_vol_of_vol<S: Real>(
    spec: &BarndorffNielsenVeraartVolOfVolSpec<S>,
) -> BarndorffNielsenVeraartVolOfVolMetrics<S> {
    let v_loc = nonnegative(spec.local_spot_variance);
    let rvv = nonnegative(spec.realized_variance_of_variance);
    let k = spec.local_window_block_size;
    let k = admissible(k, k.val() >= 10.);
    let bias = mul_ratio(v_loc, v_loc, k * 0.5);
    let qv_vol = rvv - bias;
    let rel_vov = nonnegative(qv_vol).sqrt() / admissible(v_loc, v_loc.val() > 0.).sqrt();

    BarndorffNielsenVeraartVolOfVolMetrics {
        spot_variance_estimation_bias: bias,
        bias_corrected_integrated_vol_of_vol: qv_vol,
        relative_vol_of_vol_parameter: rel_vov,
        stochastic_vol_of_vol_tail_index: S::from_f64(f64::NAN),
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
    /// Lagged squared HAR residual innovation $u_{t-1}^2 \ge 0$ driving GARCH VoV (e.g., `0.085`).
    pub lagged_har_residual_sq: S,
    /// Lagged conditional variance of log-RV $h_{t-1}^{\text{VoV}} \ge 0$ (e.g., `0.068`).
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

// For standardized symmetric NIG let Y|V ~ N(0,V), V ~ IG(1,α²).
// The change z=α(√V−1/√V) gives density 2φ(z)/(1+V). Pairing ±z
// maps the whole mixture to a half-normal integral with reciprocal scales.
fn nig_tail_density<T: Real>(q: T, alpha: T) -> (T, T) {
    let (mut tail, mut density) = (T::zero(), T::zero());
    for (u, w) in ql_math::quadrature::gauss_legendre(32).unit_interval() {
        let z = 10. * u;
        let x = T::from_f64(z * 0.5) / alpha;
        let s = x + (x * x + 1.).sqrt();
        let v = s * s;
        let weight = T::from_f64(20. * w * z.norm_pdf()) / (v + 1.);
        let a = -q / s;
        let b = -q * s;
        tail += weight * (a.norm_cdf() + v * b.norm_cdf());
        density += weight * (a.norm_pdf() / s + v * s * b.norm_pdf());
    }
    (tail, density)
}

fn nig_quantile_95<T: Real>(alpha: T) -> T {
    // At large α, opposite mixture nodes cancel the shape sensitivities.
    // Invert the expansion of log M(t) = t²/2 + t⁴/(8α²) + t⁶/(16α⁴) + …
    // once the omitted O(α⁻⁶) term is negligible even in the derivatives.
    if alpha.val() >= 32768. {
        let q = 1.6448536269514726;
        let z = q * q;
        let u = T::one() / alpha;
        let c = u * u;
        return T::from_f64(q) + c * (c * (q * (33. - 8. * z - z * z) / 128.) + q * (z - 3.) / 8.);
    }
    // Solve off tape, then lift only the implicit quantile sensitivities.
    let mut q = 1.6;
    for _ in 0..5 {
        let (tail, pdf) = nig_tail_density(q, alpha.val());
        q += (tail - 0.05) / pdf;
    }
    let mut root = T::from_f64(q);
    if alpha.has_nonzero_derivative_lanes() {
        for _ in 0..T::newton_lift_steps() {
            let (tail, pdf) = nig_tail_density(root, alpha);
            root += (tail - tail.val()) / pdf;
        }
    }
    root
}

/// HAR-GARCH with standardized symmetric NIG innovations (Corsi et al.,
/// CFS Working Paper 2005/33, Eq. 24 with zero skew, δ = α). RV denotes realized volatility.
/// The exponential moment diverges for a conditional scale above α.
#[inline]
pub fn evaluate_corsi_mittnik_pigorsch_volatility_of_realized_volatility<S: Real>(
    spec: &CorsiMittnikPigorschVoVSpec<S>,
) -> CorsiMittnikPigorschVoVMetrics<S> {
    let mu_lrv = finite(spec.har_log_rv_forecast);
    let u2 = nonnegative(spec.lagged_har_residual_sq);
    let h_lag = nonnegative(spec.lagged_vov_variance);
    let alpha = spec.nig_tail_steepness_alpha;
    let h_vov = S::from_f64(0.004) + u2 * 0.14 + h_lag * 0.80;
    let sig_vov = h_vov.sqrt();
    let (rv_level, rv_upper95) = if alpha.val() > 1. && alpha.all_lanes_finite() {
        let level = if sig_vov.val() > alpha.val() {
            S::from_f64(f64::INFINITY)
        } else {
            // Rationalize α²(1−sqrt(1−h/α²)) in the Gaussian limit.
            let r = sig_vov / alpha;
            (mu_lrv + h_vov / ((S::one() - r * r).sqrt() + 1.)).exp()
        };
        (level, (mu_lrv + nig_quantile_95(alpha) * sig_vov).exp())
    } else {
        (S::from_f64(f64::NAN), S::from_f64(f64::NAN))
    };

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
    /// Standardized daily return $z_t = r_t / \sigma_{t,\mathrm{daily}}$ (negative in crash regime, e.g., `-1.45`).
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
    let rv_d = nonnegative(spec.daily_realized_vol);
    let rv_w = nonnegative(spec.weekly_realized_vol);
    let rv_m = nonnegative(spec.monthly_realized_vol);
    let z_ret = finite(spec.return_transition_z);
    let gam_st = nonnegative(spec.smooth_transition_slope);

    let lin_har = S::from_f64(0.015)
        + S::from_f64(0.38) * rv_d
        + S::from_f64(0.34) * rv_w
        + S::from_f64(0.22) * rv_m;

    let c_thresh = S::from_f64(-0.50);
    let x = gam_st * (z_ret - c_thresh);
    let g_weight = if x.val() > 0. {
        let e = (-x).exp();
        e / (S::one() + e)
    } else {
        S::one() / (S::one() + x.exp())
    };
    let asym_surch = g_weight * (S::from_f64(0.24) * rv_d + S::from_f64(0.14) * rv_w);
    let harst_fcst = lin_har + asym_surch;

    McAleerMedeirosHarstMetrics {
        linear_har_forecast: lin_har,
        crash_regime_transition_weight: g_weight,
        regime_asymmetry_surcharge: asym_surch,
        harst_realized_vol_forecast: harst_fcst,
    }
}
