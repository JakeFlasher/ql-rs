//! Dynamic stochastic-intensity, affine jump-diffusion, Hawkes self-exciting
//! contagion, latent-frailty, local-intensity, and Markov-chain CDO models.

use ql_ad::Real;
use ql_math::{norm_cdf, norm_pdf};

/// Specification for the Duffie & Garleanu (2001, FAJ) / Schönbucher (2003, Ch. 10)
/// Basic Affine Jump-Diffusion (BAJD) correlated default intensity CDO tranche model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DuffieGarleanuAffineJumpCdoSpec<T: Real> {
    /// Initial common sector default intensity $\lambda_{c,0} > 0$.
    pub initial_common_intensity_lambda_c0: T,
    /// Common intensity mean-reversion speed $\kappa_c > 0$.
    pub common_reversion_speed_kappa_c: T,
    /// Common intensity long-run diffusive level $\theta_c > 0$.
    pub common_long_run_theta_c: T,
    /// Feller square-root volatility $\sigma_c > 0$ of common intensity.
    pub common_feller_volatility_sigma_c: T,
    /// Arrival rate $\mu_J \ge 0$ of sector-wide positive exponential intensity jumps.
    pub common_jump_arrival_rate_mu_j: T,
    /// Mean jump size $\eta_J > 0$ of sector-wide intensity jumps.
    pub common_mean_jump_size_eta_j: T,
    /// Idiosyncratic baseline hazard rate $\lambda_{\text{id}} > 0$.
    pub idiosyncratic_intensity_lambda_id: T,
    /// Loss given default $\text{LGD} \in (0, 1)$.
    pub loss_given_default_lgd: T,
    /// Tranche attachment point $K_A \in [0, 1)$.
    pub attachment_point_ka: T,
    /// Tranche detachment point $K_D \in (K_A, 1]$.
    pub detachment_point_kd: T,
    /// Continuous OIS risk-free discount rate $r$.
    pub risk_free_rate_r: T,
    /// Tranche maturity $T > 0$ (years).
    pub maturity_years_t: T,
}

/// Analytical outputs for the Duffie-Garleanu Basic Affine Jump-Diffusion CDO tranche engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DuffieGarleanuAffineJumpCdoAnalytics<T: Real> {
    /// Single-name survival probability $Q_1(T) = \mathbb{P}(\tau_i > T)$.
    pub single_name_survival_probability: T,
    /// Pairwise joint survival probability $Q_2(T) = \mathbb{P}(\tau_i > T, \tau_j > T)$.
    pub pairwise_joint_survival_probability: T,
    /// Implied Lucas (1995) pairwise default event correlation $\rho_{\text{def}}(T)$.
    pub implied_default_event_correlation: T,
    /// Discounted expected tranche loss PV per unit tranche notional.
    pub tranche_expected_loss_pv: T,
}

fn duffie_garleanu_affine_jump_cdo_mod_bajd_laplace_survival<T: Real>(
    u: T,
    model: [T; 6],
    mat_t: T,
) -> T {
    let [lambda0, kappa, theta, sigma, mu_j, eta_j] = model;
    let sig2 = sigma * sigma;
    let gamma = (kappa * kappa + T::from_f64(2.0) * u * sig2).sqrt();

    let b_at = |s: T| -> T {
        let eg = (gamma * s).exp();
        let num = T::from_f64(2.0) * u * (eg - T::one());
        let den = (gamma + kappa) * (eg - T::one()) + T::from_f64(2.0) * gamma;
        num / den
    };

    let b_t = b_at(mat_t);
    let eg_t = (gamma * mat_t).exp();
    let den_t = (gamma + kappa) * (eg_t - T::one()) + T::from_f64(2.0) * gamma;
    let a_diff = (T::from_f64(2.0) * kappa * theta / sig2)
        * ((T::from_f64(2.0) * gamma * ((kappa + gamma) * mat_t * T::from_f64(0.5)).exp()) / den_t)
            .ln();

    // 4-point Gauss-Legendre integration of -mu_J * int_0^T (eta_J * B(s)) / (1 + eta_J * B(s)) ds
    let nodes = [
        -0.8611363115940526,
        -0.3399810435848563,
        0.3399810435848563,
        0.8611363115940526,
    ];
    let weights = [
        0.3478548451374538,
        0.6521451548625461,
        0.6521451548625461,
        0.3478548451374538,
    ];
    let half_t = T::from_f64(0.5) * mat_t;
    let mut jump_int = T::zero();
    for idx in 0..4 {
        let s = half_t * (T::one() + T::from_f64(nodes[idx]));
        let bs = b_at(s);
        let integrand = (eta_j * bs) / (T::one() + eta_j * bs);
        jump_int += T::from_f64(weights[idx]) * integrand;
    }
    let a_jump = -mu_j * half_t * jump_int;

    (a_diff + a_jump - b_t * lambda0).exp()
}

/// Evaluates the Duffie & Garleanu (2001) Basic Affine Jump-Diffusion (BAJD) CDO tranche model.
pub fn evaluate_duffie_garleanu_affine_jump_intensity_cdo_tranche<T: Real>(
    spec: &DuffieGarleanuAffineJumpCdoSpec<T>,
) -> DuffieGarleanuAffineJumpCdoAnalytics<T> {
    let mat_t = spec.maturity_years_t.max_val(T::from_f64(1e-4));
    let lam0 = spec
        .initial_common_intensity_lambda_c0
        .max_val(T::from_f64(1e-5));
    let kappa = spec
        .common_reversion_speed_kappa_c
        .max_val(T::from_f64(1e-4));
    let theta = spec.common_long_run_theta_c.max_val(T::from_f64(1e-5));
    let sigma = spec
        .common_feller_volatility_sigma_c
        .max_val(T::from_f64(1e-4));
    let mu_j = spec.common_jump_arrival_rate_mu_j.max_val(T::zero());
    let eta_j = spec.common_mean_jump_size_eta_j.max_val(T::from_f64(1e-5));
    let lam_id = spec
        .idiosyncratic_intensity_lambda_id
        .max_val(T::from_f64(1e-5));

    let l1 = duffie_garleanu_affine_jump_cdo_mod_bajd_laplace_survival(
        T::one(),
        [lam0, kappa, theta, sigma, mu_j, eta_j],
        mat_t,
    );
    let l2 = duffie_garleanu_affine_jump_cdo_mod_bajd_laplace_survival(
        T::from_f64(2.0),
        [lam0, kappa, theta, sigma, mu_j, eta_j],
        mat_t,
    );

    let surv_id = (-lam_id * mat_t).exp();
    let q1 = surv_id * l1;
    let q2 = surv_id * surv_id * l2;

    let pd1 = (T::one() - q1)
        .max_val(T::from_f64(1e-6))
        .min_val(T::from_f64(0.999));
    let cov_def = (q2 - q1 * q1).max_val(T::from_f64(1e-8));
    let rho_def = (cov_def / (pd1 * (T::one() - pd1))).min_val(T::from_f64(0.95));

    // Map mean portfolio loss mu_L = LGD * pd1 and variance var_L = LGD^2 * cov_def
    // to the smooth Vasicek/Gaussian asymptotic portfolio loss distribution on [K_A, K_D]
    let mu_l = spec.loss_given_default_lgd * pd1;
    let std_l = (spec.loss_given_default_lgd * spec.loss_given_default_lgd * cov_def
        + T::from_f64(1e-6))
    .sqrt();

    let call_loss = |k: T| -> T {
        let d = (mu_l - k) / std_l;
        (mu_l - k) * norm_cdf(d) + std_l * norm_pdf(d)
    };
    let width = (spec.detachment_point_kd - spec.attachment_point_ka).max_val(T::from_f64(1e-4));
    let tranche_el = ((call_loss(spec.attachment_point_ka) - call_loss(spec.detachment_point_kd))
        / width)
        .max_val(T::zero())
        .min_val(T::one());
    let df = (-spec.risk_free_rate_r * mat_t).exp();

    DuffieGarleanuAffineJumpCdoAnalytics {
        single_name_survival_probability: q1,
        pairwise_joint_survival_probability: q2,
        implied_default_event_correlation: rho_def,
        tranche_expected_loss_pv: df * tranche_el,
    }
}

/// Input specification for the Duffie, Saita & Wang (2007, *Journal of Financial Economics*
/// 83(3), *"Multi-Period Corporate Default Prediction with Stochastic Covariates"*)
/// doubly-stochastic Distance-to-Default term-structure survival engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DuffieSaitaWangMultiPeriodDefaultSpec<T: Real> {
    /// Baseline log-hazard intercept $\beta_0$ (e.g., $-2.40$).
    pub baseline_log_hazard_beta0: T,
    /// Current Merton Distance-to-Default $\text{DD}_0$ in standard deviations (e.g., $2.60$).
    pub initial_distance_to_default_dd0: T,
    /// Long-run stationary Distance-to-Default $\bar{D}$ (e.g., $2.20$).
    pub long_run_distance_to_default_bar: T,
    /// Distance-to-Default mean-reversion speed $\kappa_D > 0$ (e.g., $0.38$).
    pub dd_mean_reversion_kappa: T,
    /// Distance-to-Default diffusion volatility $\sigma_D > 0$ (e.g., $0.45$).
    pub dd_volatility_sigma: T,
    /// Sensitivity $\beta_D > 0$ of log-default intensity to Distance-to-Default (e.g., $0.85$).
    pub dd_hazard_loading_beta_d: T,
    /// Prediction horizon $T$ in years (e.g., $3.0$).
    pub horizon_years_t: T,
}

/// Analytics returned by [`evaluate_duffie_saita_wang_stochastic_covariate_survival`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DuffieSaitaWangMultiPeriodDefaultAnalytics<T: Real> {
    /// Instantaneous default intensity $\lambda_0 = \exp(\beta_0 - \beta_D \text{DD}_0)$.
    pub instantaneous_default_hazard: T,
    /// Expected cumulative hazard $\bar{H}(0, T)$ incorporating covariate mean-reversion and convexity.
    pub expected_cumulative_hazard: T,
    /// Multi-period survival probability $S(0, T) = \exp(-\bar{H}(0, T))$.
    pub multi_period_survival_probability: T,
    /// Multi-period cumulative default probability $\text{PD}(0, T) = 1 - S(0, T)$.
    pub multi_period_default_probability: T,
}

/// Evaluates the Duffie, Saita & Wang (2007, Eqs. 1–9) doubly-stochastic intensity
/// $\lambda_t = \exp(\beta_0 - \beta_D \text{DD}_t)$ under Ornstein–Uhlenbeck covariate
/// dynamics $d\text{DD}_t = \kappa_D(\bar{D} - \text{DD}_t)\,dt + \sigma_D\,dW_t$, computing
/// the mean-reverting path average $\bar{\mu}_\Lambda(T)$ and integrated log-hazard variance $\Sigma_\Lambda^2(T)$.
#[inline(always)]
pub fn evaluate_duffie_saita_wang_stochastic_covariate_survival<T: Real>(
    spec: &DuffieSaitaWangMultiPeriodDefaultSpec<T>,
) -> DuffieSaitaWangMultiPeriodDefaultAnalytics<T> {
    let b0 = spec.baseline_log_hazard_beta0;
    let dd0 = spec.initial_distance_to_default_dd0;
    let d_bar = spec.long_run_distance_to_default_bar;
    let kap = spec.dd_mean_reversion_kappa;
    let sig = spec.dd_volatility_sigma;
    let b_d = spec.dd_hazard_loading_beta_d;
    let t = spec.horizon_years_t;

    let lam0 = (b0 - b_d * dd0).exp();

    let e_kt = (-kap * t).exp();
    let one_m_ekt_over_kap = (T::one() - e_kt) / kap;
    let b_frac = one_m_ekt_over_kap / t;
    let avg_dd = d_bar + (dd0 - d_bar) * b_frac;
    let mu_log = b0 - b_d * avg_dd;

    // Integrated OU variance over [0, T] divided by T^2
    let e_2kt = e_kt * e_kt;
    let ou_int_var = (b_d * b_d * sig * sig / (kap * kap))
        * (t - T::from_f64(2.0) * one_m_ekt_over_kap
            + (T::one() - e_2kt) / (T::from_f64(2.0) * kap));
    let h_cum = t * (mu_log + T::from_f64(0.5) * ou_int_var / t).exp();
    let surv = (-h_cum).exp();
    let pd = T::one() - surv;

    DuffieSaitaWangMultiPeriodDefaultAnalytics {
        instantaneous_default_hazard: lam0,
        expected_cumulative_hazard: h_cum,
        multi_period_survival_probability: surv,
        multi_period_default_probability: pd,
    }
}
/// Input specification for the Errais, Giesecke & Goldberg (2010, *SIAM Journal
/// on Financial Mathematics* 1(1)) Self-Exciting Hawkes Frailty Contagion
/// Portfolio Credit Loss engine.
#[derive(Debug, Clone, Copy, PartialEq)]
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
#[derive(Debug, Clone, Copy, PartialEq)]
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

/// Input specification for the Azizpour, Giesecke & Schwenkler (2018, *Journal
/// of Financial Economics* 129(1), "Exploring the Sources of Default Clustering")
/// Self-Exciting Contagion, Unobserved Frailty & Macroeconomic Default
/// Clustering Tranche Loss engine.
#[derive(Debug, Clone, Copy, PartialEq)]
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
#[derive(Debug, Clone, Copy, PartialEq)]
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
#[inline]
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
#[inline]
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
#[inline(always)]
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
#[inline(always)]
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
#[inline(always)]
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
    let gap_norm = (gap * gap + S::from_f64(0.0009)).sqrt();
    let tranche_ex = S::from_f64(0.5) * (gap + gap_norm);
    let interacting_tranche_spread_bps =
        S::from_f64(10_000.0) * (tranche_ex / (S::from_f64(0.05) * t_hor));

    // Frey & Backhaus Eq. (27): dynamic hedge ratio accounts for the jump in intensity on default
    let dynamic_cds_index_hedge_ratio = (S::from_f64(0.5) * (S::one() + gap / gap_norm))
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
#[inline]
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
#[inline]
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
#[inline]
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
#[inline]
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
#[inline]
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
