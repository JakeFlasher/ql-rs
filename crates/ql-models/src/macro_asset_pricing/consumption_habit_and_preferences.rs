//! Consumption-based asset pricing (CCAPM), external/internal habit formation,
//! recursive Epstein-Zin/Weil utility, disappointment/ambiguity preferences, and durables/housing SDFs.

use crate::ModelsError;
use ql_ad::{Real, ScaledJetCoeff, TapeScope};
use ql_math::{ou_moments::decay_ratio, scaled_math::scaled_ln};

// Arithmetic Hansen–Jagannathan bound for lognormal M. Scale out
// the log standard deviation for small risks and exponentiate last.
pub(super) fn lognormal_hj<T: Real>(sd: T) -> T {
    let v = sd * sd;
    if v.val() < 0.5 {
        sd * decay_ratio(-v).sqrt()
    } else {
        (v * 0.5).exp() * (-(-v).exp_m1()).sqrt()
    }
}

fn iid_log_rate<T: Real>(rho: T, gamma: T, inv_psi: T, mu: T, sigma: T) -> T {
    let drag = (gamma + (gamma - T::one()) * inv_psi) * sigma * sigma * 0.5;
    rho + inv_psi * mu - drag
}

macro_rules! unavailable {
    ($name:ident { $($field:ident),+ $(,)? }) => {
        $name { $($field: Real::from_f64(f64::NAN)),+ }
    };
}

// Cochrane (2005) & Campbell (2018) Campbell–Cochrane (1999) External Habit-Formation
// Surplus-Consumption SDF, Countercyclical Sharpe Ratio & Constant Risk-Free Rate Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CampbellCochraneExternalHabitSpec<T: Real = f64> {
    pub utility_curvature_gamma: T,
    pub consumption_growth_mean_gc: T,
    pub consumption_growth_vol_sigmac: T,
    pub log_surplus_persistence_phis: T,
    pub subjective_discount_rate_rho_time: T,
    pub current_log_surplus_deviation_ds: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CampbellCochraneExternalHabitReport<T: Real = f64> {
    pub steady_state_surplus_ratio_sbar: T,
    pub max_log_surplus_smax: T,
    pub sensitivity_function_lambda_s: T,
    /// Log SDF sensitivity to consumption growth, γ(1+λ).
    pub local_effective_risk_aversion: T,
    pub real_risk_free_rate_rf: T,
    pub conditional_max_sharpe_ratio: T,
    /// Log premium `ln E[R] − ln Rf` on one period of surplus growth.
    pub conditional_equity_risk_premium: T,
}

/// Campbell–Cochrane (1999), Eqs. 5–11, with B = 0.
/// At and above the cutoff the habit shock vanishes. Above it the
/// mean-reversion term in Eq. 8 still changes the short rate.
pub fn evaluate_campbell_cochrane_external_habit_sdf<T: Real>(
    spec: &CampbellCochraneExternalHabitSpec<T>,
) -> CampbellCochraneExternalHabitReport<T> {
    let gamma = spec.utility_curvature_gamma;
    let sigma = spec.consumption_growth_vol_sigmac;
    let phi = spec.log_surplus_persistence_phis;
    let ds = spec.current_log_surplus_deviation_ds;
    if !([
        gamma,
        sigma,
        ds,
        spec.consumption_growth_mean_gc,
        spec.subjective_discount_rate_rho_time,
    ]
    .iter()
    .all(|x| x.val().is_finite())
        && gamma.val() > 0.
        && sigma.val() > 0.
        && (0.0..1.0).contains(&phi.val()))
    {
        return unavailable!(CampbellCochraneExternalHabitReport {
            steady_state_surplus_ratio_sbar,
            max_log_surplus_smax,
            sensitivity_function_lambda_s,
            local_effective_risk_aversion,
            real_risk_free_rate_rf,
            conditional_max_sharpe_ratio,
            conditional_equity_risk_premium,
        });
    }

    let decay = T::one() - phi;
    let scale = (gamma / decay).sqrt();
    let s_bar = sigma * scale;
    let cutoff = (T::one() - s_bar * s_bar) * 0.5;
    let (amplification, surplus_sd, rate_drag) = if ds.val() < cutoff.val() {
        let factor = (T::one() - ds * 2.).sqrt();
        // Cancel sigma before differentiating risk prices.
        (factor / s_bar, factor / scale, decay * 0.5)
    } else {
        (T::one(), sigma, decay * ds + gamma * sigma * sigma * 0.5)
    };
    let price = gamma * surplus_sd;
    let rf = spec.subjective_discount_rate_rho_time
        + gamma * (spec.consumption_growth_mean_gc - rate_drag);
    CampbellCochraneExternalHabitReport {
        steady_state_surplus_ratio_sbar: s_bar,
        max_log_surplus_smax: s_bar.ln() + cutoff,
        sensitivity_function_lambda_s: amplification - T::one(),
        local_effective_risk_aversion: gamma * amplification,
        real_risk_free_rate_rf: rf,
        conditional_max_sharpe_ratio: lognormal_hj(price),
        conditional_equity_risk_premium: price * surplus_sd,
    }
}

// Epstein & Zin (1989, Econometrica) & Weil (1989) Recursive Utility Stochastic Discount
// Factor (`SDF`), Intertemporal Elasticity of Substitution (`IES psi`) vs. Risk Aversion Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EpsteinZinWeilRecursiveUtilitySdfSpec<T: Real = f64> {
    /// Subjective discount factor in `(0, 1)`.
    pub subjective_discount_beta: T,
    pub relative_risk_aversion_gamma: T,
    pub intertemporal_elasticity_psi: T,
    pub expected_consumption_growth_gc: T,
    pub consumption_growth_volatility_sigma_c: T,
    pub wealth_portfolio_return_volatility_sigma_w: T,
    pub consumption_wealth_correlation_rho_cw: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EpsteinZinWeilRecursiveUtilitySdfReport<T: Real = f64> {
    pub epstein_zin_theta_index: T,
    pub early_uncertainty_resolution_wedge: T,
    pub equilibrium_real_risk_free_rate: T,
    pub consumption_growth_risk_price: T,
    pub wealth_return_continuation_risk_price: T,
    pub log_sdf_variance: T,
    pub hansen_jagannathan_max_sharpe_bound: T,
}

/// Jointly lognormal consumption and wealth returns. The arithmetic
/// Sharpe bound is the coefficient of variation of the discount factor.
/// At unit EIS the separate return weights are unidentified except for
/// separable log utility. A common wealth and consumption innovation at
/// that point is treated as iid endowment growth with no long-run news.
/// Other singular inputs give NaN for the corresponding quantities.
pub fn evaluate_epstein_zin_weil_recursive_utility_sdf<T: Real>(
    spec: &EpsteinZinWeilRecursiveUtilitySdfSpec<T>,
) -> EpsteinZinWeilRecursiveUtilitySdfReport<T> {
    let beta = spec.subjective_discount_beta;
    let gamma = spec.relative_risk_aversion_gamma;
    let psi = spec.intertemporal_elasticity_psi;
    let g = spec.expected_consumption_growth_gc;
    let sc = spec.consumption_growth_volatility_sigma_c;
    let sw = spec.wealth_portfolio_return_volatility_sigma_w;
    let corr = spec.consumption_wealth_correlation_rho_cw;
    if !([beta, gamma, psi, g, sc, sw]
        .iter()
        .all(|x| x.val().is_finite())
        && beta.val() > 0.
        && beta.val() < 1.
        && gamma.val() > 0.
        && psi.val() > 0.
        && sc.val() >= 0.
        && sw.val() >= 0.
        && (-1.0..=1.0).contains(&corr.val()))
    {
        return unavailable!(EpsteinZinWeilRecursiveUtilitySdfReport {
            epstein_zin_theta_index,
            early_uncertainty_resolution_wedge,
            equilibrium_real_risk_free_rate,
            consumption_growth_risk_price,
            wealth_return_continuation_risk_price,
            log_sdf_variance,
            hansen_jagannathan_max_sharpe_bound,
        });
    }
    let one = T::one();
    let u = one / psi;
    let wedge = gamma - u;
    let (theta, c, w, rf, variance, sd) = if psi.val() == 1. {
        let nan = T::from_f64(f64::NAN);
        let log_utility = gamma.val() == 1.;
        let aligned =
            (corr.val() == 1. && sc.val() == sw.val()) || (sc.val() == 0. && sw.val() == 0.);
        let (theta, c, w) = if log_utility {
            (one, one, T::zero())
        } else {
            (nan, nan, nan)
        };
        let (rf, sd) = if log_utility || aligned {
            (iid_log_rate(-beta.ln(), gamma, u, g, sc), gamma * sc)
        } else {
            (nan, nan)
        };
        (theta, c, w, rf, sd * sd, sd)
    } else {
        let c = (one - gamma) / (psi - one);
        let theta = c * psi;
        // The rounded reciprocal in the wedge loses precision near unit EIS.
        let w = one - theta;
        let x = c * sc;
        let y = w * sw;
        // Keep both products until the hedge cancels. For opposing weights
        // use c+w=γ before rounding the wealth loading near unit EIS.
        let unit = ScaledJetCoeff::from_f64(1.);
        let (net, gap) = if c.val().is_sign_negative() == w.val().is_sign_negative() {
            (
                T::sum_products(&[(unit, [c, sc]), (-unit, [w, sw])]),
                one + corr,
            )
        } else {
            let net = T::sum_products(&[(unit, [c, sc]), (-unit, [c, sw]), (unit, [gamma, sw])]);
            (net, corr - one)
        };
        let resid = gap * 2. * x * y;
        let variance = net.mul_add(net, resid);
        let sd = if variance.val() >= f64::MIN_POSITIVE {
            variance.sqrt()
        } else if gap.val() == 0. {
            ql_math::ou_moments::projected_std_dev(net, resid)
        } else {
            // Independent risk survives even when the variance underflows.
            ql_math::correlated_difference_std_dev(x, -y, corr)
        };
        // Split c/ψ σc² + w σw² into common variance and the excess.
        let (common, other, loading) = if sc.val() <= sw.val() {
            (sc, sw, w)
        } else {
            (sw, sc, c * u)
        };
        let rf = iid_log_rate(-beta.ln(), gamma, u, g, common)
            - loading * (other - common) * (other + common) * 0.5;
        (theta, c, w, rf, variance, sd)
    };
    EpsteinZinWeilRecursiveUtilitySdfReport {
        epstein_zin_theta_index: theta,
        early_uncertainty_resolution_wedge: wedge,
        equilibrium_real_risk_free_rate: rf,
        consumption_growth_risk_price: c,
        wealth_return_continuation_risk_price: w,
        log_sdf_variance: variance,
        hansen_jagannathan_max_sharpe_bound: lognormal_hj(sd),
    }
}

// Lucas (1978, Econometrica, "Asset Prices in an Exchange Economy") & Mehra & Prescott (1985,
// J. Monetary Economics, "The Equity Premium: A Puzzle") Endowment Tree CRRA Pricing Kernel Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LucasMehraPrescottEndowmentTreeSpec<T: Real = f64> {
    /// Common mean log growth of consumption and dividends.
    pub mean_consumption_growth_mu_c: T,
    pub consumption_growth_vol_sigma_c: T,
    /// Nonnegative loading λ on the consumption innovation in log dividends.
    pub dividend_consumption_leverage_lambda: T,
    /// Zero is the risk-neutral limit.
    pub crra_risk_aversion_gamma: T,
    /// Per-period subjective discount factor strictly between zero and one.
    pub subjective_discount_factor_beta: T,
    /// Observed log premium `ln E[R] − ln Rf`.
    pub historical_observed_equity_premium: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LucasMehraPrescottEndowmentTreeReport<T: Real = f64> {
    pub equilibrium_log_risk_free_rate: T,
    pub precautionary_savings_rate_drag: T,
    /// Log premium `ln E[R] − ln Rf = γλσ²`.
    pub theoretical_crra_equity_risk_premium: T,
    pub mehra_prescott_equity_premium_puzzle_wedge: T,
    /// Implied curvature, unavailable for zero consumption–dividend covariance.
    pub implied_puzzle_risk_aversion_gamma: T,
    /// Ex-dividend P/D, or NaN if discounted dividends do not converge.
    pub lucas_tree_price_dividend_ratio: T,
}

// Log E[M D'/D] at a fixed discount factor. Accumulate near-cancelling
// terms before rounding to preserve the convergence boundary.
pub(super) fn lucas_log_kernel<T: Real>(log_beta: ScaledJetCoeff, mu: T, gamma: T, shock: T) -> T {
    let unit = ScaledJetCoeff::from_f64(1.);
    T::sum_products(&[
        (log_beta, [T::one(), T::one()]),
        (unit, [T::one(), mu]),
        (-unit, [gamma, mu]),
        (unit * 0.5, [shock, shock]),
    ])
}

/// Log consumption and dividend growth are μ + σZ and μ + λσZ for
/// the same standard normal Z. The constant P/D solves `v = E[M D'/D](1+v)`.
/// At zero consumption volatility or dividend loading, the premium
/// vanishes and the implied risk aversion is undefined.
pub fn evaluate_lucas_mehra_prescott_endowment_tree_equity_premium<T: Real>(
    spec: &LucasMehraPrescottEndowmentTreeSpec<T>,
) -> LucasMehraPrescottEndowmentTreeReport<T> {
    let mu_c = spec.mean_consumption_growth_mu_c;
    let sig_c = spec.consumption_growth_vol_sigma_c;
    let lam_d = spec.dividend_consumption_leverage_lambda;
    let gamma = spec.crra_risk_aversion_gamma;
    let beta = spec.subjective_discount_factor_beta;
    let erp_hist = spec.historical_observed_equity_premium;
    if ![mu_c, sig_c, lam_d, gamma, beta]
        .iter()
        .all(Real::all_lanes_finite)
        || sig_c.val() < 0.
        || lam_d.val() < 0.
        || gamma.val() < 0.
        || beta.val() <= 0.
        || beta.val() >= 1.
    {
        return unavailable!(LucasMehraPrescottEndowmentTreeReport {
            equilibrium_log_risk_free_rate,
            precautionary_savings_rate_drag,
            theoretical_crra_equity_risk_premium,
            mehra_prescott_equity_premium_puzzle_wedge,
            implied_puzzle_risk_aversion_gamma,
            lucas_tree_price_dividend_ratio,
        });
    }

    let rho_time = -beta.ln();
    let exposure = gamma * sig_c;
    let prec_savings = exposure * 0.5 * exposure;

    // Lucas (1978) / Mehra-Prescott (1985) log risk-free rate and CRRA equity premium:
    let r_f = rho_time + gamma * mu_c - prec_savings;
    let erp_crra = T::sum_products(&[(ScaledJetCoeff::from_f64(1.), [gamma, lam_d, sig_c, sig_c])]);
    let (puzzle_wedge, gamma_implied) = if erp_hist.all_lanes_finite() {
        let implied = if sig_c.val() > 0. && lam_d.val() > 0. {
            erp_hist / lam_d / sig_c / sig_c
        } else {
            T::from_f64(f64::NAN)
        };
        (erp_hist - erp_crra, implied)
    } else {
        (T::from_f64(f64::NAN), T::from_f64(f64::NAN))
    };

    let log_beta = scaled_ln(ScaledJetCoeff::from_f64(beta.val()));
    let log_k = lucas_log_kernel(log_beta, mu_c, gamma, (lam_d - gamma) * sig_c)
        - (rho_time - rho_time.val());
    let pd_ratio = if log_k.val() < 0. {
        -log_k.exp() / log_k.exp_m1()
    } else {
        T::from_f64(f64::NAN)
    };

    LucasMehraPrescottEndowmentTreeReport {
        equilibrium_log_risk_free_rate: r_f,
        precautionary_savings_rate_drag: prec_savings,
        theoretical_crra_equity_risk_premium: erp_crra,
        mehra_prescott_equity_premium_puzzle_wedge: puzzle_wedge,
        implied_puzzle_risk_aversion_gamma: gamma_implied,
        lucas_tree_price_dividend_ratio: pd_ratio,
    }
}

/// Configuration for the Lustig & Van Nieuwerburgh (2005, *Journal of Finance*
/// 60(3), 1167-1219) housing collateral ratio & limited-commitment risk-sharing SDF model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LustigVanNieuwerburghHousingSdfConfig<S> {
    /// Normalized collateral abundance, 0 to 1 from scarce to plentiful.
    pub housing_collateral_ratio_my: S,
    /// Aggregate non-housing consumption growth volatility $\sigma_c > 0$ (e.g. 0.018).
    pub aggregate_consumption_volatility: S,
    /// Household income dispersion, unused in the estimated aggregate response.
    pub idiosyncratic_income_dispersion: S,
    /// Relative risk aversion $\gamma > 1$ (e.g. 7.5).
    pub household_risk_aversion: S,
    /// Housing expenditure share, unused for separable preferences.
    pub housing_expenditure_share: S,
}

/// Output report for [`evaluate_lustig_van_nieuwerburgh_housing_collateral_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LustigVanNieuwerburghHousingSdfReport<S> {
    /// Multiplier on consumption exposure in the log discount factor.
    pub collateral_scarcity_multiplier: S,
    /// NaN. Recovering household dispersion requires the distribution of weights.
    pub limited_commitment_dispersion_wedge: S,
    /// Conditional market price of risk $\sigma(M_{t+1}) / \mathbb{E}_t\[M_{t+1}\]$.
    pub conditional_market_price_of_risk: S,
    /// Conditional log premium on the consumption claim (bps/yr).
    pub conditional_equity_risk_premium_bps: S,
}

/// Separable annual illustration of the [Lustig–Van Nieuwerburgh
/// aggregate kernel](https://business.columbia.edu/sites/default/files-efs/pubfiles/25699/VanNieuwerburgh_Housing.pdf#page=18).
/// In Table V (c = 100), the slope on log consumption growth in the
/// log weight shock is −4.30 times normalized scarcity. Hold collateral
/// fixed over the period and price lognormal consumption growth.
/// The coefficient is estimated directly, without solving for households.
#[inline]
pub fn evaluate_lustig_van_nieuwerburgh_housing_collateral_sdf<S: Real>(
    cfg: &LustigVanNieuwerburghHousingSdfConfig<S>,
) -> LustigVanNieuwerburghHousingSdfReport<S> {
    let my = cfg.housing_collateral_ratio_my;
    let sigma = cfg.aggregate_consumption_volatility;
    let gamma = cfg.household_risk_aversion;
    if !((0.0..=1.0).contains(&my.val())
        && sigma.val().is_finite()
        && sigma.val() >= 0.
        && gamma.val().is_finite()
        && gamma.val() > 0.)
    {
        return unavailable!(LustigVanNieuwerburghHousingSdfReport {
            collateral_scarcity_multiplier,
            limited_commitment_dispersion_wedge,
            conditional_market_price_of_risk,
            conditional_equity_risk_premium_bps
        });
    }
    let amplification = S::one() + (S::one() - my) * 4.30;
    let sd = gamma * amplification * sigma;
    LustigVanNieuwerburghHousingSdfReport {
        collateral_scarcity_multiplier: amplification,
        limited_commitment_dispersion_wedge: S::from_f64(f64::NAN),
        conditional_market_price_of_risk: lognormal_hj(sd),
        conditional_equity_risk_premium_bps: sd * sigma * 1e4,
    }
}

// ---------------------------------------------------------------------------
// Tallarini (2000) — Risk-Sensitive Real Business Cycle & SDF Separation
// ---------------------------------------------------------------------------

/// Configuration for the Tallarini (2000, *Journal of Monetary Economics* 45(3),
/// 507–532) risk-sensitive real business cycle (`IES = 1`) stochastic discount
/// factor model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TallariniRiskSensitiveRbcSdfConfig<S> {
    /// Coefficient of relative risk aversion `gamma_RS` under unit IES (e.g. 45.0).
    pub risk_aversion_coefficient: S,
    /// Subjective time discount factor `beta` (e.g. 0.992).
    pub subjective_discount_factor: S,
    /// Quarterly log labour-efficiency innovation volatility (e.g. 0.014).
    pub productivity_volatility: S,
    /// Capital share `alpha_k` in Cobb-Douglas production (e.g. 0.34).
    pub capital_share: S,
    /// Persistence `rho_z` of log productivity process (e.g. 0.95).
    pub productivity_persistence: S,
}

/// Output report for [`evaluate_tallarini_risk_sensitive_rbc_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TallariniRiskSensitiveRbcSdfReport<S> {
    /// Quarterly Hansen–Jagannathan maximum arithmetic Sharpe ratio.
    pub hansen_jagannathan_sharpe_ratio: S,
    /// Annualized log real risk-free rate at the deterministic steady state (%).
    pub equilibrium_real_rate_pct: S,
    /// Annualized short-rate reduction relative to deterministic growth (bps).
    pub precautionary_rate_shift_bps: S,
    /// Separation-invariant investment-to-output volatility ratio `sigma_I / sigma_Y`.
    pub investment_to_output_vol_ratio: S,
}

/// Unit-EIS specialization of Tallarini (2000). Use fixed labour, full
/// depreciation and Y = K^α Z^(1−α), with log Z following an AR(1).
/// Optimal investment is βαY. Log continuation utility has productivity
/// loading `(1−α)(1−β)/[(1−βα)(1−βρ)]`. Investment and consumption are
/// constant shares of output, so the volatility ratio extends to one at
/// zero risk. This specialization omits labour choice and trend growth.
#[inline]
pub fn evaluate_tallarini_risk_sensitive_rbc_sdf<S: Real>(
    cfg: &TallariniRiskSensitiveRbcSdfConfig<S>,
) -> TallariniRiskSensitiveRbcSdfReport<S> {
    let gamma = cfg.risk_aversion_coefficient;
    let beta = cfg.subjective_discount_factor;
    let sigma = cfg.productivity_volatility;
    let alpha = cfg.capital_share;
    let rho = cfg.productivity_persistence;
    if !(gamma.val() > 0.
        && gamma.val().is_finite()
        && beta.val() > 0.
        && beta.val() < 1.
        && sigma.val() >= 0.
        && sigma.val().is_finite()
        && (0.0..1.0).contains(&alpha.val())
        && (-1.0..=1.0).contains(&rho.val()))
    {
        return unavailable!(TallariniRiskSensitiveRbcSdfReport {
            hansen_jagannathan_sharpe_ratio,
            equilibrium_real_rate_pct,
            precautionary_rate_shift_bps,
            investment_to_output_vol_ratio,
        });
    }

    let one = S::one();
    let sc = (one - alpha) * sigma;
    let sv = sc * ((one - beta) / (-beta).mul_add(alpha, one)) / (-beta).mul_add(rho, one);
    let continuation = (gamma - one) * sv;
    // The normalized continuation adjustment has mean one. Its own
    // variance therefore cancels in ln E[M], leaving its covariance.
    let drag = sc * (sc * 0.5 + continuation);
    TallariniRiskSensitiveRbcSdfReport {
        hansen_jagannathan_sharpe_ratio: lognormal_hj((sc + continuation).abs()),
        equilibrium_real_rate_pct: (-beta.ln() - drag) * 400.,
        precautionary_rate_shift_bps: drag * 40_000.,
        investment_to_output_vol_ratio: one,
    }
}

// ---------------------------------------------------------------------------
// Routledge & Zin (2010) — Generalized Disappointment Aversion (GDA) SDF
// ---------------------------------------------------------------------------

/// Configuration for the Routledge & Zin (2010, *Journal of Finance* 65(4),
/// 1303–1332) Generalized Disappointment Aversion (GDA) stochastic discount
/// factor model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RoutledgeZinGeneralizedDisappointmentSdfConfig<S> {
    /// Relative risk aversion (one minus the utility exponent) (e.g. 2.5).
    pub baseline_curvature_risk_aversion: S,
    /// Disappointment penalty weight `theta_gda > 0` on below-threshold outcomes (e.g. 1.85).
    pub disappointment_penalty_theta: S,
    /// Disappointment threshold as a fraction of the certainty equivalent in `(0, 1]` (e.g. 0.965).
    pub disappointment_threshold_delta: S,
    /// Annual log consumption growth volatility (e.g. 0.022).
    pub consumption_growth_volatility: S,
    /// Bad-state recession transition probability `p_bad` in (0, 1) (e.g. 0.18).
    pub recession_transition_probability: S,
}

/// Output report for [`evaluate_routledge_zin_generalized_disappointment_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RoutledgeZinGeneralizedDisappointmentSdfReport<S> {
    /// Conditional probability of crossing the generalized disappointment threshold `P(V_{t+1} < delta * mu)`.
    pub disappointment_event_probability: S,
    /// Standard deviation of the kernel normalized to mean one.
    pub gda_sdf_volatility: S,
    /// Log premium `ln E[R] − ln Rf` on the consumption claim (bps/yr).
    pub gda_equity_risk_premium_bps: S,
    /// Share of the premium added by disappointment aversion, zero at no risk.
    pub disappointment_premium_share: S,
}

/// Two-state annual consumption claim with recession probability p
/// and log growth spread d = σ/√(p(1−p)). In [Routledge–Zin, A1–A2](https://sulawesi.tepper.cmu.edu/pdf/GDAAssetPrices5_Appendix.pdf)
/// the penalty vanishes at its activation threshold, so the CRRA
/// certainty equivalent determines whether the recession disappoints.
/// Equality selects the unpenalized branch. The kernel weights are then
/// proportional to marginal utility times 1+θ in the disappointing state.
#[inline]
pub fn evaluate_routledge_zin_generalized_disappointment_sdf<S: Real>(
    cfg: &RoutledgeZinGeneralizedDisappointmentSdfConfig<S>,
) -> RoutledgeZinGeneralizedDisappointmentSdfReport<S> {
    let gamma = cfg.baseline_curvature_risk_aversion;
    let theta = cfg.disappointment_penalty_theta;
    let delta = cfg.disappointment_threshold_delta;
    let sigma = cfg.consumption_growth_volatility;
    let p = cfg.recession_transition_probability;
    if !([gamma, theta, sigma].iter().all(|x| x.val().is_finite())
        && gamma.val() > 0.
        && theta.val() >= 0.
        && delta.val() > 0.
        && delta.val() <= 1.
        && sigma.val() >= 0.
        && p.val() > 0.
        && p.val() < 1.)
    {
        return unavailable!(RoutledgeZinGeneralizedDisappointmentSdfReport {
            disappointment_event_probability,
            gda_sdf_volatility,
            gda_equity_risk_premium_bps,
            disappointment_premium_share
        });
    }

    let one = S::one();
    let q = one - p;
    let scale = (p * q).sqrt();
    let d = sigma / scale;
    // ln(CE / recession payoff), with the geometric-mean limit at γ=1.
    let k = 1. - gamma.val();
    let z = k * d.val();
    let gap = if k == 0. {
        q.val() * d.val()
    } else if z.abs() < 0.5 {
        (q.val() * z.exp_m1()).ln_1p() / k
    } else {
        let shift = z.max(0.);
        (shift + (p.val() * (-shift).exp() + q.val() * (z - shift).exp()).ln()) / k
    };
    let active = gap > -delta.val().ln();
    let penalty = if active { theta } else { S::zero() };
    let recession = p * (one + penalty);
    let inverse_tilt = (-gamma * d).exp();
    let gap_weight = penalty - (-gamma * d).exp_m1();
    let weight = recession + q * inverse_tilt;
    let sd = scale * gap_weight / weight;
    let spread = -(-d).exp_m1();
    // Normalize good and bad payoff terms by their larger exponential
    // in the tail. This also keeps the premium finite near a rare state.
    let (premium, uplift) = if d.val().min(gamma.val() * d.val()) > 300. {
        let shift = d.val().min(gamma.val() * d.val());
        let a = (S::from_f64(shift) - d).exp();
        let b = (S::from_f64(shift) - gamma * d).exp();
        let price = recession * a + q * b;
        let premium = (q + p * (-d).exp()).ln() + weight.ln() - price.ln() + shift;
        let uplift = (p * q * penalty * spread * b / ((p + q * inverse_tilt) * price)).ln_1p();
        (premium, uplift)
    } else {
        let price = recession * (-d).exp() + q * inverse_tilt;
        let factor = p * q * spread / price;
        let premium = (factor * gap_weight).ln_1p();
        let uplift = (factor * penalty * inverse_tilt / (p + q * inverse_tilt)).ln_1p();
        (premium, uplift)
    };
    RoutledgeZinGeneralizedDisappointmentSdfReport {
        disappointment_event_probability: if active { p } else { S::zero() },
        gda_sdf_volatility: sd,
        gda_equity_risk_premium_bps: premium * 1e4,
        disappointment_premium_share: if premium.val() > 0. {
            uplift / premium
        } else {
            S::zero()
        },
    }
}

// ---------------------------------------------------------------------------
// Piazzesi, Schneider & Tuzel (2007) — Housing Composition Risk & Asset Pricing SDF
// ---------------------------------------------------------------------------

/// Configuration for the Piazzesi, Schneider & Tuzel (2007, *Journal of
/// Financial Economics* 83(3), 531–569) non-separable housing and non-housing
/// consumption composition risk stochastic discount factor model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PiazzesiSchneiderTuzelHousingSdfConfig<S> {
    /// Current nonhousing expenditure share. The conditional volatilities below already reflect this state.
    pub non_housing_expenditure_share: S,
    /// Intratemporal elasticity of substitution `epsilon_ces` between housing and non-housing (> 1, e.g. 1.25).
    pub intratemporal_substitution_elasticity: S,
    /// Coefficient of relative risk aversion `gamma` (e.g. 12.0).
    pub risk_aversion_gamma: S,
    /// Numeraire consumption growth volatility `sigma_c` (e.g. 0.016).
    pub consumption_growth_volatility: S,
    /// Expenditure share growth volatility `sigma_alpha` (e.g. 0.024).
    pub expenditure_share_volatility: S,
}

/// Output report for [`evaluate_piazzesi_schneider_tuzel_housing_composition_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PiazzesiSchneiderTuzelHousingSdfReport<S> {
    /// Composition-risk pricing kernel exponent `(gamma * epsilon - 1) / (epsilon - 1)`.
    pub composition_risk_sdf_exponent: S,
    /// Standard deviation of the kernel normalized to unit mean.
    pub housing_adjusted_sdf_volatility: S,
    /// Log expected stock return above the log risk-free rate (bps/yr).
    pub equilibrium_equity_risk_premium_bps: S,
    /// Housing expenditure-share predictability premium contribution (bps/yr).
    pub composition_risk_premium_bps: S,
}

/// [Piazzesi–Schneider–Tuzel, Eq. 9 and Table 1](https://web.stanford.edu/~piazzesi/housing.pdf#page=11).
/// Joint lognormal moment calculation using the full 1936–2001 sample
/// stock volatility 16.56% and correlations 0.54 (consumption/share),
/// 0.04 (stock/consumption), −0.17 (stock/share). The return premium
/// is minus the covariance with log M. Current shares enter only through
/// the supplied conditional volatilities.
#[inline]
pub fn evaluate_piazzesi_schneider_tuzel_housing_composition_sdf<S: Real>(
    cfg: &PiazzesiSchneiderTuzelHousingSdfConfig<S>,
) -> PiazzesiSchneiderTuzelHousingSdfReport<S> {
    let share = cfg.non_housing_expenditure_share;
    let eps = cfg.intratemporal_substitution_elasticity;
    let gamma = cfg.risk_aversion_gamma;
    let sc = cfg.consumption_growth_volatility;
    let sa = cfg.expenditure_share_volatility;
    if !([eps, gamma, sc, sa].iter().all(|x| x.val().is_finite())
        && share.val() > 0.
        && share.val() < 1.
        && gamma.val() > 0.
        && eps.val() > 0.
        && eps.val() != 1.
        && sc.val() >= 0.
        && sa.val() >= 0.)
    {
        return unavailable!(PiazzesiSchneiderTuzelHousingSdfReport {
            composition_risk_sdf_exponent,
            housing_adjusted_sdf_volatility,
            equilibrium_equity_risk_premium_bps,
            composition_risk_premium_bps,
        });
    }
    let exponent = gamma.mul_add(eps, -S::one()) / (eps - S::one());
    let c = gamma * sc;
    let a = exponent * sa;
    let sd = ql_math::correlated_difference_std_dev(c, a, S::from_f64(0.54));
    let consumption = c * (0.04 * 0.1656 * 1e4);
    let composition = a * (0.17 * 0.1656 * 1e4);
    PiazzesiSchneiderTuzelHousingSdfReport {
        composition_risk_sdf_exponent: exponent,
        housing_adjusted_sdf_volatility: lognormal_hj(sd),
        equilibrium_equity_risk_premium_bps: consumption + composition,
        composition_risk_premium_bps: composition,
    }
}

/// Input configuration for the Bekaert, Engstrom & Xing (2009) asset-pricing
/// model separating time-varying macroeconomic uncertainty from time-varying
/// external habit risk aversion.
///
/// Reference: Bekaert, G., Engstrom, E., & Xing, Y. (2009), "Risk, Uncertainty,
/// and Asset Prices," *Journal of Financial Economics* 91(1), 59-82.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BekaertEngstromXingUncertaintyConfig<S> {
    /// One-quarter conditional log consumption growth variance.
    pub macro_uncertainty_variance: S,
    /// Inverse surplus consumption ratio Q ≥ 1. The log state is q = ln Q.
    pub local_risk_aversion_q: S,
    /// Variance persistence affects future quarters and drops out for a one-quarter strip.
    pub uncertainty_persistence: S,
    /// Persistence of risk aversion $\rho_q \in (0, 1)$.
    pub risk_aversion_persistence: S,
    /// Dividend-consumption cash-flow leverage $\phi_{\text{div}} > 1$.
    pub dividend_leverage_phi: S,
}

/// Analytical report from [`evaluate_bekaert_engstrom_xing_uncertainty_risk_aversion_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BekaertEngstromXingUncertaintyReport<S> {
    /// Cash-flow contribution to the strip log premium (bps).
    pub uncertainty_equity_premium_bps: S,
    /// Preference contribution to the strip log premium (bps).
    pub risk_aversion_equity_premium_bps: S,
    /// Log price of next quarter’s dividend relative to the current dividend.
    pub equilibrium_log_price_dividend: S,
    /// Conditional standard deviation of the strip’s log return.
    pub conditional_equity_volatility: S,
}

/// [Bekaert–Engstrom–Xing (2009), Eqs. 5, 6, 10 and Table 2](https://business.columbia.edu/sites/default/files-efs/pubfiles/1944/risk_uncertianty_JFE_final.pdf#page=6).
/// A claim on next quarter’s dividend, conditional on the consumption
/// and dividend means in Table 2. Dividend news loads φ on consumption
/// news. Independent preference news affects the price, with no loading
/// on that dividend. This gives a one-quarter decomposition without
/// inferring the prices of later dividends from missing state inputs.
#[inline]
pub fn evaluate_bekaert_engstrom_xing_uncertainty_risk_aversion_sdf<S: Real>(
    cfg: &BekaertEngstromXingUncertaintyConfig<S>,
) -> BekaertEngstromXingUncertaintyReport<S> {
    let v = cfg.macro_uncertainty_variance;
    let level = cfg.local_risk_aversion_q;
    let phi = cfg.dividend_leverage_phi;
    let rho = cfg.risk_aversion_persistence;
    if !([v, level, phi].iter().all(|x| x.val().is_finite())
        && v.val() >= 0.
        && level.val() >= 1.
        && (0.0..=1.0).contains(&rho.val())
        && (0.0..=1.0).contains(&cfg.uncertainty_persistence.val()))
    {
        return unavailable!(BekaertEngstromXingUncertaintyReport {
            uncertainty_equity_premium_bps,
            risk_aversion_equity_premium_bps,
            equilibrium_log_price_dividend,
            conditional_equity_volatility,
        });
    }

    const GAMMA: f64 = 1.1576;
    const Q_C: f64 = -5.2211;
    const Q_Q: f64 = 0.1753;
    let q = level.ln();
    let mean_reversion = (S::one() - rho) * (S::one() - q);
    let mean = mean_reversion * GAMMA + (-0.0168 + 0.0039 - GAMMA * (0.0039 + 0.0047));
    let loading = phi - GAMMA * (1. - Q_C);
    let variance = loading * loading * v + q * (GAMMA * Q_Q).powi(2);
    let fundamental = phi * v * (GAMMA * 1e4);
    BekaertEngstromXingUncertaintyReport {
        uncertainty_equity_premium_bps: fundamental,
        risk_aversion_equity_premium_bps: fundamental * (-Q_C),
        equilibrium_log_price_dividend: mean + variance * 0.5,
        conditional_equity_volatility: if v.val() == 0. {
            S::zero()
        } else {
            phi.abs() * v.sqrt()
        },
    }
}

/// Input configuration for the Yogo (2006) nonseparable durable and nondurable
/// consumption-based asset pricing SDF model (`evaluate_yogo_nonseparable_durable_consumption_sdf`).
///
/// Reference: Yogo, M. (2006), "A consumption-based explanation of expected stock returns,"
/// *Journal of Finance* 61(2), 539–580.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct YogoNonseparableDurableConfig<S: Real> {
    /// Signed covariance of excess return with log nondurable growth (e.g., `0.0022`).
    pub nondurable_consumption_cov: S,
    /// Signed covariance with log growth in the durable-to-nondurable ratio (e.g., `0.0038`).
    pub durable_consumption_cov: S,
    /// Signed covariance with log wealth return (e.g., `0.028`).
    pub wealth_portfolio_cov: S,
    /// Relative risk aversion $\gamma > 1$ (e.g., `18.0`).
    pub risk_aversion_gamma: S,
    /// Elasticity of intratemporal substitution between durables and nondurables (e.g., `0.78`).
    pub durable_nondurable_complementarity: S,
}

/// Output report for [`evaluate_yogo_nonseparable_durable_consumption_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct YogoNonseparableDurableReport<S: Real> {
    /// Nondurable contribution $(b_1+b_2) \beta_{i,c}$ (annualized decimal).
    pub nondurable_consumption_premium: S,
    /// Relative durable contribution $b_2 \beta_{i,d}$ (annualized decimal).
    pub durable_nonseparability_premium: S,
    /// Epstein–Zin market wealth return premium contribution $b_3 \beta_{i,W}$ (annualized decimal).
    pub epstein_zin_wealth_premium: S,
    /// Total Yogo (2006) three-factor expected equity excess return (annualized decimal).
    pub total_durable_sdf_excess_return: S,
}

impl<S: Real> YogoNonseparableDurableConfig<S> {
    /// Yogo (2006), Eqs. 18–19, with explicit EIS and CES weight α.
    /// Covariances are signed, per year. The second input is covariance
    /// with Δlog(D/C), so substitute Δlog D = Δlog C + Δlog(D/C).
    /// Unit EIS has unidentified weights except for separable log utility.
    pub fn try_with_preferences(
        &self,
        eis: S,
        durable_share: S,
    ) -> Result<YogoNonseparableDurableReport<S>, ModelsError> {
        let gamma = self.risk_aversion_gamma;
        let elasticity = self.durable_nondurable_complementarity;
        let c = self.nondurable_consumption_cov;
        let d = self.durable_consumption_cov;
        let w = self.wealth_portfolio_cov;
        if !([eis, durable_share, gamma, elasticity, c, d, w]
            .iter()
            .all(Real::all_lanes_finite)
            && eis.val() > 0.
            && gamma.val() > 0.
            && elasticity.val() > 0.
            && (0.0..=1.0).contains(&durable_share.val())
            && (eis.val() != 1. || gamma.val() == 1.))
        {
            return Err(ModelsError::InvalidInput(
                "invalid durable-consumption preferences or covariances",
            ));
        }
        TapeScope::rollback_on_err(|| {
            let a = if eis.val() == 1. {
                S::one()
            } else {
                (S::one() - gamma) / (eis - S::one())
            };
            let b = a * durable_share * ((elasticity - eis) / elasticity);
            // Near unit EIS, rounding γ−a before summation loses common exposure.
            let unit = ScaledJetCoeff::from_f64(1.);
            let total = S::sum_products(&[
                (unit, [a, c]),
                (unit, [b, d]),
                (unit, [gamma, w]),
                (-unit, [a, w]),
            ]);
            let (cc, dd, ww) = (a * c, b * d, (gamma - a) * w);
            if ![cc, dd, ww, total].iter().all(Real::all_lanes_finite) {
                return Err(ModelsError::InvalidInput(
                    "nonfinite durable-consumption premium",
                ));
            }
            Ok(YogoNonseparableDurableReport {
                nondurable_consumption_premium: cc,
                durable_nonseparability_premium: dd,
                epstein_zin_wealth_premium: ww,
                total_durable_sdf_excess_return: total,
            })
        })
    }
}

/// [Yogo, Table II, panel A](https://rodneywhitecenter.wharton.upenn.edu/wp-content/uploads/2014/04/0506.pdf#page=53)
/// supplies EIS 0.024 and durable weight 0.827 for the size/value sample.
/// Use [explicit preferences](YogoNonseparableDurableConfig::try_with_preferences)
/// for another scenario. Invalid inputs give NaN fields.
#[inline]
pub fn evaluate_yogo_nonseparable_durable_consumption_sdf<S: Real>(
    cfg: &YogoNonseparableDurableConfig<S>,
) -> YogoNonseparableDurableReport<S> {
    cfg.try_with_preferences(S::from_f64(0.024), S::from_f64(0.827))
        .unwrap_or_else(|_| {
            unavailable!(YogoNonseparableDurableReport {
                nondurable_consumption_premium,
                durable_nonseparability_premium,
                epstein_zin_wealth_premium,
                total_durable_sdf_excess_return,
            })
        })
}

/// Configuration for the Abel (1990, *American Economic Review*, 80(2), 38–42)
/// "Catching Up with the Joneses" external multiplicative habit-formation asset pricing model
/// (`evaluate_abel_catching_up_with_the_joneses_habit_sdf`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AbelCatchingUpWithTheJonesesConfig<S> {
    /// Relative risk aversion parameter $\alpha > 1$ (e.g., 6.0).
    pub relative_risk_aversion_alpha: S,
    /// External benchmark habit weight $\gamma_{\text{habit}} \in \[0, 1\]$ (e.g., 0.85).
    pub external_habit_benchmark_gamma: S,
    /// Mean log consumption growth $\mu_c$ (e.g., 0.018).
    pub mean_consumption_growth: S,
    /// Consumption growth volatility $\sigma_c$ (e.g., 0.024).
    pub consumption_growth_volatility: S,
    /// Subjective time-discount factor $\beta \in (0, 1)$ (e.g., 0.985).
    pub subjective_discount_beta: S,
}

/// Output report for [`evaluate_abel_catching_up_with_the_joneses_habit_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AbelCatchingUpWithTheJonesesReport<S> {
    /// Expected equilibrium risk-free rate $\mathbb{E}\[r_f\]$ (bps).
    pub expected_risk_free_rate_bps: S,
    /// Volatility of the risk-free rate induced by lagged aggregate habit $\sigma(r_f)$ (bps).
    pub risk_free_rate_volatility_bps: S,
    /// Log premium `ln E[R] − ln Rf` on the consumption claim (bps).
    pub abel_habit_equity_premium_bps: S,
    /// Intertemporal habit wedge relative to standard CRRA risk-free rate (bps).
    pub catching_up_habit_rate_wedge_bps: S,
}

/// Abel (1990), Eqs. 14–18 with an external benchmark and iid
/// lognormal consumption growth G. Stock pays aggregate consumption
/// and its ex-dividend ratio is proportional to G raised to the lag
/// exponent a. The stock premium is NaN if the dividend stream diverges.
#[inline]
pub fn evaluate_abel_catching_up_with_the_joneses_habit_sdf<S: Real>(
    cfg: &AbelCatchingUpWithTheJonesesConfig<S>,
) -> AbelCatchingUpWithTheJonesesReport<S> {
    let alpha = cfg.relative_risk_aversion_alpha;
    let habit = cfg.external_habit_benchmark_gamma;
    let mu = cfg.mean_consumption_growth;
    let sigma = cfg.consumption_growth_volatility;
    let beta = cfg.subjective_discount_beta;
    if !([alpha, mu, sigma, beta].iter().all(|x| x.val().is_finite())
        && alpha.val() > 0.
        && (0.0..=1.0).contains(&habit.val())
        && sigma.val() >= 0.
        && beta.val() > 0.
        && beta.val() < 1.)
    {
        return unavailable!(AbelCatchingUpWithTheJonesesReport {
            expected_risk_free_rate_bps,
            risk_free_rate_volatility_bps,
            abel_habit_equity_premium_bps,
            catching_up_habit_rate_wedge_bps
        });
    }
    let a = habit * (alpha - S::one());
    let exponent = (S::one() - alpha) * (S::one() - habit);
    let base = alpha * sigma * sigma;
    let rho = -beta.ln();
    let rf = rho + (alpha - a) * mu - alpha * base * 0.5;
    // The discounted continuation weight is k = β E[G^(1+a−α)].
    let log_k = lucas_log_kernel(
        scaled_ln(ScaledJetCoeff::from_f64(beta.val())),
        mu,
        alpha - a,
        exponent * sigma,
    ) - (rho - rho.val());
    let erp = if log_k.val() < 0. {
        let extra = a * base;
        let uplift = if extra.val() > 0.5 {
            // ln((1−k) + k exp(extra)), factoring the larger term.
            let shift = (log_k.val() + extra.val()).max(0.);
            S::from_f64(shift)
                + ((log_k + extra - shift).exp() - log_k.exp_m1() * (-shift).exp()).ln()
        } else {
            (log_k.exp() * extra.exp_m1()).ln_1p()
        };
        base + uplift
    } else {
        S::from_f64(f64::NAN)
    };
    AbelCatchingUpWithTheJonesesReport {
        expected_risk_free_rate_bps: rf * 1e4,
        risk_free_rate_volatility_bps: a.abs() * sigma * 1e4,
        abel_habit_equity_premium_bps: erp * 1e4,
        catching_up_habit_rate_wedge_bps: a * mu * 1e4,
    }
}

/// Configuration for the Galí (1994, *Journal of Money, Credit and Banking*, 26(1), 1–8)
/// "Keeping Up with the Joneses" contemporaneous consumption externality and asset pricing model
/// (`evaluate_gali_keeping_up_with_the_joneses_consumption_externalities_sdf`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GaliKeepingUpWithTheJonesesConfig<S> {
    /// Individual relative risk aversion $\sigma_{\text{RRA}} > 1$ (e.g., 5.5).
    pub individual_risk_aversion_sigma: S,
    /// Contemporaneous consumption externality elasticity $\gamma_{\text{ext}} \in (-1, 1)$ (e.g., 0.45).
    pub consumption_externality_gamma: S,
    /// Mean aggregate consumption growth $\mu_c$ (e.g., 0.019).
    pub mean_consumption_growth: S,
    /// Aggregate consumption growth volatility $\sigma_c$ (e.g., 0.022).
    pub consumption_growth_volatility: S,
    /// Levered equity dividend claim volatility $\sigma_d$ (e.g., 0.14).
    pub equity_dividend_volatility: S,
}

/// Output report for [`evaluate_gali_keeping_up_with_the_joneses_consumption_externalities_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GaliKeepingUpWithTheJonesesReport<S> {
    /// Social effective relative risk aversion $\sigma_{\text{social}} = \sigma_{\text{RRA}} - \gamma_{\text{ext}}$.
    pub social_effective_risk_aversion: S,
    /// Equilibrium real risk-free rate $r_f$ (bps).
    pub equilibrium_risk_free_rate_bps: S,
    /// Galí externality-adjusted equity risk premium (bps).
    pub gali_externality_equity_premium_bps: S,
    /// Externality-induced risk-free rate compression wedge vs standard CRRA (bps).
    pub externality_risk_free_compression_bps: S,
}

/// Evaluates the Galí (1994) "Keeping Up with the Joneses" model with contemporaneous aggregate
/// consumption externalities $U(c_t, C_t) = \frac{1}{1-\sigma} c_t^{1-\sigma} C_t^{\gamma_{\text{ext}}}$,
/// where $\gamma_{\text{ext}}$ is the full exponent $\alpha\gamma$ in Galí Eq. (3).
/// The lognormal illustration fixes time preference at 1.5% and
/// consumption-dividend correlation at 0.75.
#[inline]
pub fn evaluate_gali_keeping_up_with_the_joneses_consumption_externalities_sdf<S: Real>(
    cfg: &GaliKeepingUpWithTheJonesesConfig<S>,
) -> GaliKeepingUpWithTheJonesesReport<S> {
    let sig_rra = cfg.individual_risk_aversion_sigma.max_val(S::one());
    let gam_ext = cfg
        .consumption_externality_gamma
        .max_val(-S::one())
        .min_val(S::one());
    let mu_c = cfg.mean_consumption_growth;
    let sig_c = cfg.consumption_growth_volatility.max_val(S::zero());
    let sig_d = cfg.equity_dividend_volatility.max_val(S::zero());

    let sig_soc = sig_rra - gam_ext;
    let rho_time = S::from_f64(0.015);

    let half_sig_c2 = S::from_f64(0.5) * sig_c * sig_c;
    let rf_gali = rho_time + sig_soc * mu_c - half_sig_c2 * sig_soc * sig_soc;
    let rf_bps = S::from_f64(10_000.0) * rf_gali;
    let comp_bps = gam_ext * (mu_c - half_sig_c2 * (sig_rra + sig_soc)) * 10_000.;

    let rho_cd = S::from_f64(0.75);
    let erp_bps = S::from_f64(10_000.0) * sig_soc * rho_cd * sig_c * sig_d;

    GaliKeepingUpWithTheJonesesReport {
        social_effective_risk_aversion: sig_soc,
        equilibrium_risk_free_rate_bps: rf_bps,
        gali_externality_equity_premium_bps: erp_bps,
        externality_risk_free_compression_bps: comp_bps,
    }
}

/// Configuration for the Backus, Routledge & Zin (2004, *NBER Macroeconomics Annual*, 19, 319–390)
/// smooth ambiguity / recursive exotic preferences and market price of risk SDF model
/// (`evaluate_backus_routledge_zin_exotic_preferences_ambiguity_sdf`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BackusRoutledgeZinExoticPreferencesConfig<S> {
    /// Standard risk aversion parameter $\alpha_{\text{risk}} > 0$ (e.g., 4.0).
    pub risk_aversion_alpha: S,
    /// Knightian model-uncertainty / ambiguity aversion $\theta_{\text{amb}} \ge \alpha_{\text{risk}}$ (e.g., 16.0).
    pub ambiguity_aversion_theta: S,
    /// Known i.i.d. consumption shock volatility $\sigma_c$ (e.g., 0.020).
    pub known_consumption_shock_vol: S,
    /// Ambiguous growth-state volatility $\sigma_z$ (e.g., 0.015).
    pub ambiguous_state_volatility: S,
    /// Reciprocal of Elasticity of Intertemporal Substitution $\rho_{\text{EIS}} = 1 / \psi$ (e.g., 0.75).
    pub inverse_eis_rho: S,
}

/// Output report for [`evaluate_backus_routledge_zin_exotic_preferences_ambiguity_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BackusRoutledgeZinExoticPreferencesReport<S> {
    /// Hansen–Jagannathan maximum arithmetic Sharpe ratio.
    pub pricing_kernel_entropy_sharpe_bound: S,
    /// Log premium when the consumer prices both shocks at ordinary risk aversion (bps).
    pub risk_aversion_premium_bps: S,
    /// Knightian ambiguity-aversion premium component (bps).
    pub ambiguity_aversion_premium_bps: S,
    /// Total log premium on one period of consumption growth (bps).
    pub total_exotic_preference_equity_premium_bps: S,
}

/// One-period smooth-ambiguity illustration. Log consumption growth
/// has two independent Gaussian components, within-model ε and uncertain
/// mean z. Take the power certainty equivalent with curvature α over ε,
/// then curvature θ over z. The centered log marginal utility is
/// −αε−θz. Intertemporal substitution drops out for this single claim.
/// The decomposition prices both shocks first with θ = α.
pub fn evaluate_backus_routledge_zin_exotic_preferences_sdf_inner<S: Real>(
    cfg: &BackusRoutledgeZinExoticPreferencesConfig<S>,
) -> BackusRoutledgeZinExoticPreferencesReport<S> {
    let alpha = cfg.risk_aversion_alpha;
    let theta = cfg.ambiguity_aversion_theta;
    let sc = cfg.known_consumption_shock_vol;
    let sz = cfg.ambiguous_state_volatility;
    if !([alpha, theta, sc, sz, cfg.inverse_eis_rho]
        .iter()
        .all(|x| x.val().is_finite())
        && alpha.val() > 0.
        && theta.val() >= alpha.val()
        && sc.val() >= 0.
        && sz.val() >= 0.
        && cfg.inverse_eis_rho.val() > 0.)
    {
        return unavailable!(BackusRoutledgeZinExoticPreferencesReport {
            pricing_kernel_entropy_sharpe_bound,
            risk_aversion_premium_bps,
            ambiguity_aversion_premium_bps,
            total_exotic_preference_equity_premium_bps
        });
    }
    let sd = ql_math::scaled_math::hypot(alpha * sc, theta * sz);
    let risk = alpha * (sc * sc + sz * sz) * 1e4;
    let ambiguity = (theta - alpha) * sz * sz * 1e4;
    BackusRoutledgeZinExoticPreferencesReport {
        pricing_kernel_entropy_sharpe_bound: lognormal_hj(sd),
        risk_aversion_premium_bps: risk,
        ambiguity_aversion_premium_bps: ambiguity,
        total_exotic_preference_equity_premium_bps: risk + ambiguity,
    }
}

/// Evaluates the Backus, Routledge & Zin (2004) exotic-preferences and ambiguity-aversion SDF model.
#[inline]
pub fn evaluate_backus_routledge_zin_exotic_preferences_ambiguity_sdf<S: Real>(
    cfg: &BackusRoutledgeZinExoticPreferencesConfig<S>,
) -> BackusRoutledgeZinExoticPreferencesReport<S> {
    evaluate_backus_routledge_zin_exotic_preferences_sdf_inner(cfg)
}

/// Input specification for [`evaluate_weil_kreps_porteus_nonexpected_utility_risk_free_puzzle_sdf`].
///
/// Reference: Weil, P. (1989), "The Equity Premium Puzzle and the Risk-Free Rate Puzzle",
/// *Journal of Monetary Economics*, 24(3), 401–421.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WeilKrepsPorteusPuzzleSdfSpec<S: Real> {
    /// Coefficient of relative risk aversion $\gamma > 1$.
    pub relative_risk_aversion_gamma: S,
    /// Elasticity of intertemporal substitution $\psi > 0$ (disentangled from $1/\gamma$).
    pub intertemporal_substitution_psi: S,
    /// Subjective time discount rate $\rho > 0$.
    pub time_discount_rate_rho: S,
    /// Expected log consumption growth $\mu_c$.
    pub consumption_growth_mean: S,
    /// Aggregate consumption growth volatility $\sigma_c > 0$.
    pub consumption_growth_volatility: S,
}

/// Output metrics for [`evaluate_weil_kreps_porteus_nonexpected_utility_risk_free_puzzle_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WeilKrepsPorteusPuzzleSdfMetrics<S: Real> {
    /// Equilibrium real risk-free rate $r_f^{\text{Weil}}$ under Kreps–Porteus preferences.
    pub weil_equilibrium_risk_free_rate: S,
    /// Counterfactual time-additive CRRA risk-free rate $r_f^{\text{CRRA}}$ (exhibiting the risk-free rate puzzle).
    pub crra_counterfactual_risk_free_rate: S,
    /// Risk-free rate puzzle relief $r_f^{\text{CRRA}} - r_f^{\text{Weil}}$.
    pub risk_free_rate_puzzle_relief: S,
    /// Log premium `ln E[R] − ln Rf` on the consumption claim.
    pub weil_equity_risk_premium: S,
}

/// Weil (1989), iid lognormal endowment specialization. Growth is
/// the mean of log consumption growth. The premium is `ln E[R] − ln Rf`.
/// See also [Asset Prices and Risk Aversion, Eqs. 12–13](https://arxiv.org/pdf/1403.0851#page=4).
#[inline]
pub fn evaluate_weil_kreps_porteus_nonexpected_utility_risk_free_puzzle_sdf<S: Real>(
    spec: &WeilKrepsPorteusPuzzleSdfSpec<S>,
) -> WeilKrepsPorteusPuzzleSdfMetrics<S> {
    let gamma = spec.relative_risk_aversion_gamma;
    let psi = spec.intertemporal_substitution_psi;
    let rho = spec.time_discount_rate_rho;
    let mu = spec.consumption_growth_mean;
    let sigma = spec.consumption_growth_volatility;
    if !([gamma, psi, rho, mu, sigma]
        .iter()
        .all(|x| x.val().is_finite())
        && gamma.val() > 0.
        && psi.val() > 0.
        && rho.val() > 0.
        && sigma.val() >= 0.)
    {
        return unavailable!(WeilKrepsPorteusPuzzleSdfMetrics {
            weil_equilibrium_risk_free_rate,
            crra_counterfactual_risk_free_rate,
            risk_free_rate_puzzle_relief,
            weil_equity_risk_premium
        });
    }
    let u = S::one() / psi;
    let certainty_growth = mu - (gamma - S::one()) * sigma * sigma * 0.5;
    WeilKrepsPorteusPuzzleSdfMetrics {
        weil_equilibrium_risk_free_rate: iid_log_rate(rho, gamma, u, mu, sigma),
        crra_counterfactual_risk_free_rate: iid_log_rate(rho, gamma, gamma, mu, sigma),
        risk_free_rate_puzzle_relief: (gamma - u) * certainty_growth,
        weil_equity_risk_premium: gamma * sigma * sigma,
    }
}

/// Input specification for [`evaluate_constantinides_internal_habit_persistence_equity_puzzle_sdf`].
///
/// Reference: Constantinides, G. M. (1990), "Habit Formation: A Resolution of the
/// Equity Premium Puzzle", *Journal of Political Economy*, 98(3), 519–543.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConstantinidesInternalHabitSdfSpec<S: Real> {
    /// Utility curvature over surplus consumption $\gamma_{\text{util}} > 0$.
    pub utility_curvature_gamma: S,
    /// Current habit-to-consumption ratio in `[0, 1)`.
    pub habit_to_consumption_ratio: S,
    /// Internal habit persistence decay rate $a_{\text{habit}} > 0$.
    pub habit_decay_rate_a: S,
    /// Habit formation scaling parameter $b_{\text{habit}} > 0$.
    pub habit_formation_parameter_b: S,
    /// Local annual volatility of consumption growth.
    pub consumption_growth_volatility: S,
}

/// Output metrics for [`evaluate_constantinides_internal_habit_persistence_equity_puzzle_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConstantinidesInternalHabitSdfMetrics<S: Real> {
    /// Relative risk aversion of indirect utility over wealth.
    pub effective_relative_risk_aversion: S,
    /// Premium on the stock with the stated equity volatility.
    pub internal_habit_equity_risk_premium: S,
    /// Real short rate used by the investor.
    pub equilibrium_real_risk_free_rate: S,
    /// Ratio of consumption growth volatility to invested wealth volatility.
    pub consumption_smoothing_dampening_ratio: S,
}

// Constantinides (1990), Eqs. 12–17, 28–29. With z = habit / consumption
// and d = mσ, consumption SD is (1−z)d. The ratio to wealth SD is A+B d².
// Conditioning on z cancels b from h/(r+a−b), but still requires r+a>b.
fn habit_coefficients<S: Real>(gamma: S, z: S, decay: S, rho: S, r: S) -> (S, S) {
    let extra = gamma - S::one();
    let share = z / (r + decay);
    (
        (S::one() - z) + share * (rho + extra * r) / gamma,
        share * extra * 0.5,
    )
}

impl<S: Real> ConstantinidesInternalHabitSdfSpec<S> {
    /// Solve the conditional consumption problem at a supplied annual
    /// short rate, preference rate and stock volatility. The stock is
    /// the risky technology (unity loading). Eq. 11 requires 0 ≤ m ≤ 1.
    pub fn try_with_market(
        &self,
        r: S,
        rho: S,
        stock_vol: S,
    ) -> Result<ConstantinidesInternalHabitSdfMetrics<S>, ModelsError> {
        let gamma = self.utility_curvature_gamma;
        let z = self.habit_to_consumption_ratio;
        let a = self.habit_decay_rate_a;
        let b = self.habit_formation_parameter_b;
        let sc = self.consumption_growth_volatility;
        if !([gamma, z, a, b, sc, r, rho, stock_vol]
            .iter()
            .all(Real::all_lanes_finite)
            && gamma.val() > 0.
            && (0.0..1.0).contains(&z.val())
            && a.val() >= 0.
            && b.val() >= 0.
            && sc.val() >= 0.
            && stock_vol.val() > 0.
            && r.val() + a.val() > b.val()
            && rho.val() > 0.)
        {
            return Err(ModelsError::InvalidInput(
                "invalid internal-habit or technology inputs",
            ));
        }
        TapeScope::rollback_on_err(|| {
            let surplus = S::one() - z;
            let d = sc / surplus;
            let (intercept, slope) = habit_coefficients(gamma, z, a, rho, r);
            let smooth = intercept + slope * d * d;
            let rra = gamma * smooth / surplus;
            let premium = gamma * d * stock_vol;
            if d.val() > stock_vol.val()
                || ![smooth, rra, premium].iter().all(Real::all_lanes_finite)
                || (rho + (gamma - S::one()) * (r + gamma * d * d * 0.5)).val() <= 0.
            {
                return Err(ModelsError::InvalidInput(
                    "infeasible internal-habit policy",
                ));
            }
            Ok(ConstantinidesInternalHabitSdfMetrics {
                effective_relative_risk_aversion: rra,
                internal_habit_equity_risk_premium: premium,
                equilibrium_real_risk_free_rate: r,
                consumption_smoothing_dampening_ratio: smooth,
            })
        })
    }
}

/// [Constantinides, Table 1](https://static.stevereads.com/papers_to_read/habit_formation_equity_premium.pdf#page=15)
/// supplies a 1% short rate, 3.7% preference rate and 16.5% stock volatility.
/// Invalid or infeasible inputs give NaN fields. Supply
/// [market inputs](ConstantinidesInternalHabitSdfSpec::try_with_market)
/// explicitly for another calibration.
#[inline]
pub fn evaluate_constantinides_internal_habit_persistence_equity_puzzle_sdf<S: Real>(
    spec: &ConstantinidesInternalHabitSdfSpec<S>,
) -> ConstantinidesInternalHabitSdfMetrics<S> {
    spec.try_with_market(S::from_f64(0.01), S::from_f64(0.037), S::from_f64(0.165))
        .unwrap_or_else(|_| {
            unavailable!(ConstantinidesInternalHabitSdfMetrics {
                effective_relative_risk_aversion,
                internal_habit_equity_risk_premium,
                equilibrium_real_risk_free_rate,
                consumption_smoothing_dampening_ratio,
            })
        })
}

/// Input specification for the Hansen, Sargent & Tallarini (1999) robust permanent-income and
/// multiplier-preference asset pricing model
/// (`evaluate_hansen_sargent_tallarini_robust_permanent_income_pricing_sdf`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HansenSargentTallariniRobustPricingSdfSpec<S: Real> {
    /// Baseline rational-expectations consumption growth volatility ($\sigma_c > 0$).
    pub consumption_growth_volatility: S,
    /// Baseline risk aversion without model uncertainty ($\gamma_0 > 0$).
    pub baseline_risk_aversion: S,
    /// Robustness multiplier penalty inverse ($\sigma_{\text{robust}} = 1/\theta > 0$).
    pub robustness_sensitivity_inverse_theta: S,
    /// Subjective time discount rate ($\rho > 0$).
    pub subjective_discount_rate: S,
    /// Sample length in years for detection-error probability ($T_{\text{sample}} > 0$).
    pub detection_sample_years: S,
}

/// Output metrics for [`evaluate_hansen_sargent_tallarini_robust_permanent_income_pricing_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HansenSargentTallariniRobustPricingSdfMetrics<S: Real> {
    /// Worst-case misspecification drift distortion ($w^* = -\sigma_{\text{robust}} \sigma_c$).
    pub worst_case_drift_distortion: S,
    /// Instantaneous price of Brownian risk including model distortion.
    pub robust_market_price_of_risk: S,
    /// Detection-error probability $p(\theta) = \Phi(-|w^*|\sqrt{T_{\text{sample}}} / 2)$ for distinguishing models.
    pub detection_error_probability: S,
    /// Short rate, or NaN without the mean log consumption drift.
    pub robust_real_risk_free_rate: S,
}

impl<S: Real> HansenSargentTallariniRobustPricingSdfSpec<S> {
    /// Annual log consumption drift identifies the short rate. With
    /// Brownian distortion w, the likelihood ratio contributes
    /// w dW − w² dt/2 to log M, leaving γσw in the short rate.
    pub fn try_with_mean_log_growth(
        &self,
        growth: S,
    ) -> Result<HansenSargentTallariniRobustPricingSdfMetrics<S>, ModelsError> {
        if ![
            growth,
            self.consumption_growth_volatility,
            self.baseline_risk_aversion,
            self.robustness_sensitivity_inverse_theta,
            self.subjective_discount_rate,
            self.detection_sample_years,
        ]
        .iter()
        .all(Real::all_lanes_finite)
        {
            return Err(ModelsError::InvalidInput("nonfinite robust-pricing input"));
        }
        TapeScope::rollback_on_err(|| {
            let mut out =
                evaluate_hansen_sargent_tallarini_robust_permanent_income_pricing_sdf(self);
            let gamma = self.baseline_risk_aversion;
            let c = gamma * self.consumption_growth_volatility;
            out.robust_real_risk_free_rate = self.subjective_discount_rate
                + gamma * growth
                + c * (out.worst_case_drift_distortion - c * 0.5);
            if [
                out.worst_case_drift_distortion,
                out.robust_market_price_of_risk,
                out.detection_error_probability,
                out.robust_real_risk_free_rate,
            ]
            .iter()
            .all(Real::all_lanes_finite)
            {
                Ok(out)
            } else {
                Err(ModelsError::InvalidInput(
                    "invalid robust-pricing parameters or results",
                ))
            }
        })
    }
}

/// Scalar Gaussian drift experiment in the spirit of Hansen, Sargent
/// and Tallarini (1999). The sample length affects only the equal-prior
/// detection error between the reference and distorted Brownian laws.
/// The short rate needs [mean log growth](HansenSargentTallariniRobustPricingSdfSpec::try_with_mean_log_growth).
#[inline]
pub fn evaluate_hansen_sargent_tallarini_robust_permanent_income_pricing_sdf<S: Real>(
    spec: &HansenSargentTallariniRobustPricingSdfSpec<S>,
) -> HansenSargentTallariniRobustPricingSdfMetrics<S> {
    let sigma = spec.consumption_growth_volatility;
    let gamma = spec.baseline_risk_aversion;
    let inv_theta = spec.robustness_sensitivity_inverse_theta;
    let t = spec.detection_sample_years;
    if !([sigma, gamma, inv_theta, t, spec.subjective_discount_rate]
        .iter()
        .all(|x| x.val().is_finite())
        && sigma.val() >= 0.
        && gamma.val() >= 0.
        && inv_theta.val() >= 0.
        && spec.subjective_discount_rate.val() > 0.
        && t.val() >= 0.)
    {
        return unavailable!(HansenSargentTallariniRobustPricingSdfMetrics {
            worst_case_drift_distortion,
            robust_market_price_of_risk,
            detection_error_probability,
            robust_real_risk_free_rate,
        });
    }
    let w = -inv_theta * sigma;
    HansenSargentTallariniRobustPricingSdfMetrics {
        worst_case_drift_distortion: w,
        robust_market_price_of_risk: gamma * sigma - w,
        detection_error_probability: if t.val() == 0. {
            S::from_f64(0.5)
        } else {
            (w * t.sqrt() * 0.5).norm_cdf()
        },
        robust_real_risk_free_rate: S::from_f64(f64::NAN),
    }
}

/// Input specification for the Sundaresan (1989) intertemporal internal habit formation and
/// consumption smoothness asset pricing model
/// (`evaluate_sundaresan_intertemporal_habit_formation_consumption_smoothness_sdf`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SundaresanIntertemporalHabitSmoothnessSdfSpec<S: Real> {
    /// Wealth / portfolio return volatility ($\sigma_W > 0$).
    pub wealth_return_volatility: S,
    /// Current habit-to-consumption ratio in `[0, 1)`.
    pub habit_to_consumption_ratio: S,
    /// Utility curvature parameter ($\gamma > 0$).
    pub utility_curvature_gamma: S,
    /// Habit exponentially weighted memory decay speed ($\alpha_h > 0$).
    pub habit_memory_decay_speed: S,
    /// Subjective time preference rate ($\rho > 0$).
    pub subjective_discount_rate: S,
}

/// Output metrics for [`evaluate_sundaresan_intertemporal_habit_formation_consumption_smoothness_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SundaresanIntertemporalHabitSmoothnessSdfMetrics<S: Real> {
    /// Local volatility of optimal consumption growth.
    pub smoothed_consumption_volatility: S,
    /// Consumption-to-wealth volatility ratio, extended by continuity at zero risk.
    pub consumption_to_wealth_smoothness_ratio: S,
    /// Effective relative risk aversion over wealth.
    pub effective_wealth_risk_aversion: S,
    /// Annual premium in percent for the aggregate wealth portfolio.
    pub habit_equity_premium_pct: S,
}

impl<S: Real> SundaresanIntertemporalHabitSmoothnessSdfSpec<S> {
    /// Partial-equilibrium power utility, with common habit decay and
    /// formation speed. Use the root continuous at zero risk. A double
    /// root has singular sensitivities and is outside this calculation.
    pub fn try_with_real_rate(
        &self,
        r: S,
    ) -> Result<SundaresanIntertemporalHabitSmoothnessSdfMetrics<S>, ModelsError> {
        let sw = self.wealth_return_volatility;
        let z = self.habit_to_consumption_ratio;
        let gamma = self.utility_curvature_gamma;
        let a = self.habit_memory_decay_speed;
        let rho = self.subjective_discount_rate;
        if !([sw, z, gamma, a, rho, r].iter().all(Real::all_lanes_finite)
            && sw.val() >= 0.
            && (0.0..1.0).contains(&z.val())
            && gamma.val() > 0.
            && a.val() >= 0.
            && r.val() > 0.
            && rho.val() > 0.)
        {
            return Err(ModelsError::InvalidInput("invalid wealth or habit inputs"));
        }
        TapeScope::rollback_on_err(|| {
            let (intercept, slope) = habit_coefficients(gamma, z, a, rho, r);
            let surplus = S::one() - z;
            // Substitute d = σ_W × smooth / (1−z) into smooth = A+B d².
            let scale = sw / surplus;
            let discriminant = (-intercept * 4.).mul_add(slope * scale * scale, S::one());
            if !discriminant.all_lanes_finite() || discriminant.val() <= 0. {
                return Err(ModelsError::InvalidInput(
                    "no regular habit smoothing solution",
                ));
            }
            let smooth = intercept * 2. / (S::one() + discriminant.sqrt());
            let sc = sw * smooth;
            let d = sc / surplus;
            let rra = gamma * smooth / surplus;
            let premium = rra * sw * sw * 100.;
            if ![smooth, sc, rra, premium]
                .iter()
                .all(Real::all_lanes_finite)
                || (rho + (gamma - S::one()) * (r + gamma * d * d * 0.5)).val() <= 0.
            {
                return Err(ModelsError::InvalidInput(
                    "infeasible household wealth policy",
                ));
            }
            Ok(SundaresanIntertemporalHabitSmoothnessSdfMetrics {
                smoothed_consumption_volatility: sc,
                consumption_to_wealth_smoothness_ratio: smooth,
                effective_wealth_risk_aversion: rra,
                habit_equity_premium_pct: premium,
            })
        })
    }
}

/// Sundaresan (1989), partial-equilibrium case a=b in [Constantinides,
/// Theorem 1](https://static.stevereads.com/papers_to_read/habit_formation_equity_premium.pdf#page=8).
/// Use the same 1% annual short rate as the consumption-volatility report.
/// Invalid inputs or an infeasible policy give NaN fields.
#[inline]
pub fn evaluate_sundaresan_intertemporal_habit_formation_consumption_smoothness_sdf<S: Real>(
    spec: &SundaresanIntertemporalHabitSmoothnessSdfSpec<S>,
) -> SundaresanIntertemporalHabitSmoothnessSdfMetrics<S> {
    spec.try_with_real_rate(S::from_f64(0.01))
        .unwrap_or_else(|_| {
            unavailable!(SundaresanIntertemporalHabitSmoothnessSdfMetrics {
                smoothed_consumption_volatility,
                consumption_to_wealth_smoothness_ratio,
                effective_wealth_risk_aversion,
                habit_equity_premium_pct,
            })
        })
}

/// Continuous-time consumption CAPM with constant relative risk aversion.
/// Inputs are annualized. The quoted short rate fixes the mean discount
/// factor, so changing mean log consumption growth alone reprices no risk.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MertonConsumptionCapmSpec<S: Real = f64> {
    /// Annual drift of log consumption.
    pub consumption_growth: S,
    pub consumption_volatility: S,
    /// Covariance rate between log consumption and market returns.
    pub covariance_with_market: S,
    pub relative_risk_aversion: S,
    /// Continuously compounded rate.
    pub risk_free_rate: S,
    /// Years to the discount date.
    pub horizon: S,
}

impl<S: Real> MertonConsumptionCapmSpec<S> {
    pub fn validate(&self) -> Result<(), &'static str> {
        let values = [
            self.consumption_growth,
            self.consumption_volatility,
            self.covariance_with_market,
            self.relative_risk_aversion,
            self.risk_free_rate,
            self.horizon,
        ];
        if values.iter().any(|x| !x.all_lanes_finite()) {
            return Err("non-finite parameter");
        }
        if self.horizon.val() <= 0. {
            return Err("horizon must be positive");
        }
        if self.consumption_volatility.val() < 0. {
            return Err("consumption volatility must be non-negative");
        }
        if self.consumption_volatility.val() == 0. && self.covariance_with_market.val() != 0. {
            return Err("deterministic consumption requires zero covariance");
        }
        if self.relative_risk_aversion.val() < 0. {
            return Err("risk aversion must be non-negative");
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MertonConsumptionCapmMetrics<S: Real = f64> {
    /// Expected excess return per year.
    pub equity_premium: S,
    /// Signed diffusion coefficient of dM/M on the consumption shock.
    pub stochastic_discount_factor_loading: S,
    /// Sharpe ratio of the market's projection on the consumption shock.
    /// Zero for zero exposure. A full market Sharpe ratio needs total volatility.
    pub sharpe_ratio: S,
    /// Expected M(T)/M(0).
    pub terminal_discount_factor: S,
}

/// [Breeden (1979), equation 17′](https://breesefine7110.tulane.edu/wp-content/uploads/sites/16/2015/10/Breeden-Consumption-CAPM.pdf#page=11).
/// Under CRRA, dM/M = −r dt − γ σ_c dW. The price of risk applies
/// to the market's exposure to this same Brownian shock.
#[inline]
pub fn evaluate_merton_consumption_capm_equity_premium<S: Real>(
    spec: &MertonConsumptionCapmSpec<S>,
) -> MertonConsumptionCapmMetrics<S> {
    let gamma = spec.relative_risk_aversion;
    let cov = spec.covariance_with_market;
    let price_of_risk = gamma * spec.consumption_volatility;
    MertonConsumptionCapmMetrics {
        equity_premium: gamma * cov,
        stochastic_discount_factor_loading: -price_of_risk,
        sharpe_ratio: if cov.val() == 0. {
            S::zero()
        } else {
            price_of_risk * cov.val().signum()
        },
        terminal_discount_factor: (-spec.risk_free_rate * spec.horizon).exp(),
    }
}
