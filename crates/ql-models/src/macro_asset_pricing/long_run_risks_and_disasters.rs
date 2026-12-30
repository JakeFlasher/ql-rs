//! Long-run risks (LRR), time-varying rare macro disasters and resilience,
//! macro volatility, regime learning, Markov switching, and policy/fiscal uncertainty SDFs.

use super::consumption_habit_and_preferences::lucas_log_kernel;
use crate::ModelsError;
use crate::equity_valuation::positive_or;
use ql_ad::{Real, ScaledJetCoeff, TapeScope};
use ql_math::{
    norm_cdf,
    ou_moments::log_ratio,
    quadrature::gauss_legendre,
    scaled_math::{mul_ratio, scaled_exp, scaled_ln},
};

// Cochrane (2005) & Bansal–Yaron (2004) Long-Run Risks (`LRR`) Epstein–Zin Recursive Utility SDF,
// Persistent Growth A_1 & Stochastic Volatility A_2 Equity Premium Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BansalYaronLongRunRisksSpec<T: Real = f64> {
    pub relative_risk_aversion_gamma: T,
    pub elasticity_intertemporal_sub_psi: T,
    pub campbell_shiller_kappa1: T,
    pub growth_persistence_rho_x: T,
    pub volatility_persistence_nu_sigma: T,
    pub growth_shock_scale_phi_e: T,
    pub baseline_consumption_vol_sigma: T,
    pub vol_of_vol_sigma_w: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BansalYaronLongRunRisksReport<T: Real = f64> {
    /// The preference parameter itself is singular at unit elasticity.
    pub epstein_zin_theta: T,
    pub wealth_growth_loading_a1: T,
    pub wealth_volatility_loading_a2: T,
    pub market_price_of_short_run_risk_lambda_m: T,
    pub market_price_of_long_run_growth_risk_lambda_e: T,
    /// Price of a unit-normal variance innovation, including `sigma_w`.
    pub market_price_of_volatility_risk_lambda_w: T,
    /// Negative covariance of the log SDF and log wealth return per input period.
    pub total_consumption_claim_risk_premium: T,
}

struct LongRunRisk<T> {
    one_minus_inv_psi: T,
    a1: T,
    a2: T,
    lambda_e: T,
    lambda_w: T,
    premium: T,
}

// One common Campbell–Shiller coefficient. Both claims have unit loading on
// the consumption innovation. The leverage changes expected-growth exposure.
fn long_run_risk<T: Real>(s: &BansalYaronLongRunRisksSpec<T>, leverage: T) -> LongRunRisk<T> {
    let gamma = s.relative_risk_aversion_gamma;
    let inv_psi = T::one() / positive_or(s.elasticity_intertemporal_sub_psi, 0.1);
    let k = s.campbell_shiller_kappa1;
    let dx = (-k).mul_add(s.growth_persistence_rho_x, T::one());
    let dv = (-k).mul_add(s.volatility_persistence_nu_sigma, T::one());
    let u = T::one() - inv_psi;
    let q = k * s.growth_shock_scale_phi_e / dx;
    let q2 = q * q;
    let scale = (T::one() + q2) * 0.5 / dv;
    let a1 = u / dx;
    let a2 = (T::one() - gamma) * u * scale;
    let lambda_e = (gamma - inv_psi) * q;
    let lambda_w = (gamma - inv_psi) * (T::one() - gamma) * scale * k * s.vol_of_vol_sigma_w;

    // Bansal–Yaron A19 with common shocks has H_m = (1−gamma)² +
    // (beta_e−lambda_e)². Subtract the wealth Euler equation before
    // solving for A2,m to cancel theta and recover A2 at leverage one.
    let extra = leverage - T::one();
    let a2_m = a2 + q2 * extra * (extra + (T::one() - gamma) * 2.) * 0.5 / dv;
    let beta_e = q * (leverage - inv_psi);
    let beta_w = k * a2_m * s.vol_of_vol_sigma_w;
    let variance = s.baseline_consumption_vol_sigma * s.baseline_consumption_vol_sigma;
    let premium = (gamma + lambda_e * beta_e) * variance + lambda_w * beta_w;
    LongRunRisk {
        one_minus_inv_psi: u,
        a1,
        a2,
        lambda_e,
        lambda_w,
        premium,
    }
}

pub fn evaluate_bansal_yaron_long_run_risks_sdf<T: Real>(
    spec: &BansalYaronLongRunRisksSpec<T>,
) -> BansalYaronLongRunRisksReport<T> {
    let gamma = spec.relative_risk_aversion_gamma;
    let risk = long_run_risk(spec, T::one());
    BansalYaronLongRunRisksReport {
        epstein_zin_theta: (T::one() - gamma) / risk.one_minus_inv_psi,
        wealth_growth_loading_a1: risk.a1,
        wealth_volatility_loading_a2: risk.a2,
        market_price_of_short_run_risk_lambda_m: gamma,
        market_price_of_long_run_growth_risk_lambda_e: risk.lambda_e,
        market_price_of_volatility_risk_lambda_w: risk.lambda_w,
        total_consumption_claim_risk_premium: risk.premium,
    }
}

// Gabaix (2012) & Barro (2006) Time-Varying Rare Disaster Resilience (`Linearity-Generating`
// Process), Equity Risk Premium & Disaster Put Skew Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GabaixRareDisasterResilienceSpec<T: Real = f64> {
    pub disaster_probability_p: T,
    pub consumption_recovery_in_disaster_b: T,
    pub dividend_recovery_in_disaster_f: T,
    pub crra_risk_aversion_gamma: T,
    pub time_preference_rate_rho: T,
    pub normal_growth_rate_g: T,
    /// Supplied deviation of current resilience from its baseline.
    pub resilience_deviation_h_hat: T,
    pub resilience_mean_reversion_phi_h: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GabaixRareDisasterResilienceReport<T: Real = f64> {
    pub baseline_equity_resilience_h_star: T,
    pub effective_equity_discount_rate_delta_d: T,
    pub linearity_generating_price_dividend_ratio: T,
    pub disaster_depressed_risk_free_rate: T,
    /// Expected excess return conditional on no disaster (Gabaix, Proposition 1).
    pub conditional_equity_risk_premium: T,
    pub risk_neutral_disaster_intensity: T,
    pub disaster_jump_variance_skew_premium: T,
}

/// The no-diffusion specialization of the Gabaix model. A supplied resilience
/// deviation raises the price and reduces the no-disaster premium one for one.
/// The discount spread remains signed. See
/// [the variable model](evaluate_gabaix_variable_rare_disaster_resilience_equity_puzzle)
/// for the price domain.
pub fn evaluate_gabaix_rare_disaster_resilience<T: Real>(
    spec: &GabaixRareDisasterResilienceSpec<T>,
) -> GabaixRareDisasterResilienceReport<T> {
    let (report, _) = gabaix_resilience(
        &GabaixVariableRareDisasterSpec {
            risk_aversion_gamma: spec.crra_risk_aversion_gamma,
            time_preference_rho: spec.time_preference_rate_rho,
            normal_consumption_growth_gc: spec.normal_growth_rate_g,
            consumption_volatility_sigma_c: T::zero(),
            current_disaster_probability_pt: spec.disaster_probability_p,
            baseline_disaster_probability_p_star: spec.disaster_probability_p,
            consumption_disaster_recovery_bc: spec.consumption_recovery_in_disaster_b,
            dividend_disaster_recovery_fd: spec.dividend_recovery_in_disaster_f,
            resilience_mean_reversion_phi_h: spec.resilience_mean_reversion_phi_h,
        },
        spec.resilience_deviation_h_hat,
    );
    report
}

/// Specification for the Gabaix (2012) Variable Rare Disasters & Linearity-Generating (LG)
/// stock resilience macro-asset-pricing engine.
///
/// Reference: Gabaix (2012, *Quarterly Journal of Economics* 127(2), "Variable Rare Disasters:
/// An Exactly Solved Framework for Ten Puzzles in Macro-Finance"), Barro (2006, *QJE* 121(3)), Rietz (1988).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GabaixVariableRareDisasterSpec<T: Real> {
    /// CRRA coefficient of relative risk aversion $\gamma$.
    pub risk_aversion_gamma: T,
    /// Pure rate of time preference $\rho$.
    pub time_preference_rho: T,
    /// Normal-times consumption and dividend growth rate $g_c$.
    pub normal_consumption_growth_gc: T,
    /// Normal-times diffusive consumption volatility $\sigma_c$.
    pub consumption_volatility_sigma_c: T,
    /// Current time-varying rare disaster arrival probability $p_t$.
    pub current_disaster_probability_pt: T,
    /// Long-run baseline disaster arrival probability $p_*$.
    pub baseline_disaster_probability_p_star: T,
    /// Consumption recovery fraction in a disaster $B_c \in (0, 1]$.
    pub consumption_disaster_recovery_bc: T,
    /// Dividend recovery fraction in a disaster $F_d \in (0, 1]$.
    pub dividend_disaster_recovery_fd: T,
    /// Mean-reversion speed of stock resilience $\phi_H$.
    pub resilience_mean_reversion_phi_h: T,
}

/// Analytics returned by [`evaluate_gabaix_variable_rare_disaster_resilience_equity_puzzle`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GabaixVariableRareDisasterReport<T: Real> {
    /// Current stock resilience $H_t = p_t (B_c^{-\gamma} F_d - 1)$ (negative in levered equity).
    pub stock_resilience_ht: T,
    /// Exact Linearity-Generating (LG) equilibrium price-dividend ratio $P_t / D_t$.
    pub equilibrium_price_dividend_ratio: T,
    /// Barro–Gabaix real risk-free interest rate $r_{f,t}$.
    pub real_risk_free_rate: T,
    /// Expected excess return conditional on no disaster, including diffusive risk.
    pub conditional_equity_risk_premium: T,
}

// Continuous-time limits of Gabaix (2012), Eqs. 12, 14 and 15, with a
// common consumption/dividend diffusion. The second result is current H_t.
fn gabaix_resilience<T: Real>(
    spec: &GabaixVariableRareDisasterSpec<T>,
    extra_deviation: T,
) -> (GabaixRareDisasterResilienceReport<T>, T) {
    let gamma = spec.risk_aversion_gamma;
    let g = spec.normal_consumption_growth_gc;
    let p = spec.current_disaster_probability_pt;
    let p_star = spec.baseline_disaster_probability_p_star;
    let bc = spec.consumption_disaster_recovery_bc;
    let fd = spec.dividend_disaster_recovery_fd;
    let phi = spec.resilience_mean_reversion_phi_h;
    let sigma = spec.consumption_volatility_sigma_c;
    let rho = spec.time_preference_rho;
    let nan = T::from_f64(f64::NAN);
    if !([p, p_star].iter().all(|x| (0.0..=1.0).contains(&x.val()))
        && [bc, fd].iter().all(|x| x.val() > 0. && x.val() <= 1.)
        && gamma.val() > 0.
        && sigma.val() >= 0.
        && phi.val() >= 0.
        && [gamma, sigma, phi, rho, g, extra_deviation]
            .iter()
            .all(|x| x.val().is_finite()))
    {
        return (
            GabaixRareDisasterResilienceReport {
                baseline_equity_resilience_h_star: nan,
                effective_equity_discount_rate_delta_d: nan,
                linearity_generating_price_dividend_ratio: nan,
                disaster_depressed_risk_free_rate: nan,
                conditional_equity_risk_premium: nan,
                risk_neutral_disaster_intensity: nan,
                disaster_jump_variance_skew_premium: nan,
            },
            nan,
        );
    }

    // Center the active log change and keep the multiplier scaled until
    // weighted. The multiplier can overflow even with finite expected losses.
    let u = T::one();
    let b = ScaledJetCoeff::from_f64(bc.val());
    // Small integral powers include exact dyadic recovery identities.
    let n = gamma.val() as u32;
    let power = if f64::from(n) == gamma.val() && n <= f64::MANTISSA_DIGITS {
        (1..n).fold(b, |x, _| x * b)
    } else {
        scaled_exp(scaled_ln(b) * gamma.val())
    };
    // Put the numerator and B^gamma on a common binary scale. Dividing
    // last also preserves zero spreads when recoveries cancel exactly.
    let scale = ScaledJetCoeff::from_f64(1.).scale_exp2(1 - power.exp2);
    let base = power.scale_exp2(1 - power.exp2);
    let den = base.to_f64();
    let exponent = -gamma * bc.ln();
    let shock = (exponent - exponent.val()).exp();
    let jump = |probability, recovery| {
        T::sum_products(&[
            (scale, [probability, recovery, shock]),
            (-base, [probability, u, u]),
        ]) / den
    };
    let intensity = T::sum_products(&[(scale, [p, shock])]) / den;
    let h_star = jump(p_star, fd);
    let h_t = jump(p, fd);
    let deviation = jump(p - p_star, fd) + extra_deviation;
    let diffusive = gamma * sigma * sigma;
    // Keep the jump in the same sum as time preference. Rounding H*
    // first can change the sign of a near-zero discount spread.
    let discount = |loading, precaution, probability, recovery| {
        T::sum_products(&[
            (base, [rho, u, u]),
            (base, [loading, g, u]),
            (base * -0.5, [precaution, diffusive, u]),
            (base, [probability, u, u]),
            (-scale, [probability, recovery, shock]),
        ]) / den
    };
    let rf = discount(gamma, gamma + u, p, u);
    let spread = discount(gamma - u, gamma - u, p_star, fd);
    let pd = if spread.val() > 0. && spread.val().is_finite() {
        let denom = spread + phi;
        // For a large negative deviation, combine it with phi first to
        // retain the spread and its sensitivity at the resilience boundary.
        let price = if deviation.val() < -0.5 * denom.val() {
            let residual = phi + deviation;
            (u + residual / spread) / denom
        } else {
            (u + deviation / denom) / spread
        };
        if price.val() > 0. && price.val().is_finite() {
            price
        } else {
            nan
        }
    } else {
        nan
    };
    // H_t already includes today's arrival probability. Only the independently
    // supplied resilience deviation needs an additional premium adjustment.
    let premium = T::sum_products(&[
        (base, [gamma, sigma, sigma]),
        (scale, [p, u - fd, shock]),
        (-base, [extra_deviation, u, u]),
    ]) / den;
    let log_fd = fd.ln();
    let skew_premium = T::sum_products(&[
        (scale, [p, shock, log_fd, log_fd]),
        (-base, [p, u, log_fd, log_fd]),
    ]) / den;
    (
        GabaixRareDisasterResilienceReport {
            baseline_equity_resilience_h_star: h_star,
            effective_equity_discount_rate_delta_d: spread,
            linearity_generating_price_dividend_ratio: pd,
            disaster_depressed_risk_free_rate: rf,
            conditional_equity_risk_premium: premium,
            risk_neutral_disaster_intensity: intensity,
            disaster_jump_variance_skew_premium: skew_premium,
        },
        h_t + extra_deviation,
    )
}

/// Gabaix (2012), Theorem 1 and Proposition 1. The current arrival probability
/// determines the no-disaster premium. Its deviation from the baseline also
/// moves the price-dividend ratio. Probabilities are in `[0, 1]`, recoveries
/// in (0, 1], volatility and reversion nonnegative, and risk aversion positive.
/// Invalid or nonfinite parameters give NaN fields. A nonpositive discount
/// spread or a price outside the positive finite range gives a NaN price
/// while retaining the other quantities.
pub fn evaluate_gabaix_variable_rare_disaster_resilience_equity_puzzle<T: Real>(
    spec: &GabaixVariableRareDisasterSpec<T>,
) -> GabaixVariableRareDisasterReport<T> {
    let (report, h_t) = gabaix_resilience(spec, T::zero());
    GabaixVariableRareDisasterReport {
        stock_resilience_ht: h_t,
        equilibrium_price_dividend_ratio: report.linearity_generating_price_dividend_ratio,
        real_risk_free_rate: report.disaster_depressed_risk_free_rate,
        conditional_equity_risk_premium: report.conditional_equity_risk_premium,
    }
}

/// Specification for the Bansal–Yaron (2004) Long-Run Risks (LRR) Epstein–Zin stochastic
/// volatility macro-asset-pricing engine.
///
/// Reference: Bansal & Yaron (2004, *Journal of Finance* 59(4), "Risks for the Long Run:
/// A Potential Resolution of Asset Pricing Puzzles"), Epstein & Zin (1989, *Econometrica* 57(4)).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BansalYaronLongRunRiskSpec<T: Real> {
    /// Relative risk aversion $\gamma > 1$.
    pub risk_aversion_gamma: T,
    /// Elasticity of intertemporal substitution $\psi > 1$.
    pub eis_psi: T,
    /// Persistence of expected consumption growth $\rho_x \in (0, 1)$.
    pub growth_persistence_rho_x: T,
    /// Long-run growth shock volatility multiplier $\varphi_e$.
    pub growth_shock_scale_phi_e: T,
    /// Persistence of economic volatility $\nu_\sigma \in (0, 1)$.
    pub volatility_persistence_nu: T,
    /// Volatility of economic variance $\sigma_w$.
    pub vol_of_vol_sigma_w: T,
    /// Current conditional consumption volatility $\sigma_t$.
    pub current_consumption_vol_sigma_t: T,
    /// Dividend leverage loading $\phi_d > 1$ on persistent growth $x_t$.
    pub dividend_leverage_phi_d: T,
    /// Campbell–Shiller log-linearization constant $\kappa_1 \in (0, 1)$.
    pub campbell_shiller_kappa1: T,
}

/// Analytics returned by [`evaluate_bansal_yaron_long_run_risk_stochastic_vol_equity_premium`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BansalYaronLongRunRiskReport<T: Real> {
    /// Wealth-consumption ratio loading $A_1 = \frac{1 - 1/\psi}{1 - \kappa_1 \rho_x}$ on long-run growth $x_t$.
    pub wealth_growth_loading_a1: T,
    /// Wealth-consumption ratio loading $A_2 < 0$ on economic variance $\sigma_t^2$.
    pub wealth_volatility_loading_a2: T,
    /// Market price of long-run growth risk $\lambda_e = (1 - \theta) \kappa_1 A_1 \varphi_e$.
    pub long_run_growth_price_of_risk_lambda_e: T,
    /// Negative covariance of the log SDF and log dividend return per input period.
    pub conditional_equity_risk_premium: T,
}

/// The dividend claim shares the consumption shock with unit loading. This
/// contributes `gamma * sigma_t²` directly to the covariance premium. The
/// dividend leverage applies only to expected growth. Both claims use the
/// same Campbell–Shiller coefficient, so leverage one recovers the wealth claim.
pub fn evaluate_bansal_yaron_long_run_risk_stochastic_vol_equity_premium<T: Real>(
    spec: &BansalYaronLongRunRiskSpec<T>,
) -> BansalYaronLongRunRiskReport<T> {
    let model = BansalYaronLongRunRisksSpec {
        relative_risk_aversion_gamma: spec.risk_aversion_gamma,
        elasticity_intertemporal_sub_psi: spec.eis_psi,
        campbell_shiller_kappa1: spec.campbell_shiller_kappa1,
        growth_persistence_rho_x: spec.growth_persistence_rho_x,
        volatility_persistence_nu_sigma: spec.volatility_persistence_nu,
        growth_shock_scale_phi_e: spec.growth_shock_scale_phi_e,
        baseline_consumption_vol_sigma: spec.current_consumption_vol_sigma_t,
        vol_of_vol_sigma_w: spec.vol_of_vol_sigma_w,
    };
    let risk = long_run_risk(&model, spec.dividend_leverage_phi_d);
    BansalYaronLongRunRiskReport {
        wealth_growth_loading_a1: risk.a1,
        wealth_volatility_loading_a2: risk.a2,
        long_run_growth_price_of_risk_lambda_e: risk.lambda_e,
        conditional_equity_risk_premium: risk.premium,
    }
}

// ============================================================================
// Barro (2006) & Gabaix (2012) Variable Rare Disasters & Resilience Equity Premium
// ============================================================================
/// Specification for the Barro (2006, *QJE* 121(3)) and Gabaix (2012, *QJE* 127(2))
/// variable rare-disasters macro-finance model with time-varying asset resilience $H_t$.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GabaixRareDisastersResilienceSpec<T: Real> {
    /// Representative agent subjective time-preference discount rate $\rho_{\text{pref}}$.
    pub subjective_discount_rate_rho: T,
    /// Coefficient of relative risk aversion $\gamma > 0$.
    pub relative_risk_aversion_gamma: T,
    /// Normal-times consumption and dividend growth rate $g_C$.
    pub normal_consumption_growth_g_c: T,
    /// Normal-times diffusive consumption volatility $\sigma_C \ge 0$.
    pub normal_consumption_volatility_sigma_c: T,
    /// Annual arrival probability of a rare macroeconomic disaster $p_{\text{dis}}$ in `[0, 1]`.
    pub disaster_probability_p: T,
    /// Consumption recovery fraction in a disaster $B_C \in (0, 1]$ ($C_{t+}/C_{t-} = B_C$).
    pub consumption_recovery_fraction_b_c: T,
    /// Equity dividend recovery fraction in a disaster $B_D \in (0, 1]$ ($D_{t+}/D_{t-} = B_D$).
    pub dividend_recovery_fraction_b_d: T,
    /// Mean-reversion speed of variable equity resilience $\phi_H \ge 0$.
    pub resilience_mean_reversion_phi_h: T,
}

/// Analytical outputs for the Barro-Gabaix variable rare-disasters asset-pricing engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GabaixRareDisastersResilienceAnalytics<T: Real> {
    /// Equilibrium real risk-free rate $r_f$ including Barro precautionary disaster savings.
    pub equilibrium_real_risk_free_rate: T,
    /// Steady-state asset resilience $H_* = p_{\text{dis}}(B_C^{-\gamma} B_D - 1)$.
    pub baseline_asset_resilience_h_star: T,
    /// Expected excess return conditional on no disaster at baseline resilience.
    pub rare_disaster_equity_risk_premium: T,
    /// Closed-form linearity-generating price-dividend ratio $P_0 / D_0$.
    pub gabaix_equilibrium_price_dividend_ratio: T,
}

/// Gabaix (2012), Theorem 1 and Proposition 1, at baseline resilience.
/// With no current deviation supplied, the price-dividend ratio is the
/// reciprocal effective discount spread and is independent of mean reversion.
/// As in [the variable model](evaluate_gabaix_variable_rare_disaster_resilience_equity_puzzle),
/// a nonpositive spread has no finite perpetuity price.
pub fn evaluate_gabaix_rare_disasters_time_varying_resilience_equity_premium<T: Real>(
    spec: &GabaixRareDisastersResilienceSpec<T>,
) -> GabaixRareDisastersResilienceAnalytics<T> {
    let (report, _) = gabaix_resilience(
        &GabaixVariableRareDisasterSpec {
            risk_aversion_gamma: spec.relative_risk_aversion_gamma,
            time_preference_rho: spec.subjective_discount_rate_rho,
            normal_consumption_growth_gc: spec.normal_consumption_growth_g_c,
            consumption_volatility_sigma_c: spec.normal_consumption_volatility_sigma_c,
            current_disaster_probability_pt: spec.disaster_probability_p,
            baseline_disaster_probability_p_star: spec.disaster_probability_p,
            consumption_disaster_recovery_bc: spec.consumption_recovery_fraction_b_c,
            dividend_disaster_recovery_fd: spec.dividend_recovery_fraction_b_d,
            resilience_mean_reversion_phi_h: spec.resilience_mean_reversion_phi_h,
        },
        T::zero(),
    );
    GabaixRareDisastersResilienceAnalytics {
        equilibrium_real_risk_free_rate: report.disaster_depressed_risk_free_rate,
        baseline_asset_resilience_h_star: report.baseline_equity_resilience_h_star,
        rare_disaster_equity_risk_premium: report.conditional_equity_risk_premium,
        gabaix_equilibrium_price_dividend_ratio: report.linearity_generating_price_dividend_ratio,
    }
}

/// Input specification for the Wachter (2013, *Journal of Finance* 68(3))
/// continuous-time CIR rare-disaster intensity model of aggregate stock market volatility
/// and the equity risk premium.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WachterDisasterVolatilitySpec<T: Real> {
    /// Current rare-disaster arrival intensity $\lambda_t \ge 0$ (e.g., $0.0355$).
    pub current_disaster_intensity_lambda: T,
    /// Long-run mean disaster intensity $\bar{\lambda} \ge 0$ (e.g., $0.0355$).
    pub long_run_disaster_intensity_lambda_bar: T,
    /// Disaster intensity mean-reversion speed $\kappa_\lambda > 0$ (e.g., $0.080$).
    pub intensity_mean_reversion_kappa: T,
    /// Square-root volatility of disaster intensity $\sigma_\lambda \ge 0$ (e.g., $0.067$).
    pub intensity_volatility_sigma_lambda: T,
    /// Normal-times diffusive consumption volatility $\sigma_c$ (e.g., $0.020$).
    pub diffusive_consumption_volatility_sigma_c: T,
    /// Relative risk aversion $\gamma > 0$ under unit EIS ($\psi = 1$) (e.g., $3.0$).
    pub relative_risk_aversion_gamma: T,
    /// Consumption contraction in a disaster $b_{\text{dis}} \in [0, 1)$ (e.g., $0.22$).
    pub disaster_contraction_fraction_b: T,
    /// Equity dividend leverage parameter $\phi_{\text{lev}} \ge 1$ (e.g., $2.6$).
    pub dividend_leverage_phi: T,
}

/// Analytics returned by [`evaluate_wachter_time_varying_disaster_intensity_equity_volatility`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WachterDisasterVolatilityAnalytics<T: Real> {
    /// Positive SDF/marginal-utility sensitivity $b_\lambda > 0$ to disaster intensity $\lambda_t$ when $\gamma > 1$.
    pub wealth_intensity_loading_b_lambda: T,
    /// Negative levered equity valuation loading $b_{\text{eq}} < 0$ on disaster intensity $\lambda_t$.
    pub equity_intensity_loading_b_eq: T,
    /// Equilibrium instantaneous stock return volatility $\sigma_R(\lambda_t)$.
    pub equilibrium_equity_return_volatility: T,
    /// Equilibrium conditional equity risk premium $\text{ERP}(\lambda_t)$ (including normal + disaster-intensity + jump premia).
    pub equilibrium_equity_risk_premium: T,
}

impl<T: Real> WachterDisasterVolatilitySpec<T> {
    /// Equal normal-time drifts $\mu_D=\mu$ with time preference $\beta>0$.
    /// This specialization retains the levered diffusion and disaster jump.
    pub fn try_with_time_preference(
        &self,
        beta: T,
    ) -> Result<WachterDisasterVolatilityAnalytics<T>, ModelsError> {
        self.valuation(None, beta)
    }

    /// The consumption-power claim $D=C^\phi$ in Wachter (2013), Eq. 15.
    /// Supply the annual drift of $dC/C$ in normal times and time preference.
    /// The jump size is fixed at the supplied contraction. A nonintegrable
    /// dividend stream returns a typed error and restores the caller's tape.
    pub fn try_with_growth_and_discount(
        &self,
        mu: T,
        beta: T,
    ) -> Result<WachterDisasterVolatilityAnalytics<T>, ModelsError> {
        self.valuation(Some(mu), beta)
    }

    fn valuation(
        &self,
        growth: Option<T>,
        beta: T,
    ) -> Result<WachterDisasterVolatilityAnalytics<T>, ModelsError> {
        let lam = self.current_disaster_intensity_lambda;
        let lam_bar = self.long_run_disaster_intensity_lambda_bar;
        let kappa = self.intensity_mean_reversion_kappa;
        let sig_l = self.intensity_volatility_sigma_lambda;
        let sig_c = self.diffusive_consumption_volatility_sigma_c;
        let gamma = self.relative_risk_aversion_gamma;
        let contraction = self.disaster_contraction_fraction_b;
        let phi = self.dividend_leverage_phi;
        if !([
            lam,
            lam_bar,
            kappa,
            sig_l,
            sig_c,
            gamma,
            contraction,
            phi,
            beta,
        ]
        .iter()
        .all(Real::all_lanes_finite)
            && growth.is_none_or(|x| x.all_lanes_finite())
            && (0.0..1.0).contains(&contraction.val())
            && beta.val() > 0.
            && kappa.val() > 0.
            && gamma.val() > 0.
            && phi.val() >= 1.
            && lam.val() >= 0.
            && lam_bar.val() >= 0.
            && sig_l.val() >= 0.
            && sig_c.val() >= 0.)
        {
            return Err(ModelsError::InvalidInput(
                "invalid Wachter disaster-intensity parameters",
            ));
        }
        TapeScope::rollback_on_err(|| {
            let one = T::one();
            let log_recovery = (-contraction).ln_1p();
            let v = sig_l * sig_l;
            let sigma2 = sig_c * sig_c;
            // Rationalize the smaller root in Eq. 11, including zero volatility.
            let w_exp = (one - gamma) * log_recovery;
            let jump = w_exp.exp_m1();
            let kb = kappa + beta;
            let disc = kb * kb - v * jump * 2.;
            if !disc.all_lanes_finite() || disc.val() < 0. {
                return Err(ModelsError::InvalidInput(
                    "invalid Wachter wealth Riccati discriminant",
                ));
            }
            let wealth = jump * 2. / (kb + disc.sqrt());
            // A26 and A27. Equal drifts remove only the μD − μ term.
            let carry = growth.map_or(-gamma * sigma2, |mu| mu + (phi * 0.5 - gamma) * sigma2);
            let a = (phi - one) * carry - beta;
            let exposure = -w_exp.exp() * ((phi - one) * log_recovery).exp_m1();
            let loading = if (phi.val() == 1. && !phi.has_nonzero_derivative_lanes())
                || (contraction.val() == 0. && !contraction.has_nonzero_derivative_lanes())
            {
                if a.val() >= 0. || !a.all_lanes_finite() {
                    return Err(ModelsError::InvalidInput(
                        "Wachter equity valuation integral diverges",
                    ));
                }
                T::zero()
            } else {
                wachter_loading(lam, kappa * lam_bar, kappa - wealth * v, v, exposure, a)?
            };
            let div_loss = -(phi * log_recovery).exp_m1();
            let sdf_jump = (-gamma * log_recovery).exp_m1();
            let variance = phi * phi * sigma2 + lam * (loading * loading * v + div_loss * div_loss);
            let volatility = if variance.val() == 0. {
                T::zero()
            } else {
                variance.sqrt()
            };
            let premium =
                gamma * phi * sigma2 - loading * wealth * v * lam + lam * sdf_jump * div_loss;
            if ![wealth, loading, volatility, premium]
                .iter()
                .all(Real::all_lanes_finite)
            {
                return Err(ModelsError::InvalidInput(
                    "non-finite Wachter disaster analytics",
                ));
            }
            Ok(WachterDisasterVolatilityAnalytics {
                wealth_intensity_loading_b_lambda: wealth,
                equity_intensity_loading_b_eq: loading,
                equilibrium_equity_return_volatility: volatility,
                equilibrium_equity_risk_premium: premium,
            })
        })
    }
}

// For x = h t/2 and y = (z t/2)^2 the Riccati denominator is
// D(y) = cosh(√y) + x sinh(√y)/√y with D(x²) = exp(x).
// Its divided difference cancels the 1/v in the integrated loading,
// including when the volatility's primal is exactly zero.
fn short_wachter_strip<T: Real>(h: T, v: T, jump: T, t: f64) -> (T, T) {
    let x = h * (0.5 * t);
    let loss = jump * t;
    let gap = loss * v * (0.5 * t);
    let x2 = x * x;
    let y = x2 + gap;
    let mut sinhc = T::zero();
    let mut series = T::zero();
    let mut diff = T::zero();
    // At |z t| < 1/8 the first omitted cosh term is below 2e-28.
    for (n, fact) in [
        (2., 2.),
        (4., 24.),
        (6., 720.),
        (8., 40320.),
        (10., 3628800.),
        (12., 479001600.),
    ]
    .into_iter()
    .rev()
    {
        let c = 1. / (fact * (n + 1.));
        sinhc = sinhc * y + c;
        series = series * y + x * c + 1. / fact;
        diff = diff * x2 + series;
    }
    let b = -loss * (sinhc * y + T::one()) / (series * y + x + T::one());
    let scaled = diff * (-x).exp();
    (b, -loss * t * scaled * log_ratio(gap * scaled))
}

// G'/G is the price-weighted mean of dividend-strip loadings (Eqs. 17–20).
fn wachter_loading<T: Real>(
    lambda: T,
    immigration: T,
    h: T,
    v: T,
    jump: T,
    a: T,
) -> Result<T, ModelsError> {
    let z = (h * h + v * jump * 2.).sqrt();
    if !z.all_lanes_finite() || z.val() <= 0. {
        return Err(ModelsError::InvalidInput("invalid Wachter strip decay"));
    }
    let b_inf = if h.val() >= 0. {
        -jump * 2. / (z + h)
    } else {
        (h - z) / v
    };
    let drift = immigration * b_inf;
    let rate = -(a + drift);
    if !rate.all_lanes_finite() || rate.val() <= 0. {
        return Err(ModelsError::InvalidInput(
            "Wachter equity valuation integral diverges",
        ));
    }

    // The denominator is p + q exp(-z t), p + q = 1. Compute the small
    // term directly, including the deterministic-intensity limit q=0.
    let q = -v * b_inf * 0.5 / z;
    let p = if h.val() >= 0. {
        T::one() - q
    } else {
        -jump / (b_inf * z)
    };
    let strip = |t: f64| {
        let u = z * t;
        if u.val() < 0.125 {
            let (b, integral) = short_wachter_strip(h, v, jump, t);
            return ((a * t + immigration * integral + lambda * b).exp(), b);
        }
        let s = -(-u).exp_m1() / z;
        let (denom, correction) = if h.val() >= 0. {
            let r = v * b_inf * s * 0.5;
            (T::one() + r, -drift * s * log_ratio(r))
        } else {
            let d = p + q * (-u).exp();
            (d, -immigration * 2. / v * d.ln())
        };
        let b = -jump * s / denom;
        ((correction - rate * t + lambda * b).exp(), b)
    };

    // Resolve the initial decay and the slower approach to the exponential
    // tail separately. Beyond the split the remaining strip correction is
    // O(exp(-48)). A negative initial carry also bounds prices by exp(a t).
    let shift = ((lambda.val() + immigration.val() / z.val()) * -b_inf.val()).ln_1p();
    let split = (48. + shift - p.val().ln()) / z.val();
    let end = if a.val() < 0. {
        split.min(-64. / a.val())
    } else {
        split
    };
    let speed = z
        .val()
        .max(rate.val())
        .max(-drift.val())
        .max(lambda.val() * jump.val());
    if !end.is_finite() || end <= 0. || !speed.is_finite() || p.val() <= 0. {
        return Err(ModelsError::InvalidInput(
            "invalid Wachter valuation horizon",
        ));
    }
    let rule = gauss_legendre(24);
    let mut pd = T::zero();
    let mut weighted = T::zero();
    let mut lo = 0.;
    let mut hi = (4. / speed).min(end);
    loop {
        for (x, w) in rule.unit_interval() {
            let (price, b) = strip((hi - lo).mul_add(x, lo));
            let amount = price * (w * (hi - lo));
            pd += amount;
            weighted += b * amount;
        }
        if hi >= end {
            break;
        }
        lo = hi;
        hi = (3. * hi).min(end);
    }
    if end == split {
        let tail = strip(end).0 / rate;
        pd += tail;
        weighted += b_inf * tail;
    }
    if !pd.all_lanes_finite() || pd.val() <= 0. || !weighted.all_lanes_finite() {
        return Err(ModelsError::InvalidInput(
            "non-finite Wachter dividend integral",
        ));
    }
    Ok(weighted / pd)
}

/// Evaluates the Wachter (2013, *Journal of Finance* 68(3), Eqs. 8–11, 17–20) rare-disaster
/// model with time-varying CIR intensity $d\lambda_t = \kappa_\lambda(\bar{\lambda} - \lambda_t)dt +
/// \sigma_\lambda\sqrt{\lambda_t}dW_{\lambda,t}$ using Table I default time preference
/// $\beta = 0.012$ and equal normal-time drifts ($\mu_D = \mu$).
///
/// Returns `NaN` fields if the inputs violate domain or convergence conditions. Use
/// [`WachterDisasterVolatilitySpec::try_with_time_preference`] to supply $\beta$ explicitly
/// and receive typed errors.
pub fn evaluate_wachter_time_varying_disaster_intensity_equity_volatility<T: Real>(
    spec: &WachterDisasterVolatilitySpec<T>,
) -> WachterDisasterVolatilityAnalytics<T> {
    spec.try_with_time_preference(T::from_f64(0.012))
        .unwrap_or_else(|_| {
            let nan = T::from_f64(f64::NAN);
            WachterDisasterVolatilityAnalytics {
                wealth_intensity_loading_b_lambda: nan,
                equity_intensity_loading_b_eq: nan,
                equilibrium_equity_return_volatility: nan,
                equilibrium_equity_risk_premium: nan,
            }
        })
}

/// Input specification for the Pástor & Veronesi (2012, *Journal of Finance* 67(4);
/// 2013, *Journal of Financial Economics* 110(3), *"Political Uncertainty and Risk Premia"*)
/// Bayesian government policy learning and political uncertainty equity risk premium engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PastorVeronesiPoliticalUncertaintySpec<T: Real> {
    /// Posterior mean perception $\hat{g}_t$ of current government policy impact on profitability (e.g., $-0.012$).
    pub perceived_policy_impact_g_hat: T,
    /// Prior standard deviation of policy profitability.
    pub prior_policy_uncertainty_sigma_g0: T,
    /// Annual volatility of observed aggregate profitability.
    pub fundamental_macro_volatility_sigma_m: T,
    /// Standard deviation of the log political cost of changing policy.
    pub political_cost_dispersion_sigma_pol: T,
    /// Representative investor CRRA risk aversion $\gamma > 1$ (e.g., $3.50$).
    pub investor_risk_aversion_gamma: T,
    /// Elapsed learning time in years.
    pub bayesian_learning_duration_tau: T,
}

/// Analytics returned by [`evaluate_pastor_veronesi_political_uncertainty_risk_premium`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PastorVeronesiPoliticalUncertaintyAnalytics<T: Real> {
    /// Bayesian posterior policy uncertainty variance $\hat{\sigma}_g^2(\tau_{\text{learn}})$.
    pub posterior_policy_uncertainty_variance: T,
    /// Probability that the government adopts the new policy.
    pub policy_regime_switch_probability: T,
    /// Standard deviation of the market announcement return, in decimals.
    pub total_equity_return_volatility: T,
    /// Expected excess return over the policy announcement, in decimals.
    pub political_uncertainty_equity_risk_premium: T,
}

/// [Pástor & Veronesi, equations (7), (10), (15)–(24), (45)–(47)](https://jrc.princeton.edu/sites/g/files/toruqf2471/files/jrcppf_2013_-_veronesi_-_paper.pdf#page=21).
/// One replacement policy has the original zero-mean prior. Its political
/// cost is revealed at the decision with no prior political signals.
/// The remaining horizon is ten years as in Table 1. In a deterministic
/// tie the government retains the incumbent.
pub fn evaluate_pastor_veronesi_political_uncertainty_risk_premium<T: Real>(
    spec: &PastorVeronesiPoliticalUncertaintySpec<T>,
) -> PastorVeronesiPoliticalUncertaintyAnalytics<T> {
    let mean = spec.perceived_policy_impact_g_hat;
    let prior = spec.prior_policy_uncertainty_sigma_g0;
    let noise = spec.fundamental_macro_volatility_sigma_m;
    let cost = spec.political_cost_dispersion_sigma_pol;
    let gamma = spec.investor_risk_aversion_gamma;
    let time = spec.bayesian_learning_duration_tau;
    let (one, zero, nan) = (T::one(), T::zero(), T::from_f64(f64::NAN));
    let report = |var, p, vol, premium| PastorVeronesiPoliticalUncertaintyAnalytics {
        posterior_policy_uncertainty_variance: var,
        policy_regime_switch_probability: p,
        total_equity_return_volatility: vol,
        political_uncertainty_equity_risk_premium: premium,
    };
    if ![prior, noise, time]
        .iter()
        .all(|x| x.all_lanes_finite() && x.val() >= 0.)
    {
        return report(nan, nan, nan, nan);
    }
    // Compute the change in variance without subtracting nearly equal priors.
    let (var, increase) = if time.val() == 0. && noise.val() == 0. {
        (prior * prior, zero)
    } else if prior.val() < noise.val() {
        let ratio = prior / noise;
        let precision = time * ratio * ratio;
        let var = prior * prior / (one + precision);
        (var, var * precision)
    } else if prior.val() > 0. {
        let ratio = noise / prior;
        let d = time + ratio * ratio;
        (noise * noise / d, prior * prior * (time / d))
    } else {
        (zero, zero)
    };
    if ![mean, cost, gamma, increase]
        .iter()
        .all(Real::all_lanes_finite)
        || gamma.val() <= 1.
        || cost.val() < 0.
    {
        return report(var, nan, nan, nan);
    }
    let variance = increase * 100.;
    let score = -(mean * 10.) - (gamma - one) * variance * 0.5;
    let cutoff = (gamma - one) * score;
    if cost.val() == 0. {
        return report(var, if cutoff.val() > 0. { one } else { zero }, zero, zero);
    }
    let z = cutoff / cost + cost * 0.5;
    let (p, keep) = (norm_cdf(z), norm_cdf(-z));
    if p.val() == 0. || keep.val() == 0. {
        return report(var, p, zero, zero);
    }
    // Gross return ratio and relative state price. Price the difference
    // directly to retain a rare hold even when p rounds to one.
    let jump = (score - gamma * variance * 0.5).exp_m1();
    let kernel = gamma * (variance * 0.5 - score);
    let denom = keep + p * (-cutoff).exp();
    let vol = (p * keep).sqrt() * jump.abs() * ((keep + p * kernel.exp()) / denom);
    let premium = -p * keep * jump * kernel.exp_m1() / denom;
    report(var, p, vol, premium)
}

/// Input specification for the Farhi & Gabaix (2016, *Quarterly Journal of
/// Economics* 131(1), "Rare Disasters and Exchange Rates") Time-Varying Country
/// Disaster Resilience, UIP Forward-Premium Puzzle & Crash-Risk Currency Carry
/// engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FarhiGabaixRareDisasterExchangeRatePuzzleSpec<T: Real> {
    /// Global probability of a disaster over one year.
    pub global_disaster_probability_p: T,
    /// Disaster multiplier of the world pricing kernel, $B^*=B^{-\gamma}$.
    pub world_disaster_recovery_b_star: T,
    /// Domestic resilience, including the disaster probability.
    pub home_country_resilience_h: T,
    /// Foreign resilience, including the disaster probability.
    pub foreign_country_resilience_h_star: T,
    /// Annual mean-reversion speed of country resilience.
    pub resilience_mean_reversion_phi_h: T,
    /// Traded-sector productivity drift $g_i$.
    pub domestic_productivity_growth_g: T,
    /// Annual normal-state world discount rate R.
    pub real_discount_rate_r_bar: T,
}

/// Analytics returned by [`evaluate_farhi_gabaix_rare_disaster_exchange_rate_uip`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FarhiGabaixRareDisasterExchangeRatePuzzleAnalytics<T: Real> {
    /// Domestic real interest rate $r_{i,t}$.
    pub domestic_real_interest_rate: T,
    /// Foreign real interest rate $r_{j,t}^*$.
    pub foreign_real_interest_rate: T,
    /// Domestic exchange rate in the world numeraire at unit export productivity.
    pub equilibrium_real_exchange_rate: T,
    /// Expected disaster-compensated FX carry excess return $\mathbb{E}_t\[rx_{\text{FX},t+1}\]$.
    pub expected_disaster_fx_carry_excess_return: T,
    /// Full-sample Fama coefficient for small deviations from common resilience.
    pub implied_fama_uip_regression_slope: T,
}

/// [Farhi & Gabaix, equations (12), (15)–(16), (22), (24), (27)](https://pages.stern.nyu.edu/~xgabaix/papers/RareFX.pdf#page=19).
/// Both countries share export growth, long-run productivity recovery
/// one and annual depreciation 5.5% (Table II). Resilience already
/// incorporates p. Buying domestic and funding in foreign earns the
/// full-sample carry premium, including disaster losses.
pub fn evaluate_farhi_gabaix_rare_disaster_exchange_rate_uip<T: Real>(
    spec: &FarhiGabaixRareDisasterExchangeRatePuzzleSpec<T>,
) -> FarhiGabaixRareDisasterExchangeRatePuzzleAnalytics<T> {
    let p = spec.global_disaster_probability_p;
    let b = spec.world_disaster_recovery_b_star;
    let home = spec.home_country_resilience_h;
    let foreign = spec.foreign_country_resilience_h_star;
    let phi = spec.resilience_mean_reversion_phi_h;
    let growth = spec.domestic_productivity_growth_g;
    let discount = spec.real_discount_rate_r_bar;
    let nan = T::from_f64(f64::NAN);
    let mut report = FarhiGabaixRareDisasterExchangeRatePuzzleAnalytics {
        domestic_real_interest_rate: nan,
        foreign_real_interest_rate: nan,
        equilibrium_real_exchange_rate: nan,
        expected_disaster_fx_carry_excess_return: nan,
        implied_fama_uip_regression_slope: nan,
    };
    if ![p, b, home, foreign].iter().all(Real::all_lanes_finite)
        || !(0. ..=1.).contains(&p.val())
        || b.val() <= 0.
        || home.val() < -p.val()
        || foreign.val() < -p.val()
        || (p.val() == 0. && (home.val() != 0. || foreign.val() != 0.))
    {
        return report;
    }
    let disaster = (b - T::one()) / b;
    report.expected_disaster_fx_carry_excess_return = disaster * (foreign - home);
    let baseline = p * (b - T::one());
    let re = discount + 0.055 - growth - baseline;
    if ![re, phi].iter().all(Real::all_lanes_finite) || re.val() <= 0. || phi.val() < 0. {
        return report;
    }
    let rate = |h: T| {
        let gap = h - baseline;
        let denom = re + phi + gap;
        if denom.val() > 0. {
            re - 0.055 - mul_ratio(re, gap, denom)
        } else {
            nan
        }
    };
    report.domestic_real_interest_rate = rate(home);
    report.foreign_real_interest_rate = rate(foreign);
    if report.domestic_real_interest_rate.val().is_finite() {
        report.equilibrium_real_exchange_rate = (T::one() + (home - baseline) / (re + phi)) / re;
    }
    report.implied_fama_uip_regression_slope = T::one() / b - mul_ratio(disaster, phi, re);
    report
}

/// Input specification for the Gabaix (2011, *Econometrica* 79(3), "The Granular
/// Origins of Aggregate Fluctuations") Power-Law Firm-Size Herfindahl
/// Concentration & Idiosyncratic-to-Macro Granular Residual Volatility engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GabaixGranularOriginsMacroVolatilitySpec<T: Real> {
    /// Number of firms, at least 100. Fractional counts use the smooth rank-sum extension.
    pub economy_firm_count_n: T,
    /// Nonnegative standard deviation of independent firm growth shocks.
    pub firm_idiosyncratic_volatility_sigma_f: T,
    /// Pareto tail exponent, at least one. One gives Zipf ranks.
    pub pareto_size_tail_exponent_zeta: T,
    /// Domar / Hulten intermediate input-output amplification multiplier $\mu_{\text{IO}} \ge 1$.
    pub domar_input_output_multiplier_mu: T,
    /// Top-$K$ granular residual realization $\Gamma_t = \sum_{i=1}^K \frac{S_{i,t-1}}{Y_{t-1}} g_{i,t}$.
    pub realized_granular_residual_gamma: T,
}

/// Analytics returned by [`evaluate_gabaix_granular_residual_macro_volatility`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GabaixGranularOriginsMacroVolatilityAnalytics<T: Real> {
    /// Square root of the Herfindahl index of normalized firm sales.
    pub granular_herfindahl_root_h_n: T,
    /// Thin-tailed homogeneous-firm benchmark volatility $\sigma_{\text{thin}} = \mu_{\text{IO}}\sigma_{\text{firm}} / \sqrt{N}$.
    pub thin_tailed_diversified_volatility: T,
    /// Granular aggregate GDP volatility $\sigma_{\text{GDP}} = \mu_{\text{IO}}\sigma_{\text{firm}} h_N(\zeta)$.
    pub granular_aggregate_gdp_volatility: T,
    /// Realized granular GDP growth impulse $\Delta y_{\text{gran},t} = \mu_{\text{IO}}\,\Gamma_t$.
    pub granular_gdp_growth_impulse: T,
}

// Sum generalized harmonic numbers through rank 16. Euler–Maclaurin
// integrates the rest without looping over the economy or rounding N.
fn rank_sum<T: Real>(n: T, power: T) -> T {
    let edge = |x: T| {
        let mut correction = T::from_f64(0.5);
        let mut derivative = power / x;
        for (i, c) in [1. / 12., -1. / 720., 1. / 30240., -1. / 1209600.]
            .into_iter()
            .enumerate()
        {
            correction -= derivative * c;
            let order = power + (2 * i + 1) as f64;
            derivative *= (order / x) * ((order + 1.) / x);
        }
        (-power * x.ln()).exp() * correction
    };
    let head = (2..=16).fold(T::one(), |s, i| s + (-power * (i as f64).ln()).exp());
    let l = (n / 16.).ln();
    let a = power - T::one();
    let integral = (-a * 16_f64.ln()).exp() * l * ql_math::ou_moments::decay_ratio(a * l);
    head + integral + edge(n) - edge(T::from_f64(16.))
}

/// [Gabaix (2011), equations (4)–(5) and (19)–(20)](https://pages.stern.nyu.edu/~xgabaix/papers/granular.pdf#page=14).
/// For a deterministic rank-size scenario normalize sales proportional
/// to $i^{-1/\zeta}$. Proposition 2 gives a distributional scaling law
/// for random samples. A realized residual moves GDP growth only.
pub fn evaluate_gabaix_granular_residual_macro_volatility<T: Real>(
    spec: &GabaixGranularOriginsMacroVolatilitySpec<T>,
) -> GabaixGranularOriginsMacroVolatilityAnalytics<T> {
    let n = spec.economy_firm_count_n;
    let sigma = spec.firm_idiosyncratic_volatility_sigma_f;
    let zeta = spec.pareto_size_tail_exponent_zeta;
    let mu = spec.domar_input_output_multiplier_mu;
    let nan = T::from_f64(f64::NAN);
    let n_valid = n.val() >= 100. && n.all_lanes_finite();
    let root = if n_valid && zeta.val() >= 1. && zeta.all_lanes_finite() {
        let power = T::one() / zeta;
        rank_sum(n, power * 2.).sqrt() / rank_sum(n, power)
    } else {
        nan
    };
    let scale = if mu.val() >= 1. && mu.all_lanes_finite() {
        mu
    } else {
        nan
    };
    let unit = ScaledJetCoeff::from_f64(1.);
    let vol = |weight| {
        if sigma.val() >= 0. && sigma.all_lanes_finite() {
            T::sum_products(&[(unit, [scale, sigma, weight])])
        } else {
            nan
        }
    };
    GabaixGranularOriginsMacroVolatilityAnalytics {
        granular_herfindahl_root_h_n: root,
        thin_tailed_diversified_volatility: if n_valid {
            vol(T::one() / n.sqrt())
        } else {
            nan
        },
        granular_aggregate_gdp_volatility: vol(root),
        granular_gdp_growth_impulse: scale * spec.realized_granular_residual_gamma,
    }
}

/// Input specification for the Bansal, Kiku, Shaliastovich & Yaron (2014,
/// *Journal of Finance* 69(6), 2471–2511, "Volatility, the Macroeconomy, and
/// Asset Prices") Macroeconomic Time-Varying Volatility Long-Run Risks Model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BansalKikuShaliastovichYaronVolatilityLrrSpec<T: Real> {
    /// Coefficient of relative risk aversion $\gamma > 0$.
    pub relative_risk_aversion_gamma: T,
    /// Intertemporal elasticity of substitution $\psi > 0$.
    pub intertemporal_elasticity_psi: T,
    /// Monthly expected growth persistence in [0, 1).
    pub growth_news_persistence_rho_x: T,
    /// Monthly conditional variance persistence in [0, 1).
    pub volatility_persistence_nu_sigma: T,
    /// Current monthly consumption growth variance.
    pub spot_macro_variance_sigma2: T,
    /// Standard deviation of innovations to monthly variance.
    pub volatility_of_variance_sigma_w: T,
    /// Dividend leverage loading on expected growth $\phi_d \ge 0$.
    pub dividend_leverage_phi_d: T,
}

/// Analytics returned by [`evaluate_bansal_kiku_shaliastovich_yaron_macro_volatility_lrr`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BansalKikuShaliastovichYaronVolatilityLrrAnalytics<T: Real> {
    /// Market price of expected growth news per unit of consumption volatility.
    pub market_price_of_growth_news_lambda_x: T,
    /// Price of a unit-normal macro variance innovation.
    pub market_price_of_volatility_news_lambda_sigma: T,
    /// Annualized volatility-channel contribution to the equity risk premium.
    pub volatility_channel_equity_risk_premium: T,
    /// Annualized covariance premium, in decimal units.
    pub total_bksy_equity_risk_premium: T,
}

/// [Bansal et al., equation (2.19)](https://economics.yale.edu/sites/default/files/shaliastovich-130226.pdf#page=10).
/// Use the same monthly common-shock dividend claim as the Bansal–Yaron
/// evaluator, with κ₁=.99 and growth innovation scale .045. The variance
/// innovation price includes its volatility. Premiums are annualized
/// negative log-return covariances, including the direct cash-flow risk.
pub fn evaluate_bansal_kiku_shaliastovich_yaron_macro_volatility_lrr<T: Real>(
    spec: &BansalKikuShaliastovichYaronVolatilityLrrSpec<T>,
) -> BansalKikuShaliastovichYaronVolatilityLrrAnalytics<T> {
    let gamma = spec.relative_risk_aversion_gamma;
    let psi = spec.intertemporal_elasticity_psi;
    let rho = spec.growth_news_persistence_rho_x;
    let nu = spec.volatility_persistence_nu_sigma;
    let var = spec.spot_macro_variance_sigma2;
    let vol = spec.volatility_of_variance_sigma_w;
    let phi = spec.dividend_leverage_phi_d;
    let nan = T::from_f64(f64::NAN);
    let mut report = BansalKikuShaliastovichYaronVolatilityLrrAnalytics {
        market_price_of_growth_news_lambda_x: nan,
        market_price_of_volatility_news_lambda_sigma: nan,
        volatility_channel_equity_risk_premium: nan,
        total_bksy_equity_risk_premium: nan,
    };
    if ![gamma, psi, rho, nu, var, vol, phi]
        .iter()
        .all(Real::all_lanes_finite)
        || gamma.val() <= 0.
        || psi.val() <= 0.
        || !(0. ..1.).contains(&rho.val())
        || !(0. ..1.).contains(&nu.val())
        || var.val() < 0.
        || vol.val() < 0.
        || phi.val() < 0.
    {
        return report;
    }
    // At zero spot variance the remaining premium is purely variance news.
    let k = T::from_f64(0.99);
    let growth = T::from_f64(0.045);
    let risk = long_run_risk(
        &BansalYaronLongRunRisksSpec {
            relative_risk_aversion_gamma: gamma,
            elasticity_intertemporal_sub_psi: psi,
            campbell_shiller_kappa1: k,
            growth_persistence_rho_x: rho,
            volatility_persistence_nu_sigma: nu,
            growth_shock_scale_phi_e: growth,
            baseline_consumption_vol_sigma: T::zero(),
            vol_of_vol_sigma_w: vol,
        },
        phi,
    );
    let beta_e = (phi - T::one() / psi) * k * growth / (-k).mul_add(rho, T::one());
    report.market_price_of_growth_news_lambda_x = risk.lambda_e;
    report.market_price_of_volatility_news_lambda_sigma = risk.lambda_w;
    report.volatility_channel_equity_risk_premium = risk.premium * 12.;
    report.total_bksy_equity_risk_premium =
        ((gamma + beta_e * risk.lambda_e) * var + risk.premium) * 12.;
    report
}

/// Input specification for the Barro (2006, *Quarterly Journal of Economics*
/// 121(3), 823–866, "Rare Disasters and Asset Markets in the Twentieth
/// Century") & Rietz (1988) Rare Macroeconomic Disaster SDF with Partial
/// Sovereign Default.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BarroRietzRareDisasterSdfSpec<T: Real> {
    /// Annual macroeconomic disaster probability.
    pub disaster_probability_p: T,
    /// Fractional consumption contraction during a disaster, in [0, 1).
    pub disaster_contraction_fraction_b: T,
    /// Expected government bill loss conditional on disaster, between zero and b.
    pub sovereign_partial_default_loss_qd: T,
    /// Coefficient of relative risk aversion $\gamma > 0$.
    pub relative_risk_aversion_gamma: T,
    /// Annual consumption growth volatility in normal times.
    pub normal_consumption_volatility_sigma_c: T,
    /// Corporate debt divided by equity.
    pub corporate_leverage_ratio_l: T,
}

/// Analytics returned by [`evaluate_barro_rietz_rare_macro_disaster_partial_default_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BarroRietzRareDisasterSdfAnalytics<T: Real> {
    /// Disaster-state marginal utility jump multiplier $(1 - b)^{-\gamma}$.
    pub disaster_marginal_utility_multiplier: T,
    /// Unlevered Barro (2006, Eq. 13) equity risk premium $r^e - r^f$.
    pub unlevered_barro_equity_risk_premium: T,
    /// Levered equity risk premium $(1 + \ell_{\text{lev}})(r^e - r^f)$.
    pub levered_barro_equity_risk_premium: T,
    /// Disaster-induced downward shift in the real government bill rate (in bps).
    pub disaster_safe_rate_precautionary_depression_bps: T,
}

/// Fixed contraction and default size in [Barro (2006), (12)–(13)](https://barro.scholars.harvard.edu/sites/g/files/omnuum5936/files/barro/files/equity_premium_12-1-05_0.pdf#page=14).
/// The premium is over expected bill returns, with expected loss qd
/// conditional on a disaster. The bill-rate depression is positive.
pub fn evaluate_barro_rietz_rare_macro_disaster_partial_default_sdf<T: Real>(
    spec: &BarroRietzRareDisasterSdfSpec<T>,
) -> BarroRietzRareDisasterSdfAnalytics<T> {
    let p = spec.disaster_probability_p;
    let b = spec.disaster_contraction_fraction_b;
    let loss = spec.sovereign_partial_default_loss_qd;
    let gamma = spec.relative_risk_aversion_gamma;
    let sigma = spec.normal_consumption_volatility_sigma_c;
    let leverage = spec.corporate_leverage_ratio_l;
    let nan = T::from_f64(f64::NAN);
    let valid = [b, gamma].iter().all(Real::all_lanes_finite)
        && (0. ..1.).contains(&b.val())
        && gamma.val() > 0.;
    let jump = if valid { -gamma * (-b).ln_1p() } else { nan };
    let premium = |exposure: T| {
        if !valid
            || !p.all_lanes_finite()
            || !loss.all_lanes_finite()
            || !(0. ..=1.).contains(&p.val())
            || !(0. ..=b.val()).contains(&loss.val())
        {
            nan
        } else if jump.val() < 700. {
            p * exposure * jump.exp_m1()
        } else {
            // The state multiplier can overflow before weighting by probability.
            let weight = ScaledJetCoeff::from_log_product(1., jump.val());
            T::sum_products(&[(weight, [p, exposure, (jump - jump.val()).exp()])]) - p * exposure
        }
    };
    let unlevered = if sigma.val() >= 0. && sigma.all_lanes_finite() {
        gamma * sigma * sigma + premium(b - loss)
    } else {
        nan
    };
    BarroRietzRareDisasterSdfAnalytics {
        disaster_marginal_utility_multiplier: jump.exp(),
        unlevered_barro_equity_risk_premium: unlevered,
        levered_barro_equity_risk_premium: if leverage.val() >= 0. && leverage.all_lanes_finite() {
            (T::one() + leverage) * unlevered
        } else {
            nan
        },
        disaster_safe_rate_precautionary_depression_bps: premium(T::one() - loss) * 10_000.,
    }
}

/// Fiscal state in Croce, Kung, Nguyen & Schmid (2012), “Fiscal Policies and Asset Prices”.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CroceKungNguyenSchmidFiscalSdfConfig<T: Real> {
    /// Public debt-to-GDP ratio $B_t / Y_t$.
    pub public_debt_to_gdp: T,
    /// Corporate tax rate.
    pub distortionary_tax_rate: T,
    /// Quarterly persistence of public debt relative to output.
    pub fiscal_smoothing_persistence: T,
    /// Nonnegative standard deviation of the fiscal innovation.
    pub fiscal_policy_shock_volatility: T,
    /// Epstein-Zin preference for early resolution of uncertainty $\gamma - 1/\psi > 0$.
    pub early_resolution_preference_wedge: T,
}

/// Equilibrium quantities requiring additional investment and consumption dynamics.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CroceKungNguyenSchmidFiscalSdfReport<T: Real> {
    /// Long-run consumption growth volatility amplification induced by tax-smoothing uncertainty.
    pub long_run_fiscal_risk_amplification: T,
    /// Tax-distortion depression of Tobin's marginal $q$.
    pub tax_adjusted_tobins_q: T,
    /// Equilibrium equity risk premium (in bps) including the fiscal tax-uncertainty channel.
    pub fiscal_augmented_equity_premium_bps: T,
    /// Sovereign debt-sustainability precautionary interest-rate wedge (in bps).
    pub fiscal_precautionary_rate_wedge_bps: T,
    /// Unavailable equity premiums across four debt-smoothing scenarios.
    pub tax_smoothing_horizon_erp_bps: [T; 4],
}

impl<T: Real> CroceKungNguyenSchmidFiscalSdfConfig<T> {
    /// [Croce et al. (13)–(15)](https://red-files-public.s3.amazonaws.com/meetpapers/2012/paper_565.pdf#page=24).
    /// Project quarterly debt/output given the government's response and
    /// signed consumption-growth gap. Use realized growth minus trend for
    /// short-run smoothing, trend minus expected growth for long-run smoothing.
    pub fn try_debt_to_gdp_after_policy(
        &self,
        response: T,
        growth_gap: T,
    ) -> Result<T, ModelsError> {
        let rho = self.fiscal_smoothing_persistence;
        let debt = self.public_debt_to_gdp;
        if ![debt, rho, response, growth_gap]
            .iter()
            .all(Real::all_lanes_finite)
            || !(0. ..1.).contains(&rho.val())
            || response.val() < 0.
        {
            return Err(ModelsError::InvalidInput("invalid debt policy inputs"));
        }
        TapeScope::rollback_on_err(|| {
            let one = ScaledJetCoeff::from_f64(1.);
            let projected = T::sum_products(&[(one, [debt, rho]), (one, [response, growth_gap])]);
            projected
                .all_lanes_finite()
                .then_some(projected)
                .ok_or(ModelsError::InvalidInput("unrepresentable debt projection"))
        })
    }
}

/// The fiscal state alone does not determine consumption dynamics, a
/// return covariance or the investment rate needed for q in equation (9).
/// The isolated fiscal shock has no precautionary effect at zero variance.
/// For the debt rule use [the projection](CroceKungNguyenSchmidFiscalSdfConfig::try_debt_to_gdp_after_policy).
pub fn evaluate_croce_kung_nguyen_schmid_fiscal_uncertainty_sdf<T: Real>(
    cfg: &CroceKungNguyenSchmidFiscalSdfConfig<T>,
) -> CroceKungNguyenSchmidFiscalSdfReport<T> {
    let nan = T::from_f64(f64::NAN);
    CroceKungNguyenSchmidFiscalSdfReport {
        long_run_fiscal_risk_amplification: nan,
        tax_adjusted_tobins_q: nan,
        fiscal_augmented_equity_premium_bps: nan,
        fiscal_precautionary_rate_wedge_bps: if cfg.fiscal_policy_shock_volatility.val() == 0. {
            T::zero()
        } else {
            nan
        },
        tax_smoothing_horizon_erp_bps: [nan; 4],
    }
}

/// Configuration for the Gourio (2012, *American Economic Review* 102(6), 2734-2766)
/// time-varying rare disaster probability, RBC investment & credit spread SDF model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GourioDisasterBusinessCycleSdfConfig<S> {
    /// Annual disaster probability, including the zero-risk limit.
    pub disaster_arrival_probability: S,
    /// Fractional capital loss in a disaster, in [0, 1).
    pub disaster_capital_destruction_fraction: S,
    /// Epstein-Zin relative risk aversion $\gamma > 0$ (e.g. 6.5).
    pub epstein_zin_risk_aversion: S,
    /// Intertemporal elasticity of substitution $\psi_{\text{IES}} > 0$ (e.g. 1.8).
    pub intertemporal_elasticity_psi: S,
    /// Market debt as a share of enterprise value, in [0, 1).
    pub corporate_leverage_ratio: S,
}

/// Output report for [`evaluate_gourio_time_varying_disaster_business_cycle_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GourioDisasterBusinessCycleSdfReport<S> {
    /// Normalized annual disaster probability under the pricing measure.
    pub risk_neutral_disaster_intensity: S,
    /// Reduction in investment/capital, in bp, relative to a no-disaster baseline.
    pub rbc_investment_contraction_bps: S,
    /// Annual expected equity return relative to the risk-free gross return, in bp.
    pub countercyclical_equity_premium_bps: S,
    /// Annual log yield spread of senior zero-coupon debt, in bp.
    pub corporate_disaster_credit_spread_bps: S,
}

impl<S: Real> GourioDisasterBusinessCycleSdfConfig<S> {
    /// [Gourio, section 2, equations (2)–(3)](https://faculty.econ.ucdavis.edu/faculty/kdsalyer/LECTURES/Ecn235a/PresentationPapersF11/guorio_risk_cycles.pdf#page=9).
    /// In the linear production example, hold the distribution of future
    /// probabilities fixed. Current disaster risk scales the ratio of
    /// saving to consumption by the certainty equivalent raised to ψ−1.
    pub fn try_ak_investment_contraction_bps(
        &self,
        productivity: S,
        depreciation: S,
        no_disaster_investment_rate: S,
    ) -> Result<S, ModelsError> {
        let p = self.disaster_arrival_probability;
        let b = self.disaster_capital_destruction_fraction;
        let gamma = self.epstein_zin_risk_aversion;
        let psi = self.intertemporal_elasticity_psi;
        let i = no_disaster_investment_rate;
        if ![p, b, gamma, psi, productivity, depreciation, i]
            .iter()
            .all(Real::all_lanes_finite)
            || !(0. ..=1.).contains(&p.val())
            || !(0. ..1.).contains(&b.val())
            || gamma.val() <= 0.
            || psi.val() <= 0.
            || !(0. ..1.).contains(&depreciation.val())
            || i.val() < 0.
            || productivity.val() <= i.val()
        {
            return Err(ModelsError::InvalidInput("invalid AK investment baseline"));
        }
        TapeScope::rollback_on_err(|| {
            let log_recovery = (-b).ln_1p();
            let jump = (S::one() - gamma) * log_recovery;
            let log_ce = if jump.val() > 650. {
                // Factor out the loss state before exponentiating.
                if p.val() == 0. && !p.has_nonzero_derivative_lanes() {
                    S::zero()
                } else {
                    log_recovery + (p + (S::one() - p) * (-jump).exp()).ln() / (S::one() - gamma)
                }
            } else {
                p * log_recovery
                    * ql_math::ou_moments::decay_ratio(-jump)
                    * ql_math::ou_moments::log_ratio(p * jump.exp_m1())
            };
            let shift = (psi - S::one()) * log_ce;
            let saved = S::one() - depreciation + i;
            let consumed = productivity - i;
            let change = -mul_ratio(
                saved * shift.exp_m1(),
                consumed,
                saved * shift.exp() + consumed,
            ) * 10_000.;
            change
                .all_lanes_finite()
                .then_some(change)
                .ok_or(ModelsError::InvalidInput(
                    "unrepresentable AK investment change",
                ))
        })
    }
}

/// [Gourio, sections 2 and 5.1](https://faculty.econ.ucdavis.edu/faculty/kdsalyer/LECTURES/Ecn235a/PresentationPapersF11/guorio_risk_cycles.pdf#page=9).
/// One annual period, proportional capital and output losses, independent
/// continuation risk. The pricing kernel rises by (1−b)^(−γ) in the loss
/// state. Split the capital claim between senior debt and limited-liability
/// equity with no bankruptcy costs. Investment requires [a baseline](GourioDisasterBusinessCycleSdfConfig::try_ak_investment_contraction_bps)
/// except at unit EIS or without a loss.
pub fn evaluate_gourio_time_varying_disaster_business_cycle_sdf<S: Real>(
    cfg: &GourioDisasterBusinessCycleSdfConfig<S>,
) -> GourioDisasterBusinessCycleSdfReport<S> {
    let p = cfg.disaster_arrival_probability;
    let b = cfg.disaster_capital_destruction_fraction;
    let gamma = cfg.epstein_zin_risk_aversion;
    let psi = cfg.intertemporal_elasticity_psi;
    let debt = cfg.corporate_leverage_ratio;
    let (one, zero, nan) = (S::one(), S::zero(), S::from_f64(f64::NAN));
    let mut report = GourioDisasterBusinessCycleSdfReport {
        risk_neutral_disaster_intensity: nan,
        rbc_investment_contraction_bps: nan,
        countercyclical_equity_premium_bps: nan,
        corporate_disaster_credit_spread_bps: nan,
    };
    if ![p, b, gamma].iter().all(Real::all_lanes_finite)
        || !(0. ..=1.).contains(&p.val())
        || !(0. ..1.).contains(&b.val())
        || gamma.val() <= 0.
    {
        return report;
    }
    let log_discount = gamma * (-b).ln_1p();
    let normal = (one - p) * log_discount.exp();
    let mass = p + normal;
    let (q, survival, excess) = if mass.val() == 0. {
        (zero, one, zero)
    } else {
        (
            p / mass,
            normal / mass,
            -p * (one - p) * log_discount.exp_m1() / mass,
        )
    };
    report.risk_neutral_disaster_intensity = q;
    if psi.val() == 1. || p.val() == 0. || b.val() == 0. {
        report.rbc_investment_contraction_bps = zero;
    }
    if !(0. ..1.).contains(&debt.val()) || !debt.all_lanes_finite() {
        return report;
    }
    // Price debt in units of the no-disaster asset payoff. In default
    // equity pays only on survival, so its fair gross multiple is 1/Q(survival).
    let value = (one - b) + survival * b;
    let equity = (one - debt) * value;
    let gap = survival * b - equity;
    let (premium, spread) = if gap.val() > 0. {
        (
            excess / survival,
            (q * gap / (survival * debt * value)).ln_1p(),
        )
    } else {
        (excess * b / equity, zero)
    };
    report.countercyclical_equity_premium_bps = premium * 10_000.;
    report.corporate_disaster_credit_spread_bps = spread * 10_000.;
    report
}

/// Sticky variance beliefs in Lochstoer & Muir (2022), *Journal of Finance* 77(2), 1055–1096.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LochstoerMuirVolatilityExpectationsSdfConfig<S> {
    /// Rational objective conditional variance `sigma_t^2` (annualized, e.g. 0.036).
    pub objective_conditional_variance: S,
    /// Lagged subjective variance belief `hat_sigma_{t-1}^2` (annualized, e.g. 0.025).
    pub lagged_subjective_variance: S,
    /// Weight on the latest conditional variance, between zero and one.
    pub sticky_updating_gain: S,
    /// Subjective minus objective persistence, (1−gain)(1−ρ).
    pub extrapolative_persistence_wedge: S,
    /// Representative agent effective risk aversion `gamma_ra` (e.g. 3.8).
    pub effective_risk_aversion: S,
}

/// Output report for [`evaluate_lochstoer_muir_slow_moving_volatility_expectations_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LochstoerMuirVolatilityExpectationsSdfReport<S> {
    /// Updated subjective variance expectation `hat_sigma_t^2` (annualized).
    pub subjective_variance_belief: S,
    /// Subjective-rational variance belief wedge `hat_sigma_t^2 - sigma_t^2`.
    pub variance_belief_wedge: S,
    /// Slope of the next quarter’s annualized expected log excess return on current objective variance.
    pub short_horizon_return_slope: S,
    /// Expected annualized log excess return over the next 24 months, in percent.
    pub medium_horizon_expected_return_pct: S,
}

/// [Lochstoer & Muir, equations (4)–(12), Table 4](https://jhfinance.web.unc.edu/wp-content/uploads/sites/12369/2019/11/2020_VolUnderreaction_Blind.pdf#page=13).
/// Exponential smoothing gives the new belief. The persistence wedge
/// identifies ρ from (7), except at full updating, where we use Table
/// 4’s .82. The monthly calibration uses EIS 2.87, mean variance .0018,
/// volatility of variance .0024 and κ=.97^(1/12). For the return
/// innovation see [equation (13) in the September 2019 draft](https://sites.insead.edu/facultyresearch/research/file.cfm?fid=65651#page=16).
pub fn evaluate_lochstoer_muir_slow_moving_volatility_expectations_sdf<S: Real>(
    cfg: &LochstoerMuirVolatilityExpectationsSdfConfig<S>,
) -> LochstoerMuirVolatilityExpectationsSdfReport<S> {
    let current = cfg.objective_conditional_variance;
    let prior = cfg.lagged_subjective_variance;
    let gain = cfg.sticky_updating_gain;
    let delta = cfg.extrapolative_persistence_wedge;
    let gamma = cfg.effective_risk_aversion;
    let nan = S::from_f64(f64::NAN);
    let mut report = LochstoerMuirVolatilityExpectationsSdfReport {
        subjective_variance_belief: nan,
        variance_belief_wedge: nan,
        short_horizon_return_slope: nan,
        medium_horizon_expected_return_pct: nan,
    };
    if ![current, prior, gain].iter().all(Real::all_lanes_finite)
        || current.val() < 0.
        || prior.val() < 0.
        || !(0. ..=1.).contains(&gain.val())
    {
        return report;
    }
    let sticky = S::one() - gain;
    let mut subjective = gain.mul_add(current, sticky * prior);
    report.subjective_variance_belief = subjective;
    report.variance_belief_wedge = sticky * (prior - current);
    if ![gamma, delta].iter().all(Real::all_lanes_finite)
        || gamma.val() <= 0.
        || delta.val() < 0.
        || delta.val() > sticky.val()
        || gain.val() == 0.
    {
        return report;
    }
    let rho = if sticky.val() == 0. {
        S::from_f64(0.82)
    } else {
        S::one() - delta / sticky
    };
    let k = 0.97_f64.powf(1. / 12.);
    let theta = (S::one() - gamma) / (1. - 1. / 2.87);
    let a = rho * (gamma - 1.) * (0.5 * (1. - 1. / 2.87)) / (S::one() - (sticky + gain * rho) * k);
    let correction = gain * a * k;
    // The innovation in κ pd(t+1) has loading κ A (1−φ) on variance news.
    let innovation = correction * 0.0024;
    let convexity = (S::from_f64(0.5) - theta) * innovation * innovation * 12.;
    let slope = gamma - 0.5;
    let mean = S::from_f64(0.0018 * 12.);
    let (mut objective, mut dp, mut ds) = (current, S::one(), gain);
    let (mut quarter, mut two_years) = (S::zero(), S::zero());
    for month in 0..24 {
        two_years += slope * subjective + convexity - correction * (objective - subjective);
        if month < 3 {
            quarter += slope * ds - correction * (dp - ds);
            dp *= rho;
            ds = sticky * ds + gain * dp;
        }
        objective = mean + rho * (objective - mean);
        subjective = sticky * subjective + gain * objective;
    }
    report.short_horizon_return_slope = quarter / 3.;
    report.medium_horizon_expected_return_pct = two_years * (100. / 24.);
    report
}

/// Conditional household risk in Constantinides and Ghosh (2017),
/// "Asset Pricing with Countercyclical Household Consumption Risk".
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConstantinidesGhoshHouseholdSkewnessSdfConfig<S> {
    /// Aggregate consumption growth volatility `sigma_c` (annualized, e.g. 0.018).
    pub aggregate_consumption_volatility: S,
    /// Annual cross-sectional SD of log household growth relative to aggregate growth.
    pub household_dispersion_volatility: S,
    /// Nonnegative magnitude of the negative third central moment of annual
    /// log relative growth, in cubed log units. Multiply absolute standardized
    /// skewness by the cube of household dispersion to obtain this input.
    pub negative_household_skewness_intensity: S,
    /// Epstein-Zin relative risk aversion `gamma_ez` (e.g. 8.5).
    pub relative_risk_aversion: S,
    /// Persistence alone does not determine the innovation variance of household risk.
    pub long_run_growth_persistence: S,
}

/// Output report for [`evaluate_constantinides_ghosh_household_skewness_lrr_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConstantinidesGhoshHouseholdSkewnessSdfReport<S> {
    /// Conditional annual log kernel volatility at fixed cross-sectional risk.
    pub pricing_kernel_volatility: S,
    /// Zero without skewness. Otherwise requires the equity loading on household risk.
    pub household_skewness_premium_bps: S,
    /// Total equilibrium equity risk premium (bps/yr).
    pub total_equity_risk_premium_bps: S,
    /// Reduction in the annual log risk-free rate from the conditional household distribution, in bp.
    pub precautionary_rf_compression_bps: S,
}

/// [Constantinides & Ghosh, equations (4)–(6) and (D.4)](https://www.concordia.ca/content/dam/jmsb/docs/seminars/Asset-Pricing.pdf#page=11).
/// Condition on household risk for one year and use the power-utility
/// restriction. For equal Gaussian jump sizes, invert the conditional
/// variance and third moment to get the common jump variance x and
/// combined Poisson intensity. A zero third moment gives the Gaussian
/// limit. Zero dispersion requires a zero third moment and gives zero
/// compression. Equity premia also need return exposures and the
/// innovation law of the household risk state.
pub fn evaluate_constantinides_ghosh_household_skewness_lrr_sdf<S: Real>(
    cfg: &ConstantinidesGhoshHouseholdSkewnessSdfConfig<S>,
) -> ConstantinidesGhoshHouseholdSkewnessSdfReport<S> {
    let aggregate = cfg.aggregate_consumption_volatility;
    let dispersion = cfg.household_dispersion_volatility;
    let third = cfg.negative_household_skewness_intensity;
    let gamma = cfg.relative_risk_aversion;
    let nan = S::from_f64(f64::NAN);
    let valid = |x: S| x.val() >= 0. && x.all_lanes_finite();
    let kernel = if valid(aggregate) && valid(gamma) {
        gamma * aggregate
    } else {
        nan
    };
    let consistent = valid(dispersion)
        && valid(gamma)
        && valid(third)
        && (dispersion.val() > 0. || third.val() == 0.);
    let compression = if consistent {
        // r = −third central moment / variance = x(12+x)/(8+2x).
        let r = if dispersion.val() == 0. {
            S::zero()
        } else {
            third / dispersion / dispersion
        };
        let root = ql_math::scaled_math::hypot(r - 2., S::from_f64(32_f64.sqrt()));
        let x = if r.val() < 6. {
            r * 8. / (S::from_f64(6.) - r + root)
        } else {
            r - 6. + root
        };
        // Split λ expm1(a x) into the Gaussian term and a correction
        // proportional to the third moment. This keeps the mixed
        // sensitivity to dispersion and the third moment at x≈0.
        let a = gamma * (gamma + 1.) * 0.5;
        let rate = a * (a * ql_math::ou_moments::decay_moment2(-a * x) - 0.25) / (x * 0.125 + 1.5);
        (a * dispersion * dispersion + third * rate) * 10_000.
    } else {
        nan
    };
    let no_skew = consistent && (third.val() == 0. || gamma.val() == 0.);
    let deterministic = consistent
        && valid(aggregate)
        && (gamma.val() == 0. || (dispersion.val() == 0. && aggregate.val() == 0.));
    ConstantinidesGhoshHouseholdSkewnessSdfReport {
        pricing_kernel_volatility: kernel,
        household_skewness_premium_bps: if no_skew { S::zero() } else { nan },
        total_equity_risk_premium_bps: if deterministic { S::zero() } else { nan },
        precautionary_rf_compression_bps: compression,
    }
}

/// Configuration for the Veronesi (1999) Bayesian dividend-growth regime learning
/// asset pricing model (*Review of Financial Studies* 12(5), 975–1007).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VeronesiBayesianLearningSdfConfig<S: Real> {
    /// Posterior probability of the high-growth state.
    pub high_growth_posterior_prob: S,
    /// Dividend drift in the high-growth state $\theta_H$.
    pub high_state_growth_rate: S,
    /// Dividend drift in the low state, at most the high-state drift.
    pub low_state_growth_rate: S,
    /// Dividend signal volatility $\sigma_D > 0$.
    pub dividend_signal_volatility: S,
    /// Sum of the high-to-low and low-to-high transition intensities.
    pub regime_switching_intensity: S,
    /// Coefficient of absolute risk aversion.
    pub investor_risk_aversion: S,
}

/// Report for the Veronesi (1999) Bayesian regime-learning equilibrium SDF model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VeronesiBayesianLearningSdfReport<S: Real> {
    /// Filtered expected dividend growth $\hat{\mu}_t = \pi_t \theta_H + (1 - \pi_t)\theta_L$.
    pub filtered_expected_growth: S,
    /// Bayesian state uncertainty $\pi_t (1 - \pi_t) (\theta_H - \theta_L) / \sigma_D$.
    pub posterior_belief_volatility: S,
    /// Risk-aversion amplification relative to the risk-neutral price reaction.
    pub bad_news_in_good_times_amplification: S,
    /// Unavailable without the equilibrium price and the two value-function slopes.
    pub learning_induced_equity_premium_bps: S,
}

/// [Veronesi (1999), Lemma 1, Propositions 4–5](http://pietroveronesi.org/research/volat.pdf#page=7).
/// A common dividend signal updates the two drift probabilities.
/// The price response also depends on the safe rate and the solution
/// of equations (11)–(12). The filter alone does not price returns.
pub fn evaluate_veronesi_bayesian_regime_learning_sdf<S: Real>(
    cfg: &VeronesiBayesianLearningSdfConfig<S>,
) -> VeronesiBayesianLearningSdfReport<S> {
    let pi = cfg.high_growth_posterior_prob;
    let sigma = cfg.dividend_signal_volatility;
    let low = cfg.low_state_growth_rate;
    let high = cfg.high_state_growth_rate;
    let gamma = cfg.investor_risk_aversion;
    let nan = S::from_f64(f64::NAN);
    let valid = [pi, low, high].iter().all(Real::all_lanes_finite)
        && (0. ..=1.).contains(&pi.val())
        && high.val() >= low.val();
    let unit = ScaledJetCoeff::from_f64(1.);
    let growth = if valid {
        S::sum_products(&[(unit, [pi, high]), (unit, [S::one() - pi, low])])
    } else {
        nan
    };
    let belief = if valid && sigma.val() > 0. && sigma.all_lanes_finite() {
        let w = pi * (S::one() - pi);
        if (high.val() - low.val()).is_finite() {
            mul_ratio(w, high - low, sigma)
        } else {
            mul_ratio(w, high, sigma) - mul_ratio(w, low, sigma)
        }
    } else {
        nan
    };
    let neutral = gamma.val() == 0.;
    let known = valid && (pi.val() == 0. || pi.val() == 1. || high.val() == low.val());
    VeronesiBayesianLearningSdfReport {
        filtered_expected_growth: growth,
        posterior_belief_volatility: belief,
        bad_news_in_good_times_amplification: if neutral || known { S::one() } else { nan },
        learning_induced_equity_premium_bps: if neutral { S::zero() } else { nan },
    }
}

/// Monthly long-run risk calibration in Bansal, Kiku & Yaron (2012),
/// *Critical Finance Review* 1, 183–221.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BansalKikuYaronLrrConfig<S: Real> {
    /// Monthly expected growth persistence in [0, 1).
    pub expected_growth_persistence_rho: S,
    /// Monthly conditional variance persistence in [0, 1).
    pub stochastic_volatility_persistence_nu: S,
    /// Epstein–Zin relative risk aversion $\gamma > 0$ (e.g., `7.5`).
    pub risk_aversion_gamma: S,
    /// Elasticity of intertemporal substitution $\psi_{\text{EIS}} > 0$ (e.g., `1.5`).
    pub intertemporal_substitution_psi: S,
    /// Dividend cash-flow leverage to persistent growth $\phi_d \ge 0$ (e.g., `3.2`).
    pub dividend_leverage_phi: S,
}

/// Output report for [`evaluate_bansal_kiku_yaron_cash_flow_volatility_lrr_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BansalKikuYaronLrrReport<S: Real> {
    /// Log wealth-consumption sensitivity to persistent growth.
    pub wealth_consumption_growth_loading: S,
    /// Annualized covariance premium for long-run growth news, in bp.
    pub long_run_growth_premium_bps: S,
    /// Annualized covariance premium for variance news, in bp.
    pub volatility_of_consumption_premium_bps: S,
    /// Total annualized covariance premium including direct cash-flow risk, in bp.
    pub total_lrr_equity_premium_bps: S,
}

mod bky;

/// [Bansal, Kiku & Yaron (2012), equations (3)–(12), Table 1](https://cfr.ivo-welch.info/published/papers/cfr-005.pdf#page=11).
/// Use the supplied five inputs and the remaining monthly calibration
/// from Table 1. The consumption and dividend claims have separate
/// endogenous linearization points. A missing stationary dividend price
/// leaves the wealth sensitivity available and equity premia undefined.
pub fn evaluate_bansal_kiku_yaron_cash_flow_volatility_lrr_sdf<S: Real>(
    cfg: &BansalKikuYaronLrrConfig<S>,
) -> BansalKikuYaronLrrReport<S> {
    bky::evaluate(cfg)
}

/// Kalman learning in Ai (2010), *Journal of Finance* 65(4), 1333–1367.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AiInformationQualityLrrConfig<S: Real> {
    /// Latent persistent growth mean-reversion speed $\kappa_x > 0$ (e.g., `0.14`).
    pub growth_mean_reversion_kappa: S,
    /// Annual volatility of innovations to latent growth.
    pub latent_growth_volatility: S,
    /// Aggregate observation precision, including the capital signal when pricing wealth.
    pub signal_information_precision: S,
    /// Epstein–Zin relative risk aversion $\gamma > 0$ (e.g., `8.0`).
    pub risk_aversion_gamma: S,
    /// Elasticity of intertemporal substitution $\psi_{\text{EIS}} > 0$ (e.g., `1.5`).
    pub intertemporal_substitution_psi: S,
}

/// Output report for [`evaluate_ai_information_quality_long_run_risk_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AiInformationQualityLrrReport<S: Real> {
    /// Steady-state posterior variance of latent growth.
    pub kalman_posterior_growth_variance: S,
    /// Filtered growth innovation volatility $\sigma_{\hat{x}}=\sqrt{\tau_{\text{info}}}q_{\text{Kalman}}$.
    pub filtered_growth_innovation_vol: S,
    /// Information contribution to the annual aggregate wealth premium in bp.
    pub information_uncertainty_premium_bps: S,
    /// Annual aggregate wealth premium in bp, requiring a technology specification.
    pub ai_equilibrium_equity_premium_bps: S,
}

impl<S: Real> AiInformationQualityLrrConfig<S> {
    /// [Ai, (48)–(51)](https://www.hengjieai.com/uploads/1/0/6/6/106628821/01_information_quality.pdf#page=14).
    /// Log-linear aggregate wealth premium for independent technology
    /// and growth innovations. Supply annual technology volatility and
    /// the positive linearization coefficient κ₁ for the chosen EIS. Precision
    /// includes at least the inverse technology return variance.
    pub fn try_with_technology(
        &self,
        sigma_k: S,
        kappa1: S,
    ) -> Result<AiInformationQualityLrrReport<S>, ModelsError> {
        let gamma = self.risk_aversion_gamma;
        let psi = self.intertemporal_substitution_psi;
        let tau = self.signal_information_precision;
        if ![gamma, psi, tau, sigma_k, kappa1]
            .iter()
            .all(Real::all_lanes_finite)
            || gamma.val() <= 0.
            || psi.val() <= 0.
            || sigma_k.val() <= 0.
            || kappa1.val() <= 0.
            || tau.val() * sigma_k.val() * sigma_k.val() < 1. - 2. * f64::EPSILON
        {
            return Err(ModelsError::InvalidInput(
                "incompatible growth and capital signals",
            ));
        }
        TapeScope::rollback_on_err(|| {
            let mut r = evaluate_ai_information_quality_long_run_risk_sdf(self);
            let q = r.kalman_posterior_growth_variance;
            let info = mul_ratio(gamma - 1., q, self.growth_mean_reversion_kappa + kappa1);
            let total = gamma * sigma_k * sigma_k + info;
            r.information_uncertainty_premium_bps = info * 10_000.;
            r.ai_equilibrium_equity_premium_bps = total * 10_000.;
            if ![
                q,
                r.filtered_growth_innovation_vol,
                r.information_uncertainty_premium_bps,
                r.ai_equilibrium_equity_premium_bps,
            ]
            .iter()
            .all(Real::all_lanes_finite)
            {
                return Err(ModelsError::InvalidInput(
                    "unrepresentable technology premium",
                ));
            }
            Ok(r)
        })
    }
}

/// Ai (2010), equations (19)–(20), with independent innovations and
/// aggregate precision. The filter identifies variance and innovation
/// volatility. Use [the technology model](AiInformationQualityLrrConfig::try_with_technology)
/// to identify the wealth premium.
#[inline]
pub fn evaluate_ai_information_quality_long_run_risk_sdf<S: Real>(
    cfg: &AiInformationQualityLrrConfig<S>,
) -> AiInformationQualityLrrReport<S> {
    let kap = cfg.growth_mean_reversion_kappa;
    let sig_x = cfg.latent_growth_volatility;
    let tau_i = cfg.signal_information_precision;
    let nan = S::from_f64(f64::NAN);
    let mut report = AiInformationQualityLrrReport {
        kalman_posterior_growth_variance: nan,
        filtered_growth_innovation_vol: nan,
        information_uncertainty_premium_bps: nan,
        ai_equilibrium_equity_premium_bps: nan,
    };
    if ![kap, sig_x, tau_i].iter().all(Real::all_lanes_finite)
        || kap.val() <= 0.
        || sig_x.val() < 0.
        || tau_i.val() < 0.
    {
        return report;
    }

    // Scale before squaring in 2κq + τq² = σ². The same τq² is the
    // instantaneous innovation variance of the conditional mean.
    let scale = kap.val().max(sig_x.val() * tau_i.val().min(1.).sqrt());
    let k = kap / scale;
    let inverse = ScaledJetCoeff::from_f64(1.) / scale;
    let signal = S::sum_products(&[(inverse * inverse, [tau_i, sig_x, sig_x])]);
    let factor = S::one() / ((k * k + signal).sqrt() + k);
    let q_kalman = S::sum_products(&[(inverse, [sig_x, sig_x, factor])]);
    // The volatility can be representable even when the variance rounds to zero.
    let sig_xhat = if tau_i.val() == 0. {
        S::zero()
    } else {
        S::sum_products(&[(inverse, [sig_x, sig_x, factor, tau_i.sqrt()])])
    };

    report.kalman_posterior_growth_variance = q_kalman;
    report.filtered_growth_innovation_vol = sig_xhat;
    if cfg.risk_aversion_gamma.val() == 1. || sig_x.val() == 0. {
        report.information_uncertainty_premium_bps = S::zero();
    }
    report
}

/// Configuration for the Cecchetti, Lam & Mark (1990, *American Economic Review*, 80(3), 398–418)
/// Markov-switching endowment growth and equilibrium mean-reversion in asset prices model
/// (`evaluate_cecchetti_lam_mark_markov_switching_dividend_sdf`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CecchettiLamMarkMarkovSwitchingConfig<S> {
    /// Expansion-state log growth $\mu_{\text{high}}$ (e.g., 0.028).
    pub expansion_growth_rate: S,
    /// Contraction-state log growth $\mu_{\text{low}}$ (e.g., -0.035).
    pub contraction_growth_rate: S,
    /// Expansion persistence probability $p \in (0, 1)$ (e.g., 0.92).
    pub expansion_persistence_prob: S,
    /// Contraction persistence probability $q \in (0, 1)$ (e.g., 0.68).
    pub contraction_persistence_prob: S,
    /// Representative agent relative risk aversion $\gamma_{\text{RRA}} > 0$ (e.g., 4.2).
    pub relative_risk_aversion_gamma: S,
}

/// Output report for [`evaluate_cecchetti_lam_mark_markov_switching_dividend_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CecchettiLamMarkMarkovSwitchingReport<S> {
    /// Expansion-state price-dividend ratio $P_t / D_t$.
    pub expansion_price_dividend_ratio: S,
    /// Contraction-state price-dividend ratio $P_t / D_t$.
    pub contraction_price_dividend_ratio: S,
    /// Lag-one autocorrelation of stationary returns, zero for deterministic returns.
    pub equilibrium_return_autocorrelation: S,
    /// Stationary mean arithmetic return above the state-specific risk-free return (bps).
    pub markov_regime_equity_premium_bps: S,
}

/// A two-state Cecchetti–Lam–Mark Lucas tree. The next observed state
/// fixes log consumption and dividend growth, with no within-state shock.
/// The discount factor is 0.96. Inputs outside the stated domain or a
/// nonconvergent discounted dividend stream give NaN report fields.
#[inline]
pub fn evaluate_cecchetti_lam_mark_markov_switching_dividend_sdf<S: Real>(
    cfg: &CecchettiLamMarkMarkovSwitchingConfig<S>,
) -> CecchettiLamMarkMarkovSwitchingReport<S> {
    let (mu_h, mu_l) = (cfg.expansion_growth_rate, cfg.contraction_growth_rate);
    let (p, q) = (
        cfg.expansion_persistence_prob,
        cfg.contraction_persistence_prob,
    );
    let gamma = cfg.relative_risk_aversion_gamma;
    let one = S::one();
    let (exit_h, exit_l) = (one - p, one - q);
    let persistence = p - exit_l;

    // Cecchetti–Lam–Mark Eq. (3), with γ denoting positive risk aversion.
    // Solve v = J (1 + v), J_ij = β P_ij exp((1−γ) μ_j).
    // For nonnegative J, I−J must have positive principal minors.
    let log_beta = scaled_ln(ScaledJetCoeff::from_f64(0.96));
    let kernel = |mu: S| {
        let log_g = lucas_log_kernel(log_beta, mu, gamma, S::zero());
        (log_g.exp(), -log_g.exp_m1())
    };
    let (g_h, gap_h) = kernel(mu_h);
    let (g_l, gap_l) = kernel(mu_l);
    let diag_h = p.mul_add(gap_h, exit_h);
    let diag_l = q.mul_add(gap_l, exit_l);
    // Expand around unit growth so that a small perpetuity spread
    // survives even when both one-step factors round to one.
    let det = if g_h.val() <= g_l.val() {
        gap_h.mul_add(diag_l, exit_h * g_h * gap_l)
    } else {
        gap_l.mul_add(diag_h, exit_l * g_l * gap_h)
    };
    if !(p.val() > 0.
        && p.val() < 1.
        && q.val() > 0.
        && q.val() < 1.
        && gamma.val() > 0.
        && gamma.val().is_finite()
        && mu_h.val().is_finite()
        && mu_l.val().is_finite()
        && diag_h.val() > 0.
        && diag_l.val() > 0.
        && det.val() > 0.)
    {
        let nan = S::from_f64(f64::NAN);
        return CecchettiLamMarkMarkovSwitchingReport {
            expansion_price_dividend_ratio: nan,
            contraction_price_dividend_ratio: nan,
            equilibrium_return_autocorrelation: nan,
            markov_regime_equity_premium_bps: nan,
        };
    }

    // Work in units of det, which cancels from each gross return
    // R_ij = exp(μ_j) (1 + v_j) / v_i.
    let cum_h = diag_l + exit_h * g_l;
    let cum_l = diag_h + exit_l * g_h;
    let v_h = p * g_h * cum_h + exit_h * g_l * cum_l;
    let v_l = exit_l * g_h * cum_h + q * g_l * cum_l;
    let gap = mu_h - mu_l;
    let price_gap = persistence * g_l * ((one - gamma) * gap).exp_m1();
    let payoff_gap = gap.exp_m1() * cum_h + price_gap;
    let (dr_h, dr_l) = (payoff_gap / v_h, payoff_gap / v_l);
    let mean_l = (q * cum_l + exit_l * gap.exp() * cum_h) / v_l;
    let mean_gap = (persistence * payoff_gap - price_gap * mean_l) / v_h;

    let pi_h = exit_l / (exit_h + exit_l);
    let pi_l = exit_h / (exit_h + exit_l);
    let (w_h, w_l) = (pi_h * p * exit_h, pi_l * q * exit_l);
    // Total variance and covariance with next period's conditional
    // mean. The common exp(μ_l) cancels from the correlation.
    let scale = dr_h
        .val()
        .abs()
        .max(dr_l.val().abs())
        .max(mean_gap.val().abs());
    let autocorr = if scale == 0. {
        S::zero()
    } else {
        let (h, l, m) = (dr_h / scale, dr_l / scale, mean_gap / scale);
        let between = pi_h * pi_l * m;
        let var = between * m + w_h * h * h + w_l * l * l;
        m * (between * persistence + w_h * h + w_l * l) / var
    };

    // Average each state's E[R] − Rf = −Cov(M,R) / E[M].
    // Retain small state weights even if the relative SDF rounds near zero.
    let log_ratio = -gamma * gap;
    let ratio = log_ratio.exp();
    let premium = -log_ratio.exp_m1()
        * mu_l.exp()
        * (w_h * dr_h / (exit_h + p * ratio) + w_l * dr_l / (q + exit_l * ratio));
    CecchettiLamMarkMarkovSwitchingReport {
        expansion_price_dividend_ratio: v_h / det,
        contraction_price_dividend_ratio: v_l / det,
        equilibrium_return_autocorrelation: autocorr,
        markov_regime_equity_premium_bps: premium * 10_000.,
    }
}
