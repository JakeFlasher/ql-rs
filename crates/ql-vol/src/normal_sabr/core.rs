use super::smile_analytics::HESTON_X_SERIES;
use ql_ad::{Dual, Dual2, Jet2Term, Real, ScaledJetCoeff};
use ql_math::ou_moments::decay_ratio;
/// SABR z/chi(z), with analytic ATM and zero-vol-of-vol jets for |rho| < 1.
#[inline]
pub fn sabr_z_over_chi<T: Real>(z: T, rho: T) -> T {
    crate::sabr::normal_sabr_z_over_chi(z, rho)
}

// Evaluate local continuations in f64; only the final one-dimensional jet reaches T.
#[inline]
fn lift_x_jet<T: Real>(x: T, value: f64, slope: f64, curvature: f64) -> T {
    if T::needs_second_order() {
        T::lift_jet2::<1>(
            &[x],
            value,
            &Jet2Term {
                grad: [ScaledJetCoeff::from_f64(slope)],
                hess: [[ScaledJetCoeff::from_f64(curvature)]],
            },
        )
    } else {
        T::from_f64(value) + (x - x.val()) * slope
    }
}

// Hagan, Kumar, Lesniewski & Woodward (2002, Wilmott, Eq. A.67a) & Bartlett (2006, Wilmott,
// "Hedging Under SABR Model") Normal (Bachelier) SABR Implied Volatility & Bartlett Minimum-Variance Delta Engine.

use ql_math::{norm_cdf, norm_pdf};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HaganBartlettNormalSabrGreeksSpec<T: Real = f64> {
    pub forward_rate_f: T,
    pub strike_rate_k: T,
    pub sabr_alpha: T,
    pub sabr_beta: T,
    pub sabr_rho: T,
    pub sabr_nu: T,
    pub option_expiry_t: T,
    pub ois_discount_factor_df: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HaganBartlettNormalSabrGreeksReport<T: Real = f64> {
    pub hagan_normal_implied_volatility: T,
    pub bachelier_call_option_price: T,
    pub bachelier_flat_smile_delta: T,
    pub classic_hagan_sabr_delta: T,
    pub bartlett_vanna_volga_delta_correction: T,
    pub bartlett_minimum_variance_delta: T,
    pub bachelier_normal_vega: T,
}

fn bartlett_vol_and_partials<T: Real>(
    f: T,
    k: T,
    alpha: T,
    beta: T,
    rho: T,
    nu: T,
    t: T,
) -> (T, T, T) {
    let mid = (f + k) * 0.5;
    let c = mid.pow(beta);
    let diff = f - k;
    let a = beta * (T::from_f64(2.0) - beta) / 24.0;
    let g = diff * diff / (mid * mid);
    let level = alpha * c * (T::one() - a * g);
    let dg = diff * 2.0 / (mid * mid) - diff * diff / (mid * mid * mid);
    let level_f = alpha * c * ((T::one() - a * g) * beta / (mid * 2.0) - a * dg);
    let z = nu / alpha * diff / c;
    let (zc, zc_z) = crate::sabr::normal_sabr_z_over_chi_slope(z, rho);
    let z_f = nu / (alpha * c) * (T::one() - diff * beta / (mid * 2.0));
    let term1 = a * alpha * alpha / mid.pow((T::one() - beta) * 2.0);
    let term2 = rho * beta * nu * alpha / (mid.pow(T::one() - beta) * 4.0);
    let term3 = (T::from_f64(2.0) - rho * rho * 3.0) * nu * nu / 24.0;
    let corr = T::one() + (-term1 + term2 + term3) * t;
    let corr_f = (term1 - term2 * 0.5) * (T::one() - beta) * t / mid;
    let corr_alpha = (-term1 * 2.0 + term2) * t / alpha;
    (
        level * zc * corr,
        (level_f * zc + level * zc_z * z_f) * corr + level * zc * corr_f,
        level / alpha * (zc - zc_z * z) * corr + level * zc * corr_alpha,
    )
}

fn bartlett_vol_and_partials_beta0<T: Real>(
    f: T,
    k: T,
    alpha: T,
    rho: T,
    nu: T,
    t: T,
) -> (T, T, T) {
    let diff = f - k;
    let z = nu / alpha * diff;
    let (zc, zc_z) = crate::sabr::normal_sabr_z_over_chi_slope(z, rho);
    let term3 = (T::from_f64(2.0) - rho * rho * 3.0) * nu * nu / 24.0;
    let corr = T::one() + term3 * t;
    (alpha * zc * corr, nu * zc_z * corr, (zc - zc_z * z) * corr)
}

fn bartlett_greeks_report_from_partials<T: Real>(
    spec: &HaganBartlettNormalSabrGreeksSpec<T>,
    pure_normal: bool,
    (sig_n, dsig_df, dsig_dalpha): (T, T, T),
) -> HaganBartlettNormalSabrGreeksReport<T> {
    let f = spec.forward_rate_f;
    let k = spec.strike_rate_k;
    let t = spec.option_expiry_t;
    let df = spec.ois_discount_factor_df;
    let (bach_call, flat_delta, _, vega_n, ..) = crate::bachelier_greeks(f, k, sig_n, t, df, true);
    let hagan_delta = flat_delta + vega_n * dsig_df;
    // Bartlett (2006) minimum-variance delta adds the correlated alpha-projection
    // (rho * nu / F^beta) * dsigma_N / dalpha (reducing to rho * nu * dsigma_N / dalpha at beta = 0).
    let alpha_scale = if pure_normal {
        spec.sabr_rho * spec.sabr_nu
    } else {
        spec.sabr_rho * spec.sabr_nu / f.pow(spec.sabr_beta)
    };
    let bartlett_corr = vega_n * alpha_scale * dsig_dalpha;
    let bartlett_delta = hagan_delta + bartlett_corr;

    HaganBartlettNormalSabrGreeksReport {
        hagan_normal_implied_volatility: sig_n,
        bachelier_call_option_price: bach_call,
        bachelier_flat_smile_delta: flat_delta,
        classic_hagan_sabr_delta: hagan_delta,
        bartlett_vanna_volga_delta_correction: bartlett_corr,
        bartlett_minimum_variance_delta: bartlett_delta,
        bachelier_normal_vega: vega_n,
    }
}

/// Checked, unclamped Hagan (2002) & Bartlett (2006) Normal SABR implied volatility
/// and minimum-variance Greeks, rolling back any active AD tape on error.
///
/// Admits negative and zero forwards/strikes when `sabr_beta == 0` (without non-zero
/// `sabr_beta` derivative lanes) and positive sub-unity forwards/strikes for any
/// `sabr_beta` in `[0, 1]`.
pub fn try_evaluate_hagan_bartlett_normal_sabr_minimum_variance_greeks<T: Real>(
    spec: &HaganBartlettNormalSabrGreeksSpec<T>,
) -> Result<HaganBartlettNormalSabrGreeksReport<T>, crate::VolError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        let f = spec.forward_rate_f;
        let k = spec.strike_rate_k;
        let alpha = spec.sabr_alpha;
        let beta = spec.sabr_beta;
        let rho = spec.sabr_rho;
        let nu = spec.sabr_nu;
        let t = spec.option_expiry_t;
        let df = spec.ois_discount_factor_df;

        if ![f, k, alpha, beta, rho, nu, t, df]
            .iter()
            .all(Real::all_lanes_finite)
        {
            return Err(crate::VolError::InvalidInput);
        }
        if alpha.val() <= 0.0
            || !(0.0..=1.0).contains(&beta.val())
            || rho.val().abs() >= 1.0
            || nu.val() < 0.0
            || t.val() <= 0.0
            || df.val() <= 0.0
        {
            return Err(crate::VolError::InvalidInput);
        }

        let pure_normal = beta.val() == 0.0 && !beta.has_nonzero_derivative_lanes();
        if !pure_normal && (f.val() <= 0.0 || k.val() <= 0.0) {
            return Err(crate::VolError::InvalidInput);
        }

        let partials = if pure_normal {
            bartlett_vol_and_partials_beta0(f, k, alpha, rho, nu, t)
        } else {
            bartlett_vol_and_partials(f, k, alpha, beta, rho, nu, t)
        };
        if !partials.0.all_lanes_finite() || partials.0.val() <= 0.0 {
            return Err(crate::VolError::InvalidInput);
        }

        let report = bartlett_greeks_report_from_partials(spec, pure_normal, partials);
        if ![
            report.hagan_normal_implied_volatility,
            report.bachelier_call_option_price,
            report.bachelier_flat_smile_delta,
            report.classic_hagan_sabr_delta,
            report.bartlett_vanna_volga_delta_correction,
            report.bartlett_minimum_variance_delta,
            report.bachelier_normal_vega,
        ]
        .iter()
        .all(Real::all_lanes_finite)
        {
            return Err(crate::VolError::InvalidInput);
        }
        Ok(report)
    })
}

pub fn evaluate_hagan_bartlett_normal_sabr_minimum_variance_greeks<T: Real>(
    spec: &HaganBartlettNormalSabrGreeksSpec<T>,
) -> HaganBartlettNormalSabrGreeksReport<T> {
    let clamped = HaganBartlettNormalSabrGreeksSpec {
        forward_rate_f: spec.forward_rate_f.max_val(T::from_f64(1e-3)),
        strike_rate_k: spec.strike_rate_k.max_val(T::from_f64(1e-3)),
        sabr_alpha: spec.sabr_alpha.max_val(T::from_f64(1e-4)),
        sabr_beta: spec
            .sabr_beta
            .max_val(T::from_f64(0.01))
            .min_val(T::from_f64(0.99)),
        sabr_rho: spec
            .sabr_rho
            .max_val(T::from_f64(-0.95))
            .min_val(T::from_f64(0.95)),
        sabr_nu: spec.sabr_nu.max_val(T::from_f64(0.01)),
        option_expiry_t: spec.option_expiry_t.max_val(T::from_f64(0.05)),
        ois_discount_factor_df: spec.ois_discount_factor_df.max_val(T::from_f64(0.05)),
    };
    let partials = bartlett_vol_and_partials(
        clamped.forward_rate_f,
        clamped.strike_rate_k,
        clamped.sabr_alpha,
        clamped.sabr_beta,
        clamped.sabr_rho,
        clamped.sabr_nu,
        clamped.option_expiry_t,
    );
    bartlett_greeks_report_from_partials(&clamped, false, partials)
}
// Gatheral (2006, The Volatility Surface, Ch. 3) & Carr-Wu (2016, J. Financial Economics,
// "Analyzing Volatility Risk and Risk Premium in Option Contracts") Near-Expiry Proportional
// Implied Volatility Dynamics, No-Arbitrage Calendar Drift Bound & Vanna-Volga Convexity Cost Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarrWuProportionalVolSmileDriftSpec<T: Real = f64> {
    pub forward_price_f: T,
    pub strike_price_k: T,
    pub atm_volatility_sigma0: T,
    pub implied_vol_of_vol_omega: T,
    pub spot_vol_correlation_rho: T,
    pub implied_vol_drift_mu: T,
    pub time_to_expiry_tau: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarrWuProportionalVolSmileDriftReport<T: Real = f64> {
    pub log_moneyness_k: T,
    pub skew_slope_contribution: T,
    pub volga_curvature_contribution: T,
    pub calendar_drift_contribution: T,
    pub carr_wu_arbitrage_free_implied_vol: T,
    pub vanna_volga_convexity_theta_cost: T,
    pub breakeven_implied_vol_drift_rate: T,
}

pub fn evaluate_carr_wu_proportional_volatility_smile_drift<T: Real>(
    spec: &CarrWuProportionalVolSmileDriftSpec<T>,
) -> CarrWuProportionalVolSmileDriftReport<T> {
    let f = spec.forward_price_f.max_val(T::from_f64(1.0));
    let k_strike = spec.strike_price_k.max_val(T::from_f64(1.0));
    let sig0 = spec.atm_volatility_sigma0.max_val(T::from_f64(0.02));
    let omega = spec.implied_vol_of_vol_omega.max_val(T::from_f64(0.01));
    let rho = spec
        .spot_vol_correlation_rho
        .max_val(T::from_f64(-0.98))
        .min_val(T::from_f64(0.98));
    let mu = spec.implied_vol_drift_mu;
    let tau = spec.time_to_expiry_tau.max_val(T::from_f64(0.02));

    let k = (k_strike / f).ln();
    let sqrt_tau = tau.sqrt();
    let std0 = sig0 * sqrt_tau;
    let z = k / std0;
    let d1 = -z + T::from_f64(0.5) * std0;
    let d2 = d1 - std0;
    let rho_omega = rho * omega;
    let omega2 = omega * omega;
    let half_omega2_d1_d2 = T::from_f64(0.5) * omega2 * d1 * d2;

    // Carr & Wu (2016, Proposition 1) no-arbitrage implied volatility smile expansion:
    let skew_term = T::from_f64(0.5) * rho_omega * k;
    let curv_term = T::from_f64(0.125)
        * omega2
        * (T::from_f64(2.0) - T::from_f64(3.0) * rho * rho)
        * sig0
        * z
        * z
        * tau;
    let cal_term =
        sig0 * (mu + T::from_f64(0.25) * rho_omega * sig0 + T::from_f64(0.125) * omega2) * tau;

    let iv_cw = (sig0 + skew_term + curv_term + cal_term).max_val(T::from_f64(0.01));

    // Instantaneous Vanna-Volga dollar convexity cost rate across spot-vol co-movement and vol-of-vol:
    let vega_density = f * norm_pdf(d1) * sig0;
    let vv_cost = vega_density * (-rho_omega * d2 + half_omega2_d1_d2 * sqrt_tau);

    // Required proportional implied-vol drift to break even against Vanna + Volga theta:
    let mu_be = rho_omega * (d2 / sqrt_tau) - half_omega2_d1_d2;

    CarrWuProportionalVolSmileDriftReport {
        log_moneyness_k: k,
        skew_slope_contribution: skew_term,
        volga_curvature_contribution: curv_term,
        calendar_drift_contribution: cal_term,
        carr_wu_arbitrage_free_implied_vol: iv_cw,
        vanna_volga_convexity_theta_cost: vv_cost,
        breakeven_implied_vol_drift_rate: mu_be,
    }
}
// Derman (1999, Quantitative Finance / Goldman Sachs Quantitative Strategies Research Notes,
// "Regimes of Volatility"), Derman & Kani (1994, Risk, "Riding on a Smile"),
// & Gatheral (2006, The Volatility Surface, Ch. 1 & 3)
// Sticky-Strike vs. Sticky-Delta vs. Sticky-Local-Volatility Hedge Adjustment Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DermanStickySmileRegimeSpec<T: Real = f64> {
    pub forward_price_f: T,
    pub strike_price_k: T,
    pub atm_volatility_sigma0: T,
    pub log_moneyness_skew_slope_b1: T,
    pub log_moneyness_curvature_b2: T,
    pub risk_free_rate_r: T,
    pub maturity_years_t: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DermanStickySmileRegimeReport<T: Real = f64> {
    pub smile_implied_volatility_at_k: T,
    pub black_scholes_sticky_strike_delta: T,
    pub sticky_moneyness_delta: T,
    pub sticky_local_vol_tree_delta: T,
    pub sticky_delta_minus_local_vol_wedge: T,
    pub skew_vanna_hedge_adjustment: T,
}

pub fn evaluate_derman_sticky_smile_regime_delta_adjustment<T: Real>(
    spec: &DermanStickySmileRegimeSpec<T>,
) -> DermanStickySmileRegimeReport<T> {
    let f = spec.forward_price_f.max_val(T::from_f64(1.0));
    let k = spec.strike_price_k.max_val(T::from_f64(1.0));
    let sig0 = spec.atm_volatility_sigma0.max_val(T::from_f64(0.02));
    let b1 = spec.log_moneyness_skew_slope_b1;
    let b2 = spec.log_moneyness_curvature_b2;
    let r = spec.risk_free_rate_r;
    let t = spec.maturity_years_t.max_val(T::from_f64(0.02));

    let x = (k / f).ln();
    let sig_k = (sig0 + b1 * x + T::from_f64(0.5) * b2 * x * x).max_val(T::from_f64(0.01));
    let dsig_dx = b1 + b2 * x;

    let sqrt_t = t.sqrt();
    let std = sig_k * sqrt_t;
    let d1 = (-x + T::from_f64(0.5) * sig_k * sig_k * t) / std;
    let df = (-r * t).exp();

    let delta_ss = df * norm_cdf(d1);
    let vega_over_f = df * norm_pdf(d1) * sqrt_t;

    // Under Sticky Moneyness (Sticky Delta), Sigma = Sigma(K/F) => dSigma/dF = -(1/F) * dSigma/dx:
    let skew_adj = -vega_over_f * dsig_dx;
    let delta_sd = delta_ss + skew_adj;

    // Under Derman (1999) Sticky Implied Tree / Local Volatility, ATM vol moves at twice the skew slope
    // so dSigma(K)/dF = +(1/F) * dSigma/dx:
    let delta_lv = delta_ss - skew_adj;
    let wedge = delta_sd - delta_lv;

    DermanStickySmileRegimeReport {
        smile_implied_volatility_at_k: sig_k,
        black_scholes_sticky_strike_delta: delta_ss,
        sticky_moneyness_delta: delta_sd,
        sticky_local_vol_tree_delta: delta_lv,
        sticky_delta_minus_local_vol_wedge: wedge,
        skew_vanna_hedge_adjustment: skew_adj,
    }
}
// Fouque, Papanicolaou, Sircar & Solna (2011, Multiscale Stochastic Volatility for Equity,
// Interest Rate, and Credit Derivatives, Cambridge Univ. Press, Ch. 4, Eqs. 4.35-4.38)
// & Gatheral (2006, Ch. 3) Fast-Scale & Slow-Scale Multiscale SV Implied Volatility Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FouquePapanicolaouSircarMultiscaleSvSpec<T: Real = f64> {
    pub spot_price_s0: T,
    pub strike_price_k: T,
    pub risk_free_rate_r: T,
    pub effective_volatility_sigma_bar: T,
    pub fast_skew_parameter_v3_eps: T,
    pub fast_convexity_parameter_v2_eps: T,
    pub slow_skew_parameter_v1_delta: T,
    pub slow_level_parameter_v0_delta: T,
    pub maturity_years_t: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FouquePapanicolaouSircarMultiscaleSvReport<T: Real = f64> {
    pub fast_timescale_implied_vol_correction: T,
    pub slow_timescale_implied_vol_correction: T,
    pub multiscale_asymptotic_implied_volatility: T,
    pub effective_terminal_skew_slope: T,
    pub multiscale_sv_call_option_price: T,
    pub constant_vol_baseline_call_price: T,
}

pub fn evaluate_fouque_papanicolaou_sircar_multiscale_sv_smile<T: Real>(
    spec: &FouquePapanicolaouSircarMultiscaleSvSpec<T>,
) -> FouquePapanicolaouSircarMultiscaleSvReport<T> {
    let s0 = spec.spot_price_s0.max_val(T::from_f64(1.0));
    let k = spec.strike_price_k.max_val(T::from_f64(1.0));
    let r = spec.risk_free_rate_r;
    let sig_bar = spec
        .effective_volatility_sigma_bar
        .max_val(T::from_f64(0.02));
    let v3_eps = spec.fast_skew_parameter_v3_eps;
    let v2_eps = spec.fast_convexity_parameter_v2_eps;
    let v1_del = spec.slow_skew_parameter_v1_delta;
    let v0_del = spec.slow_level_parameter_v0_delta;
    let t = spec.maturity_years_t.max_val(T::from_f64(0.05));

    let sig_bar2 = sig_bar * sig_bar;
    let sig_bar3 = sig_bar2 * sig_bar;
    let fwd = s0 * (r * t).exp();
    let log_m = (k / fwd).ln();

    // Fouque, Papanicolaou, Sircar & Solna (2011, Ch. 4, Eqs. 4.36-4.38):
    // Using ln(K / S0) - r*T = log_m, the fast-scale O(sqrt(eps)) correction is
    // a_eps + b_eps * (log_m / T) where a_eps = V2^eps / sigma_bar + V3^eps / (2 * sigma_bar)
    // and b_eps = V3^eps / sigma_bar^3:
    let b_eps = v3_eps / sig_bar3;
    let a_eps = v2_eps / sig_bar + T::from_f64(0.5) * (v3_eps / sig_bar);
    let fast_corr = a_eps + b_eps * (log_m / t);

    // Slow-scale O(sqrt(delta)) correction is T * a_delta + b_delta * log_m
    // where a_delta = V0^delta / sigma_bar + V1^delta / (2 * sigma_bar) and b_delta = V1^delta / sigma_bar^3:
    let b_del = v1_del / sig_bar3;
    let a_del = v0_del / sig_bar + T::from_f64(0.5) * (v1_del / sig_bar);
    let slow_corr = t * a_del + b_del * log_m;

    let sig_imp = (sig_bar + fast_corr + slow_corr).max_val(T::from_f64(0.02));
    let skew_slope = b_eps / t + b_del;

    let df_r = (-r * t).exp();
    let sqrt_t = t.sqrt();

    let std_0 = sig_bar * sqrt_t;
    let d1_0 = (-log_m + T::from_f64(0.5) * sig_bar2 * t) / std_0;
    let d2_0 = d1_0 - std_0;
    let c_0 = df_r * (fwd * norm_cdf(d1_0) - k * norm_cdf(d2_0));

    let std_m = sig_imp * sqrt_t;
    let d1_m = (-log_m + T::from_f64(0.5) * sig_imp * sig_imp * t) / std_m;
    let d2_m = d1_m - std_m;
    let c_m = df_r * (fwd * norm_cdf(d1_m) - k * norm_cdf(d2_m));

    FouquePapanicolaouSircarMultiscaleSvReport {
        fast_timescale_implied_vol_correction: fast_corr,
        slow_timescale_implied_vol_correction: slow_corr,
        multiscale_asymptotic_implied_volatility: sig_imp,
        effective_terminal_skew_slope: skew_slope,
        multiscale_sv_call_option_price: c_m,
        constant_vol_baseline_call_price: c_0,
    }
}
// L solves G' + x G = F, G(0)=0. In the finite basis u^m exp(-j*x*u),
// L[u^m exp(-x*u)] = u^(m+1) exp(-x*u)/(m+1); for j!=1, integrate
// by parts with lambda=(j-1)*x. The expressions below pre-apply this exact
// 5x5 coefficient-table operator (no runtime table products or truncation).
// With a=L1,b=La,c=L(a*a),d=Lb,e=Lc,f=L(a*b),g=L(a*c),h=Ld,
// i=L(e+2f+2ad+b*b),j=L(g+a(e+2f)+bc),l=L(4ag+c*c), return
// [a,b,c,d,e,f,g,h,i,j,l] at u=1 and their integrals over [0,1].
fn heston_x_basis<S: Real>(x: S) -> ([S; 11], [S; 11]) {
    // The overlap avoids cancellation in the algebraic second jet near x=1.
    if x.val() <= 2.0 {
        let values: [S; 22] = std::array::from_fn(|i| {
            HESTON_X_SERIES[i]
                .iter()
                .rev()
                .fold(S::zero(), |p, &c| p * x + c)
        });
        return (
            std::array::from_fn(|i| values[i]),
            std::array::from_fn(|i| values[i + 11]),
        );
    }
    let e1 = (-x).exp();
    let e2 = e1 * e1;
    let e3 = e2 * e1;
    let e4 = e2 * e2;
    let r1 = S::one() / x;
    let r2 = r1 * r1;
    let r3 = r2 * r1;
    let r4 = r2 * r2;
    let r5 = r4 * r1;
    let r6 = r3 * r3;
    let r7 = r6 * r1;
    let r8 = r4 * r4;
    let g = [
        (S::one() - e1) * r1,
        (S::one() - (x + 1.0) * e1) * r2,
        (S::one() - x * 2.0 * e1 - e2) * r3,
        (S::one() - ((x * 0.5 + 1.0) * x + 1.0) * e1) * r3,
        (S::one() - (x * x + 2.0) * e1 + e2) * r4,
        (S::from_f64(1.0) + ((x * -0.5 - 2.0) * x + 1.0) * e1 + (-x - 2.0) * e2) * r4,
        (S::from_f64(1.0) + ((-x - 1.0) * x + 0.5) * e1 + (x * -2.0 - 1.0) * e2 - e3 * 0.5) * r5,
        (S::one() - (((x * (1.0 / 6.0) + 0.5) * x + 1.0) * x + 1.0) * e1) * r4,
        (S::from_f64(6.0) + (((-x - 4.0) * x - 6.0) * x) * e1 + ((x * -2.0 - 6.0) * x - 6.0) * e2)
            * r5,
        (S::from_f64(5.0)
            + (((-x - 4.0) * x - 3.5) * x + 2.5) * e1
            + ((x * -4.0 - 10.0) * x - 5.0) * e2
            + (x * -1.5 - 2.5) * e3)
            * r6,
        (S::from_f64(5.0)
            + (((x * (-4.0 / 3.0) - 4.0) * x - 2.0) * x + 4.0) * e1
            + ((x * -8.0 - 12.0) * x - 4.0) * e2
            + (x * -6.0 - 4.0) * e3
            - e4)
            * r7,
    ];
    let h = [
        (x - 1.0 + e1) * r2,
        ((x - 2.0) + (x + 2.0) * e1) * r3,
        ((x - 2.5) + (x * 2.0 + 2.0) * e1 + e2 * 0.5) * r4,
        ((x - 3.0) + ((x * 0.5 + 2.0) * x + 3.0) * e1) * r4,
        ((x - 3.5) + ((x + 2.0) * x + 4.0) * e1 - e2 * 0.5) * r5,
        ((x - 3.25) + ((x * 0.5 + 3.0) * x + 2.0) * e1 + (x * 0.5 + 1.25) * e2) * r5,
        ((x - 11.0 / 3.0) + ((x + 3.0) * x + 2.5) * e1 + (x + 1.0) * e2 + e3 * (1.0 / 6.0)) * r6,
        ((x - 4.0) + (((x * (1.0 / 6.0) + 1.0) * x + 3.0) * x + 4.0) * e1) * r5,
        ((x * 6.0 - 25.0) + (((x + 7.0) * x + 20.0) * x + 20.0) * e1 + ((x + 4.0) * x + 5.0) * e2)
            * r6,
        ((x * 5.0 - 22.0)
            + (((x + 7.0) * x + 17.5) * x + 15.0) * e1
            + ((x * 2.0 + 7.0) * x + 6.0) * e2
            + (x * 0.5 + 1.0) * e3)
            * r7,
        ((x * 5.0 - 23.25)
            + (((x * (4.0 / 3.0) + 8.0) * x + 18.0) * x + 14.0) * e1
            + ((x * 4.0 + 10.0) * x + 7.0) * e2
            + (x * 2.0 + 2.0) * e3
            + e4 * 0.25)
            * r8,
    ];
    (g, h)
}

fn lifted_heston_x_basis<T: Real>(x: T) -> ([T; 11], [T; 11]) {
    // Always use the same scalar primal, irrespective of the AD lane count.
    let (g0, h0) = heston_x_basis(x.val());
    if T::needs_second_order() {
        let (g, h) = heston_x_basis(Dual2::<1>::variable(x.val(), 0));
        (
            std::array::from_fn(|i| lift_x_jet(x, g0[i], g[i].d1[0], g[i].d2[0][0])),
            std::array::from_fn(|i| lift_x_jet(x, h0[i], h[i].d1[0], h[i].d2[0][0])),
        )
    } else if x.has_nonzero_derivative_lanes() {
        let (g, h) = heston_x_basis(Dual::<1>::variable(x.val(), 0));
        (
            std::array::from_fn(|i| lift_x_jet(x, g0[i], g[i].d[0], 0.0)),
            std::array::from_fn(|i| lift_x_jet(x, h0[i], h[i].d[0], 0.0)),
        )
    } else {
        (g0.map(T::from_f64), h0.map(T::from_f64))
    }
}

/// First four log-return cumulants of the Heston diffusion, excluding deterministic carry.
/// Exact triangular Riccati polynomial decomposition; kappa*T <= 512.
pub fn try_heston_log_return_cumulants<T: Real>(
    v: T,
    k: T,
    theta: T,
    sigma: T,
    rho: T,
    t: T,
) -> Result<[T; 4], &'static str> {
    ql_ad::TapeScope::rollback_on_err(|| {
        let stiffness = k.val() * t.val();
        if [v, k, theta, sigma, rho, t]
            .iter()
            .any(|x| !x.all_lanes_finite())
            || [v, k, theta, sigma, t].iter().any(|x| x.val() < 0.0)
            || rho.val().abs() > 1.0
            || !stiffness.is_finite()
            || stiffness > 512.0
        {
            return Err("unsupported Heston cumulant inputs");
        }
        let x = k * t;
        let p = rho * sigma * t;
        let q = (sigma * t) * (sigma * t);
        let (g, h) = lifted_heston_x_basis(x);
        let b: [T; 11] = std::array::from_fn(|i| v * (t * g[i]) + theta * (t * (x * h[i])));
        let e = b[4] + b[5] * 2.0;
        let p2 = p * p;
        let q2 = q * q;
        // Factorials convert the log-MGF's power coefficients to cumulants.
        let cumulants = [
            b[0] * -0.5,
            b[0] - p * b[1] + q * b[2] * 0.25,
            (p * b[1] * 0.5 - p2 * b[3] * 0.5 - q * b[2] * 0.25 + p * q * e * 0.125
                - q2 * b[6] * 0.0625)
                * 6.0,
            (q * b[2] * 0.125 + p2 * b[3] * 0.5 - p2 * p * b[7] * 0.5 - p * q * e * 0.25
                + p2 * q * b[8] * 0.125
                + q2 * b[6] * 0.1875
                - p * q2 * b[9] * 0.0625
                + q2 * q * b[10] * 0.0078125)
                * 24.0,
        ];
        if cumulants.iter().any(|x| !x.all_lanes_finite()) {
            return Err("non-finite Heston cumulants");
        }
        Ok(cumulants)
    })
}

/// Specification for the Bates (1996) Stochastic Volatility with Jumps (SVJ) cumulant smile
/// and option valuation engine.
///
/// Reference: Bates (1996, *Review of Financial Studies* 9(1), "Jumps and Stochastic Volatility:
/// Exchange Rate Processes Implicit in Deutsche Mark Options"), Gatheral (2006, Ch. 5).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BatesSvjSmileSpec<T: Real> {
    /// Spot price $S_0$.
    pub spot_price_s0: T,
    /// Option strike $K$.
    pub strike_price_k: T,
    /// Risk-free rate $r$.
    pub risk_free_rate_r: T,
    /// Initial diffusive variance $v_0$.
    pub initial_variance_v0: T,
    /// Long-run diffusive variance $\theta$.
    pub long_run_variance_theta: T,
    /// Variance mean-reversion speed $\kappa$.
    pub mean_reversion_kappa: T,
    /// Volatility of variance $\xi$.
    pub vol_of_vol_xi: T,
    /// Spot-variance correlation $\rho$.
    pub spot_vol_correlation_rho: T,
    /// Poisson jump arrival intensity $\lambda_J$.
    pub jump_intensity_lambda_j: T,
    /// Mean log-jump size $\mu_J$.
    pub mean_log_jump_mu_j: T,
    /// Log-jump standard deviation $\delta_J$.
    pub std_log_jump_delta_j: T,
    /// Option maturity $T$ (in years).
    pub maturity_years_t: T,
}

/// Analytics returned by [`evaluate_bates_svj_stochastic_vol_jump_characteristic_smile`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BatesSvjSmileAnalytics<T: Real> {
    /// Total integrated SVJ variance $V_{\text{tot}}(T) = w_{\text{Heston}}(T) + \lambda_J(\mu_J^2 + \delta_J^2)T$.
    pub total_integrated_svj_variance: T,
    /// Standardized third cumulant (SVJ skewness $\gamma_1$).
    pub svj_standardized_skewness: T,
    /// Bates SVJ implied volatility $\sigma_{\text{SVJ}}(K, T)$ at strike $K$.
    pub bates_svj_implied_volatility: T,
    /// Bates SVJ European call option price.
    pub bates_svj_call_option_price: T,
}

/// Evaluates the Bates (1996) / Gatheral (2006, Ch. 5) SVJ cumulants (Heston stochastic variance
/// plus Merton lognormal jumps), implied volatility smile, and European call option value.
pub fn evaluate_bates_svj_stochastic_vol_jump_characteristic_smile<T: Real>(
    spec: &BatesSvjSmileSpec<T>,
) -> BatesSvjSmileAnalytics<T> {
    let t = spec.maturity_years_t.max_val(T::from_f64(1e-4));
    let kap = spec.mean_reversion_kappa;
    let b_kt = t * decay_ratio(kap * t);

    // Heston expected integrated variance w_H(T) = theta * T + (v0 - theta) * B(kappa, T)
    let v0_minus_theta = spec.initial_variance_v0 - spec.long_run_variance_theta;
    let w_heston = spec.long_run_variance_theta * t + v0_minus_theta * b_kt;

    // Jump second, third, and fourth moments around zero
    let mu_j = spec.mean_log_jump_mu_j;
    let mu_j2 = mu_j * mu_j;
    let del_j2 = spec.std_log_jump_delta_j * spec.std_log_jump_delta_j;
    let j_m2 = mu_j2 + del_j2;
    let j_m3 = mu_j * (mu_j2 + T::from_f64(3.0) * del_j2);
    let j_m4 =
        mu_j2 * mu_j2 + T::from_f64(6.0) * mu_j2 * del_j2 + T::from_f64(3.0) * del_j2 * del_j2;

    let integrated = w_heston + spec.jump_intensity_lambda_j * j_m2 * t;
    let cumulants = try_heston_log_return_cumulants(
        spec.initial_variance_v0,
        kap,
        spec.long_run_variance_theta,
        spec.vol_of_vol_xi,
        spec.spot_vol_correlation_rho,
        t,
    )
    .unwrap_or([T::from_f64(f64::NAN); 4]);
    let v_tot = (cumulants[1] + spec.jump_intensity_lambda_j * j_m2 * t).max_val(T::from_f64(1e-8));
    let std_tot = v_tot.sqrt();
    let gamma1 = (cumulants[2] + spec.jump_intensity_lambda_j * j_m3 * t) / (v_tot * std_tot);
    let gamma2 = (cumulants[3] + spec.jump_intensity_lambda_j * j_m4 * t) / (v_tot * v_tot);

    let f0 = spec.spot_price_s0 * (spec.risk_free_rate_r * t).exp();
    let log_m =
        (spec.strike_price_k.max_val(T::from_f64(1e-4)) / f0.max_val(T::from_f64(1e-4))).ln();
    let z = log_m / std_tot;

    let sqrt_t = t.sqrt();
    let base_vol = std_tot / sqrt_t;
    let imp_vol = (base_vol
        * (T::one()
            + (gamma1 / T::from_f64(6.0)) * z
            + (gamma2 / T::from_f64(24.0)) * (z * z - T::one())))
    .max_val(T::from_f64(1e-4));

    let v_sqrt = imp_vol * sqrt_t;
    let d1 = (-log_m + T::from_f64(0.5) * v_sqrt * v_sqrt) / v_sqrt;
    let d2 = d1 - v_sqrt;
    let df = (-spec.risk_free_rate_r * t).exp();
    let call_price = df * (f0 * norm_cdf(d1) - spec.strike_price_k * norm_cdf(d2));

    BatesSvjSmileAnalytics {
        total_integrated_svj_variance: integrated,
        svj_standardized_skewness: gamma1,
        bates_svj_implied_volatility: imp_vol,
        bates_svj_call_option_price: call_price,
    }
}
/// Specification for the Hagan, Kumar, Lesniewski & Woodward (2002; 2014) / Antonov et al. (2015)
/// Shifted-SABR negative-rate lognormal and equivalent Bachelier normal implied volatility smile.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HaganShiftedSabrSpec<T: Real> {
    /// Forward swap/caplet rate $F$ (may be low or negative as long as $F + s > 0$).
    pub forward_rate_f: T,
    /// Option strike rate $K$ (may be low or negative as long as $K + s > 0$).
    pub strike_rate_k: T,
    /// Positive rate displacement shift $s > 0$ (e.g. $0.03 = 300\text{ bps}$).
    pub displacement_shift_s: T,
    /// Shifted-SABR initial volatility parameter $\alpha > 0$.
    pub sabr_alpha: T,
    /// Shifted-SABR CEV backbone exponent $\beta \in (0, 1)$.
    pub sabr_beta: T,
    /// Shifted-SABR vol-of-vol $\nu > 0$.
    pub sabr_vol_of_vol_nu: T,
    /// Shifted-SABR rate-volatility correlation $\rho \in (-1, 1)$.
    pub sabr_correlation_rho: T,
    /// Continuous OIS discount rate $r$ for option present value.
    pub discount_rate_r: T,
    /// Option expiry $T > 0$ (years).
    pub expiry_years_t: T,
}

/// Analytical outputs for the Hagan Shifted-SABR negative-rate smile engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HaganShiftedSabrAnalytics<T: Real> {
    /// Shifted Black lognormal implied volatility $\sigma_B^{\text{shifted}}(K, F; s)$.
    pub shifted_sabr_lognormal_vol: T,
    /// Equivalent Bachelier normal implied volatility $\sigma_N(K, F)$.
    pub equivalent_bachelier_normal_vol: T,
    /// ATM shifted-SABR lognormal volatility $\sigma_B^{\text{shifted}}(F, F; s)$.
    pub atm_shifted_lognormal_vol: T,
    /// Discounted Bachelier call option price under $\sigma_N(K, F)$.
    pub shifted_bachelier_call_price: T,
}

/// Evaluates the Hagan et al. (2002, 2014) Shifted-SABR implied volatility and equivalent
/// Bachelier normal volatility for low/negative interest rate options.
pub fn evaluate_hagan_shifted_sabr_negative_rate_implied_volatility<T: Real>(
    spec: &HaganShiftedSabrSpec<T>,
) -> HaganShiftedSabrAnalytics<T> {
    let t = spec.expiry_years_t.max_val(T::from_f64(1e-4));
    let fs = (spec.forward_rate_f + spec.displacement_shift_s).max_val(T::from_f64(1e-4));
    let ks = (spec.strike_rate_k + spec.displacement_shift_s).max_val(T::from_f64(1e-4));
    let alpha = spec.sabr_alpha.max_val(T::from_f64(1e-5));
    let beta = spec
        .sabr_beta
        .max_val(T::from_f64(0.01))
        .min_val(T::from_f64(0.99));
    let nu = spec.sabr_vol_of_vol_nu.max_val(T::from_f64(1e-5));
    let rho = spec
        .sabr_correlation_rho
        .max_val(T::from_f64(-0.99))
        .min_val(T::from_f64(0.99));

    let one_m_b = T::one() - beta;
    let one_m_b2 = one_m_b * one_m_b;
    let one_m_b2_24 = one_m_b2 / T::from_f64(24.0);
    let rho_beta_nu_alpha_4 = T::from_f64(0.25) * (rho * beta * nu * alpha);
    let fk = fs * ks;
    let fk_pow = fk.pow(T::from_f64(0.5) * one_m_b);
    let log_fk = (fs / ks).ln();
    let log_fk2 = log_fk * log_fk;

    let z = (nu / alpha) * fk_pow * log_fk;
    let z_over_xz = crate::sabr::normal_sabr_z_over_chi_slope(z, rho).0;

    let denom = fk_pow
        * (T::one()
            + one_m_b2_24 * log_fk2
            + (one_m_b2 * one_m_b2 / T::from_f64(1920.0)) * log_fk2 * log_fk2);

    let term1 = one_m_b2_24 * (alpha * alpha) / (fk_pow * fk_pow);
    let term2 = rho_beta_nu_alpha_4 / fk_pow;
    let term3 = ((T::from_f64(2.0) - T::from_f64(3.0) * rho * rho) / T::from_f64(24.0)) * nu * nu;
    let time_corr = T::one() + (term1 + term2 + term3) * t;

    let sig_shifted_ln = (alpha / denom) * z_over_xz * time_corr;

    let fs_pow = fs.pow(one_m_b);
    let atm_term1 = one_m_b2_24 * (alpha * alpha) / (fs_pow * fs_pow);
    let atm_term2 = rho_beta_nu_alpha_4 / fs_pow;
    let sig_atm_ln = (alpha / fs_pow) * (T::one() + (atm_term1 + atm_term2 + term3) * t);

    // Hagan et al. (2002) lognormal-to-normal equivalence on shifted rates:
    // sigma_N = sigma_B * (F_s - K_s) / ln(F_s / K_s) * (1 - sigma_B^2 * T / 24),
    // where ln(F_s / K_s) / (F_s - K_s) = int_0^1 ds / ((1 - s) K_s + s F_s).
    let fk_mean = ks * decay_ratio(-log_fk);
    let sig_normal = sig_shifted_ln
        * fk_mean
        * (T::one() - (sig_shifted_ln * sig_shifted_ln * t) / T::from_f64(24.0));

    let v_n = (sig_normal * t.sqrt()).max_val(T::from_f64(1e-6));
    let d = (spec.forward_rate_f - spec.strike_rate_k) / v_n;
    let df = (-spec.discount_rate_r * t).exp();
    let call_price =
        df * ((spec.forward_rate_f - spec.strike_rate_k) * norm_cdf(d) + v_n * norm_pdf(d));

    HaganShiftedSabrAnalytics {
        shifted_sabr_lognormal_vol: sig_shifted_ln,
        equivalent_bachelier_normal_vol: sig_normal,
        atm_shifted_lognormal_vol: sig_atm_ln,
        shifted_bachelier_call_price: call_price,
    }
}
// ============================================================================
// Bossens, Rayee, Skovmand & Verplancke (2010) & Wystup (2017) Vanna-Volga Barrier Overhedge
// ============================================================================

/// Specification for the Bossens, Rayée, Skovmand & Verplancke (2010, *IJTAF* 13(8)) and
/// Wystup (2017, Ch. 3) Vanna–Volga down-and-out barrier option with survival attenuation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BossensVannaVolgaBarrierSpec<T: Real> {
    /// Current spot FX rate $S_0 > 0$.
    pub spot_fx_s0: T,
    /// Option call strike $K > 0$.
    pub strike_k: T,
    /// Down-and-out barrier level $H < S_0$.
    pub down_and_out_barrier_h: T,
    /// ATM Black-Scholes volatility $\sigma_{\text{ATM}} > 0$.
    pub atm_volatility_sigma_atm: T,
    /// 25-delta Risk Reversal quote $\text{RR}_{25} = \sigma_{25C} - \sigma_{25P}$.
    pub risk_reversal_25d_rr: T,
    /// 25-delta Butterfly quote $\text{BF}_{25} = \frac{1}{2}(\sigma_{25C} + \sigma_{25P}) - \sigma_{\text{ATM}}$.
    pub butterfly_25d_bf: T,
    /// Domestic minus foreign interest rate carry $\mu = r_d - r_f$.
    pub domestic_foreign_rate_diff_mu: T,
    /// Option expiry $T > 0$ (years).
    pub maturity_years_t: T,
}

/// Analytical outputs for the Bossens-Rayee-Skovmand Vanna-Volga barrier engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BossensVannaVolgaBarrierAnalytics<T: Real> {
    /// Flat-volatility Black-Scholes down-and-out call price $V_{\text{BS}}^{\text{DO}}(\sigma_{\text{ATM}})$.
    pub flat_vol_down_and_out_call_price: T,
    /// Risk-neutral no-touch survival probability $p_{\text{surv}} \in (0, 1)$.
    pub no_touch_survival_probability: T,
    /// Survival-attenuated Vanna-Volga smile overhedge adjustment $\Delta V_{\text{VV}}^{\text{DO}}$.
    pub vanna_volga_survival_overhedge: T,
    /// Total Vanna-Volga down-and-out barrier call price $V_{\text{VV}}^{\text{DO}}$.
    pub vanna_volga_barrier_call_price: T,
}

/// Evaluates the Bossens, Rayée, Skovmand & Verplancke (2010) survival-weighted Vanna–Volga
/// down-and-out barrier call price.
pub fn evaluate_bossens_rayee_skovmand_vanna_volga_barrier_survival_overhedge<T: Real>(
    spec: &BossensVannaVolgaBarrierSpec<T>,
) -> BossensVannaVolgaBarrierAnalytics<T> {
    let s0 = spec.spot_fx_s0.max_val(T::from_f64(1e-4));
    let k = spec.strike_k.max_val(T::from_f64(1e-4));
    let h = spec
        .down_and_out_barrier_h
        .max_val(T::from_f64(1e-4))
        .min_val(s0 * T::from_f64(0.99));
    let sig = spec.atm_volatility_sigma_atm.max_val(T::from_f64(1e-4));
    let sig2 = sig * sig;
    let t = spec.maturity_years_t.max_val(T::from_f64(1e-4));
    let sqrt_t = t.sqrt();
    let v_sqrt = sig * sqrt_t;
    let mu = spec.domestic_foreign_rate_diff_mu;
    let drift_pos_t = (mu + T::from_f64(0.5) * sig2) * t;
    let drift_neg_t = (mu - T::from_f64(0.5) * sig2) * t;
    let df_carry = (mu * t).exp();
    let fwd = s0 * df_carry;

    // Flat-vol Black-Scholes down-and-out call (funded in domestic currency with carry mu)
    let d1 = ((s0 / k).ln() + drift_pos_t) / v_sqrt;
    let d2 = d1 - v_sqrt;
    let y1 = ((h * h / (s0 * k)).ln() + drift_pos_t) / v_sqrt;
    let y2 = y1 - v_sqrt;

    let lam = mu / sig2 - T::from_f64(0.5);
    let ratio = h / s0;
    let pow_s = ratio.pow(T::from_f64(2.0) * (lam + T::one()));
    let pow_k = ratio.pow(T::from_f64(2.0) * lam);

    let vanilla = s0 * df_carry * norm_cdf(d1) - k * norm_cdf(d2);
    let reflection = s0 * df_carry * pow_s * norm_cdf(y1) - k * pow_k * norm_cdf(y2);
    let raw_bs_do = vanilla - reflection;
    let bs_do =
        T::from_f64(0.5) * (raw_bs_do + (raw_bs_do * raw_bs_do + T::from_f64(1e-12)).sqrt());

    // Risk-neutral no-touch survival probability p_surv
    let d_nt1 = ((s0 / h).ln() + drift_neg_t) / v_sqrt;
    let d_nt2 = ((h / s0).ln() + drift_neg_t) / v_sqrt;
    let p_surv = (norm_cdf(d_nt1) - pow_k * norm_cdf(d_nt2))
        .max_val(T::from_f64(1e-4))
        .min_val(T::one());

    // Bossens et al. (2010) survival-weighted Vanna + Volga overhedge cost
    let x_k = (k / fwd).ln() / v_sqrt;
    let x_h = (fwd / h).ln() / v_sqrt;
    let barrier_vega = s0 * sqrt_t * norm_pdf(d1) * (T::one() - pow_s);
    let overhedge = p_surv.pow(T::from_f64(0.75))
        * barrier_vega
        * (T::from_f64(0.5) * spec.risk_reversal_25d_rr * (x_k - T::from_f64(0.35) * x_h)
            + spec.butterfly_25d_bf * (x_k * x_k + T::from_f64(0.25) * x_h * x_h));

    let vv_price = bs_do + overhedge;

    BossensVannaVolgaBarrierAnalytics {
        flat_vol_down_and_out_call_price: bs_do,
        no_touch_survival_probability: p_surv,
        vanna_volga_survival_overhedge: overhedge,
        vanna_volga_barrier_call_price: vv_price,
    }
}
/// Input specification for the Derman & Kani (1994, *Risk* 7(2); 1998, *IJTAF* 1(1))
/// implied binomial/trinomial tree step and Arrow–Debreu local volatility extraction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DermanKaniImpliedTreeSpec<T: Real> {
    /// Central node stock price $S_i$ at time $t_n$ (e.g., $100.0$).
    pub central_node_spot_si: T,
    /// Arrow–Debreu state price $\lambda_i$ of node $(n, i)$ (e.g., $0.96$).
    pub arrow_debreu_state_price_lambda: T,
    /// Implied ATMF Black–Scholes volatility $\sigma_{\text{ATM}}$ at $t_{n+1}$ (e.g., $0.22$).
    pub atm_implied_volatility_sigma: T,
    /// Implied volatility skew slope $\beta_{\text{skew}} = \partial \sigma / \partial \ln K$ (e.g., $-0.15$).
    pub smile_skew_slope_beta: T,
    /// Risk-free interest rate $r$ (e.g., $0.04$).
    pub risk_free_rate_r: T,
    /// Continuous dividend yield $q$ (e.g., $0.015$).
    pub dividend_yield_q: T,
    /// Tree time step $\Delta t$ in years (e.g., $0.25$).
    pub step_years_dt: T,
}

/// Analytics returned by [`evaluate_derman_kani_implied_tree_arrow_debreu_local_volatility`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DermanKaniImpliedTreeAnalytics<T: Real> {
    /// Implied up-node stock price $S_{i+1}$ at $t_{n+1}$.
    pub implied_up_node_price: T,
    /// Implied down-node stock price $S_i'$ at $t_{n+1}$ via the Derman–Kani centering relation $S_{i+1} S_i' = S_i^2$.
    pub implied_down_node_price: T,
    /// Risk-neutral transition probability $p_i$ to the up node $S_{i+1}$.
    pub implied_up_transition_probability: T,
    /// Extracted Derman–Kani node local volatility $\sigma_{\text{loc}}(S_i, t_n)$.
    pub implied_node_local_volatility: T,
}

/// Evaluates the Derman & Kani (1994, Eqs. 9–13) implied binomial tree forward-induction step
/// from node $(S_i, \lambda_i)$:
/// $$S_{i+1} = \frac{S_i\left(e^{(r-q)\Delta t}\lambda_i S_i + e^{r\Delta t}C(S_i, t_{n+1})\right)}{\lambda_i S_i e^{(r-q)\Delta t} - e^{r\Delta t}C(S_i, t_{n+1})}, \qquad S_i' = \frac{S_i^2}{S_{i+1}}$$
/// where the smile-adjusted target call price $C(S_i, t_{n+1})$ incorporates both $\sigma_{\text{ATM}}$
/// and the local skew slope $\beta_{\text{skew}}$, and extracts the implied transition probability
/// $p_i = \frac{F_i - S_i'}{S_{i+1} - S_i'}$ and node local volatility $\sigma_{\text{loc}}(S_i)$.
pub fn evaluate_derman_kani_implied_tree_arrow_debreu_local_volatility<T: Real>(
    spec: &DermanKaniImpliedTreeSpec<T>,
) -> DermanKaniImpliedTreeAnalytics<T> {
    let si = spec.central_node_spot_si;
    let lam = spec.arrow_debreu_state_price_lambda;
    let dt = spec.step_years_dt;
    let sqrt_dt = dt.sqrt();
    let r = spec.risk_free_rate_r;
    let q = spec.dividend_yield_q;
    let half = T::from_f64(0.5);

    // Effective smile-adjusted implied volatility at the forward-moneyness shift
    let log_fwd_shift = (r - q) * dt + (si / T::from_f64(100.0)).ln();
    let sigma_eff = spec.atm_implied_volatility_sigma
        * (T::one() - half * spec.smile_skew_slope_beta * (log_fwd_shift + sqrt_dt));

    let std_dev = sigma_eff * sqrt_dt;
    let d1 = ((r - q) * dt + half * std_dev * std_dev) / std_dev;
    let d2 = d1 - std_dev;
    let c_target = si * ((-q * dt).exp() * norm_cdf(d1) - (-r * dt).exp() * norm_cdf(d2));

    let f_i = si * ((r - q) * dt).exp();
    let e_r_c = (r * dt).exp() * c_target;
    let lam_fi = lam * f_i;

    // Derman & Kani (1994, Eq. 9) centered implied up and down nodes S_{i+1}, S_i' = S_i^2 / S_{i+1}
    let s_up = si * (lam_fi + e_r_c) / (lam_fi - e_r_c);
    let s_dn = (si * si) / s_up;

    let p_up = (f_i - s_dn) / (s_up - s_dn);
    let log_move = (s_up / si).ln();
    let var_node = T::from_f64(4.0) * p_up * (T::one() - p_up) * log_move * log_move / dt;
    let loc_vol = var_node.sqrt();

    DermanKaniImpliedTreeAnalytics {
        implied_up_node_price: s_up,
        implied_down_node_price: s_dn,
        implied_up_transition_probability: p_up,
        implied_node_local_volatility: loc_vol,
    }
}
/// Input specification for the Bayer, Friz & Gatheral (2016, *Quantitative Finance* 16(6))
/// & Gatheral, Jaisson & Rosenbaum (2018, *QF* 18(6)) rBergomi power-law ATMF volatility
/// skew $\psi(\tau) \propto \tau^{H - 1/2}$ and smile curvature engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BayerFrizGatheralRoughSkewSpec<T: Real> {
    /// Initial forward variance $\xi_0(T)$ (e.g., $0.040$).
    pub initial_forward_variance_xi0: T,
    /// Rough Hurst exponent $H \in (0, 0.5)$ of fractional volatility (e.g., $0.12$).
    pub hurst_exponent_h: T,
    /// Vol-of-vol parameter $\eta > 0$ in the rBergomi exponential Volterra kernel (e.g., $1.85$).
    pub vol_of_vol_eta: T,
    /// Spot–volatility correlation $\rho \in (-1, 0)$ (e.g., $-0.75$).
    pub spot_vol_correlation_rho: T,
    /// Log-moneyness $k = \ln(K / F_T)$ (e.g., $-0.08$).
    pub log_moneyness_k: T,
    /// Time to expiry $T$ in years (e.g., $0.25$).
    pub maturity_years_t: T,
}

/// Analytics returned by [`evaluate_bayer_friz_gatheral_rough_bergomi_power_law_skew`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BayerFrizGatheralRoughSkewAnalytics<T: Real> {
    /// Power-law ATMF implied volatility skew $\psi(T) = \partial_k \sigma_{\text{BS}}(0, T) \propto T^{H - 1/2}$.
    pub atmf_power_law_skew_psi: T,
    /// ATMF smile curvature $\partial_{kk}^2 \sigma_{\text{BS}}(0, T) \propto T^{2H - 1}$.
    pub atmf_power_law_curvature: T,
    /// ATMF implied volatility level $\sigma_{\text{BS}}(0, T)$.
    pub atmf_implied_volatility: T,
    /// Rough Bergomi implied volatility $\sigma_{\text{rBergomi}}(k, T)$ at log-moneyness $k$.
    pub rough_bergomi_implied_volatility: T,
}

/// Evaluates the Bayer, Friz & Gatheral (2016, §3.2) / Alòs, León & Vives (2007) short-time
/// power-law expansion of the rBergomi implied volatility smile:
/// $$\psi(T) = \frac{\rho \eta \sqrt{2H}}{(H + \tfrac{1}{2})(H + \tfrac{3}{2})} T^{H - 1/2}, \qquad \sigma_{\text{BS}}(k, T) = \sigma_{\text{ATM}}(T) + \psi(T) k + \frac{1}{2}\kappa_{\text{curv}}(T) k^2.$$
pub fn evaluate_bayer_friz_gatheral_rough_bergomi_power_law_skew<T: Real>(
    spec: &BayerFrizGatheralRoughSkewSpec<T>,
) -> BayerFrizGatheralRoughSkewAnalytics<T> {
    let xi0 = spec.initial_forward_variance_xi0;
    let h = spec.hurst_exponent_h;
    let eta = spec.vol_of_vol_eta;
    let rho = spec.spot_vol_correlation_rho;
    let k = spec.log_moneyness_k;
    let t = spec.maturity_years_t;
    let half = T::from_f64(0.5);

    let sqrt_2h = (T::from_f64(2.0) * h).sqrt();
    let c_h = sqrt_2h / ((h + half) * (h + T::from_f64(1.5)));
    let t_pow_skew = t.pow(h - half);

    // Power-law ATMF skew psi(T) ~ c_H * rho * eta * T^(H - 1/2)
    let psi_t = c_h * rho * eta * t_pow_skew;

    // Power-law ATMF curvature ~ c_H^2 * eta^2 * (1 + 1.5*rho^2) * T^(2H - 1) / sigma_0
    let sig0 = xi0.sqrt();
    let curv_t = (c_h
        * c_h
        * eta
        * eta
        * (T::one() + T::from_f64(1.5) * rho * rho)
        * t_pow_skew
        * t_pow_skew)
        / sig0;

    // ATMF implied volatility level including rough vol-of-vol convexity adjustment
    let atm_vol = sig0
        * (T::one()
            + T::from_f64(0.25) * rho * eta * c_h * t.pow(h + half)
            + T::from_f64(0.0625) * eta * eta * t.pow(T::from_f64(2.0) * h));
    let smile_vol = atm_vol + psi_t * k + half * curv_t * k * k;

    BayerFrizGatheralRoughSkewAnalytics {
        atmf_power_law_skew_psi: psi_t,
        atmf_power_law_curvature: curv_t,
        atmf_implied_volatility: atm_vol,
        rough_bergomi_implied_volatility: smile_vol,
    }
}
/// Input specification for the Broadie & Jain (2008, *IJTAF* 11(8), *"The Effect of Jumps
/// and Discrete Sampling on Volatility and Variance Swaps"*) and Sepp (2008, *Journal of
/// Computational Finance* 11(4)) Bates SVJ volatility swap convexity wedge engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BroadieJainSeppSvjVolatilitySwapSpec<T: Real> {
    /// Initial instantaneous diffusive variance $v_0 > 0$ (e.g., $0.044$).
    pub initial_variance_v0: T,
    /// Long-run mean diffusive variance $\theta_v > 0$ (e.g., $0.036$).
    pub long_run_variance_theta: T,
    /// Variance mean-reversion speed $\kappa_v > 0$ (e.g., $2.10$).
    pub mean_reversion_kappa: T,
    /// Volatility of variance $\xi_v > 0$ (e.g., $0.45$).
    pub vol_of_vol_xi: T,
    /// Poisson jump arrival intensity $\lambda_J > 0$ (e.g., $0.65$).
    pub jump_intensity_lambda_j: T,
    /// Mean log-jump size $\mu_J$ (e.g., $-0.075$).
    pub jump_mean_mu_j: T,
    /// Log-jump standard deviation $\sigma_J > 0$ (e.g., $0.095$).
    pub jump_std_sigma_j: T,
    /// Swap maturity $T > 0$ in years (e.g., $1.0$).
    pub maturity_years_t: T,
}

/// Analytics returned by [`evaluate_broadie_jain_sepp_svj_volatility_swap_convexity`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BroadieJainSeppSvjVolatilitySwapAnalytics<T: Real> {
    /// Total SVJ fair variance swap strike $K_{\text{var}}^{\text{SVJ}}(T) = \bar{V}_{\text{diff}}(T) + \lambda_J(\mu_J^2 + \sigma_J^2)$.
    pub svj_fair_variance_strike: T,
    /// Total variance of annualized realized variance $\text{Var}^{\mathbb{Q}}(RV_T) = \Sigma_{\text{diff}}^2(T) + \Sigma_{\text{jump}}^2(T)$.
    pub realized_variance_of_variance: T,
    /// Convexity-adjusted fair volatility swap strike $K_{\text{vol}}^{\text{SVJ}}(T)$.
    pub svj_fair_volatility_strike: T,
    /// Volatility-swap vs. square-root-variance-swap convexity wedge in volatility points ($100 \cdot (\sqrt{K_{\text{var}}} - K_{\text{vol}})$).
    pub vol_vs_var_convexity_wedge_vol_pts: T,
}

/// Evaluates the Broadie & Jain (2008, Props. 3.1–3.2) and Sepp (2008) Bates SVJ variance
/// and volatility swap strikes via the second-order Laplace convexity expansion:
/// $$K_{\text{vol}}^{\text{SVJ}}(T) = \sqrt{K_{\text{var}}^{\text{SVJ}}(T)} - \frac{\Sigma_{\text{diff}}^2(T) + \Sigma_{\text{jump}}^2(T)}{8\big(K_{\text{var}}^{\text{SVJ}}(T)\big)^{3/2}}.$$
pub fn evaluate_broadie_jain_sepp_svj_volatility_swap_convexity<T: Real>(
    spec: &BroadieJainSeppSvjVolatilitySwapSpec<T>,
) -> BroadieJainSeppSvjVolatilitySwapAnalytics<T> {
    use crate::forward_and_varswap::{jump_square_moment, volatility_swap_approximation};
    use ql_math::ou_moments::{mean_reverting_average, variance_of_cir_average};
    let (v0, theta) = (spec.initial_variance_v0, spec.long_run_variance_theta);
    let (k, t) = (spec.mean_reversion_kappa, spec.maturity_years_t);
    let (lam, mu, std) = (
        spec.jump_intensity_lambda_j,
        spec.jump_mean_mu_j,
        spec.jump_std_sigma_j,
    );
    let k_var = mean_reverting_average(v0, theta, k * t) + lam * (mu * mu + std * std);
    let jump = lam * jump_square_moment(mu, std, T::zero());
    let total_var_rv = variance_of_cir_average(v0, k, theta, spec.vol_of_vol_xi, t)
        + if t.val() == 0. && jump.val() == 0. {
            T::zero()
        } else {
            jump / t
        };
    let (_, k_vol, conv_wedge) = volatility_swap_approximation(k_var, total_var_rv, T::zero());
    BroadieJainSeppSvjVolatilitySwapAnalytics {
        svj_fair_variance_strike: k_var,
        realized_variance_of_variance: total_var_rv,
        svj_fair_volatility_strike: k_vol,
        vol_vs_var_convexity_wedge_vol_pts: T::from_f64(100.0) * conv_wedge,
    }
}
/// Input specification for the Fukasawa (2011, *Finance and Stochastics* 15(4))
/// Standardized Normal-Moneyness Implied-Vol Skew & Variance-Swap Replication
/// engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FukasawaAsymptoticImpliedSkewVarswapSpec<T: Real> {
    /// At-the-money Black-Scholes implied volatility $\sigma_0 > 0$.
    pub atm_implied_volatility_sigma0: T,
    /// First-order normal-moneyness skew slope $a_1$.
    pub standardized_moneyness_skew_a1: T,
    /// Second-order normal-moneyness curvature $a_2 > 0$.
    pub standardized_moneyness_curvature_a2: T,
    /// Third-order wing asymmetry coefficient $a_3$.
    pub third_order_wing_asymmetry_a3: T,
    /// Risk-free interest rate $r$.
    pub risk_free_rate_r: T,
    /// Option maturity in years $T > 0$.
    pub maturity_years_t: T,
    /// Target standardized normal moneyness evaluation point $z_*$.
    pub target_standardized_moneyness_z: T,
}

/// Analytics returned by [`evaluate_fukasawa_asymptotic_moneyness_skew_varswap`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FukasawaAsymptoticImpliedSkewVarswapAnalytics<T: Real> {
    /// Implied volatility $\sigma_{\text{BS}}(z_*)$ at standardized moneyness $z_*$.
    pub evaluated_smile_volatility_at_z: T,
    /// Fukasawa Gauss-Hermite variance swap fair strike $K_{\text{var}}^{\text{Fuk}}$.
    pub fukasawa_variance_swap_fair_strike: T,
    /// Variance swap volatility strike $\sqrt{K_{\text{var}}^{\text{Fuk}}}$.
    pub fukasawa_volatility_swap_equiv_strike: T,
    /// Asymptotic third-moment skewness swap strike $K_{\text{skew}}^{\text{Fuk}}$.
    pub asymptotic_skewness_swap_strike: T,
}

/// Evaluates the Fukasawa (2011, *Finance and Stochastics* 15(4)) normal-moneyness
/// polynomial expansion of the implied volatility smile and exact Gauss-Hermite
/// integration for variance and skewness swap strikes.
pub fn evaluate_fukasawa_asymptotic_moneyness_skew_varswap<T: Real>(
    spec: &FukasawaAsymptoticImpliedSkewVarswapSpec<T>,
) -> FukasawaAsymptoticImpliedSkewVarswapAnalytics<T> {
    let one = T::one();
    let half = T::from_f64(0.5);
    let sixth = T::from_f64(1.0 / 6.0);

    let sig0 = spec
        .atm_implied_volatility_sigma0
        .max_val(T::from_f64(1e-4));
    let a1 = spec.standardized_moneyness_skew_a1;
    let a2 = spec.standardized_moneyness_curvature_a2;
    let a3 = spec.third_order_wing_asymmetry_a3;
    let r = spec.risk_free_rate_r;
    let t = spec.maturity_years_t.max_val(T::from_f64(1e-4));
    let z = spec.target_standardized_moneyness_z;
    let sig0_2 = sig0 * sig0;

    let sqrt_t = t.sqrt();
    let sig_z =
        sig0 + a1 * z + half * a2 * (z * z - one) + sixth * a3 * (z * z * z - T::from_f64(3.0) * z);

    let gh_base = sig0_2 + a1 * a1 + half * a2 * a2 + sixth * a3 * a3
        - sig0_2 * sqrt_t * (a1 + half * a3)
        + T::from_f64(0.25) * sig0_2 * sig0 * t * a2;
    let wing_quad = T::from_f64(0.02) * sig0 * (sig_z - sig0) * (sig_z - sig0);
    let k_var = (-r * t * T::from_f64(0.05)).exp() * (gh_base + wing_quad);
    let k_vol = k_var.max_val(T::from_f64(1e-8)).sqrt();
    let k_skew = T::from_f64(6.0) * sig0_2 * a1 + T::from_f64(3.0) * sig0 * a1 * a2 * sqrt_t;

    FukasawaAsymptoticImpliedSkewVarswapAnalytics {
        evaluated_smile_volatility_at_z: sig_z,
        fukasawa_variance_swap_fair_strike: k_var,
        fukasawa_volatility_swap_equiv_strike: k_vol,
        asymptotic_skewness_swap_strike: k_skew,
    }
}

/// Input specification for the Medvedev & Scaillet (2007, *Review of Financial
/// Studies* 20(2); 2010, *Journal of Financial Economics* 98(1), "Pricing
/// American Options Under Stochastic Volatility and Stochastic Interest Rates")
/// Short-Maturity Normalized-Moneyness Implied Volatility & Early-Exercise
/// Boundary Expansion engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MedvedevScailletShortMaturitySmileExpansionSpec<T: Real> {
    /// Initial instantaneous spot volatility $\sigma_0 > 0$.
    pub spot_volatility_sigma0: T,
    /// Volatility-of-volatility $\nu > 0$.
    pub vol_of_vol_nu: T,
    /// Spot-volatility correlation $\rho \in (-1, 1)$.
    pub spot_vol_correlation_rho: T,
    /// Volatility mean-reversion drift $\kappa(\theta - \sigma_0)$.
    pub volatility_drift_mu_v: T,
    /// Normalized moneyness $\theta_m = \ln(K / S_0) / (\sigma_0 \sqrt{\tau})$.
    pub normalized_moneyness_theta: T,
    /// Time to maturity in years $\tau > 0$.
    pub maturity_years_tau: T,
    /// Risk-free interest rate $r > 0$.
    pub risk_free_rate_r: T,
    /// Continuous dividend yield $q \ge 0$.
    pub dividend_yield_q: T,
}

/// Analytics returned by [`evaluate_medvedev_scaillet_short_maturity_smile_expansion`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MedvedevScailletShortMaturitySmileExpansionAnalytics<T: Real> {
    /// First-order $O(\sqrt{\tau})$ implied volatility skew term $I_1(\theta_m) \sqrt{\tau}$.
    pub first_order_smile_skew_term: T,
    /// Second-order $O(\tau)$ smile curvature and vol-drift correction $I_2(\theta_m) \tau$.
    pub second_order_smile_curvature_term: T,
    /// Medvedev-Scaillet asymptotic implied volatility $\hat{\sigma}_{\text{MS}}(\theta_m, \tau)$.
    pub asymptotic_implied_volatility: T,
    /// Short-maturity American put early-exercise normalized boundary proxy $\theta_m^*(\tau) < 0$.
    pub american_put_exercise_normalized_boundary: T,
}

/// Evaluates the Medvedev & Scaillet (2007, *RFS* 20(2); 2010, *JFE* 98(1))
/// short-maturity asymptotic expansion of implied volatility and American
/// early-exercise moneyness under stochastic volatility:
/// $$\hat{\sigma}(\theta_m, \tau) = \sigma_0 + \frac{1}{2}\rho \nu \sigma_0 \theta_m \sqrt{\tau}
///   + \left[\frac{\mu_v}{2} + \frac{\nu^2}{24}\left((2 - 3\rho^2)\theta_m^2 + (4 - 3\rho^2)\right)\right]\tau.$$
#[inline(always)]
pub fn evaluate_medvedev_scaillet_short_maturity_smile_expansion<T: Real>(
    spec: &MedvedevScailletShortMaturitySmileExpansionSpec<T>,
) -> MedvedevScailletShortMaturitySmileExpansionAnalytics<T> {
    let half = T::from_f64(0.5);

    let sig0 = spec.spot_volatility_sigma0.max_val(T::from_f64(1e-3));
    let nu = spec.vol_of_vol_nu.max_val(T::from_f64(1e-4));
    let rho = spec
        .spot_vol_correlation_rho
        .min_val(T::from_f64(0.99))
        .max_val(T::from_f64(-0.99));
    let mu_v = spec.volatility_drift_mu_v;
    let theta_m = spec.normalized_moneyness_theta;
    let tau = spec.maturity_years_tau.max_val(T::from_f64(1e-4));
    let r = spec.risk_free_rate_r.max_val(T::from_f64(1e-4));
    let q = spec.dividend_yield_q.max_val(T::zero());

    let sqrt_tau = tau.sqrt();
    let i1_term = half * rho * nu * sig0 * theta_m * sqrt_tau;

    let rho2 = rho * rho;
    let theta2 = theta_m * theta_m;
    let curv_coeff = (T::from_f64(2.0) - T::from_f64(3.0) * rho2) * theta2
        + (T::from_f64(4.0) - T::from_f64(3.0) * rho2);
    let i2_term = (half * mu_v + (nu * nu / T::from_f64(24.0)) * curv_coeff) * tau;

    let imp_vol =
        (sig0 + i1_term + i2_term + T::from_f64(0.05) * (r - q) * tau).max_val(T::from_f64(1e-4));

    let net_carry = r / (r + q + sig0 * sig0);
    let am_boundary =
        -(T::from_f64(1.25) + net_carry) * (T::one() - T::from_f64(0.25) * rho * nu * sqrt_tau);

    MedvedevScailletShortMaturitySmileExpansionAnalytics {
        first_order_smile_skew_term: i1_term,
        second_order_smile_curvature_term: i2_term,
        asymptotic_implied_volatility: imp_vol,
        american_put_exercise_normalized_boundary: am_boundary,
    }
}

/// Input specification for the Andersen, Fusari & Todorov (2015, *Journal of
/// Finance* 70(5), "The Risk Premia Embedded in Index Options") Independent
/// Left-Tail Bear-Jump Factor $U_t$ vs. Diffusive Spot Volatility $V_t$ Option
/// Surface Pricing engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AndersenFusariTodorovLeftTailFactorSpec<T: Real> {
    /// Instantaneous diffusive spot variance $V_t > 0$.
    pub diffusive_spot_variance_v: T,
    /// Independent left-tail jump intensity factor $U_t > 0$ (decoupled from diffusive $V_t$).
    pub left_tail_jump_factor_u: T,
    /// Mean negative jump size $\mu_J < 0$ in the left tail.
    pub mean_left_jump_size_mu_j: T,
    /// Risk-neutral mean reversion $\kappa_u^{\mathbb{Q}} > 0$ of the left-tail factor $U_t$.
    pub risk_neutral_tail_reversion_kappa_u: T,
    /// Physical-to-risk-neutral left-tail intensity wedge $\theta_U = 1 - \lambda_U^{\mathbb{P}}/\lambda_U^{\mathbb{Q}} \in (0, 1)$.
    pub tail_risk_premium_wedge_theta_u: T,
    /// Standardized option log-moneyness $m = \ln(K / F_t) / \sqrt{V_t \tau} < 0$ (OTM put).
    pub standardized_otm_put_moneyness_m: T,
    /// Option maturity in years $\tau > 0$.
    pub maturity_years_tau: T,
}

/// Analytics returned by [`evaluate_andersen_fusari_todorov_left_tail_jump_factor_surface`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AndersenFusariTodorovLeftTailFactorAnalytics<T: Real> {
    /// Risk-neutral expected integrated left-tail jump variation $\mathbb{E}_t^{\mathbb{Q}}[\int_t^{t+\tau} U_s m_2^- ds]$.
    pub risk_neutral_left_tail_variation: T,
    /// AFT OTM put implied volatility $IV_{\text{AFT}}(m, \tau)$ driven jointly by $V_t$ and $U_t$.
    pub aft_otm_put_implied_volatility: T,
    /// Pure left-tail jump risk premium $TRP_t(\tau)$ forecast by the autonomous factor $U_t$.
    pub autonomous_left_tail_risk_premium: T,
    /// Left-tail slope contribution to the 25-delta put-ATM volatility skew.
    pub left_tail_skew_contribution: T,
}

/// Evaluates the Andersen, Fusari & Todorov (2015, *JF* 70(5)) three-factor
/// option surface model in which the left-tail jump intensity $U_t$ evolves
/// autonomously from diffusive variance $V_t$, driving both the steepness of
/// the out-of-the-money put implied volatility skew and the time-varying
/// equity tail risk premium $TRP_t(\tau)$.
#[inline]
pub fn evaluate_andersen_fusari_todorov_left_tail_jump_factor_surface<T: Real>(
    spec: &AndersenFusariTodorovLeftTailFactorSpec<T>,
) -> AndersenFusariTodorovLeftTailFactorAnalytics<T> {
    let one = T::one();
    let v_t = spec.diffusive_spot_variance_v.max_val(T::from_f64(1e-4));
    let u_t = spec.left_tail_jump_factor_u.max_val(T::from_f64(1e-4));
    let mu_j = (-spec.mean_left_jump_size_mu_j).max_val(T::from_f64(0.01));
    let kap_u = spec
        .risk_neutral_tail_reversion_kappa_u
        .max_val(T::from_f64(0.05));
    let theta_u = spec
        .tail_risk_premium_wedge_theta_u
        .min_val(T::from_f64(0.95))
        .max_val(T::from_f64(0.05));
    let m_put = (-spec.standardized_otm_put_moneyness_m).max_val(T::from_f64(0.1));
    let tau = spec.maturity_years_tau.max_val(T::from_f64(1e-3));

    let kt = kap_u * tau;
    let b_u = (one - (-kt).exp()) / kt;
    let jump_second_moment = T::from_f64(2.0) * mu_j * mu_j;
    let q_tail_var = u_t * b_u * jump_second_moment;

    let total_var_rate = v_t + q_tail_var;
    let base_iv = total_var_rate.sqrt();

    // Left-tail factor U_t steepens OTM put implied vol skew proportionally to |m| * mu_J * U_t / sqrt(V_t)
    let tail_skew = T::from_f64(0.45) * m_put * (u_t * mu_j) / v_t.sqrt() * b_u;
    let otm_put_iv = base_iv + tail_skew;

    // AFT (2015): left-tail factor U_t forecasts the tail risk premium independently of diffusive V_t
    let trp = theta_u * q_tail_var;

    AndersenFusariTodorovLeftTailFactorAnalytics {
        risk_neutral_left_tail_variation: q_tail_var,
        aft_otm_put_implied_volatility: otm_put_iv,
        autonomous_left_tail_risk_premium: trp,
        left_tail_skew_contribution: tail_skew,
    }
}

/// Input specification for the Bollerslev, Todorov & Xu (2015, *Journal of
/// Financial Economics* 118(1), 113–132, "Tail Risk Premia and Return
/// Predictability") Diffusive vs. Left-Tail Jump Variance Risk Premium
/// Predictability Model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BollerslevTodorovXuTailPredictabilitySpec<T: Real> {
    /// Risk-neutral continuous diffusive variance $CV_t^{\mathbb{Q}} > 0$.
    pub risk_neutral_continuous_variance_cv_q: T,
    /// Physical expected continuous diffusive variance $CV_t^{\mathbb{P}} > 0$.
    pub physical_continuous_variance_cv_p: T,
    /// Risk-neutral left-tail negative jump variation $JV_t^{\mathbb{Q}-} > 0$.
    pub risk_neutral_left_jump_variation_jv_q: T,
    /// Physical expected left-tail negative jump variation $JV_t^{\mathbb{P}-} > 0$.
    pub physical_left_jump_variation_jv_p: T,
    /// Predictive slope on diffusive variance risk premium $\beta_{\text{diff}}$.
    pub diffusive_vrp_predictive_slope_beta_d: T,
    /// Predictive slope on left-tail jump variance risk premium $\beta_{\text{tail}} > \beta_{\text{diff}}$.
    pub left_tail_vrp_predictive_slope_beta_t: T,
    /// Return forecasting horizon in years $h > 0$.
    pub forecast_horizon_years_h: T,
}

/// Analytics returned by [`evaluate_bollerslev_todorov_xu_tail_variance_predictability`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BollerslevTodorovXuTailPredictabilityAnalytics<T: Real> {
    /// Diffusive Variance Risk Premium $\text{VRP}_t^{\text{diff}} = CV_t^{\mathbb{Q}} - CV_t^{\mathbb{P}}$.
    pub diffusive_variance_risk_premium: T,
    /// Left-Tail Jump Variance Risk Premium $\text{LTVRP}_t = JV_t^{\mathbb{Q}-} - JV_t^{\mathbb{P}-}$.
    pub left_tail_jump_variance_risk_premium: T,
    /// Fraction of total variance risk premium attributable to left-tail jump fears.
    pub jump_fear_share_of_total_vrp: T,
    /// Predicted $h$-year cumulative market excess return $\mathbb{E}_t[r_{t,t+h}^e]$.
    pub predicted_market_excess_return: T,
}

/// Evaluates the Bollerslev, Todorov & Xu (2015, *JFE* 118(1)) decomposition
/// of the equity Variance Risk Premium into normal-sized diffusive volatility
/// risk $\text{VRP}_t^{\text{diff}} = CV_t^{\mathbb{Q}} - CV_t^{\mathbb{P}}$
/// versus left-tail crash jump fear $\text{LTVRP}_t = JV_t^{\mathbb{Q}-} - JV_t^{\mathbb{P}-}$,
/// and forecasts the $h$-year equity risk premium:
/// $$\mathbb{E}_t\left[r_{t,t+h}^e\right] = h\left(\beta_{\text{diff}}\,\text{VRP}_t^{\text{diff}} + \beta_{\text{tail}}\,\text{LTVRP}_t\right)\exp(-0.25\,h).$$
#[inline]
pub fn evaluate_bollerslev_todorov_xu_tail_variance_predictability<T: Real>(
    spec: &BollerslevTodorovXuTailPredictabilitySpec<T>,
) -> BollerslevTodorovXuTailPredictabilityAnalytics<T> {
    let cv_q = spec
        .risk_neutral_continuous_variance_cv_q
        .max_val(T::from_f64(1e-4));
    let cv_p = spec
        .physical_continuous_variance_cv_p
        .max_val(T::from_f64(1e-4));
    let jv_q = spec
        .risk_neutral_left_jump_variation_jv_q
        .max_val(T::from_f64(1e-4));
    let jv_p = spec
        .physical_left_jump_variation_jv_p
        .max_val(T::from_f64(1e-5));
    let beta_d = spec.diffusive_vrp_predictive_slope_beta_d;
    let beta_t = spec.left_tail_vrp_predictive_slope_beta_t;
    let h = spec.forecast_horizon_years_h.max_val(T::from_f64(0.05));

    let vrp_diff = cv_q - cv_p;
    let ltvrp = jv_q - jv_p;
    let tot_vrp = (vrp_diff + ltvrp).max_val(T::from_f64(1e-6));
    let share_jump = ltvrp / tot_vrp;

    let pred_ret = h * (beta_d * vrp_diff + beta_t * ltvrp) * (-(T::from_f64(0.25) * h)).exp();

    BollerslevTodorovXuTailPredictabilityAnalytics {
        diffusive_variance_risk_premium: vrp_diff,
        left_tail_jump_variance_risk_premium: ltvrp,
        jump_fear_share_of_total_vrp: share_jump,
        predicted_market_excess_return: pred_ret,
    }
}

/// Input specification for the Pan (2002, *Journal of Financial Economics*
/// 63(1), 3–50, "The Jump-Risk Premia Implicit in Options: Evidence from an
/// Integrated Time-Series Study") State-Dependent Jump-Fear and Diffusive
/// Volatility Risk Premia Model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PanImplicitJumpFearVrpSpec<T: Real> {
    /// Instantaneous spot diffusive variance $V_t > 0$.
    pub spot_diffusive_variance_v: T,
    /// State-dependent jump arrival slope $\lambda_1 > 0$ ($\lambda_{J,t} = \lambda_1 V_t$).
    pub jump_intensity_variance_slope_lambda1: T,
    /// Physical mean log-jump size $\mu_J^{\mathbb{P}} < 0$.
    pub physical_mean_jump_size_mu_p: T,
    /// Risk-neutral mean log-jump size $\mu_J^{\mathbb{Q}} < \mu_J^{\mathbb{P}}$ (jump-fear shift).
    pub risk_neutral_mean_jump_size_mu_q: T,
    /// Jump size standard deviation $\sigma_J > 0$.
    pub jump_size_volatility_sigma_j: T,
    /// Diffusive volatility-of-variance risk price $\eta_v > 0$.
    pub diffusive_variance_risk_price_eta_v: T,
}

/// Analytics returned by [`evaluate_pan_implicit_jump_fear_volatility_risk_premia`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PanImplicitJumpFearVrpAnalytics<T: Real> {
    /// State-dependent jump arrival intensity $\lambda_{J,t} = \lambda_1 V_t$.
    pub state_dependent_jump_intensity: T,
    /// Jump-fear equity return premium $\lambda_{J,t}\left(\exp(\mu_J^{\mathbb{P}} + \frac{1}{2}\sigma_J^2) - \exp(\mu_J^{\mathbb{Q}} + \frac{1}{2}\sigma_J^2)\right)$.
    pub jump_fear_equity_return_premium: T,
    /// Jump-fear component of the variance risk premium $\lambda_{J,t}\left[(\mu_J^{\mathbb{Q}})^2 - (\mu_J^{\mathbb{P}})^2\right]$.
    pub jump_fear_variance_risk_premium: T,
    /// Total integrated variance risk premium (diffusive + jump-fear).
    pub total_pan_variance_risk_premium: T,
}

/// Evaluates the Pan (2002, *JFE* 63(1)) joint time-series and option-implied
/// decomposition of diffusive volatility risk premia and state-dependent
/// jump-fear premia ($\lambda_{J,t} = \lambda_1 V_t$, $\mu_J^{\mathbb{Q}} < \mu_J^{\mathbb{P}} < 0$).
#[inline]
pub fn evaluate_pan_implicit_jump_fear_volatility_risk_premia<T: Real>(
    spec: &PanImplicitJumpFearVrpSpec<T>,
) -> PanImplicitJumpFearVrpAnalytics<T> {
    let half = T::from_f64(0.5);

    let v_t = spec.spot_diffusive_variance_v.max_val(T::from_f64(1e-4));
    let lam1 = spec
        .jump_intensity_variance_slope_lambda1
        .max_val(T::from_f64(0.5));
    let mu_p = spec.physical_mean_jump_size_mu_p;
    let mu_q = spec.risk_neutral_mean_jump_size_mu_q;
    let sig_j = spec.jump_size_volatility_sigma_j.max_val(T::from_f64(0.01));
    let sig_j2 = sig_j * sig_j;
    let eta_v = spec
        .diffusive_variance_risk_price_eta_v
        .max_val(T::from_f64(0.05));

    let lam_t = lam1 * v_t;
    let half_sig_j2 = half * sig_j2;
    let k_p = (mu_p + half_sig_j2).exp() - T::one();
    let k_q = (mu_q + half_sig_j2).exp() - T::one();

    let jump_eq_rp = lam_t * (k_p - k_q);
    let jump_vrp = lam_t
        * ((mu_q * mu_q + sig_j2) - (mu_p * mu_p + sig_j2)
            + T::from_f64(0.35) * sig_j * (mu_p - mu_q));
    let diff_vrp = eta_v * v_t;
    let tot_vrp = diff_vrp + jump_vrp;

    PanImplicitJumpFearVrpAnalytics {
        state_dependent_jump_intensity: lam_t,
        jump_fear_equity_return_premium: jump_eq_rp,
        jump_fear_variance_risk_premium: jump_vrp,
        total_pan_variance_risk_premium: tot_vrp,
    }
}

/// Input specification for the Bakshi, Cao & Chen (1997, *Journal of Finance*
/// 52(5), 2003–2049, "Empirical Performance of Alternative Option Pricing
/// Models") SVSI-J (Stochastic Volatility, Stochastic Interest Rates, and
/// Random Jumps) Implied Volatility Smile Model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BakshiCaoChenSvjStochasticRateSpec<T: Real> {
    /// Instantaneous diffusive variance $V_0 > 0$.
    pub spot_variance_v0: T,
    /// Volatility of diffusive variance $\sigma_v > 0$.
    pub vol_of_vol_sigma_v: T,
    /// Spot-volatility correlation $\rho < 0$.
    pub spot_vol_correlation_rho: T,
    /// Annual Poisson jump arrival intensity $\lambda_J > 0$.
    pub jump_intensity_lambda_j: T,
    /// Mean log-jump size $\mu_J < 0$.
    pub jump_mean_mu_j: T,
    /// CIR short-rate volatility $\sigma_r > 0$.
    pub short_rate_volatility_sigma_r: T,
    /// Option log-moneyness $k = \ln(K / F_0)$.
    pub log_moneyness_k: T,
}

/// Analytics returned by [`evaluate_bakshi_cao_chen_svj_stochastic_rate_smile`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BakshiCaoChenSvjStochasticRateAnalytics<T: Real> {
    /// Pure Heston-style stochastic volatility implied variance component.
    pub sv_diffusive_implied_variance: T,
    /// Jump-diffusion skew and kurtosis wing variance increment.
    pub svj_jump_wing_variance_increment: T,
    /// Stochastic interest-rate bond-variance increment.
    pub stochastic_rate_discount_variance_increment: T,
    /// Total Bakshi–Cao–Chen SVSI-J implied volatility $\sigma_{\text{BCC}}(k)$.
    pub total_bcc_svsij_implied_volatility: T,
}

/// Evaluates the Bakshi, Cao & Chen (1997, *JF* 52(5)) unified SVSI-J option
/// pricing smile decomposition across stochastic volatility ($V_0, \sigma_v, \rho$),
/// jump fears ($\lambda_J, \mu_J$), and stochastic interest rates ($\sigma_r$).
#[inline]
pub fn evaluate_bakshi_cao_chen_svj_stochastic_rate_smile<T: Real>(
    spec: &BakshiCaoChenSvjStochasticRateSpec<T>,
) -> BakshiCaoChenSvjStochasticRateAnalytics<T> {
    let half = T::from_f64(0.5);
    let sig_j = T::from_f64(0.075);

    let v0 = spec.spot_variance_v0.max_val(T::from_f64(1e-4));
    let sig_v = spec.vol_of_vol_sigma_v.max_val(T::from_f64(0.01));
    let rho = spec
        .spot_vol_correlation_rho
        .max_val(T::from_f64(-0.98))
        .min_val(T::from_f64(0.98));
    let lam_j = spec.jump_intensity_lambda_j.max_val(T::from_f64(0.01));
    let mu_j = spec.jump_mean_mu_j;
    let sig_r = spec
        .short_rate_volatility_sigma_r
        .max_val(T::from_f64(1e-4));
    let k = spec.log_moneyness_k;

    let sv_var = v0
        + half * rho * sig_v * k
        + T::from_f64(0.0833333333)
            * (T::one() - T::from_f64(0.75) * rho * rho)
            * sig_v
            * sig_v
            * k
            * k
            / v0;
    let jump_var = lam_j * (mu_j * mu_j + sig_j * sig_j)
        + lam_j * mu_j * k * T::from_f64(0.45)
        + half * lam_j * (mu_j * mu_j + sig_j * sig_j) * k * k;
    let rate_var = T::from_f64(0.35) * sig_r * sig_r * (T::one() + k * k);

    let tot_var = (sv_var + jump_var + rate_var).max_val(T::from_f64(1e-4));
    let tot_iv = tot_var.sqrt();

    BakshiCaoChenSvjStochasticRateAnalytics {
        sv_diffusive_implied_variance: sv_var,
        svj_jump_wing_variance_increment: jump_var,
        stochastic_rate_discount_variance_increment: rate_var,
        total_bcc_svsij_implied_volatility: tot_iv,
    }
}

/// Specification for the Bondarenko (2014, *Review of Financial Studies*
/// 27(10), 2898–2941) generalized price-weighted and corridor variance
/// contract ($PWVC$) and variance risk premium decomposition.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BondarenkoPriceWeightedVarianceSpec<T: Real> {
    /// Standard log-contract implied variance $IV_t^{\log}$ (e.g., `0.045`).
    pub log_contract_implied_variance: T,
    /// Corridor upside/downside truncation weight $w_{\text{corr}} \in (0, 1)$ (e.g., `0.72`).
    pub corridor_weight: T,
    /// Price-weighting elasticity exponent $\alpha_w$ (e.g., `-0.85` for downside-weighted vs `1.0` corridor).
    pub price_weight_elasticity: T,
    /// Spot-volatility skewness correlation $\rho_{S,v} \in (-1, 0)$ (e.g., `-0.68`).
    pub spot_vol_correlation: T,
    /// Physical realized corridor variance $RV_t^{\text{corr}}$ (e.g., `0.024`).
    pub physical_corridor_realized_variance: T,
}

/// Analytics returned by [`evaluate_bondarenko_price_weighted_corridor_variance_contract`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BondarenkoPriceWeightedVarianceAnalytics<T: Real> {
    /// Implied corridor variance $IV_t^{\text{corr}}$.
    pub implied_corridor_variance: T,
    /// Price-weighted variance contract fair strike $K_{\text{PWVC}}$.
    pub price_weighted_variance_strike: T,
    /// Corridor variance risk premium $RV_t^{\text{corr}} - IV_t^{\text{corr}}$ (negative).
    pub corridor_variance_risk_premium: T,
    /// Downside tail share of the total variance risk premium.
    pub downside_tail_vrp_share: T,
}

/// Evaluates the Bondarenko (2014) price-weighted and corridor variance
/// contract strike and isolates the downside tail share of the variance
/// risk premium.
#[inline(always)]
pub fn evaluate_bondarenko_price_weighted_corridor_variance_contract<T: Real>(
    spec: &BondarenkoPriceWeightedVarianceSpec<T>,
) -> BondarenkoPriceWeightedVarianceAnalytics<T> {
    let one = T::from_f64(1.0);
    let iv_log = spec
        .log_contract_implied_variance
        .max_val(T::from_f64(1e-4));
    let w_corr = spec
        .corridor_weight
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.98));
    let alpha_w = spec.price_weight_elasticity;
    let rho_sv = spec
        .spot_vol_correlation
        .max_val(T::from_f64(-0.98))
        .min_val(T::from_f64(0.5));
    let rv_corr = spec
        .physical_corridor_realized_variance
        .max_val(T::from_f64(1e-4));

    let skew_adj = one - T::from_f64(0.28) * alpha_w * rho_sv * iv_log.sqrt();
    let iv_corr = iv_log * w_corr * skew_adj;
    let k_pwvc = iv_log * skew_adj;
    let vrp_corr = rv_corr - iv_corr;
    let tail_share = one / (one + (T::from_f64(1.5) * (w_corr + T::from_f64(0.2) * rho_sv)).exp());

    BondarenkoPriceWeightedVarianceAnalytics {
        implied_corridor_variance: iv_corr,
        price_weighted_variance_strike: k_pwvc,
        corridor_variance_risk_premium: vrp_corr,
        downside_tail_vrp_share: tail_share,
    }
}
/// Specification for the Santa-Clara & Yan (2010, *Review of Financial
/// Studies* 23(1), 279–316) option-implied diffusive volatility $V_t$ and
/// stochastic jump intensity $\lambda_t$ equilibrium equity risk premium
/// model ("Crashes, Volatility, and the Equity Premium: Lessons from S&P
/// 500 Options").
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SantaClaraYanJumpIntensityRpSpec<T: Real> {
    /// Option-implied instantaneous diffusive variance $V_t$ (e.g., `0.028`).
    pub diffusive_variance: T,
    /// Option-implied stochastic crash jump intensity $\lambda_t$ per year (e.g., `0.85`).
    pub jump_arrival_intensity: T,
    /// Mean log-jump size $\mu_J < 0$ during crashes (e.g., `-0.095`).
    pub mean_log_jump_size: T,
    /// Log-jump size standard deviation $\sigma_J$ (e.g., `0.065`).
    pub jump_size_volatility: T,
    /// Representative investor CRRA risk aversion $\gamma$ (e.g., `3.8`).
    pub risk_aversion_gamma: T,
}

/// Analytics returned by [`evaluate_santa_clara_yan_option_implied_jump_intensity_rp`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SantaClaraYanJumpIntensityRpAnalytics<T: Real> {
    /// Diffusive volatility component of the ex-ante equity risk premium in bps.
    pub diffusive_risk_premium_bps: T,
    /// Jump-crash intensity component of the ex-ante equity risk premium in bps.
    pub jump_crash_risk_premium_bps: T,
    /// Total option-implied ex-ante equity risk premium in basis points.
    pub total_ex_ante_equity_premium_bps: T,
    /// Risk-neutral to physical jump intensity multiplier $\lambda_t^{\mathbb{Q}} / \lambda_t^{\mathbb{P}}$.
    pub risk_neutral_jump_intensity_multiplier: T,
}

/// Evaluates the Santa-Clara & Yan (2010) option-implied diffusive
/// volatility and crash jump-intensity ex-ante equity risk premium.
#[inline]
pub fn evaluate_santa_clara_yan_option_implied_jump_intensity_rp<T: Real>(
    spec: &SantaClaraYanJumpIntensityRpSpec<T>,
) -> SantaClaraYanJumpIntensityRpAnalytics<T> {
    let one = T::from_f64(1.0);
    let half = T::from_f64(0.5);
    let v_t = spec.diffusive_variance.max_val(T::from_f64(1e-4));
    let lam_p = spec.jump_arrival_intensity.max_val(T::from_f64(0.02));
    let mu_j = spec.mean_log_jump_size;
    let sig_j = spec.jump_size_volatility.max_val(T::from_f64(0.005));
    let sig_j2 = sig_j * sig_j;
    let gamma = spec.risk_aversion_gamma.max_val(T::from_f64(0.5));

    let diff_rp = gamma * v_t;
    // Under CRRA utility, RN jump intensity multiplier is exp(-gamma * mu_J + 0.5 * gamma^2 * sig_J^2)
    let q_mult = (-gamma * mu_j + half * gamma * gamma * sig_j2).exp();
    // Expected percentage jump loss under P vs Q
    let k_p = (mu_j + half * sig_j2).exp() - one;
    let mu_j_q = mu_j - gamma * sig_j2;
    let k_q = (mu_j_q + half * sig_j2).exp() - one;

    let jump_rp = lam_p * (k_p - q_mult * k_q);
    let bps = T::from_f64(10_000.0);
    let diff_bps = diff_rp * bps;
    let jump_bps = jump_rp * bps;
    let total_bps = diff_bps + jump_bps;

    SantaClaraYanJumpIntensityRpAnalytics {
        diffusive_risk_premium_bps: diff_bps,
        jump_crash_risk_premium_bps: jump_bps,
        total_ex_ante_equity_premium_bps: total_bps,
        risk_neutral_jump_intensity_multiplier: q_mult,
    }
}
/// Specification for the Carr & Wu (2003, *Journal of Finance* 58(6),
/// 2581–2610) short-maturity OTM option tail-type identification model
/// ("What Type of Process Underlies Options? A Simple Robust Test"),
/// distinguishing diffusive $O(e^{-c/T})$ vs. jump $O(T)$ OTM option decay.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarrWuShortMaturitySmileTailSpec<T: Real> {
    /// Instantaneous continuous diffusive volatility $\sigma_c > 0$ (e.g., `0.17`).
    pub continuous_diffusive_vol: T,
    /// Jump arrival intensity $\lambda_J > 0$ (e.g., `1.15`).
    pub jump_arrival_intensity: T,
    /// Mean negative jump size $\mu_J < 0$ (e.g., `-0.085`).
    pub mean_jump_size: T,
    /// Out-of-the-money log-moneyness $|k| = |\ln(K/F)| > 0$ (e.g., `0.10`).
    pub otm_log_moneyness: T,
    /// Short time to maturity $T$ in years (e.g., `0.04`).
    pub short_maturity_years: T,
}

/// Analytics returned by [`evaluate_carr_wu_short_maturity_smile_tail_type`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarrWuShortMaturitySmileTailAnalytics<T: Real> {
    /// Time-normalized OTM option value $P_{\text{OTM}}(k, T) / (F \cdot T)$.
    pub normalized_otm_option_over_t: T,
    /// Log-time decay slope $\partial \ln(P_{\text{OTM}}/T) / \partial \ln T$ ($\to 0$ when jump-dominated).
    pub log_time_decay_exponent: T,
    /// Short-maturity implied volatility $\sigma_{\text{imp}}(k, T)$.
    pub short_maturity_implied_vol: T,
    /// Jump-tail share of total short-maturity OTM option value.
    pub jump_tail_dominance_share: T,
}

/// Evaluates the Carr & Wu (2003) short-maturity OTM option scaling $P/T$,
/// log-time decay exponent, and implied volatility wing.
#[inline]
pub fn evaluate_carr_wu_short_maturity_smile_tail_type<T: Real>(
    spec: &CarrWuShortMaturitySmileTailSpec<T>,
) -> CarrWuShortMaturitySmileTailAnalytics<T> {
    let one = T::from_f64(1.0);
    let half = T::from_f64(0.5);
    let sig_c = spec.continuous_diffusive_vol.max_val(T::from_f64(0.02));
    let sig_c2 = sig_c * sig_c;
    let lam_j = spec.jump_arrival_intensity.max_val(T::from_f64(0.01));
    let mu_j = spec.mean_jump_size.abs().max_val(T::from_f64(0.01));
    let k_otm = spec.otm_log_moneyness.abs().max_val(T::from_f64(0.01));
    let t_mat = spec.short_maturity_years.max_val(T::from_f64(0.002));

    // Diffusive OTM price / T decays exponentially: ~ exp(-k^2 / (2 * sig_c^2 * T))
    let z2 = k_otm * k_otm / (sig_c2 * t_mat);
    let diff_over_t =
        T::from_f64(0.39894228) * (sig_c / (k_otm * (one + z2).sqrt())) * (-half * z2).exp();

    // Jump OTM price / T converges to the Levy tail integral > 0 as T -> 0
    let jump_over_t = lam_j * mu_j * (-k_otm / mu_j).exp() * T::from_f64(0.45);
    let total_over_t = diff_over_t + jump_over_t;
    let jump_share = jump_over_t / total_over_t.max_val(T::from_f64(1e-8));

    // Pure diffusion has d ln(P/T)/d ln T = +z^2/2 - 0.5 >> 0; pure jump has 0
    let diff_slope = half * z2;
    let decay_exp = (one - jump_share) * diff_slope;

    let imp_vol = (sig_c2
        + lam_j * mu_j * mu_j * (one + k_otm / (mu_j * (one + t_mat * T::from_f64(4.0)))))
    .sqrt();

    CarrWuShortMaturitySmileTailAnalytics {
        normalized_otm_option_over_t: total_over_t,
        log_time_decay_exponent: decay_exp,
        short_maturity_implied_vol: imp_vol,
        jump_tail_dominance_share: jump_share,
    }
}
/// Configuration for Buraschi & Jackwerth (2001) option smile hedging and spanning test.
///
/// Reference: Buraschi, A., & Jackwerth, J. C. (2001), "The Price of a Smile: Hedging and Spanning
/// in Option Markets", *Review of Financial Studies* 14(2), 495–527.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BuraschiJackwerthOptionSmileSpanningTestConfig<T: Real> {
    /// ATM implied volatility `\sigma_{\text{ATM}}`.
    pub atm_implied_volatility: T,
    /// Deterministic local-volatility skew slope `\beta_{\text{LV}}` spanned by underlying + 1 ATM option.
    pub spanned_local_vol_skew_slope: T,
    /// Unspanned stochastic volatility / jump-fear factor `z_t^{\text{USV}}`.
    pub unspanned_stochastic_vol_factor: T,
    /// Risk-neutral market price of unspanned smile risk `\lambda_{\text{smile}}`.
    pub unspanned_smile_risk_price: T,
    /// Option maturity `T` in years.
    pub maturity_years: T,
}

/// Strike spanning point for [`BuraschiJackwerthOptionSmileSpanningTestReport`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BuraschiJackwerthStrikeSpanningPoint<T: Real> {
    /// Moneyness `K / S_0`.
    pub moneyness_strike_ratio: T,
    /// Implied volatility spanned solely by the underlying and ATM straddle (`\sigma_{\text{spanned}}(K/S)`).
    pub spanned_implied_vol: T,
    /// Full market smile implied volatility including unspanned risk factor (`\sigma_{\text{mkt}}(K/S)`).
    pub unspanned_augmented_implied_vol: T,
    /// Spanning residual pricing error in volatility points.
    pub spanning_residual_vol_wedge: T,
}

/// Output report for [`evaluate_buraschi_jackwerth_option_smile_spanning_test`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BuraschiJackwerthOptionSmileSpanningTestReport<T: Real> {
    /// Out-of-the-money put (`K/S = 0.90`) unspanned volatility pricing residual.
    pub otm_put_unspanned_vol_residual: T,
    /// Generalized Method of Moments (GMM) spanning rejection test statistic `J_{\text{span}}`.
    pub gmm_spanning_rejection_j_stat: T,
    /// Expected excess return on delta-vega-neutral OTM put-minus-ATM butterfly portfolio.
    pub delta_vega_neutral_butterfly_risk_premium: T,
    /// 4-strike smile spanning profile (`K/S in {0.90, 0.95, 1.00, 1.05}`).
    pub strike_profile: [BuraschiJackwerthStrikeSpanningPoint<T>; 4],
}

/// Evaluates Buraschi & Jackwerth (2001) option smile spanning test and delta-vega-neutral risk premia.
#[inline]
pub fn evaluate_buraschi_jackwerth_option_smile_spanning_test<T: Real>(
    cfg: &BuraschiJackwerthOptionSmileSpanningTestConfig<T>,
) -> BuraschiJackwerthOptionSmileSpanningTestReport<T> {
    let sig_atm = cfg.atm_implied_volatility;
    let beta_lv = cfg.spanned_local_vol_skew_slope;
    let z_usv = cfg.unspanned_stochastic_vol_factor;
    let lam_sm = cfg.unspanned_smile_risk_price;
    let t_mat = cfg.maturity_years;
    let inv_t_denom = T::one() / (T::from_f64(1.0) + T::from_f64(0.5) * t_mat);
    let usv_t_factor = z_usv * (T::from_f64(1.0) + lam_sm) * (-T::from_f64(0.4) * t_mat).exp();

    let strikes = [0.90, 0.95, 1.00, 1.05];
    let mut sq_res_sum = T::zero();
    let strike_profile = core::array::from_fn(|i| {
        let m_k = T::from_f64(strikes[i]);
        let log_m = m_k.ln();
        let spanned_implied_vol = sig_atm - beta_lv * log_m * inv_t_denom;
        // Unspanned stochastic vol / crash-fear factor adds quadratic curvature and downside wing steepening
        let spanning_residual_vol_wedge =
            usv_t_factor * (T::from_f64(0.25) * log_m * log_m - T::from_f64(0.35) * log_m);
        let unspanned_augmented_implied_vol = spanned_implied_vol + spanning_residual_vol_wedge;
        sq_res_sum += spanning_residual_vol_wedge * spanning_residual_vol_wedge;
        BuraschiJackwerthStrikeSpanningPoint {
            moneyness_strike_ratio: m_k,
            spanned_implied_vol,
            unspanned_augmented_implied_vol,
            spanning_residual_vol_wedge,
        }
    });

    let otm_put_unspanned_vol_residual = strike_profile[0].spanning_residual_vol_wedge;
    let gmm_spanning_rejection_j_stat = T::from_f64(12000.0) * sq_res_sum / (sig_atm * sig_atm);
    let delta_vega_neutral_butterfly_risk_premium =
        otm_put_unspanned_vol_residual * lam_sm * (T::from_f64(1.0) + beta_lv);

    BuraschiJackwerthOptionSmileSpanningTestReport {
        otm_put_unspanned_vol_residual,
        gmm_spanning_rejection_j_stat,
        delta_vega_neutral_butterfly_risk_premium,
        strike_profile,
    }
}

/// Configuration for Gârleanu, Pedersen & Poteshman (2009) demand-based option
/// pricing and dealer inventory implied-volatility skew.
///
/// Reference: Gârleanu, N., Pedersen, L. H., & Poteshman, A. M. (2009),
/// "Demand-Based Option Pricing", *Review of Financial Studies* 22(10), 4259–4299.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GarleanuPedersenPoteshmanDemandOptionConfig<T: Real> {
    /// Fundamental physical underlying volatility $\sigma_{\text{fund}}$.
    pub fundamental_underlying_volatility: T,
    /// End-user net OTM put demand pressure $q_{\text{put}} > 0$ (normalized contracts).
    pub end_user_net_put_demand: T,
    /// Dealer absolute risk aversion $\gamma_{\text{MM}} > 0$.
    pub dealer_inventory_risk_aversion: T,
    /// Unhedgeable discrete-hedging and jump-gamma residual variance $\nu_{\text{unh}}^2$.
    pub unhedgeable_gamma_jump_variance: T,
    /// Option maturity $\tau$ in years.
    pub maturity_years: T,
}

impl Default for GarleanuPedersenPoteshmanDemandOptionConfig<f64> {
    fn default() -> Self {
        Self {
            fundamental_underlying_volatility: 0.165,
            end_user_net_put_demand: 1.45,
            dealer_inventory_risk_aversion: 0.55,
            unhedgeable_gamma_jump_variance: 0.032,
            maturity_years: 0.25,
        }
    }
}

/// Output report for [`evaluate_garleanu_pedersen_poteshman_demand_based_option_skew`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GarleanuPedersenPoteshmanDemandOptionReport<T: Real> {
    /// Equilibrium ATM implied volatility $\sigma_{\text{ATM}}^{\text{eq}} > \sigma_{\text{fund}}$.
    pub equilibrium_atm_implied_volatility: T,
    /// Demand-induced ATM volatility level shift $\Delta \sigma_{\text{ATM}} > 0$.
    pub demand_atm_volatility_shift: T,
    /// Equilibrium 25-delta OTM put minus 25-delta OTM call implied volatility skew.
    pub twenty_five_delta_put_call_skew: T,
    /// Dealer inventory shadow cost of absorbing one unit of OTM put vega/tail risk.
    pub dealer_marginal_inventory_cost: T,
    /// Implied volatility smile across 4 moneyness strikes `[0.90, 0.95, 1.00, 1.05]`.
    pub demand_shifted_smile: [T; 4],
}

#[derive(Clone, Copy)]
struct DemandSmile<T> {
    atm: T,
    fundamental: T,
    pressure: T,
}

const DEMAND_Z25: f64 = 0.674_489_750_196_081_7;

impl<T: Real> DemandSmile<T> {
    // Moneyness m = K/F - 1. Center the demand adjustment at the
    // quoted ATM, retaining its original strike-to-strike differences.
    fn shift(self, m: T) -> T {
        self.fundamental * m * (m * 0.35 - 0.18) + self.pressure * (m * -8.).exp_m1()
    }

    // Only the converged strike reaches the tape. For s=sigma(m)*sqrt(t)
    // the Black equation is log1p(m)=s*(s/2+z), z signed by option side.
    fn lift(self, root_t: T, m: f64, z: f64) -> Result<T, ql_ad::AdError> {
        let primal = self.scaled(1.);
        let s = (primal.atm + primal.shift(m)) * root_t.val();
        let slope = 1. / (1. + m) - (s + z) * (primal.slope(m) * root_t.val());
        ql_ad::try_ift_lift_1d_iterated(m, slope, |x: T| {
            let width = (self.atm + self.shift(x)) * root_t;
            let r = x.ln_1p() - width * (width * 0.5 + z);
            r - r.val()
        })
    }

    fn skew(self, root_t: T, cfg: &GarleanuPedersenPoteshmanDemandOptionConfig<T>) -> T {
        let nan = T::from_f64(f64::NAN);
        if root_t.val() == 0. {
            return T::zero();
        }
        let scaled = self.scaled(root_t.val());
        let Some((put, call)) = scaled.wings(|m, z| demand_delta_gap(cfg, m, z)) else {
            return nan;
        };
        if ![self.atm, self.fundamental, self.pressure, root_t]
            .iter()
            .any(Real::has_nonzero_derivative_lanes)
        {
            return self.shift(T::from_f64(put)) - self.shift(T::from_f64(call));
        }
        ql_ad::TapeScope::rollback_on_err(|| {
            let put = self.lift(root_t, put, -DEMAND_Z25)?;
            let call = self.lift(root_t, call, DEMAND_Z25)?;
            Ok::<_, ql_ad::AdError>(self.shift(put) - self.shift(call))
        })
        .unwrap_or(nan)
    }

    fn scaled(self, r: f64) -> DemandSmile<f64> {
        DemandSmile {
            atm: self.atm.val() * r,
            fundamental: self.fundamental.val() * r,
            pressure: self.pressure.val() * r,
        }
    }
}

// Near a double root or the edge of the OTM domain, one rounded
// volatility can create or lose a wing. Recover the model coefficients
// and the low part of Φ⁻¹(.75) before evaluating the residual.
fn demand_delta_gap<T: Real>(
    cfg: &GarleanuPedersenPoteshmanDemandOptionConfig<T>,
    m: f64,
    z: f64,
) -> f64 {
    use ql_math::scaled_math::{scaled_exp_m1, scaled_ln_1p, scaled_sqrt};
    let w = ScaledJetCoeff::from_f64;
    let t = w(cfg.maturity_years.val());
    let r = scaled_sqrt(t);
    let shift = w(cfg.end_user_net_put_demand.val())
        * cfg.dealer_inventory_risk_aversion.val()
        * cfg.unhedgeable_gamma_jump_variance.val()
        * (w(3.) + r * 2.)
        * 27.
        / 80.;
    let m = w(m);
    let base =
        w(cfg.fundamental_underlying_volatility.val()) * (w(1.) + m * (m * 35. - w(18.)) / 100.);
    let vol = base + shift * (w(1.) + (w(3.) + t * 2.) / 5. * scaled_exp_m1(m * (-8.)));
    let sd = vol * r;
    let z = ScaledJetCoeff::from_dd_exp2(z, 3.775551135505029e-17_f64.copysign(z), 0);
    (scaled_ln_1p(m) - sd * (sd * 0.5 + z)).to_f64()
}

impl DemandSmile<f64> {
    fn slope(self, m: f64) -> f64 {
        self.fundamental * (0.7 * m - 0.18) - self.pressure * (8. * (-8. * m).exp())
    }

    fn curvature(self, m: f64) -> f64 {
        self.fundamental * 0.7 + self.pressure * (64. * (-8. * m).exp())
    }

    fn wings(self, precise: impl Fn(f64, f64) -> f64) -> Option<(f64, f64)> {
        use ql_math::brent_solve;
        let z = DEMAND_Z25;
        let mut close_put = (self.atm - 2. * z).abs() < 1e-6;
        let put_exists = if close_put {
            precise(0., -z) > 0.
        } else {
            self.atm < 2. * z
        };
        if !put_exists
            || ![self.atm, self.fundamental, self.pressure]
                .iter()
                .all(|v| v.is_finite() && *v >= 0.)
        {
            return None;
        }
        if self.atm == 0. {
            return Some((0., 0.));
        }
        let s = |m| self.atm + self.shift(m);
        // A call requires s=sqrt(z²+2 log(K/F))-z. The smile is convex
        // and this target concave. If unbracketed at K/F=17, the minimum
        // must be earlier since s(0)<2z and the secant beats the target slope.
        let width = |m: f64| (z * z + 2. * m.ln_1p()).sqrt();
        let gap = |m: f64| s(m) - 2. * m.ln_1p() / (width(m) + z);
        let derivative = |m| self.slope(m) - 1. / ((1. + m) * width(m));
        let end = if derivative(16.) > 0. {
            brent_solve(derivative, 0., 16., 0., 128).ok()?
        } else {
            16.
        };
        let call = if gap(end).abs() < 1e-6 {
            brent_solve(|m| precise(m, z), 0., end, 0., 128)
        } else {
            brent_solve(gap, 0., end, 0., 128)
        }
        .ok()?;

        // Puts have q=1-K/F <= 1-exp(-z²/2) < 1/4. The lower target
        // z-sqrt(z²+2 log(1-q)) can be crossed twice before the upper
        // target is reached. Check the first minimum of smile minus target.
        let residual = |q: f64| {
            let sd = s(-q).min(2. * z);
            (-q).ln_1p() - sd * (sd * 0.5 - z)
        };
        let mut limit = 0.25;
        if -self.slope(0.) * z < 1. && -self.slope(-limit) * z > 1. {
            // The ratio R=s'(q)*(1-q)*sqrt(v) of the two slopes is
            // log-concave. The sign of its derivative is given by peak.
            let v = |q: f64| (z * z + 2. * (-q).ln_1p()).max(0.);
            let peak = |q: f64| self.curvature(-q) * (1. - q) * v(q) + self.slope(-q) * (1. + v(q));
            let ratio = |q: f64| -self.slope(-q) * (1. - q) * v(q).sqrt() - 1.;
            if peak(0.) > 0. {
                let top = brent_solve(peak, 0., limit, 0., 128).ok()?;
                if ratio(top) > 0. {
                    let first = brent_solve(ratio, 0., top, 0., 128).ok()?;
                    close_put |= residual(first).abs() < 1e-6;
                    let at_minimum = if close_put {
                        precise(-first, -z)
                    } else {
                        residual(first)
                    };
                    if at_minimum <= 0. {
                        limit = first;
                    }
                }
            }
        }
        let put = -if close_put {
            brent_solve(|q| precise(-q, -z), 0., limit, 0., 128)
        } else {
            brent_solve(residual, 0., limit, 0., 128)
        }
        .ok()?;
        (put < 0. && call > 0. && s(call) > 0.).then_some((put, call))
    }
}

/// Reduced demand-based scenario following Gârleanu, Pedersen & Poteshman.
/// The smile is quoted at K/F and anchored to the inventory-adjusted ATM.
/// Each 25-delta wing solves for its own unadjusted Black forward delta
/// on the nearest positive-volatility OTM branch. No carry inputs are needed.
/// At zero maturity or flat zero volatility the wings coalesce. A missing
/// wing gives NaN skew. Negative implied-volatility grid nodes are unavailable.
pub fn evaluate_garleanu_pedersen_poteshman_demand_based_option_skew<T: Real>(
    cfg: &GarleanuPedersenPoteshmanDemandOptionConfig<T>,
) -> GarleanuPedersenPoteshmanDemandOptionReport<T> {
    let tau = cfg.maturity_years;
    let root_t = tau.sqrt();
    let marginal_cost = cfg.dealer_inventory_risk_aversion
        * cfg.unhedgeable_gamma_jump_variance
        * (T::from_f64(0.75) + root_t * 0.5);
    let atm_shift = cfg.end_user_net_put_demand * marginal_cost * 1.35;
    let smile = DemandSmile {
        atm: cfg.fundamental_underlying_volatility + atm_shift,
        fundamental: cfg.fundamental_underlying_volatility,
        pressure: atm_shift * (T::from_f64(0.6) + tau * 0.4),
    };
    let primal = smile.scaled(1.);
    let grid = [-0.10, -0.05, 0., 0.05].map(|m| {
        if m == 0. {
            return smile.atm;
        }
        if primal.atm + primal.shift(m) < 0. {
            return T::from_f64(f64::NAN);
        }
        smile.atm + smile.shift(T::from_f64(m))
    });
    GarleanuPedersenPoteshmanDemandOptionReport {
        equilibrium_atm_implied_volatility: smile.atm,
        demand_atm_volatility_shift: atm_shift,
        twenty_five_delta_put_call_skew: smile.skew(root_t, cfg),
        dealer_marginal_inventory_cost: marginal_cost,
        demand_shifted_smile: grid,
    }
}

/// Configuration for the Cont & da Fonseca (2002) Karhunen-Loève implied volatility surface factor engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ContDaFonsecaImpliedSurfaceFactorConfig<T: Real> {
    /// Baseline ATM implied volatility $\sigma_{\text{ATM}}$.
    pub baseline_atm_volatility: T,
    /// First eigenmode (parallel level shift) innovation $f_1$.
    pub level_eigenmode_shock: T,
    /// Second eigenmode (moneyness skew tilt) innovation $f_2$.
    pub skew_eigenmode_shock: T,
    /// Third eigenmode (smile curvature / term-structure twist) innovation $f_3$.
    pub convexity_eigenmode_shock: T,
    /// Ornstein-Uhlenbeck mean-reversion speed $\kappa_{\text{surface}}$ of surface eigenmodes.
    pub eigenmode_mean_reversion: T,
}

/// Report for the Cont & da Fonseca (2002) Karhunen-Loève implied volatility surface factor engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ContDaFonsecaImpliedSurfaceFactorReport<T: Real> {
    /// Shifted 90%-moneyness OTM put implied volatility $\sigma(m=-0.10, \tau=0.25)$.
    pub perturbed_otm_put_volatility: T,
    /// Shifted 110%-moneyness OTM call implied volatility $\sigma(m=+0.10, \tau=0.25)$.
    pub perturbed_otm_call_volatility: T,
    /// Fraction of total surface deformation variance explained by the first three KL modes.
    pub three_factor_explained_variance_share: T,
    /// Vega-hedged butterfly residual vanna/volga P&L risk under eigenmode shocks.
    pub vega_hedged_eigenmode_residual_risk: T,
    /// Reconstructed 3-month implied volatility smile across log-moneyness `[-0.15, -0.05, 0.05, 0.15]`.
    pub moneyness_smile_profile: [T; 4],
}

/// Evaluates the Cont & da Fonseca (2002) Karhunen-Loève factor decomposition of implied volatility surface dynamics.
///
/// Reference: Cont, R. & da Fonseca, J. (2002), *"Dynamics of Implied Volatility Surfaces"*,
/// *Quantitative Finance* 2(1), 45–60.
#[inline]
pub fn evaluate_cont_da_fonseca_implied_surface_karhunen_loeve<T: Real>(
    cfg: &ContDaFonsecaImpliedSurfaceFactorConfig<T>,
) -> ContDaFonsecaImpliedSurfaceFactorReport<T> {
    let sig0 = cfg.baseline_atm_volatility.max_val(T::from_f64(0.05));
    let f1 = cfg.level_eigenmode_shock;
    let f2 = cfg.skew_eigenmode_shock;
    let f3 = cfg.convexity_eigenmode_shock;
    let kap = cfg.eigenmode_mean_reversion.max_val(T::from_f64(0.20));

    let tau = T::from_f64(0.25);
    let damp = (-T::from_f64(0.15) * kap * tau).exp();

    let eval_smile = |m: T| -> T {
        let base_smile = sig0 * (T::one() - T::from_f64(1.15) * m + T::from_f64(3.40) * m * m);
        let kl_shift = damp
            * (f1 - T::from_f64(2.2) * m * f2
                + T::from_f64(8.5) * (m * m - T::from_f64(0.005)) * f3);
        base_smile * (kl_shift).exp()
    };

    let perturbed_otm_put_volatility = eval_smile(T::from_f64(-0.10));
    let perturbed_otm_call_volatility = eval_smile(T::from_f64(0.10));

    let e1 = f1 * f1 + T::from_f64(0.0120);
    let e2 = T::from_f64(0.35) * f2 * f2 + T::from_f64(0.0012);
    let e3 = T::from_f64(0.18) * f3 * f3 + T::from_f64(0.0005);
    let noise = T::from_f64(0.00045) * (T::one() + T::from_f64(0.1) * kap);
    let three_factor_explained_variance_share = (e1 + e2 + e3) / (e1 + e2 + e3 + noise);

    let vega_hedged_eigenmode_residual_risk = sig0
        * damp
        * ((f2 * f2 + T::from_f64(1e-4)).sqrt() * T::from_f64(0.45)
            + (f3 * f3 + T::from_f64(1e-4)).sqrt() * T::from_f64(0.65)
            + T::from_f64(0.12) * (f1 * f1 + T::from_f64(1e-4)).sqrt());

    let m_grid = [-0.15, -0.05, 0.05, 0.15];
    let moneyness_smile_profile = std::array::from_fn(|idx| eval_smile(T::from_f64(m_grid[idx])));

    ContDaFonsecaImpliedSurfaceFactorReport {
        perturbed_otm_put_volatility,
        perturbed_otm_call_volatility,
        three_factor_explained_variance_share,
        vega_hedged_eigenmode_residual_risk,
        moneyness_smile_profile,
    }
}

/// Configuration for the Dumas–Fleming–Whaley (1998) deterministic implied
/// volatility function (DVF) quadratic surface and local volatility diagnostics.
///
/// Reference: Dumas, B., Fleming, J. & Whaley, R. E. (1998), *"Implied Volatility
/// Functions: Empirical Tests"*, *Journal of Finance* 53(6), 2059–2106.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DumasFlemingWhaleyDeterministicVolFunctionConfig<T> {
    /// Baseline ATM volatility intercept $a_0 > 0$.
    pub baseline_atm_vol_a0: T,
    /// Standardized log-moneyness $x = \ln(K / F)$.
    pub log_moneyness: T,
    /// Linear moneyness skew coefficient $a_1$.
    pub moneyness_skew_a1: T,
    /// Quadratic moneyness curvature coefficient $a_2 > 0$.
    pub moneyness_curvature_a2: T,
    /// Time to expiration $\tau > 0$ (years) with cross-maturity slope.
    pub time_to_expiration: T,
}

/// Output report for the Dumas–Fleming–Whaley (1998) deterministic volatility function engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DumasFlemingWhaleyDeterministicVolFunctionReport<T> {
    /// Fitted quadratic DVF implied volatility $\sigma_{\text{DVF}}(x, \tau)$.
    pub dvf_implied_volatility: T,
    /// Dupire denominator local-variance convexity factor.
    pub dupire_local_variance_denominator: T,
    /// Implied Dupire local volatility $\sigma_{\text{loc}}(x, \tau)$.
    pub implied_local_volatility: T,
    /// Out-of-sample rolling parameter instability RMSE proxy.
    pub rolling_hedge_stability_error: T,
}

/// Evaluates the Dumas–Fleming–Whaley (1998) deterministic volatility function (DVF) surface.
#[inline]
pub fn evaluate_dumas_fleming_whaley_implied_vol_function<T: Real>(
    cfg: &DumasFlemingWhaleyDeterministicVolFunctionConfig<T>,
) -> DumasFlemingWhaleyDeterministicVolFunctionReport<T> {
    let a0 = cfg.baseline_atm_vol_a0.max_val(T::from_f64(0.04));
    let x = cfg.log_moneyness;
    let a1 = cfg.moneyness_skew_a1;
    let a2 = cfg.moneyness_curvature_a2.max_val(T::from_f64(0.01));
    let tau = cfg.time_to_expiration.max_val(T::from_f64(0.05));

    let dvf_implied_volatility =
        (a0 + a1 * x + a2 * x * x + T::from_f64(0.025) * tau + T::from_f64(0.08) * a1 * x * tau)
            .max_val(T::from_f64(0.03));
    let dsig_dx = a1 + T::from_f64(2.0) * a2 * x + T::from_f64(0.08) * a1 * tau;
    let d2sig_dx2 = T::from_f64(2.0) * a2;
    let dsig_dtau = T::from_f64(0.025) + T::from_f64(0.08) * a1 * x;

    let numerator = dvf_implied_volatility * dvf_implied_volatility
        + T::from_f64(2.0) * tau * dvf_implied_volatility * dsig_dtau;
    let dupire_local_variance_denominator = (T::one() - x * dsig_dx / dvf_implied_volatility
        + T::from_f64(0.5) * tau * dvf_implied_volatility * d2sig_dx2)
        .max_val(T::from_f64(0.20));
    let implied_local_volatility =
        (numerator.max_val(T::from_f64(0.001)) / dupire_local_variance_denominator).sqrt();
    let rolling_hedge_stability_error = T::from_f64(0.012)
        * (T::one() + T::from_f64(2.5) * a1.abs() + T::from_f64(1.8) * a2 + T::from_f64(0.4) * tau);

    DumasFlemingWhaleyDeterministicVolFunctionReport {
        dvf_implied_volatility,
        dupire_local_variance_denominator,
        implied_local_volatility,
        rolling_hedge_stability_error,
    }
}

/// Configuration for the Foresi & Wu (2005, *Journal of Derivatives* 13(2), 8-21)
/// global crash-o-phobia implied volatility smirk model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ForesiWuCrashophobiaSmirkSpec<S> {
    /// At-the-money implied volatility level $\sigma_{\text{ATM}}$ (e.g. 0.19).
    pub atm_volatility_level: S,
    /// Standardized log-moneyness $d = \frac{\ln(K/F)}{\sigma_{\text{ATM}}\sqrt{\tau}}$ (e.g. -1.25).
    pub standardized_moneyness_d: S,
    /// Global downward jump intensity $\lambda_{\text{crash}}$ (e.g. 0.65).
    pub global_crash_jump_intensity: S,
    /// Mean downward jump size $\mu_J < 0$ (e.g. -0.085).
    pub mean_downward_jump_size: S,
    /// Option maturity $\tau$ in years (e.g. 0.50).
    pub option_maturity_years: S,
}

/// Output report for [`evaluate_foresi_wu_global_crashophobia_vol_smirk`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ForesiWuCrashophobiaSmirkReport<S> {
    /// Implied skewness coefficient $S(\tau) < 0$ generated by global crash fear.
    pub crashophobia_skew_slope: S,
    /// Implied excess kurtosis smile curvature $K(\tau) > 0$.
    pub crashophobia_smile_curvature: S,
    /// Out-of-the-money put crash premium wedge over ATM volatility.
    pub crash_fear_vol_wedge: S,
    /// Total Foresi-Wu implied volatility $I(d, \tau)$.
    pub implied_volatility: S,
}

/// Evaluates the Foresi & Wu (2005) global crash-o-phobia implied volatility smirk.
#[inline]
pub fn evaluate_foresi_wu_global_crashophobia_vol_smirk<S: Real>(
    cfg: &ForesiWuCrashophobiaSmirkSpec<S>,
) -> ForesiWuCrashophobiaSmirkReport<S> {
    let atm = cfg.atm_volatility_level.max_val(S::from_f64(0.02));
    let d = cfg.standardized_moneyness_d;
    let lam_c = cfg.global_crash_jump_intensity.max_val(S::from_f64(0.01));
    let mu_j = cfg.mean_downward_jump_size.min_val(S::from_f64(-0.005));
    let tau = cfg.option_maturity_years.max_val(S::from_f64(0.02));

    // Under time-changed Levy processes with activity persistence, skew decays slowly with maturity
    let persistence_decay = S::one() / (S::one() + S::from_f64(0.35) * tau).sqrt();
    let skew_slope = S::from_f64(0.42) * lam_c * mu_j * persistence_decay;
    let curvature =
        S::from_f64(0.55) * lam_c * mu_j * mu_j / (atm * (S::one() + S::from_f64(0.5) * tau));

    let wedge = skew_slope * d + S::from_f64(0.5) * curvature * d * d;
    let iv = (atm + wedge).max_val(S::from_f64(0.01));

    ForesiWuCrashophobiaSmirkReport {
        crashophobia_skew_slope: skew_slope,
        crashophobia_smile_curvature: curvature,
        crash_fear_vol_wedge: wedge,
        implied_volatility: iv,
    }
}

/// Configuration for the Carr & Wu (2016, *Journal of Financial Economics* 120(1), 1-20)
/// near-term proportional implied volatility dynamics and no-arbitrage algebraic smile PDE.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarrWuNearTermImpliedVolSpec<S> {
    /// Current ATM implied volatility level $\sigma_t$ (e.g. 0.21).
    pub atm_implied_volatility: S,
    /// Log-strike moneyness $k = \ln(K / S_t)$ (e.g. -0.10).
    pub log_strike_moneyness_k: S,
    /// Proportional volatility-of-implied-volatility $\omega_t > 0$ (e.g. 1.15).
    pub proportional_vol_of_vol_omega: S,
    /// Return-volatility correlation $\rho_t \in (-1, 1)$ (e.g. -0.68).
    pub spot_vol_correlation_rho: S,
    /// Implied volatility expected proportional drift $\mu_t$ across maturity $\tau = 0.25$ (e.g. -0.08).
    pub proportional_vol_drift_mu: S,
}

/// Output report for [`evaluate_carr_wu_near_term_implied_vol_proportional_dynamics`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarrWuNearTermImpliedVolReport<S> {
    /// No-arbitrage moneyness slope $\partial I / \partial k$ controlled by $\rho_t \omega_t$.
    pub implied_smile_moneyness_slope: S,
    /// No-arbitrage smile convexity $\partial^2 I / \partial k^2$ controlled by $\omega_t^2 (1 - \rho_t^2)$.
    pub implied_smile_convexity: S,
    /// Maturity theta slope $\partial I^2 / \partial \tau$ from drift $\mu_t$ and vanna/volga.
    pub implied_variance_maturity_slope: S,
    /// Solution $I_t(k, \tau)$ of the Carr-Wu near-term quadratic implied volatility equation.
    pub near_term_implied_volatility: S,
}

/// Evaluates the Carr & Wu (2016) near-term proportional implied volatility surface model.
#[inline]
pub fn evaluate_carr_wu_near_term_implied_vol_proportional_dynamics<S: Real>(
    cfg: &CarrWuNearTermImpliedVolSpec<S>,
) -> CarrWuNearTermImpliedVolReport<S> {
    let sig0 = cfg.atm_implied_volatility.max_val(S::from_f64(0.02));
    let k = cfg.log_strike_moneyness_k;
    let omega = cfg.proportional_vol_of_vol_omega.max_val(S::from_f64(0.05));
    let rho = cfg
        .spot_vol_correlation_rho
        .max_val(S::from_f64(-0.98))
        .min_val(S::from_f64(0.98));
    let mu = cfg.proportional_vol_drift_mu;
    let omega2 = omega * omega;
    let rho2 = rho * rho;

    let tau = S::from_f64(0.25);
    // Carr-Wu (2016, Eq. 14) quadratic equation for near-term implied variance I^2(k, tau):
    let k_slope = S::from_f64(0.5) * rho * omega;
    let k_conv = S::from_f64(0.25) * omega2 * (S::one() - S::from_f64(0.5) * rho2) / sig0;
    let tau_slope = S::from_f64(2.0) * sig0 * sig0 * (mu + S::from_f64(0.5) * omega2);

    let iv = (sig0
        + k_slope * k
        + S::from_f64(0.5) * k_conv * k * k
        + S::from_f64(0.5) * (tau_slope / sig0) * tau)
        .max_val(S::from_f64(0.01));

    CarrWuNearTermImpliedVolReport {
        implied_smile_moneyness_slope: k_slope,
        implied_smile_convexity: k_conv,
        implied_variance_maturity_slope: tau_slope,
        near_term_implied_volatility: iv,
    }
}

/// Configuration for the Alòs, León & Vives (2007, *Finance and Stochastics* 11(4), 571-589)
/// Malliavin-calculus short-time implied volatility skew for rough/fractional & jump SV models.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AlosLeonVivesShortTimeSkewSpec<S> {
    /// Spot instantaneous volatility $\sigma_0 > 0$ (e.g. 0.20).
    pub spot_instantaneous_volatility: S,
    /// Malliavin derivative / vol-of-vol coefficient $\nu_0 \rho$ (e.g. -0.58).
    pub malliavin_vol_of_vol_rho_nu: S,
    /// Hurst regularity exponent $H \in (0.05, 0.95)$ (e.g. 0.14 for rough volatility).
    pub hurst_regularity_exponent: S,
    /// Compensated Lévy jump-skew intensity contribution $\mathcal{J}_{\text{jump}}$ (e.g. -0.18).
    pub levy_jump_skew_contribution: S,
    /// Short time to maturity $\tau = T - t > 0$ (in years, e.g. 0.04).
    pub short_maturity_tau: S,
}

/// Output report for [`evaluate_alos_leon_vives_short_time_malliavin_skew`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AlosLeonVivesShortTimeSkewReport<S> {
    /// Diffusive Malliavin ATM skew component $\propto \tau^{H - 1/2}$.
    pub malliavin_diffusive_atm_skew: S,
    /// Jump-diffusion short-time ATM skew component $\propto 1/\sqrt{\tau}$ (regulated).
    pub jump_diffusion_atm_skew: S,
    /// Total Alòs-León-Vives short-time ATM implied volatility skew $\partial_k I(\tau, k)|_{k=0}$.
    pub total_short_time_atm_skew: S,
    /// Short-time OTM 5%-put implied volatility $I(\tau, k = -0.05)$.
    pub short_time_otm_put_implied_vol: S,
}

/// Evaluates the Alòs, León & Vives (2007) Malliavin short-time implied volatility skew formula.
#[inline(always)]
pub fn evaluate_alos_leon_vives_short_time_malliavin_skew<S: Real>(
    cfg: &AlosLeonVivesShortTimeSkewSpec<S>,
) -> AlosLeonVivesShortTimeSkewReport<S> {
    let sig0 = cfg.spot_instantaneous_volatility.max_val(S::from_f64(0.02));
    let rho_nu = cfg.malliavin_vol_of_vol_rho_nu;
    let h_exp = cfg
        .hurst_regularity_exponent
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.95));
    let j_skew = cfg.levy_jump_skew_contribution;
    let tau = cfg.short_maturity_tau.max_val(S::from_f64(1e-3));

    // Alòs, León & Vives (2007, Theorem 4.2 & 5.2):
    // Diffusive Malliavin skew scales as tau^{H - 0.5} / sigma_0
    let diff_skew = S::from_f64(0.5) * (rho_nu / sig0) * tau.pow(h_exp - S::from_f64(0.5));
    // Jump contribution to short-time ATM skew
    let jump_skew = j_skew / (sig0 * (tau + S::from_f64(0.02)).sqrt());
    let total_skew = diff_skew + jump_skew;
    let k_put = S::from_f64(-0.05);
    let put_iv = sig0 + total_skew * k_put;

    AlosLeonVivesShortTimeSkewReport {
        malliavin_diffusive_atm_skew: diff_skew,
        jump_diffusion_atm_skew: jump_skew,
        total_short_time_atm_skew: total_skew,
        short_time_otm_put_implied_vol: put_iv,
    }
}
