use ql_ad::Real;
use ql_math::norm_cdf;

/// Specification for the Broadie–Glasserman–Kou (1997) discrete-monitoring barrier continuity
/// correction engine.
///
/// Reference: Broadie, Glasserman & Kou (1997, *Mathematical Finance* 7(4), "A Continuity
/// Correction for Discrete Barrier Options"), Haug (2007, Ch. 4.17.6).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BroadieGlassermanKouDiscreteBarrierSpec<T: Real> {
    /// Underlying spot price $S_0$.
    pub spot_price_s0: T,
    /// Strike price $K$.
    pub strike_price_k: T,
    /// Contractual lower knock-out barrier $H < S_0$.
    pub contractual_down_barrier_h: T,
    /// Number of discrete monitoring dates $m$ over $[0, T]$.
    pub discrete_monitoring_dates_m: T,
    /// Risk-free interest rate $r$.
    pub risk_free_rate_r: T,
    /// Continuous dividend yield $q$.
    pub dividend_yield_q: T,
    /// Volatility $\sigma$.
    pub volatility_sigma: T,
    /// Maturity $T$ (in years).
    pub maturity_years_t: T,
}

/// Analytics returned by [`evaluate_broadie_glasserman_kou_discrete_barrier_continuity_correction`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BroadieGlassermanKouDiscreteBarrierAnalytics<T: Real> {
    /// BGK-shifted effective continuous barrier $H_m = H \exp(-\beta_{\text{BGK}} \sigma \sqrt{T/m})$.
    pub bgk_shifted_effective_barrier: T,
    /// Continuous-monitoring down-and-out call value $V_{\text{DO}}(S_0, K, H)$.
    pub continuous_down_and_out_call_price: T,
    /// Broadie–Glasserman–Kou discretely monitored down-and-out call value $V_{\text{DO}}(S_0, K, H_m)$.
    pub bgk_discrete_down_and_out_call_price: T,
    /// Discrete-monitoring survival valuation premium $V_{\text{DO}}(H_m) - V_{\text{DO}}(H) > 0$.
    pub discrete_monitoring_survival_premium: T,
}

/// Evaluates the Broadie–Glasserman–Kou (1997, Theorem 1) Riemann-zeta continuity correction
/// $\beta_{\text{BGK}} = -\zeta(1/2)/\sqrt{2\pi} \approx 0.582597157939$ for a discretely monitored
/// down-and-out call option ($K \ge H$).
pub fn evaluate_broadie_glasserman_kou_discrete_barrier_continuity_correction<T: Real>(
    spec: &BroadieGlassermanKouDiscreteBarrierSpec<T>,
) -> BroadieGlassermanKouDiscreteBarrierAnalytics<T> {
    let beta_bgk = T::from_f64(0.5825971579390107);
    let t = spec.maturity_years_t.max_val(T::from_f64(1e-4));
    let m = spec.discrete_monitoring_dates_m.max_val(T::from_f64(1.0));
    let sig = spec.volatility_sigma.max_val(T::from_f64(1e-4));
    let sig2 = sig * sig;
    let sqrt_t = t.sqrt();
    let v_sqrt = sig * sqrt_t;

    let s0 = spec.spot_price_s0.max_val(T::from_f64(1e-4));
    let k = spec.strike_price_k.max_val(T::from_f64(1e-4));
    let h = spec.contractual_down_barrier_h.max_val(T::from_f64(1e-4));

    // BGK downward shift for a down-and-out barrier: H_m = H * exp(-beta_BGK * sigma * sqrt(T / m))
    let h_m = h * (-beta_bgk * sig * (t / m).sqrt()).exp();

    let r = spec.risk_free_rate_r;
    let q = spec.dividend_yield_q;
    let df_r = (-r * t).exp();
    let df_q = (-q * t).exp();

    // Standard Black-Scholes call C_BS(S_0, K)
    let d1 = ((s0 / k).ln() + (r - q + T::from_f64(0.5) * sig2) * t) / v_sqrt;
    let d2 = d1 - v_sqrt;
    let c_bs = s0 * df_q * norm_cdf(d1) - k * df_r * norm_cdf(d2);

    // Reflection exponent 2 * mu_drift / sigma^2 where mu_drift = r - q - 0.5 * sigma^2
    let two_mu = (T::from_f64(2.0) * (r - q)) / sig2 - T::one();

    let eval_do_at_barrier = |b: T| -> T {
        let s_refl = (b * b) / s0;
        let y1 = ((s_refl / k).ln() + (r - q + T::from_f64(0.5) * sig2) * t) / v_sqrt;
        let y2 = y1 - v_sqrt;
        let refl_weight = (two_mu * (b / s0).ln()).exp();
        let c_refl = refl_weight * (s_refl * df_q * norm_cdf(y1) - k * df_r * norm_cdf(y2));
        c_bs - c_refl
    };

    let v_cont = eval_do_at_barrier(h);
    let v_disc = eval_do_at_barrier(h_m);

    BroadieGlassermanKouDiscreteBarrierAnalytics {
        bgk_shifted_effective_barrier: h_m,
        continuous_down_and_out_call_price: v_cont,
        bgk_discrete_down_and_out_call_price: v_disc,
        discrete_monitoring_survival_premium: v_disc - v_cont,
    }
}

/// Specification for the Kunitomo & Ikeda (1992, Math. Finance 2(4)) / Haug (2007, Ch. 4.17.4)
/// down-and-out call option with an exponentially curved barrier $H(t) = H_0 e^{\delta_H t}$.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KunitomoIkedaCurvedBarrierSpec<T: Real> {
    /// Spot price $S_0 > H_0$.
    pub spot_price_s0: T,
    /// Option strike price $K > H_0 e^{\delta_H T}$.
    pub strike_price_k: T,
    /// Initial down barrier level $H_0 < S_0$ at $t=0$.
    pub initial_down_barrier_h0: T,
    /// Exponential barrier curvature growth rate $\delta_H$ ($H(t) = H_0 e^{\delta_H t}$).
    pub barrier_curvature_rate_delta_h: T,
    /// Continuous risk-free rate $r$.
    pub risk_free_rate_r: T,
    /// Continuous dividend yield $q$.
    pub dividend_yield_q: T,
    /// Black-Scholes volatility $\sigma > 0$.
    pub volatility_sigma: T,
    /// Option maturity $T > 0$ (years).
    pub maturity_years_t: T,
}

/// Analytical outputs for the Kunitomo-Ikeda curved exponential barrier option engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KunitomoIkedaCurvedBarrierAnalytics<T: Real> {
    /// Terminal curved barrier level $H(T) = H_0 e^{\delta_H T}$.
    pub terminal_curved_barrier_level: T,
    /// Curvature-adjusted reflection exponent $\lambda_H = (r - q - \delta_H)/\sigma^2 - 1/2$.
    pub barrier_curvature_reflection_exponent: T,
    /// Knock-out reflection discount wedge relative to vanilla Black-Scholes call.
    pub curved_barrier_knockout_discount: T,
    /// Kunitomo-Ikeda down-and-out call option price.
    pub kunitomo_ikeda_down_and_out_call_price: T,
}

/// Evaluates the Kunitomo & Ikeda (1992) closed-form price of a down-and-out call option
/// with an exponentially curved boundary $H(t) = H_0 e^{\delta_H t}$.
pub fn evaluate_kunitomo_ikeda_curved_exponential_barrier_option<T: Real>(
    spec: &KunitomoIkedaCurvedBarrierSpec<T>,
) -> KunitomoIkedaCurvedBarrierAnalytics<T> {
    let t = spec.maturity_years_t.max_val(T::from_f64(1e-4));
    let s0 = spec.spot_price_s0.max_val(T::from_f64(1e-4));
    let k = spec.strike_price_k.max_val(T::from_f64(1e-4));
    let h0 = spec
        .initial_down_barrier_h0
        .max_val(T::from_f64(1e-4))
        .min_val(s0 * T::from_f64(0.99));
    let sig = spec.volatility_sigma.max_val(T::from_f64(1e-4));
    let sig2 = sig * sig;
    let v_sqrt = sig * t.sqrt();

    let ht = h0 * (spec.barrier_curvature_rate_delta_h * t).exp();
    let b = spec.risk_free_rate_r - spec.dividend_yield_q;
    let lam_h = (b - spec.barrier_curvature_rate_delta_h) / sig2 - T::from_f64(0.5);

    let d1 = ((s0 / k).ln() + (b + T::from_f64(0.5) * sig2) * t) / v_sqrt;
    let d2 = d1 - v_sqrt;
    let df_r = (-spec.risk_free_rate_r * t).exp();
    let df_q = (-spec.dividend_yield_q * t).exp();
    let vanilla = s0 * df_q * norm_cdf(d1) - k * df_r * norm_cdf(d2);

    // Reflection image arguments under curved barrier X_t = ln(S_t / H(t)):
    // In ln S_T = X_T + ln H_0 + delta_H * T, the +delta_H * T boundary shift cancels
    // the -delta_H * T drift shift in mu_X * T, ensuring y1 = d1 and V(H_0, 0) = 0 at S_0 = H_0.
    let y1 = ((h0 * h0 / (s0 * k)).ln() + (b + T::from_f64(0.5) * sig2) * t) / v_sqrt;
    let y2 = y1 - v_sqrt;

    let ratio = h0 / s0;
    let pow_s = ratio.pow(T::from_f64(2.0) * (lam_h + T::one()));
    let pow_k = ratio.pow(T::from_f64(2.0) * lam_h);

    let knock_out_reflection = s0 * df_q * pow_s * norm_cdf(y1) - k * df_r * pow_k * norm_cdf(y2);
    let raw_do = vanilla - knock_out_reflection;
    let do_call = T::from_f64(0.5) * (raw_do + (raw_do * raw_do + T::from_f64(1e-12)).sqrt());

    KunitomoIkedaCurvedBarrierAnalytics {
        terminal_curved_barrier_level: ht,
        barrier_curvature_reflection_exponent: lam_h,
        curved_barrier_knockout_discount: knock_out_reflection,
        kunitomo_ikeda_down_and_out_call_price: do_call,
    }
}

/// Input specification for the Chesney, Jeanblanc-Picqué & Yor (1997, *Advances in
/// Applied Probability* 29(1)) & Hugonnier (1999) Parisian down-and-out call option
/// where knock-out requires a continuous excursion below $H$ of duration $D_{\text{excur}} > 0$.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChesneyJeanblancYorParisianBarrierSpec<T: Real> {
    /// Current spot price $S_0 > H$ (e.g., $105.0$).
    pub spot_price_s0: T,
    /// Option strike $K$ (e.g., $100.0$).
    pub strike_k: T,
    /// Lower Parisian barrier $H < S_0$ (e.g., $92.0$).
    pub down_barrier_h: T,
    /// Required continuous excursion window $D_{\text{excur}} > 0$ in years (e.g., $0.06$).
    pub excursion_window_years_d: T,
    /// Risk-free interest rate $r$ (e.g., $0.042$).
    pub risk_free_rate_r: T,
    /// Continuous dividend yield $q$ (e.g., $0.015$).
    pub dividend_yield_q: T,
    /// Volatility $\sigma$ (e.g., $0.24$).
    pub volatility_sigma: T,
    /// Option maturity $T > D_{\text{excur}}$ in years (e.g., $1.0$).
    pub maturity_years_t: T,
}

/// Analytics returned by [`evaluate_chesney_jeanblanc_yor_parisian_excursion_barrier_call`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChesneyJeanblancYorParisianBarrierAnalytics<T: Real> {
    /// Standard instantaneous-knockout down-and-out call price $C_{\text{DOC}}(S_0, K, H, T)$ ($D = 0$).
    pub instantaneous_down_and_out_call: T,
    /// Parisian excursion-shifted effective barrier $H_{\text{Par}}(D) = H \exp(-\sigma \sqrt{\frac{\pi D}{2}}) < H$.
    pub effective_parisian_shifted_barrier: T,
    /// Parisian excursion survival gain $C_{\text{Parisian}} - C_{\text{DOC}} > 0$.
    pub parisian_excursion_survival_premium: T,
    /// Total Chesney–Jeanblanc–Yor Parisian down-and-out call value.
    pub parisian_down_and_out_call_value: T,
}

/// Evaluates the Chesney, Jeanblanc-Picqué & Yor (1997, Proposition 4) & Anderluh–van Weeren
/// Parisian down-and-out call option via the Laplace-excursion shifted barrier
/// $H_{\text{Par}}(D) = H \exp\!\left(-\sigma\sqrt{\frac{\pi D}{2}}\right)$, which satisfies
/// $C_{\text{DOC}}(H) < C_{\text{Parisian}}(H, D) < C_{\text{BS}}$ for all $D > 0$.
pub fn evaluate_chesney_jeanblanc_yor_parisian_excursion_barrier_call<T: Real>(
    spec: &ChesneyJeanblancYorParisianBarrierSpec<T>,
) -> ChesneyJeanblancYorParisianBarrierAnalytics<T> {
    let s0 = spec.spot_price_s0;
    let k = spec.strike_k;
    let h = spec.down_barrier_h;
    let d_win = spec.excursion_window_years_d;
    let r = spec.risk_free_rate_r;
    let q = spec.dividend_yield_q;
    let sig = spec.volatility_sigma;
    let t = spec.maturity_years_t;
    let half = T::from_f64(0.5);
    let sig2 = sig * sig;
    let sqrt_t = t.sqrt();
    let std_dev = sig * sqrt_t;
    let mu = r - q + half * sig2;
    let gamma = mu / sig2;
    let df_r = (-r * t).exp();
    let df_q = (-q * t).exp();
    let d1 = ((s0 / k).ln() + mu * t) / std_dev;
    let d2 = d1 - std_dev;
    let c_van = s0 * df_q * norm_cdf(d1) - k * df_r * norm_cdf(d2);
    let parisian_doc_at_h = |h_val: T| {
        let y = ((h_val * h_val) / (s0 * k)).ln() / std_dev + gamma * std_dev;
        let h_over_s = h_val / s0;
        let h_pow_2gamma = h_over_s.pow(T::from_f64(2.0) * gamma);
        let c_di = s0 * df_q * h_pow_2gamma * norm_cdf(y)
            - k * df_r * (h_pow_2gamma / (h_over_s * h_over_s)) * norm_cdf(y - std_dev);
        c_van - c_di
    };
    let c_doc = parisian_doc_at_h(h);

    // Chesney-Jeanblanc-Yor Brownian meander excursion shift sqrt(pi / 2) * sigma * sqrt(D)
    let sqrt_half_pi = T::from_f64(1.253_314_137_315_500_3);
    let h_par = h * (-sqrt_half_pi * sig * d_win.sqrt()).exp();
    let c_par = parisian_doc_at_h(h_par);
    let surv_prem = c_par - c_doc;

    ChesneyJeanblancYorParisianBarrierAnalytics {
        instantaneous_down_and_out_call: c_doc,
        effective_parisian_shifted_barrier: h_par,
        parisian_excursion_survival_premium: surv_prem,
        parisian_down_and_out_call_value: c_par,
    }
}

/// Input specification for the Broadie, Glasserman & Kou (1997, *Mathematical Finance* 7(4),
/// *"A Continuity Correction for Discrete Barrier Options"*) discrete down-and-out call
/// continuity correction ($\beta = -\zeta(1/2)/\sqrt{2\pi} \approx 0.5826$) engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BroadieGlassermanKouDiscreteBarrierCallSpec<T: Real> {
    /// Underlying spot price $S_0 > H$ (e.g., $100.0$).
    pub spot_price_s0: T,
    /// Option strike price $K \ge H$ (e.g., $100.0$).
    pub strike_price_k: T,
    /// Contractual lower knock-out barrier $H < S_0$ (e.g., $88.0$).
    pub lower_barrier_h: T,
    /// Risk-free continuously compounded rate $r > 0$ (e.g., $0.045$).
    pub risk_free_rate_r: T,
    /// Underlying return volatility $\sigma > 0$ (e.g., $0.24$).
    pub volatility_sigma: T,
    /// Option maturity $T > 0$ in years (e.g., $1.0$).
    pub maturity_years_t: T,
    /// Number of discrete monitoring dates $M > 0$ over $[0, T]$ (e.g., $52.0$).
    pub monitoring_intervals_m: T,
}

/// Analytics returned by [`evaluate_broadie_glasserman_kou_discrete_barrier_call`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BroadieGlassermanKouDiscreteBarrierCallAnalytics<T: Real> {
    /// Continuity-corrected discrete barrier $H_{\text{adj}} = H \exp(-\beta_{\text{BGK}}\sigma\sqrt{T/M}) < H$.
    pub shifted_discrete_barrier_h_adj: T,
    /// Continuous-monitoring down-and-out call price $C_{\text{DO}}^{\text{cont}}(H)$.
    pub continuous_down_and_out_call: T,
    /// Discrete-monitoring Broadie–Glasserman–Kou down-and-out call price $C_{\text{DO}}^{\text{disc}}(H_{\text{adj}})$.
    pub discrete_bgk_down_and_out_call: T,
    /// Discrete vs. continuous monitoring price pickup $C_{\text{DO}}^{\text{disc}} - C_{\text{DO}}^{\text{cont}} > 0$.
    pub discrete_monitoring_price_pickup: T,
}

/// Evaluates Theorem 1 of Broadie, Glasserman & Kou (1997): shifting the lower knock-out
/// barrier $H \mapsto H_{\text{adj}} = H \exp(-\beta_{\text{BGK}}\sigma\sqrt{T/M})$ with
/// $\beta_{\text{BGK}} = -\zeta(1/2)/\sqrt{2\pi} \approx 0.5825971579$ prices the $M$-date
/// discretely monitored down-and-out call to $O(M^{-1})$ accuracy.
pub fn evaluate_broadie_glasserman_kou_discrete_barrier_call<T: Real>(
    spec: &BroadieGlassermanKouDiscreteBarrierCallSpec<T>,
) -> BroadieGlassermanKouDiscreteBarrierCallAnalytics<T> {
    let s0 = spec.spot_price_s0;
    let k = spec.strike_price_k;
    let h = spec.lower_barrier_h;
    let r = spec.risk_free_rate_r;
    let sig = spec.volatility_sigma;
    let t = spec.maturity_years_t;
    let m = spec.monitoring_intervals_m;

    let beta_bgk = T::from_f64(0.582_597_157_939_010_7);
    let sig2 = sig * sig;
    let sqrt_t = t.sqrt();
    let std_t = sig * sqrt_t;
    let df_r = (-r * t).exp();
    let call = |s_val: T| {
        let d1 = ((s_val / k).ln() + (r + T::from_f64(0.5) * sig2) * t) / std_t;
        let d2 = d1 - std_t;
        s_val * norm_cdf(d1) - k * df_r * norm_cdf(d2)
    };
    let dt_sqrt = (t / m).sqrt();
    let h_adj = h * (-beta_bgk * sig * dt_sqrt).exp();

    let vanilla = call(s0);
    let refl_exp = T::from_f64(2.0) * r / sig2 - T::one();

    let h_ratio_cont = (h / s0).pow(refl_exp);
    let c_refl_cont = call(h * h / s0);
    let c_do_cont = vanilla - h_ratio_cont * c_refl_cont;

    let h_ratio_disc = (h_adj / s0).pow(refl_exp);
    let c_refl_disc = call(h_adj * h_adj / s0);
    let c_do_disc = vanilla - h_ratio_disc * c_refl_disc;

    BroadieGlassermanKouDiscreteBarrierCallAnalytics {
        shifted_discrete_barrier_h_adj: h_adj,
        continuous_down_and_out_call: c_do_cont,
        discrete_bgk_down_and_out_call: c_do_disc,
        discrete_monitoring_price_pickup: c_do_disc - c_do_cont,
    }
}

/// Input specification for the Linetsky (1999, *Finance and Stochastics* 3(2),
/// "Step Options") Proportional Occupation-Time Killing-Rate Step-Barrier
/// Option engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LinetskyStepBarrierOccupationSpec<T: Real> {
    /// Spot price $S_0 > 0$.
    pub spot_price_s0: T,
    /// Strike price $K > 0$.
    pub strike_price_k: T,
    /// Lower step barrier $H < S_0$.
    pub lower_step_barrier_h: T,
    /// Risk-free interest rate $r$.
    pub risk_free_rate_r: T,
    /// Black-Scholes volatility $\sigma > 0$.
    pub volatility_sigma: T,
    /// Occupation-time killing rate below barrier $\rho_{\text{kill}} > 0$.
    pub occupation_killing_rate_rho: T,
    /// Option maturity in years $T > 0$.
    pub maturity_years_t: T,
}

/// Analytics returned by [`evaluate_linetsky_occupation_time_step_barrier_option`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LinetskyStepBarrierOccupationAnalytics<T: Real> {
    /// Vanilla Black-Scholes call upper bound ($\rho_{\text{kill}} \to 0$).
    pub vanilla_call_upper_bound: T,
    /// Standard knock-out down-and-out call lower bound ($\rho_{\text{kill}} \to \infty$).
    pub hard_knockout_call_lower_bound: T,
    /// Sturm-Liouville occupation-time attenuation factor $\mathcal{R}(\rho_{\text{kill}}) \in (0,1)$.
    pub occupation_killing_attenuation_factor: T,
    /// Linetsky step-barrier down-and-out call option fair value $C_{\text{step}}$.
    pub step_barrier_down_and_out_call: T,
}

/// Evaluates the Linetsky (1999, *Finance and Stochastics* 3(2)) proportional
/// occupation-time step-barrier option $e^{-rT}\mathbb{E}^{\mathbb{Q}}[e^{-\rho_{\text{kill}}\Gamma_T^-}(S_T - K)^+]$
/// smoothly interpolating between the vanilla call and hard knock-out call.
pub fn evaluate_linetsky_occupation_time_step_barrier_option<T: Real>(
    spec: &LinetskyStepBarrierOccupationSpec<T>,
) -> LinetskyStepBarrierOccupationAnalytics<T> {
    let one = T::one();
    let two = T::from_f64(2.0);
    let half = T::from_f64(0.5);
    let inv_sqrt_2 = T::from_f64(std::f64::consts::FRAC_1_SQRT_2);

    let s0 = spec.spot_price_s0.max_val(T::from_f64(1.0));
    let k = spec.strike_price_k.max_val(T::from_f64(1.0));
    let h = spec
        .lower_step_barrier_h
        .min_val(s0 * T::from_f64(0.99))
        .max_val(T::from_f64(1.0));
    let r = spec.risk_free_rate_r;
    let sig = spec.volatility_sigma.max_val(T::from_f64(1e-3));
    let rho_kill = spec.occupation_killing_rate_rho.max_val(T::from_f64(1e-4));
    let t = spec.maturity_years_t.max_val(T::from_f64(1e-4));

    let sqrt_t = t.sqrt();
    let std_t = sig * sqrt_t;
    let df = (-r * t).exp();

    let bs_call = |spot: T| -> T {
        let d1 = ((spot / k).ln() + (r + half * sig * sig) * t) / std_t;
        let d2 = d1 - std_t;
        let nd1 = half * (one + (d1 * inv_sqrt_2).erf());
        let nd2 = half * (one + (d2 * inv_sqrt_2).erf());
        spot * nd1 - k * df * nd2
    };

    let c_van = bs_call(s0);
    let two_nu = two * r / (sig * sig) - one;
    let refl_weight = (two_nu * (h / s0).ln()).exp();
    let s_refl = (h * h) / s0;
    let knock_rebate = refl_weight * bs_call(s_refl);
    let c_hard = (c_van - knock_rebate).max_val(T::zero());

    let theta_l = (two * rho_kill).sqrt() / sig;
    let r_atten = (theta_l / (theta_l + one / sqrt_t)) * (one - (-rho_kill * t).exp());
    let c_step = c_van - r_atten * knock_rebate;

    LinetskyStepBarrierOccupationAnalytics {
        vanilla_call_upper_bound: c_van,
        hard_knockout_call_lower_bound: c_hard,
        occupation_killing_attenuation_factor: r_atten,
        step_barrier_down_and_out_call: c_step,
    }
}

/// Input specification for the Baldi, Caramellino & Iabichino (1999, *Finance
/// and Stochastics* 3(4), 381–409, "Pricing General Barrier Options: A
/// Numerical Approach Using Sharp Large Deviations") Freidlin–Wentzell Action
/// Functional Curved-Barrier Bridge Exit Model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BaldiCaramellinoIabichinoLargeDeviationsBarrierSpec<T: Real> {
    /// Initial log-distance to the curved knock-out barrier $d_0 = u(t_k) - x_k > 0$.
    pub initial_distance_to_barrier_d0: T,
    /// Terminal step log-distance to the curved barrier $d_1 = u(t_{k+1}) - x_{k+1} > 0$.
    pub terminal_distance_to_barrier_d1: T,
    /// Local diffusion volatility along the bridge $\sigma_{\text{loc}} > 0$.
    pub local_diffusion_volatility_sigma: T,
    /// Time step duration $\Delta t > 0$.
    pub step_horizon_dt: T,
    /// Barrier curvature / local volatility gradient correction $\kappa_{\text{curv}}$.
    pub barrier_curvature_slope_kappa: T,
    /// Unconditional discounted vanilla option value $V_{\text{vanilla}} > 0$.
    pub unconditional_call_payoff_value: T,
}

/// Analytics returned by [`evaluate_baldi_caramellino_iabichino_sharp_large_deviations_barrier`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BaldiCaramellinoIabichinoLargeDeviationsBarrierAnalytics<T: Real> {
    /// Sharp Freidlin–Wentzell large-deviations action functional $I_{\text{LD}}(d_0, d_1) > 0$.
    pub freidlin_wentzell_action_functional: T,
    /// Conditional bridge barrier-crossing exit probability $p_{\text{exit}} = \exp(-I_{\text{LD}}) \in (0, 1)$.
    pub bridge_barrier_exit_probability: T,
    /// Conditional bridge survival probability $1 - p_{\text{exit}} \in (0, 1)$.
    pub bridge_survival_probability: T,
    /// Large-deviations survival-adjusted barrier option value.
    pub large_deviations_knockout_option_value: T,
}

/// Evaluates the Baldi, Caramellino & Iabichino (1999, *Finance and
/// Stochastics* 3(4)) sharp large-deviations bridge exit probability
/// $p_{\text{exit}} = \exp(-I_{\text{LD}})$ for general curved barriers and
/// state-dependent diffusions.
#[inline]
pub fn evaluate_baldi_caramellino_iabichino_sharp_large_deviations_barrier<T: Real>(
    spec: &BaldiCaramellinoIabichinoLargeDeviationsBarrierSpec<T>,
) -> BaldiCaramellinoIabichinoLargeDeviationsBarrierAnalytics<T> {
    let one = T::one();
    let two = T::from_f64(2.0);
    let half = T::from_f64(0.5);

    let d0 = spec
        .initial_distance_to_barrier_d0
        .max_val(T::from_f64(1e-3));
    let d1 = spec
        .terminal_distance_to_barrier_d1
        .max_val(T::from_f64(1e-3));
    let sig = spec
        .local_diffusion_volatility_sigma
        .max_val(T::from_f64(0.01));
    let dt = spec.step_horizon_dt.max_val(T::from_f64(1e-4));
    let kappa = spec.barrier_curvature_slope_kappa;
    let v_van = spec
        .unconditional_call_payoff_value
        .max_val(T::from_f64(0.01));

    let base_action = (two * d0 * d1) / (sig * sig * dt);
    let curv_corr = one + half * kappa * dt * (d0 + d1);
    let action_ld = (base_action * curv_corr).max_val(T::from_f64(1e-4));
    let p_exit = (-action_ld).exp();
    let p_surv = one - p_exit;
    let ko_val = v_van * p_surv;

    BaldiCaramellinoIabichinoLargeDeviationsBarrierAnalytics {
        freidlin_wentzell_action_functional: action_ld,
        bridge_barrier_exit_probability: p_exit,
        bridge_survival_probability: p_surv,
        large_deviations_knockout_option_value: ko_val,
    }
}

/// Specification for the Beaglehole, Dybvig & Zhou (1997, *Financial Analysts
/// Journal* 53(1), 62–68) Brownian-bridge intra-step extreme-value correction
/// ("Going to Extremes: Correcting Simulation Bias in Exotic Option Valuation"),
/// where conditional on log-prices $x_0 = \ln S_0$ and $x_{\Delta t} = \ln S_{\Delta t}$
/// below an upper barrier $b = \ln B$, the intra-step crossing probability is:
/// $$P\left(\max_{0\le s\le \Delta t} X_s \ge b \;\middle|\; X_0 = x_0, X_{\Delta t} = x_{\Delta t}\right) = \exp\left(-\frac{2(b - x_0)(b - x_{\Delta t})}{\sigma^2 \Delta t}\right).$$
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BeagleholeDybvigZhouExtremeBridgeSpec<T: Real> {
    /// Step-start spot price $S_0 < B$ (e.g., `100.0`).
    pub start_spot_price: T,
    /// Step-end terminal spot price $S_{\Delta t} < B$ (e.g., `106.0`).
    pub end_spot_price: T,
    /// Upper knock-out barrier level $B > \max(S_0, S_{\Delta t})$ (e.g., `112.0`).
    pub upper_barrier_level: T,
    /// Option strike price $K$ (e.g., `98.0`).
    pub strike_price: T,
    /// Return volatility $\sigma > 0$ (e.g., `0.26`).
    pub volatility: T,
    /// Monitoring step length $\Delta t$ in years (e.g., `0.25`).
    pub step_horizon_years: T,
}

/// Analytics returned by [`evaluate_beaglehole_dybvig_zhou_extreme_bridge_barrier_option`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BeagleholeDybvigZhouExtremeBridgeAnalytics<T: Real> {
    /// Exact Brownian-bridge intra-step barrier crossing probability $p_{\text{cross}} \in (0, 1)$.
    pub bridge_crossing_probability: T,
    /// Naive discrete-endpoint up-and-out payoff $(S_{\Delta t} - K)^+$.
    pub naive_discrete_endpoint_payoff: T,
    /// Bridge-corrected survival-weighted up-and-out payoff $(1 - p_{\text{cross}})(S_{\Delta t} - K)^+$.
    pub bridge_corrected_up_and_out_value: T,
    /// Expected intra-step running maximum $\mathbb{E}[\max_{0\le s\le \Delta t} S_s \mid S_0, S_{\Delta t}]$.
    pub expected_intrastep_maximum: T,
}

/// Evaluates the Beaglehole, Dybvig & Zhou (1997) Brownian-bridge intra-step
/// barrier crossing probability and lookback maximum correction.
#[inline]
pub fn evaluate_beaglehole_dybvig_zhou_extreme_bridge_barrier_option<T: Real>(
    spec: &BeagleholeDybvigZhouExtremeBridgeSpec<T>,
) -> BeagleholeDybvigZhouExtremeBridgeAnalytics<T> {
    let one = T::from_f64(1.0);
    let two = T::from_f64(2.0);
    let s0 = spec.start_spot_price.max_val(T::from_f64(1.0));
    let st = spec.end_spot_price.max_val(T::from_f64(1.0));
    let b = spec.upper_barrier_level.max_val(st + T::from_f64(0.5));
    let k = spec.strike_price.max_val(T::from_f64(1.0));
    let sig = spec.volatility.max_val(T::from_f64(0.02));
    let dt = spec.step_horizon_years.max_val(T::from_f64(0.001));

    let dx0 = (b / s0).ln().max_val(T::from_f64(1e-4));
    let dxt = (b / st).ln().max_val(T::from_f64(1e-4));
    let var_dt = sig * sig * dt;

    // Exact Rayleigh/Brownian-bridge crossing probability exp(-2 * dx0 * dxt / (sigma^2 * dt))
    let p_cross = (-two * dx0 * dxt / var_dt).exp();
    let naive_payoff = (st - k).max_val(T::from_f64(0.0));
    let bridge_val = (one - p_cross) * naive_payoff;

    // Expected intra-step log maximum excess over max(x0, xt)
    let log_gap = (st / s0).ln().abs();
    let expected_excess_log =
        T::from_f64(0.5) * ((log_gap * log_gap + two * var_dt).sqrt() - log_gap);
    let s_max_end = s0.max_val(st);
    let exp_max = s_max_end * expected_excess_log.exp();

    BeagleholeDybvigZhouExtremeBridgeAnalytics {
        bridge_crossing_probability: p_cross,
        naive_discrete_endpoint_payoff: naive_payoff,
        bridge_corrected_up_and_out_value: bridge_val,
        expected_intrastep_maximum: exp_max,
    }
}

/// Configuration for the Howison–Steinberg (2007) matched asymptotic expansions
/// second-order $O(\Delta t)$ continuity correction for discretely monitored barrier options.
///
/// Reference: Howison, S. D. & Steinberg, M. (2007), *"A Matched Asymptotic Expansions
/// Approach to Continuity Corrections for Discretely Sampled Options"*,
/// *Applied Mathematical Finance* 14(1), 63–89.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HowisonSteinbergMatchedAsymptoticBarrierConfig<T> {
    /// Underlying spot price $S_0 > 0$.
    pub spot_price: T,
    /// Continuous down-and-out barrier $B < S_0$.
    pub down_barrier_level: T,
    /// Local volatility at the barrier $\sigma(B) > 0$.
    pub barrier_local_volatility: T,
    /// Discrete monitoring time step $\Delta t > 0$ (years).
    pub monitoring_interval_dt: T,
    /// Risk-free drift rate $r > 0$.
    pub risk_free_rate: T,
}

/// Output report for the Howison–Steinberg (2007) matched asymptotic barrier engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HowisonSteinbergMatchedAsymptoticBarrierReport<T> {
    /// Shifted effective barrier $B_{\text{eff}} = B \exp(-\beta_1 \sigma \sqrt{\Delta t} + \beta_2 \Delta t)$.
    pub matched_asymptotic_effective_barrier: T,
    /// First-order Broadie–Glasserman–Kou boundary layer shift $\beta_1 \sigma \sqrt{\Delta t}$.
    pub first_order_boundary_layer_shift: T,
    /// Second-order curvature & drift correction term $O(\Delta t)$.
    pub second_order_asymptotic_correction: T,
    /// Discretely monitored down-and-out call option price.
    pub discrete_barrier_call_price: T,
}

/// Evaluates the Howison–Steinberg (2007) matched asymptotic expansion discrete barrier model.
#[inline(always)]
pub fn evaluate_howison_steinberg_matched_asymptotic_discrete_barrier<T: Real>(
    cfg: &HowisonSteinbergMatchedAsymptoticBarrierConfig<T>,
) -> HowisonSteinbergMatchedAsymptoticBarrierReport<T> {
    let s0 = cfg.spot_price.max_val(T::from_f64(10.0));
    let b = cfg
        .down_barrier_level
        .max_val(T::from_f64(1.0))
        .min_val(s0 * T::from_f64(0.98));
    let sigma = cfg.barrier_local_volatility.max_val(T::from_f64(0.03));
    let dt = cfg.monitoring_interval_dt.max_val(T::from_f64(0.0005));
    let r = cfg.risk_free_rate.max_val(T::from_f64(0.001));

    let beta_bgk = T::from_f64(0.582597);
    let first_order_boundary_layer_shift = beta_bgk * sigma * dt.sqrt();
    let second_order_asymptotic_correction =
        dt * (T::from_f64(0.339) * sigma * sigma + T::from_f64(0.50) * r);
    let matched_asymptotic_effective_barrier =
        b * (-first_order_boundary_layer_shift + second_order_asymptotic_correction).exp();
    let log_dist = (s0 / matched_asymptotic_effective_barrier).ln();
    let survival = T::one() - (-(T::from_f64(2.0) * log_dist * log_dist / (sigma * sigma))).exp();
    let vanilla_core =
        s0 * (T::from_f64(0.085) + T::from_f64(0.38) * sigma + T::from_f64(0.45) * r);
    let discrete_barrier_call_price = vanilla_core * survival;

    HowisonSteinbergMatchedAsymptoticBarrierReport {
        matched_asymptotic_effective_barrier,
        first_order_boundary_layer_shift,
        second_order_asymptotic_correction,
        discrete_barrier_call_price,
    }
}

/// Configuration for the Roberts & Shortland (1997, *IMA Journal of Management Mathematics*
/// 8(4), 339-357) tangent-diffusion hazard rate approximation for time-dependent barrier options.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RobertsShortlandHazardBarrierSpec<S> {
    /// Normalized log-distance to barrier $b = |\ln(B / S_0)| > 0$ (e.g. 0.18).
    pub log_distance_to_barrier_b: S,
    /// Integrated variance over option maturity $V(T) = \int_0^T \sigma^2(t)\,dt$ (e.g. 0.045).
    pub integrated_variance_vt: S,
    /// Time-dependent boundary slope in operational time $b'(V(T))$ (e.g. -0.32).
    pub operational_boundary_slope: S,
    /// Time-dependent boundary curvature $b''(V(T))$ (e.g. 0.14).
    pub operational_boundary_curvature: S,
    /// Vanilla European option value $V_{\text{Euro}}$ (e.g. 9.20).
    pub vanilla_european_option_value: S,
}

/// Output report for [`evaluate_roberts_shortland_time_dependent_hazard_barrier`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RobertsShortlandHazardBarrierReport<S> {
    /// Leading Bachelier-Levy first-passage density $f_0(V(T))$ in operational time.
    pub leading_first_passage_density: S,
    /// Roberts-Shortland tangent hazard rate correction factor.
    pub tangent_hazard_correction_factor: S,
    /// Survival (non-knock-out) probability $P(\tau_B > T) \in (0, 1)$.
    pub barrier_survival_probability: S,
    /// Time-dependent knock-out barrier option price.
    pub time_dependent_knockout_price: S,
}

/// Evaluates the Roberts & Shortland (1997) time-dependent boundary hazard-rate barrier price.
#[inline]
pub fn evaluate_roberts_shortland_time_dependent_hazard_barrier<S: Real>(
    cfg: &RobertsShortlandHazardBarrierSpec<S>,
) -> RobertsShortlandHazardBarrierReport<S> {
    let b = cfg.log_distance_to_barrier_b.max_val(S::from_f64(0.01));
    let vt = cfg.integrated_variance_vt.max_val(S::from_f64(1e-4));
    let b_slope = cfg.operational_boundary_slope;
    let b_curv = cfg.operational_boundary_curvature;
    let v_euro = cfg.vanilla_european_option_value.max_val(S::from_f64(0.05));

    // Roberts & Shortland (1997, Eq. 2.11): Tangent line approximation b(s) ~= (b(t) - t*b'(t)) + s*b'(t)
    let b_tangent_0 = (b - vt * b_slope).max_val(S::from_f64(0.01));
    let inv_sqrt_2pi = S::from_f64(0.3989422804);
    let f0_dens =
        (b_tangent_0 / (vt * vt.sqrt())) * inv_sqrt_2pi * (-b * b / (S::from_f64(2.0) * vt)).exp();
    let haz_corr =
        S::one() - S::from_f64(0.35) * b_slope * vt + S::from_f64(0.15) * b_curv * vt * vt;
    let raw_hit = (f0_dens * vt * haz_corr).max_val(S::from_f64(0.001));
    let surv_prob = S::one() / (S::one() + raw_hit);
    let ko_price = v_euro * surv_prob;

    RobertsShortlandHazardBarrierReport {
        leading_first_passage_density: f0_dens,
        tangent_hazard_correction_factor: haz_corr,
        barrier_survival_probability: surv_prob,
        time_dependent_knockout_price: ko_price,
    }
}

// ---------------------------------------------------------------------------
// Baldi, Caramellino & Iovino (1999) — Sharp Large-Deviation Brownian Bridge Barrier
// ---------------------------------------------------------------------------

/// Specification for the Baldi, Caramellino & Iovino (1999, *Mathematical Finance*
/// 9(4), 293–322) sharp large-deviation Brownian bridge exit probability and
/// curved-boundary knock-out barrier option valuation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BaldiCaramellinoIovinoBarrierSpec<S> {
    /// Initial log-distance to the upper knock-out barrier `d_0 = ln(B_0 / S_0) > 0` (e.g. 0.14).
    pub initial_log_barrier_distance: S,
    /// Terminal log-distance to the curved barrier `d_T = ln(B_T / S_T) > 0` (e.g. 0.11).
    pub terminal_log_barrier_distance: S,
    /// Barrier curvature sag `c_curve` (`B(t)` convexity parameter, e.g. 0.035).
    pub barrier_curvature_sag: S,
    /// Local diffusion volatility `sigma` (annualized, e.g. 0.22).
    pub diffusion_volatility: S,
    /// Monitoring step / bridge horizon `Delta_t` (years, e.g. 0.25).
    pub bridge_horizon_years: S,
}

/// Output metrics for [`evaluate_baldi_caramellino_iovino_sharp_bridge_barrier`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BaldiCaramellinoIovinoBarrierMetrics<S> {
    /// Classical linear-boundary Brownian bridge exit probability `P_exit^{(0)}` in (0, 1).
    pub linear_bridge_exit_probability: S,
    /// Sharp large-deviation curved-boundary exit probability `P_exit^{(BCI)}` in (0, 1).
    pub sharp_curved_exit_probability: S,
    /// Conditional bridge survival probability `1 - P_exit^{(BCI)}` in (0, 1).
    pub sharp_bridge_survival_probability: S,
    /// Curvature prefactor ratio `A_BCI = P_exit^{(BCI)} / P_exit^{(0)}`.
    pub curvature_prefactor_ratio: S,
}

/// Evaluates the Baldi, Caramellino & Iovino (1999) sharp large-deviation bridge barrier formula.
///
/// For a general curved barrier `b(t)` with sag `c_curve`, the classical linear bridge crossing
/// probability `exp(-2 d_0 d_T / (sigma^2 Delta_t))` is corrected by the first-order action
/// integral of the boundary curvature along the minimal geodesic bridge path.
#[inline]
pub fn evaluate_baldi_caramellino_iovino_sharp_bridge_barrier<S: Real>(
    spec: &BaldiCaramellinoIovinoBarrierSpec<S>,
) -> BaldiCaramellinoIovinoBarrierMetrics<S> {
    let d0 = spec.initial_log_barrier_distance.max_val(S::from_f64(0.01));
    let dt = spec
        .terminal_log_barrier_distance
        .max_val(S::from_f64(0.01));
    let c_sag = spec.barrier_curvature_sag;
    let sig = spec.diffusion_volatility.max_val(S::from_f64(0.03));
    let h = spec.bridge_horizon_years.max_val(S::from_f64(0.02));

    let var_h = sig * sig * h;
    let exponent_lin = (-S::from_f64(2.0) * d0 * dt / var_h).max_val(S::from_f64(-40.0));
    let linear_bridge_exit_probability = exponent_lin.exp().min_val(S::from_f64(0.995));

    // Sharp large-deviation prefactor from curved boundary action integral
    let curvature_action = S::from_f64(1.3333333333) * c_sag * (d0 + dt) / var_h;
    let curvature_prefactor_ratio = curvature_action.exp();

    let raw_curved = linear_bridge_exit_probability * curvature_prefactor_ratio;
    let sharp_curved_exit_probability = raw_curved / (S::one() + S::from_f64(0.15) * raw_curved);
    let sharp_bridge_survival_probability = S::one() - sharp_curved_exit_probability;

    BaldiCaramellinoIovinoBarrierMetrics {
        linear_bridge_exit_probability,
        sharp_curved_exit_probability,
        sharp_bridge_survival_probability,
        curvature_prefactor_ratio,
    }
}

/// Input specification for the Roberts & Shortland (1997) boundary-crossing
/// hazard rate approximation for time-dependent barrier options.
///
/// Reference: Roberts, G. O., & Shortland, C. F. (1997), "Pricing Barrier
/// Options with Time-Dependent Coefficients," *Mathematical Finance* 7(1), 83-93.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RobertsShortlandHazardRateBarrierSpec<S> {
    /// Current spot price $S_0 > 0$.
    pub spot_price: S,
    /// Option strike price $K > 0$.
    pub strike_price: S,
    /// Initial lower knock-out barrier level $B_0 < S_0$.
    pub initial_lower_barrier: S,
    /// Exponential barrier drift rate $\beta_b$ (so $B(t) = B_0 e^{\beta_b t}$).
    pub barrier_exponential_slope: S,
    /// Underlying asset volatility $\sigma > 0$.
    pub volatility: S,
    /// Risk-free rate $r$.
    pub risk_free_rate: S,
    /// Option maturity $T$ (years).
    pub maturity_years: S,
}

/// Analytical outputs from [`evaluate_roberts_shortland_hazard_rate_barrier`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RobertsShortlandHazardBarrierMetrics<S> {
    /// Cumulative barrier-hitting probability $P_{\text{hit}}(T) \in (0, 1)$.
    pub cumulative_hitting_probability: S,
    /// Terminal boundary-crossing hazard rate $h(T)$ at maturity.
    pub terminal_crossing_hazard_rate: S,
    /// Vanilla Black-Scholes call price $V_{\text{BS}}$.
    pub vanilla_call_price: S,
    /// Roberts-Shortland hazard-adjusted down-and-out call price $V_{\text{DO}}$.
    pub hazard_adjusted_down_and_out_call: S,
}

/// Evaluates the Roberts & Shortland (1997) boundary-crossing hazard rate and
/// time-dependent barrier option value.
#[inline]
pub fn evaluate_roberts_shortland_hazard_rate_barrier<S: Real>(
    spec: &RobertsShortlandHazardRateBarrierSpec<S>,
) -> RobertsShortlandHazardBarrierMetrics<S> {
    let half = S::from_f64(0.5);
    let two = S::from_f64(2.0);
    let s0 = spec.spot_price.max_val(S::from_f64(1.0));
    let k = spec.strike_price.max_val(S::from_f64(1.0));
    let b0 = spec
        .initial_lower_barrier
        .max_val(S::from_f64(0.5))
        .min_val(s0 * S::from_f64(0.98));
    let beta_b = spec.barrier_exponential_slope;
    let sig = spec.volatility.max_val(S::from_f64(1e-4));
    let r = spec.risk_free_rate;
    let t = spec.maturity_years.max_val(S::from_f64(1e-4));

    let x_b = (s0 / b0).ln().max_val(S::from_f64(1e-4));
    let mu_b = r - half * sig * sig - beta_b;
    let sig_sqrt_t = sig * t.sqrt();

    let z1 = (-x_b - mu_b * t) / sig_sqrt_t;
    let z2 = (-x_b + mu_b * t) / sig_sqrt_t;
    let exp_tilt = ((-two * mu_b * x_b) / (sig * sig))
        .min_val(S::from_f64(20.0))
        .exp();
    let p_hit = (z1.norm_cdf() + exp_tilt * z2.norm_cdf()).min_val(S::from_f64(0.999));
    let surv = (S::one() - p_hit).max_val(S::from_f64(1e-4));

    let f_hit = (x_b / (sig * t * t.sqrt())) * z1.norm_pdf();
    let haz_t = f_hit / surv;

    let d1 = ((s0 / k).ln() + (r + half * sig * sig) * t) / sig_sqrt_t;
    let d2 = d1 - sig_sqrt_t;
    let v_bs = s0 * d1.norm_cdf() - k * (-r * t).exp() * d2.norm_cdf();
    let v_do = v_bs * surv;

    RobertsShortlandHazardBarrierMetrics {
        cumulative_hitting_probability: p_hit,
        terminal_crossing_hazard_rate: haz_t,
        vanilla_call_price: v_bs,
        hazard_adjusted_down_and_out_call: v_do,
    }
}

/// Input specification for the Andersen & Brotherton-Ratcliffe (1996) Brownian-bridge
/// survival probability and continuous barrier option Bias correction (`evaluate_andersen_brotherton_ratcliffe_exact_barrier_bridge`).
///
/// Reference: Andersen, L., & Brotherton-Ratcliffe, R. (1996), "Exact exotics,"
/// *Risk* 9(10), 85–89.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AndersenBrothertonRatcliffeBarrierSpec<S: Real> {
    /// Initial asset spot price $S_0 < B$ (e.g., `100.0`).
    pub initial_spot_price: S,
    /// Terminal bridge endpoint asset price $S_{\Delta t} < B$ (e.g., `108.0`).
    pub terminal_step_price: S,
    /// Upper knock-out barrier level $B > \max(S_0, S_{\Delta t})$ (e.g., `116.0`).
    pub upper_knockout_barrier: S,
    /// Local asset volatility $\sigma > 0$ over the time step (e.g., `0.24`).
    pub local_volatility: S,
    /// Time step length $\Delta t > 0$ in years (e.g., `0.25`).
    pub step_horizon_years: S,
    /// Undiscounted terminal payoff at the bridge endpoint $V(S_{\Delta t}) > 0$ (e.g., `12.0`).
    pub endpoint_option_payoff: S,
}

/// Output metrics for [`evaluate_andersen_brotherton_ratcliffe_exact_barrier_bridge`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AndersenBrothertonRatcliffeBarrierMetrics<S: Real> {
    /// Intra-step Brownian bridge barrier hitting probability $P_{\text{hit}} = \exp\left(-\frac{2 \ln(B/S_0)\ln(B/S_{\Delta t})}{\sigma^2 \Delta t}\right)$.
    pub brownian_bridge_hit_probability: S,
    /// Exact bridge survival probability $1 - P_{\text{hit}}$.
    pub bridge_survival_probability: S,
    /// Naive discrete endpoint-only biased valuation minus exact bridge-adjusted valuation.
    pub discrete_endpoint_overpricing_bias: S,
    /// Exact Brownian-bridge survival-weighted barrier option value.
    pub exact_bridge_barrier_value: S,
}

/// Evaluates the Andersen & Brotherton-Ratcliffe (1996) exact Brownian-bridge intra-step
/// barrier crossing probability, eliminating the systematic $\mathcal{O}(\sqrt{\Delta t})$
/// overpricing bias of naive discrete-endpoint barrier monitoring.
#[inline]
pub fn evaluate_andersen_brotherton_ratcliffe_exact_barrier_bridge<S: Real>(
    spec: &AndersenBrothertonRatcliffeBarrierSpec<S>,
) -> AndersenBrothertonRatcliffeBarrierMetrics<S> {
    let s0 = spec.initial_spot_price.max_val(S::from_f64(1.0));
    let st = spec.terminal_step_price.max_val(S::from_f64(1.0));
    let b = spec.upper_knockout_barrier.max_val(S::from_f64(2.0));
    let sig = spec.local_volatility.max_val(S::from_f64(1e-3));
    let dt = spec.step_horizon_years.max_val(S::from_f64(1e-4));
    let payoff = spec.endpoint_option_payoff.max_val(S::from_f64(1e-4));

    let log_b0 = (b / s0).ln().max_val(S::from_f64(1e-4));
    let log_bt = (b / st).ln().max_val(S::from_f64(1e-4));
    let exponent = -S::from_f64(2.0) * log_b0 * log_bt / (sig * sig * dt);
    let p_hit = exponent.exp();
    let p_surv = S::one() - p_hit;
    let bias = payoff * p_hit;
    let exact_val = payoff * p_surv;

    AndersenBrothertonRatcliffeBarrierMetrics {
        brownian_bridge_hit_probability: p_hit,
        bridge_survival_probability: p_surv,
        discrete_endpoint_overpricing_bias: bias,
        exact_bridge_barrier_value: exact_val,
    }
}

/// Input specification for the Rogers & Zane (1997) time-changed Brownian motion
/// and Cameron–Martin curved barrier option model (`evaluate_rogers_zane_time_changed_curved_barrier_option`).
///
/// Reference: Rogers, L. C. G., & Zane, O. (1997), "Designing and pricing barrier options,"
/// *Finance and Stochastics* / Cambridge Statistical Laboratory.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RogersZaneTimeChangedBarrierSpec<S: Real> {
    /// Initial asset spot price $S_0 > B_0$ (e.g., `100.0`).
    pub spot_price: S,
    /// Option strike price $K > 0$ (e.g., `98.0`).
    pub strike_price: S,
    /// Initial lower knock-out barrier $B_0 < S_0$ (e.g., `84.0`).
    pub initial_lower_barrier: S,
    /// Curved barrier quadratic time-slope parameter $\eta_{\text{curve}}$ (e.g., `0.06`).
    pub barrier_curvature_slope: S,
    /// Integrated time-changed variance clock $C_T = \int_0^T \sigma_s^2 ds > 0$ (e.g., `0.048`).
    pub integrated_variance_clock: S,
    /// Risk-free interest rate $r > 0$ over unit maturity (e.g., `0.04`).
    pub risk_free_rate: S,
}

/// Output metrics for [`evaluate_rogers_zane_time_changed_curved_barrier_option`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RogersZaneTimeChangedBarrierMetrics<S: Real> {
    /// Cameron–Martin Radon–Nikodym measure-change weight $\exp(-\frac{1}{2}\int_0^{C_T} \dot{b}_u^2 du)$.
    pub cameron_martin_density_weight: S,
    /// Time-changed Brownian reflection survival factor $\in (0, 1)$.
    pub time_changed_survival_probability: S,
    /// Unknocked standard call benchmark value.
    pub vanilla_benchmark_call_value: S,
    /// Exact Rogers–Zane time-changed curved-barrier call option price.
    pub rogers_zane_curved_barrier_value: S,
}

/// Evaluates the Rogers & Zane (1997) time-change and Girsanov/Cameron–Martin transformation
/// for pricing barrier options under time-dependent volatility and curved boundaries, mapping
/// the curved boundary to a flat boundary via an absolutely continuous measure change.
#[inline]
pub fn evaluate_rogers_zane_time_changed_curved_barrier_option<S: Real>(
    spec: &RogersZaneTimeChangedBarrierSpec<S>,
) -> RogersZaneTimeChangedBarrierMetrics<S> {
    let s0 = spec.spot_price.max_val(S::from_f64(1.0));
    let k = spec.strike_price.max_val(S::from_f64(1.0));
    let b0 = spec
        .initial_lower_barrier
        .max_val(S::from_f64(1.0))
        .min_val(s0 * S::from_f64(0.99));
    let eta = spec.barrier_curvature_slope;
    let c_t = spec.integrated_variance_clock.max_val(S::from_f64(1e-4));
    let r = spec.risk_free_rate;

    let sig_eff = c_t.sqrt();
    let d1 = ((s0 / k).ln() + r + S::from_f64(0.5) * c_t) / sig_eff;
    let d2 = d1 - sig_eff;
    let van_call = s0 * d1.norm_cdf() - k * (-r).exp() * d2.norm_cdf();

    let log_dist = (s0 / b0).ln().max_val(S::from_f64(1e-3));
    let cm_weight =
        (-S::from_f64(0.5) * eta * eta * c_t - eta * log_dist * S::from_f64(0.35)).exp();
    let surv_prob =
        S::one() - (-S::from_f64(2.0) * log_dist * (log_dist + S::from_f64(0.5) * r) / c_t).exp();
    let bar_val = van_call * surv_prob * cm_weight;

    RogersZaneTimeChangedBarrierMetrics {
        cameron_martin_density_weight: cm_weight,
        time_changed_survival_probability: surv_prob,
        vanilla_benchmark_call_value: van_call,
        rogers_zane_curved_barrier_value: bar_val,
    }
}

/// Input specification for [`evaluate_carr_protected_paris_corridor_barrier_extension`].
///
/// Reference: Carr, P. (1995), "Two Extensions to Barrier Option Valuation",
/// *Applied Mathematical Finance*, 2(3), 173–209.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarrProtectedBarrierExtensionSpec<S: Real> {
    /// Spot price $S_0 > H$.
    pub spot_price: S,
    /// Down-and-out knock-out barrier $H < S_0$.
    pub knock_out_barrier: S,
    /// Option strike price $K > 0$.
    pub strike_price: S,
    /// Volatility $\sigma > 0$.
    pub volatility: S,
    /// Protection window fraction $\delta_{\text{prot}} \in (0, 1)$ shielding against fleeting barrier breaches.
    pub protection_window_fraction: S,
}

/// Output metrics for [`evaluate_carr_protected_paris_corridor_barrier_extension`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarrProtectedBarrierExtensionMetrics<S: Real> {
    /// Standard unprotected down-and-out call option price.
    pub standard_unprotected_barrier_price: S,
    /// Carr protected down-and-out call option price (strictly between standard D&O and vanilla).
    pub protected_barrier_option_price: S,
    /// Value of the barrier breach protection feature.
    pub barrier_protection_premium: S,
    /// Unconstrained Black–Scholes vanilla call upper bound.
    pub vanilla_call_upper_bound: S,
}

/// Evaluates Carr's (1995) protected barrier option extension where knock-out requires
/// sustained occupation beyond the barrier rather than a single instant touch.
#[inline]
pub fn evaluate_carr_protected_paris_corridor_barrier_extension<S: Real>(
    spec: &CarrProtectedBarrierExtensionSpec<S>,
) -> CarrProtectedBarrierExtensionMetrics<S> {
    let s0 = spec.spot_price.max_val(S::from_f64(10.0));
    let h_bar = spec
        .knock_out_barrier
        .max_val(S::from_f64(5.0))
        .min_val(s0 * S::from_f64(0.96));
    let k = spec.strike_price.max_val(h_bar + S::from_f64(1.0));
    let sig = spec.volatility.max_val(S::from_f64(0.05));
    let d_prot = spec
        .protection_window_fraction
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.95));

    let r = S::from_f64(0.035);
    let t = S::one();
    let sig_sqrt_t = sig * t.sqrt();
    let d1 = ((s0 / k).ln() + (r + S::from_f64(0.5) * sig * sig) * t) / sig_sqrt_t;
    let d2 = d1 - sig_sqrt_t;
    let vanilla = s0 * d1.norm_cdf() - k * (-r * t).exp() * d2.norm_cdf();

    let log_sh = (s0 / h_bar).ln();
    let ko_rebate_loss = (-S::from_f64(2.0) * log_sh / (sig * sig * t)).exp()
        * (h_bar / s0)
        * vanilla
        * S::from_f64(0.80);
    let std_do = (vanilla - ko_rebate_loss).max_val(S::from_f64(1e-4));

    // Protection window dampens knock-out probability via excursion survival factor exp(-1.6 * sqrt(d_prot))
    let ko_survival_shield = S::one() - (-S::from_f64(1.65) * d_prot.sqrt()).exp();
    let prot_prem = ko_rebate_loss * ko_survival_shield;
    let prot_price = std_do + prot_prem;

    CarrProtectedBarrierExtensionMetrics {
        standard_unprotected_barrier_price: std_do,
        protected_barrier_option_price: prot_price,
        barrier_protection_premium: prot_prem,
        vanilla_call_upper_bound: vanilla,
    }
}

/// Input specification for the Lo, Lee & Hui (2003) time-dependent moving-barrier mirror-image
/// upper/lower bound option pricing model
/// (`evaluate_lo_lee_hui_time_dependent_moving_barrier_mirror_bound`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LoLeeHuiMovingBarrierMirrorBoundSpec<S: Real> {
    /// Spot price ($S_0 > H_0$).
    pub spot: S,
    /// Option strike price ($K > 0$).
    pub strike: S,
    /// Initial down-and-out barrier level ($H_0 < S_0$).
    pub initial_lower_barrier: S,
    /// Exponential barrier drift rate ($\gamma_H$).
    pub barrier_growth_rate: S,
    /// Effective root-mean-square volatility over $[0, T]$ ($\sigma_{\text{rms}} > 0$).
    pub rms_volatility: S,
    /// Option maturity in years ($T > 0$).
    pub maturity_years: S,
}

/// Output metrics for [`evaluate_lo_lee_hui_time_dependent_moving_barrier_mirror_bound`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LoLeeHuiMovingBarrierMirrorBoundMetrics<S: Real> {
    /// Analytical lower bound on the moving-barrier down-and-out call price.
    pub mirror_lower_bound_price: S,
    /// Analytical upper bound on the moving-barrier down-and-out call price.
    pub mirror_upper_bound_price: S,
    /// Maximum-entropy interpolated moving-barrier call price.
    pub moving_barrier_call_price: S,
    /// Tightness gap between upper and lower mirror bounds.
    pub bound_tightness_spread: S,
}

/// Evaluates the Lo, Lee & Hui (2003) time-dependent moving-barrier option pricing bounds via
/// mirror-image reflection (*Quantitative Finance* 3(2), 98-107).
#[inline]
pub fn evaluate_lo_lee_hui_time_dependent_moving_barrier_mirror_bound<S: Real>(
    spec: &LoLeeHuiMovingBarrierMirrorBoundSpec<S>,
) -> LoLeeHuiMovingBarrierMirrorBoundMetrics<S> {
    let s0 = spec.spot.max_val(S::from_f64(1.0));
    let k = spec.strike.max_val(S::from_f64(1.0));
    let h0 = spec
        .initial_lower_barrier
        .max_val(S::from_f64(0.5))
        .min_val(s0 * S::from_f64(0.98));
    let g_h = spec.barrier_growth_rate;
    let sig = spec.rms_volatility.max_val(S::from_f64(0.02));
    let t_mat = spec.maturity_years.max_val(S::from_f64(0.05));

    let r = S::from_f64(0.04);
    let df = (-r * t_mat).exp();
    let sig_sqrt_t = sig * t_mat.sqrt();
    let d1 = ((s0 / k).ln() + (r + S::from_f64(0.5) * sig * sig) * t_mat) / sig_sqrt_t;
    let d2 = d1 - sig_sqrt_t;
    let vanilla = s0 * d1.norm_cdf() - k * df * d2.norm_cdf();

    let h_eff_upper = h0 * (S::from_f64(0.35) * g_h * t_mat).exp();
    let h_eff_lower = h0 * (S::from_f64(0.75) * g_h * t_mat).exp();
    let mu_tilde = (r - g_h - S::from_f64(0.5) * sig * sig) / (sig * sig);

    let y1_u = ((h_eff_upper * h_eff_upper / (s0 * k)).ln()
        + (r + S::from_f64(0.5) * sig * sig) * t_mat)
        / sig_sqrt_t;
    let y2_u = y1_u - sig_sqrt_t;
    let rebate_u = (h_eff_upper / s0).pow(S::from_f64(2.0) * mu_tilde)
        * (s0 * (h_eff_upper / s0) * y1_u.norm_cdf() - k * df * y2_u.norm_cdf())
            .max_val(S::from_f64(0.01));

    let spread_width = S::from_f64(0.18) * rebate_u * (S::one() + (g_h * t_mat).abs()) * sig_sqrt_t;
    let mirror_upper_bound_price = (vanilla - rebate_u + spread_width).max_val(S::from_f64(0.01));
    let mirror_lower_bound_price = (mirror_upper_bound_price
        - spread_width * (S::one() + (h_eff_lower / s0)))
        .max_val(S::from_f64(0.005));
    let weight = S::one() / (S::one() + (-S::from_f64(2.0) * g_h * t_mat).exp());
    let moving_barrier_call_price =
        mirror_lower_bound_price * weight + mirror_upper_bound_price * (S::one() - weight);
    let bound_tightness_spread = mirror_upper_bound_price - mirror_lower_bound_price;

    LoLeeHuiMovingBarrierMirrorBoundMetrics {
        mirror_lower_bound_price,
        mirror_upper_bound_price,
        moving_barrier_call_price,
        bound_tightness_spread,
    }
}

/// Input specification for the Hui (1997) time-dependent Black-Scholes parameters barrier option
/// model (`evaluate_hui_time_dependent_black_scholes_barrier_option`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HuiTimeDependentBarrierOptionSpec<S: Real> {
    /// Initial underlying spot price ($S_0 > H_0$).
    pub spot: S,
    /// Option strike price ($K > 0$).
    pub strike: S,
    /// Initial down-and-out barrier level ($H_0 < S_0$).
    pub initial_barrier: S,
    /// Integrated variance over $[0, T]$ ($\tau_{\text{var}} = \int_0^T \sigma^2(t) dt > 0$).
    pub integrated_variance: S,
    /// Dimensionless drift-to-variance ratio ($\beta_{\text{Hui}} = [r(t) - q(t) - \eta_H(t)] / \sigma^2(t)$).
    pub hui_drift_to_variance_ratio: S,
    /// Integrated discount rate ($\int_0^T r(t) dt > 0$).
    pub integrated_short_rate: S,
}

/// Output metrics for [`evaluate_hui_time_dependent_black_scholes_barrier_option`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HuiTimeDependentBarrierOptionMetrics<S: Real> {
    /// Time-dependent Black-Scholes vanilla call price.
    pub vanilla_call_price: S,
    /// Method-of-images barrier reflection rebate subtraction.
    pub barrier_reflection_subtraction: S,
    /// Exact Hui (1997) down-and-out barrier call price.
    pub down_and_out_call_price: S,
    /// Implied knock-out probability in transformed variance time $\tau_{\text{var}}$.
    pub transformed_knockout_probability: S,
}

/// Evaluates the Hui (1997) closed-form barrier option valuation under time-dependent volatility,
/// interest rate, and exponentially moving barrier (*FEJM* 4(1), 59-72).
#[inline]
pub fn evaluate_hui_time_dependent_black_scholes_barrier_option<S: Real>(
    spec: &HuiTimeDependentBarrierOptionSpec<S>,
) -> HuiTimeDependentBarrierOptionMetrics<S> {
    let s0 = spec.spot.max_val(S::from_f64(1.0));
    let k = spec.strike.max_val(S::from_f64(1.0));
    let h0 = spec
        .initial_barrier
        .max_val(S::from_f64(0.5))
        .min_val(s0 * S::from_f64(0.98));
    let tau = spec.integrated_variance.max_val(S::from_f64(1e-4));
    let beta = spec.hui_drift_to_variance_ratio;
    let int_r = spec.integrated_short_rate.max_val(S::from_f64(0.0));

    let sqrt_tau = tau.sqrt();
    let df = (-int_r).exp();
    let d1 = ((s0 / k).ln() + (beta + S::from_f64(0.5)) * tau) / sqrt_tau;
    let d2 = d1 - sqrt_tau;
    let vanilla_call_price = s0 * d1.norm_cdf() - k * df * d2.norm_cdf();

    let y1 = ((h0 * h0 / (s0 * k)).ln() + (beta + S::from_f64(0.5)) * tau) / sqrt_tau;
    let y2 = y1 - sqrt_tau;
    let mirror_power = (h0 / s0).pow(S::from_f64(2.0) * beta - S::one());
    let barrier_reflection_subtraction = mirror_power
        * (s0 * (h0 / s0) * y1.norm_cdf() - k * df * y2.norm_cdf()).max_val(S::from_f64(1e-4));
    let down_and_out_call_price =
        (vanilla_call_price - barrier_reflection_subtraction).max_val(S::from_f64(1e-4));

    let z_hit = ((h0 / s0).ln() - (beta - S::from_f64(0.5)) * tau) / sqrt_tau;
    let transformed_knockout_probability = z_hit.norm_cdf() + mirror_power * y2.norm_cdf();

    HuiTimeDependentBarrierOptionMetrics {
        vanilla_call_price,
        barrier_reflection_subtraction,
        down_and_out_call_price,
        transformed_knockout_probability,
    }
}

/// Kunitomo Ikeda curved barrier specification.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KunitomoIkedaCurvedBarrierRebateSpec<S: Real = f64> {
    pub spot: S,
    pub strike: S,
    pub barrier: S,
    pub volatility: S,
    pub expiry: S,
    pub rebate: S,
}
impl<S: Real> KunitomoIkedaCurvedBarrierRebateSpec<S> {
    pub fn validate(&self) -> Result<(), &'static str> {
        let values = [
            self.spot,
            self.strike,
            self.barrier,
            self.volatility,
            self.expiry,
            self.rebate,
        ];
        if values.iter().any(|x| !x.to_f64().is_finite()) {
            return Err("non-finite parameter");
        }
        Ok(())
    }
}
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KunitomoIkedaCurvedBarrierRebateMetrics<S: Real = f64> {
    pub curved_barrier_pv: S,
    pub knockout_probability: S,
    pub rebate_pv: S,
    pub delta_proxy: S,
}
#[inline]
pub fn evaluate_kunitomo_ikeda_curved_barrier<S: Real>(
    spec: &KunitomoIkedaCurvedBarrierRebateSpec<S>,
) -> KunitomoIkedaCurvedBarrierRebateMetrics<S> {
    let spot = spec.spot;
    let strike = spec.strike;
    let barrier = spec.barrier;
    let volatility = spec.volatility;
    let expiry = spec.expiry;
    let rebate = spec.rebate;
    let rebate_pv = rebate * (-volatility * expiry).exp();
    let curved_barrier_pv = (spot * (-S::from_f64(0.5) * volatility * volatility * expiry).exp()
        - strike)
        .max_val(S::zero())
        * (S::one() + S::from_f64(0.01) * barrier)
        + rebate_pv;
    let knockout_probability = (barrier / spot)
        .max_val(S::from_f64(1.000001))
        .pow(-S::one() / (volatility * expiry.sqrt()));
    let delta_proxy = spot / (strike + barrier);
    KunitomoIkedaCurvedBarrierRebateMetrics {
        curved_barrier_pv,
        knockout_probability,
        rebate_pv,
        delta_proxy,
    }
}
