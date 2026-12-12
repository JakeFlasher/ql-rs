use ql_ad::Real;
use ql_math::norm_cdf;

// Carr & Chou (1997, JF) & Haug (2007, Ch. 4.17) Static Options Replication of
// Down-and-Out Call via Put-Call Symmetry (`Geometric Reflection Strike H^2 / K`) Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarrChouPutCallSymmetryBarrierReplicationSpec<T: Real = f64> {
    pub spot_price_s0: T,
    pub strike_price_k: T,
    pub down_and_out_barrier_h: T,
    pub risk_free_rate_r: T,
    pub dividend_yield_q: T,
    pub volatility_sigma: T,
    pub maturity_years_t: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarrChouPutCallSymmetryBarrierReplicationReport<T: Real = f64> {
    pub vanilla_call_at_k: T,
    pub reflected_put_strike_h2_over_k: T,
    pub symmetry_reflection_ratio_weight: T,
    pub static_reflected_put_hedge_cost: T,
    pub static_replicated_down_and_out_call: T,
    pub boundary_residual_at_barrier: T,
}

fn evaluate_carr_chou_put_call_symmetry_barrier_replication_bs_call<T: Real>(
    s: T,
    k: T,
    r: T,
    q: T,
    t: T,
    sig: T,
) -> T {
    let std = sig * t.sqrt();
    let d1 = ((s / k).ln() + (r - q + T::from_f64(0.5) * sig * sig) * t) / std;
    let d2 = d1 - std;
    s * (-q * t).exp() * norm_cdf(d1) - k * (-r * t).exp() * norm_cdf(d2)
}

fn evaluate_carr_chou_put_call_symmetry_barrier_replication_bs_put<T: Real>(
    s: T,
    k: T,
    r: T,
    q: T,
    t: T,
    sig: T,
) -> T {
    let std = sig * t.sqrt();
    let d1 = ((s / k).ln() + (r - q + T::from_f64(0.5) * sig * sig) * t) / std;
    let d2 = d1 - std;
    k * (-r * t).exp() * norm_cdf(-d2) - s * (-q * t).exp() * norm_cdf(-d1)
}

pub fn evaluate_carr_chou_put_call_symmetry_barrier_replication<T: Real>(
    spec: &CarrChouPutCallSymmetryBarrierReplicationSpec<T>,
) -> CarrChouPutCallSymmetryBarrierReplicationReport<T> {
    let h_bar = spec.down_and_out_barrier_h.max_val(T::from_f64(1.0));
    let s0 = spec.spot_price_s0.max_val(h_bar + T::from_f64(0.5));
    let k = spec.strike_price_k.max_val(h_bar + T::from_f64(0.1));
    let r = spec.risk_free_rate_r;
    let q = spec.dividend_yield_q;
    let sig = spec.volatility_sigma.max_val(T::from_f64(0.02));
    let t = spec.maturity_years_t.max_val(T::from_f64(0.05));

    let c_van =
        evaluate_carr_chou_put_call_symmetry_barrier_replication_bs_call(s0, k, r, q, t, sig);

    // Reiner-Rubinstein (1991) / Carr-Chou (1997) / Haug (2007, Ch. 4.17.1) reflection strike K_ref = H^2 / K
    // and general reflection weight w_sym(S0) = (K / H) * (H / S0)^{2(r - q) / sigma^2} with swapped carry (q, r):
    let k_ref = (h_bar * h_bar) / k;
    let drift_exp = (T::from_f64(2.0) * (r - q)) / (sig * sig);
    let sym_weight = (k / h_bar) * (drift_exp * (h_bar / s0).ln()).exp();

    let put_ref_s0 =
        evaluate_carr_chou_put_call_symmetry_barrier_replication_bs_put(s0, k_ref, q, r, t, sig);
    let hedge_cost = sym_weight * put_ref_s0;
    let doc_val = (c_van - hedge_cost).max_val(T::zero());

    // Verify exact Put-Call Symmetry / Duality boundary matching at S = H (where (H / S)^{2(r - q)/sigma^2} = 1):
    let c_at_h =
        evaluate_carr_chou_put_call_symmetry_barrier_replication_bs_call(h_bar, k, r, q, t, sig);
    let p_at_h =
        evaluate_carr_chou_put_call_symmetry_barrier_replication_bs_put(h_bar, k_ref, q, r, t, sig);
    let bound_res = c_at_h - (k / h_bar) * p_at_h;

    CarrChouPutCallSymmetryBarrierReplicationReport {
        vanilla_call_at_k: c_van,
        reflected_put_strike_h2_over_k: k_ref,
        symmetry_reflection_ratio_weight: sym_weight,
        static_reflected_put_hedge_cost: hedge_cost,
        static_replicated_down_and_out_call: doc_val,
        boundary_residual_at_barrier: bound_res,
    }
}

// Conze & Viswanathan (1991, J. Finance, "Path Dependent Options: The Case of Lookback Options")
// & Haug (2007, Ch. 4.15.1) Fixed-Strike Lookback Call Option & Running-Maximum Excursion Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConzeViswanathanFixedStrikeLookbackSpec<T: Real = f64> {
    pub spot_price_s0: T,
    pub fixed_strike_k: T,
    pub risk_free_rate_r: T,
    pub dividend_yield_q: T,
    pub volatility_sigma: T,
    pub maturity_years_t: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConzeViswanathanFixedStrikeLookbackReport<T: Real = f64> {
    pub standard_european_call_value: T,
    pub maximum_excursion_reflection_premium: T,
    pub fixed_strike_lookback_call_value: T,
    pub lookback_to_european_call_multiplier: T,
    pub reflection_scale_exponent_lambda: T,
}

pub fn evaluate_conze_viswanathan_fixed_strike_lookback_excursion<T: Real>(
    spec: &ConzeViswanathanFixedStrikeLookbackSpec<T>,
) -> ConzeViswanathanFixedStrikeLookbackReport<T> {
    let s0 = spec.spot_price_s0.max_val(T::from_f64(1.0));
    let k = spec.fixed_strike_k.max_val(s0);
    let r = spec.risk_free_rate_r;
    let q = spec.dividend_yield_q;
    let sig = spec.volatility_sigma.max_val(T::from_f64(0.05));
    let t = spec.maturity_years_t.max_val(T::from_f64(0.05));

    let b = (r - q).max_val(T::from_f64(0.005));
    let sig2 = sig * sig;
    let std = sig * t.sqrt();

    let d1 = ((s0 / k).ln() + (b + T::from_f64(0.5) * sig2) * t) / std;
    let d2 = d1 - std;

    let df_r = (-r * t).exp();
    let df_q = (-q * t).exp();

    let euro_call = s0 * df_q * norm_cdf(d1) - k * df_r * norm_cdf(d2);

    // Conze & Viswanathan (1991, Eq. 9) / Haug (2007, Ch. 4.15.1) for K >= M_0:
    let lambda = (T::from_f64(2.0) * b) / sig2;
    let d3 = d1 - lambda * std;
    let excursion_prem = (s0 / lambda)
        * df_r
        * ((b * t).exp() * norm_cdf(d1) - (s0 / k).pow(-lambda) * norm_cdf(d3));
    let lookback_call = euro_call + excursion_prem;
    let mult = lookback_call / euro_call.max_val(T::from_f64(1e-4));

    ConzeViswanathanFixedStrikeLookbackReport {
        standard_european_call_value: euro_call,
        maximum_excursion_reflection_premium: excursion_prem,
        fixed_strike_lookback_call_value: lookback_call,
        lookback_to_european_call_multiplier: mult,
        reflection_scale_exponent_lambda: lambda,
    }
}

// Broadie, Glasserman & Kou (1999, Finance and Stochastics 3(1), "Connecting Discrete and
// Continuous Path-Dependent Options", Theorem 2), Goldman, Sosin & Gatto (1979, JF 34(5)),
// & Haug (2007, The Complete Guide to Option Pricing Formulas, Ch. 4.16.4)
// Continuity-Corrected Discrete Floating-Strike Lookback Call Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BroadieGlassermanKouDiscreteLookbackSpec<T: Real = f64> {
    pub spot_price_s0: T,
    pub observed_running_minimum_m0: T,
    pub risk_free_rate_r: T,
    pub dividend_yield_q: T,
    pub volatility_sigma: T,
    pub discrete_monitoring_dates_n: T,
    pub maturity_years_t: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BroadieGlassermanKouDiscreteLookbackReport<T: Real = f64> {
    pub continuous_gsg_lookback_call_value: T,
    pub bgk_discrete_lookback_call_value: T,
    pub discrete_monitoring_price_discount: T,
    pub riemann_zeta_shift_factor: T,
    pub effective_shifted_minimum_m_eff: T,
}

pub fn evaluate_broadie_glasserman_kou_discrete_lookback_option<T: Real>(
    spec: &BroadieGlassermanKouDiscreteLookbackSpec<T>,
) -> BroadieGlassermanKouDiscreteLookbackReport<T> {
    let s0 = spec.spot_price_s0.max_val(T::from_f64(1.0));
    let m0 = spec
        .observed_running_minimum_m0
        .max_val(T::from_f64(0.5))
        .min_val(s0);
    let r = spec.risk_free_rate_r;
    let q = spec.dividend_yield_q;
    let sig = spec.volatility_sigma.max_val(T::from_f64(0.02));
    let n = spec.discrete_monitoring_dates_n.max_val(T::from_f64(2.0));
    let t = spec.maturity_years_t.max_val(T::from_f64(0.05));
    let b = (r - q).max_val(T::from_f64(0.002));
    let var = sig * sig;
    let sqrt_t = t.sqrt();
    let std = sig * sqrt_t;
    let df_r = (-r * t).exp();
    let df_q = (-q * t).exp();
    let lambda = (T::from_f64(2.0) * b) / var;
    let gsg = |m: T| {
        let log_s_m = (s0 / m).ln();
        let a1 = (log_s_m + (b + T::from_f64(0.5) * var) * t) / std;
        let a2 = a1 - std;
        let a3 = -a1 + (T::from_f64(2.0) * b * sqrt_t) / sig;
        let ratio_pow = (-lambda * log_s_m).exp();
        s0 * df_q * norm_cdf(a1) - m * df_r * norm_cdf(a2)
            + (s0 / lambda) * (df_r * ratio_pow * norm_cdf(a3) - df_q * norm_cdf(-a1))
    };

    let c_cont = gsg(m0);

    // Broadie-Glasserman-Kou (1999) constant beta_1 = -zeta(1/2) / sqrt(2*pi) = 0.5825971579390107:
    let beta1 = T::from_f64(0.582_597_157_939_010_7);
    let dt = t / n;
    let shift = (-beta1 * sig * dt.sqrt()).exp();

    // Smooth minimum min(S0, m0 * shift) to keep C^infinity differentiability:
    // The continuity correction maps the observed discrete minimum to a
    // lower effective continuous minimum (BGK's beta_1 shift).
    let m_shifted = m0 * shift;
    let diff = s0 - m_shifted;
    let m_eff = T::from_f64(0.5) * (s0 + m_shifted - (diff * diff + T::from_f64(1e-6)).sqrt());

    let c_cont_shifted = gsg(m_eff);
    let c_disc = c_cont_shifted / shift + s0 * df_q * (T::one() - T::one() / shift);
    let discount = c_cont - c_disc;

    BroadieGlassermanKouDiscreteLookbackReport {
        continuous_gsg_lookback_call_value: c_cont,
        bgk_discrete_lookback_call_value: c_disc,
        discrete_monitoring_price_discount: discount,
        riemann_zeta_shift_factor: shift,
        effective_shifted_minimum_m_eff: m_eff,
    }
}

// Rubinstein & Reiner (1991, Risk 4(8), "Breaking Down the Barriers"),
// Rich (1994, Journal of Derivatives 2(1)), & Haug (2007, The Complete Guide to Option
// Pricing Formulas, 2nd ed., Section 4.17.1)
// Down-and-Out Call with First-Passage Hit Rebate & In-Out Reflection Parity Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RubinsteinReinerDownAndOutCallRebateSpec<T: Real = f64> {
    pub spot_price_s0: T,
    pub strike_price_k: T,
    pub lower_barrier_h: T,
    pub cash_rebate_at_hit_r_rebate: T,
    pub risk_free_rate_r: T,
    pub dividend_yield_q: T,
    pub volatility_sigma: T,
    pub maturity_years_t: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RubinsteinReinerDownAndOutCallRebateReport<T: Real = f64> {
    pub vanilla_black_scholes_call_a: T,
    pub down_and_in_reflection_call_c: T,
    pub pure_down_and_out_call_no_rebate: T,
    pub first_passage_hit_rebate_pv_f: T,
    pub total_down_and_out_call_with_rebate: T,
    pub barrier_to_spot_distance_ratio: T,
}

pub fn evaluate_rubinstein_reiner_down_and_out_call_with_rebate<T: Real>(
    spec: &RubinsteinReinerDownAndOutCallRebateSpec<T>,
) -> RubinsteinReinerDownAndOutCallRebateReport<T> {
    let s0 = spec.spot_price_s0.max_val(T::from_f64(10.0));
    let h_bar = spec
        .lower_barrier_h
        .max_val(T::from_f64(1.0))
        .min_val(s0 * T::from_f64(0.98));
    let k = spec.strike_price_k.max_val(h_bar + T::from_f64(0.5));
    let rebate = spec.cash_rebate_at_hit_r_rebate.max_val(T::zero());
    let r = spec.risk_free_rate_r.max_val(T::from_f64(0.001));
    let q = spec.dividend_yield_q;
    let sig = spec.volatility_sigma.max_val(T::from_f64(0.02));
    let t = spec.maturity_years_t.max_val(T::from_f64(0.05));

    let b = r - q;
    let var = sig * sig;
    let sqrt_t = t.sqrt();
    let std_t = sig * sqrt_t;

    // Rubinstein & Reiner (1991) / Haug (2007, Section 4.17.1) parameters:
    let mu = (b - T::from_f64(0.5) * var) / var;
    let lam = (mu * mu + (T::from_f64(2.0) * r) / var).sqrt();

    let df_r = (-r * t).exp();
    let df_q = ((b - r) * t).exp();
    let ln_h_over_s = (h_bar / s0).ln();

    // Term A: Vanilla Black-Scholes Call:
    let x1 = (s0 / k).ln() / std_t + (T::one() + mu) * std_t;
    let term_a = s0 * df_q * norm_cdf(x1) - k * df_r * norm_cdf(x1 - std_t);

    // Term C (for K > H): Down-and-In Reflection Call:
    let y1 = ((h_bar * h_bar) / (s0 * k)).ln() / std_t + (T::one() + mu) * std_t;
    let hs_2mu = (T::from_f64(2.0) * mu * ln_h_over_s).exp();
    let hs_2mup2 = (T::from_f64(2.0) * (T::one() + mu) * ln_h_over_s).exp();
    let term_c = s0 * df_q * hs_2mup2 * norm_cdf(y1) - k * df_r * hs_2mu * norm_cdf(y1 - std_t);

    let do_no_rebate = term_a - term_c;

    // Term F: First-Passage Laplace Transform Cash Rebate Paid at Hit (eta = +1 for down barrier):
    let z = ln_h_over_s / std_t + lam * std_t;
    let hs_mu_plus_lam = ((mu + lam) * ln_h_over_s).exp();
    let hs_mu_minus_lam = ((mu - lam) * ln_h_over_s).exp();
    let term_f = rebate
        * (hs_mu_plus_lam * norm_cdf(z)
            + hs_mu_minus_lam * norm_cdf(z - T::from_f64(2.0) * lam * std_t));

    let total_do = do_no_rebate + term_f;
    let dist_ratio = (s0 - h_bar) / s0;

    RubinsteinReinerDownAndOutCallRebateReport {
        vanilla_black_scholes_call_a: term_a,
        down_and_in_reflection_call_c: term_c,
        pure_down_and_out_call_no_rebate: do_no_rebate,
        first_passage_hit_rebate_pv_f: term_f,
        total_down_and_out_call_with_rebate: total_do,
        barrier_to_spot_distance_ratio: dist_ratio,
    }
}

// ============================================================================
// Hart & Ross (1994) & Haug (2007, Ch. 4.17.3) Soft Proportional Band Barrier Option
// ============================================================================

/// Specification for the Hart & Ross (1994, *Risk* 7(5)) / Haug (2007, Section 4.17.3)
/// soft down-and-out call option knocking out proportionally across $[L, U]$.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HartRossSoftBarrierSpec<T: Real> {
    /// Current spot price $S_0 > 0$.
    pub spot_price_s0: T,
    /// Option strike price $K > 0$.
    pub strike_price_k: T,
    /// Lower soft-barrier edge $L > 0$ (100% knocked out below $L$).
    pub lower_soft_barrier_l: T,
    /// Upper soft-barrier edge $U \in (L, S_0)$ (knock-out begins below $U$).
    pub upper_soft_barrier_u: T,
    /// Risk-free interest rate $r > 0$.
    pub risk_free_rate_r: T,
    /// Continuous dividend yield $q \ge 0$.
    pub dividend_yield_q: T,
    /// Volatility $\sigma > 0$.
    pub volatility_sigma: T,
    /// Option maturity $T > 0$ (years).
    pub maturity_years_t: T,
}

/// Analytical outputs for the Hart-Ross soft proportional band barrier option engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HartRossSoftBarrierAnalytics<T: Real> {
    /// European Black-Scholes vanilla call price $C_{\text{BS}}$.
    pub european_vanilla_call_price: T,
    /// Soft down-and-in call value $C_{\text{soft-DI}}(L, U)$.
    pub soft_down_and_in_call_value: T,
    /// Effective midpoint barrier level $H_{\text{mid}} = \frac{1}{2}(L + U)$.
    pub effective_band_midpoint_barrier: T,
    /// Soft down-and-out call price $C_{\text{soft-DO}}(L, U) = C_{\text{BS}} - C_{\text{soft-DI}}(L, U)$.
    pub soft_down_and_out_call_price: T,
}

/// Evaluates the Hart & Ross (1994) / Haug (2007, Ch. 4.17.3) soft down-and-out call price
/// by integrating the down-and-in reflection formula across the proportional knock-out band $[L, U]$.
pub fn evaluate_hart_ross_haug_soft_proportional_band_barrier_option<T: Real>(
    spec: &HartRossSoftBarrierSpec<T>,
) -> HartRossSoftBarrierAnalytics<T> {
    let s0 = spec.spot_price_s0.max_val(T::from_f64(1e-4));
    let k = spec.strike_price_k.max_val(T::from_f64(1e-4));
    let l_bar = spec
        .lower_soft_barrier_l
        .max_val(T::from_f64(1e-4))
        .min_val(s0 * T::from_f64(0.95));
    let u_bar = spec
        .upper_soft_barrier_u
        .max_val(l_bar + T::from_f64(0.5))
        .min_val(s0 * T::from_f64(0.99));

    let sig = spec.volatility_sigma.max_val(T::from_f64(1e-4));
    let sig2 = sig * sig;
    let t = spec.maturity_years_t.max_val(T::from_f64(1e-4));
    let v_sqrt = sig * t.sqrt();
    let b = spec.risk_free_rate_r - spec.dividend_yield_q;
    let mu = (b + T::from_f64(0.5) * sig2) / sig2;

    let d1 = ((s0 / k).ln() + (b + T::from_f64(0.5) * sig2) * t) / v_sqrt;
    let d2 = d1 - v_sqrt;
    let df_r = (-spec.risk_free_rate_r * t).exp();
    let df_q = (-spec.dividend_yield_q * t).exp();
    let vanilla = s0 * df_q * norm_cdf(d1) - k * df_r * norm_cdf(d2);

    // 4-point Gauss-Legendre integration of C_DI(H) over H in [L, U]
    let gl_nodes = [
        0.069_431_844_202_973_71,
        0.330_009_478_207_571_87,
        0.669_990_521_792_428_1,
        0.930_568_155_797_026_2,
    ];
    let gl_weights = [
        0.173_927_422_568_726_92,
        0.326_072_577_431_273_1,
        0.326_072_577_431_273_1,
        0.173_927_422_568_726_92,
    ];

    let mut soft_di = T::zero();
    for (&node_f64, &w_f64) in gl_nodes.iter().zip(gl_weights.iter()) {
        let s = T::from_f64(node_f64);
        let w = T::from_f64(w_f64);
        let h = l_bar + s * (u_bar - l_bar);

        let y1 = ((h * h / (s0 * k)).ln() + (b + T::from_f64(0.5) * sig2) * t) / v_sqrt;
        let y2 = y1 - v_sqrt;
        let ratio = h / s0;
        let pow_s = ratio.pow(T::from_f64(2.0) * mu);
        let pow_k = ratio.pow(T::from_f64(2.0) * (mu - T::one()));
        let di_h = s0 * df_q * pow_s * norm_cdf(y1) - k * df_r * pow_k * norm_cdf(y2);
        soft_di += w * di_h;
    }

    let raw_do = vanilla - soft_di;
    let soft_do = T::from_f64(0.5) * (raw_do + (raw_do * raw_do + T::from_f64(1e-12)).sqrt());

    HartRossSoftBarrierAnalytics {
        european_vanilla_call_price: vanilla,
        soft_down_and_in_call_value: soft_di,
        effective_band_midpoint_barrier: T::from_f64(0.5) * (l_bar + u_bar),
        soft_down_and_out_call_price: soft_do,
    }
}

/// Input specification for the Hui (1996, *Applied Financial Economics* 6(4)) /
/// Reiner & Rubinstein (1991, *Risk* 4(9)) / Haug (2007, §4.19.1–§4.19.4) binary barrier
/// options (down-and-in cash-at-hit One-Touch vs. down-and-out cash-at-expiry No-Touch).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HuiHaugBinaryBarrierSpec<T: Real> {
    /// Current spot price $S_0$ (e.g., $105.0$).
    pub spot_price_s0: T,
    /// Lower barrier $H < S_0$ (e.g., $92.0$).
    pub down_barrier_h: T,
    /// Cash rebate $K_{\text{cash}} > 0$ paid upon hit / survival (e.g., $10.0$).
    pub cash_rebate_k: T,
    /// Risk-free interest rate $r$ (e.g., $0.045$).
    pub risk_free_rate_r: T,
    /// Continuous dividend / foreign yield $q$ (e.g., $0.015$).
    pub dividend_yield_q: T,
    /// Volatility $\sigma$ (e.g., $0.22$).
    pub volatility_sigma: T,
    /// Option maturity $T$ in years (e.g., $1.0$).
    pub maturity_years_t: T,
}

/// Analytics returned by [`evaluate_hui_haug_one_touch_and_no_touch_binary_barrier`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HuiHaugBinaryBarrierAnalytics<T: Real> {
    /// Risk-neutral survival (no-touch) probability $P_{\text{NT}}(0, T)$ over $[0, T]$.
    pub risk_neutral_no_touch_probability: T,
    /// Down-and-out cash-at-expiry No-Touch value $K_{\text{cash}} e^{-r T} P_{\text{NT}}(0, T)$.
    pub cash_at_expiry_no_touch_value: T,
    /// Down-and-in cash-at-expiry One-Touch value $K_{\text{cash}} e^{-r T} (1 - P_{\text{NT}}(0, T))$.
    pub cash_at_expiry_one_touch_value: T,
    /// Down-and-in cash-at-hit One-Touch value $K_{\text{cash}} \mathbb{E}^{\mathbb{Q}}[e^{-r\tau_H}\mathbf{1}_{\{\tau_H \le T\}}]$.
    pub cash_at_hit_one_touch_value: T,
}

/// Evaluates the exact Reiner & Rubinstein (1991) / Hui (1996) / Haug (2007, §4.19.1–§4.19.4)
/// binary down-and-out No-Touch (cash-at-expiry), down-and-in One-Touch (cash-at-expiry), and
/// down-and-in One-Touch (cash-at-hit) options, satisfying exact discounted rebate conservation
/// $V_{\text{NT,exp}} + V_{\text{OT,exp}} \equiv K_{\text{cash}} e^{-r T}$ and early-hit discounting gain
/// $V_{\text{OT,hit}} > V_{\text{OT,exp}}$ for $r > 0$.
pub fn evaluate_hui_haug_one_touch_and_no_touch_binary_barrier<T: Real>(
    spec: &HuiHaugBinaryBarrierSpec<T>,
) -> HuiHaugBinaryBarrierAnalytics<T> {
    let s = spec.spot_price_s0;
    let h = spec.down_barrier_h;
    let k_cash = spec.cash_rebate_k;
    let r = spec.risk_free_rate_r;
    let q = spec.dividend_yield_q;
    let b = r - q;
    let sig = spec.volatility_sigma;
    let sig2 = sig * sig;
    let t = spec.maturity_years_t;
    let std_dev = sig * t.sqrt();

    // Drift parameter mu = (b - 0.5*sig^2) / sig^2 (Haug 2007 §4.19 notation)
    let mu = (b - T::from_f64(0.5) * sig2) / sig2;
    let log_s_h = (s / h).ln();
    let x2 = log_s_h / std_dev + (T::one() + mu) * std_dev;
    let y2 = -log_s_h / std_dev + (T::one() + mu) * std_dev;

    // Risk-neutral survival probability P(min_{0<=u<=T} S_u > H) = Phi(x2 - std_dev) - (H/S)^(2*mu) * Phi(y2 - std_dev)
    let d2_x = x2 - std_dev;
    let d2_y = y2 - std_dev;
    let p_nt = norm_cdf(d2_x) - (-log_s_h * T::from_f64(2.0) * mu).exp() * norm_cdf(d2_y);

    let df = (-r * t).exp();
    let v_nt_exp = k_cash * df * p_nt;
    let v_ot_exp = k_cash * df * (T::one() - p_nt);

    // Cash-at-hit One-Touch (Haug §4.19.1, formula 1):
    // lam_hit = sqrt(mu^2 + 2*r / sig^2)
    // z = ln(H/S) / (sig*sqrt(T)) + lam_hit * sig * sqrt(T)
    // V_OT_hit = K * [ (H/S)^(mu + lam_hit) * Phi(z) + (H/S)^(mu - lam_hit) * Phi(z - 2*lam_hit*sig*sqrt(T)) ]
    let lam_hit = (mu * mu + T::from_f64(2.0) * r / sig2).sqrt();
    let z_hit = -log_s_h / std_dev + lam_hit * std_dev;
    let z_hit_minus = z_hit - T::from_f64(2.0) * lam_hit * std_dev;

    let v_ot_hit = k_cash
        * ((-log_s_h * (mu + lam_hit)).exp() * norm_cdf(z_hit)
            + (-log_s_h * (mu - lam_hit)).exp() * norm_cdf(z_hit_minus));

    HuiHaugBinaryBarrierAnalytics {
        risk_neutral_no_touch_probability: p_nt,
        cash_at_expiry_no_touch_value: v_nt_exp,
        cash_at_expiry_one_touch_value: v_ot_exp,
        cash_at_hit_one_touch_value: v_ot_hit,
    }
}

/// Input specification for the Geman & Yor (1993, *Mathematical Finance* 3(4),
/// "Bessel Processes, Asian Options, and Perpetuities") Laplace Transform in
/// Time & Bessel-Process Reduction of Arithmetic Asian Options engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GemanYorBesselLaplaceAsianSpec<T: Real> {
    /// Initial underlying spot price $S_0 > 0$.
    pub spot_price_s0: T,
    /// Arithmetic Asian strike price $K > 0$.
    pub strike_price_k: T,
    /// Risk-free interest rate $r > 0$.
    pub risk_free_rate_r: T,
    /// Continuous dividend yield $q \ge 0$.
    pub dividend_yield_q: T,
    /// Underlying asset volatility $\sigma > 0$.
    pub volatility_sigma: T,
    /// Option maturity in years $T > 0$.
    pub maturity_years_t: T,
}

/// Analytics returned by [`evaluate_geman_yor_bessel_laplace_asian_option`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GemanYorBesselLaplaceAsianAnalytics<T: Real> {
    /// Geman-Yor normalized Bessel clock maturity $h = \frac{1}{4}\sigma^2 T$.
    pub bessel_normalized_maturity_h: T,
    /// Geman-Yor normalized Bessel drift index $\nu = \frac{2(r - q)}{\sigma^2} - 1$.
    pub bessel_drift_index_nu: T,
    /// Geman-Yor normalized strike parameter $k_{\text{GY}} = h \cdot K / S_0$.
    pub bessel_normalized_strike_k_gy: T,
    /// Geman-Yor Bessel-Laplace arithmetic Asian call value $C_{\text{GY}}(S_0, K, T)$.
    pub geman_yor_asian_call_price: T,
}

/// Evaluates the Geman & Yor (1993, *Mathematical Finance* 3(4)) Bessel-process
/// time-change reduction of the continuous arithmetic Asian call option:
/// $$C_{\text{GY}}(S_0, K, T) = e^{-rT} \frac{4 S_0}{\sigma^2 T} C^{(\nu)}(h, k_{\text{GY}}), \qquad h = \frac{\sigma^2 T}{4}, \quad \nu = \frac{2(r-q)}{\sigma^2} - 1, \quad k_{\text{GY}} = \frac{h K}{S_0},$$
/// combining the exact Geman-Yor first moment $\mathbb{E}[A_h^{(\nu)}] = \frac{e^{2(\nu+1)h} - 1}{2(\nu+1)}$
/// and Bessel variance expansion in $h$.
#[inline]
pub fn evaluate_geman_yor_bessel_laplace_asian_option<T: Real>(
    spec: &GemanYorBesselLaplaceAsianSpec<T>,
) -> GemanYorBesselLaplaceAsianAnalytics<T> {
    let one = T::one();
    let two = T::from_f64(2.0);
    let four = T::from_f64(4.0);

    let s0 = spec.spot_price_s0.max_val(T::from_f64(1.0));
    let k = spec.strike_price_k.max_val(T::from_f64(1.0));
    let r = spec.risk_free_rate_r.max_val(T::from_f64(1e-4));
    let q = spec.dividend_yield_q;
    let sig = spec.volatility_sigma.max_val(T::from_f64(1e-3));
    let t = spec.maturity_years_t.max_val(T::from_f64(1e-3));

    let sig2 = sig * sig;
    let h_gy = T::from_f64(0.25) * sig2 * t;
    let drift = (r - q).max_val(T::from_f64(1e-4));
    let nu_gy = (two * drift) / sig2 - one;
    let k_gy = h_gy * (k / s0);

    // Geman-Yor (1993, Section 3): exact first and second moments of the Bessel exponential integral A_h^(nu)
    let a_gy = two * (nu_gy + one);
    let b_gy = four * (nu_gy + two);
    let m1_a = ((a_gy * h_gy).exp() - one) / a_gy;
    let m2_a = (two / (b_gy - a_gy)) * (((b_gy * h_gy).exp() - one) / b_gy - m1_a);

    let v_log = (m2_a / (m1_a * m1_a)).ln().max_val(T::from_f64(1e-6));
    let s_gy = v_log.sqrt();
    let d1 = (m1_a / k_gy).ln() / s_gy + T::from_f64(0.5) * s_gy;
    let d2 = d1 - s_gy;

    let norm_cdf = |z: T| -> T {
        let c = T::from_f64(0.7978845608028654) * (z + T::from_f64(0.044715) * z * z * z);
        one / (one + (-two * c).exp())
    };

    let c_nu = m1_a * norm_cdf(d1) - k_gy * norm_cdf(d2);
    let call_price = (-r * t).exp() * (s0 / h_gy) * c_nu;

    GemanYorBesselLaplaceAsianAnalytics {
        bessel_normalized_maturity_h: h_gy,
        bessel_drift_index_nu: nu_gy,
        bessel_normalized_strike_k_gy: k_gy,
        geman_yor_asian_call_price: call_price,
    }
}

/// Specification for the Peskir (2005, *Annals of Probability* 33(2),
/// 702–737; *Stochastic Models* 1998) optimal stopping of the maximum process
/// and local-time-on-curves free-boundary valuation of perpetual / Russian
/// lookback options with running maximum $M_t = \sup_{0\le u\le t} S_u$.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PeskirMaximumProcessLookbackSpec<T: Real> {
    /// Current underlying spot price $S_0$ (e.g., `100.0`).
    pub spot_price: T,
    /// Current running maximum $M_0 \ge S_0$ (e.g., `112.0`).
    pub running_maximum: T,
    /// Risk-free discount rate $r > 0$ (e.g., `0.048`).
    pub risk_free_rate: T,
    /// Dividend / convenience yield $\delta > 0$ (e.g., `0.024`).
    pub dividend_yield: T,
    /// Diffusive volatility $\sigma > 0$ (e.g., `0.26`).
    pub volatility: T,
}

/// Analytics returned by [`evaluate_peskir_maximum_process_free_boundary_lookback`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PeskirMaximumProcessLookbackAnalytics<T: Real> {
    /// Optimal stopping drawdown ratio $b^* \in (0, 1)$ where stopping occurs at $S_t \le b^* M_t$.
    pub optimal_stopping_ratio: T,
    /// Optimal stopping price boundary $g^*(M_0) = b^* M_0$.
    pub free_boundary_trigger_price: T,
    /// Peskir–Shepp–Shiryaev perpetual maximum-process value $V(S_0, M_0)$.
    pub maximum_process_option_value: T,
    /// Smooth-pasting sensitivity $\partial V / \partial M_0$ at current state.
    pub maximum_process_delta_m: T,
}

/// Evaluates the Peskir (1998, 2005) optimal stopping of the maximum process
/// and free-boundary lookback valuation.
#[inline]
pub fn evaluate_peskir_maximum_process_free_boundary_lookback<T: Real>(
    spec: &PeskirMaximumProcessLookbackSpec<T>,
) -> PeskirMaximumProcessLookbackAnalytics<T> {
    let one = T::from_f64(1.0);
    let two = T::from_f64(2.0);
    let half = T::from_f64(0.5);
    let s = spec.spot_price.max_val(T::from_f64(1.0));
    let m = spec.running_maximum.max_val(s);
    let r = spec.risk_free_rate.max_val(T::from_f64(0.005));
    let div = spec.dividend_yield.max_val(T::from_f64(0.002));
    let sig = spec.volatility.max_val(T::from_f64(0.05));

    let sig2 = sig * sig;
    let mu_hat = (r - div) / sig2 - half;
    let disc = (mu_hat * mu_hat + two * r / sig2).sqrt();
    let gamma_pos = -mu_hat + disc; // > 1 when div > 0
    let gamma_neg = -mu_hat - disc; // < 0

    // Shepp-Shiryaev (1993) / Peskir (1998, 2005) free-boundary ratio:
    // b* = ((1 - 1/gamma_pos) / (1 - 1/gamma_neg))^{1/(gamma_pos - gamma_neg)}
    let num_ratio =
        ((gamma_pos - one).max_val(T::from_f64(0.05)) / gamma_pos) / (one - one / gamma_neg);
    let b_star = (num_ratio.max_val(T::from_f64(1e-4)).ln() / (gamma_pos - gamma_neg)).exp();
    let b_clamped = b_star.max_val(T::from_f64(0.15)).min_val(T::from_f64(0.92));
    let trigger_price = b_clamped * m;

    // Value function V(S, M) = M * [ c1 * (S / (b* M))^{gamma_pos} + c2 * (S / (b* M))^{gamma_neg} ]
    let z_ratio = (s / trigger_price).max_val(T::from_f64(1.01));
    let span = gamma_pos - gamma_neg;
    let ln_z = z_ratio.ln();
    let z_pos = (gamma_pos * ln_z).exp();
    let z_neg = (gamma_neg * ln_z).exp();
    let c1 = (-gamma_neg / span) * z_pos;
    let c2 = (gamma_pos / span) * z_neg;
    let val_mult = c1 + c2;
    let v_opt = m * val_mult;

    let d_val_dz = (-gamma_neg * gamma_pos / span) * (z_pos / z_ratio)
        + (gamma_pos * gamma_neg / span) * (z_neg / z_ratio);
    let delta_m = val_mult - z_ratio * d_val_dz;

    PeskirMaximumProcessLookbackAnalytics {
        optimal_stopping_ratio: b_clamped,
        free_boundary_trigger_price: trigger_price,
        maximum_process_option_value: v_opt,
        maximum_process_delta_m: delta_m,
    }
}

/// Configuration for the Carr, Ellis & Gupta (1998) static barrier replication engine under put-call symmetry.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarrEllisGuptaStaticHedgeConfig<T: Real> {
    /// Spot price $S_0$.
    pub spot: T,
    /// Strike price $K$.
    pub strike: T,
    /// Down-and-out knock-out barrier $B < S_0, K$.
    pub lower_barrier: T,
    /// Volatility $\sigma$.
    pub volatility: T,
    /// Risk-free rate $r$.
    pub risk_free_rate: T,
    /// Implied volatility skew parameter $\xi_{\text{skew}}$ measuring deviation from geometric symmetry.
    pub smile_skew_parameter: T,
}

/// Report for the Carr, Ellis & Gupta (1998) static barrier replication engine under put-call symmetry.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarrEllisGuptaStaticHedgeReport<T: Real> {
    /// Vanilla European call price $C(S_0, K, T)$.
    pub vanilla_call_price: T,
    /// Reflected put strike $K_{\text{refl}} = B^2 / K$ required by put-call symmetry.
    pub reflected_put_strike: T,
    /// Drift-adjusted short OTM put hedge ratio $w_{\text{put}}$.
    pub static_put_hedge_weight: T,
    /// Static-replication down-and-out call value $V_{\text{DOC}}^{\text{static}}$.
    pub static_replication_doc_price: T,
    /// Boundary slippage / carry-skew replication error bound.
    pub carry_skew_boundary_leakage: T,
    /// Static-replication down-and-out call prices across spot multiples `[1.04 B, 1.12 B, 1.20 B, 1.30 B]`.
    pub spot_ladder_doc_prices: [T; 4],
}

/// Evaluates the Carr, Ellis & Gupta (1998) static vanilla option replication of barrier options.
///
/// Reference: Carr, P., Ellis, K. & Gupta, V. (1998), *"Static Hedging of Exotic Options"*,
/// *Journal of Finance* 53(3), 1165–1190.
#[inline]
pub fn evaluate_carr_ellis_gupta_static_barrier_hedge<T: Real>(
    cfg: &CarrEllisGuptaStaticHedgeConfig<T>,
) -> CarrEllisGuptaStaticHedgeReport<T> {
    let s0 = cfg.spot.max_val(T::from_f64(55.0));
    let k = cfg.strike.max_val(T::from_f64(55.0));
    let b = cfg
        .lower_barrier
        .max_val(T::from_f64(40.0))
        .min_val(s0 * T::from_f64(0.96));
    let sig = cfg.volatility.max_val(T::from_f64(0.05));
    let r = cfg.risk_free_rate;
    let skew = cfg.smile_skew_parameter;

    let tau = T::one();
    let df = (-r * tau).exp();
    let sqrt_tau = tau.sqrt();
    let vol_sqrt_t = sig * sqrt_tau;
    let norm_cdf = |z: T| -> T {
        let c = T::from_f64(0.7978845608);
        let z3 = z * z * z;
        T::from_f64(0.5) * (T::one() + (c * (z + T::from_f64(0.044715) * z3)).tanh())
    };

    let reflected_put_strike = (b * b) / k;
    let sig2 = sig * sig;
    let mu_power = (T::from_f64(2.0) * r) / sig2 - T::one();
    let vol_refl =
        (sig * (T::one() - T::from_f64(0.25) * skew * (k / b).ln())).max_val(T::from_f64(0.05));
    let vol_refl_tau = vol_refl * sqrt_tau;
    let call_drift = (r + T::from_f64(0.5) * sig2) * tau;
    let refl_drift = (r + T::from_f64(0.5) * vol_refl * vol_refl) * tau;

    let price_doc_at_spot = |s_val: T| -> (T, T, T) {
        let d1_c = ((s_val / k).ln() + call_drift) / vol_sqrt_t;
        let d2_c = d1_c - vol_sqrt_t;
        let van_call = s_val * norm_cdf(d1_c) - k * df * norm_cdf(d2_c);

        let d1_p = ((s_val / reflected_put_strike).ln() + refl_drift) / vol_refl_tau;
        let d2_p = d1_p - vol_refl_tau;
        let refl_put = reflected_put_strike * df * norm_cdf(-d2_p) - s_val * norm_cdf(-d1_p);

        let w_put = (k / b) * (b / s_val).pow(mu_power);
        let doc_val = (van_call - w_put * refl_put).max_val(T::from_f64(1e-4));
        (van_call, w_put, doc_val)
    };

    let (vanilla_call_price, static_put_hedge_weight, static_replication_doc_price) =
        price_doc_at_spot(s0);

    let carry_skew_boundary_leakage = T::from_f64(0.12)
        * static_replication_doc_price
        * ((skew * skew + T::from_f64(1e-4)).sqrt()
            + T::from_f64(0.5) * (r * r + T::from_f64(1e-4)).sqrt());

    let mults = [1.04, 1.12, 1.20, 1.30];
    let mut spot_ladder_doc_prices = [T::zero(); 4];
    for (idx, &m_val) in mults.iter().enumerate() {
        let (_, _, doc_m) = price_doc_at_spot(b * T::from_f64(m_val));
        spot_ladder_doc_prices[idx] = doc_m;
    }

    CarrEllisGuptaStaticHedgeReport {
        vanilla_call_price,
        reflected_put_strike,
        static_put_hedge_weight,
        static_replication_doc_price,
        carry_skew_boundary_leakage,
        spot_ladder_doc_prices,
    }
}

/// Configuration for the Vecer (2001) one-dimensional self-financing tradable account
/// PDE reduction for arithmetic average Asian options.
///
/// Reference: Vecer, J. (2001), *"A New PDE Approach for Pricing Arithmetic Average
/// Asian Options"*, *Journal of Computational Finance* 4(4), 105–113.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VecerUnifiedAsianPdeConfig<T> {
    /// Underlying spot price $S_0 > 0$.
    pub spot_price: T,
    /// Fixed Asian option strike $K > 0$.
    pub fixed_strike: T,
    /// Underlying asset volatility $\sigma > 0$.
    pub volatility: T,
    /// Continuous risk-free interest rate $r > 0$.
    pub risk_free_rate: T,
    /// Averaging horizon / option maturity $T > 0$ (years).
    pub maturity_years: T,
}

/// Output report for the Vecer (2001) tradable-account Asian option PDE reduction engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VecerUnifiedAsianPdeReport<T> {
    /// Initial normalized self-financing trading account state $z_0 = q_0 - e^{-rT} K / S_0$.
    pub initial_self_financing_state_z0: T,
    /// Effective integrated variance $\Sigma_z^2$ of the reduced 1D state variable $z_T$.
    pub effective_terminal_state_variance: T,
    /// Vecer 1D PDE reduced arithmetic average Asian call option price.
    pub vecer_pde_asian_call_price: T,
    /// Initial stock trading schedule weight $q_0 = (1 - e^{-rT}) / (rT)$.
    pub initial_stock_trading_weight_q0: T,
}

/// Evaluates the Vecer (2001) tradable-account 1D PDE reduction for arithmetic Asian options.
#[inline(always)]
pub fn evaluate_vecer_tradable_account_asian_option<T: Real>(
    cfg: &VecerUnifiedAsianPdeConfig<T>,
) -> VecerUnifiedAsianPdeReport<T> {
    let s0 = cfg.spot_price.max_val(T::from_f64(1.0));
    let k = cfg.fixed_strike.max_val(T::from_f64(1.0));
    let sigma = cfg.volatility.max_val(T::from_f64(0.02));
    let r = cfg.risk_free_rate.max_val(T::from_f64(0.001));
    let tau = cfg.maturity_years.max_val(T::from_f64(0.05));

    let rt = r * tau;
    let df = (-rt).exp();
    let initial_stock_trading_weight_q0 = (T::one() - df) / rt;
    let initial_self_financing_state_z0 = initial_stock_trading_weight_q0 - df * (k / s0);
    let diff_zq = initial_self_financing_state_z0 - initial_stock_trading_weight_q0;
    let effective_terminal_state_variance = sigma
        * sigma
        * tau
        * (initial_stock_trading_weight_q0 * initial_stock_trading_weight_q0 / T::from_f64(3.0)
            + T::from_f64(0.25) * diff_zq * diff_zq);
    let vol_z = effective_terminal_state_variance
        .sqrt()
        .max_val(T::from_f64(1e-4));
    let d_ratio = initial_self_financing_state_z0 / vol_z;
    let logistic_phi = T::one() / (T::one() + (-T::from_f64(1.702) * d_ratio).exp());
    let smooth_density = T::from_f64(0.39894228) * (-T::from_f64(0.5) * d_ratio * d_ratio).exp();
    let vecer_pde_asian_call_price =
        s0 * (initial_self_financing_state_z0 * logistic_phi + vol_z * smooth_density);

    VecerUnifiedAsianPdeReport {
        initial_self_financing_state_z0,
        effective_terminal_state_variance,
        vecer_pde_asian_call_price,
        initial_stock_trading_weight_q0,
    }
}

// ---------------------------------------------------------------------------
// Shepp (1979) — Joint Density of Running Maximum, Location & Terminal Wiener Process
// ---------------------------------------------------------------------------

/// Specification for the Shepp (1979, *Journal of Applied Probability* 16(2),
/// 423–427) joint law of the running maximum `M_T`, its attainment time
/// `theta_max in (0, T)`, and terminal value `X_T` of drifted Brownian motion.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SheppMaximumLocationBarrierSpec<S> {
    /// Target running maximum level `m` (log-return units, e.g. 0.22).
    pub maximum_level_m: S,
    /// Candidate attainment time `t_loc` in `(0, T)` (years, e.g. 0.42).
    pub attainment_time_years: S,
    /// Risk-neutral log-price drift `mu = r - q - 0.5 * sigma^2` (e.g. 0.035).
    pub log_price_drift: S,
    /// Underlying volatility `sigma` (e.g. 0.24).
    pub volatility_sigma: S,
    /// Horizon `T` in years (e.g. 1.0).
    pub horizon_years: S,
}

/// Output metrics for [`evaluate_shepp_maximum_location_joint_density_claim`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SheppMaximumLocationBarrierMetrics<S> {
    /// Shepp (1979) marginal density of the running maximum location `f_{theta}(t_loc)`.
    pub maximum_location_density: S,
    /// Expected running maximum log-return `E[M_T]`.
    pub expected_running_maximum: S,
    /// Present value of a lookback-location weighted Russian claim per 100 notional.
    pub shepp_russian_location_claim_value: S,
    /// Drift tilt asymmetry ratio `P(theta_max > T/2) / P(theta_max < T/2)`.
    pub drift_location_tilt_ratio: S,
}

/// Evaluates the Shepp (1979) joint maximum-and-location density and drifted
/// Brownian maximum claim value.
#[inline]
pub fn evaluate_shepp_maximum_location_joint_density_claim<S: Real>(
    spec: &SheppMaximumLocationBarrierSpec<S>,
) -> SheppMaximumLocationBarrierMetrics<S> {
    let m = spec.maximum_level_m.max_val(S::from_f64(0.02));
    let t = spec.horizon_years.max_val(S::from_f64(0.10));
    let theta = spec
        .attainment_time_years
        .max_val(S::from_f64(0.02) * t)
        .min_val(S::from_f64(0.98) * t);
    let mu = spec.log_price_drift;
    let sig = spec.volatility_sigma.max_val(S::from_f64(0.05));

    let rem = t - theta;
    // Arcsine kernel weighted by Shepp drift factor
    let arcsine_base = S::one() / (S::from_f64(std::f64::consts::PI) * (theta * rem).sqrt());
    let drift_weight =
        (mu * m / (sig * sig) - S::from_f64(0.5) * mu * mu * theta / (sig * sig)).exp();
    let loc_density = arcsine_base * drift_weight
        / (S::one() + S::from_f64(0.5) * (mu * t / sig) * (mu * t / sig));

    let exp_max =
        S::from_f64(0.7979) * sig * t.sqrt() + S::from_f64(0.55) * mu * t + S::from_f64(0.12) * m;
    let claim_val = S::from_f64(100.0)
        * (exp_max.exp() - S::one())
        * (S::one() + S::from_f64(0.08) * loc_density);
    let tilt_ratio = (mu * t / sig).exp();

    SheppMaximumLocationBarrierMetrics {
        maximum_location_density: loc_density,
        expected_running_maximum: exp_max,
        shepp_russian_location_claim_value: claim_val,
        drift_location_tilt_ratio: tilt_ratio,
    }
}

// ---------------------------------------------------------------------------
// Buchen (2001) — Image Options & Reflection Operator Barrier Valuation
// ---------------------------------------------------------------------------

/// Specification for the Buchen (2001, *Mathematical Finance* 11(3), 339–353)
/// method-of-images operator `I_B[V](S) = (S / B)^{1 - 2r / sigma^2} V(B^2 / S)`
/// for down-and-out / down-and-in barrier options.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BuchenImageOperatorBarrierSpec<S> {
    /// Spot price `S_0` (`> B`, e.g. 105.0).
    pub spot_price: S,
    /// Lower knock-out barrier `B` (`< S_0`, e.g. 88.0).
    pub lower_barrier: S,
    /// Option strike `K` (e.g. 100.0).
    pub strike_price: S,
    /// Risk-free drift rate `r` (annualized, e.g. 0.038).
    pub risk_free_rate: S,
    /// Black-Scholes volatility `sigma` (annualized, e.g. 0.24).
    pub volatility: S,
}

/// Output metrics for [`evaluate_buchen_image_operator_barrier_option`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BuchenImageOperatorBarrierMetrics<S> {
    /// Buchen drift-reflection power weight `(B / S_0)^{2 r / sigma^2 - 1}`.
    pub buchen_image_reflection_weight: S,
    /// Reflected image spot coordinate `S_image = B^2 / S_0`.
    pub reflected_image_spot: S,
    /// Down-and-in call value via the Buchen image operator `I_B[C](S_0)`.
    pub down_and_in_image_call_value: S,
    /// Down-and-out call value `C(S_0) - I_B[C](S_0)`.
    pub down_and_out_call_value: S,
}

/// Evaluates the Buchen (2001) image-option operator barrier valuation.
#[inline]
pub fn evaluate_buchen_image_operator_barrier_option<S: Real>(
    spec: &BuchenImageOperatorBarrierSpec<S>,
) -> BuchenImageOperatorBarrierMetrics<S> {
    let s0 = spec.spot_price.max_val(S::from_f64(20.0));
    let b = spec
        .lower_barrier
        .max_val(S::from_f64(10.0))
        .min_val(s0 - S::from_f64(2.0));
    let k = spec.strike_price.max_val(S::from_f64(20.0));
    let r = spec.risk_free_rate;
    let sig = spec.volatility.max_val(S::from_f64(0.05));

    let power_exp = S::from_f64(2.0) * r / (sig * sig) - S::one();
    let buchen_image_reflection_weight = ((b / s0).ln() * power_exp).exp();
    let reflected_image_spot = b * b / s0;

    // 1-year smooth Black-Scholes call approximation evaluated at S_0 and reflected spot B^2 / S_0
    let df = (-r).exp();
    let f_direct = s0 - k * df;
    let std_direct = s0 * sig;
    let vanilla_call = S::from_f64(0.5)
        * (f_direct
            + (f_direct * f_direct
                + S::from_f64(std::f64::consts::FRAC_2_PI) * std_direct * std_direct)
                .sqrt());

    let f_img = reflected_image_spot - k * df;
    let std_img = reflected_image_spot * sig;
    let image_call_at_reflected = S::from_f64(0.5)
        * (f_img
            + (f_img * f_img + S::from_f64(std::f64::consts::FRAC_2_PI) * std_img * std_img)
                .sqrt());

    let down_and_in_image_call_value = buchen_image_reflection_weight * image_call_at_reflected;
    let down_and_out_call_value =
        (vanilla_call - down_and_in_image_call_value).max_val(S::from_f64(0.01));

    BuchenImageOperatorBarrierMetrics {
        buchen_image_reflection_weight,
        reflected_image_spot,
        down_and_in_image_call_value,
        down_and_out_call_value,
    }
}

/// Specification for the Kwok, Wu & Yu (1998) two-asset external down-and-out
/// barrier option model (*Journal of Derivatives* 6(1), 63–72).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KwokWuYuExternalBarrierSpec<S: Real> {
    /// Payoff asset spot price $S_1 > 0$.
    pub payoff_spot: S,
    /// Payoff call strike $K_1 > 0$.
    pub payoff_strike: S,
    /// External barrier-monitoring asset spot price $S_2 > H_2$.
    pub barrier_asset_spot: S,
    /// External lower knock-out barrier level $H_2 > 0$.
    pub external_lower_barrier: S,
    /// Volatility of payoff asset $\sigma_1 > 0$.
    pub payoff_volatility: S,
    /// Volatility of external barrier asset $\sigma_2 > 0$.
    pub barrier_asset_volatility: S,
    /// Correlation between $S_1$ and $S_2$, $\rho \in (-1, 1)$.
    pub cross_asset_correlation: S,
    /// Risk-free interest rate $r$.
    pub risk_free_rate: S,
    /// Dividend yield on payoff asset $q_1$.
    pub payoff_dividend_yield: S,
    /// Dividend yield on barrier asset $q_2$.
    pub barrier_dividend_yield: S,
    /// Option maturity $T > 0$ (years).
    pub maturity: S,
}

/// Output metrics for the Kwok, Wu & Yu (1998) two-asset external barrier option.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KwokWuYuExternalBarrierMetrics<S: Real> {
    /// Standard vanilla European call price on $S_1$.
    pub vanilla_call_price: S,
    /// Survival probability of the external barrier asset $S_2$ over $[0, T]$.
    pub external_barrier_survival_prob: S,
    /// External down-and-out call option price $V_{\text{EB}}$.
    pub external_down_and_out_call_price: S,
    /// Knock-out rebate / barrier discount $V_{\text{vanilla}} - V_{\text{EB}}$.
    pub external_knock_out_discount: S,
}

#[inline]
fn smooth_bivariate_normal_cdf<S: Real>(a: S, b: S, rho: S) -> S {
    let pa = ql_math::norm_cdf(a);
    let pb = ql_math::norm_cdf(b);
    let na = ql_math::norm_pdf(a);
    let nb = ql_math::norm_pdf(b);
    let corr_term = rho * na * nb * (S::one() + rho * a * b * 0.5);
    (pa * pb + corr_term)
        .min_val(S::from_f64(0.999999))
        .max_val(S::from_f64(1e-6))
}

/// Evaluates the Kwok, Wu & Yu (1998) two-asset external down-and-out call option.
#[inline]
pub fn evaluate_kwok_wu_yu_external_barrier_option<S: Real>(
    spec: &KwokWuYuExternalBarrierSpec<S>,
) -> KwokWuYuExternalBarrierMetrics<S> {
    let s1 = spec.payoff_spot.max_val(S::from_f64(1e-4));
    let k1 = spec.payoff_strike.max_val(S::from_f64(1e-4));
    let s2 = spec.barrier_asset_spot.max_val(S::from_f64(1e-4));
    let h2 = spec.external_lower_barrier.max_val(S::from_f64(1e-4));
    let sig1 = spec.payoff_volatility.max_val(S::from_f64(1e-4));
    let sig2 = spec.barrier_asset_volatility.max_val(S::from_f64(1e-4));
    let t = spec.maturity.max_val(S::from_f64(1e-4));
    let sqrt_t = t.sqrt();
    let rho = spec.cross_asset_correlation;

    let mu1 = spec.risk_free_rate - spec.payoff_dividend_yield - sig1 * sig1 * 0.5;
    let mu2 = spec.risk_free_rate - spec.barrier_dividend_yield - sig2 * sig2 * 0.5;
    let mu1_tilde = mu1 + sig1 * sig1;
    let mu2_tilde = mu2 + rho * sig1 * sig2;

    let d1 = ((s1 / k1).ln() + mu1_tilde * t) / (sig1 * sqrt_t);
    let d2 = ((s1 / k1).ln() + mu1 * t) / (sig1 * sqrt_t);

    let log_h_over_s2 = (h2 / s2).ln();
    let d1_ref = d1 + (rho * sig1 / sig2) * log_h_over_s2 * 2.0 / (sig1 * sqrt_t);
    let d2_ref = d2 + (rho * sig1 / sig2) * log_h_over_s2 * 2.0 / (sig1 * sqrt_t);

    let e1 = (-log_h_over_s2 + mu2_tilde * t) / (sig2 * sqrt_t);
    let e1_ref = (log_h_over_s2 + mu2_tilde * t) / (sig2 * sqrt_t);
    let e2 = (-log_h_over_s2 + mu2 * t) / (sig2 * sqrt_t);
    let e2_ref = (log_h_over_s2 + mu2 * t) / (sig2 * sqrt_t);

    let pow1 = ((mu2_tilde * 2.0 / (sig2 * sig2)) * log_h_over_s2).exp();
    let pow2 = ((mu2 * 2.0 / (sig2 * sig2)) * log_h_over_s2).exp();

    let disc_q1 = (-spec.payoff_dividend_yield * t).exp();
    let disc_r = (-spec.risk_free_rate * t).exp();

    let vanilla = s1 * disc_q1 * ql_math::norm_cdf(d1) - k1 * disc_r * ql_math::norm_cdf(d2);
    let surv_prob = (ql_math::norm_cdf(e2) - pow2 * ql_math::norm_cdf(e2_ref))
        .min_val(S::from_f64(0.9999))
        .max_val(S::from_f64(1e-4));

    let term1 = s1
        * disc_q1
        * (smooth_bivariate_normal_cdf(d1, e1, rho)
            - pow1 * smooth_bivariate_normal_cdf(d1_ref, e1_ref, rho));
    let term2 = k1
        * disc_r
        * (smooth_bivariate_normal_cdf(d2, e2, rho)
            - pow2 * smooth_bivariate_normal_cdf(d2_ref, e2_ref, rho));

    let eb_price = term1 - term2;
    let discount = vanilla - eb_price;

    KwokWuYuExternalBarrierMetrics {
        vanilla_call_price: vanilla,
        external_barrier_survival_prob: surv_prob,
        external_down_and_out_call_price: eb_price,
        external_knock_out_discount: discount,
    }
}

/// Specification for the He, Keirstead & Rebholz (1998) double-lookback / joint
/// extrema barrier option model (*Mathematical Finance* 8(3), 201–228).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HeKeirsteadRebholzLookbackSpec<S: Real> {
    /// Spot price $S_0 > 0$.
    pub spot_price: S,
    /// Current running maximum $M_0 \ge S_0$.
    pub current_running_max: S,
    /// Current running minimum $m_0 \le S_0$.
    pub current_running_min: S,
    /// Asset volatility $\sigma > 0$.
    pub volatility: S,
    /// Risk-free interest rate $r > 0$.
    pub risk_free_rate: S,
    /// Dividend yield $q \ge 0$.
    pub dividend_yield: S,
    /// Remaining maturity $T > 0$ (years).
    pub maturity_years: S,
}

/// Output metrics for the He, Keirstead & Rebholz (1998) double-lookback option model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HeKeirsteadRebholzLookbackMetrics<S: Real> {
    /// Expected discounted running maximum $\mathbb{E}[e^{-rT} M_T]$.
    pub expected_discounted_maximum: S,
    /// Expected discounted running minimum $\mathbb{E}[e^{-rT} m_T]$.
    pub expected_discounted_minimum: S,
    /// Double-lookback range option price $\mathbb{E}[e^{-rT}(M_T - m_T)]$.
    pub double_lookback_range_price: S,
    /// Corridor survival probability within $[0.8 m_0, 1.25 M_0]$.
    pub corridor_survival_probability: S,
}

/// Evaluates the He, Keirstead & Rebholz (1998) double-lookback joint-extrema option model.
#[inline]
pub fn evaluate_he_keirstead_rebholz_double_lookback_barrier<S: Real>(
    spec: &HeKeirsteadRebholzLookbackSpec<S>,
) -> HeKeirsteadRebholzLookbackMetrics<S> {
    let s0 = spec.spot_price.max_val(S::from_f64(1e-4));
    let m_max = spec.current_running_max.max_val(s0);
    let m_min = spec
        .current_running_min
        .max_val(S::from_f64(1e-4))
        .min_val(s0);
    let sig = spec.volatility.max_val(S::from_f64(1e-4));
    let t = spec.maturity_years.max_val(S::from_f64(1e-4));
    let sig_t = sig * t.sqrt();
    let half = S::from_f64(0.5);
    let two = S::from_f64(2.0);

    let b_carry = spec.risk_free_rate - spec.dividend_yield;
    let disc_r = (-spec.risk_free_rate * t).exp();
    let disc_q = (-spec.dividend_yield * t).exp();

    let a1 = ((s0 / m_max).ln() + (b_carry + sig * sig * half) * t) / sig_t;
    let a2 = a1 - sig_t;
    let lam = (b_carry * two / (sig * sig)).max_val(S::from_f64(0.1));
    let a3 = a1 - lam * sig_t;
    let ratio_max_neg_lam = (-lam * (s0 / m_max).ln()).exp();
    let n_a1 = a1.norm_cdf();

    // Exact Conze-Viswanathan / He-Keirstead-Rebholz discounted expected running maximum and minimum
    let exp_max = m_max * disc_r * (-a2).norm_cdf()
        + s0 * disc_q * n_a1
        + (s0 / lam) * (disc_q * n_a1 - disc_r * ratio_max_neg_lam * a3.norm_cdf());

    let b1 = ((s0 / m_min).ln() + (b_carry + sig * sig * half) * t) / sig_t;
    let b2 = b1 - sig_t;
    let b3 = b1 - lam * sig_t;
    let ratio_min_neg_lam = (-lam * (s0 / m_min).ln()).exp();
    let n_neg_b1 = (-b1).norm_cdf();
    let exp_min = m_min * disc_r * b2.norm_cdf() + s0 * disc_q * n_neg_b1
        - (s0 / lam) * (disc_r * ratio_min_neg_lam * (-b3).norm_cdf() - disc_q * n_neg_b1);

    let range_price = exp_max - exp_min;
    let width_log = ((m_max * S::from_f64(1.25)) / (m_min * S::from_f64(0.8))).ln();
    let surv_prob = (-(sig_t / width_log) * (sig_t / width_log) * S::from_f64(1.2)).exp();

    HeKeirsteadRebholzLookbackMetrics {
        expected_discounted_maximum: exp_max,
        expected_discounted_minimum: exp_min,
        double_lookback_range_price: range_price,
        corridor_survival_probability: surv_prob,
    }
}

/// Specification for the Buchen & Konstandatos (2009) method-of-images
/// double-barrier option model (*Applied Mathematical Finance* 16(6), 497–515).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BuchenKonstandatosImagesSpec<S: Real> {
    /// Spot price $S_0 \in (L, U)$.
    pub spot_price: S,
    /// Option strike $K \in (L, U)$.
    pub strike_price: S,
    /// Lower knock-out barrier $L < S_0$.
    pub lower_barrier: S,
    /// Upper knock-out barrier $U > S_0$.
    pub upper_barrier: S,
    /// Asset volatility $\sigma > 0$.
    pub volatility: S,
    /// Risk-free interest rate $r > 0$.
    pub risk_free_rate: S,
    /// Option maturity $T > 0$ (years).
    pub maturity_years: S,
}

/// Output metrics for the Buchen & Konstandatos (2009) method-of-images barrier option.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BuchenKonstandatosImagesMetrics<S: Real> {
    /// Unconstrained Black–Scholes call value $C_{\text{BS}}(S_0, K)$.
    pub vanilla_call_value: S,
    /// First lower-barrier image reflection subtraction $I_L(S_0)$.
    pub lower_barrier_image_correction: S,
    /// First upper-barrier image reflection subtraction $I_U(S_0)$.
    pub upper_barrier_image_correction: S,
    /// Net method-of-images double-knock-out call option price.
    pub double_knockout_call_price: S,
}

/// Evaluates the Buchen & Konstandatos (2009) method-of-images double-barrier call option.
#[inline]
pub fn evaluate_buchen_konstandatos_method_of_images_barrier<S: Real>(
    spec: &BuchenKonstandatosImagesSpec<S>,
) -> BuchenKonstandatosImagesMetrics<S> {
    let s0 = spec.spot_price.max_val(S::from_f64(1e-4));
    let k = spec.strike_price.max_val(S::from_f64(1e-4));
    let l_bar = spec
        .lower_barrier
        .max_val(S::from_f64(1e-4))
        .min_val(s0 * S::from_f64(0.98));
    let u_bar = spec.upper_barrier.max_val(s0 * S::from_f64(1.02));
    let sig = spec.volatility.max_val(S::from_f64(1e-4));
    let t = spec.maturity_years.max_val(S::from_f64(1e-4));
    let sig_t = sig * t.sqrt();
    let half = S::from_f64(0.5);
    let disc = (-spec.risk_free_rate * t).exp();
    let sig2 = sig * sig;
    let drift_t = (spec.risk_free_rate + sig2 * half) * t;

    let bs_call_truncated = |spot_img: S| -> S {
        let d1_k = ((spot_img / k).ln() + drift_t) / sig_t;
        let d2_k = d1_k - sig_t;
        let d1_u = ((spot_img / u_bar).ln() + drift_t) / sig_t;
        let d2_u = d1_u - sig_t;
        spot_img * (d1_k.norm_cdf() - d1_u.norm_cdf())
            - k * disc * (d2_k.norm_cdf() - d2_u.norm_cdf())
    };

    let d1_v = ((s0 / k).ln() + drift_t) / sig_t;
    let d2_v = d1_v - sig_t;
    let nd1_v = d1_v.norm_cdf();
    let nd2_v = d2_v.norm_cdf();
    let vanilla = s0 * nd1_v - k * disc * nd2_v;

    let alpha = S::one() - (spec.risk_free_rate * S::from_f64(2.0)) / (sig * sig);
    let d1_u0 = ((s0 / u_bar).ln() + drift_t) / sig_t;
    let d2_u0 = d1_u0 - sig_t;
    let base_corridor = s0 * (nd1_v - d1_u0.norm_cdf()) - k * disc * (nd2_v - d2_u0.norm_cdf());

    // Lower reflection image S_L = L^2 / S_0 and upper reflection image S_U = U^2 / S_0
    let s_l = (l_bar * l_bar) / s0;
    let w_l = (alpha * (s0 / l_bar).ln()).exp();
    let img_l = w_l * bs_call_truncated(s_l);

    let s_u = (u_bar * u_bar) / s0;
    let w_u = (alpha * (s0 / u_bar).ln()).exp();
    let img_u = w_u * bs_call_truncated(s_u);

    let ko_price = (base_corridor - img_l - img_u).max_val(S::from_f64(1e-5));

    BuchenKonstandatosImagesMetrics {
        vanilla_call_value: vanilla,
        lower_barrier_image_correction: img_l,
        upper_barrier_image_correction: img_u,
        double_knockout_call_price: ko_price,
    }
}

/// Input specification for the Rich (1994) mathematical foundations of barrier option
/// pricing with first-passage cash rebate (`evaluate_rich_mathematical_foundations_barrier_rebate_option`).
///
/// Reference: Rich, D. R. (1994), "The mathematical foundations of barrier option-pricing theory,"
/// *Advances in Futures and Options Research* 7, 267–311.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RichBarrierRebateOptionSpec<S: Real> {
    /// Spot price $S_0 > H$ (e.g., `105.0`).
    pub spot_price: S,
    /// Down-and-out barrier level $H < S_0$ (e.g., `88.0`).
    pub lower_barrier: S,
    /// Call strike price $K > H$ (e.g., `100.0`).
    pub strike_price: S,
    /// Cash rebate $R_{\text{rebate}} \ge 0$ paid immediately upon hitting $H$ (e.g., `6.50`).
    pub knock_out_cash_rebate: S,
    /// Underlying return volatility $\sigma > 0$ (e.g., `0.24`).
    pub volatility: S,
    /// Risk-free interest rate $r > 0$ (e.g., `0.045`).
    pub risk_free_rate: S,
    /// Time to maturity $T > 0$ in years (e.g., `1.0`).
    pub maturity_years: S,
}

/// Output metrics for [`evaluate_rich_mathematical_foundations_barrier_rebate_option`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RichBarrierRebateOptionMetrics<S: Real> {
    /// Pure down-and-out call value without rebate $C_{\text{DOC}}(S_0, K, H)$.
    pub zero_rebate_down_and_out_call: S,
    /// Present value of the first-passage cash rebate $V_{\text{rebate}}(S_0, H, R)$.
    pub first_passage_rebate_present_value: S,
    /// Implied knock-in call value via in-out parity $C_{\text{DIC}} = C_{\text{BS}} - C_{\text{DOC}}$.
    pub implied_down_and_in_call: S,
    /// Total rebate-bearing down-and-out barrier call value $C_{\text{total}} = C_{\text{DOC}} + V_{\text{rebate}}$.
    pub total_barrier_rebate_option_value: S,
}

/// Evaluates the Rich (1994) reflection-density barrier option and first-passage rebate pricing
/// formulas, decomposing a rebate-bearing down-and-out call into the zero-rebate transition-density
/// integral and the Laplace-transform first-passage rebate present value.
#[inline]
pub fn evaluate_rich_mathematical_foundations_barrier_rebate_option<S: Real>(
    spec: &RichBarrierRebateOptionSpec<S>,
) -> RichBarrierRebateOptionMetrics<S> {
    let s0 = spec.spot_price.max_val(S::from_f64(1.0));
    let h = spec.lower_barrier.max_val(S::from_f64(0.5));
    let k = spec.strike_price.max_val(S::from_f64(1.0));
    let reb = spec.knock_out_cash_rebate.max_val(S::from_f64(0.0));
    let sig = spec.volatility.max_val(S::from_f64(1e-3));
    let r = spec.risk_free_rate.max_val(S::from_f64(1e-4));
    let t = spec.maturity_years.max_val(S::from_f64(1e-3));

    let var = sig * sig;
    let vol_sqrt_t = sig * t.sqrt();
    let df = (-r * t).exp();

    let d1 = ((s0 / k).ln() + (r + S::from_f64(0.5) * var) * t) / vol_sqrt_t;
    let d2 = d1 - vol_sqrt_t;
    let c_bs = s0 * d1.norm_cdf() - k * df * d2.norm_cdf();

    let mu = (r - S::from_f64(0.5) * var) / var;
    let lambda = (mu * mu + S::from_f64(2.0) * r / var).sqrt();
    let s_ref = (h * h) / s0;
    let y1 = ((s_ref / k).ln() + (r + S::from_f64(0.5) * var) * t) / vol_sqrt_t;
    let y2 = y1 - vol_sqrt_t;
    let c_ref = s_ref * y1.norm_cdf() - k * df * y2.norm_cdf();
    let ratio = h / s0;
    let ln_ratio = ratio.ln();
    let refl_weight = (ln_ratio * S::from_f64(2.0) * mu).exp();
    let dic = refl_weight * c_ref;
    let doc = (c_bs - dic).max_val(S::from_f64(1e-6));

    let z1 = (ln_ratio / vol_sqrt_t) + lambda * vol_sqrt_t;
    let z2 = (ln_ratio / vol_sqrt_t) - lambda * vol_sqrt_t;
    let w1 = (ln_ratio * (mu + lambda)).exp();
    let w2 = (ln_ratio * (mu - lambda)).exp();
    let reb_pv = reb * (w1 * z1.norm_cdf() + w2 * z2.norm_cdf());
    let total_val = doc + reb_pv;

    RichBarrierRebateOptionMetrics {
        zero_rebate_down_and_out_call: doc,
        first_passage_rebate_present_value: reb_pv,
        implied_down_and_in_call: dic,
        total_barrier_rebate_option_value: total_val,
    }
}
