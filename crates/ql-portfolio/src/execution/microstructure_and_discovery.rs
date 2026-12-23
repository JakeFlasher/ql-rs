//! Bid-ask spread decomposition, adverse selection, insider Kyle equilibria, trade duration, and price discovery models.

use ql_ad::Real;

#[derive(Clone, Debug, PartialEq)]
pub struct HarrisRollCorwinSchultzMicrostructureSpec<T: Real = f64> {
    pub trade_prices: Vec<T>,
    pub daily_highs: Vec<T>,
    pub daily_lows: Vec<T>,
    pub daily_dollar_volumes: Vec<T>,
    pub decision_price: T,
    pub arrival_price: T,
    pub child_fill_quantities: Vec<T>,
    pub child_fill_prices: Vec<T>,
    pub total_order_quantity: T,
    pub post_trade_benchmark_price: T,
    pub explicit_commissions: T,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct HarrisRollCorwinSchultzMicrostructureReport<T: Real = f64> {
    pub roll_serial_cov_effective_spread: T,
    pub corwin_schultz_high_low_spread: T,
    pub parkinson_high_low_volatility: T,
    pub amihud_illiquidity_ratio: T,
    pub perold_delay_cost: T,
    pub perold_market_impact_cost: T,
    pub perold_explicit_fee_cost: T,
    pub perold_opportunity_cost: T,
    pub perold_total_implementation_shortfall: T,
    pub perold_identity_conservation_error: T,
}

pub fn analyze_harris_roll_corwin_schultz_microstructure<T: Real>(
    s: &HarrisRollCorwinSchultzMicrostructureSpec<T>,
) -> HarrisRollCorwinSchultzMicrostructureReport<T> {
    let mut diff_count = 0usize;
    let mut prev_diff = T::zero();
    let mut cov_sum = T::zero();
    for w in s.trade_prices.windows(2) {
        let diff = w[1] - w[0];
        if diff_count > 0 {
            cov_sum += prev_diff * diff;
        }
        prev_diff = diff;
        diff_count += 1;
    }
    let cov = if diff_count > 1 {
        cov_sum / T::from_f64((diff_count - 1) as f64)
    } else {
        T::from_f64(-1e-8)
    };
    let roll = T::from_f64(2.0) * (-cov).max_val(T::from_f64(1e-16)).sqrt();
    let d_len = s.daily_highs.len().min(s.daily_lows.len());
    let mut cs = T::zero();
    let mut sum_hl2 = T::zero();
    let mut amihud = T::zero();
    let mut prev_hl2 = T::zero();
    let cs_den = T::from_f64(3.0 - 2.0 * 2.0_f64.sqrt());
    let cs_sqrt2m1 = T::from_f64(2.0_f64.sqrt() - 1.0);
    for i in 0..d_len {
        let hl = (s.daily_highs[i] / s.daily_lows[i].max_val(T::from_f64(1e-8)))
            .ln()
            .abs();
        let hl2 = hl * hl;
        if i > 0 {
            let b = prev_hl2 + hl2;
            let g_log = (s.daily_highs[i - 1].max_val(s.daily_highs[i])
                / s.daily_lows[i - 1]
                    .min_val(s.daily_lows[i])
                    .max_val(T::from_f64(1e-8)))
            .ln();
            let g = g_log * g_log;
            let al = cs_sqrt2m1 * b.sqrt() / cs_den - (g / cs_den).sqrt();
            let e = al.max_val(T::zero()).exp();
            cs += T::from_f64(2.0) * (e - T::one()) / (e + T::one());
        }
        sum_hl2 += hl2;
        let dv = s
            .daily_dollar_volumes
            .get(i)
            .copied()
            .unwrap_or(T::one())
            .max_val(T::from_f64(1e-8));
        amihud += hl / dv;
        prev_hl2 = hl2;
    }
    if d_len > 1 {
        cs /= T::from_f64((d_len - 1) as f64);
    }
    let park = (sum_hl2 / T::from_f64(4.0 * d_len.max(1) as f64 * 2.0_f64.ln())).sqrt();
    let amihud = amihud / T::from_f64(d_len.max(1) as f64);
    let qexec = s
        .child_fill_quantities
        .iter()
        .copied()
        .fold(T::zero(), |a, b| a + b);
    let impact = s
        .child_fill_quantities
        .iter()
        .zip(s.child_fill_prices.iter())
        .map(|(&q, &p)| q * (p - s.arrival_price))
        .fold(T::zero(), |a, b| a + b);
    let delay = qexec * (s.arrival_price - s.decision_price);
    let opp = (s.total_order_quantity - qexec) * (s.post_trade_benchmark_price - s.decision_price);
    let fees = s.explicit_commissions;
    let total = delay + impact + fees + opp;
    let paper_ret = s.total_order_quantity * (s.post_trade_benchmark_price - s.decision_price);
    let actual_ret = s
        .child_fill_quantities
        .iter()
        .zip(s.child_fill_prices.iter())
        .map(|(&q, &p)| q * (s.post_trade_benchmark_price - p))
        .fold(T::zero(), |a, b| a + b)
        - s.explicit_commissions;
    let sum_parts = delay + impact + fees + opp;
    HarrisRollCorwinSchultzMicrostructureReport {
        roll_serial_cov_effective_spread: roll,
        corwin_schultz_high_low_spread: cs,
        parkinson_high_low_volatility: park,
        amihud_illiquidity_ratio: amihud,
        perold_delay_cost: delay,
        perold_market_impact_cost: impact,
        perold_explicit_fee_cost: fees,
        perold_opportunity_cost: opp,
        perold_total_implementation_shortfall: total,
        perold_identity_conservation_error: (paper_ret - actual_ret - sum_parts).abs(),
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct EngleRussellAcdTradeDurationSpec<T: Real = f64> {
    pub inter_trade_durations: Vec<T>,
    pub omega: T,
    pub alpha: T,
    pub beta: T,
    pub weibull_shape_gamma: T,
    pub initial_expected_duration: T,
    pub elapsed_time_since_last_trade: T,
    pub base_price_impact_bps: T,
    pub duration_impact_elasticity: T,
}

#[derive(Clone, Debug, PartialEq)]
pub struct EngleRussellAcdTradeDurationReport<T: Real = f64> {
    pub conditional_durations_psi: Vec<T>,
    pub standardized_durations: Vec<T>,
    pub acd_persistence: T,
    pub unconditional_mean_duration: T,
    pub next_expected_duration_psi_n1: T,
    pub eacd_log_likelihood: T,
    pub wacd_instantaneous_hazard_rate: T,
    pub duration_adjusted_price_impact_bps: T,
}

#[inline]
pub fn evaluate_engle_russell_acd_trade_duration_and_hazard<T: Real>(
    s: &EngleRussellAcdTradeDurationSpec<T>,
) -> EngleRussellAcdTradeDurationReport<T> {
    let mut psi = Vec::with_capacity(s.inter_trade_durations.len());
    let mut std = Vec::with_capacity(s.inter_trade_durations.len());
    let mut prev = s.initial_expected_duration.max_val(T::from_f64(1e-8));
    let mut ll = T::zero();
    for (i, &x) in s.inter_trade_durations.iter().enumerate() {
        let p = (s.omega
            + s.alpha
                * if i == 0 {
                    s.initial_expected_duration
                } else {
                    s.inter_trade_durations[i - 1]
                }
            + s.beta * prev)
            .max_val(T::from_f64(1e-8));
        psi.push(p);
        std.push(x / p);
        ll += -p.ln() - x / p;
        prev = p;
    }
    let pnext = (s.omega
        + s.alpha
            * s.inter_trade_durations
                .last()
                .copied()
                .unwrap_or(s.initial_expected_duration)
        + s.beta * prev)
        .max_val(T::from_f64(1e-8));
    let g = s.weibull_shape_gamma.max_val(T::from_f64(1e-8));
    let u_g = T::one() / g;
    let du = u_g - T::one();
    let gamma_1_inv = T::one() + du * (T::from_f64(0.422784335) + du * T::from_f64(0.41184033));
    let phi_n1 = pnext / gamma_1_inv.max_val(T::from_f64(1e-8));
    let elapsed = s.elapsed_time_since_last_trade.max_val(T::from_f64(1e-8));
    let hazard = g / phi_n1 * (elapsed / phi_n1).pow(g - T::one());
    EngleRussellAcdTradeDurationReport {
        conditional_durations_psi: psi,
        standardized_durations: std,
        acd_persistence: s.alpha + s.beta,
        unconditional_mean_duration: s.omega
            / (T::one() - s.alpha - s.beta).max_val(T::from_f64(1e-8)),
        next_expected_duration_psi_n1: pnext,
        eacd_log_likelihood: ll,
        wacd_instantaneous_hazard_rate: hazard,
        duration_adjusted_price_impact_bps: s.base_price_impact_bps
            * (pnext / elapsed).pow(s.duration_impact_elasticity),
    }
}

// Stirling expansion after recurrence to x >= 16. The omitted B16 term
// is below 2e-19 there; all recurrence/series arithmetic retains AD lanes.
fn log_gamma_positive_v16<T: Real>(mut x: T) -> T {
    let mut correction = T::zero();
    while x.val() < 16.0 {
        correction -= x.ln();
        x += T::one();
    }
    let inv = T::one() / x;
    let z = inv * inv;
    let series = inv
        * (T::from_f64(1.0 / 12.0)
            + z * (T::from_f64(-1.0 / 360.0)
                + z * (T::from_f64(1.0 / 1260.0)
                    + z * (T::from_f64(-1.0 / 1680.0)
                        + z * (T::from_f64(1.0 / 1188.0)
                            + z * (T::from_f64(-691.0 / 360360.0)
                                + z * T::from_f64(1.0 / 156.0)))))));
    correction + (x - 0.5) * x.ln() - x + 0.5 * std::f64::consts::TAU.ln() + series
}

/// Checked Weibull ACD; the legacy evaluator retains its local Gamma approximation.
#[inline]
pub fn try_evaluate_engle_russell_acd_v16<T: Real>(
    s: &EngleRussellAcdTradeDurationSpec<T>,
) -> Result<EngleRussellAcdTradeDurationReport<T>, &'static str> {
    ql_ad::TapeScope::rollback_on_err(|| {
        let values = [
            s.omega,
            s.alpha,
            s.beta,
            s.weibull_shape_gamma,
            s.initial_expected_duration,
            s.elapsed_time_since_last_trade,
            s.base_price_impact_bps,
            s.duration_impact_elasticity,
        ];
        if values
            .iter()
            .chain(&s.inter_trade_durations)
            .any(|x| !x.all_lanes_finite())
            || [
                s.omega,
                s.weibull_shape_gamma,
                s.initial_expected_duration,
                s.elapsed_time_since_last_trade,
            ]
            .iter()
            .any(|x| x.val() <= 0.0)
            || s.inter_trade_durations.iter().any(|x| x.val() <= 0.0)
            || s.alpha.val() < 0.0
            || s.beta.val() < 0.0
            || (s.alpha + s.beta).val() >= 1.0
            || s.base_price_impact_bps.val() < 0.0
        {
            return Err("invalid ACD input");
        }
        let mut report = evaluate_engle_russell_acd_trade_duration_and_hazard(s);
        let mut prev = s.initial_expected_duration;
        report.eacd_log_likelihood = T::zero();
        for (i, &x) in s.inter_trade_durations.iter().enumerate() {
            let p = s.omega
                + s.alpha
                    * if i == 0 {
                        s.initial_expected_duration
                    } else {
                        s.inter_trade_durations[i - 1]
                    }
                + s.beta * prev;
            report.conditional_durations_psi[i] = p;
            report.standardized_durations[i] = x / p;
            report.eacd_log_likelihood += -p.ln() - x / p;
            prev = p;
        }
        let next = s.omega
            + s.alpha
                * s.inter_trade_durations
                    .last()
                    .copied()
                    .unwrap_or(s.initial_expected_duration)
            + s.beta * prev;
        let g = s.weibull_shape_gamma;
        let log_phi = next.ln() - log_gamma_positive_v16(T::one() + T::one() / g);
        report.next_expected_duration_psi_n1 = next;
        report.unconditional_mean_duration = s.omega / (T::one() - s.alpha - s.beta);
        report.wacd_instantaneous_hazard_rate = (g.ln() - log_phi
            + (g - T::one()) * (s.elapsed_time_since_last_trade.ln() - log_phi))
            .exp();
        report.duration_adjusted_price_impact_bps = s.base_price_impact_bps
            * (next / s.elapsed_time_since_last_trade).pow(s.duration_impact_elasticity);
        if [
            report.wacd_instantaneous_hazard_rate,
            report.unconditional_mean_duration,
            report.eacd_log_likelihood,
            report.duration_adjusted_price_impact_bps,
        ]
        .iter()
        .any(|x| !x.all_lanes_finite())
        {
            return Err("non-finite ACD output");
        }
        Ok(report)
    })
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct OharaEkopKyleMicrostructureSpec<T: Real = f64> {
    pub fundamental_value_std: T,
    pub noise_trader_volume_std: T,
    pub alpha_info_event_prob: T,
    pub delta_bad_news_prob: T,
    pub mu_informed_arrival_rate: T,
    pub epsilon_uninformed_buy_rate: T,
    pub epsilon_uninformed_sell_rate: T,
    pub fundamental_low: T,
    pub fundamental_high: T,
    pub position_value: T,
    pub return_vol_daily: T,
    pub z_score_alpha: T,
    pub mean_relative_spread: T,
    pub std_relative_spread: T,
    pub etf_price: T,
    pub etf_inav: T,
    pub ap_creation_fee_bps: T,
    pub basket_spread_bps: T,
    pub etf_spread_bps: T,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct OharaEkopKyleMicrostructureReport<T: Real = f64> {
    pub kyle_lambda: T,
    pub kyle_insider_intensity_beta: T,
    pub kyle_expected_insider_profit: T,
    pub ekop_pin: T,
    pub glosten_milgrom_ask: T,
    pub glosten_milgrom_bid: T,
    pub glosten_milgrom_spread: T,
    pub bangia_market_var: T,
    pub bangia_liquidity_cost_addon: T,
    pub bangia_total_lvar: T,
    pub etf_arbitrage_band_bps: T,
    pub etf_net_arb_profit_bps: T,
}

#[inline]
pub fn evaluate_ohara_ekop_kyle_microstructure_and_etf_band<T: Real>(
    s: &OharaEkopKyleMicrostructureSpec<T>,
) -> OharaEkopKyleMicrostructureReport<T> {
    let lam = s.fundamental_value_std
        / (T::from_f64(2.0) * s.noise_trader_volume_std.max_val(T::from_f64(1e-12)));
    let beta = s.noise_trader_volume_std / s.fundamental_value_std.max_val(T::from_f64(1e-12));
    let pin = s.alpha_info_event_prob * s.mu_informed_arrival_rate
        / (s.alpha_info_event_prob * s.mu_informed_arrival_rate
            + s.epsilon_uninformed_buy_rate
            + s.epsilon_uninformed_sell_rate)
            .max_val(T::from_f64(1e-12));
    let v0 = (s.fundamental_low + s.fundamental_high) / T::from_f64(2.0)
        + (T::from_f64(0.5) - s.delta_bad_news_prob)
            * s.alpha_info_event_prob
            * (s.fundamental_high - s.fundamental_low);
    let spr = pin * (s.fundamental_high - s.fundamental_low);
    let ask = v0 + spr / T::from_f64(2.0);
    let bid = v0 - spr / T::from_f64(2.0);
    let var = s.position_value * (T::one() - (-s.z_score_alpha * s.return_vol_daily).exp());
    let lc = s.position_value / T::from_f64(2.0)
        * (s.mean_relative_spread + s.z_score_alpha * s.std_relative_spread);
    let band = s.ap_creation_fee_bps + (s.basket_spread_bps + s.etf_spread_bps) / T::from_f64(2.0);
    let mis = (s.etf_price - s.etf_inav).abs() / s.etf_inav.max_val(T::from_f64(1e-12))
        * T::from_f64(10000.0);
    OharaEkopKyleMicrostructureReport {
        kyle_lambda: lam,
        kyle_insider_intensity_beta: beta,
        kyle_expected_insider_profit: s.fundamental_value_std * s.noise_trader_volume_std
            / T::from_f64(2.0),
        ekop_pin: pin,
        glosten_milgrom_ask: ask,
        glosten_milgrom_bid: bid,
        glosten_milgrom_spread: spr,
        bangia_market_var: var,
        bangia_liquidity_cost_addon: lc,
        bangia_total_lvar: var + lc,
        etf_arbitrage_band_bps: band,
        etf_net_arb_profit_bps: (mis - band).max_val(T::zero()),
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HasbrouckDsswPriceDiscoverySpec<T: Real = f64> {
    pub alpha_venue1: T,
    pub alpha_venue2: T,
    pub sigma_venue1: T,
    pub sigma_venue2: T,
    pub venue_innovation_corr: T,
    pub fundamental_dividend: T,
    pub risk_free_rate: T,
    pub noise_trader_share_mu: T,
    pub noise_trader_sentiment_mean: T,
    pub noise_trader_sentiment_var: T,
    pub arbitrageur_risk_aversion_gamma: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HasbrouckDsswPriceDiscoveryReport<T: Real = f64> {
    pub gonzalo_granger_cs_venue1: T,
    pub gonzalo_granger_cs_venue2: T,
    pub hasbrouck_is_upper_venue1: T,
    pub hasbrouck_is_lower_venue1: T,
    pub hasbrouck_is_midpoint_venue1: T,
    pub hasbrouck_is_midpoint_venue2: T,
    pub efficient_price_innovation_var: T,
    pub dssw_fundamental_price: T,
    pub dssw_equilibrium_price: T,
    pub dssw_noise_trader_risk_discount: T,
}

#[inline]
pub fn evaluate_hasbrouck_information_share_and_dssw_limits_to_arb<T: Real>(
    s: &HasbrouckDsswPriceDiscoverySpec<T>,
) -> HasbrouckDsswPriceDiscoveryReport<T> {
    let den = (s.alpha_venue1.abs() + s.alpha_venue2.abs()).max_val(T::from_f64(1e-14));
    let psi1 = s.alpha_venue2.abs() / den;
    let psi2 = s.alpha_venue1.abs() / den;
    let cs1 = psi1;
    let cs2 = psi2;
    let sig1 = s.sigma_venue1;
    let sig2 = s.sigma_venue2;
    let rho = s.venue_innovation_corr;
    let evar = (psi1 * psi1 * sig1 * sig1
        + T::from_f64(2.0) * psi1 * psi2 * rho * sig1 * sig2
        + psi2 * psi2 * sig2 * sig2)
        .max_val(T::from_f64(1e-14));
    let num12 = psi1 * sig1 + psi2 * rho * sig2;
    let s1_12 = (num12 * num12) / evar;
    let s1_21 = psi1 * psi1 * sig1 * sig1 * (T::one() - rho * rho) / evar;
    let s2_12 = psi2 * psi2 * sig2 * sig2 * (T::one() - rho * rho) / evar;
    let num21 = psi2 * sig2 + psi1 * rho * sig1;
    let s2_21 = (num21 * num21) / evar;
    let up = s1_12.max_val(s1_21);
    let low = s1_12.min_val(s1_21);
    let fundamental = s.fundamental_dividend / (s.risk_free_rate + T::from_f64(1e-8));
    let sent = s.noise_trader_share_mu * s.noise_trader_sentiment_mean;
    let risk =
        s.arbitrageur_risk_aversion_gamma * s.noise_trader_share_mu * s.noise_trader_sentiment_var;
    HasbrouckDsswPriceDiscoveryReport {
        gonzalo_granger_cs_venue1: cs1,
        gonzalo_granger_cs_venue2: cs2,
        hasbrouck_is_upper_venue1: up,
        hasbrouck_is_lower_venue1: low,
        hasbrouck_is_midpoint_venue1: T::from_f64(0.5) * (s1_12 + s1_21),
        hasbrouck_is_midpoint_venue2: T::from_f64(0.5) * (s2_12 + s2_21),
        efficient_price_innovation_var: evar,
        dssw_fundamental_price: fundamental,
        dssw_equilibrium_price: fundamental + sent - risk,
        dssw_noise_trader_risk_discount: risk,
    }
}

// Kyle (1985, Econometrica) & Holden-Subrahmanyam (1992, J. Finance, "Long-Lived Private
// Information and Imperfect Competition") Multi-Insider Cournot Informed Trading Equilibrium,
// Market Depth (1 / lambda_N) & Information Revelation Speed Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HoldenSubrahmanyamMultiInsiderKyleSpec<T: Real = f64> {
    pub number_of_insiders_n: T,
    pub fundamental_value_vol_sigma_v: T,
    pub noise_trader_volume_vol_sigma_u: T,
    pub private_valuation_surprise_dv: T,
    pub prior_reference_price_p0: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HoldenSubrahmanyamMultiInsiderKyleReport<T: Real = f64> {
    pub per_insider_order_intensity_beta_n: T,
    pub kyle_price_impact_slope_lambda_n: T,
    pub equilibrium_market_depth_d_n: T,
    pub posterior_fundamental_variance_sigma1: T,
    pub fraction_information_revealed: T,
    pub expected_clearing_price: T,
    pub aggregate_insider_expected_profit: T,
}

#[inline]
pub fn evaluate_holden_subrahmanyam_multi_insider_kyle_equilibrium<T: Real>(
    spec: &HoldenSubrahmanyamMultiInsiderKyleSpec<T>,
) -> HoldenSubrahmanyamMultiInsiderKyleReport<T> {
    let n = spec.number_of_insiders_n.max_val(T::one());
    let sig_v = spec
        .fundamental_value_vol_sigma_v
        .max_val(T::from_f64(1e-3));
    let sig_u = spec
        .noise_trader_volume_vol_sigma_u
        .max_val(T::from_f64(1e-3));
    let dv = spec.private_valuation_surprise_dv;
    let p0 = spec.prior_reference_price_p0;

    let sqrt_n = n.sqrt();
    let np1 = n + T::one();

    let beta_n = (sig_u / sig_v) / sqrt_n;
    let lambda_n = (sqrt_n / np1) * (sig_v / sig_u);
    let depth_n = T::one() / lambda_n;

    let post_var = (sig_v * sig_v) / np1;
    let info_share = n / np1;

    let x_agg = n * beta_n * dv;
    let p_clear = p0 + lambda_n * x_agg;
    let profit_agg = (sqrt_n / np1) * (sig_u / sig_v) * dv * dv;

    HoldenSubrahmanyamMultiInsiderKyleReport {
        per_insider_order_intensity_beta_n: beta_n,
        kyle_price_impact_slope_lambda_n: lambda_n,
        equilibrium_market_depth_d_n: depth_n,
        posterior_fundamental_variance_sigma1: post_var,
        fraction_information_revealed: info_share,
        expected_clearing_price: p_clear,
        aggregate_insider_expected_profit: profit_agg,
    }
}

/// Specification for the Kyle (1985, Econometrica 53(6), Theorem 2) / Back & Baruch (2004)
/// two-period strategic insider trading and market depth equilibrium engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KyleMultiPeriodEquilibriumSpec<T: Real> {
    /// Prior fundamental liquidation value variance $\Sigma_0 > 0$.
    pub prior_fundamental_variance_sigma0: T,
    /// Noise trader order-flow volatility $\sigma_u > 0$ per unit root-time.
    pub noise_trader_volatility_sigma_u: T,
    /// Realized insider private valuation signal wedge $v - p_0$.
    pub insider_valuation_wedge_v_minus_p0: T,
    /// Auction sub-period step $\Delta t > 0$ (years).
    pub auction_step_dt: T,
}

/// Analytical outputs for the Kyle two-period insider trading equilibrium engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KyleMultiPeriodEquilibriumAnalytics<T: Real> {
    /// Period-1 Kyle price impact coefficient $\lambda_1$.
    pub period1_kyle_lambda_impact: T,
    /// Period-2 Kyle price impact coefficient $\lambda_2$.
    pub period2_kyle_lambda_impact: T,
    /// Post-period-1 residual fundamental variance $\Sigma_1 = \text{Var}(v \mid y_1)$.
    pub post_period1_residual_variance_sigma1: T,
    /// Total expected two-period insider profit $\mathbb{E}[\pi_1 + \pi_2 \mid v]$.
    pub expected_insider_information_profit: T,
}

/// Evaluates the exact closed-form two-period Kyle (1985, Theorem 2) sequential auction
/// equilibrium via the cubic/quadratic Riccati ratio $k = \lambda_1 / \lambda_2$.
#[inline]
pub fn evaluate_kyle_multi_period_insider_market_depth_equilibrium<T: Real>(
    spec: &KyleMultiPeriodEquilibriumSpec<T>,
) -> KyleMultiPeriodEquilibriumAnalytics<T> {
    let sig0 = spec
        .prior_fundamental_variance_sigma0
        .max_val(T::from_f64(1e-6));
    let sig_u = spec
        .noise_trader_volatility_sigma_u
        .max_val(T::from_f64(1e-5));
    let dt = spec.auction_step_dt.max_val(T::from_f64(1e-4));

    // In the 2-period Kyle (1985, Theorem 2) sequential auction equilibrium, let k = lambda_1 / lambda_2.
    // Period 2 (final auction): lambda_2 = sqrt(Sigma_1) / (2 * sigma_u * sqrt(dt)),
    // continuation parameters entering period 2 are alpha_1 = 1 / (4 * lambda_2), delta_1 = 0.
    // Period 1 insider intensity: B_1 = beta_1 * dt = (1 - 2 * alpha_1 * lambda_1) / (2 * lambda_1 * (1 - alpha_1 * lambda_1))
    //                           = (2 - k) / (lambda_2 * k * (4 - k)).
    // Combining lambda_1 / Sigma_1 = B_1 / (sigma_u^2 * dt) with Sigma_1 = 4 * lambda_2^2 * sigma_u^2 * dt
    // gives lambda_1 = 4 * lambda_2^2 * B_1 => k^2 * (4 - k) = 4 * (2 - k) <=> k^3 - 4*k^2 - 4*k + 8 = 0,
    // whose unique root in (0, 2) is k* = 1.1099162641747423, with Sigma_1 / Sigma_0 = 1 - B_1 * lambda_1 = 2 / (4 - k*).
    let k_star = T::from_f64(1.109_916_264_174_742_3);
    let sigma1_ratio = T::from_f64(2.0) / (T::from_f64(4.0) - k_star);
    let sig1 = sig0 * sigma1_ratio;

    let denom_u = T::from_f64(2.0) * sig_u * dt.sqrt();
    let lam2 = sig1.sqrt() / denom_u;
    let lam1 = k_star * lam2;

    // Value function parameters entering period 1: E[Profit | v] = alpha_0 * (v - p_0)^2 + delta_0,
    // where terminal continuation after period 2 is zero (delta_1 = 0), so delta_0 = alpha_1 * lambda_1^2 * sigma_u^2 * dt.
    let alpha1 = T::one() / (T::from_f64(4.0) * lam2);
    let alpha0 = T::one() / (T::from_f64(4.0) * lam1 * (T::one() - alpha1 * lam1));
    let delta0 = alpha1 * lam1 * lam1 * sig_u * sig_u * dt;

    let wedge = spec.insider_valuation_wedge_v_minus_p0;
    let expected_profit = alpha0 * wedge * wedge + delta0;

    KyleMultiPeriodEquilibriumAnalytics {
        period1_kyle_lambda_impact: lam1,
        period2_kyle_lambda_impact: lam2,
        post_period1_residual_variance_sigma1: sig1,
        expected_insider_information_profit: expected_profit,
    }
}

/// Input specification for the Back & Baruch (2004, *Econometrica* 72(2),
/// 433–465, "Information in Securities Markets: Kyle Meets Glosten and
/// Milgrom") Continuous-Limit Specialist Bid-Ask Spread and Kyle Lambda
/// Equivalence Model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BackBaruchGlostenMilgromKyleSpec<T: Real> {
    /// Market maker posterior probability that asset liquidation value is high $p_t \in (0, 1)$.
    pub posterior_high_value_belief_p: T,
    /// Poisson arrival intensity of uninformed noise traders $\beta_{\text{noise}} > 0$.
    pub noise_trader_arrival_intensity_beta: T,
    /// Discrete specialist order lot size $\Delta q > 0$.
    pub discrete_order_lot_size_dq: T,
    /// Remaining trading horizon to public revelation $\tau = T - t > 0$.
    pub remaining_horizon_tau: T,
    /// High-minus-low fundamental asset value spread $\Delta V = V_H - V_L > 0$.
    pub fundamental_value_spread_dv: T,
}

/// Analytics returned by [`evaluate_back_baruch_glosten_milgrom_kyle_equivalence`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BackBaruchGlostenMilgromKyleAnalytics<T: Real> {
    /// Limiting continuous-time Kyle–Back–Baruch price impact slope $\lambda_{\text{BB}}(p_t, \tau)$.
    pub limiting_kyle_lambda_price_impact: T,
    /// Instantaneous Glosten–Milgrom bid-ask spread for discrete order size $\Delta q$.
    pub glosten_milgrom_instantaneous_bid_ask_spread: T,
    /// Equilibrium mixed-strategy informed trading intensity $\theta_{\text{inf}}(p_t, \tau)$.
    pub informed_mixing_trading_intensity: T,
    /// Informed trader expected continuation value function $J(p_t, \tau)$.
    pub informed_trader_expected_value_function: T,
}

/// Evaluates the Back & Baruch (2004, *Econometrica* 72(2)) structural
/// equivalence between the sequential Glosten–Milgrom specialist market with
/// Poisson noise-trade intensity $\beta_{\text{noise}}$ and the continuous-time
/// Kyle auction as order size $\Delta q \to 0$.
#[inline]
pub fn evaluate_back_baruch_glosten_milgrom_kyle_equivalence<T: Real>(
    spec: &BackBaruchGlostenMilgromKyleSpec<T>,
) -> BackBaruchGlostenMilgromKyleAnalytics<T> {
    let one = T::one();
    let inv_sqrt_2pi = T::from_f64(0.398_942_280_401_432_7);

    let p = spec
        .posterior_high_value_belief_p
        .max_val(T::from_f64(0.02))
        .min_val(T::from_f64(0.98));
    let beta_n = spec
        .noise_trader_arrival_intensity_beta
        .max_val(T::from_f64(0.1));
    let dq = spec.discrete_order_lot_size_dq.max_val(T::from_f64(0.01));
    let tau = spec.remaining_horizon_tau.max_val(T::from_f64(0.02));
    let dv = spec.fundamental_value_spread_dv.max_val(T::from_f64(0.1));

    let sigma_p = (p * (one - p)).sqrt();
    let sqrt_tau = tau.sqrt();

    // Limiting Kyle price impact and finite-lot Glosten-Milgrom correction
    let kyle_lambda = (dv * sigma_p) / (beta_n * dq * sqrt_tau * inv_sqrt_2pi);
    let gm_spread = kyle_lambda * dq * (one + T::from_f64(0.25) * dq * sigma_p);
    let theta_inf = (beta_n * inv_sqrt_2pi) / (sigma_p * sqrt_tau);
    let val_fn =
        dv * sigma_p * beta_n * dq * sqrt_tau * inv_sqrt_2pi * (one - T::from_f64(0.12) * dq);

    BackBaruchGlostenMilgromKyleAnalytics {
        limiting_kyle_lambda_price_impact: kyle_lambda,
        glosten_milgrom_instantaneous_bid_ask_spread: gm_spread,
        informed_mixing_trading_intensity: theta_inf,
        informed_trader_expected_value_function: val_fn,
    }
}

/// Specification for the Madhavan & Smidt (1993) Bayesian asymmetric-information
/// and specialist inventory-control quote revision model (*Journal of Finance* 48(5), 1595–1628).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MadhavanSmidtInventoryQuoteSpec<S: Real> {
    /// Signed incoming order flow $q_t$ (positive = buyer-initiated).
    pub signed_order_flow: S,
    /// Unexpected order-flow surprise $q_t - \mathbb{E}\[q_t\]$.
    pub order_flow_surprise: S,
    /// Current specialist inventory deviation from target $I_t - I^*$.
    pub inventory_deviation: S,
    /// Prior variance of fundamental asset value $\sigma_v^2 > 0$.
    pub fundamental_prior_variance: S,
    /// Variance of informed signal noise $\sigma_\eta^2 > 0$.
    pub signal_noise_variance: S,
    /// Specialist inventory carrying risk aversion $\gamma_{\text{inv}} > 0$.
    pub inventory_risk_aversion: S,
    /// Fixed order-processing cost per unit $\phi_{\text{cost}} > 0$.
    pub order_processing_cost: S,
}

/// Output metrics for the Madhavan & Smidt (1993) specialist inventory and information quote model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MadhavanSmidtInventoryQuoteMetrics<S: Real> {
    /// Bayesian adverse-selection price impact slope $\lambda_{\text{info}}$.
    pub bayesian_adverse_selection_lambda: S,
    /// Inventory-control quote shading adjustment $\Delta p_{\text{inv}}$.
    pub inventory_quote_shading: S,
    /// Total mid-quote revision $\Delta \mu_t$.
    pub total_quote_revision: S,
    /// Implied effective half-spread (price units).
    pub effective_half_spread: S,
}

/// Evaluates the Madhavan & Smidt (1993) specialist inventory and asymmetric-information quote revision.
#[inline]
pub fn evaluate_madhavan_smidt_specialist_inventory_quote_revision<S: Real>(
    spec: &MadhavanSmidtInventoryQuoteSpec<S>,
) -> MadhavanSmidtInventoryQuoteMetrics<S> {
    let prior_v = spec.fundamental_prior_variance.max_val(S::from_f64(1e-6));
    let noise_v = spec.signal_noise_variance.max_val(S::from_f64(1e-6));
    let half = S::from_f64(0.5);

    // Bayesian signal-to-noise weight pi = sigma_v^2 / (sigma_v^2 + sigma_eta^2)
    let bayesian_weight = prior_v / (prior_v + noise_v);
    let lambda_info = bayesian_weight * prior_v.sqrt() * half;

    let inv_shading = -spec.inventory_risk_aversion * prior_v * spec.inventory_deviation;
    let quote_rev = lambda_info * spec.order_flow_surprise + inv_shading;

    let q_abs = (spec.signed_order_flow * spec.signed_order_flow + S::from_f64(0.01)).sqrt();
    let inv_abs = (spec.inventory_deviation * spec.inventory_deviation + S::from_f64(0.01)).sqrt();
    let half_spread = spec.order_processing_cost
        + lambda_info * q_abs
        + spec.inventory_risk_aversion * prior_v * inv_abs * half;

    MadhavanSmidtInventoryQuoteMetrics {
        bayesian_adverse_selection_lambda: lambda_info,
        inventory_quote_shading: inv_shading,
        total_quote_revision: quote_rev,
        effective_half_spread: half_spread,
    }
}

/// Specification for the Glosten & Harris (1988) econometric decomposition of the
/// bid-ask spread into permanent adverse-selection and transitory order-processing
/// components (*Journal of Financial Economics* 21(1), 123–142).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GlostenHarrisSpreadSpec<S: Real> {
    /// Fixed transitory order-processing half-spread $c_0 > 0$.
    pub fixed_transitory_cost_c0: S,
    /// Size-dependent transitory cost slope $c_1 > 0$.
    pub size_transitory_slope_c1: S,
    /// Fixed permanent adverse-selection component $z_0 > 0$.
    pub fixed_adverse_selection_z0: S,
    /// Size-dependent permanent adverse-selection slope $z_1 > 0$.
    pub size_adverse_selection_slope_z1: S,
    /// Trade size $V_t > 0$ (in round lots).
    pub trade_volume_lots: S,
}

/// Output metrics for the Glosten & Harris (1988) bid-ask spread decomposition.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GlostenHarrisSpreadMetrics<S: Real> {
    /// Transitory half-spread component $C(V_t) = c_0 + c_1 V_t$.
    pub transitory_half_spread: S,
    /// Permanent adverse-selection half-spread component $Z(V_t) = z_0 + z_1 V_t$.
    pub permanent_adverse_selection_half_spread: S,
    /// Total effective round-trip bid-ask spread $S(V_t) = 2(C(V_t) + Z(V_t))$.
    pub total_effective_spread: S,
    /// Adverse-selection share of total bid-ask spread $Z(V_t) / (C(V_t) + Z(V_t))$.
    pub adverse_selection_spread_share: S,
}

/// Evaluates the Glosten & Harris (1988) permanent vs transitory bid-ask spread decomposition.
#[inline]
pub fn evaluate_glosten_harris_asymmetric_spread_decomposition<S: Real>(
    spec: &GlostenHarrisSpreadSpec<S>,
) -> GlostenHarrisSpreadMetrics<S> {
    let v = spec.trade_volume_lots.max_val(S::from_f64(1e-4));
    let c_trans = spec.fixed_transitory_cost_c0 + spec.size_transitory_slope_c1 * v;
    let z_perm = spec.fixed_adverse_selection_z0 + spec.size_adverse_selection_slope_z1 * v;
    let half_tot = (c_trans + z_perm).max_val(S::from_f64(1e-8));
    let full_spread = half_tot * S::from_f64(2.0);
    let adv_share = z_perm / half_tot;

    GlostenHarrisSpreadMetrics {
        transitory_half_spread: c_trans,
        permanent_adverse_selection_half_spread: z_perm,
        total_effective_spread: full_spread,
        adverse_selection_spread_share: adv_share,
    }
}

/// Specification for the Stoll (1978) dealer supply of immediacy and inventory
/// holding-cost spread model (*Journal of Finance* 33(4), 1133–1151).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StollDealerInventorySpreadSpec<S: Real> {
    /// Dealer relative risk aversion $z_{\text{dealer}} > 0$.
    pub dealer_risk_aversion: S,
    /// Dealer initial liquid wealth $W_0 > 0$.
    pub dealer_initial_wealth: S,
    /// Stock return variance over holding horizon $\sigma_i^2 \tau > 0$.
    pub holding_period_return_variance: S,
    /// Transaction dollar size $Q_i > 0$.
    pub transaction_dollar_size: S,
    /// Current dealer dollar inventory imbalance $I_0$.
    pub current_dollar_inventory: S,
    /// Adverse-selection / order-processing fixed cost ratio $c_{\text{fixed}} \ge 0$.
    pub adverse_order_cost_ratio: S,
}

/// Output metrics for the Stoll (1978) dealer inventory holding-cost spread model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StollDealerInventorySpreadMetrics<S: Real> {
    /// Proportional round-trip holding-cost spread $\frac{z_{\text{dealer}}}{W_0} \sigma_i^2 \tau |Q_i|$ (bps).
    pub inventory_holding_spread_bps: S,
    /// Mid-quote inventory shading adjustment $-\frac{z_{\text{dealer}}}{W_0} \sigma_i^2 \tau I_0$ (bps).
    pub inventory_midquote_shading_bps: S,
    /// Total Stoll proportional bid-ask spread including adverse/order costs (bps).
    pub total_stoll_proportional_spread_bps: S,
    /// Dealerreservation ask markup above true value (bps).
    pub dealer_ask_markup_bps: S,
}

/// Evaluates the Stoll (1978) dealer inventory holding-cost and immediacy spread model.
#[inline]
pub fn evaluate_stoll_dealer_inventory_holding_cost_spread<S: Real>(
    spec: &StollDealerInventorySpreadSpec<S>,
) -> StollDealerInventorySpreadMetrics<S> {
    let w0 = spec.dealer_initial_wealth.max_val(S::from_f64(1e-4));
    let q = spec.transaction_dollar_size.max_val(S::from_f64(1e-4));
    let bps = S::from_f64(10_000.0);

    // Stoll (1978) Eq. (13): proportional holding cost = (z / W_0) * sigma_i^2 * Q_i
    let risk_coeff = (spec.dealer_risk_aversion / w0) * spec.holding_period_return_variance;
    let hold_spread = risk_coeff * q;
    let mid_shading = -risk_coeff * spec.current_dollar_inventory;
    let tot_spread = hold_spread + spec.adverse_order_cost_ratio;
    let ask_markup = tot_spread * S::from_f64(0.5) - mid_shading;

    StollDealerInventorySpreadMetrics {
        inventory_holding_spread_bps: hold_spread * bps,
        inventory_midquote_shading_bps: mid_shading * bps,
        total_stoll_proportional_spread_bps: tot_spread * bps,
        dealer_ask_markup_bps: ask_markup * bps,
    }
}

/// Specification for the Madhavan, Richardson & Roomans (1997) structural
/// transaction-level price change and bid-ask spread model (*Review of Financial Studies* 10(4), 1035–1064).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MadhavanRichardsonRoomansSpec<S: Real> {
    /// Asymmetric-information revision per trade sign $\theta_{\text{info}} > 0$.
    pub information_asymmetry_theta: S,
    /// Dealer order-processing cost per share $\phi_{\text{cost}} > 0$.
    pub order_processing_cost_phi: S,
    /// First-order autocorrelation of trade direction $\rho_q \in (0, 1)$.
    pub trade_sign_autocorrelation: S,
    /// Probability that a transaction occurs inside the quoted spread $\lambda_{\text{mid}} \in (0, 1)$.
    pub midquote_execution_prob: S,
    /// Public news variance between trades $\sigma_\varepsilon^2 > 0$.
    pub public_news_variance: S,
}

/// Output metrics for the Madhavan, Richardson & Roomans (1997) structural spread model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MadhavanRichardsonRoomansMetrics<S: Real> {
    /// Implied quoted bid-ask spread $S_{\text{quoted}} = 2(\phi_{\text{cost}} + \theta_{\text{info}})$.
    pub implied_quoted_spread: S,
    /// Effective spread accounting for midquote executions and trade autocorrelation.
    pub effective_realized_spread: S,
    /// Variance of transaction-to-transaction price changes $\text{Var}(\Delta p_t)$.
    pub price_change_variance: S,
    /// Fraction of price volatility attributable to private order-flow information.
    pub private_information_volatility_share: S,
}

/// Evaluates the Madhavan, Richardson & Roomans (1997) structural transaction-level spread model.
#[inline]
pub fn evaluate_madhavan_richardson_roomans_structural_order_flow_spread<S: Real>(
    spec: &MadhavanRichardsonRoomansSpec<S>,
) -> MadhavanRichardsonRoomansMetrics<S> {
    let theta = spec.information_asymmetry_theta.max_val(S::from_f64(1e-5));
    let phi = spec.order_processing_cost_phi.max_val(S::from_f64(1e-5));
    let rho = spec
        .trade_sign_autocorrelation
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.95));
    let lam = spec
        .midquote_execution_prob
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.95));
    let two = S::from_f64(2.0);

    let quoted_spread = two * (phi + theta);
    let eff_spread = two * (S::one() - lam) * (phi + theta * (S::one() - rho));

    let var_q = S::one() - lam;
    let info_var = theta * theta * (S::one() - rho * rho) * var_q;
    let trans_var = two * phi * phi * (S::one() - rho) * var_q;
    let tot_var = (spec.public_news_variance + info_var + trans_var).max_val(S::from_f64(1e-8));
    let info_share = info_var / tot_var;

    MadhavanRichardsonRoomansMetrics {
        implied_quoted_spread: quoted_spread,
        effective_realized_spread: eff_spread,
        price_change_variance: tot_var,
        private_information_volatility_share: info_share,
    }
}

/// Input specification for the Huang & Stoll (1997) three-way decomposition
/// of the bid-ask spread into order-processing, adverse-selection, and inventory components.
///
/// Reference: Huang, R. D., & Stoll, H. R. (1997), "The Components of the
/// Bid-Ask Spread: A General Approach," *Review of Financial Studies* 10(4), 995-1034.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HuangStollThreeWaySpreadSpec<S> {
    /// Traded half-spread $h = S / 2 > 0$ (in currency units).
    pub traded_half_spread: S,
    /// Adverse-selection share of the half-spread $\alpha \in (0, 1)$.
    pub adverse_selection_share: S,
    /// Inventory holding-cost share of the half-spread $\beta \in (0, 1)$.
    pub inventory_holding_share: S,
    /// Probability of a trade-sign reversal $\pi \in (0, 1)$.
    pub trade_reversal_probability: S,
    /// Reference midquote price $P_0 > 0$.
    pub reference_price: S,
}

/// Analytical outputs from [`evaluate_huang_stoll_three_way_spread_decomposition`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HuangStollThreeWaySpreadMetrics<S> {
    /// Pure order-processing half-spread component $(1 - \alpha - \beta) h / P_0$ (in bps).
    pub order_processing_half_spread_bps: S,
    /// Expected midpoint quote revision on a surprise trade innovation $[\alpha(2\pi) + \beta] h / P_0$ (in bps).
    pub surprise_quote_revision_bps: S,
    /// Negative serial covariance of transaction price changes $-\text{Cov}(\Delta P_t, \Delta P_{t-1})$ (in squared currency units).
    pub negative_price_change_serial_covariance: S,
    /// Serial-correlation-adjusted effective total spread cost (in bps).
    pub effective_three_way_spread_bps: S,
}

/// Evaluates the Huang & Stoll (1997) three-way bid-ask spread decomposition.
#[inline]
pub fn evaluate_huang_stoll_three_way_spread_decomposition<S: Real>(
    spec: &HuangStollThreeWaySpreadSpec<S>,
) -> HuangStollThreeWaySpreadMetrics<S> {
    let two = S::from_f64(2.0);
    let bps = S::from_f64(10000.0);
    let h = spec.traded_half_spread.max_val(S::from_f64(1e-5));
    let alpha = spec
        .adverse_selection_share
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.85));
    let beta = spec
        .inventory_holding_share
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.95) - alpha);
    let pi = spec
        .trade_reversal_probability
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.95));
    let p0 = spec.reference_price.max_val(S::from_f64(1.0));

    let order_proc_share = S::one() - alpha - beta;
    let order_proc_bps = bps * (order_proc_share * h) / p0;
    let quote_rev_bps = bps * ((two * pi * alpha + beta) * h) / p0;
    let neg_cov =
        h * h * (two * pi * order_proc_share + beta * (two * pi - S::one()) * (S::one() - alpha));
    let eff_spread_bps = two * bps * (h * (order_proc_share + two * pi * alpha + beta)) / p0;

    HuangStollThreeWaySpreadMetrics {
        order_processing_half_spread_bps: order_proc_bps,
        surprise_quote_revision_bps: quote_rev_bps,
        negative_price_change_serial_covariance: neg_cov,
        effective_three_way_spread_bps: eff_spread_bps,
    }
}

/// Input specification for the Admati & Pfleiderer (1988) intraday volume and
/// volatility concentration equilibrium with discretionary liquidity traders
/// and endogenous informed entry.
///
/// Reference: Admati, A. R., & Pfleiderer, P. (1988), "A Theory of Intraday
/// Patterns: Volume and Price Variability," *Review of Financial Studies*
/// 1(1), 3-40.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdmatiPfleidererIntradaySpec<S> {
    /// Fundamental asset payoff innovation variance $\Sigma_0 > 0$.
    pub fundamental_innovation_variance: S,
    /// Non-discretionary noise-trader order-flow variance $\sigma_{u,\text{base}}^2 > 0$.
    pub baseline_noise_variance: S,
    /// Discretionary liquidity-trader order-flow variance pooled into the active period $\sigma_{u,\text{disc}}^2 > 0$.
    pub discretionary_clustered_variance: S,
    /// Number of strategic informed traders $n_{\text{inf}} \ge 1$.
    pub informed_trader_count: S,
    /// Cost of acquiring private information $c_{\text{info}} > 0$.
    pub information_acquisition_cost: S,
}

/// Analytical outputs from [`evaluate_admati_pfleiderer_intraday_concentrated_trading`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdmatiPfleidererIntradayMetrics<S> {
    /// Equilibrium Kyle price-impact slope $\lambda^*$ in the concentrated trading period.
    pub concentrated_kyle_lambda: S,
    /// Expected execution cost per unit of discretionary liquidity demand.
    pub discretionary_liquidity_cost: S,
    /// Total expected trading volume in the concentrated period.
    pub concentrated_period_volume: S,
    /// Price change variance revealed in the concentrated period $\text{Var}(\Delta P_t) = \frac{n_{\text{inf}}}{n_{\text{inf}} + 1} \Sigma_0$.
    pub revealed_price_variance: S,
}

/// Evaluates the Admati & Pfleiderer (1988) concentrated-trading equilibrium
/// Kyle lambda, discretionary liquidity cost, and price-change variance.
#[inline]
pub fn evaluate_admati_pfleiderer_intraday_concentrated_trading<S: Real>(
    spec: &AdmatiPfleidererIntradaySpec<S>,
) -> AdmatiPfleidererIntradayMetrics<S> {
    let sig_v2 = spec
        .fundamental_innovation_variance
        .max_val(S::from_f64(1e-6));
    let u_base = spec.baseline_noise_variance.max_val(S::from_f64(1e-4));
    let u_disc = spec
        .discretionary_clustered_variance
        .max_val(S::from_f64(1e-4));
    let n_inf = spec.informed_trader_count.max_val(S::from_f64(1.0));
    let c_info = spec.information_acquisition_cost.max_val(S::from_f64(1e-5));

    let u_tot = u_base + u_disc;
    // Endogenous effective number of informed traders boosted when noise variance u_tot is high relative to c_info
    let n_eff = n_inf + S::from_f64(0.15) * (sig_v2 * u_tot / c_info).sqrt();
    let np1 = n_eff + S::one();

    // Multi-insider Kyle lambda: sqrt(n * Sigma_0 / u_tot) / (n + 1)
    let lam = (n_eff * sig_v2 / u_tot).sqrt() / np1;
    let liq_cost = lam * u_disc;

    let vol_tot = (u_tot * (S::one() + n_eff / np1)).sqrt();
    let rev_var = (n_eff / np1) * sig_v2;

    AdmatiPfleidererIntradayMetrics {
        concentrated_kyle_lambda: lam,
        discretionary_liquidity_cost: liq_cost,
        concentrated_period_volume: vol_tot,
        revealed_price_variance: rev_var,
    }
}

/// Configuration for the Chordia & Subrahmanyam (2004, *Journal of Financial Economics*, 72(3), 485–518)
/// risk-averse market-maker inventory pressure, order-splitting autocorrelation, and lagged
/// order-imbalance return reversal model (`evaluate_chordia_subrahmanyam_order_imbalance_autocorrelation_return`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChordiaSubrahmanyamOrderImbalanceConfig<S> {
    /// Current day standardized order imbalance $OIB_t$ (e.g., 1.40).
    pub current_order_imbalance: S,
    /// Lagged day standardized order imbalance $OIB_{t-1}$ (e.g., 1.15).
    pub lagged_order_imbalance: S,
    /// Institutional order-splitting first-order autocorrelation $\rho_{\text{OIB}} \in (0, 0.9)$ (e.g., 0.36).
    pub order_imbalance_autocorrelation: S,
    /// Market-maker risk aversion and inventory holding cost $\gamma_{\text{MM}}$ (bps, e.g., 28.0).
    pub market_maker_inventory_cost_bps: S,
}

/// Output report for [`evaluate_chordia_subrahmanyam_order_imbalance_autocorrelation_return`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChordiaSubrahmanyamOrderImbalanceReport<S> {
    /// Contemporaneous positive return impact from current order imbalance $\beta_0 OIB_t$ (bps).
    pub contemporaneous_imbalance_impact_bps: S,
    /// Negative lagged order-imbalance coefficient $\beta_1 OIB_{t-1}$ after controlling for $OIB_t$ (bps).
    pub conditional_lagged_imbalance_reversal_bps: S,
    /// Unconditional predictive return from lagged order-splitting continuation (bps).
    pub unconditional_order_splitting_drift_bps: S,
    /// Net conditional expected stock return $\mathbb{E}[R_t \mid OIB_t, OIB_{t-1}]$ (bps).
    pub net_conditional_return_bps: S,
}

/// Evaluates the Chordia & Subrahmanyam (2004) dynamic inventory and order-splitting equilibrium:
/// because large traders split orders across days ($\rho_{\text{OIB}} > 0$), unconditional lagged
/// order imbalance positively predicts returns, whereas in a multiple regression controlling for
/// current $OIB_t$, lagged $OIB_{t-1}$ enters with a negative sign due to inventory price pressure
/// reversal.
#[inline]
pub fn evaluate_chordia_subrahmanyam_order_imbalance_autocorrelation_return<S: Real>(
    cfg: &ChordiaSubrahmanyamOrderImbalanceConfig<S>,
) -> ChordiaSubrahmanyamOrderImbalanceReport<S> {
    let oib_t = cfg.current_order_imbalance;
    let oib_lag = cfg.lagged_order_imbalance;
    let rho = cfg
        .order_imbalance_autocorrelation
        .max_val(S::from_f64(0.02))
        .min_val(S::from_f64(0.90));
    let gam_mm = cfg
        .market_maker_inventory_cost_bps
        .max_val(S::from_f64(1.0));

    let beta0 = gam_mm * (S::one() + S::from_f64(0.45) * rho);
    let beta1 = -S::from_f64(0.55) * gam_mm * (S::one() - S::from_f64(0.30) * rho);

    let contemp_bps = beta0 * oib_t;
    let lag_rev_bps = beta1 * oib_lag;
    let net_ret_bps = contemp_bps + lag_rev_bps;
    let uncond_drift_bps = (rho * beta0 + beta1) * oib_lag;

    ChordiaSubrahmanyamOrderImbalanceReport {
        contemporaneous_imbalance_impact_bps: contemp_bps,
        conditional_lagged_imbalance_reversal_bps: lag_rev_bps,
        unconditional_order_splitting_drift_bps: uncond_drift_bps,
        net_conditional_return_bps: net_ret_bps,
    }
}

/// Input specification for [`evaluate_dufour_engle_waiting_time_duration_price_impact`].
///
/// Reference: Dufour, A., & Engle, R. F. (2000), "Time and the Price Impact of a Trade",
/// *Journal of Finance*, 55(6), 2467–2498.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DufourEngleDurationPriceImpactSpec<S: Real> {
    /// Inter-trade waiting time duration $\Delta \tau_t > 0$ (seconds).
    pub inter_trade_waiting_duration_sec: S,
    /// Baseline unconditional quote revision impact per unit signed volume $\gamma_0 > 0$ (bps).
    pub baseline_volume_impact_bps: S,
    /// Duration-sensitivity of private information intensity $\gamma_\tau > 0$.
    pub duration_information_sensitivity: S,
    /// Signed trade volume $Q_t > 0$ (standardized lots).
    pub signed_trade_volume: S,
    /// Quote-revision VAR persistence coefficient $\rho_{\text{quote}} \in (0, 0.90)$.
    pub quote_revision_var_persistence: S,
}

/// Output metrics for [`evaluate_dufour_engle_waiting_time_duration_price_impact`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DufourEngleDurationPriceImpactMetrics<S: Real> {
    /// Instantaneous trade-clock quote revision $\Delta q_t$ (bps).
    pub instantaneous_quote_revision_bps: S,
    /// Long-run cumulative impulse-response permanent price impact (bps).
    pub cumulative_permanent_price_impact_bps: S,
    /// Duration-implied private information arrival multiplier (> 1 at short durations).
    pub duration_information_multiplier: S,
    /// Implied illiquidity widening when trading accelerates.
    pub accelerated_trading_spread_surcharge_bps: S,
}

/// Evaluates the Dufour–Engle (2000) ACD-VAR transaction-duration price impact model where
/// shorter waiting times between trades signal higher informed trading and amplify price impact.
#[inline]
pub fn evaluate_dufour_engle_waiting_time_duration_price_impact<S: Real>(
    spec: &DufourEngleDurationPriceImpactSpec<S>,
) -> DufourEngleDurationPriceImpactMetrics<S> {
    let dt = spec
        .inter_trade_waiting_duration_sec
        .max_val(S::from_f64(0.10));
    let g0 = spec.baseline_volume_impact_bps.max_val(S::from_f64(0.20));
    let g_tau = spec
        .duration_information_sensitivity
        .max_val(S::from_f64(0.05));
    let q = spec.signed_trade_volume.max_val(S::from_f64(0.10));
    let rho_q = spec
        .quote_revision_var_persistence
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.88));

    // Shorter inter-trade duration dt increases information multiplier via smooth log/exponential decay
    let info_mult = S::one() + g_tau / (S::one() + S::from_f64(0.25) * dt).ln();
    let vol_factor = (q + S::one()).ln();
    let inst_rev = g0 * vol_factor * info_mult;
    let perm_impact = inst_rev / (S::one() - rho_q);
    let spread_surcharge = inst_rev * (info_mult - S::one()) * S::from_f64(0.65);

    DufourEngleDurationPriceImpactMetrics {
        instantaneous_quote_revision_bps: inst_rev,
        cumulative_permanent_price_impact_bps: perm_impact,
        duration_information_multiplier: info_mult,
        accelerated_trading_spread_surcharge_bps: spread_surcharge,
    }
}

/// Input specification for [`evaluate_jones_kaul_lipson_trade_frequency_versus_size_volatility`].
///
/// Reference: Jones, C. M., Kaul, G., & Lipson, M. L. (1994), "Transactions, Volume,
/// and Volatility", *Review of Financial Studies*, 7(4), 631–651.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JonesKaulLipsonTradeFrequencyVolSpec<S: Real> {
    /// Daily number of transactions $N_{\text{trades}}$ (in thousands).
    pub daily_transaction_count_k: S,
    /// Average trade size $\bar{q}$ (in hundreds of shares).
    pub average_trade_size_hundreds: S,
    /// Unconditional baseline return volatility $\sigma_0 > 0$ (bps/day).
    pub baseline_return_volatility_bps: S,
    /// Information content per transaction arrival $\alpha_N > 0$.
    pub transaction_frequency_sensitivity: S,
    /// Residual trade-size sensitivity when controlling for $N_{\text{trades}}$, $\alpha_q \ll \alpha_N$.
    pub conditional_trade_size_sensitivity: S,
}

/// Output metrics for [`evaluate_jones_kaul_lipson_trade_frequency_versus_size_volatility`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JonesKaulLipsonTradeFrequencyVolMetrics<S: Real> {
    /// Total daily return volatility $\sigma_{\text{total}}$ (bps/day).
    pub total_daily_volatility_bps: S,
    /// Volatility component explained by transaction frequency $N_{\text{trades}}$ (bps/day).
    pub transaction_frequency_volatility_bps: S,
    /// Share of volume-volatility relation explained by trade count $N_{\text{trades}}$ vs size $\bar{q}$.
    pub frequency_explanatory_share: S,
    /// Implied per-trade information price impact (bps).
    pub per_trade_information_impact_bps: S,
}

/// Evaluates the Jones–Kaul–Lipson (1994) decomposition of the volume–volatility relationship
/// showing that transaction frequency $N_{\text{trades}}$ dominates average trade size $\bar{q}$.
#[inline]
pub fn evaluate_jones_kaul_lipson_trade_frequency_versus_size_volatility<S: Real>(
    spec: &JonesKaulLipsonTradeFrequencyVolSpec<S>,
) -> JonesKaulLipsonTradeFrequencyVolMetrics<S> {
    let n_tr = spec.daily_transaction_count_k.max_val(S::from_f64(0.20));
    let q_avg = spec.average_trade_size_hundreds.max_val(S::from_f64(0.50));
    let sig0 = spec
        .baseline_return_volatility_bps
        .max_val(S::from_f64(10.0));
    let a_n = spec
        .transaction_frequency_sensitivity
        .max_val(S::from_f64(1.0));
    let a_q = spec
        .conditional_trade_size_sensitivity
        .max_val(S::from_f64(0.05));

    let freq_comp = a_n * n_tr.sqrt() * (S::one() + S::from_f64(0.08) * q_avg.ln());
    let size_comp = a_q * q_avg.sqrt();
    let total_vol = sig0 + freq_comp + size_comp;
    let freq_share = freq_comp / (freq_comp + size_comp);
    let per_trade_impact = total_vol / ((S::from_f64(1000.0) * n_tr).sqrt());

    JonesKaulLipsonTradeFrequencyVolMetrics {
        total_daily_volatility_bps: total_vol,
        transaction_frequency_volatility_bps: freq_comp,
        frequency_explanatory_share: freq_share,
        per_trade_information_impact_bps: per_trade_impact,
    }
}

/// Input specification for the Hasbrouck (1991) structural VAR trade-innovation permanent price
/// impact and information share model (`evaluate_hasbrouck_var_trade_innovation_information_share`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HasbrouckVarTradeInformationSpec<S: Real> {
    /// Immediate quote revision impact of a unit trade innovation in bps ($b_0 > 0$).
    pub contemporaneous_trade_impact_bps: S,
    /// Cumulative lagged quote-revision persistence multiplier ($\sum_{j=1}^\infty \psi_j > 0$).
    pub lagged_var_impulse_multiplier: S,
    /// Variance of unexpected signed trade innovations ($\sigma_v^2 > 0$).
    pub trade_innovation_variance: S,
    /// Variance of public-information quote innovations ($\sigma_\epsilon^2 > 0$).
    pub public_quote_innovation_variance_bps2: S,
    /// Inventory mean-reversion damping coefficient ($\phi_{\text{inv}} \in (0, 0.8)$).
    pub inventory_reversal_damping: S,
}

/// Output metrics for [`evaluate_hasbrouck_var_trade_innovation_information_share`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HasbrouckVarTradeInformationMetrics<S: Real> {
    /// Long-run cumulative permanent price impact $\theta_m(1)$ of a unit trade innovation in bps.
    pub long_run_permanent_impact_bps: S,
    /// Efficient random-walk variance contributed by trade innovations in $\text{bps}^2$.
    pub trade_correlated_random_walk_variance_bps2: S,
    /// Total efficient-price random-walk variance $\sigma_w^2$ in $\text{bps}^2$.
    pub total_efficient_price_variance_bps2: S,
    /// Hasbrouck trade information share $R_w^2 = \theta_m(1)^2 \sigma_v^2 / \sigma_w^2 \in (0, 1)$.
    pub hasbrouck_trade_information_share_r2: S,
}

/// Evaluates the Hasbrouck (1991) structural VAR permanent trade impact and random-walk
/// information share $R_w^2$ (*Journal of Finance* 46(1), 179-207).
#[inline]
pub fn evaluate_hasbrouck_var_trade_innovation_information_share<S: Real>(
    spec: &HasbrouckVarTradeInformationSpec<S>,
) -> HasbrouckVarTradeInformationMetrics<S> {
    let b0 = spec
        .contemporaneous_trade_impact_bps
        .max_val(S::from_f64(0.05));
    let lag_mult = spec.lagged_var_impulse_multiplier.max_val(S::from_f64(0.1));
    let var_v = spec.trade_innovation_variance.max_val(S::from_f64(0.01));
    let var_eps = spec
        .public_quote_innovation_variance_bps2
        .max_val(S::from_f64(0.1));
    let inv_damp = spec
        .inventory_reversal_damping
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.85));

    let long_run_permanent_impact_bps =
        b0 * (S::one() + lag_mult) * (S::one() - S::from_f64(0.5) * inv_damp);
    let trade_correlated_random_walk_variance_bps2 =
        long_run_permanent_impact_bps * long_run_permanent_impact_bps * var_v;
    let total_efficient_price_variance_bps2 = trade_correlated_random_walk_variance_bps2 + var_eps;
    let hasbrouck_trade_information_share_r2 =
        trade_correlated_random_walk_variance_bps2 / total_efficient_price_variance_bps2;

    HasbrouckVarTradeInformationMetrics {
        long_run_permanent_impact_bps,
        trade_correlated_random_walk_variance_bps2,
        total_efficient_price_variance_bps2,
        hasbrouck_trade_information_share_r2,
    }
}

/// Input specification for the Breen, Hodrick & Korajczyk (2002) net share turnover and cross-sectional
/// equity price impact prediction model (`evaluate_breen_hodrick_korajczyk_equity_turnover_net_order_flow_impact`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BreenHodrickKorajczykTurnoverImpactSpec<S: Real> {
    /// Net buyer-initiated minus seller-initiated share turnover in percent of shares outstanding ($\text{NTO}_t$).
    pub net_share_turnover_pct: S,
    /// Log market capitalization proxy ($\ln(\text{MktCap}) > 0$).
    pub log_market_capitalization: S,
    /// Institutional ownership fraction ($I_{\text{inst}} \in (0, 1)$).
    pub institutional_ownership_fraction: S,
    /// Recent return volatility ($\sigma_{\text{ret}} > 0$).
    pub recent_return_volatility: S,
    /// Quoted proportional bid-ask spread in bps ($s_{\text{quoted}} > 0$).
    pub quoted_spread_bps: S,
}

/// Output metrics for [`evaluate_breen_hodrick_korajczyk_equity_turnover_net_order_flow_impact`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BreenHodrickKorajczykTurnoverImpactMetrics<S: Real> {
    /// Predicted BHK price-impact elasticity $\beta_{\text{BHK}}$ (bps per $0.1\%$ net turnover).
    pub predicted_turnover_impact_slope: S,
    /// Expected execution price impact in bps for the given net turnover block.
    pub expected_price_impact_bps: S,
    /// Maximum zero-threshold trade size (in $\%$ of shares outstanding) keeping impact below $25$ bps.
    pub twenty_five_bps_capacity_turnover_pct: S,
    /// Adverse selection share of total execution cost.
    pub adverse_selection_cost_share: S,
}

/// Evaluates the Breen, Hodrick & Korajczyk (2002) cross-sectional equity net turnover and
/// price impact prediction model (*Journal of Financial Markets* 5(2), 155-186).
#[inline]
pub fn evaluate_breen_hodrick_korajczyk_equity_turnover_net_order_flow_impact<S: Real>(
    spec: &BreenHodrickKorajczykTurnoverImpactSpec<S>,
) -> BreenHodrickKorajczykTurnoverImpactMetrics<S> {
    let nto = spec.net_share_turnover_pct.max_val(S::from_f64(0.005));
    let ln_cap = spec.log_market_capitalization.max_val(S::from_f64(1.0));
    let inst = spec
        .institutional_ownership_fraction
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.95));
    let sig = spec.recent_return_volatility.max_val(S::from_f64(0.02));
    let q_spread = spec.quoted_spread_bps.max_val(S::from_f64(0.5));

    // Larger market cap and higher institutional ownership deepen book resilience and reduce beta_BHK:
    let predicted_turnover_impact_slope = (S::from_f64(145.0) * sig / ln_cap)
        * (S::one() - S::from_f64(0.38) * inst)
        + S::from_f64(0.45) * q_spread;
    let expected_price_impact_bps =
        S::from_f64(0.5) * q_spread + predicted_turnover_impact_slope * (nto * S::from_f64(10.0));
    let twenty_five_bps_capacity_turnover_pct = (S::from_f64(25.0) - S::from_f64(0.5) * q_spread)
        .max_val(S::from_f64(1.0))
        / (predicted_turnover_impact_slope * S::from_f64(10.0));
    let adverse_selection_cost_share =
        (expected_price_impact_bps - S::from_f64(0.5) * q_spread) / expected_price_impact_bps;

    BreenHodrickKorajczykTurnoverImpactMetrics {
        predicted_turnover_impact_slope,
        expected_price_impact_bps,
        twenty_five_bps_capacity_turnover_pct,
        adverse_selection_cost_share,
    }
}

/// Input specification for the Easley & O'Hara (1987) trade-size adverse selection and separating/pooling
/// bid-ask spread equilibrium model
/// (`evaluate_easley_ohara_trade_size_adverse_selection_separating_equilibrium`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EasleyOHaraTradeSizeAdverseSelectionSpec<S: Real> {
    /// Probability of an information event occurring ($\alpha_{\text{event}} \in (0, 1)$).
    pub information_event_probability: S,
    /// Conditional fraction of informed traders when an event occurs ($\mu_{\text{inf}} \in (0, 1)$).
    pub informed_trader_fraction: S,
    /// Fraction of uninformed liquidity traders who submit large blocks ($\xi_L \in (0, 1)$).
    pub uninformed_large_trade_fraction: S,
    /// Asset liquidation value jump range ($V_H - V_L > 0$, in bps).
    pub fundamental_value_range_bps: S,
    /// Ratio of large block size to small lot size ($Q_L / Q_S > 1$).
    pub block_to_small_size_ratio: S,
}

/// Output metrics for [`evaluate_easley_ohara_trade_size_adverse_selection_separating_equilibrium`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EasleyOHaraTradeSizeAdverseSelectionMetrics<S: Real> {
    /// Posterior probability that a large block order is information-driven.
    pub large_block_informed_posterior: S,
    /// Equilibrium bid-ask spread quoted for large blocks $S(Q_L)$ in bps.
    pub large_block_bid_ask_spread_bps: S,
    /// Equilibrium bid-ask spread quoted for small retail orders $S(Q_S)$ in bps.
    pub small_trade_bid_ask_spread_bps: S,
    /// Trade-size adverse selection spread slope $[S(Q_L) - S(Q_S)] / (Q_L / Q_S)$ in bps.
    pub trade_size_spread_slope_bps: S,
}

/// Evaluates the Easley & O'Hara (1987) trade-size adverse selection model showing why market
/// makers quote wider spreads for large blocks (*Journal of Financial Economics* 19(1), 69-90).
#[inline]
pub fn evaluate_easley_ohara_trade_size_adverse_selection_separating_equilibrium<S: Real>(
    spec: &EasleyOHaraTradeSizeAdverseSelectionSpec<S>,
) -> EasleyOHaraTradeSizeAdverseSelectionMetrics<S> {
    let alpha = spec
        .information_event_probability
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.99));
    let mu = spec
        .informed_trader_fraction
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.99));
    let xi_l = spec
        .uninformed_large_trade_fraction
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.99));
    let dv_bps = spec.fundamental_value_range_bps.max_val(S::from_f64(1.0));
    let q_ratio = spec.block_to_small_size_ratio.max_val(S::from_f64(1.2));

    // Informed traders prefer large blocks with intensity increasing in q_ratio:
    let inf_large_share = S::one() - S::from_f64(0.35) / q_ratio;
    let inf_small_share = S::one() - inf_large_share;

    let prob_large_inf = alpha * mu * inf_large_share;
    let prob_large_uninf = (S::one() - alpha * mu) * xi_l;
    let large_block_informed_posterior = prob_large_inf / (prob_large_inf + prob_large_uninf);

    let prob_small_inf = alpha * mu * inf_small_share;
    let prob_small_uninf = (S::one() - alpha * mu) * (S::one() - xi_l);
    let small_trade_informed_posterior = prob_small_inf / (prob_small_inf + prob_small_uninf);

    let large_block_bid_ask_spread_bps = large_block_informed_posterior * dv_bps;
    let small_trade_bid_ask_spread_bps = small_trade_informed_posterior * dv_bps;
    let trade_size_spread_slope_bps =
        (large_block_bid_ask_spread_bps - small_trade_bid_ask_spread_bps) / q_ratio;

    EasleyOHaraTradeSizeAdverseSelectionMetrics {
        large_block_informed_posterior,
        large_block_bid_ask_spread_bps,
        small_trade_bid_ask_spread_bps,
        trade_size_spread_slope_bps,
    }
}
