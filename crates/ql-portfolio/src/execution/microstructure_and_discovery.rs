//! Bid-ask spread decomposition, adverse selection, insider Kyle equilibria, trade duration, and price discovery models.

use super::transient_impact_and_blocks::positive_or;
use ql_ad::{Real, ScaledJetCoeff};
use ql_math::scaled_math::{hypot, log_ratio};

fn nonnegative<T: Real>(x: T) -> bool {
    x.all_lanes_finite() && x.val() >= 0.
}

fn positive<T: Real>(x: T) -> bool {
    x.all_lanes_finite() && x.val() > 0.
}

fn probability<T: Real>(x: T) -> bool {
    nonnegative(x) && x.val() <= 1.
}

fn joint_standard_deviation<T: Real>(v: T, w: T) -> T {
    if (v.val() + w.val()).is_finite() {
        (v + w).sqrt()
    } else {
        hypot(v.sqrt(), w.sqrt())
    }
}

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
    /// High–low proxy for the absolute return per dollar of positive volume.
    pub amihud_illiquidity_ratio: T,
    pub perold_delay_cost: T,
    pub perold_market_impact_cost: T,
    pub perold_explicit_fee_cost: T,
    pub perold_opportunity_cost: T,
    pub perold_total_implementation_shortfall: T,
    pub perold_identity_conservation_error: T,
}

fn log_range<T: Real>(high: T, low: T) -> T {
    if (high.val() - low.val()).abs() < low.val() * 0.5 {
        ((high - low) / low).ln_1p()
    } else {
        high.ln() - low.ln()
    }
}

fn roll_spread<T: Real>(prices: &[T]) -> T {
    if prices.len() < 3 {
        return T::zero();
    }
    let pairs = (prices.len() - 2) as f64;
    let covariance = |unit: f64| {
        let mut previous = prices[1] - prices[0];
        let mut sum = T::zero();
        for pair in prices[1..].windows(2) {
            let change = pair[1] - pair[0];
            sum += if unit == 1. {
                previous * change
            } else {
                // Scale one factor to keep the covariance and its curvature in range.
                previous / unit / pairs * change
            };
            previous = change;
        }
        if unit == 1. { sum / pairs } else { sum }
    };
    // Keep a single pass on ordinary series. If later changes overflow,
    // discard the trial before replaying with a scale from the whole path.
    let first = prices[0].val().abs();
    if first != 0. && crate::allocation::extreme_unit(first) == 1. {
        let raw = || {
            let v = covariance(1.);
            v.val().is_finite().then_some(v).ok_or(())
        };
        let trial = if T::derivative_order() == 0 {
            raw()
        } else {
            ql_ad::TapeScope::rollback_on_err(raw)
        };
        if let Ok(v) = trial {
            return if v.val() < 0. {
                (-v).sqrt() * 2.
            } else {
                T::zero()
            };
        }
    }
    let unit =
        crate::allocation::extreme_unit(prices.iter().fold(0_f64, |m, p| m.max(p.val().abs())));
    let sum = covariance(unit);
    if sum.val() >= 0. {
        return T::zero();
    }
    if T::derivative_order() > 2 {
        return (-sum).sqrt() * unit.sqrt() * 2.;
    }
    // Lift 2 sqrt(-sum * unit) without squaring the price scale.
    let root = (-sum.val()).sqrt() * unit.sqrt();
    let slope = ScaledJetCoeff::from_f64(-unit) / root;
    T::lift_jet2_fn(
        &[sum],
        2. * root,
        |_| slope,
        |_, _| -slope * 0.5 / sum.val(),
    )
}

/// Roll uses successive price changes under zero drift. Only matched child
/// quantities and prices count as fills in the implementation shortfall.
pub fn analyze_harris_roll_corwin_schultz_microstructure<T: Real>(
    s: &HarrisRollCorwinSchultzMicrostructureSpec<T>,
) -> HarrisRollCorwinSchultzMicrostructureReport<T> {
    let roll = roll_spread(&s.trade_prices);
    let d_len = s.daily_highs.len().min(s.daily_lows.len());
    let mut cs = T::zero();
    let mut sum_hl2 = T::zero();
    let mut amihud = T::zero();
    let mut prev_hl2 = T::zero();
    let mut volume_count = 0usize;
    for i in 0..d_len {
        let hl = log_range(s.daily_highs[i], s.daily_lows[i]).abs();
        let hl2 = hl * hl;
        if i > 0 {
            let both = log_range(
                s.daily_highs[i - 1].max_val(s.daily_highs[i]),
                s.daily_lows[i - 1].min_val(s.daily_lows[i]),
            )
            .abs();
            let alpha = ((prev_hl2 + hl2).sqrt() - both) / (std::f64::consts::SQRT_2 - 1.);
            cs += (alpha.max_val(T::zero()) * 0.5).tanh() * 2.;
        }
        sum_hl2 += hl2;
        if let Some(&v) = s.daily_dollar_volumes.get(i)
            && v.val() > 0.
        {
            amihud += hl / v;
            volume_count += 1;
        }
        prev_hl2 = hl2;
    }
    if d_len > 1 {
        cs /= T::from_f64((d_len - 1) as f64);
    }
    let park = (sum_hl2 / T::from_f64(4.0 * d_len.max(1) as f64 * 2.0_f64.ln())).sqrt();
    let amihud = amihud / volume_count.max(1) as f64;
    let mut qexec = T::zero();
    let mut impact = T::zero();
    let mut actual_ret = T::zero();
    for (&q, &p) in s.child_fill_quantities.iter().zip(&s.child_fill_prices) {
        qexec += q;
        impact += q * (p - s.arrival_price);
        actual_ret += q * (s.post_trade_benchmark_price - p);
    }
    let delay = qexec * (s.arrival_price - s.decision_price);
    let opp = (s.total_order_quantity - qexec) * (s.post_trade_benchmark_price - s.decision_price);
    let fees = s.explicit_commissions;
    let total = delay + impact + fees + opp;
    let paper_ret = s.total_order_quantity * (s.post_trade_benchmark_price - s.decision_price);
    actual_ret -= fees;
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
        perold_identity_conservation_error: (paper_ret - actual_ret - total).abs(),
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
    trade_durations(s, false)
}

fn trade_durations<T: Real>(
    s: &EngleRussellAcdTradeDurationSpec<T>,
    checked: bool,
) -> EngleRussellAcdTradeDurationReport<T> {
    let duration = |x: T| {
        if checked {
            x
        } else {
            x.max_val(T::from_f64(1e-8))
        }
    };
    let mut psi = Vec::with_capacity(s.inter_trade_durations.len());
    let mut standardized = Vec::with_capacity(s.inter_trade_durations.len());
    let mut last = s.initial_expected_duration;
    let mut previous = duration(last);
    let mut ll = T::zero();
    for &x in &s.inter_trade_durations {
        let p = duration(s.omega + s.alpha * last + s.beta * previous);
        let z = x / p;
        psi.push(p);
        standardized.push(z);
        ll += -p.ln() - z;
        previous = p;
        last = x;
    }
    let next = duration(s.omega + s.alpha * last + s.beta * previous);
    let g = duration(s.weibull_shape_gamma);
    let elapsed = duration(s.elapsed_time_since_last_trade);
    let hazard = if checked {
        weibull_hazard(next, elapsed, g)
    } else {
        // Preserve the local Gamma approximation of the original report.
        let du = T::one() / g - T::one();
        let gamma = T::one() + du * (T::from_f64(0.422784335) + du * 0.41184033);
        let phi = next / duration(gamma);
        g / phi * (elapsed / phi).pow(g - T::one())
    };
    let base = s.base_price_impact_bps;
    let impact = if checked {
        let exponent = log_ratio(next, elapsed) * s.duration_impact_elasticity;
        if exponent.val().abs() < 600. {
            base * exponent.exp()
        } else if base.val() == 0. && !base.has_nonzero_derivative_lanes() {
            T::zero()
        } else if exponent.val().is_finite() {
            // The multiplier can leave the floating-point range before
            // scaling by the baseline impact.
            let weight = ScaledJetCoeff::from_log_product(1., exponent.val());
            T::sum_products(&[(weight, [base, (exponent - exponent.val()).exp()])])
        } else {
            base * exponent.exp()
        }
    } else {
        base * (next / elapsed).pow(s.duration_impact_elasticity)
    };
    EngleRussellAcdTradeDurationReport {
        conditional_durations_psi: psi,
        standardized_durations: standardized,
        acd_persistence: s.alpha + s.beta,
        unconditional_mean_duration: s.omega / duration(T::one() - s.alpha - s.beta),
        next_expected_duration_psi_n1: next,
        eacd_log_likelihood: ll,
        wacd_instantaneous_hazard_rate: hazard,
        duration_adjusted_price_impact_bps: impact,
    }
}

// log h = log(g / elapsed) + g log(elapsed / next) + g log Gamma(1 + 1/g).
// For small g cancel the Stirling term -log(g) analytically. For large g
// keep the small argument 1/g separate from one.
fn weibull_hazard<T: Real>(next: T, elapsed: T, g: T) -> T {
    let time = log_ratio(elapsed, next);
    if g.val() <= 1. / 16. {
        // g log(g) has curvature 1/g even when 1/g² overflows.
        let g_log_g = if T::derivative_order() <= 2 {
            let ln = g.val().ln();
            T::lift_jet2_fn(
                &[g],
                g.val() * ln,
                |_| ScaledJetCoeff::from_f64(ln + 1.),
                |_, _| ScaledJetCoeff::from_f64(1.) / g.val(),
            )
        } else {
            g * g.ln()
        };
        let series = time + 0.5 * std::f64::consts::TAU.ln() + stirling_remainder(g);
        return (g * series - g_log_g * 0.5 - 1. - elapsed.ln()).exp();
    }
    let inv = T::one() / g;
    let adjust = if g.val() >= 16. {
        ql_math::log_gamma1p_ratio(inv)
    } else {
        g * log_gamma_positive_v16(T::one() + inv)
    };
    (log_ratio(g, next) + (g - T::one()) * time + adjust).exp()
}

// Stirling expansion for x >= 16. The omitted B16 term is below 2e-19.
fn stirling_remainder<T: Real>(inv: T) -> T {
    let z = inv * inv;
    inv * (T::from_f64(1.0 / 12.0)
        + z * (T::from_f64(-1.0 / 360.0)
            + z * (T::from_f64(1.0 / 1260.0)
                + z * (T::from_f64(-1.0 / 1680.0)
                    + z * (T::from_f64(1.0 / 1188.0)
                        + z * (T::from_f64(-691.0 / 360360.0) + z * T::from_f64(1.0 / 156.0)))))))
}

pub(crate) fn log_gamma_positive_v16<T: Real>(mut x: T) -> T {
    let mut correction = T::zero();
    while x.val() < 16.0 {
        correction -= x.ln();
        x += T::one();
    }
    correction + (x - 0.5) * x.ln() - x
        + 0.5 * std::f64::consts::TAU.ln()
        + stirling_remainder(T::one() / x)
}

/// Checked Weibull ACD. The legacy evaluator retains its local Gamma approximation.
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
        let report = trade_durations(s, true);
        if [
            report.wacd_instantaneous_hazard_rate,
            report.unconditional_mean_duration,
            report.next_expected_duration_psi_n1,
            report.acd_persistence,
            report.eacd_log_likelihood,
            report.duration_adjusted_price_impact_bps,
        ]
        .iter()
        .chain(&report.conditional_durations_psi)
        .chain(&report.standardized_durations)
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

/// Condition quotes on the incoming side. With no news the value is the
/// midpoint. A side with zero arrival rate keeps the unconditional prior.
#[inline]
pub fn evaluate_ohara_ekop_kyle_microstructure_and_etf_band<T: Real>(
    s: &OharaEkopKyleMicrostructureSpec<T>,
) -> OharaEkopKyleMicrostructureReport<T> {
    let lam = s.fundamental_value_std * 0.5 / positive_or(s.noise_trader_volume_std, 1e-12);
    let beta = s.noise_trader_volume_std / positive_or(s.fundamental_value_std, 1e-12);
    let unit = crate::allocation::extreme_unit(
        s.mu_informed_arrival_rate
            .val()
            .max(s.epsilon_uninformed_buy_rate.val())
            .max(s.epsilon_uninformed_sell_rate.val()),
    );
    let informed = s.alpha_info_event_prob * (s.mu_informed_arrival_rate / unit);
    let buys = s.epsilon_uninformed_buy_rate / unit;
    let sells = s.epsilon_uninformed_sell_rate / unit;
    let share = |news: T, noise: T| {
        let total = news + noise;
        if total.val() > 0. {
            news / total
        } else {
            T::zero()
        }
    };
    let pin = share(informed, buys + sells);
    let bad = s.delta_bad_news_prob;
    let high_weight = T::from_f64(0.5) + (T::from_f64(0.5) - bad) * s.alpha_info_event_prob;
    let range = s.fundamental_high - s.fundamental_low;
    let v0 = s.fundamental_low + high_weight * range;
    let up = share(informed * (T::one() - bad), buys) * (T::one() - high_weight) * range;
    let down = share(informed * bad, sells) * high_weight * range;
    let var = -s.position_value * (-s.z_score_alpha * s.return_vol_daily).exp_m1();
    let lc = s.position_value / T::from_f64(2.0)
        * (s.mean_relative_spread + s.z_score_alpha * s.std_relative_spread);
    let band = s.ap_creation_fee_bps + (s.basket_spread_bps + s.etf_spread_bps) / T::from_f64(2.0);
    let mis =
        (s.etf_price - s.etf_inav).abs() / positive_or(s.etf_inav, 1e-12) * T::from_f64(10000.0);
    OharaEkopKyleMicrostructureReport {
        kyle_lambda: lam,
        kyle_insider_intensity_beta: beta,
        kyle_expected_insider_profit: s.fundamental_value_std * s.noise_trader_volume_std
            / T::from_f64(2.0),
        ekop_pin: pin,
        glosten_milgrom_ask: v0 + up,
        glosten_milgrom_bid: v0 - down,
        glosten_milgrom_spread: up + down,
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
    /// Constant cash dividend per period for one unit of the risky asset.
    pub fundamental_dividend: T,
    /// Positive simple rate per period.
    pub risk_free_rate: T,
    pub noise_trader_share_mu: T,
    /// Mean misperception of the next resale price, in price units.
    pub noise_trader_sentiment_mean: T,
    /// Variance of the misperception, in squared price units.
    pub noise_trader_sentiment_var: T,
    /// DSSW utility convention `-exp(-2 gamma W)`.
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

/// Two-venue innovation shares and the stationary price at mean sentiment
/// from De Long et al. (1990), equations (9)–(12), for a unit asset supply.
/// Invalid sentiment terms leave the separate venue diagnostics available.
#[inline]
pub fn evaluate_hasbrouck_information_share_and_dssw_limits_to_arb<T: Real>(
    s: &HasbrouckDsswPriceDiscoverySpec<T>,
) -> HasbrouckDsswPriceDiscoveryReport<T> {
    let den = s.alpha_venue1.abs() + s.alpha_venue2.abs();
    let den = if den.val() == 0. { T::one() } else { den };
    let cs1 = s.alpha_venue2.abs() / den;
    let cs2 = s.alpha_venue1.abs() / den;
    let units = s.sigma_venue1.val().abs().max(s.sigma_venue2.val().abs());
    let units = if units == 0. { 1. } else { units };
    let a = cs1 * (s.sigma_venue1 / units);
    let b = cs2 * (s.sigma_venue2 / units);
    let rho = s.venue_innovation_corr;
    // Squared loadings of the two triangular innovation factorizations.
    let independent = (T::one() - rho) * (T::one() + rho);
    let first = a + rho * b;
    let second = b + rho * a;
    let variance = first * first + b * b * independent;
    let evar = variance * units * units;
    let share = |x: T| {
        if variance.val() == 0. {
            T::zero()
        } else {
            x / variance
        }
    };
    let s1_12 = share(first * first);
    let s1_21 = share(a * a * independent);
    let s2_12 = share(b * b * independent);
    let s2_21 = share(second * second);
    let up = s1_12.max_val(s1_21);
    let low = s1_12.min_val(s1_21);
    let rate = s.risk_free_rate;
    let nan = T::from_f64(f64::NAN);
    let fundamental = if positive(rate) && s.fundamental_dividend.all_lanes_finite() {
        s.fundamental_dividend / rate
    } else {
        nan
    };
    let mu = s.noise_trader_share_mu;
    let (price, risk) = if positive(rate)
        && probability(mu)
        && nonnegative(s.arbitrageur_risk_aversion_gamma)
        && nonnegative(s.noise_trader_sentiment_var)
        && s.noise_trader_sentiment_mean.all_lanes_finite()
    {
        let loading = mu / (T::one() + rate);
        let resale_var = loading * s.noise_trader_sentiment_var * loading;
        let discount = s.arbitrageur_risk_aversion_gamma * resale_var * 2. / rate;
        (
            fundamental + mu * s.noise_trader_sentiment_mean / rate - discount,
            discount,
        )
    } else {
        (nan, nan)
    };
    HasbrouckDsswPriceDiscoveryReport {
        gonzalo_granger_cs_venue1: cs1,
        gonzalo_granger_cs_venue2: cs2,
        hasbrouck_is_upper_venue1: up,
        hasbrouck_is_lower_venue1: low,
        hasbrouck_is_midpoint_venue1: T::from_f64(0.5) * (s1_12 + s1_21),
        hasbrouck_is_midpoint_venue2: T::from_f64(0.5) * (s2_12 + s2_21),
        efficient_price_innovation_var: evar,
        dssw_fundamental_price: fundamental,
        dssw_equilibrium_price: price,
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
    let sig_v = positive_or(spec.fundamental_value_vol_sigma_v, 1e-3);
    let sig_u = positive_or(spec.noise_trader_volume_vol_sigma_u, 1e-3);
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
    let sig0 = positive_or(spec.prior_fundamental_variance_sigma0, 1e-6);
    let sig_u = positive_or(spec.noise_trader_volatility_sigma_u, 1e-5);
    let dt = positive_or(spec.auction_step_dt, 1e-4);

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

    let noise = sig_u * dt.sqrt();
    let residual = sig1.sqrt();
    let lam2 = residual * 0.5 / noise;
    let lam1 = k_star * lam2;

    // Equations (3.15)–(3.16) in units of one auction's noise.
    let wedge = spec.insider_valuation_wedge_v_minus_p0;
    let signal = (wedge / residual) * (sigma1_ratio / k_star) * wedge;
    let continuation = k_star * k_star * 0.125 * residual;
    let expected_profit = (signal + continuation) * noise;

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
    /// Poisson arrival rate per side, $\beta>0$ for buys and for sells.
    pub noise_trader_arrival_intensity_beta: T,
    /// Discrete specialist order lot size $\Delta q > 0$.
    pub discrete_order_lot_size_dq: T,
    /// Mean remaining time to exponential public disclosure, $\tau = 1/r > 0$.
    pub remaining_horizon_tau: T,
    /// High-minus-low fundamental asset value spread $\Delta V = V_H - V_L > 0$.
    pub fundamental_value_spread_dv: T,
}

/// Analytics returned by [`evaluate_back_baruch_glosten_milgrom_kyle_equivalence`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BackBaruchGlostenMilgromKyleAnalytics<T: Real> {
    /// Limiting continuous-time Kyle–Back–Baruch price impact slope $\lambda_{\text{BB}}(p_t, \tau)$.
    pub limiting_kyle_lambda_price_impact: T,
    /// Leading small-lot bid-ask spread in price units. NaN when the
    /// linearized quotes would leave the liquidation-value range.
    pub glosten_milgrom_instantaneous_bid_ask_spread: T,
    /// Belief-weighted absolute net informed flow in shares per unit time.
    pub informed_mixing_trading_intensity: T,
    /// Expected continuation profit before observing the informed type.
    pub informed_trader_expected_value_function: T,
}

/// Back & Baruch (2004), Theorem 1 and Theorem 3(b). The diffusion limit
/// holds $\sigma^2 = 2\beta (\Delta q)^2$ fixed. The discrete spread uses
/// the first-order quote displacements. Gross bluffing intensities require
/// a separate finite-lot equilibrium. Invalid inputs return NaNs.
#[inline]
pub fn evaluate_back_baruch_glosten_milgrom_kyle_equivalence<T: Real>(
    spec: &BackBaruchGlostenMilgromKyleSpec<T>,
) -> BackBaruchGlostenMilgromKyleAnalytics<T> {
    let p = spec.posterior_high_value_belief_p;
    let beta = spec.noise_trader_arrival_intensity_beta;
    let dq = spec.discrete_order_lot_size_dq;
    let tau = spec.remaining_horizon_tau;
    let dv = spec.fundamental_value_spread_dv;
    let nan = T::from_f64(f64::NAN);
    if p.val() >= 1. || ![p, beta, dq, tau, dv].into_iter().all(positive) {
        return BackBaruchGlostenMilgromKyleAnalytics {
            limiting_kyle_lambda_price_impact: nan,
            glosten_milgrom_instantaneous_bid_ask_spread: nan,
            informed_mixing_trading_intensity: nan,
            informed_trader_expected_value_function: nan,
        };
    }

    // dφ(Φ⁻¹(p))/dp = -Φ⁻¹(p). Form the composite curvature directly
    // since the second derivative of the quantile can overflow first.
    let density = if T::derivative_order() <= 2 {
        let z = ql_math::inv_norm_cdf_f64(p.val());
        let f = z.norm_pdf();
        T::lift_jet2_fn(
            &[p],
            f,
            |_| ScaledJetCoeff::from_f64(-z),
            |_, _| ScaledJetCoeff::from_f64(-1.) / f,
        )
    } else {
        ql_math::inv_norm_cdf(p).norm_pdf()
    };
    let root_beta = beta.sqrt();
    let root_tau = tau.sqrt();
    let scale = root_beta * root_tau;
    let shift = density / scale;
    let kyle_lambda = dv * shift / dq;
    let gm_spread = if shift.val() <= p.val().min(1. - p.val()) {
        dv * (shift * 2.)
    } else {
        nan
    };
    // Weight (1.11)–(1.14) by p and 1-p. Changing variables to the
    // normal quantile cancels the type-specific terms in expected profit.
    let theta_inf = (dq * root_beta) * (density * 4.) / root_tau;
    let val_fn = (dv * density) * (dq * scale);

    BackBaruchGlostenMilgromKyleAnalytics {
        limiting_kyle_lambda_price_impact: kyle_lambda,
        glosten_milgrom_instantaneous_bid_ask_spread: gm_spread,
        informed_mixing_trading_intensity: theta_inf,
        informed_trader_expected_value_function: val_fn,
    }
}

/// Gaussian signal and linear inventory scenario following Madhavan &
/// Smidt (1991, 1993). Order flow is standardized by the signal standard
/// deviation. Inventory is in shares and costs are in price per share.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MadhavanSmidtInventoryQuoteSpec<S: Real> {
    /// Standardized signed order flow $q_t$ (positive = buyer-initiated).
    pub signed_order_flow: S,
    /// Unexpected order-flow surprise $q_t - \mathbb{E}\[q_t\]$.
    pub order_flow_surprise: S,
    /// Current specialist inventory deviation from target $I_t - I^*$.
    pub inventory_deviation: S,
    /// Prior variance of fundamental asset value $\sigma_v^2 > 0$.
    pub fundamental_prior_variance: S,
    /// Variance of informed signal noise $\sigma_\eta^2 \ge 0$.
    pub signal_noise_variance: S,
    /// Absolute inventory risk aversion in inverse currency units.
    pub inventory_risk_aversion: S,
    /// Fixed order-processing cost per unit $\phi_{\text{cost}} \ge 0$.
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
    /// Half the quote difference for opposite orders of the given magnitude.
    pub effective_half_spread: S,
}

/// A standardized noisy signal updates the prior. Following Madhavan &
/// Smidt (1991), equations (1) and (4), inventory shifts both sides of
/// the quote. The scenario sets the per-share loading to risk aversion
/// times prior variance. Invalid inputs return NaNs.
#[inline]
pub fn evaluate_madhavan_smidt_specialist_inventory_quote_revision<S: Real>(
    spec: &MadhavanSmidtInventoryQuoteSpec<S>,
) -> MadhavanSmidtInventoryQuoteMetrics<S> {
    let prior_v = spec.fundamental_prior_variance;
    let noise_v = spec.signal_noise_variance;
    if !positive(prior_v)
        || !nonnegative(noise_v)
        || !nonnegative(spec.inventory_risk_aversion)
        || !nonnegative(spec.order_processing_cost)
        || !spec.signed_order_flow.all_lanes_finite()
        || !spec.order_flow_surprise.all_lanes_finite()
        || !spec.inventory_deviation.all_lanes_finite()
    {
        let nan = S::from_f64(f64::NAN);
        return MadhavanSmidtInventoryQuoteMetrics {
            bayesian_adverse_selection_lambda: nan,
            inventory_quote_shading: nan,
            total_quote_revision: nan,
            effective_half_spread: nan,
        };
    }

    // The usual V/(V+N) weight multiplies a signal in units of sqrt(V+N).
    let lambda_info = prior_v / joint_standard_deviation(prior_v, noise_v);

    let inv_shading = -spec.inventory_risk_aversion * prior_v * spec.inventory_deviation;
    let quote_rev = lambda_info * spec.order_flow_surprise + inv_shading;

    let half_spread = spec.order_processing_cost + lambda_info * spec.signed_order_flow.abs();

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
    let v = spec.trade_volume_lots.max_val(S::zero());
    let c_trans = spec.fixed_transitory_cost_c0 + spec.size_transitory_slope_c1 * v;
    let z_perm = spec.fixed_adverse_selection_z0 + spec.size_adverse_selection_slope_z1 * v;
    let half_tot = c_trans + z_perm;
    let full_spread = half_tot * S::from_f64(2.0);
    let adv_share = if half_tot.val() == 0. {
        S::zero()
    } else {
        z_perm / half_tot
    };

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
    /// Dealer reservation ask markup above true value (bps).
    pub dealer_ask_markup_bps: S,
}

/// Evaluates the Stoll (1978) dealer inventory holding-cost and immediacy spread model.
#[inline]
pub fn evaluate_stoll_dealer_inventory_holding_cost_spread<S: Real>(
    spec: &StollDealerInventorySpreadSpec<S>,
) -> StollDealerInventorySpreadMetrics<S> {
    let w0 = positive_or(spec.dealer_initial_wealth, 1e-4);
    let q = spec.transaction_dollar_size.abs();
    let bps = S::from_f64(10_000.0);

    // Stoll (1978) Eq. (13): proportional holding cost = (z / W_0) * sigma_i^2 * Q_i
    let risk_coeff = (spec.dealer_risk_aversion / w0) * spec.holding_period_return_variance;
    let hold_spread = risk_coeff * q;
    let mid_shading = -risk_coeff * spec.current_dollar_inventory;
    let tot_spread = hold_spread + spec.adverse_order_cost_ratio;
    let ask_markup = tot_spread * 0.5 + mid_shading;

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
    /// Expected round-trip spread (1−λ)(2φ+θ) accounting for midquote executions.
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
    let theta = spec.information_asymmetry_theta.max_val(S::zero());
    let phi = spec.order_processing_cost_phi.max_val(S::zero());
    let rho = spec
        .trade_sign_autocorrelation
        .max_val(-S::one())
        .min_val(S::one());
    let lam = spec
        .midquote_execution_prob
        .max_val(S::zero())
        .min_val(S::one());
    let two = S::from_f64(2.0);

    let quoted_spread = two * (phi + theta);
    let eff_spread = (S::one() - lam) * (two * phi + theta);

    let var_q = S::one() - lam;
    // MRR (11) includes the interaction of information and dealer costs.
    let innovation = theta * (S::one() - rho) * (S::one() + rho) * var_q;
    let info_var = theta * innovation;
    let trans_var = two * phi * phi * (S::one() - rho) * var_q;
    let tot_var = spec.public_news_variance + info_var + trans_var + two * phi * innovation;
    let info_share = if tot_var.val() == 0. {
        S::zero()
    } else {
        info_var / tot_var
    };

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
    /// Traded half-spread $h = S / 2 \ge 0$ (in currency units).
    pub traded_half_spread: S,
    /// Adverse-selection share of the half-spread $\alpha \in [0, 1]$.
    pub adverse_selection_share: S,
    /// Inventory holding-cost share $0 \le \beta \le 1 - \alpha$.
    pub inventory_holding_share: S,
    /// Probability of a trade-sign reversal $\pi \in [0, 1]$.
    pub trade_reversal_probability: S,
    /// Reference midquote price $P_0 > 0$.
    pub reference_price: S,
}

/// Analytical outputs from [`evaluate_huang_stoll_three_way_spread_decomposition`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HuangStollThreeWaySpreadMetrics<S> {
    /// Pure order-processing half-spread component $(1 - \alpha - \beta) h / P_0$ (in bps).
    pub order_processing_half_spread_bps: S,
    /// Midpoint revision after consecutive buys $[\alpha(2\pi) + \beta] h / P_0$ (in bps).
    pub surprise_quote_revision_bps: S,
    /// Negative serial covariance of transaction price changes $-\text{Cov}(\Delta P_t, \Delta P_{t-1})$ (in squared currency units).
    pub negative_price_change_serial_covariance: S,
    /// Twice the processing cost plus twice the consecutive-buy revision (bps).
    pub effective_three_way_spread_bps: S,
}

/// Huang & Stoll (1997), equations (21)–(25), with stationary binary trade
/// signs and independent public news. The spread cost uses consecutive buys.
/// Invalid probabilities, costs exceeding the spread or an invalid price return NaNs.
#[inline]
pub fn evaluate_huang_stoll_three_way_spread_decomposition<S: Real>(
    spec: &HuangStollThreeWaySpreadSpec<S>,
) -> HuangStollThreeWaySpreadMetrics<S> {
    let h = spec.traded_half_spread;
    let alpha = spec.adverse_selection_share;
    let beta = spec.inventory_holding_share;
    let pi = spec.trade_reversal_probability;
    let p0 = spec.reference_price;
    if !nonnegative(h)
        || ![alpha, beta, pi].into_iter().all(probability)
        || alpha.val() + beta.val() > 1.
        || !positive(p0)
    {
        let nan = S::from_f64(f64::NAN);
        return HuangStollThreeWaySpreadMetrics {
            order_processing_half_spread_bps: nan,
            surprise_quote_revision_bps: nan,
            negative_price_change_serial_covariance: nan,
            effective_three_way_spread_bps: nan,
        };
    }

    let cost = alpha + beta;
    let reversal = pi * 2.;
    let rho = S::one() - reversal;
    let half_bps = h / p0 * 10_000.;
    let order_proc_bps = (S::one() - cost) * half_bps;
    let quote_rev_bps = (alpha * reversal + beta) * half_bps;
    // With X_t = ΔP_t / h, equation (25) gives E[X_t | past] =
    // (cost - 2π) Q_{t-1} - αρ Q_{t-2}. Contract with X_{t-1}.
    let revision = beta + alpha * reversal * (S::one() + rho);
    let lag_one = reversal + rho * revision;
    let lag_two = revision - reversal;
    let neg_cov = (alpha * rho * lag_two - (cost - reversal) * lag_one) * h * h;

    HuangStollThreeWaySpreadMetrics {
        order_processing_half_spread_bps: order_proc_bps,
        surprise_quote_revision_bps: quote_rev_bps,
        negative_price_change_serial_covariance: neg_cov,
        effective_three_way_spread_bps: (order_proc_bps + quote_rev_bps) * 2.,
    }
}

/// Concentrated period with perfect shared information and a given number
/// of informed traders. The two liquidity orders are independent and Gaussian.
///
/// Reference: Admati, A. R., & Pfleiderer, P. (1988), "A Theory of Intraday
/// Patterns: Volume and Price Variability," *Review of Financial Studies*
/// 1(1), 3-40.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdmatiPfleidererIntradaySpec<S> {
    /// Fundamental asset payoff innovation variance $\Sigma_0 > 0$.
    pub fundamental_innovation_variance: S,
    /// Non-discretionary order-flow variance $\sigma_{u,\text{base}}^2 \ge 0$.
    pub baseline_noise_variance: S,
    /// Pooled discretionary variance $\sigma_{u,\text{disc}}^2 \ge 0$.
    pub discretionary_clustered_variance: S,
    /// Given informed trader count $n \ge 1$. Real values extend the
    /// fixed-count formulas for sensitivities.
    pub informed_trader_count: S,
    /// Information cost. It affects entry decisions only, so conditional
    /// on the supplied count its sensitivity is zero.
    pub information_acquisition_cost: S,
}

/// Analytical outputs from [`evaluate_admati_pfleiderer_intraday_concentrated_trading`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdmatiPfleidererIntradayMetrics<S> {
    /// Equilibrium Kyle price-impact slope $\lambda^*$ in the concentrated trading period.
    pub concentrated_kyle_lambda: S,
    /// Expected discretionary execution cost divided by expected absolute
    /// quantity, using the zero limit without discretionary demand.
    pub discretionary_liquidity_cost: S,
    /// Total expected trading volume in the concentrated period.
    pub concentrated_period_volume: S,
    /// Price change variance revealed in the concentrated period $\text{Var}(\Delta P_t) = \frac{n_{\text{inf}}}{n_{\text{inf}} + 1} \Sigma_0$.
    pub revealed_price_variance: S,
}

/// Admati & Pfleiderer (1988), Lemma 1 and equation (7). With the number of
/// informed traders fixed, liquidity demand influences depth and volume.
/// Invalid variances, trader counts or information costs return NaNs.
#[inline]
pub fn evaluate_admati_pfleiderer_intraday_concentrated_trading<S: Real>(
    spec: &AdmatiPfleidererIntradaySpec<S>,
) -> AdmatiPfleidererIntradayMetrics<S> {
    let sig_v2 = spec.fundamental_innovation_variance;
    let u_base = spec.baseline_noise_variance;
    let u_disc = spec.discretionary_clustered_variance;
    let n = spec.informed_trader_count;
    if !positive(sig_v2)
        || !nonnegative(u_base)
        || !nonnegative(u_disc)
        || u_base.val().max(u_disc.val()) == 0.
        || !n.all_lanes_finite()
        || n.val() < 1.
        || !nonnegative(spec.information_acquisition_cost)
    {
        let nan = S::from_f64(f64::NAN);
        return AdmatiPfleidererIntradayMetrics {
            concentrated_kyle_lambda: nan,
            discretionary_liquidity_cost: nan,
            concentrated_period_volume: nan,
            revealed_price_variance: nan,
        };
    }

    let np1 = n + S::one();
    let root_n = n.sqrt();
    let sigma_disc = u_disc.sqrt();
    let sigma_base = u_base.sqrt();
    let sigma_u = joint_standard_deviation(u_base, u_disc);
    let lam = (root_n / np1) * sig_v2.sqrt() / sigma_u;
    // Expected cost is λ Var(u_disc). Divide by its mean absolute size.
    let liq_cost = lam * sigma_disc * std::f64::consts::FRAC_PI_2.sqrt();
    // Gross volume includes crossed orders within the trader population
    // and the market maker's residual trade.
    let vol_tot =
        (sigma_base + sigma_disc + (root_n + np1.sqrt()) * sigma_u) / std::f64::consts::TAU.sqrt();

    AdmatiPfleidererIntradayMetrics {
        concentrated_kyle_lambda: lam,
        discretionary_liquidity_cost: liq_cost,
        concentrated_period_volume: vol_tot,
        revealed_price_variance: (n / np1) * sig_v2,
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
    /// Institutional order-splitting autocorrelation $0 \le \rho < 1$.
    pub order_imbalance_autocorrelation: S,
    /// Inventory pressure per standardized imbalance unit, in bps.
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

/// One-step inventory-pressure scenario illustrating the signs in Chordia
/// & Subrahmanyam (2004), Proposition 1. The quote reflects cumulative
/// imbalance plus the forecast of the next order. The full equilibrium
/// also needs supply and information variances. Invalid terms return NaNs.
#[inline]
pub fn evaluate_chordia_subrahmanyam_order_imbalance_autocorrelation_return<S: Real>(
    cfg: &ChordiaSubrahmanyamOrderImbalanceConfig<S>,
) -> ChordiaSubrahmanyamOrderImbalanceReport<S> {
    let oib_t = cfg.current_order_imbalance;
    let oib_lag = cfg.lagged_order_imbalance;
    let rho = cfg.order_imbalance_autocorrelation;
    let gam_mm = cfg.market_maker_inventory_cost_bps;
    if !oib_t.all_lanes_finite()
        || !oib_lag.all_lanes_finite()
        || !nonnegative(gam_mm)
        || !nonnegative(rho)
        || rho.val() >= 1.
    {
        let nan = S::from_f64(f64::NAN);
        return ChordiaSubrahmanyamOrderImbalanceReport {
            contemporaneous_imbalance_impact_bps: nan,
            conditional_lagged_imbalance_reversal_bps: nan,
            unconditional_order_splitting_drift_bps: nan,
            net_conditional_return_bps: nan,
        };
    }

    // Δ pressure = γ (Q_t + ρ Q_t - ρ Q_{t-1}).
    let contemp_bps = gam_mm * (S::one() + rho) * oib_t;
    let lag_rev_bps = -gam_mm * rho * oib_lag;
    let net_ret_bps = contemp_bps + lag_rev_bps;
    let uncond_drift_bps = -rho * lag_rev_bps;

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
    /// Signed trade volume in standardized lots, positive for buys.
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

/// Duration-impact scenario inspired by Dufour & Engle (2000). The four-second
/// reference interval, inverse log-duration response, signed log-volume and
/// 65% surcharge multiplier are local assumptions. No VAR is fitted here.
#[inline]
pub fn evaluate_dufour_engle_waiting_time_duration_price_impact<S: Real>(
    spec: &DufourEngleDurationPriceImpactSpec<S>,
) -> DufourEngleDurationPriceImpactMetrics<S> {
    let dt = positive_or(spec.inter_trade_waiting_duration_sec, 0.1);
    let g0 = spec.baseline_volume_impact_bps.max_val(S::zero());
    let g_tau = spec.duration_information_sensitivity.max_val(S::zero());
    let q = spec.signed_trade_volume;
    let rho_q = spec
        .quote_revision_var_persistence
        .max_val(S::zero())
        .min_val(S::from_f64(0.9));

    // Shorter inter-trade duration dt increases information multiplier via smooth log/exponential decay
    let info_mult = S::one() + g_tau / (dt * 0.25).ln_1p();
    let vol_factor = if q.val() < 0. {
        -(-q).ln_1p()
    } else {
        q.ln_1p()
    };
    let inst_rev = g0 * vol_factor * info_mult;
    let perm_impact = inst_rev / (S::one() - rho_q);
    let spread_surcharge = inst_rev.abs() * (info_mult - S::one()) * 0.65;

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
    /// Unconditional baseline return volatility $\sigma_0 \ge 0$ (bps/day).
    pub baseline_return_volatility_bps: S,
    /// Frequency loading in bps per square root of a thousand trades.
    pub transaction_frequency_sensitivity: S,
    /// Conditional size loading in bps per square root of a hundred shares.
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
    /// RMS price movement per trade if independent trades explain all daily variance (bps).
    pub per_trade_information_impact_bps: S,
}

/// Scenario inspired by Jones, Kaul & Lipson (1994). The supplied loadings
/// multiply square roots of count and size separately. Their relative
/// importance depends on the inputs. With no trades, only the baseline
/// contributes and per-trade impact is undefined. The frequency share
/// requires a nonzero trading contribution. Invalid terms return NaNs.
#[inline]
pub fn evaluate_jones_kaul_lipson_trade_frequency_versus_size_volatility<S: Real>(
    spec: &JonesKaulLipsonTradeFrequencyVolSpec<S>,
) -> JonesKaulLipsonTradeFrequencyVolMetrics<S> {
    let n_tr = spec.daily_transaction_count_k;
    let q_avg = spec.average_trade_size_hundreds;
    let sig0 = spec.baseline_return_volatility_bps;
    let a_n = spec.transaction_frequency_sensitivity;
    let a_q = spec.conditional_trade_size_sensitivity;
    let nan = S::from_f64(f64::NAN);
    if ![n_tr, q_avg, sig0, a_n, a_q].into_iter().all(nonnegative)
        || (n_tr.val() > 0. && q_avg.val() == 0.)
    {
        return JonesKaulLipsonTradeFrequencyVolMetrics {
            total_daily_volatility_bps: nan,
            transaction_frequency_volatility_bps: nan,
            frequency_explanatory_share: nan,
            per_trade_information_impact_bps: nan,
        };
    }

    if n_tr.val() == 0. {
        return JonesKaulLipsonTradeFrequencyVolMetrics {
            total_daily_volatility_bps: sig0,
            transaction_frequency_volatility_bps: S::zero(),
            frequency_explanatory_share: nan,
            per_trade_information_impact_bps: nan,
        };
    }
    let root_count = n_tr.sqrt();
    let freq_comp = a_n * root_count;
    let size_comp = a_q * q_avg.sqrt();
    let total_vol = sig0 + freq_comp + size_comp;
    let trading = freq_comp + size_comp;
    let freq_share = if trading.val() > 0. {
        freq_comp / trading
    } else {
        nan
    };
    let per_trade_impact = total_vol / (root_count * 1000_f64.sqrt());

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

/// Supplied-response scenario for Hasbrouck (1991) permanent impact and
/// information share. The local rule discounts the cumulative response by
/// half the inventory damping input. Orthogonal public shocks enter directly.
#[inline]
pub fn evaluate_hasbrouck_var_trade_innovation_information_share<S: Real>(
    spec: &HasbrouckVarTradeInformationSpec<S>,
) -> HasbrouckVarTradeInformationMetrics<S> {
    let b0 = spec.contemporaneous_trade_impact_bps.max_val(S::zero());
    let lag_mult = spec.lagged_var_impulse_multiplier.max_val(S::zero());
    let var_v = spec.trade_innovation_variance.max_val(S::zero());
    let var_eps = spec
        .public_quote_innovation_variance_bps2
        .max_val(S::zero());
    let inv_damp = spec
        .inventory_reversal_damping
        .max_val(S::zero())
        .min_val(S::from_f64(0.85));

    let long_run_permanent_impact_bps =
        b0 * (S::one() + lag_mult) * (S::one() - S::from_f64(0.5) * inv_damp);
    // Absorb the innovation units before the second impact multiplication.
    let trade_correlated_random_walk_variance_bps2 =
        long_run_permanent_impact_bps * var_v * long_run_permanent_impact_bps;
    let total_efficient_price_variance_bps2 = trade_correlated_random_walk_variance_bps2 + var_eps;
    let hasbrouck_trade_information_share_r2 = if total_efficient_price_variance_bps2.val() == 0. {
        S::zero()
    } else {
        trade_correlated_random_walk_variance_bps2 / total_efficient_price_variance_bps2
    };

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
    /// Signed execution impact in bps including one half-spread. Zero for no trade.
    pub expected_price_impact_bps: S,
    /// Maximum zero-threshold trade size (in $\%$ of shares outstanding) keeping impact below $25$ bps.
    pub twenty_five_bps_capacity_turnover_pct: S,
    /// Adverse selection share of total execution cost.
    pub adverse_selection_cost_share: S,
}

/// Net turnover scenario inspired by Breen, Hodrick & Korajczyk (2002),
/// *Management Science* 48(4), 470–483. The weights 145, 0.38 and 0.45
/// are illustrative inputs to the local slope rule. It adds a half-spread
/// separately to signed execution costs.
#[inline]
pub fn evaluate_breen_hodrick_korajczyk_equity_turnover_net_order_flow_impact<S: Real>(
    spec: &BreenHodrickKorajczykTurnoverImpactSpec<S>,
) -> BreenHodrickKorajczykTurnoverImpactMetrics<S> {
    let nto = spec.net_share_turnover_pct;
    let ln_cap = positive_or(spec.log_market_capitalization, 1.);
    let inst = spec
        .institutional_ownership_fraction
        .max_val(S::zero())
        .min_val(S::one());
    let sig = spec.recent_return_volatility.max_val(S::zero());
    let q_spread = spec.quoted_spread_bps.max_val(S::zero());

    // Larger market cap and higher institutional ownership deepen book resilience and reduce beta_BHK:
    let predicted_turnover_impact_slope = (S::from_f64(145.0) * sig / ln_cap)
        * (S::one() - S::from_f64(0.38) * inst)
        + S::from_f64(0.45) * q_spread;
    let half = q_spread * 0.5;
    let slope = predicted_turnover_impact_slope * 10.;
    let impact = slope * nto;
    let expected_price_impact_bps = if nto.val() == 0. {
        S::zero()
    } else {
        impact + half * nto.val().signum()
    };
    let twenty_five_bps_capacity_turnover_pct =
        (S::from_f64(25.) - half).max_val(S::zero()) / slope;
    let adverse_selection_cost_share = if expected_price_impact_bps.val() == 0. {
        S::zero()
    } else {
        impact / expected_price_impact_bps
    };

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
    /// Probability of an information event occurring ($\alpha_{\text{event}} \in [0, 1]$).
    pub information_event_probability: S,
    /// Conditional fraction of informed traders when an event occurs ($\mu_{\text{inf}} \in [0, 1]$).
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

/// Easley & O'Hara (1987), Propositions 1 and 2, for the first trade with
/// equally likely good and bad news and symmetric liquidity demand.
/// The informed trade only blocks at the separating boundary. In pooling
/// they earn the same expected profit at either size. Both liquidity sizes
/// must occur with positive probability. Invalid terms return NaNs.
#[inline]
pub fn evaluate_easley_ohara_trade_size_adverse_selection_separating_equilibrium<S: Real>(
    spec: &EasleyOHaraTradeSizeAdverseSelectionSpec<S>,
) -> EasleyOHaraTradeSizeAdverseSelectionMetrics<S> {
    let alpha = spec.information_event_probability;
    let mu = spec.informed_trader_fraction;
    let xi = spec.uninformed_large_trade_fraction;
    let dv_bps = spec.fundamental_value_range_bps;
    let q_ratio = spec.block_to_small_size_ratio;
    if !probability(alpha)
        || !probability(mu)
        || alpha.val() * mu.val() >= 1.
        || !positive(xi)
        || xi.val() >= 1.
        || !positive(dv_bps)
        || !q_ratio.all_lanes_finite()
        || q_ratio.val() <= 1.
    {
        let nan = S::from_f64(f64::NAN);
        return EasleyOHaraTradeSizeAdverseSelectionMetrics {
            large_block_informed_posterior: nan,
            large_block_bid_ask_spread_bps: nan,
            small_trade_bid_ask_spread_bps: nan,
            trade_size_spread_slope_bps: nan,
        };
    }

    let informed = alpha * mu;
    let large_noise = (S::one() - informed) * xi;
    let (large_block_informed_posterior, small_trade_informed_posterior) =
        if (q_ratio.val() - 1.) * large_noise.val() >= informed.val() {
            (informed / (informed + large_noise), S::zero())
        } else {
            // Dealer break-even and r(1 - p_large) = 1 - p_small.
            let extra = q_ratio - S::one();
            let small = informed - extra * large_noise;
            ((extra + small) / q_ratio, small)
        };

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
