//! Credit-split, equity-linked hazard, CoCo/AT1 trigger, illiquidity, prepayment IO/PO,
//! callable-puttable game, LYON, convertible arbitrage, and pledged exchangeable bond models.

use super::tf_and_afv_pde::{
    ConvertibleBondSpec, NoticePeriodConvertibleSpec, annuity, assert_nonnegative,
    coupon_step_table, crr_step, tf_step_discounts, validate_notice_spec, validated_crr_step,
};
use ql_ad::Real;
use ql_math::norm_cdf;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ThorpKassoufCalamosConvertibleArbSpec<T: Real = f64> {
    pub stock_price: T,
    pub conversion_ratio: T,
    pub convertible_market_price: T,
    pub face_value: T,
    pub annual_coupon_rate: T,
    pub stock_dividend_yield: T,
    pub risk_free_rate: T,
    pub credit_spread: T,
    pub short_stock_rebate_rate: T,
    pub implied_volatility: T,
    pub realized_volatility: T,
    pub maturity: T,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ThorpKassoufCalamosConvertibleArbReport<T: Real = f64> {
    pub conversion_parity: T,
    pub conversion_premium_ratio: T,
    pub straight_bond_investment_floor: T,
    pub theoretical_convertible_value: T,
    pub delta_neutral_short_shares: T,
    pub convertible_gamma: T,
    pub annual_cash_flow_advantage: T,
    pub breakeven_payback_years: T,
    pub expected_annual_gamma_carry_pnl: T,
}
pub fn analyze_thorp_kassouf_calamos_convertible_arbitrage<T: Real>(
    s: &ThorpKassoufCalamosConvertibleArbSpec<T>,
) -> ThorpKassoufCalamosConvertibleArbReport<T> {
    let t = s.maturity.max_val(T::from_f64(1e-12));
    let parity = s.stock_price * s.conversion_ratio;
    let y = (s.risk_free_rate + s.credit_spread).max_val(T::from_f64(1e-8));
    let exp_yt = (-y * t).exp();
    let coupon_pv = s.annual_coupon_rate * s.face_value * (T::one() - exp_yt) / y;
    let floor = coupon_pv + s.face_value * exp_yt;
    let vol = s.implied_volatility.max_val(T::from_f64(1e-8));
    let vol_sqrt_t = vol * t.sqrt();
    let d1 = ((s.stock_price / (s.face_value / s.conversion_ratio + T::from_f64(1e-14))).ln()
        + (s.risk_free_rate - s.stock_dividend_yield + T::from_f64(0.5) * vol * vol) * t)
        / vol_sqrt_t;
    let d2 = d1 - vol_sqrt_t;
    let div_df = (-s.stock_dividend_yield * t).exp();
    let nd1 = d1.norm_cdf();
    let call = s.stock_price * div_df * nd1
        - (s.face_value / s.conversion_ratio) * (-(s.risk_free_rate) * t).exp() * d2.norm_cdf();
    let theo = floor + call * s.conversion_ratio;
    let delta = s.conversion_ratio * div_df * nd1;
    let gamma = s.conversion_ratio * div_df * d1.norm_pdf() / (s.stock_price * vol_sqrt_t);
    let adv = s.annual_coupon_rate * s.face_value
        + s.short_stock_rebate_rate * s.stock_price * delta
        - s.stock_dividend_yield * s.stock_price * delta
        - s.credit_spread * floor;
    let pay = (s.convertible_market_price - parity).abs() / (adv.abs() + T::from_f64(1e-14));
    let carry = gamma
        * s.stock_price
        * s.stock_price
        * (s.realized_volatility * s.realized_volatility
            - s.implied_volatility * s.implied_volatility)
        / T::from_f64(2.0)
        + adv;
    ThorpKassoufCalamosConvertibleArbReport {
        conversion_parity: parity,
        conversion_premium_ratio: s.convertible_market_price / parity.max_val(T::from_f64(1e-14))
            - T::one(),
        straight_bond_investment_floor: floor,
        theoretical_convertible_value: theo,
        delta_neutral_short_shares: delta,
        convertible_gamma: gamma,
        annual_cash_flow_advantage: adv,
        breakeven_payback_years: pay,
        expected_annual_gamma_carry_pnl: carry,
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DavidsonLevinFourFactorIoPoSpec<T: Real = f64> {
    pub initial_balance: T,
    pub gross_wac_rate: T,
    pub net_passthrough_coupon: T,
    pub current_mortgage_rate: T,
    pub base_turnover_cpr: T,
    pub max_refi_cpr: T,
    pub burnout_sensitivity_beta: T,
    pub seasonality_amplitude: T,
    pub oas_discount_rate: T,
    pub num_periods: usize,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DavidsonLevinFourFactorIoPoReport<T: Real = f64> {
    pub terminal_pool_factor: T,
    pub average_realized_cpr: T,
    pub passthrough_present_value: T,
    pub io_strip_present_value: T,
    pub po_strip_present_value: T,
    pub io_po_strip_conservation_error: T,
    pub io_effective_rate_sensitivity: T,
    pub po_effective_rate_sensitivity: T,
}
pub fn evaluate_davidson_levin_four_factor_prepayment_io_po<T: Real>(
    s: &DavidsonLevinFourFactorIoPoSpec<T>,
) -> DavidsonLevinFourFactorIoPoReport<T> {
    let mut bal = T::one();
    let mut dbal_dr = T::zero();
    let mut io = T::zero();
    let mut po = T::zero();
    let mut dio_dr = T::zero();
    let mut dpo_dr = T::zero();
    let n_per = s.num_periods.max(1);
    let exp_arg = (T::from_f64(-40.0)
        * (s.gross_wac_rate - s.current_mortgage_rate - T::from_f64(0.005)))
    .exp();
    let sig = T::one() / (T::one() + exp_arg);
    let dsig_drmtg = -T::from_f64(40.0) * exp_arg * sig * sig;
    let c_m = s.net_passthrough_coupon / T::from_f64(12.0);
    let exp_neg_oas_dt = (-s.oas_discount_rate / T::from_f64(12.0)).exp();
    let mut disc = exp_neg_oas_dt;
    for i in 1..=n_per {
        let age = T::from_f64((i as f64 / 30.0).min(1.0));
        let bal_safe = bal.max_val(T::from_f64(1e-12));
        let burnout = (bal_safe.ln() * s.burnout_sensitivity_beta).exp();
        let dburn_dbal = s.burnout_sensitivity_beta * burnout / bal_safe;
        let refi = s.max_refi_cpr * burnout * sig;
        let drefi_dr = s.max_refi_cpr * (dburn_dbal * dbal_dr * sig + burnout * dsig_drmtg);
        let seas = T::one()
            + s.seasonality_amplitude * T::from_f64((i as f64 * std::f64::consts::PI / 6.0).sin());
        let cpr_annual = ((s.base_turnover_cpr * age + refi) * seas)
            .min_val(T::from_f64(0.95))
            .max_val(T::from_f64(1e-6));
        let dcpr_dr = drefi_dr * seas;
        let one_minus_cpr = (T::one() - cpr_annual).max_val(T::from_f64(1e-6));
        let smm = T::one() - one_minus_cpr.powf(1.0 / 12.0);
        let dsmm_dr = (T::one() - smm) / (T::from_f64(12.0) * one_minus_cpr) * dcpr_dr;
        io += bal * c_m * disc;
        dio_dr += dbal_dr * c_m * disc;
        let pre = if i == n_per { bal } else { bal * smm };
        let dpre_dr = if i == n_per {
            dbal_dr
        } else {
            dbal_dr * smm + bal * dsmm_dr
        };
        po += pre * disc;
        dpo_dr += dpre_dr * disc;
        let next_bal = bal * (T::one() - smm);
        dbal_dr = dbal_dr * (T::one() - smm) - bal * dsmm_dr;
        bal = next_bal;
        disc *= exp_neg_oas_dt;
    }
    let pv = io + po;
    let avg = T::one()
        - (bal.max_val(T::from_f64(1e-12)).ln() * T::from_f64(12.0 / (n_per as f64))).exp();
    let err = (pv - io - po) * s.initial_balance;
    DavidsonLevinFourFactorIoPoReport {
        terminal_pool_factor: bal,
        average_realized_cpr: avg,
        passthrough_present_value: pv * s.initial_balance,
        io_strip_present_value: io * s.initial_balance,
        po_strip_present_value: po * s.initial_balance,
        io_po_strip_conservation_error: (err * err + T::from_f64(1e-30)).sqrt(),
        io_effective_rate_sensitivity: dio_dr * s.initial_balance,
        po_effective_rate_sensitivity: dpo_dr * s.initial_balance,
    }
}

// Tsiveriotis & Fernandes (1998, J. Fixed Income) & De Spiegeleer-Schoutens (2011, Ch. 7)
// Credit-Blended Convertible Bond (Split Cash-Only Debt vs. Equity-Conversion Discounting) Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TsiveriotisFernandesSplitConvertibleSpec<T: Real = f64> {
    pub stock_price_s0: T,
    pub conversion_ratio_cr: T,
    pub par_redemption_value: T,
    pub annual_coupon_rate_c: T,
    pub risk_free_rate_r: T,
    pub credit_spread_sc: T,
    pub dividend_yield_q: T,
    pub equity_volatility_sigma: T,
    pub maturity_years_t: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TsiveriotisFernandesSplitConvertibleReport<T: Real = f64> {
    pub parity_conversion_value: T,
    pub risky_straight_bond_floor: T,
    pub risk_neutral_conversion_probability: T,
    pub equity_settled_component_pv: T,
    pub cash_only_debt_component_pv: T,
    pub tsiveriotis_fernandes_convertible_value: T,
    pub blended_effective_discount_rate: T,
    pub single_rate_risky_discount_wedge: T,
}

pub fn evaluate_tsiveriotis_fernandes_split_discount_convertible<T: Real>(
    spec: &TsiveriotisFernandesSplitConvertibleSpec<T>,
) -> TsiveriotisFernandesSplitConvertibleReport<T> {
    let s0 = spec.stock_price_s0.max_val(T::from_f64(1.0));
    let cr = spec.conversion_ratio_cr.max_val(T::from_f64(0.01));
    let par = spec.par_redemption_value.max_val(T::from_f64(10.0));
    let c = spec.annual_coupon_rate_c.max_val(T::zero());
    let r = spec.risk_free_rate_r;
    let sc = spec.credit_spread_sc;
    assert_nonnegative([sc], "finite nonnegative credit spread required");
    let q = spec.dividend_yield_q;
    let sig = spec.equity_volatility_sigma.max_val(T::from_f64(0.05));
    let t = spec.maturity_years_t.max_val(T::from_f64(0.25));

    let parity = cr * s0;
    let r_risky = r + sc;
    let df_risky = (-r_risky * t).exp();
    let coupon_pv_risky = par * c * annuity(r_risky, t);
    let bond_floor = coupon_pv_risky + par * df_risky;

    let k_conv = par / cr;
    let std = sig * t.sqrt();
    let d1 = ((s0 / k_conv).ln() + (r - q + T::from_f64(0.5) * sig * sig) * t) / std;
    let d2 = d1 - std;
    let p_conv = norm_cdf(d2);
    let nd1 = norm_cdf(d1);

    // Tsiveriotis-Fernandes (1998) split:
    // Equity-settled component E_0 is discounted at risk-free rate r (no credit spread on own stock delivery);
    // Cash-only debt component U_0 (non-conversion principal + coupons) is discounted at r + s_c:
    let eq_comp = cr * s0 * (-q * t).exp() * nd1;
    let cash_comp = coupon_pv_risky + par * df_risky * (T::one() - p_conv);
    let tf_val = eq_comp + cash_comp;

    // Naive single-rate risky discounting applies (r + s_c) to the embedded call as well:
    let call_risky = df_risky * (cr * s0 * ((r - q) * t).exp() * nd1 - par * p_conv);
    let single_risky_val = bond_floor + call_risky;
    let wedge = tf_val - single_risky_val;

    let w_eq = eq_comp / tf_val.max_val(T::from_f64(1.0));
    let r_blended = (T::one() - w_eq) * r_risky + w_eq * r;

    TsiveriotisFernandesSplitConvertibleReport {
        parity_conversion_value: parity,
        risky_straight_bond_floor: bond_floor,
        risk_neutral_conversion_probability: p_conv,
        equity_settled_component_pv: eq_comp,
        cash_only_debt_component_pv: cash_comp,
        tsiveriotis_fernandes_convertible_value: tf_val,
        blended_effective_discount_rate: r_blended,
        single_rate_risky_discount_wedge: wedge,
    }
}
// Brennan & Schwartz (1977, Journal of Finance 32(5), "Convertible Bonds: Valuation and
// Optimal Strategies for Call and Conversion"; 1980), Ingersoll (1977, JFE 4(3)),
// & De Spiegeleer & Schoutens (2011, The Handbook of Convertible Bonds, Ch. 4-6)
// Callable-Puttable Convertible Bond Game-Option Decomposition Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrennanSchwartzCallablePuttableCbSpec<T: Real = f64> {
    pub stock_price_s0: T,
    pub conversion_ratio_n_c: T,
    pub par_notional_n: T,
    pub coupon_rate_c: T,
    pub risk_free_rate_r: T,
    pub credit_spread_s_c: T,
    pub dividend_yield_q: T,
    pub equity_volatility_sigma_s: T,
    pub investor_put_price_k_put: T,
    pub issuer_call_trigger_price_k_call: T,
    pub maturity_years_t: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrennanSchwartzCallablePuttableCbReport<T: Real = f64> {
    pub straight_risky_bond_floor: T,
    pub conversion_parity_value: T,
    pub embedded_conversion_call_value: T,
    pub investor_put_floor_option_value: T,
    pub issuer_call_forcing_giveup_value: T,
    pub game_convertible_fair_value: T,
    pub effective_equity_dollar_delta: T,
}

pub fn evaluate_brennan_schwartz_callable_puttable_convertible_game<T: Real>(
    spec: &BrennanSchwartzCallablePuttableCbSpec<T>,
) -> BrennanSchwartzCallablePuttableCbReport<T> {
    let s0 = spec.stock_price_s0.max_val(T::from_f64(1.0));
    let n_c = spec.conversion_ratio_n_c.max_val(T::from_f64(0.01));
    let par = spec.par_notional_n.max_val(T::from_f64(1.0));
    let c = spec.coupon_rate_c;
    let r = spec.risk_free_rate_r;
    let s_c = spec.credit_spread_s_c.max_val(T::from_f64(0.0005));
    let q = spec.dividend_yield_q;
    let sig_s = spec.equity_volatility_sigma_s.max_val(T::from_f64(0.02));
    let k_put = spec.investor_put_price_k_put.max_val(T::from_f64(1.0));
    let k_call = spec
        .issuer_call_trigger_price_k_call
        .max_val(par + T::from_f64(1.0));
    let t = spec.maturity_years_t.max_val(T::from_f64(0.25));

    let y_risky = (r + s_c).max_val(T::from_f64(1e-4));
    let df_risky = (-y_risky * t).exp();
    let b_floor = par * ((c / y_risky) * (T::one() - df_risky) + df_risky);
    let parity = n_c * s0;

    let sqrt_t = t.sqrt();
    let std_s = sig_s * sqrt_t;
    let df_r = (-r * t).exp();
    let df_q = (-q * t).exp();
    let drift_t = (r - q + T::from_f64(0.5) * sig_s * sig_s) * t;

    // Conversion call option on n_c shares above effective per-share bond floor strike:
    let k_conv = (b_floor / n_c).max_val(T::from_f64(0.1));
    let d1_conv = ((s0 / k_conv).ln() + drift_t) / std_s;
    let d2_conv = d1_conv - std_s;
    let nd1_conv = norm_cdf(d1_conv);
    let c_conv = n_c * (s0 * df_q * nd1_conv - k_conv * df_r * norm_cdf(d2_conv));

    // Issuer forced-conversion call option above per-share call trigger S_call* = K_call / n_c:
    let s_call_star = (k_call / n_c).max_val(k_conv + T::from_f64(0.5));
    let d1_call = ((s0 / s_call_star).ln() + drift_t) / std_s;
    let d2_call = d1_call - std_s;
    let nd1_call = norm_cdf(d1_call);
    // Call protection attenuates issuer call-forcing by 0.5 over the life of the bond:
    let call_giveup =
        T::from_f64(0.5) * n_c * (s0 * df_q * nd1_call - s_call_star * df_r * norm_cdf(d2_call));

    // Investor put floor option at intermediate put date T_p = 0.5 * T on the risky bond floor:
    let t_p = T::from_f64(0.5) * t;
    let sig_b = T::from_f64(0.06) + T::from_f64(0.5) * t * s_c;
    let std_b = sig_b * t_p.sqrt();
    let d1_put = ((b_floor / k_put).ln() + T::from_f64(0.5) * sig_b * sig_b * t_p) / std_b;
    let d2_put = d1_put - std_b;
    let p_floor = (-r * t_p).exp() * (k_put * norm_cdf(-d2_put) - b_floor * norm_cdf(-d1_put));

    let cb_fair = b_floor + c_conv + p_floor - call_giveup;
    let eq_delta = n_c * df_q * (nd1_conv - T::from_f64(0.5) * nd1_call);

    BrennanSchwartzCallablePuttableCbReport {
        straight_risky_bond_floor: b_floor,
        conversion_parity_value: parity,
        embedded_conversion_call_value: c_conv,
        investor_put_floor_option_value: p_floor,
        issuer_call_forcing_giveup_value: call_giveup,
        game_convertible_fair_value: cb_fair,
        effective_equity_dollar_delta: eq_delta,
    }
}
/// Specification for the Tsiveriotis–Fernandes (1998) convertible bond Cash-Only vs. Equity credit split engine.
///
/// Reference: Tsiveriotis & Fernandes (1998, *Journal of Fixed Income* 8(2), "Valuing Convertible Bonds
/// with Credit Risk"), Ayache, Forsyth & Vetzal (2003), Tuckman & Serrat (2022).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TsiveriotisFernandesConvertibleSpec<T: Real> {
    /// Current underlying stock price $S_0$.
    pub spot_price_s0: T,
    /// Conversion ratio $\gamma_{\text{conv}}$ (shares per bond).
    pub conversion_ratio_gamma: T,
    /// Bond redemption par value $F_{\text{par}}$.
    pub par_value: T,
    /// Annualized coupon rate $c$.
    pub coupon_rate_c: T,
    /// Risk-free interest rate $r$.
    pub risk_free_rate_r: T,
    /// Issuer credit spread $s_c$ applied to the Cash-Only Convertible Bond (COCB) component $U$.
    pub credit_spread_sc: T,
    /// Underlying stock dividend yield $q$.
    pub dividend_yield_q: T,
    /// Stock return volatility $\sigma$.
    pub equity_volatility_sigma: T,
    /// Issuer call price $K_{\text{call}}$.
    pub call_price_k: T,
    /// Maturity $T$ (in years).
    pub maturity_years_t: T,
}

/// Analytics returned by [`evaluate_tsiveriotis_fernandes_convertible_bond_credit_split`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TsiveriotisFernandesConvertibleAnalytics<T: Real> {
    /// Total convertible bond value $V_0 = U_0 + E_0$.
    pub convertible_bond_value: T,
    /// Cash-Only Convertible Bond (COCB) credit-risky component $U_0$.
    pub cash_only_cocb_component: T,
    /// Credit-risk-free equity conversion component $E_0 = V_0 - U_0$.
    pub equity_conversion_component: T,
    /// Effective blended credit discount spread $s_{\text{eff}} = s_c \cdot (U_0 / V_0)$.
    pub effective_blended_credit_spread: T,
}

/// Evaluates the Tsiveriotis–Fernandes (1998) coupled two-component $(V, U)$ backward induction on a
/// 4-step binomial lattice with smooth conversion and call exercise boundaries.
pub fn evaluate_tsiveriotis_fernandes_convertible_bond_credit_split<T: Real>(
    spec: &TsiveriotisFernandesConvertibleSpec<T>,
) -> TsiveriotisFernandesConvertibleAnalytics<T> {
    const STEPS: usize = 4;
    let t = spec.maturity_years_t.max_val(T::from_f64(1e-4));
    let dt = t / T::from_f64(STEPS as f64);
    let sig = spec.equity_volatility_sigma.max_val(T::from_f64(1e-4));
    let sig_sqrt_dt = sig * dt.sqrt();
    let (_, _, p_up) = crr_step(spec.risk_free_rate_r - spec.dividend_yield_q, sig, dt);
    let p_dn = T::one() - p_up;

    let (df_rf, df_risky) = tf_step_discounts(spec.risk_free_rate_r, spec.credit_spread_sc, dt);
    let step_coupon = spec.par_value * spec.coupon_rate_c * dt;
    let final_redemption = spec.par_value;
    let temp = spec.par_value * T::from_f64(0.06);

    let mut v_nodes = [T::zero(); STEPS + 1];
    let mut u_nodes = [T::zero(); STEPS + 1];

    // Terminal payoff at step N
    for j in 0..=STEPS {
        let up_pow = (2 * j as isize - STEPS as isize) as f64;
        let s_nj = spec.spot_price_s0 * (sig_sqrt_dt * T::from_f64(up_pow)).exp();
        let cv_nj = spec.conversion_ratio_gamma * s_nj;
        let pi_conv = T::one() / (T::one() + (-(cv_nj - final_redemption) / temp).exp());
        v_nodes[j] = pi_conv * cv_nj + (T::one() - pi_conv) * final_redemption;
        u_nodes[j] = (T::one() - pi_conv) * final_redemption;
    }

    // Backward induction across steps n = STEPS-1 ..= 0
    for n in (0..STEPS).rev() {
        for j in 0..=n {
            let up_pow = (2 * j as isize - n as isize) as f64;
            let s_nj = spec.spot_price_s0 * (sig_sqrt_dt * T::from_f64(up_pow)).exp();
            let cv_nj = spec.conversion_ratio_gamma * s_nj;

            // Cash-only part + period coupon discounted at risky rate r + s_c
            let u_cont = df_risky * (p_up * u_nodes[j + 1] + p_dn * u_nodes[j] + step_coupon);
            // Equity part E = V - U discounted at risk-free rate r
            let e_up = v_nodes[j + 1] - u_nodes[j + 1];
            let e_dn = v_nodes[j] - u_nodes[j];
            let e_cont = df_rf * (p_up * e_up + p_dn * e_dn);
            let v_cont = u_cont + e_cont;

            // Smooth issuer call at K_call and smooth holder conversion at cv_nj
            let pi_call = T::one() / (T::one() + (-(v_cont - spec.call_price_k) / temp).exp());
            let v_after_call = (T::one() - pi_call) * v_cont + pi_call * spec.call_price_k;
            let u_after_call = (T::one() - pi_call) * u_cont + pi_call * spec.call_price_k;

            let pi_conv = T::one() / (T::one() + (-(cv_nj - v_after_call) / temp).exp());
            v_nodes[j] = pi_conv * cv_nj + (T::one() - pi_conv) * v_after_call;
            u_nodes[j] = (T::one() - pi_conv) * u_after_call;
        }
    }

    let v0 = v_nodes[0];
    let u0 = u_nodes[0];
    let e0 = v0 - u0;
    let s_eff = spec.credit_spread_sc * (u0 / v0.max_val(T::from_f64(1e-6)));

    TsiveriotisFernandesConvertibleAnalytics {
        convertible_bond_value: v0,
        cash_only_cocb_component: u0,
        equity_conversion_component: e0,
        effective_blended_credit_spread: s_eff,
    }
}

/// Input specification for the Andersen & Buffum (2004, *J. Computational Finance* 7(3)) /
/// Ayache, Forsyth & Vetzal (2003, *JCF* 7(1)) convertible bond model with equity-linked
/// default intensity $\lambda(S) = \lambda_0 (S_0 / S)^p$ and jump-to-default stock drop.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AndersenBuffumConvertibleBondSpec<T: Real> {
    /// Current stock price $S_0$ (e.g., $95.0$).
    pub spot_price_s0: T,
    /// Conversion ratio $\gamma_{\text{conv}}$ shares per $100$ par bond (e.g., $1.0$).
    pub conversion_ratio: T,
    /// Baseline credit hazard intensity $\lambda_0$ at $S_0$ (e.g., $0.028$).
    pub baseline_hazard_lambda0: T,
    /// Equity-hazard power elasticity $p > 0$ in $\lambda(S) = \lambda_0 (S_0 / S)^p$ (e.g., $1.25$).
    pub hazard_power_elasticity_p: T,
    /// Fractional bond recovery rate $R_{\text{bond}} \in (0, 1)$ on par $100$ upon default (e.g., $0.40$).
    pub bond_recovery_rate_r: T,
    /// Annual coupon rate $c$ on $100$ par (e.g., $0.045$).
    pub coupon_rate_c: T,
    /// Risk-free interest rate $r$ (e.g., $0.038$).
    pub risk_free_rate_r: T,
    /// Diffusive stock volatility $\sigma$ over period $\Delta t = 1$ year (e.g., $0.28$).
    pub stock_volatility_sigma: T,
}

/// Analytics returned by [`evaluate_andersen_buffum_equity_linked_hazard_convertible_bond`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AndersenBuffumConvertibleBondAnalytics<T: Real> {
    /// Down-state equity-linked default hazard $\lambda(S_d) = \lambda_0 (S_0 / S_d)^p$.
    pub down_state_hazard_intensity: T,
    /// Default-adjusted risk-neutral up-branch stock probability $q_u$.
    pub default_compensated_up_probability: T,
    /// Straight corporate bond floor value per $100$ par under state-dependent hazard.
    pub straight_bond_floor_value: T,
    /// Total Andersen–Buffum convertible bond value per $100$ par.
    pub convertible_bond_value: T,
}

/// Evaluates the Andersen & Buffum (2004) / Ayache, Forsyth & Vetzal (2003) convertible bond
/// under equity-linked default hazard $\lambda(S) = \lambda_0 (S_0 / S)^p$ where stock drops
/// to zero on default (requiring total-return drift compensation $r + \lambda(S)$ on surviving paths).
pub fn evaluate_andersen_buffum_equity_linked_hazard_convertible_bond<T: Real>(
    spec: &AndersenBuffumConvertibleBondSpec<T>,
) -> AndersenBuffumConvertibleBondAnalytics<T> {
    let par = T::from_f64(100.0);
    let s0 = spec.spot_price_s0;
    let sig = spec.stock_volatility_sigma;
    let r = spec.risk_free_rate_r;
    let lam0 = spec.baseline_hazard_lambda0;
    let p_el = spec.hazard_power_elasticity_p;
    let half = T::from_f64(0.5);

    // Surviving binomial stock nodes S_u, S_d over dt = 1.0 with jump-to-default drift r + lam0
    let u = sig.exp();
    let d = T::one() / u;
    let s_u = s0 * u;
    let s_d = s0 * d;

    // State-dependent hazard intensities lambda(S_u), lambda(S_d)
    let lam_u = lam0 * (s0 / s_u).pow(p_el);
    let lam_d = lam0 * (s0 / s_d).pow(p_el);
    let lam_eff = half * (lam0 + half * (lam_u + lam_d));

    let surv_prob = (-lam_eff).exp();
    // Conditional on survival, E[S_1 | survive] = S_0 * exp(r + lam_eff)
    let q_u = ((r + lam_eff).exp() - d) / (u - d);
    let q_d = T::one() - q_u;

    let cpn = par * spec.coupon_rate_c;
    let straight_redemption = par + cpn;
    let conv_u = spec.conversion_ratio * s_u + cpn;
    let conv_d = spec.conversion_ratio * s_d + cpn;

    // Smooth max(conversion, straight_redemption) at u and d
    let eps_sm = T::from_f64(1e-6);
    let diff_u = conv_u - straight_redemption;
    let diff_d = conv_d - straight_redemption;
    let payoff_u = straight_redemption + half * (diff_u + (diff_u * diff_u + eps_sm).sqrt());
    let payoff_d = straight_redemption + half * (diff_d + (diff_d * diff_d + eps_sm).sqrt());

    let df = (-r).exp();
    let default_recovery_payoff = par * spec.bond_recovery_rate_r;

    let straight_val =
        df * (surv_prob * straight_redemption + (T::one() - surv_prob) * default_recovery_payoff);
    let cb_val = df
        * (surv_prob * (q_u * payoff_u + q_d * payoff_d)
            + (T::one() - surv_prob) * default_recovery_payoff);

    AndersenBuffumConvertibleBondAnalytics {
        down_state_hazard_intensity: lam_d,
        default_compensated_up_probability: q_u,
        straight_bond_floor_value: straight_val,
        convertible_bond_value: cb_val,
    }
}
/// Input specification for the Pennacchi (2010, *JMCB*), Glasserman & Nouri (2012,
/// *Management Science* 58(10)), and Sundaresan & Wang (2015, *Journal of Finance* 70(2))
/// Contingent Convertible (CoCo / AT1) CET1 capital-ratio trigger valuation engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PennacchiSundaresanCocoAt1TriggerSpec<T: Real> {
    /// Current Common Equity Tier 1 (CET1) capital ratio $c_0 > c_{\text{trig}}$ (e.g., $0.132$).
    pub current_cet1_ratio_c0: T,
    /// Contractual CET1 absorption trigger ratio $c_{\text{trig}} > 0$ (e.g., $0.070$).
    pub trigger_cet1_ratio_c_trig: T,
    /// Risk-neutral CET1 ratio drift $\mu_c$ (e.g., $0.008$).
    pub cet1_drift_mu_c: T,
    /// Annualized CET1 log-volatility $\sigma_c > 0$ (e.g., $0.19$).
    pub cet1_volatility_sigma_c: T,
    /// Contractual AT1 annualized coupon rate $q_{\text{AT1}} > 0$ (e.g., $0.068$).
    pub at1_coupon_rate_q: T,
    /// Mandatory equity conversion fraction $\chi_{\text{conv}} \in [0, 1]$ (vs. permanent write-down) (e.g., $0.45$).
    pub equity_conversion_share_chi: T,
    /// Principal write-down loss severity $L_{\text{wd}} \in (0, 1)$ upon trigger breach (e.g., $0.85$).
    pub write_down_loss_severity_lwd: T,
    /// Risk-free discount rate $r > 0$ (e.g., $0.038$).
    pub risk_free_rate_r: T,
    /// Valuation horizon $T > 0$ in years (e.g., $5.0$).
    pub horizon_years_t: T,
}

/// Analytics returned by [`evaluate_pennacchi_sundaresan_coco_at1_trigger_valuation`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PennacchiSundaresanCocoAt1TriggerAnalytics<T: Real> {
    /// Reflection-principle first-passage CET1 trigger breach probability $P_{\text{trig}}(T) \in (0, 1)$.
    pub first_passage_trigger_probability: T,
    /// Effective loss-given-trigger $\text{LGT}_{\text{CoCo}} \in (0, 1)$ across write-down and conversion legs.
    pub effective_loss_given_trigger: T,
    /// CoCo / AT1 fair price per $100$ par notional.
    pub coco_at1_fair_price_pct: T,
    /// Implied CoCo credit spread over the risk-free curve in basis points.
    pub coco_implied_credit_spread_bps: T,
}

/// Evaluates the Pennacchi (2010), Glasserman & Nouri (2012), and Sundaresan & Wang (2015)
/// structural first-passage CET1 trigger probability:
/// $$P_{\text{trig}}(T) = \Phi\!\left(\frac{b_c - \nu_c T}{\sigma_c\sqrt{T}}\right) + \exp\!\left(\frac{2\nu_c b_c}{\sigma_c^2}\right)\Phi\!\left(\frac{b_c + \nu_c T}{\sigma_c\sqrt{T}}\right), \qquad b_c = \ln(c_{\text{trig}} / c_0),$$
/// effective trigger loss $\text{LGT}_{\text{CoCo}}$, and CoCo AT1 fair value per $100$ par.
pub fn evaluate_pennacchi_sundaresan_coco_at1_trigger_valuation<T: Real>(
    spec: &PennacchiSundaresanCocoAt1TriggerSpec<T>,
) -> PennacchiSundaresanCocoAt1TriggerAnalytics<T> {
    let c0 = spec.current_cet1_ratio_c0;
    let c_trig = spec.trigger_cet1_ratio_c_trig;
    let mu_c = spec.cet1_drift_mu_c;
    let sig_c = spec.cet1_volatility_sigma_c;
    let q = spec.at1_coupon_rate_q;
    let chi = spec.equity_conversion_share_chi;
    let lwd = spec.write_down_loss_severity_lwd;
    let r = spec.risk_free_rate_r;
    let t = spec.horizon_years_t;

    let b_c = (c_trig / c0).ln();
    let sig2 = sig_c * sig_c;
    let nu_c = mu_c - T::from_f64(0.5) * sig2;
    let std_t = sig_c * t.sqrt();

    let z1 = (b_c - nu_c * t) / std_t;
    let z2 = (b_c + nu_c * t) / std_t;
    let refl_weight = (T::from_f64(2.0) * nu_c * b_c / sig2).exp();
    let p_trig = norm_cdf(z1) + refl_weight * norm_cdf(z2);

    let eq_dilution_loss = T::from_f64(0.5) * lwd * (T::one() - c_trig / c0);
    let lgt = (T::one() - chi) * lwd + chi * eq_dilution_loss;

    let df = (-r * t).exp();
    let risky_annuity = annuity(r, t) * (T::one() - T::from_f64(0.5) * p_trig);
    let expected_redemption = T::one() - lgt * p_trig;
    let price_pct = T::from_f64(100.0) * (q * risky_annuity + df * expected_redemption);
    let spread_bps = T::from_f64(10_000.0) * (-expected_redemption.ln() / t);

    PennacchiSundaresanCocoAt1TriggerAnalytics {
        first_passage_trigger_probability: p_trig,
        effective_loss_given_trigger: lgt,
        coco_at1_fair_price_pct: price_pct,
        coco_implied_credit_spread_bps: spread_bps,
    }
}
/// Input specification for the Dick-Nielsen, Feldhütter & Lando (2012, *Journal
/// of Financial Economics* 103(3), 471–492, "Corporate Bond Liquidity Before
/// and After the Onset of the Subprime Crisis") Composite TRACE Corporate Bond
/// Illiquidity Index $\lambda_{\text{DFL}}$ and Regime Spread Multiplier.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DickNielsenFeldhutterLandoBondIlliquiditySpec<T: Real> {
    /// Amihud (2002) daily price impact in bps per $1M traded volume $A > 0$.
    pub amihud_price_impact_bp_per_mn: T,
    /// Feldhütter (2012) Imputed Roundtrip Cost (IRC) in bps $\text{IRC} > 0$.
    pub imputed_roundtrip_cost_bps: T,
    /// Quarterly standard deviation of daily Amihud price impact $\sigma_A > 0$.
    pub amihud_volatility_bp_per_mn: T,
    /// Quarterly standard deviation of Imputed Roundtrip Cost $\sigma_{\text{IRC}} > 0$.
    pub irc_volatility_bps: T,
    /// Quarterly bond turnover rate $\zeta_{\text{turn}} > 0$.
    pub turnover_rate_zeta: T,
    /// Credit-rating speculative-grade regime multiplier $M_{\text{rating}} \ge 1$.
    pub credit_rating_speculative_multiplier_m: T,
    /// Liquidity yield spread slope in bps per unit of $\lambda_{\text{DFL}}$, $\beta_{\text{DFL}} > 0$.
    pub crisis_regime_slope_beta_dfl: T,
}

/// Analytics returned by [`evaluate_dick_nielsen_feldhutter_lando_bond_illiquidity`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DickNielsenFeldhutterLandoBondIlliquidityAnalytics<T: Real> {
    /// Standardized four-metric TRACE composite illiquidity score $\lambda_{\text{DFL}}$.
    pub composite_dfl_illiquidity_index: T,
    /// Transaction cost level contribution (Amihud + IRC) to $\lambda_{\text{DFL}}$.
    pub level_transaction_cost_component: T,
    /// Liquidity risk / uncertainty contribution ($\sigma_A + \sigma_{\text{IRC}}$) to $\lambda_{\text{DFL}}$.
    pub liquidity_uncertainty_component: T,
    /// Implied corporate bond liquidity yield spread component $s_{\text{liq,bps}}$ (in bps).
    pub liquidity_yield_spread_component_bps: T,
}

/// Evaluates the Dick-Nielsen, Feldhütter & Lando (2012, *JFE* 103(3))
/// corporate bond illiquidity factor $\lambda_{\text{DFL}}$ as the equally
/// weighted composite of standardized Amihud (2002) price impact, Feldhütter
/// (2012) Imputed Roundtrip Cost (IRC), and their quarterly time-series
/// standard deviations, modulated by turnover attenuation:
/// $$\lambda_{\text{DFL}} = \frac{1}{4}\left(\frac{A}{5.0} + \frac{\text{IRC}}{25.0} + \frac{\sigma_A}{4.0} + \frac{\sigma_{\text{IRC}}}{15.0}\right)\left(1 + \frac{0.25}{1 + \zeta_{\text{turn}}}\right),$$
/// $$s_{\text{liq,bps}} = \beta_{\text{DFL}} \, M_{\text{rating}} \, \lambda_{\text{DFL}}.$$
#[inline]
pub fn evaluate_dick_nielsen_feldhutter_lando_bond_illiquidity<T: Real>(
    spec: &DickNielsenFeldhutterLandoBondIlliquiditySpec<T>,
) -> DickNielsenFeldhutterLandoBondIlliquidityAnalytics<T> {
    let one = T::one();
    let quarter = T::from_f64(0.25);

    let amihud = spec
        .amihud_price_impact_bp_per_mn
        .max_val(T::from_f64(0.05));
    let irc = spec.imputed_roundtrip_cost_bps.max_val(T::from_f64(0.5));
    let sig_a = spec.amihud_volatility_bp_per_mn.max_val(T::from_f64(0.05));
    let sig_irc = spec.irc_volatility_bps.max_val(T::from_f64(0.5));
    let zeta = spec.turnover_rate_zeta.max_val(T::from_f64(0.01));
    let m_rat = spec
        .credit_rating_speculative_multiplier_m
        .max_val(T::from_f64(0.5));
    let beta = spec.crisis_regime_slope_beta_dfl.max_val(T::from_f64(1.0));

    let z_a = amihud / T::from_f64(5.0);
    let z_irc = irc / T::from_f64(25.0);
    let z_sa = sig_a / T::from_f64(4.0);
    let z_sirc = sig_irc / T::from_f64(15.0);

    let turnover_mult = one + quarter / (one + zeta);
    let level_comp = quarter * (z_a + z_irc) * turnover_mult;
    let unc_comp = quarter * (z_sa + z_sirc) * turnover_mult;
    let lambda_dfl = level_comp + unc_comp;
    let spread_bps = beta * m_rat * lambda_dfl;

    DickNielsenFeldhutterLandoBondIlliquidityAnalytics {
        composite_dfl_illiquidity_index: lambda_dfl,
        level_transaction_cost_component: level_comp,
        liquidity_uncertainty_component: unc_comp,
        liquidity_yield_spread_component_bps: spread_bps,
    }
}

/// Configuration for the Ammann, Kind & Wilde (2003) callable convertible bond decomposition engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AmmannKindWildeConvertibleConfig<T: Real> {
    /// Conversion parity (as percentage of par, e.g. 96.0).
    pub conversion_parity_pct: T,
    /// Risk-free interest rate $r$.
    pub risk_free_rate: T,
    /// Issuer credit spread $s_c$.
    pub credit_spread: T,
    /// Equity return volatility $\sigma_S$.
    pub equity_volatility: T,
    /// Soft-call trigger level (as percentage of par, e.g. 130.0).
    pub call_trigger_pct: T,
    /// Observed market convertible price (as percentage of par).
    pub observed_market_price_pct: T,
}

/// Report for the Ammann, Kind & Wilde (2003) callable convertible bond decomposition engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AmmannKindWildeConvertibleReport<T: Real> {
    /// Credit-risky straight bond floor $B_{\text{straight}}$ (as percentage of par).
    pub straight_bond_floor_pct: T,
    /// Embedded European/American equity conversion option value $C_{\text{conv}}$ (% of par).
    pub embedded_conversion_option_pct: T,
    /// Issuer soft-call option drag $C_{\text{call}}$ (% of par).
    pub issuer_call_option_drag_pct: T,
    /// Theoretical callable convertible value $V_{\text{theo}} = B_{\text{straight}} + C_{\text{conv}} - C_{\text{call}}$ (% of par).
    pub theoretical_convertible_price_pct: T,
    /// Market underpricing percentage $(V_{\text{theo}} - P_{\text{mkt}}) / V_{\text{theo}}$.
    pub market_underpricing_pct: T,
    /// Theoretical convertible price profile across parity levels `[70.0, 90.0, 110.0, 130.0]`.
    pub parity_sensitivity_profile: [T; 4],
}

/// Evaluates the Ammann, Kind & Wilde (2003) callable convertible bond pricing and market underpricing model.
///
/// Reference: Ammann, M., Kind, A. & Wilde, C. (2003), *"Are Convertible Bonds Underpriced?
/// An Analysis of the French Market"*, *Journal of Banking & Finance* 27(4), 635–653.
#[inline]
pub fn evaluate_ammann_kind_wilde_convertible_decomposition<T: Real>(
    cfg: &AmmannKindWildeConvertibleConfig<T>,
) -> AmmannKindWildeConvertibleReport<T> {
    let parity = cfg.conversion_parity_pct.max_val(T::from_f64(25.0));
    let r = cfg.risk_free_rate.max_val(T::from_f64(1e-4));
    let s_c = cfg.credit_spread.max_val(T::from_f64(1e-4));
    let sig = cfg.equity_volatility.max_val(T::from_f64(0.05));
    let call_trig = cfg.call_trigger_pct.max_val(T::from_f64(105.0));
    let p_mkt = cfg.observed_market_price_pct.max_val(T::from_f64(50.0));

    let tau = T::from_f64(4.0);
    let coupon = T::from_f64(0.032);
    let y_credit = r + s_c;
    let df_credit = (-y_credit * tau).exp();
    let straight_bond_floor_pct =
        T::from_f64(100.0) * ((coupon / y_credit) * (T::one() - df_credit) + df_credit);
    let vol_sqrt_t = sig * tau.sqrt();
    let drift_t = (r + T::from_f64(0.35) * s_c + T::from_f64(0.5) * sig * sig) * tau;
    let df_r = (-r * tau).exp();
    let one_plus_040_vol_sqrt_t = T::one() + T::from_f64(0.40) * vol_sqrt_t;

    let norm_cdf = |z: T| -> T {
        let c = T::from_f64(0.7978845608);
        let z3 = z * z * z;
        T::from_f64(0.5) * (T::one() + (c * (z + T::from_f64(0.044715) * z3)).tanh())
    };

    let price_for_parity = |par_lvl: T| -> (T, T, T) {
        let eff_strike = straight_bond_floor_pct;
        let d1 = ((par_lvl / eff_strike).ln() + drift_t) / vol_sqrt_t;
        let d2 = d1 - vol_sqrt_t;
        let conv_opt =
            (par_lvl * norm_cdf(d1) - eff_strike * df_r * norm_cdf(d2)).max_val(T::from_f64(0.5));
        let dist_to_call = (call_trig - par_lvl) / T::from_f64(100.0);
        let smooth_pos_dist = T::from_f64(0.5)
            * (dist_to_call + (dist_to_call * dist_to_call + T::from_f64(0.01)).sqrt());
        let call_drag = T::from_f64(0.26)
            * conv_opt
            * (-T::from_f64(1.65) * smooth_pos_dist).exp()
            * one_plus_040_vol_sqrt_t;
        let theo = straight_bond_floor_pct + conv_opt - call_drag;
        (conv_opt, call_drag, theo)
    };

    let (
        embedded_conversion_option_pct,
        issuer_call_option_drag_pct,
        theoretical_convertible_price_pct,
    ) = price_for_parity(parity);
    let market_underpricing_pct =
        (theoretical_convertible_price_pct - p_mkt) / theoretical_convertible_price_pct;

    let par_grid = [70.0, 90.0, 110.0, 130.0];
    let parity_sensitivity_profile = core::array::from_fn(|idx| {
        let p_lvl = par_grid[idx];
        let (_, _, theo_p) = price_for_parity(T::from_f64(p_lvl));
        theo_p
    });

    AmmannKindWildeConvertibleReport {
        straight_bond_floor_pct,
        embedded_conversion_option_pct,
        issuer_call_option_drag_pct,
        theoretical_convertible_price_pct,
        market_underpricing_pct,
        parity_sensitivity_profile,
    }
}

/// Specification for the McConnell & Schwartz (1986) Liquid Yield Option Note (`LYON`)
/// zero-coupon callable-putable convertible bond model (*Journal of Finance* 41(3), 561–576).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct McConnellSchwartzLyonSpec<S: Real> {
    /// Underlying stock price $S_0 > 0$.
    pub stock_price: S,
    /// Conversion ratio $\gamma_{\text{conv}} > 0$ (shares per note).
    pub conversion_ratio: S,
    /// Issue price $P_{\text{issue}} > 0$.
    pub issue_price: S,
    /// Accreted yield-to-maturity rate $y_{\text{acc}} > 0$ governing call/put schedules.
    pub accreted_yield_rate: S,
    /// Investor put exercise horizon $T_p \in (0, T)$.
    pub put_horizon_years: S,
    /// Issuer call premium markup $m_{\text{call}} > 0$ above accreted value.
    pub call_schedule_markup: S,
    /// Risk-free interest rate $r > 0$.
    pub risk_free_rate: S,
    /// Credit spread for straight zero-coupon floor $s_c > 0$.
    pub credit_spread: S,
    /// Equity volatility $\sigma_S > 0$.
    pub equity_volatility: S,
    /// Note maturity $T > 0$ (years).
    pub maturity_years: S,
}

/// Output metrics for the McConnell & Schwartz (1986) LYON zero-coupon convertible note.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct McConnellSchwartzLyonMetrics<S: Real> {
    /// Risky straight zero-coupon bond floor $B_{\text{floor}}$.
    pub straight_zero_bond_floor: S,
    /// Embedded investor put option value at accreted strike $K_{\text{put}}(T_p)$.
    pub embedded_put_protection_value: S,
    /// Embedded equity conversion warrant value net of issuer call cap.
    pub net_conversion_option_value: S,
    /// Total LYON fair market value.
    pub lyon_fair_value: S,
}

/// Evaluates the McConnell & Schwartz (1986) LYON zero-coupon callable-putable convertible note.
#[inline]
pub fn evaluate_mcconnell_schwartz_lyon_convertible_note<S: Real>(
    spec: &McConnellSchwartzLyonSpec<S>,
) -> McConnellSchwartzLyonMetrics<S> {
    let t_mat = spec.maturity_years.max_val(S::from_f64(0.25));
    let t_put = spec
        .put_horizon_years
        .max_val(S::from_f64(0.1))
        .min_val(t_mat);
    let sig = spec.equity_volatility.max_val(S::from_f64(1e-4));
    let half = S::from_f64(0.5);

    let par_accreted_mat = spec.issue_price * (spec.accreted_yield_rate * t_mat).exp();
    let put_strike = spec.issue_price * (spec.accreted_yield_rate * t_put).exp();
    let call_cap = par_accreted_mat * (S::one() + spec.call_schedule_markup);

    let risky_r = (spec.risk_free_rate + spec.credit_spread).max_val(S::from_f64(1e-4));
    let bond_floor = par_accreted_mat * (-risky_r * t_mat).exp();

    let conv_spot = (spec.conversion_ratio * spec.stock_price).max_val(S::from_f64(1e-4));
    let sig_t = sig * t_mat.sqrt();
    let r_plus_half_sig2 = spec.risk_free_rate + sig * sig * half;
    let d1_conv = ((conv_spot / par_accreted_mat).ln() + r_plus_half_sig2 * t_mat) / sig_t;
    let d2_conv = d1_conv - sig_t;
    let disc_r = (-spec.risk_free_rate * t_mat).exp();
    let gross_conv_call =
        conv_spot * d1_conv.norm_cdf() - par_accreted_mat * disc_r * d2_conv.norm_cdf();

    // Issuer call cap reduces upside above accreted call price
    let d1_call = ((conv_spot / call_cap).ln() + r_plus_half_sig2 * t_mat) / sig_t;
    let d2_call = d1_call - sig_t;
    let issuer_call_clawback = (conv_spot * d1_call.norm_cdf()
        - call_cap * disc_r * d2_call.norm_cdf())
        * S::from_f64(0.35);
    let net_conv = (gross_conv_call - issuer_call_clawback).max_val(S::from_f64(1e-4));

    // Investor put protection at T_p against downward stock/credit move
    let sig_tp = sig * t_put.sqrt();
    let d1_put = ((conv_spot / put_strike).ln() + r_plus_half_sig2 * t_put) / sig_tp;
    let d2_put = d1_put - sig_tp;
    let disc_put = (-spec.risk_free_rate * t_put).exp();
    let put_val = (put_strike * disc_put * (-d2_put).norm_cdf() - conv_spot * (-d1_put).norm_cdf())
        * (S::one() - (-spec.credit_spread * t_put).exp() * half);

    let lyon_val = bond_floor + net_conv + put_val;

    McConnellSchwartzLyonMetrics {
        straight_zero_bond_floor: bond_floor,
        embedded_put_protection_value: put_val,
        net_conversion_option_value: net_conv,
        lyon_fair_value: lyon_val,
    }
}

/// Input specification for the Loncarski, ter Horst & Veld (2009) convertible bond
/// arbitrage delta-hedging and credit-gamma return model (`evaluate_loncarski_ter_horst_veld_convertible_arbitrage_delta`).
///
/// Reference: Loncarski, I., ter Horst, J., & Veld, C. (2009), "The rise and demise of the
/// convertible arbitrage strategy," *Financial Analysts Journal* 65(5), 35–50.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LoncarskiTerHorstVeldConvertibleSpec<S: Real> {
    /// Conversion value moneyness $S_t / K_{\text{conv}} > 0$ (e.g., `1.04`).
    pub conversion_moneyness: S,
    /// Underlying stock annualized volatility $\sigma_S > 0$ (e.g., `0.32`).
    pub equity_volatility: S,
    /// Issuer credit spread over risk-free rate $s_{\text{credit}} > 0$ (annualized decimal, e.g., `0.024`).
    pub issuer_credit_spread: S,
    /// Short-sale stock borrow fee rate $f_{\text{borrow}} > 0$ (annualized decimal, e.g., `0.0085`).
    pub stock_borrow_fee_rate: S,
    /// Remaining convertible maturity $T > 0$ in years (e.g., `3.5`).
    pub maturity_years: S,
}

/// Output metrics for [`evaluate_loncarski_ter_horst_veld_convertible_arbitrage_delta`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LoncarskiTerHorstVeldConvertibleMetrics<S: Real> {
    /// Equity sensitivity delta $\Delta_{\text{CB}} \in (0, 1)$ determining regime (busted vs hybrid vs equity-like).
    pub convertible_equity_delta: S,
    /// Convexity gamma scalar $\Gamma_{\text{CB}} > 0$ harvested by dynamic equity re-hedging.
    pub convertible_gamma_convexity: S,
    /// Credit-spread and stock-borrow drag in basis points.
    pub credit_and_borrow_drag_bps: S,
    /// Expected annualized delta-hedged convertible arbitrage excess return in basis points.
    pub expected_arbitrage_excess_return_bps: S,
}

/// Evaluates the Loncarski, ter Horst & Veld (2009) convertible arbitrage model, quantifying
/// how hedge funds profit from long convertible gamma and coupon carry while bearing short-stock
/// borrow costs and asymmetric credit-spread widening risk.
#[inline]
pub fn evaluate_loncarski_ter_horst_veld_convertible_arbitrage_delta<S: Real>(
    spec: &LoncarskiTerHorstVeldConvertibleSpec<S>,
) -> LoncarskiTerHorstVeldConvertibleMetrics<S> {
    let m = spec.conversion_moneyness.max_val(S::from_f64(0.20));
    let sig = spec.equity_volatility.max_val(S::from_f64(1e-3));
    let s_cr = spec.issuer_credit_spread.max_val(S::from_f64(1e-4));
    let f_bor = spec.stock_borrow_fee_rate.max_val(S::from_f64(0.0));
    let t = spec.maturity_years.max_val(S::from_f64(0.25));

    let std_t = sig * t.sqrt();
    let d1 = (m.ln() + S::from_f64(0.5) * sig * sig * t) / std_t;
    let delta_cb = d1.norm_cdf() * (-S::from_f64(0.35) * s_cr * t).exp();
    let gamma_cb = d1.norm_pdf() / (m * std_t);

    let gamma_carry = S::from_f64(0.5) * gamma_cb * m * m * sig * sig;
    let drag_dec = delta_cb * f_bor + (S::one() - delta_cb) * S::from_f64(0.45) * s_cr;
    let drag_bps = S::from_f64(10_000.0) * drag_dec;
    let arb_ret_bps = S::from_f64(10_000.0)
        * (gamma_carry + S::from_f64(0.018) * (S::one() - delta_cb) - drag_dec);

    LoncarskiTerHorstVeldConvertibleMetrics {
        convertible_equity_delta: delta_cb,
        convertible_gamma_convexity: gamma_cb,
        credit_and_borrow_drag_bps: drag_bps,
        expected_arbitrage_excess_return_bps: arb_ret_bps,
    }
}

/// Configuration for the Choi, Getmansky & Tookes (2009, *Review of Financial Studies*, 22(6), 2271–2310)
/// convertible bond issuance, delta-hedging short-selling flow, and underlying equity liquidity
/// externality model (`evaluate_choi_getmansky_tookes_convertible_arbitrage_liquidity`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChoiGetmanskyTookesConvertibleLiquiditySpec<S> {
    /// Convertible bond issue size relative to equity market cap $I_{\text{CB}} / E$ (e.g., 0.08).
    pub convertible_issue_to_equity_cap: S,
    /// Convertible arbitrage fund participation share $\phi_{\text{arb}} \in (0, 1)$ (e.g., 0.72).
    pub arbitrageur_participation_share: S,
    /// Initial Black–Scholes conversion delta $\Delta_0 \in (0, 1)$ (e.g., 0.58).
    pub initial_conversion_delta: S,
    /// Underlying stock return volatility $\sigma_S$ (e.g., 0.34).
    pub underlying_stock_volatility: S,
    /// Pre-issuance baseline Amihud illiquidity bps $\Lambda_0$ (bps, e.g., 18.0).
    pub baseline_stock_illiquidity_bps: S,
}

/// Output metrics for [`evaluate_choi_getmansky_tookes_convertible_arbitrage_liquidity`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChoiGetmanskyTookesConvertibleLiquidityMetrics<S> {
    /// Issuance-date delta-hedge short-selling pressure (% of shares outstanding).
    pub issuance_short_selling_flow_pct: S,
    /// Issuance-date temporary stock price pressure discount (bps).
    pub issuance_stock_price_pressure_bps: S,
    /// Subsequent gamma-rebalancing liquidity improvement (% reduction in illiquidity).
    pub gamma_rebalancing_liquidity_improvement_pct: S,
    /// Post-issuance equilibrium stock illiquidity (bps).
    pub post_issuance_stock_illiquidity_bps: S,
}

/// Evaluates the Choi, Getmansky & Tookes (2009) convertible arbitrage liquidity model, showing
/// that initial delta-hedge short selling creates negative issuance-date stock price pressure,
/// while subsequent contrarian dynamic gamma rebalancing by convertible arbitrageurs improves
/// underlying equity market liquidity and lowers return volatility.
#[inline]
pub fn evaluate_choi_getmansky_tookes_convertible_arbitrage_liquidity<S: Real>(
    spec: &ChoiGetmanskyTookesConvertibleLiquiditySpec<S>,
) -> ChoiGetmanskyTookesConvertibleLiquidityMetrics<S> {
    let iss = spec
        .convertible_issue_to_equity_cap
        .max_val(S::from_f64(0.005));
    let phi = spec
        .arbitrageur_participation_share
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.98));
    let delta0 = spec
        .initial_conversion_delta
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.95));
    let sig = spec.underlying_stock_volatility.max_val(S::from_f64(0.05));
    let illiq0 = spec
        .baseline_stock_illiquidity_bps
        .max_val(S::from_f64(1.0));

    let short_flow_pct = S::from_f64(100.0) * iss * phi * delta0;
    let price_press_bps = S::from_f64(8.5) * short_flow_pct * (S::one() + sig);

    let gamma_proxy = S::from_f64(4.0) * delta0 * (S::one() - delta0);
    let liq_imp_frac =
        S::from_f64(0.55) * phi * gamma_proxy * (S::one() - (-S::from_f64(8.0) * iss * sig).exp());
    let liq_imp_pct = S::from_f64(100.0) * liq_imp_frac;
    let post_illiq = illiq0 * (S::one() - liq_imp_frac);

    ChoiGetmanskyTookesConvertibleLiquidityMetrics {
        issuance_short_selling_flow_pct: short_flow_pct,
        issuance_stock_price_pressure_bps: price_press_bps,
        gamma_rebalancing_liquidity_improvement_pct: liq_imp_pct,
        post_issuance_stock_illiquidity_bps: post_illiq,
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ExchangeableBondPledgeTreeSpec<T: Real = f64> {
    pub bond: ConvertibleBondSpec<T>,
    pub pledged_shares: T,
    pub escrow_cash: T,
    pub maintenance_coverage: T,
    pub replenishment_coverage: T,
    pub replenishment_probability: T,
    /// Cash dividend is paid at this lattice step and retained in escrow.
    pub dividend_step: Option<usize>,
    pub dividend_amount: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExchangeableBondPledgeTreeReport<T: Real = f64> {
    pub total_price: T,
    pub bond_floor: T,
    pub equity_option_value: T,
    pub liquidation_probability: T,
    pub expected_replenishment_pv: T,
}

struct PledgeTree<'a, T: Real> {
    spec: &'a ExchangeableBondPledgeTreeSpec<T>,
    steps: usize,
    discounts: (T, T),
    cash_growth: T,
    up: T,
    down: T,
    probability: T,
    coupons: Vec<T>,
}

impl<T: Real> PledgeTree<'_, T> {
    // The strike and escrow are path-dependent. Do not merge equal equity nodes
    // with different collateral histories.
    fn node(&self, k: usize, spot: T, strike: T, cash: T) -> [T; 4] {
        self.evaluate(k, spot, strike, cash, |spot, strike, future_cash| {
            (
                self.node(k + 1, spot * self.up, strike, future_cash),
                self.node(k + 1, spot * self.down, strike, future_cash),
            )
        })
    }

    fn evaluate(
        &self,
        k: usize,
        mut spot: T,
        mut strike: T,
        mut cash: T,
        continuation: impl FnOnce(T, T, T) -> ([T; 4], [T; 4]),
    ) -> [T; 4] {
        let s = self.spec;
        let b = &s.bond;
        let pre_div_conversion = b.face_value / strike * spot;
        if s.dividend_step == Some(k) {
            assert!(
                spot.val() > s.dividend_amount.val(),
                "dividend must remain below stock price on every path"
            );
            let after = spot - s.dividend_amount;
            strike *= after / spot;
            cash += s.pledged_shares * s.dividend_amount;
            spot = after;
        }
        let collateral = s.pledged_shares * spot + cash;
        let margin = collateral.val() < (s.maintenance_coverage * b.face_value).val();
        let survival = if margin {
            s.replenishment_probability
        } else {
            T::one()
        };
        let liquidation = collateral.min_val(b.face_value);
        // Even at zero survival, retain continuation for dV/d(replenishment probability).
        let topup = if margin {
            (s.replenishment_coverage * b.face_value - collateral).max_val(T::zero())
        } else {
            T::zero()
        };
        cash += topup;
        let conversion = b.face_value / strike * spot;
        let mut value = if k == self.steps {
            [b.face_value, b.face_value, T::zero(), T::zero()]
        } else {
            let (rf, credit) = self.discounts;
            let future_cash = cash * self.cash_growth;
            let (up, down) = continuation(spot, strike, future_cash);
            let p = self.probability;
            let q = T::one() - p;
            let bond = credit * (p * up[1] + q * down[1]);
            let total = bond + rf * (p * (up[0] - up[1]) + q * (down[0] - down[1]));
            [
                total,
                bond,
                p * up[2] + q * down[2],
                rf * (p * up[3] + q * down[3]),
            ]
        };
        value[0] += self.coupons[k];
        value[1] += self.coupons[k];
        if let Some(call) = b.call_price {
            let ceiling = call.max_val(conversion);
            if value[0].val() > ceiling.val() {
                value = [
                    ceiling,
                    if conversion.val() >= call.val() {
                        T::zero()
                    } else {
                        call
                    },
                    T::zero(),
                    T::zero(),
                ];
            }
        }
        if let Some(put) = b.put_price.filter(|put| put.val() > value[0].val()) {
            value = [put, put, T::zero(), T::zero()];
        }
        if conversion.val() > value[0].val() {
            value = [conversion, T::zero(), T::zero(), T::zero()];
        }
        value[3] += topup;
        let failure = T::one() - survival;
        value[0] = survival * value[0] + failure * liquidation;
        value[1] = survival * value[1] + failure * liquidation;
        value[2] = survival * value[2] + failure;
        value[3] *= survival;
        if s.dividend_step == Some(k) && pre_div_conversion.val() > value[0].val() {
            value = [pre_div_conversion, T::zero(), T::zero(), T::zero()];
        }
        assert!(
            value.iter().all(|v| v.val().is_finite()),
            "non-finite pledge tree value"
        );
        value
    }
}

/// Path-dependent collateral tree. Escrow top-ups survive into subsequent nodes;
/// failed replenishment absorbs into collateral liquidation. The exact tree is
/// exponential and limited to 20 steps, rather than silently merging histories.
/// Panics on invalid inputs or a grid admitting CRR arbitrage.
pub fn price_exchangeable_bond_pledge_tree<T: Real>(
    spec: &ExchangeableBondPledgeTreeSpec<T>,
    steps: usize,
) -> ExchangeableBondPledgeTreeReport<T> {
    assert!(
        (1..=20).contains(&steps),
        "exact collateral tree requires 1..=20 steps"
    );
    let tree = pledge_tree(spec, steps);
    let b = &spec.bond;
    let [
        total_price,
        bond_floor,
        liquidation_probability,
        expected_replenishment_pv,
    ] = tree.node(
        0,
        b.spot,
        b.face_value / b.conversion_ratio,
        spec.escrow_cash,
    );
    ExchangeableBondPledgeTreeReport {
        total_price,
        bond_floor,
        equity_option_value: total_price - bond_floor,
        liquidation_probability,
        expected_replenishment_pv,
    }
}

fn pledge_tree<T: Real>(
    spec: &ExchangeableBondPledgeTreeSpec<T>,
    steps: usize,
) -> PledgeTree<'_, T> {
    validate_notice_spec(&NoticePeriodConvertibleSpec {
        bond: spec.bond.clone(),
        notice_period: T::zero(),
        soft_call_trigger_spot: spec.bond.spot,
        dividend_time: None,
        dividend_amount: T::zero(),
    });
    assert_nonnegative(
        [spec.pledged_shares, spec.escrow_cash, spec.dividend_amount],
        "collateral and dividends must be non-negative",
    );
    assert!(
        spec.maintenance_coverage.val().is_finite()
            && spec.maintenance_coverage.val() > 0.0
            && spec.replenishment_coverage.val().is_finite()
            && spec.replenishment_coverage.val() >= spec.maintenance_coverage.val(),
        "replenishment coverage must be at least positive maintenance coverage"
    );
    assert!(
        spec.replenishment_probability.val().is_finite()
            && (0.0..=1.0).contains(&spec.replenishment_probability.val()),
        "replenishment probability must be in [0, 1]"
    );
    assert!(
        spec.dividend_step.is_none_or(|k| k > 0 && k <= steps),
        "dividend step must lie in the tree"
    );
    assert!(
        spec.dividend_step.is_some() || spec.dividend_amount.val() == 0.0,
        "dividend amount requires a step"
    );
    let b = &spec.bond;
    let dt = b.maturity / steps as f64;
    let (up, down, probability) = validated_crr_step(b.rate - b.div_yield, b.vol, dt);
    let coupons = coupon_step_table(
        b.coupon_times.iter().map(|&time| (time, b.coupon_rate)),
        b.face_value,
        dt,
        steps,
    );
    PledgeTree {
        spec,
        steps,
        discounts: tf_step_discounts(b.rate, b.credit_spread, dt),
        cash_growth: (b.rate * dt).exp(),
        up,
        down,
        probability,
        coupons,
    }
}

/// Resolution of the recombining equity/escrow approximation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExchangeableBondPledgeLatticeConfig {
    pub steps: usize,
    pub escrow_buckets: usize,
}

impl Default for ExchangeableBondPledgeLatticeConfig {
    fn default() -> Self {
        Self {
            steps: 100,
            escrow_buckets: 64,
        }
    }
}

fn pledge_escrow_value<T: Real>(table: &[[T; 4]], cash: T, cap: T) -> [T; 4] {
    let position = cash.max_val(T::zero()).min_val(cap) / cap * (table.len() - 1) as f64;
    let lo = (position.val().floor() as usize).min(table.len() - 2);
    let weight = position - T::from_f64(lo as f64);
    std::array::from_fn(|i| table[lo][i] * (T::one() - weight) + table[lo + 1][i] * weight)
}

/// Polynomial equity/escrow lattice with conditional-mean post-dividend collateral.
/// Escrow interpolation and averaging collateral histories are approximations;
/// the exact path-dependent tree remains available for small grids.
/// Panics on invalid inputs or a grid admitting CRR arbitrage.
pub fn price_exchangeable_bond_pledge_lattice<T: Real>(
    spec: &ExchangeableBondPledgeTreeSpec<T>,
    config: &ExchangeableBondPledgeLatticeConfig,
) -> ExchangeableBondPledgeTreeReport<T> {
    let n = config.steps;
    let m = config.escrow_buckets;
    assert!(
        (1..=500).contains(&n),
        "pledge lattice requires 1..=500 steps"
    );
    assert!(
        (2..=512).contains(&m),
        "pledge lattice requires 2..=512 escrow buckets"
    );
    let tree = pledge_tree(spec, n);
    let b = &spec.bond;
    let cap = ((spec
        .escrow_cash
        .max_val(spec.replenishment_coverage * b.face_value)
        + spec.pledged_shares * spec.dividend_amount)
        * (b.rate * b.maturity).exp().max_val(T::one()))
    .max_val(T::from_f64(1e-12));
    assert!(cap.val().is_finite(), "non-finite escrow grid");
    let raw_spot =
        |k: usize, j: usize| b.spot * tree.up.powf((k - j) as f64) * tree.down.powf(j as f64);
    let mut log_factorial = vec![0.0; n + 1];
    for k in 1..=n {
        log_factorial[k] = log_factorial[k - 1] + (k as f64).ln();
    }
    let log_choose =
        |k: usize, j: usize| log_factorial[k] - log_factorial[j] - log_factorial[k - j];
    if let Some(k) = spec.dividend_step {
        assert!(
            raw_spot(k, k).val() > spec.dividend_amount.val(),
            "dividend must remain below stock price on every path"
        );
    }
    let mut next: Vec<Vec<[T; 4]>> = Vec::new();
    for k in (0..=n).rev() {
        let mut current = Vec::with_capacity(k + 1);
        for j in 0..=k {
            let mut alpha = T::one();
            if let Some(k_div) = spec.dividend_step.filter(|&d| k > d) {
                alpha = T::zero();
                let mut weight_sum = 0.0;
                for jd in j.saturating_sub(k - k_div)..=k_div.min(j) {
                    let weight = (log_choose(k_div, jd) + log_choose(k - k_div, j - jd)
                        - log_choose(k, j))
                    .exp();
                    alpha += (T::one() - spec.dividend_amount / raw_spot(k_div, jd))
                        .max_val(T::zero())
                        * weight;
                    weight_sum += weight;
                }
                alpha /= T::from_f64(weight_sum);
            }
            let spot = raw_spot(k, j) * alpha;
            let strike = b.face_value / b.conversion_ratio * alpha;
            let row = (0..m)
                .map(|bucket| {
                    let cash = cap * (bucket as f64 / (m - 1) as f64);
                    tree.evaluate(k, spot, strike, cash, |_, _, future_cash| {
                        (
                            pledge_escrow_value(&next[j], future_cash, cap),
                            pledge_escrow_value(&next[j + 1], future_cash, cap),
                        )
                    })
                })
                .collect();
            current.push(row);
        }
        next = current;
    }
    let [
        total_price,
        bond_floor,
        liquidation_probability,
        expected_replenishment_pv,
    ] = pledge_escrow_value(&next[0], spec.escrow_cash, cap);
    ExchangeableBondPledgeTreeReport {
        total_price,
        bond_floor,
        equity_option_value: total_price - bond_floor,
        liquidation_probability,
        expected_replenishment_pv,
    }
}
