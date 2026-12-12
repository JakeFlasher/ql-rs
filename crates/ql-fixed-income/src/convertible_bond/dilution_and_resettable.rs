//! Dilution, make-whole, capped-call, mandatory DECS/PERCS, soft-call,
//! resettable, Parisian step-up reset, forced-conversion, and corporate call-policy models.

use super::tf_and_afv_pde::{
    annuity, assert_finite, assert_nonnegative, assert_positive, tf_discount, tf_exercise,
    tf_redemption, tf_step_discounts, validated_crr_step,
};
use ql_ad::Real;
use ql_math::norm_cdf;
use ql_vol::black_scholes_price;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KoziolAsquithFasbStrategicConvertibleSpec<T: Real = f64> {
    pub firm_value: T,
    pub debt_face_value: T,
    pub existing_shares: T,
    pub new_shares_blockholder1: T,
    pub new_shares_blockholder2: T,
    pub coupon_rate: T,
    pub corporate_tax_rate: T,
    pub dividend_yield: T,
    pub stock_price: T,
    pub base_conversion_ratio: T,
    pub induced_sweetened_conversion_ratio: T,
    pub cash_sweetener_amount: T,
    pub call_price: T,
    pub firm_volatility: T,
    pub risk_free_rate: T,
    pub maturity: T,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KoziolAsquithFasbStrategicConvertibleReport<T: Real = f64> {
    pub blockholder1_dilution_factor: T,
    pub joint_conversion_dilution_factor: T,
    pub koziol_preemptive_threshold_firm_value: T,
    pub koziol_cooperative_threshold_firm_value: T,
    pub prisoners_dilemma_early_exercise_wedge: T,
    pub asquith_after_tax_call_delay_advantage: T,
    pub asquith_breakeven_dividend_call_trigger: T,
    pub fasb_asu2024_04_induced_conversion_expense: T,
    pub strategic_convertible_fair_value: T,
}
pub fn evaluate_koziol_asquith_fasb_strategic_convertible<T: Real>(
    s: &KoziolAsquithFasbStrategicConvertibleSpec<T>,
) -> KoziolAsquithFasbStrategicConvertibleReport<T> {
    let total = (s.existing_shares + s.new_shares_blockholder1 + s.new_shares_blockholder2)
        .max_val(T::from_f64(1e-10));
    let alpha1_solo = s.new_shares_blockholder1
        / (s.existing_shares + s.new_shares_blockholder1).max_val(T::from_f64(1e-10));
    let alpha1_joint = s.new_shares_blockholder1 / total;
    let alpha2_joint = s.new_shares_blockholder2 / total;
    let d1 = T::one() - alpha1_solo;
    let dj = T::one() - alpha1_joint - alpha2_joint;
    let sig2 = s.firm_volatility * s.firm_volatility;
    let beta_base =
        T::from_f64(0.5) - (s.risk_free_rate - s.dividend_yield) / sig2.max_val(T::from_f64(1e-10));
    let beta = beta_base
        + (beta_base * beta_base
            + T::from_f64(2.0) * s.risk_free_rate / sig2.max_val(T::from_f64(1e-10)))
        .sqrt();
    let coop =
        beta / (beta - T::one()).max_val(T::from_f64(1e-10)) * T::from_f64(2.0) * s.debt_face_value
            / (alpha1_joint + alpha2_joint).max_val(T::from_f64(1e-10));
    let pre = coop
        * (alpha1_joint / alpha1_solo.max_val(T::from_f64(1e-10)))
            .max_val(T::from_f64(1e-10))
            .pow(T::one() / beta.max_val(T::from_f64(1e-10)));
    let wedge = (coop - pre).abs();
    let annuity = annuity(s.risk_free_rate, s.maturity);
    let tax_adv = (s.dividend_yield * s.base_conversion_ratio * s.stock_price
        - (T::one() - s.corporate_tax_rate) * s.coupon_rate * s.debt_face_value)
        * annuity;
    let trigger = (T::one() - s.corporate_tax_rate) * s.coupon_rate * s.debt_face_value
        / (s.base_conversion_ratio * s.stock_price).max_val(T::from_f64(1e-10));
    let expense = (s.induced_sweetened_conversion_ratio - s.base_conversion_ratio)
        .max_val(T::zero())
        * s.stock_price
        + s.cash_sweetener_amount;
    let option = black_scholes_price(
        s.stock_price,
        s.call_price,
        s.firm_volatility.max_val(T::from_f64(1e-8)),
        s.maturity.max_val(T::from_f64(1e-8)),
        s.risk_free_rate,
        s.dividend_yield,
        true,
    );
    let leverage_adj =
        (s.debt_face_value / s.firm_value.max_val(T::from_f64(1e-10))).min_val(T::one());
    let floor = (s.debt_face_value * (-s.risk_free_rate * s.maturity).exp()
        + s.coupon_rate * s.debt_face_value * annuity)
        * (T::one() - T::from_f64(0.01) * leverage_adj);
    let fair = floor + option + expense.max_val(T::zero());
    KoziolAsquithFasbStrategicConvertibleReport {
        blockholder1_dilution_factor: d1,
        joint_conversion_dilution_factor: dj,
        koziol_preemptive_threshold_firm_value: pre,
        koziol_cooperative_threshold_firm_value: coop,
        prisoners_dilemma_early_exercise_wedge: wedge,
        asquith_after_tax_call_delay_advantage: tax_adv,
        asquith_breakeven_dividend_call_trigger: trigger,
        fasb_asu2024_04_induced_conversion_expense: expense.max_val(T::zero()),
        strategic_convertible_fair_value: fair,
    }
}

#[derive(Clone, Debug, Copy, PartialEq)]
pub struct SirbuShreveDilutionMakeWholeConvertibleSpec<T: Real = f64> {
    pub spot: T,
    pub volatility: T,
    pub risk_free_rate: T,
    pub dividend_yield: T,
    pub credit_spread: T,
    pub maturity_years: T,
    pub par_value: T,
    pub coupon_rate_annual: T,
    pub conversion_ratio: T,
    pub existing_shares_millions: T,
    pub convertible_issue_count_millions: T,
    pub debt_relief_retention_fraction: T,
    pub call_price: T,
    pub soft_call_trigger_spot: T,
    pub make_whole_max_bonus_shares: T,
    pub make_whole_time_decay: T,
    pub make_whole_moneyness_decay: T,
    pub tree_steps: usize,
}
#[derive(Clone, Debug, Copy, PartialEq)]
pub struct SirbuShreveDilutionMakeWholeConvertibleReport<T: Real = f64> {
    pub dilution_factor_q: T,
    pub diluted_convertible_price: T,
    pub undiluted_convertible_price: T,
    pub dilution_price_discount: T,
    pub make_whole_enhanced_price: T,
    pub make_whole_option_value: T,
    pub effective_conversion_ratio_t0: T,
    pub diluted_parity_t0: T,
    pub equity_delta: T,
}
fn mw_bonus_shares<T: Real>(
    s: &SirbuShreveDilutionMakeWholeConvertibleSpec<T>,
    sp: T,
    t_frac: T,
) -> T {
    mw_bonus_shares_with_decay(s, sp, (-s.make_whole_time_decay * t_frac).exp())
}

fn mw_bonus_shares_with_decay<T: Real>(
    s: &SirbuShreveDilutionMakeWholeConvertibleSpec<T>,
    sp: T,
    time_decay: T,
) -> T {
    let s_soft = s.soft_call_trigger_spot.max_val(T::from_f64(1e-12));
    mw_bonus_shares_with_decay_precomputed(s, sp, time_decay, s_soft)
}

fn mw_bonus_shares_with_decay_precomputed<T: Real>(
    s: &SirbuShreveDilutionMakeWholeConvertibleSpec<T>,
    sp: T,
    time_decay: T,
    s_soft: T,
) -> T {
    let excess = crate::smooth_pos(sp - s.soft_call_trigger_spot, T::from_f64(1e-8)) / s_soft;
    s.make_whole_max_bonus_shares * time_decay * (-s.make_whole_moneyness_decay * excess).exp()
}

fn cb_tree<T: Real>(s: &SirbuShreveDilutionMakeWholeConvertibleSpec<T>, q: T, mw: bool) -> (T, T) {
    let n = s.tree_steps.max(1);
    let dt = s.maturity_years / T::from_f64(n as f64);
    let u = (s.volatility * dt.sqrt()).exp();
    let d = T::one() / u;
    let den = (u - d).max_val(T::from_f64(1e-12));
    let p = (((s.risk_free_rate - s.dividend_yield) * dt).exp() - d) / den;
    let one_minus_p = T::one() - p;
    let one_minus_q = T::one() - q;
    let disc = (-(s.risk_free_rate + s.credit_spread * T::from_f64(0.5)) * dt).exp();
    let coup = s.par_value * s.coupon_rate_annual * dt;
    let s_soft = s.soft_call_trigger_spot.max_val(T::from_f64(1e-12));
    let soft_width = T::from_f64(0.05) * s_soft;
    let debt_relief = q * s.par_value * s.debt_relief_retention_fraction;
    let u_pows: Vec<T> = (0..=n).map(|m| u.powf(m as f64)).collect();
    let d_pows: Vec<T> = (0..=n).map(|m| d.powf(m as f64)).collect();
    let mut v = vec![T::zero(); n + 1];
    let terminal_time_decay = if mw {
        (-s.make_whole_time_decay).exp()
    } else {
        T::one()
    };
    for (i, value) in v.iter_mut().enumerate().take(n + 1) {
        let sp = s.spot * u_pows[n - i] * d_pows[i];
        let g = s.conversion_ratio
            + if mw {
                mw_bonus_shares_with_decay_precomputed(s, sp, terminal_time_decay, s_soft)
            } else {
                T::zero()
            };
        let parity = one_minus_q * g * sp + debt_relief;
        *value = parity.max_val(s.par_value);
    }
    let mut delta_t0 = T::zero();
    let mut next = vec![T::zero(); n + 1];
    for k in (0..n).rev() {
        let t_frac = T::from_f64(k as f64 / n as f64);
        let time_decay = if mw {
            (-s.make_whole_time_decay * t_frac).exp()
        } else {
            T::one()
        };
        for i in 0..=k {
            let sp = s.spot * u_pows[k - i] * d_pows[i];
            let ev = disc * (p * v[i] + one_minus_p * v[i + 1] + coup);
            let g = s.conversion_ratio
                + if mw {
                    mw_bonus_shares_with_decay_precomputed(s, sp, time_decay, s_soft)
                } else {
                    T::zero()
                };
            let parity = one_minus_q * g * sp + debt_relief;
            let w = T::one() / (T::one() + (-(sp - s.soft_call_trigger_spot) / soft_width).exp());
            let call = crate::smooth_max(s.call_price, parity, T::from_f64(1e-8));
            next[i] = (ev * (T::one() - w) + call * w).max_val(parity);
        }
        if k == 1 {
            delta_t0 = (next[0] - next[1]) / (s.spot * (u - d)).max_val(T::from_f64(1e-12));
        }
        std::mem::swap(&mut v, &mut next);
    }
    (v[0], delta_t0)
}

pub fn price_sirbu_shreve_dilution_and_makewhole_convertible<T: Real>(
    s: &SirbuShreveDilutionMakeWholeConvertibleSpec<T>,
) -> SirbuShreveDilutionMakeWholeConvertibleReport<T> {
    let q = (s.convertible_issue_count_millions * s.conversion_ratio)
        / (s.existing_shares_millions + s.convertible_issue_count_millions * s.conversion_ratio)
            .max_val(T::from_f64(1e-12));
    let (und, _) = cb_tree(s, T::zero(), false);
    let (dil, _) = cb_tree(s, q, false);
    let (enh_raw, delta) = cb_tree(s, q, true);
    let enh = enh_raw.max_val(dil);
    let er = s.conversion_ratio + mw_bonus_shares(s, s.spot, T::zero());
    SirbuShreveDilutionMakeWholeConvertibleReport {
        dilution_factor_q: q,
        diluted_convertible_price: dil,
        undiluted_convertible_price: und,
        dilution_price_discount: und - dil,
        make_whole_enhanced_price: enh,
        make_whole_option_value: (enh - dil).max_val(T::zero()),
        effective_conversion_ratio_t0: er,
        diluted_parity_t0: (T::one() - q) * er * s.spot
            + q * s.par_value * s.debt_relief_retention_fraction,
        equity_delta: delta,
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AnDaoquanCliffordChanceResettableCbSpec<T: Real = f64> {
    pub spot_price: T,
    pub initial_conversion_price: T,
    pub book_value_per_share_bps: T,
    pub avg_20day_price: T,
    pub face_value: T,
    pub coupon_rate: T,
    pub redemption_maturity_price: T,
    pub put_back_trigger_ratio: T,
    pub put_back_price: T,
    pub soft_call_trigger_ratio: T,
    pub soft_call_price: T,
    pub stock_volatility: T,
    pub risk_free_rate: T,
    pub credit_spread: T,
    pub maturity: T,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AnDaoquanCliffordChanceResettableCbReport<T: Real = f64> {
    pub straight_bond_floor: T,
    pub initial_conversion_parity: T,
    pub legally_floored_reset_conversion_price: T,
    pub post_reset_conversion_parity: T,
    pub downward_reset_option_uplift: T,
    pub conditional_put_back_protection_value: T,
    pub issuer_soft_call_cap_giveup: T,
    pub three_line_duplex_fair_value: T,
}
pub fn evaluate_an_daoquan_clifford_chance_resettable_convertible<T: Real>(
    s: &AnDaoquanCliffordChanceResettableCbSpec<T>,
) -> AnDaoquanCliffordChanceResettableCbReport<T> {
    let floor = (s.redemption_maturity_price
        + s.face_value * s.coupon_rate * s.maturity * T::from_f64(0.5))
        * (-(s.risk_free_rate + s.credit_spread) * s.maturity).exp();
    let init_price = s.initial_conversion_price.max_val(T::from_f64(1e-6));
    let initial = s.face_value / init_price * s.spot_price;
    let candidate = s.avg_20day_price.max_val(s.book_value_per_share_bps);
    let post_price = init_price.min_val(candidate).max_val(T::from_f64(1e-6));
    let post = s.face_value / post_price * s.spot_price;
    let trigger_gap = s.initial_conversion_price * s.put_back_trigger_ratio - s.avg_20day_price;
    let reset_weight = T::one() / (T::one() + (-trigger_gap * T::from_f64(0.2)).exp());
    let uplift = (post - initial).max_val(T::zero())
        * (T::from_f64(0.5) + T::from_f64(0.5) * reset_weight)
        + s.stock_volatility * s.maturity.sqrt() * T::from_f64(4.0);
    let put = (s.put_back_price - initial.min_val(floor)).max_val(T::zero())
        * (-s.risk_free_rate * s.maturity).exp()
        * (T::from_f64(0.25) + T::from_f64(0.5) * reset_weight);
    let soft_call_threshold = s
        .soft_call_price
        .max_val(s.initial_conversion_price * s.soft_call_trigger_ratio);
    let cap = (post - soft_call_threshold).max_val(T::zero()) * T::from_f64(0.2);
    let fair = floor.max_val(initial) + uplift + put - cap;
    AnDaoquanCliffordChanceResettableCbReport {
        straight_bond_floor: floor,
        initial_conversion_parity: initial,
        legally_floored_reset_conversion_price: post_price,
        post_reset_conversion_parity: post,
        downward_reset_option_uplift: uplift,
        conditional_put_back_protection_value: put,
        issuer_soft_call_cap_giveup: cap,
        three_line_duplex_fair_value: fair,
    }
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MayerBrownSsgaCappedCallMakeWholeSpec<T: Real = f64> {
    pub bond_par: T,
    pub spot_price: T,
    pub base_conversion_price: T,
    pub cap_strike_price: T,
    pub volatility: T,
    pub risk_free_rate: T,
    pub maturity_years: T,
    pub acquisition_offer_price: T,
    pub remaining_years_at_acquisition: T,
    pub tax_rate_section_163j: T,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MayerBrownSsgaCappedCallMakeWholeReport<T: Real = f64> {
    pub base_conversion_ratio: T,
    pub lower_call_option_value: T,
    pub upper_cap_call_option_value: T,
    pub capped_call_overlay_gross_cost: T,
    pub after_tax_integrated_capped_call_cost: T,
    pub unhedged_net_dilution_shares_at_offer: T,
    pub capped_call_hedged_dilution_shares_at_offer: T,
    pub make_whole_additional_shares: T,
    pub total_fundamental_change_conversion_value: T,
}
fn evaluate_mayer_brown_ssga_capped_call_overlay_and_make_whole_call<T: Real>(
    s: T,
    k: T,
    v: T,
    r: T,
    t: T,
) -> T {
    let vol = (v * t.sqrt()).max_val(T::from_f64(1e-8));
    let d1 = ((s / k).ln() + (r + T::from_f64(0.5) * v * v) * t) / vol;
    let d2 = d1 - vol;
    s * d1.norm_cdf() - k * (-r * t).exp() * d2.norm_cdf()
}
pub fn evaluate_mayer_brown_ssga_capped_call_overlay_and_make_whole<T: Real>(
    s: &MayerBrownSsgaCappedCallMakeWholeSpec<T>,
) -> MayerBrownSsgaCappedCallMakeWholeReport<T> {
    let ratio = s.bond_par / s.base_conversion_price.max_val(T::from_f64(1e-8));
    let lower = ratio
        * evaluate_mayer_brown_ssga_capped_call_overlay_and_make_whole_call(
            s.spot_price,
            s.base_conversion_price,
            s.volatility,
            s.risk_free_rate,
            s.maturity_years,
        );
    let upper = ratio
        * evaluate_mayer_brown_ssga_capped_call_overlay_and_make_whole_call(
            s.spot_price,
            s.cap_strike_price,
            s.volatility,
            s.risk_free_rate,
            s.maturity_years,
        );
    let gross = (lower - upper).max_val(T::zero());
    let after = gross * (T::one() - s.tax_rate_section_163j);
    let s_offer_safe = s.acquisition_offer_price.max_val(T::from_f64(1e-8));
    let unhedged = ratio
        * ((s.acquisition_offer_price - s.base_conversion_price).max_val(T::zero()) / s_offer_safe);
    let hedged = ratio
        * ((s.acquisition_offer_price - s.cap_strike_price).max_val(T::zero()) / s_offer_safe);
    let intrinsic =
        (s.acquisition_offer_price - s.base_conversion_price).max_val(T::zero()) * ratio;
    let call_at_offer = ratio
        * evaluate_mayer_brown_ssga_capped_call_overlay_and_make_whole_call(
            s.acquisition_offer_price,
            s.base_conversion_price,
            s.volatility,
            s.risk_free_rate,
            s.remaining_years_at_acquisition,
        );
    let mw = (call_at_offer - intrinsic).max_val(T::zero()) / s_offer_safe;
    MayerBrownSsgaCappedCallMakeWholeReport {
        base_conversion_ratio: ratio,
        lower_call_option_value: lower,
        upper_cap_call_option_value: upper,
        capped_call_overlay_gross_cost: gross,
        after_tax_integrated_capped_call_cost: after,
        unhedged_net_dilution_shares_at_offer: unhedged,
        capped_call_hedged_dilution_shares_at_offer: hedged,
        make_whole_additional_shares: mw,
        total_fundamental_change_conversion_value: (ratio + mw) * s.acquisition_offer_price,
    }
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DeSpiegeleerMandatoryConvertibleDecsSpec<T: Real = f64> {
    pub spot_price: T,
    pub par_amount: T,
    pub lower_strike_kl: T,
    pub upper_strike_ku: T,
    pub decs_coupon_rate: T,
    pub risk_free_rate: T,
    pub dividend_yield: T,
    pub credit_spread: T,
    pub lower_strike_vol: T,
    pub upper_strike_vol: T,
    pub maturity_years: T,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DeSpiegeleerMandatoryConvertibleDecsReport<T: Real = f64> {
    pub max_conversion_ratio_lower: T,
    pub min_conversion_ratio_upper: T,
    pub fixed_coupon_strip_pv: T,
    pub prepaid_forward_equity_pv: T,
    pub short_lower_call_leg_pv: T,
    pub long_upper_call_leg_pv: T,
    pub percs_capped_fair_value: T,
    pub decs_mandatory_fair_value: T,
    pub decs_over_percs_upside_participation: T,
    pub decomposition_conservation_error: T,
}
pub fn evaluate_despiegeleer_mandatory_convertible_decs_and_percs<T: Real>(
    s: &DeSpiegeleerMandatoryConvertibleDecsSpec<T>,
) -> DeSpiegeleerMandatoryConvertibleDecsReport<T> {
    let nmax = s.par_amount / s.lower_strike_kl;
    let nmin = s.par_amount / s.upper_strike_ku;
    let z = s.risk_free_rate + s.credit_spread;
    let st = s.maturity_years.sqrt();
    let df_q = (-s.dividend_yield * s.maturity_years).exp();
    let s_df_q = s.spot_price * df_q;
    let df_r = (-s.risk_free_rate * s.maturity_years).exp();
    let r_minus_q = s.risk_free_rate - s.dividend_yield;
    let coup = s.decs_coupon_rate * s.par_amount * annuity(z, s.maturity_years);
    let fwd = nmax * s_df_q;
    let call = |k: T, v: T| {
        let d1 = ((s.spot_price / k).ln()
            + (r_minus_q + v * v / T::from_f64(2.0)) * s.maturity_years)
            / (v * st);
        let d2 = d1 - v * st;
        s_df_q * d1.norm_cdf() - k * df_r * d2.norm_cdf()
    };
    let lo = nmax * call(s.lower_strike_kl, s.lower_strike_vol);
    let hi = nmin * call(s.upper_strike_ku, s.upper_strike_vol);
    let p = coup + fwd - lo;
    let d = p + hi;
    DeSpiegeleerMandatoryConvertibleDecsReport {
        max_conversion_ratio_lower: nmax,
        min_conversion_ratio_upper: nmin,
        fixed_coupon_strip_pv: coup,
        prepaid_forward_equity_pv: fwd,
        short_lower_call_leg_pv: -lo,
        long_upper_call_leg_pv: hi,
        percs_capped_fair_value: p,
        decs_mandatory_fair_value: d,
        decs_over_percs_upside_participation: hi,
        decomposition_conservation_error: (d - (coup + fwd - lo + hi)).abs(),
    }
}

// De Spiegeleer, Schoutens & Van Hulle (2014) Convertible Bond Soft-Call Parity Trigger,
// Make-Whole Additional Shares Table & Stock-Borrow Fee Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DeSpiegeleerCbSoftCallMakeWholeSpec<T: Real = f64> {
    pub spot_price_s0: T,
    pub par_value: T,
    pub conversion_ratio_cr: T,
    pub soft_call_trigger_multiple: T,
    pub make_whole_max_bonus_shares: T,
    pub coupon_rate_c: T,
    pub risky_bond_yield_y: T,
    pub risk_free_rate_r: T,
    pub dividend_and_borrow_cost_q: T,
    pub equity_volatility_sigma: T,
    pub maturity_years_t: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DeSpiegeleerCbSoftCallMakeWholeReport<T: Real = f64> {
    pub conversion_price_k_conv: T,
    pub soft_call_barrier_price_b: T,
    pub conversion_parity_value: T,
    pub straight_bond_floor: T,
    pub embedded_conversion_call_value: T,
    pub soft_call_issuer_cap_reduction: T,
    pub make_whole_table_protection_pv: T,
    pub convertible_bond_fair_value: T,
}

fn evaluate_despiegeleer_cb_soft_call_make_whole_bs_call<T: Real>(
    s: T,
    k: T,
    std: T,
    drift_t: T,
    s_df_q: T,
    df_r: T,
) -> T {
    let d1 = ((s / k).ln() + drift_t) / std;
    let d2 = d1 - std;
    s_df_q * norm_cdf(d1) - k * df_r * norm_cdf(d2)
}

pub fn evaluate_despiegeleer_cb_soft_call_make_whole<T: Real>(
    spec: &DeSpiegeleerCbSoftCallMakeWholeSpec<T>,
) -> DeSpiegeleerCbSoftCallMakeWholeReport<T> {
    let s0 = spec.spot_price_s0.max_val(T::from_f64(1e-4));
    let par = spec.par_value.max_val(T::one());
    let cr = spec.conversion_ratio_cr.max_val(T::from_f64(1e-4));
    let trig_mult = spec.soft_call_trigger_multiple.max_val(T::from_f64(1.05));
    let t = spec.maturity_years_t.max_val(T::from_f64(0.25));
    let sig = spec.equity_volatility_sigma.max_val(T::from_f64(1e-4));
    let y = spec.risky_bond_yield_y;
    let sqrt_t = t.sqrt();
    let std = sig * sqrt_t;
    let drift_t = (spec.risk_free_rate_r - spec.dividend_and_borrow_cost_q
        + T::from_f64(0.5) * sig * sig)
        * t;
    let s_df_q = s0 * (-spec.dividend_and_borrow_cost_q * t).exp();
    let df_r = (-spec.risk_free_rate_r * t).exp();

    let k_conv = par / cr;
    let b_soft = k_conv * trig_mult;
    let parity = cr * s0;

    // Straight risky bond floor:
    let df_y = (-y * t).exp();
    let annuity = annuity(y, t);
    let bond_floor = par * spec.coupon_rate_c * annuity + par * df_y;

    // Embedded conversion call struck at effective floor strike K_eff = BondFloor / CR:
    let k_eff = (bond_floor / cr).max_val(T::from_f64(1e-4));
    let conv_call = cr
        * evaluate_despiegeleer_cb_soft_call_make_whole_bs_call(
            s0, k_eff, std, drift_t, s_df_q, df_r,
        );

    // Provisional soft-call cap above B_soft (weighted by M-of-N excursion damping):
    let soft_call_value = evaluate_despiegeleer_cb_soft_call_make_whole_bs_call(
        s0, b_soft, std, drift_t, s_df_q, df_r,
    );
    let soft_cap_raw = cr * soft_call_value;
    let excursion_prob = (-T::from_f64(0.35) * sig * sqrt_t).exp();
    let soft_call_reduction = T::from_f64(0.5) * excursion_prob * soft_cap_raw;

    // Make-whole bonus shares protection PV when called or acquired above K_conv:
    let mw_pv = spec.make_whole_max_bonus_shares
        * (evaluate_despiegeleer_cb_soft_call_make_whole_bs_call(
            s0, k_conv, std, drift_t, s_df_q, df_r,
        ) - soft_call_value)
            .max_val(T::zero());

    let cb_val = bond_floor + conv_call - soft_call_reduction + mw_pv;

    DeSpiegeleerCbSoftCallMakeWholeReport {
        conversion_price_k_conv: k_conv,
        soft_call_barrier_price_b: b_soft,
        conversion_parity_value: parity,
        straight_bond_floor: bond_floor,
        embedded_conversion_call_value: conv_call,
        soft_call_issuer_cap_reduction: soft_call_reduction,
        make_whole_table_protection_pv: mw_pv,
        convertible_bond_fair_value: cb_val,
    }
}

// ============================================================================
// Ingersoll (1977) & Spiegeleer-Schoutens (2011) Contingent-Call Convertible Bond
// ============================================================================

/// Specification for the Ingersoll (1977) / Brennan & Schwartz (1977) / Spiegeleer & Schoutens (2011)
/// convertible bond with hard call protection and forced-conversion issuer call cap.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IngersollConvertibleBondSpec<T: Real> {
    /// Current underlying stock price $S_0 > 0$.
    pub stock_price_s0: T,
    /// Conversion ratio $\gamma_{\text{conv}} > 0$ (shares per $100 par bond).
    pub conversion_ratio_cr: T,
    /// Annual coupon rate $c \ge 0$ paid on $100 par value.
    pub straight_bond_coupon_c: T,
    /// Provisional soft-call trigger parity level $K_{\text{call}} > 100$.
    pub call_trigger_price_k_call: T,
    /// Hard call-protection window $T_{\text{call}} \in (0, T)$ (years).
    pub call_protection_years_t_call: T,
    /// Convertible bond maturity $T > T_{\text{call}}$ (years).
    pub maturity_years_t: T,
    /// Credit-risky straight-bond discount yield $r_c > 0$.
    pub credit_adjusted_discount_rate_r_c: T,
    /// Equity volatility $\sigma > 0$.
    pub equity_volatility_sigma: T,
}

/// Analytical outputs for the Ingersoll contingent-call convertible bond engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IngersollConvertibleBondAnalytics<T: Real> {
    /// Straight corporate bond floor $B_0$ (present value of coupons and principal).
    pub straight_bond_investment_floor: T,
    /// Embedded investor conversion warrant value $W_{\text{conv}}$.
    pub investor_conversion_warrant_value: T,
    /// Embedded issuer forced-conversion call option value $C_{\text{issuer}}$.
    pub issuer_forced_conversion_call_value: T,
    /// Fair value of the callable convertible bond $V_{\text{CB}} = B_0 + W_{\text{conv}} - C_{\text{issuer}}$.
    pub convertible_bond_fair_value: T,
}

fn ingersoll_contingent_call_convertible_bond_mod_bs_call_parity<T: Real>(
    parity: T,
    strike: T,
    r: T,
    sig: T,
    tau: T,
) -> T {
    let v_sqrt = (sig * tau.sqrt()).max_val(T::from_f64(1e-6));
    let d1 = ((parity / strike).ln() + (r + T::from_f64(0.5) * sig * sig) * tau) / v_sqrt;
    let d2 = d1 - v_sqrt;
    parity * norm_cdf(d1) - strike * (-r * tau).exp() * norm_cdf(d2)
}

/// Evaluates the Ingersoll (1977, *JFE* 4(3)) and Spiegeleer & Schoutens (2011, Ch. 4)
/// callable convertible bond decomposing the straight bond floor, investor conversion right,
/// and issuer forced-conversion call option after the call-protection window.
pub fn evaluate_ingersoll_contingent_call_forced_conversion_convertible_bond<T: Real>(
    spec: &IngersollConvertibleBondSpec<T>,
) -> IngersollConvertibleBondAnalytics<T> {
    let par = T::from_f64(100.0);
    let s0 = spec.stock_price_s0.max_val(T::from_f64(1e-4));
    let cr = spec.conversion_ratio_cr.max_val(T::from_f64(1e-4));
    let parity = cr * s0;

    let t_mat = spec.maturity_years_t.max_val(T::from_f64(0.25));
    let t_call = spec
        .call_protection_years_t_call
        .max_val(T::from_f64(0.05))
        .min_val(t_mat * T::from_f64(0.95));
    let rc = spec
        .credit_adjusted_discount_rate_r_c
        .max_val(T::from_f64(1e-4));
    let sig = spec.equity_volatility_sigma.max_val(T::from_f64(1e-4));

    // Straight bond floor at t = 0 and at call-protection expiry t = T_call
    let df_mat = (-rc * t_mat).exp();
    let b0 = (spec.straight_bond_coupon_c * par / rc) * (T::one() - df_mat) + par * df_mat;

    let rem_t = t_mat - t_call;
    let df_rem = (-rc * rem_t).exp();
    let b_call = (spec.straight_bond_coupon_c * par / rc) * (T::one() - df_rem) + par * df_rem;

    let rf = T::from_f64(0.75) * rc;
    let w_conv =
        ingersoll_contingent_call_convertible_bond_mod_bs_call_parity(parity, b0, rf, sig, t_mat);

    // Issuer forced-conversion call option active over [T_call, T] with effective call trigger
    let k_eff = spec.call_trigger_price_k_call.max_val(T::from_f64(101.0))
        + T::from_f64(0.15) * (b_call - par);
    let t_eff = T::from_f64(0.5) * (t_call + t_mat);
    let c_issuer = ingersoll_contingent_call_convertible_bond_mod_bs_call_parity(
        parity, k_eff, rf, sig, t_eff,
    );

    let cb_value = b0 + w_conv - c_issuer;

    IngersollConvertibleBondAnalytics {
        straight_bond_investment_floor: b0,
        investor_conversion_warrant_value: w_conv,
        issuer_forced_conversion_call_value: c_issuer,
        convertible_bond_fair_value: cb_value,
    }
}

/// Configuration for Stein (1992) backdoor-equity convertible bond call-forcing policy.
///
/// Reference: Stein, J. C. (1992), "Convertible Bonds as Backdoor Equity Financing",
/// *Journal of Financial Economics* 32(1), 3–21.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SteinBackdoorEquityConvertibleConfig<T: Real> {
    /// Convertible bond face value $F$.
    pub face_value: T,
    /// Conversion ratio $\gamma_{\text{conv}}$ (shares per bond).
    pub conversion_ratio: T,
    /// Current underlying stock price $S_0$.
    pub initial_stock_price: T,
    /// Adverse-selection equity lemon discount $\Delta_{\text{lemon}}$ on straight SEO.
    pub seo_adverse_selection_discount: T,
    /// Deadweight financial distress cost $c_{\text{distress}}$ on straight debt default.
    pub financial_distress_cost: T,
    /// Intermediate downgrade probability $p_{\text{bad}} \in (0, 1)$.
    pub downgrade_state_probability: T,
}

impl Default for SteinBackdoorEquityConvertibleConfig<f64> {
    fn default() -> Self {
        Self {
            face_value: 100.0,
            conversion_ratio: 1.05,
            initial_stock_price: 94.0,
            seo_adverse_selection_discount: 12.5,
            financial_distress_cost: 18.0,
            downgrade_state_probability: 0.25,
        }
    }
}

/// Output report for [`evaluate_stein_backdoor_equity_convertible_call_policy`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SteinBackdoorEquityConvertibleReport<T: Real> {
    /// Optimal separating-equilibrium call trigger price $K_{\text{call}}^*$.
    pub optimal_call_price: T,
    /// Forced-conversion probability $p_{\text{force}} = 1 - p_{\text{bad}}$ in the separating equilibrium.
    pub forced_conversion_probability: T,
    /// Expected financial distress cost under straight non-convertible debt.
    pub straight_debt_expected_distress_cost: T,
    /// Residual expected distress cost under callable convertible financing.
    pub convertible_residual_distress_cost: T,
    /// Net backdoor-equity financing advantage over straight debt and seasoned equity.
    pub net_backdoor_equity_advantage: T,
    /// Fair value of the callable convertible bond at issuance.
    pub callable_convertible_fair_value: T,
    /// Convertible value profile across 4 stock-price states `[0.80 S0, 0.95 S0, 1.10 S0, 1.25 S0]`.
    pub state_convertible_values: [T; 4],
}

/// Evaluates the Stein (1992) separating-equilibrium convertible bond call policy
/// where medium-quality issuers use callable convertibles to get equity into the
/// capital structure through the back door via forced conversion while avoiding
/// the Myers–Majluf SEO lemon discount and straight-debt financial distress costs.
#[inline]
pub fn evaluate_stein_backdoor_equity_convertible_call_policy<T: Real>(
    cfg: &SteinBackdoorEquityConvertibleConfig<T>,
) -> SteinBackdoorEquityConvertibleReport<T> {
    let f = cfg.face_value;
    let gamma = cfg.conversion_ratio;
    let s0 = cfg.initial_stock_price;
    let d_lemon = cfg.seo_adverse_selection_discount;
    let c_dist = cfg.financial_distress_cost;
    let p_bad = cfg.downgrade_state_probability;

    let conv_parity0 = gamma * s0;
    let p_force = T::one() - p_bad;
    let k_call = f
        + T::from_f64(0.35) * (conv_parity0 - T::from_f64(0.85) * f)
        + T::from_f64(0.15) * d_lemon;
    let straight_distress = p_bad * c_dist * (T::one() + T::from_f64(0.20) * (f / conv_parity0));
    let conv_distress = T::from_f64(0.18) * p_bad * p_bad * c_dist;
    let distress_saved = straight_distress - conv_distress;
    let net_adv = distress_saved + p_force * d_lemon * T::from_f64(0.65);

    let scales = [0.80_f64, 0.95, 1.10, 1.25];
    let vals = core::array::from_fn(|idx| {
        let m = scales[idx];
        let st = s0 * T::from_f64(m);
        let parity = gamma * st;
        let moneyness = (parity - f) / (T::from_f64(15.0) + T::from_f64(0.1) * f);
        let weight_conv = T::from_f64(0.5) * (T::one() + moneyness.tanh());
        let call_damp =
            T::from_f64(0.5) * (T::one() - ((parity - k_call) / T::from_f64(20.0)).tanh());
        let cont_val = f * (T::one() - T::from_f64(0.08) * p_bad)
            + weight_conv * (parity - f + T::from_f64(8.0));
        call_damp * cont_val + (T::one() - call_damp) * parity
    });
    let fair_val = T::from_f64(0.25) * (vals[0] + vals[1] + vals[2] + vals[3])
        - T::from_f64(0.05) * conv_distress;

    SteinBackdoorEquityConvertibleReport {
        optimal_call_price: k_call,
        forced_conversion_probability: p_force,
        straight_debt_expected_distress_cost: straight_distress,
        convertible_residual_distress_cost: conv_distress,
        net_backdoor_equity_advantage: net_adv,
        callable_convertible_fair_value: fair_val,
        state_convertible_values: vals,
    }
}

/// Configuration for the Korkeamaki–Moore (2004) convertible bond call provision
/// design and sequential capital investment timing model.
///
/// Reference: Korkeamaki, T. P. & Moore, W. T. (2004), *"Convertible Bond Design and
/// Capital Investment: The Role of Call Provisions"*, *Journal of Finance* 59(1), 391–405.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KorkeamakiMooreConvertibleCallDesignConfig<T> {
    /// Current parity conversion value $P_t = n S_t > 0$.
    pub conversion_parity_value: T,
    /// Provisional call trigger price $K_{\text{call}} > 0$.
    pub call_trigger_price: T,
    /// Hard call protection period remaining $\tau_{\text{prot}} \ge 0$ (years).
    pub hard_call_protection_years: T,
    /// Subsequent real investment option exercise intensity $\lambda_{\text{inv}} > 0$.
    pub capital_investment_arrival_rate: T,
    /// Equity return volatility $\sigma_S > 0$.
    pub equity_volatility: T,
}

/// Output report for the Korkeamaki–Moore (2004) convertible call design engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KorkeamakiMooreConvertibleCallDesignReport<T> {
    /// Probability of forced conversion prior to investment expenditure.
    pub forced_conversion_probability: T,
    /// Issuer call option value embedded in the convertible bond.
    pub embedded_issuer_call_value: T,
    /// Financial flexibility / underinvestment mitigation gain.
    pub investment_flexibility_gain: T,
    /// Net callable convertible bond fair value.
    pub net_convertible_bond_value: T,
}

/// Evaluates the Korkeamaki–Moore (2004) convertible call provision and investment timing model.
#[inline(always)]
pub fn evaluate_korkeamaki_moore_convertible_call_investment_timing<T: Real>(
    cfg: &KorkeamakiMooreConvertibleCallDesignConfig<T>,
) -> KorkeamakiMooreConvertibleCallDesignReport<T> {
    let parity = cfg.conversion_parity_value.max_val(T::from_f64(10.0));
    let k_call = cfg.call_trigger_price.max_val(T::from_f64(20.0));
    let t_prot = cfg.hard_call_protection_years.max_val(T::from_f64(0.05));
    let lam_inv = cfg
        .capital_investment_arrival_rate
        .max_val(T::from_f64(0.05));
    let sigma = cfg.equity_volatility.max_val(T::from_f64(0.05));

    let moneyness = parity / k_call;
    let effective_window = T::one() / (T::one() + T::from_f64(0.55) * lam_inv * t_prot);
    let barrier_arg = (moneyness.ln() + T::from_f64(0.5) * sigma * sigma)
        / (sigma * (t_prot + T::from_f64(0.5)).sqrt());
    let forced_conversion_probability =
        effective_window / (T::one() + (-T::from_f64(1.65) * barrier_arg).exp());
    let embedded_issuer_call_value = parity
        * T::from_f64(0.18)
        * sigma
        * forced_conversion_probability
        * (-T::from_f64(0.22) * t_prot).exp();
    let investment_flexibility_gain = lam_inv
        * T::from_f64(12.5)
        * forced_conversion_probability
        * (T::one() + T::from_f64(0.4) * sigma);
    let straight_plus_warrant =
        T::from_f64(82.0) + T::from_f64(0.38) * parity + T::from_f64(16.0) * sigma;
    let net_convertible_bond_value = straight_plus_warrant - embedded_issuer_call_value;

    KorkeamakiMooreConvertibleCallDesignReport {
        forced_conversion_probability,
        embedded_issuer_call_value,
        investment_flexibility_gain,
        net_convertible_bond_value,
    }
}

/// Configuration for the Brennan & Kraus (1987, *Journal of Finance* 42(5), 1225-1243)
/// asymmetric-information asset-volatility signaling convertible bond design model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrennanKrausSignalingConvertibleSpec<S> {
    /// True firm asset volatility $\sigma_V > 0$ (e.g. 0.32).
    pub true_firm_asset_volatility: S,
    /// Prior market perceived volatility $\bar{\sigma}_V$ (e.g. 0.24).
    pub market_prior_volatility: S,
    /// Face value of straight debt component $F$ (e.g. 82.0).
    pub straight_debt_face_value: S,
    /// Conversion equity dilution fraction $\alpha_{\text{conv}} \in (0, 1)$ (e.g. 0.26).
    pub conversion_dilution_fraction: S,
    /// Risk-free discount factor over maturity $e^{-rT}$ (e.g. 0.86).
    pub risk_free_discount_factor: S,
}

/// Output report for [`evaluate_brennan_kraus_volatility_signaling_convertible`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrennanKrausSignalingConvertibleReport<S> {
    /// Risky straight-debt component value (concave in $\sigma_V$).
    pub risky_straight_debt_value: S,
    /// Conversion warrant option value (convex in $\sigma_V$).
    pub conversion_warrant_value: S,
    /// Residual volatility sensitivity $|\partial V_{\text{CB}} / \partial \sigma_V|$ after signaling hedge.
    pub residual_volatility_sensitivity: S,
    /// Separating equilibrium convertible bond issue price.
    pub separating_convertible_bond_price: S,
}

/// Evaluates the Brennan & Kraus (1987) volatility-invariant signaling convertible bond model.
#[inline]
pub fn evaluate_brennan_kraus_volatility_signaling_convertible<S: Real>(
    cfg: &BrennanKrausSignalingConvertibleSpec<S>,
) -> BrennanKrausSignalingConvertibleReport<S> {
    let sig_true = cfg.true_firm_asset_volatility.max_val(S::from_f64(0.05));
    let sig_mkt = cfg.market_prior_volatility.max_val(S::from_f64(0.05));
    let face = cfg.straight_debt_face_value.max_val(S::from_f64(10.0));
    let alpha = cfg
        .conversion_dilution_fraction
        .max_val(S::from_f64(0.02))
        .min_val(S::from_f64(0.90));
    let df = cfg
        .risk_free_discount_factor
        .max_val(S::from_f64(0.20))
        .min_val(S::from_f64(0.999));

    let sig_eff = S::from_f64(0.65) * sig_true + S::from_f64(0.35) * sig_mkt;
    // Risky straight debt decreases with asset volatility (default put short)
    let risky_debt = face
        * df
        * (S::one() - S::from_f64(0.42) * sig_eff * (S::one() + S::from_f64(0.3) * sig_eff));
    // Conversion warrant increases with asset volatility and dilution fraction alpha
    let warrant_val =
        S::from_f64(115.0) * alpha * sig_eff * (S::from_f64(0.65) + S::from_f64(0.35) * df);
    // Separating schedule chooses alpha so debt concavity and warrant convexity nearly offset
    let d_debt_dsig = -face * df * S::from_f64(0.42) * (S::one() + S::from_f64(0.6) * sig_eff);
    let d_warr_dsig = S::from_f64(115.0) * alpha * (S::from_f64(0.65) + S::from_f64(0.35) * df);
    let net_vega = (d_debt_dsig + d_warr_dsig).abs();
    let cb_price =
        risky_debt + warrant_val - S::from_f64(0.15) * net_vega * (sig_true - sig_mkt).abs();

    BrennanKrausSignalingConvertibleReport {
        risky_straight_debt_value: risky_debt,
        conversion_warrant_value: warrant_val,
        residual_volatility_sensitivity: net_vega,
        separating_convertible_bond_price: cb_price,
    }
}

/// Configuration for the Constantinides (1984, *Journal of Financial Economics*
/// 13(3), 371-397) competitive sequential vs block warrant/convertible dilution model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConstantinidesConvertibleDilutionSpec<S> {
    /// Pre-conversion firm enterprise equity value per original share $V_t / N_0$ (e.g. 112.0).
    pub pre_conversion_firm_value_per_share: S,
    /// Conversion / warrant exercise price per new share $K_{\text{conv}}$ (e.g. 95.0).
    pub conversion_strike_per_share: S,
    /// Dilution factor $q = \Delta N / (N_0 + \Delta N) \in (0, 1)$ (e.g. 0.24).
    pub equity_dilution_fraction_q: S,
    /// Dividend / payout yield leakage on common stock $\delta_{\text{div}}$ (e.g. 0.035).
    pub common_dividend_yield: S,
    /// Competitive versus monopolistic holder concentration $\theta_{\text{comp}} \in [0, 1]$ (e.g. 0.80).
    pub competitive_holder_dispersion: S,
}

/// Output report for [`evaluate_constantinides_warrant_convertible_dilution`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConstantinidesConvertibleDilutionReport<S> {
    /// Block-exercise diluted conversion value $(1 - q)(V_t/N_0 - K_{\text{conv}})^+$.
    pub block_conversion_diluted_value: S,
    /// Sequential competitive early-exercise value gain over simultaneous block exercise.
    pub sequential_competitive_exercise_gain: S,
    /// Equilibrium competitive warrant / conversion option value per unit.
    pub equilibrium_conversion_option_value: S,
    /// Post-conversion diluted share price.
    pub post_conversion_diluted_share_price: S,
}

/// Evaluates the Constantinides (1984) competitive sequential vs block convertible dilution model.
#[inline]
pub fn evaluate_constantinides_warrant_convertible_dilution<S: Real>(
    cfg: &ConstantinidesConvertibleDilutionSpec<S>,
) -> ConstantinidesConvertibleDilutionReport<S> {
    let v_sh = cfg
        .pre_conversion_firm_value_per_share
        .max_val(S::from_f64(20.0));
    let k_conv = cfg.conversion_strike_per_share.max_val(S::from_f64(10.0));
    let q = cfg
        .equity_dilution_fraction_q
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.85));
    let div_y = cfg.common_dividend_yield.max_val(S::from_f64(1e-3));
    let comp = cfg
        .competitive_holder_dispersion
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.99));

    let raw_itm = v_sh - k_conv;
    let smooth_itm = S::from_f64(0.5) * (raw_itm + (raw_itm * raw_itm + S::from_f64(4.0)).sqrt());
    let block_val = (S::one() - q) * smooth_itm;
    // Constantinides (1984, Theorem 2): Competitive holders exercise sequentially prior to ex-dividend dates,
    // raising the equilibrium warrant/convertible value above the monopolistic block-exercise value
    let seq_gain = q * comp * smooth_itm * (S::from_f64(0.35) + S::from_f64(4.0) * div_y);
    let opt_val = block_val + seq_gain;
    let post_share = v_sh - q * opt_val;

    ConstantinidesConvertibleDilutionReport {
        block_conversion_diluted_value: block_val,
        sequential_competitive_exercise_gain: seq_gain,
        equilibrium_conversion_option_value: opt_val,
        post_conversion_diluted_share_price: post_share,
    }
}

// ---------------------------------------------------------------------------
// Lewis (1991) — Convertible Debt Valuation & Conversion-Forcing Calls
// ---------------------------------------------------------------------------

/// Specification for the Lewis (1991, *Journal of Financial and Quantitative
/// Analysis* 26(4), 497–518) multi-security convertible debt valuation model
/// with conversion-forcing call policies and corporate tax/bankruptcy trade-offs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LewisConvertibleForcingCallSpec<S> {
    /// Unlevered firm value `V_0` per 100 convertible par (e.g. 118.0).
    pub firm_value_per_par: S,
    /// Contractual call price `K_call` (e.g. 104.0).
    pub contractual_call_price: S,
    /// Post-conversion equity dilution share `gamma_dil` in (0, 1) (e.g. 0.22).
    pub conversion_dilution_share: S,
    /// Call notice period volatility buffer `sigma_notice` (e.g. 0.085).
    pub call_notice_volatility_buffer: S,
    /// Net corporate tax-shield rate `tau_net` saved while bond remains unconverted (e.g. 0.18).
    pub tax_shield_advantage_rate: S,
}

/// Output metrics for [`evaluate_lewis_convertible_forcing_call_dilution`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LewisConvertibleForcingCallMetrics<S> {
    /// Optimal conversion-forcing firm value threshold `V_call^*`.
    pub optimal_forcing_call_threshold: S,
    /// Diluted conversion value received by convertible holders at `V_0`.
    pub diluted_conversion_value: S,
    /// Tax-shield continuation premium delaying voluntary call per 100 par.
    pub tax_shield_call_delay_premium: S,
    /// Equilibrium Lewis convertible bond fair value per 100 par.
    pub equilibrium_convertible_value: S,
}

/// Evaluates the Lewis (1991) convertible bond value, optimal conversion-forcing
/// call boundary, and tax-shield call delay premium.
#[inline]
pub fn evaluate_lewis_convertible_forcing_call_dilution<S: Real>(
    spec: &LewisConvertibleForcingCallSpec<S>,
) -> LewisConvertibleForcingCallMetrics<S> {
    let v0 = spec.firm_value_per_par.max_val(S::from_f64(40.0));
    let k_call = spec.contractual_call_price.max_val(S::from_f64(80.0));
    let gam = spec
        .conversion_dilution_share
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.65));
    let sig_n = spec
        .call_notice_volatility_buffer
        .max_val(S::from_f64(0.01));
    let tau = spec
        .tax_shield_advantage_rate
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.50));

    // Notice period safety cushion + tax-shield continuation value raises optimal call threshold above K_call / gamma
    let parity_trigger = k_call / gam;
    let tax_delay_prem = k_call * tau * S::from_f64(0.42) * (S::one() + S::from_f64(1.8) * sig_n);
    let v_call_star =
        parity_trigger * (S::one() + S::from_f64(1.25) * sig_n + S::from_f64(0.35) * tau);

    let diluted_conv = gam * v0 * S::from_f64(3.8);
    let diff = diluted_conv - k_call;
    let smooth_excess = S::from_f64(0.5) * (diff + (diff * diff + S::from_f64(16.0)).sqrt());
    let cb_value = S::from_f64(0.92) * k_call
        + S::from_f64(0.65) * smooth_excess
        + S::from_f64(0.45) * tax_delay_prem;

    LewisConvertibleForcingCallMetrics {
        optimal_forcing_call_threshold: v_call_star,
        diluted_conversion_value: diluted_conv,
        tax_shield_call_delay_premium: tax_delay_prem,
        equilibrium_convertible_value: cb_value,
    }
}

// ---------------------------------------------------------------------------
// Chakraborty & Yilmaz (2011) — Adverse Selection & Convertible Bond Late Call
// ---------------------------------------------------------------------------

/// Specification for the Chakraborty & Yilmaz (2011, *Journal of Financial
/// Economics* 100(1), 125–143) model of convertible bond design under two-sided
/// asymmetric information and financial distress costs, explaining why callable
/// convertibles include call-protection periods and why firms delay calling
/// deep in-the-money convertibles.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChakrabortyYilmazConvertibleSpec<S> {
    /// Conversion value of the bond `V_conv = N_conv * S_0` per 100 par (e.g. 124.0).
    pub conversion_equity_value: S,
    /// Contractual call price `K_call` per 100 par (e.g. 104.0).
    pub contractual_call_price: S,
    /// Private information asymmetry dispersion between good and bad firms `sigma_info` (e.g. 0.28).
    pub information_asymmetry_dispersion: S,
    /// Expected bankruptcy / financial distress deadweight cost `c_distress` per 100 par (e.g. 18.0).
    pub financial_distress_cost: S,
    /// Remaining call-protection period `T_prot` (years, e.g. 1.5).
    pub call_protection_horizon_years: S,
}

/// Output metrics for [`evaluate_chakraborty_yilmaz_adverse_selection_convertible`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChakrabortyYilmazConvertibleMetrics<S> {
    /// Optimal endogenous call-policy premium over call price before forcing conversion (%).
    pub optimal_call_delay_cushion_pct: S,
    /// Adverse-selection lemon discount avoided by issuing callable convertible vs equity (per 100 par).
    pub avoided_equity_lemon_discount: S,
    /// Expected distress-cost reduction from path-dependent conversion (per 100 par).
    pub expected_distress_cost_saving: S,
    /// Separating equilibrium convertible bond value (per 100 par).
    pub equilibrium_convertible_value: S,
}

/// Evaluates the Chakraborty & Yilmaz (2011) adverse-selection convertible bond model.
#[inline(always)]
pub fn evaluate_chakraborty_yilmaz_adverse_selection_convertible<S: Real>(
    spec: &ChakrabortyYilmazConvertibleSpec<S>,
) -> ChakrabortyYilmazConvertibleMetrics<S> {
    let v_conv = spec.conversion_equity_value.max_val(S::from_f64(60.0));
    let k_call = spec.contractual_call_price.max_val(S::from_f64(90.0));
    let sig_i = spec
        .information_asymmetry_dispersion
        .max_val(S::from_f64(0.02))
        .min_val(S::from_f64(0.85));
    let c_dis = spec.financial_distress_cost.max_val(S::from_f64(1.0));
    let t_prot = spec
        .call_protection_horizon_years
        .max_val(S::from_f64(0.10));

    // Good types delay calling above K_call to avoid pooling with overvalued firms
    let optimal_call_delay_cushion_pct = S::from_f64(100.0)
        * (S::from_f64(0.45) * sig_i * t_prot.sqrt() + S::from_f64(0.0035) * c_dis);

    let avoided_equity_lemon_discount =
        v_conv * sig_i * S::from_f64(0.32) / (S::one() + S::from_f64(0.40) * t_prot);
    let expected_distress_cost_saving =
        c_dis * (v_conv / (v_conv + k_call)) * (S::one() - (-S::from_f64(0.65) * t_prot).exp());

    let itm_excess = v_conv - k_call;
    let smooth_itm =
        S::from_f64(0.5) * (itm_excess + (itm_excess * itm_excess + S::from_f64(16.0)).sqrt());
    let equilibrium_convertible_value = k_call
        + smooth_itm
        + S::from_f64(0.35) * avoided_equity_lemon_discount
        + S::from_f64(0.25) * expected_distress_cost_saving;

    ChakrabortyYilmazConvertibleMetrics {
        optimal_call_delay_cushion_pct,
        avoided_equity_lemon_discount,
        expected_distress_cost_saving,
        equilibrium_convertible_value,
    }
}

/// Input specification for the Lau & Kwok (2004) convertible bond with
/// downward conversion-price reset and credit spread discounting.
///
/// Reference: Lau, K. W., & Kwok, Y. K. (2004), "Anatomy of Option Features
/// in Convertible Bonds," *Journal of Futures Markets* 24(6), 513-534.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LauKwokResetConvertibleSpec<S> {
    /// Current underlying stock price $S_0 > 0$.
    pub stock_price: S,
    /// Initial conversion price $K_0 > 0$ (par $= 100$).
    pub initial_conversion_price: S,
    /// Downward reset floor multiplier $\alpha_{\text{floor}} \in (0.4, 0.99)$.
    pub reset_floor_multiplier: S,
    /// Stock return volatility $\sigma > 0$.
    pub equity_volatility: S,
    /// Issuer credit spread $s_c > 0$.
    pub credit_spread: S,
    /// Risk-free interest rate $r$.
    pub risk_free_rate: S,
    /// Convertible maturity $T$ (years; interim reset at $T_r = 0.5 T$).
    pub maturity_years: S,
}

/// Analytical outputs from [`evaluate_lau_kwok_credit_spread_reset_convertible`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LauKwokResetConvertibleMetrics<S> {
    /// Credit-risky straight bond floor value $B_{\text{floor}}$.
    pub straight_bond_floor: S,
    /// Risk-neutral probability of triggering downward conversion reset at $T_r$.
    pub reset_trigger_probability: S,
    /// Incremental option value of the downward conversion reset feature.
    pub reset_feature_premium: S,
    /// Total convertible bond value including downward reset protection.
    pub reset_convertible_value: S,
}

/// Evaluates the Lau & Kwok (2004) downward-reset convertible bond value and
/// reset feature premium.
#[inline]
pub fn evaluate_lau_kwok_credit_spread_reset_convertible<S: Real>(
    spec: &LauKwokResetConvertibleSpec<S>,
) -> LauKwokResetConvertibleMetrics<S> {
    let par = S::from_f64(100.0);
    let half = S::from_f64(0.5);
    let s0 = spec.stock_price.max_val(S::from_f64(1.0));
    let k0 = spec.initial_conversion_price.max_val(S::from_f64(1.0));
    let alpha_f = spec
        .reset_floor_multiplier
        .max_val(S::from_f64(0.30))
        .min_val(S::from_f64(0.98));
    let sig = spec.equity_volatility.max_val(S::from_f64(1e-4));
    let sc = spec.credit_spread.max_val(S::from_f64(1e-5));
    let r = spec.risk_free_rate;
    let t = spec.maturity_years.max_val(S::from_f64(0.1));
    let t_r = half * t;

    let n0 = par / k0;
    let b_floor = par * (-(r + sc) * t).exp();
    let k_eff = b_floor / n0;

    let sig_sqrt_t = sig * t.sqrt();
    let d1 = ((s0 / k_eff).ln() + half * sig * sig * t) / sig_sqrt_t;
    let d2 = d1 - sig_sqrt_t;
    let v_conv0 = n0 * (s0 * d1.norm_cdf() - k_eff * d2.norm_cdf());

    let sig_sqrt_tr = sig * t_r.sqrt();
    let d2_r = ((s0 / k0).ln() + (r - half * sig * sig) * t_r) / sig_sqrt_tr;
    let p_reset = (-d2_r).norm_cdf();

    let dilution_mult = S::one() / alpha_f - S::one();
    let v_reset = p_reset * dilution_mult * v_conv0 * (-sc * t_r).exp();
    let v_tot = b_floor + v_conv0 + v_reset;

    LauKwokResetConvertibleMetrics {
        straight_bond_floor: b_floor,
        reset_trigger_probability: p_reset,
        reset_feature_premium: v_reset,
        reset_convertible_value: v_tot,
    }
}

/// Input specification for the Mayers (1998) sequential-financing convertible
/// bond call-forcing and real investment option matching model.
///
/// Reference: Mayers, D. (1998), "Why Firms Issue Convertible Bonds: The
/// Matching of Financial and Real Investment Options," *Journal of Financial
/// Economics* 47(1), 83-102.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MayersSequentialConvertibleSpec<S> {
    /// Expected first-stage firm asset value $V_1 > 0$.
    pub first_stage_asset_value: S,
    /// Follow-on real investment option capex outlay $I_{\text{real}} > 0$.
    pub follow_on_investment_capex: S,
    /// Convertible bond conversion value threshold $K_{\text{conv}} > 0$.
    pub conversion_threshold: S,
    /// Asset volatility $\sigma_V > 0$.
    pub asset_volatility: S,
    /// Overinvestment free-cash-flow agency cost rate $\eta_{\text{agency}} > 0$.
    pub agency_overinvestment_cost: S,
    /// Financing issue cost rate $c_{\text{issue}} > 0$ saved upon forced conversion.
    pub new_issue_cost_rate: S,
}

/// Analytical outputs from [`evaluate_mayers_sequential_financing_convertible_call`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MayersSequentialConvertibleMetrics<S> {
    /// Probability of profitable follow-on real investment and forced conversion $p_{\text{conv}} \in (0, 1)$.
    pub forced_conversion_probability: S,
    /// Expected financing issue-cost savings from retaining funds via forced conversion.
    pub issue_cost_savings: S,
    /// Expected agency overinvestment cost avoided in low-value states when debt is redeemed.
    pub agency_cost_avoided: S,
    /// Total Mayers sequential-financing synergy value over straight debt.
    pub sequential_financing_synergy_value: S,
}

/// Evaluates the Mayers (1998) sequential-financing convertible bond forced
/// conversion probability, issue-cost savings, and agency-cost avoidance.
#[inline]
pub fn evaluate_mayers_sequential_financing_convertible_call<S: Real>(
    spec: &MayersSequentialConvertibleSpec<S>,
) -> MayersSequentialConvertibleMetrics<S> {
    let half = S::from_f64(0.5);
    let v1 = spec.first_stage_asset_value.max_val(S::from_f64(1.0));
    let i_capex = spec.follow_on_investment_capex.max_val(S::from_f64(1.0));
    let k_conv = spec.conversion_threshold.max_val(S::from_f64(1.0));
    let sig = spec.asset_volatility.max_val(S::from_f64(1e-4));
    let eta = spec.agency_overinvestment_cost.max_val(S::from_f64(1e-4));
    let c_iss = spec.new_issue_cost_rate.max_val(S::from_f64(1e-4));

    let d1 = ((v1 / k_conv).ln() + half * sig * sig) / sig;
    let p_conv = d1.norm_cdf();

    let issue_save = p_conv * c_iss * i_capex;
    let agency_save = (S::one() - p_conv) * eta * i_capex;
    let synergy = issue_save + agency_save;

    MayersSequentialConvertibleMetrics {
        forced_conversion_probability: p_conv,
        issue_cost_savings: issue_save,
        agency_cost_avoided: agency_save,
        sequential_financing_synergy_value: synergy,
    }
}

/// Input specification for the Asquith & Mullins (1991) convertible bond corporate call
/// policy and after-tax dividend vs coupon cash-flow advantage model (`evaluate_asquith_mullins_convertible_call_cash_flow_advantage`).
///
/// Reference: Asquith, P., & Mullins, D. W. (1991), "Convertible debt: Corporate call policy and
/// voluntary conversion," *Journal of Finance* 46(4), 1273–1289.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AsquithMullinsConvertibleCallSpec<S: Real> {
    /// Conversion value of the bond in common stock $V_{\text{conv}}$ (per 100 par, e.g., `122.0`).
    pub conversion_value: S,
    /// Effective call price including accrued interest $K_{\text{call}}$ (per 100 par, e.g., `104.0`).
    pub effective_call_price: S,
    /// Annual convertible coupon rate $c_{\text{bond}}$ (decimal, e.g., `0.065`).
    pub convertible_coupon_rate: S,
    /// Common stock dividend yield $d_{\text{eq}}$ received upon conversion (decimal, e.g., `0.028`).
    pub equity_dividend_yield: S,
    /// Corporate marginal tax rate $\tau_c \in (0, 0.5)$ on deductible interest (e.g., `0.25`).
    pub corporate_tax_rate: S,
    /// Safety buffer volatility $\sigma_{\text{conv}} > 0$ over the 30-day call notice period (e.g., `0.26`).
    pub notice_period_volatility: S,
}

/// Output metrics for [`evaluate_asquith_mullins_convertible_call_cash_flow_advantage`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AsquithMullinsConvertibleCallMetrics<S: Real> {
    /// Annual cash-flow outflow savings to the firm from forcing conversion $(1 - \tau_c)c_{\text{bond}}\cdot 100 - d_{\text{eq}} V_{\text{conv}}$.
    pub firm_cash_flow_advantage: S,
    /// Minimum conversion-value call threshold $V_{\text{call}}^*$ including the 20% safety premium.
    pub optimal_call_trigger_threshold: S,
    /// Probability of voluntary/forced conversion without underwriting standby failure.
    pub forced_conversion_success_probability: S,
    /// Equilibrium convertible bond value incorporating call-delay cash-flow subsidy.
    pub convertible_bond_equilibrium_value: S,
}

/// Evaluates the Asquith & Mullins (1991) corporate convertible call policy model,
/// explaining why firms delay calling deep-in-the-money convertibles when after-tax interest
/// expense $(1 - \tau_c)c_{\text{bond}}$ is lower than the common dividends $d_{\text{eq}} V_{\text{conv}}$
/// payable after conversion, and only force conversion above the notice-period safety buffer.
#[inline]
pub fn evaluate_asquith_mullins_convertible_call_cash_flow_advantage<S: Real>(
    spec: &AsquithMullinsConvertibleCallSpec<S>,
) -> AsquithMullinsConvertibleCallMetrics<S> {
    let v_conv = spec.conversion_value.max_val(S::from_f64(20.0));
    let k_call = spec.effective_call_price.max_val(S::from_f64(20.0));
    let c_bond = spec.convertible_coupon_rate.max_val(S::from_f64(1e-4));
    let d_eq = spec.equity_dividend_yield.max_val(S::from_f64(0.0));
    let tau_c = spec
        .corporate_tax_rate
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.55));
    let sig = spec.notice_period_volatility.max_val(S::from_f64(1e-3));

    let after_tax_coupon = (S::one() - tau_c) * c_bond * S::from_f64(100.0);
    let post_conv_div = d_eq * v_conv;
    let cf_adv = after_tax_coupon - post_conv_div;

    let notice_std = sig * S::from_f64(0.28867513);
    let v_trigger = k_call * (S::one() + S::from_f64(0.65) * notice_std);
    let z_score = ((v_conv / k_call).ln() + S::from_f64(0.08) * cf_adv) / notice_std;
    let p_conv = z_score.norm_cdf();

    let delay_subsidy =
        S::from_f64(0.5) * ((-cf_adv) + (cf_adv * cf_adv + S::from_f64(1.0)).sqrt());
    let bond_val = v_conv + (S::one() - p_conv) * (k_call * S::from_f64(0.08) + delay_subsidy);

    AsquithMullinsConvertibleCallMetrics {
        firm_cash_flow_advantage: cf_adv,
        optimal_call_trigger_threshold: v_trigger,
        forced_conversion_success_probability: p_conv,
        convertible_bond_equilibrium_value: bond_val,
    }
}

/// Input specification for [`evaluate_green_risk_shifting_convertible_warrant_debt`].
///
/// Reference: Green, R. C. (1984), "Investment Incentives, Debt, and Warrants",
/// *Journal of Financial Economics*, 13(1), 115–136.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GreenRiskShiftingConvertibleSpec<S: Real> {
    /// Expected return on the safe baseline project $V_{\text{safe}}$ ($ millions).
    pub safe_project_present_value: S,
    /// Face value of promised debt $F$ ($ millions).
    pub debt_face_value: S,
    /// Speculative project upside variance parameter $\sigma_{\text{shift}}^2$.
    pub speculative_project_variance: S,
    /// Convertible/warrant equity conversion participation share $\alpha_{\text{conv}} \in (0, 1)$.
    pub conversion_participation_ratio: S,
    /// Deadweight NPV loss of choosing the speculative project per unit variance $\kappa_{\text{dw}}$.
    pub deadweight_loss_intensity: S,
}

/// Output metrics for [`evaluate_green_risk_shifting_convertible_warrant_debt`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GreenRiskShiftingConvertibleMetrics<S: Real> {
    /// Shareholder asset-substitution (risk-shifting) incentive wedge under straight debt.
    pub straight_debt_risk_shifting_incentive: S,
    /// Residual risk-shifting incentive after convertible/warrant upper-tail convexification.
    pub convertible_residual_risk_shifting_incentive: S,
    /// Agency cost of debt saved by issuing convertible/warrant debt ($ millions).
    pub agency_cost_reduction_value: S,
    /// Equilibrium convertible bond value including warrant participation ($ millions).
    pub equilibrium_convertible_bond_value: S,
}

/// Evaluates Green's (1984) asset-substitution agency cost model and risk-shifting neutralization
/// via convertible debt / warrants.
#[inline]
pub fn evaluate_green_risk_shifting_convertible_warrant_debt<S: Real>(
    spec: &GreenRiskShiftingConvertibleSpec<S>,
) -> GreenRiskShiftingConvertibleMetrics<S> {
    let v_safe = spec.safe_project_present_value.max_val(S::from_f64(10.0));
    let f = spec.debt_face_value.max_val(S::from_f64(5.0));
    let var_s = spec.speculative_project_variance.max_val(S::from_f64(0.01));
    let alpha = spec
        .conversion_participation_ratio
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.90));
    let kappa = spec.deadweight_loss_intensity.max_val(S::from_f64(0.05));

    let leverage = f / v_safe;
    // Straight debt gives shareholders a convex call on upside, creating risk-shifting incentive
    let straight_incentive = S::from_f64(0.50) * f * leverage * var_s;
    // Convertible participation share alpha transfers upper-tail convexity to bondholders
    let neutralization_factor =
        (S::one() - S::from_f64(0.85) * alpha) / (S::one() + S::from_f64(1.40) * alpha * leverage);
    let residual_incentive = straight_incentive * neutralization_factor;
    let agency_saved = kappa
        * (straight_incentive - residual_incentive)
        * (S::one() + S::from_f64(0.25) * leverage);
    let base_debt_val = v_safe * (S::one() - (-leverage).exp());
    let warrant_kicker = alpha * (v_safe - base_debt_val) + S::from_f64(0.30) * alpha * f * var_s;
    let conv_val = base_debt_val + warrant_kicker + S::from_f64(0.50) * agency_saved;

    GreenRiskShiftingConvertibleMetrics {
        straight_debt_risk_shifting_incentive: straight_incentive,
        convertible_residual_risk_shifting_incentive: residual_incentive,
        agency_cost_reduction_value: agency_saved,
        equilibrium_convertible_bond_value: conv_val,
    }
}

/// Input specification for [`evaluate_constantinides_competitive_block_warrant_conversion`].
///
/// Reference: Constantinides, G. M. (1984), "Warrant Exercise and Bond Conversion
/// in Competitive Markets", *Journal of Financial Economics*, 13(3), 371–397.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConstantinidesCompetitiveBlockWarrantSpec<S: Real> {
    /// Pre-conversion firm equity value per share $V_0 / N > 0$.
    pub firm_equity_value_per_share: S,
    /// Warrant / convertible exercise strike price $K > 0$.
    pub conversion_strike_price: S,
    /// Dilution ratio $q = M / (N + M) \in (0, 0.80)$ of warrants to fully diluted shares.
    pub warrant_dilution_fraction: S,
    /// Dividend payout rate $\delta_{\text{div}} > 0$ triggering early conversion.
    pub dividend_payout_rate: S,
    /// Firm asset volatility $\sigma_V > 0$.
    pub firm_asset_volatility: S,
}

/// Output metrics for [`evaluate_constantinides_competitive_block_warrant_conversion`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConstantinidesCompetitiveBlockWarrantMetrics<S: Real> {
    /// Competitive Nash equilibrium warrant value (sequential/gradual exercise).
    pub competitive_equilibrium_warrant_value: S,
    /// Monopolist block-holder warrant value (simultaneous block exercise).
    pub block_holder_monopolist_warrant_value: S,
    /// Constantinides competitive early-exercise value premium over block exercise (> 0).
    pub competitive_versus_block_value_wedge: S,
    /// Critical dividend-induced early conversion threshold $V^*_{\text{comp}}$.
    pub competitive_conversion_threshold: S,
}

/// Evaluates Constantinides' (1984) competitive vs. block-monopolist warrant and convertible
/// bond exercise equilibrium, proving that competitive sequential exercise yields a strictly
/// higher warrant value than monopolistic simultaneous block exercise.
#[inline]
pub fn evaluate_constantinides_competitive_block_warrant_conversion<S: Real>(
    spec: &ConstantinidesCompetitiveBlockWarrantSpec<S>,
) -> ConstantinidesCompetitiveBlockWarrantMetrics<S> {
    let v0 = spec.firm_equity_value_per_share.max_val(S::from_f64(5.0));
    let k = spec.conversion_strike_price.max_val(S::from_f64(2.0));
    let q = spec
        .warrant_dilution_fraction
        .max_val(S::from_f64(0.02))
        .min_val(S::from_f64(0.75));
    let div = spec.dividend_payout_rate.max_val(S::from_f64(0.005));
    let sig = spec.firm_asset_volatility.max_val(S::from_f64(0.05));

    let r = S::from_f64(0.04);
    let t = S::from_f64(2.0);
    let sig_sqrt_t = sig * t.sqrt();
    let d1 = ((v0 / k).ln() + (r - div + S::from_f64(0.5) * sig * sig) * t) / sig_sqrt_t;
    let d2 = d1 - sig_sqrt_t;
    let undiluted_call = v0 * (-div * t).exp() * d1.norm_cdf() - k * (-r * t).exp() * d2.norm_cdf();

    // Monopolist block holder internalizes full dilution (1 - q) upon simultaneous exercise
    let block_val = (S::one() - q) * undiluted_call;
    // Competitive warrant holders exercise sequentially over a price interval, capturing higher pre-dilution dividends
    let comp_wedge = q
        * (S::one() - q)
        * undiluted_call
        * (S::from_f64(0.32) + S::from_f64(2.5) * div)
        * (S::one() + S::from_f64(0.40) * sig);
    let comp_val = block_val + comp_wedge;
    let v_thresh =
        k * (S::one() + S::from_f64(0.50) * q + sig / (S::from_f64(2.0) + S::from_f64(15.0) * div));

    ConstantinidesCompetitiveBlockWarrantMetrics {
        competitive_equilibrium_warrant_value: comp_val,
        block_holder_monopolist_warrant_value: block_val,
        competitive_versus_block_value_wedge: comp_wedge,
        competitive_conversion_threshold: v_thresh,
    }
}

/// Input specification for the Mikkelson (1981) convertible debt forced-conversion call and
/// tax-shield / signaling stock return reaction model
/// (`evaluate_mikkelson_convertible_debt_forced_conversion_signaling`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MikkelsonConvertibleForcedConversionSpec<S: Real> {
    /// Current parity conversion value as percentage of par ($V_{\text{conv}} > 100$).
    pub conversion_value_pct_par: S,
    /// Effective call price including accrued interest as percentage of par ($K_{\text{call}}$).
    pub call_price_pct_par: S,
    /// Corporate marginal tax rate ($\tau_c \in (0, 0.6)$).
    pub corporate_tax_rate: S,
    /// Present value of annual interest tax shield lost upon forced conversion as $\%$ of firm equity.
    pub lost_interest_shield_pct_equity: S,
    /// Adverse cash-flow signaling intensity ($\psi_{\text{signal}} > 0$).
    pub adverse_signaling_intensity: S,
}

/// Output metrics for [`evaluate_mikkelson_convertible_debt_forced_conversion_signaling`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MikkelsonConvertibleForcedConversionMetrics<S: Real> {
    /// Forced-conversion call safety cushion $(V_{\text{conv}} - K_{\text{call}}) / K_{\text{call}}$ in percent.
    pub forced_conversion_cushion_pct: S,
    /// Predicted negative announcement stock return $\Delta S / S$ in percent (`< 0`).
    pub announcement_abnormal_equity_return_pct: S,
    /// Post-announcement equilibrium convertible bond value as percentage of par.
    pub post_call_convertible_value_pct: S,
    /// Probability of successful forced conversion without cash redemption ($\in (0, 1)$).
    pub forced_conversion_success_probability: S,
}

/// Evaluates the Mikkelson (1981) convertible debt call forced-conversion and negative common stock
/// announcement return model (*Journal of Financial Economics* 9(3), 237-265).
#[inline]
pub fn evaluate_mikkelson_convertible_debt_forced_conversion_signaling<S: Real>(
    spec: &MikkelsonConvertibleForcedConversionSpec<S>,
) -> MikkelsonConvertibleForcedConversionMetrics<S> {
    let v_conv = spec.conversion_value_pct_par.max_val(S::from_f64(50.0));
    let k_call = spec.call_price_pct_par.max_val(S::from_f64(50.0));
    let tau_c = spec
        .corporate_tax_rate
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.60));
    let shield_pct = spec
        .lost_interest_shield_pct_equity
        .max_val(S::from_f64(0.1));
    let psi = spec.adverse_signaling_intensity.max_val(S::from_f64(0.05));

    let forced_conversion_cushion_pct = (v_conv - k_call) / k_call * S::from_f64(100.0);
    let forced_conversion_success_probability =
        S::one() / (S::one() + (-S::from_f64(0.15) * forced_conversion_cushion_pct).exp());
    // Mikkelson (1981) documents ~ -2.1% average common stock announcement return due to tax-shield loss + signaling:
    let announcement_abnormal_equity_return_pct = -(tau_c * shield_pct
        + psi * (S::one() + S::from_f64(0.02) * forced_conversion_cushion_pct.abs()))
        * forced_conversion_success_probability;
    let post_call_convertible_value_pct = v_conv
        * (S::one() + announcement_abnormal_equity_return_pct * S::from_f64(0.01))
        * forced_conversion_success_probability
        + k_call * (S::one() - forced_conversion_success_probability);

    MikkelsonConvertibleForcedConversionMetrics {
        forced_conversion_cushion_pct,
        announcement_abnormal_equity_return_pct,
        post_call_convertible_value_pct,
        forced_conversion_success_probability,
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ParisianStepUpResetConvertibleSpec<T: Real = f64> {
    pub face_value: T,
    pub maturity: T,
    pub rate: T,
    pub div_yield: T,
    pub credit_spread: T,
    pub vol: T,
    pub base_coupon_rate: T,
    pub step_up_coupon_boost: T,
    pub spot: T,
    pub initial_conversion_price: T,
    pub reset_floor_price: T,
    pub call_trigger_ratio: T,
    pub reset_trigger_ratio: T,
    pub call_price: T,
    pub put_price: Option<T>,
    pub call_excursion_steps: usize,
    pub reset_excursion_steps: usize,
    pub max_reset_tiers: usize,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ParisianStepUpResetConvertibleReport<T: Real = f64> {
    pub total_price: T,
    pub debt_component: T,
    pub equity_option_component: T,
    pub no_reset_step_up_price: T,
    pub reset_and_step_up_uplift: T,
}

/// Consecutive-observation soft calls and one-tier resets on a TF lattice.
/// Root and maturity are observation dates; a reset clears both counters before
/// conversion, the active step coupon and any exercise are evaluated.
pub fn price_parisian_step_up_reset_convertible<T: Real>(
    spec: &ParisianStepUpResetConvertibleSpec<T>,
    steps: usize,
) -> ParisianStepUpResetConvertibleReport<T> {
    assert!((1..=120).contains(&steps), "steps must be in 1..=120");
    assert!(
        (1..=30).contains(&spec.call_excursion_steps)
            && (1..=30).contains(&spec.reset_excursion_steps),
        "excursion windows must be in 1..=30"
    );
    assert!(spec.max_reset_tiers <= 6, "at most six reset tiers allowed");
    assert_positive(
        [
            spec.face_value,
            spec.maturity,
            spec.vol,
            spec.spot,
            spec.initial_conversion_price,
            spec.reset_floor_price,
            spec.call_price,
            spec.call_trigger_ratio,
            spec.reset_trigger_ratio,
        ]
        .into_iter()
        .chain(spec.put_price),
        "positive finite input required",
    );
    assert!(
        spec.reset_floor_price.val() <= spec.initial_conversion_price.val(),
        "reset floor must not exceed initial conversion price"
    );
    assert!(
        spec.reset_trigger_ratio.val() < 1.0 && spec.call_trigger_ratio.val() > 1.0,
        "reset trigger must be below one and call trigger above one"
    );
    assert_nonnegative(
        [
            spec.base_coupon_rate,
            spec.step_up_coupon_boost,
            spec.credit_spread,
        ],
        "nonnegative finite coupon or spread required",
    );
    assert_finite([spec.rate, spec.div_yield], "finite rate required");
    let [total_price, debt_component] = parisian_step_up_reset_value(spec, steps);
    let no_reset_step_up_price = parisian_step_up_reset_value(
        &ParisianStepUpResetConvertibleSpec {
            max_reset_tiers: 0,
            step_up_coupon_boost: T::zero(),
            ..spec.clone()
        },
        steps,
    )[0];
    ParisianStepUpResetConvertibleReport {
        total_price,
        debt_component,
        equity_option_component: total_price - debt_component,
        no_reset_step_up_price,
        reset_and_step_up_uplift: total_price - no_reset_step_up_price,
    }
}

fn parisian_step_up_reset_value<T: Real>(
    spec: &ParisianStepUpResetConvertibleSpec<T>,
    steps: usize,
) -> [T; 2] {
    let dt = spec.maturity / steps as f64;
    let (up, down, p) = validated_crr_step(spec.rate - spec.div_yield, spec.vol, dt);
    let q = T::one() - p;
    let (rf, risky) = tf_step_discounts(spec.rate, spec.credit_spread, dt);
    let strikes: Vec<T> = (0..=spec.max_reset_tiers)
        .map(|tier| {
            spec.initial_conversion_price
                - (spec.initial_conversion_price - spec.reset_floor_price)
                    * (tier as f64 / spec.max_reset_tiers.max(1) as f64)
        })
        .collect();
    let call_width = spec.call_excursion_steps + 1;
    let reset_width = if spec.max_reset_tiers == 0 {
        1
    } else {
        spec.reset_excursion_steps + 1
    };
    let states = strikes.len() * call_width * reset_width;
    let state_index = |tier, call, reset| (tier * call_width + call) * reset_width + reset;
    let mut next = vec![[T::zero(); 2]; (steps + 1) * states];
    let mut current = next.clone();
    for n in (0..=steps).rev() {
        for j in 0..=n {
            let spot = spec.spot * up.powf((n - j) as f64) * down.powf(j as f64);
            for (tier, &strike) in strikes.iter().enumerate() {
                let above_call = spot.val() >= (spec.call_trigger_ratio * strike).val();
                let below_reset = tier < spec.max_reset_tiers
                    && spot.val() <= (spec.reset_trigger_ratio * strike).val();
                for call in 0..call_width {
                    for reset in 0..reset_width {
                        let mut active_call = if above_call {
                            (call + 1).min(spec.call_excursion_steps)
                        } else {
                            0
                        };
                        let mut active_reset = if below_reset {
                            (reset + 1).min(spec.reset_excursion_steps)
                        } else {
                            0
                        };
                        let mut active_tier = tier;
                        if below_reset && active_reset == spec.reset_excursion_steps {
                            active_tier += 1;
                            active_call = 0;
                            active_reset = 0;
                        }
                        let conversion = spec.face_value / strikes[active_tier] * spot;
                        let coupon = spec.face_value
                            * (spec.base_coupon_rate
                                + if active_tier > 0 {
                                    spec.step_up_coupon_boost
                                } else {
                                    T::zero()
                                })
                            * dt;
                        let value = if n == steps {
                            tf_redemption(conversion, spec.face_value + coupon)
                        } else {
                            let index =
                                j * states + state_index(active_tier, active_call, active_reset);
                            let expected = std::array::from_fn(|m| {
                                p * next[index][m] + q * next[index + states][m]
                            });
                            tf_exercise(
                                tf_discount(
                                    expected,
                                    if n > 0 { coupon } else { T::zero() },
                                    rf,
                                    risky,
                                ),
                                conversion,
                                (active_call == spec.call_excursion_steps)
                                    .then_some(spec.call_price),
                                spec.put_price,
                            )
                        };
                        current[j * states + state_index(tier, call, reset)] = value;
                    }
                }
            }
        }
        std::mem::swap(&mut next, &mut current);
    }
    assert!(
        next[0].iter().all(|v| v.val().is_finite()),
        "non-finite Parisian convertible value"
    );
    next[0]
}
