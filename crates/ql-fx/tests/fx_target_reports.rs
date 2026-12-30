use ql_ad::{Dual, Real, TapeScope, TapeVar};
use ql_fx::*;

fn close(x: f64, expected: f64, tol: f64) {
    assert!((x - expected).abs() <= tol, "{x:?} vs {expected:?}");
}

fn tarf<T: Real>(spot: T, target: T, n: f64) -> WystupLiptonFxTarfSpec<T> {
    let c = T::from_f64;
    WystupLiptonFxTarfSpec {
        spot_fx_s0: spot,
        tarf_strike_k: c(1.06),
        target_redemption_cap_t_cap: target,
        downside_gearing_leverage_l: c(2.),
        total_fixing_dates_m: c(n),
        domestic_rate_rd: c(0.045),
        foreign_rate_rf: c(0.03),
        fx_volatility_sigma: c(0.10),
        maturity_years_t: c(1.),
    }
}

#[test]
fn first_fixing_pays_a_call_spread_and_the_entire_geared_put() {
    let price = evaluate_wystup_lipton_fx_tarf_target_redemption_cap;
    let c = Dual::<1>::from_value;
    for unit in [1e-12, 1., 1e12] {
        let cap = Dual::<1>::variable(0.1 * unit, 0);
        let spec = WystupLiptonFxTarfSpec {
            tarf_strike_k: c(1.06 * unit),
            ..tarf(c(1.09 * unit), cap, 1.)
        };
        let p = price(&spec);
        let vanilla = |k, call| garman_kohlhagen_price(1.09, k, 0.10, 1., 0.045, 0.03, call);
        let gain = vanilla(1.06, true) - vanilla(1.16, true);
        let loss = 2. * vanilla(1.06, false);
        close(p.expected_active_fixing_count.val, 1., 0.);
        close(
            p.capped_cumulative_expected_gain.val / unit,
            gain * 0.045_f64.exp(),
            2e-15,
        );
        close(p.discounted_capped_upside_leg_pv.val / unit, gain, 2e-15);
        close(p.discounted_geared_downside_leg_pv.val / unit, loss, 2e-15);
        close(
            p.target_cap_giveup_option_value.val / unit,
            vanilla(1.16, true),
            2e-15,
        );
        close(
            p.client_tarf_net_present_value.val / unit,
            gain - loss,
            2e-15,
        );
        let d2 = ((1.09_f64 / 1.16).ln() + 0.015 - 0.005) / 0.10;
        close(
            p.client_tarf_net_present_value.d[0],
            (-0.045_f64).exp() * ql_math::norm_cdf(d2),
            2e-14,
        );
    }
    let tiny = price(&tarf(c(1.09), c(1e-20), 1.));
    let d2 = ((1.09_f64 / 1.06).ln() + 0.01) / 0.1;
    close(
        tiny.capped_cumulative_expected_gain.val / 1e-20,
        ql_math::norm_cdf(d2),
        2e-15,
    );
}

#[test]
fn deterministic_target_is_credited_before_stopping_later_losses() {
    let price = evaluate_wystup_lipton_fx_tarf_target_redemption_cap;
    let mut p = WystupLiptonFxTarfSpec {
        tarf_strike_k: 1.,
        fx_volatility_sigma: 0.,
        domestic_rate_rd: 0.03,
        foreign_rate_rf: 0.03 + 0.25_f64.ln().abs(),
        ..tarf(2.5, 0.25, 2.)
    };
    // First reset at 1.25 exactly fills the target. The next is only 0.625.
    let r = price(&p);
    assert_eq!(r.expected_active_fixing_count, 1.);
    assert_eq!(r.discounted_geared_downside_leg_pv, 0.);
    close(
        r.client_tarf_net_present_value,
        0.25 * (-0.015_f64).exp(),
        2e-16,
    );
    p.maturity_years_t = 0.;
    p.spot_fx_s0 = 1.125;
    p.total_fixing_dates_m = 4.;
    let r = price(&p);
    assert_eq!(r.expected_active_fixing_count, 2.);
    assert_eq!(r.uncapped_cumulative_expected_gain, 0.50);
    assert_eq!(r.client_tarf_net_present_value, 0.25);
    p.spot_fx_s0 = 0.75;
    p.downside_gearing_leverage_l = 0.;
    assert_eq!(price(&p).client_tarf_net_present_value, 0.);
    let r = price(&tarf(1.09, 0., 12.));
    assert_eq!(r.client_tarf_net_present_value, 0.);
    assert_eq!(r.expected_active_fixing_count, 0.);
    assert!(r.uncapped_cumulative_expected_gain > 0.);
}

#[test]
fn two_date_stop_matches_conditional_second_fixing_cashflows() {
    // Split the first standard normal at S1 = K and K+target. Integrate
    // the second call spread with residual cap and geared put on S1 < K+target.
    let p = evaluate_wystup_lipton_fx_tarf_target_redemption_cap(&tarf(1.09, 0.25, 2.));
    close(p.expected_active_fixing_count, 1.9942856979718058, 2e-8);
    close(p.capped_cumulative_expected_gain, 0.1058548888408484, 2e-5);
    close(p.discounted_capped_upside_leg_pv, 0.10235213959872712, 2e-5);
    close(
        p.discounted_geared_downside_leg_pv,
        0.07510989034075818,
        2e-8,
    );
    let uncapped = [0.5, 1.]
        .map(|t| garman_kohlhagen_price(1.09, 1.06, 0.1, t, 0.045, 0.03, true))
        .iter()
        .sum::<f64>();
    close(
        p.target_cap_giveup_option_value + p.discounted_capped_upside_leg_pv,
        uncapped,
        2e-15,
    );
}

fn prdc<T: Real>(spot: T, target: T) -> PiterbargPrdcBermudanSpec<T> {
    let c = T::from_f64;
    PiterbargPrdcBermudanSpec {
        notional_n: c(1000.),
        spot_fx_s0: spot,
        foreign_coupon_gearing_gf: c(0.1),
        domestic_funding_deduction_gd: c(0.06),
        domestic_rate_rd: c(0.015),
        foreign_rate_rf: c(0.045),
        fx_volatility_sigma_fx: c(0.14),
        domestic_rate_vol_sigma_d: c(0.012),
        domestic_fx_correlation_rho: c(0.45),
        target_redemption_cap_c_target: target,
        maturity_years_t: c(4.),
    }
}

#[test]
fn prdc_target_is_cash_and_terminal_survival_follows_the_last_coupon() {
    let price = evaluate_piterbarg_fx_power_reverse_dual_currency_prdc_bermudan_redemption;
    let mut spec = PiterbargPrdcBermudanSpec {
        fx_volatility_sigma_fx: 0.,
        domestic_rate_vol_sigma_d: 0.,
        domestic_rate_rd: 0.,
        foreign_rate_rf: 0.,
        ..prdc(100., 0.01)
    };
    for (cap, pv, survival) in [
        (0., 0., 0.),
        (0.01, 10., 0.),
        (0.16, 160., 0.),
        (0.17, 160., 1.),
    ] {
        spec.target_redemption_cap_c_target = cap;
        let p = price(&spec);
        close(p.unredeemed_prdc_strip_pv, 160., 1e-13);
        close(p.tarn_capped_prdc_present_value, pv, 1e-13);
        assert_eq!(p.terminal_survival_probability, survival);
    }
    spec.domestic_rate_rd = 0.07;
    spec.foreign_rate_rf = 0.07;
    spec.maturity_years_t = 2.;
    spec.target_redemption_cap_c_target = 0.03;
    close(
        price(&spec).tarn_capped_prdc_present_value,
        20. * (-0.035_f64).exp() + 10. * (-0.07_f64).exp(),
        2e-14,
    );
    spec.maturity_years_t = 0.;
    assert_eq!(price(&spec).tarn_capped_prdc_present_value, 0.);
    spec = prdc(105., 0.12);
    spec.foreign_coupon_gearing_gf = 0.;
    assert_eq!(price(&spec).unredeemed_prdc_strip_pv, 0.);
    assert_eq!(price(&spec).terminal_survival_probability, 1.);
}

#[test]
fn prdc_reset_marginals_keep_the_forward_and_integrate_the_rate_shock() {
    let price = evaluate_piterbarg_fx_power_reverse_dual_currency_prdc_bermudan_redemption;
    let strip = |rho: f64, k: f64| {
        (1..=4)
            .map(|i| {
                let t = i as f64;
                let variance = 0.14 * 0.14 + rho * 0.14 * 0.012 * t + (0.012 * t).powi(2) / 3.;
                1000. * garman_kohlhagen_price(0.105, k, variance.sqrt(), t, 0.015, 0.045, true)
            })
            .sum::<f64>()
    };
    let mut spec = prdc(105., 0.12);
    let p = price(&spec);
    close(p.unredeemed_prdc_strip_pv, strip(0.45, 0.06), 1e-12);
    close(
        p.fx_ir_correlation_convexity_wedge,
        strip(0.45, 0.06) - strip(0., 0.06),
        1e-12,
    );
    spec.domestic_funding_deduction_gd = 0.;
    spec.target_redemption_cap_c_target = 99.;
    let p = price(&spec);
    let prepaid = (1..=4)
        .map(|i| 105. * (-0.045 * i as f64).exp())
        .sum::<f64>();
    close(p.unredeemed_prdc_strip_pv, prepaid, 2e-12);
    close(p.tarn_capped_prdc_present_value, prepaid, 2e-12);
    assert_eq!(p.fx_ir_correlation_convexity_wedge, 0.);
}

#[test]
fn stochastic_redemption_prices_match_independent_path_integration() {
    // 2^23 Sobol paths. Each forward-normalized log spot increment uses
    // variance V(t_i)-V(t_{i-1}). Track remaining cash on every path.
    let p = evaluate_piterbarg_fx_power_reverse_dual_currency_prdc_bermudan_redemption(&prdc(
        105., 0.12,
    ));
    close(p.tarn_capped_prdc_present_value, 101.10186, 0.02);
    close(p.terminal_survival_probability, 0.38492, 0.002);
    let p = evaluate_wystup_lipton_fx_tarf_target_redemption_cap(&tarf(1.09, 0.25, 12.));
    close(p.client_tarf_net_present_value, -0.13561, 5e-4);
    close(p.expected_active_fixing_count, 7.98244, 0.015);
}

#[test]
fn target_risk_tracks_smooth_bumps_in_spot_and_cap() {
    let price = |s: f64, c: f64| {
        let (s, c) = (Dual::<2>::variable(s, 0), Dual::variable(c, 1));
        evaluate_wystup_lipton_fx_tarf_target_redemption_cap(&tarf(s, c, 3.))
            .client_tarf_net_present_value
    };
    let p = price(1.09, 0.25);
    let h = 1e-6;
    for (i, (ds, dc)) in [(h, 0.), (0., h)].into_iter().enumerate() {
        let fd = (price(1.09 + ds, 0.25 + dc).val - price(1.09 - ds, 0.25 - dc).val) / (2. * h);
        close(p.d[i], fd, 1e-7);
    }
    let guard = TapeScope::guard();
    let (spot, cap) = TapeScope::with_active(|t| (t.input(1.09), t.input(0.25)));
    let r = evaluate_wystup_lipton_fx_tarf_target_redemption_cap(&tarf(spot, cap, 3.));
    let tape = guard.stop().unwrap();
    let gradient = tape.gradient_from(r.client_tarf_net_present_value);
    close(gradient.gradient(spot), p.d[0], 1e-11);
    close(gradient.gradient(cap), p.d[1], 1e-11);
}

#[test]
fn invalid_counts_and_nonfinite_lanes_do_not_create_trades() {
    for n in [0., 1.5, 1e20] {
        let p = evaluate_wystup_lipton_fx_tarf_target_redemption_cap(&tarf(1.09, 0.25, n));
        assert!(p.client_tarf_net_present_value.is_nan());
    }
    let mut s = Dual::<1>::variable(105., 0);
    s.d[0] = f64::NAN;
    let p = evaluate_piterbarg_fx_power_reverse_dual_currency_prdc_bermudan_redemption(&prdc(
        s,
        Dual::from_value(0.12),
    ));
    assert!(p.unredeemed_prdc_strip_pv.val.is_nan());
    let _scope = TapeScope::guard();
    let spec = tarf(
        TapeScope::with_active(|t| t.input(1.09)),
        TapeVar::from_f64(-0.1),
        4.,
    );
    let before = TapeScope::with_active(|t| t.len());
    let p = evaluate_wystup_lipton_fx_tarf_target_redemption_cap(&spec);
    assert!(p.client_tarf_net_present_value.val().is_nan());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
}

#[test]
fn reflected_put_reverses_carry_and_cannot_revive_a_touched_call() {
    let price = |s, rd, rf, v, u| {
        evaluate_carr_chou_put_call_symmetry_static_barrier_replication(
            &CarrChouSymmetryBarrierReplicationSpec {
                spot_fx_s0: s,
                strike_k: 1.10,
                down_barrier_h: 1.02,
                domestic_rate_rd: rd,
                foreign_rate_rf: rf,
                call_strike_volatility_sigma_k: v,
                reflected_put_volatility_sigma_star: u,
                maturity_years_t: 1.,
            },
        )
    };
    for rd in [-0.01, 0.034, 0.09] {
        let p = price(1.12, rd, 0.028, 0.115, 0.115);
        let image = garman_kohlhagen_price(1.02 * 1.02 / 1.12, 1.10, 0.115, 1., rd, 0.028, true);
        let power = 2. * (rd - 0.028) / 0.115_f64.powi(2) - 1.;
        close(
            p.static_replicated_down_and_out_call,
            p.primary_vanilla_call_value - (1.02_f64 / 1.12).powf(power) * image,
            2e-15,
        );
    }
    assert_eq!(
        price(1.02, 0.10, 0., 0., 0.).static_replicated_down_and_out_call,
        0.
    );
    assert_eq!(
        price(1.02, 0.1, 0., 0.10, 0.08).static_replicated_down_and_out_call,
        0.
    );
    let p = price(1.12, 0., 0.1, 0.01, 0.01);
    assert!((0.0..=p.primary_vanilla_call_value).contains(&p.static_replicated_down_and_out_call));
    let smile = price(1.02001, 0., 0., 0.10, 0.17);
    assert!(smile.static_replicated_down_and_out_call >= 0.);
}

#[test]
fn no_touch_distinguishes_a_small_carry_from_a_barrier_hit() {
    let price = |rd| {
        evaluate_wystup_clark_fx_double_no_touch_vanna_volga(&WystupClarkFxDoubleNoTouchSpec {
            spot_fx: 1.,
            lower_barrier_l: 0.9,
            upper_barrier_u: 1. + f64::EPSILON,
            domestic_rate: rd,
            foreign_rate: 0.,
            atm_vol: 0.,
            risk_reversal_25d: 0.,
            butterfly_25d: 0.,
            overhedge_survival_weight: 0.,
            maturity_years: 1.,
        })
    };
    assert_eq!(price(1.5e-16).tv_survival_probability, 1.);
    assert_eq!(price(2.5e-16).tv_survival_probability, 0.);
}

#[test]
fn the_single_fixing_giveup_retains_a_remote_upper_strike() {
    let p = evaluate_wystup_lipton_fx_tarf_target_redemption_cap(&WystupLiptonFxTarfSpec {
        tarf_strike_k: 1.,
        domestic_rate_rd: 0.,
        foreign_rate_rf: 0.,
        ..tarf(1., 1.5, 1.)
    });
    let upper = garman_kohlhagen_price(1., 2.5, 0.10, 1., 0., 0., true);
    assert!(upper > 0.);
    close(p.target_cap_giveup_option_value / upper, 1., 1e-12);
}

#[test]
fn tiny_positive_variance_resolves_a_target_on_the_deterministic_path() {
    // At a target equal to the deterministic first or second cumulative
    // gain, the leading perturbation is a centered normal. Half of paths
    // need one more coupon even if the shock is below one cash ULP.
    for (spot, n) in [(1.25, 1.), (1.125, 2.)] {
        let p = evaluate_wystup_lipton_fx_tarf_target_redemption_cap(&WystupLiptonFxTarfSpec {
            tarf_strike_k: 1.,
            domestic_rate_rd: 0.,
            foreign_rate_rf: 0.,
            fx_volatility_sigma: 1e-18,
            ..tarf(spot, 0.25, 4.)
        });
        close(p.expected_active_fixing_count, n + 0.5, 1e-6);
        close(p.capped_cumulative_expected_gain, 0.25, 1e-15);
    }
}
