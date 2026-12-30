use ql_ad::{Dual, Real, TapeScope};
use ql_fx::*;
use ql_math::{norm_cdf, norm_pdf};

fn close(value: f64, expected: f64, tol: f64) {
    assert!((value - expected).abs() <= tol, "{value} != {expected}");
}

fn prdc<T: Real>(
    spot: T,
    t: f64,
    fx_vol: f64,
    ir_vol: f64,
) -> PiterbargPrdcHybridSmileCouponAnalytics<T> {
    let c = T::from_f64;
    evaluate_piterbarg_prdc_fx_ir_hybrid_coupon_valuation(&PiterbargPrdcHybridSmileCouponSpec {
        spot_fx_s0: spot,
        domestic_rate_rd: c(0.008),
        foreign_rate_rf: c(0.044),
        foreign_coupon_gearing_gf: c(0.12),
        domestic_coupon_strike_gd: c(0.08),
        fx_spot_volatility_sigma_s: c(fx_vol),
        rate_diff_volatility_sigma_ir: c(ir_vol),
        fx_ir_correlation_rho: c(0.35),
        maturity_years_t: c(t),
    })
}

#[test]
fn prdc_coupon_is_in_domestic_rate_units() {
    let p = prdc(Dual::<1>::variable(104., 0), 10., 0.115, 0.012);
    let scale = 0.12 / 100.;
    let k = 0.08 / scale;
    let vol = p.hybrid_effective_fx_volatility.val;
    let price = scale * garman_kohlhagen_price(104., k, vol, 10., 0.008, 0.044, true);
    let delta = scale * garman_kohlhagen_spot_delta(104., k, vol, 10., 0.008, 0.044, true);
    close(p.discounted_prdc_coupon_pv.val, price, 2e-15);
    close(p.discounted_prdc_coupon_pv.d[0], delta, 1e-16);
    let d2 = ((104. / k).ln() + (0.008 - 0.044 - vol * vol * 0.5) * 10.) / (vol * 10f64.sqrt());
    close(
        p.cancelable_prdc_net_value.val,
        price * (1. - 0.5 * norm_cdf(d2)),
        2e-15,
    );
    for t in [0., 1.] {
        let expected =
            (0.12 * 1.04 * (-0.044_f64 * t).exp() - 0.08 * (-0.008_f64 * t).exp()).max(0.);
        close(
            prdc(104., t, 0., 0.).discounted_prdc_coupon_pv,
            expected,
            1e-15,
        );
    }
}

fn clark<T: Real>(
    spot: T,
    lower: f64,
    upper: f64,
    vol: f64,
    t: f64,
    bf: f64,
) -> WystupClarkFxDoubleNoTouchReport<T> {
    let c = T::from_f64;
    evaluate_wystup_clark_fx_double_no_touch_vanna_volga(&WystupClarkFxDoubleNoTouchSpec {
        spot_fx: spot,
        lower_barrier_l: c(lower),
        upper_barrier_u: c(upper),
        domestic_rate: c(0.04),
        foreign_rate: c(0.025),
        atm_vol: c(vol),
        risk_reversal_25d: c(0.),
        butterfly_25d: c(bf),
        overhedge_survival_weight: c(0.65),
        maturity_years: c(t),
    })
}

fn lipton(
    spot: f64,
    lower: f64,
    upper: f64,
    vol: f64,
    bf: f64,
) -> LiptonCastagnaFxDoubleNoTouchVannaVolgaAnalytics<f64> {
    evaluate_lipton_castagna_fx_double_no_touch_vanna_volga(
        &LiptonCastagnaFxDoubleNoTouchVannaVolgaSpec {
            spot_fx_s0: spot,
            lower_barrier_l: lower,
            upper_barrier_u: upper,
            domestic_rate_rd: 0.04,
            foreign_rate_rf: 0.025,
            atm_volatility_sigma: vol,
            risk_reversal_25d_rr: 0.,
            butterfly_25d_bf: bf,
        },
    )
}

#[test]
fn dnt_uses_full_drift_tilted_cash_series_and_preserves_small_tails() {
    // Altay, Gerhold and Hirhager, equations (1)-(7), sum through mode 299.
    let (s, l, u, v) = (1.092, 1.03, 1.15, 0.088);
    let expected = 0.255_514_377_172_494_8;
    let c = clark(s, l, u, v, 0.5, 0.);
    let p = lipton(s, l, u, v, 0.);
    close(c.tv_double_no_touch_pv, expected, 2e-14);
    close(p.theoretical_flat_vol_dnt_value, expected, 2e-14);
    close(c.smile_adjusted_dnt_pv, expected, 2e-14);
    close(p.vanna_volga_dnt_fair_value, expected, 2e-14);
    close(
        c.tv_survival_probability,
        expected * (0.04f64 * 0.5).exp(),
        2e-14,
    );
    let h = 1e-6;
    let bump = |x| clark(x, l, u, v, 0.5, 0.).tv_double_no_touch_pv;
    let gradient = TapeScope::value_and_gradient(&[s], |x| {
        clark(x[0], l, u, v, 0.5, 0.).tv_double_no_touch_pv
    });
    close(gradient.1[0], (bump(s + h) - bump(s - h)) / (2. * h), 2e-8);
    let low = clark(1., 0.99, 1.01, 0.2, 0.5, 0.);
    assert!(low.smile_adjusted_dnt_pv > 0. && low.smile_adjusted_dnt_pv < 1e-90);
    let high = clark(1., 0.8, 1.2, 0.1, 7. / 365., 0.);
    assert!(high.smile_adjusted_dot_pv > 0. && high.smile_adjusted_dot_pv < 1e-25);
}

#[test]
fn dnt_smile_cash_is_bounded_and_cannot_revive_a_touch() {
    let df = (-0.04_f64 * 0.5).exp();
    for spot in [0.94, 0.95, 1., 1.05, 1.06] {
        let p = lipton(spot, 0.95, 1.05, 0.2, 0.0045);
        let c = clark(spot, 0.95, 1.05, 0.2, 0.5, 0.0045);
        for (flat, adj, dnt, dot) in [
            (
                p.theoretical_flat_vol_dnt_value,
                p.vanna_volga_smile_adjustment,
                p.vanna_volga_dnt_fair_value,
                p.implied_double_one_touch_value,
            ),
            (
                c.tv_double_no_touch_pv,
                c.vanna_volga_overhedge_adjustment,
                c.smile_adjusted_dnt_pv,
                c.smile_adjusted_dot_pv,
            ),
        ] {
            assert!((0. ..=df).contains(&dnt) && (0. ..=df).contains(&dot));
            close(flat + adj, dnt, 1e-15);
            close(dnt + dot, df, 1e-15);
            if spot != 1. {
                assert_eq!(dnt, 0.);
            }
        }
    }
    assert_eq!(
        clark(1., 0.9, 1.1, 0., 0.5, 0.0045).smile_adjusted_dnt_pv,
        df
    );
    assert_eq!(
        clark(1., 0.9, 1.005, 0., 0.5, 0.0045).smile_adjusted_dnt_pv,
        0.
    );
    assert_eq!(
        clark(1., 0.9, 1.1, 0.2, 0., 0.0045).smile_adjusted_dnt_pv,
        1.
    );
}

fn spec<T: Real>(spot: T) -> WystupFxFaderRangeAccrualSpec<T> {
    let c = T::from_f64;
    WystupFxFaderRangeAccrualSpec {
        spot_fx_s0: spot,
        strike_fx_k: c(1.07),
        accrual_corridor_lower_l: c(1.03),
        accrual_corridor_upper_u: c(1.16),
        domestic_rate_rd: c(0.036),
        foreign_rate_rf: c(0.024),
        volatility_sigma: c(0.11),
        maturity_years_t: c(1.),
    }
}

fn two<T: Real>(s: WystupFxFaderRangeAccrualSpec<T>) -> WystupFxFaderOptionAnalytics<T> {
    evaluate_wystup_fx_corridor_fader_option_and_forward(&WystupFxFaderOptionSpec {
        spot_fx_s0: s.spot_fx_s0,
        strike_k: s.strike_fx_k,
        corridor_lower_bound_l: s.accrual_corridor_lower_l,
        corridor_upper_bound_u: s.accrual_corridor_upper_u,
        domestic_rate_rd: s.domestic_rate_rd,
        foreign_rate_rf: s.foreign_rate_rf,
        fx_volatility_sigma: s.volatility_sigma,
        maturity_years_t: s.maturity_years_t,
    })
}

// Condition on S at each fixing. Integrate the remaining vanilla value over the
// corridor under the domestic measure, splitting the terminal payoff at strike.
fn integrate(s: WystupFxFaderRangeAccrualSpec, fixings: &[f64]) -> f64 {
    let (spot, k, l, u) = (
        s.spot_fx_s0,
        s.strike_fx_k,
        s.accrual_corridor_lower_l,
        s.accrual_corridor_upper_u,
    );
    let (rd, rf, v, t) = (
        s.domestic_rate_rd,
        s.foreign_rate_rf,
        s.volatility_sigma,
        s.maturity_years_t,
    );
    let mut total = 0.;
    for f in fixings {
        let tm = t * f;
        let drift = (rd - rf - v * v / 2.) * tm;
        let sd = v * tm.sqrt();
        let lower = if *f == 1. { l.max(k) } else { l };
        if lower >= u {
            continue;
        }
        let a = ((lower / spot).ln() - drift) / sd;
        let b = ((u / spot).ln() - drift) / sd;
        let dz = (b - a) / 32768.;
        let mut sum = 0.;
        for i in 0..32768 {
            let z = a + (i as f64 + 0.5) * dz;
            let at_fixing = spot * (drift + sd * z).exp();
            sum += norm_pdf(z) * garman_kohlhagen_price(at_fixing, k, v, t - tm, rd, rf, true);
        }
        total += (-rd * tm).exp() * sum * dz;
    }
    total / (fixings.len() as f64)
}

#[test]
fn faders_use_joint_exercise_and_corridor_events_on_each_schedule() {
    for s in [
        spec(1.09),
        WystupFxFaderRangeAccrualSpec {
            strike_fx_k: 1.2,
            ..spec(1.09)
        },
        WystupFxFaderRangeAccrualSpec {
            strike_fx_k: 0.9,
            ..spec(1.09)
        },
        WystupFxFaderRangeAccrualSpec {
            strike_fx_k: 1.,
            accrual_corridor_lower_l: 0.995,
            accrual_corridor_upper_u: 1.005,
            maturity_years_t: 7. / 365.,
            ..spec(1.)
        },
    ] {
        let a = two(s);
        let b = evaluate_wystup_fx_fader_range_accrual(&s);
        close(
            a.fade_in_corridor_call_value,
            integrate(s, &[0.5, 1.]),
            3e-11,
        );
        close(
            b.fade_in_call_value,
            integrate(s, &[0.25, 0.5, 0.75]),
            3e-11,
        );
        close(
            a.fade_in_corridor_call_value + a.fade_out_corridor_call_value,
            b.garman_kohlhagen_vanilla_call,
            1e-14,
        );
        close(b.fade_in_plus_fade_out_parity_residual, 0., 1e-14);
    }
    let h = 1e-5;
    let delta = two(spec(Dual::<1>::variable(1.09, 0)))
        .fade_in_corridor_call_value
        .d[0];
    close(
        delta,
        (integrate(spec(1.09 + h), &[0.5, 1.]) - integrate(spec(1.09 - h), &[0.5, 1.])) / (2. * h),
        2e-8,
    );
}

#[test]
fn deterministic_faders_use_strict_occupancy_and_terminal_carry() {
    let s = WystupFxFaderRangeAccrualSpec {
        volatility_sigma: 0.,
        accrual_corridor_upper_u: 1.10,
        ..spec(1.09)
    };
    let a = two(s);
    let b = evaluate_wystup_fx_fader_range_accrual(&s);
    close(a.expected_corridor_accrual_fraction, 0.5, 1e-15);
    close(
        a.fade_in_corridor_call_value,
        0.5 * a.vanilla_garman_kohlhagen_call,
        1e-15,
    );
    close(b.expected_corridor_accrual_fraction, 1., 1e-15);
    close(
        b.range_accrual_forward_pv,
        b.garman_kohlhagen_vanilla_call,
        1e-15,
    );
    for spot in [s.accrual_corridor_lower_l, s.accrual_corridor_upper_u] {
        let at_expiry = WystupFxFaderRangeAccrualSpec {
            spot_fx_s0: spot,
            maturity_years_t: 0.,
            ..s
        };
        assert_eq!(two(at_expiry).expected_corridor_accrual_fraction, 0.);
        assert_eq!(
            evaluate_wystup_fx_fader_range_accrual(&at_expiry).expected_corridor_accrual_fraction,
            0.
        );
    }
}

#[test]
fn fx_forward_vol_uses_actual_variance_interval() {
    let fva = |t1, t2, v1, v2| {
        evaluate_clark_fx_forward_volatility_agreement(&ClarkFxForwardVolAgreementSpec {
            spot_fx: 1.,
            domestic_rate_rd: 0.,
            foreign_rate_rf: 0.,
            front_expiry_t1: t1,
            back_expiry_t2: t2,
            atm_vol_t1: v1,
            atm_vol_t2: v2,
            smile_convexity_adj_bps: 0.,
        })
    };
    let week = 7. / 365.;
    for t in [0., week] {
        let p = fva(t, t + week, 0.1, 0.1);
        close(p.forward_atm_implied_vol, 0.1, 1e-15);
        close(
            p.forward_start_atm_straddle_pct,
            2. * (norm_cdf(0.05 * week.sqrt()) - norm_cdf(-0.05 * week.sqrt())),
            1e-15,
        );
    }
    let coincident = fva(week, week, 0.1, 0.1);
    assert_eq!(coincident.forward_atm_implied_vol, 0.1);
    assert_eq!(coincident.forward_start_atm_straddle_pct, 0.);
    let crossed = fva(week, 2. * week, 0.3, 0.1);
    assert!(crossed.calendar_variance_margin < 0.);
    assert_eq!(crossed.forward_atm_implied_vol, 0.);
    assert!(fva(week, week, 0.1, 0.2).forward_atm_implied_vol.is_nan());
    let flat = fva(0.5, 2., 0.2, 0.1);
    assert_eq!(flat.forward_atm_implied_vol, 0.);
    assert_eq!(flat.forward_start_atm_straddle_pct, 0.);
    let tiny = fva(1., 2., 0.3, 0.212_132_034_355_964_26);
    close(
        tiny.forward_atm_implied_vol,
        2.198_854_611_698_650_7e-9,
        1e-23,
    );
    close(
        tiny.forward_start_atm_straddle_pct,
        tiny.forward_atm_implied_vol * (2. / std::f64::consts::PI).sqrt(),
        1e-23,
    );
}

fn one_year_quanto<T: Real>(
    s: &ReinerWystupQuantoFxSpec<T>,
) -> ReinerHaugQuantoEquityCallAnalytics<T> {
    evaluate_reiner_haug_foreign_equity_domestic_strike_and_quanto_call(
        &ReinerHaugQuantoEquityCallSpec {
            foreign_equity_spot_s0: s.foreign_asset_spot_s0,
            fx_spot_e0: s.fixed_quanto_exchange_rate_q_fx,
            foreign_strike_k_for: s.strike_price_k,
            domestic_rate_rd: s.domestic_rate_rd,
            foreign_rate_rf: s.foreign_rate_rf,
            equity_dividend_yield_q: s.foreign_dividend_yield_q,
            equity_volatility_sigma_s: s.asset_volatility_sigma_s,
            fx_volatility_sigma_e: s.fx_volatility_sigma_x,
            equity_fx_correlation_rho: s.asset_fx_correlation_rho_sx,
        },
    )
}

#[test]
fn quanto_domestic_units_expiry_and_offsetting_risk() {
    for (spot, k, fx, rd, rf, q, vol, fx_vol, rho) in [
        (40_000., 40_000., 0.0065, 0.03, 0.005, 0.015, 0.2, 0.1, 0.4),
        (100., 102., 1.1, 0.045, 0.025, 0.015, 0.22, 0.12, -0.35),
        (100., 100., 1., 0., 0., 0., 0.2, 0.2, -1.),
        (100., 100., 1., 0., 0., 0., 0.2, 0.2, -0.99999),
        (100., 100., 1., 0., 0., 0., 0.2, 0., 0.5),
        (100., 100., 1., 0., 0., 0., 0., 0., 0.5),
    ] {
        for t in [0., 7. / 365., 1.] {
            let spec = ReinerWystupQuantoFxSpec {
                foreign_asset_spot_s0: spot,
                strike_price_k: k,
                fixed_quanto_exchange_rate_q_fx: fx,
                domestic_rate_rd: rd,
                foreign_rate_rf: rf,
                foreign_dividend_yield_q: q,
                asset_volatility_sigma_s: vol,
                fx_volatility_sigma_x: fx_vol,
                asset_fx_correlation_rho_sx: rho,
                maturity_years_t: t,
            };
            let p = evaluate_reiner_wystup_quanto_fx_correlation_convexity(&spec);
            let adj = -rho * vol * fx_vol;
            let expected =
                fx * garman_kohlhagen_price(spot, k, vol, t, rd, rd - rf + q - adj, true);
            close(p.quanto_call_domestic_value, expected, 1e-12);
            close(p.quanto_covariance_drift_rate_bps, adj * 10_000., 1e-12);
            if t == 1. {
                let other = one_year_quanto(&spec);
                close(other.fixed_fx_quanto_call_present_value, expected, 1e-12);
                let sigma = ((vol - fx_vol).powi(2) + 2. * vol * fx_vol * (1. + rho)).sqrt();
                close(other.composite_domestic_volatility, sigma, 1e-14);
                close(
                    other.domestic_strike_composite_call_value,
                    fx * garman_kohlhagen_price(spot, k, sigma, t, rd, q, true),
                    1e-12,
                );
            }
        }
    }
}

#[test]
fn quanto_and_composite_have_opposite_correlation_risk() {
    let c = Dual::<2>::from_value;
    let active = Dual::<2>::variable;
    let spec = ReinerWystupQuantoFxSpec {
        foreign_asset_spot_s0: c(100.),
        strike_price_k: c(100.),
        fixed_quanto_exchange_rate_q_fx: active(0.0065, 0),
        domestic_rate_rd: c(0.),
        foreign_rate_rf: c(0.),
        foreign_dividend_yield_q: c(0.),
        asset_volatility_sigma_s: c(0.2),
        fx_volatility_sigma_x: c(0.1),
        asset_fx_correlation_rho_sx: active(0.4, 1),
        maturity_years_t: c(1.),
    };
    let p = evaluate_reiner_wystup_quanto_fx_correlation_convexity(&spec);
    let h = one_year_quanto(&spec);
    let f = 100. * (-0.008_f64).exp();
    let expected = -0.0065 * 0.02 * f * norm_cdf(-0.008 / 0.2 + 0.1);
    for qt in [
        p.quanto_call_domestic_value,
        h.fixed_fx_quanto_call_present_value,
    ] {
        close(qt.d[0], qt.val / 0.0065, 1e-13);
        close(qt.d[1], expected, 1e-15);
    }
    let sigma = 0.066_f64.sqrt();
    close(
        h.domestic_strike_composite_call_value.d[1],
        0.65 * norm_pdf(0.5 * sigma) * 0.02 / sigma,
        1e-15,
    );
    let zero = one_year_quanto(&ReinerWystupQuantoFxSpec {
        asset_volatility_sigma_s: active(0., 1),
        fx_volatility_sigma_x: c(0.),
        asset_fx_correlation_rho_sx: c(0.4),
        ..spec
    });
    for call in [
        zero.fixed_fx_quanto_call_present_value,
        zero.domestic_strike_composite_call_value,
    ] {
        close(call.d[1], 0.65 * norm_pdf(0.), 1e-15);
    }
}

#[test]
fn american_fx_uses_the_solved_boundary_and_immediate_exercise() {
    // Solve Barone-Adesi & Whaley (19) by bisection and use (20).
    let c = Dual::<2>::from_value;
    let active = Dual::<2>::variable;
    let price = |s, rd, rf, t| {
        evaluate_garman_kohlhagen_biger_hull_fx_early_exercise_premium(&GarmanKohlhagenBawFxSpec {
            spot_fx_s0: active(s, 0),
            strike_k: c(1.08),
            domestic_rate_rd: active(rd, 1),
            foreign_rate_rf: c(rf),
            fx_volatility_sigma: c(0.12),
            maturity_years_t: c(t),
        })
    };
    for (r, q, mark, delta, rho) in [
        (
            0.032,
            14.160443343053881,
            0.051308970210826664,
            0.5297917137006137,
            0.3452466596049282,
        ),
        (
            0.,
            16.87119687976322,
            0.04191303364424756,
            0.5081619290428494,
            0.24937917492354117,
        ),
    ] {
        let p = price(1.10, r, 0.055, 1.);
        close(p.baw_quadratic_exponent_q2.val, q, 5e-14);
        close(p.american_fx_call_value.val, mark, 2e-15);
        close(p.american_fx_call_value.d[0], delta, 5e-14);
        close(p.american_fx_call_value.d[1], rho, 5e-14);
        close(
            p.american_early_exercise_premium.val,
            mark - p.european_garman_kohlhagen_call.val,
            2e-15,
        );
    }
    for t in [0., 1.] {
        let p = price(1.38, 0.032, 0.055, t);
        close(p.american_fx_call_value.val, 0.3, 1e-15);
        assert_eq!(p.american_fx_call_value.d, [1., 0.]);
        assert_eq!(
            price(1.10, 0.032, 0., t)
                .american_early_exercise_premium
                .val,
            0.
        );
    }
}

#[test]
fn smile_strangle_matches_the_forward_delta_wings() {
    let c = Dual::<2>::from_value;
    let active = Dual::<2>::variable;
    for rd in [-0.015, 0.03, 0.045] {
        let price = |rr| {
            evaluate_wystup_clark_fx_smile_strangle_market_convention(
                &WystupClarkFxSmileStrangleSpec {
                    spot_fx_s0: c(1.10),
                    domestic_rate_rd: active(rd, 0),
                    foreign_rate_rf: c(0.03),
                    atm_volatility_sigma_atm: c(0.095),
                    risk_reversal_25d_rr: active(rr, 1),
                    butterfly_25d_bf: c(0.0035),
                    expiry_years_t: c(1.),
                },
            )
        };
        let flat = price(0.);
        close(flat.smile_vs_market_strangle_premium_wedge.val, 0., 2e-15);
        let p = price(-0.015);
        for (k, sign) in [(p.call_25d_strike_kc, 1.), (p.put_25d_strike_kp, -1.)] {
            let d1 = ((1.10 / k.val).ln() + rd - 0.03) / 0.0985 + 0.0985 * 0.5;
            close(norm_cdf(d1 * sign), 0.25, 2e-15);
        }
        // Independent log-strike interpolation through the DNS and own-delta strikes.
        let v = p.smile_adjusted_strangle_present_value;
        close(v.val, 0.03118503914948534, 2e-15);
        close(
            p.smile_vs_market_strangle_premium_wedge.val,
            -0.00024868200884483514,
            2e-15,
        );
        close(v.d[0], 0., 5e-15);
        close(v.d[1], 0.036888747152486884, 5e-14);
    }
}

#[test]
fn geometric_static_replication_keeps_reflected_strike_units() {
    // With no carry, subtract the call on the reflected spot.
    let expected = garman_kohlhagen_price(1.12, 1.10, 0.115, 1., 0.034, 0.034, true)
        - (1.12 / 1.02)
            * garman_kohlhagen_price(1.02 * 1.02 / 1.12, 1.10, 0.115, 1., 0.034, 0.034, true);
    for unit in [1e-190, 1., 1e190] {
        let p = evaluate_carr_chou_put_call_symmetry_static_barrier_replication(
            &CarrChouSymmetryBarrierReplicationSpec {
                spot_fx_s0: 1.12 * unit,
                strike_k: 1.10 * unit,
                down_barrier_h: 1.02 * unit,
                domestic_rate_rd: 0.034,
                foreign_rate_rf: 0.034,
                call_strike_volatility_sigma_k: 0.115,
                reflected_put_volatility_sigma_star: 0.115,
                maturity_years_t: 1.,
            },
        );
        close(
            p.reflected_put_strike_k_star / unit,
            1.02 * 1.02 / 1.10,
            1e-15,
        );
        close(
            p.static_replicated_down_and_out_call / unit,
            expected,
            1e-15,
        );
    }
}

#[test]
fn three_factor_coupon_prices_the_supplied_rate_and_horizon() {
    let coupon = |unit: f64, cf, cd, sigma, t| {
        evaluate_wystup_prdc_three_factor_coupon(&WystupPrdcThreeFactorCouponSpec {
            initial_spot_fx_s0: 100. * unit,
            current_spot_fx_st: 104. * unit,
            foreign_coupon_rate_cf: cf,
            domestic_strike_coupon_cd: cd,
            domestic_rate_rd: 0.008,
            foreign_rate_rf: 0.044,
            spot_fx_vol_sigma_s: sigma,
            dom_rate_vol_sigma_rd: 0.012,
            for_rate_vol_sigma_rf: 0.,
            corr_fx_dom_rho_sd: 0.35,
            corr_fx_for_rho_sf: 0.,
            maturity_years_t: t,
        })
    };
    for unit in [1e-190, 1., 1e190] {
        for t in [0., 1. / 365., 10.] {
            let p = coupon(unit, 1.2e-6, 0.8e-6, 0.115, t);
            let ref_p = prdc(104., t, 0.115, 0.012);
            close(p.prdc_fx_strike_k / unit, 100. * (0.08 / 0.12), 3e-14);
            close(p.prdc_fx_leverage_notional * unit, 1.2e-8, 3e-24);
            close(
                p.three_factor_hybrid_fx_vol,
                ref_p.hybrid_effective_fx_volatility,
                2e-16,
            );
            close(
                p.prdc_coupon_present_value,
                ref_p.discounted_prdc_coupon_pv * 1e-5,
                1e-20,
            );
            let asset = coupon(unit, 0.1, 0., 0., t);
            close(
                asset.prdc_coupon_present_value,
                0.104 * (-0.044 * t).exp(),
                2e-16,
            );
            assert_eq!(coupon(unit, 0., 0.08, 0.1, t).prdc_coupon_present_value, 0.);
        }
    }
}

#[test]
fn capped_prdc_keeps_the_exact_cap_and_its_digital_sensitivity() {
    let c = Dual::<1>::from_value;
    let price = |spot, cap, vol, t| {
        evaluate_wystup_fx_prdc_coupon_convexity(&WystupFxPrdcCallableCapSpec {
            spot_fx_s0: c(spot),
            initial_fx_s_init: c(100.),
            foreign_coupon_cf: c(0.05),
            domestic_deduction_cd: c(0.05),
            cap_rate_k_cap: Dual::variable(cap, 0),
            domestic_rate_rd: c(0.),
            foreign_rate_rf: c(0.),
            fx_vol_sigma_s: c(vol),
            dom_rate_vol_sigma_d: c(0.01),
            fx_dom_corr_rho_sd: c(0.),
            coupon_horizon_t: c(t),
        })
    };
    let vol = 0.16;
    for cap in [0., 1e-190, 1e-6, 0.01] {
        let p = price(100., cap, vol, 1.);
        let capped = p.capped_prdc_coupon_pv;
        let digital = norm_cdf(-((cap / 0.05).ln_1p() / vol + vol * 0.5));
        close(capped.d[0], digital, 2e-14);
        if cap > 0. && cap < 1e-18 {
            close(capped.val / cap, digital, 1e-15);
        }
        close(
            capped.val + p.embedded_issuer_cap_pv.val,
            p.uncapped_prdc_coupon_pv.val,
            3e-17,
        );
        assert!(capped.val >= 0. && capped.val <= cap);
        for (sigma, t) in [(0., 1.), (vol, 0.)] {
            close(
                price(150., cap, sigma, t).capped_prdc_coupon_pv.val,
                cap,
                1e-15 * cap,
            );
        }
    }
}

#[test]
fn digital_overhedge_converges_to_the_full_strike_derivative() {
    let quote = |unit: f64, h, t| {
        evaluate_wystup_fx_digital_call_spread_skew_overhedge(&WystupFxDigitalSkewOverhedgeSpec {
            spot_fx_s0: unit,
            digital_strike_k: unit,
            domestic_rate_rd: 0.01,
            foreign_rate_rf: 0.01,
            atm_or_strike_vol_sigma_k: 0.2,
            smile_slope_dsigma_dk: -0.4 / unit,
            call_spread_half_width_dk: h * unit,
            expiry_years_t: t,
        })
    };
    for unit in [1e-190, 1., 1e190] {
        for t in [0., 1. / 365., 1.] {
            let d2 = -0.1_f64 * f64::sqrt(t);
            let df = (-0.01 * t).exp();
            let expected = df * (norm_cdf(d2) + 0.4 * t.sqrt() * norm_pdf(d2));
            for h in [0., 1e-24, 1e-12] {
                let p = quote(unit, h, t);
                close(p.flat_smile_digital_call_price, df * norm_cdf(d2), 2e-15);
                close(p.skew_adjusted_digital_call_price, expected, 2e-15);
                close(p.call_spread_replicated_digital_price, expected, 2e-15);
                if h > 0. {
                    close(
                        p.call_spread_overhedge_notional_gearing * unit * h,
                        0.5,
                        2e-16,
                    );
                }
            }
        }
        let call = |k| garman_kohlhagen_price(1., k, 0.2 - 0.4 * (k - 1.), 1., 0.01, 0.01, true);
        let expected = (call(0.98) - call(1.02)) / 0.04;
        close(
            quote(unit, 0.02, 1.).call_spread_replicated_digital_price,
            expected,
            2e-14,
        );
    }
}

#[test]
fn range_note_has_a_flat_benchmark_and_preserves_narrow_occupancy() {
    let quote = |l, u, vol, skew, years| {
        evaluate_wystup_fx_corridor_accrual_range_note(&WystupFxCorridorAccrualRangeNoteSpec {
            notional_coupon_max: 0.08,
            spot_fx_s0: 1.,
            lower_corridor_barrier_l: l,
            upper_corridor_barrier_u: u,
            domestic_rate_rd: 0.,
            foreign_rate_rf: 0.,
            atm_volatility_sigma: vol,
            log_moneyness_skew_slope_xi: skew,
            maturity_years_t: years,
        })
    };
    let (a, b) = (0.96, 1.1);
    let mut flat = 0.;
    let mut smile = 0.;
    let mut density = 0.;
    for f in [0.25_f64, 0.5, 0.75, 1.] {
        let dig = |k: f64, skew: f64| {
            let sd = (0.15 + skew * k.ln()) * f.sqrt();
            let z = -k.ln() / sd - 0.5 * sd;
            norm_cdf(z) - norm_pdf(z) * skew * f.sqrt()
        };
        flat += (dig(a, 0.) - dig(b, 0.)) / 4.;
        smile += (dig(a, -0.1) - dig(b, -0.1)) / 4.;
        let sd = 0.15 * f.sqrt();
        density += norm_pdf(0.5 * sd) / sd / 4.;
    }
    let report = quote(a, b, 0.15, -0.1, 1.);
    close(report.black_scholes_corridor_accrual_fraction, flat, 2e-15);
    close(
        report.smile_adjusted_corridor_accrual_fraction,
        smile,
        2e-15,
    );
    close(
        report.digital_skew_overhedge_pv_adjustment,
        0.08 * (smile - flat),
        2e-16,
    );
    let h = f64::EPSILON;
    let narrow = quote(1., 1. + h, 0.15, 0., 1.);
    close(
        narrow.black_scholes_corridor_accrual_fraction / h,
        density,
        5e-15,
    );
    for (v, t) in [(0., 1.), (0.2, 0.)] {
        assert_eq!(quote(a, b, v, 0., t).black_scholes_range_note_pv, 0.08);
        assert_eq!(quote(1., b, v, 0., t).black_scholes_range_note_pv, 0.);
        assert_eq!(quote(a, 1., v, 0., t).black_scholes_range_note_pv, 0.);
    }
}

#[test]
fn narrow_overhedge_preserves_unrounded_strike_offsets_in_vega() {
    // At vanishing volatility the rescaled spread is a pair of Bachelier calls.
    let v = 1e-20;
    let h = 0.018;
    let p =
        evaluate_wystup_fx_digital_call_spread_skew_overhedge(&WystupFxDigitalSkewOverhedgeSpec {
            spot_fx_s0: 1.,
            digital_strike_k: 1.,
            domestic_rate_rd: 0.,
            foreign_rate_rf: 0.,
            atm_or_strike_vol_sigma_k: v,
            smile_slope_dsigma_dk: -1.,
            call_spread_half_width_dk: h * v,
            expiry_years_t: 1.,
        });
    let call = |x: f64| x * norm_cdf(x / (1. + x)) + (1. + x) * norm_pdf(x / (1. + x));
    close(
        p.call_spread_replicated_digital_price,
        (call(h) - call(-h)) / (2. * h),
        3e-15,
    );
}

fn window<T: Real>(spot: T) -> WystupFxWindowKikoBarrierSpec<T> {
    let c = T::from_f64;
    WystupFxWindowKikoBarrierSpec {
        spot_fx_s0: spot,
        strike_fx_k: c(1.),
        lower_knock_in_barrier_l: c(0.9),
        upper_knock_out_barrier_u: c(1.1),
        window_start_years_t1: c(0.3),
        window_end_years_t2: c(0.7),
        maturity_years_t: c(1.),
        domestic_rate_rd: c(0.04),
        foreign_rate_rf: c(0.02),
        volatility_sigma: c(0.15),
        upper_ko_rebate_r: c(0.01),
    }
}

#[test]
fn kiko_monitoring_starts_at_window_open_and_ends_at_close() {
    let price = |s, l, u, rd, rf| {
        evaluate_wystup_fx_window_kiko_barrier(&WystupFxWindowKikoBarrierSpec {
            lower_knock_in_barrier_l: l,
            upper_knock_out_barrier_u: u,
            domestic_rate_rd: rd,
            foreign_rate_rf: rf,
            volatility_sigma: 0.,
            ..window(s)
        })
    };
    // The path starts below KI, moves into the corridor by the open
    // and only touches the upper wall after monitoring has ended.
    let live = price(0.89, 0.9, 1.05, 0.22, 0.);
    assert!(live.garman_kohlhagen_vanilla_call > 0.);
    assert_eq!(live.double_barrier_survival_probability, 1.);
    assert_eq!(live.window_kiko_call_value, 0.);
    // The KI is active at window open. The later upper hit still kills
    // the call, paying a cash rebate at that first crossing.
    let hit = price(0.80, 0.9, 1., 0.35, 0.);
    assert_eq!(hit.window_knock_in_probability, 1.);
    assert_eq!(hit.window_knock_out_probability, 1.);
    close(hit.window_kiko_call_value, 0.008, 2e-16);
    let at_open = price(1.1, 0.9, 1.1, 0.04, 0.04);
    close(
        at_open.window_kiko_call_value,
        0.01 * (-0.04_f64 * 0.3).exp(),
        2e-16,
    );
    let active = price(0.9, 0.9, 1.1, 0.04, 0.04);
    assert_eq!(active.window_knock_in_probability, 1.);
    assert_eq!(active.double_barrier_survival_probability, 0.);
    assert_eq!(
        active.window_kiko_call_value,
        active.garman_kohlhagen_vanilla_call
    );
}

#[test]
fn kiko_window_matches_reflected_marginals_and_joint_exercise() {
    // Integrate the Gaussian first-passage current for the rebate and
    // the double-wall image series over the conditional starting level.
    for (s, r, ko, ki, neither, rebate, pv) in [
        (
            1.,
            0.04,
            0.42697619875061316,
            0.3550093862516048,
            0.22914780468206175,
            0.004202090133013445,
            0.007430307627866169,
        ),
        (
            1.3,
            0.04,
            0.9955423716213463,
            0.0029335698472640137,
            0.003221106552123647,
            0.009836288577733667,
            0.009846224024641472,
        ),
        (
            0.85,
            0.04,
            0.043944060151903046,
            0.9062997891486269,
            0.05925581356702853,
            0.0004302018085817528,
            0.005503287251158488,
        ),
        (
            1.,
            -0.01,
            0.3317502625254122,
            0.4529866236095956,
            0.2265996340094046,
            0.003330861560181504,
            0.0059700425225137285,
        ),
    ] {
        let p = evaluate_wystup_fx_window_kiko_barrier(&WystupFxWindowKikoBarrierSpec {
            domestic_rate_rd: r,
            ..window(s)
        });
        close(p.window_knock_out_probability, ko, 2e-12);
        close(p.window_knock_in_probability, ki, 2e-12);
        close(p.double_barrier_survival_probability, neither, 2e-12);
        close(p.knock_out_rebate_present_value, rebate, 3e-14);
        close(p.window_kiko_call_value, pv, 2e-13);
    }
}

#[test]
fn kiko_terminal_window_and_single_observation_preserve_the_call_condition() {
    for (start, end, r, val) in [
        (0., 0.4, 0.04, 0.007641763830499675),
        (0.3, 1., 0.04, 0.006217999473497119),
        (0.5, 0.5, 0.04, 0.0025923496891515204),
    ] {
        let p = evaluate_wystup_fx_window_kiko_barrier(&WystupFxWindowKikoBarrierSpec {
            window_start_years_t1: start,
            window_end_years_t2: end,
            domestic_rate_rd: r,
            ..window(1.)
        });
        close(p.window_kiko_call_value, val, 2e-13);
    }
    for start in [0., 0.3, 1.] {
        let p = evaluate_wystup_fx_window_kiko_barrier(&WystupFxWindowKikoBarrierSpec {
            window_start_years_t1: start,
            window_end_years_t2: 1.,
            strike_fx_k: 1.1,
            ..window(1.)
        });
        assert_eq!(p.window_kiko_call_value, p.knock_out_rebate_present_value);
    }
}

#[test]
fn kiko_window_risks_include_both_moving_dates_and_walls() {
    let c = Dual::<5>::from_value;
    let a = Dual::<5>::variable;
    let p = evaluate_wystup_fx_window_kiko_barrier(&WystupFxWindowKikoBarrierSpec {
        spot_fx_s0: a(1.085, 0),
        strike_fx_k: c(1.08),
        lower_knock_in_barrier_l: a(1.02, 1),
        upper_knock_out_barrier_u: a(1.155, 2),
        window_start_years_t1: a(0.15, 3),
        window_end_years_t2: a(0.75, 4),
        maturity_years_t: c(1.),
        domestic_rate_rd: c(0.045),
        foreign_rate_rf: c(0.030),
        volatility_sigma: c(0.095),
        upper_ko_rebate_r: c(0.008),
    });
    let x = p.window_kiko_call_value;
    close(x.val, 0.006957709106080227, 2e-13);
    for (d, e) in x.d.into_iter().zip([
        -0.004602980644153228,
        0.0993900144407132,
        -0.010072716597599982,
        -0.002493559505775157,
        -0.004010673969843947,
    ]) {
        close(d, e, 2e-9);
    }
}
#[test]
fn kiko_keeps_observation_time_and_strike_gaps_of_one_ulp() {
    // At zero log drift and the lower wall, reflection gives the
    // opening atom 1/2 plus the angular probability in the window.
    for end in [0.5_f64, 0.5_f64.next_up(), 0.6, 1.] {
        let p = evaluate_wystup_fx_window_kiko_barrier(&WystupFxWindowKikoBarrierSpec {
            lower_knock_in_barrier_l: 1.,
            volatility_sigma: 0.125,
            domestic_rate_rd: 1. / 128.,
            foreign_rate_rf: 0.,
            window_start_years_t1: 0.5,
            window_end_years_t2: end,
            ..window(1.)
        });
        close(
            p.window_knock_in_probability,
            0.5 + ((end - 0.5) / 0.5).sqrt().atan() / std::f64::consts::PI,
            3e-15,
        );
    }
    // 99-digit reflection integrals. The call dies at U and starts
    // paying just one ulp below U, giving a premium cubic in the gap.
    for (a, expected) in [
        (0., 1.048526454872076e-47),
        (0.3, 1.1300246774826397e-47),
        (0.9, 4.212991387154777e-49),
    ] {
        let p = evaluate_wystup_fx_window_kiko_barrier(&WystupFxWindowKikoBarrierSpec {
            window_start_years_t1: a,
            window_end_years_t2: 1.,
            strike_fx_k: 1.1_f64.next_down(),
            domestic_rate_rd: 0.,
            foreign_rate_rf: 0.,
            volatility_sigma: 0.2,
            upper_ko_rebate_r: 0.,
            ..window(1.)
        });
        close(p.window_kiko_call_value / expected, 1., 2e-10);
    }
}

#[test]
fn kiko_invalid_window_leaves_the_callers_tape_untouched() {
    let _guard = TapeScope::guard();
    let x = TapeScope::with_active(|t| t.input(1.));
    let before = x * x;
    let mut p = window(x);
    p.window_end_years_t2 = p.window_start_years_t1 * 0.5;
    let mark = TapeScope::with_active(|t| t.len());
    let report = evaluate_wystup_fx_window_kiko_barrier(&p);
    assert!(report.window_kiko_call_value.val().is_nan());
    assert_eq!(TapeScope::with_active(|t| t.len()), mark);
    assert_eq!(TapeScope::gradient_from(before).gradient(x), 2.);
}

fn flat_fader<T: Real>(spot: T, sigma: f64) -> WystupFxFaderRangeAccrualSpec<T> {
    WystupFxFaderRangeAccrualSpec {
        spot_fx_s0: spot,
        strike_fx_k: T::one(),
        accrual_corridor_lower_l: T::one(),
        accrual_corridor_upper_u: T::from_f64(1.1),
        domestic_rate_rd: T::zero(),
        foreign_rate_rf: T::zero(),
        volatility_sigma: T::from_f64(sigma),
        maturity_years_t: T::one(),
    }
}
#[test]
fn faders_retain_atm_time_value_and_strict_occupancy_with_tiny_carry() {
    // At vanishing width the joint positive-part normal moment
    // divided by the vanilla is (1 + sqrt(t_i/T))/2 at each fixing.
    let phi = norm_pdf(0.);
    let sig = 1e-20;
    let p = flat_fader(1., sig);
    let r = evaluate_wystup_fx_fader_range_accrual(&p);
    let two_dates = two(p);
    let avg = (0.5 + 0.5_f64.sqrt() + 0.75_f64.sqrt()) / 3.;
    close(r.fade_in_call_value / (sig * phi), 0.5 * (1. + avg), 3e-14);
    close(r.fade_out_call_value / (sig * phi), 0.5 * (1. - avg), 3e-14);
    close(r.range_accrual_forward_pv / (sig * phi), avg, 3e-14);
    close(
        two_dates.fade_in_corridor_call_value / (sig * phi),
        0.75 + 0.25 * 0.5_f64.sqrt(),
        3e-14,
    );
    for rate in [-sig, sig] {
        let r = evaluate_wystup_fx_fader_range_accrual(&WystupFxFaderRangeAccrualSpec {
            domestic_rate_rd: rate,
            volatility_sigma: 0.,
            ..p
        });
        if rate > 0. {
            assert_eq!(r.expected_corridor_accrual_fraction, 1.);
            close(r.range_accrual_forward_pv / rate, 1., 2e-15);
        } else {
            assert_eq!(r.expected_corridor_accrual_fraction, 0.);
            assert_eq!(r.range_accrual_forward_pv, 0.);
        }
    }
}

#[test]
fn faders_resolve_an_adjacent_corridor_pair_and_signed_cash() {
    // 99-digit joint probabilities from the correlation derivative
    // of the bivariate normal, with separate cash and asset measures.
    let p = WystupFxFaderRangeAccrualSpec {
        accrual_corridor_upper_u: 1_f64.next_up(),
        ..flat_fader(1., 0.2)
    };
    let r = evaluate_wystup_fx_fader_range_accrual(&p);
    let q = two(p);
    for (x, e) in [
        (r.expected_corridor_accrual_fraction, 6.730184297197649e-16),
        (r.fade_in_call_value, 3.88657815459859e-17),
        (r.range_accrual_forward_pv, 7.472005566719507e-32),
        (q.expected_corridor_accrual_fraction, 5.327590694659385e-16),
        (q.fade_in_corridor_call_value, 1.7610952017025073e-17),
    ] {
        close(x / e, 1., 1e-13);
    }
    let s = Dual::<1>::variable(1., 0);
    let r = evaluate_wystup_fx_fader_range_accrual(&WystupFxFaderRangeAccrualSpec {
        accrual_corridor_upper_u: Dual::from_value(1_f64.next_up()),
        ..flat_fader(s, 0.2)
    });
    // At zero carry z = sd / 2, so the log-spot derivative of log φ(z) is +1/2.
    close(
        r.expected_corridor_accrual_fraction.d[0] / r.expected_corridor_accrual_fraction.val,
        0.5,
        2e-13,
    );
}

#[test]
fn fader_and_window_observations_use_the_vanilla_rounded_forward() {
    let r = 0.03_f64;
    let strike = r.exp();
    let sigma = 1e-20;
    let f = WystupFxFaderRangeAccrualSpec {
        strike_fx_k: strike,
        domestic_rate_rd: r,
        accrual_corridor_lower_l: 0.8,
        ..flat_fader(1., sigma)
    };
    let p = evaluate_wystup_fx_fader_range_accrual(&f);
    close(p.fade_in_call_value / (norm_pdf(0.) * sigma), 1., 2e-14);
    assert_eq!(p.fade_out_call_value, 0.);
    for a in [0., 0.3, 1.] {
        let k = evaluate_wystup_fx_window_kiko_barrier(&WystupFxWindowKikoBarrierSpec {
            upper_knock_out_barrier_u: strike,
            window_start_years_t1: a,
            window_end_years_t2: 1.,
            volatility_sigma: sigma,
            domestic_rate_rd: r,
            foreign_rate_rf: 0.,
            ..window(1.)
        });
        close(k.window_knock_out_probability, 0.5, 1e-14);
        close(k.double_barrier_survival_probability, 0.5, 1e-14);
    }
}
