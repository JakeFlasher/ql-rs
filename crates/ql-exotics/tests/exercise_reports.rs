#[macro_use]
mod common;

use common::assert_close;
use ql_ad::{Dual2, Real};
use ql_exotics::*;
use ql_vol::black_scholes_price;

fn longstaff<T: Real>(spot: T, fee: T, vol: T, t1: T, k2: T) -> LongstaffExtendibleOptionReport<T> {
    evaluate_longstaff_extendible_option(&LongstaffExtendibleOptionSpec {
        spot_price_s0: spot,
        initial_strike_k1: T::from_f64(100.),
        extended_strike_k2: k2,
        initial_maturity_t1: t1,
        extended_maturity_t2: T::one(),
        holder_extension_fee_a: fee,
        risk_free_rate_r: T::zero(),
        dividend_yield_q: T::zero(),
        volatility_sigma: vol,
    })
}

#[test]
fn scalar_writer_requires_strictly_out_of_the_money_at_a_deterministic_decision() {
    for call in [true, false] {
        let k2 = if call { 80. } else { 120. };
        for (t1, vol) in [(0., 0.2), (0.5, 0.)] {
            let price =
                |s| WriterExtensibleOptionEngine::price(s, 100., k2, 0., 0., vol, t1, 1., call);
            assert_eq!(price(100.), 0.);
            let s = if call {
                100_f64.next_down()
            } else {
                100_f64.next_up()
            };
            assert_close(
                price(s),
                black_scholes_price(s, k2, vol, 1., 0., 0., call),
                3e-14,
                "strict OTM",
            );
        }
    }
    let long = longstaff(100., 1.5, 0., 0.5, 80.);
    assert_eq!(long.writer_extension_probability, 0.);
    assert_eq!(long.writer_extendible_call_value, 0.);
    assert_eq!(long.holder_extendible_call_value, 18.5);
    let dk = evaluate_dai_kwok_holder_writer_extendible_option(&DaiKwokExtendibleOptionSpec {
        spot_price: 100.,
        initial_strike_k1: 100.,
        extended_strike_k2: 80.,
        extension_fee: 1.5,
        volatility: 0.,
        risk_free_rate: 0.,
    });
    assert_eq!(dk.writer_extendible_call_value, 0.);
    assert_eq!(dk.holder_extendible_call_value, 18.5);
}

#[test]
fn adjacent_expiries_keep_small_writer_premiums_in_both_tails() {
    // Independent high-precision integration on the last shock's scale,
    // conditional on ending the first period below the common strike.
    for (strike, expected) in [
        (70., 1.445_439_223_180_858_8e-84),
        (100., 1.993_017_420_029_302e-15),
        (130., 9.730_906_510_020_12e-53),
    ] {
        let report = evaluate_longstaff_extendible_option(&LongstaffExtendibleOptionSpec {
            spot_price_s0: 100.,
            initial_strike_k1: strike,
            extended_strike_k2: strike,
            initial_maturity_t1: 0.999_999_999_999_99,
            extended_maturity_t2: 1.,
            holder_extension_fee_a: 1.,
            risk_free_rate_r: 0.,
            dividend_yield_q: 0.,
            volatility_sigma: 0.02,
        });
        assert_close(
            report.writer_extension_value_addon / expected,
            1.,
            5e-12,
            "near expiry",
        );
    }
}

#[test]
fn extension_reports_agree_with_the_conditional_black_expectation() {
    let v = longstaff(100., 0., 0.2, 0.5, 100.);
    let later = black_scholes_price(100., 100., 0.2, 1., 0., 0., true);
    assert_close(
        v.holder_extendible_call_value,
        later,
        2e-13,
        "free identical extension",
    );
    let high = longstaff(100., 100., 0.2, 0.5, 100.);
    assert_close(
        high.holder_extendible_call_value,
        high.base_vanilla_call_t1,
        1e-14,
        "fee exceeds all continuation gains",
    );
    let dk = evaluate_dai_kwok_holder_writer_extendible_option(&DaiKwokExtendibleOptionSpec {
        spot_price: 100.,
        initial_strike_k1: 102.,
        extended_strike_k2: 104.,
        extension_fee: 1.5,
        volatility: 0.24,
        risk_free_rate: 0.04,
    });
    // Conditional normal integration at T1, split at K1 and at the exercise boundaries.
    assert_close(
        dk.holder_extendible_call_value,
        8.377_708_888_451_684,
        1e-12,
        "holder",
    );
    assert_close(
        dk.writer_extendible_call_value,
        8.172_161_085_425_945,
        1e-12,
        "writer",
    );
    check_ad_vs_fd!(
        [100., 1.5, 0.24, 0.5, 104.],
        [1e-3, 5e-4, 5e-5, 5e-5, 1e-3],
        |x| longstaff(x[0], x[1], x[2], x[3], x[4]).holder_over_writer_optionality_spread,
        2e-7,
        2e-4,
        "holder minus writer"
    );
}

fn reset<T: Real>(s: T, k: T, t1: T, vol: T) -> CheukVorstShoutResetAnalytics<T> {
    evaluate_cheuk_vorst_haug_strike_reset_shout_call_option(&CheukVorstShoutResetSpec {
        spot_s0: s,
        initial_strike_k0: k,
        reset_monitoring_time_t1: t1,
        maturity_years_t: T::one(),
        risk_free_rate_r: T::from_f64(0.04),
        dividend_yield_q: T::from_f64(0.015),
        volatility_sigma: vol,
    })
}

#[test]
fn downward_reset_includes_the_whole_truncated_spot_moment() {
    // Integrate C(S1,min(S1,K),T-t1) conditional on the reset price.
    for (k, expected) in [
        (102., 11.608_538_481_045_578),
        (500., 7.631_354_373_091_365),
    ] {
        let value = reset(100., k, 0.45, 0.24);
        assert_close(value.strike_reset_call_value, expected, 3e-13, "reset");
        assert_close(
            value.strike_reset_call_value - value.vanilla_black_scholes_call,
            value.strike_reset_feature_premium,
            3e-14,
            "reset premium",
        );
    }
    assert_eq!(reset(100., 110., 1., 0.24).strike_reset_feature_premium, 0.);
    let now = reset(100., 110., 0., 0.24);
    assert_close(
        now.strike_reset_call_value,
        100. * now.unit_spot_atm_continuation_factor,
        1e-13,
        "reset now",
    );
    check_ad_vs_fd!(
        [100., 102., 0.45, 0.24],
        [1e-3, 1e-3, 1e-4, 1e-4],
        |x| reset(x[0], x[1], x[2], x[3]).strike_reset_call_value,
        2e-7,
        3e-5,
        "reset"
    );
}

fn capped<T: Real>(s: T, cap: T, q: T, vol: T) -> BroadieDetempleAmericanCappedCallAnalytics<T> {
    evaluate_broadie_detemple_american_capped_call_option(&BroadieDetempleAmericanCappedCallSpec {
        spot_price_s0: s,
        strike_k: T::from_f64(96.),
        cap_level_l: cap,
        risk_free_rate_r: T::from_f64(0.045),
        dividend_yield_q: q,
        volatility_sigma: vol,
        maturity_years_t: T::one(),
    })
}

#[test]
fn capped_call_separates_first_passage_from_surviving_terminal_payoff() {
    // Independent integration of the first-passage density and, conditional on
    // the terminal spot x, the bridge survival 1-exp(-2 log(L/S)log(L/x)/v).
    for (s, survived, hit) in [
        (100., 0.964_837_432_274_210_7, 10.325_817_897_640_372),
        (117., 0.063_381_266_932_179_1, 21.322_950_718_509_414),
    ] {
        let p = capped(s, 118., 0.025, 0.24);
        assert_close(
            p.no_touch_terminal_spread_value,
            survived,
            5e-14,
            "survival",
        );
        assert_close(p.early_cap_hit_present_value, hit, 3e-13, "first passage");
        assert_close(
            p.american_capped_call_value,
            survived + hit,
            3e-13,
            "low dividend",
        );
    }
    check_ad_vs_fd!(
        [100., 118., 0.025, 0.24],
        [1e-3, 1e-3, 1e-4, 1e-4],
        |x| capped(x[0], x[1], x[2], x[3]).american_capped_call_value,
        2e-6,
        3e-5,
        "automatic cap"
    );
}

#[test]
fn high_dividends_can_make_exercise_before_the_cap_optimal() {
    assert_eq!(
        capped(117., 118., 0.25, 0.24).american_capped_call_value,
        21.
    );
    assert_eq!(capped(100., 118., 0.25, 0.).american_capped_call_value, 4.);
    assert_eq!(
        capped(118., 118., 0.025, 0.24).american_capped_call_value,
        22.
    );
    let p = capped(95., 118., 0.12, 0.24);
    // 16,000-step American tree. Compare with the lower cap-only strategy.
    assert_close(
        p.american_capped_call_value,
        5.978_120_63,
        1e-3,
        "high dividend",
    );
    assert!(
        p.american_capped_call_value
            > p.no_touch_terminal_spread_value + p.early_cap_hit_present_value
    );
    check_ad_vs_fd!(
        [95., 118., 0.12, 0.24],
        [1e-3, 1e-3, 5e-5, 5e-5],
        |x| capped(x[0], x[1], x[2], x[3]).american_capped_call_value,
        2e-5,
        2e-3,
        "voluntary early exercise"
    );
}

#[test]
fn american_put_report_respects_no_carry_and_immediate_exercise() {
    let put = |s, k, r, q| {
        evaluate_carr_jarrow_myneni_early_exercise_premium_decomposition(
            &CarrJarrowMyneniEarlyExerciseSpec {
                spot_price: s,
                strike_price: k,
                risk_free_rate: r,
                dividend_yield: q,
                volatility: 0.22,
                maturity_years: 0.95,
            },
        )
    };
    let zero = put(100., 100., 0., 0.);
    assert_eq!(zero.early_exercise_premium, 0.);
    assert_eq!(zero.initial_exercise_boundary, 0.);
    assert_eq!(put(0.5, 0.9, 0.05, 0.015).american_put_price, 0.4);
    let p = put(94., 98., 0.05, 0.016);
    assert_close(
        p.european_put_price,
        black_scholes_price(94., 98., 0.22, 0.95, 0.05, 0.016, false),
        2e-14,
        "European",
    );
    assert_close(
        p.american_put_price,
        8.861_913_28,
        1e-4,
        "16,000-step American tree",
    );
    assert_close(
        p.american_put_price - p.european_put_price,
        p.early_exercise_premium,
        1e-14,
        "premium",
    );
}

fn compound<T: Real>(s: T, k: T, k2: T, vol: T, t2: T) -> CompoundOptionSpec<T> {
    CompoundOptionSpec {
        mother_type: OptionType::Call,
        daughter_type: OptionType::Call,
        spot: s,
        strike_mother: k,
        strike_daughter: k2,
        rate: T::from_f64(0.07),
        div_yield: T::from_f64(0.02),
        vol,
        expiry_mother: T::from_f64(0.5),
        expiry_daughter: t2,
    }
}

#[test]
fn compound_zero_volatility_retains_daughter_carry_and_discount_sensitivities() {
    type J = Dual2<2>;
    for daughter_type in [OptionType::Call, OptionType::Put] {
        for mother_type in [OptionType::Call, OptionType::Put] {
            let s = J::variable(if daughter_type.is_call() { 100. } else { 90. }, 0);
            let r = J::variable(0.07, 1);
            let spec = CompoundOptionSpec {
                mother_type,
                daughter_type,
                rate: r,
                ..compound(
                    s,
                    J::from_value(4.),
                    J::from_value(100.),
                    J::zero(),
                    J::one(),
                )
            };
            let underlying = ((s * (-0.02_f64).exp() - (-r).exp() * 100.)
                * if daughter_type.is_call() { 1. } else { -1. })
            .max_val(J::zero());
            let expected = ((underlying - (-r * 0.5).exp() * 4.)
                * if mother_type.is_call() { 1. } else { -1. })
            .max_val(J::zero());
            let p = price_compound_option(&spec);
            assert_close(p.val, expected.val, 3e-14, "deterministic");
            assert_close(p.d1[1], expected.d1[1], 5e-14, "rho");
            assert_close(p.d2[0][1], expected.d2[0][1], 1e-14, "spot-rate");
        }
    }
}

#[test]
fn geske_report_uses_the_given_scale_fixing_gap_and_converged_boundary() {
    for (scale, t2, price) in [
        (1., 1., 6.387_183_113_461_042),
        (1e-14, 1., 6.387_183_113_461_042),
        (1., 0.501, 4.537_920_165_387_987),
    ] {
        let spec = compound(100. * scale, 5. * scale, 100. * scale, 0.2, t2);
        let report = evaluate_geske_compound_call_and_put_on_call(&GeskeCompoundOptionSpec {
            spot_price_s0: spec.spot,
            compound_strike_k1: spec.strike_mother,
            underlying_strike_k2: spec.strike_daughter,
            risk_free_rate: spec.rate,
            dividend_yield: spec.div_yield,
            volatility: spec.vol,
            compound_expiry_t1: spec.expiry_mother,
            underlying_expiry_t2: t2,
        });
        assert_close(
            price_compound_option(&spec) / scale,
            price,
            3e-12,
            "call on call",
        );
        assert_close(report.call_on_call_price / scale, price, 3e-12, "Geske");
        assert_close(
            report.temporal_correlation_rho12,
            (0.5 / t2).sqrt(),
            2e-16,
            "correlation",
        );
    }
    let small = evaluate_geske_compound_call_and_put_on_call(&GeskeCompoundOptionSpec {
        spot_price_s0: 100.,
        compound_strike_k1: 1e-6,
        underlying_strike_k2: 100.,
        risk_free_rate: 0.07,
        dividend_yield: 0.02,
        volatility: 0.2,
        compound_expiry_t1: 0.5,
        underlying_expiry_t2: 1.,
    });
    assert!(small.critical_spot_inversion_error < 1e-16, "{small:?}");
    assert!(small.put_on_call_price > 0.);
}

#[test]
fn employee_grant_uses_observed_vesting_and_contract_expiry() {
    for (t, tv, vol) in [(0., 0., 0.3), (0.02, 0., 0.3), (0.02, 0.02, 0.)] {
        let v = evaluate_haug_eso_vesting_barrier_dilution(&HaugEsoVestingBarrierDilutionSpec {
            spot_price_s0: 100.,
            strike_price_k: 100.,
            risk_free_rate_r: 0.,
            dividend_yield_q: 0.,
            volatility_sigma: vol,
            contractual_maturity_t: t,
            vesting_period_tv: tv,
            forfeiture_hazard_lambda_f: 0.1,
            suboptimal_exercise_multiple_m: 1.75,
            grant_to_shares_ratio_gamma: 0.1,
        });
        assert_close(
            v.plain_black_scholes_call,
            black_scholes_price(100., 100., vol, t, 0., 0., true),
            1e-14,
            "contract maturity",
        );
        assert_close(
            v.vesting_survival_probability,
            (-0.1_f64 * tv).exp(),
            1e-16,
            "vesting survival",
        );
        assert!((tv..=t).contains(&v.effective_expected_life_teff));
        assert_close(
            v.forfeiture_adjusted_eso_value,
            1.1 * v.diluted_per_option_grant_cost,
            5e-16,
            "dilution",
        );
    }
}

fn max_call<T: Real>(
    s1: T,
    s2: T,
    k: T,
    q: T,
    rho: T,
    t: T,
) -> BroadieDetempleMultiAssetAmericanMaxOptionReport<T> {
    evaluate_broadie_detemple_multi_asset_american_max_option(
        &BroadieDetempleMultiAssetAmericanMaxOptionConfig {
            spot_asset_1: s1,
            spot_asset_2: s2,
            strike_price: k,
            risk_free_rate: T::from_f64(0.05),
            dividend_yield: q,
            asset_volatility: T::from_f64(0.2),
            asset_correlation: rho,
            maturity_years: t,
        },
    )
}

#[test]
fn american_max_respects_dominance_symmetry_and_margrabe_cash_units() {
    let no_div = max_call(100., 100., 100., 0., 0.3, 1.);
    assert_eq!(no_div.multi_asset_early_exercise_premium, 0.);
    assert_eq!(
        no_div.american_max_call_value,
        no_div.european_max_call_value
    );
    let common = max_call(120., 120., 100., 0.1, 1., 1.);
    let one = price_qd_fp_american(
        &QdAmericanSpec {
            option_type: OptionType::Call,
            spot: 120.,
            strike: 100.,
            rate: 0.05,
            div_yield: 0.1,
            vol: 0.2,
            expiry: 1.,
        },
        QdFpScheme::Accurate,
        QdFpEquation::Auto,
    )
    .unwrap();
    assert_close(
        common.american_max_call_value,
        one.price,
        1e-10,
        "known ordering",
    );
    assert_eq!(common.continuation_corridor_exchange_option_wedge, 0.);
    let expiry = max_call(120., 105., 100., 0.1, 0.3, 0.);
    assert_eq!(expiry.american_max_call_value, 20.);
    let base = max_call(110., 90., 100., 0.1, 0., 1.);
    let swap = max_call(90., 110., 100., 0.1, 0., 1.);
    let scaled = max_call(1.1, 0.9, 1., 0.1, 0., 1.);
    assert_close(
        base.american_max_call_value,
        swap.american_max_call_value,
        1e-11,
        "swap names",
    );
    assert_close(
        base.american_max_call_value,
        100. * scaled.american_max_call_value,
        1e-11,
        "cash homogeneity",
    );
    let exchange = black_scholes_price(90., 110., 0.2 * 2_f64.sqrt(), 1., 0.1, 0.1, true);
    assert_close(
        base.continuation_corridor_exchange_option_wedge,
        exchange,
        1e-13,
        "exchange time value",
    );
}

#[test]
fn american_max_premiums_track_finer_independent_crr_lattices() {
    // European values by normal quadrature conditional on S1. American
    // references by direct two-asset CRR rollback at 192 and 384 steps.
    for (s1, s2, rho, t, euro, coarse, fine) in [
        (
            100.,
            100.,
            0.3,
            1.,
            8.931_814_422_356_391,
            9.625_520_99,
            9.630_011_73,
        ),
        (
            100.,
            100.,
            0.,
            3.,
            11.195_681_033_054_452,
            14.222_146_85,
            14.228_467_18,
        ),
        (
            110.,
            90.,
            0.,
            1.,
            11.543_145_827_635_332,
            12.927_459_02,
            12.924_549_47,
        ),
        (
            140.,
            130.,
            0.3,
            1.,
            39.270_338_187_617_24,
            42.480_058_46,
            42.483_249_75,
        ),
    ] {
        let p = max_call(s1, s2, 100., 0.1, rho, t);
        assert_close(p.european_max_call_value, euro, 2e-12, "Stulz");
        assert_close(p.american_max_call_value, fine, 0.06, "CRR");
        assert_close(fine, coarse, 0.01, "CRR convergence");
        let sum: f64 = p
            .boundary_profile
            .iter()
            .map(|b| b.early_exercise_premium_slice)
            .sum();
        assert_close(
            sum,
            p.multi_asset_early_exercise_premium,
            2e-13,
            "quarterly gains",
        );
        let mut previous = s2.max(100.);
        for point in p.boundary_profile {
            assert!(point.early_exercise_premium_slice >= 0.);
            assert!(point.asset_1_exercise_boundary > s2.max(100.));
            assert!(point.asset_1_exercise_boundary >= previous);
            previous = point.asset_1_exercise_boundary;
        }
    }
}

#[test]
fn american_max_discrete_policy_has_smooth_interior_sensitivities() {
    check_ad_vs_fd!(
        [104., 0.38],
        [5e-4, 2e-5],
        |x| max_call(
            x[0],
            Real::from_f64(99.),
            Real::from_f64(100.),
            Real::from_f64(0.04),
            x[1],
            Real::from_f64(0.95)
        )
        .american_max_call_value,
        1e-6,
        2e-4,
        "maximum premium"
    );
}

#[test]
fn american_max_dominates_a_short_wait_on_the_diagonal() {
    // At 1/32 year the zero-strike European is
    // 2 S exp(-qt) Phi(sigma sqrt((1-rho)t/2)). Subtracting a discounted
    // strike still gives a lower bound when the holder can decline delivery.
    let wait = 1. / 32.;
    for k in [0., 1e-10, 10.] {
        let report = max_call(100., 100., k, 0.1, 0.9, 1.);
        let lower = 100.316_796_232_938_02 - k * (-0.05_f64 * wait).exp();
        assert!(report.american_max_call_value >= lower, "{report:?}");
        for point in report.boundary_profile {
            assert!(point.asset_1_exercise_boundary >= lower + k);
        }
        let sum: f64 = report
            .boundary_profile
            .iter()
            .map(|p| p.early_exercise_premium_slice)
            .sum();
        assert_close(
            sum,
            report.multi_asset_early_exercise_premium,
            1e-12,
            "premium",
        );
    }
    check_ad_vs_fd!(
        [0.1, 0.9],
        [5e-5, 5e-5],
        |x| max_call(
            Real::from_f64(100.),
            Real::from_f64(100.),
            Real::zero(),
            x[0],
            x[1],
            Real::one()
        )
        .american_max_call_value,
        1e-6,
        2e-4,
        "short wait"
    );
}

#[test]
fn american_max_guards_invalid_domain_and_handles_zero_strike_without_nan() {
    let base = BroadieDetempleMultiAssetAmericanMaxOptionConfig {
        spot_asset_1: 100.,
        spot_asset_2: 100.,
        strike_price: 100.,
        risk_free_rate: 0.05,
        dividend_yield: 0.1,
        asset_volatility: 0.2,
        asset_correlation: 0.3,
        maturity_years: 1.,
    };
    let invalids = [
        BroadieDetempleMultiAssetAmericanMaxOptionConfig {
            spot_asset_1: -1.,
            ..base
        },
        BroadieDetempleMultiAssetAmericanMaxOptionConfig {
            spot_asset_2: -1.,
            ..base
        },
        BroadieDetempleMultiAssetAmericanMaxOptionConfig {
            strike_price: -1.,
            ..base
        },
        BroadieDetempleMultiAssetAmericanMaxOptionConfig {
            asset_volatility: -0.1,
            ..base
        },
        BroadieDetempleMultiAssetAmericanMaxOptionConfig {
            asset_correlation: 1.05,
            ..base
        },
        BroadieDetempleMultiAssetAmericanMaxOptionConfig {
            asset_correlation: -1.05,
            ..base
        },
        BroadieDetempleMultiAssetAmericanMaxOptionConfig {
            maturity_years: -0.1,
            ..base
        },
        BroadieDetempleMultiAssetAmericanMaxOptionConfig {
            spot_asset_1: f64::NAN,
            ..base
        },
        BroadieDetempleMultiAssetAmericanMaxOptionConfig {
            risk_free_rate: f64::INFINITY,
            ..base
        },
    ];
    for bad in invalids {
        let r = evaluate_broadie_detemple_multi_asset_american_max_option(&bad);
        assert!(r.european_max_call_value.is_nan());
        assert!(r.multi_asset_early_exercise_premium.is_nan());
        assert!(r.american_max_call_value.is_nan());
        assert!(r.continuation_corridor_exchange_option_wedge.is_nan());
        for pt in r.boundary_profile {
            assert!(pt.remaining_maturity.is_nan());
            assert!(pt.asset_1_exercise_boundary.is_nan());
            assert!(pt.early_exercise_premium_slice.is_nan());
        }
    }

    // Single-asset K = 0 with q > 0: immediate exercise yields leader, boundary = 0.
    let single_k0 = max_call(100., 0., 0., 0.1, 0.3, 1.);
    assert_close(
        single_k0.european_max_call_value,
        100. * (-0.1_f64).exp(),
        1e-13,
        "single-asset K=0 European",
    );
    assert_eq!(single_k0.american_max_call_value, 100.);
    assert_close(
        single_k0.multi_asset_early_exercise_premium,
        100. * (1. - (-0.1_f64).exp()),
        1e-13,
        "single-asset K=0 EEP",
    );
    for pt in single_k0.boundary_profile {
        assert_eq!(pt.asset_1_exercise_boundary, 0.);
    }

    // Two-asset K = 0: matches Stulz European, avoids x / 0 in boundary Newton,
    // and agrees continuously with K -> 0+.
    let two_k0 = max_call(100., 100., 0., 0.1, 0., 1.);
    let two_tiny = max_call(100., 100., 1e-10, 0.1, 0., 1.);
    let stulz_k0 = StulzRainbowEngine::price(
        100.,
        100.,
        0.,
        0.05,
        0.1,
        0.1,
        0.2,
        0.2,
        0.,
        1.,
        RainbowKind::CallOnMax,
    );
    assert_close(two_k0.european_max_call_value, stulz_k0, 1e-12, "Stulz K=0");
    assert!(two_k0.american_max_call_value >= two_k0.european_max_call_value);
    assert_close(
        two_k0.american_max_call_value,
        two_tiny.american_max_call_value,
        1e-7,
        "K->0+ American continuity",
    );
    assert_close(
        two_k0.boundary_profile[3].asset_1_exercise_boundary,
        two_tiny.boundary_profile[3].asset_1_exercise_boundary,
        1e-7,
        "K->0+ boundary continuity",
    );
    for pt in two_k0.boundary_profile {
        assert!(pt.asset_1_exercise_boundary.is_finite());
        assert!(pt.asset_1_exercise_boundary >= 100.);
    }

    // Zero dividend K = 0: no early exercise, infinite boundary.
    let nodiv_k0 = max_call(100., 100., 0., 0., 0., 1.);
    assert_eq!(
        nodiv_k0.american_max_call_value,
        nodiv_k0.european_max_call_value
    );
    assert_eq!(nodiv_k0.multi_asset_early_exercise_premium, 0.);
    for pt in nodiv_k0.boundary_profile {
        assert!(pt.asset_1_exercise_boundary.is_infinite());
    }
}
