#[macro_use]
mod common;

use common::assert_close;
use ql_ad::{Dual, Real, TapeScope};
use ql_exotics::*;
use ql_vol::{black_scholes_price, black76_undiscounted};

fn rainbow<T: Real>(v: T, w: T, rho: T, t: T) -> StulzTwoAssetRainbowOptionReport<T> {
    let c = T::from_f64;
    evaluate_stulz_two_asset_rainbow_option(&StulzTwoAssetRainbowOptionSpec {
        spot_asset_1_s1: c(100.),
        spot_asset_2_s2: c(100.),
        strike_price_k: c(100.),
        vol_asset_1_sigma1: v,
        vol_asset_2_sigma2: w,
        correlation_rho: rho,
        dividend_yield_1_q1: c(0.),
        dividend_yield_2_q2: c(0.),
        risk_free_rate_r: c(0.),
        maturity_years_t: t,
    })
}

#[test]
fn stulz_report_matches_ordering_and_exchange_limits() {
    for (v, w, rho, t) in [
        (0.2, 0.2, 1., 1.),
        (0.2, 0.2, -1., 1.),
        (0.2, 0.2, 0.5, 7. / 365.),
        (0.15, 0.01, 0.5, 1.),
        (0., 0.2, 0.5, 1.),
        (0.2, 0.2, 0., 0.),
    ] {
        let r = rainbow(v, w, rho, t);
        let sum = black76_undiscounted(100., 100., v, t, true)
            + black76_undiscounted(100., 100., w, t, true);
        let exchange = black76_undiscounted(
            100.,
            100.,
            ((v - w) * (v - w) + 2. * v * w * (1. - rho)).sqrt(),
            t,
            true,
        );
        assert_close(
            r.margrabe_exchange_option_value,
            exchange,
            1e-13,
            "exchange",
        );
        assert_close(
            r.call_on_min_value + r.call_on_max_value,
            sum,
            1e-13,
            "min/max parity",
        );
        assert_close(
            r.put_on_min_value + r.put_on_max_value,
            sum,
            1e-13,
            "put parity at zero carry",
        );
        let cap = black76_undiscounted(100., 100., v.min(w), t, true);
        assert!(r.call_on_min_value >= -1e-13 && r.call_on_min_value <= cap + 1e-13);
        use RainbowKind::*;
        for (kind, actual) in [
            (CallOnMin, r.call_on_min_value),
            (CallOnMax, r.call_on_max_value),
            (PutOnMin, r.put_on_min_value),
            (PutOnMax, r.put_on_max_value),
        ] {
            let expected =
                StulzRainbowEngine::price(100., 100., 100., 0., 0., 0., v, w, rho, t, kind);
            assert_close(actual, expected, 1e-13, "Stulz engine parity");
        }
    }
    check_ad_vs_fd!(
        [0.15, 0.01, 0.5, 1.],
        [2e-5, 2e-6, 1e-4, 1e-4],
        |p| rainbow(p[0], p[1], p[2], p[3]).call_on_min_value,
        2e-7,
        1e-2,
        "Stulz projected correlation"
    );
}

#[test]
fn simple_chooser_respects_immediate_terminal_and_short_decisions() {
    for (vol, t, tc) in [
        (0.2, 1., 0.),
        (0.2, 1., 1.),
        (0.2, 7. / 365., 0.005),
        (0., 1., 0.5),
        (0.2, 0., 0.),
    ] {
        let p = evaluate_rubinstein_simple_chooser_option(&RubinsteinChooserOptionSpec {
            spot_price: 100.,
            strike_price: 100.,
            risk_free_rate: 0.,
            dividend_yield: 0.,
            volatility: vol,
            choice_date_tc: tc,
            final_maturity_t: t,
        });
        let call = black76_undiscounted(100., 100., vol, t, true);
        let put_tc = black76_undiscounted(100., 100., vol, tc, false);
        assert_close(
            p.rubinstein_chooser_price,
            call + put_tc,
            1e-14,
            "chooser parity",
        );
        assert_close(
            p.decision_flexibility_premium,
            put_tc,
            1e-14,
            "choice premium",
        );
        assert_close(p.straddle_upper_bound, 2. * call, 1e-14, "straddle bound");
    }
    let c = Dual::<1>::from_value;
    let tc = Dual::variable(0.4, 0);
    let p = evaluate_rubinstein_simple_chooser_option(&RubinsteinChooserOptionSpec {
        spot_price: c(100.),
        strike_price: c(100.),
        risk_free_rate: c(0.05),
        dividend_yield: c(0.02),
        volatility: c(0.24),
        choice_date_tc: tc,
        final_maturity_t: c(1.),
    });
    let vanilla = black_scholes_price(100., 100., 0.24, 1., 0.05, 0.02, true);
    let choice = |x| price_simple_chooser(100., 100., 0.05, 0.02, 0.24, 1., x);
    assert_close(
        p.rubinstein_chooser_price.val,
        choice(0.4),
        1e-13,
        "chooser engine",
    );
    assert_close(
        p.choice_date_effective_put_tc.val,
        choice(0.4) - vanilla,
        1e-13,
        "choice decomposition",
    );
    let h = 1e-5;
    assert_close(
        p.rubinstein_chooser_price.d[0],
        (choice(0.4 + h) - choice(0.4 - h)) / (2. * h),
        2e-8,
        "time sensitivity",
    );
}

fn spread<T: Real>(spot: T, rho: T) -> SpreadOptionScalarSpec<T> {
    let c = T::from_f64;
    SpreadOptionScalarSpec {
        option_type: OptionType::Call,
        spot1: spot,
        spot2: c(100.),
        strike: c(10.),
        rate: c(0.),
        div_yield1: c(0.),
        div_yield2: c(0.),
        vol1: c(0.2),
        vol2: c(0.2),
        correlation: rho,
        expiry: c(1.),
    }
}

fn basket<T: Real>(s: SpreadOptionScalarSpec<T>) -> T {
    DengLiZhouSpreadBasketEngine::price_spread(
        s.spot1,
        s.spot2,
        s.strike,
        s.rate,
        s.div_yield1,
        s.div_yield2,
        s.vol1,
        s.vol2,
        s.correlation,
        s.expiry,
        s.option_type.is_call(),
    )
}

#[test]
fn spreads_reduce_to_a_single_option_at_rank_loss() {
    let spec = spread(110., 1.);
    let bs = |spot| black76_undiscounted(spot, spot, 0.2, 1., true);
    for side in [OptionType::Call, OptionType::Put] {
        let s = SpreadOptionScalarSpec {
            option_type: side,
            ..spec
        };
        assert_close(basket(s), bs(10.), 1e-10, "common shock");
        assert_eq!(
            basket(SpreadOptionScalarSpec {
                spot1: 100.,
                strike: 0.,
                ..s
            }),
            0.
        );
        let fixed = SpreadOptionScalarSpec {
            vol1: 0.,
            correlation: 0.5,
            ..s
        };
        assert_close(basket(fixed), bs(100.), 1e-13, "first leg fixed");
        let expired = SpreadOptionScalarSpec { expiry: 0., ..s };
        assert_eq!(basket(expired), 0.);
    }
}

#[test]
fn pearson_and_basket_resolve_the_concentrated_exercise_region() {
    let s = spread(110., -0.99);
    // Independent midpoint quadrature of the conditional call on [-10,10],
    // with 131072 panels, cross-checked by ql_vol::TwoAssetLaw.
    let expected = 16.603_711_684_612_52;
    let p = PearsonSpreadEngine::default().price_scalar(&s).unwrap();
    assert_close(p, expected, 1e-10, "Pearson negative correlation");
    assert_close(basket(s), expected, 1e-10, "basket negative correlation");
    check_ad_vs_fd!(
        [110., -0.99],
        [1e-3, 1e-5],
        |x| basket(spread(x[0], x[1])),
        1e-7,
        1e-4,
        "basket spot and correlation"
    );
}

#[test]
fn pearson_exhausted_budget_is_an_error_and_restores_the_tape() {
    let engine = PearsonSpreadEngine::new(PearsonQuadrature::AdaptiveGaussLobatto {
        tolerance: 1e-10,
        max_evaluations: 16,
        n_std: 8.,
    });
    let guard = TapeScope::guard();
    let x = TapeScope::with_active(|t| t.input(110.));
    let before = TapeScope::with_active(|t| t.len());
    let result = engine.price_scalar(&spread(x, Real::from_f64(-0.99)));
    assert!(matches!(result, Err(SpreadEngineError::InvalidInput(_))));
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    let output = x * 2.;
    assert_eq!(guard.stop().unwrap().gradient_from(output).gradient(x), 2.);
}

fn spread_report<T: Real>(rho: T) -> ChoiLiDengMultiAssetSpreadBasketSpec<T> {
    let c = T::from_f64;
    ChoiLiDengMultiAssetSpreadBasketSpec {
        long_leg_forward: c(100.),
        long_leg_weight: c(1.),
        long_leg_vol: c(0.2),
        short_leg_forwards: vec![c(100.); 2],
        short_leg_weights: vec![c(0.5); 2],
        short_leg_vols: vec![c(0.2); 2],
        corr_long_short: vec![c(0.); 2],
        corr_short_short_equicorr: rho,
        strike: c(0.),
        maturity: c(1.),
        risk_free_rate: c(0.),
    }
}

#[test]
fn choi_integrates_both_short_shocks_and_respects_their_correlation() {
    // With an independent long, condition on both short log prices directly.
    // These normals use a triangular transform independent of Choi's rotation.
    let rule = ql_math::probabilist_gauss_hermite(32).unwrap();
    let reference = |rho: f64| {
        let nodes = || rule.nodes().iter().zip(rule.weights());
        let mut pv = 0.;
        for (&z, &w) in nodes() {
            for (&y, &q) in nodes() {
                let x = rho * z + (1. - rho * rho).sqrt() * y;
                let k = 50. * ((0.2 * z - 0.02).exp() + (0.2 * x - 0.02).exp());
                pv += w * q * black76_undiscounted(100., k, 0.2, 1., true);
            }
        }
        pv
    };
    for rho in [-1., -0.8, -0.5, 0., 0.5, 1.] {
        let p = evaluate_choi_li_deng_multi_asset_spread_basket(&spread_report(rho));
        assert_close(
            p.choi_gauss_hermite_price,
            reference(rho),
            1e-6,
            "short covariance",
        );
    }
    let h = 1e-5;
    let rho = Dual::<1>::variable(-0.3, 0);
    let p = evaluate_choi_li_deng_multi_asset_spread_basket(&spread_report(rho));
    assert_close(
        p.choi_gauss_hermite_price.d[0],
        (reference(-0.3 + h) - reference(-0.3 - h)) / (2. * h),
        1e-5,
        "short correlation risk",
    );
    let mut invalid = spread_report(-0.5);
    invalid.corr_long_short = vec![0.9; 2];
    let bad = evaluate_choi_li_deng_multi_asset_spread_basket(&invalid);
    assert!(bad.choi_gauss_hermite_price.is_nan());
}

fn choi(spot: f64, weight: f64, v: f64, t: f64, k: f64, call: bool) -> ChoiSumOfBsmBasketSpec {
    ChoiSumOfBsmBasketSpec {
        spots: vec![spot],
        weights: vec![weight],
        vols: vec![v],
        div_yields: vec![0.],
        correlation_matrix: vec![vec![1.]],
        strike: k,
        risk_free_rate: 0.,
        expiry: t,
        is_call: call,
    }
}

#[test]
fn single_asset_levy_and_choi_match_signed_black_even_at_the_origin() {
    for (v, t) in [(0.2, 1.), (1e-8, 1.), (0.2, 1e-16), (0., 1.), (0.2, 0.)] {
        for weight in [-2., 2.] {
            for call in [true, false] {
                let s = choi(100., weight, v, t, 100. * weight, call);
                let expected = black76_undiscounted(200., 200., v, t, call == (weight > 0.));
                let levy = LevyBasketEngine::price_basket(
                    &s.spots,
                    &s.weights,
                    &s.vols,
                    &s.div_yields,
                    &s.correlation_matrix,
                    s.strike,
                    0.,
                    t,
                    call,
                );
                let c = price_choi_sum_of_bsm_basket_option(&s);
                assert_close(levy, expected, 1e-15, "signed Levy");
                assert_close(c.price, expected, 1e-15, "signed Choi");
                assert_eq!(c.price, c.raw_quadrature_price);
                assert_eq!(c.control_variate_correction, 0.);
                if t == 0. || v == 0. {
                    assert_eq!(c.deltas[0], weight * if call { 0.5 } else { -0.5 });
                }
            }
        }
    }
}

#[test]
fn choi_spreads_honor_deterministic_common_and_opposite_shocks() {
    let mut s = spread_report(1.);
    s.corr_long_short = vec![1.; 2];
    let same = evaluate_choi_li_deng_multi_asset_spread_basket(&s);
    assert_eq!(same.choi_gauss_hermite_price, 0.);
    assert_eq!(same.kirk_moment_matching_price, 0.);
    s.corr_long_short = vec![-1.; 2];
    let opposite = evaluate_choi_li_deng_multi_asset_spread_basket(&s);
    assert_close(
        opposite.choi_gauss_hermite_price,
        black76_undiscounted(100., 100., 0.4, 1., true),
        1e-12,
        "opposite shocks",
    );
    s.maturity = 0.;
    let exp = evaluate_choi_li_deng_multi_asset_spread_basket(&s);
    assert_eq!(exp.choi_gauss_hermite_price, 0.);
    assert_eq!(exp.kirk_moment_matching_price, 0.);
    let weights = vec![1., -0.5, -0.5];
    let common = ChoiSumOfBsmBasketSpec {
        spots: vec![100.; 3],
        weights: weights.clone(),
        vols: vec![0.2; 3],
        div_yields: vec![0.; 3],
        correlation_matrix: vec![vec![1.; 3]; 3],
        strike: 0.,
        expiry: 1.,
        risk_free_rate: 0.,
        is_call: true,
    };
    let p = price_choi_sum_of_bsm_basket_option(&common);
    assert_eq!(p.price, 0.);
    assert_eq!(p.deltas, vec![0.5, -0.25, -0.25]);
    let expires = ChoiSumOfBsmBasketSpec {
        expiry: 0.,
        ..common
    };
    assert_eq!(price_choi_sum_of_bsm_basket_option(&expires).price, 0.);
}

#[test]
fn one_factor_choi_prices_every_exercise_interval() {
    // At rho = -1 this basket is 100 exp(-0.02) cosh(0.2 Z).
    let s = ChoiSumOfBsmBasketSpec {
        spots: vec![100.; 2],
        weights: vec![0.5; 2],
        vols: vec![0.2; 2],
        div_yields: vec![0.; 2],
        correlation_matrix: vec![vec![1., -1.], vec![-1., 1.]],
        strike: 100.,
        risk_free_rate: 0.,
        expiry: 1.,
        is_call: true,
    };
    let p = price_choi_sum_of_bsm_basket_option(&s);
    let z = 0.02_f64.exp().acosh() / 0.2;
    let asset_mass = ql_math::norm_cdf(0.2 - z) + ql_math::norm_cdf(-0.2 - z);
    assert_close(
        p.price,
        100. * (asset_mass - 2. * ql_math::norm_cdf(-z)),
        2e-12,
        "both tails",
    );
    for delta in p.deltas {
        assert_close(delta, 0.5 * asset_mass, 1e-13, "tilted exercise mass");
    }
    let spread = ChoiSumOfBsmBasketSpec {
        weights: vec![1., -1.],
        correlation_matrix: vec![vec![1.; 2]; 2],
        vols: vec![0.2, 0.3],
        strike: 0.,
        ..s
    };
    let exchange = price_choi_sum_of_bsm_basket_option(&spread);
    assert_close(
        exchange.price,
        black76_undiscounted(100., 100., 0.1, 1., true),
        1e-12,
        "collinear spread",
    );
    for (k, expected) in [(-5., 7.394_693_756_474_652), (5., 1.518_087_724_354_150_2)] {
        let value = |x| {
            price_choi_sum_of_bsm_basket_option(&ChoiSumOfBsmBasketSpec {
                spots: vec![x, 100.],
                strike: k,
                ..spread.clone()
            })
        };
        let p = value(100.);
        assert_close(p.price, expected, 1e-12, "unequal vols");
        let h = 1e-5;
        assert_close(
            p.deltas[0],
            (value(100. + h).price - value(100. - h).price) / (2. * h),
            3e-9,
            "spread delta",
        );
    }
}

#[test]
fn li_deng_zhou_matches_paper_tables_and_forward_units() {
    // Li, Deng and Zhou (2008), Tables 1 and 2, sigma = 30%.
    let f = (0.05_f64 * 0.25).exp();
    for (k, ni, sb) in [
        (30., 13.5762, 13.5761),
        (35., 10.3573, 10.3572),
        (40., 7.6610, 7.6610),
        (45., 5.4914, 5.4914),
        (50., 3.8150, 3.8150),
    ] {
        let p = price_li_deng_zhou_multi_spread_option(&LiDengZhouMultiSpreadSpec {
            long_spot: 150.,
            long_div_yield: 0.,
            long_vol: 0.3,
            short_spots: vec![60., 50.],
            short_weights: vec![1.; 2],
            short_div_yields: vec![0.; 2],
            short_vols: vec![0.3; 2],
            correlation_matrix: vec![vec![1., 0.2, 0.8], vec![0.2, 1., 0.4], vec![0.8, 0.4, 1.]],
            strike: k,
            risk_free_rate: 0.05,
            expiry: 0.25,
            is_call: true,
        });
        assert_close(p.price, sb, 5e-5, "published boundary price");
        if k == 30. {
            assert_close(p.long_delta, 0.7404, 5e-5, "long delta");
            assert_close(p.short_deltas[0], -0.6785, 5e-5, "short one delta");
            assert_close(p.short_deltas[1], -0.7193, 5e-5, "short two delta");
        }
        let report = |scale, shift| {
            evaluate_choi_li_deng_multi_asset_spread_basket(&ChoiLiDengMultiAssetSpreadBasketSpec {
                long_leg_forward: 150. * f * scale,
                long_leg_weight: 1.,
                long_leg_vol: 0.3,
                short_leg_forwards: vec![60. * f * scale * shift, 50. * f * scale * shift],
                short_leg_weights: vec![1.; 2],
                short_leg_vols: vec![0.3; 2],
                corr_long_short: vec![0.2, 0.8],
                corr_short_short_equicorr: 0.4,
                strike: k * scale,
                maturity: 0.25,
                risk_free_rate: 0.05,
            })
        };
        let r = report(1., 1.);
        assert_close(
            r.choi_gauss_hermite_price,
            ni,
            5e-5,
            "published numerical integration",
        );
        for scale in [0.01, 1., 100.] {
            let l = report(scale, 1.);
            assert_close(
                l.li_deng_zhou_second_order_price / scale,
                p.price,
                1e-12,
                "homogeneity",
            );
            assert_close(
                l.kirk_moment_matching_price + l.li_deng_hessian_trace_correction,
                l.li_deng_zhou_second_order_price,
                1e-12,
                "reported correction",
            );
        }
        let h = 1e-5;
        let delta = (report(1., 1. + h).kirk_moment_matching_price
            - report(1., 1. - h).kirk_moment_matching_price)
            / (2. * h * 110. * f);
        assert_close(
            r.composite_short_leg_delta,
            delta,
            2e-9,
            "proportional short-forward bump",
        );
    }
}

#[test]
fn li_deng_zhou_quadratic_boundary_matches_direct_gaussian_moments() {
    let (a, b, k, v, w, rho) = (100_f64, 90_f64, 10_f64, 0.2_f64, 0.25_f64, 0.4_f64);
    let level = b * (-w * w * 0.5).exp();
    let eta = (1. - rho * rho).sqrt();
    let c = ((a / (level + k)).ln() - v * v * 0.5) / (v * eta);
    let d = (rho - level * w / (v * (level + k))) / eta;
    let e = -0.5 * w * w * level * k / (v * eta * (level + k).powi(2));
    // Integrate the second-order Taylor expansion of Phi(linear + residual)
    // directly under the Gaussian law, before any polynomial simplification.
    let rule = ql_math::probabilist_gauss_hermite(48).unwrap();
    let moment = |shift: f64, long_tilt: f64| {
        rule.nodes()
            .iter()
            .zip(rule.weights())
            .map(|(&z, &weight)| {
                let x = z + shift;
                let residual = e * (z * z - 1.);
                let arg = c + d * x + e * x * x + long_tilt - residual;
                weight
                    * (ql_math::norm_cdf(arg)
                        + ql_math::norm_pdf(arg) * residual * (1. - 0.5 * arg * residual))
            })
            .sum::<f64>()
    };
    let expected = a * moment(rho * v, v * eta) - b * moment(w, 0.) - k * moment(0., 0.);
    let mut spec = LiDengZhouMultiSpreadSpec {
        long_spot: a,
        long_div_yield: 0.,
        long_vol: v,
        short_spots: vec![b],
        short_weights: vec![1.],
        short_div_yields: vec![0.],
        short_vols: vec![w],
        correlation_matrix: vec![vec![1., rho], vec![rho, 1.]],
        strike: k,
        risk_free_rate: 0.,
        expiry: 1.,
        is_call: true,
    };
    let p = price_li_deng_zhou_multi_spread_option(&spec);
    assert_close(p.price, expected, 1e-12, "direct centered Gaussian moment");
    spec.short_spots.push(5.);
    spec.short_weights.push(0.);
    spec.short_vols.push(28.);
    spec.short_div_yields.push(0.);
    spec.correlation_matrix = vec![vec![1., rho, 0.], vec![rho, 1., 0.], vec![0., 0., 1.]];
    let padded = price_li_deng_zhou_multi_spread_option(&spec);
    assert_eq!(padded.price, p.price);
    assert_eq!(padded.short_deltas, [p.short_deltas[0], 0.]);
}

fn paired<T: Real>(
    spot: T,
    second_vol: T,
    rho: T,
    weights: [f64; 2],
    k: f64,
) -> ChoiSumOfBsmValuation<T> {
    let c = T::from_f64;
    price_choi_sum_of_bsm_basket_option(&ChoiSumOfBsmBasketSpec {
        spots: vec![spot, c(100.)],
        weights: weights.map(c).to_vec(),
        vols: vec![c(0.2), second_vol],
        div_yields: vec![c(0.); 2],
        correlation_matrix: vec![vec![c(1.), rho], vec![rho, c(1.)]],
        strike: c(k),
        risk_free_rate: c(0.),
        expiry: c(1.),
        is_call: true,
    })
}

#[test]
fn choi_retains_each_volatility_lane_and_handles_near_singular_exercise() {
    let spot = Dual::<2>::variable(100., 0);
    let c = Dual::from_value;
    let common = paired(spot, Dual::variable(0.2, 1), c(1.), [0.5, 0.5], 100.);
    assert_close(
        common.price.d[1],
        50. * ql_math::norm_pdf(0.1),
        1e-12,
        "equal marginal vega",
    );
    let atom = paired(spot, c(0.2), c(1.), [1., -1.], 0.);
    assert_eq!(atom.price.d[0], atom.deltas[0].val);
    for rho in [0.99, 0.9999, 0.99999] {
        let p = paired(spot, Dual::variable(0.3, 1), c(rho), [1., -1.], 5.);
        let q = SpreadOptionScalarSpec {
            strike: 5.,
            vol2: 0.3,
            ..spread(100., rho)
        };
        let oracle = PearsonSpreadEngine::default().price_scalar(&q).unwrap();
        assert_close(p.price.val, oracle, 1e-9, "near unit correlation");
        assert_close(p.price.d[0], p.deltas[0].val, 1e-10, "spot risk");
    }
}

#[test]
fn multi_asset_spread_smooth_ad_and_invalid_correlation_rollback() {
    check_ad_vs_fd!(
        [0.3, 100.],
        [1e-4, 2e-3],
        |x| {
            let mut s = spread_report(x[0]);
            s.long_leg_forward = x[1];
            s.strike = Real::from_f64(7.);
            s.corr_long_short = vec![Real::from_f64(0.3), Real::from_f64(0.4)];
            let r = evaluate_choi_li_deng_multi_asset_spread_basket(&s);
            r.choi_gauss_hermite_price + r.li_deng_zhou_second_order_price
        },
        1e-7,
        1e-4,
        "joint spread moment derivatives"
    );
    let guard = TapeScope::guard();
    let x = TapeScope::with_active(|t| t.input(-0.5));
    let mut invalid = spread_report(x);
    invalid.corr_long_short = vec![Real::from_f64(0.9); 2];
    let len = TapeScope::with_active(|t| t.len());
    assert!(
        evaluate_choi_li_deng_multi_asset_spread_basket(&invalid)
            .choi_gauss_hermite_price
            .val()
            .is_nan()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), len);
    let output = x * x;
    assert_eq!(guard.stop().unwrap().gradient_from(output).gradient(x), -1.);
}

#[test]
fn splitting_identical_shorts_keeps_the_same_exercise_boundaries() {
    for rho in [1., 0.99999, -1., 0.4] {
        let mut s = spread_report(1.);
        s.short_leg_vols.fill(0.3);
        s.corr_long_short.fill(rho);
        s.strike = 5.;
        let expected = paired(100., 0.3, rho, [1., -1.], 5.);
        let report = evaluate_choi_li_deng_multi_asset_spread_basket(&s);
        assert_close(
            report.choi_gauss_hermite_price,
            expected.price,
            2e-10,
            "split short",
        );
        let p = price_choi_sum_of_bsm_basket_option(&ChoiSumOfBsmBasketSpec {
            spots: vec![100.; 3],
            weights: vec![-0.5, 1., -0.5],
            vols: vec![0.3, 0.2, 0.3],
            div_yields: vec![0.; 3],
            correlation_matrix: vec![vec![1., rho, 1.], vec![rho, 1., rho], vec![1., rho, 1.]],
            strike: 5.,
            expiry: 1.,
            risk_free_rate: 0.,
            is_call: true,
        });
        assert_close(p.price, expected.price, 2e-10, "caller ordering");
        assert_close(
            p.deltas[0] + p.deltas[2],
            expected.deltas[1],
            1e-8,
            "combined short delta",
        );
    }
}

#[test]
fn exchange_keeps_the_last_representable_correlation_gap() {
    for rho in [1_f64.next_down(), 1. - 1e-15, 0.3, -1.] {
        let sd = 0.2 * (2. * (1. - rho)).sqrt();
        let value = 100. * ql_math::erf(sd / (2. * std::f64::consts::SQRT_2));
        let c = Dual::<1>::from_value;
        let p = paired(c(100.), c(0.2), Dual::variable(rho, 0), [1., -1.], 0.);
        let corr_risk = -4. * ql_math::norm_pdf(0.5 * sd) / sd;
        assert_close(
            p.price.d[0],
            corr_risk,
            2e-14 * corr_risk.abs(),
            "exchange correlation sensitivity",
        );
        for long in [0, 1] {
            let mut weights = [-1.; 2];
            weights[long] = 1.;
            let p = paired(100., 0.2, rho, weights, 0.);
            assert_close(p.price, value, 1e-14 * value, "Margrabe reduction");
            assert_close(
                p.deltas[long],
                ql_math::norm_cdf(0.5 * sd),
                1e-15,
                "long exchange delta",
            );
            assert_close(
                p.deltas[1 - long],
                -ql_math::norm_cdf(-0.5 * sd),
                1e-15,
                "short exchange delta",
            );
        }
    }
}

fn flat_spreads<T: Real>(s: SpreadOptionScalarSpec<T>) -> [T; 5] {
    [
        BjerksundStenslandSpreadEngine.price_scalar(&s).unwrap(),
        OperatorSplittingSpreadEngine::new(OperatorSplittingOrder::First)
            .price_scalar(&s)
            .unwrap(),
        OperatorSplittingSpreadEngine::default()
            .price_scalar(&s)
            .unwrap(),
        PearsonSpreadEngine::default().price_scalar(&s).unwrap(),
        GaussianCopulaSpreadEngine::default()
            .price_scalar(&s)
            .unwrap(),
    ]
}

#[test]
fn positive_spread_volatility_survives_exchange_and_fixed_leg_limits() {
    for sigma in [1e-20, 1e-9, 0.2] {
        let rho = 1_f64.next_down();
        let s = SpreadOptionScalarSpec {
            vol1: sigma,
            vol2: sigma,
            strike: 0.,
            ..spread(100., rho)
        };
        let sd = sigma * (2. * (1. - rho)).sqrt();
        let exchange = black76_undiscounted(100., 100., sd, 1., true);
        for x in flat_spreads(s) {
            assert_close(x, exchange, exchange * 2e-14, "Margrabe reduction");
        }
        let fixed = SpreadOptionScalarSpec {
            strike: 10.,
            vol1: 0.,
            ..spread(110., 0.3)
        };
        let fixed = SpreadOptionScalarSpec {
            vol2: sigma,
            ..fixed
        };
        let put = black76_undiscounted(100., 100., sigma, 1., false);
        for x in flat_spreads(fixed) {
            assert_close(x, put, put * 2e-14, "fixed first leg");
        }
    }
}

#[test]
fn tiny_spread_quadratures_keep_the_payoff_in_each_node() {
    let v = 1e-20;
    let s = SpreadOptionScalarSpec {
        vol1: v,
        vol2: v,
        ..spread(110., 0.)
    };
    let expected = 110_f64.hypot(100.) * v * ql_math::norm_pdf(0.);
    let prices = flat_spreads(s);
    for &x in &prices[..4] {
        assert_close(x / expected, 1., 1e-9, "first order Gaussian spread");
    }
    // The raw copula rule samples a kink. Compare its actual finite rule.
    let rule = ql_math::probabilist_gauss_hermite(64).unwrap();
    let nodes = || rule.nodes().iter().zip(rule.weights());
    let mut copula = 0.;
    for (&x, &a) in nodes() {
        for (&y, &b) in nodes() {
            copula += a * b * (110. * x - 100. * y).max(0.);
        }
    }
    assert_close(prices[4] / v, copula, 4e-13, "copula finite nodes");
    let active = Dual::<1>::variable(v, 0);
    let risk = flat_spreads(SpreadOptionScalarSpec {
        vol1: active,
        vol2: active,
        ..spread(Dual::from_value(110.), Dual::from_value(0.))
    });
    for (p, x) in risk.iter().zip(prices) {
        assert_close(p.d[0], x / v, 2e-10, "common vega");
    }
}

#[test]
fn changing_the_currency_unit_preserves_both_operator_corrections_and_pearson() {
    for (v, rho) in [(0.2, 0.42), (0.26, 0.9 * 0.23 / 0.26)] {
        let prices = |unit| {
            flat_spreads(SpreadOptionScalarSpec {
                spot2: 90. * unit,
                strike: 10. * unit,
                vol1: v,
                vol2: 0.23,
                ..spread(100. * unit, rho)
            })
        };
        let reference = prices(1.);
        for unit in [1e-200, 1e200] {
            for (p, x) in prices(unit).iter().zip(reference) {
                assert_close(p / unit, x, 1e-11, "currency unit");
            }
        }
    }
    // Both shifted strikes and high conditional nodes can exceed MAX in
    // the original units even though the premium fits on either side.
    for option_type in [OptionType::Call, OptionType::Put] {
        let prices = |unit, strike, vol2| {
            let s = SpreadOptionScalarSpec {
                option_type,
                spot2: unit,
                strike,
                vol1: 2.,
                vol2,
                ..spread(unit, 0.)
            };
            [
                PearsonSpreadEngine::default().price_scalar(&s).unwrap(),
                PearsonSpreadEngine::with_gauss_hermite(32)
                    .price_scalar(&s)
                    .unwrap(),
                GaussianCopulaSpreadEngine::new(12)
                    .price_scalar(&s)
                    .unwrap(),
            ]
        };
        for (strike, vol2) in [(1e308, 2.), (1e308, 0.), (1e-20, 2.), (1e-280, 2.)] {
            let scaled = prices(1e308, strike, vol2);
            let regular = prices(1., if strike == 1e308 { 1. } else { 1e-20 }, vol2);
            for (price, reference) in scaled.into_iter().zip(regular) {
                assert_close(price / 1e308, reference, 3e-13, "conditional cash units");
            }
        }
    }
}

#[test]
fn spread_validation_rejects_nonfinite_outputs_and_unrepresentable_rules() {
    let s = spread(110., 0.4);
    let inp = s.to_forward_inputs().unwrap();
    let copula = GaussianCopulaSpreadEngine::default();
    let bad = GaussianCopulaSpreadEngine {
        n_points: 0,
        ..copula
    };
    assert!(bad.price_forwards(&inp).is_err());
    let bad = GaussianCopulaSpreadEngine {
        n_smile_strikes: usize::MAX,
        ..copula
    };
    assert!(
        bad.price(&GaussianCopulaSpreadSpec {
            option_type: s.option_type,
            forward1: inp.forward1,
            forward2: inp.forward2,
            strike: s.strike,
            correlation: s.correlation,
            discount: 1.,
            smile1: SpreadMarginalSmile::Svi {
                a: 0.04,
                b: 0.,
                sigma: 0.15,
                rho: 0.,
                m: 0.
            },
            smile2: SpreadMarginalSmile::FlatVariance {
                total_variance: 0.04
            }
        })
        .is_err()
    );
    assert!(
        PearsonSpreadEngine::with_gauss_legendre(usize::MAX, 8.)
            .price_forwards(&inp)
            .is_err()
    );
    let huge = SpreadForwardInputs {
        discount: f64::MAX,
        ..inp
    };
    assert!(
        BjerksundStenslandSpreadEngine
            .price_forwards(&huge)
            .is_err()
    );
    assert!(copula.price_forwards(&huge).is_err());
    let guard = TapeScope::guard();
    let r = TapeScope::with_active(|t| t.input(1000.));
    let before = TapeScope::with_active(|t| t.len());
    let invalid = SpreadOptionScalarSpec {
        rate: r,
        ..spread(Real::from_f64(100.), Real::zero())
    };
    assert!(invalid.to_forward_inputs().is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    let out = r * 2.;
    assert_eq!(guard.stop().unwrap().gradient_from(out).gradient(r), 2.);
}

#[test]
fn active_fixed_leg_retains_the_exact_limit_and_conditional_gaussian_risk() {
    use ql_ad::Dual2;
    let c = Dual2::<1>::from_f64;
    let expected = black76_undiscounted(110., 110., 0.2, 1., true);
    for rho in [-1., -0.99999, 0.6, 1.] {
        let v = Dual2::variable(0., 0);
        let s = SpreadOptionScalarSpec {
            vol2: v,
            ..spread(c(110.), c(rho))
        };
        let swap = SpreadOptionScalarSpec {
            spot1: s.spot2,
            spot2: s.spot1,
            strike: -s.strike,
            vol1: v,
            vol2: s.vol1,
            option_type: OptionType::Put,
            ..s
        };
        // At rho=±1 a one-factor integration cut at the exercise root
        // gives vega = −100 rho φ(.1), volga = −60 φ(.1)/11.
        let first = -100. * rho * ql_math::norm_pdf(0.1);
        let second =
            (-10. * rho * rho + 10000. * (1. - 0.99 * rho * rho) / 22.) * ql_math::norm_pdf(0.1);
        for p in flat_spreads(s).into_iter().chain(flat_spreads(swap)) {
            assert_close(p.val, expected, 1e-13, "active fixed leg price");
            assert_close(p.d1[0], first, 1e-12, "right vega");
            assert_close(p.d2[0][0], second, 1e-11, "right volga");
        }
    }
}

#[test]
fn deterministic_spread_keeps_small_carry_and_checks_funding_at_expiry() {
    use ql_instruments::{DatedEquityMarket, EquityDiscountCurve, EquityVarianceCurve};
    use ql_time::{Date, DayCounter};
    let now = Date::from_ymd(2026, 1, 1).unwrap();
    let exp = now.add_days(365);
    let pay = exp.add_days(30);
    let curve = |x, y| {
        EquityDiscountCurve::from_log_discounts(
            now,
            DayCounter::Act365Fixed,
            vec![(exp, x), (pay, y)],
        )
        .unwrap()
    };
    let market = |x, y| DatedEquityMarket {
        risk_free: curve(x, -100.),
        carry: curve(y, y),
        variance: EquityVarianceCurve::new(now, DayCounter::Act365Fixed, vec![(exp, 0.)]).unwrap(),
    };
    let s = DatedSpreadOptionSpec::new(OptionType::Call, 10., 0.4, exp, pay).unwrap();
    let engine = PearsonSpreadEngine::default();
    let value = |a, b| engine.price_dated(&s, now, 110., 100., &a, &b);
    // A common payment discount does not reconcile different funding at exercise.
    assert!(value(market(-90., -90.), market(-91., -91.)).is_err());
    let expected = 110. * 1e-20;
    let p = value(market(0., 1e-20), market(0., 0.)).unwrap();
    assert_close(p / (-100_f64).exp(), expected, 1e-32, "dated carry");
    let scalar = SpreadOptionScalarSpec {
        vol1: 0.,
        vol2: 0.,
        div_yield1: -1e-20,
        ..spread(110., 0.4)
    };
    for p in flat_spreads(scalar) {
        assert_close(p, expected, 1e-32, "scalar carry");
    }

    // On a common shock it is the net forward that remains stochastic.
    let m = |q| DatedEquityMarket {
        risk_free: curve(-0.05, -0.062),
        carry: curve(q, q),
        variance: EquityVarianceCurve::new(now, DayCounter::Act365Fixed, vec![(exp, 0.09)])
            .unwrap(),
    };
    for side in [OptionType::Call, OptionType::Put] {
        let s = DatedSpreadOptionSpec::new(side, 0.5, 1., exp, pay).unwrap();
        let p = engine
            .price_dated(&s, now, 1e20, 1e20, &m(0.), &m(-1e-20))
            .unwrap();
        let expected = black76_undiscounted(0.05_f64.exp(), 0.5, 0.3, 1., side.is_call());
        assert_close(
            p,
            expected * (-0.062_f64).exp(),
            1e-14,
            "deferred net forward",
        );
    }
}

#[test]
fn common_shock_prices_the_signed_net_carry_and_its_risk() {
    use ql_ad::Dual2;
    let c = Dual2::<1>::from_value;
    let cash = Dual2::variable(1., 0);
    for side in [OptionType::Call, OptionType::Put] {
        for sign in [1., -1.] {
            let s = SpreadOptionScalarSpec {
                option_type: side,
                spot2: c(1e20),
                strike: c(sign * 0.5),
                rate: c(0.05),
                div_yield2: cash * (sign * 1e-20),
                ..spread(c(1e20), c(1.))
            };
            let expected = black76_undiscounted(
                cash,
                c(0.5 * (-0.05_f64).exp()),
                s.vol1,
                c(1.),
                side.is_call() == (sign > 0.),
            );
            for p in flat_spreads(s) {
                assert_close(p.val, expected.val, 1e-14, "net carry");
                assert_close(p.d1[0], expected.d1[0], 1e-14, "carry delta");
                assert_close(p.d2[0][0], expected.d2[0][0], 1e-14, "carry gamma");
            }
        }
    }
}

#[test]
fn stulz_put_tails_are_priced_on_their_own_side() {
    // At independence, integrate P(S<x)^2 dx from zero to strike (65 decimals)
    // for the put on the maximum. The put on the minimum uses 2P−P².
    for (k, min, max) in [
        (20., 9.101_153_840_391_052e-16, 2.211_805_565_799_542e-31),
        (30., 3.007_129_207_314_974_5e-9, 1.244_351_634_397_701_3e-18),
    ] {
        let p = evaluate_stulz_two_asset_rainbow_option(&StulzTwoAssetRainbowOptionSpec {
            spot_asset_1_s1: 100.,
            spot_asset_2_s2: 100.,
            strike_price_k: k,
            vol_asset_1_sigma1: 0.2,
            vol_asset_2_sigma2: 0.2,
            correlation_rho: 0.,
            dividend_yield_1_q1: 0.,
            dividend_yield_2_q2: 0.,
            risk_free_rate_r: 0.,
            maturity_years_t: 1.,
        });
        assert_close(p.put_on_min_value / min, 1., 1e-10, "put on min");
        assert_close(p.put_on_max_value / max, 1., 1e-10, "put on max");
    }
}

#[test]
fn tiny_rainbow_and_joint_exercise_retain_their_first_order_payoffs() {
    let v = 1e-20;
    let phi = ql_math::norm_pdf(0.);
    for rho in [-0.5, 0., 0.6, 1.] {
        let x = Dual::<1>::variable(v, 0);
        let c = Dual::from_value;
        let p = rainbow(x, x, c(rho), c(1.));
        let change = (2_f64 * (1. - rho)).sqrt();
        let lower = 50. * phi * (2. - change);
        let upper = 50. * phi * (2. + change);
        for (price, expected) in [
            (p.call_on_min_value, lower),
            (p.call_on_max_value, upper),
            (p.put_on_min_value, upper),
            (p.put_on_max_value, lower),
        ] {
            assert_close(price.val / v, expected, 1e-11, "normal order statistic");
            assert_close(price.d[0], expected, 1e-10, "common vega");
        }
        // E[Z2^+ 1(Z1>0)] = φ(0) (1+rho)/2.
        for call in [true, false] {
            let price = TwoAssetCorrelationEngine::price(
                100., 100., 100., 100., 0., 0., 0., v, v, rho, 1., call,
            );
            assert_close(
                price / v,
                50. * phi * (1. + rho),
                1e-11,
                "joint small-volatility limit",
            );
        }
    }
}

#[test]
fn correlation_option_reduces_at_a_fixed_trigger_or_payoff() {
    for call in [true, false] {
        let s = if call { 1. } else { -1. };
        let price = |x, y, v, w, t| {
            TwoAssetCorrelationEngine::price(x, y, 100., 100., 0., 0., 0., v, w, 0.5, t, call)
        };
        let vanilla = black76_undiscounted(100., 100., 0.2, 1., call);
        assert_close(
            price(100. + s, 100., 0., 0.2, 1.),
            vanilla,
            1e-12,
            "trigger in",
        );
        assert_eq!(price(100., 100., 0., 0.2, 1.), 0.);
        assert_eq!(price(100. - s, 100., 0., 0.2, 1.), 0.);
        assert_close(
            price(100., 100. + 2. * s, 0.2, 0., 1.),
            2. * ql_math::norm_cdf(-0.1 * s),
            1e-13,
            "fixed payoff",
        );
        assert_eq!(price(100. + s, 100. + 2. * s, 0.2, 0.2, 0.), 2.);
    }
}

#[test]
fn multi_asset_cash_units_scale_prices_without_moving_deltas_or_effective_vols() {
    let report = |unit| {
        let mut s = spread_report(0.1);
        s.long_leg_forward = 100. * unit;
        s.short_leg_forwards.fill(90. * unit);
        s.short_leg_vols.fill(0.23);
        s.corr_long_short.fill(0.42);
        s.strike = 10. * unit;
        evaluate_choi_li_deng_multi_asset_spread_basket(&s)
    };
    let p = report(1.);
    for unit in [1e-200, 1e200] {
        let q = report(unit);
        for (price, reference) in [
            (q.choi_gauss_hermite_price, p.choi_gauss_hermite_price),
            (
                q.li_deng_zhou_second_order_price,
                p.li_deng_zhou_second_order_price,
            ),
            (q.kirk_moment_matching_price, p.kirk_moment_matching_price),
        ] {
            assert_close(price / unit, reference, 1e-11, "normalized basket price");
        }
        for (value, reference) in [
            (
                q.effective_composite_short_vol,
                p.effective_composite_short_vol,
            ),
            (q.long_leg_delta, p.long_leg_delta),
            (q.composite_short_leg_delta, p.composite_short_leg_delta),
            (q.choi_vs_kirk_basis_bps, p.choi_vs_kirk_basis_bps),
        ] {
            assert_close(value, reference, 1e-9, "currency independent report");
        }
        let levy = LevyBasketEngine::price_basket(
            &[100. * unit; 2],
            &[0.5; 2],
            &[0.2; 2],
            &[0.; 2],
            &[vec![1.; 2], vec![1.; 2]],
            100. * unit,
            0.,
            1.,
            true,
        );
        assert_close(
            levy / unit,
            black76_undiscounted(100., 100., 0.2, 1., true),
            1e-12,
            "Levy identical assets",
        );
    }
}

#[test]
fn choi_and_levy_keep_a_one_currency_weighted_shortfall() {
    let s = choi(1e8 - 1., 1e8 + 1., 0., 1., 1e16, false);
    let p = price_choi_sum_of_bsm_basket_option(&s);
    assert_eq!(p.price, 1.);
    assert_eq!(p.deltas, vec![-(1e8 + 1.)]);
    let levy = LevyBasketEngine::price_basket(
        &s.spots,
        &s.weights,
        &s.vols,
        &s.div_yields,
        &s.correlation_matrix,
        s.strike,
        0.,
        1.,
        false,
    );
    assert_eq!(levy, 1.);
}

#[test]
fn tiny_choi_uses_centered_exercise_and_sum_of_normal_loadings() {
    let v = Dual::<1>::variable(1e-20, 0);
    let c = Dual::from_value;
    let s = ChoiSumOfBsmBasketSpec {
        spots: vec![c(100.); 3],
        weights: vec![c(1.), c(-0.2), c(-0.3)],
        vols: vec![v; 3],
        div_yields: vec![c(0.); 3],
        correlation_matrix: (0..3)
            .map(|i| (0..3).map(|j| c(f64::from(i == j))).collect())
            .collect(),
        expiry: c(1.),
        risk_free_rate: c(0.),
        strike: c(50.),
        is_call: true,
    };
    let p = price_choi_sum_of_bsm_basket_option(&s);
    let expected =
        (100_f64.powi(2) + 20_f64.powi(2) + 30_f64.powi(2)).sqrt() * ql_math::norm_pdf(0.);
    assert_close(p.price.val / v.val, expected, 1e-11, "centered payoff");
    assert_close(p.price.d[0], expected, 1e-10, "common vega");
    for (delta, w) in p.deltas.iter().zip(s.weights) {
        assert_close(delta.val, w.val * 0.5, 1e-13, "tilted exercise limit");
    }
}

#[test]
fn active_zero_strike_keeps_the_exchange_value_probability_and_density() {
    use ql_ad::Dual2;
    let c = Dual2::<1>::from_f64;
    for rho in [-1., 0., 0.4, 0.99999] {
        let scale = (2_f64 * (1. - rho)).sqrt();
        let value = black76_undiscounted(100., 100., 0.2 * scale, 1., true);
        // Equal forwards and vols give a symmetric spread. Conditioning
        // the geometric mean on a zero log ratio gives its density at zero.
        let density = (0.03 + 0.01 * rho).exp() * ql_math::norm_pdf(0.) / (20. * scale);
        for side in [OptionType::Call, OptionType::Put] {
            let s = SpreadOptionScalarSpec {
                option_type: side,
                strike: Dual2::variable(0., 0),
                ..spread(c(100.), c(rho))
            };
            for p in flat_spreads(s) {
                assert_close(p.val, value, 1e-12, "exchange");
                assert_close(
                    p.d1[0],
                    if side.is_call() { -0.5 } else { 0.5 },
                    1e-12,
                    "exchange digital",
                );
                assert_close(p.d2[0][0] / density, 1., 1e-12, "exchange density");
            }
        }
    }
}

#[test]
fn choi_tilted_masses_pay_only_the_exercising_side_and_preserve_second_order_parity() {
    use ql_ad::Dual2;
    let c = Dual2::<2>::from_f64;
    let x = Dual2::variable(103., 0);
    let v = Dual2::variable(0.25, 1);
    let spots = vec![x, c(97.), c(94.), c(91.)];
    for (weights, k) in [
        (vec![0.25; 4], -5.),
        (vec![1., -0.25, -0.25, -0.5], -120.),
        (vec![1., -0.25, -0.25, -0.5], 3.),
    ] {
        let mut s = ChoiSumOfBsmBasketSpec {
            spots: spots.clone(),
            weights: weights.iter().copied().map(c).collect(),
            vols: vec![v, c(0.2), c(0.2), c(0.2)],
            div_yields: vec![c(0.02); 4],
            correlation_matrix: (0..4)
                .map(|i| (0..4).map(|j| c(if i == j { 1. } else { 0.8 })).collect())
                .collect(),
            expiry: c(1.),
            risk_free_rate: c(0.03),
            strike: c(k),
            is_call: true,
        };
        let call = price_choi_sum_of_bsm_basket_option(&s);
        s.is_call = false;
        let put = price_choi_sum_of_bsm_basket_option(&s);
        assert!(put.price.val >= 0. && call.price.val >= 0.);
        if weights.iter().all(|w| *w > 0.) {
            assert_eq!(put.price.into_parts(), c(0.).into_parts());
            assert_eq!(put.deltas.len(), 4);
            for delta in &put.deltas {
                assert_eq!(delta.into_parts(), c(0.).into_parts());
            }
        }
        let mut parity = call.price - put.price + c(k * (-0.03_f64).exp());
        for i in 0..4 {
            let delta = weights[i] * (-0.02_f64).exp();
            parity -= spots[i] * delta;
            let gap = call.deltas[i] - put.deltas[i] - delta;
            assert_close(gap.val, 0., 1e-13, "tilted mass");
            for row in gap.d2 {
                for gamma in row {
                    assert_close(gamma, 0., 1e-9, "delta curvature");
                }
            }
        }
        assert_close(parity.val, 0., 1e-11, "parity");
        for i in 0..2 {
            assert_close(parity.d1[i], 0., 1e-10, "parity derivative");
            for gamma in parity.d2[i] {
                assert_close(gamma, 0., 1e-8, "parity Hessian");
            }
        }
    }
}

#[test]
fn operator_splitting_matches_the_defining_second_derivative_on_both_sides_of_rank_loss() {
    // Independent 44-digit differentiation in QuantLib's original coordinates
    // R1=F1/(F2+K), R2=F2+K, including fourth derivatives of the Kirk base.
    let engine = OperatorSplittingSpreadEngine::default();
    for (a, b, k, v, w, r, df, want) in [
        (
            100.,
            100.,
            -0.001,
            0.2,
            0.2,
            0.99999,
            1.,
            0.036_184_802_267_219_35,
        ),
        (
            100.,
            100.,
            -0.01,
            0.02,
            0.02,
            0.99999,
            1.,
            0.010_592_660_615_620_42,
        ),
        (
            100.,
            90.,
            10.,
            0.26,
            0.23,
            0.9 * 0.23 / 0.26,
            0.95,
            5.957_746_414_176_459,
        ),
        (103., 92., 10., 0.28, 0.2, 0.55, 0.95, 9.604_084_103_318_035),
    ] {
        let s = SpreadForwardInputs {
            forward1: a,
            forward2: b,
            strike: k,
            variance1: v * v,
            variance2: w * w,
            correlation: r,
            discount: df,
            option_type: OptionType::Call,
        };
        assert_close(engine.price_forwards(&s).unwrap(), want, 2e-12, "L² price");
    }
    use ql_ad::Dual2;
    let c = Dual2::<1>::from_value;
    let s = SpreadOptionScalarSpec {
        strike: Dual2::variable(-0.001, 0),
        ..spread(c(100.), c(0.99999))
    };
    let p = engine.price_scalar(&s).unwrap();
    assert_close(
        p.d1[0],
        -0.504_642_208_127_639_4,
        2e-11,
        "L² strike sensitivity",
    );
    assert_close(p.d2[0][0], 4.641_971_996_618_123, 1e-9, "L² curvature");
}

#[test]
fn li_deng_zhou_put_retains_the_tail_probability_and_price() {
    // Negligible short asset gives a one-name put.
    let p = price_li_deng_zhou_multi_spread_option(&LiDengZhouMultiSpreadSpec {
        long_spot: 100.,
        long_div_yield: 0.,
        long_vol: 0.2,
        short_spots: vec![1e-15],
        short_weights: vec![1.],
        short_div_yields: vec![0.],
        short_vols: vec![0.2],
        correlation_matrix: vec![vec![1., 0.], vec![0., 1.]],
        strike: 10.,
        risk_free_rate: 0.,
        expiry: 1.,
        is_call: false,
    });
    let put = black76_undiscounted(100., 10., 0.2, 1., false);
    let delta = ql_vol::black_scholes_delta(100., 10., 0.2, 1., 0., 0., false);
    assert_close(p.price / put, 1., 1e-10, "put tail");
    assert_close(p.long_delta / delta, 1., 1e-12, "put delta");
}

#[test]
fn currency_rescaling_does_not_change_the_choi_projection_signs() {
    // The projected first loading of the long is negative. Its product
    // with the currency exposure underflows for the small quote unit.
    let price = |u| {
        price_choi_sum_of_bsm_basket_option(&ChoiSumOfBsmBasketSpec {
            spots: vec![100. * u; 2],
            weights: vec![1., -1.],
            vols: vec![0.2, 0.3],
            div_yields: vec![0.; 2],
            correlation_matrix: vec![vec![1., 0.99999], vec![0.99999, 1.]],
            strike: 5. * u,
            risk_free_rate: 0.,
            expiry: 1.,
            is_call: true,
        })
    };
    let reference = price(1.);
    for unit in [1e-200, 1e200] {
        let q = price(unit);
        assert_close(
            q.price / unit,
            reference.price,
            1e-10,
            "two active exercise boundaries",
        );
        for (x, y) in q.deltas.iter().zip(&reference.deltas) {
            assert_close(*x, *y, 1e-10, "same payoff measure");
        }
    }
}

#[test]
fn signed_levy_uses_both_spread_tails_in_either_asset_order() {
    // At zero strike this is Margrabe. For K=±1 integrate a conditional
    // Black price against the second asset's independent Gaussian shock.
    for (strike, expected) in [
        (0., 5.623_145_800_914_244),
        (1., 5.137_673_133_591_724),
        (-1., 6.137_673_133_591_724),
    ] {
        for weights in [[1., -1.], [-1., 1.]] {
            let price = |call| {
                LevyBasketEngine::price_basket(
                    &[50.; 2],
                    &weights,
                    &[0.2; 2],
                    &[0.; 2],
                    &[vec![1., 0.], vec![0., 1.]],
                    strike,
                    0.,
                    1.,
                    call,
                )
            };
            assert_close(price(true), expected, 2e-12, "signed call");
            assert_close(price(false), expected + strike, 2e-12, "signed put");
        }
    }
    let missing = LevyBasketEngine::price_basket(
        &[50.; 2],
        &[1.],
        &[0.2; 2],
        &[0.; 2],
        &[vec![1., 0.], vec![0., 1.]],
        0.,
        0.,
        1.,
        true,
    );
    assert!(missing.is_nan());
}

#[test]
fn choi_conditioning_retains_small_loadings_and_the_entire_fixed_leg_delta_jet() {
    use ql_ad::{Dual2, Jet1};
    type J = Jet1<Jet1<Dual2<1>>>;
    let c = J::from_f64;
    let spot = J::variable(Jet1::variable(Dual2::variable(100., 0)));
    let fixed = paired(spot, c(0.), c(0.), [1., 1.], 200.);
    let black = black76_undiscounted(spot, c(100.), c(0.2), c(1.), true);
    assert_close(
        fixed.deltas[0].v.dv.d2[0][0],
        black.dv.dv.d2[0][0],
        1e-16,
        "third derivative of delta",
    );
    for weight in [1e-8, 1e-200] {
        let q = paired(100., 0.2, 0., [1., weight], 100.);
        // C' g points along (1,weight) for equal independent log vols.
        assert_close(
            q.first_factor_loadings[1] / weight,
            0.2,
            2e-15,
            "projection",
        );
    }
}

#[test]
fn choi_zero_weights_leave_deterministic_cashflows_and_no_phantom_variance() {
    for weights in [[0., 0.], [0., 1.]] {
        let p = paired(100., 0., 0., weights, 50.);
        assert_eq!(p.price, 50. * weights[1]);
        assert_eq!(p.deltas, weights);
        assert_eq!(p.first_factor_loadings, [0., 0.]);
    }
    let mut s = spread_report(0.);
    s.short_leg_weights.fill(0.);
    s.strike = 100.;
    let vanilla = black76_undiscounted(100., 100., 0.2, 1., true);
    for n in [2, 0] {
        s.short_leg_forwards.truncate(n);
        s.short_leg_weights.truncate(n);
        s.short_leg_vols.truncate(n);
        s.corr_long_short.truncate(n);
        let report = evaluate_choi_li_deng_multi_asset_spread_basket(&s);
        assert_eq!(report.choi_gauss_hermite_price, vanilla);
        assert_eq!(report.li_deng_zhou_second_order_price, vanilla);
        assert_eq!(report.kirk_moment_matching_price, vanilla);
        assert_eq!(report.composite_short_leg_delta, 0.);
    }
}

#[test]
fn active_choi_exchange_strike_prices_the_margrabe_law_and_cash_digital() {
    use ql_ad::Dual2;
    let c = Dual2::<1>::from_value;
    let mut s = ChoiSumOfBsmBasketSpec {
        spots: vec![c(100.), c(50.)],
        weights: vec![c(1.), c(-1.)],
        vols: vec![c(1.), c(2.)],
        div_yields: vec![c(0.); 2],
        correlation_matrix: vec![vec![c(1.), c(0.75)], vec![c(0.75), c(1.)]],
        strike: Dual2::variable(0., 0),
        risk_free_rate: c(0.),
        expiry: c(1.),
        is_call: true,
    };
    let sd = 2f64.sqrt();
    let probability = ql_math::norm_cdf((std::f64::consts::LN_2 + 1.5) / sd);
    for call in [true, false] {
        s.is_call = call;
        let p = price_choi_sum_of_bsm_basket_option(&s);
        assert_close(
            p.price.val,
            black76_undiscounted(100., 50., sd, 1., call),
            5e-14,
            "Margrabe",
        );
        assert_close(
            p.price.d1[0],
            f64::from(!call) - probability,
            2e-15,
            "cash digital",
        );
    }
}

#[test]
fn li_deng_zhou_rejects_an_infeasible_expansion_on_both_sides() {
    // Independent conditional Black integration, including a tail so
    // small that the opposite side rounds to intrinsic.
    for (a, b, u, v, k, rho, expected) in [
        (101., 50., 0.2, 0.4, 50., 0.99, 2.105_176_495_860_381),
        (101., 50., 0.2, 0.4, 50., 0.999, 1.730_967_830_661_291),
        (64., 49., 0.06, 0.1, 65., 0.44, 6.944_852_314_033_118e-26),
    ] {
        let value = |is_call| {
            price_li_deng_zhou_multi_spread_option(&LiDengZhouMultiSpreadSpec {
                long_spot: a,
                long_vol: u,
                long_div_yield: 0.,
                short_spots: vec![b],
                short_weights: vec![1.],
                short_vols: vec![v],
                short_div_yields: vec![0.],
                correlation_matrix: vec![vec![1., rho], vec![rho, 1.]],
                strike: k,
                expiry: 1.,
                risk_free_rate: 0.,
                is_call,
            })
        };
        let (c, p) = (value(true), value(false));
        assert_eq!(c.boundary_intercept_c, p.boundary_intercept_c);
        assert_close(c.price - p.price, a - b - k, 2e-12, "spread parity");
        assert!((0. ..=1.).contains(&c.long_delta));
        assert!((-1. ..=0.).contains(&c.short_deltas[0]));
        assert_close(c.price / expected, 1., 1e-12, "conditional price");
    }
}

#[test]
fn stulz_correlation_risk_prices_the_gaussian_crossing_at_both_rank_limits() {
    use ql_ad::Dual2;
    type D = Dual2<1>;
    let c = D::from_f64;
    for r in [(-1f64).next_up(), -0.8, 0.6, 1f64.next_down()] {
        let rho = D::variable(r, 0);
        let width = (c(2.) * (c(1.) - rho)).sqrt();
        let sigma = 0.25;
        // The drift is zero in logs. Differentiating the joint expectation
        // in correlation restricts it to the line where both assets agree.
        for (kind, sign) in [(RainbowKind::CallOnMin, 1.), (RainbowKind::PutOnMax, -1.)] {
            let value = StulzRainbowEngine::price(
                c(1.),
                c(1.),
                c(1.),
                c(0.03125),
                c(0.),
                c(0.),
                c(sigma),
                c(sigma),
                rho,
                c(1.),
                kind,
            );
            let d = (width * (0.5 * sigma)).norm_pdf() * sigma / width
                * (((c(1.) + rho) * 0.5).sqrt() * (sigma * sign)).norm_cdf();
            assert!(value.val > 0.);
            assert_close(value.d1[0] / d.val, 1., 2e-14, "crossing density");
            assert_close(value.d2[0][0] / d.d1[0], 1., 1e-12, "crossing curvature");
            if r < -0.99 {
                assert_close(value.val / ((1. + r) * d.val), 1., 1e-8, "thin region");
            }
        }
    }
}

#[test]
fn gated_call_and_put_retain_the_trigger_density_at_near_unit_correlation() {
    use ql_ad::Dual2;
    let c = Dual2::<1>::from_f64;
    for r in [(-1f64).next_up(), 1f64.next_down()] {
        let rho = Dual2::variable(r, 0);
        let eta = ((c(1.) - rho) * (c(1.) + rho)).sqrt();
        for call in [true, false] {
            let price = TwoAssetCorrelationEngine::price(
                c(1.),
                c(1.),
                c(1.),
                c(1.),
                c(0.03125),
                c(0.),
                c(0.),
                c(0.25),
                c(0.25),
                rho,
                c(1.),
                call,
            );
            // The first shock is zero at the trigger. Conditional on it,
            // the remaining payoff shock has standard deviation eta.
            let d =
                (rho * 0.25).norm_pdf() * 0.25 * (eta * if call { 0.25 } else { -0.25 }).norm_cdf();
            assert_close(price.d1[0] / d.val, 1., 2e-15, "trigger sensitivity");
            assert_close(price.d2[0][0] / d.d1[0], 1., 2e-14, "trigger curvature");
        }
    }
}

#[test]
fn three_common_shocks_keep_every_exercise_interval_and_its_delta() {
    // At a single Gaussian factor z the sum is
    // 100 [exp(.2 z−.02) − exp(.4 z−.08) + exp(.25 z−.03125)].
    // The two roots against 97 bracket a single exercise interval.
    use ql_ad::Dual2;
    let c = Dual2::<1>::from_value;
    let mut spec = ChoiSumOfBsmBasketSpec {
        spots: vec![Dual2::variable(100., 0), c(100.), c(100.)],
        weights: vec![c(1.), c(-1.), c(1.)],
        vols: vec![c(0.2), c(0.4), c(0.25)],
        div_yields: vec![c(0.); 3],
        correlation_matrix: vec![vec![c(1.); 3]; 3],
        strike: c(97.),
        expiry: c(1.),
        risk_free_rate: c(0.),
        is_call: true,
    };
    let call = price_choi_sum_of_bsm_basket_option(&spec);
    spec.is_call = false;
    let put = price_choi_sum_of_bsm_basket_option(&spec);
    assert_close(
        call.price.val,
        4.634_316_067_668_45,
        1e-12,
        "Gaussian interval",
    );
    assert_close(call.price.val - put.price.val, 3., 1e-13, "interval parity");
    for (i, d) in [
        0.789_731_190_353_94,
        -0.826_827_388_047_17,
        0.800_343_218_083_99,
    ]
    .into_iter()
    .enumerate()
    {
        assert_close(call.deltas[i].val, d, 1e-12, "tilted exercise interval");
        assert_close(
            call.deltas[i].val - put.deltas[i].val,
            spec.weights[i].val,
            1e-14,
            "delta parity",
        );
    }
    assert_close(
        call.price.d2[0][0],
        call.deltas[0].d1[0],
        1e-13,
        "moving gamma",
    );
}

#[test]
fn levy_anticorrelated_variance_preserves_the_second_moment_after_linear_cancellation() {
    use ql_ad::Dual2;
    let c = Dual2::<1>::from_value;
    // At equal opposite shocks, second moment / mean² = cosh(sigma²).
    // For narrow widths ATM price tends to 100 phi(0) sigma²/sqrt(2).
    let leading = 100. * ql_math::norm_pdf(0.) / 2f64.sqrt();
    for sigma in [1e-8, 1e-20, 1e-100] {
        let v = Dual2::variable(sigma, 0);
        let x = LevyBasketEngine::price_basket(
            &[c(100.); 2],
            &[c(0.5); 2],
            &[v; 2],
            &[c(0.); 2],
            &[vec![c(1.), c(-1.)], vec![c(-1.), c(1.)]],
            c(100.),
            c(0.),
            c(1.),
            true,
        );
        assert_close(x.val / (sigma * sigma), leading, 1e-12, "cosh time value");
        assert_close(x.d1[0] / sigma, 2. * leading, 1e-12, "vega");
        assert_close(x.d2[0][0], 2. * leading, 1e-12, "volga");
    }
}

#[test]
fn active_exchange_keeps_a_subtick_weighted_cash_gap() {
    // (10^8−1)(10^8+1) rounds up by exactly one before subtraction.
    let c = Dual::<1>::from_value;
    let s = ChoiSumOfBsmBasketSpec {
        spots: vec![c(1e8 - 1.), c(1e16)],
        weights: vec![c(1e8 + 1.), c(-1.)],
        vols: vec![c(1e-20); 2],
        div_yields: vec![c(0.); 2],
        correlation_matrix: vec![vec![c(1.), c(0.)], vec![c(0.), c(1.)]],
        strike: Dual::variable(0., 0),
        risk_free_rate: c(0.),
        expiry: c(1.),
        is_call: false,
    };
    let value = price_choi_sum_of_bsm_basket_option(&s);
    assert_eq!(value.price.into_parts(), (1., [1.]));
    assert_eq!(value.deltas[0].val, -(1e8 + 1.));
    assert_eq!(value.deltas[1].val, 1.);
    let p = LevyBasketEngine::price_basket(
        &s.spots,
        &s.weights,
        &s.vols,
        &s.div_yields,
        &s.correlation_matrix,
        c(-0.5),
        c(0.),
        c(1.),
        false,
    );
    assert_eq!(p.val, 0.5);
    // Both signs of the product residual must survive the wrapper.
    let mut quote = spread_report(0.);
    quote.long_leg_weight = 1e8 - 1.;
    quote.short_leg_weights = vec![1., 0.];
    quote.short_leg_vols.fill(1e-20);
    quote.long_leg_vol = 1e-20;
    for (forward, k, expected, delta) in [(1e8 + 1., -0.5, 0., 0.), (1e8 - 1., 0.5, 0.5, -1.)] {
        quote.long_leg_forward = forward;
        quote.short_leg_forwards[0] = forward * quote.long_leg_weight;
        quote.strike = k;
        let p = evaluate_choi_li_deng_multi_asset_spread_basket(&quote);
        assert_eq!(p.choi_gauss_hermite_price, expected);
        assert_eq!(p.li_deng_zhou_second_order_price, expected);
        assert_eq!(p.kirk_moment_matching_price, expected);
        assert_eq!(p.composite_short_leg_delta, delta);
    }
}

#[test]
fn one_short_exchange_retains_the_last_correlation_tick_at_small_width() {
    let v = 1e-20;
    let rho = 1f64.next_down();
    let x = price_li_deng_zhou_multi_spread_option(&LiDengZhouMultiSpreadSpec {
        long_spot: 100.,
        long_vol: v,
        long_div_yield: 0.,
        short_spots: vec![100.],
        short_weights: vec![1.],
        short_vols: vec![v],
        short_div_yields: vec![0.],
        correlation_matrix: vec![vec![1., rho], vec![rho, 1.]],
        strike: 0.,
        expiry: 1.,
        risk_free_rate: 0.,
        is_call: true,
    });
    let exchange = black76_undiscounted(100., 100., v * (2. * (1. - rho)).sqrt(), 1., true);
    assert_close(x.price / exchange, 1., 2e-15, "narrow one-short exchange");
}

#[test]
fn unheld_volatility_does_not_change_the_levy_second_moment() {
    let price = LevyBasketEngine::price_basket(
        &[100.; 2],
        &[1., 0.],
        &[0.2, 30.],
        &[0.; 2],
        &[vec![1., 0.], vec![0., 1.]],
        100.,
        0.,
        1.,
        true,
    );
    assert_close(
        price,
        black76_undiscounted(100., 100., 0.2, 1., true),
        1e-14,
        "unused volatility",
    );
}

#[test]
fn spread_basket_exchange_shares_the_prepaid_law_and_rejects_transverse_tie_risk() {
    let c = Dual::<1>::from_value;
    let active = Dual::variable(1., 0);
    let mut at = SpreadOptionScalarSpec {
        strike: c(0.),
        rate: c(0.05),
        expiry: c(52.),
        ..spread(c(100.), active)
    };
    assert!(basket(at).val.is_nan());
    at.correlation = c(1.);
    assert_eq!(basket(at).into_parts(), (0., [0.]));
    at.div_yield1 = Dual::variable(0.01, 0);
    at.div_yield2 = c(0.01f64.next_up());
    let p = basket(at);
    let f = 100. * (-0.52f64).exp();
    let expected = -f * (-52. * (0.01f64.next_up() - 0.01)).exp_m1();
    assert_close(p.val / expected, 1., 2e-15, "prepaid difference");
    assert_close(p.d[0] / (-52. * f), 1., 2e-15, "prepaid sensitivity");
}

#[test]
fn active_strike_keeps_the_exchange_delta_and_its_mixed_risk() {
    use ql_ad::{Dual2, Jet1};
    use ql_vol::{TwoAssetLaw, TwoAssetModel};
    let c = Dual2::<2>::from_value;
    let rho = Dual2::variable(1_f64.next_down(), 0);
    let s = ChoiSumOfBsmBasketSpec {
        spots: vec![c(100.); 2],
        weights: vec![c(1.), c(-1.)],
        vols: vec![c(0.2); 2],
        div_yields: vec![c(0.); 2],
        correlation_matrix: vec![vec![c(1.), rho], vec![rho, c(1.)]],
        strike: Dual2::variable(0., 1),
        risk_free_rate: c(0.),
        expiry: c(1.),
        is_call: true,
    };
    let p = price_choi_sum_of_bsm_basket_option(&s);
    let width = ((c(1.) - rho) * 2.).sqrt() * 0.2;
    let delta = (width * 0.5).norm_cdf();
    let slope = -ql_math::norm_pdf(0.) / (100. * width.val);
    assert_eq!(p.deltas[0].val, delta.val);
    assert_close(
        p.deltas[0].d1[0] / delta.d1[0],
        1.,
        2e-15,
        "delta vs correlation",
    );
    assert_close(
        p.deltas[0].d2[0][0] / delta.d2[0][0],
        1.,
        2e-15,
        "delta curvature",
    );
    assert_close(p.deltas[0].d1[1] / slope, 1., 2e-15, "delta vs strike");

    type J = Jet1<Jet1<Dual2<1>>>;
    let c = J::from_f64;
    let law = TwoAssetLaw {
        means: [c(47.), c(94.)],
        weights: [c(2.), c(-1.)],
        annual_vols: [c(0.2); 2],
        correlation: c(0.75),
        spread: c(0.),
        expiry: 1.,
        model: TwoAssetModel::ShiftedLognormal {
            shifts: [c(3.), c(6.)],
        },
    };
    // Under the first asset tilt, invert 2 sinh(D/2) at the origin,
    // where D is log(X/Y). The common log midpoint is independent.
    let k = J::variable(Jet1::variable(Dual2::variable(0., 0)));
    let (_, m) = law
        .price_with_tilted_probabilities(k, true, false, Default::default())
        .unwrap();
    let fourth = 2.642_904_332_919_059_3e-6;
    assert_close(m[0].dv.dv.d2[0][0] / fourth, 1., 2e-14, "cash order four");
    assert_close(m[1].dv.dv.d2[0][0] / fourth, -1., 2e-14, "opposite tilt");
}

#[test]
fn tilted_probabilities_keep_small_mean_shifts_and_rescale_wide_exposures() {
    use ql_vol::{TwoAssetLaw, TwoAssetModel};
    let c = Dual::<1>::from_value;
    for (v, w, k) in [(1e-8, 1e-8, 5e-10), (30., 0., 0.)] {
        let law = TwoAssetLaw {
            means: [Dual::variable(100., 0), c(100.)],
            weights: [c(1.), c(-1.)],
            annual_vols: [c(v), c(w)],
            correlation: c(0.),
            spread: c(0.),
            expiry: 1.,
            model: TwoAssetModel::ShiftedLognormal { shifts: [c(0.); 2] },
        };
        let (p, m) = law
            .price_with_tilted_probabilities(c(k), true, false, Default::default())
            .unwrap();
        assert_close(m[0].val, p.option_rate.d[0], 1e-13, "tilted probability");
    }
}

#[test]
fn weighted_choi_exchange_carries_subtick_dividend_differences() {
    let c = Dual::<1>::from_value;
    let q = 0.01_f64;
    for t in [1., 52.] {
        let p = price_choi_sum_of_bsm_basket_option(&ChoiSumOfBsmBasketSpec {
            spots: vec![c(80.), c(200.)],
            weights: vec![c(1.25), c(-0.5)],
            vols: vec![c(0.2); 2],
            div_yields: vec![Dual::variable(q, 0), c(q.next_up())],
            correlation_matrix: vec![vec![c(1.); 2]; 2],
            strike: c(0.),
            risk_free_rate: c(0.05),
            expiry: c(t),
            is_call: true,
        });
        let f = 100. * (-q * t).exp();
        let gap = -f * (-t * (q.next_up() - q)).exp_m1();
        assert_close(p.price.val / gap, 1., 2e-15, "weighted prepaid gap");
        assert_close(
            p.price.d[0] / (-t * f),
            1.,
            2e-15,
            "weighted prepaid sensitivity",
        );
    }
}

#[test]
fn thin_gate_respects_the_tilted_density_peak() {
    // At the asset tilt the gate is attained with probability Phi(39-.91*70).
    // Both the unexercised asset and the cash term are below Phi(-35).
    let p = TwoAssetCorrelationEngine::price(
        3.905_f64.exp(),
        1.,
        1.,
        1.,
        0.,
        0.,
        0.,
        0.1,
        70.,
        -0.91,
        1.,
        true,
    );
    assert_close(p / ql_math::norm_cdf(-24.7), 1., 1e-12, "tilted gate tail");
}

#[test]
fn rainbow_spot_correlation_hessian_is_the_gradient_of_the_crossing_density() {
    use ql_ad::TapeVar;
    let c = TapeVar::from_f64;
    let u = 0.25;
    for r in [(-1_f64).next_up(), 1_f64.next_down()] {
        let guard = TapeScope::guard_with_hessian();
        let [a, rho] = TapeScope::with_active(|t| [t.input(1.), t.input(r)]);
        let price = |kind| {
            StulzRainbowEngine::price(
                a,
                c(1.),
                c(1.),
                c(0.03125),
                c(0.),
                c(0.),
                c(u),
                c(u),
                rho,
                c(1.),
                kind,
            )
        };
        let min = price(RainbowKind::CallOnMin);
        let max = price(RainbowKind::CallOnMax);
        let tape = guard.stop().unwrap();
        let mixed = |p| tape.value_grad_and_hessian(&p, &[a, rho]).2[0][1];
        // At equal levels and widths d(a phi(d))/da = phi(d)/2.
        let w = u * (2. * (1. - r)).sqrt();
        let eta = ((1. - r) * (1. + r)).sqrt();
        let b = u * ((1. + r) * 0.5).sqrt();
        let expected = u * u / w
            * ql_math::norm_pdf(0.5 * w)
            * (0.5 * ql_math::norm_cdf(b) + ql_math::norm_pdf(b) * (1. - r) / (w * eta));
        assert_close(mixed(min) / expected, 1., 1e-13, "min cross sensitivity");
        assert_close(mixed(max) / expected, -1., 1e-13, "max cross sensitivity");
    }
}

#[test]
fn two_live_assets_ignore_unheld_rows_and_net_fixed_cash_with_the_strike() {
    use ql_ad::TapeVar;
    let guard = TapeScope::guard_with_hessian();
    let [a, b] = TapeScope::with_active(|t| [t.input(100.), t.input(5.)]);
    let c = TapeVar::from_f64;
    let p = price_choi_sum_of_bsm_basket_option(&ChoiSumOfBsmBasketSpec {
        spots: vec![c(5.), a, b, c(100.)],
        weights: [0., 1., 1., -1.].map(c).to_vec(),
        vols: [28., 1., 0., 2.].map(c).to_vec(),
        div_yields: vec![c(0.); 4],
        correlation_matrix: (0..4)
            .map(|i| (0..4).map(|j| c(f64::from(i == j))).collect())
            .collect(),
        expiry: c(1.),
        risk_free_rate: c(0.),
        strike: c(15.),
        is_call: true,
    });
    let tape = guard.stop().unwrap();
    let (price, gradient, hessian) = tape.value_grad_and_hessian(&p.price, &[a, b]);
    // The cash row reduces the strike to 10. Independent conditioning
    // gives the following price, cash digital, and long gamma.
    assert_close(price, 66.452_288_905_944_28, 1e-12, "conditional PV");
    assert_eq!(p.deltas[0].val(), 0.);
    assert_close(gradient[0], p.deltas[1].val(), 1e-13, "long delta");
    assert_close(gradient[1], 0.684_519_366_450_686_5, 1e-13, "cash digital");
    assert_close(gradient[1], p.deltas[2].val(), 1e-13, "cash delta");
    assert_close(
        hessian[0][0],
        0.001_205_471_576_620_483,
        1e-14,
        "long gamma",
    );
}
