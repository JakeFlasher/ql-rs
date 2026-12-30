use ql_ad::{Dual2 as J, Real, TapeScope};
use ql_vol::{
    GarleanuPedersenPoteshmanDemandOptionConfig as Config, black_scholes_delta,
    evaluate_garleanu_pedersen_poteshman_demand_based_option_skew as quote,
};

fn close(value: f64, expected: f64) {
    assert!(
        (value - expected).abs() <= 5e-12 * expected.abs(),
        "{value:e} expected {expected:e}"
    );
}

#[test]
fn the_atm_mark_anchors_the_four_strikes_and_preserves_their_spreads() {
    let report = quote(&Config::default());
    close(report.dealer_marginal_inventory_cost, 0.0176);
    close(report.demand_atm_volatility_shift, 0.034452);
    close(report.equilibrium_atm_implied_volatility, 0.199452);
    assert_eq!(
        report.demand_shifted_smile[2],
        report.equilibrium_atm_implied_volatility
    );
    for (v, reference) in report.demand_shifted_smile.into_iter().zip([
        0.23255513524789576,
        0.21294241613819594,
        0.199452,
        0.1901606813582139,
    ]) {
        close(v, reference);
    }
}

fn wing_delta(c: &Config<f64>, strike: f64, call: bool) -> f64 {
    let m = strike - 1.;
    let r = quote(c);
    let vol = r.equilibrium_atm_implied_volatility
        + c.fundamental_underlying_volatility * (0.35 * m * m - 0.18 * m)
        + r.demand_atm_volatility_shift * (0.6 + 0.4 * c.maturity_years) * (-8. * m).exp_m1();
    let delta = black_scholes_delta(1., strike, vol, c.maturity_years, 0., 0., call);
    close(delta, if call { 0.25 } else { -0.25 });
    vol
}

#[test]
fn skew_uses_the_nearest_strikes_at_their_own_forward_deltas() {
    // Direct 120-digit roots of Φ(d1)=0.75 and Φ(d1)=0.25. The first
    // case has a distant second call and the last has three valid puts.
    for (input, put, call, skew) in [
        (
            Config::default(),
            0.9345955790465861,
            1.0698967495768972,
            0.030892358791774186,
        ),
        (
            Config {
                fundamental_underlying_volatility: 0.00031622776601683794,
                end_user_net_put_demand: 0.002697784274910634,
                dealer_inventory_risk_aversion: 1.,
                unhedgeable_gamma_jump_variance: 1.,
                maturity_years: 10.,
            },
            0.9131901539578644,
            1.01160553867844,
            0.04262734714406589,
        ),
    ] {
        if input.maturity_years == 10. {
            // The closer valid call lies before an unavailable fixed grid node.
            assert!(quote(&input).demand_shifted_smile[3].is_nan());
        }
        let v = wing_delta(&input, put, false) - wing_delta(&input, call, true);
        close(v, skew);
        close(quote(&input).twenty_five_delta_put_call_skew, skew);
    }
}

#[test]
fn short_wings_coalesce_and_missing_wings_leave_the_atm_mark_intact() {
    for (maturity_years, expected) in [
        (0., 0.),
        (1e-200, 3.957520736798918e-102),
        (1e-30, 3.957520736798921e-17),
        (1., 0.1379187706946193),
        (1.5, 0.26493168402493364),
    ] {
        let c = Config {
            maturity_years,
            ..Config::default()
        };
        close(quote(&c).twenty_five_delta_put_call_skew, expected);
    }
    let no_demand = Config {
        end_user_net_put_demand: 0.,
        ..Config::default()
    };
    close(
        quote(&no_demand).twenty_five_delta_put_call_skew,
        0.0032566615144265584,
    );
    let flat = Config {
        fundamental_underlying_volatility: 0.,
        ..no_demand
    };
    assert_eq!(quote(&flat).twenty_five_delta_put_call_skew, 0.);
    for (fundamental_underlying_volatility, maturity_years) in [(1., 1.), (0.3, 30.)] {
        let c = Config {
            fundamental_underlying_volatility,
            maturity_years,
            ..Config::default()
        };
        let r = quote(&c);
        assert!(r.twenty_five_delta_put_call_skew.is_nan());
        assert_eq!(
            r.demand_shifted_smile[2],
            r.equilibrium_atm_implied_volatility
        );
        assert!(r.equilibrium_atm_implied_volatility.is_finite());
    }
}

fn shock<T: Real>(x: T) -> Config<T> {
    Config {
        fundamental_underlying_volatility: x + 0.165,
        end_user_net_put_demand: x * (-0.2) + 1.45,
        dealer_inventory_risk_aversion: x * 0.15 + 0.55,
        unhedgeable_gamma_jump_variance: x * 0.008 + 0.032,
        maturity_years: x * 0.19 + 0.25,
    }
}

#[test]
fn the_wing_strikes_move_with_the_live_quotes_in_forward_and_reverse_mode() {
    // Differentiate the two Black equations and the quoted volatilities together.
    let g = 0.21404070954747865;
    let h = 0.6103818752779225;
    let r = quote(&shock(J::<2>::variable(0., 0)));
    assert_eq!(
        r.demand_shifted_smile[2].into_parts(),
        r.equilibrium_atm_implied_volatility.into_parts()
    );
    let y = r.twenty_five_delta_put_call_skew;
    close(y.d1[0], g);
    close(y.d2[0][0], h);
    assert_eq!(y.d2[1], [0., 0.]);
    // 75-digit differentiation of the two implicitly defined strikes.
    let x = ql_ad::Jet1::<J<1>>::variable(J::variable(0., 0));
    let skew = quote(&shock(x)).twenty_five_delta_put_call_skew;
    close(skew.dv.d2[0][0], 0.31118955525812225);

    let guard = TapeScope::guard_with_hessian();
    let z = TapeScope::with_active(|g| g.input(0.));
    let input = shock(z);
    let y = quote(&input).twenty_five_delta_put_call_skew;
    let tape = guard.stop().unwrap();
    let (_, d, dd) = tape.value_grad_and_hessian(&y, &[z]);
    close(d[0], g);
    close(dd[0][0], h);
}

#[test]
fn the_flat_zero_volatility_limit_keeps_its_right_curvature() {
    let c = Config {
        fundamental_underlying_volatility: J::<1>::variable(0., 0),
        end_user_net_put_demand: J::zero(),
        dealer_inventory_risk_aversion: J::from_f64(0.55),
        unhedgeable_gamma_jump_variance: J::from_f64(0.032),
        maturity_years: J::from_f64(0.25),
    };
    let y = quote(&c).twenty_five_delta_put_call_skew;
    assert_eq!(y.val, 0.);
    assert_eq!(y.d1[0], 0.);
    // The skew is 2*0.18*z75*sqrt(t)*sigma^2 to second order.
    close(y.d2[0][0], 0.72 * 0.6744897501960817 * 0.5);
}

#[test]
fn a_missing_call_leaves_the_same_tape_as_an_immediately_missing_put() {
    let count = |vol| {
        let guard = TapeScope::guard_with_hessian();
        let sigma = TapeScope::with_active(|g| g.input(vol));
        let input = Config {
            fundamental_underlying_volatility: sigma,
            end_user_net_put_demand: Real::from_f64(1.45),
            dealer_inventory_risk_aversion: Real::from_f64(0.55),
            unhedgeable_gamma_jump_variance: Real::from_f64(0.032),
            maturity_years: Real::from_f64(1.),
        };
        let report = quote(&input);
        assert!(report.twenty_five_delta_put_call_skew.val().is_nan());
        let n = TapeScope::with_active(|g| g.ops.len());
        let tape = guard.stop().unwrap();
        let (_, grad, h) =
            tape.value_grad_and_hessian(&report.equilibrium_atm_implied_volatility, &[sigma]);
        assert_eq!(grad[0], 1.);
        assert_eq!(h[0][0], 0.);
        n
    };
    assert_eq!(count(1.), count(1.5));
}

#[test]
fn all_five_inputs_contribute_distinct_wing_risks() {
    let c = Config {
        fundamental_underlying_volatility: J::<5>::variable(0.165, 0),
        end_user_net_put_demand: J::variable(1.45, 1),
        dealer_inventory_risk_aversion: J::variable(0.55, 2),
        unhedgeable_gamma_jump_variance: J::variable(0.032, 3),
        maturity_years: J::variable(0.25, 4),
    };
    let f = quote(&c).twenty_five_delta_put_call_skew;
    for (i, (g, h)) in [
        (0.18243198074819498, 0.2582406730464226),
        (0.023144710593847194, 0.006147733168832175),
        (0.06101787338377896, 0.04272928590899056),
        (1.048744698783701, 12.622665026825827),
        (0.09839490694850872, 0.03383090457303295),
    ]
    .into_iter()
    .enumerate()
    {
        close(f.d1[i], g);
        close(f.d2[i][i], h);
    }
}

#[test]
fn adjacent_quotes_can_straddle_the_call_minimum_and_the_put_endpoint() {
    // At one year and zero demand the two call roots meet at
    // sigma=0.585828111707097685... . Adjacent floats are on opposite sides.
    let mut c = Config {
        fundamental_underlying_volatility: 0.5858281117070977,
        end_user_net_put_demand: 0.,
        maturity_years: 1.,
        ..Config::default()
    };
    assert!(quote(&c).twenty_five_delta_put_call_skew.is_nan());
    c.fundamental_underlying_volatility = c.fundamental_underlying_volatility.next_down();
    close(
        quote(&c).twenty_five_delta_put_call_skew,
        -0.10051392045885985,
    );
    let mut c = Config {
        fundamental_underlying_volatility: 0.,
        end_user_net_put_demand: 1.998488148729131,
        dealer_inventory_risk_aversion: 1.,
        unhedgeable_gamma_jump_variance: 1.,
        maturity_years: 0.25,
    };
    close(
        quote(&c).twenty_five_delta_put_call_skew,
        1.8419506325150645,
    );
    c.end_user_net_put_demand = c.end_user_net_put_demand.next_up();
    assert!(quote(&c).twenty_five_delta_put_call_skew.is_nan());
}

#[test]
fn the_far_call_root_at_the_search_endpoint_does_not_hide_the_near_call() {
    // At this level the second root rounds to K/F=17.
    let c = Config {
        fundamental_underlying_volatility: 0.020515835754267967,
        end_user_net_put_demand: 0.,
        maturity_years: 1.,
        ..Config::default()
    };
    let diff = wing_delta(&c, 0.9864319852047065, false) - wing_delta(&c, 1.014111589214385, true);
    close(diff, 0.00010210859982727633);
    close(quote(&c).twenty_five_delta_put_call_skew, diff);
}
