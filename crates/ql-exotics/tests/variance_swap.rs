use ql_ad::Dual2;
use ql_exotics::{
    VarianceSwapStrikeQuote, replicate_corridor_variance_swap_fair_strike, variance_swap_npv,
};

#[test]
fn variance_strike_curvature_disappears_for_a_zero_floating_leg() {
    for k in [0., f64::NAN, f64::INFINITY] {
        assert!(variance_swap_npv(1., k, 1., 1.).is_nan());
    }
    type D = Dual2<1>;
    let c = D::from_value;
    for (n, strike) in [(1., 1e-310), (1e100, 1e-200), (1e-200, 1e200)] {
        let x = variance_swap_npv(c(n), D::variable(strike, 0), c(0.), c(1.));
        assert_eq!(x.val, -0.5 * (n * strike));
        assert_eq!(x.d1, [-0.5 * n]);
        assert_eq!(x.d2, [[0.]]);
    }
}

#[test]
fn adjacent_corridor_endpoints_keep_the_premium_and_boundary_risk() {
    type D = Dual2<1>;
    let c = D::from_value;
    for (spot, vol) in [(1., 0.2), (1e-200, 0.2), (1e200, 0.2), (1., 4.)] {
        let quotes = [0.8, 1., 1.2].map(|x| VarianceSwapStrikeQuote {
            strike: c(x * spot),
            implied_vol: c(vol),
        });
        for k in [0.5, 0.9, 1., 1.1, 2.] {
            let lo = spot * k;
            let hi = lo.next_up();
            let gap = hi - lo;
            let value = replicate_corridor_variance_swap_fair_strike(
                c(spot),
                c(0.),
                c(0.),
                c(1.),
                c(spot),
                c(lo),
                c(lo) + D::variable(1., 0) * gap,
                &quotes,
            )
            .0;
            let premium = ql_vol::black76_undiscounted(1., k, vol, 1., k >= 1.);
            let expected = 2. * premium * (gap / lo) / k;
            assert!(
                (value.val / expected - 1.).abs() < 1e-12,
                "{spot:e} {k} {value:?}"
            );
            assert!((value.d1[0] / expected - 1.).abs() < 1e-12);
        }
    }
}

#[test]
fn a_remote_finite_lower_endpoint_has_the_zero_strike_limit() {
    let f = 1e200;
    let q = [0.8, 1.2].map(|x| VarianceSwapStrikeQuote {
        strike: x * f,
        implied_vol: 0.2,
    });
    let value = |lo| replicate_corridor_variance_swap_fair_strike(f, 0., 0., 1., f, lo, f, &q).0;
    assert_eq!(value(1e-260), value(0.));
    assert!(value(f64::NAN).is_nan());
}

#[test]
fn a_small_skew_has_a_measurable_variance_minus_gamma_basis() {
    use ql_exotics::{GammaSwapAndVarOptionSpec, price_gamma_swap_and_variance_option};
    type D = Dual2<1>;
    let c = D::from_value;
    let quote = 0.2_f64.next_up();
    let mut s = GammaSwapAndVarOptionSpec {
        spot: c(1.),
        rate: c(0.),
        div_yield: c(0.),
        expiry: c(1.),
        cut_strike: c(1.),
        variance_strike: c(0.04),
        quotes: vec![
            VarianceSwapStrikeQuote {
                strike: c(0.8),
                implied_vol: c(0.2),
            },
            VarianceSwapStrikeQuote {
                strike: c(1.2),
                implied_vol: D::variable(quote, 0),
            },
        ],
        heston: ql_models::HestonParams {
            v0: c(0.04),
            theta: c(0.04),
            kappa: c(0.),
            sigma_v: c(0.3),
            rho: c(0.),
        },
        is_variance_call: true,
    };
    // Integrate Black vega times (1−K)/K² with the right smile loading,
    // including the flat right wing, at F = T = 1.
    let slope = -0.02720783273155585;
    for cut in [0.5, 1., 1.5] {
        s.cut_strike = c(cut);
        let b = price_gamma_swap_and_variance_option(&s).variance_gamma_skew_spread;
        assert!((b.val / (quote - 0.2) - slope).abs() < 2e-15, "{b:?}");
        assert!((b.d1[0] - slope).abs() < 2e-15);
    }
    // With an enormous coefficient of variation, the lognormal approximation
    // tends to the upper bound E[V] even though Var(V) overflows.
    s.heston.sigma_v = c(1e200);
    let r = price_gamma_swap_and_variance_option(&s);
    assert_eq!(r.variance_option_price.val, 0.04);
}
