use ql_ad::{Dual2, Real, TapeScope};
use ql_credit::{
    GlassermanSuchintabandidCdoSpec as Factor, SheltonSaddlepointCdoSpec as Moments,
    TarashevZhuCdoMisspecificationSpec as Senior,
    evaluate_glasserman_suchintabandid_correlation_copula_cdo_tranche as factor,
    evaluate_shelton_semi_analytic_cdo_saddlepoint as moments,
    evaluate_tarashev_zhu_correlation_misspecification_cdo_tranche as senior,
    try_gaussian_lhp_expected_tranche_loss_fraction as gaussian,
};

fn close(value: f64, expected: f64, tol: f64) {
    assert!((value - expected).abs() <= tol, "{value:e} vs {expected:e}");
}
fn layer<T: Real>(p: T, rho: T, skew: T, a: T, d: T) -> Factor<T> {
    Factor {
        marginal_default_prob: p,
        asset_correlation: rho,
        systemic_factor_skewness: skew,
        attachment_point: a,
        detachment_point: d,
        loss_given_default: T::from_f64(0.6),
        maturity_years: T::from_f64(5.),
    }
}

#[test]
fn gaussian_reference_reproduces_the_lhp_and_the_binary_endpoints() {
    for (p, rho) in [(0., 0.24), (1., 0.3), (0.5, 0.), (0.5, 1.), (0.085, 0.24)] {
        for (a, d) in [(0., 1.), (0.03, 0.07), (0.6, 1.)] {
            let v = factor(&layer(p, rho, 0., a, d));
            close(v.expected_portfolio_loss, p * 0.6, 0.);
            close(
                v.expanded_tranche_loss_fraction,
                gaussian(p, 0.4, rho, a, d).unwrap(),
                1e-14,
            );
        }
    }
    // With p=1/2, Plackett's integral reduces to asin(ρ)/(2π).
    for rho in [0., 1e-24, 0.01, 0.5, 0.999999, 1.] {
        let v = factor(&layer(0.5, rho, 0., 0., 1.));
        let want = 0.6 * (rho.asin() / std::f64::consts::TAU).sqrt();
        close(v.portfolio_loss_volatility, want, 2e-13 * want);
    }
}

#[test]
fn systemic_skew_preserves_marginals_and_redistributes_layer_losses() {
    type D = Dual2<1>;
    let c = D::from_value;
    let quote = |a, d| factor(&layer(c(0.085), c(0.24), D::variable(0.45, 0), c(a), c(d)));
    // Conditional integration against φ(x)(1+γH₃(x)/6), shifting the
    // asset threshold to keep the portfolio PD fixed to first order.
    use ql_math::{gauss_kronrod_integrate, inv_norm_cdf, norm_cdf, norm_pdf};
    let (b, s) = (0.24_f64.sqrt(), 0.76_f64.sqrt());
    let z = inv_norm_cdf(0.085);
    let pool = |x: f64| 0.6 * norm_cdf((z - b * x) / s);
    let response = |x: f64| 0.6 * norm_pdf((z - b * x) / s) / s;
    let h3 = |x: f64| x * (x * x - 3.) / 6.;
    let cut = |k: f64| (z - s * inv_norm_cdf(k / 0.6)) / b;
    let average = |f: &dyn Fn(f64) -> f64| {
        [-12., cut(0.07), cut(0.03), 12.]
            .windows(2)
            .map(|w| {
                gauss_kronrod_integrate(|x| norm_pdf(x) * f(x), w[0], w[1], 1e-14, 2048).unwrap()
            })
            .sum::<f64>()
    };
    let dz = -average(&|x| h3(x) * pool(x)) / average(&response);
    let payoff = |x| ((pool(x) - 0.03) / 0.04).clamp(0., 1.);
    let skew_risk = average(&|x| {
        let moving = if (0.03..0.07).contains(&pool(x)) {
            dz * response(x) / 0.04
        } else {
            0.
        };
        payoff(x) * h3(x) + moving
    });
    let var_risk = average(&|x| {
        let centered = pool(x) - 0.085 * 0.6;
        centered * (centered * h3(x) + 2. * dz * response(x))
    });
    let v = quote(0.03, 0.07);
    let loss = v.expanded_tranche_loss_fraction;
    close(loss.val, average(&payoff) + 0.45 * skew_risk, 2e-13);
    close(loss.d1[0], skew_risk, 2e-13);
    let variance = v.portfolio_loss_volatility * v.portfolio_loss_volatility;
    close(variance.d1[0], var_risk, 2e-15);
    close(variance.d2[0][0], 0., 2e-15);
    let mut total = c(0.);
    for pair in [0., 0.03, 0.07, 0.15, 0.6, 1.].windows(2) {
        total += quote(pair[0], pair[1]).expanded_tranche_loss_fraction * (pair[1] - pair[0]);
    }
    close(total.val, 0.085 * 0.6, 2e-13);
    close(total.d1[0], 0., 2e-14);
    // A signed density perturbation can fail for a particular tranche.
    let bad = factor(&layer(0.2, 0.3, 0.4, 0.4, 0.8));
    assert!(bad.expanded_tranche_loss_fraction.is_nan() && bad.fair_tranche_spread_bps.is_nan());
}

#[test]
fn a_thin_layer_uses_the_factor_exceedance_and_its_live_risk() {
    let a = 0.03_f64;
    let rho = 0.24_f64;
    let x = ql_math::inv_norm_cdf(0.085);
    let z = (x - (1. - rho).sqrt() * ql_math::inv_norm_cdf(a / 0.6)) / rho.sqrt();
    let want =
        ql_math::norm_cdf(z) + 0.45 * (rho * (x * x - 1.) + 1. - z * z) * ql_math::norm_pdf(z) / 6.;
    let quote = |r| factor(&layer(0.085, r, 0.45, a, a.next_up())).expanded_tranche_loss_fraction;
    close(quote(rho), want, 2e-13);
    let guard = TapeScope::guard_with_hessian();
    let r = TapeScope::with_active(|g| g.input(rho));
    let c = ql_ad::TapeVar::from_f64;
    let v = factor(&layer(c(0.085), r, c(0.45), c(a), c(a.next_up())));
    let tape = guard.stop().unwrap();
    let (_, g, h) = tape.value_grad_and_hessian(&v.expanded_tranche_loss_fraction, &[r]);
    let dx = 1e-4;
    close(g[0], (quote(rho + dx) - quote(rho - dx)) / (2. * dx), 1e-7);
    close(
        h[0][0],
        (quote(rho + dx) - 2. * want + quote(rho - dx)) / (dx * dx),
        2e-5,
    );
}

fn loss(mean: f64, sigma: f64, skew: f64, a: f64, d: f64) -> Moments<f64> {
    Moments {
        expected_portfolio_loss: mean,
        portfolio_loss_volatility: sigma,
        portfolio_loss_skewness: skew,
        attachment_point: a,
        detachment_point: d,
        maturity_years: 5.,
    }
}

#[test]
fn deterministic_and_vanishing_width_losses_preserve_the_actual_strikes() {
    for (m, want) in [(0., 0.), (0.05, 0.5), (0.1, 1.)] {
        let v = moments(&loss(m, 0., 0., 0.03, 0.07));
        close(v.gaussian_baseline_tranche_loss, want, 1e-15);
        close(v.saddlepoint_tranche_loss, want, 1e-15);
        assert_eq!(v.saddlepoint_skew_surcharge_bps, 0.);
    }
    let a = 0.06_f64;
    for d in [a, a.next_up()] {
        let v = moments(&loss(0.04, 0.02, 0., a, d));
        close(v.gaussian_baseline_tranche_loss, 0.15865525393145707, 2e-15);
        assert_eq!(v.gaussian_baseline_tranche_loss, v.saddlepoint_tranche_loss);
        assert_eq!(v.saddlepoint_skew_surcharge_bps, 0.);
    }
}

#[test]
fn moment_surcharge_is_a_signed_difference_of_like_running_quotes() {
    let v = moments(&loss(0.03, 0.032, 1.15, 0.06, 0.1));
    let quote = |l: f64| 2000. * l / (1. - 0.5 * l);
    close(v.gaussian_baseline_tranche_loss, 0.07092021324143018, 3e-15);
    close(v.saddlepoint_tranche_loss, 0.0956450162946755, 3e-15);
    close(
        v.saddlepoint_tranche_spread_bps,
        quote(v.saddlepoint_tranche_loss),
        1e-12,
    );
    close(
        v.saddlepoint_skew_surcharge_bps,
        quote(v.saddlepoint_tranche_loss) - quote(v.gaussian_baseline_tranche_loss),
        1e-12,
    );
    let neg = moments(&loss(0.04, 0.02, -0.25, 0.06, 0.10));
    assert!(neg.saddlepoint_skew_surcharge_bps < 0.);
    let invalid = moments(&loss(0.05, 0.01, -1., 0.08, 0.09));
    assert!(invalid.saddlepoint_tranche_loss.is_nan());
    let mut spec = loss(0.04, 0.02, 0., 0.06, 0.1);
    spec.maturity_years = 0.;
    let expired = moments(&spec);
    assert!(
        expired.saddlepoint_tranche_loss > 0. && expired.saddlepoint_tranche_spread_bps.is_nan()
    );
}

#[test]
fn one_time_senior_premium_is_not_an_inferred_correlation_bias() {
    let mut s = Senior {
        portfolio_default_probability: 0.045,
        equicorrelation_parameter: 0.28,
        correlation_heterogeneity_dispersion: 0.,
        systemic_tail_kurtosis_excess: 0.,
        senior_tranche_attachment: 0.12,
    };
    let v = senior(&s);
    close(
        v.gaussian_equicorrelation_spread_bps,
        17.121443311500064,
        1e-11,
    );
    assert_eq!(v.correlation_dispersion_bias_bps, 0.);
    assert_eq!(v.tail_specification_error_bps, 0.);
    assert_eq!(
        v.corrected_senior_tranche_spread_bps,
        v.gaussian_equicorrelation_spread_bps
    );
    s.correlation_heterogeneity_dispersion = 0.14;
    s.systemic_tail_kurtosis_excess = 0.85;
    let v = senior(&s);
    assert!(
        v.correlation_dispersion_bias_bps.is_nan()
            && v.tail_specification_error_bps.is_nan()
            && v.corrected_senior_tranche_spread_bps.is_nan()
    );
    s.senior_tranche_attachment = 0.6;
    assert_eq!(senior(&s).gaussian_equicorrelation_spread_bps, 0.);
    s.senior_tranche_attachment = 0.12;
    s.portfolio_default_probability = 0.;
    assert_eq!(senior(&s).gaussian_equicorrelation_spread_bps, 0.);
}

#[test]
fn thin_moment_layer_has_live_digital_delta_and_width_risk() {
    type D = Dual2<2>;
    let c = D::from_value;
    let v = moments(&Moments {
        expected_portfolio_loss: D::variable(0.04, 0),
        portfolio_loss_volatility: c(0.02),
        portfolio_loss_skewness: c(0.),
        attachment_point: c(0.06),
        detachment_point: D::variable(0.06, 1),
        maturity_years: c(5.),
    })
    .saddlepoint_tranche_loss;
    let density = ql_math::norm_pdf(1.) / 0.02;
    close(v.d1[0], density, 2e-13);
    close(v.d1[1], -0.5 * density, 2e-13);
    close(v.d2[1][1], density / (3. * 0.02), 2e-12);
    // A nonnegative pool with zero mean cannot have positive variance.
    let bad = moments(&loss(0., 1e-200, 0., 0.03, 0.07));
    assert!(bad.gaussian_baseline_tranche_loss.is_nan());
}

#[test]
fn loss_volatility_survives_when_its_variance_underflows() {
    // Independent 96-node integration of the scaled joint-normal density.
    let rare = factor(&layer(1e-250, 0.5, 0., 0., 1.));
    close(
        rare.portfolio_loss_volatility / 4.737464268001081e-168,
        1.,
        2e-12,
    );
    let mut zero = layer(0.085, 0.24, 100., 0., 0.07);
    zero.loss_given_default = 0.;
    let v = factor(&zero);
    assert_eq!(
        (
            v.portfolio_loss_volatility,
            v.expanded_tranche_loss_fraction
        ),
        (0., 0.)
    );
}
