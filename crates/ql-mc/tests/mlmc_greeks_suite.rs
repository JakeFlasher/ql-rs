use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
use ql_math::{PhiloxRng, norm_cdf, norm_pdf};
use ql_mc::{
    GbmBasketMlmcSpec, GbmScheme, HestonMlmcSpec, MlmcConfig, MlmcDiscontinuousMethod,
    MlmcFixedAllocation, MlmcGreekTarget, MlmcGreeksError, MlmcPayoff, try_adaptive_mlmc_greek_gbm,
    try_estimate_mlmc_rates, try_estimate_mlmc_rates_heston, try_price_and_greeks_gbm_mlmc,
    try_price_and_greeks_heston_mlmc, try_price_gbm_mlmc_real,
};
use ql_models::{CosHestonEngine, HestonParams};
use ql_vol::{black_scholes_delta, black_scholes_price};

// ---------------------------------------------------------------------------
// Closed-form analytical oracles (Black-Scholes & Reiner-Rubinstein)
// ---------------------------------------------------------------------------

struct AnalyticalGreeks {
    price: f64,
    delta: f64,
    gamma: f64,
    vega: f64,
}

fn bs_european_oracle(
    spot: f64,
    strike: f64,
    vol: f64,
    t: f64,
    rate: f64,
    div: f64,
    is_call: bool,
) -> AnalyticalGreeks {
    let price = black_scholes_price(spot, strike, vol, t, rate, div, is_call);
    let delta = black_scholes_delta(spot, strike, vol, t, rate, div, is_call);
    let sqrt_t = t.sqrt();
    let d1 = ((spot / strike).ln() + (rate - div + 0.5 * vol * vol) * t) / (vol * sqrt_t);
    let disc_q = (-div * t).exp();
    let pdf_d1 = norm_pdf(d1);
    let gamma = disc_q * pdf_d1 / (spot * vol * sqrt_t);
    let vega = spot * disc_q * pdf_d1 * sqrt_t;
    AnalyticalGreeks {
        price,
        delta,
        gamma,
        vega,
    }
}

#[allow(clippy::too_many_arguments)]
fn bs_digital_price_generic<T: Real>(
    spot: T,
    strike: T,
    vol: T,
    t: T,
    rate: T,
    div: T,
    payout: T,
    is_call: bool,
) -> T {
    let sqrt_t = t.sqrt();
    let d2 = ((spot / strike).ln() + (rate - div - vol * vol * 0.5) * t) / (vol * sqrt_t);
    let prob = if is_call {
        d2.norm_cdf()
    } else {
        (-d2).norm_cdf()
    };
    payout * (-rate * t).exp() * prob
}

#[allow(clippy::too_many_arguments)]
fn bs_digital_oracle(
    spot: f64,
    strike: f64,
    vol: f64,
    t: f64,
    rate: f64,
    div: f64,
    payout: f64,
    is_call: bool,
) -> AnalyticalGreeks {
    let sqrt_t = t.sqrt();
    let d1 = ((spot / strike).ln() + (rate - div + 0.5 * vol * vol) * t) / (vol * sqrt_t);
    let d2 = d1 - vol * sqrt_t;
    let df = (-rate * t).exp();
    let sign = if is_call { 1.0 } else { -1.0 };
    let price = payout * df * norm_cdf(sign * d2);
    let pdf_d2 = norm_pdf(d2);
    let delta = sign * payout * df * pdf_d2 / (spot * vol * sqrt_t);
    let gamma = -sign * payout * df * pdf_d2 * d1 / (spot * spot * vol * vol * t);
    let vega = -sign * payout * df * pdf_d2 * d1 / vol;

    // Cross-verify analytical formulas against Dual2 differentiation of the closed-form price.
    let s_d2 = Dual2::<2>::variable(spot, 0);
    let v_d2 = Dual2::<2>::variable(vol, 1);
    let jet = bs_digital_price_generic(
        s_d2,
        Dual2::from_value(strike),
        v_d2,
        Dual2::from_value(t),
        Dual2::from_value(rate),
        Dual2::from_value(div),
        Dual2::from_value(payout),
        is_call,
    );
    assert!((price - jet.val).abs() < 1e-13);
    assert!((delta - jet.d1[0]).abs() < 1e-12);
    assert!((gamma - jet.d2[0][0]).abs() < 1e-12);
    assert!((vega - jet.d1[1]).abs() < 1e-12);

    AnalyticalGreeks {
        price,
        delta,
        gamma,
        vega,
    }
}

/// Complete Reiner--Rubinstein (1991) / Haug closed-form continuous knock-out barrier formula,
/// generic in `<T: Real>` so `Dual2` delivers exact analytical Delta, Gamma, and Vega.
#[allow(clippy::too_many_arguments)]
fn reiner_rubinstein_knockout_generic<T: Real>(
    spot: T,
    strike: T,
    barrier: T,
    vol: T,
    t: T,
    rate: T,
    div: T,
    is_call: bool,
    is_down: bool,
) -> T {
    if (is_down && spot.val() <= barrier.val()) || (!is_down && spot.val() >= barrier.val()) {
        return T::zero();
    }
    let b = rate - div;
    let v2 = vol * vol;
    let sqrt_t = t.sqrt();
    let v_st = vol * sqrt_t;
    let mu = (b - v2 * 0.5) / v2;
    let exp_b = (-div * t).exp();
    let exp_r = (-rate * t).exp();
    let h_over_s = barrier / spot;
    let pow_2mu = h_over_s.pow(mu * 2.0);
    let pow_2mu2 = h_over_s.pow((mu + T::one()) * 2.0);

    let x1 = (spot / strike).ln() / v_st + (mu + T::one()) * v_st;
    let x2 = (spot / barrier).ln() / v_st + (mu + T::one()) * v_st;
    let y1 = ((barrier * barrier) / (spot * strike)).ln() / v_st + (mu + T::one()) * v_st;
    let y2 = (barrier / spot).ln() / v_st + (mu + T::one()) * v_st;

    let term_a = |phi: f64| -> T {
        (spot * exp_b * (x1 * phi).norm_cdf() - strike * exp_r * ((x1 - v_st) * phi).norm_cdf())
            * phi
    };
    let term_b = |phi: f64| -> T {
        (spot * exp_b * (x2 * phi).norm_cdf() - strike * exp_r * ((x2 - v_st) * phi).norm_cdf())
            * phi
    };
    let term_c = |phi: f64, eta: f64| -> T {
        (spot * exp_b * pow_2mu2 * (y1 * eta).norm_cdf()
            - strike * exp_r * pow_2mu * ((y1 - v_st) * eta).norm_cdf())
            * phi
    };
    let term_d = |phi: f64, eta: f64| -> T {
        (spot * exp_b * pow_2mu2 * (y2 * eta).norm_cdf()
            - strike * exp_r * pow_2mu * ((y2 - v_st) * eta).norm_cdf())
            * phi
    };

    let k_gt_h = strike.val() > barrier.val();
    match (is_call, is_down) {
        // Down-and-Out Call (phi = +1, eta = +1)
        (true, true) => {
            if k_gt_h {
                term_a(1.0) - term_c(1.0, 1.0)
            } else {
                term_b(1.0) - term_d(1.0, 1.0)
            }
        }
        // Up-and-Out Call (phi = +1, eta = -1)
        (true, false) => {
            if k_gt_h {
                T::zero()
            } else {
                term_a(1.0) - term_b(1.0) + term_c(1.0, -1.0) - term_d(1.0, -1.0)
            }
        }
        // Down-and-Out Put (phi = -1, eta = +1)
        (false, true) => {
            if k_gt_h {
                term_a(-1.0) - term_b(-1.0) + term_c(-1.0, 1.0) - term_d(-1.0, 1.0)
            } else {
                T::zero()
            }
        }
        // Up-and-Out Put (phi = -1, eta = -1)
        (false, false) => {
            if k_gt_h {
                term_b(-1.0) - term_d(-1.0, -1.0)
            } else {
                term_a(-1.0) - term_c(-1.0, -1.0)
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn reiner_rubinstein_oracle(
    spot: f64,
    strike: f64,
    barrier: f64,
    vol: f64,
    t: f64,
    rate: f64,
    div: f64,
    is_call: bool,
    is_down: bool,
) -> AnalyticalGreeks {
    let jet = reiner_rubinstein_knockout_generic(
        Dual2::<2>::variable(spot, 0),
        Dual2::from_value(strike),
        Dual2::from_value(barrier),
        Dual2::<2>::variable(vol, 1),
        Dual2::from_value(t),
        Dual2::from_value(rate),
        Dual2::from_value(div),
        is_call,
        is_down,
    );
    // Cross-check Dual2 oracle against central finite differences of the closed-form price.
    let eval = |s: f64, v: f64| {
        reiner_rubinstein_knockout_generic(s, strike, barrier, v, t, rate, div, is_call, is_down)
    };
    let hs = 1e-4 * spot;
    let hv = 1e-5;
    let fd_delta = (eval(spot + hs, vol) - eval(spot - hs, vol)) / (2.0 * hs);
    let fd_gamma = (eval(spot + hs, vol) - 2.0 * jet.val + eval(spot - hs, vol)) / (hs * hs);
    let fd_vega = (eval(spot, vol + hv) - eval(spot, vol - hv)) / (2.0 * hv);
    assert!((jet.d1[0] - fd_delta).abs() < 1e-6 * fd_delta.abs().max(1.0));
    assert!((jet.d2[0][0] - fd_gamma).abs() < 1e-5 * fd_gamma.abs().max(1.0));
    assert!((jet.d1[1] - fd_vega).abs() < 1e-6 * fd_vega.abs().max(1.0));
    AnalyticalGreeks {
        price: jet.val,
        delta: jet.d1[0],
        gamma: jet.d2[0][0],
        vega: jet.d1[1],
    }
}

fn assert_within_3se(label: &str, est: f64, se: f64, truth: f64, bias_floor: f64) {
    let diff = (est - truth).abs();
    let bound = 3.0 * se + bias_floor;
    assert!(
        diff <= bound,
        "{label}: est={est:.8} vs truth={truth:.8} (diff={diff:.3e} > 3*SE+floor={bound:.3e}, SE={se:.3e})"
    );
}

// ---------------------------------------------------------------------------
// 1. Black-Scholes Closed-Form Oracles (European & Digital)
// ---------------------------------------------------------------------------

#[test]
fn black_scholes_european_call_and_put_greeks_oracle() {
    let (s0, k, vol, t, r, q) = (100.0, 102.0, 0.22, 1.0, 0.04, 0.015);
    let cfg = MlmcConfig {
        tolerance: 0.04,
        max_level: 5,
        min_samples: 256,
        seed: 1001,
    };

    for (is_call, scheme) in [
        (true, GbmScheme::AntitheticMilstein),
        (false, GbmScheme::AntitheticMilstein),
        (true, GbmScheme::ExactLogEuler),
    ] {
        let spec = GbmBasketMlmcSpec::single_asset(s0, vol, q, r, t, 4, scheme);
        let payoff = if is_call {
            MlmcPayoff::EuropeanCall { strike: k }
        } else {
            MlmcPayoff::EuropeanPut { strike: k }
        };
        let res = try_price_and_greeks_gbm_mlmc(
            &spec,
            &payoff,
            MlmcDiscontinuousMethod::PathwiseAndFirstStepLrm,
            &cfg,
        )
        .unwrap();
        let oracle = bs_european_oracle(s0, k, vol, t, r, q, is_call);
        let tag = format!("BS European call={is_call} scheme={scheme:?}");
        assert_within_3se(
            &format!("{tag} price"),
            res.price.value,
            res.price.standard_error,
            oracle.price,
            0.02,
        );
        assert_within_3se(
            &format!("{tag} delta"),
            res.delta.value,
            res.delta.standard_error,
            oracle.delta,
            0.003,
        );
        assert_within_3se(
            &format!("{tag} gamma"),
            res.gamma.value,
            res.gamma.standard_error,
            oracle.gamma,
            0.001,
        );
        assert_within_3se(
            &format!("{tag} vega"),
            res.vega.value,
            res.vega.standard_error,
            oracle.vega,
            0.15,
        );
        assert_eq!(res.deltas.len(), 1);
        assert_eq!(res.gammas.len(), 1);
        assert_eq!(res.vegas.len(), 1);
        assert_eq!(res.deltas[0], res.delta.value);
        assert_eq!(res.gammas[0], res.gamma.value);
        assert_eq!(res.vegas[0], res.vega.value);
    }
}

#[test]
fn narrow_gbm_terminal_prices_and_greeks_keep_the_exercise_branch() {
    let cfg = MlmcConfig {
        max_level: 1,
        min_samples: 4096,
        seed: 4,
        tolerance: 1.,
    };
    let alloc = MlmcFixedAllocation {
        samples_per_level: vec![256, 8],
        seed: 4,
    };
    let spot = 100.;
    for scheme in [
        GbmScheme::ExactLogEuler,
        GbmScheme::EulerMaruyama,
        GbmScheme::AntitheticMilstein,
    ] {
        for vol in [1e-12, 1e-18] {
            let spec = GbmBasketMlmcSpec::single_asset(spot, vol, 0., 0., 1., 4, scheme);
            let method = MlmcDiscontinuousMethod::PathwiseAndFirstStepLrm;
            let payoff = MlmcPayoff::EuropeanCall { strike: spot };
            let r = try_price_and_greeks_gbm_mlmc(&spec, &payoff, method, &cfg).unwrap();
            // The first variation at zero volatility is S0 * Z on all grids.
            let density = norm_pdf(0.);
            let check = |x: &ql_mc::MlmcScalarEstimate, expected: f64| {
                assert!(
                    (x.value - expected).abs() <= 5. * x.standard_error + 1e-9 * expected,
                    "{scheme:?} {vol:e}: {} vs {expected}",
                    x.value
                );
            };
            check(&r.price, spot * vol * density);
            check(&r.delta, 0.5);
            check(&r.vega, spot * density);
            check(&r.gamma, density / (spot * vol));
            let c = Dual2::<2>::from_value;
            let ad = GbmBasketMlmcSpec::single_asset(
                Dual2::variable(spot, 0),
                Dual2::variable(vol, 1),
                c(0.),
                c(0.),
                c(1.),
                4,
                scheme,
            );
            let p = try_price_gbm_mlmc_real(
                &ad,
                &MlmcPayoff::EuropeanCall { strike: c(spot) },
                method,
                &alloc,
            )
            .unwrap();
            assert!(p.val > 0.);
            assert!((p.d1[0] - 0.5).abs() < 1e-9);
            assert!((p.d1[1] * vol / p.val - 1.).abs() < 1e-9);
        }
    }
}

#[test]
fn naive_digital_keeps_the_sign_of_sub_ulp_moves() {
    let alloc = MlmcFixedAllocation {
        samples_per_level: vec![256, 8],
        seed: 4,
    };
    for scheme in [
        GbmScheme::ExactLogEuler,
        GbmScheme::EulerMaruyama,
        GbmScheme::AntitheticMilstein,
    ] {
        let spec = GbmBasketMlmcSpec::single_asset(100., 1e-18, 0., 0., 1., 4, scheme);
        for p in [
            MlmcPayoff::DigitalCall {
                strike: 100.,
                payout: 2.,
            },
            MlmcPayoff::DigitalPut {
                strike: 100.,
                payout: 2.,
            },
        ] {
            let method = MlmcDiscontinuousMethod::NaiveIndicator;
            assert_eq!(
                try_price_gbm_mlmc_real(&spec, &p, method, &alloc).unwrap(),
                1.
            );
            let cfg = MlmcConfig {
                max_level: 1,
                min_samples: 4096,
                seed: 4,
                tolerance: 1.,
            };
            let report = try_price_and_greeks_gbm_mlmc(&spec, &p, method, &cfg).unwrap();
            assert_eq!(report.price.value, 1.);
            assert!(
                (report.delta.value.abs() * 1e-16 - norm_pdf(0.) * 2.).abs()
                    < 5. * report.delta.standard_error * 1e-16 + 1e-14
            );
        }
    }
}

#[test]
fn narrow_vibrato_conditions_the_requested_finite_grid() {
    // At level zero the first and last steps are exact. Both interior
    // multipliers have deterministic limit 1 + r h for Euler and Milstein.
    let rate = 0.2_f64;
    let strike = 122.;
    let h = 0.25;
    assert!(100. * (2. * rate * h).exp() * (1. + rate * h).powi(2) < strike);
    assert!(strike < 100. * rate.exp());
    let alloc = MlmcFixedAllocation {
        samples_per_level: vec![8],
        seed: 4,
    };
    let payoff = MlmcPayoff::DigitalCall { strike, payout: 1. };
    for vol in [f64::EPSILON.sqrt().next_up(), f64::EPSILON.sqrt(), 1e-18] {
        for scheme in [
            GbmScheme::ExactLogEuler,
            GbmScheme::EulerMaruyama,
            GbmScheme::AntitheticMilstein,
        ] {
            let spec = GbmBasketMlmcSpec::single_asset(100., vol, 0., rate, 1., 4, scheme);
            let expected = if scheme == GbmScheme::ExactLogEuler {
                (-rate).exp()
            } else {
                0.
            };
            for method in [
                MlmcDiscontinuousMethod::VibratoSplit,
                MlmcDiscontinuousMethod::VibratoAdaptiveBranch,
            ] {
                let p = try_price_gbm_mlmc_real(&spec, &payoff, method, &alloc).unwrap();
                assert!(
                    (p - expected).abs() < 1e-14,
                    "{vol} {scheme:?} {method:?} {p}"
                );
            }
        }
    }
}

#[test]
fn narrow_digital_scores_match_the_first_finite_grid_correction() {
    // Condition on a single discrete multiplier 1 + sigma sqrt(h) Z
    // between exact lognormal steps. Integrating the conditional Gaussian
    // density at the ATM boundary gives the limits below. Milstein adds
    // sigma² h (Z² - 1) / 2 and cancels that Euler correction.
    let vol = 1e-18;
    let spot = 100.;
    let density = norm_pdf(0.);
    for scheme in [
        GbmScheme::ExactLogEuler,
        GbmScheme::AntitheticMilstein,
        GbmScheme::EulerMaruyama,
    ] {
        let spec = GbmBasketMlmcSpec::single_asset(spot, vol, 0., 0., 1., 2, scheme);
        for (method, level, h) in [
            (MlmcDiscontinuousMethod::NaiveIndicator, 0, 0.5),
            (MlmcDiscontinuousMethod::VibratoSplit, 1, 0.25),
            (MlmcDiscontinuousMethod::VibratoAdaptiveBranch, 1, 0.25),
        ] {
            let euler_h2 = if scheme == GbmScheme::EulerMaruyama {
                h * h
            } else {
                0.
            };
            let vega = -0.5 * (1. - euler_h2) * density;
            let gamma = -0.5 * (1. + 3. * euler_h2) * density;
            let p = MlmcPayoff::DigitalCall {
                strike: spot,
                payout: 1.,
            };
            let measure = |target| {
                try_estimate_mlmc_rates(&spec, &p, method, target, 1, 64, 10)
                    .unwrap()
                    .levels[level]
                    .fine_mean
            };
            let close = |x: f64, expected: f64| {
                assert!(
                    (x - expected).abs() < 5e-14,
                    "{scheme:?} {method:?} {x} vs {expected}"
                )
            };
            close(measure(MlmcGreekTarget::Delta(0)) * spot * vol, density);
            close(
                measure(MlmcGreekTarget::Gamma(0)) * spot * spot * vol,
                gamma,
            );
            close(measure(MlmcGreekTarget::Vega(0)), vega);
            if level == 1 {
                let c = Dual2::<2>::from_value;
                let spec = GbmBasketMlmcSpec::single_asset(
                    Dual2::variable(spot, 0),
                    Dual2::variable(vol, 1),
                    c(0.),
                    c(0.),
                    c(1.),
                    2,
                    scheme,
                );
                let alloc = MlmcFixedAllocation {
                    samples_per_level: vec![4, 4],
                    seed: 10,
                };
                let p = MlmcPayoff::DigitalCall {
                    strike: c(spot),
                    payout: c(1.),
                };
                let jet = try_price_gbm_mlmc_real(&spec, &p, method, &alloc).unwrap();
                close(jet.d2[0][0] * spot * spot * vol, gamma);
                close(jet.d1[1], vega);
            }
        }
    }
}

#[test]
fn narrow_basket_displacements_retain_correlation_and_gamma() {
    let spot = 100.;
    let vol = 1e-18;
    let spec = GbmBasketMlmcSpec {
        spots: vec![spot; 2],
        vols: vec![vol; 2],
        dividends: vec![0.; 2],
        weights: vec![0.5; 2],
        corr: vec![1., 0.5, 0.5, 1.],
        rate: 0.,
        maturity: 1.,
        base_steps: 4,
        scheme: GbmScheme::ExactLogEuler,
    };
    let method = MlmcDiscontinuousMethod::PathwiseAndFirstStepLrm;
    let cfg = MlmcConfig {
        max_level: 1,
        min_samples: 4096,
        seed: 4,
        tolerance: 1.,
    };
    let p = MlmcPayoff::BasketCall { strike: spot };
    let out = try_price_and_greeks_gbm_mlmc(&spec, &p, method, &cfg).unwrap();
    // Linearizing at zero volatility gives (Z1 + Z2)/2, variance 3/4.
    let width = spot * vol * 0.75_f64.sqrt();
    assert!((out.price.value - width * norm_pdf(0.)).abs() <= 5. * out.price.standard_error);
    for i in 0..2 {
        assert!((out.deltas[i] - 0.25).abs() < 1e-12);
        assert!((out.gammas[i] - 0.25 * norm_pdf(0.) / width).abs() <= 5. * out.gamma_ses[i]);
    }
    let alloc = MlmcFixedAllocation {
        samples_per_level: vec![256, 8],
        seed: 4,
    };
    assert!(try_price_gbm_mlmc_real(&spec, &p, method, &alloc).unwrap() > 0.);
}

#[test]
fn conditioning_the_narrow_first_step_removes_linear_payoff_gamma() {
    let cfg = MlmcConfig {
        max_level: 1,
        min_samples: 16,
        seed: 4,
        tolerance: 1.,
    };
    for scheme in [
        GbmScheme::ExactLogEuler,
        GbmScheme::EulerMaruyama,
        GbmScheme::AntitheticMilstein,
    ] {
        let spec = GbmBasketMlmcSpec::single_asset(100., 1e-18, 0., 0.2, 1., 4, scheme);
        let out = try_price_and_greeks_gbm_mlmc(
            &spec,
            &MlmcPayoff::EuropeanCall { strike: 90. },
            MlmcDiscontinuousMethod::PathwiseAndFirstStepLrm,
            &cfg,
        )
        .unwrap();
        assert_eq!(out.gamma.value, 0.);
        assert_eq!(out.gamma.standard_error, 0.);
    }
}

#[test]
fn tolerance_cannot_rescale_an_integrated_constant_out_of_range() {
    let spec =
        GbmBasketMlmcSpec::single_asset(100., 1e-15, 0., 0., 1., 4, GbmScheme::ExactLogEuler);
    for (payout, tolerance) in [(1e150, 1e-300), (1e-150, 1e300), (1e-250, 1e300)] {
        let cfg = MlmcConfig {
            max_level: 1,
            min_samples: 16,
            seed: 4,
            tolerance,
        };
        let report = try_adaptive_mlmc_greek_gbm(
            &spec,
            &MlmcPayoff::DigitalCall {
                strike: 90.,
                payout,
            },
            MlmcDiscontinuousMethod::VibratoSplit,
            MlmcGreekTarget::Price,
            &cfg,
        )
        .unwrap();
        assert_eq!(report.value, payout);
        assert_eq!(report.standard_error, 0.);
        assert_eq!(report.diagnostics.report.levels[0].mean, payout);
    }
}

#[test]
fn narrow_digitals_partition_discounted_cash_and_keep_density_greeks() {
    let cfg = MlmcConfig {
        max_level: 1,
        min_samples: 8,
        seed: 4,
        tolerance: 1.,
    };
    let (spot, rate, maturity, payout) = (100., 0.03_f64, 4., 7.);
    let cash = payout * (-rate * maturity).exp();
    for vol in [5e-9, 5e-13, 1e-16] {
        let sd = 2. * vol;
        let density = cash * norm_pdf(sd / 2.);
        // Differentiate the lognormal tail at the forward strike.
        let delta = density / (spot * sd);
        let gamma = -delta / (2. * spot);
        let vega = -density;
        let check = |x: f64, expected: f64| {
            assert!(
                (x / expected - 1.).abs() < 5e-13,
                "{vol}: {x} vs {expected}"
            );
        };
        let gbm = GbmBasketMlmcSpec::single_asset(
            spot,
            vol,
            rate,
            rate,
            maturity,
            2,
            GbmScheme::ExactLogEuler,
        );
        let heston = HestonMlmcSpec {
            spot,
            rate,
            dividend: rate,
            maturity,
            v0: vol * vol,
            theta: vol * vol,
            kappa: 0.,
            sigma_v: 0.,
            rho: -0.75,
            base_steps: 2,
        };
        for method in [
            MlmcDiscontinuousMethod::VibratoSplit,
            MlmcDiscontinuousMethod::VibratoAdaptiveBranch,
        ] {
            let mut prices = [0.; 2];
            for (p, dir) in [
                (
                    MlmcPayoff::DigitalCall {
                        strike: spot,
                        payout,
                    },
                    1.,
                ),
                (
                    MlmcPayoff::DigitalPut {
                        strike: spot,
                        payout,
                    },
                    -1.,
                ),
            ] {
                for (i, est) in [
                    try_price_and_greeks_gbm_mlmc(&gbm, &p, method, &cfg).unwrap(),
                    try_price_and_greeks_heston_mlmc(&heston, &p, method, &cfg).unwrap(),
                ]
                .into_iter()
                .enumerate()
                {
                    prices[i] += est.price.value;
                    check(est.price.value, cash * norm_cdf(-dir * sd / 2.));
                    check(est.delta.value, dir * delta);
                    check(est.gamma.value, dir * gamma);
                    check(est.vega.value, dir * vega);
                    assert_eq!(est.price.standard_error, 0.);
                    assert!(est.total_work > 0.);
                }
            }
            for total in prices {
                check(total, cash);
            }
        }
    }
}

#[test]
fn narrow_heston_vega_survives_equal_rounded_tail_probabilities() {
    let cfg = MlmcConfig {
        max_level: 1,
        min_samples: 64,
        seed: 4,
        tolerance: 1.,
    };
    let p = MlmcPayoff::DigitalCall {
        strike: 100.,
        payout: 1.,
    };
    let mut spec = HestonMlmcSpec {
        spot: 100.,
        rate: 0.,
        dividend: 0.,
        maturity: 1.,
        v0: 1e-32,
        theta: 1e-32,
        kappa: 0.,
        sigma_v: 1e-28,
        rho: 0.,
        base_steps: 2,
    };
    let price = |s: &HestonMlmcSpec| {
        try_price_and_greeks_heston_mlmc(s, &p, MlmcDiscontinuousMethod::VibratoSplit, &cfg)
            .unwrap()
    };
    let est = price(&spec);
    assert!((est.vega.value + 0.5 * norm_pdf(0.)).abs() < 1e-11);

    // At fixed theta the four-step Euler sensitivity of integrated variance
    // contains the geometric sum of (1 - kappa h)^j over j = 0, ..., 3.
    spec.kappa = 2.;
    spec.sigma_v = 0.;
    let decay = (1. + 0.5 + 0.25 + 0.125) / 4.;
    assert!((price(&spec).vega.value + 0.5 * norm_pdf(0.) * decay).abs() < 1e-12);

    // Even the smallest positive v0 remains a positive diffusion when
    // multiplying v0 by an individual half step would round to zero.
    spec.v0 = f64::from_bits(1);
    spec.theta = spec.v0;
    spec.kappa = 0.;
    let est = price(&spec);
    assert_eq!(est.price.value, 0.5);
    assert!((est.delta.value * spec.v0.sqrt() * spec.spot - norm_pdf(0.)).abs() < 1e-12);
}

#[test]
fn narrow_digital_derivatives_match_dual_and_reverse_tape() {
    let alloc = MlmcFixedAllocation {
        samples_per_level: vec![8, 4],
        seed: 2,
    };
    let method = MlmcDiscontinuousMethod::VibratoSplit;
    let (spot, vol) = (100., 1e-16);
    let delta = norm_pdf(0.) / (spot * vol);
    let vega = -0.5 * norm_pdf(0.);
    let c = Dual2::<2>::from_value;
    let spec = GbmBasketMlmcSpec::single_asset(
        Dual2::variable(spot, 0),
        Dual2::variable(vol, 1),
        c(0.),
        c(0.),
        c(1.),
        4,
        GbmScheme::AntitheticMilstein,
    );
    let payoff = MlmcPayoff::DigitalCall {
        strike: c(spot),
        payout: c(1.),
    };
    let jet = try_price_gbm_mlmc_real(&spec, &payoff, method, &alloc).unwrap();
    assert!((jet.val - 0.5).abs() < 1e-15);
    assert!((jet.d1[0] / delta - 1.).abs() < 1e-12);
    assert!((jet.d2[0][0] / delta + 0.5 / spot).abs() < 1e-15);
    assert!((jet.d1[1] - vega).abs() < 1e-12);

    let guard = TapeScope::guard();
    let (s, v) = TapeScope::with_active(|t| (t.input(spot), t.input(vol)));
    let c = TapeVar::<f64>::from_f64;
    let spec = GbmBasketMlmcSpec::single_asset(
        s,
        v,
        c(0.),
        c(0.),
        c(1.),
        4,
        GbmScheme::AntitheticMilstein,
    );
    let payoff = MlmcPayoff::DigitalCall {
        strike: c(spot),
        payout: c(1.),
    };
    let price = try_price_gbm_mlmc_real(&spec, &payoff, method, &alloc).unwrap();
    let grad = TapeScope::gradient_from(price);
    assert!((grad.gradient(s) / delta - 1.).abs() < 1e-12);
    assert!((grad.gradient(v) - vega).abs() < 1e-12);
    let before = TapeScope::with_active(|t| (t.tape_id, t.len(), t.mark()));
    let mut invalid = spec;
    invalid.rate = c(-1000.);
    invalid.dividends[0] = invalid.rate;
    assert!(matches!(
        try_price_gbm_mlmc_real(&invalid, &payoff, method, &alloc),
        Err(MlmcGreeksError::NonFinite(_))
    ));
    assert_eq!(
        before,
        TapeScope::with_active(|t| (t.tape_id, t.len(), t.mark()))
    );
    let _ = guard.stop();
}

#[test]
fn conditional_heston_digital_vega_matches_repricing_on_the_same_paths() {
    let cfg = MlmcConfig {
        tolerance: 2.,
        max_level: 2,
        min_samples: 256,
        seed: 4,
    };
    let p = MlmcPayoff::DigitalCall {
        strike: 99.,
        payout: 1.,
    };
    for rho in [-0.7, 0., 0.9] {
        let price = |sigma: f64| {
            let h = HestonMlmcSpec {
                spot: 100.,
                rate: 0.03,
                dividend: 0.01,
                maturity: 1.,
                v0: sigma * sigma,
                kappa: 1.5,
                theta: 0.04,
                sigma_v: 0.17,
                rho,
                base_steps: 4,
            };
            try_price_and_greeks_heston_mlmc(&h, &p, MlmcDiscontinuousMethod::VibratoSplit, &cfg)
                .unwrap()
        };
        let bump = 1e-6;
        let fd = (price(0.2 + bump).price.value - price(0.2 - bump).price.value) / (2. * bump);
        assert!((price(0.2).vega.value - fd).abs() < 1e-8);
    }
}

#[test]
fn mlmc_variance_slope_is_invariant_to_digital_payout_units() {
    let spec =
        GbmBasketMlmcSpec::single_asset(100., 0.2, 0., 0.03, 1., 4, GbmScheme::AntitheticMilstein);
    let beta = |payout| {
        try_estimate_mlmc_rates(
            &spec,
            &MlmcPayoff::DigitalCall {
                strike: 100.,
                payout,
            },
            MlmcDiscontinuousMethod::VibratoSplit,
            MlmcGreekTarget::Price,
            3,
            64,
            123,
        )
        .unwrap()
        .beta
    };
    assert!((beta(1.) - beta(1e-170)).abs() < 1e-11);
}

#[test]
fn adaptive_mlmc_digital_accepts_representable_subnormal_cash_units() {
    let spec =
        GbmBasketMlmcSpec::single_asset(100., 0.2, 0., 0.03, 1., 4, GbmScheme::ExactLogEuler);
    let estimate = |unit| {
        let cfg = MlmcConfig {
            tolerance: unit,
            max_level: 1,
            min_samples: 64,
            seed: 33,
        };
        try_adaptive_mlmc_greek_gbm(
            &spec,
            &MlmcPayoff::DigitalCall {
                strike: 100.,
                payout: unit,
            },
            MlmcDiscontinuousMethod::VibratoSplit,
            MlmcGreekTarget::Price,
            &cfg,
        )
        .unwrap()
    };
    let expected = estimate(1.);
    let unit = 1e-310;
    let tiny = estimate(unit);
    assert!((tiny.value / unit - expected.value).abs() < 1e-11);
    assert!((tiny.standard_error / unit - expected.standard_error).abs() < 1e-11);
}

#[test]
fn digital_and_monitored_barrier_vega_differentiate_the_finite_grid() {
    // At level zero only the second half-step is approximate. Vibrato
    // level one has one approximate quarter-step between exact Gaussians.
    // Integrate over that single step and bump the conditional price.
    let sigma = 0.65;
    let bump = 1e-4;
    for scheme in [GbmScheme::AntitheticMilstein, GbmScheme::EulerMaruyama] {
        let price = |vol: f64, h: f64, barrier_put: bool| {
            let sd = vol * (1. - h).sqrt();
            let dz = 20. / 8192.;
            (0..8192)
                .map(|i| {
                    let z = -10. + (i as f64 + 0.5) * dz;
                    let x = vol * h.sqrt() * z;
                    let mut m = 1. + x;
                    if scheme == GbmScheme::AntitheticMilstein {
                        m += 0.5 * (x * x - vol * vol * h);
                    }
                    m = m.max(1e-12);
                    let cutoff = |strike: f64| (strike / 100.).ln() / sd + sd * 0.5;
                    let pv = if barrier_put {
                        // B < S1, B < S1*m < K.
                        let lo = cutoff(80. / m.min(1.));
                        let hi = cutoff(110. / m);
                        if hi <= lo {
                            0.
                        } else {
                            110. * (norm_cdf(hi) - norm_cdf(lo))
                                - 100. * m * (norm_cdf(hi - sd) - norm_cdf(lo - sd))
                        }
                    } else {
                        norm_cdf(-cutoff(80. / m))
                    };
                    pv * norm_pdf(z) * dz
                })
                .sum::<f64>()
        };
        let spec = GbmBasketMlmcSpec::single_asset(100., sigma, 0., 0., 1., 2, scheme);
        for (method, barrier_put) in [
            (MlmcDiscontinuousMethod::NaiveIndicator, true),
            (MlmcDiscontinuousMethod::NaiveIndicator, false),
            (MlmcDiscontinuousMethod::VibratoSplit, false),
            (MlmcDiscontinuousMethod::VibratoAdaptiveBranch, false),
        ] {
            let naive = method == MlmcDiscontinuousMethod::NaiveIndicator;
            let h = if naive { 0.5 } else { 0.25 };
            let reference = (price(sigma + bump, h, barrier_put)
                - price(sigma - bump, h, barrier_put))
                / (2. * bump);
            let run = |payoff| {
                try_estimate_mlmc_rates(
                    &spec,
                    &payoff,
                    method,
                    MlmcGreekTarget::Vega(0),
                    1,
                    8192,
                    2,
                )
                .unwrap()
            };
            let report = if barrier_put {
                run(MlmcPayoff::DownAndOutPut {
                    strike: 110.,
                    barrier: 80.,
                })
            } else {
                let call = run(MlmcPayoff::DigitalCall {
                    strike: 80.,
                    payout: 1.,
                });
                let unit = 2_f64.powi(200);
                let put = run(MlmcPayoff::DigitalPut {
                    strike: 80.,
                    payout: unit,
                });
                for (a, b) in call.levels.iter().zip(&put.levels) {
                    assert_eq!(a.mean, -b.mean / unit);
                    assert_eq!(a.mean_se, b.mean_se / unit);
                    assert_eq!(a.cost, b.cost);
                }
                call
            };
            let l0 = &report.levels[0];
            let l1 = &report.levels[1];
            assert_eq!(l0.cost, 4.);
            let (estimate, se) = if naive {
                assert_eq!(l1.cost, if barrier_put { 10. } else { 6. });
                (l0.mean, l0.mean_se)
            } else {
                assert_eq!(l0.mean_se, 0.);
                (l0.mean + l1.mean, l1.mean_se)
            };
            assert!(
                (estimate - reference).abs() < 4. * se + 1e-7,
                "{scheme:?} {method:?} barrier={barrier_put}: {estimate} +/- {se}, expected {reference}"
            );
        }
    }
}

#[test]
fn black_scholes_digital_call_and_put_vibrato_oracle() {
    let (s0, k, vol, t, r, q, payout) = (100.0, 98.0, 0.25, 1.0, 0.05, 0.01, 10.0);
    let spec = GbmBasketMlmcSpec::single_asset(s0, vol, q, r, t, 4, GbmScheme::AntitheticMilstein);
    let cfg = MlmcConfig {
        tolerance: 0.02,
        max_level: 5,
        min_samples: 512,
        seed: 2025,
    };

    for (is_call, method) in [
        (true, MlmcDiscontinuousMethod::VibratoSplit),
        (true, MlmcDiscontinuousMethod::VibratoAdaptiveBranch),
        (false, MlmcDiscontinuousMethod::VibratoSplit),
        (false, MlmcDiscontinuousMethod::VibratoAdaptiveBranch),
    ] {
        let payoff = if is_call {
            MlmcPayoff::DigitalCall { strike: k, payout }
        } else {
            MlmcPayoff::DigitalPut { strike: k, payout }
        };
        let res = try_price_and_greeks_gbm_mlmc(&spec, &payoff, method, &cfg).unwrap();
        let oracle = bs_digital_oracle(s0, k, vol, t, r, q, payout, is_call);
        let tag = format!("BS Digital call={is_call} method={method:?}");
        assert_within_3se(
            &format!("{tag} price"),
            res.price.value,
            res.price.standard_error,
            oracle.price,
            0.01,
        );
        assert_within_3se(
            &format!("{tag} delta"),
            res.delta.value,
            res.delta.standard_error,
            oracle.delta,
            0.002,
        );
        assert_within_3se(
            &format!("{tag} gamma"),
            res.gamma.value,
            res.gamma.standard_error,
            oracle.gamma,
            0.0005,
        );
        assert_within_3se(
            &format!("{tag} vega"),
            res.vega.value,
            res.vega.standard_error,
            oracle.vega,
            0.05,
        );
    }

    // Verify single-target adaptive MLMC targeting Digital Gamma directly via adaptive_mlmc_with_cost.
    let gam_cfg = MlmcConfig {
        tolerance: 0.001,
        max_level: 5,
        min_samples: 256,
        seed: 2026,
    };
    let gam_res = try_adaptive_mlmc_greek_gbm(
        &spec,
        &MlmcPayoff::DigitalCall { strike: k, payout },
        MlmcDiscontinuousMethod::VibratoAdaptiveBranch,
        MlmcGreekTarget::Gamma(0),
        &gam_cfg,
    )
    .unwrap();
    let oracle = bs_digital_oracle(s0, k, vol, t, r, q, payout, true);
    assert_within_3se(
        "Adaptive Digital Gamma",
        gam_res.value,
        gam_res.standard_error,
        oracle.gamma,
        0.0005,
    );
}

// ---------------------------------------------------------------------------
// 2. Reiner-Rubinstein (1991) Continuous Knock-Out Barrier Oracles
// ---------------------------------------------------------------------------

#[test]
fn adjacent_barrier_price_recovers_the_surviving_side_delta() {
    let spot = 100_f64;
    let barrier = spot.next_down();
    let method = MlmcDiscontinuousMethod::BrownianBridgeBarrier;
    let spec = GbmBasketMlmcSpec::single_asset(spot, 0.2, 0., 0., 1., 2, GbmScheme::ExactLogEuler);
    let payoff = MlmcPayoff::DownAndOutCall {
        strike: 80.,
        barrier,
    };
    let cfg = MlmcConfig {
        seed: 1,
        max_level: 2,
        min_samples: 64,
        tolerance: 1.,
    };
    let report = try_price_and_greeks_gbm_mlmc(&spec, &payoff, method, &cfg).unwrap();
    // At knock-out the value vanishes. Just inside, the first bridge
    // probability is linear in the spot gap to first order on each path.
    let check = |value: f64, delta: f64| {
        assert!(delta > 0.);
        assert!((value / ((spot - barrier) * delta) - 1.).abs() < 1e-12);
    };
    check(report.price.value, report.delta.value);
    for sigma_v in [0., 0.17, 0.8] {
        let heston = HestonMlmcSpec {
            spot,
            rate: 0.,
            dividend: 0.,
            maturity: 1.,
            v0: 0.04,
            theta: 0.04,
            kappa: 1.,
            sigma_v,
            rho: -0.4,
            base_steps: 2,
        };
        let report = try_price_and_greeks_heston_mlmc(&heston, &payoff, method, &cfg).unwrap();
        check(report.price.value, report.delta.value);
    }
    let d = Dual::<1>::from_value;
    let spec = GbmBasketMlmcSpec::single_asset(
        Dual::variable(spot, 0),
        d(0.2),
        d(0.),
        d(0.),
        d(1.),
        2,
        spec.scheme,
    );
    let payoff = MlmcPayoff::DownAndOutCall {
        strike: d(80.),
        barrier: d(barrier),
    };
    let alloc = MlmcFixedAllocation {
        samples_per_level: vec![16, 8],
        seed: 1,
    };
    let pv = try_price_gbm_mlmc_real(&spec, &payoff, method, &alloc).unwrap();
    check(pv.val, pv.d[0]);
}

#[test]
fn mlmc_discounted_forward_controls_survive_overflowing_growth() {
    let method = MlmcDiscontinuousMethod::PathwiseAndFirstStepLrm;
    let cfg = MlmcConfig {
        seed: 1,
        max_level: 2,
        min_samples: 64,
        tolerance: 1.,
    };
    let gbm =
        GbmBasketMlmcSpec::single_asset(0.01, 0.01, 0., 710., 1., 2, GbmScheme::ExactLogEuler);
    let heston = HestonMlmcSpec {
        spot: 0.01,
        rate: 710.,
        dividend: 0.,
        maturity: 1.,
        v0: 0.0001,
        theta: 0.0001,
        kappa: 1.,
        sigma_v: 0.,
        rho: -0.4,
        base_steps: 2,
    };
    let payoff = MlmcPayoff::EuropeanCall { strike: 0.01 };
    for estimate in [
        try_price_and_greeks_gbm_mlmc(&gbm, &payoff, method, &cfg).unwrap(),
        try_price_and_greeks_heston_mlmc(&heston, &payoff, method, &cfg).unwrap(),
    ] {
        // The discounted strike is subnormal. Each path is linear in spot.
        assert!((estimate.price.value - heston.spot).abs() < 5. * estimate.price.standard_error);
        assert!((estimate.price.value / heston.spot - estimate.delta.value).abs() < 1e-13);
        assert!(estimate.gamma.value.is_finite() && estimate.vega.value.is_finite());
    }
}

#[test]
fn mlmc_fixed_allocation_averages_large_digital_payouts_before_overflow() {
    let d = Dual::<1>::from_value;
    let spec = GbmBasketMlmcSpec::single_asset(
        d(100.),
        d(0.02),
        d(0.),
        d(0.),
        d(1.),
        2,
        GbmScheme::ExactLogEuler,
    );
    let alloc = MlmcFixedAllocation {
        samples_per_level: vec![8, 8],
        seed: 1,
    };
    for (payout, sensitivity) in [(1e308, 1.), (1., 1e308)] {
        let cash = Dual {
            val: payout,
            d: [sensitivity],
        };
        let payoff = MlmcPayoff::DigitalCall {
            strike: d(1.),
            payout: cash,
        };
        for method in [
            MlmcDiscontinuousMethod::NaiveIndicator,
            MlmcDiscontinuousMethod::VibratoSplit,
            MlmcDiscontinuousMethod::VibratoAdaptiveBranch,
        ] {
            assert_eq!(
                try_price_gbm_mlmc_real(&spec, &payoff, method, &alloc)
                    .unwrap()
                    .into_parts(),
                cash.into_parts()
            );
        }
    }
}

#[test]
fn reiner_rubinstein_continuous_barrier_greeks_oracle() {
    let cases = [
        // Down-and-Out Call, B < K
        (
            "DOC B<K", 100.0, 100.0, 85.0, 0.25, 1.0, 0.05, 0.02, true, true,
        ),
        // Down-and-Out Call, S0 close to barrier B (tests exact product-rule first-step LRM!)
        (
            "DOC near barrier",
            100.0,
            95.0,
            94.0,
            0.20,
            0.5,
            0.04,
            0.01,
            true,
            true,
        ),
        // Up-and-Out Put, B > K
        (
            "UOP B>K", 100.0, 105.0, 118.0, 0.22, 1.0, 0.03, 0.01, false, false,
        ),
        // Down-and-Out Put, B < K
        (
            "DOP B<K", 100.0, 105.0, 85.0, 0.22, 1.0, 0.04, 0.01, false, true,
        ),
        // Up-and-Out Call, B > K
        (
            "UOC B>K", 100.0, 95.0, 120.0, 0.20, 1.0, 0.04, 0.01, true, false,
        ),
    ];

    let cfg = MlmcConfig {
        tolerance: 0.04,
        max_level: 5,
        min_samples: 512,
        seed: 31415,
    };

    for (label, s0, k, b, vol, t, r, q, is_call, is_down) in cases {
        let spec =
            GbmBasketMlmcSpec::single_asset(s0, vol, q, r, t, 4, GbmScheme::AntitheticMilstein);
        let payoff = match (is_call, is_down) {
            (true, true) => MlmcPayoff::DownAndOutCall {
                strike: k,
                barrier: b,
            },
            (true, false) => MlmcPayoff::UpAndOutCall {
                strike: k,
                barrier: b,
            },
            (false, true) => MlmcPayoff::DownAndOutPut {
                strike: k,
                barrier: b,
            },
            (false, false) => MlmcPayoff::UpAndOutPut {
                strike: k,
                barrier: b,
            },
        };
        let res = try_price_and_greeks_gbm_mlmc(
            &spec,
            &payoff,
            MlmcDiscontinuousMethod::BrownianBridgeBarrier,
            &cfg,
        )
        .unwrap();
        let oracle = reiner_rubinstein_oracle(s0, k, b, vol, t, r, q, is_call, is_down);
        assert_within_3se(
            &format!("{label} price"),
            res.price.value,
            res.price.standard_error,
            oracle.price,
            0.02,
        );
        assert_within_3se(
            &format!("{label} delta"),
            res.delta.value,
            res.delta.standard_error,
            oracle.delta,
            0.005,
        );
        assert_within_3se(
            &format!("{label} gamma"),
            res.gamma.value,
            res.gamma.standard_error,
            oracle.gamma,
            0.002,
        );
        assert_within_3se(
            &format!("{label} vega"),
            res.vega.value,
            res.vega.standard_error,
            oracle.vega,
            0.25,
        );
    }

    // Already knocked-out barrier at t = 0 returns exact zeros cleanly.
    let ko_spec = GbmBasketMlmcSpec::single_asset(
        85.0,
        0.2,
        0.0,
        0.05,
        1.0,
        4,
        GbmScheme::AntitheticMilstein,
    );
    let ko_res = try_price_and_greeks_gbm_mlmc(
        &ko_spec,
        &MlmcPayoff::DownAndOutCall {
            strike: 100.0,
            barrier: 85.0,
        },
        MlmcDiscontinuousMethod::BrownianBridgeBarrier,
        &cfg,
    )
    .unwrap();
    assert_eq!(ko_res.price.value, 0.0);
    assert_eq!(ko_res.delta.value, 0.0);
    assert_eq!(ko_res.gamma.value, 0.0);
    assert_eq!(ko_res.vega.value, 0.0);
}

// ---------------------------------------------------------------------------
// 3. Variance Decay Rate (beta) Verification
// ---------------------------------------------------------------------------

#[test]
fn mlmc_variance_decay_rates_smooth_vibrato_and_barrier() {
    // 3a. Smooth European Call under Giles--Szpruch AntitheticMilstein: beta >= 1.75 (~2.0)
    let euro_spec = GbmBasketMlmcSpec::single_asset(
        100.0,
        0.25,
        0.01,
        0.05,
        1.0,
        4,
        GbmScheme::AntitheticMilstein,
    );
    let euro_price = try_estimate_mlmc_rates(
        &euro_spec,
        &MlmcPayoff::EuropeanCall { strike: 100.0 },
        MlmcDiscontinuousMethod::PathwiseAndFirstStepLrm,
        MlmcGreekTarget::Price,
        5,
        4096,
        101,
    )
    .unwrap();
    assert!(
        euro_price.beta >= 1.75,
        "European AntitheticMilstein price beta={:.3} < 1.75",
        euro_price.beta
    );
    let euro_gamma = try_estimate_mlmc_rates(
        &euro_spec,
        &MlmcPayoff::EuropeanCall { strike: 100.0 },
        MlmcDiscontinuousMethod::PathwiseAndFirstStepLrm,
        MlmcGreekTarget::Gamma(0),
        5,
        4096,
        102,
    )
    .unwrap();
    assert!(
        euro_gamma.beta >= 1.75,
        "European AntitheticMilstein gamma beta={:.3} < 1.75",
        euro_gamma.beta
    );

    // 3b. 3D Correlated Basket Call under Giles--Szpruch AntitheticMilstein: beta >= 1.75 (~2.0)
    let basket_spec = GbmBasketMlmcSpec {
        spots: vec![100.0, 105.0, 95.0],
        vols: vec![0.20, 0.25, 0.30],
        dividends: vec![0.01, 0.02, 0.0],
        weights: vec![0.4, 0.35, 0.25],
        corr: vec![1.0, 0.5, 0.3, 0.5, 1.0, 0.4, 0.3, 0.4, 1.0],
        rate: 0.04,
        maturity: 1.0,
        base_steps: 4,
        scheme: GbmScheme::AntitheticMilstein,
    };
    let basket_rates = try_estimate_mlmc_rates(
        &basket_spec,
        &MlmcPayoff::BasketCall { strike: 100.0 },
        MlmcDiscontinuousMethod::PathwiseAndFirstStepLrm,
        MlmcGreekTarget::Price,
        5,
        4096,
        103,
    )
    .unwrap();
    assert!(
        basket_rates.beta >= 1.75,
        "3D Basket AntitheticMilstein price beta={:.3} < 1.75",
        basket_rates.beta
    );

    // 3c. Arithmetic Asian Call under Giles--Szpruch AntitheticMilstein: beta >= 1.75 (~2.0)
    let asian_rates = try_estimate_mlmc_rates(
        &euro_spec,
        &MlmcPayoff::ArithmeticAsianCall { strike: 100.0 },
        MlmcDiscontinuousMethod::PathwiseAndFirstStepLrm,
        MlmcGreekTarget::Price,
        5,
        4096,
        104,
    )
    .unwrap();
    assert!(
        asian_rates.beta >= 1.75,
        "Asian AntitheticMilstein price beta={:.3} < 1.75",
        asian_rates.beta
    );

    // 3d. Discontinuous Digital Call: VibratoSplit & VibratoAdaptiveBranch (price, delta, gamma, vega)
    //     achieve beta >= 1.5 vs NaiveIndicator under EulerMaruyama (beta <= 0.9, ~0.5) and
    //     strictly outperform NaiveIndicator under AntitheticMilstein (~1.0).
    let dig_payoff = MlmcPayoff::DigitalCall {
        strike: 100.0,
        payout: 1.0,
    };
    // 3d. Discontinuous Digital Call: VibratoSplit & VibratoAdaptiveBranch (price, delta, gamma, vega)
    //     achieve asymptotic beta = 1.5 (Giles 2008 / Burgos-Giles 2012, approached from below by
    //     finite-level prefactor (T - h0 - h_c) / sqrt(2T - h_c)), strictly outperforming
    //     NaiveIndicator (beta <= 0.9, ~0.5 on Euler).
    let dig_spec = GbmBasketMlmcSpec::single_asset(
        100.0,
        0.25,
        0.01,
        0.05,
        1.0,
        16,
        GbmScheme::AntitheticMilstein,
    );
    for method in [
        MlmcDiscontinuousMethod::VibratoSplit,
        MlmcDiscontinuousMethod::VibratoAdaptiveBranch,
    ] {
        for target in [
            MlmcGreekTarget::Price,
            MlmcGreekTarget::Delta(0),
            MlmcGreekTarget::Gamma(0),
            MlmcGreekTarget::Vega(0),
        ] {
            let r = try_estimate_mlmc_rates(&dig_spec, &dig_payoff, method, target, 5, 16384, 105)
                .unwrap();
            let high_slope = (r.levels[3].variance / r.levels[5].variance).log2() / 2.0;
            assert!(
                r.beta >= 1.40 && high_slope >= 1.40,
                "Digital {method:?} {target:?} beta={:.3}, high_slope={:.3} below theoretical ~1.5 regime",
                r.beta,
                high_slope
            );
        }
    }

    let euler_spec =
        GbmBasketMlmcSpec::single_asset(100.0, 0.25, 0.01, 0.05, 1.0, 4, GbmScheme::EulerMaruyama);
    let naive_euler = try_estimate_mlmc_rates(
        &euler_spec,
        &dig_payoff,
        MlmcDiscontinuousMethod::NaiveIndicator,
        MlmcGreekTarget::Price,
        5,
        16384,
        106,
    )
    .unwrap();
    assert!(
        naive_euler.beta <= 0.9,
        "NaiveIndicator Euler beta={:.3} > 0.9 (expected ~0.5)",
        naive_euler.beta
    );

    let naive_mil = try_estimate_mlmc_rates(
        &euro_spec,
        &dig_payoff,
        MlmcDiscontinuousMethod::NaiveIndicator,
        MlmcGreekTarget::Price,
        5,
        16384,
        107,
    )
    .unwrap();
    assert!(
        naive_mil.beta <= 1.15,
        "NaiveIndicator Milstein beta={:.3} expected <= ~1.0, strictly below Vibrato",
        naive_mil.beta
    );

    // 3e. Continuous Down-and-Out Call under BrownianBridgeBarrier (price, delta, gamma): beta >= 1.4
    let bar_payoff = MlmcPayoff::DownAndOutCall {
        strike: 100.0,
        barrier: 85.0,
    };
    for target in [
        MlmcGreekTarget::Price,
        MlmcGreekTarget::Delta(0),
        MlmcGreekTarget::Gamma(0),
    ] {
        let r = try_estimate_mlmc_rates(
            &euro_spec,
            &bar_payoff,
            MlmcDiscontinuousMethod::BrownianBridgeBarrier,
            target,
            5,
            6144,
            108,
        )
        .unwrap();
        assert!(
            r.beta >= 1.4,
            "BrownianBridgeBarrier {target:?} beta={:.3} < 1.4",
            r.beta
        );
    }
}

// ---------------------------------------------------------------------------
// 4. Exact Telescoping Identity Across All Estimators & Heston
// ---------------------------------------------------------------------------

fn assert_telescoping(label: &str, report: &ql_mc::MlmcRateReport) {
    for st in &report.levels {
        assert!(
            st.shared_telescoping_residual.abs() <= 1e-12 * st.mean.abs().max(1.0),
            "{label} L={}: non-zero shared telescoping residual {:.3e}",
            st.level,
            st.shared_telescoping_residual
        );
        if st.level >= 1 {
            let diff = (st.mean - st.indep_diff_mean).abs();
            let bound = 3.5 * st.indep_telescoping_se + 1e-12;
            assert!(
                diff <= bound,
                "{label} L={}: telescoping mismatch coupled={:.6e} vs indep_diff={:.6e} (diff={:.3e} > 3.5*SE={:.3e})",
                st.level,
                st.mean,
                st.indep_diff_mean,
                diff,
                bound
            );
        }
    }
}

#[test]
fn exact_telescoping_identity_all_methods_and_heston() {
    let spec1d = GbmBasketMlmcSpec::single_asset(
        100.0,
        0.25,
        0.01,
        0.05,
        1.0,
        4,
        GbmScheme::AntitheticMilstein,
    );
    let n = 2048;

    // Smooth European (Price, Delta, Gamma, Vega)
    for target in [
        MlmcGreekTarget::Price,
        MlmcGreekTarget::Delta(0),
        MlmcGreekTarget::Gamma(0),
        MlmcGreekTarget::Vega(0),
    ] {
        let r = try_estimate_mlmc_rates(
            &spec1d,
            &MlmcPayoff::EuropeanCall { strike: 100.0 },
            MlmcDiscontinuousMethod::PathwiseAndFirstStepLrm,
            target,
            3,
            n,
            401,
        )
        .unwrap();
        assert_telescoping(&format!("European {target:?}"), &r);
    }

    // Arithmetic Asian (Price, Delta, Gamma, Vega)
    for target in [
        MlmcGreekTarget::Price,
        MlmcGreekTarget::Delta(0),
        MlmcGreekTarget::Gamma(0),
        MlmcGreekTarget::Vega(0),
    ] {
        let r = try_estimate_mlmc_rates(
            &spec1d,
            &MlmcPayoff::ArithmeticAsianCall { strike: 100.0 },
            MlmcDiscontinuousMethod::PathwiseAndFirstStepLrm,
            target,
            3,
            n,
            402,
        )
        .unwrap();
        assert_telescoping(&format!("Asian {target:?}"), &r);
    }

    // Digital VibratoSplit & VibratoAdaptiveBranch (Price, Delta, Gamma, Vega)
    let dig = MlmcPayoff::DigitalCall {
        strike: 100.0,
        payout: 1.0,
    };
    for method in [
        MlmcDiscontinuousMethod::VibratoSplit,
        MlmcDiscontinuousMethod::VibratoAdaptiveBranch,
    ] {
        for target in [
            MlmcGreekTarget::Price,
            MlmcGreekTarget::Delta(0),
            MlmcGreekTarget::Gamma(0),
            MlmcGreekTarget::Vega(0),
        ] {
            let r = try_estimate_mlmc_rates(&spec1d, &dig, method, target, 3, n, 403).unwrap();
            assert_telescoping(&format!("Digital {method:?} {target:?}"), &r);
        }
    }

    // Continuous Barrier BrownianBridgeBarrier (Price, Delta, Gamma, Vega)
    let bar = MlmcPayoff::DownAndOutCall {
        strike: 100.0,
        barrier: 85.0,
    };
    for target in [
        MlmcGreekTarget::Price,
        MlmcGreekTarget::Delta(0),
        MlmcGreekTarget::Gamma(0),
        MlmcGreekTarget::Vega(0),
    ] {
        let r = try_estimate_mlmc_rates(
            &spec1d,
            &bar,
            MlmcDiscontinuousMethod::BrownianBridgeBarrier,
            target,
            3,
            n,
            404,
        )
        .unwrap();
        assert_telescoping(&format!("Barrier {target:?}"), &r);
    }

    // Heston (European, Digital Vibrato, Continuous Barrier)
    let heston = HestonMlmcSpec {
        spot: 100.0,
        rate: 0.04,
        dividend: 0.01,
        maturity: 1.0,
        v0: 0.04,
        kappa: 2.0,
        theta: 0.04,
        sigma_v: 0.35,
        rho: -0.6,
        base_steps: 4,
    };
    for (name, payoff, method, target) in [
        (
            "Heston Euro Price",
            MlmcPayoff::EuropeanCall { strike: 100.0 },
            MlmcDiscontinuousMethod::PathwiseAndFirstStepLrm,
            MlmcGreekTarget::Price,
        ),
        (
            "Heston Euro Gamma",
            MlmcPayoff::EuropeanCall { strike: 100.0 },
            MlmcDiscontinuousMethod::PathwiseAndFirstStepLrm,
            MlmcGreekTarget::Gamma(0),
        ),
        (
            "Heston Digital Vibrato",
            MlmcPayoff::DigitalCall {
                strike: 100.0,
                payout: 1.0,
            },
            MlmcDiscontinuousMethod::VibratoSplit,
            MlmcGreekTarget::Price,
        ),
        (
            "Heston Barrier Bridge",
            MlmcPayoff::DownAndOutCall {
                strike: 100.0,
                barrier: 85.0,
            },
            MlmcDiscontinuousMethod::BrownianBridgeBarrier,
            MlmcGreekTarget::Price,
        ),
    ] {
        let r =
            try_estimate_mlmc_rates_heston(&heston, &payoff, method, target, 3, n, 405).unwrap();
        assert_telescoping(name, &r);
    }
}

// ---------------------------------------------------------------------------
// 5. 3D Correlated Basket, Asian, & Full-Truncation Heston Oracles
// ---------------------------------------------------------------------------

#[test]
fn correlated_3d_basket_and_asian_greeks_match_crn_fd() {
    let basket_spec = GbmBasketMlmcSpec {
        spots: vec![100.0, 110.0, 90.0],
        vols: vec![0.20, 0.25, 0.18],
        dividends: vec![0.01, 0.02, 0.005],
        weights: vec![0.4, 0.35, 0.25],
        corr: vec![1.0, 0.5, 0.2, 0.5, 1.0, 0.35, 0.2, 0.35, 1.0],
        rate: 0.04,
        maturity: 1.0,
        base_steps: 4,
        scheme: GbmScheme::AntitheticMilstein,
    };
    let payoff = MlmcPayoff::BasketCall { strike: 100.0 };
    let cfg = MlmcConfig {
        tolerance: 0.05,
        max_level: 5,
        min_samples: 512,
        seed: 5050,
    };
    let res = try_price_and_greeks_gbm_mlmc(
        &basket_spec,
        &payoff,
        MlmcDiscontinuousMethod::PathwiseAndFirstStepLrm,
        &cfg,
    )
    .unwrap();

    // High-accuracy CRN exact-lognormal MC reference for 3D correlated basket.
    let eval_basket_ref = |s: &GbmBasketMlmcSpec<f64>| -> f64 {
        let n = 60_000usize;
        let df = (-s.rate * s.maturity).exp();
        let st = s.maturity.sqrt();
        // Cholesky of corr
        let l00 = 1.0;
        let l10 = 0.5;
        let l11 = (1.0 - l10 * l10).sqrt();
        let l20 = 0.2;
        let l21 = (0.35 - l20 * l10) / l11;
        let l22 = (1.0 - l20 * l20 - l21 * l21).sqrt();
        let rng = PhiloxRng::new(999_111);
        let mut sum = 0.0;
        for p in 0..n {
            let z = rng.normal4(p as u64, 0);
            for sign in [1.0, -1.0] {
                let z0 = sign * z[0];
                let z1 = sign * z[1];
                let z2 = sign * z[2];
                let w0 = l00 * z0;
                let w1 = l10 * z0 + l11 * z1;
                let w2 = l20 * z0 + l21 * z1 + l22 * z2;
                let ws = [w0, w1, w2];
                let mut b = 0.0;
                for i in 0..3 {
                    let st_i = s.spots[i]
                        * ((s.rate - s.dividends[i] - 0.5 * s.vols[i] * s.vols[i]) * s.maturity
                            + s.vols[i] * st * ws[i])
                            .exp();
                    b += s.weights[i] * st_i;
                }
                sum += df * (b - 100.0).max(0.0);
            }
        }
        sum / ((2 * n) as f64)
    };

    let ref_p = eval_basket_ref(&basket_spec);
    assert_within_3se(
        "3D Basket price",
        res.price.value,
        res.price.standard_error,
        ref_p,
        0.05,
    );

    for i in 0..3 {
        let hs = 0.5;
        let mut up = basket_spec.clone();
        let mut dn = basket_spec.clone();
        up.spots[i] += hs;
        dn.spots[i] -= hs;
        let p_up = eval_basket_ref(&up);
        let p_dn = eval_basket_ref(&dn);
        let fd_delta = (p_up - p_dn) / (2.0 * hs);
        let fd_gamma = (p_up - 2.0 * ref_p + p_dn) / (hs * hs);

        let hv = 0.005;
        let mut vu = basket_spec.clone();
        let mut vd = basket_spec.clone();
        vu.vols[i] += hv;
        vd.vols[i] -= hv;
        let fd_vega = (eval_basket_ref(&vu) - eval_basket_ref(&vd)) / (2.0 * hv);

        assert_within_3se(
            &format!("3D Basket delta[{i}]"),
            res.deltas[i],
            res.delta_ses[i],
            fd_delta,
            0.005,
        );
        assert_within_3se(
            &format!("3D Basket gamma[{i}]"),
            res.gammas[i],
            res.gamma_ses[i],
            fd_gamma,
            0.0015,
        );
        assert_within_3se(
            &format!("3D Basket vega[{i}]"),
            res.vegas[i],
            res.vega_ses[i],
            fd_vega,
            0.25,
        );
    }

    // Arithmetic Asian Call Greeks vs CRN FD of fixed-allocation MLMC pricer.
    let asian_spec = GbmBasketMlmcSpec::single_asset(
        100.0,
        0.22,
        0.01,
        0.05,
        1.0,
        4,
        GbmScheme::AntitheticMilstein,
    );
    let asian_payoff = MlmcPayoff::ArithmeticAsianCall { strike: 100.0 };
    let asian_res = try_price_and_greeks_gbm_mlmc(
        &asian_spec,
        &asian_payoff,
        MlmcDiscontinuousMethod::PathwiseAndFirstStepLrm,
        &cfg,
    )
    .unwrap();
    let alloc = MlmcFixedAllocation {
        samples_per_level: vec![20_000, 4_000, 1_500, 500],
        seed: 7777,
    };
    let eval_asian = |s: &GbmBasketMlmcSpec<f64>| {
        try_price_gbm_mlmc_real(
            s,
            &asian_payoff,
            MlmcDiscontinuousMethod::PathwiseAndFirstStepLrm,
            &alloc,
        )
        .unwrap()
    };
    let ap0 = eval_asian(&asian_spec);
    let hs = 0.5;
    let mut a_up = asian_spec.clone();
    let mut a_dn = asian_spec.clone();
    a_up.spots[0] += hs;
    a_dn.spots[0] -= hs;
    let a_fd_delta = (eval_asian(&a_up) - eval_asian(&a_dn)) / (2.0 * hs);
    let a_fd_gamma = (eval_asian(&a_up) - 2.0 * ap0 + eval_asian(&a_dn)) / (hs * hs);
    let hv = 0.005;
    let mut a_vu = asian_spec.clone();
    let mut a_vd = asian_spec.clone();
    a_vu.vols[0] += hv;
    a_vd.vols[0] -= hv;
    let a_fd_vega = (eval_asian(&a_vu) - eval_asian(&a_vd)) / (2.0 * hv);

    assert_within_3se(
        "Asian price",
        asian_res.price.value,
        asian_res.price.standard_error,
        ap0,
        0.05,
    );
    assert_within_3se(
        "Asian delta",
        asian_res.delta.value,
        asian_res.delta.standard_error,
        a_fd_delta,
        0.01,
    );
    assert_within_3se(
        "Asian gamma",
        asian_res.gamma.value,
        asian_res.gamma.standard_error,
        a_fd_gamma,
        0.003,
    );
    assert_within_3se(
        "Asian vega",
        asian_res.vega.value,
        asian_res.vega.standard_error,
        a_fd_vega,
        0.3,
    );
}

#[test]
fn heston_full_truncation_european_digital_and_barrier_oracles() {
    let spec = HestonMlmcSpec {
        spot: 100.0,
        rate: 0.04,
        dividend: 0.01,
        maturity: 1.0,
        v0: 0.04,
        kappa: 2.0,
        theta: 0.04,
        sigma_v: 0.30,
        rho: -0.65,
        base_steps: 4,
    };
    let cos = CosHestonEngine::default();
    let hp = HestonParams {
        v0: spec.v0,
        kappa: spec.kappa,
        theta: spec.theta,
        sigma_v: spec.sigma_v,
        rho: spec.rho,
    };

    // 1. Heston European Call & Put vs CosHestonEngine (price, delta, gamma, vega)
    let cfg = MlmcConfig {
        tolerance: 0.08,
        max_level: 5,
        min_samples: 512,
        seed: 6001,
    };
    let euro_res = try_price_and_greeks_heston_mlmc(
        &spec,
        &MlmcPayoff::EuropeanCall { strike: 100.0 },
        MlmcDiscontinuousMethod::PathwiseAndFirstStepLrm,
        &cfg,
    )
    .unwrap();
    let cos_call = cos.price(
        &hp,
        spec.spot,
        100.0,
        spec.rate,
        spec.dividend,
        spec.maturity,
        true,
    );
    let hs = 0.05;
    let cos_up = cos.price(
        &hp,
        spec.spot + hs,
        100.0,
        spec.rate,
        spec.dividend,
        spec.maturity,
        true,
    );
    let cos_dn = cos.price(
        &hp,
        spec.spot - hs,
        100.0,
        spec.rate,
        spec.dividend,
        spec.maturity,
        true,
    );
    let cos_delta = (cos_up - cos_dn) / (2.0 * hs);
    let cos_gamma = (cos_up - 2.0 * cos_call + cos_dn) / (hs * hs);
    let h_sig = 1e-4;
    let s0_vol = spec.v0.sqrt();
    let hp_vu = HestonParams {
        v0: (s0_vol + h_sig).powi(2),
        ..hp
    };
    let hp_vd = HestonParams {
        v0: (s0_vol - h_sig).powi(2),
        ..hp
    };
    let cos_vega = (cos.price(
        &hp_vu,
        spec.spot,
        100.0,
        spec.rate,
        spec.dividend,
        spec.maturity,
        true,
    ) - cos.price(
        &hp_vd,
        spec.spot,
        100.0,
        spec.rate,
        spec.dividend,
        spec.maturity,
        true,
    )) / (2.0 * h_sig);

    assert_within_3se(
        "Heston Euro price",
        euro_res.price.value,
        euro_res.price.standard_error,
        cos_call,
        0.06,
    );
    assert_within_3se(
        "Heston Euro delta",
        euro_res.delta.value,
        euro_res.delta.standard_error,
        cos_delta,
        0.01,
    );
    assert_within_3se(
        "Heston Euro gamma",
        euro_res.gamma.value,
        euro_res.gamma.standard_error,
        cos_gamma,
        0.003,
    );
    assert_within_3se(
        "Heston Euro vega",
        euro_res.vega.value,
        euro_res.vega.standard_error,
        cos_vega,
        0.4,
    );

    // 2. Heston Digital Call via VibratoSplit vs COS digital price (-dC/dK)
    let dig_cfg = MlmcConfig {
        tolerance: 0.01,
        max_level: 5,
        min_samples: 512,
        seed: 6002,
    };
    let dig_res = try_price_and_greeks_heston_mlmc(
        &spec,
        &MlmcPayoff::DigitalCall {
            strike: 100.0,
            payout: 1.0,
        },
        MlmcDiscontinuousMethod::VibratoSplit,
        &dig_cfg,
    )
    .unwrap();
    let hk = 1e-3;
    let cos_dig = -(cos.price(
        &hp,
        spec.spot,
        100.0 + hk,
        spec.rate,
        spec.dividend,
        spec.maturity,
        true,
    ) - cos.price(
        &hp,
        spec.spot,
        100.0 - hk,
        spec.rate,
        spec.dividend,
        spec.maturity,
        true,
    )) / (2.0 * hk);
    assert_within_3se(
        "Heston Digital price",
        dig_res.price.value,
        dig_res.price.standard_error,
        cos_dig,
        0.01,
    );

    // 3. Heston Down-and-Out Call via BrownianBridgeBarrier vs fine-grid single-level MC oracle
    let bar_res = try_price_and_greeks_heston_mlmc(
        &spec,
        &MlmcPayoff::DownAndOutCall {
            strike: 100.0,
            barrier: 85.0,
        },
        MlmcDiscontinuousMethod::BrownianBridgeBarrier,
        &cfg,
    )
    .unwrap();

    // Independent fine-grid full-truncation Heston MC reference (128 steps, Brownian bridge)
    let n_ref = 30_000usize;
    let m_ref = 128usize;
    let dt = spec.maturity / (m_ref as f64);
    let sqrt_dt = dt.sqrt();
    let rho_p = (1.0 - spec.rho * spec.rho).sqrt();
    let df = (-spec.rate * spec.maturity).exp();
    let rng = PhiloxRng::new(888_4242);
    let mut ref_sum = 0.0;
    for p in 0..n_ref {
        for sign in [1.0, -1.0] {
            let mut ln_s = spec.spot.ln();
            let mut v = spec.v0;
            let mut surv = 1.0;
            for step in 0..m_ref {
                let z = rng.normal4(p as u64, step as u32);
                let dw_v = sqrt_dt * sign * z[0];
                let dw_p = sqrt_dt * sign * z[1];
                let dw_s = spec.rho * dw_v + rho_p * dw_p;
                let vp = v.max(0.0);
                let sv = vp.sqrt();
                let s_prev = ln_s.exp();
                ln_s += (spec.rate - spec.dividend - 0.5 * vp) * dt + sv * dw_s;
                v += spec.kappa * (spec.theta - vp) * dt + spec.sigma_v * sv * dw_v;
                let s_next = ln_s.exp();
                if s_prev <= 85.0 || s_next <= 85.0 {
                    surv = 0.0;
                    break;
                } else if vp > 1e-24 {
                    let expo = 2.0 * (s_prev / 85.0).ln() * (s_next / 85.0).ln() / (vp * dt);
                    surv *= 1.0 - (-expo).exp();
                }
            }
            let st = ln_s.exp();
            if surv > 0.0 && st > 100.0 {
                ref_sum += surv * df * (st - 100.0);
            }
        }
    }
    let ref_bar = ref_sum / ((2 * n_ref) as f64);
    assert_within_3se(
        "Heston Barrier price",
        bar_res.price.value,
        bar_res.price.standard_error,
        ref_bar,
        0.12,
    );
}

// ---------------------------------------------------------------------------
// 6. Bit-Determinism, <T: Real> AD Parity (Dual, Dual2, TapeVar), & Rollback
// ---------------------------------------------------------------------------

#[test]
fn bit_determinism_across_repeated_runs() {
    let spec = GbmBasketMlmcSpec::single_asset(
        100.0,
        0.25,
        0.01,
        0.05,
        1.0,
        4,
        GbmScheme::AntitheticMilstein,
    );
    let payoff = MlmcPayoff::DigitalCall {
        strike: 100.0,
        payout: 5.0,
    };
    let cfg = MlmcConfig {
        tolerance: 0.05,
        max_level: 4,
        min_samples: 64,
        seed: 42_4242,
    };
    let r1 = try_price_and_greeks_gbm_mlmc(
        &spec,
        &payoff,
        MlmcDiscontinuousMethod::VibratoAdaptiveBranch,
        &cfg,
    )
    .unwrap();
    let r2 = try_price_and_greeks_gbm_mlmc(
        &spec,
        &payoff,
        MlmcDiscontinuousMethod::VibratoAdaptiveBranch,
        &cfg,
    )
    .unwrap();
    assert_eq!(r1.price.value.to_bits(), r2.price.value.to_bits());
    assert_eq!(r1.delta.value.to_bits(), r2.delta.value.to_bits());
    assert_eq!(r1.gamma.value.to_bits(), r2.gamma.value.to_bits());
    assert_eq!(r1.vega.value.to_bits(), r2.vega.value.to_bits());
    assert_eq!(r1.total_work.to_bits(), r2.total_work.to_bits());

    let heston = HestonMlmcSpec {
        spot: 100.0,
        rate: 0.04,
        dividend: 0.01,
        maturity: 1.0,
        v0: 0.04,
        kappa: 2.0,
        theta: 0.04,
        sigma_v: 0.3,
        rho: -0.5,
        base_steps: 4,
    };
    let h1 = try_price_and_greeks_heston_mlmc(
        &heston,
        &MlmcPayoff::EuropeanCall { strike: 100.0 },
        MlmcDiscontinuousMethod::PathwiseAndFirstStepLrm,
        &cfg,
    )
    .unwrap();
    let h2 = try_price_and_greeks_heston_mlmc(
        &heston,
        &MlmcPayoff::EuropeanCall { strike: 100.0 },
        MlmcDiscontinuousMethod::PathwiseAndFirstStepLrm,
        &cfg,
    )
    .unwrap();
    assert_eq!(h1.price.value.to_bits(), h2.price.value.to_bits());
    assert_eq!(h1.delta.value.to_bits(), h2.delta.value.to_bits());
}

#[test]
fn generic_real_ad_parity_dual_dual2_and_tapevar_vs_crn_fd() {
    let alloc = MlmcFixedAllocation {
        samples_per_level: vec![64, 32, 16],
        seed: 9001,
    };

    // Test smooth European, Asian, VibratoSplit Digital, VibratoAdaptiveBranch Digital, and Barrier.
    let cases = [
        (
            "EuropeanCall",
            MlmcPayoff::EuropeanCall { strike: 100.0 },
            MlmcDiscontinuousMethod::PathwiseAndFirstStepLrm,
            false,
        ),
        (
            "AsianCall",
            MlmcPayoff::ArithmeticAsianCall { strike: 100.0 },
            MlmcDiscontinuousMethod::PathwiseAndFirstStepLrm,
            false,
        ),
        (
            "DigitalVibratoSplit",
            MlmcPayoff::DigitalCall {
                strike: 100.0,
                payout: 10.0,
            },
            MlmcDiscontinuousMethod::VibratoSplit,
            true,
        ),
        (
            "DigitalAdaptiveBranch",
            MlmcPayoff::DigitalCall {
                strike: 100.0,
                payout: 10.0,
            },
            MlmcDiscontinuousMethod::VibratoAdaptiveBranch,
            true,
        ),
        (
            "DownAndOutCall",
            MlmcPayoff::DownAndOutCall {
                strike: 100.0,
                barrier: 82.0,
            },
            MlmcDiscontinuousMethod::BrownianBridgeBarrier,
            false,
        ),
    ];

    let lift_payoff = |p: &MlmcPayoff<f64>| -> MlmcPayoff<Dual<2>> {
        match *p {
            MlmcPayoff::EuropeanCall { strike } => MlmcPayoff::EuropeanCall {
                strike: Dual::from_value(strike),
            },
            MlmcPayoff::ArithmeticAsianCall { strike } => MlmcPayoff::ArithmeticAsianCall {
                strike: Dual::from_value(strike),
            },
            MlmcPayoff::DigitalCall { strike, payout } => MlmcPayoff::DigitalCall {
                strike: Dual::from_value(strike),
                payout: Dual::from_value(payout),
            },
            MlmcPayoff::DownAndOutCall { strike, barrier } => MlmcPayoff::DownAndOutCall {
                strike: Dual::from_value(strike),
                barrier: Dual::from_value(barrier),
            },
            _ => unreachable!(),
        }
    };
    let lift_payoff_d2 = |p: &MlmcPayoff<f64>| -> MlmcPayoff<Dual2<2>> {
        match *p {
            MlmcPayoff::EuropeanCall { strike } => MlmcPayoff::EuropeanCall {
                strike: Dual2::from_value(strike),
            },
            MlmcPayoff::ArithmeticAsianCall { strike } => MlmcPayoff::ArithmeticAsianCall {
                strike: Dual2::from_value(strike),
            },
            MlmcPayoff::DigitalCall { strike, payout } => MlmcPayoff::DigitalCall {
                strike: Dual2::from_value(strike),
                payout: Dual2::from_value(payout),
            },
            MlmcPayoff::DownAndOutCall { strike, barrier } => MlmcPayoff::DownAndOutCall {
                strike: Dual2::from_value(strike),
                barrier: Dual2::from_value(barrier),
            },
            _ => unreachable!(),
        }
    };
    let tv_const = |v: f64| TapeVar::<f64>::from_f64(v);
    let lift_payoff_tv = |p: &MlmcPayoff<f64>| -> MlmcPayoff<TapeVar<f64>> {
        match *p {
            MlmcPayoff::EuropeanCall { strike } => MlmcPayoff::EuropeanCall {
                strike: tv_const(strike),
            },
            MlmcPayoff::ArithmeticAsianCall { strike } => MlmcPayoff::ArithmeticAsianCall {
                strike: tv_const(strike),
            },
            MlmcPayoff::DigitalCall { strike, payout } => MlmcPayoff::DigitalCall {
                strike: tv_const(strike),
                payout: tv_const(payout),
            },
            MlmcPayoff::DownAndOutCall { strike, barrier } => MlmcPayoff::DownAndOutCall {
                strike: tv_const(strike),
                barrier: tv_const(barrier),
            },
            _ => unreachable!(),
        }
    };

    let (s0, vol, q, r, t) = (100.0, 0.25, 0.01, 0.05, 1.0);
    for (name, payoff, method, check_second_order) in cases {
        let base_spec =
            GbmBasketMlmcSpec::single_asset(s0, vol, q, r, t, 4, GbmScheme::AntitheticMilstein);
        let p0 = try_price_gbm_mlmc_real(&base_spec, &payoff, method, &alloc).unwrap();

        // Central CRN FD
        let hs = 1e-5 * s0;
        let hv = 1e-6;
        let mut s_up = base_spec.clone();
        let mut s_dn = base_spec.clone();
        s_up.spots[0] += hs;
        s_dn.spots[0] -= hs;
        let p_su = try_price_gbm_mlmc_real(&s_up, &payoff, method, &alloc).unwrap();
        let p_sd = try_price_gbm_mlmc_real(&s_dn, &payoff, method, &alloc).unwrap();
        let fd_delta = (p_su - p_sd) / (2.0 * hs);
        let fd_gamma = (p_su - 2.0 * p0 + p_sd) / (hs * hs);

        let mut v_up = base_spec.clone();
        let mut v_dn = base_spec.clone();
        v_up.vols[0] += hv;
        v_dn.vols[0] -= hv;
        let p_vu = try_price_gbm_mlmc_real(&v_up, &payoff, method, &alloc).unwrap();
        let p_vd = try_price_gbm_mlmc_real(&v_dn, &payoff, method, &alloc).unwrap();
        let fd_vega = (p_vu - p_vd) / (2.0 * hv);
        let fd_volga = (p_vu - 2.0 * p0 + p_vd) / (hv * hv);

        // Dual<2>
        let spec_d1 = GbmBasketMlmcSpec::single_asset(
            Dual::<2>::variable(s0, 0),
            Dual::<2>::variable(vol, 1),
            Dual::from_value(q),
            Dual::from_value(r),
            Dual::from_value(t),
            4,
            GbmScheme::AntitheticMilstein,
        );
        let res_d1 =
            try_price_gbm_mlmc_real(&spec_d1, &lift_payoff(&payoff), method, &alloc).unwrap();
        assert!((res_d1.val - p0).abs() < 1e-13, "{name} Dual val mismatch");
        assert!(
            (res_d1.d[0] - fd_delta).abs() < 1e-6 * fd_delta.abs().max(1.0),
            "{name} Dual delta={} vs FD={}",
            res_d1.d[0],
            fd_delta
        );
        assert!(
            (res_d1.d[1] - fd_vega).abs() < 1e-6 * fd_vega.abs().max(1.0),
            "{name} Dual vega={} vs FD={}",
            res_d1.d[1],
            fd_vega
        );

        // Dual2<2>
        let spec_d2 = GbmBasketMlmcSpec::single_asset(
            Dual2::<2>::variable(s0, 0),
            Dual2::<2>::variable(vol, 1),
            Dual2::from_value(q),
            Dual2::from_value(r),
            Dual2::from_value(t),
            4,
            GbmScheme::AntitheticMilstein,
        );
        let res_d2 =
            try_price_gbm_mlmc_real(&spec_d2, &lift_payoff_d2(&payoff), method, &alloc).unwrap();
        assert!((res_d2.val - p0).abs() < 1e-13, "{name} Dual2 val mismatch");
        assert!(
            (res_d2.d1[0] - res_d1.d[0]).abs() < 1e-12,
            "{name} Dual2 d1[0] mismatch"
        );
        assert!(
            (res_d2.d1[1] - res_d1.d[1]).abs() < 1e-12,
            "{name} Dual2 d1[1] mismatch"
        );
        if check_second_order {
            assert!(
                (res_d2.d2[0][0] - fd_gamma).abs() < 1e-4 * fd_gamma.abs().max(1.0),
                "{name} Dual2 gamma={} vs FD={}",
                res_d2.d2[0][0],
                fd_gamma
            );
            assert!(
                (res_d2.d2[1][1] - fd_volga).abs() < 1e-3 * fd_volga.abs().max(1.0),
                "{name} Dual2 volga={} vs FD={}",
                res_d2.d2[1][1],
                fd_volga
            );
        }

        // TapeVar<f64>
        let guard = TapeScope::guard();
        let (s_tv, v_tv) = TapeScope::with_active(|t| (t.input(s0), t.input(vol)));
        let spec_tv = GbmBasketMlmcSpec::single_asset(
            s_tv,
            v_tv,
            tv_const(q),
            tv_const(r),
            tv_const(t),
            4,
            GbmScheme::AntitheticMilstein,
        );
        let out_tv =
            try_price_gbm_mlmc_real(&spec_tv, &lift_payoff_tv(&payoff), method, &alloc).unwrap();
        let grad = TapeScope::gradient_from(out_tv);
        assert!(
            (out_tv.val() - p0).abs() < 1e-13,
            "{name} TapeVar val mismatch"
        );
        assert!(
            (grad.gradient(s_tv) - res_d1.d[0]).abs() < 1e-11,
            "{name} TapeVar delta mismatch"
        );
        assert!(
            (grad.gradient(v_tv) - res_d1.d[1]).abs() < 1e-11,
            "{name} TapeVar vega mismatch"
        );
        let _ = guard.stop();
    }
}

#[test]
fn validation_and_tape_scope_rollback_on_every_error_branch() {
    let guard = TapeScope::guard();
    let x = TapeScope::with_active(|t| t.input(3.0));
    let y = x * x + x * 2.0; // dy/dx = 2x + 2 = 8.0
    let before = TapeScope::with_active(|t| (t.tape_id, t.len(), t.mark()));

    let valid_alloc = MlmcFixedAllocation {
        samples_per_level: vec![8, 4],
        seed: 1,
    };
    let valid_cfg = MlmcConfig {
        tolerance: 0.1,
        max_level: 3,
        min_samples: 8,
        seed: 1,
    };

    let check_tape_unchanged = |label: &str| {
        let now = TapeScope::with_active(|t| (t.tape_id, t.len(), t.mark()));
        assert_eq!(now, before, "tape leaked ops after error branch: {label}");
    };

    let tv = |v: f64| TapeScope::with_active(|t| t.input(v));
    let tvc = |v: f64| TapeVar::<f64>::from_f64(v);
    let make_tv_spec = |spot: f64, vol: f64, mat: f64, base_steps: usize| GbmBasketMlmcSpec {
        spots: vec![tv(spot)],
        vols: vec![tv(vol)],
        dividends: vec![tv(0.0)],
        weights: vec![tv(1.0)],
        corr: vec![1.0],
        rate: tv(0.05),
        maturity: tv(mat),
        base_steps,
        scheme: GbmScheme::AntitheticMilstein,
    };

    // Snapshot AFTER creating inputs used by error calls, or verify rollback of any ops inside the call:
    // Re-snapshot before each individual call to verify 0 ops leaked by the fallible entry point itself!
    macro_rules! assert_err_rollback {
        ($label:expr, $expr:expr, $pat:pat) => {{
            let snap = TapeScope::with_active(|t| (t.tape_id, t.len(), t.mark()));
            let res = $expr;
            assert!(
                matches!(res, Err($pat)),
                "{}: unexpected result {:?}",
                $label,
                res
            );
            let after = TapeScope::with_active(|t| (t.tape_id, t.len(), t.mark()));
            assert_eq!(after, snap, "{}: TapeScope leaked ops on Err", $label);
        }};
    }

    let ok_payoff_tv = MlmcPayoff::EuropeanCall { strike: tvc(100.0) };
    let ok_method = MlmcDiscontinuousMethod::PathwiseAndFirstStepLrm;

    // GBM <TapeVar> error branches (bind specs before snap so snap measures only ops inside the call)
    let s_bad_spot = make_tv_spec(0.0, 0.2, 1.0, 4);
    let s_bad_vol = make_tv_spec(100.0, -0.1, 1.0, 4);
    let s_bad_mat = make_tv_spec(100.0, 0.2, 0.0, 4);
    let s_bad_steps = make_tv_spec(100.0, 0.2, 1.0, 1);
    let s_overflow = make_tv_spec(100.0, 0.2, 1.0, usize::MAX);
    let s_nan_spot = make_tv_spec(f64::NAN, 0.2, 1.0, 4);
    let s_ok = make_tv_spec(100.0, 0.2, 1.0, 4);
    let p_bad_strike = MlmcPayoff::EuropeanCall { strike: tvc(0.0) };
    let p_bad_bar = MlmcPayoff::DownAndOutCall {
        strike: tvc(100.0),
        barrier: tvc(-1.0),
    };
    let a_empty = MlmcFixedAllocation {
        samples_per_level: vec![],
        seed: 1,
    };
    let a_zero = MlmcFixedAllocation {
        samples_per_level: vec![8, 0],
        seed: 1,
    };

    assert_err_rollback!(
        "spot<=0",
        try_price_gbm_mlmc_real(&s_bad_spot, &ok_payoff_tv, ok_method, &valid_alloc),
        MlmcGreeksError::InvalidInput(_)
    );
    assert_err_rollback!(
        "vol<=0",
        try_price_gbm_mlmc_real(&s_bad_vol, &ok_payoff_tv, ok_method, &valid_alloc),
        MlmcGreeksError::InvalidInput(_)
    );
    assert_err_rollback!(
        "maturity<=0",
        try_price_gbm_mlmc_real(&s_bad_mat, &ok_payoff_tv, ok_method, &valid_alloc),
        MlmcGreeksError::InvalidInput(_)
    );
    assert_err_rollback!(
        "base_steps<2",
        try_price_gbm_mlmc_real(&s_bad_steps, &ok_payoff_tv, ok_method, &valid_alloc),
        MlmcGreeksError::InvalidInput(_)
    );
    assert_err_rollback!(
        "fixed allocation step overflow",
        try_price_gbm_mlmc_real(
            &s_overflow,
            &MlmcPayoff::DownAndOutCall {
                strike: tvc(100.0),
                barrier: tvc(101.0)
            },
            MlmcDiscontinuousMethod::NaiveIndicator,
            &valid_alloc
        ),
        MlmcGreeksError::InvalidInput(_)
    );
    assert_err_rollback!(
        "nan spot",
        try_price_gbm_mlmc_real(&s_nan_spot, &ok_payoff_tv, ok_method, &valid_alloc),
        MlmcGreeksError::NonFinite(_)
    );
    assert_err_rollback!(
        "strike<=0",
        try_price_gbm_mlmc_real(&s_ok, &p_bad_strike, ok_method, &valid_alloc),
        MlmcGreeksError::InvalidInput(_)
    );
    assert_err_rollback!(
        "barrier<=0",
        try_price_gbm_mlmc_real(
            &s_ok,
            &p_bad_bar,
            MlmcDiscontinuousMethod::BrownianBridgeBarrier,
            &valid_alloc
        ),
        MlmcGreeksError::InvalidInput(_)
    );
    assert_err_rollback!(
        "empty alloc",
        try_price_gbm_mlmc_real(&s_ok, &ok_payoff_tv, ok_method, &a_empty),
        MlmcGreeksError::InvalidInput(_)
    );
    assert_err_rollback!(
        "zero sample count",
        try_price_gbm_mlmc_real(&s_ok, &ok_payoff_tv, ok_method, &a_zero),
        MlmcGreeksError::InvalidInput(_)
    );
    assert_err_rollback!(
        "bad method",
        try_price_gbm_mlmc_real(
            &s_ok,
            &ok_payoff_tv,
            MlmcDiscontinuousMethod::VibratoSplit,
            &valid_alloc
        ),
        MlmcGreeksError::InvalidInput(_)
    );

    // Non-SPD correlation & dimension mismatch
    let bad_corr_spec = GbmBasketMlmcSpec {
        spots: vec![100.0, 100.0],
        vols: vec![0.2, 0.2],
        dividends: vec![0.0, 0.0],
        weights: vec![0.5, 0.5],
        corr: vec![1.0, 1.0, 1.0, 1.0], // singular!
        rate: 0.05,
        maturity: 1.0,
        base_steps: 4,
        scheme: GbmScheme::AntitheticMilstein,
    };
    assert_err_rollback!(
        "non-spd corr",
        try_price_and_greeks_gbm_mlmc(
            &bad_corr_spec,
            &MlmcPayoff::BasketCall { strike: 100.0 },
            ok_method,
            &valid_cfg
        ),
        MlmcGreeksError::NonSpdCorrelation
    );

    let asym_corr_spec = GbmBasketMlmcSpec {
        corr: vec![1.0, 0.3, 0.1, 1.0],
        ..bad_corr_spec.clone()
    };
    assert_err_rollback!(
        "asymmetric corr",
        try_price_and_greeks_gbm_mlmc(
            &asym_corr_spec,
            &MlmcPayoff::BasketCall { strike: 100.0 },
            ok_method,
            &valid_cfg
        ),
        MlmcGreeksError::NonSpdCorrelation
    );

    let dim_mismatch_spec = GbmBasketMlmcSpec {
        corr: vec![1.0, 0.2, 0.2, 1.0],
        ..bad_corr_spec.clone()
    };
    assert_err_rollback!(
        "2D on 1D payoff",
        try_price_and_greeks_gbm_mlmc(
            &dim_mismatch_spec,
            &MlmcPayoff::EuropeanCall { strike: 100.0 },
            ok_method,
            &valid_cfg
        ),
        MlmcGreeksError::DimensionMismatch
    );

    // Config validation: tolerance <= 0, max_level == 0, max_level > 16
    let ok_f64 = GbmBasketMlmcSpec::single_asset(
        100.0,
        0.2,
        0.0,
        0.05,
        1.0,
        4,
        GbmScheme::AntitheticMilstein,
    );
    let ok_p = MlmcPayoff::EuropeanCall { strike: 100.0 };
    assert_err_rollback!(
        "tol<=0",
        try_price_and_greeks_gbm_mlmc(
            &ok_f64,
            &ok_p,
            ok_method,
            &MlmcConfig {
                tolerance: 0.0,
                ..valid_cfg
            }
        ),
        MlmcGreeksError::InvalidInput(_)
    );
    assert_err_rollback!(
        "max_level==0",
        try_price_and_greeks_gbm_mlmc(
            &ok_f64,
            &ok_p,
            ok_method,
            &MlmcConfig {
                max_level: 0,
                ..valid_cfg
            }
        ),
        MlmcGreeksError::InvalidInput(_)
    );
    assert_err_rollback!(
        "max_level>16",
        try_price_and_greeks_gbm_mlmc(
            &ok_f64,
            &ok_p,
            ok_method,
            &MlmcConfig {
                max_level: 17,
                ..valid_cfg
            }
        ),
        MlmcGreeksError::InvalidInput(_)
    );

    // Heston validation: v0 < 0, kappa < 0, theta < 0, sigma_v < 0, |rho| >= 1
    let ok_h = HestonMlmcSpec {
        spot: 100.0,
        rate: 0.04,
        dividend: 0.0,
        maturity: 1.0,
        v0: 0.04,
        kappa: 2.0,
        theta: 0.04,
        sigma_v: 0.3,
        rho: -0.5,
        base_steps: 4,
    };
    // At level 16 each stream provides 2^32 blocks of four normals.
    // A knocked-out barrier lets us test the exact limit without simulating it.
    let dead = MlmcPayoff::DownAndOutCall {
        strike: 100.0,
        barrier: 101.0,
    };
    let method = MlmcDiscontinuousMethod::NaiveIndicator;
    let max_steps = 1usize << (34 - 16);
    let alloc = MlmcFixedAllocation {
        samples_per_level: vec![1; 17],
        seed: 1,
    };
    let mut gbm = GbmBasketMlmcSpec {
        base_steps: max_steps,
        ..ok_f64
    };
    if usize::BITS >= 64 {
        assert_eq!(
            try_price_gbm_mlmc_real(&gbm, &dead, method, &alloc).unwrap(),
            0.0
        );
    }
    gbm.base_steps += 1;
    assert_err_rollback!(
        "GBM Philox cursor overflow",
        try_estimate_mlmc_rates(&gbm, &dead, method, MlmcGreekTarget::Price, 16, 4, 1),
        MlmcGreeksError::InvalidInput(_)
    );
    assert_err_rollback!(
        "two-factor Heston Philox cursor overflow",
        try_price_and_greeks_heston_mlmc(
            &HestonMlmcSpec {
                base_steps: max_steps / 2 + 1,
                ..ok_h
            },
            &dead,
            method,
            &MlmcConfig {
                max_level: 16,
                ..valid_cfg
            }
        ),
        MlmcGreeksError::InvalidInput(_)
    );
    assert_err_rollback!(
        "heston v0<0",
        try_price_and_greeks_heston_mlmc(
            &HestonMlmcSpec { v0: -0.01, ..ok_h },
            &ok_p,
            ok_method,
            &valid_cfg
        ),
        MlmcGreeksError::InvalidInput(_)
    );
    assert_err_rollback!(
        "heston kappa<0",
        try_price_and_greeks_heston_mlmc(
            &HestonMlmcSpec {
                kappa: -1.0,
                ..ok_h
            },
            &ok_p,
            ok_method,
            &valid_cfg
        ),
        MlmcGreeksError::InvalidInput(_)
    );
    assert_err_rollback!(
        "heston theta<0",
        try_price_and_greeks_heston_mlmc(
            &HestonMlmcSpec {
                theta: -0.01,
                ..ok_h
            },
            &ok_p,
            ok_method,
            &valid_cfg
        ),
        MlmcGreeksError::InvalidInput(_)
    );
    assert_err_rollback!(
        "heston sigma_v<0",
        try_price_and_greeks_heston_mlmc(
            &HestonMlmcSpec {
                sigma_v: -0.1,
                ..ok_h
            },
            &ok_p,
            ok_method,
            &valid_cfg
        ),
        MlmcGreeksError::InvalidInput(_)
    );
    assert_err_rollback!(
        "heston |rho|>=1",
        try_price_and_greeks_heston_mlmc(
            &HestonMlmcSpec { rho: 1.0, ..ok_h },
            &ok_p,
            ok_method,
            &valid_cfg
        ),
        MlmcGreeksError::InvalidInput(_)
    );
    assert_err_rollback!(
        "heston |rho|>1",
        try_price_and_greeks_heston_mlmc(
            &HestonMlmcSpec { rho: -1.05, ..ok_h },
            &ok_p,
            ok_method,
            &valid_cfg
        ),
        MlmcGreeksError::InvalidInput(_)
    );

    // Also verify post-input-creation rollback when a mid-computation NonFinite triggers inside <TapeVar>:
    // Overflowing spot=1e305, rate=100.0 triggers NonFinite (+inf) during path evolution AFTER pushing ops onto the tape!
    let overflow_spec = GbmBasketMlmcSpec::single_asset(
        tv(1e305),
        tv(0.2),
        tvc(0.0),
        tvc(100.0),
        tvc(1.0),
        4,
        GbmScheme::ExactLogEuler,
    );
    assert_err_rollback!(
        "mid-path NonFinite rollback",
        try_price_gbm_mlmc_real(&overflow_spec, &ok_payoff_tv, ok_method, &valid_alloc),
        MlmcGreeksError::NonFinite(_)
    );

    // Verify original upstream expression y = x^2 + 2x adjoint is completely uncorrupted.
    let _ = check_tape_unchanged;
    let grad = TapeScope::gradient_from(y);
    assert!((grad.gradient(x) - 8.0).abs() < 1e-13);
    let _ = guard.stop();
}

// ---------------------------------------------------------------------------
// 7. Regression Tests: Heston Barriers/Asian/Digitals, Vega Stability, AD,
//    Scale Invariance, VibratoSplit Telescoping, Deep-OTM, & Barrier LRM Vega
// ---------------------------------------------------------------------------

#[test]
fn heston_barrier_asian_and_naive_digital_greeks_regression() {
    // 1a. BS-limit Heston Barriers vs Reiner-Rubinstein (DOC(95, 94) & UOC(90, 115)).
    let bs_heston = HestonMlmcSpec {
        spot: 100.0,
        rate: 0.04,
        dividend: 0.01,
        maturity: 1.0,
        v0: 0.04,
        kappa: 0.0,
        theta: 0.04,
        sigma_v: 0.0,
        rho: 0.0,
        base_steps: 8,
    };
    let bar_cfg = MlmcConfig {
        tolerance: 0.03,
        max_level: 5,
        min_samples: 1024,
        seed: 7101,
    };
    for (label, payoff, k, b, is_call, is_down) in [
        (
            "Heston BS-limit DOC(95,94)",
            MlmcPayoff::DownAndOutCall {
                strike: 95.0,
                barrier: 94.0,
            },
            95.0,
            94.0,
            true,
            true,
        ),
        (
            "Heston BS-limit UOC(90,115)",
            MlmcPayoff::UpAndOutCall {
                strike: 90.0,
                barrier: 115.0,
            },
            90.0,
            115.0,
            true,
            false,
        ),
    ] {
        let res = try_price_and_greeks_heston_mlmc(
            &bs_heston,
            &payoff,
            MlmcDiscontinuousMethod::BrownianBridgeBarrier,
            &bar_cfg,
        )
        .unwrap();
        let oracle = reiner_rubinstein_oracle(100.0, k, b, 0.20, 1.0, 0.04, 0.01, is_call, is_down);
        assert_within_3se(
            &format!("{label} price"),
            res.price.value,
            res.price.standard_error,
            oracle.price,
            0.03,
        );
        assert_within_3se(
            &format!("{label} delta"),
            res.delta.value,
            res.delta.standard_error,
            oracle.delta,
            0.015,
        );
        assert_within_3se(
            &format!("{label} gamma"),
            res.gamma.value,
            res.gamma.standard_error,
            oracle.gamma,
            0.0025,
        );
        assert_within_3se(
            &format!("{label} vega"),
            res.vega.value,
            res.vega.standard_error,
            oracle.vega,
            0.3,
        );
    }

    // 1b. Nonzero-sigma_v Heston Barrier Delta & Gamma vs independent fine-grid CRN FD.
    let h_spec = HestonMlmcSpec {
        spot: 100.0,
        rate: 0.04,
        dividend: 0.01,
        maturity: 1.0,
        v0: 0.04,
        kappa: 2.0,
        theta: 0.04,
        sigma_v: 0.30,
        rho: -0.65,
        base_steps: 4,
    };
    let h_bar_fd_ref =
        |strike: f64, barrier: f64, is_down: bool, hs: f64| -> (f64, f64, f64, f64) {
            let n_ref = 60_000usize;
            let m_ref = 64usize;
            let dt = h_spec.maturity / (m_ref as f64);
            let sqrt_dt = dt.sqrt();
            let rho_p = (1.0 - h_spec.rho * h_spec.rho).sqrt();
            let df = (-h_spec.rate * h_spec.maturity).exp();
            let ln_b = barrier.ln();
            let rng = PhiloxRng::new(919_293);
            let mut d_sum = 0.0;
            let mut d_sq = 0.0;
            let mut g_sum = 0.0;
            let mut g_sq = 0.0;
            let spots = [100.0 - hs, 100.0, 100.0 + hs];
            for p in 0..n_ref {
                let mut pair_d = 0.0;
                let mut pair_g = 0.0;
                for sign in [1.0, -1.0] {
                    let mut vals = [0.0_f64; 3];
                    let mut ln_rel = 0.0_f64;
                    let mut v = h_spec.v0;
                    let mut survs = [1.0_f64; 3];
                    for step in 0..m_ref {
                        let z = rng.normal4(p as u64, step as u32);
                        let dw_v = sqrt_dt * sign * z[0];
                        let dw_p = sqrt_dt * sign * z[1];
                        let dw_s = h_spec.rho * dw_v + rho_p * dw_p;
                        let vp = v.max(0.0);
                        let sv = vp.sqrt();
                        let ln_prev_rel = ln_rel;
                        ln_rel += (h_spec.rate - h_spec.dividend - 0.5 * vp) * dt + sv * dw_s;
                        v += h_spec.kappa * (h_spec.theta - vp) * dt + h_spec.sigma_v * sv * dw_v;
                        for j in 0..3 {
                            if survs[j] == 0.0 {
                                continue;
                            }
                            let ln_s0 = spots[j].ln();
                            let la = ln_s0 + ln_prev_rel;
                            let lb = ln_s0 + ln_rel;
                            let alive_a = if is_down { la > ln_b } else { la < ln_b };
                            let alive_b = if is_down { lb > ln_b } else { lb < ln_b };
                            if !alive_a || !alive_b {
                                survs[j] = 0.0;
                            } else if vp > 1e-24 {
                                let expo = 2.0 * (la - ln_b) * (lb - ln_b) / (vp * dt);
                                survs[j] *= 1.0 - (-expo).exp();
                            }
                        }
                    }
                    for j in 0..3 {
                        let st = spots[j] * ln_rel.exp();
                        if survs[j] > 0.0 && st > strike {
                            vals[j] = survs[j] * df * (st - strike);
                        }
                    }
                    pair_d += 0.5 * (vals[2] - vals[0]) / (2.0 * hs);
                    pair_g += 0.5 * (vals[2] - 2.0 * vals[1] + vals[0]) / (hs * hs);
                }
                d_sum += pair_d;
                d_sq += pair_d * pair_d;
                g_sum += pair_g;
                g_sq += pair_g * pair_g;
            }
            let nf = n_ref as f64;
            let dm = d_sum / nf;
            let d_se = ((d_sq / nf - dm * dm).max(0.0) / nf).sqrt();
            let gm = g_sum / nf;
            let g_se = ((g_sq / nf - gm * gm).max(0.0) / nf).sqrt();
            (dm, d_se, gm, g_se)
        };
    let h_bar_cfg = MlmcConfig {
        tolerance: 0.04,
        max_level: 4,
        min_samples: 1024,
        seed: 7102,
    };
    for (label, payoff, k, b, is_down) in [
        (
            "Heston nonzero-sv DOC(95,88)",
            MlmcPayoff::DownAndOutCall {
                strike: 95.0,
                barrier: 88.0,
            },
            95.0,
            88.0,
            true,
        ),
        (
            "Heston nonzero-sv UOC(90,115)",
            MlmcPayoff::UpAndOutCall {
                strike: 90.0,
                barrier: 115.0,
            },
            90.0,
            115.0,
            false,
        ),
    ] {
        let res = try_price_and_greeks_heston_mlmc(
            &h_spec,
            &payoff,
            MlmcDiscontinuousMethod::BrownianBridgeBarrier,
            &h_bar_cfg,
        )
        .unwrap();
        let (fd_delta, fd_d_se, fd_gamma, fd_g_se) = h_bar_fd_ref(k, b, is_down, 1.5);
        assert_within_3se(
            &format!("{label} delta"),
            res.delta.value,
            res.delta.standard_error.hypot(fd_d_se),
            fd_delta,
            0.02,
        );
        assert_within_3se(
            &format!("{label} gamma"),
            res.gamma.value,
            res.gamma.standard_error.hypot(fd_g_se),
            fd_gamma,
            0.004,
        );
        // Verify exact telescoping on Heston Barrier Delta and Gamma.
        for tgt in [MlmcGreekTarget::Delta(0), MlmcGreekTarget::Gamma(0)] {
            let rr = try_estimate_mlmc_rates_heston(
                &h_spec,
                &payoff,
                MlmcDiscontinuousMethod::BrownianBridgeBarrier,
                tgt,
                3,
                2048,
                7103,
            )
            .unwrap();
            assert_telescoping(&format!("{label} {tgt:?}"), &rr);
        }
    }

    // 1c. Heston ArithmeticAsianCall Gamma: BS-limit (~ +0.032980) AND nonzero-sigma_v vs CRN FD.
    let asian_payoff = MlmcPayoff::ArithmeticAsianCall { strike: 100.0 };
    let asian_cfg = MlmcConfig {
        tolerance: 0.03,
        max_level: 4,
        min_samples: 1024,
        seed: 7104,
    };
    let bs_asian = try_price_and_greeks_heston_mlmc(
        &bs_heston,
        &asian_payoff,
        MlmcDiscontinuousMethod::PathwiseAndFirstStepLrm,
        &asian_cfg,
    )
    .unwrap();
    assert_within_3se(
        "Heston BS-limit Asian gamma",
        bs_asian.gamma.value,
        bs_asian.gamma.standard_error,
        0.032_980,
        0.0015,
    );

    let h_asian = try_price_and_greeks_heston_mlmc(
        &h_spec,
        &asian_payoff,
        MlmcDiscontinuousMethod::PathwiseAndFirstStepLrm,
        &asian_cfg,
    )
    .unwrap();
    let h_asian_price_ref = |spot: f64| -> f64 {
        let n_ref = 40_000usize;
        let m_ref = 64usize;
        let dt = h_spec.maturity / (m_ref as f64);
        let sqrt_dt = dt.sqrt();
        let rho_p = (1.0 - h_spec.rho * h_spec.rho).sqrt();
        let df = (-h_spec.rate * h_spec.maturity).exp();
        let rng = PhiloxRng::new(919_294);
        let mut sum = 0.0;
        for p in 0..n_ref {
            for sign in [1.0, -1.0] {
                let mut ln_s = 0.0_f64;
                let mut v = h_spec.v0;
                let mut acc = 0.0_f64;
                for step in 0..m_ref {
                    let z = rng.normal4(p as u64, step as u32);
                    let dw_v = sqrt_dt * sign * z[0];
                    let dw_p = sqrt_dt * sign * z[1];
                    let dw_s = h_spec.rho * dw_v + rho_p * dw_p;
                    let vp = v.max(0.0);
                    let sv = vp.sqrt();
                    let r_prev = ln_s.exp();
                    ln_s += (h_spec.rate - h_spec.dividend - 0.5 * vp) * dt + sv * dw_s;
                    v += h_spec.kappa * (h_spec.theta - vp) * dt + h_spec.sigma_v * sv * dw_v;
                    acc += 0.5 * (r_prev + ln_s.exp()) * dt;
                }
                let avg = spot * (acc / h_spec.maturity);
                if avg > 100.0 {
                    sum += df * (avg - 100.0);
                }
            }
        }
        sum / ((2 * n_ref) as f64)
    };
    let hs = 0.5;
    let ap0 = h_asian_price_ref(100.0);
    let apu = h_asian_price_ref(100.0 + hs);
    let apd = h_asian_price_ref(100.0 - hs);
    let a_fd_gamma = (apu - 2.0 * ap0 + apd) / (hs * hs);
    assert_within_3se(
        "Heston nonzero-sv Asian gamma",
        h_asian.gamma.value,
        h_asian.gamma.standard_error,
        a_fd_gamma,
        0.0025,
    );

    // 1d. Heston NaiveIndicator Digital Vega vs CosHestonEngine (zero bias + telescoping).
    let dig_payoff = MlmcPayoff::DigitalCall {
        strike: 100.0,
        payout: 10.0,
    };
    let naive_cfg = MlmcConfig {
        tolerance: 0.04,
        max_level: 3,
        min_samples: 2048,
        seed: 7105,
    };
    let naive_dig = try_price_and_greeks_heston_mlmc(
        &h_spec,
        &dig_payoff,
        MlmcDiscontinuousMethod::NaiveIndicator,
        &naive_cfg,
    )
    .unwrap();
    let cos = CosHestonEngine::default();
    let hp = HestonParams {
        v0: h_spec.v0,
        kappa: h_spec.kappa,
        theta: h_spec.theta,
        sigma_v: h_spec.sigma_v,
        rho: h_spec.rho,
    };
    let cos_dig = |params: &HestonParams<f64>| -> f64 {
        let hk = 1e-3;
        -10.0
            * (cos.price(
                params,
                h_spec.spot,
                100.0 + hk,
                h_spec.rate,
                h_spec.dividend,
                h_spec.maturity,
                true,
            ) - cos.price(
                params,
                h_spec.spot,
                100.0 - hk,
                h_spec.rate,
                h_spec.dividend,
                h_spec.maturity,
                true,
            ))
            / (2.0 * hk)
    };
    let h_sig = 1e-4;
    let s0_vol = h_spec.v0.sqrt();
    let cos_dig_vega = (cos_dig(&HestonParams {
        v0: (s0_vol + h_sig).powi(2),
        ..hp
    }) - cos_dig(&HestonParams {
        v0: (s0_vol - h_sig).powi(2),
        ..hp
    })) / (2.0 * h_sig);
    assert_within_3se(
        "Heston NaiveIndicator Digital vega",
        naive_dig.vega.value,
        naive_dig.vega.standard_error,
        cos_dig_vega,
        0.5,
    );
    let naive_rates = try_estimate_mlmc_rates_heston(
        &h_spec,
        &dig_payoff,
        MlmcDiscontinuousMethod::NaiveIndicator,
        MlmcGreekTarget::Vega(0),
        2,
        2048,
        7106,
    )
    .unwrap();
    assert_telescoping("Heston NaiveIndicator Digital vega", &naive_rates);
}

#[test]
fn heston_feller_violating_vega_and_digital_vibrato_beta_regression() {
    // 2a. Feller-violating European Call Vega (2*kappa*theta = 0.04 < sigma_v^2 = 0.81).
    let feller_spec = HestonMlmcSpec {
        spot: 100.0,
        rate: 0.04,
        dividend: 0.01,
        maturity: 1.0,
        v0: 0.04,
        kappa: 0.5,
        theta: 0.04,
        sigma_v: 0.90,
        rho: -0.75,
        base_steps: 4,
    };
    let feller_cfg = MlmcConfig {
        tolerance: 0.05,
        max_level: 5,
        min_samples: 1024,
        seed: 6161,
    };
    let res = try_price_and_greeks_heston_mlmc(
        &feller_spec,
        &MlmcPayoff::EuropeanCall { strike: 100.0 },
        MlmcDiscontinuousMethod::PathwiseAndFirstStepLrm,
        &feller_cfg,
    )
    .unwrap();
    let cos = CosHestonEngine::default();
    let hp = HestonParams {
        v0: feller_spec.v0,
        kappa: feller_spec.kappa,
        theta: feller_spec.theta,
        sigma_v: feller_spec.sigma_v,
        rho: feller_spec.rho,
    };
    let h_sig = 1e-4;
    let s0_vol = feller_spec.v0.sqrt();
    let cos_vega = (cos.price(
        &HestonParams {
            v0: (s0_vol + h_sig).powi(2),
            ..hp
        },
        100.0,
        100.0,
        0.04,
        0.01,
        1.0,
        true,
    ) - cos.price(
        &HestonParams {
            v0: (s0_vol - h_sig).powi(2),
            ..hp
        },
        100.0,
        100.0,
        0.04,
        0.01,
        1.0,
        true,
    )) / (2.0 * h_sig);
    assert_within_3se(
        "Feller-violating Heston Euro vega",
        res.vega.value,
        res.vega.standard_error,
        cos_vega,
        0.5,
    );
    assert!(
        res.vega.standard_error < 4.0,
        "Feller-violating Heston Euro vega SE={:.3} >= 4.0 (val={:.3})",
        res.vega.standard_error,
        res.vega.value
    );
    for seed in 6161..=6165 {
        let s_res = try_price_and_greeks_heston_mlmc(
            &feller_spec,
            &MlmcPayoff::EuropeanCall { strike: 100.0 },
            MlmcDiscontinuousMethod::PathwiseAndFirstStepLrm,
            &MlmcConfig { seed, ..feller_cfg },
        )
        .unwrap();
        assert!(
            s_res.vega.value > 0.0 && s_res.vega.standard_error < 4.0,
            "seed={seed}: Feller-violating Euro vega={:.3} +/- {:.3} (cos={cos_vega:.3})",
            s_res.vega.value,
            s_res.vega.standard_error
        );
        assert_within_3se(
            &format!("Feller-violating Euro vega seed={seed}"),
            s_res.vega.value,
            s_res.vega.standard_error,
            cos_vega,
            1.0,
        );
    }
    let feller_euro_rates = try_estimate_mlmc_rates_heston(
        &feller_spec,
        &MlmcPayoff::EuropeanCall { strike: 100.0 },
        MlmcDiscontinuousMethod::PathwiseAndFirstStepLrm,
        MlmcGreekTarget::Vega(0),
        5,
        2048,
        6166,
    )
    .unwrap();
    assert_telescoping("Feller-violating Euro vega", &feller_euro_rates);
    let v5_euro = feller_euro_rates.levels[5].variance;
    assert!(
        v5_euro < 20_000.0,
        "Feller-violating Euro vega V_5={v5_euro:.1} >= 20000 (variances={:?})",
        feller_euro_rates
            .levels
            .iter()
            .map(|l| l.variance)
            .collect::<Vec<_>>()
    );

    // Feller-violating Digital VibratoSplit: bounded V_5 < 5_000, accurate Vega vs COS, exact telescoping.
    let feller_dig = MlmcPayoff::DigitalCall {
        strike: 100.0,
        payout: 10.0,
    };
    let cos_dig_f = |params: &HestonParams<f64>| -> f64 {
        let hk = 1e-3;
        -10.0
            * (cos.price(params, 100.0, 100.0 + hk, 0.04, 0.01, 1.0, true)
                - cos.price(params, 100.0, 100.0 - hk, 0.04, 0.01, 1.0, true))
            / (2.0 * hk)
    };
    let cos_feller_dig_vega = (cos_dig_f(&HestonParams {
        v0: (s0_vol + h_sig).powi(2),
        ..hp
    }) - cos_dig_f(&HestonParams {
        v0: (s0_vol - h_sig).powi(2),
        ..hp
    })) / (2.0 * h_sig);
    let feller_dig_rates = try_estimate_mlmc_rates_heston(
        &feller_spec,
        &feller_dig,
        MlmcDiscontinuousMethod::VibratoSplit,
        MlmcGreekTarget::Vega(0),
        5,
        2048,
        6167,
    )
    .unwrap();
    assert_telescoping("Feller-violating Digital Vibrato vega", &feller_dig_rates);
    let v5_dig = feller_dig_rates.levels[5].variance;
    assert!(
        v5_dig < 5_000.0,
        "Feller-violating Digital Vibrato vega V_5={v5_dig:.1} >= 5000 (variances={:?})",
        feller_dig_rates
            .levels
            .iter()
            .map(|l| l.variance)
            .collect::<Vec<_>>()
    );
    let feller_dig_res = try_price_and_greeks_heston_mlmc(
        &feller_spec,
        &feller_dig,
        MlmcDiscontinuousMethod::VibratoSplit,
        &feller_cfg,
    )
    .unwrap();
    assert!(
        feller_dig_res.vega.standard_error < 4.0,
        "Feller-violating Digital Vibrato vega SE={:.3} >= 4.0",
        feller_dig_res.vega.standard_error
    );
    assert_within_3se(
        "Feller-violating Digital Vibrato vega",
        feller_dig_res.vega.value,
        feller_dig_res.vega.standard_error,
        cos_feller_dig_vega,
        0.5,
    );

    // Feller-violating Asian Call & BrownianBridgeBarrier BEL Vega telescoping & finiteness.
    for (label, payoff, method) in [
        (
            "Feller-violating Asian BEL vega",
            MlmcPayoff::ArithmeticAsianCall { strike: 100.0 },
            MlmcDiscontinuousMethod::PathwiseAndFirstStepLrm,
        ),
        (
            "Feller-violating Barrier BEL vega",
            MlmcPayoff::DownAndOutCall {
                strike: 95.0,
                barrier: 85.0,
            },
            MlmcDiscontinuousMethod::BrownianBridgeBarrier,
        ),
    ] {
        let rr = try_estimate_mlmc_rates_heston(
            &feller_spec,
            &payoff,
            method,
            MlmcGreekTarget::Vega(0),
            3,
            2048,
            6168,
        )
        .unwrap();
        assert_telescoping(label, &rr);
        assert!(rr.levels.iter().all(|l| l.variance.is_finite()));
    }

    // 2b. v0 == 0.0 gives exact vega == 0.0 (by convention dV / d(sqrt(v0)) = 2*sqrt(v0)*dV/dv0).
    let zero_v0 = HestonMlmcSpec {
        v0: 0.0,
        ..feller_spec
    };
    let z_res = try_price_and_greeks_heston_mlmc(
        &zero_v0,
        &MlmcPayoff::EuropeanCall { strike: 100.0 },
        MlmcDiscontinuousMethod::PathwiseAndFirstStepLrm,
        &MlmcConfig {
            tolerance: 0.2,
            max_level: 3,
            min_samples: 64,
            seed: 6162,
        },
    )
    .unwrap();
    assert_eq!(z_res.vega.value, 0.0);

    // 2c. Heston Digital VibratoSplit Vega: beta >= 0.8 on L=1..6 AND matches CosHestonEngine.
    let dig_spec = HestonMlmcSpec {
        spot: 100.0,
        rate: 0.04,
        dividend: 0.01,
        maturity: 1.0,
        v0: 0.04,
        kappa: 2.0,
        theta: 0.04,
        sigma_v: 0.35,
        rho: -0.65,
        base_steps: 4,
    };
    let dig_payoff = MlmcPayoff::DigitalCall {
        strike: 100.0,
        payout: 10.0,
    };
    let vega_rates = try_estimate_mlmc_rates_heston(
        &dig_spec,
        &dig_payoff,
        MlmcDiscontinuousMethod::VibratoSplit,
        MlmcGreekTarget::Vega(0),
        6,
        2048,
        6163,
    )
    .unwrap();
    assert!(
        vega_rates.beta >= 0.8,
        "Heston Digital VibratoSplit Vega beta={:.3} < 0.8 (variances={:?})",
        vega_rates.beta,
        vega_rates
            .levels
            .iter()
            .map(|l| l.variance)
            .collect::<Vec<_>>()
    );
    let dig_res = try_price_and_greeks_heston_mlmc(
        &dig_spec,
        &dig_payoff,
        MlmcDiscontinuousMethod::VibratoSplit,
        &MlmcConfig {
            tolerance: 0.05,
            max_level: 5,
            min_samples: 512,
            seed: 6164,
        },
    )
    .unwrap();
    let hp_d = HestonParams {
        v0: dig_spec.v0,
        kappa: dig_spec.kappa,
        theta: dig_spec.theta,
        sigma_v: dig_spec.sigma_v,
        rho: dig_spec.rho,
    };
    let cos_dig = |params: &HestonParams<f64>| -> f64 {
        let hk = 1e-3;
        -10.0
            * (cos.price(params, 100.0, 100.0 + hk, 0.04, 0.01, 1.0, true)
                - cos.price(params, 100.0, 100.0 - hk, 0.04, 0.01, 1.0, true))
            / (2.0 * hk)
    };
    let cos_dig_vega = (cos_dig(&HestonParams {
        v0: (0.2 + h_sig).powi(2),
        ..hp_d
    }) - cos_dig(&HestonParams {
        v0: (0.2 - h_sig).powi(2),
        ..hp_d
    })) / (2.0 * h_sig);
    assert_within_3se(
        "Heston Digital VibratoSplit vega",
        dig_res.vega.value,
        dig_res.vega.standard_error,
        cos_dig_vega,
        0.5,
    );
}

#[test]
fn real_ad_underflow_scale_vibrato_deep_otm_and_barrier_naive_vega_regressions() {
    // 4. Spot underflow to 0.0 on Digital Vibrato Dual2<2> returns finite Ok (0 NaN lanes),
    //    and non-finite derivative lanes on inputs are rejected cleanly.
    let spec_d2 = GbmBasketMlmcSpec::single_asset(
        Dual2::<2>::variable(100.0, 0),
        Dual2::<2>::variable(18.0, 1),
        Dual2::from_value(0.0),
        Dual2::from_value(0.02),
        Dual2::from_value(10.0),
        4,
        GbmScheme::ExactLogEuler,
    );
    let dig_d2 = MlmcPayoff::DigitalCall {
        strike: Dual2::from_value(100.0),
        payout: Dual2::from_value(10.0),
    };
    let alloc_4 = MlmcFixedAllocation {
        samples_per_level: vec![16, 8],
        seed: 42,
    };
    for method in [
        MlmcDiscontinuousMethod::VibratoSplit,
        MlmcDiscontinuousMethod::VibratoAdaptiveBranch,
    ] {
        let out = try_price_gbm_mlmc_real(&spec_d2, &dig_d2, method, &alloc_4).unwrap();
        assert!(
            out.all_lanes_finite(),
            "Digital {method:?} Dual2<2> leaked non-finite lane: {out:?}"
        );
    }
    let uoc_d2 = MlmcPayoff::UpAndOutCall {
        strike: Dual2::from_value(90.0),
        barrier: Dual2::from_value(115.0),
    };
    let uoc_out = try_price_gbm_mlmc_real(
        &spec_d2,
        &uoc_d2,
        MlmcDiscontinuousMethod::BrownianBridgeBarrier,
        &alloc_4,
    )
    .unwrap();
    assert!(
        uoc_out.all_lanes_finite(),
        "UpAndOutCall Dual2<2> leaked non-finite lane on spot underflow: {uoc_out:?}"
    );
    let bad_lane = Dual2::<2> {
        val: 100.0,
        d1: [f64::NAN, 0.0],
        d2: [[0.0; 2]; 2],
    };
    let bad_spec = GbmBasketMlmcSpec::single_asset(
        bad_lane,
        Dual2::from_value(0.2),
        Dual2::from_value(0.0),
        Dual2::from_value(0.05),
        Dual2::from_value(1.0),
        4,
        GbmScheme::ExactLogEuler,
    );
    assert!(matches!(
        try_price_gbm_mlmc_real(
            &bad_spec,
            &MlmcPayoff::EuropeanCall {
                strike: Dual2::from_value(100.0)
            },
            MlmcDiscontinuousMethod::PathwiseAndFirstStepLrm,
            &alloc_4,
        ),
        Err(MlmcGreeksError::NonFinite("spot"))
    ));

    // 5. Extreme-scale invariance for DownAndOutCall at s = 1e-165, 1.0, 1e155.
    let alloc_5 = MlmcFixedAllocation {
        samples_per_level: vec![4000, 2000, 1000],
        seed: 31415,
    };
    let mut ref_real_norm: Option<f64> = None;
    let mut ref_mc_norm: Option<(f64, f64, f64, f64)> = None;
    for s in [1.0_f64, 1e-165, 1e155] {
        let spec_s = GbmBasketMlmcSpec::single_asset(
            100.0 * s,
            0.25,
            0.01,
            0.05,
            1.0,
            4,
            GbmScheme::ExactLogEuler,
        );
        let payoff_s = MlmcPayoff::DownAndOutCall {
            strike: 100.0 * s,
            barrier: 85.0 * s,
        };
        let p_real = try_price_gbm_mlmc_real(
            &spec_s,
            &payoff_s,
            MlmcDiscontinuousMethod::BrownianBridgeBarrier,
            &alloc_5,
        )
        .unwrap();
        let p_norm = p_real / s;
        if let Some(r0) = ref_real_norm {
            assert!(
                (p_norm - r0).abs() <= 1e-11 * r0,
                "scale={s:.1e}: real barrier res/s={p_norm:.8} != {r0:.8}"
            );
        } else {
            ref_real_norm = Some(p_norm);
        }

        let cfg_s = MlmcConfig {
            tolerance: 0.25 * s,
            max_level: 3,
            min_samples: 128,
            seed: 31415,
        };
        let est = try_price_and_greeks_gbm_mlmc(
            &spec_s,
            &payoff_s,
            MlmcDiscontinuousMethod::BrownianBridgeBarrier,
            &cfg_s,
        )
        .unwrap();
        let tup = (
            est.price.value / s,
            est.delta.value,
            est.gamma.value * s,
            est.vega.value / s,
        );
        if let Some((p0, d0, g0, v0)) = ref_mc_norm {
            assert!((tup.0 - p0).abs() <= 1e-10 * p0.abs().max(1.0));
            assert!((tup.1 - d0).abs() <= 1e-10 * d0.abs().max(1.0));
            assert!((tup.2 - g0).abs() <= 1e-10 * g0.abs().max(1.0));
            assert!((tup.3 - v0).abs() <= 1e-10 * v0.abs().max(1.0));
        } else {
            ref_mc_norm = Some(tup);
        }
    }

    // 6. VibratoSplit large sigma*sqrt(h_c) exact telescoping (AntitheticMilstein vol=2.0 & Euler vol=1.5).
    let dig10 = MlmcPayoff::DigitalCall {
        strike: 100.0,
        payout: 10.0,
    };
    for (label, scheme, vol) in [
        (
            "VibratoSplit Milstein vol=2.0",
            GbmScheme::AntitheticMilstein,
            2.0,
        ),
        ("VibratoSplit Euler vol=1.5", GbmScheme::EulerMaruyama, 1.5),
    ] {
        let sp = GbmBasketMlmcSpec::single_asset(100.0, vol, 0.0, 0.03, 2.0, 2, scheme);
        let rep = try_estimate_mlmc_rates(
            &sp,
            &dig10,
            MlmcDiscontinuousMethod::VibratoSplit,
            MlmcGreekTarget::Price,
            2,
            20_000,
            6601,
        )
        .unwrap();
        assert_telescoping(label, &rep);
    }

    // 7. Deep-OTM smooth Digitals with tiny subnormal variance succeed under MlmcConfig::default().
    for (k, vol, scheme, method) in [
        (
            160.0,
            0.05,
            GbmScheme::ExactLogEuler,
            MlmcDiscontinuousMethod::VibratoAdaptiveBranch,
        ),
        (
            180.0,
            0.035,
            GbmScheme::AntitheticMilstein,
            MlmcDiscontinuousMethod::VibratoSplit,
        ),
    ] {
        let sp = GbmBasketMlmcSpec::single_asset(100.0, vol, 0.0, 0.02, 1.0, 4, scheme);
        let p = MlmcPayoff::DigitalCall {
            strike: k,
            payout: 10.0,
        };
        let res = try_price_and_greeks_gbm_mlmc(&sp, &p, method, &MlmcConfig::default()).unwrap();
        assert!(res.price.value.is_finite() && res.price.value >= 0.0);
    }

    // 8. GBM Barrier NaiveIndicator multi-step LRM Vega matches 32-step discrete CRN FD (~ -13.2679).
    let bar_spec =
        GbmBasketMlmcSpec::single_asset(100.0, 0.25, 0.01, 0.04, 1.0, 16, GbmScheme::ExactLogEuler);
    let uoc = MlmcPayoff::UpAndOutCall {
        strike: 90.0,
        barrier: 115.0,
    };
    let naive_bar_res = try_price_and_greeks_gbm_mlmc(
        &bar_spec,
        &uoc,
        MlmcDiscontinuousMethod::NaiveIndicator,
        &MlmcConfig {
            tolerance: 0.02,
            max_level: 1,
            min_samples: 4096,
            seed: 8801,
        },
    )
    .unwrap();
    // Reference 32-step discrete-monitored UpAndOutCall Vega via CRN FD on 200k paths.
    let eval_disc32 = |vol: f64| -> f64 {
        let n = 100_000usize;
        let m = 32usize;
        let dt = 1.0 / (m as f64);
        let sqrt_dt = dt.sqrt();
        let drift = (0.04 - 0.01 - 0.5 * vol * vol) * dt;
        let df = (-0.04_f64).exp();
        let rng = PhiloxRng::new(880_222);
        let mut sum = 0.0;
        for p in 0..n {
            for sign in [1.0, -1.0] {
                let mut s = 100.0;
                let mut alive = true;
                for b in 0..8u32 {
                    let zs = rng.normal4(p as u64, b);
                    for z in zs {
                        s *= (drift + vol * sqrt_dt * sign * z).exp();
                        if s >= 115.0 {
                            alive = false;
                            break;
                        }
                    }
                    if !alive {
                        break;
                    }
                }
                if alive && s > 90.0 {
                    sum += df * (s - 90.0);
                }
            }
        }
        sum / ((2 * n) as f64)
    };
    let hv = 1e-3;
    let fd32_vega = (eval_disc32(0.25 + hv) - eval_disc32(0.25 - hv)) / (2.0 * hv);
    assert_within_3se(
        "GBM Barrier NaiveIndicator multi-step LRM vega",
        naive_bar_res.vega.value,
        naive_bar_res.vega.standard_error,
        fd32_vega,
        0.5,
    );
    let naive_bar_rates = try_estimate_mlmc_rates(
        &bar_spec,
        &uoc,
        MlmcDiscontinuousMethod::NaiveIndicator,
        MlmcGreekTarget::Vega(0),
        2,
        4096,
        8802,
    )
    .unwrap();
    assert_telescoping("GBM Barrier NaiveIndicator LRM vega", &naive_bar_rates);
}

#[test]
fn heston_small_sigma_v_naive_digital_and_barrier_vega_regression() {
    let bs_dig = bs_digital_oracle(100.0, 100.0, 0.20, 1.0, 0.04, 0.01, 10.0, true);
    let dig_payoff = MlmcPayoff::DigitalCall {
        strike: 100.0,
        payout: 10.0,
    };
    let bar_payoff = MlmcPayoff::DownAndOutCall {
        strike: 95.0,
        barrier: 80.0,
    };
    let bs_bar = reiner_rubinstein_oracle(100.0, 95.0, 80.0, 0.20, 1.0, 0.04, 0.01, true, true);
    let cfg = MlmcConfig {
        tolerance: 0.05,
        max_level: 3,
        min_samples: 2048,
        seed: 9101,
    };

    for sigma_v in [0.0, f64::MIN_POSITIVE, 1e-160, 1e-8, 1e-4] {
        // Digital NaiveIndicator: BS-limit Vega (~ -4.7853) with zero 1/sigma_v blowup.
        let dig_spec = HestonMlmcSpec {
            spot: 100.0,
            rate: 0.04,
            dividend: 0.01,
            maturity: 1.0,
            v0: 0.04,
            kappa: 0.0,
            theta: 0.04,
            sigma_v,
            rho: -0.5,
            base_steps: 4,
        };
        let dig_res = try_price_and_greeks_heston_mlmc(
            &dig_spec,
            &dig_payoff,
            MlmcDiscontinuousMethod::NaiveIndicator,
            &cfg,
        )
        .unwrap();
        assert!(
            dig_res.vega.value.is_finite() && dig_res.vega.standard_error < 1.0,
            "sigma_v={sigma_v:.2e} Digital NaiveIndicator vega={:.4} +/- {:.4}",
            dig_res.vega.value,
            dig_res.vega.standard_error
        );
        assert_within_3se(
            &format!("Heston small-sigma_v={sigma_v:.2e} Digital NaiveIndicator vega"),
            dig_res.vega.value,
            dig_res.vega.standard_error,
            bs_dig.vega,
            0.2,
        );

        // Barrier NaiveIndicator across rho = 0.0 and rho = -0.5: finite, small SE, matches BS limit.
        for rho in [0.0, -0.5] {
            let bar_spec = HestonMlmcSpec {
                spot: 100.0,
                rate: 0.04,
                dividend: 0.01,
                maturity: 1.0,
                v0: 0.04,
                kappa: 0.0,
                theta: 0.04,
                sigma_v,
                rho,
                base_steps: 4,
            };
            let bar_res = try_price_and_greeks_heston_mlmc(
                &bar_spec,
                &bar_payoff,
                MlmcDiscontinuousMethod::NaiveIndicator,
                &cfg,
            )
            .unwrap();
            assert!(
                bar_res.vega.value.is_finite() && bar_res.vega.standard_error < 2.5,
                "sigma_v={sigma_v:.2e} rho={rho} Barrier NaiveIndicator vega={:.4} +/- {:.4}",
                bar_res.vega.value,
                bar_res.vega.standard_error
            );
            assert_within_3se(
                &format!(
                    "Heston small-sigma_v={sigma_v:.2e} rho={rho} Barrier NaiveIndicator vega"
                ),
                bar_res.vega.value,
                bar_res.vega.standard_error,
                bs_bar.vega,
                2.0,
            );
        }
    }

    // Verify exact telescoping for both NaiveIndicator Digital and Barrier at tiny sigma_v.
    let tiny_spec = HestonMlmcSpec {
        spot: 100.0,
        rate: 0.04,
        dividend: 0.01,
        maturity: 1.0,
        v0: 0.04,
        kappa: 1.5,
        theta: 0.04,
        sigma_v: 1e-8,
        rho: -0.5,
        base_steps: 4,
    };
    for (label, payoff) in [
        ("Heston tiny-sv Naive Digital vega", dig_payoff),
        ("Heston tiny-sv Naive Barrier vega", bar_payoff),
    ] {
        let rr = try_estimate_mlmc_rates_heston(
            &tiny_spec,
            &payoff,
            MlmcDiscontinuousMethod::NaiveIndicator,
            MlmcGreekTarget::Vega(0),
            2,
            2048,
            9102,
        )
        .unwrap();
        assert_telescoping(label, &rr);
    }
}

#[test]
fn gbm_barrier_naive_indicator_subdivides_first_macro_step_regression() {
    let spec =
        GbmBasketMlmcSpec::single_asset(100.0, 0.25, 0.01, 0.04, 1.0, 2, GbmScheme::ExactLogEuler);
    let payoff = MlmcPayoff::UpAndOutCall {
        strike: 90.0,
        barrier: 105.0,
    };
    let cfg = MlmcConfig {
        tolerance: 0.01,
        max_level: 6,
        min_samples: 2048,
        seed: 8805,
    };
    let res = try_price_and_greeks_gbm_mlmc(
        &spec,
        &payoff,
        MlmcDiscontinuousMethod::NaiveIndicator,
        &cfg,
    )
    .unwrap();
    // Exact 128-step discrete-monitored UpAndOutCall(90, 105) price is ~0.1976 (no [0, h0] blind spot).
    assert_within_3se(
        "GBM Barrier NaiveIndicator [0, h0] subdivided price",
        res.price.value,
        res.price.standard_error,
        0.1976,
        0.02,
    );

    // try_price_gbm_mlmc_real matches try_price_and_greeks_gbm_mlmc price under the same allocation.
    let alloc = MlmcFixedAllocation {
        samples_per_level: res
            .price
            .diagnostics
            .report
            .levels
            .iter()
            .map(|l| l.samples)
            .collect(),
        seed: 8806,
    };
    let p_real = try_price_gbm_mlmc_real(
        &spec,
        &payoff,
        MlmcDiscontinuousMethod::NaiveIndicator,
        &alloc,
    )
    .unwrap();
    assert_within_3se(
        "GBM Barrier NaiveIndicator try_price_gbm_mlmc_real vs adaptive",
        p_real,
        res.price.standard_error * std::f64::consts::SQRT_2,
        res.price.value,
        0.01,
    );

    // Exact telescoping for Price, Delta, and Vega across all 3 GbmSchemes on NaiveIndicator Barrier.
    for scheme in [
        GbmScheme::ExactLogEuler,
        GbmScheme::AntitheticMilstein,
        GbmScheme::EulerMaruyama,
    ] {
        let sp = GbmBasketMlmcSpec::single_asset(100.0, 0.25, 0.01, 0.04, 1.0, 2, scheme);
        for tgt in [
            MlmcGreekTarget::Price,
            MlmcGreekTarget::Delta(0),
            MlmcGreekTarget::Vega(0),
        ] {
            let rr = try_estimate_mlmc_rates(
                &sp,
                &payoff,
                MlmcDiscontinuousMethod::NaiveIndicator,
                tgt,
                2,
                4096,
                8807,
            )
            .unwrap();
            assert_telescoping(&format!("GBM NaiveBarrier {scheme:?} {tgt:?}"), &rr);
        }
    }
}

#[test]
fn small_vol_gbm_and_zero_variance_heston_barrier_delta_regression() {
    let payoff = MlmcPayoff::DownAndOutCall {
        strike: 95.0,
        barrier: 80.0,
    };
    let det_price = (-0.04_f64).exp() * (100.0 * (0.03_f64).exp() - 95.0); // ~ 7.7300
    let det_delta = (-0.01_f64).exp(); // ~ 0.99005
    let cfg = MlmcConfig {
        tolerance: 0.05,
        max_level: 3,
        min_samples: 64,
        seed: 9401,
    };

    // GBM BrownianBridgeBarrier & NaiveIndicator at vol = 1e-80 and 1e-160.
    for vol in [1e-80_f64, 1e-160_f64] {
        let spec = GbmBasketMlmcSpec::single_asset(
            100.0,
            vol,
            0.01,
            0.04,
            1.0,
            4,
            GbmScheme::ExactLogEuler,
        );
        for method in [
            MlmcDiscontinuousMethod::BrownianBridgeBarrier,
            MlmcDiscontinuousMethod::NaiveIndicator,
        ] {
            let res = try_price_and_greeks_gbm_mlmc(&spec, &payoff, method, &cfg).unwrap();
            assert!(
                (res.price.value - det_price).abs() < 1e-10,
                "GBM vol={vol:.0e} {method:?} price={:.8} vs {det_price:.8}",
                res.price.value
            );
            assert!(
                (res.delta.value - det_delta).abs() < 1e-10,
                "GBM vol={vol:.0e} {method:?} delta={:.8} vs {det_delta:.8}",
                res.delta.value
            );
            assert!(res.gamma.value.is_finite() && res.gamma.value.abs() < 1e-12);
            assert!(res.vega.value.is_finite() && res.vega.value.abs() < 1e-12);
        }
    }

    // Heston BrownianBridgeBarrier & NaiveIndicator at zero variance (v0 = kappa = theta = sigma_v = 0).
    let zero_h = HestonMlmcSpec {
        spot: 100.0,
        rate: 0.04,
        dividend: 0.01,
        maturity: 1.0,
        v0: 0.0,
        kappa: 0.0,
        theta: 0.0,
        sigma_v: 0.0,
        rho: -0.5,
        base_steps: 4,
    };
    for method in [
        MlmcDiscontinuousMethod::BrownianBridgeBarrier,
        MlmcDiscontinuousMethod::NaiveIndicator,
    ] {
        let res = try_price_and_greeks_heston_mlmc(&zero_h, &payoff, method, &cfg).unwrap();
        assert!(
            (res.price.value - det_price).abs() < 1e-10,
            "Heston zero-var {method:?} price={:.8} vs {det_price:.8}",
            res.price.value
        );
        assert!(
            (res.delta.value - det_delta).abs() < 1e-10,
            "Heston zero-var {method:?} delta={:.8} vs {det_delta:.8}",
            res.delta.value
        );
        assert_eq!(res.gamma.value, 0.0);
        assert_eq!(res.vega.value, 0.0);
    }
}
