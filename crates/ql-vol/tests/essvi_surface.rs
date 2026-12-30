use ql_vol::{
    AdEssviSlice as Slice, AdEssviSurface as Surface, CalibratedEssviSurface as Fit,
    MingoneGlobalArbitrageFreeEssviSpec as Raw, SmileStrikeQuote,
    evaluate_mingone_global_arbitrage_free_essvi as evaluate,
    try_evaluate_mingone_global_arbitrage_free_essvi as checked,
};

#[test]
fn raw_levels_are_repaired_and_extreme_coordinates_stay_finite() {
    let mut raw = Raw {
        expiries: vec![1., 2.],
        raw_theta_increments: vec![-3., -5.],
        raw_rho_params: vec![-2., 2.],
        raw_psi_fractions: vec![8., 8.],
        test_log_moneyness_grid: vec![-1., -0.1, 0., 0.1, 1.],
    };
    let r = checked(&raw).unwrap();
    assert!(r.min_durrleman_butterfly_g > 0. && r.min_calendar_variance_spread > 0.);
    assert_eq!(evaluate(&raw), r);
    raw.raw_theta_increments = vec![1000., -1000.];
    raw.raw_psi_fractions = vec![-1000., 1000.];
    let r = checked(&raw).unwrap();
    assert!(r.calibrated_thetas[0] > 1000. && r.calibrated_psis[0] > 0.);
    raw.expiries[1] = 0.;
    assert!(checked(&raw).is_err());
    assert!(evaluate(&raw).atm_skew_slice0.is_nan());
}

fn slice(expiry: f64, theta: f64, rho: f64, psi: f64) -> Slice<f64> {
    Slice {
        forward: 1.,
        expiry,
        theta,
        rho,
        psi,
    }
}

#[test]
fn increasing_atm_and_wings_can_still_cross() {
    let a = slice(1., 0.04, 0.5, 0.1);
    let b = slice(2., 0.041, 0.5, 0.2);
    let k = (-0.1_f64).exp();
    assert!(a.total_variance(k) > b.total_variance(k));
    let s = Surface::try_new(vec![a, b]).unwrap();
    assert!(!s.is_arbitrage_free(&[-0.1, 0., 0.1]));
    assert!(!s.is_arbitrage_free(&[0.]));
}

type Quotes = (f64, f64, Vec<SmileStrikeQuote>);
fn quotes(s: Slice<f64>) -> Quotes {
    let qs = [-0.4_f64, -0.2, 0., 0.2, 0.4]
        .into_iter()
        .map(|k| SmileStrikeQuote {
            strike: s.forward * k.exp(),
            market_vol: s.implied_vol(s.forward * k.exp()),
            weight: 1.,
        })
        .collect();
    (s.expiry, s.forward, qs)
}

fn check_vegas(market: &[Quotes], expiry: f64, strike: f64) -> Vec<f64> {
    let fit = Fit::calibrate(market).unwrap();
    assert!(fit.surface.is_arbitrage_free(&[-1., -0.1, 0., 0.1, 1.]));
    let (price, vegas) = fit.vol_and_quote_vega(expiry, strike);
    assert!((price - fit.surface.implied_vol(expiry, strike)).abs() < 1e-14);
    for (j, &vega) in vegas.iter().enumerate() {
        let bumped = |h: f64| {
            let mut input = market.to_vec();
            input[j / 5].2[j % 5].market_vol += h;
            Fit::calibrate(&input)
                .unwrap()
                .surface
                .implied_vol(expiry, strike)
        };
        let fd = (bumped(1e-6) - bumped(-1e-6)) / 2e-6;
        assert!((vega - fd).abs() < 2e-5, "quote {j} AD={vega} FD={fd}");
    }
    vegas
}

#[test]
fn short_extrapolation_starts_at_zero_variance_and_retains_vegas() {
    let first = slice(1., 0.04, -0.4, 0.12);
    let market = [quotes(first)];
    let fit = Fit::calibrate(&market).unwrap();
    let k = 1.1;
    let (at_pillar, pillar_vegas) = fit.vol_and_quote_vega(1., k);
    for t in [0.25, 1e-16] {
        let (vol, vegas) = fit.vol_and_quote_vega(t, k);
        assert!((vol - at_pillar).abs() < 1e-14);
        assert!((fit.surface.implied_vol(t, k) - vol).abs() < 1e-14);
        assert!((fit.surface.total_variance(t, k) / t - vol * vol).abs() < 1e-14);
        for (v, p) in vegas.iter().zip(&pillar_vegas) {
            assert!((v - p).abs() < 1e-14);
        }
    }
    check_vegas(&market, 0.25, k);
    assert_eq!(fit.surface.total_variance(0., k), 0.);
    for t in [0., -1., f64::NAN, f64::INFINITY] {
        assert_eq!(
            fit.vol_and_quote_vega(t, k),
            (0., vec![0.; market[0].2.len()])
        );
    }
}

#[test]
fn nearby_short_expiries_keep_distinct_total_variances() {
    let first = slice(1e-16, 4e-18, 0., 0.);
    let second = slice(3e-16, 2.4e-17, 0., 0.);
    let surface = Surface::try_new(vec![first, second]).unwrap();
    assert!((first.implied_vol(1.) - 0.2).abs() < 1e-15);
    assert!((surface.implied_vol(2e-16, 1.) - 0.07_f64.sqrt()).abs() < 1e-15);
}

#[test]
fn short_extrapolation_keeps_moving_expiry_curvature() {
    use ql_ad::Dual2;
    let c = Dual2::<1>::from_value;
    let first = Slice {
        forward: c(1.),
        expiry: Dual2::variable(2., 0),
        theta: c(0.08),
        rho: c(-0.2),
        psi: c(0.1),
    };
    let surface = Surface::try_new(vec![first]).unwrap();
    let w = surface.total_variance(0.5, c(1.));
    assert!((w.val - 0.02).abs() < 1e-15);
    assert!((w.d1[0] + 0.01).abs() < 1e-15);
    assert!((w.d2[0][0] - 0.01).abs() < 1e-15);
}

#[test]
fn repaired_quote_fit_transmits_cross_expiry_vegas() {
    let market = [
        quotes(slice(1., 0.06, -0.8, 0.16)),
        quotes(slice(2., 0.04, 0.8, 0.16)),
    ];
    let v = check_vegas(&market, 2., 1.);
    assert!(v[2].abs() > 0.1);
    check_vegas(&market, 1.5, 0.9);
}

#[test]
fn interior_smiles_reprice_and_singular_fits_fail() {
    let mut market = [
        quotes(slice(1., 0.04, -0.4, 0.12)),
        quotes(slice(2., 0.09, -0.3, 0.18)),
    ];
    let fit = Fit::calibrate(&market).unwrap();
    for (t, _, qs) in &market {
        for q in qs {
            assert!((fit.surface.implied_vol(*t, q.strike) - q.market_vol).abs() < 1e-9);
        }
    }
    check_vegas(&market, 1.5, 1.1);
    for q in &mut market[0].2 {
        q.weight = 1e-30;
    }
    let scaled = Fit::calibrate(&market).unwrap();
    assert_eq!(fit.surface, scaled.surface);
    assert_eq!(
        fit.vol_and_quote_vega(1.5, 1.1),
        scaled.vol_and_quote_vega(1.5, 1.1)
    );
    assert_eq!(scaled.quotes[0].weight, 1e-30);
    for q in &mut market[0].2 {
        q.market_vol = 0.2;
    }
    assert!(Fit::calibrate(&market).is_err());
}

#[test]
fn raw_interior_coordinates_keep_the_original_map_and_gradient() {
    use ql_ad::Dual;
    let c = Dual::<1>::from_value;
    let r = checked(&Raw {
        expiries: vec![c(1.)],
        raw_theta_increments: vec![c(-3.)],
        raw_rho_params: vec![c(-0.2)],
        raw_psi_fractions: vec![Dual::variable(0., 0)],
        test_log_moneyness_grid: vec![c(0.)],
    })
    .unwrap();
    let theta = (-3_f64).exp().ln_1p() + 1e-4;
    let rho = 0.95 * (-0.2_f64).tanh();
    let cap = (3.95 * theta / (1. + rho.abs())).sqrt();
    assert!((r.calibrated_thetas[0].val - theta).abs() < 1e-14);
    assert!((r.calibrated_psis[0].val - 0.5 * cap).abs() < 1e-14);
    assert!((r.calibrated_psis[0].d[0] - 0.25 * cap).abs() < 1e-14);
}

#[test]
fn positive_strike_and_forward_need_no_representable_quotient() {
    use ql_ad::Dual2;
    let c = Dual2::<1>::from_value;
    for (f, k) in [(1e-300_f64, 1e100_f64), (1e100, 1e-300)] {
        let s = Slice {
            forward: c(f),
            expiry: c(1.),
            theta: c(0.04),
            rho: c(-0.4),
            psi: Dual2::variable(0.1, 0),
        };
        let y = k.ln() - f.ln();
        let x = 0.1 * y - 0.4 * 0.04;
        let r = x.hypot(0.04 * 0.84_f64.sqrt());
        let w = s.total_variance(c(k));
        assert!((w.val - (0.04 - 0.04 * y + r) / 2.).abs() < 3e-14);
        assert!((w.d1[0] - 0.5 * y * (x / r - 0.4)).abs() < 3e-13);
        assert!((w.d2[0][0] - 0.5 * y.powi(2) * 0.84 * 0.04_f64.powi(2) / r.powi(3)).abs() < 2e-11);
    }
}

#[test]
fn annualization_and_time_interpolation_keep_the_active_variance_and_clock() {
    use ql_ad::{Dual2, Jet1, Real};
    type J = Jet1<Dual2<1>>;
    let x = J::variable(Dual2::variable(1., 0));
    for (t, theta, vol) in [(1e-300, 1e60, 1e180), (1e200, 1e-200, 1e-200)] {
        let s = Slice {
            forward: J::one(),
            expiry: J::from_f64(t),
            theta: x * theta,
            rho: J::zero(),
            psi: J::zero(),
        };
        let v = s.implied_vol(J::one());
        for (z, expected) in [
            (v.v.val, 1.),
            (v.dv.val, 0.5),
            (v.dv.d1[0], -0.25),
            (v.dv.d2[0][0], 0.375),
        ] {
            assert!(
                (z / vol - expected).abs() < 1e-13,
                "{z} vs {expected} times {vol}"
            );
        }
    }
    let surface = Surface::try_new(vec![slice(1e300, 1e290, 0., 0.)]).unwrap();
    assert!((surface.total_variance(1e-40, 1.) / 1e-50 - 1.).abs() < 1e-14);
    let stretched = Surface::try_new(vec![slice(1e-40, 1e-50, 0., 0.), surface.slices[0]]).unwrap();
    assert!((stretched.total_variance(2e-40, 1.) / 2e-50 - 1.).abs() < 1e-14);

    let a = Slice {
        forward: 1e18,
        ..slice(0.1, 0.04, -0.3, 0.1)
    };
    let b = slice(4., 0.09, -0.3, 0.12);
    let t = b.expiry.next_down();
    let w = (b.expiry - t) / (b.expiry - a.expiry);
    let f = b.forward + w * (a.forward - b.forward);
    let atm = b.theta + w * (a.theta - b.theta);
    let surface = Surface::try_new(vec![a, b]).unwrap();
    assert!((surface.total_variance(t, f) - atm).abs() < 1e-15);
}

#[test]
fn subnormal_raw_slices_use_the_same_relative_butterfly_cap() {
    let theta = f64::from_bits(1);
    for factor in [2., 2.01] {
        let smile = slice(1., theta, 0., theta.sqrt() * factor);
        let e = Surface::try_new(vec![smile]).unwrap();
        assert_eq!(e.is_arbitrage_free(&[0.]), factor == 2.);
    }
}

#[test]
fn wing_ratio_order_preserves_ties_and_survives_underflow() {
    // Both ratios round to five. Multiplying the first ψ by the θ
    // ratio instead would round it down to the next float below 0.75.
    let tied = Surface::try_new(vec![slice(1., 0.1, 0., 0.5), slice(2., 0.15, 0., 0.75)]).unwrap();
    assert!(tied.is_arbitrage_free(&[-0.1, 0., 0.1]));
    let tiny = f64::from_bits(1);
    let shrinking =
        Surface::try_new(vec![slice(1., 0.1, 0., tiny), slice(2., 0.15, 0.1, tiny)]).unwrap();
    assert!(!shrinking.is_arbitrage_free(&[0.]));
    let first = slice(1., 1e200, 0., 1e-200);
    for (psi, ordered) in [(1.5e-200, true), (3e-200, false)] {
        let surface = Surface::try_new(vec![first, slice(2., 2e200, 0., psi)]).unwrap();
        assert_eq!(surface.is_arbitrage_free(&[0.]), ordered);
    }
}
