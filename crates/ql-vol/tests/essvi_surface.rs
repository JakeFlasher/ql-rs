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
