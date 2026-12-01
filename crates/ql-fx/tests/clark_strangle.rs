use ql_ad::{Dual2, Real};
use ql_fx::{
    ClarkFxDeltaConventionSpec as Spec, ClarkFxSmileCalibrationReport as Report, ClarkSmileError,
    FxDeltaError, calibrate_clark_fx_delta_smile, try_calibrate_clark_fx_delta_smile,
};
use ql_vol::black76_price;
fn close(a: f64, b: f64, t: f64) {
    assert!((a - b).abs() < t, "{a} vs {b} (tol {t})");
}
fn spec<T: Real>(v: [T; 8], dt: usize) -> Spec<T> {
    let [spot, rd, rf, t, atm, rr, ms, k] = v;
    Spec {
        spot,
        r_dom: rd,
        r_for: rf,
        expiry: t,
        atm_vol: atm,
        rr_25d: rr,
        market_strangle_25d: ms,
        is_premium_included_delta: dt >= 2,
        is_forward_delta: dt % 2 == 1,
        query_strike: k,
    }
}
const BASE: [f64; 8] = [1.17, 0.053, 0.012, 1.4, 0.17, 0.065, 0.009, 1.134];
fn premiums(s: &Spec<f64>, c: &Report<f64>) -> (f64, f64) {
    let f = s.spot * ((s.r_dom - s.r_for) * s.expiry).exp();
    let df = (-s.r_dom * s.expiry).exp();
    let ks = [c.k_25d_put_smile, c.k_atm_dns, c.k_25d_call_smile].map(f64::ln);
    let v = [
        s.atm_vol + c.calibrated_smile_bf_25d - s.rr_25d / 2.,
        s.atm_vol,
        s.atm_vol + c.calibrated_smile_bf_25d + s.rr_25d / 2.,
    ];
    let quote = |k: f64| {
        let x = k.ln();
        (0..3)
            .map(|i| {
                let a = (i + 1) % 3;
                let b = (i + 2) % 3;
                v[i] * (x - ks[a]) * (x - ks[b]) / ((ks[i] - ks[a]) * (ks[i] - ks[b]))
            })
            .sum::<f64>()
    };
    let price = |k, v, call| black76_price(f, k, v, s.expiry, df, call);
    let ms = s.atm_vol + s.market_strangle_25d;
    let ask = price(c.k_25d_put_ms, ms, false) + price(c.k_25d_call_ms, ms, true);
    let bid = price(c.k_25d_put_ms, quote(c.k_25d_put_ms), false)
        + price(c.k_25d_call_ms, quote(c.k_25d_call_ms), true);
    (ask, bid)
}
#[test]
fn market_strangle_reprices_native_signed_wings_and_off_grid_call() {
    // Independent C++ BlackDeltaCalculator + two Black premiums + scalar bisection.
    // Quoted BF=.009; cols: market put/call strikes, premium, solved BF, smile put/call strikes, held-out vol/price/delta.
    #[rustfmt::skip]
 let cases=[
  (-0.047, 0, [1.1016277209994765, 1.4577236354849201, 0.07506654252931746, 0.01070990586465019, 1.087441755893322, 1.4257528529888988, 0.19267206218267396, 0.15621136456502158, 0.6809323182503416]),
  (-0.047, 1, [1.0985360717014816, 1.4618261591711352, 0.07341405119380855, 0.010701464387767465, 1.0839654807841799, 1.4292640560564291, 0.19209040013352513, 0.1559330512415596, 0.692761550520369]),
  (-0.047, 2, [1.0789534296348275, 1.425988273377808, 0.07462307559960545, 0.01317076999980131, 1.0565242365236096, 1.4045561901767272, 0.18475320733096048, 0.15243282357336854, 0.5547778565046599]),
  (-0.047, 3, [1.0761996791527142, 1.4304562515185908, 0.07297441549926313, 0.013144161616849517, 1.0534758103485755, 1.4084030052545122, 0.1843827649269867, 0.15225664211419918, 0.564538078444001]),
  (0.065, 0, [1.1016277209994765, 1.4577236354849201, 0.07506654252931746, 0.015283210098138142, 1.117630890898679, 1.5189065803324215, 0.1541864844889737, 0.13811419800548336, 0.7061199284094464]),
  (0.065, 1, [1.0985360717014816, 1.4618261591711352, 0.07341405119380855, 0.015207558133113211, 1.1150024469455944, 1.5239819004408157, 0.15433530924500508, 0.138182629019557, 0.7179544147964237]),
  (0.065, 2, [1.0789534296348275, 1.425988273377808, 0.07462307559960545, 0.011405872619915838, 1.1040401830205049, 1.4654132121061114, 0.15476106160943973, 0.13837847664749217, 0.5873612458666784]),
  (0.065, 3, [1.0761996791527142, 1.4304562515185908, 0.07297441549926313, 0.011345778077518867, 1.1017111440342693, 1.4709573932787154, 0.15504835622392257, 0.13851070209774216, 0.5969515143736319]),
 ];
    for (rr, dt, refp) in cases {
        let mut p = BASE;
        p[5] = rr;
        let s = spec(p, dt);
        let c = try_calibrate_clark_fx_delta_smile(&s).unwrap();
        let (ask, bid) = premiums(&s, &c);
        for (a, b) in [
            c.k_25d_put_ms,
            c.k_25d_call_ms,
            ask,
            c.calibrated_smile_bf_25d,
            c.k_25d_put_smile,
            c.k_25d_call_smile,
            c.query_implied_vol,
            c.query_call_price,
            c.query_premium_adjusted_delta,
        ]
        .into_iter()
        .zip(refp)
        {
            close(a, b, 3e-9);
        }
        close(bid, ask, 2e-13);
        assert!((c.calibrated_smile_bf_25d - s.market_strangle_25d).abs() > 1e-4);
        assert_eq!(
            calibrate_clark_fx_delta_smile(&s).query_call_price,
            c.query_call_price
        );
    }
}
#[test]
fn premiums_and_wing_strikes_move_in_the_implicit_quote_risk() {
    for (dt, rr) in [(0, 0.), (2, -0.047), (3, 0.065)] {
        let mut p = BASE;
        p[5] = rr;
        let input = spec(std::array::from_fn(|j| Dual2::<8>::variable(p[j], j)), dt);
        let out = try_calibrate_clark_fx_delta_smile(&input).unwrap();
        let eval = |v| try_calibrate_clark_fx_delta_smile(&spec(v, dt)).unwrap();
        for i in 0..8 {
            let h = 1e-6;
            let (mut l, mut r) = (p, p);
            l[i] -= h;
            r[i] += h;
            let (a, b) = (eval(l), eval(r));
            close(
                out.calibrated_smile_bf_25d.d1[i],
                (b.calibrated_smile_bf_25d - a.calibrated_smile_bf_25d) / (2. * h),
                2e-7,
            );
            close(
                out.query_call_price.d1[i],
                (b.query_call_price - a.query_call_price) / (2. * h),
                3e-7,
            );
            close(
                out.k_25d_call_smile.d1[i],
                (b.k_25d_call_smile - a.k_25d_call_smile) / (2. * h),
                3e-7,
            );
        }
        let h = 2e-5;
        let bf = |rr, ms| {
            let mut y = p;
            y[5] += rr;
            y[6] += ms;
            eval(y).calibrated_smile_bf_25d
        };
        close(
            out.calibrated_smile_bf_25d.d2[5][6],
            (bf(h, h) - bf(h, -h) - bf(-h, h) + bf(-h, -h)) / (4. * h * h),
            2e-5,
        );
        if rr == 0. {
            close(out.calibrated_smile_bf_25d.val, p[6], 1e-13);
        }
    }
}
#[test]
fn impossible_quotes_and_invalid_smile_wings_do_not_get_volatility_floors() {
    let h = |v| {
        spec(
            [1.11, -0.951_f64.ln(), -0.982_f64.ln(), 1., v, 0., 0., 1.12],
            3,
        )
    };
    assert!(matches!(
        try_calibrate_clark_fx_delta_smile(&h(1.55)),
        Err(ClarkSmileError::Delta(FxDeltaError::UnattainableDelta))
    ));
    assert!(matches!(
        try_calibrate_clark_fx_delta_smile(&h(1.355927982514944)),
        Err(ClarkSmileError::Delta(FxDeltaError::SingularInverse))
    ));
    assert!(
        calibrate_clark_fx_delta_smile(&h(1.55))
            .query_implied_vol
            .is_nan()
    );
    let mut inputs = BASE;
    inputs[5] = 0.;
    inputs[6] = -0.018;
    inputs[7] = 10.;
    assert!(matches!(
        try_calibrate_clark_fx_delta_smile(&spec(inputs, 1)),
        Err(ClarkSmileError::InvalidSmile)
    ));
    inputs[3] = 0.;
    assert!(matches!(
        try_calibrate_clark_fx_delta_smile(&spec(inputs, 1)),
        Err(ClarkSmileError::InvalidInput)
    ));
}
