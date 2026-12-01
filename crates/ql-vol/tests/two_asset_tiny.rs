use ql_ad::{Dual2, Real};
use ql_vol::{TwoAssetError, TwoAssetIntegration, TwoAssetLaw, TwoAssetModel};
type D = Dual2<2>;
fn case(key: &str) -> Result<[D; 3], TwoAssetError> {
    let s = 2f64.powi(if key == "near" { -25 } else { -55 });
    let both = matches!(key, "near" | "anti" | "paired");
    let amp = if both { s * s } else { s };
    let x = D::variable(
        if key == "narrow" {
            4.
        } else if key == "paired" {
            -0.25
        } else {
            0.25
        },
        0,
    );
    let y = D::variable(if key == "regular" { 0.125 } else { 0. }, 1);
    let a = if key == "narrow" {
        [1.25, -0.25]
    } else if key == "paired" {
        [0.75, -0.25]
    } else {
        [0.75, 0.25]
    };
    let q = if key == "near" {
        D::from_value(3. * s)
    } else if both {
        (D::one() + y * s) * 3. * s
    } else {
        (D::one() + y) * (if key == "narrow" { 3. } else { 2. }) * s
    };
    let r = match key {
        "near" => D::from_value(-1.) + (y + 0.5) * amp,
        "anti" => D::from_value(-1.),
        "paired" => D::one(),
        "narrow" => D::from_value(0.875),
        _ => D::from_value(0.375),
    };
    let l = TwoAssetLaw {
        means: [D::zero(); 2],
        weights: a.map(D::from_value),
        spread: D::zero(),
        expiry: 1.,
        annual_vols: [D::from_value(s), q],
        correlation: r,
        model: TwoAssetModel::ShiftedLognormal {
            shifts: [D::one(); 2],
        },
    };
    let v = l.price(x * amp, true, false, TwoAssetIntegration::default())?;
    Ok([v.option_rate / amp, v.probability, v.asset_digital / amp])
}
fn near(x: f64, y: f64, rel: f64) {
    assert!((x - y).abs() <= rel * y.abs().max(1e-20), "{x:e} vs {y:e}")
}
#[test]
fn tiny_exponential_baskets_match_true_law_and_moving_boundary_risk() {
    // 95-digit Gaussian conditioning on the opposite shock; at rank one,
    // exact roots and truncated exponential moments. Differentiate scaled
    // strikes and a relative vol or near-endpoint correlation perturbation.
    for (key, want) in [
        (
            "regular",
            [
                0.3225185619907554,
                0.40956473543326993,
                0.4249097458490729,
                0.03870765669946097,
                0.07434876837958918,
                0.03519642999208796,
            ],
        ),
        (
            "narrow",
            [
                5.197293652499378e-10,
                4.532120947111069e-09,
                1.8648213153694215e-08,
                1.9088284317883932e-07,
                3.179316590115775e-07,
                6.147154444610894e-06,
            ],
        ),
        (
            "anti",
            [
                0.6513618019056485,
                0.28008721081149746,
                0.7213836046085228,
                0.09017295057606535,
                0.08506110530531336,
                0.09124643808292328,
            ],
        ),
        (
            "near",
            [
                0.6940772687607896,
                0.3100580017336375,
                0.7715917691941989,
                0.03056850859302368,
                0.12209193045739276,
                0.029006318336874903,
            ],
        ),
        (
            "paired",
            [
                0.5427119519808967,
                0.7517869210100764,
                0.3547652217283776,
                0.1773826108641888,
                -0.2759285057887381,
                0.18477355298353,
            ],
        ),
    ] {
        let [option, prob, asset] = case(key).unwrap();
        let got = [
            option.val,
            prob.val,
            asset.val,
            option.d2[1][1],
            prob.d2[0][0],
            asset.d2[1][1],
        ];
        for (v, refv) in got.into_iter().zip(want) {
            near(v, refv, 5e-10);
        }
        near(option.d1[0], -prob.val, 2e-11);
    }
}
#[test]
fn same_and_nearly_same_shock_retain_digital_hessian() {
    let s = 2f64.powi(-55);
    let x = D::variable(0.25, 0);
    let y = D::variable(0.125, 1);
    let price = |r| {
        TwoAssetLaw {
            means: [D::zero(); 2],
            weights: [0.75, 0.25].map(D::from_value),
            spread: D::zero(),
            expiry: 1.,
            annual_vols: [D::from_value(s), (D::one() + y) * (2. * s)],
            correlation: D::from_value(r),
            model: TwoAssetModel::ShiftedLognormal {
                shifts: [D::one(); 2],
            },
        }
        .price(x * s, true, false, Default::default())
        .unwrap()
    };
    let a = price(1.);
    let b = price(1. - 2f64.powi(-50));
    near(a.probability.d2[0][0], 0.043_318_536_956_889_7, 2e-12);
    near(b.probability.d2[0][0], a.probability.d2[0][0], 2e-12);
    near(b.probability.d2[0][1], a.probability.d2[0][1], 2e-12);
}
#[test]
fn cosh_narrow_central_floor_and_signed_asset_tail() {
    let s = 2f64.powi(-30);
    let l = TwoAssetLaw {
        means: [0.; 2],
        annual_vols: [s; 2],
        weights: [0.5; 2],
        spread: 0.,
        expiry: 1.,
        correlation: -1.,
        model: TwoAssetModel::ShiftedLognormal { shifts: [1.; 2] },
    };
    let p = l
        .price(
            (-0.5 + 2f64.powi(-50)) * s * s,
            false,
            false,
            Default::default(),
        )
        .unwrap();
    // acosh((1+K)exp(s²/2))/s is the positive boundary of the floor.
    near(p.option_rate, 1.7267714481948662e-41, 2e-12);
    near(p.probability, 3.3626267140949996e-8, 2e-12);
    near(p.asset_digital, -1.458_306_875_471_836e-26, 2e-12);
}
#[test]
fn tiny_gaussian_correlation_and_economic_moneyness() {
    let s = 2f64.powi(-60);
    // The small spread survives cancellation against the large strike.
    let l = TwoAssetLaw {
        means: [1., 1.],
        weights: [0.5, 0.5],
        annual_vols: [s, s],
        spread: s * 0.5,
        expiry: 1.,
        correlation: 0.5,
        model: TwoAssetModel::Normal,
    };
    let v = l.price(1., true, false, Default::default()).unwrap();
    let sd = (0.75f64).sqrt() * s;
    let z = 0.5 * s / sd;
    near(
        v.option_rate,
        (s * 0.5) * z.norm_cdf() + sd * z.norm_pdf(),
        3e-14,
    );
    near(v.probability, z.norm_cdf(), 3e-14);
    let put = l.price(1., false, false, Default::default()).unwrap();
    near(v.probability + put.probability, 1., 2e-14);
}

#[test]
fn near_certain_digital_preserves_risk_of_the_unseen_tail() {
    use ql_ad::Dual;
    let s = 1e-18;
    let l = TwoAssetLaw {
        means: [Dual::<1>::zero(); 2],
        annual_vols: [Dual::from_value(s); 2],
        weights: [Dual::from_value(0.5); 2],
        spread: Dual::zero(),
        expiry: 1.,
        correlation: Dual::zero(),
        model: TwoAssetModel::ShiftedLognormal {
            shifts: [Dual::one(); 2],
        },
    };
    let sd = s / 2f64.sqrt();
    let k = Dual::variable(-9. * sd, 0);
    let c = l.price(k, true, false, Default::default()).unwrap();
    assert_eq!(c.probability.val, 1.);
    near(c.probability.d[0], -9f64.norm_pdf() / sd, 2e-12);
}
