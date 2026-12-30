use ql_ad::{Dual2, Real};
use ql_credit::{
    LongstaffRajanThreeFactorCdoMetrics as Metrics, LongstaffRajanThreeFactorCdoSpec as Spec,
    evaluate_longstaff_rajan_three_factor_portfolio_credit_cdo as price,
};
fn model<T: Real>(rates: [T; 3], a: T, b: T, t: T) -> Metrics<T> {
    price(&Spec {
        idiosyncratic_jump_intensity: rates[0],
        sector_cluster_jump_intensity: rates[1],
        catastrophic_macro_jump_intensity: rates[2],
        tranche_attachment: a,
        tranche_detachment: b,
        maturity_years: t,
    })
}

fn near(x: f64, y: f64, tol: f64) {
    assert!(
        (x - y).abs() <= tol,
        "{x:e} versus {y:e} (tolerance {tol:e})"
    );
}

#[test]
fn three_independent_poisson_counts_match_their_joint_mass_sum() {
    // A direct 95-digit sum of the three Poisson probabilities times
    // min(1,max(0,(1-product((1-g_i)^n_i)-A)/(D-A))). The intensity
    // derivative adds one event and the Hessian adds two.
    let c = Dual2::<3>::from_value;
    let rate = [0.85, 0.16, 0.018];
    let m = model(
        core::array::from_fn(|i| Dual2::variable(rate[i], i)),
        c(0.07),
        c(0.10),
        c(5.),
    );
    let e = m.expected_tranche_loss_fraction;
    near(e.val, 0.364_933_349_747_289_47, 2e-15);
    near(m.total_portfolio_loss_rate_bps.val, 199.8, 2e-13);
    near(m.systemic_cluster_loss_share.val, 0.0159 / 0.01998, 2e-15);
    // Integrate each remaining-face state separately. The time
    // integral for counts (i,j,k) is a lower incomplete gamma of
    // order i+j+k+1 with rate equal to the sum of intensities.
    let spread = m.three_factor_tranche_spread_bps;
    near(spread.val, 852.4841515543555, 2e-12);
    near(spread.d1[0], 562.7193810517055, 4e-12);
    near(spread.d2[0][0], 245.95966568943692, 3e-11);
    let delta = [
        0.209_742_745_648_278_55,
        1.772_760_314_099_868_5,
        3.175_333_251_263_553,
    ];
    let hess = [
        [
            0.044_086_780_097_284_985,
            0.262_108_043_639_760_4,
            -1.048_713_728_241_392_8,
        ],
        [0., -1.850_936_884_680_920_7, -8.863_801_570_499_342],
        [0., 0., -15.876_666_256_317_764],
    ];
    for i in 0..3 {
        near(e.d1[i], delta[i], 5e-14);
        for j in i..3 {
            near(e.d2[i][j], hess[i][j], 3e-13);
        }
    }
    for (a, d, etl) in [
        (0., 0.07, 0.704_974_233_555_165_1),
        (0.95, 1., 7.725_985_093_965_687e-13),
    ] {
        let x = model(rate, a, d, 5.).expected_tranche_loss_fraction;
        near(x / etl, 1., 3e-13);
    }
    let x = model([0.01, 0., 1e-9], 0.55, 0.72, 1.);
    near(
        x.expected_tranche_loss_fraction / 8.094_199_865_421_799e-20,
        1.,
        2e-13,
    );
}

#[test]
fn zero_rates_retain_one_and_two_arrival_risk() {
    type D = Dual2<3>;
    let c = D::from_f64;
    let x = model(
        core::array::from_fn(|i| D::variable(0., i)),
        c(0.),
        c(0.2),
        c(3.),
    );
    assert_eq!(x.total_portfolio_loss_rate_bps.val, 0.);
    assert_eq!(x.systemic_cluster_loss_share.val, 0.);
    assert_eq!(x.three_factor_tranche_spread_bps.val, 0.);
    let loss = x.expected_tranche_loss_fraction;
    assert_eq!(loss.val, 0.);
    for (i, d) in [0.072, 0.9, 3.].into_iter().enumerate() {
        near(loss.d1[i], d, 2e-15);
        near(
            x.three_factor_tranche_spread_bps.d1[i],
            d * (1e4 / 3.),
            2e-11,
        );
    }
    near(loss.d2[0][1], -0.01296, 3e-15);
    near(loss.d2[0][0], -0.0010368, 3e-15);
    near(loss.d2[2][2], -9., 2e-14);
    let y = model([1e-18, 0., 0.], 0., 0.03, 0.01);
    near(y.expected_tranche_loss_fraction / 1.6e-21, 1., 1e-13);
    let z = model([0., 0., 1e-20], 0., 1., 0.25);
    near(z.systemic_cluster_loss_share, 1., 1e-15);
    near(z.expected_tranche_loss_fraction / 8.75e-22, 1., 1e-13);
}

#[test]
fn jumps_take_a_fraction_of_the_remaining_pool_and_strike_ties_use_the_right_limit() {
    for (j, h) in [0.0048_f64, 0.06, 0.35].into_iter().enumerate() {
        let mut rates = [0.; 3];
        rates[j] = 1.;
        // The actual second loss 2h-h² can be between adjacent binary64
        // strikes. Recover its distance from the stored sum with one FMA.
        let x = (-h).mul_add(h, 2. * h);
        let rem = (-h).mul_add(h, 2. * h - x);
        for (a, d) in [(x.next_down(), x), (x, x.next_up())] {
            let share = (((x - a) + rem) / (d - a)).clamp(0., 1.);
            let y = model(rates, a, d, 1.).expected_tranche_loss_fraction;
            near(y, 1. + (share * 0.5 - 2.5) * (-1.0_f64).exp(), 2e-15);
        }
        let c = Dual2::<1>::from_value;
        let z =
            model(rates.map(c), c(0.), Dual2::variable(h, 0), c(1.)).expected_tranche_loss_fraction;
        near(z.val, -(-1.0_f64).exp_m1(), 2e-15);
        near(z.d1[0] * h, -(-1.0_f64).exp(), 3e-15);
        near(z.d2[0][0] * h * h, 2. * (-1.0_f64).exp(), 8e-15);
    }
}

#[test]
fn high_intensities_keep_remaining_principal_and_its_risk() {
    use ql_ad::{TapeScope, TapeVar};
    let g = TapeScope::guard_with_hessian();
    let r = TapeScope::with_active(|tx| [tx.input(100.), tx.input(0.), tx.input(0.)]);
    let c = TapeVar::from_f64;
    // Any one event exhausts this layer. All three slopes equal the
    // probability of no arrivals, even when the price rounds to 1.
    let loss = model(r, c(0.), c(0.001), c(1.)).expected_tranche_loss_fraction;
    let (p, d, h) = g.stop().unwrap().value_grad_and_hessian(&loss, &r);
    let none = (-100.0_f64).exp();
    assert_eq!(p, 1.);
    assert_eq!((d.len(), h.len()), (3, 3));
    for (slope, row) in d.iter().zip(h) {
        near(slope / none, 1., 2e-14);
        assert_eq!(row.len(), 3);
        for curvature in row {
            near(curvature / none, -1., 2e-14);
        }
    }
    let x = model([795., 0., 0.], 0.97, 0.995, 1.);
    near(
        x.expected_tranche_loss_fraction,
        0.319_852_078_702_238_64,
        2e-13,
    );
    let c = Dual2::<1>::from_value;
    let x = model(
        [Dual2::variable(20_000., 0), c(0.), c(0.)],
        c(0.07),
        c(1.),
        c(1.),
    )
    .expected_tranche_loss_fraction;
    let remaining = (-96.0_f64).exp() / 0.93;
    near(x.d1[0] / remaining, 0.0048, 2e-15);
    near(x.d2[0][0] / remaining, -0.0048 * 0.0048, 2e-17);
    let x = model([1e150; 3], 0.7, 1., 1e200);
    assert_eq!(x.expected_tranche_loss_fraction, 1.);
    // Independent infinite-horizon holding-time sum until attachment,
    // followed by the exact exponential decay of remaining principal.
    near(
        x.three_factor_tranche_spread_bps / 2.079614868232204e153,
        1.,
        5e-14,
    );
}

#[test]
fn continuous_fee_nets_across_layers_and_tracks_default_timing() {
    let c = Dual2::<1>::from_value;
    let r = [Dual2::variable(0.85, 0), c(0.16), c(0.018)];
    let cuts = [0., 0.03, 0.07, 0.1, 0.15, 0.3, 1.];
    let (mut loss, mut fees) = (c(0.), c(0.));
    for w in cuts.windows(2) {
        let v = model(r, c(w[0]), c(w[1]), c(5.));
        let paid = v.expected_tranche_loss_fraction * (w[1] - w[0]);
        loss += paid;
        fees += paid * 1e4 / v.three_factor_tranche_spread_bps;
    }
    // The full pool survives with exp(−t Σ λg).
    let rate = r[0] * 0.0048 + r[1] * 0.06 + r[2] * 0.35;
    let full = -(-rate * 5.).exp_m1();
    for x in [loss - full, fees - full / rate] {
        near(x.val, 0., 2e-14);
        near(x.d1[0], 0., 2e-14);
        near(x.d2[0][0], 0., 2e-13);
    }
    for t in [0., 5., 1e200] {
        let pool = model([0., 0., 1.], 0., 1., t);
        let first = model([0., 0., 1.], 0., 0.2, t);
        near(pool.three_factor_tranche_spread_bps, 3500., 1e-12);
        near(first.three_factor_tranche_spread_bps, 10000., 1e-12);
    }
}

#[test]
fn zero_maturity_rate_and_risk_include_multiple_jumps() {
    let c = Dual2::<1>::from_value;
    // The second catastrophic event wipes the layer. L=1−(1+t)e^(−t)
    // and A=2−(2+t)e^(−t), so L/A=t/2−t²/3+O(t³).
    for t in [0., 1e-30] {
        let v = model(
            [c(0.), c(0.), c(1.)],
            c(0.35),
            c(0.5),
            Dual2::variable(t, 0),
        );
        near(v.expected_tranche_loss_fraction.val, 0.5 * t * t, 1e-73);
        let s = v.three_factor_tranche_spread_bps;
        near(s.val, 5e3 * t, 1e-38);
        near(s.d1[0], 5e3, 1e-10);
        near(s.d2[0][0], -2e4 / 3., 1e-10);
    }
    let v = model([0.85, 0.16, 0.018], 0.07, 0.10, 0.);
    assert_eq!(v.expected_tranche_loss_fraction, 0.);
    near(v.three_factor_tranche_spread_bps, 180., 1e-12);
}

#[test]
fn malformed_jump_scenarios_do_not_manufacture_prices() {
    let c = Dual2::<1>::from_value;
    let mut invalid = c(0.5);
    invalid.d2[0][0] = f64::INFINITY;
    for [rate, a, d, t] in [
        [invalid, c(0.), c(0.2), c(1.)],
        [-1., 0., 0.2, 1.].map(c),
        [0., 0.1, 0.1, 5.].map(c),
        [0., 0.1, 0.2, -0.5].map(c),
        [0., 0., f64::NAN, 1.].map(c),
    ] {
        let z = model([rate, c(0.), c(0.)], a, d, t);
        assert!(z.total_portfolio_loss_rate_bps.val.is_nan());
        assert!(z.systemic_cluster_loss_share.val.is_nan());
        assert!(z.expected_tranche_loss_fraction.val.is_nan());
        assert!(z.three_factor_tranche_spread_bps.val.is_nan());
    }
}

#[test]
fn moving_unit_detachment_changes_the_whole_annuity() {
    // At D=1 the unnormalized loss is unaffected by D. The derivative
    // of the unnormalized annuity equals T, even at a very long horizon.
    let c = Dual2::<1>::from_value;
    let q = model(
        [c(0.), c(0.), c(1.)],
        c(0.),
        Dual2::variable(1., 0),
        c(500.),
    );
    let s = q.three_factor_tranche_spread_bps;
    near(s.val, 3500., 1e-10);
    near(s.d1[0], -3500. * 175., 1e-8);
    near(s.d2[0][0], 7000. * 175. * 175., 1e-5);
}
