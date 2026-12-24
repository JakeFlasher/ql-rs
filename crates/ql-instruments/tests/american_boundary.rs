use ql_ad::{Dual2, Real};
use ql_instruments::{BaroneAdesiWhaleyEngine as Baw, JuQuadraticEngine as Ju};
use ql_vol::black_scholes_price;

#[test]
fn low_dividend_call_has_one_spot_independent_exercise_boundary() {
    let (strike, rate, vol, t) = (100_f64, 0.05_f64, 0.2_f64, 1_f64);
    for div in [0.001, 1e-14] {
        let star = Baw::critical_spot(100., strike, rate, div, vol, t, true);
        assert_eq!(
            star,
            Ju::critical_spot(300., strike, rate, div, vol, t, true)
        );
        // Here d1 and d2 exceed 20. The Gaussian tails in BAW Eq. (19)
        // are negligible, leaving a linear boundary equation.
        let n = 2. * (rate - div) / (vol * vol);
        let h = -(-rate * t).exp_m1();
        let q2 = (1. - n + ((n - 1.).powi(2) + 8. * rate / (vol * vol * h)).sqrt()) / 2.;
        let expected = strike * h / (-(-div * t).exp_m1() * (1. - 1. / q2));
        assert!((star / expected - 1.).abs() < 1e-12);
        if div == 0.001 {
            let euro = black_scholes_price(star, strike, vol, t, rate, div, true);
            let residual = star - strike - euro - star / q2 * (1. - (-div * t).exp());
            assert!(residual.abs() < 1e-10);
            assert_eq!(
                Baw::price(star, strike, rate, div, vol, t, true),
                star - strike
            );
        }
    }
}

fn price<T: Real>(spot: T, vol: T, call: bool, ju: bool) -> T {
    let engine = if ju { Ju::price::<T> } else { Baw::price::<T> };
    engine(
        spot,
        T::from_f64(100.),
        T::from_f64(0.05),
        T::from_f64(0.02),
        vol,
        T::one(),
        call,
    )
}

#[test]
fn american_gamma_and_volga_match_repriced_differences() {
    type D = Dual2<2>;
    for ju in [false, true] {
        for call in [false, true] {
            let p = |s, v| price(s, v, call, ju);
            let jet = price(D::variable(100., 0), D::variable(0.2, 1), call, ju);
            let base = p(100., 0.2);
            assert!((jet.val - base).abs() < 1e-10);
            if !ju {
                let reference = if call {
                    9.2275558025738
                } else {
                    6.672215293355792
                };
                assert!((base - reference).abs() < 1e-10);
            }
            for (i, h) in [(0, 0.05), (1, 0.001)] {
                let f = |z: f64| {
                    if i == 0 {
                        p(100. + z, 0.2)
                    } else {
                        p(100., 0.2 + z)
                    }
                };
                let fd = (-f(2. * h) + 16. * f(h) - 30. * base + 16. * f(-h) - f(-2. * h))
                    / (12. * h * h);
                assert!((jet.d2[i][i] - fd).abs() < 1e-6, "{jet:?} vs {fd}");
            }
        }
    }
}

#[test]
fn bjs2002_psi_uses_i1_barrier_for_call_and_put() {
    use ql_instruments::BjerksundStensland2002Engine as Bs02;
    let call = Bs02::price(110.0, 100.0, 0.10, 0.10, 0.35, 1.0, true);
    assert!((call - 18.75834).abs() < 1e-4, "call={call}");
    let put = Bs02::price(90.0, 100.0, 0.08, 0.04, 0.30, 0.5, false);
    assert!((put - 12.78717).abs() < 1e-4, "put={put}");
}

#[test]
fn negative_rate_american_engines_respect_no_arbitrage_duality_and_ad() {
    use ql_ad::Dual;
    use ql_instruments::{
        BjerksundStensland1993Engine as Bs93, BjerksundStensland2002Engine as Bs02,
    };

    // 1. European-only negative-rate puts (r <= 0 && r <= q): no NaN, no blow-up, S* == 0.
    for (r, q, expected_eu) in [(-0.02, 0.01, 9.60357), (-0.03, -0.01, 9.18757)] {
        let eu = black_scholes_price(100.0, 100.0, 0.20, 1.0, r, q, false);
        assert!((eu - expected_eu).abs() < 1e-4);
        assert_eq!(
            Baw::critical_spot(100.0, 100.0, r, q, 0.20, 1.0, false),
            0.0
        );
        for val in [
            Baw::price(100.0, 100.0, r, q, 0.20, 1.0, false),
            Ju::price(100.0, 100.0, r, q, 0.20, 1.0, false),
            Bs93::price(100.0, 100.0, r, q, 0.20, 1.0, false),
            Bs02::price(100.0, 100.0, r, q, 0.20, 1.0, false),
        ] {
            assert!((val - eu).abs() < 1e-12, "r={r}, q={q}: {val} != {eu}");
        }
        let d_baw = Baw::price(
            Dual::<1>::variable(100.0, 0),
            Dual::from_value(100.0),
            Dual::from_value(r),
            Dual::from_value(q),
            Dual::from_value(0.20),
            Dual::from_value(1.0),
            false,
        );
        assert!(d_baw.all_lanes_finite());
    }

    // 2. Double-negative active early exercise (call r < q <= 0 & dual put q < r <= 0):
    // no sub-intrinsic arbitrage, close to 4000-step CRR, exact McDonald-Schroeder symmetry.
    let c_prices = [
        Baw::price(140.0, 100.0, -0.02, -0.005, 0.20, 1.0, true),
        Ju::price(140.0, 100.0, -0.02, -0.005, 0.20, 1.0, true),
        Bs93::price(140.0, 100.0, -0.02, -0.005, 0.20, 1.0, true),
        Bs02::price(140.0, 100.0, -0.02, -0.005, 0.20, 1.0, true),
    ];
    let c_dual_puts = [
        Baw::price(100.0, 140.0, -0.005, -0.02, 0.20, 1.0, false),
        Ju::price(100.0, 140.0, -0.005, -0.02, 0.20, 1.0, false),
        Bs93::price(100.0, 140.0, -0.005, -0.02, 0.20, 1.0, false),
        Bs02::price(100.0, 140.0, -0.005, -0.02, 0.20, 1.0, false),
    ];
    for (c, p) in c_prices.into_iter().zip(c_dual_puts) {
        assert!(c >= 40.0 && (c - 40.01630).abs() < 2e-3, "call={c}");
        assert_eq!(c.to_bits(), p.to_bits());
    }

    for p in [
        Baw::price(60.0, 100.0, -0.005, -0.02, 0.20, 1.0, false),
        Ju::price(60.0, 100.0, -0.005, -0.02, 0.20, 1.0, false),
        Bs93::price(60.0, 100.0, -0.005, -0.02, 0.20, 1.0, false),
        Bs02::price(60.0, 100.0, -0.005, -0.02, 0.20, 1.0, false),
    ] {
        assert!(p >= 40.0 && (p - 40.0).abs() < 1e-4, "put={p}");
    }
    let put_dual = Baw::price(
        Dual::<1>::variable(60.0, 0),
        Dual::from_value(100.0),
        Dual::from_value(-0.005),
        Dual::from_value(-0.02),
        Dual::from_value(0.20),
        Dual::from_value(1.0),
        false,
    );
    assert!(put_dual.all_lanes_finite() && (-1.0..=0.0).contains(&put_dual.d[0]));

    // 3. Negative-rate call with positive dividend (r < 0 < q) & boundary monotonicity.
    for val in [
        Baw::price(100.0, 100.0, -0.02, 0.03, 0.20, 1.0, true),
        Ju::price(100.0, 100.0, -0.02, 0.03, 0.20, 1.0, true),
        Bs93::price(100.0, 100.0, -0.02, 0.03, 0.20, 1.0, true),
        Bs02::price(100.0, 100.0, -0.02, 0.03, 0.20, 1.0, true),
    ] {
        let eu = black_scholes_price(100.0, 100.0, 0.20, 1.0, -0.02, 0.03, true);
        assert!(val.is_finite() && val >= eu);
    }
    let s_q_hi = Baw::critical_spot(100.0, 100.0, -0.02, 0.05, 0.20, 1.0, true);
    let s_q_lo = Baw::critical_spot(100.0, 100.0, -0.02, 0.01, 0.20, 1.0, true);
    let s_q_neg = Baw::critical_spot(100.0, 100.0, -0.02, -0.005, 0.20, 1.0, true);
    assert!(s_q_hi.is_finite() && s_q_lo.is_finite() && s_q_neg.is_finite());
    assert!(100.0 <= s_q_hi && s_q_hi <= s_q_lo && s_q_lo <= s_q_neg);
    let p_star = Baw::critical_spot(100.0, 100.0, -0.005, -0.02, 0.20, 1.0, false);
    assert!(p_star.is_finite() && p_star > 0.0 && p_star <= 100.0);
    assert!((p_star * s_q_neg - 10_000.0).abs() < 1e-8);
}

#[test]
fn american_implied_vol_rolls_back_tape_on_error() {
    use ql_ad::{Real, TapeScope, TapeVar};
    use ql_instruments::{american_implied_vol, american_implied_vol_typed};

    let guard = TapeScope::guard();
    let spot = TapeScope::with_active(|t| t.input(100.0));
    let target = TapeScope::with_active(|t| t.input(0.5)); // below intrinsic for ITM put K=120
    let before = TapeScope::with_active(|t| t.len());
    assert!(
        american_implied_vol(
            target,
            spot,
            TapeVar::from_f64(120.0),
            TapeVar::from_f64(0.03),
            TapeVar::from_f64(0.0),
            TapeVar::from_f64(1.0),
            false,
        )
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    assert!(
        american_implied_vol_typed(
            target,
            spot,
            TapeVar::from_f64(120.0),
            TapeVar::from_f64(0.03),
            TapeVar::from_f64(0.0),
            TapeVar::from_f64(1.0),
            false,
        )
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    let _ = guard.stop();
}
