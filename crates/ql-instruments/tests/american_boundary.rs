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
