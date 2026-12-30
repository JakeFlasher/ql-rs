use ql_ad::{Dual2, Real, TapeScope, TapeVar};
use ql_vol::{OptionletError, OptionletModel};

#[test]
fn implied_from_next_price_above_intrinsic_matches_exact_parity() {
    // At binary64 inputs, price − (0.019 − 0.003) is exactly 5*2^-60.
    // 112-digit bisection on the OTM price gives the annual quotes below.
    let p = 0.016_f64.next_up();
    let tv = 5. * 2_f64.powi(-60);
    for (model, expected) in [
        (OptionletModel::Normal, 0.002108332416686339),
        (
            OptionletModel::ShiftedLognormal { shift: 0.03 },
            0.052096549197058645,
        ),
        (
            OptionletModel::ShiftedLognormal { shift: 0.01 },
            0.10577484513055439,
        ),
    ] {
        for (f, k, call) in [(0.019, 0.003, true), (0.003, 0.019, false)] {
            let itm = model.implied_vol(f, k, 1., p, call).unwrap();
            let otm = model.implied_vol(f, k, 1., tv, !call).unwrap();
            assert!(
                (itm / expected - 1.).abs() < 1e-12,
                "{model:?} {itm} vs {expected}"
            );
            assert_eq!(itm, otm);
            assert_eq!(model.implied_vol(f, k, 1., 0.016, call), Ok(0.));
            assert_eq!(
                model.implied_vol(f, k, 1., 0.016_f64.next_down(), call),
                Err(OptionletError::PriceBounds)
            );
        }
    }
}

#[test]
fn displaced_optionlet_delta_and_gamma_obey_parity_at_the_inverted_quote() {
    type D = Dual2<4>;
    let [f, k, v, s] =
        std::array::from_fn(|i| D::variable([0.019, 0.003, 0.052096549197058645, 0.03][i], i));
    let model = OptionletModel::ShiftedLognormal { shift: s };
    let pv = |call| model.unit_price(f, k, 1., v, call).unwrap();
    let parity = pv(true) - pv(false);
    assert!((parity.val - 0.016).abs() < 4e-18);
    for i in 0..4 {
        assert!((parity.d1[i] - [1., -1., 0., 0.][i]).abs() < 1e-14);
        for &h in &parity.d2[i] {
            assert!(h.abs() < 1e-14);
        }
    }
    let _guard = TapeScope::guard();
    let c = TapeVar::from_f64;
    let [f, k, v, s] = TapeScope::with_active(|t| [f.val, k.val, v.val, s.val].map(|x| t.input(x)));
    let model = OptionletModel::ShiftedLognormal { shift: s };
    let before = TapeScope::with_active(|t| t.len());
    assert_eq!(
        model.unit_price(f, c(-0.031), 1., v, true),
        Err(OptionletError::InvalidInput)
    );
    assert_eq!(before, TapeScope::with_active(|t| t.len()));
    let gap = model.unit_price(f, k, 1., v, true).unwrap()
        - model.unit_price(f, k, 1., v, false).unwrap();
    let adj = TapeScope::gradient_from(gap);
    for (input, expected) in [f, k, v, s].into_iter().zip([1., -1., 0., 0.]) {
        assert!((adj.gradient(input) - expected).abs() < 1e-14);
    }
}

#[test]
fn discounted_optionlet_inversion_retains_the_original_funding_risk() {
    type D = Dual2<2>;
    let c = D::from_f64;
    let p = 0.75_f64.next_down();
    let model = OptionletModel::ShiftedLognormal { shift: c(0.) };
    // At ATM the exact cash equation is P = D erf(sigma / sqrt(8)).
    let v = model
        .implied_from_discounted_price(
            c(1.),
            c(1.),
            None,
            1.,
            D::variable(p, 0),
            D::variable(0.75, 1),
            true,
        )
        .unwrap();
    let g = 2.1507517569052485e15;
    assert!((v.val - 16.51616740643022).abs() < 1e-13);
    assert!((v.d1[0] / g - 1.).abs() < 1e-12);
    let u = p / 0.75;
    assert!((v.d1[1] / g + u).abs() < 1e-12);
    let mixed = -g * (u * v.val * g / 4. + 1. / 0.75);
    assert!((v.d2[0][1] / mixed - 1.).abs() < 1e-12);
    let _guard = TapeScope::guard();
    let [q, d] = TapeScope::with_active(|t| [p, 0.75].map(|x| t.input(x)));
    let c = TapeVar::from_f64;
    let model = OptionletModel::ShiftedLognormal { shift: c(0.) };
    let invert = |cash| model.implied_from_discounted_price(c(1.), c(1.), None, 1., cash, d, true);
    TapeScope::set_mark();
    let state = || TapeScope::with_active(|t| (t.len(), t.mark()));
    let before = state();
    assert_eq!(invert(d), Err(OptionletError::PriceBounds));
    assert_eq!(state(), before);
    let adj = TapeScope::gradient_from(invert(q).unwrap());
    assert!((adj.gradient(q) / g - 1.).abs() < 1e-12);
    assert!((adj.gradient(d) / g + u).abs() < 1e-12);
}
#[test]
fn discounted_optionlet_checks_the_bound_in_cash_when_the_normal_gap_overflows() {
    type D = Dual2<1>;
    let c = D::from_value;
    let price = D::variable(2.0084907026168297e307, 0);
    let v = OptionletModel::Normal
        .implied_from_discounted_price(c(1e308), c(-1e308), None, 100., price, c(0.1), true)
        .unwrap();
    assert!((v.val / 1e307 - 1.).abs() < 1e-14);
    assert!((v.d1[0] - 18.521616940414324).abs() < 2e-12);
}

#[test]
fn zero_premium_inverse_combines_cash_scale_level_and_time_before_rounding() {
    type D = Dual2<2>;
    let c = D::from_value;
    let u = D::variable(1., 1);
    let p = D::variable(0., 0);
    for (black, f, t, d, scale) in [
        (true, 1e290_f64, 1., 1e-310_f64, 1.),
        (true, 1e-200, 1., 1e200, 1e-200),
        (true, 1e-200, 1., 1e-200, 1e-250),
        (false, 0.02, 1e40, 1e-310, 1.),
        (false, 0.02, 1e-80, 1e200, 1e-150),
    ] {
        let model = if black {
            OptionletModel::ShiftedLognormal { shift: c(0.) }
        } else {
            OptionletModel::Normal
        };
        let level = if black { f } else { 1. };
        let time: f64 = t;
        let expected =
            ((scale / d.sqrt()) / level) * (std::f64::consts::TAU / time).sqrt() / d.sqrt();
        for call in [true, false] {
            let paid = p * scale;
            let v = model
                .implied_from_discounted_price(c(f), c(f), None, time, paid, u * d, call)
                .unwrap();
            assert_eq!(v.val, 0.);
            assert!(
                (v.d1[0] / expected - 1.).abs() < 3e-13,
                "{v:?} vs {expected}"
            );
            assert_eq!(v.d1[1], 0.);
            assert!((v.d2[0][1] / expected + 1.).abs() < 3e-13);
            let mark = model
                .discounted_price(c(f), c(f), None, time, v, u * d, call)
                .unwrap();
            assert!(
                (mark.d1[0] / scale - 1.).abs() < 3e-13,
                "{mark:?} vs {scale}"
            );
            assert!((mark.d2[0][1] / scale).abs() < 3e-13);
        }
    }
}

#[test]
fn zero_price_black_quantile_retains_the_discounted_cubic_and_inverse_risk() {
    use ql_ad::Jet1;
    type J = Jet1<Dual2<1>>;
    let c = J::from_f64;
    let paid = J::variable(Dual2::variable(0., 0));
    let g = std::f64::consts::TAU.sqrt();
    for (f, d) in [(1., 1.), (1e290, 1e-310), (1e-200, 1e200)] {
        let model = OptionletModel::ShiftedLognormal { shift: c(0.) };
        let v = model
            .implied_from_discounted_price(c(f), c(f), None, 1., paid, c(d), true)
            .unwrap();
        let slope = g / (f * d);
        // d³(2Φ⁻¹((1+P/(DF))/2))/dP³ at P=0 is slope³/4.
        assert!((v.dv.val / slope - 1.).abs() < 1e-13);
        assert!((v.dv.d2[0][0] / (slope.powi(3) / 4.) - 1.).abs() < 1e-13);
    }
    let guard = TapeScope::guard_with_hessian();
    let [p, u] = TapeScope::with_active(|g| [g.input(0.), g.input(1.)]);
    let c = TapeVar::from_f64;
    let model = OptionletModel::ShiftedLognormal { shift: c(0.) };
    let mark = TapeScope::with_active(|t| t.len());
    assert_eq!(
        model.implied_from_discounted_price(c(1.), c(1.), None, 0., p, u, true),
        Err(OptionletError::NotIdentified)
    );
    assert_eq!(
        model.implied_from_discounted_price(c(1.), c(0.), None, 1., u, c(1.), true),
        Err(OptionletError::NotIdentified)
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), mark);
    let v = model
        .implied_from_discounted_price(c(1e290), c(1e290), None, 1., p, u * 1e-310, true)
        .unwrap();
    let (_, gradient, hessian) = guard.stop().unwrap().value_grad_and_hessian(&v, &[p, u]);
    let expected = g / 1e-20;
    assert!((gradient[0] / expected - 1.).abs() < 1e-13);
    assert!((hessian[0][1] / expected + 1.).abs() < 1e-13);
}
