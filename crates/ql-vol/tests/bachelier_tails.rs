use ql_ad::{Dual, Dual2, Jet1, Real, TapeScope};
use ql_vol::{bachelier_greeks, bachelier_price, implied_normal_vol};

fn close(got: f64, expected: f64) {
    assert!(
        got == expected || (got / expected - 1.).abs() < 5e-13,
        "got {got:e}, expected {expected:e}"
    );
}

#[test]
fn nested_normal_vega_and_inverse_match_the_density_derivatives() {
    let c = Jet1::<Dual2<1>>::from_f64;
    for z in [0.75_f64, 9.5, 20.] {
        let sigma = Jet1::variable(Dual2::variable(1., 0));
        let price = bachelier_price(c(0.), c(z), sigma, c(1.), c(1.), true);
        close(price.dv.d2[0][0], z.norm_pdf() * (z.powi(4) - 3. * z * z));
        let iv = implied_normal_vol(c(0.), c(z), c(1.), price, true).unwrap();
        close(iv.dv.val, 1.);
        assert!(iv.dv.d2[0][0].abs() < 1e-8, "{iv:?}");
    }
}

#[test]
fn nested_normal_tail_delta_and_vega_follow_the_gaussian() {
    let c = Jet1::<Dual2<1>>::from_f64;
    let x = Jet1::variable(Dual2::variable(-12., 0));
    let (price, delta, gamma, vega, _, rho, _, _) =
        bachelier_greeks(x, c(0.), c(1.), c(1.), c(1.), true);
    let phi = (-12_f64).norm_pdf();
    close(delta.dv.d2[0][0], 143. * phi);
    close(gamma.dv.d2[0][0], 12. * 141. * phi);
    close(vega.dv.d2[0][0], gamma.dv.d2[0][0]);
    close(price.dv.d2[0][0], 12. * phi);
    close(rho.dv.d2[0][0], -price.dv.d2[0][0]);
}

#[test]
fn normal_inverse_retains_subnormal_density_and_short_time_risk() {
    let c = Dual2::<1>::from_value;
    let x = Dual2::variable(0., 0);
    for call in [true, false] {
        let at_zero = implied_normal_vol(c(1.), c(1.), c(1e-320), x, call).unwrap();
        close(
            at_zero.d1[0],
            std::f64::consts::TAU.sqrt() / 1e-320_f64.sqrt(),
        );
        let strike = if call { 3.846e101 } else { -3.846e101 };
        let price = 1.706_007_465_551_356_8e-225;
        let result = implied_normal_vol(c(0.), c(strike), c(1.), (x + 1.) * price, call).unwrap();
        close(result.val, 1e100);
        // dσ/d(log price) in a relative price direction, using the
        // analytical derivative of the normal density in log units.
        let z = strike / 1e100;
        let g = (price.ln() + 0.5 * (z * z + std::f64::consts::TAU.ln())).exp();
        close(result.d1[0], g);
        close(result.d2[0][0], -z * z * (g / 1e100) * g);
    }
}

#[test]
fn finite_normal_prices_survive_extreme_widths_and_gaps() {
    // Independent 240-digit Gaussian integrals, including the input rounding.
    for (f, k, v, t, df, expected) in [
        (0., 3.846e101, 1e100, 1., 1., 1.7060074655513568e-225),
        (0., 4e101, 1e100, 1., 1., 9.12834472291354e-252),
        (0., 0., 1e-300, 1e-100, 1e100, 3.989422804014327e-251),
        (1., 1., 1e300, 1e100, 1e-120, 3.989422804014327e229),
        (-1e308, 1e308, 1e308, 1., 1., 8.490702616829638e305),
        (1e308, -1e308, 1e308, 1., 0.01, 2.0084907026168298e306),
        (1e308, -1e308, 0., 1., 0.01, 2e306),
    ] {
        for (f, k, call) in [(f, k, true), (k, f, false)] {
            let p = bachelier_price(f, k, v, t, df, call);
            close(p, expected);
            assert_eq!(bachelier_greeks(f, k, v, t, df, call).0, p);
        }
    }
    let g = bachelier_greeks(0., 1., 1e-320, 1., 1., true);
    assert_eq!(g, (0., 0., 0., 0., 0., 0., 0., 0.));
    for z in [80., 100.] {
        let g = bachelier_greeks(z, 0., 1., 1., 0.5, true);
        assert_eq!(g, (0.5 * z, 0.5, 0., 0., 0., -0.5 * z, 0., 0.));
    }
}

#[test]
fn discounted_normal_greeks_and_their_derivatives_survive_pdf_underflow() {
    let x = Dual2::<4>::variable;
    for (call, sign) in [(true, 1.), (false, -1.)] {
        let (p, delta, gamma, vega, theta, rho, vanna, volga) = bachelier_greeks(
            x(0., 0),
            x(40. * sign, 1),
            x(1., 2),
            x(1., 3),
            Dual2::from_value(1e300),
            call,
        );
        close(p.val, 9.128344722912972e-52);
        close(delta.val, sign * 3.65589354091503e-50);
        close(gamma.val, 1.4632702508383034e-48);
        close(vega.val, gamma.val);
        close(theta.val, -0.5 * gamma.val);
        close(rho.val, -p.val);
        close(vanna.val, sign * 40. * gamma.val);
        close(volga.val, 1600. * gamma.val);
        for (got, expected) in [
            (p.d1[0], delta.val),
            (p.d1[1], -delta.val),
            (p.d1[2], vega.val),
            (p.d1[3], -theta.val),
            (p.d2[0][1], -gamma.val),
            (p.d2[0][2], vanna.val),
            (p.d2[2][2], volga.val),
            (delta.d1[0], gamma.val),
            (vega.d1[2], volga.val),
            (gamma.d1[0], sign * 40. * gamma.val),
            (gamma.d2[0][0], 1599. * gamma.val),
            (theta.d1[0], -p.d2[0][3]),
            (rho.d1[3], theta.val - p.val),
        ] {
            close(got, expected);
        }
        // The opposite delta rounds to one in magnitude before discounting.
        // Its strike slope and all higher spot derivatives are still live.
        let itm = bachelier_greeks(
            x(0., 0),
            x(40. * sign, 1),
            x(1., 2),
            x(1., 3),
            Dual2::from_value(1e300),
            !call,
        );
        close(itm.1.val, -sign * 1e300);
        close(itm.1.d1[0], gamma.val);
        close(itm.0.d2[0][2], vanna.val);
    }
}

#[test]
fn rounded_zero_normal_premium_keeps_finite_forward_and_reverse_risk() {
    let c = Dual::<1>::from_value;
    let q = bachelier_price(
        Dual::variable(0., 0) * 1e300,
        c(40.),
        c(1.),
        c(1.),
        c(1.),
        true,
    );
    assert_eq!(q.val, 0.);
    close(q.d[0], 3.65589354091503e-50);

    let _guard = TapeScope::guard_with_hessian();
    let z = TapeScope::with_active(|t| t.input(0.));
    let c = ql_ad::TapeVar::from_f64;
    let p = bachelier_price(z * 1e300, c(40.), c(1.), c(1.), c(1.), true);
    let (price, g, h) = TapeScope::with_active(|t| t.value_grad_and_hessian(&p, &[z]));
    assert_eq!(price, 0.);
    close(g[0], q.d[0]);
    close(h[0][0], 1.4632702508383034e252);
}

#[test]
fn deterministic_normal_risk_applies_the_full_cash_and_time_scale() {
    let c = Dual2::<2>::from_value;
    let x = Dual2::<2>::variable;
    let zero = x(0., 0);
    for call in [true, false] {
        let g = bachelier_greeks(c(1.), c(1.), zero, x(4., 1), c(1e308), call);
        close(g.0.d1[0], 7.978845608028654e307);
        close(g.3.val, g.0.d1[0]);
        close(g.5.d2[0][1], -1.5 * g.3.val);
        let g = bachelier_greeks(c(1.), c(1.), zero, x(1e-300, 1), c(1e-300), call);
        close(g.0.d2[1][1], 0.);
        close(g.3.d2[1][1], -9.973557010035817e148);
        let g = bachelier_greeks(c(1.), c(1.), zero * 1e-100, x(1e100, 1), c(1e-300), call);
        close(g.5.d1[0], -3.989422804014327e-251);

        // D and √T move oppositely. The vega slope cancels before rounding.
        let u = x(0., 1);
        let g = bachelier_greeks(
            c(1.),
            c(1.),
            zero,
            (c(1.) - u * 0.5) * 1e100,
            (c(1.) + u * 0.25) * 1e300,
            call,
        );
        assert_eq!(g.3.d1[1], 0.);
        assert_eq!(g.0.d2[0][1], 0.);
    }
    for (f, t, df) in [(1e-200, 1e200, 1e-150), (1e200, 1e-200, 1e150)] {
        for (f, k, call) in [(f, 0., true), (0., f, false)] {
            let g = bachelier_greeks(f, k, 0., t, df, call);
            close(g.5, -df);
        }
    }
}
