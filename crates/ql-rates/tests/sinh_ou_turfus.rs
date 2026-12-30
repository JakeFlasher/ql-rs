use ql_ad::{Dual, Dual2, Real, TapeScope};
use ql_curves::FlatForwardCurve;
use ql_rates::{SinhOuRfrCapletSpec as Spec, price_sinh_ou_rfr_caplet as price, sinh_ou_sigma_zz};
use ql_time::Date;

fn spec<T: Real>(start: f64, end: f64, a: T, s: T, g: T, y: T, k: T) -> Spec<T> {
    Spec {
        notional: T::one(),
        start_time: start,
        end_time: end,
        strike: k,
        alpha_mean_reversion: a,
        sigma_short_rate: s,
        gamma_smile: g,
        y_star_skew: y,
        is_caplet: true,
        is_backward_compounded: true,
    }
}

fn close(got: f64, want: f64, tol: f64) {
    assert!(
        (got - want).abs() <= tol * want.abs(),
        "{got:.17e} vs {want:.17e}"
    );
}

#[test]
fn no_variance_floor_or_artificial_tenor_and_the_fixed_atm_right_vega() {
    let c = Dual::<1>::from_value;
    let curve = FlatForwardCurve::new(Date::EPOCH, c(0.));
    for (t1, t2) in [(0., 0.25), (0.5, 0.5 + 1e-13), (1., 2.)] {
        let span = t2 - t1;
        for back in [false, true] {
            for s in [0., 1e-30, 1e-200] {
                let mut trade = spec(t1, t2, c(0.), Dual::variable(s, 0), c(0.), c(0.), c(0.));
                trade.is_backward_compounded = back;
                let unit = span * (t1 + if back { span / 3. } else { 0. }).sqrt()
                    / std::f64::consts::TAU.sqrt();
                for cap in [false, true] {
                    trade.is_caplet = cap;
                    let p = price(&trade, &curve);
                    close(p.npv.val, s * unit, 4e-15);
                    close(p.npv.d[0], unit, 5e-15);
                    close(p.implied_hw_short_rate_vol.val, s, 1e-15);
                }
            }
        }
    }
    // At fixed ATM the skew contributes (cosh(gamma*y*)−1) times
    // the Gaussian standard deviation to C1 as sigma tends to zero.
    let mut skewed = spec(
        0.5,
        1.,
        c(0.),
        Dual::variable(0., 0),
        c(12.),
        c(-0.02),
        c(0.),
    );
    let adj = (2. * 0.24_f64.cosh() - 1.).sqrt();
    for (back, time) in [(false, 0.5), (true, 2. / 3.)] {
        skewed.is_backward_compounded = back;
        let p = price(&skewed, &curve);
        assert_eq!(p.npv.val, 0.);
        close(p.implied_hw_short_rate_vol.d[0], adj, 2e-14);
        close(
            p.npv.d[0],
            0.5 * adj * (time / std::f64::consts::TAU).sqrt(),
            2e-14,
        );
    }

    let curve = FlatForwardCurve::new(Date::EPOCH, 0.);
    let mut trade = spec(0., 0.25, 0.05, 0.02, 6., -0.01, 0.);
    trade.is_backward_compounded = false;
    assert_eq!(price(&trade, &curve).npv, 0.);
    trade.strike = -1e-18;
    trade.notional = 1e18;
    assert_eq!(price(&trade, &curve).npv, 0.25);
    trade.strike = -5.;
    assert_eq!(price(&trade, &curve).npv, 1.25e18);
    trade.start_time = trade.end_time;
    assert_eq!(price(&trade, &curve).npv, 0.);
    trade.start_time = 1.;
    assert!(price(&trade, &curve).npv.is_nan());
}

#[test]
fn gaussian_variance_is_exact_across_the_accrual_boundary() {
    let curve = FlatForwardCurve::new(Date::EPOCH, 0.);
    let trade = spec(0.5, 10.5, 0.75, 0.01, 0., 0., 0.);
    let term = price(
        &Spec {
            is_backward_compounded: false,
            ..trade
        },
        &curve,
    );
    let comp = price(&trade, &curve);
    let b = -(-7.5_f64).exp_m1() / 0.75;
    let v = b * b * 1e-4 * (-(-0.75_f64).exp_m1() / 1.5);
    close(term.base_variance, v, 3e-15);
    close(
        comp.base_variance,
        v + sinh_ou_sigma_zz(0.75, 0.01, 0., 0.5, 10.5),
        3e-15,
    );
    close(comp.npv, 0.015372306950050877, 1e-14);
    for p in [term, comp] {
        assert_eq!(p.base_variance, p.effective_variance);
        assert_eq!(p.implied_hw_short_rate_vol, 0.01);
        assert_eq!(p.smile_skew_variance_adj, 0.);
    }
}

#[test]
fn independent_turfus_integrals_cover_long_reset_short_accrual_and_negative_rates() {
    // Direct 45-digit quadrature of arXiv:2301.01260 (3.1–8), (4.6),
    // (5.19–26) and (5.30–36), using actual, unnormalized covariances.
    for (back, mut trade, r, (pv, v), (adj, c2)) in [
        (
            true,
            spec(0., 1. / 365., 0.03, 0.0001, 12., -0.01, 0.),
            0.,
            (3.3266344258718425e-9, 6.854462134005665e-17),
            (9.88227520351889e-19, -2.1668036778863378e-14),
        ),
        (
            true,
            spec(29.5, 30., 0.3, 0.015, 25., 0., 0.),
            0.,
            (0.004074341649386849, 9.213245976814671e-5),
            (1.2170955774340918e-5, -9.442567644199514e-5),
        ),
        (
            false,
            spec(29.5, 30., 0.3, 0.015, 25., 0., 0.),
            0.,
            (0.0038905709324768218, 8.340547469977559e-5),
            (1.1700978496690134e-5, -8.597565337047852e-5),
        ),
        (
            true,
            spec(0.25, 1.25, 0., 0.01, 15., 0.012, 0.033),
            0.031,
            (0.002426940251355975, 5.908879336964825e-5),
            (2.189503414463768e-6, 8.470358119740581e-5),
        ),
        (
            true,
            spec(0.5, 10.5, 0.75, 0.01, 25., -0.012, 0.03),
            0.028,
            (0.026174076737601755, 0.0015455273935542628),
            (0.00016129025274161995, -0.0006070457408114901),
        ),
        (
            false,
            spec(0.5, 0.75, 0.05, 0.01, 1.2, -0.15, -0.02),
            -0.02,
            (0.0007167768887481815, 3.0103889281562726e-6),
            (9.800485573086313e-8, -1.30780373644643e-6),
        ),
        (
            true,
            spec(3., 3.25, 0.1, 0.01, 1e-5, 0.01, 0.03),
            0.03,
            (0.001389810028275046, 1.426341198016705e-5),
            (3.35910877494467e-19, 2.742030082458289e-17),
        ),
    ] {
        let curve = FlatForwardCurve::new(Date::EPOCH, r);
        let (t1, t2, k) = (trade.start_time, trade.end_time, trade.strike);
        trade.is_backward_compounded = back;
        let p = price(&trade, &curve);
        close(p.npv, pv, 3e-13);
        close(p.base_variance, v, 2e-14);
        close(p.smile_skew_variance_adj, adj, 2e-12);
        close(p.c2_skew, c2, 2e-13);
        trade.is_caplet = false;
        let parity = (-r * t1).exp() - (1. + k * (t2 - t1)) * (-r * t2).exp();
        assert!((p.npv - price(&trade, &curve).npv - parity).abs() < 4e-16);
    }
}

#[test]
fn zero_smile_keeps_its_curvature_and_signed_mixed_derivatives() {
    let c = Dual2::<1>::from_value;
    let sigma = 0.01_f64;
    let curve = FlatForwardCurve::new(Date::EPOCH, c(0.));
    let p = price(
        &spec(
            0.,
            1.,
            c(0.),
            c(sigma),
            Dual2::variable(0., 0),
            c(0.),
            c(0.),
        ),
        &curve,
    );
    // At a=T1=y*=0 the second-order smile integrals reduce to
    // integral_0^1 (u−u²/2)^3 du = 2/35 and d²SigmaZZ = 5 sigma^4 / 12.
    let dv = sigma.powi(4) * (5. / 12. + 4. / 35. * (7. * sigma * sigma / 12. - 1.));
    let st = sigma / 3_f64.sqrt();
    assert_eq!(p.npv.d1[0], 0.);
    close(p.effective_variance.d2[0][0], dv, 2e-13);
    close(p.npv.d2[0][0], dv * (st / 2.).norm_pdf() / (2. * st), 2e-13);

    let run = |[a, g, y]: [Dual2<3>; 3]| {
        let c = Dual2::from_value;
        price(
            &spec(1., 1.5, a, c(0.015), g, y, c(0.031)),
            &FlatForwardCurve::new(Date::EPOCH, c(0.03)),
        )
        .npv
    };
    let params = [0.1, 12., -0.01];
    let direct = run(std::array::from_fn(|i| Dual2::variable(params[i], i)));
    let guard = TapeScope::guard_with_hessian();
    let inputs = TapeScope::with_active(|t| params.map(|v| t.input(v)));
    let [a, g, y] = inputs;
    let c = ql_ad::TapeVar::from_f64;
    let reverse = price(
        &spec(1., 1.5, a, c(0.015), g, y, c(0.031)),
        &FlatForwardCurve::new(Date::EPOCH, c(0.03)),
    )
    .npv;
    let (value, grad, hess) = guard
        .stop()
        .unwrap()
        .value_grad_and_hessian(&reverse, &inputs);
    close(value, direct.val, 1e-13);
    for i in 0..3 {
        close(grad[i], direct.d1[i], 5e-11);
        let h = 2e-5 * params[i].abs();
        let bump = |dh| {
            run(std::array::from_fn(|j| {
                Dual2::variable(params[j] + if i == j { dh } else { 0. }, j)
            }))
        };
        let (plus, minus) = (bump(h), bump(-h));
        for j in 0..3 {
            close(hess[i][j], direct.d2[i][j], 1e-10);
            close((plus.d1[j] - minus.d1[j]) / (2. * h), direct.d2[i][j], 4e-6);
        }
    }
}

#[test]
fn shared_hull_white_and_sinh_ou_prices_keep_tiny_carry_and_far_tail_cash() {
    use ql_rates::{RfrRateType, hw1f_rfr_caplet_price};
    for (r, start, end, sigma, strike, notional, expected) in [
        (1e-18, 0., 0.25, 0., 0., 1e18, 0.25),
        (-1e-18, 0., 0.25, 0., 0., 1e18, 0.25),
        (0.03, 0., 1e-12, 0., 0., 1e18, -(-3e-14_f64).exp_m1() * 1e18),
        (-0.03, 0., 1e-12, 0., 0., 1e18, 3e-14_f64.exp_m1() * 1e18),
        (0.03, 1., 1. + 1e-12, 0., 0., 1e18, 29115.95420164669),
        // A 40-sigma Black tail with a 120-digit discounted normal reference.
        (
            0.,
            1.,
            2.,
            0.01,
            0.4_f64.exp_m1(),
            1e200,
            1.1149246229004963e-153,
        ),
    ] {
        let curve = FlatForwardCurve::new(Date::EPOCH, r);
        let mut trade = spec(start, end, 0., sigma, 0., 0., strike);
        trade.is_caplet = r >= 0.;
        trade.notional = notional;
        trade.is_backward_compounded = false;
        let hw = hw1f_rfr_caplet_price(
            &curve,
            0.,
            sigma,
            start,
            end,
            strike,
            notional,
            trade.is_caplet,
            RfrRateType::ForwardLooking,
        );
        for p in [hw, price(&trade, &curve).npv] {
            close(p, expected, 1e-12);
        }
    }
}

#[test]
fn long_date_rule_resolves_both_gaussian_boundary_layers() {
    let curve = FlatForwardCurve::new(Date::EPOCH, 0.);
    let mut trade = spec(0.5, 7.5, 200., 0.015, 25., 0.01, 0.);
    trade.is_backward_compounded = false;
    let term = price(&trade, &curve);
    // B* = exp(c)/a times the integral of exp(−c x²) from exp(−a L) to one,
    // c = (sigma * gamma)² / (4 a). Evaluate the erf primitive at 100 digits.
    close(term.base_variance, 1.4065796323338206e-11, 2e-13);
    trade.is_backward_compounded = true;
    let comp = price(&trade, &curve);
    close(
        comp.base_variance,
        term.base_variance + sinh_ou_sigma_zz(200., 0.015, 25., 0.5, 7.5),
        2e-13,
    );
}

#[test]
fn zero_diffusion_sofr_equals_the_compounded_forward_at_tiny_carry() {
    use ql_rates::hw1f_sofr_futures_rate_3m;
    let c = Dual2::<1>::from_value;
    for (start, end, r) in [
        (0., 0.25, 1e-18),
        (0., 0.25, -1e-18),
        (1., 1. + 1e-12, 0.03),
        (1., 1. + 1e-12, -0.03),
    ] {
        let span = end - start;
        let curve = FlatForwardCurve::new(Date::EPOCH, Dual2::variable(r, 0));
        let v = hw1f_sofr_futures_rate_3m(&curve, c(0.1), c(0.), start, end);
        close(v.val, (r * span).exp_m1() / span, 2e-15);
        close(v.d1[0], (r * span).exp(), 2e-15);
        close(v.d2[0][0], span * (r * span).exp(), 4e-15);
    }
}
