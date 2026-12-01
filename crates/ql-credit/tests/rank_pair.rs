use ql_ad::{Dual2, Real};
use ql_credit::{
    FactorCopulaFamily as F, InhomogeneousIssuerSpec as I, InhomogeneousKthToDefaultSpec as Spec,
    InhomogeneousKthToDefaultValuation as Value, ProtectionSide,
    inhomogeneous_kth_to_default_probabilities as tails,
    price_inhomogeneous_kth_to_default as price,
};
use ql_curves::FlatForwardCurve;
use ql_time::Date;

fn relative(x: f64, y: f64, tol: f64) {
    assert!(
        (x - y).abs() <= tol * y.abs(),
        "{x:e} vs {y:e}: tolerance {tol:e}"
    );
}
fn term<T: Real>(rows: &[[T; 2]], family: &F<T>, k: usize) -> Value<T> {
    let is = [0, 1].map(|i| {
        I::from_horizon_probs(
            T::one(),
            T::from_f64([0.1, 0.7][i]),
            rows.iter().map(|r| r[i]).collect(),
        )
    });
    let s = Spec {
        side: ProtectionSide::Buyer,
        k,
        notional: T::one(),
        running_spread: T::from_f64(0.02),
        accrual_fractions: vec![],
        payment_times: (1..=rows.len()).map(|i| i as f64).collect(),
        settles_accrual: false,
    };
    price(
        &s,
        &is,
        family,
        &FlatForwardCurve::new(Date::from_ymd(2024, 4, 10).unwrap(), T::zero()),
    )
    .unwrap()
}
#[test]
fn student_and_clayton_endpoints_and_unequal_rank_cash() {
    // Independent t_{nu+1} conditioning in probability space and 180-digit
    // Clayton CDF corner differences. The old common-factor quadrature misses
    // even the *first* tail here (0.14998690664).
    for (f, second, first_cash, next_second_cash) in [
        (
            F::StudentT {
                loadings: vec![0.999],
                df_market: 6.,
            },
            0.06999951709904077,
            0.9 * 0.03500024145047962 + 0.3 * 0.11500024145047961,
            0.9 * 0.0004999997779718343 + 0.3 * 0.06549999177184436,
        ),
        (
            F::Clayton { theta: 0.7 },
            0.04194779085873027,
            0.9 * 0.04902610457063487 + 0.3 * 0.12902610457063485,
            0.9 * 0.0003209577328818943 + 0.3 * 0.049720238737156544,
        ),
    ] {
        let rows = [[0.07, 0.15]];
        let is = rows[0].map(|q| I::from_single_horizon_prob(1., 0.5, q));
        let probs = tails(&is, &f, 1.).unwrap();
        relative(probs[1], second, 3e-13);
        relative(probs[0], 0.22 - second, 3e-13);
        relative(term(&rows, &f, 1).protection_leg_npv, first_cash, 2e-13);
        let a = [[0.07, 0.005]];
        let b = [a[0], [0.071, 0.3]];
        let dif = term(&b, &f, 2).protection_leg_npv - term(&a, &f, 2).protection_leg_npv;
        relative(dif, next_second_cash, 3e-12);
    }
}
#[test]
fn tiny_upper_lower_and_constant_zero_are_not_rounded_away() {
    let t = F::StudentT {
        loadings: vec![0.999, -0.999],
        df_market: 4.,
    };
    relative(
        term(&[[0.07, 0.15]], &t, 2).maturity_kth_default_prob,
        6.1167437189855574e-9,
        3e-13,
    );
    let q = [0.99999, 0.9999999];
    relative(
        term(&[q], &F::Clayton { theta: 0.7 }, 1).risky_annuity,
        1.6999939895924331e-12,
        2e-13,
    );
    for f in [&t, &F::Clayton { theta: 0.7 }] {
        let p = term(&[[0., 0.], [0.1, 0.]], f, 2);
        assert_eq!(p.protection_leg_npv, 0.);
        assert_eq!(p.maturity_kth_default_prob, 0.);
    }
}
#[test]
fn smooth_fair_quote_carries_market_and_moving_marginal_hessian() {
    fn fair<T: Real>(a: T, x: T, clay: bool) -> T {
        let f = if clay {
            F::Clayton { theta: a }
        } else {
            F::StudentT {
                loadings: vec![a, T::from_f64(-0.89)],
                df_market: 4.3,
            }
        };
        term(
            &[
                [T::from_f64(0.13), T::from_f64(0.15)],
                [x, T::from_f64(0.32)],
            ],
            &f,
            1,
        )
        .fair_spread
    }
    type D = Dual2<2>;
    for clay in [false, true] {
        let a = 0.8;
        let p = 0.26;
        let h = 4e-5;
        let g = fair(D::variable(a, 0), D::variable(p, 1), clay);
        let f = |x, y| fair(a + x, p + y, clay);
        relative(g.d1[0], (f(h, 0.) - f(-h, 0.)) / (2. * h), 3e-7);
        relative(g.d1[1], (f(0., h) - f(0., -h)) / (2. * h), 3e-7);
        relative(
            g.d2[0][1],
            (f(h, h) - f(h, -h) - f(-h, h) + f(-h, -h)) / (4. * h * h),
            5e-5,
        );
        relative(
            g.d2[0][0],
            (f(h, 0.) - 2. * f(0., 0.) + f(-h, 0.)) / (h * h),
            8e-5,
        );
    }
    // Right expansion about Clayton independence, not a frozen independence branch.
    let h = 2e-5;
    let g = fair(D::variable(0., 0), D::variable(0.26, 1), true);
    let f = |t| fair(t, 0.26, true);
    relative(
        g.d1[0],
        (-3. * f(0.) + 4. * f(h) - f(2. * h)) / (2. * h),
        3e-7,
    );
    relative(
        g.d2[0][0],
        (2. * f(0.) - 5. * f(h) + 4. * f(2. * h) - f(3. * h)) / (h * h),
        2e-4,
    );
}
