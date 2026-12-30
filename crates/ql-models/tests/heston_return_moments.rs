use ql_ad::{Dual2 as J, Real};
use ql_models::{HestonReturnProjector, PiecewiseTimeDependentHestonModel, PtdHestonPiece};

#[test]
fn failed_projection_preserves_the_cursor_and_callers_tape() {
    use ql_ad::{TapeScope, TapeVar};
    let guard = TapeScope::guard();
    let k = TapeScope::with_active(|t| t.input(2.));
    let c = TapeVar::from_f64;
    let m = model(c(0.04), k, c(0.05), c(0.3), c(-0.7));
    let mut projector = HestonReturnProjector::new(&m, 0., m.v0).unwrap();
    let before = TapeScope::with_active(|t| t.len());
    assert!(projector.next_return(f64::MAX).is_err());
    assert_eq!(before, TapeScope::with_active(|t| t.len()));
    assert!(projector.advance_to(f64::MAX).is_err());
    assert!(
        projector
            .expected_integrated_variance(1., f64::MAX)
            .is_err()
    );
    assert_eq!(before, TapeScope::with_active(|t| t.len()));
    assert!(
        projector
            .next_return(0.5)
            .unwrap()
            .log_return_variance
            .val()
            > 0.
    );
    drop(guard.stop());
}

fn near(a: f64, b: f64, e: f64) {
    assert!((a - b).abs() <= e, "{a:e} vs {b:e}");
}
fn model<T: Real>(v: T, k: T, t: T, s: T, r: T) -> PiecewiseTimeDependentHestonModel<T> {
    PiecewiseTimeDependentHestonModel::new(
        v,
        vec![0., 10.],
        vec![PtdHestonPiece {
            kappa: k,
            theta: t,
            sigma_v: s,
            rho: r,
        }],
    )
}
#[test]
fn leverage_and_volvol_price_the_discrete_not_continuous_return() {
    type A = J<2>;
    let v = A::from_f64(0.035);
    let sigma = A::variable(0.65, 0);
    let rho = A::variable(-0.83, 1);
    let m = model(v, A::zero(), A::from_f64(0.07), sigma, rho);
    let h = 2.3;
    let mut c = HestonReturnProjector::new(&m, 0., v).unwrap();
    let a = c.next_return(h).unwrap();
    let e = v * h * (A::one() - rho * sigma * (h / 2.) + sigma * sigma * (h * h / 12.));
    near(a.expected_quadratic_variation.val, v.val * h, 1e-16);
    for (x, y) in [
        (a.log_return_variance.val, e.val),
        (a.log_return_variance.d1[0], e.d1[0]),
        (a.log_return_variance.d2[0][1], e.d2[0][1]),
        (a.log_return_variance.d2[0][0], e.d2[0][0]),
    ] {
        near(x, y, 3e-15);
    }
    near(c.state_moments().1.val, 0.65 * 0.65 * 0.035 * h, 1e-16);
}
#[test]
fn near_unit_leverage_retains_the_terminal_variance_layer() {
    // xi=2*kappa, rho=1 gives log return = deterministic drift + (V_T−V_0)/(2*kappa).
    for k in [0.01, 2., 1e5] {
        let h = 2.5;
        let m = model(0.033, k, 0.06, 2. * k, 1.);
        let mut c = HestonReturnProjector::new(&m, 0., m.v0).unwrap();
        let q = c.next_return(h).unwrap();
        let want = c.state_moments().1 / (4. * k * k);
        near(q.log_return_variance / want, 1., 2e-13);
    }
}
#[test]
fn a_forward_return_does_not_consume_pre_window_variation() {
    let m = model(1e300, 800., 0., 0., 0.);
    let mut p = HestonReturnProjector::new(&m, 0., m.v0).unwrap();
    let want = (1e300_f64.ln() - 800.).exp() / 800.;
    let q = p.expected_integrated_variance(1., 2.).unwrap();
    near(q / want, 1., 6e-14);
    p.advance_to(1.).unwrap();
    near(
        p.next_return(2.).unwrap().log_return_variance / want,
        1.,
        6e-14,
    );
    // A huge, frozen pre-start variance may have an unrepresentable *past integral*.
    // Only the future return is part of the issued contract.
    let m = PiecewiseTimeDependentHestonModel::new(
        1e308,
        vec![0., 4., 8., 12.],
        vec![
            PtdHestonPiece {
                kappa: 0.,
                theta: 0.,
                sigma_v: 0.,
                rho: 0.,
            },
            PtdHestonPiece {
                kappa: 400.,
                theta: 0.04,
                sigma_v: 0.,
                rho: 0.,
            },
            PtdHestonPiece {
                kappa: 0.5,
                theta: 0.04,
                sigma_v: 0.,
                rho: 0.,
            },
        ],
    );
    let mut c = HestonReturnProjector::new(&m, 0., m.v0).unwrap();
    near(c.expected_integrated_variance(8., 9.).unwrap(), 0.04, 1e-15);
    c.advance_to(8.).unwrap();
    near(c.next_return(9.).unwrap().log_return_variance, 0.04, 1e-15);
}

#[test]
fn the_shifted_basis_and_the_tape_keep_a_small_leverage_variance() {
    let k = 800.;
    let p = model(1e300, k, 0., 2. * k, 1.);
    let mut m = HestonReturnProjector::new(&p, 0., p.v0).unwrap();
    // In this correlated limit the mean-return drift can be enormous, yet
    // Var(log return)=v0 B(1)exp(-k) is small and independently observable.
    let z = m.next_return(1.).unwrap();
    near(
        z.log_return_variance / ((1e300_f64.ln() - k).exp() / k),
        1.,
        6e-14,
    );

    fn calc<T: Real>([x, y]: [T; 2]) -> T {
        let k = x + 2.;
        let init = y + 0.07;
        let m = PiecewiseTimeDependentHestonModel::new(
            init,
            vec![0., 1., 3.],
            vec![
                PtdHestonPiece {
                    kappa: k,
                    theta: T::from_f64(0.06),
                    sigma_v: k * 2. + y,
                    rho: T::from_f64(1.),
                },
                PtdHestonPiece {
                    kappa: y + 0.31,
                    theta: x + 0.04,
                    sigma_v: y + 0.51,
                    rho: x - 0.8,
                },
            ],
        );
        let mut c = HestonReturnProjector::new(&m, 0., init).unwrap();
        c.next_return(2.4).unwrap().log_return_variance
    }
    use ql_ad::{TapeScope, TapeVar};
    let d = calc([Dual::variable(0., 0), Dual::variable(0., 1)]);
    type Dual = J<2>;
    let g = TapeScope::guard_with_hessian();
    let x: [TapeVar<f64>; 2] = TapeScope::with_active(|t| std::array::from_fn(|_| t.input(0.)));
    let z = calc(x);
    let t = g.stop().unwrap();
    let (v, p, h) = t.value_grad_and_hessian(&z, &x);
    near(v, d.val, 5e-14);
    for i in 0..2 {
        near(p[i], d.d1[i], 5e-13);
        for j in 0..2 {
            near(h[i][j], d.d2[i][j], 5e-12);
        }
    }
}
