use ql_ad::{Dual2, Jet1, Real};
use ql_vol::gaussian_exposure::{GaussianTerm, gaussian_exposure_pair, positive_basket_option};

fn relative(actual: f64, expected: f64) {
    assert!(
        (actual / expected - 1.).abs() < 5e-11,
        "{actual:e} vs {expected:e}"
    );
}

#[test]
fn four_boundaries_preserve_the_cash_in_both_short_exercise_intervals() {
    // Independent 180-digit integration of the tilted normal densities,
    // partitioned at the four zeros near -0.09, 0.06, 0.08 and 0.10.
    let payments = [
        -99004983.3749168,
        403526664.37642395,
        -622950532.2294995,
        431705098.7140581,
        -113314845.30668263,
    ];
    let terms: [_; 5] = std::array::from_fn(|i| GaussianTerm {
        pv: if i == 1 {
            Dual2::<1>::variable(payments[i], 0)
        } else {
            Dual2::from_value(payments[i])
        },
        vol: Dual2::from_value(0.1 * (i + 1) as f64),
    });
    let (pos, neg) = gaussian_exposure_pair(&terms).unwrap();
    relative(pos.val, 0.027120079428352466);
    relative(pos.d1[0], 0.06642308914143526);
    relative(pos.d2[0][0], 1.139198854248101);
    assert_eq!(pos.d2, neg.d2);

    // Differentiate the four crossing equations and the resulting tilted
    // probabilities at 160 digits, with only the second payment active.
    type J = Jet1<Jet1<Dual2<1>>>;
    let nested = terms.map(|t| GaussianTerm {
        pv: if t.pv.has_nonzero_derivative_lanes() {
            J::variable(Jet1::variable(t.pv))
        } else {
            J::from_f64(t.pv.val)
        },
        vol: J::from_f64(t.vol.val),
    });
    let (a, b) = gaussian_exposure_pair(&nested).unwrap();
    relative(a.v.v.d2[0][0], pos.d2[0][0]);
    relative(a.v.dv.d2[0][0], 19.468751124405593);
    relative(a.dv.dv.d2[0][0], 37103.764090768665);
    assert_eq!(a.dv.dv.d2, b.dv.dv.d2);
}

#[test]
fn splitting_one_payment_preserves_a_far_tail_price_and_delta() {
    type D = Dual2<2>;
    for (sd, scale) in [(0.2, 1e150), (40., 1.), (1e-200, 1e-150)] {
        let forward = D::variable(1., 0) * scale;
        let strike = D::variable(1., 1) * (if sd == 0.2 { 2440.6019776245007 } else { 1. } * scale);
        let sigma = D::from_value(sd);
        let mut terms = vec![
            GaussianTerm {
                pv: forward * 0.5,
                vol: sigma
            };
            2
        ];
        let coupon = positive_basket_option(terms.clone(), strike, forward - strike, true).unwrap();
        terms.push(GaussianTerm {
            pv: -strike,
            vol: D::zero(),
        });
        let (call, put) = gaussian_exposure_pair(&terms).unwrap();
        for (price, is_call) in [(coupon, true), (call, true), (put, false)] {
            let expected = ql_vol::black76_undiscounted(forward, strike, sigma, D::one(), is_call);
            for (x, y) in [
                (price.val, expected.val),
                (price.d1[0], expected.d1[0]),
                (price.d1[1], expected.d1[1]),
                (price.d2[0][1], expected.d2[0][1]),
            ] {
                if y == 0. {
                    assert_eq!(x, y);
                } else {
                    relative(x, y);
                }
            }
        }
    }
}

#[test]
fn two_loading_atm_limit_preserves_the_moving_boundary_in_mixed_risk() {
    type D = Dual2<3>;
    let f = D::variable(1., 0);
    let k = D::variable(1., 1);
    let sd = 1e-200;
    let v = D::variable(1., 2) * sd;
    let mut flows = vec![
        GaussianTerm {
            pv: f * 0.5,
            vol: v,
        },
        GaussianTerm {
            pv: f * 0.5,
            vol: v * 2.,
        },
    ];
    let basket = positive_basket_option(flows.clone(), k, f - k, true).unwrap();
    flows.push(GaussianTerm {
        pv: -k,
        vol: D::zero(),
    });
    let (a, b) = gaussian_exposure_pair(&flows).unwrap();
    // The boundary moves by -E[v²] / (2 E[v]) = -5 sd / 6.
    let unit = sd / std::f64::consts::TAU.sqrt();
    for option in [basket, a, b] {
        relative(option.val, 1.5 * unit);
        relative(option.d2[0][2], (2. / 3.) * unit);
        relative(option.d2[1][2], (5. / 6.) * unit);
    }
}

#[test]
fn independently_quoted_coincident_loadings_retain_each_partial() {
    fn value<T: Real>(u: T, v: T) -> T {
        let flows = [
            GaussianTerm {
                pv: T::from_f64(0.25),
                vol: u,
            },
            GaussianTerm {
                pv: T::from_f64(0.75),
                vol: v,
            },
            GaussianTerm {
                pv: -T::one(),
                vol: T::zero(),
            },
        ];
        gaussian_exposure_pair(&flows).unwrap().0
    }
    for vol in [0.2, 40.] {
        let phi = (-0.125_f64 * vol * vol).exp() / std::f64::consts::TAU.sqrt();
        let mark = value(Dual2::<2>::variable(vol, 0), Dual2::variable(vol, 1));
        relative(mark.d1[0], 0.25 * phi);
        relative(mark.d1[1], 0.75 * phi);
        relative(mark.d2[0][1], 0.25 * 0.75 * phi * vol / 4.);
        relative(mark.d2[0][0], 0.25 * (0.25 - 2.) * phi * vol / 4.);
        let guard = ql_ad::TapeScope::guard_with_hessian();
        let xs = ql_ad::TapeScope::with_active(|t| [t.input(vol), t.input(vol)]);
        let y = value(xs[0], xs[1]);
        let (_, g, h) = guard.stop().unwrap().value_grad_and_hessian(&y, &xs);
        for i in 0..2 {
            relative(g[i], mark.d1[i]);
            for j in 0..2 {
                relative(h[i][j], mark.d2[i][j]);
            }
        }
    }
}

#[test]
fn signed_coupon_can_be_smaller_than_one_tick_of_the_principal() {
    // At width 10^-18, the discounted principal exchange has unit normal
    // volatility in cash. The signed coupon moves the exercise boundary.
    let c = Dual2::<1>::from_value;
    for amount in [-2., -1., 1., 2.] {
        let terms = [
            GaussianTerm {
                pv: -c(1e18),
                vol: c(0.),
            },
            GaussianTerm {
                pv: c(1e18),
                vol: c(1e-18),
            },
            GaussianTerm {
                pv: Dual2::variable(amount, 0),
                vol: c(1e-18),
            },
        ];
        let (call, put) = gaussian_exposure_pair(&terms).unwrap();
        relative(call.val, amount * amount.norm_cdf() + amount.norm_pdf());
        relative(call.d1[0], amount.norm_cdf());
        relative(call.d2[0][0], amount.norm_pdf());
        relative(call.val - put.val, amount);
        relative(call.d1[0] - put.d1[0], 1.);
        assert_eq!(call.d2, put.d2);
    }
}
#[test]
fn separate_loading_risk_keeps_coupons_below_one_principal_tick() {
    fn price<T: Real>(v: T, amount: T) -> (T, T) {
        let cash = T::from_f64(1e18);
        let terms = [
            GaussianTerm {
                pv: -cash,
                vol: T::zero(),
            },
            GaussianTerm {
                pv: cash,
                vol: T::from_f64(1e-18),
            },
            GaussianTerm { pv: amount, vol: v },
        ];
        gaussian_exposure_pair(&terms).unwrap()
    }
    let phi = 1_f64.norm_pdf();
    let prob = 1_f64.norm_cdf();
    let (a, b) = price(Dual2::<2>::variable(1e-18, 0), Dual2::variable(1., 1));
    relative(a.val, phi + prob);
    relative(b.val, phi + prob - 1.);
    relative(a.d1[0], phi);
    relative(a.d1[1], prob);
    relative(a.d2[1][1], phi);
    let g = ql_ad::TapeScope::guard_with_hessian();
    let xs = ql_ad::TapeScope::with_active(|t| [t.input(1e-18), t.input(1.)]);
    let (v, _) = price(xs[0], xs[1]);
    let (pv, delta, h) = g.stop().unwrap().value_grad_and_hessian(&v, &xs);
    relative(pv, a.val);
    relative(delta[0], phi);
    relative(h[1][1], phi);
}

#[test]
fn gaussian_crossings_follow_the_quadratic_basket_through_third_order() {
    use ql_vol::gaussian_exposure::{net_value, single_boundary};
    type J = Jet1<Dual2<1>>;
    let c = J::from_f64;
    let x = |v| J::variable(Dual2::variable(v, 0));
    // With y = exp(−v z) the tilted basket has payoff a y² + b y − k.
    for (a, b) in [(0.4, 0.6), (-1., 2.2)] {
        for (k, v) in [(x(1.), c(0.25)), (c(1.), x(0.25))] {
            let w1 = (v * v * 0.5).exp() * b;
            let w2 = (v * v * 2.).exp() * a;
            let terms = [
                GaussianTerm { pv: w1, vol: v },
                GaussianTerm {
                    pv: w2,
                    vol: v * 2.,
                },
                GaussianTerm { pv: -k, vol: c(0.) },
            ];
            let root = (k * (4. * a) + b * b).sqrt();
            let hi = -((k * 2.) / (root + b)).ln() / v;
            let cdf = |u: J| {
                let top = (hi + u).norm_cdf();
                if a > 0. {
                    top
                } else {
                    let lo = -((root + b) / (-2. * a)).ln() / v;
                    top - (lo + u).norm_cdf()
                }
            };
            let exact = w1 * cdf(v) + w2 * cdf(v * 2.) - k * cdf(c(0.));
            let (call, put) = gaussian_exposure_pair(&terms).unwrap();
            let net = net_value(&terms);
            relative(call.dv.d2[0][0], exact.dv.d2[0][0]);
            relative(put.dv.d2[0][0], (exact - net).dv.d2[0][0]);
            if a > 0. {
                let basket = positive_basket_option(terms[..2].to_vec(), k, net, true).unwrap();
                relative(basket.dv.d2[0][0], exact.dv.d2[0][0]);
                let z = single_boundary(&terms, net).unwrap().unwrap().0;
                if k.has_nonzero_derivative_lanes() {
                    relative(z.dv.d2[0][0], hi.dv.d2[0][0]);
                } else {
                    assert!(z.dv.d2[0][0].abs() < 1e-10);
                }
            }
        }
    }
}

#[test]
fn failed_single_boundary_restores_the_callers_tape() {
    use ql_ad::TapeScope;
    use ql_vol::gaussian_exposure::{GaussianExposureError, single_boundary};
    let _guard = TapeScope::guard();
    let (p, v) = TapeScope::with_active(|t| (t.input(1.), t.input(0.)));
    let terms = [
        GaussianTerm { pv: p, vol: v },
        GaussianTerm { pv: -p, vol: v },
    ];
    let len = TapeScope::with_active(|t| t.len());
    assert!(matches!(
        single_boundary(&terms, v),
        Err(GaussianExposureError::Numerical)
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), len);
}

#[test]
fn tilted_masses_and_boundary_risk_match_the_cash_derivative_on_both_sides() {
    use ql_vol::gaussian_exposure::gaussian_exercise;
    let c = Dual2::<1>::from_value;
    let terms = [
        GaussianTerm {
            pv: c(50.),
            vol: c(-0.2),
        },
        GaussianTerm {
            pv: c(50.),
            vol: c(0.2),
        },
        GaussianTerm {
            pv: Dual2::variable(-100., 0),
            vol: c(0.),
        },
    ];
    let (call, positive) = gaussian_exercise(&terms, true).unwrap();
    let (put, negative) = gaussian_exercise(&terms, false).unwrap();
    assert_eq!(positive.len(), terms.len());
    assert_eq!(negative.len(), terms.len());
    // At 100 exp(−.02) cosh(.2 Z)=100 the two roots are ±d.
    let d = 0.02_f64.exp().acosh() / 0.2;
    for ((leg, hi), lo) in terms.iter().zip(positive).zip(negative.iter()) {
        let v = leg.vol.val;
        let inside = ql_math::norm_cdf(v + d) - ql_math::norm_cdf(v - d);
        relative(lo.val, inside);
        relative(hi.val, 1. - inside);
        assert!((hi.d1[0] + lo.d1[0]).abs() < 1e-14);
    }
    relative(-put.d1[0], negative[2].val);
    relative(-put.d2[0][0], negative[2].d1[0]);
    relative(call.d1[0], 1. - negative[2].val);
    relative(call.d2[0][0], put.d2[0][0]);
}

#[test]
fn unrepresentable_exercise_slope_restores_the_callers_tape() {
    use ql_ad::{TapeScope, TapeVar};
    use ql_vol::gaussian_exposure::{GaussianExposureError, gaussian_exercise};
    let guard = TapeScope::guard();
    let vol = TapeScope::with_active(|t| t.input(0.1));
    let c = TapeVar::from_f64;
    let terms = [
        GaussianTerm { pv: c(1e-320), vol },
        GaussianTerm {
            pv: c(-1e-320),
            vol: c(0.1000000001),
        },
    ];
    let before = TapeScope::with_active(|t| t.len());
    assert!(matches!(
        gaussian_exercise(&terms, true),
        Err(GaussianExposureError::Numerical)
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    let output = vol * vol;
    assert_eq!(
        guard.stop().unwrap().gradient_from(output).gradient(vol),
        0.2
    );
}
