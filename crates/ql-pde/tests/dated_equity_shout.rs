use ql_pde::{
    HhwFdConfig,
    ShoutState::{self, *},
    dated_equity_fd::{
        DatedEquityMarket, DatedEquityOption, EquityDiscountCurve, EquityDividendModel,
        EquityExercise,
        EquitySpotSide::{self, *},
        EquityVarianceCurve,
    },
    price_dated_equity_shout as price,
};
use ql_time::{Date, DayCounter::Act365Fixed};
fn day(x: i32) -> Date {
    Date(0).add_days(x)
}
fn market(t: i32, rlog: f64, qlog: f64, v: f64) -> DatedEquityMarket {
    let curve = |log| {
        EquityDiscountCurve::from_log_discounts(day(0), Act365Fixed, vec![(day(t), log)]).unwrap()
    };
    DatedEquityMarket {
        risk_free: curve(rlog),
        carry: curve(qlog),
        variance: EquityVarianceCurve::new(day(0), Act365Fixed, vec![(day(t), v)]).unwrap(),
    }
}
fn opt<'a>(dates: &'a [Date], cash: &'a [(Date, f64)]) -> DatedEquityOption<'a> {
    DatedEquityOption {
        valuation: day(0),
        maturity: day(365),
        spot: 100.,
        strike: 70.,
        is_call: true,
        dividends: cash,
        exercise: EquityExercise::Bermudan(dates),
        model: EquityDividendModel::Escrowed,
        today: Cum,
        maturity_cash: Ex,
    }
}
fn close(a: f64, b: f64, e: f64) {
    assert!((a - b).abs() <= e, "{a} != {b} ({e})");
}
fn cfg(nx: usize, nt: usize) -> HhwFdConfig {
    HhwFdConfig {
        nx,
        nt,
        ..Default::default()
    }
}

#[test]
fn the_lock_is_on_the_quoted_equity_and_is_paid_at_maturity() {
    let m = market(365, 0., 0., 0.16);
    let ds = [day(0), day(365)];
    let g = cfg(81, 50);
    // Maturity payoff max[(S_T−K)+,L] = L+(S_T−K−L)+. Legacy
    // residual-ATM QL instead prices 41.0963593214 for the first row.
    for (call, strike, cash, want) in [
        (true, 70., 30., 33.37115188537554),
        (true, 100., 30., 3.3711518853755376),
        (false, 130., 15., 53.33787665669535),
        (true, 70., 0., 45.85194188782061),
    ] {
        let cash = [(day(182), cash)];
        let o = DatedEquityOption {
            strike,
            is_call: call,
            ..opt(&ds, &cash)
        };
        let out = price(&m, &o, Available, Cum, &g).unwrap();
        close(out.price, want, 4e-13);
        assert_eq!(out.time_steps, 0);
    }
    let cash = [(day(182), 30.)];
    let o = opt(&ds, &cash);
    let muted = price(&m, &o, Locked(0.), Ex, &g).unwrap();
    close(muted.price, 11.09635932147445, 1e-13);
    let alive = price(&m, &o, Available, Ex, &g).unwrap();
    assert!(alive.price > muted.price);
    let m = market(365, -0.1, 0., 0.);
    let o = DatedEquityOption {
        spot: 10.,
        strike: 120.,
        is_call: false,
        ..opt(&ds, &[])
    };
    close(
        price(&m, &o, Locked(120.), Ex, &g).unwrap().price,
        120. * (-0.1_f64).exp(),
        2e-14,
    );
}

#[test]
fn dated_cum_and_ex_rights_cannot_reappear_after_their_event() {
    let m = market(365, 0., 0., 0.);
    let ds = [day(0)];
    let c = [(day(0), 20.)];
    let o = DatedEquityOption {
        strike: 90.,
        ..opt(&ds, &c)
    };
    let mark = |o: &_, side| price(&m, o, Available, side, &cfg(81, 50)).unwrap().price;
    assert_eq!((mark(&o, Cum), mark(&o, Ex)), (10., 0.));
    let after = DatedEquityOption {
        spot: 80.,
        today: Ex,
        ..o
    };
    assert_eq!(mark(&after, Cum), 0.);
    let terminal = [day(365)];
    let c = [(day(365), 20.)];
    let ob = DatedEquityOption {
        is_call: false,
        maturity_cash: Cum,
        strike: 90.,
        ..opt(&terminal, &c)
    };
    assert!(price(&m, &ob, Available, Ex, &cfg(101, 60)).is_err());
    assert_eq!(
        price(&m, &ob, Locked(4.), Ex, &cfg(101, 60)).unwrap().price,
        4.
    );
    let cum = DatedEquityOption {
        maturity_cash: Ex,
        is_call: true,
        ..ob
    };
    assert_eq!((mark(&cum, Cum), mark(&cum, Ex)), (10., 0.));
    let american = DatedEquityOption {
        exercise: EquityExercise::American { from: day(0) },
        ..ob
    };
    assert_eq!(
        price(&m, &american, Available, Cum, &cfg(81, 50))
            .unwrap()
            .price,
        0.
    );
    assert!(price(&m, &american, Available, Ex, &cfg(81, 50)).is_err());
    let american_ex = DatedEquityOption {
        maturity_cash: Ex,
        ..american
    };
    assert_eq!(
        price(&m, &american_ex, Available, Ex, &cfg(81, 50))
            .unwrap()
            .price,
        10.
    );
}

#[test]
fn deterministic_curve_increments_and_a_true_atm_kink_survive_rebasing() {
    // At 10^16 the terminal forward rounds back to spot; the actual deterministic gain is 0.02.
    let m = market(365, -2e-18, 0., 0.);
    let ds = [day(0)];
    let o = DatedEquityOption {
        spot: 1e16,
        strike: 1e16,
        ..opt(&ds, &[])
    };
    let pv = price(&m, &o, Available, Cum, &cfg(41, 40)).unwrap();
    close(pv.price, 0.02, 1e-17);
    close(pv.delta, 1., 2e-16);
    assert_eq!(pv.gamma, 0.);
    // The contractual decision uses the observed, exactly ATM quote, even when
    // the forward-to-spot transformation is not an exact floating point inverse.
    let m = market(365, -0.091, 0.013, 0.16);
    let o = DatedEquityOption {
        strike: 100.,
        ..opt(&ds, &[])
    };
    let mid = price(&m, &o, Available, Ex, &cfg(41, 40)).unwrap();
    let bump = |b| {
        price(
            &m,
            &DatedEquityOption {
                spot: o.spot + b,
                ..o
            },
            Available,
            Ex,
            &cfg(41, 40),
        )
        .unwrap()
    };
    assert!(mid.gamma.is_nan());
    close(
        mid.delta,
        0.5 * (bump(-1e-6).delta + bump(1e-6).delta),
        3e-8,
    );
}

#[test]
fn independent_conditional_gaussians_verify_both_rights_and_spot_derivatives() {
    let dates = [day(93), day(247), day(411)];
    let curve = |ys: [f64; 3]| {
        EquityDiscountCurve::new(day(0), Act365Fixed, dates.into_iter().zip(ys).collect()).unwrap()
    };
    let m = DatedEquityMarket {
        risk_free: curve([1.008, 0.970, 0.944]),
        carry: curve([0.995, 1.02, 0.986]),
        variance: EquityVarianceCurve::new(
            day(0),
            Act365Fixed,
            dates.into_iter().zip([0.0275, 0.0912, 0.138]).collect(),
        )
        .unwrap(),
    };
    let c = [(day(93), 8.), (day(177), 15.), (day(247), 4.)];
    let g = cfg(801, 410);
    let mark = |ds: &[Date], state: ShoutState, side: EquitySpotSide, grid: &HhwFdConfig| {
        price(
            &m,
            &DatedEquityOption {
                strike: 76.,
                maturity: day(411),
                ..opt(ds, &c)
            },
            state,
            side,
            grid,
        )
        .unwrap()
    };
    let two = mark(&dates[..2], Available, Ex, &g);
    // Nested 40-point Gauss-Legendre on conditional normals, split at exercise
    // boundaries; score Greeks on the first independent normal transition.
    for (got, want, tol) in [
        (two.price, 19.41438849341124, 1.2e-4),
        (two.delta, 0.994852675984229, 1e-5),
        (two.gamma, 0.0104768902395633, 8e-7),
    ] {
        close(got, want, tol);
    }
    let one = mark(&dates[1..2], Available, Cum, &g);
    for (got, want) in [
        (one.price, 14.77931655505071),
        (one.delta, 0.7603314693600378),
        (one.gamma, 0.01590320896895619),
    ] {
        close(got, want, 4e-13);
    }
    assert!(two.price > mark(&dates[1..2], Available, Ex, &g).price);
    assert!(two.price > mark(&dates[..1], Available, Ex, &g).price);
}

#[test]
fn tiny_positive_variance_before_and_after_the_right_is_not_zero_variance() {
    let v = 1e-40;
    let m = market(366, 0., 0., 2. * v);
    let d = [day(183)];
    let o = DatedEquityOption {
        strike: 100.,
        maturity: day(366),
        ..opt(&d, &[])
    };
    let pv = price(&m, &o, Available, Ex, &cfg(41, 40)).unwrap();
    // Two equal Gaussian increments: the normalized expectation of max(0,Z1,Z1+Z2)
    // is (1+1/√2)/√(2π); P[max(Z1,Z1+Z2)>0] = 5/8.
    close(
        pv.price / (100. * v.sqrt()),
        (1. + std::f64::consts::FRAC_1_SQRT_2) / std::f64::consts::TAU.sqrt(),
        1e-11,
    );
    close(pv.delta, 0.625, 4e-12);
}

#[test]
fn recorded_lock_needs_only_relative_market_data_after_an_old_curve_origin() {
    // Both historical discount factors already underflow. They must not be
    // divided to obtain today's discount or the derivative w.r.t. quoted spot.
    let a = day(365);
    let t = day(730);
    let curve = |first, second| {
        EquityDiscountCurve::from_log_discounts(day(0), Act365Fixed, vec![(a, first), (t, second)])
            .unwrap()
    };
    let m = DatedEquityMarket {
        risk_free: curve(-1024., -1024.125),
        carry: curve(-800., -800.0625),
        variance: EquityVarianceCurve::new(day(0), Act365Fixed, vec![(a, 512.), (t, 512.125)])
            .unwrap(),
    };
    let o = DatedEquityOption {
        valuation: a,
        maturity: t,
        spot: 103.,
        strike: 100.,
        ..opt(&[], &[])
    };
    let pv = price(&m, &o, Locked(5.), Ex, &cfg(41, 40)).unwrap();
    let local = market(365, -0.125, -0.0625, 0.125);
    let fresh = price(
        &local,
        &DatedEquityOption {
            valuation: day(0),
            maturity: a,
            ..o
        },
        Locked(5.),
        Ex,
        &cfg(41, 40),
    )
    .unwrap();
    assert_eq!(pv, fresh);
    let sd = 0.125_f64.sqrt();
    let d1 = (103. * 0.0625_f64.exp() / 105.).ln() / sd + sd / 2.;
    close(pv.delta, (-0.0625_f64).exp() * ql_math::norm_cdf(d1), 3e-15);
}

fn tail_book(
    spot: f64,
    strike: f64,
    cash: &[(Date, f64)],
    v: &[(Date, f64)],
    dates: &[Date],
    nx: usize,
) -> Result<ql_pde::HhwFdValue, ql_pde::PdeError> {
    let mut m = market(365, 0., 0., 0.);
    m.variance = EquityVarianceCurve::new(day(0), Act365Fixed, v.to_vec()).unwrap();
    let o = DatedEquityOption {
        spot,
        strike,
        ..opt(dates, cash)
    };
    price(&m, &o, Available, Cum, &cfg(nx, 500))
}
#[test]
fn rare_early_late_switch_is_worth_more_than_either_single_right() {
    let v = [(day(91), 0.06), (day(273), 0.16), (day(365), 0.160001)];
    let times = [day(91), day(273)];
    for (strike, early, late, expect) in [
        (1.06e32, 0., 9.99e31, 13067.713370366622),
        (
            1.0068000000000004e32,
            1.9400000000000758e30,
            9.795999999999993e31,
            1982430781195.5625,
        ),
    ] {
        let d = [(day(177), early), (day(300), late)];
        let r = tail_book(1e32, strike, &d, &v, &times, 201).unwrap();
        close(r.price / expect, 1., 2e-10);
        let last = tail_book(1e32, strike, &d, &v, &times[1..], 201).unwrap();
        if early != 0. {
            assert!(r.price > 1.11 * last.price);
        }
    }
}
#[test]
fn three_remote_locks_use_conditional_cash_and_report_insufficient_resolution() {
    let spot = 1e32;
    let c = 0.999e32;
    let x = spot - c;
    let k = c + 5. * x;
    let e = 3. * x;
    let mid = 5.8 * x;
    let cash = [(day(177), e), (day(211), mid), (day(300), (c - e) - mid)];
    let v = [
        (day(91), 0.06),
        (day(182), 0.1),
        (day(273), 0.16),
        (day(365), 0.160001),
    ];
    let t = [day(91), day(182), day(273)];
    assert!(tail_book(spot, k, &cash, &v, &t, 51).is_err());
    let r = tail_book(spot, k, &cash, &v, &t, 801).unwrap();
    // Two nested conditional exercise premia (5,8,13.8×residual strikes).
    close(r.price / 1.04918802686366e18, 1., 0.001);
    close(r.delta / 2.1897218366633177e-10, 1., 0.001);
    close(r.gamma / 4.4340521363008864e-38, 1., 0.001);
}
#[test]
fn remote_cash_with_material_unlocked_terminal_option_retains_its_hedges() {
    let t = [day(91), day(273)];
    let v = [(day(91), 0.105), (day(273), 0.16), (day(365), 0.160001)];
    let r = tail_book(1e18, 8e18, &[], &v, &t, 801).unwrap();
    close(r.price / 20209038992.63343, 1., 0.002);
    close(r.delta / 2.9044742667732136e-7, 1., 0.002);
    close(r.gamma / 3.764947583847341e-24, 1., 0.002);
}

#[test]
fn continuous_dated_shout_converges_from_bermudan_and_respects_bounds_and_dividends() {
    use ql_pde::{ShoutWindow, price_windowed_equity_shout};

    let g = cfg(301, 240);

    // 1. Zero-rate/zero-carry ATM call & put: compare against European, exact fixed-strike
    //    lookback upper bound, and densifying Bermudan schedules.
    let m0 = market(365, 0., 0., 0.09); // sigma = 0.30, T = 1
    let s = 100.;
    let sd = 0.3;
    let d1 = 0.5 * sd;
    // Exact zero-drift fixed-strike ATM lookback bounds:
    // Call: E[(max S_t - S_0)+] = C_BS + S_0 * sd * (phi(d1) + d1 * Phi(d1))
    // Put:  E[(S_0 - min S_t)+] = P_BS + S_0 * sd * (phi(d1) - d1 * Phi(-d1)) (actually by symmetry <= S_0 * 2 * (1 - ...) check exact):
    // Exact put: P(min S_t <= y) = Phi(d2(S0,y)) + (S0/y) * Phi(d1(S0,y)) -> int_0^S0 = P_BS + S0*sd*(phi(-d1) + (-d1)*Phi(-d1))?
    // Check: for y = S0 * exp(-a), a >= 0, P(min X_t <= -a) = Phi((-a + s^2/2)/s) + e^a * Phi((-a - s^2/2)/s).
    // Integral_0^S0 P(min S_t <= y) dy = P_BS + S0 * int_0^inf Phi((-a - s^2/2)/s) da = P_BS + S0 * s * (phi(s/2) - (s/2)*Phi(-s/2)).
    let bs_atm = s * (2. * ql_math::norm_cdf(d1) - 1.);
    let lb_call = bs_atm + s * sd * (ql_math::norm_pdf(d1) + d1 * ql_math::norm_cdf(d1));
    let lb_put = bs_atm + s * sd * (ql_math::norm_pdf(d1) - d1 * ql_math::norm_cdf(-d1));

    for (is_call, lookback_ub) in [(true, lb_call), (false, lb_put)] {
        let base_am = DatedEquityOption {
            strike: 100.,
            is_call,
            exercise: EquityExercise::American { from: day(0) },
            ..opt(&[], &[])
        };
        let euro = price(
            &m0,
            &DatedEquityOption {
                exercise: EquityExercise::European,
                ..base_am
            },
            Available,
            Ex,
            &g,
        )
        .unwrap();
        let cont = price(&m0, &base_am, Available, Ex, &g).unwrap();
        let win = price_windowed_equity_shout(
            &m0,
            &base_am,
            Available,
            ShoutWindow {
                through: day(365),
                opening_side: Ex,
                closing_side: Ex,
            },
            &g,
        )
        .unwrap();
        assert_eq!(cont, win);
        assert!(cont.price > euro.price + 1.0);
        assert!(
            cont.price < lookback_ub,
            "shout {} >= lookback {lookback_ub}",
            cont.price
        );

        // Locked shout reduces identically to European.
        for lock in [0., 7.5] {
            let locked_am = price(&m0, &base_am, Locked(lock), Ex, &g).unwrap();
            let locked_eu = price(
                &m0,
                &DatedEquityOption {
                    exercise: EquityExercise::European,
                    ..base_am
                },
                Locked(lock),
                Ex,
                &g,
            )
            .unwrap();
            assert_eq!(locked_am, locked_eu);
        }

        // Densifying Bermudan schedules converge monotonically from below to continuous American shout.
        let mut prev = euro.price;
        let mut gap = f64::INFINITY;
        for n in [2, 4, 8, 16, 32, 64] {
            let dates: Vec<_> = (1..=n).map(|i| day((365 * i) / n)).collect();
            let b = price(
                &m0,
                &DatedEquityOption {
                    exercise: EquityExercise::Bermudan(&dates),
                    ..base_am
                },
                Available,
                Ex,
                &g,
            )
            .unwrap()
            .price;
            assert!(
                b >= prev - 1e-6 && b <= cont.price + 2e-3,
                "non-monotone or above continuous (is_call={is_call}, n={n}): prev={prev}, b={b}, cont={}",
                cont.price
            );
            prev = b;
            gap = (cont.price - b).abs();
        }
        assert!(
            gap < 0.25,
            "64-date Bermudan did not approach continuous shout: gap={gap}"
        );
    }

    // 2. Nonzero carry + discrete dividends: interior drop, boundary decision_side (Cum vs Ex),
    //    delayed start, and monotonic Bermudan convergence.
    let m = market(365, -0.05, -0.01, 0.09);
    let divs = [(day(90), 4.), (day(182), 10.), (day(270), 4.)];
    for is_call in [true, false] {
        let base = DatedEquityOption {
            strike: 95.,
            is_call,
            exercise: EquityExercise::American { from: day(90) },
            ..opt(&[], &divs)
        };
        let cum_am = price(&m, &base, Available, Cum, &g).unwrap();
        let ex_am = price(&m, &base, Available, Ex, &g).unwrap();
        let eu = price(
            &m,
            &DatedEquityOption {
                exercise: EquityExercise::European,
                ..base
            },
            Available,
            Cum,
            &g,
        )
        .unwrap();
        if is_call {
            // Opening Cum at day(90) captures the day(90) dividend before drop, dominating Ex.
            assert!(cum_am.price >= ex_am.price);
        } else {
            // For a put, opening Cum still admits Ex on day(90)+ since the window continues past day(90).
            close(cum_am.price, ex_am.price, 1e-3);
        }
        assert!(cum_am.price > eu.price);
        assert!(ex_am.price > eu.price);

        // Densifying Bermudan over [day(90), day(365)] converges from below to continuous American.
        let mut prev = eu.price;
        for n in [2, 6, 18, 45] {
            let mut dates: Vec<_> = (0..=n).map(|i| day(90 + ((365 - 90) * i) / n)).collect();
            dates.sort_unstable();
            dates.dedup();
            let b = price(
                &m,
                &DatedEquityOption {
                    exercise: EquityExercise::Bermudan(&dates),
                    ..base
                },
                Available,
                Cum,
                &g,
            )
            .unwrap()
            .price;
            assert!(
                b >= prev - 1e-5 && b <= cum_am.price + 5e-3,
                "div shout convergence (is_call={is_call}, n={n}): prev={prev}, b={b}, am={}",
                cum_am.price
            );
            prev = b;
        }
        assert!(
            (cum_am.price - prev).abs() < 0.35,
            "div Bermudan gap too large: cont={}, b={prev}",
            cum_am.price
        );
    }
}

#[test]
fn the_forward_gap_survives_a_lock_and_a_flat_variance_interval() {
    // All four forward levels round to 10^16. The gain at the middle date
    // is 0.04, versus 0.02 at maturity, each over 100 standard deviations.
    let g = cfg(81, 60);
    let dates = [day(90), day(180), day(270), day(360)];
    for is_call in [true, false] {
        let sign = if is_call { 1. } else { -1. };
        let rates = [-2e-18, -4e-18, -3e-18, -2e-18].map(|x| x * sign);
        for variance in [[2.5e-41, 5e-41, 7.5e-41, 1e-40], [1e-40; 4]] {
            let m = DatedEquityMarket {
                risk_free: EquityDiscountCurve::from_log_discounts(
                    day(0),
                    Act365Fixed,
                    dates.into_iter().zip(rates).collect(),
                )
                .unwrap(),
                carry: EquityDiscountCurve::from_log_discounts(
                    day(0),
                    Act365Fixed,
                    vec![(day(360), 0.)],
                )
                .unwrap(),
                variance: EquityVarianceCurve::new(
                    day(0),
                    Act365Fixed,
                    dates.into_iter().zip(variance).collect(),
                )
                .unwrap(),
            };
            let o = DatedEquityOption {
                spot: 1e16,
                strike: 1e16,
                maturity: day(360),
                is_call,
                ..opt(&dates[1..2], &[])
            };
            let terminal = price(&m, &o, Locked(0.), Ex, &g).unwrap();
            close(terminal.price, 0.02, 1e-15);
            let fixed = price(&m, &o, Available, Ex, &g).unwrap();
            close(fixed.price, 0.04, 1e-14);
            close(fixed.delta, sign, 1e-13);
            close(fixed.gamma, 0., 1e-15);
            if variance[0] == variance[3] {
                let several = DatedEquityOption {
                    exercise: EquityExercise::Bermudan(&dates),
                    ..o
                };
                assert_eq!(price(&m, &several, Available, Ex, &g).unwrap(), fixed);
            }
        }
    }
}

#[test]
fn two_date_shout_converges_to_the_gaussian_limit_through_sub_ulp_moves() {
    let g = cfg(801, 480);
    let dates = [day(90), day(180)];
    // Brownian increments at 1/4, 1/2, 1. Integrate the maximum of the
    // first lock and the conditional second claim, split at x=0.2482578794.
    // The first transition's Gaussian score gives delta and gamma.
    for is_call in [true, false] {
        for sd in [1e-10, 1e-20] {
            let m = market(360, 0., 0., sd * sd);
            let o = DatedEquityOption {
                strike: 100.,
                maturity: day(360),
                is_call,
                ..opt(&dates, &[])
            };
            let out = price(&m, &o, Available, Ex, &g).unwrap();
            close(out.price / (o.spot * sd), 0.4927926855615279, 8e-5);
            close(out.delta.abs(), 0.6559237836394458, 8e-5);
            close(out.gamma * o.spot * sd, 0.5342317358333665, 1.5e-4);
        }
    }
}

#[test]
fn single_shout_preserves_representable_cash_beyond_the_normal_density_range() {
    // At 41 standard deviations the Gaussian density rounds to zero.
    // 90-digit independent controls integrate only the unexercised side
    // of the reset. The exercised side is a vanilla and an asset binary.
    let mut m = market(360, 0., 0., 0.04);
    let dates = [day(270)];
    m.variance = EquityVarianceCurve::new(
        day(0),
        Act365Fixed,
        vec![(dates[0], 0.0399999999), (day(360), 0.04)],
    )
    .unwrap();
    let g = cfg(81, 60);
    for (is_call, strike, expected) in [
        (true, 3.6409503073323587e283, 2.69079859544825e-88),
        (false, 2.7465356997214206e276, 7.390344944041572e-92),
    ] {
        let o = DatedEquityOption {
            spot: 1e280,
            strike,
            is_call,
            maturity: day(360),
            ..opt(&dates, &[])
        };
        let early = price(&m, &o, Available, Ex, &g).unwrap();
        let plain = price(&m, &o, Locked(0.), Ex, &g).unwrap();
        assert!(early.price > plain.price);
        close(early.price / expected, 1., 2e-10);
    }
}

#[test]
fn deep_itm_bermudan_keeps_the_common_affine_cash_out_of_curvature() {
    let m = market(360, 0., 0., 0.01);
    let dates = [day(90), day(180)];
    let o = DatedEquityOption {
        spot: 1.,
        strike: 1.5,
        is_call: false,
        maturity: day(360),
        ..opt(&dates, &[])
    };
    let g = cfg(201, 180);
    let early = price(&m, &o, Available, Ex, &g).unwrap();
    let opening = price(
        &m,
        &DatedEquityOption {
            exercise: EquityExercise::Bermudan(&dates[..1]),
            ..o
        },
        Available,
        Ex,
        &g,
    )
    .unwrap();
    // The full continuation is convex and must be worth at least the
    // opening lock. Here moving the boundary costs less than one ulp.
    close(early.price, opening.price, 1e-12);
    close(early.delta, opening.delta, 1e-11);
    assert!(early.gamma >= 0. && early.gamma < 1e-9);
}

#[test]
fn positive_carry_keeps_the_cum_terminal_claim_in_the_dated_mesh() {
    // Maturity dominates every available lock by many standard deviations.
    // Cum settlement cancels the last reserve, leaving only the earlier 5.
    let m = market(360, -0.10, 0., 1e-20);
    let dates = [day(90), day(180)];
    let cash = [(day(180), 5.), (day(360), 10.)];
    let o = DatedEquityOption {
        maturity: day(360),
        strike: 75.,
        maturity_cash: Cum,
        ..opt(&dates, &cash)
    };
    let expected = 100. - 5. * (-0.05_f64).exp() - 75. * (-0.10_f64).exp();
    for nx in [200, 201] {
        let v = price(&m, &o, Available, Ex, &cfg(nx, 180)).unwrap();
        close(v.price, expected, 4e-14);
        close(v.delta, 1., 3e-15);
        assert_eq!(v.gamma, 0.);
    }
}

#[test]
fn tiny_post_variance_gives_the_conditional_curvature_and_kink_mass() {
    // No dividend or carry. At the single right, gamma is terminal
    // vanilla gamma times the conditional inactive probability, plus
    // the jump in lock slope weighted by the density at the strike.
    let mut m = market(360, 0., 0., 0.04);
    let dates = [day(270)];
    let v = 0.04_f64;
    let pre = v.next_down();
    let post = (v - pre).sqrt();
    m.variance =
        EquityVarianceCurve::new(day(0), Act365Fixed, vec![(dates[0], pre), (day(360), v)])
            .unwrap();
    let g = cfg(81, 60);
    for (spot, strike) in [(1., 1.), (1e-200, 3.640950307332358e-197)] {
        let o = DatedEquityOption {
            spot,
            strike,
            maturity: day(360),
            ..opt(&dates, &[])
        };
        let single = price(&m, &o, Available, Ex, &g).unwrap();
        let plain = price(&m, &o, Locked(0.), Ex, &g).unwrap();
        let s = pre.sqrt();
        let k = (strike / spot).ln();
        let conditional = ql_math::norm_cdf(k * post / (s * v.sqrt()));
        let z = k / s + s * 0.5;
        let jump = ql_math::norm_cdf(0.5 * post) * ((strike / spot) / s);
        let density_per_spot = (-0.5 * z * z - spot.ln()).exp() / std::f64::consts::TAU.sqrt();
        let expected = plain.gamma * conditional + jump * density_per_spot;
        close(single.gamma / expected, 1., 1e-10);
    }
}

#[test]
fn single_shout_preserves_tail_risk_across_the_early_variance_split() {
    // At very small spot and strike, the first two outputs underflow,
    // but terminal gamma and the conditional inactive probability remain
    // representable. Independent conditional normal decomposition.
    let m = market(360, 0., 0., 0.04);
    let dates = [day(90)];
    let o = DatedEquityOption {
        spot: 1e-240,
        strike: 2.7465356997214205e-244,
        is_call: false,
        maturity: day(360),
        ..opt(&dates, &[])
    };
    let g = cfg(81, 60);
    let out = price(&m, &o, Available, Ex, &g).unwrap();
    let plain = price(&m, &o, Locked(0.), Ex, &g).unwrap();
    // The omitted first exercise has more than 80-sigma moneyness.
    assert!(plain.gamma > 0.);
    close(out.gamma / plain.gamma, 1., 1e-10);
}

#[test]
fn changing_cash_units_preserves_values_and_inverse_gamma_units() {
    let dates = [day(90), day(180)];
    let g = cfg(81, 60);
    for (variance, exercise) in [
        (0.04, EquityExercise::Bermudan(&dates[..1])),
        (0.04, EquityExercise::Bermudan(&dates)),
        (0.04, EquityExercise::American { from: day(0) }),
        (100., EquityExercise::Bermudan(&dates[..1])),
    ] {
        let m = market(360, 0., 0., variance);
        let quote = |spot| {
            price(
                &m,
                &DatedEquityOption {
                    spot,
                    strike: spot,
                    maturity: day(360),
                    exercise,
                    ..opt(&[], &[])
                },
                Available,
                Ex,
                &g,
            )
            .unwrap()
        };
        let base = quote(1.);
        let high = if variance > 1. { 1e307 } else { 1e308 };
        for s in [1e-300, high] {
            let got = quote(s);
            close(got.price / s, base.price, 1e-13);
            close(got.delta, base.delta, 1e-12);
            close(got.gamma * s, base.gamma, 1e-10);
        }
    }
}

#[test]
fn active_cash_free_reset_at_today_has_zero_gamma() {
    // At a strict in-the-money opening, the lock plus its proportional
    // Black claim is affine in spot. This also holds with nonzero carry.
    let dates = [day(0)];
    let g = cfg(81, 60);
    for spot in [1., 1e-200] {
        for is_call in [true, false] {
            let o = DatedEquityOption {
                spot,
                strike: spot * if is_call { 0.75 } else { 1.25 },
                is_call,
                ..opt(&dates, &[])
            };
            for (r, v) in [(-0.05, 0.04), (-1e-18, 1e-36)] {
                let v = price(&market(365, r, 0., v), &o, Available, Ex, &g).unwrap();
                assert_eq!(v.gamma, 0.);
            }
        }
    }
}

#[test]
fn wide_distribution_preserves_the_two_date_put_and_call_bounds() {
    // Independent split-normal quadrature under cash (put) and share
    // (call) measures. The put never pays above K. The stopped stock
    // and terminal stock each have mean S, bounding the call by 2S.
    let m = market(360, 0., 0., 50.);
    let dates = [day(90), day(180)];
    let g = cfg(401, 360);
    for (is_call, p, d, gamma) in [
        (
            true,
            198.15964057301974,
            1.988939678797552,
            4.482115714375664e-5,
        ),
        (
            false,
            99.97483077098286,
            -0.0001529618662858631,
            6.923638892431966e-7,
        ),
    ] {
        let o = DatedEquityOption {
            is_call,
            maturity: day(360),
            strike: 100.,
            ..opt(&dates, &[])
        };
        let out = price(&m, &o, Available, Ex, &g).unwrap();
        close(out.price, p, 0.003);
        close(out.delta, d, 2e-5);
        close(out.gamma, gamma, 2e-7);
        let one = DatedEquityOption {
            exercise: EquityExercise::Bermudan(&dates[..1]),
            ..o
        };
        let limit = market(360, 0., 0., 1000.);
        let v = price(&limit, &one, Available, Ex, &g).unwrap();
        close(v.price, if is_call { 200. } else { 100. }, 1e-10);
        close(v.delta, if is_call { 2. } else { 0. }, 1e-12);
    }
}

#[test]
fn a_zero_cash_bracket_still_has_to_bound_the_spot_risk() {
    let mut m = market(360, 0., 0., 0.04);
    let dates = [day(90), day(180)];
    let g = cfg(201, 180);
    for (is_call, strike) in [
        (true, 1.484131591025766e-238),
        (false, 2.7465356997214205e-244),
    ] {
        let o = DatedEquityOption {
            spot: 1e-240,
            strike,
            is_call,
            maturity: day(360),
            ..opt(&dates, &[])
        };
        let plain = price(&m, &o, Locked(0.), Ex, &g).unwrap();
        let v = price(&m, &o, Available, Ex, &g).unwrap();
        // Both early strikes are much farther out than the terminal one.
        // At this currency scale only delta and gamma can be material.
        assert_eq!(v.price, 0.);
        if plain.delta != 0. {
            close(v.delta / plain.delta, 1., 1e-9);
        }
        assert!(plain.gamma > 0.);
        close(v.gamma / plain.gamma, 1., 1e-9);
    }
    // When almost all the variance has elapsed the earlier lock can
    // contribute material gamma. A zero width in cash cannot certify it.
    m.variance = EquityVarianceCurve::new(
        day(0),
        Act365Fixed,
        vec![(dates[0], 0.0398), (dates[1], 0.0399), (day(360), 0.04)],
    )
    .unwrap();
    let o = DatedEquityOption {
        spot: 1e-240,
        strike: 3.6409503073323585e-237,
        maturity: day(360),
        ..opt(&dates, &[])
    };
    assert!(matches!(
        price(&m, &o, Available, Ex, &g),
        Err(ql_pde::PdeError::SolverFailed(_))
    ));
}
