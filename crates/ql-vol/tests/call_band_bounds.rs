use ql_ad::{ScaledJetCoeff as Coeff, TransportError, sum_products};
use ql_vol::{CallQuote, CallQuoteSlice, repair_call_quotes};

fn atm(expiry: f64, forward: f64, bid: f64, ask: f64) -> CallQuoteSlice {
    CallQuoteSlice {
        expiry,
        forward,
        quotes: vec![CallQuote {
            strike: forward,
            bid: forward * bid,
            ask: forward * ask,
        }],
    }
}

fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 2e-10, "{a} vs {b}");
}

#[test]
fn forward_call_ranges_over_original_bands_and_hedges_every_path() {
    let first = atm(1., 100., 0.05, 0.10);
    let last = atm(2., 120., 0.12, 0.20);
    let grid = [0., 1., 2.];
    let call = |s: f64, t: f64| (t - 1.2 * s).max(0.);
    let r = first.payoff_bounds(&last, &grid, call).unwrap();
    // Endpoints are absorbing. Only 1 -> 2 pays, with mass C2/F2 - C1/F1.
    close(r.lower.value, 2.4);
    close(r.upper.value, 18.);
    let fit = repair_call_quotes(&[first, last], 2.).unwrap();
    let fixed = fit.slices[0].payoff_bounds(&fit.slices[1], call).unwrap();
    close(fixed.lower.value, 12.);
    close(fixed.upper.value, 12.);
    for (opt, sign, early, late) in [(&r.upper, 1., 0.05, 0.20), (&r.lower, -1., 0.10, 0.12)] {
        let w = &opt.coupling;
        close(w[2].iter().sum(), early);
        close(w.iter().map(|row| row[2]).sum(), late);
        close(w[1][2] * 120., opt.value);
        close(w.iter().flatten().sum(), 1.);
        close(
            opt.cash + opt.earlier_calls[0] * early * 100. + opt.later_calls[0] * late * 120.,
            opt.value,
        );
        assert!(opt.earlier_calls[0] < 0. && opt.later_calls[0] > 0.);
        for (i, &x) in grid.iter().enumerate() {
            let mut drift = 0.;
            for (j, &y) in grid.iter().enumerate() {
                assert!(w[i][j] >= 0.);
                drift += w[i][j] * (y - x);
                let hedge = opt.cash
                    + opt.initial_delta * (x - 1.)
                    + opt.delta[i] * (y - x)
                    + opt.earlier_calls[0] * 100. * (x - 1.).max(0.)
                    + opt.later_calls[0] * 120. * (y - 1.).max(0.);
                assert!(sign * (hedge - call(x * 100., y * 120.)) >= -1e-10);
            }
            close(drift, 0.);
        }
    }
}

#[test]
fn adding_cash_preserves_call_band_extrema_and_hedges() {
    let first = atm(1., 1., 0.0625, 0.125);
    let last = atm(2., 1., 0.1875, 0.25);
    let grid = [0., 0.5, 1., 1.5, 2.];
    // Zero is absorbing. Its first-date probability is at most the ATM put ask.
    // The maximum is realized on 0,1,2. A first law on 1/2,1,3/2 attains zero.
    for cash in [1e11, -1e11, 1e14, -1e14] {
        let claim = |x, y| cash + f64::from(x == 0. && y == 0.);
        let r = first.payoff_bounds(&last, &grid, claim).unwrap();
        for (opt, value, sign) in [(r.lower, 0., -1.), (r.upper, 0.125, 1.)] {
            close(opt.value - cash, value);
            close(opt.coupling[0][0], value);
            for (i, &x) in grid.iter().enumerate() {
                for &y in &grid {
                    let hedge = opt.cash
                        + opt.initial_delta * (x - 1.)
                        + opt.delta[i] * (y - x)
                        + opt.earlier_calls[0] * (x - 1.).max(0.)
                        + opt.later_calls[0] * (y - 1.).max(0.);
                    assert!(sign * (hedge - claim(x, y)) >= 0.);
                }
            }
        }
    }
}

#[test]
fn primal_payoff_probes_leave_the_callers_tape_untouched() {
    use ql_ad::{Real, TapeScope};
    let first = atm(1., 1., 0.0625, 0.125);
    let last = atm(2., 1., 0.1875, 0.25);
    let fit = repair_call_quotes(&[first.clone(), last.clone()], 2.).unwrap();
    let _guard = TapeScope::guard_with_capacity(128);
    let x = TapeScope::with_active(|t| t.input(1.));
    let size = || TapeScope::with_active(|t| t.ops.len());
    let before = size();
    for c in [1., f64::NAN] {
        let payoff = |s: f64, t: f64| (x * (s + t)).val() * c;
        let bounds = first.payoff_bounds(&last, &[0., 1., 2.], payoff);
        assert_eq!(bounds.is_ok(), c.is_finite());
        assert_eq!(size(), before);
        let fixed = fit.slices[0].payoff_bounds(&fit.slices[1], payoff);
        assert_eq!(fixed.is_ok(), c.is_finite());
        assert_eq!(size(), before);
    }
    assert_eq!(TapeScope::gradient_from(x * x).gradient(x), 2.);
}

#[test]
fn exact_strips_match_fixed_law_and_enlarging_grid_can_widen_bounds() {
    let first = atm(1., 1., 0.125, 0.125);
    let last = atm(2., 1., 0.25, 0.25);
    let payoff = |x: f64, y: f64| (y - x).abs() - 0.5;
    let coarse = first.payoff_bounds(&last, &[0., 1., 2.], payoff).unwrap();
    close(coarse.lower.value, -0.25);
    close(coarse.upper.value, -0.25);
    let fine = first
        .payoff_bounds(&last, &[0., 0.5, 1., 1.5, 2.], payoff)
        .unwrap();
    assert!(fine.upper.value > coarse.upper.value + 0.01);
    assert!(fine.lower.value <= coarse.lower.value + 1e-10);
}

fn exact_strip(expiry: f64, grid: &[f64], price: impl Fn(f64) -> f64) -> CallQuoteSlice {
    CallQuoteSlice {
        expiry,
        forward: 1.,
        quotes: grid[1..grid.len() - 1]
            .iter()
            .map(|&strike| {
                let bid = price(strike);
                CallQuote {
                    strike,
                    bid,
                    ask: bid,
                }
            })
            .collect(),
    }
}

#[test]
fn two_step_binomial_prices_survive_empty_rows_on_the_common_grid() {
    // At the first expiry only u and 1/u have mass. At the second
    // expiry only u², 1 and 1/u² do. Use the same grid at both dates.
    for vol in [0.04_f64, 0.15, 0.3] {
        let u = (vol / 2_f64.sqrt()).exp();
        let p = 1. / (u + 1.);
        let d = 1. - p;
        let grid = [1. / (u * u), 1. / u, 1., u, u * u];
        let quotes = |expiry, mass: [f64; 5]| {
            exact_strip(expiry, &grid, |k| {
                grid.iter()
                    .zip(mass)
                    .map(|(x, w)| w * (x - k).max(0.))
                    .sum()
            })
        };
        let first = quotes(1., [0., d, 0., p, 0.]);
        let last = quotes(2., [d * d, 0., 2. * d * p, 0., p * p]);
        let b = first
            .payoff_bounds(&last, &grid, |x, y| (y - x).max(0.))
            .unwrap();
        let model = p * (u - 1.);
        assert!(b.lower.value <= model + 1e-12 && model <= b.upper.value + 1e-12);
    }
}

#[test]
fn exact_zero_ask_preserves_a_rare_terminal_move() {
    // Independent increments of ±1/8 or zero. The first date cannot
    // exceed 1.125, but a second up move has probability 2^(-58).
    let grid: Vec<_> = (12..=20).map(|i| i as f64 / 16.).collect();
    let p = 2_f64.powi(-50);
    let q = 2_f64.powi(-8);
    let strip = |t, outer, inner| {
        exact_strip(t, &grid, |k| {
            (1. - k).max(0.)
                + outer * (0.25 - (1. - k).abs()).max(0.)
                + inner * (0.125 - (1. - k).abs()).max(0.)
        })
    };
    let first = strip(1., 0., p);
    let last = strip(2., p * q, p * (1. - 2. * q) + (1. - 2. * p) * q);
    let b = first
        .payoff_bounds(&last, &grid, |x, y| f64::from(x > 1. && y > 1.125))
        .unwrap();
    // A terminal call spread caps the digital at p*q. The tree attains it.
    assert!((b.upper.value / (p * q) - 1.).abs() < 1e-9);
    assert!(b.upper.coupling[7..].iter().flatten().all(|&w| w == 0.));
}

#[test]
fn large_offsetting_positions_cannot_mask_an_incorrect_hedge_cost() {
    let grid: Vec<_> = (0..=8).map(f64::from).collect();
    let c = |k: f64| (8. - k) * 2_f64.powi(-50) + (4. - k).max(0.) * 2_f64.powi(-98);
    let first = exact_strip(1., &grid, c);
    let last = exact_strip(2., &grid, c);
    // The butterfly C(3) - 2 C(4) + C(5) fixes the digital mass exactly.
    let scale = 2_f64.powi(98);
    assert_eq!((c(3.) - 2. * c(4.) + c(5.)) * scale, 1.);
    let b = first
        .payoff_bounds(&last, &grid, |_, y| if y == 4. { scale } else { 0. })
        .unwrap();
    for opt in [b.lower, b.upper] {
        close(opt.value, 1.);
        close(opt.coupling[4][4] * scale, 1.);
    }
}

#[test]
fn exact_strips_preserve_one_ulp_of_time_value_and_calendar_order() {
    let k = 0.5 - 2_f64.powi(-51);
    let grid = [0., k, 0.5, 1.5];
    let premium = |x| if x == k { 1. - k } else { 0.5_f64.next_up() };
    let first = exact_strip(1., &grid, premium);
    let last = exact_strip(2., &grid, premium);
    let b = first
        .payoff_bounds(&last, &grid, |x, _| f64::from(x == k))
        .unwrap();
    // One ulp at the second strike over a gap of four ulps.
    close(b.lower.value, 0.25);
    close(b.upper.value, 0.25);

    // The exact ratios 1/3 and f64(1/3)/1 round to the same value.
    let mut a = atm(1., 3., 1. / 3., 1. / 3.);
    let b = atm(2., 1., 1. / 3., 1. / 3.);
    assert_eq!(
        a.payoff_bounds(&b, &[0., 1., 2.], |_, _| 1.),
        Err(TransportError::Infeasible)
    );
    let c = 0.5_f64.next_down();
    a.quotes.push(CallQuote {
        strike: 4.5,
        bid: c,
        ask: c,
    });
    let later = CallQuoteSlice {
        expiry: 2.,
        ..a.clone()
    };
    let bounds = a
        .payoff_bounds(&later, &[0., 1., 1.5, 2.], |x, _| {
            if x == 4.5 { 2_f64.powi(52) } else { 0. }
        })
        .unwrap();
    close(bounds.lower.value, 1. / 3.);
    close(bounds.upper.value, 1. / 3.);
}

#[test]
fn calendar_comparison_allows_rounding_of_the_contract_strike() {
    let grid = [0., 0.7, 1., 2.];
    for tail in [0., 0.25] {
        let strip = |t, f| {
            let mut s = atm(t, f, tail, tail);
            let strike = f * grid[1];
            // Same law on 0, 1 and 2 at both dates. In contract units
            // 0.7 * 10 rounds to 7, so the normalized strikes differ.
            let bid = (1. - 2. * tail) * (f - strike) + tail * (2. * f - strike);
            s.quotes.insert(
                0,
                CallQuote {
                    strike,
                    bid,
                    ask: bid,
                },
            );
            s
        };
        let first = strip(1., 1.);
        let last = strip(2., 10.);
        let b = first.payoff_bounds(&last, &grid, |_, _| 1.).unwrap();
        close(b.lower.value, 1.);
        close(b.upper.value, 1.);
    }
}

#[test]
fn a_digital_at_an_unreachable_strike_costs_exactly_zero() {
    let first = atm(1., 100., 0.125, 0.125);
    let last = atm(2., 100., 0.125, 0.125);
    let b = first
        .payoff_bounds(&last, &[0.75, 1., 1.25], |_, y| f64::from(y == 100.))
        .unwrap();
    assert_eq!((b.lower.value, b.upper.value), (0., 0.));
}

#[test]
fn signed_endpoint_hedge_covers_the_rare_event_at_its_own_scale() {
    let grid = [0., 1., 1.1875, 1.3125, 1.4375, 1.625, 1.875, 2.];
    let (tail, atom) = (2_f64.powi(-50), 2_f64.powi(-93));
    let t = grid[2];
    let first = exact_strip(1., &grid, |k| tail * (2. - k) + atom * (t - k).max(0.));
    let last = exact_strip(2., &grid, |k| (2. - k) / 2.);
    let claim = |x, y| y - x + f64::from(x == t && y == 2.);
    let b = first.payoff_bounds(&last, &grid, claim).unwrap();
    // The only nonzero mean contribution is X=t followed by Y=2.
    let value = atom * t / 2.;
    for opt in [b.lower, b.upper] {
        close(opt.value / value, 1.);
        close(opt.coupling[2][grid.len() - 1] / value, 1.);
        let mut weighted_error = 0.;
        for (i, &x) in grid.iter().enumerate() {
            for (j, &y) in grid
                .iter()
                .enumerate()
                .filter(|(j, _)| opt.coupling[i][*j] > 0.)
            {
                let mut terms = vec![
                    (Coeff::from_f64(opt.cash), [1.]),
                    (Coeff::from_f64(opt.initial_delta), [x - 1.]),
                    (Coeff::from_f64(opt.delta[i]), [y - x]),
                    (Coeff::from_f64(-claim(x, y)), [1.]),
                ];
                for (z, row) in [(x, &opt.earlier_calls), (y, &opt.later_calls)] {
                    for (&h, &k) in row.iter().zip(&grid[1..]) {
                        terms.push((Coeff::from_f64(h), [(z - k).max(0.)]));
                    }
                }
                weighted_error += opt.coupling[i][j] * sum_products(&terms).abs();
            }
        }
        assert!(
            weighted_error < 1e-10 * value,
            "{weighted_error} vs {value}"
        );
    }
}

#[test]
fn deterministic_first_level_prices_the_quoted_forward_call() {
    let grid = [0.30000000000000004, 0.60659, 1., 1.39702, 1.7];
    let first = exact_strip(1., &grid, |k| (1. - k).max(0.));
    let last = exact_strip(2., &grid, |k| {
        if k < 1. {
            0.4649523823128572
        } else if k == 1. {
            0.23022379999999998
        } else {
            0.07473040654571429
        }
    });
    let b = first
        .payoff_bounds(&last, &grid, |x, y| (y - x).max(0.))
        .unwrap();
    for opt in [b.lower, b.upper] {
        close(opt.value, last.quotes[1].bid);
        assert_eq!(opt.later_calls, [0., 1., 0.]);
    }
    let edge = [1., 1.25, 2.];
    let first = exact_strip(1., &edge, |_| 0.);
    let last = exact_strip(2., &edge, |_| 0.);
    let b = first.payoff_bounds(&last, &edge, |x, y| x + y).unwrap();
    close(b.lower.value, 2.);
    close(b.upper.value, 2.);
}

#[test]
fn irregular_strikes_and_scaled_payoffs() {
    let mut first = atm(1., 1., 0., 0.);
    first.quotes.push(CallQuote {
        strike: 1.75,
        bid: 0.,
        ask: 0.,
    });
    let last = CallQuoteSlice {
        expiry: 2.,
        forward: 1.,
        quotes: vec![CallQuote {
            strike: 1.5,
            bid: 0.025,
            ask: 0.15,
        }],
    };
    for a in [1e-100, 1., 1e100] {
        let b = first
            .payoff_bounds(&last, &[0., 1., 2.], |_, y| if y > 1.5 { a } else { 0. })
            .unwrap();
        close(b.upper.value / a, 0.3);
        close(b.lower.value / a, 0.05);
    }
}

#[test]
fn small_premiums_survive_hedge_roundoff() {
    let first = atm(1., 1., 0., 0.);
    let grid: Vec<_> = (0..=12).map(|i| i as f64 / 6.).collect();
    for price in [0., 1e-12] {
        let last = atm(2., 1., price, price);
        let r = first
            .payoff_bounds(&last, &grid, |x, y| (y - x).abs())
            .unwrap();
        // The first law is a point at one, so the straddle costs twice the later ATM call.
        for b in [r.lower, r.upper] {
            assert!((b.value - 2. * price).abs() <= 1e-9 * price);
        }
    }
}

#[test]
fn rejects_malformed_infeasible_and_nonfinite_data() {
    use TransportError::*;
    let a = atm(1., 1., 0.10, 0.15);
    let b = atm(2., 1., 0.01, 0.05);
    let grid = [0., 1., 2.];
    let zero = |_, _| 0.;
    assert_eq!(a.payoff_bounds(&b, &grid, zero), Err(Infeasible));
    let c = 0.5_f64.next_up();
    assert_eq!(
        atm(1., 1., c, c).payoff_bounds(&atm(2., 1., c, c), &grid, zero),
        Err(Infeasible)
    );
    let b = atm(2., 1., 0.15, 0.20);
    assert_eq!(a.payoff_bounds(&b, &[1.], zero), Err(Infeasible));
    for g in [&[][..], &[-1., 1., 2.], &[0., 1., 1.], &[0., f64::NAN]] {
        assert!(matches!(a.payoff_bounds(&b, g, zero), Err(InvalidInput(_))));
    }
    assert!(matches!(
        b.payoff_bounds(&a, &grid, zero),
        Err(InvalidInput(_))
    ));
    assert!(matches!(
        a.payoff_bounds(&b, &grid, |_, _| f64::NAN),
        Err(InvalidInput(_))
    ));
    let mut bad = a;
    bad.quotes[0].strike = 0.;
    assert!(matches!(
        bad.payoff_bounds(&b, &grid, zero),
        Err(InvalidInput(_))
    ));
}
