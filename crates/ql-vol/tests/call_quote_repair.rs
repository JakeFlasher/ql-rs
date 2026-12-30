use ql_vol::{
    CallQuote, CallQuoteRepair, CallQuoteRepairError, CallQuoteSlice, RepairedCallSlice,
    repair_call_quotes,
};

fn row(expiry: f64, forward: f64, bands: &[(f64, f64, f64)]) -> CallQuoteSlice {
    let quotes = bands
        .iter()
        .map(|&(k, b, a)| CallQuote {
            strike: forward * k,
            bid: forward * b,
            ask: forward * a,
        })
        .collect();
    CallQuoteSlice {
        expiry,
        forward,
        quotes,
    }
}

fn value(s: &RepairedCallSlice, x: f64) -> f64 {
    s.normalized_strikes
        .iter()
        .zip(&s.probabilities)
        .map(|(&k, &p)| p * (k - x).max(0.0))
        .sum()
}

fn check_fit(data: &[CallQuoteSlice], cap: f64, fit: &CallQuoteRepair) {
    let tol = 2e-14;
    assert_eq!(fit.slices.len(), data.len());
    for (s, raw) in fit.slices.iter().zip(data) {
        assert_eq!((s.expiry, s.forward), (raw.expiry, raw.forward));
        assert_eq!(s.normalized_strikes.len(), s.probabilities.len());
        assert!(s.normalized_strikes.windows(2).all(|p| p[0] < p[1]));
        assert!(s.normalized_strikes.iter().all(|x| (0.0..=cap).contains(x)));
        assert!(s.probabilities.iter().all(|&p| p > 0.0));
        assert!((s.probabilities.iter().sum::<f64>() - 1.0).abs() <= tol);
        assert!((value(s, 0.0) - 1.0).abs() <= tol);
        assert_eq!(s.call_prices.len(), raw.quotes.len());
        for (q, &c) in raw.quotes.iter().zip(&s.call_prices) {
            assert!((value(s, q.strike / s.forward) - c / s.forward).abs() <= tol);
            assert!((q.bid - c).max(c - q.ask) / s.forward <= fit.normalized_widening + tol);
        }
    }
    for p in fit.slices.windows(2) {
        for &x in p[0]
            .normalized_strikes
            .iter()
            .chain(&p[1].normalized_strikes)
        {
            assert!(value(&p[0], x) <= value(&p[1], x) + tol);
        }
    }
}

#[test]
fn feasible_quotes_include_point_masses_and_zero_price_tails() {
    let data = [
        row(
            1.0,
            100.0,
            &[
                (0.05, 0.95, 0.95),
                (0.1, 0.9, 0.9),
                (0.3, 0.7, 0.7),
                (0.7, 0.3, 0.3),
                (0.9, 0.1, 0.1),
                (1.0, 0.0, 0.0),
            ],
        ),
        row(
            2.0,
            80.0,
            &[(0.5, 0.5, 0.5), (1.0, 0.2, 0.25), (1.5, 0.0, 0.0)],
        ),
    ];
    let fit = repair_call_quotes(&data, 2.0).unwrap();
    check_fit(&data, 2.0, &fit);
    assert_eq!(fit.normalized_widening, 0.0);
    assert_eq!(fit.slices[0].normalized_strikes, [1.0]);
    assert_eq!(fit.slices[1].normalized_strikes, [0.5, 1.5]);
    assert_eq!(fit.slices[1].probabilities, [0.5, 0.5]);
    assert_eq!(fit.slices[1].call_prices, [40.0, 20.0, 0.0]);
}

#[test]
fn tightly_spaced_strikes_recover_the_original_law() {
    let h = 2.0_f64.powi(-38);
    let data = [row(
        1.0,
        1.0,
        &[
            (1.0 - h, h, h),
            (1.0, h / 4.0, h / 4.0),
            (1.0 + h, 0.0, 0.0),
        ],
    )];
    let fit = repair_call_quotes(&data, 2.0).unwrap();
    check_fit(&data, 2.0, &fit);
    assert_eq!(fit.normalized_widening, 0.0);
    assert_eq!(fit.slices[0].normalized_strikes, [1.0 - h, 1.0, 1.0 + h]);
    assert_eq!(fit.slices[0].probabilities, [0.25, 0.5, 0.25]);
}

#[test]
fn calendar_widening_survives_equal_rounded_normalized_premiums() {
    let c = 1. / 3.;
    let data = [
        row(1., 3., &[(1., c, c)]),
        row(2., 2., &[(1., 0., 0.4)]),
        row(3., 1., &[(1., c, c)]),
    ];
    let fit = repair_call_quotes(&data, 2.).unwrap();
    check_fit(&data, 2., &fit);
    // The first premium is exactly 1. Half of the gap between 1/3 and
    // its rounded value must be absorbed by each side of the calendar.
    let width = (-3_f64).mul_add(c, 1.) / 6.;
    assert!(width > 0.);
    assert!((fit.normalized_widening / width - 1.).abs() < 1e-14);
    let mut same = [data[0].clone(), data[0].clone()];
    same[1].expiry = 2.;
    same[1].quotes[0].bid = 1_f64.next_down();
    same[1].quotes[0].ask = 1_f64.next_down();
    let fit = repair_call_quotes(&same, 2.).unwrap();
    assert!((fit.normalized_widening / ((1. - 1_f64.next_down()) / 6.) - 1.).abs() < 1e-14);
}

#[test]
fn exact_repair_prices_the_original_butterfly_in_contract_units() {
    for ticks in [1, 2, 4, 5] {
        let premium = f64::from_bits(0.5_f64.to_bits() - ticks);
        let data = [1., 2.].map(|expiry| CallQuoteSlice {
            expiry,
            forward: 3.,
            quotes: [(3., 1.), (4.5, premium)]
                .map(|(strike, bid)| CallQuote {
                    strike,
                    bid,
                    ask: bid,
                })
                .to_vec(),
        });
        let fit = repair_call_quotes(&data, 2.).unwrap();
        assert_eq!(fit.normalized_widening, 0.);
        // The middle atom is (C(3) - 2 C(4.5) + C(6)) / 1.5.
        // Dividing the two premiums separately by three loses this difference.
        let scale = 2_f64.powi(52);
        let expected = scale * (1. - 2. * premium) / 1.5;
        let price = fit.slices[0]
            .payoff_bounds(&fit.slices[1], |x, _| if x == 4.5 { scale } else { 0. })
            .unwrap();
        for bound in [price.lower, price.upper] {
            assert!((bound.value - expected).abs() < 1e-14);
        }
    }

    // Extra later knots can bind even when all earlier quotes are exact.
    let data = [
        row(1., 1., &[(1., 0.25, 0.25)]),
        row(2., 1., &[(0.5, 0.5, 0.5), (1.5, 0., 0.)]),
    ];
    let fit = repair_call_quotes(&data, 2.).unwrap();
    check_fit(&data, 2., &fit);
    assert_eq!(fit.slices[0].normalized_strikes, [0.5, 1.5]);
}

#[test]
fn matching_rounded_call_spreads_preserve_the_interior_atom() {
    for t in [1e-20, 1e-240, f64::from_bits(1)] {
        let data = [row(
            1.0,
            1.0,
            &[
                (1.0, 0.375, 0.375),
                (2.0, 0.25, 0.25),
                (4.0, 2.0 * t, 2.0 * t),
            ],
        )];
        let fit = repair_call_quotes(&data, 5.0).unwrap();
        let s = &fit.slices[0];
        assert_eq!(fit.normalized_widening, 0.0);
        assert_eq!(s.normalized_strikes, [0.0, 1.0, 2.0, 4.0, 5.0]);
        assert_eq!(s.probabilities[2], t);
        assert_eq!(value(s, 4.0), 2.0 * t);
    }
}

#[test]
fn butterfly_calendar_and_support_constraints_bind_at_known_widths() {
    let wings = [(0.8, 0.25, 0.25), (1.2, 0.05, 0.05)];
    let atm = (1.0, 0.2, 0.2);
    for data in [
        vec![row(1.0, 100.0, &[wings[0], atm, wings[1]])],
        vec![row(1.0, 100.0, &[atm]), row(2.0, 125.0, &wings)],
    ] {
        let fit = repair_call_quotes(&data, 3.0).unwrap();
        check_fit(&data, 3.0, &fit);
        // 0.2 - e <= ((0.25 + e) + (0.05 + e)) / 2.
        assert!((fit.normalized_widening - 0.025).abs() < 1e-15);
    }
    let data = [row(1.0, 1.0, &[(1.0, 0.6, 0.6)])];
    let fit = repair_call_quotes(&data, 2.0).unwrap();
    check_fit(&data, 2.0, &fit);
    assert!((fit.normalized_widening - 0.1).abs() < 1e-15);
    assert_eq!(fit.slices[0].normalized_strikes, [0.0, 2.0]);
}

#[test]
fn tiny_calendar_spread_and_atoms_survive_forward_rescaling() {
    let tiny = 1e-240;
    for scale in [1.0, 1e60, 1e-50] {
        let data = [
            row(1.0, scale, &[(1.0, 2.0 * tiny, 2.0 * tiny)]),
            row(2.0, scale, &[(1.0, 0.0, 0.0)]),
        ];
        let fit = repair_call_quotes(&data, 2.0).unwrap();
        assert!((fit.normalized_widening / tiny - 1.0).abs() < 1e-14);
        for s in &fit.slices {
            assert!((value(s, 1.0) / tiny - 1.0).abs() < 1e-14);
            assert!((s.call_prices[0] / (tiny * scale) - 1.0).abs() < 1e-14);
            assert_eq!(s.normalized_strikes, [0.0, 1.0, 2.0]);
            assert!((s.probabilities[0] / tiny - 1.0).abs() < 1e-14);
        }
    }
}

// Independently eliminate all call prices by enumerating every possible upper chord.
// Quotes have widening coefficient one, the fixed support anchors have coefficient zero.
fn chord_bound(rows: &[CallQuoteSlice], cap: f64) -> f64 {
    let mut bound = 0.0_f64;
    for (i, row) in rows.iter().enumerate() {
        let mut points = vec![(0.0, 1.0, 0.0), (cap, 0.0, 0.0)];
        for later in &rows[i..] {
            for q in &later.quotes {
                points.push((q.strike / later.forward, q.ask / later.forward, 1.0));
            }
        }
        for q in &row.quotes {
            let k = q.strike / row.forward;
            bound = bound.max(1.0 - k - q.ask / row.forward);
            for &(x, a, u) in &points {
                for &(y, b, v) in &points {
                    if x <= k && k <= y && x < y {
                        let t = (k - x) / (y - x);
                        let gap = q.bid / row.forward - ((1.0 - t) * a + t * b);
                        bound = bound.max(gap / (1.0 + (1.0 - t) * u + t * v));
                    }
                }
            }
        }
    }
    bound
}

#[test]
fn irregular_grids_agree_with_exhaustive_chord_bounds() {
    for case in 0..64 {
        let data: Vec<_> = (0..4)
            .map(|i| {
                let bands: Vec<_> = (0..5)
                    .map(|j| {
                        let k = 0.35 + 0.3 * j as f64 + 0.04 * (i % 3) as f64;
                        let b = ((17 * case + 31 * i + 37 * j) % 103) as f64 / 128.0;
                        (k, b, b + (case % 4) as f64 / 128.0)
                    })
                    .collect();
                row(0.5 + i as f64, 80.0 + 13.0 * i as f64, &bands)
            })
            .collect();
        let fit = repair_call_quotes(&data, 2.5).unwrap();
        check_fit(&data, 2.5, &fit);
        assert!((fit.normalized_widening - chord_bound(&data, 2.5)).abs() < 1e-14);
    }
}

#[test]
fn rejects_malformed_or_unrepresentable_markets() {
    let valid = row(1.0, 1.0, &[(1.0, 0.1, 0.2)]);
    for invalid in [
        row(1.0, 1.0, &[]),
        row(1.0, 1.0, &[(1.0, 0.2, 0.1)]),
        row(1.0, 1.0, &[(1.0, -0.01, 0.2)]),
        row(1.0, 1.0, &[(1.0, 0.0, f64::NAN)]),
        row(1.0, 0.0, &[(1.0, 0.0, 0.2)]),
        row(1.0, 1.0, &[(2.0, 0.0, 0.1)]),
        row(1.0, 1.0, &[(1.0, 0.0, 0.2); 2]),
    ] {
        assert!(matches!(
            repair_call_quotes(&[invalid], 2.0),
            Err(CallQuoteRepairError::InvalidInput(_))
        ));
    }
    assert!(repair_call_quotes(&[valid.clone(), valid.clone()], 2.0).is_err());
    assert!(repair_call_quotes(std::slice::from_ref(&valid), f64::INFINITY).is_err());
    let underflow = row(1.0, 1.0, &[(1.0, 1e-15, 1e-15)]);
    assert!(matches!(
        repair_call_quotes(&[underflow], 1e308),
        Err(CallQuoteRepairError::Numerical(_))
    ));
    let mut bad = valid;
    bad.forward = f64::from_bits(1);
    assert!(matches!(
        repair_call_quotes(&[bad], 2.0),
        Err(CallQuoteRepairError::Numerical(_))
    ));
}

#[test]
fn fitted_laws_price_actual_spot_levels_under_deterministic_carry() {
    let data = [
        row(1., 100., &[(1., 0.05, 0.10)]),
        row(2., 120., &[(1., 0.12, 0.20)]),
    ];
    let fit = repair_call_quotes(&data, 2.).unwrap();
    let (a, b) = (&fit.slices[0], &fit.slices[1]);
    // The endpoints are absorbing. Only 1 -> 2 pays, with mass 0.2 - 0.1.
    let r = a.payoff_bounds(b, |s, t| (t - 1.2 * s).max(0.)).unwrap();
    for x in [r.lower, r.upper] {
        assert!((x.value - 12.).abs() < 1e-12);
        assert!((x.coupling[1][2] - 0.10).abs() < 1e-12);
    }
    assert!(b.payoff_bounds(a, |_, _| 0.).is_err());
    assert!(a.payoff_bounds(b, |_, _| f64::NAN).is_err());
    let mut broken = b.clone();
    broken.forward = 0.;
    assert!(a.payoff_bounds(&broken, |_, _| 1.).is_err());
}

#[test]
fn exact_intrinsic_near_atm_is_a_point_mass_in_any_units() {
    for f in [0.03_f64, 1.3, 100.] {
        for k in [f - 0.001, f.next_down()] {
            let quotes = [k, f]
                .map(|strike| CallQuote {
                    strike,
                    bid: f - strike,
                    ask: f - strike,
                })
                .to_vec();
            let row = CallQuoteSlice {
                expiry: 1.,
                forward: f,
                quotes,
            };
            let fit = repair_call_quotes(&[row], 2.).unwrap();
            assert_eq!(fit.normalized_widening, 0.);
            let s = &fit.slices[0];
            assert_eq!(s.call_prices, [f - k, 0.]);
            assert_eq!(s.normalized_strikes, [1.]);
            assert_eq!(s.probabilities, [1.]);
        }
    }
}

#[test]
fn one_ulp_of_call_time_value_survives_an_adjacent_intrinsic_knot() {
    let k = 0.5 - 2_f64.powi(-51);
    let p = 0.5_f64.next_up();
    let data = [row(1., 1., &[(k, 1. - k, 1. - k), (0.5, p, p)])];
    let fit = repair_call_quotes(&data, 1.5).unwrap();
    let s = &fit.slices[0];
    assert_eq!(fit.normalized_widening, 0.);
    assert_eq!(s.normalized_strikes[0], k);
    assert_eq!(s.probabilities[0], 0.25);
}

#[test]
fn an_adjacent_bid_and_ask_stay_ordered_next_to_the_forward() {
    let f = 1.3_f64;
    let strike = f.next_down();
    let bid = 1.5 * (f - strike);
    let slice = CallQuoteSlice {
        expiry: 1.,
        forward: f,
        quotes: vec![CallQuote {
            strike,
            bid,
            ask: bid.next_up(),
        }],
    };
    let fit = repair_call_quotes(&[slice], 2.).unwrap();
    assert_eq!(fit.normalized_widening, 0.);
    assert_eq!(fit.slices[0].call_prices, [bid.next_up()]);
}
