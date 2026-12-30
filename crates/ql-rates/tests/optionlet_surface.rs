mod common;

use common::d;
use ql_rates::{CapTermVolSurface, OptionletSurfaceError, StrippedOptionletSurface};
use ql_time::{BitsetCalendar, BusinessDayConvention::ModifiedFollowing, Date, DayCounter, Period};

fn reference() -> Date {
    d(2024, 2, 28)
}
fn dates() -> Vec<Date> {
    vec![
        d(2024, 8, 28),
        d(2025, 2, 28),
        d(2026, 2, 27),
        d(2028, 2, 28),
    ]
}
fn surfaces(bump: f64) -> (CapTermVolSurface, StrippedOptionletSurface) {
    let strikes = vec![-0.012, 0.007, 0.031, 0.064];
    let quotes = vec![
        vec![0.213, 0.174, 0.191, 0.231],
        vec![0.191, 0.179, 0.207, 0.252],
        vec![0.234, 0.194 + bump, 0.185, 0.206],
        vec![0.217, 0.201, 0.182, 0.220],
    ];
    let term = CapTermVolSurface::from_tenors(
        reference(),
        DayCounter::Act365Fixed,
        &BitsetCalendar::target(),
        ModifiedFollowing,
        &[
            Period::Months(6),
            Period::Years(1),
            Period::Years(2),
            Period::Years(4),
        ],
        strikes.clone(),
        quotes.clone(),
    )
    .unwrap();
    let stripped = StrippedOptionletSurface::new(
        reference(),
        DayCounter::Act365Fixed,
        dates(),
        strikes,
        quotes,
    )
    .unwrap();
    (term, stripped)
}
fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 2e-13, "{a} vs {b}");
}

#[test]
fn dated_smiles_match_quantlib_term_and_optionlet_volatility_calls() {
    // QuantLib deb55dc, queries before/after knots, on both strike wings and
    // after bumping a single 2Y quote. Columns: t, K, base term/strip, bumped term/strip.
    #[rustfmt::skip]
    let expected: [[f64; 6]; 10] = [
        [0.0, 0.015, 0.1620815066184304, 0.17109420289855073, 0.1620834983784145, 0.17109420289855073],
        [0.18, 0.026, 0.17298820900219702, 0.17879377264492755, 0.1729987118511809, 0.17879377264492755],
        [0.88, 0.018, 0.1854156747611657, 0.18938840579710145, 0.18539062054861943, 0.18938840579710145],
        [1.6, 0.018, 0.18829717876432706, 0.19066048534798535, 0.188693927790082, 0.19098489010989012],
        [3.2, 0.055, 0.18537379087760075, 0.2058832234796667, 0.18522789721896574, 0.2058832234796667],
        [4.2, 0.073, 0.2439205147619304, 0.23219922895162293, 0.24388130128839736, 0.23219922895162293],
        [3.5, -0.026, 0.259587849911479, 0.23749611203110374, 0.25909171411865717, 0.2373111455108359],
        [5.1, 0.02, 0.19469716034386012, 0.19157580939352487, 0.19408625355640086, 0.1913246979024168],
        [1.7, 0.09, 0.24764524046204844, 0.2420716783216783, 0.247788336444624, 0.2420716783216783],
        [2.0, -0.1, -0.22171524878516194, 0.4192631578947369, -0.18280644719731673, 0.4146315789473685],
    ];
    for (j, bump) in [0., 0.001].into_iter().enumerate() {
        let (term, stripped) = surfaces(bump);
        assert_eq!(term.dates(), dates());
        close(
            term.volatility(dates()[2], 0.007, false).unwrap(),
            0.194 + bump,
        );
        close(
            stripped.volatility(dates()[2], 0.007, false).unwrap(),
            0.194 + bump,
        );
        for row in expected {
            let (t, k) = (row[0], row[1]);
            let c = row[2 + 2 * j];
            if c < 0. {
                // Natural spline wings can produce negative vols: never clamp to zero.
                assert_eq!(
                    term.volatility_at_time(t, k, true),
                    Err(OptionletSurfaceError::InvalidVolatility)
                );
            } else {
                close(term.volatility_at_time(t, k, true).unwrap(), c);
            }
            close(
                stripped.volatility_at_time(t, k, true).unwrap(),
                row[3 + 2 * j],
            );
        }
    }
}

#[test]
fn finite_nonnegative_time_starts_at_reference_not_first_grid_row() {
    let (term, linear) = surfaces(0.);
    for (t, k, allow, ok) in [
        (0., 0.02, false, true),
        (4.2, 0.02, false, false),
        (1., -0.02, false, false),
        (1., -0.02, true, true),
        (-0.1, 0.02, true, false),
        (f64::NAN, 0., true, false),
        (1., f64::INFINITY, true, false),
    ] {
        assert_eq!(term.volatility_at_time(t, k, allow).is_ok(), ok);
        assert_eq!(linear.volatility_at_time(t, k, allow).is_ok(), ok);
    }
    assert!(linear.volatility(d(2024, 2, 27), 0., true).is_err());
}

#[test]
fn two_node_term_smile_is_linear_across_the_full_finite_strike_range() {
    let term = CapTermVolSurface::new(
        reference(),
        DayCounter::Act365Fixed,
        dates()[..2].to_vec(),
        vec![-f64::MAX, f64::MAX],
        vec![vec![0.1, 0.3]; 2],
    )
    .unwrap();
    for (strike, expected) in [(-f64::MAX, 0.1), (0., 0.2), (f64::MAX, 0.3)] {
        close(
            term.volatility(dates()[0], strike, false).unwrap(),
            expected,
        );
    }
}

#[test]
fn exact_term_expiry_does_not_extrapolate_unrelated_smiles() {
    let term = CapTermVolSurface::new(
        reference(),
        DayCounter::Act365Fixed,
        dates()[..2].to_vec(),
        vec![-1., 0., 1.],
        vec![vec![0., 1., 2.], vec![1e20, 1., 1e20]],
    )
    .unwrap();
    assert_eq!(term.volatility(dates()[0], 1e100, true), Ok(1e100));
    assert_eq!(
        term.volatility(dates()[1], 1e100, true),
        Err(OptionletSurfaceError::InvalidVolatility)
    );
}

#[test]
fn rectangular_independent_axes_and_finite_quotes_are_required() {
    use OptionletSurfaceError::{InvalidGrid, InvalidVolatility};
    let d1 = d(2025, 1, 2);
    let d2 = d(2026, 1, 2);
    let build = |ds, ks, rs| {
        StrippedOptionletSurface::new(reference(), DayCounter::Act365Fixed, ds, ks, rs).map(|_| ())
    };
    let rows = || vec![vec![0., 0.1], vec![0., 0.2]];
    for (ds, ks, q, err) in [
        (vec![d1], vec![0., 0.1], rows(), InvalidGrid),
        (vec![d1, d1], vec![0., 0.1], rows(), InvalidGrid),
        (vec![d1, d2], vec![0.1, 0.1], rows(), InvalidGrid),
        (
            vec![d1, d2],
            vec![0., 0.1],
            vec![vec![0., 0.1], vec![0.]],
            InvalidGrid,
        ),
        (vec![d1, d2], vec![0., f64::INFINITY], rows(), InvalidGrid),
        (
            vec![d1, d2],
            vec![0., 0.1],
            vec![vec![0., -0.1], vec![0., 0.]],
            InvalidVolatility,
        ),
    ] {
        assert_eq!(build(ds, ks, q), Err(err));
    }
    // Distinct calendar dates need not correspond to distinct quote-clock times.
    assert!(
        CapTermVolSurface::new(
            d(2024, 2, 27),
            DayCounter::Act365NoLeap,
            vec![d(2024, 2, 28), d(2024, 2, 29)],
            vec![-0.02, 0.03],
            rows()
        )
        .is_err()
    );
}
