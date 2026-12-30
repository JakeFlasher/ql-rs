use ql_instruments::{DatedEquityIndex, EquityDiscountCurve, EquityVarianceCurve};
use ql_mc::{
    CorrelationRootKind as Root, DatedLognormalPath, EquityCovariance, EquityPathAsset,
    EquityPathError,
};
use ql_time::{BitsetCalendar, Date, DayCounter};
use std::sync::Arc;
fn factor(
    m: Vec<Vec<f64>>,
    kind: Root,
    integrated: bool,
) -> Result<Vec<Vec<f64>>, EquityPathError> {
    let a = Date::from_ymd(2025, 1, 2).unwrap();
    let b = a.add_days(365);
    let calendar = Arc::new(BitsetCalendar::null_calendar());
    let d = EquityDiscountCurve::new(a, DayCounter::Act365Fixed, vec![(b, 1.)]).unwrap();
    let ids = (0..m.len())
        .map(|i| DatedEquityIndex::price_index(format!("a{i}"), calendar.clone()).unwrap())
        .collect::<Vec<_>>();
    let vs = (0..m.len())
        .map(|i| {
            EquityVarianceCurve::new(
                a,
                DayCounter::Act365Fixed,
                vec![(b, if integrated { m[i][i] } else { 1. })],
            )
            .unwrap()
        })
        .collect::<Vec<_>>();
    let assets = ids
        .iter()
        .zip(&vs)
        .map(|(index, variance)| EquityPathAsset {
            index,
            quote_unit: "USD",
            spot: 1.,
            carry: &d,
            variance,
        })
        .collect::<Vec<_>>();
    let cs = [(b, m)];
    let law = if integrated {
        EquityCovariance::Integrated(&cs)
    } else {
        EquityCovariance::CommonClock(&cs)
    };
    Ok(
        DatedLognormalPath::new(a, &[b], &d, &assets, law, kind)?.cells()[0]
            .loadings()
            .to_vec(),
    )
}
fn normsq(x: impl Iterator<Item = f64>) -> f64 {
    x.fold(0., |s, z| z.mul_add(z, s))
}
fn close(x: f64, y: f64, relative: f64) {
    assert!((x - y).abs() <= relative * y.abs(), "{x:.17e} vs {y:.17e}");
}

#[test]
fn identical_and_sign_reversed_rows_are_really_the_same_driver() {
    for s in [-1., 1.] {
        for k in [Root::Spectral, Root::Cholesky] {
            let r = 0.33;
            let m = vec![vec![1., s, r], vec![s, 1., s * r], vec![r, s * r, 1.]];
            let x = factor(m.clone(), k, false).unwrap();
            for j in 0..3 {
                assert_eq!(x[0][j], s * x[1][j]);
            }
            let mut bad = m;
            bad[1][2] = (s * r).next_up();
            bad[2][1] = bad[1][2];
            assert!(matches!(
                factor(bad, k, false),
                Err(EquityPathError::Covariance)
            ));
        }
    }
}

#[test]
fn a_positive_contrast_one_ulp_from_perfect_is_not_an_exact_tie() {
    let r = 1_f64.next_down();
    for s in [-1., 1.] {
        for k in [Root::Spectral, Root::Cholesky] {
            let a = factor(vec![vec![1., s * r], vec![s * r, 1.]], k, false).unwrap();
            close(
                normsq((0..2).map(|i| a[0][i] - s * a[1][i])),
                2. * (1. - r),
                5e-14,
            );
        }
    }
    let a = factor(
        vec![vec![1., 1.], vec![1., 1_f64.next_up()]],
        Root::Spectral,
        true,
    )
    .unwrap();
    // sqrt(next_up(1)) rounds to one. The raw covariance is nevertheless PD.
    close(
        normsq((0..2).map(|i| a[0][i] - a[1][i])),
        f64::EPSILON,
        5e-14,
    );
    assert!(matches!(
        factor(
            vec![vec![1., 1.], vec![1., 1_f64.next_down()]],
            Root::Spectral,
            true
        ),
        Err(EquityPathError::Covariance)
    ));
}

#[test]
fn conditional_volatility_is_rounded_after_taking_the_square_root() {
    // For r = 1 - k/2^53 the second loading is sqrt(k (2^54 - k))/2^53.
    // These binary64 results use the integer radicand before rounding.
    for (k, bits) in [(13., 0x3e6c_d82b_4461_59f0), (22., 0x3e72_c2fc_5954_56a4)] {
        let r = 1. - k * (0.5 * f64::EPSILON);
        for r in [-r, r] {
            let a = factor(vec![vec![1., r], vec![r, 1.]], Root::Cholesky, false).unwrap();
            assert_eq!(a[1][1].to_bits(), bits);
        }
    }
}

#[test]
fn exact_schur_signs_catch_nonpairwise_singular_positive_and_indefinite_directions() {
    for scale in [[1., 1., 1.], [2f64.powi(-500), 1., 2f64.powi(500)]] {
        for r in [-0.5_f64, (-0.5_f64).next_up(), (-0.5_f64).next_down()] {
            let m = [[1., 0.5, r], [0.5, 1., 0.5], [r, 0.5, 1.]];
            let c = (0..3)
                .map(|i| (0..3).map(|j| (m[i][j] * scale[i]) * scale[j]).collect())
                .collect();
            let a = factor(c, Root::Spectral, true);
            if r < -0.5 {
                assert!(matches!(a, Err(EquityPathError::Covariance)));
                continue;
            }
            let a = a.unwrap();
            let contrast = normsq(
                (0..3).map(|j| a[0][j] / scale[0] - a[1][j] / scale[1] + a[2][j] / scale[2]),
            );
            if r == -0.5 {
                assert!(contrast < 1e-30);
                assert!((0..3).any(|j| a.iter().all(|row| row[j] == 0.)));
            } else {
                close(contrast, r.mul_add(2., 1.), 5e-14);
            }
        }
    }
}

#[test]
fn a_subnormal_schur_variance_can_still_have_a_representable_volatility() {
    let smallest = f64::from_bits(1);
    let sd = smallest.sqrt();
    let k = sd.next_down();
    let b = factor(vec![vec![smallest, k], vec![k, 1.]], Root::Spectral, true).unwrap();
    let spread = normsq((0..2).map(|j| b[0][j] / sd - b[1][j]));
    close(spread, 2. * (1. - k / sd), 5e-14);
    let z = factor(
        vec![vec![0., 0., 0.], vec![0., 1., 0.4], vec![0., 0.4, 1.]],
        Root::Cholesky,
        true,
    )
    .unwrap();
    assert_eq!(z[0], vec![0.; 3]);
    assert!(matches!(
        factor(
            vec![vec![0., f64::from_bits(1)], vec![f64::from_bits(1), 1.]],
            Root::Spectral,
            true
        ),
        Err(EquityPathError::Covariance)
    ));
}

#[test]
fn small_nonzero_covariance_survives_extreme_marginal_scale_or_reports_failure() {
    use ql_ad::ScaledJetCoeff as Wide;
    for (a, b, k) in [
        (1e300, 1e-300, 1e-200),
        (1e-300, 1e300, -1e-200),
        (1., 1., 1e-19),
        (1e300, 1e300, 1e250),
        (f64::MAX, 1., 1e-200),
        (1e308, f64::from_bits(1), f64::from_bits(1)),
    ] {
        for kind in [Root::Spectral, Root::Cholesky] {
            let x = factor(vec![vec![a, k], vec![k, b]], kind, true).unwrap();
            let g = x[0]
                .iter()
                .zip(&x[1])
                .fold(Wide::ZERO, |s, (&u, &v)| s + Wide::from_f64(u) * v)
                .to_f64();
            if k.is_subnormal() {
                assert_eq!(g, k);
            } else {
                close(g, k, 3e-14);
            }
        }
    }
    let v = 1e300;
    let k = f64::from_bits(1);
    // In this square basis even a minimum positive cross-loading times the
    // marginal SD dwarfs the requested covariance. Never return a wrong zero.
    assert!(matches!(
        factor(vec![vec![v, k], vec![k, v]], Root::Spectral, true),
        Err(EquityPathError::Numerical)
    ));
}
