mod common;
use common::near;
use ql_ad::{Dual2, Real};
use ql_fx::{FxDoubleBarrierError, FxExitSide as Wall, FxFirstExit as Claim};
fn spec<T: Real>(s: T, v: T, r: T) -> Claim<T> {
    Claim {
        spot: s,
        lower: T::from_f64(0.92),
        upper: T::from_f64(1.34),
        time: 1.,
        volatility: v,
        domestic_df: (-r).exp(),
        foreign_df: T::from_f64((-0.009f64).exp()),
        previous_hit: None,
    }
}
#[test]
fn two_exit_resolvent_prices_hit_and_expiry_differently_and_reports_true_risk() {
    let a = spec(1.11, 0.16, 0.047).price().unwrap();
    for (x, p, hit, end) in [
        (
            a.lower,
            0.19826391554799862,
            0.19297536535973172,
            0.189_161_103_221_267_1,
        ),
        (
            a.upper,
            0.285376683989255,
            0.277751512170464,
            0.272274297760278,
        ),
    ] {
        near(x.probability, p, 3e-14);
        near(x.at_hit, hit, 3e-14);
        near(x.at_expiry, end, 3e-14);
    }
    near(
        a.lower.probability + a.upper.probability + a.survival_probability,
        1.,
        4e-16,
    );
    let anti = Claim {
        foreign_df: 0.12f64.exp(),
        ..spec(1.11, 0.16, -0.12)
    }
    .price()
    .unwrap();
    near(anti.lower.at_hit, 0.2823649210352357, 1e-14);
    assert!(anti.lower.probability < anti.lower.at_hit && anti.lower.at_hit < anti.lower.at_expiry);
    type D = Dual2<3>;
    let ad = spec(
        D::variable(1.11, 0),
        D::variable(0.16, 1),
        D::variable(0.047, 2),
    )
    .price()
    .unwrap();
    // A signed domestic cash book, one part paid at expiry and the other at touch.
    let value = |v: [f64; 3]| {
        let a = spec(v[0], v[1], v[2]).price().unwrap();
        2.3 * a.lower.at_hit - 0.7 * a.upper.at_expiry
    };
    let seed = [1.11, 0.16, 0.047];
    let ad = ad.lower.at_hit * 2.3 - ad.upper.at_expiry * 0.7;
    for i in 0..3 {
        let h = 1e-4;
        let bump = |n: f64| {
            let mut x = seed;
            x[i] += n * h;
            value(x)
        };
        let (up, down, far_up, far_down) = (bump(1.), bump(-1.), bump(2.), bump(-2.));
        near(
            ad.d1[i],
            (8. * (up - down) - (far_up - far_down)) / (12. * h),
            1e-9,
        );
        near(
            ad.d2[i][i],
            (16. * (up + down - 2. * value(seed)) - (far_up + far_down - 2. * value(seed)))
                / (12. * h * h),
            1e-6,
        );
    }
}
#[test]
fn history_payment_instant_and_deterministic_first_crossing() {
    let mut q = spec(1.1, 0., 0.22);
    q.foreign_df = 1.;
    let x = q.price().unwrap();
    near(x.upper.probability, 1., 0.);
    near(x.upper.at_hit, 1.1 / 1.34, 3e-15);
    near(x.upper.at_expiry, (-0.22f64).exp(), 2e-16);
    assert_eq!(x.survival_probability, 0.);
    q.volatility = 1e-8; // narrow but strictly stochastic first passage; never snap sigma to zero
    near(q.price().unwrap().upper.at_hit, 1.1 / 1.34, 2e-14);
    q.spot = q.upper;
    let x = q.price().unwrap();
    assert_eq!(x.upper.at_hit, 1.);
    q.previous_hit = Some(Wall::Lower);
    let x = q.price().unwrap();
    assert_eq!(x.lower.probability, 1.);
    assert_eq!(x.lower.at_hit, 0.);
    assert_eq!(x.lower.at_expiry, q.domestic_df);
    assert_eq!(x.upper.at_hit, 0.);
    q.previous_hit = None;
    q.time = 0.;
    q.domestic_df = 1.;
    q.foreign_df = 1.;
    q.spot = 1.1;
    assert_eq!(q.price().unwrap().survival_probability, 1.);
    q.spot = q.lower;
    assert_eq!(q.price().unwrap().lower.at_hit, 1.);
    q.foreign_df = 0.99;
    assert_eq!(q.price(), Err(FxDoubleBarrierError::InvalidTerms));
    // Inclusive deterministic hit exactly at expiry; before that horizon the path survives.
    let mut q = Claim {
        lower: 0.5,
        upper: 2.,
        spot: 1.,
        volatility: 0.,
        domestic_df: 0.5,
        foreign_df: 1.,
        time: 1.,
        previous_hit: None,
    };
    assert_eq!(q.price().unwrap().upper.at_hit, 0.5);
    q.domestic_df = 0.51;
    assert_eq!(q.price().unwrap().survival_probability, 1.);
}
#[test]
fn wide_corridor_tails_and_near_wall_complements() {
    // Independent 220-digit integrated signed images. In this regime a
    // finite-precision Laplace inversion gives a spurious ~1e-120 lower mass.
    let t = 28. / 365.;
    let q = Claim {
        lower: 0.35,
        upper: 2.4,
        spot: 1.11,
        time: t,
        volatility: 0.16,
        domestic_df: (-0.047f64 * t).exp(),
        foreign_df: (-0.009f64 * t).exp(),
        previous_hit: None,
    };
    let a = q.price().unwrap();
    near(a.lower.probability / 4.936229280101258e-150, 1., 3e-12);
    near(a.lower.at_hit / 4.91851575720728e-150, 1., 3e-12);
    near(a.upper.probability / 1.743902444274037e-67, 1., 3e-12);
    assert_eq!(a.survival_probability, 1.);
    let close = Claim {
        spot: 0.92f64.next_up(),
        ..spec(1.11, 0.16, 0.047)
    }
    .price()
    .unwrap();
    assert!(close.upper.probability > 0. && close.survival_probability > 0.);
    let lab = Claim {
        lower: 0.95,
        upper: 1. / 0.95,
        spot: 1.,
        time: 1.,
        volatility: 0.16,
        domestic_df: 1.,
        foreign_df: (0.16f64.powi(2) * 0.5).exp(),
        previous_hit: None,
    };
    let sym = lab.price().unwrap();
    near(sym.lower.probability, sym.upper.probability, 2e-15);
    assert!(sym.survival_probability > 0.);
    // Equal currency carry is not zero drift in log spot.
    let no_carry = Claim {
        foreign_df: 1.,
        ..lab
    }
    .price()
    .unwrap();
    assert!(no_carry.lower.probability > no_carry.upper.probability);
}

#[test]
fn fx_first_exit_rolls_back_tape_on_err() {
    use ql_ad::{TapeScope, TapeVar};

    let guard = TapeScope::guard();
    let (s, other, v) = TapeScope::with_active(|t| (t.input(1.), t.input(1.), t.input(0.)));
    let before = TapeScope::with_active(|t| t.len());
    let claim = Claim {
        spot: s,
        lower: TapeVar::from_f64(0.9),
        upper: TapeVar::from_f64(1.1),
        time: 1.0,
        domestic_df: TapeVar::from_f64(0.98),
        foreign_df: TapeVar::from_f64(0.99),
        volatility: v,
        previous_hit: None,
    };
    assert!(claim.price().is_err());
    assert!(matches!(
        Claim {
            lower: other,
            ..claim
        }
        .price(),
        Err(FxDoubleBarrierError::Numerical)
    ));
    let lower = Claim { lower: s, ..claim }.price().unwrap().lower;
    let upper = Claim { upper: s, ..claim }.price().unwrap().upper;
    for wall in [lower, upper] {
        assert_eq!(
            (
                wall.probability.val(),
                wall.at_hit.val(),
                wall.at_expiry.val()
            ),
            (1., 1., 0.98)
        );
    }
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    drop(guard.stop());
}

#[test]
fn deterministic_expiry_touches_use_the_quoted_forward_and_include_both_walls() {
    for s in [1.2, 1e200, 1e-200] {
        for dd in [0.98, 1.02] {
            let f = ql_fx::fx_forward_rate(s, dd, 1.);
            let up = f > s;
            let mut q = Claim {
                spot: s,
                lower: if up { 0.5 * s } else { f },
                upper: if up { f } else { 2. * s },
                domestic_df: dd,
                foreign_df: 1.,
                time: 1.,
                volatility: 0.,
                previous_hit: None,
            };
            let out = q.price().unwrap();
            let hit = if up { out.upper } else { out.lower };
            assert_eq!((hit.probability, hit.at_expiry, hit.at_hit), (1., dd, dd));
            if up {
                q.upper = f.next_up();
            } else {
                q.lower = f.next_down();
            }
            assert_eq!(q.price().unwrap().survival_probability, 1.);
        }
    }
}
