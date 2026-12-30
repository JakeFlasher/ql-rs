use ql_ad::Dual;
use ql_curves::{
    DiscountCurve, SingleCurveHelper, YieldTermStructure, bootstrap_piecewise_curve_helpers,
};
use ql_time::Date;
use std::any::Any;

struct Cash {
    t: f64,
    q: f64,
    residual: fn(f64, f64) -> f64,
}
impl SingleCurveHelper for Cash {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn pillar_time(&self, _: Date) -> f64 {
        self.t
    }
    fn quote_value(&self) -> f64 {
        self.q
    }
    fn residual_curve(&self, c: &DiscountCurve) -> f64 {
        (self.residual)(c.discount_factor(self.t), self.q)
    }
}
fn linear(d: f64, q: f64) -> f64 {
    d - q
}
fn solve(q: f64, f: fn(f64, f64) -> f64) -> Result<f64, ql_curves::BootstrapError> {
    let h = Cash {
        t: 20.,
        q,
        residual: f,
    };
    Ok(bootstrap_piecewise_curve_helpers(Date::EPOCH, &[&h])?.discounts[0])
}
#[test]
fn log_brackets_resolve_exact_discount_quotes_in_curve_units() {
    for ticks in [1, 2, 17, 1000, 49_999, 50_000, 65_536] {
        let quote = f64::from_bits(ticks);
        assert_eq!(solve(quote, linear).unwrap(), quote);
        assert_eq!(solve(quote, |d, q| q - d).unwrap(), quote);
    }
    for e in [-980, -450, -60, -1, 0, 40, 440, 960] {
        for m in [1.01, 1.375, 1.75, 1.993] {
            let quote = 2_f64.powi(e) * m;
            assert_eq!(solve(quote, linear).unwrap(), quote);
            assert_eq!(solve(quote, |d, q| (q - d) / q).unwrap(), quote);
        }
    }
}

#[test]
fn all_discount_trials_restore_the_caller_tape() {
    use ql_ad::TapeScope;
    let guard = TapeScope::guard_with_hessian();
    let x = TapeScope::with_active(|t| t.input(1.));
    let length = || TapeScope::with_active(|t| t.len());
    let before = length();
    for quote in [0.83, -1.] {
        let row = solve(quote, |d, q| {
            let _trial = TapeScope::with_active(|t| t.input(d));
            d - q
        });
        assert_eq!(row.is_ok(), quote > 0.);
        assert_eq!(length(), before);
    }
    let y = x * x;
    assert_eq!(guard.stop().unwrap().gradient_from(y).gradient(x), 2.);
}

#[test]
fn identifies_discount_factors_outside_seed_interval_without_an_absolute_slope_floor() {
    for q in [1e-300, 1e-8, 1e-6, 0.95, 1., 2., 3., 1e90] {
        let df = solve(q, linear).unwrap();
        assert!((df / q - 1.).abs() < 4e-13, "df={df}, expected={q}");
    }
    // C++ FlatForward, t=40, continuous rates -5%, 40%, 300%.
    for (rate, quote) in [
        (-0.05, 7.3890560989306495),
        (0.4, 1.1253517471925912e-7),
        (3.0, 7.667_648_073_722e-53),
    ] {
        let df = solve(quote, linear).unwrap();
        assert!((-df.ln() / 40. - rate).abs() < 1e-13);
    }
    let df = solve(9.5e-251, |d, q| 1e-250 * d - q).unwrap();
    assert!((df - 0.95).abs() < 1e-14);
    // A nonfinite endpoint is not a reason to discard valid interior support.
    assert!(
        (solve(3., |d, q| if d < 0.8 || d > 3.1 { f64::NAN } else { d - q }).unwrap() - 3.).abs()
            < 1e-13
    );
}
#[test]
fn does_not_calibrate_an_absent_or_flat_observable_or_jump() {
    for residual in [|_: f64, q: f64| -q, |d: f64, q: f64| d * d - q] {
        // No positive discount solves d²=0, although the square can underflow.
        assert!(solve(0., residual).is_err());
    }
    assert!(solve(0., |d, _| if d < 0.81721 { -1. } else { 1. }).is_err());
    assert!(solve(0., |_, _| f64::NAN).is_err());
}
#[test]
fn fallback_finite_differences_use_positive_discount_nodes_and_all_seed_components() {
    struct Product;
    impl SingleCurveHelper for Product {
        fn as_any(&self) -> &dyn Any {
            self
        }
        fn pillar_time(&self, _: Date) -> f64 {
            2.
        }
        fn quote_value(&self) -> f64 {
            1.
        }
        fn residual_curve(&self, c: &DiscountCurve) -> f64 {
            c.discounts[0] * c.discounts[1]
        }
    }
    let dc = DiscountCurve::new(
        Date::EPOCH,
        vec![1., 2.],
        vec![
            Dual {
                val: 1e-8,
                d: [0.25],
            },
            Dual {
                val: 2.4,
                d: [-0.57],
            },
        ],
    );
    let r = Product.residual_curve_dual(&dc);
    assert_eq!(r.val, 1e-8 * 2.4);
    assert!((r.d[0] - (0.25 * 2.4 - 0.57e-8)).abs() < 1e-9);
}
