mod common;

use common::{d, near as close};
use ql_rates::{DatedStripPeriod, OptionletModel, OptionletStripError, strip_dated_optionlets};

fn euribor() -> [DatedStripPeriod; 3] {
    [
        (
            d(2024, 8, 15),
            d(2024, 11, 20),
            92.,
            0.022750096500088288,
            0.9938055664720298,
        ),
        (
            d(2024, 11, 14),
            d(2025, 2, 19),
            183.,
            0.02275009650008917,
            0.9908367612592133,
        ),
        (
            d(2025, 2, 13),
            d(2025, 5, 21),
            274.,
            0.022750096500088288,
            0.9878768247876162,
        ),
    ]
    .map(
        |(fixing, payment, days, forward, discount)| DatedStripPeriod {
            fixing,
            payment,
            expiry: days / 365.,
            accrual: 91. / 360.,
            forward,
            discount,
        },
    )
}

#[test]
fn ql_dated_forward_strips_and_both_payoff_sides() {
    let periods = euribor();
    let k = 0.025;
    // Compiled OptionletStripper1: spot EURIBOR 3M, first reset excluded,
    // two-business-day payment lag, 2.3% continuous projection vs 1.2% discount.
    for (model, q, vols, market) in [
        (
            OptionletModel::Normal,
            [0.008801440606392994, 0.008904535354392963, 0.009],
            [
                0.008801440606392992,
                0.008973241971598003,
                0.009127705150092384,
            ],
            0.0011475391025039551,
        ),
        (
            OptionletModel::ShiftedLognormal { shift: 0.035 },
            [0.26404321819178983, 0.2671360606317889, 0.27],
            [0.2640432181917898, 0.2692951548241737, 0.273969290940041],
            0.0025177842296548896,
        ),
        // A bump in a sparse 2Y quote changes intermediate dense quotes, even before 1Y.
        (
            OptionletModel::Normal,
            [0.008733256091351907, 0.008869520281349113, 0.009],
            [
                0.008733256091351905,
                0.008960226359174182,
                0.009174448524171935,
            ],
            0.0011475391025039551,
        ),
    ] {
        for call in [true, false] {
            let out = strip_dated_optionlets(model, &periods, &q, k, call).unwrap();
            let mut repriced = 0.;
            for (i, x) in out.iter().enumerate() {
                close(x.volatility, vols[i], 2e-12);
                let p = x.period;
                let pv = p.accrual
                    * p.discount
                    * model
                        .unit_price(p.forward, k, p.expiry, x.volatility, call)
                        .unwrap();
                close(pv, x.optionlet_pv, 3e-15);
                repriced += pv;
                close(repriced, x.market_pv, 5e-15);
            }
            let parity = if call {
                0.
            } else {
                periods
                    .iter()
                    .map(|p| p.accrual * p.discount * (k - p.forward))
                    .sum()
            };
            close(repriced, market + parity, 3e-15);
        }
    }
}

#[test]
fn strip_marks_keep_zero_vol_atm_slopes_and_the_original_displaced_gap() {
    let pdf = std::f64::consts::TAU.sqrt().recip();
    for (model, slope) in [
        (OptionletModel::Normal, 2. * pdf),
        (OptionletModel::ShiftedLognormal { shift: 0.25 }, pdf),
    ] {
        let mark = |k, t| model.time_value_and_vega(0.25, k, t, 0.).unwrap();
        assert_eq!(mark(0.25, 4.).0.to_f64(), 0.);
        close(mark(0.25, 4.).1.to_f64(), slope, 1e-16);
        assert_eq!(mark(0.25, 0.).1.to_f64(), 0.);
        assert_eq!(mark(0.26, 4.).1.to_f64(), 0.);
    }
    // Both shifted levels round to 1e18, yet the strike is one standard deviation away.
    let black = OptionletModel::ShiftedLognormal { shift: 1e18 };
    let (price, vega) = black.time_value_and_vega(1., 2., 1., 1e-18).unwrap();
    close(price.to_f64(), 0.0833154705876863, 5e-16);
    close(vega.to_f64() / 1e18, 0.24197072451914337, 5e-16);
    close(
        black.implied_from_time_value(1., 2., 1., price).unwrap() / 1e-18,
        1.,
        5e-14,
    );
}

#[test]
fn adjacent_flat_quotes_preserve_marginal_time_value_and_its_sign() {
    let [mut p, mut q, _] = euribor();
    p.forward = 0.;
    p.accrual = 1.;
    p.expiry = 1.;
    p.discount = 1e15;
    q.forward = 0.;
    q.accrual = 1.;
    q.expiry = 2.;
    q.discount = 1.;
    let v = 0.01_f64;
    // At F=K=0 the normal price is σ√T φ(0). For displaced Black with
    // unit shift it is erf(σ√(T/8)). Invert the latter at 110 digits.
    for (model, expected, declining) in [
        (
            OptionletModel::Normal,
            [0.008773365266653298, 0.011226634733346702],
            0.006568936175668394,
        ),
        (
            OptionletModel::ShiftedLognormal { shift: 1. },
            [0.008773353541476825, 0.011226653981878405],
            0.006534680194042762,
        ),
    ] {
        for (next, want) in [v.next_down(), v.next_up()].into_iter().zip(expected) {
            let out = strip_dated_optionlets(model, &[p, q], &[v, next], 0., true).unwrap();
            close(out[1].volatility, want, 5e-16);
        }
        // A one-standard-deviation first coupon with a declining quote.
        let earlier = DatedStripPeriod {
            forward: 0.01,
            discount: 799992.0000799992,
            ..p
        };
        let out =
            strip_dated_optionlets(model, &[earlier, q], &[v, 0.0099999899999], 0., true).unwrap();
        close(out[1].volatility, declining, 5e-16);
        let big = DatedStripPeriod {
            discount: 1e20,
            ..p
        };
        assert_eq!(
            strip_dated_optionlets(model, &[big, q], &[v, v.next_down()], 0., false),
            Err(OptionletStripError::NegativeTimeValue(1))
        );
    }
}

#[test]
fn cash_premiums_identify_volatility_below_normal_and_subnormal_unit_precision() {
    let [mut p, mut q, _] = euribor();
    p.accrual = 1.;
    p.expiry = 0.25;
    q.forward = 0.;
    q.accrual = 1.;
    q.expiry = 1.;
    q.discount = 1e300;
    let normal = OptionletModel::Normal;
    let black = OptionletModel::ShiftedLognormal { shift: 1. };
    // 110-digit direct Gaussian CDF pricing and bisection. The marginal
    // premium includes a nonzero change on the earlier ATM coupon.
    for (model, strike, quotes, weight, pv, vol) in [
        (
            normal,
            38.,
            [0.9, 1.],
            1e-15,
            2.752986583462084e-17,
            1.0008922754554326,
        ),
        (
            normal,
            40.,
            [0.9, 1.],
            1e-50,
            1.1123056124920136e-51,
            1.0001233142094552,
        ),
        (
            black,
            0.38_f64.exp_m1(),
            [0.009, 0.01],
            1e-15,
            3.8337600217096214e-19,
            0.010009901130812876,
        ),
        (
            black,
            0.4_f64.exp_m1(),
            [0.009, 0.01],
            1e-50,
            1.4124997562876047e-53,
            0.01000147615150014,
        ),
    ] {
        p.forward = strike;
        p.discount = weight;
        let out = strip_dated_optionlets(model, &[p, q], &quotes, strike, true).unwrap();
        close(out[1].optionlet_pv / pv, 1., 2e-12);
        close(out[1].volatility / vol, 1., 2e-14);
    }
}

#[test]
fn flat_black_prefixes_retain_identified_quotes_near_the_price_ceiling() {
    use ql_ad::ScaledJetCoeff as Wide;
    use ql_rates::OptionletError;
    let [mut p, mut q, _] = euribor();
    p.forward = 0.;
    q.forward = 0.;
    p.expiry = 1.;
    q.expiry = 2.;
    let model = OptionletModel::ShiftedLognormal { shift: 1. };
    let strip = |vol| strip_dated_optionlets(model, &[p, q], &[vol, vol], 0., true);
    for vol in [0., 0.2, 8., 10., 11., 20., 50.] {
        assert!(strip(vol).unwrap().iter().all(|leg| leg.volatility == vol));
    }
    // At σ=20 the deficit erfc(σ√(T/8)) remains in the internal quote.
    // Its rounded unit cash value alone no longer identifies a finite σ.
    for (t, deficit) in [(1., 1.523970604832105e-23), (2., 2.088487583762545e-45)] {
        let (price, _) = model.time_value_and_vega(0., 0., t, 20.).unwrap();
        close((Wide::from_f64(1.) - price).to_f64() / deficit, 1., 5e-14);
        assert_eq!(price.to_f64(), 1.);
        assert_eq!(
            model.implied_vol(0., 0., t, price.to_f64(), true),
            Err(OptionletError::PriceBounds)
        );
    }
    // At 55 the two-year deficit no longer fits alongside the cap.
    // At 77 even the first period has reached this limit.
    for vol in [55., 77.] {
        assert_eq!(
            strip(vol),
            Err(OptionletStripError::Model(OptionletError::PriceBounds))
        );
    }
}

#[test]
fn positive_marginal_price_can_still_be_below_intrinsic() {
    let mut p = euribor()[..2].to_vec();
    for (period, (f, t)) in p.iter_mut().zip([(0.02, 0.25), (0.06, 0.5)]) {
        period.forward = f;
        period.expiry = t;
        period.accrual = 1.;
        period.discount = 1.;
    }
    for call in [true, false] {
        assert_eq!(
            strip_dated_optionlets(OptionletModel::Normal, &p, &[0.02, 0.001], 0.02, call),
            Err(OptionletStripError::NegativeTimeValue(1))
        );
    }
    // The Black marginal quote exceeds the finite-volatility upper bound.
    p[1].forward = 0.02;
    assert!(
        strip_dated_optionlets(
            OptionletModel::ShiftedLognormal { shift: 0. },
            &p,
            &[0., 20.],
            0.02,
            true
        )
        .is_err()
    );
}

#[test]
fn preserve_small_extrinsic_and_reject_unidentifiable_or_invalid_periods() {
    let [mut p, q, _] = euribor();
    p.forward = 0.02;
    p.expiry = 1.;
    let kernel = |p: &[DatedStripPeriod], quotes: &[f64]| {
        strip_dated_optionlets(OptionletModel::Normal, p, quotes, -0.06, true)
    };
    // Deep-ITM call rounds to intrinsic, but the OTM-side unit price still
    // distinguishes a positive input vol from zero.
    close(kernel(&[p], &[0.01]).unwrap()[0].volatility, 0.01, 1e-12);
    assert_eq!(kernel(&[p], &[0.]).unwrap()[0].volatility, 0.);
    assert!(kernel(&[p], &[1e-6]).is_err());
    let mut early = q;
    early.expiry = 0.;
    for bad in [
        early,
        DatedStripPeriod { accrual: 0., ..q },
        DatedStripPeriod { discount: -1., ..q },
        DatedStripPeriod {
            payment: q.fixing.add_days(-1),
            ..q
        },
        DatedStripPeriod {
            forward: f64::NAN,
            ..q
        },
    ] {
        assert!(kernel(&[bad], &[0.01]).is_err());
    }
    assert!(kernel(&[p, q], &[0.01, 0.01]).is_err()); // expiry and fixing orders disagree
    assert!(kernel(&[p, p], &[0.01, 0.01]).is_err());
    assert!(kernel(&[p], &[]).is_err());
    assert!(kernel(&[p], &[-1.]).is_err());
}
