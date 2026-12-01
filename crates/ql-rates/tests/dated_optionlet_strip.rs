use ql_rates::{DatedStripPeriod, OptionletModel, OptionletStripError, strip_dated_optionlets};
use ql_time::Date;

fn close(x: f64, y: f64, eps: f64) {
    assert!((x - y).abs() <= eps, "{x} vs {y}");
}

fn euribor() -> [DatedStripPeriod; 3] {
    let d = |y, m, day| Date::from_ymd(y, m, day).unwrap();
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
