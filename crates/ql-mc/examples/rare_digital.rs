//! Unit cash at six months if the terminal log return exceeds its mean
//! by five standard deviations. Each row uses the same number of payoff calls.
use ql_instruments::{
    DatedEquityIndex as Index, EquityDiscountCurve as D, EquityVarianceCurve as V,
};
use ql_math::norm_cdf;
use ql_mc::{
    CorrelationRootKind, DatedGaussianTilt, DatedLognormalPath, EquityCovariance, EquityPathAsset,
    EquityPathError, EquityPathSampling, EquityPathScenario, GaussianImportance,
    MultiAssetPathDriver,
};
use ql_time::{BitsetCalendar, Date, DayCounter};
use std::{f64::consts::SQRT_2, sync::Arc};

fn market() -> DatedLognormalPath {
    let t = Date::from_ymd(2025, 1, 2).unwrap();
    let (mid, end) = (t.add_days(90), t.add_days(180));
    let index = Index::price_index("A", Arc::new(BitsetCalendar::null_calendar())).unwrap();
    let flat = D::new(t, DayCounter::Act360, vec![(end, 1.)]).unwrap();
    let variance = V::new(t, DayCounter::Act360, vec![(mid, 0.0625), (end, 0.125)]).unwrap();
    DatedLognormalPath::new(
        t,
        &[mid, end],
        &flat,
        &[EquityPathAsset {
            index: &index,
            quote_unit: "USD",
            spot: 1.,
            carry: &flat,
            variance: &variance,
        }],
        EquityCovariance::CommonClock(&[(end, vec![vec![1.]])]),
        CorrelationRootKind::Cholesky,
    )
    .unwrap()
}

fn digital(s: EquityPathScenario<'_>, strike: f64, conditional: bool) -> f64 {
    // Independent quarterly log changes are 0.25 X − 0.03125 and 0.25 Y − 0.03125.
    let r = s.increments();
    let x = 4. * (r[0] + 0.03125);
    if conditional {
        norm_cdf(x - SQRT_2 * strike) // integrate out Y
    } else {
        let y = 4. * (r[1] + 0.03125);
        f64::from(x + y > SQRT_2 * strike)
    }
}

fn main() -> Result<(), EquityPathError> {
    use GaussianImportance::{Defensive, Shift};
    let path = market();
    let strike = 5.;
    let h = strike / SQRT_2;
    let plan = EquityPathSampling {
        paths: 16_384,
        driver: MultiAssetPathDriver::Philox { antithetic: false },
        seed: 43,
        qmc_skip: 0,
    };
    println!(
        "Exact {:.8e}    {} payoff calls per method",
        norm_cdf(-strike),
        plan.paths
    );
    for (name, shifts, method, conditional) in [
        ("ordinary", [0., 0.], Shift, false),
        ("conditional", [0., 0.], Shift, true),
        ("shift", [h, h], Shift, false),
        ("defensive pair", [h, h], Defensive, false),
        ("conditional shift", [h, 0.], Shift, true),
    ] {
        let tilt = DatedGaussianTilt::from_normal_shift(&path, &shifts)?;
        let paths = if method == Defensive {
            plan.paths / 2
        } else {
            plan.paths
        };
        let result =
            tilt.estimate_importance(EquityPathSampling { paths, ..plan }, method, |s| {
                Ok::<_, EquityPathError>(digital(s, strike, conditional))
            })?;
        println!(
            "{name:18} {:.8e}    sample SE {:.3e}",
            result.mean,
            result.standard_error.unwrap()
        );
    }
    Ok(())
}
