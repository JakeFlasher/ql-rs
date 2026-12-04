use ql_instruments::{B3CdiAccumulator, B3CdiError, B3CdiRounding, b3_cdi_daily_rate_e8 as daily};
use ql_time::{BitsetCalendar, Date};

fn date(y: i32, m: u8, d: u8) -> Date {
    Date::from_ymd(y, m, d).unwrap()
}

#[test]
fn actual_annual_and_daily_bcb_closes_and_required_business_dates() {
    // SGS 4389 in annual %, SGS 12 in daily %, May 2 through June 28 2024:
    // 5 actual closes 10.65%/0.040168%, then 36 closes 10.40%/0.039270%.
    assert_eq!(daily(1065), Ok(40_168));
    assert_eq!(daily(1040), Ok(39_270));
    let cal = BitsetCalendar::brazil_settlement();
    let (a, b) = (date(2024, 5, 2), date(2024, 7, 1));
    let mut fetched = Vec::new();
    let acc = B3CdiAccumulator::from_business_period(1_123_456, a, b, &cal, |d| {
        fetched.push(d);
        Some(if d < date(2024, 5, 9) { 1065 } else { 1040 })
    })
    .unwrap();
    assert_eq!(fetched.len(), 41);
    assert_eq!(fetched.first(), Some(&a));
    assert_eq!(fetched.last(), Some(&date(2024, 6, 28)));
    assert!(!fetched.contains(&date(2024, 5, 30))); // Corpus Christi
    assert_eq!(acc.gross_e16(), Ok(10_183_002_948_339_304));
    assert_eq!(acc.gross_e8(), Ok(101_830_029));

    let missing = date(2024, 5, 8);
    assert!(matches!(
        B3CdiAccumulator::from_business_period(0,a,b,&cal,|d|(d!=missing).then_some(1040)),
        Err(B3CdiError::MissingFixing(d)) if d == missing
    ));
    for (a, b) in [(date(2024, 6, 8), date(2024, 6, 10)), (a, a)] {
        let empty =
            B3CdiAccumulator::from_business_period(1_000_000, a, b, &cal, |_| panic!("closed"))
                .unwrap();
        assert_eq!(empty.gross_e8(), Ok(100_000_000));
    }
    for (a, b) in [(b, a), (date(1997, 12, 31), a)] {
        assert!(matches!(
            B3CdiAccumulator::from_business_period(1_000_000, a, b, &cal, |_| None),
            Err(B3CdiError::Period)
        ));
    }
}

#[test]
fn annual_daily_midpoint_is_settled_by_the_rational_not_the_f64_input() {
    for (bp, rounded) in [
        (-9_999, -3_588_912),
        (-1, -40),
        (0, 0),
        (1, 40),
        (i64::MAX, 14_652_752),
    ] {
        assert_eq!(daily(bp), Ok(rounded));
    }
    assert_eq!(daily(-10_000), Err(B3CdiError::AnnualRate));
    assert_eq!(daily(i64::MIN), Err(B3CdiError::AnnualRate));
    // Decimal inverse image of the 0.130000005/day boundary: adjacent annual
    // integer quotes are the same f64, but on opposite sides in fixed point.
    let bp = 237_557_224_239_944_572i64;
    assert_eq!(bp as f64, (bp + 1) as f64);
    assert_eq!(daily(bp), Ok(13_000_000));
    assert_eq!(daily(bp + 1), Ok(13_000_001));

    let mut acc = B3CdiAccumulator::new(150_000);
    acc.push(1040).unwrap();
    assert_eq!(acc.gross_e16(), Ok(10_000_589_050_000_000)); // 1.000058905
    assert_eq!(acc.gross_e8(), Ok(100_005_891));
    assert_eq!(
        acc.gross_e8_with_ties(B3CdiRounding::HalfEven),
        Ok(100_005_890)
    );
}

#[test]
fn truncation_after_each_day_is_not_commutative_or_an_end_only_round() {
    let path = [850, 904, 1023, 1450, 1375];
    let mut forward = B3CdiAccumulator::new(1_000_000_000);
    let mut reverse = forward.clone();
    for _ in 0..12 {
        for &rate in &path {
            forward.push(rate).unwrap();
        }
        for &rate in path.iter().rev() {
            reverse.push(rate).unwrap();
        }
    }
    // High-precision Decimal controls; omitting daily truncations gives
    // 125324995794784327 on both paths, not either chronological benchmark.
    assert_eq!(forward.gross_e16(), Ok(12_532_499_579_478_432_107_006_424));
    assert_eq!(reverse.gross_e16(), Ok(12_532_499_579_478_432_206_375_762));
    assert_eq!(forward.gross_e8(), Ok(125_324_995_794_784_321));
    assert_eq!(reverse.gross_e8(), Ok(125_324_995_794_784_322));
}

#[test]
fn positive_daily_domain_arithmetic_zero_and_intermediate_reporting_overflow() {
    let mut bad = B3CdiAccumulator::new(-2_500_000_000_000);
    assert_eq!(bad.push(1), Err(B3CdiError::DailyFactor)); // daily gross exactly zero
    assert_eq!(bad.push(-10_000), Err(B3CdiError::AnnualRate));
    assert_eq!(bad.gross_e16(), Ok(10_000_000_000_000_000));
    let mut pos = B3CdiAccumulator::new(-2_499_999_999_999);
    pos.push(1).unwrap();
    assert_eq!(pos.gross_e16(), Ok(4000)); // positive but too small to report at 8 places
    assert_eq!(pos.gross_e8(), Ok(0));
    pos.push(1).unwrap();
    assert_eq!(pos.gross_e16(), Ok(0)); // contractual truncation can reach zero

    let mut acc = B3CdiAccumulator::new(1_000_000);
    for _ in 0..550 {
        acc.push(i64::MAX).unwrap();
    }
    assert_eq!(acc.gross_e8(), Err(B3CdiError::Overflow));
    for _ in 0..600 {
        acc.push(-9_999).unwrap();
    }
    assert_eq!(acc.gross_e16(), Err(B3CdiError::Overflow));
    assert!(acc.gross_e8().unwrap() > 100_000_000); // reporting E16 is not a prerequisite
    for _ in 0..750 {
        acc.push(-9_999).unwrap();
    }
    assert!(acc.gross_e16().unwrap() > 10_000_000_000_000_000);
}
