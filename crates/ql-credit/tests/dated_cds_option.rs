use ql_credit::*;
use ql_curves::FlatForwardCurve;
use ql_time::*;
use std::sync::Arc;

#[test]
fn forward_option_and_front_end_protection_match_single_name_cpp() {
    let eval = Date::from_ymd(2026, 8, 17).unwrap();
    let start = eval.add_days(184);
    let rule = DateGenerationRule::Cds2015;
    let end = cds_maturity(start, Period::Years(2), rule)
        .unwrap()
        .unwrap();
    let cal = Arc::new(BitsetCalendar::weekend_only());
    let fol = BusinessDayConvention::Following;
    let sched = ScheduleBuilder::new(start, end, Period::Months(3), cal.clone())
        .convention(fol)
        .termination_convention(BusinessDayConvention::Unadjusted)
        .rule(rule)
        .try_build()
        .unwrap();
    let cds = DatedCds::try_new(
        &sched,
        &cal,
        fol,
        start,
        start,
        cal.try_advance(start, Period::Days(3), fol, false).unwrap(),
        true,
        false,
    )
    .unwrap();
    let discount = IsdaDiscount::Flat(FlatForwardCurve::new(eval, 0.03));
    let credit = SurvivalProbabilityCurve::new(eval, vec![5.], vec![0.025]);
    let opt = DatedCdsOption {
        exercise: start,
        side: ProtectionSide::Buyer,
        notional: 1e6,
        strike: 0.01,
        volatility: 0.30,
        recovery: 0.4,
        knocks_out: true,
    };
    let price = |opt| price_dated_cds_option(&cds, &opt, &discount, &credit);
    let ko = price(opt).unwrap();
    assert!((ko.npv - 6945.356403153412).abs() < 1e-7);
    assert_eq!(ko.front_end_protection_npv, 0.);
    let expired = price(DatedCdsOption {
        exercise: eval,
        ..opt
    })
    .unwrap();
    assert_eq!(expired.npv, 0.);
    assert!(expired.forward_spread.is_none());
    let later = price(DatedCdsOption {
        exercise: start.add_days(1),
        ..opt
    })
    .unwrap();
    assert!(later.npv >= ko.npv && later.forward_spread == ko.forward_spread);
    let nonko = price(DatedCdsOption {
        knocks_out: false,
        ..opt
    })
    .unwrap();
    assert!((nonko.npv - 14346.76672039713).abs() < 1e-7);
    assert!((nonko.front_end_protection_npv - (nonko.npv - ko.npv)).abs() < 1e-11);
    assert!((nonko.forward_spread.unwrap() - 0.01361404130364239).abs() < 2e-14);
    assert!(
        price(DatedCdsOption {
            side: ProtectionSide::Seller,
            knocks_out: false,
            ..opt
        })
        .is_err()
    );
    let rec = price(DatedCdsOption {
        side: ProtectionSide::Seller,
        knocks_out: true,
        ..opt
    })
    .unwrap();
    assert_eq!(rec.front_end_protection_npv, 0.);
    assert!(
        (ko.npv - rec.npv - 1e6 * ko.risky_annuity * (ko.forward_spread.unwrap() - 0.01)).abs()
            < 1e-9
    );
    assert!(
        price(DatedCdsOption {
            volatility: -0.1,
            ..opt
        })
        .is_err()
    );
    assert!(
        price(DatedCdsOption {
            exercise: cds.first_payment_date(),
            ..opt
        })
        .is_err()
    );
}
