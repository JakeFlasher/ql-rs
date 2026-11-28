use ccb::{
    CreditRating, CsdcPledgeEligibility, Outlook, csdc_pledge_eligible,
    standard_bond_conversion_ratio,
};

#[test]
fn csdc_two_rating_gate_and_ratio_ceiling() {
    let s = CsdcPledgeEligibility {
        issue_rating: CreditRating::AAA,
        issuer_rating: CreditRating::AA,
        issuer_outlook: Outlook::Stable,
        issue_date_day: 20_2401,
        private_eb: false,
    };
    assert!(csdc_pledge_eligible(s));
    assert_eq!(
        standard_bond_conversion_ratio(true, 500.0, 1.0, 1.0, 1.0),
        1.0
    );
    assert_eq!(
        standard_bond_conversion_ratio(false, 100.0, 1.0, 1.0, 1.0),
        0.0
    );
}
