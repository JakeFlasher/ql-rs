use ql_curves::{Compounding, FlatForwardCurve, InterestRate, YieldTermStructure};
use ql_instruments::{
    DatedFixedBond, DatedFixedCoupon, DatedPrincipal, DatedTreasuryFuture, TreasuryDeliverable,
};
use ql_math::{GaussianEnvelopeError, GaussianEnvelopeOptions};
use ql_rates::{
    DatedGsrModel, PreparedTreasuryQuality, TreasuryPhysicalError,
    TreasuryQualityMeasure::{self, CashAccount, DeliveryForward},
};
use ql_time::{Date, DayCounter};

const DC: DayCounter = DayCounter::Act365Fixed;
fn on(x: i32) -> Date {
    Date::from_days(x)
}
fn day(y: i32, m: u8, d: u8) -> Date {
    Date::from_ymd(y, m, d).unwrap()
}
fn opt(tol: f64) -> GaussianEnvelopeOptions {
    GaussianEnvelopeOptions {
        abs_tolerance: tol,
        max_intervals: 32768,
    }
}
fn issue(id: u32, bond: DatedFixedBond, cf: f64, delivery: Date) -> TreasuryDeliverable {
    TreasuryDeliverable {
        bond_id: id,
        bond,
        conversion_factor: cf,
        delivery_dates: vec![delivery],
    }
}
fn zero(face: f64, amount: f64, pay: i32) -> DatedFixedBond {
    DatedFixedBond::try_new(
        on(0),
        vec![],
        vec![DatedPrincipal {
            payment_date: on(pay),
            face_repaid: face,
            amount,
        }],
    )
    .unwrap()
}
fn prepare(
    notes: Vec<TreasuryDeliverable>,
    at: i32,
    delivery: i32,
    rate: f64,
    sigma: f64,
    measure: TreasuryQualityMeasure,
) -> PreparedTreasuryQuality {
    let f = DatedTreasuryFuture::new(on(0), 100000., notes).unwrap();
    let m = DatedGsrModel::constant(on(0), DC, 0.13, sigma, 30.).unwrap();
    PreparedTreasuryQuality::new(
        &f,
        &m,
        &FlatForwardCurve::new(on(0), rate),
        &DC,
        on(at),
        on(delivery),
        measure,
    )
    .unwrap()
}
fn pair(at: i32, cf: [f64; 2], measure: TreasuryQualityMeasure) -> PreparedTreasuryQuality {
    prepare(
        vec![
            issue(42, zero(240., 240., 730), cf[0], on(365)),
            issue(8, zero(100., 100., 2920), cf[1], on(365)),
        ],
        at,
        365,
        0.035,
        0.027,
        measure,
    )
}
fn contains(x: f64, truth: f64, reported: f64, oracle_roundoff: f64) {
    assert!(reported.is_finite() && reported >= 0.);
    assert!(
        (x - truth).abs() <= reported + oracle_roundoff,
        "{x:.17e} vs {truth:.17e}, bound={reported:e}, oracle roundoff {oracle_roundoff:e}"
    );
}

#[test]
fn unequal_conversion_factors_change_the_true_forward_strike_and_original_currency_value() {
    // 62-decimal Gaussian normal integrals split at both intersections, on Q^D.
    let quotes = [85., 96., 98., 105.];
    let options = opt(2e-11);
    for (theta, root, pvs) in [
        (
            365,
            96.93231076911131,
            [
                -9809.080478679166,
                -775.4802449561149,
                890.0548679206222,
                6778.563405763219,
            ],
        ),
        (
            292,
            97.30375667400778,
            [
                -10100.563553360824,
                -1084.612735024323,
                580.6710501812579,
                6476.221928177948,
            ],
        ),
    ] {
        let p = pair(theta, [0.965, 0.782], DeliveryForward);
        let fair = p.fair_physical_forward(options).unwrap();
        contains(fair.quote_100, root, fair.error_bound, 5e-14);
        assert!(
            fair.error_bound <= options.abs_tolerance
                && fair.evaluations > 1
                && fair.intervals <= options.max_intervals
        );
        let linear_index = p.price(options).unwrap().envelope;
        assert!(fair.quote_100 > linear_index.value + 0.4);
        for (k, truth_pv) in quotes.into_iter().zip(pvs) {
            let v = p.physical_forward_value(k, options).unwrap();
            contains(v.seller_npv, truth_pv, v.npv_error_bound, 5e-11);
            contains(
                v.expected_seller_cash,
                truth_pv / p.delivery_discount(),
                v.npv_error_bound / p.delivery_discount(),
                6e-11,
            );
            assert!(
                v.npv_error_bound <= 1000. * p.delivery_discount() * options.abs_tolerance + 2e-11
            );
        }
        let v = p.physical_forward_value(fair.quote_100, options).unwrap();
        let pv_per_quote = 1000. * p.delivery_discount() * 0.965;
        contains(
            v.seller_npv,
            0.,
            v.npv_error_bound + pv_per_quote * fair.error_bound,
            3e-11,
        );
    }
}

#[test]
fn equal_conversions_reduce_to_the_linear_index_but_wrong_pricing_measures_are_not_accepted() {
    let c = 0.91;
    let p = pair(292, [c, c], DeliveryForward);
    let options = opt(5e-11);
    let index = p.price(options).unwrap().envelope;
    let quote = p.fair_physical_forward(options).unwrap();
    contains(
        quote.quote_100,
        index.value,
        quote.error_bound + index.error_bound,
        8e-14,
    );
    for k in [-25., index.value + 1.] {
        let v = p.physical_forward_value(k, options).unwrap();
        let multiplier = p.contract_face() / 100. * p.delivery_discount() * c;
        contains(
            v.seller_npv,
            multiplier * (k - index.value),
            v.npv_error_bound + multiplier * index.error_bound,
            8e-11,
        );
    }
    let wrong = pair(292, [c, c], CashAccount);
    assert_eq!(
        wrong.fair_physical_forward(options),
        Err(TreasuryPhysicalError::WrongMeasure)
    );
    assert_eq!(
        wrong.physical_forward_value(100., options),
        Err(TreasuryPhysicalError::WrongMeasure)
    );
}

#[test]
fn the_currency_optimum_can_switch_twice_with_material_mass_in_all_three_regions() {
    // Under the delivery measure the two nominal costs are 100u and 100u²
    // with u=exp(-Z). At K=80, CF=(1,.8), the second bond wins only for
    // .2<u<.8 (probability 35.7952%). A single crossing cannot price this.
    let d = on(365);
    let f = DatedTreasuryFuture::new(
        on(0),
        100000.,
        vec![
            issue(7, zero(100., 100. * 0.5f64.exp(), 730), 1., d),
            issue(3, zero(100., 100. * 2f64.exp(), 1095), 0.8, d),
        ],
    )
    .unwrap();
    let g = DatedGsrModel::constant(on(0), DC, 0., 1., 10.).unwrap();
    let p = PreparedTreasuryQuality::new(
        &f,
        &g,
        &FlatForwardCurve::new(on(0), 0.),
        &DC,
        d,
        d,
        DeliveryForward,
    )
    .unwrap();
    let v = p.physical_forward_value(80., opt(2e-11)).unwrap();
    contains(v.seller_npv, -82674.44889965565, v.npv_error_bound, 4e-11);
    assert_eq!(v.seller_npv, v.expected_seller_cash);
}

#[test]
fn deterministic_changing_choice_and_ties_are_invariant_to_input_order() {
    let d = on(365);
    let n = zero(100., 100., 730);
    let a = issue(77, n.clone(), 0.75, d);
    let b = issue(12, n, 1.25, d);
    for notes in [vec![a.clone(), b.clone()], vec![b, a]] {
        let p = prepare(notes, 365, 365, 0., 0., DeliveryForward);
        for k in [-20., 0., 20.] {
            let v = p.physical_forward_value(k, opt(1e-12)).unwrap();
            let best = f64::max(k * 0.75, k * 1.25) - 100.;
            contains(v.seller_npv, 1000. * best, v.npv_error_bound, 0.);
        }
        let q = p.fair_physical_forward(opt(1e-11)).unwrap();
        contains(q.quote_100, 80., q.error_bound, 0.);
    }
    let single = prepare(
        vec![issue(31, zero(250., 250., 730), 0.5, d)],
        365,
        365,
        0.,
        0.,
        DeliveryForward,
    );
    let v = single.fair_physical_forward(opt(1e-20)).unwrap();
    assert_eq!(v.quote_100, 200.);
}

#[test]
fn quote_budget_is_shared_by_the_root_search_and_insufficient_accuracy_is_not_invented() {
    let p = pair(292, [0.965, 0.782], DeliveryForward);
    let options = opt(3e-10);
    let first = p.fair_physical_forward(options).unwrap();
    assert!(first.intervals >= first.evaluations && first.evaluations > 1);
    let limited = GaussianEnvelopeOptions {
        max_intervals: first.intervals / 2,
        ..options
    };
    // Enough to price a crossing on its own, not to reset to this budget at every trial.
    p.physical_forward_value(first.quote_100, limited).unwrap();
    let scarce = p.fair_physical_forward(limited);
    assert!(
        matches!(
            scarce,
            Err(TreasuryPhysicalError::WorkLimit
                | TreasuryPhysicalError::Envelope(GaussianEnvelopeError::WorkLimit))
        ),
        "full {first:?}, limited {scarce:?}"
    );
    for bad in [
        opt(0.),
        opt(f64::NAN),
        GaussianEnvelopeOptions {
            max_intervals: 0,
            ..options
        },
    ] {
        assert_eq!(
            p.fair_physical_forward(bad),
            Err(TreasuryPhysicalError::Terms)
        );
    }
    assert_eq!(
        p.physical_forward_value(f64::NAN, options),
        Err(TreasuryPhysicalError::Terms)
    );
    let one = prepare(
        vec![issue(99, zero(100., 123.45, 730), 0.8929, on(365))],
        365,
        365,
        0.,
        0.,
        DeliveryForward,
    );
    let nearest = 123.45 / 0.8929;
    let gap = (0.8929f64.mul_add(nearest, -123.45) / 0.8929).abs();
    assert!(gap > 1e-16);
    assert!(matches!(
        one.fair_physical_forward(opt(gap / 50.)),
        Err(TreasuryPhysicalError::Numerical)
    ));
}

// Different curve origin, then a flat post-delivery discount: the terminal nominal
// redemption remains exactly face even when the report-date PV is not delivery cash.
struct Plateau;
impl YieldTermStructure<f64> for Plateau {
    fn reference_date(&self) -> Date {
        on(-365)
    }
    fn discount_factor(&self, t: f64) -> f64 {
        if t <= 1. {
            0.9f64.powf(t)
        } else {
            0.9 * 0.8f64.powf((t - 1.).min(1.))
        }
    }
    fn zero_rate(&self, t: f64) -> f64 {
        if t <= 0. {
            -0.9f64.ln()
        } else {
            -self.discount_factor(t).ln() / t
        }
    }
    fn instantaneous_forward(&self, t: f64) -> f64 {
        if t < 1. {
            -0.9f64.ln()
        } else if t < 2. {
            -0.8f64.ln()
        } else {
            0.
        }
    }
}

#[test]
fn an_unrounded_conversion_factor_invoice_and_negative_ex_accrued_survive_matched_principal() {
    let k = 100.25;
    let cf = 0.8929;
    let principal = k * cf;
    let d = on(365);
    let face = 100.;
    let c = DatedFixedCoupon {
        accrual_start: on(0),
        accrual_end: on(370),
        reference_start: on(0),
        reference_end: on(370),
        payment_date: on(370),
        ex_coupon_date: Some(d),
        notional: face,
        rate: InterestRate::try_new(1e-16, DC, Compounding::Simple).unwrap(),
    };
    let b = DatedFixedBond::try_new(
        on(0),
        vec![c],
        vec![DatedPrincipal {
            payment_date: on(730),
            face_repaid: face,
            amount: principal,
        }],
    )
    .unwrap();
    let ai = b.accrued_per_100(d).unwrap();
    assert!(ai < 0. && ai.abs() < 1e-15);
    let n = 1e15;
    let con = DatedTreasuryFuture::new(on(0), n, vec![issue(41, b, cf, d)]).unwrap();
    let p = PreparedTreasuryQuality::new(
        &con,
        &DatedGsrModel::constant(on(0), DC, 0., 0., 30.).unwrap(),
        &Plateau,
        &DC,
        d,
        d,
        DeliveryForward,
    )
    .unwrap();
    assert_eq!(p.nominal_profiles()[0].terms.len(), 1); // real ex-coupon not received, even though unpaid
    let trade = f64::mul_add(k, cf, -principal);
    assert!(trade != 0.);
    let truth = (trade + ai) * (n / 100.);
    assert!(truth.abs() > 1e-3);
    let v = p.physical_forward_value(k, opt(1e-23)).unwrap();
    contains(
        v.expected_seller_cash,
        truth,
        v.npv_error_bound / p.delivery_discount(),
        4e-17,
    );
    contains(v.seller_npv, 0.8 * truth, v.npv_error_bound, 4e-17);
}

#[test]
fn actual_fixed_coupon_delivery_under_the_forward_measure_matches_quantlib_cash_and_states() {
    use ql_instruments::FixedBondPayments;
    use ql_time::{
        BitsetCalendar, BusinessDayConvention::Unadjusted, DateGenerationRule, Period,
        ScheduleBuilder,
    };
    use std::sync::Arc;
    let now = day(2025, 1, 2);
    let d = day(2026, 1, 2);
    let curve = FlatForwardCurve::new(now, 0.035);
    let m = DatedGsrModel::constant(now, DC, 0.13, 0.027, 30.).unwrap();
    let cal = Arc::new(BitsetCalendar::null_calendar());
    let make = |start, end, tenor, rate, n, ex| {
        let schedule = ScheduleBuilder::new(start, end, tenor, cal.clone())
            .rule(DateGenerationRule::Forward)
            .convention(Unadjusted)
            .try_build()
            .unwrap();
        DatedFixedBond::from_schedule(
            &schedule,
            tenor,
            InterestRate::try_new(rate, DC, Compounding::Simple).unwrap(),
            n,
            FixedBondPayments {
                calendar: &cal,
                convention: Unadjusted,
                payment_lag_days: 0,
                redemption_per_100: 100.,
                ex_coupon_days: Some((&cal, ex)),
            },
        )
        .unwrap()
    };
    let a = make(
        day(2024, 1, 6),
        day(2028, 1, 6),
        Period::Months(6),
        0.032,
        240.,
        7,
    );
    let b = make(
        day(2024, 4, 4),
        day(2032, 4, 4),
        Period::Years(1),
        0.038,
        100.,
        10,
    );
    assert!(a.accrued_per_100(d).unwrap() < 0.); // 6 Jan payment has already detached
    let book = DatedTreasuryFuture::new(
        now,
        100000.,
        vec![issue(1, a, 0.97, d), issue(2, b, 0.91, d)],
    )
    .unwrap();
    // Linked HullWhiteForwardProcess with D-numeraire, discountBond and two
    // real FixedRateBond legs; independent maximum of invoice cash at notice.
    for (notice, par, truths) in [
        (
            d,
            102.30212613762049,
            [-2146.822118314541, 1583.6759276434677],
        ),
        (
            on(now.days() + 292),
            102.36500904928013,
            [-2208.8714575934187, 1527.3136396473385],
        ),
    ] {
        let p = PreparedTreasuryQuality::new(&book, &m, &curve, &DC, notice, d, DeliveryForward)
            .unwrap();
        let q = p.fair_physical_forward(opt(3e-11)).unwrap();
        contains(q.quote_100, par, q.error_bound, 8e-13);
        for (k, v) in [100., 104.].into_iter().zip(truths) {
            let native = p.physical_forward_value(k, opt(3e-11)).unwrap();
            contains(native.seller_npv, v, native.npv_error_bound, 8e-10);
        }
    }
}

#[test]
fn an_irrelevant_issue_cannot_destroy_a_representable_positive_root_or_hide_a_negative_one() {
    let d = on(365);
    let tol = opt(1e-12);
    let baseline = pair(365, [0.965, 0.782], DeliveryForward)
        .fair_physical_forward(tol)
        .unwrap();
    // At every positive strike the third note can never beat the first:
    // same or greater state-dependent nominal cash cost but a smaller invoice.
    for redemption in [240., 252.] {
        let p = prepare(
            vec![
                issue(42, zero(240., 240., 730), 0.965, d),
                issue(8, zero(100., 100., 2920), 0.782, d),
                issue(93, zero(240., redemption, 730), 0.5, d),
            ],
            365,
            365,
            0.035,
            0.027,
            DeliveryForward,
        );
        let unchanged = p.fair_physical_forward(tol).unwrap();
        contains(
            unchanged.quote_100,
            baseline.quote_100,
            unchanged.error_bound + baseline.error_bound,
            3e-14,
        );
    }
    // High funding discounts the next large coupon and principal below accrued.
    // With negative par the lower CF wins; do not prune it unconditionally.
    let c = DatedFixedCoupon {
        accrual_start: on(0),
        accrual_end: on(730),
        reference_start: on(0),
        reference_end: on(730),
        payment_date: on(730),
        ex_coupon_date: None,
        notional: 100.,
        rate: InterestRate::try_new(0.10, DC, Compounding::Simple).unwrap(),
    };
    let negative = DatedFixedBond::try_new(
        on(0),
        vec![c],
        vec![DatedPrincipal {
            payment_date: on(730),
            face_repaid: 100.,
            amount: 100.,
        }],
    )
    .unwrap();
    let f = prepare(
        vec![
            issue(9, negative.clone(), 0.965, d),
            issue(4, negative, 0.5, d),
        ],
        365,
        365,
        4.,
        0.027,
        DeliveryForward,
    );
    let truth = (120. * (-4f64).exp() - 10.) / 0.5;
    let q = f.fair_physical_forward(tol).unwrap();
    contains(q.quote_100, truth, q.error_bound, 1e-14);
}

#[test]
fn three_genuinely_active_issues_can_certify_a_tight_strike_bracket() {
    let d = on(365);
    let p = prepare(
        vec![
            issue(42, zero(240., 240., 730), 0.965, d),
            issue(8, zero(100., 100., 2920), 0.782, d),
            issue(93, zero(100., 100., 7665), 0.5, d),
        ],
        365,
        365,
        0.035,
        0.027,
        DeliveryForward,
    );
    // Exact pairwise-intersection Gaussian integral: at this root the three
    // issues win with probabilities .32495766, .00673335 and .66830900.
    let center = 95.81470391372977;
    let q = p.fair_physical_forward(opt(1e-12)).unwrap();
    contains(q.quote_100, center, q.error_bound, 3e-14);
    assert!(q.error_bound <= 1e-12);
    let left = p
        .physical_forward_value(center - 8e-13, opt(3e-13))
        .unwrap();
    let right = p
        .physical_forward_value(center + 8e-13, opt(3e-13))
        .unwrap();
    assert!(left.seller_npv + left.npv_error_bound < 0.);
    assert!(right.seller_npv - right.npv_error_bound > 0.);
}

#[test]
fn fractional_face_retains_the_sign_and_bounds_of_the_delivery_invoice() {
    let notes = vec![issue(1, zero(0.01, 0.00953, 730), 0.505, on(365))];
    for sigma in [0., 0.015] {
        let p = prepare(notes.clone(), 365, 365, 0., sigma, DeliveryForward);
        let k = 188.7128712871287;
        // Exact binary input fractions in (K * CF − 100 * cash / face) * 1000.
        let v = p.physical_forward_value(k, opt(1e-28)).unwrap();
        contains(
            v.seller_npv,
            -3.2110686497016483e-12,
            v.npv_error_bound,
            1.61e-28,
        );
        assert!(v.npv_error_bound < 1e-24);
        assert_eq!(v.seller_npv, v.expected_seller_cash);
        let quote = p
            .fair_physical_forward(GaussianEnvelopeOptions {
                abs_tolerance: 7e-15,
                max_intervals: 1,
            })
            .unwrap();
        assert_eq!((quote.quote_100, quote.intervals), (k, 1));
        assert!(quote.error_bound <= 7e-15);
        // True par equals K plus 6.35855e-15 points, smaller than one ulp of K.
        assert!(((quote.quote_100 - k) - 6.358551781587424e-15).abs() <= quote.error_bound);
    }
}
