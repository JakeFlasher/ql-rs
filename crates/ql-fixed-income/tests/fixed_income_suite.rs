use ql_ad::{Dual, Real};
use ql_curves::{DiscountCurve, FlatForwardCurve, YieldTermStructure};
use ql_fixed_income::*;
use ql_inflation::ZeroInflationCurve;
use ql_time::{Date, DayCounter};

#[test]
fn nss_short_end_and_ols_recovery() {
    let curve = NelsonSiegelSvensson {
        reference_date: Date(0),
        beta0: 0.03,
        beta1: -0.01,
        beta2: 0.02,
        beta3: -0.005,
        tau1: 1.5,
        tau2: 5.0,
    };
    assert!((curve.zero_rate(0.0) - 0.02).abs() < 1e-14);
    assert!((curve.forward_rate(0.0) - 0.02).abs() < 1e-14);
    let times: Vec<f64> = (1..=12).map(|i| i as f64 / 2.0).collect();
    let rates: Vec<f64> = times.iter().map(|&t| curve.zero_rate(t)).collect();
    let fit = NelsonSiegelSvensson::<f64>::fit_ols_for_taus(&times, &rates, 1.5, 5.0);
    for (a, b) in [
        (fit.beta0, curve.beta0),
        (fit.beta1, curve.beta1),
        (fit.beta2, curve.beta2),
        (fit.beta3, curve.beta3),
    ] {
        assert!((a - b).abs() < 1e-10, "{a} {b}");
    }
}

#[test]
fn nss_fallible_fit_and_boundary_guards() {
    let times = [0.25, 0.5, 1.0, 3.0, 5.0];
    let rates = [0.02, 0.024, 0.03, 0.038, 0.045];
    let fit = NelsonSiegelSvensson::<f64>::try_fit_ols_for_taus(&times, &rates, 1.5, 5.0)
        .expect("stable short-pillar fit");
    assert!(fit.zero_rate(10.0).is_finite());
    assert!(fit.zero_rate(30.0).is_finite());
    assert!(fit.zero_rate(10.0).abs() < 0.2);
    assert!(fit.zero_rate(30.0).abs() < 0.2);
    assert!(matches!(
        NelsonSiegelSvensson::<f64>::try_fit_ols_for_taus(&[1.0, 0.5], &[0.02, 0.03], 1.5, 5.0),
        Err(NssError::InvalidPillars)
    ));
    assert!(matches!(
        NelsonSiegelSvensson::<f64>::try_fit_ols_for_taus(&[f64::NAN], &[0.02], 1.5, 5.0),
        Err(NssError::NonFiniteInput)
    ));
    assert_eq!(fit.discount_factor(-1.0), 1.0);
    assert!(fit.zero_rate(-1.0).is_finite());
    let d = Date::from_ymd(2024, 1, 1).unwrap();
    assert!(
        <NelsonSiegelSvensson<f64> as YieldTermStructure<f64>>::forward_rate(
            &fit,
            d,
            d,
            DayCounter::Act365Fixed,
        )
        .is_finite()
    );
    let smooth = NelsonSiegelSvensson {
        reference_date: Date(0),
        beta0: 0.03,
        beta1: 0.0,
        beta2: 1.0,
        beta3: 0.0,
        tau1: 1.5,
        tau2: 5.0,
    };
    for t in [1e-7, 1e-6, 1e-5, 1e-4, 1e-3] {
        assert!(smooth.zero_rate(t).is_finite());
    }
}

fn bond() -> CallableFixedRateBond<f64> {
    CallableFixedRateBond {
        face_amount: 100.0,
        coupon_rate: 0.05,
        coupon_times: (1..=5).map(|x| x as f64).collect(),
        maturity: 5.0,
        schedule: vec![BondCallability {
            exercise_time: 3.0,
            clean_strike: 100.0,
            is_call: true,
        }],
    }
}

#[test]
fn callable_zero_vol_and_oas() {
    let b = bond();
    let black = b.black_callable_bond_price(0.03, 0.0);
    let tree = b.tree_callable_bond_price(0.03, 0.0, 0.0, 200);
    assert!((black - tree).abs() < 1e-8);
    let market = b.tree_callable_bond_price(0.03, 0.0, 0.01, 200);
    let (oas, _, _) = b.solve_callable_bond_oas(market, 0.03, 0.0, 200);
    assert!((oas - 0.01).abs() < 1e-7, "{oas}");
}

#[test]
fn convertible_limits_and_dual_greeks() {
    let spec = ConvertibleBondSpec {
        spot: 103.0,
        conversion_ratio: 0.0,
        face_value: 100.0,
        coupon_rate: 0.04,
        coupon_times: (1..=3).map(|x| x as f64).collect(),
        maturity: 3.0,
        rate: 0.03,
        div_yield: 0.0,
        credit_spread: 0.02,
        vol: 0.2,
        call_price: None,
        put_price: None,
    };
    let (value, floor) = price_convertible_bond_tf(&spec, 120);
    assert!((value - floor).abs() < 1e-10);
    let mut conv = spec.clone();
    conv.conversion_ratio = 1.0;
    let (value, floor) = price_convertible_bond_tf(&conv, 120);
    assert!(value + 1e-10 >= floor);
    assert!(value + 1e-10 >= conv.spot * conv.conversion_ratio);
    let (ad_value, greeks) = convertible_bond_greeks_dual4(&conv, 120);
    assert!((ad_value - value).abs() < 1e-10);
    let h = 1e-5;
    let mut up = conv.clone();
    let mut dn = conv.clone();
    up.spot += h;
    dn.spot -= h;
    let fd =
        (price_convertible_bond_tf(&up, 120).0 - price_convertible_bond_tf(&dn, 120).0) / (2.0 * h);
    assert!((greeks[0] - fd).abs() < 1e-5);
    let _ = Dual::<4>::from_f64(greeks[0]);
}

#[test]
fn step_up_convertible_dilution_reset_and_dual6_greeks() {
    let base = StepUpConvertibleBondSpec {
        spot: 95.0,
        conversion_ratio: 1.0,
        face_value: 100.0,
        coupon_rates: vec![0.02, 0.025, 0.03],
        coupon_times: vec![1.0, 2.0, 3.0],
        maturity_redemption_pct: 100.0,
        maturity: 3.0,
        rate: 0.03,
        div_yield: 0.0,
        credit_spread: 0.02,
        recovery_rate: 0.4,
        vol: 0.22,
        call_price: None,
        soft_call_trigger_spot: None,
        put_price: None,
        put_trigger_spot: None,
        reset_trigger_spot: None,
        reset_floor_conversion_price: None,
        dilution_ratio: 0.0,
        use_goldman_sachs_discounting: true,
    };
    let regular = price_step_up_convertible_bond(&base, 120);
    let richer = price_step_up_convertible_bond(
        &StepUpConvertibleBondSpec {
            maturity_redemption_pct: 110.0,
            ..base.clone()
        },
        120,
    );
    assert!(richer.total_price > regular.total_price);
    assert!(richer.bond_floor > regular.bond_floor);
    let diluted = price_step_up_convertible_bond(
        &StepUpConvertibleBondSpec {
            dilution_ratio: 0.15,
            ..base.clone()
        },
        120,
    );
    assert!(diluted.total_price < regular.total_price);
    let reset_spec = StepUpConvertibleBondSpec {
        maturity_redemption_pct: 90.0,
        conversion_ratio: 0.8,
        reset_trigger_spot: Some(85.0),
        reset_floor_conversion_price: Some(75.0),
        ..base.clone()
    };
    let no_reset = price_step_up_convertible_bond(
        &StepUpConvertibleBondSpec {
            maturity_redemption_pct: 90.0,
            conversion_ratio: 0.8,
            ..base.clone()
        },
        120,
    );
    let with_reset = price_step_up_convertible_bond(&reset_spec, 120);
    assert!(with_reset.total_price > no_reset.total_price);

    let (dual_value, greeks) = step_up_convertible_greeks_dual6(&base, 120);
    let h = 1e-5;
    let bumped = |mut spec: StepUpConvertibleBondSpec<f64>, index: usize, shift: f64| {
        match index {
            0 => spec.spot += shift,
            1 => spec.vol += shift,
            2 => spec.rate += shift,
            3 => spec.credit_spread += shift,
            _ => unreachable!(),
        }
        price_step_up_convertible_bond(&spec, 120).total_price
    };
    for (index, greek) in greeks[..4].iter().copied().enumerate() {
        let fd = (bumped(base.clone(), index, h) - bumped(base.clone(), index, -h)) / (2.0 * h);
        assert!((greek - fd).abs() < 1e-5, "lane {index}: {greek} vs {fd}");
    }
    assert!((dual_value.total_price - regular.total_price).abs() < 1e-10);
}

#[test]
fn amortizing_cpi_and_agency_mbs_prepayment_oas() {
    let reference = Date::from_ymd(2024, 1, 2).unwrap();
    let periods = 5;
    let coupon = 0.05;
    let notionals = sinking_notionals(periods, coupon, 1, 100.0);
    let payment = notionals[0] * coupon + (notionals[0] - notionals[1]);
    for i in 0..periods {
        let debt_service = notionals[i] * coupon + (notionals[i] - notionals[i + 1]);
        assert!((debt_service - payment).abs() < 1e-12);
    }
    let times: Vec<f64> = (1..=periods).map(|i| i as f64).collect();
    let effective_rate = (1.0 + coupon).ln();
    let curve = DiscountCurve::new(
        reference,
        times.clone(),
        times.iter().map(|t| (-effective_rate * t).exp()).collect(),
    );
    let bond = AmortizingFixedRateBond {
        initial_notional: 100.0,
        coupon_rate: coupon,
        frequency: 1,
        payment_times: times,
    };
    assert!((price_amortizing_bond(&bond, &curve) - 100.0).abs() < 1e-10);

    let inflation =
        ZeroInflationCurve::new(reference, 100.0, vec![1.0, 5.0], vec![-0.03, -0.02], None);
    let cpi_spec = CpiBondSpec {
        face_amount: 100.0,
        base_cpi: 100.0,
        real_coupon_rate: 0.02,
        payment_times: vec![1.0, 2.0, 3.0, 4.0, 5.0],
        accrual_fractions: vec![1.0; 5],
        deflation_floor: true,
    };
    let nominal = FlatForwardCurve::new(reference, 0.02);
    let floored = price_cpi_bond(&cpi_spec, &nominal, &inflation);
    let unfloored = price_cpi_bond(
        &CpiBondSpec {
            deflation_floor: false,
            ..cpi_spec.clone()
        },
        &nominal,
        &inflation,
    );
    assert!(floored > unfloored);
    assert!(breakeven_inflation_rate(&cpi_spec, floored, &nominal).is_finite());

    let mbs_base = AgencyMbsSpec {
        original_balance: 1_000_000.0,
        wac: 0.05,
        pass_through_rate: 0.045,
        term_months: 120,
        seasoning_months: 0,
        prepayment: PrepaymentModel::Psa {
            psa_multiplier: 0.0,
        },
    };
    let (zero_psa_price, zero_psa_wal) = price_agency_mbs(&mbs_base, &nominal, 0.0);
    let (_, one_psa_wal) = price_agency_mbs(
        &AgencyMbsSpec {
            prepayment: PrepaymentModel::Psa {
                psa_multiplier: 1.0,
            },
            ..mbs_base
        },
        &nominal,
        0.0,
    );
    let (_, three_psa_wal) = price_agency_mbs(
        &AgencyMbsSpec {
            prepayment: PrepaymentModel::Psa {
                psa_multiplier: 3.0,
            },
            ..mbs_base
        },
        &nominal,
        0.0,
    );
    assert!(zero_psa_wal > one_psa_wal && one_psa_wal > three_psa_wal);
    let oas = 0.0075;
    let market = price_agency_mbs(&mbs_base, &nominal, oas).0;
    let solved = solve_mbs_oas(&mbs_base, &nominal, market).unwrap();
    assert!((solved - oas).abs() < 1e-11);
    assert!(zero_psa_price.is_finite());
}

#[test]
fn cat_bond_loss_free_and_zero_intensity_limits() {
    let spec = CatBondSpec {
        face_amount: 100.0,
        coupon_rate: 0.05,
        payment_times: vec![1.0, 2.0, 3.0],
        accrual_fractions: vec![1.0; 3],
        discount_rate: 0.03,
        risk: NotionalRisk::Digital { threshold: 20.0 },
        peril: CatPerilSpec::PoissonExponential {
            lambda: 0.0,
            mean_severity: 10.0,
        },
    };
    let valuation = spec.price_analytical();
    assert!((valuation.price - spec.loss_free_price()).abs() < 1e-12);
    assert!(valuation.expected_loss.abs() < 1e-12);
}

#[test]
fn cat_bond_high_severity_threshold_stays_finite_for_f64_and_dual() {
    let spec = CatBondSpec {
        face_amount: 100.0,
        coupon_rate: 0.04,
        payment_times: vec![1.0, 2.0],
        accrual_fractions: vec![1.0, 1.0],
        discount_rate: 0.03,
        risk: NotionalRisk::Digital { threshold: 250.0 },
        peril: CatPerilSpec::PoissonExponential {
            lambda: 1.2,
            mean_severity: 10.0,
        },
    };
    let v = spec.price_analytical();
    assert!(v.price.is_finite() && v.price >= 0.0 && v.price <= spec.loss_free_price());
    assert!(v.attachment_prob.is_finite() && v.exhaustion_prob.is_finite());

    let dual = CatBondSpec {
        face_amount: Dual::<1>::from_value(100.0),
        coupon_rate: Dual::<1>::from_value(0.04),
        payment_times: spec.payment_times.clone(),
        accrual_fractions: spec.accrual_fractions.clone(),
        discount_rate: Dual::<1>::from_value(0.03),
        risk: NotionalRisk::Digital {
            threshold: Dual::<1>::from_value(250.0),
        },
        peril: CatPerilSpec::PoissonExponential {
            lambda: Dual::<1>::from_value(1.2),
            mean_severity: Dual::<1>::from_value(10.0),
        },
    };
    let vd = dual.price_analytical();
    assert!(vd.price.val().is_finite() && vd.price.val() >= 0.0);
    assert!(vd.attachment_prob.val().is_finite() && vd.exhaustion_prob.val().is_finite());
}
