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

fn coupled_coco_spec<T: Real>(spot: T) -> CoupledCoCoMandatoryLatticeSpec<T> {
    CoupledCoCoMandatoryLatticeSpec {
        spot,
        face_value: T::from_f64(100.0),
        maturity: T::one(),
        rate: T::from_f64(0.03),
        div_yield: T::zero(),
        credit_spread: T::zero(),
        vol: T::from_f64(0.2),
        coupon_rate: T::from_f64(0.05),
        coupon_times: vec![T::from_f64(0.5), T::one()],
        initial_cet1_ratio: T::from_f64(0.14),
        cet1_equity_beta: T::one(),
        cet1_drift: T::zero(),
        mda_threshold: T::from_f64(0.09),
        cet1_trigger: T::from_f64(0.06),
        ponv_declared: false,
        trigger_payoff: CocoTriggerPayoff::EquityConversion {
            conversion_price: T::from_f64(8.0),
        },
        lower_strike: T::from_f64(9.0),
        upper_strike: T::from_f64(12.0),
        collar: MandatoryLatticeCollar::Decs,
    }
}

#[test]
fn coupled_coco_absorption_mda_collar_and_ad() {
    let spec = coupled_coco_spec(10.0);
    let result = price_coupled_coco_mandatory_lattice(&spec, 40);
    assert!((0.0..=1.0).contains(&result.trigger_probability));
    assert!(result.total_price > 0.0);
    assert!(
        (result.total_price
            - result.coupon_pv
            - result.trigger_settlement_pv
            - result.terminal_conversion_pv)
            .abs()
            < 1e-12
    );
    let mut absorbed = spec.clone();
    absorbed.ponv_declared = true;
    absorbed.spot = 4.0;
    let r = price_coupled_coco_mandatory_lattice(&absorbed, 40);
    assert_eq!(r.total_price, 50.0);
    assert_eq!(r.trigger_probability, 1.0);
    assert_eq!(r.coupon_pv, 0.0);
    absorbed.trigger_payoff = CocoTriggerPayoff::WriteDown {
        recovery_fraction: 0.25,
    };
    assert_eq!(
        price_coupled_coco_mandatory_lattice(&absorbed, 40).total_price,
        25.0
    );

    let mut deterministic = spec.clone();
    deterministic.vol = 0.0;
    deterministic.rate = 0.0;
    deterministic.cet1_equity_beta = 0.0;
    deterministic.initial_cet1_ratio = 0.08;
    let r = price_coupled_coco_mandatory_lattice(&deterministic, 4);
    assert_eq!(r.total_price, 100.0);
    assert_eq!(r.coupon_pv, 0.0);
    assert_eq!(r.cancelled_coupon_pv, 5.0);
    deterministic.coupon_rate = 0.0;
    deterministic.initial_cet1_ratio = 0.14;
    for (spot, decs, percs) in [
        (4.5, 50.0, 50.0),
        (10.0, 100.0, 1000.0 / 9.0),
        (18.0, 150.0, 1200.0 / 9.0),
    ] {
        deterministic.spot = spot;
        deterministic.collar = MandatoryLatticeCollar::Decs;
        assert!(
            (price_coupled_coco_mandatory_lattice(&deterministic, 4).total_price - decs).abs()
                < 1e-12
        );
        deterministic.collar = MandatoryLatticeCollar::Percs;
        assert!(
            (price_coupled_coco_mandatory_lattice(&deterministic, 4).total_price - percs).abs()
                < 1e-12
        );
    }
    let dual = coupled_coco_spec(Dual::<1>::variable(10.0, 0));
    let ad = price_coupled_coco_mandatory_lattice(&dual, 40).total_price;
    let bump = 1e-4;
    let fd = (price_coupled_coco_mandatory_lattice(&coupled_coco_spec(10.0 + bump), 40)
        .total_price
        - price_coupled_coco_mandatory_lattice(&coupled_coco_spec(10.0 - bump), 40).total_price)
        / (2.0 * bump);
    assert!((ad.val() - result.total_price).abs() < 1e-10);
    assert!((ad.d[0] - fd).abs() < 1e-7);
}

fn notice_bond<T: Real>(spot: T) -> ConvertibleBondSpec<T> {
    ConvertibleBondSpec {
        spot,
        conversion_ratio: T::from_f64(10.0),
        face_value: T::from_f64(100.0),
        coupon_rate: T::zero(),
        coupon_times: vec![],
        maturity: T::one(),
        rate: T::zero(),
        div_yield: T::zero(),
        credit_spread: T::zero(),
        vol: T::from_f64(0.2),
        call_price: Some(T::from_f64(100.0)),
        put_price: None,
    }
}

#[test]
fn notice_shout_pre_dividend_protection_and_zero_notice_limit() {
    let spec = NoticePeriodConvertibleSpec {
        bond: notice_bond(12.0),
        notice_period: 0.5,
        soft_call_trigger_spot: 11.0,
        dividend_time: Some(0.25),
        dividend_amount: 2.0,
    };
    let r = price_convertible_bond_with_notice_shout(&spec, 12, 8);
    assert!(r.total_price >= 120.0 - 1e-10);
    assert!(r.early_conversion_premium >= -1e-10);
    assert!(r.bond_floor >= 0.0 && r.bond_floor <= r.total_price);
    let mut zero = spec.clone();
    zero.notice_period = 0.0;
    zero.dividend_time = None;
    zero.dividend_amount = 0.0;
    let r = price_convertible_bond_with_notice_shout(&zero, 12, 8);
    assert!((r.total_price - 120.0).abs() < 1e-10);
    assert_eq!(r.early_conversion_premium, 0.0);
    zero.bond.call_price = None;
    let r = price_convertible_bond_with_notice_shout(&zero, 12, 8);
    let baseline = price_convertible_bond_tf(&zero.bond, 12);
    assert!((r.total_price - baseline.0).abs() < 1e-10);
}

#[test]
fn notice_and_pledge_dual_derivatives_and_collateral_limits() {
    fn notice<T: Real>(spot: T) -> NoticePeriodConvertibleSpec<T> {
        NoticePeriodConvertibleSpec {
            bond: notice_bond(spot),
            notice_period: T::from_f64(0.3),
            soft_call_trigger_spot: T::from_f64(11.0),
            dividend_time: Some(T::from_f64(0.25)),
            dividend_amount: T::from_f64(0.5),
        }
    }
    fn pledge<T: Real>(spot: T) -> ExchangeableBondPledgeTreeSpec<T> {
        let mut bond = notice_bond(spot);
        bond.call_price = None;
        ExchangeableBondPledgeTreeSpec {
            bond,
            pledged_shares: T::from_f64(12.0),
            escrow_cash: T::from_f64(10.0),
            maintenance_coverage: T::from_f64(1.3),
            replenishment_coverage: T::from_f64(1.5),
            replenishment_probability: T::from_f64(0.8),
            dividend_step: Some(2),
            dividend_amount: T::from_f64(0.3),
        }
    }
    let bump = 1e-4;
    let ad = price_convertible_bond_with_notice_shout(&notice(Dual::<1>::variable(10.3, 0)), 8, 4)
        .total_price;
    let fd = (price_convertible_bond_with_notice_shout(&notice(10.3 + bump), 8, 4).total_price
        - price_convertible_bond_with_notice_shout(&notice(10.3 - bump), 8, 4).total_price)
        / (2.0 * bump);
    assert!((ad.d[0] - fd).abs() < 1e-6);
    let ad =
        price_exchangeable_bond_pledge_tree(&pledge(Dual::<1>::variable(10.3, 0)), 6).total_price;
    let fd = (price_exchangeable_bond_pledge_tree(&pledge(10.3 + bump), 6).total_price
        - price_exchangeable_bond_pledge_tree(&pledge(10.3 - bump), 6).total_price)
        / (2.0 * bump);
    assert!((ad.d[0] - fd).abs() < 1e-6);
    let mut spec = pledge(5.0);
    spec.pledged_shares = 10.0;
    spec.escrow_cash = 0.0;
    spec.replenishment_probability = 0.0;
    let liquidation = price_exchangeable_bond_pledge_tree(&spec, 6);
    assert_eq!(liquidation.total_price, 50.0);
    assert_eq!(liquidation.liquidation_probability, 1.0);
    spec.replenishment_probability = 1.0;
    let rescued = price_exchangeable_bond_pledge_tree(&spec, 6);
    assert!(rescued.total_price >= liquidation.total_price);
    assert_eq!(rescued.liquidation_probability, 0.0);
    assert!(rescued.expected_replenishment_pv >= 100.0);
    spec.pledged_shares = 1000.0;
    spec.dividend_step = None;
    spec.dividend_amount = 0.0;
    let safe = price_exchangeable_bond_pledge_tree(&spec, 6);
    assert!((safe.total_price - price_convertible_bond_tf(&spec.bond, 6).0).abs() < 1e-10);
    assert_eq!(safe.expected_replenishment_pv, 0.0);
}

#[test]
fn notice_american_premium_and_terminal_coupon_entitlement() {
    let mut spec = NoticePeriodConvertibleSpec {
        bond: notice_bond(10.0),
        notice_period: 1.0,
        soft_call_trigger_spot: 0.1,
        dividend_time: Some(0.5),
        dividend_amount: 2.0,
    };
    spec.bond.vol = 0.6;
    let r = price_convertible_bond_with_notice_shout(&spec, 20, 16);
    assert!(r.early_conversion_premium > 0.01, "{r:?}");
    assert!(r.total_price >= r.european_notice_price);
    spec.bond.call_price = None;
    spec.bond.coupon_rate = 0.1;
    spec.bond.coupon_times = vec![1.0];
    spec.dividend_time = None;
    spec.dividend_amount = 0.0;
    let r = price_convertible_bond_with_notice_shout(&spec, 20, 16);
    assert!((r.total_price - price_convertible_bond_tf(&spec.bond, 20).0).abs() < 1e-10);

    let pledge = ExchangeableBondPledgeTreeSpec {
        bond: spec.bond,
        pledged_shares: 10_000.0,
        escrow_cash: 0.0,
        maintenance_coverage: 1.3,
        replenishment_coverage: 1.5,
        replenishment_probability: 1.0,
        dividend_step: None,
        dividend_amount: 0.0,
    };
    assert!(
        (price_exchangeable_bond_pledge_tree(&pledge, 8).total_price
            - price_convertible_bond_tf(&pledge.bond, 8).0)
            .abs()
            < 1e-10
    );
}

#[test]
fn new_security_trees_reject_nonfinite_inputs_and_arbitrage_grids() {
    let mut coco = coupled_coco_spec(10.0);
    coco.cet1_drift = f64::NAN;
    assert!(std::panic::catch_unwind(|| price_coupled_coco_mandatory_lattice(&coco, 10)).is_err());
    let mut notice = NoticePeriodConvertibleSpec {
        bond: notice_bond(10.0),
        notice_period: 0.1,
        soft_call_trigger_spot: 13.0,
        dividend_time: None,
        dividend_amount: 0.0,
    };
    notice.bond.vol = 0.001;
    notice.bond.rate = 1.0;
    assert!(
        std::panic::catch_unwind(|| price_convertible_bond_with_notice_shout(&notice, 2, 2))
            .is_err()
    );
    notice.bond.spot = f64::INFINITY;
    assert!(
        std::panic::catch_unwind(|| price_convertible_bond_with_notice_shout(&notice, 2, 2))
            .is_err()
    );
    let pledge = ExchangeableBondPledgeTreeSpec {
        bond: notice_bond(10.0),
        pledged_shares: -1.0,
        escrow_cash: 0.0,
        maintenance_coverage: 1.3,
        replenishment_coverage: 1.5,
        replenishment_probability: 1.0,
        dividend_step: None,
        dividend_amount: 0.0,
    };
    assert!(std::panic::catch_unwind(|| price_exchangeable_bond_pledge_tree(&pledge, 2)).is_err());
    assert!(std::panic::catch_unwind(|| price_exchangeable_bond_pledge_tree(&pledge, 21)).is_err());
}

fn lattice_pledge<T: Real>(spot: T, vol: T, dividend: T) -> ExchangeableBondPledgeTreeSpec<T> {
    let mut bond = notice_bond(spot);
    bond.call_price = None;
    bond.vol = vol;
    bond.rate = T::from_f64(0.03);
    bond.credit_spread = T::from_f64(0.01);
    bond.coupon_rate = T::from_f64(0.02);
    bond.coupon_times = vec![T::from_f64(0.5), T::one()];
    ExchangeableBondPledgeTreeSpec {
        bond,
        pledged_shares: T::from_f64(12.0),
        escrow_cash: T::from_f64(10.0),
        maintenance_coverage: T::from_f64(1.2),
        replenishment_coverage: T::from_f64(1.5),
        replenishment_probability: T::one(),
        dividend_step: Some(6),
        dividend_amount: dividend,
    }
}

#[test]
fn pledge_lattice_matches_exact_tree_and_retains_exercise_order() {
    let config = ExchangeableBondPledgeLatticeConfig {
        steps: 12,
        escrow_buckets: 512,
    };
    for dividend in [0.0, 0.3] {
        for topups in [false, true] {
            let mut spec = lattice_pledge(10.3, 0.2, dividend);
            if dividend == 0.0 {
                spec.dividend_step = None;
            }
            if !topups {
                spec.maintenance_coverage = 0.01;
            }
            for exercise in [None, Some(105.0)] {
                spec.bond.call_price = exercise;
                spec.bond.put_price = exercise.map(|_| 98.0);
                let exact = price_exchangeable_bond_pledge_tree(&spec, config.steps);
                let lattice = price_exchangeable_bond_pledge_lattice(&spec, &config);
                assert!(
                    (exact.total_price - lattice.total_price).abs() < 0.1,
                    "{exact:?} {lattice:?}"
                );
                assert!(
                    (exact.bond_floor - lattice.bond_floor).abs() < 0.2,
                    "{exact:?} {lattice:?}"
                );
                assert!(
                    (exact.expected_replenishment_pv - lattice.expected_replenishment_pv).abs()
                        < 0.2,
                    "{exact:?} {lattice:?}"
                );
                assert_eq!(
                    exact.liquidation_probability,
                    lattice.liquidation_probability
                );
            }
        }
    }
    let mut spec = lattice_pledge(5.0, 0.2, 0.0);
    spec.replenishment_probability = 0.0;
    spec.escrow_cash = 0.0;
    let exact = price_exchangeable_bond_pledge_tree(&spec, 12);
    assert_eq!(
        price_exchangeable_bond_pledge_lattice(&spec, &config),
        exact
    );
    // Probabilistic replenishment mixes survival with absorbing liquidation.
    spec = lattice_pledge(10.3, 0.2, 0.3);
    spec.replenishment_probability = 0.8;
    let exact = price_exchangeable_bond_pledge_tree(&spec, 12);
    let lattice = price_exchangeable_bond_pledge_lattice(&spec, &config);
    assert!(
        (exact.total_price - lattice.total_price).abs() < 0.2,
        "{exact:?} {lattice:?}"
    );
    assert!((exact.liquidation_probability - lattice.liquidation_probability).abs() < 0.02);
    // Dividend processing also occurs at maturity.
    spec = lattice_pledge(10.3, 0.2, 0.3);
    spec.dividend_step = Some(12);
    let exact = price_exchangeable_bond_pledge_tree(&spec, 12);
    let lattice = price_exchangeable_bond_pledge_lattice(&spec, &config);
    assert!((exact.total_price - lattice.total_price).abs() < 0.1);
}

#[test]
fn pledge_lattice_large_grid_dual_and_validation() {
    let config = ExchangeableBondPledgeLatticeConfig {
        steps: 120,
        escrow_buckets: 64,
    };
    let mut spec = lattice_pledge(
        Dual::<3>::variable(10.3, 0),
        Dual::variable(0.2, 1),
        Dual::variable(0.3, 2),
    );
    spec.dividend_step = Some(60);
    let ad = price_exchangeable_bond_pledge_lattice(&spec, &config).total_price;
    assert!(ad.d[0] > 0.0 && ad.d[1].is_finite() && ad.d[1] > 0.0);
    for lane in 0..3 {
        let price = |bump| {
            let mut values = [10.3, 0.2, 0.3];
            values[lane] += bump;
            let mut spec = lattice_pledge(values[0], values[1], values[2]);
            spec.dividend_step = Some(60);
            price_exchangeable_bond_pledge_lattice(&spec, &config).total_price
        };
        let fd = (price(1e-5) - price(-1e-5)) / 2e-5;
        assert!(
            (ad.d[lane] - fd).abs() < 1e-4,
            "lane {lane}: {} vs {fd}",
            ad.d[lane]
        );
    }
    let mut spec = lattice_pledge(10.3, 0.2, 0.0);
    for (steps, escrow_buckets) in [(0, 64), (501, 64), (12, 1), (12, 513)] {
        assert!(
            std::panic::catch_unwind(|| price_exchangeable_bond_pledge_lattice(
                &spec,
                &ExchangeableBondPledgeLatticeConfig {
                    steps,
                    escrow_buckets
                }
            ))
            .is_err()
        );
    }
    // Extreme legal step count exercises log-binomial weights without overflow.
    spec.dividend_step = Some(250);
    assert!(
        price_exchangeable_bond_pledge_lattice(
            &spec,
            &ExchangeableBondPledgeLatticeConfig {
                steps: 500,
                escrow_buckets: 2
            }
        )
        .total_price
        .is_finite()
    );
    spec.pledged_shares = -1.0;
    assert!(
        std::panic::catch_unwind(|| price_exchangeable_bond_pledge_lattice(&spec, &config))
            .is_err()
    );
}

fn coco_pde_config<T: Real>(idio: T) -> CoupledCoCoMandatoryPdeConfig<T> {
    CoupledCoCoMandatoryPdeConfig {
        spot_nodes: 81,
        cet1_nodes: 81,
        time_steps: 120,
        cet1_idiosyncratic_vol: idio,
        cet1_mean_reversion_speed: T::zero(),
        cet1_long_run_ratio: T::from_f64(0.12),
        spot_std_devs: 4.0,
        cet1_upper_multiple: 2.5,
    }
}

#[test]
fn coco_adi_lattice_limit_and_idiosyncratic_risk() {
    let mut spec = coupled_coco_spec(10.3);
    spec.initial_cet1_ratio = 0.09;
    spec.mda_threshold = 0.075;
    spec.credit_spread = 0.015;
    let config = coco_pde_config(0.0);
    let pde = price_coupled_coco_mandatory_adi_pde(&spec, &config);
    let lattice = price_coupled_coco_mandatory_lattice(&spec, 1600);
    for (a, b, tolerance) in [
        (pde.total_price, lattice.total_price, 0.6),
        (pde.coupon_pv, lattice.coupon_pv, 0.12),
        (pde.cancelled_coupon_pv, lattice.cancelled_coupon_pv, 0.12),
        (
            pde.trigger_settlement_pv,
            lattice.trigger_settlement_pv,
            0.6,
        ),
        (
            pde.terminal_conversion_pv,
            lattice.terminal_conversion_pv,
            0.6,
        ),
        (pde.trigger_probability, lattice.trigger_probability, 0.01),
    ] {
        assert!((a - b).abs() < tolerance, "{pde:?}\n{lattice:?}");
    }
    let independent = price_coupled_coco_mandatory_adi_pde(&spec, &coco_pde_config(0.2));
    assert!(independent.trigger_probability > pde.trigger_probability);
    assert!(independent.trigger_probability < 1.0);
    assert!(
        (independent.total_price
            - independent.coupon_pv
            - independent.trigger_settlement_pv
            - independent.terminal_conversion_pv)
            .abs()
            < 1e-12
    );
    // With beta zero, capital hitting is an independent driftless Brownian event.
    spec.cet1_equity_beta = 0.0;
    let independent = price_coupled_coco_mandatory_adi_pde(&spec, &coco_pde_config(0.3));
    let exact = 2.0 * (-(spec.initial_cet1_ratio / spec.cet1_trigger).ln() / 0.3).norm_cdf();
    assert!(
        (independent.trigger_probability - exact).abs() < 0.003,
        "{independent:?} {exact}"
    );
    let mut reverted = coco_pde_config(0.3);
    reverted.cet1_mean_reversion_speed = 1.0;
    assert!(
        price_coupled_coco_mandatory_adi_pde(&spec, &reverted).trigger_probability
            < independent.trigger_probability
    );
}

#[test]
fn coco_adi_absorption_deterministic_and_dual() {
    let config = coco_pde_config(0.0);
    for ponv in [false, true] {
        let mut spec = coupled_coco_spec(4.0);
        spec.ponv_declared = ponv;
        if !ponv {
            spec.initial_cet1_ratio = spec.cet1_trigger;
        }
        for payoff in [
            CocoTriggerPayoff::EquityConversion {
                conversion_price: 8.0,
            },
            CocoTriggerPayoff::WriteDown {
                recovery_fraction: 0.25,
            },
        ] {
            spec.trigger_payoff = payoff;
            assert_eq!(
                price_coupled_coco_mandatory_adi_pde(&spec, &config),
                price_coupled_coco_mandatory_lattice(&spec, 20)
            );
        }
    }
    let mut spec = coupled_coco_spec(10.0);
    spec.vol = 0.0;
    spec.rate = 0.0;
    spec.cet1_equity_beta = 0.0;
    spec.initial_cet1_ratio = 0.08;
    let pde = price_coupled_coco_mandatory_adi_pde(&spec, &config);
    assert!((pde.total_price - 100.0).abs() < 1e-12);
    assert!((pde.cancelled_coupon_pv - 5.0).abs() < 1e-12);
    assert_eq!(pde.trigger_probability, 0.0);
    spec.cet1_trigger = 0.0;
    assert_eq!(
        price_coupled_coco_mandatory_adi_pde(&spec, &config).trigger_probability,
        0.0
    );
    let mut dual = coupled_coco_spec(Dual::<2>::variable(10.3, 0));
    dual.initial_cet1_ratio = Dual::from_value(0.09);
    let ad = price_coupled_coco_mandatory_adi_pde(&dual, &coco_pde_config(Dual::variable(0.15, 1)))
        .total_price;
    for lane in 0..2 {
        let price = |bump| {
            let mut s = coupled_coco_spec(10.3 + if lane == 0 { bump } else { 0.0 });
            s.initial_cet1_ratio = 0.09;
            price_coupled_coco_mandatory_adi_pde(
                &s,
                &coco_pde_config(0.15 + if lane == 1 { bump } else { 0.0 }),
            )
            .total_price
        };
        let fd = (price(1e-5) - price(-1e-5)) / 2e-5;
        assert!(
            ad.d[lane].is_finite() && (ad.d[lane] - fd).abs() < 1e-5,
            "{ad:?} {fd}"
        );
    }
    assert!(ad.d[0] > 0.0);
    let mut even = config;
    even.spot_nodes = 82;
    assert!(
        price_coupled_coco_mandatory_adi_pde(&coupled_coco_spec(10.3), &even)
            .total_price
            .is_finite()
    );
}

fn dual_listed_spec<T: Real>(s1: T, s2: T, rho: T) -> DualListedBasketConvertibleSpec<T> {
    DualListedBasketConvertibleSpec {
        face_value: T::from_f64(100.0),
        maturity: T::from_f64(2.0),
        rate: T::from_f64(0.03),
        credit_spread: T::from_f64(0.01),
        coupon_rate: T::from_f64(0.02),
        spot_1: s1,
        vol_1: T::from_f64(0.25),
        div_yield_1: T::from_f64(0.01),
        conversion_ratio_1: T::one(),
        spot_2: s2,
        vol_2: T::from_f64(0.35),
        div_yield_2: T::from_f64(0.02),
        conversion_ratio_2: T::one(),
        fx_rate_2_to_base: T::one(),
        correlation: rho,
        style: DualListedConversionPayoffStyle::BestOfTwoExchangeable,
        call_price: None,
        put_price: None,
    }
}

#[test]
fn dual_listed_dispersion_basket_and_ad() {
    for style in [
        DualListedConversionPayoffStyle::BestOfTwoExchangeable,
        DualListedConversionPayoffStyle::WeightedBasket,
    ] {
        let price = |rho| {
            let mut s = dual_listed_spec(92.3, 97.1, rho);
            s.style = style;
            if style == DualListedConversionPayoffStyle::WeightedBasket {
                s.conversion_ratio_1 = 0.5;
                s.conversion_ratio_2 = 0.5;
            }
            price_dual_listed_basket_convertible_2d(&s, 40)
        };
        let low = price(-0.8);
        let high = price(0.8);
        assert!(low.multi_asset_switch_value >= -1e-10 && high.multi_asset_switch_value >= -1e-10);
        assert!((low.single_leg_1_price - high.single_leg_1_price).abs() < 1e-12);
        assert!((low.single_leg_2_price - high.single_leg_2_price).abs() < 1e-12);
        if style == DualListedConversionPayoffStyle::BestOfTwoExchangeable {
            assert!(low.multi_asset_switch_value > high.multi_asset_switch_value);
        } else {
            assert!(high.total_price > low.total_price);
        }
        let mut s = dual_listed_spec(
            Dual::<3>::variable(92.3, 0),
            Dual::variable(97.1, 1),
            Dual::variable(0.2, 2),
        );
        s.style = style;
        if style == DualListedConversionPayoffStyle::WeightedBasket {
            s.conversion_ratio_1 = Dual::from_value(0.5);
            s.conversion_ratio_2 = Dual::from_value(0.5);
        }
        let ad = price_dual_listed_basket_convertible_2d(&s, 40).total_price;
        assert!(ad.d[0] > 0.0 && ad.d[1] > 0.0);
        for lane in 0..3 {
            let price = |bump| {
                let mut v = [92.3, 97.1, 0.2];
                v[lane] += bump;
                let mut s = dual_listed_spec(v[0], v[1], v[2]);
                s.style = style;
                if style == DualListedConversionPayoffStyle::WeightedBasket {
                    s.conversion_ratio_1 = 0.5;
                    s.conversion_ratio_2 = 0.5;
                }
                price_dual_listed_basket_convertible_2d(&s, 40).total_price
            };
            let fd = (price(1e-5) - price(-1e-5)) / 2e-5;
            assert!(
                ad.d[lane].is_finite() && (ad.d[lane] - fd).abs() < 1e-6,
                "{ad:?} {fd}"
            );
        }
    }
}

#[test]
fn dual_listed_marginals_exercise_and_credit_split() {
    let mut s = dual_listed_spec(92.3, 97.1, 0.999);
    // Asymmetric one-step marginals force the Frechet clamp at either extreme.
    s.rate = 0.1;
    s.div_yield_1 = 0.0;
    s.div_yield_2 = 0.2;
    for rho in [-0.999, 0.999] {
        s.correlation = rho;
        let dt = s.maturity;
        let u1 = (s.vol_1 * dt.sqrt()).exp();
        let u2 = (s.vol_2 * dt.sqrt()).exp();
        let p1 = ((s.rate - s.div_yield_1) * dt).exp();
        let p1 = (p1 - 1.0 / u1) / (u1 - 1.0 / u1);
        let p2 = ((s.rate - s.div_yield_2) * dt).exp();
        let p2 = (p2 - 1.0 / u2) / (u2 - 1.0 / u2);
        let delta = (rho * (p1 * (1.0 - p1) * p2 * (1.0 - p2)).sqrt())
            .max(-(p1 * p2).min((1.0 - p1) * (1.0 - p2)))
            .min((p1 * (1.0 - p2)).min((1.0 - p1) * p2));
        let ps = [
            p1 * p2 + delta,
            p1 * (1.0 - p2) - delta,
            (1.0 - p1) * p2 - delta,
            (1.0 - p1) * (1.0 - p2) + delta,
        ];
        assert!(ps.iter().all(|&p| p >= -1e-15));
        assert!((ps.iter().sum::<f64>() - 1.0).abs() < 1e-15);
        assert!((ps[0] + ps[1] - p1).abs() < 1e-15 && (ps[0] + ps[2] - p2).abs() < 1e-15);
        let coupon = s.face_value * s.coupon_rate * dt;
        let mut eq = 0.0;
        let mut debt = 0.0;
        for (p, (a, b)) in ps.into_iter().zip([
            (u1, u2),
            (u1, 1.0 / u2),
            (1.0 / u1, u2),
            (1.0 / u1, 1.0 / u2),
        ]) {
            let c = (s.spot_1 * a).max(s.spot_2 * b);
            if c >= s.face_value + coupon {
                eq += p * c;
            } else {
                debt += p * (s.face_value + coupon);
            }
        }
        debt = (debt + coupon) * (-(s.rate + s.credit_spread) * dt).exp();
        let expected = eq * (-s.rate * dt).exp() + debt;
        let r = price_dual_listed_basket_convertible_2d(&s, 1);
        assert!((r.total_price - expected.max(s.spot_1).max(s.spot_2)).abs() < 1e-12);
        assert!((r.total_price - r.debt_component - r.equity_option_component).abs() < 1e-12);
    }
    s = dual_listed_spec(92.3, 97.1, 0.2);
    s.call_price = Some(90.0);
    let r = price_dual_listed_basket_convertible_2d(&s, 20);
    assert_eq!(r.total_price, 97.1);
    assert_eq!(r.debt_component, 0.0);
    s.put_price = Some(150.0);
    let r = price_dual_listed_basket_convertible_2d(&s, 20);
    assert_eq!(r.total_price, 150.0);
    assert_eq!(r.debt_component, 150.0);
    s.call_price = None;
    s.put_price = None;
    s.spot_1 = 0.001;
    s.spot_2 = 0.001;
    let r = price_dual_listed_basket_convertible_2d(&s, 20);
    assert!((r.equity_option_component).abs() < 1e-12);
}

#[test]
fn goal3_invalid_inputs_are_rejected() {
    let spec = coupled_coco_spec(10.0);
    let base = CoupledCoCoMandatoryPdeConfig::default();
    for field in 0..8 {
        let mut c = base;
        match field {
            0 => c.spot_nodes = 6,
            1 => c.cet1_nodes = 4,
            2 => c.time_steps = 1,
            3 => c.cet1_idiosyncratic_vol = -0.1,
            4 => c.cet1_mean_reversion_speed = f64::NAN,
            5 => c.cet1_long_run_ratio = 0.0,
            6 => c.spot_std_devs = 1.9,
            _ => c.cet1_upper_multiple = 1.05,
        }
        assert!(
            std::panic::catch_unwind(|| price_coupled_coco_mandatory_adi_pde(&spec, &c)).is_err()
        );
    }
    let mut bad = spec.clone();
    bad.coupon_times = vec![0.5, 0.4];
    bad.ponv_declared = true;
    assert!(
        std::panic::catch_unwind(|| price_coupled_coco_mandatory_adi_pde(&bad, &base)).is_err()
    );
    let spec = dual_listed_spec(92.3, 97.1, 0.2);
    for steps in [0, 151] {
        assert!(
            std::panic::catch_unwind(|| price_dual_listed_basket_convertible_2d(&spec, steps))
                .is_err()
        );
    }
    for field in 0..9 {
        let mut s = spec.clone();
        match field {
            0 => s.spot_1 = 0.0,
            1 => s.vol_2 = 0.0,
            2 => s.fx_rate_2_to_base = -1.0,
            3 => s.credit_spread = -0.1,
            4 => s.correlation = 1.0,
            5 => s.correlation = f64::NAN,
            6 => s.div_yield_1 = f64::INFINITY,
            7 => s.put_price = Some(-1.0),
            _ => s.rate = 10.0,
        }
        assert!(
            std::panic::catch_unwind(|| price_dual_listed_basket_convertible_2d(&s, 2)).is_err()
        );
    }
}

#[test]
fn coco_adi_discounted_first_passage_and_grid_refinement() {
    let mut spec = coupled_coco_spec(10.3);
    spec.initial_cet1_ratio = 0.09;
    spec.cet1_equity_beta = 0.0;
    spec.rate = 0.05;
    spec.credit_spread = 0.03;
    spec.trigger_payoff = CocoTriggerPayoff::WriteDown {
        recovery_fraction: 0.4,
    };
    let y = (spec.initial_cet1_ratio / spec.cet1_trigger).ln();
    let sigma = 0.3_f64;
    let a = (2.0 * (spec.rate + spec.credit_spread)).sqrt();
    // Truncated Laplace transform of the driftless Brownian first-passage time.
    let settlement = 40.0
        * ((-a * y / sigma).exp() * (a - y / sigma).norm_cdf()
            + (a * y / sigma).exp() * (-a - y / sigma).norm_cdf());
    let probability = 2.0 * (-y / sigma).norm_cdf();
    let mut config = CoupledCoCoMandatoryPdeConfig {
        cet1_idiosyncratic_vol: sigma,
        ..Default::default()
    };
    let coarse = price_coupled_coco_mandatory_adi_pde(&spec, &config);
    config.cet1_nodes = 81;
    config.time_steps = 120;
    let fine = price_coupled_coco_mandatory_adi_pde(&spec, &config);
    assert!((fine.trigger_settlement_pv - settlement).abs() < 0.03);
    assert!((fine.trigger_probability - probability).abs() < 0.001);
    assert!(
        (fine.trigger_settlement_pv - settlement).abs()
            < (coarse.trigger_settlement_pv - settlement).abs()
    );
    spec.credit_spread = 0.3;
    let risky = price_coupled_coco_mandatory_adi_pde(&spec, &config);
    assert!((risky.trigger_probability - fine.trigger_probability).abs() < 1e-12);
    assert!(risky.trigger_settlement_pv < fine.trigger_settlement_pv);
}
