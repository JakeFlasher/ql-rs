mod common;
use ccb::*;
use common::{
    dynamics_market as market, dynamics_resolve as resolve, dynamics_spec as spec,
    dynamics_valuation as valuation,
};
use ql_ad::Dual;
use ql_curves::DiscountCurve;

#[test]
fn raw_moment_admission_rejects_nonfinite_physical_targets() {
    use ccb::__internal_test_hooks::pide_raw_moment_row;
    let zero = Dual::<32>::from_value(0.0);
    for mu in [f64::NAN, f64::INFINITY, 1000.0] {
        assert!(
            pide_raw_moment_row(
                [Dual::from_value(mu), zero, zero],
                [[zero; 3]; 3],
                1.0,
                &AhRawAfxNumerics::default()
            )
            .is_err()
        );
    }
}

fn with_delivery(run: impl FnOnce(&ResolvedConvertibleBond, &AhRawAfxDeliveryConfig<'_>)) {
    let val = valuation();
    let mut s = spec(2);
    s.conversion.mandatory_conversion_date = Some(s.maturity_date);
    let c = resolve(s);
    let foreign = DiscountCurve::new(val, vec![1.0], vec![1.0]);
    let carry = CurveSnapshot {
        times: vec![1.0],
        values: vec![0.0],
        extrapolation: CurveExtrapolation::FlatForward,
    };
    let schedule = ResolvedHybridDeliverySchedule {
        route: StockConnectRoute::Local,
        dates: vec![ResolvedDeliveryDates {
            election_date: val.add_days(2),
            share_delivery_date: val.add_days(6),
            first_sellable_date: val.add_days(7),
            cash_settlement_date: val.add_days(8),
        }],
    };
    let policy = ConversionDeliveryPolicy {
        dividend_entitlement: PendingDividendEntitlement::FromElection,
        default_settlement: PendingDefaultSettlement::CashRecoveryFractionOfElectionValue(0.4),
        adjust_elected_shares_for_corporate_actions: true,
    };
    let terms = [ResolvedHConversionTerms {
        effective_date: val,
        shares_per_unit: 1.0,
        fixed_domestic_cash_per_unit: 0.0,
    }];
    let n = AhRawAfxNumerics {
        nodes: [3; 3],
        time_steps_per_year: 8,
        ..Default::default()
    };
    let cfg = AhRawAfxDeliveryConfig {
        h_spot_hkd: 100.0,
        h_volatility: 0.0,
        h_carry_curve: &carry,
        hkd_discount_curve: &foreign,
        fx_spot_cny_per_hkd: 1.0,
        fx_volatility: 0.0,
        correlations: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        h_conversion_terms: &terms,
        h_corporate_actions: &[],
        choice: AhDualConversionChoice::HOnly,
        h_fx_settlement: DeliveryFxSettlement::DeliveryDateFx,
        a_schedule: &schedule,
        h_schedule: &schedule,
        a_delivery: &policy,
        h_delivery: &policy,
        spreads: DeliverySpreads::default(),
        h_delivery_borrow: 0.0,
        numerics: &n,
    };
    run(&c, &cfg)
}

fn price(
    c: &ResolvedConvertibleBond,
    m: &ConvertibleMarketSnapshot,
    cfg: &AhRawAfxDeliveryConfig<'_>,
    parameters: &[HybridDeliveryRiskParameter],
) -> AhRawAfxDeliveryReport {
    price_ah_raw_afx_delivery_with_tangents(
        c,
        m,
        cfg,
        &DeliveryClauseConfig::default(),
        &HybridDeliveryTangentRequest { parameters },
    )
    .unwrap()
}

#[test]
fn raw_pending_default_is_applied_once_on_its_actual_day() {
    let val = valuation();
    let mut s = spec(5);
    s.conversion.window_start = val.add_days(2);
    s.conversion.mandatory_conversion_date = Some(val.add_days(2));
    s.default_terms.default_date = Some(val.add_days(5));
    let c = resolve(s);
    let m = market(100.0, 0.0, 0.2, 0.0);
    with_delivery(|_, cfg| {
        let terms = [ResolvedHConversionTerms {
            effective_date: val,
            shares_per_unit: 0.0,
            fixed_domestic_cash_per_unit: 100.0,
        }];
        for time_steps_per_year in [8, 1460] {
            let n = AhRawAfxNumerics {
                time_steps_per_year,
                ..cfg.numerics.clone()
            };
            let cfg = AhRawAfxDeliveryConfig {
                h_conversion_terms: &terms,
                numerics: &n,
                ..*cfg
            };
            let report = price(
                &c,
                &m,
                &cfg,
                &[HybridDeliveryRiskParameter::DomesticParallelRate],
            );
            let expected = 40.0 * (-0.2_f64 * 5.0 / 365.0).exp();
            assert!(
                (report.valuation.model_price - expected).abs() < 2e-11,
                "steps {time_steps_per_year} got {} expected {expected}",
                report.valuation.model_price
            );
            assert!(
                (report.sensitivities[0].price.unwrap() + expected * 5.0 / 365.0).abs() < 2e-11
            );
        }
    });
}

#[test]
fn raw_moment_solve_checks_the_final_allowed_newton_step() {
    use ccb::__internal_test_hooks::pide_raw_moment_row;
    let jc = Dual::<32>::from_value;
    let mu = [jc(0.03), jc(0.01), jc(0.02)];
    let mut cov = [[jc(0.0); 3]; 3];
    let n = AhRawAfxNumerics {
        max_moment_iterations: 1,
        ..Default::default()
    };
    cov[0][0] = jc(0.001);
    let (_, residual) = pide_raw_moment_row(mu, cov, 0.07, &n).unwrap();
    assert!(residual < 1e-14);
    cov[0][0] = jc(0.2);
    assert!(pide_raw_moment_row(mu, cov, 0.07, &n).is_err());
}

#[test]
fn raw_pending_dividend_and_stock_discount_on_their_own_intervals() {
    with_delivery(|c, cfg| {
        let m = market(100.0, 0.0, 0.0, 0.0);
        let actions = [CorporateAction::Dividend {
            ex_date: valuation().add_days(5),
            amount_per_share: 10.0,
            source_id: "cash".into(),
        }];
        let terms = [ResolvedHConversionTerms {
            effective_date: valuation(),
            shares_per_unit: 1.0,
            fixed_domestic_cash_per_unit: 7.0,
        }];
        let z = 0.1_f64;
        for include_pending_share_oas in [false, true] {
            let cfg = AhRawAfxDeliveryConfig {
                h_corporate_actions: &actions,
                h_conversion_terms: &terms,
                spreads: DeliverySpreads {
                    liquidity_oas: z,
                    include_pending_share_oas,
                    ..Default::default()
                },
                ..*cfg
            };
            let report = price(c, &m, &cfg, &[HybridDeliveryRiskParameter::LiquidityOas]);
            let days = if include_pending_share_oas { 6.0 } else { 2.0 };
            let stock = 90.0 * (-z * days / 365.0).exp();
            let fixed = 7.0 * (-z * 6.0 / 365.0).exp();
            let dividend = 10.0 * (-z * 5.0 / 365.0).exp();
            let d_cash = -(6.0 * fixed + 5.0 * dividend) / 365.0;
            assert!(
                (report.valuation.model_price - stock - dividend - fixed).abs() < 2e-10,
                "{report:?}"
            );
            assert!(
                (report.valuation.bond_floor - dividend - fixed).abs() < 2e-10,
                "{report:?}"
            );
            assert!(
                (report.sensitivities[0].price.unwrap() - d_cash + days * stock / 365.0).abs()
                    < 2e-10
            );
            assert!((report.sensitivities[0].cash_component.unwrap() - d_cash).abs() < 2e-10);
            assert_eq!(
                report.valuation.diagnostics.convergence.values,
                vec![report.valuation.model_price]
            );
            // The live engine uses eight minimum steps and the dividend splits pending delivery in two.
            assert_eq!(report.transport_steps, 8 + 2);
        }
    })
}

#[test]
fn raw_h_and_fx_cross_moment_cancels_the_quanto_drift_only_while_fx_floats() {
    use HybridDeliveryRiskParameter::*;
    with_delivery(|c, cfg| {
        let m = market(100.0, 0.0, 0.03, 0.0);
        let foreign = DiscountCurve::new(valuation(), vec![1.0], vec![(-0.01_f64).exp()]);
        let carry = CurveSnapshot {
            values: vec![0.025],
            ..cfg.h_carry_curve.clone()
        };
        for (h_fx_settlement, fx, locked_days) in [
            (DeliveryFxSettlement::DeliveryDateFx, 1.2, 0.0),
            (DeliveryFxSettlement::ElectionSpotLocked, 1.2, 4.0),
            (
                DeliveryFxSettlement::ContractualFixed {
                    domestic_per_foreign: 1.3,
                },
                1.3,
                6.0,
            ),
        ] {
            let cfg = AhRawAfxDeliveryConfig {
                h_fx_settlement,
                hkd_discount_curve: &foreign,
                h_carry_curve: &carry,
                h_volatility: 0.2,
                fx_volatility: 0.15,
                fx_spot_cny_per_hkd: 1.2,
                correlations: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.3], [0.0, 0.3, 1.0]],
                ..*cfg
            };
            let report = price(
                c,
                &m,
                &cfg,
                &[
                    HFxCorrelation,
                    DomesticParallelRate,
                    ForeignParallelRate,
                    HCarry,
                ],
            );
            let expected = 100.0
                * fx
                * ((-0.025_f64 * 6.0 + (0.01 - 0.03 - 0.3 * 0.2 * 0.15) * locked_days) / 365.0)
                    .exp();
            assert!(
                (report.valuation.model_price - expected).abs() < 2e-8,
                "{h_fx_settlement:?} {report:?}"
            );
            for (s, k) in report.sensitivities.iter().zip([
                -0.2 * 0.15 * locked_days,
                -locked_days,
                locked_days,
                -6.0,
            ]) {
                assert!(
                    (s.price.unwrap() - k * expected / 365.0).abs() < 2e-8,
                    "{s:?}"
                );
            }
        }
    })
}
