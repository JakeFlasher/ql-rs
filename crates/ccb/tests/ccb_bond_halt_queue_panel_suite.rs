use ccb::*;
use std::cell::RefCell;

const _: PrepareBondHaltQueuePanel = prepare_bond_halt_queue_panel;
const _: EvaluateBondHaltQueuePanel = evaluate_bond_halt_queue_panel;
const _: CalibrateBondHaltQueuePanel = calibrate_bond_halt_queue_panel_joint;
const _: CheckedBondHaltQueueQuoteRisk = checked_bond_halt_queue_panel_quote_risk;
const _: AttributeBondHaltQueueBasis = attribute_bond_halt_queue_panel_basis;

struct Affine {
    a: Vec<Vec<f64>>,
    intercept: Vec<f64>,
    stages: Option<[f64; 6]>,
    refined: f64,
    calls: RefCell<Vec<(String, BondHaltQueueFidelity)>>,
}
impl Affine {
    fn new(a: Vec<Vec<f64>>) -> Self {
        Self {
            intercept: vec![0.0; a.len()],
            a,
            stages: None,
            refined: 0.0,
            calls: RefCell::new(Vec::new()),
        }
    }
}
impl BondHaltQueueQuoteEvaluator for Affine {
    fn validate(
        &self,
        row: &BondHaltQueueRow,
        domain: &[BondHaltQueueCoordinate],
    ) -> Result<(), BondHaltQueuePanelError> {
        let i: usize = row.id[1..].parse().unwrap();
        if self.a[i].len() != domain.len() {
            return Err(BondHaltQueuePanelError::Shape("affine".into()));
        }
        Ok(())
    }
    fn evaluate(
        &self,
        r: &BondHaltQueueEvaluationRequest<'_>,
        work: &mut BondHaltQueueWork,
    ) -> Result<BondHaltQueueRowJet, BondHaltQueuePanelError> {
        work.charge(0, 2)?;
        self.calls.borrow_mut().push((r.row.id.clone(), r.fidelity));
        let i: usize = r.row.id[1..].parse().unwrap();
        let native = self.intercept[i]
            + self.a[i]
                .iter()
                .zip(r.physical_x)
                .map(|(a, x)| a * x)
                .sum::<f64>()
            + if r.fidelity == BondHaltQueueFidelity::Refined {
                self.refined
            } else {
                0.0
            };
        let k = match r.stage {
            BondHaltQueueStage::DebtFloor => 0,
            BondHaltQueueStage::Conversion => 1,
            BondHaltQueueStage::DeliveryBorrow => 2,
            BondHaltQueueStage::VwapReset => 3,
            BondHaltQueueStage::StockRegimes => 4,
            BondHaltQueueStage::BondHaltQueue => 5,
        };
        Ok(BondHaltQueueRowJet {
            native_quote: native,
            quote_derivatives: r
                .columns
                .iter()
                .map(|&j| BondHaltQueueTangent::Smooth(self.a[i][j]))
                .collect(),
            dirty_cash: Some(self.stages.map_or(native, |s| s[k])),
            cash_component: None,
        })
    }
}
fn rows(targets: &[f64]) -> Vec<BondHaltQueueRow> {
    targets
        .iter()
        .enumerate()
        .map(|(i, t)| BondHaltQueueRow {
            id: format!("r{i}"),
            observation_id: format!("o{i}"),
            kind: BondHaltQueueQuoteKind::CashParityBasis,
            target: *t,
            scale: 1.0,
            weight: 1.0,
        })
        .collect()
}
fn config(initial: &[f64]) -> BondHaltQueueFitConfig {
    BondHaltQueueFitConfig {
        coordinates: initial
            .iter()
            .enumerate()
            .map(|(j, x)| BondHaltQueueCoordinate {
                id: format!("x{j}"),
                initial_x: *x,
                physical_bounds: (-100.0, 100.0),
                scale_x: 1.0,
                prior_center_x: 0.0,
                prior_precision: 0.0,
                chart: VwapPanelChart::Identity,
            })
            .collect(),
        huber_delta: None,
        max_iterations: 40,
        max_trials_per_iteration: 16,
        initial_damping: 1e-3,
        gradient_tolerance: 1e-9,
        step_tolerance: 1e-14,
        rank_relative_tolerance: 1e-12,
        validate_refinement: false,
    }
}
fn work() -> BondHaltQueueWork {
    BondHaltQueueWork::new(BondHaltQueueWorkLimits {
        max_calls: 10000,
        max_backend_work: 1_000_000_000,
        max_total: 1_000_010_000,
    })
}
fn risk(method: BondHaltQueueRiskMethod) -> BondHaltQueueRiskConfig {
    BondHaltQueueRiskConfig {
        method,
        standardized_quote_tolerance: 1e-7,
        singular_absolute_tolerance: 1e-12,
        singular_relative_tolerance: 1e-12,
        max_condition: 1e10,
        backward_tolerance: 1e-10,
    }
}
fn near(a: f64, b: f64) {
    assert!(
        (a - b).abs() < 1e-8 * (1.0 + a.abs().max(b.abs())),
        "{a} != {b}"
    );
}

#[test]
fn square_inverse_is_physical_and_native_with_positive_sign() {
    let evaluator = Affine::new(vec![vec![2.0, 1.0], vec![1.0, 3.0]]);
    let mut cfg = config(&[1.0, 2.0]);
    cfg.coordinates[0].scale_x = 7.0;
    cfg.coordinates[1].scale_x = 0.3;
    let mut rows = rows(&[4.0, 7.0]);
    rows[0].scale = 4.0;
    rows[1].weight = 2.0;
    let panel = prepare_bond_halt_queue_panel(&rows, &cfg, &evaluator).unwrap();
    let fit = calibrate_bond_halt_queue_panel_joint(&panel, &mut work()).unwrap();
    assert_eq!(fit.iterations, 0);
    let r = checked_bond_halt_queue_panel_quote_risk(
        &panel,
        &fit,
        &risk(BondHaltQueueRiskMethod::ExactSquareIft),
    )
    .unwrap();
    let inv = r.by_quote.unwrap();
    near(inv[0][0], 0.6);
    near(inv[0][1], -0.2);
    near(inv[1][0], -0.2);
    near(inv[1][1], 0.4);
}
#[test]
fn rectangular_projection_checks_only_free_normal_equations() {
    let evaluator = Affine::new(vec![vec![1.0, 1.0], vec![1.0, 0.0]]);
    let mut cfg = config(&[0.0, 0.0]);
    cfg.coordinates[1].physical_bounds = (0.0, 0.0);
    let panel = prepare_bond_halt_queue_panel(&rows(&[0.0, 0.0]), &cfg, &evaluator).unwrap();
    let fit = calibrate_bond_halt_queue_panel_joint(&panel, &mut work()).unwrap();
    let inv = checked_bond_halt_queue_panel_quote_risk(
        &panel,
        &fit,
        &risk(BondHaltQueueRiskMethod::WeightedProjection),
    )
    .unwrap()
    .by_quote
    .unwrap();
    near(inv[0][0], 0.5);
    near(inv[1][0], 0.5);
    assert_eq!(inv[0][1], 0.0);
}
#[test]
fn zero_weight_diagnostic_row_does_not_break_square_ift() {
    let e = Affine::new(vec![vec![1.0], vec![3.0]]);
    let cfg = config(&[0.0]);
    let mut r = rows(&[0.0, 9.0]);
    r[1].weight = 0.0;
    let p = prepare_bond_halt_queue_panel(&r, &cfg, &e).unwrap();
    let f = calibrate_bond_halt_queue_panel_joint(&p, &mut work()).unwrap();
    let inv = checked_bond_halt_queue_panel_quote_risk(
        &p,
        &f,
        &risk(BondHaltQueueRiskMethod::ExactSquareIft),
    )
    .unwrap()
    .by_quote
    .unwrap();
    near(inv[0][0], 1.0);
    assert_eq!(inv[1][0], 0.0);
}
#[test]
fn all_pinned_is_evaluated_and_malformed_fit_still_fails() {
    let e = Affine::new(vec![vec![1.0]]);
    let mut cfg = config(&[0.0]);
    cfg.coordinates[0].physical_bounds = (0.0, 0.0);
    cfg.coordinates[0].chart = VwapPanelChart::LogAbove { floor: 1.0 };
    let p = prepare_bond_halt_queue_panel(&rows(&[2.0]), &cfg, &e).unwrap();
    let mut f = calibrate_bond_halt_queue_panel_joint(&p, &mut work()).unwrap();
    assert_eq!(f.termination, BondHaltQueueTermination::AllPinned);
    assert!(matches!(
        checked_bond_halt_queue_panel_quote_risk(
            &p,
            &f,
            &risk(BondHaltQueueRiskMethod::WeightedProjection)
        )
        .unwrap()
        .availability,
        BondHaltQueueRiskAvailability::NoFreeCoordinates
    ));
    f.evaluation.rows[0].quote_derivatives.clear();
    assert!(
        checked_bond_halt_queue_panel_quote_risk(
            &p,
            &f,
            &risk(BondHaltQueueRiskMethod::WeightedProjection)
        )
        .is_err()
    );
}
#[test]
fn prior_stationarity_uses_scaled_physical_gradient() {
    let e = Affine::new(vec![vec![1.0]]);
    let mut cfg = config(&[1.0]);
    cfg.coordinates[0].scale_x = 2.0;
    cfg.coordinates[0].prior_precision = 1.0;
    let p = prepare_bond_halt_queue_panel(&rows(&[1.125]), &cfg, &e).unwrap();
    let f = calibrate_bond_halt_queue_panel_joint(&p, &mut work()).unwrap();
    near(f.evaluation.physical_x[0], 0.9);
    assert!(f.iterations > 0);
}
#[test]
fn log_and_logit_priors_follow_physical_not_solver_coordinates() {
    for (chart, initial, target, expected, bounds) in [
        (
            VwapPanelChart::LogAbove { floor: 0.0 },
            1.0,
            1.0,
            0.5,
            (0.1, 2.0),
        ),
        (
            VwapPanelChart::LogitBetween {
                lower: 0.0,
                upper: 1.0,
            },
            0.5,
            0.5,
            0.25,
            (0.1, 0.9),
        ),
    ] {
        let e = Affine::new(vec![vec![1.0]]);
        let mut cfg = config(&[initial]);
        cfg.coordinates[0].chart = chart;
        cfg.coordinates[0].physical_bounds = bounds;
        cfg.coordinates[0].prior_precision = 1.0;
        let p = prepare_bond_halt_queue_panel(&rows(&[target]), &cfg, &e).unwrap();
        let f = calibrate_bond_halt_queue_panel_joint(&p, &mut work()).unwrap();
        near(f.evaluation.physical_x[0], expected);
    }
}
#[test]
fn frozen_huber_uses_effective_not_base_weights() {
    let e = Affine::new(vec![vec![1.0]; 3]);
    let mut cfg = config(&[0.0]);
    cfg.huber_delta = Some(1.0);
    let p = prepare_bond_halt_queue_panel(&rows(&[-2.0, 0.5, 0.5]), &cfg, &e).unwrap();
    let f = calibrate_bond_halt_queue_panel_joint(&p, &mut work()).unwrap();
    assert_eq!(f.iterations, 0);
    let mut controls = risk(BondHaltQueueRiskMethod::FrozenHuberGaussNewton { ridge: 0.0 });
    controls.standardized_quote_tolerance = 3.0;
    let report = checked_bond_halt_queue_panel_quote_risk(&p, &f, &controls).unwrap();
    let inv = report.by_quote.unwrap();
    near(inv[0][0], 0.2);
    near(inv[1][0], 0.4);
    near(inv[2][0], 0.4);
    assert_ne!(
        report.singular_values,
        report.robust_effective_singular_values
    );
}
#[test]
fn exact_ift_rejects_prior_curvature_even_at_prior_center() {
    let e = Affine::new(vec![vec![1.0]]);
    let mut cfg = config(&[0.0]);
    cfg.coordinates[0].prior_precision = 1.0;
    let p = prepare_bond_halt_queue_panel(&rows(&[0.0]), &cfg, &e).unwrap();
    let f = calibrate_bond_halt_queue_panel_joint(&p, &mut work()).unwrap();
    assert!(
        checked_bond_halt_queue_panel_quote_risk(
            &p,
            &f,
            &risk(BondHaltQueueRiskMethod::ExactSquareIft)
        )
        .unwrap()
        .by_quote
        .is_none()
    );
    let inv = checked_bond_halt_queue_panel_quote_risk(
        &p,
        &f,
        &risk(BondHaltQueueRiskMethod::FrozenHuberGaussNewton { ridge: 2.0 }),
    )
    .unwrap()
    .by_quote
    .unwrap();
    near(inv[0][0], 0.25);
}
#[test]
fn projected_bounds_have_correct_kkt_signs() {
    for (target, expected) in [(-2.0, 0.0), (2.0, 1.0)] {
        let e = Affine::new(vec![vec![1.0]]);
        let mut cfg = config(&[0.5]);
        cfg.coordinates[0].physical_bounds = (0.0, 1.0);
        let p = prepare_bond_halt_queue_panel(&rows(&[target]), &cfg, &e).unwrap();
        let f = calibrate_bond_halt_queue_panel_joint(&p, &mut work()).unwrap();
        assert_eq!(f.evaluation.physical_x[0], expected);
        assert_eq!(
            f.termination,
            BondHaltQueueTermination::ProjectedStationarity
        );
    }
}
#[test]
fn damping_and_iteration_exhaustion_never_imply_stationarity() {
    let e = Affine::new(vec![vec![1.0]]);
    let mut cfg = config(&[0.0]);
    cfg.initial_damping = 1e30;
    let p = prepare_bond_halt_queue_panel(&rows(&[1.0]), &cfg, &e).unwrap();
    let f = calibrate_bond_halt_queue_panel_joint(&p, &mut work()).unwrap();
    assert_eq!(f.iterations, 1);
    assert_eq!(f.termination, BondHaltQueueTermination::Stagnation);
    cfg.initial_damping = 1e-3;
    cfg.max_iterations = 0;
    let p = prepare_bond_halt_queue_panel(&rows(&[1.0]), &cfg, &e).unwrap();
    assert_eq!(
        calibrate_bond_halt_queue_panel_joint(&p, &mut work())
            .unwrap()
            .termination,
        BondHaltQueueTermination::IterationLimit
    );
    cfg.rank_relative_tolerance = 1.0;
    assert!(prepare_bond_halt_queue_panel(&rows(&[1.0]), &cfg, &e).is_err());
}
#[test]
fn quote_units_and_row_permutations_preserve_fit_and_transform_risk() {
    let cfg = config(&[0.0]);
    let mut fitted = Vec::new();
    for factor in [1.0, 10000.0] {
        let e = Affine::new(vec![vec![factor], vec![2.0 * factor]]);
        let mut r = rows(&[factor, 2.0 * factor]);
        for row in &mut r {
            row.scale = factor;
        }
        r.reverse();
        let p = prepare_bond_halt_queue_panel(&r, &cfg, &e).unwrap();
        let f = calibrate_bond_halt_queue_panel_joint(&p, &mut work()).unwrap();
        fitted.push(f.evaluation.physical_x[0]);
        assert_eq!(f.evaluation.row_ids, vec!["r1", "r0"]);
        let inv = checked_bond_halt_queue_panel_quote_risk(
            &p,
            &f,
            &risk(BondHaltQueueRiskMethod::WeightedProjection),
        )
        .unwrap()
        .by_quote
        .unwrap();
        near(inv[0][0] * factor, 0.4);
        near(inv[1][0] * factor, 0.2);
        assert_eq!(e.calls.borrow()[0].0, "r0");
    }
    near(fitted[0], fitted[1]);
}
#[test]
fn tiny_absolute_singular_scale_and_deficient_data_are_unidentified() {
    for a in [vec![vec![1e-200]], vec![vec![0.0]]] {
        let e = Affine::new(a);
        let cfg = config(&[0.0]);
        let p = prepare_bond_halt_queue_panel(&rows(&[0.0]), &cfg, &e).unwrap();
        let f = calibrate_bond_halt_queue_panel_joint(&p, &mut work()).unwrap();
        assert!(matches!(
            checked_bond_halt_queue_panel_quote_risk(
                &p,
                &f,
                &risk(BondHaltQueueRiskMethod::WeightedProjection)
            )
            .unwrap()
            .availability,
            BondHaltQueueRiskAvailability::RankDeficient
        ));
    }
}
#[test]
fn nonsmooth_or_forged_report_cannot_publish_risk() {
    let e = Affine::new(vec![vec![1.0]]);
    let cfg = config(&[0.0]);
    let p = prepare_bond_halt_queue_panel(&rows(&[0.0]), &cfg, &e).unwrap();
    let f = calibrate_bond_halt_queue_panel_joint(&p, &mut work()).unwrap();
    let mut bad = f.clone();
    bad.evaluation.rows.push(bad.evaluation.rows[0].clone());
    assert!(
        checked_bond_halt_queue_panel_quote_risk(
            &p,
            &bad,
            &risk(BondHaltQueueRiskMethod::ExactSquareIft)
        )
        .is_err()
    );
    let mut bad = f.clone();
    bad.evaluation.rows[0].quote_derivatives[0] = BondHaltQueueTangent::Smooth(f64::NAN);
    assert!(
        checked_bond_halt_queue_panel_quote_risk(
            &p,
            &bad,
            &risk(BondHaltQueueRiskMethod::ExactSquareIft)
        )
        .is_err()
    );
    let mut bad = f;
    bad.evaluation.rows[0].quote_derivatives[0] = BondHaltQueueTangent::OneSided {
        left: 1.0,
        right: 2.0,
    };
    assert!(matches!(
        checked_bond_halt_queue_panel_quote_risk(
            &p,
            &bad,
            &risk(BondHaltQueueRiskMethod::ExactSquareIft)
        )
        .unwrap()
        .availability,
        BondHaltQueueRiskAvailability::Nonsmooth
    ));
}
#[test]
fn refinement_is_a_real_evaluator_request_in_the_same_budget() {
    let mut e = Affine::new(vec![vec![1.0]]);
    e.refined = 0.125;
    let mut cfg = config(&[0.0]);
    cfg.validate_refinement = true;
    let p = prepare_bond_halt_queue_panel(&rows(&[0.0]), &cfg, &e).unwrap();
    let mut w = work();
    let f = calibrate_bond_halt_queue_panel_joint(&p, &mut w).unwrap();
    assert_eq!(f.refinement_quote_changes, Some(vec![0.125]));
    assert_eq!(w.used(), [2, 4]);
}
struct Failure {
    swallow: bool,
}
impl BondHaltQueueQuoteEvaluator for Failure {
    fn validate(
        &self,
        _: &BondHaltQueueRow,
        _: &[BondHaltQueueCoordinate],
    ) -> Result<(), BondHaltQueuePanelError> {
        Ok(())
    }
    fn evaluate(
        &self,
        r: &BondHaltQueueEvaluationRequest<'_>,
        w: &mut BondHaltQueueWork,
    ) -> Result<BondHaltQueueRowJet, BondHaltQueuePanelError> {
        if self.swallow {
            let _ = w.charge(0, 4);
            Ok(BondHaltQueueRowJet {
                native_quote: 0.0,
                quote_derivatives: r
                    .columns
                    .iter()
                    .map(|_| BondHaltQueueTangent::Smooth(1.0))
                    .collect(),
                dirty_cash: None,
                cash_component: None,
            })
        } else {
            w.charge(0, 2)?;
            Err(BondHaltQueuePanelError::Unsupported(
                "injected after charge".into(),
            ))
        }
    }
}
#[test]
fn failure_budget_edge_overflow_and_swallowed_latch_retain_work() {
    for swallow in [false, true] {
        let e = Failure { swallow };
        let cfg = config(&[0.0]);
        let p = prepare_bond_halt_queue_panel(&rows(&[0.0]), &cfg, &e).unwrap();
        let mut w = BondHaltQueueWork::new(BondHaltQueueWorkLimits {
            max_calls: 1,
            max_backend_work: 2,
            max_total: 3,
        });
        assert!(evaluate_bond_halt_queue_panel(&p, &[0.0], &mut w).is_err());
        assert_eq!(w.used(), if swallow { [1, 0] } else { [1, 2] });
    }
    let mut w = BondHaltQueueWork::new(BondHaltQueueWorkLimits {
        max_calls: u64::MAX,
        max_backend_work: u64::MAX,
        max_total: u64::MAX,
    });
    w.charge(u64::MAX, 0).unwrap();
    assert!(w.charge(1, 0).is_err());
    assert_eq!(w.used(), [u64::MAX, 0]);
    assert!(w.charge(0, 0).is_err());
}
#[test]
fn six_component_waterfall_keeps_every_low_word() {
    let mut e = Affine::new(vec![vec![1.0]]);
    e.stages = Some([1e16, 1.0, 1e16, 2.0, 1e16, 3.0]);
    let cfg = config(&[0.0]);
    let p = prepare_bond_halt_queue_panel(&rows(&[0.0]), &cfg, &e).unwrap();
    let mut w = work();
    let f = calibrate_bond_halt_queue_panel_joint(&p, &mut w).unwrap();
    let b = attribute_bond_halt_queue_panel_basis(&p, &f, "r0", None, &mut w).unwrap();
    assert_eq!(b.components.len(), 6);
    assert_eq!(b.components[1].hi, -1e16);
    assert_eq!(b.components[1].lo, 1.0);
    assert_eq!(b.closure_residual, BondHaltQueueTwofold::default());
    assert_eq!(w.used(), [7, 14]);
}
#[test]
fn waterfall_subnormals_survive_and_unrepresentable_differences_fail() {
    for stages in [
        [
            f64::from_bits(1),
            f64::from_bits(2),
            0.0,
            f64::from_bits(3),
            f64::from_bits(2),
            f64::from_bits(1),
        ],
        [f64::MAX, -f64::MAX, 1.0, 2.0, 3.0, 4.0],
    ] {
        let mut e = Affine::new(vec![vec![1.0]]);
        e.stages = Some(stages);
        let cfg = config(&[0.0]);
        let p = prepare_bond_halt_queue_panel(&rows(&[0.0]), &cfg, &e).unwrap();
        let f = calibrate_bond_halt_queue_panel_joint(&p, &mut work()).unwrap();
        let b = attribute_bond_halt_queue_panel_basis(&p, &f, "r0", None, &mut work());
        if stages[0] == f64::MAX {
            assert!(b.is_err());
        } else {
            assert_eq!(b.unwrap().closure_residual, BondHaltQueueTwofold::default());
        }
    }
}
#[test]
fn common_debt_strip_unavailability_does_not_erase_price_basis() {
    let mut e = Affine::new(vec![vec![1.0]]);
    e.stages = Some([90.0, 91.0, 92.0, 93.0, 94.0, 95.0]);
    let cfg = config(&[0.0]);
    let p = prepare_bond_halt_queue_panel(&rows(&[0.0]), &cfg, &e).unwrap();
    let f = calibrate_bond_halt_queue_panel_joint(&p, &mut work()).unwrap();
    let strip = BondHaltQueueDebtStrip {
        times: vec![1.0],
        discounted_promised_cash: vec![100.0],
        bracket: (-1.0, 1.0),
        root_tolerance: 1e-13,
    };
    let b = attribute_bond_halt_queue_panel_basis(&p, &f, "r0", Some(&strip), &mut work()).unwrap();
    assert!(matches!(
        b.spread_basis,
        Some(BondHaltQueueSpreadBasis::Available { .. })
    ));
    let bad = BondHaltQueueDebtStrip {
        bracket: (5.0, 6.0),
        ..strip
    };
    let b = attribute_bond_halt_queue_panel_basis(&p, &f, "r0", Some(&bad), &mut work()).unwrap();
    assert!(matches!(
        b.spread_basis,
        Some(BondHaltQueueSpreadBasis::Unavailable { .. })
    ));
    assert_eq!(b.stages[5], 95.0);
}
#[test]
fn metadata_rejects_duplicate_observations_and_invalid_domains() {
    let e = Affine::new(vec![vec![1.0]; 2]);
    let cfg = config(&[0.0]);
    let mut r = rows(&[0.0, 0.0]);
    r[1].observation_id = r[0].observation_id.clone();
    assert!(prepare_bond_halt_queue_panel(&r, &cfg, &e).is_err());
    r[1].observation_id = "unique".into();
    r[0].scale = 0.0;
    assert!(prepare_bond_halt_queue_panel(&r, &cfg, &e).is_err());
}

fn w16_date() -> Date {
    Date::from_ymd(2024, 1, 3).unwrap()
}
fn safe_w15_contract() -> ResolvedConvertibleBond {
    let valuation = w16_date();
    let maturity = valuation.add_days(2);
    let spec = ConvertibleBondSpec {
        schema_version: CbSchemaVersion::default(),
        id: InstrumentId::new("w15-test").expect("id"),
        venue: Venue::Sse,
        currency: Currency::Cny,
        instrument_class: InstrumentClass::PublicOffering,
        credit_support: CreditSupport {
            recovery_rate: 0.0,
            ..Default::default()
        },
        transfer_restrictions: Default::default(),
        conversion_settlement: ConversionSettlementTerms::default(),
        face_per_unit: 100.0,
        issue_date: valuation.add_days(-1),
        accrual_start_date: None,
        listing_date: valuation,
        maturity_date: maturity,
        coupons: vec![],
        conversion: ConversionTerms {
            exchangeable_dividend_rule: Default::default(),
            window_start: valuation,
            window_end: maturity,
            initial_ratio: 100.0 / 10.37,
            initial_price: 10.37,
            minimum_units: 1.0,
            fractional_cash_in_lieu: true,
            settlement_lag_days: 0,
            accrued_interest: false,
            mandatory_conversion_date: None,
            suspension_windows: vec![ConversionSuspension {
                start_date: valuation,
                end_date: maturity,
            }],
        },
        issuer_calls: vec![],
        holder_puts: vec![],
        resets: vec![ResetRule {
            effective_date: valuation.add_days(1),
            lower_bound: 8.0,
            upper_bound: Some(12.0),
            reset_price: 12.0,
            trigger: None,
            floor_ratio: None,
            statutory_floor: None,
            source_id: "w15-reset".into(),
        }],
        make_whole: None,
        corporate_actions: vec![],
        default_terms: DefaultTerms {
            recovery_rate: 0.0,
            ..Default::default()
        },
        maturity_redemption_pct: 100.0,
        final_coupon_included_in_redemption: false,
    };
    let calendar = ChinaExchangeCalendar::from_version(CalendarVersion {
        id: "w15-test-calendar".into(),
        venue: Venue::Sse,
        valid_from: valuation.add_days(-365),
        valid_to: valuation.add_days(365 * 8),
        release_date: valuation,
        revision: 1,
        source: "test".into(),
    })
    .expect("calendar");
    ccb::resolve_contract(spec.validate().expect("spec"), &calendar, valuation, None)
        .expect("resolved contract")
}

fn safe_w15_market(spot: f64, sigma: f64, rate: f64) -> ConvertibleMarketSnapshot {
    ConvertibleMarketSnapshot::try_new(
        w16_date(),
        Venue::Sse,
        Currency::Cny,
        DiscountCurveSnapshot {
            reference_date: w16_date(),
            times: vec![0.25, 1.0, 2.0],
            discounts: vec![(-rate * 0.25).exp(), (-rate).exp(), (-rate * 2.0).exp()],
            extrapolation: CurveExtrapolation::FlatForward,
        },
        None,
        Some(EquityVolSnapshot {
            valuation_date: w16_date(),
            spot,
            flat_volatility: sigma,
            min_time: 0.0,
            max_time: 8.0,
        }),
        spot,
        vec![],
        None,
        None,
    )
    .expect("market")
}

fn safe_w15_sessions() -> Vec<CbVwapRollingSession<'static>> {
    (0..20)
        .map(|i| {
            let realized = CbVwapRollingRealizedSession {
                turnover_amount: 1_000.0 + i as f64,
                traded_volume: 10.0,
            };
            CbVwapRollingSession {
                date: w16_date().add_days(-(20 - i)),
                realized: Some(realized),
                future_volume: &[],
            }
        })
        .collect()
}

#[test]
fn committed_w15_cash_claim_uses_real_five_regime_backend_and_reserved_work() {
    let contract = safe_w15_contract();
    let mut market = safe_w15_market(100.013, 0.0, 0.03);
    market.credit_curve = Some(ql_credit::SurvivalProbabilityCurve::new(
        w16_date(),
        vec![1.0],
        vec![0.04],
    ));
    let sessions = safe_w15_sessions();
    let delivery = ConversionDeliveryPolicy {
        dividend_entitlement: PendingDividendEntitlement::NoneBeforeDelivery,
        default_settlement: PendingDefaultSettlement::Zero,
        adjust_elected_shares_for_corporate_actions: false,
    };
    let clauses = DeliveryClauseConfig::default();
    let fixings = [CbVwapRollingResetFixing {
        reset_index: 0,
        board_notice_date: w16_date(),
        anchor: CbVwapRollingFixingAnchor::ContractualDate {
            fixing_date: w16_date().add_days(1),
        },
        effective_date: w16_date().add_days(1),
        sessions: &sessions,
        rebases: &[],
        audited_bps: 8.4,
        contractual_price_floor: 8.1,
        candidate: CbVwapRollingResetCandidate::FractionOfCurrent { fraction: 0.91 },
        rounding: CbVwapRollingResetRounding::ContinuousModel,
        approval: CbVwapRollingResetApproval::Deterministic { approved: false },
    }];
    let problem = CbVwapRollingResetProblem {
        contract: &contract,
        market: &market,
        jumps: None,
        delivery: &delivery,
        clauses: &clauses,
        spreads: DeliverySpreads::default(),
        future_sessions: &[],
        fixings: &fixings,
    };
    let numerics = W15LimitVwapConfig {
        board: W15BoardBand::Main10,
        reset_floor: 0.0,
        audited_bps: 0.0,
        contractual_min: 0.0,
        projection: CbVwapRollingProjection::LinearInterp,
        jump_nodes: 1,
        max_working_cells: 100_000,
    };
    let regimes: Vec<_> = (0..5)
        .map(|i| (0..5).map(|j| f64::from(i == j)).collect())
        .collect();
    let mut prepared =
        w15_limit_vwap_prepare_with_regime_rows(&problem, &numerics, &regimes).unwrap();
    prepared.spot_nodes = vec![80.0, 100.013, 120.0];
    let loadings = [BondHaltQueueW15Loading {
        column: 0,
        primitive: CbVwapRollingResetRiskParameter::Rolling(
            CbRollingDeliveryRiskParameter::LiquidityOas,
        ),
        coefficient: 1.0,
    }];
    let view = BondHaltQueueW15View {
        problem: &problem,
        prepared: &prepared,
        loadings: &loadings,
    };
    let references = [BondHaltQueueW15Row {
        row_id: "r0",
        full: view,
        stage_views: [Some(view); 6],
        oas_reference: Some(BondHaltQueueW15View {
            loadings: &[],
            ..view
        }),
        oas_bracket: (0.02, 0.2),
    }];
    let evaluator = BondHaltQueueW15Evaluator { rows: &references };
    let cfg = config(&[0.02]);
    let t = 2.0 / 365.0;
    let expected = 100.0 * (-0.09_f64 * t).exp();
    let mut r = rows(&[expected]);
    r[0].kind = BondHaltQueueQuoteKind::DirtyCash;
    let p = prepare_bond_halt_queue_panel(&r, &cfg, &evaluator).unwrap();
    let mut w = work();
    let f = calibrate_bond_halt_queue_panel_joint(&p, &mut w).unwrap();
    near(f.evaluation.rows[0].native_quote, expected);
    if let BondHaltQueueTangent::Smooth(d) = f.evaluation.rows[0].quote_derivatives[0] {
        near(d, -t * expected);
    } else {
        panic!("smooth cash tangent required");
    }
    assert!(w.reserved_backend_work() > 0);
    assert_eq!(w.used()[1], w.reserved_backend_work());
    r[0].kind = BondHaltQueueQuoteKind::OasDecimal;
    r[0].target = 0.02;
    let p = prepare_bond_halt_queue_panel(&r, &cfg, &evaluator).unwrap();
    let e = evaluate_bond_halt_queue_panel(&p, &[0.02], &mut w).unwrap();
    near(e.rows[0].native_quote, 0.02);
    if let BondHaltQueueTangent::Smooth(d) = e.rows[0].quote_derivatives[0] {
        near(d, 1.0);
    } else {
        panic!("smooth OAS identity");
    }
    for x in [0.08, 0.2] {
        let mut budget = work();
        let e = evaluate_bond_halt_queue_panel(&p, &[x], &mut budget).unwrap();
        assert!((e.rows[0].native_quote - x).abs() < 2e-12);
        let BondHaltQueueTangent::Smooth(d) = e.rows[0].quote_derivatives[0] else {
            panic!("smooth OAS identity")
        };
        near(d, 1.0);
        assert!(budget.used()[0] <= 12);
        assert_eq!(budget.used()[1], budget.reserved_backend_work());
    }
    assert!(evaluate_bond_halt_queue_panel(&p, &[-0.1], &mut w).is_err());
    assert!(w.used()[0] > 4);
    let mut unsupported = contract.clone();
    unsupported.spec.spec.conversion.settlement_lag_days = 1;
    let unsupported_problem = CbVwapRollingResetProblem {
        contract: &unsupported,
        ..problem
    };
    let unsupported_rows = [BondHaltQueueW15Row {
        row_id: "r0",
        full: BondHaltQueueW15View {
            problem: &unsupported_problem,
            ..view
        },
        stage_views: [None; 6],
        oas_reference: None,
        oas_bracket: (-1.0, 1.0),
    }];
    let unsupported = BondHaltQueueW15Evaluator {
        rows: &unsupported_rows,
    };
    assert!(matches!(
        prepare_bond_halt_queue_panel(&r, &cfg, &unsupported),
        Err(BondHaltQueuePanelError::Unsupported(_))
    ));
}

#[test]
fn positive_small_column_norms_are_not_floored_to_one() {
    let e = Affine::new(vec![vec![1e-4]]);
    let mut cfg = config(&[0.0]);
    cfg.coordinates[0].physical_bounds = (-1e6, 1e6);
    cfg.initial_damping = 1.0;
    cfg.max_iterations = 1;
    let p = prepare_bond_halt_queue_panel(&rows(&[1.0]), &cfg, &e).unwrap();
    let f = calibrate_bond_halt_queue_panel_joint(&p, &mut work()).unwrap();
    near(f.evaluation.physical_x[0], 5000.0);
    assert_eq!(f.iterations, 1);
    assert_eq!(f.trial_evaluations, 1);
}

#[test]
fn nearly_dependent_spectrum_is_gated_by_condition_not_augmented_rank() {
    let e = Affine::new(vec![vec![1.0, 1.0], vec![1.0, 1.0001], vec![1.0, 0.9999]]);
    let mut cfg = config(&[0.0, 0.0]);
    cfg.coordinates[1].prior_precision = 100.0;
    let p = prepare_bond_halt_queue_panel(&rows(&[0.0, 0.0, 0.0]), &cfg, &e).unwrap();
    let f = calibrate_bond_halt_queue_panel_joint(&p, &mut work()).unwrap();
    let mut controls = risk(BondHaltQueueRiskMethod::FrozenHuberGaussNewton { ridge: 1.0 });
    controls.max_condition = 100.0;
    let r = checked_bond_halt_queue_panel_quote_risk(&p, &f, &controls).unwrap();
    assert!(matches!(
        r.availability,
        BondHaltQueueRiskAvailability::IllConditioned
    ));
    assert!(r.by_quote.is_none());
}

#[test]
fn public_fit_metadata_and_actual_jet_are_verified_independently() {
    let e = Affine::new(vec![vec![1.0]]);
    let mut cfg = config(&[0.0]);
    cfg.validate_refinement = true;
    let p = prepare_bond_halt_queue_panel(&rows(&[0.0]), &cfg, &e).unwrap();
    let f = calibrate_bond_halt_queue_panel_joint(&p, &mut work()).unwrap();
    let controls = risk(BondHaltQueueRiskMethod::ExactSquareIft);
    for change in 0..11 {
        let mut bad = f.clone();
        match change {
            0 => bad.evaluation.rows[0].quote_derivatives[0] = BondHaltQueueTangent::Smooth(2.0),
            1 => bad.evaluation.rows[0].dirty_cash = Some(2.0),
            2 => bad.evaluation.rows[0].cash_component = Some(1.0),
            3 => bad.evaluation.objective = 1.0,
            4 => bad.data_singular_values[0] = 2.0,
            5 => bad.data_rank = 0,
            6 => bad.augmented_rank = 0,
            7 => bad.projected_gradient_inf = 0.1,
            8 => bad.termination = BondHaltQueueTermination::NoDescent,
            9 => bad.refinement_quote_changes = Some(vec![0.1]),
            _ => {
                bad.evaluation.rows[0].native_quote = 1e-12;
                bad.evaluation.standardized_residuals[0] = 1e-12;
                bad.evaluation.objective = 0.5e-24;
                bad.projected_gradient_inf = 1e-12;
            }
        }
        assert!(
            checked_bond_halt_queue_panel_quote_risk(&p, &bad, &controls).is_err(),
            "risk {change}"
        );
        assert!(
            attribute_bond_halt_queue_panel_basis(&p, &bad, "r0", None, &mut work()).is_err(),
            "basis {change}"
        );
    }
    let different = Affine::new(vec![vec![2.0]]);
    let p = prepare_bond_halt_queue_panel(&rows(&[0.0]), &cfg, &different).unwrap();
    assert!(checked_bond_halt_queue_panel_quote_risk(&p, &f, &controls).is_err());
}

#[test]
fn scaled_native_inverse_survives_intermediate_overflow() {
    let e = Affine::new(vec![vec![1e200]]);
    let mut cfg = config(&[0.0]);
    cfg.coordinates[0].scale_x = 1e150;
    let mut r = rows(&[0.0]);
    r[0].scale = 1e200;
    let p = prepare_bond_halt_queue_panel(&r, &cfg, &e).unwrap();
    let f = calibrate_bond_halt_queue_panel_joint(&p, &mut work()).unwrap();
    let inv = checked_bond_halt_queue_panel_quote_risk(
        &p,
        &f,
        &risk(BondHaltQueueRiskMethod::ExactSquareIft),
    )
    .unwrap()
    .by_quote
    .unwrap();
    near(inv[0][0] * 1e200, 1.0);
}

#[test]
fn debt_strip_uses_exact_endpoint_spreads() {
    let mut e = Affine::new(vec![vec![1.0]]);
    e.stages = Some([95.0; 6]);
    let cfg = config(&[0.0]);
    let p = prepare_bond_halt_queue_panel(&rows(&[0.0]), &cfg, &e).unwrap();
    let f = calibrate_bond_halt_queue_panel_joint(&p, &mut work()).unwrap();
    for bracket in [(-1.0, 0.0), (0.0, 1.0)] {
        let strip = BondHaltQueueDebtStrip {
            times: vec![1.0],
            discounted_promised_cash: vec![95.0],
            bracket,
            root_tolerance: 1e-6,
        };
        let b =
            attribute_bond_halt_queue_panel_basis(&p, &f, "r0", Some(&strip), &mut work()).unwrap();
        let Some(BondHaltQueueSpreadBasis::Available { stages, .. }) = b.spread_basis else {
            panic!("missing endpoint")
        };
        assert_eq!(stages, [0.0; 6]);
    }
}

#[test]
fn scaled_projection_matches_independent_two_factor_normal_equations() {
    let e = Affine::new(vec![vec![1.0, 0.0], vec![0.0, 2.0], vec![1.0, 1.0]]);
    let mut cfg = config(&[0.0, 0.0]);
    cfg.coordinates[0].scale_x = 0.125;
    cfg.coordinates[1].scale_x = 4.0;
    let mut r = rows(&[0.0; 3]);
    for (row, (weight, scale)) in r.iter_mut().zip([(4.0, 2.0), (9.0, 3.0), (16.0, 2.0)]) {
        row.weight = weight;
        row.scale = scale;
    }
    let p = prepare_bond_halt_queue_panel(&r, &cfg, &e).unwrap();
    let f = calibrate_bond_halt_queue_panel_joint(&p, &mut work()).unwrap();
    let projection = checked_bond_halt_queue_panel_quote_risk(
        &p,
        &f,
        &risk(BondHaltQueueRiskMethod::WeightedProjection),
    )
    .unwrap();
    assert!(projection.scaled_backward_residual.unwrap() < 1e-12);
    // In native units the normal matrix is [[5,4],[4,8]], determinant 24.
    for (column, [x, y]) in
        projection
            .by_quote
            .unwrap()
            .iter()
            .zip([[8., -4.], [-8., 10.], [16., 4.]])
    {
        near(column[0], x / 24.0);
        near(column[1], y / 24.0);
    }
}

#[test]
fn standardized_loss_is_finite_when_raw_price_or_square_overflows() {
    let cfg = config(&[0.0]);
    for (value, target, scale, weight, expected) in [
        (f64::MAX, -f64::MAX, f64::MAX, 1.0, 2.0),
        (1e200, 0.0, 1.0, 1e-200, 5e199),
        (1e-200, 0.0, 1.0, 1e200, 5e-201),
    ] {
        let mut e = Affine::new(vec![vec![1.0]]);
        e.intercept[0] = value;
        let mut r = rows(&[target]);
        r[0].scale = scale;
        r[0].weight = weight;
        let p = prepare_bond_halt_queue_panel(&r, &cfg, &e).unwrap();
        let evaluation = evaluate_bond_halt_queue_panel(&p, &[0.0], &mut work()).unwrap();
        near(evaluation.objective / expected, 1.0);
    }
}
